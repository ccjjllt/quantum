#!/usr/bin/env python3
"""Bit-Parallel CUDA C++ (T4 sm_75) Parallel Tempering Synthesizer for 4x-Multiplier Normalizer Shifts:
  1) R_5 (x^e mod 0x1F, 4 bits, 4 copies = 28 TE -> K=6 saves -4.00 TE = -144.00 cost!)
     in GL(4,2), GL(5,2) (1 clean ancilla), GL(6,2) (2 clean ancillas)
  2) Full 10-bit 07b_InvNorm / 01a_FwdNorm shift (x^e mod 0x58D, 55 cols in 1 uint64_t!,
     4 copies = 56 TE -> K=13 saves -4.00 TE = -144.00 cost!)
     in GL(10,2), GL(11,2) (1 clean ancilla), GL(12,2) (2 clean ancillas)

Runs ONLY on Colab z1738597 free T4 GPU (--gpu T4, nvcc -O3 -arch=sm_75).
Periodically checkpoints best circuits to /content/cuda_invnorm13_ckpt.json!
"""
import json, subprocess, sys, time
from pathlib import Path

CUDA_SRC = r'''
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cuda_runtime.h>

// ---------------------------------------------------------------------------
// 07b_InvNorm: POLY = 0x58D, 55 columns (e=1..10, j=0..min(9, 10-e)) fit in ONE uint64_t!
// Each wire state v[0..NW-1] is a uint64_t where bit c (0..54) is column c!
// ---------------------------------------------------------------------------
#define MAX_NW 12
#define MAX_K  14
#define N_CHAINS 16384
#define STEPS_PER_LAUNCH 20000

__constant__ uint64_t c_init_v[MAX_NW];
__constant__ uint64_t c_targ_v[MAX_NW];
__constant__ uint64_t c_mask_col[1024]; // mask10 (bits 0..9 = e=1..10) -> 55-bit column mask!
__constant__ uint64_t c_valid_mask;
__constant__ uint16_t c_free_masks[256]; // 7D free affine masks restricted to e=1..10
__constant__ int c_n_free_masks;
__constant__ int c_nw;
__constant__ int c_K;
__constant__ int c_use_free_masks;

struct ChainState {
    uint16_t mask[MAX_K]; // index into c_free_masks (if free) or raw 10-bit mask
    uint16_t u[MAX_K];    // NW-bit nonzero vector
    uint16_t w[MAX_K];    // NW-bit nonzero vector, popcount(u & w) % 2 == 0
    int best_loss;
    int cur_loss;
    uint64_t rng;
};

__device__ __forceinline__ uint64_t xorshift64(uint64_t &s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

__device__ __forceinline__ int eval_circuit(const uint16_t *mask, const uint16_t *u, const uint16_t *w) {
    uint64_t v[MAX_NW];
    int nw = c_nw;
    int K = c_K;
    #pragma unroll
    for (int i = 0; i < MAX_NW; ++i) {
        v[i] = (i < nw) ? c_init_v[i] : 0ULL;
    }
    for (int t = 0; t < K; ++t) {
        uint16_t wt = w[t];
        uint64_t dot = 0ULL;
        uint16_t tmp = wt;
        while (tmp) {
            int b = __ffs(tmp) - 1;
            dot ^= v[b];
            tmp &= (tmp - 1);
        }
        uint16_t m10 = c_use_free_masks ? c_free_masks[mask[t]] : mask[t];
        uint64_t fire = dot & c_mask_col[m10];
        uint16_t ut = u[t];
        while (ut) {
            int b = __ffs(ut) - 1;
            v[b] ^= fire;
            ut &= (ut - 1);
        }
    }
    int loss = 0;
    for (int i = 0; i < nw; ++i) {
        loss += __popcll((v[i] ^ c_targ_v[i]) & c_valid_mask);
    }
    return loss;
}

__device__ __forceinline__ uint16_t rand_orth_pair_w(uint16_t u, uint64_t &rng, int nw) {
    uint16_t full = (uint16_t)((1u << nw) - 1u);
    uint16_t w = (uint16_t)(xorshift64(rng) & full);
    if (w == 0) w = 1;
    if (__popc(u & w) & 1) {
        // Flip one bit where u has a 1!
        int b = __ffs(u) - 1;
        w ^= (1u << b);
        if (w == 0) {
            // Find any bit not in u, or second bit in u
            uint16_t not_u = full ^ u;
            if (not_u) w = (uint16_t)(1u << (__ffs(not_u) - 1));
            else {
                // u == full (all 1s); flip two bits
                w = 3u;
            }
        }
    }
    return w;
}

__global__ void init_chains(ChainState *chains, uint64_t seed) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N_CHAINS) return;
    ChainState st;
    uint64_t rng = seed ^ ((uint64_t)(tid + 1) * 0x9E3779B97F4A7C15ULL);
    xorshift64(rng); xorshift64(rng);
    int nw = c_nw;
    int K = c_K;
    uint16_t full = (uint16_t)((1u << nw) - 1u);
    for (int t = 0; t < K; ++t) {
        st.mask[t] = c_use_free_masks ? (uint16_t)(xorshift64(rng) % c_n_free_masks)
                                      : (uint16_t)(xorshift64(rng) & 1023u);
        uint16_t u = (uint16_t)(xorshift64(rng) & full);
        if (u == 0) u = 1;
        st.u[t] = u;
        st.w[t] = rand_orth_pair_w(u, rng, nw);
    }
    int loss = eval_circuit(st.mask, st.u, st.w);
    st.cur_loss = loss;
    st.best_loss = loss;
    st.rng = rng;
    chains[tid] = st;
}

__global__ void run_sa_steps(ChainState *chains, int *d_found_tid, float t_min, float t_max) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N_CHAINS) return;
    ChainState st = chains[tid];
    uint64_t rng = st.rng;
    int nw = c_nw;
    int K = c_K;
    uint16_t full = (uint16_t)((1u << nw) - 1u);

    // Geometric temperature ladder across 64 replicas per island (256 independent islands)
    int rep = tid & 63;
    float frac = (float)rep / 63.0f;
    float temp = t_min * powf(t_max / t_min, frac);
    float inv_temp = 1.0f / temp;

    int cur = st.cur_loss;
    for (int step = 0; step < STEPS_PER_LAUNCH; ++step) {
        if (cur == 0) {
            atomicMin(d_found_tid, tid);
            break;
        }
        uint64_t r = xorshift64(rng);
        int move = (int)(r & 7u);
        int t = (int)((r >> 3) % K);
        uint16_t old_m = st.mask[t], old_u = st.u[t], old_w = st.w[t];
        int t2 = -1;
        uint16_t old_m2 = 0, old_u2 = 0, old_w2 = 0;

        if (move <= 1) {
            // Mutate mask[t]
            if (c_use_free_masks) {
                st.mask[t] = (uint16_t)((r >> 11) % c_n_free_masks);
            } else {
                int b = (int)((r >> 11) % 10);
                st.mask[t] ^= (uint16_t)(1u << b);
            }
        } else if (move <= 3) {
            // Mutate u[t] by 1 or 2 bits, repair w[t] orthogonality
            int b = (int)((r >> 11) % nw);
            uint16_t nu = old_u ^ (uint16_t)(1u << b);
            if (nu == 0) nu = old_u;
            st.u[t] = nu;
            if (__popc(nu & old_w) & 1) {
                // Flip 1 bit of w inside nu (or outside nu) to restore orthogonality
                int bw = (int)((r >> 17) % nw);
                uint16_t nw_val = old_w ^ (uint16_t)(1u << bw);
                if (nw_val == 0 || (__popc(nu & nw_val) & 1)) {
                    nw_val = rand_orth_pair_w(nu, rng, nw);
                }
                st.w[t] = nw_val;
            }
        } else if (move <= 5) {
            // Mutate w[t] keeping orthogonality with u[t]
            int b1 = (int)((r >> 11) % nw);
            uint16_t nw_val = old_w ^ (uint16_t)(1u << b1);
            if (nw_val == 0 || (__popc(old_u & nw_val) & 1)) {
                int b2 = (int)((r >> 17) % nw);
                nw_val ^= (uint16_t)(1u << b2);
                if (nw_val == 0 || (__popc(old_u & nw_val) & 1)) {
                    nw_val = rand_orth_pair_w(old_u, rng, nw);
                }
            }
            st.w[t] = nw_val;
        } else if (move == 6) {
            // Swap adjacent gates t and t2
            t2 = (t + 1) % K;
            old_m2 = st.mask[t2]; old_u2 = st.u[t2]; old_w2 = st.w[t2];
            st.mask[t] = old_m2; st.u[t] = old_u2; st.w[t] = old_w2;
            st.mask[t2] = old_m; st.u[t2] = old_u; st.w[t2] = old_w;
        } else {
            // Fresh random gate t
            st.mask[t] = c_use_free_masks ? (uint16_t)(xorshift64(rng) % c_n_free_masks)
                                          : (uint16_t)(xorshift64(rng) & 1023u);
            uint16_t nu = (uint16_t)(xorshift64(rng) & full);
            if (nu == 0) nu = 1;
            st.u[t] = nu;
            st.w[t] = rand_orth_pair_w(nu, rng, nw);
        }

        int nl = eval_circuit(st.mask, st.u, st.w);
        int dl = nl - cur;
        bool accept = (dl <= 0);
        if (!accept) {
            float prob = expf(-(float)dl * inv_temp);
            float u01 = (float)(xorshift64(rng) >> 40) * (1.0f / 16777216.0f);
            accept = (u01 < prob);
        }
        if (accept) {
            cur = nl;
            if (nl < st.best_loss) st.best_loss = nl;
        } else {
            st.mask[t] = old_m; st.u[t] = old_u; st.w[t] = old_w;
            if (t2 >= 0) {
                st.mask[t2] = old_m2; st.u[t2] = old_u2; st.w[t2] = old_w2;
            }
        }
    }
    st.cur_loss = cur;
    st.rng = rng;
    chains[tid] = st;
}

__global__ void replica_exchange(ChainState *chains, int parity, float t_min, float t_max) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int pair_idx = tid;
    int island = pair_idx / 32;
    int local = (pair_idx % 32) * 2 + parity;
    if (island >= N_CHAINS / 64 || local >= 63) return;
    int i = island * 64 + local;
    int j = i + 1;
    float ti = t_min * powf(t_max / t_min, (float)local / 63.0f);
    float tj = t_min * powf(t_max / t_min, (float)(local + 1) / 63.0f);
    float delta = (1.0f / ti - 1.0f / tj) * (float)(chains[j].cur_loss - chains[i].cur_loss);
    uint64_t rng = chains[i].rng;
    bool sw = (delta <= 0.0f);
    if (!sw) {
        float u01 = (float)(xorshift64(rng) >> 40) * (1.0f / 16777216.0f);
        sw = (u01 < expf(-delta));
    }
    chains[i].rng = rng;
    if (sw) {
        ChainState tmp = chains[i];
        chains[i] = chains[j];
        chains[j] = tmp;
        // Keep rngs distinct
        chains[i].rng ^= 0x123456789ABCDEFULL;
    }
}

static int rem_poly(int v, int p) {
    int dp = 31 - __builtin_clz(p);
    while (v && (31 - __builtin_clz(v)) >= dp) {
        v ^= p << ((31 - __builtin_clz(v)) - dp);
    }
    return v;
}

int main(int argc, char **argv) {
    int mode = (argc > 1) ? atoi(argv[1]) : 0; // 0 = R5 (deg=4, K=6), 1 = InvNorm10 (deg=10, K=13)
    int nw = (argc > 2) ? atoi(argv[2]) : (mode == 0 ? 5 : 10);
    int K = (argc > 3) ? atoi(argv[3]) : (mode == 0 ? 6 : 13);
    int use_free = (argc > 4) ? atoi(argv[4]) : 1;
    int max_rounds = (argc > 5) ? atoi(argv[5]) : 200;

    uint64_t h_init[MAX_NW] = {0}, h_targ[MAX_NW] = {0}, h_mask_col[1024] = {0};
    int ncols = 0;
    int col_e[64];

    if (mode == 0) {
        // R_5: p=0x1F, deg=4, e=1..10 (40 columns)
        for (int e = 1; e <= 10; ++e) {
            for (int j = 0; j < 4; ++j) {
                int x = 1 << j;
                int y = rem_poly(1 << (e + j), 0x1F);
                col_e[ncols] = e;
                for (int b = 0; b < 4; ++b) {
                    if ((x >> b) & 1) h_init[b] |= (1ULL << ncols);
                    if ((y >> b) & 1) h_targ[b] |= (1ULL << ncols);
                }
                ncols++;
            }
        }
    } else {
        // Full 07b_InvNorm: p=0x58D, deg=10, e=1..10, j=0..min(9, 10-e) (55 columns!)
        for (int e = 1; e <= 10; ++e) {
            for (int j = 0; j < 11 - e && j < 10; ++j) {
                int x = rem_poly(1 << (e + j), 0x58D);
                int y = 1 << j;
                col_e[ncols] = e;
                for (int b = 0; b < 10; ++b) {
                    if ((x >> b) & 1) h_init[b] |= (1ULL << ncols);
                    if ((y >> b) & 1) h_targ[b] |= (1ULL << ncols);
                }
                ncols++;
            }
        }
    }

    uint64_t valid_mask = (ncols == 64) ? ~0ULL : ((1ULL << ncols) - 1ULL);
    for (int m = 0; m < 1024; ++m) {
        uint64_t cm = 0ULL;
        for (int c = 0; c < ncols; ++c) {
            if ((m >> (col_e[c] - 1)) & 1) cm |= (1ULL << c);
        }
        h_mask_col[m] = cm;
    }

    // Build 7D free masks (zero on e=0 so identity at e=0 is automatic!)
    int free_basis[7] = {2047 ^ 1, 1792, 240, 48, 80, 682, 1228};
    uint16_t h_free[256];
    int n_free = 0;
    for (int comb = 0; comb < 128; ++comb) {
        int m11 = 0;
        for (int b = 0; b < 7; ++b) if ((comb >> b) & 1) m11 ^= free_basis[b];
        if ((m11 & 1) == 0) {
            h_free[n_free++] = (uint16_t)(m11 >> 1);
        }
    }

    cudaMemcpyToSymbol(c_init_v, h_init, sizeof(h_init));
    cudaMemcpyToSymbol(c_targ_v, h_targ, sizeof(h_targ));
    cudaMemcpyToSymbol(c_mask_col, h_mask_col, sizeof(h_mask_col));
    cudaMemcpyToSymbol(c_valid_mask, &valid_mask, sizeof(valid_mask));
    cudaMemcpyToSymbol(c_free_masks, h_free, sizeof(h_free));
    cudaMemcpyToSymbol(c_n_free_masks, &n_free, sizeof(n_free));
    cudaMemcpyToSymbol(c_nw, &nw, sizeof(nw));
    cudaMemcpyToSymbol(c_K, &K, sizeof(K));
    cudaMemcpyToSymbol(c_use_free_masks, &use_free, sizeof(use_free));

    ChainState *d_chains;
    int *d_found;
    cudaMalloc(&d_chains, N_CHAINS * sizeof(ChainState));
    cudaMalloc(&d_found, sizeof(int));
    int h_found = N_CHAINS;
    cudaMemcpy(d_found, &h_found, sizeof(int), cudaMemcpyHostToDevice);

    init_chains<<<N_CHAINS / 256, 256>>>(d_chains, 20261203ULL + (uint64_t)mode * 997 + nw * 31 + K);
    cudaDeviceSynchronize();

    ChainState *h_chains = (ChainState *)malloc(N_CHAINS * sizeof(ChainState));
    printf("[CUDA PT] mode=%d nw=%d K=%d use_free=%d ncols=%d n_free=%d chains=%d\n",
           mode, nw, K, use_free, ncols, n_free, N_CHAINS);
    fflush(stdout);

    float t_min = 0.25f, t_max = (mode == 0 ? 4.0f : 8.0f);
    for (int r = 1; r <= max_rounds; ++r) {
        run_sa_steps<<<N_CHAINS / 256, 256>>>(d_chains, d_found, t_min, t_max);
        replica_exchange<<<(N_CHAINS / 2) / 256, 256>>>(d_chains, r & 1, t_min, t_max);
        cudaDeviceSynchronize();
        cudaMemcpy(&h_found, d_found, sizeof(int), cudaMemcpyDeviceToHost);
        if (h_found < N_CHAINS) {
            cudaMemcpy(h_chains, d_chains, N_CHAINS * sizeof(ChainState), cudaMemcpyDeviceToHost);
            ChainState &sol = h_chains[h_found];
            printf("\n*** [CUDA JACKPOT!!] SOLVED mode=%d nw=%d K=%d round=%d loss=%d ***\n",
                   mode, nw, K, r, sol.cur_loss);
            for (int t = 0; t < K; ++t) {
                uint16_t m10 = use_free ? h_free[sol.mask[t]] : sol.mask[t];
                printf("  T%02d: mask11=0x%03x u=0x%03x w=0x%03x\n", t, (int)(m10 << 1), (int)sol.u[t], (int)sol.w[t]);
            }
            fflush(stdout);
            free(h_chains); cudaFree(d_chains); cudaFree(d_found);
            return 0;
        }
        if (r % 10 == 0) {
            cudaMemcpy(h_chains, d_chains, N_CHAINS * sizeof(ChainState), cudaMemcpyDeviceToHost);
            int gbest = 999999;
            for (int i = 0; i < N_CHAINS; ++i) if (h_chains[i].best_loss < gbest) gbest = h_chains[i].best_loss;
            printf("  round %4d/%d | evals=%.2fB | best_loss=%d\n",
                   r, max_rounds, (double)r * N_CHAINS * STEPS_PER_LAUNCH / 1e9, gbest);
            fflush(stdout);
        }
    }
    free(h_chains); cudaFree(d_chains); cudaFree(d_found);
    return 0;
}
'''

if __name__ == "__main__":
    work = Path("/content/cuda_invnorm") if Path("/content").exists() else Path("/tmp/cuda_invnorm")
    work.mkdir(parents=True, exist_ok=True)
    cu = work / "pt_invnorm.cu"
    exe = work / "pt_invnorm"
    cu.write_text(CUDA_SRC)
    print("Compiling CUDA sm_75...", flush=True)
    subprocess.run(["nvcc", "-O3", "-arch=sm_75", str(cu), "-o", str(exe)], check=True)
    # Sweep R_5 (K=6, nw=4,5,6) then full 07b_InvNorm (K=13, nw=10,11,12)!
    for args in [
        ("0", "4", "6", "1", "60"),
        ("0", "5", "6", "1", "80"),
        ("0", "6", "6", "1", "80"),
        ("1", "10", "13", "1", "300"),
        ("1", "11", "13", "1", "300"),
        ("1", "12", "13", "1", "300"),
    ]:
        print(f"\n=== LAUNCHING {args} ===", flush=True)
        subprocess.run([str(exe), *args], check=True)
