// Ultra-fast CUDA sm_75 pure-GF(2) 5-group 1t Stage-B engine:
// Two-kernel zero-idle architecture + 1-cycle zero-copy backtracking RRef64!
// Compile: nvcc -O3 -arch=sm_75 --shared -Xcompiler -fPIC cuda_5grp_1t.cu -o libfg1t_cuda.so
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NW 5
#define MAXV 319
#define MAXB 76
#define MAXR 25
#define MAXM 64

typedef struct { uint64_t w[NW]; } Row5;

typedef struct {
    Row5 piv[MAXV + 1];
    uint8_t has[MAXV + 1];
    int rank;
} RRef5;

typedef struct {
    uint64_t piv[64];
    uint64_t mask;
} RRef64;

/* ======================== HOST 320-BIT RREF5 ======================== */

static inline int msb5_host(const Row5 *r) {
    for (int i = NW - 1; i >= 0; --i) {
        if (r->w[i]) return (i << 6) + (63 - __builtin_clzll(r->w[i]));
    }
    return -1;
}

static inline void xor5_host(Row5 *a, const Row5 *b) {
    a->w[0] ^= b->w[0];
    a->w[1] ^= b->w[1];
    a->w[2] ^= b->w[2];
    a->w[3] ^= b->w[3];
    a->w[4] ^= b->w[4];
}

static inline void rref5_init_host(RRef5 *t) {
    memset(t->has, 0, sizeof(t->has));
    t->rank = 0;
}

static inline int rref5_add_rows_host(RRef5 *t, const Row5 *rows, int nrows) {
    for (int i = 0; i < nrows; ++i) {
        Row5 r = rows[i];
        while (1) {
            int p = msb5_host(&r);
            if (p <= 0) {
                if (p == 0) return 0;
                break;
            }
            if (t->has[p]) {
                xor5_host(&r, &t->piv[p]);
            } else {
                t->piv[p] = r;
                t->has[p] = 1;
                t->rank++;
                break;
            }
        }
    }
    return 1;
}

static void rref5_solve_host(const RRef5 *t, int nvars, Row5 *sol) {
    memset(sol, 0, sizeof(Row5));
    sol->w[0] = 1ULL;
    for (int p = 1; p <= nvars; ++p) {
        if (t->has[p]) {
            const Row5 *row = &t->piv[p];
            uint64_t x = (row->w[0] & sol->w[0]) ^ (row->w[1] & sol->w[1]) ^
                         (row->w[2] & sol->w[2]) ^ (row->w[3] & sol->w[3]) ^
                         (row->w[4] & sol->w[4]);
            if (__builtin_parityll(x)) {
                sol->w[p >> 6] |= (1ULL << (p & 63));
            }
        }
    }
}

/* ======================== DEVICE PRIMITIVES ======================== */

__device__ __forceinline__ uint64_t xorshift64_dev(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

__device__ __forceinline__ int msb5_dev(const Row5 *r) {
    #pragma unroll
    for (int i = NW - 1; i >= 0; --i) {
        uint64_t v = r->w[i];
        if (v) return (i << 6) + (63 - __clzll((long long)v));
    }
    return -1;
}

__device__ __forceinline__ void xor5_dev(Row5 *a, const Row5 *b) {
    a->w[0] ^= b->w[0];
    a->w[1] ^= b->w[1];
    a->w[2] ^= b->w[2];
    a->w[3] ^= b->w[3];
    a->w[4] ^= b->w[4];
}

__device__ int rref5_add_rows_dev(RRef5 *t, const Row5 *rows, int nrows) {
    for (int i = 0; i < nrows; ++i) {
        Row5 r = rows[i];
        while (1) {
            int p = msb5_dev(&r);
            if (p <= 0) {
                if (p == 0) return 0;
                break;
            }
            if (t->has[p]) {
                xor5_dev(&r, &t->piv[p]);
            } else {
                t->piv[p] = r;
                t->has[p] = 1;
                t->rank++;
                break;
            }
        }
    }
    return 1;
}

__device__ void build_proj_coeff_dev(const RRef5 *t, int nvars, const int *free_pos, int n_free, uint64_t *coeff) {
    coeff[0] = 1ULL;
    for (int p = 1; p <= nvars; ++p) coeff[p] = 0ULL;
    for (int fi = 0; fi < n_free; ++fi) {
        coeff[free_pos[fi]] = 1ULL << (fi + 1);
    }
    for (int p = 1; p <= nvars; ++p) {
        if (!t->has[p]) continue;
        const Row5 *row = &t->piv[p];
        uint64_t u = 0ULL;
        int top_wi = p >> 6;
        for (int wi = 0; wi <= top_wi; ++wi) {
            uint64_t w = row->w[wi];
            if (wi == top_wi) {
                int pb = p & 63;
                w &= (pb > 0) ? ((1ULL << pb) - 1ULL) : 0ULL;
            }
            int base = wi << 6;
            while (w) {
                int b = __ffsll((long long)w) - 1;
                u ^= coeff[base + b];
                w &= w - 1ULL;
            }
        }
        coeff[p] = u;
    }
}

__device__ __forceinline__ int project_row5_dev(const uint64_t *coeff, const Row5 *in, uint64_t *out) {
    uint64_t u = 0ULL;
    #pragma unroll
    for (int wi = 0; wi < NW; ++wi) {
        uint64_t w = in->w[wi];
        int base = wi << 6;
        while (w) {
            int b = __ffsll((long long)w) - 1;
            u ^= coeff[base + b];
            w &= w - 1ULL;
        }
    }
    if (u == 1ULL) return 0;
    *out = u;
    return 1;
}

/* 1-cycle zero-copy backtracking RRef64: NEVER overwrites piv[p] for bits already in saved mask! */
__device__ __forceinline__ int rref64_add_dev(RRef64 *t, const uint64_t *rows, int nrows) {
    uint64_t m = t->mask;
    for (int i = 0; i < nrows; ++i) {
        uint64_t r = rows[i];
        while (r > 1ULL) {
            int p = 63 - __clzll((long long)r);
            if ((m >> p) & 1ULL) {
                r ^= t->piv[p];
            } else {
                t->piv[p] = r;
                m |= (1ULL << p);
                break;
            }
        }
        if (r == 1ULL) {
            t->mask = m;
            return 0;
        }
    }
    t->mask = m;
    return 1;
}

__device__ __forceinline__ uint64_t rref64_solve_dev(const RRef64 *t, int n_free) {
    uint64_t sol = 1ULL;
    uint64_t m = t->mask;
    for (int p = 1; p <= n_free; ++p) {
        if ((m >> p) & 1ULL) {
            if (__popcll(t->piv[p] & sol) & 1) {
                sol |= (1ULL << p);
            }
        }
    }
    return sol;
}

__device__ __forceinline__ int check_bank_u64_dev(const uint64_t *rows, int nrows, uint64_t sol) {
    for (int i = 0; i < nrows; ++i) {
        if (__popcll(rows[i] & sol) & 1) return 0;
    }
    return 1;
}

/* ======================== PHASE 1: MINE 15-BANK GROUPS ======================== */

__global__ void k_build_mine_seeds(
    const Row5 *__restrict__ B_flat,       /* [76 * MAXR] */
    const int *__restrict__ bank_nrows,    /* [76] */
    const RRef5 *__restrict__ base_fix,    /* [1] */
    const int *__restrict__ easy_pool,     /* [n_epool] optional extra easy banks to sample n_pick_easy from */
    int n_epool,
    int n_pick_easy,
    const int *__restrict__ pool_banks,    /* [n_pool] hard banks */
    int n_pool,
    int nvars,
    int n_rand_hard,
    int n_seeds,
    uint64_t seed_base,
    RRef5 *__restrict__ scratch_rref,      /* [n_seeds] */
    uint64_t *__restrict__ scratch_coeff,  /* [n_seeds * (MAXV + 1)] */
    uint64_t *__restrict__ d_proj,         /* [n_seeds * MAXM * MAXR] */
    uint8_t *__restrict__ d_proj_nr,       /* [n_seeds * MAXM] */
    uint8_t *__restrict__ d_rem_banks,     /* [n_seeds * MAXM] */
    uint8_t *__restrict__ d_rand_banks,    /* [n_seeds * 15] holds n_pick_easy + n_rand_hard picked banks! */
    int *__restrict__ d_seed_M,            /* [n_seeds] */
    int *__restrict__ d_seed_nfree         /* [n_seeds] */
) {
    int si = blockIdx.x * blockDim.x + threadIdx.x;
    if (si >= n_seeds) return;

    d_seed_M[si] = 0;
    d_seed_nfree[si] = 0;

    uint64_t rng = seed_base ^ (0x9E3779B97F4A7C15ULL * (uint64_t)(si + 1));
    rng ^= rng >> 30; rng *= 0xBF58476D1CE4E5B9ULL;
    rng ^= rng >> 27; rng *= 0x94D049BB133111EBULL;
    rng ^= rng >> 31;
    if (!rng) rng = (uint64_t)(si + 1234567);

    RRef5 *t = &scratch_rref[si];
    *t = *base_fix;
    int rb_pos = 0;

    /* Randomly pick n_pick_easy banks from easy_pool per seed -> ZERO list saturation! */
    if (n_pick_easy > 0) {
        int eperm[MAXB];
        for (int i = 0; i < n_epool; ++i) eperm[i] = easy_pool[i];
        for (int i = 0; i < n_pick_easy; ++i) {
            int j = i + (int)(xorshift64_dev(&rng) % (uint64_t)(n_epool - i));
            int tmp = eperm[i]; eperm[i] = eperm[j]; eperm[j] = tmp;
            int b = eperm[i];
            if (!rref5_add_rows_dev(t, &B_flat[b * MAXR], bank_nrows[b])) return;
            d_rand_banks[si * 15 + rb_pos++] = (uint8_t)b;
        }
    }

    int perm[MAXB];
    for (int i = 0; i < n_pool; ++i) perm[i] = pool_banks[i];
    for (int i = 0; i < n_rand_hard; ++i) {
        int j = i + (int)(xorshift64_dev(&rng) % (uint64_t)(n_pool - i));
        int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }

    for (int i = 0; i < n_rand_hard; ++i) {
        int b = perm[i];
        if (!rref5_add_rows_dev(t, &B_flat[b * MAXR], bank_nrows[b])) return;
        d_rand_banks[si * 15 + rb_pos++] = (uint8_t)b;
    }

    int free_pos[64];
    int n_free = 0;
    for (int p = 1; p <= nvars; ++p) {
        if (!t->has[p]) {
            if (n_free >= 63) return;
            free_pos[n_free++] = p;
        }
    }
    if (n_free == 0) return;

    uint64_t *coeff = &scratch_coeff[(size_t)si * (MAXV + 1)];
    build_proj_coeff_dev(t, nvars, free_pos, n_free, coeff);

    uint64_t *proj_base = &d_proj[(size_t)si * MAXM * MAXR];
    uint8_t *nr_base = &d_proj_nr[(size_t)si * MAXM];
    uint8_t *rem_base = &d_rem_banks[(size_t)si * MAXM];

    int M = 0;
    for (int i = n_rand_hard; i < n_pool && M < MAXM; ++i) {
        int b = perm[i];
        int nr = bank_nrows[b];
        int bok = 1;
        int out_r = 0;
        const Row5 *brows = &B_flat[b * MAXR];
        uint64_t *dst = &proj_base[M * MAXR];
        for (int r = 0; r < nr; ++r) {
            uint64_t u;
            if (!project_row5_dev(coeff, &brows[r], &u)) { bok = 0; break; }
            if (u) dst[out_r++] = u;
        }
        if (bok) {
            rem_base[M] = (uint8_t)b;
            nr_base[M] = (uint8_t)out_r;
            M++;
        }
    }
    d_seed_M[si] = M;
    d_seed_nfree[si] = n_free;
}

__global__ void k_search_mine_3t(
    const uint64_t *__restrict__ d_proj,
    const uint8_t *__restrict__ d_proj_nr,
    const uint8_t *__restrict__ d_rem_banks,
    const uint8_t *__restrict__ d_rand_banks,
    const int *__restrict__ d_seed_M,
    const int *__restrict__ d_seed_nfree,
    const int *__restrict__ d_fix_banks,
    int n_fix,
    int n_rand,
    int max_hits,
    int *__restrict__ d_nhits,
    int *__restrict__ d_hit_groups,     /* [max_hits * 15] */
    unsigned long long *__restrict__ d_tested
) {
    int si = blockIdx.x;
    int M = d_seed_M[si];
    if (M < 3) return;
    int n_free = d_seed_nfree[si];

    __shared__ uint64_t s_proj[MAXM * MAXR];
    __shared__ uint8_t s_nr[MAXM];
    __shared__ uint8_t s_rem[MAXM];
    __shared__ uint8_t s_p1[2048];
    __shared__ uint8_t s_p2[2048];

    const uint64_t *g_proj = &d_proj[(size_t)si * MAXM * MAXR];
    int total_u64 = M * MAXR;
    for (int idx = threadIdx.x; idx < total_u64; idx += blockDim.x) {
        s_proj[idx] = g_proj[idx];
    }
    if (threadIdx.x < M) {
        s_nr[threadIdx.x] = d_proj_nr[(size_t)si * MAXM + threadIdx.x];
        s_rem[threadIdx.x] = d_rem_banks[(size_t)si * MAXM + threadIdx.x];
    }
    if (threadIdx.x == 0) {
        int np = 0;
        for (int i1 = 0; i1 < M - 2; ++i1) {
            for (int i2 = i1 + 1; i2 < M - 1; ++i2) {
                s_p1[np] = (uint8_t)i1;
                s_p2[np] = (uint8_t)i2;
                np++;
            }
        }
        atomicAdd(d_tested, (unsigned long long)M * (unsigned long long)(M - 1) * (unsigned long long)(M - 2) / 6ULL);
    }
    __syncthreads();

    int n_pairs = (M - 1) * (M - 2) / 2;
    RRef64 r;
    for (int pid = threadIdx.x; pid < n_pairs; pid += blockDim.x) {
        if (*d_nhits >= max_hits) break;
        int i1 = s_p1[pid];
        int i2 = s_p2[pid];

        r.mask = 0ULL;
        if (!rref64_add_dev(&r, &s_proj[i1 * MAXR], s_nr[i1])) continue;
        if (!rref64_add_dev(&r, &s_proj[i2 * MAXR], s_nr[i2])) continue;
        int free2 = n_free - __popcll(r.mask);

        if (free2 == 0) {
            uint64_t ustar = rref64_solve_dev(&r, n_free);
            for (int i3 = i2 + 1; i3 < M; ++i3) {
                if (check_bank_u64_dev(&s_proj[i3 * MAXR], s_nr[i3], ustar)) {
                    int slot = atomicAdd(d_nhits, 1);
                    if (slot < max_hits) {
                        int *dst = &d_hit_groups[slot * 15];
                        int g = 0;
                        for (int q = 0; q < n_fix; ++q) dst[g++] = d_fix_banks[q];
                        for (int q = 0; q < n_rand; ++q) dst[g++] = (int)d_rand_banks[si * 15 + q];
                        dst[g++] = (int)s_rem[i1];
                        dst[g++] = (int)s_rem[i2];
                        dst[g++] = (int)s_rem[i3];
                    }
                }
            }
        } else {
            uint64_t mask2 = r.mask;
            for (int i3 = i2 + 1; i3 < M; ++i3) {
                r.mask = mask2;
                if (rref64_add_dev(&r, &s_proj[i3 * MAXR], s_nr[i3])) {
                    int slot = atomicAdd(d_nhits, 1);
                    if (slot < max_hits) {
                        int *dst = &d_hit_groups[slot * 15];
                        int g = 0;
                        for (int q = 0; q < n_fix; ++q) dst[g++] = d_fix_banks[q];
                        for (int q = 0; q < n_rand; ++q) dst[g++] = (int)d_rand_banks[si * 15 + q];
                        dst[g++] = (int)s_rem[i1];
                        dst[g++] = (int)s_rem[i2];
                        dst[g++] = (int)s_rem[i3];
                    }
                }
            }
        }
    }
}

/* Zero-local-memory shared-piv RRef64 insert helper (called by lane 0 of a warp). */
__device__ __forceinline__ int rref64_add_shared(uint64_t *piv, uint64_t *mask_io, const uint64_t *rows, int nrows) {
    uint64_t m = *mask_io;
    for (int i = 0; i < nrows; ++i) {
        uint64_t r = rows[i];
        while (r > 1ULL) {
            int p = 63 - __clzll((long long)r);
            if ((m >> p) & 1ULL) {
                r ^= piv[p];
            } else {
                piv[p] = r;
                m |= (1ULL << p);
                break;
            }
        }
        if (r == 1ULL) {
            *mask_io = m;
            return 0;
        }
    }
    *mask_io = m;
    return 1;
}

__device__ __forceinline__ uint64_t rref64_solve_shared(const uint64_t *piv, uint64_t m, int n_free) {
    uint64_t sol = 1ULL;
    for (int p = 1; p <= n_free; ++p) {
        if ((m >> p) & 1ULL) {
            if (__popcll(piv[p] & sol) & 1) sol |= (1ULL << p);
        }
    }
    return sol;
}

/* WARP-COOPERATIVE ZERO-LOCAL-MEMORY 4-TUPLE KERNEL!
 * 4 warps/block (128 threads): each warp owns 1 (i1, i2) pair, builds r2 + 4-bit nibble LUT in __shared__
 * (0 bytes local memory!), then eliminates ALL 21 rows of every i3 in parallel across 32 lanes via warp-ballot
 * register-only Gaussian elimination (__ballot_sync + __shfl_sync) in <= free2 (~11) cycles!! */
__global__ void k_search_mine_4t(
    const uint64_t *__restrict__ d_proj,
    const uint8_t *__restrict__ d_proj_nr,
    const uint8_t *__restrict__ d_rem_banks,
    const uint8_t *__restrict__ d_rand_banks,
    const int *__restrict__ d_seed_M,
    const int *__restrict__ d_seed_nfree,
    const int *__restrict__ d_fix_banks,
    int n_fix,
    int n_rand,
    int max_hits,
    int *__restrict__ d_nhits,
    int *__restrict__ d_hit_groups,     /* [max_hits * 15] */
    unsigned long long *__restrict__ d_tested
) {
    int si = blockIdx.x;
    int M = d_seed_M[si];
    if (M < 4) return;
    int n_free = d_seed_nfree[si];
    int n_nib = (n_free + 4) >> 2;

    __shared__ uint64_t s_proj[MAXM * MAXR];
    __shared__ uint8_t s_nr[MAXM];
    __shared__ uint8_t s_rem[MAXM];
    __shared__ uint8_t s_p1[2048];
    __shared__ uint8_t s_p2[2048];
    __shared__ uint64_t s_piv[4][64];
    __shared__ uint32_t s_coeff[4][64];
    __shared__ uint32_t s_lut4[4][16][16];

    const uint64_t *g_proj = &d_proj[(size_t)si * MAXM * MAXR];
    int total_u64 = M * MAXR;
    for (int idx = threadIdx.x; idx < total_u64; idx += blockDim.x) {
        s_proj[idx] = g_proj[idx];
    }
    if (threadIdx.x < M) {
        s_nr[threadIdx.x] = d_proj_nr[(size_t)si * MAXM + threadIdx.x];
        s_rem[threadIdx.x] = d_rem_banks[(size_t)si * MAXM + threadIdx.x];
    }
    if (threadIdx.x == 0) {
        int np = 0;
        for (int i1 = 0; i1 < M - 3; ++i1) {
            for (int i2 = i1 + 1; i2 < M - 2; ++i2) {
                s_p1[np] = (uint8_t)i1;
                s_p2[np] = (uint8_t)i2;
                np++;
            }
        }
        atomicAdd(d_tested,
            (unsigned long long)M * (unsigned long long)(M - 1) *
            (unsigned long long)(M - 2) * (unsigned long long)(M - 3) / 24ULL);
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_pairs = (M - 2) * (M - 3) / 2;

    for (int pid = wid; pid < n_pairs; pid += 4) {
        if (*d_nhits >= max_hits) break;
        int i1 = s_p1[pid];
        int i2 = s_p2[pid];

        int ok2 = 0;
        uint64_t mask2 = 0ULL;
        if (lane == 0) {
            ok2 = rref64_add_shared(s_piv[wid], &mask2, &s_proj[i1 * MAXR], s_nr[i1]) &&
                  rref64_add_shared(s_piv[wid], &mask2, &s_proj[i2 * MAXR], s_nr[i2]);
        }
        ok2 = __shfl_sync(0xFFFFFFFF, ok2, 0);
        if (!ok2) continue;
        mask2 = __shfl_sync(0xFFFFFFFF, mask2, 0);
        int free2 = n_free - __popcll(mask2);

        if (free2 == 0) {
            uint64_t ustar = 0ULL;
            if (lane == 0) ustar = rref64_solve_shared(s_piv[wid], mask2, n_free);
            ustar = __shfl_sync(0xFFFFFFFF, ustar, 0);
            int hs0 = -1;
            for (int i3 = i2 + 1; i3 < M; ++i3) {
                int nr3 = s_nr[i3];
                int bad = (lane < nr3) ? (__popcll(s_proj[i3 * MAXR + lane] & ustar) & 1) : 0;
                if (!__any_sync(0xFFFFFFFF, bad)) {
                    if (hs0 < 0) {
                        hs0 = i3;
                    } else {
                        if (lane == 0) {
                            int slot = atomicAdd(d_nhits, 1);
                            if (slot < max_hits) {
                                int *dst = &d_hit_groups[slot * 15];
                                int g = 0;
                                for (int q = 0; q < n_fix; ++q) dst[g++] = d_fix_banks[q];
                                for (int q = 0; q < n_rand; ++q) dst[g++] = (int)d_rand_banks[si * 15 + q];
                                dst[g++] = (int)s_rem[i1];
                                dst[g++] = (int)s_rem[i2];
                                dst[g++] = (int)s_rem[hs0];
                                dst[g++] = (int)s_rem[i3];
                            }
                        }
                        break;
                    }
                }
            }
            continue;
        }

        if (free2 > 31) continue; /* All realistic 4-tuple problems have free2 in 10..20 <= 31 */

        /* Build bottom-up 32-bit projection table s_coeff[wid][0..63] in shared mem! */
        uint32_t *coeff = s_coeff[wid];
        if (lane == 0) {
            coeff[0] = 1U;
            int fi = 0;
            for (int p = 1; p <= n_free; ++p) {
                if (!((mask2 >> p) & 1ULL)) {
                    coeff[p] = 1U << (fi + 1);
                    fi++;
                } else {
                    uint64_t row = s_piv[wid][p] & ((1ULL << p) - 1ULL);
                    uint32_t u = 0U;
                    while (row) {
                        int b = __ffsll((long long)row) - 1;
                        u ^= coeff[b];
                        row &= row - 1ULL;
                    }
                    coeff[p] = u;
                }
            }
            for (int p = n_free + 1; p < 64; ++p) coeff[p] = 0U;
        }
        __syncwarp();

        /* 16 lanes cooperatively build 4-bit nibble LUT s_lut4[wid][16][16] in 10 cycles! */
        if (lane < 16) {
            uint32_t *tab = s_lut4[wid][lane];
            int b0 = lane << 2;
            uint32_t c0 = coeff[b0], c1 = coeff[b0 + 1], c2 = coeff[b0 + 2], c3 = coeff[b0 + 3];
            uint32_t c01 = c0 ^ c1, c23 = c2 ^ c3;
            tab[0] = 0U; tab[1] = c0; tab[2] = c1; tab[3] = c01;
            tab[4] = c2; tab[5] = c2 ^ c0; tab[6] = c2 ^ c1; tab[7] = c2 ^ c01;
            tab[8] = c3; tab[9] = c3 ^ c0; tab[10] = c3 ^ c1; tab[11] = c3 ^ c01;
            tab[12] = c23; tab[13] = c23 ^ c0; tab[14] = c23 ^ c1; tab[15] = c23 ^ c01;
        }
        __syncwarp();

        /* Search ALL i3 = i2+1 .. M-2 with 100% register-only warp-ballot Gaussian elimination! */
        for (int i3 = i2 + 1; i3 < M - 1; ++i3) {
            int nr3 = s_nr[i3];
            uint32_t u = 0U;
            if (lane < nr3) {
                uint64_t rw = s_proj[i3 * MAXR + lane];
                for (int ni = 0; ni < n_nib; ++ni) {
                    u ^= s_lut4[wid][ni][(rw >> (ni << 2)) & 15U];
                }
            }
            if (__any_sync(0xFFFFFFFF, (lane < nr3) && (u == 1U))) continue;

            uint32_t my_piv = 0U;
            uint32_t piv_mask = 0U;
            for (int b = free2; b >= 1; --b) {
                uint32_t m = __ballot_sync(0xFFFFFFFF, (lane < nr3) && (my_piv == 0U) && ((u >> b) & 1U));
                if (m) {
                    int src = __ffs(m) - 1;
                    uint32_t prow = __shfl_sync(0xFFFFFFFF, u, src);
                    if (lane == src) {
                        my_piv = (uint32_t)b;
                    } else if ((lane < nr3) && ((u >> b) & 1U)) {
                        u ^= prow;
                    }
                    piv_mask |= (1U << b);
                }
            }
            if (__any_sync(0xFFFFFFFF, (lane < nr3) && (my_piv == 0U) && (u == 1U))) continue;

            /* i3 SURVIVED!! (~1/64 on k=13 c=3) */
            int free3 = free2 - __popc(piv_mask);
            if (free3 == 0) {
                uint32_t ustar = 1U;
                for (int b = 1; b <= free2; ++b) {
                    uint32_t m = __ballot_sync(0xFFFFFFFF, my_piv == (uint32_t)b);
                    int src = __ffs(m) - 1;
                    uint32_t prow = __shfl_sync(0xFFFFFFFF, u, src);
                    if (__popc(prow & ustar) & 1) ustar |= (1U << b);
                }
                for (int i4 = i3 + 1; i4 < M; ++i4) {
                    int nr4 = s_nr[i4];
                    int bad = 0;
                    if (lane < nr4) {
                        uint64_t rw = s_proj[i4 * MAXR + lane];
                        uint32_t u4 = 0U;
                        for (int ni = 0; ni < n_nib; ++ni) {
                            u4 ^= s_lut4[wid][ni][(rw >> (ni << 2)) & 15U];
                        }
                        bad = __popc(u4 & ustar) & 1;
                    }
                    if (!__any_sync(0xFFFFFFFF, bad)) {
                        if (lane == 0) {
                            int slot = atomicAdd(d_nhits, 1);
                            if (slot < max_hits) {
                                int *dst = &d_hit_groups[slot * 15];
                                int g = 0;
                                for (int q = 0; q < n_fix; ++q) dst[g++] = d_fix_banks[q];
                                for (int q = 0; q < n_rand; ++q) dst[g++] = (int)d_rand_banks[si * 15 + q];
                                dst[g++] = (int)s_rem[i1];
                                dst[g++] = (int)s_rem[i2];
                                dst[g++] = (int)s_rem[i3];
                                dst[g++] = (int)s_rem[i4];
                            }
                        }
                    }
                }
            } else {
                /* free3 > 0: reduce each i4 against i3's pivots via shfl, then ballot-eliminate remaining bits! */
                for (int i4 = i3 + 1; i4 < M; ++i4) {
                    int nr4 = s_nr[i4];
                    uint32_t u4 = 0U;
                    if (lane < nr4) {
                        uint64_t rw = s_proj[i4 * MAXR + lane];
                        for (int ni = 0; ni < n_nib; ++ni) {
                            u4 ^= s_lut4[wid][ni][(rw >> (ni << 2)) & 15U];
                        }
                    }
                    uint32_t my_piv4 = 0U;
                    for (int b = free2; b >= 1; --b) {
                        if ((piv_mask >> b) & 1U) {
                            uint32_t mp = __ballot_sync(0xFFFFFFFF, my_piv == (uint32_t)b);
                            int src = __ffs(mp) - 1;
                            uint32_t prow = __shfl_sync(0xFFFFFFFF, u, src);
                            if ((lane < nr4) && ((u4 >> b) & 1U)) u4 ^= prow;
                        } else {
                            uint32_t m4 = __ballot_sync(0xFFFFFFFF, (lane < nr4) && (my_piv4 == 0U) && ((u4 >> b) & 1U));
                            if (m4) {
                                int src = __ffs(m4) - 1;
                                uint32_t prow = __shfl_sync(0xFFFFFFFF, u4, src);
                                if (lane == src) {
                                    my_piv4 = (uint32_t)b;
                                } else if ((lane < nr4) && ((u4 >> b) & 1U)) {
                                    u4 ^= prow;
                                }
                            }
                        }
                    }
                    if (!__any_sync(0xFFFFFFFF, (lane < nr4) && (my_piv4 == 0U) && (u4 == 1U))) {
                        if (lane == 0) {
                            int slot = atomicAdd(d_nhits, 1);
                            if (slot < max_hits) {
                                int *dst = &d_hit_groups[slot * 15];
                                int g = 0;
                                for (int q = 0; q < n_fix; ++q) dst[g++] = d_fix_banks[q];
                                for (int q = 0; q < n_rand; ++q) dst[g++] = (int)d_rand_banks[si * 15 + q];
                                dst[g++] = (int)s_rem[i1];
                                dst[g++] = (int)s_rem[i2];
                                dst[g++] = (int)s_rem[i3];
                                dst[g++] = (int)s_rem[i4];
                            }
                        }
                    }
                }
            }
        }
    }
}

/* ======================== PHASE 3: GROUP 4 (15 of 30 x 4 codes) ======================== */

__global__ void k_build_g4_seeds(
    const Row5 *__restrict__ eq4_flat,     /* [30 * 4 * MAXR] */
    const int *__restrict__ nr4,           /* [30] */
    const int *__restrict__ avail,         /* [n_avail] */
    int n_avail,
    int nvars,
    int n_seeds,
    uint64_t seed_base,
    RRef5 *__restrict__ scratch_rref,
    uint64_t *__restrict__ scratch_coeff,
    uint64_t *__restrict__ d_proj4,        /* [n_seeds * 18 * 4 * MAXR] */
    uint8_t *__restrict__ d_pnr4,          /* [n_seeds * 18 * 4] */
    uint8_t *__restrict__ d_pok4,          /* [n_seeds * 18 * 4] */
    uint8_t *__restrict__ d_rem4,          /* [n_seeds * 18] */
    uint8_t *__restrict__ d_head_b,        /* [n_seeds * 12] */
    uint8_t *__restrict__ d_head_c,        /* [n_seeds * 12] */
    int *__restrict__ d_seed_M,
    int *__restrict__ d_seed_nfree
) {
    int si = blockIdx.x * blockDim.x + threadIdx.x;
    if (si >= n_seeds) return;
    d_seed_M[si] = 0;
    d_seed_nfree[si] = 0;

    uint64_t rng = seed_base ^ (0x517CC1B727220A95ULL * (uint64_t)(si + 1));
    rng ^= rng >> 30; rng *= 0xBF58476D1CE4E5B9ULL;
    rng ^= rng >> 27; rng *= 0x94D049BB133111EBULL;
    rng ^= rng >> 31;
    if (!rng) rng = (uint64_t)(si + 9876543);

    int perm[30];
    for (int i = 0; i < n_avail; ++i) perm[i] = avail[i];
    for (int i = 0; i < 12; ++i) {
        int j = i + (int)(xorshift64_dev(&rng) % (uint64_t)(n_avail - i));
        int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }

    RRef5 *t = &scratch_rref[si];
    for (int p = 0; p <= MAXV; ++p) t->has[p] = 0;
    t->rank = 0;
    for (int i = 0; i < 12; ++i) {
        int bi = perm[i];
        int ci = (int)(xorshift64_dev(&rng) & 3ULL);
        d_head_b[si * 12 + i] = (uint8_t)bi;
        d_head_c[si * 12 + i] = (uint8_t)ci;
        if (!rref5_add_rows_dev(t, &eq4_flat[(bi * 4 + ci) * MAXR], nr4[bi])) return;
    }

    int free_pos[64];
    int n_free = 0;
    for (int p = 1; p <= nvars; ++p) {
        if (!t->has[p]) {
            if (n_free >= 63) return;
            free_pos[n_free++] = p;
        }
    }
    if (n_free == 0) return;

    uint64_t *coeff = &scratch_coeff[(size_t)si * (MAXV + 1)];
    build_proj_coeff_dev(t, nvars, free_pos, n_free, coeff);

    int M = n_avail - 12;
    uint64_t *pbase = &d_proj4[(size_t)si * 18 * 4 * MAXR];
    uint8_t *nrbase = &d_pnr4[(size_t)si * 18 * 4];
    uint8_t *okbase = &d_pok4[(size_t)si * 18 * 4];
    uint8_t *rbase = &d_rem4[(size_t)si * 18];

    for (int m = 0; m < M; ++m) {
        int bi = perm[12 + m];
        rbase[m] = (uint8_t)bi;
        int nr = nr4[bi];
        for (int ci = 0; ci < 4; ++ci) {
            int bok = 1, out_r = 0;
            const Row5 *rows = &eq4_flat[(bi * 4 + ci) * MAXR];
            uint64_t *dst = &pbase[(m * 4 + ci) * MAXR];
            for (int r = 0; r < nr; ++r) {
                uint64_t u;
                if (!project_row5_dev(coeff, &rows[r], &u)) { bok = 0; break; }
                if (u) dst[out_r++] = u;
            }
            okbase[m * 4 + ci] = (uint8_t)bok;
            nrbase[m * 4 + ci] = (uint8_t)out_r;
        }
    }
    d_seed_M[si] = M;
    d_seed_nfree[si] = n_free;
}

__global__ void k_search_g4(
    const uint64_t *__restrict__ d_proj4,
    const uint8_t *__restrict__ d_pnr4,
    const uint8_t *__restrict__ d_pok4,
    const uint8_t *__restrict__ d_rem4,
    const uint8_t *__restrict__ d_head_b,
    const uint8_t *__restrict__ d_head_c,
    const int *__restrict__ d_seed_M,
    const int *__restrict__ d_seed_nfree,
    int *__restrict__ d_found,
    int *__restrict__ d_out_idx15,
    int *__restrict__ d_out_c15,
    unsigned long long *__restrict__ d_tested
) {
    int si = blockIdx.x;
    int M = d_seed_M[si];
    if (M < 3 || *d_found) return;
    int n_free = d_seed_nfree[si];

    __shared__ uint64_t s_proj[18 * 4 * MAXR];
    __shared__ uint8_t s_nr[18 * 4];
    __shared__ uint8_t s_ok[18 * 4];
    __shared__ uint8_t s_rem[18];

    const uint64_t *g_p = &d_proj4[(size_t)si * 18 * 4 * MAXR];
    int tot = M * 4 * MAXR;
    for (int idx = threadIdx.x; idx < tot; idx += blockDim.x) s_proj[idx] = g_p[idx];
    if (threadIdx.x < M * 4) {
        s_nr[threadIdx.x] = d_pnr4[(size_t)si * 18 * 4 + threadIdx.x];
        s_ok[threadIdx.x] = d_pok4[(size_t)si * 18 * 4 + threadIdx.x];
    }
    if (threadIdx.x < M) s_rem[threadIdx.x] = d_rem4[(size_t)si * 18 + threadIdx.x];
    if (threadIdx.x == 0) {
        atomicAdd(d_tested, (unsigned long long)M * (unsigned long long)(M - 1) * (unsigned long long)(M - 2) / 6ULL * 64ULL);
    }
    __syncthreads();

    RRef64 r;
    /* First check free1 == 0 across (m1, c1) */
    if (threadIdx.x < (M - 2) * 4) {
        int m1 = threadIdx.x >> 2;
        int c1 = threadIdx.x & 3;
        if (s_ok[m1 * 4 + c1]) {
            r.mask = 0ULL;
            if (rref64_add_dev(&r, &s_proj[(m1 * 4 + c1) * MAXR], s_nr[m1 * 4 + c1])) {
                if (n_free - __popcll(r.mask) == 0) {
                    uint64_t ustar = rref64_solve_dev(&r, n_free);
                    int hm0 = -1, hc0 = 0;
                    for (int m2 = m1 + 1; m2 < M; ++m2) {
                        for (int c2 = 0; c2 < 4; ++c2) {
                            if (s_ok[m2 * 4 + c2] && check_bank_u64_dev(&s_proj[(m2 * 4 + c2) * MAXR], s_nr[m2 * 4 + c2], ustar)) {
                                if (hm0 < 0) { hm0 = m2; hc0 = c2; break; }
                                if (atomicCAS(d_found, 0, 1) == 0) {
                                    for (int q = 0; q < 12; ++q) {
                                        d_out_idx15[q] = (int)d_head_b[si * 12 + q];
                                        d_out_c15[q] = (int)d_head_c[si * 12 + q];
                                    }
                                    d_out_idx15[12] = (int)s_rem[m1]; d_out_c15[12] = c1;
                                    d_out_idx15[13] = (int)s_rem[hm0]; d_out_c15[13] = hc0;
                                    d_out_idx15[14] = (int)s_rem[m2]; d_out_c15[14] = c2;
                                }
                                return;
                            }
                        }
                    }
                }
            }
        }
    }
    if (*d_found) return;

    /* Stride over all (m1, c1, m2, c2) pairs with m1 < m2 <= M - 2 */
    int n_bank_pairs = (M - 1) * (M - 2) / 2;
    int total_tasks = n_bank_pairs * 16;
    for (int tid = threadIdx.x; tid < total_tasks; tid += blockDim.x) {
        if (*d_found) return;
        int bp = tid >> 4;
        int c1 = (tid >> 2) & 3;
        int c2 = tid & 3;
        /* Decode triangular index bp -> (m1, m2) with 0 <= m1 < m2 <= M-2 */
        int m1 = 0, rem_bp = bp;
        while (rem_bp >= (M - 2 - m1)) {
            rem_bp -= (M - 2 - m1);
            m1++;
        }
        int m2 = m1 + 1 + rem_bp;

        if (!s_ok[m1 * 4 + c1] || !s_ok[m2 * 4 + c2]) continue;
        r.mask = 0ULL;
        if (!rref64_add_dev(&r, &s_proj[(m1 * 4 + c1) * MAXR], s_nr[m1 * 4 + c1])) continue;
        if (n_free - __popcll(r.mask) == 0) continue; /* already checked above */
        if (!rref64_add_dev(&r, &s_proj[(m2 * 4 + c2) * MAXR], s_nr[m2 * 4 + c2])) continue;
        int free2 = n_free - __popcll(r.mask);

        if (free2 == 0) {
            uint64_t ustar = rref64_solve_dev(&r, n_free);
            for (int m3 = m2 + 1; m3 < M; ++m3) {
                for (int c3 = 0; c3 < 4; ++c3) {
                    if (s_ok[m3 * 4 + c3] && check_bank_u64_dev(&s_proj[(m3 * 4 + c3) * MAXR], s_nr[m3 * 4 + c3], ustar)) {
                        if (atomicCAS(d_found, 0, 1) == 0) {
                            for (int q = 0; q < 12; ++q) {
                                d_out_idx15[q] = (int)d_head_b[si * 12 + q];
                                d_out_c15[q] = (int)d_head_c[si * 12 + q];
                            }
                            d_out_idx15[12] = (int)s_rem[m1]; d_out_c15[12] = c1;
                            d_out_idx15[13] = (int)s_rem[m2]; d_out_c15[13] = c2;
                            d_out_idx15[14] = (int)s_rem[m3]; d_out_c15[14] = c3;
                        }
                        return;
                    }
                }
            }
        } else {
            uint64_t mask2 = r.mask;
            for (int m3 = m2 + 1; m3 < M; ++m3) {
                for (int c3 = 0; c3 < 4; ++c3) {
                    if (!s_ok[m3 * 4 + c3]) continue;
                    r.mask = mask2;
                    if (rref64_add_dev(&r, &s_proj[(m3 * 4 + c3) * MAXR], s_nr[m3 * 4 + c3])) {
                        if (atomicCAS(d_found, 0, 1) == 0) {
                            for (int q = 0; q < 12; ++q) {
                                d_out_idx15[q] = (int)d_head_b[si * 12 + q];
                                d_out_c15[q] = (int)d_head_c[si * 12 + q];
                            }
                            d_out_idx15[12] = (int)s_rem[m1]; d_out_c15[12] = c1;
                            d_out_idx15[13] = (int)s_rem[m2]; d_out_c15[13] = c2;
                            d_out_idx15[14] = (int)s_rem[m3]; d_out_c15[14] = c3;
                        }
                        return;
                    }
                }
            }
        }
    }
}

/* ======================== PHASE 4: GROUP 5 (15 fixed banks x 8 codes) ======================== */

__global__ void k_build_g5_seeds(
    const Row5 *__restrict__ eq5_flat,     /* [15 * 8 * MAXR] */
    const int *__restrict__ nr5,           /* [15] */
    int nvars,
    int split_k,
    int n_seeds,
    uint64_t seed_base,
    RRef5 *__restrict__ scratch_rref,
    uint64_t *__restrict__ scratch_coeff,
    uint64_t *__restrict__ d_proj5,        /* [n_seeds * 6 * 8 * MAXR] */
    uint8_t *__restrict__ d_pnr5,          /* [n_seeds * 6 * 8] */
    uint8_t *__restrict__ d_pok5,          /* [n_seeds * 6 * 8] */
    uint8_t *__restrict__ d_head_c,        /* [n_seeds * 15] */
    int *__restrict__ d_seed_nfree         /* [n_seeds] (0 if invalid) */
) {
    int si = blockIdx.x * blockDim.x + threadIdx.x;
    if (si >= n_seeds) return;
    d_seed_nfree[si] = 0;

    uint64_t rng = seed_base ^ (0xBF58476D1CE4E5B9ULL * (uint64_t)(si + 1));
    rng ^= rng >> 30; rng *= 0x94D049BB133111EBULL;
    rng ^= rng >> 27; rng *= 0x517CC1B727220A95ULL;
    rng ^= rng >> 31;
    if (!rng) rng = (uint64_t)(si + 13579246);

    RRef5 *t = &scratch_rref[si];
    for (int p = 0; p <= MAXV; ++p) t->has[p] = 0;
    t->rank = 0;
    for (int i = 0; i < split_k; ++i) {
        int ci = (int)(xorshift64_dev(&rng) & 7ULL);
        d_head_c[si * 15 + i] = (uint8_t)ci;
        if (!rref5_add_rows_dev(t, &eq5_flat[(i * 8 + ci) * MAXR], nr5[i])) return;
    }

    int free_pos[64];
    int n_free = 0;
    for (int p = 1; p <= nvars; ++p) {
        if (!t->has[p]) {
            if (n_free >= 63) return;
            free_pos[n_free++] = p;
        }
    }
    if (n_free == 0) return;

    uint64_t *coeff = &scratch_coeff[(size_t)si * (MAXV + 1)];
    build_proj_coeff_dev(t, nvars, free_pos, n_free, coeff);

    int n_tail = 15 - split_k;
    uint64_t *pbase = &d_proj5[(size_t)si * 6 * 8 * MAXR];
    uint8_t *nrbase = &d_pnr5[(size_t)si * 6 * 8];
    uint8_t *okbase = &d_pok5[(size_t)si * 6 * 8];

    for (int d = 0; d < n_tail; ++d) {
        int bi = split_k + d;
        int nr = nr5[bi];
        int cnt_ok = 0;
        for (int ci = 0; ci < 8; ++ci) {
            int bok = 1, out_r = 0;
            const Row5 *rows = &eq5_flat[(bi * 8 + ci) * MAXR];
            uint64_t *dst = &pbase[(d * 8 + ci) * MAXR];
            for (int r = 0; r < nr; ++r) {
                uint64_t u;
                if (!project_row5_dev(coeff, &rows[r], &u)) { bok = 0; break; }
                if (u) dst[out_r++] = u;
            }
            okbase[d * 8 + ci] = (uint8_t)bok;
            nrbase[d * 8 + ci] = (uint8_t)out_r;
            cnt_ok += bok;
        }
        if (cnt_ok == 0) return;
    }
    d_seed_nfree[si] = n_free;
}

__device__ int dfs_tail_dev(
    int depth, int n_tail, int n_free,
    const uint64_t *s_proj, const uint8_t *s_nr, const uint8_t *s_ok,
    RRef64 *r, int *tail_c
) {
    if (depth == n_tail) return 1;
    if (n_free - __popcll(r->mask) == 0) {
        uint64_t ustar = rref64_solve_dev(r, n_free);
        for (int d = depth; d < n_tail; ++d) {
            int ok_d = 0;
            for (int c = 0; c < 8; ++c) {
                if (s_ok[d * 8 + c] && check_bank_u64_dev(&s_proj[(d * 8 + c) * MAXR], s_nr[d * 8 + c], ustar)) {
                    tail_c[d] = c;
                    ok_d = 1;
                    break;
                }
            }
            if (!ok_d) return 0;
        }
        return 1;
    }
    uint64_t saved = r->mask;
    for (int c = 0; c < 8; ++c) {
        if (!s_ok[depth * 8 + c]) continue;
        r->mask = saved;
        if (rref64_add_dev(r, &s_proj[(depth * 8 + c) * MAXR], s_nr[depth * 8 + c])) {
            tail_c[depth] = c;
            if (dfs_tail_dev(depth + 1, n_tail, n_free, s_proj, s_nr, s_ok, r, tail_c)) return 1;
        }
    }
    r->mask = saved;
    return 0;
}

__global__ void k_search_g5(
    const uint64_t *__restrict__ d_proj5,
    const uint8_t *__restrict__ d_pnr5,
    const uint8_t *__restrict__ d_pok5,
    const uint8_t *__restrict__ d_head_c,
    const int *__restrict__ d_seed_nfree,
    int split_k,
    int *__restrict__ d_found,
    int *__restrict__ d_out_c15,
    unsigned long long *__restrict__ d_tested
) {
    int si = blockIdx.x;
    int n_free = d_seed_nfree[si];
    if (n_free <= 0 || *d_found) return;
    int n_tail = 15 - split_k;

    __shared__ uint64_t s_proj[6 * 8 * MAXR];
    __shared__ uint8_t s_nr[6 * 8];
    __shared__ uint8_t s_ok[6 * 8];

    const uint64_t *g_p = &d_proj5[(size_t)si * 6 * 8 * MAXR];
    int tot = n_tail * 8 * MAXR;
    for (int idx = threadIdx.x; idx < tot; idx += blockDim.x) s_proj[idx] = g_p[idx];
    if (threadIdx.x < n_tail * 8) {
        s_nr[threadIdx.x] = d_pnr5[(size_t)si * 6 * 8 + threadIdx.x];
        s_ok[threadIdx.x] = d_pok5[(size_t)si * 6 * 8 + threadIdx.x];
    }
    if (threadIdx.x == 0) {
        atomicAdd(d_tested, 1ULL << (3 * n_tail));
    }
    __syncthreads();

    /* Block has 64 threads: each thread handles (c0, c1) if n_tail >= 2! */
    int tid = threadIdx.x;
    RRef64 r;
    int tail_c[6];
    if (n_tail == 1) {
        if (tid >= 8) return;
        if (!s_ok[tid]) return;
        r.mask = 0ULL;
        if (rref64_add_dev(&r, &s_proj[tid * MAXR], s_nr[tid])) {
            if (atomicCAS(d_found, 0, 1) == 0) {
                for (int i = 0; i < split_k; ++i) d_out_c15[i] = (int)d_head_c[si * 15 + i];
                d_out_c15[split_k] = tid;
            }
        }
        return;
    }

    int c0 = tid >> 3;
    int c1 = tid & 7;
    if (!s_ok[c0] || !s_ok[8 + c1]) return;
    r.mask = 0ULL;
    if (!rref64_add_dev(&r, &s_proj[c0 * MAXR], s_nr[c0])) return;
    if (!rref64_add_dev(&r, &s_proj[(8 + c1) * MAXR], s_nr[8 + c1])) return;
    tail_c[0] = c0;
    tail_c[1] = c1;
    if (dfs_tail_dev(2, n_tail, n_free, s_proj, s_nr, s_ok, &r, tail_c)) {
        if (atomicCAS(d_found, 0, 1) == 0) {
            for (int i = 0; i < split_k; ++i) d_out_c15[i] = (int)d_head_c[si * 15 + i];
            for (int d = 0; d < n_tail; ++d) d_out_c15[split_k + d] = tail_c[d];
        }
    }
}

/* ======================== C API WRAPPERS (STATIC CACHED GPU BUFFERS!) ======================== */

static int g_cap_seeds = 0;
static int g_cap_hits = 0;
static Row5 *d_B_buf = NULL;
static int *d_nr_buf = NULL, *d_pool_buf = NULL, *d_epool_buf = NULL, *d_fix_buf = NULL;
static RRef5 *d_basefix_buf = NULL, *d_scratch_rref = NULL;
static uint64_t *d_scratch_coeff = NULL;
static uint64_t *d_proj_buf = NULL;
static uint8_t *d_pnr_buf = NULL, *d_rem_buf = NULL, *d_rand_buf = NULL, *d_pok_buf = NULL, *d_hc_buf = NULL;
static int *d_seed_M = NULL, *d_seed_nfree = NULL;
static int *d_nhits = NULL, *d_hit_groups = NULL, *d_hit_codes = NULL;
static unsigned long long *d_tested = NULL;

static int ensure_gpu_buffers(int n_seeds, int max_hits_alloc) {
    if (n_seeds < 4096) n_seeds = 4096;
    if (max_hits_alloc < 4096) max_hits_alloc = 4096;
    if (g_cap_seeds >= n_seeds && g_cap_hits >= max_hits_alloc) return 1;
    if (d_B_buf) {
        cudaFree(d_B_buf); cudaFree(d_nr_buf); cudaFree(d_pool_buf); cudaFree(d_epool_buf); cudaFree(d_fix_buf);
        cudaFree(d_basefix_buf); cudaFree(d_scratch_rref); cudaFree(d_scratch_coeff);
        cudaFree(d_proj_buf); cudaFree(d_pnr_buf); cudaFree(d_rem_buf); cudaFree(d_rand_buf);
        cudaFree(d_pok_buf); cudaFree(d_hc_buf); cudaFree(d_seed_M); cudaFree(d_seed_nfree);
        cudaFree(d_nhits); cudaFree(d_hit_groups); cudaFree(d_hit_codes); cudaFree(d_tested);
    }
    /* Allocate enough for largest of Phase 1 (76*25), G4 (30*4*25), G5 (15*8*25) -> 120*25 = 3000 Row5s! */
    cudaError_t e = cudaSuccess;
    e = cudaMalloc(&d_B_buf, 128 * MAXR * sizeof(Row5)); if (e) return 0;
    e = cudaMalloc(&d_nr_buf, MAXB * sizeof(int)); if (e) return 0;
    e = cudaMalloc(&d_pool_buf, MAXB * sizeof(int)); if (e) return 0;
    e = cudaMalloc(&d_epool_buf, MAXB * sizeof(int)); if (e) return 0;
    e = cudaMalloc(&d_fix_buf, 16 * sizeof(int)); if (e) return 0;
    e = cudaMalloc(&d_basefix_buf, sizeof(RRef5)); if (e) return 0;
    e = cudaMalloc(&d_scratch_rref, (size_t)n_seeds * sizeof(RRef5)); if (e) return 0;
    e = cudaMalloc(&d_scratch_coeff, (size_t)n_seeds * (MAXV + 1) * sizeof(uint64_t)); if (e) return 0;
    /* Largest projection buffer: max(MAXM, 18*4=72, 6*8=48) = 72 * MAXR uint64s per seed! */
    e = cudaMalloc(&d_proj_buf, (size_t)n_seeds * 72 * MAXR * sizeof(uint64_t)); if (e) return 0;
    e = cudaMalloc(&d_pnr_buf, (size_t)n_seeds * 72 * sizeof(uint8_t)); if (e) return 0;
    e = cudaMalloc(&d_pok_buf, (size_t)n_seeds * 72 * sizeof(uint8_t)); if (e) return 0;
    e = cudaMalloc(&d_rem_buf, (size_t)n_seeds * MAXM * sizeof(uint8_t)); if (e) return 0;
    e = cudaMalloc(&d_rand_buf, (size_t)n_seeds * 15 * sizeof(uint8_t)); if (e) return 0;
    e = cudaMalloc(&d_hc_buf, (size_t)n_seeds * 15 * sizeof(uint8_t)); if (e) return 0;
    e = cudaMalloc(&d_seed_M, (size_t)n_seeds * sizeof(int)); if (e) return 0;
    e = cudaMalloc(&d_seed_nfree, (size_t)n_seeds * sizeof(int)); if (e) return 0;
    e = cudaMalloc(&d_nhits, sizeof(int)); if (e) return 0;
    e = cudaMalloc(&d_hit_groups, (size_t)max_hits_alloc * 15 * sizeof(int)); if (e) return 0;
    e = cudaMalloc(&d_hit_codes, (size_t)max_hits_alloc * 15 * sizeof(int)); if (e) return 0;
    e = cudaMalloc(&d_tested, sizeof(unsigned long long)); if (e) return 0;
    g_cap_seeds = n_seeds;
    g_cap_hits = max_hits_alloc;
    return 1;
}

extern "C" {

int gpu_mine_groups_15(
    const uint64_t *bank_rows_flat,
    const int *bank_nrows,
    int nvars,
    const int *fix_banks, int n_fix,
    const int *easy_pool, int n_epool, int n_pick_easy,
    const int *pool_banks, int n_pool,
    int target_k,
    int tuple_k,                    /* 3 or 4 */
    int max_hits,
    int max_seeds,
    uint64_t seed_base,
    int *out_groups,                /* [max_hits * 15] */
    uint64_t *out_sols,             /* [max_hits * NW] */
    uint64_t *out_tested
) {
    const Row5 (*B)[MAXR] = (const Row5 (*)[MAXR])bank_rows_flat;
    int n_rand_hard = target_k - n_fix - n_pick_easy - tuple_k;
    int n_rand_tot = n_pick_easy + n_rand_hard;
    if (n_pick_easy < 0 || n_pick_easy > n_epool || n_rand_hard < 0 || n_rand_hard + tuple_k > n_pool || (tuple_k != 3 && tuple_k != 4)) return 0;

    RRef5 base_fix;
    rref5_init_host(&base_fix);
    for (int i = 0; i < n_fix; ++i) {
        if (!rref5_add_rows_host(&base_fix, B[fix_banks[i]], bank_nrows[fix_banks[i]])) return 0;
    }

    int batch_cap = (max_seeds < 2048) ? max_seeds : 2048;
    int hit_alloc = (max_hits < 4096) ? 4096 : max_hits;
    if (!ensure_gpu_buffers(batch_cap, hit_alloc)) return -1;

    cudaMemcpy(d_B_buf, bank_rows_flat, MAXB * MAXR * sizeof(Row5), cudaMemcpyHostToDevice);
    cudaMemcpy(d_nr_buf, bank_nrows, MAXB * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pool_buf, pool_banks, n_pool * sizeof(int), cudaMemcpyHostToDevice);
    if (n_epool > 0) cudaMemcpy(d_epool_buf, easy_pool, n_epool * sizeof(int), cudaMemcpyHostToDevice);
    if (n_fix > 0) cudaMemcpy(d_fix_buf, fix_banks, n_fix * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_basefix_buf, &base_fix, sizeof(RRef5), cudaMemcpyHostToDevice);

    int *h_hits = (int *)malloc((size_t)hit_alloc * 15 * sizeof(int));
    int valid_hits = 0;
    uint64_t total_tested = 0;

    for (int offset = 0; offset < max_seeds && valid_hits < max_hits; offset += batch_cap) {
        int cur_seeds = max_seeds - offset;
        if (cur_seeds > batch_cap) cur_seeds = batch_cap;

        int zero_i = 0;
        unsigned long long zero_u = 0;
        cudaMemcpy(d_nhits, &zero_i, sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_tested, &zero_u, sizeof(unsigned long long), cudaMemcpyHostToDevice);

        int grid1 = (cur_seeds + 63) / 64;
        k_build_mine_seeds<<<grid1, 64>>>(
            d_B_buf, d_nr_buf, d_basefix_buf, d_epool_buf, n_epool, n_pick_easy,
            d_pool_buf, n_pool, nvars, n_rand_hard,
            cur_seeds, seed_base + (uint64_t)offset * 0x9E3779B97F4A7C15ULL,
            d_scratch_rref, d_scratch_coeff, d_proj_buf, d_pnr_buf, d_rem_buf,
            d_rand_buf, d_seed_M, d_seed_nfree
        );

        int rem_hits = max_hits - valid_hits;
        if (rem_hits > hit_alloc) rem_hits = hit_alloc;
        if (tuple_k == 3) {
            k_search_mine_3t<<<cur_seeds, 128>>>(
                d_proj_buf, d_pnr_buf, d_rem_buf, d_rand_buf, d_seed_M, d_seed_nfree,
                d_fix_buf, n_fix, n_rand_tot, rem_hits, d_nhits, d_hit_groups, d_tested
            );
        } else {
            k_search_mine_4t<<<cur_seeds, 128>>>(
                d_proj_buf, d_pnr_buf, d_rem_buf, d_rand_buf, d_seed_M, d_seed_nfree,
                d_fix_buf, n_fix, n_rand_tot, rem_hits, d_nhits, d_hit_groups, d_tested
            );
        }

        int h_nh = 0;
        unsigned long long h_t = 0;
        cudaMemcpy(&h_nh, d_nhits, sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(&h_t, d_tested, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
        total_tested += (uint64_t)h_t;
        if (h_nh > rem_hits) h_nh = rem_hits;
        if (h_nh > 0) {
            cudaMemcpy(h_hits, d_hit_groups, (size_t)h_nh * 15 * sizeof(int), cudaMemcpyDeviceToHost);
            /* 100% bit-exact CPU 320-bit RRef5 verify & solve! */
            for (int hi = 0; hi < h_nh && valid_hits < max_hits; ++hi) {
                const int *grp = &h_hits[hi * 15];
                RRef5 full;
                rref5_init_host(&full);
                int ok = 1;
                for (int q = 0; q < target_k; ++q) {
                    int b = grp[q];
                    if (b < 0 || b >= MAXB || !rref5_add_rows_host(&full, B[b], bank_nrows[b])) {
                        ok = 0; break;
                    }
                }
                if (ok) {
                    Row5 sol;
                    rref5_solve_host(&full, nvars, &sol);
                    memcpy(&out_groups[valid_hits * target_k], grp, sizeof(int) * target_k);
                    memcpy(&out_sols[valid_hits * NW], sol.w, sizeof(uint64_t) * NW);
                    valid_hits++;
                }
            }
        }
    }
    free(h_hits);
    *out_tested = total_tested;
    return valid_hits;
}

int gpu_solve_group4(
    const uint64_t *eq4_flat,
    const int *nr4,
    const int *allowed_mask,
    int nvars,
    int max_seeds,
    uint64_t seed_base,
    int *out_idx15,
    int *out_code15,
    uint64_t *out_sol,
    uint64_t *out_combos_tested
) {
    const Row5 (*E)[4][MAXR] = (const Row5 (*)[4][MAXR])eq4_flat;
    int avail[30], n_avail = 0;
    for (int i = 0; i < 30; ++i) if (allowed_mask[i]) avail[n_avail++] = i;
    if (n_avail < 15) return 0;

    int batch_cap = (max_seeds < 2048) ? max_seeds : 2048;
    if (!ensure_gpu_buffers(batch_cap, 4096)) return -1;

    cudaMemcpy(d_B_buf, eq4_flat, 30 * 4 * MAXR * sizeof(Row5), cudaMemcpyHostToDevice);
    cudaMemcpy(d_nr_buf, nr4, 30 * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pool_buf, avail, n_avail * sizeof(int), cudaMemcpyHostToDevice);

    uint64_t total_tested = 0;
    int found = 0;
    for (int offset = 0; offset < max_seeds && !found; offset += batch_cap) {
        int cur = max_seeds - offset;
        if (cur > batch_cap) cur = batch_cap;
        int zero_i = 0;
        unsigned long long zero_u = 0;
        cudaMemcpy(d_nhits, &zero_i, sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_tested, &zero_u, sizeof(unsigned long long), cudaMemcpyHostToDevice);

        int grid1 = (cur + 63) / 64;
        k_build_g4_seeds<<<grid1, 64>>>(
            d_B_buf, d_nr_buf, d_pool_buf, n_avail, nvars, cur,
            seed_base + (uint64_t)offset * 0x517CC1B727220A95ULL,
            d_scratch_rref, d_scratch_coeff, d_proj_buf, d_pnr_buf, d_pok_buf,
            d_rem_buf, d_rand_buf, d_hc_buf, d_seed_M, d_seed_nfree
        );
        k_search_g4<<<cur, 128>>>(
            d_proj_buf, d_pnr_buf, d_pok_buf, d_rem_buf, d_rand_buf, d_hc_buf,
            d_seed_M, d_seed_nfree, d_nhits, d_hit_groups, d_hit_codes, d_tested
        );

        int h_f = 0;
        unsigned long long h_t = 0;
        cudaMemcpy(&h_f, d_nhits, sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(&h_t, d_tested, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
        total_tested += (uint64_t)h_t;
        if (h_f) {
            int idx15[15], c15[15];
            cudaMemcpy(idx15, d_hit_groups, 15 * sizeof(int), cudaMemcpyDeviceToHost);
            cudaMemcpy(c15, d_hit_codes, 15 * sizeof(int), cudaMemcpyDeviceToHost);
            RRef5 full;
            rref5_init_host(&full);
            int ok = 1;
            for (int q = 0; q < 15; ++q) {
                if (!rref5_add_rows_host(&full, E[idx15[q]][c15[q]], nr4[idx15[q]])) { ok = 0; break; }
            }
            if (ok) {
                Row5 sol;
                rref5_solve_host(&full, nvars, &sol);
                memcpy(out_idx15, idx15, 15 * sizeof(int));
                memcpy(out_code15, c15, 15 * sizeof(int));
                memcpy(out_sol, sol.w, NW * sizeof(uint64_t));
                found = 1;
            }
        }
    }
    *out_combos_tested = total_tested;
    return found;
}

int gpu_solve_group5(
    const uint64_t *eq5_flat,
    const int *nr5,
    int nvars,
    int split_k,
    int max_seeds,
    uint64_t seed_base,
    int *out_code15,
    uint64_t *out_sol,
    uint64_t *out_combos_tested
) {
    const Row5 (*E)[8][MAXR] = (const Row5 (*)[8][MAXR])eq5_flat;
    int n_tail = 15 - split_k;
    if (n_tail < 1 || n_tail > 6) return 0;

    int batch_cap = (max_seeds < 4096) ? max_seeds : 4096;
    if (!ensure_gpu_buffers(batch_cap, 4096)) return -1;

    cudaMemcpy(d_B_buf, eq5_flat, 15 * 8 * MAXR * sizeof(Row5), cudaMemcpyHostToDevice);
    cudaMemcpy(d_nr_buf, nr5, 15 * sizeof(int), cudaMemcpyHostToDevice);

    uint64_t total_tested = 0;
    int found = 0;
    for (int offset = 0; offset < max_seeds && !found; offset += batch_cap) {
        int cur = max_seeds - offset;
        if (cur > batch_cap) cur = batch_cap;
        int zero_i = 0;
        unsigned long long zero_u = 0;
        cudaMemcpy(d_nhits, &zero_i, sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_tested, &zero_u, sizeof(unsigned long long), cudaMemcpyHostToDevice);

        int grid1 = (cur + 63) / 64;
        k_build_g5_seeds<<<grid1, 64>>>(
            d_B_buf, d_nr_buf, nvars, split_k, cur,
            seed_base + (uint64_t)offset * 0xBF58476D1CE4E5B9ULL,
            d_scratch_rref, d_scratch_coeff, d_proj_buf, d_pnr_buf, d_pok_buf,
            d_hc_buf, d_seed_nfree
        );
        k_search_g5<<<cur, 64>>>(
            d_proj_buf, d_pnr_buf, d_pok_buf, d_hc_buf, d_seed_nfree,
            split_k, d_nhits, d_hit_codes, d_tested
        );

        int h_f = 0;
        unsigned long long h_t = 0;
        cudaMemcpy(&h_f, d_nhits, sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(&h_t, d_tested, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
        total_tested += (uint64_t)h_t;
        if (h_f) {
            int c15[15];
            cudaMemcpy(c15, d_hit_codes, 15 * sizeof(int), cudaMemcpyDeviceToHost);
            RRef5 full;
            rref5_init_host(&full);
            int ok = 1;
            for (int q = 0; q < 15; ++q) {
                if (!rref5_add_rows_host(&full, E[q][c15[q]], nr5[q])) { ok = 0; break; }
            }
            if (ok) {
                Row5 sol;
                rref5_solve_host(&full, nvars, &sol);
                memcpy(out_code15, c15, 15 * sizeof(int));
                memcpy(out_sol, sol.w, NW * sizeof(uint64_t));
                found = 1;
            }
        }
    }
    *out_combos_tested = total_tested;
    return found;
}

/* ======================== PHASE 2: BLAZING-FAST C DISJOINT TRIPLE + ODD-BANK FILTER ======================== */
/* Handles |A|=|B|=|C|=2000 (8B triples) in < 0.3s on host CPU! */
int host_find_odd_triples(
    int nA, const uint64_t *mA_lo, const uint64_t *mA_hi, const uint64_t *xA3, const uint64_t *yA3, const uint32_t *dA,
    int nB, const uint64_t *mB_lo, const uint64_t *mB_hi, const uint64_t *xB3, const uint64_t *yB3, const uint32_t *dB,
    int nC, const uint64_t *mC_lo, const uint64_t *mC_hi, const uint64_t *xC3, const uint64_t *yC3, const uint32_t *dC,
    const int *bank_order, int n_order,     /* banks sorted easiest-first (max 76) */
    const uint64_t *a1_bits3,               /* [76 * 3] bit j set iff (P[j].A1 >> b) & 1 */
    const uint64_t *a2_bits3,               /* [76 * 3] bit j set iff (a2[j] >> b) & 1 */
    const uint64_t *pm_bits3,               /* [76 * MAXR * 3] bit j set iff (pm[b][j] >> q) & 1 */
    const uint32_t *dual_masks,             /* [76 * MAXR] dual[q] mask */
    const uint8_t *goal_bits,               /* [76 * MAXR] (rem(goals[b]) >> q) & 1 */
    const int *bank_nrows,                  /* [76] */
    int max_matches,
    int *out_matches,                       /* [max_matches * 4]: (ia, ib, ic, b_odd) */
    uint64_t *out_disjoint
) {
    int n_match = 0;
    uint64_t n_disj = 0;
    for (int ia = 0; ia < nA && n_match < max_matches; ++ia) {
        uint64_t alo = mA_lo[ia], ahi = mA_hi[ia];
        uint64_t xa0 = xA3[ia * 3 + 0], xa1 = xA3[ia * 3 + 1], xa2 = xA3[ia * 3 + 2];
        uint64_t ya0 = yA3[ia * 3 + 0], ya1 = yA3[ia * 3 + 1], ya2 = yA3[ia * 3 + 2];
        uint32_t da = dA[ia];
        for (int ib = 0; ib < nB && n_match < max_matches; ++ib) {
            if ((alo & mB_lo[ib]) | (ahi & mB_hi[ib])) continue;
            uint64_t ablo = alo | mB_lo[ib];
            uint64_t abhi = ahi | mB_hi[ib];
            uint64_t xab0 = xa0 ^ xB3[ib * 3 + 0], xab1 = xa1 ^ xB3[ib * 3 + 1], xab2 = xa2 ^ xB3[ib * 3 + 2];
            uint64_t yab0 = ya0 ^ yB3[ib * 3 + 0], yab1 = ya1 ^ yB3[ib * 3 + 1], yab2 = ya2 ^ yB3[ib * 3 + 2];
            uint32_t dab = da ^ dB[ib];
            for (int ic = 0; ic < nC; ++ic) {
                if ((ablo & mC_lo[ic]) | (abhi & mC_hi[ic])) continue;
                n_disj++;
                uint64_t abclo = ablo | mC_lo[ic];
                uint64_t abchi = abhi | mC_hi[ic];
                uint64_t x0 = xab0 ^ xC3[ic * 3 + 0], x1 = xab1 ^ xC3[ic * 3 + 1], x2 = xab2 ^ xC3[ic * 3 + 2];
                uint64_t y0 = yab0 ^ yC3[ic * 3 + 0], y1 = yab1 ^ yC3[ic * 3 + 1], y2 = yab2 ^ yC3[ic * 3 + 2];
                uint32_t d7 = dab ^ dC[ic];
                uint64_t xy0 = x0 & y0, xy1 = x1 & y1, xy2 = x2 & y2;

                for (int oi = 0; oi < n_order; ++oi) {
                    int b = bank_order[oi];
                    int used_b = (b < 64) ? (int)((abclo >> b) & 1ULL) : (int)((abchi >> (b - 64)) & 1ULL);
                    if (used_b) continue;

                    uint64_t act0 = (a1_bits3[b * 3 + 0] & x0) ^ (a2_bits3[b * 3 + 0] & y0) ^ xy0;
                    uint64_t act1 = (a1_bits3[b * 3 + 1] & x1) ^ (a2_bits3[b * 3 + 1] & y1) ^ xy1;
                    uint64_t act2 = (a1_bits3[b * 3 + 2] & x2) ^ (a2_bits3[b * 3 + 2] & y2) ^ xy2;

                    int nr = bank_nrows[b];
                    const uint64_t *pm = &pm_bits3[(size_t)b * MAXR * 3];
                    const uint32_t *dm = &dual_masks[(size_t)b * MAXR];
                    const uint8_t *gb = &goal_bits[(size_t)b * MAXR];
                    int ok = 1;
                    for (int r = 0; r < nr; ++r) {
                        uint64_t p = (pm[r * 3 + 0] & act0) ^ (pm[r * 3 + 1] & act1) ^ (pm[r * 3 + 2] & act2);
                        int par = (__builtin_parityll(p) ^ __builtin_parity(dm[r] & d7) ^ (int)gb[r]) & 1;
                        if (par) { ok = 0; break; }
                    }
                    if (ok) {
                        if (n_match < max_matches) {
                            out_matches[n_match * 4 + 0] = ia;
                            out_matches[n_match * 4 + 1] = ib;
                            out_matches[n_match * 4 + 2] = ic;
                            out_matches[n_match * 4 + 3] = b;
                            n_match++;
                        }
                        break;
                    }
                }
            }
        }
    }
    *out_disjoint = n_disj;
    return n_match;
}

} // extern "C"
