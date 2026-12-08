"""Parallel-Tempering __uint128_t OpenMP + Exact 25-microsecond Last-Gate Algebraic Completion
for MC=5 Synthesis of win_21130 (q34) & affine-equivalent win_11690_stage1 (q18_mid) on all 95 exact care patterns!
Any hit in TOPO1 or TOPO2 immediately saves -2.00 Toffolis/shot (-72.00 cost points, 0 error!).
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

T0 = time.time()

PATS = [
    1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 24, 26, 28, 30,
    32, 33, 36, 37, 38, 41, 42, 43, 46, 47, 48, 49, 50, 51, 52, 53, 56, 57, 60, 61, 62, 63, 64,
    65, 66, 67, 68, 69, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 83, 85, 87, 88, 89, 90, 91,
    92, 93, 94, 95, 97, 98, 99, 101, 102, 103, 104, 105, 106, 108, 109, 110, 113, 114, 118, 119,
    122, 123, 124, 127
]
Q34 = [
    1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0,
    1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0,
    0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1,
    0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1
]

CPP_MC5_V2 = r'''
#include <bits/stdc++.h>
#include <omp.h>
using namespace std;

using u128 = __uint128_t;

static inline int pop128(u128 x) {
    return __builtin_popcountll((uint64_t)x) + __builtin_popcountll((uint64_t)(x >> 64));
}
static inline int lsb128(u128 x) {
    uint64_t lo = (uint64_t)x;
    return lo ? __builtin_ctzll(lo) : (64 + __builtin_ctzll((uint64_t)(x >> 64)));
}

struct RNG {
    uint64_t s;
    RNG(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    inline uint64_t next() {
        uint64_t x = s;
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        s = x;
        return x * 2685821657736338717ULL;
    }
    inline double uniform() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
};

u128 BASE[8]; // 0..6 = x0..x6, 7 = const 1
u128 TGT, MASK95;

static inline u128 lin_eval(const u128* arr, uint16_t mask) {
    u128 r = 0;
    uint16_t m = mask;
    while (m) {
        int b = __builtin_ctz(m);
        r ^= arr[b];
        m &= (m - 1);
    }
    return r;
}

// Exact algebraic solver for: exists L5 in span(sel_lin[0..n_lin-1]), R5 in span(B_sel[0..n_sel-1]),
// L_out in span(B_out[0..n_out-1]) such that R == L_out ^ (L5 & R5) on MASK95?
// Note: sel_lin = B_sel WITHOUT const 1 (since shifting L5->L5^1 only adds R5 in B_sel <= B_out!).
// Returns true and fills out_L5_mask (over B_sel), out_R5_mask (over B_sel), out_Lout_mask (over B_out).
bool exact_last_gate(
    const u128* B_out, int n_out,
    const u128* B_sel, int n_sel, int const_idx_in_sel,
    u128 R,
    uint16_t &out_L5, uint16_t &out_R5, uint16_t &out_Lout
) {
    // 1. Build echelon basis for B_out (with coeff masks in uint32_t)
    u128 opiv[16]; int obit[16]; uint32_t omask[16]; int nop = 0;
    for (int i = 0; i < n_out; i++) {
        u128 x = B_out[i] & MASK95;
        uint32_t cm = (1u << i);
        for (int p = 0; p < nop; p++) if ((x >> obit[p]) & 1) { x ^= opiv[p]; cm ^= omask[p]; }
        if (x) { opiv[nop] = x; obit[nop] = lsb128(x); omask[nop] = cm; nop++; }
    }
    // Reduce R mod B_out
    u128 Rred = R & MASK95;
    uint32_t Rcm = 0;
    for (int p = 0; p < nop; p++) if ((Rred >> obit[p]) & 1) { Rred ^= opiv[p]; Rcm ^= omask[p]; }
    if (Rred == 0) {
        out_L5 = 0; out_R5 = 0; out_Lout = (uint16_t)Rcm;
        return true;
    }

    // Build linear span of non-constant B_sel vectors (up to 11 vars -> <= 2048 forms!)
    int lin_ids[14], nl = 0;
    for (int i = 0; i < n_sel; i++) if (i != const_idx_in_sel) lin_ids[nl++] = i;
    int Nsp = 1 << nl;
    static thread_local u128 sp[2048];
    static thread_local uint16_t sp_orig_m[2048];
    sp[0] = 0; sp_orig_m[0] = 0;
    for (int i = 0; i < nl; i++) {
        int half = 1 << i;
        u128 v = B_sel[lin_ids[i]];
        uint16_t bm = (uint16_t)(1u << lin_ids[i]);
        for (int j = 0; j < half; j++) {
            sp[half + j] = sp[j] ^ v;
            sp_orig_m[half + j] = sp_orig_m[j] ^ bm;
        }
    }

    // Check every nonzero L5 in sp[1..Nsp-1]!
    for (int li = 1; li < Nsp; li++) {
        u128 L5 = sp[li];
        // Build reduced basis of { (B_sel[k] & L5) mod B_out }
        u128 piv[16]; int pbit[16]; uint32_t pm[16]; int np = 0;
        for (int k = 0; k < n_sel; k++) {
            u128 x = (B_sel[k] & L5) & MASK95;
            for (int p = 0; p < nop; p++) if ((x >> obit[p]) & 1) x ^= opiv[p];
            if (!x) continue;
            uint32_t cm = (1u << k);
            for (int p = 0; p < np; p++) if ((x >> pbit[p]) & 1) { x ^= piv[p]; cm ^= pm[p]; }
            if (x) { piv[np] = x; pbit[np] = lsb128(x); pm[np] = cm; np++; }
        }
        // Test if Rred lies in span(piv)!
        u128 x = Rred;
        uint32_t r5m = 0;
        for (int p = 0; p < np; p++) if ((x >> pbit[p]) & 1) { x ^= piv[p]; r5m ^= pm[p]; }
        if (x == 0) {
            // Reconstruct exact L_out!
            u128 R5 = lin_eval(B_sel, (uint16_t)r5m);
            u128 rem = (R ^ (L5 & R5)) & MASK95;
            uint32_t lout = 0;
            for (int p = 0; p < nop; p++) if ((rem >> obit[p]) & 1) { rem ^= opiv[p]; lout ^= omask[p]; }
            if (rem == 0) {
                out_L5 = sp_orig_m[li];
                out_R5 = (uint16_t)r5m;
                out_Lout = (uint16_t)lout;
                return true;
            }
        }
    }
    return false;
}

// Generic Parallel-Tempering + Exact-Last-Gate Engine for TOPO1, TOPO2, and GEN_MC5!
// mode: 1 = TOPO1, 2 = TOPO2, 3 = GEN_MC5
bool run_pt(int mode, int secs) {
    const char* names[4] = {"", "TOPO1_5CCX_0T", "TOPO2_5CCX_0T", "GEN_MC5_DAG"};
    int nbits_arr[4][11] = {
        {0},
        {8, 8, 9, 9, 10, 10, 9, 9, 10, 10, 11},  // TOPO1: t1(8), t2(9), t3(10), t4(9), t5(10), Lout(11)
        {8, 8, 8, 8,  9,  9, 10, 10, 10, 10, 10}, // TOPO2: t1(8), t2(8), s=t1^t2, t3(9), t4(10), t5(10), Lout(10)
        {8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13}, // GEN_MC5
    };
    const int* nbits = nbits_arr[mode];
    cout << "\n=== " << names[mode] << " (PT 4-rung + exact t5+Lout completion) ===" << endl;
    atomic<bool> won(false);
    int global_best = 99;
    long long total_exact_calls = 0;
    auto t0 = chrono::steady_clock::now();

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        RNG rng(5000011ULL * (tid + 1) + mode * 99991ULL);
        const int NR = 4;
        const double Ts[NR] = {0.18, 0.42, 0.95, 2.1};
        double invT[NR];
        for (int r = 0; r < NR; r++) invT[r] = 1.0 / Ts[r];

        uint16_t m[NR][11];
        int cur_e[NR];
        u128 W[13];
        for (int i = 0; i < 8; i++) W[i] = BASE[i];

        auto eval_m = [&](const uint16_t mk[11], bool try_exact, uint16_t &eL5, uint16_t &eR5, uint16_t &eLo) -> int {
            if (mode == 1) {
                u128 t1 = lin_eval(W, mk[0]) & lin_eval(W, mk[1]);
                W[8] = t1;
                u128 t2 = lin_eval(W, mk[2]) & lin_eval(W, mk[3]);
                W[9] = t2;
                u128 t3 = lin_eval(W, mk[4]) & lin_eval(W, mk[5]);
                u128 t4 = lin_eval(W, mk[6]) & lin_eval(W, mk[7]);
                W[9] = t4;
                u128 t5 = lin_eval(W, mk[8]) & lin_eval(W, mk[9]);
                W[9] = t2; W[10] = t4;
                u128 f = t3 ^ t5 ^ lin_eval(W, mk[10]);
                int err = pop128((f ^ TGT) & MASK95);
                if (try_exact && err > 0 && err <= 8) {
                    u128 Bsel[10];
                    for (int i = 0; i < 8; i++) Bsel[i] = W[i];
                    Bsel[8] = t1; Bsel[9] = t4;
                    if (exact_last_gate(W, 11, Bsel, 10, 7, TGT ^ t3, eL5, eR5, eLo)) return -1;
                }
                return err;
            } else if (mode == 2) {
                u128 t1 = lin_eval(W, mk[0]) & lin_eval(W, mk[1]);
                u128 t2 = lin_eval(W, mk[2]) & lin_eval(W, mk[3]);
                u128 s = t1 ^ t2;
                W[8] = s;
                u128 t3 = lin_eval(W, mk[4]) & lin_eval(W, mk[5]);
                W[9] = t3;
                u128 t4 = lin_eval(W, mk[6]) & lin_eval(W, mk[7]);
                u128 t5 = lin_eval(W, mk[8]) & lin_eval(W, mk[9]);
                u128 f = t2 ^ t4 ^ t5 ^ lin_eval(W, mk[10]);
                int err = pop128((f ^ TGT) & MASK95);
                if (try_exact && err > 0 && err <= 8) {
                    if (exact_last_gate(W, 10, W, 10, 7, TGT ^ t2 ^ t4, eL5, eR5, eLo)) return -1;
                }
                return err;
            } else {
                W[8]  = lin_eval(W, mk[0]) & lin_eval(W, mk[1]);
                W[9]  = lin_eval(W, mk[2]) & lin_eval(W, mk[3]);
                W[10] = lin_eval(W, mk[4]) & lin_eval(W, mk[5]);
                W[11] = lin_eval(W, mk[6]) & lin_eval(W, mk[7]);
                W[12] = lin_eval(W, mk[8]) & lin_eval(W, mk[9]);
                u128 f = lin_eval(W, mk[10]);
                int err = pop128((f ^ TGT) & MASK95);
                if (try_exact && err > 0 && err <= 7) {
                    if (exact_last_gate(W, 12, W, 12, 7, TGT, eL5, eR5, eLo)) return -1;
                }
                return err;
            }
        };

        unordered_set<uint64_t> checked_prefix;
        checked_prefix.reserve(65536);

        int epoch = 0;
        while (!won.load(memory_order_relaxed)) {
            if (chrono::duration_cast<chrono::seconds>(chrono::steady_clock::now() - t0).count() >= secs) break;
            epoch++;
            // Initialize / reheat all 4 replicas every epoch (~6s per epoch)
            uint16_t d1, d2, d3;
            for (int r = 0; r < NR; r++) {
                for (int k = 0; k < 11; k++) m[r][k] = (uint16_t)(rng.next() & ((1u << nbits[k]) - 1));
                cur_e[r] = eval_m(m[r], false, d1, d2, d3);
            }
            if (checked_prefix.size() > 200000) checked_prefix.clear();

            for (int sweep = 0; sweep < 25000 && !won.load(memory_order_relaxed); sweep++) {
                if ((sweep & 1023) == 0) {
                    if (chrono::duration_cast<chrono::seconds>(chrono::steady_clock::now() - t0).count() >= secs) break;
                }
                // 32 Metropolis steps per replica
                for (int r = 0; r < NR && !won.load(memory_order_relaxed); r++) {
                    for (int s = 0; s < 32; s++) {
                        uint64_t rv = rng.next();
                        bool two_bit = ((rv & 7) == 0);
                        int k1 = (int)((rv >> 3) % 11);
                        int b1 = (int)((rv >> 11) % nbits[k1]);
                        int k2 = (int)((rv >> 19) % 11);
                        int b2 = (int)((rv >> 27) % nbits[k2]);
                        m[r][k1] ^= (1u << b1);
                        if (two_bit) m[r][k2] ^= (1u << b2);

                        int ne = eval_m(m[r], false, d1, d2, d3);
                        int dE = ne - cur_e[r];
                        if (dE <= 0 || rng.uniform() < exp(-dE * invT[r])) {
                            cur_e[r] = ne;
                            if (ne <= 8) {
                                // Hash first 8 masks (t1..t4 prefix) and run exact_last_gate if new!
                                uint64_t h = 0;
                                for (int j = 0; j < 8; j++) h = h * 1315423911ULL ^ m[r][j];
                                bool is_new = (ne == 0) || checked_prefix.insert(h).second;
                                if (is_new) {
                                    uint16_t eL5 = m[r][8], eR5 = m[r][9], eLo = m[r][10];
                                    int res = ne;
                                    if (ne > 0) {
                                        #pragma omp atomic
                                        total_exact_calls++;
                                        res = eval_m(m[r], true, eL5, eR5, eLo);
                                    }
                                    if (res <= 0) {
                                        if (res == -1) {
                                            m[r][8] = eL5; m[r][9] = eR5;
                                            m[r][10] = (mode == 3) ? (uint16_t)(eLo | (1u << 12)) : eLo;
                                        }
                                        int ver = eval_m(m[r], false, d1, d2, d3);
                                        if (ver == 0) {
                                            #pragma omp critical
                                            {
                                                if (!won.exchange(true)) {
                                                    cout << "EXACT_WIN_" << names[mode] << (res == -1 ? " (VIA_EXACT_T5!)" : " (DIRECT!)");
                                                    for (int j = 0; j < 11; j++) cout << " m" << j << "=" << m[r][j];
                                                    cout << endl;
                                                }
                                            }
                                            break;
                                        }
                                    }
                                }
                            }
                            if (ne < global_best) {
                                #pragma omp critical
                                {
                                    if (ne < global_best) {
                                        global_best = ne;
                                        cout << "  [" << names[mode] << "] new best E=" << ne << "/95 (tid=" << tid << " ep=" << epoch << ")" << endl;
                                    }
                                }
                            }
                        } else {
                            if (two_bit) m[r][k2] ^= (1u << b2);
                            m[r][k1] ^= (1u << b1);
                        }
                    }
                }
                // Replica exchange swaps!
                int start = sweep & 1;
                for (int r = start; r + 1 < NR; r += 2) {
                    double delta = (invT[r] - invT[r + 1]) * (cur_e[r] - cur_e[r + 1]);
                    if (delta >= 0 || rng.uniform() < exp(delta)) {
                        swap(cur_e[r], cur_e[r + 1]);
                        for (int k = 0; k < 11; k++) swap(m[r][k], m[r + 1][k]);
                    }
                }
            }
        }
    }
    cout << names[mode] << " done: won=" << won.load() << " best_E=" << global_best
         << " exact_t5_calls=" << total_exact_calls << endl;
    return won.load();
}

int main(int argc, char** argv) {
    ifstream in(argv[1]);
    int n; in >> n;
    for (int j = 0; j < 8; j++) BASE[j] = 0;
    TGT = 0; MASK95 = 0;
    for (int i = 0; i < n; i++) {
        int pat, y; in >> pat >> y;
        u128 bit = ((u128)1 << i);
        MASK95 |= bit;
        BASE[7] |= bit;
        if (y) TGT |= bit;
        for (int j = 0; j < 7; j++) if ((pat >> j) & 1) BASE[j] |= bit;
    }
    if (run_pt(1, 100)) return 0;
    if (run_pt(2, 100)) return 0;
    run_pt(3, 120);
    return 0;
}
'''


def main():
    Path("/tmp/mc5_data.txt").write_text(
        f"{len(PATS)}\n" + "\n".join(f"{p} {y}" for p, y in zip(PATS, Q34)) + "\n"
    )
    Path("/tmp/mc5_sa_v2.cpp").write_text(CPP_MC5_V2)
    subprocess.run(["g++", "-O3", "-fopenmp", "-march=native", "/tmp/mc5_sa_v2.cpp", "-o", "/tmp/mc5_sa_v2"], check=True)
    print(f"[{time.time()-T0:.1f}s] Compiled /tmp/mc5_sa_v2 — launching PT + Exact-Last-Gate search!", flush=True)
    proc = subprocess.run(["/tmp/mc5_sa_v2", "/tmp/mc5_data.txt"], capture_output=True, text=True)
    print(proc.stdout, flush=True)
    if proc.stderr: print("STDERR:", proc.stderr, flush=True)
    Path("/kaggle/working/mc5_sa_v2_out.json").write_text(json.dumps({"stdout": proc.stdout}, indent=2))
    print(f"[{time.time()-T0:.1f}s] DONE!", flush=True)


if __name__ == "__main__":
    main()
