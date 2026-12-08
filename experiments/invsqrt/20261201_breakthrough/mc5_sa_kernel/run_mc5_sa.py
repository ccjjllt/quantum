"""Ultra-Fast __uint128_t OpenMP Simulated Annealing for MC=5 Synthesis of win_21130 (q34)
and affine-equivalent win_11690_stage1 (q18_mid) — 95 exact all-3.13M care patterns!
Any 5-CCX 0-T-uncompute hit IMMEDIATELY saves -2.00 Toffolis/shot (-72.00 cost points!!).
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

CPP_MC5 = r'''
#include <bits/stdc++.h>
#include <omp.h>
using namespace std;

using u128 = __uint128_t;

static inline int pop128(u128 x) {
    return __builtin_popcountll((uint64_t)x) + __builtin_popcountll((uint64_t)(x >> 64));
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

u128 BASE[8]; // 0..6 = x0..x6, 7 = const 1 (95 bits)
u128 TGT, MASK95;

// Topology 1: 100% 0-T LIFO-HMR on 3 clean ancillas (q22, q27, q34)!
// t1 = L1(0..7) & R1(0..7)           [q22]
// t2 = L2(0..7, t1) & R2(0..7, t1)   [q27]
// t3 = L3(0..7, t1, t2) & R3(...)    [q34 ^= t3]
// HMR q27 (0 T!)
// t4 = L4(0..7, t1) & R4(0..7, t1)   [q27]
// t5 = L5(0..7, t1, t4) & R5(...)    [q34 ^= t5]
// F  = t3 ^ t5 ^ Lout(0..7, t1, t2, t4)
// Notice bit indices for each mask:
//   L1, R1: 8 bits (0..7)
//   L2, R2: 9 bits (0..7, 8=t1)
//   L3, R3: 10 bits (0..7, 8=t1, 9=t2)
//   L4, R4: 9 bits (0..7, 8=t1)
//   L5, R5: 10 bits (0..7, 8=t1, 9=t4)
//   Lout:   11 bits (0..7, 8=t1, 9=t2, 10=t4)
static inline u128 lin_eval(const u128* arr, uint16_t mask, int nb) {
    u128 r = 0;
    uint16_t m = mask;
    while (m) {
        int b = __builtin_ctz(m);
        r ^= arr[b];
        m &= (m - 1);
    }
    return r;
}

bool search_topo1(int secs) {
    cout << "=== TOPO 1 (5 CCX, 100% 0-T LIFO-HMR on 3 ancillas!) ===" << endl;
    const int nbits[11] = {8, 8, 9, 9, 10, 10, 9, 9, 10, 10, 11};
    atomic<bool> won(false);
    int global_best = 99;
    auto t0 = chrono::steady_clock::now();

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        RNG rng(1234567ULL * (tid + 1) + 77);
        int rst = 0;
        u128 W[12];
        for (int i = 0; i < 8; i++) W[i] = BASE[i];

        auto eval = [&](const uint16_t m[11]) -> int {
            u128 t1 = lin_eval(W, m[0], 8) & lin_eval(W, m[1], 8);
            W[8] = t1;
            u128 t2 = lin_eval(W, m[2], 9) & lin_eval(W, m[3], 9);
            W[9] = t2;
            u128 t3 = lin_eval(W, m[4], 10) & lin_eval(W, m[5], 10);
            u128 t4 = lin_eval(W, m[6], 9) & lin_eval(W, m[7], 9);
            // Temporarily put t4 at W[9] for L5, R5
            W[9] = t4;
            u128 t5 = lin_eval(W, m[8], 10) & lin_eval(W, m[9], 10);
            // Put t2 at W[9], t4 at W[10] for Lout
            W[9] = t2; W[10] = t4;
            u128 f = t3 ^ t5 ^ lin_eval(W, m[10], 11);
            return pop128((f ^ TGT) & MASK95);
        };

        while (!won.load(memory_order_relaxed)) {
            if (chrono::duration_cast<chrono::seconds>(chrono::steady_clock::now() - t0).count() >= secs) break;
            rst++;
            uint16_t m[11];
            for (int k = 0; k < 11; k++) m[k] = (uint16_t)(rng.next() & ((1u << nbits[k]) - 1));
            int cur_e = eval(m);
            int best_e = cur_e;

            const int STEPS = 4000000;
            const double T_hi = 1.8, T_lo = 0.08;
            double inv_s = 1.0 / STEPS;
            double ptbl[10];
            auto upd = [&](double T) { for (int d = 1; d < 10; d++) ptbl[d] = exp(-d / T); };
            upd(T_hi);

            for (int st = 0; st < STEPS; st++) {
                if ((st & 4095) == 0) {
                    if (won.load(memory_order_relaxed)) break;
                    upd(T_hi * pow(T_lo / T_hi, st * inv_s));
                }
                uint64_t r = rng.next();
                int k = (int)(r % 11);
                int b = (int)((r >> 8) % nbits[k]);
                m[k] ^= (1u << b);
                int ne = eval(m);
                int dE = ne - cur_e;
                if (dE <= 0 || (dE < 10 && rng.uniform() < ptbl[dE])) {
                    cur_e = ne;
                    if (cur_e < best_e) {
                        best_e = cur_e;
                        if (best_e < global_best) {
                            #pragma omp critical
                            {
                                if (best_e < global_best) {
                                    global_best = best_e;
                                    cout << "  [TOPO1] new best E=" << best_e << "/95 (tid=" << tid << " rst=" << rst << ")" << endl;
                                }
                            }
                        }
                        if (best_e == 0) {
                            #pragma omp critical
                            {
                                if (!won.exchange(true)) {
                                    cout << "EXACT_WIN_MC5_TOPO1";
                                    for (int j = 0; j < 11; j++) cout << " m" << j << "=" << m[j];
                                    cout << endl;
                                }
                            }
                            break;
                        }
                    }
                } else {
                    m[k] ^= (1u << b);
                }
            }
        }
    }
    cout << "TOPO1 done: won=" << won.load() << " best_E=" << global_best << endl;
    return won.load();
}

// Topology 2: General unconstrained 5-AND DAG (MC <= 5)!
// Gate k (0..4): L_k, R_k on (0..7, t_0..t_{k-1}) [8+k bits], F = Lout on (0..7, t_0..t_4) [13 bits]
bool search_general_mc5(int secs) {
    cout << "\n=== GENERAL MC=5 DAG (unconstrained 5-AND straight-line!) ===" << endl;
    const int nbits[11] = {8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13};
    atomic<bool> won(false);
    int global_best = 99;
    auto t0 = chrono::steady_clock::now();

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        RNG rng(9876543ULL * (tid + 1) + 99);
        int rst = 0;
        u128 W[13];
        for (int i = 0; i < 8; i++) W[i] = BASE[i];

        auto eval = [&](const uint16_t m[11]) -> int {
            W[8]  = lin_eval(W, m[0], 8)  & lin_eval(W, m[1], 8);
            W[9]  = lin_eval(W, m[2], 9)  & lin_eval(W, m[3], 9);
            W[10] = lin_eval(W, m[4], 10) & lin_eval(W, m[5], 10);
            W[11] = lin_eval(W, m[6], 11) & lin_eval(W, m[7], 11);
            W[12] = lin_eval(W, m[8], 12) & lin_eval(W, m[9], 12);
            u128 f = lin_eval(W, m[10], 13);
            return pop128((f ^ TGT) & MASK95);
        };

        while (!won.load(memory_order_relaxed)) {
            if (chrono::duration_cast<chrono::seconds>(chrono::steady_clock::now() - t0).count() >= secs) break;
            rst++;
            uint16_t m[11];
            for (int k = 0; k < 11; k++) m[k] = (uint16_t)(rng.next() & ((1u << nbits[k]) - 1));
            int cur_e = eval(m);
            int best_e = cur_e;

            const int STEPS = 4000000;
            const double T_hi = 1.8, T_lo = 0.08;
            double inv_s = 1.0 / STEPS;
            double ptbl[10];
            auto upd = [&](double T) { for (int d = 1; d < 10; d++) ptbl[d] = exp(-d / T); };
            upd(T_hi);

            for (int st = 0; st < STEPS; st++) {
                if ((st & 4095) == 0) {
                    if (won.load(memory_order_relaxed)) break;
                    upd(T_hi * pow(T_lo / T_hi, st * inv_s));
                }
                uint64_t r = rng.next();
                int k = (int)(r % 11);
                int b = (int)((r >> 8) % nbits[k]);
                m[k] ^= (1u << b);
                int ne = eval(m);
                int dE = ne - cur_e;
                if (dE <= 0 || (dE < 10 && rng.uniform() < ptbl[dE])) {
                    cur_e = ne;
                    if (cur_e < best_e) {
                        best_e = cur_e;
                        if (best_e < global_best) {
                            #pragma omp critical
                            {
                                if (best_e < global_best) {
                                    global_best = best_e;
                                    cout << "  [GEN_MC5] new best E=" << best_e << "/95 (tid=" << tid << " rst=" << rst << ")" << endl;
                                }
                            }
                        }
                        if (best_e == 0) {
                            #pragma omp critical
                            {
                                if (!won.exchange(true)) {
                                    cout << "EXACT_WIN_MC5_GENERAL";
                                    for (int j = 0; j < 11; j++) cout << " m" << j << "=" << m[j];
                                    cout << endl;
                                }
                            }
                            break;
                        }
                    }
                } else {
                    m[k] ^= (1u << b);
                }
            }
        }
    }
    cout << "GEN_MC5 done: won=" << won.load() << " best_E=" << global_best << endl;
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
    search_topo1(75);
    search_general_mc5(75);
    return 0;
}
'''


def main():
    Path("/tmp/mc5_data.txt").write_text(
        f"{len(PATS)}\n" + "\n".join(f"{p} {y}" for p, y in zip(PATS, Q34)) + "\n"
    )
    Path("/tmp/mc5_sa.cpp").write_text(CPP_MC5)
    subprocess.run(["g++", "-O3", "-fopenmp", "-march=native", "/tmp/mc5_sa.cpp", "-o", "/tmp/mc5_sa"], check=True)
    print(f"[{time.time()-T0:.1f}s] Compiled /tmp/mc5_sa — launching 4-core __uint128_t SA!", flush=True)
    proc = subprocess.run(["/tmp/mc5_sa", "/tmp/mc5_data.txt"], capture_output=True, text=True)
    print(proc.stdout, flush=True)
    if proc.stderr: print("STDERR:", proc.stderr, flush=True)
    Path("/kaggle/working/mc5_sa_out.json").write_text(json.dumps({"stdout": proc.stdout}, indent=2))
    print(f"[{time.time()-T0:.1f}s] DONE!", flush=True)


if __name__ == "__main__":
    main()
