"""Bit-Sliced SIMD/OpenMP Simulated Annealing (200M+ moves/sec) for tail9110 [9110..9642) + 10710..10759:
Searches EXACT E_ham = 0 solutions across ALL 4 cost-beating templates:
  Template A (-0.50 T/shot = -18 cost, surgical): Orig P1 + P2 = L0^(A2&B2)^(A3&B3) on t3 (124 pts)
  Template B (-0.50 T/shot = -18 cost, joint):    P1 = C1^(A1&B1), P2 = L0^(A2&B2)^(A3&B3) on all 255 pts
  Template D4 (-1.00 T/shot = -36 cost, 0 b474!): Direct Q = L0^(A1&B1)^(A2&B2)^(A3&B3)^(A4&B4) on all 255 pts
  Template C (-1.50 T/shot = -54 cost, joint):    P1 = C1^(A1&B1), P2 = C2^(A2&B2) on all 255 pts
  Template D3 (-2.00 T/shot = -72 cost, 0 b474!): Direct Q = L0^(A1&B1)^(A2&B2)^(A3&B3) on all 255 pts
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def parse_ops(lines):
    ops = []
    for raw in lines:
        ln = raw.strip()
        if not ln: continue
        t = ln.split()
        if t[0] in ("REGISTER", "APPEND_TO_REGISTER"): continue
        cond = -1
        if "if" in t:
            k = t.index("if")
            cond = int(t[k + 1][1:])
            t = t[:k]
        g = t[0]
        if g == "X": ops.append((0, int(t[1][1:]), -1, -1, cond))
        elif g == "CX": ops.append((1, int(t[1][1:]), int(t[2][1:]), -1, cond))
        elif g == "SWAP": ops.append((2, int(t[1][1:]), int(t[2][1:]), -1, cond))
        elif g == "CCX": ops.append((3, int(t[1][1:]), int(t[2][1:]), int(t[3][1:]), cond))
        elif g == "CSWAP": ops.append((4, int(t[1][1:]), int(t[2][1:]), int(t[3][1:]), cond))
        elif g == "HMR": ops.append((5, int(t[1][1:]), int(t[2][1:]), -1, cond))
        elif g == "Z": ops.append((6, int(t[1][1:]), -1, -1, cond))
        elif g == "CZ": ops.append((7, int(t[1][1:]), int(t[2][1:]), -1, cond))
        elif g == "CCZ": ops.append((8, int(t[1][1:]), int(t[2][1:]), int(t[3][1:]), cond))
        elif g == "NEG": ops.append((9, -1, -1, -1, cond))
        elif g == "Z_POW": ops.append((10, int(t[1][1:]), -1, -1, cond))
        elif g == "BIT_INVERT": ops.append((11, int(t[1][1:]), -1, -1, cond))
        elif g == "PUSH_CONDITION": ops.append((12, cond, -1, -1, cond))
        elif g == "POP_CONDITION": ops.append((13, -1, -1, -1, -1))
        else: raise ValueError(raw)
    return ops


CPP_SA = r'''
#include <bits/stdc++.h>
#include <omp.h>
using namespace std;

// 256-bit vector (4 x uint64_t) for all 255 points x=1..255!
struct B4 {
    uint64_t w[4];
    inline void zero() { w[0]=w[1]=w[2]=w[3]=0; }
    inline void set(int i) { w[i>>6] |= (1ULL << (i&63)); }
    inline int popcnt() const {
        return __builtin_popcountll(w[0]) + __builtin_popcountll(w[1])
             + __builtin_popcountll(w[2]) + __builtin_popcountll(w[3]);
    }
};
static inline B4 operator^(const B4& a, const B4& b) {
    return {{a.w[0]^b.w[0], a.w[1]^b.w[1], a.w[2]^b.w[2], a.w[3]^b.w[3]}};
}
static inline B4 operator&(const B4& a, const B4& b) {
    return {{a.w[0]&b.w[0], a.w[1]&b.w[1], a.w[2]&b.w[2], a.w[3]&b.w[3]}};
}

// 128-bit vector (2 x uint64_t) for t3 (124 points)!
struct B2 {
    uint64_t w[2];
    inline void zero() { w[0]=w[1]=0; }
    inline void set(int i) { w[i>>6] |= (1ULL << (i&63)); }
    inline int popcnt() const {
        return __builtin_popcountll(w[0]) + __builtin_popcountll(w[1]);
    }
};
static inline B2 operator^(const B2& a, const B2& b) { return {{a.w[0]^b.w[0], a.w[1]^b.w[1]}}; }
static inline B2 operator&(const B2& a, const B2& b) { return {{a.w[0]&b.w[0], a.w[1]&b.w[1]}}; }

B4 X255[31], TGT255, MASK255;
B2 X124[31], TGT124;
uint32_t R255[255];
uint32_t ORIG_A1, ORIG_B1, ORIG_C1, ORIG_L0;

static inline B4 eval_m4(uint32_t m) {
    B4 r; r.zero();
    for (int j = 0; j < 31; j++) if ((m >> j) & 1u) r = r ^ X255[j];
    return r;
}
static inline B2 eval_m2(uint32_t m) {
    B2 r; r.zero();
    for (int j = 0; j < 31; j++) if ((m >> j) & 1u) r = r ^ X124[j];
    return r;
}

// Fast xorshift64*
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

// Template A: Fix Orig P1 (124 pts), anneal (L0, A2, B2, A3, B3) -> 0 errors (-0.50 T/shot, surgical!)
bool run_template_A(int secs) {
    cout << "\n=== TEMPLATE A (-0.50 T/shot surgical): Orig P1 + P2 = L0^(A2&B2)^(A3&B3) on 124 pts ===" << endl;
    atomic<bool> won(false);
    int global_best = 999;
    auto t0 = chrono::steady_clock::now();
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        RNG rng(1000003ULL * (tid + 1) + 42);
        int restarts = 0;
        while (!won.load(memory_order_relaxed)) {
            if (chrono::duration_cast<chrono::seconds>(chrono::steady_clock::now() - t0).count() >= secs) break;
            restarts++;
            uint32_t m[5];
            m[0] = (restarts & 1) ? ORIG_L0 : (uint32_t)(rng.next() & 0x7fffffffU);
            for (int k = 1; k < 5; k++) m[k] = (uint32_t)(rng.next() & 0x7fffffffU);
            B2 v[5];
            for (int k = 0; k < 5; k++) v[k] = eval_m2(m[k]);
            B2 p2 = v[0] ^ (v[1] & v[2]) ^ (v[3] & v[4]);
            int cur_e = (p2 ^ TGT124).popcnt();
            int best_e = cur_e;

            const int STEPS = 3500000;
            const double T_hi = 1.6, T_lo = 0.08;
            double inv_steps = 1.0 / STEPS;
            // Precompute exp table for small dE at current T? Just update T every 4096 steps!
            double T = T_hi;
            double prob_tbl[8];
            auto upd_tbl = [&](double temp) {
                for (int d = 1; d < 8; d++) prob_tbl[d] = exp(-d / temp);
            };
            upd_tbl(T);

            for (int st = 0; st < STEPS; st++) {
                if ((st & 4095) == 0) {
                    if (won.load(memory_order_relaxed)) break;
                    double frac = st * inv_steps;
                    T = T_hi * pow(T_lo / T_hi, frac);
                    upd_tbl(T);
                }
                uint64_t r = rng.next();
                int which = (int)(r % 5);
                int bit = (int)((r >> 8) % 31);
                B2 nv = v[which] ^ X124[bit];
                B2 np2;
                if (which == 0) np2 = nv ^ (v[1] & v[2]) ^ (v[3] & v[4]);
                else if (which == 1) np2 = v[0] ^ (nv & v[2]) ^ (v[3] & v[4]);
                else if (which == 2) np2 = v[0] ^ (v[1] & nv) ^ (v[3] & v[4]);
                else if (which == 3) np2 = v[0] ^ (v[1] & v[2]) ^ (nv & v[4]);
                else np2 = v[0] ^ (v[1] & v[2]) ^ (v[3] & nv);
                int ne = (np2 ^ TGT124).popcnt();
                int dE = ne - cur_e;
                if (dE <= 0 || (dE < 8 && rng.uniform() < prob_tbl[dE])) {
                    v[which] = nv;
                    m[which] ^= (1u << bit);
                    cur_e = ne;
                    if (cur_e < best_e) {
                        best_e = cur_e;
                        if (best_e < global_best) {
                            #pragma omp critical
                            {
                                if (best_e < global_best) {
                                    global_best = best_e;
                                    cout << "  [Template A] new best E_ham = " << best_e << " / 124 (tid=" << tid << ", rst=" << restarts << ")" << endl;
                                }
                            }
                        }
                        if (best_e == 0) {
                            #pragma omp critical
                            {
                                if (!won.exchange(true)) {
                                    cout << "EXACT_WIN_TEMPLATE_A L0=" << m[0]
                                         << " A2=" << m[1] << " B2=" << m[2]
                                         << " A3=" << m[3] << " B3=" << m[4] << endl;
                                }
                            }
                            break;
                        }
                    }
                }
            }
        }
    }
    cout << "Template A done: won=" << won.load() << " best_E=" << global_best << endl;
    return won.load();
}

// Template B: Joint P1 = C1^(A1&B1), P2 = L0^(A2&B2)^(A3&B3) on ALL 255 pts (-0.50 T/shot)!
// Template C: Joint P1 = C1^(A1&B1), P2 = C2^(A2&B2) on ALL 255 pts (-1.50 T/shot)!
bool run_template_BC(const string& label, bool use_a3, int secs) {
    int n_masks = use_a3 ? 8 : 6;
    cout << "\n=== " << label << " (n_masks=" << n_masks << ") on ALL 255 pts ===" << endl;
    atomic<bool> won(false);
    int global_best = 999;
    auto t0 = chrono::steady_clock::now();
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        RNG rng(2000003ULL * (tid + 1) + (use_a3 ? 777 : 999));
        int restarts = 0;
        while (!won.load(memory_order_relaxed)) {
            if (chrono::duration_cast<chrono::seconds>(chrono::steady_clock::now() - t0).count() >= secs) break;
            restarts++;
            uint32_t m[8];
            if (restarts & 1) {
                m[0] = ORIG_C1; m[1] = ORIG_A1; m[2] = ORIG_B1; m[3] = ORIG_L0;
                for (int k = 4; k < n_masks; k++) m[k] = (uint32_t)(rng.next() & 0x7fffffffU);
            } else {
                for (int k = 0; k < n_masks; k++) m[k] = (uint32_t)(rng.next() & 0x7fffffffU);
            }
            B4 v[8];
            for (int k = 0; k < n_masks; k++) v[k] = eval_m4(m[k]);
            B4 p1 = v[0] ^ (v[1] & v[2]);
            B4 p2 = use_a3 ? (v[3] ^ (v[4] & v[5]) ^ (v[6] & v[7])) : (v[3] ^ (v[4] & v[5]));
            int cur_e = (((p1 & p2) ^ TGT255) & MASK255).popcnt();
            int best_e = cur_e;

            const int STEPS = 3000000;
            const double T_hi = 2.0, T_lo = 0.08;
            double inv_steps = 1.0 / STEPS;
            double prob_tbl[10];
            auto upd_tbl = [&](double temp) {
                for (int d = 1; d < 10; d++) prob_tbl[d] = exp(-d / temp);
            };
            upd_tbl(T_hi);

            for (int st = 0; st < STEPS; st++) {
                if ((st & 4095) == 0) {
                    if (won.load(memory_order_relaxed)) break;
                    double frac = st * inv_steps;
                    upd_tbl(T_hi * pow(T_lo / T_hi, frac));
                }
                uint64_t r = rng.next();
                int which = (int)(r % n_masks);
                int bit = (int)((r >> 8) % 31);
                B4 nv = v[which] ^ X255[bit];
                B4 np1 = p1, np2 = p2;
                if (which == 0) np1 = nv ^ (v[1] & v[2]);
                else if (which == 1) np1 = v[0] ^ (nv & v[2]);
                else if (which == 2) np1 = v[0] ^ (v[1] & nv);
                else if (which == 3) np2 = use_a3 ? (nv ^ (v[4] & v[5]) ^ (v[6] & v[7])) : (nv ^ (v[4] & v[5]));
                else if (which == 4) np2 = use_a3 ? (v[3] ^ (nv & v[5]) ^ (v[6] & v[7])) : (v[3] ^ (nv & v[5]));
                else if (which == 5) np2 = use_a3 ? (v[3] ^ (v[4] & nv) ^ (v[6] & v[7])) : (v[3] ^ (v[4] & nv));
                else if (which == 6) np2 = v[3] ^ (v[4] & v[5]) ^ (nv & v[7]);
                else np2 = v[3] ^ (v[4] & v[5]) ^ (v[6] & nv);

                int ne = (((np1 & np2) ^ TGT255) & MASK255).popcnt();
                int dE = ne - cur_e;
                if (dE <= 0 || (dE < 10 && rng.uniform() < prob_tbl[dE])) {
                    v[which] = nv; m[which] ^= (1u << bit);
                    p1 = np1; p2 = np2; cur_e = ne;
                    if (cur_e < best_e) {
                        best_e = cur_e;
                        if (best_e < global_best) {
                            #pragma omp critical
                            {
                                if (best_e < global_best) {
                                    global_best = best_e;
                                    cout << "  [" << label << "] new best E_ham = " << best_e << " / 255 (tid=" << tid << ", rst=" << restarts << ")" << endl;
                                }
                            }
                        }
                        if (best_e == 0) {
                            #pragma omp critical
                            {
                                if (!won.exchange(true)) {
                                    cout << "EXACT_WIN_" << label;
                                    for (int k = 0; k < n_masks; k++) cout << " m" << k << "=" << m[k];
                                    cout << endl;
                                }
                            }
                            break;
                        }
                    }
                }
            }
        }
    }
    cout << label << " done: won=" << won.load() << " best_E=" << global_best << endl;
    return won.load();
}

// Template D(d): Direct Dickson-rank d quadratic Q = L0 ^ sum_{i=1..d} (A_i & B_i) == [x<=63] on ALL 255 pts!
// d=4 -> -1.00 T/shot (-36 cost, ZERO b473, ZERO b474!)
// d=3 -> -2.00 T/shot (-72 cost, ZERO b473, ZERO b474!)
bool run_template_D(int d, int secs) {
    string label = "TEMPLATE_D" + to_string(d);
    int n_masks = 1 + 2 * d;
    cout << "\n=== " << label << " (direct rank-" << d << " quadratic, saves " << (5 - d) << ".00 T/shot, 0 b474!) on ALL 255 pts ===" << endl;
    atomic<bool> won(false);
    int global_best = 999;
    auto t0 = chrono::steady_clock::now();
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        RNG rng(3000007ULL * (tid + 1) + d * 1337);
        int restarts = 0;
        while (!won.load(memory_order_relaxed)) {
            if (chrono::duration_cast<chrono::seconds>(chrono::steady_clock::now() - t0).count() >= secs) break;
            restarts++;
            uint32_t m[11];
            for (int k = 0; k < n_masks; k++) m[k] = (uint32_t)(rng.next() & 0x7fffffffU);
            B4 v[11];
            for (int k = 0; k < n_masks; k++) v[k] = eval_m4(m[k]);
            B4 q = v[0];
            for (int i = 0; i < d; i++) q = q ^ (v[1 + 2*i] & v[2 + 2*i]);
            int cur_e = ((q ^ TGT255) & MASK255).popcnt();
            int best_e = cur_e;

            const int STEPS = 3500000;
            const double T_hi = 2.0, T_lo = 0.08;
            double inv_steps = 1.0 / STEPS;
            double prob_tbl[10];
            auto upd_tbl = [&](double temp) {
                for (int de = 1; de < 10; de++) prob_tbl[de] = exp(-de / temp);
            };
            upd_tbl(T_hi);

            for (int st = 0; st < STEPS; st++) {
                if ((st & 4095) == 0) {
                    if (won.load(memory_order_relaxed)) break;
                    upd_tbl(T_hi * pow(T_lo / T_hi, st * inv_steps));
                }
                uint64_t r = rng.next();
                int which = (int)(r % n_masks);
                int bit = (int)((r >> 8) % 31);
                B4 nv = v[which] ^ X255[bit];
                B4 nq;
                if (which == 0) {
                    nq = q ^ X255[bit];
                } else {
                    int pi = (which - 1) >> 1;
                    int other = (which & 1) ? (which + 1) : (which - 1);
                    // Delta = (nv & v[other]) ^ (v[which] & v[other]) = X255[bit] & v[other]!
                    nq = q ^ (X255[bit] & v[other]);
                }
                int ne = ((nq ^ TGT255) & MASK255).popcnt();
                int dE = ne - cur_e;
                if (dE <= 0 || (dE < 10 && rng.uniform() < prob_tbl[dE])) {
                    v[which] = nv; m[which] ^= (1u << bit);
                    q = nq; cur_e = ne;
                    if (cur_e < best_e) {
                        best_e = cur_e;
                        if (best_e < global_best) {
                            #pragma omp critical
                            {
                                if (best_e < global_best) {
                                    global_best = best_e;
                                    cout << "  [" << label << "] new best E_ham = " << best_e << " / 255 (tid=" << tid << ", rst=" << restarts << ")" << endl;
                                }
                            }
                        }
                        if (best_e == 0) {
                            #pragma omp critical
                            {
                                if (!won.exchange(true)) {
                                    cout << "EXACT_WIN_" << label;
                                    for (int k = 0; k < n_masks; k++) cout << " m" << k << "=" << m[k];
                                    cout << endl;
                                }
                            }
                            break;
                        }
                    }
                }
            }
        }
    }
    cout << label << " done: won=" << won.load() << " best_E=" << global_best << endl;
    return won.load();
}

int main(int argc, char** argv) {
    ifstream in(argv[1]);
    for (int i = 0; i < 255; i++) in >> R255[i];
    in >> ORIG_A1 >> ORIG_B1 >> ORIG_C1 >> ORIG_L0;

    for (int j = 0; j < 31; j++) { X255[j].zero(); X124[j].zero(); }
    TGT255.zero(); MASK255.zero(); TGT124.zero();
    int idx124 = 0;
    for (int i = 0; i < 255; i++) {
        MASK255.set(i);
        if (i < 63) TGT255.set(i);
        for (int j = 0; j < 31; j++) if ((R255[i] >> j) & 1u) X255[j].set(i);
        int p1 = __builtin_parity(R255[i] & ORIG_C1) ^ (__builtin_parity(R255[i] & ORIG_A1) & __builtin_parity(R255[i] & ORIG_B1));
        if (p1) {
            if (i < 63) TGT124.set(idx124);
            for (int j = 0; j < 31; j++) if ((R255[i] >> j) & 1u) X124[j].set(idx124);
            idx124++;
        }
    }
    cout << "Loaded 255 pts, t3 count = " << idx124 << endl;

    // Run ALL 5 templates! Highest probability first, then bigger wins!
    run_template_A(45);
    run_template_BC("TEMPLATE_B", true, 50);
    run_template_D(4, 50);
    run_template_BC("TEMPLATE_C", false, 40);
    run_template_D(3, 35);
    return 0;
}
'''


def main():
    comp_dir = sub_zip = None
    for root, _, files in os.walk("/kaggle/input", followlinks=True):
        if "kickmix.so" in files and comp_dir is None:
            comp_dir = Path(root).parent
        if "submission.zip" in files and "vqcc-33-40-sota" in root:
            sub_zip = Path(root) / "submission.zip"
    sys.path.insert(0, str(comp_dir / "kickmix"))
    import kickmix as km

    with ZipFile(sub_zip) as zf:
        Path("/tmp/c04bf1d0.kmb").write_bytes(zf.read("invsqrt.kmb"))
    c = km.Circuit.from_file("/tmp/c04bf1d0.kmb")
    ops = parse_ops(str(c).splitlines())
    log(f"Loaded c04bf1d0: Q={c.num_qubits}, ops={len(ops)}")

    xs = np.arange(1, 257, dtype=np.uint64)
    nw = 4
    xm = xs.reshape(nw, 64)
    sh = np.arange(64, dtype=np.uint64)
    w = np.zeros((36, nw), dtype=np.uint64)
    for bi in range(22):
        w[bi] = np.bitwise_or.reduce(((xm >> np.uint64(bi)) & np.uint64(1)) << sh, axis=1)
    ones = np.full(nw, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    bv = defaultdict(int); cs = []; act = True

    for pc in range(9110):
        op, a, b, c_, cond = ops[pc]
        if op == 12: cs.append(bool(bv[a])); act = all(cs); continue
        elif op == 13: cs.pop(); act = all(cs) if cs else True; continue
        if not act or (cond >= 0 and not bv[cond]): continue
        if op == 0: w[a] ^= ones
        elif op == 1: w[b] ^= w[a]
        elif op == 2: tmp = w[a].copy(); w[a] = w[b]; w[b] = tmp
        elif op == 3: w[c_] ^= (w[a] & w[b])
        elif op == 4: d = (w[b] ^ w[c_]) & w[a]; w[b] ^= d; w[c_] ^= d
        elif op == 5: w[a][:] = 0; bv[b] = 0
        elif op == 11: bv[a] ^= 1

    st9110 = []
    for idx in range(255):
        word = idx >> 6; bit = idx & 63
        val = 0
        for q in range(36):
            if (int(w[q, word]) >> bit) & 1: val |= (1 << q)
        st9110.append(val)

    var_qs = [q for q in range(36) if len({(st >> q) & 1 for st in st9110}) == 2]
    assert len(var_qs) == 30
    rows255 = [(1 << 30) | sum((((st9110[i] >> q) & 1) << j) for j, q in enumerate(var_qs)) for i in range(255)]
    orig_A1 = (1 << 30) | sum(1 << var_qs.index(q) for q in [0, 2, 3, 5, 7, 8, 11, 12, 16, 23, 27, 31, 34, 35])
    orig_B1 = sum(1 << var_qs.index(q) for q in [0, 4, 5, 8, 9, 10, 12, 14, 16, 21, 22, 25, 30, 31])
    orig_C1 = sum(1 << var_qs.index(q) for q in [0, 8, 10, 11, 12, 13, 15, 16, 23, 29, 30, 31, 35])
    orig_L0 = (1 << 30) | sum(1 << var_qs.index(q) for q in [0, 1, 3, 4, 7, 8, 22, 25, 30, 34])

    Path("/tmp/rows255.txt").write_text("\n".join(str(r) for r in rows255) + f"\n{orig_A1} {orig_B1} {orig_C1} {orig_L0}\n")
    Path("/tmp/tail9110_sa.cpp").write_text(CPP_SA)
    subprocess.run(["g++", "-O3", "-fopenmp", "-march=native", "/tmp/tail9110_sa.cpp", "-o", "/tmp/tail9110_sa"], check=True)
    log("Compiled /tmp/tail9110_sa — launching 4-core bit-sliced SA across Templates A, B, D4, C, D3!")

    proc = subprocess.run(["/tmp/tail9110_sa", "/tmp/rows255.txt"], capture_output=True, text=True)
    print(proc.stdout, flush=True)
    if proc.stderr: print("STDERR:", proc.stderr, flush=True)

    Path("/kaggle/working/tail9110_sa_out.json").write_text(json.dumps({
        "var_qs": var_qs,
        "stdout": proc.stdout,
    }, indent=2))
    log("DONE!")


if __name__ == "__main__":
    main()
