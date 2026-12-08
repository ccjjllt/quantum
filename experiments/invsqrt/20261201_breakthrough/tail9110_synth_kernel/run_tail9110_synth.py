"""OpenMP C++ Synthesizer for tail9110 [9110..9642) + 10710..10759 in c04bf1d0:
Eliminates 9528: CCX if b473 (-0.50 T/shot = -18.00 cost!) OR BOTH 9280 + 9528 (-1.50 T/shot = -54.00 cost!)
by finding optimal P1 = C1 ^ (A1 & B1) + rank-1/rank-2 quadratic P2 = L0 ^ (A2 & B2) [^ (A3 & B3)]!
Also inspects [10117..10540) small-x (x=1..15) payload!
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
        elif g == "PUSH_CONDITION": ops.append((12, cond, -1, -1, -1))
        elif g == "POP_CONDITION": ops.append((13, -1, -1, -1, -1))
        else: raise ValueError(raw)
    return ops


CPP_CODE = r'''
#include <bits/stdc++.h>
#include <omp.h>
using namespace std;

static const int NV = 31; // bits 0..29 = var_qs, bit 30 = const 1
uint32_t R255[255];

static inline int par32(uint32_t x) { return __builtin_parity(x); }

// Fast exact RREF on 31-bit rows (no RHS) -> returns nullspace basis in out_ns
int nullspace_rref(const uint32_t* rows, int n, uint32_t out_ns[32]) {
    uint32_t piv[31];
    int has[31];
    memset(has, 0, sizeof(has));
    int piv_list[31], np = 0;
    for (int i = 0; i < n; i++) {
        uint32_t x = rows[i];
        for (int j = 0; j < np; j++) {
            int p = piv_list[j];
            if ((x >> p) & 1u) x ^= piv[p];
        }
        if (x) {
            int p = __builtin_ctz(x);
            for (int j = 0; j < np; j++) {
                int q = piv_list[j];
                if ((piv[q] >> p) & 1u) piv[q] ^= x;
            }
            piv[p] = x;
            has[p] = 1;
            piv_list[np++] = p;
        }
    }
    int k = 0;
    for (int fc = 0; fc < NV; fc++) {
        if (has[fc]) continue;
        uint32_t v = (1u << fc);
        for (int j = 0; j < np; j++) {
            int p = piv_list[j];
            if ((piv[p] >> fc) & 1u) v |= (1u << p);
        }
        out_ns[k++] = v;
    }
    return k;
}

// Fast exact RREF with 1-bit RHS at bit 31! Returns false if inconsistent;
// else fills L_part (particular sol) and out_ns[0..nk-1] (nullspace basis).
bool solve_quadrant(const uint32_t* rows, const uint8_t* tgts, int n, uint32_t &L_part, uint32_t out_ns[32], int &nk) {
    uint32_t piv[31];
    uint8_t prhs[31];
    int has[31];
    memset(has, 0, sizeof(has));
    int piv_list[31], np = 0;
    for (int i = 0; i < n; i++) {
        uint32_t x = rows[i];
        uint8_t r = tgts[i];
        for (int j = 0; j < np; j++) {
            int p = piv_list[j];
            if ((x >> p) & 1u) { x ^= piv[p]; r ^= prhs[p]; }
        }
        if (x == 0) {
            if (r) return false;
        } else {
            int p = __builtin_ctz(x);
            for (int j = 0; j < np; j++) {
                int q = piv_list[j];
                if ((piv[q] >> p) & 1u) { piv[q] ^= x; prhs[q] ^= r; }
            }
            piv[p] = x;
            prhs[p] = r;
            has[p] = 1;
            piv_list[np++] = p;
        }
    }
    L_part = 0;
    for (int j = 0; j < np; j++) {
        int p = piv_list[j];
        if (prhs[p]) L_part |= (1u << p);
    }
    nk = 0;
    for (int fc = 0; fc < NV; fc++) {
        if (has[fc]) continue;
        uint32_t v = (1u << fc);
        for (int j = 0; j < np; j++) {
            int p = piv_list[j];
            if ((piv[p] >> fc) & 1u) v |= (1u << p);
        }
        out_ns[nk++] = v;
    }
    return true;
}

struct P1Cand {
    int k;
    uint32_t A, B, C; // P1 = C ^ (A & B), == 1 on 0..62, == 1 on k bad in 63..254
    vector<int> surv_bad;
};

bool eval_A_best_P1(uint32_t A, int &out_k, uint32_t &out_C, uint32_t &out_D) {
    uint32_t g0[64], g1[64];
    int n0 = 0, n1 = 0;
    for (int i = 0; i < 63; i++) {
        if (par32(R255[i] & A)) g1[n1++] = R255[i];
        else g0[n0++] = R255[i];
    }
    if (n0 > 35 || n1 > 35) return false;
    uint32_t ns0[32], ns1[32];
    int d0 = nullspace_rref(g0, n0, ns0);
    if (d0 < 2) return false;
    int d1 = nullspace_rref(g1, n1, ns1);
    if (d1 < 2) return false;

    // Build basis mod A on g0, and mod (A^(1<<30)) on g1!
    auto build_coset = [](const uint32_t* ns, int d, uint32_t excl, vector<uint32_t>& sp) {
        uint32_t piv[32]; int pbit[32]; int np = 0;
        if (excl) { piv[0] = excl; pbit[0] = __builtin_ctz(excl); np = 1; }
        uint32_t basis[12]; int nb = 0;
        for (int i = 0; i < d && nb < 10; i++) {
            uint32_t x = ns[i];
            for (int j = 0; j < np; j++) if ((x >> pbit[j]) & 1u) x ^= piv[j];
            if (x) {
                piv[np] = x; pbit[np] = __builtin_ctz(x); np++;
                basis[nb++] = ns[i];
            }
        }
        sp.clear();
        sp.push_back(0);
        for (int i = 0; i < nb; i++) {
            size_t sz = sp.size();
            for (size_t j = 0; j < sz; j++) sp.push_back(sp[j] ^ basis[i]);
        }
    };
    vector<uint32_t> sp0, sp1;
    build_coset(ns0, d0, A, sp0);
    build_coset(ns1, d1, A ^ (1u << 30), sp1);
    if (sp0.size() <= 1 || sp1.size() <= 1) return false;

    uint32_t b0[192], b1[192];
    int nb0 = 0, nb1 = 0;
    for (int i = 63; i < 255; i++) {
        if (par32(R255[i] & A)) b1[nb1++] = R255[i];
        else b0[nb0++] = R255[i];
    }
    int best0 = 192; uint32_t bestC = 0;
    for (size_t j = 1; j < sp0.size(); j++) {
        uint32_t C = sp0[j] ^ (1u << 30);
        int s = 0;
        for (int i = 0; i < nb0; i++) s += par32(b0[i] & C);
        if (s < best0) { best0 = s; bestC = C; }
    }
    int best1 = 192; uint32_t bestD = 0;
    for (size_t j = 1; j < sp1.size(); j++) {
        uint32_t D = sp1[j] ^ (1u << 30);
        int s = 0;
        for (int i = 0; i < nb1; i++) s += par32(b1[i] & D);
        if (s < best1) { best1 = s; bestD = D; }
    }
    out_k = best0 + best1;
    out_C = bestC;
    out_D = bestD;
    return true;
}

// Try to solve P2 = L0 ^ (A2 & B2) (1 CCX!) or P2 = L0 ^ (A2 & B2) ^ (A3 & B3) (2 CCX, 0T b473!)
// on M = 63 + k points (rows[0..M-1], tgts[0..M-1])!
bool solve_P2_for_P1(const P1Cand &p1, int time_budget_ms) {
    int M = 63 + (int)p1.surv_bad.size();
    vector<uint32_t> pts(M);
    vector<uint8_t> tgt(M);
    for (int i = 0; i < 63; i++) { pts[i] = R255[i]; tgt[i] = 1; }
    for (size_t i = 0; i < p1.surv_bad.size(); i++) { pts[63 + i] = R255[p1.surv_bad[i]]; tgt[63 + i] = 0; }

    auto t_start = chrono::steady_clock::now();

    // 1. Quick 1-CCX test: P2 = L0 ^ (A2 & B2) (SAVES -1.50 T/shot = -54 cost!!)
    bool found_r1 = false;
    #pragma omp parallel
    {
        mt19937_64 rng(9991 + omp_get_thread_num() * 13337 + p1.k * 77);
        uint32_t q0[256], q1[256], ns0[32], ns1[32];
        uint8_t t0[256], t1[256];
        for (int it = 0; it < 200000 && !found_r1; it++) {
            uint32_t A2 = (rng() % ((1u << 30) - 1)) + 1;
            int n0 = 0, n1 = 0;
            for (int i = 0; i < M; i++) {
                if (par32(pts[i] & A2)) { q1[n1] = pts[i]; t1[n1++] = tgt[i]; }
                else { q0[n0] = pts[i]; t0[n0++] = tgt[i]; }
            }
            if (n0 > 35 || n1 > 35) continue;
            uint32_t L0, D0; int nk0, nk1;
            if (!solve_quadrant(q0, t0, n0, L0, ns0, nk0)) continue;
            if (!solve_quadrant(q1, t1, n1, D0, ns1, nk1)) continue;
            uint32_t B2 = L0 ^ D0;
            // Verify on all M points!
            bool ok = true;
            for (int i = 0; i < M; i++) {
                int v = par32(pts[i] & L0) ^ (par32(pts[i] & A2) & par32(pts[i] & B2));
                if (v != tgt[i]) { ok = false; break; }
            }
            if (ok) {
                #pragma omp critical
                {
                    if (!found_r1) {
                        found_r1 = true;
                        cout << "MEGA_WIN_P2_RANK1 k=" << p1.k
                             << " A1=" << p1.A << " B1=" << p1.B << " C1=" << p1.C
                             << " L0=" << L0 << " A2=" << A2 << " B2=" << B2 << endl;
                    }
                }
            }
        }
    }
    if (found_r1) return true;

    // 2. 2-CCX, 0-T b473 test: P2 = L0 ^ (A2 & B2) ^ (A3 & B3) (SAVES -0.50 T/shot = -18.00 cost!!)
    // First find a pool of "good" A's that split M points with max(|Q_0|, |Q_1|) <= 58 (or low rank!)
    bool found_r2 = false;
    long long total_checked = 0;
    int best_def = 99;
    #pragma omp parallel
    {
        mt19937_64 rng(20261201 + omp_get_thread_num() * 7919 + p1.A);
        uint32_t q[4][256], ns[4][32];
        uint8_t tq[4][256];
        int cnt[4], nk[4];
        uint32_t L[4];
        long long loc_chk = 0;
        while (!found_r2) {
            if ((loc_chk & 4095) == 0) {
                auto now = chrono::steady_clock::now();
                if (chrono::duration_cast<chrono::milliseconds>(now - t_start).count() >= time_budget_ms) break;
            }
            loc_chk++;
            uint32_t A2 = (rng() % ((1u << 30) - 1)) + 1;
            uint32_t A3 = (rng() % ((1u << 30) - 1)) + 1;
            if (A2 == A3) continue;
            cnt[0] = cnt[1] = cnt[2] = cnt[3] = 0;
            for (int i = 0; i < M; i++) {
                int qi = (par32(pts[i] & A2) << 1) | par32(pts[i] & A3);
                q[qi][cnt[qi]] = pts[i];
                tq[qi][cnt[qi]++] = tgt[i];
            }
            if (cnt[0] > 32 || cnt[1] > 32 || cnt[2] > 32 || cnt[3] > 32) continue;
            bool ok4 = true;
            for (int qi = 0; qi < 4; qi++) {
                if (!solve_quadrant(q[qi], tq[qi], cnt[qi], L[qi], ns[qi], nk[qi])) { ok4 = false; break; }
            }
            if (!ok4) continue;
            // Check if target_xor = L[0]^L[1]^L[2]^L[3] lies in K0 + K1 + K2 + K3!
            uint32_t need = L[0] ^ L[1] ^ L[2] ^ L[3];
            // Collect all basis vectors from K0..K3 with origin tags
            uint32_t piv[32]; int pbit[32];
            __uint128_t pmask[32];
            int np = 0;
            uint32_t all_v[128]; int all_q[128]; int tot_v = 0;
            for (int qi = 0; qi < 4; qi++) {
                for (int j = 0; j < nk[qi]; j++) {
                    uint32_t v = ns[qi][j];
                    int id = tot_v++;
                    all_v[id] = v; all_q[id] = qi;
                    __uint128_t cm = ((__uint128_t)1 << id);
                    uint32_t x = v;
                    for (int p = 0; p < np; p++) {
                        if ((x >> pbit[p]) & 1u) { x ^= piv[p]; cm ^= pmask[p]; }
                    }
                    if (x) {
                        piv[np] = x; pbit[np] = __builtin_ctz(x); pmask[np] = cm; np++;
                    }
                }
            }
            int def = NV - np;
            if (def < best_def) {
                #pragma omp critical
                { if (def < best_def) best_def = def; }
            }
            // Reduce need!
            uint32_t x = need;
            __uint128_t sol_m = 0;
            for (int p = 0; p < np; p++) {
                if ((x >> pbit[p]) & 1u) { x ^= piv[p]; sol_m ^= pmask[p]; }
            }
            if (x == 0) {
                // RECONSTRUCT EXACT k0, k1, k2, k3!
                uint32_t kv[4] = {0, 0, 0, 0};
                for (int id = 0; id < tot_v; id++) {
                    if ((sol_m >> id) & 1) kv[all_q[id]] ^= all_v[id];
                }
                uint32_t L0 = L[0] ^ kv[0];
                uint32_t D3 = L[1] ^ kv[1];
                uint32_t D2 = L[2] ^ kv[2];
                uint32_t B3 = L0 ^ D3;
                uint32_t B2 = L0 ^ D2;
                // EXACT VERIFICATION ON ALL 255 POINTS (P1 & P2 == [x <= 63])!
                bool ok = true;
                for (int i = 0; i < 255; i++) {
                    int p1v = par32(R255[i] & p1.C) ^ (par32(R255[i] & p1.A) & par32(R255[i] & p1.B));
                    int p2v = par32(R255[i] & L0) ^ (par32(R255[i] & A2) & par32(R255[i] & B2))
                                                  ^ (par32(R255[i] & A3) & par32(R255[i] & B3));
                    int want = (i < 63) ? 1 : 0;
                    if ((p1v & p2v) != want) { ok = false; break; }
                }
                if (ok) {
                    #pragma omp critical
                    {
                        if (!found_r2) {
                            found_r2 = true;
                            cout << "WIN_P2_RANK2_0T_B473 k=" << p1.k
                                 << " A1=" << p1.A << " B1=" << p1.B << " C1=" << p1.C
                                 << " L0=" << L0 << " A2=" << A2 << " B2=" << B2
                                 << " A3=" << A3 << " B3=" << B3 << endl;
                        }
                    }
                }
            }
        }
        #pragma omp atomic
        total_checked += loc_chk;
    }
    cout << "  P1(k=" << p1.k << "): checked " << total_checked << " (A2,A3) pairs, min_codim=" << best_def
         << ", found_r2=" << found_r2 << endl;
    return found_r2;
}

int main(int argc, char** argv) {
    ifstream in(argv[1]);
    for (int i = 0; i < 255; i++) in >> R255[i];
    uint32_t orig_A1, orig_B1, orig_C1;
    in >> orig_A1 >> orig_B1 >> orig_C1;

    // Phase 1: Parallel hill-climbing + random search for minimum-k P1 = C1 ^ (A1 & B1)!
    cout << "=== PHASE 1: Searching minimum-k P1 = C1 ^ (A1 & B1) on 1..255 ===" << endl;
    vector<P1Cand> pool;
    // Add orig P1 first
    {
        P1Cand c; c.A = orig_A1; c.B = orig_B1; c.C = orig_C1;
        for (int i = 63; i < 255; i++) {
            int v = par32(R255[i] & c.C) ^ (par32(R255[i] & c.A) & par32(R255[i] & c.B));
            if (v) c.surv_bad.push_back(i);
        }
        c.k = (int)c.surv_bad.size();
        pool.push_back(c);
        cout << "  Orig P1 verified k=" << c.k << endl;
    }

    int global_best_k = 61;
    auto t0 = chrono::steady_clock::now();
    #pragma omp parallel
    {
        mt19937_64 rng(77777 + omp_get_thread_num() * 100003);
        vector<P1Cand> loc_best;
        int restarts = 0;
        while (true) {
            auto now = chrono::steady_clock::now();
            if (chrono::duration_cast<chrono::seconds>(now - t0).count() >= 35) break;
            restarts++;
            // Start from random A (or orig_A1 on first restart)
            uint32_t A = (restarts == 1) ? (orig_A1 & ((1u << 30) - 1)) : ((rng() % ((1u << 30) - 1)) + 1);
            int cur_k; uint32_t cur_C, cur_D;
            if (!eval_A_best_P1(A, cur_k, cur_C, cur_D)) continue;
            // Steepest-descent 1-bit flip hill climbing on A!
            bool improved = true;
            while (improved) {
                improved = false;
                uint32_t bestA = A; int bestK = cur_k; uint32_t bestC = cur_C, bestD = cur_D;
                for (int b = 0; b < 30; b++) {
                    uint32_t A2 = A ^ (1u << b);
                    if (A2 == 0) continue;
                    int k2; uint32_t C2, D2;
                    if (eval_A_best_P1(A2, k2, C2, D2) && k2 < bestK) {
                        bestK = k2; bestA = A2; bestC = C2; bestD = D2; improved = true;
                    }
                }
                if (improved) { A = bestA; cur_k = bestK; cur_C = bestC; cur_D = bestD; }
            }
            if (cur_k <= 52) {
                P1Cand c; c.A = A; c.C = cur_C; c.B = cur_C ^ cur_D; c.k = cur_k;
                for (int i = 63; i < 255; i++) {
                    int v = par32(R255[i] & c.C) ^ (par32(R255[i] & c.A) & par32(R255[i] & c.B));
                    if (v) c.surv_bad.push_back(i);
                }
                assert((int)c.surv_bad.size() == cur_k);
                loc_best.push_back(c);
                if (cur_k < global_best_k) {
                    #pragma omp critical
                    {
                        if (cur_k < global_best_k) {
                            global_best_k = cur_k;
                            cout << "  [Phase 1] NEW BEST P1 k = " << cur_k << " / 192 (A=" << A << ")" << endl;
                        }
                    }
                }
            }
        }
        #pragma omp critical
        pool.insert(pool.end(), loc_best.begin(), loc_best.end());
    }

    sort(pool.begin(), pool.end(), [](const P1Cand& a, const P1Cand& b) { return a.k < b.k; });
    // Deduplicate by A
    vector<P1Cand> top;
    set<uint32_t> seenA;
    for (auto &c : pool) {
        if (seenA.insert(c.A).second) {
            top.push_back(c);
            if (top.size() >= 15) break;
        }
    }
    cout << "=== PHASE 1 COMPLETE: Top " << top.size() << " P1s (best k=" << top[0].k << ") ===" << endl;
    for (size_t i = 0; i < min<size_t>(10, top.size()); i++) {
        cout << "  top[" << i << "]: k=" << top[i].k << " A=" << top[i].A << " B=" << top[i].B << " C=" << top[i].C << endl;
    }

    // Phase 2: Solve P2 (rank-1 -> -1.5 T/shot, OR rank-2 -> -0.5 T/shot, 0T b473!) on top P1s!
    cout << "=== PHASE 2: Solving P2 (rank-1 / rank-2, 0-T b473) on top P1s ===" << endl;
    for (size_t i = 0; i < top.size(); i++) {
        if (solve_P2_for_P1(top[i], 12000)) {
            cout << "SUCCESS ON top[" << i << "]!" << endl;
            // Keep searching a few more for even better rank-1 if we only got rank-2? Stop after first win for speed!
            break;
        }
    }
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

    # Extract exact 255 states at pc=9110 (and 10133, 10540 for payload inspection)
    xs = np.arange(1, 257, dtype=np.uint64)
    nw = 4
    xm = xs.reshape(nw, 64)
    sh = np.arange(64, dtype=np.uint64)
    w = np.zeros((36, nw), dtype=np.uint64)
    for bi in range(22):
        w[bi] = np.bitwise_or.reduce(((xm >> np.uint64(bi)) & np.uint64(1)) << sh, axis=1)
    ones = np.full(nw, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    bv = defaultdict(int); cs = []; act = True

    snaps = {}
    for pc in range(10545):
        if pc in (9110, 10117, 10541):
            st255 = []
            for idx in range(255):
                word = idx >> 6; bit = idx & 63
                val = 0
                for q in range(36):
                    if (int(w[q, word]) >> bit) & 1: val |= (1 << q)
                st255.append(val)
            snaps[pc] = st255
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

    st9110 = snaps[9110]
    var_qs = [q for q in range(36) if len({(st >> q) & 1 for st in st9110}) == 2]
    assert len(var_qs) == 30
    rows255 = [(1 << 30) | sum((((st9110[i] >> q) & 1) << j) for j, q in enumerate(var_qs)) for i in range(255)]
    orig_A1 = (1 << 30) | sum(1 << var_qs.index(q) for q in [0, 2, 3, 5, 7, 8, 11, 12, 16, 23, 27, 31, 34, 35])
    orig_B1 = sum(1 << var_qs.index(q) for q in [0, 4, 5, 8, 9, 10, 12, 14, 16, 21, 22, 25, 30, 31])
    orig_C1 = sum(1 << var_qs.index(q) for q in [0, 8, 10, 11, 12, 13, 15, 16, 23, 29, 30, 31, 35])

    Path("/tmp/rows255.txt").write_text("\n".join(str(r) for r in rows255) + f"\n{orig_A1} {orig_B1} {orig_C1}\n")
    Path("/tmp/tail9110_synth.cpp").write_text(CPP_CODE)
    subprocess.run(["g++", "-O3", "-fopenmp", "-march=native", "/tmp/tail9110_synth.cpp", "-o", "/tmp/tail9110_synth"], check=True)
    log("Compiled /tmp/tail9110_synth — launching OpenMP search!")

    proc = subprocess.run(["/tmp/tail9110_synth", "/tmp/rows255.txt"], capture_output=True, text=True)
    print(proc.stdout, flush=True)
    if proc.stderr: print("STDERR:", proc.stderr, flush=True)

    # Bonus: inspect [10117..10541) diffs on x=1..63!
    log("=== Bonus: [10117..10541) net state diff on x=1..20 ===")
    for i in range(20):
        diff = snaps[10117][i] ^ snaps[10541][i]
        qs = [q for q in range(36) if (diff >> q) & 1]
        log(f"  x={i+1:2d}: flipped qs = {qs}")

    Path("/kaggle/working/tail9110_synth_out.json").write_text(json.dumps({
        "var_qs": var_qs,
        "stdout": proc.stdout,
    }, indent=2))
    log("DONE!")


if __name__ == "__main__":
    main()
