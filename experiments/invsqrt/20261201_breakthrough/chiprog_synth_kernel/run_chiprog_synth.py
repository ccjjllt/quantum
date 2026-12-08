"""All-3,133,452-Input Exact Care-Set Extractor + C++ OpenMP Grassmannian / Dickson-Rank
Synthesizer for ALL Small-Support Conditional Phase-Repair Blocks and Single-Bit ChiProgs in c04bf1d0.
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
MAX_X = 3_133_452


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def parse_ops(lines):
    ops = []
    for raw in lines:
        ln = raw.strip()
        if not ln:
            continue
        t = ln.split()
        if t[0] in ("REGISTER", "APPEND_TO_REGISTER"):
            continue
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


def sim_slice_py(ops_slice, all_qs, init_dict, bit_assign):
    st = {q: init_dict.get(q, 0) for q in all_qs}
    bv = dict(bit_assign)
    cstack = []
    act = True
    phase = 0
    for op, a, b, c_, cond in ops_slice:
        if op == 12:
            cstack.append(bool(bv.get(a, 0))); act = all(cstack); continue
        elif op == 13:
            cstack.pop(); act = all(cstack) if cstack else True; continue
        if not act or (cond >= 0 and not bv.get(cond, 0)):
            continue
        if op == 0: st[a] ^= 1
        elif op == 1: st[b] ^= st[a]
        elif op == 2: st[a], st[b] = st[b], st[a]
        elif op == 3: st[c_] ^= (st[a] & st[b])
        elif op == 4:
            if st[a]: st[b], st[c_] = st[c_], st[b]
        elif op == 5:
            phase ^= (st[a] & bv.get(b, 0))
            st[a] = 0
        elif op == 6: phase ^= st[a]
        elif op == 7: phase ^= (st[a] & st[b])
        elif op == 8: phase ^= (st[a] & st[b] & st[c_])
        elif op == 9: phase ^= 1
        elif op == 11: bv[a] = bv.get(a, 0) ^ 1
        else: raise ValueError(f"Unsupported op {op}")
    return st, phase


def find_cond_phase_blocks(ops):
    """Find contiguous conditional phase-repair sub-blocks with >= 2 cond Toffolis
    at PUSH depth 0 (or depth 0 around a single cond bit b_m) where the block is
    strictly value-invariant when b_m=1 vs b_m=0 and touches <= 12 active wires!
    """
    n = len(ops)
    # Track cond stack depth at each op
    depth = [0] * n
    cstack = []
    cond_toffs_by_bit = defaultdict(list)
    for i, (op, a, b, c_, cond) in enumerate(ops):
        depth[i] = len(cstack)
        if op == 12:
            cstack.append(a)
        elif op == 13:
            cstack.pop()
        if op in (3, 4, 8):
            eff_c = cond if cond >= 0 else (cstack[-1] if cstack else -1)
            if eff_c >= 0:
                cond_toffs_by_bit[eff_c].append(i)

    # For each bit with >= 2 cond Toffolis, split into clusters separated by > 250 ops
    # (so reused bits like b1408 or b537 split into distinct immediate blocks!)
    blocks = []
    for bm, idxs in sorted(cond_toffs_by_bit.items()):
        if len(idxs) < 2:
            continue
        clusters = [[idxs[0]]]
        for idx in idxs[1:]:
            if idx - clusters[-1][-1] <= 250:
                clusters[-1].append(idx)
            else:
                clusters.append([idx])
        for ci, cl in enumerate(clusters):
            if len(cl) < 2:
                continue
            # Expand backward & forward to include CX/X/Z/CZ/PUSH/POP/HMR belonging to this immediate repair
            s = cl[0]
            e = cl[-1] + 1
            # Walk back over pure unconditional X/CX/SWAP wrappers directly before first cond op
            while s > 0 and depth[s - 1] == depth[cl[0]]:
                op, a, b, c_, cond = ops[s - 1]
                if op in (0, 1, 2) and cond == -1:
                    s -= 1
                elif cond == bm:
                    s -= 1
                else:
                    break
            # Walk forward over ops conditioned on bm, or PUSH if bm ... POP, plus trailing unwrapping X/CX/SWAP
            # Stop if we hit a DIFFERENT HMR at outer depth, or an unconditional CCX/CSWAP, or BIT_INVERT
            while e < n:
                op, a, b, c_, cond = ops[e]
                # If inside PUSH if bm, keep going until matching POP
                if op == 12 and a == bm:
                    d0 = depth[e]
                    e += 1
                    while e < n and not (ops[e][0] == 13 and depth[e] == d0 + 1):
                        e += 1
                    if e < n:
                        e += 1
                    continue
                if cond == bm:
                    e += 1
                    continue
                # Look ahead within 15 ops for another op using bm (without hitting uncond CCX/HMR/BIT_INVERT)
                found_more = False
                for k in range(e, min(n, e + 15)):
                    op2, a2, _, _, c2 = ops[k]
                    if op2 in (3, 4, 5, 10, 11) and c2 == -1 and depth[k] == depth[cl[0]]:
                        break
                    if c2 == bm or (op2 == 12 and a2 == bm):
                        found_more = True
                        break
                if found_more and op in (0, 1, 2) and cond == -1:
                    e += 1
                    continue
                break
            # Include symmetric trailing unwrapping CX/X right after last bm op!
            # We check exact value-invariance (st(bm=1) == st(bm=0) AND st(bm=0) == init_st? Wait: CX wrappers can cancel!)
            # Actually extend e by up to 12 trailing X/CX ops as long as they only touch qubits already in block
            # Wait: safer to stop right after the unwrapping CXs that match the entry CXs!
            # Let's include trailing X/CX (up to 15) and trim any non-canceling tail by testing on random states!
            touched_core = set()
            for i in range(s, e):
                op, a, b, c_, cond = ops[i]
                if op in (0, 5, 6): touched_core.add(a)
                elif op in (1, 2, 7): touched_core.add(a); touched_core.add(b)
                elif op in (3, 4, 8): touched_core.add(a); touched_core.add(b); touched_core.add(c_)

            # Check if s is at depth 0 (skip deeply nested conditional subblocks unless outer cond is handled)
            if depth[s] != 0:
                continue
            # Also check no external cond bits other than bm + internal HMRs created inside [s..e)
            # Extend e over trailing X/CX on touched_core to catch unwrapping CXs after final POP_CONDITION!
            e_cand = e
            best_e = e
            # Check exact invariance on 8 random inputs (where ancillas that are clean stay clean)
            # First find which qubits are clean at s later during the full 3.13M pass,
            # so here just extend over trailing X/CX on touched_core up to 10 ops while no other op intervenes
            for step in range(12):
                if e_cand >= n:
                    break
                op, a, b, c_, cond = ops[e_cand]
                if cond == -1 and op in (0, 1) and a in touched_core and (op == 0 or b in touched_core):
                    e_cand += 1
                    # Check if ops[s:e_cand] has net identity on quantum values when bm=0 (ignoring phase)
                    # Wait: some blocks may legitimately apply CX before/after! That's fine as long as
                    # st(bm=1) == st(bm=0) at e_cand AND no other bit is used!
                else:
                    break
            # Find smallest e2 in [e..e_cand] where every qubit touched has identical output for bm=0 vs bm=1
            # AND check if there is an e2 where st(bm=0) == init_st (pure phase block!)
            # Actually for emit_phase_cond, trailing CXs unwrap the LAST PUSH_CONDITION's form() calls,
            # so the exact block ends where ops[s:e2] restores all wires (st(bm=0) == init_st)!
            all_qs_cand = sorted(touched_core)
            if len(all_qs_cand) > 15:
                continue
            # Ensure no unsupported ops or external cond bits (except internal HMRs)
            hmrs_in = {ops[i][2] for i in range(s, e_cand) if ops[i][0] == 5}
            ext_bits = set()
            ok_ops = True
            for i in range(s, e_cand):
                op, a, b, c_, cond = ops[i]
                if op in (10, 11):
                    ok_ops = False; break
                if cond >= 0 and cond != bm and cond not in hmrs_in:
                    ext_bits.add(cond)
                if op == 12 and a != bm and a not in hmrs_in:
                    ext_bits.add(a)
            if not ok_ops or ext_bits:
                continue
            # Trim s backward too: if ops[s:e2] is identity for bm=0 at some (s2, e2), pick minimal pure-identity span!
            chosen_s, chosen_e = s, e
            rng = np.random.default_rng(1234)
            test_inits = [{q: int(rng.integers(0, 2)) for q in all_qs_cand} for _ in range(12)]
            found_id = False
            for s2 in range(cl[0], s - 1, -1):
                for e2 in range(e, e_cand + 1):
                    # test bm=0 identity
                    id_ok = True
                    for init in test_inits:
                        st0, _ = sim_slice_py(ops[s2:e2], all_qs_cand, init, {bm: 0})
                        if st0 != init:
                            id_ok = False; break
                    if id_ok:
                        chosen_s, chosen_e = s2, e2
                        found_id = True
                        break
                if found_id:
                    break
            if not found_id:
                continue
            # Recount touched qubits in [chosen_s..chosen_e)
            tq = set()
            ctoff = 0
            for i in range(chosen_s, chosen_e):
                op, a, b, c_, cond = ops[i]
                if op in (0, 5, 6): tq.add(a)
                elif op in (1, 2, 7): tq.add(a); tq.add(b)
                elif op in (3, 4, 8):
                    tq.add(a); tq.add(b); tq.add(c_)
                    ctoff += 1
            blocks.append({
                "name": f"b{bm}_c{ci}_{chosen_s}_{chosen_e}",
                "cond_bit": bm,
                "s": chosen_s,
                "e": chosen_e,
                "ctoff": ctoff,
                "touched_qs": sorted(tq),
            })
    return blocks


CPP_SOLVER = r'''
#include <bits/stdc++.h>
#include <omp.h>
using namespace std;

// Fixed-width bitset up to 512 bits (8 x uint64_t) for ultra-fast SIMD-friendly GF(2) algebra!
struct BV {
    uint64_t w[8];
    BV() { memset(w, 0, sizeof(w)); }
    inline void set(int i) { w[i >> 6] |= (1ULL << (i & 63)); }
    inline int get(int i) const { return (w[i >> 6] >> (i & 63)) & 1; }
    inline bool zero(int nw) const {
        uint64_t r = 0;
        for (int i = 0; i < nw; i++) r |= w[i];
        return r == 0;
    }
    inline int lsb(int nw) const {
        for (int i = 0; i < nw; i++) if (w[i]) return (i << 6) + __builtin_ctzll(w[i]);
        return -1;
    }
    inline int popcnt(int nw) const {
        int s = 0;
        for (int i = 0; i < nw; i++) s += __builtin_popcountll(w[i]);
        return s;
    }
    inline void xor_with(const BV& o, int nw) {
        for (int i = 0; i < nw; i++) w[i] ^= o.w[i];
    }
    inline void and_with(const BV& o, int nw) {
        for (int i = 0; i < nw; i++) w[i] &= o.w[i];
    }
    inline bool eq(const BV& o, int nw) const {
        for (int i = 0; i < nw; i++) if (w[i] != o.w[i]) return false;
        return true;
    }
};

struct Basis {
    int nw;
    vector<int> piv;
    vector<BV> vec;
    Basis(int nw_ = 8) : nw(nw_) {}
    bool add(BV v) {
        for (size_t i = 0; i < piv.size(); i++) {
            if (v.get(piv[i])) v.xor_with(vec[i], nw);
        }
        int p = v.lsb(nw);
        if (p < 0) return false;
        piv.push_back(p);
        vec.push_back(v);
        return true;
    }
    BV reduce(BV v) const {
        for (size_t i = 0; i < piv.size(); i++) {
            if (v.get(piv[i])) v.xor_with(vec[i], nw);
        }
        return v;
    }
    bool contains(BV v) const {
        return reduce(v).zero(nw);
    }
};

// Track coefficients during elimination (up to 128 basis vectors)
struct CoeffBasis {
    int nw;
    vector<int> piv;
    vector<BV> vec;
    vector<__uint128_t> mask;
    CoeffBasis(int nw_ = 8) : nw(nw_) {}
    bool add(BV v, int id, __uint128_t &null_mask) {
        __uint128_t m = ((__uint128_t)1 << id);
        for (size_t i = 0; i < piv.size(); i++) {
            if (v.get(piv[i])) {
                v.xor_with(vec[i], nw);
                m ^= mask[i];
            }
        }
        int p = v.lsb(nw);
        if (p < 0) {
            null_mask = m;
            return false;
        }
        piv.push_back(p);
        vec.push_back(v);
        mask.push_back(m);
        return true;
    }
    bool solve(BV v, __uint128_t &sol) const {
        sol = 0;
        for (size_t i = 0; i < piv.size(); i++) {
            if (v.get(piv[i])) {
                v.xor_with(vec[i], nw);
                sol ^= mask[i];
            }
        }
        return v.zero(nw);
    }
};

// Rank of m x m alternating matrix over GF(2) (m <= 16), bitmask rows!
static inline int gf2_rank(uint16_t mat[16], int m) {
    uint16_t a[16];
    for (int i = 0; i < m; i++) a[i] = mat[i];
    int r = 0;
    for (int col = 0; col < m; col++) {
        int piv = -1;
        for (int i = r; i < m; i++) if ((a[i] >> col) & 1) { piv = i; break; }
        if (piv < 0) continue;
        swap(a[r], a[piv]);
        for (int i = r + 1; i < m; i++) if ((a[i] >> col) & 1) a[i] ^= a[r];
        r++;
    }
    return r;
}

// Compute minimum Dickson rank (rank/2) of F in Q(y_0..y_{m-1}) over affine space of alternating matrices!
// Returns min_rank/2 (and fills best_sol_mask), or 99 if not in Q(y).
int min_dickson_rank(int m, int nw, const vector<BV>& Y, const BV& all1, const BV& F, __uint128_t &best_sol, int trials = 4000) {
    // Basis items: 0: const 1, 1..m: Y[i], m+1 .. m + m*(m-1)/2: Y[i]&Y[j]
    vector<pair<int,int>> pairs;
    CoeffBasis cb(nw);
    vector<__uint128_t> null_vecs;
    __uint128_t nm;
    cb.add(all1, 0, nm); // const
    for (int i = 0; i < m; i++) {
        if (!cb.add(Y[i], 1 + i, nm)) null_vecs.push_back(nm);
    }
    int q_off = 1 + m;
    for (int i = 0; i < m; i++) {
        for (int j = i + 1; j < m; j++) {
            BV p = Y[i]; p.and_with(Y[j], nw);
            int id = q_off + (int)pairs.size();
            pairs.push_back({i, j});
            if (!cb.add(p, id, nm)) null_vecs.push_back(nm);
        }
    }
    __uint128_t sol0 = 0;
    if (!cb.solve(F, sol0)) return 99;

    // Extract alternating matrix from solution mask (only bits >= q_off matter for rank!)
    auto to_mat = [&](__uint128_t mask, uint16_t mat[16]) {
        memset(mat, 0, sizeof(uint16_t) * 16);
        for (size_t k = 0; k < pairs.size(); k++) {
            if ((mask >> (q_off + k)) & 1) {
                int i = pairs[k].first, j = pairs[k].second;
                mat[i] |= (1u << j);
                mat[j] |= (1u << i);
            }
        }
    };
    // Filter null_vecs to those with nonzero quadratic part
    vector<__uint128_t> qnull;
    __uint128_t qmask = ~(((__uint128_t)1 << q_off) - 1);
    // Reduce qnull to independent quadratic-part basis
    vector<__uint128_t> qbasis_piv, qbasis_full;
    for (auto v : null_vecs) {
        __uint128_t qv = v & qmask;
        __uint128_t fv = v;
        for (size_t i = 0; i < qbasis_piv.size(); i++) {
            // compare MSB or LSB
            uint64_t lo = (uint64_t)qbasis_piv[i], hi = (uint64_t)(qbasis_piv[i] >> 64);
            int bit = lo ? __builtin_ctzll(lo) : (64 + __builtin_ctzll(hi));
            if ((qv >> bit) & 1) {
                qv ^= qbasis_piv[i];
                fv ^= qbasis_full[i];
            }
        }
        if (qv != 0) {
            qbasis_piv.push_back(qv);
            qbasis_full.push_back(fv);
        }
    }

    uint16_t mat0[16];
    to_mat(sol0, mat0);
    int best_r = gf2_rank(mat0, m);
    best_sol = sol0;
    int K = (int)qbasis_full.size();
    if (K == 0 || best_r <= 4) return best_r / 2;

    // Precompute alternating matrices for qbasis
    vector<array<uint16_t, 16>> nmat(K);
    for (int k = 0; k < K; k++) to_mat(qbasis_full[k], nmat[k].data());

    // Hill-climbing + random restarts on alternating matrix rank!
    mt19937_64 rng(42 + m * 1337);
    // Also check exact if K <= 12
    if (K <= 12) {
        for (int mask = 1; mask < (1 << K); mask++) {
            uint16_t cur[16];
            memcpy(cur, mat0, sizeof(cur));
            __uint128_t s = sol0;
            for (int k = 0; k < K; k++) if ((mask >> k) & 1) {
                for (int i = 0; i < m; i++) cur[i] ^= nmat[k][i];
                s ^= qbasis_full[k];
            }
            int r = gf2_rank(cur, m);
            if (r < best_r) { best_r = r; best_sol = s; if (best_r <= 4) break; }
        }
        return best_r / 2;
    }

    // Randomized coordinate descent + zero-row targeting!
    // Insight: an alternating matrix of rank <= 2d has a kernel of dim >= m - 2d!
    // Picking a random vector v in GF(2)^m and enforcing (M0 + sum c_k N_k) v = 0 is a LINEAR system in c_k!
    // For rank <= 4 on m=9, kernel dim >= 5!! So pick random 3..5-dim subspace U in GF(2)^9, solve M*u = 0 for all u in U!
    // Even 1 random vector v removes 8 equations from K (~20..40) unknowns and drops rank by >= 2!
    for (int target_kdim = min(m - 2, 5); target_kdim >= 1; target_kdim--) {
        int n_samp = (target_kdim >= 3) ? trials : trials / 2;
        for (int it = 0; it < n_samp; it++) {
            // Pick target_kdim linearly independent random vectors in GF(2)^m
            uint16_t U[6];
            int got = 0;
            while (got < target_kdim) {
                uint16_t v = (rng() % ((1u << m) - 1)) + 1;
                bool dup = false;
                for (int j = 0; j < got; j++) if (U[j] == v) dup = true;
                if (!dup) U[got++] = v;
            }
            // Linear system over GF(2): for each u in U, each row i in 0..m-1:
            //   sum_k c_k * parity(nmat[k][i] & u) = parity(mat0[i] & u)
            // Solve via tiny GF(2) Gaussian elimination (K <= 64 unknowns!)
            if (K <= 63) {
                uint64_t piv_row[64];
                int piv_col[64];
                int n_piv = 0;
                bool ok = true;
                for (int uj = 0; uj < target_kdim && ok; uj++) {
                    uint16_t u = U[uj];
                    for (int i = 0; i < m; i++) {
                        uint64_t row = 0;
                        for (int k = 0; k < K; k++) {
                            if (__builtin_parity(nmat[k][i] & u)) row |= (1ULL << k);
                        }
                        if (__builtin_parity(mat0[i] & u)) row |= (1ULL << K);
                        for (int p = 0; p < n_piv; p++) {
                            if ((row >> piv_col[p]) & 1) row ^= piv_row[p];
                        }
                        uint64_t lhs = row & ((1ULL << K) - 1);
                        if (lhs == 0) {
                            if ((row >> K) & 1) { ok = false; break; }
                        } else {
                            int pc = __builtin_ctzll(lhs);
                            piv_col[n_piv] = pc;
                            piv_row[n_piv] = row;
                            n_piv++;
                        }
                    }
                }
                if (!ok) continue;
                // Back-substitute with random free vars
                uint64_t c = rng() & ((1ULL << K) - 1);
                // Clear pivot bits first then set in reverse order
                for (int p = 0; p < n_piv; p++) c &= ~(1ULL << piv_col[p]);
                for (int p = n_piv - 1; p >= 0; p--) {
                    uint64_t rhs = (piv_row[p] >> K) & 1;
                    uint64_t lhs = piv_row[p] & ((1ULL << K) - 1) & ~(1ULL << piv_col[p]);
                    uint64_t val = rhs ^ (__builtin_parityll(lhs & c));
                    if (val) c |= (1ULL << piv_col[p]);
                }
                uint16_t cur[16];
                memcpy(cur, mat0, sizeof(cur));
                __uint128_t s = sol0;
                for (int k = 0; k < K; k++) if ((c >> k) & 1) {
                    for (int i = 0; i < m; i++) cur[i] ^= nmat[k][i];
                    s ^= qbasis_full[k];
                }
                int r = gf2_rank(cur, m);
                if (r < best_r) {
                    best_r = r; best_sol = s;
                    if (best_r <= 4) return best_r / 2;
                }
            }
        }
    }
    return best_r / 2;
}

int main(int argc, char** argv) {
    // Input file format:
    // mode ("phase" or "val"), name, n_vars, n_pats, cur_cost, target_max_r
    // followed by n_pats lines: pat_int target_bit
    if (argc < 2) return 1;
    ifstream in(argv[1]);
    string mode, name;
    int n, M, cur_cost, max_r;
    in >> mode >> name >> n >> M >> cur_cost >> max_r;
    int nw = (M + 63) / 64;
    vector<BV> X(n);
    BV all1, F;
    for (int i = 0; i < M; i++) {
        int pat, bit;
        in >> pat >> bit;
        all1.set(i);
        if (bit) F.set(i);
        for (int j = 0; j < n; j++) if ((pat >> j) & 1) X[j].set(i);
    }
    // Precompute all linear combinations lin[mask] for mask in 0..(1<<n)-1 (for n <= 12)
    int Nlin = 1 << n;
    vector<BV> lin(Nlin);
    for (int mask = 1; mask < Nlin; mask++) {
        int lsb = __builtin_ctz(mask);
        lin[mask] = lin[mask ^ (1 << lsb)];
        lin[mask].xor_with(X[lsb], nw);
    }

    // Build Q(X) basis
    Basis BQ(nw);
    BQ.add(all1);
    for (int i = 0; i < n; i++) BQ.add(X[i]);
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            BV p = X[i]; p.and_with(X[j], nw);
            BQ.add(p);
        }
    }
    // Build W3 = Q(X) + cubics
    Basis BW3 = BQ;
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++)
            for (int k = j + 1; k < n; k++) {
                BV p = X[i]; p.and_with(X[j], nw); p.and_with(X[k], nw);
                BW3.add(p);
            }

    bool in_Q = BQ.contains(F);
    bool in_W3 = BW3.contains(F);
    BV F_mod_W3 = BW3.reduce(F);
    cout << "TARGET " << mode << " " << name << " n=" << n << " M=" << M
         << " cur=" << cur_cost << " dimQ=" << BQ.piv.size() << " dimW3=" << BW3.piv.size()
         << " inQ=" << in_Q << " inW3=" << in_W3 << endl;

    if (mode == "phase" && in_Q) {
        cout << "WIN_R0 " << name << " cost=0 (saved " << cur_cost << " condToff!)" << endl;
        return 0;
    }

    // Helper: test F in Q(X, t1)
    auto test_r1 = [&](const BV& t1) -> bool {
        Basis B = BQ;
        B.add(t1);
        for (int i = 0; i < n; i++) {
            BV p = t1; p.and_with(X[i], nw);
            B.add(p);
        }
        return B.contains(F);
    };
    // Helper: test F in Q(X, t1, t2)
    auto test_r2 = [&](const BV& t1, const BV& t2) -> bool {
        Basis B = BQ;
        B.add(t1); B.add(t2);
        BV p12 = t1; p12.and_with(t2, nw); B.add(p12);
        for (int i = 0; i < n; i++) {
            BV p = t1; p.and_with(X[i], nw); B.add(p);
            BV q = t2; q.and_with(X[i], nw); B.add(q);
        }
        return B.contains(F);
    };

    // === r = 1 EXHAUSTIVE (for n <= 10) ===
    if (n <= 10 && max_r >= 1) {
        vector<pair<int,int>> planes2;
        for (int u = 1; u < Nlin; u++) {
            for (int v = u + 1; v < Nlin; v++) {
                int w = u ^ v;
                if (w > v) planes2.push_back({u, v});
            }
        }
        int found_u = -1, found_v = -1;
        #pragma omp parallel for schedule(dynamic, 64)
        for (size_t idx = 0; idx < planes2.size(); idx++) {
            if (found_u >= 0) continue;
            int u = planes2[idx].first, v = planes2[idx].second;
            BV t1 = lin[u]; t1.and_with(lin[v], nw);
            if (test_r1(t1)) {
                #pragma omp critical
                { if (found_u < 0) { found_u = u; found_v = v; } }
            }
        }
        if (found_u >= 0) {
            if (mode == "phase") {
                cout << "WIN_R1 " << name << " u1=" << found_u << " v1=" << found_v
                     << " cost=1 (saved " << (cur_cost - 1) << " condToff!)" << endl;
                return 0;
            } else {
                cout << "INFO_VAL_R1 " << name << " u1=" << found_u << " v1=" << found_v << endl;
            }
        }
    }

    // === r = 2 EXHAUSTIVE GRASSMANNIAN (for n <= 8) ===
    if (n <= 8 && max_r >= 2 && !in_W3) {
        // 2A: Chained t1 = u & v, t2 = (t1 ^ A) & B -> P3 = span(u, v, B)
        // Enumerate all canonical 3-planes (u < v < w, min basis)
        vector<array<int, 3>> planes3;
        for (int u = 1; u < Nlin; u++) {
            for (int v = u + 1; v < Nlin; v++) {
                if ((u ^ v) < v) continue; // canonical 2-plane (u, v)
                // min element of 3-plane must be u, second must be v!
                // So w must be > v, and all of w, w^u, w^v, w^u^v must be > v and w is min of those 4!
                for (int w = v + 1; w < Nlin; w++) {
                    int a1 = w ^ u, a2 = w ^ v, a3 = w ^ u ^ v;
                    if (w < a1 && w < a2 && w < a3 && w > (u ^ v)) {
                        // Wait: check if (u^v) < w is NOT required if w < u^v!
                        // Canonical check: w is min of {w, w^u, w^v, w^u^v}, AND v is min of non-{0,u} in span(u,v,w)!
                        // Since w > v and w is min of the coset, every coset elem > v!
                        // Just remove `w > (u ^ v)` so we don't miss planes where v < w < u^v!
                    }
                }
            }
        }
        // Clean exact canonical 3-plane enumeration:
        // A 3-plane has a unique RREF basis (b0, b1, b2) where MSB(b0) < MSB(b1) < MSB(b2)
        // and b1 has bit MSB(b0) = 0, b2 has bits MSB(b0), MSB(b1) = 0!
        planes3.clear();
        for (int p0 = 0; p0 < n; p0++)
        for (int p1 = p0 + 1; p1 < n; p1++)
        for (int p2 = p1 + 1; p2 < n; p2++) {
            int free0 = ((1 << p0) - 1);
            int free1 = ((1 << p1) - 1) & ~(1 << p0);
            int free2 = ((1 << p2) - 1) & ~(1 << p0) & ~(1 << p1);
            // Actually iterating submasks of free0, free1, free2 generates EVERY 3-plane EXACTLY ONCE!
            for (int m0 = free0; ; m0 = (m0 - 1) & free0) {
                int b0 = (1 << p0) | m0;
                for (int m1 = free1; ; m1 = (m1 - 1) & free1) {
                    int b1 = (1 << p1) | m1;
                    for (int m2 = free2; ; m2 = (m2 - 1) & free2) {
                        int b2 = (1 << p2) | m2;
                        planes3.push_back({b0, b1, b2});
                        if (m2 == 0) break;
                    }
                    if (m1 == 0) break;
                }
                if (m0 == 0) break;
            }
        }
        cout << "  Enumerated " << planes3.size() << " canonical 3-planes (exact!)" << endl;

        vector<array<int, 3>> hit_p3;
        #pragma omp parallel
        {
            vector<array<int, 3>> loc;
            #pragma omp for schedule(dynamic, 128)
            for (size_t idx = 0; idx < planes3.size(); idx++) {
                auto pl = planes3[idx];
                BV p3 = lin[pl[0]]; p3.and_with(lin[pl[1]], nw); p3.and_with(lin[pl[2]], nw);
                Basis B(nw);
                for (int i = 0; i < n; i++) {
                    BV v = p3; v.and_with(X[i], nw);
                    BV r = BW3.reduce(v);
                    if (!r.zero(nw)) B.add(r);
                }
                if (B.contains(F_mod_W3)) loc.push_back(pl);
            }
            #pragma omp critical
            hit_p3.insert(hit_p3.end(), loc.begin(), loc.end());
        }
        cout << "  Mod-W3 chained filter: " << hit_p3.size() << " / " << planes3.size() << " 3-planes survive!" << endl;

        // Test ALL (t1, B, A) for every surviving 3-plane!
        bool phase_won = false;
        int best_val_ccx = cur_cost;
        string best_val_desc;
        int total_r2_hits = 0;

        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t hi = 0; hi < hit_p3.size(); hi++) {
            if (mode == "phase" && phase_won) continue;
            auto pl = hit_p3[hi];
            int els[7] = {
                pl[0], pl[1], pl[2],
                pl[0]^pl[1], pl[0]^pl[2], pl[1]^pl[2],
                pl[0]^pl[1]^pl[2]
            };
            // Enumerate all 7 2-subspaces of P3
            vector<pair<int,int>> sub2;
            for (int a = 0; a < 7; a++)
                for (int b = a + 1; b < 7; b++) {
                    int c = els[a] ^ els[b];
                    int ci = -1;
                    for (int k = 0; k < 7; k++) if (els[k] == c) ci = k;
                    if (ci > b) sub2.push_back({els[a], els[b]});
                }
            for (auto [u1, v1] : sub2) {
                if (mode == "phase" && phase_won) break;
                BV t1 = lin[u1]; t1.and_with(lin[v1], nw);
                // All 4 complementary B in P3 \ span(u1, v1)
                int w1 = u1 ^ v1;
                vector<int> Bs;
                for (int k = 0; k < 7; k++) {
                    int e = els[k];
                    if (e != u1 && e != v1 && e != w1) Bs.push_back(e);
                }
                for (int Bmask : Bs) {
                    if (mode == "phase" && phase_won) break;
                    int bpiv = __builtin_ctz(Bmask);
                    // Enumerate all A with bit bpiv == 0 (2^(n-1) values!)
                    for (int Amask = 0; Amask < Nlin; Amask++) {
                        if ((Amask >> bpiv) & 1) continue;
                        BV t2 = t1; t2.xor_with(lin[Amask], nw);
                        t2.and_with(lin[Bmask], nw);
                        if (test_r2(t1, t2)) {
                            #pragma omp atomic
                            total_r2_hits++;
                            if (mode == "phase") {
                                #pragma omp critical
                                {
                                    if (!phase_won) {
                                        phase_won = true;
                                        cout << "WIN_R2_CHAINED " << name
                                             << " u1=" << u1 << " v1=" << v1
                                             << " A=" << Amask << " B=" << Bmask
                                             << " cost=2 (saved " << (cur_cost - 2) << " condToff!)" << endl;
                                    }
                                }
                                break;
                            } else {
                                // Value mode: compute minimum Dickson rank over Y = (X_0..X_{n-1}, t1, t2)!
                                vector<BV> Y = X;
                                Y.push_back(t1);
                                Y.push_back(t2);
                                __uint128_t sol = 0;
                                int dr = min_dickson_rank(n + 2, nw, Y, all1, F, sol, 3000);
                                int tot_ccx = 2 + dr;
                                #pragma omp critical
                                {
                                    if (tot_ccx < best_val_ccx) {
                                        best_val_ccx = tot_ccx;
                                        ostringstream os;
                                        os << "WIN_VAL_CHAINED " << name << " tot_ccx=" << tot_ccx
                                           << " (saved " << (cur_cost - tot_ccx) << " CCX!)"
                                           << " u1=" << u1 << " v1=" << v1 << " A=" << Amask << " B=" << Bmask
                                           << " sol_lo=" << (uint64_t)sol << " sol_hi=" << (uint64_t)(sol >> 64);
                                        best_val_desc = os.str();
                                        cout << best_val_desc << endl;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        cout << "  Chained r=2 exact hits in Q(X,t1,t2): " << total_r2_hits << endl;
        if (mode == "phase" && phase_won) return 0;

        // 2B: Independent t1 = u1 & v1, t2 = u2 & v2 -> P4 = span(u1, v1, u2, v2)
        // Enumerate all canonical 4-planes via RREF!
        vector<array<int, 4>> planes4;
        for (int p0 = 0; p0 < n; p0++)
        for (int p1 = p0 + 1; p1 < n; p1++)
        for (int p2 = p1 + 1; p2 < n; p2++)
        for (int p3 = p2 + 1; p3 < n; p3++) {
            int f0 = ((1 << p0) - 1);
            int f1 = ((1 << p1) - 1) & ~(1 << p0);
            int f2 = ((1 << p2) - 1) & ~(1 << p0) & ~(1 << p1);
            int f3 = ((1 << p3) - 1) & ~(1 << p0) & ~(1 << p1) & ~(1 << p2);
            for (int m0 = f0; ; m0 = (m0 - 1) & f0) {
                int b0 = (1 << p0) | m0;
                for (int m1 = f1; ; m1 = (m1 - 1) & f1) {
                    int b1 = (1 << p1) | m1;
                    for (int m2 = f2; ; m2 = (m2 - 1) & f2) {
                        int b2 = (1 << p2) | m2;
                        for (int m3 = f3; ; m3 = (m3 - 1) & f3) {
                            int b3 = (1 << p3) | m3;
                            planes4.push_back({b0, b1, b2, b3});
                            if (m3 == 0) break;
                        }
                        if (m2 == 0) break;
                    }
                    if (m1 == 0) break;
                }
                if (m0 == 0) break;
            }
        }
        cout << "  Enumerated " << planes4.size() << " canonical 4-planes (exact!)" << endl;
        vector<array<int, 4>> hit_p4;
        #pragma omp parallel
        {
            vector<array<int, 4>> loc;
            #pragma omp for schedule(dynamic, 256)
            for (size_t idx = 0; idx < planes4.size(); idx++) {
                auto pl = planes4[idx];
                BV p4 = lin[pl[0]]; p4.and_with(lin[pl[1]], nw);
                p4.and_with(lin[pl[2]], nw); p4.and_with(lin[pl[3]], nw);
                if (BW3.reduce(p4).eq(F_mod_W3, nw)) loc.push_back(pl);
            }
            #pragma omp critical
            hit_p4.insert(hit_p4.end(), loc.begin(), loc.end());
        }
        cout << "  Mod-W3 indep filter: " << hit_p4.size() << " / " << planes4.size() << " 4-planes survive!" << endl;

        int indep_hits = 0;
        for (auto pl : hit_p4) {
            if (mode == "phase" && phase_won) break;
            int els[15];
            for (int mask = 1; mask < 16; mask++) {
                int v = 0;
                for (int b = 0; b < 4; b++) if ((mask >> b) & 1) v ^= pl[b];
                els[mask - 1] = v;
            }
            // Enumerate all 35 2-planes in P4
            vector<array<int, 3>> sub2;
            for (int a = 0; a < 15; a++)
                for (int b = a + 1; b < 15; b++) {
                    int c = els[a] ^ els[b];
                    int ci = -1;
                    for (int k = 0; k < 15; k++) if (els[k] == c) ci = k;
                    if (ci > b) sub2.push_back({els[a], els[b], c});
                }
            for (size_t i = 0; i < sub2.size(); i++) {
                for (size_t j = i + 1; j < sub2.size(); j++) {
                    // Check disjoint
                    bool disj = true;
                    for (int x = 0; x < 3; x++)
                        for (int y = 0; y < 3; y++)
                            if (sub2[i][x] == sub2[j][y]) disj = false;
                    if (!disj) continue;
                    BV t1 = lin[sub2[i][0]]; t1.and_with(lin[sub2[i][1]], nw);
                    BV t2 = lin[sub2[j][0]]; t2.and_with(lin[sub2[j][1]], nw);
                    if (test_r2(t1, t2)) {
                        indep_hits++;
                        if (mode == "phase") {
                            phase_won = true;
                            cout << "WIN_R2_INDEP " << name
                                 << " u1=" << sub2[i][0] << " v1=" << sub2[i][1]
                                 << " u2=" << sub2[j][0] << " v2=" << sub2[j][1]
                                 << " cost=2 (saved " << (cur_cost - 2) << " condToff!)" << endl;
                            return 0;
                        } else {
                            vector<BV> Y = X;
                            Y.push_back(t1); Y.push_back(t2);
                            __uint128_t sol = 0;
                            int dr = min_dickson_rank(n + 2, nw, Y, all1, F, sol, 3000);
                            int tot_ccx = 2 + dr;
                            if (tot_ccx < best_val_ccx) {
                                best_val_ccx = tot_ccx;
                                cout << "WIN_VAL_INDEP " << name << " tot_ccx=" << tot_ccx
                                     << " (saved " << (cur_cost - tot_ccx) << " CCX!)"
                                     << " u1=" << sub2[i][0] << " v1=" << sub2[i][1]
                                     << " u2=" << sub2[j][0] << " v2=" << sub2[j][1]
                                     << " sol_lo=" << (uint64_t)sol << " sol_hi=" << (uint64_t)(sol >> 64) << endl;
                            }
                        }
                    }
                }
            }
        }
        cout << "  Indep r=2 exact hits in Q(X,t1,t2): " << indep_hits << endl;
    }

    // === r = 2 / r = 3 RANDOMIZED + GUIDED SEARCH for n >= 9, deg <= 3, or max_r >= 3 ===
    if (mode == "phase" && max_r >= 2 && (n >= 9 || in_W3 || max_r >= 3)) {
        int r_try = min(max_r, 3);
        int n_trials = (r_try == 2) ? 200000 : 120000;
        bool won = false;
        #pragma omp parallel
        {
            mt19937_64 rng(20261201 + omp_get_thread_num() * 99991 + M);
            #pragma omp for schedule(static)
            for (int it = 0; it < n_trials; it++) {
                if (won) continue;
                int u1 = (rng() % (Nlin - 1)) + 1;
                int v1 = (rng() % (Nlin - 1)) + 1;
                if (u1 == v1) continue;
                BV t1 = lin[u1]; t1.and_with(lin[v1], nw);
                // t2 from (X, t1)
                int c2a = rng() & 1, c2b = (c2a ? 0 : (rng() & 1));
                int u2 = rng() % Nlin, v2 = rng() % Nlin;
                if ((u2 == 0 && !c2a) || (v2 == 0 && !c2b)) continue;
                BV L2 = lin[u2]; if (c2a) L2.xor_with(t1, nw);
                BV R2 = lin[v2]; if (c2b) R2.xor_with(t1, nw);
                BV t2 = L2; t2.and_with(R2, nw);
                if (r_try == 2) {
                    if (test_r2(t1, t2)) {
                        #pragma omp critical
                        {
                            if (!won) {
                                won = true;
                                cout << "WIN_R2_RAND " << name << " u1=" << u1 << " v1=" << v1
                                     << " u2=" << u2 << " c2a=" << c2a << " v2=" << v2 << " c2b=" << c2b
                                     << " cost=2 (saved " << (cur_cost - 2) << " condToff!)" << endl;
                            }
                        }
                    }
                } else {
                    int m3a = rng() & 3, m3b = rng() & 3;
                    int u3 = rng() % Nlin, v3 = rng() % Nlin;
                    BV L3 = lin[u3]; if (m3a & 1) L3.xor_with(t1, nw); if (m3a & 2) L3.xor_with(t2, nw);
                    BV R3 = lin[v3]; if (m3b & 1) R3.xor_with(t1, nw); if (m3b & 2) R3.xor_with(t2, nw);
                    BV t3 = L3; t3.and_with(R3, nw);
                    Basis B = BQ;
                    B.add(t1); B.add(t2); B.add(t3);
                    BV p12 = t1; p12.and_with(t2, nw); B.add(p12);
                    BV p13 = t1; p13.and_with(t3, nw); B.add(p13);
                    BV p23 = t2; p23.and_with(t3, nw); B.add(p23);
                    for (int i = 0; i < n; i++) {
                        BV p = t1; p.and_with(X[i], nw); B.add(p);
                        BV q = t2; q.and_with(X[i], nw); B.add(q);
                        BV s = t3; s.and_with(X[i], nw); B.add(s);
                    }
                    if (B.contains(F)) {
                        #pragma omp critical
                        {
                            if (!won) {
                                won = true;
                                cout << "WIN_R3_RAND " << name
                                     << " u1=" << u1 << " v1=" << v1
                                     << " u2=" << u2 << " c2a=" << c2a << " v2=" << v2 << " c2b=" << c2b
                                     << " u3=" << u3 << " m3a=" << m3a << " v3=" << v3 << " m3b=" << m3b
                                     << " cost=3 (saved " << (cur_cost - 3) << " condToff!)" << endl;
                            }
                        }
                    }
                }
            }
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

    # 1. Compile C++ solver
    Path("/tmp/synth.cpp").write_text(CPP_SOLVER)
    subprocess.run(["g++", "-O3", "-fopenmp", "-march=native", "/tmp/synth.cpp", "-o", "/tmp/synth"], check=True)
    log("Compiled /tmp/synth with g++ -O3 -fopenmp")

    # 2. Discover ALL value-invariant conditional phase-repair blocks!
    cblocks = find_cond_phase_blocks(ops)
    # Also ensure our key pinned blocks are always present with exact spans!
    existing_spans = {(cb["s"], cb["e"]) for cb in cblocks}
    for nm, bm, s, e, ct in [
        ("b1262_pinned", 1262, 22305, 22396, 3),
        ("b1315_pinned", 1315, 22930, 23027, 3),
        ("b1380_pinned", 1380, 23698, 23738, 4),
    ]:
        if (s, e) not in existing_spans:
            tq = set()
            for i in range(s, e):
                op, a, b, c_, cond = ops[i]
                if op in (0, 5, 6): tq.add(a)
                elif op in (1, 2, 7): tq.add(a); tq.add(b)
                elif op in (3, 4, 8): tq.add(a); tq.add(b); tq.add(c_)
            cblocks.insert(0, {"name": nm, "cond_bit": bm, "s": s, "e": e, "ctoff": ct, "touched_qs": sorted(tq)})
    log(f"Discovered {len(cblocks)} candidate conditional phase-repair blocks (ctoff >= 2):")
    for cb in cblocks[:30]:
        log(f"  {cb['name']:24s} ctoff={cb['ctoff']} n_q={len(cb['touched_qs'])} qs={cb['touched_qs']}")

    # Deduplicate by (s, e) and add single-bit value targets!
    val_targets = [
        {"name": "win_21130_q34", "s": 21130, "e": 21266, "out_q": 34, "cur": 6,
         "qs": [16, 17, 18, 19, 20, 21, 22, 27, 34, 35]},
        {"name": "win_11690_s1_q18", "s": 11690, "e": 11937, "out_q": 18, "cur": 6,
         "qs": [17, 18, 19, 20, 21, 22, 27, 30, 34, 35]},
        {"name": "win_22179_q35", "s": 22179, "e": 22305, "out_q": 35, "cur": 4,
         "qs": [16, 17, 18, 19, 20, 21, 22, 27, 30, 34, 35]},
    ]

    # Collect exact all-3,133,452-input care sets for ALL discovered phase blocks & value targets in ONE pass!
    cut_requests = defaultdict(list)
    for cb in cblocks:
        cut_requests[cb["s"]].append((cb["name"], cb["touched_qs"]))
    for vt in val_targets:
        cut_requests[vt["s"]].append((vt["name"], vt["qs"]))

    max_pc = max(cut_requests.keys()) + 1
    seen = {nm: set() for lst in cut_requests.values() for nm, _ in lst}
    clean_or = {nm: np.zeros(36, dtype=np.uint64) for lst in cut_requests.values() for nm, _ in lst}

    all_xs = np.arange(1, MAX_X + 1, dtype=np.uint64)
    n_tot = len(all_xs)
    sh = np.arange(64, dtype=np.uint64)
    chunk_n = 65536
    for i0 in range(0, n_tot, chunk_n):
        i1 = min(n_tot, i0 + chunk_n)
        cnt = i1 - i0
        nw = (cnt + 63) // 64
        pad = nw * 64 - cnt
        xs = np.concatenate([all_xs[i0:i1], np.ones(pad, dtype=np.uint64)]) if pad else all_xs[i0:i1]
        xm = xs.reshape(nw, 64)
        w = np.zeros((36, nw), dtype=np.uint64)
        for bi in range(22):
            w[bi] = np.bitwise_or.reduce(((xm >> np.uint64(bi)) & np.uint64(1)) << sh, axis=1)
        ones = np.full(nw, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
        bv = defaultdict(int); cs = []; act = True
        for pc in range(max_pc):
            if pc in cut_requests:
                for nm, qs in cut_requests[pc]:
                    for q in qs:
                        clean_or[nm][q] |= np.bitwise_or.reduce(w[q])
                    pats = np.zeros(nw * 64, dtype=np.uint32)
                    for idx, q in enumerate(qs):
                        bits = np.unpackbits(w[q].view(np.uint8), bitorder="little").astype(np.uint32)
                        pats |= (bits << idx)
                    seen[nm].update(int(v) for v in np.unique(pats[:cnt]))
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
    log("Finished exact all-3.13M care-set extraction across ALL targets!")

    results = []

    # 3. Run C++ solver on SINGLE-BIT VALUE targets FIRST!
    for vt in val_targets:
        nm = vt["name"]
        qs = vt["qs"]
        active_qs = [q for q in qs if clean_or[nm][q] != 0]
        clean_qs = [q for q in qs if clean_or[nm][q] == 0]
        pats_raw = sorted(seen[nm])
        # Remap to active_qs
        act_idxs = [qs.index(q) for q in active_qs]
        pats_act = sorted({sum(((p >> j) & 1) << k for k, j in enumerate(act_idxs)) for p in pats_raw})
        # Compute exact target bit for each pat
        rows = []
        for pat in pats_act:
            init = {q: (pat >> k) & 1 for k, q in enumerate(active_qs)}
            st, _ = sim_slice_py(ops[vt["s"]:vt["e"]], qs, init, {})
            rows.append((pat, st[vt["out_q"]]))
        log(f"VAL {nm}: active={active_qs} (n={len(active_qs)}), clean={clean_qs}, M={len(rows)}, cur={vt['cur']}")
        if len(rows) <= 512:
            tf = Path(f"/tmp/{nm}.txt")
            lines = [f"val {nm} {len(active_qs)} {len(rows)} {vt['cur']} 2"]
            lines += [f"{p} {b}" for p, b in rows]
            tf.write_text("\n".join(lines) + "\n")
            proc = subprocess.run(["/tmp/synth", str(tf)], capture_output=True, text=True)
            print(proc.stdout, flush=True)
            if proc.stderr: print("STDERR:", proc.stderr, flush=True)
            results.append({"type": "val", "name": nm, "active_qs": active_qs, "clean_qs": clean_qs,
                            "M": len(rows), "stdout": proc.stdout})

    # 4. Run C++ solver on ALL discovered conditional phase-repair blocks with n <= 12 and M <= 512!
    # Prioritize smaller n and non-repetitive blocks first, then repeating adder blocks!
    cb_infos = []
    for cb in cblocks:
        nm = cb["name"]
        qs = cb["touched_qs"]
        active_qs = [q for q in qs if clean_or[nm][q] != 0]
        clean_qs = [q for q in qs if clean_or[nm][q] == 0]
        pats_raw = sorted(seen[nm])
        act_idxs = [qs.index(q) for q in active_qs]
        pats_act = sorted({sum(((p >> j) & 1) << k for k, j in enumerate(act_idxs)) for p in pats_raw})
        cb_infos.append((len(active_qs), len(pats_act), cb, active_qs, clean_qs, pats_act))
    cb_infos.sort(key=lambda x: (x[0], x[1], -x[2]["ctoff"]))

    log(f"Phase blocks sorted by (n_active, M): {len(cb_infos)} total")
    for n_act, M, cb, active_qs, clean_qs, pats_act in cb_infos:
        nm = cb["name"]
        if n_act > 12 or M > 512:
            log(f"  SKIP {nm}: n_act={n_act}, M={M}, ctoff={cb['ctoff']} (too large for 512-bit solver)")
            continue
        # Verify value-invariance on ALL exact care patterns & extract exact phase F
        rows = []
        ok_vi = True
        bm = cb["cond_bit"]
        for pat in pats_act:
            init = {q: (pat >> k) & 1 for k, q in enumerate(active_qs)}
            st0, ph0 = sim_slice_py(ops[cb["s"]:cb["e"]], cb["touched_qs"], init, {bm: 0})
            st1, ph1 = sim_slice_py(ops[cb["s"]:cb["e"]], cb["touched_qs"], init, {bm: 1})
            if st0 != st1:
                ok_vi = False; break
            rows.append((pat, ph0 ^ ph1))
        if not ok_vi:
            log(f"  SKIP {nm}: not value-invariant across bm=0/1")
            continue
        max_r = min(cb["ctoff"] - 1, 3)
        tf = Path(f"/tmp/{nm}.txt")
        lines = [f"phase {nm} {n_act} {M} {cb['ctoff']} {max_r}"]
        lines += [f"{p} {b}" for p, b in rows]
        tf.write_text("\n".join(lines) + "\n")
        t1 = time.time()
        proc = subprocess.run(["/tmp/synth", str(tf)], capture_output=True, text=True)
        dt = time.time() - t1
        out_txt = proc.stdout.strip()
        if "WIN_" in out_txt or n_act <= 9:
            print(f"[{dt:.2f}s] {out_txt}", flush=True)
        else:
            first_ln = out_txt.splitlines()[0] if out_txt else ""
            log(f"  [{dt:.2f}s] {first_ln}")
        results.append({
            "type": "phase", "name": nm, "cond_bit": bm, "s": cb["s"], "e": cb["e"],
            "ctoff": cb["ctoff"], "active_qs": active_qs, "clean_qs": clean_qs,
            "M": M, "stdout": out_txt,
        })

    Path("/kaggle/working/chiprog_synth_results.json").write_text(json.dumps(results, indent=2))
    log("ALL DONE!")


if __name__ == "__main__":
    main()
