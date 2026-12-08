#!/usr/bin/env python3
"""
q35_synth.py — Exact All-32-Wire Degree Check + Minimum-AND Circuit Synthesis for q35_at_20559 (191 care rows)!

Retiring q35 across [12133..20559) frees a 4th clean ancilla (S=3 -> S=4) for ALL 16 adder blocks,
saving -12.250 GROSS Toffolis/shot (-441.00 cost!).
Any exact q35 recompute circuit at line 20559 costing k <= 8 expected Toffolis/shot nets -4.25..-8.25 T/shot (-153..-297 cost!!).

Part 1: Check ALL 32 live wires at op 20536 (line 20559) for deg<=2 formula or smaller/easier support (e.g. using remainder wires!).
Part 2: Check installed SAT/CP-SAT solvers (pysat / ortools / z3) and solve exact k=4,5,6,7-AND circuit on q35_at_20559 (191 rows).
Part 3: Blazing-fast multi-threaded C (gcc -O3 -fopenmp, uint64_t[3] 192-bit vectors!) exact k-AND synthesizer
        with Simulated Annealing + Exact Cofactor-Linearity Last-Gate Closure for k = 8, 7, 6, 5, 4!
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np

T0 = time.time()
MAX_X = 3_133_452


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def locate_assets():
    comp_dir = sub_zip = None
    for root, _, files in os.walk("/kaggle/input", followlinks=True):
        if "kickmix.so" in files and comp_dir is None:
            comp_dir = Path(root).parent
        if "submission.zip" in files and "vqcc-33-40-sota" in root:
            sub_zip = Path(root) / "submission.zip"
    assert comp_dir and sub_zip
    return comp_dir, sub_zip


def parse_fast(lines):
    parsed = []
    op_to_line = []
    for ln_i, ln in enumerate(lines):
        t = ln.split()
        if not t or t[0] in ("REGISTER", "APPEND_TO_REGISTER"):
            continue
        op_to_line.append(ln_i)
        cond = -1
        if "if" in t:
            k = t.index("if")
            cond = int(t[k + 1][1:])
            t = t[:k]
        g = t[0]
        if g == "X": parsed.append((0, int(t[1][1:]), -1, -1, cond))
        elif g == "CX": parsed.append((1, int(t[1][1:]), int(t[2][1:]), -1, cond))
        elif g == "SWAP": parsed.append((2, int(t[1][1:]), int(t[2][1:]), -1, cond))
        elif g == "CCX": parsed.append((3, int(t[1][1:]), int(t[2][1:]), int(t[3][1:]), cond))
        elif g == "CSWAP": parsed.append((4, int(t[1][1:]), int(t[2][1:]), int(t[3][1:]), cond))
        elif g == "HMR": parsed.append((5, int(t[1][1:]), int(t[2][1:]), -1, cond))
        elif g == "Z": parsed.append((6, int(t[1][1:]), -1, -1, cond))
        elif g == "CZ": parsed.append((7, int(t[1][1:]), int(t[2][1:]), -1, cond))
        elif g == "CCZ": parsed.append((8, int(t[1][1:]), int(t[2][1:]), int(t[3][1:]), cond))
        elif g == "NEG": parsed.append((9, -1, -1, -1, cond))
        elif g == "Z_POW": parsed.append((10, int(t[1][1:]), 0, 0, cond))
        elif g == "BIT_INVERT": parsed.append((11, int(t[1][1:]), -1, -1, cond))
        elif g == "PUSH_CONDITION": parsed.append((12, cond, -1, -1, -1))
        elif g == "POP_CONDITION": parsed.append((13, -1, -1, -1, -1))
        elif g == "BIT_STORE0": parsed.append((14, int(t[1][1:]), -1, -1, cond))
        else: raise ValueError(ln)
    return parsed, op_to_line


def unpack_bits(packed_u64, n):
    return np.unpackbits(packed_u64.view(np.uint8), bitorder="little")[:n]


def sim_cut_all313m(parsed, cut_op):
    out = np.empty(MAX_X, dtype=np.uint64)
    chunk_sz = 131072
    shifts = np.arange(64, dtype=np.uint64)
    bit_vals = np.array([1 << q for q in range(36)], dtype=np.uint64)
    for s in range(0, MAX_X, chunk_sz):
        e = min(MAX_X, s + chunk_sz)
        n = e - s
        xs = np.arange(s + 1, e + 1, dtype=np.uint64)
        n_words = (n + 63) // 64
        pad = n_words * 64 - n
        xs_pad = np.concatenate([xs, np.zeros(pad, dtype=np.uint64)]) if pad else xs
        xs_mat = xs_pad.reshape(n_words, 64)
        w = np.zeros((36, n_words), dtype=np.uint64)
        for bi in range(22):
            w[bi] = np.bitwise_or.reduce(((xs_mat >> np.uint64(bi)) & np.uint64(1)) << shifts, axis=1)
        ones = np.full(n_words, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
        bv = defaultdict(int); cstack = []; act = True
        for idx in range(cut_op):
            op, a, b, c_, cond = parsed[idx]
            if op == 12: cstack.append(bool(bv[a])); act = all(cstack); continue
            elif op == 13: cstack.pop(); act = all(cstack) if cstack else True; continue
            if not act or (cond >= 0 and not bv[cond]): continue
            if op == 0: w[a] ^= ones
            elif op == 1: w[b] ^= w[a]
            elif op == 2: tmp = w[a].copy(); w[a] = w[b]; w[b] = tmp
            elif op == 3: w[c_] ^= (w[a] & w[b])
            elif op == 4: diff = (w[b] ^ w[c_]) & w[a]; w[b] ^= diff; w[c_] ^= diff
            elif op == 5: w[a][:] = 0; bv[b] = 0
            elif op == 11: bv[a] ^= 1
            elif op == 14: bv[a] = 0
        packed = np.zeros(n, dtype=np.uint64)
        for q in range(36):
            ub = unpack_bits(w[q], n)
            if ub.any():
                packed |= ub.astype(np.uint64) * bit_vals[q]
        out[s:e] = packed
    return out


def check_determined(states_u64, mask_u64, tgt_q):
    keys = states_u64 & np.uint64(mask_u64)
    tgt = (states_u64 >> np.uint64(tgt_q)) & np.uint64(1)
    uniq = np.unique((keys << np.uint64(1)) | tgt)
    ukeys = uniq >> np.uint64(1)
    conflicts = int(np.count_nonzero(ukeys[1:] == ukeys[:-1]))
    return (conflicts == 0), len(uniq) - conflicts, conflicts


def check_deg2_all32(st, live_wires, tgt_q):
    """Exact check if tgt_q is a degree <= 2 GF(2) polynomial of ALL 32 live wires on a 2048-row sample (necessary -> if hit, check all 3.13M!)."""
    rng = np.random.default_rng(7)
    idx = rng.choice(MAX_X, size=2048, replace=False)
    sub = st[idx]
    nw = len(live_wires)
    # Build packed 2048-bit Python ints (32 words) for 1 + nw + C(nw, 2) = 529 columns
    cols = []
    # constant 1
    ALL = (1 << 2048) - 1
    cols.append((ALL, ()))
    wbits = []
    for q in live_wires:
        arr = ((sub >> np.uint64(q)) & np.uint64(1)).astype(np.uint8)
        v = int.from_bytes(np.packbits(arr, bitorder="little").tobytes(), "little")
        wbits.append(v)
        cols.append((v, (q,)))
    for i in range(nw):
        for j in range(i + 1, nw):
            cols.append((wbits[i] & wbits[j], (live_wires[i], live_wires[j])))
    tarr = ((sub >> np.uint64(tgt_q)) & np.uint64(1)).astype(np.uint8)
    tgt_v = int.from_bytes(np.packbits(tarr, bitorder="little").tobytes(), "little")

    piv = {}
    for ci, (v, lab) in enumerate(cols):
        x = v; m = 1 << ci
        while x:
            p = x.bit_length() - 1
            if p in piv:
                px, pm = piv[p]; x ^= px; m ^= pm
            else:
                piv[p] = (x, m); break
    x = tgt_v; m = 0
    while x:
        p = x.bit_length() - 1
        if p in piv:
            px, pm = piv[p]; x ^= px; m ^= pm
        else:
            return False, None
    terms = [cols[ci][1] for ci in range(len(cols)) if (m >> ci) & 1]
    return True, terms


C_SYNTH = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <omp.h>

typedef struct { uint64_t w[3]; } V192;

static inline V192 v_xor(V192 a, V192 b) { V192 r = {{a.w[0]^b.w[0], a.w[1]^b.w[1], a.w[2]^b.w[2]}}; return r; }
static inline V192 v_and(V192 a, V192 b) { V192 r = {{a.w[0]&b.w[0], a.w[1]&b.w[1], a.w[2]&b.w[2]}}; return r; }
static inline V192 v_not(V192 a, V192 mask) { V192 r = {{~a.w[0]&mask.w[0], ~a.w[1]&mask.w[1], ~a.w[2]&mask.w[2]}}; return r; }
static inline int v_pop(V192 a) { return __builtin_popcountll(a.w[0]) + __builtin_popcountll(a.w[1]) + __builtin_popcountll(a.w[2]); }
static inline int v_iszero(V192 a) { return (a.w[0] | a.w[1] | a.w[2]) == 0ULL; }
static inline int v_msb(V192 a) {
    if (a.w[2]) return 128 + (63 - __builtin_clzll(a.w[2]));
    if (a.w[1]) return 64 + (63 - __builtin_clzll(a.w[1]));
    if (a.w[0]) return 63 - __builtin_clzll(a.w[0]);
    return -1;
}

static inline uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return *s = x;
}

// Compute linear combination of basis[0..nb-1] specified by bitmask `m`
static inline V192 lin_comb(const V192 *B, uint32_t m) {
    V192 r = {{0, 0, 0}};
    while (m) {
        int b = __builtin_ctz(m);
        r.w[0] ^= B[b].w[0]; r.w[1] ^= B[b].w[1]; r.w[2] ^= B[b].w[2];
        m &= m - 1;
    }
    return r;
}

// Exact GF(2) span test on masked subset `sub`: check if `tgt & sub` lies in `span(B[0..nb-1] & sub)`!
// If yes, sets *out_mask to linear combination mask and returns 1; else returns 0.
static int in_span_masked(const V192 *B, int nb, V192 sub, V192 tgt, uint32_t *out_mask) {
    V192 piv_v[24];
    uint32_t piv_m[24];
    int piv_b[24];
    int np = 0;
    for (int i = 0; i < nb; i++) {
        V192 v = v_and(B[i], sub);
        uint32_t cm = (1u << i);
        for (int p = 0; p < np; p++) {
            int bit = piv_b[p];
            if ((v.w[bit >> 6] >> (bit & 63)) & 1ULL) {
                v = v_xor(v, piv_v[p]);
                cm ^= piv_m[p];
            }
        }
        if (!v_iszero(v)) {
            int bit = v_msb(v);
            piv_v[np] = v; piv_m[np] = cm; piv_b[np] = bit; np++;
        }
    }
    V192 v = v_and(tgt, sub);
    uint32_t cm = 0;
    for (int p = 0; p < np; p++) {
        int bit = piv_b[p];
        if ((v.w[bit >> 6] >> (bit & 63)) & 1ULL) {
            v = v_xor(v, piv_v[p]);
            cm ^= piv_m[p];
        }
    }
    if (!v_iszero(v)) return 0;
    *out_mask = cm;
    return 1;
}

// Exact 1-gate completion check: does there exist L, R, O in span(B[0..nb-1]) such that
// tgt = O ^ (L & R) on ALL care rows (`mask_all`)?
// If nb <= 14 (2^nb <= 16384), checks ALL L in span(B)!
// Note: we only need L without constant bit (bit 0) -> 2^(nb-1) choices! (Because (1^L)&R = R ^ (L&R), absorbed into O!)
static int check_1gate_complete(const V192 *B, int nb, V192 mask_all, V192 tgt,
                                uint32_t *out_L, uint32_t *out_R, uint32_t *out_O) {
    // First check 0 extra gates!
    uint32_t om = 0;
    if (in_span_masked(B, nb, mask_all, tgt, &om)) {
        *out_L = 0; *out_R = 0; *out_O = om;
        return 1;
    }
    if (nb > 15) return 0;
    int nL = 1 << (nb - 1); // bit 0 is const=1, bits 1..nb-1 are vars+gates
    // Check ALL L masks (shifted by 1, skipping const bit)
    // Precompute span of B[1..nb-1]
    static __thread V192 span[16384];
    span[0].w[0] = span[0].w[1] = span[0].w[2] = 0;
    for (int i = 0; i < nb - 1; i++) {
        int step = 1 << i;
        V192 bi = B[i + 1];
        for (int j = 0; j < step; j++) {
            span[step + j] = v_xor(span[j], bi);
        }
    }
    for (int lm = 1; lm < nL; lm++) {
        V192 L = span[lm];
        V192 nL_v = v_not(L, mask_all);
        uint32_t om0 = 0, rm1 = 0;
        if (in_span_masked(B, nb, nL_v, tgt, &om0)) {
            V192 O = lin_comb(B, om0);
            V192 rem = v_xor(tgt, O);
            if (in_span_masked(B, nb, L, rem, &rm1)) {
                *out_L = (uint32_t)(lm << 1);
                *out_R = rm1;
                *out_O = om0;
                return 1;
            }
        }
    }
    return 0;
}

// Compute exact best Hamming distance of `tgt` to `span(B[0..nb-1])`?
// Too slow for 2^14; instead track explicit `O_mask` + run greedy 1-bit coordinate descent on `O_mask`!
static inline int eval_circuit_dist(
    const V192 *B0, int n0, // B0[0]=ALL, B0[1..n0-1]=inputs
    int K, const uint32_t *Lm, const uint32_t *Rm, uint32_t Om,
    V192 tgt, V192 *B_out
) {
    for (int i = 0; i < n0; i++) B_out[i] = B0[i];
    for (int g = 0; g < K; g++) {
        V192 lv = lin_comb(B_out, Lm[g]);
        V192 rv = lin_comb(B_out, Rm[g]);
        B_out[n0 + g] = v_and(lv, rv);
    }
    V192 ov = lin_comb(B_out, Om);
    return v_pop(v_xor(ov, tgt));
}

// Fast 1-bit greedy polish of Om (takes ~50ns!)
static inline int polish_O(const V192 *B, int nb, V192 tgt, uint32_t *Om_io) {
    uint32_t om = *Om_io;
    V192 diff = v_xor(lin_comb(B, om), tgt);
    int best = v_pop(diff);
    for (int pass = 0; pass < 2; pass++) {
        int imp = 0;
        for (int i = 0; i < nb; i++) {
            V192 d2 = v_xor(diff, B[i]);
            int c2 = v_pop(d2);
            if (c2 < best) { best = c2; diff = d2; om ^= (1u << i); imp = 1; }
        }
        if (!imp) break;
    }
    *Om_io = om;
    return best;
}

// Multi-threaded SA + Exact 1-Gate Cofactor Closure search for a K-AND circuit!
// Uses K_sa = K - 1 gates in SA, and whenever dist <= closure_thr (or periodically),
// runs EXACT 1-gate completion check to find the K-th gate!!
// Returns 1 if exact solution found (fills out_L[0..K-1], out_R[0..K-1], out_O[0]), else 0.
int search_k_and(
    const uint64_t *b0_flat, int n0, // n0 * 3 uint64s (b0[0]=ALL, b0[1..n0-1]=inputs)
    const uint64_t *tgt_flat,        // 3 uint64s
    int K, int n_restarts, int steps_per_restart, int closure_thr, int max_depth_mode,
    uint32_t *out_L, uint32_t *out_R, uint32_t *out_O, int *out_best_dist
) {
    V192 B0[16];
    for (int i = 0; i < n0; i++) {
        B0[i].w[0] = b0_flat[3*i]; B0[i].w[1] = b0_flat[3*i+1]; B0[i].w[2] = b0_flat[3*i+2];
    }
    V192 tgt = {{tgt_flat[0], tgt_flat[1], tgt_flat[2]}};
    V192 mask_all = B0[0];
    int found = 0;
    int global_best = 999;

    #pragma omp parallel for schedule(dynamic)
    for (int rst = 0; rst < n_restarts; rst++) {
        if (found) continue;
        uint64_t rng = 0x9e3779b97f4a7c15ULL * (uint64_t)(rst + 1) ^ ((uint64_t)K << 32) ^ 0x123456789abcdefULL;
        uint32_t Lm[16], Rm[16], Om;
        V192 B[24];
        int nb = n0 + K;

        // Random init of K gates (no const bit 0 in Lm/Rm -> valid reduction 1!)
        for (int g = 0; g < K; g++) {
            int lim = n0 + g;
            // If max_depth_mode == 1 (staged depth-2: first K/2 gates only read inputs!)
            if (max_depth_mode == 1 && g < K / 2) lim = n0;
            // If max_depth_mode == 2 (treewidth <= 3: gate g can only read inputs + 3 most recent gates!)
            uint32_t allowed = ((1u << lim) - 1u) & ~1u;
            if (max_depth_mode == 2 && g >= 3) {
                allowed &= (((1u << n0) - 1u) | (7u << (n0 + g - 3)));
            }
            Lm[g] = (uint32_t)(xorshift64(&rng)) & allowed;
            Rm[g] = (uint32_t)(xorshift64(&rng)) & allowed;
            if (!Lm[g]) Lm[g] = 2u;
            if (!Rm[g]) Rm[g] = 4u;
        }
        Om = (uint32_t)(xorshift64(&rng)) & ((1u << nb) - 1u);
        eval_circuit_dist(B0, n0, K, Lm, Rm, Om, tgt, B);
        int cur_d = polish_O(B, nb, tgt, &Om);
        int best_d = cur_d;

        double T_hi = 3.5, T_lo = 0.25;
        for (int st = 0; st < steps_per_restart; st++) {
            if (found) break;
            if (cur_d == 0) {
                #pragma omp critical
                {
                    if (!found) {
                        found = 1; global_best = 0;
                        for (int g = 0; g < K; g++) { out_L[g] = Lm[g]; out_R[g] = Rm[g]; }
                        *out_O = Om;
                    }
                }
                break;
            }
            // Pick a random gate g and flip 1 or 2 bits in Lm[g] or Rm[g]
            int g = (int)(xorshift64(&rng) % (uint64_t)K);
            int lim = n0 + g;
            if (max_depth_mode == 1 && g < K / 2) lim = n0;
            int side = (int)(xorshift64(&rng) & 1u);
            uint32_t old_v = side ? Rm[g] : Lm[g];
            int bit_lo = 1;
            int bit_hi = lim;
            int b1 = bit_lo + (int)(xorshift64(&rng) % (uint64_t)(bit_hi - bit_lo));
            if (max_depth_mode == 2 && g >= 3 && b1 >= n0 && b1 < n0 + g - 3) {
                b1 = 1 + (int)(xorshift64(&rng) % (uint64_t)(n0 - 1));
            }
            uint32_t new_v = old_v ^ (1u << b1);
            if ((xorshift64(&rng) & 3u) == 0u) {
                int b2 = bit_lo + (int)(xorshift64(&rng) % (uint64_t)(bit_hi - bit_lo));
                if (!(max_depth_mode == 2 && g >= 3 && b2 >= n0 && b2 < n0 + g - 3))
                    new_v ^= (1u << b2);
            }
            if (new_v == 0) continue;
            if (side) Rm[g] = new_v; else Lm[g] = new_v;

            uint32_t new_Om = Om;
            eval_circuit_dist(B0, n0, K, Lm, Rm, new_Om, tgt, B);
            int new_d = polish_O(B, nb, tgt, &new_Om);
            int delta = new_d - cur_d;
            double temp = T_hi * pow(T_lo / T_hi, (double)st / (double)steps_per_restart);
            if (delta <= 0 || ((double)(xorshift64(&rng) & 0xFFFFFF) / 16777216.0) < exp(-(double)delta / temp)) {
                cur_d = new_d; Om = new_Om;
                if (cur_d < best_d) {
                    best_d = cur_d;
                    // Run EXACT 1-gate completion on B[0..n0+K-2] whenever we get close!
                    if (best_d <= closure_thr && max_depth_mode == 0) {
                        uint32_t cL = 0, cR = 0, cO = 0;
                        if (check_1gate_complete(B, n0 + K - 1, mask_all, tgt, &cL, &cR, &cO)) {
                            #pragma omp critical
                            {
                                if (!found) {
                                    found = 1; global_best = 0;
                                    for (int j = 0; j < K - 1; j++) { out_L[j] = Lm[j]; out_R[j] = Rm[j]; }
                                    out_L[K - 1] = cL; out_R[K - 1] = cR;
                                    *out_O = cO | (cL ? (1u << (n0 + K - 1)) : 0u);
                                }
                            }
                            break;
                        }
                    }
                }
            } else {
                if (side) Rm[g] = old_v; else Lm[g] = old_v;
            }
        }
        #pragma omp critical
        {
            if (best_d < global_best) global_best = best_d;
        }
    }
    *out_best_dist = global_best;
    return found;
}
"""


def main():
    comp_dir, sub_zip = locate_assets()
    sys.path.insert(0, str(comp_dir / "kickmix"))
    import kickmix as km

    with ZipFile(sub_zip) as zf:
        Path("/tmp/c04bf1d0.kmb").write_bytes(zf.read("invsqrt.kmb"))
    c = km.Circuit.from_file("/tmp/c04bf1d0.kmb")
    lines = str(c).splitlines()
    parsed, op_to_line = parse_fast(lines)
    log(f"Loaded c04bf1d0: Q={c.num_qubits}, ops={len(parsed)}")

    # Find exact op for line 20559 (`CX q35 q30`)
    op_20559 = next(i for i in range(19000, len(parsed)) if lines[op_to_line[i]] == "CX q35 q30")
    log(f"Simulating ALL 3,133,452 inputs up to op {op_20559} (line {op_to_line[op_20559]})...")
    st = sim_cut_all313m(parsed, op_20559)
    log("Simulation complete!")

    # =========================================================================
    # PART 1: Check ALL 32 live wires at 20559 for deg<=2 or alternative small support!
    # =========================================================================
    live32 = [q for q in range(36) if q not in (35, 22, 27, 34)]
    is_d2, d2_terms = check_deg2_all32(st, live32, 35)
    log(f"PART 1: Degree <= 2 over ALL 32 live wires at 20559? {is_d2}" + (f" ({len(d2_terms)} terms)" if is_d2 else ""))

    # Try alternative elimination orders prioritizing keeping remainder wires (dropping 15..21 first!)
    orders = [
        ("drop_v_first", [15, 16, 17, 18, 19, 20, 21, 28, 32, 33] + [q for q in live32 if q not in (15,16,17,18,19,20,21,28,32,33)]),
        ("drop_high_first", list(reversed(live32))),
        ("drop_q30_first", [30, 28, 32, 33] + [q for q in live32 if q not in (30, 28, 32, 33)]),
    ]
    for oname, ord_list in orders:
        cur = list(live32)
        mask = sum(1 << q for q in cur)
        for q in ord_list:
            if q in cur:
                ok, npat, _ = check_determined(st, mask ^ (1 << q), 35)
                if ok:
                    cur.remove(q); mask ^= (1 << q)
        ok, npat, _ = check_determined(st, mask, 35)
        log(f"  Alt support ({oname}): {len(cur)} wires {cur}, patterns={npat:,d}")

    # Extract exact 191-pattern care table on support = [15, 16, 17, 18, 19, 20, 21, 30]
    sup = [15, 16, 17, 18, 19, 20, 21, 30]
    keys = np.zeros(MAX_X, dtype=np.uint64)
    for j, q in enumerate(sup):
        keys |= ((st >> np.uint64(q)) & np.uint64(1)) << np.uint64(j)
    tgt = (st >> np.uint64(35)) & np.uint64(1)
    uniq = np.unique((keys << np.uint64(1)) | tgt)
    uk = (uniq >> np.uint64(1)).tolist()
    ut = (uniq & np.uint64(1)).tolist()
    N = len(uk)
    assert N == 191, f"Expected 191 patterns, got {N}"
    log(f"Confirmed exact care table: support={sup}, N={N} patterns!")

    # =========================================================================
    # PART 2: Check installed SAT/CP-SAT solvers!
    # =========================================================================
    solvers_avail = {}
    for pkg in ("pysat", "ortools", "z3"):
        try:
            __import__(pkg)
            solvers_avail[pkg] = True
        except ImportError:
            solvers_avail[pkg] = False
    log(f"Installed SAT/CP-SAT solvers: {solvers_avail}")

    # =========================================================================
    # PART 3: Compile & run OpenMP C Exact k-AND Synthesizer!
    # =========================================================================
    with open("/tmp/q35_synth.c", "w") as f:
        f.write(C_SYNTH)
    assert os.system("gcc -O3 -fopenmp -shared -fPIC /tmp/q35_synth.c -o /tmp/libq35_synth.so -lm") == 0
    lib = ctypes.CDLL("/tmp/libq35_synth.so")

    # Pack B0 (9 vectors: ALL, x0..x7) and tgt into uint64[3]
    def pack192(bit_list):
        w = [0, 0, 0]
        for r, b in enumerate(bit_list):
            if b:
                w[r >> 6] |= (1 << (r & 63))
        return w

    b0_flat = np.zeros(9 * 3, dtype=np.uint64)
    b0_flat[0:3] = pack192([1] * N)
    for j in range(8):
        b0_flat[3*(j+1):3*(j+2)] = pack192([(pat >> j) & 1 for pat in uk])
    tgt_flat = np.array(pack192(ut), dtype=np.uint64)

    solutions = []

    def verify_py(K, Lm, Rm, Om):
        errs = 0
        for pat, y in zip(uk, ut):
            vals = [1] + [(pat >> j) & 1 for j in range(8)]
            for g in range(K):
                lv = 0
                for j in range(len(vals)):
                    if (Lm[g] >> j) & 1: lv ^= vals[j]
                rv = 0
                for j in range(len(vals)):
                    if (Rm[g] >> j) & 1: rv ^= vals[j]
                vals.append(lv & rv)
            ov = 0
            for j in range(len(vals)):
                if (Om >> j) & 1: ov ^= vals[j]
            if ov != y:
                errs += 1
        return errs

    def check_pebble_width(K, Lm, Rm, Om):
        """Check minimum clean ancillas needed to compute & HMR-erase all K gates cleanly with 0 extra CCX!
        Simple simulation: gate g produces wire g; after gate g is used for the last time (including output XOR into q35),
        it can be HMR-erased for 0 CCX iff all earlier gates it depends on are STILL live!
        """
        # Compute exact dependency graph: gate g depends on earlier gates in Lm[g] | Rm[g]
        deps = []
        for g in range(K):
            d = [h for h in range(g) if ((Lm[g] | Rm[g]) >> (9 + h)) & 1]
            deps.append(d)
        # Note: if the last gate is only used in Om, it can be XORed directly into q35 (no ancilla needed!).
        # More generally, any gate NOT referenced by ANY later gate can be XORed directly into q35!
        used_by_later = set()
        for g in range(K):
            for h in deps[g]:
                used_by_later.add(h)
        # Exact minimum ancillas via simple schedule: hold all `used_by_later`?
        return len(used_by_later), deps

    # Search K = 8, 7, 6, 5, 4 (both general mode=0 AND treewidth<=3 mode=2!)
    configs = [
        # (K, mode, restarts, steps, closure_thr, label)
        (8, 2, 160, 150000, 16, "K8_tw3"),
        (7, 2, 240, 200000, 16, "K7_tw3"),
        (7, 0, 240, 200000, 16, "K7_gen"),
        (6, 2, 320, 250000, 14, "K6_tw3"),
        (6, 0, 400, 300000, 14, "K6_gen"),
        (5, 0, 500, 350000, 12, "K5_gen"),
        (4, 0, 300, 250000, 10, "K4_gen"),
    ]
    for K, mode, nrst, nst, cthr, label in configs:
        ts = time.time()
        out_L = np.zeros(K, dtype=np.uint32)
        out_R = np.zeros(K, dtype=np.uint32)
        out_O = np.zeros(1, dtype=np.uint32)
        best_d = ctypes.c_int(999)
        ok = lib.search_k_and(
            b0_flat.ctypes.data_as(ctypes.c_void_p), 9,
            tgt_flat.ctypes.data_as(ctypes.c_void_p),
            K, nrst, nst, cthr, mode,
            out_L.ctypes.data_as(ctypes.c_void_p),
            out_R.ctypes.data_as(ctypes.c_void_p),
            out_O.ctypes.data_as(ctypes.c_void_p),
            ctypes.byref(best_d),
        )
        el = time.time() - ts
        if ok:
            Lm = [int(v) for v in out_L]
            Rm = [int(v) for v in out_R]
            Om = int(out_O[0])
            errs = verify_py(K, Lm, Rm, Om)
            n_int, deps = check_pebble_width(K, Lm, Rm, Om)
            log(f"  >>> [EXACT HIT!!] {label} (K={K}, mode={mode}): VERIFIED errs={errs}/191 | internal_temps={n_int} | deps={deps} ({el:.1f}s)!!")
            assert errs == 0
            solutions.append({
                "label": label, "K": K, "mode": mode, "support": sup,
                "L": Lm, "R": Rm, "O": Om, "internal_temps": n_int, "deps": deps
            })
        else:
            log(f"  [{label}] K={K} mode={mode}: no exact hit (best_dist={best_d.value}/191, {el:.1f}s)")

    # If OR-Tools CP-SAT is available and we haven't found K<=5 yet, run exact CP-SAT for K=5, 6!
    if solvers_avail.get("ortools") and not any(s["K"] <= 5 for s in solutions):
        from ortools.sat.python import cp_model
        for K in (5, 6):
            if any(s["K"] <= K for s in solutions): continue
            log(f"Running OR-Tools CP-SAT for exact K={K}...")
            model = cp_model.CpModel()
            # Variables: cL[g, j], cR[g, j] for j in 0..7+g (no const); cO[j] for j in 0..8+K
            # Plus per-row values gval[r, g] = Lval[r, g] & Rval[r, g]
            # Wait: 191 rows * 6 gates is small (~1146 bools), XOR via AddBoolXor? No, CP-SAT linear mod 2!
            # Use integer mod-2 linear constraints (very fast in CP-SAT!)
            cL = [[model.NewBoolVar(f"L_{g}_{j}") for j in range(8 + g)] for g in range(K)]
            cR = [[model.NewBoolVar(f"R_{g}_{j}") for j in range(8 + g)] for g in range(K)]
            cO = [model.NewBoolVar(f"O_{j}") for j in range(9 + K)]
            # For each row r, wire values w[j] (j=0..7+K)
            for r, (pat, y) in enumerate(zip(uk, ut)):
                in_bits = [(pat >> j) & 1 for j in range(8)]
                gvars = []
                for g in range(K):
                    M = 8 + g
                    # L_r = XOR_{j: w_j=1} cL[g, j]
                    lv = model.NewBoolVar(f"lv_{r}_{g}")
                    rv = model.NewBoolVar(f"rv_{r}_{g}")
                    gv = model.NewBoolVar(f"gv_{r}_{g}")
                    # terms for L_r and R_r
                    lt = []; rt = []
                    for j in range(8):
                        if in_bits[j]:
                            lt.append(cL[g][j]); rt.append(cR[g][j])
                    for h in range(g):
                        # pL = gvars[h] & cL[g][8+h]
                        pl = model.NewBoolVar(f"pl_{r}_{g}_{h}")
                        model.AddBoolAnd([gvars[h], cL[g][8 + h]]).OnlyEnforceIf(pl)
                        model.AddBoolOr([gvars[h].Not(), cL[g][8 + h].Not()]).OnlyEnforceIf(pl.Not())
                        lt.append(pl)
                        pr = model.NewBoolVar(f"pr_{r}_{g}_{h}")
                        model.AddBoolAnd([gvars[h], cR[g][8 + h]]).OnlyEnforceIf(pr)
                        model.AddBoolOr([gvars[h].Not(), cR[g][8 + h].Not()]).OnlyEnforceIf(pr.Not())
                        rt.append(pr)
                    # Parity constraints via integer division by 2
                    ql = model.NewIntVar(0, M // 2, f"ql_{r}_{g}")
                    model.Add(sum(lt) == 2 * ql + lv)
                    qr = model.NewIntVar(0, M // 2, f"qr_{r}_{g}")
                    model.Add(sum(rt) == 2 * qr + rv)
                    # gv = lv & rv
                    model.AddBoolAnd([lv, rv]).OnlyEnforceIf(gv)
                    model.AddBoolOr([lv.Not(), rv.Not()]).OnlyEnforceIf(gv.Not())
                    gvars.append(gv)
                # Output parity == y
                ot = [cO[0]]
                for j in range(8):
                    if in_bits[j]: ot.append(cO[1 + j])
                for h in range(K):
                    po = model.NewBoolVar(f"po_{r}_{h}")
                    model.AddBoolAnd([gvars[h], cO[9 + h]]).OnlyEnforceIf(po)
                    model.AddBoolOr([gvars[h].Not(), cO[9 + h].Not()]).OnlyEnforceIf(po.Not())
                    ot.append(po)
                qo = model.NewIntVar(0, (9 + K) // 2, f"qo_{r}")
                model.Add(sum(ot) == 2 * qo + y)
            solver = cp_model.CpSolver()
            solver.parameters.max_time_in_seconds = 60.0
            solver.parameters.num_search_workers = 4
            status = solver.Solve(model)
            log(f"  CP-SAT K={K}: status={solver.StatusName(status)} ({solver.WallTime():.1f}s)")
            if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                Lm = [sum((1 << (1 + j)) for j in range(8 + g) if solver.Value(cL[g][j])) for g in range(K)]
                Rm = [sum((1 << (1 + j)) for j in range(8 + g) if solver.Value(cR[g][j])) for g in range(K)]
                Om = sum((1 << j) for j in range(9 + K) if solver.Value(cO[j]))
                errs = verify_py(K, Lm, Rm, Om)
                n_int, deps = check_pebble_width(K, Lm, Rm, Om)
                log(f"  >>> [CP-SAT EXACT HIT!!] K={K}: errs={errs}/191, internal_temps={n_int}, deps={deps}!!")
                assert errs == 0
                solutions.append({
                    "label": f"CPSAT_K{K}", "K": K, "mode": -1, "support": sup,
                    "L": Lm, "R": Rm, "O": Om, "internal_temps": n_int, "deps": deps
                })
                break

    Path("q35_synth_solutions.json").write_text(json.dumps({"solutions": solutions}, indent=2))
    log(f"DONE! Total exact solutions found: {len(solutions)}")


if __name__ == "__main__":
    main()
