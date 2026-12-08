#!/usr/bin/env python3
"""
phaser_dual_s02_s08.py — Exact LP-Dual-Guided 0-Toffoli Rotation-Margin Breakthrough Search (36Q)

Attacks ALL FIVE 0-Toffoli rotation levers on baseline c04bf1d0:
  0. Exact 33-rot & 32-rot LP Dual Diagnostic (active set S*, rank, ALL 33 drops 33->32, ALL 33 X-flips f_k -> 1-f_k).
  1. ALL-33 In-Place 0-Toffoli CX Conjugation (f_k -> f_k ^ p_cut at op(rot[k]), 0 CCX, 0 ancillas, 0 HMRs).
  2. Dual-Guided Global s02-style CX Parity SWAP-k across ALL 552 cuts [0..11675)
     (filtering out trivial copies via |w_33 . p| > 1e-4, and STRICTLY forbidding self-CCX cuts!).
  3. s08-style 0-Toffoli Multi-Time CX Quadratic Accumulators across ALL idle clean-ancilla windows in [6200..11760)
     (verifying exact GF(2) linear recoverability of CCX operands at t1 => 0-Toffoli HMR + pure Clifford Z/CZ!).
  4. Dual-Guided ADD-1 (33 -> 34 rotations) across ALL 552 cuts + s08 quadratic features (wins if m > 2.83x = 166M).
Every promising candidate is CEGAR-certified across ALL 3,133,452 inputs!
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.optimize import linprog

T0 = time.time()
MAX_X = 3_133_452
M64 = (1 << 64) - 1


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
    for ln in lines:
        t = ln.split()
        if not t or t[0] in ("REGISTER", "APPEND_TO_REGISTER"):
            continue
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
        elif g == "Z_POW":
            ang = Fraction(t[2])
            q = int(t[1][1:])
            num = ang.numerator * (1 << 63)
            ticks = (num // ang.denominator) & M64
            if 2 * (num % ang.denominator) >= ang.denominator:
                ticks = (ticks + 1) & M64
            is_gen = int((ang * 4) % 1 != 0)
            parsed.append((10, q, is_gen, ticks, cond))
        elif g == "BIT_INVERT": parsed.append((11, int(t[1][1:]), -1, -1, cond))
        elif g == "PUSH_CONDITION": parsed.append((12, cond, -1, -1, -1))
        elif g == "POP_CONDITION": parsed.append((13, -1, -1, -1, -1))
        else: raise ValueError(ln)
    return parsed


def unpack_bits(packed_u64, n):
    return np.unpackbits(packed_u64.view(np.uint8), bitorder="little")[:n]


def tper(m, nrot):
    if m <= 0:
        return 1e9
    return 0.56 * math.log2(nrot * (2.0 ** 64) / (math.pi * m)) + 5.3


def rot_teq(m, nrot):
    return nrot * tper(m, nrot) / 4.0


def solve_lp(err0, tol, bits, init_idx, full_certify=False, rounds=8):
    """Maximize margin m: |err0[x] + sum_k dv[k] * bits[k, x]| <= tol[x] - m.
    Returns (m, dv, res, idx, dual_w) where dual_w (length len(idx)) is signed optimal dual vector!
    Note: scipy highs ineqlin.marginals <= 0 for <= constraints:
      top n constraints:  +Bm dv + m <= tol - err0   (marginal u+ <= 0)
      bot n constraints:  -Bm dv + m <= tol + err0   (marginal u- <= 0)
      dual objective: max sum (u+ (tol - err0) + u- (tol + err0))
      stationarity w.r.t. m: sum(-u+ - u-) = 1.
      stationarity w.r.t. dv_k: sum((-u+ + u-) * bits[k]) = 0!
      So w = (-u+) - (-u-) = u- - u+ satisfies sum(|w|) = 1 and w . bits[k] == 0 for all k!!
      And adding a new column p with coeff theta increases m by |w . p| * dtheta!!
    """
    K = bits.shape[0]
    act = set(int(i) for i in init_idx)
    best_m = -1e30
    best_dv = None
    last_res = None
    last_idx = None
    last_w = None
    for rnd in range(rounds if full_certify else 1):
        idx = np.array(sorted(act), dtype=np.int64)
        Bm = bits[:, idx].T.astype(np.float64)
        n = len(idx)
        A = np.vstack([np.hstack([Bm, np.ones((n, 1))]), np.hstack([-Bm, np.ones((n, 1))])])
        b = np.concatenate([tol[idx] - err0[idx], tol[idx] + err0[idx]])
        cvec = np.zeros(K + 1)
        cvec[-1] = -1.0
        res = linprog(cvec, A_ub=A, b_ub=b, bounds=[(-2.0 ** 48, 2.0 ** 48)] * K + [(None, None)], method="highs")
        if res.status != 0:
            return -1e30, None, None, None, None
        last_res = res
        last_idx = idx
        marg_dual = res.ineqlin.marginals
        u_pos = -marg_dual[:n]
        u_neg = -marg_dual[n:]
        last_w = u_pos - u_neg
        if not full_certify:
            return float(res.x[-1]), np.round(res.x[:K]), res, idx, last_w
        dv = np.round(res.x[:K])
        err = err0.copy()
        for k in range(K):
            if dv[k]:
                err += dv[k] * bits[k]
        marg = tol - np.abs(err)
        mmin = float(marg.min())
        if mmin > best_m:
            best_m = mmin
            best_dv = dv.copy()
        viol = np.argsort(marg)[:10000]
        new = [int(i) for i in viol if int(i) not in act]
        if not new or marg[viol[0]] >= res.x[-1] - 4 * K:
            break
        act.update(new)
    return best_m, best_dv, last_res, last_idx, last_w


def solve_f2_subset(row_ints, y_bits):
    piv = {}
    for rm, rhs in zip(row_ints, y_bits):
        x = rm
        r = rhs
        while x:
            p = x.bit_length() - 1
            if p in piv:
                px, pr = piv[p]
                x ^= px
                r ^= pr
            else:
                piv[p] = (x, r)
                break
    mask = 0
    for p in sorted(piv.keys()):
        px, pr = piv[p]
        rest = (px & ~(1 << p)) & mask
        if pr ^ (rest.bit_count() & 1):
            mask |= (1 << p)
    return mask


def sim_working_set_cuts(parsed, xs_idx, cut_list):
    n = len(xs_idx)
    xs = (xs_idx + 1).astype(np.uint64)
    n_words = (n + 63) // 64
    pad = n_words * 64 - n
    xs_pad = np.concatenate([xs, np.zeros(pad, dtype=np.uint64)]) if pad else xs
    shifts = np.arange(64, dtype=np.uint64)
    xs_mat = xs_pad.reshape(n_words, 64)
    w = np.zeros((36, n_words), dtype=np.uint64)
    for bi in range(22):
        w[bi] = np.bitwise_or.reduce(((xs_mat >> np.uint64(bi)) & np.uint64(1)) << shifts, axis=1)
    ones = np.full(n_words, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    bv = defaultdict(int)
    cstack = []
    act = True
    cut_map = {op_i: ci for ci, op_i in enumerate(cut_list)}
    out = np.empty((len(cut_list), 36, n_words), dtype=np.uint64)
    stop = max(cut_list) + 1
    for idx in range(stop):
        if idx in cut_map:
            out[cut_map[idx]] = w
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
    return out


def eval_features_all313m(parsed, reqs):
    """Evaluate exact features on ALL 3,133,452 inputs.
    Each req is (cut_i, wire_mask, ccx_tap_tuple, flip) where:
      - ccx_tap_tuple is a sorted tuple of CCX op indices <= cut_i whose (a & b) are XORed into the accumulator
      - wire_mask is 36-bit mask of wires XORed at cut_i
      - flip in {0, 1} XORs constant 1
    """
    by_cut = defaultdict(list)
    by_tap = defaultdict(list)
    stop = 0
    for ri, (cut_i, mask, taps, flip) in enumerate(reqs):
        by_cut[cut_i].append((ri, mask, flip))
        stop = max(stop, cut_i + 1)
        for ti in taps:
            by_tap[ti].append(ri)
    out = np.empty((len(reqs), MAX_X), dtype=np.uint8)
    chunk_sz = 131072
    shifts = np.arange(64, dtype=np.uint64)
    has_taps = bool(by_tap)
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
        bv = defaultdict(int)
        cstack = []
        act = True
        acc_taps = {ri: np.zeros(n_words, dtype=np.uint64) for ri in range(len(reqs))} if has_taps else None
        for idx in range(stop):
            if idx in by_cut:
                for ri, mask, flip in by_cut[idx]:
                    acc = acc_taps[ri].copy() if has_taps else np.zeros(n_words, dtype=np.uint64)
                    if flip:
                        acc ^= ones
                    m = mask
                    while m:
                        lb = m & -m
                        acc ^= w[lb.bit_length() - 1]
                        m ^= lb
                    out[ri, s:e] = unpack_bits(acc, n)
            op, a, b, c_, cond = parsed[idx]
            if op == 12: cstack.append(bool(bv[a])); act = all(cstack); continue
            elif op == 13: cstack.pop(); act = all(cstack) if cstack else True; continue
            if not act or (cond >= 0 and not bv[cond]): continue
            if has_taps and idx in by_tap:
                prod = w[a] & w[b]
                for ri in by_tap[idx]:
                    acc_taps[ri] ^= prod
            if op == 0: w[a] ^= ones
            elif op == 1: w[b] ^= w[a]
            elif op == 2: tmp = w[a].copy(); w[a] = w[b]; w[b] = tmp
            elif op == 3: w[c_] ^= (w[a] & w[b])
            elif op == 4: diff = (w[b] ^ w[c_]) & w[a]; w[b] ^= diff; w[c_] ^= diff
            elif op == 5: w[a][:] = 0; bv[b] = 0
            elif op == 11: bv[a] ^= 1
    return out


def find_clean_windows(parsed, lo_op=6200, hi_op=11760, min_ccx=3):
    """Find idle clean-ancilla windows [t0..t1) in parsed ops where q_anc is |0> and untouched across >= min_ccx CCXs."""
    clean_since = {q: (0 if q >= 22 else None) for q in range(36)}
    ccx_count = 0
    ccx_at = [0]
    windows = []
    depth = 0
    for i, (op, a, b, c_, cond) in enumerate(parsed):
        if op == 12: depth += 1
        elif op == 13: depth -= 1
        if op in (3, 4, 8):
            ccx_count += 1
        ccx_at.append(ccx_count)
        if op == 5:  # HMR a
            if clean_since[a] is None and depth == 0 and cond < 0:
                clean_since[a] = i + 1
        elif op == 2:  # SWAP a b
            for q in (a, b):
                if clean_since[q] is not None and lo_op <= i <= hi_op:
                    t0 = max(clean_since[q], lo_op)
                    dccx = ccx_count - ccx_at[t0]
                    if dccx >= min_ccx:
                        windows.append((dccx, t0, i, q))
                clean_since[q] = None
        elif op in (0, 1, 3):  # X a, CX a b, CCX a b c_
            tgt = a if op == 0 else (b if op == 1 else c_)
            if clean_since[tgt] is not None and lo_op <= i <= hi_op:
                t0 = max(clean_since[tgt], lo_op)
                dccx = ccx_count - ccx_at[t0]
                if dccx >= min_ccx:
                    windows.append((dccx, t0, i, tgt))
            clean_since[tgt] = None
        elif op == 4:  # CSWAP a b c_
            for q in (b, c_):
                if clean_since[q] is not None and lo_op <= i <= hi_op:
                    t0 = max(clean_since[q], lo_op)
                    dccx = ccx_count - ccx_at[t0]
                    if dccx >= min_ccx:
                        windows.append((dccx, t0, i, q))
                clean_since[q] = None
    windows.sort(key=lambda x: -x[0])
    return windows


def check_recoverable_ccx_taps(parsed, t0, t1, q_anc):
    """Inside clean-ancilla window [t0..t1), find all unconditional CCX a b tgt (tgt != q_anc)
    such that BOTH a and b remain exact GF(2) affine combinations of the 36 wires at t1!
    (If so, XORing a&b into q_anc via CX tgt q_anc; CCX; CX tgt q_anc and erasing q_anc via HMR at t1
    has 100% pure Clifford Z/CZ repair = 0 Toffolis!)
    We track affine state backwards from t1 -> t0 (only through linear gates; a CCX/CSWAP/HMR breaks recoverability
    only for its target wire, NOT for untouched wires!).
    Actually forward symbolic GF(2) tracking using unique nonlinear token IDs for every CCX/CSWAP/HMR target:
      Wait: if wire w is overwritten by CCX/CSWAP/HMR at time s, assign a fresh token ID to w;
      at time t1, check whether the token-vector of `a` (at time j) and `b` (at time j) lie in the GF(2) linear span
      of the 36 token-vectors at time t1 (plus constant 1)!
    That is 100% EXACT!
    """
    # Represent each wire as an int bitmask over {const=bit0, init_q0..q35=bits 1..36, fresh_nl_tokens=bits 37..}
    st = [1 << (1 + q) for q in range(36)]
    next_tok = 37
    ccx_records = []  # (op_i, expr_a, expr_b, a, b, tgt)
    depth = 0
    for i in range(t0, t1):
        op, a, b, c_, cond = parsed[i]
        if op == 12: depth += 1; continue
        elif op == 13: depth -= 1; continue
        if depth > 0 or cond >= 0:
            # conservative: if conditional state op hits a wire, mark fresh token
            if op in (0, 1, 3):
                tgt = a if op == 0 else (b if op == 1 else c_)
                st[tgt] = 1 << next_tok; next_tok += 1
            elif op in (2, 4):
                st[a] = 1 << next_tok; next_tok += 1
                st[b] = 1 << next_tok; next_tok += 1
                if op == 4: st[c_] = 1 << next_tok; next_tok += 1
            continue
        if op == 0: st[a] ^= 1
        elif op == 1: st[b] ^= st[a]
        elif op == 2: st[a], st[b] = st[b], st[a]
        elif op == 3:
            if c_ != q_anc and a != q_anc and b != q_anc:
                ccx_records.append((i, st[a], st[b], a, b, c_))
            st[c_] = st[c_] ^ (1 << next_tok); next_tok += 1
        elif op == 4:
            st[b] = 1 << next_tok; next_tok += 1
            st[c_] = 1 << next_tok; next_tok += 1
        elif op == 5:
            st[a] = 0
    # Build GF(2) basis of {const=1} U {st[q] for q != q_anc at t1}
    piv = {}
    def insert_basis(v):
        x = v
        while x:
            p = x.bit_length() - 1
            if p in piv:
                x ^= piv[p]
            else:
                piv[p] = x
                break
    insert_basis(1)
    for q in range(36):
        if q != q_anc:
            insert_basis(st[q])
    def in_span(v):
        x = v
        while x:
            p = x.bit_length() - 1
            if p in piv:
                x ^= piv[p]
            else:
                return False
        return True
    rec = [op_i for (op_i, ea, eb, a, b, tgt) in ccx_records if in_span(ea) and in_span(eb)]
    return rec


def main():
    comp_dir, sub_zip = locate_assets()
    sys.path.insert(0, str(comp_dir / "kickmix"))
    import kickmix as km

    with ZipFile(sub_zip) as zf:
        Path("/tmp/c04bf1d0.kmb").write_bytes(zf.read("invsqrt.kmb"))
    c = km.Circuit.from_file("/tmp/c04bf1d0.kmb")
    lines = str(c).splitlines()
    parsed = parse_fast(lines)
    log(f"Loaded c04bf1d0: Q={c.num_qubits}, ops={len(parsed)}")

    gen_ops = [(i, a, c_) for i, (op, a, b, c_, cond) in enumerate(parsed) if op == 10 and b == 1]
    assert len(gen_ops) == 33
    gen_ticks = [c_ - (1 << 64) if c_ >= (1 << 63) else c_ for _, _, c_ in gen_ops]

    # Exact target & tol
    t_ref = time.time()
    target = np.empty(MAX_X, dtype=np.uint64)
    tol = np.empty(MAX_X, dtype=np.uint64)
    c130 = 1 << 130
    c63 = 1 << 63
    for x in range(1, MAX_X + 1):
        r = math.isqrt(c130 // x)
        target[x - 1] = ((r + 1) >> 1) & M64
        v = r >> 25
        tol[x - 1] = v if v < c63 else c63
    log(f"Target & tol ready in {time.time()-t_ref:.1f}s")

    # Full 3.13M baseline simulation once
    t_sim = time.time()
    err0 = np.empty(MAX_X, dtype=np.int64)
    gen_bits = np.empty((33, MAX_X), dtype=np.uint8)
    chunk_sz = 131072
    shifts = np.arange(64, dtype=np.uint64)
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
        bv = defaultdict(int)
        cstack = []
        act = True
        phase_half = np.zeros(n_words, dtype=np.uint64)
        zp_list = []
        for idx, (op, a, b, c_, cond) in enumerate(parsed):
            if op == 12: cstack.append(bool(bv[a])); act = all(cstack); continue
            elif op == 13: cstack.pop(); act = all(cstack) if cstack else True; continue
            if not act or (cond >= 0 and not bv[cond]): continue
            if op == 0: w[a] ^= ones
            elif op == 1: w[b] ^= w[a]
            elif op == 2: tmp = w[a].copy(); w[a] = w[b]; w[b] = tmp
            elif op == 3: w[c_] ^= (w[a] & w[b])
            elif op == 4: diff = (w[b] ^ w[c_]) & w[a]; w[b] ^= diff; w[c_] ^= diff
            elif op == 5: w[a][:] = 0; bv[b] = 0
            elif op == 6: phase_half ^= w[a]
            elif op == 7: phase_half ^= (w[a] & w[b])
            elif op == 8: phase_half ^= (w[a] & w[b] & w[c_])
            elif op == 9: phase_half ^= ones
            elif op == 10: zp_list.append((b, c_, w[a].copy()))
            elif op == 11: bv[a] ^= 1
        total_ph = unpack_bits(phase_half, n).astype(np.uint64) * np.uint64(1 << 63)
        gi = 0
        for is_gen, ticks, pk in zp_list:
            ub = unpack_bits(pk, n)
            if ticks:
                total_ph += ub.astype(np.uint64) * np.uint64(ticks)
            if is_gen:
                gen_bits[gi, s:e] = ub
                gi += 1
        err0[s:e] = (total_ph - target[s:e]).view(np.int64)

    tol_f = tol.astype(np.float64)
    err0_f = err0.astype(np.float64)
    marg0 = tol_f - np.abs(err0_f)
    base_m = float(marg0.min())
    base_rot_teq = rot_teq(base_m, 33)
    log(f"Full 3.13M sim done in {time.time()-t_sim:.1f}s! base_m={base_m:,.0f}, rot_Teq={base_rot_teq:.4f}")

    # =========================================================================
    # PART 0: Exact 33-rot Optimal LP + Active Set S* + Rank + ALL 33 drops + ALL 33 X-flips
    # =========================================================================
    rng = np.random.default_rng(20261201)
    top_init = np.argsort(marg0)[:3000]
    rand_init = rng.choice(MAX_X, size=1096, replace=False)
    seed_idx = np.unique(np.concatenate([top_init, rand_init]))

    # Certify exact 33-rot LP over ALL 3,133,452 inputs!
    m33_full, dv33_full, _, idx33, w33_all = solve_lp(err0_f, tol_f, gen_bits, seed_idx, full_certify=True, rounds=8)
    nz_s = np.where(np.abs(w33_all) > 1e-12)[0]
    S_star = idx33[nz_s]
    w33_star = w33_all[nz_s]
    log(f"=== PART 0: 33-rot Full LP: m33_full={m33_full:,.1f} (vs base {base_m:,.1f}), |S*|={len(S_star)}, sum(|w33|)={np.abs(w33_star).sum():.6f} ===")
    order_s = np.argsort(-np.abs(w33_star))
    for r in order_s[:15]:
        xi = int(S_star[r]) + 1
        log(f"  S* x={xi:7d} (e_shift~{10 - ((xi.bit_length()-1)//2):2d}): w33={w33_star[r]:+.6f}  tol={tol_f[xi-1]:14,.0f}  err0={err0_f[xi-1]:+14,.0f}")

    # Check real rank of gen_bits and [1, gen_bits] on a 50k sample + S_star
    samp = np.unique(np.concatenate([S_star, rng.choice(MAX_X, size=10000, replace=False)]))
    M33 = gen_bits[:, samp].T.astype(np.float64)
    M34 = np.hstack([np.ones((len(samp), 1)), M33])
    r33 = int(np.linalg.matrix_rank(M33))
    r34 = int(np.linalg.matrix_rank(M34))
    log(f"Real rank(gen_bits)={r33}/33, rank([1, gen_bits])={r34}/34")
    # Check orthogonality of w33_star to gen_bits
    max_orth = float(np.max(np.abs(gen_bits[:, S_star].astype(np.float64) @ w33_star)))
    w33_sum = float(w33_star.sum())
    log(f"Dual sanity: max|w33 . f_k| = {max_orth:.2e}, w33 . 1 = {w33_sum:+.6f}")

    # Build Working Set W (4096 rows: ALL S* + top 2500 tightest + stratified random)
    W_idx = np.unique(np.concatenate([S_star, np.argsort(marg0)[:2500], rng.choice(MAX_X, size=1600, replace=False)]))
    if len(W_idx) > 4096:
        # keep all S_star + tightest
        must = set(S_star.tolist())
        rest = [int(i) for i in W_idx if int(i) not in must]
        W_idx = np.array(sorted(list(must) + rest[:4096 - len(must)]), dtype=np.int64)
    NW = len(W_idx)
    err0_W = err0_f[W_idx]
    tol_W = tol_f[W_idx]
    F_W = gen_bits[:, W_idx]
    # Re-solve 33-rot LP on W to get exact dual w33_W aligned with W_idx
    m33_W, dv33_W, _, _, w33_W = solve_lp(err0_f, tol_f, gen_bits, W_idx, full_certify=False)
    log(f"Working set |W|={NW}, m33_W={m33_W:,.1f}, active_in_W={int((np.abs(w33_W)>1e-12).sum())}")

    # Test ALL 33 drops (33 -> 32) AND ALL 33 X-flips (f_k -> 1 - f_k)!
    m32_list = []
    w32_dict = {}
    xflip_best = []
    for k in range(33):
        err_drop = err0_f - gen_ticks[k] * gen_bits[k].astype(np.float64)
        keep = [j for j in range(33) if j != k]
        m32, dv32, _, _, w32 = solve_lp(err_drop, tol_f, gen_bits[keep], W_idx, full_certify=False)
        m32_list.append((m32, k))
        w32_dict[k] = (m32, dv32, w32, err_drop)
        # Also test X-flip on k (f_k -> 1 - f_k)
        bits_xf = gen_bits.copy()
        bits_xf[k] = 1 - gen_bits[k]
        # Note: replacing theta_k * f_k by theta_k' * (1 - f_k) => err_base = err_drop, feature = 1 - f_k
        m_xf, dv_xf, _, _, _ = solve_lp(err_drop, tol_f, bits_xf, W_idx, full_certify=False)
        if m_xf > m33_W + 1e4:
            xflip_best.append((m_xf, k))

    m32_list.sort(reverse=True)
    log("=== ALL-33 Drop Test (33->32, top 10 highest m32_W) ===")
    for m32, k in m32_list[:10]:
        log(f"  drop k={k:2d} (op {gen_ops[k][0]:5d}, |t|={abs(gen_ticks[k]):15,d}): m32_W={m32:+14,.1f}")
        if m32 > 0:
            # IMMEDIATELY certify on ALL 3.13M!
            err_drop = w32_dict[k][3]
            keep = [j for j in range(33) if j != k]
            mf, dvf, _, _, _ = solve_lp(err_drop, tol_f, gen_bits[keep], W_idx, full_certify=True)
            log(f"    >>> [3.13M 33->32 CHECK] k={k}: m_full={mf:,.1f}, rot_Teq={rot_teq(mf, 32):.4f} (base {base_rot_teq:.4f})!")
    if xflip_best:
        xflip_best.sort(reverse=True)
        log(f"=== X-FLIP WINNERS ON W: {xflip_best[:10]} ===")
        for m_xf, k in xflip_best[:5]:
            err_drop = w32_dict[k][3]
            bits_xf = gen_bits.copy()
            bits_xf[k] = 1 - gen_bits[k]
            mf, dvf, _, _, _ = solve_lp(err_drop, tol_f, bits_xf, W_idx, full_certify=True)
            dT = rot_teq(mf, 33) - base_rot_teq
            log(f"    >>> [3.13M X-FLIP] k={k}: m_full={mf:,.1f} ({mf/base_m:.4f}x), dT_rot={dT:+.4f}, dCost={36*dT:+.2f}")
    else:
        log("ALL-33 X-flip test: 0 improvements on W.")

    winners = []

    def certify_swap(tag, k_drop, cut_op, wire_mask, ccx_taps, flip, dT_ccx=0.0):
        feat_all = eval_features_all313m(parsed, [(cut_op, wire_mask, ccx_taps, flip)])[0]
        err_drop = w32_dict[k_drop][3]
        bits_new = gen_bits.copy()
        bits_new[k_drop] = feat_all
        mf, dvf, _, _, _ = solve_lp(err_drop, tol_f, bits_new, W_idx, full_certify=True, rounds=8)
        dT_rot = rot_teq(mf, 33) - base_rot_teq
        dCost = 36.0 * (dT_rot + dT_ccx)
        wires = [q for q in range(36) if (wire_mask >> q) & 1]
        log(f"    >>> [3.13M {tag}] k={k_drop} cut={cut_op} wires={wires} taps={list(ccx_taps)} flip={flip} | m_full={mf:,.0f} ({mf/base_m:.4f}x) | dT_rot={dT_rot:+.4f}, dT_ccx={dT_ccx:+.1f} => dCost={dCost:+.2f}!!")
        if dCost < -0.5:
            winners.append({
                "tag": tag, "mode": "SWAP", "k_drop": int(k_drop), "cut_op": int(cut_op),
                "wires": wires, "wire_mask": int(wire_mask), "ccx_taps": list(ccx_taps),
                "flip": int(flip), "m_full": float(mf), "ratio": float(mf / base_m),
                "dT_rot": float(dT_rot), "dT_ccx": float(dT_ccx), "dCost": float(dCost),
                "dv_full": [int(v) for v in dvf],
            })
        return mf, dCost

    def certify_add34(tag, cut_op, wire_mask, ccx_taps, flip):
        feat_all = eval_features_all313m(parsed, [(cut_op, wire_mask, ccx_taps, flip)])[0]
        bits_34 = np.vstack([gen_bits, feat_all[None, :]])
        mf, dvf, _, _, _ = solve_lp(err0_f, tol_f, bits_34, W_idx, full_certify=True, rounds=8)
        dT_rot = rot_teq(mf, 34) - base_rot_teq
        dCost = 36.0 * dT_rot
        wires = [q for q in range(36) if (wire_mask >> q) & 1]
        log(f"    >>> [3.13M {tag} ADD34] cut={cut_op} wires={wires} taps={list(ccx_taps)} flip={flip} | m_full={mf:,.0f} ({mf/base_m:.4f}x) | dT_rot={dT_rot:+.4f} => dCost={dCost:+.2f}!!")
        if dCost < -0.5:
            winners.append({
                "tag": tag, "mode": "ADD34", "k_drop": -1, "cut_op": int(cut_op),
                "wires": wires, "wire_mask": int(wire_mask), "ccx_taps": list(ccx_taps),
                "flip": int(flip), "m_full": float(mf), "ratio": float(mf / base_m),
                "dT_rot": float(dT_rot), "dT_ccx": 0.0, "dCost": float(dCost),
                "dv_full": [int(v) for v in dvf],
            })
        return mf, dCost

    # Helper: unpack (36, n_words) -> (36, NW) uint8
    def unpack_cut(packed_36):
        out = np.empty((36, NW), dtype=np.uint8)
        for q in range(36):
            out[q] = unpack_bits(packed_36[q], NW)
        return out

    # Helper: dual-guided parity search over a binary feature matrix B_u8 (M, NW)
    # Scores ALL single features, ALL pairs (1 BLAS call!), AND dual-guided RANSAC-F2 on active rows!
    def search_basis_dual(B_u8, w_primary, w_filter, rng_loc, n_ransac=24, forbid_col=-1, base_col=None):
        """Find combinations `p` (mask over M cols, optionally XORed with base_col) maximizing
        |w_primary . p| subject to |w_filter . p| > 1e-5 (when w_filter is not None).
        Returns list of (score, d_filter, mask_int, p_vec) sorted descending.
        """
        M = B_u8.shape[0]
        nz_p = np.where(np.abs(w_primary) > 1e-12)[0]
        nz_f = np.where(np.abs(w_filter) > 1e-12)[0] if w_filter is not None else nz_p
        act_rows = np.unique(np.concatenate([nz_p, nz_f]))
        wp = w_primary[act_rows].astype(np.float64)
        wf = w_filter[act_rows].astype(np.float64) if w_filter is not None else wp
        Ba = B_u8[:, act_rows].astype(np.float64)  # (M, nA)
        # Note: if base_col is provided (in-place CX conjugation: p = base_col ^ xor_mask),
        # then 2*(base_col ^ xor_mask) - 1 = -(2*base_col - 1) * (2*xor_mask - 1)
        # Wait: simpler! Just work with +/-1 sign: s_base = (1 - 2*base_col[act_rows]) so
        # (base_col ^ v) = (1 - s_base*(1 - 2*v))/2 => w . (base_col ^ v) = const + (-0.5) * (w*s_base) . (1 - 2*v)!
        if base_col is not None:
            sb = 1.0 - 2.0 * base_col[act_rows].astype(np.float64)
            wp_eff = wp * sb
            wf_eff = wf * sb
        else:
            wp_eff = wp
            wf_eff = wf
        # Map {0,1} -> {+1, -1}: Z = 1 - 2*Ba -> Z[i]*Z[j] == 1 - 2*(Ba[i]^Ba[j])!!
        # And wp_eff . (1 - 2*v)/2 = 0.5 * sum(wp_eff) - wp_eff . v -> wait: |wp_eff . v| vs |wp_eff . (1-2v)|:
        # Since w33 . 1 may be nonzero, compute EXACT dot with v = (1 - Z)/2!
        # v_i = Ba[i], v_{ij} = (1 - Z[i]*Z[j])/2
        sum_wp = float(wp_eff.sum())
        sum_wf = float(wf_eff.sum())
        Z = 1.0 - 2.0 * Ba  # (M, nA)
        # Single cols:
        d1_p = 0.5 * (sum_wp - (Z @ wp_eff))
        d1_f = 0.5 * (sum_wf - (Z @ wf_eff))
        # Pairs (exact BLAS!):
        d2_p = 0.5 * (sum_wp - (Z * wp_eff[None, :]) @ Z.T)
        d2_f = 0.5 * (sum_wf - (Z * wf_eff[None, :]) @ Z.T)

        cand_masks = set()
        # Top single cols with |d_f| > 1e-5
        for i in range(M):
            if i == forbid_col: continue
            if abs(d1_f[i]) > 1e-5:
                cand_masks.add(1 << i)
        # Top 20 pairs by |d2_p| subject to |d2_f| > 1e-5, AND top 10 pairs by |d2_f|
        valid2 = (np.abs(d2_f) > 1e-5)
        np.fill_diagonal(valid2, False)
        if forbid_col >= 0:
            valid2[forbid_col, :] = False
            valid2[:, forbid_col] = False
        sc_p = np.where(valid2, np.abs(d2_p), -1.0)
        sc_f = np.where(valid2, np.abs(d2_f), -1.0)
        for arr, ktop in ((sc_p, 16), (sc_f, 12)):
            flat = np.argpartition(arr.ravel(), -min(ktop, arr.size))[-min(ktop, arr.size):]
            for idx_f in flat:
                if arr.ravel()[idx_f] > 0:
                    i, j = divmod(int(idx_f), M)
                    if i < j:
                        cand_masks.add((1 << i) | (1 << j))

        # Dual-guided RANSAC-F2 on active rows (targets exact signs of wp_eff and wf_eff!)
        # Note: only useful if M <= 62 (int bitmask)
        if M <= 62 and len(act_rows) >= 8:
            row_ints = [0] * len(act_rows)
            for c_i in range(M):
                if c_i == forbid_col: continue
                bit = 1 << c_i
                rc = B_u8[c_i, act_rows]
                for r_j in range(len(act_rows)):
                    if rc[r_j]:
                        row_ints[r_j] |= bit
            # Target signs: want p=1 where w > 0, p=0 where w < 0
            for vec in (wp_eff, wf_eff):
                nz = np.where(np.abs(vec) > 1e-9)[0]
                if len(nz) < 6: continue
                # sort by descending |vec|
                ord_nz = nz[np.argsort(-np.abs(vec[nz]))]
                y_tgt = (vec > 0).astype(np.int32)
                # Deterministic solve on top min(M-2, len(ord_nz)) rows
                k_det = min(len(ord_nz), max(6, M - 4))
                for fl in (0, 1):
                    mk = solve_f2_subset([row_ints[j] for j in ord_nz[:k_det]],
                                         [int(y_tgt[j]) ^ fl for j in ord_nz[:k_det]])
                    if mk: cand_masks.add(mk)
                # Weighted random subsets of active rows
                probs = np.abs(vec[ord_nz])
                probs = probs / probs.sum()
                for t in range(n_ransac // 2):
                    ksz = min(len(ord_nz), rng_loc.integers(max(6, min(14, len(ord_nz))), min(len(ord_nz), M) + 1))
                    sub = rng_loc.choice(ord_nz, size=ksz, replace=False, p=probs)
                    fl = t & 1
                    mk = solve_f2_subset([row_ints[j] for j in sub], [int(y_tgt[j]) ^ fl for j in sub])
                    if mk: cand_masks.add(mk)

        # Score all cand_masks cleanly on act_rows
        scored = []
        for mk in cand_masks:
            if forbid_col >= 0 and ((mk >> forbid_col) & 1):
                continue
            p_a = np.zeros(len(act_rows), dtype=np.uint8)
            m = mk
            while m:
                lb = m & -m
                p_a ^= B_u8[lb.bit_length() - 1, act_rows]
                m ^= lb
            if base_col is not None:
                p_a ^= base_col[act_rows]
            dp = abs(float(np.dot(wp, p_a)))
            df = abs(float(np.dot(wf, p_a)))
            if w_filter is not None and df <= 1e-5:
                continue
            scored.append((dp, df, mk))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        return scored

    def eval_mask_W(B_u8, mk, base_col=None):
        p = np.zeros(NW, dtype=np.uint8) if base_col is None else base_col.copy()
        m = mk
        while m:
            lb = m & -m
            p ^= B_u8[lb.bit_length() - 1]
            m ^= lb
        return p

    # =========================================================================
    # ATTACK 1: ALL-33 In-Place 0-Toffoli CX Conjugation (f_k -> f_k ^ p at op(rot[k]))
    # =========================================================================
    log("\n=== ATTACK 1: ALL-33 In-Place 0-Toffoli CX Conjugation (0 CCX, 0 ancillas, 0 HMR) ===")
    rot_cut_list = [op_i for (op_i, _, _) in gen_ops]
    Q_rot_packed = sim_working_set_cuts(parsed, W_idx, rot_cut_list)
    atk1_hits = []
    for k in range(33):
        op_k, q_k, _ = gen_ops[k]
        W_u8 = unpack_cut(Q_rot_packed[k])
        # Verify W_u8[q_k] == F_W[k]
        assert np.array_equal(W_u8[q_k], F_W[k]), f"Mismatch at k={k}"
        m32_k, _, w32_k, err_drop = w32_dict[k]
        scored = search_basis_dual(W_u8, w32_k, w33_W, rng, n_ransac=30, forbid_col=q_k, base_col=F_W[k])
        # Also score directly by |w33_W . (f_k ^ p)|
        scored_f = sorted(scored, key=lambda x: -x[1])
        test_mks = []
        seen = set()
        for lst in (scored[:6], scored_f[:4]):
            for dp, df, mk in lst:
                if mk not in seen:
                    seen.add(mk)
                    test_mks.append((dp, df, mk))
        best_k_m = m33_W
        best_k_info = None
        for dp, df, mk in test_mks:
            pW = eval_mask_W(W_u8, mk, base_col=F_W[k])
            for fl in (0, 1):
                pv = (1 - pW) if fl else pW
                bits_tmp = F_W.copy()
                bits_tmp[k] = pv
                # Use full err_drop_W
                m_try, _, _, _, _ = solve_lp(err_drop, tol_f, np.zeros((33, MAX_X), dtype=np.uint8) if False else None, W_idx) if False else (0, 0, 0, 0, 0)
                # Fast direct LP on W_idx only!
                Bm = bits_tmp.T.astype(np.float64)
                A = np.vstack([np.hstack([Bm, np.ones((NW, 1))]), np.hstack([-Bm, np.ones((NW, 1))])])
                edW = err_drop[W_idx]
                b = np.concatenate([tol_W - edW, tol_W + edW])
                cvec = np.zeros(34); cvec[-1] = -1.0
                res = linprog(cvec, A_ub=A, b_ub=b, bounds=[(-2.0**48, 2.0**48)]*33 + [(None, None)], method="highs")
                if res.status == 0 and res.x[-1] > best_k_m + 5000:
                    best_k_m = float(res.x[-1])
                    best_k_info = (best_k_m, mk | (1 << q_k), fl, dp, df)
        if best_k_info is not None:
            bm, full_mk, fl, dp, df = best_k_info
            log(f"  [ATK1 HIT on W] k={k:2d} op={op_k}: m_W={bm:,.0f} ({bm/m33_W:.4f}x) mask={hex(full_mk)} wt={full_mk.bit_count()} fl={fl}")
            atk1_hits.append((bm, k, op_k, full_mk, fl))
    atk1_hits.sort(reverse=True)
    log(f"Attack 1 found {len(atk1_hits)} W-improvements across all 33 rotations!")
    for bm, k, op_k, full_mk, fl in atk1_hits[:8]:
        certify_swap("ATK1_INPLACE", k, op_k, full_mk, (), fl, dT_ccx=0.0)

    # =========================================================================
    # ATTACK 2: Dual-Guided Global s02-style CX Parity SWAP-k across ALL 552 cuts
    # =========================================================================
    log("\n=== ATTACK 2: Dual-Guided Global s02 CX Parity SWAP-k across [0..11675) ===")
    det_cuts = []
    depth = 0
    ccx_seen = 0
    for idx in range(11675):
        op, a, b, c_, cond = parsed[idx]
        if op == 12: depth += 1; continue
        elif op == 13: depth -= 1; continue
        if depth == 0 and cond < 0 and op in (3, 4):
            nxt = idx + 1
            if not (9520 <= nxt <= 9640):
                ccx_seen += 1
                if nxt >= 6400 or (ccx_seen % 2 == 0):
                    det_cuts.append(nxt)
    for opi, _, _ in gen_ops:
        if opi not in det_cuts:
            det_cuts.append(opi)
    det_cuts = sorted(set(det_cuts))
    log(f"Snapshotting {len(det_cuts)} deterministic nonlinear cuts on |W|={NW}...")
    t_snap = time.time()
    Q_cuts = sim_working_set_cuts(parsed, W_idx, det_cuts)
    log(f"Snapshotted {len(det_cuts)} cuts in {time.time()-t_snap:.2f}s!")

    # Pre-unpack cuts into uint8? 552 * 36 * 4096 = 81 MB — fits easily in RAM and makes everything 10x faster!
    U8_cuts = np.empty((len(det_cuts), 36, NW), dtype=np.uint8)
    for ci in range(len(det_cuts)):
        U8_cuts[ci] = unpack_cut(Q_cuts[ci])

    # STRICT forbidden ranges for 1-CCX dedicated rotations so we NEVER read the deleted CCX wire!
    # Check exact line ranges:
    #   k=17 (op_k): block is [op_k - 5 .. op_k + 6]
    #   k=11 (op_k): block is [op_k - 5 .. op_k + 6]
    #   k=1  (op_k): block is [op_k - 5 .. op_k + 6]
    ccx_del_ks = {17: (gen_ops[17][0] - 6, gen_ops[17][0] + 6),
                  11: (gen_ops[11][0] - 6, gen_ops[11][0] + 6),
                  1:  (gen_ops[1][0]  - 6, gen_ops[1][0]  + 6)}

    target_ks = [16, 27, 10, 0, 17, 28, 11, 1]
    for k in target_ks:
        tk = time.time()
        m32_k, _, w32_k, err_drop = w32_dict[k]
        dT_ccx = -1.0 if k in ccx_del_ks else 0.0
        forb_lo, forb_hi = ccx_del_ks.get(k, (-1, -1))
        # Reference dual score of original feature f_k on w32_k
        orig_d32 = abs(float(np.dot(w32_k, F_W[k])))
        pool = []
        for ci, cut_op in enumerate(det_cuts):
            if forb_lo <= cut_op <= forb_hi:
                continue
            W_u8 = U8_cuts[ci]
            # For 1-CCX delete, we want ANY feature that replaces f_k even if |w33 . p| == 0!
            wf = None if dT_ccx < 0 else w33_W
            scored = search_basis_dual(W_u8, w32_k, wf, rng, n_ransac=16)
            for dp, df, mk in scored[:2]:
                pool.append((dp, df, ci, cut_op, mk))
        # Deduplicate by (dp_round, df_round) and pick top 18 by dp + top 10 by df
        pool_p = sorted(pool, key=lambda x: (-x[0], -x[1]))
        pool_f = sorted(pool, key=lambda x: (-x[1], -x[0]))
        chosen = []
        seen_sig = set()
        for lst, lim in ((pool_p, 18), (pool_f, 10)):
            cnt = 0
            for item in lst:
                dp, df, ci, cut_op, mk = item
                sig = (round(dp, 5), round(df, 5), cut_op // 10)
                if sig in seen_sig: continue
                seen_sig.add(sig)
                chosen.append(item)
                cnt += 1
                if cnt >= lim: break

        edW = err_drop[W_idx]
        lp_hits = []
        for dp, df, ci, cut_op, mk in chosen:
            pW = eval_mask_W(U8_cuts[ci], mk)
            for fl in (0, 1):
                pv = (1 - pW) if fl else pW
                bits_tmp = F_W.copy()
                bits_tmp[k] = pv
                Bm = bits_tmp.T.astype(np.float64)
                A = np.vstack([np.hstack([Bm, np.ones((NW, 1))]), np.hstack([-Bm, np.ones((NW, 1))])])
                b = np.concatenate([tol_W - edW, tol_W + edW])
                cvec = np.zeros(34); cvec[-1] = -1.0
                res = linprog(cvec, A_ub=A, b_ub=b, bounds=[(-2.0**48, 2.0**48)]*33 + [(None, None)], method="highs")
                if res.status == 0:
                    mw = float(res.x[-1])
                    dCost_est = 36.0 * ((rot_teq(mw, 33) - base_rot_teq) + dT_ccx)
                    lp_hits.append((dCost_est, mw, cut_op, mk, fl, dp, df))
        lp_hits.sort(key=lambda x: x[0])
        top_str = [(round(h[0], 2), round(h[1]/1e6, 2), h[2], h[3].bit_count(), h[4]) for h in lp_hits[:5]]
        log(f"  ATK2 k={k:2d} (dT_ccx={dT_ccx:+.1f}, orig_d32={orig_d32:.4f}): top5 (dCost, m_M, cut, wt, fl)={top_str} ({time.time()-tk:.1f}s)")
        for dCost_est, mw, cut_op, mk, fl, dp, df in lp_hits[:4]:
            if dCost_est < -0.5 or mw > m33_W + 20000:
                certify_swap("ATK2_S02_SWAP", k, cut_op, mk, (), fl, dT_ccx=dT_ccx)

    # =========================================================================
    # ATTACK 3: s08-style 0-Toffoli Multi-Time CX Quadratic Accumulators!
    # =========================================================================
    log("\n=== ATTACK 3: s08-style 0-Toffoli Multi-Time CX Quadratic Accumulators in [6200..11760) ===")
    clean_wins = find_clean_windows(parsed, lo_op=6200, hi_op=11760, min_ccx=3)
    log(f"Found {len(clean_wins)} clean-ancilla windows with >=3 CCXs in [6200..11760)")
    # Keep top 16 windows (prioritizing Phaser [10200..11760) + largest FwdDiv2 windows)
    phaser_wins = [w for w in clean_wins if w[2] >= 10200]
    other_wins = [w for w in clean_wins if w[2] < 10200][:8]
    sel_wins = (phaser_wins + other_wins)[:18]

    # Pre-snapshot t1 cuts for sel_wins AND simulate all recoverable CCX products on W_idx!
    win_data = []
    all_t1 = sorted(set(w[2] for w in sel_wins))
    Q_t1_packed = sim_working_set_cuts(parsed, W_idx, all_t1)
    t1_map = {t1: unpack_cut(Q_t1_packed[i]) for i, t1 in enumerate(all_t1)}

    # Collect all recoverable CCX ops across sel_wins
    all_rec_ccx = set()
    for dccx, t0, t1, q_anc in sel_wins:
        recs = check_recoverable_ccx_taps(parsed, t0, t1, q_anc)
        if recs:
            win_data.append((dccx, t0, t1, q_anc, recs))
            all_rec_ccx.update(recs)
            log(f"  Window q{q_anc:2d} [{t0:5d}..{t1:5d}): {len(recs)}/{dccx} recoverable 0-T CCX taps!")

    if all_rec_ccx:
        # Simulate (w[a] & w[b]) on W_idx at every recoverable CCX op in ONE pass!
        rec_sorted = sorted(all_rec_ccx)
        rec_set = set(rec_sorted)
        G_W = {}
        n = NW
        xs = (W_idx + 1).astype(np.uint64)
        n_words = (n + 63) // 64
        pad = n_words * 64 - n
        xs_pad = np.concatenate([xs, np.zeros(pad, dtype=np.uint64)]) if pad else xs
        xs_mat = xs_pad.reshape(n_words, 64)
        w = np.zeros((36, n_words), dtype=np.uint64)
        for bi in range(22):
            w[bi] = np.bitwise_or.reduce(((xs_mat >> np.uint64(bi)) & np.uint64(1)) << shifts, axis=1)
        ones = np.full(n_words, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
        bv = defaultdict(int)
        cstack = []
        act = True
        for idx in range(max(rec_sorted) + 1):
            op, a, b, c_, cond = parsed[idx]
            if op == 12: cstack.append(bool(bv[a])); act = all(cstack); continue
            elif op == 13: cstack.pop(); act = all(cstack) if cstack else True; continue
            if not act or (cond >= 0 and not bv[cond]): continue
            if idx in rec_set:
                G_W[idx] = unpack_bits(w[a] & w[b], NW)
            if op == 0: w[a] ^= ones
            elif op == 1: w[b] ^= w[a]
            elif op == 2: tmp = w[a].copy(); w[a] = w[b]; w[b] = tmp
            elif op == 3: w[c_] ^= (w[a] & w[b])
            elif op == 4: diff = (w[b] ^ w[c_]) & w[a]; w[b] ^= diff; w[c_] ^= diff
            elif op == 5: w[a][:] = 0; bv[b] = 0
            elif op == 11: bv[a] ^= 1

        # Search each clean window's combined (36 linear wires + recoverable quadratic CCX taps) basis!
        add34_s08_pool = []
        swap_s08_pools = {k: [] for k in [16, 27, 10, 0]}
        for dccx, t0, t1, q_anc, recs in win_data:
            # Cap recs to at most 26 so total cols <= 62 (fits uint64 mask!)
            recs_use = recs[:26]
            B_lin = t1_map[t1]  # (36, NW)
            B_quad = np.vstack([G_W[ti][None, :] for ti in recs_use])  # (R, NW)
            B_all = np.vstack([B_lin, B_quad])  # (36+R, NW)
            # Search ADD34 (w33_W)
            sc34 = search_basis_dual(B_all, w33_W, w33_W, rng, n_ransac=30, forbid_col=q_anc)
            for dp, df, mk in sc34[:5]:
                if mk >= (1 << 36):  # actually uses at least 1 quadratic tap!
                    wmask = mk & ((1 << 36) - 1)
                    taps = tuple(recs_use[j] for j in range(len(recs_use)) if (mk >> (36 + j)) & 1)
                    add34_s08_pool.append((dp, t1, q_anc, wmask, taps, B_all, mk))
            # Search SWAP-k for k in [16, 27, 10, 0]
            for k in [16, 27, 10, 0]:
                _, _, w32_k, _ = w32_dict[k]
                sck = search_basis_dual(B_all, w32_k, w33_W, rng, n_ransac=24, forbid_col=q_anc)
                for dp, df, mk in sck[:3]:
                    if mk >= (1 << 36):
                        wmask = mk & ((1 << 36) - 1)
                        taps = tuple(recs_use[j] for j in range(len(recs_use)) if (mk >> (36 + j)) & 1)
                        swap_s08_pools[k].append((dp, df, t1, q_anc, wmask, taps, B_all, mk))

        # Evaluate top s08 SWAP-k candidates on W -> certify on 3.13M!
        for k in [16, 27, 10, 0]:
            edW = w32_dict[k][3][W_idx]
            pool = sorted(swap_s08_pools[k], key=lambda x: (-x[0], -x[1]))[:20]
            hits = []
            for dp, df, t1, q_anc, wmask, taps, B_all, mk in pool:
                pW = eval_mask_W(B_all, mk)
                for fl in (0, 1):
                    pv = (1 - pW) if fl else pW
                    bits_tmp = F_W.copy()
                    bits_tmp[k] = pv
                    Bm = bits_tmp.T.astype(np.float64)
                    A = np.vstack([np.hstack([Bm, np.ones((NW, 1))]), np.hstack([-Bm, np.ones((NW, 1))])])
                    b = np.concatenate([tol_W - edW, tol_W + edW])
                    cvec = np.zeros(34); cvec[-1] = -1.0
                    res = linprog(cvec, A_ub=A, b_ub=b, bounds=[(-2.0**48, 2.0**48)]*33 + [(None, None)], method="highs")
                    if res.status == 0:
                        hits.append((float(res.x[-1]), t1, q_anc, wmask, taps, fl))
            hits.sort(reverse=True)
            log(f"  ATK3 s08 SWAP k={k:2d}: top5 m_W={[ (round(h[0]/1e6, 2), h[1], h[2], len(h[4]), h[5]) for h in hits[:5] ]}")
            for mw, t1, q_anc, wmask, taps, fl in hits[:3]:
                if mw > m33_W + 20000:
                    certify_swap(f"ATK3_S08_q{q_anc}", k, t1, wmask, taps, fl, dT_ccx=0.0)

        # Evaluate top s08 ADD34 candidates on W -> certify on 3.13M!
        add34_s08_pool.sort(key=lambda x: -x[0])
        hits34 = []
        for dp, t1, q_anc, wmask, taps, B_all, mk in add34_s08_pool[:20]:
            pW = eval_mask_W(B_all, mk)
            for fl in (0, 1):
                pv = (1 - pW) if fl else pW
                bits_tmp = np.vstack([F_W, pv[None, :]])
                Bm = bits_tmp.T.astype(np.float64)
                A = np.vstack([np.hstack([Bm, np.ones((NW, 1))]), np.hstack([-Bm, np.ones((NW, 1))])])
                b = np.concatenate([tol_W - err0_W, tol_W + err0_W])
                cvec = np.zeros(35); cvec[-1] = -1.0
                res = linprog(cvec, A_ub=A, b_ub=b, bounds=[(-2.0**48, 2.0**48)]*34 + [(None, None)], method="highs")
                if res.status == 0:
                    hits34.append((float(res.x[-1]), t1, q_anc, wmask, taps, fl, dp))
        hits34.sort(reverse=True)
        log(f"  ATK3 s08 ADD34: top5 (m_M, cut, q_anc, n_taps, fl, d33)={[ (round(h[0]/1e6, 2), h[1], h[2], len(h[4]), h[5], round(h[6], 4)) for h in hits34[:5] ]}")
        for mw, t1, q_anc, wmask, taps, fl, dp in hits34[:4]:
            if mw > 140e6:  # need ~166M to beat 33->34 rotation cost
                certify_add34(f"ATK3_S08_q{q_anc}", t1, wmask, taps, fl)

    # =========================================================================
    # ATTACK 4: Global ADD34 (33 -> 34) across ALL 552 cuts scored by |w33 . p|
    # =========================================================================
    log("\n=== ATTACK 4: Global Dual-Guided ADD34 (33 -> 34) across ALL 552 cuts ===")
    pool34 = []
    for ci, cut_op in enumerate(det_cuts):
        sc = search_basis_dual(U8_cuts[ci], w33_W, w33_W, rng, n_ransac=16)
        for dp, df, mk in sc[:2]:
            pool34.append((dp, ci, cut_op, mk))
    pool34.sort(key=lambda x: -x[0])
    chosen34 = []
    seen34 = set()
    for dp, ci, cut_op, mk in pool34:
        sig = (round(dp, 5), cut_op // 10)
        if sig in seen34: continue
        seen34.add(sig)
        chosen34.append((dp, ci, cut_op, mk))
        if len(chosen34) >= 24: break
    hits_g34 = []
    for dp, ci, cut_op, mk in chosen34:
        pW = eval_mask_W(U8_cuts[ci], mk)
        for fl in (0, 1):
            pv = (1 - pW) if fl else pW
            bits_tmp = np.vstack([F_W, pv[None, :]])
            Bm = bits_tmp.T.astype(np.float64)
            A = np.vstack([np.hstack([Bm, np.ones((NW, 1))]), np.hstack([-Bm, np.ones((NW, 1))])])
            b = np.concatenate([tol_W - err0_W, tol_W + err0_W])
            cvec = np.zeros(35); cvec[-1] = -1.0
            res = linprog(cvec, A_ub=A, b_ub=b, bounds=[(-2.0**48, 2.0**48)]*34 + [(None, None)], method="highs")
            if res.status == 0:
                hits_g34.append((float(res.x[-1]), cut_op, mk, fl, dp))
    hits_g34.sort(reverse=True)
    log(f"  ATK4 Global ADD34: top8 (m_M, cut, wt, fl, d33)={[ (round(h[0]/1e6, 2), h[1], h[2].bit_count(), h[3], round(h[4], 4)) for h in hits_g34[:8] ]}")
    for mw, cut_op, mk, fl, dp in hits_g34[:4]:
        if mw > 130e6:
            certify_add34("ATK4_GLOBAL", cut_op, mk, (), fl)

    winners.sort(key=lambda x: x["dCost"])
    out_summary = {
        "base_m": base_m,
        "m33_full": m33_full,
        "base_rot_teq": base_rot_teq,
        "rank_33": r33,
        "rank_34": r34,
        "n_S_star": len(S_star),
        "top_S_star_x": [int(S_star[r]) + 1 for r in order_s[:15]],
        "m32_top10": [(int(k), float(m)) for m, k in m32_list[:10]],
        "n_winners": len(winners),
        "winners": winners,
    }
    Path("phaser_dual_s02_s08_results.json").write_text(json.dumps(out_summary, indent=2))
    log(f"DONE! Total certified winners: {len(winners)}")


if __name__ == "__main__":
    main()
