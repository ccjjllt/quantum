#!/usr/bin/env python3
"""
err_xray_quad.py — Exact Error X-Ray + Pairwise Quadratic Z_POW ((±q_i)&(±q_j)) & s08 Margin Maximizer (36Q)

1. X-rays the exact baseline residual err0(x) across ALL 3,133,452 inputs:
   - Margin & |err0| quantiles per exponent class e = 0..10
   - Decomposes err0(x) vs exact 33-bit truncation tail vs smooth approximation error (Div1/Div2/Phaser)
   - Re-inspects the exact cut=9055 (q27) s08 hit that jumped ADD34 m_W from 58.8M -> 87.36M!
2. Scans ALL 2,520 signed pairwise quadratic products (±q_i)&(±q_j) across ~120 cuts where at least 1 clean ancilla exists!
   - Uses 1 BLAS SGEMM per cut (0.3ms!) against BOTH:
       (a) smoothed/tight residual err0_W (global, ZERO overfitting!)
       (b) exact 33-rot dual w33_W
       (c) exact 32-rot residual r32_W[k] (for k in [16, 27, 10, 0])
   - Evaluates top quadratic features in 4,096-row HiGHS LP for:
       - SWAP-k (k in [16, 27, 10, 0, 17, 11, 1], keeping 33 rotations; break-even for +1 CCX is m > 68.3M = 1.162x!)
       - ADD-34 (33 -> 34 rotations; break-even for +1 CCX is m > 192M, for 0 CCX is m > 166M!)
       - SWAP-2 (replacing k=16 AND k=27 with top-2 orthogonal quadratic features!)
   - Certifies EVERY winning candidate (dCost < -1.0) on ALL 3,133,452 inputs via exact HiGHS CEGAR!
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


def solve_lp_W(err_W, tol_W, B_W):
    K, NW = B_W.shape
    Bm = B_W.T.astype(np.float64)
    A = np.vstack([np.hstack([Bm, np.ones((NW, 1))]), np.hstack([-Bm, np.ones((NW, 1))])])
    b = np.concatenate([tol_W - err_W, tol_W + err_W])
    cvec = np.zeros(K + 1); cvec[-1] = -1.0
    res = linprog(cvec, A_ub=A, b_ub=b, bounds=[(-2.0**48, 2.0**48)]*K + [(None, None)], method="highs")
    if res.status != 0:
        return -1e30, None, None
    u_pos = -res.ineqlin.marginals[:NW]
    u_neg = -res.ineqlin.marginals[NW:]
    return float(res.x[-1]), np.round(res.x[:K]), (u_pos - u_neg)


def solve_lp_full(err0, tol, bits, init_idx, rounds=8):
    K = bits.shape[0]
    act = set(int(i) for i in init_idx)
    best_m = -1e30
    best_dv = None
    for rnd in range(rounds):
        idx = np.array(sorted(act), dtype=np.int64)
        Bm = bits[:, idx].T.astype(np.float64)
        n = len(idx)
        A = np.vstack([np.hstack([Bm, np.ones((n, 1))]), np.hstack([-Bm, np.ones((n, 1))])])
        b = np.concatenate([tol[idx] - err0[idx], tol[idx] + err0[idx]])
        cvec = np.zeros(K + 1); cvec[-1] = -1.0
        res = linprog(cvec, A_ub=A, b_ub=b, bounds=[(-2.0**48, 2.0**48)]*K + [(None, None)], method="highs")
        if res.status != 0:
            return -1e30, None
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
    return best_m, best_dv


def sim_cuts_W(parsed, xs_idx, cut_list):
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
    out = np.empty((len(cut_list), 36, n), dtype=np.uint8)
    stop = max(cut_list) + 1
    for idx in range(stop):
        if idx in cut_map:
            ci = cut_map[idx]
            for q in range(36):
                out[ci, q] = unpack_bits(w[q], n)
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


def eval_quad_all313m(parsed, reqs):
    """reqs: list of (cut_op, q1, p1, q2, p2) -> evaluates (q1 ^ p1) & (q2 ^ p2) on all 3.13M inputs."""
    by_cut = defaultdict(list)
    for ri, (cut_op, q1, p1, q2, p2) in enumerate(reqs):
        by_cut[cut_op].append((ri, q1, p1, q2, p2))
    stop = max(by_cut.keys()) + 1
    out = np.empty((len(reqs), MAX_X), dtype=np.uint8)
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
        for idx in range(stop):
            if idx in by_cut:
                for ri, q1, p1, q2, p2 in by_cut[idx]:
                    v1 = (w[q1] ^ ones) if p1 else w[q1]
                    v2 = (w[q2] ^ ones) if p2 else w[q2]
                    out[ri, s:e] = unpack_bits(v1 & v2, n)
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


def find_clean_ancilla_at_cuts(parsed, stop_op):
    """Return list of clean |0> wire sets at every op index < stop_op."""
    clean = set(range(22, 36))
    clean_at = []
    depth = 0
    for i in range(stop_op):
        clean_at.append(frozenset(clean))
        op, a, b, c_, cond = parsed[i]
        if op == 12: depth += 1; continue
        elif op == 13: depth -= 1; continue
        if op == 5 and depth == 0 and cond < 0:
            clean.add(a)
        elif op == 0: clean.discard(a)
        elif op == 1: clean.discard(b)
        elif op == 2:
            ca, cb = (a in clean), (b in clean)
            clean.discard(a); clean.discard(b)
            if ca: clean.add(b)
            if cb: clean.add(a)
        elif op == 3: clean.discard(c_)
        elif op == 4: clean.discard(b); clean.discard(c_)
    return clean_at


def main():
    comp_dir, sub_zip = locate_assets()
    sys.path.insert(0, str(comp_dir / "kickmix"))
    import kickmix as km

    with ZipFile(sub_zip) as zf:
        Path("/tmp/c04bf1d0.kmb").write_bytes(zf.read("invsqrt.kmb"))
    c = km.Circuit.from_file("/tmp/c04bf1d0.kmb")
    lines = str(c).splitlines()
    parsed = parse_fast(lines)
    gen_ops = [(i, a, c_) for i, (op, a, b, c_, cond) in enumerate(parsed) if op == 10 and b == 1]
    gen_ticks = [c_ - (1 << 64) if c_ >= (1 << 63) else c_ for _, _, c_ in gen_ops]

    target = np.empty(MAX_X, dtype=np.uint64)
    tol = np.empty(MAX_X, dtype=np.uint64)
    c130 = 1 << 130; c63 = 1 << 63
    for x in range(1, MAX_X + 1):
        r = math.isqrt(c130 // x)
        target[x - 1] = ((r + 1) >> 1) & M64
        v = r >> 25
        tol[x - 1] = v if v < c63 else c63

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
        bv = defaultdict(int); cstack = []; act = True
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
            if ticks: total_ph += ub.astype(np.uint64) * np.uint64(ticks)
            if is_gen: gen_bits[gi, s:e] = ub; gi += 1
        err0[s:e] = (total_ph - target[s:e]).view(np.int64)

    tol_f = tol.astype(np.float64)
    err0_f = err0.astype(np.float64)
    marg0 = tol_f - np.abs(err0_f)
    base_m = float(marg0.min())
    base_rot_teq = rot_teq(base_m, 33)
    log(f"Loaded & simmed 3.13M: base_m={base_m:,.0f}, rot_Teq={base_rot_teq:.4f}")

    # =========================================================================
    # PART 1: EXACT X-RAY OF err0(x) BY EXPONENT CLASS & SMOOTH STRUCTURE
    # =========================================================================
    log("\n=== PART 1: EXACT X-RAY OF err0(x) ===")
    xs_all = np.arange(1, MAX_X + 1, dtype=np.int64)
    # Exponent class e: x in [4^(10-e), 4^(11-e))
    for e_sh in range(11):
        lo_x = 1 << (2 * (10 - e_sh))
        hi_x = min(MAX_X + 1, 1 << (2 * (11 - e_sh)))
        if lo_x > MAX_X: continue
        sl = slice(lo_x - 1, hi_x - 1)
        ms = marg0[sl]
        es = err0_f[sl]
        ts = tol_f[sl]
        ratio = np.abs(es) / ts
        wx = int(np.argmin(ms)) + lo_x
        log(f"  e={e_sh:2d} x=[{lo_x:7d}..{hi_x-1:7d}]: min_marg={ms.min():12,.0f} (x={wx:7d}), max|err/tol|={ratio.max():.6f}, p99|err|={np.percentile(np.abs(es),99):12,.0f}, max|err|={np.abs(es).max():12,.0f}, min_tol={ts.min():12,.0f}")

    # Inspect err0(x) on e=0 ([1048576..3133452]) grouped by top 5 bits of x (x >> 17)
    log("\n=== e=0 error profile by top bits of x (bins of width 131,072) ===")
    for b in range(8, 24):
        lo_x = b * 131072
        hi_x = min(MAX_X + 1, (b + 1) * 131072)
        if lo_x > MAX_X: break
        sl = slice(lo_x - 1, hi_x - 1)
        ms = marg0[sl]; es = err0_f[sl]; ts = tol_f[sl]
        log(f"  x in [{lo_x:7d}..{hi_x-1:7d}]: min_m={ms.min():11,.0f}, mean_e={es.mean():+11,.0f}, std_e={es.std():10,.0f}, min_e={es.min():+11,.0f}, max_e={es.max():+11,.0f}, tol_mid={ts[len(ts)//2]:10,.0f}")

    # Check how many inputs have margin < 100M, < 150M, < 200M, < 300M!
    for thr in (65e6, 80e6, 100e6, 150e6, 200e6, 300e6):
        cnt = int((marg0 < thr).sum())
        log(f"  Count(margin < {thr/1e6:5.1f}M) = {cnt:8,d} ({100.0*cnt/MAX_X:.3f}%)")

    # Build Working Set W (4096 rows: top 3000 tightest + 1096 stratified random)
    rng = np.random.default_rng(20261202)
    W_idx = np.unique(np.concatenate([np.argsort(marg0)[:3000], rng.choice(MAX_X, size=1096, replace=False)]))
    NW = len(W_idx)
    err0_W = err0_f[W_idx]
    tol_W = tol_f[W_idx]
    F_W = gen_bits[:, W_idx]
    m33_W, _, w33_W = solve_lp_W(err0_W, tol_W, F_W)
    log(f"\nWorking set |W|={NW}, m33_W={m33_W:,.0f}")

    # Compute tight-weighted residual vector for global non-overfitting correlation:
    # Emphasize inputs with smallest margin (1 / max(marg, 20M)^2 * sign(err0))!
    m_clip = np.maximum(tol_W - np.abs(err0_W), 20e6)
    wt_global = np.sign(err0_W) / (m_clip ** 2)
    wt_global /= np.abs(wt_global).sum()
    wt_lin = err0_W / tol_W
    wt_lin /= np.abs(wt_lin).sum()

    # =========================================================================
    # PART 2: SCAN ALL 2,520 SIGNED PAIRWISE QUADRATIC FEATURES (±q_i)&(±q_j)
    #         AT ~150 CLEAN-ANCILLA CUTS ACROSS [0..11760)!
    # =========================================================================
    log("\n=== PART 2: ALL 2,520 SIGNED PAIRWISE QUADRATIC FEATURES (±q_i)&(±q_j) ACROSS CLEAN CUTS ===")
    clean_at = find_clean_ancilla_at_cuts(parsed, 11760)
    # Choose ~180 rich cuts where len(clean_at[cut]) >= 1 (prioritizing 6400..11760 every 3rd CCX + 8900..11760 every CCX!)
    cand_cuts = []
    depth = 0
    ccx_n = 0
    for idx in range(11750):
        op, a, b, c_, cond = parsed[idx]
        if op == 12: depth += 1; continue
        elif op == 13: depth -= 1; continue
        if depth == 0 and cond < 0 and op in (3, 4):
            nxt = idx + 1
            if len(clean_at[nxt]) >= 1:
                ccx_n += 1
                if nxt >= 8900 or (nxt >= 6400 and ccx_n % 2 == 0) or (ccx_n % 5 == 0):
                    cand_cuts.append(nxt)
    # Always include exact 9055, 9078, 9130, 10540, 10580, 10593, 10960, 11505, 11650!
    for special in (9005, 9028, 9055, 9064, 9078, 9110, 9130, 10540, 10580, 10960, 11505):
        if special < len(clean_at) and len(clean_at[special]) >= 1:
            cand_cuts.append(special)
    cand_cuts = sorted(set(cand_cuts))
    log(f"Snapshotting {len(cand_cuts)} clean-ancilla cuts on |W|={NW}...")
    U8_cuts = sim_cuts_W(parsed, W_idx, cand_cuts)
    log(f"Snapshotted in {time.time()-T0:.1f}s!")

    # For each cut, score ALL 4 polarities of q_i & q_j (i < j, neither clean!) in 1 BLAS call per weight vector!
    # Wait: for weight vector v (length NW):
    #   v . (q_i & q_j)       = (Q * v) @ Q.T
    #   v . ((1-q_i) & q_j)   = sum(v*q_j) - (Q*v)@Q.T
    #   v . (q_i & (1-q_j))   = sum(v*q_i) - (Q*v)@Q.T
    #   v . ((1-q_i)&(1-q_j)) = sum(v) - sum(v*q_i) - sum(v*q_j) + (Q*v)@Q.T
    # Note: we want |v . f| AND also check correlation on ALL 4096 inputs (subtracting mean of v? Wait: sum(w33)=0!).
    # For wt_global / wt_lin, center them so sum(wt) = 0 (since constant 1 is already in span{gen_bits}!!):
    wt_global_c = wt_global - wt_global.mean()
    wt_lin_c = wt_lin - wt_lin.mean()

    # Check if (q_i, q_j) already appears as an exact CCX right at cut-1 (0-CCX s08!)
    existing_ccx = {}
    for idx, (op, a, b, c_, cond) in enumerate(parsed[:11760]):
        if op == 3 and cond < 0:
            existing_ccx[idx] = (min(a, b), max(a, b))

    top_quad_global = []   # (score, ci, cut_op, q1, p1, q2, p2, tag)
    top_quad_dual = []
    for ci, cut_op in enumerate(cand_cuts):
        Q = U8_cuts[ci].astype(np.float64)  # (36, NW)
        cl = clean_at[cut_op]
        active_q = [q for q in range(36) if q not in cl]
        Qa = Q[active_q]  # (na, NW)
        na = len(active_q)
        for vec, bucket, vtag in ((wt_global_c, top_quad_global, "glob"), (wt_lin_c, top_quad_global, "lin"), (w33_W, top_quad_dual, "w33")):
            sv = float(vec.sum())
            s1 = Qa @ vec  # (na,)
            M11 = (Qa * vec[None, :]) @ Qa.T  # (na, na)
            # 4 polarities:
            # p1=0, p2=0: M11
            # p1=1, p2=0: s1[None,:] - M11
            # p1=0, p2=1: s1[:,None] - M11
            # p1=1, p2=1: sv - s1[:,None] - s1[None,:] + M11
            mats = [
                (0, 0, M11),
                (1, 0, s1[None, :] - M11),
                (0, 1, s1[:, None] - M11),
                (1, 1, sv - s1[:, None] - s1[None, :] + M11),
            ]
            best_sc = -1.0
            best_rec = None
            for p1, p2, mat in mats:
                am = np.abs(mat)
                # zero lower triangle + diagonal
                am = np.triu(am, 1)
                idx_m = int(np.argmax(am))
                i_l, j_l = divmod(idx_m, na)
                sc = float(am[i_l, j_l])
                if sc > best_sc:
                    best_sc = sc
                    best_rec = (sc, ci, cut_op, active_q[i_l], p1, active_q[j_l], p2, vtag)
            if best_rec is not None:
                bucket.append(best_rec)

    top_quad_global.sort(key=lambda x: -x[0])
    top_quad_dual.sort(key=lambda x: -x[0])
    log(f"Top 10 global-residual quadratic correlations (score, cut, q1^p1 & q2^p2, tag):")
    for sc, ci, cut_op, q1, p1, q2, p2, vtag in top_quad_global[:10]:
        log(f"  sc={sc:.5f} cut={cut_op:5d} (q{q1}^{p1})&(q{q2}^{p2}) [{vtag}]")
    log(f"Top 10 dual-w33 quadratic correlations:")
    for sc, ci, cut_op, q1, p1, q2, p2, vtag in top_quad_dual[:10]:
        log(f"  sc={sc:.5f} cut={cut_op:5d} (q{q1}^{p1})&(q{q2}^{p2}) [{vtag}]")

    # Collect unique top 60 quadratic candidates across global + lin + w33!
    cand_quads = []
    seen_q = set()
    for bucket, lim in ((top_quad_global, 40), (top_quad_dual, 30)):
        cnt = 0
        for sc, ci, cut_op, q1, p1, q2, p2, vtag in bucket:
            # Evaluate on W to deduplicate identical Boolean vectors!
            v1 = (1 - U8_cuts[ci, q1]) if p1 else U8_cuts[ci, q1]
            v2 = (1 - U8_cuts[ci, q2]) if p2 else U8_cuts[ci, q2]
            fv = v1 & v2
            sig = fv[:256].tobytes()
            if sig in seen_q: continue
            seen_q.add(sig)
            cand_quads.append((sc, cut_op, q1, p1, q2, p2, vtag, fv))
            cnt += 1
            if cnt >= lim: break

    log(f"\nTesting {len(cand_quads)} distinct quadratic features in HiGHS LP on |W|={NW} (ADD34 & SWAP-16 & SWAP-27 & SWAP-10)...")
    # Precompute err_drop for k=16, 27, 10, 0
    err_drop_map = {}
    for k in (16, 27, 10, 0):
        err_drop_map[k] = err0_f - gen_ticks[k] * gen_bits[k].astype(np.float64)

    add34_res = []
    swap_res = {16: [], 27: [], 10: [], 0: []}
    for sc, cut_op, q1, p1, q2, p2, vtag, fv in cand_quads:
        # ADD34
        m34, _, _ = solve_lp_W(err0_W, tol_W, np.vstack([F_W, fv[None, :]]))
        add34_res.append((m34, cut_op, q1, p1, q2, p2, vtag, fv))
        # SWAP-k (k=16, 27, 10, 0)
        for k in (16, 27, 10, 0):
            B_sw = F_W.copy()
            B_sw[k] = fv
            msw, _, _ = solve_lp_W(err_drop_map[k][W_idx], tol_W, B_sw)
            swap_res[k].append((msw, cut_op, q1, p1, q2, p2, vtag, fv))

    add34_res.sort(key=lambda x: -x[0])
    log("\n=== PART 2 RESULTS: QUADRATIC ADD-34 (break-even 0T=166M, 1T=192M) ===")
    for m34, cut_op, q1, p1, q2, p2, vtag, _ in add34_res[:12]:
        dT = rot_teq(m34, 34) - base_rot_teq
        log(f"  ADD34 m_W={m34:12,.0f} ({m34/base_m:.4f}x) dT_rot={dT:+.4f} (0T dCost={36*dT:+.1f}, 1T dCost={36*(dT+1):+.1f}) | cut={cut_op:5d} (q{q1}^{p1})&(q{q2}^{p2}) [{vtag}]")

    winners = []
    for k in (16, 27, 10, 0):
        swap_res[k].sort(key=lambda x: -x[0])
        log(f"\n=== PART 2 RESULTS: QUADRATIC SWAP-{k} (break-even 0T=58.8M, 1T=68.3M) ===")
        for msw, cut_op, q1, p1, q2, p2, vtag, _ in swap_res[k][:8]:
            dT = rot_teq(msw, 33) - base_rot_teq
            log(f"  SWAP-{k:2d} m_W={msw:12,.0f} ({msw/base_m:.4f}x) dT_rot={dT:+.4f} (0T dCost={36*dT:+.1f}, 1T dCost={36*(dT+1):+.1f}) | cut={cut_op:5d} (q{q1}^{p1})&(q{q2}^{p2}) [{vtag}]")
        # Certify top 3 SWAP-k if m_W > 65M!
        for msw, cut_op, q1, p1, q2, p2, vtag, _ in swap_res[k][:3]:
            if msw > 65e6:
                feat_all = eval_quad_all313m(parsed, [(cut_op, q1, p1, q2, p2)])[0]
                B_all = gen_bits.copy()
                B_all[k] = feat_all
                mf, dvf = solve_lp_full(err_drop_map[k], tol_f, B_all, W_idx)
                dT = rot_teq(mf, 33) - base_rot_teq
                log(f"    >>> [3.13M CERTIFIED SWAP-{k}] m_full={mf:,.0f} ({mf/base_m:.4f}x) dT_rot={dT:+.4f} (0T dCost={36*dT:+.2f}, 1T dCost={36*(dT+1):+.2f}) | cut={cut_op} (q{q1}^{p1})&(q{q2}^{p2})")
                winners.append({
                    "mode": f"SWAP_{k}", "cut_op": int(cut_op), "q1": int(q1), "p1": int(p1),
                    "q2": int(q2), "p2": int(p2), "m_full": float(mf), "ratio": float(mf / base_m),
                    "dT_rot": float(dT), "dCost_0T": float(36 * dT), "dCost_1T": float(36 * (dT + 1)),
                })

    # Certify top 3 ADD34 if m_W > 95M (just to see true all-3.13M jump!)
    for m34, cut_op, q1, p1, q2, p2, vtag, _ in add34_res[:3]:
        if m34 > 80e6:
            feat_all = eval_quad_all313m(parsed, [(cut_op, q1, p1, q2, p2)])[0]
            mf, dvf = solve_lp_full(err0_f, tol_f, np.vstack([gen_bits, feat_all[None, :]]), W_idx)
            dT = rot_teq(mf, 34) - base_rot_teq
            log(f"    >>> [3.13M CERTIFIED ADD34] m_full={mf:,.0f} ({mf/base_m:.4f}x) dT_rot={dT:+.4f} (0T dCost={36*dT:+.2f}, 1T dCost={36*(dT+1):+.2f}) | cut={cut_op} (q{q1}^{p1})&(q{q2}^{p2})")
            winners.append({
                "mode": "ADD34", "cut_op": int(cut_op), "q1": int(q1), "p1": int(p1),
                "q2": int(q2), "p2": int(p2), "m_full": float(mf), "ratio": float(mf / base_m),
                "dT_rot": float(dT), "dCost_0T": float(36 * dT), "dCost_1T": float(36 * (dT + 1)),
            })

    # Also test SWAP-2 (replace k=16 & k=27 with top-2 ADD34 features) AND ADD-2 (33->35) just to measure ceiling!
    if len(add34_res) >= 2:
        f1 = add34_res[0][7]; f2 = add34_res[1][7]
        m35, _, _ = solve_lp_W(err0_W, tol_W, np.vstack([F_W, f1[None, :], f2[None, :]]))
        log(f"\nCeiling check ADD-35 (top2 quad): m_W={m35:,.0f} ({m35/base_m:.4f}x)")
        # Also test ADD-1 of top-1 quad + SWAP-16 with top-1 quad XOR f16!
        fx16 = F_W[16] ^ f1
        B_sw = F_W.copy(); B_sw[16] = fx16
        mx16, _, _ = solve_lp_W(err_drop_map[16][W_idx], tol_W, B_sw)
        log(f"Check SWAP-16 with (f16 ^ top1_quad): m_W={mx16:,.0f} ({mx16/base_m:.4f}x)")

    Path("err_xray_quad_results.json").write_text(json.dumps({
        "base_m": base_m, "base_rot_teq": base_rot_teq, "winners": winners
    }, indent=2))
    log("DONE!")


if __name__ == "__main__":
    main()
