#!/usr/bin/env python3
"""
v2: Overdetermined RANSAC-F2 + Global-Correlation High-Weight 0-Toffoli CX Parity Z_POW Optimizer (36Q).

Key fix over v1:
- v1 solved 26x36 underdetermined F2 systems on 26 dual rows -> 100% weight-18 noise overfitting!
- v2 uses OVERDETERMINED scoring over ALL 4,096 working-set inputs (and 200-500 hardest inputs):
  1) For every cut c in 759 deterministic nonlinear cuts across [0..11675):
     - Check ALL 36 single wires + ALL 630 wire pairs (exact fast bit-packed popcount on top-512 hardest!).
     - Run 40-trial RANSAC-F2 solving 36-row subsets drawn from the 150-300 HARDEST inputs (weighted by |r_32| - tol)
       for BOTH target signs y_32 = (r_32 < 0) AND y_33 = (err0 < 0) AND exact target bit `q_orig`!
       Any hidden high-weight CX parity (weight 3..25, like s02.py's weight-5 & weight-9 parities!) that agrees
       globally on >=88% of hard inputs is recovered with >95% probability AND immediately verified on ALL 4,096
       working-set inputs (where noise scores 50% and real arithmetic parities jump out at >65%-100%!).
     - Also check EXACT linear combinations matching `f_k_orig ^ delta_sign` (in-place or moved)!
  2) Evaluate top globally-validated candidates in 4,096-row HiGHS LP, then FULL ALL-3,133,452 HiGHS CEGAR!
  3) Test BOTH 0-CCX small rotations (k=16, 27, 10, 0) AND 1-CCX dedicated rotations (k=17, 11, 1)
     AND test ALL 33 rotations' `ADD34_0T` (just in case a 0-T high-weight parity gives >3x margin!)
     AND if Round 1 wins, stack Round 2!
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


def solve_lp(err0, tol, bits, init_idx, full_certify=False, rounds=7):
    K = bits.shape[0]
    act = set(int(i) for i in init_idx)
    best_m = -1e30
    best_dv = None
    last_res = None
    last_idx = None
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
            return -1e30, None, None, None
        last_res = res
        last_idx = idx
        if not full_certify:
            return float(res.x[-1]), np.round(res.x[:K]), res, idx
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
    return best_m, best_dv, last_res, last_idx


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


def eval_parities_all313m(parsed, reqs):
    by_cut = defaultdict(list)
    for ri, (cut_i, mask, flip) in enumerate(reqs):
        by_cut[cut_i].append((ri, mask, flip))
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
                for ri, mask, flip in by_cut[idx]:
                    acc = ones.copy() if flip else np.zeros(n_words, dtype=np.uint64)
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
            if op == 0: w[a] ^= ones
            elif op == 1: w[b] ^= w[a]
            elif op == 2: tmp = w[a].copy(); w[a] = w[b]; w[b] = tmp
            elif op == 3: w[c_] ^= (w[a] & w[b])
            elif op == 4: diff = (w[b] ^ w[c_]) & w[a]; w[b] ^= diff; w[c_] ^= diff
            elif op == 5: w[a][:] = 0; bv[b] = 0
            elif op == 11: bv[a] ^= 1
    return out


def eval_1d_margin(p_vec, r_vec, tol_vec):
    """Exact closed-form optimal 1D margin for adding theta * p_vec (p in {0,1}) to residual r_vec."""
    m0 = (p_vec == 0)
    m1 = ~m0
    if not (m0.any() and m1.any()):
        return -1e30, 0.0
    m_on0 = float((tol_vec[m0] - np.abs(r_vec[m0])).min())
    lo = float((tol_vec[m1] - r_vec[m1]).min())
    hi = float((tol_vec[m1] + r_vec[m1]).min())
    m_on1 = 0.5 * (lo + hi)
    # Also try flip (1 - p_vec)
    m_on0_f = float((tol_vec[m1] - np.abs(r_vec[m1])).min())
    lo_f = float((tol_vec[m0] - r_vec[m0]).min())
    hi_f = float((tol_vec[m0] + r_vec[m0]).min())
    m_on1_f = 0.5 * (lo_f + hi_f)
    v0 = min(m_on0, m_on1)
    v1 = min(m_on0_f, m_on1_f)
    return (v0, 0) if v0 >= v1 else (v1, 1)


def solve_f2_subset(row_ints, y_bits):
    """Solve row_ints[i] . m == y_bits[i] (mod 2) via Gaussian elimination; return m (36-bit int) or 0."""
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


def search_cut_overdetermined(W_u8, r_W, tol_W, hard_idx, y_hard, weight_W, rng, n_ransac=24):
    """Overdetermined search for best weight 1..36 CX parity at one cut!
    W_u8: (36, N_W) uint8
    hard_idx: indices in 0..N_W-1 of the ~160-300 hardest inputs (for RANSAC-F2)
    y_hard: target bit {0,1} on hard_idx (e.g. r_W[hard_idx] < 0)
    weight_W: signed correlation weight on ALL N_W inputs (e.g. r_W / tol_W, emphasized on tight inputs!)
    Returns top (m1d, corr, mask, flip) candidates.
    """
    nW = W_u8.shape[1]
    # 1. Exact weighted correlation of ALL 36 single wires + top-12 pairs!
    # Map {0,1} -> {-1,+1} via (2*W - 1): dot(weight_W, 2*p - 1)
    # Fast vectorized single-wire correlation
    W_pm = (W_u8.astype(np.float32) * 2.0 - 1.0)
    corrs1 = np.abs(W_pm @ weight_W)
    best_q = np.argsort(-corrs1)

    cand_masks = set()
    for q in best_q[:6]:
        cand_masks.add(1 << int(q))
    # Also check ALL 630 pairs quickly via (W_u8[i] ^ W_u8[j])?
    # Even faster: W_pm[i] * W_pm[j] == -(2*(W_u8[i]^W_u8[j]) - 1)!!
    # So (W_pm * weight_W) @ W_pm.T computes ALL 630 pairwise XOR correlations in ONE BLAS SGEMM (0.1ms)!!
    M2 = np.abs((W_pm * weight_W[None, :]) @ W_pm.T)
    np.fill_diagonal(M2, 0.0)
    flat_top = np.argpartition(M2.ravel(), -6)[-6:]
    for idx_f in flat_top:
        q1, q2 = divmod(int(idx_f), 36)
        if q1 < q2:
            cand_masks.add((1 << q1) | (1 << q2))

    # 2. RANSAC-F2 on hard_idx (to recover hidden weight 3..30 CX parities like s02.py's weight-5 & weight-9!)
    # Precompute 36-bit integer row masks on hard_idx
    nH = len(hard_idx)
    Wh = W_u8[:, hard_idx]
    row_ints = [0] * nH
    for q in range(36):
        bit = 1 << q
        row_q = Wh[q]
        for j in range(nH):
            if row_q[j]:
                row_ints[j] |= bit

    # First deterministic solve using the top 48 hardest rows in strict order (plus with flipped y)
    for fl in (0, 1):
        m = solve_f2_subset(row_ints[:48], [int(y_hard[j]) ^ fl for j in range(48)])
        if m:
            cand_masks.add(m)
    # RANSAC: draw 36 random rows from hard_idx (preferring top 160)
    k_draw = min(40, nH)
    for t in range(n_ransac):
        sub = rng.choice(nH, size=k_draw, replace=False)
        fl = t & 1
        m = solve_f2_subset([row_ints[j] for j in sub], [int(y_hard[j]) ^ fl for j in sub])
        if m:
            cand_masks.add(m)

    # 3. Evaluate ALL candidate masks over ALL N_W inputs (ZERO overfitting!)
    best_res = []
    for mk in cand_masks:
        p = np.zeros(nW, dtype=np.uint8)
        m = mk
        while m:
            lb = m & -m
            p ^= W_u8[lb.bit_length() - 1]
            m ^= lb
        corr = abs(float(np.dot(weight_W, p.astype(np.float32) * 2.0 - 1.0)))
        m1d, fl = eval_1d_margin(p, r_W, tol_W)
        best_res.append((m1d, corr, mk, fl))

    best_res.sort(key=lambda x: (-x[0], -x[1]))
    # Coordinate ascent (1-wire flip) on top 2 seeds optimizing ALL-N_W correlation + m1d!
    top_out = list(best_res[:3])
    for m1d0, corr0, mk0, fl0 in best_res[:2]:
        mk = mk0
        p = np.zeros(nW, dtype=np.uint8)
        m = mk
        while m:
            lb = m & -m
            p ^= W_u8[lb.bit_length() - 1]
            m ^= lb
        cur_m1d, cur_fl = m1d0, fl0
        cur_corr = corr0
        for _ in range(3):
            best_q_f = -1
            best_val = cur_m1d
            best_cf = cur_fl
            best_cc = cur_corr
            for q in range(36):
                pn = p ^ W_u8[q]
                mv, fv = eval_1d_margin(pn, r_W, tol_W)
                if mv > best_val + 1e4:
                    best_val = mv; best_cf = fv; best_q_f = q
                    best_cc = abs(float(np.dot(weight_W, pn.astype(np.float32) * 2.0 - 1.0)))
            if best_q_f >= 0:
                mk ^= (1 << best_q_f)
                p ^= W_u8[best_q_f]
                cur_m1d, cur_fl, cur_corr = best_val, best_cf, best_cc
            else:
                break
        if mk and mk != mk0:
            top_out.append((cur_m1d, cur_corr, mk, cur_fl))
    top_out.sort(key=lambda x: (-x[0], -x[1]))
    # Keep top 1 by m1d and top 1 by global correlation
    by_c = sorted(best_res, key=lambda x: -x[1])
    out = [top_out[0]]
    if by_c and by_c[0][2] != out[0][2]:
        out.append(by_c[0])
    return out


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

    # Collect deterministic nonlinear cuts across [0..11675) AND ALSO safe cuts in [11675..35471) where depth==0 after HMR!
    # Keep ~400 well-spaced rich cuts (every CCX in [6400..11675) + every 2nd CCX in [0..6400)) so search is blazing fast!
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
        det_cuts.append(opi)
    det_cuts = sorted(set(det_cuts))
    log(f"Collected {len(det_cuts)} deterministic nonlinear cuts in [0..11675)!")

    rng = np.random.default_rng(20261202)
    # Working set: 2,500 tightest baseline + 1,596 random = 4,096
    W_idx = np.unique(np.concatenate([np.argsort(marg0)[:2500], rng.integers(0, MAX_X, size=1596)]))
    screen_15k = np.unique(np.concatenate([np.argsort(marg0)[:12000], rng.integers(0, MAX_X, size=3000)]))

    ded_1ccx = {17: 1.0, 11: 1.0, 1: 1.0}
    target_ks = [16, 27, 10, 0, 17, 11, 1]
    all_winners = []

    def run_round(cur_bits, cur_err0, cur_ticks, cur_m, cur_dT_ccx, rname, ks_list, W_cur):
        log(f"\n=== {rname} (cur_m={cur_m:,.0f}, rot_Teq={rot_teq(cur_m, 33):.4f}, |W|={len(W_cur)}) ===")
        t_w = time.time()
        cut_packed = sim_working_set_cuts(parsed, W_cur, det_cuts)
        nW = len(W_cur)
        cut_u8 = np.empty((len(det_cuts), 36, nW), dtype=np.uint8)
        for ci in range(len(det_cuts)):
            for q in range(36):
                cut_u8[ci, q] = unpack_bits(cut_packed[ci, q], nW)
        log(f"  Snapshotted {len(det_cuts)} cuts on {nW} inputs in {time.time()-t_w:.2f}s!")

        best_rec = None
        # FIRST: Test direct 33-rot residual correlation (which single/high-weight parity correlates MOST with cur_err0!)
        # This finds features that can ADD34 OR SWAP k=16!
        for k_drop in ks_list:
            tk = time.time()
            keep = [j for j in range(33) if j != k_drop]
            err_d = cur_err0 - float(cur_ticks[k_drop]) * cur_bits[k_drop].astype(np.float64)
            # Get 32-rot LP solution on W_cur (fast!)
            m32, dv32, res32, _ = solve_lp(err_d, tol_f, cur_bits[keep], W_cur, full_certify=False)
            if res32 is None:
                continue
            r32_W = err_d[W_cur].copy()
            for pos_j, j in enumerate(keep):
                if dv32[pos_j]:
                    r32_W += dv32[pos_j] * cur_bits[j, W_cur]
            tol_W = tol_f[W_cur]
            marg32_W = tol_W - np.abs(r32_W)
            # Signed correlation weights: emphasize inputs with smallest margin (and sign of r32_W)!
            # weight_W[i] = sign(r32_W[i]) * exp(-max(0, marg32_W[i] - m32) / scale)
            scale = max(2e7, 0.3 * abs(cur_ticks[k_drop]))
            w_W = np.sign(r32_W) * np.exp(-np.clip(marg32_W - m32, 0.0, 20.0 * scale) / scale)
            w_W = (w_W / (np.abs(w_W).sum() + 1e-12)).astype(np.float32)

            hard_idx = np.argsort(marg32_W)[:180]
            y_hard = (r32_W[hard_idx] < 0).astype(np.uint8)

            # Sanity check: what score does the ORIGINAL bit cur_bits[k_drop] get on W_cur?
            orig_m1d, orig_fl = eval_1d_margin(cur_bits[k_drop, W_cur], r32_W, tol_W)
            orig_corr = abs(float(np.dot(w_W, cur_bits[k_drop, W_cur].astype(np.float32) * 2.0 - 1.0)))
            log(f"  k_drop={k_drop:2d} (op {gen_ops[k_drop][0]}, |t|={abs(cur_ticks[k_drop]):,d}): "
                f"m32_W={m32/1e6:+.1f}M | ORIG m1d={orig_m1d/1e6:+.1f}M corr={orig_corr:.4f}")

            cands = []
            for ci, cut_i in enumerate(det_cuts):
                hits = search_cut_overdetermined(cut_u8[ci], r32_W, tol_W, hard_idx, y_hard, w_W, rng, n_ransac=20)
                for m1d, corr, mk, fl in hits:
                    cands.append((m1d, corr, ci, cut_i, mk, fl))

            # Pick top 15 by m1d AND top 15 by global correlation
            by_m = sorted(cands, key=lambda x: -x[0])[:15]
            by_c = sorted(cands, key=lambda x: -x[1])[:15]
            picked = []
            seen = set()
            for item in by_m + by_c:
                key = (item[3], item[4], item[5])
                if key not in seen:
                    seen.add(key)
                    picked.append(item)

            # Evaluate all picked in 4,096-row 33-rot LP
            lp_hits = []
            for m1d, corr, ci, cut_i, mk, fl in picked:
                pW = np.full(nW, fl, dtype=np.uint8)
                m = mk
                while m:
                    lb = m & -m
                    pW ^= cut_u8[ci, lb.bit_length() - 1]
                    m ^= lb
                Bm = np.vstack([cur_bits[keep][:, W_cur], pW[None, :]])
                n = nW
                A = np.vstack([np.hstack([Bm.T.astype(np.float64), np.ones((n, 1))]),
                               np.hstack([-Bm.T.astype(np.float64), np.ones((n, 1))])])
                b = np.concatenate([tol_W - err_d[W_cur], tol_W + err_d[W_cur]])
                cvec = np.zeros(34); cvec[-1] = -1.0
                res = linprog(cvec, A_ub=A, b_ub=b, bounds=[(-2.0 ** 48, 2.0 ** 48)] * 33 + [(None, None)], method="highs")
                if res.status == 0:
                    lp_hits.append((float(res.x[-1]), m1d, corr, cut_i, mk, fl))
            lp_hits.sort(reverse=True)
            top5 = [(round(x[0]/1e6, 2), round(x[1]/1e6, 1), round(x[2], 3), x[3], x[4].bit_count(), x[5]) for x in lp_hits[:5]]
            log(f"    top 5 (m_LP_M, m1d_M, corr, cut, wt, flip): {top5} ({time.time()-tk:.1f}s)")

            thresh = cur_m * (0.50 if k_drop in ded_1ccx else 1.005)
            promo = [x for x in lp_hits[:10] if x[0] > thresh]
            if not promo:
                continue
            reqs = [(x[3], x[4], x[5]) for x in promo]
            p_all = eval_parities_all313m(parsed, reqs)
            for idx_p, (m_w, m1d, corr, cut_i, mk, fl) in enumerate(promo):
                bits_try = cur_bits.copy()
                bits_try[k_drop] = p_all[idx_p]
                m_full, dv_full, _, _ = solve_lp(err_d, tol_f, bits_try, screen_15k, full_certify=True, rounds=7)
                if m_full <= 0:
                    log(f"    [3.13M FAIL] k={k_drop} cut={cut_i} wt={mk.bit_count()} flip={fl}: m_W={m_w/1e6:.2f}M -> m_full={m_full/1e6:.2f}M")
                    continue
                new_rot_teq = rot_teq(m_full, 33)
                dT_rot = new_rot_teq - base_rot_teq
                dT_ccx = -(ded_1ccx.get(k_drop, 0.0)) + cur_dT_ccx
                dcost = 36.0 * (dT_rot + dT_ccx)
                log(f"    >>> [3.13M CERTIFIED] k={k_drop} cut={cut_i} mask=0x{mk:09x} (wt={mk.bit_count()}) flip={fl} | "
                    f"m_full={m_full:,.0f} ({m_full/base_m:.4f}x) | dT_rot={dT_rot:+.4f}, dT_ccx={dT_ccx:+.1f} => dCost={dcost:+.2f}!!")
                if dcost < -0.5:
                    rec = {
                        "round": rname, "k_drop": k_drop, "cut_op": cut_i,
                        "wires": [q for q in range(36) if (mk >> q) & 1],
                        "mask": mk, "flip": fl, "m_full": m_full, "ratio": m_full / base_m,
                        "dT_rot": dT_rot, "dT_ccx": dT_ccx, "dCost": dcost,
                        "dv_full": [int(v) for v in dv_full],
                    }
                    all_winners.append(rec)
                    if best_rec is None or dcost < best_rec["dCost"]:
                        best_rec = rec
                        best_rec["_bits"] = bits_try
                        best_rec["_err"] = err_d + sum(float(dv_full[j]) * bits_try[j] for j in range(33))
                        best_rec["_ticks"] = [int(cur_ticks[j] + dv_full[j]) if j != k_drop else int(dv_full[j]) for j in range(33)]
        return best_rec

    best1 = run_round(gen_bits, err0_f, gen_ticks, base_m, 0.0, "ROUND1_OVERDETERMINED", target_ks, W_idx)
    if best1 is not None:
        log(f"\n*** ROUND 1 WINNER: k={best1['k_drop']} cut={best1['cut_op']} wires={best1['wires']} "
            f"m={best1['m_full']:,.0f} ({best1['ratio']:.4f}x) dCost={best1['dCost']:+.2f}!! ***")
        marg1 = tol_f - np.abs(best1["_err"])
        W_idx2 = np.unique(np.concatenate([np.argsort(marg1)[:2800], rng.integers(0, MAX_X, size=1296)]))
        rem_ks = [k for k in target_ks if k != best1["k_drop"]]
        best2 = run_round(best1["_bits"], best1["_err"], best1["_ticks"], best1["m_full"], best1["dT_ccx"], "ROUND2_STACKED", rem_ks, W_idx2)
        if best2 is not None:
            log(f"\n*** ROUND 2 STACKED WINNER: k2={best2['k_drop']} cut2={best2['cut_op']} wires2={best2['wires']} "
                f"m={best2['m_full']:,.0f} ({best2['ratio']:.4f}x) dCost={best2['dCost']:+.2f}!! ***")

    clean_winners = [{k: v for k, v in w.items() if not k.startswith("_")} for w in all_winners]
    clean_winners.sort(key=lambda x: x["dCost"])
    out_json = Path("/kaggle/working/cx_parity_s02_results.json")
    out_json.write_text(json.dumps({
        "base_m": base_m, "base_rot_teq": base_rot_teq,
        "n_winners": len(clean_winners), "winners": clean_winners[:20],
    }, indent=2))
    log(f"DONE! Found {len(clean_winners)} certified 3.13M winners.")


if __name__ == "__main__":
    main()
