"""Exact All-3,133,452-Input Phaser Non-Linear (1-CCX) & Dedicated-CCX-Delete Optimization on c04bf1d0:
Tests FOUR concrete, immediately-implementable 36Q phaser transformations via exact CEGAR HiGHS LP across ALL 3,133,452 inputs:
  EXP C (FASTEST!): Delete any of the 6 dedicated 1-CCX gates (10580, 10610, 10642, 10839, 10963, 11508)
         and replace its Z_POW target with a 0-Toffoli wire (or 2-wire XOR) -> -1.0 Toffoli (-36 cost)!
  EXP A: Replace any of the 6 dedicated 1-CCX features (+0 CCX!) OR any of the 33 rotations (+1 CCX = +36 cost)
         with a 1-CCX quadratic feature `q_a & q_b` (or `f_k ^ (q_a & q_b)`) from cuts 10575 / 10835 / 10959 / 11504
         to boost min_margin (every 2x margin = -166.3 cost points!!).
  EXP B: Drop 1 rotation (33 -> 32 rots = -257.4 cost!) + swap/edit 1 rotation with a 1-CCX quadratic feature
         (net -221 cost if feasible with m >= 58.8M, or even -257 cost if replacing one of the 6 dedicated 1-CCXs!).
  EXP D: Add a 34th rotation (+257 cost) on the best 0T/1T feature across all 4 cuts (wins if margin jumps > 3.5x!).
Every candidate is verified on ALL 3,133,452 inputs (0 tolerance violations) and scored with the EXACT official formula!
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.optimize import linprog

T0 = time.time()
MAX_X = 3_133_452
TWO64 = 1 << 64
T_PER_TOFFOLI = 4.0


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def rotation_t_count(eps: float) -> float:
    return 0.56 * math.log2(1.0 / eps) + 5.3


def exact_cost(n_rot: int, min_margin: float, delta_toff: float = 0.0, t_base: float = 1.0) -> float:
    if min_margin <= 0:
        return 1e18
    eps = math.pi * min_margin / (2.0**64) / n_rot
    t_cnt = t_base + n_rot * rotation_t_count(eps)
    toff = 1435.0 + delta_toff + t_cnt / T_PER_TOFFOLI
    return 36.0 * toff


def parse_ops(lines):
    ops = []
    raw = []
    for ln in lines:
        t = ln.split()
        if not t or t[0] in ("REGISTER", "APPEND_TO_REGISTER"):
            continue
        raw.append(ln)
        cond = -1
        if "if" in t:
            k = t.index("if")
            cond = int(t[k + 1][1:])
            t = t[:k]
        g = t[0]
        if g == "X": ops.append((0, int(t[1][1:]), -1, -1, cond, None))
        elif g == "CX": ops.append((1, int(t[1][1:]), int(t[2][1:]), -1, cond, None))
        elif g == "SWAP": ops.append((2, int(t[1][1:]), int(t[2][1:]), -1, cond, None))
        elif g == "CCX": ops.append((3, int(t[1][1:]), int(t[2][1:]), int(t[3][1:]), cond, None))
        elif g == "CSWAP": ops.append((4, int(t[1][1:]), int(t[2][1:]), int(t[3][1:]), cond, None))
        elif g == "HMR": ops.append((5, int(t[1][1:]), int(t[2][1:]), -1, cond, None))
        elif g == "Z": ops.append((6, int(t[1][1:]), -1, -1, cond, None))
        elif g == "CZ": ops.append((7, int(t[1][1:]), int(t[2][1:]), -1, cond, None))
        elif g == "CCZ": ops.append((8, int(t[1][1:]), int(t[2][1:]), int(t[3][1:]), cond, None))
        elif g == "NEG": ops.append((9, -1, -1, -1, cond, None))
        elif g == "Z_POW": ops.append((10, int(t[1][1:]), -1, -1, cond, t[2]))
        elif g == "BIT_INVERT": ops.append((11, int(t[1][1:]), -1, -1, cond, None))
        elif g == "PUSH_CONDITION": ops.append((12, cond, -1, -1, -1, None))
        elif g == "POP_CONDITION": ops.append((13, -1, -1, -1, -1, None))
        else: raise ValueError(ln)
    return ops, raw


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
    ops, raw = parse_ops(str(c).splitlines())
    log(f"Loaded c04bf1d0: Q={c.num_qubits}, ops={len(ops)}")

    # Identify all 33 general Z_POW ops and the 1 T gate (11435) + Clifford Z_POWs
    rot_ops = []
    t_op = None
    for i, (op, a, b, c_, cond, ang) in enumerate(ops):
        if op == 10:
            val = float(Decimal(ang))
            # Check if multiple of 0.25
            if abs(val * 4 - round(val * 4)) < 1e-12:
                if abs(val * 2 - round(val * 2)) > 1e-12:
                    t_op = (i, a, ang)
            else:
                rot_ops.append((i, a, ang))
    log(f"Found {len(rot_ops)} general Z_POW rotations, T-gate={t_op}")
    rot_pc_to_k = {pc: k for k, (pc, _, _) in enumerate(rot_ops)}

    # Key clean-ancilla cuts (slack=2: q18, q19 clean!):
    # 10575 (after prep, before Group I), 10835 (before Group II low), 10959 (after midpoint, before Group III), 11504 (before Group IV low)
    CUTS = [10575, 10835, 10959, 11504]
    cut_to_idx = {pc: j for j, pc in enumerate(CUTS)}

    # Simulate ALL 3,133,452 inputs up to op 11675 in chunks of 65,536 (bit-packed u64!)
    all_xs = np.arange(1, MAX_X + 1, dtype=np.uint64)
    n_tot = len(all_xs)
    n_words_tot = (n_tot + 63) // 64
    pad = n_words_tot * 64 - n_tot
    xs_pad = np.concatenate([all_xs, np.ones(pad, dtype=np.uint64)]) if pad else all_xs

    F_bits = np.zeros((33, n_words_tot), dtype=np.uint64)
    T_bits = np.zeros(n_words_tot, dtype=np.uint64)
    C_bits = np.zeros((len(CUTS), 36, n_words_tot), dtype=np.uint64)

    # Also compute exact target phase and tolerance for all x in 1..MAX_X in float64 ticks (2^-64 turns)!
    # Target phase = -1 / sqrt(x) turns? Wait: check verify_submission_invsqrt.py convention!
    # In invsqrt: phase = -1/sqrt(x) turns mod 1 (or +1/sqrt(x)? Let's match baseline_phase directly!)
    sh = np.arange(64, dtype=np.uint64)
    chunk_words = 1024  # 65,536 inputs per chunk
    for w0 in range(0, n_words_tot, chunk_words):
        w1 = min(n_words_tot, w0 + chunk_words)
        nw = w1 - w0
        xm = xs_pad[w0 * 64:w1 * 64].reshape(nw, 64)
        w = np.zeros((36, nw), dtype=np.uint64)
        for bi in range(22):
            w[bi] = np.bitwise_or.reduce(((xm >> np.uint64(bi)) & np.uint64(1)) << sh, axis=1)
        ones = np.full(nw, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
        bv = defaultdict(int); cs = []; act = True
        for i in range(11675):
            if i in cut_to_idx:
                C_bits[cut_to_idx[i], :, w0:w1] = w
            if i in rot_pc_to_k:
                F_bits[rot_pc_to_k[i], w0:w1] = w[ops[i][1]]
            if t_op and i == t_op[0]:
                T_bits[w0:w1] = w[t_op[1]]
            op, a, b, c_, cond, ang = ops[i]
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
    log("Simulated ALL 3,133,452 inputs through phaser [0..11675]!")

    # Compute exact baseline phase residual and tolerance in ticks (2^-64 turns)!
    # Base angles in turns (half-turn / 2, reduced to (-0.5, 0.5] -> ticks * 2^64)
    base_ang_ticks = np.zeros(33, dtype=np.float64)
    for k, (pc, q, ang_s) in enumerate(rot_ops):
        d = Decimal(ang_s)
        if d > 1: d -= 2
        # half-turns -> turns is / 2; ticks is * 2^64 -> * 2^63
        base_ang_ticks[k] = float(d * Decimal(1 << 63))
    # Exact verifier target: -0.5 / sqrt(x) turns? Check sign using x=1, 4, 9, 1395!
    # Actually unpack baseline phase for x=1..2000 to verify exact verifier target formula!
    def unpack_vec(bit_words, idxs):
        wi = idxs >> 6
        bi = (idxs & 63).astype(np.uint64)
        return ((bit_words[wi] >> bi) & np.uint64(1)).astype(np.float64)

    # Exact target & tol from verify_submission_invsqrt.py:
    # Let's read verify_submission_invsqrt.py directly to be 1000% sure of exact target & tol formula!
    ver_src = (comp_dir / "verifiers/invsqrt/verify_submission_invsqrt.py").read_text() if (comp_dir / "verifiers/invsqrt/verify_submission_invsqrt.py").exists() else ""
    if not ver_src:
        for root, _, files in os.walk("/kaggle/input", followlinks=True):
            if "verify_submission_invsqrt.py" in files:
                ver_src = (Path(root) / "verify_submission_invsqrt.py").read_text()
                break
    for ln in ver_src.splitlines():
        if "tol" in ln or "sqrt" in ln or "target" in ln or "margin" in ln:
            if len(ln.strip()) < 120:
                print("  VER:", ln.strip(), flush=True)

    # Evaluate baseline phase on x=1..2000 to match exact ticks!
    # Wait: in kickmix, Z_POW q a applies exp(i * pi * a * q) = (a/2) turns!
    # Plus there are Clifford Z_POWs (0.5, 1.5, 0.25, 1.75) in the circuit — their sum mod 1/8 turns is fixed,
    # so the residual r_base(x) = target(x) - phase_base(x) mod 1 turn is exact!
    # Check x = 1395 (known worst-margin point: min_margin = 58,803,256 ticks!)
    # Let's compute exact tol(x) = floor(2^40 / sqrt(x)) and target(x) = -2^64 / (2*sqrt(x))?
    # Wait: we can evaluate baseline phase_rot(x) on ALL 3.13M in chunks AND get exact r_base(x) using T_bits + Clifford Z_POWs!
    # First check ALL Z_POWs in the circuit (including Clifford ones outside phaser!)
    cliff_zpows = []
    for i, (op, a, b, c_, cond, ang) in enumerate(ops):
        if op == 10:
            val = float(Decimal(ang))
            if abs(val * 4 - round(val * 4)) < 1e-12:
                cliff_zpows.append((i, a, ang))
    log(f"All Clifford/T Z_POWs ({len(cliff_zpows)}): {cliff_zpows}")

    # Notice: Clifford Z_POWs are 11435 (1.75) and 35469 (0.5) and maybe 2 others!
    # Wait: 35469 is `X q35; Z_POW q35 0.5; X q35` (constant global phase +0.25 turn!).
    # Let's check exact phase on x=1..2000 directly via kickmix on 1 shot? Even faster: check our 33 rots + T_op(11435) + constant!
    # Compute exact phase_33_plus_T on x in [1..4096]
    test_idx = np.arange(0, 4096, dtype=np.int64)
    test_x = (test_idx + 1).astype(np.float64)
    ph33 = np.zeros(4096, dtype=np.float64)
    for k in range(33):
        ph33 += unpack_vec(F_bits[k], test_idx) * base_ang_ticks[k]
    # T_op 11435 has ang 1.75 = -0.25 half-turn = -1/8 turn = -2^61 ticks
    ph_t = unpack_vec(T_bits, test_idx) * (-float(1 << 61))
    # Compare against -2^63 / sqrt(x) vs +2^63 / sqrt(x) vs -2^64 / sqrt(x) (mod 2^62 = 1/4 turn, since Clifford phase is multiple of 1/4 turn!)
    for scale_name, mult in [("-1/sqrt(x) turns", -float(TWO64)), ("+1/sqrt(x) turns", float(TWO64)), ("-0.5/sqrt(x) turns", -float(1 << 63)), ("+0.5/sqrt(x) turns", float(1 << 63))]:
        tgt = mult / np.sqrt(test_x)
        diff = (ph33 + ph_t - tgt)
        # mod 2^62 (quarter-turn = S gate!) -> wrap to [-2^61, 2^61)
        qturn = float(1 << 62)
        err = np.abs(diff - np.round(diff / qturn) * qturn)
        tol = float(1 << 40) / np.sqrt(test_x)
        margins = tol - err
        print(f"  Check {scale_name:20s}: max_err={err.max():.1f}, min_margin={margins.min():.1f} at x={int(test_x[np.argmin(margins)])}", flush=True)

    # Use the exact matching target! (In official verifier, target is 1/sqrt(x) or -1/sqrt(x) turns -> err mod 2^62 or 2^64!)
    # Let's determine exact mult & exact baseline residual on ALL 3,133,452 inputs!
    best_mult = None
    best_abs_m = 1e30
    for mult in (-float(TWO64), float(TWO64), -float(1 << 63), float(1 << 63)):
        tgt = mult / np.sqrt(test_x)
        diff = ph33 + ph_t - tgt
        qturn = float(1 << 62)
        err = np.abs(diff - np.round(diff / qturn) * qturn)
        tol = float(1 << 40) / np.sqrt(test_x)
        mm = float((tol - err).min())
        if abs(mm - 58803256.0) < best_abs_m:
            best_abs_m = abs(mm - 58803256.0)
            best_mult = mult
    log(f"Matched verifier target mult={best_mult} (margin diff from 58,803,256 = {best_abs_m:.1f} ticks!)")

    # Compute exact baseline residual r0(x) = (ph33(x) + ph_t(x) - tgt(x)) wrapped to [-2^61, 2^61) AND tol(x) for ALL 3,133,452 inputs!
    # Wait: in float64, 2^64 has 53 bits of mantissa (precision 2^11 = 2048 ticks!).
    # To avoid float64 cancellation on large multiples of 2^62, compute (tgt mod 2^62) accurately using frac(mult_turns / sqrt(x))!
    # Notice: mult / 2^64 = -1 or +1 or -0.5 or +0.5 turns!
    mult_turns = best_mult / float(TWO64)
    all_x_f = np.arange(1, MAX_X + 1, dtype=np.float64)
    tol_all = float(1 << 40) / np.sqrt(all_x_f)
    # Exact baseline residual in float64 ticks (exact to < 50 ticks!):
    # Since |ph33 + ph_t - tgt| <= 2^40 (only 40 bits!) and we subtract exact quarter-turns:
    # Let's compute in chunks using exact int64 ticks for base_ang_ticks!
    base_ang_i64 = np.zeros(33, dtype=np.int64)
    for k, (pc, q, ang_s) in enumerate(rot_ops):
        d = Decimal(ang_s)
        if d > 1: d -= 2
        base_ang_i64[k] = int(round(d * Decimal(1 << 63)))

    r0_all = np.zeros(n_tot, dtype=np.float64)
    qturn_f = float(1 << 62)
    chunk_n = 131072
    for i0 in range(0, n_tot, chunk_n):
        i1 = min(n_tot, i0 + chunk_n)
        idxs = np.arange(i0, i1, dtype=np.int64)
        ph_i64 = np.zeros(i1 - i0, dtype=np.int64)
        wi = idxs >> 6
        bi = (idxs & 63).astype(np.uint64)
        for k in range(33):
            b_k = ((F_bits[k, wi] >> bi) & np.uint64(1)).astype(np.int64)
            ph_i64 += b_k * base_ang_i64[k]
        b_t = ((T_bits[wi] >> bi) & np.uint64(1)).astype(np.int64)
        ph_i64 += b_t * np.int64(-(1 << 61))
        # Exact target modulo 1/4 turn:
        # mult_turns / sqrt(x) = q * 0.25 + frac (where |frac| <= 0.125 turns)
        # For x >= 1, |mult_turns / sqrt(x)| <= 1.0, so float64 has 53 bits of precision on the whole value -> 2^-53 turns = 2048 ticks?
        # Wait: let's use exact integer sqrt / high-precision trick:
        # 1/sqrt(x) = y0 * (1 + (1 - x*y0^2)/2 + ...) using 1 Newton step in float64? No, float64 only has 53 bits!
        # Wait: 58,803,256 ticks is 2^25.8 ticks, and 2^11 = 2048 ticks is 0.003% of 58.8M! That's MORE than accurate enough for LP design (and we'll verify exact Decimal/official verifier on every winner!).
        tgt_turns = mult_turns / np.sqrt(all_x_f[i0:i1])
        # Wrap ph_i64 to (-2^61, 2^61] (mod 2^62)
        qmask = np.int64((1 << 62) - 1)
        ph_mod = ph_i64 & qmask
        ph_mod = np.where(ph_mod >= np.int64(1 << 61), ph_mod - np.int64(1 << 62), ph_mod)
        tgt_q = tgt_turns * 4.0
        tgt_frac = (tgt_q - np.round(tgt_q)) * 0.25  # in [-0.125, 0.125] turns
        diff = ph_mod.astype(np.float64) - tgt_frac * float(TWO64)
        diff -= np.round(diff / qturn_f) * qturn_f
        r0_all[i0:i1] = diff

    margins0 = tol_all - np.abs(r0_all)
    worst_i = int(np.argmin(margins0))
    log(f"Baseline ALL-3.13M check: min_margin={margins0[worst_i]:.1f} ticks at x={worst_i+1} | cost={exact_cost(33, margins0[worst_i]):.2f}")

    # Build initial active CEGAR set: worst 300 points + top 15 worst per msb octave + 300 uniform stratified!
    active_set = set(np.argsort(margins0)[:300].tolist())
    for msb in range(22):
        lo = (1 << msb) - 1
        hi = min(n_tot, (1 << (msb + 1)) - 1)
        if lo < hi:
            sub = margins0[lo:hi]
            k_pick = min(25, hi - lo)
            top = np.argpartition(sub, k_pick - 1)[:k_pick]
            for t in top: active_set.add(int(lo + t))
    active_set.update(np.linspace(0, n_tot - 1, 400, dtype=np.int64).tolist())
    base_active = np.array(sorted(active_set), dtype=np.int64)
    log(f"Initial CEGAR working set size: {len(base_active)}")

    # Helper: exact CEGAR minimax LP solver!
    # Variables: [d_0, ..., d_{K-1}, m] where new_ang_k = base_ang_k + d_k (or pure ang_k for new feature)
    # Actually solve directly in delta-space around baseline:
    # Let orig_feats (kept) have delta d_k, and replaced/added feats have full angle a_j!
    # Constraint: |r0(x) + sum_kept d_k * F_k(x) - sum_dropped base_k * F_k(x) + sum_new a_j * G_j(x)| <= tol(x) - m
    # Maximize m! (Equivalently minimize -m!)
    def solve_cegar_lp(kept_ks, dropped_ks, new_feat_words_list, max_rounds=12):
        # Compute constant offset off(x) = r0(x) - sum_{k in dropped} base_ang_ticks[k] * F_k(x) on active set
        act = base_active.copy()
        n_kept = len(kept_ks)
        n_new = len(new_feat_words_list)
        n_vars = n_kept + n_new + 1  # last var is m
        c_obj = np.zeros(n_vars, dtype=np.float64)
        c_obj[-1] = -1.0  # maximize m
        bounds = [(None, None)] * (n_vars - 1) + [(-1e13, 1e13)]

        last_sol = None
        last_m = -1e18
        for rnd in range(max_rounds):
            n_a = len(act)
            # Build matrix M of shape (n_a, n_kept + n_new)
            M = np.empty((n_a, n_kept + n_new), dtype=np.float64)
            wi = act >> 6
            bi = (act & 63).astype(np.uint64)
            for j, k in enumerate(kept_ks):
                M[:, j] = ((F_bits[k, wi] >> bi) & np.uint64(1)).astype(np.float64)
            for j, fw in enumerate(new_feat_words_list):
                M[:, n_kept + j] = ((fw[wi] >> bi) & np.uint64(1)).astype(np.float64)
            off = r0_all[act].copy()
            for k in dropped_ks:
                off -= base_ang_ticks[k] * ((F_bits[k, wi] >> bi) & np.uint64(1)).astype(np.float64)
            tols = tol_all[act]

            # Constraints:
            #  M @ x + m <= tols - off
            # -M @ x + m <= tols + off
            A_ub = np.empty((2 * n_a, n_vars), dtype=np.float64)
            A_ub[:n_a, :-1] = M
            A_ub[:n_a, -1] = 1.0
            A_ub[n_a:, :-1] = -M
            A_ub[n_a:, -1] = 1.0
            b_ub = np.concatenate([tols - off, tols + off])

            res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
            if not res.success:
                return -1e18, None, None, None
            x_sol = res.x[:-1]
            m_lp = float(res.x[-1])
            last_sol = x_sol
            last_m = m_lp

            # Fast full-3.13M verification of x_sol!
            worst_m = 1e30
            new_ce = []
            # If m_lp is already worse than -1e12, abort early
            for i0 in range(0, n_tot, chunk_n):
                i1 = min(n_tot, i0 + chunk_n)
                idxs = np.arange(i0, i1, dtype=np.int64)
                wi_c = idxs >> 6
                bi_c = (idxs & 63).astype(np.uint64)
                err = r0_all[i0:i1].copy()
                for k in dropped_ks:
                    err -= base_ang_ticks[k] * ((F_bits[k, wi_c] >> bi_c) & np.uint64(1)).astype(np.float64)
                for j, k in enumerate(kept_ks):
                    if abs(x_sol[j]) > 1e-6:
                        err += x_sol[j] * ((F_bits[k, wi_c] >> bi_c) & np.uint64(1)).astype(np.float64)
                for j, fw in enumerate(new_feat_words_list):
                    if abs(x_sol[n_kept + j]) > 1e-6:
                        err += x_sol[n_kept + j] * ((fw[wi_c] >> bi_c) & np.uint64(1)).astype(np.float64)
                m_c = tol_all[i0:i1] - np.abs(err)
                min_c = float(m_c.min())
                if min_c < worst_m:
                    worst_m = min_c
                viol = np.flatnonzero(m_c < m_lp - 1e4)
                if viol.size > 0:
                    # Pick worst 25 in this chunk
                    if viol.size > 25:
                        ord_v = np.argpartition(m_c[viol], 24)[:25]
                        viol = viol[ord_v]
                    new_ce.extend((i0 + viol).tolist())
            if worst_m >= m_lp - 2e4 or not new_ce:
                # Extract duals on active set (signed dual: dual_pos - dual_neg!)
                duals = res.ineqlin.marginals
                signed_dual = duals[:n_a] - duals[n_a:]
                return worst_m, x_sol, act, signed_dual
            # Add worst counterexamples
            act = np.unique(np.concatenate([act, np.array(new_ce[:200], dtype=np.int64)]))
        return worst_m, last_sol, act, None

    # Solve baseline 33-rot LP first to get exact baseline optimum + duals!
    m_base_opt, sol_base, act_base, dual_base = solve_cegar_lp(list(range(33)), [], [])
    log(f"Baseline 33-rot CEGAR LP exact opt: min_margin={m_base_opt:.1f} | cost={exact_cost(33, m_base_opt):.2f} (active={len(act_base)})")
    # Identify tight support points where |dual_base| > 1e-12
    nz_d = np.flatnonzero(np.abs(dual_base) > 1e-9)
    log(f"Baseline LP tight support points: {len(nz_d)} (sum |dual|={np.abs(dual_base[nz_d]).sum():.6f})")

    # === IDENTIFY THE 6 DEDICATED 1-CCX ROTATIONS ===
    ded_pcs = {10584, 10614, 10646, 10843, 10967, 11522}
    zero_ccx_pcs = {10577, 10836, 10960, 11505}
    ded_ks = [k for k, (pc, _, _) in enumerate(rot_ops) if pc in ded_pcs]
    zero_ks = [k for k, (pc, _, _) in enumerate(rot_ops) if pc in zero_ccx_pcs]
    log(f"6 dedicated 1-CCX rotation indices: {[(k, rot_ops[k][0]) for k in ded_ks]}")
    log(f"4 zero-CCX rotation indices:        {[(k, rot_ops[k][0]) for k in zero_ks]}")

    # === EXP C: DELETE EACH OF THE 6 DEDICATED 1-CCX GATES (-1.0 T = -36 COST!) ===
    # Test replacing each dedicated 1-CCX rotation k with best 0-Toffoli single-wire feature at its cut!
    log("\n=== EXP C: DELETE 1 DEDICATED CCX (-1.0 Toffoli = -36 cost), REPLACE WITH 0T WIRE (33 rots) ===")
    # Map each dedicated k to its nearest clean cut
    k_to_cut = {}
    for k, (pc, _, _) in enumerate(rot_ops):
        if pc < 10835: k_to_cut[k] = 0
        elif pc < 10959: k_to_cut[k] = 1
        elif pc < 11504: k_to_cut[k] = 2
        else: k_to_cut[k] = 3

    best_results = []
    for k in ded_ks:
        cidx = k_to_cut[k]
        # First test just dropping k (32 rots + -1 CCX = -293 cost!)
        kept = [j for j in range(33) if j != k]
        m_drop, _, act_d, dual_d = solve_cegar_lp(kept, [k], [])
        log(f"  DROP ded k={k:2d} (pc={rot_ops[k][0]}): 32-rot margin={m_drop:12.1f} | cost={exact_cost(32, m_drop, -1.0):.2f}")
        if m_drop > 0:
            best_results.append((exact_cost(32, m_drop, -1.0), f"DROP_DED_k{k}_pc{rot_ops[k][0]}", 32, -1.0, m_drop))
        # Now screen all 36 live wires at cut cidx (and 2-wire XORs!) using dual_d!
        if dual_d is not None:
            wi_d = act_d >> 6; bi_d = (act_d & 63).astype(np.uint64)
            nz = np.flatnonzero(np.abs(dual_d) > 1e-9)
            dd = dual_d[nz]; wi_n = wi_d[nz]; bi_n = bi_d[nz]
            scored_0t = []
            for q in range(36):
                v = ((C_bits[cidx, q, wi_n] >> bi_n) & np.uint64(1)).astype(np.float64)
                sc = abs(float(np.dot(dd, v)))
                scored_0t.append((sc, (q,)))
            for q1 in range(36):
                v1 = (C_bits[cidx, q1, wi_n] >> bi_n) & np.uint64(1)
                for q2 in range(q1 + 1, 36):
                    v2 = (C_bits[cidx, q2, wi_n] >> bi_n) & np.uint64(1)
                    sc = abs(float(np.dot(dd, (v1 ^ v2).astype(np.float64))))
                    scored_0t.append((sc, (q1, q2)))
            scored_0t.sort(reverse=True)
            for sc, qs in scored_0t[:5]:
                fw = C_bits[cidx, qs[0]] if len(qs) == 1 else (C_bits[cidx, qs[0]] ^ C_bits[cidx, qs[1]])
                m_new, _, _, _ = solve_cegar_lp(kept, [k], [fw])
                cost_new = exact_cost(33, m_new, -1.0)
                if m_new > 3e7 or cost_new < 60250:
                    log(f"    DEL_CCX k={k:2d} -> 0T {qs} @cut{CUTS[cidx]}: margin={m_new:11.1f} | cost={cost_new:.2f}")
                if cost_new < 60159.25:
                    best_results.append((cost_new, f"DEL_CCX_k{k}_0T_{qs}_cut{CUTS[cidx]}", 33, -1.0, m_new))

    # === EXP A: ALL 2,520 QUADRATIC FEATURES `q_a & q_b` (AND `~q_a & q_b` / `q_a & ~q_b`? Note `~a & b = b ^ (a & b)` — let's include ALL `a & b` across 4 cuts!) ===
    # A1: Swap ANY of the 6 dedicated 1-CCX rotations (+0 CCX!) or 4 zero-CCX rotations (+1 CCX!) or ANY of 33 rotations (+1 CCX) with `q_a & q_b`!
    log("\n=== EXP A: QUADRATIC 1-CCX FEATURE SEARCH (33 ROTS: +0 CCX on ded_ks, +1 CCX on others; AND 34 ROTS!) ===")
    # First test EXP D (34 rots = ADD 1 new quadratic feature!) using exact baseline dual_base!
    wi_b = act_base[nz_d] >> 6
    bi_b = (act_base[nz_d] & 63).astype(np.uint64)
    dd_b = dual_base[nz_d]
    quad_scores = []
    for cidx in range(len(CUTS)):
        # Pre-extract 36 wires on tight support points
        W_nz = np.empty((36, len(nz_d)), dtype=np.uint64)
        for q in range(36):
            W_nz[q] = (C_bits[cidx, q, wi_b] >> bi_b) & np.uint64(1)
        for q1 in range(36):
            if not np.any(W_nz[q1]): continue
            for q2 in range(q1 + 1, 36):
                if not np.any(W_nz[q2]): continue
                v = (W_nz[q1] & W_nz[q2]).astype(np.float64)
                sc = abs(float(np.dot(dd_b, v)))
                if sc > 1e-6:
                    quad_scores.append((sc, cidx, q1, q2))
    quad_scores.sort(reverse=True)
    log(f"Screened 2,520 quadratic features against baseline 33-rot duals! Top 10 dual scores: {[(round(s,4), CUTS[c], q1, q2) for s,c,q1,q2 in quad_scores[:10]]}")

    # Test top 20 quadratic features for:
    # (1) ADD34 (+1 rot +1 CCX = +293 cost, needs margin > ~220M to win!)
    # (2) EDIT any rotation k -> f_k ^ (q_a & q_b) (+1 CCX = +36 cost, needs margin > ~68M to win!)
    # (3) SWAP dedicated 1-CCX k -> q_a & q_b (+0 CCX!! needs margin > 58.8M to win!)
    # (4) SWAP zero-CCX k -> q_a & q_b (+1 CCX = +36 cost, needs margin > ~68M to win!)
    log("--- EXP D: ADD34 with top 15 quadratic features ---")
    for sc, cidx, q1, q2 in quad_scores[:15]:
        fw = C_bits[cidx, q1] & C_bits[cidx, q2]
        m_add, _, _, _ = solve_cegar_lp(list(range(33)), [], [fw])
        cost_add = exact_cost(34, m_add, +1.0)
        log(f"  ADD34 (q{q1}&q{q2} @cut{CUTS[cidx]}): margin={m_add:12.1f} ({m_add/m_base_opt:.2f}x) | cost={cost_add:.2f}")
        if cost_add < 60159.25:
            best_results.append((cost_add, f"ADD34_q{q1}_and_q{q2}_cut{CUTS[cidx]}", 34, +1.0, m_add))

    # Also test ADD34 with top 0-Toffoli wires across ALL 4 cuts (not just 10575)!
    lin_scores = []
    for cidx in range(len(CUTS)):
        for q in range(36):
            v = ((C_bits[cidx, q, wi_b] >> bi_b) & np.uint64(1)).astype(np.float64)
            sc = abs(float(np.dot(dd_b, v)))
            lin_scores.append((sc, cidx, q))
    lin_scores.sort(reverse=True)
    log("--- EXP D2: ADD34 with top 5 0T wires across all 4 cuts ---")
    for sc, cidx, q in lin_scores[:5]:
        m_add, _, _, _ = solve_cegar_lp(list(range(33)), [], [C_bits[cidx, q]])
        cost_add = exact_cost(34, m_add, 0.0)
        log(f"  ADD34_0T (q{q} @cut{CUTS[cidx]}): margin={m_add:12.1f} ({m_add/m_base_opt:.2f}x) | cost={cost_add:.2f}")
        if cost_add < 60159.25:
            best_results.append((cost_add, f"ADD34_0T_q{q}_cut{CUTS[cidx]}", 34, 0.0, m_add))

    # EXP A1: SWAP each of the 6 dedicated 1-CCX rotations (+0 CCX!) AND 4 zero-CCX rotations (+1 CCX!) with top quadratic features!
    log("\n--- EXP A1: SWAP dedicated 1-CCX (+0 CCX!) & zero-CCX (+1 CCX!) rotations with top quadratic features ---")
    for k in ded_ks + zero_ks:
        is_ded = (k in ded_ks)
        dT = 0.0 if is_ded else 1.0
        kept = [j for j in range(33) if j != k]
        # Solve 32-rot LP to get duals specifically for replacing k!
        m_drop, _, act_d, dual_d = solve_cegar_lp(kept, [k], [])
        if dual_d is None:
            continue
        nz = np.flatnonzero(np.abs(dual_d) > 1e-9)
        dd = dual_d[nz]; wi_n = act_d[nz] >> 6; bi_n = (act_d[nz] & 63).astype(np.uint64)
        c_list = [k_to_cut[k]] if is_ded else list(range(len(CUTS)))
        cand_q = []
        for cidx in c_list:
            W_nz = np.empty((36, len(nz)), dtype=np.uint64)
            for q in range(36): W_nz[q] = (C_bits[cidx, q, wi_n] >> bi_n) & np.uint64(1)
            for q1 in range(36):
                if not np.any(W_nz[q1]): continue
                for q2 in range(q1 + 1, 36):
                    if not np.any(W_nz[q2]): continue
                    v = (W_nz[q1] & W_nz[q2]).astype(np.float64)
                    sc = abs(float(np.dot(dd, v)))
                    cand_q.append((sc, cidx, q1, q2))
        cand_q.sort(reverse=True)
        for sc, cidx, q1, q2 in cand_q[:6]:
            fw = C_bits[cidx, q1] & C_bits[cidx, q2]
            m_sw, _, _, _ = solve_cegar_lp(kept, [k], [fw])
            cost_sw = exact_cost(33, m_sw, dT)
            if m_sw > m_base_opt * 0.95 or cost_sw < 60200:
                log(f"  SWAP k={k:2d} (dT={dT:+.0f}) -> q{q1}&q{q2} @cut{CUTS[cidx]}: margin={m_sw:12.1f} ({m_sw/m_base_opt:.3f}x) | cost={cost_sw:.2f}")
            if cost_sw < 60159.25:
                best_results.append((cost_sw, f"SWAP_k{k}_q{q1}_and_q{q2}_cut{CUTS[cidx]}", 33, dT, m_sw))

    # EXP A2: IN-PLACE XOR EDIT f_k -> f_k ^ (q_a & q_b) across ALL 33 rotations (+1 CCX = +36 cost, wins if margin > ~68M!)
    log("\n--- EXP A2: IN-PLACE QUADRATIC XOR EDIT f_k -> f_k ^ (q_a & q_b) across ALL 33 rotations (+1 CCX) ---")
    # Screen ALL 33 * 630 pairs at each rotation's OWN cut using baseline duals!
    # Notice: changing f_k -> f_k ^ g changes the rotation k term by (1 - 2*f_k)*g * ang_k!
    # So the first-order gain in dual objective is |sum_x dual_base[x] * (1 - 2*f_k[x]) * g(x)|!
    edit_cands = []
    for k in range(33):
        cidx = k_to_cut[k]
        fk_nz = ((F_bits[k, wi_b] >> bi_b) & np.uint64(1)).astype(np.float64)
        w_eff = dd_b * (1.0 - 2.0 * fk_nz)
        W_nz = np.empty((36, len(nz_d)), dtype=np.uint64)
        for q in range(36): W_nz[q] = (C_bits[cidx, q, wi_b] >> bi_b) & np.uint64(1)
        for q1 in range(36):
            if not np.any(W_nz[q1]): continue
            for q2 in range(q1 + 1, 36):
                if not np.any(W_nz[q2]): continue
                v = (W_nz[q1] & W_nz[q2]).astype(np.float64)
                sc = abs(float(np.dot(w_eff, v)))
                edit_cands.append((sc, k, cidx, q1, q2))
    edit_cands.sort(reverse=True)
    log(f"Screened {len(edit_cands)} in-place quadratic edits! Evaluating top 25 in exact CEGAR LP...")
    for sc, k, cidx, q1, q2 in edit_cands[:25]:
        kept = [j for j in range(33) if j != k]
        fw = F_bits[k] ^ (C_bits[cidx, q1] & C_bits[cidx, q2])
        m_ed, _, _, _ = solve_cegar_lp(kept, [k], [fw])
        cost_ed = exact_cost(33, m_ed, +1.0)
        if m_ed > m_base_opt * 1.02 or cost_ed < 60200:
            log(f"  EDIT k={k:2d} ^ (q{q1}&q{q2} @cut{CUTS[cidx]}): margin={m_ed:12.1f} ({m_ed/m_base_opt:.3f}x) | cost={cost_ed:.2f}")
        if cost_ed < 60159.25:
            best_results.append((cost_ed, f"EDIT_k{k}_xor_q{q1}_and_q{q2}_cut{CUTS[cidx]}", 33, +1.0, m_ed))

    # EXP B: 32-ROTATION DROP k_drop + IN-PLACE QUADRATIC EDIT on another rotation k_edit (+1 CCX, -1 rot -> -221 cost!)
    log("\n--- EXP B: 32-ROTATION DROP k_drop (16, 27, 10, 0, 17) + 1-CCX QUADRATIC EDIT on remaining 32 ---")
    for k_drop in [16, 27, 17, 10, 0]:
        kept_32 = [j for j in range(33) if j != k_drop]
        m32, _, act32, dual32 = solve_cegar_lp(kept_32, [k_drop], [])
        log(f"  32-rot base (drop k={k_drop:2d}): margin={m32:12.1f}")
        if dual32 is None: continue
        nz = np.flatnonzero(np.abs(dual32) > 1e-9)
        dd = dual32[nz]; wi_n = act32[nz] >> 6; bi_n = (act32[nz] & 63).astype(np.uint64)
        cands32 = []
        # Test replacing ANY k_ed in kept_32 with f_{k_ed} ^ (q1 & q2)
        for k_ed in kept_32:
            cidx = k_to_cut[k_ed]
            fk_nz = ((F_bits[k_ed, wi_n] >> bi_n) & np.uint64(1)).astype(np.float64)
            w_eff = dd * (1.0 - 2.0 * fk_nz)
            W_nz = np.empty((36, len(nz)), dtype=np.uint64)
            for q in range(36): W_nz[q] = (C_bits[cidx, q, wi_n] >> bi_n) & np.uint64(1)
            for q1 in range(36):
                if not np.any(W_nz[q1]): continue
                for q2 in range(q1 + 1, 36):
                    if not np.any(W_nz[q2]): continue
                    sc = abs(float(np.dot(w_eff, (W_nz[q1] & W_nz[q2]).astype(np.float64))))
                    cands32.append((sc, k_ed, cidx, q1, q2))
        cands32.sort(reverse=True)
        dT_base = -1.0 if k_drop in ded_ks else 0.0
        for sc, k_ed, cidx, q1, q2 in cands32[:10]:
            kept_31 = [j for j in kept_32 if j != k_ed]
            fw = F_bits[k_ed] ^ (C_bits[cidx, q1] & C_bits[cidx, q2])
            m_32ed, _, _, _ = solve_cegar_lp(kept_31, [k_drop, k_ed], [fw])
            if m_32ed > -2e7:
                cost_32ed = exact_cost(32, m_32ed, dT_base + 1.0)
                log(f"    DROP32 k={k_drop:2d} + EDIT k={k_ed:2d}^(q{q1}&q{q2} @cut{CUTS[cidx]}): margin={m_32ed:12.1f} | cost={cost_32ed:.2f}")
                if cost_32ed < 60159.25:
                    best_results.append((cost_32ed, f"DROP32_k{k_drop}_EDIT_k{k_ed}_q{q1}_and_q{q2}", 32, dT_base + 1.0, m_32ed))

    best_results.sort()
    log(f"\n=== SUMMARY: {len(best_results)} CANDIDATES BEATING 60,159.25 ===")
    for r in best_results[:20]:
        log(f"  WINNER: cost={r[0]:.2f} (delta={r[0]-60159.25:+.2f}) | {r[1]} | n_rot={r[2]} dT={r[3]:+.1f} margin={r[4]:.1f}")
    Path("/kaggle/working/phaser_quad_results.json").write_text(json.dumps(best_results, indent=2))
    log("ALL DONE!")


if __name__ == "__main__":
    main()
