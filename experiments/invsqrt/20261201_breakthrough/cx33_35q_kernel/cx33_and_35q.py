"""Fast Kaggle CPU Dual-Attack Kernel:
Part A: Exhaustive All-33-Rotation 0-Toffoli CX Basis Search (f_k -> f_k ^ q_a, f_k ^ q_a ^ q_b,
        and 33->32 drop + CX edit across ALL 33 rotations at their EXACT op_k cuts!).
Part B: Exact True-Liveness 36Q -> 35Q Peak-Interval & Single-Wire Parking/Recompute Audit on c04bf1d0!
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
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
    raw_ops = []
    for ln in lines:
        t = ln.split()
        if not t or t[0] in ("REGISTER", "APPEND_TO_REGISTER"):
            continue
        raw_ops.append(ln)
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
    return parsed, raw_ops


def unpack_bits(packed_u64, n):
    return np.unpackbits(packed_u64.view(np.uint8), bitorder="little")[:n]


def tper(m, nrot):
    return 0.56 * math.log2(nrot * (2.0 ** 64) / (math.pi * m)) + 5.3


def solve_lp_fast(err0, tol, bits, init_idx, full_certify=False, rounds=6):
    """Fast HiGHS LP on init_idx (and optionally full all-3.13M constraint generation!)."""
    K = bits.shape[0]
    act = set(init_idx.tolist())
    best_m = -1e30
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
        res = linprog(cvec, A_ub=A, b_ub=b, bounds=[(-2.0 ** 44, 2.0 ** 44)] * K + [(None, None)], method="highs")
        if res.status != 0:
            return -1e30, None, None
        last_res = res
        last_idx = idx
        if not full_certify:
            return float(res.x[-1]), res, idx
        dv = np.round(res.x[:K])
        err = err0.copy()
        for k in range(K):
            if dv[k]:
                err += dv[k] * bits[k]
        marg = tol - np.abs(err)
        mmin = float(marg.min())
        if mmin > best_m:
            best_m = mmin
        viol = np.argsort(marg)[:12000]
        new = [int(i) for i in viol if int(i) not in act]
        if not new or marg[viol[0]] >= res.x[-1] - 2 * K:
            break
        act.update(new)
    return best_m, last_res, last_idx


def run_part_b_35q_liveness(parsed, raw_ops):
    log("\n=== PART B: EXACT TRUE-LIVENESS 36Q -> 35Q STRUCTURAL AUDIT ===")
    n_ops = len(parsed)
    nq = 36
    # Track exact qubit birth/death intervals on the full circuit (including conditional ops!):
    # A qubit starts live at 0 for q0..q21 (inputs), dead for q22..q35 (ancillas).
    # Whenever a non-conditional HMR resets q -> |0>, the interval ENDS at the LAST op before HMR that touched q!
    # Wait: if an HMR is conditional, q might NOT be reset on the other branch, so only UNCONDITIONAL HMR definitely resets q!
    # Also track last read/write per interval, and which ops are pure diagonal reads (Z/CZ/CCZ)!
    intervals = []  # (q, birth, death, n_ops, n_non_diag, n_toff, ended_by_hmr)
    cur_birth = [0 if q < 22 else -1 for q in range(nq)]
    cur_last = [0 if q < 22 else -1 for q in range(nq)]
    cur_nops = [0] * nq
    cur_nondiag = [0] * nq
    cur_ntoff = [0] * nq

    depth = 0
    for idx, (op, a, b, c, cond) in enumerate(parsed):
        if op == 12: depth += 1; continue
        elif op == 13: depth -= 1; continue
        is_cond = (depth > 0) or (cond >= 0)

        qs = []
        is_diag = False
        is_toff = False
        if op == 0: qs = [a]
        elif op in (1, 2): qs = [a, b]
        elif op in (3, 4): qs = [a, b, c]; is_toff = True
        elif op == 5:  # HMR q=a
            if not is_cond:
                if cur_birth[a] >= 0:
                    intervals.append((a, cur_birth[a], max(cur_last[a], idx), cur_nops[a], cur_nondiag[a], cur_ntoff[a], True))
                cur_birth[a] = -1; cur_last[a] = -1; cur_nops[a] = 0; cur_nondiag[a] = 0; cur_ntoff[a] = 0
                continue
            else:
                qs = [a]
        elif op == 6: qs = [a]; is_diag = True
        elif op == 7: qs = [a, b]; is_diag = True
        elif op == 8: qs = [a, b, c]; is_diag = True; is_toff = True
        elif op == 10: qs = [a]; is_diag = True

        for q in qs:
            if cur_birth[q] < 0:
                cur_birth[q] = idx
            cur_last[q] = idx
            cur_nops[q] += 1
            if not is_diag:
                cur_nondiag[q] += 1
            if is_toff:
                cur_ntoff[q] += 1

    # Close surviving intervals at n_ops (q0..q21 must survive!)
    for q in range(nq):
        if cur_birth[q] >= 0:
            intervals.append((q, cur_birth[q], n_ops if q < 22 else cur_last[q], cur_nops[q], cur_nondiag[q], cur_ntoff[q], False))

    # Build true live occupancy curve (using [birth, death] where death = actual HMR or last touch!)
    # Check BOTH:
    # (1) Strict HMR-to-HMR occupancy: live during [birth, death]
    # (2) Early-HMR / Tight-Death occupancy: live during [birth, last_touch_before_HMR] (wait: if an HMR sits idle after last touch, it could be moved earlier!)
    diff_strict = np.zeros(n_ops + 2, dtype=np.int32)
    for q, b, d, _, _, _, _ in intervals:
        diff_strict[b] += 1
        diff_strict[d + 1] -= 1
    occ_strict = np.cumsum(diff_strict[:n_ops + 1])

    # Also compute true-liveness where we separate last_touch vs HMR_idx!
    # Re-scan to get exact last_touch BEFORE each unconditional HMR
    live_touch_intervals = []
    cb = [0 if q < 22 else -1 for q in range(nq)]
    cl = [0 if q < 22 else -1 for q in range(nq)]
    cl_nd = [0 if q < 22 else -1 for q in range(nq)]
    depth = 0
    for idx, (op, a, b, c, cond) in enumerate(parsed):
        if op == 12: depth += 1; continue
        elif op == 13: depth -= 1; continue
        is_cond = (depth > 0) or (cond >= 0)
        if op == 5 and not is_cond:
            if cb[a] >= 0:
                live_touch_intervals.append((a, cb[a], cl[a], idx, cl_nd[a]))
            cb[a] = -1; cl[a] = -1; cl_nd[a] = -1
            continue
        qs = []
        is_diag = op in (6, 7, 8, 10)
        if op in (0, 5, 6, 10): qs = [a]
        elif op in (1, 2, 7): qs = [a, b]
        elif op in (3, 4, 8): qs = [a, b, c]
        for q in qs:
            if cb[q] < 0:
                cb[q] = idx
            cl[q] = idx
            if not is_diag:
                cl_nd[q] = idx
    for q in range(nq):
        if cb[q] >= 0:
            live_touch_intervals.append((q, cb[q], n_ops if q < 22 else cl[q], n_ops, n_ops if q < 22 else cl_nd[q]))

    diff_tight = np.zeros(n_ops + 2, dtype=np.int32)
    diff_nondiag = np.zeros(n_ops + 2, dtype=np.int32)
    for q, b, lt, hmr_i, lnd in live_touch_intervals:
        diff_tight[b] += 1
        diff_tight[lt + 1] -= 1
        if lnd >= b:
            diff_nondiag[b] += 1
            diff_nondiag[lnd + 1] -= 1
    occ_tight = np.cumsum(diff_tight[:n_ops + 1])
    occ_nd = np.cumsum(diff_nondiag[:n_ops + 1])

    log(f"Occupancy max: strict={occ_strict.max()} (ops@36={int((occ_strict==36).sum())}), "
        f"tight_last_touch={occ_tight.max()} (ops@36={int((occ_tight==36).sum())}), "
        f"non_diag_only={occ_nd.max()} (ops@36={int((occ_nd==36).sum())})")

    # Count contiguous 36-live peaks in occ_tight!
    peaks = []
    in_p = False
    p0 = 0
    for i in range(n_ops + 1):
        if occ_tight[i] == 36 and not in_p:
            in_p = True; p0 = i
        elif occ_tight[i] < 36 and in_p:
            in_p = False; peaks.append((p0, i - 1))
    if in_p:
        peaks.append((p0, n_ops))
    log(f"Tight 36-live peaks: {len(peaks)} contiguous intervals! First 10: {peaks[:10]}, Last 10: {peaks[-10:]}")

    # Group tight 36-live peaks by 2000-op region!
    reg_cnt = Counter()
    for p0, p1 in peaks:
        reg_cnt[(p0 // 2000) * 2000] += 1
    log(f"Tight 36-live peaks by 2000-op region: {sorted(reg_cnt.items())}")

    # Find intervals that could be HMR'd earlier (big idle gap `hmr_i - lt > 200` crossing a 36-live peak!)
    early_hmr_cands = []
    for q, b, lt, hmr_i, lnd in live_touch_intervals:
        if hmr_i < n_ops and hmr_i - lt > 20:
            # Check how many ops in (lt..hmr_i) have occ_strict == 36!
            ov = int((occ_strict[lt + 1:hmr_i] == 36).sum())
            if ov > 0:
                early_hmr_cands.append((ov, q, b, lt, hmr_i))
    early_hmr_cands.sort(reverse=True)
    log(f"Idle-before-HMR intervals crossing strict-36Q peaks: {len(early_hmr_cands)} (top 10: {early_hmr_cands[:10]})")

    # Find which LONG-LIVED qubit intervals cross the MOST tight-36Q peaks while having the FEWEST touches!
    # (Candidates for 1-wire parking/recomputation!)
    park_cands = []
    for q, b, lt, hmr_i, lnd in live_touch_intervals:
        crossed = [(p0, p1) for p0, p1 in peaks if b <= p1 and lt >= p0]
        if len(crossed) >= 20:
            # Count how many ops touch q between first crossed peak and last crossed peak
            lo_c, hi_c = crossed[0][0], crossed[-1][1]
            touches = 0
            nondiag_t = 0
            toff_t = 0
            for idx in range(lo_c, hi_c + 1):
                op, a, b_, c_, cond = parsed[idx]
                qs = []
                if op in (0, 5, 6, 10): qs = [a]
                elif op in (1, 2, 7): qs = [a, b_]
                elif op in (3, 4, 8): qs = [a, b_, c_]
                if q in qs:
                    touches += 1
                    if op not in (6, 7, 8, 10):
                        nondiag_t += 1
                    if op in (3, 4, 8):
                        toff_t += 1
            park_cands.append((len(crossed), touches, nondiag_t, toff_t, q, b, lt))
    park_cands.sort(key=lambda x: (-x[0], x[1]))
    log(f"Long-lived intervals crossing >=20 tight-36Q peaks (top 20 by coverage/fewest touches):")
    for ncr, nt, nd, ntf, q, b, lt in park_cands[:20]:
        log(f"  q{q:02d} [{b:5d}..{lt:5d}]: crosses {ncr:3d}/{len(peaks)} peaks | touches={nt:4d} (nondiag={nd:4d}, toff={ntf:3d})")


def main():
    comp_dir, sub_zip = locate_assets()
    sys.path.insert(0, str(comp_dir / "kickmix"))
    import kickmix as km

    with ZipFile(sub_zip) as zf:
        Path("/tmp/c04bf1d0.kmb").write_bytes(zf.read("invsqrt.kmb"))
    c = km.Circuit.from_file("/tmp/c04bf1d0.kmb")
    lines = str(c).splitlines()
    parsed, raw_ops = parse_fast(lines)
    log(f"Loaded c04bf1d0: Q={c.num_qubits}, ops={len(parsed)}")

    # Run Part B first (takes 1 second!)
    run_part_b_35q_liveness(parsed, raw_ops)

    # === PART A: EXHAUSTIVE ALL-33-ROTATION 0T-CX BASIS SEARCH ===
    log("\n=== PART A: EXHAUSTIVE ALL-33-ROTATION 0T-CX BASIS SEARCH ===")
    gen_ops = [(i, a, c) for i, (op, a, b, c, cond) in enumerate(parsed) if op == 10 and b == 1]
    assert len(gen_ops) == 33
    gen_op_idx_to_k = {op_i: k for k, (op_i, _, _) in enumerate(gen_ops)}
    gen_ticks = [c - (1 << 64) if c >= (1 << 63) else c for _, _, c in gen_ops]
    gen_qs = [a for _, a, _ in gen_ops]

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

    # Simulate 0..11675 once across ALL 3,133,452 inputs, recording:
    # - err0 (int64)
    # - gen_bits (33, MAX_X) uint8
    # - mask_at_rot (33, MAX_X) uint64 (ALL 36 live wire values at the EXACT op index of each of the 33 rotations!)
    t_sim = time.time()
    err0 = np.empty(MAX_X, dtype=np.int64)
    gen_bits = np.empty((33, MAX_X), dtype=np.uint8)
    mask_at_rot = np.zeros((33, MAX_X), dtype=np.uint64)
    stop_cut = 11675
    chunk_sz = 131072
    shifts = np.arange(64, dtype=np.uint64)

    for s in range(0, MAX_X, chunk_sz):
        e = min(MAX_X, s + chunk_sz)
        n = e - s
        xs = np.arange(s + 1, e + 1, dtype=np.uint64)
        n_words = (n + 63) // 64
        w = np.zeros((36, n_words), dtype=np.uint64)
        pad = n_words * 64 - n
        xs_pad = np.concatenate([xs, np.zeros(pad, dtype=np.uint64)]) if pad else xs
        xs_mat = xs_pad.reshape(n_words, 64)
        for bi in range(22):
            w[bi] = np.bitwise_or.reduce(((xs_mat >> np.uint64(bi)) & np.uint64(1)) << shifts, axis=1)
        ones = np.full(n_words, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
        bv = defaultdict(int)
        cstack = []
        act = True
        phase_half = np.zeros(n_words, dtype=np.uint64)
        zp_list = []

        for idx in range(stop_cut):
            if idx in gen_op_idx_to_k:
                rk = gen_op_idx_to_k[idx]
                m_chunk = np.zeros(n, dtype=np.uint64)
                for q in range(36):
                    bq = unpack_bits(w[q], n)
                    if bq.any():
                        m_chunk |= (bq.astype(np.uint64) << np.uint64(q))
                mask_at_rot[rk, s:e] = m_chunk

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
            elif op == 6: phase_half ^= w[a]
            elif op == 7: phase_half ^= (w[a] & w[b])
            elif op == 8: phase_half ^= (w[a] & w[b] & w[c_])
            elif op == 9: phase_half ^= ones
            elif op == 10: zp_list.append((b, c_, w[a].copy()))
            elif op == 11: bv[a] ^= 1

        # Wait: add any Clifford phase_half AFTER 11675? On b=0 skeleton, is there ANY phase_half after 11675?
        # Let's check! Actually, let's also finish phase_half for idx in 11675..len(parsed) on a quick sanity check,
        # OR notice in cegar_phaser_v1 we ran the whole circuit to 35471 in 3.1s! Let's run to len(parsed) here too!
        for idx in range(stop_cut, len(parsed)):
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
    base_rot_teq = 33 * tper(base_m, 33) / 4.0
    log(f"Full 3.13M sim + 33-cut snapshots done in {time.time()-t_sim:.1f}s! base_m={base_m:.0f}, rot_Teq={base_rot_teq:.4f}")

    # Fast active working set of 20,000 tightest inputs for super-fast LP screening (~0.25s per LP!)
    tight_20k = np.argsort(marg0)[:20000]
    m_b, res_b, idx_b = solve_lp_fast(err0_f, tol_f, gen_bits, tight_20k, full_certify=True, rounds=6)
    duals = res_b.ineqlin.marginals
    n_act = len(idx_b)
    w_s = duals[n_act:] - duals[:n_act]
    nz = np.flatnonzero(np.abs(w_s) > 1e-7)
    sup_idx = idx_b[nz]
    sup_w = w_s[nz]
    log(f"Baseline full-certified LP: m={m_b:.1f}, dual support={len(nz)} inputs!")

    # Screen ALL 33 rotations k=0..32 for:
    # (1) In-place 1-wire CX: f_k -> f_k ^ q_a  (33 * 35 = 1,155 candidates!)
    # (2) In-place 2-wire CX: f_k -> f_k ^ q_a ^ q_b  (33 * 595 = 19,635 candidates!)
    # (3) Full replacement at cut op_k: f_k -> q_a or q_a ^ q_b (for small rotations k where |angle| < 1e-5!)
    # Wait: how does replacing column k (`f_k -> f_new`) affect LP optimum to first order?
    # Note: in the optimal LP, the reduced cost of column k is 0 (`w_s . f_k = 0`)!
    # Wait: changing f_k -> f_new WITHOUT changing theta_k shifts err by theta_k * (f_new - f_k)!!
    # So the FIRST-ORDER MARGIN GAIN for a small/medium rotation k is proportional to:
    #   |w_s . f_new|  (if we re-optimize theta_k freely!) — ONLY works when replacing f_k doesn't blow up
    #   the other 3.13M inputs, which is true for:
    #     - ALL rotations when `f_new` is close to `f_k` (e.g. `f_k ^ q_a` where `q_a` is SPARSE, like q20/q28/q32/q33!), OR
    #     - ANY rotation `k` when `theta_k` is small (so `f_k` can change globally)!
    # THEREFORE, let's check TWO exact complementary screens:
    # Screen 1 (ALL 33 rotations x sparse wires & all single wires `f_k ^ q_a` directly by fast 20k LP!):
    # Wait: testing ALL 33 * 35 = 1,155 pairs via 5,000-row LP would take 3 min, so let's pre-filter by:
    #   (a) |w_s . (f_k ^ q_a)| > 0.05  (dual score!) AND
    #   (b) for large rotations (|ticks| > 1e12), require `q_a` is sparse (`p1 < 0.05` or `p1 > 0.95`) OR test top-30 by dual score!
    log("Screening ALL 33 rotations x (35 1-wire + 595 2-wire CX edits) against LP duals...")
    cands_33 = []  # (dual_score, k, mode, qs)
    for k in range(33):
        fk_sup = gen_bits[k, sup_idx].astype(np.int8)
        m_sup = mask_at_rot[k, sup_idx]
        qk = gen_qs[k]
        # Precompute wire bits on sup_idx
        ws_sup = {q: ((m_sup >> np.uint64(q)) & np.uint64(1)).astype(np.int8) for q in range(36) if q != qk}
        # 1-wire XOR: f_k ^ q_a
        for q1, v1 in ws_sup.items():
            fnew = fk_sup ^ v1
            sc = abs(float(np.dot(sup_w, fnew)))
            # Wait: also check if `f_k` changed at ALL on sup_idx and check sign alignment with theta_k!
            # When we keep theta_k near gen_ticks[k], delta_err = gen_ticks[k] * (fnew - fk_sup),
            # so directional gain = np.dot(sup_w, gen_ticks[k] * (fnew - fk_sup))!
            dg = float(np.dot(sup_w, (fnew - fk_sup))) * (1.0 if gen_ticks[k] > 0 else -1.0)
            cands_33.append((max(sc, dg), sc, dg, k, "XOR1", (q1,)))
        # 2-wire XOR: f_k ^ q_a ^ q_b (keep top 3 per k!)
        best2 = []
        qlist = sorted(ws_sup.keys())
        for i1, q1 in enumerate(qlist):
            v1 = fk_sup ^ ws_sup[q1]
            for q2 in qlist[i1 + 1:]:
                fnew = v1 ^ ws_sup[q2]
                sc = abs(float(np.dot(sup_w, fnew)))
                dg = float(np.dot(sup_w, (fnew - fk_sup))) * (1.0 if gen_ticks[k] > 0 else -1.0)
                best2.append((max(sc, dg), sc, dg, k, "XOR2", (q1, q2)))
        best2.sort(key=lambda x: -x[0])
        cands_33.extend(best2[:3])

    # Sort by score, prioritizing small/medium rotations (which can actually adapt) AND top overall!
    # Also include ALL 33 rotations' #1 best XOR1 and #1 best XOR2!
    by_k_best = []
    for k in range(33):
        ks = [c for c in cands_33 if c[3] == k]
        ks.sort(key=lambda x: -x[0])
        by_k_best.extend(ks[:2])
    # Deduplicate and also take top 30 among the 12 smallest rotations (|ticks| < 1e12)
    small_ks = sorted(range(33), key=lambda k: abs(gen_ticks[k]))[:12]
    small_cands = [c for c in cands_33 if c[3] in small_ks]
    small_cands.sort(key=lambda x: -x[0])

    seen_t = set()
    to_eval = []
    for c_item in small_cands[:35] + by_k_best:
        key = (c_item[3], c_item[4], c_item[5])
        if key not in seen_t:
            seen_t.add(key)
            to_eval.append(c_item)
    log(f"Testing {len(to_eval)} top 0T-CX edits across ALL 33 rotations via fast LP (and full 3.13M cert if > baseline!)")

    # Fast 15k screening subset (tightest 15k + 5k random)
    rng = np.random.default_rng(999)
    screen_idx = np.unique(np.concatenate([np.argsort(marg0)[:15000], rng.integers(0, MAX_X, size=5000)]))

    winners = []
    for sc_max, sc, dg, k, mode, qs in to_eval:
        # Construct modified column k
        if mode == "XOR1":
            g = ((mask_at_rot[k] >> np.uint64(qs[0])) & np.uint64(1)).astype(np.uint8)
        else:
            g = (((mask_at_rot[k] >> np.uint64(qs[0])) ^ (mask_at_rot[k] >> np.uint64(qs[1]))) & np.uint64(1)).astype(np.uint8)
        fnew_full = gen_bits[k] ^ g
        # Adjust err0 so the LP starts from the exact new phase (removing old gen_ticks[k]*f_k + adding gen_ticks[k]*fnew_full!)
        err_mod = err0_f + float(gen_ticks[k]) * (fnew_full.astype(np.float64) - gen_bits[k].astype(np.float64))
        bits_mod = gen_bits.copy()
        bits_mod[k] = fnew_full
        m_sc, _, _ = solve_lp_fast(err_mod, tol_f, bits_mod, screen_idx, full_certify=False)
        if m_sc > base_m * 1.002:
            # Certify on ALL 3,133,452 inputs!
            m_full, _, _ = solve_lp_fast(err_mod, tol_f, bits_mod, screen_idx, full_certify=True, rounds=6)
            if m_full > base_m:
                rot_teq = 33 * tper(m_full, 33) / 4.0
                dT = rot_teq - base_rot_teq
                log(f"  >>> 0T-CX WINNER! k={k:2d} (op {gen_ops[k][0]}) {mode} {qs} | "
                    f"m={m_full:,.0f} ({m_full/base_m:.4f}x) | dT={dT:+.4f} (36Q cost={36*dT:+.2f})!!")
                winners.append((m_full, k, mode, qs, dT))
            else:
                log(f"  [screen pass -> full fail] k={k:2d} {mode} {qs}: m_sc={m_sc:,.0f} -> m_full={m_full:,.0f}")

    log(f"Part A (33-rot 0T-CX in-place) winners beating baseline: {len(winners)}")

    # ALSO test: DROP rot[k] for the 4 smallest rotations (k in [16, 27, 10, 0]) + 0T-CX edit on ANY other j != k!
    log("\n=== PART A2: 33 -> 32 ROTATION DROP + 0T-CX EDIT CHECK ===")
    for k_drop in [16, 27, 10, 0]:
        err_d = err0_f - float(gen_ticks[k_drop]) * gen_bits[k_drop].astype(np.float64)
        keep = [j for j in range(33) if j != k_drop]
        m_d, res_d, idx_d = solve_lp_fast(err_d, tol_f, gen_bits[keep], screen_idx, full_certify=True, rounds=5)
        log(f"  DROP k={k_drop:2d} (op {gen_ops[k_drop][0]}, |t|={abs(gen_ticks[k_drop]):,d}): 32-rot max margin = {m_d:,.0f} ticks")
        if res_d is not None:
            d32 = res_d.ineqlin.marginals
            na = len(idx_d)
            ws32 = d32[na:] - d32[:na]
            nz32 = np.flatnonzero(np.abs(ws32) > 1e-7)
            s_idx = idx_d[nz32]
            s_w = ws32[nz32]
            # Check if ANY single 0T-CX edit `f_j -> f_j ^ q_a` on the 8 smallest remaining rotations flips m_d > 0!
            best_sub = []
            for pos_j, j in enumerate(keep):
                if abs(gen_ticks[j]) > 2e12:
                    continue
                fj_s = gen_bits[j, s_idx].astype(np.int8)
                mj_s = mask_at_rot[j, s_idx]
                qj = gen_qs[j]
                for q1 in range(36):
                    if q1 == qj: continue
                    v1 = ((mj_s >> np.uint64(q1)) & np.uint64(1)).astype(np.int8)
                    sc = abs(float(np.dot(s_w, fj_s ^ v1)))
                    best_sub.append((sc, pos_j, j, q1))
            best_sub.sort(key=lambda x: -x[0])
            for sc, pos_j, j, q1 in best_sub[:6]:
                g = ((mask_at_rot[j] >> np.uint64(q1)) & np.uint64(1)).astype(np.uint8)
                fn = gen_bits[j] ^ g
                em = err_d + float(gen_ticks[j]) * (fn.astype(np.float64) - gen_bits[j].astype(np.float64))
                bm = gen_bits[keep].copy()
                bm[pos_j] = fn
                m_try, _, _ = solve_lp_fast(em, tol_f, bm, screen_idx, full_certify=False)
                if m_try > 0:
                    m_full, _, _ = solve_lp_fast(em, tol_f, bm, screen_idx, full_certify=True, rounds=6)
                    log(f"    >>> 32-ROT HIT! drop k={k_drop}, edit j={j} ^ q{q1}: m_screen={m_try:,.0f}, m_full={m_full:,.0f}!!")
                elif m_try > m_d + 5e6:
                    log(f"    [32-rot gain] drop k={k_drop}, edit j={j} ^ q{q1}: m={m_d:,.0f} -> {m_try:,.0f}")

    log("DUAL-ATTACK KERNEL COMPLETE!")


if __name__ == "__main__":
    main()
