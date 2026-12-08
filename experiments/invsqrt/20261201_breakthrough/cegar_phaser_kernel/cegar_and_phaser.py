"""Kaggle CPU Triple-Mission Breakthrough Kernel:
Mission 1: Exact All-3,133,452-Input CEGAR for hmr_b1387 (diagnose the 29 failing words, run exact CEGAR!).
Mission 2: Dump complete Phaser ops [10540..11675] & analyze duplicate CCXs (87 CCX + 12 CSWAP).
Mission 3: Full-domain (3,133,452 inputs) Error Anatomy + Global 0T-CX Parity & 1T-CCX Phaser Swap/Drop LP!
"""
from __future__ import annotations

import hashlib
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

B1387_EDITS_49 = [
    (24024, []), (24024, [2]), (24024, [4]), (24024, [14]), (24024, [24]),
    (24024, [2, 22]), (24024, [2, 24]), (24024, [4, 13]), (24024, [5, 13]),
    (24024, [5, 22]), (24024, [14, 34]), (24024, [24, 22]), (24024, [24, 34]),
    (24024, [26, 2]), (24024, [26, 4]), (24306, [2, 23]), (24306, [5, 23]),
    (24306, [24, 23]), (24310, [30, 2]), (24310, [30, 5]), (24310, [30, 24]),
    (24314, [35, 2]), (24314, [35, 5]), (24314, [35, 24]), (24318, [27, 2]),
    (24318, [27, 5]), (24318, [27, 24]), (24322, [34, 2]), (24322, [34, 5]),
    (24322, [34, 24]), (24326, [2, 14]), (24326, [4, 14]), (24368, [14, 22]),
    (24377, [23]), (24377, [4, 23]), (24377, [5, 23]), (24377, [14, 23]),
    (24386, [30, 5]), (24386, [30, 14]), (24386, [30, 23]), (24396, [13, 35]),
    (24396, [14, 35]), (24396, [30, 35]), (24482, [14, 22]), (24482, [24, 22]),
    (24491, [14, 23]), (24491, [24, 23]), (24500, [14, 30]), (24500, [24, 30]),
]


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def locate_assets():
    comp_dir = None
    sub_zip = None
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
        if g == "X":
            parsed.append((0, int(t[1][1:]), -1, -1, cond))
        elif g == "CX":
            parsed.append((1, int(t[1][1:]), int(t[2][1:]), -1, cond))
        elif g == "SWAP":
            parsed.append((2, int(t[1][1:]), int(t[2][1:]), -1, cond))
        elif g == "CCX":
            parsed.append((3, int(t[1][1:]), int(t[2][1:]), int(t[3][1:]), cond))
        elif g == "CSWAP":
            parsed.append((4, int(t[1][1:]), int(t[2][1:]), int(t[3][1:]), cond))
        elif g == "HMR":
            parsed.append((5, int(t[1][1:]), int(t[2][1:]), -1, cond))
        elif g == "Z":
            parsed.append((6, int(t[1][1:]), -1, -1, cond))
        elif g == "CZ":
            parsed.append((7, int(t[1][1:]), int(t[2][1:]), -1, cond))
        elif g == "CCZ":
            parsed.append((8, int(t[1][1:]), int(t[2][1:]), int(t[3][1:]), cond))
        elif g == "NEG":
            parsed.append((9, -1, -1, -1, cond))
        elif g == "Z_POW":
            ang = Fraction(t[2])
            q = int(t[1][1:])
            # exact ticks (uint64 mod 2^64): ang * 2^63
            num = ang.numerator * (1 << 63)
            ticks = (num // ang.denominator) & M64
            # round to nearest if non-dyadic
            rem = num % ang.denominator
            if 2 * rem >= ang.denominator:
                ticks = (ticks + 1) & M64
            is_gen = int((ang * 4) % 1 != 0)
            parsed.append((10, q, is_gen, ticks, cond))
        elif g == "BIT_INVERT":
            parsed.append((11, int(t[1][1:]), -1, -1, cond))
        elif g == "PUSH_CONDITION":
            parsed.append((12, cond, -1, -1, -1))
        elif g == "POP_CONDITION":
            parsed.append((13, -1, -1, -1, -1))
        else:
            raise ValueError(ln)
    return parsed, raw_ops


def unpack_bits(packed_u64, n):
    return np.unpackbits(packed_u64.view(np.uint8), bitorder="little")[:n]


def sim_b0_eval_witness_and_phase(parsed, xs_chunk, edits_by_cut, record_cuts=(10542, 10575), nq=36):
    """Simulate b=0 skeleton on xs_chunk:
    - Computes exact total phase ticks (uint64) + 33 general Z_POW firing bits!
    - Records wire snapshots at `record_cuts`!
    - Evaluates exact target `q30` right BEFORE op 24023 (hmr_b1387) vs `edits_by_cut`!
    """
    n = len(xs_chunk)
    n_words = (n + 63) // 64
    w = np.zeros((nq, n_words), dtype=np.uint64)
    pad = n_words * 64 - n
    xs_pad = np.concatenate([xs_chunk, np.zeros(pad, dtype=np.uint64)]) if pad else xs_chunk
    xs_mat = xs_pad.reshape(n_words, 64)
    shifts = np.arange(64, dtype=np.uint64)
    for b in range(22):
        bits = (xs_mat >> np.uint64(b)) & np.uint64(1)
        w[b] = np.bitwise_or.reduce(bits << shifts, axis=1)

    ones = np.full(n_words, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    bv = defaultdict(int)
    cstack = []
    active = True

    phase_half = np.zeros(n_words, dtype=np.uint64)  # mod-2 half-turns (2^63 ticks)
    zpow_ticks = []  # (is_gen, ticks_u64, packed_bits)
    snaps = {}
    t1387 = None
    w1387 = np.zeros(n_words, dtype=np.uint64)
    rec_set = set(record_cuts)

    for idx, (op, a, b, c, cond) in enumerate(parsed):
        if idx in rec_set:
            snaps[idx] = w.copy()
        if idx == 24023:
            t1387 = w[30].copy()
        if idx in edits_by_cut:
            for qs in edits_by_cut[idx]:
                if len(qs) == 0:
                    w1387 ^= ones
                elif len(qs) == 1:
                    w1387 ^= w[qs[0]]
                else:
                    w1387 ^= (w[qs[0]] & w[qs[1]])

        if op == 12:
            cstack.append(bool(bv[a]))
            active = all(cstack)
            continue
        elif op == 13:
            cstack.pop()
            active = all(cstack) if cstack else True
            continue
        if not active or (cond >= 0 and not bv[cond]):
            continue

        if op == 0:
            w[a] ^= ones
        elif op == 1:
            w[b] ^= w[a]
        elif op == 2:
            tmp = w[a].copy(); w[a] = w[b]; w[b] = tmp
        elif op == 3:
            w[c] ^= (w[a] & w[b])
        elif op == 4:
            diff = (w[b] ^ w[c]) & w[a]; w[b] ^= diff; w[c] ^= diff
        elif op == 5:
            w[a][:] = 0; bv[b] = 0
        elif op == 6:
            phase_half ^= w[a]
        elif op == 7:
            phase_half ^= (w[a] & w[b])
        elif op == 8:
            phase_half ^= (w[a] & w[b] & w[c])
        elif op == 9:
            phase_half ^= ones
        elif op == 10:
            zpow_ticks.append((b, c, w[a].copy()))
        elif op == 11:
            bv[a] ^= 1

    # Compute total phase (uint64 ticks) and packed general-rotation bits
    total_ph = unpack_bits(phase_half, n).astype(np.uint64) * np.uint64(1 << 63)
    gen_bits = []
    for is_gen, ticks, pk in zpow_ticks:
        ub = unpack_bits(pk, n)
        if ticks:
            total_ph += ub.astype(np.uint64) * np.uint64(ticks)
        if is_gen:
            gen_bits.append(ub)

    diff1387 = unpack_bits(t1387 ^ w1387, n)
    return total_ph, np.stack(gen_bits, axis=0), snaps, diff1387


def collect_zcz_on_xs(parsed, xs_arr, cut_lo, cut_hi, nq=36):
    """Exact bit-packed Z+CZ columns on xs_arr across [cut_lo..cut_hi] + target t1387 at op 24023."""
    n = len(xs_arr)
    n_words = (n + 63) // 64
    w = np.zeros((nq, n_words), dtype=np.uint64)
    pad = n_words * 64 - n
    xs_pad = np.concatenate([xs_arr, np.zeros(pad, dtype=np.uint64)]) if pad else xs_arr
    xs_mat = xs_pad.reshape(n_words, 64)
    shifts = np.arange(64, dtype=np.uint64)
    for b in range(22):
        bits = (xs_mat >> np.uint64(b)) & np.uint64(1)
        w[b] = np.bitwise_or.reduce(bits << shifts, axis=1)
    valid_last = np.uint64((1 << (n % 64)) - 1) if (n % 64) else np.uint64(0xFFFFFFFFFFFFFFFF)
    ones = np.full(n_words, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    ones[-1] &= valid_last

    bv = defaultdict(int)
    cstack = []
    active = True
    t1387 = None

    seen = {}
    cols = []  # (cut, qs, vec_u64)

    def add_col(cut, qs, vec):
        v = vec.copy()
        v[-1] &= valid_last
        if not np.any(v):
            return
        key = v.tobytes()
        if key not in seen:
            seen[key] = (cut, qs)
            cols.append((cut, qs, v))

    # Track current wire version hash to only emit changed pairs
    w_key = [w[q].tobytes() for q in range(nq)]

    for idx, (op, a, b, c, cond) in enumerate(parsed):
        if idx == 24023:
            t1387 = w[30].copy()
            t1387[-1] &= valid_last
        if idx == cut_lo:
            add_col(cut_lo, [], ones)
            for q in range(nq):
                add_col(cut_lo, [q], w[q])
            for q1 in range(nq):
                for q2 in range(q1 + 1, nq):
                    add_col(cut_lo, [q1, q2], w[q1] & w[q2])
        if idx > cut_hi:
            break

        if op == 12:
            cstack.append(bool(bv[a])); active = all(cstack); continue
        elif op == 13:
            cstack.pop(); active = all(cstack) if cstack else True; continue
        if not active or (cond >= 0 and not bv[cond]):
            continue

        touched = []
        if op == 0:
            w[a] ^= ones; touched = [a]
        elif op == 1:
            w[b] ^= w[a]; touched = [b]
        elif op == 2:
            tmp = w[a].copy(); w[a] = w[b]; w[b] = tmp; touched = [a, b]
        elif op == 3:
            w[c] ^= (w[a] & w[b]); touched = [c]
        elif op == 4:
            diff = (w[b] ^ w[c]) & w[a]; w[b] ^= diff; w[c] ^= diff; touched = [b, c]
        elif op == 5:
            w[a][:] = 0; bv[b] = 0; touched = [a]
        elif op == 11:
            bv[a] ^= 1

        next_cut = idx + 1
        if cut_lo < next_cut <= cut_hi and touched:
            for q in touched:
                w[q][-1] &= valid_last
                nk = w[q].tobytes()
                if nk != w_key[q]:
                    w_key[q] = nk
                    add_col(next_cut, [q], w[q])
                    for q2 in range(nq):
                        if q2 != q:
                            add_col(next_cut, [min(q, q2), max(q, q2)], w[q] & w[q2])

    return t1387, cols


def gf2_solve_cpu(cols, target):
    """Exact bit-packed GF(2) span test & witness extraction using Python big-ints!"""
    # Convert uint64 vectors to Python ints (super fast XOR in CPython!)
    def to_int(v):
        return int.from_bytes(v.tobytes(), "little")

    t_int = to_int(target)
    basis = {}  # msb -> (vec_int, comb_mask_int)
    for ci, (cut, qs, vec) in enumerate(cols):
        v = to_int(vec)
        comb = 1 << ci
        while v:
            p = v.bit_length() - 1
            if p in basis:
                bv, bm = basis[p]
                v ^= bv
                comb ^= bm
            else:
                basis[p] = (v, comb)
                break
    # Reduce target
    v = t_int
    comb = 0
    while v:
        p = v.bit_length() - 1
        if p in basis:
            bv, bm = basis[p]
            v ^= bv
            comb ^= bm
        else:
            return False, len(basis), None
    # Extract chosen columns
    edits = []
    m = comb
    while m:
        lsb = m & -m
        ci = lsb.bit_length() - 1
        edits.append((cols[ci][0], cols[ci][1]))
        m ^= lsb
    return True, len(basis), edits


def tper(m, nrot):
    return 0.56 * math.log2(nrot * (2.0 ** 64) / (math.pi * m)) + 5.3


def solve_lp_full(err0, tol, bits, start=100000, rounds=8):
    """Exact all-3,133,452-input max-min margin HiGHS LP (constraint generation)."""
    K = bits.shape[0]
    m0 = tol - np.abs(err0)
    act = set(np.argsort(m0)[:start].tolist())
    best_m = -1e30
    best_dv = np.zeros(K)
    last_res = None
    last_idx = None
    for rnd in range(rounds):
        idx = np.array(sorted(act), dtype=np.int64)
        Bm = bits[:, idx].T.astype(np.float64)
        n = len(idx)
        A = np.vstack([
            np.hstack([Bm, np.ones((n, 1))]),
            np.hstack([-Bm, np.ones((n, 1))]),
        ])
        b = np.concatenate([tol[idx] - err0[idx], tol[idx] + err0[idx]])
        cvec = np.zeros(K + 1)
        cvec[-1] = -1.0
        res = linprog(cvec, A_ub=A, b_ub=b, bounds=[(-2.0 ** 44, 2.0 ** 44)] * K + [(None, None)], method="highs")
        if res.status != 0:
            return -1e30, None, None, None
        last_res = res
        last_idx = idx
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
        viol = np.argsort(marg)[:15000]
        new = [int(i) for i in viol if int(i) not in act]
        if not new or marg[viol[0]] >= res.x[-1] - 2 * K:
            break
        act.update(new)
    return best_m, best_dv, last_res, last_idx


def main():
    comp_dir, sub_zip = locate_assets()
    sys.path.insert(0, str(comp_dir / "kickmix"))
    import kickmix as km

    with ZipFile(sub_zip) as zf:
        kmb_bytes = zf.read("invsqrt.kmb")
    Path("/tmp/c04bf1d0.kmb").write_bytes(kmb_bytes)
    circ = km.Circuit.from_file("/tmp/c04bf1d0.kmb")
    lines = str(circ).splitlines()
    parsed, raw_ops = parse_fast(lines)
    log(f"Loaded c04bf1d0: Q={circ.num_qubits}, ops={len(parsed)}")

    # === MISSION 2: Save complete Phaser [10540..11675] ops for exact study! ===
    phaser_txt = "\n".join(f"{i:5d}: {raw_ops[i]}" for i in range(10540, 11675))
    Path("/kaggle/working/phaser_ops_10540_11675.txt").write_text(phaser_txt + "\n")
    log(f"Saved complete Phaser [10540..11675] ({11675-10540} ops) to phaser_ops_10540_11675.txt")

    # === MISSION 1 & 3 DATA: Full-domain (3,133,452 inputs) exact pass ===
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
    log(f"Computed exact target & tol in {time.time()-t_ref:.1f}s")

    edits_map = defaultdict(list)
    for cut, qs in B1387_EDITS_49:
        edits_map[cut].append(qs)

    t_sim = time.time()
    err0 = np.empty(MAX_X, dtype=np.int64)
    gen_bits_all = np.empty((33, MAX_X), dtype=np.uint8)
    mask_10542 = np.zeros(MAX_X, dtype=np.uint64)
    mask_10575 = np.zeros(MAX_X, dtype=np.uint64)
    fail_1387_xs = []

    chunk_sz = 131072
    for s in range(0, MAX_X, chunk_sz):
        e = min(MAX_X, s + chunk_sz)
        xs = np.arange(s + 1, e + 1, dtype=np.uint64)
        n = e - s
        ph, gb, snaps, d1387 = sim_b0_eval_witness_and_phase(parsed, xs, edits_map, (10542, 10575))
        err0[s:e] = (ph - target[s:e]).view(np.int64)
        gen_bits_all[:, s:e] = gb
        for q in range(36):
            b0 = unpack_bits(snaps[10542][q], n).astype(np.uint64)
            if b0.any():
                mask_10542[s:e] |= (b0 << np.uint64(q))
            b1 = unpack_bits(snaps[10575][q], n).astype(np.uint64)
            if b1.any():
                mask_10575[s:e] |= (b1 << np.uint64(q))
        bad = np.flatnonzero(d1387)
        if len(bad):
            fail_1387_xs.extend((s + 1 + bad).tolist())

    log(f"Full 3,133,452-input pass done in {time.time()-t_sim:.1f}s!")
    log(f"=== MISSION 1: b1387 49-edit witness failures on ALL 3.13M: {len(fail_1387_xs)} inputs! ===")
    log(f"  Sample failing xs (first 40): {fail_1387_xs[:40]}")
    if fail_1387_xs:
        f_arr = np.array(fail_1387_xs, dtype=np.int64)
        log(f"  min={f_arr.min()}, max={f_arr.max()}, msb_hist={dict(Counter(int(x).bit_length()-1 for x in fail_1387_xs))}")

    # Run EXACT CEGAR for hmr_b1387 on [24024..25000] and [24024..26800]!
    rng = np.random.default_rng(777)
    base_xs = np.unique(np.concatenate([
        np.arange(1, 2049, dtype=np.uint64),
        rng.integers(2049, MAX_X + 1, size=6144, dtype=np.uint64),
        np.array(fail_1387_xs[:2048], dtype=np.uint64),
    ]))
    for cut_hi in [24550, 25500, 28000, 35471]:
        t_c = time.time()
        t1387_sub, cols = collect_zcz_on_xs(parsed, base_xs, 24024, cut_hi)
        ok, rank_c, edits = gf2_solve_cpu(cols, t1387_sub)
        log(f"  [CEGAR b1387 cut_hi={cut_hi:5d}] n_xs={len(base_xs)}, unique_cols={len(cols):,}, rank={rank_c:,}, SOLVED={ok} ({time.time()-t_c:.1f}s)")
        if ok:
            log(f"    >>> FOUND CEGAR SOLUTION with {len(edits)} edits! Checking ALL 3,133,452 inputs...")
            em2 = defaultdict(list)
            for ct, qs in edits:
                em2[ct].append(qs)
            rem_fail = []
            for s in range(0, MAX_X, chunk_sz):
                e = min(MAX_X, s + chunk_sz)
                xs = np.arange(s + 1, e + 1, dtype=np.uint64)
                _, _, _, d2 = sim_b0_eval_witness_and_phase(parsed, xs, em2, ())
                bad = np.flatnonzero(d2)
                if len(bad):
                    rem_fail.extend((s + 1 + bad).tolist())
            log(f"    >>> ALL-3.13M CHECK of CEGAR solution: remaining failures = {len(rem_fail)} (sample: {rem_fail[:15]})!")
            if len(rem_fail) == 0:
                Path("/kaggle/working/b1387_cegar_exact_witness.json").write_text(json.dumps({"edits": edits}, indent=2))
                break
            else:
                base_xs = np.unique(np.concatenate([base_xs, np.array(rem_fail[:1024], dtype=np.uint64)]))
                break
        if cut_hi >= 28000 and not ok:
            log("    >>> PROVED MATHEMATICALLY INFEASIBLE IN Z+CZ FOR hmr_b1387 ON THESE EXACT COUNTEREXAMPLES!")
            break

    # === MISSION 3: Full-Domain Error Anatomy & Global 0T-CX / 1T-CCX Phaser LP ===
    log("\n=== MISSION 3: Full-Domain Error Anatomy ===")
    tol_f = tol.astype(np.float64)
    err0_f = err0.astype(np.float64)
    marg0 = tol_f - np.abs(err0_f)
    log(f"Baseline: min_margin = {marg0.min():.0f} at x = {int(np.argmin(marg0))+1}, max |err|/tol = {(np.abs(err0_f)/tol_f).max():.6f}")
    base_cost_rot = 33 * tper(float(marg0.min()), 33) / 4.0
    log(f"Baseline rotation T-eq/shot = {base_cost_rot:.4f} (36Q rot cost = {36*base_cost_rot:.2f})")

    # Top 30 worst-margin inputs!
    worst_idx = np.argsort(marg0)[:30]
    print("\n--- TOP 30 WORST-MARGIN INPUTS ---", flush=True)
    for r_i, idx in enumerate(worst_idx):
        x = int(idx) + 1
        msb = x.bit_length() - 1
        q20 = int((mask_10575[idx] >> np.uint64(20)) & np.uint64(1))
        q28 = int((mask_10575[idx] >> np.uint64(28)) & np.uint64(1))
        q32 = int((mask_10575[idx] >> np.uint64(32)) & np.uint64(1))
        q33 = int((mask_10575[idx] >> np.uint64(33)) & np.uint64(1))
        print(f"  #{r_i+1:2d}: x={x:7d} (msb={msb:2d}, m={x/(1<<msb):.5f}) | q20={q20} q28={q28} q32={q32} q33={q33} | "
              f"err0={err0[idx]:+14,d} | tol={tol[idx]:14,d} | margin={int(marg0[idx]):12,d} | ratio={abs(err0[idx])/tol[idx]:.6f}", flush=True)

    # Margin by msb(x)
    print("\n--- MIN MARGIN BY MSB(x) ---", flush=True)
    xs_all = np.arange(1, MAX_X + 1, dtype=np.int64)
    msb_all = np.floor(np.log2(xs_all.astype(np.float64))).astype(np.int32)
    for b in range(22):
        m_sub = marg0[msb_all == b]
        if len(m_sub):
            xi = int(np.flatnonzero(msb_all == b)[np.argmin(m_sub)]) + 1
            print(f"  msb={b:2d} (n={len(m_sub):7,d}): min_margin={m_sub.min():14,.0f} (at x={xi:7d}, tol={tol[xi-1]:14,d}, err={err0[xi-1]:+14,d})", flush=True)

    # Collect exact general Z_POW angles
    gen_ticks = []
    gen_ops = []
    for i, (op, a, b, c, cond) in enumerate(parsed):
        if op == 10 and b == 1:
            t_signed = c - (1 << 64) if c >= (1 << 63) else c
            gen_ticks.append(t_signed)
            gen_ops.append((i, a))

    # Extract LP dual weights on:
    # (1) Baseline 33 rots
    m_base, dv_base, res_base, idx_base = solve_lp_full(err0_f, tol_f, gen_bits_all, start=80000, rounds=6)
    log(f"Baseline 33-rot LP converged: m={m_base:.1f}")
    # Extract signed dual weights on active constraints!
    # A_ub has 2*n rows: top n are +err <= tol - m, bottom n are -err <= tol - m.
    # In scipy HiGHS, res.ineqlin.marginals <= 0 for upper bounds; dual weight w_i = (-dual_pos_i) - (-dual_neg_i) = dual_neg_i - dual_pos_i!
    duals = res_base.ineqlin.marginals
    n_act = len(idx_base)
    w_signed = duals[n_act:] - duals[:n_act]  # signed weight: positive means adding +1 helps!
    nz_d = np.flatnonzero(np.abs(w_signed) > 1e-7)
    log(f"Baseline LP active dual support: {len(nz_d)} inputs! Top dual xs: {[(int(idx_base[k])+1, f'{w_signed[k]:+.4f}') for k in nz_d[:12]]}")

    # (2) Drop rot[16] (smallest rotation, -2^-35 = -242.6M ticks!)
    # Remove rot[16]'s contribution from err0!
    k16 = 16
    err_no16 = err0_f - float(gen_ticks[k16]) * gen_bits_all[k16].astype(np.float64)
    keep32 = [j for j in range(33) if j != k16]
    m_no16, dv_no16, res_no16, idx_no16 = solve_lp_full(err_no16, tol_f, gen_bits_all[keep32], start=80000, rounds=6)
    log(f"DROP rot[16] (op {gen_ops[k16][0]}, ticks={gen_ticks[k16]:,d}) -> 32-rot LP max margin = {m_no16:,.1f} ticks!")
    duals16 = res_no16.ineqlin.marginals
    n16 = len(idx_no16)
    w16 = duals16[n16:] - duals16[:n16]
    nz16 = np.flatnonzero(np.abs(w16) > 1e-7)
    log(f"Drop-rot16 LP active dual support: {len(nz16)} inputs! Top dual xs: {[(int(idx_no16[k])+1, f'{w16[k]:+.4f}') for k in nz16[:12]]}")

    # (3) Price ALL 1-wire, 2-wire XOR, 3-wire XOR (0T CX!) AND 2-wire AND (1T CCX!)
    # at cut 10575 AND t=0 (raw x_0..x_21!) against BOTH w_signed (baseline) AND w16 (drop rot16)!
    def price_dictionary(mask_arr, q_list, idx_sup, w_sup, label):
        sub_m = mask_arr[idx_sup]
        cols_w = {q: ((sub_m >> np.uint64(q)) & np.uint64(1)).astype(np.int8) for q in q_list}
        best_cx = []
        best_and = []
        # 1-wire
        for q in q_list:
            sc = abs(float(np.dot(w_sup, cols_w[q])))
            best_cx.append((sc, ("1W", (q,))))
        # 2-wire XOR & AND
        for i1, q1 in enumerate(q_list):
            v1 = cols_w[q1]
            for q2 in q_list[i1 + 1:]:
                v2 = cols_w[q2]
                sc_x = abs(float(np.dot(w_sup, v1 ^ v2)))
                best_cx.append((sc_x, ("2XOR", (q1, q2))))
                sc_a = abs(float(np.dot(w_sup, v1 & v2)))
                best_and.append((sc_a, ("2AND", (q1, q2))))
                sc_a1 = abs(float(np.dot(w_sup, (1 - v1) & v2)))
                best_and.append((sc_a1, ("2AND_N1", (q1, q2))))
                sc_a2 = abs(float(np.dot(w_sup, v1 & (1 - v2))))
                best_and.append((sc_a2, ("2AND_N2", (q1, q2))))
        # 3-wire XOR
        for i1, q1 in enumerate(q_list):
            v1 = cols_w[q1]
            for i2, q2 in enumerate(q_list[i1 + 1:], i1 + 1):
                v12 = v1 ^ cols_w[q2]
                for q3 in q_list[i2 + 1:]:
                    sc = abs(float(np.dot(w_sup, v12 ^ cols_w[q3])))
                    best_cx.append((sc, ("3XOR", (q1, q2, q3))))
        best_cx.sort(key=lambda x: -x[0])
        best_and.sort(key=lambda x: -x[0])
        log(f"  [PRICE {label}] Top 5 0T-CX: {[(round(s,4), tag) for s, tag in best_cx[:5]]}")
        log(f"  [PRICE {label}] Top 5 1T-AND: {[(round(s,4), tag) for s, tag in best_and[:5]]}")
        return best_cx[:8], best_and[:8]

    act_qs_10575 = [q for q in range(36) if ((mask_10575 >> np.uint64(q)) & np.uint64(1)).any()]
    act_qs_10542 = [q for q in range(36) if ((mask_10542 >> np.uint64(q)) & np.uint64(1)).any()]
    x_mask_0 = xs_all.astype(np.uint64)
    qs_0 = list(range(22))

    # Price against drop-rot16 duals (for SWAPPING rot[16] -> candidate, keeping 33 rots!)
    cx16_75, and16_75 = price_dictionary(mask_10575, act_qs_10575, idx_no16[nz16], w16[nz16], "DROP16 @ 10575")
    cx16_42, and16_42 = price_dictionary(mask_10542, act_qs_10542, idx_no16[nz16], w16[nz16], "DROP16 @ 10542")
    cx16_0, and16_0 = price_dictionary(x_mask_0, qs_0, idx_no16[nz16], w16[nz16], "DROP16 @ t=0")

    # Also price against baseline 33-rot duals (for adding as 34th OR swapping a tiny rot!)
    cx33_75, and33_75 = price_dictionary(mask_10575, act_qs_10575, idx_base[nz_d], w_signed[nz_d], "BASE33 @ 10575")
    cx33_0, and33_0 = price_dictionary(x_mask_0, qs_0, idx_base[nz_d], w_signed[nz_d], "BASE33 @ t=0")

    def eval_feat(mask_arr, spec):
        kind, qs = spec
        if kind == "1W":
            return ((mask_arr >> np.uint64(qs[0])) & np.uint64(1)).astype(np.uint8)
        elif kind == "2XOR":
            return (((mask_arr >> np.uint64(qs[0])) ^ (mask_arr >> np.uint64(qs[1]))) & np.uint64(1)).astype(np.uint8)
        elif kind == "3XOR":
            return (((mask_arr >> np.uint64(qs[0])) ^ (mask_arr >> np.uint64(qs[1])) ^ (mask_arr >> np.uint64(qs[2]))) & np.uint64(1)).astype(np.uint8)
        elif kind == "2AND":
            return (((mask_arr >> np.uint64(qs[0])) & (mask_arr >> np.uint64(qs[1]))) & np.uint64(1)).astype(np.uint8)
        elif kind == "2AND_N1":
            return (((~(mask_arr >> np.uint64(qs[0]))) & (mask_arr >> np.uint64(qs[1]))) & np.uint64(1)).astype(np.uint8)
        elif kind == "2AND_N2":
            return (((mask_arr >> np.uint64(qs[0])) & (~(mask_arr >> np.uint64(qs[1])))) & np.uint64(1)).astype(np.uint8)

    # Test FULL 3,133,452-input HiGHS LP for SWAPPING rot[16] with top candidates!
    print("\n=== EXACT ALL-3.13M LP TEST: SWAP rot[16] -> CANDIDATE (33 rots, 0T or 1T!) ===", flush=True)
    test_cands = (
        [("10575", mask_10575, 0.0, s, sp) for s, sp in cx16_75[:4]] +
        [("10542", mask_10542, 0.0, s, sp) for s, sp in cx16_42[:3]] +
        [("t=0", x_mask_0, 0.0, s, sp) for s, sp in cx16_0[:3]] +
        [("10575", mask_10575, 1.0, s, sp) for s, sp in and16_75[:4]] +
        [("t=0", x_mask_0, 1.0, s, sp) for s, sp in and16_0[:3]] +
        [("10575", mask_10575, 1.0, s, sp) for s, sp in and33_75[:3]]
    )
    for loc, marr, t_pen, sc, sp in test_cands:
        feat = eval_feat(marr, sp)
        bits_swap = np.vstack([gen_bits_all[keep32], feat[None, :]])
        m_sw, _, _, _ = solve_lp_full(err_no16, tol_f, bits_swap, start=80000, rounds=5)
        if m_sw > 0:
            rot_teq = 33 * tper(m_sw, 33) / 4.0
            net_dT = (rot_teq - base_cost_rot) + t_pen
            print(f"  [SWAP16 {loc:5s} {str(sp):24s} +{t_pen:.0f}T] m={m_sw:13,.0f} ({m_sw/58803256:.3f}x) | "
                  f"rot_Teq={rot_teq:.3f} | NET dT={net_dT:+.3f} (36Q cost={36*net_dT:+.1f})!", flush=True)
        else:
            print(f"  [SWAP16 {loc:5s} {str(sp):24s} +{t_pen:.0f}T] INFEASIBLE (m={m_sw:,.0f})", flush=True)

    # Also test ADDING top 1T-AND as a 34th rotation (only wins if m jumps > 3.1x!)
    print("\n=== EXACT ALL-3.13M LP TEST: ADD 1T-AND AS 34TH ROTATION ===", flush=True)
    for loc, marr, sc, sp in [("10575", mask_10575, s, sp) for s, sp in and33_75[:4]] + [("t=0", x_mask_0, s, sp) for s, sp in and33_0[:3]]:
        feat = eval_feat(marr, sp)
        bits34 = np.vstack([gen_bits_all, feat[None, :]])
        m34, _, _, _ = solve_lp_full(err0_f, tol_f, bits34, start=80000, rounds=5)
        rot_teq = 34 * tper(m34, 34) / 4.0
        net_dT = (rot_teq - base_cost_rot) + 1.0
        print(f"  [ADD34  {loc:5s} {str(sp):24s} +1T] m={m34:13,.0f} ({m34/58803256:.3f}x) | "
              f"rot_Teq={rot_teq:.3f} | NET dT={net_dT:+.3f} (36Q cost={36*net_dT:+.1f})!", flush=True)

    log("TRIPLE-MISSION KERNEL COMPLETE!")


if __name__ == "__main__":
    main()
