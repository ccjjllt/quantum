"""Kaggle CPU Structural Audit:
1. Exact op disassembly of b1384/b1387/b1388 (23945..24215), b1380 (23695..23735),
   b1315, b1354, b1604..b1615, and duplicate ANDs.
2. Complete Phaser disassembly (10540..11675): every CCX/CSWAP/CCZ/Z_POW categorized.
3. Full-domain (3,133,452 inputs!) exact Phaser input-wire census & Codex Section 4
   circular-arc precision feasibility test when dropping ANY single phaser wire (35Q / m=7->6 test!).
"""
from __future__ import annotations

import importlib.util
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

T0 = time.time()
MAX_X = 3_133_452
M64 = (1 << 64) - 1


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
    assert comp_dir is not None and sub_zip is not None, (comp_dir, sub_zip)
    return comp_dir, sub_zip


def parse_ops(lines):
    ops = []
    for ln in lines:
        t = ln.split()
        if not t or t[0] in ("REGISTER", "APPEND_TO_REGISTER"):
            continue
        cond = None
        if "if" in t:
            k = t.index("if")
            cond = int(t[k + 1][1:])
            t = t[:k]
        g = t[0]
        args = t[1:]
        ops.append((g, args, cond, ln))
    return ops


def dump_window(ops, name, lo, hi):
    print(f"\n=== WINDOW {name} [{lo}..{hi}] ===", flush=True)
    for i in range(max(0, lo), min(len(ops), hi)):
        print(f"  {i:5d}: {ops[i][3]}", flush=True)


def sim_prefix_chunk(ops_parsed, xs_chunk, nq=36, stop_cut=11675):
    """Bit-packed uint64 simulation on b=0 transcript from op 0 to stop_cut (exclusive)."""
    n = len(xs_chunk)
    n_words = (n + 63) // 64
    w = np.zeros((nq, n_words), dtype=np.uint64)
    # Pack xs_chunk bits 0..21 into w[0..21]
    # Vectorized bit packing per word
    pad = n_words * 64 - n
    if pad:
        xs_pad = np.concatenate([xs_chunk, np.zeros(pad, dtype=np.uint64)])
    else:
        xs_pad = xs_chunk
    xs_mat = xs_pad.reshape(n_words, 64)
    shifts = np.arange(64, dtype=np.uint64)
    for b in range(22):
        bits = (xs_mat >> np.uint64(b)) & np.uint64(1)
        w[b] = np.bitwise_or.reduce(bits << shifts, axis=1)

    ones = np.full(n_words, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    # Classical bits on b=0 transcript (HMR always yields 0, BIT_INVERT toggles!)
    bv = defaultdict(int)
    cstack = []
    active = True

    snap_10542 = None
    snap_10575 = None
    zpow_bits = []  # list of (op_idx, q, angle_str, packed_bits)

    for idx in range(stop_cut):
        g, args, cond, _ = ops_parsed[idx]
        if idx == 10542:
            snap_10542 = w.copy()
        elif idx == 10575:
            snap_10575 = w.copy()

        if g == "PUSH_CONDITION":
            cstack.append(bool(bv[cond]))
            active = all(cstack)
            continue
        elif g == "POP_CONDITION":
            cstack.pop()
            active = all(cstack) if cstack else True
            continue

        eff = active and (True if cond is None else bool(bv[cond]))
        if not eff:
            continue

        if g == "BIT_INVERT":
            b = int(args[0][1:])
            bv[b] ^= 1
        elif g == "X":
            q = int(args[0][1:])
            w[q] ^= ones
        elif g == "CX":
            q0, q1 = int(args[0][1:]), int(args[1][1:])
            w[q1] ^= w[q0]
        elif g == "SWAP":
            q0, q1 = int(args[0][1:]), int(args[1][1:])
            tmp = w[q0].copy()
            w[q0] = w[q1]
            w[q1] = tmp
        elif g == "CCX":
            q0, q1, q2 = int(args[0][1:]), int(args[1][1:]), int(args[2][1:])
            w[q2] ^= (w[q0] & w[q1])
        elif g == "CSWAP":
            qc, q1, q2 = int(args[0][1:]), int(args[1][1:]), int(args[2][1:])
            diff = (w[q1] ^ w[q2]) & w[qc]
            w[q1] ^= diff
            w[q2] ^= diff
        elif g == "HMR":
            q = int(args[0][1:])
            b = int(args[1][1:])
            w[q][:] = 0
            bv[b] = 0
        elif g == "Z_POW":
            q = int(args[0][1:])
            ang = Fraction(args[1])
            if (ang * 4) % 1 != 0:  # general rotation
                zpow_bits.append((idx, q, args[1], w[q].copy()))
        elif g in ("Z", "CZ", "CCZ", "NEG"):
            pass
        else:
            raise ValueError(f"Unhandled op {idx}: {g} {args}")

    return snap_10542, snap_10575, zpow_bits


def unpack_bits(packed_u64, n):
    # Convert uint64 array to bool array of length n (LSB first in each uint64!)
    b = packed_u64.view(np.uint8)
    bits = np.unpackbits(b, bitorder="little")[:n]
    return bits


def check_arc_feasibility(keys_u64, target_u64, tol_u64, label):
    """Exact circular-arc intersection feasibility test (Codex Section 4) across ALL 3,133,452 inputs!
    Group x by keys_u64. In each group, test if the circular intervals [target - tol, target + tol] mod 2^64
    have a non-empty intersection, and compute the exact minimum half-width (max achievable margin)!
    """
    order = np.argsort(keys_u64, kind="mergesort")
    ks = keys_u64[order]
    ts = target_u64[order]
    tls = tol_u64[order]
    # Find group boundaries
    diff = np.empty(len(ks), dtype=bool)
    diff[0] = True
    diff[1:] = ks[1:] != ks[:-1]
    starts = np.flatnonzero(diff)
    n_groups = len(starts)

    # For each group, reference to the first element t0 in the group (signed int64 offset mod 2^64)!
    # Notice: if tol < 2^62 (actually max tol for x=1 is ~2^39 << 2^62!), all compatible points in a group
    # lie within +-2^40 of t0, so signed int64 difference `d = (ts - t0).view(np.int64)` is EXACT without wrap issues!
    # Wait: if a group mixes two completely different angles (diff ~ 2^63), d is huge -> lo > hi -> IMMEDIATELY INFEASIBLE!
    # Double check: could two angles be near +-2^63 from t0? Only if all arcs in the group lie in a half-circle around t0+2^63,
    # which is IMPOSSIBLE because t0 itself is in the group with tol <= 2^40 << 2^62!
    # Thus ANY common point theta MUST satisfy |theta - t0| <= tol(x0) <= 2^40!
    # Hence for EVERY x in the group, theta - t0 MUST lie in [d - tol(x), d + tol(x)] where d = signed_int64(ts - t0)
    # PROVIDED |d| < 2^62! (If |d| >= 2^62, it is > 2^62 away from t0, hence > 2^40 away from theta -> impossible!)
    g_ids = np.repeat(np.arange(n_groups), np.diff(np.append(starts, len(ks))))
    t0_per_elem = ts[starts[g_ids]]
    d = (ts - t0_per_elem).view(np.int64)  # exact signed distance to group anchor t0!

    # Check if any |d| > 2^61 (instant fail; clamp safely to avoid int64 overflow when adding tol)
    big_mask = np.abs(d) > (1 << 60)
    tl_i64 = tls.astype(np.int64)
    # Safe lower/upper bounds relative to t0
    d_safe = np.where(big_mask, np.int64(1 << 60), d)
    lo_elem = d_safe - tl_i64
    hi_elem = d_safe + tl_i64

    # Group-wise max(lo_elem) and min(hi_elem) via np.maximum.reduceat / np.minimum.reduceat!
    g_lo = np.maximum.reduceat(lo_elem, starts)
    g_hi = np.minimum.reduceat(hi_elem, starts)
    # Also mark any group with big_mask as infeasible
    g_big = np.maximum.reduceat(big_mask.astype(np.int8), starts)
    # Achievable half-margin in each group = (g_hi - g_lo) // 2 (if g_big == 0)
    g_margin = np.where(g_big > 0, np.int64(-1 << 60), (g_hi - g_lo) // 2)
    worst_g = int(np.argmin(g_margin))
    min_marg = int(g_margin[worst_g])
    n_fail_g = int((g_margin < 0).sum())
    # Find sample failing x in worst group
    w_s = int(starts[worst_g])
    w_e = int(starts[worst_g + 1]) if worst_g + 1 < n_groups else len(ks)
    worst_xs = (order[w_s:min(w_e, w_s + 5)] + 1).tolist()
    print(f"  [ARC {label:28s}] groups={n_groups:8,d} | fail_groups={n_fail_g:6,d} | "
          f"min_margin={min_marg:15,d} ticks (vs base 58,803,256) | worst_xs={worst_xs[:4]}", flush=True)
    return n_groups, n_fail_g, min_marg


def main():
    comp_dir, sub_zip = locate_assets()
    sys.path.insert(0, str(comp_dir / "kickmix"))
    import kickmix as km

    with ZipFile(sub_zip) as zf:
        kmb_bytes = zf.read("invsqrt.kmb")
    tmp_kmb = Path("/tmp/c04bf1d0.kmb")
    tmp_kmb.write_bytes(kmb_bytes)
    circ = km.Circuit.from_file(str(tmp_kmb))
    lines = str(circ).splitlines()
    ops = parse_ops(lines)
    log(f"Loaded c04bf1d0: Q={circ.num_qubits}, ops={len(ops)}")

    # 1. Exact op disassemblies
    dump_window(ops, "b1384_b1387_b1388_FULL", 23945, 24212)
    dump_window(ops, "b1380_FULL", 23695, 23735)

    # 2. Complete Phaser summary [10540..11675]
    print("\n=== COMPLETE PHASER SUMMARY [10540..11675] ===", flush=True)
    p_counts = Counter()
    p_read_qs = set()
    p_write_qs = set()
    zpow_list = []
    for i in range(10540, 11675):
        g, args, cond, ln = ops[i]
        p_counts[(g, cond is not None)] += 1
        if i >= 10575 and i < 11642:
            if g in ("CCX", "CSWAP", "CCZ", "Z_POW", "HMR"):
                qs = [int(a[1:]) for a in args if a.startswith("q")]
                p_read_qs.update(qs)
                if g == "Z_POW":
                    ang = Fraction(args[1])
                    is_gen = (ang * 4) % 1 != 0
                    zpow_list.append((i, qs[0], float(ang), is_gen, cond))
                    print(f"  [Z_POW #{len(zpow_list):2d}] op={i:5d} q={qs[0]:2d} gen={str(is_gen):5s} cond={cond} ang={float(ang):.12f}", flush=True)
                elif g in ("CCX", "CSWAP", "CCZ"):
                    print(f"  [TOFF     ] op={i:5d} {ln}", flush=True)
    log(f"Phaser [10540..11675] gate counts: {dict(p_counts)}")
    log(f"Phaser core [10575..11642] touched qubits ({len(p_read_qs)}): {sorted(p_read_qs)}")

    # 3. Duplicate AND contexts
    print("\n=== CROSS-HALF & DIV1-UNDO DUPLICATE AND CONTEXTS ===", flush=True)
    dup_pairs = [
        (118, 9111), (140, 9432), (6533, 9106),
        (29706, 31626), (29792, 31367), (29834, 31041), (29848, 31081), (29854, 31090),
    ]
    for a, b in dup_pairs:
        print(f"  --- Pair ({a}, {b}) ---", flush=True)
        for idx in range(max(0, a - 3), min(len(ops), a + 4)):
            print(f"    A {idx:5d}: {ops[idx][3]}", flush=True)
        for idx in range(max(0, b - 3), min(len(ops), b + 4)):
            print(f"    B {idx:5d}: {ops[idx][3]}", flush=True)

    # 4. Full-domain (3,133,452 inputs!) Phaser simulation & Exact Wire Dependency + m=6 Feasibility!
    log("\n=== Simulating ops 0..11675 on ALL 3,133,452 inputs ===")
    # Reference targets & tolerances (exact verifier formula!)
    target = np.empty(MAX_X, dtype=np.uint64)
    tol = np.empty(MAX_X, dtype=np.uint64)
    # Fast vectorized isqrt via Python loop? Wait: 3.13M math.isqrt takes ~1.2s in Python!
    t_ref = time.time()
    c130 = 1 << 130
    c63 = 1 << 63
    for x in range(1, MAX_X + 1):
        r = math.isqrt(c130 // x)
        target[x - 1] = ((r + 1) >> 1) & M64
        v = r >> 25
        tol[x - 1] = v if v < c63 else c63
    log(f"Computed exact target & tol for {MAX_X:,} inputs in {time.time()-t_ref:.1f}s")

    # Determine which qubits are actually USED inside phaser core [10575..11642] (any gate reading them!)
    core_used_qs = set()
    for i in range(10575, 11642):
        g, args, cond, _ = ops[i]
        for a in args:
            if a.startswith("q"):
                core_used_qs.add(int(a[1:]))
    # Wait: some qubits like q18, q19, q20 might be clean ancillas (0 at 10575)! We'll check!
    # Also check ALL 36 qubits at 10542 and 10575 across ALL 3.13M inputs -> pack into uint64 bitmask per x!
    mask_10542 = np.zeros(MAX_X, dtype=np.uint64)
    mask_10575 = np.zeros(MAX_X, dtype=np.uint64)
    rot_mask = np.zeros(MAX_X, dtype=np.uint64)  # 33 bits of the 33 general Z_POW rotations!
    zpow_meta = None

    chunk_sz = 65536
    t_sim = time.time()
    for s in range(0, MAX_X, chunk_sz):
        e = min(MAX_X, s + chunk_sz)
        xs = np.arange(s + 1, e + 1, dtype=np.uint64)
        s10542, s10575, zb = sim_prefix_chunk(ops, xs, 36, 11675)
        n = e - s
        if zpow_meta is None:
            zpow_meta = [(op_i, q, ang_s) for op_i, q, ang_s, _ in zb]
        for q in range(36):
            b1 = unpack_bits(s10542[q], n).astype(np.uint64)
            if b1.any():
                mask_10542[s:e] |= (b1 << np.uint64(q))
            b2 = unpack_bits(s10575[q], n).astype(np.uint64)
            if b2.any():
                mask_10575[s:e] |= (b2 << np.uint64(q))
        for j, (_, _, _, pk) in enumerate(zb):
            bj = unpack_bits(pk, n).astype(np.uint64)
            rot_mask[s:e] |= (bj << np.uint64(j))
    log(f"Simulated ALL {MAX_X:,} inputs to op 11675 in {time.time()-t_sim:.1f}s! General Z_POWs={len(zpow_meta)}")

    # Identify active (non-constant) qubits at 10575 and 10542
    nonzero_10575 = []
    nonzero_10542 = []
    for q in range(36):
        c1 = int(((mask_10575 >> np.uint64(q)) & np.uint64(1)).sum())
        c0 = int(((mask_10542 >> np.uint64(q)) & np.uint64(1)).sum())
        if 0 < c1 < MAX_X:
            nonzero_10575.append((q, c1))
        if 0 < c0 < MAX_X:
            nonzero_10542.append((q, c0))
    log(f"Non-constant wires at 10575 ({len(nonzero_10575)}): {[(q, f'{c/MAX_X:.3f}') for q, c in nonzero_10575]}")
    log(f"Non-constant wires at 10542 ({len(nonzero_10542)}): {[(q, f'{c/MAX_X:.3f}') for q, c in nonzero_10542]}")

    # Check which wires at 10575 are BOTH non-constant AND touched inside phaser core [10575..11642]!
    core_inputs_10575 = [q for q, _ in nonzero_10575 if q in core_used_qs]
    log(f"Active phaser-core input wires at 10575 ({len(core_inputs_10575)}): {core_inputs_10575}")
    # Also check which of those are actually read BEFORE being overwritten inside [10575..11642]!
    first_role = {}
    for i in range(10575, 11642):
        g, args, cond, _ = ops[i]
        qs = [int(a[1:]) for a in args if a.startswith("q")]
        if g == "CCX":
            for q in qs[:2]:
                first_role.setdefault(q, "READ")
            first_role.setdefault(qs[2], "XOR_WRITE")
        elif g == "CX":
            first_role.setdefault(qs[0], "READ")
            first_role.setdefault(qs[1], "XOR_WRITE")
        elif g == "HMR":
            first_role.setdefault(qs[0], "HMR")
        elif g in ("Z_POW", "Z", "CZ", "CCZ"):
            for q in qs:
                first_role.setdefault(q, "READ")
    log(f"First role inside phaser core: {sorted(first_role.items())}")

    # Test exact arc feasibility of:
    # (A) The 33 general Z_POW rotation tuple itself!
    print("\n=== CODEX SECTION 4: EXACT FULL-DOMAIN CIRCULAR-ARC PRECISION TEST ===", flush=True)
    # Wait: the circuit ALSO has 4 Clifford/T Z_POWs + NEG/Z/CZ/CCZ! Do those depend only on core_inputs_10575?
    # Let's check: the total target phase mod 2^64 must be matched by ANY function of the chosen key!
    check_arc_feasibility(rot_mask, target, tol, "ALL_33_Z_POW_TUPLE")

    # (B) Full core_inputs_10575 bitmask
    core_mask_bits = np.uint64(0)
    for q in core_inputs_10575:
        core_mask_bits |= (np.uint64(1) << np.uint64(q))
    keys_core = mask_10575 & core_mask_bits
    check_arc_feasibility(keys_core, target, tol, f"CORE_10575_ALL({len(core_inputs_10575)}Q)")

    # (C) Drop EACH single wire q from core_inputs_10575!! (Tests m=7 -> m=6 AND every possible 1-wire drop!)
    print("\n--- Single-wire drop feasibility on CORE_10575 ---", flush=True)
    for q in core_inputs_10575:
        sub_bits = core_mask_bits & ~(np.uint64(1) << np.uint64(q))
        check_arc_feasibility(mask_10575 & sub_bits, target, tol, f"DROP_q{q:02d}_at_10575")

    # (D) Check what each wire in core_inputs_10575 represents (compare with exponent e = floor(log2(x))//2, etc.!)
    print("\n=== WIRE MEANINGS AT CUT 10575 & 33-ROTATION ANATOMY ===", flush=True)
    xs_all = np.arange(1, MAX_X + 1, dtype=np.uint64)
    # Leading bit position floor(log2(x)) in 0..21
    msb = np.floor(np.log2(xs_all.astype(np.float64))).astype(np.int32)
    # Print correlation / exact match of each core wire with msb bits and normalized mantissa
    for q in core_inputs_10575:
        v = ((mask_10575 >> np.uint64(q)) & np.uint64(1)).astype(np.int32)
        # Check exact match with msb bit b
        matches = []
        for b in range(5):
            mb = (msb >> b) & 1
            if np.array_equal(v, mb):
                matches.append(f"msb[{b}]")
            elif np.array_equal(v, 1 - mb):
                matches.append(f"~msb[{b}]")
        # Check sample values for x=1..16 and x=1024..1040
        s1 = "".join(str(int(v[x - 1])) for x in range(1, 17))
        s2 = "".join(str(int(v[x - 1])) for x in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768])
        print(f"  q{q:02d}: p1={v.mean():.4f} | matches={matches} | x=1..16:{s1} | pow2:{s2}", flush=True)

    # For each of the 33 general Z_POWs, determine WHICH subset of core_inputs_10575 it depends on (exact Boolean check on 4096 inputs!)
    print("\n=== 33 GENERAL Z_POW DEPENDENCE ON CORE_10575 WIRES ===", flush=True)
    # Sample 8192 inputs uniformly + small x
    samp = np.unique(np.concatenate([np.arange(0, 2048), np.linspace(0, MAX_X - 1, 8192, dtype=np.int64)]))
    for j, (op_i, q, ang_s) in enumerate(zpow_meta):
        rj = ((rot_mask[samp] >> np.uint64(j)) & np.uint64(1)).astype(np.int32)
        # Find exact minimal wire dependence: check if rj == wire or ~wire or XOR of 2 wires or AND of 2 wires!
        ang_f = float(Fraction(ang_s))
        ang_signed = ang_f - 2.0 if ang_f > 1.0 else ang_f
        # Check single wire / pair XOR / pair AND matches on samp
        desc = []
        w_samp = {w: ((mask_10575[samp] >> np.uint64(w)) & np.uint64(1)).astype(np.int32) for w in core_inputs_10575}
        for w in core_inputs_10575:
            if np.array_equal(rj, w_samp[w]):
                desc.append(f"q{w}")
            elif np.array_equal(rj, 1 - w_samp[w]):
                desc.append(f"~q{w}")
        if not desc:
            for idx1, w1 in enumerate(core_inputs_10575):
                for w2 in core_inputs_10575[idx1 + 1:]:
                    if np.array_equal(rj, w_samp[w1] ^ w_samp[w2]):
                        desc.append(f"q{w1}^q{w2}")
                    elif np.array_equal(rj, 1 ^ w_samp[w1] ^ w_samp[w2]):
                        desc.append(f"~(q{w1}^q{w2})")
                    elif np.array_equal(rj, w_samp[w1] & w_samp[w2]):
                        desc.append(f"q{w1}&q{w2}")
                    elif np.array_equal(rj, (1 - w_samp[w1]) & w_samp[w2]):
                        desc.append(f"~q{w1}&q{w2}")
                    elif np.array_equal(rj, w_samp[w1] & (1 - w_samp[w2])):
                        desc.append(f"q{w1}&~q{w2}")
                    elif np.array_equal(rj, (1 - w_samp[w1]) & (1 - w_samp[w2])):
                        desc.append(f"~q{w1}&~q{w2}")
        print(f"  rot[{j:2d}] op={op_i:5d} q={q:2d} ang={ang_signed:+.10f} (|a|={abs(ang_signed):.2e}) p1={rj.mean():.4f} | expr={desc[:3]}", flush=True)

    log("STRUCTURAL AUDIT COMPLETE!")


if __name__ == "__main__":
    main()
