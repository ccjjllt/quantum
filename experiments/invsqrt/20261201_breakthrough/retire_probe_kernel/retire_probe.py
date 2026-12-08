#!/usr/bin/env python3
"""
retire_probe.py — Exact All-3,133,452-Input Determinism & Minimal-Support Probe for Wire Retirement!

Checks whether long-idle quotient/remainder wires (q35@20559, q30@19972, q23@19385, q26@18798, q14@18211,
q13@17624, q12@17037, plus q29@32604 in InvDiv1 C26..C32) are EXACT deterministic functions of the other
live wires at their first-use cut across ALL 3,133,452 inputs!
For each deterministic wire, finds:
  - exact minimal wire support (greedy backward elimination over all 3,133,452 inputs)
  - exact number of reachable patterns (care rows)
  - exact GF(2) degree (linear / quadratic / cubic check on care rows)
  - saves compact truth-table JSON for Codex Ultra minimum-CCX synthesis!
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np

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
    line_to_op = {}
    op_to_line = []
    for ln_i, ln in enumerate(lines):
        t = ln.split()
        if not t or t[0] in ("REGISTER", "APPEND_TO_REGISTER"):
            continue
        line_to_op[ln_i] = len(parsed)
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
    return parsed, line_to_op, op_to_line


def unpack_bits(packed_u64, n):
    return np.unpackbits(packed_u64.view(np.uint8), bitorder="little")[:n]


def sim_cuts_all313m(parsed, cut_ops):
    """Simulate all 3,133,452 inputs on the all-0 HMR branch and snapshot all 36 wires as uint64 bitmasks at cut_ops!
    Note: Since every wire in the circuit holds a deterministic state independent of HMR outcomes (HMR only affects phase
    and branch-equivalent uncomputation), the all-0 HMR branch computes the exact state of every live wire at every cut
    outside conditional blocks!
    """
    cut_map = {op_i: ci for ci, op_i in enumerate(cut_ops)}
    stop = max(cut_ops) + 1
    out = np.empty((len(cut_ops), MAX_X), dtype=np.uint64)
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
        bv = defaultdict(int)
        cstack = []
        act = True
        for idx in range(stop):
            if idx in cut_map:
                ci = cut_map[idx]
                packed = np.zeros(n, dtype=np.uint64)
                for q in range(36):
                    ub = unpack_bits(w[q], n)
                    if ub.any():
                        packed |= ub.astype(np.uint64) * bit_vals[q]
                out[ci, s:e] = packed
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
    return out


def check_determined(states_u64, mask_u64, tgt_q):
    """Exact check across ALL 3,133,452 inputs: does `states_u64 & mask_u64` uniquely determine bit `tgt_q`?
    Returns (is_det, n_patterns, n_conflicts).
    """
    keys = states_u64 & np.uint64(mask_u64)
    tgt = (states_u64 >> np.uint64(tgt_q)) & np.uint64(1)
    # Sort keys (fast radix/quicksort on uint64: ~0.12s for 3.13M!)
    # Even faster: encode (keys << 1) | tgt, unique it, then check if consecutive entries share key!
    comb = (keys << np.uint64(1)) | tgt
    uniq = np.unique(comb)
    ukeys = uniq >> np.uint64(1)
    conflicts = int(np.count_nonzero(ukeys[1:] == ukeys[:-1]))
    n_pat = len(uniq) - conflicts
    return (conflicts == 0), n_pat, conflicts


def find_minimal_support(states_u64, avail_wires, tgt_q):
    """Greedy backward elimination + small-order checks to find minimal support subset of avail_wires."""
    cur = list(avail_wires)
    mask = sum(1 << q for q in cur)
    ok, npat, nconf = check_determined(states_u64, mask, tgt_q)
    if not ok:
        return False, cur, npat, nconf
    # First drop all constant-0/1 wires
    # Try dropping wires in order (try high-index / far wires first, then repeat until irreducible)
    changed = True
    while changed:
        changed = False
        for q in list(cur):
            m_try = mask ^ (1 << q)
            ok2, npat2, _ = check_determined(states_u64, m_try, tgt_q)
            if ok2:
                cur.remove(q)
                mask = m_try
                npat = npat2
                changed = True
    return True, cur, npat, 0


def check_gf2_degree(states_u64, support, tgt_q, max_deg=3):
    """Extract exact unique care table on `support` and check GF(2) degree <= 1, 2, 3!"""
    k = len(support)
    keys = np.zeros(MAX_X, dtype=np.uint64)
    for j, q in enumerate(support):
        keys |= ((states_u64 >> np.uint64(q)) & np.uint64(1)) << np.uint64(j)
    tgt = (states_u64 >> np.uint64(tgt_q)) & np.uint64(1)
    uniq = np.unique((keys << np.uint64(1)) | tgt)
    uk = uniq >> np.uint64(1)
    ut = (uniq & np.uint64(1)).astype(np.uint8)
    assert not np.any(uk[1:] == uk[:-1]), "Not deterministic!"
    n_pat = len(uk)
    if n_pat > 4096 or k > 14:
        return n_pat, -1, None, None
    # Build integer bit-vectors over n_pat rows for monomials up to max_deg
    cols_bits = []
    for j in range(k):
        v = 0
        for r in range(n_pat):
            if (int(uk[r]) >> j) & 1:
                v |= 1 << r
        cols_bits.append(v)
    ones = (1 << n_pat) - 1
    tgt_v = 0
    for r in range(n_pat):
        if ut[r]:
            tgt_v |= 1 << r

    piv = {}
    def add_vec(v):
        x = v
        while x:
            p = x.bit_length() - 1
            if p in piv:
                x ^= piv[p]
            else:
                piv[p] = x
                return True
        return False
    def in_span(v):
        x = v
        while x:
            p = x.bit_length() - 1
            if p in piv:
                x ^= piv[p]
            else:
                return False
        return True

    add_vec(ones)
    for j in range(k): add_vec(cols_bits[j])
    if in_span(tgt_v):
        return n_pat, 1, uk.tolist(), ut.tolist()
    if max_deg >= 2:
        for i, j in combinations(range(k), 2):
            add_vec(cols_bits[i] & cols_bits[j])
        if in_span(tgt_v):
            return n_pat, 2, uk.tolist(), ut.tolist()
    if max_deg >= 3 and k <= 12:
        for i, j, l in combinations(range(k), 3):
            add_vec(cols_bits[i] & cols_bits[j] & cols_bits[l])
        if in_span(tgt_v):
            return n_pat, 3, uk.tolist(), ut.tolist()
    return n_pat, 4, uk.tolist(), ut.tolist()


def main():
    comp_dir, sub_zip = locate_assets()
    sys.path.insert(0, str(comp_dir / "kickmix"))
    import kickmix as km

    with ZipFile(sub_zip) as zf:
        Path("/tmp/c04bf1d0.kmb").write_bytes(zf.read("invsqrt.kmb"))
    c = km.Circuit.from_file("/tmp/c04bf1d0.kmb")
    lines = str(c).splitlines()
    parsed, line_to_op, op_to_line = parse_fast(lines)
    log(f"Loaded c04bf1d0: Q={c.num_qubits}, ops={len(parsed)}, kmx_lines={len(lines)}")

    # Note: line numbers in baseline_c04bf1d0.kmx vs str(c).splitlines() differ by ~23 header lines (REGISTER/APPEND)!
    # Find exact op indices by matching the exact first-use anchor instructions!
    def find_op(substr, lo_op=0):
        for i in range(lo_op, len(parsed)):
            ln = lines[op_to_line[i]]
            if ln == substr:
                return i
        raise RuntimeError(f"Not found: {substr}")

    targets = [
        ("q35_at_20559", 35, find_op("CX q35 q30", 19000), [35, 22, 27, 34]),
        ("q30_at_19972", 30, find_op("CX q30 q23", 19000), [35, 30, 22, 27, 34]),
        ("q23_at_19385", 23, find_op("CX q23 q26", 19000), [35, 30, 23, 22, 27, 34]),
        ("q26_at_18798", 26, find_op("CX q26 q14", 18000), [35, 30, 23, 26, 22, 27, 34]),
        ("q14_at_18211", 14, find_op("CX q14 q13", 17500), [35, 30, 23, 26, 14, 22, 27, 34]),
        ("q13_at_17624", 13, find_op("CX q13 q12", 17000), [35, 30, 23, 26, 14, 13, 22, 27, 34]),
        ("q12_at_17037", 12, find_op("CX q12 q11", 16500), [35, 30, 23, 26, 14, 13, 12, 22, 27, 34]),
        # Also test q35 at line 12133 (just in case!) and q29 at end of InvDiv1 C26..C32 (~32604)!
        ("q35_at_12133", 35, find_op("X q35", 12000), [35]),
    ]
    # Also find first touch of q29 after 30600!
    for i in range(30600, len(parsed)):
        ln = lines[op_to_line[i]]
        if "q29" in ln.split():
            targets.append(("q29_after_C26_32", 29, i, [29, 22, 23, 24, 26, 27, 30, 34, 35]))
            log(f"Found first q29 touch after 30600 at op {i} (line {op_to_line[i]}): {ln}")
            break
    # Also check q28, q32, q33 at 34767 (just to confirm entropy!)
    op_34767 = find_op("CCX q32 q33 q29", 34000)
    targets.append(("q28_at_34767", 28, op_34767, [28]))
    targets.append(("q32_at_34767", 32, op_34767, [32]))
    targets.append(("q33_at_34767", 33, op_34767, [33]))

    cut_ops = sorted(set(t[2] for t in targets))
    log(f"Simulating ALL 3,133,452 inputs across {len(cut_ops)} cuts (up to op {max(cut_ops)})...")
    states = sim_cuts_all313m(parsed, cut_ops)
    cut_idx_map = {op_i: ci for ci, op_i in enumerate(cut_ops)}
    log(f"Simulation complete!")

    out_specs = {}
    for name, tgt_q, cut_op, excl in targets:
        st = states[cut_idx_map[cut_op]]
        # Find live wires (non-constant) excluding excl
        live_avail = []
        const_wires = []
        for q in range(36):
            if q in excl: continue
            vals = (st >> np.uint64(q)) & np.uint64(1)
            s = int(vals.sum())
            if s == 0 or s == MAX_X:
                const_wires.append((q, 0 if s == 0 else 1))
            else:
                live_avail.append(q)
        # First check WITH ALL live_avail (and ALSO check excluding exponent wires 28,32,33!)
        ok_all, npat_all, nconf_all = check_determined(st, sum(1 << q for q in live_avail), tgt_q)
        log(f"\n=== {name} (op={cut_op}, line={op_to_line[cut_op]}, tgt=q{tgt_q}) ===")
        log(f"  const wires={const_wires}, live_avail({len(live_avail)})={live_avail}")
        log(f"  ALL live_avail -> determined={ok_all}, n_patterns={npat_all:,d}, conflicts={nconf_all:,d}")
        if ok_all:
            # Try excluding exponent wires 28,32,33 first!
            no_exp = [q for q in live_avail if q not in (28, 32, 33)]
            ok_ne, _, _ = check_determined(st, sum(1 << q for q in no_exp), tgt_q)
            base_set = no_exp if ok_ne else live_avail
            # Run 3 different elimination orders to find the SMALLEST minimal support!
            best_sup = None
            best_npat = 10**9
            for order in (base_set, list(reversed(base_set)), sorted(base_set, key=lambda q: abs(q - tgt_q))):
                ok_m, sup, npat, _ = find_minimal_support(st, order, tgt_q)
                if ok_m and (best_sup is None or len(sup) < len(best_sup) or (len(sup) == len(best_sup) and npat < best_npat)):
                    best_sup = sup
                    best_npat = npat
            npat_d, deg, uk, ut = check_gf2_degree(st, best_sup, tgt_q, max_deg=3)
            log(f"  >>> DETERMINISTIC!! Minimal support ({len(best_sup)} wires): {best_sup} | patterns={npat_d} | GF(2) degree={deg} (4 means >=4)!!")
            rec = {
                "name": name, "tgt_q": tgt_q, "cut_op": cut_op, "kmx_line": op_to_line[cut_op],
                "support": best_sup, "n_patterns": npat_d, "gf2_deg": deg,
            }
            if uk is not None:
                rec["uk"] = uk
                rec["ut"] = ut
            out_specs[name] = rec
        else:
            # Also check if determined when ALL 35 other wires (ignoring excl) are included!
            all35 = [q for q in range(36) if q != tgt_q]
            ok35, np35, nc35 = check_determined(st, sum(1 << q for q in all35), tgt_q)
            log(f"  (with ALL 35 other wires: determined={ok35}, patterns={np35:,d}, conflicts={nc35:,d})")

    Path("retire_probe_specs.json").write_text(json.dumps(out_specs, indent=2))
    log(f"\nDONE! Saved {len(out_specs)} deterministic retirement specs to retire_probe_specs.json!")


if __name__ == "__main__":
    main()
