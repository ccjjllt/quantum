"""Exact 255-state extraction + GF(2) Linear/Quadratic Separator Analysis of [9110..10760)
in c04bf1d0 (the 15.0-Toffoli/shot small-x patch for x in [1..255]!).
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def parse_ops(lines):
    ops = []
    for raw in lines:
        ln = raw.strip()
        if not ln: continue
        t = ln.split()
        if t[0] in ("REGISTER", "APPEND_TO_REGISTER"): continue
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


def gf2_nullspace(rows_int: list[int], n_cols: int) -> list[int]:
    """Find basis of all column masks m (n_cols bits) s.t. popcount(r & m) % 2 == 0 for all r in rows_int."""
    # Put rows_int into RREF over GF(2)
    pivs = {}
    for r in rows_int:
        x = r
        while x:
            p = (x & -x).bit_length() - 1
            if p in pivs:
                x ^= pivs[p]
            else:
                # Eliminate p from all existing pivots
                for k in list(pivs.keys()):
                    if (pivs[k] >> p) & 1:
                        pivs[k] ^= x
                pivs[p] = x
                break
    piv_set = set(pivs.keys())
    free_cols = [c for c in range(n_cols) if c not in piv_set]
    null_basis = []
    for fc in free_cols:
        vec = 1 << fc
        for p, row in pivs.items():
            if (row >> fc) & 1:
                vec |= (1 << p)
        null_basis.append(vec)
    return null_basis


def eval_mask(states: list[int], mask: int) -> list[int]:
    """Evaluate affine form: bit 36 is constant 1, bits 0..35 are qubits q0..q35."""
    c = (mask >> 36) & 1
    qm = mask & ((1 << 36) - 1)
    return [((st & qm).bit_count() ^ c) & 1 for st in states]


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

    # Simulate x = 1..1024 (16 uint64 words!) cleanly up to pc = 11690
    N_SIM = 1024
    xs = np.arange(1, N_SIM + 1, dtype=np.uint64)
    nw = N_SIM // 64
    xm = xs.reshape(nw, 64)
    sh = np.arange(64, dtype=np.uint64)
    w = np.zeros((36, nw), dtype=np.uint64)
    for bi in range(22):
        w[bi] = np.bitwise_or.reduce(((xm >> np.uint64(bi)) & np.uint64(1)) << sh, axis=1)
    ones = np.full(nw, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    bv = defaultdict(int); cs = []; act = True

    CUTS = [9110, 9183, 9433, 9653, 9654, 10133, 10187, 10298, 10694, 10710, 11687]
    snaps = {}
    for pc in range(max(CUTS) + 1):
        if pc in CUTS:
            # Extract 255-element list of 36-bit ints for x = 1..255
            st255 = []
            for idx in range(255):
                word = idx >> 6; bit = idx & 63
                val = 0
                for q in range(36):
                    if (int(w[q, word]) >> bit) & 1:
                        val |= (1 << q)
                st255.append(val)
            snaps[pc] = st255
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

    log("Captured exact 255-state snapshots at all 11 cuts!")

    # Analyze pc = 9110!
    st9110 = snaps[9110]
    # Active (non-constant or nonzero) wires on x=1..255 at 9110:
    # Note q18, q19, q20 are CLEAN (0), q28, q32, q33 are CONSTANT 1 on x=1..255!
    var_qs_9110 = [q for q in range(36) if len({(st >> q) & 1 for st in st9110}) == 2]
    const0_9110 = [q for q in range(36) if all(((st >> q) & 1) == 0 for st in st9110)]
    const1_9110 = [q for q in range(36) if all(((st >> q) & 1) == 1 for st in st9110)]
    log(f"@9110 on x=1..255: var_qs ({len(var_qs_9110)})={var_qs_9110} | const0={const0_9110} | const1={const1_9110}")

    # Helper: restrict states to var_qs + constant bit 1 (at position len(var_qs))
    def affine_analysis(label, states, good_idxs, all_idxs, var_qs):
        nv = len(var_qs)
        # Map each state to (nv+1)-bit int (bit nv = 1)
        def pack(st):
            v = 1 << nv
            for j, q in enumerate(var_qs):
                if (st >> q) & 1: v |= (1 << j)
            return v
        g_rows = [pack(states[i]) for i in good_idxs]
        # Nullspace of g_rows = ALL affine forms that are identically 0 on good_idxs!
        # Flipping bit nv gives affine forms identically 1 on good_idxs!
        nb = gf2_nullspace(g_rows, nv + 1)
        log(f"  [{label}] |good|={len(good_idxs)} / {len(all_idxs)}, n_vars={nv}: affine_dim_of_good={nv + 1 - len(nb)}, null_dim={len(nb)} ({(1<<len(nb))-1} affine hyperplanes == 0 on good!)")
        # Check how many bad points are STILL alive after intersecting ALL affine hyperplanes!
        bad_idxs = [i for i in all_idxs if i not in set(good_idxs)]
        surv = []
        for bi in bad_idxs:
            r = pack(states[bi])
            if all(((r & m).bit_count() & 1) == 0 for m in nb):
                surv.append(bi + 1) # x value!
        log(f"    Intersection of ALL {len(nb)} basis hyperplanes leaves {len(surv)} / {len(bad_idxs)} bad x's alive: {surv[:25]}")
        # Also print individual hyperplane kill counts!
        for k, m in enumerate(nb[:10]):
            killed = sum(1 for bi in bad_idxs if ((pack(states[bi]) & m).bit_count() & 1) == 1)
            qs_m = [var_qs[j] for j in range(nv) if (m >> j) & 1]
            c_m = (m >> nv) & 1
            log(f"      H[{k}]: kills {killed:3d}/{len(bad_idxs)} bad | c={c_m} qs={qs_m}")
        return nb, surv

    log("=== AFFINE HYPERPLANE ANALYSIS @pc=9110 ===")
    affine_analysis("x<=63 in 1..255 @9110", st9110, list(range(63)), list(range(255)), var_qs_9110)
    affine_analysis("x<=15 in 1..255 @9110", st9110, list(range(15)), list(range(255)), var_qs_9110)
    affine_analysis("x<=15 in 1..63  @9110", st9110, list(range(15)), list(range(63)),  var_qs_9110)
    affine_analysis("x in 2..3 in 1..63 @9110", st9110, [1, 2], list(range(63)), var_qs_9110)
    affine_analysis("x in 4..15 in 1..63 @9110", st9110, list(range(3, 15)), list(range(63)), var_qs_9110)

    # Check t3 survivors (124 inputs):
    t3_idxs = [i for i in range(255) if (snaps[9183][i] >> 18) & 1]
    t3_bad = [i for i in t3_idxs if i >= 63]
    log(f"\n=== AFFINE ANALYSIS ON EXISTING t3 ({len(t3_idxs)} pts: 63 good + {len(t3_bad)} bad) @9110 ===")
    affine_analysis("x<=63 in t3 @9110", st9110, list(range(63)), t3_idxs, var_qs_9110)

    # Also check how many of the 30 var_qs at 9110 are STILL linear functions of wires at 10710 (for 0T b474)!
    st10710 = snaps[10710]
    var_qs_10710 = [q for q in range(36) if len({(st >> q) & 1 for st in st10710[63:]}) == 2]
    log(f"\n@10710 on x=64..255: var_qs ({len(var_qs_10710)})={var_qs_10710}")

    # Check x=1..63 at pc=9653 and pc=10133!
    st9653 = snaps[9653]
    var_qs_9653 = [q for q in range(36) if len({(st >> q) & 1 for st in st9653[:63]}) == 2]
    log(f"\n=== AFFINE ANALYSIS @pc=9653 on x=1..63 (var_qs={len(var_qs_9653)}) ===")
    affine_analysis("x<=15 in 1..63 @9653", st9653, list(range(15)), list(range(63)), var_qs_9653)
    affine_analysis("x in 4..15 in 1..63 @9653", st9653, list(range(3, 15)), list(range(63)), var_qs_9653)

    # Also check exact algebraic degree of [x<=63] on x=1..255 at pc=9110!
    # Check if [x<=63] on x=1..255 is in Q(var_qs_9110) (degree 2!)
    nv = len(var_qs_9110)
    cols = [sum((((st9110[i] >> q) & 1) << i) for i in range(255)) for q in var_qs_9110]
    U255 = (1 << 255) - 1
    F63 = (1 << 63) - 1
    # Build Q basis on 255 points!
    pivs = {}
    def add_b(v):
        x = v
        while x:
            p = (x & -x).bit_length() - 1
            if p in pivs: x ^= pivs[p]
            else: pivs[p] = x; return True
        return False
    add_b(U255)
    for c_ in cols: add_b(c_)
    dim_lin = len(pivs)
    for i in range(nv):
        for j in range(i + 1, nv):
            add_b(cols[i] & cols[j])
    dim_quad = len(pivs)
    # Test if F63 in Q on 1..255!
    x = F63
    while x:
        p = (x & -x).bit_length() - 1
        if p in pivs: x ^= pivs[p]
        else: break
    log(f"\n@9110 on x=1..255: dim_lin={dim_lin}, dim_quad={dim_quad}/255, [x<=63] in Q(wires_9110)? {x == 0}!")

    # Also check how many of x=1..255 have x[7] or x[6] in lin or Q!
    for bit_k in [7, 6, 5, 4]:
        Fb = sum((((i + 1) >> bit_k) & 1) << i for i in range(255))
        # test linear
        lp = {}
        for v in [U255] + cols:
            xx = v
            while xx:
                p = (xx & -xx).bit_length() - 1
                if p in lp: xx ^= lp[p]
                else: lp[p] = xx; break
        xx = Fb
        while xx:
            p = (xx & -xx).bit_length() - 1
            if p in lp: xx ^= lp[p]
            else: break
        in_l = (xx == 0)
        xx = Fb
        while xx:
            p = (xx & -xx).bit_length() - 1
            if p in pivs: xx ^= pivs[p]
            else: break
        in_q = (xx == 0)
        log(f"  x[{bit_k}] on x=1..255 @9110: in_lin={in_l}, in_quad={in_q}")

    # Save exact 255-state snapshots!
    out = {
        "var_qs_9110": var_qs_9110,
        "const0_9110": const0_9110,
        "const1_9110": const1_9110,
        "snaps": {str(k): v for k, v in snaps.items()},
    }
    Path("/kaggle/working/tail9110_states255.json").write_text(json.dumps(out))
    log("Wrote tail9110_states255.json — DONE!")


if __name__ == "__main__":
    main()
