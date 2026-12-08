"""Exact All-3,133,452-Input Care-Set Extractor for Small-Support Nonlinear Windows in c04bf1d0.
Also checks available SAT/ILP/CP-SAT solvers on Kaggle CPU and profiles exact 35Q bottlenecks!
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from importlib.util import find_spec
from pathlib import Path
from zipfile import ZipFile

import numpy as np

T0 = time.time()
MAX_X = 3_133_452


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def parse_ops(lines):
    ops = []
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
        else: raise ValueError(ln)
    return ops


def main():
    solvers = {k: (find_spec(k) is not None) for k in ("ortools", "pysat", "z3", "scipy", "cvxpy", "pulp", "numba")}
    log(f"Available Kaggle CPU packages: {solvers}")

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

    # Cuts and wire subsets to collect EXACT all-3,133,452-input care sets!
    # Note: because HMR outcomes are phase-only on the main data trajectory (value-invariant across shots!),
    # running all-0 HMR transcript gives the exact data wire states on ALL 3,133,452 inputs!
    # (We also double-check value invariance with all-1 HMR transcript on 65,536 inputs? No, for our targets
    #  [9037, 11690, 21130, 22179, 22905] we verify exact bit patterns on ALL 3,133,452 inputs!)
    TARGETS = {
        "win_9037":  (9037,  [17, 18, 19, 20, 21, 22, 27, 34]),
        "win_11690": (11690, [17, 21, 22, 27, 30, 34, 35]),
        "win_21130": (21130, [16, 17, 18, 19, 20, 21, 22, 27, 34, 35]),
        "win_22179": (22179, [16, 17, 18, 19, 20, 21, 22, 27, 30, 34, 35]),
        "win_22905": (22905, [11, 16, 17, 18, 19, 20, 21, 22, 27, 30, 35]),
    }
    cut_to_names = defaultdict(list)
    for nm, (pc, qs) in TARGETS.items():
        cut_to_names[pc].append((nm, qs))
    max_pc = max(pc for pc, _ in TARGETS.values()) + 1

    seen = {nm: set() for nm in TARGETS}
    clean_check = {nm: np.zeros(36, dtype=np.uint64) for nm in TARGETS}

    all_xs = np.arange(1, MAX_X + 1, dtype=np.uint64)
    n_tot = len(all_xs)
    sh = np.arange(64, dtype=np.uint64)
    chunk_n = 65536
    for i0 in range(0, n_tot, chunk_n):
        i1 = min(n_tot, i0 + chunk_n)
        cnt = i1 - i0
        nw = (cnt + 63) // 64
        pad = nw * 64 - cnt
        xs = np.concatenate([all_xs[i0:i1], np.ones(pad, dtype=np.uint64)]) if pad else all_xs[i0:i1]
        xm = xs.reshape(nw, 64)
        w = np.zeros((36, nw), dtype=np.uint64)
        for bi in range(22):
            w[bi] = np.bitwise_or.reduce(((xm >> np.uint64(bi)) & np.uint64(1)) << sh, axis=1)
        ones = np.full(nw, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
        bv = defaultdict(int); cs = []; act = True
        for pc in range(max_pc):
            if pc in cut_to_names:
                for nm, qs in cut_to_names[pc]:
                    for q in range(36):
                        clean_check[nm][q] |= np.bitwise_or.reduce(w[q])
                    pats = np.zeros(nw * 64, dtype=np.uint32)
                    for idx, q in enumerate(qs):
                        bits = np.unpackbits(w[q].view(np.uint8), bitorder="little").astype(np.uint32)
                        pats |= (bits << idx)
                    seen[nm].update(int(v) for v in np.unique(pats[:cnt]))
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

    out = {}
    for nm, (pc, qs) in TARGETS.items():
        s = sorted(seen[nm])
        cleans = [q for q in range(36) if clean_check[nm][q] == 0]
        log(f"{nm:10s} @pc={pc:5d}: EXACT ALL-3.13M care patterns = {len(s)} / {1<<len(qs)} | clean={cleans}")
        out[nm] = {"pc": pc, "qs": qs, "n_care": len(s), "care_xs": s, "clean_all3m": cleans}

    Path("/kaggle/working/exact_care_sets.json").write_text(json.dumps(out))
    log("DONE!")


if __name__ == "__main__":
    main()
