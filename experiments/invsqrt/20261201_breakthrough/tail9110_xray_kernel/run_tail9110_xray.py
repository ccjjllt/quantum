"""3-second All-3,133,452-Input X-Ray of FwdDiv2_tail [9110..10545) + Phaser [10545..11689)
in c04bf1d0 to discover exact supports of t1, t3, t6, t7, q19_a, q19_b, q19_c!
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
MAX_X = 3_133_452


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
    raw_lines = [ln.strip() for ln in str(c).splitlines() if ln.strip() and not ln.startswith(("REGISTER", "APPEND_TO_REGISTER"))]
    ops = parse_ops(raw_lines)
    log(f"Loaded c04bf1d0: Q={c.num_qubits}, ops={len(ops)}")

    # Probes: (name, pc_after_op, wire)
    PROBES = [
        ("t0_q20_9111",    9111,  20),
        ("t1_q19_9112",    9112,  19),
        ("t2_q20_9142",    9142,  20),
        ("t3_q18_9183",    9183,  18),
        ("t4_q20_9281",    9281,  20),
        ("t5_q19_9337",    9337,  19),
        ("t6_q20_9433",    9433,  20),
        ("t7_q18_9654",    9654,  18),
        ("q19a_10134",    10134,  19),
        ("q19b_10188",    10188,  19),
        ("q19c_10299",    10299,  19),
        ("p_q18_10694",   10694,  18),
        ("p_q20_11687",   11687,  20),
    ]
    probe_by_pc = defaultdict(list)
    for nm, pc, q in PROBES:
        probe_by_pc[pc].append((nm, q))

    max_pc = max(pc for _, pc, _ in PROBES) + 1
    counts = {nm: 0 for nm, _, _ in PROBES}
    xs_hit = {nm: [] for nm, _, _ in PROBES}

    # Also capture FULL 36-bit wire state at pc=9110 whenever t1==1 (and check how many distinct states!)
    t1_states_9110 = {}  # x -> int(36-bit state at 9110)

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
        w_at_9110 = None
        for pc in range(max_pc):
            if pc == 9110:
                w_at_9110 = w.copy()
            if pc in probe_by_pc:
                for nm, q in probe_by_pc[pc]:
                    bits = np.unpackbits(w[q].view(np.uint8), bitorder="little")[:cnt]
                    idx1 = np.flatnonzero(bits)
                    counts[nm] += int(len(idx1))
                    if len(xs_hit[nm]) < 200 and len(idx1) > 0:
                        for j in idx1[:200 - len(xs_hit[nm])]:
                            xs_hit[nm].append(int(all_xs[i0 + j]))
                    if nm == "t1_q19_9112" and len(idx1) > 0 and len(t1_states_9110) < 20000:
                        for j in idx1:
                            word = int(j) >> 6; bit = int(j) & 63
                            st_int = 0
                            for qq in range(36):
                                if (int(w_at_9110[qq, word]) >> bit) & 1:
                                    st_int |= (1 << qq)
                            t1_states_9110[int(all_xs[i0 + j])] = st_int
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

    log("=== EXACT ALL-3,133,452-INPUT ACTIVATION COUNTS IN [9110..11689) ===")
    for nm, pc, q in PROBES:
        log(f"  {nm:15s} (@{pc:5d} q{q:2d}): count = {counts[nm]:8d} / {MAX_X} | sample xs = {xs_hit[nm][:20]}")

    # Check if EVERY non-zero x in t6_q20_9433 is tiny or what!
    log(f"Total t1_states_9110 captured: {len(t1_states_9110)}")
    out = {
        "counts": counts,
        "xs_hit": xs_hit,
        "t1_x_min": min(t1_states_9110.keys()) if t1_states_9110 else None,
        "t1_x_max": max(t1_states_9110.keys()) if t1_states_9110 else None,
    }
    Path("/kaggle/working/tail9110_xray.json").write_text(json.dumps(out, indent=2))
    log("DONE!")


if __name__ == "__main__":
    main()
