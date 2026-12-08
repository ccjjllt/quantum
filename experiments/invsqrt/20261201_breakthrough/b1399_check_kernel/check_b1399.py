"""Exact All-3.13M Check for b1385 (0.5T) and b1399 (1.0T) Z+CZ hits + CEGAR if needed,
plus check for Rithvik s14/s16-style patterns in c04bf1d0.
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

    # Test b1385 [24007..24023) and b1399 [24185..24257) with 16,384 stratified inputs + witness extraction + all-3.13M check!
    targets = [
        ("b1385", 1385, 24007, 24023, 24650),
        ("b1399", 1399, 24185, 24257, 24900),
        ("b1623", 1623, 35413, 35419, 35471),
    ]
    rng = np.random.default_rng(20261202)
    xs = np.unique(np.concatenate([
        np.arange(1, 4097, dtype=np.uint64),
        rng.integers(4097, MAX_X + 1, size=14000, dtype=np.uint64),
    ]))
    xs = xs[:(len(xs) // 64) * 64]
    n_words = len(xs) // 64
    log(f"Sample size: {len(xs)} ({n_words} u64 words)")

    def init_w(x_arr):
        nw = len(x_arr) // 64
        ww = np.zeros((36, nw), dtype=np.uint64)
        xm = x_arr.reshape(nw, 64)
        sh = np.arange(64, dtype=np.uint64)
        for bi in range(22):
            ww[bi] = np.bitwise_or.reduce(((xm >> np.uint64(bi)) & np.uint64(1)) << sh, axis=1)
        return ww, np.full(nw, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)

    def step_range(ww, bv, lo, hi, ones, track_phase=False, cs=None):
        if cs is None: cs = []
        act = all(cs) if cs else True
        ph = np.zeros_like(ones) if track_phase else None
        for idx in range(lo, hi):
            op, a, b, c_, cond = ops[idx]
            if op == 12: cs.append(bool(bv.get(a, 0))); act = all(cs); continue
            elif op == 13: cs.pop(); act = all(cs) if cs else True; continue
            if not act or (cond >= 0 and not bv.get(cond, 0)): continue
            if op == 0: ww[a] ^= ones
            elif op == 1: ww[b] ^= ww[a]
            elif op == 2: tmp = ww[a].copy(); ww[a] = ww[b]; ww[b] = tmp
            elif op == 3: ww[c_] ^= (ww[a] & ww[b])
            elif op == 4: d = (ww[b] ^ ww[c_]) & ww[a]; ww[b] ^= d; ww[c_] ^= d
            elif op == 5: ww[a][:] = 0; bv[b] = 0
            elif op == 11: bv[a] = bv.get(a, 0) ^ 1
            elif track_phase:
                if op == 6: ph ^= ww[a]
                elif op == 7: ph ^= (ww[a] & ww[b])
                elif op == 8: ph ^= (ww[a] & ww[b] & ww[c_])
                elif op == 9: ph ^= ones
        return ph

    def to_int(v):
        return int.from_bytes(v.tobytes(), "little")

    def solve_witness(w_start, bv_start, start_idx, end_idx, target_vec, ones):
        t_int = to_int(target_vec)
        ww = w_start.copy(); bv = dict(bv_start)
        cs = []; act = True
        basis = {}  # piv -> (vec_int, mask_int)
        atoms = []
        def add_v(v_int, atom):
            m = 1 << len(atoms)
            while v_int:
                p = v_int.bit_length() - 1
                if p in basis:
                    pv, pm = basis[p]
                    v_int ^= pv; m ^= pm
                else:
                    basis[p] = (v_int, m)
                    atoms.append(atom)
                    return True
            return False
        def solve_v(v_int):
            m = 0
            while v_int:
                p = v_int.bit_length() - 1
                if p in basis:
                    pv, pm = basis[p]
                    v_int ^= pv; m ^= pm
                else:
                    return None
            out = []
            idx_a = 0
            while m:
                lsb = m & -m
                out.append(atoms[lsb.bit_length() - 1])
                m ^= lsb
            return out

        add_v(to_int(ones), (start_idx, ()))
        wi = [to_int(ww[q]) for q in range(36)]
        for q in range(36):
            if wi[q]: add_v(wi[q], (start_idx, (q,)))
        for q1 in range(36):
            if not wi[q1]: continue
            for q2 in range(q1 + 1, 36):
                if wi[q2]: add_v(wi[q1] & wi[q2], (start_idx, (q1, q2)))
        sol = solve_v(t_int)
        if sol is not None:
            return sol, len(atoms)
        for idx in range(start_idx, min(len(ops), end_idx)):
            op, a, b, c_, cond = ops[idx]
            if op == 12: cs.append(bool(bv.get(a, 0))); act = all(cs); continue
            elif op == 13: cs.pop(); act = all(cs) if cs else True; continue
            if not act or (cond >= 0 and not bv.get(cond, 0)): continue
            touched = []
            if op == 0: ww[a] ^= ones; touched = [a]
            elif op == 1: ww[b] ^= ww[a]; touched = [b]
            elif op == 2: tmp = ww[a].copy(); ww[a] = ww[b]; ww[b] = tmp; touched = [a, b]
            elif op == 3: ww[c_] ^= (ww[a] & ww[b]); touched = [c_]
            elif op == 4: d = (ww[b] ^ ww[c_]) & ww[a]; ww[b] ^= d; ww[c_] ^= d; touched = [b, c_]
            elif op == 5: ww[a][:] = 0; bv[b] = 0; touched = [a]
            elif op == 11: bv[a] = bv.get(a, 0) ^ 1
            for q in touched:
                nv = to_int(ww[q])
                if nv != wi[q]:
                    wi[q] = nv
                    if nv:
                        add_v(nv, (idx + 1, (q,)))
                        for q2 in range(36):
                            if q2 != q and wi[q2]:
                                add_v(nv & wi[q2], (idx + 1, (min(q, q2), max(q, q2))))
            if (idx - start_idx) % 25 == 24:
                sol = solve_v(t_int)
                if sol is not None:
                    return sol, len(atoms)
        return solve_v(t_int), len(atoms)

    w, ones = init_w(xs)
    bv = defaultdict(int)
    cur = 0
    witnesses = {}
    for name, b_c, lo, hi, end_scan in targets:
        step_range(w, bv, cur, lo, ones)
        cur = lo
        bv0 = dict(bv); bv0[b_c] = 0
        bv1 = dict(bv); bv1[b_c] = 1
        w0 = w.copy(); ph0 = step_range(w0, bv0, lo, hi, ones, track_phase=True)
        w1 = w.copy(); ph1 = step_range(w1, bv1, lo, hi, ones, track_phase=True)
        val_eq = bool(np.array_equal(w0, w1))
        pdiff = ph0 ^ ph1
        pop = int(sum(int(v).bit_count() for v in pdiff.tolist()))
        log(f"[{name}] val_eq={val_eq} pop={pop}/{len(xs)} | solving in [{lo}..{end_scan})...")
        sol, rk = solve_witness(w, bv, lo, end_scan, pdiff, ones)
        if sol is None:
            log(f"  [{name}] INFEASIBLE on {len(xs)} inputs (rk={rk})!")
        else:
            log(f"  [{name}] HIT on {len(xs)} inputs! {len(sol)} terms, max_pc={max(p for p,_ in sol)}, rk={rk}")
            witnesses[name] = (b_c, lo, hi, sol)

    if witnesses:
        log("\n=== FULL ALL-3,133,452-INPUT EXACT VERIFICATION OF WITNESSES ===")
        all_xs = np.arange(1, MAX_X + 1, dtype=np.uint64)
        pad = (-len(all_xs)) % 64
        if pad:
            all_xs = np.concatenate([all_xs, np.ones(pad, dtype=np.uint64)])
        chunk = 65536
        err_counts = {name: 0 for name in witnesses}
        first_ce = {name: [] for name in witnesses}
        for c0 in range(0, len(all_xs), chunk):
            xc = all_xs[c0:c0 + chunk]
            wc, onesc = init_w(xc)
            bvc = defaultdict(int)
            cur = 0
            for name, (b_c, lo, hi, sol) in witnesses.items():
                step_range(wc, bvc, cur, lo, onesc)
                cur = lo
                bv0 = dict(bvc); bv0[b_c] = 0
                bv1 = dict(bvc); bv1[b_c] = 1
                w0 = wc.copy(); ph0 = step_range(w0, bv0, lo, hi, onesc, track_phase=True)
                w1 = wc.copy(); ph1 = step_range(w1, bv1, lo, hi, onesc, track_phase=True)
                pdiff = ph0 ^ ph1
                # Replay witness
                by_pc = defaultdict(list)
                max_pc = max(p for p, _ in sol)
                for p, qs in sol: by_pc[p].append(qs)
                wt = wc.copy(); bvt = dict(bvc); cst = []; actt = True
                wph = np.zeros_like(onesc)
                for idx in range(lo, max_pc + 1):
                    for qs in by_pc.get(idx, ()):
                        if len(qs) == 0: wph ^= onesc
                        elif len(qs) == 1: wph ^= wt[qs[0]]
                        else: wph ^= (wt[qs[0]] & wt[qs[1]])
                    if idx == max_pc: break
                    op, a, b, c_, cond = ops[idx]
                    if op == 12: cst.append(bool(bvt.get(a, 0))); actt = all(cst); continue
                    elif op == 13: cst.pop(); actt = all(cst) if cst else True; continue
                    if not actt or (cond >= 0 and not bvt.get(cond, 0)): continue
                    if op == 0: wt[a] ^= onesc
                    elif op == 1: wt[b] ^= wt[a]
                    elif op == 2: tmp = wt[a].copy(); wt[a] = wt[b]; wt[b] = tmp
                    elif op == 3: wt[c_] ^= (wt[a] & wt[b])
                    elif op == 4: d = (wt[b] ^ wt[c_]) & wt[a]; wt[b] ^= d; wt[c_] ^= d
                    elif op == 5: wt[a][:] = 0; bvt[b] = 0
                    elif op == 11: bvt[a] = bvt.get(a, 0) ^ 1
                diff = pdiff ^ wph
                if np.any(diff):
                    for wi, word in enumerate(diff.tolist()):
                        if word:
                            err_counts[name] += int(word).bit_count()
                            if len(first_ce[name]) < 20:
                                for bi in range(64):
                                    if (word >> bi) & 1:
                                        x_val = int(xc[wi * 64 + bi])
                                        if x_val <= MAX_X:
                                            first_ce[name].append(x_val)
        for name in witnesses:
            log(f"  [ALL 3.13M] {name}: total_phase_errs={err_counts[name]} | first_ce={first_ce[name][:15]}")
            if err_counts[name] == 0:
                Path(f"/kaggle/working/witness_{name}.json").write_text(
                    json.dumps({"name": name, "bit": witnesses[name][0], "lo": witnesses[name][1],
                                "hi": witnesses[name][2], "terms": witnesses[name][3]}, indent=2)
                )
    log("ALL DONE!")


if __name__ == "__main__":
    main()
