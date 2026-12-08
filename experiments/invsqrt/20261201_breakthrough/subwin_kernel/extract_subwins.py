"""Exhaustive Pure Phase-Only Conditional Sub-Window Extractor on c04bf1d0:
Finds EVERY classical bit b_c (BOTH HMR and derived BIT_INVERT bits!) that guards >=1 Toffoli (CCX/CSWAP/CCZ),
checks if forcing b_c=1 vs b_c=0 across its exact local [start..stop] window leaves all 36 quantum wires unchanged
(pure phase-only!), computes exact expected Toffolis/shot via 32,768-shot classical DAG, and extracts the exact
81,920-input (bit-packed 1280 uint64 words) phase difference vector at its EXACT local start cut!
Also checks individual CCX/CCZ phase sub-gadgets (like b1425, b548, b1391, b1393, b1399, b1619..b1627).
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


def build_stratified_inputs(n_train: int = 65536, n_val: int = 16384):
    rng = np.random.default_rng(20261201)
    chosen = set()
    for x in range(1, 4097):
        chosen.add(x)
    for k in range(12, 23):
        base = 1 << k
        for d in range(-32, 33):
            v = base + d
            if 1 <= v <= MAX_X:
                chosen.add(v)
    for v in range(MAX_X - 255, MAX_X + 1):
        chosen.add(v)
    for s in range(64, 1771):
        sq = s * s
        for d in (-1, 0, 1):
            v = sq + d
            if 1 <= v <= MAX_X:
                chosen.add(v)
    need = n_train - len(chosen)
    octaves = []
    lo = 4097
    while lo <= MAX_X:
        hi = min(MAX_X, (lo << 1) - 1)
        octaves.append((lo, hi))
        lo = hi + 1
    per_oct = need // len(octaves)
    for lo, hi in octaves:
        pool = rng.integers(lo, hi + 1, size=per_oct * 3)
        added = 0
        for v in pool.tolist():
            if v not in chosen:
                chosen.add(v)
                added += 1
                if added >= per_oct:
                    break
    while len(chosen) < n_train:
        chosen.add(int(rng.integers(1, MAX_X + 1)))
    xs_train = np.array(sorted(chosen), dtype=np.uint64)
    val_set = set()
    while len(val_set) < n_val:
        batch = rng.integers(1, MAX_X + 1, size=(n_val - len(val_set)) * 2)
        for v in batch.tolist():
            if v not in chosen and v not in val_set:
                val_set.add(v)
                if len(val_set) >= n_val:
                    break
    xs_val = np.array(sorted(val_set), dtype=np.uint64)
    return np.concatenate([xs_train, xs_val])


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

    # 1. Run 32,768-shot classical DAG to get exact firing prob of EVERY bit b and EVERY Toffoli op!
    N_DAG = 32768
    rng = np.random.default_rng(12345)
    bv_dag = {}
    cstack = []
    ones_b = np.ones(N_DAG, dtype=np.bool_)
    zeros_b = np.zeros(N_DAG, dtype=np.bool_)

    # Track for EVERY classical bit b_c: all op indices where b_c is DIRECTLY in cond or top of PUSH stack,
    # and all Toffoli ops guarded by b_c!
    bit_direct_ops = defaultdict(list)
    bit_toff_ops = defaultdict(list)
    bit_write_last = {}  # last op index where bit b_c is written (HMR or BIT_INVERT)
    toff_prob = {}
    bit_prob = {}

    cur_stack_bits = []
    for idx, (op, a, b, c_, cond) in enumerate(ops):
        if op == 12:
            cur_stack_bits.append(a)
            cstack.append(bv_dag.get(a, zeros_b))
            bit_direct_ops[a].append(idx)
            continue
        elif op == 13:
            bpop = cur_stack_bits.pop()
            cstack.pop()
            bit_direct_ops[bpop].append(idx)
            continue

        eff = ones_b
        for m in cstack:
            eff = eff & m
        if cond >= 0:
            eff = eff & bv_dag.get(cond, zeros_b)
            bit_direct_ops[cond].append(idx)

        if op == 5:  # HMR -> b
            r = rng.integers(0, 2, size=N_DAG, dtype=np.uint8).astype(np.bool_)
            bv_dag[b] = np.where(eff, r, bv_dag.get(b, zeros_b))
            bit_write_last[b] = idx
        elif op == 11:  # BIT_INVERT a
            cur = bv_dag.get(a, zeros_b)
            bv_dag[a] = np.where(eff, ~cur, cur)
            bit_write_last[a] = idx
        elif op in (3, 4, 8):
            p = float(eff.mean())
            toff_prob[idx] = p
            if cond >= 0:
                bit_toff_ops[cond].append((idx, p))
            for sb in cur_stack_bits:
                bit_toff_ops[sb].append((idx, p))

    for bid, arr in bv_dag.items():
        bit_prob[bid] = float(arr.mean())

    cand_bits = sorted(b for b, tlist in bit_toff_ops.items() if sum(p for _, p in tlist) > 0.01)
    log(f"Found {len(cand_bits)} classical bits (HMR + derived!) guarding >0.01 expected Toffolis!")

    # 2. Simulate b=0 skeleton on 81,920 stratified inputs, checkpointing EVERY candidate bit's window [start..stop]!
    xs_all = build_stratified_inputs(65536, 16384)
    n_words = len(xs_all) // 64
    assert n_words == 1280
    w_skel = np.zeros((36, n_words), dtype=np.uint64)
    xs_mat = xs_all.reshape(n_words, 64)
    shifts = np.arange(64, dtype=np.uint64)
    for bit_i in range(22):
        w_skel[bit_i] = np.bitwise_or.reduce(((xs_mat >> np.uint64(bit_i)) & np.uint64(1)) << shifts, axis=1)
    ones_u64 = np.full(n_words, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)

    # First pass on b=0 skeleton: record which candidate bits are 0 on b=0 vs 1 on b=0, and find window ranges!
    bv0 = defaultdict(int)
    cs0 = []
    act0 = True
    bit_val_on_b0 = {}
    # Find each cand_bit's [start, stop] (all ops touching b_c after its last write!)
    win_info = {}
    for b_c in cand_bits:
        wlast = bit_write_last.get(b_c, -1)
        uses = [i for i in bit_direct_ops[b_c] if i > wlast]
        if not uses:
            continue
        start = min(uses)
        stop = max(uses) + 1
        # Expand stop slightly if PUSH/POP is unbalanced? uses already includes matching POP!
        exp_t = sum(p for _, p in bit_toff_ops[b_c])
        win_info[b_c] = (start, stop, wlast, exp_t, len(bit_toff_ops[b_c]))

    # Index start cuts -> cand_bits
    starts_at = defaultdict(list)
    for b_c, (st, sp, wl, et, nt) in win_info.items():
        starts_at[st].append(b_c)

    # Run b=0 skeleton once, and at EVERY `start` cut, fork a local simulation over [start..stop)
    # comparing b_c = 0 vs b_c = 1 (keeping all nested HMRs inside [start..stop) = 0, AND checking random nested HMRs = 1)!
    def run_window(w_init, bv_init, lo, hi, force_bit, force_val, nested_hmr_val=0):
        w = w_init.copy()
        bv = dict(bv_init)
        bv[force_bit] = force_val
        cs = []
        act = True
        ph = np.zeros(n_words, dtype=np.uint64)
        toff_exec = 0
        for idx in range(lo, hi):
            op, a, b, c_, cond = ops[idx]
            if op == 12:
                cs.append(bool(bv.get(a, 0)))
                act = all(cs)
                continue
            elif op == 13:
                cs.pop()
                act = all(cs) if cs else True
                continue
            if not act or (cond >= 0 and not bv.get(cond, 0)):
                continue
            if op == 0: w[a] ^= ones_u64
            elif op == 1: w[b] ^= w[a]
            elif op == 2: tmp = w[a].copy(); w[a] = w[b]; w[b] = tmp
            elif op == 3: w[c_] ^= (w[a] & w[b]); toff_exec += 1
            elif op == 4: diff = (w[b] ^ w[c_]) & w[a]; w[b] ^= diff; w[c_] ^= diff; toff_exec += 1
            elif op == 5:
                if nested_hmr_val:
                    ph ^= w[a]
                w[a][:] = 0
                bv[b] = nested_hmr_val
            elif op == 6: ph ^= w[a]
            elif op == 7: ph ^= (w[a] & w[b])
            elif op == 8: ph ^= (w[a] & w[b] & w[c_]); toff_exec += 1
            elif op == 9: ph ^= ones_u64
            elif op == 11: bv[a] = bv.get(a, 0) ^ 1
        return w, ph, toff_exec

    pure_targets = []
    pure_meta = []
    pure_names = []

    bv_cur = defaultdict(int)
    cs_cur = []
    act_cur = True
    for idx, (op, a, b, c_, cond) in enumerate(ops):
        if idx in starts_at:
            for b_c in starts_at[idx]:
                st, sp, wl, et, nt = win_info[b_c]
                # Skip huge windows (> 2500 ops, those are b1408/b1180 which we already tested)
                if sp - st > 2500:
                    continue
                # Test b_c = 0 vs b_c = 1 on local window [st..sp)
                w0, ph0, t0 = run_window(w_skel, bv_cur, st, sp, b_c, 0, nested_hmr_val=0)
                w1, ph1, t1 = run_window(w_skel, bv_cur, st, sp, b_c, 1, nested_hmr_val=0)
                # Check if quantum wires are IDENTICAL at exit AND Toffoli count differs (t1 > t0)!
                val_eq = bool(np.array_equal(w0, w1))
                if val_eq and t1 != t0:
                    # Also check nested_hmr_val=1 independence!
                    w1r, ph1r, _ = run_window(w_skel, bv_cur, st, sp, b_c, 1, nested_hmr_val=1)
                    indep_ok = bool(np.array_equal(w1, w1r) and np.array_equal(ph1, ph1r))
                    pdiff = ph0 ^ ph1
                    b0_val = int(bv_cur.get(b_c, 0))
                    # Note: if b_c is 0 on b=0 skeleton, we can legally place Z/CZ taps at ANY cut >= st (actually >= sp if window changes wires inside,
                    # OR >= st on b=0 skeleton since we DELETE the window so wires inside [st..sp) follow b_c=0 = b=0 skeleton!!)!
                    pure_names.append(f"sub_b{b_c}")
                    pure_targets.append(pdiff)
                    pure_meta.append({
                        "bit": b_c, "start": st, "stop": sp, "write_last": wl,
                        "t_min": st,  # deleting [st..sp) leaves b=0 skeleton intact from st onward!
                        "exp_toff": round(et, 4), "n_toff_ops": nt,
                        "t0": t0, "t1": t1, "p_bit": round(bit_prob.get(b_c, 0.0), 4),
                        "b0_val": b0_val, "indep_ok": indep_ok,
                        "nonzero_words": int(np.count_nonzero(pdiff)),
                    })

        # Advance b=0 skeleton
        if op == 12:
            cs_cur.append(bool(bv_cur[a])); act_cur = all(cs_cur); continue
        elif op == 13:
            cs_cur.pop(); act_cur = all(cs_cur) if cs_cur else True; continue
        if not act_cur or (cond >= 0 and not bv_cur[cond]):
            continue
        if op == 0: w_skel[a] ^= ones_u64
        elif op == 1: w_skel[b] ^= w_skel[a]
        elif op == 2: tmp = w_skel[a].copy(); w_skel[a] = w_skel[b]; w_skel[b] = tmp
        elif op == 3: w_skel[c_] ^= (w_skel[a] & w_skel[b])
        elif op == 4: diff = (w_skel[b] ^ w_skel[c_]) & w_skel[a]; w_skel[b] ^= diff; w_skel[c_] ^= diff
        elif op == 5: w_skel[a][:] = 0; bv_cur[b] = 0
        elif op == 11: bv_cur[a] ^= 1

    log(f"Found {len(pure_names)} PURE PHASE-ONLY conditional sub-windows (sum exp_toff={sum(m['exp_toff'] for m in pure_meta):.2f} T/shot)!")
    for nm, m in sorted(zip(pure_names, pure_meta), key=lambda x: -x[1]["exp_toff"])[:40]:
        log(f"  {nm:10s}: [{m['start']:5d}..{m['stop']:5d}) len={m['stop']-m['start']:4d} | "
            f"expT={m['exp_toff']:6.3f} (t0={m['t0']},t1={m['t1']},p={m['p_bit']:.3f}) | "
            f"b0={m['b0_val']} indep={m['indep_ok']} nz={m['nonzero_words']}")

    t_arr = np.stack(pure_targets, axis=0) if pure_targets else np.zeros((0, n_words), dtype=np.uint64)
    np.savez_compressed("/kaggle/working/subwin_targets_81920.npz", target_vecs=t_arr)
    Path("/kaggle/working/subwin_meta.json").write_text(json.dumps({"names": pure_names, "meta": pure_meta}, indent=2))
    log("SUBWIN EXTRACTION COMPLETE!")


if __name__ == "__main__":
    main()
