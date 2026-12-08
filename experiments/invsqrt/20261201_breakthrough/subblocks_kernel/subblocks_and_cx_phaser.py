"""Extract ALL value-invariant repair sub-blocks (e.g. b1409..b1567, b1181..b1359, div2 sub-blocks, PUSH/POP blocks),
check exact Toffoli impact of zeroing our 5 Z+CZ hits (b326, b1387, b518, b515, b503),
AND run in-place 0T CX phaser conditioning search on all 33 Z_POW rotations!"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import tempfile
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.optimize import linprog

T0 = time.time()
INPUT_ROOT = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working")
SOTA_SHA = "c04bf1d09ff7e51bede10680cdeef79e87781dfa5c179fa2bea34f28a4cafa87"
MAX_X = 3_133_452
WIDTH = 22
MASK64 = (1 << 64) - 1


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_comp_and_sota():
    comp_dir = ver_path = sota_path = None
    for root, _, files in os.walk(INPUT_ROOT, followlinks=True):
        if "kickmix.so" in files:
            comp_dir = Path(root).parent
        if "verify_submission_invsqrt.py" in files:
            ver_path = Path(root) / "verify_submission_invsqrt.py"
        if sota_path is None and "invsqrt.kmb" in files:
            p = Path(root) / "invsqrt.kmb"
            if file_sha256(p) == SOTA_SHA:
                sota_path = p
        if sota_path is None and "submission.zip" in files:
            zp = Path(root) / "submission.zip"
            try:
                with ZipFile(zp) as zf:
                    if "invsqrt.kmb" in zf.namelist():
                        data = zf.read("invsqrt.kmb")
                        if hashlib.sha256(data).hexdigest() == SOTA_SHA:
                            out = Path(tempfile.mkdtemp(prefix="sota_")) / "invsqrt.kmb"
                            out.write_bytes(data)
                            sota_path = out
            except Exception:
                pass
    assert comp_dir and ver_path and sota_path
    return comp_dir, ver_path, sota_path


def parse_cond(expr: str) -> tuple[tuple[int, bool], ...]:
    out = []
    for p in re.split(r"[&\s]+", expr.strip()):
        if not p:
            continue
        inv = p.startswith(("!", "~"))
        if inv:
            p = p[1:]
        out.append((int(p[1:]), inv))
    return tuple(out)


def parse_circuit(circuit):
    regs, ops = [], []
    stack = []
    for raw in str(circuit).splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(("REGISTER", "APPEND_TO_REGISTER")):
            regs.append(line)
            continue
        ic = ()
        body = line
        if " if " in line:
            body, cstr = line.split(" if ", 1)
            ic = parse_cond(cstr)
        toks = body.split()
        op, args = toks[0], toks[1:]
        if op == "PUSH_CONDITION":
            stack.append((len(ops), ic))
            ops.append({"idx": len(ops), "raw": line, "op": op, "args": args,
                        "inline_cond": ic, "cond": tuple(c for _, f in stack for c in f), "depth": len(stack)})
            continue
        if op == "POP_CONDITION":
            popped_start, _ = stack.pop()
            ops.append({"idx": len(ops), "raw": line, "op": op, "args": args,
                        "inline_cond": (), "cond": tuple(c for _, f in stack for c in f), "depth": len(stack),
                        "match_push": popped_start})
            continue
        fc = tuple(c for _, f in stack for c in f) + ic
        ops.append({"idx": len(ops), "raw": line, "op": op, "args": args,
                    "inline_cond": ic, "cond": fc, "depth": len(stack)})
    return regs, ops


def pq(t: str) -> int:
    return int(t[1:])


def pb(t: str) -> int:
    return int(t[1:])


def is_toff(op: str) -> bool:
    return op in ("CCX", "CCZ", "CSWAP")


def eval_cond(cond, bv) -> bool:
    for b, inv in cond:
        v = bv.get(b, 0) ^ (1 if inv else 0)
        if v == 0:
            return False
    return True


def pack_xs(xs: np.ndarray, n_q: int, x_qs: list[int]) -> np.ndarray:
    w = len(xs) // 64
    xs_2d = xs.astype(np.uint64).reshape(w, 64)
    sh = np.arange(64, dtype=np.uint64)
    q = np.zeros((n_q, w), dtype=np.uint64)
    for bi, qid in enumerate(x_qs):
        q[qid] = (((xs_2d >> np.uint64(bi)) & np.uint64(1)) << sh).sum(axis=1, dtype=np.uint64)
    return q


def unpack_bits(words: np.ndarray) -> np.ndarray:
    sh = np.arange(64, dtype=np.uint64)
    return ((words[:, None] >> sh[None, :]) & np.uint64(1)).reshape(-1).astype(np.uint8)


def build_stratified_inputs(n_train: int = 65536, n_val: int = 16384):
    """EXACT SAME 81,920 inputs as diag_invsqrt.py (so vectors align bit-for-bit with invsqrt_trace_65536.npz!)."""
    rng = np.random.default_rng(20261201)
    chosen = set(range(1, 4097))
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
    return xs_train, xs_val


def simulate_classical_savings(ops, zero_hmr_bits: set[int], n_mc_w: int = 512) -> tuple[float, float, dict]:
    """Exact Monte Carlo expected Toffolis/shot BEFORE vs AFTER zeroing a set of HMR bits (renaming HMR dst to fresh bit)."""
    rng = np.random.default_rng(42)
    hmr_bits = sorted({pb(r["args"][1]) for r in ops if r["op"] == "HMR"})
    max_b = max(max(hmr_bits), max((b for r in ops for b, _ in r["cond"]), default=0),
                max((pb(r["args"][0]) for r in ops if r["op"] == "BIT_INVERT"), default=0)) + 1
    rand_w = {b: rng.integers(0, 1 << 64, size=n_mc_w, dtype=np.uint64) for b in hmr_bits}
    ones = np.full(n_mc_w, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    n_mc = n_mc_w * 64

    def run_dag(zset):
        cb = np.zeros((max_b, n_mc_w), dtype=np.uint64)
        tot = 0.0
        per_op = {}
        for r in ops:
            op = r["op"]
            if op in ("PUSH_CONDITION", "POP_CONDITION"):
                continue
            cond = r["cond"]
            if cond:
                m = ones.copy()
                for b, inv in cond:
                    m &= (~cb[b]) if inv else cb[b]
            else:
                m = ones
            if is_toff(op):
                p = float(np.unpackbits(m.view(np.uint8)).sum()) / n_mc
                tot += p
                per_op[r["idx"]] = p
            elif op == "HMR":
                bid = pb(r["args"][1])
                src = np.zeros(n_mc_w, dtype=np.uint64) if bid in zset else rand_w[bid]
                if cond:
                    cb[bid] = (cb[bid] & (~m)) | (src & m)
                else:
                    cb[bid] = src
            elif op == "BIT_INVERT":
                tb = pb(r["args"][0])
                cb[tb] ^= m
        return tot, per_op

    t0, p0 = run_dag(set())
    t1, p1 = run_dag(zero_hmr_bits)
    return t0, t1, {"delta": t1 - t0}


def run_window_bp(ops, q_start, start, stop, force_true_bits=frozenset(), hmr_vals=None):
    """Run ops[start:stop] on bit-packed state q_start with initial classical bits force_true_bits=1."""
    q = q_start.copy()
    w = q.shape[1]
    ones = np.full(w, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    ph = np.zeros(w, dtype=np.uint64)
    bv = {b: 1 for b in force_true_bits}
    hv = hmr_vals or {}
    for i in range(start, stop):
        r = ops[i]
        op = r["op"]
        if op in ("PUSH_CONDITION", "POP_CONDITION"):
            continue
        cond = r["cond"]
        if cond and not eval_cond(cond, bv):
            continue
        args = r["args"]
        if op == "X":
            q[pq(args[0])] ^= ones
        elif op == "CX":
            q[pq(args[1])] ^= q[pq(args[0])]
        elif op == "CCX":
            q[pq(args[2])] ^= (q[pq(args[0])] & q[pq(args[1])])
        elif op == "SWAP":
            a, b = pq(args[0]), pq(args[1])
            q[a], q[b] = q[b].copy(), q[a].copy()
        elif op == "CSWAP":
            c, a, b = pq(args[0]), pq(args[1]), pq(args[2])
            d = (q[a] ^ q[b]) & q[c]
            q[a] ^= d
            q[b] ^= d
        elif op == "NEG":
            ph ^= ones
        elif op == "Z":
            ph ^= q[pq(args[0])]
        elif op == "CZ":
            ph ^= (q[pq(args[0])] & q[pq(args[1])])
        elif op == "CCZ":
            ph ^= (q[pq(args[0])] & q[pq(args[1])] & q[pq(args[2])])
        elif op == "HMR":
            qa, bid = pq(args[0]), pb(args[1])
            v = hv.get(bid, 0)
            bv[bid] = v
            if v:
                ph ^= q[qa]
            q[qa] = 0
        elif op == "BIT_INVERT":
            tb = pb(args[0])
            bv[tb] = bv.get(tb, 0) ^ 1
    return q, ph


def main():
    comp_dir, ver_path, sota_path = find_comp_and_sota()
    sys.path.insert(0, str(comp_dir / "kickmix"))
    import kickmix as km
    spec_mod = importlib.util.spec_from_file_location("verify_submission_invsqrt", str(ver_path))
    inv_ver = importlib.util.module_from_spec(spec_mod)
    sys.modules[spec_mod.name] = inv_ver
    spec_mod.loader.exec_module(inv_ver)

    c = km.Circuit.from_file(str(sota_path))
    x_reg_arr, _ = inv_ver.validate_registers(c, inv_ver.ProblemSpecInvSqrt.for_n_p(10))
    x_qs = [int(str(q)[1:]) for q in x_reg_arr]
    n_q = c.num_qubits
    regs, ops = parse_circuit(c)
    log(f"Loaded c04bf1d0: Q={n_q}, ops={len(ops)}")

    # -------------------------------------------------------------------------
    # PART 1: EXACT Toffoli savings of our 5 ALREADY-FOUND Z+CZ hits!
    # -------------------------------------------------------------------------
    log("=== PART 1: Exact Toffoli delta of our 5 already-found Z+CZ hits ===")
    for label, zset in [
        ("b326 only", {326}),
        ("b1387 only", {1387}),
        ("b518 only", {518}),
        ("b515 only", {515}),
        ("b503 only", {503}),
        ("b503+515+518", {503, 515, 518}),
        ("ALL 5 (326,1387,503,515,518)", {326, 1387, 503, 515, 518}),
        ("b326+b1180", {326, 1180}),
        ("b1387+b1388", {1387, 1388}),
        ("b1387+b1384+b1388", {1387, 1384, 1388}),
    ]:
        t0, t1, info = simulate_classical_savings(ops, zset, n_mc_w=512)
        log(f"  Zero {label:30s}: {t0:.4f} -> {t1:.4f} (DELTA = {info['delta']:+.4f} T/shot = {36*info['delta']:+.2f} cost)")

    # Inspect the exact BIT_INVERT definitions around b326, b1387, b522, b1409..1567, b1181..1359, b538!
    log("=== Inspecting BIT_INVERT structure of key derived bits ===")
    for db in (522, 1358, 1359, 1266, 1267, 1318, 1319, 1409, 1451, 1493, 1535, 1567, 1181, 538):
        writers = [r for r in ops if (r["op"] == "BIT_INVERT" and pb(r["args"][0]) == db)
                   or (r["op"] == "HMR" and pb(r["args"][1]) == db)]
        t_uses = [r for r in ops if is_toff(r["op"]) and any(cb == db for cb, _ in r["cond"])]
        log(f"  b{db:4d}: {len(writers)} writes, {len(t_uses)} Toffolis | writes={[ (r['idx'], r['raw'], r['cond']) for r in writers[:5] ]}")

    # -------------------------------------------------------------------------
    # PART 2: Disassemble ALL PUSH_CONDITION..POP_CONDITION windows containing >= 1 Toffoli!
    # Check which windows are VALUE-INVARIANT (pure phase!) and extract their exact 81,920-input phase vectors!
    # -------------------------------------------------------------------------
    log("=== PART 2: Extracting ALL value-invariant PUSH_CONDITION sub-windows (for Colab T4 Z+CZ / CCZ!) ===")
    # Find ALL matched PUSH_CONDITION .. POP_CONDITION intervals at ANY nesting depth that contain >= 1 Toffoli!
    push_blocks = []
    for r in ops:
        if r["op"] == "POP_CONDITION":
            s = r["match_push"]
            e = r["idx"] + 1
            t_cnt = sum(1 for j in range(s, e) if is_toff(ops[j]["op"]))
            if t_cnt >= 1:
                cond_bits = [c[0] for c in ops[s]["cond"]]
                push_blocks.append((s, e, t_cnt, ops[s]["depth"], cond_bits, ops[s]["raw"]))
    log(f"Found {len(push_blocks)} PUSH..POP blocks containing >=1 Toffoli!")

    # Also find ALL contiguous derived-bit repair windows (like b1409..b1567, b1181..b1359, b538..)!
    # Check depth-1 PUSH blocks first, print top 40 by Toffoli count!
    push_blocks.sort(key=lambda x: (-x[2], x[0]))
    for s, e, tc, dep, cbs, raw in push_blocks[:35]:
        log(f"  PUSH [{s:5d}..{e:5d}) len={e-s:4d} toff={tc:2d} depth={dep} cond={cbs} | {raw}")

    # Now trace the b=0 skeleton on the EXACT SAME 81,920 inputs as diag_invsqrt.py!
    # Snapshot wire states at the start of EVERY PUSH..POP block with t_cnt >= 1 (on b=0 skeleton)!
    #Wait: also check if ANY outer condition is active; test depth==1 blocks cleanly (all 81,920 inputs!)
    xs_tr, xs_va = build_stratified_inputs(65536, 16384)
    xs_both = np.concatenate([xs_tr, xs_va])
    q_cur = pack_xs(xs_both, n_q, x_qs)
    ones = np.full(q_cur.shape[1], np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)

    # Identify all depth-1 blocks (or any block whose outer cond is empty) and all derived-bit windows
    # Collect start cuts we need to snapshot!
    d1_blocks = [b for b in push_blocks if b[3] == 1]
    d1_blocks.sort(key=lambda x: x[0])
    log(f"Testing ALL {len(d1_blocks)} depth-1 PUSH..POP blocks for value-invariance & extracting 81,920-bit phase vectors...")

    # Map start_cut -> list of blocks starting there
    by_start = defaultdict(list)
    for b in d1_blocks:
        by_start[b[0]].append(b)

    sub_names = []
    sub_meta = []
    sub_vecs = []
    bv_skel = {}

    for i, r in enumerate(ops):
        if i in by_start:
            for (s, e, tc, dep, cbs, raw) in by_start[i]:
                # Run window [s, e) with cbs forced to 1 (and all nested HMRs=0) vs skipped (q_cur unchanged)!
                # Wait: inside [s, e), are there any UNCONDITIONAL ops? No, everything inside depth-1 PUSH is gated by cbs!
                q_after, ph_win = run_window_bp(ops, q_cur, s, e, force_true_bits=set(cbs))
                val_inv = bool(np.array_equal(q_after, q_cur))
                # Also verify with a random nested HMR transcript inside [s, e) that value stays invariant and phase stays identical!
                inner_hmrs = [pb(ops[j]["args"][1]) for j in range(s, e) if ops[j]["op"] == "HMR"]
                ph_stable = True
                if val_inv and inner_hmrs:
                    rng_i = np.random.default_rng(s)
                    hv = {hb: int(rng_i.integers(0, 2)) for hb in inner_hmrs}
                    q_a2, ph_w2 = run_window_bp(ops, q_cur, s, e, force_true_bits=set(cbs), hmr_vals=hv)
                    if not (np.array_equal(q_a2, q_cur) and np.array_equal(ph_w2, ph_win)):
                        ph_stable = False
                if val_inv and ph_win.any():
                    sub_names.append(f"push_{s}_{e}_b{cbs[0]}")
                    sub_meta.append({
                        "start": s, "stop": e, "n_toff": tc, "cond_bits": cbs,
                        "inner_hmrs": len(inner_hmrs), "ph_stable": ph_stable, "raw": raw,
                    })
                    sub_vecs.append(ph_win)

        # Advance b=0 skeleton!
        op = r["op"]
        if op in ("PUSH_CONDITION", "POP_CONDITION"):
            continue
        cond = r["cond"]
        if cond and not eval_cond(cond, bv_skel):
            continue
        args = r["args"]
        if op == "BIT_INVERT":
            bv_skel[pb(args[0])] = bv_skel.get(pb(args[0]), 0) ^ 1
        elif op == "X":
            q_cur[pq(args[0])] ^= ones
        elif op == "CX":
            q_cur[pq(args[1])] ^= q_cur[pq(args[0])]
        elif op == "CCX":
            q_cur[pq(args[2])] ^= (q_cur[pq(args[0])] & q_cur[pq(args[1])])
        elif op == "SWAP":
            a, b = pq(args[0]), pq(args[1])
            q_cur[a], q_cur[b] = q_cur[b].copy(), q_cur[a].copy()
        elif op == "CSWAP":
            c_, a, b = pq(args[0]), pq(args[1]), pq(args[2])
            d = (q_cur[a] ^ q_cur[b]) & q_cur[c_]
            q_cur[a] ^= d
            q_cur[b] ^= d
        elif op == "HMR":
            qa, bid = pq(args[0]), pb(args[1])
            bv_skel[bid] = 0
            q_cur[qa] = 0

    log(f"Extracted {len(sub_vecs)} value-invariant depth-1 PUSH..POP phase sub-blocks! "
        f"(ph_stable=True: {sum(1 for m in sub_meta if m['ph_stable'])}, total Toffolis inside: {sum(m['n_toff'] for m in sub_meta)})")
    for nm, m in sorted(zip(sub_names, sub_meta), key=lambda x: -x[1]["n_toff"])[:25]:
        log(f"  SUB {nm:22s}: n_toff={m['n_toff']:2d} inner_hmr={m['inner_hmrs']:2d} stable={m['ph_stable']} | {m['raw']}")

    # Save sub-block targets as compact .npz (just ~100-200 rows x 1280 uint64 = ~1.5 MB!!)
    sub_mat = np.stack(sub_vecs, axis=0) if sub_vecs else np.zeros((0, q_cur.shape[1]), dtype=np.uint64)
    np.savez_compressed(WORK_DIR / "subblock_targets.npz", target_vecs=sub_mat)
    (WORK_DIR / "subblock_meta.json").write_text(json.dumps({"names": sub_names, "meta": sub_meta}, indent=2))
    log(f"Saved subblock_targets.npz ({(WORK_DIR / 'subblock_targets.npz').stat().st_size / 1e6:.2f} MB) with {len(sub_names)} sub-blocks!")

    # -------------------------------------------------------------------------
    # PART 3: IN-PLACE 0T CX PHASER CONDITIONING ON EACH OF THE 33 Z_POW ROTATIONS!
    # Look: Replacing Z_POW(a) q_k by CX q_j q_k; Z_POW(a) q_k; CX q_j q_k changes column k from q_k -> q_k ^ q_j
    # FOR ZERO TOFFOLIS AND ZERO EXTRA ROTATIONS (still 33 rotations!!)!
    # Let's check EVERY single (k in 0..32, j != k live at rot_cut[k]) for margin jump (and 2-wire CX flips)!
    # -------------------------------------------------------------------------
    log("=== PART 3: Testing in-place 0T CX conditioning (q_k -> q_k ^ q_j) on all 33 Z_POW rotations! ===")
    zpow_meta = []
    for r in ops:
        if r["op"] == "Z_POW":
            qa, ang = (pq(r["args"][0]), Fraction(r["args"][1])) if r["args"][0].startswith("q") else (pq(r["args"][1]), Fraction(r["args"][0]))
            zpow_meta.append((r["idx"], qa, ang, inv_ver.z_pow_class(ang)))
    rot_meta = [z for z in zpow_meta if z[3] == "rotation"]
    n_rot = len(rot_meta)
    rot_cuts = [z[0] for z in rot_meta]
    rot_qs = [z[1] for z in rot_meta]

    # Run ALL 3,133,452 inputs once to get exact err_all, rot_mask_all, and active LP dual!
    all_xs = np.arange(1, MAX_X + 1, dtype=np.uint64)
    target_all, tol_all = inv_ver.reference_values(inv_ver.ProblemSpecInvSqrt.for_n_p(10), all_xs)
    pad = (-MAX_X) % 64
    xs_pad = np.concatenate([all_xs, np.ones(pad, dtype=np.uint64)])
    err_all = np.zeros(MAX_X, dtype=np.int64)
    rot_mask_all = np.zeros(MAX_X, dtype=np.uint64)
    scale = float(tol_all[-1])

    for s in range(0, len(xs_pad), 65536):
        e = min(s + 65536, len(xs_pad))
        re_ = min(e, MAX_X)
        cnt = re_ - s
        q0 = pack_xs(xs_pad[s:e], n_q, x_qs)
        # Fast b=0 skeleton
        q = q0
        ones_c = np.full(q.shape[1], np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
        ph = np.zeros(q.shape[1], dtype=np.uint64)
        bv = {}
        zevs = []
        for r in ops:
            op = r["op"]
            if op in ("PUSH_CONDITION", "POP_CONDITION"):
                continue
            cond = r["cond"]
            if cond and not eval_cond(cond, bv):
                continue
            args = r["args"]
            if op == "BIT_INVERT":
                bv[pb(args[0])] = bv.get(pb(args[0]), 0) ^ 1
            elif op == "X":
                q[pq(args[0])] ^= ones_c
            elif op == "CX":
                q[pq(args[1])] ^= q[pq(args[0])]
            elif op == "CCX":
                q[pq(args[2])] ^= (q[pq(args[0])] & q[pq(args[1])])
            elif op == "SWAP":
                a, b = pq(args[0]), pq(args[1])
                q[a], q[b] = q[b].copy(), q[a].copy()
            elif op == "CSWAP":
                c_, a, b = pq(args[0]), pq(args[1]), pq(args[2])
                d = (q[a] ^ q[b]) & q[c_]
                q[a] ^= d
                q[b] ^= d
            elif op == "NEG":
                ph ^= ones_c
            elif op == "Z":
                ph ^= q[pq(args[0])]
            elif op == "CZ":
                ph ^= (q[pq(args[0])] & q[pq(args[1])])
            elif op == "CCZ":
                ph ^= (q[pq(args[0])] & q[pq(args[1])] & q[pq(args[2])])
            elif op == "HMR":
                qa, bid = pq(args[0]), pb(args[1])
                bv[bid] = 0
                q[qa] = 0
            elif op == "Z_POW":
                qa, ang = (pq(args[0]), Fraction(args[1])) if args[0].startswith("q") else (pq(args[1]), Fraction(args[0]))
                zevs.append((ang, q[qa].copy()))
        ph_u64 = unpack_bits(ph)[:cnt].astype(np.uint64) << np.uint64(63)
        rm = np.zeros(cnt, dtype=np.uint64)
        rb = 0
        for zi, (ang, bw) in enumerate(zevs):
            bv_ = unpack_bits(bw)[:cnt].astype(np.uint64)
            ph_u64 = (ph_u64 + bv_ * np.uint64(inv_ver.half_turns_to_units(ang))) & np.uint64(MASK64)
            if zpow_meta[zi][3] == "rotation":
                rm |= (bv_ << np.uint64(rb))
                rb += 1
        err_all[s:re_] = (ph_u64 - target_all[s:re_]).view(np.int64)
        rot_mask_all[s:re_] = rm

    U_s = (tol_all.astype(np.int64) - err_all).astype(np.float64) / scale
    L_s = (tol_all.astype(np.int64) + err_all).astype(np.float64) / scale
    base_margin = float((tol_all.astype(np.int64) - np.abs(err_all)).min())
    shifts33 = np.arange(n_rot, dtype=np.uint64)
    # Build 2048 tightest inputs + 2048 spread for fast screening of all 33 x 35 = 1,155 single-CX in-place swaps!
    # Wait: if we replace rot[k] wire q_k -> q_k ^ q_j, its angle changes from old_a -> new_a!
    # Using exact phase target y_i - h_i (where h_i = baseline_phase - sum_{k} old_a_k b_k(x)):
    rot_u64 = np.array([inv_ver.half_turns_to_units(z[2]) for z in rot_meta], dtype=np.uint64)
    rot_signed = rot_u64.view(np.int64).astype(np.float64) / scale  # current angles in scaled ticks

    tight_idx = np.unique(np.concatenate([
        np.argsort(np.minimum(U_s, L_s))[:4096],
        np.arange(0, MAX_X, MAX_X // 4096),
    ]))
    pad_t = (-len(tight_idx)) % 64
    xs_t = np.concatenate([tight_idx.astype(np.uint64) + np.uint64(1), np.ones(pad_t, dtype=np.uint64)])
    q_t = pack_xs(xs_t, n_q, x_qs)
    # Snapshot ALL 36 wires at all 33 rotation cuts on tight_idx!
    snaps_t = {}
    rot_cut_set = set(rot_cuts)
    ones_t = np.full(q_t.shape[1], np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    bv_t = {}
    for i, r in enumerate(ops):
        if i in rot_cut_set:
            snaps_t[i] = np.stack([unpack_bits(q_t[qi])[:len(tight_idx)] for qi in range(n_q)], axis=0)
        op = r["op"]
        if op in ("PUSH_CONDITION", "POP_CONDITION"):
            continue
        cond = r["cond"]
        if cond and not eval_cond(cond, bv_t):
            continue
        args = r["args"]
        if op == "BIT_INVERT":
            bv_t[pb(args[0])] = bv_t.get(pb(args[0]), 0) ^ 1
        elif op == "X":
            q_t[pq(args[0])] ^= ones_t
        elif op == "CX":
            q_t[pq(args[1])] ^= q_t[pq(args[0])]
        elif op == "CCX":
            q_t[pq(args[2])] ^= (q_t[pq(args[0])] & q_t[pq(args[1])])
        elif op == "SWAP":
            a, b = pq(args[0]), pq(args[1])
            q_t[a], q_t[b] = q_t[b].copy(), q_t[a].copy()
        elif op == "CSWAP":
            c_, a, b = pq(args[0]), pq(args[1]), pq(args[2])
            d = (q_t[a] ^ q_t[b]) & q_t[c_]
            q_t[a] ^= d
            q_t[b] ^= d
        elif op == "HMR":
            qa, bid = pq(args[0]), pb(args[1])
            bv_t[bid] = 0
            q_t[qa] = 0

    # Baseline B on tight_idx
    B0 = ((rot_mask_all[tight_idx, None] >> shifts33[None, :]) & np.uint64(1)).astype(np.float64)
    Ut = U_s[tight_idx]
    Lt = L_s[tight_idx]
    # Note: for ANY replacement of column k from old_b_k to new_b_k:
    #   delta(x) = sum_{j!=k} d_j b_j(x) + new_a_k * new_b_k(x) - old_a_k * old_b_k(x)
    # Write a_k_var = new_a_k, so delta(x) = B_new @ d_var - old_a_k * old_b_k(x)!
    # Wait: only test replacing the 10 smallest-angle rotations (since big angles like 1/8 turn are huge coarse bits!)
    # PLUS test ALL 33 with quick LP on tight_idx (wait: only takes 0.03s per LP -> 33 * 35 is 1155 LPs = 35s; let's test smallest 8 rotations x 35 wires = 280 LPs = 8s!)
    smallest8 = np.argsort(np.abs(rot_signed))[:8].tolist()
    c_obj = np.zeros(n_rot + 1, dtype=np.float64)
    c_obj[-1] = -1.0
    bnds = [(-1e12, 1e12)] * n_rot + [(0.0, 2.0)]
    ones_col = np.ones((len(tight_idx), 1), dtype=np.float64)
    best_swaps = []
    for k in smallest8:
        cut_k = rot_cuts[k]
        qk = rot_qs[k]
        old_col = B0[:, k]
        old_ang = rot_signed[k]
        # Shift bounds for removing old_ang * old_col:
        # delta_rest + new_ang * new_col + M <= Ut + old_ang * old_col
        # -(delta_rest + new_ang * new_col) + M <= Lt - old_ang * old_col
        Uk = Ut + old_ang * old_col
        Lk = Lt - old_ang * old_col
        b_ub = np.concatenate([Uk, Lk])
        Qk_all = snaps_t[cut_k]
        for j in range(n_q):
            if j == qk:
                continue
            # Test BOTH replacing qk with qk^qj AND replacing qk with qj directly!
            for mode, new_col in (("xor", (Qk_all[qk] ^ Qk_all[j]).astype(np.float64)),
                                  ("sub", Qk_all[j].astype(np.float64))):
                if not new_col.any():
                    continue
                Bm = B0.copy()
                Bm[:, k] = new_col
                A_ub = np.vstack([np.hstack([Bm, ones_col]), np.hstack([-Bm, ones_col])])
                res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bnds, method="highs")
                if res.success and res.x[-1] * scale > base_margin * 1.02:
                    best_swaps.append((float(res.x[-1] * scale), k, cut_k, qk, j, mode))
    best_swaps.sort(key=lambda x: -x[0])
    log(f"In-place 0T CX screening (smallest 8 rotations x 35 wires): {len(best_swaps)} candidates > 1.02x baseline margin!")
    for m_est, k, cut_k, qk, j, mode in best_swaps[:15]:
        log(f"  CAND rot[{k:2d}]@{cut_k} q{qk} -> {mode}(q{j}): tight_M = {m_est:.1f} ({m_est/base_margin:.3f}x baseline!)")

    log("ALL SUBBLOCK + IN-PLACE 0T CX CHECKS COMPLETE!")


if __name__ == "__main__":
    main()
