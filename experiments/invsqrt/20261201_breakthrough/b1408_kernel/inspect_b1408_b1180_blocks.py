"""Inspect the EXACT structure & value-invariance of ALL 5 blocks in b1408 (24611..26810 = 37.73 T/shot!)
and ALL 4 blocks in b1180 (21354..23670 = 26.13 T/shot!) AND the 10545..11675 phaser prep (36 T/shot)!
Extract ALL 81,920-input phase vectors of the early HMR bits (b240..b360, etc.) that those blocks actually repair!"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

T0 = time.time()
INPUT_ROOT = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working")
SOTA_SHA = "c04bf1d09ff7e51bede10680cdeef79e87781dfa5c179fa2bea34f28a4cafa87"
MAX_X = 3_133_452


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


def parse_cond(expr: str):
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
            stack.append(ic)
            ops.append({"idx": len(ops), "raw": line, "op": op, "args": args, "cond": tuple(c for f in stack for c in f)})
            continue
        if op == "POP_CONDITION":
            stack.pop()
            ops.append({"idx": len(ops), "raw": line, "op": op, "args": args, "cond": tuple(c for f in stack for c in f)})
            continue
        fc = tuple(c for f in stack for c in f) + ic
        ops.append({"idx": len(ops), "raw": line, "op": op, "args": args, "cond": fc})
    return regs, ops


def pq(t: str) -> int:
    return int(t[1:])


def pb(t: str) -> int:
    return int(t[1:])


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


def build_stratified_inputs(n_train: int = 65536, n_val: int = 16384):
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


def run_range(ops, q_init, start, stop, bv_init, hmr_vals):
    q = q_init.copy()
    w = q.shape[1]
    ones = np.full(w, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    ph = np.zeros(w, dtype=np.uint64)
    bv = dict(bv_init)
    for i in range(start, stop):
        r = ops[i]
        op = r["op"]
        if op in ("PUSH_CONDITION", "POP_CONDITION"):
            continue
        cond = r["cond"]
        if cond and not eval_cond(cond, bv):
            continue
        args = r["args"]
        if op == "BIT_INVERT":
            tb = pb(args[0])
            bv[tb] = bv.get(tb, 0) ^ 1
        elif op == "X":
            q[pq(args[0])] ^= ones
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
            ph ^= ones
        elif op == "Z":
            ph ^= q[pq(args[0])]
        elif op == "CZ":
            ph ^= (q[pq(args[0])] & q[pq(args[1])])
        elif op == "CCZ":
            ph ^= (q[pq(args[0])] & q[pq(args[1])] & q[pq(args[2])])
        elif op == "HMR":
            qa, bid = pq(args[0]), pb(args[1])
            v = hmr_vals.get(bid, 0)
            bv[bid] = v
            if v:
                ph ^= q[qa]
            q[qa] = 0
    return q, ph, bv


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

    # 1. Print full ops of:
    #  - ops 24610..24780 (b1409 block #1!)
    #  - ops 21350..21520 (b1181 block #1!)
    #  - ops 10530..10590 (phaser prep 12 CCX + 6 CSWAP!)
    for lbl, s, e in [("b1409_blk1", 24610, 24776), ("b1181_blk1", 21350, 21515), ("phaser_prep", 10530, 10590)]:
        log(f"\n=== {lbl} [{s}..{e}] ===")
        for i in range(s, e):
            log(f"  {i:5d}: {ops[i]['raw']}")

    # 2. Scan ALL blocks in b1408 (24593..26820), b1180 (21324..23680), AND div2 (13033..21060):
    # Check WHICH qubits ACTUALLY CHANGE from start to stop of each block!!
    log("\n=== Checking EXACT state change (delta qubits!) across candidate phase-repair blocks! ===")
    xs64 = np.arange(1, 65, dtype=np.uint64)
    q64_0 = pack_xs(xs64, n_q, x_qs)
    hmr_sites = {pb(r["args"][1]): (r["idx"], pq(r["args"][0])) for r in ops if r["op"] == "HMR"}

    # Locate exact boundaries of the 5 blocks in b1408 (around b1409, b1451, b1493, b1535, b1567)
    # and the 4 blocks in b1180 (around b1181, b1266, b1318, b1358)
    # and the 14 blocks in div2 (around b537..b606)!
    cand_windows = [
        ("b1408_blk1 (b1409+1408)", 24611, 25000),
        ("b1408_blk2 (b1451+1408)", 25032, 25530),
        ("b1408_blk3 (b1493+1408)", 25549, 26070),
        ("b1408_blk4 (b1535+1408)", 26088, 26480),
        ("b1408_blk5 (b1567+1408)", 26496, 26810),
        ("b1180_blk1 (b1181+1180)", 21354, 21706),
        ("b1180_blk2 (b1266+1267)", 22412, 22929),
        ("b1180_blk3 (b1318+1319)", 23041, 23401),
        ("b1180_blk4 (b1358+1359)", 23464, 23697),
        ("div2_b537_row",           13034, 13461),
    ]

    # Run b=0 skeleton up to each window start & compare q_before vs q_after!
    for wname, ws, we in cand_windows:
        q_pre, _, bv_pre = run_range(ops, q64_0, 0, ws, {}, {})
        q_post, ph_win, bv_post = run_range(ops, q_pre, ws, we, bv_pre, {})
        changed_qs = [qi for qi in range(n_q) if not np.array_equal(q_pre[qi], q_post[qi])]
        # Also test with random HMRs INSIDE and BEFORE!
        rng = np.random.default_rng(ws)
        rand_hv = {b: int(rng.integers(0, 2)) for b in hmr_sites}
        q_pre_r, _, bv_pre_r = run_range(ops, q64_0, 0, ws, {}, rand_hv)
        q_post_r, ph_win_r, _ = run_range(ops, q_pre_r, ws, we, bv_pre_r, rand_hv)
        changed_qs_r = [qi for qi in range(n_q) if not np.array_equal(q_pre_r[qi], q_post_r[qi])]
        # Which EARLY HMR bits (defined < ws) are READ inside [ws, we)?
        early_reads = sorted({b for j in range(ws, we) for b, _ in ops[j]["cond"]
                              if b in hmr_sites and hmr_sites[b][0] < ws})
        t_cnt = sum(1 for j in range(ws, we) if ops[j]["op"] in ("CCX", "CCZ", "CSWAP"))
        log(f"  {wname:26s} [{ws:5d}..{we:5d}): toff_ops={t_cnt:2d} | changed_qs(b=0)={changed_qs} | changed_qs(rand)={changed_qs_r}")
        log(f"    early HMRs read inside ({len(early_reads)}): {early_reads}")

    # 3. ALSO CHECK EVERY SINGLE ONE OF THE 1,609 HMR BITS IN THE ENTIRE CIRCUIT!
    # Wait: which early HMR bits (like b260..b289, b320..b360, b440..b450!) are read in LATE windows (distance > 1000 ops)?
    log("\n=== Long-range HMR bits (last_use - hmr_idx > 1000 ops) ===")
    hmr_uses = defaultdict(list)
    for r in ops:
        for b, _ in r["cond"]:
            if b in hmr_sites:
                hmr_uses[b].append(r["idx"])
    long_range = []
    for b, (hidx, hq) in sorted(hmr_sites.items(), key=lambda kv: kv[1][0]):
        uses = hmr_uses.get(b, [])
        if uses and max(uses) - hidx > 1000:
            long_range.append((b, hidx, hq, min(uses), max(uses), len(uses)))
    log(f"Found {len(long_range)} long-range HMR bits (>1000 ops between HMR and last use)!")
    for b, hidx, hq, fu, lu, nu in long_range[:60]:
        log(f"  b{b:4d} @{hidx:5d}(q{hq:2d}): uses={nu:3d} [{fu:5d}..{lu:5d}] (dist={lu-hidx:5d})")

    # 4. Extract 81,920-input kickback vectors for ALL long-range HMR bits (especially b240..b460!)
    # so we can IMMEDIATELY check which of them are in global Z+CZ or 1-CCZ!!
    if long_range:
        xs_tr, xs_va = build_stratified_inputs(65536, 16384)
        xs_both = np.concatenate([xs_tr, xs_va])
        q_both = pack_xs(xs_both, n_q, x_qs)
        lr_set = {x[0] for x in long_range}
        # Capture all on b=0 skeleton (since early HMRs at 6000..12000 are unconditional!)
        q = q_both.copy()
        ones = np.full(q.shape[1], np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
        bv = {}
        caps = {}
        for r in ops:
            op = r["op"]
            if op in ("PUSH_CONDITION", "POP_CONDITION"):
                continue
            cond = r["cond"]
            if cond and not eval_cond(cond, bv):
                continue
            args = r["args"]
            if op == "BIT_INVERT":
                tb = pb(args[0])
                bv[tb] = bv.get(tb, 0) ^ 1
            elif op == "X":
                q[pq(args[0])] ^= ones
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
            elif op == "HMR":
                qa, bid = pq(args[0]), pb(args[1])
                if bid in lr_set:
                    caps[bid] = q[qa].copy()
                bv[bid] = 0
                q[qa] = 0
        lr_names = [f"lr_b{b}" for b, *_ in long_range if b in caps and caps[b].any()]
        lr_meta = [{"bit": b, "hmr_idx": hidx, "hmr_q": hq, "first_use": fu, "last_use": lu, "n_uses": nu}
                   for b, hidx, hq, fu, lu, nu in long_range if b in caps and caps[b].any()]
        lr_vecs = np.stack([caps[m["bit"]] for m in lr_meta], axis=0)
        np.savez_compressed(WORK_DIR / "longrange_hmr_targets.npz", target_vecs=lr_vecs)
        (WORK_DIR / "longrange_hmr_meta.json").write_text(json.dumps({"names": lr_names, "meta": lr_meta}, indent=2))
        log(f"Saved longrange_hmr_targets.npz ({len(lr_names)} targets, {(WORK_DIR / 'longrange_hmr_targets.npz').stat().st_size/1e6:.2f} MB)!")

    log("DONE!")


if __name__ == "__main__":
    main()
