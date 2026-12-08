"""Compute EXACT TRUE marginal Toffoli savings (forcing h=0 vs forcing h=1) for ALL 189 Toffoli-driving HMR bits
and key groups, PLUS inspect exact op structure of b537 (div2 row), b1408, b1180, and b1388!"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

T0 = time.time()
INPUT_ROOT = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working")
SOTA_SHA = "c04bf1d09ff7e51bede10680cdeef79e87781dfa5c179fa2bea34f28a4cafa87"


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_comp_and_sota():
    comp_dir = sota_path = None
    for root, _, files in os.walk(INPUT_ROOT, followlinks=True):
        if "kickmix.so" in files:
            comp_dir = Path(root).parent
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
    assert comp_dir and sota_path
    return comp_dir, sota_path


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


def pb(t: str) -> int:
    return int(t[1:])


def is_toff(op: str) -> bool:
    return op in ("CCX", "CCZ", "CSWAP")


def main():
    comp_dir, sota_path = find_comp_and_sota()
    sys.path.insert(0, str(comp_dir / "kickmix"))
    import kickmix as km
    c = km.Circuit.from_file(str(sota_path))
    regs, ops = parse_circuit(c)
    log(f"Loaded c04bf1d0: Q={c.num_qubits}, ops={len(ops)}")

    # Pre-compile ONLY classical ops (HMR, BIT_INVERT) and Toffoli ops into a tiny fast list (~4600 ops!)
    hmr_bits = sorted({pb(r["args"][1]) for r in ops if r["op"] == "HMR"})
    max_b = max(max(hmr_bits), max((b for r in ops for b, _ in r["cond"]), default=0),
                max((pb(r["args"][0]) for r in ops if r["op"] == "BIT_INVERT"), default=0)) + 1

    # Compact op stream: (kind, target_bit, cond_tuple)
    # kind: 0=HMR, 1=BIT_INVERT, 2=TOFFOLI
    compact = []
    hmr_to_idx = {}
    for r in ops:
        op = r["op"]
        if op == "HMR":
            bid = pb(r["args"][1])
            hmr_to_idx[bid] = r["idx"]
            compact.append((0, bid, r["cond"]))
        elif op == "BIT_INVERT":
            compact.append((1, pb(r["args"][0]), r["cond"]))
        elif is_toff(op):
            compact.append((2, r["idx"], r["cond"]))
    log(f"Compact classical+Toffoli DAG has {len(compact)} ops (1609 HMR, 1251 BIT_INVERT, 1764 Toffoli)")

    # Simulate 65,536 random HMR transcripts (1024 uint64 words) -> ultra-accurate (std < 0.002 T!)
    n_w = 512  # 32,768 transcripts
    n_mc = n_w * 64
    rng = np.random.default_rng(20261201)
    rand_w = {b: rng.integers(0, 1 << 64, size=n_w, dtype=np.uint64) for b in hmr_bits}
    ones = np.full(n_w, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    zeros = np.zeros(n_w, dtype=np.uint64)

    # First run baseline & collect which HMR bits each Toffoli actually depends on!
    bit_deps = [set() for _ in range(max_b)]
    toff_hmrs = set()
    cb = np.zeros((max_b, n_w), dtype=np.uint64)
    # Per-shot Toffoli count? Even faster: just sum popcounts!
    def eval_cost(forced: dict[int, int]) -> float:
        cb[:] = 0
        tot = 0
        for kind, tb, cond in compact:
            if cond:
                m = ones.copy()
                for b, inv in cond:
                    m &= (~cb[b]) if inv else cb[b]
            else:
                m = ones
            if kind == 2:
                tot += int(np.unpackbits(m.view(np.uint8)).sum())
            elif kind == 0:
                if tb in forced:
                    src = ones if forced[tb] else zeros
                else:
                    src = rand_w[tb]
                if cond:
                    cb[tb] = (cb[tb] & (~m)) | (src & m)
                else:
                    cb[tb] = src
            else:
                cb[tb] ^= m
        return tot / n_mc

    # Identify active HMR bits driving >=1 Toffoli
    for kind, tb, cond in compact:
        deps = set()
        for b, _ in cond:
            deps |= bit_deps[b]
        if kind == 0:
            bit_deps[tb] = (bit_deps[tb] | deps | {tb}) if cond else {tb}
        elif kind == 1:
            bit_deps[tb] |= deps
        elif kind == 2:
            toff_hmrs |= deps

    base_cost = eval_cost({})
    log(f"Baseline MC expected Toffolis/shot (32,768 transcripts): {base_cost:.4f} | active HMRs: {len(toff_hmrs)}")

    # Compute TRUE marginal cost for forcing h=0 AND forcing h=1 for EVERY ONE of the 189 active HMR bits!
    rows = []
    for h in sorted(toff_hmrs):
        c0 = eval_cost({h: 0})
        c1 = eval_cost({h: 1})
        save0 = base_cost - c0
        save1 = base_cost - c1
        best_save = max(save0, save1)
        best_val = 0 if save0 >= save1 else 1
        rows.append({
            "h": h,
            "hmr_idx": hmr_to_idx.get(h, -1),
            "c0": round(c0, 4),
            "c1": round(c1, 4),
            "save_if_0": round(save0, 4),
            "save_if_1": round(save1, 4),
            "best_save": round(best_save, 4),
            "best_val": best_val,
        })
    rows.sort(key=lambda x: -x["best_save"])
    log("Top 55 HMR bits by TRUE SINGLE-BIT MARGINAL SAVING (picking optimal force=0 or force=1!):")
    tot_pos = sum(r["best_save"] for r in rows if r["best_save"] > 0.05)
    log(f"  SUM of single-bit best_save (>0.05): {tot_pos:.3f} T/shot ({36*tot_pos:.1f} cost!)")
    for r in rows[:55]:
        if r["best_save"] > 0.05:
            log(f"  b{r['h']:4d} @{r['hmr_idx']:5d}: save(0)={r['save_if_0']:+7.3f}  save(1)={r['save_if_1']:+7.3f}  "
                f"BEST={r['best_save']:+7.3f} T/shot (force={r['best_val']})")

    # Test joint forcing of key groups!
    log("\n=== Joint group true savings ===")
    div2_14 = [537, 1134, 1090, 1046, 1002, 958, 914, 870, 826, 782, 738, 694, 650, 606]
    groups = [
        ("div2_all_14 (all=0)", {h: 0 for h in div2_14}),
        ("div2_all_14 (all=1)", {h: 1 for h in div2_14}),
        ("b1408=0", {1408: 0}),
        ("b1408=1", {1408: 1}),
        ("b1180=0", {1180: 0}),
        ("b1180=1", {1180: 1}),
        ("b1180=0,339=0,332=0,326=0", {1180: 0, 339: 0, 332: 0, 326: 0}),
        ("b1180=1,339=0,332=0,326=0", {1180: 1, 339: 0, 332: 0, 326: 0}),
        ("b1180=0,339=1,332=1,326=1", {1180: 0, 339: 1, 332: 1, 326: 1}),
        ("b1387=0,1388=0,1384=0", {1387: 0, 1388: 0, 1384: 0}),
        ("ALL best single-bit (>0.55)", {r["h"]: r["best_val"] for r in rows if r["best_save"] > 0.55}),
        ("ALL best single-bit (>0.05)", {r["h"]: r["best_val"] for r in rows if r["best_save"] > 0.05}),
    ]
    for gname, fdict in groups:
        cg = eval_cost(fdict)
        log(f"  {gname:34s}: {base_cost:.4f} -> {cg:.4f} (DELTA = {cg - base_cost:+.4f} T/shot = {36*(cg-base_cost):+.1f} cost!)")

    # Dump full op list of ONE divider-2 row (b537: ops 13033..13430) and the FIRST 60 ops of b1408 (24593..24850)
    # so we understand the EXACT structure of the 2-branch conditional uncompute!
    log("\n=== Exact ops of b537 (ops 13033..13145) ===")
    for i in range(13033, 13145):
        r = ops[i]
        if is_toff(r["op"]) or r["op"] in ("HMR", "BIT_INVERT", "PUSH_CONDITION", "POP_CONDITION"):
            log(f"  {i:5d}: {r['raw']}  [cond={r['cond']}]")

    log("\n=== Exact Toffoli/HMR/BIT_INVERT ops of b537 (ops 13145..13430) ===")
    for i in range(13145, 13430):
        r = ops[i]
        if is_toff(r["op"]) or r["op"] in ("HMR", "BIT_INVERT"):
            log(f"  {i:5d}: {r['raw']}  [cond={r['cond']}]")

    log("\n=== Exact Toffoli/HMR/BIT_INVERT ops of b1408 (ops 24593..25100) ===")
    for i in range(24593, 25100):
        r = ops[i]
        if is_toff(r["op"]) or r["op"] in ("HMR", "BIT_INVERT"):
            log(f"  {i:5d}: {r['raw']}  [cond={r['cond']}]")

    (WORK_DIR / "marginal_audit.json").write_text(json.dumps({"base_cost": base_cost, "rows": rows}, indent=2))
    log("DONE!")


if __name__ == "__main__":
    main()
