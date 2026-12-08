#!/usr/bin/env python3
"""Colab Free-CPU Real-Z3 (QF_BV) Stage-B 2t->1t (k=13,9,10,3,2,6, ZERO word edits!) & k=14 1t->0t (44 special dead words!)."""
import json
import os
import random
import subprocess
import sys
import time
import types
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.modules.setdefault("kickmix", types.SimpleNamespace())

# 1. Ensure z3-solver is installed on Colab
try:
    import z3
except ImportError:
    print("Installing z3-solver...", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "z3-solver"])
    import z3

import numpy as np

print(f"Z3 version: {z3.get_version_string()}, CPUs: {os.cpu_count()}", flush=True)

WORK = Path("/content/v91_z3_work")
OUT = Path("/content/z3_wins")
OUT.mkdir(parents=True, exist_ok=True)
ZIP_PATH = Path("/content/v91_affine_cpu.zip")
K14_SRC = Path("/content/k14_deadplant.py")

if not (WORK / "affine_stage_b.py").is_file():
    WORK.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH) as zf:
        zf.extractall(WORK)
(WORK / "k14_deadplant.py").write_bytes(K14_SRC.read_bytes())

if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))

DEFAULT_PAIRS = {
    2: (5, 13), 3: (7, 3), 4: (3, 7), 6: (4, 11), 8: (11, 4),
    9: (13, 7), 10: (7, 6), 12: (6, 8), 13: (11, 3), 14: (6, 9),
}
V91_COSTS = {2: 213, 3: 212, 4: 212, 6: 213, 8: 205, 9: 212, 10: 212, 12: 209, 13: 206, 14: 205}
WARM_TMS = {
    13: [[0x1D2F4F], [0x744411], [0x696B5E]],
    9: [[0x1D8E48], [0x798AFC], [0x6404B4]],
    10: [[0xB5E5E1], [0x5DEB4A], [0xE80EAB]],
    3: [[0x718C7], [0xF342DB], [0xF45A1C]],
    2: [[0x303CE6], [0x9B3348], [0xAB0FAE]],
    6: [[0x2BA170], [0xD24117], [0xF9E067]],
    14: [[]],
}


def extract_v91_slot(work_dir: Path, k: int):
    import k14_deadplant as KD
    from h9_drop import planes, ro_masks, expand, values, ev, slot_structure

    KD.worker_init(str(work_dir))
    sp = DEFAULT_PAIRS[k]
    reg = [l for l in range(1, 16) if l not in sp]
    with np.load(work_dir / "family" / "submission.npz", allow_pickle=False) as z:
        words, edges = z["angle_words"].copy(), z["tree_edges"].copy()
    grid, codec = KD.make_grid(words, k)
    d = codec.n
    ir = json.loads((work_dir / "ir" / f"angle_k_{k}.ir.json").read_text())
    tt = values(ir, planes(words, k - 1))[0]
    rm = ro_masks(ir)
    st = slot_structure(ir, planes(words, k - 1))
    lows_st, labels_st = st[-2], st[-1]
    warm_codes = {l: list(lb[:76]) for l, lb in zip(lows_st, labels_st) if l in sp}
    P = []
    for f in ir["features"]:
        if f["kind"] != "product":
            continue
        u_tt = ev(expand(ir, f["inputs"][0]), tt)
        v_tt = ev(expand(ir, f["inputs"][1]), tt)
        u0, v0 = u_tt & 1, v_tt & 1
        y1 = sum((((u_tt >> l) & 1) ^ u0) << i for i, l in enumerate(reg))
        y2 = sum((((v_tt >> l) & 1) ^ v0) << i for i, l in enumerate(reg))
        if not y1 and not y2:
            continue
        A1 = sum((((u_tt >> (16 * b)) & 1) ^ u0) << b for b in range(77))
        A2 = sum((((v_tt >> (16 * b)) & 1) ^ v0) << b for b in range(77))
        _, c_m = codec.reduce(rm.get(f["name"], 0))
        if y1 and y2 and y1 != y2:
            A1, A2 = A2, A1
        elif not y1:
            y1, y2, A1, A2 = y2, 0, A1, 0
        elif not y2:
            y1, y2, A1, A2 = y1, 0, A2, 0
        elif y1 == y2:
            y2, A1, A2 = 0, A1 ^ A2, 0
        P.append(dict(y1=y1, y2=y2, A1=A1, A2=A2, mask=c_m))
    return words, edges, grid, codec, d, sp, P, warm_codes


def solve_slot_z3(args):
    work_str, k, nt, use_dead, seed, total_sec, col_timeout = args
    t0 = time.time()
    sys.modules.setdefault("kickmix", types.SimpleNamespace())
    work_dir = Path(work_str)
    if str(work_dir) not in sys.path:
        sys.path.insert(0, str(work_dir))
    import k14_deadplant as KD
    from affine_stage_b import _emit_plan, _mask_order
    from evidence import _geometry

    words, edges, grid, codec, d, sp, P, warm_codes = extract_v91_slot(work_dir, k)
    special_moves = {}
    dirs = {c: [()] * 76 for c in sp}
    if use_dead:
        dead, _ = _geometry(words, edges)
        qv2 = np.load(work_dir / "qv2_dead_mask.npy", allow_pickle=False)
        mask = (dead & qv2)[:, 5 * k : 5 * k + 5]
        for c in sp:
            lst = [()]
            for b in range(1, 76):
                mv = [(x, w) for x, w in KD.word_moves(mask, codec, b, c)]
                special_moves[(b, c)] = mv
                lst.append(tuple(x for x, _ in mv))
            dirs[c] = lst

    singles = [j for j, p in enumerate(P) if not p["y2"]]
    base_a2 = {j: int(p["A2"]) for j, p in enumerate(P) if p["y2"]}
    rng = random.Random(seed)
    end = time.monotonic() + total_sec
    tm_queue = list(WARM_TMS.get(k, [])) if nt > 0 else [[]]
    # Add extra diverse non-unit & product-mask candidates for 1t!
    if nt == 1:
        for m in _mask_order(P, d, rng)[:8]:
            if [m] not in tm_queue:
                tm_queue.append([m])
        for _ in range(12):
            tm_queue.append([rng.randrange(1, 1 << d)])

    attempts = 0
    col0_hits = 0
    last_why = ""
    while time.monotonic() < end:
        tm = tm_queue[attempts % len(tm_queue)] if attempts < len(tm_queue) else ([rng.randrange(1, 1 << d)] if nt == 1 else [])
        attempts += 1
        order = list(sp)
        pairs = singles[:]
        if attempts % 2 == 0:
            order.reverse()
        if (attempts // 2) % 2 == 1:
            pairs.reverse()
        sols, edits, a2 = {}, {}, dict(base_a2)
        for idx, col in enumerate(order):
            rem_s = end - time.monotonic()
            if rem_s <= 2.0:
                break
            # Give col 0 col_timeout, and if col 0 SUCCEEDS, give col 1 2x longer!!
            lim = time.monotonic() + min(rem_s, col_timeout * (2.0 if idx == 1 else 1.0))
            warm = warm_codes.get(col, [None] * 76)
            # CRITICAL: pin=False so Z3 uses warm_codes as initial hints but CAN change bank codewords!
            try:
                s, de, why = KD._dp_column(
                    P, grid, col, d, tm, pairs[idx::2], a2, dirs[col],
                    warm, False, {}, rng, lim,
                )
            except TimeoutError:
                s, de, why = None, {}, "timeout"
            last_why = f"col={col}:{why}"
            if s is None:
                break
            sols[col] = s
            edits.update(de)
            a2.update(s["assigned"])
            if idx == 0:
                col0_hits += 1
                print(f"  [k={k} att={attempts} ({time.time()-t0:.1f}s)] COL0 HIT! tm={[hex(x) for x in tm]} col={col} ({why}) -> solving COL1...", flush=True)
        if len(sols) == 2:
            print(f"  *** [k={k} att={attempts} ({time.time()-t0:.1f}s)] BOTH COLS Z3 SAT!! tm={[hex(x) for x in tm]} edits={len(edits)} -> emitting zero-pfix! ***", flush=True)
            final = [list(row) for row in grid]
            changed = words.copy()
            for (b, c), delta in edits.items():
                final[b][c] ^= delta
                mv = special_moves[(b, c)]
                w = KD.combo(KD.representation([x for x, _ in mv], delta), [y for _, y in mv])
                for j in range(5):
                    changed[16 * b + c, 5 * k + j] ^= (w >> (7 * j)) & 127
            plan = _emit_plan(P, final, 77, 1219, list(sp), tm, sols, a2)
            cap = V91_COSTS[k] - 1
            try:
                _, kmx, stats = KD.deadplant_zero_pfix(changed, k, plan, seed=seed + attempts, seconds=60, max_toffolis=cap)
                ccx = int(stats["toffolis"])
                if ccx <= cap:
                    win_kmx = OUT / f"angle_k_{k}.kmx"
                    win_kmx.write_text(kmx)
                    meta = dict(
                        status="WIN", k=k, nt=nt, ccx=ccx, v91_ccx=V91_COSTS[k],
                        saved=V91_COSTS[k] - ccx, tm=[hex(x) for x in tm],
                        n_edits=len(edits), attempts=attempts, elapsed_s=round(time.time() - t0, 1),
                        stats=stats, kmx_path=str(win_kmx),
                    )
                    if edits:
                        np.save(OUT / f"changed_words_k{k}.npy", changed)
                    (OUT / f"win_k{k}.json").write_text(json.dumps(meta, indent=2, default=str))
                    print(f"  *** CERTIFIED Z3 WIN k={k}: {V91_COSTS[k]}T -> {ccx}T (SAVED -{V91_COSTS[k]-ccx} T/PASS!) -> {win_kmx} ***", flush=True)
                    return meta
            except Exception as exc:
                print(f"  [k={k}] zero_pfix failed: {exc}", flush=True)
                last_why = f"zero_pfix:{exc}"
    return dict(status="miss", k=k, nt=nt, attempts=attempts, col0_hits=col0_hits, last=last_why, elapsed_s=round(time.time() - t0, 1))


def main():
    t0 = time.time()
    ncpu = max(1, min(2, os.cpu_count() or 2))
    # Prioritize k=13 (206->205T, 0 word edits!) and k=14 (205->204T, 44 dead words!) FIRST, then k=9,10,3,2,6!
    tasks = [
        (str(WORK), 13, 1, False, 1301, 480.0, 55.0),
        (str(WORK), 14, 0, True,  1401, 480.0, 55.0),
        (str(WORK), 9,  1, False, 901,  420.0, 55.0),
        (str(WORK), 10, 1, False, 1001, 420.0, 55.0),
        (str(WORK), 3,  1, False, 301,  420.0, 55.0),
        (str(WORK), 2,  1, False, 201,  360.0, 55.0),
        (str(WORK), 6,  1, False, 601,  360.0, 55.0),
    ]
    print(f"Starting Colab Real-Z3 2t->1t / 1t->0t sweep across {len(tasks)} slots (workers={ncpu})...", flush=True)
    summary = []
    with ProcessPoolExecutor(max_workers=ncpu) as pool:
        futs = [pool.submit(solve_slot_z3, t) for t in tasks]
        for fut in as_completed(futs):
            res = fut.result()
            summary.append(res)
            print("RESULT:", json.dumps(res, default=str), flush=True)
            (OUT / "colab_z3_2t1t_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"ALL DONE in {time.time()-t0:.1f}s! Wins={[r['k'] for r in summary if r.get('status')=='WIN']}", flush=True)


if __name__ == "__main__":
    main()
