#!/usr/bin/env python3
"""Colab Free-CPU (smshiliangyao) Deep-CDCL Real-Z3 (col_timeout=180s!) 2t->1t (k=13,9,10,3,2,6) & k=14 1t->0t!"""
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

try:
    import z3
except ImportError:
    print("Installing z3-solver...", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "z3-solver"])
    import z3

import numpy as np

z3.set_param("memory_max_size", 4500)
print(f"Z3 version: {z3.get_version_string()}, CPUs: {os.cpu_count()}, mem_cap=4500MB", flush=True)

WORK = Path("/content/v91_z3_work")
OUT = Path("/content/z3_deep_wins")
OUT.mkdir(parents=True, exist_ok=True)
if not (WORK / "affine_stage_b.py").is_file():
    WORK.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile("/content/v91_affine_cpu.zip") as zf:
        zf.extractall(WORK)
(WORK / "k14_deadplant.py").write_bytes(Path("/content/k14_deadplant.py").read_bytes())
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))

DEFAULT_PAIRS = {
    2: (5, 13), 3: (7, 3), 4: (3, 7), 6: (4, 11), 8: (11, 4),
    9: (13, 7), 10: (7, 6), 12: (6, 8), 13: (11, 3), 14: (6, 9),
}
V91_COSTS = {2: 213, 3: 212, 4: 212, 6: 213, 8: 205, 9: 212, 10: 212, 12: 209, 13: 206, 14: 205}
WARM_TMS = {
    13: [[0x696B5E], [0x744411], [0x1D2F4F]],
    9: [[0x6404B4], [0x798AFC], [0x1D8E48]],
    10: [[0xE80EAB], [0x5DEB4A], [0xB5E5E1]],
    3: [[0xF45A1C], [0xF342DB], [0x718C7]],
    2: [[0xAB0FAE], [0x9B3348], [0x303CE6]],
    6: [[0xF9E067], [0xD24117], [0x2BA170]],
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


def solve_slot_deep(args):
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
    if nt == 1:
        for m in _mask_order(P, d, rng)[:6]:
            if [m] not in tm_queue:
                tm_queue.append([m])

    attempts = 0
    col0_hits = 0
    last_why = ""
    while time.monotonic() < end:
        tm = tm_queue[attempts % len(tm_queue)] if attempts < len(tm_queue) else ([rng.randrange(1, 1 << d)] if nt == 1 else [])
        attempts += 1
        # Use fresh unhinted frame on odd attempts, warm hints on even attempts!
        use_warm = (attempts % 2 == 0)
        order = list(sp)
        pairs = singles[:]
        if attempts % 2 == 0:
            order.reverse()
        sols, edits, a2 = {}, {}, dict(base_a2)
        for idx, col in enumerate(order):
            rem_s = end - time.monotonic()
            if rem_s <= 5.0:
                break
            lim = time.monotonic() + min(rem_s, col_timeout * (2.0 if idx == 1 else 1.0))
            warm = warm_codes.get(col, [None] * 76) if use_warm else [None] * 76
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
                print(f"  [DEEP k={k} att={attempts} ({time.time()-t0:.1f}s)] COL0 HIT! tm={[hex(x) for x in tm]} col={col} ({why})", flush=True)
        if len(sols) == 2:
            print(f"  *** [DEEP k={k} att={attempts} ({time.time()-t0:.1f}s)] BOTH COLS SAT!! tm={[hex(x) for x in tm]} edits={len(edits)} ***", flush=True)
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
                _, kmx, stats = KD.deadplant_zero_pfix(changed, k, plan, seed=seed + attempts, seconds=90, max_toffolis=cap)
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
                    print(f"  *** CERTIFIED DEEP Z3 WIN k={k}: {V91_COSTS[k]}T -> {ccx}T -> {win_kmx} ***", flush=True)
                    return meta
            except Exception as exc:
                print(f"  [DEEP k={k}] zero_pfix failed: {exc}", flush=True)
                last_why = f"zero_pfix:{exc}"
    return dict(status="miss", k=k, nt=nt, attempts=attempts, col0_hits=col0_hits, last=last_why, elapsed_s=round(time.time() - t0, 1))


def main():
    import gc
    t0 = time.time()
    # Run single-process sequentially (avoids Colab 12GB OOM from 2 concurrent Z3 bit-blasters!)
    tasks = [
        (str(WORK), 9,  1, False, 40901, 480.0, 90.0),
        (str(WORK), 13, 1, False, 41301, 480.0, 90.0),
        (str(WORK), 10, 1, False, 41001, 480.0, 90.0),
        (str(WORK), 3,  1, False, 40301, 480.0, 90.0),
        (str(WORK), 2,  1, False, 40201, 480.0, 90.0),
        (str(WORK), 6,  1, False, 40601, 480.0, 90.0),
        (str(WORK), 14, 0, True,  41401, 480.0, 90.0),
    ]
    print(f"Starting Colab Deep-Z3 (single-proc, 150s/col) sweep across {len(tasks)} slots...", flush=True)
    summary = []
    for t in tasks:
        res = solve_slot_deep(t)
        summary.append(res)
        print("DEEP RESULT:", json.dumps(res, default=str), flush=True)
        (OUT / "colab_z3_deep_summary.json").write_text(json.dumps(summary, indent=2, default=str))
        gc.collect()
    print(f"ALL DONE in {time.time()-t0:.1f}s! Wins={[r['k'] for r in summary if r.get('status')=='WIN']}", flush=True)


if __name__ == "__main__":
    main()
