#!/usr/bin/env python3
"""Colab Free-CPU (krdpo) Full k=14 Dead-Word Planting + Real Z3 (_dp_smt 0t/1t + find_bank_mu!) + codex v8 15-kernel lane reserve!"""
import json
import os
import random
import subprocess
import sys
import time
import types
import zipfile
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

sys.modules.setdefault("kickmix", types.SimpleNamespace())

try:
    import z3
except ImportError:
    print("Installing z3-solver...", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "z3-solver"])
    import z3

import numpy as np

print(f"Z3 version: {z3.get_version_string()}, CPUs: {os.cpu_count()}", flush=True)

WORK = Path("/content/v91_z3_k14")
OUT = Path("/content/k14_z3_wins")
OUT.mkdir(parents=True, exist_ok=True)
if not (WORK / "affine_stage_b.py").is_file():
    WORK.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile("/content/v91_affine_cpu.zip") as zf:
        zf.extractall(WORK)
(WORK / "k14_deadplant.py").write_bytes(Path("/content/k14_deadplant.py").read_bytes())
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))


def _init():
    sys.modules.setdefault("kickmix", types.SimpleNamespace())
    if str(WORK) not in sys.path:
        sys.path.insert(0, str(WORK))
    import k14_deadplant as KD
    KD.worker_init(str(WORK))


def _trial_k14_z3(args):
    trial, seed, sizes, es, special, cap, cover_s, affine_s = args
    import k14_deadplant as KD
    from evidence import _geometry

    t0 = time.time()
    rng = random.Random(seed)
    k = 14
    with np.load(WORK / "family" / "submission.npz", allow_pickle=False) as z:
        words, edges = z["angle_words"].copy(), z["tree_edges"].copy()
    dead, _ = _geometry(words, edges)
    qv2 = np.load(WORK / "qv2_dead_mask.npy", allow_pickle=False)
    mask = (dead & qv2)[:, 5 * k : 5 * k + 5]
    grid, codec = KD.make_grid(words, k)
    d = codec.n
    reg = [c for c in range(1, 16) if c not in special]
    banks = KD.make_banks(grid, codec, mask, reg)
    lane_codes = [
        [codec.reduce(w << (7 * j))[1] for w in (4, 8, 16, 96) if codec.reduce(w << (7 * j))[0] == 0]
        for j in range(5)
    ]
    screen = KD.first_screen(banks, d, special, k)

    # Codex v8 upgrade: sample arbitrary 3-dim subspaces of each 4-dim lane (15 choices/lane vs 4 coordinate choices!)
    # Apply random invertible GL(4, F2) basis change on each lane's 4 physical moves before calling first_block!
    if trial % 2 == 1:
        gl_lanes = []
        for xs in lane_codes:
            if len(xs) == 4:
                bas = []
                while len(bas) < 4:
                    v = KD.combo(rng.randrange(1, 16), xs)
                    if KD.rank_add(bas, [v]):
                        bas.append(v)
                gl_lanes.append(bas)
            else:
                gl_lanes.append(xs)
        lane_codes = gl_lanes

    flag, P, blocks = [], [], []
    rec = dict(trial=trial, seed=seed, special=special, sizes=sizes, es=es)
    try:
        reserved_lanes = []
        for gi, width in enumerate(sizes):
            if gi == 0:
                us, core, plant, reserved_lanes = KD.first_block(
                    banks, d, width, sizes, lane_codes, rng, 100, screen, (trial % 2 == 0), trial
                )
                killed, keep = [], list(range(13))
            else:
                nrel = min(4, width // 2)
                us, killed, keep, core = KD.solve_later(
                    banks, d, flag, width, P, rng, 100, nrel, gi, k, special,
                    reserved_lanes=reserved_lanes, lane_codes=lane_codes,
                )
            rows = KD.cells_of_group(banks, us, P, len(flag), d, keep)
            info = KD.do_cover(rows, keep, killed, core, gi + 1, len(flag), P, rng, cover_s, es[gi])
            blocks.append(dict(p=info["planes"], s=info["singles"], e=info["e"], c=len(core), nk=len(killed)))
            KD.lock_group(banks, us, d)
            flag += us
        rec["blocks"] = blocks
        rec["stage_a_P"] = len(P)
        # WITH REAL Z3: 0t needs P<=122, 1t needs P<=121, 2t needs P<=120!
        counts = [t for t in (1, 0, 2) if len(P) + 82 + t <= cap]
        if not counts:
            raise KD.Miss(f"Stage A {len(P)} prods exceed cap {cap}")
        changed = KD.joint_regular(grid, codec, mask, reg, flag, P, words, k, rng)
        exact, _ = KD.make_grid(changed, k, codec)
        target = [[KD.project(v, flag) for v in row] for row in exact]
        special_moves = {
            (b, c): [(KD.project(x, flag), w) for x, w in KD.word_moves(mask, codec, b, c)]
            for b in range(1, 76) for c in special
        }
        dirs = {key: [x for x, _ in moves] for key, moves in special_moves.items()}
        plan, edits = KD.deadplant_stage_b(
            P, target, 77, 1219, d, special,
            allowed=dirs, codewords={}, seed=seed,
            seconds=affine_s, terminal_counts=counts, attempt_seconds=45,
        )
        for (b, l), delta in edits.items():
            mv = special_moves[b, l]
            w = KD.combo(KD.representation([x for x, _ in mv], delta), [y for _, y in mv])
            for j in range(5):
                changed[16 * b + l, 5 * k + j] ^= (w >> (7 * j)) & 127
        _, kmx, stats = KD.deadplant_zero_pfix(
            changed, k, plan, seed=seed, seconds=60, max_toffolis=cap
        )
        ccx = int(stats["toffolis"])
        if ccx > cap:
            raise KD.Miss(f"actual CCX {ccx} > cap {cap}")
        kmx_path = OUT / f"angle_k_14_tr{trial:03d}_{ccx}T.kmx"
        kmx_path.write_text(kmx)
        np.save(OUT / f"changed_words_tr{trial:03d}_{ccx}T.npy", changed)
        rec.update(status="WIN", ccx=ccx, n_term=int(plan["n_term"]), stats=stats,
                   kmx_path=str(kmx_path), elapsed_s=round(time.time() - t0, 1))
        (OUT / f"win_tr{trial:03d}_{ccx}T.json").write_text(json.dumps(rec, indent=2, default=str))
        return rec
    except Exception as exc:
        rec.update(status="miss", reason=str(exc), elapsed_s=round(time.time() - t0, 1))
        return rec


def main():
    t0 = time.time()
    ncpu = max(1, min(2, os.cpu_count() or 2))
    specials = [(4, 13), (5, 13), (8, 13), (4, 8), (6, 9), (4, 5), (5, 11)]
    configs = [
        ((8, 8, 7), (18, 16, 12)),
        ((8, 7, 8), (18, 12, 18)),
        ((7, 8, 8), (15, 16, 16)),
        ((8, 8, 7), (16, 16, 11)),
        ((8, 7, 8), (16, 12, 16)),
    ]
    tasks = []
    for i in range(60):
        sz, es = configs[i % len(configs)]
        sp = specials[i % len(specials)]
        tasks.append((i, 9100 + i, sz, es, sp, 204, 35.0, 140.0))
    print(f"Starting Colab Real-Z3 k=14 dead-word planting ({len(tasks)} trials, workers={ncpu})...", flush=True)
    wins = []
    logs = []
    with ProcessPoolExecutor(max_workers=ncpu, initializer=_init) as pool:
        pending = set()
        nxt = 0
        while pending or nxt < len(tasks):
            while len(pending) < ncpu and nxt < len(tasks):
                pending.add(pool.submit(_trial_k14_z3, tasks[nxt]))
                nxt += 1
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                r = fut.result()
                logs.append(r)
                print(f"  [tr={r['trial']:2d} {r['sizes']} {r['special']} {r['elapsed_s']}s] {r['status']} P={r.get('stage_a_P')} ccx={r.get('ccx')} blocks={r.get('blocks')} reason={r.get('reason')}", flush=True)
                if r["status"] == "WIN":
                    wins.append(r)
                    print(f"  *** COLAB Z3 k=14 WIN!! {r['ccx']}T (SAVED -{205-r['ccx']} T/PASS!) -> {r['kmx_path']} ***", flush=True)
                (OUT / "colab_z3_k14_summary.json").write_text(json.dumps(dict(wins=wins, n_done=len(logs), logs=logs[-30:]), indent=2, default=str))
            if len(wins) >= 3 or (wins and min(w["ccx"] for w in wins) <= 201):
                break
    print(f"ALL DONE in {time.time()-t0:.1f}s! n_wins={len(wins)}", flush=True)


if __name__ == "__main__":
    main()
