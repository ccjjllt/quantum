"""Seeded rank search sweep on a census block family: control at k0, then k0-1, k0-2, ...

usage: sweep_rank.py census.json NCCX STAGE_PREFIX [K_TARGETS] [STEPS] [RUNS]
Prints recovery-control scores (which must reach 0 for a negative to be meaningful)
and the best residual score for each target k.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seeded_rank import build, form_matrix, reduce_span, residual_vecs, score_of, load
from intens42 import anneal


def main():
    census, nccx, stage = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    targets = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [-1, -2, -3, -4]
    steps = int(sys.argv[5]) if len(sys.argv) > 5 else 200000
    runs = int(sys.argv[6]) if len(sys.argv) > 6 else 4
    pt = load(census, nccx, stage)
    if pt is None:
        print("no phys_terms for", nccx, stage)
        return
    slices, known, nL, nR, nW = build(pt)
    k0 = len(known)
    dim = len(reduce_span([s for s in slices if s]))
    print(f"n_ccx={nccx} terms={k0} nL={nL} nR={nR} nW={nW} dim(slices)={dim} (rank>={dim})",
          flush=True)
    rng = random.Random(77)
    # control: recover k0 from k0-1 known forms
    ctrl_jobs = []
    for s in range(runs):
        drop = rng.randrange(k0)
        start = [f for i, f in enumerate(known) if i != drop]
        ctrl_jobs.append((slices, start, k0, nL, nR, steps, 100 + s, 3.0, True))
    with mp.Pool(processes=min(runs, os.cpu_count() or 1)) as pool:
        ctrl = list(pool.imap(anneal, ctrl_jobs))
    print("  control k=k0:", [c["score"] for c in ctrl], flush=True)
    for dk in targets:
        k = k0 + dk
        if k < 1:
            continue
        jobs = []
        for s in range(runs):
            drop = rng.randrange(k0)
            start = [f for i, f in enumerate(known) if i != drop]
            jobs.append((slices, start, k, nL, nR, steps, 500 + s, 3.0, True))
        with mp.Pool(processes=min(runs, os.cpu_count() or 1)) as pool:
            res = list(pool.imap(anneal, jobs))
        scores = [r["score"] for r in res]
        print(f"  k={k}: scores={scores}", flush=True)
        best = min(res, key=lambda r: r["score"])
        if best["score"] == 0:
            dest = "/kaggle/working/found_%d_%d.json" % (nccx, k)
            if not os.path.isdir("/kaggle/working"):
                dest = "found_%d_%d.json" % (nccx, k)
            json.dump({"k": k, "forms": [[int(a), int(b)] for a, b in best["forms"]]}, open(dest, "w"))
            print("  FOUND exact decomposition k =", k, "->", dest, flush=True)
            return


if __name__ == "__main__":
    main()
