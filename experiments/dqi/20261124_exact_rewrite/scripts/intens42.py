"""Intensified k=41 search on the 42-CCX (GF(2^12) mult) tensor: annealing + iterated local
search from the best solution, saving the best form set.  Also prints whether several
42-blocks share the same *separate-basis* coordinate tensor (transport condition).

usage: intens42.py census.json BUDGET_S_PER_RUN RUNS
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seeded_rank import build, form_matrix, reduce_span, residual_vecs, score_of, load


def anneal(args):
    slices, start, k, nL, nR, steps, seed, temp0, directed = args
    rng = random.Random(seed)
    forms = list(start)[:k]
    while len(forms) < k:
        forms.append((rng.getrandbits(nL) or 1, rng.getrandbits(nR) or 1))
    mats = [form_matrix(l, r, nR) for l, r in forms]
    basis = reduce_span(mats)
    res = residual_vecs(slices, basis)
    score = score_of(res)
    best = (score, list(forms))
    for i in range(steps):
        T = temp0 * (0.005 / temp0) ** (i / steps)
        if directed and rng.random() < 0.35 and any(res):
            j = max(range(len(res)), key=lambda x: bin(res[x]).count("1"))
            mat = res[j]
            rows = [((mat >> (r * nR)) & ((1 << nR) - 1)).bit_count() for r in range(nL)]
            r_idx = max(range(nL), key=lambda r: rows[r])
            rt = (mat >> (r_idx * nR)) & ((1 << nR) - 1)
            if not rt:
                continue
            t = rng.randrange(k)
            cand = (1 << r_idx, rt)
        else:
            t = rng.randrange(k)
            l, r = forms[t]
            u = rng.random()
            if u < 0.45:
                l ^= 1 << rng.randrange(nL)
            elif u < 0.9:
                r ^= 1 << rng.randrange(nR)
            else:
                l ^= 1 << rng.randrange(nL)
                r ^= 1 << rng.randrange(nR)
            cand = (l, r)
        if not cand[0] or not cand[1]:
            continue
        old = mats[t]
        mats[t] = form_matrix(cand[0], cand[1], nR)
        basis = reduce_span(mats)
        res = residual_vecs(slices, basis)
        sc = score_of(res)
        if sc <= score or rng.random() < 2.718 ** (-(sc - score) / max(T, 1e-12)):
            score = sc
            forms[t] = cand
            if sc < best[0]:
                best = (sc, list(forms))
            if sc == 0:
                return {"score": 0, "forms": forms}
        else:
            mats[t] = old
            basis = reduce_span(mats)
            res = residual_vecs(slices, basis)
            score = score_of(res)
    return {"score": best[0], "forms": best[1]}


def main():
    census, budget, runs = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
    pt = load(census, 42, "13_")
    slices, known, nL, nR, nW = build(pt)
    k0 = len(known)
    dim = len(reduce_span([s for s in slices if s]))
    print(f"42-map: terms={k0} nL={nL} nR={nR} nW={nW} dim(slices)={dim} (rank>={dim})", flush=True)
    # transport condition: do different 42-blocks share one coordinate tensor?
    print("  slice-space fingerprint:", [hex(s) for s in slices[:3]], "...", flush=True)
    rng = random.Random(31)
    jobs = []
    for s in range(runs):
        drop = rng.randrange(k0)
        start = [f for i, f in enumerate(known) if i != drop]
        jobs.append((slices, start, k0 - 1, nL, nR, 250000, 900 + s, 3.0, True))
    results = []
    with mp.Pool(processes=min(runs, os.cpu_count() or 1)) as pool:
        for r in pool.imap(anneal, jobs):
            print(f"  run: score={r['score']}", flush=True)
            results.append(r)
    best = min(results, key=lambda r: r["score"])
    print("best after round 1:", best["score"], flush=True)
    # iterated local search on the best: perturb 1-3 forms, re-anneal with low temperature
    for it in range(int(budget)):
        if best["score"] == 0:
            break
        forms = list(best["forms"])
        for _ in range(rng.randint(1, 3)):
            t = rng.randrange(k0 - 1)
            l, r = forms[t]
            if rng.random() < 0.5:
                l ^= 1 << rng.randrange(nL)
            else:
                r ^= 1 << rng.randrange(nR)
            forms[t] = (l or 1, r or 1)
        r = anneal((slices, forms, k0 - 1, nL, nR, 120000, 2000 + it, 0.6, True))
        if r["score"] < best["score"]:
            best = r
            print(f"  ILS it={it}: score={r['score']}", flush=True)
    print("BEST score:", best["score"], flush=True)
    dest = "/kaggle/working/best41.json" if os.path.isdir("/kaggle/working") else "best41.json"
    json.dump({"score": best["score"], "k": k0 - 1,
               "forms": [[int(a), int(b)] for a, b in best["forms"]]}, open(dest, "w"))
    print("saved", dest, flush=True)


if __name__ == "__main__":
    main()
