"""Seeded rank search on a census block tensor (rank-1 generation formulation), any dims.

rank(T) = min k such that all slices lie in the span of k rank-1 matrices.
State: k pairs (l_t, r_t).  Score: total weight of slice components outside the span.

Includes a mandatory recovery control: start from the known k0-1 forms and check the search
can re-find a k0-term decomposition (score 0).  Only a passing control makes a negative at
k0-1 interpretable.

usage: seeded_rank.py census.json NCCX STAGE_PREFIX [BUDGET_S]
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import random
import sys
import time


def coordinates(vecs):
    pd, order = {}, {}
    for v in vecs:
        w = v
        while w:
            lsb = w & -w
            if lsb in pd:
                w ^= pd[lsb]
            else:
                order[lsb] = len(order)
                pd[lsb] = w
                break
    out = []
    for v in vecs:
        row = 0
        w = v
        while w:
            lsb = w & -w
            w ^= pd[lsb]
            row ^= 1 << order[lsb]
        out.append(row)
    return out, len(order)


def load(census, nccx, stage):
    data = json.loads(open(census).read())
    for sname, info in data["stages"].items():
        if not sname.startswith(stage):
            continue
        for fam in info["families"]:
            if fam["key"][0] == nccx and fam["reps"]:
                rep = fam["reps"][0]
                if "phys_terms" in rep:
                    return rep["phys_terms"]
    return None


def build(pt):
    L = [int(a, 16) for a, b, t in pt]
    R = [int(b, 16) for a, b, t in pt]
    outs = sorted({q for a, b, t in pt for q in t})
    wmap = {q: i for i, q in enumerate(outs)}
    lco, nL = coordinates(L)
    rco, nR = coordinates(R)
    nW = len(outs)
    slices = [0] * nW
    known = []
    for t, (a, b, tg) in enumerate(pt):
        om = 0
        for q in tg:
            om |= 1 << wmap[q]
        m = form_matrix(lco[t], rco[t], nR)
        known.append((lco[t], rco[t]))
        for j in range(nW):
            if (om >> j) & 1:
                slices[j] ^= m
    return slices, known, nL, nR, nW


def form_matrix(l, r, nR):
    m = 0
    mm = l
    while mm:
        lsb = mm & -mm
        base = (lsb.bit_length() - 1) * nR
        kk = r
        while kk:
            l2 = kk & -kk
            m |= 1 << (base + l2.bit_length() - 1)
            kk ^= l2
        mm ^= lsb
    return m


def reduce_span(mats):
    basis = []
    for m in mats:
        w = m
        for p, b in basis:
            if (w >> p) & 1:
                w ^= b
        if w:
            basis.append(((w & -w).bit_length() - 1, w))
    return basis


def residual_vecs(slices, basis):
    out = []
    for S in slices:
        w = S
        for p, b in basis:
            if (w >> p) & 1:
                w ^= b
        out.append(w)
    return out


def score_of(res):
    return sum(bin(w).count("1") for w in res)


def search(args):
    slices, start, k, nL, nR, steps, seed, budget, directed = args
    rng = random.Random(seed)
    t0 = time.time()
    forms = list(start)[:k]
    while len(forms) < k:
        forms.append((rng.getrandbits(nL) or 1, rng.getrandbits(nR) or 1))
    mats = [form_matrix(l, r, nR) for l, r in forms]
    basis = reduce_span(mats)
    res = residual_vecs(slices, basis)
    score = score_of(res)
    best = (score, list(forms))
    i = 0
    while i < steps and time.time() - t0 < budget:
        i += 1
        T = 3.0 * (0.02 / 3.0) ** (i / steps)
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
        if sc <= score or rng.random() < 2.718 ** (-(sc - score) / max(T, 1e-9)):
            score = sc
            forms[t] = cand
            if sc < best[0]:
                best = (sc, list(forms))
            if sc == 0:
                return {"k": k, "score": 0, "forms": forms, "steps": i, "seed": seed}
        else:
            mats[t] = old
            basis = reduce_span(mats)
            res = residual_vecs(slices, basis)
            score = score_of(res)
    return {"k": k, "score": best[0], "forms": best[1], "steps": i, "seed": seed}


def main():
    census, nccx, stage = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    budget = float(sys.argv[4]) if len(sys.argv) > 4 else 60.0
    pt = load(census, nccx, stage)
    if pt is None:
        print("no phys_terms")
        return
    slices, known, nL, nR, nW = build(pt)
    k0 = len(known)
    dim = len(reduce_span([s for s in slices if s]))
    print(f"n_ccx={nccx} terms={k0} nL={nL} nR={nR} nW={nW} dim(slices)={dim} "
          f"(rank>={dim})", flush=True)
    rng = random.Random(5)
    jobs = []
    # recovery controls at k0 (must reach 0)
    for s in range(3):
        drop = rng.randrange(k0)
        start = [f for i, f in enumerate(known) if i != drop]
        jobs.append(("ctrl", slices, start, k0, nL, nR, 300000, 500 + s, budget, True))
    # target k0-1
    for s in range(3):
        drop = rng.randrange(k0)
        start = [f for i, f in enumerate(known) if i != drop]
        jobs.append(("k-1", slices, start, k0 - 1, nL, nR, 300000, 700 + s, budget, True))
    out = {"n_ccx": nccx, "k0": k0, "dim_slices": dim, "runs": []}
    with mp.Pool(processes=min(4, os.cpu_count() or 1)) as pool:
        for (name, *_), r in zip(jobs, pool.imap(search, [j[1:] for j in jobs])):
            print(f"{name}: k={r['k']} best={r['score']} steps={r['steps']} seed={r['seed']}", flush=True)
            out["runs"].append({"name": name, "k": r["k"], "score": r["score"],
                                "steps": r["steps"], "seed": r["seed"],
                                "forms": [[int(a), int(b)] for a, b in r["forms"]] if r["score"] == 0 else None})
            if r["score"] == 0 and r["k"] < k0:
                out["found"] = {"k": r["k"], "forms": [[int(a), int(b)] for a, b in r["forms"]]}
    dest = "/kaggle/working/seeded_rank.json" if os.path.isdir("/kaggle/working") else "seeded_rank.json"
    open(dest, "w").write(json.dumps(out, indent=1))
    print("DONE", json.dumps({r["name"]: r["score"] for r in out["runs"]}), flush=True)


if __name__ == "__main__":
    main()
