"""Bounded rank search for the d16 70-term map (rank-1 generation formulation).

rank(T) = min k such that all 24 slices lie in the span of k rank-1 matrices.
Search state: k pairs (l_t, r_t).  Score: total weight of the slice components outside the span.
Score 0 => exact certificate (masks then follow by linear algebra).

Moves: random bit flips on l_t / r_t, plus *directed repair*: take the worst-residual slice,
extract its heaviest row/column as a rank-1 target, and install it on the least useful term.

Controls (must pass before a negative is meaningful):
  k=70 from 69 known forms  -> the searcher must recover a 70-term decomposition (score 0).
Then:
  k=69 from 69 known forms / random subsets.

Parallel over 4 workers with a wall-clock budget; writes results JSON.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import random
import time
from pathlib import Path

GEN = "/Users/zhaohuaxiang/.gemini/antigravity-cli/brain/4b39dc77-f69c-4686-b5cd-a03471b8f391/scratch/taskgen/src/dqi/d16"
NL = NR = 35
NW = 24
WORK = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path(__file__).resolve().parent
BUDGET_S = float(os.environ.get("BUDGET_S", "1500"))


def masks(path):
    out = []
    for line in open(path, encoding="ascii"):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        out.append(tuple(int(x, 16) for x in s.split()))
    return out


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


def build():
    here = Path(__file__).resolve().parent
    inp = masks(here / "inputs_70.tsv") if (here / "inputs_70.tsv").exists() else masks(f"{GEN}/inputs_70.tsv")
    outp = masks(here / "outputs_70.tsv") if (here / "outputs_70.tsv").exists() else masks(f"{GEN}/outputs_70.tsv")
    L = [a for a, b in inp]
    R = [b for a, b in inp]
    O = [o for (o,) in outp]
    lco, nL = coordinates(L)
    rco, nR = coordinates(R)
    slices = [0] * NW
    known = []
    for t in range(len(O)):
        m = form_matrix(lco[t], rco[t], nR)
        known.append((lco[t], rco[t]))
        for j in range(NW):
            if (O[t] >> j) & 1:
                slices[j] ^= m
    return slices, known, nL, nR, O


def form_matrix(l, r, nR=NR):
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


def row_of(mat, i, nR=NR):
    return (mat >> (i * nR)) & ((1 << nR) - 1)


def search(args):
    slices, start_forms, k, steps, seed, budget = args
    rng = random.Random(seed)
    t0 = time.time()
    forms = list(start_forms)[:k]
    while len(forms) < k:
        forms.append((rng.getrandbits(NL) or 1, rng.getrandbits(NR) or 1))
    mats = [form_matrix(l, r) for l, r in forms]
    basis = reduce_span(mats)
    res = residual_vecs(slices, basis)
    score = sum(bin(w).count("1") for w in res)
    best = (score, list(forms))
    i = 0
    while i < steps and time.time() - t0 < budget:
        i += 1
        T = 4.0 * (0.02 / 4.0) ** (i / steps)
        if rng.random() < 0.30:
            # directed repair: heaviest residual row -> rank-1 target
            j = max(range(len(res)), key=lambda x: bin(res[x]).count("1"))
            mat = res[j]
            if not mat:
                break
            rows = [(bin(row_of(mat, r)).count("1"), r) for r in range(NL)]
            rows.sort(reverse=True)
            r_idx = rows[0][1]
            rt = row_of(mat, r_idx)
            if not rt:
                continue
            t = rng.randrange(k)
            cand = (1 << r_idx, rt)
        else:
            t = rng.randrange(k)
            l, r = forms[t]
            u = rng.random()
            if u < 0.45:
                l ^= 1 << rng.randrange(NL)
            elif u < 0.9:
                r ^= 1 << rng.randrange(NR)
            else:
                l ^= 1 << rng.randrange(NL)
                r ^= 1 << rng.randrange(NR)
            cand = (l, r)
        if not cand[0] or not cand[1]:
            continue
        old_m = mats[t]
        mats[t] = form_matrix(*cand)
        basis = reduce_span(mats)
        res = residual_vecs(slices, basis)
        sc = sum(bin(w).count("1") for w in res)
        if sc <= score or rng.random() < 2.718 ** (-(sc - score) / max(T, 1e-9)):
            score = sc
            forms[t] = cand
            if sc < best[0]:
                best = (sc, list(forms))
            if sc == 0:
                return {"k": k, "score": 0, "forms": forms, "steps": i, "seed": seed}
        else:
            mats[t] = old_m
            res = residual_vecs(slices, basis)
            score = sum(bin(w).count("1") for w in res)
    return {"k": k, "score": best[0], "forms": best[1], "steps": i, "seed": seed}


def main():
    slices, known, nL, nR, O = build()
    d = len(reduce_span([s for s in slices if s]))
    print(f"70-map: dim(span slices)={d} (rank >= {d}); terms known = {len(known)}", flush=True)
    rng = random.Random(99)
    tasks = []
    # control: recover 70 from 69 known forms (dropping one) -> must be possible
    for s in range(4):
        drop = rng.randrange(70)
        start = [f for i, f in enumerate(known) if i != drop]
        tasks.append(("ctrl_k70", slices, start, 70, 400000, 1000 + s))
    # target: 69 terms
    for s in range(4):
        drop = rng.randrange(70)
        start = [f for i, f in enumerate(known) if i != drop]
        tasks.append(("k69", slices, start, 69, 400000, 2000 + s))
    results = {"dim_slices": d, "runs": []}
    with mp.Pool(processes=min(4, os.cpu_count() or 1)) as pool:
        for (name, _, _, k, steps, seed), out in zip(tasks, pool.imap(search, [(a, b, c, e, f, BUDGET_S) for (_, a, b, c, e, f) in tasks])):
            print(f"{name}: k={out['k']} best_score={out['score']} steps={out['steps']} seed={out['seed']}", flush=True)
            results["runs"].append({"name": name, "k": out["k"], "score": out["score"],
                                    "steps": out["steps"], "seed": out["seed"],
                                    "forms": [[int(a), int(b)] for a, b in out["forms"]] if out["score"] == 0 else None})
            if out["score"] == 0:
                results["found"] = {"k": out["k"], "forms": [[int(a), int(b)] for a, b in out["forms"]]}
    (WORK / "rank70_result.json").write_text(json.dumps(results, indent=1))
    print("DONE", json.dumps({r["name"]: r["score"] for r in results["runs"]}), flush=True)


if __name__ == "__main__":
    main()
