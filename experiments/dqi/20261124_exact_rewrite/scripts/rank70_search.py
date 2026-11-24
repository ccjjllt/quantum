"""Rank search for the d16 70-term map in the "rank-1 generation" formulation.

rank(T) = min{ k : all 24 slices lie in the span of k rank-1 matrices }   (masks are free)

So the search state is just k pairs (l_t, r_t); for a candidate set the masks are recovered
exactly by linear algebra, and the score is the total weight of the part of the slices that
falls outside the span.  Score 0 => exact k-term decomposition => certificate.

Also computes the rigorous lower bound d = dim span{slices} (rank(T) >= d).
"""
from __future__ import annotations

import collections
import json
import random
import sys
import time

GEN = "/Users/zhaohuaxiang/.gemini/antigravity-cli/brain/4b39dc77-f69c-4686-b5cd-a03471b8f391/scratch/taskgen/src/dqi/d16"
NL = 35
NR = 35
NW = 24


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
    inp = masks(f"{GEN}/inputs_70.tsv")
    outp = masks(f"{GEN}/outputs_70.tsv")
    L = [a for a, b in inp]
    R = [b for a, b in inp]
    O = [o for (o,) in outp]
    lco, nL = coordinates(L)
    rco, nR = coordinates(R)
    # slices[j] as 1225-bit int (bit i*nR + k)
    slices = [0] * NW
    forms_known = []
    for t in range(len(O)):
        m = 0
        mm = lco[t]
        while mm:
            lsb = mm & -mm
            i = lsb.bit_length() - 1
            kk = rco[t]
            while kk:
                l2 = kk & -kk
                m |= 1 << (i * nR + l2.bit_length() - 1)
                kk ^= l2
            mm ^= lsb
        forms_known.append((lco[t], rco[t]))
        for j in range(NW):
            if (O[t] >> j) & 1:
                slices[j] ^= m
    return slices, forms_known, nL, nR


def form_matrix(l, r):
    m = 0
    mm = l
    while mm:
        lsb = mm & -mm
        i = lsb.bit_length() - 1
        kk = r
        base = i * NR
        while kk:
            l2 = kk & -kk
            m |= 1 << (base + l2.bit_length() - 1)
            kk ^= l2
        mm ^= lsb
    return m


def reduce_span(forms):
    basis = []      # list of (pivot, reduced value)
    for m in forms:
        w = m
        for p, b in basis:
            if (w >> p) & 1:
                w ^= b
        if w:
            basis.append(((w & -w).bit_length() - 1, w))
    return basis


def residual_weight(slices, basis):
    tot = 0
    for S in slices:
        w = S
        for p, b in basis:
            if (w >> p) & 1:
                w ^= b
        tot += bin(w).count("1")
    return tot


def span_dim(mats):
    basis = []
    for m in mats:
        w = m
        for p, b in basis:
            if (w >> p) & 1:
                w ^= b
        if w:
            basis.append(((w & -w).bit_length() - 1, w))
    return len(basis)


def anneal(slices, forms, rng, steps, t0=4.0, t1=0.02, seed_forms=None):
    k = len(forms)
    forms = list(forms)
    mats = [form_matrix(l, r) for l, r in forms]
    basis = reduce_span(mats)
    score = residual_weight(slices, basis)
    best = (score, list(forms))
    for s in range(steps):
        T = t0 * (t1 / t0) ** (s / steps)
        t = rng.randrange(k)
        l, r = forms[t]
        which = rng.random()
        if which < 0.45:
            l ^= 1 << rng.randrange(NL)
        elif which < 0.9:
            r ^= 1 << rng.randrange(NR)
        else:
            l ^= 1 << rng.randrange(NL)
            r ^= 1 << rng.randrange(NR)
        if not l or not r:
            continue
        old_m = mats[t]
        new_m = form_matrix(l, r)
        mats[t] = new_m
        basis = reduce_span(mats)
        sc = residual_weight(slices, basis)
        if sc <= score or rng.random() < pow(2.718, -(sc - score) / max(T, 1e-9)):
            score = sc
            forms[t] = (l, r)
            if sc < best[0]:
                best = (sc, list(forms))
            if sc == 0:
                return 0, list(forms)
        else:
            mats[t] = old_m
    return best


def main():
    slices, known, nL, nR = build()
    d = span_dim([s for s in slices if s])
    print(f"70-map: nL={nL} nR={nR} nW={NW}  dim(span slices) = {d}  "
          f"(rigorous rank >= {d})", flush=True)
    # rank-1 content of the slice space: how many random l admit a nonzero r with l r^T in W?
    rng = random.Random(11)
    hits = 0
    for _ in range(300):
        l = rng.getrandbits(nL)
        if not l:
            continue
        # solve l r^T in W for r: iterate over basis of W, build the linear map
        # l r^T = sum_i l_i e_i r^T  -> matrix with rows r^T on supp(l)
        # membership in W: reduce against W basis
        # try random r's instead (cheap heuristic): if any r works
        for _ in range(20):
            r = rng.getrandbits(nR)
            if r and not residual_weight([form_matrix(l, r)], reduce_span([s for s in slices if s])):
                hits += 1
                break
    print(f"random (l,r) with l r^T inside slice space: {hits}/300", flush=True)
    k0 = len(known)
    # control: can the annealer hold k0 (score 0 is the known solution)?
    print("anneal k=70 from known forms (must stay 0):", anneal(slices, known, rng, 2000)[0], flush=True)
    t_start = time.time()
    for k in (69, 68):
        best = (10 ** 9, None)
        for trial in range(6):
            forms = rng.sample(known, k)
            sc, f = anneal(slices, forms, rng, 6000)
            if sc < best[0]:
                best = (sc, f)
            if sc == 0:
                break
        print(f"k={k}: best residual weight {best[0]}  ({time.time()-t_start:.1f}s)", flush=True)
        if best[0] == 0:
            print("FOUND exact decomposition with k =", k)
            json.dump([[int(l), int(r)] for l, r in best[1]], open("/tmp/found.json", "w"))
            return


if __name__ == "__main__":
    main()
