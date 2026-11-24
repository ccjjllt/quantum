"""Exact tensor anatomy + degeneracy search for the d16 70/84-term maps (correct XOR,
separate L/R bases, bit-packed so contraction profiles are fast).

Bit-packed representation: A[i][k] = bitmask over output positions j of the coefficient of
(l_i)(r_k) in output j.  Contraction with u: rows[k] = xor_{i in u} A[i][k]  (R -> W map).
"""
from __future__ import annotations

import collections
import json
import random
import sys

GEN = "/Users/zhaohuaxiang/.gemini/antigravity-cli/brain/4b39dc77-f69c-4686-b5cd-a03471b8f391/scratch/taskgen/src/dqi/d16"


def rank(vecs):
    b = {}
    for v in vecs:
        w = v
        while w:
            lsb = w & -w
            if lsb in b:
                w ^= b[lsb]
            else:
                b[lsb] = w
                break
    return len(b)


def echelon(vecs):
    """Return (pivot bit positions, reduced rows) for the row space."""
    piv, red = [], []
    for v in vecs:
        w = v
        while w:
            lsb = w & -w
            if lsb in piv_dict(piv, red):
                w ^= dict(zip(piv, red))[lsb]
            else:
                piv.append(lsb.bit_length() - 1)
                red.append(w)
                break
    return piv, red


def piv_dict(piv, red):
    return {1 << p: r for p, r in zip(piv, red)}


def coordinates(vecs):
    piv, red = [], []
    pd = {}
    for v in vecs:
        w = v
        while w:
            lsb = w & -w
            if lsb in pd:
                w ^= pd[lsb]
            else:
                pd[lsb] = w
                piv.append(lsb.bit_length() - 1)
                red.append(w)
                break
    order = {p: i for i, p in enumerate(piv)}
    out = []
    for v in vecs:
        row = 0
        w = v
        while w:
            lsb = w & -w
            if lsb not in pd:
                raise ValueError("vector outside span")
            w ^= pd[lsb]
            row ^= 1 << order[lsb.bit_length() - 1]
        out.append(row)
    return out, len(piv)


def masks_from(path):
    out = []
    for line in open(path, encoding="ascii"):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        out.append(tuple(int(x, 16) for x in s.split()))
    return out


def build(name, inp, outp):
    L = [a for a, b in inp]
    R = [b for a, b in inp]
    O = [o for (o,) in outp]
    lco, rL = coordinates(L)
    rco, rR = coordinates(R)
    nW = max(o.bit_length() for o in O)
    A = [[0] * rR for _ in range(rL)]
    for t in range(len(O)):
        o, l, r = O[t], lco[t], rco[t]
        mm = l
        while mm:
            lsb = mm & -mm
            i = lsb.bit_length() - 1
            kk = r
            while kk:
                l2 = kk & -kk
                A[i][l2.bit_length() - 1] ^= o
                kk ^= l2
            mm ^= lsb
    print(f"\n== {name}: terms={len(O)} rankL={rL} rankR={rR} nW={nW} "
          f"rankAll={rank(L+R)}")
    # slice rank per output j  (rL x rR matrix on (i,k))
    sranks = []
    for j in range(nW):
        rows = [0] * rL
        for i in range(rL):
            for k in range(rR):
                if (A[i][k] >> j) & 1:
                    rows[i] |= 1 << k
        sranks.append(rank([v for v in rows if v]))
    inc = sum(o.bit_count() for o in O)
    print(f"   slice ranks: {sranks}")
    print(f"   max={max(sranks)} sum={sum(sranks)} incidence={inc}")
    print(f"   out_mask_popcount_hist={sorted(collections.Counter(o.bit_count() for o in O).items())}")
    # contraction: rank(T(u,.)) : R -> W  (rR rows of nW bits)
    rng = random.Random(5)
    hist = collections.Counter()
    minr, argmin = 10 ** 9, None
    for _ in range(4000):
        u = rng.getrandbits(rL)
        if not u:
            continue
        rows = [0] * rR
        mm = u
        while mm:
            lsb = mm & -mm
            i = lsb.bit_length() - 1
            Ai = A[i]
            for k in range(rR):
                rows[k] ^= Ai[k]
            mm ^= lsb
        r = rank([v for v in rows if v])
        hist[r] += 1
        if r < minr:
            minr, argmin = r, u
    print(f"   rank(T(u,.)) over 4000 random u: {dict(sorted(hist.items()))}  min={minr} at u={hex(argmin) if argmin else None}")
    # output-side contraction
    hist2 = collections.Counter()
    for _ in range(400):
        phi = rng.getrandbits(nW)
        rows = [0] * rL
        for i in range(rL):
            v = 0
            for k in range(rR):
                if bin(A[i][k] & phi).count("1") & 1:
                    v |= 1 << k
            rows[i] = v
        hist2[rank([v for v in rows if v])] += 1
    print(f"   rank(T_phi) over 400 random phi: {dict(sorted(hist2.items()))}")
    return A, rL, rR, nW, O


def main():
    build("d16 70-term map", masks_from(f"{GEN}/inputs_70.tsv"), masks_from(f"{GEN}/outputs_70.tsv"))
    build("d16 84-term map (field_1)", masks_from(f"{GEN}/inputs_84.tsv"), masks_from(f"{GEN}/field_1_outputs_84.tsv"))


if __name__ == "__main__":
    main()
