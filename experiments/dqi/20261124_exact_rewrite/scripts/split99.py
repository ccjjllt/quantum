"""Find the direct-sum split of the 99-CCX block tensor from physical term masks.

T = T1 (+) T2 with L = A (+) C, R = B (+) D, W = W1 (+) W2.
Search: random u in L with rank(T(u,.)) <= 12 (u in A or C).
"""
from __future__ import annotations

import json
import random
import sys


def rank(vecs):
    basis = {}
    for v in vecs:
        w = v
        while w:
            lsb = w & -w
            if lsb in basis:
                w ^= basis[lsb]
            else:
                basis[lsb] = w
                break
    return len(basis)


def coords_of(masks):
    """Return (coord_rows, n) with coord rows over a basis of the masks (greedy by value)."""
    basis = {}
    for v in masks:
        w = v
        while w:
            lsb = w & -w
            if lsb in basis:
                w ^= basis[lsb]
            else:
                basis[lsb] = w
                break
    order = sorted(basis)
    idx = {lsb: i for i, lsb in enumerate(order)}
    rows = []
    for v in masks:
        row = 0
        w = v
        while w:
            lsb = w & -w
            w ^= basis[lsb]
            row ^= 1 << idx[lsb]
        rows.append(row)
    basis_vecs = [basis[p] for p in order]
    return rows, len(order), basis_vecs


def main():
    path = sys.argv[1]
    want = sys.argv[2] if len(sys.argv) > 2 else "13_"
    data = json.loads(open(path).read())
    for sname, info in data["stages"].items():
        if not sname.startswith(want):
            continue
        for fam in info["families"]:
            if fam["key"][0] != 99:
                continue
            rep = fam["reps"][0]
            if "phys_terms" not in rep:
                continue
            pt = rep["phys_terms"]
            L = [int(a, 16) for a, b, t in pt]
            R = [int(b, 16) for a, b, t in pt]
            outs = sorted({q for a, b, t in pt for q in t})
            lco, nl, _ = coords_of(L)
            rco, nr, _ = coords_of(R)
            wmap = {q: i for i, q in enumerate(outs)}
            print(f"== {sname} terms={len(pt)} rL={nl} rR={nr} nW={len(outs)}")
            # slices[i] = dict over (r,w)
            slices = []
            for i in range(nl):
                rows = [0] * nr
                slices.append(rows)
            term_idx = []
            for k, (a, b, t) in enumerate(pt):
                om = 0
                for q in t:
                    om |= 1 << wmap[q]
                term_idx.append((lco[k], rco[k], om))
            for l, r, om in term_idx:
                m = l
                while m:
                    lsb = m & -m
                    row = spread(r, om, nr)
                    cur = slices[lsb.bit_length() - 1]
                    slices[lsb.bit_length() - 1] = [x ^ y for x, y in zip(cur, row)]
                    m ^= lsb
            # search for u with rank(T(u,.)) <= 12
            rng = random.Random(7)
            found = []
            for _ in range(200000):
                u = rng.getrandbits(nl)
                if not u:
                    continue
                rows = [0] * nr
                m = u
                while m:
                    lsb = m & -m
                    rows = [x ^ y for x, y in zip(rows, slices[lsb.bit_length() - 1])]
                    m ^= lsb
                # rank of matrix rows (nr rows of nW bits)
                if rank([x for x in rows if x]) <= 12:
                    found.append(u)
                    if len(found) >= 40:
                        break
            print(f"   found {len(found)} candidate u with rank<=12")
            if found:
                A = span_rank(found)
                print(f"   span dim of found = {len(A)}")
                # complement
                C = complement(A, nl)
                print(f"   complement dim = {len(C)}")
                # verify: terms partition
                part = {0: [], 1: []}
                for l, r, om in term_idx:
                    inA = vec_in_span(l, A)
                    inC = vec_in_span(l, C)
                    if inA == inC:
                        part[-1 if inA else -2] = part.get(-1 if inA else -2, 0)
                        part.setdefault("mixed", []).append((l, r, om))
                    else:
                        part[0 if inA else 1].append((l, r, om))
                for key in (0, 1):
                    grp = part.get(key, [])
                    rs = span_rank([r for l, r, om in grp])
                    ws = span_rank([om for l, r, om in grp])
                    print(f"   block{key}: terms={len(grp)} rank_R={len(rs)} rank_W={len(ws)}")
                if "mixed" in part:
                    print(f"   mixed terms: {len(part['mixed'])}")
                # check cross annihilation: T(A, D) = 0 where D = span of block1 rights
                return


def spread(r: int, om: int, nr: int) -> list:
    """Return list (len nr) of w-masks: rows[r_bit] = om for r bits set."""
    rows = [0] * nr
    m = r
    while m:
        lsb = m & -m
        rows[lsb.bit_length() - 1] = om
        m ^= lsb
    return rows


def span_rank(vecs):
    basis = {}
    for v in vecs:
        w = v
        while w:
            lsb = w & -w
            if lsb in basis:
                w ^= basis[lsb]
            else:
                basis[lsb] = w
                break
    return [basis[p] for p in sorted(basis)]


def complement(A, n):
    basis = list(A)
    piv = [(x & -x).bit_length() - 1 for x in basis]
    piv = []
    red = []
    for x in basis:
        y = x
        for p, b in zip(piv, red):
            if (y >> p) & 1:
                y ^= b
        if y:
            piv.append((y & -y).bit_length() - 1)
            red.append(y)
    out = []
    for i in range(n):
        y = 1 << i
        for p, b in zip(piv, red):
            if (y >> p) & 1:
                y ^= b
        if y:
            piv.append((y & -y).bit_length() - 1)
            red.append(y)
            out.append(1 << i)
        if len(red) == n:
            break
    return out


def vec_in_span(v, basis):
    y = v
    piv = []
    red = []
    for x in basis:
        z = x
        for p, b in zip(piv, red):
            if (z >> p) & 1:
                z ^= b
        if z:
            piv.append((z & -z).bit_length() - 1)
            red.append(z)
    for p, b in zip(piv, red):
        if (y >> p) & 1:
            y ^= b
    return y == 0


if __name__ == "__main__":
    main()
