"""Local probe of the D16 70/84-term bilinear maps (light GF(2) arithmetic only).

Reads the tonylica generator tables (read-only copy on disk) and reports the
exact tensor anatomy: slice ranks, spans, direct-sum structure, symmetric
structure, and a rank lower bound.  No circuit parsing or simulation here.
"""
from __future__ import annotations

from collections import Counter
import sys

GEN = "/Users/zhaohuaxiang/.gemini/antigravity-cli/brain/4b39dc77-f69c-4686-b5cd-a03471b8f391/scratch/taskgen/src/dqi/d16"


def pc(x: int) -> int:
    return bin(x).count("1")


def masks(path):
    out = []
    with open(path, encoding="ascii") as src:
        for line in src:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            out.append(tuple(int(x, 16) for x in s.split()))
    return out


def gf2_basis(vecs, track=None):
    """Row-reduce; return (basis dict lsb -> (vec, payload))."""
    basis = {}
    for idx, v in enumerate(vecs):
        w, pay = v, (1 << idx)
        while w:
            lsb = w & -w
            if lsb in basis:
                w ^= basis[lsb][0]
                pay ^= basis[lsb][1]
            else:
                basis[lsb] = (w, pay)
                break
    return basis


def rank(vecs) -> int:
    return len(gf2_basis(vecs))


def coords(vecs):
    """Return coordinate rows of vecs w.r.t. their own GF(2) basis (rank x len)."""
    basis = gf2_basis(vecs)
    order = sorted(basis)
    basis_idx = {lsb: i for i, lsb in enumerate(order)}
    rows = []
    for v in vecs:
        row = 0
        w = v
        while w:
            lsb = w & -w
            w ^= basis[lsb][0]
            row ^= 1 << basis_idx[lsb]
        rows.append(row)
    return rows, len(order)


def slice_ranks(terms, n_out):
    """terms: list of (l_mask, r_mask, out_mask). Returns per-output slice rank."""
    ranks = []
    for j in range(n_out):
        vecs = [(l, r) for l, r, o in terms if (o >> j) & 1]
        if not vecs:
            ranks.append(0)
            continue
        # bilinear map slice: build matrix over the combined (l,r) span
        rows = []
        for l, r in vecs:
            rows.append((l, r))
        # rank of sum of rank-1 terms = rank of the matrix M with rows/cols from spans
        ls = sorted({l for l, _ in vecs})
        rs = sorted({r for _, r in vecs})
        lc, nl = coords(ls)
        rc, nr = coords(rs)
        li = {v: i for i, v in enumerate(ls)}
        ri = {v: i for i, v in enumerate(rs)}
        mat = [0] * nl
        for l, r in vecs:
            mat[li[l]] ^= 1 << ri[r]
        ranks.append(rank(mat))
    return ranks


def report(name, in_forms, out_forms, n_in, n_out):
    L = [a for a, _ in in_forms]
    R = [b for _, b in in_forms]
    O = [o for (o,) in out_forms]
    print(f"== {name}: terms={len(in_forms)} n_in<={n_in} n_out<={n_out}")
    print(f"   rankL={rank(L)} rankR={rank(R)} rankLR={rank(L + R)} "
          f"distinctL={len(set(L))} distinctR={len(set(R))} "
          f"distinctPairs={len({(min(a, b), max(a, b)) for a, b in in_forms})}")
    print(f"   rankO={rank(O)} distinctO={len(set(O))} "
          f"out_popcount={dict(sorted(Counter(pc(o) for o in O).items()))}")
    print(f"   in_popcount_L={dict(sorted(Counter(pc(x) for x in L).items()))}")
    print(f"   in_popcount_R={dict(sorted(Counter(pc(x) for x in R).items()))}")
    sr = slice_ranks(in_forms, len(O) and max(n_out, len(O)))
    print(f"   slice_ranks={sr} max={max(sr)} sum={sum(sr)}")
    # how many terms have out_mask singleton / multi
    print(f"   out_mask_popcount={dict(sorted(Counter(pc(o) for o in O).items()))}")
    return sr


def main():
    i70 = masks(f"{GEN}/inputs_70.tsv")
    o70 = masks(f"{GEN}/outputs_70.tsv")
    report("inputs_70/outputs_70", i70, o70, 36, 24)
    i84 = masks(f"{GEN}/inputs_84.tsv")
    o84 = masks(f"{GEN}/field_1_outputs_84.tsv")
    report("inputs_84/field_1_outputs_84", i84, o84, 36, 240)


if __name__ == "__main__":
    sys.exit(main())
