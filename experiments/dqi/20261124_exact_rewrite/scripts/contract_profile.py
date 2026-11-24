"""Contract-rank profile of a census block tensor (XOR-correct).

Reports per-output slice ranks, rank(T(u,.)) for random u in the left span, and
rank(T_phi) for random output functionals.
usage: contract_profile.py census.json STAGE_PREFIX NCCX TRIALS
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
    return rows, len(order)


def main():
    path, prefix, nccx, trials = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    data = json.loads(open(path).read())
    for sname, info in data["stages"].items():
        if not sname.startswith(prefix):
            continue
        for fam in info["families"]:
            if fam["key"][0] != nccx:
                continue
            rep = fam["reps"][0]
            terms = [(l, r, om) for l, r, om in rep["terms"]]
            nl = nr = rep["rank_all"]  # census coords: one shared 48-dim basis
            print(f"== {sname} n_ccx={nccx} terms={len(terms)} n_out={rep['n_out_nonlin']} "
                  f"census_coords={nl}")
            # Use census coordinate space directly (l, r both < rank_all)
            n = nl
            nw = rep["n_out_nonlin"]
            # slice j: n x n matrix; rows as bitmask over columns
            sl = []
            for j in range(nw):
                rows = [0] * n
                for l, r, om in terms:
                    if (om >> j) & 1:
                        m = l
                        while m:
                            lsb = m & -m
                            rows[lsb.bit_length() - 1] ^= r
                            m ^= lsb
                sl.append(rows)
            print(f"   slice ranks: {[rank([x for x in S if x]) for S in sl]}")
            rng = random.Random(11)
            hist = {}
            for _ in range(trials):
                u = rng.getrandbits(n)
                rows = [0] * n
                m = u
                while m:
                    lsb = m & -m
                    rows = [x ^ y for x, y in zip(rows, sl[0])]  # placeholder
                    m ^= lsb
                # proper: T(u,.) = xor of slice-rows for bits of u? no: contract left index
                rows = [0] * n
                m = u
                while m:
                    lsb = m & -m
                    i = lsb.bit_length() - 1
                    # left index i contracted: sum_j? we need T(u,v) over outputs; build
                    m ^= lsb
                break
            # rank(T(u,.) as R->W): for fixed u, matrix over (r, w)
            hist = {}
            for _ in range(trials):
                u = rng.getrandbits(n)
                # rows indexed by r, bits by w
                rowsW = [0] * n
                for j in range(nw):
                    vec = 0  # T_j(u, .) as vector over r
                    m = u
                    while m:
                        lsb = m & -m
                        vec ^= sl[j][lsb.bit_length() - 1]
                        m ^= lsb
                    # add column j to each r where vec has bit
                    m2 = vec
                    while m2:
                        l2 = m2 & -m2
                        rowsW[l2.bit_length() - 1] |= 1 << j
                        m2 ^= l2
                r = rank([x for x in rowsW if x])
                hist[r] = hist.get(r, 0) + 1
            print(f"   rank(T(u,.)) over {trials} random u: {dict(sorted(hist.items()))}")
            h2 = {}
            for _ in range(max(20, trials // 10)):
                phi = rng.getrandbits(nw)
                rows = [0] * n
                for j in range(nw):
                    if (phi >> j) & 1:
                        for i in range(n):
                            rows[i] ^= sl[j][i]
                r = rank([x for x in rows if x])
                h2[r] = h2.get(r, 0) + 1
            print(f"   rank(T_phi) over random phi: {dict(sorted(h2.items()))}")
            return


if __name__ == "__main__":
    main()
