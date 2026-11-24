"""GF(2) alternating rank search on census block tensors (clean, bit-packed).

For target T (nL x nR -> nW) and term count k: alternate exact linear solves
   l | (r,u),   r | (l,u),   u | (l,r)
with one RREF per half-step (shared coefficients, one right-hand side per grid row).
A converged run is an exact certificate (verified by full reconstruction).

Sanity gate implemented in main(): first check the method can recover a known
k0-term decomposition from a random start. Only then is a negative at k0-1 meaningful.
"""
from __future__ import annotations

import json
import random
import sys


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


def build_tensor(phys_terms):
    L = [int(a, 16) for a, b, t in phys_terms]
    R = [int(b, 16) for a, b, t in phys_terms]
    outs = sorted({q for a, b, t in phys_terms for q in t})
    wmap = {q: i for i, q in enumerate(outs)}
    lco, nL = coordinates(L)
    rco, nR = coordinates(R)
    nW = len(outs)
    T = [[0] * nR for _ in range(nL)]
    for t, (a, b, tg) in enumerate(phys_terms):
        om = 0
        for q in tg:
            om |= 1 << wmap[q]
        mm = lco[t]
        while mm:
            lsb = mm & -mm
            i = lsb.bit_length() - 1
            kk = rco[t]
            while kk:
                l2 = kk & -kk
                T[i][l2.bit_length() - 1] ^= om
                kk ^= l2
            mm ^= lsb
    return T, nL, nR, nW


def rref_solve(rows, rhs_list, nvar):
    """Solve A x = b over GF(2). rows: nvar-bit coefficient ints; rhs_list[j] has bit i = b_i.
    Returns list of solutions (free vars = 0) or None if any system is inconsistent."""
    nrhs = len(rhs_list)
    pivots = []           # (pivot_bit, coef, rhs_vector)
    for i, r in enumerate(rows):
        v = 0
        for j in range(nrhs):
            if (rhs_list[j] >> i) & 1:
                v |= 1 << j
        if not (r or v):
            continue
        while r:
            p = r & -r
            hit = None
            for idx, (pp, rr, vv) in enumerate(pivots):
                if pp == p:
                    hit = idx
                    break
            if hit is None:
                pivots.append((p, r, v))
                r = 0
                v = 0
                break
            r ^= pivots[hit][1]
            v ^= pivots[hit][2]
        if r == 0 and v != 0:
            return None
    pivots.sort()
    for i in range(len(pivots) - 1, -1, -1):
        p, r, v = pivots[i]
        for j in range(i):
            pj, rj, vj = pivots[j]
            if rj & p:
                pivots[j] = (pj, rj ^ r, vj ^ v)
    sols = []
    for j in range(nrhs):
        x = 0
        for p, r, v in pivots:
            if (v >> j) & 1:
                x |= p
        sols.append(x)
    return sols


def reconstruct(T, nL, nR, nW, l, r, u):
    Rm = [[0] * nR for _ in range(nL)]
    for t in range(len(l)):
        if not (l[t] and r[t] and u[t]):
            continue
        mm = l[t]
        while mm:
            lsb = mm & -mm
            i = lsb.bit_length() - 1
            kk = r[t]
            while kk:
                l2 = kk & -kk
                Rm[i][l2.bit_length() - 1] ^= u[t]
                kk ^= l2
            mm ^= lsb
    return Rm == T


def als(T, nL, nR, nW, k, rng, rounds=8):
    l = [rng.getrandbits(nL) for _ in range(k)]
    r = [rng.getrandbits(nR) for _ in range(k)]
    u = [rng.getrandbits(nW) for _ in range(k)]
    kj = [(a, b) for a in range(nR) for b in range(nW)]
    ij = [(a, b) for a in range(nL) for b in range(nW)]
    ik = [(a, b) for a in range(nL) for b in range(nR)]
    for _ in range(rounds):
        grid = [sum(1 << t for t in range(k) if ((r[t] >> kk) & 1) and ((u[t] >> j) & 1)) for kk, j in kj]
        rhs = [sum(1 << idx for idx, (kk, j) in enumerate(kj) if (T[i][kk] >> j) & 1) for i in range(nL)]
        sols = rref_solve(grid, rhs, k)
        if sols is None:
            return None
        l = sols
        grid = [sum(1 << t for t in range(k) if ((l[t] >> i) & 1) and ((u[t] >> j) & 1)) for i, j in ij]
        rhs = [sum(1 << idx for idx, (i, j) in enumerate(ij) if (T[i][kk] >> j) & 1) for kk in range(nR)]
        sols = rref_solve(grid, rhs, k)
        if sols is None:
            return None
        r = sols
        grid = [sum(1 << t for t in range(k) if ((l[t] >> i) & 1) and ((r[t] >> kk) & 1)) for i, kk in ik]
        rhs = [sum(1 << idx for idx, (i, kk) in enumerate(ik) if (T[i][kk] >> j) & 1) for j in range(nW)]
        sols = rref_solve(grid, rhs, k)
        if sols is None:
            return None
        u = sols
        if reconstruct(T, nL, nR, nW, l, r, u):
            live = sum(1 for t in range(k) if l[t] and r[t] and u[t])
            return l, r, u, live
    return None


def main():
    census, nccx, stage = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    data = json.loads(open(census).read())
    pt = None
    for sname, info in data["stages"].items():
        if not sname.startswith(stage):
            continue
        for fam in info["families"]:
            if fam["key"][0] == nccx:
                pt = fam["reps"][0].get("phys_terms")
    if pt is None:
        print("no phys_terms", nccx, stage)
        return
    T, nL, nR, nW = build_tensor(pt)
    k0 = len(pt)
    print(f"n_ccx={nccx} terms={k0} nL={nL} nR={nR} nW={nW}", flush=True)
    rng = random.Random(7)
    for k in (k0, k0 - 1, k0 - 2, k0 - 3):
        hits = 0
        for _ in range(15):
            if als(T, nL, nR, nW, k, rng, rounds=8):
                hits += 1
        print(f"  k={k}: converged {hits}/15", flush=True)


if __name__ == "__main__":
    main()
