"""Target the missing bank-only readout parity before building the 68 high caches."""
from __future__ import annotations

import random
from functools import reduce
from operator import xor


def _pack(values):
    return sum(int(v) << i for i,v in enumerate(values))


def _bits(v):
    while v:
        bit = v & -v
        yield bit.bit_length() - 1
        v ^= bit


def _affine_system(rows):
    """Equations low 76 bits · mu = bit 76. Return a point and null directions."""
    piv = {}
    mask = (1 << 76) - 1
    for row in rows:
        while row & mask:
            h = (row & mask).bit_length()-1
            if h not in piv:
                piv[h] = row
                break
            row ^= piv[h]
        else:
            if row >> 76:
                raise ValueError("empty admissible bank hyperplane family")
    def complete(free, affine):
        v = free
        for h,row in sorted(piv.items()):
            v |= (((v & row).bit_count() ^ (affine * (row >> 76))) & 1) << h
        return v
    return complete(0,1), [complete(1<<j,0) for j in range(76) if j not in piv]


def _expression(columns, targets, rng):
    """Choose joint physical product/cache fanouts on the complete banks."""
    piv = {}
    order = list(range(len(columns)))
    if rng:
        rng.shuffle(order)
    for j in order:
        row, tag = columns[j], 1 << j
        while row:
            h = row.bit_length()-1
            if h not in piv:
                piv[h] = row, tag
                break
            p,t = piv[h]
            row ^= p
            tag ^= t
    fanouts = [0]*len(columns)
    for q,target in enumerate(targets):
        tag = 0
        while target:
            h = target.bit_length()-1
            if h not in piv:
                raise ValueError("full-bank delta needs a feature outside this readout dictionary")
            p,t = piv[h]
            target ^= p
            tag ^= t
        for j in _bits(tag):
            fanouts[j] |= 1 << q
    return fanouts


def find_bank_mu(words, k, plan, *, seconds=30., seed=0):
    """Return a zero-pfix hyperplane or None on timeout/unsat for this readout.

    Run on Kaggle with z3-solver. Assumes the two special lows are outside
    0..2, and the H8 factor shifts at lows 1,2 are independent of bank.
    """
    import z3

    if seconds <= 0 or not (0 <= k < 15) or words.shape != (1219,75):
        raise ValueError("expected a positive solve budget and a V91-size slot")
    if any(c["col"] < 3 for c in plan["caches"]):
        raise ValueError("this tail derivation assumes no mixed cache at lows 0..2")
    n, tail = 76, 76
    bankmask = (1<<n)-1
    products = plan["prods"]
    def delta(b,l):
        a = 16*b+l
        return sum((int(words[a,5*k+i]) ^ (int(words[a,5*(k-1)+i]) if k else 0)) << (7*i)
                   for i in range(5))
    delta_grid = [[delta(b,l) for l in range(16)] for b in range(n)]
    def center(grid):
        return [grid[b][l]^grid[b][0]^grid[0][l]^grid[0][0]
                for b in range(1,n) for l in range(1,16)]
    targets = center(delta_grid)
    features = []
    a0, b0 = [], []
    for p in products:
        u,v = p["u"],p["v"]
        for g in (u,v):
            for l in (1,2):
                shift = g[0][l]^g[0][0]
                if any((g[b][l]^g[b][0]) != shift for b in range(1,n+1)):
                    raise ValueError("tail-low factor shift depends on bank")
        a0.append(_pack(u[b][0] for b in range(n)))
        b0.append(_pack(v[b][0] for b in range(n)))
        features.append(_pack(center([[u[b][l]&v[b][l] for l in range(16)] for b in range(n)])))
    for c in plan["caches"]:
        banks = set(c["banks"])
        features.append(_pack((int(b in banks)^int(0 in banks))*int(l==c["col"])
                              for b in range(1,n) for l in range(1,16)))
    physical = _expression(features, [_pack(w>>q&1 for w in targets) for q in range(35)],
                           random.Random(seed) if seed else None)
    masks = physical[:len(products)]
    # Orthogonality to 1 and the seven raw bank bits, and to each centered
    # physical target at the two real nonzero lows of the partial bank.
    rows = [bankmask | (1<<n)]
    rows += [_pack((b>>i)&1 for b in range(n)) | (((tail>>i)&1)<<n) for i in range(7)]
    for l in (1,2):
        for q in range(35):
            rows.append(_pack(((delta(b,l)^delta(b,0)^delta(0,l)^delta(0,0))>>q)&1
                              for b in range(n+1)))
    origin, dirs = _affine_system(rows)
    y = [z3.Bool(f"mu_free_{i}") for i in range(len(dirs))]
    def xors(xs):
        xs = list(xs)
        if not xs:
            return z3.BoolVal(False)
        while len(xs)>1:
            xs = [z3.Xor(a,b) for a,b in zip(xs[::2],xs[1::2])] + (xs[-1:] if len(xs)%2 else [])
        return xs[0]
    affine_cache = {}
    def dot(v):
        if v not in affine_cache:
            val = xors(z for z,d in zip(y,dirs) if (v&d).bit_count()&1)
            affine_cache[v] = z3.Not(val) if (v&origin).bit_count()&1 else val
        return affine_cache[v]
    prods = [z3.And(dot(u),dot(v)) for u,v in zip(a0,b0)]
    solver = z3.Solver()
    solver.set(timeout=max(1,int(seconds*1000)),random_seed=int(seed)&0x7fffffff)
    for q in range(35):
        select = [j for j,m in enumerate(masks) if m>>q&1]
        residual = _pack(delta_grid[b][0]>>q&1 for b in range(n))
        for j in select:
            residual ^= a0[j]&b0[j]
        solver.add(xors([dot(residual), *(prods[j] for j in select)])
                   == bool(delta(tail,0)>>q&1))
    if solver.check() != z3.sat:
        return None
    model = solver.model()
    mu = origin ^ reduce(xor, (d for z,d in zip(y,dirs)
                                if z3.is_true(model.eval(z,model_completion=True))), 0)
    for r in rows:
        if (r & (mu | 1<<n)).bit_count() & 1:
            raise AssertionError("invalid partial-bank parity")
    # Check all 105 physical tail equations at the reconstructed integer witness.
    for l in (0,1,2):
        predicted = reduce(xor,(delta_grid[b][l] for b in _bits(mu)),0)
        for j,p in enumerate(products):
            up = ((mu&a0[j]).bit_count()&1)^p["u"][tail][l]^p["u"][tail][0]
            vp = ((mu&b0[j]).bit_count()&1)^p["v"][tail][l]^p["v"][tail][0]
            prev = sum(p["u"][b][l]&p["v"][b][l] for b in _bits(mu))&1
            if prev ^ (up&vp):
                predicted ^= masks[j]
        if predicted != delta(tail,l):
            raise AssertionError("invalid physical tail word")
    return mu | (1<<n)
