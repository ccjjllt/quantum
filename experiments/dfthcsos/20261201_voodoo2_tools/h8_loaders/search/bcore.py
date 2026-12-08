# Copyright 2026 James Barlow
# SPDX-License-Identifier: Apache-2.0
# Part of h8-loaders (QV2 chemistry loader rebuild). Written with AI assistance (Claude, Fable; Anthropic) under the owner's direction.
# H8 stage B' (Fable consult, 25 Nov): special columns with PER-CLASS factor values. Static, exact GF(2). No kit import.
import json, sys, random
d = json.load(open(__import__('os').environ['H8_DUMP'])); X0, NR = d['X0'], d['nr']; NOUT = d['nb']
monos = sorted(range(1, 16), key=lambda m: (bin(m).count('1'), m))
par = lambda x: bin(x).count('1') & 1
def evl(l): return sum(1 << j for j, m in enumerate(monos) if m & l == m)
REG = [l for l in range(1, 16) if l not in (7, 14)]
NB = 76                                    # full banks 0..75; bank 76 is partial (lows 0..2) and never sees 7 or 14
def hi_eval(coef, b):                      # bank function value from high-monomial coefficients (bit r <-> monomial r+1)
    v = 0
    for r in range(NR):
        if coef >> r & 1 and ((r + 1) & b) == r + 1: v ^= 1
    return v
def target_col(l):                         # tgt[b] = 24-bit int over outputs, banks 0..76, value relative to bank 0 and low 0
    f = evl(l)
    co = [sum(par(X0[r][o] & f) << r for r in range(NR)) for o in range(NOUT)]
    return [sum(hi_eval(co[o], b) << o for o in range(NOUT)) for b in range(77)]
def load_plan(path):
    P = json.load(open(path))['prods']
    for p in P:
        p['a1'] = [hi_eval(p['A1'], b) for b in range(77)]
        p['a2'] = [hi_eval(p['A2'], b) for b in range(77)] if p['y2'] else None
    return P
def nullspace24(vs):                       # functionals lam (24-bit) with par(lam & v) = 0 for all v in vs
    rows = list(vs); piv = {}
    for v in rows:
        while v:
            h = v.bit_length() - 1
            if h not in piv: piv[h] = v; break
            v ^= piv[h]
    # brute: solve via Gaussian elimination on the 24 unit functionals
    basis = []
    # reduce piv to RREF
    hs = sorted(piv, reverse=True)
    for h in hs:
        for h2 in hs:
            if h2 != h and piv[h2] >> h & 1: piv[h2] ^= piv[h]
    free = [i for i in range(NOUT) if i not in piv]
    for f in free:
        lam = 1 << f
        for h in hs:
            if piv[h] >> f & 1: lam |= 1 << h
        basis.append(lam)
    for lam in basis:
        assert all(par(lam & v) == 0 for v in vs)
    return basis
class Ech:
    __slots__ = ('piv',)
    def __init__(s, piv=None): s.piv = dict(piv) if piv else {}
    def copy(s): return Ech(s.piv)
    def add_rows(s, rows):                 # rows: ints with rhs in bit 0 ... we keep rhs as the LOWEST bit (bit 0)
        piv = s.piv; new = []
        for v in rows:
            while v > 1:
                h = v.bit_length() - 1
                pv = piv.get(h)
                if pv is None: piv[h] = v; new.append(h); break
                v ^= pv
            else:
                if v == 1:
                    for h in new: del piv[h]
                    return False
        return True
    def solve(s):                          # particular solution (free vars 0); returns int over unknown bits (bit i+1 <-> unknown i)
        x = 0
        for h in sorted(s.piv):
            v = s.piv[h]; rest = v ^ (1 << h)
            val = (rest & 1) ^ par(rest & x & ~1)
            if val: x |= 1 << h
        return x
