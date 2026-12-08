# Copyright 2026 James Barlow
# SPDX-License-Identifier: Apache-2.0
# Part of h8-loaders (QV2 chemistry loader rebuild). Written with AI assistance (Claude, Fable; Anthropic) under the owner's direction.
# Explicit construction helpers (Fable, H8 stage A3): Phi -> explicit products with bank vectors, feeds, global check.
from swap import *
class Tracked:
    def __init__(self): self.piv = {}; self.n = 0
    def reduce(self, v):
        c = 0
        while v:
            h = v.bit_length() - 1
            if h not in self.piv: return v, c
            pv, pc = self.piv[h]; v ^= pv; c ^= pc
        return 0, c
    def add(self, v):
        r, c = self.reduce(v); idx = self.n; self.n += 1
        if r: self.piv[r.bit_length() - 1] = (r, c ^ (1 << idx)); return True
        return False
def spanv(Y):
    out = [0]
    for y in Y: out += [x ^ y for x in out]
    return out[1:]
def explicit(G, phis, rng, restarts=300):
    """[(y1, y2 or 0, s)] covering W with planes inside ker(Phi.s) (then singles); best of `restarts` greedy orders."""
    fans = G.kernels(phis); wb = G.wb; best = None
    planes = [(s, Y) for s, Y in fans if len(Y) >= 2]
    allv = [(y, s) for s, Y in fans for y in spanv(Y)]
    for _ in range(restarts):
        S = E.Span(); prods = []
        order = planes[:]; rng.shuffle(order)
        for s, Y in order:
            for _t in range(1 if len(Y) == 2 else 4):
                if len(Y) == 2: y1, y2 = Y
                else:
                    sv = spanv(Y); y1 = rng.choice(sv); y2 = rng.choice([y for y in sv if y != y1])
                save = dict(S.piv)
                if S.add(G.feat(y1, s)) and S.add(G.feat(y2, s)): prods.append((y1, y2, s))
                else: S.piv = save
        rng.shuffle(allv)
        for y, s in allv:
            if len(S) == G.N - len(phis): break
            if S.add(G.feat(y, s)): prods.append((y, 0, s))
        if not all(S.reduce(w) == 0 for w in wb): continue
        if best is None or len(prods) < len(best): best = prods
    return best
def solve_bank(G, prods, wv):
    """bank vectors: each W row (bank r) = XOR of chosen cell vectors; returns [(A1, A2)] as 76-bit ints"""
    tr = Tracked(); slots = []
    for j, (y1, y2, s) in enumerate(prods):
        tr.add(G.feat(y1, s)); slots.append((j, 0))
        if y2: tr.add(G.feat(y2, s)); slots.append((j, 1))
    alpha = [[0, 0] for _ in prods]
    for r, w in enumerate(wv):
        res, c = tr.reduce(w); assert res == 0, 'W row not covered'
        k = 0
        while c:
            if c & 1:
                j, sl = slots[k]; alpha[j][sl] |= 1 << r
            c >>= 1; k += 1
    return alpha
def cvec(p, r):
    return (p['y1'] if p['A1'] >> r & 1 else 0) ^ (p['y2'] if p['A2'] >> r & 1 else 0)
def residual(prods, outs):
    """R[bank][i] = T[bank][outs[i]] + contributions of products whose mask holds outs[i]"""
    R = [[T[r][o] for o in outs] for r in range(NR)]
    for p in prods:
        for i, o in enumerate(outs):
            if p['mask'] >> o & 1:
                for r in range(NR): R[r][i] ^= cvec(p, r)
    return R
def check_global(prods, outs=range(NOUT)):
    R = residual(prods, list(outs))
    assert all(v == 0 for row in R for v in row), 'global rebuild failed'
    return True
def fvec(p, f):   # 76-bit: f . C_j per bank
    return (p['A1'] if par(f & p['y1']) else 0) ^ (p['A2'] if (p['y2'] and par(f & p['y2'])) else 0)
def fcol(R, i, f): return sum(par(f & R[r][i]) << r for r in range(NR))
