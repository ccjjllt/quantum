# Copyright 2026 James Barlow
# SPDX-License-Identifier: Apache-2.0
# Part of h8-loaders (QV2 chemistry loader rebuild). Written with AI assistance (Claude, Fable; Anthropic) under the owner's direction.
# Swap search in the Grassmann graph (Fable, H8 stage A3): Phi -> hyperplane H of Phi -> best H + <v>, v over ALL
# cosets of H in W-perp (exhaustive, exact). A fan-out s with right kernel K_s under H keeps a kernel vector y under
# H + <v> iff v is orthogonal to s (x) y. Objective: number of plane fan-outs (kernel dim >= 2), tie-break singles.
import numpy as np
from common import *
NB = 18
PAR = np.array([bin(x).count('1') & 1 for x in range(1 << NB)], np.uint8)
class Swap:
    def __init__(self, Tg, a, b, seed, perp=None):
        self.a, self.b = a, b
        self.wv, self.wb, self.perp, self.G = group_setup(Tg, a, b, seed + 11)
        if perp is not None: self.perp = perp
        self.rng = random.Random(seed); self.fa = (1 << a) - 1
    def restrict_all(self, u):
        a, b, fa = self.a, self.b, self.fa
        sl = [(u >> (o * a)) & fa for o in range(b)]; R = [0] * (1 << b)
        for s in range(1, 1 << b):
            lb = s & -s; R[s] = R[s ^ lb] ^ sl[lb.bit_length() - 1]
        return R
    def kernels(self, H):
        RR = [self.restrict_all(u) for u in H]; out = [None] * (1 << self.b)
        for s in range(1, 1 << self.b):
            out[s] = E.nullspace([RR[i][s] for i in range(len(H)) if RR[i][s]], self.a)
        return out
    def nplanes(self, phis):
        K = self.kernels(phis); return sum(1 for s in range(1, 1 << self.b) if len(K[s]) >= 2)
    def best_up(self, H, w1=0.02, topk=1):
        """exhaustive over cosets v of H in perp: returns (score, v) maximizing plane fan-outs of H + <v>"""
        sp = E.Span()
        for x in H: sp.add(x)
        comp = []
        for p in self.perp:
            if sp.add(p): comp.append(p)
        n = len(comp); assert n <= NB
        t = np.arange(1 << n, dtype=np.uint32); score = np.zeros(1 << n, np.float32)
        K = self.kernels(H); a = self.a
        Rc = [self.restrict_all(g) for g in comp]
        for s in range(1, 1 << self.b):
            Y = K[s]; kd = len(Y)
            if kd == 0: continue
            ms = []
            for y in Y:
                m = 0
                for i in range(n):
                    if par(Rc[i][s] & y): m |= 1 << i
                ms.append(m)
            if kd == 1: score += w1 * (1 - PAR[t & ms[0]])
            elif kd == 2:
                p1, p2 = PAR[t & ms[0]], PAR[t & ms[1]]
                score += 1 - (p1 | p2); score += w1 * (p1 | p2)        # plane kept, else a single remains
            else:
                score += 1                                             # kernel >= 2 survives any v
        score[0] = -1
        m = score.max(); c = np.nonzero(score >= m - 1e-6)[0]; tt = int(c[self.rng.randrange(len(c))])
        v = 0
        for i in range(n):
            if tt >> i & 1: v ^= comp[i]
        return float(m), v
    def random_hyper(self, phis, ncore=0):
        # hyperplane of Phi that contains the first ncore vectors (the fixed core)
        e = len(phis); h = self.rng.randrange(1, 1 << (e - ncore)) << ncore; j = h.bit_length() - 1
        return [phis[i] ^ (phis[j] if h >> i & 1 else 0) for i in range(e) if i != j]
    def run(self, phis, secs, log=None, target=None, ncore=0):
        t0 = time.time(); cur = None; n = 0; best = None
        while time.time() - t0 < secs:
            n += 1
            H = self.random_hyper(phis, ncore); sc, v = self.best_up(H)
            if cur is None or sc >= cur - 1e-6:
                if cur is None or sc > cur + 1e-6:
                    p = self.G.price(H + [v])
                    if log: log(n, round(time.time() - t0), sc, p)
                    key = (max(p['miss'], 0), p['prod'] if p['prod'] is not None else 999)
                    if best is None or key < best[0]: best = (key, H + [v], p)
                    if target is not None and key <= (0, target): break
                phis, cur = H + [v], sc
        return best
