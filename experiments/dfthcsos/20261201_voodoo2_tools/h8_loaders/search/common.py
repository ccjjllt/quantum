# Copyright 2026 James Barlow
# SPDX-License-Identifier: Apache-2.0
# Part of h8-loaders (QV2 chemistry loader rebuild). Written with AI assistance (Claude, Fable; Anthropic) under the owner's direction.
# H8 stage A3 common (Fable consult 25 Nov). Read-only import of ThemBones' kit pricer (Apache-2.0).
import json, sys, random, time
KIT = __import__('os').environ['H8_KIT']        # ThemBones' chem/tools (read-only import)
sys.path.insert(0, KIT)
import chem_ld2_e19grp as E
d = json.load(open(__import__('os').environ['H8_DUMP'])); X0, NR = d['X0'], d['nr']; NOUT = d['nb']
monos = sorted(range(1, 16), key=lambda m: (bin(m).count('1'), m))
assert [bin(m).count('1') for m in monos] == d['level']
cols = [l for l in range(1, 16) if l not in (7, 14)]
A = len(cols)
evf = [sum(1 << j for j, m in enumerate(monos) if m & l == m) for l in cols]
par = lambda x: bin(x).count('1') & 1
def ev(x): return sum(par(x & f) << t for t, f in enumerate(evf))
T = [[ev(X0[r][o]) for o in range(NOUT)] for r in range(NR)]   # T[bank][output] = 13-bit low vector
def rand_sub(basis, e, rng):
    out, sp = [], E.Span()
    while len(out) < e:
        v = 0
        for s in basis:
            if rng.random() < .5: v ^= s
        if v and sp.add(v): out.append(v)
    return out
def group_setup(Tg, a, b, seed=7):
    """Tg[bank][local output] -> (wv rows, wb basis, perp basis, kit Group)"""
    wv = [sum(Tg[r][i] << (i * a) for i in range(b)) for r in range(NR)]
    sp = E.Span(); wb = [w for w in wv if w and sp.add(w)]
    perp = E.nullspace(wb, a * b)
    G = E.Group(dict(a=a, b=b, wb=[hex(w) for w in wb], prods=[]), seed=seed)
    return wv, wb, perp, G
