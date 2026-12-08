# Copyright 2026 James Barlow
# SPDX-License-Identifier: Apache-2.0
# Part of h8-loaders (QV2 chemistry loader rebuild). Written with AI assistance (Claude, Fable; Anthropic) under the owner's direction.
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build import *
# group 2 (outputs 8..15): four pair relations a_i (x) x1 + a_i' (x) x2 forced by free fan-out bits of the group-1
# products, then swap search with those four relations as a fixed core of Phi.
seed, e, secs, target = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
g1 = sys.argv[5] if len(sys.argv) > 5 else 'g1_s1.json'
P = json.load(open(g1))['prods']; rng = random.Random(seed); outs = list(range(8, 16))
def rank(vs):
    sp = E.Span(); return sum(1 for v in vs if v and sp.add(v))
Tcol = lambda o, x: sum(par(x & T[r][o]) << r for r in range(NR))
done = None
for attempt in range(200):
    x1, x2 = rng.randrange(1, 1 << A), rng.randrange(1, 1 << A)
    if x1 == x2: continue
    tr = Tracked(); 
    for p in P: tr.add(fvec(p, x1)); tr.add(fvec(p, x2))
    rho = len(tr.piv)
    if rho < 68: continue
    # V = {(a, a') in F2^8 + F2^8 : x1.(T a) + x2.(T a') in U}
    res = [tr.reduce(Tcol(outs[k], x1) if k < 8 else Tcol(outs[k - 8], x2))[0] for k in range(16)]
    # kernel of k -> res[k]
    t2 = Tracked(); V = []
    for k in range(16):
        r, c = t2.reduce(res[k]); 
        if r == 0: V.append(c | (1 << k))
        t2.add(res[k])
    # (combos: c holds earlier indices; with bit k) -> elements of V as 16-bit (low 8 = a, high 8 = a')
    if len(V) < 6: continue
    for _ in range(300):
        rel = []
        for i in range(4):
            v = 0
            for b in V:
                if rng.random() < .5: v ^= b
            rel.append((v & 255, v >> 8))
        if rank([x for ab in rel for x in ab]) == 8: break
    else: continue
    done = (x1, x2, rel, rho, tr); break
x1, x2, rel, rho, tr = done
print(f'L = <{x1:04x}, {x2:04x}>, rank of feed system {rho}, dim V {len(V)}; relations (a, a\'):', [(hex(a), hex(b)) for a, b in rel], flush=True)
# solve per relation the bits u_j = X_j.a_i, u'_j = X_j.a_i'
n = len(P); U = []
for a, a2 in rel:
    rhs = 0
    for k in range(8):
        if a >> k & 1: rhs ^= Tcol(outs[k], x1)
        if a2 >> k & 1: rhs ^= Tcol(outs[k], x2)
    r, c = tr.reduce(rhs); assert r == 0
    U.append(([c >> (2 * j) & 1 for j in range(n)], [c >> (2 * j + 1) & 1 for j in range(n)]))
# X_j from X_j.a_i = u_ij, X_j.a_i' = u'_ij  (a's form a basis of F2^8)
rows = [x for ab in rel for x in ab]
for j, p in enumerate(P):
    vals = [U[i][w][j] for i in range(4) for w in (0, 1)]
    X = None
    for cand in range(256):
        if all(par(cand & rows[t]) == vals[t] for t in range(8)): X = cand; break
    assert X is not None
    p['mask'] = (p['mask'] & 0xFF00FF) | (X << 8)
R = residual(P, outs)
core = [sum((((x1 if a >> o & 1 else 0) ^ (x2 if a2 >> o & 1 else 0)) << (o * A)) for o in range(8)) for a, a2 in rel]
S = Swap(R, A, 8, seed)
print('residual: dim W', len(S.wb), 'dim W-perp', len(S.perp), flush=True)
sp = E.Span()
for w in S.wb: sp.add(w)
for z in core: assert all(par(z & w) == 0 for w in S.wb), 'forced relation does not hold'
print('four forced pair relations hold on all banks (asserted)')
spc = E.Span(); [spc.add(z) for z in core]
free = []
while len(free) < e - 4:
    v = 0
    for q in S.perp:
        if rng.random() < .5: v ^= q
    if spc.add(v): free.append(v)
best = S.run(core + free, secs, log=lambda *x: print(*x, flush=True), target=target, ncore=4)
print('group 2 price', best[0], best[2], flush=True)
if best[2]['prod'] is not None:
    prods = explicit(S.G, best[1], S.rng); print('explicit', len(prods), 'planes', sum(1 for p in prods if p[1]))
    al = solve_bank(S.G, prods, S.wv)
    P2 = [dict(y1=y1, y2=y2, A1=al[j][0], A2=al[j][1], mask=s << 8, grp=2) for j, (y1, y2, s) in enumerate(prods)]
    check_global(P + P2, range(16)); print('groups 1-2 rebuild asserted on 76 banks x 16 outputs x 13 columns:', len(P) + len(P2), 'products')
    json.dump(dict(prods=P + P2, x=[x1, x2], rel=rel), open(f'g12_s{seed}_e{e}.json', 'w'))
