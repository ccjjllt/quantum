# Copyright 2026 James Barlow
# SPDX-License-Identifier: Apache-2.0
# Part of h8-loaders (QV2 chemistry loader rebuild). Written with AI assistance (Claude, Fable; Anthropic) under the owner's direction.
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build import *
# group 3 (outputs 16..23): free fan-out bits of the group-1-2 products cancel one low functional f on all 8 outputs
# (76 equations per output), then swap search on the 12 remaining columns; explicit products; global rebuild assert.
seed, e, secs, target, src = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
nf = int(sys.argv[6]) if len(sys.argv) > 6 else 6
P0 = json.load(open(src))['prods']; rng = random.Random(seed); import os; LO, HI = int(os.environ.get('G3_LO', 16)), int(os.environ.get('G3_HI', NOUT)); outs = list(range(LO, HI))
good = []
for f in range(1, 1 << A):
    tr = Tracked()
    for p in P0: tr.add(fvec(p, f))
    if all(tr.reduce(sum(par(f & T[r][o]) << r for r in range(NR)))[0] == 0 for o in outs): good.append(f)
print(f'{len(P0)} earlier products; low functionals killable on all 8 group-3 outputs: {len(good)} of {(1 << A) - 1}', flush=True)
rng.shuffle(good); overall = None
for f in good[:nf]:
    P = [dict(p) for p in P0]
    tr = Tracked()
    for p in P: tr.add(fvec(p, f))
    for i, o in enumerate(outs):
        res, c = tr.reduce(sum(par(f & T[r][o]) << r for r in range(NR))); assert res == 0
        for j, p in enumerate(P):
            if c >> j & 1: p['mask'] |= 1 << o
    R = residual(P, outs)
    assert all(par(f & R[r][i]) == 0 for r in range(NR) for i in range(len(outs))), 'kill failed'
    pbit = f.bit_length() - 1
    drop = lambda v: (v & ((1 << pbit) - 1)) | ((v >> (pbit + 1)) << pbit)
    def lift(v):
        w = (v & ((1 << pbit) - 1)) | ((v >> pbit) << (pbit + 1))
        return w | (1 << pbit) if par(f & w) else w
    R12 = [[drop(R[r][i]) for i in range(len(outs))] for r in range(NR)]
    assert all(lift(R12[r][i]) == R[r][i] for r in range(NR) for i in range(len(outs)))
    S = Swap(R12, A - 1, len(outs), seed)
    best = S.run(rand_sub(S.perp, min(e, len(S.perp) - 1), S.rng), secs, log=None, target=target)
    print(f'f={f:04x}: residual dim W {len(S.wb)}, W-perp {len(S.perp)}; e={e}: price {best[2]}', flush=True)
    if best[2]['prod'] is None: continue
    prods = explicit(S.G, best[1], S.rng)
    al = solve_bank(S.G, prods, S.wv)
    P3 = [dict(y1=lift(y1), y2=lift(y2) if y2 else 0, A1=al[j][0], A2=al[j][1], mask=s << LO, grp=3) for j, (y1, y2, s) in enumerate(prods)]
    allp = P + P3
    check_global(allp, range(HI))
    n = [sum(1 for p in allp if p['grp'] == g) for g in (1, 2, 3)]
    print(f'   explicit group 3: {len(P3)} products ({sum(1 for p in P3 if p["y2"])} planes); GLOBAL REBUILD ASSERTED (76 banks x 24 outputs x 13 columns); regular products {n} = {sum(n)}', flush=True)
    if overall is None or sum(n) < overall[0]:
        overall = (sum(n), f); json.dump(dict(prods=allp, f=f, counts=n), open(os.environ.get('G3_OUT', f'all_s{seed}_e{e}.json'), 'w'))
    if target is not None and len(P3) <= target: break
print('BEST TOTAL', overall)
