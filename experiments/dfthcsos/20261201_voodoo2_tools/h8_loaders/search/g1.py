# Copyright 2026 James Barlow
# SPDX-License-Identifier: Apache-2.0
# Part of h8-loaders (QV2 chemistry loader rebuild). Written with AI assistance (Claude, Fable; Anthropic) under the owner's direction.
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build import *
# group 1 (outputs 0..7): swap search at e = 14, explicit 45 products
seed = int(sys.argv[1]); outs = list(range(8)); Tg = [[T[r][o] for o in outs] for r in range(NR)]
S = Swap(Tg, A, 8, seed)
import os as _o
E1, SEC1, TG1 = int(_o.environ.get('G1_E', 14)), float(_o.environ.get('G1_SECS', 120)), int(_o.environ.get('G1_T', 45))
CORE = [int(x, 16) for x in json.loads(_o.environ.get('G1_CORE', '[]'))]
for z in CORE: assert all(par(z & w) == 0 for w in S.wb), 'planted core element not in W-perp'
if CORE:
    spc = E.Span(); [spc.add(z) for z in CORE]; free = []
    while len(free) < E1 - len(CORE):
        v = 0
        for q in S.perp:
            if S.rng.random() < .5: v ^= q
        if spc.add(v): free.append(v)
    best = S.run(CORE + free, SEC1, log=lambda *x: None, target=TG1, ncore=len(CORE))
else:
    best = S.run(rand_sub(S.perp, E1, S.rng), SEC1, log=lambda *x: None, target=TG1)
print('group 1 price', best[2], flush=True)
prods = explicit(S.G, best[1], S.rng); print('explicit', len(prods), 'planes', sum(1 for p in prods if p[1]))
al = solve_bank(S.G, prods, S.wv)
P = [dict(y1=y1, y2=y2, A1=al[j][0], A2=al[j][1], mask=s, grp=1) for j, (y1, y2, s) in enumerate(prods)]   # outs 0..7 = bits 0..7
check_global(P, outs); print('group-1 rebuild asserted on 76 banks x 8 outputs x 13 columns')
json.dump(dict(prods=P, phis=[hex(x) for x in best[1]]), open(f'g1_s{seed}.json', 'w'))
