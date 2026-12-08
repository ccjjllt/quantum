# Copyright 2026 James Barlow
# SPDX-License-Identifier: Apache-2.0
# Part of h8-loaders (QV2 chemistry loader rebuild). Written with AI assistance (Claude, Fable; Anthropic) under the owner's direction.
# Independent check of a saved plan (Fable, H8 stage A3). Uses only the k2 dump and the plan JSON; no kit import.
import json, sys
d = json.load(open(__import__('os').environ['H8_DUMP'])); X0, NR = d['X0'], d['nr']; NOUT = d['nb']
monos = sorted(range(1, 16), key=lambda m: (bin(m).count('1'), m))
cols = [l for l in range(1, 16) if l not in (7, 14)]
evf = [sum(1 << j for j, m in enumerate(monos) if m & l == m) for l in cols]
par = lambda x: bin(x).count('1') & 1
T = [[sum(par(X0[r][o] & f) << t for t, f in enumerate(evf)) for o in range(NOUT)] for r in range(NR)]
plan = json.load(open(sys.argv[1])); P = plan['prods']
# 1. exact rebuild: every bank, output, regular column
bad = 0
for r in range(NR):
    for o in range(NOUT):
        v = 0
        for p in P:
            if p['mask'] >> o & 1:
                if p['A1'] >> r & 1: v ^= p['y1']
                if p['y2'] and p['A2'] >> r & 1: v ^= p['y2']
        bad += v != T[r][o]
assert bad == 0, bad
# 2. counts and D_reg = rank of the cell vectors c (x) y over 24 x 13 cells
def cell(mask, y): return sum(y << (13 * o) for o in range(NOUT) if mask >> o & 1)
piv = {}
def add(v):
    while v:
        h = v.bit_length() - 1
        if h not in piv: piv[h] = v; return
        v ^= piv[h]
for p in P:
    add(cell(p['mask'], p['y1']))
    if p['y2']: add(cell(p['mask'], p['y2']))
planes = sum(1 for p in P if p['y2']); singles = len(P) - planes
by = {g: sum(1 for p in P if p['grp'] == g) for g in (1, 2, 3)}
print(f'{sys.argv[1]}: rebuild exact on {NR} banks x 24 outputs x 13 regular columns')
print(f'  products {len(P)} (by group {by}); planes {planes}, singles {singles}; D_reg = {len(piv)}, e = {312 - len(piv)}; 2*planes + singles = {2 * planes + singles}')
print(f'  mask spans: group-1 products reach outputs beyond 0-7 in {sum(1 for p in P if p["grp"] == 1 and p["mask"] >> 8)} cases; group-2 beyond 8-15 in {sum(1 for p in P if p["grp"] == 2 and p["mask"] >> 16)}')
