# Copyright 2026 James Barlow
# SPDX-License-Identifier: Apache-2.0
# Part of h8-loaders (QV2 chemistry loader rebuild). Written with AI assistance (Claude, Fable; Anthropic) under the owner's direction.
# Independent check of a stage-B' loader plan (Fable, 25 Nov). Reads only the k2 dump and the plan JSON written by b2.py.
# Checks: (1) every factor = bank function + low function + XOR of mixed caches [low = c][bank in class];
#         (2) XOR of masked products + cache readouts = k2 target on all 24 outputs, banks 0..75 x lows 1..15 and bank 76 x lows 1..2,
#             modulo bank-only and low-only functions (free in the loader: 68 high + 6 low caches).
import json, sys
d = json.load(open(__import__('os').environ['H8_DUMP'])); X0, NR = d['X0'], d['nr']; NOUT = d['nb']
monos = sorted(range(1, 16), key=lambda m: (bin(m).count('1'), m))
par = lambda x: bin(x).count('1') & 1
L = json.load(open(sys.argv[1]))
def tgt(b, l):                              # 24-bit target word at (bank, low), relative to bank 0 and low 0
    f = sum(1 << j for j, m in enumerate(monos) if m & l == m); w = 0
    for o in range(NOUT):
        v = 0
        for r in range(NR):
            if ((r + 1) & b) == r + 1 and par(X0[r][o] & f): v ^= 1
        w |= v << o
    return w
cache_ind = [(c['col'], set(c['banks'])) for c in L['caches']]
for c in (7, 14):                           # caches of one column are disjoint bank sets
    sets = [s for cc, s in cache_ind if cc == c]
    assert sum(map(len, sets)) == len(set().union(*sets))
badform = 0
for p in L['prods']:
    for f in (p['u'], p['v']):
        for l in range(1, 16):
            inter = [(f[b] >> l & 1) ^ (f[b] & 1) ^ (f[0] >> l & 1) ^ (f[0] & 1) for b in range(76)]
            if l not in (7, 14): badform += any(inter)
            else:                           # must be constant on each cache set and on the base class
                sets = [s for cc, s in cache_ind if cc == l]; base = set(range(76)) - set().union(*sets)
                for s in sets + [base]: badform += len({inter[b] for b in s}) > 1
val = [[0] * 16 for _ in range(77)]
for p in L['prods']:
    for b in range(77):
        w = p['u'][b] & p['v'][b]
        for l in range(16):
            if w >> l & 1: val[b][l] ^= p['mask']
for c in L['caches']:
    for b in c['banks']: val[b][c['col']] ^= c['readout']
bad = cells = 0
for b in range(77):
    for l in range(1, 16):
        if b == 76 and l > 2: continue
        cells += 1; bad += (val[b][l] ^ val[b][0] ^ val[0][l] ^ val[0][0]) != tgt(b, l)
n = len(L['prods']); k = len(L['caches'])
print(f'{sys.argv[1]}: factor-form violations {badform}; rebuild mismatches {bad} of {cells} cells x 24 outputs')
print(f'  products {n} {L["kinds"]}; mixed caches {k} (per column {[sum(1 for c in L["caches"] if c["col"] == x) for x in (7, 14)]}); loader = 74 + {k} + {n} = {74 + k + n}')
assert bad == 0 and badform == 0
