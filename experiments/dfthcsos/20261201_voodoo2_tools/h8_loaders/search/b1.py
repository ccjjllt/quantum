# Copyright 2026 James Barlow
# SPDX-License-Identifier: Apache-2.0
# Part of h8-loaders (QV2 chemistry loader rebuild). Written with AI assistance (Claude, Fable; Anthropic) under the owner's direction.
# stage B' driver: classes per special column by randomized greedy; reports class counts for a terminal-mask choice
import sys, os, random, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bcore import *
def build_rows(P, tgt, quot, extra=None):
    """rows[b] = list of ints: bit0 = rhs, bits 1.. = unknowns [2j+1: x1_j, 2j+2: x2_j, then consts]. quot: masks whose span is quotiented.
       extra: dict j -> a2 list for singles whose free factor is already fixed (column 14)."""
    lams = nullspace24(quot); nx = 2 * len(P)
    rows = []
    for b in range(NB):
        rb = []
        for i, lam in enumerate(lams):
            v = par(lam & tgt[b])
            for j, p in enumerate(P):
                if par(lam & p['mask']):
                    if p['a1'][b]: v |= 1 << (2 * j + 1)
                    a2 = p['a2'] if p['a2'] is not None else (extra or {}).get(j)
                    if a2 is not None and a2[b]: v |= 1 << (2 * j + 2)
            v |= 1 << (nx + 1 + i)
            rb.append(v)
        rows.append(rb)
    return rows, lams
def greedy(rows, rng, sizes_cap=99):
    order = list(range(NB)); rng.shuffle(order)
    classes = []; echs = []
    for b in order:
        for k in sorted(range(len(classes)), key=lambda k: -len(classes[k])):
            if len(classes[k]) < sizes_cap and echs[k].add_rows(rows[b]): classes[k].append(b); break
        else:
            e = Ech(); assert e.add_rows(rows[b]); echs.append(e); classes.append([b])
    return classes
if __name__ == '__main__':
    P = load_plan(sys.argv[1]); terms = [int(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 and sys.argv[2] else []
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1; tries = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    rng = random.Random(seed)
    js = [j for j, p in enumerate(P) if not p['y2']]
    print('products', len(P), 'singles', js, 'single masks', [hex(P[j]['mask']) for j in js], 'groups', [P[j]['grp'] for j in js])
    for c in (7, 14):
        tgt = target_col(c); quot = [1 << o for o in terms] + ([P[j]['mask'] for j in js] if c == 7 else [])
        rows, lams = build_rows(P, tgt, quot)
        t0 = time.time(); best = None
        for _ in range(tries):
            cl = greedy(rows, rng)
            if best is None or len(cl) < len(best): best = cl
        print(f'col {c}: quotient dim {24 - len(lams)}; best of {tries} greedy: {len(best)} classes, sizes {sorted(map(len, best), reverse=True)}  ({time.time() - t0:.1f}s)', flush=True)
