# Copyright 2026 James Barlow
# SPDX-License-Identifier: Apache-2.0
# Part of h8-loaders (QV2 chemistry loader rebuild). Written with AI assistance (Claude, Fable; Anthropic) under the owner's direction.
# H8 stage B' full pipeline (Fable, 25 Nov): classes for columns 7 and 14, terminal products, explicit loader plan, exact rebuild
# b4.py (P, 30 Nov, Q6 method fix 1): copy of b2.py that accepts more than one stage-A single (b2 asserts at most one).
# usage: python3 -I b4.py <stageA plan.json> <terminal outputs, e.g. 0,1,8,9,16,17> <seed> <out.json> [time limit s per column]
import sys, os, random, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bcore import *
from b1 import build_rows, greedy
def cons(rows, bs):
    e = Ech()
    for b in bs:
        if not e.add_rows(rows[b]): return None
    return e
def grow(rows, ech, members, cands, target, stats):
    """DFS: extend a consistent class to `target` banks using only consistent additions."""
    if len(members) >= target: return members
    ok = []
    for b in cands:
        e2 = ech.copy(); stats[0] += 1
        if e2.add_rows(rows[b]): ok.append((b, e2))
    for i, (b, e2) in enumerate(ok):
        r = grow(rows, e2, members + [b], [x for x, _ in ok[i + 1:]], target, stats)
        if r: return r
    return None
def find_class(rows, pool, target, rng, deadline, stats, base_n):
    pool = list(pool)
    while time.time() < deadline:
        rng.shuffle(pool)
        n0 = min(base_n, target)
        e = cons(rows, pool[:n0])
        while e is None and n0 > 1: n0 -= 1; e = cons(rows, pool[:n0])
        r = grow(rows, e, pool[:n0], pool[n0:], target, stats)
        if r: return r
    return None
def partition(rows, rng, tlimit, base_n, log):
    t0 = time.time(); deadline = t0 + tlimit; stats = [0]
    for i in range(300):
        cl = greedy(rows, rng)
        if len(cl) <= 5: log(f'  greedy try {i}: sizes {sorted(map(len, cl), reverse=True)}'); return cl
    log(f'  300 greedy tries: no 5-class partition; structured search (base {base_n})')
    while time.time() < deadline:
        c16 = find_class(rows, range(NB), 16, rng, deadline, stats, base_n)
        if not c16: break
        log(f'  16-class found after {stats[0]} bank tests, {time.time() - t0:.0f}s')
        rest = [b for b in range(NB) if b not in c16]
        for attempt in range(40):
            pool = rest[:]; cls = [c16]; ok = True
            for k in range(2):
                c = find_class(rows, pool, 15, rng, min(deadline, time.time() + 60), stats, base_n)
                if not c: ok = False; break
                cls.append(c); pool = [b for b in pool if b not in c]
            if not ok: continue
            for sub in range(400):
                c = find_class(rows, pool, 15, rng, min(deadline, time.time() + 20), stats, base_n)
                if not c: break
                comp = [b for b in pool if b not in c]
                if cons(rows, comp): log(f'  partition found: {stats[0]} bank tests, {time.time() - t0:.0f}s'); return cls + [c, comp]
            if time.time() > deadline: break
    return None
def decompose(basis, r):                    # r = XOR of basis[i] for i in result
    piv = {}
    for i, v in enumerate(basis):
        c = 1 << i
        while v:
            h = v.bit_length() - 1
            if h not in piv: piv[h] = (v, c); break
            v ^= piv[h][0]; c ^= piv[h][1]
        else: raise SystemExit('quotient masks dependent')
    c = 0
    while r:
        h = r.bit_length() - 1
        assert h in piv, 'residual outside quotient span'
        r ^= piv[h][0]; c ^= piv[h][1]
    return c
def solve_column(P, tgt, quot, rows, lams, classes, extra):
    """returns xs[k] = (x1 list, x2 list), kappa[k] (24-bit), coef[b] = int over quot masks"""
    nx = 2 * len(P); xs = []; kap = []; coef = [0] * 77; cls_of = {}
    for k, bs in enumerate(classes):
        e = cons(rows, bs); assert e is not None
        x = e.solve()
        x1 = [x >> (2 * j + 1) & 1 for j in range(len(P))]; x2 = [x >> (2 * j + 2) & 1 for j in range(len(P))]
        cb = [x >> (nx + 1 + i) & 1 for i in range(len(lams))]
        # kappa with par(lam_i & kappa) = cb_i
        ek = Ech(); assert ek.add_rows([(lam << 1) | c for lam, c in zip(lams, cb)]); kappa = ek.solve() >> 1
        assert all(par(lam & kappa) == c for lam, c in zip(lams, cb))
        for b in bs:
            r = tgt[b] ^ kappa
            for j, p in enumerate(P):
                a2 = p['a2'] if p['a2'] is not None else extra.get(j)
                if (p['a1'][b] & x1[j]) ^ ((a2[b] if a2 is not None else 0) & x2[j]): r ^= p['mask']
            coef[b] = decompose(quot, r); cls_of[b] = k
        xs.append((x1, x2)); kap.append(kappa)
    return xs, kap, coef, cls_of
def main():
    plan_path, terms, seed, out = sys.argv[1], [int(x) for x in sys.argv[2].split(',') if x], int(sys.argv[3]), sys.argv[4]
    tlimit = float(sys.argv[5]) if len(sys.argv) > 5 else 600
    rng = random.Random(seed); P = load_plan(plan_path); log = lambda s: print(s, flush=True)
    js = [j for j, p in enumerate(P) if not p['y2']]; # b4 (Q6 method fix 1): several singles allowed; each single's free factor serves column 7
    tm = [1 << o for o in terms]; res = {}
    # b4 split (B4_SPLIT=1): odd-indexed singles serve column 14 instead of 7 (their free factor rides on [low = 14])
    if os.environ.get('B4_SPLIT') == '1': js7, js14 = js[0::2], js[1::2]
    else: js7, js14 = js, []
    log(f'singles {len(js)}: column 7 {len(js7)}, column 14 {len(js14)}')
    T7 = target_col(7); q7 = tm + [P[j]['mask'] for j in js7]
    rows, lams = build_rows(P, T7, q7); log(f'col 7: quotient {len(q7)}, {len(lams)} equations per bank, {2 * len(P) - len(js) + len(lams)} unknowns per class')
    cl7 = partition(rows, rng, tlimit, 14, log)
    if not cl7: raise SystemExit('col 7: no 5-class partition in the time limit')
    xs7, kap7, coef7, cls7 = solve_column(P, T7, q7, rows, lams, cl7, {})
    extra = {j: [coef7[b] >> (len(tm) + i) & 1 for b in range(77)] for i, j in enumerate(js7)}     # beta of the single
    T14 = target_col(14); q14 = tm + [P[j]['mask'] for j in js14]
    rows, lams = build_rows(P, T14, q14, extra); log(f'col 14: quotient {len(q14)}, {len(lams)} equations per bank, {2 * len(P) - len(js14) + len(lams)} unknowns per class')
    cl14 = partition(rows, rng, tlimit, 14, log)
    if not cl14: raise SystemExit('col 14: no 5-class partition in the time limit')
    xs14, kap14, coef14, cls14 = solve_column(P, T14, q14, rows, lams, cl14, extra)
    extra.update({j: [coef14[b] >> (len(tm) + i) & 1 for b in range(77)] for i, j in enumerate(js14)})
    # ---- explicit loader plan on the 77 x 16 grid ----
    cls7[76] = 0; cls14[76] = 0
    def lowval(y, x7, x14, b, l):          # factor's low part at (bank, low): regular bit / per-class special value
        if l == 0: return 0
        if l == 7: return x7[cls7[b]]
        if l == 14: return x14[cls14[b]]
        return y >> REG.index(l) & 1
    prods = []                              # each: mask, u[b][l], v[b][l]
    for j, p in enumerate(P):
        a2 = p['a2'] if p['a2'] is not None else extra[j]
        y1s7 = [xs7[k][0][j] for k in range(5)]; y1s14 = [xs14[k][0][j] for k in range(5)]
        if p['a2'] is not None: y2s7 = [xs7[k][1][j] for k in range(5)]; y2s14 = [xs14[k][1][j] for k in range(5)]
        elif j in js14: y2s7 = [0] * 5; y2s14 = [1] * 5                       # b4: free factor rides on [low = 14]
        else: y2s7 = [1] * 5; y2s14 = [xs14[k][1][j] for k in range(5)]         # single: free factor rides on [low = 7]
        u = [[a2[b] ^ lowval(p['y1'], y1s7, y1s14, b, l) for l in range(16)] for b in range(77)]
        v = [[p['a1'][b] ^ lowval(p['y2'], y2s7, y2s14, b, l) for l in range(16)] for b in range(77)]
        prods.append(dict(mask=p['mask'], u=u, v=v, kind='plane' if p['a2'] is not None else 'single'))
    for i, m in enumerate(tm):              # terminal product: (alpha(b) + [l=14]) (beta(b) + [l=7])
        u = [[(coef7[b] >> i & 1) ^ (l == 14) for l in range(16)] for b in range(77)]
        v = [[(coef14[b] >> i & 1) ^ (l == 7) for l in range(16)] for b in range(77)]
        prods.append(dict(mask=m, u=u, v=v, kind='terminal'))
    caches = []                             # mixed caches [l = c][b in class k], k = 1..4, with readout mask
    for c, cl, kap in ((7, cl7, kap7), (14, cl14, kap14)):
        kq = []                             # class constant = solved kappa + the products' own class constants y1(c,k) y2(c,k)
        for k in range(5):
            q = kap[k]
            for pr in prods:
                b0 = cl[k][0]
                if (pr['u'][b0][c] ^ pr['u'][b0][0]) & (pr['v'][b0][c] ^ pr['v'][b0][0]): q ^= pr['mask']
            kq.append(q)
        for k in range(1, 5): caches.append(dict(col=c, banks=sorted(cl[k]), readout=kq[k] ^ kq[0]))
    # ---- exact rebuild: all outputs, banks 0..75 x lows 1..15, bank 76 x lows 1..2 (mod bank-only and low-only functions) ----
    tg = {l: target_col(l) for l in range(1, 16)}
    val = [[0] * 16 for _ in range(77)]     # 24-bit word per (b, l)
    for pr in prods:
        for b in range(77):
            ub, vb = pr['u'][b], pr['v'][b]
            for l in range(16):
                if ub[l] & vb[l]: val[b][l] ^= pr['mask']
    for ca in caches:
        for b in ca['banks']: val[b][ca['col']] ^= ca['readout']
    bad = 0; cells = 0
    for b in range(77):
        for l in range(1, 16):
            if b == 76 and l > 2: continue
            cells += 1
            bad += (val[b][l] ^ val[b][0] ^ val[0][l] ^ val[0][0]) != tg[l][b]
    # factor form check: every factor = bank fn + low fn + sum of caches (interaction only on cols 7/14, constant on classes)
    nform = 0
    for pr in prods:
        for f in (pr['u'], pr['v']):
            for b in range(76):
                for l in range(16):
                    i = f[b][l] ^ f[b][0] ^ f[0][l] ^ f[0][0]
                    if i and l not in (7, 14): nform += 1
    kinds = {k: sum(1 for p in prods if p['kind'] == k) for k in ('plane', 'single', 'terminal')}
    total = 74 + len(caches) + len(prods)
    log(f'rebuild: {cells} (bank, low) cells x 24 outputs, mismatches {bad}; factor-form violations {nform}')
    log(f'classes col 7 {sorted(map(len, cl7), reverse=True)}, col 14 {sorted(map(len, cl14), reverse=True)}')
    log(f'products {len(prods)} {kinds}; mixed caches {len(caches)}; LOADER = 74 + {len(caches)} + {len(prods)} = {total} Toffolis')
    assert bad == 0 and nform == 0
    json.dump(dict(plan=plan_path, terminals=terms, seed=seed, total=total, kinds=kinds, cl7=cl7, cl14=cl14,
                   caches=caches, prods=[dict(mask=p['mask'], kind=p['kind'],
                       u=[sum(x << l for l, x in enumerate(r)) for r in p['u']], v=[sum(x << l for l, x in enumerate(r)) for r in p['v']]) for p in prods]),
              open(out, 'w'))
main()
