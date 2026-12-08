# Copyright 2026 James Barlow
# SPDX-License-Identifier: Apache-2.0
# Part of h8-loaders (QV2 chemistry loader rebuild). Written with AI assistance (Claude, Fable; Anthropic) under the owner's direction.
# H8 stage C (P, 25 Nov): turn a stage-B k2 plan into a loader IR (vqcc.loader_ir/0.2) for scripts/loader_emit.py.
# Features: QV2's own 74 k2 caches (verbatim), the plan's mixed caches, then the plan's products; every factor is
# expressed as an exact linear form over available columns by GF(2) solving on the 1,219 table addresses; the readout
# is solved against the real new words. Apache-2.0. Usage: python3 -I stageC_build.py PLAN.json IR_SRC_DIR OUT_IR_DIR
import json, sys, shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import loader_emit as LE
import loader_lift as LL
plan = json.load(open(sys.argv[1])); src, out = Path(sys.argv[2]), Path(sys.argv[3]); K = int(sys.argv[4]) if len(sys.argv) > 4 else 2
out.mkdir(parents=True, exist_ok=True)
N, A = LL.N, 1219
D = (1 << A) - 1                                     # table addresses
irs = {k: json.load(open(src / f'angle_k_{k}.ir.json')) for k in range(15)}
prev = [0] * 35
for k in range(K):
    _, prev = LE.ir_truth(irs[k], prev)
tt2, new2 = LE.ir_truth(irs[K], prev)                # QV2's k2: columns and the target new words
import os
if os.environ.get('H9_WORDS'):                       # H9: target words from a table (dead angle words re-chosen)
    import numpy as np
    def table_bits(Wt):
        out = []
        for q in range(35):
            v = 0
            for adr in range(A):
                if (int(Wt[adr, 5 * K + q // 7]) >> (q % 7)) & 1: v |= 1 << adr
            out.append(v)
        return out
    if os.environ.get('H9_CHECK_NPZ'):                # mapping check: the original table must reproduce the IR targets
        orig = table_bits(np.load(os.environ['H9_CHECK_NPZ'])['angle_words'])
        assert all(((orig[q] ^ new2[q]) & D) == 0 for q in range(35)), 'word-bit mapping mismatch'
    nb = table_bits(np.load(os.environ['H9_WORDS']))
    new2 = [(new2[q] & ~D) | nb[q] for q in range(35)]
    print('H9: target words from', os.environ['H9_WORDS'], 'changed bits', sum(bin((nb[q] ^ orig[q]) & D).count('1') for q in range(35)) if os.environ.get('H9_CHECK_NPZ') else '?')
ir = json.loads(json.dumps(irs[K]))
cols = ir['readout']['columns']
ncache = next(i for i, f in enumerate(ir['features']) if f['kind'] != 'cache')   # leading caches only (QV2's late mixed cache is dropped)
base = cols[:12 + 35 + ncache]                       # 1, x, o, QV2 caches
assert all(f['kind'] == 'cache' for f in ir['features'][:ncache])
basett = tt2[:len(base)]
unchanged = {f'o{w}_{b}' for w in range(5) for b in range(7) if ((prev[7 * w + b] ^ new2[7 * w + b]) & D) == 0}
avail = [i for i, c in enumerate(base) if not c.startswith('o') or c in unchanged]
print(f'available columns for factors: {len(avail)} (unchanged previous-word bits {len(unchanged)})')

class Solver:
    def __init__(self): self.piv = {}; self.names = []
    def add(self, name, vec):
        v, c = vec & D, 1 << len(self.names); self.names.append(name)
        while v:
            h = v.bit_length() - 1
            if h not in self.piv: self.piv[h] = (v, c); return
            pv, pc = self.piv[h]; v ^= pv; c ^= pc
    def solve(self, vec):
        v, c = vec & D, 0
        while v:
            h = v.bit_length() - 1
            if h not in self.piv: return None
            pv, pc = self.piv[h]; v ^= pv; c ^= pc
        return [self.names[i] for i in range(len(self.names)) if c >> i & 1]
S = Solver()
for i in avail: S.add(base[i], basett[i])
# XOR combinations of previous-word bits that the transition leaves invariant (same value forward and reverse)
dl = Solver()
for q in range(35): dl.add(q, prev[q] ^ new2[q])
inv = []
for q in range(35):
    v, c = (prev[q] ^ new2[q]) & D, 1 << q
    sp = Solver()
for c in range(1, 1):
    pass
# relations: combos c with sum c_q delta_q == 0 on D, by elimination with tracking
piv = {}
rels = []
for q in range(35):
    v, c = (prev[q] ^ new2[q]) & D, 1 << q
    while v:
        h = v.bit_length() - 1
        if h not in piv: piv[h] = (v, c); break
        pv, pc = piv[h]; v ^= pv; c ^= pc
    if v == 0: rels.append(c)
for c in rels:
    names = [f'o{q // 7}_{q % 7}' for q in range(35) if c >> q & 1]
    val = 0
    for q in range(35):
        if c >> q & 1: val ^= prev[q]
    S.add(' ^ '.join(names), val)
print(f'invariant previous-word combinations: {len(rels)}')
def tt_of(fn):                                       # fn(bank, low) -> bit, as a bitset over addresses
    v = 0
    for a in range(N):
        if fn(a >> 4, a & 15): v |= 1 << a
    return v
def form(names): return ' ^ '.join(names) if names else '0'
feats = ir['features'][:ncache]
newtt = {}
# mixed caches
for i, c in enumerate(plan['caches']):
    banks, col = set(c['banks']), c['col']
    u = tt_of(lambda b, l: l == col)
    fu = S.solve(u)
    for extra in (set(), {76}):          # bank 76 has no column 7/14 inside the table: free to fix the parity
        w = tt_of(lambda b, l: b in banks or b in extra); fw = S.solve(w)
        if fw is not None: break
    assert fu is not None and fw is not None, f'mixed cache {i} not expressible'
    name = f'm{i}'; t = u & w
    feats.append(dict(name=name, kind='cache', role='mixed cache', inputs=[form(fu), form(fw)], carrier=None))
    newtt[name] = t; S.add(name, t)
# products
for j, p in enumerate(plan['prods']):
    def fac(key):
        for flip in (0, 1):               # flip the factor on bank 76 (only lows 0..2 are in the table) for parity
            r = S.solve(tt_of(lambda b, l: (p[key][min(b, 76)] >> l & 1) ^ (flip if b >= 76 else 0)))
            if r is not None: return r
        return None
    fu, fv = fac('u'), fac('v')
    assert fu is not None and fv is not None, f'product {j} factor not expressible'
    name = f'p{j}'
    feats.append(dict(name=name, kind='product', role='product', inputs=[form(fu), form(fv)], carrier=None))
    # truth over the domain: evaluate the solved forms (exact on the table addresses)
# bank-only correction: with 68 high caches the bank functions available are a hyperplane V (annihilator mu, a set of
# banks). The plan's bank-only leftover may have a component outside V; one product of two bank functions in V whose
# product has odd mu-parity supplies it (fanned into the affected bits by the readout; no extra wire).
bankvec = lambda t: sum(((t >> (b * 16)) & 1) << b for b in range(77))
bnames = ['1'] + [base[i] for i in avail if base[i].startswith(('x4','x5','x6','x7','x8','x9','x10','h','c'))]
btt = {n: basett[base.index(n)] for n in bnames}
mu = None
P_ = {}
for n in bnames:
    r = bankvec(btt[n])
    for c, pr in list(P_.items()):
        if r >> c & 1: r ^= pr
    if r:
        c = r.bit_length() - 1
        for c2 in list(P_):
            if P_[c2] >> c & 1: P_[c2] ^= r
        P_[c] = r
free = [j for j in range(77) if j not in P_]
assert len(free) == 1, free
mu = 1 << free[0]
for c, pr in P_.items():
    if pr >> free[0] & 1: mu |= 1 << c
fix = None
for i, n1 in enumerate(bnames[1:]):
    for n2 in bnames[1 + i:]:
        if bin(bankvec(btt[n1] & btt[n2]) & mu).count('1') & 1: fix = (n1, n2); break
    if fix: break
assert fix, 'no odd-parity bank product found'
feats.append(dict(name='pfix', kind='product', role='product', inputs=[fix[0], fix[1]], carrier=None))
print(f'bank hyperplane annihilator: {bin(mu).count("1")} banks; correction product pfix = {fix[0]} & {fix[1]}')
newcols = base + [f['name'] for f in feats[ncache:]]
ir['features'] = feats
ir['readout']['columns'] = newcols
last = len(feats) - 1
for f in feats:
    if f['kind'] == 'cache': f['erased_after'] = last
ir['carriers'] = [c | {'erased_after': last} for c in ir.get('carriers', [])]
ir['readout']['rows'] = [dict(word=w, bit=b, terms=[0]) for w in range(5) for b in range(7)]
# readout: solve each new bit over all columns (o bits allowed), using the IR's own truth tables
tt, _ = LE.ir_truth(ir, prev)
R = Solver()
for i, c in enumerate(newcols): R.add(i, tt[i])
CARE = [D] * 35                                      # H9: dead (address, word) cells of loader K are don't-cares
if os.environ.get('H9_DEAD'):
    import numpy as np
    DM = np.load(os.environ['H9_DEAD'])
    for q in range(35):
        CARE[q] = D & ~sum(1 << adr for adr in range(A) if DM[adr, 5 * K + q // 7])
class MSolver(Solver):
    def __init__(self, mask): super().__init__(); self.mask = mask
    def add(self, name, vec):
        v, c = vec & self.mask, 1 << len(self.names); self.names.append(name)
        while v:
            h = v.bit_length() - 1
            if h not in self.piv: self.piv[h] = (v, c); return
            pv, pc = self.piv[h]; v ^= pv; c ^= pc
    def solve(self, vec):
        v, c = vec & self.mask, 0
        while v:
            h = v.bit_length() - 1
            if h not in self.piv: return None
            pv, pc = self.piv[h]; v ^= pv; c ^= pc
        return [self.names[i] for i in range(len(self.names)) if c >> i & 1]
MS = {}
for m in set(CARE):
    if m != D:
        MS[m] = MSolver(m)
        for i, c in enumerate(newcols): MS[m].add(i, tt[i])
rows = []; bad_bits = []
for q in range(35):
    sol = (MS[CARE[q]] if CARE[q] != D else R).solve(new2[q])
    if sol is None:
        v = new2[q] & D
        while v:
            h = v.bit_length() - 1
            if h not in R.piv: break
            pv, pc = R.piv[h]; v ^= pv
        # residual after reduction: describe it
        cells = [(a >> 4, a & 15) for a in range(A) if v >> a & 1]
        banks = sorted({b for b, l in cells}); lows = sorted({l for b, l in cells})
        print(f'readout bit {q}: residual on {len(cells)} addresses; banks {banks[:20]}{"..." if len(banks) > 20 else ""} lows {lows}')
        bad_bits = bad_bits + [q] if 'bad_bits' in dir() else [q]
        continue
    rows.append(dict(word=q // 7, bit=q % 7, terms=sorted(sol)))
if bad_bits: raise SystemExit(f'readout not in span for bits {bad_bits}')
ir['readout']['rows'] = rows
_, check = LE.ir_truth(ir, prev)
assert all(((check[q] ^ new2[q]) & CARE[q]) == 0 for q in range(35)), 'readout mismatch'
if os.environ.get('H9_WORDS_OUT'):                   # the loader's actual words (dead cells take whatever it writes)
    import numpy as np
    Wt = np.load(os.environ['H9_WORDS']).copy() if os.environ.get('H9_WORDS') else None
    for adr in range(A):
        for w in range(5):
            Wt[adr, 5 * K + w] = sum(((check[7 * w + b] >> adr) & 1) << b for b in range(7))
    np.save(os.environ['H9_WORDS_OUT'], Wt)
    print('H9: wrote actual words to', os.environ['H9_WORDS_OUT'])
ir['tool'] = 'H8 stageC_build (P, 25 Nov) from ' + sys.argv[1]
for k in range(15):
    if k != K: shutil.copy(src / f'angle_k_{k}.ir.json', out / f'angle_k_{k}.ir.json')
(out / f'angle_k_{K}.ir.json').write_text(json.dumps(ir))
nm = sum(1 for f in feats if f['role'] == 'mixed cache'); npd = sum(1 for f in feats if f['kind'] == 'product')
print(f'k{K} IR: {ncache} caches + {nm} mixed + {npd} products = {len(feats)} ANDs; readout exact on {A} addresses -> {out}')
