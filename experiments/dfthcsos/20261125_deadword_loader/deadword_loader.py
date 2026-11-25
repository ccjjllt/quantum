"""Dead-word-aware chemistry loader compiler (gp17/goodpjw v18 architecture).

A loader for batch k XORs D(a) = words_k(a) xor words_{k-1}(a) (35 bits) into the word
registers, for the 1,219 addresses a.  Address = bank (bits 4-10, 77 banks) + low (bits
0-3).  Each loader is: 99/100 linear features (1, 11 address bits, 5 low-quad products,
68 bank ANDs, 6 low ANDs, 8/9 mixed caches) + word products (u.v) xored into an output
mask (1 Toffoli each) + a linear readout; caches are HMR-uncomputed, Q <= 128.

This module decodes the v18 plans (shipped in v18_pack.txt), and for an arbitrary
angle_words table + dead mask:
  * emits the loader gate list (build_loader),
  * checks exactness on the ACTIVE (non-dead) word bits only (dead bits are free),
  * reports T (caches + products).

Dead-word semantics: a word (address a, stage k, slot j) is dead when its rotation angle
multiplies a zero amplitude (AMP[a, 5k+j] < 1e-9).  Its loaded value is chemically
irrelevant, so the loader only has to be exact where the word is alive.
"""
import base64, hashlib, zlib
import numpy as np

NV = 1219
OUTS = [o for o in range(35) if o % 7 != 6]
ADDR = np.arange(NV); BANK, LOW = ADDR >> 4, ADDR & 15
LOW_ANDS = [((2,), 3), ((0, 1), 2), ((0, 1), 3), ((0, 2), 3), ((1, 2), 3), ((0, 1, 2), 3)]
QUADS = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3)]
fun = lambda f: int.from_bytes(np.packbits(np.asarray(f, bool), bitorder='little').tobytes(), 'little')
ALL = fun(np.ones(NV, bool))

KS18 = [[2,132,16,7,14],[3,130,0,7,14],[4,131,0,3,7],[6,131,0,4,11],[8,124,0,11,4],
        [9,130,0,13,7],[10,131,0,7,6],[12,130,0,6,8],[13,125,0,11,3],[14,125,0,6,9]]
BS18 = [[5,21000],[7,20921],[11,21078]]


def load_plans(pack_path):
    """Decode the v18 PACK into {k: plan}. Window plans (k=5,7,11) are opaque bytes."""
    pack = open(pack_path).read().replace('\n', '')
    blob = base64.b85decode(pack)
    assert hashlib.sha256(blob).hexdigest() == \
        '0d596bc324ddcd789328536ba5763cdc6ca2dfc6cf78d4da594823855c0db4d7'
    pos = 0
    def take(shape):
        nonlocal pos
        n = int(np.prod(shape)); a = np.frombuffer(blob[pos:pos+n], np.uint8).reshape(shape)
        pos += n; return a
    plans = {}
    for k, nP, early, c1, c2 in KS18:
        nf, nm = (100, 9) if early else (99, 8)
        plans[k] = dict(early=early, cols=(c1, c2), ands=take((68, 6)),
                        B=np.unpackbits(take((nm, 10)), axis=1)[:, :77],
                        U=np.unpackbits(take((nP, 13)), axis=1)[:, :nf],
                        V=np.unpackbits(take((nP, 13)), axis=1)[:, :nf],
                        M=np.unpackbits(take((nP, 4)), axis=1)[:, :30],
                        R=np.unpackbits(take((30, 13)), axis=1)[:, :nf])
    for k, n in BS18:
        plans[k] = zlib.decompress(bytes(take((n,))))
    assert pos == len(blob)
    return plans


def dead_mask(angle_words, tree_edges):
    """(1219,75) bool: True where the rotation angle acts on a zero amplitude."""
    w = np.asarray(angle_words, np.int64); te = np.asarray(tree_edges, np.int64)
    amp = np.zeros((NV, 75), float); vec = np.zeros((NV, 76), float); vec[:, 0] = 1.0
    for r, (p, c) in enumerate(te):
        amp[:, r] = np.abs(vec[:, p])
        th = np.pi * w[:, r] / 64
        pv, cv = vec[:, p].copy(), vec[:, c].copy()
        vec[:, p] = np.cos(th) * pv - np.sin(th) * cv
        vec[:, c] = np.sin(th) * pv + np.cos(th) * cv
    return amp < 1e-9


def features(P):
    F = [ALL] + [fun((ADDR >> i) & 1) for i in range(11)]
    for (x, y) in QUADS:
        F.append(fun(((LOW >> x) & 1) & ((LOW >> y) & 1)))
    gens = [sum(((x >> i) & 1) << x for x in range(77)) for i in range(7)]
    up = lambda b: fun(np.array([(b >> i) & 1 for i in range(77)], bool)[BANK])
    def pair(row):
        u = v = 0
        for i in row[:3]: u ^= gens[i] if i < 255 else 0
        for i in row[3:]: v ^= gens[i] if i < 255 else 0
        return u, v
    for row in P['ands'][:68]:
        u, v = pair(row); gens.append(u & v); F.append(up(u) & up(v))
    for s, t in LOW_ANDS:
        u = ALL
        for x in s: u &= fun((LOW >> x) & 1)
        F.append(u & fun((LOW >> t) & 1))
    nm = P['B'].shape[0]; need = 9 if P['early'] > 0 else 8; c1, c2 = P['cols']
    for g in range(nm):
        F.append(fun(LOW == (c1 if g < need - 4 else c2)) &
                 up(int(sum(int(P['B'][g][i]) << i for i in range(77)))))
    return F


def par(F, bits):
    v = 0
    for i in np.nonzero(bits)[0]: v ^= F[int(i)]
    return v


def plan_delta(P):
    """The 30 delta columns (1219-bit ints) the plan writes, indexed by output slot."""
    F = features(P); nf = len(F)
    Pf = [par(F, P['U'][p]) & par(F, P['V'][p]) for p in range(P['U'].shape[0])]
    out = []
    for i in range(30):
        t = 0
        for j in np.nonzero(P['R'][i])[0]: t ^= F[int(j)]
        for p in range(len(Pf)):
            if P['M'][p][i]: t ^= Pf[p]
        out.append(t)
    return out


def _bits_int(col):
    return fun(np.asarray(col, bool))


def check_loader(plan, k, words, dead):
    """Exact check on active word bits.  Returns T, active-exact flag, bad count."""
    d = plan_delta(plan)
    bad = 0; active = 0
    for i, o in enumerate(OUTS):
        j = o // 7; b = o % 7
        prev = np.zeros(NV, np.uint8) if k == 0 else ((words[:, 5*(k-1)+j] >> b) & 1).astype(np.uint8)
        target = _bits_int(((words[:, 5*k+j] >> b) & 1).astype(bool))
        got = d[i] ^ _bits_int(prev.astype(bool))
        act = fun(~dead[:, 5*k+j])          # output word alive
        diff = (got ^ target) & act
        bad += bin(diff).count('1'); active += bin(act).count('1')
    T = (len(features(plan)) - 17) + plan['U'].shape[0]
    return dict(k=int(k), T=int(T), active_exact=(bad == 0), bad_active=int(bad),
                active_bits=int(active))


def compile_deadword_loaders(angle_words, dmask, pack_path='v18_pack.txt'):
    """Compile/check every shipped loader for an arbitrary table + dead mask.

    Returns {k: check_loader(...)} for the 10 interior plans (k=5,7,11 are opaque
    window programs and need the offline search; k=0,1 are the public class-A circuits).
    """
    plans = load_plans(pack_path)
    words = np.asarray(angle_words, np.int64); dm = np.asarray(dmask, bool)
    res = {}
    for k, P in plans.items():
        if isinstance(P, bytes):
            res[k] = dict(k=int(k), T=None, note='window program; offline search')
            continue
        res[k] = check_loader(P, k, words, dm)
    return res


# ---------------- gate emitter (v18 builder) ----------------
class Lin:
    def __init__(self):
        self.b = {}; self.add(fun(np.ones(NV, bool)), frozenset(['1']))
    def red(self, v, c):
        while v:
            t = v.bit_length() - 1
            if t not in self.b: return v, c
            pv, pc = self.b[t]; v ^= pv; c = c ^ pc
        return 0, c
    def add(self, v, c):
        v, c = self.red(v, c)
        if v: self.b[v.bit_length() - 1] = (v, c)
    def expr(self, v):
        r, c = self.red(v, frozenset()); assert r == 0
        return c - {'1'}, '1' in c


def _controls(su, cu, sv, cv):
    for qa in sorted(su):
        inA = qa in sv; s2 = (sv ^ su) if inA else sv; cand = [q for q in s2 if q != qa]
        if cand: break
    qb = min(cand)
    pre = [('CX', q, qa) for q in sorted(su) if q != qa] + ([('X', qa)] if cu else [])
    pre += [('CX', q, qb) for q in sorted(s2) if q not in (qb, qa)] + ([('CX', qa, qb)] if inA else [])
    return pre + ([('X', qb)] if cv ^ (cu if inA else False) else []), qa, qb


def build_loader(P, sel, wq, anc0=46):
    """Emit the v18-style gate list for a decoded plan (Q<=128)."""
    inv = lambda s: s[::-1]; swap = P['early'] > 0; nb, nmix = (66, 9) if swap else (68, 8)
    ops, names, recs, L = [], ['1'], [], Lin(); free = iter(range(anc0, 128))
    def track(q, f): names.append(q); L.add(f, frozenset([q]))
    for i, q in enumerate(sel): track(q, fun((ADDR >> i) & 1))
    for j, (x, y) in enumerate(QUADS):
        ops.append(('CX', wq[7*j+5], wq[7*j+6])); track(wq[7*j+6], fun((LOW >> x) & 1 & (LOW >> y) & 1))
    def compute(u, v, q=None):
        pre, qa, qb = _controls(*L.expr(u), *L.expr(v)); q = next(free) if q is None else q
        ops.extend(pre + [('CCX', qa, qb, q)] + inv(pre)); return q, pre, qa, qb
    def uncompute(q, pre, qa, qb): ops.extend(pre + [('HMR', q), ('CZ', qa, qb)] + inv(pre))
    def cache(u, v): recs.append(compute(u, v)); track(recs[-1][0], u & v)
    gens = [sum(((x >> i) & 1) << x for x in range(77)) for i in range(7)]
    up = lambda b: fun(np.array([(b >> i) & 1 for i in range(77)], bool)[BANK])
    def pair(row):
        u = v = 0
        for i in row[:3]: u ^= gens[i] if i < 255 else 0
        for i in row[3:]: v ^= gens[i] if i < 255 else 0
        return u, v
    for row in P['ands'][:nb]:
        u, v = pair(row); gens.append(u & v); cache(up(u), up(v))
    if swap:
        (u1, v1), (u3, v3) = pair(P['ands'][66]), pair(P['ands'][67])
        e1 = compute(up(u1), up(v1)); names += [e1[0], e1[0]]; i1, i3 = len(names)-2, len(names)-1
    lb = [fun((LOW >> i) & 1) for i in range(4)]
    for s, t in LOW_ANDS:
        u = fun(np.ones(NV, bool))
        for x in s: u &= lb[x]
        cache(u, lb[t])
    for g in range(nmix):
        recs.append(compute(fun(LOW == P['cols'][0 if g < nmix-4 else 1]), fun(P['B'][g][BANK])))
        names.append(recs[-1][0])
    sup = lambda bits, skip=(): (frozenset(names[i] for i in np.nonzero(bits)[0] if i and i not in skip), bool(bits[0]))
    def product(u, v, m):
        pre, qa, qb = _controls(*sup(u), *sup(v)); tg = [wq[OUTS[i]] for i in np.nonzero(m)[0]]
        fan = [('CX', tg[0], q) for q in tg[1:]]
        ops.extend(pre + fan + [('CCX', qa, qb, tg[0])] + inv(fan) + inv(pre))
    prods = list(zip(P['U'], P['V'], P['M']))
    for p in prods[:P['early']]: product(*p)
    if swap:
        ops.extend([('CX', e1[0], wq[o]) for i, o in enumerate(OUTS) if P['R'][i][i1]])
        uncompute(*e1); e3 = compute(up(u3), up(v3), e1[0])
    for p in prods[P['early']:]: product(*p)
    for i, o in enumerate(OUTS):
        s, c = sup(P['R'][i], (i1,) if swap else ())
        ops += [('CX', q, wq[o]) for q in sorted(s)] + ([('X', wq[o])] if c else [])
    for n, r in enumerate(reversed(recs)):
        if swap and n == nmix + 6: uncompute(*e3)
        uncompute(*r)
    ops += [('CX', wq[7*j+5], wq[7*j+6]) for j in reversed(range(5))]
    out = []
    for t in ops:
        if out and out[-1] == t and t[0] in ('CX', 'X'): out.pop()
        else: out.append(t)
    return out
