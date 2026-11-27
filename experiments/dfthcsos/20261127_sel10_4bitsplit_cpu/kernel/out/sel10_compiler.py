"""sel=10 (9,105,46) variant of the billedenfield/vqcc "4-bit-split all-helper" loader compiler.

Same algebra as `dfthcsos_source/compiler/{parity_recover,transport_cuts,gauge_plan_fit,
extract_matching,helper_coordinates,low_helper_cache,emit_plan}.py` and the block-cut planner in
`dfthcsos_source/research/scripts/planner.py`, with the address geometry generalised from
77 banks x 16 (1232 rows, 7 high bits) to 64 banks x 16 (1024 rows, 6 high bits) and a 10-qubit
selection register.  Nothing else changes: 15 low monomials of the 4 low address bits, 5 blocks of
3 low coordinates, forced relations REL_LSB/REL_P1, NOUT=35 output bits, matching over GF(2^8).

Call `install(compiler_dir)` first to put the shipped compiler modules on sys.path.
"""
import itertools
import random
import numpy as np

B = 64                 # banks (high addresses)
NB = 6                 # high bits
NOUT = 35
NDIM = 15 * NOUT       # 525
SEL = 10               # selection qubits
REAL_ROWS = 1021

_pc = None


def install(compiler_dir):
    """Import the shipped compiler primitives from `compiler_dir`."""
    global _pc
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(compiler_dir)))
    import parity_recover as pr
    import transport_cuts as tc
    import extract_matching as em
    import helper_coordinates as hc
    import low_helper_cache as lc
    _pc = dict(
        basis=pr.basis, nullspace=pr.nullspace, reduce=pr.reduce, outer=pr.outer,
        candidates=pr.candidates, alternating_field=pr.alternating_field, gf_rank=pr.gf_rank,
        local=tc.local, complete_forced=tc.complete_forced, rref=tc.rref,
        coordinate_basis=tc.coordinate_basis, coordinates=tc.coordinates,
        matching=em.matching, bitinds=em.bitinds,
        separate=hc.separate, low_synthesize=lc.synthesize,
    )
    return _pc


# ---------------------------------------------------------------- words / target

def complete_words(words, banks=B):
    """ANF-complete a (<= banks*16, 75) 7-bit word table to (banks*16, 75).

    Rows beyond the real table in the last bank are filled by the ANF of the real rows (the same
    completion rule as the shipped `planner.complete_words`), and the off-domain part of the last
    bank is zeroed (the `f[76,4:] = 0` rule) so a plan can be padded afterwards.
    """
    words = np.asarray(words, dtype=np.uint8)
    real = len(words)
    a = np.zeros((banks * 16, 75), dtype=np.uint8)
    a[:real] = words
    f = a.reshape(banks, 16, 75).copy()
    for b in range(4):
        for l in range(16):
            if l & (1 << b):
                f[:, l] ^= f[:, l ^ (1 << b)]
    for b in range(NB):
        for h in range(banks):
            if h & (1 << b):
                f[h] ^= f[h ^ (1 << b)]
    last, keep = divmod(real, 16)
    f[last, keep:] = 0
    for b in range(NB):
        for h in range(banks):
            if h & (1 << b):
                f[h] ^= f[h ^ (1 << b)]
    for b in range(4):
        for l in range(16):
            if l & (1 << b):
                f[:, l] ^= f[:, l ^ (1 << b)]
    assert np.array_equal(a[:real], words)
    return a


def delta_target(words, k, banks=B):
    """525-bit tensor per high bank: ANF coefficient of each of the 5x7 output bits per low monomial."""
    n = len(words)
    d = np.asarray(words[:, 5 * k:5 * k + 5], dtype=np.int64).copy()
    if k:
        d ^= np.asarray(words[:, 5 * k - 5:5 * k], dtype=np.int64)
    packed = np.zeros(banks * 16, dtype=np.uint64)
    for j in range(5):
        packed[:n] |= (d[:, j].astype(np.uint64) & 127) << (7 * j)
    f = packed.reshape(banks, 16).copy()
    for b in range(4):
        for l in range(16):
            if l & (1 << b):
                f[:, l] ^= f[:, l ^ (1 << b)]
    for b in range(NB):
        for h in range(banks):
            if h & (1 << b):
                f[h] ^= f[h ^ (1 << b)]
    return [sum(int(f[h, l]) << ((l - 1) * NOUT) for l in range(1, 16)) for h in range(banks)]


# ---------------------------------------------------------------- block-cut planner

REL_LSB = [1 << (7 * z) for z in range(5)]
REL_P1 = sum(1 << (7 * z + 1) for z in range(5))


def forced_cuts(part, rels):
    return [g << (NOUT * j) for j, m in enumerate(part) if (m + 1) & m for g in rels]


def coord_relations(target, m, hmax):
    sl = [(x >> (NOUT * m)) & ((1 << NOUT) - 1) for x in target[1:hmax]]
    return _pc['nullspace'](sl, NOUT)


class BlockPlan:
    def __init__(self, target, parts, rels, per_coord=True, hmax=B, windows=None):
        basis, nullspace, reduce = _pc['basis'], _pc['nullspace'], _pc['reduce']
        self.target = target
        self.parts = parts
        self.windows = windows
        self.hmax = hmax
        self.F, self.Q, self.full = [], [], []
        for part in parts:
            loc = [_pc['local'](x, part) for x in target[1:hmax]]
            full = nullspace(loc, len(part) * NOUT)
            F = forced_cuts(part, rels)
            if per_coord:
                for j, m in enumerate(part):
                    F += [g << (NOUT * j) for g in coord_relations(target, m, hmax)]
            fb = basis(full)
            for f in F:
                assert reduce(f, fb) == 0, 'forced cut is not an annihilator'
            F = list(basis(F).values())
            Q = _pc['complete_forced'](full, F)
            self.F.append(F)
            self.Q.append(Q)
            self.full.append(full)

    def _state(self, cuts):
        st = {'parts': self.parts, 'cuts': cuts}
        if self.windows:
            st['windows'] = self.windows
        return st

    def check(self, cuts, rng, repeats=1):
        pairs, _ = _pc['candidates'](self._state(cuts))
        dim = NDIM - sum(len(c) for c in cuts)
        span = len(_pc['basis']([x for p in pairs for x in p[:2]]))
        if span < dim:
            return dim, span, 0
        r = max(_pc['gf_rank'](_pc['alternating_field'](pairs, rng)) for _ in range(repeats))
        return dim, span, r


def top_down(bp, seed=3, trials=40, time_limit=200, verbose=True):
    import time
    rng = random.Random(seed)
    t0 = time.time()
    R = [list(q) for q in bp.Q]

    def cuts_of(Rs):
        return [list(bp.F[i]) + list(Rs[i]) for i in range(len(Rs))]

    def span_dim(Rs):
        cs = cuts_of(Rs)
        pairs, _ = _pc['candidates'](bp._state(cs))
        d = NDIM - sum(len(c) for c in cs)
        return len(_pc['basis']([x for p in pairs for x in p[:2]])), d, pairs

    def hyper(Ri):
        y = rng.getrandbits(len(Ri))
        if y == 0:
            y = 1
        p = (y & -y).bit_length() - 1
        return [Ri[i] ^ (Ri[p] if (y >> i) & 1 else 0) for i in range(len(Ri)) if i != p]

    sp, d, pairs = span_dim(R)
    while time.time() - t0 < time_limit:
        if sp == d:
            r = _pc['gf_rank'](_pc['alternating_field'](pairs, rng))
            if r >= 2 * (d // 2) and d % 2 == 0:
                if verbose:
                    print(f'   top-down feasible: sum c {NDIM - d} products {d // 2} '
                          f'({time.time() - t0:.0f}s)', flush=True)
                break
        best = None
        for _ in range(trials):
            i = rng.randrange(len(R))
            if not R[i]:
                continue
            Rn = [list(x) for x in R]
            Rn[i] = hyper(R[i])
            s2, d2, p2 = span_dim(Rn)
            score = s2 - d2
            if best is None or score > best[0]:
                best = (score, Rn, s2, d2, p2)
        if best is None:
            return None
        _, R, sp, d, pairs = best
        if verbose:
            print(f'   drop: sum c {NDIM - d} span {sp} dim {d} ({time.time() - t0:.0f}s)', flush=True)
    cs = cuts_of(R)
    d = NDIM - sum(len(c) for c in cs)
    # Accept only a *feasible* state: on timeout the greedy may still be short of span == dim.
    if d % 2 == 0:
        s2, d2, p2 = span_dim(R)
        if s2 == d2 and _pc['gf_rank'](_pc['alternating_field'](p2, rng)) >= d2:
            return cs
    for _ in range(80):
        i = rng.randrange(len(R))
        if not R[i]:
            continue
        Rn = [list(x) for x in R]
        Rn[i] = hyper(R[i])
        c2 = cuts_of(Rn)
        d2, s2, r2 = bp.check(c2, rng)
        if s2 == d2 and r2 >= d2 and d2 % 2 == 0:
            return c2
    return None


def greedy_add(bp, seed=1, time_limit=150, extra_random=40, verbose=False):
    """Feasible-by-construction search: start from the forced cuts and add annihilators while the
    pairing stays perfect (the planner's `greedy`, used as a fallback when top_down stalls)."""
    import time
    rng = random.Random(seed)
    cuts = [list(c) for c in bp.F]
    d, sp, r = bp.check(cuts, rng)
    if sp < d or r < 2 * (d // 2):
        return None
    best = [list(c) for c in cuts] if d % 2 == 0 else None
    order = [(i, q) for i, Q in enumerate(bp.Q) for q in Q]
    rng.shuffle(order)
    t0 = time.time()

    def try_add(i, q):
        b = _pc['basis'](cuts[i])
        if _pc['reduce'](q, b) == 0:
            return False
        cuts[i].append(q)
        d2, s2, r2 = bp.check(cuts, rng)
        if s2 == d2 and r2 >= 2 * (d2 // 2):
            return True
        cuts[i].pop()
        return False

    for i, q in order:
        if time.time() - t0 > time_limit:
            break
        if try_add(i, q):
            d = NDIM - sum(len(c) for c in cuts)
            if d % 2 == 0:
                best = [list(c) for c in cuts]
                if verbose:
                    print('   + greedy sum c %d products %d (%.0fs)' % (NDIM - d, d // 2,
                                                                       time.time() - t0), flush=True)
    for _ in range(extra_random):
        if time.time() - t0 > time_limit:
            break
        i = rng.randrange(len(bp.Q))
        q = 0
        for v in bp.Q[i]:
            if rng.getrandbits(1):
                q ^= v
        if q and try_add(i, q):
            d = NDIM - sum(len(c) for c in cuts)
            if d % 2 == 0:
                best = [list(c) for c in cuts]
    return best


def screen_parts(target, n=40, keep=3, seed=11, hmax=B, rels=None):
    """Sample 5 blocks of 3 low monomials (LIN kept in distinct blocks) and rank by max cut dim."""
    LIN = [0, 1, 3, 7]
    NL = [i for i in range(15) if i not in LIN]
    rng = random.Random(seed)
    if rels is None:
        rels = REL_LSB + [REL_P1]
    res = []
    for _ in range(n):
        nl = NL[:]
        rng.shuffle(nl)
        pts = [[LIN[i], nl[2 * i], nl[2 * i + 1]] for i in range(4)] + [nl[8:11]]
        bp = BlockPlan(target, pts, rels, per_coord=True, hmax=hmax)
        cuts = sum(len(_pc['basis'](list(bp.F[i]) + list(bp.Q[i]))) for i in range(len(pts)))
        res.append((cuts, pts))
    res.sort(key=lambda x: -x[0])
    return [r[1] for r in res[:keep]]


# ---------------------------------------------------------------- emitter

def emit(state, words, out_path, banks=B, coded=True):
    """Deterministic emitter; mirrors emit_plan.emit with 64 banks / 6 high bits / 10 selection qubits.

    `coded=True` reproduces the shipped 6-AND low helper cache (it needs the parity code: bit 6 of
    the five batch-0 words separable low x high and identical across batches, bits 0-1 low-affine).
    `coded=False` compiles an arbitrary word table with an 11-AND monomial tree for the 15 low
    coordinates and no helper injection.
    """
    outer, basis = _pc['outer'], _pc['basis']
    W = complete_words(words, banks)
    k = state['k']
    if 'explicit_products' in state:
        spec = state['explicit_products']
        D = []
        for p in spec:
            D.append(outer(p['l1'], p['out']))
            if p['l2']:
                D.append(outer(p['l2'], p['out']))
        assert len(basis(D)) == len(D), 'Explicit product columns are dependent'
        cert = state.get('explicit_certificate', {})
    else:
        pairs, cert = _pc['matching'](state)
        spec = [{'l1': int(p[2]), 'l2': int(p[3]), 'out': int(p[4])} for p in pairs]
        D = [x for p in pairs for x in p[:2]]
    co = _pc['coordinate_basis'](D)
    target = delta_target(W, k, banks)
    hs = [0] * len(D)
    for h in range(1, banks):
        x = _pc['coordinates'](target[h], co)
        for i in _pc['bitinds'](x):
            hs[i] |= 1 << h
    ps = []
    position = 0
    for p in spec:
        h2 = hs[position]
        position += 1
        h1 = hs[position] if p['l2'] else 0
        if p['l2']:
            position += 1
        if h1 or h2:
            ps.append(dict(p, h1=h1, h2=h2))

    helper_table = ((W[:, :5] >> 7) ^ (W[:, :5] >> 6)) & 1
    prev = W[:, 5 * k - 5:5 * k] if k else np.zeros((len(W), 5), np.uint8)
    cur = W[:, 5 * k:5 * k + 5]
    if coded:
        helper, high_helper = _pc['separate'](helper_table)
        for j in range(5):
            assert np.array_equal(((prev[:, j] >> 7) ^ (prev[:, j] >> 6)) & 1, helper_table[:, j])
            assert np.array_equal(((cur[:, j] >> 7) ^ (cur[:, j] >> 6)) & 1, helper_table[:, j])
    else:
        helper = high_helper = None

    wordw = 8 if coded else 7
    lines = []
    for q in range(SEL):
        lines.append(f'APPEND_TO_REGISTER q{q} r0')
    lines.append('REGISTER r0 "selection"')
    for j in range(5):
        for b in range(wordw):
            lines.append(f'APPEND_TO_REGISTER q{SEL + wordw * j + b} r{j + 1}')
        lines.append(f'REGISTER r{j + 1} "word_{j}"')
    if coded:
        for j in range(5):
            lines.append(f'CX q{SEL + wordw - 2 + wordw * j} q{SEL + wordw - 1 + wordw * j}')

    hi = {1 << b: 4 + b for b in range(NB)}
    lo = {1 << b: b for b in range(4)}
    pure_helpers = coded
    if coded:
        for j in range(5):
            ms = [m for m in range(1, 16)
                  if np.array_equal(helper[:, j], ((np.arange(16) & m) == m).astype(int))]
            if len(ms) != 1:
                pure_helpers = False
            else:
                lo[ms[0]] = SEL + wordw - 1 + wordw * j

    nextq = SEL + wordw * 5
    computes = []
    for h in range(1, banks):
        if h in hi:
            continue
        bit = 1 << (h.bit_length() - 1)
        x = hi[h ^ bit]
        y = hi[bit]
        z = nextq
        nextq += 1
        hi[h] = z
        lines += [f'R q{z}', f'CCX q{x} q{y} q{z}']
        computes.append((x, y, z))
    high_cache = len(computes)
    if coded:
        high_helper_ops = [f'CX q{hi[h]} q{SEL + wordw - 1 + wordw * j}'
                           for h in range(1, len(high_helper)) for j in range(5) if high_helper[h, j]]
    else:
        high_helper_ops = []
    lines += high_helper_ops
    if pure_helpers:
        for l in range(1, 16):
            if l in lo:
                continue
            bit = 1 << (l.bit_length() - 1)
            x = lo[l ^ bit]
            y = lo[bit]
            z = nextq
            nextq += 1
            lo[l] = z
            lines += [f'R q{z}', f'CCX q{x} q{y} q{z}']
            computes.append((x, y, z))
        low_representations = {m: (1 << q, 0) for m, q in lo.items()}
    elif coded:
        low_computes, low_representations, nextq = _pc['low_synthesize'](helper, nextq)
        for x, y, z in low_computes:
            lines += [f'R q{z}', f'CCX q{x} q{y} q{z}']
            computes.append((x, y, z))
    else:
        # 11-AND monomial tree for the 15 low coordinates of the four low address qubits.
        for l in range(1, 16):
            if l in lo:
                continue
            bit = 1 << (l.bit_length() - 1)
            x = lo[l ^ bit]
            y = lo[bit]
            z = nextq
            nextq += 1
            lo[l] = z
            lines += [f'R q{z}', f'CCX q{x} q{y} q{z}']
            computes.append((x, y, z))
        low_representations = {m: (1 << q, 0) for m, q in lo.items()}
    low_cache = len(computes) - high_cache
    assert nextq <= 128

    def fanout(mask):
        return [SEL + wordw * (i // 7) + i % 7 for i in _pc['bitinds'](mask)]

    def physical(l, h):
        mask = 0
        constant = 0
        for i in _pc['bitinds'](l):
            low_mask, low_constant = low_representations[i + 1]
            mask ^= low_mask
            constant ^= low_constant
        for i in _pc['bitinds'](h):
            mask ^= 1 << hi[i]
        return mask, constant

    for p in ps:
        a, ac = physical(p['l1'], p['h1'])
        b, bc = physical(p['l2'], p['h2'])
        ap = (a & -a).bit_length() - 1
        ops1 = [f'CX q{i} q{ap}' for i in _pc['bitinds'](a ^ (1 << ap))]
        if ac:
            ops1.append(f'X q{ap}')
        if (b >> ap) & 1:
            b ^= a ^ (1 << ap)
            bc ^= ac
        bpv = ((b & ~(1 << ap)) & -(b & ~(1 << ap))).bit_length() - 1
        assert bpv >= 0
        ops2 = [f'CX q{i} q{bpv}' for i in _pc['bitinds'](b ^ (1 << bpv))]
        if bc:
            ops2.append(f'X q{bpv}')
        outputs = fanout(p['out'])
        z = outputs[0]
        fan = [f'CX q{z} q{i}' for i in outputs[1:]]
        lines += ops1 + ops2 + fan + [f'CCX q{ap} q{bpv} q{z}'] + list(reversed(fan)) \
            + list(reversed(ops2)) + list(reversed(ops1))

    addr = np.arange(banks * 16)
    low = addr % 16
    high = addr // 16
    delta = prev ^ cur
    corr = np.zeros(banks * 16, dtype=np.uint64)
    for j in range(5):
        corr |= (delta[:, j].astype(np.uint64) & 127) << (7 * j)
    for p in ps:
        a = np.zeros(banks * 16, dtype=np.uint8)
        b = a.copy()
        for i in _pc['bitinds'](p['l1']):
            a ^= ((low & (i + 1)) == i + 1)
        for i in _pc['bitinds'](p['l2']):
            b ^= ((low & (i + 1)) == i + 1)
        for i in _pc['bitinds'](p['h1']):
            a ^= ((high & i) == i)
        for i in _pc['bitinds'](p['h2']):
            b ^= ((high & i) == i)
        corr ^= (a & b).astype(np.uint64) * np.uint64(p['out'])
    c = corr.reshape(banks, 16)
    ch = c[:, 0]
    cl = c[0] ^ c[0, 0]
    assert np.array_equal(c, ch[:, None] ^ cl[None, :]), 'Product tensor mismatch'

    def mobius(v):
        v = v.copy()
        for b in range((len(v) - 1).bit_length()):
            for m in range(len(v)):
                if m & (1 << b):
                    v[m] ^= v[m ^ (1 << b)]
        return v

    ah = mobius(ch)
    al = mobius(cl)
    for z in fanout(int(ah[0])):
        lines.append(f'X q{z}')
    for h in range(1, banks):
        for z in fanout(int(ah[h])):
            lines.append(f'CX q{hi[h]} q{z}')
    for l in range(1, 16):
        mask, constant = low_representations[l]
        for z in fanout(int(al[l])):
            if constant:
                lines.append(f'X q{z}')
            for q in _pc['bitinds'](mask):
                lines.append(f'CX q{q} q{z}')

    for x, y, z in reversed(computes[high_cache:]):
        lines += [f'HMR q{z} b0', f'CZ q{x} q{y} if b0']
    lines += list(reversed(high_helper_ops))
    for x, y, z in reversed(computes[:high_cache]):
        lines += [f'HMR q{z} b0', f'CZ q{x} q{y} if b0']
    for j in range(5):
        if coded:
            lines.append(f'CX q{SEL + wordw - 2 + wordw * j} q{SEL + wordw - 1 + wordw * j}')

    from pathlib import Path
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text('\n'.join(lines) + '\n')
    report = {'k': k, 'product_count': len(ps), 'high_cache': high_cache,
              'low_cache': low_cache, 'toffoli_count': len(ps) + len(computes),
              'num_qubits': nextq, 'instructions': len(lines),
              'sum_cuts': sum(len(c) for c in state['cuts']) if 'cuts' in state else None,
              'matching_certificate': cert, 'status': 'table check passed'}
    return report


def compile_one(W, k, outdir, parts=None, time_limit=90, seed=1, verbose=True, coded=False,
                rels=None, trials=12, hmax=B):
    """Search blocks/cuts, match products, emit one sel=10 loader. Returns the report."""
    from pathlib import Path
    Wc = complete_words(W)
    target = delta_target(Wc, k)
    if rels is None:
        rels = REL_LSB + [REL_P1] if coded else []
    cand = [parts] if parts else screen_parts(target, n=10, keep=2, seed=11 + k, hmax=hmax, rels=rels)
    best = None
    for attempt, pts in enumerate(cand):
        bp = BlockPlan(target, pts, rels, per_coord=True, hmax=hmax)
        tl = time_limit if attempt == 0 else 2 * time_limit
        c0 = None
        if k == 0:
            c0 = greedy_add(bp, seed=seed + 5 + 31 * attempt, time_limit=2 * tl, verbose=verbose)
        if c0 is None:
            c0 = top_down(bp, seed=seed + 5 + 31 * attempt, trials=trials, verbose=verbose, time_limit=tl)
        if c0 is None:
            c0 = greedy_add(bp, seed=seed + 91 + 31 * attempt, time_limit=2 * tl, verbose=verbose)
        if c0 is None:
            continue
        sc = sum(map(len, c0))
        if best is None or sc > best[0]:
            best = (sc, c0, pts)
        break   # the first screened decomposition is the best one; later ones are fallbacks only
    if best is None:
        raise RuntimeError(f'k={k}: no feasible plan')
    _, cuts, pts = best
    state = {'k': k, 'parts': pts, 'cuts': cuts}
    rep = emit(state, W, Path(outdir) / f'angle_k_{k}.kmx', coded=coded)
    rep['sum_cuts'] = sum(map(len, cuts))
    rep['parts'] = pts
    return rep
