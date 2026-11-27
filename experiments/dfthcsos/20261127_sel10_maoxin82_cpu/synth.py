"""`maoxin82`-layout loader synthesizer for the sel=10 (1021,75) table — uncoded 35-output variant.

Architecture (decoded from the v27 emitter, `qcc-scout/v27_3325906` cell 5):

  features = 1, the address bits, and cached AND monomials (bank monomials of the high bits,
  low monomials of the 4 low bits).  A product is
      (xor of bank monomials) x (xor of low monomials),  toggling a set of output bits,
  i.e. one Toffoli per product.  Cache ANDs are erased with HMR + CZ (free in the Toffoli count).
      T_loader = cache ANDs + products.

The coded maoxin table uses bit5^bit6 of each word as a fifth helper (30 driven outputs); the real
sel=10 table is uncoded, so all 35 outputs are driven (no helper CX pair).

Products: exact GF(2) rank decomposition of each output bit's cell matrix (bank monomial x low
monomial), merged across bits when the two factors coincide.
"""
import numpy as np

BANKS = 64
NLOW = 4


class Lin:
    """xors of monomials -> single-qubit pivots (Gaussian elimination over occupied qubits)."""

    def __init__(self):
        self.b = {}

    def add(self, mask, q):
        while mask:
            p = mask.bit_length() - 1
            if p in self.b:
                mask ^= self.b[p][0]
                q ^= self.b[p][1]
            else:
                self.b[p] = (mask, q)
                return
        raise ValueError('monomial already spanned')

    def expr(self, mask):
        qs, x = [], mask
        while x:
            p = x.bit_length() - 1
            if p not in self.b:
                raise ValueError('monomial not cached')
            x ^= self.b[p][0]
            qs.append(self.b[p][1])
        return qs


OUTS = [o for o in range(35) if o % 7 != 6]        # 30 driven outputs (bit 6 carries the helper)


def diff_bits(words, k, rows=1024, outs=None):
    """35-bit difference words_k xor words_{k-1} (or the 30 driven bits when outs is given)."""
    d = np.asarray(words[:, 5 * k:5 * k + 5], np.int64).copy()
    if k:
        d ^= np.asarray(words[:, 5 * k - 5:5 * k], np.int64)
    cols = [((d[:, j] >> b) & 1) for j in range(5) for b in range(7)]
    sel = range(35) if outs is None else outs
    out = np.zeros((rows, len(list(sel))), np.uint8)
    out[:len(d)] = np.stack([cols[o] for o in sel], axis=1)
    return out


def cell_tensor(bits, banks=BANKS, outs=None):
    hb = (banks - 1).bit_length()
    cell = np.zeros((banks, 16), dtype=np.int64)
    labels = list(range(35)) if outs is None else list(outs)
    for i, o in enumerate(labels):
        f = bits[:, i].astype(np.int64).reshape(banks, 16).copy()
        for b in range(4):
            for l in range(16):
                if l >> b & 1:
                    f[:, l] ^= f[:, l ^ (1 << b)]
        for b in range(hb):
            for h in range(banks):
                if h >> b & 1:
                    f[h] ^= f[h ^ (1 << b)]
        cell |= f << o
    return cell


def products(cell, banks=BANKS, outs=None):
    """Rank decomposition per output bit; terms = (bank-monomial mask, low-monomial mask, out mask)."""
    merged = {}
    labels = list(range(35)) if outs is None else list(outs)
    for o in labels:
        rows = [int(sum(((int(cell[h, l]) >> o) & 1) << l for l in range(16))) for h in range(banks)]
        B, lead, coefs = [], {}, {}
        for h, v in enumerate(rows):
            t, c = v, 0
            while t:
                p = t.bit_length() - 1
                if p in lead:
                    i = lead[p]
                    t ^= B[i]
                    c ^= 1 << i
                else:
                    i = len(B)
                    B.append(t)
                    lead[p] = i
                    c ^= 1 << i
                    t = 0
            coefs[h] = c
        for i, vec in enumerate(B):
            a = 0
            for h in range(banks):
                if coefs[h] >> i & 1:
                    a |= 1 << h
            key = (a, vec)
            merged[key] = merged.get(key, 0) | (1 << o)
    return [(a, b, m) for (a, b), m in merged.items()]


def mask_bits(x):
    out = []
    while x:
        b = x & -x
        out.append(b.bit_length() - 1)
        x ^= b
    return out


def monomials_used(terms):
    used = set()
    for a, b, _ in terms:
        for h in mask_bits(a):
            if h and bin(h).count('1') > 1:
                used.add(h << NLOW)                    # bank monomial as address monomial
        for l in mask_bits(b):
            if l and bin(l).count('1') > 1:
                used.add(l)                            # low monomial as address monomial
    return used


def emit(terms, out_path, banks=BANKS, sel=10, word_bits=7, batch=5, verbose=False, helper=False):
    """Emit a .kmx circuit in the maoxin register layout (10 selection + 5x7 word qubits)."""
    used = monomials_used(terms)
    order = sorted(used, key=lambda m: (bin(m).count('1'), m))
    lines = []
    for q in range(sel):
        lines.append('APPEND_TO_REGISTER q%d r0' % q)
    lines.append('REGISTER r0 "selection"')
    for j in range(batch):
        for b in range(word_bits):
            lines.append('APPEND_TO_REGISTER q%d r%d' % (sel + word_bits * j + b, j + 1))
        lines.append('REGISTER r%d "word_%d"' % (j + 1, j))
    if helper:
        for j in range(batch):
            lines.append('CX q%d q%d' % (sel + word_bits * j + 5, sel + word_bits * j + 6))
    q = sel + word_bits * batch
    base = q
    feat = {1 << i: i for i in range(sel)}
    cache = []
    for m in order:
        if bin(m).count('1') == 1:
            continue
        hb = 1 << (m.bit_length() - 1)
        x, y = feat[m ^ hb], feat[hb]
        z = q
        q += 1
        feat[m] = z
        lines += ['R q%d' % z, 'CCX q%d q%d q%d' % (x, y, z)]
        cache.append((x, y, z))
    if q > 128:
        raise ValueError('qubit overflow: %d' % q)
    toffoli = 0
    for a, b, m in terms:
        uq = [feat[h << NLOW] for h in mask_bits(a) if h]
        vq = [feat[l] for l in mask_bits(b) if l]
        cu, cv = bool(a & 1), bool(b & 1)
        pre = []
        up = vp = None
        if uq:
            up = uq[0]
            pre += ['CX q%d q%d' % (x, up) for x in uq[1:]]
            if cu:
                pre.append('X q%d' % up)
        if vq:
            vp = vq[0]
            pre += ['CX q%d q%d' % (y, vp) for y in vq[1:]]
            if cv:
                pre.append('X q%d' % vp)
        tg = [sel + word_bits * (o // 7) + (o % 7) for o in mask_bits(m)]
        fan = ['CX q%d q%d' % (tg[0], t) for t in tg[1:]]
        if up is None and vp is None:
            core = []                                  # u = v = 1: only the constant toggles
            if tg:
                core = ['X q%d' % t for t in tg]
        elif up is None or vp is None:
            src = vp if up is None else up             # one side is the constant 1
            core = ['CX q%d q%d' % (src, tg[0])] if tg else []
        else:
            core = ['CCX q%d q%d q%d' % (up, vp, tg[0])]
            toffoli += 1
        lines += pre + fan + core + fan[::-1] + pre[::-1]
    for x, y, z in reversed(cache):
        lines += ['HMR q%d b0' % z, 'CZ q%d q%d if b0' % (x, y)]
    if helper:
        for j in range(batch):
            lines.append('CX q%d q%d' % (sel + word_bits * j + 5, sel + word_bits * j + 6))
    from pathlib import Path
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text('\n'.join(lines) + '\n')
    return dict(products=len(terms), cache=len(cache), toffoli=toffoli + len(cache), qubits=q,
                instructions=len(lines), monomials=len(used), toffoli_products=toffoli)


def check(terms, cell, banks=BANKS):
    """Rebuild the cell tensor from the products and compare (exactness of the plan)."""
    acc = np.zeros((banks, 16), dtype=np.int64)
    for a, b, m in terms:
        for h in mask_bits(a):
            for l in mask_bits(b):
                acc[h, l] ^= m
    return bool(np.array_equal(acc, cell))
