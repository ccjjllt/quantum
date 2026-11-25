"""Decode gp17 interior plans; exact product-necessity audit via one echelon pass."""
import base64, hashlib, numpy as np

NV = 1219
ADDR = np.arange(NV); BANK, LOW = ADDR >> 4, ADDR & 15
OUTS = [o for o in range(35) if o % 7 != 6]
QUADS = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3)]
LOW_ANDS = [((2,), 3), ((0, 1), 2), ((0, 1), 3), ((0, 2), 3), ((1, 2), 3), ((0, 1, 2), 3)]
fun = lambda f: int.from_bytes(np.packbits(np.asarray(f, bool), bitorder='little').tobytes(), 'little')
ALL = fun(np.ones(NV, bool)); lb = [fun((LOW >> i) & 1) for i in range(4)]
xint = []
for i in range(11):
    v = 0
    for a in np.nonzero((ADDR >> i) & 1)[0]: v |= 1 << int(a)
    xint.append(v)
pack = open('/tmp/pack.txt').read().replace('\n', '')
blob = base64.b85decode(pack)
assert hashlib.sha256(blob).hexdigest() == '5565bbf17692d9d753a4511869ef6337a91c7d3cc718bd75013b73a1da31fb37'
KS = [[2,132,16],[3,132,17],[4,132,17],[6,132,17],[8,127,0],[9,132,17],[10,132,17],[12,132,17],[13,127,0],[14,124,0]]
pos = 0
def take(shape):
    global pos
    n = int(np.prod(shape)); a = np.frombuffer(blob[pos:pos+n], np.uint8).reshape(shape); pos += n; return a
LOADER = {}
for k, nP, early in KS:
    nf, nm = (100, 9) if early else (99, 8)
    LOADER[k] = dict(early=early, ands=take((68, 6)), B=np.unpackbits(take((nm, 10)), axis=1)[:, :77],
                     U=np.unpackbits(take((nP, 13)), axis=1)[:, :nf], V=np.unpackbits(take((nP, 13)), axis=1)[:, :nf],
                     M=np.unpackbits(take((nP, 4)), axis=1)[:, :30], R=np.unpackbits(take((30, 13)), axis=1)[:, :nf])
assert pos == len(blob)
aw = np.asarray(np.load('/tmp/qcc_sub.npz')['angle_words'], np.int64); st = aw.reshape(NV, 15, 5)
def delta(k):
    d = np.zeros((35, NV), np.uint8)
    for j in range(5):
        for b in range(7):
            v = (st[:, k, j] >> b) & 1
            if k > 0: v ^= ((st[:, k-1, j] >> b) & 1)
            d[j*7+b] = v
    return d

def features(P):
    F = [ALL] + xint[:]
    for (x, y) in QUADS: F.append(fun(((LOW >> x) & 1) & ((LOW >> y) & 1)))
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
        for x in s: u &= lb[x]
        F.append(u & lb[t])
    nm = P['B'].shape[0]
    for g in range(nm):
        F.append(fun(LOW == (7 if g < nm-4 else 14)) & up(int(sum(int(P['B'][g][i]) << i for i in range(77)))))
    return F

def par(F, bits):
    v = 0
    for i in np.nonzero(bits)[0]: v ^= F[int(i)]
    return v

def gen2(mask, func):
    out = 0
    for i in range(30):
        if (mask >> i) & 1: out |= func << (i * NV)
    return out

def audit(k):
    P = LOADER[k]; F = features(P); nf = len(F); nP = P['U'].shape[0]
    prodfunc = [par(F, P['U'][p]) & par(F, P['V'][p]) for p in range(nP)]
    fgens = []
    for j in range(nf):
        m = int(sum(int(P['R'][i][j]) << i for i in range(30)))
        if m: fgens.append((j, gen2(m, F[j])))
    pgens = []
    for p in range(nP):
        m = int(sum(int(P['M'][p][i]) << i for i in range(30)))
        if m: pgens.append((p, gen2(m, prodfunc[p])))
    # echelon insert features then products, record pivot owner
    basis = {}; owner = {}
    for j, v in fgens:
        w = v
        while w:
            q = w.bit_length()-1
            if q in basis: w ^= basis[q]
            else: basis[q] = w; owner[q] = ('F', j); break
    for p, v in pgens:
        w = v
        while w:
            q = w.bit_length()-1
            if q in basis: w ^= basis[q]
            else: basis[q] = w; owner[q] = ('P', p); break
    T = 0
    for i in range(30): T |= fun(delta(k)[OUTS[i]]) << (i * NV)
    used = set(); w = T; ok = True
    while w:
        q = w.bit_length()-1
        if q in basis:
            used.add(q); w ^= basis[q]
        else:
            ok = False; break
    essential = sorted(owner[q][1] for q in used if owner[q][0] == 'P')
    removable = sorted(set(range(nP)) - set(essential))
    print(f"k={k}: nf={nf} nP={nP} covered_original={ok} essential_products={len(essential)} "
          f"removable={len(removable)} -> minT={82+len(essential)} removable_ids={removable[:12]}")
    return len(essential), removable

for k in sorted(LOADER):
    audit(k)
