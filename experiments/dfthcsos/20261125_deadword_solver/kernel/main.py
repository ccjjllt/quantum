import base64, io, json, math, sys, time, types, zipfile
from pathlib import Path
import numpy as np
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)

inp = Path('/kaggle/input')
ver = next(inp.rglob('verify_submission_dqi.py')).parents[1]
sys.path.insert(0, str(ver.parent/'kickmix')); sys.path.insert(1, str(ver))
import kickmix as km
from dfthcsos import verify as dfv
msrc = next(inp.rglob('onebody_quant.py')).parent
_df = ver/'dfthcsos'
shim = types.ModuleType('paths')
shim.FCIDUMP = _df/'FeMoCo76o113e.fcidump'; shim.SHIFTS = _df/'FeMoCo76o113e.fixed_shifts.npz'
shim.BASELINE = _df/'submission.npz'; shim.UPPER_ENERGY = -22140.27335
shim.FLOORS = {'lambda_floor': 49.0, 'sos_gap_floor': 3.914898}
shim.KEYS = ('U','W','H2_I','H1_I','Hsym_lower')
sys.modules['paths'] = shim
_stub = types.ModuleType('dfthc'); _sga = types.ModuleType('dfthc.df_thc_sga'); _trn = types.ModuleType('dfthc.train_df_thc_sga')
_trn.Initialize = lambda *a, **k: None
_stub.df_thc_sga = _sga; _stub.train_df_thc_sga = _trn
sys.modules.setdefault('dfthc', _stub); sys.modules.setdefault('dfthc.df_thc_sga', _sga); sys.modules.setdefault('dfthc.train_df_thc_sga', _trn)
sys.path.insert(2, str(msrc))
import encode, onebody, refine
import jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)

BROT = 7; NA, N, RHO, B = 1219, 76, 9, 127

def valid(d):
    try:
        return ('angle_words' in d and d['angle_words'].shape == (1219, 75)
                and 'tree_edges' in d and d['tree_edges'].shape == (75, 2))
    except Exception:
        return False
tables = []
for p in inp.rglob('*.zip'):
    try:
        with zipfile.ZipFile(p) as zf:
            for n in zf.namelist():
                if n.endswith('submission.npz'):
                    try:
                        d = np.load(io.BytesIO(zf.read(n)), allow_pickle=False)
                        if valid(d): tables.append((str(p), d))
                    except Exception: pass
    except Exception: pass
for p in inp.rglob('*.npz'):
    try:
        d = np.load(p, allow_pickle=False)
        if valid(d): tables.append((str(p), d))
    except Exception: pass
seen=set(); uniq=[]
for q,d in tables:
    if q in seen: continue
    seen.add(q); uniq.append((q,d))
log('tables', [q for q,_ in uniq][:12])
def pick(tag):
    for q,d in uniq:
        if tag in q.lower(): return d,q
    return None,None
base,bp=pick('portfolio')
if base is None: base,bp=pick('aslan')
if base is None and uniq: base,bp=uniq[0]
v18,vp=pick('24213')
if v18 is None: v18,vp=pick('shorter')
if v18 is None: v18,vp=pick('goodpjw')
log('base',bp,'| v18',vp)
assert base is not None
# table to pack: prefer the v18 table (words + refit W/H2_I); else base
if v18 is not None:
    words0 = np.asarray(v18['angle_words'], np.int64)
    W = np.asarray(v18['W'], np.float64); H2 = np.asarray(v18['H2_I'], np.float64)
    H1 = np.asarray(v18['H1_I']); Hs = np.asarray(v18['Hsym_lower'])
    edges = np.asarray(v18['tree_edges'], np.int64)
    Wref = np.asarray(base['W'], np.float64); H2ref = np.asarray(base['H2_I'], np.float64)
else:
    words0 = np.asarray(base['angle_words'], np.int64)
    W = np.asarray(base['W'], np.float64); H2 = np.asarray(base['H2_I'], np.float64)
    H1 = np.asarray(base['H1_I']); Hs = np.asarray(base['Hsym_lower'])
    edges = np.asarray(base['tree_edges'], np.int64)
    Wref = W.copy(); H2ref = H2.copy()

def amp_of(words):
    wf = words / float(1 << (BROT-1))
    v = np.zeros((NA, N)); v[:, 0] = 1.0; amp = np.zeros((NA, 75))
    for t, (p, q) in enumerate(edges):
        p, q = int(p), int(q); amp[:, t] = np.hypot(v[:, p], v[:, q])
        th = np.pi * wf[:, t]; c, s = np.cos(th), np.sin(th)
        vp, vq = v[:, p].copy(), v[:, q].copy()
        v[:, p] = c*vp - s*vq; v[:, q] = s*vp + c*vq
    return amp

def official(words, Wt, H2t):
    d = {'U': encode.decode(words, edges, BROT)[N:].reshape(RHO, B, N), 'W': Wt,
         'H2_I': H2t, 'H1_I': H1, 'Hsym_lower': Hs, 'tree_edges': edges, 'angle_words': words}
    return refine.official(d, BROT)

def cells_of(order):
    addr = N + np.arange(len(order)); return addr // 16
def score_dead(d, blk):
    nc = blk.max()+1; M = np.zeros((nc, d.shape[1]), np.int64); np.add.at(M, blk, d); return int((M*M).sum()), M
def hill_climb(d0, order, swaps=40000, seed=1):
    rng = np.random.default_rng(seed); order = order.copy(); d = d0[order]
    s, M = score_dead(d, cells_of(order)); best = (s, order.copy())
    for it in range(swaps):
        rho = rng.integers(0, RHO); i = rho*B + rng.integers(0, B); j = rho*B + rng.integers(0, B)
        if i == j: continue
        bi, bj = cells_of(order)[i], cells_of(order)[j]
        d_i, d_j = d[i].copy(), d[j].copy(); delta = 0
        for c in range(d.shape[1]):
            a, b = M[bi, c], M[bj, c]
            if bi == bj:
                continue
            na, nb = a - d_i[c] + d_j[c], b - d_j[c] + d_i[c]
            delta += na*na - a*a + nb*nb - b*b
        if delta > 0:
            M[bi] -= d_i; M[bj] -= d_j; M[bi] += d_j; M[bj] += d_i
            d[i], d[j] = d_j, d_i; order[[i, j]] = order[[j, i]]; s += delta
            if s > best[0]: best = (s, order.copy())
        if it % 7 == 0:
            r1, r2 = rng.integers(0, RHO, 2)
            if r1 == r2: continue
            o2 = order.copy(); m1 = slice(r1*B, (r1+1)*B); m2 = slice(r2*B, (r2+1)*B)
            o2[m1], o2[m2] = order[m2], order[m1]
            s2, M2 = score_dead(d0[o2], cells_of(o2))
            if s2 > s:
                order, d, s, M = o2, d0[o2], s2, M2
                if s > best[0]: best = (s, order.copy())
    return best

A = amp_of(words0)
dead = A < 1e-9
log('dead <1e-9', int(dead.sum()), 'exact0', int((A == 0).sum()), 'max dead AMP', float(A[dead].max()))
d0 = dead[N:]
sig = np.array([int(''.join(str(int(x)) for x in d0[i][::-1]), 2) for i in range(d0.shape[0])])
weight = d0.sum(1); order = np.zeros((RHO, B), np.int64); rhos = []
for r in range(RHO):
    rows = np.arange(r*B, (r+1)*B); rows = rows[np.lexsort((sig[rows], -weight[rows]))]
    order[r] = rows; rhos.append((int(d0[rows].sum()), r))
rhos.sort(reverse=True); new = np.concatenate([order[r] for _, r in rhos])
g_s = score_dead(d0[new], cells_of(new))[0]
best_s, perm = hill_climb(d0, new, swaps=40000, seed=1)
log('packing score greedy', g_s, '-> hill', best_s)
d = dead.copy(); d[N:] = d0[perm]; blk = cells_of(perm); s, M = score_dead(d0[perm], blk)
full = int((M == 16).sum()); ge12 = int((M >= 12).sum()); ge8 = int((M >= 8).sum())
# per-word low-column dead fraction (a full dead LOW column would be 16/16 in every bank)
addr = N + np.arange(len(perm)); low = addr & 15
lowmax = 0; lowfull = 0
for v in range(16):
    m = low == v
    if m.sum() == 0: continue
    frac = d[N:][perm][m].sum(0)  # per word dead count in this low column
    lowmax = max(lowmax, int(frac.max()))
log('cells full16', full, '>=12', ge12, '>=8', ge8, 'max', int(M.max()), 'sum n^2', best_s, 'low-col max', lowmax)

# official metrics: unpacked vs packed (identical isometry)
m0 = official(words0, W, H2)
packed = words0.copy(); packed[N:] = words0[N:][perm]
Wp = W.reshape(RHO*B, -1)[perm].reshape(W.shape)   # permute (rho,b) rows of W
# rho relabel: each new rho block must come from one old rho
rho_map = np.array([int(perm[r*B]) // B for r in range(RHO)])
assert all(int(perm[r*B+b]) // B == rho_map[r] for r in range(RHO) for b in range(B))
H2p = H2[rho_map]                                   # per-(rho,c) offsets must follow the rho order
m1 = official(packed, Wp, H2p)
dm = {k: abs(float(m1[k]) - float(m0[k])) for k in ('error_1','error_2','Lambda','E_gap','lambda_eff')}
log('UNPACKED', {k: m0[k] for k in ('error_1','error_2','Lambda','E_gap','lambda_eff')})
log('PACKED  ', {k: m1[k] for k in ('error_1','error_2','Lambda','E_gap','lambda_eff')})
log('max|dmetric|', max(dm.values()), 'lambda_eff', m1['lambda_eff'])
# compare to base weights too
m0b = official(words0, Wref, H2ref)
log('BASE-W lambda_eff', m0b['lambda_eff'])
json.dump(dict(dead_lt1e9=int(dead.sum()), exact0=int((A==0).sum()),
               score_greedy=int(g_s), score_hill=int(best_s), full16=full, ge12=ge12, ge8=ge8,
               max_cell=int(M.max()), low_col_max=lowmax,
               metrics_unpacked={k: float(m0[k]) for k in ('error_1','error_2','Lambda','E_gap','lambda_eff')},
               metrics_packed={k: float(m1[k]) for k in ('error_1','error_2','Lambda','E_gap','lambda_eff')},
               max_dmetric=float(max(dm.values())), lambda_eff_baseW=float(m0b['lambda_eff']),
               per_k=[int(dead[:,5*k:5*k+5].sum()) for k in range(15)]),
          open('/kaggle/working/pack2400_summary.json','w'), indent=1)
log('WROTE pack2400_summary.json'); log('DONE')
