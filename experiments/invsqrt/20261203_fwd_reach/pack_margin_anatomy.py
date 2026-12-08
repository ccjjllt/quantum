#!/usr/bin/env python3
"""Pack 20-second full-3.13M error & margin anatomy diagnostic for Colab inv_ho1."""
import base64
import pathlib
import zlib

KMX_PATH = pathlib.Path(
    "/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/artifacts/"
    "20261202_breakthrough/verify_joint_m8015625/invsqrt_joint_m8015625.kmx"
)
OUT_SCRIPT = pathlib.Path(
    "/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/"
    "invsqrt/20261203_fwd_reach/run_margin_anatomy_colab.py"
)

raw = KMX_PATH.read_bytes()
b64 = base64.b64encode(zlib.compress(raw, 9)).decode("ascii")

BODY = r'''#!/usr/bin/env python3
"""Full 3,133,452-input error anatomy of invsqrt_joint_m8015625.kmx + 0-TE / low-TE margin-boost probe."""
import base64, math, time, zlib
from fractions import Fraction
import numpy as np

t0 = time.time()
KMX_B64 = "__KMX_B64__"
lines = zlib.decompress(base64.b64decode(KMX_B64)).decode("ascii").splitlines()

U64 = 1 << 64
MASK = U64 - 1
N_IN = 3133452
W = (N_IN + 63) // 64

# Parse lines and identify all Z_POW gates (fixed vs 33 paid general rotations)
angles = {}
pcs = {}
fixed_zpow = []
ops = []
for pc, l in enumerate(lines):
    tok = l.split()
    if not tok: continue
    g = tok[0]
    guard = None
    if "if" in tok:
        guard = int(tok[-1][1:])
        tok = tok[:-2]
    wires = tuple(int(w[1:]) for w in tok[1:] if w.startswith("q"))
    cb = next((int(w[1:]) for w in tok[1:] if w.startswith("b")), None)
    if g == "Z_POW":
        theta = Fraction(tok[2]) / 2 % 1
        units = int(theta * U64 * U64)
        if (theta * 8).denominator != 1:
            power = round(math.log2((1 - theta) * U64))
            angles[power] = units
            pcs[power] = pc
        else:
            fixed_zpow.append((pc, wires[0], units // U64))
    ops.append((pc, g, wires, cb, guard))

assert sorted(angles) == list(range(28, 61)), sorted(angles)
by_pc = {pc: p for p, pc in pcs.items()}
last_rot_pc = max(pcs.values())
print(f"Parsed {len(ops)} ops, 33 paid Z_POW up to pc={last_rot_pc}, fixed Z_POW={len(fixed_zpow)}", flush=True)

# Vectorized uint64 simulation of ALL 3.13M inputs (zero HMR transcript -> exact for all Z_POW up to last_rot_pc!)
xs = np.arange(1, N_IN + 1, dtype=np.uint32)
xs_pad = np.zeros(W * 64, dtype=np.uint32)
xs_pad[:N_IN] = xs
xs_2d = xs_pad.reshape(W, 64)
bit_shifts = (np.uint64(1) << np.arange(64, dtype=np.uint64))
valid_mask = np.full(W, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
rem = N_IN % 64
if rem: valid_mask[-1] = (np.uint64(1) << np.uint64(rem)) - np.uint64(1)

st = [np.zeros(W, dtype=np.uint64) for _ in range(36)]
for b in range(22):
    bits = ((xs_2d >> np.uint32(b)) & np.uint32(1)).astype(np.uint64)
    st[b] = np.bitwise_or.reduce(bits * bit_shifts, axis=1)

half = np.zeros(W, dtype=np.uint64)
fixed_hits = []
fired = {}
# Also snapshot the phase word BEFORE 04_Phaser (at L10535, just before first Z_POW at L10541)!
snap_pre_phaser = None
depth = 0
cbits = {}
stack = [True]

for pc, g, w, cb, guard in ops:
    if pc == 10535:
        snap_pre_phaser = [arr.copy() for arr in st]
    on = stack[-1] and (guard is None or cbits.get(guard, 0))
    if g == "PUSH_CONDITION": stack.append(on); continue
    if g == "POP_CONDITION": stack.pop(); continue
    if not on: continue
    if g == "X": st[w[0]] ^= valid_mask
    elif g == "CX": st[w[1]] ^= st[w[0]]
    elif g == "CCX": st[w[2]] ^= (st[w[0]] & st[w[1]])
    elif g == "CSWAP":
        diff = (st[w[1]] ^ st[w[2]]) & st[w[0]]
        st[w[1]] ^= diff; st[w[2]] ^= diff
    elif g == "SWAP":
        st[w[0]], st[w[1]] = st[w[1]].copy(), st[w[0]].copy()
    elif g == "HMR":
        st[w[0]].fill(0); cbits[cb] = 0
    elif g == "BIT_INVERT": cbits[cb] = 1 ^ cbits.get(cb, 0)
    elif g == "BIT_STORE0": cbits[cb] = 0
    elif g == "Z": half ^= st[w[0]]
    elif g == "CZ": half ^= (st[w[0]] & st[w[1]])
    elif g == "CCZ": half ^= (st[w[0]] & st[w[1]] & st[w[2]])
    elif g == "NEG": half ^= valid_mask
    elif g == "Z_POW":
        if pc in by_pc:
            fired[by_pc[pc]] = st[w[0]].copy()
        else:
            # Find matching fixed_zpow
            for fpc, fq, fval in fixed_zpow:
                if fpc == pc:
                    fixed_hits.append((fval, st[w[0]].copy()))
                    break

print(f"Full 3.13M circuit simulated in {time.time()-t0:.2f}s! (q0==x0: {np.array_equal(st[0], ((xs_2d&1).astype(np.uint64)*bit_shifts).sum(axis=1))})", flush=True)

def unpack(arr):
    return np.unpackbits(arr.view(np.uint8), bitorder='little')[:N_IN]

# Compute exact phase, nominal phase, target, tol, error, margin across ALL 3.13M inputs!
high = np.zeros(N_IN, dtype=np.uint64)
high += unpack(half).astype(np.uint64) * np.uint64(1 << 63)
for fval, arr in fixed_hits:
    high += unpack(arr).astype(np.uint64) * np.uint64(fval)
nom = high.copy()
low = np.full(N_IN, U64 // 2, dtype=np.uint64)

B = np.empty((33, N_IN), dtype=np.uint8)
for p in range(28, 61):
    b = B[p - 28] = unpack(fired[p])
    bb = b.astype(np.uint64)
    v = angles[p]
    old = low
    low = old + bb * np.uint64(v & MASK)
    high += bb * np.uint64(v >> 64) + (low < old)
    nom -= bb * np.uint64(1 << p)

# Fast exact target & tol using float64 seed + 1 Newton correction in Python? No, vectorized numpy + exact verify on small margins!
# Even faster: exact integer isqrt in C via math.isqrt over 3.13M takes ~1.8s!
t1 = time.time()
tar = np.empty(N_IN, dtype=np.uint64)
tol = np.empty(N_IN, dtype=np.int64)
# Vectorized float64 approximation -> exact int64 correction!
# r = isqrt(2^130 // x) ~ 2^65 / sqrt(x)
# For x in 1..3.13M, math.isqrt in a list comp takes ~1.5s!
isqrt = math.isqrt
C130 = 1 << 130
tar_list = [0] * N_IN
tol_list = [0] * N_IN
for i in range(N_IN):
    r = isqrt(C130 // (i + 1))
    tar_list[i] = ((r + 1) >> 1) & MASK
    tol_list[i] = r >> 25
tar = np.array(tar_list, dtype=np.uint64)
tol = np.array(tol_list, dtype=np.int64)
print(f"Exact target/tol computed in {time.time()-t1:.2f}s", flush=True)

exact_err = (high - tar).view(np.int64)
nom_err = (nom - tar).view(np.int64)
margin = tol - np.abs(exact_err)

# Compute e, n, d, u for all x
xs_i = np.arange(1, N_IN + 1, dtype=np.int64)
e = 10 - np.searchsorted([4**j for j in range(1, 11)], xs_i, side="right")
n = xs_i << (2 * e)
d = (np.searchsorted(np.arange(513, dtype=np.int64)**2, n >> 4, side="right") - 1) | 1
u_rel = (n - 16 * d * d) / (16.0 * d * d)
G = np.int64(1) << (28 + e)
err_over_tol = exact_err / tol.astype(np.float64)
nom_bins = np.rint(nom_err / G.astype(np.float64)).astype(np.int64)

print(f"\n=== OVERALL MARGIN SUMMARY ===", flush=True)
print(f"  min margin = {margin.min():,} ticks at x = {int(np.argmin(margin))+1}", flush=True)
print(f"  count(margin <  70M) = {int(np.sum(margin <  70_000_000)):,}", flush=True)
print(f"  count(margin < 100M) = {int(np.sum(margin < 100_000_000)):,}", flush=True)
print(f"  count(margin < 150M) = {int(np.sum(margin < 150_000_000)):,}", flush=True)
print(f"  count(margin < 200M) = {int(np.sum(margin < 200_000_000)):,}", flush=True)
print(f"  max err/tol = {err_over_tol.max():.6f} at x={int(np.argmax(err_over_tol))+1} (e={e[np.argmax(err_over_tol)]})", flush=True)
print(f"  min err/tol = {err_over_tol.min():.6f} at x={int(np.argmin(err_over_tol))+1} (e={e[np.argmin(err_over_tol)]})", flush=True)

print(f"\n=== DISTRIBUTION OF WORST MARGIN BY EXPONENT e ===", flush=True)
for ev in range(11):
    m_e = (e == ev)
    if not np.any(m_e): continue
    sub_m = margin[m_e]
    sub_err = exact_err[m_e]
    sub_tol = tol[m_e]
    idx_min = np.flatnonzero(m_e)[int(np.argmin(sub_m))]
    # Separate worst positive error and worst negative error!
    pos_m = tol[m_e] - exact_err[m_e]
    neg_m = tol[m_e] + exact_err[m_e]
    ip = np.flatnonzero(m_e)[int(np.argmin(pos_m))]
    in_ = np.flatnonzero(m_e)[int(np.argmin(neg_m))]
    print(f"  e={ev:2d}: min_m={margin[idx_min]:10,} | worst+ x={ip+1:7d} (m={tol[ip]-exact_err[ip]:10,}, bins={nom_bins[ip]:+d}, u={u_rel[ip]:+.5f}, d={d[ip]:3d}) "
          f"| worst- x={in_+1:7d} (m={tol[in_]+exact_err[in_]:10,}, bins={nom_bins[in_]:+d}, u={u_rel[in_]:+.5f}, d={d[in_]:3d})", flush=True)

# Distribution of nom_bins (coarse error in G units!) across ALL 3.13M inputs!
print(f"\n=== NOMINAL COARSE BIN ERROR (nom_err / G) DISTRIBUTION ===", flush=True)
vals, cnts = np.unique(nom_bins, return_counts=True)
for v, c in zip(vals, cnts):
    sub = (nom_bins == v)
    print(f"  bin_err={v:+2d}: count={c:9,} | min_margin={margin[sub].min():10,} | u range=[{u_rel[sub].min():+.5f}, {u_rel[sub].max():+.5f}]", flush=True)

# Top 20 tightest POSITIVE and NEGATIVE margin inputs!
print(f"\n=== TOP 15 TIGHTEST NEGATIVE-ERROR INPUTS (err < 0) ===", flush=True)
neg_idx = np.argsort(tol + exact_err)[:15]
for i in neg_idx:
    print(f"  x={i+1:7d} e={e[i]:2d} n={n[i]:7d} d={d[i]:3d} u={u_rel[i]:+.6f} nom_bins={nom_bins[i]:+d} err={exact_err[i]:+14,} tol={tol[i]:12,} m={margin[i]:10,}", flush=True)

print(f"\n=== TOP 15 TIGHTEST POSITIVE-ERROR INPUTS (err > 0) ===", flush=True)
pos_idx = np.argsort(tol - exact_err)[:15]
for i in pos_idx:
    print(f"  x={i+1:7d} e={e[i]:2d} n={n[i]:7d} d={d[i]:3d} u={u_rel[i]:+.6f} nom_bins={nom_bins[i]:+d} err={exact_err[i]:+14,} tol={tol[i]:12,} m={margin[i]:10,}", flush=True)

# CRITICAL CHECK: Look at B[0..e-1] (the LOW e bits below G = 2^{28+e}!)
# For e >= 1, how much error comes from low e bits?!
print(f"\n=== LOW-e WRAPPED BITS CONTRIBUTION (for e >= 1) ===", flush=True)
for ev in [1, 2, 3, 4, 5, 6, 7]:
    m_e = (e == ev)
    # Check sum of B[0..ev-1] * 2^{28+j}
    low_sum = np.zeros(int(np.sum(m_e)), dtype=np.int64)
    for j in range(ev):
        low_sum += B[j, m_e].astype(np.int64) * (1 << j)
    print(f"  e={ev}: low {ev}-bit value range = [{low_sum.min()}, {low_sum.max()}] / {(1<<ev)-1}, mean={low_sum.mean():.2f}, frac_zero={np.mean(low_sum==0):.4f}", flush=True)

# CRITICAL CHECK: Does flipping ANY single existing wire (or adding +1 to the b=7 word BEFORE 04_Phaser,
# or shifting the 02c_HO1/03_Div2 rounding constant!) increase margin?!
# Test shifting nominal word by delta_w in [-3..+3] (constant shift of coarse word before phaser -> 0 TE? Wait: +1 to 27-bit word = ripple adder,
# what about just adding a single-qubit function f(u, d) to the phase?!):
# Check what the EXACT correlation of exact_err / G is with u, u^2, u^3, d, and existing qubits at L10535!
print(f"\n=== CORRELATION OF (exact_err / G) WITH u, u^2, u^3, 1/d ON e=0 ===", flush=True)
m0 = (e == 0)
eg0 = exact_err[m0] / float(1 << 28)
u0 = u_rel[m0]
d0 = d[m0].astype(np.float64)
# Fit exact_err/G as polynomial in u and 1/d on e=0!
X_fit = np.column_stack([np.ones_like(u0), u0, u0**2, u0**3, u0**4, 1.0/d0, u0/d0, (u0**2)/d0, (u0**3)/d0])
coef, _, _, _ = np.linalg.lstsq(X_fit, eg0, rcond=None)
pred = X_fit @ coef
resid = eg0 - pred
print(f"  e=0: raw err/G range=[{eg0.min():+.3f}, {eg0.max():+.3f}] std={eg0.std():.3f} | after poly(u,1/d) fit: range=[{resid.min():+.3f}, {resid.max():+.3f}] std={resid.std():.3f}", flush=True)
for nm, c in zip(["1","u","u^2","u^3","u^4","1/d","u/d","u^2/d","u^3/d"], coef):
    print(f"    {nm:6s}: {c:+.4e}", flush=True)

# Check how much of exact_err/G on tightest inputs (margin < 150M) is explained by u^3 or u^2 or d!
tight = (margin < 150_000_000)
print(f"\n=== TIGHT INPUTS (margin < 150M, count={int(np.sum(tight)):,}) ===", flush=True)
print(f"  sign(err) on tight: neg={int(np.sum(exact_err[tight]<0)):,}, pos={int(np.sum(exact_err[tight]>0)):,}", flush=True)
print(f"  e values on tight: {dict(zip(*np.unique(e[tight], return_counts=True)))}", flush=True)
print(f"  d range on tight: [{d[tight].min()}, {d[tight].max()}]", flush=True)
print(f"  |u| range on tight: [{np.abs(u_rel[tight]).min():.6f}, {np.abs(u_rel[tight]).max():.6f}]", flush=True)
print(f"  u<0 count on tight: {int(np.sum(u_rel[tight]<0)):,}, u>0 count: {int(np.sum(u_rel[tight]>0)):,}", flush=True)
print(f"  Done in {time.time()-t0:.2f}s!", flush=True)
'''

OUT_SCRIPT.write_text(BODY.replace("__KMX_B64__", b64))
print(f"Wrote {OUT_SCRIPT} ({OUT_SCRIPT.stat().st_size} bytes)")
