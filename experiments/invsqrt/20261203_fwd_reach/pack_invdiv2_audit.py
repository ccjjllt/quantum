#!/usr/bin/env python3
"""Pack 5-second 3.13M-input ancilla & F_2-rank & exponent-qubit audit across 05_InvDiv2 & 06_InvDiv1 for Colab inv_dp."""
import base64
import pathlib
import zlib

KMX_PATH = pathlib.Path(
    "/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/artifacts/"
    "20261202_breakthrough/verify_joint_m8015625/invsqrt_joint_m8015625.kmx"
)
OUT_SCRIPT = pathlib.Path(
    "/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/"
    "invsqrt/20261203_fwd_reach/run_invdiv2_audit_colab.py"
)

raw = KMX_PATH.read_bytes()
b64 = base64.b64encode(zlib.compress(raw, 9)).decode("ascii")

BODY = r'''#!/usr/bin/env python3
"""3.13M-input ancilla, F_2-rank, and exponent-encoding audit across 05_InvDiv2 (L12000..25800) & 06_InvDiv1 (L25800..34000)."""
import base64, time, zlib
import numpy as np

t0 = time.time()
lines = zlib.decompress(base64.b64decode("__KMX_B64__")).decode("ascii").splitlines()

N_IN = 3133452
W = (N_IN + 63) // 64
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

# Precompute exponent e (0..10) for each input
xs_i = np.arange(1, N_IN + 1, dtype=np.int64)
e_arr = 10 - np.searchsorted([4**j for j in range(1, 11)], xs_i, side="right")

# Checkpoints: start of every 05_InvDiv2 slice (every HMR/adder boundary + 1000-line checkpoints)
checkpoints = [
    12085, 12108, 12210, 12320, 12600, 12950, 13455, 14000, 14500, 15000,
    15500, 16000, 16500, 17000, 17500, 18000, 18500, 19000, 19500, 20000,
    20500, 21000, 21500, 22000, 22500, 23000, 23500, 24000, 24500, 25000,
    25500, 25800, 27000, 28500, 30000, 32000, 33785, 34020, 34586
]
cp_set = set(checkpoints)

def unpack(arr):
    return np.unpackbits(arr.view(np.uint8), bitorder='little')[:N_IN]

def inspect_cp(pc, st):
    # 1. Identically 0 or identically 1 qubits
    zeros = [q for q in range(36) if not np.any(st[q])]
    ones  = [q for q in range(36) if np.array_equal(st[q], valid_mask)]
    # 2. Pure functions of exponent e (constant within every e=0..10 bucket!)
    # Quick check using 11 representative indices + full verify!
    e_funcs = {}
    for q in range(36):
        if q in zeros or q in ones: continue
        b = unpack(st[q])
        # Check if b depends ONLY on e_arr!
        ok = True
        pat = []
        for ev in range(11):
            sub = b[e_arr == ev]
            v0 = int(sub[0])
            if np.any(sub != v0):
                ok = False; break
            pat.append(v0)
        if ok:
            e_funcs[q] = "".join(str(x) for x in pat)
    # 3. Exact F_2 affine rank of all 36 qubits + constant 1 across ALL 3.13M inputs (using uint64 bitwise elimination!)
    # Keep basis of 37 vectors (valid_mask + st[0..35]) as list of uint64 arrays!
    basis = [valid_mask.copy()]
    b_names = ["1"]
    deps = []
    for q in range(36):
        v = st[q].copy()
        comb = [f"q{q}"]
        for bv, bn in zip(basis, b_names):
            # Find first nonzero bit of bv? Easier: pick pivot word/bit per basis vec!
            pass
    # Clean pivot-tracked GF(2) elimination on W=48961 uint64 words (instant: 37 vectors!):
    pivots = [] # list of (word_idx, bit_mask, vec, label)
    def add_vec(vec, label):
        v = vec.copy()
        used = [label]
        for wi, bm, pv, pl in pivots:
            if v[wi] & bm:
                v ^= pv
                used.append(pl)
        nz = np.flatnonzero(v)
        if len(nz) == 0:
            return used # linear dependency!
        wi = int(nz[0])
        word = int(v[wi])
        lsb = word & -word
        pivots.append((wi, np.uint64(lsb), v, label))
        return None
    add_vec(valid_mask, "1")
    for q in range(36):
        if q in zeros: continue
        dep = add_vec(st[q], f"q{q}")
        if dep is not None:
            deps.append(dep)
    rank = len(pivots) - 1 # excluding constant 1
    print(f"L{pc:5d}: zeros={zeros} (n={len(zeros)}), ones={ones}, F2_rank={rank}/36, deps={len(deps)}, e_only_qs={sorted(e_funcs.keys())}", flush=True)
    if deps:
        print(f"        LINEAR DEPS: {deps}", flush=True)
    if pc in (12085, 12950, 15000, 18000, 21000, 25800, 30000, 34586) and e_funcs:
        for q, pat in sorted(e_funcs.items()):
            print(f"        e-only q{q:2d}: e=0..10 -> {pat}", flush=True)

cbits = {}
stack = [True]
for pc, l in enumerate(lines):
    if pc in cp_set:
        inspect_cp(pc, st)
    ps = l.split()
    if not ps: continue
    g = ps[0]
    guard = int(ps[-1][1:]) if "if" in ps else None
    if guard is not None: ps = ps[:-2]
    on = stack[-1] and (guard is None or cbits.get(guard, 0))
    if g == "PUSH_CONDITION": stack.append(on); continue
    if g == "POP_CONDITION": stack.pop(); continue
    if not on: continue
    if g == "X": st[int(ps[1][1:])] ^= valid_mask
    elif g == "CX": st[int(ps[2][1:])] ^= st[int(ps[1][1:])]
    elif g == "CCX": st[int(ps[3][1:])] ^= (st[int(ps[1][1:])] & st[int(ps[2][1:])])
    elif g == "CSWAP":
        c, a, b = int(ps[1][1:]), int(ps[2][1:]), int(ps[3][1:])
        diff = (st[a] ^ st[b]) & st[c]
        st[a] ^= diff; st[b] ^= diff
    elif g == "SWAP":
        a, b = int(ps[1][1:]), int(ps[2][1:])
        st[a], st[b] = st[b].copy(), st[a].copy()
    elif g == "HMR":
        st[int(ps[1][1:])].fill(0)
        cbits[int(ps[2][1:])] = 0
    elif g == "BIT_INVERT": cbits[int(ps[1][1:])] = 1 ^ cbits.get(int(ps[1][1:]), 0)
    elif g == "BIT_STORE0": cbits[int(ps[1][1:])] = 0

print(f"\nAudit complete in {time.time()-t0:.2f}s!", flush=True)
'''

OUT_SCRIPT.write_text(BODY.replace("__KMX_B64__", b64))
print(f"Wrote {OUT_SCRIPT} ({OUT_SCRIPT.stat().st_size} bytes)")
