#!/usr/bin/env python3
"""Pack 20-second Colab CPU scan:
At L12089 (start of 05_InvDiv2), L13501 (row 5), L15300 (row 8), and L29170 (06_InvDiv1):
  1. For EVERY live wire q (all 33 live wires!), check:
     (a) Exact dormancy window [cut .. next_touch] and how many 05_InvDiv2 rows lie inside it!
     (b) Whether q is 100% DETERMINISTICALLY determined by the other 32 wires across ALL 3,133,452 inputs!
     (c) Whether q lies in the QUADRATIC SPAN (deg <= 2) of the other 32 wires (or small subset)!
     (d) Which minimal subsets of wires determine q (greedy / exact support test)!
  2. Also test ALL 4-bit..8-bit linear combinations / wire swaps and check L12089..21071 dormancy!
"""
import base64
import pathlib
import zlib

KMX_PATH = pathlib.Path(
    "/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/artifacts/"
    "20261202_breakthrough/verify_joint_m8015625/invsqrt_joint_m8015625.kmx"
)
OUT_SCRIPT = pathlib.Path(
    "/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/"
    "invsqrt/20261203_fwd_reach/run_wire_parking_scan_colab.py"
)

raw = KMX_PATH.read_bytes()
b64 = base64.b64encode(zlib.compress(raw, 9)).decode("ascii")

BODY = r'''#!/usr/bin/env python3
"""3.13M-input Wire-Parking Redundancy & Quadratic-Determinism Scan across 05_InvDiv2 & 06_InvDiv1."""
import base64, time, zlib
import numpy as np

t0 = time.time()
lines = zlib.decompress(base64.b64decode("__KMX_B64__")).decode("ascii").splitlines()
print(f"Loaded {len(lines)} lines", flush=True)

# Precompute next-use PC for every qubit after key cuts!
def next_uses(start_pc):
    nxt = {}
    for pc in range(start_pc, len(lines)):
        toks = lines[pc].split()
        for tok in toks[1:]:
            if tok.startswith("q"):
                q = int(tok[1:])
                if q not in nxt:
                    nxt[q] = pc + 1
        if len(nxt) == 36:
            break
    return nxt

# Precompute how many conditional rows (C04..C17) fall between start_pc and end_pc
ROW_STARTS = [13018, 13575, 14162, 14749, 15336, 15923, 16510, 17097, 17684, 18271, 18858, 19445, 20032, 20619]

N_IN = 3133452
W = (N_IN + 63) // 64
xs = np.arange(1, N_IN + 1, dtype=np.uint32)
xs_pad = np.zeros(W * 64, dtype=np.uint32)
xs_pad[:N_IN] = xs
xs_2d = xs_pad.reshape(W, 64)
bit_shifts = (np.uint64(1) << np.arange(64, dtype=np.uint64))
valid_mask = np.full(W, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
rem = N_IN % 64
if rem:
    valid_mask[-1] = (np.uint64(1) << np.uint64(rem)) - np.uint64(1)

st = [np.zeros(W, dtype=np.uint64) for _ in range(36)]
for b in range(22):
    bits = ((xs_2d >> np.uint32(b)) & np.uint32(1)).astype(np.uint64)
    st[b] = np.bitwise_or.reduce(bits * bit_shifts, axis=1)

cbit_zero = {}
cstack = []
def c_active(toks):
    if any(not v for v in cstack):
        return False
    if "if" in toks:
        return bool(cbit_zero.get(toks[toks.index("if") + 1], 0))
    return True

def unpack(arr):
    return np.unpackbits(arr.view(np.uint8), bitorder="little")[:N_IN]

def analyze_cut(cut_name, pc_1idx):
    t1 = time.time()
    zeros = [q for q in range(36) if not np.any(st[q])]
    live = [q for q in range(36) if q not in zeros]
    nxt = next_uses(pc_1idx - 1)
    print(f"\n================ {cut_name} (L{pc_1idx}) | zeros={zeros} (k={len(zeros)}) ================", flush=True)

    # Pack all 36 wire bits for every x in 0..N_IN-1 into a single uint64 array `state64`!
    state64 = np.zeros(N_IN, dtype=np.uint64)
    bits_by_q = {}
    for q in live:
        b = unpack(st[q])
        bits_by_q[q] = b
        state64 |= (b.astype(np.uint64) << np.uint64(q))

    # 1. Exact determinism check for EVERY live wire q!
    # Wire q is determined by live\{q} iff no two inputs have identical (state64 & ~(1<<q)) and different bit q!
    # Fast exact check: sort (state64 & ~(1<<q)) — since state64 has N_IN DISTINCT values (bijection on x? Wait:
    # at L12089, is state64 1-to-1 on x? Check len(unique(state64))!).
    n_uniq_all = len(np.unique(state64))
    print(f"  Total distinct 36-wire states across 3.13M inputs: {n_uniq_all:,} / {N_IN:,}", flush=True)

    det_wires = []
    for q in live:
        mask = np.uint64(~(1 << q) & ((1 << 36) - 1))
        proj = state64 & mask
        # Two inputs collide iff they differ ONLY in bit q!
        # Sort proj (3.13M uint64 takes ~0.18s) -> count adjacent equal entries!
        sp = np.sort(proj)
        n_coll = int(np.sum(sp[1:] == sp[:-1]))
        # Count how many C04..C17 rows fall before next_use of q
        nu = nxt.get(q, 39474)
        rows_free = sum(1 for rs in ROW_STARTS if pc_1idx <= rs < nu)
        if n_coll == 0 or rows_free >= 4:
            tag = "DETERMINISTIC!!" if n_coll == 0 else f"coll={n_coll:,}"
            print(f"  q{q:2d}: next_use=L{nu:5d} (free_rows={rows_free:2d}) | {tag}", flush=True)
        if n_coll == 0 and (rows_free >= 3 or pc_1idx == 29170):
            det_wires.append((q, nu, rows_free))

    # 2. For EVERY dormant deterministic wire (rows_free >= 3!), check if q is QUADRATIC
    #    in the other live wires + minimal support!
    print(f"\n  --- Checking Quadratic (deg<=2) & Small-Support Determinism for {len(det_wires)} deterministic wires ---", flush=True)
    rng = np.random.default_rng(42)
    samp_idx = rng.choice(N_IN, size=4096, replace=False)
    samp_bits = {q: bits_by_q[q][samp_idx] for q in live}
    # Pack 4096 bits into 64 uint64 words per column!
    def pack64(arr):
        return np.packbits(arr.reshape(64, 64), axis=1, bitorder="little").view(np.uint64).ravel()

    sb64 = {q: pack64(samp_bits[q]) for q in live}
    ones64 = np.full(64, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)

    for q, nu, rows_free in det_wires:
        others = [w for w in live if w != q]
        # Build quadratic columns over `others`: 1, w_i, w_i & w_j
        cols = [ones64] + [sb64[w] for w in others]
        col_names = ["1"] + [f"q{w}" for w in others]
        for i in range(len(others)):
            wi = sb64[others[i]]
            for j in range(i + 1, len(others)):
                cols.append(wi & sb64[others[j]])
                col_names.append(f"q{others[i]}&q{others[j]}")
        # GF(2) elimination to test if sb64[q] is in span(cols)
        pivs = []
        for vec, nm in zip(cols, col_names):
            v = vec.copy()
            for wi, bm, pv in pivs:
                if v[wi] & bm:
                    v ^= pv
            nz = np.flatnonzero(v)
            if len(nz) > 0:
                wi = int(nz[0]); lsb = int(v[wi]) & -int(v[wi])
                pivs.append((wi, np.uint64(lsb), v))
        # Reduce target sb64[q]
        t = sb64[q].copy()
        for wi, bm, pv in pivs:
            if t[wi] & bm:
                t ^= pv
        is_quad = not np.any(t)

        # Also check SMALL SUPPORT determinism: which wires can be DROPPED from `others` without creating collisions?
        # (Start with all 32 others, greedily drop wires whose removal still gives n_coll == 0!)
        cur_mask = int(sum(1 << w for w in others))
        kept = list(others)
        # Drop wires in reverse priority: first try dropping e-wires (28, 32, 33), then non-divisor wires
        for w in list(others):
            test_mask = np.uint64(cur_mask ^ (1 << w))
            proj = state64 & test_mask
            # Check if any two inputs with same proj have different q!
            # Encode (proj << 1) | bit_q: collision with diff q iff two consecutive entries differ ONLY in bit 0!
            key = (proj << np.uint64(1)) | bits_by_q[q].astype(np.uint64)
            uk = np.unique(key)
            # Diff-q collision iff any adjacent entries in uk have (uk[i] >> 1) == (uk[i+1] >> 1)!
            if not np.any((uk[1:] >> np.uint64(1)) == (uk[:-1] >> np.uint64(1))):
                cur_mask ^= (1 << w)
                kept.remove(w)
        # Count unique patterns on minimal support `kept`
        sup_proj = state64 & np.uint64(cur_mask)
        n_pats = len(np.unique(sup_proj))
        print(f"    q{q:2d} (next=L{nu:5d}, rows={rows_free:2d}): is_quad_32={is_quad} | min_support({len(kept)})={kept} | pats={n_pats:,}/{1<<len(kept):,}", flush=True)

    print(f"  Done {cut_name} in {time.time()-t1:.1f}s", flush=True)

CUTS = {
    12090: "AFTER_L12090_05_InvDiv2",
    12955: "BEFORE_14_ROWS_05_InvDiv2",
    13574: "AFTER_ROW5_L13575",
    14748: "AFTER_ROW7_L14749",
    15921: "MID_05_InvDiv2_ROW9",
    17683: "AFTER_ROW12_L17684",
    29169: "START_06_InvDiv1_COND",
}

for pc, raw in enumerate(lines):
    if pc in CUTS:
        analyze_cut(CUTS[pc], pc + 1)
    toks = raw.strip().split()
    if not toks:
        continue
    g = toks[0]
    if g == "PUSH_CONDITION":
        cstack.append(cbit_zero.get(toks[2], 0))
    elif g == "POP_CONDITION":
        cstack.pop()
    elif g == "BIT_INVERT":
        if c_active(toks):
            bn = toks[1]
            cbit_zero[bn] = cbit_zero.get(bn, 0) ^ 1
    elif g == "HMR":
        if c_active(toks):
            st[int(toks[1][1:])][:] = 0
            cbit_zero[toks[2]] = 0
    elif g == "X":
        if c_active(toks):
            st[int(toks[1][1:])] ^= valid_mask
    elif g == "CX":
        if c_active(toks):
            st[int(toks[2][1:])] ^= st[int(toks[1][1:])]
    elif g == "CCX":
        if c_active(toks):
            st[int(toks[3][1:])] ^= (st[int(toks[1][1:])] & st[int(toks[2][1:])])
    elif g == "SWAP":
        if c_active(toks):
            a, b = int(toks[1][1:]), int(toks[2][1:])
            st[a], st[b] = st[b], st[a]
    elif g == "CSWAP":
        if c_active(toks):
            a, b, c = int(toks[1][1:]), int(toks[2][1:]), int(toks[3][1:])
            d = (st[b] ^ st[c]) & st[a]
            st[b] ^= d
            st[c] ^= d
    if pc > 29175:
        break

print(f"\nALL DONE in {time.time()-t0:.1f}s!", flush=True)
'''

OUT_SCRIPT.write_text(BODY.replace("__KMX_B64__", b64))
print(f"Wrote {OUT_SCRIPT} ({OUT_SCRIPT.stat().st_size} bytes)")
