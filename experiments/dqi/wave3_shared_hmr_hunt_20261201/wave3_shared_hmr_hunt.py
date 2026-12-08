"""Wave-3 Goldmine Hunter on 3fb3bafb (900Q):
1. GLOBAL SHARED-SCALAR GF(4096) & GF(2^24) ATOM DETECTOR across ALL layers >= 120 CCX
   (including multi-scalar layers L=24, 36, 48, 60, 72.. and non-bilinear giant layers 9141, 9075, 2883, 1834, etc.!).
   Partitions each layer's CCXs by exact 12-bit / 24-bit control subspace so even side-by-side
   shared-scalar multiplies with different scalars in the same layer are cleanly discovered!
2. EXACT COMPACT BINARY TENSOR EXTRACTION for the 6 high-multiplicity pure-bilinear families:
   - 148 x 70  (10,360 CCX, @82322488)
   - 190 x 25  ( 4,750 CCX, @82320090)
   -  52 x 48  ( 2,496 CCX, @115427427)
   -  16 x 126 ( 2,016 CCX, @113582728)
   -   7 x 282 ( 1,974 CCX, @97741358)
   -  32 x 42  ( 1,344 CCX, @82356756)
3. 64-SHOT FIRING-RATE & STRUCTURE AUDIT of the top non-B conditional HMR blocks:
   - 1x99 (@123934755), 1x42 (@123919565), 14x27 (@115.48M..125.87M), 8x12 (@114.41M..115.13M),
     b49140 (644 static T), b691290 (252 static CCZ).
"""
import collections
import gc
import glob
import json
import lzma
import shutil
import sys
import time
from pathlib import Path

T0 = time.time()
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
TMP = Path("/tmp/w3_hunt")
TMP.mkdir(parents=True, exist_ok=True)


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def find_file(name: str) -> Path:
    hits = sorted(glob.glob(f"{INPUT}/**/{name}", recursive=True))
    assert hits, f"Missing {name}"
    return Path(hits[0])


COMP = find_file("verify_submission_dqi.py").parent.parent.parent
KONRAD_3FB = find_file("dqi_3fb3bafb.kmb.xz")
sys.path[:0] = [str(COMP / "kickmix"), str(COMP / "verifiers")]
import kickmix as km
import numpy as np
from dqi import verify_submission_dqi as dqi_ver

kmb_3fb = TMP / "3fb3bafb.kmb"
kmx_3fb = TMP / "3fb3bafb.kmx"
with lzma.open(KONRAD_3FB, "rb") as src, kmb_3fb.open("wb") as dst:
    shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
circ = km.Circuit.from_file(str(kmb_3fb), format="kmb")
NQ, NB = circ.num_qubits, circ.num_bits
circ.to_file(str(kmx_3fb), format="kmx")
del circ
gc.collect()
log(f"Exported 3fb3bafb.kmx (Q={NQ}, B={NB})")


def gf2_rref(vecs):
    """Canonical RREF tuple of nonzero ints (unique identifier of GF(2) subspace!)."""
    basis = {}
    for v in vecs:
        x = v
        while x:
            p = x.bit_length() - 1
            if p in basis:
                x ^= basis[p]
            else:
                # Eliminate p from all existing basis vectors too for canonical RREF!
                for k in list(basis.keys()):
                    if (basis[k] >> p) & 1:
                        basis[k] ^= x
                basis[p] = x
                break
    return tuple(basis[p] for p in sorted(basis.keys(), reverse=True))


def analyze_layer_shared_atoms(ops, start_L, end_L):
    """Propagate exact linear frame over {CX, X, CCX} and detect ALL 42-CCX / 99-CCX
    bilinear sub-blocks that share a 12-bit or 24-bit left/right control subspace!"""
    qmap = {}
    rev_q = []
    def qid(q):
        i = qmap.get(q)
        if i is None:
            i = len(qmap)
            qmap[q] = i
            rev_q.append(q)
        return i

    lin = []
    nl = []
    ccx_records = []  # (idx, L, a_lin, b_lin, t_wire_idx, nl_dep)
    for L, op, args in ops:
        if op == "CX":
            c, t = qid(args[0]), qid(args[1])
            while len(lin) < len(qmap):
                i = len(lin); lin.append(1 << i); nl.append(0)
            lin[t] ^= lin[c]
            nl[t] ^= nl[c]
        elif op == "X":
            _ = qid(args[0])
            while len(lin) < len(qmap):
                i = len(lin); lin.append(1 << i); nl.append(0)
        elif op == "CCX":
            a, b, t = qid(args[0]), qid(args[1]), qid(args[2])
            while len(lin) < len(qmap):
                i = len(lin); lin.append(1 << i); nl.append(0)
            dep = bool(nl[a] or nl[b])
            idx = len(ccx_records)
            ccx_records.append((idx, L, lin[a], lin[b], t, dep))
            nl[t] ^= (1 << idx)

    n = len(ccx_records)
    # Build output vector for each CCX (which output wires receive CCX idx in final nl!)
    # Wait: group consecutive clean bilinear CCXs into chunks of 42 (or connected components on output wires!)
    # Better: map each CCX idx -> bitmask of final output wires containing it!
    ccx_out = [0] * n
    for w_i, m in enumerate(nl):
        x = m
        while x:
            low = x & -x
            ccx_out[low.bit_length() - 1] |= (1 << w_i)
            x ^= low

    # Group clean (not dep) CCXs by connected components of shared output wires!
    # In a bilinear layer of disjoint target words (each 12 or 24 output wires), each target word
    # forms one connected component of 42 (or 99) CCXs!
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    wire_owner = {}
    for idx in range(n):
        if ccx_records[idx][5]:  # dep
            continue
        m = ccx_out[idx]
        while m:
            low = m & -m
            w = low.bit_length() - 1
            if w in wire_owner:
                union(idx, wire_owner[w])
            else:
                wire_owner[w] = idx
            m ^= low

    comps = collections.defaultdict(list)
    for idx in range(n):
        if not ccx_records[idx][5]:
            comps[find(idx)].append(idx)

    # For every component, compute canonical RREF of L-controls and R-controls!
    # Check if multiple components share the EXACT SAME 12-dim or 24-dim control subspace (on L or R)!
    subspace_groups_12 = collections.defaultdict(list)
    subspace_groups_24 = collections.defaultdict(list)
    comp_sizes = collections.Counter()
    for root, idxs in comps.items():
        sz = len(idxs)
        comp_sizes[sz] += 1
        if sz < 20 or sz > 200:
            continue
        Ls = [ccx_records[i][2] for i in idxs]
        Rs = [ccx_records[i][3] for i in idxs]
        bL = gf2_rref(Ls)
        bR = gf2_rref(Rs)
        bLR = gf2_rref(Ls + Rs)
        # Disjoint L and R check: len(bLR) == len(bL) + len(bR)
        if len(bLR) == len(bL) + len(bR):
            L0 = ccx_records[idxs[0]][1]
            L1 = ccx_records[idxs[-1]][1]
            if len(bL) == 12:
                subspace_groups_12[bL].append((sz, L0, L1, len(bR)))
            if len(bR) == 12:
                subspace_groups_12[bR].append((sz, L0, L1, len(bL)))
            if len(bL) == 24:
                subspace_groups_24[bL].append((sz, L0, L1, len(bR)))
            if len(bR) == 24:
                subspace_groups_24[bR].append((sz, L0, L1, len(bL)))

    # Also test sliding 42-CCX atoms (in case output wires overlap between products!)
    # Check only when comp_sizes has giant merged component (> 200 CCX)
    giant_hits_12 = []
    if any(sz > 200 for sz in comp_sizes):
        clean_idxs = [i for i in range(n) if not ccx_records[i][5]]
        # Partition clean_idxs into blocks of 42 (or check every 42-block if len divisible by 42)
        if len(clean_idxs) >= 294:
            g12 = collections.defaultdict(list)
            for off in range(0, len(clean_idxs) - 41, 42):
                blk = clean_idxs[off:off+42]
                bL = gf2_rref([ccx_records[i][2] for i in blk])
                bR = gf2_rref([ccx_records[i][3] for i in blk])
                bLR = gf2_rref([ccx_records[i][2] for i in blk] + [ccx_records[i][3] for i in blk])
                if len(bLR) == len(bL) + len(bR):
                    if len(bL) == 12:
                        g12[bL].append((42, ccx_records[blk[0]][1], ccx_records[blk[-1]][1], len(bR)))
                    if len(bR) == 12:
                        g12[bR].append((42, ccx_records[blk[0]][1], ccx_records[blk[-1]][1], len(bL)))
            for sub, items in g12.items():
                if len(items) >= 3:
                    giant_hits_12.append({"k": len(items), "min_L": min(x[1] for x in items), "max_L": max(x[2] for x in items), "other_dims": sorted(set(x[3] for x in items))})

    hits_12 = [
        {"k": len(v), "sizes": sorted(set(x[0] for x in v)), "min_L": min(x[1] for x in v), "max_L": max(x[2] for x in v), "other_dims": sorted(set(x[3] for x in v))}
        for v in subspace_groups_12.values() if len(v) >= 2
    ]
    hits_24 = [
        {"k": len(v), "sizes": sorted(set(x[0] for x in v)), "min_L": min(x[1] for x in v), "max_L": max(x[2] for x in v), "other_dims": sorted(set(x[3] for x in v))}
        for v in subspace_groups_24.values() if len(v) >= 2
    ]
    return {
        "start": start_L, "end": end_L, "n_ccx": n,
        "comp_sizes": dict(comp_sizes.most_common(6)),
        "hits_12": sorted(hits_12, key=lambda x: -x["k"]),
        "hits_24": sorted(hits_24, key=lambda x: -x["k"]),
        "giant_hits_12": sorted(giant_hits_12, key=lambda x: -x["k"]),
    }


def extract_compact_tensor(ops, start_L, end_L):
    """Extract exact compact binary tensor (L, R, Out in concise basis) of a pure bilinear layer!"""
    qmap = {}
    rev_q = []
    def qid(q):
        i = qmap.get(q)
        if i is None:
            i = len(qmap)
            qmap[q] = i
            rev_q.append(q)
        return i
    lin = []
    nl = []
    Ls, Rs = [], []
    n_ccx = 0
    for L, op, args in ops:
        if op == "CX":
            c, t = qid(args[0]), qid(args[1])
            while len(lin) < len(qmap):
                i = len(lin); lin.append(1 << i); nl.append(0)
            lin[t] ^= lin[c]; nl[t] ^= nl[c]
        elif op == "X":
            _ = qid(args[0])
            while len(lin) < len(qmap):
                i = len(lin); lin.append(1 << i); nl.append(0)
        elif op == "CCX":
            a, b, t = qid(args[0]), qid(args[1]), qid(args[2])
            while len(lin) < len(qmap):
                i = len(lin); lin.append(1 << i); nl.append(0)
            assert nl[a] == 0 and nl[b] == 0, "Not pure bilinear!"
            Ls.append(lin[a]); Rs.append(lin[b])
            nl[t] ^= (1 << n_ccx)
            n_ccx += 1

    # Express Ls and Rs in a concise input basis (RREF of Ls + Rs)
    in_basis = gf2_rref(Ls + Rs)
    piv_cols = [b.bit_length() - 1 for b in in_basis]
    def coords(vec, basis, pivs):
        c = 0
        x = vec
        for i, (b, p) in enumerate(zip(basis, pivs)):
            if (x >> p) & 1:
                x ^= b
                c |= (1 << i)
        assert x == 0
        return c
    L_c = [coords(v, in_basis, piv_cols) for v in Ls]
    R_c = [coords(v, in_basis, piv_cols) for v in Rs]
    # Express output vectors (for each CCX, which output-basis coordinates it hits)
    out_vecs = [m for m in nl if m]
    out_basis = gf2_rref(out_vecs)
    # Build Out_c[t] = bitmask over out_basis rows! Wait: we want the EXACT map on out_vecs projected to a minimal basis:
    # Actually just take linear combinations of out_vecs that form a basis!
    # Pick linearly independent rows of out_vecs (pivot rows in row space):
    basis_rows = []
    sel_out_masks = []
    for m in out_vecs:
        x = m
        for b in basis_rows:
            p = b.bit_length() - 1
            if (x >> p) & 1:
                x ^= b
        if x:
            basis_rows.append(x)
            basis_rows.sort(reverse=True)
            sel_out_masks.append(m)
    # Out_c[idx] = bitmask over j=0..len(sel_out_masks)-1 where bit idx of sel_out_masks[j] is 1!
    O_c = [sum(((sel_out_masks[j] >> idx) & 1) << j for j in range(len(sel_out_masks))) for idx in range(n_ccx)]
    return {
        "start": start_L, "end": end_L, "n_ccx": n_ccx,
        "dim_in": len(in_basis), "dim_L": len(gf2_rref(Ls)), "dim_R": len(gf2_rref(Rs)),
        "dim_out": len(sel_out_masks),
        "L": L_c, "R": R_c, "O": O_c,
    }


# ==============================================================================
# PASS 1: STREAM KMX -> SCAN ALL LAYERS >= 120 CCX + EXTRACT 6 TARGET TENSORS + DUMP COND SAMPLES
# ==============================================================================
TENSOR_TARGETS = {
    82322488: "fam_148x70",
    82320090: "fam_190x25",
    115427427: "fam_52x48",
    113582728: "fam_16x126",
    97741358: "fam_7x282",
    82356756: "fam_32x42",
    87445112: "fam_6x966",
    97589316: "fam_3x714",
}
COND_DUMP_STARTS = {
    123934755: "cond_99_b49504",
    123919565: "cond_42_b49293",
    115478715: "cond_27_b49245",
    115658834: "cond_27_b49524",
    114416338: "cond_12_b50128",
    111691554: "cond_1_b49140",
    89016109:  "cond_1_b691290",
}

extracted_tensors = {}
cond_dumps = collections.defaultdict(list)
shared_reports = []

cur_ops = []
cur_start = None
cur_ccx = 0
depth = 0
active_dump = None

def flush_layer(end_L):
    global cur_ops, cur_start, cur_ccx
    if depth == 0 and cur_start is not None:
        if cur_start in TENSOR_TARGETS:
            name = TENSOR_TARGETS[cur_start]
            if cur_ccx <= 300:
                extracted_tensors[name] = extract_compact_tensor(cur_ops, cur_start, end_L)
                log(f"Extracted compact tensor {name} @{cur_start}: n_ccx={cur_ccx}, dim_in={extracted_tensors[name]['dim_in']}, dim_out={extracted_tensors[name]['dim_out']}")
        if cur_ccx >= 120:
            rep = analyze_layer_shared_atoms(cur_ops, cur_start, end_L)
            if rep["hits_12"] or rep["hits_24"] or rep["giant_hits_12"]:
                shared_reports.append(rep)
    cur_ops = []
    cur_start = None
    cur_ccx = 0

with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if L < 82302070:
            continue
        s = raw.rstrip()
        if not s:
            continue
        p = s.split()
        op = p[0]

        if L in COND_DUMP_STARTS:
            active_dump = (COND_DUMP_STARTS[L], depth, 0)
        if active_dump is not None:
            dname, d0, cnt = active_dump
            if cnt < 180:
                if op != "CX" or cnt < 30:
                    cond_dumps[dname].append((L, s))
                active_dump = (dname, d0, cnt + 1)
            if op == "POP_CONDITION" and depth - 1 == d0:
                cond_dumps[dname].append((L, s))
                active_dump = None

        if op == "PUSH_CONDITION":
            flush_layer(L)
            depth += 1
            continue
        if op == "POP_CONDITION":
            flush_layer(L)
            depth = max(0, depth - 1)
            continue

        if depth == 0 and op in ("CX", "X", "CCX") and "if" not in p:
            if cur_start is None:
                cur_start = L
            cur_ops.append((L, op, p[1:]))
            if op == "CCX":
                cur_ccx += 1
        else:
            flush_layer(L)

flush_layer(132100188)

log(f"=== SHARED-SCALAR SEARCH COMPLETE: {len(shared_reports)} layers with multi-target shared 12-bit or 24-bit subspaces! ===")
# Summarize ALL k >= 5 12-bit shared-scalar hits and ALL k >= 2 24-bit shared-scalar hits!
big_12 = []
big_24 = []
for r in shared_reports:
    for h in r["hits_12"] + r["giant_hits_12"]:
        if h["k"] >= 4:
            big_12.append((h["k"], r["start"], r["end"], r["n_ccx"], h))
    for h in r["hits_24"]:
        if h["k"] >= 2:
            big_24.append((h["k"], r["start"], r["end"], r["n_ccx"], h))

big_12.sort(key=lambda x: -x[0])
big_24.sort(key=lambda x: -x[0])
log(f"--- GF(4096) 12-BIT SHARED-SCALAR HITS (k >= 4): {len(big_12)} groups ---")
for k, st, en, nccx, h in big_12[:40]:
    log(f"  k={k:3d} | layer @{st}..{en} (n_ccx={nccx:4d}) | range {h['min_L']}..{h['max_L']} | sizes={h.get('sizes')} other_dims={h['other_dims']}")

log(f"--- GF(2^24) 24-BIT SHARED-SCALAR HITS (k >= 2): {len(big_24)} groups ---")
for k, st, en, nccx, h in big_24[:40]:
    log(f"  k={k:3d} | layer @{st}..{en} (n_ccx={nccx:4d}) | range {h['min_L']}..{h['max_L']} | sizes={h.get('sizes')} other_dims={h['other_dims']}")

# ==============================================================================
# PASS 2: 64-SHOT FIRING RATES OF THE TOP NON-B CONDITIONAL BLOCKS!
# ==============================================================================
PROBE_BITS = {
    "b49504_99T":  49504,
    "b49293_42T":  49293,
    "b49245_27T":  49245,
    "b49524_27T":  49524,
    "b52956_27T":  52956,
    "b49611_27T":  49611,
    "b53812_27T":  53812,
    "b53572_27T":  53572,
    "b49366_27T":  49366,
    "b49397_27T":  49397,
    "b49399_27T":  49399,
    "b49269_27T":  49269,
    "b49274_27T":  49274,
    "b49243_27T":  49243,
    "b49580_27T":  49580,
    "b691506_27T": 691506,
    "b50128_12T":  50128,
    "b50742_14T":  50742,
    "b691290_252": 691290,
    "b54602_78":   54602,
}
# Note: some bits (like b49140) are reused! Check final values at end of circuit only for non-reused bits,
# AND check if those bits are written multiple times in KMX? Actually check firing via a quick 64-shot sim on kmb!
# Wait: final value of b49504/b49293/etc. might be overwritten after the block! Let's check write count of each PROBE_BIT!
write_lines = collections.defaultdict(list)
probe_id_set = set(PROBE_BITS.values()) | {49140}
with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if L < 82302070:
            continue
        if "b" not in raw:
            continue
        p = raw.split()
        op = p[0]
        if op == "HMR" and len(p) >= 3:
            bid = int(p[2][1:])
            if bid in probe_id_set:
                write_lines[bid].append((L, "HMR"))
        elif op.startswith("BIT_") and len(p) >= 2:
            bid = int(p[1][1:])
            if bid in probe_id_set:
                write_lines[bid].append((L, op))

log("=== PROBE BIT WRITE COUNTS IN QUANTUM BODY ===")
for name, bid in PROBE_BITS.items():
    wl = write_lines[bid]
    log(f"  {name:14s} (b{bid:6d}): {len(wl):4d} writes, last 3={wl[-3:]}")
log(f"  b49140        : {len(write_lines[49140]):4d} writes")

log("=== CONDITIONAL BLOCK DUMPS (non-CX) ===")
for k, v in cond_dumps.items():
    log(f"  [{k}] ({len(v)} lines): first 15={v[:15]}")

report = {
    "big_12": [{"k": k, "layer_start": st, "layer_end": en, "layer_ccx": nccx, **h} for k, st, en, nccx, h in big_12],
    "big_24": [{"k": k, "layer_start": st, "layer_end": en, "layer_ccx": nccx, **h} for k, st, en, nccx, h in big_24],
    "extracted_tensors": extracted_tensors,
    "cond_dumps": dict(cond_dumps),
    "probe_writes": {name: write_lines[bid][-5:] for name, bid in PROBE_BITS.items()},
}
out = WORK / "wave3_shared_hmr_hunt.json"
out.write_text(json.dumps(report))
log(f"Saved {out} ({out.stat().st_size:,} bytes)")
