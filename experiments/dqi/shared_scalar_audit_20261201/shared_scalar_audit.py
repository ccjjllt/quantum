"""Exact census of ALL 1-scalar shared-L GF(2^12) (42T) and GF(2^24) (99T) batches
across the ENTIRE 3fb3bafb circuit (including INSIDE multi-depth giant rounds like 9142T, 9141T, 2963T, 2898T!),
PLUS exact layer-by-layer operand wiring of B30 (819T) and B32 (421T) for zero-error replacement!
"""
import collections
import gc
import glob
import json
import lzma
import random
import shutil
import sys
import time
from pathlib import Path

T0 = time.time()
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
TMP = Path("/tmp/ss_audit")
TMP.mkdir(parents=True, exist_ok=True)


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def find_file(name: str) -> Path:
    hits = sorted(glob.glob(f"{INPUT}/**/{name}", recursive=True))
    assert hits, f"Missing {name}"
    return Path(hits[0])


COMP = find_file("verify_submission_dqi.py").parent.parent.parent
KONRAD_3FB = find_file("dqi_3fb3bafb.kmb.xz")
sys.path[:0] = [str(COMP / "kickmix")]
import kickmix as km

kmb_3fb = TMP / "3fb3bafb.kmb"
kmx_3fb = TMP / "3fb3bafb.kmx"
with lzma.open(KONRAD_3FB, "rb") as src, kmb_3fb.open("wb") as dst:
    shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
circ = km.Circuit.from_file(str(kmb_3fb), format="kmb")
NQ, NB = circ.num_qubits, circ.num_bits
circ.to_file(str(kmx_3fb), format="kmx")
del circ
gc.collect()
log(f"Wrote 3fb3bafb.kmx (Q={NQ}, B={NB})")

# ==============================================================================
# PART 1: Track 128-bit XOR linear frame across the ENTIRE quantum body (fast O(1)!)
# Every CCX creates a product; we group consecutive CCXs into atomic 42T / 99T / etc. blocks
# OR even simpler & 100% general:
#   Group ALL CCXs inside each top-level segment by their 12-dim L-subspace (or R-subspace) at the moment they fire!
# Wait: how do we detect atomic 42T GF(2^12) multiplications inside a 9142T round?
#   In 3fb3bafb, each 42T multiply is emitted consecutively (or interleaved?) with 42 CCXs whose L vectors span a 12-dim subspace
#   and R vectors span a 12-dim subspace!
#   Even better: partition every CCX sequence into maximal runs of same-depth CCXs, AND inside each depth layer,
#   detect connected components of shared target wires (exact 12-bit / 24-bit output words!) and compute the exact
#   canonical RREF basis of each component's L-space and R-space!
# ==============================================================================
FIRST_Q = 82302070
rng128 = random.Random(20261201)
CONST1 = rng128.getrandbits(128) | 1


def rref_sig(vecs):
    """Canonical signature of the GF(2) span of a list of 128-bit ints -> (rank, tuple_of_rref_rows)."""
    piv = {}
    for v in vecs:
        vv = v
        while vv:
            msb = vv.bit_length() - 1
            if msb in piv:
                vv ^= piv[msb]
            else:
                piv[msb] = vv
                break
    # Full RREF (back-substitute) so signature is 100% basis-invariant!
    rows = []
    for msb in sorted(piv.keys()):
        v = piv[msb]
        for p_msb, p_v in rows:
            if (v >> p_msb) & 1:
                v ^= p_v
        rows.append((msb, v))
    # Back-substitute downward too
    rref = []
    for i in range(len(rows) - 1, -1, -1):
        msb, v = rows[i]
        for j in range(len(rref)):
            p_msb, p_v = rref[j]
            if (v >> p_msb) & 1:
                v ^= p_v
        rref.append((msb, v))
    return len(rref), tuple(v for _, v in sorted(rref))


def union_rank(sig1, sig2):
    piv = {}
    for v in sig1 + sig2:
        vv = v
        while vv:
            msb = vv.bit_length() - 1
            if msb in piv:
                vv ^= piv[msb]
            else:
                piv[msb] = vv
                break
    return len(piv)


# Track global 128-bit frame + depth inside each non-HMR segment
L_fp = [rng128.getrandbits(128) | 1 for _ in range(NQ)]
q_depth = [0] * NQ
# Store CCXs per non-HMR unconditional segment: list of (line, depth, v1, v2, t, t_new_fp)
seg_ccxs = []
# Also track segment start/end and total CCXs
cond_depth = 0

# Stats collected across ALL segments!
total_42_atoms = 0
total_99_atoms = 0
batch_hist_42 = collections.Counter()   # batch size k -> number of batches of k 42T mults sharing exact 12-dim scalar!
batch_hist_99 = collections.Counter()   # batch size k -> number of batches of k 99T mults sharing exact 24-dim scalar!
pencil24_hist_42 = collections.Counter()  # size k of 2-scalar (dim 24) pencils of 42T mults!
top_shared42_batches = []  # (k, line, seg_ccx_total, side)
top_shared99_batches = []
seg_breakdown = []  # top 30 largest segments with their exact internal 42T / 99T shared-scalar breakdown!

# Also capture exact layer wiring of B30 and B32!
B30_RANGE = (122458098, 122617128)
B32_RANGE = (123233359, 123271380)
b30_ops = []
b32_ops = []


def analyze_segment(ccxs):
    global total_42_atoms, total_99_atoms
    n = len(ccxs)
    if n < 42:
        return
    # Group by depth layer!
    by_depth = collections.defaultdict(list)
    for item in ccxs:
        by_depth[item[1]].append(item)

    seg_42_atoms = 0
    seg_42_shared_groups = []
    seg_99_atoms = 0
    seg_99_shared_groups = []

    for d, items in sorted(by_depth.items()):
        m = len(items)
        if m < 42:
            continue
        # Partition `items` into consecutive chunks of 42 (or 99) and check if each chunk has (rkL==12, rkR==12) or (rkL==24, rkR==24)!
        # Better: scan linearly; try matching 99 first if m >= 99 and chunk[:99] has rkL==24, rkR==24, else 42 if rkL==12, rkR==12!
        idx = 0
        layer_42 = []  # (line, sigL, sigR)
        layer_99 = []  # (line, sigL, sigR)
        while idx < m:
            matched = False
            if idx + 42 <= m:
                ch = items[idx : idx + 42]
                rkL, sL = rref_sig([x[2] for x in ch])
                rkR, sR = rref_sig([x[3] for x in ch])
                if rkL == 12 and rkR == 12:
                    layer_42.append((ch[0][0], sL, sR))
                    idx += 42
                    matched = True
            if not matched and idx + 99 <= m:
                ch = items[idx : idx + 99]
                rkL, sL = rref_sig([x[2] for x in ch])
                rkR, sR = rref_sig([x[3] for x in ch])
                if rkL == 24 and rkR == 24:
                    layer_99.append((ch[0][0], sL, sR))
                    idx += 99
                    matched = True
            if not matched:
                idx += 1

        # Count shared-scalar batches in `layer_42`! (Check BOTH L-shared AND R-shared; pick larger!)
        if layer_42:
            seg_42_atoms += len(layer_42)
            total_42_atoms += len(layer_42)
            # Group by exact L-span OR exact R-span (greedy: check L counts and R counts)
            cntL = collections.Counter(x[1] for x in layer_42)
            cntR = collections.Counter(x[2] for x in layer_42)
            # Assign each atom to whichever side has larger group (avoid double-counting!)
            used = [False] * len(layer_42)
            # Sort candidate scalar groups by size descending
            cand = [(c, "L", sig) for sig, c in cntL.items() if c >= 2] + [(c, "R", sig) for sig, c in cntR.items() if c >= 2]
            cand.sort(key=lambda x: -x[0])
            for _, side, sig in cand:
                idxs = [i for i, x in enumerate(layer_42) if (not used[i]) and (x[1] if side == "L" else x[2]) == sig]
                if len(idxs) >= 2:
                    for i in idxs:
                        used[i] = True
                    k = len(idxs)
                    batch_hist_42[k] += 1
                    seg_42_shared_groups.append((k, side, d))
                    if k >= 7:
                        top_shared42_batches.append((k, layer_42[idxs[0]][0], n, side, d))
            # Check remaining unused 42T atoms: do they form a dim-24 pencil on L or R?
            rem = [layer_42[i] for i in range(len(layer_42)) if not used[i]]
            if len(rem) >= 4:
                rk_rem_L, _ = rref_sig([v for x in rem for v in x[1]])
                rk_rem_R, _ = rref_sig([v for x in rem for v in x[2]])
                if rk_rem_L <= 24:
                    pencil24_hist_42[len(rem)] += 1
                elif rk_rem_R <= 24:
                    pencil24_hist_42[len(rem)] += 1

        if layer_99:
            seg_99_atoms += len(layer_99)
            total_99_atoms += len(layer_99)
            cntL = collections.Counter(x[1] for x in layer_99)
            cntR = collections.Counter(x[2] for x in layer_99)
            used = [False] * len(layer_99)
            cand = [(c, "L", sig) for sig, c in cntL.items() if c >= 2] + [(c, "R", sig) for sig, c in cntR.items() if c >= 2]
            cand.sort(key=lambda x: -x[0])
            for _, side, sig in cand:
                idxs = [i for i, x in enumerate(layer_99) if (not used[i]) and (x[1] if side == "L" else x[2]) == sig]
                if len(idxs) >= 2:
                    for i in idxs:
                        used[i] = True
                    k = len(idxs)
                    batch_hist_99[k] += 1
                    seg_99_shared_groups.append((k, side, d))
                    top_shared99_batches.append((k, layer_99[idxs[0]][0], n, side, d))

    if n >= 400 or seg_42_shared_groups or seg_99_shared_groups:
        seg_breakdown.append({
            "sL": ccxs[0][0],
            "ccx": n,
            "depths": len(by_depth),
            "atoms_42": seg_42_atoms,
            "shared_42": seg_42_shared_groups[:20],
            "atoms_99": seg_99_atoms,
            "shared_99": seg_99_shared_groups[:10],
        })


log("Pass 1: Scanning entire 3fb3bafb.kmx for shared-scalar 42T & 99T batches ...")
with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if L < FIRST_Q:
            continue
        if B30_RANGE[0] <= L <= B30_RANGE[1]:
            b30_ops.append((L, raw.strip()))
        elif B32_RANGE[0] <= L <= B32_RANGE[1]:
            b32_ops.append((L, raw.strip()))

        p = raw.split()
        if not p:
            continue
        op = p[0]

        if op == "CX" and len(p) == 3 and cond_depth == 0:
            c, t = int(p[1][1:]), int(p[2][1:])
            L_fp[t] ^= L_fp[c]
            if q_depth[c] > q_depth[t]:
                q_depth[t] = q_depth[c]
            continue

        if op == "PUSH_CONDITION":
            if seg_ccxs:
                analyze_segment(seg_ccxs); seg_ccxs = []
            cond_depth += 1
            continue
        if op == "POP_CONDITION":
            if seg_ccxs:
                analyze_segment(seg_ccxs); seg_ccxs = []
            if cond_depth > 0:
                cond_depth -= 1
            continue
        if cond_depth > 0:
            continue
        if len(p) >= 2 and p[-2] == "if":
            if op in ("CCX", "CCZ", "CSWAP", "CX", "SWAP", "X", "HMR", "R"):
                if seg_ccxs:
                    analyze_segment(seg_ccxs); seg_ccxs = []
            continue

        if op == "X":
            q = int(p[1][1:])
            L_fp[q] ^= CONST1
        elif op == "SWAP":
            q1, q2 = int(p[1][1:]), int(p[2][1:])
            L_fp[q1], L_fp[q2] = L_fp[q2], L_fp[q1]
            q_depth[q1], q_depth[q2] = q_depth[q2], q_depth[q1]
        elif op == "CCX":
            c1, c2, t = int(p[1][1:]), int(p[2][1:]), int(p[3][1:])
            d = max(q_depth[c1], q_depth[c2]) + 1
            v1, v2 = L_fp[c1], L_fp[c2]
            new_fp = rng128.getrandbits(128) | 1
            seg_ccxs.append((L, d, v1, v2, t, new_fp))
            L_fp[t] = new_fp
            q_depth[t] = d
        elif op in ("HMR", "R"):
            if seg_ccxs:
                analyze_segment(seg_ccxs); seg_ccxs = []
            q = int(p[1][1:])
            L_fp[q] = rng128.getrandbits(128) | 1
            q_depth[q] = 0
        elif op in ("CCZ", "CSWAP"):
            if seg_ccxs:
                analyze_segment(seg_ccxs); seg_ccxs = []
            if op == "CSWAP":
                q1, q2 = int(p[2][1:]), int(p[3][1:])
                L_fp[q1] = rng128.getrandbits(128) | 1
                L_fp[q2] = rng128.getrandbits(128) | 1
                q_depth[q1] = q_depth[q2] = 0

if seg_ccxs:
    analyze_segment(seg_ccxs)

# Compute exact savings of k=7 -> 285T (-9 T per 7 words) on all shared-42 batches!
total_shared42_words = sum(k * c for k, c in batch_hist_42.items())
sav_k7 = sum((k // 7) * 9 * c for k, c in batch_hist_42.items())
# Also compute projected savings if k>=4 achieves -3 T/word or -5 T/word!
sav_3per = sum(k * 3 * c for k, c in batch_hist_42.items() if k >= 4)
total_pencil24_words = sum(k * c for k, c in pencil24_hist_42.items())

log(f"=== SHARED-SCALAR CENSUS COMPLETE ===")
log(f"  Total 42T atoms detected: {total_42_atoms} ({total_42_atoms*42} CCX)")
log(f"  Exact 1-scalar shared 42T batches: {dict(sorted(batch_hist_42.items()))}")
log(f"  Total 1-scalar shared 42T words: {total_shared42_words} ({total_shared42_words*42} CCX)")
log(f"  IMMEDIATE EXACT SAVINGS of codex fourier.py (k=7 -> 285T, -9 per 7): -{sav_k7} CCX!")
log(f"  2-scalar pencil (dim<=24) 42T batches: {dict(sorted(pencil24_hist_42.items()))} (total {total_pencil24_words} words = {total_pencil24_words*42} CCX)")
log(f"  Total 99T atoms detected: {total_99_atoms} ({total_99_atoms*99} CCX)")
log(f"  Exact 1-scalar shared 99T batches: {dict(sorted(batch_hist_99.items()))}")

# ==============================================================================
# PART 2: Exact layer-by-layer GF(2^24) operand wiring of B30 (819T) and B32 (421T)!
# ==============================================================================
def trace_layers(name, ops):
    # Track exact qubit set (as bitmask of initial wire IDs + layer output IDs) through the block!
    # Wait: simplify by tracking wire-set of each qubit before/after each 99T layer!
    wset = {q: {f"q{q}"} for q in range(NQ)}
    wdepth = [0] * NQ
    cur_layer_ccx = []
    layers = []
    cur_d = None
    in_cond = 0
    for L, s in ops[1:-1]:  # skip outer PUSH/POP
        p = s.split()
        if not p:
            continue
        op = p[0]
        if op == "PUSH_CONDITION": in_cond += 1; continue
        if op == "POP_CONDITION":
            if in_cond > 0: in_cond -= 1
            continue
        if in_cond > 0 or (len(p) >= 2 and p[-2] == "if"):
            continue
        if op == "CX":
            c, t = int(p[1][1:]), int(p[2][1:])
            wset[t] = wset[t] ^ wset[c]
            wdepth[t] = max(wdepth[t], wdepth[c])
        elif op == "SWAP":
            q1, q2 = int(p[1][1:]), int(p[2][1:])
            wset[q1], wset[q2] = wset[q2], wset[q1]
            wdepth[q1], wdepth[q2] = wdepth[q2], wdepth[q1]
        elif op == "HMR":
            q = int(p[1][1:])
            wset[q] = set()
            wdepth[q] = 0
        elif op == "CCX":
            c1, c2, t = int(p[1][1:]), int(p[2][1:]), int(p[3][1:])
            d = max(wdepth[c1], wdepth[c2]) + 1
            if cur_d is not None and d != cur_d and len(cur_layer_ccx) >= 40:
                layers.append((cur_d, cur_layer_ccx))
                cur_layer_ccx = []
            cur_d = d
            cur_layer_ccx.append((L, c1, c2, t, set(wset[c1]), set(wset[c2])))
            lid = f"L{len(layers)}_{t}"
            wset[t] = {lid}
            wdepth[t] = d
    if cur_layer_ccx:
        layers.append((cur_d, cur_layer_ccx))

    out = []
    for li, (d, items) in enumerate(layers):
        uL = set(); uR = set(); ts = set()
        for _, _, _, t, sL, sR in items:
            uL |= sL; uR |= sR; ts.add(t)
        out.append({
            "layer": li, "depth": d, "ccx": len(items),
            "sL": items[0][0], "eL": items[-1][0],
            "L_sources": sorted(uL)[:30], "L_src_cnt": len(uL),
            "R_sources": sorted(uR)[:30], "R_src_cnt": len(uR),
            "targets": sorted(ts),
        })
        log(f"  {name} Layer[{li}] d={d} ccx={len(items):3d} ({items[0][0]}..{items[-1][0]}): L={len(uL)} {sorted(uL)[:6]} | R={len(uR)} {sorted(uR)[:6]} -> T({len(ts)})={sorted(ts)[:6]}")
    return out


b30_layers = trace_layers("B30", b30_ops)
b32_layers = trace_layers("B32", b32_ops)

seg_breakdown.sort(key=lambda x: -x["ccx"])
report = {
    "total_42_atoms": total_42_atoms,
    "batch_hist_42": {str(k): v for k, v in sorted(batch_hist_42.items())},
    "total_shared42_words": total_shared42_words,
    "exact_sav_fourier_k7": sav_k7,
    "pencil24_hist_42": {str(k): v for k, v in sorted(pencil24_hist_42.items())},
    "total_pencil24_words": total_pencil24_words,
    "total_99_atoms": total_99_atoms,
    "batch_hist_99": {str(k): v for k, v in sorted(batch_hist_99.items())},
    "top_shared42_batches": sorted(top_shared42_batches, key=lambda x: -x[0])[:60],
    "top_shared99_batches": sorted(top_shared99_batches, key=lambda x: -x[0])[:40],
    "top35_segments": seg_breakdown[:35],
    "b30_layers": b30_layers,
    "b32_layers": b32_layers,
}
(WORK / "shared_scalar_audit.json").write_text(json.dumps(report, indent=2))
log("Saved shared_scalar_audit.json! ALL DONE!")
