"""Wave-3 Deep Quantum X-Ray on 3fb3bafb (900Q):
1. True nonlinear-layer segmentation (splitting ONLY on non-{CX,X,CCX} ops, NO arbitrary line-gap cutoff!)
   with exact GF(2) linear-frame algebraic signature (n_ccx, rk_L, rk_R, rk_LR, rk_out, is_bilinear) for EVERY layer >= 15 CCX!
2. Complete census of ALL conditional (PUSH_CONDITION) quantum blocks ranked by 64-shot executed T/shot
   (to uncover ALL HMR deferred phase-repair opportunities & D16/B23/B30/B32 analogues!).
3. Dissection of the 2,198 extra CCX + 102 extra CCZ inside Chien-search [99.79M..104.77M]!
4. Identification of 399x26, 236x70, 214x25, 118x27, 67x31, 32x126, and [125.5M..126.2M] wide blocks!
5. Sample of Konrad's Pass-2 comparator around line 13,100,000.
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
TMP = Path("/tmp/w3_xray")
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


def gf2_rank(vecs):
    basis = []
    for v in vecs:
        x = v
        for b in basis:
            lb = b.bit_length()
            if (x >> (lb - 1)) & 1:
                x ^= b
        if x:
            basis.append(x)
            basis.sort(reverse=True)
    return len(basis)


def analyze_layer_ops(ops):
    """Exact GF(2) symbolic propagation over a pure {CX, X, CCX} sequence.
    Each CCX(a, b, t) must NOT have its controls depend on earlier CCXs (check is_bilinear!).
    Returns algebraic signature dict."""
    # Map touched qubits to compact indices 0..k-1
    qmap = {}
    def qid(q):
        i = qmap.get(q)
        if i is None:
            i = len(qmap)
            qmap[q] = i
        return i
    # Linear state: lin[idx] = bitmask of input wires, nl[idx] = set/int bitmask of CCX indices
    lin = []
    nl = []
    n_ccx = 0
    L_vecs = []
    R_vecs = []
    is_pure_bilinear = True
    ccx_depth = 0
    for op, args in ops:
        if op == "CX":
            c, t = qid(args[0]), qid(args[1])
            while len(lin) < len(qmap):
                idx = len(lin); lin.append(1 << idx); nl.append(0)
            lin[t] ^= lin[c]
            nl[t] ^= nl[c]
        elif op == "X":
            _ = qid(args[0])
            while len(lin) < len(qmap):
                idx = len(lin); lin.append(1 << idx); nl.append(0)
        elif op == "CCX":
            a, b, t = qid(args[0]), qid(args[1]), qid(args[2])
            while len(lin) < len(qmap):
                idx = len(lin); lin.append(1 << idx); nl.append(0)
            if nl[a] or nl[b]:
                is_pure_bilinear = False
            L_vecs.append(lin[a])
            R_vecs.append(lin[b])
            nl[t] ^= (1 << n_ccx)
            n_ccx += 1
    # Check how many distinct output wires carry nonlinear terms
    out_nl = [m for m in nl if m]
    rk_L = gf2_rank(L_vecs)
    rk_R = gf2_rank(R_vecs)
    rk_LR = gf2_rank(L_vecs + R_vecs)
    rk_out = gf2_rank(out_nl) if len(out_nl) <= 600 else len(out_nl)
    return {
        "n_ccx": n_ccx,
        "n_q": len(qmap),
        "bilinear": is_pure_bilinear,
        "rk_L": rk_L,
        "rk_R": rk_R,
        "rk_LR": rk_LR,
        "rk_out": rk_out,
        "n_out_wires": len(out_nl),
    }


# ==============================================================================
# PASS 1: STREAM KMX -> TRUE NONLINEAR LAYERS + CONDITIONAL BLOCKS + CHIEN-99M EXTRAS + KONRAD COMP
# ==============================================================================
konrad_comp_snip = []
layers_meta = []        # all top-level {CX,X,CCX} layers with n_ccx >= 15
sig_counter = collections.Counter()
sig_examples = {}

cur_ops = []
cur_start = None
cur_ccx = 0
cur_prev = ""

# Conditional blocks (top-level depth 0 -> 1) in quantum body [82302070..)
cond_stack = []
cond_blocks = []  # outside [99791800..104780000]
chien_blocks = [] # inside [99791800..104780000]
hmr_producers = {}  # bit_id -> last HMR line

def flush_layer(end_L, next_op):
    global cur_ops, cur_start, cur_ccx
    if cur_ccx >= 15 and len(cond_stack) == 0:
        sig = analyze_layer_ops(cur_ops)
        sig["start"] = cur_start
        sig["end"] = end_L
        sig["prev"] = cur_prev
        sig["next"] = next_op
        layers_meta.append(sig)
        key = (sig["n_ccx"], sig["bilinear"], sig["rk_L"], sig["rk_R"], sig["rk_LR"], sig["rk_out"])
        sig_counter[key] += 1
        if key not in sig_examples:
            sig_examples[key] = sig
    cur_ops = []
    cur_start = None
    cur_ccx = 0

with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if 13100000 <= L < 13100160:
            konrad_comp_snip.append((L, raw.rstrip()))
        if L < 82302070:
            continue
        s = raw.rstrip()
        if not s:
            continue
        p = s.split()
        op = p[0]

        if op == "HMR":
            if len(p) >= 3 and p[2].startswith("b"):
                hmr_producers[int(p[2][1:])] = L
            flush_layer(L, s)
            cur_prev = s
            continue

        if op == "PUSH_CONDITION":
            flush_layer(L, s)
            cur_prev = s
            cond_bit = int(p[2][1:]) if (len(p) >= 3 and p[2].startswith("b")) else -1
            cond_stack.append({
                "start": L, "bit": cond_bit, "ccx": 0, "ccz": 0, "hmr": 0,
                "depth": len(cond_stack), "from_hmr": cond_bit in hmr_producers,
                "hmr_line": hmr_producers.get(cond_bit, -1),
                "inner_conds": 0,
            })
            continue

        if op == "POP_CONDITION":
            flush_layer(L, s)
            cur_prev = s
            if cond_stack:
                blk = cond_stack.pop()
                blk["end"] = L
                if cond_stack:
                    cond_stack[-1]["ccx"] += blk["ccx"]
                    cond_stack[-1]["ccz"] += blk["ccz"]
                    cond_stack[-1]["hmr"] += blk["hmr"]
                    cond_stack[-1]["inner_conds"] += 1
                else:
                    if blk["ccx"] + blk["ccz"] > 0:
                        if 99791800 <= blk["start"] <= 104780000:
                            chien_blocks.append(blk)
                        else:
                            cond_blocks.append(blk)
            continue

        # Inside a conditional block: track T counts + inline-conditional ops
        if cond_stack:
            if op == "CCX":
                cond_stack[-1]["ccx"] += 1
            elif op == "CCZ":
                cond_stack[-1]["ccz"] += 1
            elif op == "HMR":
                cond_stack[-1]["hmr"] += 1
            continue

        # Top-level (depth == 0) ops:
        if op in ("CX", "X", "CCX") and "if" not in p:
            if cur_start is None:
                cur_start = L
            cur_ops.append((op, p[1:]))
            if op == "CCX":
                cur_ccx += 1
        else:
            flush_layer(L, s)
            cur_prev = s

flush_layer(132100188, "EOF")
log(f"Found {len(layers_meta)} top-level nonlinear layers (>=15 CCX), {len(cond_blocks)} non-Chien cond blocks, {len(chien_blocks)} Chien cond blocks")

# Print TOP 40 nonlinear layer algebraic signatures by TOTAL CCX!
by_tot = sorted(sig_counter.items(), key=lambda kv: -kv[0][0] * kv[1])
log("=== TOP 45 NONLINEAR LAYER SIGNATURES (n_ccx, bil, rkL, rkR, rkLR, rkOut) BY TOTAL CCX ===")
top_sigs = []
for (n_ccx, bil, rkL, rkR, rkLR, rkOut), cnt in by_tot[:45]:
    ex = sig_examples[(n_ccx, bil, rkL, rkR, rkLR, rkOut)]
    row = {
        "n_ccx": n_ccx, "count": cnt, "tot_ccx": n_ccx * cnt,
        "bilinear": bil, "rkL": rkL, "rkR": rkR, "rkLR": rkLR, "rkOut": rkOut,
        "ex_start": ex["start"], "ex_end": ex["end"], "ex_prev": ex["prev"], "ex_next": ex["next"],
    }
    top_sigs.append(row)
    log(f"  {cnt:4d} x {n_ccx:4d} = {n_ccx*cnt:6d} CCX | bil={str(bil):5s} L={rkL:3d} R={rkR:3d} LR={rkLR:3d} Out={rkOut:3d} | ex@{ex['start']} ({ex['prev'][:18]}..{ex['next'][:18]})")

# Also check total CCX accounted for by top-level layers >= 15 vs < 15 vs conditional
tot_layer_ccx = sum(x["n_ccx"] for x in layers_meta)
tot_cond_T = sum(b["ccx"] + b["ccz"] for b in cond_blocks)
tot_chien_ccx = sum(b["ccx"] for b in chien_blocks)
tot_chien_ccz = sum(b["ccz"] for b in chien_blocks)
log(f"BUDGET CHECK: top-layers(>=15)={tot_layer_ccx:,} CCX | non-Chien cond={tot_cond_T:,} static T | Chien cond={tot_chien_ccx:,} CCX + {tot_chien_ccz:,} CCZ ({len(chien_blocks)} blocks)")

# Analyze Chien blocks: group by (ccx, ccz)!
chien_hist = collections.Counter((b["ccx"], b["ccz"]) for b in chien_blocks)
log("=== CHIEN [99.79M..104.78M] CONDITIONAL BLOCKS BY (ccx, ccz) ===")
for k, v in chien_hist.most_common(20):
    ex = next(b for b in chien_blocks if (b["ccx"], b["ccz"]) == k)
    log(f"  {v:5d} x (ccx={k[0]:4d}, ccz={k[1]:3d}) | ex@{ex['start']}..{ex['end']} bit=b{ex['bit']} from_hmr={ex['from_hmr']}")

# Sort non-Chien conditional blocks by static T!
cond_blocks.sort(key=lambda b: -(b["ccx"] + b["ccz"]))
log("=== TOP 40 NON-CHIEN CONDITIONAL BLOCKS BY STATIC T ===")
for b in cond_blocks[:40]:
    log(f"  @{b['start']:9d}..{b['end']:9d} bit=b{b['bit']:6d} from_hmr={str(b['from_hmr']):5s} (hmr@{b['hmr_line']:9d}) T={b['ccx']+b['ccz']:4d} (ccx={b['ccx']:4d}, ccz={b['ccz']:3d}, hmr={b['hmr']:3d}, inner={b['inner_conds']})")

# Group non-Chien conditional blocks by (ccx, ccz, from_hmr)!
cond_hist = collections.Counter((b["ccx"], b["ccz"], b["from_hmr"]) for b in cond_blocks)
log("=== NON-CHIEN CONDITIONAL BLOCKS HISTOGRAM BY TOTAL STATIC T ===")
for (ccx, ccz, fh), cnt in sorted(cond_hist.items(), key=lambda kv: -(kv[0][0] + kv[0][1]) * kv[1])[:30]:
    ex = next(b for b in cond_blocks if (b["ccx"], b["ccz"], b["from_hmr"]) == (ccx, ccz, fh))
    log(f"  {cnt:4d} x T={ccx+ccz:4d} (ccx={ccx:4d}, ccz={ccz:3d}, hmr={str(fh):5s}) = {cnt*(ccx+ccz):6d} static T | ex@{ex['start']} bit=b{ex['bit']}")

# Check wide [125.5M..126.2M] layers!
w125 = [x for x in layers_meta if 125400000 <= x["start"] <= 126300000]
log(f"=== [125.4M..126.3M] LAYERS ({len(w125)} layers) ===")
for x in w125[:25]:
    log(f"  @{x['start']}..{x['end']} n_ccx={x['n_ccx']} bil={x['bilinear']} L={x['rk_L']} R={x['rk_R']} LR={x['rk_LR']} Out={x['rk_out']}")

log("=== KONRAD PASS-2 COMPARATOR SAMPLE [13100000..13100110) ===")
for L, s in konrad_comp_snip[:110]:
    log(f"  {L}: {s}")

report = {
    "top_sigs": top_sigs,
    "budget": {
        "top_layer_ccx": tot_layer_ccx,
        "non_chien_cond_T": tot_cond_T,
        "chien_ccx": tot_chien_ccx,
        "chien_ccz": tot_chien_ccz,
        "n_chien_blocks": len(chien_blocks),
    },
    "chien_hist": [(list(k), v) for k, v in chien_hist.most_common(25)],
    "top_cond_blocks": cond_blocks[:60],
    "w125_layers": w125[:40],
    "konrad_comp_snip": konrad_comp_snip[:120],
}
out = WORK / "wave3_deep_xray.json"
out.write_text(json.dumps(report, indent=2))
log(f"Saved {out} ({out.stat().st_size:,} bytes)")
