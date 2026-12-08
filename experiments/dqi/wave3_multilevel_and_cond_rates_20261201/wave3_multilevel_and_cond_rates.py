"""Wave-3 Multi-Level Shared-Scalar Detector (inside bil=False giant layers 9141, 9075, 2883, 1834, 1680, 1512...)
+ Exact 64-Shot Dynamic Firing-Rate & Executed-T Measurement for ALL Top Non-Chien Conditional Blocks!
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
TMP = Path("/tmp/w3_ml")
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
spec = dqi_ver.ProblemSpecDQI.benchmark_instance(num_shots=64)
syndrome_qubits, mbuc_bits, ancilla_qubits = dqi_ver.validate_registers(circ, spec)
syndrome_array, mbuc_array = km.array(syndrome_qubits), km.array(mbuc_bits)
circ.to_file(str(kmx_3fb), format="kmx")
del circ
gc.collect()
log(f"Exported 3fb3bafb.kmx (Q={NQ}, B={NB})")


def rref_subspace(vecs):
    basis = {}
    for v in vecs:
        x = v
        while x:
            p = x.bit_length() - 1
            if p in basis:
                x ^= basis[p]
            else:
                basis[p] = x
                break
    pivs = sorted(basis.keys())
    for p in pivs:
        for q in pivs:
            if q > p and ((basis[q] >> p) & 1):
                basis[q] ^= basis[p]
    return tuple(basis[p] for p in reversed(pivs))


def scan_pure_sublayer(sub_ops, parent_start, sub_idx):
    """Analyze one pure bilinear sub-layer (guaranteed zero internal CCX-to-CCX deps!)
    for shared 12-bit / 24-bit control subspaces across 42-CCX / 99-CCX / output-component atoms."""
    qmap = {}
    def qid(q):
        i = qmap.get(q)
        if i is None:
            i = len(qmap)
            qmap[q] = i
        return i
    lin = []
    nl = []
    ccxs = []
    for L, op, args in sub_ops:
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
            idx = len(ccxs)
            ccxs.append((idx, L, lin[a], lin[b]))
            nl[t] ^= (1 << idx)
    n = len(ccxs)
    if n < 80:
        return None

    # Output connected components
    ccx_out = [0] * n
    for w_i, m in enumerate(nl):
        x = m
        while x:
            low = x & -x
            ccx_out[low.bit_length() - 1] |= (1 << w_i)
            x ^= low
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    owner = {}
    for idx in range(n):
        m = ccx_out[idx]
        while m:
            low = m & -m; w = low.bit_length() - 1; m ^= low
            if w in owner:
                rx, ry = find(idx), find(owner[w])
                if rx != ry: parent[rx] = ry
            else:
                owner[w] = idx
    comps = collections.defaultdict(list)
    for idx in range(n):
        comps[find(idx)].append(idx)

    g12 = collections.defaultdict(list)
    g24 = collections.defaultdict(list)
    comp_hist = collections.Counter()
    for idxs in comps.values():
        sz = len(idxs)
        comp_hist[sz] += 1
        if 35 <= sz <= 120:
            Ls = [ccxs[i][2] for i in idxs]
            Rs = [ccxs[i][3] for i in idxs]
            bL = rref_subspace(Ls); bR = rref_subspace(Rs); bLR = rref_subspace(Ls + Rs)
            if len(bLR) == len(bL) + len(bR):
                L0, L1 = ccxs[idxs[0]][1], ccxs[idxs[-1]][1]
                if len(bL) == 12: g12[bL].append((sz, L0, L1, len(bR)))
                if len(bR) == 12: g12[bR].append((sz, L0, L1, len(bL)))
                if len(bL) == 24: g24[bL].append((sz, L0, L1, len(bR)))
                if len(bR) == 24: g24[bR].append((sz, L0, L1, len(bL)))

    # Also check global L / R rank of the whole sublayer (catches overlapping-output shared-scalar!)
    allL = rref_subspace([x[2] for x in ccxs])
    allR = rref_subspace([x[3] for x in ccxs])
    allLR = rref_subspace([x[2] for x in ccxs] + [x[3] for x in ccxs])

    # Also check sliding 42-CCX chunks if n >= 210 and max(comp_hist) > 120
    slide12 = []
    if n >= 210 and max(comp_hist) > 120:
        sg = collections.defaultdict(list)
        for off in range(0, n - 41, 42):
            blk = ccxs[off:off+42]
            bL = rref_subspace([x[2] for x in blk])
            bR = rref_subspace([x[3] for x in blk])
            bLR = rref_subspace([x[2] for x in blk] + [x[3] for x in blk])
            if len(bLR) == len(bL) + len(bR):
                if len(bL) == 12: sg[bL].append((42, blk[0][1], blk[-1][1], len(bR)))
                if len(bR) == 12: sg[bR].append((42, blk[0][1], blk[-1][1], len(bL)))
        for items in sg.values():
            if len(items) >= 4:
                slide12.append({"k": len(items), "min_L": min(x[1] for x in items), "max_L": max(x[2] for x in items)})

    hits12 = [{"k": len(v), "sizes": sorted(set(x[0] for x in v)), "min_L": min(x[1] for x in v), "max_L": max(x[2] for x in v)} for v in g12.values() if len(v) >= 4]
    hits24 = [{"k": len(v), "sizes": sorted(set(x[0] for x in v)), "min_L": min(x[1] for x in v), "max_L": max(x[2] for x in v)} for v in g24.values() if len(v) >= 2]
    return {
        "parent_start": parent_start, "sub_idx": sub_idx,
        "start": ccxs[0][1], "end": ccxs[-1][1], "n_ccx": n,
        "rkL": len(allL), "rkR": len(allR), "rkLR": len(allLR),
        "comp_hist": dict(comp_hist.most_common(6)),
        "hits12": sorted(hits12, key=lambda x: -x["k"]),
        "hits24": sorted(hits24, key=lambda x: -x["k"]),
        "slide12": sorted(slide12, key=lambda x: -x["k"]),
    }


def decompose_multilevel(ops, parent_start):
    """Split a bil=False {CX, X, CCX} layer into maximal pure-bilinear sub-layers whenever a CCX reads a dirty wire!"""
    dirty = set()
    sub_ops = []
    sub_ccx = 0
    sub_idx = 0
    out = []
    for L, op, args in ops:
        if op == "CX":
            c, t = args[0], args[1]
            if c in dirty:
                dirty.add(t)
            sub_ops.append((L, op, args))
        elif op == "X":
            sub_ops.append((L, op, args))
        elif op == "CCX":
            a, b, t = args[0], args[1], args[2]
            if a in dirty or b in dirty:
                if sub_ccx >= 80:
                    r = scan_pure_sublayer(sub_ops, parent_start, sub_idx)
                    if r: out.append(r)
                sub_idx += 1
                sub_ops = []
                sub_ccx = 0
                dirty = set()
            sub_ops.append((L, op, args))
            sub_ccx += 1
            dirty.add(t)
    if sub_ccx >= 80:
        r = scan_pure_sublayer(sub_ops, parent_start, sub_idx)
        if r: out.append(r)
    return out


# ==============================================================================
# PASS 1: STREAM KMX -> MULTI-LEVEL SPLIT OF ALL GIANT LAYERS (>= 500 CCX) + COLLECT COND BLOCKS
# ==============================================================================
ml_results = []
cond_stack = []
probe_conds = []  # top non-Chien conditional blocks to instrument!

cur_ops = []
cur_start = None
cur_ccx = 0
cur_dirty = set()
cur_is_bil = True

def flush_giant():
    global cur_ops, cur_start, cur_ccx, cur_dirty, cur_is_bil
    if cur_ccx >= 500 and not cur_is_bil and len(cond_stack) == 0:
        res = decompose_multilevel(cur_ops, cur_start)
        ml_results.append({"parent_start": cur_start, "parent_ccx": cur_ccx, "n_sublayers_ge80": len(res), "subs": res})
    cur_ops = []
    cur_start = None
    cur_ccx = 0
    cur_dirty = set()
    cur_is_bil = True

with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if L < 82302070:
            continue
        s = raw.rstrip()
        if not s:
            continue
        p = s.split()
        op = p[0]

        if op == "PUSH_CONDITION":
            flush_giant()
            cond_bit = int(p[2][1:]) if (len(p) >= 3 and p[2].startswith("b")) else -1
            cond_stack.append({"start": L, "bit": cond_bit, "ccx": 0, "ccz": 0})
            continue
        if op == "POP_CONDITION":
            flush_giant()
            if cond_stack:
                blk = cond_stack.pop()
                blk["end"] = L
                if cond_stack:
                    cond_stack[-1]["ccx"] += blk["ccx"]
                    cond_stack[-1]["ccz"] += blk["ccz"]
                else:
                    if blk["ccx"] + blk["ccz"] > 0 and not (99791800 <= blk["start"] <= 104780000):
                        probe_conds.append(blk)
            continue

        if cond_stack:
            if op == "CCX": cond_stack[-1]["ccx"] += 1
            elif op == "CCZ": cond_stack[-1]["ccz"] += 1
            continue

        if op in ("CX", "X", "CCX") and "if" not in p:
            if cur_start is None: cur_start = L
            cur_ops.append((L, op, p[1:]))
            if op == "CX":
                if p[1] in cur_dirty: cur_dirty.add(p[2])
            elif op == "CCX":
                if p[1] in cur_dirty or p[2] in cur_dirty: cur_is_bil = False
                cur_dirty.add(p[3])
                cur_ccx += 1
        else:
            flush_giant()
flush_giant()

log(f"=== MULTI-LEVEL DECOMPOSITION OF {len(ml_results)} GIANT bil=False LAYERS (>=500 CCX) ===")
all_ml_hits = []
for g in ml_results:
    log(f"PARENT @{g['parent_start']} ({g['parent_ccx']} CCX) -> {g['n_sublayers_ge80']} pure sublayers >=80 CCX:")
    for sub in g["subs"]:
        flag = ""
        if sub["hits12"] or sub["hits24"] or sub["slide12"]:
            flag = f" *** HITS12={sub['hits12']} HITS24={sub['hits24']} SLIDE12={sub['slide12']}"
            all_ml_hits.append(sub)
        elif min(sub["rkL"], sub["rkR"]) <= 24 and sub["n_ccx"] >= 250:
            flag = " *** LOW-RANK SCALAR!"
            all_ml_hits.append(sub)
        log(f"    sub#{sub['sub_idx']:2d} @{sub['start']}..{sub['end']} n={sub['n_ccx']:4d} L={sub['rkL']:3d} R={sub['rkR']:3d} LR={sub['rkLR']:3d} comps={sub['comp_hist']}{flag}")

# ==============================================================================
# PASS 2: EXACT 64-SHOT FIRING RATES FOR TOP 60 NON-CHIEN CONDITIONAL BLOCKS + REPRESENTATIVE b49140 / b691290
# ==============================================================================
probe_conds.sort(key=lambda b: -(b["ccx"] + b["ccz"]))
# Select top 45 by static T + first 15 of b49140 + first 10 of b691290
selected = list(probe_conds[:45])
seen_st = {b["start"] for b in selected}
for bid_target, lim in ((49140, 15), (691290, 10), (54602, 5)):
    added = 0
    for b in probe_conds:
        if b["bit"] == bid_target and b["start"] not in seen_st:
            selected.append(b); seen_st.add(b["start"]); added += 1
            if added >= lim: break
log(f"Instrumenting {len(selected)} conditional blocks for exact 64-shot firing rates...")

# Reuse Konrad's dead-after-cleanup selector bits b105732.. (never touched in quantum body [82.3M..)!)
REC_BASE = 105732
rec_map = {b["start"]: (REC_BASE + idx, b) for idx, b in enumerate(selected)}
kmx_inst = TMP / "inst64.kmx"
with open(kmx_3fb) as fin, kmx_inst.open("w", buffering=8 * 1024 * 1024) as fout:
    for L, raw in enumerate(fin):
        fout.write(raw)
        if L in rec_map:
            rb, _ = rec_map[L]
            # Right AFTER PUSH_CONDITION if b<cond>: setting rb=1 executes IFF the block fires!
            fout.write(f"BIT_STORE1 b{rb}\n")

c_inst = km.Circuit.from_file(str(kmx_inst), format="kmx")
kmx_inst.unlink()
N_SH = 64
weight_probs = dqi_ver.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
tables = dqi_ver.FieldTables(km.GF2Field(spec.degree))
rng = np.random.default_rng(20261201)
syndromes, mbuc, phases = dqi_ver.sample_shots(spec, tables, rng, N_SH, weight_probs)
sim = km.Simulator(batch_size=N_SH, debug_print=False, counting_operations=False, seed=20261201)
sim.use_same_registers_as(c_inst)
sim.write_across_shots(syndrome_array, dqi_ver.to_bits(syndromes, spec.degree))
sim.write_across_shots(mbuc_array, dqi_ver.to_bits(mbuc, spec.degree))
sim.do(c_inst)
del c_inst; gc.collect()

rec_bits = sim.read_across_shots(km.array([km.b(REC_BASE + i) for i in range(len(selected))]))
rates = rec_bits.mean(axis=1)
cond_rate_rows = []
for i, b in enumerate(selected):
    r = float(rates[i])
    st_t = b["ccx"] + b["ccz"]
    cond_rate_rows.append({
        "start": b["start"], "end": b["end"], "bit": b["bit"],
        "static_T": st_t, "ccx": b["ccx"], "ccz": b["ccz"],
        "fire_rate": round(r, 4), "exec_T": round(r * st_t, 3),
    })

cond_rate_rows.sort(key=lambda x: -x["exec_T"])
log("=== EXACT 64-SHOT EXECUTED T/SHOT OF TOP NON-CHIEN CONDITIONAL BLOCKS ===")
for row in cond_rate_rows[:45]:
    log(f"  @{row['start']:9d}..{row['end']:9d} bit=b{row['bit']:6d} static_T={row['static_T']:4d} (ccx={row['ccx']:3d},ccz={row['ccz']:2d}) | rate={row['fire_rate']:.4f} | exec_T={row['exec_T']:7.2f}/shot")

# Summarize b49140 / b691290 / 14x27 / 8x12 groups!
for label, pred in [
    ("14x27 (T==27)", lambda r: r["static_T"] == 27),
    ("8x12  (T==12)", lambda r: r["static_T"] == 12),
    ("b49140 sample", lambda r: r["bit"] == 49140),
    ("b691290 sample", lambda r: r["bit"] == 691290),
    ("b54602 sample", lambda r: r["bit"] == 54602),
]:
    sub = [r for r in cond_rate_rows if pred(r)]
    if sub:
        log(f"  GROUP {label:16s}: n={len(sub):2d}, mean_rate={np.mean([r['fire_rate'] for r in sub]):.4f}, sum_exec_T={sum(r['exec_T'] for r in sub):.2f}/shot")

report = {
    "ml_results": ml_results,
    "all_ml_hits": all_ml_hits,
    "cond_rate_rows": cond_rate_rows,
}
out = WORK / "wave3_multilevel_cond.json"
out.write_text(json.dumps(report, indent=2))
log(f"Saved {out} ({out.stat().st_size:,} bytes)")
