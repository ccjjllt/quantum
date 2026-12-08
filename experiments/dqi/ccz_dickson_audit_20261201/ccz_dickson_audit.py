"""Dissect ALL inline conditional CCZ clusters (1,589 CCZs total: 198-CCZ, 100-CCZ, and 50+ x 25-CCZ!)
+ 126-CCX / 42-CCX / 27-T inline clusters + 892 small (1..9T) conditional blocks!
1. Exact Dickson/symplectic rank analysis of EVERY CCZ cluster (taking into account ALL CX & cond-CX inside!).
2. Exact 256-shot live firing-rate & weight-k dependence of the top 40 inline conditional clusters & small blocks!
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
TMP = Path("/tmp/ccz_dickson")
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
spec = dqi_ver.ProblemSpecDQI.benchmark_instance(num_shots=256)
syndrome_qubits, mbuc_bits, ancilla_qubits = dqi_ver.validate_registers(circ, spec)
syndrome_array, mbuc_array = km.array(syndrome_qubits), km.array(mbuc_bits)
circ.to_file(str(kmx_3fb), format="kmx")
del circ
gc.collect()
log(f"Wrote 3fb3bafb.kmx (Q={NQ}, B={NB})")

# Pass 1: Collect ALL depth-0 inline conditional CCZ/CCX clusters (gap <= 15000 lines with same/nearby bit!)
FIRST_Q = 82302070
depth = 0
inline_ops = []
with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if L < FIRST_Q:
            continue
        p = raw.split()
        if not p:
            continue
        op = p[0]
        if op == "PUSH_CONDITION": depth += 1; continue
        if op == "POP_CONDITION":
            if depth > 0: depth -= 1
            continue
        if depth > 0:
            continue
        if op in ("CCZ", "CCX", "CSWAP") and len(p) >= 2 and p[-2] == "if":
            inline_ops.append((L, op, p[-1], p[1:-2], raw.strip()))

clusters = []
for item in inline_ops:
    if not clusters or item[0] - clusters[-1]["end"] > 5000:
        clusters.append({
            "start": item[0], "end": item[0], "bits": collections.Counter([item[2]]),
            "ops": collections.Counter([item[1]]), "count": 1, "items": [item],
        })
    else:
        c = clusters[-1]
        c["end"] = item[0]; c["bits"][item[2]] += 1; c["ops"][item[1]] += 1; c["count"] += 1
        c["items"].append(item)

log(f"Found {len(clusters)} inline conditional clusters ({len(inline_ops)} gates total)")
clusters_sorted = sorted(clusters, key=lambda c: -c["count"])

# Capture FULL op stream of 6 key clusters:
#  - 198-CCZ [131474893..131696585]
#  - 126-CCX [123953300..123954975]
#  - 126-mixed [131807832..131900261]
#  - 42-CCX [123912858..123913281]
#  - First two 25-CCZ clusters [104826826..104838619] and [123302871..123314682]
#  - First 27-mixed [123985120..123985348]
INSPECT_WINS = [
    ("C198_CCZ", 131474700, 131696700),
    ("C126_CCX", 123953100, 123955100),
    ("C126_MIX", 131807700, 131900400),
    ("C42_CCX",  123912700, 123913400),
    ("C25_A",    104826700, 104838750),
    ("C25_B",    123302750, 123314800),
    ("C27_MIX",  123985000, 123985450),
]
win_ops = {name: [] for name, _, _ in INSPECT_WINS}
min_l = min(s for _, s, _ in INSPECT_WINS)
max_l = max(e for _, _, e in INSPECT_WINS)

with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if L < min_l: continue
        if L > max_l: break
        for name, s, e in INSPECT_WINS:
            if s <= L <= e:
                win_ops[name].append((L, raw.strip()))

# Analyze each inspected cluster!
def analyze_ccz_cluster(name, ops):
    # Track exact linear state for UNCONDITIONAL CX/X/SWAP, AND track conditional CXs separately!
    # Also check how many distinct (op, cond) occur, what qubits are touched by CCZ,
    # and if ALL CCZs share a single wire `q_pivot`, compute the EXACT symplectic rank of Q(x)!!
    op_hist = collections.Counter()
    cczs = []
    cond_cxs_on_ccz_q = collections.Counter()
    ccz_bits = collections.Counter()
    ccz_q_freq = collections.Counter()
    for L, s in ops:
        p = s.split()
        op = p[0]
        has_if = (len(p) >= 2 and p[-2] == "if")
        op_hist[(op, "cond" if has_if else "uncond")] += 1
        if op == "CCZ" and has_if:
            qs = [int(p[1][1:]), int(p[2][1:]), int(p[3][1:])]
            cczs.append((L, qs, p[-1]))
            ccz_bits[p[-1]] += 1
            for q in qs:
                ccz_q_freq[q] += 1

    # Now propagate linear state (ignoring cond CX for a moment, and ALSO logging cond CX targets!)
    # Better: track linear state for every qubit; mark if a qubit is modified by a cond CX/SWAP!
    st = {}
    def gv(q):
        v = st.get(q)
        if v is None:
            v = 1 << (q + 1); st[q] = v
        return v
    cond_modified = set()
    ccz_sym = []  # (L, bit, [v0, v1, v2], [is_cm0, is_cm1, is_cm2], [q0, q1, q2])
    cond_cx_samples = []
    for L, s in ops:
        p = s.split()
        op = p[0]
        has_if = (len(p) >= 2 and p[-2] == "if")
        p_core = p[:-2] if has_if else p
        if op == "CX" and not has_if:
            c, t = int(p[1][1:]), int(p[2][1:])
            st[t] = gv(t) ^ gv(c)
            if c in cond_modified: cond_modified.add(t)
        elif op == "X" and not has_if:
            q = int(p[1][1:]); st[q] = gv(q) ^ 1
        elif op == "SWAP" and not has_if:
            q1, q2 = int(p[1][1:]), int(p[2][1:])
            st[q1], st[q2] = gv(q2), gv(q1)
            m1, m2 = q1 in cond_modified, q2 in cond_modified
            cond_modified.discard(q1); cond_modified.discard(q2)
            if m1: cond_modified.add(q2)
            if m2: cond_modified.add(q1)
        elif has_if and op in ("CX", "SWAP", "X"):
            if op == "CX":
                t = int(p_core[2][1:])
                cond_modified.add(t)
                cond_cxs_on_ccz_q[t] += 1
                if len(cond_cx_samples) < 15: cond_cx_samples.append((L, s))
            elif op == "SWAP":
                q1, q2 = int(p_core[1][1:]), int(p_core[2][1:])
                cond_modified.add(q1); cond_modified.add(q2)
                cond_cxs_on_ccz_q[q1] += 1; cond_cxs_on_ccz_q[q2] += 1
                if len(cond_cx_samples) < 15: cond_cx_samples.append((L, s))
        elif op == "CCZ" and has_if:
            qs = [int(p[1][1:]), int(p[2][1:]), int(p[3][1:])]
            vs = [gv(q) for q in qs]
            cms = [q in cond_modified for q in qs]
            ccz_sym.append((L, p[-1], vs, cms, qs))

    # For CCZs where ONE qubit is a fixed pivot (or cond_modified pivot q_p!) and the other two are pure linear:
    # Group by (bit, pivot_q) and compute the EXACT symplectic rank of the quadratic form Q(x)!!
    by_bit_piv = collections.defaultdict(list)
    for L, bit, vs, cms, qs in ccz_sym:
        # Find pivot: either the unique cond_modified qubit, or the most frequent qubit in ccz_q_freq!
        cm_idx = [i for i in range(3) if cms[i]]
        if len(cm_idx) == 1:
            pi = cm_idx[0]
        else:
            pi = max(range(3), key=lambda i: ccz_q_freq[qs[i]])
        other = [vs[i] >> 1 for i in range(3) if i != pi]
        by_bit_piv[(bit, qs[pi])].append((L, other[0], other[1], cms[pi]))

    dickson_results = []
    for (bit, pq), pairs in by_bit_piv.items():
        # Collect all wires appearing in other[0], other[1]
        u_mask = 0
        for _, m1, m2, _ in pairs:
            u_mask |= (m1 | m2)
        ws = [q for q in range(NQ) if (u_mask >> q) & 1]
        wmap = {q: i for i, q in enumerate(ws)}
        nw = len(ws)
        # Build skew-symmetric adjacency matrix M (nw x nw) over GF(2): M[i][j] ^= L[i]*R[j] ^ L[j]*R[i]
        rows = [0] * nw
        for _, m1, m2, _ in pairs:
            l1 = [wmap[q] for q in ws if (m1 >> q) & 1]
            l2 = [wmap[q] for q in ws if (m2 >> q) & 1]
            for i in l1:
                for j in l2:
                    if i != j:
                        rows[i] ^= (1 << j)
                        rows[j] ^= (1 << i)
        # GF(2) rank of skew-symmetric matrix `rows`! Symplectic rank = 2*k -> needs ONLY k CCZs!!
        piv = {}
        for r in rows:
            vv = r
            while vv:
                msb = vv.bit_length() - 1
                if msb in piv: vv ^= piv[msb]
                else: piv[msb] = vv; break
        symp_rank = len(piv)
        assert symp_rank % 2 == 0
        min_ccz = symp_rank // 2
        # Check if ALL CCZs in this group happen with the SAME pivot state (no cond_cx on pq between first and last CCZ!)
        L_first, L_last = pairs[0][0], pairs[-1][0]
        cond_on_pq_between = sum(
            1 for L, s in ops
            if L_first < L < L_last and (" if " in s) and (f"q{pq} " in s or s.endswith(f"q{pq}") or f"q{pq}\n" in s)
            and s.split()[0] in ("CX", "SWAP", "X")
        )
        dickson_results.append({
            "bit": bit, "pivot_q": pq, "num_ccz": len(pairs),
            "n_input_wires": nw, "symp_rank": symp_rank, "min_ccz_if_fixed_pivot": min_ccz,
            "cond_ops_on_pivot_between": cond_on_pq_between,
            "first_L": L_first, "last_L": L_last,
        })

    # Also grab 40 sample lines around the first CCZ/CCX of the window!
    first_t_idx = next((i for i, (_, s) in enumerate(ops) if s.split()[0] in ("CCZ", "CCX")), 0)
    sample_snippet = ops[max(0, first_t_idx - 15) : min(len(ops), first_t_idx + 35)]

    log(f"\n=== CLUSTER {name} (ops={len(ops)}, ccz={len(cczs)}) ===")
    log(f"  op_hist: {dict(op_hist)}")
    log(f"  top_ccz_qs: {ccz_q_freq.most_common(8)}, cond_cxs_on_qs: {cond_cxs_on_ccz_q.most_common(6)}")
    for dr in dickson_results:
        log(f"  DICKSON: {dr}")
    return {
        "op_hist": {str(k): v for k, v in op_hist.items()},
        "ccz_bits": dict(ccz_bits),
        "top_ccz_qs": ccz_q_freq.most_common(12),
        "cond_cxs_on_qs": cond_cxs_on_ccz_q.most_common(10),
        "dickson": dickson_results,
        "sample_snippet": sample_snippet,
    }


cluster_analyses = {name: analyze_ccz_cluster(name, win_ops[name]) for name, _, _ in INSPECT_WINS}

# Pass 2: Quick 256-shot natural DQI live check of firing rate of ALL top 30 cluster bits!
# Wait: bits can be reused/overwritten! So we check firing rate by running 128 natural shots?
# Actually, let's check if ANY bit in clusters_sorted[:25] is NEVER overwritten before exit, OR check
# exact firing rate of the top 7 clusters by splitting at their start line (only 7 segments -> ~25 seconds for 256 shots!).
N_SHOTS = 256
tables = dqi_ver.FieldTables(km.GF2Field(spec.degree))
rng = np.random.default_rng(20261203)
max_value = (1 << tables.degree) - 1
rows_exp = np.arange(1, spec.n + 1, dtype=np.int64)[:, None]
wp = dqi_ver.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
ws_arr = rng.choice(len(wp), size=N_SHOTS, p=wp)
mbuc = rng.integers(0, max_value, size=(N_SHOTS, spec.m), endpoint=True, dtype=np.int64)
syndromes = np.zeros((N_SHOTS, spec.n), dtype=np.int64)
for shot in range(N_SHOTS):
    k = int(ws_arr[shot])
    if k > 0:
        pos = rng.choice(spec.m, size=k, replace=False)
        vals = rng.integers(1, max_value, size=k, endpoint=True, dtype=np.int64)
        exps = (tables.log[vals][None, :] + rows_exp * pos[None, :]) % tables.order
        syndromes[shot] = np.bitwise_xor.reduce(tables.antilog[exps], axis=1)

# Probe firing rate of the top 15 clusters!
probe_cuts = sorted({(c["start"], list(c["bits"].keys())[0], c["count"]) for c in clusters_sorted[:20]})
cut_map = {}
for L, bit, cnt in probe_cuts:
    cut_map.setdefault(L, []).append((bit, cnt))
cut_lines = sorted(cut_map.keys())

reg_lines = []
with open(kmx_3fb) as f:
    for line in f:
        if line.startswith("APPEND_TO_REGISTER") or line.startswith("REGISTER"):
            reg_lines.append(line)
        elif reg_lines:
            break
reg_kmx = TMP / "regs.kmx"
reg_kmx.write_text("".join(reg_lines))
reg_circ = km.Circuit.from_file(str(reg_kmx), format="kmx")
sim = km.Simulator(batch_size=N_SHOTS, debug_print=False, counting_operations=False, seed=20261203)
sim.use_same_registers_as(reg_circ)
sim.write_across_shots(syndrome_array, np.ascontiguousarray(dqi_ver.to_bits(syndromes, spec.degree)))
sim.write_across_shots(mbuc_array, np.ascontiguousarray(dqi_ver.to_bits(mbuc, spec.degree)))
del reg_circ; gc.collect()

seg_path = TMP / "seg.kmx"
cp = 0; nc = cut_lines[0]
live_rates = []
out_f = seg_path.open("w")
with open(kmx_3fb) as f:
    for L, line in enumerate(f):
        if L == nc:
            out_f.close()
            c = km.Circuit.from_file(str(seg_path), format="kmx")
            sim.do(c); del c; gc.collect()
            for bit, cnt in cut_map[L]:
                neg = bit.startswith("!")
                bi = int(bit.lstrip("!")[1:])
                bv = sim.read_across_shots(km.array([km.b(bi)]))[0]
                if neg: bv = ~bv
                rate = float(bv.mean())
                live_rates.append({"line": L, "bit": bit, "count": cnt, "fire_rate": rate, "exec_T": cnt * rate})
                log(f"  LIVE @{L} {bit:8s} cnt={cnt:3d} fire_rate={rate:.4f} -> exec_T={cnt*rate:6.2f}")
            cp += 1
            if cp >= len(cut_lines):
                break
            nc = cut_lines[cp]
            out_f = seg_path.open("w")
        if L > 60000 or not (line.startswith("APPEND_TO_REGISTER") or line.startswith("REGISTER")):
            out_f.write(line)
out_f.close()

report = {
    "total_clusters": len(clusters),
    "total_inline_gates": len(inline_ops),
    "top30_clusters": [
        {"start": c["start"], "end": c["end"], "count": c["count"], "bits": dict(c["bits"]), "ops": dict(c["ops"])}
        for c in clusters_sorted[:30]
    ],
    "cluster_analyses": cluster_analyses,
    "live_rates": live_rates,
}
(WORK / "ccz_dickson_audit.json").write_text(json.dumps(report, indent=2))
log("Saved ccz_dickson_audit.json! ALL DONE!")
