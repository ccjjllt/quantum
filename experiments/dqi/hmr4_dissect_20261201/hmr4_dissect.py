"""Deep surgical dissection of the 4 giant pure-weight HMR blocks (1,020.35 executed T/shot!):
  B[18] b49185 q26  (423T = 205.0 T/shot): I[k in {28, 30}]
  B[23] b49227 q328 (423T = 208.6 T/shot): I[k in {24, 26}]
  B[30] b49186 q837 (819T = 402.0 T/shot): I[k in {18, 20, 22}]
  B[32] b49183 q78  (421T = 204.8 T/shot): I[k in {18, 20}]
Plus:
  1. Exact line-by-line liveness & idle-qubit map across [114,400,000 .. 124,000,000] (and whole circuit!)
     to check whether we can KEEP q876 / q26 / q328 / q837 / q78 alive OR move their HMR / uncompute!
  2. Exact trace of EVERY gate touching q26, q328, q837, q78, q876, q613, q567, q821, q498, q696
     between 114,400,000 and 123,300,000!
  3. Exact internal sub-round / conditional-tree / HMR / CCZ anatomy of B[18], B[23], B[30], B[32]
     (specifically: why B[30] is 819T vs 421T, AND what exact sub-blocks compute I[k==22] vs I[k in {18,20}]!).
  4. Quick check of the 14 x 27T = 378 T/shot pure-phase blocks (B[16], B[17], ...): exact gate dump of ONE 27T block!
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
TMP = Path("/tmp/hmr4_dissect")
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
syn_q_set = {int(str(q)[1:]) for q in syndrome_qubits}
circ.to_file(str(kmx_3fb), format="kmx")
del circ
gc.collect()
log(f"Wrote 3fb3bafb.kmx (Q={NQ}, B={NB}, syn={len(syn_q_set)})")

# Target intervals
BLOCKS = {
    "B18_b49185": (115980234, 115980236, 116019597, 26, "b49185"),
    "B23_b49227": (117323918, 117323920, 117362466, 328, "b49227"),
    "B30_b49186": (122458097, 122458098, 122617128, 837, "b49186"),
    "B32_b49183": (123233357, 123233359, 123271380, 78, "b49183"),
}
WIN_START = 114400000
WIN_END = 123300000

# 1. Exact static liveness tracking across WHOLE quantum body [82,302,070 .. end]:
# A qubit is live initially iff it is a syndrome qubit (840 qubits).
# Any gate touching q makes it live; HMR q b or R q makes it dead (|0>) ONLY if unconditional!
live = [q in syn_q_set for q in range(NQ)]
live_cnt = sum(live)

# Track peak live in 500k-line buckets across the entire quantum body, AND exact peak in fine windows!
bucket_peak = {}
# Fine intervals for our 4 blocks + between them:
fine_intervals = [
    ("pre_114.4_115.13", 114400000, 115130000),
    ("115.13_to_B18", 115130000, 115980234),
    ("inside_B18", 115980234, 116019597),
    ("B18_to_B23", 116019598, 117323918),
    ("inside_B23", 117323918, 117362466),
    ("B23_to_B30", 117362467, 122458097),
    ("inside_B30", 122458097, 122617128),
    ("B30_to_B32", 122617129, 123233357),
    ("inside_B32", 123233357, 123271380),
    ("B32_to_end", 123271381, 133000000),
]
fine_peak = {name: [0, -1, 900] for name, _, _ in fine_intervals}  # [max_live, line_of_max, min_live]
# Also track for each fine interval which qubits are NEVER touched (and started dead -> strictly idle |0>!)
interval_touched = {name: [False] * NQ for name, _, _ in fine_intervals}
interval_start_live = {}

# Also capture full op streams of B18, B23, B30, B32 + one 27T block (B16: b49245 around 115478715..115479851)
block_ops = {k: [] for k in BLOCKS}
b16_ops = []

# Also track ALL non-CX / conditional / HMR / R / CCX / CCZ / SWAP touches to key flag qubits in [114.4M .. 123.3M]
# Wait: qubits get swapped! Better: track exact provenance of q876 (at 114416338), q26/q328/q837 (at 115980234), q78 (at 122458097)!
# We can track ALL SWAP/HMR/R/CCX/CCZ/CZ/Z ops inside [114.4M..123.3M] that touch ANY of the flag-history qubits!
# Actually, let's record EVERY HMR and R in [115,000,000 .. 123,300,000] + exact line where q876 gets HMR'd after 115,127,198!
hmr_events_115_116 = []
q876_events = []

cond_depth = 0
with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if L < 82302070:
            continue
        p = raw.split()
        if not p:
            continue
        op = p[0]

        # Record start live state of each fine interval
        for name, s, e in fine_intervals:
            if L == s:
                interval_start_live[name] = live.copy()

        # Capture block ops
        for bname, (hmrL, pushL, popL, hq, bit) in BLOCKS.items():
            if hmrL - 5 <= L <= popL + 5:
                block_ops[bname].append((L, raw.strip()))
        if 115478710 <= L <= 115479860:
            b16_ops.append((L, raw.strip()))

        # Track cond_depth and inline if
        has_inline = (len(p) >= 2 and p[-2] == "if")
        p_core = p[:-2] if has_inline else p
        is_cond = (cond_depth > 0) or has_inline

        if op == "PUSH_CONDITION":
            cond_depth += 1
        elif op == "POP_CONDITION":
            if cond_depth > 0:
                cond_depth -= 1

        # Extract touched qubits
        qs = []
        if op in ("CX", "CZ", "SWAP"):
            qs = [int(p_core[1][1:]), int(p_core[2][1:])]
        elif op in ("CCX", "CCZ", "CSWAP"):
            qs = [int(p_core[1][1:]), int(p_core[2][1:]), int(p_core[3][1:])]
        elif op in ("X", "Z", "HMR", "R"):
            qs = [int(p_core[1][1:])]

        # Track q876 / q613 / q567 / q821 / q109 / q498 / q696 between 115,127,000 and 115,500,000
        if 115127000 <= L <= 115500000:
            if op in ("HMR", "R", "SWAP", "CCX", "CCZ") and any(q in (876, 613, 567, 821, 109, 498, 696, 26, 328, 837, 78) for q in qs):
                if len(q876_events) < 400:
                    q876_events.append((L, raw.strip()))
            if op == "HMR" and len(hmr_events_115_116) < 400:
                hmr_events_115_116.append((L, raw.strip()))

        # Update liveness
        if op in ("HMR", "R") and not is_cond:
            q = qs[0]
            if live[q]:
                live[q] = False
                live_cnt -= 1
        else:
            for q in qs:
                if not live[q]:
                    live[q] = True
                    live_cnt += 1

        # Update bucket peak (every 1M lines)
        bkt = L // 1000000
        if live_cnt > bucket_peak.get(bkt, 0):
            bucket_peak[bkt] = live_cnt

        # Update fine interval peaks and touched masks
        if WIN_START <= L:
            for name, s, e in fine_intervals:
                if s <= L <= e:
                    fp = fine_peak[name]
                    if live_cnt > fp[0]:
                        fp[0] = live_cnt
                        fp[1] = L
                    if live_cnt < fp[2]:
                        fp[2] = live_cnt
                    it = interval_touched[name]
                    for q in qs:
                        it[q] = True

log("Pass 1 liveness & block extraction complete!")
log("Fine interval peak/min liveness:")
fine_summary = {}
for name, s, e in fine_intervals:
    st_live = interval_start_live.get(name, [True] * NQ)
    it = interval_touched[name]
    strictly_idle = [q for q in range(NQ) if (not st_live[q]) and (not it[q])]
    fp = fine_peak[name]
    fine_summary[name] = {
        "range": [s, e],
        "max_live": fp[0],
        "max_live_line": fp[1],
        "min_live": fp[2],
        "strictly_idle_count": len(strictly_idle),
        "strictly_idle_sample": strictly_idle[:15],
    }
    log(f"  {name:18s}: max_live={fp[0]:3d} (@{fp[1]}) min_live={fp[2]:3d} strictly_idle={len(strictly_idle):3d} (sample={strictly_idle[:8]})")

# Check strictly idle across the UNION of [115,130,000 .. 123,271,380]!
# (i.e. can we hold 1, 2, or 4 extra flag qubits all the way from 115.13M to 123.27M?!)
union_names = ["115.13_to_B18", "inside_B18", "B18_to_B23", "inside_B23", "B23_to_B30", "inside_B30", "B30_to_B32", "inside_B32"]
st_11513 = interval_start_live["115.13_to_B18"]
union_idle_11513_to_B32 = [
    q for q in range(NQ)
    if (not st_11513[q]) and all(not interval_touched[nm][q] for nm in union_names)
]
log(f"STRICTLY IDLE across ENTIRE [115.13M .. B32 end]: {len(union_idle_11513_to_B32)} qubits: {union_idle_11513_to_B32[:20]}")

# Also check across [115,980,234 .. 123,271,380] (from B18 to B32 end)
union_b18_b32 = ["inside_B18", "B18_to_B23", "inside_B23", "B23_to_B30", "inside_B30", "B30_to_B32", "inside_B32"]
st_b18 = interval_start_live["inside_B18"]
idle_b18_to_b32 = [
    q for q in range(NQ)
    if (not st_b18[q]) and all(not interval_touched[nm][q] for nm in union_b18_b32)
]
log(f"STRICTLY IDLE across [B18 .. B32 end]: {len(idle_b18_to_b32)} qubits: {idle_b18_to_b32[:20]}")

# Also check across [114,400,000 .. 123,271,380]
log("1M-line bucket peak live across [110M .. 132M]:")
for bkt in range(110, 133):
    if bkt in bucket_peak:
        log(f"  {bkt}M..{bkt+1}M: peak_live={bucket_peak[bkt]}")

# ==============================================================================
# 2. Dissect internal structure of B18 (423T), B23 (423T), B30 (819T), B32 (421T)!
# ==============================================================================
def dissect_block(bname, ops, hmr_line, push_line, pop_line, hmr_q):
    inner = [(L, s) for L, s in ops if push_line < L < pop_line]
    # Build token stream: CCX rounds (with count & line range), HMR runs, CCZs, PUSH/POP
    tokens = []
    cur_t = 0; cur_t_s = None; cur_t_e = None
    cur_h = 0; cur_h_s = None; cur_h_qs = []
    cur_cz = 0
    cczs = []
    cond_stack = []
    # Track WHICH qubits are read BEFORE being written (i.e. external input qubits of the block!)
    # Actually track touched qubits that are NOT dead at push_line? We know live state at each block!
    touched_qs = set()
    hmr_qs = set()
    ccx_targets = set()
    ccx_ctrls = set()

    def fl_t():
        nonlocal cur_t, cur_t_s, cur_t_e
        if cur_t:
            tokens.append(["CCX_ROUND", cur_t, cur_t_s, cur_t_e, len(cond_stack)])
            cur_t = 0
    def fl_h():
        nonlocal cur_h, cur_h_s, cur_h_qs
        if cur_h:
            tokens.append(["HMR_RUN", cur_h, cur_h_s, cur_h_qs[:12], len(cond_stack)])
            cur_h = 0; cur_h_qs = []

    for L, s in inner:
        p = s.split()
        op = p[0]
        p_core = p[:-2] if (len(p) >= 2 and p[-2] == "if") else p
        if op == "PUSH_CONDITION":
            fl_t(); fl_h()
            cond_stack.append(p[-1])
            tokens.append(["PUSH", L, p[-1], len(cond_stack)])
        elif op == "POP_CONDITION":
            fl_t(); fl_h()
            if cond_stack:
                cond_stack.pop()
            tokens.append(["POP", L, len(cond_stack)])
        elif op == "CCX":
            fl_h()
            if cur_t == 0:
                cur_t_s = L
            cur_t_e = L
            cur_t += 1
            c1, c2, t = int(p_core[1][1:]), int(p_core[2][1:]), int(p_core[3][1:])
            ccx_ctrls.add(c1); ccx_ctrls.add(c2); ccx_targets.add(t)
            touched_qs.update((c1, c2, t))
        elif op == "CCZ":
            fl_t(); fl_h()
            qs = [int(p_core[1][1:]), int(p_core[2][1:]), int(p_core[3][1:])]
            touched_qs.update(qs)
            cczs.append((L, s, list(cond_stack)))
            tokens.append(["CCZ", L, s, len(cond_stack)])
        elif op == "HMR":
            fl_t()
            q = int(p_core[1][1:])
            if cur_h == 0:
                cur_h_s = L
            cur_h += 1
            cur_h_qs.append(q)
            hmr_qs.add(q); touched_qs.add(q)
        elif op in ("CX", "CZ", "SWAP"):
            q1, q2 = int(p_core[1][1:]), int(p_core[2][1:])
            touched_qs.update((q1, q2))
            if op == "CZ":
                cur_cz += 1
        elif op in ("X", "Z", "R"):
            touched_qs.add(int(p_core[1][1:]))
    fl_t(); fl_h()

    # Classify touched_qs into dead-at-start (scratch ancillas!) vs live-at-start (read-only input qubits!)
    iname = {
        "B18_b49185": "inside_B18",
        "B23_b49227": "inside_B23",
        "B30_b49186": "inside_B30",
        "B32_b49183": "inside_B32",
    }[bname]
    st_live = interval_start_live[iname]
    input_qs = sorted(q for q in touched_qs if st_live[q])
    scratch_qs = sorted(q for q in touched_qs if not st_live[q])

    # Summarize CCX_ROUND sizes & compact token timeline (skip pure bit-cond PUSH/POP spam without CCX/CCZ/HMR!)
    compact_tokens = []
    for tok in tokens:
        if tok[0] in ("CCX_ROUND", "HMR_RUN", "CCZ"):
            compact_tokens.append(tok)
    log(f"\n=== DISSECT {bname} (T_ccx={sum(t[1] for t in tokens if t[0]=='CCX_ROUND')}, CCZ={len(cczs)}, CZ={cur_cz}) ===")
    log(f"  input_qs (live at start): {len(input_qs)}, scratch_qs (dead |0> at start): {len(scratch_qs)}")
    log(f"  hmr_qs: {len(hmr_qs)} (in_scratch={len(hmr_qs & set(scratch_qs))}, in_input={len(hmr_qs & set(input_qs))})")
    log(f"  compact_tokens ({len(compact_tokens)} total):")
    for tok in compact_tokens[:60]:
        log(f"    {tok}")
    return {
        "input_qs": input_qs,
        "scratch_qs": scratch_qs,
        "hmr_qs": sorted(hmr_qs),
        "cczs": cczs,
        "compact_tokens": compact_tokens,
        "num_cz": cur_cz,
        "num_inner_ops": len(inner),
    }


dissections = {}
for bname, (hmrL, pushL, popL, hq, bit) in BLOCKS.items():
    dissections[bname] = dissect_block(bname, block_ops[bname], hmrL, pushL, popL, hq)

# ==============================================================================
# 3. LIVE PROBE INSIDE B[30] (819T = 402T/shot) AT EACH SUB-ROUND / CCZ TO SEE
#    WHICH EXACT SUB-CIRCUIT COMPUTES I[k==22] VS I[k in {18,20}]!!
# ==============================================================================
# Also probe B18, B23, B32 input_qs? We ALREADY have hmr_snapshots.npz from weight_exact_20261201
# which has the EXACT state of ALL 900 qubits at B18, B23, B30, B32 across k=15..35!!
# So saving input_qs & scratch_qs & compact_tokens gives us 100% of what we need to cross-match locally!

report = {
    "fine_liveness": fine_summary,
    "strictly_idle_11513_to_B32": union_idle_11513_to_B32,
    "strictly_idle_B18_to_B32": idle_b18_to_b32,
    "bucket_peak_1M": {str(k): v for k, v in sorted(bucket_peak.items())},
    "dissections": dissections,
    "q876_events_115127_115500": q876_events[:200],
    "hmr_events_115127_115500": hmr_events_115_116[:200],
    "b16_27T_sample_ops": b16_ops[:200],
}
(WORK / "hmr4_dissect_report.json").write_text(json.dumps(report, indent=2))
log("Saved hmr4_dissect_report.json! ALL DONE!")
