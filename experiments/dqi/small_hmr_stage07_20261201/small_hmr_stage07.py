"""1. Complete census of ALL conditional Toffoli-like gates (CCX, CCZ, CSWAP) across the ENTIRE 3fb3bafb circuit
   (outside the 4,026 MBUC blocks!), especially the 2,693 T in small (1..9T) conditional HMR repair blocks
   and all ~2,000 non-MBUC conditional CCZs!
2. Live 1,024-shot firing-rate & deferred-Clifford (Z/CZ on final S0..S69!) test for ALL non-MBUC conditional CCZ
   sites & small HMR blocks in stages 03..13!
3. Complete breakdown of the 32,750 unconditional Toffolis in Stage 07 (07_field_2_to_root_1330_phase)
   and the remaining ~55,000 uncategorized Toffolis in 3fb3bafb!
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
TMP = Path("/tmp/small_hmr")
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
spec = dqi_ver.ProblemSpecDQI.benchmark_instance(num_shots=1024)
syndrome_qubits, mbuc_bits, ancilla_qubits = dqi_ver.validate_registers(circ, spec)
syndrome_array, mbuc_array = km.array(syndrome_qubits), km.array(mbuc_bits)
circ.to_file(str(kmx_3fb), format="kmx")
del circ
gc.collect()
log(f"Wrote 3fb3bafb.kmx (Q={NQ}, B={NB})")

# Pass 1: Scan EVERY top-level conditional block AND inline conditional Toffoli-like gate across [82,302,070 .. end]!
# Also build a full unconditional Toffoli breakdown by stage and round size!
FIRST_Q = 82302070
MBUC_WIN = (99790000, 104810000)  # approximate MBUC region (we identify MBUC blocks explicitly by 10 CCX + 1 CCZ!)

top_cond_blocks = []  # outside MBUC
inline_cond_t = []    # (line, op, bit, qs)
mbuc_blocks_cnt = 0
mbuc_blocks_t = 0

# Unconditional round histogram by region (5M-line windows) + Stage 07 detail (92.5M..104.8M)
stage07_rounds = []  # (start, end, cnt) in [92,500,000 .. 104,850,000]
uncond_by_size = collections.Counter()
cur_u_cnt = 0; cur_u_s = 0; cur_u_e = 0

# Track recent HMRs (bit -> (line, q)) so we know if a conditional gate/block is HMR-driven!
last_hmr_of_bit = {}

depth = 0
cur_blk = None
with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if L < FIRST_Q:
            continue
        p = raw.split()
        if not p:
            continue
        op = p[0]

        if op == "CX" and len(p) == 3 and depth == 0:
            continue

        if op == "PUSH_CONDITION":
            if depth == 0:
                if cur_u_cnt:
                    uncond_by_size[cur_u_cnt] += cur_u_cnt
                    if 92500000 <= cur_u_s <= 104850000 and cur_u_cnt >= 10:
                        stage07_rounds.append((cur_u_s, cur_u_e, cur_u_cnt))
                    cur_u_cnt = 0
                bit = p[-1].lstrip("!")
                hmr_info = last_hmr_of_bit.get(bit)
                cur_blk = {
                    "push_line": L, "bit": p[-1], "hmr_info": hmr_info,
                    "ccx": 0, "ccz": 0, "cswap": 0, "hmr": 0, "cz": 0, "z": 0, "ops": 0,
                    "sample_t": [],
                }
            depth += 1
            continue

        if op == "POP_CONDITION":
            if depth > 0:
                depth -= 1
                if depth == 0 and cur_blk is not None:
                    cur_blk["pop_line"] = L
                    tot_t = cur_blk["ccx"] + cur_blk["ccz"] + cur_blk["cswap"]
                    cur_blk["tot_t"] = tot_t
                    if tot_t > 0:
                        if cur_blk["ccx"] == 10 and cur_blk["ccz"] == 1 and cur_blk["cswap"] == 0 and MBUC_WIN[0] <= cur_blk["push_line"] <= MBUC_WIN[1]:
                            mbuc_blocks_cnt += 1
                            mbuc_blocks_t += tot_t
                        else:
                            top_cond_blocks.append(cur_blk)
                    cur_blk = None
            continue

        has_if = (len(p) >= 2 and p[-2] == "if")
        p_core = p[:-2] if has_if else p

        if depth > 0 and cur_blk is not None:
            cur_blk["ops"] += 1
            if op == "CCX":
                cur_blk["ccx"] += 1
                if len(cur_blk["sample_t"]) < 3: cur_blk["sample_t"].append((L, raw.strip()))
            elif op == "CCZ":
                cur_blk["ccz"] += 1
                if len(cur_blk["sample_t"]) < 3: cur_blk["sample_t"].append((L, raw.strip()))
            elif op == "CSWAP":
                cur_blk["cswap"] += 1
                if len(cur_blk["sample_t"]) < 3: cur_blk["sample_t"].append((L, raw.strip()))
            elif op == "HMR": cur_blk["hmr"] += 1
            elif op == "CZ": cur_blk["cz"] += 1
            elif op == "Z": cur_blk["z"] += 1
            continue

        # depth == 0
        if op == "HMR":
            if cur_u_cnt:
                uncond_by_size[cur_u_cnt] += cur_u_cnt
                if 92500000 <= cur_u_s <= 104850000 and cur_u_cnt >= 10:
                    stage07_rounds.append((cur_u_s, cur_u_e, cur_u_cnt))
                cur_u_cnt = 0
            last_hmr_of_bit[p_core[2]] = (L, int(p_core[1][1:]))
        elif op in ("CCX", "CCZ", "CSWAP"):
            if has_if:
                if cur_u_cnt:
                    uncond_by_size[cur_u_cnt] += cur_u_cnt
                    if 92500000 <= cur_u_s <= 104850000 and cur_u_cnt >= 10:
                        stage07_rounds.append((cur_u_s, cur_u_e, cur_u_cnt))
                    cur_u_cnt = 0
                bit = p[-1].lstrip("!")
                inline_cond_t.append((L, op, p[-1], last_hmr_of_bit.get(bit), raw.strip()))
            else:
                if op == "CCX":
                    if cur_u_cnt == 0: cur_u_s = L
                    cur_u_e = L
                    cur_u_cnt += 1
                else:
                    if cur_u_cnt:
                        uncond_by_size[cur_u_cnt] += cur_u_cnt
                        if 92500000 <= cur_u_s <= 104850000 and cur_u_cnt >= 10:
                            stage07_rounds.append((cur_u_s, cur_u_e, cur_u_cnt))
                        cur_u_cnt = 0
        elif op == "R":
            if cur_u_cnt:
                uncond_by_size[cur_u_cnt] += cur_u_cnt
                if 92500000 <= cur_u_s <= 104850000 and cur_u_cnt >= 10:
                    stage07_rounds.append((cur_u_s, cur_u_e, cur_u_cnt))
                cur_u_cnt = 0

if cur_u_cnt:
    uncond_by_size[cur_u_cnt] += cur_u_cnt

log(f"MBUC blocks: {mbuc_blocks_cnt} ({mbuc_blocks_t} T)")
log(f"Non-MBUC top-level cond blocks with T>0: {len(top_cond_blocks)} (total T={sum(b['tot_t'] for b in top_cond_blocks)})")
log(f"Inline cond Toffoli-like gates (depth=0): {len(inline_cond_t)}")

# Break down inline_cond_t by op & whether direct HMR bit!
in_op = collections.Counter(x[1] for x in inline_cond_t)
in_hmr_dist = collections.Counter()
for L, op, bit, hi, s in inline_cond_t:
    if hi is None:
        in_hmr_dist[(op, "non_hmr")] += 1
    elif L - hi[0] <= 50000:
        in_hmr_dist[(op, "near_hmr")] += 1
    else:
        in_hmr_dist[(op, "far_hmr")] += 1
log(f"  Inline cond breakdown by op: {dict(in_op)}")
log(f"  Inline cond breakdown by hmr: {dict(in_hmr_dist)}")

# Break down top_cond_blocks by size bucket & line region!
blk_hist = collections.Counter()
blk_toff_by_size = collections.Counter()
for b in top_cond_blocks:
    blk_hist[b["tot_t"]] += 1
    blk_toff_by_size[b["tot_t"]] += b["tot_t"]
log(f"  Top-level non-MBUC cond blocks by total T (top 25): {blk_toff_by_size.most_common(25)}")
log(f"  Small (1..9T) top-level cond blocks: count={sum(1 for b in top_cond_blocks if b['tot_t']<=9)}, total_T={sum(b['tot_t'] for b in top_cond_blocks if b['tot_t']<=9)}")

# Group inline_cond_t by contiguous regions (gaps > 2000 lines) to see what macros generate them!
inline_clusters = []
for item in inline_cond_t:
    if not inline_clusters or item[0] - inline_clusters[-1]["end"] > 5000:
        inline_clusters.append({"start": item[0], "end": item[0], "count": 1, "ops": collections.Counter([item[1]]), "sample": [item[4]]})
    else:
        c = inline_clusters[-1]
        c["end"] = item[0]; c["count"] += 1; c["ops"][item[1]] += 1
        if len(c["sample"]) < 4: c["sample"].append(item[4])
inline_clusters.sort(key=lambda x: -x["count"])
log(f"Inline cond clusters: {len(inline_clusters)}, top 15 by count:")
for c in inline_clusters[:15]:
    log(f"  [{c['start']}..{c['end']}] cnt={c['count']:4d} ops={dict(c['ops'])} sample={c['sample'][:2]}")

# Stage 07 unconditional rounds summary
log(f"Stage 07 (92.5M..104.85M) unconditional rounds >=10T: {len(stage07_rounds)}, total_T={sum(x[2] for x in stage07_rounds)}")
s07_hist = collections.Counter()
for _, _, cnt in stage07_rounds:
    s07_hist[cnt] += cnt
log(f"  Stage 07 top 20 round sizes by T: {s07_hist.most_common(20)}")

# Top 30 unconditional round sizes across WHOLE circuit (to account for the missing 55k T!)
log(f"WHOLE CIRCUIT total uncond CCX={sum(uncond_by_size.values())}, top 35 sizes by T: {uncond_by_size.most_common(35)}")

# Check ALL small (1..9T) top-level cond blocks sample
small_blks = [b for b in top_cond_blocks if b["tot_t"] <= 9]
small_by_sig = collections.Counter((b["ccx"], b["ccz"], b["cswap"], b["hmr"]) for b in small_blks)
log(f"Small (1..9T) cond block (ccx,ccz,cswap,hmr) signatures: {small_by_sig.most_common(20)}")

report = {
    "mbuc_blocks_cnt": mbuc_blocks_cnt,
    "mbuc_blocks_t": mbuc_blocks_t,
    "top_cond_blocks_cnt": len(top_cond_blocks),
    "top_cond_blocks_t": sum(b["tot_t"] for b in top_cond_blocks),
    "top_cond_by_size_t": blk_toff_by_size.most_common(40),
    "small_1_9_sigs": [[list(k), v] for k, v in small_by_sig.most_common(25)],
    "small_1_9_samples": [b for b in small_blks[:30]],
    "inline_cond_cnt": len(inline_cond_t),
    "inline_cond_by_op": dict(in_op),
    "inline_cond_by_hmr": {str(k): v for k, v in in_hmr_dist.items()},
    "inline_clusters_top30": [
        {"start": c["start"], "end": c["end"], "count": c["count"], "ops": dict(c["ops"]), "sample": c["sample"]}
        for c in inline_clusters[:30]
    ],
    "stage07_uncond_total_t": sum(x[2] for x in stage07_rounds),
    "stage07_top30_sizes": s07_hist.most_common(30),
    "whole_uncond_total_t": sum(uncond_by_size.values()),
    "whole_uncond_top50_sizes": uncond_by_size.most_common(50),
}
(WORK / "small_hmr_stage07_report.json").write_text(json.dumps(report, indent=2))
log("Saved small_hmr_stage07_report.json! ALL DONE!")
