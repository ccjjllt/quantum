"""Wave-3 Strike C (jiyujia CPU):
1. FULL X-RAY of the 884.14 exec-T/shot conditional cluster at @114.71M..115.11M:
   - 7 blocks (54, 156, 156, 160, 158, 157, 160 T; 80%-92% firing rate!)
   - Exact gate breakdown, sublayers, CCX tensors, HMRs, CCZ, CZ, inner PUSH_CONDITION blocks!
2. FULL CENSUS of ALL 2,690 non-Chien CCZs (including the 1,589 depth-0 conditional CCZs!):
   - Group by line cluster, condition bit, surrounding ops, and measure 64-shot executed CCZ count per group!
3. CHECK J_B (173 vs 84+99=183!) and norm-preserving closing (342 vs 360!) opportunities in 3fb3bafb:
   - Inspect all 99+H24+99+H24... runs (e.g., @90.1M, @117.7M) and 7x282 (99+99+84) blocks to see if
     J_B (173 T, -10 T/site!) or multi_qphase (-84 T/site!) or npclose (-18 T/site!) is still unapplied!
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
TMP = Path("/tmp/w3_strike_c")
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

kmb_3fb = TMP / "3fb3bafb.kmb"
kmx_3fb = TMP / "3fb3bafb.kmx"
with lzma.open(KONRAD_3FB, "rb") as src, kmb_3fb.open("wb") as dst:
    shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
circ = km.Circuit.from_file(str(kmb_3fb), format="kmb")
circ.to_file(str(kmx_3fb), format="kmx")
del circ
gc.collect()
log("Exported 3fb3bafb.kmx")


def rref_vecs(vecs):
    basis = {}
    for v in vecs:
        x = v
        while x:
            p = x.bit_length() - 1
            if p in basis: x ^= basis[p]
            else: basis[p] = x; break
    pivs = sorted(basis.keys())
    for p in pivs:
        for q in pivs:
            if q > p and ((basis[q] >> p) & 1):
                basis[q] ^= basis[p]
    return tuple(basis[p] for p in reversed(pivs))


# Single streaming pass to capture:
# - All 7 blocks in [114716640..115111500]
# - Sample 99+H24+99+H24 blocks at [90118500..90160000] and [117716800..117760000]
# - Sample 7x282 block (find ALL maximal pure blocks with 170 <= n_ccx <= 300!)
# - ALL non-Chien CCZ locations + bit + depth + 20-line context hash!
WINS = {
    "b54_114716":  (114716640, 114718285),
    "b156_114767": (114767695, 114770955),
    "b156_114861": (114861350, 114865505),
    "b160_114947": (114947340, 114948865),
    "b158_115015": (115015075, 115017705),
    "b157_115068": (115068430, 115071265),
    "b160_115110": (115110095, 115111460),
    "run_90m":     (90118600, 90160000),
    "run_117m":    (117716900, 117760000),
    "run_82m_282": (82400000, 82900000),
}
captured = {k: [] for k in WINS}
non_chien_ccz = []  # (L, depth, cond_bit, q_tuple)
depth = 0
bit_stack = []
# Track ALL 99/84/173/183/198/282/342/360 CCX bursts between HMRs across [82M..132M]!
bursts = []  # (start_L, end_L, ccx_cnt, ccz_cnt, hmr_after)
cur_ccx = 0
cur_ccz = 0
cur_start = None
prev_hmr = 0

with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if L < 82000000:
            continue
        s = raw.rstrip()
        if not s:
            continue
        for k, (lo, hi) in WINS.items():
            if lo <= L < hi:
                captured[k].append((L, s))
        p = s.split()
        op = p[0]
        if op == "PUSH_CONDITION":
            depth += 1
            bit_stack.append(p[-1])
        elif op == "POP_CONDITION":
            if bit_stack:
                depth -= 1
                bit_stack.pop()
        elif op == "CCZ":
            if not (99789000 <= L <= 104790000 and depth == 1):
                cbit = p[-1] if "if" in p else (bit_stack[-1] if bit_stack else None)
                non_chien_ccz.append((L, depth, cbit, s))
            if depth == 0:
                if cur_start is None: cur_start = L
                cur_ccz += 1
        elif op == "CCX":
            if depth == 0:
                if cur_start is None: cur_start = L
                cur_ccx += 1
        elif op == "HMR" and depth == 0:
            if cur_ccx >= 40 or cur_ccz >= 20:
                bursts.append((cur_start, L, cur_ccx, cur_ccz))
                cur_ccx = 0; cur_ccz = 0; cur_start = None
kmx_3fb.unlink()
log(f"Pass 1 complete! non_chien_ccz={len(non_chien_ccz)}, depth0_bursts={len(bursts)}")

report = {}

# 1. Analyze ALL 7 blocks at @114.71M..115.11M (884.14 exec T/shot!)
log("=== 7 CONDITIONAL BLOCKS AT @114.71M..115.11M (884.14 EXEC T/SHOT!) ===")
b114_summary = {}
for k in ("b54_114716", "b156_114767", "b156_114861", "b160_114947", "b158_115015", "b157_115068", "b160_115110"):
    lines = captured[k]
    ops_hist = collections.Counter(s.split()[0] for _, s in lines)
    # Break down by depth & segments between HMR / PUSH / POP
    d = 0
    segs = []
    cur = []
    for L, s in lines:
        p = s.split(); op = p[0]
        if op == "PUSH_CONDITION":
            if cur: segs.append((d, cur)); cur = []
            d += 1
            cur.append((L, s))
        elif op == "POP_CONDITION":
            cur.append((L, s))
            segs.append((d, cur)); cur = []
            d -= 1
        else:
            cur.append((L, s))
    if cur: segs.append((d, cur))
    # Summarize non-trivial segments (with CCX, CCZ, HMR, CZ)
    nt_segs = []
    for sd, seg in segs:
        h = collections.Counter(x[1].split()[0] for x in seg)
        if h["CCX"] + h["CCZ"] + h["HMR"] + h["CZ"] > 0:
            nt_segs.append({
                "d": sd, "start": seg[0][0], "end": seg[-1][0], "n": len(seg),
                "CCX": h["CCX"], "CCZ": h["CCZ"], "HMR": h["HMR"], "CZ": h["CZ"], "CX": h["CX"],
                "head": seg[0][1],
            })
    # Also check the pure CCX layer dimensions inside the block (ignoring `if` CXs or per segment)!
    ccx_by_d = collections.Counter()
    dd = 0
    for L, s in lines:
        op = s.split()[0]
        if op == "PUSH_CONDITION": dd += 1
        elif op == "POP_CONDITION": dd -= 1
        elif op in ("CCX", "CCZ"): ccx_by_d[(dd, op, "if" in s)] += 1
    b114_summary[k] = {"n_lines": len(lines), "ops": dict(ops_hist), "ccx_by_d": {str(kk): vv for kk, vv in ccx_by_d.items()}, "nt_segs": nt_segs}
    log(f"  {k}: lines={len(lines)}, ops={dict(ops_hist)}, ccx_by_d={dict(ccx_by_d)}")
    for sg in nt_segs[:12]:
        log(f"    d={sg['d']} @{sg['start']}..{sg['end']} ({sg['n']:4d}L): CCX={sg['CCX']:3d} CCZ={sg['CCZ']} HMR={sg['HMR']} CZ={sg['CZ']:2d} CX={sg['CX']:4d} | {sg['head']}")
    if k in ("b54_114716", "b156_114767", "b160_114947"):
        # Print exact pure CCX sublayers inside this block!
        lin, nl, Ls, Rs, deps = {}, {}, [], [], 0
        for L, s in lines:
            p = s.split(); op = p[0]
            if op == "CX" and "if" not in p:
                c, t = int(p[1][1:]), int(p[2][1:])
                lin[t] = lin.get(t, 1<<t) ^ lin.get(c, 1<<c)
                nl[t] = nl.get(t, 0) ^ nl.get(c, 0)
            elif op == "CCX":
                a, b, t = int(p[1][1:]), int(p[2][1:]), int(p[3][1:])
                if nl.get(a, 0) or nl.get(b, 0): deps += 1
                Ls.append(lin.get(a, 1<<a)); Rs.append(lin.get(b, 1<<b))
                nl[t] = nl.get(t, 0) ^ (1 << (len(Ls) - 1))
        log(f"    [{k}] ignoring cond-CX: n_ccx={len(Ls)}, deps={deps}, rkL={len(rref_vecs(Ls))}, rkR={len(rref_vecs(Rs))}, n_out={sum(1 for m in nl.values() if m)}")
        # Print first 40 non-CX lines of b54_114716 and b160_114947!
        if k in ("b54_114716", "b160_114947"):
            log(f"    Non-CX lines of {k} (first 80):")
            shown = 0
            for L, s in lines:
                if not s.startswith("CX "):
                    log(f"      {L}: {s}")
                    shown += 1
                    if shown >= 80: break
report["b114"] = b114_summary

# 2. Group ALL 2,690 non-Chien CCZs into clusters (gap <= 2000 lines)!
log("=== NON-CHIEN CCZ CLUSTERS (ALL 2,690) ===")
clusters = []
for item in non_chien_ccz:
    if not clusters or item[0] - clusters[-1][-1][0] > 2000:
        clusters.append([item])
    else:
        clusters[-1].append(item)
cl_hist = collections.Counter((len(c), c[0][1], "if" in c[0][3]) for c in clusters)
log(f"  Total clusters: {len(clusters)} | hist (size, depth, inline_if): {cl_hist.most_common(20)}")
# Specifically inspect the 1,589 depth-0 inline-if CCZs!
d0_if = [x for x in non_chien_ccz if x[1] == 0 and "if" in x[3]]
d0_by_qs = collections.Counter((x[3].split()[1:4].__str__(), x[2]) for x in d0_if)
log(f"  Depth-0 inline-if CCZs: {len(d0_if)} | top (qs, bit): {d0_by_qs.most_common(12)}")
# Check line distribution of clusters of size 1, 25, etc.
for (sz, d_val, inf), _ in cl_hist.most_common(12):
    ex = [c for c in clusters if len(c) == sz and c[0][1] == d_val and ("if" in c[0][3]) == inf]
    log(f"  type(sz={sz:3d}, d={d_val}, if={inf}): count={len(ex):4d} (total={sz*len(ex):4d}) | first 3 @ {[c[0][0] for c in ex[:3]]} | sample='{ex[0][0][3]}'")
report["ccz_clusters"] = [{"sz": len(c), "d": c[0][1], "start": c[0][0], "end": c[-1][0], "bit": c[0][2], "sample": c[0][3]} for c in clusters[:100]]

# 3. Inspect depth-0 burst patterns around 99+H24+99+H24 and 282 (99+99+84) -> check J_B (173 vs 183) & npclose (342 vs 360)!
log("=== DEPTH-0 BURST SEQUENCE HISTOGRAM (LOOKING FOR 84+99=183 vs J_B=173 AND 360 vs npclose=342!) ===")
b_sizes = [b[2] for b in bursts]
log(f"  Burst CCX size histogram (top 25): {collections.Counter(b_sizes).most_common(25)}")
# Look for adjacent (84, 99) or (99, 84) or (183) or (173) or (282) or (99, 99, 84) patterns!
for pat_name, pat in [("173 (J_B already?)", (173,)), ("183 (84+99)", (183,)), ("(84,99)", (84, 99)), ("(99,84)", (99, 84)), ("282", (282,)), ("(99,99)", (99, 99)), ("(99,42)", (99, 42)), ("(42,66)", (42, 66)), ("(99,42,66)", (99, 42, 66)), ("(99,42,84)", (99, 42, 84))]:
    k = len(pat)
    hits = [bursts[i][0] for i in range(len(bursts) - k + 1) if tuple(b_sizes[i:i+k]) == pat]
    log(f"  Pattern {pat_name:18s}: {len(hits):3d} hits | sample={hits[:6]}")

# Inspect run_90m and run_117m sequences of (op_type, count) to identify exact subroutine (e.g. closing vs node!)
for rk in ("run_90m", "run_117m"):
    lines = captured[rk]
    seq = []
    for L, s in lines:
        op = s.split()[0]
        if op in ("CCX", "CCZ", "HMR", "PUSH_CONDITION", "POP_CONDITION"):
            if seq and seq[-1][0] == op: seq[-1][1] += 1
            else: seq.append([op, 1, L])
    log(f"  {rk} condensed ops (first 30): {[(x[0], x[1]) for x in seq[:30]]}")

# Inspect 7x282 (find first pure 282-CCX burst in bursts and check if it's 99+99+84 on shared scalar!)
h282 = [b for b in bursts if b[2] == 282]
log(f"  All 282-CCX bursts: {h282[:10]}")

report["burst_hist"] = collections.Counter(b_sizes).most_common(40)
(WORK / "wave3_strike_c_report.json").write_text(json.dumps(report, indent=2))
log("ALL DONE!")
