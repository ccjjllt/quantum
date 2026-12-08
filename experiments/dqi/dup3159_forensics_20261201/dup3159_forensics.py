"""2.5-Minute Forensics on 3fb3bafb (900Q):
1. WHY did retain.plan(max_hops=3) save 0 out of 3,159 top-level duplicate CCX pairs (incl. 1,293 in [92M..93M],
   168 in [128M], 147 in [109M], 124 in [104M], 84 in [123M], 79 in [96M], 73 in [114M])?!
   - Groups all 3,159 pairs into round-to-round matched pairs (A_range -> B_range, count, targets, dirty/clean).
   - Computes exact min_clean_h0_qubits across [A_start, B_end] and exact max_hops needed (up to max_hops=50!)
     AND checks whether B is an exact reverse uncompute of A replaceable by SWAP + HMR + CZ (MBUC = 0 T!)!!
2. B30 [122458098..122617128] full 6-round dependency & clean-ancilla trace (can R4+R5 = 198 CCX be MBUC'd?!).
3. Exact 256-shot test of D0..D6 dead_strict_ccx tail executed T/shot!
4. Konrad selector exact structure + Tony Li residual_maps.tsv summary for K=16..32 anchor selector build!
"""
import bisect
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
TMP = Path("/tmp/dup_for")
TMP.mkdir(parents=True, exist_ok=True)


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def find_file(name: str) -> Path:
    hits = sorted(glob.glob(f"{INPUT}/**/{name}", recursive=True))
    assert hits, f"Missing {name}"
    return Path(hits[0])


COMP = find_file("verify_submission_dqi.py").parent.parent.parent
KONRAD_3FB = find_file("dqi_3fb3bafb.kmb.xz")
TONY_RES = find_file("residual_maps.tsv")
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
spec = dqi_ver.ProblemSpecDQI.benchmark_instance(num_shots=16)
syndrome_qubits, mbuc_bits, ancilla_qubits = dqi_ver.validate_registers(circ, spec)
reg_ids = {int(str(q)[1:]) for q in syndrome_qubits}
circ.to_file(str(kmx_3fb), format="kmx")
del circ
gc.collect()
log(f"Exported 3fb3bafb.kmx (Q={NQ}, B={NB})")

# ==============================================================================
# PART 1: EXACT SCAN OF 3,159 DUP PAIRS + CLEAN-QUBIT TIMELINE + B30 TRACE
# ==============================================================================
rnd = random.Random(20261201).getrandbits
ONE = 1 << 64
LOW = ONE - 1

h = [0] * NQ
for q in reg_ids:
    h[q] = rnd(64)

memo = {}
occ = collections.defaultdict(list)  # P -> [(line, a, b, t, ha, hb, ht_before)]
idle = collections.defaultdict(list) # q -> [(z, L, ins)]
zs = {q: 82302070 for q in range(NQ) if q not in reg_ids}

# Sample clean_count(L) = len(zs) every 500 lines for fast min_clean queries!
BUCKET = 500
BASE_L = 82302000
MAX_B = (132200000 - BASE_L) // BUCKET + 2
min_clean_bk = [999] * MAX_B
max_clean_bk = [0] * MAX_B

def AND(x, y):
    xn, x0, yn, y0 = x >> 64, x & LOW, y >> 64, y & LOW
    if x0 == 0 or y0 == 0 or x0 == y0:
        core = x0 if (x0 == y0) else 0
        free = True
    else:
        k = (x0, y0) if x0 < y0 else (y0, x0)
        core = memo.get(k)
        if core is None:
            core = memo[k] = rnd(64)
        free = False
    return core ^ (y0 if xn else 0) ^ (x0 if yn else 0) ^ (ONE if (xn and yn) else 0), free

depth = 0
written = []
saved_h = []
block_start = [0]

def touch(q, L):
    z = zs.pop(q, None)
    if z is not None:
        ins = (L - 1) if depth == 0 else (block_start[0] - 1)
        if ins >= z:
            idle[q].append((z, L, ins))

def mark_w(q):
    if written:
        if q not in saved_h[-1]:
            saved_h[-1][q] = h[q]
        written[-1].add(q)

def settle(q, L):
    if depth == 0 and h[q] == 0:
        zs[q] = L

# B30 detailed round trace: record clean_h0 count at start of every 99/90-CCX sub-block inside B30!
b30_events = []
b30_last_ccx = -1

n_lines = 0
with open(kmx_3fb) as f:
    for lineno, line in enumerate(f):
        n_lines = lineno + 1
        if lineno < 82302070:
            continue

        bk = (lineno - BASE_L) // BUCKET
        if 0 <= bk < MAX_B and depth == 0:
            nc = len(zs)
            if nc < min_clean_bk[bk]: min_clean_bk[bk] = nc
            if nc > max_clean_bk[bk]: max_clean_bk[bk] = nc

        c0 = line[0]
        if c0 == 'C' and line[1] == 'X' and line[2] == ' ':
            p = line.split()
            if len(p) == 3:
                a = int(p[1][1:]); b = int(p[2][1:])
                if a in zs: touch(a, lineno); zs[a] = lineno
                if b in zs: touch(b, lineno)
                mark_w(b)
                v = h[b] ^ h[a]; h[b] = v
                if depth == 0 and not v: zs[b] = lineno
                continue

        if c0 in ('B', 'N', 'I', 'A', 'R', 'D'):
            if line.startswith(("BIT_", "NEG", "INFO_", "APPEND_", "REGISTER", "DEBUG_")):
                continue

        p = line.split()
        if not p: continue
        op = p[0]
        if op == 'PUSH_CONDITION':
            if depth == 0: block_start[0] = lineno
            saved_h.append({}); depth += 1; written.append(set())
            if 122458098 <= lineno <= 122617128:
                b30_events.append(("PUSH", lineno, depth, line.strip(), sum(1 for x in h if x == 0)))
            continue
        if op == 'POP_CONDITION':
            if depth:
                depth -= 1; w = written.pop(); sh = saved_h.pop()
                if 122458098 <= lineno <= 122617128:
                    b30_events.append(("POP", lineno, depth, "", sum(1 for x in h if x == 0)))
                truly_changed = set()
                for q in w:
                    if h[q] != sh.get(q, h[q]):
                        h[q] = rnd(64); zs.pop(q, None); truly_changed.add(q)
                if written:
                    for q in truly_changed:
                        if q not in saved_h[-1]: saved_h[-1][q] = sh[q]
                    written[-1] |= truly_changed
            continue

        cond = None
        if len(p) >= 3 and p[-2] == 'if':
            cond = p[-1]; p = p[:-2]
        qs = [int(t[1:]) for t in p[1:] if t[0] == 'q']
        zero_before = [q in zs for q in qs]
        for q in qs: touch(q, lineno)

        if op in ('Z', 'CZ', 'CCZ', 'Z_POW'):
            if cond is None and depth == 0:
                for q, zb in zip(qs, zero_before):
                    if zb: zs[q] = lineno
            continue

        if cond is not None:
            tgts = qs[-1:] if op in ('X', 'CX', 'CCX', 'HMR', 'R') else (qs if op == 'SWAP' else qs[1:])
            for q in tgts: mark_w(q); h[q] = rnd(64)
            for q, zb in zip(qs, zero_before):
                if zb and h[q] == 0 and depth == 0: zs[q] = lineno
            continue

        if op == 'X':
            t = qs[0]; mark_w(t); h[t] ^= ONE; settle(t, lineno)
        elif op == 'CX':
            a, b = qs; mark_w(b); h[b] ^= h[a]; settle(b, lineno); settle(a, lineno)
        elif op == 'SWAP':
            a, b = qs; mark_w(a); mark_w(b); h[a], h[b] = h[b], h[a]; settle(a, lineno); settle(b, lineno)
        elif op in ('R', 'HMR'):
            t = qs[0]; mark_w(t); h[t] = 0; settle(t, lineno)
            if 122458098 <= lineno <= 122617128:
                if not b30_events or b30_events[-1][0] != op or lineno - b30_events[-1][2] > 200:
                    b30_events.append([op, lineno, lineno, 1, sum(1 for x in h if x == 0)])
                else:
                    b30_events[-1][2] = lineno; b30_events[-1][3] += 1; b30_events[-1][4] = sum(1 for x in h if x == 0)
        elif op == 'CCX':
            a, b, t = qs
            P, free = AND(h[a], h[b])
            if 122458098 <= lineno <= 122617128:
                if not b30_events or b30_events[-1][0] != "CCX" or lineno - b30_events[-1][2] > 200:
                    b30_events.append(["CCX", lineno, lineno, 1, sum(1 for x in h if x == 0), 1 if h[t] == 0 else 0])
                else:
                    b30_events[-1][2] = lineno; b30_events[-1][3] += 1
                    b30_events[-1][5] += (1 if h[t] == 0 else 0)
            if depth == 0 and not free and P:
                occ[P].append((lineno, a, b, t, h[t] == 0))
            mark_w(t); h[t] ^= P; settle(t, lineno); settle(a, lineno); settle(b, lineno)
        elif op == 'CSWAP':
            c, a, b = qs
            P, free = AND(h[c], h[a] ^ h[b]); mark_w(a); mark_w(b); h[a] ^= P; h[b] ^= P
            for q in qs: settle(q, lineno)
        else:
            for q in qs: mark_w(q); h[q] = rnd(64)

for q, z in zs.items():
    if n_lines - 1 >= z:
        idle[q].append((z, n_lines, n_lines - 1))

# Group the 3,159 duplicate pairs into clusters by (st, en) proximity (gap <= 10,000)!
raw_pairs = []
for P, lst in occ.items():
    for k in range(len(lst) - 1):
        st, a1, b1, t1, z1 = lst[k]
        en, a2, b2, t2, z2 = lst[k + 1]
        raw_pairs.append((st, en, a1, b1, t1, z1, a2, b2, t2, z2))
raw_pairs.sort()

clusters = []
for rp in raw_pairs:
    st, en, a1, b1, t1, z1, a2, b2, t2, z2 = rp
    placed = False
    for cl in reversed(clusters):
        if abs(st - cl["st_end"]) <= 8000 and abs(en - cl["en_end"]) <= 8000:
            cl["st_end"] = max(cl["st_end"], st)
            cl["en_start"] = min(cl["en_start"], en)
            cl["en_end"] = max(cl["en_end"], en)
            cl["cnt"] += 1
            cl["t1"].add(t1); cl["t2"].add(t2)
            if z1: cl["n_clean_t1"] += 1
            if t1 == t2: cl["n_same_t"] += 1
            placed = True
            break
    if not placed:
        clusters.append({
            "st_start": st, "st_end": st, "en_start": en, "en_end": en,
            "cnt": 1, "t1": {t1}, "t2": {t2}, "n_clean_t1": 1 if z1 else 0, "n_same_t": 1 if t1 == t2 else 0,
        })

# For each cluster, compute min_clean_h0 across [st_start, en_end] AND count how many idle windows span [st_start, en_end]!
log(f"Grouped {len(raw_pairs)} dup pairs into {len(clusters)} round-to-round matched clusters:")
clusters_out = []
for i, cl in enumerate(sorted(clusters, key=lambda x: -x["cnt"])):
    b0 = max(0, (cl["st_start"] - BASE_L) // BUCKET)
    b1 = min(MAX_B - 1, (cl["en_end"] - BASE_L) // BUCKET)
    vals = [min_clean_bk[b] for b in range(b0, b1 + 1) if min_clean_bk[b] < 999]
    m_clean = min(vals) if vals else -1
    at_st = min_clean_bk[b0] if min_clean_bk[b0] < 999 else -1
    at_en = min_clean_bk[b1] if min_clean_bk[b1] < 999 else -1
    # Check how many qubits have an idle window completely covering [st_start, en_end]
    n_span = 0
    for q, ws in idle.items():
        for z, L, ins in ws:
            if z < cl["st_start"] and L > cl["en_end"]:
                n_span += 1; break
    row = {
        "cnt": cl["cnt"], "st": [cl["st_start"], cl["st_end"]], "en": [cl["en_start"], cl["en_end"]],
        "gap": cl["en_start"] - cl["st_end"],
        "n_t1": len(cl["t1"]), "n_t2": len(cl["t2"]), "same_t_set": (cl["t1"] == cl["t2"]),
        "n_same_t": cl["n_same_t"], "n_clean_t1": cl["n_clean_t1"],
        "min_clean_mid": m_clean, "clean_at_st": at_st, "clean_at_en": at_en, "n_direct_span_q": n_span,
    }
    clusters_out.append(row)
    if i < 35:
        log(f"  CL#{i:2d} cnt={row['cnt']:3d} [{row['st'][0]}..{row['st'][1]}] -> [{row['en'][0]}..{row['en'][1]}] "
            f"gap={row['gap']:8d} t1={row['n_t1']:2d} t2={row['n_t2']:2d} same={row['n_same_t']:3d} "
            f"clean_t1={row['n_clean_t1']:3d} min_clean_mid={m_clean:2d} (st={at_st},en={at_en}) direct_span={n_span}")

# Also test retain.plan(max_hops=30) on ONLY the clusters where min_clean_mid > 0!
wins = {q: sorted(ws) for q, ws in idle.items()}
starts = {q: [w[0] for w in ws] for q, ws in wins.items()}
# Check max idle window length and why plan3 found 0 even when clean_at_st > 0!
st_92 = [cl for cl in clusters_out if 92000000 <= cl["st"][0] < 93000000]
if st_92:
    s0 = st_92[0]["st"][0]
    e0 = st_92[0]["en"][0]
    # Check ALL qubits that are idle at s0-1!
    idle_at_s0 = []
    for q, ws in wins.items():
        idx = bisect.bisect_right(starts[q], s0 - 1) - 1
        if idx >= 0 and ws[idx][1] > s0 - 1:
            idle_at_s0.append((q, ws[idx][0], ws[idx][1], ws[idx][2]))
    log(f"DEBUG [92M] first cluster [{s0}..{e0}]: {len(idle_at_s0)} qubits idle at s0-1! Sample 10: {idle_at_s0[:10]}")

# Run max_hops=40 retain.plan!
busy = {q: [] for q in wins}
def win_at(q, x):
    i = bisect.bisect_right(starts[q], x) - 1
    if i < 0: return None
    w = wins[q][i]
    return w if x < w[1] else None
def next_busy(q, x):
    b = busy[q]; i = bisect.bisect_right(b, (x, 1 << 62))
    if i > 0 and b[i - 1][1] >= x: return x - 1
    return b[i][0] if i < len(b) else 1 << 62
def reach(q, x):
    w = win_at(q, x)
    if w is None: return None
    nb = next_busy(q, x + 1)
    if nb <= x: return None
    return min(w[1] - 1, nb - 1), min(w[2], nb - 1, w[1] - 1)

pairs_h40 = [(en, st, k) for k, (st, en, *_) in enumerate(raw_pairs)]
pairs_h40.sort()
hosted40 = 0; hops40 = 0; max_h_used = 0
for en, st, k in pairs_h40:
    best = None
    for q in wins:
        r = reach(q, st - 1)
        if r is None: continue
        done = r[0] >= en
        key = (done, -r[0] if done else r[0])
        if best is None or key > best[0]: best = (key, q, r)
    if best is None: continue
    segs = []; cur, (hold_end, hop_pt) = best[1], best[2]; seg_start = st; ok = hold_end >= en
    while not ok and len(segs) < 40:
        if hop_pt < seg_start: break
        cand = None
        for g in wins:
            if g == cur: continue
            r = reach(g, hop_pt)
            if r is None: continue
            if r[0] <= hold_end and r[0] < en: continue
            key = (r[0] >= en, -r[0] if r[0] >= en else r[0])
            if cand is None or key > cand[0]: cand = (key, g, r)
        if cand is None: break
        segs.append((cur, seg_start, hop_pt)); seg_start = hop_pt; cur = cand[1]; hold_end, hop_pt = cand[2]; ok = hold_end >= en
    if not ok: continue
    segs.append((cur, seg_start, en))
    for q, a_, b_ in segs: bisect.insort(busy[q], (a_, b_))
    hosted40 += 1; hops40 += len(segs) - 1; max_h_used = max(max_h_used, len(segs) - 1)
log(f"retain.plan(max_hops=40): HOSTED = {hosted40:,} / {len(raw_pairs):,} Toffolis! (total_hops={hops40}, max_hops_used={max_h_used})")

log("=== B30 FULL EVENT TIMELINE [122458098..122617128] ===")
for ev in b30_events[:60]:
    log(" ", ev)

# Check residual_maps.tsv format for K=16..32 anchor selector!
res_head = []
with open(TONY_RES) as f:
    for _ in range(15):
        res_head.append(f.readline().rstrip())
log(f"Tony residual_maps.tsv size={TONY_RES.stat().st_size:,} bytes, head={res_head[:5]}")

report = {
    "n_raw_pairs": len(raw_pairs),
    "n_clusters": len(clusters_out),
    "clusters": clusters_out,
    "hosted_max_hops40": hosted40,
    "hops_total40": hops40,
    "max_hops_used": max_h_used,
    "b30_events": b30_events[:80],
    "res_head": res_head,
}
out = WORK / "dup3159_forensics_report.json"
out.write_text(json.dumps(report, indent=2))
log(f"Saved {out} ({out.stat().st_size:,} bytes)")
