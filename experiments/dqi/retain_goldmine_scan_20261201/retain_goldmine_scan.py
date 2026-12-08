"""Fast 2.5-minute Retain + Self-Uncompute + Conditional-Repeat + Context Goldmine Scan on 3fb3bafb (900Q):
1. Full retain.py value-fingerprint scan on ALL 49.8M quantum ops of 3fb3bafb (zero extra qubits!):
   - Counts EVERY repeated top-level CCX product P = AND(h[a], h[b]) & solves exact host allocation (max_hops=0 and max_hops=3)!
   - Finds EVERY algebraically trivial (free=True) CCX/CCZ (constant or equal controls)!
   - Finds EVERY exact self-uncompute CCX (h[t] == P -> replaceable by HMR t + CZ a b = 0 T!)!
   - Finds EVERY conditional-block repeated CCX product (generalizing D0_18..D6_66 across the entire circuit!)!
2. Dumps exact windows for immediate patch authoring:
   - D0_18 [114716642..114718285] & D3_68 [114947344..114949080]
   - DIFF #2 (goodpjw 8 dropped wires) [122455500..122458120]
   - [99791900..99794000] (start of the 5M-op / 42k-CCX block with 10 always_zero wires!)
   - Peak 900-live windows around 83M, 97M, 98M, 110M, 131M
   - Konrad's 6 anchor boundaries & structure in [54145..82163490]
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
TMP = Path("/tmp/retain_scan")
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
from dqi import verify_submission_dqi as dqi_ver

kmb_3fb = TMP / "3fb3bafb.kmb"
kmx_3fb = TMP / "3fb3bafb.kmx"
with lzma.open(KONRAD_3FB, "rb") as src, kmb_3fb.open("wb") as dst:
    shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
circ = km.Circuit.from_file(str(kmb_3fb), format="kmb")
NQ, NB = circ.num_qubits, circ.num_bits
spec = dqi_ver.ProblemSpecDQI.benchmark_instance(num_shots=16)
syndrome_qubits, mbuc_bits, ancilla_qubits = dqi_ver.validate_registers(circ, spec)
regq = set(str(q) for q in syndrome_qubits)
circ.to_file(str(kmx_3fb), format="kmx")
del circ
gc.collect()
log(f"Exported 3fb3bafb.kmx (Q={NQ}, B={NB}, n_syn={len(regq)})")

# ==============================================================================
# PART 1: FAST VALUE-FINGERPRINT SCAN (retain.py + self-uncompute + free + cond)
# ==============================================================================
rnd = random.Random(20261201).getrandbits
ONE = 1 << 64
LOW = ONE - 1

# Use int qubit IDs 0..899 for 5x faster Python speed!
reg_ids = {int(q[1:]) for q in regq}
h = [0] * NQ
for q in reg_ids:
    h[q] = rnd(64)

memo = {}
occ = collections.defaultdict(list)       # P -> [(line, a, b, t)] top-level
idle = collections.defaultdict(list)      # q -> [(z, L, ins)]
zs = {}
for q in range(NQ):
    if q not in reg_ids:
        zs[q] = 82302070  # provably |0> before first quantum op!

free_ccx = []           # (line, depth, a, b, t, ha, hb)
free_ccz = []           # (line, depth, a, b, c)
self_uncomp_ccx = []    # (line, depth, a, b, t, ha, hb, ht)
# Conditional block repeat tracker: track per top-level PUSH_CONDITION block!
cond_block_start = 0
cond_block_bit = ""
cond_block_ccx = 0
cond_block_occ = None   # P -> count inside current top-level conditional block
cond_block_h = None     # shadow hash inside conditional block!
cond_repeat_blocks = [] # (start, end, bit, total_ccx, unique_P, repeat_ccx)

# Also collect dumps of target windows & Konrad anchor boundaries!
dumps = {
    "D0_18": (114716640, 114718290, []),
    "D3_68": (114947340, 114949085, []),
    "DIFF2_goodpjw": (122455500, 122458120, []),
    "BLK_99M": (99791900, 99793200, []),
}
konrad_anchors = []  # detect lines writing b154923..b154934 or b154935..b154946 in [54145..82163490]

depth = 0
written = []
saved_h = []
block_start = [0]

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
    if depth == 0 and h[q] == 0 and q not in reg_ids:
        zs[q] = L

n_lines = 0
n_ccx_top = 0
n_ccx_cond = 0
n_ccz_top = 0
n_ccz_cond = 0

with open(kmx_3fb) as f:
    for lineno, line in enumerate(f):
        n_lines = lineno + 1
        if lineno < 82302070:
            # Fast check for Konrad anchor commit points (writes to b154923 / b154935)
            if "b154923" in line or "b154935" in line:
                if len(konrad_anchors) < 200:
                    konrad_anchors.append((lineno, line.strip()))
            continue

        # Window dumps
        for dk, (lo, hi, arr) in dumps.items():
            if lo <= lineno < hi:
                arr.append(f"{lineno}: {line.rstrip()}")

        c0 = line[0]
        # Fast path for unconditional CX!
        if c0 == 'C' and line[1] == 'X' and line[2] == ' ':
            p = line.split()
            if len(p) == 3:
                a = int(p[1][1:]); b = int(p[2][1:])
                if a in zs:
                    touch(a, lineno); zs[a] = lineno
                if b in zs:
                    touch(b, lineno)
                mark_w(b)
                v = h[b] ^ h[a]; h[b] = v
                if depth == 0:
                    if not v and b not in reg_ids:
                        zs[b] = lineno
                continue

        if c0 in ('B', 'N', 'I', 'A', 'R', 'D'):
            if line.startswith(("BIT_", "NEG", "INFO_", "APPEND_", "REGISTER", "DEBUG_")):
                continue

        p = line.split()
        if not p:
            continue
        op = p[0]
        if op == 'PUSH_CONDITION':
            if depth == 0:
                block_start[0] = lineno
                cond_block_start = lineno
                cond_block_bit = p[-1]
                cond_block_ccx = 0
                cond_block_occ = collections.Counter()
                cond_block_h = h.copy()
            saved_h.append({})
            depth += 1
            written.append(set())
            continue
        if op == 'POP_CONDITION':
            if depth:
                depth -= 1
                w = written.pop()
                sh = saved_h.pop()
                if depth == 0:
                    if cond_block_ccx >= 4:
                        uniq = len(cond_block_occ)
                        rep = cond_block_ccx - uniq
                        if rep >= 2:
                            cond_repeat_blocks.append({
                                "start": cond_block_start, "end": lineno,
                                "bit": cond_block_bit, "total_ccx": cond_block_ccx,
                                "unique_P": uniq, "repeat_ccx": rep,
                                "top_mults": cond_block_occ.most_common(5),
                            })
                    cond_block_occ = None
                    cond_block_h = None
                truly_changed = set()
                for q in w:
                    if h[q] != sh.get(q, h[q]):
                        h[q] = rnd(64)
                        zs.pop(q, None)
                        truly_changed.add(q)
                if written:
                    for q in truly_changed:
                        if q not in saved_h[-1]:
                            saved_h[-1][q] = sh[q]
                    written[-1] |= truly_changed
            continue

        cond = None
        if len(p) >= 3 and p[-2] == 'if':
            cond = p[-1]
            p = p[:-2]
        qs = [int(t[1:]) for t in p[1:] if t[0] == 'q']
        zero_before = [q in zs for q in qs]
        for q in qs:
            touch(q, lineno)

        if op in ('Z', 'CZ', 'CCZ', 'Z_POW'):
            if op == 'CCZ':
                if depth == 0 and cond is None:
                    n_ccz_top += 1
                    ha, hb, hc = h[qs[0]], h[qs[1]], h[qs[2]]
                    # Check if any control is constant 0/1 or two are equal/complement!
                    if (ha & LOW) == 0 or (hb & LOW) == 0 or (hc & LOW) == 0 or (ha & LOW) == (hb & LOW) or (ha & LOW) == (hc & LOW) or (hb & LOW) == (hc & LOW):
                        if len(free_ccz) < 200:
                            free_ccz.append((lineno, depth, qs[0], qs[1], qs[2], ha == 0, hb == 0, hc == 0))
                else:
                    n_ccz_cond += 1
            if cond is None and depth == 0:
                for q, zb in zip(qs, zero_before):
                    if zb:
                        zs[q] = lineno
            continue

        if cond is not None:
            if op == 'CCX':
                n_ccx_cond += 1
                if cond_block_occ is not None:
                    a, b, t = qs
                    P, free = AND(h[a], h[b])
                    cond_block_ccx += 1
                    cond_block_occ[P] += 1
            tgts = qs[-1:] if op in ('X', 'CX', 'CCX', 'HMR', 'R') else (qs if op == 'SWAP' else qs[1:])
            for q in tgts:
                mark_w(q)
                h[q] = rnd(64)
            for q, zb in zip(qs, zero_before):
                if zb and h[q] == 0 and depth == 0:
                    zs[q] = lineno
            continue

        if op == 'X':
            t = qs[0]; mark_w(t); h[t] ^= ONE; settle(t, lineno)
        elif op == 'CX':
            mark_w(qs[1]); h[qs[1]] ^= h[qs[0]]; settle(qs[1], lineno); settle(qs[0], lineno)
        elif op == 'SWAP':
            a, b = qs; mark_w(a); mark_w(b); h[a], h[b] = h[b], h[a]; settle(a, lineno); settle(b, lineno)
        elif op in ('R', 'HMR'):
            t = qs[0]; mark_w(t); h[t] = 0; settle(t, lineno)
        elif op == 'CCX':
            a, b, t = qs
            P, free = AND(h[a], h[b])
            if depth == 0:
                n_ccx_top += 1
                if free:
                    if len(free_ccx) < 200:
                        free_ccx.append((lineno, depth, a, b, t, (h[a] & LOW) == 0, (h[b] & LOW) == 0, (h[a] & LOW) == (h[b] & LOW)))
                elif P:
                    occ[P].append((lineno, a, b, t))
                    if (h[t] & LOW) == (P & LOW):
                        self_uncomp_ccx.append((lineno, depth, a, b, t, (h[a] >> 64), (h[b] >> 64), (h[t] >> 64) ^ (P >> 64)))
            else:
                n_ccx_cond += 1
                if cond_block_occ is not None:
                    cond_block_ccx += 1
                    cond_block_occ[P] += 1
            mark_w(t); h[t] ^= P; settle(t, lineno); settle(a, lineno); settle(b, lineno)
        elif op == 'CSWAP':
            c, a, b = qs
            P, free = AND(h[c], h[a] ^ h[b]); mark_w(a); mark_w(b); h[a] ^= P; h[b] ^= P
            for q in qs:
                settle(q, lineno)
        else:
            for q in qs:
                mark_w(q)
                h[q] = rnd(64)

for q, z in zs.items():
    if n_lines - 1 >= z:
        idle[q].append((z, n_lines, n_lines - 1))

dup_pairs = sum(len(l) - 1 for l in occ.values() if len(l) > 1)
dup_groups = sum(1 for l in occ.values() if len(l) > 1)
log(f"SCAN COMPLETE! top CCX={n_ccx_top:,}, cond CCX={n_ccx_cond:,}, top CCZ={n_ccz_top:,}, cond CCZ={n_ccz_cond:,}")
log(f"  TOP-LEVEL repeated CCX products: {dup_groups:,} groups, {dup_pairs:,} duplicate pairs!")
log(f"  TOP-LEVEL free (trivial) CCX={len(free_ccx)}, free CCZ={len(free_ccz)}")
log(f"  TOP-LEVEL exact self-uncompute CCX (h[t]==P -> HMR+CZ = 0 T!): {len(self_uncomp_ccx)}!")
cond_repeat_blocks.sort(key=lambda x: -x["repeat_ccx"])
tot_cond_rep = sum(b["repeat_ccx"] for b in cond_repeat_blocks)
log(f"  CONDITIONAL repeat-CCX blocks: {len(cond_repeat_blocks)} blocks, total repeat_ccx={tot_cond_rep:,} (total_ccx={sum(b['total_ccx'] for b in cond_repeat_blocks):,})!")
for b in cond_repeat_blocks[:25]:
    log(f"    [{b['start']}..{b['end']}] {b['bit']} tot={b['total_ccx']} uniq={b['unique_P']} rep={b['repeat_ccx']} mults={[c for _, c in b['top_mults']]}")

# ==============================================================================
# PART 2: RUN EXACT retain.plan() AT 0 EXTRA QUBITS (max_hops=0 and max_hops=3)!
# ==============================================================================
def run_plan(max_hops):
    wins = {q: sorted(ws) for q, ws in idle.items()}
    starts = {q: [w[0] for w in ws] for q, ws in wins.items()}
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
        hold_end = min(w[1] - 1, nb - 1)
        hop_pt = min(w[2], nb - 1, w[1] - 1)
        return hold_end, hop_pt
    pairs = []
    for P, lst in occ.items():
        for k in range(len(lst) - 1):
            pairs.append((lst[k + 1][0], lst[k][0], P, k))
    pairs.sort()
    hosted = 0; nhops = 0; hosted_spans = []
    for en, st, P, k in pairs:
        best = None
        for q in wins:
            r = reach(q, st - 1)
            if r is None: continue
            done = r[0] >= en
            if not done and max_hops == 0: continue
            key = (done, -r[0] if done else r[0])
            if best is None or key > best[0]: best = (key, q, r)
        if best is None: continue
        segs = []; cur, (hold_end, hop_pt) = best[1], best[2]; seg_start = st; ok = hold_end >= en
        while not ok and len(segs) < max_hops:
            if hop_pt < seg_start: break
            cand = None
            for g in wins:
                if g == cur: continue
                r = reach(g, hop_pt)
                if r is None: continue
                key = (r[0] >= en, -r[0] if r[0] >= en else r[0])
                if r[0] <= hold_end and r[0] < en: continue
                if cand is None or key > cand[0]: cand = (key, g, r)
            if cand is None: break
            segs.append((cur, seg_start, hop_pt)); seg_start = hop_pt; cur = cand[1]; hold_end, hop_pt = cand[2]; ok = hold_end >= en
        if not ok: continue
        segs.append((cur, seg_start, en))
        for q, a_, b_ in segs:
            bisect.insort(busy[q], (a_, b_))
        nhops += len(segs) - 1
        hosted += 1
        if len(hosted_spans) < 50:
            hosted_spans.append((st, en, en - st, len(segs) - 1))
    return {"max_hops": max_hops, "pairs_considered": len(pairs), "hosted_toffolis_saved": hosted,
            "hops": nhops, "sample_spans": hosted_spans[:25]}

plan0 = run_plan(0)
plan3 = run_plan(3)
log(f"EXACT retain.plan(max_hops=0): SAVED = {plan0['hosted_toffolis_saved']:,} Toffolis at 0 extra qubits!!")
log(f"EXACT retain.plan(max_hops=3): SAVED = {plan3['hosted_toffolis_saved']:,} Toffolis (hops={plan3['hops']}) at 0 extra qubits!!")

# Also check distribution of spans of duplicate pairs!
span_hist = collections.Counter()
for P, lst in occ.items():
    for k in range(len(lst) - 1):
        d = lst[k + 1][0] - lst[k][0]
        if d < 1000: span_hist["<1k"] += 1
        elif d < 10000: span_hist["1k..10k"] += 1
        elif d < 100000: span_hist["10k..100k"] += 1
        elif d < 1000000: span_hist["100k..1M"] += 1
        elif d < 10000000: span_hist["1M..10M"] += 1
        else: span_hist[">=10M"] += 1
log(f"Duplicate pair span histogram: {dict(span_hist)}")
log(f"Sample self-uncompute CCX (first 25): {self_uncomp_ccx[:25]}")
log(f"Sample free CCX (first 25): {free_ccx[:25]}")
log(f"Sample free CCZ (first 25): {free_ccz[:25]}")

# Save dumps & full JSON report
for dk, (_, _, arr) in dumps.items():
    (WORK / f"dump_{dk}.txt").write_text("\n".join(arr) + "\n")

report = {
    "counts": {"ccx_top": n_ccx_top, "ccx_cond": n_ccx_cond, "ccz_top": n_ccz_top, "ccz_cond": n_ccz_cond},
    "dup_groups": dup_groups,
    "dup_pairs": dup_pairs,
    "span_hist": dict(span_hist),
    "plan0": plan0,
    "plan3": plan3,
    "n_free_ccx": len(free_ccx),
    "free_ccx": free_ccx,
    "n_free_ccz": len(free_ccz),
    "free_ccz": free_ccz,
    "n_self_uncomp_ccx": len(self_uncomp_ccx),
    "self_uncomp_ccx_first100": self_uncomp_ccx[:100],
    "cond_repeat_summary": {"n_blocks": len(cond_repeat_blocks), "tot_repeat_ccx": tot_cond_rep},
    "cond_repeat_top60": [{"start": b["start"], "end": b["end"], "bit": b["bit"], "total_ccx": b["total_ccx"],
                           "unique_P": b["unique_P"], "repeat_ccx": b["repeat_ccx"],
                           "top_mults": [c for _, c in b["top_mults"]]} for b in cond_repeat_blocks[:60]],
    "konrad_anchors_sample": konrad_anchors[:100],
}
out = WORK / "retain_goldmine_report.json"
out.write_text(json.dumps(report, indent=2))
log(f"Saved {out} ({out.stat().st_size:,} bytes)")
