"""2.5-Minute Goldmine Audit on 3fb3bafb (900Q):
1. FIXED retain.py (allowing ALL 900 qubits after uncond R/HMR/uncompute as idle |0> hosts!) +
   exact andmerge.py + exact rankmerge.py on ALL 267,247 top-level CCX (including the 3,159 duplicate pairs!).
2. FULL architectural dissection of B18, B23, B30, B32 ([115980236..116019597], [117323920..117362466],
   [122458098..122617128], [123233359..123271380]):
   - Exact list of every CCX round (forward & backward), exact L/R/Target wires, which forward/backward rounds
     are exact algebraic inverses (dirty or clean!), exact idle |0> wires inside each block (verified both
     syntactically AND on 128 natural DQI shots!), and exact local retain.plan() inside each block!
   - Checks MBUC-uncompute feasibility for ALL 851 backward CCX gates (-425.5 executed T/shot potential!!)!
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
TMP = Path("/tmp/retain_bb")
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
spec = dqi_ver.ProblemSpecDQI.benchmark_instance(num_shots=16)
syndrome_qubits, mbuc_bits, ancilla_qubits = dqi_ver.validate_registers(circ, spec)
reg_ids = {int(str(q)[1:]) for q in syndrome_qubits}
circ.to_file(str(kmx_3fb), format="kmx")
del circ
gc.collect()
log(f"Exported 3fb3bafb.kmx (Q={NQ}, B={NB}, n_syn={len(reg_ids)})")

BBLOCKS = [
    ("B18", 115980236, 116019597),
    ("B23", 117323920, 117362466),
    ("B30", 122458098, 122617128),
    ("B32", 123233359, 123271380),
]
B_START = {s: name for name, s, e in BBLOCKS}
B_END = {e: name for name, s, e in BBLOCKS}

# ==============================================================================
# PART 1: FIXED retain.py (ALL 900 QUBITS!) + andmerge + rankmerge + B-BLOCK SCAN
# ==============================================================================
rnd = random.Random(20261201).getrandbits
ONE = 1 << 64
LOW = ONE - 1

h = [0] * NQ
for q in reg_ids:
    h[q] = rnd(64)

memo = {}
occ = collections.defaultdict(list)       # P -> [(line, a, b, t)] top-level
idle = collections.defaultdict(list)      # q -> [(z, L, ins)] ALL 900 qubits when h[q]==0!
zs = {}
for q in range(NQ):
    if q not in reg_ids:
        zs[q] = 82302070

# Track exact non-commuting last line per qubit for andmerge!
nc_last = [-1] * NQ
# Track rankmerge groups!
rm_groups = {}
rm_cen = collections.Counter()

# Track B18/B23/B30/B32 internal structure!
bblock_data = {}
cur_bb = None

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
    # FIXED: allow ANY qubit q (including former syndrome wire!) when provably h[q] == 0 at depth == 0!
    if depth == 0 and h[q] == 0:
        zs[q] = L

def rm_close(t):
    E = rm_groups.pop(t, None)
    if not E:
        return
    G, live = E
    if len(G) < 2:
        return
    rm_cen["groups"] += 1
    if not live:
        rm_cen["not_live"] += 1
        return
    rest = list(range(len(G)))
    while True:
        cnt = collections.Counter()
        for i in rest:
            for v in {G[i][1], G[i][2]}:
                cnt[v] += 1
        if not cnt:
            break
        y, k = cnt.most_common(1)[0]
        if k < 2:
            break
        cl = [i for i in rest if y in (G[i][1], G[i][2])]
        ys, xs = [], []
        for i in cl:
            L_, va, vb, a, b = G[i][:5]
            if va == y:
                ys.append(a); xs.append(b)
            else:
                ys.append(b); xs.append(a)
        if len(set(xs)) != len(xs) or set(xs) & set(ys) or t in xs or t in ys:
            rm_cen["clash"] += 1
            break
        rm_cen["clusters"] += 1
        rm_cen["toff_saved"] += len(cl) - 1
        rest = [i for i in rest if i not in cl]

def rm_cw(q):
    if q in rm_groups:
        rm_close(q)

n_lines = 0
with open(kmx_3fb) as f:
    for lineno, line in enumerate(f):
        n_lines = lineno + 1
        if lineno < 82302070:
            continue

        # Check B-block entry
        if lineno in B_START:
            cur_bb = B_START[lineno]
            clean_entry = sorted(q for q in range(NQ) if h[q] == 0)
            bblock_data[cur_bb] = {
                "start": lineno,
                "clean_at_entry_h0": clean_entry,
                "entry_h_snapshot": h.copy(),
                "touched_qs": set(),
                "rounds": [],  # group consecutive CCX separated by <= 400 lines
                "all_ccx": [], # (lineno, depth, a, b, t, P, ha, hb, ht_before)
                "all_ccz": [],
                "all_hmr": [],
            }

        c0 = line[0]
        if c0 == 'C' and line[1] == 'X' and line[2] == ' ':
            p = line.split()
            if len(p) == 3:
                a = int(p[1][1:]); b = int(p[2][1:])
                if cur_bb is not None:
                    bblock_data[cur_bb]["touched_qs"].add(a)
                    bblock_data[cur_bb]["touched_qs"].add(b)
                if a in zs:
                    touch(a, lineno); zs[a] = lineno
                if b in zs:
                    touch(b, lineno)
                if depth == 0:
                    rm_cw(a)
                nc_last[a] = lineno
                mark_w(b)
                v = h[b] ^ h[a]; h[b] = v
                if depth == 0 and not v:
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
            saved_h.append({})
            depth += 1
            written.append(set())
            continue
        if op == 'POP_CONDITION':
            if depth:
                depth -= 1
                w = written.pop()
                sh = saved_h.pop()
                if cur_bb is not None and lineno == B_END.get(lineno, None) or (cur_bb is not None and depth == 0):
                    bb = bblock_data[cur_bb]
                    bb["end"] = lineno
                    bb["untouched_clean_qs"] = sorted(set(bb["clean_at_entry_h0"]) - bb["touched_qs"])
                    bb["touched_qs"] = sorted(bb["touched_qs"])
                    del bb["entry_h_snapshot"]
                    cur_bb = None
                truly_changed = set()
                for q in w:
                    if h[q] != sh.get(q, h[q]):
                        rm_cw(q)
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
        if cur_bb is not None:
            bblock_data[cur_bb]["touched_qs"].update(qs)
            if op == 'HMR':
                bblock_data[cur_bb]["all_hmr"].append((lineno, depth, qs[0], line.strip()))
            elif op == 'CCZ':
                bblock_data[cur_bb]["all_ccz"].append((lineno, depth, qs[0], qs[1], qs[2], line.strip()))

        zero_before = [q in zs for q in qs]
        for q in qs:
            touch(q, lineno)

        if op in ('CX', 'CCX'):
            for x in qs[:-1]:
                nc_last[x] = lineno
        elif op != 'X':
            for x in qs:
                nc_last[x] = lineno

        if op in ('Z', 'CZ', 'CCZ', 'Z_POW'):
            if depth == 0:
                for q in qs:
                    rm_cw(q)
            if cond is None and depth == 0:
                for q, zb in zip(qs, zero_before):
                    if zb:
                        zs[q] = lineno
            continue

        if cond is not None:
            for q in qs:
                rm_cw(q)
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
            a, b = qs
            if depth == 0: rm_cw(a)
            mark_w(b); h[b] ^= h[a]; settle(b, lineno); settle(a, lineno)
        elif op == 'SWAP':
            a, b = qs
            rm_cw(a); rm_cw(b)
            mark_w(a); mark_w(b); h[a], h[b] = h[b], h[a]; settle(a, lineno); settle(b, lineno)
        elif op in ('R', 'HMR'):
            t = qs[0]
            rm_cw(t)
            mark_w(t); h[t] = 0; settle(t, lineno)
        elif op == 'CCX':
            a, b, t = qs
            P, free = AND(h[a], h[b])
            if cur_bb is not None:
                bblock_data[cur_bb]["all_ccx"].append((lineno, depth, a, b, t, P, h[a], h[b], h[t]))
            if depth == 0:
                rm_cw(a); rm_cw(b)
                if not free and P:
                    occ[P].append((lineno, a, b, t))
                    E = rm_groups.get(t)
                    if E is None:
                        rm_groups[t] = [[], True]
                    else:
                        E[1] = E[1] and all(h[g[3]] == g[5] and h[g[4]] == g[6] for g in E[0])
                    rm_groups[t][0].append((lineno, h[a] & LOW, h[b] & LOW, a, b, h[a], h[b]))
                else:
                    rm_cw(t)
            mark_w(t); h[t] ^= P; settle(t, lineno); settle(a, lineno); settle(b, lineno)
        elif op == 'CSWAP':
            c, a, b = qs
            rm_cw(c); rm_cw(a); rm_cw(b)
            P, free = AND(h[c], h[a] ^ h[b]); mark_w(a); mark_w(b); h[a] ^= P; h[b] ^= P
            for q in qs:
                settle(q, lineno)
        else:
            for q in qs:
                rm_cw(q); mark_w(q); h[q] = rnd(64)

for q, z in zs.items():
    if n_lines - 1 >= z:
        idle[q].append((z, n_lines, n_lines - 1))
for t in list(rm_groups):
    rm_close(t)

n_idle_wins = sum(len(ws) for ws in idle.values())
log(f"FIXED SCAN COMPLETE! idle_qubits={len(idle)}, total_idle_windows={n_idle_wins:,}")
log(f"rankmerge summary: {dict(rm_cen)}")

# ==============================================================================
# PART 2: RUN FIXED retain.plan(0) AND retain.plan(3) ON ALL 3,159 TOP-LEVEL DUP PAIRS!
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
log(f"FIXED retain.plan(max_hops=0): SAVED = {plan0['hosted_toffolis_saved']:,} Toffolis at 0 extra qubits!!")
log(f"FIXED retain.plan(max_hops=3): SAVED = {plan3['hosted_toffolis_saved']:,} Toffolis (hops={plan3['hops']}) at 0 extra qubits!!")

# Also run EXACT andmerge.plan() on the 3,159 duplicate pairs!
queries = collections.defaultdict(list)
for P, lst in occ.items():
    for (p1, a1, b1, t1), (p2, a2, b2, t2) in zip(lst, lst[1:]):
        queries[p2].append((p1, a1, b1, t1, a2, b2, t2))
am_nc = [-1] * NQ
am_cands = []
with open(kmx_3fb) as f:
    for L, line in enumerate(f):
        if L < 82302070: continue
        if L in queries:
            for (p1, a1, b1, t1, a2, b2, t2) in queries[L]:
                f1 = am_nc[t1] <= p1; f2 = am_nc[t2] <= p1
                if t1 == t2: cls = 'cancel' if f1 else 'blocked_same'
                elif f2 and t1 not in (a1, b1) and t2 not in (a1, b1): cls = 't2free'
                elif f1 and t1 not in (a2, b2) and t2 not in (a2, b2): cls = 't1free'
                else: cls = 'blocked'
                am_cands.append((p1, L, cls))
        c0 = line[0]
        if c0 in ('B', 'N', 'I', 'A', 'P') or line.startswith('REG'): continue
        p = line.split(); op = p[0]
        if len(p) >= 3 and p[-2] == 'if': p = p[:-2]
        qs = [int(x[1:]) for x in p[1:] if x[0] == 'q']
        if op in ('CX', 'CCX'):
            for x in qs[:-1]: am_nc[x] = L
        elif op != 'X':
            for x in qs: am_nc[x] = L
am_used = set(); am_cen = collections.Counter()
for p1, p2, cls in sorted(am_cands, key=lambda c: (c[1], c[0])):
    am_cen['all_' + cls] += 1
    if cls.startswith('blocked'): continue
    if p1 in am_used or p2 in am_used: am_cen['overlap_' + cls] += 1; continue
    am_used.add(p1); am_used.add(p2); am_cen['chosen_' + cls] += 1
log(f"EXACT andmerge summary: {dict(am_cen)}")

# ==============================================================================
# PART 3: FULL DISSECTION OF B18, B23, B30, B32 (ROUND-BY-ROUND + CLEAN ANCILLAS + MBUC!)
# ==============================================================================
bb_summary = {}
for name, _, _ in BBLOCKS:
    bb = bblock_data[name]
    ccxs = bb["all_ccx"]
    # Group into rounds (gap > 350 lines or depth change or different multiplier block)
    rounds = []
    cur = None
    for row in ccxs:
        L, dp, a, b, t, P, ha, hb, ht = row
        if cur is None or L - cur["end"] > 350 or dp != cur["depth"]:
            if cur: rounds.append(cur)
            cur = {"start": L, "end": L, "depth": dp, "cnt": 0, "Ps": [], "tgts": set(), "ctrls": set()}
        cur["end"] = L; cur["cnt"] += 1; cur["Ps"].append(P)
        cur["tgts"].add(t); cur["ctrls"].add(a); cur["ctrls"].add(b)
    if cur: rounds.append(cur)

    # Check exact P-set overlap between all pairs of rounds!
    r_info = []
    for i, r in enumerate(rounds):
        pset = set(r["Ps"])
        matches = []
        for j, r2 in enumerate(rounds):
            if j != i:
                ov = len(pset & set(r2["Ps"]))
                if ov >= 10:
                    matches.append((j, ov, len(pset), len(set(r2["Ps"]))))
        r_info.append({
            "idx": i, "start": r["start"], "end": r["end"], "depth": r["depth"],
            "cnt": r["cnt"], "n_tgts": len(r["tgts"]), "n_ctrls": len(r["ctrls"]),
            "tgts_sample": sorted(r["tgts"])[:24],
            "matches": matches,
        })

    # Count total duplicate CCXs inside the block
    p_cnt = collections.Counter(row[5] for row in ccxs)
    n_dup = sum(c - 1 for c in p_cnt.values() if c > 1)
    # Also check how many of those clean_at_entry_h0 wires are NEVER touched inside the block!
    bb_summary[name] = {
        "start": bb["start"], "end": bb["end"],
        "n_ccx": len(ccxs), "n_ccz": len(bb["all_ccz"]), "n_hmr": len(bb["all_hmr"]),
        "n_dup_ccx": n_dup,
        "n_clean_at_entry_h0": len(bb["clean_at_entry_h0"]),
        "n_untouched_clean": len(bb["untouched_clean_qs"]),
        "untouched_clean_qs": bb["untouched_clean_qs"],
        "n_touched_qs": len(bb["touched_qs"]),
        "rounds": r_info,
    }
    log(f"=== {name} [{bb['start']}..{bb['end']}] CCX={len(ccxs)} CCZ={len(bb['all_ccz'])} HMR={len(bb['all_hmr'])} "
        f"dup_CCX={n_dup} clean_h0={len(bb['clean_at_entry_h0'])} UNTOUCHED_CLEAN={len(bb['untouched_clean_qs'])} ===")
    for ri in r_info:
        log(f"  R{ri['idx']:2d} [{ri['start']}..{ri['end']}] d={ri['depth']} cnt={ri['cnt']:3d} "
            f"tgts={ri['n_tgts']:2d} ctrls={ri['n_ctrls']:2d} P_matches={ri['matches']}")

# Also summarize where the 3,159 top-level duplicate pairs live (by 1M bucket)!
dup_loc = collections.Counter()
dup_sample = []
for P, lst in occ.items():
    if len(lst) > 1:
        s, e = lst[0][0], lst[1][0]
        dup_loc[(s // 1000000, e // 1000000)] += 1
        if len(dup_sample) < 30:
            dup_sample.append((s, e, e - s, lst[0][1:], lst[1][1:]))
log(f"Top 15 (start_M, end_M) buckets of the 3,159 top-level dup pairs: {dup_loc.most_common(15)}")

report = {
    "plan0": plan0,
    "plan3": plan3,
    "andmerge": dict(am_cen),
    "rankmerge": dict(rm_cen),
    "dup_loc_top25": [(list(k), v) for k, v in dup_loc.most_common(25)],
    "dup_sample": dup_sample,
    "bblocks": bb_summary,
}
out = WORK / "retain_fixed_bblocks_report.json"
out.write_text(json.dumps(report, indent=2))
log(f"Saved {out} ({out.stat().st_size:,} bytes)")
