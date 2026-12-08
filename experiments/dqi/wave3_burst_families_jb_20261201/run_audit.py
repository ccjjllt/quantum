"""Wave-3 Strike F (ccjjllt CPU):
DISSECT ALL UNEXPLAINED LARGE DEPTH-0 CCX BURST FAMILIES IN 3fb3bafb:
- 6 x 282 (@97.86M..98.40M, 1,692 CCX) -> check J_B (183 -> 173 = -10 T/site!) AND shared-scalar!
- 2 x 183 (@89.27M, @113.25M, 366 CCX) -> check J_B (183 -> 173 = -10 T/site!)!
- 8 x 210 (1,680 CCX), 7 x 168 (1,176 CCX), 24 x 126 (3,024 CCX) -> check shared-scalar k=3,4,5!
- 21 x 114 (2,394 CCX), 17 x 198 (3,366 CCX), 39 x 50 (1,950 CCX), 35 x 56 (1,960 CCX), 51 x 31 (1,581 CCX)!
- ALSO inspect the EXACT 9-bit ratio structure inside c27#0's pre-scaling [115471950..115478715]!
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
TMP = Path("/tmp/w3_strike_f")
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
kmb_3fb.unlink()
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


# Pass 1: Collect ALL depth-0 CCX bursts of target sizes {282, 183, 210, 168, 126, 114, 198, 50, 56, 31, 98, 69}!
# Capture the FIRST 3 full instances of EACH target size so we can algebraically dissect EVERY family!
TARGETS = {282, 183, 210, 168, 126, 114, 198, 50, 56, 31, 98, 69}
samples = collections.defaultdict(list)  # size -> list of (start_L, end_L, lines_list)
counts_by_sz = collections.Counter()

depth = 0
cur_lines = []
cur_ccx = 0
cur_start = None
c27_pre_lines = []

with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if L < 82200000: continue
        s = raw.rstrip()
        if not s: continue
        if 115471940 <= L < 115478720:
            c27_pre_lines.append((L, s))
        p = s.split(); op = p[0]
        if op == "PUSH_CONDITION":
            depth += 1
        elif op == "POP_CONDITION":
            if depth > 0: depth -= 1
        elif depth == 0:
            if op == "HMR":
                if cur_ccx in TARGETS:
                    counts_by_sz[cur_ccx] += 1
                    if len(samples[cur_ccx]) < 3:
                        samples[cur_ccx].append((cur_start, L, cur_lines))
                cur_lines = []; cur_ccx = 0; cur_start = None
            elif op in ("CX", "X", "CCX", "SWAP") and "if" not in p:
                if op == "CCX":
                    if cur_start is None: cur_start = L
                    cur_ccx += 1
                if cur_start is not None or len(cur_lines) < 2500:
                    cur_lines.append((L, s))
                    if cur_start is None and len(cur_lines) > 2500:
                        cur_lines = cur_lines[-1000:]
kmx_3fb.unlink()
log(f"Captured target bursts! counts={dict(counts_by_sz)}")


def dissect_burst(sz, idx, st_L, en_L, lines):
    # Split into pure bilinear sublayers (splitting whenever CCX hits dirty wire)
    dirty = set()
    subs = []
    cur = []
    for L, s in lines:
        p = s.split(); op = p[0]
        if op == "SWAP":
            # track swaps cleanly
            a, b = p[1], p[2]
            da, db = a in dirty, b in dirty
            if da != db:
                if da: dirty.remove(a); dirty.add(b)
                else: dirty.remove(b); dirty.add(a)
            cur.append((L, op, p[1:]))
        elif op == "CX":
            if p[1] in dirty: dirty.add(p[2])
            cur.append((L, op, p[1:]))
        elif op == "CCX":
            a, b, t = p[1], p[2], p[3]
            if a in dirty or b in dirty:
                subs.append(cur); cur = []; dirty = set()
            cur.append((L, op, p[1:]))
            dirty.add(t)
    if cur: subs.append(cur)

    sub_reports = []
    for si, sl in enumerate(subs):
        ccxs = [x for x in sl if x[1] == "CCX"]
        if not ccxs: continue
        lin, nl, Ls, Rs = {}, {}, [], []
        for L, op, args in sl:
            if op == "SWAP":
                a, b = int(args[0][1:]), int(args[1][1:])
                la, lb = lin.get(a, 1<<a), lin.get(b, 1<<b)
                na, nb = nl.get(a, 0), nl.get(b, 0)
                lin[a], lin[b] = lb, la; nl[a], nl[b] = nb, na
            elif op == "CX":
                c, t = int(args[0][1:]), int(args[1][1:])
                lin[t] = lin.get(t, 1<<t) ^ lin.get(c, 1<<c)
                nl[t] = nl.get(t, 0) ^ nl.get(c, 0)
            elif op == "CCX":
                a, b, t = int(args[0][1:]), int(args[1][1:]), int(args[2][1:])
                Ls.append(lin.get(a, 1<<a)); Rs.append(lin.get(b, 1<<b))
                nl[t] = nl.get(t, 0) ^ (1 << (len(Ls) - 1))
        bL, bR = rref_vecs(Ls), rref_vecs(Rs)
        bLR = rref_vecs(Ls + Rs)
        out_qs = sorted(q for q, m in nl.items() if m)
        # Connected components by output qubit overlap AND input overlap!
        # Also split by 42 / 99 / 84 chunks to check shared scalars or J_B structure!
        # Find connected components of CCX terms sharing outputs!
        adj = [set() for _ in range(len(Ls))]
        for q, m in nl.items():
            ts = [t for t in range(len(Ls)) if (m >> t) & 1]
            for t in ts[1:]:
                adj[ts[0]].add(t); adj[t].add(ts[0])
        vis = [False] * len(Ls)
        comps = []
        for t in range(len(Ls)):
            if not vis[t]:
                q_bfs = [t]; vis[t] = True; comp = []
                while q_bfs:
                    u = q_bfs.pop(); comp.append(u)
                    for w in adj[u]:
                        if not vis[w]: vis[w] = True; q_bfs.append(w)
                cL = rref_vecs([Ls[u] for u in comp])
                cR = rref_vecs([Rs[u] for u in comp])
                cO = sum(1 for q, m in nl.items() if any((m >> u) & 1 for u in comp))
                comps.append((len(comp), len(cL), len(cR), cO, cL, cR))
        # Check how many distinct cL and cR subspaces exist across components!
        uL = collections.Counter(c[4] for c in comps)
        uR = collections.Counter(c[5] for c in comps)
        # Also check pairwise dimension of (cL_i + cL_j) and (cR_i + cR_j) for J_B detection!
        pair_inter = []
        for i in range(len(comps)):
            for j in range(i + 1, len(comps)):
                il = len(comps[i][4]) + len(comps[j][4]) - len(rref_vecs(list(comps[i][4]) + list(comps[j][4])))
                ir = len(comps[i][5]) + len(comps[j][5]) - len(rref_vecs(list(comps[i][5]) + list(comps[j][5])))
                ilr = len(comps[i][4]) + len(comps[j][5]) - len(rref_vecs(list(comps[i][4]) + list(comps[j][5])))
                irl = len(comps[i][5]) + len(comps[j][4]) - len(rref_vecs(list(comps[i][5]) + list(comps[j][4])))
                if max(il, ir, ilr, irl) >= 6:
                    pair_inter.append((i, j, comps[i][:4], comps[j][:4], (il, ir, ilr, irl)))
        sub_reports.append({
            "sub": si, "n": len(Ls), "rkL": len(bL), "rkR": len(bR), "rkLR": len(bLR), "n_out": len(out_qs),
            "comps": [c[:4] for c in comps],
            "top_uL": [v for _, v in uL.most_common(5)], "top_uR": [v for _, v in uR.most_common(5)],
            "pair_inter": pair_inter[:8],
        })
    log(f"=== BURST sz={sz} #{idx} [@{st_L}..{en_L}] ({len(sub_reports)} sublayers) ===")
    for sr in sub_reports:
        log(f"  sub#{sr['sub']}: n={sr['n']:3d} rkL={sr['rkL']:2d} rkR={sr['rkR']:2d} rkLR={sr['rkLR']:3d} out={sr['n_out']:3d} | comps={sr['comps']} | top_uL={sr['top_uL']} top_uR={sr['top_uR']} | inter={sr['pair_inter'][:4]}")
    return sub_reports


report = {"counts": dict(counts_by_sz), "dissect": {}}
for sz in sorted(TARGETS):
    report["dissect"][str(sz)] = []
    for idx, (st_L, en_L, lines) in enumerate(samples[sz][:2]):
        report["dissect"][str(sz)].append(dissect_burst(sz, idx, st_L, en_L, lines))

# Also inspect c27#0 pre-scaling lines [115471950..115478715] — why 9 bits of ratio entropy?
log("=== c27#0 PRE-SCALING ANATOMY [115471950..115478715] ===")
pre_ops = collections.Counter(s.split()[0] for _, s in c27_pre_lines)
log(f"  pre ops ({len(c27_pre_lines)} lines): {dict(pre_ops)}")
# Find all BIT_INVERT / BIT_STORE source bits and HMR bits just before 115471950!
inv_src = collections.Counter(s.split()[-1] for _, s in c27_pre_lines if s.startswith("BIT_INVERT") and " if " in s)
log(f"  top 20 BIT_INVERT source bits in c27#0 pre-scaling: {inv_src.most_common(20)}")

(WORK / "wave3_strike_f_report.json").write_text(json.dumps(report, indent=2))
log("ALL DONE!")
