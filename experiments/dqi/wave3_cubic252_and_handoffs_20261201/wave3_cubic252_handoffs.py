"""Wave-3 Targeted Dissection of 970+ Executed T/shot in High-Leverage Conditional Blocks on 3fb3bafb:
1. b691290 @89.01M (252 CCZs under ONE flag -> 165.4 exec T/shot!):
   Extract the COMPLETE exact cubic 3-tensor (with all intervening CX/X/CZ/Z!), compute concise dim,
   contraction rank lower bound, and save full compact cubic tensor for immediate GPU/OpenMP reduction!
2. 14 x 27-T blocks @115.48M..125.87M (378.00 exec T/shot at 100% firing rate!):
   Dump full gate structure of block #0 (@115478715), check all 14 blocks' touched qubits & classical masks,
   and check 32-shot linear correlation / same-source merging / deferred-repayment candidates!
3. b49140 conditional CCX/CCZ blocks (~328 exec T/shot, 519 blocks!):
   Locate all 519 blocks, dump complete surrounding context around @111691554, inspect cubic/deferred structure!
4. 8 x 12-T (@114.41M..115.13M, 94.7 exec T/shot) + 1 x 14-T (@114.65M, 13.8 exec T/shot) + 1 x 99/42-T (@123.92M):
   Extract complete gate streams & algebraic signatures!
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
TMP = Path("/tmp/w3_c252")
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
    return [basis[p] for p in reversed(pivs)]


def gf2_rank(vecs):
    return len(rref_vecs(vecs))


# Stream KMX to extract exact windows:
# 1. b691290 full span [89014850 .. 89033000]
# 2. All 14 27-T blocks (first 1 full dump, all 14 summaries of touched qubits & bits!)
# 3. b49140 cluster around [111691450 .. 111692300] + histogram of ALL b49140 cond-T locations
# 4. 8x12 block @114416338..114416565 + 14-T block @114655126..114655380
# 5. 99-T/42-T blocks @123919500..123940300 (summary of op types & bits)
TWENTY7_STARTS = {
    115478715, 115658834, 116307514, 116487352, 116666005, 116844078,
    117852046, 118102768, 118352405, 118598404, 118854302, 119099875,
    122800872, 125866992,
}

w_b691290 = []
w_b49140_snip = []
w_12T = []
w_14T = []
w_27_0 = []
t27_meta = {}
b49140_locs = []  # (start, end, ccx, ccz)
cond_99_42_ops = collections.Counter()

in_27 = None
cond_stack = []

with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if L < 88900000:
            continue
        s = raw.rstrip()
        if not s:
            continue
        p = s.split()
        op = p[0]

        if 89014850 <= L <= 89033000:
            w_b691290.append((L, s))
        if 111691500 <= L <= 111692250:
            w_b49140_snip.append((L, s))
        if 114416330 <= L <= 114416565:
            w_12T.append((L, s))
        if 114655120 <= L <= 114655380:
            w_14T.append((L, s))
        if 123919565 <= L <= 123940280:
            cond_99_42_ops[op] += 1

        if L in TWENTY7_STARTS:
            in_27 = {"start": L, "depth0": len(cond_stack), "bit": p[2], "qubits": set(), "ccx_q": set(), "ccz_q": set(), "bits": set(), "ops": collections.Counter()}
        if in_27 is not None:
            in_27["ops"][op] += 1
            for tok in p[1:]:
                if tok.startswith("q"): in_27["qubits"].add(int(tok[1:]))
                elif tok.startswith("b"): in_27["bits"].add(int(tok[1:]))
            if op == "CCX":
                for tok in p[1:4]: in_27["ccx_q"].add(int(tok[1:]))
            elif op == "CCZ":
                for tok in p[1:4]: in_27["ccz_q"].add(int(tok[1:]))
            if in_27["start"] == 115478715:
                w_27_0.append((L, s))

        if op == "PUSH_CONDITION":
            b = int(p[2][1:]) if (len(p) >= 3 and p[2].startswith("b")) else -1
            cond_stack.append({"start": L, "bit": b, "ccx": 0, "ccz": 0})
        elif op == "POP_CONDITION":
            if cond_stack:
                blk = cond_stack.pop()
                if cond_stack:
                    cond_stack[-1]["ccx"] += blk["ccx"]
                    cond_stack[-1]["ccz"] += blk["ccz"]
                else:
                    if blk["bit"] == 49140 and (blk["ccx"] + blk["ccz"] > 0):
                        b49140_locs.append((blk["start"], L, blk["ccx"], blk["ccz"]))
            if in_27 is not None and len(cond_stack) == in_27["depth0"]:
                in_27["end"] = L
                t27_meta[in_27["start"]] = {
                    "start": in_27["start"], "end": L, "bit": in_27["bit"],
                    "n_q": len(in_27["qubits"]), "qubits": sorted(in_27["qubits"]),
                    "ccz_q": sorted(in_27["ccz_q"]), "bits": sorted(in_27["bits"]),
                    "ops": dict(in_27["ops"]),
                }
                in_27 = None
        elif cond_stack:
            if op == "CCX": cond_stack[-1]["ccx"] += 1
            elif op == "CCZ": cond_stack[-1]["ccz"] += 1

log("Finished KMX extraction!")

# ==============================================================================
# ANALYSIS 1: b691290 (252 CCZs @89.01M..89.03M!)
# ==============================================================================
# Check what ops live inside [89014850..89033000]!
ops_691 = collections.Counter(s.split()[0] for _, s in w_b691290)
log(f"=== b691290 WINDOW [89014850..89033000] ({len(w_b691290)} lines): {dict(ops_691)} ===")
# Find first and last PUSH_CONDITION if b691290
p691_lines = [L for L, s in w_b691290 if s == "PUSH_CONDITION if b691290"]
log(f"  PUSH_CONDITION if b691290 count={len(p691_lines)}, first={p691_lines[0] if p691_lines else None}, last={p691_lines[-1] if p691_lines else None}")
# Dump 40 lines around first PUSH_CONDITION if b691290!
if p691_lines:
    f0 = p691_lines[0]
    snip = [(L, s) for L, s in w_b691290 if f0 - 30 <= L <= f0 + 40]
    log("  Context around first b691290 PUSH:")
    for L, s in snip:
        log(f"    {L}: {s}")

# Track exact linear frame across ALL b691290 CCZs (check if any non-Clifford CCX/HMR occurs between them!)
between_ops = collections.Counter()
if p691_lines:
    L_lo, L_hi = p691_lines[0], p691_lines[-1] + 5
    qmap = {}
    def qid(q):
        i = qmap.get(q)
        if i is None: i = len(qmap); qmap[q] = i
        return i
    lin = []
    ccz_triples = []  # (u, v, w) in entrance linear frame
    in_691 = False
    for L, s in w_b691290:
        if L < L_lo or L > L_hi: continue
        p = s.split(); op = p[0]
        between_ops[op] += 1
        if op == "PUSH_CONDITION" and len(p) >= 3 and p[2] == "b691290":
            in_691 = True
        elif op == "POP_CONDITION" and in_691:
            in_691 = False
        elif op == "CX":
            c, t = qid(int(p[1][1:])), qid(int(p[2][1:]))
            while len(lin) < len(qmap): lin.append(1 << len(lin))
            lin[t] ^= lin[c]
        elif op == "SWAP":
            a, b = qid(int(p[1][1:])), qid(int(p[2][1:]))
            while len(lin) < len(qmap): lin.append(1 << len(lin))
            lin[a], lin[b] = lin[b], lin[a]
        elif op == "CCZ" and in_691:
            a, b, c = qid(int(p[1][1:])), qid(int(p[2][1:])), qid(int(p[3][1:]))
            while len(lin) < len(qmap): lin.append(1 << len(lin))
            ccz_triples.append((lin[a], lin[b], lin[c]))
    log(f"  Between first..last b691290 PUSH: ops={dict(between_ops)}, extracted {len(ccz_triples)} CCZ triples!")
    # Compute exact concise dimension and contraction rank lower bound of the 252-CCZ cubic!
    all_vecs = [v for tri in ccz_triples for v in tri]
    basis = rref_vecs(all_vecs)
    d_span = len(basis)
    pivs = [b.bit_length() - 1 for b in basis]
    def coords(v):
        c = 0; x = v
        for i, (b, pv) in enumerate(zip(basis, pivs)):
            if (x >> pv) & 1: x ^= b; c |= (1 << i)
        assert x == 0
        return c
    compact_tri = [(coords(u), coords(v), coords(w)) for u, v, w in ccz_triples]
    # Compute exact contraction rank along every coordinate direction i=0..d_span-1 (and 64 random directions!)
    def contract_rank(direction):
        # Alternating matrix M[x,y] = sum_{(u,v,w)} (<dir,u>*(v^w) + <dir,v>*(u^w) + <dir,w>*(u^v))
        rows = [0] * d_span
        for u, v, w in compact_tri:
            du = (u & direction).bit_count() & 1
            dv = (v & direction).bit_count() & 1
            dw = (w & direction).bit_count() & 1
            # For each pair with 3rd bit == 1, add bivector!
            for active, a, b in ((du, v, w), (dv, u, w), (dw, u, v)):
                if active:
                    x = a
                    while x: low = x & -x; rows[low.bit_length()-1] ^= b; x ^= low
                    x = b
                    while x: low = x & -x; rows[low.bit_length()-1] ^= a; x ^= low
        return gf2_rank(rows)
    coord_rks = [contract_rank(1 << i) for i in range(d_span)]
    nonzero_coords = sum(1 for r in coord_rks if r > 0)
    import random
    rng = random.Random(42)
    rand_rks = [contract_rank(rng.randrange(1, 1 << d_span)) for _ in range(128)]
    mean_rk = sum(rand_rks) / len(rand_rks)
    lb_ccz = int((4 * mean_rk + 6.9999) // 7)
    log(f"  b691290 CUBIC TENSOR: n_ccz={len(compact_tri)}, d_span={d_span}, nonzero_coord_rks={nonzero_coords}/{d_span}, "
        f"coord_rks[:20]={coord_rks[:20]}, rand_mean_rk={mean_rk:.2f}, max_rk={max(rand_rks)}, min_rk={min(rand_rks)}, LB_CCZ>={lb_ccz} (vs {len(compact_tri)})!")

# ==============================================================================
# ANALYSIS 2: 14 x 27-T BLOCKS (@115.48M..125.87M, 378 exec T/shot!)
# ==============================================================================
log(f"=== 14 x 27-T BLOCKS ({len(t27_meta)} captured) ===")
for st in sorted(t27_meta.keys()):
    m = t27_meta[st]
    log(f"  @{st}..{m['end']} cond={m['bit']} n_q={m['n_q']} qubits={m['qubits']} ccz={m['ccz_q']} bits={m['bits']} ops={m['ops']}")

# ==============================================================================
# ANALYSIS 3: b49140 BLOCKS (519 blocks, ~328 exec T/shot!)
# ==============================================================================
loc_buckets = collections.Counter(st // 1000000 for st, _, _, _ in b49140_locs)
log(f"=== b49140 COND-T BLOCKS: total={len(b49140_locs)}, sum_T={sum(c+z for _,_,c,z in b49140_locs)}, loc_M={sorted(loc_buckets.items())} ===")
log(f"  First 15 b49140 blocks: {b49140_locs[:15]}")
log("  Snippet [111691545..111691640]:")
for L, s in w_b49140_snip:
    if 111691545 <= L <= 111691645:
        log(f"    {L}: {s}")

# ==============================================================================
# ANALYSIS 4: 8x12 (@114416338) & 14-T (@114655126) & 99/42-T (@123919565..123940280)
# ==============================================================================
log(f"=== 12-T BLOCK @114416338 ({len(w_12T)} lines, non-CX) ===")
for L, s in w_12T:
    if not s.startswith("CX "):
        log(f"    {L}: {s}")
log(f"=== 14-T BLOCK @114655126 ({len(w_14T)} lines, non-CX) ===")
for L, s in w_14T:
    if not s.startswith("CX "):
        log(f"    {L}: {s}")
log(f"=== 99/42-T [123919565..123940280] op counts: {dict(cond_99_42_ops)} ===")

report = {
    "b691290_cubic": {
        "n_ccz": len(compact_tri) if p691_lines else 0,
        "d_span": d_span if p691_lines else 0,
        "between_ops": dict(between_ops),
        "coord_rks": coord_rks if p691_lines else [],
        "rand_mean_rk": mean_rk if p691_lines else 0,
        "lb_ccz": lb_ccz if p691_lines else 0,
        "compact_tri": compact_tri if p691_lines else [],
    },
    "t27_meta": {str(k): v for k, v in t27_meta.items()},
    "w_27_0": w_27_0,
    "b49140_summary": {"count": len(b49140_locs), "loc_M": dict(loc_buckets), "first20": b49140_locs[:20]},
    "w_b49140_snip": w_b49140_snip[:200],
    "w_12T": w_12T,
    "w_14T": w_14T,
}
out = WORK / "wave3_cubic252_handoffs.json"
out.write_text(json.dumps(report))
log(f"Saved {out} ({out.stat().st_size:,} bytes)")
