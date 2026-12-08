"""Wave-3 Strike G (ccjjllt CPU):
DEEP ALGEBRAIC DISSECTION OF THE 4 BIGGEST NEW TARGETS FROM STRIKE F:
1. BURST sz=114 (9 instances = 1,026 CCX, @109361801..109430466):
   - Why did sub#0 report n=99, rkL=13, rkR=13, out=24?! Full op breakdown + check if conditional CX interleaved OR genuinely low-rank!
2. BURST sz=282 (6 instances = 1,692 CCX, @97860074..98405556) & BURST sz=183 #1 (@113250846):
   - Extract exact 48x48->60 bilinear tensor of 282 and 48x36->48 tensor of 183!
   - Compute exact slice ranks, GF(2^12) word decomposition, test whether 282/183 contains J_B (183->173 = -10 T/site!)
     OR 4x4->5 polynomial/field structure (< 282 CCX)!
3. BURST sz=31 (60 instances = 1,860 CCX, @104821681..104838680) & BURST sz=69 (72 instances = 4,968 CCX, @84255438..84262301):
   - Dump exact truth table / Boolean function of the 16-CCX tail of sz=31 (60x!) and 12-CCX tail of sz=69 (72x!)
   - Check if sz=31's 16-CCX tail is a 6-bit function computable in <= 12-15 CCX (-60..-240 T/shot!!)!
4. BURST sz=50 (26 instances = 1,300 CCX, @115427474..115429021):
   - Inspect exact 49+1 structure (5x9 + 3 + 1 + 1 = 50 CCX)!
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
TMP = Path("/tmp/w3_strike_g")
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

WINS = {
    "b69_0":  (84255300,  84262400),
    "b282_0": (97859800,  97898200),
    "b31_0":  (104821500, 104838750),
    "b114_0": (109361600, 109430600),
    "b183_1": (113250600, 113331650),
    "b50_0":  (115427300, 115429100),
}
captured = {k: [] for k in WINS}
with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if L < 84255300: continue
        if L > 115429100: break
        for k, (lo, hi) in WINS.items():
            if lo <= L < hi:
                captured[k].append((L, raw.rstrip()))
kmx_3fb.unlink()
log("Captured all 6 target windows!")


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


def gf2_rank(vecs):
    return len(rref_vecs(vecs))


report = {}

# 1. Inspect b114_0 (@109361600..109430600) — WHY did sub#0 have n=99, rkL=13, rkR=13?!
log("=== 1. BURST sz=114 (@109361600..109430600) FULL OP ANATOMY ===")
b114 = captured["b114_0"]
op_h = collections.Counter(s.split()[0] for _, s in b114)
if_h = collections.Counter(s.split()[0] for _, s in b114 if " if " in s)
log(f"  total lines={len(b114)}, ops={dict(op_h)}, inline_if={dict(if_h)}")
# Check depth & non-CX ops around first 25 CCXs!
d = 0
ccx_seen = 0
for L, s in b114:
    op = s.split()[0]
    if op == "PUSH_CONDITION": d += 1
    elif op == "POP_CONDITION": d -= 1
    if op in ("CCX", "CCZ", "HMR", "SWAP", "PUSH_CONDITION", "POP_CONDITION") and ccx_seen < 20:
        log(f"    {L} (d={d}): {s}")
        if op == "CCX": ccx_seen += 1
report["b114_0"] = {"ops": dict(op_h), "inline_if": dict(if_h)}

# 2. Dissect b282_0 (@97859800..97898200) and b183_1 (@113250600..113331650)!
def analyze_pure_bilinear(name, lines):
    # Extract ALL ops in the main pure CCX region (between first CCX and last CCX!)
    ccx_pos = [i for i, (_, s) in enumerate(lines) if s.startswith("CCX ")]
    seg = lines[ccx_pos[0]:ccx_pos[-1] + 1]
    # Also walk backwards from ccx_pos[0] across pure CX/X/SWAP (up to HMR/PUSH/POP/CZ/CCZ)
    lo = ccx_pos[0]
    while lo > 0:
        op = lines[lo - 1][1].split()[0]
        if op not in ("CX", "X", "SWAP") or "if" in lines[lo - 1][1]: break
        lo -= 1
    # Walk forward from ccx_pos[-1] across pure CX/X/SWAP
    hi = ccx_pos[-1] + 1
    while hi < len(lines):
        op = lines[hi][1].split()[0]
        if op not in ("CX", "X", "SWAP") or "if" in lines[hi][1]: break
        hi += 1
    seg = lines[lo:hi]
    op_h = collections.Counter(s.split()[0] for _, s in seg)
    log(f"=== 2. {name} [@{seg[0][0]}..{seg[-1][0]}] ops={dict(op_h)} ===")
    # Check if there are ANY PUSH_CONDITION / POP_CONDITION / HMR / inline-if inside seg!
    if op_h["PUSH_CONDITION"] or op_h["HMR"]:
        log(f"  WARNING: non-pure ops inside {name}: PUSH={op_h['PUSH_CONDITION']}, HMR={op_h['HMR']}")
        return {"ops": dict(op_h), "pure": False}
    lin, nl, Ls, Rs = {}, {}, [], []
    deps = 0
    for L, s in seg:
        p = s.split(); op = p[0]
        if op == "SWAP":
            a, b = int(p[1][1:]), int(p[2][1:])
            lin[a], lin[b] = lin.get(b, 1<<b), lin.get(a, 1<<a)
            nl[a], nl[b] = nl.get(b, 0), nl.get(a, 0)
        elif op == "CX":
            c, t = int(p[1][1:]), int(p[2][1:])
            lin[t] = lin.get(t, 1<<t) ^ lin.get(c, 1<<c)
            nl[t] = nl.get(t, 0) ^ nl.get(c, 0)
        elif op == "CCX":
            a, b, t = int(p[1][1:]), int(p[2][1:]), int(p[3][1:])
            if nl.get(a, 0) or nl.get(b, 0): deps += 1
            Ls.append(lin.get(a, 1<<a)); Rs.append(lin.get(b, 1<<b))
            nl[t] = nl.get(t, 0) ^ (1 << (len(Ls) - 1))
    bL, bR = rref_vecs(Ls), rref_vecs(Rs)
    out_qs = sorted(q for q, m in nl.items() if m)
    # Check how each 12-bit block of outputs (or individual output qubit!) decomposes in terms of L and R!
    # For each output qubit q, compute its exact bilinear matrix M_q (dim rkL x rkR) and its rank!
    pivL = [v.bit_length() - 1 for v in bL]
    pivR = [v.bit_length() - 1 for v in bR]
    def enc(v, bs, ps):
        c = 0; x = v
        for i, (bv, p) in enumerate(zip(bs, ps)):
            if (x >> p) & 1: x ^= bv; c |= (1 << i)
        assert x == 0; return c
    Lc = [enc(v, bL, pivL) for v in Ls]
    Rc = [enc(v, bR, pivR) for v in Rs]
    # Also check Lc/Rc chunking at natural boundaries (e.g. 99, 84, 42) AND per-output-qubit L-support/R-support!
    out_ranks = []
    out_l_dims = []
    out_r_dims = []
    for q in out_qs:
        m = nl[q]
        # Build rkL rows of rkR-bit ints!
        rows = [0] * len(bL)
        r_acc = [0] * len(bR)
        t = m
        while t:
            low = t & -t; idx = low.bit_length() - 1; t ^= low
            lv, rv = Lc[idx], Rc[idx]
            x = lv
            while x:
                lx = x & -x; i = lx.bit_length() - 1; x ^= lx
                rows[i] ^= rv
            x = rv
            while x:
                rx = x & -x; j = rx.bit_length() - 1; x ^= rx
                r_acc[j] ^= lv
        out_ranks.append(gf2_rank(rows))
        out_l_dims.append(sum(1 for r in rows if r))
        out_r_dims.append(sum(1 for r in r_acc if r))
    log(f"  n={len(Ls)}, deps={deps}, rkL={len(bL)}, rkR={len(bR)}, n_out={len(out_qs)}")
    log(f"  per-output bilinear matrix rank hist: {collections.Counter(out_ranks).most_common(15)}")
    # Check consecutive slices of size 42, 84, 99 or greedy maximal low-dim slices!
    # Look at cumulative rank of L and R as we sweep t = 0..n-1 (to see exact sub-block boundaries!)
    cumL, cumR, curL, curR = [], [], {}, {}
    jumps = []
    prev_r = (0, 0)
    for t in range(len(Ls)):
        for v, bd in ((Ls[t], curL), (Rs[t], curR)):
            x = v
            while x:
                p = x.bit_length() - 1
                if p in bd: x ^= bd[p]
                else: bd[p] = x; break
        if (len(curL), len(curR)) != prev_r:
            jumps.append((t, len(curL), len(curR)))
            prev_r = (len(curL), len(curR))
    log(f"  (t, cum_rkL, cum_rkR) jumps (first 25): {jumps[:25]}")
    # Check which physical qubits appear in L_qs and R_qs!
    l_qs = sorted(q for q in range(900) if any((v >> q) & 1 for v in bL))
    r_qs = sorted(q for q in range(900) if any((v >> q) & 1 for v in bR))
    log(f"  |l_qs|={len(l_qs)}, |r_qs|={len(r_qs)}, |l_qs & r_qs|={len(set(l_qs) & set(r_qs))}, |out_qs & (l|r)|={len(set(out_qs) & (set(l_qs)|set(r_qs)))}")
    # Check slices if n == 282: test (99, 99, 84), (84, 99, 99), (99, 84, 99), (42*k...)
    if len(Ls) == 282:
        for split in [(0, 99, 198, 282), (0, 84, 183, 282), (0, 99, 183, 282), (0, 42, 84, 183, 282), (0, 99, 141, 183, 282), (0, 198, 240, 282)]:
            info = []
            for a, b in zip(split, split[1:]):
                sL = rref_vecs(Ls[a:b]); sR = rref_vecs(Rs[a:b])
                mask = ((1 << (b - a)) - 1) << a
                sO = sum(1 for q, m in nl.items() if m & mask)
                info.append((b - a, len(sL), len(sR), sO))
            log(f"    split {split}: {info}")
        # Check the exact L/R subspaces of the 3 blocks (0..99, 99..198, 198..282) AND (0..84, 84..183, 183..282)!
        for name_sp, rngs in [("99-99-84", [(0,99),(99,198),(198,282)]), ("84-99-99", [(0,84),(84,183),(183,282)]), ("99-84-99", [(0,99),(99,183),(183,282)])]:
            Ls_b = [rref_vecs(Ls[a:b]) for a, b in rngs]
            Rs_b = [rref_vecs(Rs[a:b]) for a, b in rngs]
            inter = []
            for i in range(3):
                for j in range(i+1, 3):
                    il = len(Ls_b[i])+len(Ls_b[j])-len(rref_vecs(list(Ls_b[i])+list(Ls_b[j])))
                    ir = len(Rs_b[i])+len(Rs_b[j])-len(rref_vecs(list(Rs_b[i])+list(Rs_b[j])))
                    inter.append(((i,j), (len(Ls_b[i]),len(Rs_b[i])), (len(Ls_b[j]),len(Rs_b[j])), (il,ir)))
            log(f"    {name_sp} pairwise inter: {inter}")
    return {"ops": dict(op_h), "n": len(Ls), "deps": deps, "rkL": len(bL), "rkR": len(bR), "n_out": len(out_qs), "out_rank_hist": dict(collections.Counter(out_ranks))}

report["b282_0"] = analyze_pure_bilinear("b282_0", captured["b282_0"])
report["b183_1"] = analyze_pure_bilinear("b183_1", captured["b183_1"])

# 3. Inspect b31_0 (60 instances!) and b69_0 (72 instances!) tail truth tables!
def inspect_small_tail(name, lines):
    # Print ALL non-CX ops of the entire window!
    op_h = collections.Counter(s.split()[0] for _, s in lines)
    log(f"=== 3. {name} ops={dict(op_h)} ===")
    # Split by CCX depth after the first big sublayer (15 CCX for b31, 42+15 CCX for b69)!
    non_cx = [(L, s) for L, s in lines if not s.startswith("CX ")]
    log(f"  non-CX lines ({len(non_cx)}):")
    for L, s in non_cx[:90]:
        log(f"    {L}: {s}")
    return {"ops": dict(op_h), "non_cx_count": len(non_cx)}

report["b31_0"] = inspect_small_tail("b31_0", captured["b31_0"])
report["b69_0"] = inspect_small_tail("b69_0", captured["b69_0"])
report["b50_0"] = inspect_small_tail("b50_0", captured["b50_0"])

(WORK / "wave3_strike_g_report.json").write_text(json.dumps(report, indent=2))
log("ALL DONE!")
