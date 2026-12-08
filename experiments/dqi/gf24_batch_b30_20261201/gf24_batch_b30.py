"""Audit TWO concrete immediately-actionable patch opportunities on 3fb3bafb:
1. GF(2^24) shared-scalar chains (89.9M..91.7M & 117.6M..122.7M) AND back-to-back 99+99 pairs
   (e.g. r9+r10 at 90200173..90208285, 22+ occurrences!):
   - Extract exact algebraic bilinear maps of r1, r2, r3, r4, r5..r10 in [89.9M..90.21M] to check:
     (a) Are the 7 iterations in [89.92M..90.89M] (and reverse [117.67M..122.71M]) independent & simultaneously
         live so R_{24}(7) = 11 * 60 = 660 (vs 693, -33 CCX per 7-word group) applies cleanly?
     (b) What exact bilinear map do back-to-back pairs like r9+r10 (99+99 CCX, 91 ops apart, shared R!)
         compute? Is it a J_B-style (173 T) or D16-style (165 T) pair?
     (c) What are the `small_CCX: 172` + `c_CCZ: 14` inside each iteration? Are they 340-T closings
         where closing317 (-23 T/call x 14+ calls = -322 T/shot!) applies?!
2. Exact B30 (819 T) & B18/B23/B32 (423/423/421 T) clean-ancilla count & 168-qubit W18_19_20 check:
   - Measure exact number of provably-|0> clean ancillas at entry of B18, B23, B30, B32 (using 32 live shots k=18..35!).
   - Inspect exact 24-bit GF(2^24) recurrence equations of B30 layers 0..4 (verify exact A_k = H_{k-1} A_{k-1} + A_{k-2})
     and check if ANY subset of the 168 W18_19_20 qubits at B30_entry already equals A_2 or A_3!
3. Check Konrad's classical selector prefix [0 .. 82,302,070) in 3fb3bafb to verify exact structure for
   stacking K=16 anchors (+4.1 T/shot free win!).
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
TMP = Path("/tmp/gf24_b30")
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
spec = dqi_ver.ProblemSpecDQI.benchmark_instance(num_shots=32)
syndrome_qubits, mbuc_bits, ancilla_qubits = dqi_ver.validate_registers(circ, spec)
syndrome_array, mbuc_array = km.array(syndrome_qubits), km.array(mbuc_bits)
circ.to_file(str(kmx_3fb), format="kmx")
del circ
gc.collect()
log(f"Wrote 3fb3bafb.kmx (Q={NQ}, B={NB})")

# ==============================================================================
# PART 1: INSPECT ONE COMPLETE ITERATION [90,043,500 .. 90,208,600] (r5..r10)
#         + EXACT OPERAND/TARGET WIRES OF r9 & r10 + small_CCX 172 BREAKDOWN!
# ==============================================================================
iter_lines = []
b30_lines = []
with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if 90043500 <= L <= 90208700:
            iter_lines.append((L, raw.strip()))
        elif 122458050 <= L <= 122510200:
            b30_lines.append((L, raw.strip()))

log(f"Captured iter_lines={len(iter_lines)}, b30_lines={len(b30_lines)}")

# Break iter_lines [90043500 .. 90208700] into ALL sub-blocks of CCX/CCZ separated by HMR/R/cond!
blocks = []
cur_ops = collections.Counter()
cur_s = -1
cur_e = -1
cur_t = 0
cur_d = 0
for L, s in iter_lines:
    p = s.split()
    if not p: continue
    op = p[0]
    if op == "PUSH_CONDITION": cur_d += 1
    elif op == "POP_CONDITION": cur_d = max(0, cur_d - 1)
    if op in ("CCX", "CCZ", "CSWAP"):
        if cur_t == 0: cur_s = L
        cur_e = L
        cur_t += 1
        cur_ops[(op, cur_d, len(p) >= 2 and p[-2] == "if")] += 1
    elif op in ("HMR", "R") and cur_t > 0:
        blocks.append({"s": cur_s, "e": cur_e, "T": cur_t, "ops": {str(k): v for k, v in cur_ops.items()}})
        cur_ops = collections.Counter(); cur_t = 0
if cur_t > 0:
    blocks.append({"s": cur_s, "e": cur_e, "T": cur_t, "ops": {str(k): v for k, v in cur_ops.items()}})

log(f"Iteration r5..r10 [90.043M..90.208M] has {len(blocks)} T-blocks (total T={sum(b['T'] for b in blocks)}):")
for b in blocks:
    log(" ", b)

# Check exact bilinear structure of r9 [90200173..90204181] + r10 [90204272..90208285]!
def gf2_basis(vals):
    piv = {}
    for v in vals:
        x = v
        while x:
            p = x.bit_length() - 1
            if p not in piv: piv[p] = x; break
            x ^= piv[p]
    return piv

st = [1 << q for q in range(NQ)]
r9_L, r9_R, r10_L, r10_R = [], [], [], []
r9_O_wires, r10_O_wires = set(), set()
gap910 = []
nl_id = 0
for L, s in iter_lines:
    if L < 90200000: continue
    if 90204181 < L < 90204272:
        gap910.append((L, s))
    p = s.split()
    if not p: continue
    op = p[0]
    if op == "CX" and (len(p) < 4 or p[-2] != "if"):
        st[int(p[2][1:])] ^= st[int(p[1][1:])]
    elif op == "SWAP" and (len(p) < 4 or p[-2] != "if"):
        a, b = int(p[1][1:]), int(p[2][1:])
        st[a], st[b] = st[b], st[a]
    elif op in ("HMR", "R"):
        st[int(p[1][1:])] = 0
    elif op == "CCX":
        a, b, c = int(p[1][1:]), int(p[2][1:]), int(p[3][1:])
        if 90200173 <= L <= 90204181:
            r9_L.append(st[a]); r9_R.append(st[b]); r9_O_wires.add(c)
        elif 90204272 <= L <= 90208285:
            r10_L.append(st[a]); r10_R.append(st[b]); r10_O_wires.add(c)
        nl_id += 1
        st[c] ^= 1 << (NQ + nl_id)

def udim(a, b):
    p = gf2_basis(a)
    for x in b:
        v = x
        while v:
            pb = v.bit_length() - 1
            if pb not in p: p[pb] = v; break
            v ^= p[pb]
    return len(p)

r910_info = {
    "r9_n": len(r9_L), "r10_n": len(r10_L),
    "r9_rkL": len(gf2_basis(r9_L)), "r9_rkR": len(gf2_basis(r9_R)),
    "r10_rkL": len(gf2_basis(r10_L)), "r10_rkR": len(gf2_basis(r10_R)),
    "union_L": udim(r9_L, r10_L), "union_R": udim(r9_R, r10_R),
    "union_L9_R10": udim(r9_L, r10_R), "union_R9_L10": udim(r9_R, r10_L),
    "r10_L_uses_r9_nl": sum(1 for v in r10_L if (v >> NQ) != 0),
    "r10_R_uses_r9_nl": sum(1 for v in r10_R if (v >> NQ) != 0),
    "gap910_len": len(gap910), "gap910_ops": dict(collections.Counter(s.split()[0] for _, s in gap910)),
    "gap910_sample": gap910[:30],
}
log("r9+r10 info:", {k: v for k, v in r910_info.items() if k != "gap910_sample"})

# ==============================================================================
# PART 2: CHECK ALL 6 GROUPS OF 7 GF(2^24) ROUNDS FOR SIMULTANEOUS LIVENESS!
#         In [89.92M..90.89M], check if the 7 R operands of r1,r5,r11,r17,r23,r29,r35
#         are ALREADY LIVE at 89,928,084 (zero dependency on intermediate rounds!).
# ==============================================================================
# Look back at poly_chain_gf24_report: r1,r5,r11,r17,r23,r29,r35 all had L<-{} and R<-{self:99}!
# That means the FIRST 99-CCX chunk of EACH of those 7 rounds had L<-{} AND R<-{}!!
# Wait: confirm whether the 7 inputs of the first 99-CCX chunk of r1,r5,r11,r17,r23,r29,r35 are
# DISJOINT 24-bit words AND NEVER MODIFIED before their respective round!
starts_7 = [89928084, 90043620, 90208694, 90380682, 90546298, 90713110, 90882932]
# Also check the 3 reverse groups of 7 starting at 117679377, 117716920, 117753991!
rev_starts_7 = [117679377, 117932723, 118182711, 118430912, 118681134, 118932879, 122634059]

# Track exact state from 89,928,000 to 90,892,000 (just 964k lines = 0.5 sec!)
st7 = [1 << q for q in range(NQ)]
ch0_L, ch0_R, ch1_L, ch1_R = [], [], [], []
s7_set = set(starts_7)
cur_round_idx = -1
cur_ccx_in_r = 0
nl7 = 0
with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if L < 89928000: continue
        if L > 90892000: break
        if L in s7_set:
            cur_round_idx = starts_7.index(L)
            cur_ccx_in_r = 0
            ch0_L.append([]); ch0_R.append([]); ch1_L.append([]); ch1_R.append([])
        p = raw.split()
        if not p: continue
        op = p[0]
        has_if = (len(p) >= 2 and p[-2] == "if")
        if not has_if:
            if op == "CX": st7[int(p[2][1:])] ^= st7[int(p[1][1:])]
            elif op == "SWAP":
                a, b = int(p[1][1:]), int(p[2][1:])
                st7[a], st7[b] = st7[b], st7[a]
            elif op in ("HMR", "R"): st7[int(p[1][1:])] = 0
            elif op == "CCX":
                a, b, c = int(p[1][1:]), int(p[2][1:]), int(p[3][1:])
                if cur_round_idx >= 0 and cur_ccx_in_r < 198:
                    if cur_ccx_in_r < 99:
                        ch0_L[-1].append(st7[a]); ch0_R[-1].append(st7[b])
                    else:
                        ch1_L[-1].append(st7[a]); ch1_R[-1].append(st7[b])
                    cur_ccx_in_r += 1
                    if cur_ccx_in_r == 198:
                        cur_round_idx = -1
                nl7 += 1
                st7[c] ^= 1 << (NQ + nl7)
        else:
            if op == "CCX":
                nl7 += 1; st7[int(p[3][1:])] ^= 1 << (NQ + nl7)

g7_check = []
all_ch0_L = []
all_ch0_R = []
for i in range(len(ch0_L)):
    l_nl = sum(1 for v in ch0_L[i] if (v >> NQ) != 0)
    r_nl = sum(1 for v in ch0_R[i] if (v >> NQ) != 0)
    all_ch0_L.extend(ch0_L[i])
    all_ch0_R.extend(ch0_R[i])
    g7_check.append({"iter": i, "start": starts_7[i], "ch0_L_uses_nl": l_nl, "ch0_R_uses_nl": r_nl,
                     "ch0_rkL": len(gf2_basis(ch0_L[i])), "ch0_rkR": len(gf2_basis(ch0_R[i]))})
g7_summary = {
    "iters": g7_check,
    "combined_ch0_rkL": len(gf2_basis(all_ch0_L)),
    "combined_ch0_rkR": len(gf2_basis(all_ch0_R)),
}
log("7-iter GF(2^24) independence check:", g7_summary)

# ==============================================================================
# PART 3: EXACT LIVE CLEAN ANCILLA COUNT AT B18, B23, B30, B32 + B30 RECURRENCE!
# ==============================================================================
# Simulate 36 shots (2 shots at each weight k=18..35) up to B18, B23, B30, B32 entry!
tables = dqi_ver.FieldTables(km.GF2Field(spec.degree))
rng = np.random.default_rng(777)
N_SH = 36
weights = np.array([18 + (i // 2) for i in range(N_SH)], dtype=np.int64)
max_val = (1 << spec.degree) - 1
mbuc = rng.integers(0, max_val, size=(N_SH, spec.m), endpoint=True, dtype=np.int64)
syns = np.zeros((N_SH, spec.n), dtype=np.int64)
rows = np.arange(1, spec.n + 1, dtype=np.int64)[:, None]
for sh in range(N_SH):
    k = int(weights[sh])
    pos = rng.choice(spec.m, size=k, replace=False)
    vals = rng.integers(1, max_val, size=k, endpoint=True, dtype=np.int64)
    exps = (tables.log[vals][None, :] + rows * pos[None, :]) % tables.order
    syns[sh] = np.bitwise_xor.reduce(tables.antilog[exps], axis=1)

# Depth-0 cuts right before B18, B23, B30, B32!
b_targets = [("B18", 115980230), ("B23", 117323915), ("B30", 122458090), ("B32", 123233350)]
b_cuts = {}
depth = 0
hdr_lines = []
with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if L < 5000 and raw.startswith(("QUBIT", "BIT", "REGISTER", "#")):
            hdr_lines.append(raw)
        p = raw.split()
        if p:
            if p[0] == "PUSH_CONDITION": depth += 1
            elif p[0] == "POP_CONDITION" and depth > 0: depth -= 1
        if depth == 0:
            for name, tgt in b_targets:
                if name not in b_cuts and L >= tgt:
                    b_cuts[name] = L
log("B-block depth-0 cuts:", b_cuts, "hdr_lines:", len(hdr_lines))

# Capture exact header lines properly (all lines before first op!)
VALID_OPS = {"BIT_STORE0", "BIT_STORE1", "BIT_INVERT", "X", "Z", "H", "S", "CX", "CZ", "CCX", "CCZ", "SWAP", "R", "HMR", "PUSH_CONDITION", "POP_CONDITION"}
hdr_lines = []
with open(kmx_3fb) as f:
    for raw in f:
        s = raw.strip()
        if s and s.split()[0] in VALID_OPS:
            break
        hdr_lines.append(raw)
log(f"Exact KMX header lines: {len(hdr_lines)}")

ordered_b = sorted([(b_cuts[n], n) for n, _ in b_targets])
cpaths = []
ci = 0
of = open(TMP / "bchunk_0.kmx", "w")
cpaths.append(TMP / "bchunk_0.kmx")
with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if ci < len(ordered_b) and L == ordered_b[ci][0]:
            of.close()
            ci += 1
            if ci >= len(ordered_b): break
            of = open(TMP / f"bchunk_{ci}.kmx", "w")
            of.writelines(hdr_lines)
            cpaths.append(TMP / f"bchunk_{ci}.kmx")
        of.write(raw)
of.close()

sim = km.Simulator(batch_size=N_SH, counting_operations=False, seed=11)
sim.write_across_shots(syndrome_array, dqi_ver.to_bits(syns, spec.degree))
sim.write_across_shots(mbuc_array, dqi_ver.to_bits(mbuc, spec.degree))
all_q_arr = km.array([km.q(i) for i in range(NQ)])

b_clean_info = {}
for idx, cp in enumerate(cpaths):
    cc = km.Circuit.from_file(str(cp), format="kmx")
    sim.do(cc)
    del cc; gc.collect()
    q_snap = sim.read_across_shots(all_q_arr).copy()  # (900, 36)
    bname = ordered_b[idx][1]
    always_zero = [q for q in range(NQ) if not q_snap[q].any()]
    always_one = [q for q in range(NQ) if q_snap[q].all()]
    # Check weight-constant qubits (constant across both shots at every weight!)
    w_const = []
    for q in range(NQ):
        if q in always_zero or q in always_one: continue
        # Check if q_snap[q, 2*j] == q_snap[q, 2*j+1] for all j=0..17!
        if all(q_snap[q, 2*j] == q_snap[q, 2*j+1] for j in range(18)):
            pat = [18 + j for j in range(18) if q_snap[q, 2*j]]
            w_const.append({"q": q, "one_on": pat})
    b_clean_info[bname] = {
        "cut": b_cuts[bname],
        "n_always_zero": len(always_zero),
        "always_zero": always_zero,
        "always_one": always_one,
        "weight_deterministic_qubits": w_const,
    }
    log(f"{bname} entry: always_zero={len(always_zero)}, always_one={len(always_one)}, w_det={w_const}")

# Also check how many ops are in Konrad's classical prefix [0 .. 82,302,070) & where selector ends!
out = {
    "iter_r5_r10_blocks": blocks,
    "r910_pair": r910_info,
    "gf24_7iter_independence": g7_summary,
    "b_entry_clean_ancillas": b_clean_info,
}
(WORK / "gf24_batch_b30_report.json").write_text(json.dumps(out, indent=2))
log("ALL DONE! Wrote gf24_batch_b30_report.json")
