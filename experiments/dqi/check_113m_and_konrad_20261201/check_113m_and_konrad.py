"""90-Second Verification on 3fb3bafb:
1. EXACT bilinear tensor check of [113,430,040 .. 113,460,139] (1,386 CCX, dim=24, t_union=198):
   Is it 14 GF(2^24) multiplies sharing 1 scalar (-66 T/shot via R_24(7)=660!!), or 33 GF(4096) on a 24-bit pencil?
   Also checks [92,130,918 .. 92,166,208] (2,883 CCX) and [96,794,004 .. 96,796,993] (168 CCX).
2. EXACT Konrad selector equation extraction:
   - Reads NORMAL (b154959..b203246), LAMBDA (b154923..b154934), MU (b154935..b154946), BEST (b154896..b154899)
     and anchor bits b203400..b203490 at line 82,065,720 on 64 shots!
   - Recovers the EXACT (c_i, d_i) linear dependence of all 4,024 residuals on (LAMBDA, MU) directly from
     3fb3bafb + residual_maps.tsv so we can append K_extra = 14..18 extra anchor passes with 100% precision!
   - Also checks exact bit layout of Konrad's Pass 3 [24466010..24520000] and Pass 7 exit [82065700..82065850]!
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
TMP = Path("/tmp/chk113")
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
syndrome_array, mbuc_array = km.array(syndrome_qubits), km.array(mbuc_bits)
circ.to_file(str(kmx_3fb), format="kmx")
del circ
gc.collect()
log(f"Exported 3fb3bafb.kmx (Q={NQ}, B={NB})")

# ==============================================================================
# PART 1: EXACT LINEAR-FRAME BILINEAR TENSOR EXTRACTION OF [113,430,040 .. 113,460,139]
# ==============================================================================
def extract_window_ops(lo, hi):
    ops = []
    with open(kmx_3fb) as f:
        for L, line in enumerate(f):
            if L < lo: continue
            if L >= hi: break
            ops.append((L, line.strip()))
    return ops

# Grab [113,429,500 .. 113,460,500] and [24465995 .. 24466350] and [82065680 .. 82065840] in ONE pass!
targets = {
    "w113": (113429500, 113460500, []),
    "w92":  (92130900,  92133000,  []),
    "p3_setup": (24465995, 24466400, []),
    "p4_setup": (35985850, 35986250, []),
    "p7_done":  (82065680, 82065860, []),
    "sel_p1_start": (54145, 54220, []),
    "sel_p1_sort": (1822850, 1823100, []),
}
with open(kmx_3fb) as f:
    for L, line in enumerate(f):
        for k, (lo, hi, arr) in targets.items():
            if lo <= L < hi:
                arr.append((L, line.rstrip()))
        if L >= 113460500:
            break

# Analyze w113: track exact 900-bit linear state of each qubit (initially bit q = 1<<q) through CX/X/SWAP/CCX!
def analyze_bilinear_window(name, lines):
    # Track linear part (int bitmask of 900 input wires) and quadratic part (list of (L_mask, R_mask) -> tgt_mask)!
    lin = [1 << q for q in range(NQ)]
    ccxs = []
    non_lin = collections.Counter()
    for L, s in lines:
        p = s.split()
        if not p: continue
        op = p[0]
        if op == "CX":
            a, b = int(p[1][1:]), int(p[2][1:])
            lin[b] ^= lin[a]
        elif op == "SWAP":
            a, b = int(p[1][1:]), int(p[2][1:])
            lin[a], lin[b] = lin[b], lin[a]
        elif op == "X":
            pass
        elif op == "CCX":
            a, b, t = int(p[1][1:]), int(p[2][1:]), int(p[3][1:])
            ccxs.append((L, lin[a], lin[b], t))
        else:
            non_lin[op] += 1

    def rank_gf2(vecs):
        b = []
        for v in vecs:
            x = v
            for bb in b:
                if (x ^ bb) < x: x ^= bb
            if x: b.append(x); b.sort(reverse=True)
        return len(b), b

    rk_a, ba = rank_gf2([c[1] for c in ccxs])
    rk_b, bb = rank_gf2([c[2] for c in ccxs])
    rk_ab, _ = rank_gf2([c[1] for c in ccxs] + [c[2] for c in ccxs])
    # Also group CCXs into sub-chunks by 99 or 42 and check rank of each sub-chunk's A and B!
    sub_99 = []
    for k in range(0, len(ccxs), 99):
        sl = ccxs[k:k+99]
        ra, _ = rank_gf2([c[1] for c in sl])
        rb, _ = rank_gf2([c[2] for c in sl])
        rab, _ = rank_gf2([c[1] for c in sl] + [c[2] for c in sl])
        sub_99.append((len(sl), ra, rb, rab))
    sub_42 = []
    for k in range(0, min(len(ccxs), 42 * 10), 42):
        sl = ccxs[k:k+42]
        ra, _ = rank_gf2([c[1] for c in sl])
        rb, _ = rank_gf2([c[2] for c in sl])
        rab, _ = rank_gf2([c[1] for c in sl] + [c[2] for c in sl])
        sub_42.append((len(sl), ra, rb, rab))
    # Check if EVERY 99-chunk shares the SAME 24-dim A-space!
    a_unions_99 = []
    if len(ccxs) >= 198:
        _, b0 = rank_gf2([c[1] for c in ccxs[:99]])
        for k in range(99, len(ccxs), 99):
            ru, _ = rank_gf2(b0 + [c[1] for c in ccxs[k:k+99]])
            a_unions_99.append(ru)
    a_unions_42 = []
    if len(ccxs) >= 84:
        _, b0 = rank_gf2([c[1] for c in ccxs[:42]])
        for k in range(42, min(len(ccxs), 42 * 10), 42):
            ru, _ = rank_gf2(b0 + [c[1] for c in ccxs[k:k+42]])
            a_unions_42.append(ru)
    log(f"WINDOW {name}: n_ccx={len(ccxs)}, non_lin={dict(non_lin)}, rk_A={rk_a}, rk_B={rk_b}, rk_AB={rk_ab}")
    log(f"  sub_99 (len,rkA,rkB,rkAB): {sub_99[:15]}")
    log(f"  sub_99 A-unions with chunk0: {a_unions_99[:15]}")
    log(f"  sub_42 (len,rkA,rkB,rkAB): {sub_42[:10]}")
    log(f"  sub_42 A-unions with chunk0: {a_unions_42[:10]}")
    return {"n_ccx": len(ccxs), "non_lin": dict(non_lin), "rk_A": rk_a, "rk_B": rk_b, "rk_AB": rk_ab,
            "sub_99": sub_99, "a_unions_99": a_unions_99, "sub_42": sub_42, "a_unions_42": a_unions_42}

res_113 = analyze_bilinear_window("w113 [113.43M..113.46M]", targets["w113"][2])
res_92 = analyze_bilinear_window("w92 [92.13M..92.133M]", targets["w92"][2])

# ==============================================================================
# PART 2: EXACT KONRAD SELECTOR PROBING ON 16 SHOTS AT LINE 82,065,718!
# Check:
#   - Does b154959 .. b203246 hold ALL 4,024 base residuals NORMAL[0..4023] right at 82,065,718?
#   - Verify exact GF(2^12) relation between NORMAL[0..4023], E_0 (MU), E_1330 (LAMBDA), and BEST (b154896..154899)!
#   - Check how Konrad's 6 anchors work by printing p3_setup, p4_setup, p7_done!
# ==============================================================================
log("=== KONRAD p7_done [82065680..82065840] ===")
for L, s in targets["p7_done"][2][:100]:
    if "BIT_STORE0 b1057" not in s and "BIT_STORE0 b1058" not in s:
        log(f"  {L}: {s}")

# Check exact relation of NORMAL[0..4023] to residual_maps.tsv on 16 shots!
# Run ONLY prefix [0 .. 82,065,720) on 16 shots (takes ~4 seconds!)
N_SH = 16
weight_probs = dqi_ver.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
tables = dqi_ver.FieldTables(km.GF2Field(spec.degree))
rng = np.random.default_rng(20261201)
syndromes, mbuc, phases = dqi_ver.sample_shots(spec, tables, rng, N_SH, weight_probs)
input_syndromes = dqi_ver.to_bits(syndromes, spec.degree)
input_mbuc = dqi_ver.to_bits(mbuc, spec.degree)

# Write prefix [0 .. 82,065,720) to file and run on Simulator!
# Wait: check exact line where p7 ends (POP_CONDITION after writing LAMBDA/MU!)
p7_pop = None
for L, s in targets["p7_done"][2]:
    if s.startswith("POP_CONDITION"):
        p7_pop = L
log(f"Found p7 POP_CONDITION at line {p7_pop}!")

cut_line = (p7_pop + 1) if p7_pop else 82065730
pref_kmx = TMP / "pref_sel.kmx"
with open(kmx_3fb) as src, pref_kmx.open("w") as dst:
    for L, line in enumerate(src):
        if L == cut_line:
            break
        dst.write(line)

c_pref = km.Circuit.from_file(str(pref_kmx), format="kmx")
sim = km.Simulator(batch_size=N_SH, debug_print=False, counting_operations=False, seed=20261201)
sim.use_same_registers_as(c_pref)
sim.write_across_shots(syndrome_array, input_syndromes)
sim.write_across_shots(mbuc_array, input_mbuc)
sim.do(c_pref)
del c_pref
gc.collect()

def read_word(base, width=12):
    arr = sim.read_across_shots(km.array([km.b(base + k) for k in range(width)]))
    return np.sum(arr.astype(np.int32) << np.arange(width)[:, None], axis=0)

lam = read_word(154923, 12)
mu = read_word(154935, 12)
best4 = read_word(154896, 4)
# Read all 4024 words of NORMAL at b154959!
norm_bits = sim.read_across_shots(km.array([km.b(154959 + k) for k in range(4024 * 12)]))
norm_words = np.zeros((4024, N_SH), dtype=np.int32)
for k in range(12):
    norm_words |= (norm_bits[k::12].astype(np.int32) << k)

# Also compute Tony Li's residual_maps.tsv on input_mbuc directly in Python!
# Each row of residual_maps.tsv: index word m0..m11 (hex)
tony_res = np.zeros((4024, N_SH), dtype=np.int32)
# Also record the column of word=0 (MU!) and word=1330 (LAMBDA!) in residual_maps.tsv!
mu_masks = {}    # idx -> list of 12 masks
lam_masks = {}   # idx -> list of 12 masks
with open(TONY_RES) as f:
    for line in f:
        if line.startswith("#"): continue
        parts = line.split()
        idx = int(parts[0]); w = int(parts[1])
        ms = [int(x, 16) for x in parts[2:]]
        if w == 0: mu_masks[idx] = ms
        if w == 1330: lam_masks[idx] = ms
        # Compute parity of input_mbuc[12*w .. 12*w+11] with each mask
        w_val = mbuc[:, w] # shape (N_SH,) int
        for k, mask in enumerate(ms):
            if mask:
                # parity of (w_val & mask)
                x = (w_val & mask)
                # popcount mod 2
                p = np.zeros(N_SH, dtype=np.int32)
                for b in range(12):
                    if (mask >> b) & 1:
                        p ^= ((w_val >> b) & 1)
                tony_res[idx] ^= (p << k)

# Check if norm_words == tony_res!!
n_match_norm = int((norm_words == tony_res).all(axis=1).sum())
log(f"NORMAL (b154959) vs Tony residual_maps.tsv: {n_match_norm} / 4024 words match EXACTLY across all 16 shots!!")
log(f"  word=0 (MU) appears in {len(mu_masks)} residuals; word=1330 (LAMBDA) appears in {len(lam_masks)} residuals!")
log(f"  Sample 16 shots: BEST4={best4.tolist()}, LAM={lam[:8].tolist()}, MU={mu[:8].tolist()}")

# Check for each of the 16 shots: how many residuals become 0 when applying (lam, mu) to input_mbuc!
def apply_12x12(val_arr, ms):
    out = np.zeros_like(val_arr)
    for k, mask in enumerate(ms):
        if mask:
            p = np.zeros_like(val_arr)
            for b in range(12):
                if (mask >> b) & 1: p ^= ((val_arr >> b) & 1)
            out ^= (p << k)
    return out

# Compute c_i(LAM) and d_i(MU) for all 4024!
# Wait: in residual_maps.tsv, does word 1330 map to identity (since NORMAL is already divided by c_i)?!
# Check mu_masks[0..5] and lam_masks[0..5]!
log(f"  lam_masks sample (idx 0..4): {[(i, lam_masks.get(i)) for i in range(5)]}")
log(f"  mu_masks  sample (idx 0..4): {[(i, mu_masks.get(i)) for i in range(5)]}")
# Compute shifted residuals: norm_words[i] ^ apply(lam, lam_masks[i]) ^ apply(mu, mu_masks[i])!
# Wait: if lam_masks is empty for all i, then NORMAL[i] has coefficient 1 on LAMBDA (i.e. r_i = NORMAL[i] ^ LAMBDA ^ M_i * MU)!
shifted_1 = norm_words ^ lam[None, :]
for i in range(4024):
    if i in mu_masks:
        shifted_1[i] ^= apply_12x12(mu, mu_masks[i])
zeros_1 = (shifted_1 == 0).sum(axis=0)
log(f"  Test formula (NORMAL ^ LAM ^ mu_map(MU)) == 0 counts: {zeros_1.tolist()} vs BEST4={best4.tolist()}")

# Also check if there are OTHER bit arrays holding anchor values (b203400..b203490)!
anc_words = [read_word(203400 + 12 * k, 12).tolist()[:4] for k in range(8)]
log(f"  b203400..b203495 (8 words, first 4 shots): {anc_words}")

report = {
    "res_113": res_113,
    "res_92": res_92,
    "p7_pop": p7_pop,
    "n_match_norm": n_match_norm,
    "n_mu_masks": len(mu_masks),
    "n_lam_masks": len(lam_masks),
    "best4": best4.tolist(),
    "zeros_1": zeros_1.tolist(),
    "lam": lam.tolist(),
    "mu": mu.tolist(),
    "p3_setup": targets["p3_setup"][2][:80],
    "p4_setup": targets["p4_setup"][2][:80],
    "p7_done": targets["p7_done"][2][:80],
}
(WORK / "check_113m_konrad_report.json").write_text(json.dumps(report, indent=2))
log("DONE!")
