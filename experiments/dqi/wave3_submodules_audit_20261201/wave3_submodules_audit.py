"""Wave-3 High-Leverage Submodule Audit on 3fb3bafb (900Q):
Dissects the major UNEXPLOITED static-Toffoli buckets we just uncovered:
1. 118 x 27-CCX chunks (3,186 CCX) -> Are they phase_inverse_twelve_polynomial / GF(4096) inverses?
   Check reciprocal_scalar_handoffs (deferred 0-T CZ repayment when original source is restored)!
2. 236 x 70-CCX chunks (16,520 CCX) + 395 x 26-CCX chunks (10,270 CCX) + 214 x 25-CCX chunks (5,350 CCX)
   + 31 x 126-CCX chunks (3,906 CCX) + 67 x 31-CCX chunks (2,077 CCX):
   Extract exact representative bilinear/nonlinear structure, firing rates, and identify what each family is!
3. GF(2^24) Closing Audit (all 99-CCX + 42/84-CCX closing sequences in [84M..92M] & [115M..131M]):
   Are they already 317-T / 342-T (npclose) or 360-T? How many closings exist and what is their exact T cost?
4. CL#43..CL#49 (7 x 31 = 217 CCX duplicate pairs with 20..38 clean ancillas!) & CL#50..52 (3 x 15 = 45 CCX):
   Why did retain miss them and can we eliminate 217 + 45 = 262 CCX directly?!
5. Konrad exact DELTA_Y check at line 82,065,720 on 8 shots (verify exact restoration of NORMAL[0..4023] == tony_res!).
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
TMP = Path("/tmp/w3_audit")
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
# PART 1: STREAM KMX -> SEGMENT ALL QUANTUM CHUNKS + CAPTURE EXAMPLES OF 26/27/70/25/31/126 + CL#43
# ==============================================================================
chunks = []  # (start, end, cnt, kind, depth, n_tgts, n_ctrls, prev_op, next_op)
cur = None
depth = 0
last_non_cx = ("", 0)

# Also capture exact raw lines of the first 2 examples of each target size (26, 27, 70, 25, 31, 126)
# plus CL#43 [104791700..104822050] (summary) and closing sequence [84100000..84250000] (summary)
examples_want = {26: 2, 27: 3, 70: 2, 25: 2, 31: 2, 126: 2}
examples = collections.defaultdict(list)
ring = collections.deque(maxlen=3500)
pending_after = []  # (size_key, ex_idx, end_line, lines_list)

cl43_ops = []  # summarize ops in [104791700..104822050]
closing_seq = []  # summarize CCX/CCZ/HMR/R blocks in [84100000..84350000] and [125500000..126200000]

def flush_cur(next_op_str, lineno):
    global cur
    if cur is not None:
        sz = cur["cnt"]
        row = {
            "start": cur["start"], "end": cur["end"], "cnt": sz,
            "depth": cur["depth"], "n_tgts": len(cur["tgts"]), "n_ctrls": len(cur["ctrls"]),
            "prev": cur["prev"], "next": next_op_str,
        }
        chunks.append(row)
        if sz in examples_want and len(examples[sz]) < examples_want[sz] and cur["depth"] == 0:
            # Grab lines from cur["start"]-20 to cur["end"]+1 from ring
            snap = [x for x in ring if x[0] >= cur["start"] - 20]
            examples[sz].append({"meta": row, "lines": snap[:220], "after": []})
            pending_after.append((sz, len(examples[sz]) - 1, lineno + 30))
        cur = None

# Also capture Konrad selector boundaries: start of circuit, end of Pass 2 (~24.466M), end of Pass 7 (82.065M), cleanup [82.065M..82.164M]
konrad_snips = {"after_p7": [], "after_clean": [], "pass2_to_3": []}
clean_op_counts = collections.Counter()
clean_bit_ranges = []

with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if 24465900 <= L <= 24466250:
            konrad_snips["pass2_to_3"].append((L, raw.rstrip()))
        elif 82065710 <= L <= 82065810:
            konrad_snips["after_p7"].append((L, raw.rstrip()))
        elif 82163430 <= L <= 82163540:
            konrad_snips["after_clean"].append((L, raw.rstrip()))
        if 82065720 <= L < 82163520:
            p0 = raw.split()
            if p0:
                clean_op_counts[p0[0]] += 1
        if L < 82302070:
            continue
        s = raw.rstrip()
        ring.append((L, s))
        if pending_after:
            keep = []
            for sz, eidx, until in pending_after:
                if L <= until:
                    examples[sz][eidx]["after"].append((L, s))
                    keep.append((sz, eidx, until))
            pending_after = keep

        c0 = s[0] if s else ""
        if c0 == 'C' and len(s) > 2 and s[1] == 'X' and s[2] == ' ':
            continue
        if c0 in ('B', 'N', 'I', 'A', 'D'):
            continue
        p = s.split()
        if not p: continue
        op = p[0]

        # Track closing_seq summaries
        if (84100000 <= L < 84350000) or (125500000 <= L < 126200000):
            if op in ("CCX", "CCZ", "HMR", "R", "PUSH_CONDITION", "POP_CONDITION"):
                if closing_seq and closing_seq[-1][0] == op and L - closing_seq[-1][2] <= 250 and closing_seq[-1][4] == depth:
                    closing_seq[-1][2] = L; closing_seq[-1][3] += 1
                else:
                    closing_seq.append([op, L, L, 1, depth])

        # Track CL#43 [104791700..104822050]
        if 104791700 <= L <= 104822050:
            if op in ("CCX", "CCZ", "HMR", "R", "PUSH_CONDITION", "POP_CONDITION"):
                if cl43_ops and cl43_ops[-1][0] == op and L - cl43_ops[-1][2] <= 250 and cl43_ops[-1][4] == depth:
                    cl43_ops[-1][2] = L; cl43_ops[-1][3] += 1
                else:
                    cl43_ops.append([op, L, L, 1, depth])

        if op == "PUSH_CONDITION":
            flush_cur(s, L); depth += 1; last_non_cx = (s, L); continue
        if op == "POP_CONDITION":
            flush_cur(s, L); depth = max(0, depth - 1); last_non_cx = (s, L); continue
        if op == "CCX":
            if cur is None or L - cur["end"] > 220 or cur["depth"] != depth:
                flush_cur(s, L)
                cur = {"start": L, "end": L, "cnt": 0, "depth": depth, "tgts": set(), "ctrls": set(),
                       "prev": last_non_cx[0]}
            cur["end"] = L; cur["cnt"] += 1
            cur["ctrls"].add(p[1]); cur["ctrls"].add(p[2]); cur["tgts"].add(p[3])
        elif op in ("HMR", "R", "CCZ", "CSWAP"):
            flush_cur(s, L)
            last_non_cx = (s, L)
flush_cur("EOF", 132100188)

# Summarize chunk sizes & locations!
for target_sz in (26, 27, 70, 25, 31, 126, 99, 42):
    sub = [c for c in chunks if c["cnt"] == target_sz and c["depth"] == 0]
    bk_hist = collections.Counter(c["start"] // 1000000 for c in sub)
    tgt_hist = collections.Counter(c["n_tgts"] for c in sub)
    ctrl_hist = collections.Counter(c["n_ctrls"] for c in sub)
    log(f"SIZE {target_sz:3d}: n_top={len(sub):3d} (tot_CCX={len(sub)*target_sz:6d}) "
        f"tgts={tgt_hist.most_common(4)} ctrls={ctrl_hist.most_common(4)} loc_M={bk_hist.most_common(6)}")

# Check how many 27-CCX chunks are immediately preceded/followed by HMR (like phase_inverse_twelve_polynomial!)
c27 = [c for c in chunks if c["cnt"] == 27 and c["depth"] == 0]
log(f"27-CCX prev/next patterns: prev={collections.Counter(c['prev'].split()[0] for c in c27).most_common(5)}, "
    f"next={collections.Counter(c['next'].split()[0] for c in c27).most_common(5)}")

log("=== CLOSING SEQUENCE SAMPLE [84.10M..84.35M] (first 40 blocks) ===")
for b in [x for x in closing_seq if x[1] < 85000000][:40]:
    log(" ", b)
log("=== CLOSING SEQUENCE SAMPLE [125.5M..126.2M] (first 40 blocks) ===")
for b in [x for x in closing_seq if x[1] >= 125000000][:40]:
    log(" ", b)
log("=== CL#43 [104.79M..104.82M] SEQUENCE ===")
for b in cl43_ops[:35]:
    log(" ", b)

# ==============================================================================
# PART 2: EXACT KONRAD DELTA_Y & ANCHOR-INDEX IDENTIFICATION (8 SHOTS, FAST VECTORIZED!)
# ==============================================================================
N_SH = 8
weight_probs = dqi_ver.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
tables = dqi_ver.FieldTables(km.GF2Field(spec.degree))
rng = np.random.default_rng(20261201)
syndromes, mbuc, phases = dqi_ver.sample_shots(spec, tables, rng, N_SH, weight_probs)
input_syndromes = dqi_ver.to_bits(syndromes, spec.degree)
input_mbuc = dqi_ver.to_bits(mbuc, spec.degree)

# Fast vectorized Tony residual computation!
# Precompute 12-bit parity LUT (4096,) -> bool
pop_par = np.array([bin(x).count("1") & 1 for x in range(4096)], dtype=np.int32)
tony_res = np.zeros((4024, N_SH), dtype=np.int32)
mu_masks = {}
with open(TONY_RES) as f:
    for line in f:
        if line[0] == '#': continue
        parts = line.split()
        idx = int(parts[0]); w = int(parts[1])
        ms = [int(x, 16) for x in parts[2:]]
        if w == 0: mu_masks[idx] = ms
        wv = mbuc[:, w]
        acc = np.zeros(N_SH, dtype=np.int32)
        for k, mask in enumerate(ms):
            if mask:
                acc |= (pop_par[wv & mask] << k)
        tony_res[idx] ^= acc
log("Computed tony_res (vectorized!)")

# Run prefix [0 .. 82065720) on 8 shots!
pref_kmx = TMP / "pref8.kmx"
with open(kmx_3fb) as src, pref_kmx.open("w") as dst:
    for L, line in enumerate(src):
        if L == 82065720: break
        dst.write(line)
c_pref = km.Circuit.from_file(str(pref_kmx), format="kmx")
sim = km.Simulator(batch_size=N_SH, debug_print=False, counting_operations=False, seed=20261201)
sim.use_same_registers_as(c_pref)
sim.write_across_shots(syndrome_array, input_syndromes)
sim.write_across_shots(mbuc_array, input_mbuc)
sim.do(c_pref)
del c_pref; gc.collect()

def read_word(base, width=12):
    arr = sim.read_across_shots(km.array([km.b(base + k) for k in range(width)]))
    return np.sum(arr.astype(np.int32) << np.arange(width)[:, None], axis=0)

lam = read_word(154923, 12)
mu = read_word(154935, 12)
best4 = read_word(154896, 4)
best_tony = read_word(154908, 12)
score_tony = read_word(154947, 12)
norm_bits = sim.read_across_shots(km.array([km.b(154959 + k) for k in range(4024 * 12)]))
norm_words = np.zeros((4024, N_SH), dtype=np.int32)
for k in range(12):
    norm_words |= (norm_bits[k::12].astype(np.int32) << k)

# Check permutation match & constant-shift match between norm_words and tony_res!
tony_map = {tuple(tony_res[i].tolist()): i for i in range(4024)}
direct_perm_hits = sum(1 for i in range(4024) if tuple(norm_words[i].tolist()) in tony_map)
diff_nt = norm_words ^ tony_res
all_same_diff = bool((diff_nt == diff_nt[0:1, :]).all())
y_p7 = read_word(203479, 12)
matches_yp7 = bool((diff_nt[0] == y_p7).all())
# Also check if norm_words ^ y_p7 is a permutation of tony_res!
norm_unshifted_p7 = norm_words ^ y_p7[None, :]
p7_perm_hits = sum(1 for i in range(4024) if tuple(norm_unshifted_p7[i].tolist()) in tony_map)
p7_exact_idx_hits = int((norm_unshifted_p7 == tony_res).all(axis=1).sum())
# Check XOR of all 5 anchor words vs diff_nt[0]!
konrad_anc_indices = []
xor5 = np.zeros(N_SH, dtype=np.int32)
for base in (203431, 203443, 203455, 203467, 203479):
    w = read_word(base, 12)
    xor5 ^= w
    hits = [i for i in range(4024) if (tony_res[i] == w).all()]
    konrad_anc_indices.append((base, hits, w[:4].tolist()))
matches_xor5 = bool((diff_nt[0] == xor5).all())
norm_unshifted_x5 = norm_words ^ xor5[None, :]
x5_perm_hits = sum(1 for i in range(4024) if tuple(norm_unshifted_x5[i].tolist()) in tony_map)
x5_exact_idx_hits = int((norm_unshifted_x5 == tony_res).all(axis=1).sum())

# Check if norm_words[i] is C_i^{-1} * tony_res[i] or linear transform of tony_res[i]!
# Check GF(2) rank of [tony_res[0..30], norm_words[0..30]]? Simply check if for any i, norm_words[i] == 0 iff tony_res[i] == 0? No, check b154959..b203246 zero count!
zero_norm_cnt = int((norm_words == 0).all(axis=1).sum())

# Check EXACT zero count of (lam, mu) on tony_res!
def apply_12x12(val_arr, ms):
    out = np.zeros_like(val_arr)
    for k, mask in enumerate(ms):
        if mask: out |= (pop_par[val_arr & mask] << k)
    return out
shifted = tony_res ^ lam[None, :]
for i in range(4024):
    shifted[i] ^= apply_12x12(mu, mu_masks[i])
zeros_4024 = (shifted == 0).sum(axis=0)

log(f"KONRAD EXACT CHECK: all_same_diff={all_same_diff}, diff==b203479? {matches_yp7}, diff==XOR5? {matches_xor5}")
log(f"  direct_perm_hits={direct_perm_hits}, p7_perm_hits={p7_perm_hits} (idx={p7_exact_idx_hits}), x5_perm_hits={x5_perm_hits} (idx={x5_exact_idx_hits}), zero_norm_cnt={zero_norm_cnt}")
log(f"  norm_words[:3, :4]: {norm_words[:3, :4].tolist()}")
log(f"  tony_res[:3, :4]:   {tony_res[:3, :4].tolist()}")
log(f"  diff_nt[0] (8 shots): {diff_nt[0].tolist()}")
log(f"  y_p7 (b203479):       {y_p7.tolist()}")
log(f"  xor5:                 {xor5.tolist()}")
log(f"  Konrad 5 anchor indices: {konrad_anc_indices}")
log(f"  BEST4={best4.tolist()}, best_tony={best_tony.tolist()}, score_tony={score_tony.tolist()} vs zeros_4024={zeros_4024.tolist()}")
log(f"  LAM={lam.tolist()}, MU={mu.tolist()}")
log(f"  clean_op_counts [82065720..82163520): {dict(clean_op_counts)}")
log("  after_p7 sample:", konrad_snips["after_p7"][:18])
log("  after_clean sample:", konrad_snips["after_clean"][:40])
log("  pass2_to_3 sample:", konrad_snips["pass2_to_3"][:30])

# Save compact report + example snippets!
report = {
    "konrad_check": {
        "all_same_diff": all_same_diff,
        "matches_yp7": matches_yp7,
        "matches_xor5": matches_xor5,
        "direct_perm_hits": direct_perm_hits,
        "p7_perm_hits": p7_perm_hits,
        "p7_exact_idx_hits": p7_exact_idx_hits,
        "x5_perm_hits": x5_perm_hits,
        "x5_exact_idx_hits": x5_exact_idx_hits,
        "zero_norm_cnt": zero_norm_cnt,
        "norm_words_head": norm_words[:5, :4].tolist(),
        "tony_res_head": tony_res[:5, :4].tolist(),
        "diff_nt0": diff_nt[0].tolist(),
        "y_p7": y_p7.tolist(),
        "xor5": xor5.tolist(),
        "konrad_anc_indices": konrad_anc_indices,
        "best4": best4.tolist(),
        "best_tony": best_tony.tolist(),
        "score_tony": score_tony.tolist(),
        "zeros_4024": zeros_4024.tolist(),
        "lam": lam.tolist(),
        "mu": mu.tolist(),
        "clean_op_counts": dict(clean_op_counts),
        "konrad_snips": konrad_snips,
    },
    "closing_seq_84m": [x for x in closing_seq if x[1] < 85000000][:60],
    "closing_seq_125m": [x for x in closing_seq if x[1] >= 125000000][:60],
    "cl43_ops": cl43_ops[:50],
    "examples": {str(k): v for k, v in examples.items()},
}
out = WORK / "wave3_submodules_report.json"
out.write_text(json.dumps(report, indent=2))
log(f"Saved {out} ({out.stat().st_size:,} bytes)")
