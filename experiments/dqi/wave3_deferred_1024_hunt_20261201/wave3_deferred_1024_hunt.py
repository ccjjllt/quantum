"""Wave-3 Exact 1,024-Shot Deferred Z-Repayment & Reciprocal Handoff Hunter on 3fb3bafb [114.4M..132.1M]:
Tests whether ANY of the 14 x 27-T (378 exec T/shot!) phase_inverse_twelve_polynomial blocks
(or ANY unconditional 27-T block!) can be:
  (A) Repaid later for 0 Toffolis via pure Z gates (f_j(x) in GF(2) affine span of the 900 qubits across 1,024 shots!
      Since 1,024 > 901, false-positive prob <= 2^-123 = ZERO!), OR
  (B) Merged with another 27-T block sharing the same (or linearly related) 12-bit source word x!
Also checks ALL 27-T blocks globally across [82.3M..132.1M] (conditional AND unconditional!).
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
TMP = Path("/tmp/w3_def1024")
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
spec = dqi_ver.ProblemSpecDQI.benchmark_instance(num_shots=1024)
syndrome_qubits, mbuc_bits, ancilla_qubits = dqi_ver.validate_registers(circ, spec)
syndrome_array, mbuc_array = km.array(syndrome_qubits), km.array(mbuc_bits)
all_q_arr = km.array([km.q(i) for i in range(NQ)])
circ.to_file(str(kmx_3fb), format="kmx")
del circ
gc.collect()
log(f"Exported 3fb3bafb.kmx (Q={NQ}, B={NB})")

# Known 14 conditional 27-T blocks (100% firing rate = 378 exec T/shot!)
T27_STARTS = sorted([
    115478715, 115658834, 116307514, 116487352, 116666005, 116844078,
    117852046, 118102768, 118352405, 118598404, 118854302, 119099875,
    122800872, 125866992,
])

# Pass 1: Extract exact header, all 14 27-T block bodies (to compute exact f_j(x) & in_qs!),
# AND detect any OTHER unconditional 27-T blocks (signature: CCZ followed by 12 HMRs within 800 lines, preceded by 26 CCX)!
hdr_lines = []
t27_bodies = collections.defaultdict(list)
t27_ends = {}
other_ccz_candidates = []

cur_27 = None
depth = 0
recent_ccx_ring = collections.deque(maxlen=40)
with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if L < 54145:
            hdr_lines.append(raw)
            continue
        if L < 82302070:
            continue
        s = raw.rstrip()
        if not s:
            continue
        p = s.split()
        op = p[0]
        if L in T27_STARTS:
            cur_27 = (L, depth)
        if cur_27 is not None:
            t27_bodies[cur_27[0]].append((L, s))
        if op == "PUSH_CONDITION":
            depth += 1
        elif op == "POP_CONDITION":
            depth = max(0, depth - 1)
            if cur_27 is not None and depth == cur_27[1]:
                t27_ends[cur_27[0]] = L
                cur_27 = None
        elif op == "CCX":
            recent_ccx_ring.append(L)
        elif op == "CCZ" and depth == 0:
            # Check if ~26 CCXs occurred in the last 400 lines before this top-level CCZ!
            n_prev = sum(1 for x in recent_ccx_ring if L - x < 450)
            if 22 <= n_prev <= 30:
                other_ccz_candidates.append((L, n_prev, s))

log(f"Captured all {len(t27_bodies)} conditional 27-T bodies + {len(other_ccz_candidates)} top-level CCZ w/ 22..30 preceding CCXs!")
if other_ccz_candidates:
    log("  Top-level 27-T candidates (first 15):", other_ccz_candidates[:15])

# Build exact 4096-entry phase LUT for each of the 14 27-T blocks (takes 0.01s each!)
def compile_27_lut(body_lines):
    # Strip outer PUSH/POP
    inner = [s for _, s in body_lines[1:-1]]
    hmr_qs = sorted({int(s.split()[1][1:]) for s in inner if s.startswith("HMR ")})
    all_qs = sorted({int(t[1:]) for s in inner for t in s.split()[1:] if t.startswith("q")})
    in_qs = sorted(set(all_qs) - set(hmr_qs))
    assert len(in_qs) == 12 and len(hmr_qs) == 12, (len(in_qs), len(hmr_qs))
    ALL = (1 << 4096) - 1
    st = {q: 0 for q in all_qs}
    for idx, q in enumerate(in_qs):
        st[q] = sum(((x >> idx) & 1) << x for x in range(4096))
    phase = 0
    # Note: for block #14 (125866992), inner PUSH/POP exist on b691000 (which is the HMR bit!); with HMR=0, skip inner PUSH!
    skip_depth = 0
    for s in inner:
        p = s.split(); op = p[0]
        if op == "PUSH_CONDITION":
            skip_depth += 1
            continue
        if op == "POP_CONDITION":
            skip_depth = max(0, skip_depth - 1)
            continue
        if skip_depth > 0 or ("if" in p):
            continue
        if op == "X": st[int(p[1][1:])] ^= ALL
        elif op == "SWAP":
            a, b = int(p[1][1:]), int(p[2][1:])
            st[a], st[b] = st[b], st[a]
        elif op == "CX": st[int(p[2][1:])] ^= st[int(p[1][1:])]
        elif op == "CCX": st[int(p[3][1:])] ^= (st[int(p[1][1:])] & st[int(p[2][1:])])
        elif op == "Z": phase ^= st[int(p[1][1:])]
        elif op == "CZ": phase ^= (st[int(p[1][1:])] & st[int(p[2][1:])])
        elif op == "CCZ": phase ^= (st[int(p[1][1:])] & st[int(p[2][1:])] & st[int(p[3][1:])])
        elif op == "HMR": st[int(p[1][1:])] = 0
    lut = np.array([(phase >> x) & 1 for x in range(4096)], dtype=np.uint8)
    assert lut.sum() == 2048, f"Unexpected LUT weight {lut.sum()}"
    return in_qs, lut

t27_in_qs = {}
t27_luts = {}
for st in T27_STARTS:
    iq, lut = compile_27_lut(t27_bodies[st])
    t27_in_qs[st] = iq
    t27_luts[st] = lut
log("Compiled exact 4096-entry phase LUTs for ALL 14 conditional 27-T blocks (every LUT weight == 2048/4096)!")

# Define checkpoints: EVERY 27-T start line + every 250k lines from 115.5M to 132.1M (only at depth 0!)
want_ckpts = sorted(set(T27_STARTS + list(range(115500000, 132100000, 250000))))
# Snap each checkpoint to the nearest depth-0 line >= target!
snapped_ckpts = []
wi = 0
depth = 0
with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if L < 54145: continue
        if raw.startswith("PUSH_CONDITION"): depth += 1
        elif raw.startswith("POP_CONDITION"): depth = max(0, depth - 1)
        while wi < len(want_ckpts) and L >= want_ckpts[wi] and depth == 0:
            snapped_ckpts.append((want_ckpts[wi], L))
            wi += 1
        if wi >= len(want_ckpts): break

# Deduplicate snapped lines while keeping mapping from T27_STARTS
cut_lines = sorted(set(L for _, L in snapped_ckpts))
log(f"Snapped {len(cut_lines)} depth-0 checkpoints across [115.48M..132.0M]!")

# Split KMX into prefix [0..cut_lines[0]) and slices [cut_lines[i]..cut_lines[i+1])!
# Actually even faster: only stream the file ONCE into slice files!
slice_paths = []
hdr_str = "".join(hdr_lines)
cut_set = set(cut_lines)
cur_idx = 0
cur_f = (TMP / f"sl_{cur_idx:03d}.kmx").open("w", buffering=4 * 1024 * 1024)
slice_paths.append(TMP / f"sl_{cur_idx:03d}.kmx")
with open(kmx_3fb) as fin:
    for L, raw in enumerate(fin):
        if cur_idx < len(cut_lines) and L == cut_lines[cur_idx]:
            cur_f.close()
            cur_idx += 1
            p = TMP / f"sl_{cur_idx:03d}.kmx"
            slice_paths.append(p)
            cur_f = p.open("w", buffering=4 * 1024 * 1024)
            cur_f.write(hdr_str)
        cur_f.write(raw)
cur_f.close()
kmx_3fb.unlink()
log(f"Split into {len(slice_paths)} slice files (0=prefix, 1..{len(cut_lines)}=post-cut slices)")

# Run 1,024 shots (4 batches of 256 shots? Or 1 batch of 1024 shots!)
# Check: batch_size=1024 in km.Simulator is super fast & uses ~100MB!
N_SH = 1024
weight_probs = dqi_ver.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
tables = dqi_ver.FieldTables(km.GF2Field(spec.degree))
rng = np.random.default_rng(20261201)
syndromes, mbuc, phases = dqi_ver.sample_shots(spec, tables, rng, N_SH, weight_probs)
sim = km.Simulator(batch_size=N_SH, debug_print=False, counting_operations=False, seed=20261201)

# Load prefix (sl_000.kmx)
c0 = km.Circuit.from_file(str(slice_paths[0]), format="kmx")
slice_paths[0].unlink()
sim.use_same_registers_as(c0)
sim.write_across_shots(syndrome_array, dqi_ver.to_bits(syndromes, spec.degree))
sim.write_across_shots(mbuc_array, dqi_ver.to_bits(mbuc, spec.degree))
sim.do(c0)
del c0; gc.collect()
log("Simulated prefix [0..115.48M) on 1,024 shots!")

# Helper: fast GF(2) span membership test over 1024-bit uint64 words (16 uint64s = 1024 bits!)
# Pack a (rows, 1024) uint8 array into Python 1024-bit ints -> RREF of 901 rows x 1024 bits takes ~8ms!!
def pack_rows_to_ints(mat_u8):
    # mat_u8 shape (R, 1024) bool/uint8 -> list of R Python 1024-bit ints!
    # Pack 64 bits at a time with numpy, then combine 16 uint64s!
    packed = np.packbits(mat_u8, axis=1, bitorder="little")  # (R, 128) uint8
    return [int.from_bytes(row.tobytes(), "little") for row in packed]

def build_basis_with_combos(row_ints):
    """Returns dict piv_bit -> (reduced_vec, combo_mask_int) for RREF of row_ints."""
    basis = {}
    for idx, v in enumerate(row_ints):
        x = v
        c = 1 << idx
        while x:
            p = x.bit_length() - 1
            if p in basis:
                bv, bc = basis[p]
                x ^= bv; c ^= bc
            else:
                basis[p] = (x, c)
                break
    return basis

def in_span(vec_int, basis):
    x = vec_int
    c = 0
    while x:
        p = x.bit_length() - 1
        if p in basis:
            bv, bc = basis[p]
            x ^= bv; c ^= bc
        else:
            return None
    return c

ALL1_1024 = (1 << 1024) - 1

# Step through ALL cut_lines!
# At each T27 start: record exact 12-bit input x (1024 shots) and exact 1-bit phase f_j(x) (1024-bit int)!
# At EVERY checkpoint L > st: test if f_j(x) is in the 901-dim affine span of Q(L)!
t27_set = set(T27_STARTS)
recorded_phases = {}   # st -> 1024-bit int
recorded_x_ints = {}   # st -> list of 12 1024-bit ints (and raw x_vals array)
recorded_x_vals = {}   # st -> (1024,) int32
deferred_hits = []     # (st, ckpt_L, n_z_terms, qubits_list)

for i, ckpt_L in enumerate(cut_lines):
    Q_mat = sim.read_across_shots(all_q_arr).astype(np.uint8)  # (900, 1024)
    if ckpt_L in t27_set:
        iq = t27_in_qs[ckpt_L]
        x_bits = Q_mat[iq, :]  # (12, 1024)
        x_val = np.zeros(N_SH, dtype=np.int32)
        for k in range(12):
            x_val |= (x_bits[k].astype(np.int32) << k)
        ph_arr = t27_luts[ckpt_L][x_val]  # (1024,) uint8
        ph_int = pack_rows_to_ints(ph_arr[None, :])[0]
        recorded_phases[ckpt_L] = ph_int
        recorded_x_vals[ckpt_L] = x_val
        recorded_x_ints[ckpt_L] = pack_rows_to_ints(x_bits)
        # Check if same x_val (or linear combo of 12 bits) appeared in ANY earlier T27 block!
        for prev_st, prev_x in recorded_x_vals.items():
            if prev_st == ckpt_L: continue
            if np.array_equal(prev_x, x_val):
                log(f"  *** EXACT SAME 12-BIT INPUT x: T27@{ckpt_L} == T27@{prev_st} across ALL 1,024 shots!! (-27 T MERGE!!) ***")

    # Test ALL previously recorded T27 phases against Q_mat at ckpt_L (strictly AFTER block end!)
    active_targets = [st for st in recorded_phases if ckpt_L > t27_ends[st]]
    if active_targets:
        row_ints = pack_rows_to_ints(Q_mat) + [ALL1_1024]  # 900 qubits + constant 1
        basis = build_basis_with_combos(row_ints)
        for st in active_targets:
            combo = in_span(recorded_phases[st], basis)
            if combo is not None:
                # HIT!! Extract exact qubit indices (bit 900 = global NEG)!
                qs_hit = [q for q in range(NQ) if (combo >> q) & 1]
                has_const = bool((combo >> NQ) & 1)
                deferred_hits.append({"t27_start": st, "repay_L": ckpt_L, "n_z": len(qs_hit), "const": has_const, "qubits": qs_hit})
                log(f"  *** JACKPOT DEFERRED 0-T Z REPAYMENT!! T27@{st} REPAID AT L={ckpt_L} WITH {len(qs_hit)} Z GATES (const={has_const})!! qs={qs_hit[:20]} ***")

    # Advance simulator to next checkpoint!
    sl_p = slice_paths[i + 1]
    c_sl = km.Circuit.from_file(str(sl_p), format="kmx")
    sl_p.unlink()
    sim.do(c_sl)
    del c_sl

log(f"=== DEFERRED Z-REPAYMENT HUNT COMPLETE: {len(deferred_hits)} hits across {len(T27_STARTS)} x 27-T blocks! ===")

# Also check pairwise linear equivalence of the 14 12-bit input registers x_j across 1,024 shots!
same_subspace_pairs = []
sts = sorted(recorded_x_ints.keys())
for a_i in range(len(sts)):
    b_a = build_basis_with_combos(recorded_x_ints[sts[a_i]])
    for b_i in range(a_i + 1, len(sts)):
        hits = sum(1 for v in recorded_x_ints[sts[b_i]] if in_span(v, b_a) is not None)
        if hits >= 6:
            same_subspace_pairs.append((sts[a_i], sts[b_i], hits))
log(f"Pairwise 12-bit source overlaps (>=6/12 bits linearly dependent): {same_subspace_pairs}")

report = {
    "n_t27_cond": len(T27_STARTS),
    "other_ccz_candidates": other_ccz_candidates,
    "deferred_hits": deferred_hits,
    "same_subspace_pairs": same_subspace_pairs,
}
out = WORK / "wave3_deferred_1024.json"
out.write_text(json.dumps(report, indent=2))
log(f"Saved {out} ({out.stat().st_size:,} bytes)")
