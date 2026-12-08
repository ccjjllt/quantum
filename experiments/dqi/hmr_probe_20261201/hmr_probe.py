"""Live 1,024-shot probe & F2 deferred phase-repair solver for ALL large HMR blocks in 3fb3bafb."""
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
TMP = Path("/tmp/hmr_probe")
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
all_q_arr = km.array([km.q(k) for k in range(NQ)])
circ.to_file(str(kmx_3fb), format="kmx")
del circ
gc.collect()
log(f"Wrote 3fb3bafb.kmx (Q={NQ}, B={NB})")

# ==============================================================================
# Step 1: Discover ALL top-level conditional blocks with >= 10 Toffolis in lines >= 104,800,000!
# ==============================================================================
blocks = []
depth = 0
cur = None
recent_lines = collections.deque(maxlen=6)

log("Scanning lines >= 104,800,000 for all top-level conditional blocks (>= 10 Toffolis) ...")
with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if L < 104800000:
            continue
        s = raw.strip()
        if not s:
            continue
        p = s.split()
        op = p[0]
        if op == "PUSH_CONDITION":
            if depth == 0:
                bit = p[-1].lstrip("!")
                # Check if an HMR writing `bit` occurred in the last 5 lines
                hmr_line = None
                hmr_q = None
                for prev_L, prev_s in reversed(recent_lines):
                    pp = prev_s.split()
                    if pp and pp[0] == "HMR" and len(pp) >= 3 and pp[2] == bit:
                        hmr_line = prev_L
                        hmr_q = int(pp[1][1:])
                        break
                cur = {
                    "push_line": L,
                    "bit": bit,
                    "hmr_line": hmr_line,
                    "hmr_q": hmr_q,
                    "toff": 0,
                    "ccx": 0,
                    "ccz": 0,
                    "cz": 0,
                    "z": 0,
                }
            depth += 1
        elif op == "POP_CONDITION":
            if depth > 0:
                depth -= 1
                if depth == 0 and cur is not None:
                    cur["pop_line"] = L
                    if cur["toff"] >= 10:
                        blocks.append(cur)
                    cur = None
        elif cur is not None:
            if op == "CCX":
                cur["toff"] += 1
                cur["ccx"] += 1
            elif op == "CCZ":
                cur["toff"] += 1
                cur["ccz"] += 1
            elif op == "CSWAP":
                cur["toff"] += 1
            elif op == "CZ":
                cur["cz"] += 1
            elif op == "Z":
                cur["z"] += 1
        if depth == 0:
            recent_lines.append((L, s))

log(f"Discovered {len(blocks)} top-level blocks with >= 10 Toffolis (total static T = {sum(b['toff'] for b in blocks):,})")
for i, b in enumerate(blocks):
    log(f"  [{i:2d}] push={b['push_line']}..{b['pop_line']} bit={b['bit']} hmr_q={b['hmr_q']} "
        f"(hmr_L={b['hmr_line']}) T={b['toff']} (CCX={b['ccx']}, CCZ={b['ccz']})")

# Build ordered list of cut line numbers (a cut at line C executes lines < C before pausing):
# For each block i:
#   - pre_hmr = b['hmr_line'] if b['hmr_line'] is not None else b['push_line']
#   - pre_push = b['push_line']
#   - post_pop = b['pop_line'] + 1
# Also add 20 evenly spaced checkpoint cuts between 115M and 132M (ONLY where depth == 0)!
cut_meta = {}  # cut_line -> list of tags
for i, b in enumerate(blocks):
    pre_hmr = b["hmr_line"] if b["hmr_line"] is not None else b["push_line"]
    cut_meta.setdefault(pre_hmr, []).append(("pre_hmr", i))
    if b["hmr_line"] is not None:
        cut_meta.setdefault(b["push_line"], []).append(("pre_push", i))
    cut_meta.setdefault(b["pop_line"] + 1, []).append(("post_pop", i))

# Add ~15 extra top-level checkpoints between 124M and 132M for deferred phase-repair basis!
extra_targets = list(range(124000000, 132000000, 500000))
extra_idx = 0
depth = 0
with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if L < 123999000:
            continue
        if extra_idx >= len(extra_targets):
            break
        s = raw.strip()
        if not s:
            continue
        op = s.split()[0]
        if op == "PUSH_CONDITION":
            depth += 1
        elif op == "POP_CONDITION":
            depth -= 1
        if depth == 0 and L >= extra_targets[extra_idx]:
            cut_meta.setdefault(L + 1, []).append(("checkpoint", extra_idx))
            extra_idx += 1

cuts = sorted(cut_meta.keys())
log(f"Total cut points: {len(cuts)} (first={cuts[0]}, last={cuts[-1]})")

# ==============================================================================
# Step 2: Single-pass streaming execution of 1,024 live DQI shots across all segments!
# ==============================================================================
N_SHOTS = 1024
weight_probs = dqi_ver.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
tables = dqi_ver.FieldTables(km.GF2Field(spec.degree))
rng = np.random.default_rng(20261201)
syndromes, mbuc, phases = dqi_ver.sample_shots(spec, tables, rng, N_SHOTS, weight_probs)
input_syndromes = dqi_ver.to_bits(syndromes, spec.degree)
input_mbuc = dqi_ver.to_bits(mbuc, spec.degree)

# Initialize simulator with registers from a tiny register-header-only circuit!
reg_lines = []
with open(kmx_3fb) as f:
    for line in f:
        if line.startswith("APPEND_TO_REGISTER") or line.startswith("REGISTER"):
            reg_lines.append(line)
        elif reg_lines:
            break
reg_kmx = TMP / "regs.kmx"
reg_kmx.write_text("".join(reg_lines))
reg_circ = km.Circuit.from_file(str(reg_kmx), format="kmx")

sim = km.Simulator(batch_size=N_SHOTS, debug_print=False, counting_operations=True, seed=20261201)
sim.use_same_registers_as(reg_circ)
sim.write_across_shots(syndrome_array, input_syndromes)
sim.write_across_shots(mbuc_array, input_mbuc)
del reg_circ
gc.collect()
log(f"Simulator initialized with {N_SHOTS} shots (mean weight={np.mean([bin(0).count('1')]):.0f})")

# Stream kmx_3fb chunk by chunk between consecutive cuts, run sim.do(chunk), record snapshots!
block_live = [{} for _ in blocks]
# Store compact bit-packed snapshots for F2 linear solver: list of (cut_line, packed_900x16_uint64)
cut_snapshots = []  # (cut_line, np.ndarray shape (900, 16) uint64 via np.packbits)
pre_q_states = {}   # block_i -> (900, N_SHOTS) bool (freed right after post_pop!)
pre_phases = {}
pre_toffs = {}
hmr_q_vecs = {}     # block_i -> (N_SHOTS,) bool
bit_vecs = {}       # block_i -> (N_SHOTS,) bool

seg_path = TMP / "seg.kmx"
cut_ptr = 0
next_cut = cuts[0] if cuts else (1 << 60)

def run_seg(seg_file: Path, seg_label: str):
    if seg_file.stat().st_size == 0:
        return
    c = km.Circuit.from_file(str(seg_file), format="kmx")
    sim.do(c)
    del c
    gc.collect()

def pack_bool_rows(arr_bool: np.ndarray) -> np.ndarray:
    # arr_bool: (R, 1024) bool -> (R, 16) uint64
    return np.packbits(arr_bool, axis=1).view(np.uint64)

log("Streaming segments through 1,024-shot Simulator ...")
out_f = seg_path.open("w")
with open(kmx_3fb) as f:
    for L, line in enumerate(f):
        if L == next_cut:
            out_f.close()
            run_seg(seg_path, f"before_{L}")
            cur_T = int(sim.operation_statistics().num_toffoli_like)
            cur_phase = sim.read_phase_flipped_across_shots().copy()
            cur_q = sim.read_across_shots(all_q_arr)  # (900, 1024) bool

            tags = cut_meta[L]
            # Save snapshot for deferred-repayment basis (at post_pop or checkpoint!)
            if any(t[0] in ("post_pop", "checkpoint", "pre_hmr") for t in tags):
                cut_snapshots.append((L, pack_bool_rows(cur_q)))

            for kind, bi in tags:
                b = blocks[bi]
                if kind == "pre_hmr":
                    pre_q_states[bi] = cur_q.copy()
                    pre_phases[bi] = cur_phase.copy()
                    pre_toffs[bi] = cur_T
                    if b["hmr_q"] is not None:
                        hmr_q_vecs[bi] = cur_q[b["hmr_q"]].copy()
                    else:
                        hmr_q_vecs[bi] = None
                        b_idx = int(b["bit"][1:])
                        bit_vecs[bi] = sim.read_across_shots(km.array([km.b(b_idx)]))[0].copy()
                elif kind == "pre_push":
                    b_idx = int(b["bit"][1:])
                    bit_vecs[bi] = sim.read_across_shots(km.array([km.b(b_idx)]))[0].copy()
                    # Also capture state/phase RIGHT AFTER HMR (before PUSH_CONDITION)
                    pre_q_states[bi] = cur_q.copy()
                    pre_phases[bi] = cur_phase.copy()
                    pre_toffs[bi] = cur_T
                elif kind == "post_pop":
                    q0 = pre_q_states.pop(bi)
                    ph0 = pre_phases.pop(bi)
                    t0 = pre_toffs.pop(bi)
                    changed_mask = (cur_q ^ q0).any(axis=1)
                    changed_qs = np.flatnonzero(changed_mask).tolist()
                    ph_diff = cur_phase ^ ph0
                    bv = bit_vecs[bi]
                    qv = hmr_q_vecs[bi]
                    delta_T_mean = (cur_T - t0) / N_SHOTS
                    # Check if ph_diff matches (bv & qv)!
                    matches_hmr_kickback = bool(np.array_equal(ph_diff, bv & qv)) if qv is not None else None
                    # Also check if ph_diff when bv==1 equals qv when bv==1
                    fired = np.flatnonzero(bv)
                    phase_when_fired_ones = int(ph_diff[fired].sum()) if len(fired) else 0
                    q_hmr_ones = int(qv.sum()) if qv is not None else -1
                    block_live[bi] = {
                        "block_idx": bi,
                        "push_line": b["push_line"],
                        "pop_line": b["pop_line"],
                        "bit": b["bit"],
                        "hmr_q": b["hmr_q"],
                        "static_T": b["toff"],
                        "static_ccx": b["ccx"],
                        "static_ccz": b["ccz"],
                        "mean_executed_T": delta_T_mean,
                        "P_bit_fired": float(bv.mean()),
                        "q_hmr_ones_of_1024": q_hmr_ones,
                        "P_q_hmr_one": (q_hmr_ones / N_SHOTS) if q_hmr_ones >= 0 else None,
                        "phase_flips_when_fired": phase_when_fired_ones,
                        "changed_qubits_count": len(changed_qs),
                        "changed_qubits_sample": changed_qs[:15],
                        "is_pure_phase_1024": len(changed_qs) == 0,
                        "matches_hmr_kickback": matches_hmr_kickback,
                    }
                    log(f"  Block[{bi:2d}] bit={b['bit']:7s} T_stat={b['toff']:3d} T_exec={delta_T_mean:6.2f} "
                        f"P(b=1)={bv.mean():.3f} q_ones={q_hmr_ones:4d}/1024 "
                        f"chg_q={len(changed_qs):2d} ph_flips={phase_when_fired_ones:4d} match_kick={matches_hmr_kickback}")

            cut_ptr += 1
            next_cut = cuts[cut_ptr] if cut_ptr < len(cuts) else (1 << 60)
            out_f = seg_path.open("w")
        # Skip APPEND_TO_REGISTER / REGISTER after first segment (already registered!)
        if L > 60000 or not (line.startswith("APPEND_TO_REGISTER") or line.startswith("REGISTER")):
            out_f.write(line)

out_f.close()
run_seg(seg_path, "final_tail")

# Verify exact final correctness on all 1,024 shots!
final_phase = sim.read_phase_flipped_across_shots()
final_syn = sim.read_across_shots(syndrome_array)
final_anc = sim.read_across_shots(ancilla_qubits)
val_err = int(((final_syn ^ input_syndromes).any(axis=0) | final_anc.any(axis=0)).sum())
phase_err = int(((final_phase ^ phases) & ~((final_syn ^ input_syndromes).any(axis=0) | final_anc.any(axis=0))).sum())
tot_mean_T = sim.operation_statistics().num_toffoli_like / N_SHOTS
log(f"FINAL CHECK (1024 shots): val_err={val_err}, phase_err={phase_err}, mean_T={tot_mean_T:.4f}")

# Add final exit state (restored S0..S69 + 0 ancillas) as last snapshot!
final_q_full = sim.read_across_shots(all_q_arr)
cut_snapshots.append((10**9, pack_bool_rows(final_q_full)))

# ==============================================================================
# Step 3: Exact F2 Linear Deferred Phase-Repair Solver for EVERY pure-phase block!
# Check:
#   (a) Is q_hmr in linear span of final restored S0..S69 (+ constant 1)?
#   (b) Is q_hmr in linear span of ALL later checkpoints (+ constant 1)?
#   (c) Is q_hmr in linear span of the OTHER 899 qubits right at pre_hmr?
# ==============================================================================
def gf2_in_span(target_u64: np.ndarray, basis_rows: list[np.ndarray], basis_labels: list):
    """Test if target_u64 (16 uint64 = 1024 bits) is in F2 span of basis_rows; return subset of labels if YES!"""
    # Use Python big ints (1024-bit ints are blazing fast in CPython!)
    def to_int(u64):
        return int.from_bytes(u64.tobytes(), "little")

    t_int = to_int(target_u64)
    if t_int == 0:
        return True, []

    pivots = {}  # bit_pos -> (val_int, combo_mask_int)
    for idx, row in enumerate(basis_rows):
        v = to_int(row)
        c = 1 << idx
        while v:
            msb = v.bit_length() - 1
            if msb in pivots:
                pv, pc = pivots[msb]
                v ^= pv
                c ^= pc
            else:
                pivots[msb] = (v, c)
                break
    # Reduce t_int
    v = t_int
    c = 0
    while v:
        msb = v.bit_length() - 1
        if msb in pivots:
            pv, pc = pivots[msb]
            v ^= pv
            c ^= pc
        else:
            return False, None
    # Decode combo
    used = []
    m = c
    while m:
        lsb = m & -m
        used.append(basis_labels[lsb.bit_length() - 1])
        m ^= lsb
    return True, used

ALL_ONES_U64 = np.full(16, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)

# Build final S0..S69 basis once
syn_rows = [ALL_ONES_U64] + list(pack_bool_rows(input_syndromes))
syn_labels = ["CONST_1"] + [f"S{i//12}[{i%12}]" for i in range(840)]

# Pre-build incremental pivot tables for later checkpoints (from end backward!)
log("Running F2 linear deferred-repayment solver on all pure-phase blocks ...")
# Map cut_line -> snap
snap_by_cut = {L: arr for L, arr in cut_snapshots}
snap_cuts_sorted = sorted(snap_by_cut.keys())

for bi, info in enumerate(block_live):
    if not info:
        continue
    qv = hmr_q_vecs[bi]
    if qv is None:
        continue
    t_u64 = np.packbits(qv).view(np.uint64)
    # Test 1: final S0..S69 linear span
    in_syn, used_syn = gf2_in_span(t_u64, syn_rows, syn_labels)
    info["linear_in_final_S"] = in_syn
    info["linear_in_final_S_terms"] = len(used_syn) if in_syn else None

    # Test 2: linear span of ALL checkpoints AFTER pop_line (plus final S)
    # To keep fast, only add nonzero rows from up to 25 later cuts!
    later_cuts = [c for c in snap_cuts_sorted if c >= info["pop_line"] + 1]
    # Subsample if > 20 cuts
    if len(later_cuts) > 20:
        step = max(1, len(later_cuts) // 20)
        later_cuts = later_cuts[::step] + ([later_cuts[-1]] if later_cuts[-1] != later_cuts[::step][-1] else [])

    # Incremental pivot reduction directly on Python ints!
    def to_int(u64):
        return int.from_bytes(u64.tobytes(), "little")

    t_int = to_int(t_u64)
    pivots = {}
    all_ones_int = (1 << N_SHOTS) - 1
    pivots[N_SHOTS - 1] = (all_ones_int, [("CONST_1", 0)])
    found_later = (t_int == 0)
    later_terms = []
    if not found_later:
        # Check CONST_1 first
        if t_int == all_ones_int:
            found_later = True
            later_terms = [("CONST_1", 0)]
    if not found_later:
        # Collect unique basis vectors across later cuts
        basis_vecs = [all_ones_int]
        basis_lbls = [("CONST_1", 0)]
        piv = {N_SHOTS - 1: (all_ones_int, 1)}
        for cL in later_cuts:
            arr = snap_by_cut[cL]
            for q_i in range(NQ):
                v = to_int(arr[q_i])
                if v == 0:
                    continue
                idx = len(basis_vecs)
                c_mask = 1 << idx
                vv = v
                while vv:
                    msb = vv.bit_length() - 1
                    if msb in piv:
                        pv, pc = piv[msb]
                        vv ^= pv
                        c_mask ^= pc
                    else:
                        piv[msb] = (vv, c_mask)
                        basis_vecs.append(v)
                        basis_lbls.append((cL, q_i))
                        break
                if len(piv) == N_SHOTS:
                    break
            if len(piv) == N_SHOTS:
                break
        # Note: if len(piv) == 1024, any vector is in span over 1024 shots (overfit)!
        # So check span size! Only report genuine low-rank / exact fit if we hold out 256 shots for validation!
        # Wait: split 1024 shots into 768 TRAIN + 256 VALIDATION!!
        TRAIN_MASK = (1 << 768) - 1
        piv_tr = {}
        lbls_tr = []
        vecs_full = []
        for idx_b, (v_full, lbl) in enumerate(zip(basis_vecs, basis_lbls)):
            v_tr = v_full & TRAIN_MASK
            c_mask = 1 << len(vecs_full)
            vv = v_tr
            while vv:
                msb = vv.bit_length() - 1
                if msb in piv_tr:
                    pv, pc = piv_tr[msb]
                    vv ^= pv
                    c_mask ^= pc
                else:
                    piv_tr[msb] = (vv, c_mask)
                    vecs_full.append(v_full)
                    lbls_tr.append(lbl)
                    break
        # Solve on 768 TRAIN shots, then check EXACT agreement on the 256 HELD-OUT shots!!
        vv = t_int & TRAIN_MASK
        c_mask = 0
        ok_tr = True
        while vv:
            msb = vv.bit_length() - 1
            if msb in piv_tr:
                pv, pc = piv_tr[msb]
                vv ^= pv
                c_mask ^= pc
            else:
                ok_tr = False
                break
        if ok_tr:
            # Reconstruct on ALL 1024 shots and check held-out 256 shots!
            pred_full = 0
            used_lbls = []
            m = c_mask
            while m:
                lsb = m & -m
                j = lsb.bit_length() - 1
                pred_full ^= vecs_full[j]
                used_lbls.append(lbls_tr[j])
                m ^= lsb
            val_mismatch = ((pred_full ^ t_int) >> 768).bit_count()
            info["later_linear_train_ok"] = True
            info["later_linear_basis_rank_768"] = len(piv_tr)
            info["later_linear_heldout_mismatch_of_256"] = val_mismatch
            info["later_linear_terms_count"] = len(used_lbls)
            if val_mismatch == 0:
                info["later_linear_EXACT_MATCH"] = True
                info["later_linear_terms_sample"] = used_lbls[:20]
        else:
            info["later_linear_train_ok"] = False
            info["later_linear_basis_rank_768"] = len(piv_tr)

    if info.get("later_linear_EXACT_MATCH") or info.get("linear_in_final_S") or info["q_hmr_ones_of_1024"] == 0:
        log(f"  *** HIT Block[{bi:2d}] T_exec={info['mean_executed_T']:.2f}: "
            f"q_ones={info['q_hmr_ones_of_1024']}, in_S={info['linear_in_final_S']}, "
            f"later_EXACT={info.get('later_linear_EXACT_MATCH')} (terms={info.get('later_linear_terms_count')})")

out = {
    "n_shots": N_SHOTS,
    "final_check": {"val_err": val_err, "phase_err": phase_err, "mean_T": tot_mean_T},
    "blocks_count": len(block_live),
    "total_static_T_probed": sum(b["static_T"] for b in block_live if b),
    "total_exec_T_probed": sum(b["mean_executed_T"] for b in block_live if b),
    "blocks": block_live,
}
(WORK / "hmr_probe_report.json").write_text(json.dumps(out, indent=2))
print("\n=== HMR PROBE SUMMARY ===")
print(f"Probed {len(block_live)} blocks: total_static_T={out['total_static_T_probed']:,}, "
      f"total_exec_T={out['total_exec_T_probed']:.2f}")
for b in sorted([x for x in block_live if x], key=lambda x: -x["mean_executed_T"]):
    print(f"  [{b['block_idx']:2d}] {b['bit']:7s} stat={b['static_T']:3d} exec={b['mean_executed_T']:6.2f} "
          f"P(b)={b['P_bit_fired']:.3f} q1={b['q_hmr_ones_of_1024']:4d} chg={b['changed_qubits_count']:2d} "
          f"match={str(b['matches_hmr_kickback']):5s} inS={b.get('linear_in_final_S')} "
          f"later_val_err={b.get('later_linear_heldout_mismatch_of_256')}")
log("ALL DONE!")
