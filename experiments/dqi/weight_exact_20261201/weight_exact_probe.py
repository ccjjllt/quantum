"""Weight-stratified (k=15..35 x 64 = 1344 shots) exact probe of ALL 36 return conditional blocks
(especially Block[30] b49186=402T, Block[32] b49183=205T, Block[23] b49227=209T, Block[18] b49185=205T)
+ F2 deferred linear repayment solver + block anatomy dump.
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
TMP = Path("/tmp/weight_exact")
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

# Discover ALL top-level conditional blocks with >= 10 Toffolis in lines >= 104,800,000
blocks = []
depth = 0
cur = None
recent_lines = collections.deque(maxlen=6)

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
                hmr_line = None
                hmr_q = None
                for prev_L, prev_s in reversed(recent_lines):
                    pp = prev_s.split()
                    if pp and pp[0] == "HMR" and len(pp) >= 3 and pp[2] == bit:
                        hmr_line = prev_L
                        hmr_q = int(pp[1][1:])
                        break
                cur = {
                    "push_line": L, "bit": bit, "hmr_line": hmr_line, "hmr_q": hmr_q,
                    "toff": 0, "ccx": 0, "ccz": 0, "cz": 0, "z": 0, "inner_hmr": 0,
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
                cur["toff"] += 1; cur["ccx"] += 1
            elif op == "CCZ":
                cur["toff"] += 1; cur["ccz"] += 1
            elif op == "CSWAP":
                cur["toff"] += 1
            elif op == "CZ":
                cur["cz"] += 1
            elif op == "Z":
                cur["z"] += 1
            elif op == "HMR":
                cur["inner_hmr"] += 1
        if depth == 0:
            recent_lines.append((L, s))

log(f"Found {len(blocks)} blocks (>=10T)")

# Also dump 250 lines BEFORE the 4 giant HMR blocks (18, 23, 30, 32) + their inner HMR/CCZ/CCX skeleton!
giant_4_ids = [i for i, b in enumerate(blocks) if b["toff"] >= 400]
log("Giant >=400T block indices:", [(i, blocks[i]["bit"], blocks[i]["toff"]) for i in giant_4_ids])
pre_dumps = {i: [] for i in giant_4_ids}
inner_skeleton = {i: [] for i in giant_4_ids}

with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if L < 115979000:
            continue
        for bi in giant_4_ids:
            b = blocks[bi]
            if b["push_line"] - 250 <= L <= b["push_line"] + 5:
                pre_dumps[bi].append((L, raw.strip()))
            elif b["push_line"] < L <= b["pop_line"]:
                s = raw.strip()
                op = s.split()[0] if s.split() else ""
                if op in ("HMR", "CCZ", "PUSH_CONDITION", "POP_CONDITION", "R") or (op == "CCX" and len(inner_skeleton[bi]) < 120):
                    if len(inner_skeleton[bi]) < 250:
                        inner_skeleton[bi].append((L, s))

# Build weight-stratified batch: k = 15..35, 64 shots per weight -> 21 * 64 = 1344 shots!
# Plus 256 natural DQI shots at the end -> 1600 shots total (multiple of 64!)
WEIGHTS_TESTED = list(range(15, 36))  # 21 weights
PER_W = 64
N_STRAT = len(WEIGHTS_TESTED) * PER_W  # 1344
N_NAT = 256
N_SHOTS = N_STRAT + N_NAT  # 1600 (1600 / 64 = 25 uint64 words!)

tables = dqi_ver.FieldTables(km.GF2Field(spec.degree))
rng = np.random.default_rng(20261201)
max_value = (1 << tables.degree) - 1
rows_exp = np.arange(1, spec.n + 1, dtype=np.int64)[:, None]

weights_arr = np.empty(N_SHOTS, dtype=np.int64)
for idx_w, w in enumerate(WEIGHTS_TESTED):
    weights_arr[idx_w * PER_W : (idx_w + 1) * PER_W] = w
weight_probs = dqi_ver.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
weights_arr[N_STRAT:] = rng.choice(len(weight_probs), size=N_NAT, p=weight_probs)

mbuc = rng.integers(0, max_value, size=(N_SHOTS, spec.m), endpoint=True, dtype=np.int64)
syndromes = np.zeros((N_SHOTS, spec.n), dtype=np.int64)
phases = np.zeros(N_SHOTS, dtype=bool)
for shot in range(N_SHOTS):
    k = int(weights_arr[shot])
    if k > 0:
        pos = rng.choice(spec.m, size=k, replace=False)
        vals = rng.integers(1, max_value, size=k, endpoint=True, dtype=np.int64)
        exps = (tables.log[vals][None, :] + rows_exp * pos[None, :]) % tables.order
        syndromes[shot] = np.bitwise_xor.reduce(tables.antilog[exps], axis=1)
        phases[shot] = sum(int(x).bit_count() for x in vals & mbuc[shot, pos]) & 1 == 1

input_syndromes = np.ascontiguousarray(dqi_ver.to_bits(syndromes, spec.degree))
input_mbuc = np.ascontiguousarray(dqi_ver.to_bits(mbuc, spec.degree))

# Cut points
cut_meta = {}
for i, b in enumerate(blocks):
    pre_hmr = b["hmr_line"] if b["hmr_line"] is not None else b["push_line"]
    cut_meta.setdefault(pre_hmr, []).append(("pre_hmr", i))
    if b["hmr_line"] is not None:
        cut_meta.setdefault(b["push_line"], []).append(("pre_push", i))
    cut_meta.setdefault(b["pop_line"] + 1, []).append(("post_pop", i))

# Add 15 checkpoints between 123.5M and 131.5M
extra_targets = list(range(123500000, 132000000, 600000))
extra_idx = 0
depth = 0
with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if L < 123499000:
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
log(f"Running {N_SHOTS} shots (64 each of k=15..35 + 256 natural DQI) across {len(cuts)} cuts ...")

# Register header circuit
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


def run_seg(seg_file: Path):
    if seg_file.stat().st_size == 0:
        return
    c = km.Circuit.from_file(str(seg_file), format="kmx")
    sim.do(c)
    del c
    gc.collect()


def pack_rows_u64(arr_bool: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(arr_bool, dtype=np.uint8)
    packed = np.packbits(a, axis=1)
    return np.ascontiguousarray(packed).view(np.uint64)


block_live = [{} for _ in blocks]
cut_snapshots = []  # (cut_line, (900, 25) uint64)
pre_q_states = {}
pre_phases = {}
pre_toffs = {}
hmr_q_vecs = {}
bit_vecs = {}
phase_diff_vecs = {}

seg_path = TMP / "seg.kmx"
cut_ptr = 0
next_cut = cuts[0] if cuts else (1 << 60)

out_f = seg_path.open("w")
with open(kmx_3fb) as f:
    for L, line in enumerate(f):
        if L == next_cut:
            out_f.close()
            run_seg(seg_path)
            cur_T = int(sim.operation_statistics().num_toffoli_like)
            cur_phase = sim.read_phase_flipped_across_shots().copy()
            cur_q = sim.read_across_shots(all_q_arr)

            tags = sorted(cut_meta[L], key=lambda x: {"post_pop": 0, "checkpoint": 1, "pre_hmr": 2, "pre_push": 3}[x[0]])
            if any(t[0] in ("post_pop", "checkpoint", "pre_hmr") for t in tags):
                cut_snapshots.append((L, pack_rows_u64(cur_q)))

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
                    phase_diff_vecs[bi] = ph_diff
                    bv = bit_vecs[bi]
                    qv = hmr_q_vecs[bi]
                    delta_T_mean = (cur_T - t0) / N_SHOTS

                    # Per-weight breakdown of q_hmr == 1 and phase_diff == 1!
                    by_w = {}
                    for idx_w, w in enumerate(WEIGHTS_TESTED):
                        sl = slice(idx_w * PER_W, (idx_w + 1) * PER_W)
                        q_cnt = int(qv[sl].sum()) if qv is not None else -1
                        ph_cnt = int(ph_diff[sl].sum())
                        b_cnt = int(bv[sl].sum())
                        by_w[str(w)] = {"q1": q_cnt, "ph": ph_cnt, "b1": b_cnt}

                    nat_q1 = int(qv[N_STRAT:].sum()) if qv is not None else -1
                    nat_ph = int(ph_diff[N_STRAT:].sum())
                    # Check weight >= 18 totals!
                    ge18_sl = slice(3 * PER_W, N_STRAT)  # k=18..35 (18*64 = 1152 shots!)
                    ge18_q1 = int(qv[ge18_sl].sum()) if qv is not None else -1
                    ge18_ph = int(ph_diff[ge18_sl].sum())

                    block_live[bi] = {
                        "block_idx": bi,
                        "push_line": b["push_line"],
                        "pop_line": b["pop_line"],
                        "bit": b["bit"],
                        "hmr_q": b["hmr_q"],
                        "static_T": b["toff"],
                        "mean_T_all": delta_T_mean,
                        "changed_q_all": len(changed_qs),
                        "changed_q_ge18": int((cur_q[:, ge18_sl] ^ q0[:, ge18_sl]).any(axis=1).sum()),
                        "ge18_q1_of_1152": ge18_q1,
                        "ge18_ph_of_1152": ge18_ph,
                        "nat_q1_of_256": nat_q1,
                        "nat_ph_of_256": nat_ph,
                        "matches_kickback_all": bool(np.array_equal(ph_diff, bv & qv)) if qv is not None else None,
                        "matches_kickback_ge18": bool(np.array_equal(ph_diff[ge18_sl], (bv & qv)[ge18_sl])) if qv is not None else None,
                        "by_weight": by_w,
                    }
                    if b["toff"] >= 27:
                        w_str = " ".join(f"{w}:{by_w[str(w)]['q1'] if qv is not None else by_w[str(w)]['ph']}" for w in WEIGHTS_TESTED)
                        log(f"  Block[{bi:2d}] {b['bit']:7s} T={b['toff']:3d} chg18={block_live[bi]['changed_q_ge18']:2d} "
                            f"ge18(q1={ge18_q1},ph={ge18_ph}) | {w_str}")

            cut_ptr += 1
            next_cut = cuts[cut_ptr] if cut_ptr < len(cuts) else (1 << 60)
            out_f = seg_path.open("w")
        if L > 60000 or not (line.startswith("APPEND_TO_REGISTER") or line.startswith("REGISTER")):
            out_f.write(line)

out_f.close()
run_seg(seg_path)

# Check exact pass/fail by weight k=15..35!
final_phase = sim.read_phase_flipped_across_shots()
final_syn = sim.read_across_shots(syndrome_array)
final_anc = sim.read_across_shots(ancilla_qubits)
val_err_shot = (final_syn ^ input_syndromes).any(axis=0) | final_anc.any(axis=0)
phase_err_shot = (final_phase ^ phases) & ~val_err_shot

pass_by_weight = {}
for idx_w, w in enumerate(WEIGHTS_TESTED):
    sl = slice(idx_w * PER_W, (idx_w + 1) * PER_W)
    ve = int(val_err_shot[sl].sum())
    pe = int(phase_err_shot[sl].sum())
    pass_by_weight[str(w)] = {"shots": PER_W, "val_err": ve, "phase_err": pe, "pass": PER_W - ve - pe}
nat_ve = int(val_err_shot[N_STRAT:].sum())
nat_pe = int(phase_err_shot[N_STRAT:].sum())
log("PASS/FAIL BY WEIGHT (k=15..35, 64 shots each):")
for w in WEIGHTS_TESTED:
    r = pass_by_weight[str(w)]
    log(f"  k={w:2d}: pass={r['pass']:2d}/64  val_err={r['val_err']:2d}  phase_err={r['phase_err']:2d}")
log(f"Natural 256 shots: val_err={nat_ve}, phase_err={nat_pe}")

# Add final exit state
final_q_full = sim.read_across_shots(all_q_arr)
cut_snapshots.append((10**9, pack_rows_u64(final_q_full)))

# ==============================================================================
# F2 Linear Deferred-Repayment Solver on ALL weight>=18 passing shots (1152+256 = 1408 shots, train=1024, val=384!)
# ==============================================================================
# Restrict to shots idx >= 3*PER_W (k >= 18) where val_err == 0!
pass_idx = np.flatnonzero((np.arange(N_SHOTS) >= 3 * PER_W) & (~val_err_shot))
M = len(pass_idx)
M_TR = min(1024, M - 256)
log(f"Running F2 linear deferred-repayment solver on {M} passing k>=18 shots (train={M_TR}, val={M-M_TR}) ...")


def bits_to_int(bool_vec: np.ndarray) -> int:
    # Fast conversion of bool array of length M to Python int
    b = np.packbits(np.ascontiguousarray(bool_vec, dtype=np.uint8), bitorder="little").tobytes()
    return int.from_bytes(b, "little")


# Unpack cut_snapshots only on pass_idx? Even faster: unpack -> select pass_idx -> bits_to_int!
def snap_to_ints(packed_900x25: np.ndarray) -> list[int]:
    unp = np.unpackbits(packed_900x25.view(np.uint8), axis=1)[:, :N_SHOTS][:, pass_idx]
    b = np.packbits(np.ascontiguousarray(unp, dtype=np.uint8), axis=1, bitorder="little")
    return [int.from_bytes(row.tobytes(), "little") for row in b]


ALL_ONES_M = (1 << M) - 1
TRAIN_MASK_M = (1 << M_TR) - 1

syn_ints = [ALL_ONES_M] + [bits_to_int(input_syndromes[i, pass_idx]) for i in range(840)]
syn_lbls = ["CONST_1"] + [f"S{i//12}[{i%12}]" for i in range(840)]

def solve_f2_linear(target_int: int, vecs: list[int], lbls: list):
    if target_int == 0:
        return {"exact": True, "terms": 0, "val_err": 0, "basis_rank": 0}
    piv = {}
    used_vecs = []
    used_lbls = []
    for v_full, lb in zip(vecs, lbls):
        v_tr = v_full & TRAIN_MASK_M
        c_mask = 1 << len(used_vecs)
        vv = v_tr
        while vv:
            msb = vv.bit_length() - 1
            if msb in piv:
                pv, pc = piv[msb]
                vv ^= pv; c_mask ^= pc
            else:
                piv[msb] = (vv, c_mask)
                used_vecs.append(v_full)
                used_lbls.append(lb)
                break
        if len(piv) == M_TR:
            break
    vv = target_int & TRAIN_MASK_M
    c_mask = 0
    while vv:
        msb = vv.bit_length() - 1
        if msb in piv:
            pv, pc = piv[msb]
            vv ^= pv; c_mask ^= pc
        else:
            return {"exact": False, "train_ok": False, "basis_rank": len(piv)}
    pred = 0
    terms = []
    m = c_mask
    while m:
        lsb = m & -m
        j = lsb.bit_length() - 1
        pred ^= used_vecs[j]
        terms.append(used_lbls[j])
        m ^= lsb
    val_err = ((pred ^ target_int) >> M_TR).bit_count()
    return {"exact": val_err == 0, "train_ok": True, "val_err": val_err, "val_total": M - M_TR,
            "terms": len(terms), "basis_rank": len(piv), "sample_terms": terms[:15] if val_err == 0 else []}

# Pre-convert cut snapshots on pass_idx
snap_ints_by_cut = {cL: snap_to_ints(arr) for cL, arr in cut_snapshots}
snap_cuts_sorted = sorted(snap_ints_by_cut.keys())

for bi, info in enumerate(block_live):
    if not info:
        continue
    # Test BOTH q_hmr (for direct HMR blocks) AND phase_diff (for ALL pure-phase blocks like 27T!)
    qv = hmr_q_vecs[bi]
    if qv is not None:
        t_int = bits_to_int(qv[pass_idx])
    elif info["changed_q_ge18"] == 0:
        t_int = bits_to_int(phase_diff_vecs[bi][pass_idx])
    else:
        continue
    res_syn = solve_f2_linear(t_int, syn_ints, syn_lbls)
    info["linear_in_final_S"] = res_syn
    # Also check linear in ALL later checkpoints (up to 15 cuts after pop_line)
    later_cuts = [c for c in snap_cuts_sorted if c >= info["pop_line"] + 1]
    if len(later_cuts) > 12:
        step = max(1, len(later_cuts) // 12)
        later_cuts = later_cuts[::step] + ([later_cuts[-1]] if later_cuts[-1] != later_cuts[::step][-1] else [])
    later_vecs = [ALL_ONES_M]
    later_lbls = [("CONST_1", 0)]
    for cL in later_cuts:
        for qi, vi in enumerate(snap_ints_by_cut[cL]):
            if vi:
                later_vecs.append(vi)
                later_lbls.append((cL, qi))
    res_later = solve_f2_linear(t_int, later_vecs, later_lbls)
    info["linear_in_later_cuts"] = res_later
    if res_syn["exact"] or res_later["exact"]:
        log(f"  *** EXACT LINEAR HIT Block[{bi:2d}] T={info['static_T']}: inS={res_syn['exact']} later={res_later['exact']} terms={res_later.get('terms')}")

report = {
    "weights_tested": WEIGHTS_TESTED,
    "pass_by_weight": pass_by_weight,
    "natural_256": {"val_err": nat_ve, "phase_err": nat_pe},
    "blocks": block_live,
    "giant_4_pre_dumps": {str(k): v for k, v in pre_dumps.items()},
    "giant_4_inner_skeleton": {str(k): v for k, v in inner_skeleton.items()},
}
(WORK / "weight_exact_report.json").write_text(json.dumps(report, indent=2))

# Save compact packed snapshot bundle (~4 MB compressed) for offline / Colab T4 quadratic & cubic quotient-space solvers!
snap_lines = np.array([cL for cL, _ in cut_snapshots], dtype=np.int64)
snap_arr = np.stack([arr for _, arr in cut_snapshots], axis=0)  # (num_cuts, 900, 25) uint64
hmr_q_arr = np.zeros((len(blocks), N_SHOTS // 64), dtype=np.uint64)
hmr_q_valid = np.zeros(len(blocks), dtype=np.bool_)
ph_diff_arr = np.zeros((len(blocks), N_SHOTS // 64), dtype=np.uint64)
bit_arr = np.zeros((len(blocks), N_SHOTS // 64), dtype=np.uint64)
for bi in range(len(blocks)):
    if hmr_q_vecs.get(bi) is not None:
        hmr_q_arr[bi] = pack_rows_u64(hmr_q_vecs[bi][None, :])[0]
        hmr_q_valid[bi] = True
    if bi in phase_diff_vecs:
        ph_diff_arr[bi] = pack_rows_u64(phase_diff_vecs[bi][None, :])[0]
    if bi in bit_vecs:
        bit_arr[bi] = pack_rows_u64(bit_vecs[bi][None, :])[0]

np.savez_compressed(
    WORK / "hmr_snapshots.npz",
    weights_arr=weights_arr,
    val_err_shot=val_err_shot,
    phase_err_shot=phase_err_shot,
    input_syndromes_u64=pack_rows_u64(input_syndromes),
    snap_lines=snap_lines,
    snap_arr=snap_arr,
    hmr_q_arr=hmr_q_arr,
    hmr_q_valid=hmr_q_valid,
    ph_diff_arr=ph_diff_arr,
    bit_arr=bit_arr,
)
log(f"Saved weight_exact_report.json + hmr_snapshots.npz ({(WORK / 'hmr_snapshots.npz').stat().st_size / 1e6:.2f} MB)! ALL DONE!")
