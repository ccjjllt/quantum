"""Wave-2 Feasibility & Error-Elimination Audit on 3fb3bafb:
1. EXACT target-wire & liveness check of all 6 groups of 7 shared-scalar GF(2^24) multiplies
   ([89.92M..90.89M] and [117.67M..122.71M]) — can we batch any group of 7 into R_{24}(7)=660 (-33 CCX each)
   within 900Q? Also check ALL 64 pairs of shared-scalar GF(2^24) and ALL 149 70-T rounds!
2. EXACT root-cause forensics of the ~1.40 value errors / 102,400 shots in 3fb3bafb (= +1,800 T/shot
   expected multi-salt cost penalty!!):
   - Find the exact failing shot(s) in default salt "" (1 error) and "draw-01" (1 error) of 3fb3bafb!
   - Print their exact error weight k, failing syndrome/ancilla qubits, and check whether ANY of the 10
     public gate rewrites (goodpjw 8 zero-test cuts, evgendvorkin CCZ->CZ, ozertuu deleted CCZ) or a single
     unguarded zero-divisor caused them!
3. EXACT anatomy of Konrad's classical selector [0 .. 82,302,074) in 3fb3bafb (op counts, anchor loop,
   LAMBDA/MU classical bit IDs) to design a fast K=16..32 anchor classical selector (-4..-7 T/shot free!).
"""
import collections
import gc
import glob
import hashlib
import json
import lzma
import shutil
import sys
import time
from pathlib import Path

T0 = time.time()
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
TMP = Path("/tmp/w2_feas")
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
sha_3fb = hashlib.file_digest(open(kmb_3fb, "rb"), "sha256").hexdigest()
log(f"Loaded 3fb3bafb: Q={NQ}, B={NB}, sha={sha_3fb}")

# ==============================================================================
# PART 2 (FIRST, WHILE circ IS IN RAM!): FIND THE EXACT FAILING SHOTS OF 3fb3bafb!
# ==============================================================================
spec = dqi_ver.ProblemSpecDQI.benchmark_instance(num_shots=102400)
syndrome_qubits, mbuc_bits, ancilla_qubits = dqi_ver.validate_registers(circ, spec)
syndrome_array, mbuc_array = km.array(syndrome_qubits), km.array(mbuc_bits)
weight_probs = dqi_ver.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
tables = dqi_ver.FieldTables(km.GF2Field(spec.degree))

def find_failing_shots_for_salt(salt: str, max_find: int = 3):
    base_seed = dqi_ver._initial_seed(sha_3fb, salt)
    bs = 256
    starts = list(range(0, spec.num_shots, bs))
    seeds = np.random.SeedSequence(base_seed, pool_size=8).generate_state(8 * len(starts), dtype=np.uint64).reshape(-1, 2, 4)
    found = []
    # Run in parallel using 4 workers? Just check sequentially or with fork pool!
    # Wait: verify_submission_dqi runs 400 batches in 120s with 4 workers -> ~0.3s/batch!
    # Let's use dqi_ver._run_parallel to find failing batch indices across ALL 400 batches in ~115s, OR
    # check default salt "" (1 error) using 4 workers in ~115s!
    def check_batch(idx):
        rng_seed = int.from_bytes(seeds[idx, 0], "little")
        sim_seed = int.from_bytes(seeds[idx, 1], "little")
        rng = np.random.default_rng(rng_seed)
        # Replicate sample_shots WITH exact error weight k & positions & values!
        max_value = (1 << tables.degree) - 1
        weights = rng.choice(len(weight_probs), size=bs, p=weight_probs)
        mbuc = rng.integers(0, max_value, size=(bs, spec.m), endpoint=True, dtype=np.int64)
        syndromes = np.zeros((bs, spec.n), dtype=np.int64)
        phases = np.zeros(bs, dtype=bool)
        rows = np.arange(1, spec.n + 1, dtype=np.int64)[:, None]
        err_details = {}
        for shot in np.flatnonzero(weights):
            k = int(weights[shot])
            pos = rng.choice(spec.m, size=k, replace=False)
            vals = rng.integers(1, max_value, size=k, endpoint=True, dtype=np.int64)
            exps = (tables.log[vals][None, :] + rows * pos[None, :]) % tables.order
            syndromes[shot] = np.bitwise_xor.reduce(tables.antilog[exps], axis=1)
            phases[shot] = sum(int(x).bit_count() for x in vals & mbuc[shot, pos]) & 1 == 1
            err_details[int(shot)] = (k, pos.tolist(), vals.tolist())
        sim = km.Simulator(batch_size=bs, debug_print=False, counting_operations=False, seed=sim_seed)
        sim.use_same_registers_as(circ)
        in_syn = dqi_ver.to_bits(syndromes, spec.degree)
        sim.write_across_shots(syndrome_array, in_syn)
        sim.write_across_shots(mbuc_array, dqi_ver.to_bits(mbuc, spec.degree))
        sim.do(circ)
        ph_flip = sim.read_phase_flipped_across_shots()
        reg_diff = sim.read_across_shots(syndrome_array) ^ in_syn
        junk = sim.read_across_shots(ancilla_qubits)
        v_bad = reg_diff.any(axis=0) | junk.any(axis=0)
        p_bad = (ph_flip ^ phases) & ~v_bad
        hits = []
        for s in np.flatnonzero(v_bad | p_bad):
            s = int(s)
            k, pos, vals = err_details.get(s, (0, [], []))
            bad_syn_qs = [int(str(syndrome_qubits[i])[1:]) for i in np.flatnonzero(reg_diff[:, s])]
            bad_anc_qs = [int(str(ancilla_qubits[i])[1:]) for i in np.flatnonzero(junk[:, s])]
            # Also check if re-running with DIFFERENT sim_seed (different HMR outcomes!) still fails!
            hits.append({
                "salt": salt, "batch": idx, "shot": s, "global_shot": idx * bs + s,
                "k": k, "val_err": bool(v_bad[s]), "ph_err": bool(p_bad[s]),
                "n_bad_syn": len(bad_syn_qs), "n_bad_anc": len(bad_anc_qs),
                "bad_anc_qs": bad_anc_qs[:20],
                "rng_seed": rng_seed, "sim_seed": sim_seed,
                "pos": pos, "vals": vals,
            })
        return hits

    res = dqi_ver._run_parallel(check_batch, list(range(len(starts))), max_workers=4)
    for hlist in res:
        found.extend(hlist)
    return found

log("Running 4-worker exact forensics on default salt '' (102,400 shots) + 'draw-02' (102,400 shots, 2 errs)...")
fails_0 = find_failing_shots_for_salt("")
log(f"Salt '' fails ({len(fails_0)}):", [{k: v for k, v in x.items() if k not in ("pos", "vals")} for x in fails_0])
fails_2 = find_failing_shots_for_salt("draw-02")
log(f"Salt 'draw-02' fails ({len(fails_2)}):", [{k: v for k, v in x.items() if k not in ("pos", "vals")} for x in fails_2])

# For each found failing shot, re-run with 8 DIFFERENT sim_seeds (different HMR coins) and 4 DIFFERENT mbuc masks
# to test whether the failure is:
#  (A) Deterministic in the SYNDROME (e.g., zero-divisor / k<=17 / RS geometry -> fails 8/8 HMR seeds & 4/4 mbuc!)
#  (B) Dependent on HMR coin flips (e.g., evgendvorkin / goodpjw conditional cut -> fails ~50% of HMR seeds!)
#  (C) Dependent on MBUC gauge (fails only for certain mbuc -> avoidable by classical selector!)
all_fails = fails_0 + fails_2
fail_retests = []
for fitem in all_fails:
    k, pos, vals = fitem["k"], fitem["pos"], fitem["vals"]
    rows = np.arange(1, spec.n + 1, dtype=np.int64)[:, None]
    syn = np.zeros((1, spec.n), dtype=np.int64)
    if k > 0:
        pa = np.array(pos, dtype=np.int64); va = np.array(vals, dtype=np.int64)
        exps = (tables.log[va][None, :] + rows * pa[None, :]) % tables.order
        syn[0] = np.bitwise_xor.reduce(tables.antilog[exps], axis=1)
    # Test 8 HMR seeds with 8 random MBUCs!
    rng_t = np.random.default_rng(999)
    mbucs = rng_t.integers(0, (1 << spec.degree) - 1, size=(8, spec.m), endpoint=True, dtype=np.int64)
    syns8 = np.repeat(syn, 8, axis=0)
    phs8 = np.array([
        (sum(int(x).bit_count() for x in np.array(vals) & mbucs[i, pos]) & 1 == 1) if k > 0 else False
        for i in range(8)
    ], dtype=bool)
    sim = km.Simulator(batch_size=8, debug_print=False, counting_operations=False, seed=123456)
    sim.use_same_registers_as(circ)
    in_s = dqi_ver.to_bits(syns8, spec.degree)
    sim.write_across_shots(syndrome_array, in_s)
    sim.write_across_shots(mbuc_array, dqi_ver.to_bits(mbucs, spec.degree))
    sim.do(circ)
    rd = (sim.read_across_shots(syndrome_array) ^ in_s).any(axis=0)
    jk = sim.read_across_shots(ancilla_qubits).any(axis=0)
    pf = (sim.read_phase_flipped_across_shots() ^ phs8) & ~(rd | jk)
    retest = {
        "salt": fitem["salt"], "global_shot": fitem["global_shot"], "k": k,
        "retest_val_err_out_of_8": int((rd | jk).sum()),
        "retest_ph_err_out_of_8": int(pf.sum()),
    }
    fail_retests.append(retest)
    log("Fail retest (8 fresh HMR+MBUC):", retest)

# Now export KMX for Part 1 & Part 3!
circ.to_file(str(kmx_3fb), format="kmx")
del circ
gc.collect()

# ==============================================================================
# PART 1: EXACT TARGET WIRES OF THE 7-ITERATION GF(2^24) SHARED-SCALAR GROUPS!
# ==============================================================================
starts_fwd = [89928084, 90043620, 90208694, 90380682, 90546298, 90713110, 90882932]
starts_rev = [117679377, 117932723, 118182711, 118430912, 118681134, 118932879, 122634059]
all_s = set(starts_fwd + starts_rev)

target_wires_by_start = {s: set() for s in all_s}
in_r = None
ccx_left = 0
# Also scan Konrad's classical prefix [0 .. 82,302,074)!
prefix_op_hist = collections.Counter()
prefix_push_cnt = 0
prefix_max_bit = 0
last_50_prefix = []

with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if L < 82302074:
            p = raw.split()
            if p:
                prefix_op_hist[p[0]] += 1
                if p[0] == "PUSH_CONDITION": prefix_push_cnt += 1
                for tok in p[1:]:
                    if tok.startswith("b") and tok[1:].isdigit():
                        v = int(tok[1:])
                        if v > prefix_max_bit: prefix_max_bit = v
                if L >= 82302020:
                    last_50_prefix.append((L, raw.strip()))
            continue
        if L in all_s:
            in_r = L
            ccx_left = 99
        if in_r is not None:
            p = raw.split()
            if p and p[0] == "CCX":
                target_wires_by_start[in_r].add(int(p[3][1:]))
                ccx_left -= 1
                if ccx_left == 0:
                    in_r = None

fwd_sets = [sorted(target_wires_by_start[s]) for s in starts_fwd]
rev_sets = [sorted(target_wires_by_start[s]) for s in starts_rev]
fwd_union = set().union(*fwd_sets)
rev_union = set().union(*rev_sets)
log(f"FWD 7-iter target wires: per_iter={[len(x) for x in fwd_sets]}, union={len(fwd_union)}")
log(f"REV 7-iter target wires: per_iter={[len(x) for x in rev_sets]}, union={len(rev_union)}")
log(f"Konrad prefix [0..82.3M]: op_hist={dict(prefix_op_hist)}, max_bit={prefix_max_bit}")

out = {
    "fails_salt_default": [{k: v for k, v in x.items() if k not in ("pos", "vals")} for x in fails_0],
    "fails_salt_draw02": [{k: v for k, v in x.items() if k not in ("pos", "vals")} for x in fails_2],
    "fail_retests": fail_retests,
    "fwd7_target_lens": [len(x) for x in fwd_sets],
    "fwd7_target_union_len": len(fwd_union),
    "rev7_target_lens": [len(x) for x in rev_sets],
    "rev7_target_union_len": len(rev_union),
    "prefix_op_hist": dict(prefix_op_hist),
    "prefix_max_bit": prefix_max_bit,
    "last_50_prefix": last_50_prefix,
}
(WORK / "wave2_feasibility_report.json").write_text(json.dumps(out, indent=2))
log("DONE! Wrote wave2_feasibility_report.json")
