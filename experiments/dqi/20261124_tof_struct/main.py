"""Stage-exact profiler, condition-aware peephole scanner, bilinear block census, and salt-gamma-3 failure diagnosis for 4b572141."""
from __future__ import annotations

from collections import Counter, defaultdict
import concurrent.futures
import hashlib
import io
import json
import lzma
import multiprocessing as mp
from pathlib import Path
import shutil
import sys
import time
import zipfile

import numpy as np

WORK = Path("/kaggle/working")
TMP = Path("/tmp/dqi_struct")
TMP.mkdir(parents=True, exist_ok=True)

input_root = Path("/kaggle/input")
verifiers_dir = next(input_root.rglob("verify_submission_dqi.py")).parents[1]
kickmix_dir = verifiers_dir.parent / "kickmix"
sys.path.insert(0, str(kickmix_dir))
sys.path.insert(1, str(verifiers_dir))

import kickmix as km
from dqi import verify_submission_dqi as vdqi

EXPECTED_STOCK_SHA = "4b5721411adc239f61fc11c773a2358b75dfe7cb15586efae4f0459c77d77e52"
PAID_OPS = ("CCX", "CCZ", "CSWAP", "CCX_CARRY")
WRITE_OPS = {
    "X": (-1,), "CX": (-1,), "CCX": (-1,),
    "SWAP": (-2, -1), "CSWAP": (-2, -1), "R": (0,), "HMR": (0,),
    "Z": (), "CZ": (), "CCZ": (), "Z_POW": (), "NEG": (),
    "BIT_INVERT": (), "BIT_STORE0": (), "BIT_STORE1": (),
    "PUSH_CONDITION": (), "POP_CONDITION": (),
}


def find_tonylica_dqi_dir() -> Path:
    return next(p for p in input_root.rglob("dqi") if p.is_dir() and "quantum-ai-32-85306-task-generators" in p.as_posix())


def copy_d16_tables(dqi_dir: Path) -> None:
    d16 = dqi_dir / "d16"
    for p in sorted(d16.glob("*.tsv")):
        shutil.copy2(p, WORK / f"d16_{p.name}")


def build_named_stage_kmx(dqi_dir: Path) -> tuple[list[dict], Path]:
    """Assemble 4b572141 stage by stage using tonylica's stages.json so every stage has an exact name and boundary."""
    sys.path.insert(0, str(dqi_dir))
    from arithmetic import emit_product
    from selector import Classical, emit_lambda_phase, emit_selector, gauges

    stages_cfg = json.loads((dqi_dir / "stages.json").read_text())
    stage_dir = TMP / "stages"
    stage_dir.mkdir(parents=True, exist_ok=True)
    full_kmx = TMP / "full_4b572141.kmx"

    stage_files = []
    with full_kmx.open("wb") as full_out:
        for idx, st in enumerate(stages_cfg):
            if "field" in st:
                sname = f"{idx:02d}_field_{st['field']}"
            elif "kmx" in st:
                sname = f"{idx:02d}_" + Path(st["kmx"]).name.replace(".kmx.xz", "")
            else:
                sname = f"{idx:02d}_" + st["generate"]

            st_path = stage_dir / f"{sname}.kmx"
            with st_path.open("wb") as sout:
                if "field" in st:
                    for part in st["d16"]:
                        if "product" in part:
                            emit_product(sout, dqi_dir / part["product"])
                        else:
                            with lzma.open(dqi_dir / part["kmx"], "rb") as src:
                                shutil.copyfileobj(src, sout, length=1 << 20)
                elif "kmx" in st:
                    with lzma.open(dqi_dir / st["kmx"], "rb") as src:
                        shutil.copyfileobj(src, sout, length=1 << 20)
                elif st["generate"] == "lambda_selector":
                    emit_selector(sout)
                elif st["generate"] == "lambda_phase":
                    emit_lambda_phase(sout)
                elif st["generate"] == "restore_gauges":
                    gauges(Classical(sout), restore=True)

            with st_path.open("rb") as sin:
                shutil.copyfileobj(sin, full_out, length=1 << 20)
            stage_files.append({"idx": idx, "name": sname, "path": str(st_path), "bytes": st_path.stat().st_size})
    return stage_files, full_kmx


def parse_op(line: str):
    parts = line.split()
    if not parts:
        return None
    op = parts[0]
    if op in ("APPEND_TO_REGISTER", "REGISTER", "INFO_TAG", "SEMANTIC", "ANNOTATION"):
        return None
    cond = None
    args = parts[1:]
    if "if" in args:
        ci = args.index("if")
        cond = int(args[ci + 1][1:])
        args = args[:ci]
    qs = tuple(int(a[1:]) for a in args if a.startswith("q") and a[1:].isdigit())
    bs = tuple(int(a[1:]) for a in args if a.startswith("b") and a[1:].isdigit())
    return op, qs, bs, cond


def analyze_stages_and_peepholes(stage_files: list[dict]) -> dict:
    """Single-pass condition-aware static analysis + peephole scan across all named stages."""
    cond_stack: list[int] = []
    # Track last operation index touching each qubit, last write to each qubit, last write to each bit
    last_use_q: dict[int, int] = {}
    last_write_q: dict[int, int] = {}
    last_write_b: dict[int, int] = {}
    known_zero_q: set[int] = set()
    # Track fresh CCX product (a, b) -> (target, op_idx, cond_tuple) when target was known_zero before CCX
    fresh_ccx_prod: dict[tuple[int, int], tuple[int, int, tuple[int, ...]]] = {}

    # Track pending CCX(a,b,t) -> CZ(c,t) -> CCX(a,b,t) sandwiches
    pending_sand: dict[int, dict] = {}

    peephole_counts = Counter()
    peephole_samples: dict[str, list] = defaultdict(list)
    stage_summaries = []
    stage_samples_txt = []

    # Store ops in rolling ring for context
    from collections import deque
    op_ring = deque(maxlen=40)
    # Keep track of recent parsed ops (global_op_idx -> (op, qs, bs, cond, cond_tuple, stage_name, line))
    recent_ops: dict[int, tuple] = {}
    g_op = 0

    for st in stage_files:
        sname = st["name"]
        spath = Path(st["path"])
        op_counts = Counter()
        cond_paid = 0
        uncond_paid = 0
        st_samples = []
        # Check cond_depth at stage boundary
        entry_cond_depth = len(cond_stack)

        # Also count CXs before/after CCX inside this stage (simple bilinear signature)
        cx_run = 0
        ccx_after_cx = 0

        with spath.open("r", encoding="utf-8", errors="replace") as f:
            for raw in f:
                l = raw.rstrip("\r\n")
                parsed = parse_op(l)
                if parsed is None:
                    continue
                op, qs, bs, cond = parsed
                g_op += 1
                op_counts[op] += 1

                if len(st_samples) < 40 and op not in ("BIT_STORE0", "BIT_INVERT"):
                    st_samples.append(f"{g_op}: {l}")

                # Check condition stack BEFORE updating stack
                cur_conds = tuple(cond_stack) + ((cond,) if cond is not None else ())
                is_cond = len(cur_conds) > 0
                if op in PAID_OPS:
                    if is_cond:
                        cond_paid += 1
                    else:
                        uncond_paid += 1

                if op == "CX":
                    cx_run += 1
                elif op == "CCX":
                    if cx_run >= 4:
                        ccx_after_cx += 1
                    cx_run = 0
                elif op not in ("BIT_STORE0", "BIT_STORE1", "BIT_INVERT", "PUSH_CONDITION", "POP_CONDITION"):
                    cx_run = 0

                # --- Condition-aware peepholes ---
                # Helper: check if all condition bits in `c_tuple` are unmodified since `since_op`
                def conds_unmodified(c_tuple: tuple[int, ...], since_op: int) -> bool:
                    return all(last_write_b.get(cb, -1) < since_op for cb in c_tuple)

                # (R2) CCX a b t -> HMR t b_out (with same cond_tuple and a,b,t untouched in between)
                if op == "HMR" and len(qs) == 1 and len(bs) == 1:
                    t = qs[0]
                    prev_idx = last_use_q.get(t)
                    if prev_idx is not None and prev_idx in recent_ops:
                        p_op, p_qs, _, _, p_ctup, p_st, p_line = recent_ops[prev_idx]
                        if p_op == "CCX" and p_qs[2] == t and p_ctup == cur_conds:
                            a, b, _ = p_qs
                            if max(last_write_q.get(a, -1), last_write_q.get(b, -1)) < prev_idx and conds_unmodified(cur_conds, prev_idx):
                                key = f"R2_ccx_hmr@{sname}"
                                peephole_counts["R2_ccx_hmr"] += 1
                                peephole_counts[key] += 1
                                if len(peephole_samples["R2_ccx_hmr"]) < 15:
                                    peephole_samples["R2_ccx_hmr"].append({"stage": sname, "op1": prev_idx, "op2": g_op, "ccx": p_line, "hmr": l, "conds": cur_conds})

                # (R6) CCX a b t -> R t (unread before reset!)
                if op == "R" and len(qs) == 1:
                    t = qs[0]
                    prev_idx = last_use_q.get(t)
                    if prev_idx is not None and prev_idx in recent_ops:
                        p_op, p_qs, _, _, p_ctup, _, p_line = recent_ops[prev_idx]
                        if p_op == "CCX" and p_qs[2] == t and p_ctup == cur_conds and conds_unmodified(cur_conds, prev_idx):
                            peephole_counts["R6_ccx_r"] += 1
                            if len(peephole_samples["R6_ccx_r"]) < 15:
                                peephole_samples["R6_ccx_r"].append({"stage": sname, "op1": prev_idx, "op2": g_op, "ccx": p_line, "r": l})

                # (R3) CCX a b t -> CCX (same a,b or shared 1 control) on t (even under identical conds!)
                if op == "CCX" and len(qs) == 3:
                    a, b, t = qs
                    prev_idx = last_use_q.get(t)
                    if prev_idx is not None and prev_idx in recent_ops:
                        p_op, p_qs, _, _, p_ctup, p_st, p_line = recent_ops[prev_idx]
                        if p_op == "CCX" and p_qs[2] == t and p_ctup == cur_conds and conds_unmodified(cur_conds, prev_idx):
                            pa, pb, _ = p_qs
                            if max(last_write_q.get(pa, -1), last_write_q.get(pb, -1)) < prev_idx and max(last_write_q.get(a, -1), last_write_q.get(b, -1)) < prev_idx:
                                old_c = {pa, pb}
                                new_c = {a, b}
                                if old_c == new_c:
                                    peephole_counts["R3_ccx_cancel"] += 1
                                    if len(peephole_samples["R3_ccx_cancel"]) < 15:
                                        peephole_samples["R3_ccx_cancel"].append({"stage": sname, "op1": prev_idx, "op2": g_op, "g1": p_line, "g2": l})
                                elif len(old_c & new_c) == 1 and len(new_c | {t}) == 3:
                                    peephole_counts["R3_ccx_xor_factor"] += 1
                                    if len(peephole_samples["R3_ccx_xor_factor"]) < 15:
                                        peephole_samples["R3_ccx_xor_factor"].append({"stage": sname, "op1": prev_idx, "op2": g_op, "g1": p_line, "g2": l})

                # (R5) Fresh-zero CCX(a,b->t) followed by CCZ(a,b,c) or CCX(a,b,t2) while a,b,t unmodified
                if op in ("CCZ", "CCX") and len(qs) == 3:
                    pair = (min(qs[0], qs[1]), max(qs[0], qs[1]))
                    if pair in fresh_ccx_prod:
                        ft, fop, fctup = fresh_ccx_prod[pair]
                        if ft not in qs and fctup == cur_conds and max(last_write_q.get(pair[0], -1), last_write_q.get(pair[1], -1), last_write_q.get(ft, -1)) < fop and conds_unmodified(cur_conds, fop):
                            kind = "R5_fresh_ccx_ccz" if op == "CCZ" else "R5_fresh_ccx_ccx"
                            peephole_counts[kind] += 1
                            if len(peephole_samples[kind]) < 15:
                                peephole_samples[kind].append({"stage": sname, "fop": fop, "op2": g_op, "ft": ft, "g2": l})

                # (R1) Condition-safe CCX-CZ-CCX sandwich
                if op == "CCX" and len(qs) == 3:
                    a, b, t = qs
                    ab = (min(a, b), max(a, b))
                    cand = pending_sand.get(t)
                    if (cand is not None and cand["ab"] == ab and cand["cz"] is not None
                            and cand["conds"] == cur_conds
                            and max(last_write_q.get(a, -1), last_write_q.get(b, -1)) < cand["op1"]
                            and conds_unmodified(cur_conds, cand["op1"])):
                        peephole_counts["R1_sandwich_exact"] += 1
                        peephole_counts[f"R1_sandwich@{sname}"] += 1
                        if len(peephole_samples["R1_sandwich_exact"]) < 25:
                            peephole_samples["R1_sandwich_exact"].append({
                                "stage": sname, "op1": cand["op1"], "cz_op": cand["cz_op"], "op2": g_op,
                                "ccx": l, "cz": cand["cz_line"], "ccx_conds": cur_conds, "cz_conds": cand["cz_conds"],
                            })
                        pending_sand.pop(t, None)
                    else:
                        pending_sand[t] = {"ab": ab, "op1": g_op, "conds": cur_conds, "cz": None, "cz_op": None, "cz_line": None, "cz_conds": None}
                else:
                    for qi in qs:
                        if qi in pending_sand:
                            cand = pending_sand[qi]
                            if op == "CZ" and len(qs) == 2 and cand["cz"] is None and g_op - cand["op1"] <= 40:
                                other = qs[1] if qs[0] == qi else qs[0]
                                cand["cz"] = other
                                cand["cz_op"] = g_op
                                cand["cz_line"] = l
                                cand["cz_conds"] = cur_conds
                            else:
                                pending_sand.pop(qi, None)
                    for tk in list(pending_sand.keys()):
                        if g_op - pending_sand[tk]["op1"] > 40:
                            pending_sand.pop(tk, None)

                # Update known_zero_q and fresh_ccx_prod
                if op in ("R", "HMR") and len(qs) == 1 and not is_cond:
                    known_zero_q.add(qs[0])
                elif op == "CCX" and len(qs) == 3:
                    a, b, t = qs
                    if t in known_zero_q:
                        fresh_ccx_prod[(min(a, b), max(a, b))] = (t, g_op, cur_conds)
                    known_zero_q.discard(t)
                else:
                    for idx_w in WRITE_OPS.get(op, ()):
                        if 0 <= idx_w < len(qs) or idx_w < 0:
                            known_zero_q.discard(qs[idx_w])

                # Update condition stack & classical bit writes
                if op == "PUSH_CONDITION":
                    cbit = cond if cond is not None else bs[0]
                    cond_stack.append(cbit)
                elif op == "POP_CONDITION":
                    cond_stack.pop()
                elif op in ("BIT_INVERT", "BIT_STORE0", "BIT_STORE1", "HMR") and bs:
                    last_write_b[bs[-1]] = g_op

                # Update last_use_q and last_write_q
                for qi in qs:
                    last_use_q[qi] = g_op
                for idx_w in WRITE_OPS.get(op, ()):
                    qw = qs[idx_w]
                    last_write_q[qw] = g_op
                    # Invalidate any fresh_ccx_prod involving qw
                    for pk in [k for k, v in fresh_ccx_prod.items() if qw in k or v[0] == qw]:
                        fresh_ccx_prod.pop(pk, None)

                recent_ops[g_op] = (op, qs, bs, cond, cur_conds, sname, l)
                if len(recent_ops) > 200:
                    recent_ops.pop(next(iter(recent_ops)))

        paid_tot = sum(op_counts.get(p, 0) for p in PAID_OPS)
        stage_summaries.append({
            "idx": st["idx"],
            "name": sname,
            "entry_cond_depth": entry_cond_depth,
            "exit_cond_depth": len(cond_stack),
            "ops": sum(op_counts.values()),
            "static_paid": paid_tot,
            "cond_paid": cond_paid,
            "uncond_paid": uncond_paid,
            "CCX": op_counts.get("CCX", 0),
            "CCZ": op_counts.get("CCZ", 0),
            "CX": op_counts.get("CX", 0),
            "CZ": op_counts.get("CZ", 0),
            "HMR": op_counts.get("HMR", 0),
            "R": op_counts.get("R", 0),
            "SWAP": op_counts.get("SWAP", 0),
            "ccx_after_4cx": ccx_after_cx,
        })
        if st_samples:
            stage_samples_txt.append(f"=== {sname} (paid={paid_tot}, cond_paid={cond_paid}) ===\n" + "\n".join(st_samples))

    (WORK / "stage_samples.txt").write_text("\n\n".join(stage_samples_txt))
    return {
        "total_ops": g_op,
        "stages": stage_summaries,
        "peephole_counts": dict(peephole_counts),
        "peephole_samples": dict(peephole_samples),
    }


def dynamic_named_stage_profile(full_circuit: km.Circuit, stock_sha: str, stage_files: list[dict]) -> dict:
    # Coalesce consecutive stage files if any stage has non-zero exit_cond_depth, though check first
    # Note: registers stage (00_registers) has 0 ops; skip empty chunks
    stage_circuits = []
    for st in stage_files:
        # Read without REGISTER/APPEND lines
        lines = [l for l in Path(st["path"]).read_text(encoding="utf-8").splitlines() if l and not l.startswith(("APPEND", "REGISTER", "INFO_TAG"))]
        if not lines:
            continue
        tmp_p = TMP / f"clean_{st['idx']:02d}.kmx"
        tmp_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        sc = km.Circuit.from_file(str(tmp_p), format="kmx")
        tmp_p.unlink(missing_ok=True)
        stage_circuits.append((st["name"], sc))

    spec = vdqi.ProblemSpecDQI.benchmark_instance(num_shots=1024)
    syndrome_qubits, mbuc_bits, ancilla_qubits = vdqi.validate_registers(full_circuit, spec)
    s_arr, m_arr = km.array(syndrome_qubits), km.array(mbuc_bits)
    weight_probs = vdqi.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    tables = vdqi.FieldTables(km.GF2Field(spec.degree))
    base_seed = vdqi._initial_seed(stock_sha, "")
    seeds = np.random.SeedSequence(base_seed, pool_size=8).generate_state(8 * 4, dtype=np.uint64).reshape(-1, 2, 4)

    per_stage_toff = [0] * len(stage_circuits)
    for b_idx in range(4):
        rng_seed = int.from_bytes(seeds[b_idx, 0], "little")
        sim_seed = int.from_bytes(seeds[b_idx, 1], "little")
        rng = np.random.default_rng(rng_seed)
        syndromes, mbuc, _ = vdqi.sample_shots(spec, tables, rng, 256, weight_probs)
        sim = km.Simulator(batch_size=256, debug_print=False, counting_operations=True, seed=sim_seed)
        sim.use_same_registers_as(full_circuit)
        sim.write_across_shots(s_arr, vdqi.to_bits(syndromes, spec.degree))
        sim.write_across_shots(m_arr, vdqi.to_bits(mbuc, spec.degree))
        for si, (_, sc) in enumerate(stage_circuits):
            sim.clear_operation_statistics()
            sim.do(sc)
            per_stage_toff[si] += int(sim.operation_statistics().num_toffoli_like)

    return [
        {"name": name, "static_toffoli": int(sc.operation_statistics().num_toffoli_like), "mean_toffoli_1024": per_stage_toff[i] / 1024.0}
        for i, (name, sc) in enumerate(stage_circuits)
    ]


_GAMMA_FN = None
def _call_gamma(x):
    return _GAMMA_FN(x)


def diagnose_gamma3_failures(full_circuit: km.Circuit, stock_sha: str) -> list[dict]:
    """Locate and inspect the 3 failing shots of 4b572141 under salt-gamma-3."""
    spec = vdqi.ProblemSpecDQI.benchmark_instance()
    syndrome_qubits, mbuc_bits, ancilla_qubits = vdqi.validate_registers(full_circuit, spec)
    s_arr, m_arr = km.array(syndrome_qubits), km.array(mbuc_bits)
    weight_probs = vdqi.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    tables = vdqi.FieldTables(km.GF2Field(spec.degree))
    base_seed = vdqi._initial_seed(stock_sha, "salt-gamma-3")
    starts = range(0, spec.num_shots, 256)
    seeds = np.random.SeedSequence(base_seed, pool_size=8).generate_state(8 * len(starts), dtype=np.uint64).reshape(-1, 2, 4)

    global _GAMMA_FN
    def check_batch(bi: int):
        rng_seed = int.from_bytes(seeds[bi, 0], "little")
        sim_seed = int.from_bytes(seeds[bi, 1], "little")
        rng = np.random.default_rng(rng_seed)
        syndromes, mbuc, phases = vdqi.sample_shots(spec, tables, rng, 256, weight_probs)
        sim = km.Simulator(batch_size=256, debug_print=False, counting_operations=False, seed=sim_seed)
        sim.use_same_registers_as(full_circuit)
        inp_s = vdqi.to_bits(syndromes, spec.degree)
        sim.write_across_shots(s_arr, inp_s)
        sim.write_across_shots(m_arr, vdqi.to_bits(mbuc, spec.degree))
        sim.do(full_circuit)
        pf = sim.read_phase_flipped_across_shots()
        rd = sim.read_across_shots(s_arr) ^ inp_s
        jk = sim.read_across_shots(ancilla_qubits)
        ve = rd.any(axis=0) | jk.any(axis=0)
        pe = (pf ^ phases) & ~ve
        out = []
        for si in np.flatnonzero(ve | pe):
            rng2 = np.random.default_rng(rng_seed)
            weights = rng2.choice(len(weight_probs), size=256, p=weight_probs)
            out.append({
                "batch": int(bi), "shot": int(si), "global_shot": int(bi * 256 + si),
                "error_weight": int(weights[si]),
                "val_err": bool(ve[si]), "phase_err": bool(pe[si]),
                "num_syndrome_bit_diffs": int(rd[:, si].sum()),
                "num_nonzero_ancillas": int(jk[:, si].sum()),
            })
        return out

    _GAMMA_FN = check_batch
    hits = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("fork")) as pool:
        for res in pool.map(_call_gamma, range(len(starts))):
            hits.extend(res)
    _GAMMA_FN = None
    return hits


def main() -> None:
    t0 = time.time()
    dqi_dir = find_tonylica_dqi_dir()
    copy_d16_tables(dqi_dir)

    stage_files, full_kmx = build_named_stage_kmx(dqi_dir)
    print(f"assembled {len(stage_files)} stages in {time.time()-t0:.2f}s", flush=True)

    stock_zip = next(p for p in input_root.rglob("submission.zip") if "quantum-ai-32-85306-ready" in p.as_posix())
    kmb_path = TMP / "4b572141.kmb"
    with zipfile.ZipFile(stock_zip) as zf:
        with zf.open("dqi.kmb") as src, kmb_path.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 20)
    with kmb_path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == EXPECTED_STOCK_SHA
    full_circuit = km.Circuit.from_file(str(kmb_path), format="kmb")
    kmb_path.unlink(missing_ok=True)
    full_kmx.unlink(missing_ok=True)

    static_audit = analyze_stages_and_peepholes(stage_files)
    print("peepholes:", static_audit["peephole_counts"], flush=True)

    # Check if all stage boundaries have exit_cond_depth == 0 before dynamic profiling
    nonzero_boundaries = [s["name"] for s in static_audit["stages"] if s["exit_cond_depth"] != 0]
    print("nonzero cond boundaries:", nonzero_boundaries, flush=True)
    dyn_stages = dynamic_named_stage_profile(full_circuit, EXPECTED_STOCK_SHA, stage_files) if not nonzero_boundaries else []

    gamma3_fails = diagnose_gamma3_failures(full_circuit, EXPECTED_STOCK_SHA)
    print("gamma3 fails:", gamma3_fails, flush=True)

    out = {
        "stock_sha256": EXPECTED_STOCK_SHA,
        "static_audit": static_audit,
        "dynamic_stages_1024": dyn_stages,
        "gamma3_failing_shots": gamma3_fails,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (WORK / "struct_summary.json").write_text(json.dumps(out, indent=2))
    shutil.rmtree(TMP, ignore_errors=True)
    print("DONE in", out["elapsed_seconds"], "s", flush=True)


if __name__ == "__main__":
    main()
