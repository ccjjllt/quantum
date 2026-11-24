"""Diagnose w<=17 + gamma3 w=27 failures and analyze exact bilinear/algorithmic structure of 4b572141."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import lzma
from pathlib import Path
import shutil
import sys
import time
import zipfile

import numpy as np

WORK = Path("/kaggle/working")
TMP = Path("/tmp/dqi_bilin")
TMP.mkdir(parents=True, exist_ok=True)

input_root = Path("/kaggle/input")
verifiers_dir = next(input_root.rglob("verify_submission_dqi.py")).parents[1]
kickmix_dir = verifiers_dir.parent / "kickmix"
sys.path.insert(0, str(kickmix_dir))
sys.path.insert(1, str(verifiers_dir))

import kickmix as km
from dqi import verify_submission_dqi as vdqi

EXPECTED_STOCK_SHA = "4b5721411adc239f61fc11c773a2358b75dfe7cb15586efae4f0459c77d77e52"
PAID_OPS = {"CCX", "CCZ", "CSWAP", "CCX_CARRY"}
META_OPS = ("APPEND_TO_REGISTER", "REGISTER", "INFO_TAG", "SEMANTIC", "ANNOTATION")


def find_tonylica_dqi_dir() -> Path:
    return next(p for p in input_root.rglob("dqi") if p.is_dir() and "quantum-ai-32-85306-task-generators" in p.as_posix())


def build_named_stage_kmx(dqi_dir: Path) -> list[dict]:
    """Assemble 4b572141 stage-by-stage using tonylica stages.json."""
    sys.path.insert(0, str(dqi_dir))
    from arithmetic import emit_product
    from selector import Classical, emit_lambda_phase, emit_selector, gauges

    stages_cfg = json.loads((dqi_dir / "stages.json").read_text())
    stage_dir = TMP / "stages"
    stage_dir.mkdir(parents=True, exist_ok=True)

    stage_files = []
    g_offset = 0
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

        n_ops = 0
        with st_path.open("r", encoding="utf-8", errors="replace") as f:
            for raw in f:
                s = raw.strip()
                if s and not s.startswith(META_OPS):
                    n_ops += 1
        stage_files.append({
            "idx": idx,
            "name": sname,
            "path": str(st_path),
            "start": g_offset,
            "end": g_offset + n_ops,
            "n_ops": n_ops,
        })
        g_offset += n_ops
    return stage_files


def parse_kmx_line(line: str):
    parts = line.split()
    if not parts or parts[0] in META_OPS:
        return None
    op = parts[0]
    cond = None
    args = parts[1:]
    if "if" in args:
        ci = args.index("if")
        cond = int(args[ci + 1][1:])
        args = args[:ci]
    qs = tuple(int(a[1:]) for a in args if a.startswith("q") and a[1:].isdigit())
    bs = tuple(int(a[1:]) for a in args if a.startswith("b") and a[1:].isdigit())
    return op, qs, bs, cond


def diagnose_failures(full_circuit: km.Circuit, stage_files: list[dict]) -> dict:
    spec = vdqi.ProblemSpecDQI.benchmark_instance()
    tables = vdqi.FieldTables(km.GF2Field(spec.degree))
    wp = vdqi.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    p_le_17 = float(wp[:18].sum())
    per_w_prob = {str(w): float(wp[w]) for w in range(spec.max_errors + 1) if wp[w] > 0}

    base_seed = vdqi._initial_seed(EXPECTED_STOCK_SHA, "salt-gamma-3")
    starts = range(0, spec.num_shots, 256)
    seeds = np.random.SeedSequence(base_seed, pool_size=8).generate_state(8 * len(starts), dtype=np.uint64).reshape(-1, 2, 4)

    syndrome_qubits, mbuc_bits, ancilla_qubits = vdqi.validate_registers(full_circuit, spec)
    s_arr, m_arr = km.array(syndrome_qubits), km.array(mbuc_bits)

    gamma3_cases = []
    for bi in (44, 335, 393):
        rng_seed = int.from_bytes(seeds[bi, 0], "little")
        sim_seed = int.from_bytes(seeds[bi, 1], "little")
        rng = np.random.default_rng(rng_seed)
        syn, mb, _ = vdqi.sample_shots(spec, tables, rng, 256, wp)
        sim = km.Simulator(batch_size=256, debug_print=False, counting_operations=False, seed=sim_seed)
        sim.use_same_registers_as(full_circuit)
        inp_s = vdqi.to_bits(syn, spec.degree)
        sim.write_across_shots(s_arr, inp_s)
        sim.write_across_shots(m_arr, vdqi.to_bits(mb, spec.degree))
        sim.do(full_circuit)
        rd = sim.read_across_shots(s_arr) ^ inp_s
        jk = sim.read_across_shots(ancilla_qubits)
        ve = rd.any(axis=0) | jk.any(axis=0)
        bad_idx = np.where(ve)[0].tolist()
        gamma3_cases.append({"batch": bi, "bad_idx": bad_idx, "rng_seed": rng_seed, "sim_seed": sim_seed})

    # Stage-by-stage trace on 4 shots:
    # shot 0: w=17 (fails), shot 1: w=18 (passes), shot 2: w=16 (fails), shot 3: gamma3 batch 44 (w=27)
    syn17, mb17, _ = vdqi.sample_shots(spec, tables, np.random.default_rng(10017), 1, np.eye(spec.max_errors + 1)[17])
    syn18, mb18, _ = vdqi.sample_shots(spec, tables, np.random.default_rng(10018), 1, np.eye(spec.max_errors + 1)[18])
    syn16, mb16, _ = vdqi.sample_shots(spec, tables, np.random.default_rng(10016), 1, np.eye(spec.max_errors + 1)[16])

    b44 = gamma3_cases[0]
    syn44, mb44, _ = vdqi.sample_shots(spec, tables, np.random.default_rng(b44["rng_seed"]), 256, wp)
    idx44 = b44["bad_idx"][0] if b44["bad_idx"] else 0

    syn_4 = np.concatenate([syn17, syn18, syn16, syn44[idx44:idx44 + 1]], axis=0)
    mb_4 = np.concatenate([mb17, mb18, mb16, mb44[idx44:idx44 + 1]], axis=0)
    inp_s4 = vdqi.to_bits(syn_4, spec.degree)
    inp_m4 = vdqi.to_bits(mb_4, spec.degree)

    sim4 = km.Simulator(batch_size=4, debug_print=False, counting_operations=True, seed=9999)
    sim4.use_same_registers_as(full_circuit)
    sim4.write_across_shots(s_arr, inp_s4)
    sim4.write_across_shots(m_arr, inp_m4)

    all_q = km.array([km.q(i) for i in range(full_circuit.num_qubits)])
    stage_trace = []
    for st in stage_files:
        clean_lines = []
        meas_bits = []
        cond_bits = set()
        with Path(st["path"]).open("r", encoding="utf-8", errors="replace") as f:
            for raw in f:
                s = raw.strip()
                if not s or s.startswith(META_OPS):
                    continue
                clean_lines.append(s)
                parsed = parse_kmx_line(s)
                if parsed is None:
                    continue
                op, _, bs, cond = parsed
                if op == "HMR" and bs:
                    meas_bits.append(bs[0])
                if cond is not None:
                    cond_bits.add(cond)
                elif op == "PUSH_CONDITION" and bs:
                    cond_bits.add(bs[0])
        if not clean_lines:
            continue

        tmp_p = TMP / f"clean_{st['idx']:02d}.kmx"
        tmp_p.write_text("\n".join(clean_lines) + "\n", encoding="utf-8")
        sc = km.Circuit.from_file(str(tmp_p), format="kmx")
        tmp_p.unlink(missing_ok=True)

        t0 = time.time()
        sim4.clear_operation_statistics()
        sim4.do(sc)
        dt = time.time() - t0
        t_exec = int(sim4.operation_statistics().num_toffoli_like)

        q_state = sim4.read_across_shots(all_q)
        nz_q = [int(q_state[:, j].sum()) for j in range(4)]
        nz_s = [int((sim4.read_across_shots(s_arr) ^ inp_s4)[:, j].sum()) for j in range(4)]
        nz_anc = [int(sim4.read_across_shots(ancilla_qubits)[:, j].sum()) for j in range(4)]

        cond_info = {}
        if cond_bits:
            c_list = sorted(cond_bits)
            cv = sim4.read_across_shots(km.array([km.b(i) for i in c_list]))
            diff_bits = [
                (c_list[i], int(cv[i, 0]), int(cv[i, 1]), int(cv[i, 2]), int(cv[i, 3]))
                for i in range(len(c_list))
                if len({int(cv[i, j]) for j in range(4)}) > 1
            ]
            cond_info = {
                "n_cond_bits": len(c_list),
                "ones_per_shot": [int(cv[:, j].sum()) for j in range(4)],
                "differing_bits_sample": diff_bits[:40],
            }

        m_info = {}
        if meas_bits:
            mv = sim4.read_across_shots(km.array([km.b(i) for i in meas_bits]))
            m_info = {
                "n_hmr": len(meas_bits),
                "ones_per_shot": [int(mv[:, j].sum()) for j in range(4)],
            }

        stage_trace.append({
            "name": st["name"],
            "dt": round(dt, 2),
            "t_exec_4shots": t_exec,
            "nz_qubits": nz_q,
            "s_diff": nz_s,
            "nz_anc": nz_anc,
            "cond": cond_info,
            "meas": m_info,
        })

    return {
        "p_le_17": p_le_17,
        "expected_le_17_per_102400": p_le_17 * spec.num_shots,
        "per_w_prob": per_w_prob,
        "gamma3_cases": gamma3_cases,
        "stage_trace_shots_w17_w18_w16_g3b44": stage_trace,
    }


def analyze_pure_block_algebra(parsed_ops: list[tuple[str, tuple[int, ...]]]) -> dict:
    CONST_BIT = 1 << 900
    state: dict[int, int] = {}
    prods: list[tuple[int, int, int, int]] = []
    touched_qubits = set()

    def get_s(q: int) -> int:
        if q not in state:
            state[q] = 1 << q
        return state[q]

    for idx, (k, qs) in enumerate(parsed_ops):
        for q in qs:
            touched_qubits.add(q)
        if k == "X":
            state[qs[0]] = get_s(qs[0]) ^ CONST_BIT
        elif k == "CX":
            state[qs[1]] = get_s(qs[1]) ^ get_s(qs[0])
        elif k == "SWAP":
            a, b = get_s(qs[0]), get_s(qs[1])
            state[qs[0]], state[qs[1]] = b, a
        elif k == "CCX":
            m1, m2 = get_s(qs[0]), get_s(qs[1])
            p_bit = 1 << (901 + len(prods))
            prods.append((m1, m2, qs[2], idx))
            state[qs[2]] = get_s(qs[2]) ^ p_bit

    n_ccx = len(prods)
    prod_mask_all = ((1 << n_ccx) - 1) << 901
    depth1_prods = 0
    linear_degen = 0
    for m1, m2, _, _ in prods:
        if ((m1 | m2) & prod_mask_all) == 0:
            depth1_prods += 1
        if m1 == 0 or m2 == 0 or m1 == CONST_BIT or m2 == CONST_BIT or m1 == m2 or (m1 ^ m2) == CONST_BIT:
            linear_degen += 1

    live_prod_mask = 0
    nonlin_outs = []
    lin_changed_outs = []
    for q in sorted(touched_qubits):
        s = state.get(q, 1 << q)
        pm = s & prod_mask_all
        if pm:
            live_prod_mask |= pm
            nonlin_outs.append(q)
        elif s != (1 << q):
            lin_changed_outs.append(q)

    n_live_prods = live_prod_mask.bit_count()
    in_mask_used = 0
    left_forms = []
    right_forms = []
    for i, (m1, m2, _, _) in enumerate(prods):
        if (live_prod_mask >> (901 + i)) & 1:
            in_mask_used |= m1 & ((1 << 900) - 1)
            in_mask_used |= m2 & ((1 << 900) - 1)
            left_forms.append(m1)
            right_forms.append(m2)

    def gf2_rank(vecs: list[int]) -> int:
        basis = {}
        for v in vecs:
            while v:
                lsb = v & -v
                if lsb in basis:
                    v ^= basis[lsb]
                else:
                    basis[lsb] = v
                    break
        return len(basis)

    is_d1 = (depth1_prods == n_ccx)
    return {
        "n_ops": len(parsed_ops),
        "n_ccx": n_ccx,
        "depth1_prods": depth1_prods,
        "is_pure_depth1": is_d1,
        "linear_degen": linear_degen,
        "n_live_prods": n_live_prods,
        "n_cancelled_prods": n_ccx - n_live_prods,
        "n_nonlin_outs": len(nonlin_outs),
        "n_lin_changed_outs": len(lin_changed_outs),
        "n_in_qubits_used_in_live_prods": in_mask_used.bit_count(),
        "in_qubits_sample": [q for q in range(900) if (in_mask_used >> q) & 1][:36],
        "out_qubits_sample": nonlin_outs[:36],
        "rank_left_forms": gf2_rank(left_forms) if is_d1 else -1,
        "rank_right_forms": gf2_rank(right_forms) if is_d1 else -1,
        "rank_all_forms": gf2_rank(left_forms + right_forms) if is_d1 else -1,
        "n_distinct_pairs": len({(min(a, b), max(a, b)) for a, b in zip(left_forms, right_forms)}) if is_d1 else -1,
    }


def analyze_stages_and_blocks(stage_files: list[dict], dqi_dir: Path) -> dict:
    pure_allowed = {"CX", "X", "SWAP", "CCX"}
    gen_files = sorted(str(p.relative_to(dqi_dir)) for p in dqi_dir.rglob("*") if p.is_file())

    # R1 sandwich in 13_decoder_return around global 1-indexed op 52791735
    s13 = next(st for st in stage_files if st["name"] == "13_decoder_return")
    r1_window = []
    op_idx_13 = s13["start"]
    with Path(s13["path"]).open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            s = raw.strip()
            if not s or s.startswith(META_OPS):
                continue
            op_idx_13 += 1
            if 52791725 <= op_idx_13 <= 52791760:
                r1_window.append(f"{op_idx_13}: {s}")

    stage_analyses = {}
    s07_timeline = {}
    s07_first_ccz_window = []
    s03_vs_s13 = {}

    for st in stage_files:
        sname = st["name"]
        if not any(sname.startswith(p) for p in ("03_", "05_", "07_", "09_", "11_", "13_")):
            continue

        blocks = []
        run_ops = []
        run_start = 0
        run_ccx = 0
        cond_depth = 0
        run_cond = 0

        hmr_positions = []
        chunk_stats = []
        cur_chunk = Counter()
        local_idx = 0
        first_ccz_idx = None
        recent_lines = []
        s07_capture = []
        hmr_cnt = 0
        push_cnt = 0
        paid_before_first_hmr = 0
        paid_after_last_hmr = 0
        paid_since_last_hmr = 0

        with Path(st["path"]).open("r", encoding="utf-8", errors="replace") as f:
            for raw in f:
                s = raw.strip()
                parsed = parse_kmx_line(s)
                if parsed is None:
                    continue
                op, qs, bs, cond = parsed
                if sname.startswith("07_"):
                    if local_idx > 0 and local_idx % 500000 == 0:
                        chunk_stats.append({
                            "offset": local_idx - 500000,
                            "CCX": cur_chunk.get("CCX", 0),
                            "CCZ": cur_chunk.get("CCZ", 0),
                            "HMR": cur_chunk.get("HMR", 0),
                            "PUSH": cur_chunk.get("PUSH_CONDITION", 0),
                        })
                        cur_chunk.clear()
                    cur_chunk[op] += 1
                    if op == "HMR":
                        if not hmr_positions:
                            paid_before_first_hmr = paid_since_last_hmr
                        hmr_positions.append(local_idx)
                        paid_since_last_hmr = 0
                    elif op in PAID_OPS:
                        paid_since_last_hmr += 1
                    if op == "CCZ" and first_ccz_idx is None:
                        first_ccz_idx = local_idx
                        s07_capture.extend(recent_lines[-120:])
                        s07_capture.append(f"{local_idx}: {s}")
                    elif first_ccz_idx is not None and len(s07_capture) < 300:
                        s07_capture.append(f"{local_idx}: {s}")
                    recent_lines.append(f"{local_idx}: {s}")
                    if len(recent_lines) > 130:
                        recent_lines.pop(0)

                if op == "HMR":
                    hmr_cnt += 1
                elif op == "PUSH_CONDITION":
                    push_cnt += 1

                if op == "PUSH_CONDITION":
                    if run_ccx > 0:
                        blocks.append((run_start, local_idx, run_ccx, run_cond, run_ops))
                    run_ops = []
                    run_ccx = 0
                    cond_depth += 1
                elif op == "POP_CONDITION":
                    if run_ccx > 0:
                        blocks.append((run_start, local_idx, run_ccx, run_cond, run_ops))
                    run_ops = []
                    run_ccx = 0
                    cond_depth -= 1
                elif op in pure_allowed and cond is None and not bs:
                    if not run_ops:
                        run_start = local_idx
                        run_cond = cond_depth
                    run_ops.append((op, qs))
                    if op == "CCX":
                        run_ccx += 1
                else:
                    if run_ccx > 0:
                        blocks.append((run_start, local_idx, run_ccx, run_cond, run_ops))
                    run_ops = []
                    run_ccx = 0
                local_idx += 1

        if run_ccx > 0:
            blocks.append((run_start, local_idx, run_ccx, run_cond, run_ops))

        if sname.startswith("07_"):
            if cur_chunk:
                chunk_stats.append({
                    "offset": (local_idx // 500000) * 500000,
                    "CCX": cur_chunk.get("CCX", 0),
                    "CCZ": cur_chunk.get("CCZ", 0),
                    "HMR": cur_chunk.get("HMR", 0),
                    "PUSH": cur_chunk.get("PUSH_CONDITION", 0),
                })
            paid_after_last_hmr = paid_since_last_hmr
            s07_timeline = {
                "n_hmr": len(hmr_positions),
                "first_hmr": hmr_positions[0] if hmr_positions else -1,
                "last_hmr": hmr_positions[-1] if hmr_positions else -1,
                "paid_before_first_hmr": paid_before_first_hmr,
                "paid_after_last_hmr": paid_after_last_hmr,
                "chunks_500k": chunk_stats,
            }
            s07_first_ccz_window = s07_capture

        if sname.startswith(("03_", "13_")):
            s03_vs_s13[sname] = {"hmr": hmr_cnt, "push": push_cnt, "ops": local_idx}

        by_size = defaultdict(list)
        total_ccx_in_pure = sum(b[2] for b in blocks)
        total_cancelled = 0
        total_degen = 0
        depth1_ccx = 0
        multi_ccx = 0
        for b0, b1, nccx, cdepth, pops in blocks:
            if nccx >= 10:
                alg = analyze_pure_block_algebra(pops)
                total_cancelled += alg["n_cancelled_prods"]
                total_degen += alg["linear_degen"]
                if alg["is_pure_depth1"]:
                    depth1_ccx += nccx
                else:
                    multi_ccx += nccx
                if len(by_size[nccx]) < 2:
                    by_size[nccx].append({"range": [b0, b1], "cond_depth": cdepth, "alg": alg})
            else:
                depth1_ccx += nccx

        hist = Counter(b[2] for b in blocks)
        top_sizes = [
            {"n_ccx": n, "count": cnt, "total_ccx": n * cnt, "sample": by_size[n][0] if n in by_size else None}
            for n, cnt in sorted(hist.items(), key=lambda x: -x[0] * x[1])[:12]
        ]
        stage_analyses[sname] = {
            "n_pure_blocks": len(blocks),
            "total_ccx_in_pure_blocks": total_ccx_in_pure,
            "blocks_ge10_depth1_ccx": depth1_ccx,
            "blocks_ge10_multi_ccx": multi_ccx,
            "blocks_ge10_cancelled_prods": total_cancelled,
            "blocks_ge10_linear_degen": total_degen,
            "top_sizes": top_sizes,
        }

        b99 = [b for b in blocks if b[2] == 99]
        if b99:
            first_pairs = []
            prev_out = set()
            for idx_b, (b0, b1, _, cdepth, pops) in enumerate(b99[:6]):
                alg = analyze_pure_block_algebra(pops)
                cur_in = set(alg["in_qubits_sample"])
                cur_out = set(alg["out_qubits_sample"])
                first_pairs.append({
                    "idx": idx_b,
                    "range": [b0, b1],
                    "cond_depth": cdepth,
                    "gap_from_prev": b0 - b99[idx_b - 1][1] if idx_b > 0 else None,
                    "shared_in_with_prev_out": len(cur_in & prev_out),
                    "n_in": alg["n_in_qubits_used_in_live_prods"],
                    "n_out": alg["n_nonlin_outs"],
                    "rank_all": alg["rank_all_forms"],
                    "rank_L": alg["rank_left_forms"],
                    "rank_R": alg["rank_right_forms"],
                    "n_distinct_pairs": alg["n_distinct_pairs"],
                })
                prev_out = cur_out
            stage_analyses[sname]["b99_sequence_sample"] = first_pairs

    return {
        "tonylica_dqi_files": gen_files,
        "s13_range": [s13["start"], s13["end"]],
        "r1_sandwich_ops_13": r1_window,
        "s03_vs_s13": s03_vs_s13,
        "s07_timeline": s07_timeline,
        "s07_first_ccz_window": s07_first_ccz_window,
        "stage_pure_blocks": stage_analyses,
    }


def main():
    t0 = time.time()
    dqi_dir = find_tonylica_dqi_dir()

    stock_zip = next(p for p in input_root.rglob("submission.zip") if "quantum-ai-32-85306-ready" in p.as_posix())
    kmb_path = TMP / "dqi.kmb"
    with zipfile.ZipFile(stock_zip) as zf:
        with zf.open("dqi.kmb") as src, kmb_path.open("wb") as dst:
            while chunk := src.read(4 * 1024 * 1024):
                dst.write(chunk)
    with kmb_path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == EXPECTED_STOCK_SHA

    full_circuit = km.Circuit.from_file(str(kmb_path), format="kmb")
    print(f"Loaded circuit in {time.time()-t0:.1f}s", flush=True)

    stage_files = build_named_stage_kmx(dqi_dir)
    print(f"Built {len(stage_files)} stage kmx files in {time.time()-t0:.1f}s", flush=True)

    diag = diagnose_failures(full_circuit, stage_files)
    print(f"Failure diagnosis done in {time.time()-t0:.1f}s: p_le_17={diag['p_le_17']:.3e}", flush=True)

    alg = analyze_stages_and_blocks(stage_files, dqi_dir)
    print(f"Block algebra done in {time.time()-t0:.1f}s", flush=True)

    stage_summary = [{k: v for k, v in st.items() if k != "path"} for st in stage_files]
    summary = {"stage_slices": stage_summary, "failure_diagnosis": diag, "algebra_analysis": alg, "elapsed_s": round(time.time() - t0, 2)}
    (WORK / "bilin_summary.json").write_text(json.dumps(summary, indent=2))
    kmb_path.unlink(missing_ok=True)
    shutil.rmtree(TMP / "stages", ignore_errors=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
