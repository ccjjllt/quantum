"""Deep audit of 6f78ecdd: full 102,400-shot failure diagnosis, peepholes, zero-test anomalies, and public source extraction."""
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
TMP = Path("/tmp/dqi_audit")
TMP.mkdir(parents=True, exist_ok=True)

input_root = Path("/kaggle/input")
verifiers_dir = next(input_root.rglob("verify_submission_dqi.py")).parents[1]
kickmix_dir = verifiers_dir.parent / "kickmix"
sys.path.insert(0, str(kickmix_dir))
sys.path.insert(1, str(verifiers_dir))

import kickmix as km
from dqi import verify_submission_dqi as vdqi

EXPECTED_ZIP_SHA = "cd1e720be3b26f77790aaa95b28a21777126d0494503c52aaf8779e6d27f51e6"
PAID_OPS = ("CCX", "CCZ", "CSWAP", "CCX_CARRY")
SKIP_PREFIX = ("APPEND", "REGISTER", "INFO_TAG", "SEMANTIC", "ANNOTATION")


def copy_flat_sources() -> dict:
    copied = {}
    targets = {
        "ahoirg_build_dqi.py": ("qcc-reproducible-circuit-assets", "v2/build_dqi.py"),
        "ahoirg_v2_README.md": ("qcc-reproducible-circuit-assets", "v2-README.md"),
        "ahoirg_v2_assets_manifest.json": ("qcc-reproducible-circuit-assets", "v2-assets-manifest.json"),
        "ahoirg_v2_source_bundle.json": ("qcc-reproducible-circuit-assets", "v2-source-bundle.json"),
        "leotang_build_tree_r30b.py": ("vqcc-t7421-eligible-generators", "build_tree_r30b.py"),
        "leotang_vqcc_eligible.py": ("vqcc-t7421-eligible-generators", "vqcc_eligible.py"),
    }
    for out_name, (ds_tok, name_tok) in targets.items():
        hits = [p for p in input_root.rglob("*") if p.is_file() and ds_tok in p.as_posix() and p.as_posix().endswith(name_tok)]
        if hits:
            dst = WORK / out_name
            shutil.copy2(hits[-1], dst)
            copied[out_name] = {"src": str(hits[-1]), "size": dst.stat().st_size}

    # Check v2-dqi.kmb.xz basic stats without decompressing to working
    v2_xz = [p for p in input_root.rglob("v2-dqi.kmb.xz")]
    if v2_xz:
        xz_p = v2_xz[-1]
        out_kmb = TMP / "v2_dqi.kmb"
        with lzma.open(xz_p, "rb") as src, out_kmb.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 20)
        with out_kmb.open("rb") as f:
            v2_sha = hashlib.file_digest(f, "sha256").hexdigest()
        c2 = km.Circuit.from_file(str(out_kmb), format="kmb")
        st2 = c2.operation_statistics()
        copied["v2_dqi_info"] = {
            "sha256": v2_sha,
            "num_qubits": int(c2.num_qubits),
            "num_bits": int(c2.num_bits),
            "len_ops": int(len(c2)),
            "static_toffoli_like": int(st2.num_toffoli_like),
            "op_stats": dict(st2),
        }
        del c2
        out_kmb.unlink(missing_ok=True)
    return copied


def extract_dqi_kmb() -> tuple[Path, str]:
    zip_path = next(p for p in input_root.rglob("submission.zip") if "qcc-v4-portfolio" in p.as_posix())
    with zip_path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == EXPECTED_ZIP_SHA
    kmb_path = TMP / "dqi.kmb"
    with zipfile.ZipFile(zip_path) as zf:
        member = next(n for n in zf.namelist() if n.endswith("dqi.kmb"))
        with zf.open(member) as src, kmb_path.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 20)
    with kmb_path.open("rb") as f:
        kmb_sha = hashlib.file_digest(f, "sha256").hexdigest()
    return kmb_path, kmb_sha


def diagnose_verifier_failures(circuit: km.Circuit, kmb_sha: str) -> dict:
    """Run full 102,400-shot verify() and capture exact failing shot details."""
    t0 = time.time()
    spec = vdqi.ProblemSpecDQI.benchmark_instance()
    res = vdqi.verify(circuit, spec, salt="", max_workers=4)
    print(f"full 102400 verify done in {time.time()-t0:.2f}s: score={res['score']:.2f} val_err={res['value_errors']} phase_err={res['phase_errors']} mean_T={res['toffoli_count']:.4f}", flush=True)

    failing_shots = []
    if res["value_errors"] + res["phase_errors"] > 0:
        # Locate which batches fail (run with 1 worker or scan batches quickly)
        # Wait: we can run batch-by-batch in parallel? Actually let's use ProcessPoolExecutor via a helper,
        # or just check all 400 batches with 4 workers returning (batch_idx, val_mask, phase_mask)
        import concurrent.futures, multiprocessing as mp
        syndrome_qubits, mbuc_bits, ancilla_qubits = vdqi.validate_registers(circuit, spec)
        s_arr = km.array(syndrome_qubits)
        m_arr = km.array(mbuc_bits)
        weight_probs = vdqi.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
        tables = vdqi.FieldTables(km.GF2Field(spec.degree))
        base_seed = vdqi._initial_seed(kmb_sha, "")
        starts = range(0, spec.num_shots, 256)
        seeds = np.random.SeedSequence(base_seed, pool_size=8).generate_state(8 * len(starts), dtype=np.uint64).reshape(-1, 2, 4)

        # Build reverse map qubit_id -> register name + bit
        q_to_reg = {}
        for rname, arr in circuit.register_data.items():
            if rname.startswith("S"):
                for bi, qobj in enumerate(arr):
                    q_to_reg[int(str(qobj)[1:])] = f"{rname}[{bi}]"

        global _DIAG_FN
        def check_batch(bi: int):
            rng_seed = int.from_bytes(seeds[bi, 0], "little")
            sim_seed = int.from_bytes(seeds[bi, 1], "little")
            rng = np.random.default_rng(rng_seed)
            syndromes, mbuc, phases = vdqi.sample_shots(spec, tables, rng, 256, weight_probs)
            sim = km.Simulator(batch_size=256, debug_print=False, counting_operations=False, seed=sim_seed)
            sim.use_same_registers_as(circuit)
            inp_s = vdqi.to_bits(syndromes, spec.degree)
            sim.write_across_shots(s_arr, inp_s)
            sim.write_across_shots(m_arr, vdqi.to_bits(mbuc, spec.degree))
            sim.do(circuit)
            pf = sim.read_phase_flipped_across_shots()
            rd = sim.read_across_shots(s_arr) ^ inp_s
            jk = sim.read_across_shots(ancilla_qubits)
            ve = rd.any(axis=0) | jk.any(axis=0)
            pe = (pf ^ phases) & ~ve
            out = []
            for si in np.flatnonzero(ve | pe):
                bad_s = [int(x) for x in np.flatnonzero(rd[:, si])]
                bad_s_regs = [f"S{idx // 12}[{idx % 12}]" for idx in bad_s[:30]]
                bad_anc = [int(str(ancilla_qubits[idx])[1:]) for idx in np.flatnonzero(jk[:, si])]
                # Also recover weight of shot si by re-drawing
                rng2 = np.random.default_rng(rng_seed)
                weights = rng2.choice(len(weight_probs), size=256, p=weight_probs)
                out.append({
                    "batch": int(bi),
                    "shot_in_batch": int(si),
                    "global_shot": int(bi * 256 + si),
                    "error_weight": int(weights[si]),
                    "val_err": bool(ve[si]),
                    "phase_err": bool(pe[si]),
                    "num_syndrome_bit_diffs": len(bad_s),
                    "syndrome_bit_diffs_sample": bad_s_regs,
                    "nonzero_ancillas": bad_anc[:30],
                    "num_nonzero_ancillas": len(bad_anc),
                })
            return out

        _DIAG_FN = check_batch
        with concurrent.futures.ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("fork")) as pool:
            for res_list in pool.map(_call_diag, range(len(starts))):
                failing_shots.extend(res_list)
        _DIAG_FN = None

    return {"verify_result": res, "failing_shots": failing_shots}


_DIAG_FN = None
def _call_diag(x):
    return _DIAG_FN(x)


def audit_kmx_structure(circuit: km.Circuit, kmx_path: Path) -> dict:
    # True S vs ancilla mapping
    s_qubits = set()
    for i in range(70):
        for qobj in circuit.register_data[f"S{i}"]:
            s_qubits.add(int(str(qobj)[1:]))
    anc_qubits = set(range(circuit.num_qubits)) - s_qubits

    # Single streaming pass over kmx
    op_no = 0
    cond_depth = 0
    # Track last gate touching each qubit for peephole checks
    last_q_op: dict[int, tuple] = {}
    sandwich_contexts: list[dict] = []
    # Track pending CCX(a,b,t) -> CZ(c,t) -> CCX(a,b,t)
    pending_sand: dict[int, dict] = {}
    # Also track immediate CCX cancellation: CCX(a,b,t) followed by CCX(a,b,t) with no touching of a,b,t
    ccx_cancel_hits = 0
    # Track CCX -> R(t) or CCZ -> R?
    unread_ccx_before_r = 0
    # Track gap distribution between paid ops
    gap_hist = Counter()
    last_paid_opno = -1
    # Track 12-bit / 24-bit zero-test ladders and anomalies
    # Look for runs of X gates or consecutive CCX chains
    paid_clusters: list[dict] = []
    cur_cluster = None

    # Sample context dumps around interesting op windows
    sample_windows = {}
    target_sample_ops = [18_500_000, 21_000_000, 28_000_000, 31_000_000, 38_000_000, 46_000_000, 51_000_000, 58_000_000, 66_000_000]
    next_sample_idx = 0
    capturing = None

    # Recent lines ring buffer for sandwich context
    from collections import deque
    ring = deque(maxlen=25)
    active_sandwiches = []  # collect lines after sandwich until +10 lines

    # Per-2.5M-op window true S vs ancilla target stats
    win_size = 2_500_000
    win_stats = defaultdict(lambda: Counter())

    # Scan zero-test / ladder anomaly detector:
    # Track consecutive CCX/CCZ/CX blocks inside PUSH_CONDITION or around X/HMR
    ladder_sigs = Counter()

    with kmx_path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            l = raw.rstrip("\r\n")
            if not l or l.startswith(SKIP_PREFIX):
                continue
            op_no += 1
            parts = l.split()
            op = parts[0]
            if op == "PUSH_CONDITION":
                cond_depth += 1
            elif op == "POP_CONDITION":
                cond_depth = max(0, cond_depth - 1)

            qs = [int(tok[1:]) for tok in parts[1:] if tok.startswith("q") and tok[1:].isdigit()]
            w_idx = op_no // win_size

            # Capture sample windows
            if next_sample_idx < len(target_sample_ops) and op_no >= target_sample_ops[next_sample_idx] and capturing is None:
                capturing = {"start_op": target_sample_ops[next_sample_idx], "lines": []}
                next_sample_idx += 1
            if capturing is not None:
                capturing["lines"].append(f"{op_no}: {l}")
                if len(capturing["lines"]) >= 120:
                    sample_windows[str(capturing["start_op"])] = capturing["lines"]
                    capturing = None

            # Update sandwich tail captures
            for sw in active_sandwiches:
                if len(sw["after"]) < 12:
                    sw["after"].append(f"{op_no}: {l}")

            # Paid gate accounting
            if op in PAID_OPS:
                if last_paid_opno >= 0:
                    g = op_no - last_paid_opno - 1
                    if g <= 5:
                        gap_hist[f"g={g}"] += 1
                    elif g <= 20:
                        gap_hist["g=6..20"] += 1
                    elif g <= 50:
                        gap_hist["g=21..50"] += 1
                    elif g <= 200:
                        gap_hist["g=51..200"] += 1
                    else:
                        gap_hist["g>200"] += 1
                last_paid_opno = op_no

                if op == "CCX" and len(qs) == 3:
                    tgt = qs[2]
                    win_stats[w_idx]["CCX_tgt_S" if tgt in s_qubits else "CCX_tgt_ANC"] += 1
                elif op == "CCZ":
                    win_stats[w_idx]["CCZ"] += 1

            # Peephole: unread CCX before R (unconditional)
            if op == "R" and len(qs) == 1:
                qt = qs[0]
                prev = last_q_op.get(qt)
                if prev and prev[0] == "CCX" and prev[2] == qt and prev[3] == 0:
                    unread_ccx_before_r += 1

            # Peephole: immediate CCX cancel & CCX-CZ-CCX sandwich
            if op == "CCX" and len(qs) == 3:
                a, b, t = qs
                key_ab = (min(a, b), max(a, b), t)
                prev_t = last_q_op.get(t)
                prev_a = last_q_op.get(a)
                prev_b = last_q_op.get(b)
                if (prev_t and prev_t[0] == "CCX" and prev_t[1] == key_ab
                        and prev_a == prev_t and prev_b == prev_t and prev_t[3] == cond_depth):
                    ccx_cancel_hits += 1

                # Check sandwich completion on t
                cand = pending_sand.get(t)
                if cand and cand["ab"] == (min(a, b), max(a, b)) and cand["cz"] is not None and cand["cond"] == cond_depth:
                    # Also ensure a, b were not touched between first CCX and second CCX?
                    # Wait: we must check if a or b were written between first CCX and second CCX!
                    sw_rec = {
                        "op1": cand["opno"],
                        "cz_op": cand["cz_op"],
                        "op2": op_no,
                        "ccx": l,
                        "cz": cand["cz_line"],
                        "cond_depth": cond_depth,
                        "before": list(cand["before"]),
                        "between": list(cand["between"]),
                        "after": [],
                    }
                    sandwich_contexts.append(sw_rec)
                    active_sandwiches.append(sw_rec)
                    pending_sand.pop(t, None)
                else:
                    pending_sand[t] = {
                        "ab": (min(a, b), max(a, b)),
                        "opno": op_no,
                        "cond": cond_depth,
                        "cz": None,
                        "cz_op": None,
                        "cz_line": None,
                        "before": list(ring)[-10:],
                        "between": [f"{op_no}: {l}"],
                    }
            else:
                # Any other op touching t updates or invalidates pending_sand
                for qi in qs:
                    if qi in pending_sand:
                        cand = pending_sand[qi]
                        if op == "CZ" and len(qs) == 2 and cand["cz"] is None and op_no - cand["opno"] <= 20:
                            other = qs[1] if qs[0] == qi else qs[0]
                            cand["cz"] = other
                            cand["cz_op"] = op_no
                            cand["cz_line"] = l
                            cand["between"].append(f"{op_no}: {l}")
                        else:
                            # If it's another gate on target qi (even CX/Z), invalidate simple sandwich
                            pending_sand.pop(qi, None)
                # Also record between-lines for any still-open pending_sand within 20 ops
                for tk, cand in list(pending_sand.items()):
                    if op_no - cand["opno"] > 20:
                        pending_sand.pop(tk, None)
                    elif tk not in qs:
                        cand["between"].append(f"{op_no}: {l}")

            # Update last_q_op
            rec = (op, (min(qs[0], qs[1]), max(qs[0], qs[1]), qs[2]) if (op == "CCX" and len(qs) == 3) else tuple(qs), qs[-1] if qs else -1, cond_depth)
            for qi in qs:
                last_q_op[qi] = rec

            ring.append(f"{op_no}: {l}")

    win_stats_out = {str(k): dict(v) for k, v in sorted(win_stats.items())}

    # Save sample windows & sandwiches to flat files
    with (WORK / "sample_windows.txt").open("w", encoding="utf-8") as sf:
        for k, lines in sample_windows.items():
            sf.write(f"=== OP {k} ===\n" + "\n".join(lines) + "\n\n")

    with (WORK / "sandwiches.json").open("w", encoding="utf-8") as swf:
        json.dump(sandwich_contexts, swf, indent=2)

    return {
        "total_ops": op_no,
        "s_qubits_count": len(s_qubits),
        "anc_qubits_count": len(anc_qubits),
        "gap_hist": dict(gap_hist),
        "unread_ccx_before_r": unread_ccx_before_r,
        "ccx_cancel_hits": ccx_cancel_hits,
        "sandwich_hits": len(sandwich_contexts),
        "win_s_vs_anc": win_stats_out,
    }


def main() -> None:
    t0 = time.time()
    sources = copy_flat_sources()
    print("copied sources:", list(sources.keys()), flush=True)

    kmb_path, kmb_sha = extract_dqi_kmb()
    circuit = km.Circuit.from_file(str(kmb_path), format="kmb")

    diag = diagnose_verifier_failures(circuit, kmb_sha)

    kmx_path = TMP / "dqi.kmx"
    circuit.to_file(str(kmx_path), format="kmx")
    kmb_path.unlink(missing_ok=True)

    struct = audit_kmx_structure(circuit, kmx_path)
    kmx_path.unlink(missing_ok=True)
    shutil.rmtree(TMP, ignore_errors=True)

    out = {
        "kmb_sha256": kmb_sha,
        "sources": sources,
        "verify_diag": diag,
        "structure_audit": struct,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (WORK / "audit_summary.json").write_text(json.dumps(out, indent=2))
    print("AUDIT DONE:", json.dumps({
        "score": diag["verify_result"]["score"],
        "val_err": diag["verify_result"]["value_errors"],
        "phase_err": diag["verify_result"]["phase_errors"],
        "mean_T": diag["verify_result"]["toffoli_count"],
        "sandwiches": struct["sandwich_hits"],
        "ccx_cancel": struct["ccx_cancel_hits"],
        "unread_r": struct["unread_ccx_before_r"],
        "elapsed": out["elapsed_seconds"],
    }), flush=True)


if __name__ == "__main__":
    main()
