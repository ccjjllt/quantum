"""Decompose 4b572141 stages into bilinear/ladder blocks, check operand sharing & rank, and test per-weight failure rates + pa001."""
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
TMP = Path("/tmp/dqi_blocks")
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


def find_tonylica_dqi_dir() -> Path:
    return next(p for p in input_root.rglob("dqi") if p.is_dir() and "quantum-ai-32-85306-task-generators" in p.as_posix())


def build_pa001_circuit(dqi_dir: Path) -> km.Circuit:
    sys.path.insert(0, str(dqi_dir))
    import build as tbuild
    out_kmb = TMP / "pa001.kmb"
    tbuild.write_assembly  # verify loaded
    kmx_p = TMP / "pa001.kmx"
    with kmx_p.open("wb") as s:
        tbuild.write_assembly(s, pa001=True)
    c = km.Circuit.from_file(str(kmx_p), format="kmx")
    kmx_p.unlink(missing_ok=True)
    return c


def test_weights_and_pa001(c_stock: km.Circuit, c_pa001: km.Circuit) -> dict:
    spec = vdqi.ProblemSpecDQI.benchmark_instance()
    tables = vdqi.FieldTables(km.GF2Field(spec.degree))
    out = {"per_weight_256": {}, "gamma3_pa001_check": []}

    def run_fixed_weight(circuit: km.Circuit, w: int, n_shots: int = 256, seed: int = 12345) -> tuple[int, int]:
        syndrome_qubits, mbuc_bits, ancilla_qubits = vdqi.validate_registers(circuit, spec)
        s_arr, m_arr = km.array(syndrome_qubits), km.array(mbuc_bits)
        wp = np.zeros(spec.max_errors + 1, dtype=np.float64)
        wp[w] = 1.0
        rng = np.random.default_rng(seed + w)
        syn, mb, ph = vdqi.sample_shots(spec, tables, rng, n_shots, wp)
        sim = km.Simulator(batch_size=n_shots, debug_print=False, counting_operations=False, seed=seed + 1000 + w)
        sim.use_same_registers_as(circuit)
        inp_s = vdqi.to_bits(syn, spec.degree)
        sim.write_across_shots(s_arr, inp_s)
        sim.write_across_shots(m_arr, vdqi.to_bits(mb, spec.degree))
        sim.do(circuit)
        pf = sim.read_phase_flipped_across_shots()
        rd = sim.read_across_shots(s_arr) ^ inp_s
        jk = sim.read_across_shots(ancilla_qubits)
        ve = rd.any(axis=0) | jk.any(axis=0)
        pe = (pf ^ ph) & ~ve
        return int(ve.sum()), int(pe.sum())

    for w in (12, 14, 15, 16, 17, 18, 19, 25, 30, 31, 35):
        ve, pe = run_fixed_weight(c_stock, w, 256, 20261124)
        out["per_weight_256"][str(w)] = {"val_err": ve, "phase_err": pe}
        print(f"weight={w:2d} (256 shots): val={ve} phase={pe}", flush=True)

    # Replay the 3 failing batches of salt-gamma-3 on pa001
    weight_probs = vdqi.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    base_seed = vdqi._initial_seed(EXPECTED_STOCK_SHA, "salt-gamma-3")
    starts = range(0, spec.num_shots, 256)
    seeds = np.random.SeedSequence(base_seed, pool_size=8).generate_state(8 * len(starts), dtype=np.uint64).reshape(-1, 2, 4)

    syndrome_qubits, mbuc_bits, ancilla_qubits = vdqi.validate_registers(c_pa001, spec)
    s_arr, m_arr = km.array(syndrome_qubits), km.array(mbuc_bits)
    for bi in (44, 335, 393):
        rng_seed = int.from_bytes(seeds[bi, 0], "little")
        sim_seed = int.from_bytes(seeds[bi, 1], "little")
        rng = np.random.default_rng(rng_seed)
        syn, mb, ph = vdqi.sample_shots(spec, tables, rng, 256, weight_probs)
        sim = km.Simulator(batch_size=256, debug_print=False, counting_operations=False, seed=sim_seed)
        sim.use_same_registers_as(c_pa001)
        inp_s = vdqi.to_bits(syn, spec.degree)
        sim.write_across_shots(s_arr, inp_s)
        sim.write_across_shots(m_arr, vdqi.to_bits(mb, spec.degree))
        sim.do(c_pa001)
        pf = sim.read_phase_flipped_across_shots()
        rd = sim.read_across_shots(s_arr) ^ inp_s
        jk = sim.read_across_shots(ancilla_qubits)
        ve = rd.any(axis=0) | jk.any(axis=0)
        pe = (pf ^ ph) & ~ve
        out["gamma3_pa001_check"].append({"batch": bi, "val_err": int(ve.sum()), "phase_err": int(pe.sum())})
    return out


def analyze_stage_blocks(dqi_dir: Path) -> dict:
    """Inspect paid-gate structure in stages 03, 05, 07, 09, 11, 13."""
    sys.path.insert(0, str(dqi_dir))
    stages_cfg = json.loads((dqi_dir / "stages.json").read_text())

    stage_reports = {}
    sample_dumps = []

    for idx, st in enumerate(stages_cfg):
        if "kmx" not in st:
            continue
        sname = f"{idx:02d}_" + Path(st["kmx"]).name.replace(".kmx.xz", "")
        if idx not in (3, 5, 7, 9, 11, 13):
            continue

        # Stream the xz file
        # Segment into blocks bounded by: HMR, R, SWAP, CZ, Z, X, PUSH_CONDITION, POP_CONDITION, CCZ
        # Specifically: track consecutive CCX+CX-only regions (pure bilinear/polynomial regions!)
        # Also track zero-test ladders (X ... CCX ... CCZ/CZ ... HMR/R ... X)
        pure_cx_ccx_blocks = Counter()
        block_details = []
        cur_ccx = []
        cur_cx_before = []
        in_pure = True
        cond_depth = 0
        line_no = 0
        samples_ccx_region = []
        samples_scan_region = []

        # Also check repeated CCX pairs with exact same controls (a, b) inside a pure CX/CCX block
        # Wait: in a pure CX/CCX block, let's track symbolic linear forms over qubits entering the block?
        # Even simpler: track blocks of ops separated by HMR/R/SWAP/CZ/Z/PUSH/POP/CCZ/X, AND also track gap<=200 paid-gate blocks!
        gap200_shapes = Counter()
        cur_g200 = None
        last_paid_op = -10**9

        # Track whether CCX uses shared target or distinct targets in pure CX/CCX segments
        with lzma.open(dqi_dir / st["kmx"], "rt", encoding="utf-8", errors="replace") as f:
            prev_lines = []
            for raw in f:
                l = raw.rstrip("\r\n")
                if not l:
                    continue
                parts = l.split()
                op = parts[0]
                if op in ("APPEND_TO_REGISTER", "REGISTER", "INFO_TAG", "SEMANTIC", "ANNOTATION"):
                    continue
                line_no += 1
                if op == "PUSH_CONDITION":
                    cond_depth += 1
                elif op == "POP_CONDITION":
                    cond_depth = max(0, cond_depth - 1)

                # Capture first CCX-rich region sample (around line 500..620 or first CCX)
                if not samples_ccx_region and op == "CCX":
                    samples_ccx_region.extend(prev_lines[-25:])
                    samples_ccx_region.append(f"{line_no}: {l}")
                elif 0 < len(samples_ccx_region) < 120:
                    samples_ccx_region.append(f"{line_no}: {l}")

                if idx == 7 and not samples_scan_region and op == "CCZ":
                    samples_scan_region.extend(prev_lines[-25:])
                    samples_scan_region.append(f"{line_no}: {l}")
                elif idx == 7 and 0 < len(samples_scan_region) < 120:
                    samples_scan_region.append(f"{line_no}: {l}")

                prev_lines.append(f"{line_no}: {l}")
                if len(prev_lines) > 30:
                    prev_lines.pop(0)

                if op in PAID_OPS:
                    if line_no - last_paid_op > 200 and cur_g200 is not None:
                        gap200_shapes[(cur_g200["CCX"], cur_g200["CCZ"])] += 1
                        cur_g200 = None
                    if cur_g200 is None:
                        cur_g200 = {"CCX": 0, "CCZ": 0}
                    cur_g200[op] = cur_g200.get(op, 0) + 1
                    last_paid_op = line_no

                if op in ("CX", "CCX") and " if " not in l:
                    if op == "CCX":
                        qs = tuple(int(t[1:]) for t in parts[1:4])
                        cur_ccx.append(qs)
                else:
                    if cur_ccx:
                        n_ccx = len(cur_ccx)
                        pure_cx_ccx_blocks[n_ccx] += 1
                        if n_ccx >= 10 and len(block_details) < 10:
                            tgts = Counter(q[2] for q in cur_ccx)
                            srcs = set(q[0] for q in cur_ccx) | set(q[1] for q in cur_ccx)
                            block_details.append({
                                "end_line": line_no, "n_ccx": n_ccx,
                                "unique_tgts": len(tgts), "unique_ctrls": len(srcs),
                                "cond_depth": cond_depth,
                            })
                        cur_ccx = []

        if cur_ccx:
            pure_cx_ccx_blocks[len(cur_ccx)] += 1
        if cur_g200 is not None:
            gap200_shapes[(cur_g200["CCX"], cur_g200["CCZ"])] += 1

        # Top pure CX/CCX block sizes by total CCX contribution
        top_pure = sorted(
            [{"n_ccx": k, "count": v, "total_ccx": k * v} for k, v in pure_cx_ccx_blocks.items()],
            key=lambda d: -d["total_ccx"]
        )[:20]
        top_g200 = sorted(
            [{"CCX": k[0], "CCZ": k[1], "count": v, "total_paid": (k[0] + k[1]) * v} for k, v in gap200_shapes.items()],
            key=lambda d: -d["total_paid"]
        )[:20]

        stage_reports[sname] = {
            "total_ops": line_no,
            "top_pure_cx_ccx_blocks": top_pure,
            "top_gap200_blocks": top_g200,
            "sample_large_pure_blocks": block_details,
        }
        if samples_ccx_region:
            sample_dumps.append(f"=== {sname} FIRST CCX REGION ===\n" + "\n".join(samples_ccx_region))
        if samples_scan_region:
            sample_dumps.append(f"=== {sname} FIRST CCZ (SCAN) REGION ===\n" + "\n".join(samples_scan_region))

    (WORK / "block_samples.txt").write_text("\n\n".join(sample_dumps))
    return stage_reports


def main() -> None:
    t0 = time.time()
    dqi_dir = find_tonylica_dqi_dir()

    stock_zip = next(p for p in input_root.rglob("submission.zip") if "quantum-ai-32-85306-ready" in p.as_posix())
    kmb_path = TMP / "4b572141.kmb"
    with zipfile.ZipFile(stock_zip) as zf:
        with zf.open("dqi.kmb") as src, kmb_path.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 20)
    c_stock = km.Circuit.from_file(str(kmb_path), format="kmb")
    kmb_path.unlink(missing_ok=True)

    c_pa001 = build_pa001_circuit(dqi_dir)
    print(f"loaded stock ({c_stock.num_qubits}Q, {c_stock.operation_statistics().num_toffoli_like}T) & pa001 ({c_pa001.num_qubits}Q, {c_pa001.operation_statistics().num_toffoli_like}T)", flush=True)

    err_diag = test_weights_and_pa001(c_stock, c_pa001)
    del c_stock, c_pa001

    stage_blocks = analyze_stage_blocks(dqi_dir)

    out = {
        "error_diagnosis": err_diag,
        "stage_blocks": stage_blocks,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (WORK / "blocks_summary.json").write_text(json.dumps(out, indent=2))
    shutil.rmtree(TMP, ignore_errors=True)
    print("DONE in", out["elapsed_seconds"], "s", flush=True)


if __name__ == "__main__":
    main()
