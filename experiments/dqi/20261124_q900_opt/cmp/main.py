"""Stage-by-stage static-T comparison: 891Q `v2-dqi` (ahoirg assets) vs 900Q `4b572141` (tonylica).

For each circuit: full kmx, op histogram, per-stage paid counts (INFO_TAG stages when present,
otherwise the 14 `stages.json` op ranges of 4b572141), gap-50 block-shape census per stage,
1,024-shot dynamic mean Toffoli (same shot/seed machinery as the official verifier), register
validation, and the per-stage delta table.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import lzma
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

WORK = Path("/kaggle/working")
TMP = Path("/tmp/cmp")
TMP.mkdir(parents=True, exist_ok=True)

input_root = Path("/kaggle/input")
verifiers_dir = next(input_root.rglob("verify_submission_dqi.py")).parents[1]
kickmix_dir = verifiers_dir.parent / "kickmix"
sys.path.insert(0, str(kickmix_dir))
sys.path.insert(1, str(verifiers_dir))

import kickmix as km  # noqa: E402
from dqi import verify_submission_dqi as vdqi  # noqa: E402

PAID = frozenset(("CCX", "CCZ", "CSWAP", "CCX_CARRY"))
GAP = 50
SHOTS = 1024

# 4b572141 stage op counts from tonylica's stages.json (verified in 20261124_tof_struct).
STAGES_900 = [
    ("01_lambda_selector", 19_845_490),
    ("02_classical_decoder_entry", 138_583),
    ("03_quantum_decoder_to_field_1", 12_419_616),
    ("04_field_1", 52_915),
    ("05_field_1_to_field_2", 831_418),
    ("06_field_2", 69_814),
    ("07_field_2_to_root_1330_phase", 9_093_322),
    ("08_lambda_phase", 73),
    ("09_root_1330_phase_to_field_3", 4_431_050),
    ("10_field_3", 19_925),
    ("11_field_3_to_field_4", 3_053_935),
    ("12_field_4", 21_410),
    ("13_decoder_return", 19_804_589),
    ("14_restore_gauges", 48),
]


def sha_of(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch_900() -> Path:
    z = next(p for p in input_root.rglob("submission.zip") if "quantum-ai-32-85306-ready" in p.as_posix())
    out = TMP / "q900.kmb"
    with zipfile.ZipFile(z) as zf:
        m = next(n for n in zf.namelist() if n.endswith("dqi.kmb"))
        with zf.open(m) as s, out.open("wb") as d:
            shutil.copyfileobj(s, d, length=1 << 20)
    return out


def fetch_891() -> Path:
    src = next(input_root.rglob("v2-dqi.kmb.xz"))
    out = TMP / "q891.kmb"
    with lzma.open(src, "rb") as s, out.open("wb") as d:
        shutil.copyfileobj(s, d, length=1 << 20)
    return out


def profile(kmx_path: Path, stage_ranges: list[tuple[str, int]] | None) -> dict:
    """Single pass: op hist, per-stage paid, gap-50 block census, window paid counts."""
    hist: Counter = Counter()
    stage_ops: Counter = Counter()
    stage_paid: Counter = Counter()
    stage_kind: dict[str, Counter] = defaultdict(Counter)
    blocks: dict[str, Counter] = defaultdict(Counter)
    win_paid: Counter = Counter()
    stack: list[str] = []
    deep: Counter = Counter()
    cur = None
    op_idx = 0
    paid_total = 0
    last_paid_op = -10**9
    bounds: list[int] = []
    if stage_ranges:
        acc = 0
        for name, n in stage_ranges:
            acc += n
            bounds.append(acc)
    b_i = 0
    t0 = time.time()

    with kmx_path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            l = raw.rstrip("\n")
            if not l or l.startswith(("APPEND_TO_REGISTER ", "REGISTER ", "SEMANTIC", "ANNOTATION")):
                continue
            if l.startswith("INFO_TAG "):
                try:
                    tag = l.split('"', 2)[1]
                except IndexError:
                    continue
                if tag.startswith("@enter:"):
                    stack.append(tag[7:])
                elif tag.startswith("@exit:") and stack:
                    stack.pop()
                continue
            op = l.split(" ", 1)[0]
            if op in ("PUSH_CONDITION", "POP_CONDITION"):
                hist[op] += 1
                op_idx += 1
                continue
            if stack:
                stage = stack[0]
                if len(stack) > 1:
                    deep["/".join(stack)] += 1
            elif stage_ranges:
                while b_i < len(bounds) - 1 and op_idx >= bounds[b_i]:
                    b_i += 1
                stage = stage_ranges[b_i][0]
            else:
                stage = "no_tag"
            hist[op] += 1
            stage_ops[stage] += 1
            if op in PAID:
                paid_total += 1
                stage_paid[stage] += 1
                stage_kind[stage][op] += 1
                win_paid[op_idx // 2_500_000] += 1
                if cur is None or stage != cur["stage"] or op_idx - last_paid_op > GAP:
                    if cur is not None:
                        blocks[cur["stage"]][tuple(cur["shape"])] += 1
                    cur = {"stage": stage, "shape": [0, 0, 0, 0]}
                idx = {"CCX": 0, "CCZ": 1, "CSWAP": 2}.get(op, 3)
                cur["shape"][idx] += 1
                last_paid_op = op_idx
            op_idx += 1
    if cur is not None:
        blocks[cur["stage"]][tuple(cur["shape"])] += 1

    print(f"  parsed {op_idx:,} ops, {paid_total:,} paid in {time.time()-t0:.0f}s", flush=True)
    return {
        "ops": op_idx,
        "paid_total": paid_total,
        "op_hist": dict(hist),
        "stage_ops": dict(stage_ops),
        "stage_paid": dict(stage_paid),
        "stage_kind": {k: dict(v) for k, v in stage_kind.items()},
        "blocks": {k: {f"{s[0]}-{s[1]}-{s[2]}-{s[3]}": v for s, v in c.most_common(200)} for k, c in blocks.items()},
        "window_paid": {str(k): v for k, v in sorted(win_paid.items())},
        "deep_tag_paths_top": deep.most_common(40),
    }


def dynamic_mean_t(circuit: km.Circuit, batches: int = 4, batch_size: int = 256) -> dict:
    spec = vdqi.ProblemSpecDQI.benchmark_instance(num_shots=batches * batch_size)
    syndrome_qubits, mbuc_bits, ancilla_qubits = vdqi.validate_registers(circuit, spec)
    syndrome_array, mbuc_array = km.array(syndrome_qubits), km.array(mbuc_bits)
    weight_probs = vdqi.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    tables = vdqi.FieldTables(km.GF2Field(spec.degree))
    seeds = np.random.SeedSequence(0x5170_2026, pool_size=8).generate_state(
        8 * batches, dtype=np.uint64
    ).reshape(-1, 2, 4)
    tot = 0
    val = 0
    ph = 0
    for b in range(batches):
        rng = np.random.default_rng(int.from_bytes(seeds[b, 0], "little"))
        syndromes, mbuc, phases = vdqi.sample_shots(spec, tables, rng, batch_size, weight_probs)
        sim = km.Simulator(batch_size=batch_size, debug_print=False, counting_operations=True,
                           seed=int.from_bytes(seeds[b, 1], "little"))
        sim.use_same_registers_as(circuit)
        inp = vdqi.to_bits(syndromes, spec.degree)
        sim.write_across_shots(syndrome_array, inp)
        sim.write_across_shots(mbuc_array, vdqi.to_bits(mbuc, spec.degree))
        sim.do(circuit)
        pf = sim.read_phase_flipped_across_shots()
        diff = sim.read_across_shots(syndrome_array) ^ inp
        junk = (sim.read_across_shots(ancilla_qubits) if len(ancilla_qubits)
                else np.zeros((0, batch_size), dtype=bool))
        ve = diff.any(axis=0) | junk.any(axis=0)
        val += int(ve.sum())
        ph += int(((pf ^ phases) & ~ve).sum())
        tot += int(sim.operation_statistics().num_toffoli_like)
    n = batches * batch_size
    return {"shots": n, "mean_toffoli": tot / n, "value_errors": val, "phase_errors": ph,
            "num_qubits": int(circuit.num_qubits), "num_bits": int(circuit.num_bits)}


def run(label: str, kmb: Path, stage_ranges) -> dict:
    sha = sha_of(kmb)
    t0 = time.time()
    c = km.Circuit.from_file(str(kmb), format="kmb")
    st = c.operation_statistics()
    base = {
        "label": label,
        "kmb_sha256": sha,
        "bytes": kmb.stat().st_size,
        "num_qubits": int(c.num_qubits),
        "num_bits": int(c.num_bits),
        "num_registers": int(c.num_registers),
        "num_ops": int(len(c)),
        "static_toffoli_like": int(st.num_toffoli_like),
        "reaction_depth": int(c.reaction_depth()),
        "op_hist_stats": dict(st),
    }
    print(f"{label}: Q={base['num_qubits']} ops={base['num_ops']:,} T={base['static_toffoli_like']:,} "
          f"depth={base['reaction_depth']:,} sha={sha[:12]}", flush=True)

    # register sanity + input/output contract
    spec = vdqi.ProblemSpecDQI.benchmark_instance(num_shots=256)
    synd, mbuc, anc = vdqi.validate_registers(c, spec)
    base["validate_registers"] = "OK"
    base["syndrome_qubits"] = len(synd)
    base["mbuc_bits"] = len(mbuc)
    base["ancilla_qubits"] = len(anc)

    base["dynamic_1024"] = dynamic_mean_t(c)
    print("  dynamic:", json.dumps(base["dynamic_1024"]), flush=True)

    kmx = TMP / f"{label}.kmx"
    c.to_file(str(kmx), format="kmx")
    del c
    base["profile"] = profile(kmx, stage_ranges)
    base["kmx_bytes"] = kmx.stat().st_size
    kmx.unlink(missing_ok=True)
    base["elapsed"] = round(time.time() - t0, 1)
    return base


def main() -> None:
    t0 = time.time()
    out = {}
    out["q900"] = run("q900", fetch_900(), STAGES_900)
    out["q891"] = run("q891", fetch_891(), None)

    a, b = out["q900"]["profile"], out["q891"]["profile"]
    # per-stage delta table (stage names differ between generators; keep both orders)
    delta = {
        "paid_900": a["paid_total"],
        "paid_891": b["paid_total"],
        "static_900": out["q900"]["static_toffoli_like"],
        "static_891": out["q891"]["static_toffoli_like"],
        "delta_static": out["q891"]["static_toffoli_like"] - out["q900"]["static_toffoli_like"],
        "meanT_900": out["q900"]["dynamic_1024"]["mean_toffoli"],
        "meanT_891": out["q891"]["dynamic_1024"]["mean_toffoli"],
        "delta_meanT": out["q891"]["dynamic_1024"]["mean_toffoli"] - out["q900"]["dynamic_1024"]["mean_toffoli"],
        "stage_paid_900": a["stage_paid"],
        "stage_paid_891": b["stage_paid"],
        "stage_ops_900": a["stage_ops"],
        "stage_ops_891": b["stage_ops"],
        "window_paid_900": a["window_paid"],
        "window_paid_891": b["window_paid"],
    }
    # block-shape multiset difference over the whole circuits
    ca = Counter()
    for s in a["blocks"].values():
        ca.update(s)
    cb = Counter()
    for s in b["blocks"].values():
        cb.update(s)
    rows = []
    for shape in set(ca) | set(cb):
        n = cb[shape] - ca[shape]
        per = sum(int(x) for x in shape.split("-"))
        if n:
            rows.append({"shape": shape, "count_900": ca[shape], "count_891": cb[shape],
                         "delta_blocks": n, "paid_per_block": per, "delta_paid": n * per})
    rows.sort(key=lambda r: -abs(r["delta_paid"]))
    delta["shape_diff_891_minus_900"] = rows[:50]
    delta["n_shapes_differ"] = len(rows)
    delta["delta_paid_accounted_by_top10"] = sum(r["delta_paid"] for r in rows[:10])
    out["delta"] = delta
    print("delta:", json.dumps({k: v for k, v in delta.items() if not isinstance(v, dict)}), flush=True)

    (WORK / "compare.json").write_text(json.dumps(out, indent=1))
    shutil.rmtree(TMP, ignore_errors=True)
    print("DONE", json.dumps({"elapsed": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
