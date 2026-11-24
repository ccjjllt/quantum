"""Per-stage DYNAMIC Toffoli comparison: 890Q (rithvikredrouthu notebook) vs 900Q `4b572141`.

Both tapes are split into contiguous stage chunks at boundaries where the conditional depth is 0
(tag boundaries for the 891Q, the 14 `stages.json` op ranges for the 900Q), then 1,024 shots are run
through one simulator, stage by stage, accumulating `num_toffoli_like` per chunk. This is the only way
to attribute the gap when static and dynamic counts differ (891Q: 397,194 static vs ~327k dynamic).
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
TMP = Path("/tmp/dyn")
TMP.mkdir(parents=True, exist_ok=True)

input_root = Path("/kaggle/input")
verifiers_dir = next(input_root.rglob("verify_submission_dqi.py")).parents[1]
kickmix_dir = verifiers_dir.parent / "kickmix"
sys.path.insert(0, str(kickmix_dir))
sys.path.insert(1, str(verifiers_dir))

import kickmix as km  # noqa: E402
from dqi import verify_submission_dqi as vdqi  # noqa: E402

PAID = frozenset(("CCX", "CCZ", "CSWAP", "CCX_CARRY"))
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
BATCHES, BATCH = 4, 256


def fetch_900() -> Path:
    z = next(p for p in input_root.rglob("submission.zip") if "quantum-ai-32-85306-ready" in p.as_posix())
    out = TMP / "q900.kmb"
    with zipfile.ZipFile(z) as zf:
        m = next(n for n in zf.namelist() if n.endswith("dqi.kmb"))
        with zf.open(m) as s, out.open("wb") as d:
            shutil.copyfileobj(s, d, length=1 << 20)
    return out


def fetch_890() -> Path:
    z = next(p for p in input_root.rglob("submission.zip") if "shut-up-and-calculate" in p.as_posix())
    out = TMP / "q890.kmb"
    with zipfile.ZipFile(z) as zf:
        m = next(n for n in zf.namelist() if n.endswith("dqi.kmb"))
        with zf.open(m) as s, out.open("wb") as d:
            shutil.copyfileobj(s, d, length=1 << 20)
    return out


def split_chunks(kmx: Path, tag_mode: bool, stage_ranges=None) -> list[dict]:
    """Split a kmx into contiguous chunks at cond-depth-0 stage boundaries."""
    chunks: list[dict] = []
    cond = 0
    op_idx = 0
    stack: list[str] = []
    chunk_no = 0
    cur_name = "prefix"
    cur_ops = 0
    cur_paid = 0
    fh = (TMP / f"chunk_{chunk_no:03d}.kmx").open("w", encoding="utf-8")
    bounds = []
    if stage_ranges:
        acc = 0
        for name, n in stage_ranges:
            acc += n
            bounds.append(acc)
    b_i = 0

    def close(name: str) -> None:
        nonlocal fh, chunk_no, cur_ops, cur_paid
        fh.close()
        if cur_ops:
            chunks.append({"idx": chunk_no, "stage": name, "path": str(TMP / f"chunk_{chunk_no:03d}.kmx"),
                           "ops": cur_ops, "static_paid": cur_paid})
        else:
            Path(TMP / f"chunk_{chunk_no:03d}.kmx").unlink(missing_ok=True)
        chunk_no += 1
        cur_ops, cur_paid = 0, 0
        fh = (TMP / f"chunk_{chunk_no:03d}.kmx").open("w", encoding="utf-8")

    with kmx.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            l = raw.rstrip("\n")
            if not l or l.startswith(("APPEND_TO_REGISTER ", "REGISTER ", "SEMANTIC", "ANNOTATION")):
                continue
            if l.startswith("INFO_TAG "):
                try:
                    tag = l.split('"', 2)[1]
                except IndexError:
                    continue
                entering = tag.startswith("@enter:")
                leaving = tag.startswith("@exit:")
                name = tag[7:] if entering else tag[6:] if leaving else ""
                if cond == 0 and entering and not stack:
                    close(cur_name)
                    cur_name = name
                elif cond == 0 and leaving and len(stack) == 1 and stack[0] == name:
                    close(cur_name)
                    cur_name = "between"
                if entering:
                    stack.append(name)
                elif leaving and stack:
                    stack.pop()
                continue
            if stage_ranges and cond == 0:
                while b_i < len(bounds) - 1 and op_idx >= bounds[b_i]:
                    b_i += 1
                    close(stage_ranges[b_i - 1][0])
                    cur_name = stage_ranges[b_i][0]
            tok0 = l.split(" ", 1)[0]
            if tok0 == "PUSH_CONDITION":
                cond += 1
            elif tok0 == "POP_CONDITION":
                cond = max(0, cond - 1)
            fh.write(l + "\n")
            cur_ops += 1
            if tok0 in PAID:
                cur_paid += 1
            op_idx += 1
    close(cur_name)
    # merge chunks that are not split at a safe boundary (defensive: cond>0 at EOF)
    return chunks


def per_stage_dynamic(circuit: km.Circuit, chunks: list[dict]) -> dict:
    loaded = [(c["stage"], km.Circuit.from_file(c["path"], format="kmx"), c["ops"], c["static_paid"]) for c in chunks]
    spec = vdqi.ProblemSpecDQI.benchmark_instance(num_shots=BATCHES * BATCH)
    synd, mbuc, anc = vdqi.validate_registers(circuit, spec)
    synd_a, mbuc_a = km.array(synd), km.array(mbuc)
    w = vdqi.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    tables = vdqi.FieldTables(km.GF2Field(spec.degree))
    seeds = np.random.SeedSequence(0x5170_2026, pool_size=8).generate_state(
        8 * BATCHES, dtype=np.uint64
    ).reshape(-1, 2, 4)
    per_chunk = defaultdict(float)
    static_by_stage = defaultdict(int)
    ops_by_stage = defaultdict(int)
    val = ph = 0
    t0 = time.time()
    for b in range(BATCHES):
        rng = np.random.default_rng(int.from_bytes(seeds[b, 0], "little"))
        syndromes, mbucv, phases = vdqi.sample_shots(spec, tables, rng, BATCH, w)
        sim = km.Simulator(batch_size=BATCH, debug_print=False, counting_operations=True,
                           seed=int.from_bytes(seeds[b, 1], "little"))
        sim.use_same_registers_as(circuit)
        inp = vdqi.to_bits(syndromes, spec.degree)
        sim.write_across_shots(synd_a, inp)
        sim.write_across_shots(mbuc_a, vdqi.to_bits(mbucv, spec.degree))
        for name, ch, nops, npaid in loaded:
            sim.clear_operation_statistics()
            sim.do(ch)
            per_chunk[name] += int(sim.operation_statistics().num_toffoli_like) / (BATCHES * BATCH)
            static_by_stage[name] += npaid
            ops_by_stage[name] += nops
        pf = sim.read_phase_flipped_across_shots()
        diff = sim.read_across_shots(synd_a) ^ inp
        junk = (sim.read_across_shots(anc) if len(anc) else np.zeros((0, BATCH), dtype=bool))
        ve = diff.any(axis=0) | junk.any(axis=0)
        val += int(ve.sum())
        ph += int(((pf ^ phases) & ~ve).sum())
    for _, ch, _, _ in loaded:
        del ch
    return {
        "chunks": len(loaded),
        "seconds": round(time.time() - t0, 1),
        "mean_toffoli_total": sum(per_chunk.values()),
        "value_errors": val,
        "phase_errors": ph,
        "stage_meanT": {k: round(v, 3) for k, v in per_chunk.items()},
        "stage_static_paid": dict(static_by_stage),
        "stage_ops": dict(ops_by_stage),
    }


def main() -> None:
    t0 = time.time()
    out = {}
    for label, path, tag_mode, ranges in (
        ("q900", fetch_900(), False, STAGES_900),
        ("q890", fetch_890(), True, None),
    ):
        c = km.Circuit.from_file(str(path), format="kmb")
        kmx = TMP / f"{label}.kmx"
        c.to_file(str(kmx), format="kmx")
        chunks = split_chunks(kmx, tag_mode, ranges)
        kmx.unlink(missing_ok=True)
        print(f"{label}: Q={int(c.num_qubits)} ops={len(c):,} T={int(c.operation_statistics().num_toffoli_like):,} "
              f"chunks={len(chunks)}", flush=True)
        prof = per_stage_dynamic(c, chunks)
        prof.update({
            "num_qubits": int(c.num_qubits),
            "num_ops": int(len(c)),
            "static_toffoli": int(c.operation_statistics().num_toffoli_like),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest() if path.stat().st_size < 1 else None,
        })
        print(f"  dynamic total={prof['mean_toffoli_total']:.1f} val={prof['value_errors']} ph={prof['phase_errors']}", flush=True)
        out[label] = prof
        for cc in chunks:
            Path(cc["path"]).unlink(missing_ok=True)
        del c

    (WORK / "per_stage.json").write_text(json.dumps(out, indent=1))
    shutil.rmtree(TMP, ignore_errors=True)
    print("DONE", json.dumps({"elapsed": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
