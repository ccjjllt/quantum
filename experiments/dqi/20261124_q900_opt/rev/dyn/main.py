"""Finish the 890Q reverse attribution: per-stage DYNAMIC Toffoli + role of the extra CCX targets.

Stage chunks are split at cond-depth-0 tag boundaries and simulated in order in one simulator
(identical T / final state / phases vs the unsplit circuit — validated in probes/check_chunked_dynamic.py).
For each stage we also record, per CCX, whether its target is a syndrome wire (an `S*` register member)
or a private work wire, and the control-wire roles, to characterise the reverse-only arithmetic.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

WORK = Path("/kaggle/working")
TMP = Path("/tmp/dyn2")
TMP.mkdir(parents=True, exist_ok=True)

input_root = Path("/kaggle/input")
verifiers_dir = next(input_root.rglob("verify_submission_dqi.py")).parents[1]
kickmix_dir = verifiers_dir.parent / "kickmix"
sys.path.insert(0, str(kickmix_dir))
sys.path.insert(1, str(verifiers_dir))

import kickmix as km  # noqa: E402
from dqi import verify_submission_dqi as vdqi  # noqa: E402

PAID = frozenset(("CCX", "CCZ", "CSWAP", "CCX_CARRY"))
BATCHES, BATCH = 4, 256


def fetch_890() -> Path:
    z = next(p for p in input_root.rglob("submission.zip") if "shut-up-and-calculate" in p.as_posix())
    out = TMP / "q890.kmb"
    with zipfile.ZipFile(z) as zf:
        m = next(n for n in zf.namelist() if n.endswith("dqi.kmb"))
        with zf.open(m) as s, out.open("wb") as d:
            shutil.copyfileobj(s, d, length=1 << 20)
    return out


def split_and_tag(kmx: Path) -> tuple[list[dict], dict]:
    """Split at cond-depth-0 top-level tag boundaries and collect per-stage CCX target roles."""
    reg_append: dict[str, list[int]] = {}
    reg_name: dict[str, str] = {}
    syndrome: set[int] = set()
    chunks: list[dict] = []
    roles: dict[str, Counter] = defaultdict(Counter)
    cond = 0
    op_idx = 0
    chunk_no = 0
    stack: list[str] = []
    cur_name = "prefix"
    cur_ops = cur_paid = 0
    fh = (TMP / f"c{chunk_no:03d}.kmx").open("w", encoding="utf-8")

    def close(name: str) -> None:
        nonlocal fh, chunk_no, cur_ops, cur_paid
        fh.close()
        if cur_ops:
            chunks.append({"idx": chunk_no, "stage": name, "path": str(TMP / f"c{chunk_no:03d}.kmx"),
                           "ops": cur_ops, "static_paid": cur_paid})
        else:
            Path(TMP / f"c{chunk_no:03d}.kmx").unlink(missing_ok=True)
        chunk_no += 1
        cur_ops = cur_paid = 0
        fh = (TMP / f"c{chunk_no:03d}.kmx").open("w", encoding="utf-8")

    with kmx.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            l = raw.rstrip("\n")
            if not l or l.startswith(("SEMANTIC", "ANNOTATION")):
                continue
            if l.startswith("APPEND_TO_REGISTER "):
                p = l.split()
                if p[1][0] == "q":
                    reg_append.setdefault(p[2], []).append(int(p[1][1:]))
                continue
            if l.startswith("REGISTER "):
                p = l.split()
                reg_name[p[1]] = p[2].strip('"')
                continue
            if l.startswith("INFO_TAG "):
                try:
                    tag = l.split('"', 2)[1]
                except IndexError:
                    continue
                entering = tag.startswith("@enter:")
                name = tag[7:] if entering else tag[6:] if tag.startswith("@exit:") else ""
                if cond == 0 and entering and not stack:
                    close(cur_name)
                    cur_name = name
                elif cond == 0 and not entering and len(stack) == 1 and stack[0] == name:
                    close(cur_name)
                    cur_name = "between"
                if entering:
                    stack.append(name)
                elif stack:
                    stack.pop()
                continue
            p = l.split(" ")
            op = p[0]
            if op == "PUSH_CONDITION":
                cond += 1
            elif op == "POP_CONDITION":
                cond = max(0, cond - 1)
            stage = stack[0] if stack else cur_name
            if op == "CCX" and len(p) >= 4:
                tgt = int(p[3][1:])
                roles[stage]["syndrome_target" if tgt in syndrome else "work_target"] += 1
            elif op == "CCZ" and len(p) >= 3:
                a, b = int(p[1][1:]), int(p[2][1:])
                roles[stage][f"ccz_{int(a in syndrome)}{int(b in syndrome)}"] += 1
            fh.write(l + "\n")
            cur_ops += 1
            if op in PAID:
                cur_paid += 1
            op_idx += 1
    close(cur_name)
    for rid, name in reg_name.items():
        if name.startswith("S"):
            syndrome.update(reg_append.get(rid, []))
    return chunks, {"syndrome_qubits": len(syndrome), "roles": {k: dict(v) for k, v in roles.items()}}


def main() -> None:
    t0 = time.time()
    kmb = fetch_890()
    c = km.Circuit.from_file(str(kmb), format="kmb")
    kmx = TMP / "q890.kmx"
    c.to_file(str(kmx), format="kmx")
    print(f"Q={int(c.num_qubits)} ops={len(c):,} T={int(c.operation_statistics().num_toffoli_like):,}", flush=True)
    chunks, meta = split_and_tag(kmx)
    kmx.unlink(missing_ok=True)
    print(f"chunks={len(chunks)} syndrome={meta['syndrome_qubits']}", flush=True)
    for ch in chunks:
        print(f"   {ch['stage']:<12} ops={ch['ops']:>9,} paid={ch['static_paid']:>7,}", flush=True)

    loaded = [(ch["stage"], km.Circuit.from_file(ch["path"], format="kmx")) for ch in chunks]
    spec = vdqi.ProblemSpecDQI.benchmark_instance(num_shots=BATCHES * BATCH)
    synd, mbuc, anc = vdqi.validate_registers(c, spec)
    synd_a, mbuc_a = km.array(synd), km.array(mbuc)
    w = vdqi.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    tables = vdqi.FieldTables(km.GF2Field(spec.degree))
    seeds = np.random.SeedSequence(0x5170_2026, pool_size=8).generate_state(
        8 * BATCHES, dtype=np.uint64).reshape(-1, 2, 4)
    per = defaultdict(float)
    val = ph = 0
    t_sim = time.time()
    for b in range(BATCHES):
        rng = np.random.default_rng(int.from_bytes(seeds[b, 0], "little"))
        syndromes, mbucv, phases = vdqi.sample_shots(spec, tables, rng, BATCH, w)
        sim = km.Simulator(batch_size=BATCH, debug_print=False, counting_operations=True,
                           seed=int.from_bytes(seeds[b, 1], "little"))
        sim.use_same_registers_as(c)
        inp = vdqi.to_bits(syndromes, spec.degree)
        sim.write_across_shots(synd_a, inp)
        sim.write_across_shots(mbuc_a, vdqi.to_bits(mbucv, spec.degree))
        for name, ch in loaded:
            sim.clear_operation_statistics()
            sim.do(ch)
            per[name] += int(sim.operation_statistics().num_toffoli_like) / (BATCHES * BATCH)
        pf = sim.read_phase_flipped_across_shots()
        diff = sim.read_across_shots(synd_a) ^ inp
        junk = (sim.read_across_shots(anc) if len(anc) else np.zeros((0, BATCH), dtype=bool))
        ve = diff.any(axis=0) | junk.any(axis=0)
        val += int(ve.sum())
        ph += int(((pf ^ phases) & ~ve).sum())
    print(f"sim {time.time()-t_sim:.0f}s total T={sum(per.values()):.1f} val={val} ph={ph}", flush=True)

    out = {
        "num_qubits": int(c.num_qubits),
        "static_toffoli": int(c.operation_statistics().num_toffoli_like),
        "stage_dynamic_meanT": {k: round(v, 2) for k, v in per.items()},
        "stage_static_paid": {ch["stage"]: ch["static_paid"] for ch in chunks},
        "stage_ops": {ch["stage"]: ch["ops"] for ch in chunks},
        "exec_ratio": {ch["stage"]: round(per[ch["stage"]] / ch["static_paid"], 4)
                       for ch in chunks if ch["static_paid"]},
        "ccx_roles": meta["roles"],
        "value_errors": val, "phase_errors": ph,
    }
    (WORK / "rev_dyn.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"dynamic": out["stage_dynamic_meanT"], "exec": out["exec_ratio"],
                      "roles": out["ccx_roles"]})[:1500], flush=True)
    shutil.rmtree(TMP, ignore_errors=True)
    print("DONE", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
