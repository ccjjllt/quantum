"""Build the public `syed3000` D70 Lane B v2 890Q DQI generator (default profile) and profile it.

Phases:
  0. inventory of `dqi_generator/` (paths, sizes) + README/entry-point dump + `build.py --help`
  1. build with VQCC_COMPETITION_DIR set to the competition root (default profile)
  2. verify the produced .kmb against any receipt/manifest SHA found in the portfolio
  3. profile: Q, num_bits, registers, static Toffoli, depth, 1,024-shot dynamic mean T,
     per-stage static paid + kinds (INFO_TAG stage tags when present), plus the paid-run census
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/kaggle/working")
TMP = Path("/tmp/d70")
TMP.mkdir(parents=True, exist_ok=True)

input_root = Path("/kaggle/input")
verifier_file = next(input_root.rglob("verify_submission_dqi.py"))
verifiers_dir = verifier_file.parents[1]
comp_root = verifiers_dir.parent
sys.path.insert(0, str(comp_root / "kickmix"))
sys.path.insert(1, str(verifiers_dir))

PAID = frozenset(("CCX", "CCZ", "CSWAP", "CCX_CARRY"))
OUT = WORK / "d70"


def sha256_file(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inventory(tag: str) -> list[dict]:
    roots = [p for p in input_root.iterdir() if tag in p.name]
    rows = []
    for r in roots:
        for p in sorted(r.rglob("*")):
            if p.is_file():
                rows.append({"rel": str(p.relative_to(r)), "size": p.stat().st_size})
    return rows


def find_generator() -> Path:
    cands = [p for p in input_root.rglob("build.py") if "dqi_generator" in p.as_posix()]
    if not cands:
        cands = [p for p in input_root.rglob("build.py")]
    for p in cands:
        print("  build.py candidate:", p, flush=True)
    return cands[0]


def main() -> None:
    t0 = time.time()
    env = dict(os.environ)
    env["VQCC_COMPETITION_DIR"] = str(comp_root)
    env["PYTHONPATH"] = os.pathsep.join([str(comp_root / "kickmix"), str(verifiers_dir)])
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    inv = inventory("vqcc-own-circuit-portfolio")
    print(f"portfolio files: {len(inv)}, bytes={sum(r['size'] for r in inv)/1e6:.1f}MB", flush=True)
    gen_dir = find_generator().parent
    print("generator dir:", gen_dir, flush=True)
    for r in inv[:400]:
        print(f"   {r['rel']}  {r['size']/1e6:.3f}MB", flush=True)

    # README + help
    for name in ("README.md", "README.rst", "readme.md"):
        p = gen_dir / name
        if p.exists():
            print(f"\n===== {name} =====\n{p.read_text(errors='replace')[:6000]}", flush=True)
    try:
        h = subprocess.run([sys.executable, "build.py", "--help"], cwd=gen_dir, env=env,
                           capture_output=True, text=True, timeout=300)
        print(f"\n===== build.py --help (rc={h.returncode}) =====\n{h.stdout[-4000:]}\n{h.stderr[-2000:]}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print("help failed:", exc, flush=True)

    # build
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "build.py", "--out", str(OUT)]
    print(f"\n===== build: {' '.join(cmd)} (cwd={gen_dir}, VQCC_COMPETITION_DIR={comp_root}) =====", flush=True)
    t_build = time.time()
    b = subprocess.run(cmd, cwd=gen_dir, env=env, capture_output=True, text=True, timeout=7200)
    print(f"build rc={b.returncode} in {time.time()-t_build:.0f}s", flush=True)
    print("--- stdout tail ---\n" + b.stdout[-6000:], flush=True)
    print("--- stderr tail ---\n" + b.stderr[-4000:], flush=True)

    kmbs = sorted(OUT.rglob("*.kmb"))
    print("produced:", [(str(p.relative_to(OUT)), p.stat().st_size) for p in kmbs], flush=True)
    out = {"inventory_n": len(inv), "gen_dir": str(gen_dir), "build_rc": b.returncode,
           "build_stdout_tail": b.stdout[-6000:], "build_stderr_tail": b.stderr[-3000:],
           "build_seconds": round(time.time() - t_build, 1),
           "kmbs": [{"rel": str(p.relative_to(OUT)), "size": p.stat().st_size, "sha256": sha256_file(p)} for p in kmbs]}
    if not kmbs:
        (WORK / "d70.json").write_text(json.dumps(out, indent=1))
        print("NO KMB PRODUCED", flush=True)
        return

    # receipts / manifests anywhere in the portfolio
    receipts = []
    for p in (p for p in input_root.rglob("*") if p.is_file() and "vqcc-own-circuit-portfolio" in p.as_posix()):
        if p.suffix in (".json", ".txt", ".md", ".sha256") and p.stat().st_size < 5_000_000:
            try:
                txt = p.read_text(errors="replace")
            except OSError:
                continue
            for k in out["kmbs"]:
                if k["sha256"] in txt:
                    receipts.append({"file": str(p.relative_to(p.parts[0])), "matched": k["sha256"]})
    out["receipt_matches"] = receipts
    print("receipt matches:", receipts, flush=True)

    # profile
    import kickmix as km
    from dqi import verify_submission_dqi as vdqi
    import numpy as np

    kmb = OUT / kmbs[0]["rel"]
    c = km.Circuit.from_file(str(kmb), format="kmb")
    st = c.operation_statistics()
    base = {"label": kmbs[0]["rel"], "sha256": kmbs[0]["sha256"], "bytes": kmb.stat().st_size,
            "num_qubits": int(c.num_qubits), "num_bits": int(c.num_bits),
            "num_registers": int(c.num_registers), "num_ops": int(len(c)),
            "static_toffoli_like": int(st.num_toffoli_like), "reaction_depth": int(c.reaction_depth()),
            "op_hist": dict(st)}
    print("built circuit:", json.dumps({k: v for k, v in base.items() if k != "op_hist"}), flush=True)
    try:
        vdqi.validate_registers(c, vdqi.ProblemSpecDQI.benchmark_instance(num_shots=256))
        base["validate_registers"] = "OK"
    except Exception as exc:  # noqa: BLE001
        base["validate_registers"] = f"FAIL: {exc}"

    # dynamic 1,024 shots
    spec = vdqi.ProblemSpecDQI.benchmark_instance(num_shots=1024)
    synd, mbuc, anc = vdqi.validate_registers(c, spec)
    synd_a, mbuc_a = km.array(synd), km.array(mbuc)
    w = vdqi.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    tables = vdqi.FieldTables(km.GF2Field(spec.degree))
    seeds = np.random.SeedSequence(0x5170_2026, pool_size=8).generate_state(32, dtype=np.uint64).reshape(-1, 2, 4)
    tot = val = ph = 0
    for b_i in range(4):
        rng = np.random.default_rng(int.from_bytes(seeds[b_i, 0], "little"))
        syndromes, mbucv, phases = vdqi.sample_shots(spec, tables, rng, 256, w)
        sim = km.Simulator(batch_size=256, debug_print=False, counting_operations=True,
                           seed=int.from_bytes(seeds[b_i, 1], "little"))
        sim.use_same_registers_as(c)
        inp = vdqi.to_bits(syndromes, spec.degree)
        sim.write_across_shots(synd_a, inp)
        sim.write_across_shots(mbuc_a, vdqi.to_bits(mbucv, spec.degree))
        sim.do(c)
        pf = sim.read_phase_flipped_across_shots()
        diff = sim.read_across_shots(synd_a) ^ inp
        junk = (sim.read_across_shots(anc) if len(anc) else np.zeros((0, 256), dtype=bool))
        ve = diff.any(axis=0) | junk.any(axis=0)
        val += int(ve.sum())
        ph += int(((pf ^ phases) & ~ve).sum())
        tot += int(sim.operation_statistics().num_toffoli_like)
    base["dynamic_1024"] = {"mean_toffoli": tot / 1024, "value_errors": val, "phase_errors": ph}
    print("dynamic:", json.dumps(base["dynamic_1024"]), flush=True)

    # stage profile
    kmx = TMP / "d70.kmx"
    c.to_file(str(kmx), format="kmx")
    del c
    stage_ops: Counter = Counter()
    stage_paid: Counter = Counter()
    stage_kind: dict[str, Counter] = defaultdict(Counter)
    stack: list[str] = []
    runs: dict[str, Counter] = defaultdict(Counter)
    run = None
    last_paid = -10**9
    op_idx = 0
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
                if tag.startswith("@enter:"):
                    stack.append(tag[7:])
                elif tag.startswith("@exit:") and stack:
                    stack.pop()
                continue
            op = l.split(" ", 1)[0]
            if op in ("PUSH_CONDITION", "POP_CONDITION"):
                op_idx += 1
                continue
            stage = stack[0] if stack else "no_tag"
            stage_ops[stage] += 1
            if op in PAID:
                stage_paid[stage] += 1
                stage_kind[stage][op] += 1
                if run is None or stage != run["stage"] or op_idx - last_paid > 50:
                    if run is not None:
                        runs[run["stage"]][min(run["n"], 60)] += 1
                    run = {"stage": stage, "n": 0}
                run["n"] += 1
                last_paid = op_idx
            op_idx += 1
    if run is not None:
        runs[run["stage"]][min(run["n"], 60)] += 1
    kmx.unlink(missing_ok=True)

    base["stage_ops"] = dict(stage_ops)
    base["stage_paid"] = dict(stage_paid)
    base["stage_kind"] = {k: dict(v) for k, v in stage_kind.items()}
    base["run_hist_by_stage"] = {k: dict(v) for k, v in runs.items()}
    total = sum(stage_paid.values())
    print("\nper-stage static paid (total %d):" % total, flush=True)
    for s in sorted(stage_paid, key=lambda x: -stage_paid[x]):
        print(f"   {s:<28} ops={stage_ops[s]:>10,} paid={stage_paid[s]:>7,} kinds={stage_kind[s]} "
              f"runs={dict(list(runs[s].items())[:6])}", flush=True)

    out["circuit"] = base
    (WORK / "d70.json").write_text(json.dumps(out, indent=1))
    shutil.rmtree(TMP, ignore_errors=True)
    print("DONE", json.dumps({"q": base["num_qubits"], "staticT": base["static_toffoli_like"],
                              "meanT": base["dynamic_1024"]["mean_toffoli"],
                              "elapsed": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
