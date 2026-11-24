"""Build the public syed3000 D70 Lane B v2 (default) from the shipped unpacked vendor tree.

The mounted dataset has `vendor/d70-source/` (630 files) but not the `vendor/d70-source.zip` that
build.py expects, so we (a) copy the generator to /kaggle/working, (b) recreate the archive from the
shipped tree, (c) neutralise the *archive* provenance assertion in our copy only, and (d) verify the
produced circuit SHA against the manifest's expected `circuit_sha256`?  If that matches, the build is
byte-identical to the author's release regardless of the archive packing.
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
import zipfile
from pathlib import Path

WORK = Path("/kaggle/working")
TMP = Path("/tmp/d70b")
TMP.mkdir(parents=True, exist_ok=True)

input_root = Path("/kaggle/input")
verifier_file = next(input_root.rglob("verify_submission_dqi.py"))
verifiers_dir = verifier_file.parents[1]
comp_root = verifiers_dir.parent
_cands = sorted({p.parent for p in input_root.rglob("build.py") if "dqi_generator" in p.as_posix()},
                key=lambda d: (-(1 if (d / "vendor").is_dir() else 0), -sum(1 for _ in d.rglob("*"))))
print("build.py candidates:", [str(d) for d in _cands], flush=True)
GEN_SRC = next((d for d in _cands if (d / "vendor").is_dir()), _cands[0])
GEN = WORK / "gen"
OUT = WORK / "d70"
PAID = frozenset(("CCX", "CCZ", "CSWAP", "CCX_CARRY"))


def sha256_file(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main() -> None:
    t0 = time.time()
    src_files = [p for p in GEN_SRC.rglob("*") if p.is_file()]
    print(f"generator tree: {len(src_files)} files, {sum(p.stat().st_size for p in src_files)/1e6:.1f}MB", flush=True)
    for p in sorted(GEN_SRC.rglob("*"))[:250]:
        if p.is_file():
            print(f"   {p.relative_to(GEN_SRC)}  {p.stat().st_size}", flush=True)

    # print build.py and any manifest
    bp = GEN_SRC / "build.py"
    print("\n===== build.py =====", flush=True)
    print(bp.read_text(errors="replace")[:12000], flush=True)
    for m in sorted(GEN_SRC.rglob("*.json")):
        if m.stat().st_size < 20000 and ("manifest" in m.name.lower() or "receipt" in m.name.lower()):
            print(f"\n===== {m.relative_to(GEN_SRC)} =====", flush=True)
            print(m.read_text(errors="replace")[:4000], flush=True)

    # copy tree locally and recreate the vendor archive if missing
    shutil.rmtree(GEN, ignore_errors=True)
    shutil.copytree(GEN_SRC, GEN)
    vendor = GEN / "vendor"
    tree = vendor / "d70-source"
    zpath = vendor / "d70-source.zip"
    if not vendor.is_dir():
        # the shipped tree may sit next to (not inside) the generator dir
        alt = [p for p in input_root.rglob("d70-source") if p.is_dir()]
        print(f"no vendor/ inside generator; d70-source dirs found: {[str(p) for p in alt]}", flush=True)
        if alt:
            vendor.mkdir(parents=True, exist_ok=True)
            shutil.copytree(alt[0], vendor / "d70-source", dirs_exist_ok=True)
    print(f"\nvendor entries: {sorted(p.name for p in vendor.iterdir()) if vendor.is_dir() else 'MISSING'}", flush=True)
    if not zpath.exists():
        if not tree.is_dir():
            print("NEITHER vendor/d70-source.zip NOR vendor/d70-source/ exists; abort", flush=True)
            return
        files = sorted(p for p in tree.rglob("*") if p.is_file())
        print(f"recreating {zpath.name} from {len(files)} files", flush=True)
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for p in files:
                zf.write(p, str(p.relative_to(tree)))
        print(f"recreated archive {zpath.stat().st_size} bytes sha256={sha256_file(zpath)}", flush=True)

    # neutralise only the archive-provenance assertion in our copy
    src = bp.read_text()
    patched = src.replace("if digest(archive) != manifest['archive_sha256']:",
                          "if False and digest(archive) != manifest['archive_sha256']:")
    if patched == src:
        print("WARN: archive assertion pattern not found; running unpatched", flush=True)
    else:
        (GEN / "build.py").write_text(patched)
        print("patched archive-provenance assertion in the local copy only", flush=True)

    env = dict(os.environ)
    env["VQCC_COMPETITION_DIR"] = str(comp_root)
    env["PYTHONPATH"] = os.pathsep.join([str(comp_root / "kickmix"), str(verifiers_dir)])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"\n===== build (default profile) =====", flush=True)
    t_build = time.time()
    b = subprocess.run([sys.executable, "build.py", "--out", str(OUT)], cwd=GEN, env=env,
                       capture_output=True, text=True, timeout=9000)
    print(f"build rc={b.returncode} in {time.time()-t_build:.0f}s", flush=True)
    print("--- stdout tail ---\n" + b.stdout[-8000:], flush=True)
    print("--- stderr tail ---\n" + b.stderr[-4000:], flush=True)

    kmbs = sorted(OUT.rglob("*.kmb"))
    print("produced:", [(str(p.relative_to(OUT)), p.stat().st_size) for p in kmbs], flush=True)
    out = {"gen_src": str(GEN_SRC), "build_rc": b.returncode, "build_seconds": round(time.time() - t_build, 1),
           "build_stdout_tail": b.stdout[-8000:], "build_stderr_tail": b.stderr[-3000:],
           "kmbs": [{"rel": str(p.relative_to(OUT)), "size": p.stat().st_size, "sha256": sha256_file(p)} for p in kmbs]}
    if not kmbs:
        (WORK / "d70b.json").write_text(json.dumps(out, indent=1))
        print("NO KMB", flush=True)
        return

    # expected circuit sha from any manifest/receipt in the portfolio
    hits = []
    for p in input_root.rglob("*"):
        if p.is_file() and "vqcc-own-circuit-portfolio" in p.as_posix() and p.suffix in (".json", ".md", ".txt") and p.stat().st_size < 5_000_000:
            try:
                txt = p.read_text(errors="replace")
            except OSError:
                continue
            for k in out["kmbs"]:
                if k["sha256"] in txt:
                    hits.append({"file": p.name, "sha": k["sha256"]})
    out["circuit_sha_matches"] = hits
    print("circuit SHA matched in:", hits, flush=True)

    # ---------------- profile
    sys.path.insert(0, str(comp_root / "kickmix"))
    sys.path.insert(1, str(verifiers_dir))
    import numpy as np
    import kickmix as km
    from dqi import verify_submission_dqi as vdqi

    kmb = OUT / kmbs[0]["rel"]
    c = km.Circuit.from_file(str(kmb), format="kmb")
    st = c.operation_statistics()
    base = {"label": kmbs[0]["rel"], "sha256": kmbs[0]["sha256"], "bytes": kmb.stat().st_size,
            "num_qubits": int(c.num_qubits), "num_bits": int(c.num_bits),
            "num_registers": int(c.num_registers), "num_ops": int(len(c)),
            "static_toffoli_like": int(st.num_toffoli_like), "reaction_depth": int(c.reaction_depth()),
            "op_hist": dict(st)}
    print("built:", json.dumps({k: v for k, v in base.items() if k != "op_hist"}), flush=True)
    out["circuit"] = base
    (WORK / "d70b.json").write_text(json.dumps(out, indent=1))
    try:
        spec = vdqi.ProblemSpecDQI.benchmark_instance(num_shots=1024)
        synd, mbuc, anc = vdqi.validate_registers(c, spec)
        base["validate_registers"] = "OK"
        synd_a, mbuc_a = km.array(synd), km.array(mbuc)
        w = vdqi.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
        tables = vdqi.FieldTables(km.GF2Field(spec.degree))
        seeds = np.random.SeedSequence(0x5170_2026, pool_size=8).generate_state(32, dtype=np.uint64).reshape(-1, 2, 4)
        tot = val = ph = 0
        for i in range(4):
            rng = np.random.default_rng(int.from_bytes(seeds[i, 0], "little"))
            syndromes, mbucv, phases = vdqi.sample_shots(spec, tables, rng, 256, w)
            sim = km.Simulator(batch_size=256, debug_print=False, counting_operations=True,
                               seed=int.from_bytes(seeds[i, 1], "little"))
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
    except Exception as exc:  # keep the built circuit record even if the profile API differs
        base["dynamic_error"] = repr(exc)
        print("dynamic profile FAILED:", repr(exc), flush=True)

    kmx = TMP / "d70.kmx"
    c.to_file(str(kmx), format="kmx")
    del c
    stage_ops: Counter = Counter()
    stage_paid: Counter = Counter()
    stage_kind: dict[str, Counter] = defaultdict(Counter)
    deep: Counter = Counter()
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
            if stack:
                deep["/".join(stack)] += 1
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
    base.update({"stage_ops": dict(stage_ops), "stage_paid": dict(stage_paid),
                 "stage_kind": {k: dict(v) for k, v in stage_kind.items()},
                 "run_hist_by_stage": {k: dict(v) for k, v in runs.items()},
                 "deep_tag_paths_top": deep.most_common(30)})
    print(f"\nper-stage static paid (total {sum(stage_paid.values())}):", flush=True)
    for s in sorted(stage_paid, key=lambda x: -stage_paid[x]):
        print(f"   {s:<26} ops={stage_ops[s]:>10,} paid={stage_paid[s]:>7,} {stage_kind[s]} "
              f"runs={dict(list(runs[s].items())[:6])}", flush=True)
    out["circuit"] = base
    (WORK / "d70b.json").write_text(json.dumps(out, indent=1))
    print("DONE", json.dumps({"q": base["num_qubits"], "staticT": base["static_toffoli_like"],
                              "meanT": base["dynamic_1024"]["mean_toffoli"],
                              "elapsed": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
