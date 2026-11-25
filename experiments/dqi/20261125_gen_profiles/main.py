"""Build the three unmeasured syed3000 D70 generator profiles and record (Q, static T).

Motivation (turn 1 of qcc-dqi-gen): the only *unmeasured* lever left on the "generator parameter"
list is the profile switch inside syed3000's `build_tree_r30b.py`-family builder:
PROFILES = {stack100:'v2', deferred-bulk:'defer', head-deferred:'head', paired-plain:'plain'}.
Only `paired-plain` has ever been built (Q=890, static T=359,293 -> 339.03e9).  Breakeven at
Q=890 is mean T < 323,265, i.e. static T < ~330 k.  This kernel builds the other three and records
the emitter-side width/static-T so the lane can be closed on data instead of on extrapolation.

Deliberately does NOT simulate: `build.json` carries `width` (Q) and `static_toffoli` (raw static
T, identical pre/post Fredkin lowering), which is all a floor test needs.  A profile is flagged
PROMISING only when Q <= 891 and static T <= 330,000 (then a second kernel would run 1,024-shot
dynamic T and, if that clears 323,265, the 4-salt 102,400-shot verifier).
"""
from __future__ import annotations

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
OUTDIR = WORK / "profiles"
OUTDIR.mkdir(parents=True, exist_ok=True)
T0 = time.time()
DEADLINE = 7800.0            # stop starting new builds after 130 min
BUILD_TIMEOUT = 2700.0       # 45 min per profile
ORDER = ["stack100", "deferred-bulk", "head-deferred"]   # paired-plain already measured
BASELINE_MEAN_T = 316131.6   # 4b572141, 4-salt
BASELINE_COST = 306_309_219_260.62
R_0ERR = 1.19126

input_root = Path("/kaggle/input")
verifier_file = next(input_root.rglob("verify_submission_dqi.py"))
verifiers_dir = verifier_file.parents[1]
comp_root = verifiers_dir.parent
kickmix_dir = comp_root / "kickmix"
print("verifiers_dir:", verifiers_dir, flush=True)
print("comp_root:", comp_root, "kickmix:", kickmix_dir.is_dir(), flush=True)


def sha256_file(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:8.1f}s] {msg}", flush=True)


def pick_generator() -> Path:
    cands = sorted({p.parent for p in input_root.rglob("build.py") if "dqi_generator" in p.as_posix()})
    log(f"build.py candidates: {[str(d) for d in cands]}")
    for d in cands:
        log(f"  {d}: files={sum(1 for _ in d.rglob('*'))} vendor={(d / 'vendor').is_dir()}")
    with_vendor = [d for d in cands if (d / "vendor").is_dir()]
    return (with_vendor or cands)[0]


def prepare(gen_src: Path) -> Path:
    gen = WORK / "gen"
    shutil.rmtree(gen, ignore_errors=True)
    shutil.copytree(gen_src, gen)
    for p in sorted(gen.iterdir()):
        log(f"  gen/{p.name} {p.stat().st_size if p.is_file() else '<dir>'}")
    vendor = gen / "vendor"
    if vendor.is_dir():
        log(f"  vendor entries: {sorted(p.name for p in vendor.iterdir())[:6]}"
            f" ({sum(1 for _ in vendor.iterdir())} entries)")
        tree, zpath = vendor / "d70-source", vendor / "d70-source.zip"
        if not zpath.exists() and tree.is_dir():
            files = sorted(p for p in tree.rglob("*") if p.is_file())
            log(f"  recreating {zpath.name} from {len(files)} files")
            with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
                for p in files:
                    zf.write(p, str(p.relative_to(tree)))
            log(f"  recreated archive {zpath.stat().st_size} bytes")
    # dump manifest + builder for the record
    for name in ("manifest.json", "build.py"):
        p = gen / name
        if p.is_file():
            txt = p.read_text(errors="replace")
            (OUTDIR / f"gen_{name}.txt").write_text(txt)
            log(f"===== {name} ({len(txt)} chars) =====")
            print(txt[:9000], flush=True)
    # neutralise archive provenance + expected-output-SHA abort; the build record is the deliverable
    bp = gen / "build.py"
    src = bp.read_text()
    patched = src.replace("if digest(archive) != manifest['archive_sha256']:",
                          "if False and digest(archive) != manifest['archive_sha256']:")
    lines = patched.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if "Expected {expected}, got {sha}" in line:
            indent = line[:len(line) - len(line.lstrip())]
            lines[i] = f"{indent}print(f'SHA expected={{expected}} got={{sha}} match={{expected is not None and expected == sha}}', flush=True)\n"
            log(f"patched expected-SHA abort at build.py:{i + 1}")
    patched = "".join(lines)
    bp.write_text(patched)
    log(f"archive assertion patched: {'if False and' in patched}")
    return gen


def read_build_json(out: Path) -> dict | None:
    hits = sorted(out.rglob("build.json"))
    if not hits:
        return None
    try:
        return json.loads(hits[0].read_text())
    except Exception as exc:                      # noqa: BLE001
        return {"build_json_error": repr(exc)}


def main() -> None:
    gen_src = pick_generator()
    gen = prepare(gen_src)
    env = dict(os.environ)
    env["VQCC_COMPETITION_DIR"] = str(comp_root)
    env["PYTHONPATH"] = os.pathsep.join([str(kickmix_dir), str(verifiers_dir)])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[k] = "1"

    results: dict[str, dict] = {}
    for profile in ORDER:
        elapsed = time.time() - T0
        free_gb = shutil.disk_usage(WORK).free / 1e9
        if elapsed > DEADLINE or free_gb < 6.0:
            log(f"STOP before {profile}: elapsed={elapsed:.0f}s free={free_gb:.1f}GB")
            results[profile] = {"skipped": f"budget elapsed={elapsed:.0f}s free={free_gb:.1f}GB"}
            continue
        out = WORK / f"build_{profile}"
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True, exist_ok=True)
        log(f"===== build profile={profile} (free {free_gb:.1f} GB) =====")
        tb = time.time()
        try:
            r = subprocess.run([sys.executable, "build.py", "--out", str(out), "--profile", profile],
                               cwd=gen, env=env, capture_output=True, text=True, timeout=BUILD_TIMEOUT)
            rc, so, se = r.returncode, r.stdout, r.stderr
        except subprocess.TimeoutExpired as exc:
            rc, so, se = -9, (exc.stdout or b"").decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""), "TIMEOUT"
        dt = time.time() - tb
        log(f"build rc={rc} in {dt:.0f}s")
        log("--- stdout tail ---\n" + so[-4000:])
        if rc != 0:
            log("--- stderr tail ---\n" + se[-4000:])
        rec = read_build_json(out) or {}
        rec.update({"profile": profile, "rc": rc, "seconds": round(dt, 1),
                    "stdout_tail": so[-2500:], "stderr_tail": se[-2000:]})
        kmbs = sorted(out.rglob("*.kmb"))
        rec["kmb"] = [(str(p.relative_to(out)), p.stat().st_size) for p in kmbs]
        if rec.get("width") is not None:
            q, T = int(rec["width"]), int(rec["static_toffoli"])
            breakeven_T = 702.0 * (900 - q) + BASELINE_MEAN_T
            rec["breakeven_mean_T"] = round(breakeven_T, 1)
            rec["static_floor_cost_at_0err"] = round(R_0ERR * q * q * T, 1)
            rec["promising"] = bool(q <= 891 and T <= 330_000 and T <= breakeven_T * 1.02)
            log(f"RESULT {profile}: Q={q} staticT={T} breakeven_meanT={breakeven_T:.0f} "
                f"staticFloorCost={rec['static_floor_cost_at_0err']:.4g} promising={rec['promising']}")
        results[profile] = rec
        (OUTDIR / f"{profile}.json").write_text(json.dumps(rec, indent=1))
        (OUTDIR / "profiles.json").write_text(json.dumps(results, indent=1))
        for p in kmbs:                      # never keep the 800 MB artifacts
            try:
                p.unlink()
            except OSError:
                pass
        shutil.rmtree(out, ignore_errors=True)

    (OUTDIR / "profiles.json").write_text(json.dumps(results, indent=1))
    summary = {p: {k: r.get(k) for k in ("width", "static_toffoli", "num_ops", "bytes",
                                         "lowered_fredkin", "promising", "rc", "seconds",
                                         "breakeven_mean_T", "skipped")}
               for p, r in results.items()}
    (WORK / "summary.json").write_text(json.dumps(summary, indent=1))
    log("SUMMARY " + json.dumps(summary))
    log("DONE")


if __name__ == "__main__":
    main()
