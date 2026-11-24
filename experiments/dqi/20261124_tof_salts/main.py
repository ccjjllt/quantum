"""4-salt full official DQI verification comparison: 6f78ecdd vs parent 4b572141, plus flat extraction of tonylica DQI source metadata."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import zipfile

WORK = Path("/kaggle/working")
TMP = Path("/tmp/dqi_salts")
TMP.mkdir(parents=True, exist_ok=True)

input_root = Path("/kaggle/input")
verifiers_dir = next(input_root.rglob("verify_submission_dqi.py")).parents[1]
kickmix_dir = verifiers_dir.parent / "kickmix"
sys.path.insert(0, str(kickmix_dir))
sys.path.insert(1, str(verifiers_dir))

import kickmix as km
from dqi import verify_submission_dqi as vdqi

EXPECTED_CUTS_SHA = "6f78ecdd636051d4d2dd8f24aaece1d454eb220aaf0df2c1d64c3d96fe22081d"
EXPECTED_STOCK_SHA = "4b5721411adc239f61fc11c773a2358b75dfe7cb15586efae4f0459c77d77e52"
SALTS = ["", "salt-alpha-1", "salt-beta-2", "salt-gamma-3"]


def dump_tonylica_dqi_docs() -> list[str]:
    saved = []
    gen_dirs = [p for p in input_root.rglob("dqi") if p.is_dir() and "quantum-ai-32-85306-task-generators" in p.as_posix()]
    if not gen_dirs:
        return saved
    dqi_dir = gen_dirs[0]
    for p in sorted(dqi_dir.rglob("*")):
        if p.is_file() and p.suffix in (".py", ".md", ".json") and p.stat().st_size <= 100_000:
            flat_name = "tonylica_" + "_".join(p.relative_to(dqi_dir).parts)
            shutil.copy2(p, WORK / flat_name)
            saved.append(flat_name)
    # Also copy top-level README.md and expected_sha256.json
    for top_name in ("README.md", "expected_sha256.json", "generate.py"):
        cand = dqi_dir.parent / top_name
        if cand.is_file():
            flat_name = "tonylica_root_" + top_name
            shutil.copy2(cand, WORK / flat_name)
            saved.append(flat_name)
    return saved


def extract_dqi_from_zip(zip_path: Path, dst_name: str, expected_sha: str) -> Path:
    out = TMP / dst_name
    with zipfile.ZipFile(zip_path) as zf:
        member = next(n for n in zf.namelist() if n.endswith("dqi.kmb"))
        with zf.open(member) as src, out.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 20)
    with out.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    assert sha == expected_sha, f"Expected {expected_sha}, got {sha} from {zip_path}"
    return out


def main() -> None:
    t0 = time.time()
    docs = dump_tonylica_dqi_docs()
    print("saved tonylica docs:", docs, flush=True)

    cuts_zip = next(p for p in input_root.rglob("submission.zip") if "qcc-v4-portfolio" in p.as_posix())
    stock_zip = next(p for p in input_root.rglob("submission.zip") if "quantum-ai-32-85306-ready" in p.as_posix())

    cuts_kmb = extract_dqi_from_zip(cuts_zip, "dqi_6f78ecdd.kmb", EXPECTED_CUTS_SHA)
    stock_kmb = extract_dqi_from_zip(stock_zip, "dqi_4b572141.kmb", EXPECTED_STOCK_SHA)

    spec = vdqi.ProblemSpecDQI.benchmark_instance()
    results = {"6f78ecdd": [], "4b572141": []}

    for label, kmb_path in (("4b572141", stock_kmb), ("6f78ecdd", cuts_kmb)):
        circuit = km.Circuit.from_file(str(kmb_path), format="kmb")
        for salt in SALTS:
            ts = time.time()
            res = vdqi.verify(circuit, spec, salt=salt, max_workers=4)
            rec = {
                "salt": salt,
                "status": res["status"],
                "score": res["score"],
                "num_qubits": res["num_qubits"],
                "toffoli_count": res["toffoli_count"],
                "max_toffoli_count": res["max_toffoli_count"],
                "value_errors": res["value_errors"],
                "phase_errors": res["phase_errors"],
                "repetition_factor": res["repetition_factor"],
                "seconds": round(time.time() - ts, 2),
            }
            results[label].append(rec)
            print(f"{label} salt={salt!r}: score={rec['score']:,.2f} T={rec['toffoli_count']:.4f} val={rec['value_errors']} phase={rec['phase_errors']} ({rec['seconds']}s)", flush=True)
            (WORK / "salts_summary.json").write_text(json.dumps(results, indent=2))
        del circuit

    summary = {}
    for label, runs in results.items():
        scores = [r["score"] for r in runs]
        tofs = [r["toffoli_count"] for r in runs]
        errs = [r["value_errors"] + r["phase_errors"] for r in runs]
        summary[label] = {
            "runs": runs,
            "mean_score": sum(scores) / len(scores),
            "mean_toffoli": sum(tofs) / len(tofs),
            "total_errors_across_409600": sum(errs),
            "per_salt_errors": errs,
        }
    summary["elapsed_seconds"] = round(time.time() - t0, 2)
    (WORK / "salts_summary.json").write_text(json.dumps(summary, indent=2))
    shutil.rmtree(TMP, ignore_errors=True)
    print("DONE:", json.dumps({
        k: {"mean_score": v["mean_score"], "mean_toffoli": v["mean_toffoli"], "errs": v["per_salt_errors"]}
        for k, v in summary.items() if k in ("4b572141", "6f78ecdd")
    }), flush=True)


if __name__ == "__main__":
    main()
