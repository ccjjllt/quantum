#!/usr/bin/env python3
"""Pack and self-check private 4-core Kaggle CPU kernel:
   ccjjllt/qcc-inv-wave10-cpu-20261203

Runs the six self-contained CPU/C99/PySAT/CMS attacks from 20261203_phaser_opt & 20261203_rank7_dp:
  - Worker 0: search_p1_quad_shifter (C99 MITM, P1 42.0 TE) -> cms_invnorm_s321 (07b 13-CCX LNS + transvec)
  - Worker 1: rank7_dp_persistent_u (C99 DP, 07b tail NET < 4.125) -> sat_phaser_p4_p5 (P4/P5, -72 cost)
  - Worker 2: sat_invuisqrt_s321_fast (07a S3+S2+S1, 8.50 -> 7.00/7.50/8.00 TE)
  - Worker 3: diag_p2_2anc -> compile_p2_2anc_gl2 (P2_core [11027..11070) 5.0-5.5 TE vs 6.0 TE)
"""
import base64
import gzip
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt")
POPT = ROOT / "experiments/invsqrt/20261203_phaser_opt"
R7DP = ROOT / "experiments/invsqrt/20261203_rank7_dp"
KDIR = ROOT / "artifacts/20261203_wave10_cpu/kaggle_wave10_cpu"
ODIR = ROOT / "artifacts/20261203_wave10_cpu/kaggle_wave10_cpu_out"
KDIR.mkdir(parents=True, exist_ok=True)
ODIR.mkdir(parents=True, exist_ok=True)

SCRIPTS = {
    "search_p1_quad_shifter": POPT / "search_p1_quad_shifter.py",
    "rank7_dp_persistent_u":  R7DP / "rank7_dp_persistent_u.py",
    "cms_invnorm_s321":       POPT / "cms_invnorm_s321.py",
    "sat_phaser_p4_p5":       POPT / "sat_phaser_p4_p5.py",
    "sat_invuisqrt_s321_fast": POPT / "sat_invuisqrt_s321_fast.py",
    "diag_p2_2anc":           POPT / "diag_p2_2anc.py",
    "compile_p2_2anc_gl2":    POPT / "compile_p2_2anc_gl2.py",
}

PAYLOAD_B64 = {
    k: base64.b64encode(gzip.compress(p.read_bytes(), 9)).decode("ascii")
    for k, p in SCRIPTS.items()
}

KERNEL_SCRIPT = '''#!/usr/bin/env python3
"""Wave-10 4-core CPU bundle: P1, Rank7 DP, 07b LNS/Transvec, P4/P5, 07a S321, P2 GL2."""
import base64
import gzip
import json
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
TMP = Path("/tmp/wave10_scripts")
TMP.mkdir(parents=True, exist_ok=True)
PAYLOAD_B64 = __PAYLOAD_JSON__


def unpack_scripts():
    paths = {}
    for name, b64 in PAYLOAD_B64.items():
        p = TMP / f"{name}.py"
        p.write_bytes(gzip.decompress(base64.b64decode(b64)))
        paths[name] = p
    return paths


def run_worker(wid, names, paths):
    summary = []
    for name in names:
        t0 = time.time()
        log_path = OUT / f"w{wid}_{name}.log"
        print(f"[W{wid}] START {name}", flush=True)
        res = subprocess.run(
            [sys.executable, str(paths[name])],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        log_path.write_text(res.stdout or "")
        dt = round(time.time() - t0, 2)
        lines = (res.stdout or "").splitlines()
        hits = [ln for ln in lines if any(tag in ln for tag in ("SAT", "JACKPOT", "WIN!!!", "FOUND LENGTH-6", "tail="))]
        print(f"[W{wid}] DONE {name} rc={res.returncode} in {dt}s | interesting={len(hits)}", flush=True)
        for h in hits[:30]:
            print(f"  [W{wid}:{name}] {h}", flush=True)
        summary.append({"name": name, "rc": res.returncode, "seconds": dt, "hits": hits[:50]})
    (OUT / f"w{wid}_summary.json").write_text(json.dumps(summary, indent=2))


def main():
    paths = unpack_scripts()
    if "--self-check" in sys.argv:
        for name, p in paths.items():
            subprocess.run([sys.executable, "-m", "py_compile", str(p)], check=True)
        print(f"SELF-CHECK OK: {len(paths)} scripts syntax-checked")
        return

    print("Installing pycryptosat & python-sat...", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pycryptosat", "python-sat"], check=True)

    plan = {
        0: ["search_p1_quad_shifter", "cms_invnorm_s321"],
        1: ["rank7_dp_persistent_u", "sat_phaser_p4_p5"],
        2: ["sat_invuisqrt_s321_fast"],
        3: ["diag_p2_2anc", "compile_p2_2anc_gl2"],
    }
    procs = [mp.Process(target=run_worker, args=(wid, names, paths)) for wid, names in plan.items()]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    print("ALL WAVE-10 WORKERS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
'''

script_text = KERNEL_SCRIPT.replace("__PAYLOAD_JSON__", json.dumps(PAYLOAD_B64))
script_path = KDIR / "run_wave10_cpu.py"
script_path.write_text(script_text)

(KDIR / "kernel-metadata.json").write_text(json.dumps({
    "id": "ccjjllt/qcc-inv-wave10-cpu-20261203",
    "title": "qcc-inv-wave10-cpu-20261203",
    "code_file": "run_wave10_cpu.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": True,
    "dataset_sources": [],
    "competition_sources": [],
    "kernel_sources": [],
    "model_sources": [],
}, indent=2))
print(f"Packed {script_path} ({len(script_text)} bytes)")
subprocess.run([sys.executable, str(script_path), "--self-check"], check=True)
