#!/usr/bin/env python3
"""Pack and self-check private 4-core Kaggle CPU kernel:
   ccjjllt/qcc-inv-wave11-cpu-20261203

Runs 4 fast (<2 min!) all-3,133,452-input C99 + HiGHS LP campaigns on invsqrt_joint_m8015625.kmx:
  - Worker 0: run_ccx_prune_v3 (L2-projected 4,698 forward CCX prunings + 0-TE flips + 32-rot LP)
  - Worker 1: run_ho1_cubic_opt (02c_HO1 Row-5 cubic table optimizer)
  - Worker 2: run_deferred_scan_v2 (strict-causal reverse-time GF(2) deferred Clifford repayment)
  - Worker 3: run_error_autopsy (3.13M residual correlation & single-rot drop autopsy)
All stk[8] bumped to stk[16] and scratch bins routed to /tmp/ so /kaggle/working stays tiny.
"""
import base64
import gzip
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt")
ARTS = ROOT / "artifacts"
KDIR = ARTS / "20261203_wave11_cpu/kaggle_wave11_cpu"
ODIR = ARTS / "20261203_wave11_cpu/kaggle_wave11_cpu_out"
KDIR.mkdir(parents=True, exist_ok=True)
ODIR.mkdir(parents=True, exist_ok=True)

SOURCES = {
    "ccx_prune_v3": ARTS / "20261203_ccx_prune/run_ccx_prune_v3.py",
    "ho1_cubic_opt": ARTS / "20261203_ho1_cubic/run_ho1_cubic_opt.py",
    "deferred_scan_v2": ARTS / "20261203_deferred_scan/run_deferred_scan_v2.py",
    "error_autopsy": ARTS / "20261203_error_autopsy/run_error_autopsy.py",
}


def patch_source(name, text):
    text = text.replace("static uint64_t stk[8][NW]", "static uint64_t stk[16][NW]")
    text = text.replace(f'Path("/content/{name}_out")', f'Path("/kaggle/working/{name}_out")')
    text = text.replace('Path("/content/ccx_prune_v3_out")', 'Path("/tmp/ccx_prune_v3_out")')
    text = text.replace('Path("/content/ho1_cubic_out")', 'Path("/tmp/ho1_cubic_out")')
    text = text.replace('Path("/content/error_autopsy_out")', 'Path("/tmp/error_autopsy_out")')
    return text


PAYLOAD_B64 = {
    k: base64.b64encode(gzip.compress(patch_source(k, p.read_text()).encode("utf-8"), 9)).decode("ascii")
    for k, p in SOURCES.items()
}

KERNEL_SCRIPT = '''#!/usr/bin/env python3
"""Wave-11 4-core C99+LP bundle on invsqrt_joint_m8015625.kmx."""
import base64
import gzip
import json
import multiprocessing as mp
import shutil
import subprocess
import sys
import time
from pathlib import Path

OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
TMP = Path("/tmp/wave11_scripts")
TMP.mkdir(parents=True, exist_ok=True)
PAYLOAD_B64 = __PAYLOAD_JSON__


def unpack():
    paths = {}
    for name, b64 in PAYLOAD_B64.items():
        p = TMP / f"run_{name}.py"
        p.write_bytes(gzip.decompress(base64.b64decode(b64)))
        paths[name] = p
    return paths


def run_worker(wid, name, path):
    t0 = time.time()
    cmd = [sys.executable, str(path)]
    if name == "deferred_scan_v2":
        cmd += ["full", "/tmp/deferred_scan_v2_out"]
    print(f"[W{wid}] START {name}", flush=True)
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    dt = round(time.time() - t0, 2)
    (OUT / f"w{wid}_{name}.log").write_text(res.stdout or "")
    tmp_dir = Path(f"/tmp/{name}_out")
    if tmp_dir.exists():
        for jp in tmp_dir.glob("*.json"):
            shutil.copy2(jp, OUT / f"{name}_{jp.name}")
    lines = (res.stdout or "").splitlines()
    hits = [ln for ln in lines if any(t in ln for t in ("PASS", "SAT", "FEASIBLE", "WIN", "BEST", "MARGIN", "HIT", "SAVING", "margin="))]
    print(f"[W{wid}] DONE {name} rc={res.returncode} in {dt}s | interesting={len(hits)}", flush=True)
    for h in hits[:30]:
        print(f"  [W{wid}:{name}] {h}", flush=True)


def main():
    paths = unpack()
    if "--self-check" in sys.argv:
        for name, p in paths.items():
            subprocess.run([sys.executable, "-m", "py_compile", str(p)], check=True)
        print(f"SELF-CHECK OK: {len(paths)} scripts syntax-checked")
        return

    order = ["ccx_prune_v3", "ho1_cubic_opt", "deferred_scan_v2", "error_autopsy"]
    procs = [mp.Process(target=run_worker, args=(i, name, paths[name])) for i, name in enumerate(order)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    print("ALL WAVE-11 WORKERS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
'''

script_text = KERNEL_SCRIPT.replace("__PAYLOAD_JSON__", json.dumps(PAYLOAD_B64))
script_path = KDIR / "run_wave11_cpu.py"
script_path.write_text(script_text)

(KDIR / "kernel-metadata.json").write_text(json.dumps({
    "id": "ccjjllt/qcc-inv-wave11-cpu-20261203",
    "title": "qcc-inv-wave11-cpu-20261203",
    "code_file": "run_wave11_cpu.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": False,
    "dataset_sources": [],
    "competition_sources": [],
    "kernel_sources": [],
    "model_sources": [],
}, indent=2))
print(f"Packed {script_path} ({len(script_text)} bytes)")
subprocess.run([sys.executable, str(script_path), "--self-check"], check=True)
