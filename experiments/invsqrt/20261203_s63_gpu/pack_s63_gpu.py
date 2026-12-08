#!/usr/bin/env python3
"""Pack and push private Kaggle GPU kernel ccjjllt/qcc-inv-s63-gpu-20261203
running gpu_s63_rank2.py (9551 CCX / b473, -0.50 TE = -18.00 cost)."""
import base64
import gzip
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt")
SRC = ROOT / "experiments/invsqrt/20261201_breakthrough/gpu_s63_rank2.py"
KDIR = ROOT / "artifacts/20261203_s63_gpu/kaggle_s63_gpu"
ODIR = ROOT / "artifacts/20261203_s63_gpu/kaggle_s63_gpu_out"
KDIR.mkdir(parents=True, exist_ok=True)
ODIR.mkdir(parents=True, exist_ok=True)

b64 = base64.b64encode(gzip.compress(SRC.read_bytes(), 9)).decode("ascii")

WRAPPER = f'''#!/usr/bin/env python3
import base64, gzip, shutil, subprocess, sys
from pathlib import Path

B64 = "{b64}"
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
solver = Path("/tmp/gpu_s63_rank2.py")
solver.write_bytes(gzip.decompress(base64.b64decode(B64)))

if "--self-check" in sys.argv:
    subprocess.run([sys.executable, str(solver), "--check"], check=True)
    sys.exit(0)

subprocess.run(["nvidia-smi"], check=False)
cmd = [
    sys.executable, str(solver),
    "--phase1-seconds", "120",
    "--phase2-seconds", "600",
    "--cand-seconds", "90",
    "--max-qdim", "58",
    "--max-trials", "32768",
]
res = subprocess.run(cmd, check=False)
hit = Path("/tmp/s63_rank2_hit.json")
if hit.exists():
    shutil.copy2(hit, OUT / "s63_rank2_hit.json")
    print("Copied s63_rank2_hit.json to", OUT, flush=True)
sys.exit(res.returncode)
'''

script_path = KDIR / "run_s63_gpu.py"
script_path.write_text(WRAPPER)
meta = {
    "id": "ccjjllt/qcc-inv-s63-gpu-20261203",
    "title": "qcc-inv-s63-gpu-20261203",
    "code_file": "run_s63_gpu.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": False,
    "dataset_sources": [],
    "competition_sources": [],
    "kernel_sources": [],
    "model_sources": [],
}
(KDIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print(f"Packed {script_path} ({len(WRAPPER)} bytes)")
subprocess.run([sys.executable, str(script_path), "--self-check"], check=True)
