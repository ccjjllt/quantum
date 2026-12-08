#!/usr/bin/env python3
"""Colab Free-CPU C99+OpenMP 5-group 1t solver: k=9 (212->211T, exc=+155/+167!), worker C (smshiliangyao)."""
import os
import sys
import zipfile
from pathlib import Path

WORK = Path("/content/v91_z3_work")
ZIP_PATH = Path("/content/v91_affine_cpu.zip")
if not (WORK / "affine_stage_b.py").is_file():
    WORK.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH) as zf:
        zf.extractall(WORK)
for fn in ("k14_deadplant.py", "fivegroup_1t_solver.py"):
    src = Path("/content") / fn
    if src.is_file():
        (WORK / fn).write_bytes(src.read_bytes())

sys.path.insert(0, str(WORK))
import fivegroup_1t_solver as FG

print(f"Colab worker C (k=9): CPUs={os.cpu_count()}", flush=True)
FG.selftest_k14(WORK, WORK / "family" / "submission.npz")
FG.solve_slot_5group_1t(
    WORK,
    WORK / "family" / "submission.npz",
    Path("/content/fg1t_wins_k9"),
    k=9,
    tm_list=[[0x1D8E48], [0x798AFC], [0x6404B4]],
    time_limit_s=7200.0,
    per_tm_s=2400.0,
    seed=901,
)
