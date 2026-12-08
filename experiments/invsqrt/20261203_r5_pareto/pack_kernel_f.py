#!/usr/bin/env python3
"""Pack & locally smoke-test Kernel F: exact 3.13M C99+HiGHS LP Pareto sweep
of concrete R5 / HO1 / Div2-tail KMX edits on invsqrt_joint_m8015625[:11640]."""
import base64
import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt")
KMX_PATH = ROOT / "artifacts/20261202_breakthrough/verify_joint_m8015625/invsqrt_joint_m8015625.kmx"
OUT_DIR = ROOT / "artifacts/20261203_r5_pareto/kaggle_r5_pareto"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Embed only lines[:11640] (includes all 33 Z_POW rotations and all fixed Z/CZ/CCZ/NEG/T gates in forward prefix!)
# Wait: check if there are any Z_POW / fixed phase gates AFTER PC 11640 on the zero-HMR tape!
lines = KMX_PATH.read_text().splitlines()
# Verify last Z_POW / NEG / Z / CZ / CCZ on zero-HMR tape:
# Wait: on zero-HMR tape, EVERY guarded phase gate `if b...` is OFF (except those under BIT_INVERT without HMR!).
# Check if any unguarded or BIT_INVERT-only phase gate appears after PC 11640!
after_phase = []
sd = 0
for pc in range(11640, len(lines)):
    tok = lines[pc].split()
    if not tok:
        continue
    op = tok[0]
    if op == "PUSH_CONDITION":
        sd += 1
    elif op == "POP_CONDITION":
        sd -= 1
    elif op in ("Z", "CZ", "CCZ", "NEG", "Z_POW"):
        if sd == 0 and "if" not in tok:
            after_phase.append((pc, lines[pc]))
print(f"Unguarded stack-0 phase ops after PC 11640: {len(after_phase)} (sample: {after_phase[:5]})")

# Check total Z_POWs in entire circuit
all_zpow = [(pc, ln) for pc, ln in enumerate(lines) if ln.startswith("Z_POW")]
print(f"Total Z_POW lines in full KMX: {len(all_zpow)}, max PC of unguarded Z_POW: {max(pc for pc, ln in all_zpow if 'if' not in ln and pc < 12000)}")
