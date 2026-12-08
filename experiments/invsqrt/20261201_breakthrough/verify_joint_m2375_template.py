#!/usr/bin/env python3
"""
Parallel 3-salt official verification for invsqrt_joint_m2375:
  - Joint rewrite of 06_InvDiv1 [29654..30650): 50.000 -> 47.625 (381/8) Toffolis/shot (-2.375 T/shot = -85.50 cost!)
  - Expected score: 60,159.250841 - 85.50 = ~60,073.75 (36Q, 0 phase error delta).
Salt configured by SALT_VAL below.
"""
import base64
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
import zlib
from pathlib import Path

SALT_VAL = "__SALT__"
RUN_GATE_A = __RUN_GATE_A__
t0 = time.time()

BASE_ZIP = Path("/kaggle/input/vqcc-33-40-sota-deferred-phase-repair/submission.zip")
if not BASE_ZIP.exists():
    BASE_ZIP = next(Path("/kaggle/input").rglob("submission.zip"))
VERIFIER = Path("/kaggle/input/google-verifiable-quantum-circuit-compilation/verifiers/invsqrt/verify_submission_invsqrt.py")
if not VERIFIER.exists():
    VERIFIER = next(Path("/kaggle/input").rglob("verify_submission_invsqrt.py"))

km_so = list(Path("/kaggle/input").rglob("kickmix*.so"))
km_dir = str(km_so[0].parent) if km_so else str(VERIFIER.parent.parent)
sys.path.insert(0, km_dir)
import kickmix as km

sub_env = dict(os.environ)
sub_env["PYTHONPATH"] = km_dir + (":" + sub_env["PYTHONPATH"] if sub_env.get("PYTHONPATH") else "")

WORK = Path("/kaggle/working")
TMP = Path("/tmp/joint_m2375")
TMP.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(BASE_ZIP) as zf:
    raw_kmb = zf.read("invsqrt.kmb")
base_sha = hashlib.sha256(raw_kmb).hexdigest()
assert base_sha == "c04bf1d09ff7e51bede10680cdeef79e87781dfa5c179fa2bea34f28a4cafa87"

base_kmb = TMP / "base.kmb"
base_kmx = TMP / "base.kmx"
base_kmb.write_bytes(raw_kmb)
km.Circuit.from_file(str(base_kmb), format="kmb").to_file(str(base_kmx), format="kmx")
lines = base_kmx.read_text().splitlines()

old_win = lines[29654:30650]
old_sha = hashlib.sha256(("\n".join(old_win) + "\n").encode("ascii")).hexdigest()
assert old_sha == "fe185dc9be3cc7f77c30091f4f3275aee4b2368996214591eb216c3a7e441fed", f"old_win sha mismatch: {old_sha}"

BLOB = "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"
best = zlib.decompress(base64.b64decode(BLOB)).decode("ascii").splitlines()
best_sha = hashlib.sha256(("\n".join(best) + "\n").encode("ascii")).hexdigest()
assert best_sha == "ebd6592b4ceb38e0aa4b245dcca167d81a6315c0f2e1c4d24beefd1bf227c442", f"best sha mismatch: {best_sha}"

joint = lines[:29654] + best + lines[30650:]
kmx_text = "\n".join(joint) + "\n"
kmx_sha = hashlib.sha256(kmx_text.encode("ascii")).hexdigest()

out_kmx = WORK / "invsqrt_joint_m2375.kmx"
out_kmb = WORK / "invsqrt.kmb"
out_kmx.write_text(kmx_text)
km.Circuit.from_file(str(out_kmx), format="kmx").to_file(str(out_kmb), format="kmb")
kmb_sha = hashlib.sha256(out_kmb.read_bytes()).hexdigest()
print(f"[{time.time()-t0:.1f}s] Built joint_m2375 kmb sha256={kmb_sha} ({out_kmb.stat().st_size} bytes) salt={SALT_VAL!r}", flush=True)

res = {"baseline_sha256": base_sha, "candidate_kmx_sha256": kmx_sha, "candidate_kmb_sha256": kmb_sha, "candidate_bytes": out_kmb.stat().st_size, "salt": SALT_VAL}

if RUN_GATE_A:
    cmd_ga = [sys.executable, str(VERIFIER), str(out_kmb), "--shots-per-x", "4", "--batch-size", "16"]
    print(f"[{time.time()-t0:.1f}s] Running Gate A (all 3,133,452 inputs, shots-per-x=4, batch=16)...", flush=True)
    r_ga = subprocess.run(cmd_ga, capture_output=True, text=True, env=sub_env)
    print(r_ga.stdout, flush=True)
    if r_ga.stderr: print("STDERR:", r_ga.stderr, flush=True)
    assert r_ga.returncode == 0
    res["gate_a"] = {"rc": r_ga.returncode, "stdout": r_ga.stdout}

cmd = [sys.executable, str(VERIFIER), str(out_kmb)]
if SALT_VAL:
    cmd += ["--salt", SALT_VAL]
ts = time.time()
print(f"[{time.time()-t0:.1f}s] Running Gate B official 200,540,928-shot verifier salt={SALT_VAL!r}...", flush=True)
r = subprocess.run(cmd, capture_output=True, text=True, env=sub_env)
dt = time.time() - ts
print(f"[salt={SALT_VAL!r} done in {dt:.1f}s, rc={r.returncode}]", flush=True)
print(r.stdout, flush=True)
if r.stderr: print("STDERR:", r.stderr, flush=True)
assert r.returncode == 0
res["gate_b"] = {"rc": r.returncode, "elapsed_s": round(dt, 2), "stdout": r.stdout}
(WORK / f"verify_joint_m2375_{SALT_VAL or 'empty'}.json").write_text(json.dumps(res, indent=2))
print(f"[{time.time()-t0:.1f}s] PASSED official verification for salt={SALT_VAL!r}!", flush=True)
