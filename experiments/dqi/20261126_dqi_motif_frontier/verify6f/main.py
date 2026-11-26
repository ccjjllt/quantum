"""Turn 11 — 4-salt official verification of the b183c793 DQI candidate.

The candidate is the public logiclab V58 DQI (900Q, 1 value error at the default salt,
mean 316,124.05 T).  We verify the default salt plus the three salts used by the public
salt-lottery table (`vqcc-local-salt-000000..000002`), 102,400 shots each, and compare the
mean cost with 4b572141's 306,309,219,260.62.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/out")
OUT.mkdir(parents=True, exist_ok=True)
SALTS = ["", "vqcc-local-salt-000000", "vqcc-local-salt-000001", "vqcc-local-salt-000002"]
PREFIX = "6faebf1cc1f0"


def log(m):
    print(m, flush=True)


def find_first(pat):
    hits = sorted(INPUT.rglob(pat))
    return hits[0] if hits else None


def main():
    ver = find_first("verify_submission_dqi.py")
    if ver is None:
        raise SystemExit("verifier not found")
    comp = ver.parents[2]
    env = dict(os.environ, PYTHONPATH=str(comp / "kickmix") + os.pathsep + str(ver.parents[1]))
    z = find_first("submission.zip")
    if z is None:
        raise SystemExit("submission.zip not found")
    dst = Path("/tmp/cand/kmb")
    dst.mkdir(parents=True, exist_ok=True)
    kmb = dst / "dqi.kmb"
    with zipfile.ZipFile(z) as zf:
        member = next(m for m in zf.namelist() if m.endswith("dqi.kmb"))
        with zf.open(member) as s, kmb.open("wb") as d:
            while True:
                b = s.read(1 << 22)
                if not b:
                    break
                d.write(b)
    sha = hashlib.sha256()
    with kmb.open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            sha.update(b)
    digest = sha.hexdigest()
    log(f"zip={z} member={member} sha={digest} bytes={kmb.stat().st_size}")
    if not digest.startswith(PREFIX):
        raise SystemExit(f"unexpected candidate sha {digest}, want {PREFIX}")
    rows = []
    for salt in SALTS:
        cmd = [sys.executable, str(ver), str(kmb), "--max-workers", "4"]
        if salt:
            cmd += ["--salt", salt]
        log(f"verify salt={salt or '<default>'}")
        p = subprocess.run(cmd, capture_output=True, text=True, env=env)
        out = p.stdout + p.stderr
        try:
            body = out[out.index("{"): out.rindex("}") + 1]
            r = json.loads(body)
        except Exception:
            r = {"status": "NO_JSON", "tail": out[-1500:]}
        rows.append({"salt": salt or "default", "status": r.get("status"), "score": r.get("score"),
                     "toffoli_count": r.get("toffoli_count"), "value_errors": r.get("value_errors"),
                     "phase_errors": r.get("phase_errors"), "num_qubits": r.get("num_qubits"),
                     "sha256": r.get("circuit_sha256")})
        log(f"  {rows[-1]}")
    costs = [r["score"] for r in rows if r.get("score")]
    res = {"candidate": "6faebf1c", "sha256": digest, "salts": rows,
           "mean_cost": sum(costs) / len(costs) if costs else None,
           "baseline_4salt": 306309219260.62,
           "baseline_default": 305041647011.3978}
    (OUT / "verify_6faebf1c.json").write_text(json.dumps(res, indent=1))
    log(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
