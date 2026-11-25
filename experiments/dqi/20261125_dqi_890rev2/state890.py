"""Turn 2B step 2 — the 890Q post-Chien state at entry to the E-line reverse.

Assemble the 890Q tape prefix up to `@enter:unfinish`, simulate 256 random DQI shots,
read all 890 qubits, and save the packed signatures.  Tests whether the 50 work values
are linearly independent (rank 50) or contain a redundant copy that a smaller reverse
could exploit.

No candidate build.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

T0 = time.time()
OUT = Path("/kaggle/working/out")
OUT.mkdir(parents=True, exist_ok=True)
TMP = Path("/tmp/s890")
TMP.mkdir(parents=True, exist_ok=True)
INPUT = Path("/kaggle/input")


def log(m):
    print(f"[{time.time()-T0:7.1f}s] {m}", flush=True)


def main():
    pack = next(iter(INPUT.rglob("submission_final.pack")))
    with zipfile.ZipFile(pack) as z:
        m = next(x for x in z.namelist() if x.endswith("dqi.kmb"))
        dst = TMP / "q890.kmb"
        with z.open(m) as s, dst.open("wb") as d:
            shutil.copyfileobj(s, d, 1 << 22)
    log(f"kmb {dst.stat().st_size/1e6:.0f}MB")
    ver = next(iter(INPUT.rglob("verify_submission_dqi.py")))
    sys.path.insert(0, str(ver.parents[2] / "kickmix"))
    import kickmix as km

    c = km.Circuit.from_file(str(dst), format="kmb")
    src = TMP / "q890.kmx"
    c.to_file(str(src), format="kmx")
    log(f"kmx {src.stat().st_size/1e6:.0f}MB Q={c.num_qubits} T={c.operation_statistics().num_toffoli_like}")
    del c

    prefix = TMP / "prefix.kmx"
    n = 0
    stopped = False
    with src.open("r", errors="replace") as f, prefix.open("w") as g:
        for line in f:
            s = line.strip()
            if s.startswith("INFO_TAG "):
                try:
                    tag = s.split('"', 2)[1]
                except IndexError:
                    tag = ""
                if tag == "@enter:unfinish":
                    stopped = True
                    break
            g.write(line)
            n += 1
    log(f"prefix lines={n} stopped={stopped} bytes={prefix.stat().st_size/1e6:.0f}MB")

    sys.path.insert(1, str(ver.parents[1]))
    from dqi import verify_submission_dqi as vdqi

    pc = km.Circuit.from_file(str(prefix), format="kmx")
    log(f"prefix Q={pc.num_qubits} ops={len(pc)}")
    shots = 256
    spec = vdqi.ProblemSpecDQI.benchmark_instance(num_shots=shots)
    synd, mbuc, anc = vdqi.validate_registers(pc, spec)
    synd_a, mbuc_a = km.array(synd), km.array(mbuc)
    w = vdqi.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    tables = vdqi.FieldTables(km.GF2Field(spec.degree))
    rng = np.random.default_rng(0x989898)
    syndromes, mbucv, phases = vdqi.sample_shots(spec, tables, rng, shots, w)
    sim = km.Simulator(batch_size=shots, debug_print=False, counting_operations=True, seed=0x989898)
    sim.use_same_registers_as(pc)
    inp = vdqi.to_bits(syndromes, spec.degree)
    sim.write_across_shots(synd_a, inp)
    sim.write_across_shots(mbuc_a, vdqi.to_bits(mbucv, spec.degree))
    sim.do(pc)
    vals = sim.read_across_shots(km.array([km.q(i) for i in range(890)]))
    log(f"read {vals.shape} ones={int(vals.sum())}")
    packed = np.packbits(np.asarray(vals, dtype=np.uint8), axis=1)
    np.save(OUT / "sigs890.npy", packed)
    work = list(range(840, 890))
    meta = {"shots": shots, "num_qubits": int(pc.num_qubits), "num_ops": len(pc),
            "prefix_lines": n, "work": work,
            "nonzero_work": [int(i) for i in work if int(np.asarray(vals)[i].sum()) > 0],
            "nonzero_syn": int(np.asarray(vals)[:840].sum()),
            "num_bits": int(pc.num_bits)}
    (OUT / "state890_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1), flush=True)


if __name__ == "__main__":
    main()
