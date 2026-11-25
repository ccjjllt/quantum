"""Turn 4 / 2C step 2 — 890Q snapshots at four stage boundaries on the same 256 shots.

Boundaries: @enter:finish, @enter:scan (after finish), @enter:unfinish (after scan),
@enter:unouter (after unfinish).  Read all 890 qubits at each.  The local analyzer tests
which work-wire values are copied / recomputed during `unfinish`, and whether the f84
recomputation duplicates the 13 parked wires.
"""
from __future__ import annotations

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
TMP = Path("/tmp/snap")
TMP.mkdir(parents=True, exist_ok=True)
INPUT = Path("/kaggle/input")
TAGS = ["@enter:finish", "@enter:scan", "@enter:unfinish", "@enter:unouter"]
SHOTS = 256
SEED = 0x5A2026


def log(m):
    print(f"[{time.time()-T0:7.1f}s] {m}", flush=True)


def main():
    pack = next(iter(INPUT.rglob("submission_final.pack")))
    with zipfile.ZipFile(pack) as z:
        m = next(x for x in z.namelist() if x.endswith("dqi.kmb"))
        dst = TMP / "q890.kmb"
        with z.open(m) as s, dst.open("wb") as d:
            shutil.copyfileobj(s, d, 1 << 22)
    ver = next(iter(INPUT.rglob("verify_submission_dqi.py")))
    sys.path.insert(0, str(ver.parents[2] / "kickmix"))
    sys.path.insert(1, str(ver.parents[1]))
    import kickmix as km
    from dqi import verify_submission_dqi as vdqi
    c = km.Circuit.from_file(str(dst), format="kmb")
    src = TMP / "q890.kmx"
    c.to_file(str(src), format="kmx")
    log(f"kmx {src.stat().st_size/1e6:.0f}MB")
    del c

    # build the four prefixes
    prefixes = {}
    for tag in TAGS:
        p = TMP / (tag.replace("@enter:", "") + ".kmx")
        n = 0
        with src.open("r", errors="replace") as f, p.open("w") as g:
            for line in f:
                s = line.strip()
                if s.startswith("INFO_TAG "):
                    try:
                        t = s.split('"', 2)[1]
                    except IndexError:
                        t = ""
                    if t == tag:
                        break
                g.write(line)
                n += 1
        prefixes[tag] = (p, n)
        log(f"{tag} lines={n} {p.stat().st_size/1e6:.0f}MB")

    spec = vdqi.ProblemSpecDQI.benchmark_instance(num_shots=SHOTS)
    w = vdqi.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    tables = vdqi.FieldTables(km.GF2Field(spec.degree))
    rng = np.random.default_rng(SEED)
    syndromes, mbuc, phases = vdqi.sample_shots(spec, tables, rng, SHOTS, w)
    np.savez_compressed(OUT / "shots_snap.npz", syndromes=syndromes, mbuc=mbuc, phases=phases)

    for tag in TAGS:
        p, n = prefixes[tag]
        c = km.Circuit.from_file(str(p), format="kmx")
        synd, mbuc_bits, _ = vdqi.validate_registers(c, spec)
        synd_a, mbuc_a = km.array(synd), km.array(mbuc_bits)
        sim = km.Simulator(batch_size=SHOTS, debug_print=False, counting_operations=True, seed=SEED)
        sim.use_same_registers_as(c)
        sim.write_across_shots(synd_a, vdqi.to_bits(syndromes, spec.degree))
        sim.write_across_shots(mbuc_a, vdqi.to_bits(mbuc, spec.degree))
        sim.do(c)
        vals = sim.read_across_shots(km.array([km.q(i) for i in range(890)]))
        name = tag.replace("@enter:", "")
        np.savez_compressed(OUT / f"snap_{name}.npz",
                            vals=np.packbits(np.asarray(vals, dtype=np.uint8), axis=1))
        log(f"{name}: Q={c.num_qubits} ops={len(c)} ones={int(np.asarray(vals).sum())}")
        del c
    (OUT / "snap_meta.json").write_text(json.dumps({"shots": SHOTS, "seed": SEED,
                                                    "tags": TAGS, "lines": {t: prefixes[t][1] for t in TAGS}}, indent=1))


if __name__ == "__main__":
    main()
