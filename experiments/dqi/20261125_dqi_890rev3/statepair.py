"""Turn 4 / 2C step 1 — same-shot state comparison at the two reverse entries.

Simulate, on the same 1,024 DQI shots:
  * 890Q 175a61e3 prefix to `@enter:unfinish` (post-Chien state), read all 890 qubits;
  * 900Q 4b572141 generator prefix through stage 12 (entry to `13_decoder_return`),
    read all 900 qubits.
Then test locally whether each 900Q work bit is an affine GF(2) function of the 890Q
state (840 syndrome + 50 work).  A determined map is a CX/X bridge; an undetermined bit
needs nonlinear work.

No candidate build in this kernel.
"""
from __future__ import annotations

import hashlib
import io
import json
import lzma
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

T0 = time.time()
OUT = Path("/kaggle/working/out")
OUT.mkdir(parents=True, exist_ok=True)
TMP = Path("/tmp/pair")
TMP.mkdir(parents=True, exist_ok=True)
INPUT = Path("/kaggle/input")
SHOTS = 1024
SEED = 0x2C2026


def log(m):
    print(f"[{time.time()-T0:7.1f}s] {m}", flush=True)


def find_dqi():
    return next(p for p in INPUT.rglob("dqi") if p.is_dir()
                and "quantum-ai-32-85306-task-generators" in p.as_posix())


def write_900_prefix(dqi: Path, out_path: Path):
    stages = json.loads((dqi / "stages.json").read_text())
    sys.path.insert(0, str(dqi))
    from arithmetic import emit_product
    import selector
    with out_path.open("wb") as out:
        with lzma.open(dqi / "decoder" / "registers.kmx.xz", "rb") as fh:
            shutil.copyfileobj(fh, out, 1 << 20)
        buf = io.BytesIO()
        selector.emit_selector(buf)
        out.write(buf.getvalue())
        for idx, st in enumerate(stages):
            if idx <= 1:
                continue
            if idx >= 13:
                break
            if "field" in st:
                for part in st["d16"]:
                    if "product" in part:
                        b = io.BytesIO()
                        emit_product(b, dqi / part["product"])
                        out.write(b.getvalue())
                    else:
                        with lzma.open(dqi / part["kmx"], "rb") as fh:
                            shutil.copyfileobj(fh, out, 1 << 20)
            elif "kmx" in st:
                with lzma.open(dqi / st["kmx"], "rb") as fh:
                    shutil.copyfileobj(fh, out, 1 << 20)
            elif st.get("generate") == "lambda_phase":
                b = io.BytesIO()
                selector.emit_lambda_phase(b)
                out.write(b.getvalue())
    log(f"900 prefix {out_path.stat().st_size/1e6:.0f}MB")


def prefix_890(pack: Path, km, out_path: Path):
    with zipfile.ZipFile(pack) as z:
        m = next(x for x in z.namelist() if x.endswith("dqi.kmb"))
        dst = TMP / "q890.kmb"
        with z.open(m) as s, dst.open("wb") as d:
            shutil.copyfileobj(s, d, 1 << 22)
    c = km.Circuit.from_file(str(dst), format="kmb")
    src = TMP / "q890.kmx"
    c.to_file(str(src), format="kmx")
    del c
    n = 0
    with src.open("r", errors="replace") as f, out_path.open("w") as g:
        for line in f:
            s = line.strip()
            if s.startswith("INFO_TAG "):
                try:
                    tag = s.split('"', 2)[1]
                except IndexError:
                    tag = ""
                if tag == "@enter:unfinish":
                    break
            g.write(line)
            n += 1
    log(f"890 prefix lines={n} {out_path.stat().st_size/1e6:.0f}MB")


def make_shots(vdqi, km, spec):
    w = vdqi.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    tables = vdqi.FieldTables(km.GF2Field(spec.degree))
    rng = np.random.default_rng(SEED)
    syndromes, mbuc, phases = vdqi.sample_shots(spec, tables, rng, spec.num_shots, w)
    return syndromes, mbuc, phases, tables, w


def run_sim(circuit, km, vdqi, spec, syndromes, mbuc, tag):
    synd, mbuc_bits, anc = vdqi.validate_registers(circuit, spec)
    synd_a, mbuc_a = km.array(synd), km.array(mbuc_bits)
    sim = km.Simulator(batch_size=spec.num_shots, debug_print=False, counting_operations=True, seed=SEED)
    sim.use_same_registers_as(circuit)
    inp = vdqi.to_bits(syndromes, spec.degree)
    sim.write_across_shots(synd_a, inp)
    sim.write_across_shots(mbuc_a, vdqi.to_bits(mbuc, spec.degree))
    sim.do(circuit)
    vals = sim.read_across_shots(km.array([km.q(i) for i in range(circuit.num_qubits)]))
    log(f"{tag}: Q={circuit.num_qubits} ops={len(circuit)} read={vals.shape} ones={int(np.asarray(vals).sum())}")
    return (np.asarray(vals, dtype=np.uint8),
            [int(getattr(q, "id", q)) for q in synd],
            [int(getattr(b, "id", b)) for b in mbuc_bits])


def main():
    dqi = find_dqi()
    pack = next(iter(INPUT.rglob("submission_final.pack")))
    p900 = TMP / "p900.kmx"
    p890 = TMP / "p890.kmx"
    write_900_prefix(dqi, p900)

    ver = next(iter(INPUT.rglob("verify_submission_dqi.py")))
    sys.path.insert(0, str(ver.parents[2] / "kickmix"))
    sys.path.insert(1, str(ver.parents[1]))
    import kickmix as km
    from dqi import verify_submission_dqi as vdqi
    prefix_890(pack, km, p890)

    spec = vdqi.ProblemSpecDQI.benchmark_instance(num_shots=SHOTS)
    syndromes, mbuc, phases, tables, w = make_shots(vdqi, km, spec)
    np.savez_compressed(OUT / "shots.npz", syndromes=syndromes, mbuc=mbuc, phases=phases)

    c900 = km.Circuit.from_file(str(p900), format="kmx")
    ops900 = len(c900)
    v900, syn900, mbuc900 = run_sim(c900, km, vdqi, spec, syndromes, mbuc, "q900")
    np.savez_compressed(OUT / "sigs900.npz", vals=np.packbits(v900, axis=1),
                        syn=np.array(syn900), mbuc=np.array(mbuc900))
    del c900

    c890 = km.Circuit.from_file(str(p890), format="kmx")
    ops890 = len(c890)
    v890, syn890, mbuc890 = run_sim(c890, km, vdqi, spec, syndromes, mbuc, "q890")
    np.savez_compressed(OUT / "sigs890.npz", vals=np.packbits(v890, axis=1),
                        syn=np.array(syn890), mbuc=np.array(mbuc890))

    meta = {"shots": SHOTS, "seed": SEED,
            "q900_ops": ops900, "q890_ops": ops890,
            "syn900_n": len(syn900), "syn890_n": len(syn890)}
    (OUT / "pair_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1), flush=True)


if __name__ == "__main__":
    main()
