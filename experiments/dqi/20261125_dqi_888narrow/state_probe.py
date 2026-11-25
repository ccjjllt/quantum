"""Turn 2A step 2 — value signatures of the 60 work wires at the binding instant
(gen op 44,000,000 = kmb 43,945,928) of 4b572141.

If a v9 `convert_v.py`-style redundant 12-wire copy exists, its 12 wires must have the
same 1,024-shot signatures as the 12 wires of the source word (the copy is coherent, so
every sampled shot agrees bit-for-bit).  We assemble the generator prefix up to the
binding op, simulate 256 random DQI shots, read all 900 qubits, and write the packed
(900, 256) signature matrix.  Duplicate signatures among the 60 work wires are the
copy signal; 60 distinct signatures means no exact copy word.

No candidate is built here.
"""
from __future__ import annotations

import io
import json
import lzma
import shutil
import sys
import time
from pathlib import Path

import numpy as np

T0 = time.time()
WORK = Path("/kaggle/working/out")
WORK.mkdir(parents=True, exist_ok=True)
TMP = Path("/tmp/prefix")
TMP.mkdir(parents=True, exist_ok=True)
INPUT = Path("/kaggle/input")
SHIFT = 54072
BIND_GEN = 44_000_000
NAMES = ["00_registers", "01_lambda_selector", "02_classical_decoder_entry",
         "03_quantum_decoder_to_field_1", "04_field_1", "05_field_1_to_field_2", "06_field_2",
         "07_field_2_to_root_1330_phase", "08_lambda_phase", "09_root_1330_phase_to_field_3"]
KNOWN = {"02_classical_decoder_entry": 138583, "03_quantum_decoder_to_field_1": 12419616,
         "04_field_1": 52915, "05_field_1_to_field_2": 831418, "06_field_2": 69814,
         "07_field_2_to_root_1330_phase": 9093322, "08_lambda_phase": 73,
         "09_root_1330_phase_to_field_3": 4431050}


def log(m):
    print(f"[{time.time()-T0:7.1f}s] {m}", flush=True)


def find_dqi():
    return next(p for p in INPUT.rglob("dqi") if p.is_dir()
                and "quantum-ai-32-85306-task-generators" in p.as_posix())


def read_registers(path):
    import collections
    regs = collections.defaultdict(list)
    cur = {}
    with lzma.open(path, "rb") as fh:
        for raw in fh:
            p = raw.split()
            if not p:
                continue
            if p[0] == b"APPEND_TO_REGISTER":
                cur.setdefault(p[2], []).append(int(p[1][1:]))
            elif p[0] == b"REGISTER":
                regs[p[2].decode().strip('"')] = cur.pop(p[1], [])
    syn = set()
    for i in range(70):
        syn.update(regs[f"S{i}"])
    return regs, syn


def main():
    dqi = find_dqi()
    stages = json.loads((dqi / "stages.json").read_text())
    sys.path.insert(0, str(dqi))
    from arithmetic import emit_product
    import selector

    out_path = TMP / "prefix.kmx"
    count = 54144
    written = 0
    with out_path.open("wb") as out:
        # register header (meta)
        with lzma.open(dqi / "decoder" / "registers.kmx.xz", "rb") as fh:
            shutil.copyfileobj(fh, out, 1 << 20)
        # stage 01: generated selector
        buf = io.BytesIO()
        selector.emit_selector(buf)
        data = buf.getvalue()
        n = data.count(b"\n")
        out.write(data)
        count += n
        written += n
        log(f"selector lines={n} count={count}")
        for idx, st in enumerate(stages):
            nm = NAMES[idx]
            if nm in ("00_registers", "01_lambda_selector"):
                continue
            if nm == "09_root_1330_phase_to_field_3":
                remain = BIND_GEN - count
                log(f"stage09 lines to write={remain}")
                with lzma.open(dqi / st["kmx"], "rb") as fh:
                    for line in fh:
                        out.write(line)
                        count += 1
                        written += 1
                        remain -= 1
                        if remain <= 0:
                            break
                break
            if "field" in st:
                for part in st["d16"]:
                    if "product" in part:
                        b = io.BytesIO()
                        emit_product(b, dqi / part["product"])
                        d = b.getvalue()
                        n = d.count(b"\n")
                        out.write(d)
                        count += n
                        written += n
                    else:
                        with lzma.open(dqi / part["kmx"], "rb") as fh:
                            for line in fh:
                                out.write(line)
                                count += 1
                                written += 1
            elif "kmx" in st:
                with lzma.open(dqi / st["kmx"], "rb") as fh:
                    for line in fh:
                        out.write(line)
                        count += 1
                        written += 1
            elif st.get("generate") == "lambda_phase":
                b = io.BytesIO()
                selector.emit_lambda_phase(b)
                d = b.getvalue()
                n = d.count(b"\n")
                out.write(d)
                count += n
                written += n
    log(f"prefix lines written={written} count={count} bytes={out_path.stat().st_size/1e6:.0f}MB")

    # ---- simulate 256 shots and read all 900 qubits ----
    ver = next(iter(INPUT.rglob("verify_submission_dqi.py")))
    sys.path.insert(0, str(ver.parents[2] / "kickmix"))
    sys.path.insert(1, str(ver.parents[1]))
    import kickmix as km
    from dqi import verify_submission_dqi as vdqi

    c = km.Circuit.from_file(str(out_path), format="kmx")
    log(f"loaded prefix Q={c.num_qubits} ops={len(c)}")
    shots = 256
    spec = vdqi.ProblemSpecDQI.benchmark_instance(num_shots=shots)
    vdqi.validate_registers(c, spec)
    synd, mbuc, anc = vdqi.validate_registers(c, spec)
    synd_a, mbuc_a = km.array(synd), km.array(mbuc)
    w = vdqi.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    tables = vdqi.FieldTables(km.GF2Field(spec.degree))
    rng = np.random.default_rng(0x888888)
    syndromes, mbucv, phases = vdqi.sample_shots(spec, tables, rng, shots, w)
    sim = km.Simulator(batch_size=shots, debug_print=False, counting_operations=True, seed=0x888888)
    sim.use_same_registers_as(c)
    inp = vdqi.to_bits(syndromes, spec.degree)
    sim.write_across_shots(synd_a, inp)
    sim.write_across_shots(mbuc_a, vdqi.to_bits(mbucv, spec.degree))
    sim.do(c)
    vals = sim.read_across_shots(km.array([km.q(i) for i in range(900)]))
    log(f"read vals shape={vals.shape} ones={int(vals.sum())}")
    packed = np.packbits(np.asarray(vals, dtype=np.uint8), axis=1)
    np.save(WORK / "sigs.npy", packed)
    regs, syn = read_registers(dqi / "decoder" / "registers.kmx.xz")
    work = sorted(set(range(900)) - syn)
    meta = {"shots": shots, "num_qubits": int(c.num_qubits), "num_ops": len(c),
            "prefix_lines": count, "syn_n": len(syn), "work": work,
            "scratch": sorted(set(work) & {15, 30, 48, 81, 83, 85, 97, 162, 168, 261})}
    (WORK / "state_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1), flush=True)


if __name__ == "__main__":
    main()
