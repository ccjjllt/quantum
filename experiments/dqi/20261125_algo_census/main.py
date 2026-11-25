"""qcc-dqi-algo-census: per-stage Toffoli anatomy of tonylica 4b572141 from the generator stream.

Reads the *generator* parts (tonylica dataset) instead of the 617 MB .kmb: build.py
concatenates them in stages.json order, so each stage part IS the stage's op stream.
For stages 03/05/07/09/11/13 (the 87 % that carries 03+07+13) we stream every line and
do a maximal-pure-run (X/CX/SWAP/CCX) block census with wire-role classification
(syndrome qubit vs ancilla), a full size histogram, and a block-signature diff 03 vs 13.

No simulation, no linear algebra, no verifier. Static/count analysis only.
"""
from __future__ import annotations

import collections
import io
import json
import lzma
import sys
from pathlib import Path

WORK = Path("/kaggle/working")
input_root = Path("/kaggle/input")
META = {b"APPEND_TO_REGISTER", b"REGISTER", b"SEMANTIC", b"ANNOTATION", b"INFO_TAG"}


def find_dqi() -> Path:
    return next(p for p in input_root.rglob("dqi") if p.is_dir() and "quantum-ai-32-85306-task-generators" in p.as_posix())


def read_registers(path: Path):
    """Returns {reg_name: [wire ids]} and the S0..S69 qubit id set."""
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
                name = p[2].decode().strip('"')
                regs[name] = cur.pop(p[1], [])
    syn = set()
    for i in range(70):
        syn.update(regs[f"S{i}"])
    return regs, syn


def iter_stage(dqi: Path, st: dict):
    """Yields raw lines of one stage part."""
    if "field" in st:
        if str(dqi) not in sys.path:
            sys.path.insert(0, str(dqi))
        from arithmetic import emit_product

        for part in st["d16"]:
            if "product" in part:
                buf = io.BytesIO()
                emit_product(buf, dqi / part["product"])
                for line in buf.getvalue().splitlines(keepends=True):
                    yield line
            else:
                with lzma.open(dqi / part["kmx"], "rb") as fh:
                    for line in fh:
                        yield line
    else:
        with lzma.open(dqi / st["kmx"], "rb") as fh:
            for line in fh:
                yield line


def census(lines, syn: set, bin_ops: int = 1_000_000):
    """Streaming maximal-pure-run block census."""
    hist = collections.Counter()          # n_ccx -> count
    hist_t = collections.Counter()        # n_ccx -> total ccx
    hist_syn = collections.Counter()      # n_ccx -> count of blocks touching a syndrome wire
    sig = collections.Counter()           # (n_ccx, n_out, n_syn_tg, n_syn_ctl) -> count
    ops = collections.Counter()
    n_ops = 0
    # running block
    b_ccx = 0
    b_wires = set()
    b_tgts = set()
    b_ctl = set()
    bins = collections.Counter()
    bin_idx = 0

    def close():
        nonlocal b_ccx, b_wires, b_tgts, b_ctl
        if b_ccx:
            hist[b_ccx] += 1
            hist_t[b_ccx] += b_ccx
            nsyn_t = len(b_tgts & syn)
            nsyn_c = len(b_ctl & syn)
            if nsyn_t or nsyn_c:
                hist_syn[b_ccx] += b_ccx
            sig[(b_ccx, len(b_tgts), nsyn_t, nsyn_c)] += 1
        b_ccx = 0
        b_wires = set()
        b_tgts = set()
        b_ctl = set()

    for raw in lines:
        n_ops += 1
        bin_idx = n_ops // bin_ops
        p = raw.split()
        if not p:
            continue
        op = p[0]
        if op in META:
            ops[op] += 1
            continue
        if b"if" in p:
            # conditional op: never inside a pure block
            close()
            ops[b"COND"] += 1
            continue
        if op == b"CCX":
            a, b, c = int(p[1][1:]), int(p[2][1:]), int(p[3][1:])
            b_ccx += 1
            bins[bin_idx] += 1
            b_wires.update((a, b, c))
            b_ctl.update((a, b))
            b_tgts.add(c)
            ops[op] += 1
        elif op == b"CX":
            a, b = int(p[1][1:]), int(p[2][1:])
            b_wires.update((a, b))
            b_ctl.add(a)
            b_tgts.add(b)
            ops[op] += 1
        elif op == b"SWAP":
            a, b = int(p[1][1:]), int(p[2][1:])
            b_wires.update((a, b))
            ops[op] += 1
        elif op == b"X":
            a = int(p[1][1:])
            b_wires.add(a)
            b_tgts.add(a)
            ops[op] += 1
        else:
            close()
            ops[op] += 1
    close()
    return {
        "n_ops": n_ops,
        "ops": {k.decode(): v for k, v in ops.items()},
        "ccx_total": sum(k * v for k, v in hist_t.items()),
        "n_blocks": sum(hist.values()),
        "hist": dict(sorted(hist.items())),
        "hist_t": dict(sorted(hist_t.items())),
        "syn_hist_t": dict(sorted(hist_syn.items())),
        "sig": sig,
        "bins": dict(sorted(bins.items())),
    }


def mult_estimate(hist: dict) -> dict:
    """Attributes each 1-CCX-per-term block to the established families."""
    fam = {"gf12_mult": 0, "dim24_mult": 0, "f70_map": 0, "f25_map": 0, "f84_map": 0,
           "f126_3x42": 0, "f198_2x99": 0, "chain42": 0, "chain99": 0, "and_gadget": 0, "other": 0}
    t = collections.Counter()
    for n, c in hist.items():
        if n == 1:
            fam["and_gadget"] += c; t["and_gadget"] += c
        elif n == 42:
            fam["gf12_mult"] += c; t["gf12_mult"] += 42 * c
        elif n == 99:
            fam["dim24_mult"] += c; t["dim24_mult"] += 99 * c
        elif n == 126:
            fam["f126_3x42"] += c; t["f126_3x42"] += 126 * c
        elif n == 198:
            fam["f198_2x99"] += c; t["f198_2x99"] += 198 * c
        elif n == 70:
            fam["f70_map"] += c; t["f70_map"] += 70 * c
        elif n == 25:
            fam["f25_map"] += c; t["f25_map"] += 25 * c
        elif n == 84:
            fam["f84_map"] += c; t["f84_map"] += 84 * c
        elif n % 42 == 0 and n >= 504:
            fam["chain42"] += n // 42 * c; t["chain42"] += n * c
        elif n % 99 == 0 and n >= 396:
            fam["chain99"] += n // 99 * c; t["chain99"] += n * c
        else:
            fam["other"] += c; t["other"] += n * c
    return fam, dict(t)


def main():
    dqi = find_dqi()
    regs, syn = read_registers(dqi / "decoder" / "registers.kmx.xz")
    stages = json.loads((dqi / "stages.json").read_text())
    names = {
        0: "00_registers", 1: "01_lambda_selector", 2: "02_classical_decoder_entry",
        3: "03_quantum_decoder_to_field_1", 4: "04_field_1", 5: "05_field_1_to_field_2",
        6: "06_field_2", 7: "07_field_2_to_root_1330_phase", 8: "08_lambda_phase",
        9: "09_root_1330_phase_to_field_3", 10: "10_field_3", 11: "11_field_3_to_field_4",
        12: "12_field_4", 13: "13_decoder_return", 14: "14_restore_gauges",
    }
    out = {"syndrome_qubits": len(syn), "n_registers": len(regs), "stages": {}}
    sigs = {}
    for idx, st in enumerate(stages):
        if not ("kmx" in st or "field" in st):
            continue  # pure-classical generated stage, 0 Toffoli
        name = names.get(idx, f"{idx:02d}")
        r = census(iter_stage(dqi, st), syn)
        fam, fam_t = mult_estimate(r.pop("hist"))
        r["family_blocks"] = fam
        r["family_t"] = fam_t
        sigs[name] = r.pop("sig")
        out["stages"][name] = r
        print(f"{name}: ops={r['n_ops']} ccx={r['ccx_total']} blocks={r['n_blocks']} "
              f"fam={ {k: v for k, v in fam.items() if v} }", flush=True)
    # ---- block-signature diff: 13 vs 03 ----
    a = sigs.get("03_quantum_decoder_to_field_1", collections.Counter())
    b = sigs.get("13_decoder_return", collections.Counter())
    only13 = {k: b[k] - a[k] for k in b if b[k] > a.get(k, 0)}
    only03 = {k: a[k] - b[k] for k in a if a[k] > b.get(k, 0)}
    t13 = sum(k[0] * v for k, v in only13.items())
    t03 = sum(k[0] * v for k, v in only03.items())
    out["sigdiff_13_minus_03"] = {
        "t_in_13_unmatched_by_03": t13,
        "t_in_03_unmatched_by_13": t03,
        "n13_total_t": sum(k[0] * v for k, v in b.items()),
        "n03_total_t": sum(k[0] * v for k, v in a.items()),
        "top_only13": [[list(k), v] for k, v in sorted(only13.items(), key=lambda kv: -kv[0][0] * kv[1])[:25]],
        "top_only03": [[list(k), v] for k, v in sorted(only03.items(), key=lambda kv: -kv[0][0] * kv[1])[:25]],
    }
    (WORK / "census.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["sigdiff_13_minus_03"], indent=1)[:3000])
    print("DONE")


if __name__ == "__main__":
    main()
