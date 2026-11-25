"""Turn 2B step 3 — how much of the 900Q's cheap return uses the 10-wire D16 scratch pool?

If `13_decoder_return` (107,045 CCX) routes a large fraction of its arithmetic through the
10 scratch wires q15 q30 q48 q81 q83 q85 q97 q162 q168 q261, while the 890Q reverse has no
such pool (its 50 work wires are 4x12+2), that is the structural reason the 890Q must use
a fused, gate-expensive reverse.

Static count only.
"""
from __future__ import annotations

import collections
import json
import lzma
import sys
from pathlib import Path

OUT = Path("/kaggle/working/out")
OUT.mkdir(parents=True, exist_ok=True)
INPUT = Path("/kaggle/input")
SCRATCH = {15, 30, 48, 81, 83, 85, 97, 162, 168, 261}
FILES = {
    "03_quantum_decoder_to_field_1": "decoder/quantum_decoder_to_field_1.kmx.xz",
    "07_field_2_to_root_1330_phase": "decoder/field_2_to_root_1330_phase.kmx.xz",
    "09_root_1330_phase_to_field_3": "decoder/root_1330_phase_to_field_3.kmx.xz",
    "11_field_3_to_field_4": "decoder/field_3_to_field_4.kmx.xz",
    "13_decoder_return": "decoder/decoder_return.kmx.xz",
}


def find_dqi():
    return next(p for p in INPUT.rglob("dqi") if p.is_dir()
                and "quantum-ai-32-85306-task-generators" in p.as_posix())


def read_registers(path):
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
    regs, syn = read_registers(dqi / "decoder" / "registers.kmx.xz")
    work = set(range(900)) - syn
    out = {"scratch": sorted(SCRATCH), "stages": {}}
    for name, rel in FILES.items():
        c = collections.Counter()
        with lzma.open(dqi / rel, "rb") as fh:
            for raw in fh:
                p = raw.split()
                if not p:
                    continue
                if p[0] == b"CCX" and len(p) >= 4:
                    a, b, t = int(p[1][1:]), int(p[2][1:]), int(p[3][1:])
                    c["ccx"] += 1
                    if a in SCRATCH or b in SCRATCH or t in SCRATCH:
                        c["ccx_touch_scratch"] += 1
                    if a in syn or b in syn or t in syn:
                        c["ccx_touch_syn"] += 1
                    if a in work and b in work and t in work:
                        c["ccx_all_work"] += 1
                    if t in SCRATCH:
                        c["ccx_target_scratch"] += 1
                elif p[0] == b"CX" and len(p) >= 3:
                    a, b = int(p[1][1:]), int(p[2][1:])
                    c["cx"] += 1
                    if a in SCRATCH or b in SCRATCH:
                        c["cx_touch_scratch"] += 1
                elif p[0] in (b"CSWAP", b"CCZ") and len(p) >= 4:
                    a, b, t = int(p[1][1:]), int(p[2][1:]), int(p[3][1:])
                    if a in SCRATCH or b in SCRATCH or t in SCRATCH:
                        c[p[0].decode() + "_touch_scratch"] += 1
        out["stages"][name] = dict(c)
        print(name, dict(c), flush=True)
    (OUT / "scratch900.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
