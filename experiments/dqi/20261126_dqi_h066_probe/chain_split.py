"""Turn 9 — does tonylica 4b572141 carry the H066 281 = 182 + 99 chain split?

Streams the 03 and 13 native blocks, segments maximal pure runs, and counts:
  * standalone 42-CCX GF(2^12) blocks and 99-CCX dim24 blocks;
  * maximal *runs* of 42-multiple blocks (the "chains");
  * run-length histogram.
The H066 claim is that the frontier has 281 one-way chains (182 forward/scale + 99
return), i.e. the run counts should be 182 and 99 if the claim applies to this decoder.
"""
from __future__ import annotations

import collections
import json
import lzma
from pathlib import Path

OUT = Path("/kaggle/working/out")
OUT.mkdir(parents=True, exist_ok=True)
INPUT = Path("/kaggle/input")
META = (b"APPEND_TO_REGISTER ", b"REGISTER ", b"SEMANTIC", b"ANNOTATION", b"INFO_TAG ")
FILES = {
    "03_quantum_decoder_to_field_1": "decoder/quantum_decoder_to_field_1.kmx.xz",
    "07_field_2_to_root_1330_phase": "decoder/field_2_to_root_1330_phase.kmx.xz",
    "09_root_1330_phase_to_field_3": "decoder/root_1330_phase_to_field_3.kmx.xz",
    "13_decoder_return": "decoder/decoder_return.kmx.xz",
}


def find_dqi():
    return next(p for p in INPUT.rglob("dqi") if p.is_dir()
                and "quantum-ai-32-85306-task-generators" in p.as_posix())


def main():
    dqi = find_dqi()
    out = {}
    for name, rel in FILES.items():
        size_hist = collections.Counter()
        runs = []  # list of (length_in_blocks, total_ccx)
        cur_blocks = 0
        cur_ccx = 0
        b_ccx = 0

        def close_block():
            nonlocal b_ccx, cur_blocks, cur_ccx
            if b_ccx:
                size_hist[b_ccx] += 1
                if b_ccx % 42 == 0 and b_ccx >= 42:
                    cur_blocks += b_ccx // 42
                    cur_ccx += b_ccx
                else:
                    if cur_blocks:
                        runs.append((cur_blocks, cur_ccx))
                        cur_blocks, cur_ccx = 0, 0
            b_ccx = 0

        with lzma.open(dqi / rel, "rb") as fh:
            for raw in fh:
                p = raw.split()
                if not p or p[0].startswith(META):
                    continue
                o = p[0]
                if o == b"CCX":
                    b_ccx += 1
                elif o not in (b"CX", b"SWAP", b"X") or b"if" in p:
                    close_block()
                elif o in (b"CX", b"SWAP", b"X"):
                    pass
        close_block()
        if cur_blocks:
            runs.append((cur_blocks, cur_ccx))
        # standalone 42 / 99
        out[name] = {
            "blocks_42": size_hist.get(42, 0),
            "blocks_99": size_hist.get(99, 0),
            "chain_runs": len(runs),
            "chain_blocks_42eq": sum(l for l, _ in runs),
            "run_len_hist": dict(sorted(collections.Counter(l for l, _ in runs).items())),
            "largest_runs": sorted(runs, reverse=True)[:10],
        }
        print(name, json.dumps({k: v for k, v in out[name].items() if k != "run_len_hist"}), flush=True)
    (OUT / "chain_split.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
