"""Local (tiny) analysis of the 900x256 signature matrix from state_probe.py.

No simulation: reads the packed signatures and the register metadata only.
Produces artifacts/signature_analysis.json.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"


def gf2_rank(rows: list[int]) -> int:
    basis = {}
    for x in rows:
        while x:
            i = x.bit_length() - 1
            if i in basis:
                x ^= basis[i]
            else:
                basis[i] = x
                break
    return len(basis)


def main():
    meta = json.loads((ART / "state_meta.json").read_text())
    packed = np.load(ART / "sigs.npy")
    bits = np.unpackbits(packed, axis=1)[:, : meta["shots"]]
    work = meta["work"]
    sig = {i: bits[i] for i in range(900)}
    by_sig = collections.defaultdict(list)
    for w in work:
        by_sig[sig[w].tobytes()].append(w)
    dup = [v for v in by_sig.values() if len(v) > 1]
    comp_pairs = [(a, b) for i, a in enumerate(work) for b in work[i + 1:]
                  if np.array_equal(sig[a], (~sig[b]) & 1)]
    const = [w for w in work if int(bits[w].sum()) in (0, meta["shots"])]
    rows = [int("".join(map(str, bits[w])), 2) for w in work]
    allrows = [int("".join(map(str, bits[w])), 2) for w in range(900)]
    out = {
        "shots": meta["shots"],
        "work_n": len(work),
        "distinct_work_signatures": len(by_sig),
        "duplicate_signature_groups": dup,
        "complement_equal_pairs": comp_pairs,
        "constant_work_wires": const,
        "gf2_rank_work": gf2_rank(rows),
        "gf2_rank_all900": gf2_rank(allrows),
        "ones_min": min(int(bits[w].sum()) for w in work),
        "ones_max": max(int(bits[w].sum()) for w in work),
        "checkpoint": {"prefix_lines": meta["prefix_lines"], "num_ops": meta["num_ops"]},
    }
    (ART / "signature_analysis.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
