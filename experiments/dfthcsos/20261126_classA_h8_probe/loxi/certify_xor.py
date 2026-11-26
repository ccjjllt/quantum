"""Prove the compiled ANGLE family for every address, destination and HMR outcome.

Track each wire as an address truth table XOR a linear form of arbitrary
destination bits. Every AND control in the emitted circuit is address-only.
Each HMR's phase is discharged by checking the XOR of its conditional
Z and CZ phase functions against the measured wire on every address.
"""

import argparse
from pathlib import Path
import re
import kickmix
import numpy as np
from recover_products import packed


def certify(folder):
    with np.load(folder / "submission.npz", allow_pickle=False) as src:
        words = src["angle_words"]
    n = len(words)
    one = (1 << n) - 1
    prev = None
    total = 0
    for k in range(len(list(folder.glob("angle_k_*.kmb")))):
        c = kickmix.Circuit.from_file(folder / f"angle_k_{k}.kmb", format="kmb")
        regs = c.register_data
        num_words = len(regs) - 1
        word_bits = len(regs["word_0"])
        if any(len(regs[f"word_{j}"]) != word_bits for j in range(num_words)):
            raise ValueError("word registers must have a common width")
        z = [q.id for j in range(num_words) for q in regs[f"word_{j}"]]
        ab = [q.id for q in regs["selection"]]
        q = [0] * c.num_qubits
        for i, t in enumerate(ab):
            q[t] = packed(np.arange(n) >> i & 1)
        for i, t in enumerate(z):
            q[t] = 1 << (n + i)
        initial = q.copy()
        current = np.zeros((n, num_words), dtype=np.uint8)
        batch = words[:, k * num_words : (k + 1) * num_words]
        current[:, : batch.shape[1]] = batch
        delta = current if prev is None else current ^ prev
        prev = current
        pending = None
        for line in str(c).splitlines():
            op, *args = line.split()
            w = list(map(int, re.findall(r"\bq(\d+)\b", line)))
            if op in {"REGISTER", "APPEND_TO_REGISTER"}:
                continue
            if pending is not None:
                bit, value = pending
                if op == "NEG" and args == ["if", bit]:
                    pending = bit, value ^ one
                    continue
                if op in {"Z", "CZ"} and args[-2:] == ["if", bit]:
                    if any(q[t] >> n for t in w):
                        raise ValueError(
                            f"ANGLE {k}: destination-dependent correction at {line}"
                        )
                    phase = q[w[0]] if op == "Z" else q[w[0]] & q[w[1]]
                    pending = bit, value ^ phase
                    continue
                if value:
                    raise ValueError(
                        f"ANGLE {k}: incomplete HMR correction before {line}"
                    )
                pending = None
            if "if" in args:
                raise ValueError(f"unpaired conditional gate {line}")
            elif op == "X":
                q[w[0]] ^= one
            elif op == "CX":
                q[w[1]] ^= q[w[0]]
            elif op == "SWAP":
                q[w[0]], q[w[1]] = q[w[1]], q[w[0]]
            elif op == "CCX":
                if (q[w[0]] | q[w[1]]) >> n:
                    raise ValueError(
                        f"ANGLE {k}: product control depends on destination at {line}"
                    )
                q[w[2]] ^= q[w[0]] & q[w[1]]
            elif op == "R":
                if q[w[0]] != 0:
                    raise ValueError(
                        f"ANGLE {k}: reset of a live quantum value at {line}"
                    )
            elif op == "HMR":
                pending = args[1], q[w[0]]
                q[w[0]] = 0
            else:
                raise ValueError(f"unrecognized gate {line}")
        if pending is not None and pending[1]:
            raise ValueError("unmatched HMR")
        for i, t in enumerate(z):
            initial[t] ^= packed(delta[:, i // word_bits] >> (i % word_bits) & 1)
        if q != initial:
            raise ValueError(f"ANGLE {k}: full XOR/clean workspace identity failed")
        total += c.operation_statistics().num_toffoli_like
    if (k + 1) * num_words < words.shape[1]:
        raise ValueError("incomplete loader family")
    print(
        f"PASS: {k + 1} loaders, {n} addresses, all 2^{len(z)} destinations, all measurement outcomes; {total} forward Toffolis"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    certify(p.parse_args().folder)