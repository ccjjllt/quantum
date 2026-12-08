"""Find forward/inverse checkpoint differences on every HMR history (stdlib).

Keep checkpoints.py with care.py and ledger.py. The full run uses the pinned
m653125 KMX and all legal inputs, for example on a Kaggle CPU:

    python -B checkpoints.py parent.kmx --output checkpoints.json

Use --sample 1 2 3 4 to restrict the input domain while retaining every tape.
Reported range endpoints are inclusive; all PCs are zero-based pre-instruction.
"""
import argparse
from bisect import bisect_left
from hashlib import sha256
import json
from pathlib import Path

from care import DATA, chunks, instructions, joint_leaves, merge_ranges, write_json
from ledger import Diagram, LAST, PIN, control, value


CUTS = (3924, 3925, 3944, 29241, 29290)
ANCHORS = ("HMR q27 b142", "HMR q23 b143", "HMR q26 b144",
           "Z q26 if b142", "Z q29 if b1600")
LABELS = ("b142", "b143", "b144", "any_of_three")


def make_blocks(lines):
    if tuple(lines[pc] for pc in CUTS) != ANCHORS:
        raise ValueError("Pinned checkpoint instructions differ")
    code = instructions(lines, CUTS[-1])
    pcs = [entry[0] for entry in code]
    indices = [0] + [bisect_left(pcs, cut) for cut in CUTS]
    return [code[a:b] for a, b in zip(indices, indices[1:])]


def compare(blocks, initial, active, one):
    d = Diagram(one)
    q = [d.leaf(v) for v in initial] + [d.zero] * 14
    bits, stack = {}, [d.one]

    def xor(a, b):
        return d.op("^", a, b)

    def mul(a, b):
        return d.op("&", a, b)

    def parity(*terms):
        result = d.zero
        for node in terms:
            result = xor(result, node)
        return result

    saved = []
    delta = []
    for cut, block in zip(CUTS, blocks):
        for pc, op, args, guard in block:
            enabled = control(d, pc, op, args, guard, bits, stack)
            if op in DATA:
                value(op, args, enabled, q, xor, mul, d.one)
        if stack != [d.one]:
            raise ValueError(f"Unexpected conditional scope at {cut}")
        if cut in CUTS[:3]:
            saved.append(q[{3924: 27, 3925: 23, 3944: 26}[cut]])
        elif cut == 29241:
            delta.append(parity(saved[0], q[26], q[21], q[20], q[25], d.one))
            delta.append(parity(saved[1], q[22], q[23], q[25]))
        else:
            delta.append(xor(saved[2], q[29]))

    # joint_leaves follows the same physical HMR history for the three deltas.
    # An input is forced to differ if no reachable tuple has equality on it.
    possible = [0] * 4
    forced = [active] * 4
    for a, b, c in joint_leaves(d, delta):
        for i, differences in enumerate((a, b, c, a | b | c)):
            possible[i] |= active & differences
            forced[i] &= differences
    d.clear()
    d.nodes.clear()
    d.unique.clear()
    return possible, forced


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kmx", type=Path)
    p.add_argument("--output", type=Path, help="write JSON atomically; default stdout")
    p.add_argument("--chunk-bits", type=int, default=12, choices=range(6, 17),
                   metavar="6..16")
    p.add_argument("--sample", type=int, nargs="+", metavar="X")
    a = p.parse_args()
    if a.output and a.kmx.resolve() == a.output.resolve():
        p.error("KMX and output must be distinct")
    if a.sample is not None:
        if any(x < 1 or x > LAST for x in a.sample):
            p.error(f"--sample accepts inputs 1..{LAST}")
        a.sample = sorted(set(a.sample))
    raw = a.kmx.read_bytes()
    if sha256(raw).hexdigest() != PIN:
        p.error("KMX differs from pinned m653125")
    blocks = make_blocks(raw.decode("ascii").splitlines())
    ranges = {name: {"any_tape_mismatch": [], "every_tape_mismatch": []} for name in LABELS}
    count = 0
    for xs, active, one, initial in chunks(a.sample, a.chunk_bits):
        possible, forced = compare(blocks, initial, active, one)
        for label, any_mask, all_mask in zip(LABELS, possible, forced):
            if all_mask & ~any_mask:
                raise ValueError(f"Inconsistent tape bounds for {label}")
            merge_ranges(ranges[label]["any_tape_mismatch"], xs, any_mask)
            merge_ranges(ranges[label]["every_tape_mismatch"], xs, all_mask)
        count += active.bit_count()
    expected = LAST if a.sample is None else len(a.sample)
    if count != expected:
        raise ValueError(f"Visited {count} of {expected} inputs")
    results = {}
    for label, bounds in ranges.items():
        results[label] = {name: {"ranges": spans,
                                "input_count": sum(hi - lo + 1 for lo, hi in spans)}
                          for name, spans in bounds.items()}
    report = {"pin": PIN, "legal_inputs_covered": count, "sample_inputs": a.sample,
              "forward_cuts": list(CUTS[:3]), "inverse_cuts": [29241, 29241, 29290],
              "range_endpoints": "inclusive", "results": results}
    if a.output:
        write_json(a.output, report)
    else:
        print(json.dumps(report, separators=(",", ":")))


if __name__ == "__main__":
    main()
