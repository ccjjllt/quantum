"""Export a pinned m653125 care set on Kaggle CPU (Python 3.12, stdlib).

Place care.py and its sibling ledger.py together. Example commands:

  python -B care.py parent.kmx --mode ho --output ho.json --compare-c c-vs-j.json
  python -B care.py parent.kmx --mode q35 --output q35.json --extra-wires 12 14
  python -B care.py parent.kmx --mode ho --output small.json --sample 1 2 484

Without --sample, each legal x=1..3133452 is covered on every HMR history.
PCs are zero-based and denote the state before the indicated instruction.
The integer key packs the listed wires little-endian. Each reachable key
must have exactly one target value. Conflicts abort before writing a table.
HO's target is the integer reference documented in ho.md and
build_phase1_miracle.py. q35's target is read directly from the physical state.
The separate optional C-vs-J report gives inclusive raw-input ranges for which
at least one, or every, transcript disagrees. A sample is identified in all
output files by sample_inputs and its actual legal_inputs count.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

from ledger import Diagram, LAST, PIN, control, parse, planes, value


HO = [*range(2, 15), 24, 26]
Q35 = [*range(15, 22), 30]
CUTS = {"ho": 23770, "q35": 20515}
C_PC = 6479
DATA = {"X", "CX", "CCX", "SWAP", "CSWAP", "HMR"}
CONTROL = {"PUSH_CONDITION", "POP_CONDITION", "BIT_INVERT", "BIT_STORE0"}
PASSIVE = {"REGISTER", "APPEND_TO_REGISTER", "Z", "CZ", "CCZ", "NEG", "Z_POW"}


def ho_reference(key):
    """J on the first fifteen key bits, ignoring appended spectator wires."""
    carry = key & 1  # q2
    word = (key >> 1) & 31  # q3..7
    e, f = (key >> 13) & 1, (key >> 14) & 1  # q24, q26
    h0, h1, h2, h3 = [((key >> i) & 1) ^ f for i in range(9, 13)]
    w = int(((key >> 6) & 7) == 0) & f & (1 ^ e)
    s = h0 + h1 + 2*h2 + 5*h3 + 2*h3*h1 + 4*h3*h2 + 4*e + w + h3*w
    return 1 ^ (((word + carry + 34 - s) >> 5) & 1)


def chunks(sample, width):
    """Yield input coordinates, live lanes, full lane mask and q0..q21 planes."""
    size = 1 << width
    if sample is not None:
        for start in range(0, len(sample), size):
            xs = sample[start:start + size]
            mask = (1 << len(xs)) - 1
            yield xs, mask, mask, planes(xs)[:22]
        return
    one = (1 << size) - 1
    low = [(one // ((1 << (1 << i)) + 1)) << (1 << i) for i in range(width)]
    for start in range(0, LAST + 1, size):
        active = (1 << min(size, LAST + 1 - start)) - 1
        if start == 0:
            active ^= 1
        high = [one if start >> i & 1 else 0 for i in range(width, 22)]
        yield range(start, start + size), active, one, low + high


def instructions(lines, cut):
    code = []
    for pc, line in enumerate(lines[:cut]):
        op = line.split(maxsplit=1)[0]
        if op in PASSIVE:
            continue
        if op not in DATA | CONTROL:
            raise ValueError(f"Unknown instruction at PC {pc}: {line}")
        code.append((pc, *parse(line)))
    return code


def joint_leaves(d, nodes):
    """Enumerate reachable bitplane tuples, always choosing one shared tape."""
    todo = [tuple(nodes)]
    seen = set()
    while todo:
        ids = todo.pop()
        if ids in seen:
            continue
        seen.add(ids)
        data = [d.nodes[i] for i in ids]
        top = max(var for var, _, _ in data)
        if top < 0:
            yield [lo for _, lo, _ in data]
            continue
        for arm in (1, 2):
            todo.append(tuple(row[arm] if row[0] == top else i
                              for row, i in zip(data, ids)))


def key_groups(columns, active, bit=0, key=0):
    """Partition legal lanes by simultaneous wire values."""
    if bit == len(columns):
        yield key, active
        return
    low, high = active & ~columns[bit], active & columns[bit]
    if low:
        yield from key_groups(columns, low, bit + 1, key)
    if high:
        yield from key_groups(columns, high, bit + 1, key | (1 << bit))


def collect(code, mode, wires, compare_c, active, one, input_planes, care):
    d = Diagram(one)
    q = [d.leaf(v) for v in input_planes] + [d.zero]*14
    bits, stack = {}, [d.one]
    c_before = None

    def xor(a, b):
        return d.op("^", a, b)

    def mul(a, b):
        return d.op("&", a, b)

    for pc, op, args, guard in code:
        if compare_c and pc == C_PC:
            c_before = q[23]
        enabled = control(d, pc, op, args, guard, bits, stack)
        if op in DATA:
            value(op, args, enabled, q, xor, mul, d.one)
    if stack != [d.one]:
        raise ValueError("Cut lies inside a PUSH_CONDITION scope")

    outputs = [q[i] for i in wires]
    if mode == "q35":
        outputs.append(q[35])
    if compare_c:
        if c_before is None:
            raise ValueError("Missing forward C snapshot")
        outputs.append(c_before)
    possible_match = possible_mismatch = 0
    for leaf in joint_leaves(d, outputs):
        for key, part in key_groups(leaf[:len(wires)], active):
            if mode == "ho":
                target = ho_reference(key)
            else:
                measured = leaf[-1] & part
                if measured not in (0, part):
                    raise ValueError(f"q35 takes both values on key {key} in one tape")
                target = int(measured == part)
            if care.setdefault(key, target) != target:
                raise ValueError(f"Key {key} takes both target values across inputs or tapes")
            if compare_c:
                differing = part & (~leaf[-1] if target else leaf[-1])
                possible_mismatch |= differing
                possible_match |= part ^ differing
    # Discard potentially large integer leaves before building the next chunk.
    d.clear()
    d.nodes.clear()
    d.unique.clear()
    if compare_c and (possible_match | possible_mismatch) != active:
        raise ValueError("C-vs-J coverage incomplete")
    return possible_mismatch, active & ~possible_match if compare_c else 0


def merge_ranges(ranges, xs, mask):
    while mask:
        first = mask & -mask
        x = xs[first.bit_length() - 1]
        if ranges and ranges[-1][1] + 1 == x:
            ranges[-1][1] = x
        else:
            ranges.append([x, x])
        mask ^= first


def write_json(path, data):
    # A failed run must not expose a partial table to the synthesis driver.
    tmp = None
    try:
        with NamedTemporaryFile(mode="w", dir=path.parent, prefix=path.name + ".",
                                delete=False, encoding="utf-8") as stream:
            tmp = Path(stream.name)
            json.dump(data, stream, separators=(",", ":"))
            stream.write("\n")
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kmx", type=Path)
    p.add_argument("--mode", choices=CUTS, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--extra-wires", type=int, nargs="+", default=[])
    p.add_argument("--compare-c", type=Path, help="HO-only path for the separate C-vs-J report")
    p.add_argument("--chunk-bits", type=int, default=12, choices=range(6, 17),
                   metavar="6..16", help="process 2^N inputs per chunk (default 12)")
    p.add_argument("--sample", type=int, nargs="+", metavar="X")
    a = p.parse_args()
    if a.compare_c and a.mode != "ho":
        p.error("--compare-c requires --mode ho")
    paths = [a.kmx, a.output] + ([a.compare_c] if a.compare_c else [])
    if len({path.resolve() for path in paths}) != len(paths):
        p.error("KMX and output paths must be distinct")
    if a.sample is not None:
        if any(not 1 <= x <= LAST for x in a.sample):
            p.error(f"--sample accepts legal inputs 1..{LAST}")
        a.sample = sorted(set(a.sample))
    base = HO if a.mode == "ho" else Q35
    wires = base + a.extra_wires
    # HO borrows these six clean wires inside the comparator. At the q35
    # recovery cut q22,q27,q34 are clean and q35 is the requested target.
    reserved = {22, 23, 27, 30, 34, 35} if a.mode == "ho" else {22, 27, 34, 35}
    if (len(wires) != len(set(wires)) or any(not 0 <= w < 36 for w in wires)
            or reserved.intersection(a.extra_wires)):
        p.error("extra wires must be distinct available data wires outside the base support")
    raw = a.kmx.read_bytes()
    if sha256(raw).hexdigest() != PIN:
        p.error("KMX SHA-256 differs from the pinned m653125 circuit")
    cut = CUTS[a.mode]
    code = instructions(raw.decode("ascii").splitlines(), cut)
    visited = 0
    care = {}
    any_ranges, every_ranges = [], []
    for xs, active, one, input_planes in chunks(a.sample, a.chunk_bits):
        possible, forced = collect(code, a.mode, wires, bool(a.compare_c),
                                   active, one, input_planes, care)
        if a.compare_c:
            merge_ranges(any_ranges, xs, possible)
            merge_ranges(every_ranges, xs, forced)
        visited += active.bit_count()
    expected = LAST if a.sample is None else len(a.sample)
    if visited != expected:
        raise ValueError(f"Visited {visited} inputs, expected {expected}")
    common = {"pin": PIN, "mode": a.mode, "wires": wires, "legal_inputs": visited, "cut": cut}
    if a.sample is not None:
        common["sample_inputs"] = a.sample
    if a.compare_c:
        compare = dict(common, c_wire=23, c_cut=C_PC, target="J", range_endpoints="inclusive")
        for label, ranges in (("any_tape_mismatch", any_ranges),
                              ("every_tape_mismatch", every_ranges)):
            compare[label] = {"input_count": sum(hi - lo + 1 for lo, hi in ranges),
                              "ranges": ranges}
        write_json(a.compare_c, compare)
    write_json(a.output, dict(common, rows=sorted(care.items())))
    print(f"{a.mode}: {visited} legal inputs, {len(care)} keys at PC {cut}", file=sys.stderr)


if __name__ == "__main__":
    main()
