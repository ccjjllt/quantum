"""Read the operation packet of the archived 900-qubit DQI circuit without running it."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
from pathlib import Path
import struct
import zipfile

import numpy as np

DIGEST = "3fb3bafb43fe78f55c2d3f8b8ca996dd20738f177992cef3fca227b481ffcc0f"
ROOT_WINDOW = (99_737_000, 104_716_000)


def analyze(f):
    assert hashlib.file_digest(f, "sha256").hexdigest() == DIGEST
    f.seek(0)
    header = struct.unpack("<16s4I9Q", f.read(104))
    print(f"Q={header[2]}, bits={header[3]}, instructions={header[5]}")
    for _ in range(header[4]):
        kind, size = struct.unpack("<QQ", f.read(16))
        assert kind == 0
        f.seek(size, 1)
    kind, size = struct.unpack("<QQ", f.read(16))
    assert kind == 1 and size == header[5]
    counts = Counter()
    depth = 0
    root_ops = bytearray()
    filtered = bytearray()
    for start in range(0, size, 1 << 20):
        raw = f.read(min(1 << 20, size - start))
        ops = np.frombuffer(raw, dtype=np.uint8)
        depths = depth + np.cumsum((ops == 129).astype(np.int32) - (ops == 1), dtype=np.int32)
        depth = int(depths[-1])
        for code in (48, 49, 50, 176, 177, 178):
            levels, totals = np.unique(depths[ops == code], return_counts=True)
            counts.update({(code, int(d)): int(n) for d, n in zip(levels, totals)})
        filtered.extend(ops[((ops & 48) == 48) | ((ops & 127) == 80)].tobytes())
        lo = max(0, ROOT_WINDOW[0] - start)
        hi = min(len(raw), ROOT_WINDOW[1] - start)
        if lo < hi:
            root_ops.extend(raw[lo:hi])
    print("Static three-qubit counts by (opcode, enclosing PUSH depth)", sorted(counts.items()))
    ccz = sum(n for (op, _), n in counts.items() if op & 127 == 48)
    print("Total Toffoli-like", sum(counts.values()), "CCZ", ccz)
    # Each POP closes the innermost PUSH. Prefix counters also include nested gates.
    by_gate = [0, 0, 0]
    stack = []
    roots = []
    for i, opcode in enumerate(root_ops, ROOT_WINDOW[0]):
        if opcode == 129:
            stack.append((i, by_gate.copy()))
        elif opcode == 1 and stack:
            begin, prev = stack.pop()
            if [a-b for a, b in zip(by_gate, prev)] == [1, 10, 0]:
                roots.append((begin, i))
        elif opcode & 48 == 48:
            by_gate[opcode & 3] += 1
    print("11-gate root blocks", len(roots), "first push / last pop", roots[0][0], roots[-1][1])
    print("Other CCZ", ccz - len(roots))
    ccx, hmr = bytes([49]), bytes([80])
    prefix = ccx*99 + hmr*24 + ccx*84 + hmr*12 + ccx*42 + hmr*12
    print("Raw npclose prefix matches after deleting non-Toffoli, non-HMR ops", filtered.count(prefix))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("circuit", type=Path)
    args = parser.parse_args()
    with ExitStack() as files:
        if args.circuit.suffix == ".zip":
            archive = files.enter_context(zipfile.ZipFile(args.circuit))
            circuit = files.enter_context(archive.open("dqi.kmb"))
        else:
            circuit = files.enter_context(args.circuit.open("rb"))
        analyze(circuit)
