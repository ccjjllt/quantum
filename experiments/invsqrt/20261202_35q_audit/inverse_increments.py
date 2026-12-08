"""One fewer carry slot in the five b1408 inverse-divider increment rows."""
from fractions import Fraction
from hashlib import sha256
from itertools import product

from inverse_rows import SOURCE, SHA, expected_cost, proof
from phase_leaves import clean_flags

# Prefix start (proves both input carries), edit start, final two eraser
# starts, edit end, and the always-on row-enable bit.
ROWS = [(24595, 24617, 24648, 24653, 24662, 1409),
        (24796, 24823, 24854, 24863, 24872, 1451),
        (25096, 25124, 25163, 25172, 25181, 1493),
        (25400, 25428, 25467, 25476, 25485, 1535),
        (25635, 25663, 25702, 25711, 25720, 1567)]


def eraser(body, guard):
    h = next(i for i, line in enumerate(body) if line.startswith("HMR "))
    _, target, bit = body[h].split()
    previous = body[0].split()[1]
    assert body[0] == f"CX {previous} {target} if b{guard}"
    prepare = body[1:h-1]
    assert body[h-1] == f"PUSH_CONDITION if b{guard}" and body[h+2] == "POP_CONDITION"
    x, y = body[h+1].split()[1:3]
    assert body[h+1] == f"CZ {x} {y} if {bit}" and body[h+3:] == prepare[::-1]
    return target, previous, prepare, x, y, bit


def reduced_increment(source, index):
    _, start, a, b, end, guard = ROWS[index]
    middle = source[start:a]
    lower = source[b:end]
    v, u, pv, xv, yv, bv = eraser(source[a:b], guard)
    u2, p, pu, xu, yu, bu = eraser(lower, guard)
    assert (v, u, u2) == ("q27", "q35", "q35")
    assert not any(u in line.split() for line in middle)
    assert all(sum(bit in line.split() for line in source) == 2 for bit in (bu, bv))
    h, hz = f"b{3600+2*index}", f"b{3601+2*index}"
    assert all(h not in l.split() and hz not in l.split() for l in source)
    # Move the lower erasure up and use its cleared slot for the final
    # carry, including the existing b1408-controlled quarter-angle rotation.
    relocated = [" ".join(u if w == "q34" else w for w in l.split()) for l in middle]
    compute = pu + [f"CCX {xu} {yu} {u}"] + pu[::-1] + [f"CX {p} {u}"]
    phase = [f"Z {u}"] + pv + [f"CZ {xv} {yv}"] + pv[::-1]
    clear = [f"CX {p} {u}"] + pu + [f"HMR {u} {hz}", f"CZ {xu} {yu} if {hz}"] + pu[::-1]
    alt = (lower + relocated + [f"HMR {v} {h}", f"PUSH_CONDITION if {h}"]
           + compute + phase + clear + ["POP_CONDITION"])
    assert all("q34" not in l.split() for l in alt)
    return start, end, alt


def exact(body, free, outer):
    one, variables = proof.basis(len(free))
    initial = [0]*36
    for w, plane in zip(free, variables):
        initial[w] = plane
    ops, selector = proof.plan(body, outer)
    ids = [i for i in range(selector.bit_length()) if selector >> i & 1]
    first = None
    for val in product((0, 1), repeat=len(ids)):
        tape = sum(x << i for i, x in zip(ids, val))
        wires, phase, rotation, _ = proof.evaluate_row(ops, initial.copy(), one, selector, tape)
        result = wires, {m: p for m, p in phase.items() if p}, rotation
        if first is None:
            first = result
        assert result == first
    return first


def main():
    raw = SOURCE.read_bytes()
    assert sha256(raw).hexdigest() == SHA
    source = raw.decode("ascii").splitlines()
    for wire in (27, 34, 35):
        assert all(clean_flags(source, {r[0]: (wire, True) for r in ROWS}).values())
    depth = 0
    unguarded = set()
    for pc, line in enumerate(source):
        if depth == 0 and " if " not in line:
            unguarded.add(pc)
        depth += int(line.startswith("PUSH_CONDITION")) - int(line == "POP_CONDITION")
    for i, (lo, start, _, _, end, g) in enumerate(ROWS):
        ids = [pc for pc, l in enumerate(source) if l.split()[:2] in
               (["BIT_INVERT", f"b{g}"], ["BIT_STORE0", f"b{g}"])
               or l.startswith("HMR ") and l.split()[2] == f"b{g}"]
        assert len(ids) == 1 and ids[0] in unguarded and ids[0] < lo
        assert source[ids[0]] == f"BIT_INVERT b{g}"
        _, _, alt = reduced_increment(source, i)
        old = [f"BIT_INVERT b{g}"] + source[lo:end]
        new = [f"BIT_INVERT b{g}"] + source[lo:start] + alt
        used = {int(w[1:]) for l in old for w in l.split() if w.startswith("q")}
        free = sorted(used - {27, 34, 35})
        for outer in (0, 1):
            assert exact(old, free, outer) == exact(new, free, outer)
        delta = expected_cost(new)["CCX"] - expected_cost(old)["CCX"]
        assert delta == Fraction(1, 2)
        print(f"[{start},{end}) {len(free)} independent data bits, both b1408 values, +{delta}.")
    print("Five row windows remove q34, total +5/2 Toffoli-like/shot.")


if __name__ == "__main__":
    main()
