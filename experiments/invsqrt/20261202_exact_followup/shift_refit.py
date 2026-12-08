"""Refit all 130 direct-input coefficients near the archived inverse near miss."""
from itertools import combinations
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "20261202_norm_phaser"))
from normalizers import OUTPUT, PARTIAL, remainder


def selector_words(gates):
    return [sum(((mask >> e) & 1) << i for i, (mask, _) in enumerate(gates))
            for e in range(11)]


def input_columns(e, p):
    return [remainder(1 << (e+j), p) for j in range(min(10, 11-e))]


def solve(columns, target):
    """Return one representation of target and a basis for homogeneous solutions."""
    table = {}
    kernel = []
    for i, value in enumerate(columns):
        rep = 1 << i
        while value:
            k = value.bit_length()
            if k not in table:
                table[k] = value, rep
                break
            pivot, coeff = table[k]
            value ^= pivot
            rep ^= coeff
        if not value:
            kernel.append(rep)
    rep = 0
    while target:
        k = target.bit_length()
        if k not in table:
            return None
        pivot, coeff = table[k]
        target ^= pivot
        rep ^= coeff
    return rep, kernel


def directions(gates, outputs):
    return [sum(((o >> (10+i)) & 1) << b for b, o in enumerate(outputs))
            for i in range(len(gates))]


def sensitivity(gates, outputs, word):
    effect = directions(gates, outputs)
    for i in reversed(range(len(gates))):
        if word >> i & 1:
            for j in range(i):
                if gates[i][1] >> (10+j) & 1:
                    effect[j] ^= effect[i]
        else:
            effect[i] = 0
    return effect


def direct_fit(gates, outputs):
    """All e != 4 constraints at once. Class 0 fixes the bypass to identity."""
    words = selector_words(gates)
    assert words[0] == 0
    columns = [0] * 130
    target = 0
    for e in range(1, 11):
        if e == 4:
            continue
        xs = input_columns(e, 0x58d)
        shift = 10 * len(xs)
        forms = [sum(((x >> i) & 1) << (10*j) for j, x in enumerate(xs))
                 for i in range(10)]
        response = [v * m for v in sensitivity(gates, outputs, words[e])
                    for m in forms]
        columns = [(u << shift) ^ v for u, v in zip(columns, response)]
        target = (target << shift) ^ sum((x ^ (1 << j)) << (10*j)
                                         for j, x in enumerate(xs))
    return solve(columns, target)


def word_outputs(gates, outputs, direct, e, identity=False, p=0x58d):
    """Each of the 2^r words mapped to its output on every legal basis column."""
    xs = input_columns(e, p)
    wires = []
    for i in range(len(gates)):
        row = (direct >> (10*i)) & 1023
        wires.append(sum(((x & row).bit_count() & 1) << j for j, x in enumerate(xs)))
    later = [[j for j in range(i+1, len(gates)) if gates[j][1] >> (10+i) & 1]
             for i in range(len(gates))]
    output = directions(gates, outputs)
    spread = [sum(((v >> j) & 1) << (10*j) for j in range(len(xs)))
              for v in range(1 << len(xs))]
    result = [0] * (1 << len(gates))

    def visit(i, word, y):
        if i == len(gates):
            result[word] = y
            return
        v = wires[i]
        visit(i+1, word, y)
        for j in later[i]:
            wires[j] ^= v
        visit(i+1, word | (1 << i), y ^ (spread[v] * output[i]))
        for j in later[i]:
            wires[j] ^= v

    offset = sum(x << (10*j) for j, x in enumerate(xs)) if identity else 0
    visit(0, 0, offset)
    return result


def allowed_words(gates, outputs, target):
    solution = direct_fit(gates, outputs)
    if solution is None:
        return None
    particular, kernel = solution
    values = word_outputs(gates, outputs, particular, 4, True)
    gains = [word_outputs(gates, outputs, z, 4) for z in kernel]
    return [word for word, v in enumerate(values)
            if solve([q[word] for q in gains], target ^ v) is not None]


def variants(kind):
    if kind == "feedback row":
        for i in range(1, 13):
            for z in range(1, 1 << i):
                gates = list(PARTIAL)
                mask, operand = gates[i]
                gates[i] = mask, operand ^ (z << 10)
                yield gates, OUTPUT
    elif kind == "two feedback edges":
        for edges in combinations(combinations(range(13), 2), 2):
            gates = list(PARTIAL)
            for i, j in edges:
                mask, operand = gates[j]
                gates[j] = mask, operand ^ (1 << (10+i))
            yield gates, OUTPUT
    elif kind == "direct output direction":
        for i in range(13):
            for z in range(1, 1024):
                outputs = [o ^ (((z >> b) & 1) << (10+i))
                           for b, o in enumerate(OUTPUT)]
                yield PARTIAL, outputs


def audit():
    good = sum((1 << j) << (10*j) for j in range(7))
    near = good ^ (0x77 << 20) ^ (0x77 << 40)
    assert selector_words(PARTIAL)[4] in allowed_words(PARTIAL, OUTPUT, near)
    assert allowed_words(PARTIAL, OUTPUT, good) == []
    for kind, expected in [("feedback row", (8178, 6, 0)),
                           ("two feedback edges", (3003, 10, 0)),
                           ("direct output direction", (13299, 1, 0))]:
        total = previous = full = 0
        for gates, outputs in variants(kind):
            choices = allowed_words(gates, outputs, good)
            total += 1
            previous += choices is not None
            full += bool(choices)
        assert (total, previous, full) == expected
        print(kind, total, previous, full)


if __name__ == "__main__":
    audit()
