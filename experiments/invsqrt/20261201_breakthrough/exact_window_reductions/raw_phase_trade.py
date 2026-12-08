"""Emit five exact raw-CCX substitutions on c04bf1d0 and check each local instrument.

Run from the invsqrt worktree. The alternative spends 15 more general rotations.
"""
from argparse import ArgumentParser
from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path

import kickmix as km


BASE = Path("artifacts/20261201_breakthrough/exact_window_reductions")
SOURCE = BASE / "baseline_c04bf1d0.kmb"
SHA = "c04bf1d09ff7e51bede10680cdeef79e87781dfa5c179fa2bea34f28a4cafa87"
# Gate, rotation, HMR, two XOR forms for the omitted product at the HMR cut.
EDITS = [
    (10580, 10584, 10587, (28,), (3, 31)),
    (10610, 10614, 10616, (20,), (7, 31)),
    (10642, 10646, 10648, (20,), (26, 7)),
    (10814, 10819, 10822, (20,), (18, 35, 14)),
    (10855, 10860, 10862, (28, 20), (10, 2)),
]
UNIT = 1 << 127


def qubits(op):
    return [int(t[1:]) for t in op.split() if t.startswith("q")]


def ticks(token):
    value = Fraction(token) * UNIT
    assert value.denominator == 1
    return int(value)


def decimal_angle(k):
    with localcontext() as ctx:
        ctx.prec = 180
        return format(Decimal(k % (2 * UNIT)) / Decimal(UNIT), "f")


def rotate_parity(mask, k):
    qs = [i for i in range(36) if mask >> i & 1]
    assert qs
    pivot, *others = qs
    layer = [f"CX q{w} q{pivot}" for w in others]
    if mask >> 36:
        layer.append(f"X q{pivot}")
    return layer + [f"Z_POW q{pivot} {decimal_angle(k)}"] + layer[::-1]


def make_block(ops, edit):
    start, rotation, end, left, right = edit
    u, v, t = qubits(ops[start])
    rows = [1 << i for i in range(36)]
    for op in ops[start + 1:rotation]:
        w = qubits(op)
        if op.startswith("CX "):
            rows[w[1]] ^= rows[w[0]]
        else:
            assert op.startswith("X ")
            rows[w[0]] ^= 1 << 36
    [site] = qubits(ops[rotation])
    h = rows[site]
    assert h >> t & 1
    k = ticks(ops[rotation].split()[2])
    assert k % 2 == 0
    emit = []
    for mask, sign in ((h, 1), (h ^ (1 << u), 1), (h ^ (1 << v), 1),
                       (h ^ (1 << u) ^ (1 << v), -1)):
        emit.extend(rotate_parity(mask, sign * (k // 2)))
    emit += ops[start + 1:rotation] + ops[rotation + 1:end + 1]
    gate, _, bit = ops[end].split()
    assert gate == "HMR"
    emit += [f"CZ q{a} q{b} if {bit}" for a in left for b in right]
    return emit


def simulate(block, q, coin):
    phase = 0
    for op in block:
        w = qubits(op)
        g = op.split()[0]
        if g == "CX":
            q[w[1]] ^= q[w[0]]
        elif g == "X":
            q[w[0]] ^= 1
        elif g == "CCX":
            q[w[2]] ^= q[w[0]] * q[w[1]]
        elif g == "Z_POW":
            phase += q[w[0]] * ticks(op.split()[2])
        elif g == "HMR":
            phase += coin * q[w[0]] * UNIT
            q[w[0]] = 0
        elif g == "CZ":
            assert " if " in op
            phase += coin * q[w[0]] * q[w[1]] * UNIT
        else:
            raise ValueError(op)
    return q, phase % (2 * UNIT)



def guarded_ccz(wires, guard):
    body = []
    for size in range(1, 4):
        for term in combinations(wires, size):
            k = (UNIT // 4) * (1 if size % 2 else -1)
            mask = sum(1 << w for w in term)
            body.extend(rotate_parity(mask, k))
    return [f"PUSH_CONDITION if {guard}", *body, "POP_CONDITION"]


def phase_t_edits(ops):
    edits = {}
    for j in (10759, 11503):
        wires = qubits(ops[j])
        edits[j] = (j + 1, guarded_ccz(wires, ops[j].split()[-1]))
    for j in range(35369, 35458, 11):
        a, b, scratch = qubits(ops[j])
        parent, tmp = qubits(ops[j + 1])
        assert scratch == tmp == 35 and ops[j + 2].startswith("HMR q35 ")
        guard = ops[j].split()[-1]
        assert ops[j + 3:j + 6] == [f"PUSH_CONDITION if {guard}",
            f"CZ q{a} q{b} if {ops[j + 2].split()[-1]}", "POP_CONDITION"]
        # Surrounding X gates already complement both data controls.
        edits[j] = (j + 6, guarded_ccz([a, b, parent], guard) + [ops[j + 2]])
    return edits


def check_phase_t():
    lines = guarded_ccz([0, 1, 2], "b0")[1:-1]
    for a, b, p, guard, coin in product(range(2), repeat=5):
        q = [a, b, p] + [0] * 33
        state, phase = simulate(lines if guard else [], q[:], coin)
        scratch = guard * a * b
        old = (scratch * p + coin * scratch + coin * guard * a * b) * UNIT
        assert state == q and phase == old % (2 * UNIT)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true")
    parser.add_argument("--variant", choices=("phase", "t-only", "combined"), default="phase")
    args = parser.parse_args()
    assert sha256(SOURCE.read_bytes()).hexdigest() == SHA
    whole = str(km.Circuit.from_file(SOURCE)).splitlines()
    headers = [s for s in whole if "REGISTER" in s]
    ops = [s for s in whole if s and s not in headers]
    assert len(ops) == 35471
    replacements = {}
    if args.variant in ("t-only", "combined"):
        check_phase_t()
        replacements.update(phase_t_edits(ops))
    for edit in reversed(EDITS if args.variant != "t-only" else []):
        lo, _, hi, _, _ = edit
        old = ops[lo:hi + 1]
        new = make_block(ops, edit)
        # Check the actual native decimal parser on every synthesized angle.
        assert str(km.Circuit("\n".join(new))).splitlines() == [
            str(km.Circuit(x)).strip() for x in new
        ]
        parsed_new = str(km.Circuit("\n".join(new))).splitlines()
        used = sorted({w for op in old + new for w in qubits(op)})
        for values in product(range(2), repeat=len(used)):
            q = [0] * 36
            for w, val in zip(used, values):
                q[w] = val
            for coin in (0, 1):
                assert simulate(old, q[:], coin) == simulate(parsed_new, q[:], coin)
        print(f"{lo}..{hi}: {2 ** (len(used) + 1)} input/transcript pairs")
        replacements[lo] = (hi + 1, new)
    changed = list(ops)
    for lo, (hi, new) in sorted(replacements.items(), reverse=True):
        changed[lo:hi] = new
    counts = Counter(x.split()[0] for x in changed)
    counts.subtract(x.split()[0] for x in ops)
    print(dict(sorted((g, n) for g, n in counts.items() if n)))
    assert counts["HMR"] == 0
    if args.variant == "phase":
        assert counts["CCX"] == -5 and counts["Z_POW"] == 15
    circ = km.Circuit("\n".join(headers + changed))
    assert circ.num_qubits == 36
    assert [s for s in changed if s.startswith("HMR ")] == [s for s in ops if s.startswith("HMR ")]
    assert km.Circuit("\n".join(headers + ops)) == km.Circuit.from_file(SOURCE)
    a, b = km.Circuit.from_file(SOURCE).operation_statistics(), circ.operation_statistics()
    print("before", a, "after", b)
    if args.emit:
        target = BASE / {"phase": "raw_minus5_rotation_trade.kmb", "t-only": "raw_minus5p5_t_trade.kmb", "combined": "raw_minus10p5_combined.kmb"}[args.variant]
        circ.to_file(target)
        assert km.Circuit.from_file(target) == circ
        print(target, sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
