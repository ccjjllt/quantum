"""Two-clean-carry rewrites of 18 inverse-divider rows in m615625.

Run from any directory with Python 3.12 and -B. The script builds row KMX
in memory and never invokes the official verifier. All PC intervals are
zero-based physical lines of the pinned m615625 parent.
"""
import sys
from fractions import Fraction
from hashlib import sha256
from itertools import product
from pathlib import Path

WORKTREE = Path(__file__).resolve().parents[3]
EXPERIMENTS = WORKTREE / "experiments/invsqrt"
sys.path[:0] = [str(EXPERIMENTS / name) for name in
                ("20261201_breakthrough", "20261202_divider_rows", "20261202_tgate_carry")]
import build_s4_adders_12133_20559 as carry
import divider_rows as proof
from semantics import expected_cost

SOURCE = WORKTREE / "artifacts/20261201_breakthrough/verify_joint_m615625/invsqrt_joint_m615625.kmx"
SHA = "9fb854f82cf5ac48fa6c10a2db549952501b414092e26446eff9779ca005c07d"
RING = [24, 29, 25, 31, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 26, 23, 30]
SPANS = [(12209, 12304), (12337, 12454), (12493, 12647), (12693, 12899),
         (12951, 13443)] + [(13501 + 587*k, 14027 + 587*k) for k in range(12)]


BOUNDARY = (20545, 21071)


def row_parameters(row):
    if row < 3:
        n = row + 4
        addends = [None, *range(23-n, 22)]
        words = [None, *RING[:n+1]]
        guards = [None, *range([460, 456, 451][row], [463, 460, 456][row])]
        return addends, words, guards, None
    if row == 3:
        return list(range(16, 22)), RING[:8], list(range(445, 451)), 4
    if row == 4:
        return list(range(15, 22)), RING[:9], list(range(438, 445)), 5
    k = row-5
    return list(range(15, 22)), RING[k+1:k+10], list(range(431-7*k, 438-7*k)), RING[k]


def guard_ops(ops, guard):
    return [f"{op} if {guard}" for op in ops] if guard else ops


def two_slot_row(row, source):
    lo, _ = SPANS[row] if row < len(SPANS) else BOUNDARY
    addends, words, guards, incoming = row_parameters(row)
    a = [None if x is None else f"q{x}" for x in addends]
    b = [None if x is None else f"q{x}" for x in words]
    labels = [None if x is None else f"b{x}" for x in guards]
    cin = f"q{incoming}" if incoming is not None else None
    scratch0, scratch1 = "q22", "q34"
    bits = carry.BitAlloc(3000 + 16*row)
    # In the first three rows the first carry is a special product with all
    # its input wires restored. This complete source prefix toggles scratch0.
    special = []
    if row < 3:
        old = ("q22", "q34", "q34")[row]
        special = [line.replace(old, scratch0) for line in source[lo:lo+(10 if row == 0 else 8)]]

    def forward(j, incoming_wire, out):
        if j == 0 and special:
            return special.copy()
        extra = "b291" if (row, j) in {(0, 3), (1, 2)} else None
        return carry.fwd_std(a[j], b[j], incoming_wire, out, extra, labels[j], j == 0 and row >= 5)

    def recompute(j, incoming_wire, out, guard):
        if j == 0 and special:
            return guard_ops(special, guard)
        return carry.recomp_std(a[j], b[j], incoming_wire, out, guard, j == 0 and row >= 5)

    def clear(j, incoming_wire, out, guard=None):
        if j == 0 and special:
            # Reverse the ordinary compute with a measurement-based AND erase.
            undo = list(reversed(special))
            p = next(i for i, line in enumerate(undo) if line.startswith("CCX "))
            _, x, y, target = undo[p].split()
            h = bits.alloc()
            undo[p:p+1] = [f"HMR {target} {h}", f"CZ {x} {y} if {h}"]
            return [f"PUSH_CONDITION if {guard}", *undo, "POP_CONDITION"] if guard else undo
        return carry.uncomp_std(a[j], b[j], incoming_wire, out, bits, guard, j == 0 and row >= 5)

    # Hold the first four carries successively in the two slots. Discard their
    # two unpaid phases with outcomes u and v. The top suffix runs while c3
    # is live. Its reversible majority sweep borrows and restores the addends.
    s, t = scratch0, scratch1
    u, v, union = (bits.alloc() for _ in range(3))
    ops = (forward(0, cin, s) + forward(1, s, t) + clear(0, cin, s)
           + forward(2, t, s) + [f"HMR {t} {u}"] + forward(3, s, t))
    previous = t
    unwind = []
    for j in range(4, len(a)):
        ops += [f"CX {a[j]} {b[j]}", f"CX {a[j]} {previous}",
                f"CCX {b[j]} {previous} {a[j]}", f"Z {a[j]} if {labels[j]}"]
        unwind[:0] = [f"CCX {b[j]} {previous} {a[j]}", f"CX {a[j]} {previous}",
                      f"CX {previous} {b[j]}"]
        previous = a[j]
    ops += carry.msb_step(previous, b[-2], b[-1]) + unwind + clear(3, s, t) + [f"HMR {s} {v}"]
    # u OR v equals u XOR v XOR (u AND v). One recompute is shared.
    ops += [f"BIT_INVERT {union} if {u}", f"BIT_INVERT {union} if {v}",
            f"PUSH_CONDITION if {u}", f"BIT_INVERT {union} if {v}", "POP_CONDITION"]
    ops += (recompute(0, cin, s, union) + carry.phase_std(a[1], b[1], s, u)
            + recompute(1, s, t, v) + carry.phase_std(a[2], b[2], t, v)
            + clear(1, s, t, v) + clear(0, cin, s, union))
    return ops


def exhaustive(body, free_wires):
    one, planes = proof.basis(len(free_wires))
    initial = [0]*36
    for wire, plane in zip(free_wires, planes):
        initial[wire] = plane
    # Expand the original b602 CCZ only in the mathematical evaluator. The
    # evaluator's private zero bit never appears in either emitted row.
    for_proof = []
    for line in body:
        if line.startswith("CCZ "):
            first, _, guard = line.partition(" if ")
            _, a, b, c = first.split()
            for_proof.extend([f"CCX {a} {b} q35", f"CZ q35 {c}" + (f" if {guard}" if guard else ""),
                              f"CCX {a} {b} q35"])
        else:
            for_proof.append(line)
    ops, selectors = proof.plan(for_proof, 0)
    coins = [j for j in range(selectors.bit_length()) if selectors >> j & 1]
    reference = None
    for values in product((0, 1), repeat=len(coins)):
        tape = sum(value << j for value, j in zip(values, coins))
        wires, phase, rotations, _ = proof.evaluate_row(ops, initial.copy(), one, selectors, tape)
        assert not any(rotations)
        result = wires, {term: p for term, p in phase.items() if p}
        if reference is None:
            reference = result
        assert result == reference
    return reference, 1 << len(coins)


def main():
    raw = SOURCE.read_bytes()
    assert sha256(raw).hexdigest() == SHA
    source = raw.decode("ascii").splitlines()
    all_tokens = {w for line in source for w in line.split() if w.startswith("b")}
    # Follow unconditional SWAPs backwards to the last reset of each slot.
    # For subsequent rows the three slots are untouched throughout each gap.
    depth = 0
    stack_depth = []
    for line in source:
        stack_depth.append(depth)
        depth += int(line.startswith("PUSH_CONDITION")) - int(line == "POP_CONDITION")
    for index in (22, 27, 34):
        wire = f"q{index}"
        for pc in reversed(range(SPANS[0][0])):
            gate, *operands = source[pc].partition(" if ")[0].split()
            if gate == "SWAP" and wire in operands:
                assert stack_depth[pc] == 0 and " if " not in source[pc]
                wire = next(w for w in operands if w != wire)
            elif gate == "HMR" and operands[0] == wire:
                assert stack_depth[pc] == 0 and " if " not in source[pc]
                break
            else:
                assert not (gate in {"X", "CX", "CCX"} and operands[-1] == wire)
                assert not (gate == "CSWAP" and wire in operands[-2:])
        else:
            raise ValueError(f"Missing reset for q{index}")
    covered = [*SPANS, BOUNDARY]
    for (_, previous), (following, _) in zip(covered, covered[1:]):
        assert all(not {"q22", "q27", "q34"}.intersection(l.split()) for l in source[previous:following])
    totals = [Fraction(0), Fraction(0)]
    for row, (start, end) in enumerate(covered):
        a = source[start:end]
        b = two_slot_row(row, source)
        source_wires = {int(w[1:]) for line in a for w in line.split() if w.startswith("q")}
        target_wires = {int(w[1:]) for line in b for w in line.split() if w.startswith("q")}
        assert not {27, 35}.intersection(target_wires) and target_wires <= source_wires
        locals_old = {l.split()[2] if l.startswith("HMR ") else l.split()[1]
                      for l in a if l.startswith(("BIT_INVERT ", "HMR "))}
        outside = {w for l in source[:start] + source[end:] for w in l.split() if w.startswith("b")}
        assert not locals_old.intersection(outside)
        new_bits = {w for l in b for w in l.split() if w.startswith("b") and int(w[1:]) >= 3000}
        assert not new_bits.intersection(all_tokens)
        # q35 and the other untouched wires are arbitrary spectators. The
        # original row's three carry slots q22, q27 and q34 are clean at entry.
        free = sorted(source_wires - {22, 27, 34})
        old, old_schedules = exhaustive(a, free)
        new, new_schedules = exhaustive(b, free)
        assert old == new
        assert all(old[0][j] == 0 for j in (22, 27, 34))
        costs = [expected_cost(ops)["CCX"] for ops in (a, b)]
        for j, value in enumerate(costs):
            totals[j] += value
        print(f"{row:2} [{start},{end}) {len(free)} input bits; schedules {old_schedules}/{new_schedules}; "
              f"{costs[0]} -> {costs[1]} Toffoli-like/shot")
        if row == 16:
            print(f"17 rows before q35 reuse: {totals[0]} -> {totals[1]}; increase {totals[1]-totals[0]}.")
    print(f"With the boundary row: {totals[0]} -> {totals[1]}; increase {totals[1]-totals[0]}.")


if __name__ == "__main__":
    main()
