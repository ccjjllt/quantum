"""Witnesses for ripple scheduling and low-T phase repairs in late InvDiv1.

Run with Python 3.12 and -B. All candidate phase columns stay in memory.
"""
from itertools import combinations
from pathlib import Path
import sys

from boundaries import pinned, samples
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "20261202_exact_followup"))
from post_suffix import SignSpace
from semantics import expected_cost, run

# Half-open physical intervals. Node counts include the nonlinear incoming
# carry. Each row ends in a separate high-bit CCX.
ROWS = [
    (29649, 29763, 6, 5),
    (29777, 29978, 7, 5),
    (29978, 30211, 8, 5),
    (30211, 30484, 9, 5),
    (30484, 30796, 10, 5),
    (30796, 31148, 11, 5),
    (31185, 31439, 9, 5),
    (31527, 31728, 9, 8),
]


def ripple(lines):
    total = 0
    for lo, hi, nodes, slots in ROWS:
        cost = expected_cost(lines[lo:hi])["CCX"]
        lower = nodes + (nodes - slots) / 2 + 1
        assert cost == lower, (lo, hi, cost, lower)
        total += cost
    print("Conditional CCX tally verified over eight rows:", total)


def cross_time_bound(lines):
    """Superset of all signs implementable by 0--3 T plus diagonal Cliffords.

    L spans every available affine wire value at any cut after the HMR through
    the end of its row and the entire next row. The sign exponent of every
    such payment lies in span {u*v: u,v in L}; use all legal parity taps.
    """
    xs = samples(2300)
    one = (1 << len(xs)) - 1
    goals, after = {}, {}
    def visit(i, op, args, on, q, bits):
        if 29649 <= i <= 31990:
            # Every cut is inexpensive here; retain exact quantum bitplanes.
            after[i] = tuple(q)
            if op == "HMR" and (1601 <= args[1] <= 1617 or args[1] == 1945):
                goals[i] = (args[1], q[args[0]])
    run(lines[:31991], xs, lambda h, k: 0, visit)
    assert len(goals) == 18
    for start, (label, target) in goals.items():
        idx = next(k for k, (a,b,_,_) in enumerate(ROWS) if a <= start < b)
        ends = [ROWS[idx][1]]
        ends.append(ROWS[idx+1][1] if idx+1 < len(ROWS) else 31990)
        dims = []
        for end in ends:
            lin = SignSpace()
            lin.reduce(one, True)
            observed = set()
            for cut in range(start+1,end+1):
                for value in after[cut]:
                    if value not in observed:
                        observed.add(value)
                        lin.reduce(value, True)
            basis = list(lin.pivots.values())
            signs = SignSpace()
            for j, u in enumerate(basis):
                for v in basis[:j+1]:
                    signs.reduce(u & v, True)
            dims.append((end, len(basis), len(signs.pivots),
                         bool(signs.reduce(target))))
        print("b",label,"(exclusive boundary, affine rank, product rank, nonmember)",dims,flush=True)


def edits(lines):
    """No cost-changing edit is certified by these two restricted models."""
    ripple(lines)
    return []


if __name__ == "__main__":
    rows = pinned()
    ripple(rows)
    cross_time_bound(rows)

def through_divider(lines):
    """Rule out three T gates per sign through divider exit, at PC 32987."""
    xs = samples(2500)
    one = (1 << len(xs)) - 1
    moments, goals = {}, {}
    new_span = False
    def visit(i, op, args, on, q, bits):
        nonlocal new_span
        if i >= 29649:
            if new_span or i == 32987:
                moments[i] = tuple(q)
            if op == "HMR" and (1601 <= args[1] <= 1617 or args[1] == 1945):
                goals[i+1] = (args[1], q[args[0]])
        new_span = bool(on) and op in {"CCX", "CSWAP", "HMR"}
    run(lines[:32988], xs, lambda *_: 0, visit)
    assert len(goals) == 18
    observed, wires = set(), []
    linear, quadratic = SignSpace(), SignSpace()
    for cut in sorted(moments, reverse=True):
        for v in (one, *moments[cut]):
            if v in observed:
                continue
            observed.add(v)
            if linear.reduce(v):
                linear.reduce(v, True)
                wires.append(v)
                for w in wires:
                    quadratic.reduce(w & v, True)
        if cut in goals:
            bit, target = goals[cut]
            assert quadratic.reduce(target), (bit, cut)
            print("through PC32987",bit,len(wires),len(quadratic.pivots),flush=True)
    print("Distinct legal witness inputs", len(xs))


if __name__ == "__main__":
    through_divider(pinned())

def multi_gate_debts(lines):
    """Unlimited eighth-turn parities through the next adder, on a superset.

    A parity over independent linear columns expands modulo 8 into T on
    singletons, S on pairs, and signs on triples. A pure sign has vanishing
    mod-2 exponent, so each singleton T coefficient in this basis is even.
    Eliminate the remaining S/pair coefficients with their integer carries.
    """
    from post_suffix import DiagonalCliffords
    xs = samples(3000)
    one = (1 << len(xs)) - 1
    goals, moments = {}, {}
    new_span = False
    expensive = {1604, 1606, 1609, 1610, 1612, 1613, 1615}
    def visit(i, op, args, on, q, bits):
        nonlocal new_span
        if 29649 <= i <= 31990:
            if new_span or i in {b for _,b,_,_ in ROWS}:
                moments[i] = tuple(q)
            if op == "HMR" and args[1] in expensive:
                goals[i+1] = (args[1], q[args[0]])
        new_span = bool(on) and op in {"CCX", "CSWAP", "HMR"}
    run(lines[:31991], xs, lambda *_: 0, visit)
    assert len(goals) == len(expensive)
    for index, (lo, hi, _, _) in enumerate(ROWS):
        selected = [cut for cut in goals if lo < cut <= hi]
        if not selected:
            continue
        end = ROWS[index+1][1]
        seen, basis = set(), []
        linear, phases = SignSpace(), DiagonalCliffords()
        for cut in sorted((p for p in moments if min(selected) <= p <= end), reverse=True):
            for v in (one, *moments[cut]):
                if v in seen:
                    continue
                seen.add(v)
                if not linear.reduce(v):
                    continue
                linear.reduce(v, True)
                basis.append(v)
                for k, u in enumerate(basis):
                    pair = u & v
                    phases.add_s(pair)
                    for w in basis[:k+1]:
                        phases.signs.reduce(pair & w, True)
            if cut in selected:
                bit, target = goals[cut]
                print("unlimited T through",end,"bit",bit,"basis",len(basis),
                      "sign rank",len(phases.signs.pivots),"nonmember",
                      bool(phases.signs.reduce(target)),flush=True)
                assert phases.signs.reduce(target), (cut, end)


if __name__ == "__main__":
    multi_gate_debts(pinned())
