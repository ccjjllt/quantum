"""Multirow phase and product retention checks on the pinned m653125 circuit."""
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/invsqrt/20261202_tgate_carry"))
from semantics import expected_cost, parse, run

SOURCE = ROOT / "artifacts/20261201_breakthrough/verify_joint_m653125/invsqrt_joint_m653125.kmx"
PIN = "d4da52f7c7c6828693a46a36a802ac061a919356c61fbcf62165a8ed171dab73"
ROWS = [(12209, 12304), (12337, 12454), (12493, 12647), (12693, 12899), (12951, 13443)]
ROWS += [(13501 + 587*k, 14027 + 587*k) for k in range(12)] + [(20545, 21071)]
DATA = {"X", "CX", "CCX", "SWAP", "CSWAP"}


def patch(source):
    """All attempted changes in this study are unscored. Retain the pinned KMX."""
    assert sha256(source).hexdigest() == PIN
    return source


def reduce_column(column, pivots):
    while column and column.bit_length() in pivots:
        column ^= pivots[column.bit_length()]
    return column


def extend(pivots, columns):
    for column in columns:
        residue = reduce_column(column, pivots)
        if residue:
            pivots[residue.bit_length()] = residue


def snapshots(lines, xs, coins):
    samples, measures = {}, {}
    cut_pcs = {v for pair in ROWS for v in pair}
    for start, end in ROWS:
        for pc in range(start, end):
            if lines[pc].startswith("CCX ") and " if " not in lines[pc]:
                cut_pcs.update((pc, pc+1))
    candidates = set()
    for start, end in ROWS:
        for pc in range(start, end-1):
            following = lines[pc+1]
            conditional = " if " in following and not following.startswith("CZ ")
            if lines[pc].startswith("HMR ") and (conditional or following.startswith("BIT_INVERT ")):
                candidates.add(pc)
    one = (1 << len(xs))-1

    def collect(pc, op, a, enabled, q, bits):
        if pc in cut_pcs:
            samples[pc] = tuple(q)
        if pc in candidates and enabled == one and q[a[0]]:
            measures[pc] = (a[1], q[a[0]])
    run(lines[:ROWS[-1][1]+1], xs, coins, collect)
    return samples, measures


def delayed_signs(lines, xs):
    one = (1 << len(xs)) - 1
    samples, measures = snapshots(lines, xs, lambda h, i: 0)
    totals = []
    for j, (start, end) in enumerate(ROWS[:-1]):
        positions = [pc for pc in sorted(samples) if end <= pc <= ROWS[min(j+3, len(ROWS)-1)][1]]
        pivots, seen = {}, set()
        for pc in positions:
            q = samples[pc]
            columns = set((one, *q))
            columns.update(a & b for a, b in combinations(q, 2))
            extend(pivots, columns - seen)
            seen.update(columns)
        targets = [(p, h, f) for p, (h, f) in measures.items() if start <= p < end]
        for p, h, f in targets:
            active, measured = snapshots(lines, xs, lambda bit, i: one if bit == h else 0)
            assert measured[p] == (h, f)
            assert all(active[t] == samples[t] for t in positions)
            assert reduce_column(f, pivots), (p, h)
        totals.append((len(targets), len(pivots)))
    print("Delayed independent carry signs rejected per row (count, pooled rank):", totals)
    print("Checked", sum(n for n, _ in totals), "private coefficients on", len(xs), "legal input witnesses.")


def relative_carry():
    # k = c XOR uv. Data updates y' = y XOR k. The extra sign is the
    # carry-out of a top column with additional input a, final sum y'^a.
    for a in range(2):
        for y in range(2):
            for c in range(2):
                for u in range(2):
                    for v in range(2):
                        p = u*v
                        k = c ^ p
                        yp = y ^ a ^ k
                        overflow = (y+a+k)//2
                        # i^k via i^c i^(uv) (-1)^(c*uv). The cubic sign
                        # uses c times a known target difference across CCX.
                        phase = (2*(y+a-yp+c) + u+v-(u^v) + 4*c*p) % 8
                        assert phase == 4*overflow


def b1180(lines):
    cuts = ((21331, 21597, 22127), (22393, 22607, 22862),
            (23022, 23160, 23361), (23445, 23538, 23663))
    costs = []
    for a, b, e in cuts:
        parts = []
        for lo, hi in [(a, b), (b, e)]:
            prefix = [s if i >= lo or not s.startswith(("CCX ", "CCZ ", "CSWAP ", "Z_POW "))
                      else "X q0" for i, s in enumerate(lines[:hi])]
            parts.append(expected_cost(prefix)["CCX"])
        costs.append(tuple(parts))
    assert costs == [(Fraction(17, 4), Fraction(37, 8)), (Fraction(7, 2), Fraction(15, 4)),
                     (Fraction(11, 4), Fraction(3)), (Fraction(2), Fraction(9, 4))]
    print("Four b1180 row charges, complementary short and long contributions:", costs)


def repeated_product(lines):
    lo, hi = 29131, 29535
    assert lines[lo] == "CCX q22 q19 q24" and lines[hi] == "CCX q19 q22 q23"
    ops = [parse(s) for s in lines[lo:hi]]
    all_wires = sorted({w for op,a,b in ops if op in DATA for w in a})
    # Include all wires, including those clean on actual inputs.
    free = all_wires
    n = 1 << len(free)
    one = (1 << n) - 1
    entry = [0]*36
    for j, wire in enumerate(free):
        stride = 1 << j
        entry[wire] = ((1 << stride)-1) << stride
        span = stride*2
        while span < n:
            entry[wire] |= entry[wire] << span
            span *= 2
    hmr = {a[1] for op, a, b in ops if op == "HMR"}
    control_reads = {b for op, a, b in ops if op in DATA | {"HMR", "BIT_INVERT", "BIT_STORE0", "PUSH_CONDITION"} and b is not None}
    selectors = sorted(hmr & control_reads)
    assert selectors == [1929, 1930, 1934, 2140, 2143] and control_reads - set(selectors) == {2142}
    assert next(s for s in lines[lo:hi] if "b2142" in s) == "BIT_STORE0 b2142"
    old = entry[19] & entry[22]
    for assignment in range(1 << len(selectors)):
        tape = {h: (assignment >> j) & 1 for j, h in enumerate(selectors)}
        q = entry.copy()
        bits = defaultdict(int)
        stack = [True]
        for op, a, b in ops:
            enabled = stack[-1] and (b is None or bits[b])
            if op == "PUSH_CONDITION":
                stack.append(enabled)
            elif op == "POP_CONDITION":
                stack.pop()
            elif not enabled:
                continue
            elif op == "BIT_INVERT":
                bits[a[0]] ^= 1
            elif op == "BIT_STORE0":
                bits[a[0]] = 0
            elif op == "HMR":
                q[a[0]] = 0
                bits[a[1]] = tape.get(a[1], 0)
            elif op == "X":
                q[a[0]] ^= one
            elif op == "CX":
                q[a[1]] ^= q[a[0]]
            elif op == "CCX":
                q[a[2]] ^= q[a[0]] & q[a[1]]
            elif op == "SWAP":
                u,v = a
                q[u],q[v] = q[v],q[u]
            else:
                assert op in ("Z", "CZ", "CCZ", "NEG", "Z_POW")
        assert stack == [True]
        assert (q[19] & q[22]) == old, assignment
    print("Identical products at", lo, hi, "on", n, "local bit assignments and 32 independent schedules.")


def retention(lines, xs):
    one = (1 << len(xs))-1
    saved, ranks = [], {}
    def observe(pc, op, a, enabled, q, bits):
        if pc == 29131:
            saved.append(q[22] & q[19])
        if pc in (29209, 29237, 29253, 29272, 29283, 29296):
            pivots = {}
            extend(pivots, (one, *q))
            before = len(pivots)
            extend(pivots, saved)
            ranks[pc] = (before, len(pivots))
    run(lines[:29297], xs, lambda h, i: 0, observe)
    assert len(ranks) == 6 and set(ranks.values()) == {(37, 38)}
    print("Fixed-schedule cached-product affine ranks:", ranks)


if __name__ == "__main__":
    raw = SOURCE.read_bytes()
    lines = patch(raw).decode("ascii").splitlines()
    rng = Random(910)
    xs = list(range(1,640)) + [rng.randint(4**j, min(3133452, 4**(j+1)-1)) for j in range(11) for _ in range(830)]
    relative_carry()
    b1180(lines)
    repeated_product(lines)
    retention(lines, xs)
    delayed_signs(lines, xs)
