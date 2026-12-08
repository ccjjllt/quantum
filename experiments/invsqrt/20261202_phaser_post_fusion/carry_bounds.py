"""Lower bounds for the m653125 mask/counter interval with fixed rotation interfaces."""
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/invsqrt/20261202_tgate_carry"))
from semantics import run

SOURCE = ROOT / "artifacts/20261201_breakthrough/verify_joint_m653125/invsqrt_joint_m653125.kmx"
DIGEST = "d4da52f7c7c6828693a46a36a802ac061a919356c61fbcf62165a8ed171dab73"


def basis(columns):
    pivots = {}
    for column in columns:
        while column and column.bit_length() in pivots:
            column ^= pivots[column.bit_length()]
        if column:
            pivots[column.bit_length()] = column
    return pivots


def remainder(column, pivots):
    for k in sorted(pivots, reverse=True):
        if column & (1 << (k - 1)):
            column ^= pivots[k]
    return column


def interface_bounds():
    raw = SOURCE.read_bytes()
    assert sha256(raw).hexdigest() == DIGEST
    lines = raw.decode("ascii").splitlines()
    snapshots = {}

    def visit(pc, op, args, enabled, wires, bits):
        if pc in (10617, 10623, 10629, 10638, 10639, 10648, 10751, 10757, 10766, 10782):
            snapshots[pc] = wires.copy()

    rng = Random(231)
    xs = list(range(1, 1025))
    xs.extend(rng.randint(1, 3133452) for _ in range(4096))
    xs.extend(rng.randint(2**b, 2**(b + 1) - 1) for b in range(21) for _ in range(196))
    run(lines[:10783], xs, lambda coin, occurrence: rng.getrandbits(len(xs)), visit)
    one = (1 << len(xs)) - 1
    start = snapshots[10617]
    finish = snapshots[10782]
    x, j, r, s, t = (start[i] for i in (20, 28, 32, 33, 21))
    p = r & s
    k = p & j
    m = s ^ p ^ (p & t)
    n = m ^ (s & t) ^ s ^ r
    assert snapshots[10623][18] == m and snapshots[10751][18] == n
    assert finish[28] == j ^ p and finish[20] == x ^ k
    assert all(start[i] == finish[i] for i in range(36) if i not in (20, 28))
    assert not (x & j) and not (x & p)

    quadratic = [one, *start, *(a & b for a, b in combinations(start, 2))]
    quadratic_rank = len(basis(quadratic))
    assert (quadratic_rank, len(basis([*quadratic, m]))) == (595, 596)
    outputs = [one, *(finish[i] for i in range(36) if i not in (18, 19))]
    required = [*outputs, n, x, j]
    assert [len(basis(a)) for a in (outputs, [*outputs, n], required)] == [35, 36, 38]

    # These two actual accumulator forms survive the last AND of the first rotation pair.
    # A general rewrite that retains them therefore has a >=3 gap even before HMR.
    acc = [snapshots[10639][i] for i in (18, 19)]
    assert len(basis([*required, *acc])) == 40
    print(f"{len(xs)} legal input/tape rows ({len(set(xs))} distinct input integers)")
    print("first mask increases full entry-wire quadratic rank 595 -> 596")
    print("output, +second mask, +old q20/q28 ranks 35, 36, 38")
    print("including both pre-HMR accumulator forms gives rank 40")
    print("fixed-interface lower bound: 2 preparation + 3 post-first-pair mask/counter products")


    four_rotation_tensor(start, snapshots, len(xs))


def four_rotation_tensor(start, snapshots, lane_count):
    # Each rotation is affine in data at fixed class (q20,q28,q32,q33).
    # A class whose actual observations have affine rank six fixes all five
    # slopes uniquely, even when that class does not exhibit every data tuple.
    selectors = (20, 28, 32, 33)
    data = (21, 34, 26, 35, 14)
    observations = {}
    for lane in range(lane_count):
        key = tuple(start[i] >> lane & 1 for i in selectors)
        v = 1 | sum((start[i] >> lane & 1) << (j + 1) for j, i in enumerate(data))
        observations.setdefault(key, set()).add(v)

    matrices = set()
    full = 0
    for (x, j, r, s), rows in observations.items():
        p = r & s
        k = p & j
        e, f = x ^ k, j ^ p
        # Coefficients on (t, q34, q26, q35, q14). Selector-only offsets are free.
        slopes = ((j & p, x, 0, 0, 0),
                  ((1 ^ x ^ j) & p, j, x, 0, 0),
                  (f & (s ^ p), 0, 0, e, 0),
                  ((1 ^ e ^ f) & (s ^ p), 0, 0, f, e))
        constants = (1 ^ (j & (s ^ p)),
                     1 ^ ((1 ^ x ^ j) & (s ^ p)),
                     1 ^ (f & (r ^ p)),
                     1 ^ ((1 ^ e ^ f) & (r ^ p)))
        mask = (1 << lane_count) - 1
        for w, bit in zip(selectors, (x, j, r, s)):
            mask &= start[w] if bit else ~start[w]
        for (pc, wire), slope, constant in zip(
                ((10629, 19), (10638, 18), (10757, 19), (10766, 18)), slopes, constants):
            predicted = mask if constant else 0
            for bit, col in zip(slope, data):
                if bit:
                    predicted ^= start[col] & mask
            assert predicted == (snapshots[pc][wire] & mask)
        if len(basis(rows)) == 6:
            full += 1
            matrices.add(sum(z << (5*i + h) for i, row in enumerate(slopes) for h, z in enumerate(row)))

    assert full == 10 and 0 in matrices
    b = basis(matrices)
    assert len(b) == 6
    rank_one = [sum(d << (5*i) for i in range(4) if o >> i & 1)
                for d in range(1, 32) for o in range(1, 16)]
    classes = {}
    for matrix in rank_one:
        classes.setdefault(remainder(matrix, b), []).append(matrix)

    feasible = 0
    # Any <=8-term span above b has quotient dimension <=2. Such a quotient
    # is generated by at most two of its rank-one generators' classes.
    for i, c1 in enumerate(classes):
        for c2 in list(classes)[:i + 1]:
            quotient = {0, c1, c2, c1 ^ c2}
            ambient = basis(r for k in quotient for r in classes.get(k, []))
            feasible += all(not remainder(m, ambient) for m in matrices)
    assert not feasible
    print(f"{full} classes fix all slopes; slope-difference rank {len(b)}, "
          f"{len(rank_one)} rank-one matrices, {len(classes)} quotient classes, "
          f"{feasible} at-most-eight-product spans")


def neighboring_pairs():
    # Four rotations at 10596, 10609, 10629, 10638. The data coordinates are
    # q7,q11,q26,q34,M. This subproblem treats M as available and independent,
    # and uses the observed selector relation q20*q28=0.
    v, d, c, u, m = (1 << i for i in range(5))

    def coefficients(high, low):
        return high | (low << 5)

    targets = [
        coefficients(d ^ u, c ^ u), coefficients(v ^ c, d ^ c),
        coefficients(u, m), coefficients(m ^ c, m ^ u),
    ]
    target_basis = basis(targets)
    assert len(target_basis) == 4
    products = [coefficients(a if selector & 1 else 0, a if selector & 2 else 0)
                for a in range(1, 32) for selector in (1, 2, 3)]
    classes = {remainder(p, target_basis) for p in products}
    feasible = 0
    for representative in classes:
        ambient = basis([*targets, representative])
        span = basis(p for p in products if not remainder(p, ambient))
        feasible += all(not remainder(t, span) for t in targets)
    assert not feasible
    print(f"{len(products)} rank-one data products, {len(classes)} quotient classes, "
          f"{feasible} five-product spaces for the neighboring quartette")


if __name__ == "__main__":
    interface_bounds()
    neighboring_pairs()
