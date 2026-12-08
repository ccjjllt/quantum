"""Exact postPhaser data-product bound in the incumbent truth-function span.

Run from the invsqrt worktree with Python 3.12 -B. Every calculation is
in memory. The parent KMX is opened read-only. PCs are zero-based.
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/invsqrt/20261202_exact_followup"))
from postphaser import DATA, IN, OUT, MAX_X, initial_column, insert, local, pack_rows, parse, prefix, split_rows
from forward import parities, step

PARENT = ROOT / "artifacts/20261201_breakthrough/verify_joint_m653125/invsqrt_joint_m653125.kmx"
DIGEST = "d4da52f7c7c6828693a46a36a802ac061a919356c61fbcf62165a8ed171dab73"


def independent(columns):
    table = {}
    return [c for c in columns if insert(table, c, 0) is None]


def intersection(source, ambient):
    """Return a basis of source ∩ ambient, for an independent source."""
    table = {}
    result = []
    for c in ambient:
        insert(table, c, 0)
    for c in source:
        combination = insert(table, c, c)
        if combination is not None:
            result.append(combination)
    return result


def echelon(columns):
    table = {}
    for c in columns:
        insert(table, c, 0)
    return [(k, v) for k, (v, _) in sorted(table.items(), reverse=True)]


def remainder(value, pivots):
    for k, pivot in pivots:
        if value >> (k - 1) & 1:
            value ^= pivot
    return value


def quadratic(columns):
    return columns + [a & b for a, b in combinations(columns, 2)]


def relaxed_closure(start, hyperplane):
    current = start[:]
    while True:
        expanded = independent(current + intersection(hyperplane, quadratic(current)))
        if len(expanded) == len(current):
            return current
        current = expanded


def next_product(current, hyperplane, known):
    old = echelon(current)
    allowed = echelon(hyperplane)
    for a, b, g in known:
        if remainder(g, old) and not remainder(g, allowed) and not remainder(a, old) and not remainder(b, old):
            return g

    # Constants in either factor add only elements of current. For fixed
    # A, admissible B are the kernel of B -> A*B mod hyperplane. If a
    # kernel basis has no new product, neither does its full span.
    xs = current[1:]
    values = parities(xs)
    images = [[remainder(x & y, allowed) for y in xs] for x in xs]
    active_images = [0] * len(xs)
    for i in range(1, len(values)):
        changed = (i & -i).bit_length() - 1
        active_images = [x ^ y for x, y in zip(active_images, images[changed])]
        a = values[i ^ (i >> 1)]
        table = {}
        for j, image in enumerate(active_images):
            mask = insert(table, image, 1 << j)
            if mask is not None:
                g = a & values[mask]
                if remainder(g, old):
                    assert not remainder(g, allowed)
                    return g
    return None


def exact_closure(start, hyperplane, known):
    current = start[:]
    while (g := next_product(current, hyperplane, known)) is not None:
        current.append(g)
    return current


def read_parent():
    raw = PARENT.read_bytes()
    assert sha256(raw).hexdigest() == DIGEST
    return [parse(line) for line in raw.decode("ascii").splitlines()]


def read_local(ops):
    one = (1 << (MAX_X + 1)) - 1
    values = prefix(ops, [initial_column(j, one) for j in range(22)] + [0] * 14, one)
    assert not any(values[j] & (one ^ 1) for j in (18, 19, 20))
    partitions = split_rows(values, IN, one ^ 1)
    rows = [x for x, group in enumerate(partitions) if group]
    assert len(rows) == 95 and sum(g.bit_count() for g in partitions) == MAX_X
    one = (1 << len(rows)) - 1
    q = [0] * 36
    for w, col in zip(IN, pack_rows(rows, range(7))):
        q[w] = col
    entry, _, out, products, _ = local(ops, q[:], one)
    known = []
    for op, args, guard in ops[11669:12088]:
        if op == "CCX":
            a, b = q[args[0]], q[args[1]]
            known.append((a, b, a & b))
        if op in DATA:
            assert guard is None
            step(q, op, args, one)
    assert [g for _, _, g in known] == products
    return rows, [one, *(entry[w] for w in IN)], [out[w] for w in OUT], known


def hyperplanes(fixed, extension):
    """Enumerate all codimension-one subspaces containing fixed."""
    for normal in range(1, 1 << len(extension)):
        p = (normal & -normal).bit_length() - 1
        other = [v ^ (extension[p] if normal >> j & 1 else 0)
                 for j, v in enumerate(extension) if j != p]
        yield fixed + other


def exclude_eleven(start, outputs, known):
    fixed = independent(start + outputs)
    whole = independent(fixed + [g for _, _, g in known])
    assert (len(start), len(fixed), len(whole)) == (8, 12, 20)
    relaxed = Counter()
    exact = Counter()
    for hyperplane in hyperplanes(fixed, whole[len(fixed):]):
        over = relaxed_closure(start, hyperplane)
        relaxed[len(over)] += 1
        if len(independent(over + outputs)) == len(over):
            actual = exact_closure(start, hyperplane, known)
            exact[len(actual)] += 1
            assert len(independent(actual + outputs)) > len(actual)
    assert sum(relaxed.values()) == 255 and sum(exact.values()) == 25
    print("Hyperplanes by relaxed closure dimension", sorted(relaxed.items()))
    print("Remaining hyperplanes by exact closure dimension", sorted(exact.items()))
    return len(independent(quadratic(whole)))


def spectator_retraction(ops, expected_local_rank):
    rng = Random(34405)
    xs = [rng.randint(1, MAX_X) for _ in range(8192)]
    xs += [k * 4**e + i for e in range(1, 10) for k in (1, 2, 3) for i in (-1, 0, 1)]
    xs += list(range(1, 4097))
    one = (1 << len(xs)) - 1
    q = prefix(ops, pack_rows(xs, range(22)) + [0] * 14, one)
    entry, _, _, products, _ = local(ops, q, one)
    spectators = [v for j, v in enumerate(entry) if j not in IN and v]
    local_span = [one, *(entry[w] for w in IN), *products]
    local_terms = quadratic(local_span)
    other = quadratic(spectators) + [a & b for a, b in product(local_span, spectators)]
    ranks = [len(independent(cols)) for cols in (local_terms, other, local_terms + other)]
    assert len(spectators) == 26 and ranks == [expected_local_rank, 845, 938]
    assert ranks[0] + ranks[1] == ranks[2]
    print("Spectator projection", len(xs), "sample positions,", len(set(xs)),
          "distinct legal inputs, ranks", ranks)


def main():
    ops = read_parent()
    rows, start, outputs, known = read_local(ops)
    print("Parent", DIGEST, "domain", MAX_X, "local care keys", len(rows))
    rank = exclude_eleven(start, outputs, known)
    spectator_retraction(ops, rank)


if __name__ == "__main__":
    main()
