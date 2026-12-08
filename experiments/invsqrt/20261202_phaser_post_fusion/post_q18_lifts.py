"""Five-product extensions of affine variants of the folded six-input circuit."""
from collections import Counter
from itertools import product

from post_product_bound import read_local, read_parent
from postphaser import DATA, IN, insert, order_profile
from forward import parities, step

PROGRAM = [(58, 8), (34, 74), (320, 210), (20, 810), (66, 386)]
FOLDED = 0x2E2959F50852738E


def translate(f, offset):
    return sum(((f >> (j ^ offset)) & 1) << j for j in range(64))


def linear_candidates():
    # The absolute bias of each second derivative is invariant under a
    # quadratic perturbation, including a sign change. Color directions
    # by their weighted neighborhoods and enumerate all matching bases.
    ds = [FOLDED ^ translate(FOLDED, i) for i in range(64)]
    weight = [[abs(64 - 2 * (d ^ translate(d, j)).bit_count()) for j in range(64)] for d in ds]
    tags = [tuple(sorted(row)) for row in weight]
    colors = [tags.index(t) for t in tags]
    for _ in range(4):
        tags = [(colors[i], tuple(sorted(zip(weight[i], colors)))) for i in range(64)]
        colors = [tags.index(t) for t in tags]

    def extend(images):
        n = len(images)
        if n == 64:
            yield images
            return
        for x in range(1, 64):
            if x in images:
                continue
            nxt = images + [i ^ x for i in images]
            if all(colors[i] == colors[y] for i, y in enumerate(nxt)) and all(
                    weight[i][j] == weight[nxt[i]][nxt[j]]
                    for i in range(n, 2 * n) for j in range(i)):
                yield from extend(nxt)

    return list(extend([0]))


def value(columns, mask):
    s = 0
    for i, col in enumerate(columns):
        if mask >> i & 1:
            s ^= col
    return s


def check_lifts(columns, a, target, depth=0):
    if depth == len(PROGRAM):
        table = {}
        for v in columns + [a]:
            insert(table, v, 0)
        assert insert(table, target, 0) is None
        return 1
    l, r = PROGRAM[depth]
    L, R = value(columns, l), value(columns, r)
    total = 0
    for i, j in product((0, 1), repeat=2):
        g = (L ^ (a if i else 0)) & (R ^ (a if j else 0))
        total += check_lifts(columns + [g], a, target, depth + 1)
    return total


def main():
    ops = read_parent()
    _, start, _, _ = read_local(ops)
    q = [0] * 36
    for w, v in zip(IN, start[1:]):
        q[w] = v
    a = q[17]
    folded = [start[0], a ^ q[30], *(q[w] for w in (21, 22, 27, 34, 35))]
    raw_ab = a & q[30]
    for op, args, guard in ops[11669:11916]:
        if op in DATA:
            assert guard is None
            step(q, op, args, start[0])
    target = q[18]
    original = folded[:]
    for l, r in PROGRAM:
        original.append(value(original, l) & value(original, r))
    assert value(original, 3740) ^ raw_ab == target
    candidates = linear_candidates()
    profile = Counter()
    count = 0
    for images in candidates:
        for offset in range(64):
            transformed = sum(((FOLDED >> (x ^ offset)) & 1) << j for j, x in enumerate(images))
            degree = order_profile(FOLDED ^ transformed, 6)
            profile[degree] += 1
            if degree <= 2:
                coordinates = [start[0]]
                for j in range(6):
                    mask = sum(((images[1 << i] >> j) & 1) << (i + 1) for i in range(6))
                    coordinates.append(value(folded, mask | ((offset >> j) & 1)))
                count += check_lifts(coordinates, a, target)
    assert len(candidates) == 128 and count == 131072
    print("Linear candidates", len(candidates), "affine degree-difference profile", sorted(profile.items()))
    print("Five-product extensions rejected on 95 keys", count)


if __name__ == "__main__":
    main()
