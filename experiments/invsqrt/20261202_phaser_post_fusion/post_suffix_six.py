"""Exact five-product exclusion for the last half of the postPhaser value map.

The input basis is the span of the ten local live tracks at PC11916. We
grant arbitrary affine controls, additional clean storage and free erasure.
The result concerns q19, q20 and q21 at PC12088 on the 95 legal local keys.
"""
from functools import cache
from itertools import combinations

from post_product_bound import echelon, independent, read_local, read_parent, remainder
from postphaser import DATA, IN, OUT, insert
from forward import parities, step


def quadratics(columns):
    return columns + [a & b for a, b in combinations(columns[1:], 2)]


def relations(columns, domain, target):
    table = {}
    free = []
    for j, col in enumerate(columns):
        dep = insert(table, col & domain, 1 << j)
        if dep is not None:
            free.append(dep)
    return insert(table, target & domain, 0), free


def canonical(columns):
    b = dict(echelon(columns))
    for k in sorted(b):
        for j in b:
            if j > k and b[j] >> (k - 1) & 1:
                b[j] ^= b[k]
    return tuple(b[k] for k in sorted(b, reverse=True))


@cache
def factors(d):
    # A two-dimensional subspace has three nonzero elements. Its two
    # smallest members represent the same product modulo affine forms
    # as any other basis of that plane.
    pairs = list(combinations(range(1, d), 2))
    ans = {0: (0, 0)}
    for l, r in combinations(range(2, 1 << d, 2), 2):
        if l ^ r < r:
            continue
        quad = sum((((l >> i) & (r >> j) & 1) ^ ((l >> j) & (r >> i) & 1)) << k
                   for k, (i, j) in enumerate(pairs))
        ans[quad] = l, r
    return ans


def one_products(columns, target, domain):
    """All normalized product masks expressing target modulo affine forms."""
    fixed, free = relations(quadratics(columns), domain, target)
    if fixed is None:
        return
    d = len(columns)
    allowed = factors(d)
    for v in parities(free):
        pair = allowed.get((fixed ^ v) >> d)
        if pair is not None:
            yield pair


def two_remaining(columns, targets):
    # If two independent residual outputs fit in two products, after
    # the first product a nonzero combination is already in the span.
    a, b = targets
    for first, second in ((a, b), (b, a), (a ^ b, a)):
        if next(one_products(columns, first, columns[0]), None) is not None:
            if next(one_products(columns + [first], second, columns[0]), None) is not None:
                return True
    return False


def independent_tail(columns, targets):
    # With the final two gates independent of each other, each is
    # quadratic in (input, first product). This also covers ≤2 gates.
    values = parities(columns)
    count = 0
    for l, r in factors(len(columns)).values():
        g = values[l] & values[r]
        basis = echelon(quadratics(columns + [g]))
        count += 1
        assert all(remainder(t, basis) for t in targets)
    return count


def serial_tail(columns, outputs, t):
    d = len(columns)
    values = parities(columns)
    qcols = quadratics(columns)
    lut = factors(d)
    one = columns[0]
    residual = independent(columns + [t] + outputs)[d + 1:]
    assert len(residual) == 2
    tried = set()
    spaces = set()

    def examine(g, A):
        if (g, A) in tried:
            return
        tried.add((g, A))
        ctx = columns + [g]
        vals = parities(ctx)
        for l, r in one_products(ctx, t, A):
            h = vals[l] & vals[r]
            next_cols = ctx + [h, t]
            state = canonical(next_cols)
            if state in spaces:
                continue
            spaces.add(state)
            assert not two_remaining(next_cols, residual)

    # Write t = B + A(h + E) with first product g, second product
    # h and A,B,E affine in (columns,g). If A uses g, B restricted
    # to A=0 is affine in columns alone and t+B is supported on A=1.
    # Enumerate an affine B on the input, then all g with 1+A=0 on
    # that support using the quadratic nullspace there.
    for B in values:
        _, free = relations(qcols, t ^ B, 0)
        for z in parities(free):
            pair = lut.get(z >> d)
            if pair is None:
                continue
            l, r = pair
            g = values[l] & values[r]
            amask = (z & ((1 << d) - 1)) ^ (l & r) ^ 1
            examine(g, values[amask] ^ g)

    # A ignores g. If t is already affine on A=0, any first product
    # is allowed. Otherwise B must contain g and the restriction
    # determines that product up to the local quadratic nullspace.
    for A in values[2:]:
        if relations(columns, one ^ A, t)[0] is not None:
            for l, r in lut.values():
                examine(values[l] & values[r], A)
            continue
        for l, r in one_products(columns, t, one ^ A):
            examine(values[l] & values[r], A)
    return len(tried), len(spaces)


def single_spectators(ops, columns, goals):
    from postphaser import MAX_X, initial_column, prefix, split_rows

    one = (1 << (MAX_X + 1)) - 1
    entry = prefix(ops, [initial_column(j, one) for j in range(22)] + [0] * 14, one)
    groups = [g for g in split_rows(entry, IN, one ^ 1) if g]
    affine = parities(columns)
    hard = []
    for j, wire in enumerate(entry):
        if j in (*IN, 18, 19, 20):
            continue
        forced = [(r, bool(g & wire)) for r, g in enumerate(groups) if not (g & wire) or not (g & ~wire)]
        if any(all((v >> r & 1) == b for r, b in forced) for v in affine):
            # Specialize this one spectator to an affine local signal
            # while keeping every one of the 95 local keys reachable.
            continue
        pairs = [(r, bit) for r, g in enumerate(groups) for bit in (0, 1)
                 if g & (wire if bit else ~wire)]

        def expand(v):
            return sum((v >> r & 1) << k for k, (r, _) in enumerate(pairs))

        extended = [expand(v) for v in columns] + [sum(bit << k for k, (_, bit) in enumerate(pairs))]
        targets = [expand(t) for t in goals]
        combos = parities(targets)[1:]
        assert independent_tail(extended, combos) == 43436
        counts = [serial_tail(extended, targets, t)[1] for t in combos]
        assert counts == [0, 0, 0, 189, 0, 280, 36]
        hard.append((j, len(pairs)))
        print("Spectator", j, "keys", len(pairs), "surviving spans", counts, flush=True)
    assert hard == [(14, 180), (15, 156), (16, 127), (23, 159), (26, 172)]
    print("All 26 choices of one spectator exclude five products.")


def main():
    ops = read_parent()
    rows, start, outputs, _ = read_local(ops)
    one = start[0]
    q = [0] * 36
    for w, v in zip(IN, start[1:]):
        q[w] = v
    for op, args, guard in ops[11669:11916]:
        if op in DATA:
            assert guard is None
            step(q, op, args, one)
    columns = independent([one, *q])
    goals = [outputs[OUT.index(w)] for w in (19, 20, 21)]
    assert len(rows) == 95 and len(columns) == 9
    assert len(independent(columns + goals)) == 12
    combos = parities(goals)[1:]
    print("All first-product planes including zero", independent_tail(columns, combos))
    counts = [serial_tail(columns, goals, t) for t in combos]
    print("Seven output combinations, selector cases and three-product spans", counts)
    assert [n for _, n in counts] == [0, 0, 0, 189, 0, 280, 36]
    print("Local output triple requires six data products. Baseline realizes six.")
    import sys
    if "--spectators" in sys.argv:
        single_spectators(ops, columns, goals)


if __name__ == "__main__":
    main()
