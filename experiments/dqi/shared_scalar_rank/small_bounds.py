"""Exhaust integer multiplicities below the reported small-field rank bounds.

For a scalar a != 0, the active columns G_a and rows B_a satisfy
G_a B_a = M_a. The matrix I + B_a M_(1/a) G_a is a projection of
rank d_a = width(G_a) - m*k. For a,b,c with 1/a + 1/b + 1/c = 0
restrict all three projections to the same principal block indexed by
terms active on all three scalars. Their sum is the identity on that
block. Its size is therefore at most d_a + d_b + d_c.

Run with Python 3.12. This checks necessary conditions exactly.
"""

from itertools import combinations, combinations_with_replacement


def product(a, b, m, modulus):
    value = 0
    while b:
        if b & 1:
            value ^= a
        b >>= 1
        a = (a << 1) ^ ((a >> (m - 1)) * modulus)
    return value


def weights_and_triples(m, modulus):
    size = 1 << m
    field = range(1, size)
    inverse = {a: next(b for b in field if product(a, b, m, modulus) == 1)
               for a in field}
    active = {t: {a for a in field if (t & a).bit_count() % 2} for t in field}
    triples = []
    for a, b in combinations(field, 2):
        c = inverse[inverse[a] ^ inverse[b]]
        if c > b:
            common = [t for t in field if {a, b, c} <= active[t]]
            if common:
                triples.append(((a, b, c), common))
    return active, triples


def deficiencies(m, n, total):
    """Parity of w_a is evaluation of the xor of the scalar masks."""
    size = 1 << m
    for scalar_mask in range(size):
        parity = [0] + [((scalar_mask & a).bit_count() + n) % 2
                        for a in range(1, size)]
        excess = total - sum(parity)
        if excess < 0 or excess % 2:
            continue
        for parts in combinations_with_replacement(range(1, size), excess // 2):
            d = parity.copy()
            for a in parts:
                d[a] += 2
            yield d


def count(m, k, target, active, triples):
    size = 1 << m
    n = m * k
    total = (size // 2) * target - (size - 1) * n
    checked = integral = survivors = 0
    for d in deficiencies(m, n, total):
        checked += 1
        # Two distinct nonzero tags are both active on size/4 scalars.
        numerator = [0] + [sum(n + d[a] for a in active[t]) - size // 4 * target
                           for t in range(1, size)]
        if any(v < 0 or v % (size // 4) for v in numerator):
            continue
        h = [v // (size // 4) for v in numerator]
        assert sum(h) == target
        assert all(sum(h[t] for t in active if a in active[t]) == n + d[a]
                   for a in range(1, size))
        integral += 1
        if all(sum(h[t] for t in common) <= sum(d[a] for a in triple)
               for triple, common in triples):
            survivors += 1
    return checked, integral, survivors


def main():
    problems = [(3, 0xB, {2: 12, 3: 18, 4: 24}),
                (4, 0x13, {2: 17, 3: 25})]
    print("m  k  candidate_rank  parity_vectors  integral_vectors  survivors")
    for m, modulus, targets in problems:
        active, triples = weights_and_triples(m, modulus)
        size = 1 << m
        for k, lower_bound in targets.items():
            first = ((size - 1) * m * k + size // 2 - 1) // (size // 2)
            for rank in range(first, lower_bound):
                counts = count(m, k, rank, active, triples)
                print(m, k, rank, *counts)
                assert counts[-1] == 0


if __name__ == "__main__":
    main()
