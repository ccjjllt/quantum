"""Finite parity-phase synthesis bounds for the five inverse-divider increments."""
from collections import defaultdict
from functools import reduce
from itertools import combinations
from operator import xor
from random import Random

from semantics import run, source_lines


CARRY_CUTS = (24595, 24801, 25106, 25410, 25645)


def observed_patterns(lines):
    """Compress exactly replayed, legal inputs into upper-word/carry/low-pin tuples."""
    rng = Random(2399)
    inputs = list(range(1, 2049))
    for j in range(4, 23):
        inputs.extend(rng.randint(1, min(2**j, 3133452)) for _ in range(170))
    inputs.extend(rng.randint(1, 3133452) for _ in range(10000))
    mask = (1 << len(inputs)) - 1
    high = []
    lower = []
    def visit(pc, op, args, on, q, bits):
        if pc == 24505:
            assert on == mask
            high.extend([q[3], q[4]])
        if pc in CARRY_CUTS:
            assert on == mask
            high.append(q[34])
            if pc in CARRY_CUTS[:2]:
                lower.extend([q[2], q[27]])
    run(lines[:25720], inputs, lambda h, instance: mask if h == 1408 else 0, visit)
    partitions = [(0, mask)]
    for i, plane in enumerate(high + lower):
        partitions = [(key | (bit << i), group)
                      for key, part in partitions
                      for bit, group in [(0, part & ~plane), (1, part & plane)] if group]
    return [key for key, _ in partitions]


def lower_bound(patterns=None, extra=False):
    """Either use independent abstract inputs or restrict the dictionary to witnesses."""
    if patterns is None:
        assert not extra
        patterns = range(128)
    n = 11 if extra else 7
    patterns = sorted({k % (1 << n) for k in patterns})
    one = (1 << len(patterns)) - 1
    variables = [sum((p >> j & 1) << k for k,p in enumerate(patterns)) for j in range(n)]
    u, v, *rest = variables
    carries = rest[:5]
    old_low = u
    target = 0
    cuts = []
    for j, carry in enumerate(carries):
        lower = rest[5+2*j:7+2*j] if extra and j < 2 else []
        cuts.append([u, v, carry, *lower])
        target ^= u & v & carry
        next_v = v ^ (u & carry)
        u ^= carry
        cuts.append([u, v, carry, *lower])
        v = next_v
        cuts.append([u, v, carry, *lower])
    signs = {one}
    words = set()
    for cut in cuts:
        signs.update(cut)
        signs.update(x & y for x, y in combinations(cut, 2))
        for size in range(1, len(cut)+1):
            words.update(reduce(xor, sub) for sub in combinations(cut, size))
    words = sorted(words - {0, one})

    sign_basis = {}
    s_basis = {}
    def reduce_sign(word):
        while word and word.bit_length() in sign_basis:
            word ^= sign_basis[word.bit_length()]
        return word
    def insert_sign(word):
        word = reduce_sign(word)
        if word:
            sign_basis[word.bit_length()] = word
    for word in signs:
        insert_sign(word)
    def reduce_clifford(lo, hi):
        while lo and lo.bit_length() in s_basis:
            x, y = s_basis[lo.bit_length()]
            hi ^= y ^ (lo & x)
            lo ^= x
        return lo, reduce_sign(hi)
    for word in [one, *words]:
        lo, hi = reduce_clifford(word, 0)
        if lo:
            s_basis[lo.bit_length()] = (lo, hi)
        else:
            insert_sign(hi)
    assert reduce_clifford(0, target) != (0, 0)

    def fits(indices):
        odd = half = 0
        sign = target
        for idx in indices:
            word = words[idx]
            pair = odd & word
            sign ^= half & pair
            half ^= pair
            odd ^= word
        return odd in (0, one) and reduce_clifford(half, sign) == (0, 0)

    # Duplicate T columns and inverses reduce to positive singletons modulo S.
    # Allow arbitrary constant phase in this lower-bound search, including T.
    # Thus a complementary affine parity has the same class as its linear part.
    groups = defaultdict(list)
    for size in range(4):
        for subset in combinations(range(len(words)), size):
            x = reduce(xor, (words[j] for j in subset), 0)
            groups[min(x, one ^ x)].append(subset)
    counts = []
    for size in range(1, 7):
        count = 0
        for group in groups.values():
            for left in group:
                if len(left) != size // 2:
                    continue
                for right in group:
                    if len(left)+len(right) != size or (left and left[-1] >= right[0]):
                        continue
                    count += 1
                    assert not fits(left + right), (size, left, right)
        counts.append(count)
    endpoints = [old_low, u, *carries]
    assert fits([words.index(w) for w in endpoints])
    return len(patterns), len(words), counts


if __name__ == "__main__":
    print("Independent upper bits", lower_bound())
    patterns = observed_patterns(source_lines())
    print("Reachable upper bits", lower_bound(patterns))
    print("Reachable upper bits plus q2 and q27 in the first two rows",
          lower_bound(patterns, extra=True))

