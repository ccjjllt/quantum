"""Linear input/output recoding with bypass, e=4 selector retuned, all 128 wraps."""
from collections import Counter

from shift_refit import (OUTPUT, PARTIAL, directions, input_columns, remainder,
                         selector_words, word_outputs)
from normalizers import dependencies, rank


def apply(columns, x):
    y = 0
    while x:
        y ^= columns[(x & -x).bit_length()-1]
        x &= x-1
    return y


def baseline_difference(word):
    """Columns of S(word) - I for the original 13 gates."""
    rows = [1 << j for j in range(10)]
    for i, (_, operand) in enumerate(PARTIAL):
        rows.append(apply(rows, operand) if (word >> i) & 1 else 0)
    output = [apply(rows, o) for o in OUTPUT]
    return [(1 << i) ^ sum(((v >> i) & 1) << j for j, v in enumerate(output))
            for i in range(10)]


def initial_space(p):
    """Coefficients are entries of two ten by ten matrices P and B."""
    words = selector_words(PARTIAL)
    coefficients = [0] * 200
    for e in range(1, 11):
        if e == 4:
            continue
        xs = input_columns(e, p)
        delta = [x ^ (1 << j) for j, x in enumerate(xs)]
        old = baseline_difference(words[e])
        left = [sum(((x >> i) & 1) << (10*j) for j, x in enumerate(xs))
                for i in range(10)]
        right = [sum(((y >> i) & 1) << (10*j) for j, y in enumerate(delta))
                 for i in range(10)]
        images = [v * col for v in left for col in old]
        images.extend(v << i for v in right for i in range(10))
        shift = 10 * len(xs)
        coefficients = [(a << shift) ^ b for a, b in zip(coefficients, images)]
    return list(dependencies((c, 1 << i) for i, c in enumerate(coefficients)))


def residual_by_word(pair, p):
    first = [(pair >> (10*j)) & 1023 for j in range(10)]
    back = [(pair >> (100+10*j)) & 1023 for j in range(10)]
    rows = [sum(((a & col).bit_count() & 1) << j for j, col in enumerate(first))
            for _, a in PARTIAL]
    direct = sum(row << (10*i) for i, row in enumerate(rows))
    xs = input_columns(4, p)
    offset = sum(apply(back, x ^ (1 << j)) << (10*j) for j, x in enumerate(xs))
    return [v ^ offset for v in word_outputs(PARTIAL, OUTPUT, direct, 4, p=p)]


def has_full_support(space):
    """Necessary image and common-kernel tests for an invertible B."""
    mats = [[(h >> (100+10*i)) & 1023 for i in range(10)] for h in space]
    columns = [v for matrix in mats for v in matrix]
    rows = [sum(((col >> j) & 1) << i for i, col in enumerate(matrix))
            for matrix in mats for j in range(10)]
    return rank(columns) == rank(rows) == 10


def audit():
    assert rank(directions(PARTIAL, OUTPUT)) == 9
    total = num_wraps = 0
    dims = Counter()
    for p in range(1025, 2048, 2):
        if remainder(p, 5):
            continue
        xs = input_columns(1, p)
        assert rank(x ^ (1 << j) for j, x in enumerate(xs)) == 9
        base = initial_space(p)
        word_rows = [residual_by_word(h, p) for h in base]
        spaces = Counter(tuple(dependencies(zip(columns, base))) for columns in zip(*word_rows))
        assert sum(spaces.values()) == 8192
        assert all(not has_full_support(space) for space in spaces)
        dims[len(base)] += 1
        total += sum(spaces.values())
        num_wraps += 1
    assert (total, num_wraps) == (1048576, 128)
    print(total, "wrap/word pairs excluded; non-e=4 solution dimensions", sorted(dims.items()))


if __name__ == "__main__":
    audit()
