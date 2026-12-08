"""A clean 372-term scalar-by-25-words multiplier over GF(64).

Polynomial coordinates use X^6+X+1. All masks are nonnegative integers,
word 0 first, least-significant bit first. Pass --masks for JSON triples.
"""
import argparse
import json
from functools import reduce
from operator import xor

from fourier import pullback
from single_product import carryless, euclid, poly_remainder


INPUTS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 20, 46, 48, 50, 52, 54, 56, 58, 60, 61)
OUTPUTS = (32, 33, 34, 35, 20, 37, 38, 39, 40, 41, 26, 43, 45, 46, 31, 28, 48, 49, 51, 53, 55, 57, 59, 61, 0)
MOD = 0x43


def field_tables():
    exp = [1]
    for _ in range(62):
        exp.append(poly_remainder(exp[-1] << 1, MOD))
    assert len(set(exp)) == 63 and poly_remainder(exp[-1] << 1, MOD) == 1
    log = {x: i for i, x in enumerate(exp)}
    return exp, log


def generate():
    exp, log = field_tables()

    def times(a, b):
        return exp[(log[a] + log[b]) % 63] if a and b else 0

    def frobenius(a, n):
        return exp[(log[a] * (1 << (n % 6))) % 63] if a else 0

    triples = [(j, c, (x + (1 << c)) % 63) for j, x in enumerate(INPUTS) for c in range(6)]
    missing, = set(range(63)) - {s for _, _, s in triples}
    twists = []
    for j, d in enumerate(OUTPUTS):
        hits = [(i, c) for i, c, h in triples if h == d]
        assert len(hits) == 1 and hits[0][0] == j
        twists.append(hits[0][1])

    table = []
    for t in range(62):
        trace = [reduce(xor, (frobenius(times(exp[t], 1 << i), n) for n in range(6)))
                 for i in range(6)]
        assert all(v in (0, 1) for v in trace)
        alpha = sum(v << i for i, v in enumerate(trace))
        inputs = [times(exp[(t*x) % 63], frobenius(1 << i, c))
                  for x, c in zip(INPUTS, twists) for i in range(6)]
        # Use the zero coefficient at "missing" to eliminate y[62] from every DFT row.
        weights = [exp[-t*d % 63] ^ exp[(62*(missing-d)-t*missing) % 63] for d in OUTPUTS]
        for i in range(6):
            beta = pullback(inputs, 1 << i)
            gamma = sum(frobenius(times(w, 1 << i), -c) << (6*j)
                        for j, (w, c) in enumerate(zip(weights, twists)))
            table.append((alpha, beta, gamma))
    return table


def verify(table):
    assert len(table) == 372 and all(a and b and g for a, b, g in table)
    for i in range(6):
        columns = [0] * 150
        for a, b, g in table:
            if a & (1 << i):
                for j in euclid.indices(b):
                    columns[j] ^= g
        for j, c in enumerate(columns):
            word, bit = divmod(j, 6)
            assert c == poly_remainder(carryless(1 << i, 1 << bit), MOD) << (6*word)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--masks", action="store_true")
    args = parser.parse_args()
    table = generate()
    verify(table)
    if args.masks:
        print(json.dumps(table, separators=(",", ":")))
    else:
        print("m=6 k=25 terms=372 ordered_basis_pairs=900 modulus=0x43")


if __name__ == "__main__":
    main()
