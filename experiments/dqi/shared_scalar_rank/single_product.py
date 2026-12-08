"""Emit and verify symmetric binary multiplication formulas in polynomial bases.

Each [alpha,beta,gamma] has bit 0 at the constant coefficient, and updates
z ^= gamma * (parity(a & alpha) & parity(b & beta)).  The degree-12 modulus
is the one in hw31/euclid.py. The independent degree-24 coordinate model is
F2[X]/(X^24+X^4+X^3+X+1); a circuit using another basis needs a linear map.
"""
import argparse
import hashlib
import json
import sys
from functools import reduce
from operator import xor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hw31 import euclid


MOD24 = 0x100001B


def poly_remainder(a, modulus):
    while a and a.bit_length() >= modulus.bit_length():
        a ^= modulus << (a.bit_length() - modulus.bit_length())
    return a


def carryless(a, b):
    return reduce(xor, (a << i for i in euclid.indices(b)), 0)


def multiply(a, b):
    return poly_remainder(carryless(a, b), MOD24)


def power(a, n):
    result = 1
    while n:
        if n & 1:
            result = multiply(result, a)
        a = multiply(a, a)
        n >>= 1
    return result


def check_field():
    assert power(2, 1 << 24) == 2
    for d in (8, 12):
        u, v = MOD24, power(2, 1 << d) ^ 2
        while v:
            u, v = v, poly_remainder(u, v)
        assert u == 1


def solve_coordinates(columns, targets):
    pivots = {}
    for i, v in enumerate(columns):
        c = 1 << i
        while v:
            k = v.bit_length() - 1
            if k not in pivots:
                pivots[k] = v, c
                break
            row, label = pivots[k]
            v, c = v ^ row, c ^ label
        else:
            raise ValueError("Dependent tower basis")
    out = []
    for v in targets:
        c = 0
        while v:
            row, label = pivots[v.bit_length() - 1]
            v, c = v ^ row, c ^ label
        out.append(c)
    return out


def field24():
    check_field()
    for h in range(2, 100):
        y = power(h, ((1 << 24) - 1) // 15)
        if power(y, 3) != 1 and power(y, 5) != 1:
            break
    else:
        raise ValueError("Missing primitive GF(16) element")
    z = power(y, 5)
    basis = [1, z, y, multiply(z, y)]
    small = [reduce(xor, (basis[k] for k in euclid.indices(i)), 0) for i in range(16)]
    encoding = {value: i for i, value in enumerate(small)}
    tower = [multiply(1 << t, b) for t in range(6) for b in basis]
    binary = [1 << i for i in range(24)]
    coordinates = solve_coordinates(tower, binary)
    masks = []
    for point in small[:11]:
        values = []
        for word in coordinates:
            v = 0
            for t in reversed(range(6)):
                v = multiply(v, point) ^ small[(word >> (4*t)) & 15]
            values.append(encoding[v])
        for outer in (1, 2, 3):
            for inner in (1, 2, 3):
                h = (inner if outer & 1 else 0) | ((inner << 2) if outer & 2 else 0)
                masks.append(sum(((v & h).bit_count() % 2) << i for i, v in enumerate(values)))
    # Solve every upper-triangular tensor entry with a 24-bit right hand side.
    pivots = {}
    for i in range(24):
        for j in range(i, 24):
            v = sum(((h >> i) & (h >> j) & 1) << t for t, h in enumerate(masks))
            image = multiply(1 << i, 1 << j)
            while v:
                k = v.bit_length() - 1
                if k not in pivots:
                    pivots[k] = v, image
                    break
                row, label = pivots[k]
                v, image = v ^ row, image ^ label
            else:
                assert image == 0
    gamma = [0] * len(masks)
    for k, (row, label) in sorted(pivots.items()):
        gamma[k] = reduce(xor, (gamma[j] for j in euclid.indices(row ^ (1 << k))), label)
    assert all(masks) and all(gamma)
    return list(zip(masks, gamma))


def terms(bits):
    table = euclid.tower_terms() if bits == 12 else field24()
    assert len(table) == {12: 42, 24: 99}[bits]
    return [(mask, mask, image) for mask, image in table]


def verify(bits, table):
    modulus = {12: euclid.MOD, 24: MOD24}[bits]
    for i in range(bits):
        for j in range(bits):
            result = reduce(xor, (c for a, b, c in table if a & (1 << i) and b & (1 << j)), 0)
            assert result == poly_remainder(1 << (i+j), modulus), (bits, i, j, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--masks", type=int, choices=(12, 24), help="print JSON triples for this degree")
    args = parser.parse_args()
    for bits in ([args.masks] if args.masks else [12, 24]):
        table = terms(bits)
        verify(bits, table)
        encoded = json.dumps(table, separators=(",", ":"))
        if args.masks:
            print(encoded)
        else:
            digest = hashlib.sha256(encoded.encode()).hexdigest()
            print(f"m={bits} terms={len(table)} ordered_basis_pairs={bits**2} sha256={digest}")


if __name__ == "__main__":
    main()
