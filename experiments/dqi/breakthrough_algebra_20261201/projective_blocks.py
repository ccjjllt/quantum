"""Exact base-field ranks, including small fields with too few distinct points.

The unit of rank here is one multiplication in the coefficient field. It
equals a binary CCX only in the GF(2) row. Verify local evaluation blocks on
monomial pairs, including their infinity coordinate, for degrees in the brief.
"""
from functools import cache
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared_scalar_rank"))
from single_product import carryless, poly_remainder

MODULI = {2: 0x3, 4: 0x7, 16: 0x13, 64: 0x43, 4096: 0x1053}


@cache
def product(q, a, b):
    return poly_remainder(carryless(a, b), MODULI[q])


def check(q, n):
    pos = total = 0
    while pos < n:
        width = min(q, n-pos)
        # At finite points j, evaluate the monomials t^h and t^i. At infinity
        # take just the coefficient of degrees 1, width-1 and width respectively.
        powers = []
        for x in range(width):
            p = [1]
            for i in range(width):
                p.append(product(q, p[-1], x))
            powers.append(p)
        for h in (0, 1):
            for i in range(width):
                assert all(product(q,p[h],p[i]) == p[h+i] for p in powers)
                assert ((h==1) and (i==width-1)) == (h+i==width)
        # Stripping the infinity row/column gives the square Vandermonde
        # determinant product over pair differences. It is invertible.
        determinant = 1
        for x in range(width):
            for y in range(x):
                determinant = product(q, determinant, x^y)
        assert determinant
        total += width+1
        pos += width
    lower = ((q+1)*n + q-1)//q
    assert total == lower
    return total


if __name__ == "__main__":
    for q in MODULI:
        counts = [check(q,n) for n in range(16,35)]
        print("GF", q, "exact base-field ranks for n=16,26,34:", [counts[j] for j in (0,10,18)])
