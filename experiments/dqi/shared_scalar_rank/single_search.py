"""Two finite searches for single multiplication. Neither decides full tensor rank.

Default checks rank <=39 built from three 13-term orbits in F4096, including
nonsymmetric input forms. --budgets instead reports optimized interpolation
budgets on P^1 and candidate elliptic Frobenius traces for the listed prices.
"""
import argparse
from array import array
from math import isqrt

from single_product import euclid


def orbit_search():
    # If z has order 13, terms of one orbit are
    # gamma*z^(-2t)*Tr(u*z^t*a)*Tr(v*z^t*b), t=0..12.  In the
    # linearized-polynomial basis only i,j with 2^i+2^j = 2 mod 13 survive.
    q = 4095
    exp = [1]
    for _ in range(q-1):
        exp.append(euclid.mul(exp[-1], 2))
    assert len(set(exp)) == q and euclid.mul(exp[-1], 2) == 1
    log = {v: i for i, v in enumerate(exp)}
    powers = [(1 << i, 1 << j) for i in range(12) for j in range(12)
              if ((1 << i) + (1 << j)) % 13 == 2]
    assert powers[0] == (1, 1) and len(powers) == 11
    # Write each nonzero binary linear form as a field trace. Independent input
    # scalings normalize one orbit's u and v to 1, giving an all-ones column.
    # Multiplying u and v simultaneously by z cycles that orbit, rescaling its
    # gamma. Each remaining orbit is represented by log(u) < 315, log(v) < 4095.
    left = [[(u*i) % q for i, _ in powers] for u in range(315)]
    right = [[(v*j) % q for _, j in powers] for v in range(q)]
    classes = {}
    for a in left:
        for b in right:
            column = [exp[(x+y) % q] for x, y in zip(a, b)]
            # Mod the constant first column. Two remaining columns can cancel
            # all off-diagonal rows iff the resulting off-diagonal vectors are
            # proportional. They must then differ in the normalized target row.
            diagonal = column[0] ^ column[1]
            tail = [c ^ column[1] for c in column[2:]]
            leading = next((c for c in tail if c), 0)
            if leading == 0:
                assert diagonal == 0, "two-orbit solution"
                continue
            shift = q - log[leading]
            key = array("H", (exp[(log[c]+shift) % q] if c else 0 for c in tail)).tobytes()
            value = exp[(log[diagonal]+shift) % q] if diagonal else 0
            old = classes.setdefault(key, value)
            assert old == value, "three-orbit solution"
    print(f"m=12 order=13 orbits=3 representatives={315*q} projective_classes={len(classes)} solutions=0")


# Prices of local multiplications F_(2^d)[z]/z^u, each row indexed by u-1.
# Rambaud, Finding Optimal Chudnovsky-Chudnovsky Multiplication Algorithms,
# Table 1, and Ballet et al., arXiv:1906.07456 v2, Table 2 (single d=11,12).
# Only the entries shown participate. Bounds are costs to this optimization.
PRICES = {
    1: [1, 3, 5, 8, 11, 14], 2: [3, 9, 15, 21], 3: [6, 16, 30],
    4: [9, 24], 5: [13], 6: [15], 7: [22], 8: [24], 9: [30],
    10: [33], 11: [39], 12: [42],
}


def budget(base_bits, degree, place_counts):
    costs = [0] + [10**6]*degree
    for d, count in enumerate(place_counts, 1):
        for _ in range(min(count, (degree+d-1)//d)):
            updated = costs.copy()
            for attained, base in enumerate(costs):
                for u, price in enumerate(PRICES.get(base_bits*d, ()), 1):
                    j = min(degree, attained+d*u)
                    updated[j] = min(updated[j], base+price)
            costs = updated
    return costs[-1]


def budgets():
    for m in (12, 24):
        for b in (1, 2, 3, 4, 6):
            q = 1 << b
            records = {0: [], 1: []}
            for trace in [None, *range(-isqrt(4*q), isqrt(4*q)+1)]:
                genus = int(trace is not None)
                powers = [2, trace]
                if genus:
                    for _ in range(2, 13):
                        powers.append(trace*powers[-1] - q*powers[-2])
                places = []
                for d in range(1, 13):
                    count = q**d + 1 - (powers[d] if genus else 0)
                    for i, amount in enumerate(places, 1):
                        if d % i == 0:
                            count -= i*amount
                    assert count % d == 0
                    places.append(count//d)
                if min(places) >= 0:
                    target = 2*(m//b) + genus - 1
                    records[genus].append(budget(b, target, places))
            print(f"m={m} q={q} rational_menu={min(records[0])} elliptic_trace_menu={min(records[1])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budgets", action="store_true")
    options = parser.parse_args()
    if options.budgets:
        budgets()
    else:
        orbit_search()
