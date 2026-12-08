"""Full-suffix diagonal Clifford obstructions for the m653125 Phaser D measurement coins."""
from hashlib import sha256
from itertools import combinations, permutations
from random import Random
import sys
from pathlib import Path

from carry_bounds import DIGEST, ROOT, SOURCE

sys.path.insert(0, str(ROOT / "experiments/invsqrt/20261202_exact_followup"))
from postphaser import pack_rows, parse
from post_suffix import DiagonalCliffords, trace


def extended_signs(space, survivor, data):
    """Adjoin taps on a final-round work wire before the second HMR erases it."""
    extras = {}

    def reduce(value, insert=False):
        while value:
            value = space.signs.reduce(value)
            if not value:
                break
            pivot = value.bit_length()
            if pivot not in extras:
                if insert:
                    extras[pivot] = value
                    return 0
                return value
            value ^= extras[pivot]
        return 0

    for a in [survivor, *(survivor & x for x in data)]:
        reduce(a, True)
    low, high = survivor, 0
    while low and low.bit_length() in space.imaginary:
        other, carry = space.imaginary[low.bit_length()]
        high ^= carry ^ (low & other)
        low ^= other
    if not low:
        reduce(high, True)
    return reduce


def check_rebases(space, w, z, q2, q3, data):
    """All six scratch measurement bases times six invertible legacy coin maps."""
    wires = (0, w, z, w ^ z)
    old = (0, q2, q3, q2 ^ q3)
    feasible = 0
    for first, last in permutations((1, 2, 3), 2):
        early = extended_signs(space, wires[last], data)
        for first_old, last_old in permutations((1, 2, 3), 2):
            early_residue = early(wires[first] ^ old[first_old])
            late_residue = space.signs.reduce(wires[last] ^ old[last_old])
            feasible += not (early_residue or late_residue)
    assert feasible == 0
    print("36 terminal HMR/legacy-coin basis combinations, zero with both corrections Clifford")


def audit(ops, xs, start, coin):
    one = (1 << len(xs)) - 1
    initial = pack_rows(xs, range(22)) + [0] * 14
    space = DiagonalCliffords()
    for i, qs in trace(ops, initial, one, coin):
        pc = i - 1
        if pc == 11320:
            e, p, r, s, t = (qs[j] for j in (20, 28, 32, 33, 21))
            a = r & s & t
            b = r & t & (e ^ p ^ s)
        if pc == 11410:
            assert b == (qs[19] ^ e ^ p ^ s ^ (qs[26] & e) ^ (r & e)
                         ^ (r & p) ^ (s & r) ^ (qs[34] & p))
        if pc == 11445:
            w, z = qs[19], qs[18]
            data = [v for j, v in enumerate(qs) if j not in (18, 19)]
            q2 = w ^ z ^ (e & p) ^ (e & qs[26]) ^ (p & z)
            q3 = z ^ e ^ p ^ s ^ (e & p) ^ (e & r) ^ (e & qs[34]) ^ (p & r) ^ (r & s) ^ b
        if pc == start:
            for value in [one, *qs]:
                space.add_s(value)
                space.signs.reduce(value, True)
            for x, y in combinations(qs, 2):
                space.signs.reduce(x & y, True)
        elif pc > start and ops[pc - 1][0] in ("CCX", "CSWAP"):
            # X, CX, and SWAP preserve the affine and diagonal-Clifford spaces.
            # Both CSWAP destinations change by the same newly introduced column.
            new = qs[ops[pc - 1][1][-1]]
            space.add_s(new)
            for y in qs:
                space.signs.reduce(new & y, True)

    cols = (a, b, a ^ b)
    missing = tuple(bool(space.signs.reduce(v)) for v in cols)
    rank = len(space.signs.pivots)
    assert (rank, missing) == {
        11410: (19608, (True, False, True)),
        11451: (19522, (True, True, True)),
    }[start]
    for name, v, outside in zip(("A", "B", "A+B"), cols, missing):
        if outside:
            dual = space.signs.separator(v)
            digest = sha256(dual.to_bytes((len(xs) + 7) // 8, "little")).hexdigest()
            print(f"PC {start} {name}, rank {rank}->{rank + 1}, "
                  f"dual weight {dual.bit_count()}, sha256 {digest}")
    if start == 11451:
        check_rebases(space, w, z, q2, q3, data)


def main():
    raw = SOURCE.read_bytes()
    assert sha256(raw).hexdigest() == DIGEST
    ops = [parse(line) for line in raw.decode("ascii").splitlines()]
    rng = Random(27182)
    xs = list(range(1, 8193))
    xs.extend(rng.randint(1, 3133452) for _ in range(18000))
    for j in range(6, 11):
        xs.extend(rng.randrange(4**j, min(3133453, 4**(j + 1))) for _ in range(1024))
    print(f"{len(xs)} draws, {len(set(xs))} distinct legal inputs")
    # After the D block u1 and u3 affect only phase/classical-bit operations.
    # The temporary guarded CNOTs inside D preserve the current affine span.
    audit(ops, xs, 11410, 2801)
    audit(ops, xs, 11451, 2803)


if __name__ == "__main__":
    main()
