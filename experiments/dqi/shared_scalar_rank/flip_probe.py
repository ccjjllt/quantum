"""Seeded plus/flip search for GF(16) on two words. Uses the tower
F4 = F2[w]/(w^2+w+1), F16 = F4[y]/(y^2+y+w).
Run e.g. python flip_probe.py --seeds 24 --steps 10000 --peak 21.
"""

import argparse
import itertools
import random


def mul4(a, b):
    t = (a >> 1) * (b >> 1)
    return ((a & 1) * (b & 1) ^ t) | ((((a & 1) * (b >> 1)) ^
                                         ((b & 1) * (a >> 1)) ^ t) << 1)


def mul16(a, b):
    t = mul4(a >> 2, b >> 2)
    return (mul4(a & 3, b & 3) ^ mul4(2, t) ^
            ((mul4(a & 3, b >> 2) ^ mul4(a >> 2, b & 3) ^ t) << 2))


def pullback(mask, scale):
    return sum(((mask & mul16(1 << i, scale)).bit_count() % 2) << i for i in range(4))


def seed(rng):
    result = []
    for lane in range(2):
        s, t = rng.randrange(1, 16), rng.randrange(1, 16)
        inv = next(i for i in range(1, 16) if mul16(i, mul16(s, t)) == 1)
        for p in range(3):
            for ell, bit in ((1, 3), (2, 1), (3, 2)):
                outer = (ell, ell << 2, ell | (ell << 2))[p]
                mask = (bit | (bit << 2), mul4(2, bit), bit << 2)[p]
                result.append([pullback(outer, s),
                               pullback(outer, t) << (4 * lane),
                               mul16(mask, inv) << (4 * lane)])
    return result


def verify(terms):
    for a in range(16):
        for i in range(8):
            out = 0
            for x, y, z in terms:
                if (x & a).bit_count() % 2 and y & (1 << i):
                    out ^= z
            assert out == mul16(a, 1 << (i % 4)) << (4 * (i // 4))


def reduce_once(terms):
    for axis in range(3):
        b, c = (axis + 1) % 3, (axis + 2) % 3
        seen = {}
        for i, v in enumerate(terms):
            key = v[b], v[c]
            prev = seen.get(key)
            if prev is not None:
                terms[prev][axis] ^= v[axis]
                terms.pop(i)
                if not terms[prev][axis]:
                    terms.pop(prev)
                return True
            seen[key] = i
    return False


def flip(terms, rng):
    seen = ({}, {}, {})
    choices = []
    for i, v in enumerate(terms):
        for axis in range(3):
            others = seen[axis].setdefault(v[axis], [])
            for j in others:
                choices.append((j, i, axis))
            others.append(i)
    if not choices:
        return False
    i, j, axis = rng.choice(choices)
    if rng.getrandbits(1):
        i, j = j, i
    b, c = (axis + 1) % 3, (axis + 2) % 3
    terms[i][b] ^= terms[j][b]
    terms[j][c] ^= terms[i][c]
    return True


def plus(terms, rng):
    for _ in range(12):
        i, j = rng.sample(range(len(terms)), 2)
        p, q = terms[i], terms[j]
        if all(x != y for x, y in zip(p, q)):
            axis, b, c = rng.sample(range(3), 3)
            r = p.copy()
            r[b], r[c] = q[b], p[c] ^ q[c]
            p[b] ^= q[b]
            q[axis] ^= p[axis]
            terms.append(r)
            return True
    return False


def walk(start_seed, steps, peak):
    rng = random.Random(start_seed)
    terms = seed(rng)
    verify(terms)
    stats = [0, 0, 0, 0]
    best = 18
    for i in range(steps):
        if reduce_once(terms):
            stats[2] += 1
            if len(terms) < best:
                verify(terms)
                return len(terms), stats, terms
        elif len(terms) < peak and (len(terms) == 18 or rng.randrange(28) == 0):
            stats[1] += plus(terms, rng)
        else:
            stats[0] += flip(terms, rng)
        if i % 1000 == 999:
            verify(terms)
            # Restart high-rank plateaus retaining deterministic exploration.
            terms = seed(rng)
            stats[3] += 1
    verify(terms)
    return best, stats, []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--peak", type=int, default=21)
    args = parser.parse_args()
    totals = [0, 0, 0, 0]
    for i in range(args.seeds):
        best, counts, terms = walk(i, args.steps, args.peak)
        totals = [x+y for x,y in zip(totals, counts)]
        if terms:
            print("verified", best, terms)
            break
    print("seeds completed", i + 1, "flips/plus/reductions/restarts", totals,
          "best rank", best)


if __name__ == "__main__":
    main()
