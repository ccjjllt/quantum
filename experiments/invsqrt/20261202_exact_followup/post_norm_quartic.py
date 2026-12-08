"""Optimistic two-product class payments with freely recoverable CRT snapshots.

On a five-dimensional raw-input cube every quartic has even parity. Use this
necessary test only when every starting historical signal is affine there.
All class functions passing the applicable tests are priced at two, even
without a known physical circuit. The cubic relaxation comes from the
independent tail_snapshot_cubic experiment.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from random import Random

import tail_snapshot_cubic as sc


def cubes():
    rng = Random(901)
    chosen = []
    for e in range(3,11):
        p = 20-2*e
        anchor = 1<<p
        buckets = defaultdict(list)
        for axes in combinations(range(p+2,22),5):
            if anchor + sum(1<<j for j in axes) <= sc.p.MAX_X:
                buckets[10-axes[0]//2].append(axes)
        for f, choices in buckets.items():
            rng.shuffle(choices)
            for axes in choices[:50]:
                points = [anchor]
                for j in axes:
                    points += [x^(1<<j) for x in points]
                labels = 0
                for x in points:
                    labels ^= 1 << (10-(x.bit_length()-1)//2)
                assert labels == ((1<<e)^(1<<f))
                chosen.append((labels,points))
    return chosen


def cube_constraints(chosen):
    sample = sorted({x for _,points in chosen for x in points})
    n = len(sc.rows)
    _,_,hist = sc.p.history(sc.ops,sc.rows+sample)
    table = {}
    for j, col in enumerate(hist):
        value = col & ((1<<n)-1)
        mask = 1<<j
        while value:
            k = value.bit_length()
            if k not in table:
                table[k] = value,mask
                break
            u,v = table[k]
            value ^= u
            mask ^= v
        assert value, "The known basis witnesses must retain every history dimension."

    def coordinates(value):
        mask = 0
        while value:
            u,v = table[value.bit_length()]
            value ^= u
            mask ^= v
        return mask

    packed = [(v>>n).to_bytes((len(sample)+7)//8,"little") for v in hist]
    hx = {x:sum(((v[j//8]>>(j%8))&1)<<k for k,v in enumerate(packed))
          for j,x in enumerate(sample)}
    defects = [[0]*len(hist) for _ in range(32)]
    checks = defaultdict(int)
    for i, (mask,points) in enumerate(chosen):
        checks[mask] |= 1<<i
        first = hx[points[0]]
        affine = [first]
        for j in range(5):
            affine += [v^first^hx[points[1<<j]] for v in affine]
        for j,(expected,x) in enumerate(zip(affine,points)):
            delta = expected ^ hx[x]
            while delta:
                bit = delta & -delta
                defects[j][bit.bit_length()-1] |= 1<<i
                delta ^= bit

    @lru_cache(None)
    def bad(col):
        coord = coordinates(col)
        bad_cubes = 0
        for row in defects:
            value, mask = 0,coord
            while mask:
                bit = mask & -mask
                value ^= row[bit.bit_length()-1]
                mask ^= bit
            bad_cubes |= value
        return bad_cubes

    return len(sample),checks,bad


def main():
    chosen = cubes()
    samples,checks,bad = cube_constraints(chosen)
    assert (len(chosen),samples,len(checks)) == (1304,8790,36)
    dp = sc.dp

    @lru_cache(None)
    def pricing(state):
        available,free,reps,paid = sc.relaxed(state)
        paid = paid.copy()
        possible = (1<<len(chosen))-1
        _,live = sc.clean(state)
        for col in live:
            possible &= ~bad(col)
        parity_checks = [c for c, mask in checks.items() if mask & possible]
        for r in reps:
            if r and all((r & c).bit_count()%2 == 0 for c in parity_checks):
                if r not in paid or paid[r][0] > 2:
                    paid[r] = (2,r,0,0)
        return available,free,reps,paid

    dp.info = pricing
    dp.solve.cache_clear()
    result = dp.solve(dp.init,3)[0]
    assert result == 6.5 and pricing.cache_info().currsize == 1000
    print(len(chosen),"five-dimensional cubes with",samples,"distinct legal vertices;",
          "three-restoration named-state DP optimistic cost with class-only quartics:",result)


if __name__ == "__main__":
    main()
