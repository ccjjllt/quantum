"""Recognize field multiplication up to linear changes of basis in archived DQI tensors."""
import json
from collections import Counter
from functools import reduce
from itertools import combinations
from operator import xor
from pathlib import Path
from single_product import carryless, poly_remainder, solve_coordinates

ROOT = Path(__file__).resolve().parents[3]


def basis(words):
    pivots = {}
    for word in words:
        for i,p in sorted(pivots.items(), reverse=True):
            if word & (1 << i):
                word ^= p
        if word:
            i = word.bit_length()-1
            for j,p in list(pivots.items()):
                if p & (1 << i):
                    pivots[j] ^= word
            pivots[i] = word
    return tuple(pivots[i] for i in sorted(pivots))


def apply(columns, v):
    out = 0
    while v:
        bit = v & -v
        out ^= columns[bit.bit_length()-1]
        v ^= bit
    return out


def irreducible(f, d):
    u = 2
    for i in range(1,d+1):
        u = poly_remainder(carryless(u,u),f)
        if d % i == 0 and i < d:
            a,b = f,u^2
            while b:
                a,b = b,poly_remainder(a,b)
            if a != 1:
                return False
    return u==2


def recognize(terms, d):
    # Affine constants in input parities contribute a separately recoverable affine map.
    L,R,G = zip(*terms)
    lb,rb,gb = map(basis,(L,R,G))
    if any(len(b)!=d for b in (lb,rb,gb)):
        return None
    A,B,C = [solve_coordinates(b,v) for b,v in zip((lb,rb,gb),(L,R,G))]
    slices = [tuple(reduce(xor,(c for a,b,c in zip(A,B,C) if a>>i&1 and b>>j&1),0)
                    for j in range(d)) for i in range(d)]
    I = tuple(1<<i for i in range(d))
    if len(basis(slices[0]))!=d:
        return None
    inv0 = solve_coordinates(slices[0],I)
    normalized = [tuple(apply(h,v) for v in inv0) for h in slices]
    for M in normalized[1:]:
        orbit = [1]
        for _ in range(d):
            orbit.append(apply(M,orbit[-1]))
        if len(basis(orbit[:-1]))!=d:
            continue
        f = (1<<d) | solve_coordinates(orbit[:-1],[orbit[-1]])[0]
        if not irreducible(f,d):
            continue
        if not all(all(apply(M,h[j])==apply(h,M[j]) for j in range(d)) for h in normalized):
            return None
        assert len(basis(sum(v << (d*j) for j,v in enumerate(h)) for h in normalized))==d
        return f
    return None


def main():
    data = json.loads((ROOT/"artifacts/giant_tensor_20261201/compact_tensors.json").read_text())
    for name,d,chunk in [("R6_99T_0",24,99),("R951_1134T_0",12,42),("R959_1470T_0",12,42)]:
        raw = data[name]["terms"]
        rows = [(int(l[1],16),int(r[1],16),int(c,16)) for l,r,c in raw]
        blocks = [rows[i:i+chunk] for i in range(0,len(rows),chunk)]
        ls = Counter(basis(z[0] for z in blk) for blk in blocks)
        rs = Counter(basis(z[1] for z in blk) for blk in blocks)
        results = [recognize(blk,d) for blk in blocks]
        if len(blocks) > 1:
            pair_ranks = Counter(len(basis(u+v)) for u,v in combinations(ls,2))
            print(name,"all_left_rank",len(basis(w for u in ls for w in u)),
                  "pairwise_left_union_ranks",dict(pair_ranks),
                  "shared_across_left_and_right",len(set(ls) & set(rs)))
        print(name,"blocks",len(results),"field_isotopes",sum(f is not None for f in results),
              "distinct_left_spaces",len(ls),"distinct_right_spaces",len(rs),
              "largest_left_group",max(ls.values()),"largest_right_group",max(rs.values()),
              "first_witness_polynomial",hex(results[0]) if results[0] else None)


if __name__=="__main__":
    main()
