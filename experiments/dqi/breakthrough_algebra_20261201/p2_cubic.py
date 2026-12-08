"""Exact compact-shot cubic checks. Run this directly with Python 3.12.

Tables in p2_c25_masks.json give five GF(4) sites per C25 window. Each site's
four output masks are evaluated on the archived 12-coordinate W dual. Cost
units in this file are CCZ gates. No binary decoder is loaded.
"""
from collections import Counter
from functools import reduce
from itertools import combinations
from operator import xor
from pathlib import Path
import json
import random
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "shared_scalar_rank"))
from recognize import apply, basis, recognize
from single_product import solve_coordinates


def rank(words):
    pivots = {}
    for v in words:
        while v:
            p = v.bit_length()
            if p not in pivots:
                pivots[p] = v
                break
            v ^= pivots[p]
    return len(pivots)


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def xors(words):
    return reduce(xor, words, 0)


def span(b):
    terms = [0]
    for v in b:
        terms += [u ^ v for u in terms]
    return terms


def exterior_pair(x, y, n):
    return xors(y << (n * j) for j in bits(x)) ^ xors(x << (n * j) for j in bits(y))


def contractions(rows, n):
    """Packed alternating matrices obtained by contraction in every coordinate."""
    outputs = [0] * n
    for a, b, c in rows:
        for u, v, w in [(a,b,c), (b,c,a), (c,a,b)]:
            matrix = exterior_pair(v, w, n)
            for i in bits(u):
                outputs[i] ^= matrix
    return outputs


def polar_rank(matrix, n):
    mask = (1 << n) - 1
    return rank((matrix >> (n*i)) & mask for i in range(n))


def compress(rows):
    flat = [v for row in rows for v in row]
    b = basis(flat)
    cs = solve_coordinates(b, flat)
    return list(zip(cs[::3], cs[1::3], cs[2::3])), len(b)


def linear_transform(xs, ys):
    # Independent source columns with specified images. Check every relation.
    ids = []
    for i, x in enumerate(xs):
        if rank([xs[j] for j in ids] + [x]) > len(ids):
            ids.append(i)
    src = [xs[i] for i in ids]
    dst = [ys[i] for i in ids]

    def mapped(z):
        return apply(dst, solve_coordinates(src, [z])[0])

    assert all(mapped(x) == y for x,y in zip(xs,ys,strict=True))
    return mapped


def normalized(terms, n):
    """The field acts on the third covector space in its canonical RREF basis."""
    A,B,C = [solve_coordinates(basis(v),v) for v in zip(*terms)]
    slices = [[xors(c for a,b,c in zip(A,B,C) if a >> i & b >> j & 1)
               for j in range(n)] for i in range(n)]
    inv = solve_coordinates(slices[0], [1 << j for j in range(n)])
    return [tuple(apply(m,v) for v in inv) for m in slices]


def normal_form(name, original, sites):
    terms, first = [], []
    X,Y,A,U,R = [],[],[],[],[]
    for g in sites:
        x,y,u,v,a,b = g["input_xyuvab"]
        P,Q,S,T = g["output_UVRS"]
        X.extend((x,y))
        Y.extend((u,v))
        A.extend((a,b))
        U.extend((P,Q))
        R.extend((S,T))
        lane = [(a,x,P), (b,y,P), (a,y,P^Q), (b,x,Q)]
        first.extend(lane)
        terms.extend(lane + [(a,u,S), (b,v,S), (a,v,S^T), (b,u,T),
                             (x,v,P^Q^T), (y,u,P^Q^T)])
    assert [rank(t) for t in (X,Y,A,U,R)] == [6]*5
    assert rank(X+Y+A) == 18 and rank(U+R) == 12
    linear_transform(Y, X)
    linear_transform(R, U)
    J = linear_transform(U, [z for p,q in zip(U[::2],U[1::2]) for z in (p^q,p)])
    assert all(J(J(u)) ^ J(u) ^ u == 0 for u in U)
    mod = recognize(first, 6)
    assert mod is not None
    B = basis(U)
    jcols = solve_coordinates(B, [J(u) for u in B])
    assert all(apply(M,jcols[j]) == apply(jcols,M[j])
               for M in normalized(first,6) for j in range(6))
    lifted = [(u,v,w<<18) for u,v,w in terms]
    assert contractions(lifted,30) == contractions(original,30)

    # With disjoint W variables all lower-degree residue is quadratic
    # x_i*w_j from the repeated x_i in the two input parities.
    correction = [0]*18
    for u,v,w in terms + [(a,b,c>>18) for a,b,c in original]:
        for i in bits(u & v):
            correction[i] ^= w
    print(name, "normal form OK, degree-six field polynomial",hex(mod),
          "quadratic repair, W-mask for x_0..17", correction)
    return correction


def local_search(name, rows):
    bivectors = [exterior_pair(u,v,30) for row in rows for u,v in combinations(row,2)]
    assert rank(bivectors) == len(bivectors) == 75
    for k in range(2,6):
        small = 0
        min_dim = 30
        for subset in combinations(rows,k):
            n = rank(v for row in subset for v in row)
            min_dim = min(min_dim, n)
            if n > 3*(k-1):
                continue
            small += 1
            reduced, dim = compress(subset)
            assert k == 5 and n in (10,12) and dim == n
            slices = contractions(reduced,n)
            assert rank(slices) == n
            rank2 = sum(polar_rank(c,n) == 2 for c in span(slices))
            assert (n == 10 and rank2 == 0) or (n == 12 and rank2 in (0,4))
        print(name,k,"rows, minimum support",min_dim,"histogram checks",small)
    assert small == 12


def main():
    captures = json.loads((ROOT/"artifacts/deep_goldmine_20261201/live_ccz_shot0_tensors.json").read_text())
    coordinates = json.loads((HERE/"p2_c25_masks.json").read_text())
    for name, tensor in captures.items():
        terms = tensor["triples"]
        n = tensor["duv"] + tensor["dw"]
        rows = [(u,v,w<<tensor["duv"]) for u,v,w in terms]
        slices = contractions(rows,n)
        rng = random.Random(20261201)
        sample = [apply(slices,rng.getrandbits(n)) for _ in range(9)]
        assert rank(sample) == 9
        total = sum(polar_rank(c,n) for c in span(sample))
        bound = (4*total + 7*512 - 1) // (7*512)
        print(name, "concise dimension", rank(slices), "CCZ interval", (bound,len(rows)),
              "condition counts", dict(Counter(tensor["cb_list"])))
        if name in coordinates:
            normal_form(name, rows, coordinates[name])
            local_search(name, rows)
        elif name == "C198_CCZ":
            left, right = terms[:99], terms[99:]
            assert len(set(tensor["cb_list"][:99])) == len(set(tensor["cb_list"][99:])) == 1
            assert tensor["cb_list"][0] != tensor["cb_list"][99]
            for j in range(3):
                print("slot",j, "ranks",
                      [rank(v[j] for v in s) for s in (left,right,terms)])
            fields = [recognize(t,24) for t in (left,right)]
            assert all(fields)
            # Both codomains use the same canonical RREF basis of V.
            assert basis(v for _,v,_ in left) == basis(v for _,v,_ in right)
            matrices = [normalized([(u,w,v) for u,v,w in t],24) for t in (left,right)]
            packed = [[sum(v<<(24*j) for j,v in enumerate(m)) for m in ms] for ms in matrices]
            union = rank(packed[0]+packed[1])
            assert [rank(p) for p in packed] == [24,24] and union == 36
            matches = len({v for _,v,_ in left} & {v for _,v,_ in right})
            print("field polynomials", [hex(f) for f in fields], "intersection dimension",48-union,
                  "shared individual V masks",matches)
        else:
            f = recognize(terms,24)
            assert f
            print("combined shot-zero field polynomial",hex(f))

    # Three scalar choices for Tr_F4(a(xw+yz)). Verify the block on the eight
    # payload coordinates has rank 8 each time. Basis 1,t with t^2=t+1.
    def mul(x,y):
        z = (x if y&1 else 0) ^ ((x<<1) if y&2 else 0)
        return z ^ (7 if z&4 else 0)
    for a in (1,2,3):
        M = [0]*8
        for offset in (0,4):
            for i in range(2):
                for j in range(2):
                    if mul(a,mul(1<<i,1<<j)) >> 1:  # absolute trace is the high bit
                        s,t = offset+i,offset+2+j
                        M[s] |= 1<<t
                        M[t] |= 1<<s
        assert rank(M) == 8
    print("shared GF(4) phase pair: three contractions of rank 8")


if __name__ == "__main__":
    main()

