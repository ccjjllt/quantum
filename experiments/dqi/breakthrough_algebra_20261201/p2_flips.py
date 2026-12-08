"""Explore C25 rank-preserving three-row moves inside the current row support.

The sole interacting triple in each consecutive five-row site is (0,1,4).
Enumerate its full 7-coordinate Grassmannian, then check all combinations
of compatible rows from the Cartesian product of the five site graphs.
"""
from collections import Counter
from itertools import combinations, product
import json
from p2_cubic import ROOT, apply, basis, bits, rank, solve_coordinates, span, xors


def grassmann3(n):
    for pivots in combinations(range(n),3):
        choices = [span([1<<j for j in range(i+1,n) if j not in pivots]) for i in pivots]
        for rows in product(*choices):
            yield tuple((1<<i) | x for i,x in zip(pivots,rows))


def alternatives(triple):
    flat = [u for row in triple for u in row]
    B = basis(flat)
    assert len(B) == 7
    coords = solve_coordinates(B,flat)
    triples = list(zip(coords[::3],coords[1::3],coords[2::3]))
    monomials = list(combinations(range(7),3))
    triples_index = {m:i for i,m in enumerate(monomials)}
    pairs_index = {m:i for i,m in enumerate(combinations(range(7),2))}

    def volume(row):
        return xors(1<<triples_index[tuple(sorted((i,j,k)))]
                    for i in bits(row[0]) for j in bits(row[1]) for k in bits(row[2])
                    if i != j and j != k and i != k)

    # Compute the seven direction-contractions in packed 2-form coordinates.
    slices = [[1<<pairs_index[tuple(k for k in m if k != j)] if j in m else 0
               for m in monomials] for j in range(7)]
    def contraction_rank(form):
        return rank(xors(a[i] for i in bits(form)) for a in slices)

    target = xors(volume(t) for t in triples)
    planes = {volume(g):g for g in grassmann3(7)}
    assert len(planes) == 11811
    candidates = {v for v in planes if contraction_rank(v ^ target) <= 6}
    assert len(candidates) == 48
    found = set()
    for a,b in combinations(candidates,2):
        c = target ^ a ^ b
        if c in candidates:
            found.add(tuple(sorted((a,b,c))))
    assert len(found) == 4
    return [[tuple(apply(B,v) for v in planes[vol]) for vol in sol] for sol in found]


def check(name, raw):
    rows = [(a,b,c<<18) for a,b,c in raw]
    projections = {}
    for g in range(5):
        start = 5*g
        three = [rows[start+i] for i in (0,1,4)]
        for choice,triple in enumerate(alternatives(three)):
            option = triple + [rows[start+2],rows[start+3]]
            for row in option:
                # The seven nonzero parity masks uniquely identify a row plane.
                key = tuple(sorted(span(row)))[1:]
                old_g, choices = projections.setdefault(key,(g,set()))
                assert old_g == g
                choices.add(choice)
    assert len(projections) == 70
    for k in (2,3):
        histogram = Counter()
        for seq in combinations(projections,k):
            allowed = {}
            for plane in seq:
                g, choices = projections[plane]
                allowed[g] = allowed.get(g, choices) & choices
            if not all(allowed.values()):
                continue
            n = rank(u for plane in seq for u in plane)
            if n < 3*k:
                assert k == 3 and n == 7 and len(allowed) == 1
            histogram[n] += 1
        assert histogram == ({6:2145} if k==2 else {7:20,9:37980})
        print(name,k,"compatible distinct row subsets",dict(histogram))
    print(name,"support-preserving 3-row flip component",4**5,"states")


def c198_pair_component(raw):
    rows = [(a,b,w<<72) for a,b,w in raw]
    planes = [set(span(row)) - {0} for row in rows]

    def pair_options(r,s):
        B = basis(r+s)
        assert len(B) == 5
        cs = solve_coordinates(B,r+s)
        ix = {p:i for i,p in enumerate(combinations(range(5),3))}
        def volume(triple):
            return xors(1<<ix[tuple(sorted((i,j,k)))] for i in bits(triple[0])
                        for j in bits(triple[1]) for k in bits(triple[2])
                        if i != j and i != k and j != k)
        target = volume(cs[:3]) ^ volume(cs[3:])
        cubes = {volume(g):g for g in grassmann3(5)}
        options = [set(span([apply(B,z) for z in g])) - {0}
                   for f,g in cubes.items() if f^target in cubes]
        assert len(options) == 20
        return options

    seen = set()
    family = []
    for i,row in enumerate(rows):
        if i in seen:
            continue
        mates = [j for j in range(i+1,len(rows)) if planes[i] & planes[j]]
        assert len(mates) <= 1
        if mates:
            j, = mates
            assert j not in seen
            seen.add(j)
            family.append(pair_options(row,rows[j]))
        else:
            family.append([planes[i]])
    overlaps = Counter(len(a & b) for g,h in combinations(family,2) for a in g for b in h)
    assert len(seen) == 9 and overlaps == {0:62910}
    print("C198 both guards active, pair-flip family sizes",dict(Counter(map(len,family))),
          "cross-family checks",dict(overlaps),"rank-preserving states",10**9)


if __name__ == "__main__":
    data = json.loads((ROOT/"artifacts/deep_goldmine_20261201/live_ccz_shot0_tensors.json").read_text())
    for name in ("C25_A","C25_B"):
        check(name,data[name]["triples"])

    c198_pair_component(data["C198_CCZ"]["triples"])
