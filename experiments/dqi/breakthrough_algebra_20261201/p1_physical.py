"""Certify polynomial-multiplication coordinates of extracted DQI tensor windows.

Only the compact JSON is read. Each chunk's right coordinate becomes a GF(4096)
word; a single vector parity accounts for all relations among those words.
"""
import json
from functools import reduce
from operator import xor
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared_scalar_rank"))
from recognize import apply, basis, irreducible
from single_product import solve_coordinates

D = 12
I = tuple(1 << i for i in range(D))


def compose(a, b):
    return tuple(apply(a, x) for x in b)


def inv(a):
    return tuple(solve_coordinates(a, I))


def inspect(name, raw):
    terms = [(int(l[1], 16), int(r[1], 16), int(g, 16)) for l, r, g in raw]
    assert not any(l[0] or r[0] for l, r, _ in raw)
    blocks = [terms[i:i+42] for i in range(0, len(terms), 42)]
    left = basis(l for l, _, _ in blocks[0]) + basis(l for l, _, _ in blocks[1])
    assert len(basis(left)) == 24
    rights = [basis(r for _, r, _ in b) for b in blocks]
    outs = [basis(g for _, _, g in b) for b in blocks]
    assert len(basis(x for o in outs for x in o)) == D * len(blocks)
    # Express last lane's right coordinates as sums of one coordinate per lane.
    relation = solve_coordinates(sum(rights[:-1], ()), rights[-1])
    relation = [[(v >> (i * D)) & 4095 for v in relation] for i in range(len(blocks)-1)]
    rb = [[apply(r, x) for x in rel] for r, rel in zip(rights, relation)] + [rights[-1]]
    assert all(len(basis(r)) == D for r in rb)
    assert all(reduce(xor, v) == 0 for v in zip(*rb))
    all_slices = []
    for block, right, out in zip(blocks, rb, outs):
        L, R, G = zip(*block)
        L, R, G = [solve_coordinates(b, t) for b, t in zip((left, right, out), (L,R,G))]
        slices = [tuple(reduce(xor, (g for l,r,g in zip(L,R,G) if (l>>a)&(r>>j)&1),0)
                        for j in range(D)) for a in range(2*D)]
        normalization = inv(next(s for s in slices if any(s)))
        all_slices.append([compose(normalization, s) for s in slices])
    p, q = all_slices[:2]
    assert p[0] == q[D] == I and not any(any(s) for s in p[D:] + q[:D])
    # First lane's matrices are the regular representation of a field, since
    # its 12-dimensional slice span commutes with an irreducible matrix.
    for h in p:
        orbit = [1]
        for i in range(D):
            orbit.append(apply(h, orbit[-1]))
        if len(basis(orbit[:-1])) != D:
            continue
        modulus = (1 << D) ^ solve_coordinates(orbit[:-1], orbit[-1:])[0]
        if irreducible(modulus, D):
            break
    else:
        raise ValueError("irreducible field generator missing")
    slopes = []
    for slices in all_slices:
        for s in slices:
            assert compose(h,s) == compose(s,h)
        assert slices[:D] == [compose(slices[0], t) for t in p[:D]]
        assert slices[D:] == [compose(slices[D], t) for t in q[D:]]
        c0, c1 = slices[0], slices[D]
        slopes.append(apply(compose(inv(c0),c1),1) if any(c0) else None)
    assert len(set(slopes)) == len(blocks)
    # The normalized right words span the full zero-sum hyperplane. Projective
    # RS evaluation of degree <= lanes-2 differs from it by nonzero per-lane
    # weights. Rescale the independent outputs along with those right words.
    return dict(round=name, lanes=len(blocks), d=len(blocks)-2, modulus=hex(modulus),
                left_slices_per_lane=2*D, right_basis_columns_per_slice=D,
                matrix_entries_checked=len(blocks)*2*D*D*D,
                distinct_projective_slopes=len(set(slopes)))


if __name__ == "__main__":
    source = ROOT / "artifacts/giant_tensor_20261201/compact_tensors.json"
    data = json.loads(source.read_text())
    for name in ["R951_1134T_0", "R959_1470T_0"]:
        print(json.dumps(inspect(name,data[name]["terms"])))
