"""Certify and optionally emit the 696-term physical substitutions for two KMB windows.

--kmx-site {1,2} emits a literal KMX operation stream. --emit-site emits JSON. Apply all quadratic and affine shears
in the input frame, then the original X and CX gates in their original order.
Bit q in every hexadecimal mask denotes physical wire q.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
import zipfile

import numpy as np

from fourier import apply, block_terms, pullback
from single_product import euclid, poly_remainder, solve_coordinates


DIGEST = "3fb3bafb43fe78f55c2d3f8b8ca996dd20738f177992cef3fca227b481ffcc0f"
# Zero-based, end-exclusive KMB operation offsets. Selected by the two
# first-CCX locations in the independent shared-scalar census.
SITES = [(97596053, 97641069, 44189, 113), (105070471, 105128533, 57237, 111)]
COUNT = 714
Q = 900
WIRE_MASK = (1 << Q) - 1
I12 = tuple(1 << j for j in range(12))


def window(stream, site):
    start, end, cx, x = SITES[site-1]
    stream.seek(104)
    targets = {}
    while packet := stream.read(16):
        kind, size = struct.unpack("<QQ", packet)
        if kind == 1:
            raw = stream.read(size)
            prior = np.bincount(np.frombuffer(raw, np.uint8)[:start], minlength=256)
            assert int(prior[129]) == int(prior[1])  # outside every conditional region
            codes = raw[start:end]
            counts = Counter(codes)
            assert counts == {33: cx, 49: COUNT, 17: x}
        elif 2 <= kind <= 7:
            arity = 3 if kind <= 4 else 2 if kind <= 6 else 1
            skip = sum(int(v) for i, v in enumerate(prior) if (i & 48) >> 4 == arity)
            take = sum(v for i, v in counts.items() if (i & 48) >> 4 == arity)
            stream.seek(4*skip, 1)
            targets[kind] = iter(struct.unpack(f"<{take}I", stream.read(4*take)))
            stream.seek(size-4*(skip+take), 1)
            if kind == 7:
                break
        else:
            stream.seek(size, 1)
    columns = {49: (2, 3, 4), 33: (5, 6), 17: (7,)}
    return [(op, tuple(next(targets[j]) for j in columns[op])) for op in codes]


def extract(ops):
    # Give each CCX monomial its own independent symbol. Any such symbol
    # reaching another control is an obstruction to this one-layer extraction.
    state = [1 << j for j in range(Q)]
    left, right = [], []
    for op, wires in ops:
        if op == 33:
            s, t = wires
            state[t] ^= state[s]
        elif op == 17:
            state[wires[0]] ^= 1 << Q
        else:
            a, b, t = wires
            assert (state[a] | state[b]) >> (Q+1) == 0
            left.append(state[a])
            right.append(state[b])
            state[t] ^= 1 << (Q+len(left))
    # Move all nonlinear insertions to the window entrance. Translations
    # do not affect propagation of differences, so this uses just CX.
    directions = [v >> (Q+1) for v in state]
    for op, wires in reversed(ops):
        if op == 33:
            s, t = wires
            directions[t] ^= directions[s]
    for covector in left + right:
        assert apply(directions, covector & WIRE_MASK) == 0
    gamma = [sum(((v >> r) & 1) << q for q, v in enumerate(directions)) for r in range(COUNT)]
    return left, right, gamma


def independent(values):
    pivots = {}
    selected = []
    for original in values:
        v = original
        while v:
            p = v.bit_length()-1
            if p not in pivots:
                pivots[p] = v
                selected.append(original)
                break
            v ^= pivots[p]
    return selected


def matrix_slices(a, b, c):
    result = [[0]*12 for _ in range(12)]
    for x, y, z in zip(a, b, c):
        for i in euclid.indices(x):
            for j in euclid.indices(y):
                result[i][j] ^= z
    return result


def compose(T, U):
    return [apply(T, x) for x in U]


def flat(matrix):
    return sum(x << (12*j) for j, x in enumerate(matrix))


def embedding(poly):
    assert all(poly_remainder(poly, f) for d in range(1, 7) for f in range(1 << d, 2 << d))
    for root in range(2, 4096):
        powers = [1]
        for _ in range(12):
            powers.append(euclid.mul(powers[-1], root))
        if apply(powers, poly) == 0:
            return powers[:12]
    raise ValueError("missing field embedding")


def certificate(ops):
    left, right, gammas = extract(ops)
    assert all(v >> Q == 0 for v in left)
    right_linear = [v & WIRE_MASK for v in right]
    lb = independent(left)
    left_codes = solve_coordinates(lb, left)
    assert len(lb) == 12 and len(independent(lb+right_linear)) == 216
    assert len(independent(gammas)) == 204
    right_bases, output_maps, input_maps = [], [], []
    old = []
    correction = [0]*12
    common = None
    for lane in range(17):
        sl = slice(42*lane, 42*(lane+1))
        rb = independent(right_linear[sl])
        gb = independent(gammas[sl])
        assert len(rb) == len(gb) == 12
        b = solve_coordinates(rb, right_linear[sl])
        c = solve_coordinates(gb, gammas[sl])
        slices = matrix_slices(left_codes[sl], b, c)
        inverse = solve_coordinates(slices[0], I12)
        normalized = [compose(t, inverse) for t in slices]
        powers = [I12]
        for _ in range(12):
            powers.append(compose(normalized[2], powers[-1]))
        pf = [flat(t) for t in powers[:-1]]
        poly = 4096 | solve_coordinates(pf, [flat(powers[-1])])[0]
        scalar_coeff = solve_coordinates(pf, [flat(t) for t in normalized])
        if common is None:
            common = (poly, scalar_coeff)
            embed = embedding(poly)
            from_standard = solve_coordinates(embed, I12)
        assert common == (poly, scalar_coeff)
        # v, T v, ... is a field basis of the output module (v=1).
        field_basis = [t[0] for t in powers[:-1]]
        input_maps.append(compose(embed, solve_coordinates(field_basis, slices[0])))
        output_maps.append(compose(gb, compose(field_basis, from_standard)))
        right_bases.extend(rb)
        for a, y, g, affine in zip(left_codes[sl], b, gammas[sl], right[sl]):
            old.append((a, y << (12*lane), g))
            if affine >> Q:
                for i in euclid.indices(a):
                    correction[i] ^= g
    left_map = compose(embed, scalar_coeff)
    compact = []
    for a, b, g in block_terms(12, 17):
        input_word = sum(pullback(cols, (b >> (12*j)) & 4095) << (12*j)
                         for j, cols in enumerate(input_maps))
        out = 0
        for j, cols in enumerate(output_maps):
            out ^= apply(cols, (g >> (12*j)) & 4095)
        compact.append((pullback(left_map, a), input_word, out))
    assert len(compact) == 696
    # Compare all 12 x 204 coefficients, as full 900-bit physical directions.
    def coefficients(table):
        cols = [[0]*204 for _ in range(12)]
        for a, b, g in table:
            for i in euclid.indices(a):
                for j in euclid.indices(b):
                    cols[i][j] ^= g
        return cols
    assert coefficients(old) == coefficients(compact)
    physical = [(apply(lb, a), apply(right_bases, b), g) for a, b, g in compact]
    assert all(a and b and g and a != b for a, b, g in physical)
    # All output directions are linear combinations of the orthogonal original
    # directions checked by extract. Compare lifted covectors with source coordinates.
    assert solve_coordinates(lb, [a for a, b, g in physical]) == [a for a, b, g in compact]
    assert solve_coordinates(right_bases, [b for a, b, g in physical]) == [b for a, b, g in compact]
    affine = [(a, g) for a, g in zip(lb, correction) if g]
    return physical, affine, common, sum(v >> Q for v in right)


def synthesize(a, b, g):
    """Conjugate a single CCX (or CX if b=0) by a reversible linear basis change."""
    t = (g & -g).bit_length()-1
    et = 1 << t
    setup = [(t, j) for j in euclid.indices(g ^ et)]
    assert (a & g).bit_count() % 2 == (b & g).bit_count() % 2 == 0
    la, lb = a & ~et, b & ~et
    p = (la & -la).bit_length()-1
    ep = 1 << p
    setup.extend((j, p) for j in euclid.indices(la ^ ep))
    if lb & ep:
        lb ^= la ^ ep
    q = None
    if b:
        choices = lb & ~ep
        assert choices
        q = (choices & -choices).bit_length()-1
        setup.extend((j, q) for j in euclid.indices(lb ^ (1 << q)))
    # Propagate the two middle-gate input covectors and the target direction
    # back through the actual list. This certifies the chosen physical pivots.
    l, r, direction = ep, 0 if q is None else 1 << q, et
    for src, dst in reversed(setup):
        if l & (1 << dst):
            l ^= 1 << src
        if r & (1 << dst):
            r ^= 1 << src
        if direction & (1 << src):
            direction ^= 1 << dst
    assert (l, r, direction) == (a, b, g)
    return setup, (p, t) if q is None else (p, q, t)


def literal_gates(ops, terms, affine):
    for a, b, g in terms + [(a, 0, g) for a, g in affine]:
        setup, center = synthesize(a, b, g)
        for qs in setup:
            yield "CX", qs
        yield ("CCX" if b else "CX"), center
        for qs in reversed(setup):
            yield "CX", qs
    for op, qs in ops:
        if op != 49:
            yield ("CX" if op == 33 else "X"), qs


def native_compare(ops, terms, affine, site, shots):
    import kickmix as km

    def circuit(gates):
        lines = (name + " " + " ".join(f"q{q}" for q in wires) for name, wires in gates)
        return km.Circuit("\n".join(lines))

    old = circuit(({49: "CCX", 33: "CX", 17: "X"}[op], qs) for op, qs in ops)
    new = circuit(literal_gates(ops, terms, affine))
    assert old.operation_statistics()["CCX"] == COUNT
    assert new.operation_statistics()["CCX"] == len(terms)
    wires = km.array([km.q(q) for q in range(Q)])
    inputs = np.random.default_rng(20261201 + site).integers(0, 2, (Q, shots), dtype=np.bool_)
    results = []
    for circ in (old, new):
        sim = km.Simulator(batch_size=shots, counting_operations=True, seed=1)
        sim.write_across_shots(wires, inputs)
        sim.do(circ)
        results.append(sim.read_across_shots(wires))
        assert not sim.read_phase_flipped_across_shots().any()
    assert np.array_equal(*results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission_zip", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--emit-site", type=int, choices=(1, 2))
    mode.add_argument("--kmx-site", type=int, choices=(1, 2))
    parser.add_argument("--native-shots", type=int, default=0, help="compare literal windows in Kickmix")
    args = parser.parse_args()
    if args.native_shots < 0:
        parser.error("native shot count must be nonnegative")
    with zipfile.ZipFile(args.submission_zip) as archive, archive.open("dqi.kmb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == DIGEST
        selected = args.emit_site or args.kmx_site
        for site in ([selected] if selected else [1, 2]):
            ops = window(stream, site)
            terms, affine, (poly, scalar), constants = certificate(ops)
            if args.native_shots:
                native_compare(ops, terms, affine, site, args.native_shots)
            if args.kmx_site:
                for op, qs in literal_gates(ops, terms, affine):
                    print(op, *(f"q{q}" for q in qs))
                continue
            gate_counts = Counter(op for op, qs in literal_gates(ops, terms, affine))
            assert gate_counts["CCX"] == len(terms)
            info = {"site": site, "native_shots": args.native_shots, "replacement_gate_counts": dict(gate_counts), "kmb_operation_range": SITES[site-1][:2],
                    "old_ccx": COUNT, "new_ccx": len(terms), "field_polynomial": hex(poly),
                    "common_scalar_basis": list(map(hex, scalar)), "affine_right_controls": constants,
                    "affine_shears": len(affine), "physical_basis_pairs": 12*204}
            if args.emit_site:
                info["input_frame_quadratic_shears"] = [list(map(hex, row)) for row in terms]
                info["input_frame_linear_shears"] = [list(map(hex, row)) for row in affine]
                info["subsequent_affine_skeleton"] = [["CX" if op == 33 else "X", *wires]
                                                      for op, wires in ops if op != 49]
            print(json.dumps(info, separators=(",", ":")))


if __name__ == "__main__":
    main()
