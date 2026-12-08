"""Clean batched GF(16) and GF(4096) multiplication with seven-word Fourier packing.

Coordinates are little-endian polynomial bits. GF(16) uses X^4+X+1,
GF(4096) uses hw31.euclid.MOD (0x1053). Right/output words are concatenated
in ascending order. --masks prints every integer (alpha,beta,gamma) triple.
"""
import argparse
import json
from functools import cache, reduce
from operator import xor

from single_product import carryless, euclid, poly_remainder, solve_coordinates


FREQUENCIES = (0, 1, 2, 3, 10, 12, 13)
OUTPUT_FREQUENCIES = (8, 9, 10, 7, 12, 13, 0)


def mul16(a, b):
    return poly_remainder(carryless(a, b), 0x13)


def apply(columns, value):
    return reduce(xor, (columns[i] for i in euclid.indices(value)), 0)


def pullback(images, mask):
    return sum(((v & mask).bit_count() % 2) << i for i, v in enumerate(images))


def pow16(x, n):
    result = 1
    while n:
        if n & 1:
            result = mul16(result, x)
        x = mul16(x, x)
        n >>= 1
    return result


@cache
def fourier16():
    # A primitive fifteenth root of unity. In characteristic two, 1/15 = 1.
    zeta = [pow16(2, i) for i in range(15)]
    assert len(set(zeta)) == 15
    powers = [1, 2, 4, 8]
    twists = []
    for i, d in enumerate(OUTPUT_FREQUENCIES):
        hits = [(j, c) for j, x in enumerate(FREQUENCIES) for c, h in enumerate(powers)
                if (x + h) % 15 == d]
        assert len(hits) == 1 and hits[0][0] == i
        twists.append(hits[0][1])
    table = []
    for t in range(15):
        trace_values = [reduce(xor, (pow16(mul16(zeta[t], 1 << i), h) for h in powers))
                        for i in range(4)]
        assert all(x in (0, 1) for x in trace_values)
        alpha = sum(v << i for i, v in enumerate(trace_values))
        images = [mul16(zeta[(t*x) % 15], pow16(1 << i, 1 << c))
                  for x, c in zip(FREQUENCIES, twists) for i in range(4)]
        for bit in range(4):
            beta = pullback(images, 1 << bit)
            gamma = sum(pow16(mul16(zeta[(-t*d) % 15], 1 << bit), 1 << ((-c) % 4))
                        << (4*j) for j, (d, c) in enumerate(zip(OUTPUT_FREQUENCIES, twists)))
            table.append((alpha, beta, gamma))
    return tuple(table)


def table4():
    # Each pair stores (input form on both operands, output direction).
    return ((1, 3), (2, 1), (3, 2))


@cache
def single16():
    # GF(16) as a quadratic over GF(4); solve the nine output directions in
    # the requested polynomial basis by composing quadratic Karatsuba twice.
    z = pow16(2, 5)
    basis = [1, z, 2, mul16(2, z)]
    coord = solve_coordinates(basis, [1, 2, 4, 8])
    # y = 2 has y^2 = A + B*y over GF(4).
    relation = apply(coord, mul16(2, 2))
    small = [apply(basis[:2], i) for i in range(4)]
    result = []
    for h, w in table4():
        gamma = small[w]
        for form, out in (
            (h, gamma ^ mul16(2, gamma)),
            (h << 2, mul16(gamma, small[relation & 3] ^ mul16(2, small[(relation >> 2) ^ 1]))),
            (h | (h << 2), mul16(2, gamma)),
        ):
            mask = pullback(coord, form)
            result.append((mask, mask, out))
    return tuple(result)


@cache
def crt12():
    # Embed the explicit GF(16) model used by fourier16 in the DQI field.
    root = next(x for x in range(2, 4096) if euclid.power(x, 4) ^ x ^ 1 == 0)
    basis16 = [euclid.power(root, j) for j in range(4)]
    small16 = [apply(basis16, i) for i in range(16)]
    z = euclid.power(root, 5)
    basis4 = [1, z]
    small4 = [apply(basis4, i) for i in range(4)]
    dictionary = {2: {v: i for i, v in enumerate(small4)},
                  4: {v: i for i, v in enumerate(small16)}}
    roots = []
    used = set(small4)
    for u in small16:
        if u not in used:
            roots.append(u)
            used.update([u, euclid.power(u, 4)])
    # The None node at infinity evaluates the highest homogeneous coefficient.
    points = [(2, u) for u in small4] + [(2, None)] + [(4, u) for u in roots[:3]]
    basis22 = [euclid.mul(1 << j, b) for j in range(11) for b in basis4]
    inputs = solve_coordinates(basis22[:12], [1 << i for i in range(12)])
    def evaluate(coeff, degree, width, u):
        if u is None:
            return (coeff >> (2*degree)) & 3
        value = 0
        for j in reversed(range(degree+1)):
            value = euclid.mul(value, u) ^ small4[(coeff >> (2*j)) & 3]
        return dictionary[width][value]
    evaluations = []
    for width, point in points:
        evaluations.append([evaluate(word, 5, width, point) for word in inputs])
    residues = [0] * 22
    offset = 0
    for width, point in points:
        for i in range(22):
            residues[i] |= evaluate(1 << i, 10, width, point) << offset
        offset += width
    assert offset == 22
    inverse = solve_coordinates(residues, [1 << i for i in range(22)])
    decoded = [apply(basis22, v) for v in inverse]
    params = []
    offset = 0
    for (width, _), images in zip(points, evaluations):
        params.append((width, images, decoded[offset:offset+width]))
        offset += width
    return params


@cache
def seven12():
    out = []
    for width, images, gamma_columns in crt12():
        if width == 2:
            local = [(h, h << (2*j), w << (2*j)) for j in range(7) for h, w in table4()]
        else:
            local = fourier16()
        lifted = [pullback(images, mask) for mask in range(1 << width)]
        decoded = [apply(gamma_columns, mask) for mask in range(1 << width)]
        width_mask = (1 << width)-1
        for a, b, g in local:
            beta = sum(lifted[(b >> (width*j)) & width_mask] << (12*j) for j in range(7))
            gamma = sum(decoded[(g >> (width*j)) & width_mask] << (12*j) for j in range(7))
            out.append((lifted[a], beta, gamma))
    return tuple(out)


@cache
def single12():
    return tuple((h, h, w) for h, w in euclid.tower_terms())


def block_terms(bits, k):
    batched, single = (fourier16, single16) if bits == 4 else (seven12, single12)
    out = []
    blocks, extra = divmod(k, 7)
    for b in range(blocks):
        offset = 7*b*bits
        out.extend((a, v << offset, w << offset) for a, v, w in batched())
    for j in range(7*blocks, 7*blocks + extra):
        offset = j*bits
        out.extend((a, v << offset, w << offset) for a, v, w in single())
    return out


def verify(bits, k, table):
    modulus = {4: 0x13, 12: euclid.MOD}[bits]
    for i in range(bits):
        cols = [0] * (bits*k)
        for a, b, c in table:
            if a & (1 << i):
                for j in euclid.indices(b):
                    cols[j] ^= c
        for j, actual in enumerate(cols):
            word, local = divmod(j, bits)
            assert actual == poly_remainder(1 << (i+local), modulus) << (bits*word), (i, j)
    assert all(a and b and c for a, b, c in table)


def verify_all_scalars(bits, k, table):
    """Bit a of each entry is the matrix coefficient for the actual scalar value a."""
    q = 1 << bits
    modulus = {4: 0x13, 12: euclid.MOD}[bits]
    ones = (1 << q)-1
    planes = [(ones // ((1 << (1 << i)) + 1)) << (1 << i) for i in range(bits)]
    def truth(mask):
        return apply(planes, mask)
    active = {a: truth(a) for a, _, _ in table}
    n = bits*k
    matrix = [[0]*n for _ in range(n)]
    for a, b, g in table:
        toggle = active[a]
        outputs = list(euclid.indices(g))
        for j in euclid.indices(b):
            column = matrix[j]
            for h in outputs:
                column[h] ^= toggle
    # Independent reference: scalar loop, polynomial reduction, and byte packing.
    expected = [[0]*bits for _ in range(bits)]
    for j in range(bits):
        values = [poly_remainder(scalar << j, modulus) for scalar in range(q)]
        for h in range(bits):
            sequence = bytearray((q+7)//8)
            for scalar, value in enumerate(values):
                sequence[scalar//8] |= ((value >> h)&1) << (scalar%8)
            expected[j][h] = int.from_bytes(sequence, "little")
    for j, column in enumerate(matrix):
        lane, bit = divmod(j,bits)
        assert column == [0]*(bits*lane) + expected[bit] + [0]*(n-bits*(lane+1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--masks", nargs=2, type=int, metavar=("M", "K"))
    parser.add_argument("--all-scalars", action="store_true",
                        help="also enumerate all scalar values in bit-parallel matrix checks")
    args = parser.parse_args()
    if args.masks:
        m, k = args.masks
        if m not in (4, 12) or k < 1:
            parser.error("M must be 4 or 12, and K must be positive")
        table = block_terms(m, k)
        verify(m, k, table)
        if args.all_scalars:
            verify_all_scalars(m,k,table)
        print(json.dumps(table, separators=(",", ":")))
        return
    for m, single, pack in [(4, 9, 60), (12, 42, 285)]:
        pairs = 0
        for k in range(1, 36):
            table = block_terms(m, k)
            verify(m, k, table)
            assert len(table) == (k//7)*pack + (k%7)*single
            if args.all_scalars:
                verify_all_scalars(m,k,table)
            pairs += m*m*k
        print(f"m={m} k=1..35 ordered_basis_pairs={pairs} R(7)<={pack} R(35)<={5*pack} "
              f"enumerated_scalars_per_k={(1 << m) if args.all_scalars else 0}")


if __name__ == "__main__":
    main()
