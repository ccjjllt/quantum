"""Check Tony Li's D16 parity products, and optionally field 1 in Konrad's 3fb3bafb KMB.

Run from anywhere with Python 3.12. Supply a path to dqi.kmb or its submission.zip
for the binary transport check. This performs local algebra only.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
from functools import reduce
import hashlib
import io
import itertools
import json
from operator import xor
from pathlib import Path
import struct
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[3]
PUBLIC = ROOT / "artifacts/public_sources"
TABLES = PUBLIC / "tonylica_d16/dqi/d16"
sys.path.insert(0, str(PUBLIC / "tonylica/dqi/dqi"))
from arithmetic import emit_product, masks

DIGEST = "3fb3bafb43fe78f55c2d3f8b8ca996dd20738f177992cef3fca227b481ffcc0f"


def basis(vectors):
    pivots = {}
    for word in vectors:
        while word:
            key = word.bit_length()
            if key not in pivots:
                pivots[key] = word
                break
            word ^= pivots[key]
    return list(pivots.values())


def lift(mask, wires):
    return sum(1 << wire for k, wire in enumerate(wires) if mask >> k & 1)


def field_mul(a, b):
    result = 0
    while b:
        if b & 1:
            result ^= a
        a <<= 1
        if a >> 12:
            a ^= 0x1053
        b >>= 1
    return result


def restricted_anf(rows, outputs, pairs):
    # Six local bits ordered x,y,u,v,a,b; redundant linear forms are XORs.
    def indices(mask):
        bits = []
        for i, (p, q) in enumerate(pairs):
            word = mask >> (12 * i) & 4095
            form = [0, p, q, p ^ q].index(word)
            bits.extend(2 * i + k for k in range(2) if form >> k & 1)
        return bits

    coeffs = Counter()
    for (left, right), output in zip(rows, outputs, strict=True):
        for i, j in itertools.product(indices(left), indices(right)):
            key = tuple(sorted({i, j}))
            coeffs[key] ^= output
    return coeffs


def check_atom(n, rows, outs, pairs):
    c = restricted_anf(rows, outs, pairs)
    garbage = c[1, 2]
    assert garbage == c[0, 3]
    if n == 70:
        assert field_mul(0x46, outs[2] & 4095) == outs[1] & 4095
    else:
        P, Q, R, S = c[0, 4], c[0, 5], c[2, 4], c[2, 5]
        assert outs == [
            P ^ Q ^ R ^ garbage, P ^ S ^ garbage, Q ^ R ^ S ^ garbage,
            P ^ Q ^ S ^ garbage, P ^ R ^ S ^ garbage, Q ^ R ^ garbage,
        ]
    for bits in itertools.product((0, 1), repeat=6):
        x, y, u, v, a, b = bits
        d = (x & v) ^ (y & u)
        if n == 70:
            U, V = outs[1] & 4095, outs[2] & 4095
            W = U ^ V

            def value(x, y):
                return U * ((a & x) ^ (b & y)) ^ W * (a & y) ^ V * (b & x) ^ W * x ^ V * y

            expected = (value(x, y) ^ W * d) | ((value(u, v) ^ V * d) << 12)
        else:
            def product(P, Q, x, y):
                return P * (a & x) ^ Q * ((a & y) ^ (b & x)) ^ (P ^ Q) * (b & y)

            expected = product(P, Q, x, y) ^ product(R, S, u, v) ^ R * a ^ S * b ^ garbage * (d ^ y)
        actual = reduce(xor, (z for key, z in c.items() if all(bits[i] for i in key)), 0)
        assert actual == expected
    return garbage


def check_tables(wiring):
    rows = {n: list(masks(TABLES / w["input_forms"])) for n, w in wiring.items()}
    outs = {n: [v for v, in masks(TABLES / w["output_forms"])] for n, w in wiring.items()}
    shifts = {70: [], 84: []}
    for g in range(14):
        left, right = rows[70][5 * g]
        local = (left & 4095, right & 4095)
        for n, width in [(70, 5), (84, 6)]:
            atom = slice(g * width, (g + 1) * width)
            high = (left >> 24, right >> 24) if n == 70 else local
            d = check_atom(n, rows[n][atom], outs[n][atom], [local, local, high])
            shifts[n].append(lift(d, wiring[n]["output_wires"]))

    def evaluate(z):
        return reduce(xor, (v for (l, r), v in zip(rows[70], outs[70], strict=True)
                            if (l & z).bit_count() % 2 and (r & z).bit_count() % 2), 0)

    def polar(z, w):
        return evaluate(z ^ w) ^ evaluate(z) ^ evaluate(w)

    for i, j in itertools.product(range(12), repeat=2):
        for offset in (0, 12):
            assert polar(1 << (i + offset), 1 << (24 + j)) == field_mul(1 << i, 1 << j) << offset
    columns = [polar(1 << i, 1 << (12 + j)) for i, j in itertools.product(range(12), repeat=2)]
    contractions = basis(sum(((z >> bit) & 1) << k for k, z in enumerate(columns)) for bit in range(24))
    space = [0]
    for matrix in contractions:
        space.extend([v ^ matrix for v in space])
    ranks = Counter(len(basis((z >> (12 * i)) & 4095 for i in range(12))) for z in space)
    print("GF(4) atom truth tables checked:", 14 * 2 * 64, "GF(4096) basis pairs checked:", 288)
    print("Output-mask ranks for 70, 84:", len(basis(outs[70])), len(basis(outs[84])))
    print("Determinant output rank:", len(basis(shifts[84])), "contraction ranks:", dict(sorted(ranks.items())))
    total = sum(r * count for r, count in ranks.items())
    print("Standalone parity-product repair lower bound:", (total + len(space)//2 - 1) // (len(space)//2))
    return shifts


def reference_ops(n):
    assembly = io.BytesIO()
    emit_product(assembly, TABLES / f"field_1_wiring_{n}.json")
    result = []
    for line in assembly.getvalue().splitlines():
        op, *args = line.split()
        result.append(({"CCX": 49, "CX": 33}[op.decode()], tuple(int(q[1:]) for q in args)))
    return result


def field_window(f):
    # KMB v2's operation type and gate target arrays are independent packets.
    # Keep only the parts of the target arrays covering field 1.
    f.seek(104)
    refs = {n: reference_ops(n) for n in (84, 70)}
    ranges, targets = {}, {}
    while packet := f.read(16):
        kind, size = struct.unpack("<QQ", packet)
        if kind == 1:
            ops = f.read(size)
            for n in (84, 70):
                pattern = bytes(k for k, _ in refs[n])
                lo = ops.find(pattern, ranges[84][1] if n == 70 else 0)
                assert lo >= 0
                ranges[n] = (lo, lo + len(pattern))
            start, end = ranges[84][0], ranges[70][1]
            previous = Counter(ops[:start])
            window = ops[start:end]
            in_window = Counter(window)
            del ops
        elif kind in (2, 3, 4, 5, 6, 7):
            arity = 3 if kind <= 4 else 2 if kind <= 6 else 1
            skip = sum(v for k, v in previous.items() if (k & 48) >> 4 == arity)
            take = sum(v for k, v in in_window.items() if (k & 48) >> 4 == arity)
            f.seek(4 * skip, 1)
            targets[kind] = iter(struct.unpack(f"<{take}I", f.read(4 * take)))
            f.seek(size - 4 * (skip + take), 1)
            if kind == 7:
                break
        else:
            f.seek(size, 1)
    target_columns = {0: (), 1: (7,), 2: (5, 6), 3: (2, 3, 4)}
    decoded = [(k, tuple(next(targets[c]) for c in target_columns[(k & 48) >> 4])) for k in window]
    assert decoded[:len(refs[84])] == refs[84] and decoded[-len(refs[70]):] == refs[70]
    print("Exact field-1 operation ranges (zero based, end exclusive):", ranges)
    return decoded[len(refs[84]):-len(refs[70])]


def check_transport(f, wiring, shifts):
    assert hashlib.file_digest(f, "sha256").hexdigest() == DIGEST
    inter = field_window(f)
    delta = [sum(((s >> q) & 1) << g for g, s in enumerate(shifts[84])) for q in range(900)]
    origin = [1 << q for q in range(900)]
    next_nonlin = 900
    for op, args in inter:
        if op == 33:  # CX
            s, t = args
            delta[t] ^= delta[s]
            origin[t] ^= origin[s]
        elif op == 34:  # SWAP
            s, t = args
            delta[t], delta[s] = delta[s], delta[t]
            origin[t], origin[s] = origin[s], origin[t]
        elif op == 49:  # CCX; fresh formal origin conservatively tracks its nonlinear contribution.
            s, v, t = args
            assert not (delta[s] | delta[v])
            origin[t] ^= 1 << next_nonlin
            next_nonlin += 1
        elif op == 160:  # classically conditioned CZ
            s, t = args
            assert not (delta[s] | delta[t])
        elif op in (18, 80):  # R, HMR
            t, = args
            assert not delta[t]
            origin[t] = 0
        else:
            raise ValueError(op)
    for i, q in enumerate(wiring[70]["input_wires"][:24]):
        assert origin[q] == 1 << wiring[84]["input_wires"][i]
    for g, want in enumerate(shifts[70]):
        assert sum(((bits >> g) & 1) << i for i, bits in enumerate(delta)) == want
    print("Middle operations by KMB opcode:", dict(sorted(Counter(op for op, _ in inter).items())))
    print("All 24 shared input coordinates and 14 propagated corrections match.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("circuit", type=Path, nargs="?", help="optional pinned dqi.kmb or submission.zip")
    path = parser.parse_args().circuit
    wiring = {n: json.loads((TABLES / f"field_1_wiring_{n}.json").read_text()) for n in (70, 84)}
    shifts = check_tables(wiring)
    if path:
        with ExitStack() as stack:
            if path.suffix == ".zip":
                archive = stack.enter_context(zipfile.ZipFile(path))
                circuit = stack.enter_context(archive.open("dqi.kmb"))
            else:
                circuit = stack.enter_context(path.open("rb"))
            check_transport(circuit, wiring, shifts)
