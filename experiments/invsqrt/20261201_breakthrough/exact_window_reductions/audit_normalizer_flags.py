"""Inspect the baseline normalizer on all 22-bit inputs in parallel.

Run from the worktree root with Python 3.12. Supply the original decompiled
c04bf1d0 KMX. Operations are numbered without register declarations. The
basis-value pass fixes each HMR outcome to zero; the tail phase identity is
checked separately for both outcomes of each of its two HMR instructions.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import re

FLAGS = [32, 33, 28, 26, 29, 25, 31, 27, 22, 24]
SELECT = {614, 621, 671, 677, 754, 757, 34744, 34760, 34878, 35366}
N = 1 << 22
ALL = (1 << N) - 1
VALID = (1 << (3133452 + 1)) - 2
CONSTANT = 36


def variable(index):
    if index < 3:
        pattern = sum(((j >> index) & 1) << j for j in range(8))
        data = bytes([pattern]) * (N // 8)
    else:
        run = 1 << (index - 3)
        data = (bytes(run) + bytes([255]) * run) * (N // (16 * run))
    return int.from_bytes(data, "little")


def dependencies(columns):
    basis = {}
    null = []
    for index, vector in enumerate(columns):
        coefficients = 1 << index
        while vector:
            pivot = vector.bit_length()
            if pivot not in basis:
                basis[pivot] = vector, coefficients
                break
            row, mask = basis[pivot]
            vector ^= row
            coefficients ^= mask
        else:
            null.append([i for i in range(len(columns)) if coefficients >> i & 1])
    return null



def check_postponed_helper(gates):
    # q19=0 implies all later thermometer flags vanish. Keep every other
    # input arbitrary, except the four literal clean wires at 621.
    q = [1 << i for i in range(36)]
    for i in [13, 14, 19, *range(23, 32), 33, 35]:
        q[i] = 0
    one = 1 << CONSTANT
    for tokens in gates[621:780]:
        w = [int(t[1:]) for t in tokens[1:]]
        if tokens[0] == "X":
            q[w[0]] ^= one
        elif tokens[0] == "CX":
            q[w[1]] ^= q[w[0]]
        elif tokens[0] == "CSWAP":
            c, a, b = w
            assert q[c] in (0, one)
            if q[c] == one:
                q[a], q[b] = q[b], q[a]
        else:
            raise ValueError(tokens)
    late = q[3] ^ q[7] ^ q[9] ^ q[11] ^ q[15] ^ q[34]
    assert late == (one ^ (1 << 2) ^ (1 << 34))
    assert q[19] == 0



def check_selector_rank_bounds(gates):
    # M^e tables for the inverse lane in its raw-data basis. Here a column is
    # one 10-bit vector independent of the number of physical work qubits.
    powers = [list(range(1024))]
    for _ in range(10):
        powers.append([(x >> 1) ^ ((x & 1) * 0x2c6) for x in powers[-1]])
    ranks = []
    for power in powers[1:]:
        columns = [power[1 << i] ^ (1 << i) for i in range(10)]
        ranks.append(len(columns) - len(dependencies(columns)))
    assert ranks == [9, 8, 7, 6, 5, 6, 9, 6, 7, 4]
    assert sum((10 - i) * rank for i, rank in enumerate(ranks)) == 392
    print("Full inverse inverse-power difference ranks", ranks, "weighted sum", 392)

    # After 617 the e=0 class carries a duplicate d0 on q22. Determine its
    # contribution through the late affine layer in the logical output order.
    delta = [0] * 36
    delta[22] = 1
    for tokens in gates[780:806]:
        if tokens[0] == "CX":
            c, t = [int(i[1:]) for i in tokens[1:]]
            delta[t] ^= delta[c]
        else:
            assert tokens[0] == "X"
    out = [22, 34, 17, 20, 15, 7, 9, 11, 5, 1, 3]
    helper_column = sum(delta[w] << i for i, w in enumerate(out))
    assert helper_column == 0x58d
    complete, free_helper, restricted_inverse = [], [], []
    for e, f in [(0, 1), (0, 2), (1, 2)]:
        common_width = min(10, 11 - f)
        cols = [(1 << (e+i)) ^ (1 << (f+i)) for i in range(common_width)]
        complete.append(len(cols) - len(dependencies(cols)))
        if e == 0:
            cols[0] ^= helper_column
        free_helper.append(len(cols) - len(dependencies(cols)))
        pairs = [a ^ b for a, b in zip(powers[e], powers[f])
                 if a < 1 << min(10, 11-e) and b < 1 << min(10, 11-f)]
        # Convert the common-domain evaluations to a column basis.
        basis = {}
        for v in pairs:
            while v:
                pivot = v.bit_length()
                if pivot not in basis:
                    basis[pivot] = v
                    break
                v ^= basis[pivot]
        restricted_inverse.append(len(basis))
    assert complete == [10, 9, 9]
    assert free_helper == restricted_inverse == [9, 8, 9]
    print("Three-class pair ranks, complete forward / forward core / restricted inverse",
          complete, free_helper, restricted_inverse)


def inspect_kmx(path):
    raw = path.read_bytes()
    print("KMX SHA-256", sha256(raw).hexdigest())
    gates = [line.split() for line in raw.decode().splitlines()
             if line and not line.startswith(("APPEND_TO_REGISTER", "REGISTER"))]
    check_postponed_helper(gates)
    check_selector_rank_bounds(gates)
    assert len(gates) == 35471
    assert gates[33713] == ["HMR", "q30", "b2060"]
    assert all("q30" not in gate for gate in gates[33714:])
    x = [variable(i) for i in range(22)]
    q = x + [0] * 14
    bits = {}
    conditions = [True]
    for k, tokens in enumerate(gates):
        if k == 614:
            original_parent = q[19]
            original_helper = (ALL ^ q[19]) & (ALL ^ q[2] ^ q[34])
        if k == 780:
            assert q[19] == original_parent
            factor = q[3] ^ q[7] ^ q[9] ^ q[11] ^ q[15] ^ q[34]
            assert q[22] == original_helper == ((ALL ^ q[19]) & factor)
            print("Postponed q22 compute agrees on every 22-bit input.")
        if k in SELECT:
            print("before", k, "literal zeros", [i for i, value in enumerate(q) if not value])
            print(" affine dependencies (36 denotes constant one)", dependencies(q + [ALL]))
        if k == 34760:
            new_index = 37
            assert not any(new_index in r for r in dependencies(q + [ALL, q[20] & q[23]]))
        if k == 35366:
            f = ALL ^ x[20] ^ x[21]
            for j, wire in enumerate(FLAGS):
                assert ((f ^ q[wire]) & VALID) == 0
                f &= ALL ^ x[19 - 2*j]
                f &= ALL ^ x[18 - 2*j]
            print("All ten prefix flags agree with the original input on x=1..3133452.")
        op = tokens[0]
        cond = int(tokens[-1][1:]) if len(tokens) >= 3 and tokens[-2] == "if" else None
        active = cond is None or bits.get(cond, False)
        if op == "PUSH_CONDITION":
            conditions.append(conditions[-1] and active)
            continue
        if op == "POP_CONDITION":
            conditions.pop()
            continue
        if not (conditions[-1] and active):
            continue
        w = [int(t[1:]) for t in tokens if re.fullmatch(r"q\d+", t)]
        if op == "HMR":
            q[w[0]] = 0
            bits[int(tokens[2][1:])] = False
        elif op == "BIT_INVERT":
            target = int(tokens[1][1:])
            bits[target] = not bits.get(target, False)
        elif op == "X":
            q[w[0]] ^= ALL
        elif op == "CX":
            q[w[1]] ^= q[w[0]]
        elif op == "CCX":
            q[w[2]] ^= q[w[0]] & q[w[1]]
        elif op == "SWAP":
            a, b = w
            q[a], q[b] = q[b], q[a]
        elif op == "CSWAP":
            c, a, b = w
            change = q[c] & (q[a] ^ q[b])
            q[a] ^= change
            q[b] ^= change
        elif op not in {"Z", "CZ", "CCZ", "Z_POW", "NEG"}:
            raise ValueError((k, tokens))


def check_decoder_and_tail():
    # Invertibility of the monomial evaluation table at all 11 exponent codes.
    masks = [0, 1, 2, 4, 8, 3, 5, 6, 7, 9, 10]
    columns = [sum(int(e & mask == mask) << e for e in range(11)) for mask in masks]
    assert dependencies(columns) == []
    # Negative controls are already complemented at the CCX site. The HMR
    # phase on the flag is common to the two proposed circuits.
    for pattern in range(32):
        a, b, parent, m, h = [(pattern >> i) & 1 for i in range(5)]
        scratch = m & a & b
        baseline = (parent & scratch) ^ (h & scratch) ^ (m & h & a & b)
        assert baseline == (m & a & b & parent)
    print("Eleven independent decoder columns. All 32 local tail phase cases agree.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kmx", type=Path)
    check_decoder_and_tail()
    inspect_kmx(parser.parse_args().kmx)
