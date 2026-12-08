"""All-input postPhaser care table and exact Boolean synthesis exclusions.

Run with Python 3.12 -B. --table emits each input, multiplicity, output and
phase coefficient to stdout. Line numbers in this script are one-based.
"""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/invsqrt/20261202_tgate_carry"))
from forward import can_synthesize, parities, step
from semantics import parse

SOURCE = ROOT / "artifacts/20261201_breakthrough/verify_joint_m615625/invsqrt_joint_m615625.kmx"
DIGEST = "9fb854f82cf5ac48fa6c10a2db549952501b414092e26446eff9779ca005c07d"
MAX_X = 3_133_452
IN = (17, 21, 22, 27, 30, 34, 35)
OUT = (17, 18, 19, 20, 21, 30, 35)
DATA = {"X", "CX", "CCX", "SWAP", "CSWAP", "HMR"}


def prefix(ops, q, ones):
    """Drop only net-identity guarded value sandwiches before source line 11670."""
    guarded = []
    active = []
    for pc, (op, args, guard) in enumerate(ops[:11669], 1):
        if op == "PUSH_CONDITION":
            active.append(guard)
        elif op == "POP_CONDITION":
            active.pop()
        elif op in DATA:
            assert not active
            if guard is None:
                step(q, op, args, ones)
            else:
                guarded.append(pc)
    pairs = [45 + 22 * i for i in range(9)]
    expected = [p+j for p in pairs for j in (0, 1, 4, 5)]
    assert guarded == expected + [11237, *range(11460, 11464), *range(11470, 11474)]
    for p in pairs:
        g = ops[p-1:p+5]
        assert g[:2] == g[-2:]
        assert [v[0] for v in g] == ["CX", "X", "CZ", "CZ", "CX", "X"]
        assert g[0][1][1] == g[1][1][0]
    assert ops[11236] == ("CCX", [28, 20, 19], 2124)
    assert not any(op in ("BIT_STORE0", "BIT_INVERT") and a[0] == 2124 or
                   op == "HMR" and a[1] == 2124 for op, a, _ in ops[:11669])
    assert ops[11459:11463] == ops[11469:11473][::-1]
    for op, a, _ in ops[11463:11469]:
        assert op not in DATA and (op != "BIT_INVERT" or a[0] not in (2801, 2803))
    return q


def initial_column(j, ones):
    length = 1 << j
    value = ((1 << length) - 1) << length
    while 2*length < MAX_X + 1:
        value |= value << (2*length)
        length *= 2
    return value & ones


def pack_rows(rows, pins):
    return [sum(((x >> j) & 1) << k for k, x in enumerate(rows)) for j in pins]


def split_rows(q, pins, valid):
    partitions = [valid]
    for j in pins:
        partitions = [p & ~q[j] for p in partitions] + [p & q[j] for p in partitions]
    return partitions


def local(ops, q, ones):
    entry = q[:]
    products = []
    measured = {}
    corrections = {}
    mid = None
    for pc in range(11670, 12089):
        op, args, guard = ops[pc-1]
        if pc == 11917:
            mid = q[18]
        if op in DATA:
            assert guard is None
            if op == "CCX":
                products.append(q[args[0]] & q[args[1]])
            if op == "HMR":
                measured[args[1]] = q[args[0]]
            step(q, op, args, ones)
        elif op in ("Z", "CZ", "CCZ", "NEG"):
            assert guard is not None
            value = ones
            for w in args:
                value &= q[w]
            corrections[guard] = corrections.get(guard, 0) ^ value
        else:
            raise ValueError((pc, op))
    assert all(q[j] == 0 for j in (22, 27, 34))
    assert len(products) == 12
    debts = [measured[b] ^ corrections[b] for b in range(534, 537)]
    assert all(measured[b] == corrections[b] for b in range(530, 534))
    assert {b: corrections[b] for b in (465, 468, 469)} == {465:q[18], 468:q[20], 469:q[19]}
    return entry, mid, q, products, debts


def order_profile(f, n):
    coeff = [(f >> x) & 1 for x in range(1 << n)]
    for j in range(n):
        for x in range(1 << n):
            if x >> j & 1:
                coeff[x] ^= coeff[x ^ (1 << j)]
    return max((x.bit_count() for x, z in enumerate(coeff) if z), default=-1)


def prove_five(rows, mid):
    table = {}
    for j,x in enumerate(rows):
        a, b = x & 1, (x >> 4) & 1
        u = (a ^ b) | ((x >> 1 & 7) << 1) | ((x >> 5 & 3) << 4)
        f = (mid >> j & 1) ^ (a & b)
        assert table.setdefault(u, f) == f
    assert len(table) == 64
    # Masks on [1, u0, ..., u5, g1, ..., g5]. The baseline at i17=0
    # has the following five product controls and affine output mask.
    program = [(58, 8), (34, 74), (320, 210), (20, 810), (66, 386)]
    ones = (1 << 64) - 1
    wires = [ones] + pack_rows(range(64), range(6))
    for a,b in program:
        vals = parities(wires)
        wires.append(vals[a] & vals[b])
    result = parities(wires)[3740]
    f = sum(v << x for x,v in table.items())
    assert result == f and order_profile(f,6) == 5
    profile = Counter()
    for normal in range(1,64):
        possible = []
        for side in (0,1):
            xs = [x for x in range(64) if (x & normal).bit_count() % 2 == side]
            # Drop the lowest pivot bit of normal. Sorted rows give the
            # natural 5-bit lexicographic indexing of this affine chart.
            restricted = sum(((f >> x) & 1) << k for k,x in enumerate(xs))
            degree = order_profile(restricted,5)
            success = degree < 4 or (degree == 4 and can_synthesize((1<<32)-1,restricted,5,3))
            profile[(degree,success)] += 1
            possible.append(success)
        assert not all(possible), normal
    print("six-variable residual", hex(f), "exact AND complexity 5; hyperplanes", sorted(profile.items()))


def insert(table, f, witness):
    while f:
        k = f.bit_length()
        if k not in table:
            table[k] = f, witness
            return None
        g, c = table[k]
        f ^= g
        witness ^= c
    return witness


def basis(columns):
    table = {}
    for f in columns:
        insert(table, f, 0)
    return [v for v,_ in table.values()]


def cleanup(ops, sample):
    n = len(sample)
    ones = (1 << n) - 1
    q = prefix(ops, pack_rows(sample, range(22)) + [0]*14, ones)
    entry, _, out, products, debts = local(ops,q,ones)
    source = basis([ones] + entry + products)
    span = basis([ones] + out)
    dims = []
    while not dims or len(span) > dims[-1]:
        dims.append(len(span))
        table = {}
        for v in [*span, *debts, *(a & b for a,b in combinations(span,2))]:
            insert(table,v,0)
        new = []
        for v in source:
            witness = insert(table,v,v)
            if witness is not None:
                new.append(witness)
        span = basis(span + new)
    missing = [j for j in IN if len(basis(span + [entry[j]])) > len(span)]
    assert len(source) == 46 and dims == [34,36,37,38] and missing == [22,27,34]
    print("all 26 spectator wires on", n, "legal witnesses; full AND span", len(source),
          "backward quadratic closure", dims, "missing input pins", missing)


def main():
    opts = argparse.ArgumentParser()
    opts.add_argument("--table", action="store_true")
    args = opts.parse_args()
    raw = SOURCE.read_bytes()
    assert sha256(raw).hexdigest() == DIGEST
    ops = [parse(line) for line in raw.decode("ascii").splitlines()]
    ones = (1 << (MAX_X+1)) - 1
    q = prefix(ops, [initial_column(j,ones) for j in range(22)] + [0]*14, ones)
    assert all(q[j] & (ones ^ 1) == 0 for j in (18,19,20))
    groups = split_rows(q, IN, ones ^ 1)
    counts = {x:g.bit_count() for x,g in enumerate(groups) if g}
    rows = sorted(counts)
    assert len(rows) == 95 and sum(counts.values()) == MAX_X
    init = [0]*36
    for j,col in zip(IN, pack_rows(rows,range(7))):
        init[j] = col
    _, mid, out, _, debts = local(ops,init,(1<<len(rows))-1)
    def packed(cols,j):
        return sum(((v>>j) & 1)<<k for k,v in enumerate(cols))
    table = [(x,counts[x],packed([out[j] for j in OUT],i),packed(debts,i)) for i,x in enumerate(rows)]
    assert len(set(row[2] for row in table)) == 93
    print("95 reachable inputs, 93 outputs; total legal input count", MAX_X,
          "weighted table SHA256", sha256(repr(table).encode("ascii")).hexdigest())
    if args.table:
        print("input7,multiplicity,output7,debt3")
        for item in table:
            print(*item,sep=",")
    prove_five(rows,mid)
    rng = Random(247)
    cleanup(ops,[rng.randrange(1,MAX_X+1) for _ in range(4096)])


if __name__ == "__main__":
    main()
