"""Rank certificates for the m615625 small-x arithmetic and the b474 sign.

Zero-based offsets denote cuts before the indicated instruction. The basis
simulation fixes a physical measurement transcript. A single such transcript
and a finite set of legal inputs suffice for a lower bound. Nothing is written.
"""
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "artifacts/20261201_breakthrough/verify_joint_m615625/invsqrt_joint_m615625.kmx"
PIN = "9fb854f82cf5ac48fa6c10a2db549952501b414092e26446eff9779ca005c07d"
sys.path.insert(0, str(ROOT / "experiments/invsqrt/20261201_breakthrough"))
from build_joint_m428125 import parse_circuit


def basis(columns):
    pivots = {}
    for value in columns:
        while value:
            bit = value.bit_length()
            if bit not in pivots:
                pivots[bit] = value
                break
            value ^= pivots[bit]
    return list(pivots.values())


def squares(columns):
    return [x & y for i, x in enumerate(columns) for y in columns[i:]]


def wires(xs):
    planes = [bytearray((len(xs) + 7) // 8) for _ in range(22)]
    for i, x in enumerate(xs):
        while x:
            bit = x & -x
            x ^= bit
            planes[bit.bit_length() - 1][i // 8] |= 1 << (i % 8)
    return [int.from_bytes(p, "little") for p in planes] + [0] * 14


def replay(ops, q, one, limit):
    """Visit the post-instruction cut and any nonlinear output wires."""
    bits = {}
    stack = [True]
    for op, a, b, c, guard, inv, pc in ops:
        if pc >= limit:
            break
        on = stack[-1] and (guard is None or bits.get(guard, False) != inv)
        nonlinear = ()
        if op == "PUSH_CONDITION":
            stack.append(on)
        elif op == "POP_CONDITION":
            stack.pop()
        elif on:
            if op == "X":
                q[a] ^= one
            elif op == "CX":
                q[b] ^= q[a]
            elif op == "CCX":
                q[c] ^= q[a] & q[b]
                nonlinear = (c,)
            elif op == "SWAP":
                q[a], q[b] = q[b], q[a]
            elif op == "CSWAP":
                d = q[a] & (q[b] ^ q[c])
                q[b] ^= d
                q[c] ^= d
                nonlinear = (b, c)
            elif op == "HMR":
                q[a] = 0
                bits[b] = b == 474
            elif op == "BIT_INVERT":
                bits[a] = not bits.get(a, False)
            elif op == "BIT_STORE0":
                bits[a] = False
            else:
                assert op in {"Z", "CZ", "CCZ", "NEG", "Z_POW"}
        yield pc + 1, nonlinear


def small_arithmetic(ops):
    # Here the only CCX outputs new to the entry linear span are six
    # localized effects. Even allowing every entry quadratic does not
    # account for any nonzero combination of them.
    xs = range(1, 701)
    one = (1 << len(xs)) - 1
    q = wires(xs)
    for cut, _ in replay(ops, q, one, 10505):
        if cut == 9605:
            entry = basis([one, *q])
    exit_space = basis(entry + q)
    quadratics = basis(squares(entry))
    dims = [len(entry), len(exit_space), len(quadratics), len(basis(quadratics + q))]
    assert dims == [33, 39, 528, 534]
    groups = [{1}, {2, 3}, {3}, set(range(4, 16)), {8, 14}, {14}]
    indicators = [sum(1 << i for i, x in enumerate(xs) if x in g) for g in groups]
    assert len(basis(entry + indicators)) == len(exit_space)
    assert len(basis(exit_space + indicators)) == len(exit_space)
    ccx_pcs = [pc for op, *_, pc in ops if 9605 <= pc < 10505 and op == "CCX"]
    assert ccx_pcs == [9616, 10096, 10150, 10193, 10261, 10312, 10321]
    print(f"03c [9605,10505), x=1..700, ranks {dims}, {len(ccx_pcs)} CCX")


def b474(ops):
    rng = Random(37123)
    xs = sorted(set(range(1, 1024)) | {
        rng.randint(4**j, min(3133452, 4**(j + 1) - 1))
        for j in range(5, 11) for _ in range(7000 // 6)
    })
    one = (1 << len(xs)) - 1
    q = wires(xs)
    same_cut = []
    linear = []
    for cut, nonlinear in replay(ops, q, one, 12250):
        if cut < 9605:
            continue
        if cut == 9605:
            linear = basis([one, *q])
            same_cut = squares(linear)
        for w in nonlinear:
            linear.append(q[w])
            same_cut.extend(q[w] & u for u in [one, *q])
        if cut == 10716:
            target = q[18] & q[3] & q[0]
            assert target.bit_count() == 47
        if cut == 10742:
            observed = basis(linear)
            cross = basis(squares(observed))
            dims = [len(observed), len(cross), len(basis(cross + [target]))]
            assert dims[-1] == dims[-2] + 1
            print(f"b474 including cross-cut products [9605,10742], ranks {dims}")
    simultaneous = basis(same_cut)
    dims = [len(simultaneous), len(basis(simultaneous + [target]))]
    assert dims[1] == dims[0] + 1
    print(f"b474 simultaneous sign taps [9605,12250], ranks {dims}, {len(xs)} inputs")


def main():
    raw = SOURCE.read_bytes()
    assert sha256(raw).hexdigest() == PIN
    lines = raw.decode("ascii").splitlines()
    assert lines[9604:9606] == ["HMR q18 b474", "Z q20 if b474"]
    assert lines[10716] == "CCZ q18 q3 q0 if b474"
    ops = parse_circuit(lines)
    small_arithmetic(ops)
    b474(ops)


if __name__ == "__main__":
    main()

