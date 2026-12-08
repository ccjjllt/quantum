"""Manual seven-input physical divider trace on m653125. No candidate search or verifier."""
import argparse
from decimal import Decimal, localcontext
from hashlib import sha256
from itertools import islice
from math import isqrt
from pathlib import Path

KMX = Path(".") / "artifacts/20261201_breakthrough/verify_joint_m653125/invsqrt_joint_m653125.kmx"
PIN = "d4da52f7c7c6828693a46a36a802ac061a919356c61fbcf62165a8ed171dab73"
XS = (484, 1395, 1274250, 1518773, 3133452, 1081599, 1048576)
WORD = (25, 31, *range(15), 26, 23, 30, 35, 34)
EXTRA = {8527: 9, 8634: 8}
FRAMES = {6959 + 112 * j: 21 - j for j in range(14)}


def operations(lines):
    """Replay only basis values. The nine conditioned CX/X pairs cancel on every tape."""
    skip = set()
    for i in range(44, 221, 22):
        assert lines[i:i+2] == lines[i+4:i+6]
        assert lines[i].startswith("CX q0 ") and lines[i+1].startswith("X ")
        assert lines[i].split()[2] == lines[i+1].split()[1]
        assert all(s.startswith("CZ ") for s in lines[i+2:i+4])
        skip.update([i, i+1, i+4, i+5])
    ops = []
    for pc, line in enumerate(lines):
        body, _, guard = line.partition(" if ")
        op, *args = body.split()
        if op in {"X","CX","CCX","CSWAP","SWAP","HMR"}:
            assert bool(guard) == (pc in skip)
            wires = tuple(int(w[1:]) for w in args if w.startswith("q"))
            ops.append(("", ()) if guard else (op, wires))
        else:
            assert op in {"REGISTER","APPEND_TO_REGISTER","CZ","Z","CCZ","NEG","Z_POW",
                          "BIT_INVERT","BIT_STORE0"}
            ops.append(("", ()))
    return ops


def step(q, op, w, one):
    if op == "X":
        q[w[0]] ^= one
    elif op == "CX":
        q[w[1]] ^= q[w[0]]
    elif op == "CCX":
        q[w[2]] ^= q[w[0]] & q[w[1]]
    elif op == "SWAP":
        a, b = w
        q[a], q[b] = q[b], q[a]
    elif op == "CSWAP":
        c, a, b = w
        delta = q[c] & (q[a] ^ q[b])
        q[a] ^= delta
        q[b] ^= delta
    elif op == "HMR":
        q[w[0]] = 0


def prove_operand(ops):
    forms = [2 << j for j in range(36)]
    next_symbol = 37
    cuts = {6479, 6797, *range(6979, 8436, 112)}
    for pc in range(1819, 8436):
        if pc in cuts:
            assert all(forms[j] == (2 << j) ^ 1 for j in range(15, 22))
        op, wires = ops[pc]
        if op == "CCX":
            forms[wires[-1]] ^= 1 << next_symbol
            next_symbol += 1
        elif op == "CSWAP":
            raise ValueError("unexpected Fredkin")
        else:
            step(forms, op, wires, 1)
    assert next_symbol - 37 == 471


def trace(lines, ops):
    one = (1 << len(XS)) - 1
    q = [sum(((x >> j) & 1) << t for t, x in enumerate(XS)) for j in range(22)] + [0] * 14
    frames = {}
    for pc in range(9066):
        if pc in FRAMES or pc in EXTRA:
            n = EXTRA.get(pc, 10)
            control = ops[pc][1][0]
            pins = []
            for offset in range(0, 2*n, 2):
                op, (c, dest) = ops[pc+offset]
                assert op == "CX" and c == control and lines[pc+offset+1] == f"X q{dest}"
                pins.append(dest)
            frames[pc] = [sum(((q[w] >> i) & 1) << j for j, w in enumerate(pins))
                          - (((q[control] >> i) & 1) << n) for i in range(len(XS))]
            if pc == 8415:
                assert pins == [24, 29, 25, 31, 0, 1, 2, 3, 4, 5] and control == 6
                assert q[22] == q[27] == 0
                divisor_lanes = [257 + 2 * sum(((q[w] >> i) & 1) << (w-15) for w in range(15,22))
                                 for i in range(len(XS))]
        gate, wires = ops[pc]
        step(q, gate, wires, one)
    low_words = [sum(((q[w] >> i) & 1) << j for j, w in enumerate(WORD)) for i in range(len(XS))]
    return divisor_lanes, frames, low_words


def prove_tail_inputs(ops):
    needed = set(WORD[:9])
    for op, w in reversed(ops[8415:9066]):
        if op == "HMR":
            needed.discard(w[0])
        elif op in ("CX", "CCX"):
            if w[-1] in needed:
                needed.update(w[:-1])
        elif op not in ("", "X"):
            raise ValueError(op)
    assert needed == {*range(7), *range(15,22), 22, 24, 25, 27, 29, 31}
    for wire, pc in ((22, 8394), (27, 8385)):
        assert ops[pc][0] == "HMR" and ops[pc][1][0] == wire
        assert all(not w or (op == "HMR" and w[0] != wire)
                   or (op in ("CX","CCX","X") and w[-1] != wire) for op,w in ops[pc+1:8415])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kmx", type=Path, default=KMX)
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O to perform the certificate checks")
    with args.kmx.open("rb") as f:
        assert sha256(f.read()).hexdigest() == PIN
    with args.kmx.open() as f:
        lines = [line.rstrip() for line in islice(f, 9139)]
    ops = operations(lines)
    prove_operand(ops)
    prove_tail_inputs(ops)
    ds, frames, words = trace(lines, ops)
    print("x   d    r8      U        exact base W      native W  Uideal-U   Uideal-Uquadratic")
    for j, x in enumerate(XS):
        e = (22-x.bit_length())//2
        n = x << (2*e)
        d = ds[j]
        assert d == isqrt(n >> 4) | 1
        r = {b: frames[pc][j] for pc,b in FRAMES.items()}
        for b in range(9, 22):
            assert r[b-1] == 2*(r[b] - (1 if r[b] >= 0 else -1)*d) + (r[b-1] & 1)
        # At b=8, signed digits b>=9 were subtracted in multiples of 2d
        # in 256-unit coordinates. The fourteen incoming LSBs are U mod 2^14.
        u14 = sum((r[b] & 1) << (b-8) for b in range(8,22))
        diff = r[8] - (1 << 27) - u14
        assert diff % 2 == 0
        h = (diff//2 * pow(1 << 13, -1, d)) % d
        u = u14 + (h << 14)
        if u > (d << 13):
            u -= d << 14
        assert -(1 << 19) <= u < 1 << 19
        div, rem = divmod((1 << 27) + u - r[8], d)
        assert rem == 0 and not div % 2
        prefix = div << 8
        m = frames[8527][j]
        assert m == r[8] - (1 if r[8] >= 0 else -1)*d
        assert 2 * frames[8634][j] == 2*m - (1 if m >= 0 else -1)*d + 1
        # Sum signed trailing digits 8..1 and -sigma0. The prefix ends at b=9.
        native = prefix//2 - 256 + (words[j] & 511)
        assert native % (1 << 22) == words[j]
        with localcontext() as ctx:
            ctx.prec = 45
            z = Decimal(n) / (16*d*d) - 1
            ideal = (1 << 27) * (1 / (1+z).sqrt() - 1)
            quadratic = (1 << 27) * (-z/2 + 3*z*z/8)
            base = Decimal((1 << 35) + (u << 8)) / (2*d)
            print(x, d, r[8], u, f"{base:.8f}", native, f"{ideal-u:.6f}", f"{ideal-quadratic:.6f}")


if __name__ == "__main__":
    main()
