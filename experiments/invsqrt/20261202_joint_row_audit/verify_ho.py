"""Check the pinned inverse HO comparator, PCs [23770,24221), on Kaggle CPU.

Python 3.12, standard library. Run explicitly with --full for every local basis
input and every measurement outcome, or --spot WORD --tape MASK for one case.
WORD is packed in little-endian (q2,...,q14,q24,q26) order. MASK provides the
seven adaptive HMR outcomes in ADAPTIVE order. This is a local circuit proof.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

PIN = "d4da52f7c7c6828693a46a36a802ac061a919356c61fbcf62165a8ed171dab73"
START, STOP = 23770, 24221
DATA = (*range(2, 15), 24, 26)
CLEAN = (22, 23, 27, 30, 34, 35)
ADAPTIVE = (2308, 2309, 2310, 2311, 2320, 2325, 2328)
PASSIVE = (2300, 2301, 2302, 2303, 2304, 2305, 2306, 2307,
           2318, 2324, 2326, 2327, 2329, 2330)
EXTERNAL = 291


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_window(path):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == PIN, "pinned m653125 SHA-256 mismatch")
    lines = raw.decode("ascii").splitlines()[START:STOP]
    code, stack, ends = [], [], {}
    touched, measured, defined, imported = set(), set(), set(), set()
    for i, line in enumerate(lines):
        body, sep, cond = line.partition(" if ")
        gate, *labels = body.split()
        args = tuple(int(a[1:]) for a in labels)
        guard = int(cond[1:]) if sep else None
        if guard is not None and guard not in defined:
            imported.add(guard)
        touched.update(int(a[1:]) for a in labels if a.startswith("q"))
        if gate == "HMR":
            h = args[1]
            require(h not in defined and guard is None, f"unexpected HMR at PC {START+i}")
            if h in ADAPTIVE:
                require(not stack, f"adaptive outcome b{h} is conditional")
            measured.add(h)
            defined.add(h)
        elif gate == "BIT_INVERT":
            defined.add(args[0])
        elif gate == "PUSH_CONDITION":
            stack.append(i)
        elif gate == "POP_CONDITION":
            ends[stack.pop()] = i
        code.append((gate, args, guard))
    require(not stack and len(code) == STOP-START, "bad slice or guard nesting")
    require(touched == set(DATA+CLEAN), "the static spectator interface changed")
    require(imported == {EXTERNAL}, f"unexpected imports {imported}")
    require(measured == set(ADAPTIVE+PASSIVE), "measurement classification changed")
    return code, ends


def target(packed):
    q2 = packed & 1
    r = (packed >> 1) & 31
    q8_to_10 = (packed >> 6) & 7
    q24 = (packed >> 13) & 1
    q26 = packed >> 14
    h0, h1, h2, h3 = [((packed >> j) & 1) ^ q26 for j in range(9, 13)]
    w = int(q8_to_10 == 0 and q26 == 1 and q24 == 0)
    s = h0+h1+2*h2+5*h3+2*h3*h1+4*h3*h2+4*q24+w+h3*w
    return 1 ^ (((r+q2+34-s) >> 5) & 1)


def input_planes(spot):
    q = [0]*36
    if spot is not None:
        for j, wire in enumerate(DATA):
            q[wire] = (spot >> j) & 1
        return q, 1, target(spot)
    n = 1 << len(DATA)
    mask = (1 << n)-1
    for j, wire in enumerate(DATA):
        # Repeating 2**j zeros then 2**j ones, least significant lane first.
        block = 1 << j
        q[wire] = (mask // ((1 << block)+1)) << block
    encoded = bytearray(n//8)
    for word in range(n):
        encoded[word//8] |= target(word) << (word % 8)
    return q, mask, int.from_bytes(encoded, "little")


def quantum(gate, args, q, mask):
    """Return the sign plane; value operations also update the data planes."""
    if gate == "X":
        q[args[0]] ^= mask
    elif gate == "CX":
        a, b = args
        q[b] ^= q[a]
    elif gate == "CCX":
        a, b, c = args
        q[c] ^= q[a] & q[b]
    elif gate in {"NEG", "Z", "CZ", "CCZ"}:
        value = mask
        for wire in args:
            value &= q[wire]
        return value
    else:
        raise ValueError(f"unsupported gate {gate}")
    return 0


def passive_block(code, lo, hi, q, mask):
    """Evaluate one passive coin's ON case and prove it has no net value effect."""
    trial = q.copy()
    sign = 0
    for gate, args, guard in code[lo:hi]:
        require(guard is None and gate in {"X", "CX", "NEG", "Z", "CZ"},
                f"passive HMR controls a non-diagonal block outside the supported form at {START+lo}")
        sign ^= quantum(gate, args, trial, mask)
    require(trial == q, f"passive-coin block at PC {START+lo} changes data")
    return sign


def check_branch(code, ends, initial, mask, expected, tape):
    q = initial.copy()
    # 0 and 1 are concrete guard values. Larger entries name formal fair coins.
    bits = {EXTERNAL: EXTERNAL}
    coeff = {h: 0 for h in (*PASSIVE, EXTERNAL)}
    constant = charge = pc = 0
    used_adaptive = set()
    while pc < len(code):
        gate, args, guard = code[pc]
        on = 1 if guard is None else bits.get(guard, 0)
        if gate == "PUSH_CONDITION":
            if on != 1:
                end = ends[pc]
                if on != 0:
                    coeff[on] ^= passive_block(code, pc+1, end, q, mask)
                pc = end
        elif gate == "POP_CONDITION" or on == 0:
            pass
        elif gate == "HMR":
            wire, h = args
            require(on == 1, "symbolic guard on an HMR")
            if h in ADAPTIVE:
                value = (tape >> ADAPTIVE.index(h)) & 1
                bits[h] = value
                if value:
                    constant ^= q[wire]
                used_adaptive.add(h)
            else:
                bits[h] = h
                coeff[h] ^= q[wire]
            q[wire] = 0
        elif gate == "BIT_INVERT":
            h = args[0]
            require(on == 1 and bits.get(h, 0) in (0, 1), "symbolic classical update")
            bits[h] = 1 ^ bits.get(h, 0)
        elif on != 1:
            require(gate in {"NEG", "Z", "CZ"}, f"unexpected single formal guard at {START+pc}")
            coeff[on] ^= quantum(gate, args, q, mask)
        else:
            constant ^= quantum(gate, args, q, mask)
            charge += gate in {"CCX", "CCZ"}
        pc += 1
    require(used_adaptive == set(ADAPTIVE), "missing independent adaptive coin")
    output = initial.copy()
    output[22] = expected
    for wire, value in enumerate(output):
        difference = q[wire] ^ value
        if difference:
            raise ValueError(f"q{wire} differs on tape {tape}, lane {(difference & -difference).bit_length()-1}")
    require(constant == 0, f"unexpected constant phase on tape {tape}")
    for h, plane in coeff.items():
        want = (mask ^ expected) if h == EXTERNAL else 0
        require(plane == want, f"incorrect b{h} phase coefficient on tape {tape}")
    return charge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kmx", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--full", action="store_true", help="all independent input words and transcripts")
    group.add_argument("--spot", type=lambda s: int(s, 0), metavar="WORD", help="one packed local basis input")
    parser.add_argument("--tape", type=lambda s: int(s, 0), help="seven-bit adaptive tape for --spot")
    args = parser.parse_args()
    if args.full and args.tape is not None:
        parser.error("--tape only applies to --spot")
    if args.spot is not None and not 0 <= args.spot < (1 << len(DATA)):
        parser.error("--spot must be a 15-bit word")
    if args.tape is not None and not 0 <= args.tape < (1 << len(ADAPTIVE)):
        parser.error("--tape must be a seven-bit mask")
    code, ends = read_window(args.kmx)
    initial, mask, expected = input_planes(args.spot)
    tapes = range(1 << len(ADAPTIVE)) if args.full else (args.tape or 0,)
    cost = sum(check_branch(code, ends, initial, mask, expected, tape) for tape in tapes)
    if args.full:
        mean = Fraction(cost, len(tapes))
        require(mean == Fraction(727, 32), f"unexpected activation cost {mean}")
        print(f"PASS. Pinned [{START},{STOP}), 32768 inputs, 128 adaptive tapes, "
              f"14 formal passive coins and b291, all 36 wire outputs, exact mean {mean} TE.")
    else:
        print(f"Spot passed for local word {args.spot}, adaptive tape {args.tape or 0}, {cost} TE.")


if __name__ == "__main__":
    main()
