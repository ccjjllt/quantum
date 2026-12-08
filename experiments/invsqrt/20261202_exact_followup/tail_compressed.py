"""Compile and verify the compressed InvNorm tail on the m615625 text.

At cut 34477 q31 = F7 xor F9, q22 = 0 and q27 = F8. All other
entry wires agree with the baseline. After 34536 all 36 wires, legacy
bits and phases match, with the same uniform HMR result assigned to each
legacy bit. No candidate file is written.
"""
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "artifacts/20261201_breakthrough/verify_joint_m615625/invsqrt_joint_m615625.kmx"
PIN = "9fb854f82cf5ac48fa6c10a2db549952501b414092e26446eff9779ca005c07d"
LO, HI = 34477, 34536
FRESH = (3050, 3051, 3052)
COINS = (1619, 1620, 1621, 1622, 2115, 2116, 2117, 2118)
LINEAR = (15, 16, 17, 470, 501, 526, 528, 1618)


def edits(lines, prepaid=False):
    assert lines[LO] == "Z q28 if b15"
    assert lines[HI] == "HMR q25 b1623"
    assert lines[34486] == "CZ q22 q3 if b520"
    assert lines[34492] == "HMR q24 b1619"
    assert not any(f"b{b}" in l.split() for l in lines for b in FRESH)
    result = list(lines[LO:34479])
    def tap_b(guard):
        # B=K+D, D=C(1+K).
        return [f"Z q31 if b{guard}", f"Z q27 if b{guard}",
                f"CZ q27 q31 if b{guard}"]
    result += tap_b(17) + lines[34480:34482] + tap_b(1618)
    result += lines[34483:34486] + lines[34487:34493]
    result += """BIT_INVERT b3050 if b520
BIT_INVERT b3050 if b1619
PUSH_CONDITION if b520
BIT_INVERT b3050 if b1619
POP_CONDITION
BIT_INVERT b3051
BIT_INVERT b3051 if b3050
PUSH_CONDITION if b3050
CX q27 q22
CCX q27 q31 q22
CX q22 q31
CZ q22 q3 if b520""".splitlines()
    result += lines[34493:HI]
    result += """POP_CONDITION
PUSH_CONDITION if b3051
HMR q35 b2115
HMR q31 b1620
X q4
X q5
CCZ q27 q4 q5 if b1620
X q5
X q4
HMR q35 b2116
HMR q27 b1621
BIT_INVERT b3052
BIT_INVERT b3052 if b1621
X q8
X q9
PUSH_CONDITION if b3052
CCZ q25 q8 q9 if b1620
POP_CONDITION
CCX q8 q9 q22 if b1621
X q6
X q7
CCX q6 q7 q31 if b1621
PUSH_CONDITION if b1621
X q31 if b1620
CCZ q25 q22 q31
X q31 if b1620
POP_CONDITION
HMR q31 b2117
PUSH_CONDITION if b1621
CZ q6 q7 if b2117
POP_CONDITION
X q7
X q6
HMR q22 b2118
PUSH_CONDITION if b1621
CZ q8 q9 if b2118
POP_CONDITION
X q9
X q8
HMR q31 b1622
POP_CONDITION""".splitlines()
    if prepaid:
        # The exact cross-cut b520 correction is supplied externally.
        begin = result.index("BIT_INVERT b3050 if b520")
        end = result.index("BIT_INVERT b3051", begin)
        result[begin:end] = ["BIT_INVERT b3050 if b1619"]
        result.remove("CZ q22 q3 if b520")
    return {i: result if i == LO else [] for i in range(LO, HI)}


def parse(lines):
    parsed = []
    for line in lines:
        body, _, guard = line.partition(" if ")
        op, *args = body.split()
        ws = tuple(int(x[1:]) for x in args if x.startswith("q"))
        bit = next((int(x[1:]) for x in args if x.startswith("b")), None)
        parsed.append((op, ws, bit, int(guard[1:]) if guard else None))
    return parsed


def evaluate(ops, entry, binit, transcript, one):
    q = entry[:]
    bits = binit.copy()
    stack = [True]
    phase_sign = 0
    charge = Counter()
    measured = []
    for op, w, bit, guard in ops:
        on = stack[-1] and (guard is None or bits.get(guard, 0))
        if op == "PUSH_CONDITION":
            stack.append(on)
        elif op == "POP_CONDITION":
            stack.pop()
        elif on:
            if op == "X":
                q[w[0]] ^= one
            elif op == "CX":
                q[w[1]] ^= q[w[0]]
            elif op == "CCX":
                q[w[2]] ^= q[w[0]] & q[w[1]]
                charge[op] += 1
            elif op in ("Z", "CZ", "CCZ"):
                sign = one
                for a in w:
                    sign &= q[a]
                phase_sign ^= sign
                if op == "CCZ":
                    charge[op] += 1
            elif op == "HMR":
                assert bit not in measured
                measured.append(bit)
                bits[bit] = transcript[bit]
                if bits[bit]:
                    phase_sign ^= q[w[0]]
                q[w[0]] = 0
            else:
                assert op == "BIT_INVERT"
                bits[bit] = 1 ^ bits.get(bit, 0)
    assert stack == [True] and set(measured) == set(COINS)
    return q, {k: v for k, v in bits.items() if k not in FRESH}, phase_sign, charge


def verify(lines, prepaid=False):
    replacement = edits(lines, prepaid)[LO]
    orig_lines = lines[LO:HI]
    if prepaid:
        orig_lines = [line for line in orig_lines if line != "CZ q22 q3 if b520"]
    orig, new = map(parse, (orig_lines, replacement))
    count = 1 << 11
    one = (1 << count) - 1
    planes = [sum(1 << x for x in range(count) if x >> j & 1) for j in range(11)]
    # Raw q0..q9 and A=F6 range independently. Other spectators pass through.
    entry = [planes[i % 11] for i in range(36)]
    entry[35] = 0
    a = entry[25] = planes[10]
    b = entry[31] = a & ~(entry[8] | entry[9])
    c = entry[27] = b & ~(entry[6] | entry[7])
    d = entry[22] = c & ~(entry[4] | entry[5])
    entry[24] = d & ~(entry[2] | entry[3])
    encoded = entry[:]
    encoded[31], encoded[22] = b ^ d, 0
    sums = [Counter(), Counter()]
    tapes = cases = 0
    for tape in product(range(2), repeat=1 + len(COINS)):
        active, *values = tape
        transcript = dict(zip(COINS, values))
        for switch in (None, *LINEAR):
            incoming = {520: active}
            if switch is not None:
                incoming[switch] = 1
            old = evaluate(orig, entry, incoming, transcript, one)
            new_result = evaluate(new, encoded, incoming, transcript, one)
            assert old[:3] == new_result[:3]
            if switch is None:
                sums[0].update(old[3])
                sums[1].update(new_result[3])
                tapes += 1
            cases += count
    assert tapes == 512
    assert sum(sums[0].values()) == 2 * tapes
    assert sum(sums[1].values()) - sum(sums[0].values()) == (14 if prepaid else 15) * tapes // 16
    print(f"Matched all 36 wires, all legacy bits, and sign (phase 0 or 4 mod 8)")
    print(f"{cases:,} comparisons, including all {tapes} control/measurement tapes")
    print(f"Gate totals across tapes: original {sums[0]}, compressed {sums[1]}")
    return replacement


def main():
    raw = SOURCE.read_bytes()
    assert sha256(raw).hexdigest() == PIN
    lines = raw.decode("ascii").splitlines()
    block = verify(lines, prepaid="--prepaid" in sys.argv)
    if "--emit-block" in sys.argv:
        print("\n".join(block))


if __name__ == "__main__":
    main()

