"""Generate and exhaustively check the Phaser D replacement. No file is written."""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "artifacts/20261201_breakthrough/verify_joint_m565625/invsqrt_joint_m565625.kmx"
PARENT = "17d8a2a2bcdc72aea7484135645f1961844e4bf85e7c10aee3500bfe3a3d8803"
LO, HI = 11320, 11451
SELECTORS = (0, 1, 2, 4, 5, 6, 9, 10, 11, 13, 14)
WIRES = (20, 28, 32, 33, 21, 26, 34)
INCOMING = (291, 503, 513, 514, 515, 517)
OLD_COINS = (1718, 518, 519, 520)
NEW_COINS = (2800, 2801, 2802, 2803)

REPLACEMENT = """Z q20 if b291
CZ q20 q28 if b291
CZ q20 q33 if b291
CZ q20 q19 if b291
CZ q32 q21 if b503
CZ q21 q19 if b503
CZ q32 q21 if b515
CZ q21 q19 if b515
PUSH_CONDITION if b513
Z q28 if b517
Z q33 if b517
Z q19 if b517
CZ q20 q28 if b517
CZ q20 q33 if b517
CZ q20 q19 if b517
CZ q28 q34 if b517
CZ q32 q34 if b517
POP_CONDITION
PUSH_CONDITION if b514
Z q20 if b517
POP_CONDITION
PUSH_CONDITION if b514
CZ q20 q28 if b517
POP_CONDITION
PUSH_CONDITION if b514
CZ q20 q33 if b517
POP_CONDITION
PUSH_CONDITION if b514
CZ q20 q19 if b517
POP_CONDITION
CCX q19 q21 q18
CZ q20 q18 if b291
PUSH_CONDITION if b513
CZ q28 q18 if b517
POP_CONDITION
CX q18 q19
CX q19 q18
HMR q18 b2800
Z q32 if b2800
CZ q32 q33 if b2800
CX q26 q28
CX q34 q28
CCX q28 q20 q18
CZ q33 q18 if b291
PUSH_CONDITION if b513
CZ q32 q18 if b517
CZ q33 q18 if b517
POP_CONDITION
PUSH_CONDITION if b514
CZ q33 q18 if b517
POP_CONDITION
PUSH_CONDITION if b514
CZ q3 q18 if b517
POP_CONDITION
PUSH_CONDITION if b514
CZ q7 q18 if b517
POP_CONDITION
CX q18 q28
Z_POW q28 1.75
CX q18 q28
CX q34 q28
CX q26 q28
CX q34 q20
CX q19 q20
CX q34 q28
CX q19 q28
CCX q20 q28 q18
CZ q33 q18 if b291
PUSH_CONDITION if b513
CZ q32 q18 if b517
POP_CONDITION
PUSH_CONDITION if b514
CZ q33 q18 if b517
POP_CONDITION
CX q19 q28
CX q34 q28
CX q19 q20
CX q34 q20
CX q20 q18
CX q34 q18
CX q19 q18
CX q28 q18
CX q33 q18
CX q19 q33
CX q18 q33
Z_POW q33 1.9990234374820622319999999999999999999976552825809140243993391292810498348119748588292039770397678921654005534946918487548828125
CX q18 q33
CX q19 q33
SWAP q19 q18
HMR q18 b2801
Z q32 if b2801
CZ q32 q33 if b2801
CZ q32 q21 if b2801
CX q19 q34
CCX q34 q20 q18
PUSH_CONDITION if b513
CZ q26 q18 if b517
CZ q19 q18 if b517
POP_CONDITION
PUSH_CONDITION if b514
CZ q3 q18 if b517
POP_CONDITION
PUSH_CONDITION if b514
CZ q7 q18 if b517
POP_CONDITION
CX q19 q34
CX q26 q28
CX q34 q28
CX q18 q28
X q28
Z_POW q28 1.75
X q28
CX q18 q28
CX q34 q28
CX q26 q28
CX q19 q18
CX q18 q19
CX q34 q20
CX q19 q20
CCX q20 q28 q18
CX q19 q20
CX q34 q20
X q18
Z_POW q18 1.984375000177087817000000000000000000001987146702255292939125439617873662948627610093203788022009348424035124480724334716796875
X q18
HMR q19 b2802
Z q18 if b2802
CZ q20 q28 if b2802
CZ q20 q26 if b2802
CZ q28 q18 if b2802
HMR q18 b2803
Z q20 if b2803
Z q28 if b2803
Z q33 if b2803
CZ q20 q28 if b2803
CZ q20 q32 if b2803
CZ q20 q34 if b2803
CZ q28 q32 if b2803
CZ q32 q33 if b2803
CX q33 q19 if b2801
CX q20 q19 if b2803
CX q28 q19 if b2803
CX q33 q19 if b2803
BIT_INVERT b2804 if b2801
BIT_INVERT b2804 if b2803
PUSH_CONDITION if b2801
BIT_INVERT b2804 if b2803
POP_CONDITION
CCZ q32 q21 q19 if b2804
CX q33 q19 if b2803
CX q28 q19 if b2803
CX q20 q19 if b2803
CX q33 q19 if b2801
BIT_INVERT b1718 if b2800
BIT_INVERT b518 if b2801
BIT_INVERT b519 if b2802
BIT_INVERT b520 if b2802
BIT_INVERT b520 if b2803
BIT_INVERT b521 if b518
BIT_INVERT b521 if b520
BIT_INVERT b522 if b515
BIT_INVERT b522 if b521
BIT_INVERT b522 if b503""".splitlines()


def read_parent():
    raw = SOURCE.read_bytes()
    assert sha256(raw).hexdigest() == PARENT
    assert raw.endswith(b"\n")
    return raw.decode("ascii").splitlines()


def candidate_bytes(lines):
    return ("\n".join(lines[:LO] + REPLACEMENT + lines[HI:]) + "\n").encode("ascii")


def parse(line):
    body, _, guard = line.partition(" if ")
    op, *args = body.split()
    wires = tuple(int(s[1:]) for s in args if s.startswith("q"))
    bit = next((int(s[1:]) for s in args if s.startswith("b")), None)
    angle = args[-1] if op == "Z_POW" else None
    return op, wires, bit, int(guard[1:]) if guard else None, angle


def prefix_patterns(lines):
    # Coherent basis values entering D are independent of the HMR outcomes.
    # The first nine conditional CX/X pairs undo each other across diagonal signs.
    value_ops = {"X", "CX", "CCX", "SWAP", "CSWAP", "HMR"}
    stack = []
    prefix = []
    guarded = []
    for i, line in enumerate(lines[:LO]):
        op, w, bit, guard, _ = parse(line)
        if op == "PUSH_CONDITION":
            stack.append(guard)
        elif op == "POP_CONDITION":
            stack.pop()
        elif i == 10716:
            assert line == "CCZ q18 q3 q0 if b474"
            prefix.append(("observe_b474",w))
        elif op in value_ops:
            if guard is not None or stack:
                guarded.append(i)
            else:
                prefix.append((op,w))
    assert not stack
    proven = []
    for j in range(9):
        i = 44 + 22*j
        assert lines[i:i+2] == lines[i+4:i+6]
        assert [parse(l)[0] for l in lines[i:i+6]] == ["CX","X","CZ","CZ","CX","X"]
        assert parse(lines[i])[1][1:] == parse(lines[i+1])[1]
        proven.extend([i,i+1,i+4,i+5])
    assert guarded == proven + [11236]
    assert lines[11236] == "CCX q28 q20 q19 if b2124"
    assert all(" if b2124" in line for line in lines if "b2124" in line.split())

    step = 65536
    max_x = 3133452
    ones = (1 << step) - 1
    low = [(ones // ((1 << (2 << j))-1)) * (((1 << (1 << j))-1) << (1 << j))
           for j in range(16)]
    patterns = set()
    b474_rows = 0
    for start in range(0, max_x+1, step):
        valid = (1 << min(step, max_x+1-start)) - 1
        if start == 0:
            valid ^= 1
        q = low + [ones if start >> j & 1 else 0 for j in range(16,22)] + [0]*14
        for op,w in prefix:
            if op == "observe_b474":
                band = ((1<<256)-(1<<64)) if start==0 else 0
                assert ((q[18]^band) & valid) == 0
                b474_rows += (q[18]&q[3]&q[0]&valid).bit_count()
            elif op == "X":
                q[w[0]] ^= ones
            elif op == "CX":
                q[w[1]] ^= q[w[0]]
            elif op == "CCX":
                q[w[2]] ^= q[w[0]] & q[w[1]]
            elif op == "HMR":
                q[w[0]] = 0
            else:
                a,b = w[-2:]
                diff = q[a] ^ q[b]
                if op == "CSWAP":
                    diff &= q[w[0]]
                q[a] ^= diff
                q[b] ^= diff
        assert q[18] & valid == 0
        assert (q[19] ^ (q[32] & ~q[33])) & valid == 0
        groups = [(0, valid)]
        for k,j in enumerate(WIRES):
            groups = [(x+(b<<k), y) for x,m in groups
                      for b,y in ((0,m & ~q[j]),(1,m & q[j])) if y]
        patterns.update(x for x,_ in groups)
    assert sorted({p & 15 for p in patterns}) == list(SELECTORS)
    assert b474_rows == 47
    assert len(patterns) == 80
    return patterns


def evaluate(operations, entry, incoming, coins, one):
    q = entry.copy()
    bits = incoming.copy()
    stack = [one]
    phase = [0,0,0]  # coefficient of pi/4 in binary, one bit plane per position
    rotations = []
    counted = Counter()
    for op,w,b,guard,angle in operations:
        on = stack[-1] & (one if guard is None else bits.get(guard,0))
        if op == "PUSH_CONDITION":
            stack.append(on)
        elif op == "POP_CONDITION":
            stack.pop()
        elif op == "BIT_INVERT":
            bits[b] = bits.get(b,0) ^ on
        elif op == "X":
            q[w[0]] ^= on
        elif op == "CX":
            q[w[1]] ^= on & q[w[0]]
        elif op == "SWAP":
            a,c = w
            v = (q[a] ^ q[c]) & on
            q[a] ^= v
            q[c] ^= v
        elif op == "CCX":
            q[w[2]] ^= on & q[w[0]] & q[w[1]]
            counted["CCX"] += on.bit_count()
        elif op == "HMR":
            assert on == one
            bits[b] = coins[b]
            phase[2] ^= q[w[0]] & coins[b]
            q[w[0]] = 0
        elif op in {"Z","CZ","CCZ","NEG"}:
            v = on
            for j in w:
                v &= q[j]
            phase[2] ^= v
            if op == "CCZ":
                counted["CCZ"] += on.bit_count()
        elif op == "Z_POW":
            v = on & q[w[0]]
            if angle == "1.75":
                counted["T"] += on.bit_count()
                # Add 7 modulo 8, equivalently subtract 1 on selected trajectories.
                borrow = v
                for k in range(3):
                    phase[k], borrow = phase[k] ^ borrow, borrow & ~phase[k]
            else:
                rotations.append((angle,v))
        else:
            raise ValueError(op)
    assert len(stack) == 1
    return q, bits, phase, rotations, counted


def verify(lines):
    patterns = prefix_patterns(lines)
    original = list(map(parse,lines[LO:HI]))
    patched = list(map(parse,REPLACEMENT))
    used = {j for _,ws,_,_,_ in original+patched for j in ws}
    assert used == set(WIRES) | {3,7,18,19}
    assert not any(set(NEW_COINS+(2804,)) & {int(t[1:]) for t in l.split() if t.startswith("b")}
                   for l in lines)
    assert all(not any(f"b{b}" in l.split() for b in OLD_COINS+(521,522)) for l in lines[:LO])
    # All incoming guards are independent here, including b517. This enlarges the domain.
    n = 1 << (len(INCOMING)+4)
    one = (1 << n)-1
    variables = [sum((k >> j & 1) << k for k in range(n)) for j in range(10)]
    new_coins = dict(zip(NEW_COINS,variables[:4]))
    u,v,w,z = variables[:4]
    old_coins = dict(zip(OLD_COINS,(u,v,w,w^z)))
    incoming = dict(zip(INCOMING,variables[4:]))
    total = 0
    delta = Counter()
    for sel,(t,j,k,a,b) in product(SELECTORS,product(range(2),repeat=5)):
        entry = [0]*36
        for bit,idx in enumerate(WIRES[:4]):
            entry[idx] = one if sel >> bit & 1 else 0
        for idx,x in zip((21,26,34,3,7),(t,j,k,a,b)):
            entry[idx] = one if x else 0
        entry[19] = entry[32] & ~entry[33]
        before = evaluate(original,entry,incoming,old_coins,one)
        after = evaluate(patched,entry,incoming,new_coins,one)
        assert before[0] == after[0]
        assert before[1] == {key:val for key,val in after[1].items() if key<2800}
        assert before[2:4] == after[2:4]
        for name in ("CCX","CCZ","T"):
            delta[name] += after[-1][name] - before[-1][name]
        total += n
    rates = {name:Fraction(diff,total) for name,diff in delta.items()}
    assert rates == {"CCX": -1, "CCZ": Fraction(1,4), "T":1}
    print(f"{len(patterns)} reachable cut words, {total:,} exact state/transcript combinations")
    print("Expected per-shot changes",rates)
    print("Candidate SHA-256",sha256(candidate_bytes(lines)).hexdigest())


if __name__ == "__main__":
    parent = read_parent()
    if sys.argv[1:] == ["--emit-block"]:
        print("\n".join(REPLACEMENT))
    elif not sys.argv[1:]:
        verify(parent)
    else:
        raise SystemExit("Use no arguments for the local check, or --emit-block for KMX.")
