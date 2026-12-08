"""Reconstruct the HO1 phase-repair coefficients on x=1, 2, 3 in m653125.

PCs count physical lines from zero. The basis trace sets all HMR outcomes to
zero. Each coefficient trace changes only its specified forward outcome. Phases in
the two HO1 windows and the three middle fixups are tracked modulo eight.
"""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[3]
DEFAULT = ROOT / "artifacts/20261201_breakthrough/verify_joint_m653125/invsqrt_joint_m653125.kmx"
DIGEST = "d4da52f7c7c6828693a46a36a802ac061a919356c61fbcf62165a8ed171dab73"
FWD = (5642, 6279)
INV = (24518, 25806)
MIDDLE = (9663, 9997)
PREDICATES = (10119, 10175, 10211)
CUTS = (*FWD, *MIDDLE, *PREDICATES, *INV)
FORWARD_COINS = range(243, 274)
FIXUPS = (475, 476, 477)
LANES = 0b111
ANGLES = {"0.25": 1, "0.5": 2, "1.5": 6, "1.75": 7}


def parse(line):
    terms = line.split()
    op = terms[0]
    guard = None
    if len(terms) > 2 and terms[-2] == "if":
        guard = int(terms[-1][1:])
        terms = terms[:-2]
    if op in ("APPEND_TO_REGISTER", "REGISTER"):
        return op, (), guard
    args = tuple(int(s[1:]) if s.startswith(("b", "q")) else s for s in terms[1:])
    return op, args, guard


class Trace:
    def __init__(self, q, bits=()):
        self.q = list(q)
        self.bits = set(bits)
        self.stack = [True]
        self.phase = [0, 0, 0]
        self.measured = {}

    def add_phase(self, lanes, exponent):
        for k in range(3):
            if exponent >> k & 1:
                carry = lanes
                for j in range(k, 3):
                    carry, self.phase[j] = carry & self.phase[j], carry ^ self.phase[j]

    def step(self, instruction, coin=None, track_phase=False):
        op, a, guard = instruction
        enabled = self.stack[-1] and (guard is None or guard in self.bits)
        if op == "PUSH_CONDITION":
            self.stack.append(enabled)
        elif op == "POP_CONDITION":
            self.stack.pop()
        elif enabled:
            q = self.q
            if op == "BIT_INVERT":
                self.bits.symmetric_difference_update((a[0],))
            elif op == "BIT_STORE0":
                self.bits.discard(a[0])
            elif op == "HMR":
                wire, bit = a
                if track_phase:
                    self.measured[bit] = q[wire]
                if bit == coin:
                    self.bits.add(bit)
                    if track_phase:
                        self.add_phase(q[wire], 4)
                else:
                    self.bits.discard(bit)
                q[wire] = 0
            elif op == "X":
                q[a[0]] ^= LANES
            elif op == "CX":
                q[a[1]] ^= q[a[0]]
            elif op == "CCX":
                q[a[2]] ^= q[a[0]] & q[a[1]]
            elif op in ("SWAP", "CSWAP"):
                i, j = a[-2:]
                delta = q[i] ^ q[j]
                if op == "CSWAP":
                    delta &= q[a[0]]
                q[i] ^= delta
                q[j] ^= delta
            elif op in ("NEG", "Z", "CZ", "CCZ"):
                if track_phase:
                    lanes = LANES
                    for wire in a:
                        lanes &= q[wire]
                    self.add_phase(lanes, 4)
            elif op == "Z_POW":
                if track_phase:
                    self.add_phase(q[a[0]], ANGLES[a[1]])
            elif op not in ("APPEND_TO_REGISTER", "REGISTER"):
                raise ValueError(op)

    def window(self, instructions, coin=None):
        for instruction in instructions:
            self.step(instruction, coin, track_phase=True)
        assert self.stack == [True] and self.phase[:2] == [0, 0]
        return self.phase[2]


def data_words(q):
    return tuple(sum((mask >> i & 1) << j for j, mask in enumerate(q)) for i in range(3))


CANDIDATE = ROOT / "artifacts/20261202_ho1/ho1_local_four.kmx"
CANDIDATE_DIGEST = "aac69f076241b9536c94f13e8d21e90f505fa7e323d8c408774eafbe8ff4569d"
ALL_COINS = (*FORWARD_COINS, *range(1691, 1699))
SETTLED = {243, 248, 255, 260}
# Four six-line additions, then five lines removed, then four six-line removals.
NEW_CUTS = (5642, 6303, 9687, 10016, 10138, 10194, 10230, 24537, 25801)


def paired_paths(lines, pc, entry, labels):
    """Run the actual middle on each tape, tracking its three gated signs."""
    f0, f1, mid0, mid1, p0, p1, p2, i0, i1 = pc
    body = [parse(line) for line in lines[f0:i1]]
    mid_gates = {p0, p1, p2}
    chunks = []
    for start, stop in zip(pc, pc[1:]):
        window = start in (f0, i0)
        middle_sign = start in mid_gates
        if middle_sign:
            expected = FIXUPS[(p0, p1, p2).index(start)]
            assert body[start - f0][2] == expected
        chunks.append((body[start-f0:stop-f0], window, middle_sign))
    measured_labels = {a[1] for op, a, _ in chunks[0][0] if op == "HMR"}
    assert measured_labels == set(labels)
    # The only classical differences leaving the forward window can reach
    # external quantum gates via these three parity accumulators.
    for i in range(f1, i0):
        op, args, guard = body[i - f0]
        if guard in measured_labels:
            assert mid0 <= i < mid1 and op == "BIT_INVERT" and args[0] in FIXUPS
        if guard in FIXUPS:
            assert i == (p0, p1, p2)[FIXUPS.index(guard)]
    results = []
    for coin in (None, *labels):
        trace = Trace(*entry)
        states = [tuple(trace.q)]
        guards = []
        signs = []
        for operations, window, middle_sign in chunks:
            first = 0
            if middle_sign:
                gate = operations[0]
                guards.append(gate[2] in trace.bits)
                trace.step(gate, coin, track_phase=True)
                first = 1
            if window:
                for gate in operations:
                    trace.step(gate, coin, track_phase=True)
            else:
                for ix in range(first, len(operations)):
                    trace.step(operations[ix], coin)
            assert trace.stack == [True] and trace.phase[:2] == [0, 0]
            states.append(tuple(trace.q))
            if window or middle_sign:
                signs.append(trace.phase[2])
                trace.phase = [0, 0, 0]
        f, m0, m1, m2, r = signs
        results.append((states, guards, (f, m0 ^ m1 ^ m2, r), trace.bits))
    return results


def compare_candidate(parent_raw, path, entry):
    new_raw = path.read_bytes()
    assert sha256(new_raw).hexdigest() == CANDIDATE_DIGEST
    old = parent_raw.decode("ascii").splitlines()
    new = new_raw.decode("ascii").splitlines()
    # All intervening data gates and all suffix instructions must be identical.
    for lo, hi in ((None, 0), (1, 2), (3, 7), (8, None)):
        old_lo, new_lo = (None, None) if lo is None else (CUTS[lo], NEW_CUTS[lo])
        old_hi, new_hi = (None, None) if hi is None else (CUTS[hi], NEW_CUTS[hi])
        assert old[old_lo:old_hi] == new[new_lo:new_hi]
    for lines, pc in ((old, CUTS), (new, NEW_CUTS)):
        assert all(s.startswith("BIT_INVERT ") for s in lines[pc[2]:pc[3]])
    suffix_guards = {parse(s)[2] for s in old[INV[1]:]}
    original = paired_paths(old, CUTS, entry, ALL_COINS)
    paired = paired_paths(new, NEW_CUTS, entry, range(3200, 3239))
    for bit, a, b in zip((None, *ALL_COINS), original, paired):
        old_q, old_guards, old_parts, old_bits = a
        new_q, new_guards, new_parts, new_bits = b
        assert old_q == new_q, ("quantum cut", bit)
        assert all(x == y for x, y in zip(old_q, original[0][0])), ("baseline data", bit)
        assert not (old_bits ^ new_bits) & suffix_guards, ("suffix guard", bit)
        if bit in SETTLED:
            assert not any(new_guards) and new_parts == (0, 0, 0)
            print(f"b{bit}: old F/mid/I {old_parts}, replacement {new_parts}")
        else:
            assert old_guards == new_guards and old_parts == new_parts, bit
        assert old_parts[0] ^ old_parts[1] ^ old_parts[2] == 0
        assert new_parts[0] ^ new_parts[1] ^ new_parts[2] == 0
    print("Candidate matched all 36 wires at all nine cuts on the zero tape and 39 mapped single-coin tapes.")
    print("Compared the two window signs and the three executed middle fixups; suffix bytes and live guards match.")

def main(path, candidate_path):
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == DIGEST
    trace = Trace([5, 6] + [0] * 34)
    cuts = {}
    bodies = {FWD: [], INV: []}
    contributions = defaultdict(set)
    middle_predicates = []
    for pc, line in enumerate(raw.decode("ascii").splitlines()):
        op, args, guard = ins = parse(line)
        if pc in CUTS:
            assert trace.stack == [True]
            cuts[pc] = tuple(trace.q), frozenset(trace.bits)
        if pc in PREDICATES:
            expected = FIXUPS[PREDICATES.index(pc)]
            assert guard == expected and op in ("Z", "CZ")
            mask = LANES
            for wire in args:
                mask &= trace.q[wire]
            middle_predicates.append(mask)
        in_inverse = INV[0] <= pc < INV[1]
        if guard in FORWARD_COINS and not in_inverse:
            assert MIDDLE[0] <= pc < MIDDLE[1] and op == "BIT_INVERT" and args[0] in FIXUPS
            assert args[0] not in contributions[guard]
            contributions[guard].add(args[0])
        if FWD[0] <= pc < FWD[1]:
            bodies[FWD].append(ins)
        elif in_inverse:
            bodies[INV].append(ins)
        if pc < INV[1]:
            trace.step(ins)

    for pc in CUTS:
        print(f"before PC {pc:5}    " + " ".join(f"{v:09x}" for v in data_words(cuts[pc][0])))
    for start, end in (FWD, INV):
        delta = [a ^ b for a, b in zip(data_words(cuts[start][0]), data_words(cuts[end][0]))]
        print(f"XOR [{start},{end})  " + " ".join(f"{v:09x}" for v in delta))
    assert middle_predicates == [1, 6, 4]
    print("b475,b476,b477 quantum predicates, lane bit x-1:", middle_predicates)

    zero_forward = Trace(*cuts[FWD[0]])
    zero_inverse = Trace(*cuts[INV[0]])
    assert zero_forward.window(bodies[FWD]) == zero_inverse.window(bodies[INV]) == 0
    coin1408 = Trace(*cuts[INV[0]])
    assert coin1408.window(bodies[INV], coin=1408) == 0
    assert tuple(coin1408.q) == cuts[INV[1]][0]
    print("b1408=1 inverse phase planes on the three inputs:", coin1408.phase)

    hits = {bit: [] for bit in FIXUPS}
    print("coin  FWD  INV  XOR  coefficients(b475,b476,b477), lane masks in decimal")
    for bit in FORWARD_COINS:
        forward = Trace(*cuts[FWD[0]])
        start_q, start_bits = cuts[INV[0]]
        assert bit not in start_bits
        inverse = Trace(start_q, start_bits | {bit})
        f = forward.window(bodies[FWD], coin=bit)
        r = inverse.window(bodies[INV])
        assert f == zero_forward.measured[bit]
        assert tuple(forward.q) == cuts[FWD[1]][0] and tuple(inverse.q) == cuts[INV[1]][0]
        residual = f ^ r
        # The measured predicates are 001, 110 and 100 in lane-mask notation.
        coeffs = (residual & 1, (residual >> 1) & 1, ((residual >> 2) ^ (residual >> 1)) & 1)
        predicted = {label for label, value in zip(FIXUPS, coeffs) if value}
        assert predicted == contributions[bit], (bit, predicted, contributions[bit])
        print(f"b{bit}   {f}    {r}    {residual}    " + "".join(map(str, coeffs)))
        for label in predicted:
            hits[label].append(bit)
    assert [len(hits[label]) for label in FIXUPS] == [8, 16, 13]
    for label, bits in hits.items():
        print(f"b{label} ({len(bits)} terms):", *bits)
    print("37 forward-coin contributions reconstructed.")
    compare_candidate(raw, candidate_path, cuts[FWD[0]])


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT,
         Path(sys.argv[2]) if len(sys.argv) > 2 else CANDIDATE)
