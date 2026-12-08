"""Apply the divider edits and check their Boolean and phase semantics in memory.

Run from the invsqrt worktree using Python 3.12. patch(source) returns bytes.
All PCs are zero-based physical KMX lines, including register declarations.
"""
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import product
from pathlib import Path
import re

SOURCE = Path("artifacts/20261201_breakthrough/verify_joint_m428125/invsqrt_joint_m428125.kmx")
SOURCE_SHA = "10279a33f611b2c99bb6c6a2a2d09b6f60c9cdb137df3339388cdea06e0cc413"
A = """CX q7 q23
HMR q35 b2500
BIT_INVERT b278 if b2500
HMR q35 b2501
BIT_INVERT b283 if b2501
Z q7 if b278
Z q34 if b278
CZ q7 q34 if b278
Z q7 if b283
Z q34 if b283
CZ q7 q34 if b283
CX q34 q7
X q7
SWAP q22 q34""".splitlines()
B = """CX q35 q7
CX q27 q7
CCX q23 q7 q34
CX q23 q34
X q34
CX q7 q23
CX q35 q23
CX q27 q23
CX q22 q23
X q23
SWAP q34 q23
HMR q22 b277
HMR q27 b282
Z q23 if b283""".splitlines()
# start, carry phase insertion, start of heavy path, end, clean scratch
ROWS = [
    (24498, 24585, 24660, 24879, (23, 27, 30, 34, 35)),
    (24919, 25008, 25085, 25304, (23, 27, 30, 34, 35)),
    (25436, 25530, 25611, 25839, (24, 27, 30, 34, 35)),
    (25975, 26060, 26128, 26303, (23, 24, 27, 30, 34, 35)),
    (26383, 26468, 26536, 26711, (23, 24, 27, 30, 34, 35)),
]
START = ["PUSH_CONDITION if b1408", "Z_POW q3 0.25", "Z_POW q4 0.5", "POP_CONDITION"]
ADD = ["PUSH_CONDITION if b1408", "Z_POW q34 0.25", "POP_CONDITION"]
END = ["PUSH_CONDITION if b1408", "Z_POW q3 1.75", "Z_POW q4 1.5", "POP_CONDITION"]
FWD = [(6347, 6358, A), (6404, 6415, B)]


def row_patch(lines, row, left, right):
    start, point, heavy, stop, _ = row
    assert lines[start + 1] == lines[start] + " if b1408"
    assert lines[point].startswith("CCX q34 q3 q4 if b")
    return (left + lines[start:start + 1] + lines[start + 2:point] + ADD
            + lines[point:heavy] + right)


def patch(source):
    assert sha256(source).hexdigest() == SOURCE_SHA
    lines = source.decode("ascii").splitlines()
    edits = FWD.copy()
    for i, row in enumerate(ROWS):
        lo, _, _, hi, _ = row
        edits.append((lo, hi, row_patch(lines, row, START if i == 0 else [],
                                        END if i == len(ROWS) - 1 else [])))
    for lo, hi, repl in reversed(edits):
        lines[lo:hi] = repl
    return ("\n".join(lines) + "\n").encode("ascii")


def parse(line):
    body, _, guard = line.partition(" if ")
    name, *args = body.split()
    if name == "Z_POW":
        args = [int(args[0][1:]), int(4 * Fraction(args[1]))]
    else:
        args = [int(arg[1:]) for arg in args]
    return name, args, int(guard[1:]) if guard else None


def flip(q, one, name, args):
    if name == "X":
        q[args[0]] ^= one
    elif name == "CX":
        a, t = args
        q[t] ^= q[a]
    elif name == "CCX":
        a, b, t = args
        q[t] ^= q[a] & q[b]
    elif name == "SWAP":
        a, b = args
        q[a], q[b] = q[b], q[a]
    elif name == "CSWAP":
        c, a, b = args
        swap = q[c] & (q[a] ^ q[b])
        q[a] ^= swap
        q[b] ^= swap
    else:
        raise ValueError(name)


def basis(k):
    one = (1 << (1 << k)) - 1
    return one, [(one // ((1 << (1 << i)) + 1)) << (1 << i) for i in range(k)]


def forward(lines):
    data_ops = {"X", "CX", "CCX", "SWAP", "CSWAP"}
    prefix = [parse(line) for line in lines[23:6347]]
    # These nine guarded affine sandwiches are the only feedback into data.
    guarded = [i + 23 for i, (op, _, b) in enumerate(prefix)
               if op in data_ops and b is not None]
    assert guarded == [44 + 22*i + j for i in range(9) for j in (0, 1, 4, 5)]
    for i in range(9):
        p = 44 + 22*i
        assert lines[p:p + 2] == lines[p + 4:p + 6]
        assert lines[p].startswith("CX q0 ") and lines[p+1].split()[0] == "X"
        assert lines[p].split()[2] == lines[p+1].split()[1]
        assert all(lines[k].startswith("CZ ") for k in (p + 2, p + 3))
    raw = [parse(l) for l in lines[6347:6415]]
    alt = [parse(l) for l in A + lines[6358:6404] + B]

    def evaluate(q, ops, one):
        phase = defaultdict(int)
        bits = {}
        for op, args, b in ops:
            if op == "HMR":
                t, h = args
                assert h not in bits
                bits[h] = {2500: 278, 2501: 283}.get(h, h)
                phase[bits[h]] ^= q[t]
                q[t] = 0
            elif op == "BIT_INVERT":
                t, = args
                assert t not in bits and b in bits
                bits[t] = bits[b]
            elif op in ("CZ", "Z", "NEG"):
                v = one
                for a in args:
                    v &= q[a]
                phase[bits[b] if b is not None else None] ^= v
            else:
                assert b is None
                flip(q, one, op, args)
        assert all(bits[h] == h for h in range(277, 284))
        return q, phase

    def core_before_second(q, ops, one):
        for op, args, b in ops[:6404 - 6347]:
            if op == "HMR":
                q[args[0]] = 0
            else:
                assert b is None
                flip(q, one, op, args)
        return q

    for h in (278, 283):
        assert not any(f"b{h}" in line.split() for line in lines[:6347])
    assert max(map(int, re.findall(r"\bb(\d+)\b", "\n".join(lines)))) < 2500
    tail = [parse(l) for l in lines[6415:6916]]
    seen = set()
    one, low = basis(16)
    for high in range(64):
        q = low + [one if high >> j & 1 else 0 for j in range(6)] + [0]*14
        for op, args, b in prefix:
            if op in data_ops and b is None:
                flip(q, one, op, args)
            elif op == "HMR":
                assert b is None
                q[args[0]] = 0
        assert q[22] == q[23] == q[35] == 0
        f, carry = q[7], q[34]
        mid = core_before_second(q.copy(), raw, one)
        p, d = mid[35], mid[27]
        assert not ((carry & p & d) | (one ^ (carry | p | d)))
        for i in range(16):
            w = one
            for j, plane in enumerate((f, carry, p, d)):
                w &= plane if i >> j & 1 else one ^ plane
            if w:
                seen.add(i)
        u, h = evaluate(q.copy(), raw, one)
        v, g = evaluate(q, alt, one)
        assert u == v
        assert set(h) == set(g) == set(range(277, 284))
        assert h == g
        for pc, (op, args, guard) in enumerate(tail, 6415):
            if pc == 6535:
                saved = u[24]
            if op in data_ops:
                assert guard is None
                flip(u, one, op, args)
            elif op == "HMR":
                assert guard is None
                u[args[0]] = 0
            else:
                assert op in ("Z", "CZ", "NEG")
        assert u[24] == saved
    assert len(seen) == 12
    print("forward: 2^22 inputs, 36 wires and b277..b283 matched")

# Boolean polynomials of classical outcomes. A monomial is a bit mask of IDs.
FALSE = frozenset()
TRUE = frozenset([0])


def mul(a, b):
    out = set()
    for x in a:
        for y in b:
            out.symmetric_difference_update([x | y])
    return frozenset(out)


def plan(lines, outer):
    bits = {1408: TRUE if outer else FALSE}
    stack = [TRUE]
    ops = []
    selectors = 0
    for line in lines:
        op, args, b = parse(line)
        guard = TRUE if b is None else bits.get(b, frozenset([1 << b]))
        enabled = mul(stack[-1], guard)
        if op == "PUSH_CONDITION":
            stack.append(enabled)
        elif op == "POP_CONDITION":
            stack.pop()
        elif op == "BIT_INVERT":
            t, = args
            bits[t] = bits.get(t, FALSE) ^ enabled
        else:
            if op == "HMR":
                t, h = args
                assert h not in bits
                bits[h] = mul(enabled, frozenset([1 << h]))
            if op not in ("Z", "CZ", "NEG"):
                for m in enabled:
                    selectors |= m
            ops.append((op, args, enabled))
    assert stack == [TRUE]
    return ops, selectors


def specialize(poly, mask, values):
    ans = set()
    for m in poly:
        if m & mask & ~values == 0:
            ans.symmetric_difference_update([m & ~mask])
    return ans


def evaluate_row(ops, q, one, mask, values):
    phase = defaultdict(int)
    rotation = [0, 0, 0]  # bit planes of phase in eighth turns, modulo eight
    charges = Counter()
    for op, args, formula in ops:
        g = specialize(formula, mask, values)
        if not g:
            continue
        if op in ("Z", "CZ", "NEG"):
            x = one
            for w in args:
                x &= q[w]
            for m in g:
                phase[m] ^= x
            continue
        assert g == {0}
        if op == "HMR":
            t, h = args
            for m in specialize({1 << h}, mask, values):
                phase[m] ^= q[t]
            q[t] = 0
        elif op == "Z_POW":
            t, ticks = args
            for i in range(3):
                if ticks >> i & 1:
                    carry = q[t]
                    for j in range(i, 3):
                        rotation[j], carry = rotation[j] ^ carry, rotation[j] & carry
            if ticks % 2:
                charges["T"] += 1
        else:
            flip(q, one, op, args)
            if op == "CCX":
                charges["CCX"] += 1
    return q, phase, rotation, charges


def check_clean_entries(lines):
    # Find the last write, including both outputs of SWAP and CSWAP.
    clean = ROWS[0][-1]
    last = {}
    depth = 0
    for p, line in enumerate(lines[:ROWS[0][0]]):
        op = line.split()[0]
        if op == "PUSH_CONDITION":
            depth += 1
        elif op == "POP_CONDITION":
            depth -= 1
        elif op in ("CX", "CCX", "X", "SWAP", "CSWAP", "HMR"):
            _, a, guard = parse(line)
            targets = (a[0],) if op == "HMR" else a[-2:] if op in ("SWAP", "CSWAP") else a[-1:]
            for w in targets:
                last[w] = (op, p, depth, guard)
    assert depth == 0
    for w, pc in zip(clean, (24431, 24317, 24424, 24215, 24417)):
        assert last[w] == ("HMR", pc, 0, None)
    for old, new in zip(ROWS, ROWS[1:]):
        q = [FALSE if i in old[-1] else frozenset([1 << i]) for i in range(36)]
        for line in lines[old[3]:new[0]]:
            op, a, b = parse(line)
            if op == "CZ":
                continue
            assert b is None
            if op == "HMR":
                q[a[0]] = FALSE
            elif op == "CCX":
                q[a[2]] ^= mul(q[a[0]], q[a[1]])
            elif op == "CX":
                q[a[1]] ^= q[a[0]]
            else:
                assert op == "X"
                q[a[0]] ^= TRUE
        assert all(not q[t] for t in new[-1])


def inverse(lines):
    check_clean_entries(lines)
    savings = Counter()
    before = Counter()
    after = Counter()
    for i, row in enumerate(ROWS):
        lo, point, heavy, hi, clean = row
        other_lines = "\n".join(lines[:lo] + lines[hi:])
        written = {int(l.split()[1 if l.startswith("BIT_INVERT") else 2][1:])
                   for l in lines[lo:hi] if l.startswith(("HMR ", "BIT_INVERT "))}
        assert not written.intersection(map(int, re.findall(r"\bb(\d+)\b", other_lines)))
        original = lines[lo:hi]
        # Both endpoints are used in the per-row identity. Identical bit
        # values at successive row boundaries cancel the inner endpoints.
        local = row_patch(lines, row, START, END)
        use = {int(w) for line in original for w in re.findall(r"\bq(\d+)\b", line)}
        free = sorted(use - set(clean))
        one, variables = basis(len(free))
        initial = [0]*36
        for w, value in zip(free, variables):
            initial[w] = value
        # Spectators in neither schedule are arbitrary identity wires.
        assert {int(w) for l in local for w in re.findall(r"\bq(\d+)\b", l)} <= use
        if i:
            gap = lines[ROWS[i-1][3]:lo]
            for t in (3, 4):
                assert [l for l in gap if f"q{t}" in l.split()] == [f"X q{t}"]*2
        for outer in (0, 1):
            raw, sel0 = plan(original, outer)
            new, sel1 = plan(local, outer)
            mask = sel0 | sel1
            ids = [t for t in range(mask.bit_length()) if mask >> t & 1]
            weight = Fraction(1, 2 << len(ids))
            for choice in product((0, 1), repeat=len(ids)):
                values = sum(v << j for v, j in zip(choice, ids))
                u, h, r, c = evaluate_row(raw, initial.copy(), one, mask, values)
                v, g, z, d = evaluate_row(new, initial.copy(), one, mask, values)
                assert u == v and all(u[t] == 0 for t in clean)
                assert r == [0, 0, 0] and z[:2] == [0, 0]
                assert all(h[m] ^ g[m] == (z[2] if m == 0 else 0)
                           for m in set(h) | set(g) | {0})
                for key in ("CCX", "T"):
                    before[key] += weight*c[key]
                    after[key] += weight*d[key]
                    savings[key] += weight*(c[key] - d[key])
            print(f"row {i+1}, b1408={outer}: {len(free)} inputs, {1<<len(ids)} schedules")
    # The four inner pairs each contain two odd quarter-angle gates on
    # the enabled half of shots. Their cancellation removes four mean T.
    after["T"] -= 4
    savings["T"] += 4
    print("five row costs", dict(before), dict(after))
    assert savings == {"CCX": Fraction(5,4), "T": Fraction(-7,2)}
    return savings


def late_groups(lines):
    region = lines[30720:32681]
    gates = [line for line in region if line.startswith("CCX ")]
    assert len(gates) == 95 and sum(" if " in line for line in gates) == 25
    degrees = []
    for guard in range(1601, 1618):
        start = next(i for i, l in enumerate(region)
                     if l.startswith("HMR ") and l.split()[-1] == f"b{guard}") + 1
        stop = max(i for i, l in enumerate(region) if l.endswith(f" if b{guard}")) + 5
        body = region[start:stop]
        clean = {parse(l)[1][-1] for l in body if l.startswith("CCX ")}
        data = sorted({int(x) for l in body for x in re.findall(r"\bq(\d+)\b", l)} - clean)
        one, planes = basis(len(data))
        q = [0]*36
        for w, plane in zip(data, planes):
            q[w] = plane
        entry = q.copy()
        phase = 0
        stack = [True]
        for l in body:
            op, args, b = parse(l)
            on = stack[-1] and (b is None or b == guard)
            if op == "PUSH_CONDITION":
                stack.append(on)
            elif op == "POP_CONDITION":
                stack.pop()
            elif on:
                if op == "HMR":
                    q[args[0]] = 0  # inspect the branch with zero new HMR bits
                elif op == "Z":
                    phase ^= q[args[0]]
                elif op == "CZ":
                    phase ^= q[args[0]] & q[args[1]]
                else:
                    flip(q, one, op, args)
        assert q == entry and stack == [True]
        anf = [(phase >> j) & 1 for j in range(1 << len(data))]
        for j in range(len(data)):
            for mask in range(1 << len(data)):
                if mask >> j & 1:
                    anf[mask] ^= anf[mask ^ (1 << j)]
        deg = max(mask.bit_count() for mask, v in enumerate(anf) if v)
        assert deg == sum(l.startswith("CCX ") for l in body) + 2
        degrees.append(deg)
    print("late local degrees", degrees)


if __name__ == "__main__":
    source = SOURCE.read_bytes()
    candidate = patch(source)
    lines = source.decode("ascii").splitlines()
    assert sum(l.startswith("CCX ") for l in lines[6347:6415]) == 7
    assert sum(l.startswith("CCX ") for l in A + lines[6358:6404] + B) == 6
    assert max(map(int, re.findall(rb"\bq(\d+)\b", candidate))) == 35
    assert max(map(int, re.findall(rb"\bb(\d+)\b", candidate))) == 2501
    forward(lines)
    inverse(lines)
    late_groups(lines)
    print("candidate", len(candidate.splitlines()), sha256(candidate).hexdigest())
