"""Forward-divider carry search on the exact m565625 text. Zero-based physical lines.

The independent AND counts below concern Boolean data at the specified cuts.
Dropping HMR phases in a lower bound enlarges the class of possible circuits.
They are not optimality bounds for schedules that change the cuts.
"""
from collections import Counter
from itertools import combinations
from random import Random

from semantics import parse, source_lines

DATA = {"X", "CX", "CCX", "CSWAP", "SWAP", "HMR"}
END = 9139  # before CCX q32 q33 q20, start of the scale-flag computation
SELECTORS = [
    (6551, 6574, (18, 19, 20, 21, 34), 2),
    (6643, 6679, (18, 19, 20, 21, 34), 2),
    (6759, 6788, (18, 19, 20, 21, 34), 2),
    (6878, 6922, (17, 18, 19, 20, 21, 34), 3),
]


def edits(lines):
    assert lines[6541] == "CX q24 q9" and lines[6921] == "CCX q27 q22 q24"
    return {}


def operations(lines):
    ops = [parse(l) for l in lines[:END]]
    guarded = [i for i, (op, _, g) in enumerate(ops) if op in DATA and g is not None]
    expected = [44+22*i+j for i in range(9) for j in (0, 1, 4, 5)]
    assert guarded == expected
    for pc in expected[::4]:
        assert lines[pc:pc+2] == lines[pc+4:pc+6]
        assert lines[pc].startswith("CX q0 ") and lines[pc+1].startswith("X ")
        assert lines[pc].split()[2] == lines[pc+1].split()[1]
        assert all(l.startswith("CZ ") for l in lines[pc+2:pc+4])
    assert all(op not in {"PUSH_CONDITION", "POP_CONDITION"} for op, _, _ in ops)
    return [(op, a) if g is None and op in DATA else ("", ()) for op, a, g in ops]


def step(q, op, a, ones):
    if op == "X":
        q[a[0]] ^= ones
    elif op == "CX":
        q[a[1]] ^= q[a[0]]
    elif op == "CCX":
        q[a[2]] ^= q[a[0]] & q[a[1]]
    elif op == "SWAP":
        u, v = a
        q[u], q[v] = q[v], q[u]
    elif op == "CSWAP":
        h, u, v = a
        diff = q[h] & (q[u] ^ q[v])
        q[u] ^= diff
        q[v] ^= diff
    elif op == "HMR":
        q[a[0]] = 0


def insert(basis, col):
    while col:
        p = col.bit_length()
        if p not in basis:
            basis[p] = col
            return True
        col ^= basis[p]
    return False


def span(cols):
    basis = {}
    for c in cols:
        insert(basis, c)
    return basis


def parities(cols):
    out = [0]
    for col in cols:
        out += [c ^ col for c in out]
    return out


def fits(cols, f, domain):
    basis = span(c & domain for c in cols)
    return not insert(basis, f & domain)


def rejects_cubic(care, target, n):
    # If the last AND ignores the second AND, three gates have degree at most three.
    variables = [sum(1 << i for i in range(1 << n) if i >> j & 1) & care
                 for j in range(n)]
    cols = [care, *variables, *(a & b for a, b in combinations(variables, 2))]
    cols.extend(a & b & c for a, b, c in combinations(variables, 3))
    return not fits(cols, target, care)


def can_synthesize(care, target, n, gates):
    """One level of affine restrictions per AND after the first.

    With final AND using g2, rewrite the output as L(x,g1) XOR
    A(x,g1)*(g2 XOR B(x,g1)); complements absorb any standalone g2.
    One side of the A cut must be affine, and the other one-AND.
    The same criterion with one fewer gate handles the two-AND search.
    """
    if gates == 3:
        assert rejects_cubic(care, target, n)
    base = [care] + [sum(1 << i for i in range(1<<n) if i>>j & 1) & care
                     for j in range(n)]
    linear = parities(base)
    # Canonical rank-two product modulo affine functions: (a,b,a+b).
    for a, b in combinations(range(2, len(linear), 2), 2):
        if (a ^ b) < b:
            continue
        g1 = linear[a] & linear[b]
        cols = base + [g1]
        values = linear + [v ^ g1 for v in linear]
        for A in values[2:]:
            if not fits(cols, target, care ^ A):
                continue
            if gates == 2:
                if fits(cols, target, A):
                    return True
            else:
                for B in values[2::2]:
                    if fits(cols, target, A & B) and fits(cols, target, A & (care^B)):
                        return True
    return False


def table(q, f, pins, ones):
    care = target = 0
    for i in range(1<<len(pins)):
        key = ones
        for j, t in enumerate(pins):
            key &= q[t] if i>>j & 1 else ones ^ q[t]
        if key:
            assert f & key in (0, key)
            care |= 1<<i
            if f & key:
                target |= 1<<i
    return care, target


def quadratic(cols):
    return span([*cols, *(a & b for a, b in combinations(cols, 2))])


def scan(lines, extra=False):
    ops = operations(lines)
    rng = Random(4)
    xs = [rng.randrange(1, min(1<<k, 3133453)) for k in range(1,23) for _ in range(80)]
    xs += [rng.randrange(1,3133453) for _ in range(2000)]
    ones = (1<<len(xs))-1
    q = [sum((x>>j & 1)<<i for i,x in enumerate(xs)) for j in range(22)] + [0]*14
    states = {}
    needed = {6541, 6657, 6868, 6859, END}
    needed.update(i for lo, hi, _, _ in SELECTORS for i in (lo, hi))
    gates = [pc for pc,(op,_) in enumerate(ops) if 897 <= pc < END and op == "CCX"]
    assert all(op != "CSWAP" for op, _ in ops[897:])
    needed.update(gates)
    for i, (op, a) in enumerate(ops):
        if i in needed:
            states[i] = q.copy()
        step(q, op, a, ones)
    states[END] = q

    direct = 0
    rank_counts = Counter()
    residual = []
    stops = gates + [END]
    for j, pc in enumerate(gates):
        src = states[pc]
        _, (u,v,t) = ops[pc]
        bg = span([ones]+[s for i,s in enumerate(src) if i != t])
        direct += not insert(bg, src[u] & src[v])
        if j+2 >= len(stops):
            continue
        post = states[stops[j+2]]
        b = span([ones]+src)
        missing = [v for v in post if insert(b, v)]
        rank_counts[len(missing)] += 1
        if len(missing)==1:
            qb = quadratic([ones]+src)
            if not insert(qb, missing[0]):
                residual.append(pc)
        elif not missing:
            residual.append(pc)
    print(f"{len(xs)} legal witnesses, [{gates[0]},{END}), {len(gates)} CCX, "
          f"{direct} affine substitutions; adjacent pairs {dict(rank_counts)}, "
          f"quadratic candidates {residual}")
    saved = states[6541][24]
    assert saved == states[6922][24]
    r = len(span([ones]+states[6657]+[saved]))
    print("affine rank of one, all wires and the saved q24 at PC 6657:",r)
    assert r == 38
    for lo, hi, pins, ng in SELECTORS:
        q = states[lo]
        f = q[24] ^ states[hi][24]
        care, target = table(q, f, pins, ones)
        found = can_synthesize(care, target, len(pins), ng)
        print(f"q24 update [{lo},{hi}): {care.bit_count()} witnessed keys, "
              f"{ng}-AND affine restriction search: {found}")
        assert not found
        if extra:
            trials = 0
            for i in range(36):
                if i in pins or not q[i]:
                    continue
                care, target = table(q, f, (*pins,i), ones)
                assert not can_synthesize(care, target, len(pins)+1, ng)
                trials += 1
            print(f"  also rejected {trials} single-wire additions")


def exhaustive_equality(lines):
    ops = operations(lines)
    ones = (1<<(1<<16))-1
    low = [(ones // ((1<<(1<<j))+1)) << (1<<j) for j in range(16)]
    for hi in range(64):
        q = low + [ones if hi>>j & 1 else 0 for j in range(6)] + [0]*14
        for pc, (op, a) in enumerate(ops[:6922]):
            if pc == 6541:
                saved = q[24]
            step(q, op, a, ones)
        assert q[24] == saved
    print("q24 equality: all 4,194,304 raw inputs; guarded data pairs cancel for all transcripts")


if __name__ == "__main__":
    import sys
    lines = source_lines()
    scan(lines, "--extra" in sys.argv)
    exhaustive_equality(lines)
