"""Audit controlled inverse-divider gates and the reported carry candidates, in memory."""
from collections import Counter
from itertools import combinations
from random import Random

from inverse_reachability import cache_collision
from semantics import parse, run, source_lines

START, END = 11635, 33838


def span_contains(columns, target):
    pivots = {}
    for v in columns:
        while v and v.bit_length() in pivots:
            v ^= pivots[v.bit_length()]
        if v:
            pivots[v.bit_length()] = v
    while target and target.bit_length() in pivots:
        target ^= pivots[target.bit_length()]
    return target == 0


def edits(lines):
    """All charge-reducing replacements certified by this audit."""
    assert lines[33833] == "CCZ q18 q19 q20 if b2334"
    return {}


def witness_inputs():
    rng = Random(6578)
    return ([rng.randrange(1, 3133453) for _ in range(2048)] +
            [rng.randrange(1, 1 << 15) for _ in range(1024)] + list(range(1, 1025)))


def gated_census(lines):
    inputs = witness_inputs()
    rng = Random(11987)
    counts = {}
    guard_stack = []
    inactive = []
    for pc, line in enumerate(lines):
        op, _, guard = parse(line)
        if op == "POP_CONDITION":
            guard_stack.pop()
        if op == "PUSH_CONDITION":
            guard_stack.append(guard)
        if START <= pc < END and op in {"CCX", "CCZ"} and (guard is not None or guard_stack):
            counts[pc] = op
    candidates = []
    def check(pc, op, args, on, q, bits):
        if pc not in counts:
            return
        if not on:
            inactive.append(pc)
            return
        controls = args[:2] if op == "CCX" else args
        value = on
        for wire in controls:
            value &= q[wire]
        operands = [q[i] & on for i in range(36) if op == "CCZ" or i != args[-1]]
        columns = [on, *operands]
        if op == "CCZ":
            columns.extend(x & y for x, y in combinations(operands, 2))
        if span_contains(columns, value):
            candidates.append(pc)
    run(lines, inputs, lambda h, occurrence: rng.getrandbits(len(inputs)), check)
    assert inactive == [21249] and not candidates
    return Counter(counts.values()), inactive


def late_span(lines):
    """Legal basis inputs and a fixed zero transcript suffice to refute span membership.

    The suffix uses post-gate cuts at unguarded CCX/HMR/CSWAPs. The repair itself
    is assumed removed. Its data action on this transcript is the identity.
    """
    rng = Random(123)
    inputs = ([rng.randrange(1, 3133453) for _ in range(6144)] + list(range(1, 1025))
              + [rng.randrange(1, 1 << 16) for _ in range(1024)])
    one = (1 << len(inputs)) - 1
    target = {}
    snapshots = {}
    pcs = {p for p in range(29750, 32000)
           if lines[p].startswith(("CCX ", "HMR ", "CSWAP ")) and " if " not in lines[p]}
    hmrs = {pc: int(lines[pc].split()[2][1:]) for pc in pcs
            if lines[pc].startswith("HMR ") and 1601 <= int(lines[pc].split()[2][1:]) <= 1617}
    def visit(pc, op, args, on, q, bits):
        if pc in hmrs:
            target[pc] = q[args[0]]
        if pc - 1 in pcs:
            snapshots[pc - 1] = q.copy()
    run(lines[:32000], inputs, lambda h, i: 0, visit)
    assert len(target) == 17
    for pc, goal in target.items():
        cuts = [s for p,s in snapshots.items() if pc <= p <= pc+350]
        # Z and CZ sign columns. Include a global sign.
        columns = {one}
        for q in cuts:
            columns.update(q)
            columns.update(x & y for x,y in combinations(q,2))
        # S-angle columns can also give a sign when their low-bit sum vanishes.
        # Reduce their low bit over F2; each dependent column contributes its
        # resulting carried bit to the sign dictionary.
        pivots = {}
        for s in cuts:
            for v in s:
                hi = 0
                while v and v.bit_length() in pivots:
                    a, b = pivots[v.bit_length()]
                    hi ^= b ^ (v & a)
                    v ^= a
                if v:
                    pivots[v.bit_length()] = (v,hi)
                else:
                    columns.add(hi)
        assert not span_contains(columns, goal), pc
    return len(target)


def carry_identities():
    from itertools import product
    for cin,a0,b0,a1,b1 in product((0,1), repeat=5):
        s0=(a0+b0+cin)%2
        c0=(a0+b0+cin)//2
        s1=(a1+b1+c0)%2
        c1=(a1+b1+c0)//2
        assert 4*c1 == 2*(a1+b1-s1)+a0+b0+cin-s0


if __name__ == "__main__":
    lines = source_lines()
    carry_identities()
    print("Guarded census and inactive PCs", gated_census(lines))
    print("Late cleanup span failures", late_span(lines))
    print("q29 all-feedback collision", cache_collision(lines))
    print("Accepted edit PCs", list(edits(lines)))

