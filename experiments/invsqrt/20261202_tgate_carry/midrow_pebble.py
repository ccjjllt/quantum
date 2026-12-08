"""Exact 05b single-row Bellman bound for ordinary temporary ripple carries.

A state stores the highest carry produced, the subset of seven carries in
three clean registers, and the parity of outstanding HMR phase corrections.
One CCX produces a carry from its predecessor. Measuring a carry drops it
and adds its sign to the phase debt with probability one half. A stored
carry and its successor's phase are available at zero CCX cost (Z or CZ
in the latter's affine controls). The incoming carry is always available.

This is a lower bound for adaptive schedules in that model only. It omits
alternative arithmetic, dirty registers, cross-row reuse and T rotations.
The top output consumes one more CCX. The parent row supplies an independent
upper bound, from its literal gates and exact classical guard probabilities.
"""
from collections import deque
from fractions import Fraction

from semantics import expected_cost, source_lines

COUNT = 7
SLOTS = 3
START = (0, 0, 0)
FINISH = (COUNT, 0, 0)


def unpaid(cache, debt):
    return debt & ~(1 | cache | (cache << 1))


def actions(state):
    frontier, cache, debt = state
    if state == FINISH:
        return
    for i in range(COUNT):
        bit = 1 << i
        if cache & bit:
            remaining = cache ^ bit
            zero = (frontier, remaining, unpaid(remaining, debt))
            one = (frontier, remaining, unpaid(remaining, debt ^ bit))
            yield 0, zero, one
        elif i <= frontier and cache.bit_count() < SLOTS and ((cache << 1) | 1) & bit:
            remaining = cache | bit
            next_state = (max(frontier, i + 1), remaining, unpaid(remaining, debt))
            yield 1, next_state, next_state


def bellman():
    ids = {START: 0}
    queue = deque([START])
    edges = []
    while queue:
        choices = []
        for cost, zero, one in actions(queue.popleft()):
            for child in (zero, one):
                if child not in ids:
                    ids[child] = len(ids)
                    queue.append(child)
            choices.append((cost, ids[zero], ids[one]))
        edges.append(choices)

    assert len(ids) == 840
    assert [i for i, choices in enumerate(edges) if not choices] == [ids[FINISH]]
    # Starting from zero gives a lower bound at each update. Equality with
    # the actual parent cost below witnesses attainability of the fixed point.
    value = [Fraction(0)] * len(edges)
    while True:
        changed = False
        for i, choices in enumerate(edges):
            if not choices:
                continue
            optimum = min(cost + (value[zero] + value[one]) / 2
                          for cost, zero, one in choices)
            assert value[i] <= optimum
            if value[i] != optimum:
                value[i] = optimum
                changed = True
        if not changed:
            return len(ids), value[ids[START]]


def parent_cost(lines):
    # PCs count physical parent lines from zero. The first five carry gates
    # run before HMR b1134. The next three form two complementary schedules.
    assert lines[13468] == "X q24"
    plain = [13475, 13486, 13505, 13514, 13530]
    arms = [
        ([13542, 13565, 13579], 1135),
        ([13759, 13782, 13796], 1134),
    ]
    assert all(lines[pc].startswith("CCX ") and " if " not in lines[pc] for pc in plain)
    assert lines[13537:13540] == [
        "HMR q34 b1134", "BIT_INVERT b1135", "BIT_INVERT b1135 if b1134",
    ]
    for pcs, guard in arms:
        assert all(lines[pc].startswith("CCX ") and lines[pc].endswith(f" if b{guard}")
                   for pc in pcs)
        assert lines[pcs[-1]] == f"CCX q22 q4 q5 if b{guard}"
    cost = expected_cost(lines[13468:13995])
    assert cost == {"CCX": Fraction(41, 4)}
    return cost["CCX"]


if __name__ == "__main__":
    states, ripple = bellman()
    actual = parent_cost(source_lines())
    assert ripple == Fraction(37, 4) and ripple + 1 == actual
    print(f"{states} reachable states. Seven carries {ripple} CCX, top gate 1 CCX.")
    print(f"05b parent [13468,13995): {actual} = {float(actual):.2f} expected CCX.")
