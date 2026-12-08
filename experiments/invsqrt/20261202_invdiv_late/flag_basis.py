"""Find cheaper erasure trees by choosing which linear flag coordinates survive an HMR.

A class truth table fits in eleven bits. The retained q32 holds F1. A cut
can add the discarded coordinate to other flag wires before measuring it.
"""
from functools import cache
from heapq import heapify, heappop, heappush
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261202_exact_followup"))
import tail_rank8_search as old

INF = 1_000_000
A, ALL = old.A, old.full
EDGES = {}


@cache
def space(s):
    data = (ALL, A, *s)
    span = sorted(old.span(data))
    free = old.rref([a & b for i, a in enumerate(data) for b in data[i:]])
    residue = tuple(old.reduce(x, free) for x in range(2048))
    reps = sorted(set(residue))
    pay = {}
    for control in span:
        if not control:
            continue
        i = (control & -control).bit_length() - 1
        for depth in (1, 2):
            k = i + depth
            if k > 10:
                continue
            tail = control & ((1 << k) - 1)
            event = tail
            while event:
                target = residue[event]
                if target and (target not in pay or depth < pay[target][0]):
                    pay[target] = (depth, event, control, k)
                event = (event - 1) & tail
    return span, residue, reps, pay


@cache
def canonical(forms):
    free = old.rref([ALL, A])
    return tuple(old.rref([old.reduce(f, free) for f in forms]))


def cuts(s, allow_mix):
    # Deleting the first nonzero coordinate of each covector produces
    # every distinct retained hyperplane exactly once.
    for i, measured in enumerate(s):
        later = s[i + 1:]
        masks = range(1 << len(later)) if allow_mix else (0,)
        for mask in masks:
            forms = s[:i] + tuple(y ^ (measured if mask >> j & 1 else 0)
                                  for j, y in enumerate(later))
            yield measured, mask, forms


@cache
def solve(s, budget, mixed, limit):
    # Count cost in units 1/1024. Every path uses at most nine data coins.
    span, residue, reps, pay = space(s)
    vals = {r: (0 if not s and r == 0 else INF) for r in reps}
    act = {r: ("done",) for r in reps}
    for v, mask, forms in cuts(s, len(s) <= limit):
        if mixed or mask:
            child, b, m = canonical(forms), 0, True
        else:
            child, b, m = tuple(sorted(forms)), budget, False
        nxt = solve(child, b, m, limit)
        for r in reps:
            n = (nxt[r] + nxt[r ^ v]) / 2
            if n < vals[r]:
                vals[r] = n
                act[r] = ("cut", v, child, b, m)
    if budget:
        for interval, (lo, hi) in old.pairs.items():
            if interval not in s or lo in span:
                continue
            if not any((a & b) ^ lo in span for i, a in enumerate(span)
                       for b in span[i:]):
                continue
            child = tuple(sorted([x for x in s if x != interval] + [lo, hi]))
            nxt = solve(child, budget - 1, False, limit)
            for r in reps:
                if 1 + nxt[r] < vals[r]:
                    vals[r] = 1 + nxt[r]
                    act[r] = ("rec", interval, child)
    q = [(v, r) for r, v in vals.items() if v < INF]
    heapify(q)
    while q:
        v, r = heappop(q)
        if v != vals[r]:
            continue
        for target, (depth, event, control, k) in pay.items():
            t = r ^ target
            cost = v + depth * 2 - 1
            if cost < vals[t]:
                vals[t] = cost
                act[t] = ("pay", event, control, k)
                heappush(q, (cost, t))
    EDGES[s, budget, mixed, limit] = act
    return tuple(vals[r] for r in residue)


def score(limit):
    val = solve(old.init, 3, False, limit)[0]
    print("mix limit", limit, "tail charge", val, "states", solve.cache_info().currsize, flush=True)
    return val


if __name__ == "__main__":
    score(int(sys.argv[1]) if len(sys.argv) > 1 else 3)

