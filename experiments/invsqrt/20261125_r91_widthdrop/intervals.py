"""For each scratch wire: write-free intervals (target writes split the lifetime),
and how many width-39 ops each interval spans.  A long control-only interval is
the only kind of wire the R91 drop can move: measure at its start, reuse the
classical bit, repay the phase.  Local, static, tiny.
"""
import sys
from collections import Counter
from plateau2 import parse, WRITES, PHASE, run

path = sys.argv[1]
d = run(path)
ops = d["ops"]
occ = d["occ_at"]
peak = d["peak"]
xset = d["xset"]
nq = d["nq"]
peak_ops = set(d["peak_ops"])
scratch = sorted(set(range(nq)) - xset)


def is_write(op, qs, w):
    if op in ('SWAP',):
        return w in qs
    ww = WRITES.get(op)
    if ww is None:
        return False
    return qs.index(w) in ww if w in qs else False


print("\n" + "=" * 78)
print("WRITE-FREE INTERVALS of each scratch wire (target writes split them)")
print("=" * 78)
rows = []
for w in scratch:
    writes = [idx for idx, (i, op, qs, cond) in enumerate(ops) if w in qs and is_write(op, qs, w)]
    bounds = [-1] + writes + [len(ops)]
    best = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        lo, hi = a + 1, b - 1
        if hi < lo:
            continue
        npk = sum(1 for i in range(lo, hi + 1) if i in peak_ops)
        if npk == 0:
            continue
        uses = Counter()
        for idx in range(lo, hi + 1):
            i, op, qs, cond = ops[idx]
            if w in qs:
                uses[(op, cond)] += 1
        best.append((npk, lo, hi, dict(uses)))
    best.sort(reverse=True)
    rows.append((w, writes[:6], len(writes), best[:3]))
rows.sort(key=lambda r: -(r[3][0][0] if r[3] else 0))
for w, wr, nw, best in rows:
    print(f"\nq{w}: {nw} writes, first {wr}")
    for npk, lo, hi, uses in best:
        print(f"   interval {lo}..{hi}: {npk} peak ops, uses {uses}")
