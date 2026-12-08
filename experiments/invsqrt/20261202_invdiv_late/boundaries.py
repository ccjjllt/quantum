"""Scan carry products, joint erasure signs and multi-row interfaces on the pinned KMX.

Bits of each Python integer are legal computational-basis inputs. One
permitted transcript is sufficient to refute a proposed universal identity.
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from random import Random
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent / name) for name in
                ("20261202_exact_followup", "20261202_tgate_carry")]
from semantics import parse, run
from post_suffix import DiagonalCliffords
from forward_pairs import gf_solution
from forward import span

SOURCE = ROOT / "artifacts/20261201_breakthrough/verify_joint_m653125/invsqrt_joint_m653125.kmx"
PIN = "d4da52f7c7c6828693a46a36a802ac061a919356c61fbcf62165a8ed171dab73"
REGIONS = ((1791,2442), (29650,31670), (31670,32840))


def pinned():
    raw = SOURCE.read_bytes()
    assert sha256(raw).hexdigest() == PIN
    return raw.decode("ascii").splitlines()


def samples(n):
    r = Random(120227)
    return sorted(set(range(1,2049)) | {r.randint(4**j,min(4**(j+1)-1,3133452))
                                      for j in range(5,11) for _ in range(n)})


def audit_interfaces(lines):
    xs = samples(1000)
    mask = (1 << len(xs))-1
    count = Counter()
    hits = []
    snapshots = {}
    cuts = ((1849,1943,1994,2097,2147,2242,2291,2385),
            (31793,31900,32041,32137,32265,32361,32490,32619,32791,32840))

    def visit(i, op, a, on, q, bits):
        if i in cuts[0] or i in cuts[1]:
            snapshots[i] = q[:]
        for lo, hi in REGIONS:
            if lo <= i < hi and op == "CCX" and on:
                cols = [w & on for k,w in enumerate(q) if k != a[2]]
                value = (q[a[0]] & q[a[1]]) & on
                sol, _ = gf_solution([on, *cols], value)
                if sol is not None:
                    hits.append(i)
                count[lo] += 1

    r = Random(3500)
    run(lines[:32841],xs,lambda h,i: r.getrandbits(len(xs)),visit)
    print("legal witnesses",len(xs),"active CCXs",dict(count),"affine hits",hits)
    for group in cuts:
        for lo, hi in zip(group[::2],group[1::2]):
            x = [mask,*snapshots[lo]]
            gain = len(span(x+snapshots[hi]))-len(span(x))
            charge = sum(l.startswith("CCX ") for l in lines[lo:hi])
            print(f"[{lo},{hi}) CCXs {charge}; independent new output directions {gain}")
    return hits


def erasure_quotient(lines):
    # Work backwards from the raw output. Intersecting multiple guard
    # schedules is unnecessary for exclusions: use the all-zero schedule
    # of the variant that omits the targeted diagonal repairs. Interior
    # cuts of its erased guard blocks introduce no new nonlinear values.
    xs = samples(5000)
    one = (1 << len(xs))-1
    moments = {}
    debts = {}
    next_product = False

    def visit(i, op, a, on, q, bits):
        nonlocal next_product
        if i >= 29650 and (next_product or i in debts):
            moments[i] = tuple(q)
        if op == "HMR" and 1601 <= a[1] <= 1617:
            debts[i+1] = (a[1], q[a[0]])
        next_product = bool(on) and op in ("CCX","CSWAP")
    run(lines, xs, lambda *_: 0, visit)
    space = DiagonalCliffords()
    seen = set()
    pairs = set()
    later = []
    for i in reversed(sorted(moments)):
        q = moments[i]
        for v in (one,*q):
            if v not in seen:
                seen.add(v)
                space.add_s(v)
                space.signs.reduce(v,True)
        for x,y in combinations(q,2):
            v = x & y
            if v not in pairs:
                pairs.add(v)
                space.signs.reduce(v,True)
        if i not in debts:
            continue
        label, debt = debts[i]
        # Look for any dependence among the signs of all later measured
        # values. Temporarily add pivots to a second elimination on residues.
        # SignSpace.reduce stops at the first missing pivot, so eliminate
        # completely against the original pivots before this second step.
        def remainder(v):
            left = 0
            while v:
                v = space.signs.reduce(v)
                if v:
                    b = 1 << (v.bit_length()-1)
                    left |= b
                    v ^= b
            return left
        later = [d for j, (_,d) in sorted(debts.items()) if j <= i]
        residues = [remainder(v) for v in later]
        rank = len(span(residues))
        print("b",label,"allowed columns rank",len(space.signs.pivots),
              "joint residual rank",rank,"of",len(later),flush=True)
    assert len(debts)==17


if __name__ == "__main__":
    source = pinned()
    assert not audit_interfaces(source)
    erasure_quotient(source)

