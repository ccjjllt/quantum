"""Plateau wire candidates with the tape's own occupancy model + value liveness.

Occupancy matches invsqrt_pp_width.py (true peak 39, ops 2870..22043): a wire is
occupied at an op if its value is nonzero on some input, or the op touches it,
or it is touched anywhere inside the PUSH_CONDITION block containing the op.
Value-live is the sound read-liveness (h != 0 and next access is a read).

A wire that is occupied but value-dead across plateau ops can be measured (HMR)
to free it; the only open question is whether the measurement phase debt is a
degree<=2 GF(2) function (the R91 test).  This script enumerates exactly those
candidates and how much of the peak each covers.
"""
import bisect
import sys
from collections import Counter

WRITES = {'X': (0,), 'CX': (1,), 'CCX': (2,), 'SWAP': (0, 1), 'CSWAP': (1, 2),
          'R': (0,), 'HMR': (0,)}
PHASE = ('Z', 'CZ', 'CCZ', 'Z_POW', 'NEG')
CTRL = {'CX': (0,), 'CCX': (0, 1), 'CSWAP': (0,), 'CZ': (0, 1), 'CCZ': (0, 1, 2),
        'Z_POW': (0,), 'Z': (0,)}


def parse(path):
    lines = open(path).read().splitlines()
    nq = 0
    for line in lines:
        for tok in line.split():
            if tok[:1] == 'q' and tok[1:].isdigit():
                nq = max(nq, int(tok[1:]) + 1)
    xset = {int(l.split()[1][1:]) for l in lines if l.startswith('APPEND_TO_REGISTER')}
    ops = []
    for i, line in enumerate(lines):
        p = line.split()
        if not p:
            continue
        op = p[0]
        if op in ('APPEND_TO_REGISTER', 'REGISTER', 'INFO_TAG', 'DEBUG_PRINT'):
            continue
        cond = False
        if len(p) >= 3 and p[-2] == 'if':
            cond = True
            p = p[:-2]
        if op in ('PUSH_CONDITION', 'POP_CONDITION'):
            ops.append((i, op, [], True))
            continue
        qs = [int(t[1:]) for t in p[1:] if t[:1] == 'q']
        ops.append((i, op, qs, cond))
    return lines, ops, nq, xset


def run(path):
    lines, ops, nq, xset = parse(path)
    # access classification
    accesses = [[] for _ in range(nq)]
    for idx, (i, op, qs, cond) in enumerate(ops):
        if op in PHASE:
            for q in qs:
                accesses[q].append((idx, 'r'))
        elif op in ('PUSH_CONDITION', 'POP_CONDITION'):
            continue
        else:
            w = WRITES.get(op)
            if w is None:
                for q in qs:
                    accesses[q].append((idx, 'w'))
            else:
                for j, q in enumerate(qs):
                    accesses[q].append((idx, 'w' if j in w else 'r'))
    keys = [[a[0] for a in accesses[q]] for q in range(nq)]

    def next_read(q, idx):
        b = keys[q]
        k = bisect.bisect_right(b, idx)
        return k < len(b) and accesses[q][k][1] == 'r'

    # PUSH blocks
    blk = {}
    stack = []
    for idx, (i, op, qs, cond) in enumerate(ops):
        if op == 'PUSH_CONDITION':
            stack.append(idx)
        elif op == 'POP_CONDITION' and stack:
            s = stack.pop()
            ws = set()
            for j in range(s + 1, idx):
                ws.update(ops[j][2])
            blk[s] = (idx, ws)
    block_of = [None] * len(ops)
    for s, (e, ws) in blk.items():
        for j in range(s, e + 1):
            block_of[j] = (s, e, ws)

    import random
    rnd = random.Random(7).getrandbits
    ONE = 1 << 64
    LOW = ONE - 1
    h = [rnd(64) for _ in range(nq)]
    memo = {}
    unknown = []

    def AND(x, y):
        xn, x0, yn, y0 = x >> 64, x & LOW, y >> 64, y & LOW
        if x0 == 0 or y0 == 0 or x0 == y0:
            return x0 if x0 == y0 else 0
        k = (x0, y0) if x0 < y0 else (y0, x0)
        c = memo.get(k)
        if c is None:
            c = memo[k] = rnd(64)
        return c ^ (y0 if xn else 0) ^ (x0 if yn else 0) ^ (ONE if (xn and yn) else 0)

    occ_at = []
    vread_at = []
    for idx, (i, op, qs, cond) in enumerate(ops):
        if op == 'PUSH_CONDITION':
            unknown.append(set())
        elif op == 'POP_CONDITION':
            if unknown:
                w = unknown.pop()
                for q in w:
                    h[q] = rnd(64)
                if unknown:
                    unknown[-1].update(w)
        elif op == 'X':
            h[qs[0]] ^= ONE
        elif op == 'CX':
            h[qs[1]] ^= h[qs[0]]
        elif op == 'SWAP':
            h[qs[0]], h[qs[1]] = h[qs[1]], h[qs[0]]
        elif op in ('R', 'HMR'):
            h[qs[0]] = 0
        elif op == 'CCX':
            h[qs[2]] ^= AND(h[qs[0]], h[qs[1]])
        elif op == 'CSWAP':
            P = AND(h[qs[0]], h[qs[1]] ^ h[qs[2]])
            h[qs[1]] ^= P
            h[qs[2]] ^= P
        elif op in PHASE:
            pass
        else:
            for q in qs:
                h[q] = rnd(64)
        if op == 'PUSH_CONDITION' and idx in blk:
            for q in blk[idx][1]:
                pass
        occ = {q for q in range(nq) if h[q] != 0}
        occ.update(qs)
        if block_of[idx] is not None:
            occ.update(block_of[idx][2])
        occ_at.append(occ)
        vread_at.append({q for q in range(nq) if h[q] != 0 and next_read(q, idx)})

    oc = [len(s) for s in occ_at]
    peak = max(oc)
    at = [i for i, c in enumerate(oc) if c == peak]
    print(f"declared {nq} qubits, ops {len(ops)}, occupancy peak {peak}, at {len(at)} ops "
          f"({at[0]}..{at[-1]})")
    print("  ops with width >= 38:", sum(c >= 38 for c in oc),
          " >= 37:", sum(c >= 37 for c in oc))
    print("  x wires:", sorted(xset), "scratch:", sorted(set(range(nq)) - xset))

    scratch = sorted(set(range(nq)) - xset)
    cands = []
    for w in scratch:
        at_peak = [i for i in at if w in occ_at[i]]
        if not at_peak:
            continue
        dead = [i for i in at_peak if w not in vread_at[i]]
        # contiguous dead runs
        runs = []
        if dead:
            s = p = dead[0]
            for i in dead[1:]:
                if i == p + 1:
                    p = i
                    continue
                runs.append((s, p))
                s = p = i
            runs.append((s, p))
        cands.append((w, len(at_peak), len(dead), runs))
    cands.sort(key=lambda r: (-r[2], -r[1]))
    for w, npk, nd, runs in cands:
        print(f"  q{w}: occupied at {npk}/{len(at)} peak ops, value-dead at {nd}; dead runs {runs[:8]}")

    # detailed uses of the top dead candidates over the dead run
    print("\nUSE CENSUS over the dead span (only reads matter for the HMR move):")
    for w, npk, nd, runs in cands[:6]:
        if not nd:
            continue
        lo = min(s for s, _ in runs)
        hi = max(e for _, e in runs)
        uses = Counter()
        after = []
        for idx in range(lo, hi + 1):
            i, op, qs, cond = ops[idx]
            if w in qs:
                uses[(op, cond)] += 1
                after.append((idx, op, cond))
        print(f"  q{w} dead span {lo}..{hi}: {dict(uses)}")
        print(f"    first dead ops: {after[:8]}")
    return dict(nq=nq, ops=ops, occ_at=occ_at, vread_at=vread_at, xset=xset,
                peak=peak, peak_ops=at, cands=cands)


if __name__ == '__main__':
    run(sys.argv[1])
