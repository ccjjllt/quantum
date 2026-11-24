"""Exact semantics of one Chien block (stage 07, ops 142..243 of the captured window).

Truth-table simulation over the block's input qubits: yields (a) the final value of every
qubit (must be identity on data qubits), (b) the accumulated phase polynomial P, (c) its
algebraic structure (degree, linear-factor count) and hence the minimal Toffoli-like cost
under the contest cost model (CCX/CCZ = 1, CX/X/CZ free).
"""
from __future__ import annotations

import json
import sys

BILIN = "/Users/zhaohuaxiang/.gemini/antigravity-cli/brain/4b39dc77-f69c-4686-b5cd-a03471b8f391/scratch/dqi_tof/bilin_out/bilin_summary.json"


def main():
    d = json.load(open(BILIN))
    win = d["algebra_analysis"]["s07_first_ccz_window"]
    ops = []
    for line in win:
        if ": " not in line:
            continue
        idx, txt = line.split(": ", 1)
        try:
            idx = int(idx)
        except ValueError:
            continue
        if not (142 <= idx <= 250):
            continue
        parts = txt.split()
        op = parts[0]
        cond = None
        args = parts[1:]
        if "if" in args:
            ci = args.index("if")
            cond = args[ci + 1]
            args = args[:ci]
        qs = [int(a[1:]) for a in args if a.startswith("q")]
        ops.append((idx, op, qs, cond, txt))
    print(f"parsed {len(ops)} ops in [142,250]")
    # input qubits: read before written
    written = set()
    inputs = []
    for idx, op, qs, cond, txt in ops:
        reads = qs[:]
        if op in ("CX",):
            reads = qs[:1]
        elif op in ("CCX",):
            reads = qs[:2]
        elif op in ("CZ", "CCZ"):
            reads = qs[:]
        elif op in ("HMR",):
            reads = qs[:1]
        for q in reads:
            if q not in written and q not in inputs:
                inputs.append(q)
        if op in ("X", "CX", "CCX", "SWAP", "HMR") and qs:
            written.add(qs[-1])
        if op in ("SWAP",):
            written.update(qs)
    inputs.sort()
    n = len(inputs)
    print(f"inputs ({n}): {inputs}")
    bit = {q: i for i, q in enumerate(inputs)}
    N = 1 << n
    full = (1 << N) - 1
    # truth tables: variable i = pattern where bit i alternates
    var = []
    for i in range(n):
        period = 1 << i
        pat = 0
        # build pattern as repetition of 2^i zeros then 2^i ones
        block = ((1 << period) - 1) << period
        reps = N >> (i + 1)
        v = 0
        for r in range(reps):
            v |= block << (r * period * 2)
        var.append(v)
    state = {q: var[bit[q]] for q in inputs}
    const = full

    def get(q):
        if q not in state:
            state[q] = 0
        return state[q]

    phase = 0
    for idx, op, qs, cond, txt in ops:
        if op in ("PUSH_CONDITION", "POP_CONDITION"):
            continue
        if op == "X":
            state[qs[0]] = get(qs[0]) ^ const
        elif op == "CX":
            state[qs[1]] = get(qs[1]) ^ get(qs[0])
        elif op == "SWAP":
            a, b = get(qs[0]), get(qs[1])
            state[qs[0]], state[qs[1]] = b, a
        elif op == "CCX":
            state[qs[2]] = get(qs[2]) ^ (get(qs[0]) & get(qs[1]))
        elif op == "CZ":
            phase ^= get(qs[0]) & get(qs[1])
        elif op == "CCZ":
            phase ^= get(qs[0]) & get(qs[1]) & get(qs[2])
        elif op == "HMR":
            state[qs[0]] = 0
        else:
            print("  unhandled op", op, txt)
    # report
    changed = {q: state.get(q, 0) for q in inputs if state.get(q, 0) != var[bit[q]]}
    print(f"data qubits left changed: {sorted(changed)}")
    anc = {q: v for q, v in state.items() if q not in bit}
    nz_anc = {q: bin(v).count('1') for q, v in anc.items() if v}
    print(f"ancillas with nonzero final value: {nz_anc}")
    w = bin(phase).count("1")
    print(f"phase polynomial: weight={w}/{N}, degree<=?")
    # degree via Moebius (fast: over GF(2) use the standard transform)
    tt = phase
    # mobius transform in place
    cur = tt
    deg = 0
    sizes = []
    for i in range(n):
        step = 1 << i
        # standard: for each block of size 2^(i+1), for j < step: cur[j+step] ^= cur[j]
        m = 0
        blk = 1 << (i + 1)
        half = step
        # build mask of positions to update
        src = 0
        for start in range(0, N, blk):
            src |= ((1 << half) - 1) << (start + half)
        cur = cur ^ ((cur << half) & src)
    # now cur = Moebius coefficients: coefficient of monomial where bit i selects variable i
    deg = 0
    mono = 0
    c = cur
    while c:
        lsb = c & -c
        m = lsb.bit_length() - 1
        mono += 1
        if deg < bin(m).count("1"):
            deg = bin(m).count("1")
        c ^= lsb
    print(f"monomials={mono} algebraic_degree={deg}")
    # is it a product of linear forms?  Product of linear forms => the set of zeros is a
    # union of hyperplanes; check: does the zero set (where phase=1) have structure
    zero = full ^ phase
    print(f"zeros={bin(zero).count('1')} (N={N})")
    # try to factor: find a linear form L with phase <= L (i.e. phase & ~L == 0)
    def affine_mask(vals, c):
        # truth table of linear form sum_i vals_i x_i ^ c
        v = full if c else 0
        for i, vi in enumerate(vals):
            if vi:
                v ^= var[i]
        return v
    factors = []
    # greedy: find linear forms L (as (vals, c)) with (phase & ~L) == 0
    # phase=1 set must be inside L=1
    remaining = phase
    vecs = [None] * n
    # brute force over linear forms is 2^n; instead test L = coordinate combos that zero
    # the phase: find all vectors u with phase <= (u.x) for some constant -> use the
    # support of the phase: if phase is a product of linear forms, the "support" lies in an
    # affine subspace.  Compute the affine span of the support.
    supp = [i for i in range(N) if (phase >> i) & 1]
    if supp:
        base = supp[0]
        basis = []
        for s in supp[1:]:
            v = s ^ base
            for b in basis:
                v = min(v, v ^ b)
            if v:
                basis.append(v)
                basis.sort(reverse=True)
        print(f"affine span dim of support = {len(basis)}  (product of {n-len(basis)} linear forms)")
        # report the affine constraints
        # solve null space of basis
        piv = []
        red = []
        for v in basis:
            w = v
            for p, b in zip(piv, red):
                if (w >> p) & 1:
                    w ^= b
            if w:
                piv.append((w & -w).bit_length() - 1)
                red.append(w)
        used = dict(zip(piv, red))
        free = [i for i in range(n) if i not in used]
        cons = []
        for f in free:
            x = 1 << f
            for p, r in used.items():
                if (r >> f) & 1:
                    x |= 1 << p
            c = 1 if (bin(x & base).count("1") & 1) else 0
            cons.append((x, c))
        print(f"  affine constraints (linear forms vanishing on support): {len(cons)}")
        for x, c in cons:
            vars_ = [i for i in range(n) if (x >> i) & 1]
            print(f"    L = {' ^ '.join(f'q{inputs[i]}' for i in vars_)}  (offset {c})")


if __name__ == "__main__":
    main()
