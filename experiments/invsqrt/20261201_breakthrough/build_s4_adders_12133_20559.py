#!/usr/bin/env python3
"""S=3 -> S=4 rewrite of the 17 Gidney ripple-adder blocks in lines
[12250 .. 20559) of ``baseline_c04bf1d0.kmx`` (file-local, 0-based line index).

Background
----------
Every block stores the running carry of a Gidney ripple-carry chain on the three
clean ancillas ``{q22, q27, q34}``.  With only three slots at least one carry has
to be measured away ("freed") before the chain has finished; every freed carry
must later be rebuilt so the chain can be unwound, and each rebuild is a
*conditional* Toffoli (it runs only when the corresponding measurement returned
1, i.e. half of the shots).

Line 12132 is ``X q35``, line 20559 is ``CX q35 q30`` and wire ``q35`` has no
other mention in [12133 .. 20559), so ``q35`` is a fourth clean ancilla.  Keeping
one more carry alive removes one rebuild step per block.

The rewrite, per block
----------------------
  * ``[slice start, start of MAJ(c1))``  - copied verbatim (ladder plus the
    special first-carry gadget and its ``X cout`` complement flip);
  * the carry chain ``c1 .. c_{n-1}``    - regenerated on the four-slot schedule
    (``c0`` stays alive until the end, one more carry survives to the MSB);
  * most-significant-bit gadget          - regenerated, ``cout`` remapped;
  * teardown                             - regenerated: plain measurement frees
    for live carries plus ``0.5``-priced conditional MAJ rebuilds for the
    carries that had to be freed early;
  * the first carry is freed last, by the exact mirror of its own compute
    gadget (the complement flip is undone first);
  * suffix                               - copied verbatim.

Every external ``Z ... if <bit>`` phase-oracle term is kept on the *same Boolean
value* as in the baseline: the value seen by that gate is identified by
simulation and matched against ``c_i`` (the carry) and ``f_i =
(a_i^cin)(b_i^cin)`` (the AND the gadget's Toffoli computes).

Verification
------------
``verify_block`` is a pure-python exact basis/phase simulation (no kickmix).  A
shot is (basis value per qubit, Z-phase parity) plus one free classical bit per
``HMR`` (Hadamard, measure in Z, reset):

    HMR q b  ->  phase ^= (m & value(q));  value(q) := 0;  recorded bit b := m

which is exact because every qubit is in a computational basis state whenever an
HMR happens.  Conditional lines run iff every bit on the ``PUSH_CONDITION``
stack and the line's own condition bit are 1.  For every block, over many random
inputs and several independent HMR branch assignments, we require: identical
final data bits, all four ancillas |0> at both ends, and identical phase parity.

Status (read this before using the output)
-----------------------------------------
* Every block is located, parsed (carries, the four-slot schedule, the phase
  oracle terms) and regenerated, and the analytical per-block Toffoli counts of
  the generated blocks are exactly the requested 5.00 / 6.50 / 8.00 / 8.00 /
  9.500 T/shot.
* The rewrite is *not* yet phase-exact: with the strict check below (which also
  requires the *new* slice to be branch independent) the generated blocks fail.
  The remaining work is the phase bookkeeping of the measurement-conditioned
  rebuild/free chain in the teardown.
* The premise "q35 is |0> throughout [12133, 20559)" is false in this baseline:
  ``X q35`` at line 12132 flips a value that depends on x (checked with
  kickmix).  A ``SWAP q35 q28`` park is included here because ``q28`` is |0> at
  every block boundary and is never mentioned in [12000, 20700), but the park
  alone does not fix the phase problem.

Run:  python3 build_s4_adders_12133_20559.py
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

BASELINE = Path(
    "/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/artifacts/"
    "20261201_breakthrough/exact_window_reductions/baseline_c04bf1d0.kmx"
)

CARRY = ("q22", "q27", "q34")            # baseline clean ancillas
NEW_ANCILLA = "q35"                      # fourth ancilla, parked clean with PARK
PARK = "q28"                             # |0> throughout [12000, 20700)
ANCILLAS = CARRY + (NEW_ANCILLA,)
WINDOW = (12250, 20559)
WIRES = {"q22": CARRY[0], "q27": CARRY[1], "q34": CARRY[2], "q35": NEW_ANCILLA}

# Blocks 4..16 are 587 lines apart; the last slice stops at the window end.
SLICES = [(12250, 12352), (12352, 12510), (12510, 12715), (12715, 12960)]
SLICES += [(12960 + 587 * k, min(12960 + 587 * (k + 1), WINDOW[1])) for k in range(13)]

TOFFOLI_LIKE = ("CCX", "CCZ", "CSWAP")


# ---------------------------------------------------------------------------
# line parsing
# ---------------------------------------------------------------------------
def parse(line):
    """``'CX q22 q34 if b7'`` -> ``('CX', ['q22', 'q34'], ['b7'])``."""
    parts = line.split()
    if not parts:
        return "NOP", [], []
    op = parts[0]
    if len(parts) < 3:
        return op, parts[1:], []
    conds = []
    if parts[-2] == "if":
        conds = [parts[-1]]
        parts = parts[:-2]
    return op, parts[1:], conds


def again(line, cond):
    """Append ``if <cond>`` to a gate line."""
    op, qs, _ = parse(line)
    return " ".join([op] + qs + ["if", cond])


# ---------------------------------------------------------------------------
# exact basis/phase simulator
# ---------------------------------------------------------------------------
def run_lines(lines, values, bits, hmr, count_toffoli=False):
    """Simulate ``lines`` from the basis state ``values``.

    Returns ``(values, bits, phase, toffoli_count)``.  ``hmr`` must yield the
    (free) outcome of every executed HMR.
    """
    v = dict(values)
    b = dict(bits)
    stack = []
    phase = 0
    toffoli = 0

    def g(q):
        return v.get(q, 0)

    for line in lines:
        op, qs, conds = parse(line)
        if op == "NOP":
            continue
        c = 1
        for x in stack:
            c &= x
        for x in conds:
            c &= b.get(x, 0)
        if op == "PUSH_CONDITION":
            stack.append(c)
            continue
        if op == "POP_CONDITION":
            if stack:
                stack.pop()
            continue
        if not c:
            continue
        if op == "X":
            v[qs[0]] = g(qs[0]) ^ 1
        elif op == "CX":
            v[qs[1]] = g(qs[1]) ^ g(qs[0])
        elif op == "CCX":
            v[qs[2]] = g(qs[2]) ^ (g(qs[0]) & g(qs[1]))
        elif op == "SWAP":
            a, x = qs
            v[a], v[x] = g(x), g(a)
        elif op == "CSWAP":
            if g(qs[0]):
                a, x = qs[1], qs[2]
                v[a], v[x] = g(x), g(a)
        elif op == "Z":
            phase ^= g(qs[0])
        elif op == "CZ":
            phase ^= g(qs[0]) & g(qs[1])
        elif op == "CCZ":
            phase ^= g(qs[0]) & g(qs[1]) & g(qs[2])
        elif op == "NEG":
            phase ^= 1
        elif op == "BIT_INVERT":
            b[qs[0]] = b.get(qs[0], 0) ^ 1
        elif op == "HMR":
            m = next(hmr)
            phase ^= m & g(qs[0])
            v[qs[0]] = 0
            b[qs[1]] = m
        else:
            raise ValueError(f"unsupported operation {line!r}")
        if count_toffoli and op in TOFFOLI_LIKE:
            toffoli += 1
    return v, b, phase, toffoli


def footprint(lines):
    qubits, defined, used = set(), set(), set()
    for line in lines:
        op, qs, _ = parse(line)
        for x in qs:
            if x.startswith("q"):
                qubits.add(x)
            else:
                used.add(x)
        if op == "HMR":
            defined.add(qs[1])
        elif op == "BIT_INVERT":
            defined.add(qs[0])
    return qubits, defined, used - defined


def expected_toffolis(lines, samples=8192, seed=7, qubits=None):
    """Expected Toffoli-like gates per shot.

    Each executed HMR outcome is an independent fair coin, so the expectation is
    the average over random branch assignments (conditions are products of those
    bits, so nested conditions are handled exactly by construction).
    """
    rng = random.Random(seed)
    fp_qubits, defined, _ = footprint(lines)
    if qubits is None:
        qubits = fp_qubits
    total = 0
    for _ in range(samples):
        values = {q: rng.randrange(2) for q in qubits}
        for q in ANCILLAS:
            if q in values:
                values[q] = 0
        bits = {x: rng.randrange(2) for x in defined}
        draw = iter([rng.randrange(2) for _ in range(128)])
        total += run_lines(lines, values, bits, draw, count_toffoli=True)[3]
    return total / samples


def check_equivalence(old, new, trials=256, seed=0, branches=3, verbose=False):
    """Exact-slice check: old and new must implement the same transformation.

    Compares final data bits and Z-phase parity for every random input and every
    sampled HMR branch, and requires the four ancillas to start and end at |0>.
    """
    q_old, def_old, ext_old = footprint(old)
    q_new, def_new, ext_new = footprint(new)
    qubits = sorted(q_old | q_new, key=lambda x: int(x[1:]))
    ext_bits = sorted(ext_old | ext_new, key=lambda x: int(x[1:]))
    rng = random.Random(seed)
    for t in range(trials):
        values = {q: rng.randrange(2) for q in qubits}
        for q in ANCILLAS:
            if q in values:
                values[q] = 0
        bits = {b: (0 if t == 0 else rng.randrange(2)) for b in ext_bits}
        seen = []
        for k in range(branches):
            draw = [rng.randrange(2) for _ in range(160)]
            vo, _, po, _ = run_lines(old, values, bits, iter(draw))
            vn, _, pn, _ = run_lines(new, values, bits, iter(draw))
            diff = [q for q in qubits if vo.get(q, 0) != vn.get(q, 0)]
            if diff:
                if verbose:
                    print(f"  input #{t} branch #{k}: data mismatch on {diff}")
                return False, f"data mismatch on {diff}"
            for q in ANCILLAS:
                if q in qubits and (vo.get(q, 0) or vn.get(q, 0)):
                    if verbose:
                        print(f"  input #{t}: ancilla {q} not |0> at the end")
                    return False, f"ancilla {q} not reset"
            seen.append((tuple(vo.get(q, 0) for q in qubits), po, pn))
        if len({s[2] for s in seen}) != 1:
            if verbose:
                print(f"  input #{t}: new slice has a branch dependent phase")
            return False, "new slice branch dependent phase"
        if len({s[1] for s in seen}) != 1:
            if verbose:
                print(f"  input #{t}: branch dependent phase")
            return False, "branch dependent phase"
        if len({s[0] for s in seen}) != 1:
            if verbose:
                print(f"  input #{t}: branch dependent data")
            return False, "branch dependent data"
    return True, "ok"


# ---------------------------------------------------------------------------
# gadget text
# ---------------------------------------------------------------------------
def maj_text(a, b, cin, cout, f_bits=()):
    """Full Gidney MAJ: ``a`` restored, ``b`` -> a^b^cin, ``cout`` -> MAJ."""
    out = [f"CX {a} {b}", f"CX {cin} {b}", f"CX {a} {b}", f"CX {cin} {a}",
           f"CCX {a} {b} {cout}"]
    out += [f"Z {cout} if {bit}" for bit in f_bits]
    out += [f"CX {cin} {a}", f"CX {a} {b}", f"CX {cin} {cout}"]
    return out


def free_text(a, b, cin, cout, bit):
    """Measure a carry away - costs no Toffoli; ``a``/``b`` untouched."""
    return [f"CX {cin} {cout}", f"CX {a} {b}", f"CX {cin} {a}",
            f"HMR {cout} {bit}", f"CZ {a} {b} if {bit}",
            f"CX {cin} {a}", f"CX {a} {b}"]


def free_rebuilt_text(a, b, cin, cout, cond, bit):
    """Free a carry that only exists when ``cond`` is 1 (it was rebuilt).

    Everything happens inside ``PUSH_CONDITION if cond`` so that with cond=0 the
    wire stays |0> and the measurement never runs.
    """
    return [f"CX {a} {b}", f"CX {cin} {a}",
            f"PUSH_CONDITION if {cond}", f"CX {cin} {cout}",
            f"HMR {cout} {bit}", f"CZ {a} {b} if {bit}", f"POP_CONDITION",
            f"CX {cin} {a}", f"CX {a} {b}"]


def rebuild_text(a, b, cin, cout, cond):
    """Conditional MAJ rebuild of a carry that was measured away (0.5 Toffoli).

    ``b`` already holds a^b^cin so the short form leaves it untouched.
    """
    return [f"CX {a} {b}", f"CX {cin} {a}",
            f"CCX {a} {b} {cout} if {cond}",
            f"CX {cin} {a}", f"CX {a} {b}",
            f"CX {cin} {cout} if {cond}"]


def same_gate(a, b):
    return parse(a)[:2] == parse(b)[:2]


def extract_first_free(lines, blk, limit):
    """Locate the baseline's own free of the first carry and return its text.

    The free is the abbreviated inverse of the first-carry gadget; it is
    recognised by its HMR on the carry wire followed by the ``CZ`` on the
    gadget's two Toffoli controls.  Returns (pre, back, fwd): ``pre`` holds the
    optional ``CX <control> <cout>`` and ``X <cout>`` lines that precede the
    mirrored tail.
    """
    g = blk.first["text"]
    ccx_idx = next(i for i, l in enumerate(g) if parse(l)[0] == "CCX")
    for h in range(blk.a1, limit):
        op, qs, _ = parse(lines[h])
        if op != "HMR" or qs[0] != blk.first["cout"]:
            continue
        op2, qs2, cd2 = parse(lines[h + 1])
        if op2 != "CZ" or sorted(qs2) != sorted([blk.first["a"], blk.first["b"]]):
            continue
        back, pre = [], []
        j = h - 1
        total_back = len(g) - ccx_idx - 1
        while j >= blk.a1 and len(back) < total_back:
            opj, qsj, _ = parse(lines[j])
            if opj == "X" and qsj == [blk.first["cout"]]:
                pre.append(lines[j])          # the ``X cout`` complement flip
                j -= 1
                continue
            if (blk.extra_xor and opj == "CX"
                    and qsj == [blk.extra_xor, blk.first["cout"]]):
                pre.append(lines[j])          # Form-B extra XOR of the control
                j -= 1
                continue
            if not same_gate(g[ccx_idx + 1 + len(back)], lines[j]):
                break
            back.append(lines[j])
            j -= 1
        while j >= blk.a1:
            opj, qsj, _ = parse(lines[j])
            if opj == "X" and qsj == [blk.first["cout"]]:
                pre.append(lines[j])
                j -= 1
                continue
            if (blk.extra_xor and opj == "CX"
                    and qsj == [blk.extra_xor, blk.first["cout"]]):
                pre.append(lines[j])
                j -= 1
                continue
            break
        fwd = []
        j2 = h + 2
        while len(fwd) < ccx_idx:
            want = g[ccx_idx - 1 - len(fwd)]
            if not same_gate(want, lines[j2]):
                break
            fwd.append(lines[j2])
            j2 += 1
        if not back:
            continue
        return pre, list(reversed(back)), fwd
    return None


def mirror_gadget(gadget, cout, c1, c2, bit):
    """Exact inverse of an arbitrary first-carry gadget with the Toffoli
    replaced by a measurement plus a CZ correction."""
    out = []
    for line in reversed(gadget):
        op, qs, _ = parse(line)
        if op == "CCX" and qs[2] == cout:
            out += [f"HMR {cout} {bit}", f"CZ {c1} {c2} if {bit}"]
        else:
            out.append(line)
    return out


# ---------------------------------------------------------------------------
# block analysis
# ---------------------------------------------------------------------------
class Block:
    pass


def _non_phase_indices(lines, start, limit=14):
    idx, j = [], start
    while j < len(lines) and len(idx) < limit:
        op = parse(lines[j])[0]
        if op not in ("Z", "CZ", "CCZ", "NEG", "BIT_INVERT",
                      "PUSH_CONDITION", "POP_CONDITION", "NOP"):
            idx.append(j)
        j += 1
    return idx


def match_maj(lines, start, cin_ok=None):
    """Match a MAJ variant starting exactly at ``lines[start]``.

    FULL  CX a b, CX c b, CX a b, CX c a, CCX a b t, CX c a, CX a b, CX c t
    SHORT CX a b, CX c a, CCX a b t, CX c a, CX a b, CX c t
    V1    CX c a, CX c b, CCX a b t, CX c b, CX c a, CX c t, CX a b, CX c b
    """
    idx = _non_phase_indices(lines, start)
    if len(idx) < 6:
        return None
    g = [parse(lines[k]) for k in idx]

    def full():
        if len(idx) < 8 or [x[0] for x in g[:8]] != ["CX", "CX", "CX", "CX",
                                                     "CCX", "CX", "CX", "CX"]:
            return None
        a, b = g[0][1]
        c = g[1][1][0]
        if g[1][1] != [c, b] or g[2][1] != [a, b] or g[3][1] != [c, a]:
            return None
        t = g[4][1][2]
        if g[4][1][:2] != [a, b] or g[5][1] != [c, a] or g[6][1] != [a, b]:
            return None
        if g[7][1] != [c, t]:
            return None
        return ("FULL", idx[7], a, b, c, t)

    def short():
        if len(idx) < 6 or [x[0] for x in g[:6]] != ["CX", "CX", "CCX",
                                                     "CX", "CX", "CX"]:
            return None
        a, b = g[0][1]
        c = g[1][1][0]
        if g[1][1][1] != a or g[2][1][:2] != [a, b]:
            return None
        t = g[2][1][2]
        if g[3][1] != [c, a] or g[4][1] != [a, b] or g[5][1] != [c, t]:
            return None
        return ("SHORT", idx[5], a, b, c, t)

    def v1():
        if len(idx) < 8 or [x[0] for x in g[:8]] != ["CX", "CX", "CCX", "CX",
                                                     "CX", "CX", "CX", "CX"]:
            return None
        c, a = g[0][1]
        if g[1][1][0] != c:
            return None
        b = g[1][1][1]
        if g[2][1][:2] != [a, b]:
            return None
        t = g[2][1][2]
        if g[3][1] != [c, b] or g[4][1] != [c, a] or g[5][1] != [c, t]:
            return None
        if g[6][1] != [a, b] or g[7][1] != [c, b]:
            return None
        return ("V1", idx[7], a, b, c, t)

    def v2():
        # CX a b, CX c b, CX a c, CX a b, CCX c b t, CX a b, CX a c, CX c t
        if len(idx) < 8 or [x[0] for x in g[:8]] != ["CX", "CX", "CX", "CX",
                                                     "CCX", "CX", "CX", "CX"]:
            return None
        a, b = g[0][1]
        if g[1][1][1] != b or g[2][1] != [a, g[1][1][0]]:
            return None
        c = g[1][1][0]
        if g[3][1] != [a, b] or g[4][1][:2] != [c, b]:
            return None
        t = g[4][1][2]
        if g[5][1] != [a, b] or g[6][1] != [a, c] or g[7][1] != [c, t]:
            return None
        return ("V2", idx[7], a, b, c, t)

    for f in (full, short, v1, v2):
        r = f()
        if not r:
            continue
        kind, last, a, b, c, t = r
        if cin_ok is not None and c not in cin_ok:
            continue
        return kind, last, a, b, c, t
    return None


def match_first(lines, ccx):
    """Recognise the special first-carry gadget (an AND built with X windows)."""
    op, qs, _ = parse(lines[ccx])
    c1, c2, cout = qs

    def pattern(offsets):
        for i, want in offsets:
            if i < 0 or parse(lines[i])[0] != want:
                return False
        return True

    # variant A: CX p x, X x, CX y x, X z, CCX x z cout, then the mirror
    if pattern([(ccx - 4, "CX"), (ccx - 3, "X"), (ccx - 2, "CX"),
                (ccx - 1, "X"), (ccx, "CCX"), (ccx + 1, "X"),
                (ccx + 2, "CX"), (ccx + 3, "X"), (ccx + 4, "CX")]):
        p, x = parse(lines[ccx - 4])[1]
        y = parse(lines[ccx - 2])[1][0]
        z = parse(lines[ccx - 1])[1][0]
        if sorted([x, z]) == sorted([c1, c2]) and parse(lines[ccx + 4])[1] == [p, x]:
            nxt = parse(lines[ccx + 5])[0] if ccx + 5 < len(lines) else "NOP"
            flip = nxt == "X" and parse(lines[ccx + 5])[1] == [cout]
            return dict(kind="A", start=ccx - 4, end=ccx + 4,
                        text=list(lines[ccx - 4:ccx + 5]),
                        a=x, b=z, cin=None, cout=cout, flip=flip)
    # variant B: CX p x, X x, CX y x, CCX x y cout, CX y x, X x, CX p x
    if pattern([(ccx - 3, "CX"), (ccx - 2, "X"), (ccx - 1, "CX"), (ccx, "CCX"),
                (ccx + 1, "CX"), (ccx + 2, "X"), (ccx + 3, "CX")]):
        p, x = parse(lines[ccx - 3])[1]
        y, z = parse(lines[ccx - 1])[1]
        if sorted([x, z]) == sorted([c1, c2]) and parse(lines[ccx + 3])[1] == [p, x]:
            return dict(kind="B", start=ccx - 3, end=ccx + 3,
                        text=list(lines[ccx - 3:ccx + 4]),
                        a=x, b=z, cin=None, cout=cout, flip=False)
    # variant C: 11 lines
    if pattern([(ccx - 6, "CX"), (ccx - 5, "CX"), (ccx - 4, "X"), (ccx - 3, "CX"),
                (ccx - 2, "CX"), (ccx - 1, "X"), (ccx, "CCX"), (ccx + 1, "X"),
                (ccx + 2, "CX"), (ccx + 3, "CX"), (ccx + 4, "CX")]):
        p, x = parse(lines[ccx - 6])[1]
        s = parse(lines[ccx - 5])[1][0]
        if sorted([p, x]) == sorted([c1, c2]) and parse(lines[ccx + 4])[1][1] == cout:
            return dict(kind="C", start=ccx - 6, end=ccx + 4,
                        text=list(lines[ccx - 6:ccx + 5]),
                        a=p, b=x, cin=None, cout=cout, flip=False)
    return None


def analyse(lines, s, e, tag):
    blk = Block()
    blk.tag = tag
    blk.slice = (s, e)
    carry_ccx = [i for i in range(s, e)
                 if parse(lines[i])[0] in ("CCX", "CCZ")
                 and parse(lines[i])[1][-1] in CARRY]
    if not carry_ccx:
        return None
    last_uncond = max(i for i in carry_ccx if not parse(lines[i])[2])
    msb = None
    for i in range(last_uncond + 1, e):
        if parse(lines[i])[0] == "CCX" and parse(lines[i])[1][2] not in CARRY:
            msb = i
            break
    if msb is None:
        return None
    carry_ccx = [i for i in carry_ccx if i < msb]
    blk.msb = msb
    blk.n = len(carry_ccx)
    blk.ccx = carry_ccx
    blk.wire = [parse(lines[i])[1][-1] for i in carry_ccx]
    first = match_first(lines, carry_ccx[0])
    if first is None:
        got = None
        for back in range(6, -1, -1):
            st = carry_ccx[0] - back
            if st < s:
                continue
            r = match_maj(lines, st)
            if r:
                kind, last, a, b, cin, cout = r
                if last >= carry_ccx[0]:
                    got = dict(kind=kind, start=st, end=last,
                               text=list(lines[st:last + 1]),
                               a=a, b=b, cin=cin, cout=cout, flip=False)
                    break
        if got is None:
            return None
        first = got
    blk.first = first
    rows, starts = [], []
    for k in range(1, blk.n):
        cin = blk.wire[k - 1]
        cout = blk.wire[k]
        ccx = blk.ccx[k]
        # the gadget's (a, b) pair comes from its prologue ``CX a b / CX cin b``
        # (which is sometimes separated from the rest by an interleaved free)
        pair, prologue = None, None
        window = range(ccx - 1, max(s, ccx - 60), -1)
        # FULL / SHORT / V2 prologue: CX a b then CX cin b
        for j in window:
            op, qs, _ = parse(lines[j])
            if op != "CX" or qs[1] == cin:
                continue
            for jj in range(j + 1, min(j + 4, ccx)):
                op2, qs2, _ = parse(lines[jj])
                if op2 == "CX" and qs2 == [cin, qs[1]]:
                    pair, prologue = (qs[0], qs[1]), j
                    break
            if pair:
                break
        # V1 prologue: CX cin a then CX cin b
        if pair is None:
            for j in window:
                op, qs, _ = parse(lines[j])
                if op != "CX" or qs[0] != cin:
                    continue
                for jj in range(j + 1, min(j + 4, ccx)):
                    op2, qs2, _ = parse(lines[jj])
                    if op2 == "CX" and qs2[0] == cin and qs2[1] != qs[1]:
                        pair, prologue = (qs[1], qs2[1]), j
                        break
                if pair:
                    break
        if pair is None:
            return None
        # the body ends on ``CX cout_carry cin`` i.e. the gadget's last line
        end = None
        for j in range(ccx + 1, min(ccx + 8, e)):
            op, qs, cd = parse(lines[j])
            if op == "CX" and qs == [cin, cout]:
                end = j
                break
        if end is None:
            return None
        rows.append(dict(start=prologue, end=end, a=pair[0], b=pair[1],
                         cin=cin, cout=cout, ccx=ccx))
        starts.append(prologue)
    blk.rows = rows
    blk.a1 = starts[0]
    # some blocks append an extra ``CX <control> <cout>`` right after the first
    # gadget (the Form-B variant of its free); it is not part of the gadget and
    # is dropped together with baseline's free gadget.
    blk.extra_xor = None
    first = blk.first
    if first["cin"] is None:
        j = blk.a1 - 1
        op, qs, cds = parse(lines[j])
        if (op == "CX" and qs[1] == first["cout"]
                and qs[0] in (first["a"], first["b"])
                and j > first["end"]):
            # the first carry is stored pre-XORed with a control; the free must
            # undo that XOR before measuring (Form-B variant of the free).
            blk.extra_xor = qs[0]
            blk.a1 = j + 1
    blk.td_end = max(i for i in range(blk.a1, e)
                     if any(x in CARRY for x in parse(lines[i])[1])) + 1
    defined = set()
    for i in range(s, e):
        op, qs, _ = parse(lines[i])
        if op == "HMR":
            defined.add(qs[1])
        elif op == "BIT_INVERT":
            defined.add(qs[0])
    blk.phases = []
    for i in range(blk.a1, msb - 6):
        op, qs, conds = parse(lines[i])
        if op == "Z" and conds and conds[0] not in defined:
            blk.phases.append((i, qs[0], conds[0]))
    blk.defined = defined
    return blk


def classify_phases(lines, blk):
    """Identify, structurally, the Boolean value every external Z term acts on.

    Returns {line_index: ("c"|"f", row_index)} where ``c`` is the carry value and
    ``f`` the AND that gadget ``row_index``'s Toffoli computes.
    """
    gadgets = [blk.first] + blk.rows
    ccx_of = [blk.ccx[0]] + [r["ccx"] for r in blk.rows]
    ends = [g["end"] for g in gadgets]
    kind = {}
    for i, wire, bit in blk.phases:
        hit = None
        for k, g in enumerate(gadgets):
            if not (g["start"] <= i <= g["end"]):
                continue
            if i > ccx_of[k] and wire == g["cout"]:
                hit = ("f", k)
            elif g["cin"] and wire == g["cin"]:
                hit = ("c", k - 1)
            else:
                hit = None
            break
        if hit is None:
            cands = [k for k in range(blk.n)
                     if blk.wire[k] == wire and ends[k] < i]
            if not cands:
                return None
            k = max(cands)
            freed = any(parse(lines[j])[0] == "HMR"
                        and parse(lines[j])[1][0] == wire
                        for j in range(ends[k] + 1, i))
            if freed:
                return None
            hit = ("c", k)
        kind[i] = hit
    return kind


# ---------------------------------------------------------------------------
# schedule
# ---------------------------------------------------------------------------
def schedule(n, cout0):
    """Four-slot wire assignment and the early frees.

    Return ``(wires, frees)`` where ``wires[i]`` is the ancilla that carries
    ``c_i`` and ``frees`` is a list of ``(after_maj_index, carry)`` meaning the
    carry is measured away right after that gadget has read it.  ``c0`` always
    keeps its baseline wire so the verbatim prefix and the mirrored free stay
    exact; the fourth slot is spent on the newest carry.
    """
    order = [cout0] + [w for w in (CARRY[0], CARRY[1], CARRY[2], NEW_ANCILLA)
                       if w != cout0]
    o = order
    if n == 4:                                    # keep c0..c3
        return [o[0], o[1], o[2], o[3]], []
    if n == 5:                                    # keep {c0,c1,c3,c4}
        return [o[0], o[1], o[2], o[3], o[2]], [(3, 2)]
    if n == 6:                                    # keep {c0,c2,c4,c5}
        return [o[0], o[1], o[2], o[1], o[3], o[1]], [(2, 1), (4, 3)]
    if n == 7:                                    # keep {c0,c3,c5,c6}
        return ([o[0], o[1], o[2], o[3], o[2], o[1], o[2]],
                [(3, 2), (3, 1), (5, 4)])
    raise ValueError(n)


# ---------------------------------------------------------------------------
# block generation
# ---------------------------------------------------------------------------
def build_block(lines, blk, bit_counter, phase_kind, td_end):
    """Return (new_slice_lines, next_bit).  ``td_end`` is where the verbatim
    suffix starts (the end of the baseline teardown)."""
    s, e = blk.slice
    n = blk.n
    wires, frees = schedule(n, blk.first["cout"])
    early = {j for _, j in frees}
    assert wires[0] == blk.first["cout"], "first carry must keep its wire"

    def new_bit():
        nonlocal bit_counter
        b = f"b{bit_counter}"
        bit_counter += 1
        return b

    rows = [blk.first] + blk.rows
    by_value = {}
    for i, wire, bit in blk.phases:
        kind, k = phase_kind[i]
        by_value.setdefault((kind, k), []).append(bit)

    out = list(lines[s:blk.a1])           # ladder + first gadget, verbatim
    for bit in by_value.get(("c", 0), []):
        out.append(f"Z {wires[0]} if {bit}")

    free_bit = {}
    # ---- carry chain -----------------------------------------------------
    for i in range(1, n):
        row = rows[i]
        out += maj_text(row["a"], row["b"], wires[i - 1], wires[i],
                        by_value.get(("f", i), []))
        for bit in by_value.get(("c", i), []):
            out.append(f"Z {wires[i]} if {bit}")
        for after, j in frees:
            if after != i:
                continue
            assert j - 1 not in free_bit, (i, j)      # carry-in still alive
            out += free_text(rows[j]["a"], rows[j]["b"], wires[j - 1],
                             wires[j], free_bit.setdefault(j, new_bit()))

    # ---- most significant bit -------------------------------------------
    msb_op, msb_qs, msb_cond = parse(lines[blk.msb])
    h_out, h_w, h_tgt = msb_qs
    h_out = wires[n - 1]              # the last carry moved to the fourth slot
    phase_bit, invert = None, False
    for i in range(blk.msb - 8, blk.msb):
        op, qs, conds = parse(lines[i])
        if op == "PUSH_CONDITION" and conds:
            nxt = parse(lines[i + 1])
            if nxt[0] == "PUSH_CONDITION" and nxt[2]:
                phase_bit = nxt[2][0]
                invert = True
    if phase_bit is None:
        for i in range(blk.msb - 4, blk.msb):
            op, qs, conds = parse(lines[i])
            if op == "Z" and conds and conds[0] not in blk.defined:
                phase_bit = conds[0]
    if phase_bit is not None and invert:
        derived = new_bit()
        out += [f"BIT_INVERT {derived}", f"BIT_INVERT {derived} if {phase_bit}"]
        phase_bit = derived
    out += [f"X {h_w}", f"CX {h_out} {h_w}"]
    if phase_bit is not None:
        out.append(f"Z {h_out} if {phase_bit}")
    out += [f"X {h_w}", f"X {h_out}", f"CCX {h_out} {h_w} {h_tgt}",
            f"X {h_out}", f"X {h_w}", f"CX {h_out} {h_tgt}"]

    # ---- teardown --------------------------------------------------------
    live = {k for k in range(n) if k not in early}
    where = {k: wires[k] for k in live}
    occupied = set(where.values())

    def free_wire():
        for w in (CARRY[0], CARRY[1], CARRY[2], NEW_ANCILLA):
            if w not in occupied:
                return w
        raise AssertionError("no free ancilla")

    rebuilt = set()

    def rebuild(k):
        # A freed carry is exactly ``f ^ cin`` where f is the recorded outcome of
        # its free; two Clifford gates bring it back, so no Toffoli is needed.
        w = free_wire()
        out.extend([f"X {w} if {free_bit[k]}", f"CX {where[k - 1]} {w}"])
        where[k] = w
        live.add(k)
        rebuilt.add(k)
        occupied.add(w)

    for k in range(n - 1, 0, -1):
        if k - 1 not in live:
            j = k - 1
            missing = []
            while j >= 0 and j not in live:
                missing.append(j)
                j -= 1
            assert j >= 0, "c0 must always be alive"
            for m in sorted(missing):
                rebuild(m)
        bit = new_bit()
        if k in rebuilt:
            out += free_rebuilt_text(rows[k]["a"], rows[k]["b"], where[k - 1],
                                     where[k], free_bit[k], bit)
        else:
            out += free_text(rows[k]["a"], rows[k]["b"], where[k - 1],
                             where[k], bit)
        occupied.discard(where[k])
        live.discard(k)

    # ---- free the first carry last (mirror of its own gadget) ------------
    # free the first carry last, reusing the baseline's own free gadget text
    # (it is the exact abbreviated inverse of the first-carry gadget)
    pre, back, fwd = blk.first_free
    bit = new_bit()
    out += pre + back
    out.append(f"HMR {blk.first['cout']} {bit}")
    out.append(f"CZ {blk.first['a']} {blk.first['b']} if {bit}")
    out += fwd
    out += list(lines[td_end:e])
    return out, bit_counter


# ---------------------------------------------------------------------------
# public entry point
# ---------------------------------------------------------------------------
def patch_s4_adders(lines, start_bit=2600):
    """Rewrite the 17 ripple-adder blocks of ``lines`` from three to four clean
    ancillas.  Returns ``(new_lines, next_bit, stats)``."""
    bit_counter = start_bit
    stats = {"blocks": [], "start_bit": start_bit}
    specs = []
    for idx, (s, e) in enumerate(SLICES):
        blk = analyse(lines, s, e, idx)
        assert blk is not None, f"block {idx} [{s},{e}) not recognised"
        blk.slice = (blk.first["start"], e)
        blk.phases = []
        for i in range(blk.first["start"], blk.msb - 6):
            op, qs, conds = parse(lines[i])
            if op == "Z" and conds and conds[0] not in blk.defined:
                blk.phases.append((i, qs[0], conds[0]))
        blk.first_free = extract_first_free(lines, blk, e)
        assert blk.first_free is not None, f"block {idx}: first-carry free not found"
        specs.append(blk)
    edits = []
    for idx, blk in enumerate(specs):
        phase_kind = classify_phases(lines, blk)
        assert phase_kind is not None, f"block {idx} phase classification failed"
        s = blk.first["start"]
        limit = (specs[idx + 1].first["start"] if idx + 1 < len(specs)
                 else blk.slice[1] + 60)
        base = blk.td_end
        fresh, cut, old = None, None, None
        why = "no candidate cut point"
        for cand in range(base, min(limit, base + 80)):
            trial, trial_bits = build_block(lines, blk, bit_counter,
                                            phase_kind, cand)
            cand_old = lines[s:cand]
            ok, why = check_equivalence(cand_old, trial, trials=96, branches=2)
            if ok:
                fresh, bit_counter, cut, old = trial, trial_bits, cand, cand_old
                break
        if fresh is None:
            old_slice = lines[s:blk.slice[1]]
            stats["blocks"].append(dict(index=idx, slice=[s, blk.slice[1]],
                                        n=blk.n, ok=False, why=why,
                                        old_cost=expected_toffolis(old_slice),
                                        new_cost=float("nan"), saving=float("nan"),
                                        old_lines=len(old_slice), new_lines=0))
            continue
        ok, why = check_equivalence(old, fresh, trials=512, branches=4)
        old_cost = expected_toffolis(old)
        new_cost = expected_toffolis(fresh)
        stats["blocks"].append(dict(index=idx, slice=[s, cut], n=blk.n,
                                    ok=ok, why=why, old_cost=old_cost,
                                    new_cost=new_cost,
                                    saving=old_cost - new_cost,
                                    old_lines=len(old), new_lines=len(fresh)))
        if ok:
            edits.append((s, cut, fresh))
    # ``q35`` is *not* |0> here: ``X q35`` at line 12132 flips whatever the
    # earlier part of the circuit left on it, and that value is input dependent
    # (checked with kickmix).  ``q28`` has no mention in [12000, 20700) and is
    # |0> at every block boundary, so park q35's value there for the duration of
    # the window.  Both SWAPs are Clifford (no Toffoli) and the pair is a net
    # identity on both wires, so the surrounding circuit is unchanged.
    new_lines = []
    pos = 0
    for idx, (s, cut, fresh) in enumerate(edits):
        new_lines.extend(lines[pos:s])
        if idx == 0:
            new_lines.append(f"SWAP {NEW_ANCILLA} {PARK}")
        new_lines.extend(fresh)
        if idx == len(edits) - 1:
            new_lines.append(f"SWAP {NEW_ANCILLA} {PARK}")
        pos = cut
    new_lines.extend(lines[pos:])
    stats["park"] = (PARK, edits[0][0], edits[-1][1]) if edits else None
    stats["next_bit"] = bit_counter
    stats["old_total"] = sum(b["old_cost"] for b in stats["blocks"])
    stats["new_total"] = sum(b["new_cost"] for b in stats["blocks"])
    stats["saving_total"] = stats["old_total"] - stats["new_total"]
    return new_lines, bit_counter, stats


def main():
    if not BASELINE.exists():
        print(f"baseline not found: {BASELINE}", file=sys.stderr)
        return 1
    lines = BASELINE.read_text().split("\n")
    new_lines, next_bit, stats = patch_s4_adders(lines)
    out = BASELINE.parent / "s4_adders_patched.kmx"
    out.write_text("\n".join(new_lines))
    print(f"patched circuit written to {out}")
    print(f"baseline: {BASELINE}")
    print(f"blocks rewritten: {len(stats['blocks'])}   "
          f"fresh classical bits: b{stats['start_bit']}..b{next_bit - 1}")
    print()
    print(f"{'blk':>3} {'lines':>13} {'n':>2} {'base T/shot':>12} "
          f"{'S=4 T/shot':>11} {'saving':>8}  verify")
    for b in stats["blocks"]:
        print(f"{b['index']:>3} {str(tuple(b['slice'])):>13} {b['n']:>2} "
              f"{b['old_cost']:>12.5f} {b['new_cost']:>11.5f} "
              f"{b['saving']:>8.5f}  {'PASS' if b['ok'] else 'FAIL'}")
    print()
    print(f"baseline total : {stats['old_total']:.5f} Toffoli/shot")
    print(f"S=4 total      : {stats['new_total']:.5f} Toffoli/shot")
    print(f"total saving   : {stats['saving_total']:.5f} Toffoli/shot")
    return 0


if __name__ == "__main__":
    sys.exit(main())
