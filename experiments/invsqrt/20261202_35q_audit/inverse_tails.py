"""Release the last carry slot in 18 inverse-divider windows of m615625.

Generate local KMX in memory. Verify exact phase and data maps and the
half-Toffoli expected overhead at each selected 36-live-wire peak.
"""
from collections import Counter
from fractions import Fraction
from hashlib import sha256

from inverse_rows import SOURCE, SHA, carry, exhaustive, expected_cost
from phase_leaves import clean_flags

# First PC of each edit and PC of the final carry's HMR (target parent).
CUTS = [(26044, 26062), (26147, 26165), (26272, 26290), (26425, 26443),
        (26751, 26769), (26933, 26951), (27121, 27139), (27309, 27327),
        (27497, 27515), (27685, 27703), (27873, 27891), (28061, 28079),
        (28249, 28267), (29704, 29722), (30863, 30884), (31881, 31899),
        (32600, 32618), (32868, 32886)]


def cleanup(source, h):
    _, target, bit = source[h].split()
    _, previous, _ = source[h-3].split()
    _, a, b = source[h-2].split()
    assert source[h-3:h+4] == [
        f"CX {previous} {target}", f"CX {a} {b}", f"CX {previous} {a}",
        f"HMR {target} {bit}", f"CZ {a} {b} if {bit}",
        f"CX {previous} {a}", f"CX {a} {b}"]
    return previous, a, b, target, bit


def reduced_tail(source, index):
    start, h = CUTS[index]
    end = h+18
    (v, _, _, w, _), (u, am, bm, v2, _), (p, al, bl, u2, _) = [
        cleanup(source, h+7*j) for j in range(3)]
    assert (u, v) == (u2, v2)
    middle = source[start:h+4]
    assert all(u not in l.split() for l in middle)
    # u can be erased as soon as v has been made. It then hosts w through
    # the top sum and its own erasure, entirely removing w from the window.
    moved = source[h+11:h+18]
    relocated = [" ".join(u if token == w else token for token in l.split()) for l in middle]
    bits = carry.BitAlloc(3400+5*index)
    repair = bits.alloc()
    result = moved + relocated + [f"HMR {v} {repair}"]
    result += carry.recomp_std(al, bl, p, u, repair)
    result += carry.phase_std(am, bm, u, repair)
    result += carry.uncomp_std(al, bl, p, u, bits, cond=repair)
    assert all(w not in l.split() for l in result)
    return start, end, result


def main():
    raw = SOURCE.read_bytes()
    assert sha256(raw).hexdigest() == SHA
    source = raw.decode("ascii").splitlines()
    uses = Counter(w for l in source for w in l.split() if w.startswith("b"))
    for offset in (0, 7, 14):
        inputs = {start-20: (int(cleanup(source, h+offset)[3][1:]), True) for start, h in CUTS}
        assert all(clean_flags(source, inputs).values())
    total = Fraction(0)
    for index, (start, h) in enumerate(CUTS):
        _, end, alt = reduced_tail(source, index)
        blocks = [cleanup(source, h+7*j) for j in range(3)]
        scratch = {int(x[3][1:]) for x in blocks}
        assert all(uses[x[4]] == 2 for x in blocks)
        fresh = {w for l in alt for w in l.split() if w.startswith("b") and int(w[1:]) >= 3400}
        assert all(uses[w] == 0 for w in fresh)
        # Include the source prefix that created the first two carries.
        left = source[start-20:end]
        right = source[start-20:start] + alt
        wires = {int(w[1:]) for l in left for w in l.split() if w.startswith("q")}
        free = sorted(wires - scratch)
        before, original_schedules = exhaustive(left, free)
        after, replacement_schedules = exhaustive(right, free)
        assert before == after
        delta = expected_cost(right)["CCX"] - expected_cost(left)["CCX"]
        assert delta == Fraction(1, 2)
        total += delta
        print(f"[{start},{end}) free {blocks[0][3]}; {len(free)} input bits; "
              f"{original_schedules}/{replacement_schedules} schedules; +{delta}.")
    print(f"{len(CUTS)} disjoint row windows, +{total} Toffoli-like/shot.")


if __name__ == "__main__":
    main()
