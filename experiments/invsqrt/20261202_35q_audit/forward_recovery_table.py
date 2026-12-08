"""Forward PC 9064 recovery table, parking entry zeros, and late collision witnesses.

All cuts are before the specified physical instruction of the m615625 parent.
"""
from hashlib import sha256
from itertools import permutations
import json

from inverse_rows import SOURCE, SHA, proof
from inverse_reachability import parse, state
from q35_recovery_table import LAST_INPUT, SUPPORT, TABLE


def witnessed_difference(source, cut, wire, x, y):
    planes = [((x >> j) & 1) | (((y >> j) & 1) << 1) for j in range(22)]
    q = state(parse(source[:cut]), planes, 3)
    assert q[wire] in (1, 2) and all(v in (0, 3) for j, v in enumerate(q) if j != wire)
    return sum((v & 1) << j for j, v in enumerate(q) if j != wire)


def permute(word, permutation):
    return sum(((word >> i) & 1) << j for i, j in enumerate(permutation))


def main():
    raw = SOURCE.read_bytes()
    assert sha256(raw).hexdigest() == SHA
    lines = raw.decode("ascii").splitlines()
    spec = json.loads(TABLE.read_text())["q35_at_20559"]
    assert spec["support"] == SUPPORT
    known = dict(zip(spec["uk"], spec["ut"], strict=True))
    assert lines[7069] == "CX q34 q35" and lines[9065] == "X q34"
    assert lines[7181] == "CX q35 q30" and lines[9064] == "X q35"
    assert not any("q34" in l.split() for l in lines[7070:9065])
    assert not any("q35" in l.split() for l in lines[7182:9064])
    entry, end = parse(lines[:7182]), parse(lines[:9064])
    width = 14
    ones, low = proof.basis(width)
    seen = {}
    total = 0
    for high in range((LAST_INPUT >> width)+1):
        planes = low + [ones if high >> i & 1 else 0 for i in range(22-width)]
        m = ones ^ int(high == 0)
        if high == LAST_INPUT >> width:
            m &= (1 << (LAST_INPUT % (1 << width) + 1))-1
        total += m.bit_count()
        first = state(entry, planes, ones)
        q = state(end, planes, ones)
        assert not (first[22] | first[27] | q[22] | q[27]) & m
        assert ((first[35] ^ q[35]) & m) == 0
        parts = [(0, m)]
        for bit, w in enumerate(SUPPORT):
            parts = [(key | (value << bit), mask) for key, part in parts
                     for value, mask in ((0, part & ~q[w]), (1, part & q[w])) if mask]
        for key, active in parts:
            a = q[34] & active
            b = q[35] & active
            assert a in (0, active) and b in (0, active)
            pair = int(a == active), int(b == active)
            assert key not in seen or seen[key] == pair
            seen[key] = pair
    assert total == LAST_INPUT and len(seen) == len(known) == 191
    assert {key: b for key, (_, b) in seen.items()} == known
    assert sum(a for a, _ in seen.values()) == 98 and sum(known.values()) == 96
    print("PC 7182 and PC 9064: q22 = q27 = zero on every legal input and HMR history.")
    print("All 3,133,452 inputs: PC 9064 q35 reproduces the inverse 191-row table;"
          " q34 at PC 9065 gives 98 ones on the same keys.")

    # Exhaust all key-preserving coordinate permutations and translations. The
    # overlap with a unit translation is invariant, reducing the 8! search.
    keys = set(known)
    overlaps = [sum((k ^ (1 << i)) in keys for k in keys) for i in range(8)]
    autos = []
    for permutation in permutations(range(8)):
        if any(overlaps[i] != overlaps[j] for i, j in enumerate(permutation)):
            continue
        image = {permute(k, permutation) for k in keys}
        for offset in range(256):
            if {k ^ offset for k in image} == keys:
                autos.append((permutation, offset))
    assert autos == [(tuple(range(8)), 0)]
    assert not any(all(a == (b ^ ((key & mask).bit_count() & 1) ^ flip)
                       for key, (a, b) in seen.items()) for mask in range(256) for flip in (0, 1))
    print("Only identity preserves all 191 keys by input bit permutation/translation;"
          " no affine output correction maps q35 to q34.")
    for cut, w, a, b in [(7019, 24, 4, 16), (8415, 24, 4, 16),
                         (9134, 34, 2025190, 2213256), (9139, 34, 2025190, 2213256),
                         (9134, 35, 983835, 1046214), (9139, 35, 983835, 1046214),
                         (9155, 35, 983835, 1046214)]:
        common = witnessed_difference(lines, cut, w, a, b)
        print(f"PC {cut}: x={a},{b} differ only on q{w}, common masked word {common:#x}.")


if __name__ == "__main__":
    main()
