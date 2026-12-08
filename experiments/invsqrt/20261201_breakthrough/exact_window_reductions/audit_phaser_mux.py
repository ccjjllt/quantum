"""Manual checks for rotation-only matrix products in four phaser subblocks."""
from itertools import product

from phaser_function import SOURCE, parse


def outputs(ops, begin, end, assignment):
    q = [0] * 36
    for wire, bit in assignment.items():
        q[wire] = bit
    features = []
    for idx, gate, args, guard in ops:
        if idx < begin or idx >= end or guard is not None:
            continue
        wires = [int(a[1:]) for a in args if a.startswith("q")]
        if gate == "X":
            q[wires[0]] ^= 1
        elif gate == "CX":
            q[wires[1]] ^= q[wires[0]]
        elif gate == "CCX":
            q[wires[2]] ^= q[wires[0]] & q[wires[1]]
        elif gate == "HMR":
            q[wires[0]] = 0
        elif gate == "Z_POW":
            features.append(q[wires[0]] ^ 1)
    return tuple(features)


def matrix_columns(ops, begin, end, data):
    # The map is linear in the data for each of the four selector assignments.
    # Remove the common 00 linear map; collect three residual maps into one bit mask.
    columns = set()
    for src in data:
        tables = [outputs(ops, begin, end, {src: 1, 20: ep & 1, 28: ep >> 1})
                  for ep in range(4)]
        width = len(tables[0])
        mask = sum((tables[ep][j] ^ tables[0][j]) << (j + (ep - 1) * width)
                   for ep in range(1, 4) for j in range(width))
        columns.add(mask)
    return width, columns


def span(vectors):
    result = frozenset({0})
    for v in vectors:
        result = result | {x ^ v for x in result}
    return result


def has_product_circuit(width, columns, budget):
    # Backwards enumeration. At a node, choose the three possible selector
    # coefficients, the subset of final outputs and the subset of later products
    # to which the node feeds. Fresh input parities can be solved independently.
    target = span(columns)
    repeat_mask = sum(1 << (width * j) for j in range(3))
    direct = [v * repeat_mask for v in range(1 << width)]
    controls = [
        sum((((ep & c).bit_count() & 1) * ((1 << width) - 1)) << ((ep - 1) * width)
            for ep in range(1, 4))
        for c in (1, 2, 3)
    ]
    spaces = {frozenset({0})}
    for step in range(budget):
        remaining = budget - step - 1
        next_spaces = set()
        for space in spaces:
            sources = {a ^ b for a in direct for b in space}
            for control in controls:
                for z in {control & s for s in sources} - space:
                    bigger = space | {x ^ z for x in space}
                    if len(target) > len(bigger & target) << remaining:
                        continue
                    if target <= bigger:
                        return True
                    next_spaces.add(bigger)
        spaces = next_spaces
    return False


def check_low_five(ops):
    wires = [25, 2, 6, 10, 14, 35, 28, 20]
    for a, b, c, d, j, k, p, e in product((0, 1), repeat=8):
        t7 = p & (a ^ b ^ c ^ d)
        t6 = (p ^ e) & (a ^ c ^ t7)
        t5 = (p ^ e) & (c ^ d ^ j ^ k ^ t6 ^ t7)
        t4 = p & (b ^ a ^ t7)
        t3 = e & (d ^ k ^ t5 ^ t6 ^ t7)
        t2 = p & (b ^ j ^ t3 ^ t6)
        t1 = e & (b ^ d ^ t7)
        rebuilt = (b^t4^t7, c^t4^t6, d^t1^t4,
                   j^t2^t3, k^t3^t4^t5^t6^t7)
        assignment = dict(zip(wires, (a,b,c,d,j,k,p,e)))
        assert rebuilt == outputs(ops, 10962, 11063, assignment)


def check_high_three(ops):
    wires = [18, 35, 14, 10, 28, 20]
    for f,a,b,c,u,v in product((0, 1), repeat=6):
        p5 = (u^v) & a
        p4 = (u^v) & c
        p3 = v & (a^b^c^p4^p5)
        p2 = u & (f^a^c^p3^p4)
        p1 = v & (f^b^c^p3^p4)
        rebuilt = (p1, p2^p5, f^p1^p2^p3)
        assert rebuilt == outputs(ops, 11080, 11116, dict(zip(wires, (f,a,b,c,u,v))))


if __name__ == "__main__":
    gates = parse(SOURCE.read_text().splitlines())
    check_high_three(gates)
    check_low_five(gates)
    print("Rotation features matched on 64/64 high and 256/256 low assignments.")
    groups = [
        ("I/II low",10579,10654,[31,3,7,11,26,34],6),
        ("III low",10962,11063,[25,2,6,10,14,35],6),
        ("IV low",11507,11641,[31,3,7,11,26,34],6),
        ("III high",11080,11116,[18,35,14,10],4),
    ]
    for label, begin, end, data, budget in groups:
        width, columns = matrix_columns(gates, begin, end, data)
        assert not has_product_circuit(width, columns, budget)
        print(f"{label}: ruled out {budget} selector-linear product nodes.")
