"""Test delayed diagonal-Clifford correction of the b534 cubic, on a fixed value path.

All PC labels are one-based. The sole nonzero measurement outcome is b534.
The saved witness is represented implicitly by the deterministic sample and
the echelon matrix. This script writes no files.
"""
from hashlib import sha256
from itertools import combinations
from random import Random

from postphaser import SOURCE, DIGEST, MAX_X, parse, pack_rows, step


class SignSpace:
    """GF(2) columns. Complete six-pivot bands use a 64-entry reduction table."""
    def __init__(self):
        self.pivots = {}
        self.counts = {}
        self.tables = {}

    def reduce(self, value, insert=False):
        while value:
            pivot = value.bit_length() - 1
            band = pivot // 6
            shift = 6 * band
            if band in self.tables:
                value ^= self.tables[band][(value >> shift) & 63]
            elif pivot in self.pivots:
                value ^= self.pivots[pivot]
            elif not insert:
                return value
            else:
                self.pivots[pivot] = value
                self.counts[band] = self.counts.get(band, 0) + 1
                if self.counts[band] == 6:
                    lookup = [0]
                    for j in range(shift, shift+6):
                        row = self.pivots[j]
                        lower = (row >> shift) ^ len(lookup)
                        lookup += [row ^ lookup[i ^ lower] for i in range(len(lookup))]
                    self.tables[band] = lookup
                break
        return 0

    def separator(self, target):
        residue = self.reduce(target)
        assert residue
        dual = 1 << (residue.bit_length() - 1)
        for j, v in sorted(self.pivots.items()):
            if (v & dual).bit_count() % 2:
                dual |= 1 << j
        assert (dual & target).bit_count() % 2 == 1
        assert all((dual & v).bit_count() % 2 == 0 for v in self.pivots.values())
        return dual


class DiagonalCliffords:
    """Z/4 exponents low+2*high. Eliminate the low bit and retain even relations."""
    def __init__(self):
        self.signs = SignSpace()
        self.imaginary = {}

    def add_s(self, value):
        high = 0
        while value:
            j = value.bit_length()
            if j not in self.imaginary:
                self.imaginary[j] = value, high
                return
            low, carry = self.imaginary[j]
            high ^= carry ^ (low & value)
            value ^= low
        self.signs.reduce(high, insert=True)


def trace(ops, q, ones, selected_coin=534):
    bits = {}
    stack = [True]
    for pc, (op, args, guard) in enumerate(ops, 1):
        enabled = stack[-1] and (guard is None or bits.get(guard, False))
        yield pc, q
        if op == "PUSH_CONDITION":
            stack.append(enabled)
        elif op == "POP_CONDITION":
            stack.pop()
        elif enabled:
            if op == "BIT_INVERT":
                bits[args[0]] = not bits.get(args[0], False)
            elif op == "BIT_STORE0":
                bits[args[0]] = False
            elif op == "HMR":
                bits[args[1]] = args[1] == selected_coin
                q[args[0]] = 0
            elif op in ("X", "CX", "SWAP", "CCX", "CSWAP"):
                step(q, op, args, ones)
    assert stack == [True]


def main():
    raw = SOURCE.read_bytes()
    assert sha256(raw).hexdigest() == DIGEST
    ops = [parse(line) for line in raw.decode("ascii").splitlines()]
    assert ops[12048] == ("HMR", [30,534], None)
    assert ops[12054] == ("CCZ", [35,19,22], 534)
    rng = Random(195)
    samples = [rng.randrange(1,MAX_X+1) for _ in range(32768)]
    ones = (1 << len(samples)) - 1
    q = pack_rows(samples,range(22)) + [0]*14
    space = DiagonalCliffords()
    target = None
    for pc, values in trace(ops,q,ones):
        if pc == 12055:
            target = values[35] & values[19] & values[22]
        if pc == 12050:
            all_wires = [ones] + values
            for v in all_wires:
                space.add_s(v)
                space.signs.reduce(v, insert=True)
            for a,b in combinations(values,2):
                space.signs.reduce(a&b, insert=True)
        elif pc > 12050 and ops[pc-2][0] in ("CCX", "CSWAP"):
            # At most one new basis form after an AND. For CSWAP the XOR
            # of the two destination values is preserved.
            changed = values[ops[pc-2][1][-1]]
            space.add_s(changed)
            for v in values:
                space.signs.reduce(changed & v, insert=True)
    assert target is not None and ops[-1][0] not in ("CCX","CSWAP")
    dual = space.signs.separator(target)
    rank = len(space.signs.pivots)
    assert rank == 17948 and len(space.imaginary) == 644
    print("physical input draws",len(samples),"distinct",len(set(samples)),
          "sign rank",rank,"rank with target",rank+1,"S exponent low rank",len(space.imaginary))
    print("dual support",dual.bit_count(),"SHA256 of little-endian indicator",
          sha256(dual.to_bytes(len(samples)//8,"little")).hexdigest())


if __name__ == "__main__":
    main()
