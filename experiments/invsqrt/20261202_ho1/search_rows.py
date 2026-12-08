"""Kaggle CPU search for a five-bit A4+A5 operand with E8 as the ripple carry-in.

Example on Kaggle: python search_rows.py --first-gate all --seconds 1200
Certificate replay: python search_rows.py --check rows_certificate.json
The search runs only on explicit invocation. It models AND gates with free XOR
and constants. An arithmetic certificate still needs reversible scheduling and
phase handling before it becomes a KMX candidate.
"""

import argparse
import json
import time
from pathlib import Path


NAMES = ["1", "E9", "E10", "E11", "E14", "E13", "E12", "q26"]
WIDTH = 1 << (len(NAMES) - 1)
ONE = (1 << WIDTH) - 1
INPUTS = [ONE] + [
    sum(((row >> bit) & 1) << row for row in range(WIDTH))
    for bit in range(len(NAMES) - 1)
]


def source_word(row, bias):
    a, b, z, h, g, c, t = [(row >> i) & 1 for i in range(7)]
    return 15 + (1 + 2 * z) * (a + 2 * b) + 5 * z + (1 - 2 * t) * h * (1 + g + g * c) + bias


def target_words(bias):
    values = [source_word(i, bias) for i in range(WIDTH)]
    if not (0 <= min(values) and max(values) < 32):
        raise ValueError("this bias does not fit an unsigned five-bit word")
    return [sum(((v >> bit) & 1) << i for i, v in enumerate(values)) for bit in range(5)]


def combinations(basis):
    words = [0]
    for v in basis:
        words += [x ^ v for x in words]
    return words


class Basis:
    def __init__(self, words):
        self.pivots = {}
        for index, word in enumerate(words):
            rest, coeff = self.reduce(word)
            if rest:
                self.pivots[rest.bit_length()] = rest, coeff ^ (1 << index)
        self.order = sorted(self.pivots, reverse=True)

    def reduce(self, word):
        coeff = 0
        while word.bit_length() in self.pivots:
            value, mask = self.pivots[word.bit_length()]
            word ^= value
            coeff ^= mask
        return word, coeff

    def residue(self, word):
        for p in self.order:
            if (word >> (p - 1)) & 1:
                word ^= self.pivots[p][0]
        return word

    def key(self):
        rows = []
        for p in reversed(self.order):
            v = self.pivots[p][0]
            for w in reversed(rows):
                if v & (1 << (w.bit_length() - 1)):
                    v ^= w
            rows.append(v)
        return tuple(rows)


class Expired(Exception):
    pass


def search(bias, mode, seconds, gates):
    targets = target_words(bias)
    end = time.monotonic() + seconds
    visited = set()
    stats = {"nodes": 0, "pairs_considered": 0}

    def check_time():
        if time.monotonic() >= end:
            raise Expired

    def visit(words, steps):
        check_time()
        basis = Basis(words)
        # Independent missing outputs bound the remaining nonlinear dimension.
        extra = []
        for v in targets:
            if Basis(words + extra).reduce(v)[0]:
                extra.append(v)
        if not extra:
            return {
                "bias": bias, "inputs": NAMES,
                "gates": steps, "output_masks": [basis.reduce(v)[1] for v in targets],
            }
        remaining = gates - len(steps)
        if len(extra) > remaining:
            return None
        key = basis.key()
        if key in visited:
            return None
        visited.add(key)
        stats["nodes"] += 1
        # With no spare direction left, every new gate has to lie in this span.
        allowed = None
        if len(extra) == remaining:
            allowed = set(combinations(words + extra))

        # Flipping the constant of either factor only adds an existing affine
        # signal to its product. For each two-dimensional space of factor masks
        # choose the two masks with distinct top pivots, zeroing the smaller
        # pivot in the larger mask. The other basis choices give the same product
        # modulo currently available signals.
        indices = list(range(1, len(words)))
        if not steps and mode == "upper":
            indices = [4, 5, 6]
        factors = combinations([words[i] for i in indices])
        masks = combinations([1 << i for i in indices])
        seen = set()
        if not steps and 4 in indices and 5 in indices:
            preferred = (1 << indices.index(4), 1 << indices.index(5))
        else:
            preferred = None

        def try_pair(i, j):
            product = factors[i] & factors[j]
            if allowed is not None and product not in allowed:
                return None
            residue = basis.residue(product)
            if not residue or residue in seen:
                return None
            seen.add(residue)
            return visit(words + [product], steps + [[masks[i], masks[j]]])

        if preferred:
            found = try_pair(*preferred)
            if found:
                return found
        for j in range(2, len(factors)):
            if j % 32 == 0:
                check_time()
            top = 1 << (j.bit_length() - 1)
            for i in range(1, top):
                if j & (1 << (i.bit_length() - 1)):
                    continue
                stats["pairs_considered"] += 1
                found = try_pair(i, j)
                if found:
                    return found
        return None

    try:
        hit = visit(INPUTS.copy(), [])
    except Expired:
        return "time_limit", None, stats
    return ("found" if hit else "exhausted"), hit, stats


def xor_value(mask, values):
    if type(mask) is not int or not 0 <= mask < (1 << len(values)):
        raise ValueError("invalid certificate operand mask")
    return sum(bit for index, bit in enumerate(values) if (mask >> index) & 1) % 2


def verify(cert):
    if cert["inputs"] != NAMES or len(cert["output_masks"]) != 5:
        raise ValueError("invalid certificate interface")
    for row in range(WIDTH):
        a, b, z, h, g, c, t = [(row >> i) & 1 for i in range(7)]
        signals = [1, a, b, z, h, g, c, t]
        for left, right in cert["gates"]:
            signals.append(xor_value(left, signals) & xor_value(right, signals))
        out = sum(xor_value(mask, signals) << i for i, mask in enumerate(cert["output_masks"]))
        # Replay the original ripple addend bits independently of source_word.
        carry = a & (1 ^ b ^ z)
        high = b & carry
        v = 1 ^ a ^ z
        row4 = v + 2 * (b ^ v) + 4 * (b ^ carry) + 8 * (z ^ high) + 16 * high
        hg = h & g
        row5 = t + (t ^ h ^ (hg & (1 ^ c))) + 2 * (t ^ hg) + 4 * (1 ^ t) + 8
        if out != row4 + row5 + cert["bias"]:
            raise ValueError(f"certificate failed for row {row}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bias", type=int, nargs="+", default=[-1, -4, -5],
                        help="constant added to A4-E8+A5; valid from -12 to -1")
    parser.add_argument("--gates", type=int, default=6, choices=range(1, 8))
    parser.add_argument("--first-gate", choices=["upper", "all"], default="upper")
    parser.add_argument("--seconds", type=float, default=300, help="wall time per bias")
    parser.add_argument("--certificate", type=Path, default=Path("rows_certificate.json"))
    parser.add_argument("--check", type=Path, help="verify an existing certificate and exit")
    args = parser.parse_args()
    if args.check:
        cert = json.loads(args.check.read_text())
        verify(cert)
        print("Verified on all 128 input words.")
        return
    if args.seconds <= 0 or any(not -12 <= k <= -1 for k in args.bias):
        parser.error("positive seconds and biases in [-12,-1] are required")
    for bias in args.bias:
        start = time.monotonic()
        status, hit, stats = search(bias, args.first_gate, args.seconds, args.gates)
        print(json.dumps({"bias": bias, "first_gate": args.first_gate, "max_gates": args.gates,
                          "status": status, "seconds": round(time.monotonic() - start, 2),
                          **stats}), flush=True)
        if hit:
            verify(hit)
            args.certificate.write_text(json.dumps(hit, indent=2) + "\n")
            print(f"Verified all 128 input words; wrote {args.certificate}", flush=True)
            return


if __name__ == "__main__":
    main()
