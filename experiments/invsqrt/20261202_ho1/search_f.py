"""Optional Kaggle CPU synthesis of the eleven-input eight-bit HO1 addend.

Kaggle search with python-sat installed:
    python search_f.py --gates 24 --seconds 900 --output /kaggle/working/f24.json
Replay independently of PySAT:
    python search_f.py --verify /kaggle/working/f24.json

Bit 0 of a mask selects the constant 1. Bits 1..11 select q5..q14,
then q26. Bit 12+j selects AND j. The eight output masks are LSB first.
The certificate describes F only. Reversible scheduling, ACC addition,
ancilla cleanup, HMR phase correction and KMX cost require separate work.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from threading import Timer


WIDTH = 11
DOMAIN = 1 << WIDTH
FORMAT = "ho1-11x8-xor-and-v1"


def target(src):
    """Evaluate the five original digit rows, including both upper head terms."""
    t = src >> 10
    b = [t ^ ((src >> i) & 1) for i in range(10)]

    def fold(bits):
        return [bit ^ (1 ^ bits[-1]) for bit in bits[:-1]]

    def le(bits):
        return sum(bit << i for i, bit in enumerate(bits))

    def maj(x, y, z):
        return (x & y) ^ (y & z) ^ (z & x)

    c = fold(b)
    d = fold(c)
    e = fold(d)
    a0, a1, a2 = c[0], 1 ^ c[1] ^ c[8], 1 ^ c[2] ^ c[7]
    a3, a4 = 1 ^ c[3] ^ c[6], 1 ^ c[4] ^ c[5]
    p = a0 ^ a1 ^ a2
    second = maj(1 ^ c[0] ^ c[8], 1 ^ c[1] ^ c[7], 1 ^ c[2] ^ c[6])
    row1 = le(b[:6]) + maj(a0, a1, a2)
    row2 = le(c[1:7]) + maj(p, a3, a4)
    row3 = le(d[2:8]) + maj(p ^ a3 ^ a4, second, 1 ^ c[3] ^ c[5])
    x, y, z = e[4:7]
    h = x & (1 ^ y ^ z)
    j = y & h
    v = 1 ^ x ^ z
    row4 = e[3] + le((v, y ^ v, y ^ h, z ^ j, j))
    head = b[9] & c[8]
    tail = head & (1 ^ d[7])
    row5 = t + le((t ^ b[9] ^ tail, t ^ head, 1 ^ t, 1))
    return row1 + row2 + row3 + row4 + row5


def validate_shape(cert):
    if not isinstance(cert, dict) or cert.get("format") != FORMAT:
        raise ValueError("unknown certificate format")
    gates, outputs = cert.get("gates"), cert.get("outputs")
    if not isinstance(gates, list) or not isinstance(outputs, list) or len(outputs) != 8:
        raise ValueError("expected a gate list and eight output masks")

    def legal(mask, n):
        return type(mask) is int and 0 <= mask < 1 << n

    for index, pair in enumerate(gates):
        if not isinstance(pair, list) or len(pair) != 2 or not all(
            legal(mask, 1 + WIDTH + index) for mask in pair
        ):
            raise ValueError(f"gate {index} has a malformed or forward-referencing mask")
    if not all(legal(mask, 1 + WIDTH + len(gates)) for mask in outputs):
        raise ValueError("an output mask references a missing node")


def verify_words(cert, expected):
    """Scalar replay on all words, independent of SAT variables and clauses."""
    validate_shape(cert)
    errors = []
    for src, want in enumerate(expected):
        signals = (src << 1) | 1
        for j, (left, right) in enumerate(cert["gates"]):
            value = ((signals & left).bit_count() & (signals & right).bit_count()) & 1
            signals |= value << (1 + WIDTH + j)
        got = sum(((signals & mask).bit_count() & 1) << i
                  for i, mask in enumerate(cert["outputs"]))
        if got != want:
            errors.append((src, got, want))
    return errors


class Encoding:
    def __init__(self, solver, count):
        self.solver = solver
        self.last = 0
        self.one = self.new_var()
        self.solver.add_clause([self.one])
        self.gates = [(self.mask(1 + WIDTH + j), self.mask(1 + WIDTH + j)) for j in range(count)]
        self.outputs = [self.mask(1 + WIDTH + count) for _ in range(8)]

    def new_var(self):
        self.last += 1
        return self.last

    def mask(self, width):
        return [self.new_var() for _ in range(width)]

    def product(self, a, b):
        c = self.new_var()
        for clause in ((-a, -b, c), (a, -c), (b, -c)):
            self.solver.add_clause(list(clause))
        return c

    def xor(self, a, b):
        c = self.new_var()
        for clause in ((a, b, -c), (-a, -b, -c), (a, -b, c), (-a, b, c)):
            self.solver.add_clause(list(clause))
        return c

    def add_word(self, src, expected):
        prefix = (src << 1) | 1
        active = [i for i in range(1 + WIDTH) if (prefix >> i) & 1]
        products = []

        def affine(mask):
            terms = [mask[i] for i in active]
            for j, node in enumerate(products):
                terms.append(self.product(mask[1 + WIDTH + j], node))
            value = terms[0]
            for term in terms[1:]:
                value = self.xor(value, term)
            return value

        for left, right in self.gates:
            products.append(self.product(affine(left), affine(right)))
        for i, mask in enumerate(self.outputs):
            bit = affine(mask)
            self.solver.add_clause([bit if (expected >> i) & 1 else -bit])

    def certificate(self):
        selected = {var for var in self.solver.get_model() if var > 0}

        def decode(mask):
            return sum(1 << i for i, var in enumerate(mask) if var in selected)

        return {"format": FORMAT, "gates": [[decode(a), decode(b)] for a, b in self.gates],
                "outputs": [decode(mask) for mask in self.outputs]}


def search(args, expected):
    try:
        from pysat.solvers import Solver
    except ImportError:
        print("UNAVAILABLE install the python-sat package in the Kaggle CPU environment")
        return 2

    end = time.monotonic() + args.seconds
    active = set()
    initial = [0, DOMAIN - 1] + [1 << j for j in range(WIDTH)]
    pending = initial[:args.max_rows]
    with Solver(name="g4") as solver:
        encoding = Encoding(solver, args.gates)
        while True:
            for src in pending:
                if time.monotonic() >= end:
                    print(f"UNKNOWN time limit during encoding, {len(active)} rows")
                    return 2
                encoding.add_word(src, expected[src])
                active.add(src)
            remaining = end - time.monotonic()
            if remaining <= 0:
                print(f"UNKNOWN time limit, {len(active)} rows")
                return 2
            print(f"solving {len(active)} rows, {encoding.last} SAT variables", file=sys.stderr,
                  flush=True)
            timer = Timer(remaining, solver.interrupt)
            timer.start()
            try:
                sat = solver.solve_limited(expect_interrupt=True)
            finally:
                timer.cancel()
                timer.join()
                solver.clear_interrupt()
            if sat is None:
                print(f"UNKNOWN solver interrupted, {len(active)} rows")
                return 2
            if not sat:
                print(f"UNSAT no XOR-AND network with at most {args.gates} ANDs; "
                      f"infeasible already on {len(active)} rows")
                return 0
            cert = encoding.certificate()
            errors = verify_words(cert, expected)
            if not errors:
                data = json.dumps(cert, indent=2) + "\n"
                if args.output:
                    with args.output.open("x") as f:
                        f.write(data)
                else:
                    print(data, end="")
                print(f"CERTIFIED {DOMAIN} source words, {len(cert['gates'])} AND slots")
                return 0
            if any(src in active for src, _, _ in errors):
                raise RuntimeError("SAT model disagrees with a constrained word")
            count = min(args.batch, args.max_rows - len(active), len(errors))
            if not count:
                print(f"UNKNOWN row budget, {len(active)} constrained, "
                      f"{len(errors)} counterexamples to the last model")
                return 2
            pending = [errors[i * len(errors) // count][0] for i in range(count)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--gates", type=int, help="maximum AND count for the search")
    mode.add_argument("--verify", type=Path, help="replay a certificate without PySAT")
    parser.add_argument("--seconds", type=int, default=900)
    parser.add_argument("--max-rows", type=int, default=256)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--output", type=Path, help="create a new certificate file on SAT")
    args = parser.parse_args()
    if args.gates is not None and args.gates < 0:
        parser.error("--gates must be nonnegative")
    if args.seconds <= 0 or not 1 <= args.max_rows <= DOMAIN or args.batch <= 0:
        parser.error("require positive seconds and batch size, and 1..2048 rows")
    if args.output and (args.verify or args.output.exists()):
        parser.error("--output must name a new certificate for search mode")
    expected = [target(src) for src in range(DOMAIN)]
    if not all(0 <= value < 256 for value in expected):
        raise ValueError("an HO1 target word exceeds eight bits")
    if args.verify:
        try:
            cert = json.loads(args.verify.read_text())
            errors = verify_words(cert, expected)
        except (OSError, ValueError) as exc:
            print(f"INVALID {exc}")
            return 1
        if errors:
            print(f"INVALID {len(errors)} mismatches, first (source, got, expected) {errors[0]}")
            return 1
        print(f"CERTIFIED {DOMAIN} source words, {len(cert['gates'])} AND slots")
        return 0
    return search(args, expected)


if __name__ == "__main__":
    sys.exit(main())
