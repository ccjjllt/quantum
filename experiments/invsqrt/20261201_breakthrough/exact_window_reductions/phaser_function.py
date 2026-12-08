"""Compile the pinned phaser dump to its exact Boolean map and diagonal phase."""
from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "artifacts/20261201_breakthrough"
SOURCE = DATA / "norm_xray_v1/phaser_10540_11675.txt"
OUT = DATA / "exact_window_reductions/phaser_function.json"
QCOUNT = 36


def product(a, b):
    out = set()
    for x in a:
        for y in b:
            out.symmetric_difference_update((x | y,))
    return out


def variables(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def name(k):
    return f"q{k}" if k < QCOUNT else f"b{k - QCOUNT}"


def polynomial(terms):
    return ["*".join(map(name, variables(m))) or "1"
            for m in sorted(terms, key=lambda x: (x.bit_count(), x))]


def parse(lines):
    out = []
    for line in lines:
        i, seq = line.split(":", 1)
        args = seq.split()
        guard = None
        if "if" in args:
            guard = int(args[-1][1:])
            args = args[:-2]
        out.append((int(i), args[0], args[1:], guard))
    return out


def interpret(ops, q, classical_input, coins, one, mul):
    bits = dict(classical_input)
    stack = [one]
    phase = one ^ one
    rotations = {}
    for i, g, args, guard in ops:
        enabled = stack[-1]
        if guard is not None:
            enabled = mul(enabled, bits.get(guard, one ^ one))
        if g == "PUSH_CONDITION":
            stack.append(enabled)
            continue
        if g == "POP_CONDITION":
            stack.pop()
            continue
        if g == "BIT_INVERT":
            dest = int(args[0][1:])
            bits[dest] = bits.get(dest, one ^ one) ^ enabled
            continue
        w = [int(arg[1:]) for arg in args if arg.startswith("q")]
        if g in ("X", "CX", "CCX"):
            change = enabled
            for control in w[:-1]:
                change = mul(change, q[control])
            q[w[-1]] = q[w[-1]] ^ change
        elif g == "CSWAP":
            a, b, c = w
            delta = mul(mul(enabled, q[a]), q[b] ^ q[c])
            q[b] = q[b] ^ delta
            q[c] = q[c] ^ delta
        elif g == "HMR":
            assert enabled == one
            dest = int(args[1][1:])
            bits[dest] = coins[dest]
            phase = phase ^ mul(q[w[0]], coins[dest])
            q[w[0]] = one ^ one
        elif g == "Z_POW":
            rotations[i] = (args[1], mul(enabled, q[w[0]]))
        elif g in ("NEG", "Z", "CZ", "CCZ"):
            value = enabled
            for wire in w:
                value = mul(value, q[wire])
            phase = phase ^ value
        else:
            raise ValueError((i, g))
    assert len(stack) == 1
    return q, bits, phase, rotations


def calculate():
    raw = SOURCE.read_bytes()
    ops = parse(raw.decode().splitlines())
    assert [row[0] for row in ops] == list(range(10540, 11675))
    outcome_ids = [int(args[1][1:]) for _, g, args, _ in ops if g == "HMR"]
    live_bits = [291, 474]
    def sym(bit):
        return {1 << (QCOUNT + bit)}
    q = [{1 << j} for j in range(QCOUNT)]
    vals = interpret(ops, q, {b: sym(b) for b in live_bits},
                     {b: sym(b) for b in outcome_ids}, {0}, product)
    qout, bout, signs, rotations = vals
    signs_by_guard = defaultdict(set)
    for m in signs:
        g = m >> QCOUNT
        signs_by_guard[g].add(m & ((1 << QCOUNT) - 1))
    classical_outputs = {f"b{b}": polynomial(v) for b, v in sorted(bout.items())
                         if b not in live_bits + outcome_ids}
    artifact = {
        "dump_sha256": hashlib.sha256(raw).hexdigest(),
        "operations_half_open": [10540, 11675],
        "conventions": [
            "Each list of monomials denotes XOR. An empty list is 0 and the string 1 denotes 1.",
            "The q variables are 36 independent quantum values at entry to op 10540.",
            "b291 and b474 are incoming. HMR labels are independent output coins. Other classical bits start at their values in the pinned prefix (zero when read).",
            "HMR contributes (-1)^(coin*old_wire) and resets its wire. A Z_POW exponent is multiplied by i*pi*predicate in the complex exponential.",
            "Multiply all Z_POW factors by (-1)^sign. The sign is the XOR of the classical guard monomial times its quantum polynomial for every entry below.",
        ],
        "incoming_classical_bits": live_bits,
        "hmr_coins_in_order": outcome_ids,
        "other_written_classical_bits": classical_outputs,
        "quantum_outputs": {f"q{j}": polynomial(v) for j, v in enumerate(qout)},
        "rotation_predicates": [
            {"op": i, "half_turns": angle, "predicate": polynomial(v)}
            for i, (angle, v) in rotations.items()
        ],
        "sign_polynomial_by_transcript": [
            {"transcript_monomial": "*".join(f"b{j}" for j in variables(g)) or "1",
             "quantum_coefficient": polynomial(terms)}
            for g, terms in sorted(signs_by_guard.items())],
    }
    # Evaluate the exported textual monomials on independent rows against gate-by-gate
    # Boolean execution. Nonzero rotation predicates are compared by op, before any angle sum.
    rng = random.Random(1054011675)
    lanes = 256
    ones = (1 << lanes) - 1
    inputs = {f"q{j}": rng.getrandbits(lanes) for j in range(QCOUNT)}
    inputs.update({f"b{j}": rng.getrandbits(lanes) for j in live_bits + outcome_ids})
    numeric = interpret(ops, [inputs[f"q{j}"] for j in range(QCOUNT)],
                        {b: inputs[f"b{b}"] for b in live_bits},
                        {b: inputs[f"b{b}"] for b in outcome_ids},
                        ones, int.__and__)
    def monomial(s):
        v = ones
        if s != "1":
            for var in s.split("*"):
                v &= inputs[var]
        return v
    def evaluate(poly):
        v = 0
        for term in poly:
            v ^= monomial(term)
        return v
    for key, v in artifact["quantum_outputs"].items():
        assert evaluate(v) == numeric[0][int(key[1:])]
    for key, v in classical_outputs.items():
        assert evaluate(v) == numeric[1][int(key[1:])]
    check = 0
    for row in artifact["sign_polynomial_by_transcript"]:
        check ^= monomial(row["transcript_monomial"]) & evaluate(row["quantum_coefficient"])
    assert check == numeric[2]
    for row in artifact["rotation_predicates"]:
        angle, v = numeric[3][row["op"]]
        assert Fraction(row["half_turns"]) == Fraction(angle)
        assert evaluate(row["predicate"]) == v
    return artifact


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    result = calculate()
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"{len(result['quantum_outputs'])} output wires, "
          f"{len(result['rotation_predicates'])} rotations, "
          f"{len(result['hmr_coins_in_order'])} HMR coins, "
          f"{len(result['sign_polynomial_by_transcript'])} sign coefficients. "
          "256 packed evaluation rows matched.")
