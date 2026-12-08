"""Compile the clean accumulator with the repository's parity-pivot CCX emitter."""
import argparse
import random

import kickmix as km
import numpy as np

from fourier import block_terms, mul16, verify
from single_product import euclid
from hw31.multiply import rank_update


def check(bits, k, shots):
    terms = block_terms(bits, k)
    verify(bits, k, terms)
    builder = km.CircuitBuilder()
    width = bits * (1 + 2*k)
    builder.set_max_qubits(width)
    a = builder.create_quantum_register(bits, "a")
    b = builder.create_quantum_register(bits*k, "b")
    z = builder.create_quantum_register(bits*k, "z")
    rank_update(builder, a, b, z, terms)
    circuit = builder.finish_circuit()
    stats = circuit.operation_statistics()
    assert circuit.num_qubits == width and circuit.num_bits == 0
    assert stats["CCX"] == stats.num_toffoli_like == len(terms)
    assert stats["CX"] == 2*sum(sum(w.bit_count() for w in row) - 3 for row in terms)
    wires = km.array([*a, *b, *z])
    word_mask = (1 << bits) - 1
    mul = mul16 if bits == 4 else euclid.mul
    rng = random.Random(20261201)
    def bit_planes(values):
        return np.array([[(v >> j) & 1 for v in values] for j in range(width)], dtype=bool)
    for first in range(0, shots, 64):
        inputs = [rng.getrandbits(width) for _ in range(min(64, shots-first))]
        # Include scalar zero and the multiplicative identity, both with dirty outputs.
        inputs[0] &= ~word_mask
        if len(inputs) > 1:
            inputs[1] = (inputs[1] & ~word_mask) | 1
        expected = []
        for value in inputs:
            delta = 0
            for j in range(k):
                word = (value >> (bits*(1+j))) & word_mask
                delta |= mul(value & word_mask, word) << (bits*(1+k+j))
            expected.append(value ^ delta)
        sim = km.Simulator(batch_size=len(inputs), counting_operations=True, seed=first+1)
        sim.use_same_registers_as(circuit)
        sim.write_across_shots(wires, bit_planes(inputs))
        sim.do(circuit)
        assert not np.any(sim.read_across_shots(wires) ^ bit_planes(expected))
        assert not np.any(sim.read_phase_flipped_across_shots())
        assert sim.operation_statistics().num_toffoli_like == len(inputs)*len(terms)
    print(f"m={bits} k={k} qubits={width} CCX={stats['CCX']} CX={stats['CX']} "
          f"shots={shots} value_or_phase_errors=0")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", type=int, choices=(4, 12), default=12)
    parser.add_argument("--k", type=int, nargs="+", default=[7, 35])
    parser.add_argument("--shots", type=int, default=256)
    args = parser.parse_args()
    if args.shots < 1 or min(args.k) < 1:
        parser.error("positive k and shot count required")
    for k in args.k:
        check(args.bits, k, args.shots)
