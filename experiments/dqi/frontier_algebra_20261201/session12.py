"""GF(4096) division session using a source-preserving 65-Toffoli reciprocal.

The public beta register must remain stable through close(). Each target must
be zero on the beta=0 branch. Each old numerator's HMR phase is settled before
quotient() returns, including when later arithmetic uses the quotient.
Run: python session12.py /path/to/dqi_source/src [--compare /path/to/norm_division.py].
"""
from argparse import ArgumentParser
from pathlib import Path
import random
import runpy
import sys

import kickmix as km
import numpy as np


class DivisionSession:
    def __init__(self, builder, beta):
        from compact_inverse22 import compact_inverse_twelve
        assert len(beta) == 12
        self.builder = builder
        self.beta = beta
        self.inverse = compact_inverse_twelve(builder, beta)

    def quotient(self, word):
        from tower_inverse import kernel, phase_product, xor_product
        assert self.inverse is not None and len(word) == 12 and not set(word) & set(self.beta)
        b = self.builder
        tmp = b.alloc_qubits(12)
        xor_product(b, word, self.inverse, tmp)
        b.swap(word, tmp)
        m = b.alloc_bits(12)
        b.hmr(tmp, m)
        b.free(tmp)
        phase_product(b, self.beta, word, m, kernel(12))
        b.free(m)

    def close(self):
        from phase_inverse12 import phase_inverse_twelve_polynomial
        assert self.inverse is not None
        b = self.builder
        m = b.alloc_bits(12)
        b.hmr(self.inverse, m)
        b.free(self.inverse)
        phase_inverse_twelve_polynomial(b, self.beta, m)
        b.free(m)
        self.inverse = None


def manual(session, width, k, dependent, shots):
    from tower_inverse import xor_product
    field = km.GF2Field(12)
    nwords = 1 + k + int(dependent)
    b = km.CircuitBuilder()
    b.set_max_qubits(12*nwords + width)
    words = [b.create_quantum_register(12, f'w{i}') for i in range(nwords)]
    d = session(b, words[0])
    for j in range(1, k+1):
        if dependent and j == 2:
            xor_product(b, words[-1], words[1], words[2])
        d.quotient(words[j])
    d.close()
    circuit = b.finish_circuit()
    regs = km.array([q for w in words for q in w])
    anc = km.array([km.q(i) for i in range(circuit.num_qubits) if i not in {q.id for q in regs}])
    rng = random.Random(20261201)
    val = phase = scratch = num = 0

    def bit_matrix(items):
        return np.vstack([((np.array(a) >> np.arange(12)[:,None]) & 1).astype(bool)
                          for a in zip(*items)])

    for start in range(0, shots, 64):
        inputs, expected = [], []
        for i in range(min(64, shots-start)):
            beta = (start + i) % 4096
            raw = [rng.randrange(4096) if beta else 0 for _ in range(k)]
            inv = field.invert(beta) if beta else 0
            want = [field.mul(a, inv) for a in raw]
            src = [beta, *raw]
            if dependent:
                neighbor = rng.randrange(4096)
                src.append(neighbor)
                want[1] = field.mul(raw[1] ^ field.mul(neighbor, want[0]), inv)
                want.append(neighbor)
            inputs.append(src)
            expected.append([beta, *want])
        sim = km.Simulator(batch_size=len(inputs), counting_operations=True, seed=rng.randrange(1 << 62))
        sim.use_same_registers_as(circuit)
        sim.write_across_shots(regs, bit_matrix(inputs))
        sim.do(circuit)
        val += int((sim.read_across_shots(regs) ^ bit_matrix(expected)).any(axis=0).sum())
        phase += int(sim.read_phase_flipped_across_shots().sum())
        scratch += int(sim.read_across_shots(anc).any(axis=0).sum())
        num += sim.operation_statistics().num_toffoli_like
    name = 'dependent' if dependent else 'independent'
    print(f'{name} k={k}: scratch={len(anc)}, static={circuit.operation_statistics().num_toffoli_like}, '
          f'executed={num}/{shots}={num/shots:.8f}, value/phase/scratch errors={val}/{phase}/{scratch}')
    assert (val, phase, scratch) == (0, 0, 0)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('--compare', type=Path, metavar='NORM_DIVISION_PY')
    p.add_argument('--shots', type=int, default=4096)
    args = p.parse_args()
    sys.path.insert(0, str(args.source / 'controller_work/night_c27/arithmetic'))
    import c27_paths  # upstream kernel imports
    variants = [('full reciprocal', DivisionSession, 24)]
    if args.compare:
        variants.append(('public baseline', runpy.run_path(str(args.compare))['DivisionSession'], 18))
    for label, variant, width in variants:
        print(label)
        for words, update in ((2, False), (4, False), (2, True)):
            manual(variant, width, words, update, args.shots)
