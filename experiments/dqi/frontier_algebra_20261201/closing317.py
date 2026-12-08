"""Source-preserving reciprocal closing in the upstream Syed v12 polynomial basis.

Usage: python closing317.py /path/to/dqi_source/src [--shots 4096].
Upstream kernels are from Syed Asad Ali's Apache-2.0 DQI source, dqi_source_zip
SHA-256 49e2b331d4008afb724985caf1038765b7a910f08838b590bf6e8fb692772763.
"""
import argparse
import hashlib
import runpy
from unittest.mock import patch
from pathlib import Path
import random
import sys

import kickmix as km
import numpy as np


def closing_many(A, compact_inverse, phase_inverse, b, s, targets):
    """Close independent unit products with a shared, stable source and field chart."""
    targets = list(targets)
    assert targets and len(s) == 24
    delta = targets[0][1].delta
    wires = set(s)
    masks = set()
    for v, record in targets:
        assert len(v) == 24 and len(set(v)) == 24 and wires.isdisjoint(v)
        assert id(b) == record.builder_id and not record.guarded and not record.closed
        assert record.delta == delta and masks.isdisjoint(record.old_target_mask)
        wires.update(v)
        masks.update(record.old_target_mask)

    outer_masks = []
    for v, record in targets:
        t = b.alloc_qubits(24)
        b.cx(s[12:], s[:12])
        A.product(b, s, v, t, delta, record.tensor)
        b.cx(s[12:], s[:12])
        b.swap(t, v)
        outer = b.alloc_bits(24)
        b.hmr(t, outer)
        b.free(t)
        outer_masks.append(outer)

    norm = A.init_norm(b, s[:12], s[12:], delta)
    inverse = compact_inverse(b, norm)
    for v, _ in targets:
        for w in (v[:12], v[12:]):
            t = b.alloc_qubits(12)
            A.xor_product(b, w, inverse, t)
            b.swap(t, w)
            m = b.alloc_bits(12)
            b.hmr(t, m)
            b.free(t)
            A.phase_product(b, w, norm, m, A.kernel(12))
            b.free(m)
    m = b.alloc_bits(12)
    b.hmr(inverse, m)
    b.free(inverse)
    phase_inverse(b, norm, m)
    b.free(m)
    A.erase_norm(b, s[:12], s[12:], norm, delta)
    b.free(norm)
    for (v, record), outer in zip(targets, outer_masks, strict=True):
        b.cz(record.old_target_mask, v)
        b.free(record.old_target_mask)
        A.phase_product(b, s, v, outer, record.tensor)
        b.free(outer)
        record.closed = True


def closing(A, compact_inverse, phase_inverse, b, s, v, record):
    closing_many(A, compact_inverse, phase_inverse, b, s, [(v, record)])


def manual(A, reciprocal, phase, shots, prefix, emitter=None, target_count=1):
    b = km.CircuitBuilder()
    b.set_max_qubits(24 * (1 + target_count) + 36)
    s = b.create_quantum_register(24, "s")
    words = [b.create_quantum_register(24, f"v{i}") for i in range(target_count)]
    targets = []
    for v in words:
        if prefix:
            rec = A.emit_prefix(b, s, v)
        else:
            entry = b.alloc_bits(24)
            b.bit_store(entry, False)
            rec = A.make_record(b, entry)
        targets.append((v, rec))
    if emitter is None:
        closing_many(A, reciprocal, phase, b, s, targets)
    else:
        assert len(targets) == 1
        emitter(A, reciprocal, phase, b, s, *targets[0])
    circ = b.finish_circuit()
    regs = km.array([*s, *(q for w in words for q in w)])
    data_ids = {q.id for q in regs}
    anc = km.array([km.q(i) for i in range(circ.num_qubits) if i not in data_ids])
    rng = random.Random(20261201)
    val = phase_errors = scratch = num = 0

    def bit_matrix(rows):
        # Keep words separate so a multi-target case can exceed 64 bits.
        a = np.asarray(rows, dtype=np.uint32).T
        return ((a[:, None, :] >> np.arange(24)[None, :, None]) & 1).reshape(len(regs), -1).astype(bool)

    for start in range(0, shots, 64):
        inputs, expected = [], []
        for j in range(min(shots-start, 64)):
            sv = rng.randrange(1, 1 << 24)
            numerators = [rng.randrange(1 << 24) for _ in words]
            if start == 0 and j <= 24:
                sv = 1 << (j-1) if j else 0
                if not sv:
                    numerators = [0] * target_count
            source_values = numerators if prefix else [A.mul24(sv, w) for w in numerators]
            inputs.append([sv, *source_values])
            expected.append([sv, *numerators])
        sim = km.Simulator(batch_size=len(inputs), counting_operations=True, seed=rng.randrange(1 << 62))
        sim.use_same_registers_as(circ)
        sim.write_across_shots(regs, bit_matrix(inputs))
        sim.do(circ)
        val += int((sim.read_across_shots(regs) ^ bit_matrix(expected)).any(axis=0).sum())
        phase_errors += int(sim.read_phase_flipped_across_shots().sum())
        scratch += int(sim.read_across_shots(anc).any(axis=0).sum())
        num += sim.operation_statistics().num_toffoli_like
    print(f"{'prefix/closing' if prefix else 'closing'} ({target_count} targets): {circ.num_qubits} Q, "
          f"{len(anc)} scratch, {circ.operation_statistics().num_toffoli_like} static, "
          f"{num}/{shots} = {num/shots:.9f} executed; value/phase/scratch errors {val}/{phase_errors}/{scratch}")
    assert (val, phase_errors, scratch) == (0, 0, 0)


def compare_baseline(A, npclose_path, src, shots):
    sys.path.insert(0, str(src / 'controller_work/after_c5/arithmetic_t'))
    import nested_norm_inverse
    import scalar_inverse_phase
    import tower_inverse
    emit = runpy.run_path(str(npclose_path))['emit_closing']
    for path in (npclose_path, *(Path(mod.__file__) for mod in (A, nested_norm_inverse, scalar_inverse_phase))):
        print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())
    print("quadratic delta", A.DEFAULT_DELTA)

    def baseline(a, _, __, b, s, v, rec):
        emit(a, b, s, v, rec)

    def retain(a, _, __, b, s, v, rec):
        original = tower_inverse.init_norm
        held = []
        calls = []
        def hold_c(builder, left, right, delta):
            if len(left) != 6:
                return original(builder, left, right, delta)
            calls.append((tuple(left), tuple(right), delta))
            if len(calls) == 1:
                c = original(builder, left, right, delta)
                held.append(builder.alloc_qubits(6))
                builder.cx(c, held[0])
                return c
            assert len(calls) == 2 and calls[0] == calls[1]
            return held.pop()
        # _body imports its norm initializer locally. Inverse kernels already
        # imported above keep their own original bound symbols.
        with patch.object(tower_inverse, 'init_norm', hold_c):
            emit(a, b, s, v, rec)
        assert len(calls) == 2 and not held

    for emitter in (baseline, retain):
        print(emitter.__name__)
        for prefix in (False, True):
            manual(A, None, None, shots, prefix, emitter)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--shots', type=int, default=4096)
    parser.add_argument('--targets', type=int, default=1, help='number of independent GF24 quotients sharing one source')
    parser.add_argument('--compare', type=Path, metavar='NPCLOSE_PY',
                        help='also compile and measure the supplied baseline and its retained-C variant')
    args = parser.parse_args()
    if args.targets < 1 or args.shots < 1:
        parser.error('--targets and --shots must be positive')
    sys.path.insert(0, str(args.source / 'controller_work/night_c27/arithmetic'))
    import gf24_arithmetic as arithmetic
    from compact_inverse22 import compact_inverse_twelve
    from phase_inverse12 import phase_inverse_twelve_polynomial
    for include_prefix in (False, True):
        manual(arithmetic, compact_inverse_twelve, phase_inverse_twelve_polynomial, args.shots, include_prefix, target_count=args.targets)
    if args.compare:
        compare_baseline(arithmetic, args.compare, args.source, args.shots)
