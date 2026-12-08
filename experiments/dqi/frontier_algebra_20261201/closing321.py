"""Measurement-correct GF(2^24) closing with live reciprocal witnesses.

Standalone field-isomorphic gadget. Run with the native Kickmix 0.1 Python.
The interface uses tower coordinates and assumes a unit divisor or zero/zero.
"""
import argparse
import random
import sys
from functools import cache, reduce
from operator import xor
from pathlib import Path

import kickmix as km
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hw31 import euclid, rank64, tower_inverse


def xsum(values):
    return reduce(xor, values, 0)


@cache
def field():
    bases, tabs, coords, _ = tower_inverse.fields()
    delta = next(x for x in range(1, 4096)
                 if xsum(euclid.power(x, 1 << i) for i in range(12)) == 1)
    return bases, tabs, coords, delta


def prod24(a, b):
    m = euclid.mul
    a0, a1, b0, b1 = a & 4095, a >> 12, b & 4095, b >> 12
    z = m(a1, b1)
    return (m(a0, b0) ^ m(field()[3], z)) | ((m(a0, b1) ^ m(a1, b0) ^ z) << 12)


def pow24(a, n):
    ans = 1
    while n:
        if n & 1:
            ans = prod24(ans, a)
        a = prod24(a, a)
        n >>= 1
    return ans


def unpack_basis(columns):
    rows = {}
    for i, v in enumerate(columns):
        u = 1 << i
        while v:
            j = v.bit_length() - 1
            if j not in rows:
                rows[j] = v, u
                break
            r, s = rows[j]
            v, u = v ^ r, u ^ s
        else:
            raise ValueError("basis is singular")

    def unpack(v):
        out = 0
        while v:
            r, s = rows[v.bit_length() - 1]
            v, out = v ^ r, out ^ s
        return out
    return unpack


@cache
def field24_terms():
    bases, _, _, _ = field()
    physical = bases[12] + [v << 12 for v in bases[12]]
    decode = unpack_basis(physical)
    z = next(v for v in range(2, 4096) if euclid.power(v, 3) == 1)
    y = next(v for v in range(2, 4096) if euclid.power(v, 16) == v and euclid.power(v, 4) != v)
    small = tower_inverse.table([1, z, y, euclid.mul(z, y)])
    symbols = {v: i for i, v in enumerate(small)}

    # Find a degree-six basis over GF(16), interpolate the degree-ten product.
    for theta in range(4096, 8192):
        try:
            uc = unpack_basis([prod24(small[1 << k], pow24(theta, j))
                               for j in range(6) for k in range(4)])
        except ValueError:
            continue
        break
    else:
        raise ValueError("GF(16) basis not found")
    coordinates = [uc(v) for v in physical]
    masks = []
    for u in small[:11]:
        images = [symbols[euclid.ev([small[(v >> (4*j)) & 15] for j in range(6)], u)]
                  for v in coordinates]
        for mix in (1, 2, 3):
            for bit in (1, 2, 3):
                form = (bit if mix & 1 else 0) | ((bit << 2) if mix & 2 else 0)
                masks.append(sum(((t & form).bit_count() % 2) << i for i, t in enumerate(images)))
    rows = {}
    for i, a in enumerate(physical):
        for j, b in enumerate(physical[i:], i):
            v = sum((int(bool(h & (1 << i)) and bool(h & (1 << j)))) << k for k, h in enumerate(masks))
            w = decode(prod24(a, b))
            while v:
                k = v.bit_length() - 1
                if k not in rows:
                    rows[k] = v, w
                    break
                r, s = rows[k]
                v, w = v ^ r, w ^ s
            else:
                assert w == 0
    outs = [0] * len(masks)
    for k, (row, w) in sorted(rows.items()):
        outs[k] = w ^ xsum(outs[i] for i in euclid.indices(row ^ (1 << k)))
    assert len(outs) == 99 and all(outs)
    return tuple(zip(masks, outs))


@cache
def terms(n):
    if n == 24:
        return field24_terms()
    if n == 12:
        bases, _, coords, _ = field()
        return [(sum(((h & v).bit_count() % 2) << i for i, v in enumerate(bases[n])), coords[n][c])
                for h, c in euclid.tower_terms()]
    if n == 6:
        return rank64.rank6()
    assert n == 3
    return tower_inverse.rank_terms(3)


def fan(b, center, others):
    for q in others:
        b.cx(center, q)


def product(b, a, d, target=None, mask=None):
    # CNOT-conjugated data pivots avoid allocating parity qubits.
    for h, c in terms(len(a)):
        bits = list(euclid.indices(h))
        qs = list(euclid.indices(c))
        a0, d0 = a[bits[0]], d[bits[0]]
        for i in bits[1:]:
            b.cx(a[i], a0)
            b.cx(d[i], d0)
        if mask is None:
            p = target[qs[0]]
            rest = [target[i] for i in qs[1:]]
            fan(b, p, rest)
            b.ccx(a0, d0, p)
            fan(b, p, rest)
        else:
            for j in qs:
                b.push_condition(mask[j])
                b.cz(a0, d0)
                b.pop_condition()
        for i in reversed(bits[1:]):
            b.cx(d[i], d0)
            b.cx(a[i], a0)


def linear(b, a, columns, target, mask):
    for i, col in enumerate(columns):
        for j in euclid.indices(col):
            if mask is None:
                b.cx(a[i], target[j])
            else:
                b.cz(mask[j], a[i])


def norm(b, a, n, target=None, mask=None):
    bases, _, coords, big_delta = field()
    delta = big_delta if n == 12 else tower_inverse.fields()[3][n]
    sq = [euclid.mul(x, x) for x in bases[n]]
    linear(b, a, [coords[n][v] for v in sq] +
           [coords[n][euclid.mul(delta, v)] for v in sq], target, mask)
    product(b, a[:n], a[n:], target, mask)


def inv8(b, a, target=None, mask=None):
    spec, _ = tower_inverse.norm_stages(3)
    for l, r, v in spec:
        i = l.bit_length() - 1
        if not r:
            linear(b, a[i:i+1], [v], target, mask)
            continue
        j = r.bit_length() - 1
        qs = list(euclid.indices(v))
        if mask is None:
            p = target[qs[0]]
            rest = [target[k] for k in qs[1:]]
            fan(b, p, rest)
            b.ccx(a[i], a[j], p)
            fan(b, p, rest)
        else:
            for k in qs:
                b.push_condition(mask[k])
                b.cz(a[i], a[j])
                b.pop_condition()


def measured(b, a):
    m = b.alloc_bits(len(a))
    b.hmr(a, m)
    b.free(a)
    return m


def closing(b, s, v, entry_mask=None):
    def scaled(target, scalar):
        tmp = b.alloc_qubits(len(target))
        product(b, target, scalar, tmp)
        b.swap(target, tmp)
        return measured(b, tmp)

    def child(value, k):
        t = b.alloc_qubits(k)
        norm(b, value, k, t)
        return t

    def erase(a, pay):
        m = measured(b, a)
        pay(m)
        b.free(m)

    b.cx(s[12:], s[:12])
    outer_mask = scaled(v, s)
    b.cx(s[12:], s[:12])
    N = child(s, 12)
    b.cx(N[6:], N[:6])
    halves = [v[:12], v[12:]]
    half_masks = [scaled(w, N) for w in halves]
    b.cx(N[6:], N[:6])
    C = child(N, 6)
    e = child(C, 3)
    f = b.alloc_qubits(3)
    inv8(b, e, f)
    I = b.alloc_qubits(6)

    def inv64_terms(target=None, mask=None):
        b.cx(C[3:], C[:3])
        for i in (0, 3):
            product(b, C[i:i+3], f,
                    target[i:i+3] if target is not None else None,
                    mask[i:i+3] if mask is not None else None)
        b.cx(C[3:], C[:3])

    inv64_terms(target=I)
    for i in range(0, 24, 6):
        w = v[i:i+6]
        m = scaled(w, I)
        product(b, w, C, mask=m)
        b.free(m)
    erase(I, lambda m: inv64_terms(mask=m))
    erase(f, lambda m: inv8(b, e, mask=m))
    erase(e, lambda m: norm(b, C, 3, mask=m))
    erase(C, lambda m: norm(b, N, 6, mask=m))
    for w, m in zip(halves, half_masks):
        product(b, w, N, mask=m)
        b.free(m)
    erase(N, lambda m: norm(b, s, 12, mask=m))
    if entry_mask is not None:
        b.cz(entry_mask, v)
        b.free(entry_mask)
    product(b, s, v, mask=outer_mask)
    b.free(outer_mask)


def manual(shots=256, include_prefix=False):
    _, tabs, coords, _ = field()
    b = km.CircuitBuilder()
    b.set_max_qubits(84)
    s, v = [b.create_quantum_register(24, n) for n in ('s', 'v')]
    record = None
    if include_prefix:
        tmp = b.alloc_qubits(24)
        product(b, s, v, tmp)
        b.swap(v, tmp)
        record = measured(b, tmp)
    closing(b, s, v, record)
    circ = b.finish_circuit()
    label = "quantum prefix/closing" if include_prefix else "closing"
    print(label, circ.num_qubits, "total qubits,", circ.num_qubits-48, "scratch,",
          circ.operation_statistics().num_toffoli_like, "static Toffolis")
    words = km.array([*s, *v])
    anc = km.array([km.q(i) for i in sorted(set(range(circ.num_qubits)) - {q.id for q in words})])

    def encode(w):
        return coords[12][w & 4095] | (coords[12][w >> 12] << 12)

    def bits(arr):
        return np.array([[(w >> i) & 1 for w in arr] for i in range(48)], dtype=bool)

    rng = random.Random(20261201)
    num = bad_val = bad_phase = bad_anc = 0
    for start in range(0, shots, 64):
        inputs, expected = [], []
        for j in range(min(64, shots-start)):
            sv = rng.randrange(1, 1 << 24)
            vv = rng.randrange(1 << 24)
            if start == 0:
                # Embedded subfield divisors give C = s^4, covering all 64 C.
                sv = tabs[6][j]
                if not sv:
                    vv = 0
            elif j == 0:
                sv = vv = 0
            elif j == 1:
                sv = 1
            elif j == 2:
                sv = tabs[6][rng.randrange(1, 64)]
            inp = vv if include_prefix else prod24(sv, vv)
            inputs.append(encode(sv) | (encode(inp) << 24))
            expected.append(encode(sv) | (encode(vv) << 24))
        sim = km.Simulator(batch_size=len(inputs), counting_operations=True, seed=rng.randrange(1 << 62))
        sim.use_same_registers_as(circ)
        sim.write_across_shots(words, bits(inputs))
        sim.do(circ)
        bad_val += int((sim.read_across_shots(words) ^ bits(expected)).any(axis=0).sum())
        bad_phase += int(sim.read_phase_flipped_across_shots().sum())
        bad_anc += int(sim.read_across_shots(anc).any(axis=0).sum())
        num += sim.operation_statistics().num_toffoli_like
    print(f"{shots} cases: value {bad_val}, phase {bad_phase}, "
          f"scratch {bad_anc} errors; executed Toffolis/shot {num/shots:g}")
    assert (bad_val, bad_phase, bad_anc) == (0, 0, 0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=int, default=256)
    args = parser.parse_args()
    if args.shots < 1:
        parser.error("--shots must be positive")
    manual(args.shots)
    manual(args.shots, include_prefix=True)
