"""Compile the compressed inverse-normalizer decoder on the pinned m615625."""
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import argparse
import gc
import re
import sys

from tail_compressed import SOURCE, PIN, edits, verify as verify_tail

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'experiments/invsqrt/20261202_tgate_carry'))
import inverse_reachability
from semantics import expected_cost

FLAG = [32, 33, 28, 26, 29, 25, 31, 27, 22, 24]
ONE = 2047
BITS = [sum((e >> j & 1) << e for e in range(11)) for j in range(4)]
F = [2048 - (1 << j) for j in range(1, 11)]
PCS = [33870, 34477]
H = 0x3c0
# Physical ordering of the parent swaps. Bit e of each mask enables the swap.
M4 = [0x666, 0x4cc, 0x2aa, 0x2aa]
M3 = [0x324, 0x5b6, 0x692]
M5 = [0x318, 0x252, 0x3de, 0x294, 0xc6, 0x18c, 0x14a]


def representations(data):
    rep = {0: 0}
    for i, x in enumerate(data):
        rep.update({k ^ x: v | (1 << i) for k, v in list(rep.items()) if (k ^ x) not in rep})
    return rep


def toggle(function, target, registers, values):
    mask = representations([ONE, *values])[function]
    result = [f'X q{target}'] if mask & 1 else []
    return result + [f'CX q{w} q{target}' for i, w in enumerate(registers, 1) if mask >> i & 1]


def encode(live_regs, values, dest):
    # Complete the desired change of basis to a reversible ten-wire matrix.
    # The two coordinate systems have the same constant-inclusive function span.
    live = values.copy()
    wires = live_regs.copy()
    ops = []
    frozen = []
    for t, y in dest:
        if not y:
            continue
        use = representations([ONE, *live])[y]
        pivot = next(w for i, w in enumerate(wires, 1) if use >> i & 1 and w not in frozen)
        # Place that pivot at the requested physical location.
        p, k = wires.index(pivot), wires.index(t)
        if p != k:
            ops.append(f'SWAP q{pivot} q{t}')
            live[p], live[k] = live[k], live[p]
        others = [v for i, v in enumerate(live) if i != k]
        other_w = [w for i, w in enumerate(wires) if i != k]
        ops += toggle(y ^ live[k], t, other_w, others)
        live[k] = y
        frozen.append(t)
    assert all(live[wires.index(t)] == y for t, y in dest)
    return ops


def decoder(lines):
    regs = FLAG[:4]
    values = BITS.copy()
    out = []
    for t in FLAG[4:9]:
        rep = representations([ONE, *values])
        # Take one product in the selected hyperplane but outside the current span.
        a, b = next((a, b) for a, b in combinations(sorted(rep), 2)
                    if a & b not in rep and ((a & b & H).bit_count() % 2 == 0))
        left, right = toggle(a, 23, regs, values), toggle(b, 34, regs, values)
        out += left + right + [f'CCX q23 q34 q{t}'] + right[::-1] + left[::-1]
        regs = regs + [t]
        values.append(a & b)
    assert len(representations([ONE, *values])) == 1024
    selector = lambda m: toggle(m, 23, regs, values)
    s = selector(F[0])
    out += s + lines[33886:33908] + s[::-1]
    masks = iter([m for m in M4 for _ in range(2)] + 2*M3 + 2*M5)
    for line in lines[33918:34446]:
        if line.startswith('CSWAP'):
            setup = selector(next(masks))
            out += setup + [line] + setup[::-1]
        elif line.split()[-1] != 'q23':
            out.append(line)
        else:
            assert line.startswith(('CX ', 'X '))
    assert next(masks, None) is None
    goal = F.copy()
    goal[6] ^= goal[8]
    goal[8] = 0
    out += encode(FLAG, values + [0], list(zip(FLAG, goal)))
    return out


def candidate_bytes(raw):
    assert sha256(raw).hexdigest() == PIN
    lines = raw.decode('ascii').splitlines()
    tail = edits(lines)
    patched = lines[:33870] + decoder(lines) + [s for i in range(34477,len(lines))
                                               for s in tail.get(i, [lines[i]])]
    return ('\n'.join(patched) + '\n').encode('ascii')


def basis_inputs(n):
    size = 1 << n
    one = (1 << size)-1
    return one, [(one // (1 + (1 << (1 << i)))) << (1 << i) for i in range(n)]


def block(lines, initial, one):
    # All classical operands in this block are linear phase guards. Keep each
    # HMR sign coefficient as its own bit plane, including its measurement tap.
    from collections import defaultdict
    q = initial[:]
    phases = defaultdict(int)
    for line in lines:
        op, *w = line.split()
        if 'if' in w:
            assert op == 'CZ'
            phases[w[-1]] ^= q[int(w[0][1:])] & q[int(w[1][1:])]
            continue
        if op == 'HMR':
            t = int(w[0][1:])
            phases[w[1]] ^= q[t]
            q[t] = 0
            continue
        v = [int(a[1:]) for a in w]
        if op == 'X': q[v[0]] ^= one
        elif op == 'CX': q[v[1]] ^= q[v[0]]
        elif op == 'CCX': q[v[2]] ^= q[v[0]] & q[v[1]]
        elif op == 'SWAP': q[v[1]], q[v[0]] = q[v[0]], q[v[1]]
        elif op == 'CSWAP':
            t, a, b = v
            d = q[t] & (q[a] ^ q[b])
            q[a] ^= d
            q[b] ^= d
        else: raise ValueError(line)
    return q, phases


def check_classes(lines, new):
    # Affine in all payload bits at fixed exponent: the selector-only products
    # precede the F1 times data gate. All subsequent Fredkin controls are fixed.
    # Check all 22 basis columns and zero simultaneously, including classical
    # phase coefficients; the two HMR corrections only multiply class and data.
    words = [0] + [1<<i for i in range(22)]
    one = (1 << len(words))-1
    for e in range(11):
        q = [sum((w>>j&1)<<i for i,w in enumerate(words)) for j in range(22)] + [0]*14
        for j,w in enumerate(FLAG[:4]):
            q[w] = one if e>>j&1 else 0
        old, phase = block(lines[33870:34477], q, one)
        alt, phase2 = block(new, q, one)
        assert set(phase) == set(phase2) == {'b2113','b2114'} and phase == phase2
        old[31] ^= old[22]
        old[22] = 0
        assert old == alt
    print('All 11 exponent classes and all 22 independent payload columns plus zero matched.')


def check_physical(lines):
    # A reduced decision diagram ranges over every guarded HMR outcome during
    # prefix replay. A bit plane in each leaf ranges over 4096 physical inputs.
    prefix = inverse_reachability.parse(lines[:33870])
    one, low = basis_inputs(12)
    stop = 3133452
    for start in range(0, stop+1, 4096):
        raw = low + [one if start>>j&1 else 0 for j in range(12,22)]
        q = inverse_reachability.state(prefix, raw, one)
        mask = (1 << min(4096, stop-start+1))-1
        if start == 0: mask ^= 1
        assert all(q[w] & mask == 0 for w in range(22,36) if w not in FLAG[:4])
        out, _ = block(lines[33870:34477], q, one)
        assert all((a^b)&mask == 0 for a,b in zip(out[:22], raw))
        for j,w in enumerate(FLAG,1):
            # F_j=[x < 4**(11-j)] for all positive legal inputs.
            length = max(0,min(4096,(1 << (22-2*j))-start))
            assert (out[w] ^ ((1<<length)-1)) & mask == 0
        assert not (out[35] & mask)
        # The class bits must also have their specified exponent encoding.
        for j,w in enumerate(FLAG[:4]):
            ex = 0
            for e,flag in enumerate(FLAG,1):
                if ((e^(e-1)) >> j)&1: ex ^= out[flag]
            assert not ((ex ^ q[w]) & mask)
        if start % (4096*12) == 0: gc.collect()
    print(f'Prefix replay and tail preconditions verified for all {stop:,} inputs and all HMR tapes.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--physical', action='store_true', help='Replay all legal inputs through the prefix.')
    parser.add_argument('--emit', type=Path, help='Write a separate candidate under this worktree\'s artifacts directory.')
    args = parser.parse_args()
    raw = SOURCE.read_bytes()
    data = candidate_bytes(raw)
    lines = raw.decode('ascii').splitlines()
    check_classes(lines, decoder(lines))
    verify_tail(lines)
    alt = data.decode('ascii').splitlines()
    old_cost, new_cost = expected_cost(lines), expected_cost(alt)
    print('Expected changes:', {k:new_cost[k]-old_cost[k] for k in old_cost})
    assert max(map(int,re.findall(r'\bq(\d+)\b',data.decode())))==35
    if args.physical: check_physical(lines)
    print('Candidate SHA-256', sha256(data).hexdigest())
    if args.emit:
        out = args.emit.resolve()
        if not out.is_relative_to((ROOT/'artifacts').resolve()) or out == SOURCE.resolve():
            raise ValueError('Choose a new output file inside this worktree\'s artifacts/.')
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open('xb') as f: f.write(data)
    assert sha256(SOURCE.read_bytes()).hexdigest()==PIN


if __name__ == '__main__':
    main()
