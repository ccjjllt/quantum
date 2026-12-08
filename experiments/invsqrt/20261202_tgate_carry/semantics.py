"""Exact, bit-parallel basis-state semantics for the gate dialect in m565625."""
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "artifacts/20261201_breakthrough/verify_joint_m565625/invsqrt_joint_m565625.kmx"
DIGEST = "17d8a2a2bcdc72aea7484135645f1961844e4bf85e7c10aee3500bfe3a3d8803"
TOFFOLIS = {"CCX", "CSWAP", "CCZ"}


def source_lines():
    raw = SOURCE.read_bytes()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Parent digest mismatch")
    return raw.decode("ascii").splitlines()


def parse(line):
    body, _, guard = line.partition(" if ")
    op, *args = body.split()
    if op in {"REGISTER", "APPEND_TO_REGISTER"}:
        args = []
    elif op == "Z_POW":
        args = [int(args[0][1:]), 4 * Fraction(args[1])]
    else:
        args = [int(a[1:]) for a in args]
    return op, args, int(guard[1:]) if guard else None


def run(lines, inputs, coins, visit=None):
    """One lane per input/transcript. Track exact dyadic rotations separately."""
    n = len(inputs)
    one = (1 << n) - 1
    q = [sum(((x >> j) & 1) << i for i, x in enumerate(inputs)) for j in range(22)] + [0]*14
    bits = defaultdict(int)
    phase = [0]*3
    rotations = []
    stack = [one]
    writes = Counter()
    for pc, line in enumerate(lines):
        op, a, b = parse(line)
        on = stack[-1] & (one if b is None else bits[b])
        if visit:
            visit(pc, op, a, on, q, bits)
        if op == "PUSH_CONDITION":
            stack.append(on)
        elif op == "POP_CONDITION":
            stack.pop()
        elif op == "BIT_INVERT":
            bits[a[0]] ^= on
        elif op == "BIT_STORE0":
            bits[a[0]] &= ~on
        elif op == "X":
            q[a[0]] ^= on
        elif op == "CX":
            q[a[1]] ^= on & q[a[0]]
        elif op == "CCX":
            q[a[2]] ^= on & q[a[0]] & q[a[1]]
        elif op in {"SWAP", "CSWAP"}:
            u,v = a[-2:]
            swap = on & (q[u] ^ q[v])
            if op == "CSWAP":
                swap &= q[a[0]]
            q[u] ^= swap
            q[v] ^= swap
        elif op == "HMR":
            t,h = a
            value = coins(h, writes[h]) & on
            writes[h] += 1
            phase[2] ^= value & q[t]
            q[t] &= ~on
            bits[h] = (bits[h] & ~on) | value
        elif op in {"Z", "CZ", "CCZ", "NEG"}:
            sign = on
            for j in a:
                sign &= q[j]
            phase[2] ^= sign
        elif op == "Z_POW":
            j, angle = a
            mask = on & q[j]
            if angle.denominator != 1:
                rotations.append((angle, mask))
            else:
                for k in range(3):
                    if int(angle) & (1 << k):
                        carry = mask
                        for p in range(k,3):
                            phase[p], carry = phase[p] ^ carry, phase[p] & carry
        elif op not in {"REGISTER", "APPEND_TO_REGISTER"}:
            raise ValueError(line)
    assert stack == [one]
    return q, phase, rotations, dict(bits)


def compare(lines, candidate, aliases=None):
    rng = Random(20261202)
    raw = [1,2,3,3133452] + [2**j + d for j in range(1,22) for d in (-1,0,1)]
    raw += [rng.randint(1,3133452) for _ in range(1024)]
    inputs = raw * 4
    n = len(raw)
    ones = (1 << n) - 1
    def transcript(h, instance):
        r = Random((20261202 << 32) + (h << 8) + instance)
        return (ones << n) | (r.getrandbits(2*n) << (2*n))
    before = run(lines, inputs, transcript)
    aliases = aliases or {}
    after = run(candidate, inputs, lambda h,i: transcript(aliases.get(h,h),i))
    assert before[0] == after[0], "output/scratch wire mismatch"
    assert before[1] == after[1], "mod-8 phase mismatch"
    assert before[2] == after[2], "arbitrary-angle phase predicates changed"
    print(f"Full circuit: {len(inputs)} input/transcript pairs, 36 wires, "
          f"mod-8 phase and {len(before[2])} arbitrary-angle predicates matched.")


def expected_cost(lines):
    """Exact classical guard probabilities via truth tables on each guard's coin support."""
    # A formula consists of a tuple of independent coin IDs and its truth table.
    zero = ((),0)
    one = ((),1)
    def binary(x,y,fn):
        xs,xt = x
        ys,yt = y
        keys = tuple(sorted(set(xs + ys)))
        if xs == ys:
            val = fn(xt,yt)
        else:
            def expand(ids, table):
                for i,k in enumerate(keys):
                    if k not in ids:
                        block = 1 << i
                        mask = (1 << block) - 1
                        new = 0
                        for j in range(0,table.bit_length(),block):
                            v = (table >> j) & mask
                            new |= (v | (v << block)) << (2*j)
                        table = new
                return table
            val = fn(expand(xs,xt),expand(ys,yt))
        if val == 0:
            return zero
        if val == (1 << (1 << len(keys))) - 1:
            return one
        return keys,val
    def mul(x,y):
        if x == zero or y == zero:
            return zero
        if x == one:
            return y
        if y == one:
            return x
        return binary(x,y,int.__and__)
    def inv(x):
        ids,t = x
        return ids,t ^ ((1 << (1 << len(ids))) - 1)
    bits = defaultdict(lambda:zero)
    stack = [one]
    cost = Counter()
    required = set()
    parents = defaultdict(set)
    active = []
    for line in lines:
        op,a,b = parse(line)
        guards = set(active)
        if b is not None:
            guards.add(b)
        if op == "PUSH_CONDITION":
            active.append(b)
        elif op == "POP_CONDITION":
            active.pop()
        elif op in TOFFOLIS or op == "Z_POW":
            required.update(guards)
        elif op in {"HMR", "BIT_INVERT", "BIT_STORE0"}:
            parents[a[1] if op == "HMR" else a[0]].update(guards)
    while True:
        closure = required.union(*(parents[k] for k in required))
        if closure == required:
            break
        required = closure
    for pc,line in enumerate(lines):
        op,a,b = parse(line)
        if op in {"BIT_INVERT","BIT_STORE0","HMR"} and a[1 if op == "HMR" else 0] not in required:
            continue
        on = mul(stack[-1], one if b is None else bits[b])
        if op == "PUSH_CONDITION":
            stack.append(on)
        elif op == "POP_CONDITION":
            stack.pop()
        elif op == "BIT_INVERT":
            bits[a[0]] = binary(bits[a[0]],on,int.__xor__)
        elif op == "BIT_STORE0":
            bits[a[0]] = mul(bits[a[0]],inv(on))
        elif op == "HMR":
            h = a[1]
            bits[h] = binary(mul(bits[h],inv(on)),mul(on,((pc,),2)),int.__xor__)
        elif op in TOFFOLIS or op == "Z_POW":
            key = "CCX" if op in TOFFOLIS else "rotation" if a[1].denominator != 1 else "T" if a[1] % 2 else "Clifford"
            cost[key] += Fraction(on[1].bit_count(),1 << len(on[0]))
    assert stack == [one]
    return cost
