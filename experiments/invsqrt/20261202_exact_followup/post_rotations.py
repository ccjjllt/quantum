"""Fixed-path phase exclusions on the pinned m615625 source, using standard Python."""
from hashlib import sha256
from random import Random

from postphaser import SOURCE, DIGEST, MAX_X, pack_rows, parse
from post_suffix import trace


def basis(columns):
    pivots = {}
    for value in columns:
        while value:
            k = value.bit_length()
            if k not in pivots:
                pivots[k] = value
                break
            value ^= pivots[k]
    return pivots


def reduce(pivots, value):
    for k in sorted(pivots,reverse=True):
        if value >> (k-1) & 1:
            value ^= pivots[k]
    return value


def phaser(ops):
    rng = Random(2797)
    samples = list(range(1,128)) + [rng.randint(1,MAX_X) for _ in range(2048)]
    n = len(samples)
    ones = (1 << n) - 1
    start = pack_rows(samples,range(22)) + [0]*14
    angles = []
    old_t = []
    cuts = []
    for pc,q in trace(ops,start,ones):
        # Affine data operations leave the span of the data planes and
        # the constant intact. Nonlinear updates and resets can change it.
        if pc == 1 or ops[pc-2][0] in ("CCX","CSWAP","HMR"):
            cuts.append(q[:])
        op, args, _ = ops[pc-1]
        if op == "Z_POW":
            target, exponent = args
            if exponent.denominator > 1:
                angles.append(q[target])
            if pc in (11379,11431):
                assert exponent == 7
                old_t.append(q[target])
    assert len(angles) == 33 and len(old_t) == 2
    flags = [sum(1<<i for i,x in enumerate(samples) if (x.bit_length()-1)//2 == e)
             for e in range(11)]
    free = basis(angles + flags + [ones])
    wanted = reduce(free, old_t[0] ^ old_t[1])
    residues = {v:reduce(free,v) for state in cuts for v in state}
    hits = sum(not reduce(basis(residues[v] for v in cut), wanted) for cut in cuts)
    assert wanted and (len(free),len(cuts),hits) == (44,3249,0)
    print("D pair:",n,"physical draws; 33 existing angle predicates with all scale classes, rank",
          len(free),"zero-T impossible, one-T hits across",len(cuts),"cuts:",hits)


def divider(ops):
    samples = list(range(16,32))
    ones = (1 << len(samples)) - 1
    q = pack_rows(samples,range(22)) + [0]*14
    phase = [0,0,0]
    gates = 0
    assert ops[24518] == ("HMR",[24,1408],None)
    for pc,w in trace(ops,q,ones,selected_coin=1408):
        if pc > 25750:
            break
        op, args, _ = ops[pc-1]
        if 24537 < pc <= 25750 and op == "Z_POW":
            target, exponent = args
            k = int(exponent)
            assert k == exponent and ops[pc-2][0] in ("PUSH_CONDITION","Z_POW")
            for j in range(3):
                if k >> j & 1:
                    carry = w[target]
                    for h in range(j,3):
                        phase[h], carry = phase[h]^carry, phase[h]&carry
            gates += 1
    assert gates == 9 and not (phase[0] or phase[1])
    signs = "".join(str((phase[2]>>i)&1) for i in range(len(samples)))
    assert signs == "0001000001001011" and phase[2].bit_count() % 2 == 1
    print("Divider b1408=1, x=16..31 sign bits",signs,
          "fourth finite difference 4 mod 8; late affine raw parity T/S/Z/CZ replacement impossible.")


if __name__ == "__main__":
    raw = SOURCE.read_bytes()
    assert sha256(raw).hexdigest() == DIGEST
    ops = [parse(line) for line in raw.decode("ascii").splitlines()]
    phaser(ops)
    divider(ops)
