"""Exact phase prepayments for the rank-eight exponent encoding, on m615625.

n_j is the normalized input wire immediately before physical line 33887.
x_j is raw output wire j at the cut immediately before physical line 34478.
The phase tap specifications also apply to another shift with these interfaces.
"""
from hashlib import sha256

from postphaser import SOURCE, DIGEST, MAX_X, initial_column, parse
from post_suffix import trace


def payments(n, x, f1, c2, c3, ones):
    """C2=F2 xor F10 and C3=F3 xor F9. Return F10*x0, F10*x1, F9*x3."""
    def pay_f10(i):
        return n[i] ^ (f1 & n[i+2]) ^ ((ones ^ c2) & x[i])
    f9_x3 = ((ones ^ c3) & x[3]) ^ ((ones ^ f1) & n[3]) ^ ((f1 ^ c2) & n[5]) ^ ((c2 ^ c3) & n[7])
    return pay_f10(0), pay_f10(1), f9_x3


def rank7_payments(n, x, flags):
    a = flags[2] ^ flags[6] ^ flags[10]
    b = flags[3] ^ flags[6] ^ flags[9]
    c = flags[5] ^ flags[6] ^ flags[7]
    def pay_f10(j):
        return ((a & (n[j+4]^x[j])) ^ (b & n[j+6]) ^
                (flags[4] & n[j+8]) ^ (c & n[j+10]))
    p0,p1 = pay_f10(0),pay_f10(1)
    return p0, p1, p1 ^ (flags[8] & (n[17]^n[19]^x[1]^x[3]))


def main():
    raw = SOURCE.read_bytes()
    assert sha256(raw).hexdigest() == DIGEST
    ops = [parse(line) for line in raw.decode("ascii").splitlines()]
    ones = (1 << (MAX_X+1)) - 1
    valid = ones ^ 1
    initial = [initial_column(j,ones) for j in range(22)] + [0]*14
    q = initial[:]
    normalized = None
    for pc, values in trace(ops,q,ones):
        if pc == 33887:
            normalized = values[:]
        elif pc == 34478:
            break
    assert normalized is not None and all(not ((a ^ b) & valid) for a,b in zip(q[:22],initial[:22]))
    flags = [ones] + [q[k] for k in (32,33,28,26,29,25,31,27,22,24)]
    for j in range(1,11):
        top_zero = (1 << (1 << (22-2*j))) - 1
        assert ((top_zero ^ flags[j]) & valid) == 0
    # For the claimed domain n_0..n_19 are x left-shifted by 2e. Verify the
    # physical interface used by the topology-independent algebra on all x.
    for e in range(11):
        cls = (flags[e] ^ (flags[e+1] if e < 10 else 0)) & valid
        for j in range(20):
            want = initial[j-2*e] if j >= 2*e else 0
            assert not ((normalized[j] ^ want) & cls)
    expected = (flags[10]&q[0], flags[10]&q[1], flags[9]&q[3])
    got = payments(normalized,q,flags[1],flags[2]^flags[10],flags[3]^flags[9],ones)
    assert all(not (valid & (a^b)) for a,b in zip(expected,got))
    print("F10*x0, F10*x1, F9*x3 on all",MAX_X,"legal inputs; support sizes",
          [((v & valid).bit_count()) for v in got],"mismatches 0, 0, 0")
    rank7 = rank7_payments(normalized,q,flags)
    masks = (1084,1592,1952,2032,1792)
    assert all(not (m&h).bit_count()%2 for m in masks for h in (0x50a,0x30c,0xaa,0x5a))
    assert all(not (valid & (a^b)) for a,b in zip(expected,rank7))
    print("Rank-seven class masks",masks,"also match on all",MAX_X,"legal inputs.")
    assert not ((flags[10] & q[3]) & valid)


if __name__ == "__main__":
    main()
