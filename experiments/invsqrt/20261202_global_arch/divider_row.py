"""Generate one reversible full-feed non-restoring divider row; stdlib only.

Input q0..q(b-1) is v; d=2^(b+1)+2v+1. Consecutive next wires
are the w=b+3 signed remainder, one feed bit, one clean work bit.
Output on those same wires is v, r' mod 2^w, sign(r), zero.
No phase, measurement or borrowed spectator. --emit prints a KMX fragment.
"""
import argparse


def row(b):
    w = b + 3
    rem = list(range(b, b + w))
    feed = b + w
    spare = feed + 1
    gates = []
    def g(op, *wires):
        gates.append((op, wires))
    # Replace old sign by the feed in the left-shifted register, and
    # put old sign in the vacated feed lane. This is a permutation.
    for wire in rem:
        g("SWAP", feed, wire)
    # A positive old remainder subtracts d; sigma is the subtraction bit.
    g("X", feed)
    for j in range(b):
        g("CX", feed, j)
    g("CX", feed, spare)
    g("X", spare)
    # Both +d and -d are odd. The carry from low-bit addition is old rem[0].
    # Effective operand bits 1..b+2 are v XOR sigma, 1 XOR sigma, sigma.
    carry = rem[0]
    triplets = []
    for a, z in zip([*range(b), spare], rem[1:-1]):
        triplets.append((a, z, carry))
        g("CX", a, z)
        g("CX", a, carry)
        g("CCX", carry, z, a)
        carry = a
    g("CX", feed, rem[-1])
    g("CX", carry, rem[-1])
    for a, z, c in reversed(triplets):
        g("CCX", c, z, a)
        g("CX", a, c)
        g("CX", c, z)
    g("X", spare)
    g("CX", feed, spare)
    for j in range(b):
        g("CX", feed, j)
    g("X", feed)
    g("X", rem[0])
    return gates


def apply(gates, state):
    for gate, addr in gates:
        if gate == "SWAP":
            a, b = addr
            if ((state >> a) ^ (state >> b)) & 1:
                state ^= (1 << a) | (1 << b)
        elif all(state >> c & 1 for c in addr[:-1]):
            state ^= 1 << addr[-1]
    return state


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--b", type=int, choices=(6, 7, 8), default=6)
    ap.add_argument("--emit", choices=("forward","inverse"))
    a = ap.parse_args()
    b = a.b
    w = b + 3
    gates = row(b)
    if a.emit:
        for op, qs in (gates if a.emit == "forward" else reversed(gates)):
            print(op, *("q"+str(q) for q in qs))
        return
    assert sum(op == "CCX" for op, _ in gates) == 2 * (b + 1)
    for v, r, f in [(0,0,0), (0,1,1), (1,-1,1), (5,33,0), (35,-57,1),
                    (11,2**(w-1)-1,1), (2**b-1,-2**(w-1),0)]:
        mask = (1 << w) - 1
        d = (1 << (b+1)) + 2*v + 1
        state = v | ((r & mask) << b) | (f << (w+b))
        expected = ((2*r + (1 if r < 0 else -1)*d + f) & mask)
        out = apply(gates, state)
        assert out == v | (expected << b) | (int(r < 0) << (w+b))
        assert apply(reversed(gates), out) == state
    print(f"b={b}, Q={2*b+5}, CCX={2*(b+1)} per direction, T=0, rotations=0; 7 fixed witnesses")


if __name__ == "__main__":
    main()
