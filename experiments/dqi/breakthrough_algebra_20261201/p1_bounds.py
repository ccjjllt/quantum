"""Bounds and finite Fourier/overlap-add searches for degree-(1,n-1) multiplication.

A rank-r separated binary algorithm contributes one left parity per term.
Restriction to every K-line of K^2 gives unchanged-scalar multiplication on
n words followed by an injective map. The kernels of nonzero binary linear
forms on K^2 each contain one of the q+1 K-lines. Sum the rank inequalities.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared_scalar_rank"))
from bounds import lower, ceil_div, verify_inverse_triple


def pencil_lower(m, n):
    q = 1 << m
    shared = lower(m, n)
    griesmer = sum(ceil_div(m*n, 1 << i) for i in range(2*m))
    return max(griesmer, ceil_div((q+1)*shared, q))


def contiguous_fourier(m):
    # p(t)=Tr(a0*z^(ft)+a1*z^((f+k)t)), v(t)=sum b_j*z^(jkt).
    # Desired n+1 coefficients have exponents f+jk; every h>0 coefficient
    # must avoid the desired set. Inspect all strides up to automorphisms of
    # Z/N (they allow replacing k by gcd(k,N)). Only occupied frequencies
    # need samples, by a Vandermonde inverse on the first |support| times.
    N = (1 << m) - 1
    records = {}
    for k in range(1, N):
        if N % k:
            continue
        for f in range(N):
            shifts = {(c << h) % N for c in (f, f+k) for h in range(1,m)}
            wanted, unwanted = set(), set()
            for n in range(1, 35):
                wanted.update(((f+(n-1)*k)%N, (f+n*k)%N))
                unwanted.update((v+(n-1)*k)%N for v in shifts)
                if len(wanted) < n+1 or wanted & unwanted:
                    break
                new = (m*len(wanted | unwanted), f, k)
                if n not in records or new < records[n]:
                    records[n] = new
    return records


def direct_blocks(n):
    # Bound all positive block partitions by their number of blocks.
    # j-th evaluation type occurs on exactly k=#blocks with length+1>j
    # lanes; the shared-rank generator saves 9*floor(k/7). Arbitrary point
    # assignment cannot justify an improvement even under the looser bound
    # that every seven evaluation slots save 9, when >=7 blocks are used.
    for blocks in range(2, n+1):
        slots = n + blocks
        discount = (9 * (slots//7)) if blocks >= 7 else 0
        assert 42*slots-discount >= 42*(n+1)
    return 42*(n+1)


def main():
    for m, modulus in ((3,0xb),(4,0x13),(6,0x43),(12,0x1053)):
        verify_inverse_triple(m,modulus)
    table = []
    for n in range(16,35):
        x = {m:pencil_lower(m,n) for m in (2,3,4,6,12)}
        ref = direct_blocks(n)
        row = [n, ref, x[12], 5*x[2]+3*x[4], 7*x[3], 5*x[4], 3*x[6]]
        assert min(row[3:5]) >= ref
        table.append(row)
    print("n=d+1 | baseline | full LB | 5 GF4+3 GF16 LB | 7 GF8 LB | 5 GF16 LB | 3 GF64 LB")
    for row in table:
        print(*row)
    for m in (4,6,12):
        result = contiguous_fourier(m)
        print("contiguous trace Fourier", m, "max feasible n capped at 34", max(result, default=0),
              "(cost,f,k) at n=16,26,34", [result.get(n) for n in (16,26,34)])


if __name__ == "__main__":
    main()
