"""Compute exact-integer lower bounds and certified upper counts by batch size."""
from functools import cache
from small_bounds import weights_and_triples, count, product


def ceil_div(a, b):
    return (a+b-1)//b


@cache
def lower(m, k):
    n = m*k
    q = 1 << m
    lb = sum(ceil_div(n, 1 << i) for i in range(m))
    if m >= 3:
        lb = max(lb, ceil_div(24*(q-1)*n, 11*q))
    exact_checks = {3:{1:6,2:12,3:18,4:24},4:{1:9,2:17,3:25},6:{1:15},
                    12:{1:34,2:58}}
    lb = max(lb, exact_checks.get(m,{}).get(k,0))
    for e in range(2,m):
        if m % e == 0:
            # K-lines over the subfield partition all scalars except zero.
            small = 1 << e
            lb = max(lb, ceil_div((q-1)*small*lower(e,n//e), q*(small-1)))
    return lb


def verify_inverse_triple(m, modulus):
    q = 1 << m
    def mul(a,b):
        return product(a,b,m,modulus)
    b = next(v for v in range(2,q) if mul(v,v)^v^1)
    c = next(v for v in range(1,q) if mul(v,1^b)==b)
    assert c not in (0,1,b,1^b) and mul(b,c)^c^b == 0
    # Track one representative covector through the multiplicative orbit.
    # Transitivity on nonzero dual covectors makes this count independent of it.
    assert sum(all(mul(t,x)&1 for x in (1,b,c)) for t in range(1,q)) == q//8


def verify_small_products():
    from single_product import euclid
    from hw31 import rank64, tower_inverse
    bases, _, coords, _ = tower_inverse.fields()
    for m, ks, pairs in [(3,(2,3,4),tower_inverse.rank_terms(3)),(6,(2,),rank64.rank6())]:
        for k in ks:
            terms = [(a,a << (m*j),g << (m*j)) for j in range(k) for a,g in pairs]
            checks = 0
            for i in range(m):
                for j in range(m*k):
                    image = 0
                    for a,b,g in terms:
                        if a & (1<<i) and b & (1<<j):
                            image ^= g
                    product = euclid.mul(bases[m][i],bases[m][j%m])
                    assert image == coords[m][product] << (m*(j//m))
                    checks += 1
            print(f"m={m} k={k} terms={len(terms)} ordered_basis_pairs={checks}")


if __name__ == "__main__":
    verify_small_products()
    for m, modulus in ((3,0xb),(4,0x13),(6,0x43),(12,0x1053)):
        verify_inverse_triple(m,modulus)
    assert count(4,1,8,*weights_and_triples(4,0x13))[-1] == 0
    assert lower(6,2)==27
    print("k   GF4096 lower   construction   42k   saving")
    for k in range(1,36):
        ub = 42*k-9*(k//7)
        print(k,lower(12,k),ub,42*k,42*k-ub)
