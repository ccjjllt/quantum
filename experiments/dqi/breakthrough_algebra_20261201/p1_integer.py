"""Integer strengthening of the GF(8)/GF(16) shared-word inverse-triple bound."""
from fractions import Fraction
from functools import cache
from itertools import combinations
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared_scalar_rank"))
from small_bounds import weights_and_triples, product
from bounds import lower, ceil_div
from p1_bounds import pencil_lower


def inverse(matrix):
    n = len(matrix)
    a = [[Fraction(v) for v in row]+[Fraction(i == j) for j in range(n)] for i,row in enumerate(matrix)]
    for j in range(n):
        p = next(i for i in range(j,n) if a[i][j])
        a[p],a[j] = a[j],a[p]
        scale = a[j][j]
        a[j] = [x/scale for x in a[j]]
        for i in range(n):
            if i != j:
                scale = a[i][j]
                a[i] = [x-scale*y for x,y in zip(a[i],a[j])]
    return [r[n:] for r in a]


def slacks_certificate(m, mod, ks):
    q = 1 << m
    active, triples = weights_and_triples(m, mod)
    group = {tuple(sorted(product(x,a,m,mod) for a in triples[0][0])) for x in active}
    rows = [[sum(a in active[t] for a in triple)-int(t in common) for t in active]
            for triple,common in triples]
    selected = [row for row,(triple,_) in zip(rows,triples) if triple in group]
    M = inverse(selected)
    width = q*11//8
    assert all(sum(r)==width for r in selected) and all(sum(c)==width for c in zip(*selected))
    # At k+11 and R+24*(q-1)*m/q the same inequalities hold after shifting
    # every h by 24*m/q. Permit all integer h so this transfer needs no sign assumptions.
    assert (24*m)%q==0 and all(sum(row)*(24*m//q)==33*m for row in rows)
    for k in ks:
        R = ceil_div(24*(q-1)*m*k, 11*q)
        s = width*R - (q-1)*3*m*k
        possibilities = integral = surviving = 0
        for positions in combinations(range(s+q-2),q-2):
            bars = (-1,*positions,s+q-2)
            v = [3*m*k+b-a-1 for a,b in zip(bars,bars[1:])]
            # Selected inequalities give v = selected @ h.
            hh = [sum(c*b for c,b in zip(row,v)) for row in M]
            possibilities += 1
            if any(h.denominator!=1 for h in hh):
                continue
            integral += 1
            h = list(map(int,hh))
            assert sum(h)==R
            if all(sum(c*b for c,b in zip(row,h))>=3*m*k for row in rows):
                surviving += 1
        print("m,kmod11,R,slack,patterns,integral,feasible",m,k,R,s,possibilities,integral,surviving)
        assert surviving==0


@cache
def shared(m,k):
    q = 1 << m
    r = lower(m,k)
    if (m==3 and k%11==4) or (m==4 and k%11 in (5,10)):
        r = max(r,1+ceil_div(24*(q-1)*m*k,11*q))
    for e in range(2,m):
        if m%e==0:
            r = max(r,ceil_div((q-1)*(1<<e)*shared(e,m*k//e),q*((1<<e)-1)))
    return r


def pencil(m,n):
    q = 1 << m
    return max(pencil_lower(m,n),ceil_div((q+1)*shared(m,n),q))


if __name__=="__main__":
    slacks_certificate(3,11,(4,))
    slacks_certificate(4,19,(5,10))
    for n in range(16,35):
        print(n,pencil(12,n),5*pencil(2,n)+3*pencil(4,n),
              7*pencil(3,n),5*pencil(4,n),3*pencil(6,n))
