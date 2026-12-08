"""Exact q-ary Delsarte bounds from field-line restrictions of a binary pencil.

Each nonzero binary left mask equals Tr_{q/2}(ell), uniquely for a q-linear
form ell. On the line through u the terms with ell(u)=0 disappear. Thus
u -> (ell_1(u),...,ell_R(u)) is a linear [R,2*m/e] code over q=2^e of
distance >= shared(e,m*n/e), for the degree-(1,n-1) pencil over GF(2^m).

The dual certificates use f(x)=(d-x)(t-x)(t+1-x), optionally times (r-x).
We store the exact coefficients of q^deg(f) f in the q-ary Krawtchouk basis.
Delsarte positivity gives |C| <= f(0)/f_0, provided c0>0, all c_j>=0,
and f(x)<=0 on integer distances d..r. A shorter code can be padded with
zero coordinates. Run with Python 3.12. No floating-point optimization.
"""
from functools import cache
from math import comb, prod
from p1_integer import shared, pencil
from bounds import ceil_div


def krawtchouk_coeffs(roots, q, r):
    c = [1]
    for t in roots:
        new = [0]*(len(c)+1)
        for j,v in enumerate(c):
            new[j] += (q*t-(q-1)*r+(q-2)*j)*v
            new[j+1] += (j+1)*v
            if j:
                new[j-1] += (q-1)*(r-j+1)*v
        c = new
    return c


def find_certificate(q,k,r,d):
    for t in range(d,r):
        for roots in ((d,t,t+1),(d,t,t+1,r)):
            c = krawtchouk_coeffs(roots,q,r)
            if min(c)<0 or c[0]<=0:
                continue
            f0 = prod(roots)*q**len(roots)
            if f0 >= q**k*c[0]:
                continue
            assert f0==sum(v*comb(r,j)*(q-1)**j for j,v in enumerate(c))
            assert all(prod(a-x for a in roots)<=0 for x in range(d,r+1))
            return list(roots),c,f0//c[0]
    return None


@cache
def code_bound(q,k,d):
    r = sum(ceil_div(d,q**j) for j in range(k))
    last = None
    while cert:=find_certificate(q,k,r,d):
        last = cert
        r += 1
    return r,last


def new_pencil(m,n):
    lower = pencil(m,n)
    witnesses = []
    for e in range(2,m+1):
        if m%e:
            continue
        q = 1<<e
        d = shared(e,m*n//e)
        result,cert = code_bound(q,2*m//e,d)
        lower = max(lower,result)
        witnesses.append((result,q,d,cert))
    return lower,max(witnesses,key=lambda row:row[0])


if __name__=="__main__":
    for n in range(16,35):
        new,wit = new_pencil(12,n)
        q,d,cert = wit[1:]
        print("n,full lower,q,d,roots/code upper",n,new,q,d,
              (cert[0],cert[-1]) if cert else None)
    for n in (16,26,34):
        x = {m:new_pencil(m,n)[0] for m in (2,3,4,6,12)}
        print("n,full,coefficient tower bounds",n,x[12],5*x[2]+3*x[4],7*x[3],5*x[4],3*x[6])
