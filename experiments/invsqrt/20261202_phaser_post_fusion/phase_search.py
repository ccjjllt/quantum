"""Reachable high-rotation arithmetic and sign searches for Phaser D."""
from itertools import combinations
from rotation_scan import load, solve, echelon
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'20261202_norm_phaser'))
from phaser_d import prefix_patterns, parse, WIRES
from forward import parities


def care():
    lines = load()
    # The prefix helper hashes no files and takes the actual source as input.
    words = sorted(prefix_patterns(lines))
    ones=(1<<len(words))-1
    e,p,r,s,t,j,k = [sum((w>>i&1)<<n for n,w in enumerate(words)) for i in range(7)]
    h=r&(ones^s)
    g=h&(ones^t)
    U=e&(p^j^k)
    V=U^((e^k^g)&(e^p))^p^s
    W=e&(k^V)
    Z=V^W^(p&(e^k^W))
    Y=V^g^s
    Ts=(U^p^j^k,ones^W^p^j^k)
    assert not (Ts[0]&Ts[1])
    return ones,[e,p,r,s,t,j,k],(h,g,U,V,W,Z,Y),Ts


def residualizer(cols):
    table=echelon(cols)
    pivots=sorted(table,reverse=True)
    def red(v):
        for i in pivots:
            if v>>(i-1)&1:
                v^=table[i][0]
        return v
    return red


def count_three():
    one,pins,(_,g,U,V,W,Z,Y),Ts=care()
    cols=[one,*pins,g]
    red=residualizer(cols)
    forms=parities(cols)[::2]
    # Keep canonical first products as affine quotient representatives.
    first={red(a&b) for a,b in combinations(forms[1:],2)}-{0}
    y,z=map(red,(Y,Z))
    want={0,y,z,y^z}
    roots=first&want
    print('degree-two targets',len(roots),'initial products',len(first),flush=True)
    assert not roots
    routes=[]
    # Given the first product f, the other two must span the requested outputs
    # together with f modulo affine inputs. Classify a product by its coset.
    # One control of any product using f may be made free of f by XORing controls.
    # Product (A+f)B = AB + f B, modulo the complete basis.
    # Check membership in a family of small spaces in parallel over all f.
    base_products=[{red(a&b) for b in forms} for a in forms]
    def generators(f):
        for a,cosets in zip(forms,base_products):
            h=red(f&a)
            yield cosets,h
    # Seek second product (f+B)A in one of the six target cosets.
    for f in first:
        ext=want|{x^f for x in want}
        for v in (y,z,y^z):
            # v and v+f represent the same second extension. Once v is reached,
            # the third multiplier can use f, v or f+v in either control.
            if not any(v in cs or v^f in cs or v^h in cs or v^f^h in cs
                       for cs,h in generators(f)):
                continue
            # A and B are affine; either both multipliers depend on independent
            # extensions, or one multiplier has no extension after GL(2) rebasing.
            low={0,f,v,f^v}
            rest=ext-low
            found=False
            for a,cs in zip(forms,base_products):
                if any(x^red(a&H) in cs for x in rest for H in low):
                    found=True
                    break
            if not found:
                for a in forms:
                    # Normalize two independent nonlinear parts to f and v.
                    # Replacing the two controls by a GL(2) basis changes product
                    # only by affine combinations in the current extended space.
                    A=a^f
                    pool={red(A&b) for b in forms}
                    off=red(A&v)
                    if any(x^off in pool for x in rest):
                        found=True
                        break
            if found:
                routes.append((f,v))
    print('three-product general-angle arithmetic paths',len(routes),flush=True)
    return routes


if __name__=='__main__':
    count_three()
