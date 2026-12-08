"""Restricted InvNorm swap words on all 65 basis columns.

Compute an allowed word list independently for each exponent and component.
High exponents need the right action only on their legal columns. Class-word
parity constraints are solved by Gaussian elimination on class indices,
choosing large option sets as pivots before enumerating the free classes.
"""
from functools import reduce,lru_cache
from itertools import combinations,product
from operator import xor
from collections import Counter
import shift_selector as sel
def span(b):
    S=[0]
    for z in b:S.extend([a^z for a in S])
    return S
def canon(vals):
    p=[]
    for v in sorted(vals,reverse=True):
        for x in p:v=min(v,v^x)
        if v:p=sorted([min(x,x^v) for x in p]+[v],reverse=True)
    return tuple(p)
def hypers(k):
    orth=sel.orth
    S={()}
    for j in range(k):
        S={canon((*b,v)) for b in S for v in orth[1:] if v not in span(b)}
    return sorted(S)
@lru_cache(None)
def decision(h,sizes):
    data=list(h);indices=[]
    for i in sorted(range(11),key=lambda i:-sizes[i]):
        k=len(indices)
        at=next((a for a in range(k,len(h)) if (data[a]>>i)&1),None)
        if at is None:continue
        data[at],data[k]=data[k],data[at];pivot=data[k]
        for a in range(len(h)):
            if a!=k and ((data[a]>>i)&1):data[a]^=pivot
        indices.append(i)
    free=[i for i in range(11) if all(i!=j for j in indices) and any(z>>i&1 for z in data)]
    return indices,free,tuple((v^(1<<i)) for v,i in zip(data,indices))
def fit(P,h):
    sizes=tuple(map(len,P))
    ids,free,forms=decision(h,sizes)
    opts=[P[j] for j in free];sets=[set(P[j]) for j in ids]
    for vals in product(*opts):
        ws=[v[0] for v in P]
        for j,v in zip(free,vals):ws[j]=v
        for j,f,S in zip(ids,forms,sets):
            w=0
            while f:
                w^=ws[(f&-f).bit_length()-1];f&=f-1
            if w not in S:break
            ws[j]=w
        else:return tuple(ws)
    return None
def pbyword(es,n):
    states=[tuple(range(n))]
    for a,b in es:states+= [tuple(st[b] if j==a else st[a] if j==b else st[j] for j in range(n)) for st in states]
    return states
def units(n):
    return [g for g in range(1,1<<n) if g.bit_count()%2 and (n%2==0 or g!=(1<<n)-1)]
def progs(n,r,unrestricted_scalars):
    for es,P in sel.catalog(n,r):
        states=pbyword(es,n)
        gg=units(n) if unrestricted_scalars and n==5 else [1<<j for j in range(n)]
        for g in gg:
            options=list(P[e%n] for e in range(11))
            for e in range(8,11):
                width=11-e
                if width>=n-1:continue
                col=[sum(((g>>((e+k-j)%n))&1)<<k for k in range(width)) for j in range(n)]
                want=tuple(col[(j+e)%n] for j in range(n))
                options[e]=tuple(w for w,st in enumerate(states) if all(col[st[j]]==want[j] for j in range(n)))
            yield es,g,tuple(options)

def scan(codimension):
    spaces=hypers(codimension)
    witnesses={}
    for n,r in ((3,3),(4,4),(5,7)):
        ready={}
        for edges,unit,options in progs(n,r,True):
            for h in spaces:
                if h in ready:
                    continue
                words=fit(options,h)
                if words is not None:
                    ready[h]=edges,unit,words
            if len(ready)==len(spaces):
                break
        witnesses[n]=ready
        spaces=sorted(ready)
        print("codimension",codimension,"component",n,"surviving spaces",len(spaces))
    return spaces,witnesses


def verify(h,solutions):
    masks=list(sel.U0)
    for n in (3,4,5):
        edges,g,words=solutions[n][h]
        for e,w in enumerate(words):
            for k in range(min(10,11-e)):
                old=[(g>>((e+k-j)%n))&1 for j in range(n)]
                new=old.copy()
                for i,(a,b) in enumerate(edges):
                    if w>>i&1:
                        new[a],new[b]=new[b],new[a]
                assert new==[old[(j+e)%n] for j in range(n)]
        masks.extend(sum(((w>>i)&1)<<e for e,w in enumerate(words))
                     for i in range(len(edges)))
    assert all(not ((v&z).bit_count()&1) for v in masks for z in h)
    assert 7 <= sel.linear_rank(masks) <= 11-len(h)


if __name__=="__main__":
    spaces,witnesses=scan(4)
    assert spaces==[(0x50a,0x30c,0xaa,0x5a)]
    verify(spaces[0],witnesses)
    print("rank-seven physical recipe",{n:witnesses[n][spaces[0]] for n in (3,4,5)})
    spaces,witnesses=scan(3)
    assert len(spaces)==18
    for h in spaces:
        verify(h,witnesses)
    print("rank-eight normals",["/".join(hex(z) for z in h) for h in spaces])
