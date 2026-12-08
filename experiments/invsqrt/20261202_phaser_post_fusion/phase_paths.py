"""Enumerate D schedules in its incumbent six nonlinear directions."""
from functools import cache
from itertools import combinations
from phase_search import care, parities, residualizer
from rotation_scan import echelon, solve

one,pins,(h,g,U,V,W,Z,Y),ts=care()
base=[one,*pins]
non=[h,g,U,Y,W,Z]
values=parities(non)
table=echelon(base+non)
forms=parities(base)
TARGETS={4,8,16,32}
def lin(b): return set(parities(b))

@cache
def moves(retained):
    # Only the retained direction may occur in the two controls.
    cols=[*base]+([values[retained]] if retained else [])
    a=parities(cols)[::2]
    result={}
    for i,j in combinations(range(1,len(a)),2):
        if i^j<j: continue
        v=solve(table,a[i]&a[j])
        if v is None: continue
        d=v>>len(base)
        if d not in (0,retained):
            result.setdefault(d,(2*i,2*j,v&255))
            # A product plus either control is physically the same after XOR.
            # With a retained work term, emit it as a separate affine XOR.
            if retained:
                result.setdefault(d^retained,(2*i,2*j,(v&255)|(1<<8)))
    return result

def orth(span): return tuple(sorted(span-{0}))
def routemap():
    paths=[]
    def rec(S,n,seen,history,span):
        seen=seen|TARGETS.intersection(S)
        if n + (len(TARGETS-seen)>0) > 5:return
        if n==5:
            if len(seen)==4:paths.append(history)
            return
        for keep in (S or (0,)):
            # Choosing one basis vector to retain allows overwriting the other,
            # or erasing it and using a freshly cleared target.
            others=[v for v in S if v!=keep]
            old=others[0] if others else 0
            choices=[old,0] if old else [0]
            if len(S)==1:
                # Retain no direction from a single-slot input if convenient.
                pass
            for p in moves(keep):
                if p in span:continue
                for initial in choices:
                    v=initial^p
                    T=orth(lin([keep,v]))
                    ns=span|{a^p for a in span}
                    # Five products extend the known initial class h to exactly six.
                    step=(keep,old,initial,p,v,T)
                    rec(T,n+1,seen,history+(step,),ns)
        if len(S)==1:
            old=S[0]
            for p in moves(0):
                if p in span:continue
                for initial in (old,0):
                    v=initial^p
                    rec((v,),n+1,seen,history+((0,old,initial,p,v,(v,)),),
                        span|{a^p for a in span})
    rec((1,),0,set(),(),{0,1})
    return paths


if __name__=='__main__':
    paths=routemap()
    print('arithmetic paths',len(paths),flush=True)
    print('state sequences',len({tuple(s[-1] for s in path) for path in paths}),flush=True)
