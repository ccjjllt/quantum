"""Four-AND affine programs for the original D T and the two general angles, after g."""
from itertools import combinations
from phase_search import care, residualizer, parities


def search():
    one,pins,(_,g,U,V,W,Z,Y),Ts=care()
    cols=[one,*pins,g]
    red=residualizer(cols)
    forms=parities(cols)[::2]
    # Lookup residuals of A(x) times arbitrary affine B(x).
    products=[{red(a&b) for b in forms} for a in forms]
    first=set.union(*products)-{0}
    goals=parities([red(Y),red(Z),red(Ts[0]^Ts[1])])
    target=set(goals)
    assert len(target)==8 and not first.intersection(target)
    def advances(base,space):
        available=set(parities(base))
        needed=space-available
        # Find all products modulo available, omitting multiples that are affine there.
        hit=set()
        for h,k in [(h,k) for h in available for k in available if h<=k]:
            if h==k and h:  # controls with identical extension can be rebased to (0,h).
                continue
            for A,cs in zip(forms,products):
                # When h is nonzero, A+h replaces the fixed left affine operand.
                if h:
                    pool={red((A^h)&B) for B in forms}
                else:
                    pool=cs
                shift=red((A^h)&k)
                for t in needed-hit:
                    if t^shift in pool:
                        hit.update(t^a for a in available)
                if hit==needed:
                    return hit
        return hit
    options=[]
    for f in sorted(first):
        space={t^h for t in target for h in (0,f)}
        step=advances([f],space)
        options.extend((f,v) for v in goals[1:] if v in step)
    print('first/second arithmetic pairs',len(options),flush=True)
    paths=[]
    for f,v in options:
        space={t^h for t in target for h in (0,f)}
        more=advances([f,v],space)
        for w in goals[1:]:
            if w not in more or (w^v)<w:
                continue
            if advances([f,v,w],space):
                paths.append((f,v,w))
                print('four-product route',*[hex(k) for k in (f,v,w)],flush=True)
    print('total',len(paths),flush=True)


if __name__=='__main__':
    search()
