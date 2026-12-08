"""Search the reachable three-rotation mux with two physical work wires."""
from functools import lru_cache
from itertools import combinations, product


def echelon(vectors):
    # Reduced echelon form, with the most significant set bit as pivot.
    pivots = {}
    for x in vectors:
        for i in sorted(pivots, reverse=True):
            if x >> i & 1:
                x ^= pivots[i]
        if not x:
            continue
        i = x.bit_length() - 1
        for j in pivots:
            if pivots[j] >> i & 1:
                pivots[j] ^= x
        pivots[i] = x
    return tuple(sorted(pivots.values(), reverse=True))


def reduce_by(x, basis):
    for v in basis:
        if (x & (1 << (v.bit_length() - 1))):
            x ^= v
    return x


def span(basis):
    vectors = [0]
    for x in basis:
        vectors.extend([v ^ x for v in vectors])
    return vectors


def mux_search(forbid_111=True, mixed=False, control_f=False, exact_rows=False, extra_k=False, physical_mixed=False):
    rows = [row for row in product(range(2), repeat=6)
            if not (forbid_111 and row[0] and row[1] and row[5])]
    if exact_rows:
        rows.remove((1,1,1,1,0,0))
    a, b, c, d, e, f = (sum(row[i] << j for j, row in enumerate(rows)) for i in range(6))
    k = 0
    if extra_k:
        rows = [row + (bit,) for row in rows for bit in range(2)
                if not (bit and row[5]) and not ((row[0] ^ bit) and (row[1] ^ bit))]
        a,b,c,d,e,f,k = (sum(row[i] << j for j,row in enumerate(rows)) for i in range(7))
    one = (1 << len(rows)) - 1
    base = echelon([one, a, b, c, d, e, k])
    affine = span(base)
    def norm(x):
        return reduce_by(x, base)
    targets = [norm((a & f) ^ (a & b & e)),
               norm((b & f) ^ (a & e) ^ (a & b & (c ^ e))),
               norm(((one ^ a ^ b) & f) ^ (a & c) ^ (b & e) ^ (a & b & (c ^ d ^ e)))]
    raw_f = f
    f = norm(f)
    # Always lift compact representatives by arbitrary affine functions of the five data inputs.
    @lru_cache(None)
    def products(available):
        if mixed:
            forms = [x ^ q for x in span(available) for q in affine]
            return {norm(x & y) for x,y in combinations(forms,2)}
        result = set()
        masks = [a,b,a^b]
        if extra_k: masks.extend([k,k^a,k^b,k^a^b])
        if control_f and not reduce_by(f,available):
            masks.extend([raw_f,raw_f^a,raw_f^b,raw_f^a^b])
        for m in masks:
            add = {norm(m & h) for h in affine}
            for x in span(available):
                v = norm(m & x)
                result.update(t ^ v for t in add)
        return result

    @lru_cache(None)
    def closure(ambient):
        g = (f,)
        while True:
            ext = {x for x in products(g) if not reduce_by(x, ambient)}
            new = echelon([*g, *ext])
            if new == g:
                return g
            g = new

    linear_products = {y: {norm(y & x) for x in affine} for y in affine}
    @lru_cache(None)
    def physical_products(available):
        if not physical_mixed:
            return products(available)
        result = set().union(*linear_products.values())
        if available:
            z, = available
            for y, values in linear_products.items():
                v = norm(z & y)
                result.update(x ^ v for x in values)
        return result

    seen_spaces = set()
    surviving = []
    def spaces(u):
        if u in seen_spaces:
            return
        seen_spaces.add(u)
        g = closure(u)
        if all(reduce_by(y,g)==0 for y in targets):
            surviving.append(u)
        if len(u) >= 6:
            return
        for x in {reduce_by(p,u) for p in products(g)} - {0}:
            spaces(echelon([*u,x]))
    spaces(echelon([f, *targets]))
    print('rows',len(rows),'spaces',len(seen_spaces),'closure-passing',len(surviving),flush=True)

    @lru_cache(None)
    def tags(state):
        return sum(1<<i for i,y in enumerate(targets) if not reduce_by(y,state))
    maximum = 0
    for u in surviving:
        uset=set(span(u))
        @lru_cache(None)
        def moves(state):
            outs={}
            ds=tuple(span(state))
            for z in ds:
                zs=(z,) if z else ()
                for g in physical_products(zs) & uset:
                    for t in ds:
                        if t and t == z: continue
                        out=echelon([z,t^g])
                        if out != state:
                            outs[out]=(z,t,g)
            return outs
        layer={((f,),0):()}
        for k in range(5):
            new={}
            for (state,mask),path in layer.items():
                for out,step in moves(state).items():
                    m=mask|tags(out)
                    maximum=max(maximum,m.bit_count())
                    if m==7:
                        print('found in',k+1,flush=True)
                        return rows,base,targets,path+((out,step,m),)
                    new.setdefault((out,m),path+((out,step,m),))
            layer=new
        moves.cache_clear()
    print('maximum exposed',maximum,flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--mixed',action='store_true')
    parser.add_argument('--all-rows',action='store_true')
    parser.add_argument('--control-f',action='store_true')
    parser.add_argument('--exact-rows',action='store_true')
    parser.add_argument('--extra-k',action='store_true')
    parser.add_argument('--physical-mixed',action='store_true')
    args=parser.parse_args()
    result=mux_search(not args.all_rows,args.mixed,args.control_f,args.exact_rows,args.extra_k,args.physical_mixed)
    if result:
        print(result[2:])
