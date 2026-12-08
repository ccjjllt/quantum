"""Exact restricted closure in full 3/4/7-switch CRT signal spaces on m615625.

The default enumerates every program on the first five class restrictions.
--rank8 also checks all eleven classes for both rank-eight selector spaces.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache, reduce
from itertools import product
from operator import xor

import shift_selector as selectors
from shift_refit import input_columns
from normalizers import echelon, linear_span, rank, reduce_basis

CASES = [(e,j) for e in range(11) for j in range(min(10,11-e))]
MASKS = linear_span([sum(int(k == e) << i for i,(e,j) in enumerate(CASES))
                     for k in range(11)])
RANK8 = [(0xaa,0x30c,0x550),(0xf0,0x30c,0x50a)]
COMPONENTS = [(3,3),(4,4),(5,7)]


def canonical(rows):
    pivots = echelon(list(rows))
    for i in reversed(range(len(pivots))):
        for j in range(i):
            pivots[j] = min(pivots[j],pivots[j]^pivots[i])
    return tuple(pivots)


@lru_cache(None)
def tables(direction, classes):
    inv = direction == "inverse"
    cols = [(e,j) for e,j in CASES if e < classes]
    x = [input_columns(e,0x58d)[j] if inv else 1 << j for e,j in cols]
    y = [1 << j if inv else 1 << (e+j) for e,j in cols]
    xs = [sum(((v >> k) & 1) << i for i,v in enumerate(x)) for k in range(10)]
    ys = [sum(((v >> k) & 1) << i for i,v in enumerate(y))
          for k in range(10 if inv else 11)]
    mandatory = []
    for v in xs+ys:
        if rank(mandatory+[v]) > len(mandatory):
            mandatory.append(v)
    assert len(mandatory) == (19 if inv else 20)
    return xs, ys, mandatory


def signals(n, edges, words, xs, direction, twist=1):
    wires = [reduce(xor, xs[i::n], 0) for i in range(n)]
    if twist != 1:
        wires = [reduce(xor,(wires[(i+j)%n] for j in range(n) if twist>>j & 1),0)
                 for i in range(n)]
    steps = range(len(edges))
    if direction == "forward":
        steps = reversed(steps)
    rows = []
    for i in steps:
        a,b = edges[i]
        control = sum(((w >> i) & 1) << e for e,w in enumerate(words))
        s = (wires[a]^wires[b]) & MASKS[control]
        rows.append(s)
        wires[a] ^= s
        wires[b] ^= s
    return rows


def words_for_normals(choices,normals,r):
    # Match XOR syndromes of the first five and last six classes.
    halves = [[],[]]
    for e in range(11):
        options = []
        for w in choices[e % len(choices)]:
            syndrome = sum((w if h >> e & 1 else 0) << (r*i)
                           for i,h in enumerate(normals))
            options.append((syndrome,w))
        halves[int(e >= 5)].append(options)
    seen = defaultdict(list)
    for left in product(*halves[0]):
        key = reduce(xor,(s for s,_ in left),0)
        seen[key].append(tuple(w for _,w in left))
    for right in product(*halves[1]):
        key = reduce(xor,(s for s,_ in right),0)
        for left in seen.get(key,[]):
            yield left+tuple(w for _,w in right)


def component_spaces(n,r,direction,classes,normals,twist=1):
    xs,_,mandatory = tables(direction,classes)
    basis = canonical(mandatory)
    pool = set()
    counts = Counter()
    for edges,choices in selectors.catalog(n,r):
        if normals:
            words = words_for_normals(choices,normals,r)
        else:
            words = product(*(choices[e%n] for e in range(classes)))
        seen = False
        for w in words:
            seen = True
            counts["words"] += 1
            for off in range(n):
                rotated = tuple(((a+off)%n,(b+off)%n) for a,b in edges)
                rows = signals(n,rotated,w,xs,direction,twist if n==5 else 1)
                pool.add(canonical(reduce_basis(s,basis) for s in rows))
        counts["topologies"] += seen
    return sorted(pool), counts


def right_kernel(rows,normal):
    piv = 0
    out = []
    for v in rows:
        if (v & normal).bit_count() & 1:
            if piv:
                out.append(v^piv)
            else:
                piv=v
        else:
            out.append(v)
    return out


def zero_class_spaces(ambient,classes):
    # Space of ambient vectors that vanish on the selected class set.
    equations = [[] for _ in range(classes)]
    for j,(e,_) in enumerate(CASES):
        if e < classes:
            equations[e].append(sum(((v>>j)&1)<<i for i,v in enumerate(ambient)))
    zero = [None]*(1<<classes)
    zero[0] = [1<<i for i in range(len(ambient))]
    for m in range(1,len(zero)):
        bit=m&-m
        old=zero[m^bit]
        for normal in equations[bit.bit_length()-1]:
            old=right_kernel(old,normal)
        zero[m]=old
    return zero


def split_rules(ambient,classes):
    # For any legal masked split take its summand in the smaller side-space.
    zero=zero_class_spaces(ambient,classes)
    full=len(zero)-1
    small=set()
    for mask in range(1,len(zero)//2):
        a,b=zero[mask],zero[full^mask]
        if len(a)>len(b):
            a,b=b,a
        if a and b:
            small.update(linear_span(a)[1:])
    rules={}
    for a in small:
        v=reduce(xor,(row for i,row in enumerate(ambient) if a>>i&1),0)
        support=sum(int(bool(v&MASKS[1<<e]))<<e for e in range(classes))
        rules[a]=zero[support]
    return rules


def insert(pivots,v):
    while v:
        i=v.bit_length()-1
        if not pivots[i]:
            pivots[i]=v
            return True
        v^=pivots[i]
    return False


def contains(pivots,v):
    while v:
        p=pivots[v.bit_length()-1]
        if not p:
            return False
        v^=p
    return True


def deficit(rules,normal,target_dim,dim):
    # Right shift ten coordinates to quotient out the live input span.
    useful=[]
    for a,neighbors in rules.items():
        if a>>10 and not ((a&normal).bit_count()&1):
            other=[b>>10 for b in right_kernel(neighbors,normal)]
            if any(other):
                useful.append((a>>10,other))
    live=[0]*(dim-10)
    while True:
        changed=False
        for a,others in useful:
            if contains(live,a):
                continue
            joined=live[:]
            for b in others:
                insert(joined,b)
            if contains(joined,a):
                insert(live,a)
                changed=True
        if not changed:
            break
    return sum(insert(live,1<<i) for i in range(target_dim-10))


def audit_space(direction,classes,components):
    _,_,mandatory=tables(direction,classes)
    extra=[x for comp in components for x in comp]
    assert len(extra)==rank(extra)==5
    ambient=mandatory+extra
    rules=split_rules(ambient,classes)
    size=len(mandatory)
    return Counter(deficit(rules,h<<size,size,len(ambient)) for h in range(1,32))


def scan(direction,classes,normals,first,last,twist=1):
    parts=[component_spaces(n,r,direction,classes,normals,twist) for n,r in COMPONENTS]
    pools=[p for p,_ in parts]
    print(direction,classes,normals,"Phi5 twist",twist,"spaces",[len(p) for p in pools],"counts",
          [dict(c) for _,c in parts],flush=True)
    best=Counter()
    histogram=Counter()
    for comp in product(pools[0][first:last],*pools[1:]):
        result=audit_space(direction,classes,comp)
        best[min(result)]+=1
        histogram.update(result)
        if result.get(0):
            raise RuntimeError(("qualifying closure",direction,classes,comp,result))
    print("minimum deficits",sorted(best.items()),"hyperplanes",sorted(histogram.items()),flush=True)
    return best, histogram


def reference(direction, components):
    # Independent all-mask elimination, using the uncompressed masked-product relation.
    from normalizers import dependencies
    xs,ys,mandatory=tables(direction,11)
    ambient=mandatory+[v for comp in components for v in comp]
    size=len(ambient)
    low=(1<<size)-1
    packed=echelon([(v<<size)^(1<<i) for i,v in enumerate(ambient)])
    def split(v):
        r=reduce_basis(v<<size,packed)
        return r>>size,r&low
    rules=[]
    for m in MASKS[1:1024]:
        pairs=[]
        for i,v in enumerate(ambient):
            remainder,coeffs=split(m&v)
            pairs.append((remainder,(1<<i)^(coeffs<<size)))
        rules.append(list(dependencies(pairs)))
    out=Counter()
    for h in range(1,32):
        normal=h<<len(mandatory)
        restricted=[]
        for rule in rules:
            allowed=list(dependencies(
                (2*((z&normal).bit_count()&1)+(((z>>size)&normal).bit_count()&1),z)
                for z in rule))
            if allowed:
                restricted.append(allowed)
        live=echelon([split(x)[1] for x in xs])
        while True:
            old=len(live)
            for rule in restricted:
                for im in dependencies((reduce_basis(z&low,live),z>>size) for z in rule):
                    v=reduce_basis(im,live)
                    if v:
                        live.append(v)
                        live.sort(reverse=True)
            if old==len(live):
                break
        out[rank([reduce_basis(split(y)[1],live) for y in ys])]+=1
    return out


def check_reference():
    from random import Random
    rng=Random(20261202)
    catalogs=[list(selectors.catalog(n,r)) for n,r in COMPONENTS]
    for i in range(8):
        d=("inverse","forward")[i%2]
        xs,_,mandatory=tables(d,11)
        basis=canonical(mandatory)
        configs=[rng.choice(c) for c in catalogs]
        components=[]
        for (n,r),(edges,choices) in zip(COMPONENTS,configs):
            words=[rng.choice(choices[e%n]) for e in range(11)]
            rows=signals(n,edges,words,xs,d)
            components.append(canonical(reduce_basis(v,basis) for v in rows))
        assert audit_space(d,11,components)==reference(d,components)
    print("Eight sampled full-class histograms matched independent all-mask elimination.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank8",action="store_true",help="audit all eleven classes at selector rank eight")
    parser.add_argument("--direction",choices=["inverse","forward","both"],default="both")
    parser.add_argument("--first",type=int,default=0,help="inclusive first Phi_3 component space")
    parser.add_argument("--last",type=int,help="exclusive last Phi_3 component space")
    parser.add_argument("--reference",action="store_true",help="cross-check eight complete histograms")
    parser.add_argument("--twist",type=int,choices=[1,7,11],default=1,
                        help="Phi_5 cyclic basis unit, modulo rotations")
    args=parser.parse_args()
    if args.reference:
        check_reference()
        return
    for d in (("inverse","forward") if args.direction=="both" else [args.direction]):
        for h in (RANK8 if args.rank8 else [None]):
            scan(d,11 if args.rank8 else 5,h,args.first,args.last,args.twist)


if __name__=="__main__":
    main()
