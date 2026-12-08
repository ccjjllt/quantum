"""Enumerate cyclic switch programs and common exponent-selector spaces.

Each RREF constraint h requires the XOR of all gate words selected by h to
vanish. For two constraints, the XOR sets of the three membership groups
must intersect. Three-constraint witnesses use direct dynamic programming.
"""
from itertools import combinations, permutations, product
from functools import lru_cache
def catalog(n,r):
    edges=list(combinations(range(n),2)); nslots=len(edges)
    states=list(permutations(range(n))); index={v:i for i,v in enumerate(states)}
    ident=tuple(range(n));rots=[tuple((j+e)%n for j in range(n)) for e in range(n)]
    move=[[index[tuple(v[b] if k==a else v[a] if k==b else v[k] for k in range(n))] for a,b in edges] for v in states]
    @lru_cache(None)
    def row(es):
        if not es:return (index[ident],)
        a=row(es[:-1]);g=es[-1]
        return a+tuple(move[v][g] for v in a)
    inv=[tuple(v.index(j) for j in range(n)) for v in states]
    goal=[[index[tuple(rot[q[j]] for j in range(n))] for q in inv] for rot in rots]
    mid=r//2
    prefixes=[]
    for es in product(range(nslots),repeat=mid):
        a,b=edges[es[0]]
        if a!=0 or b>n//2:continue
        words=row(es);mask=sum(1<<i for i in set(words))
        prefixes.append((es,words,mask))
    for suf in product(range(nslots),repeat=r-mid):
        words=row(suf)
        need=[[g[v] for v in words] for g in goal]
        masks=[sum(1<<v for v in set(l)) for l in need]
        for es,ws,mask in prefixes:
            if all(m&mask for m in masks):
                allowed=tuple(tuple(i^(j<<mid) for j,v in enumerate(arr) for i,val in enumerate(ws) if val==v) for arr in need)
                yield tuple(edges[k] for k in es+suf),allowed
U0=(2047,)+tuple(sum(((e>>j)&1)<<e for e in range(11)) for j in range(4))+(2046,)
orth=[h for h in range(2048) if all(not ((h&m).bit_count()&1) for m in U0)]
def spaces(codim):
    if codim==1:return [(h,) for h in orth if h]
    return [(a,b) for a,b in combinations(orth[1:],2) if b<a^b]
def search(n,r,sp):
    ans={}
    count=0
    for es,P in catalog(n,r):
        count+=1
        @lru_cache(None)
        def possible(bits):
            if not bits:return frozenset([0])
            l=bits&-bits;e=l.bit_length()-1
            return frozenset(x^y for x in possible(bits^l) for y in P[e%n])
        for hs in sp:
            if hs in ans:continue
            if len(hs)==1: ok=0 in possible(hs[0])
            else:
                a,b=hs
                ok=bool(possible(a&~b)&possible(b&~a)&possible(a&b))
            if ok:ans[hs]=(es,P)
    return ans,count
def word_witness(P,h):
    k=max(v.bit_length() for choices in P for v in choices)
    paths={0:()}
    for e in range(11):
        new={}
        for w in P[e%len(P)]:
            z=sum((w if a>>e&1 else 0)<<(k*i) for i,a in enumerate(h))
            for s,ws in paths.items():
                if s^z not in new:new[s^z]=ws+(w,)
        paths=new
    return paths.get(0)

def linear_rank(cols):
    piv = {}
    for v in cols:
        while v:
            k = v.bit_length()
            if k not in piv:
                piv[k] = v
                break
            v ^= piv[k]
    return len(piv)


def witness(h):
    masks = list(U0)
    for n, r in ((3, 3), (4, 4), (5, 7)):
        for edges, choices in catalog(n, r):
            words = word_witness(choices, h)
            if words is None:
                continue
            for e, word in enumerate(words):
                state = list(range(n))
                for i, (a, b) in enumerate(edges):
                    if word >> i & 1:
                        state[a], state[b] = state[b], state[a]
                assert state == [(j+e) % n for j in range(n)]
            component = [sum(((w >> i) & 1) << e for e, w in enumerate(words))
                         for i in range(r)]
            masks.extend(component)
            print(n, edges, component)
            break
        else:
            raise AssertionError((n, h))
    assert linear_rank(masks) == 11-len(h)
    assert all(not ((m & z).bit_count() & 1) for m in masks for z in h)


def decoder(ops, h):
    values = set([0])
    for v in U0[:-1]:
        values.update(x^v for x in list(values))
    for a, b, out in ops:
        assert a in values and b in values and a&b == out
        values.update(x^out for x in list(values))
    assert U0[-1] in values and len(values) == 1 << (11-len(h))
    assert all(not ((v & z).bit_count() & 1) for v in values for z in h)


def main():
    for codim in [1, 2]:
        subspaces = spaces(codim)
        for n, r in [(3, 3), (4, 4), (5, 7)]:
            accepted, num = search(n, r, subspaces)
            subspaces = list(accepted)
            print("codimension", codim, "component", n, "topologies", num,
                  "surviving spaces", len(subspaces))
    planes = {frozenset([a,b,a^b]) for a,b in subspaces}
    candidates = {frozenset([a,b,c,a^b,a^c,b^c,a^b^c])
                  for a,b,c in combinations(orth[1:],3) if a^b != c}
    compatible = [s for s in candidates
                  if all(frozenset([a,b,a^b]) in planes for a,b in combinations(s,2))]
    assert len(compatible) == 2
    sets = [((0xaa,0x30c,0x550), [(358,1075,34),(361,1041,1),(1401,210,80)]),
            ((0xf0,0x30c,0x50a), [(240,828,48),(361,661,1),(1371,240,80)]),
            ((0x3c,0x5a), [(361,406,256),(858,677,512),(1433,90,24),(1409,625,1)])]
    for h, ops in sets:
        print("normals", [hex(x) for x in h], "decoder", ops)
        witness(h)
        decoder(ops,h)


if __name__ == "__main__":
    main()
