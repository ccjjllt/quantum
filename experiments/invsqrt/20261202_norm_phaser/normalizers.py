"""Exact restricted-domain checks. All calculations use Python integers in memory."""
from collections import Counter
from functools import lru_cache, reduce
from itertools import combinations, product
from operator import xor


def remainder(v,p):
    while v.bit_length() >= p.bit_length():
        v ^= p << (v.bit_length()-p.bit_length())
    return v


def rank(columns):
    pivots = {}
    for v in columns:
        while v:
            i = v.bit_length()
            if i not in pivots:
                pivots[i] = v
                break
            v ^= pivots[i]
    return len(pivots)


def component_programs(n):
    """Product-bit columns for each ordering and every fitting switch word."""
    orderings = 0
    programs = []
    for order in product(combinations(range(n),2),repeat=n):
        by_class = []
        for e in range(5):
            words = []
            for word in range(1 << n):
                state = list(range(n))
                for k,(a,b) in enumerate(order):
                    if word >> k & 1:
                        state[a],state[b] = state[b],state[a]
                if state == [(j+e)%n for j in range(n)]:
                    words.append(word)
            by_class.append(words)
        if not all(by_class):
            continue
        orderings += 1
        @lru_cache(None)
        def row(word):
            columns = []
            for j in range(10):
                state = [int(k == j%n) for k in range(n)]
                g = 0
                for k,(a,b) in enumerate(order):
                    z = (word >> k & 1) & (state[a]^state[b])
                    state[a] ^= z
                    state[b] ^= z
                    g |= z << k
                columns.append(g)
            return columns
        programs.extend(tuple(row(w) for w in ws) for ws in product(*by_class))
    return orderings, programs


def exclude_staged():
    n3,A = component_programs(3)
    n4,B = component_programs(4)
    assert (n3,n4,len(A)*len(B)) == (12,16,672)
    edges = list(combinations(range(5),2))
    wraps = [w for w in range(1,1024,2) if remainder(1024 ^ w,5)==0]
    assert len(wraps)==128
    def linear(cols,x):
        return reduce(xor,(v for k,v in enumerate(cols) if x >> k & 1),0)
    profiles = Counter()
    for a,b in product(A,B):
        first = [[x ^ (y<<3) for x,y in zip(c,d)] for c,d in zip(a,b)]
        for w in wraps:
            distances = []
            for i,j in edges:
                paircols = [x^y for x,y in zip(first[i], first[j])]
                # All but the final x are single basis vectors. The final x is w.
                s = paircols[j:] + [linear(paircols,w)]
                y = [remainder(1<<(j-i+k),1024^w)^(1<<k) for k in range(11-j)]
                distances.append(rank([u<<10 ^ v for u,v in zip(s,y)])-rank(s))
            profiles[tuple(distances)] += 1
    for dist in profiles:
        triangle = dist[0]+dist[1]+dist[4]
        correction = min(sum((d ^ (cut>>i) ^ (cut>>j)) & 1
                             for d,(i,j) in zip(dist,edges)) for cut in range(16))
        assert triangle > 12 or sum(dist)+correction > 36
    print("Seven fixed component products, six arbitrary cascaded products:", profiles)


PARTIAL = [(292,731),(1462,1901),(1170,2779),(682,819),(682,204),
           (1228,24917),(1638,25258),(924,594),(346,396),(198,262441),
           (726,655459),(396,1835173),(330,918296)]
OUTPUT = [5326849,1883138,949252,2833416,3593232,
          6899744,965696,2784384,6765824,7656960]


def partial_inverse():
    basis_errors = []
    failures = 0
    for e in range(11):
        for y in range(1<<min(10,11-e)):
            x = remainder(y<<e,0x58d)
            data = x
            for j,(mask,operand) in enumerate(PARTIAL):
                v = (mask>>e) & (data&operand).bit_count() & 1
                data |= v<<(10+j)
            result = sum(((data&o).bit_count() & 1)<<j for j,o in enumerate(OUTPUT))
            err = y^result
            expected = 0x77 if e==4 and ((y>>2)^(y>>4))&1 else 0
            assert err == expected
            if err:
                failures += 1
                if y.bit_count()==1:
                    basis_errors.append((e,y.bit_length()-1,err))
    assert (basis_errors,failures) == ([(4,2,119),(4,4,119)],64)
    print("13-product partial inverse matches 63/65 columns and 3006/3070 payloads.")



def linear_span(vectors):
    out = [0]
    for v in vectors:
        out.extend([x^v for x in out])
    return out


def echelon(vectors):
    result = []
    for v in vectors:
        v = reduce_basis(v,result)
        if v:
            result.append(v)
            result.sort(reverse=True)
    return result


def reduce_basis(v,basis):
    for b in basis:
        v = min(v,v^b)
    return v


def dependencies(pairs):
    """Images of kernel vectors for columns (constraint, image)."""
    table = {}
    for v,image in pairs:
        while v:
            k = v.bit_length()
            if k not in table:
                table[k] = v,image
                break
            col,rep = table[k]
            v ^= col
            image ^= rep
        if v == 0:
            yield image


def forward_closures(X,Y,masks,products):
    W = echelon(X+Y)
    U = W.copy()
    for p in products:
        if reduce_basis(p,echelon(U)):
            U.append(p)
    n = len(U)
    assert (len(W),n)==(20,25)
    # Track ambient U coordinates while reducing actual 65-bit truth vectors.
    packed = echelon([(v<<n) ^ (1<<i) for i,v in enumerate(U)])
    low = (1<<n)-1
    def split(v):
        rep = reduce_basis(v<<n,packed)
        return rep>>n,rep&low
    rules = []
    for m in masks[1:1024]:
        columns = []
        for j,v in enumerate(U):
            rem,coord = split(m&v)
            columns.append((rem, (1<<j) ^ (coord<<n)))
        rules.append(list(dependencies(columns)))
    results = []
    for h in range(1,32):
        normal = h<<20
        # Both the operand and its product must lie in the selected hyperplane.
        restricted = []
        for rule in rules:
            eligible = list(dependencies(
                (2*((z&normal).bit_count()%2) + (((z>>n)&normal).bit_count()%2),z)
                for z in rule))
            if eligible:
                restricted.append(eligible)
        live = echelon([split(x)[1] for x in X])
        while True:
            old = len(live)
            for rule in restricted:
                for image in dependencies((reduce_basis(z&low,live),z>>n) for z in rule):
                    v = reduce_basis(image,live)
                    if v:
                        live.append(v)
                        live.sort(reverse=True)
            if old == len(live):
                break
        results.append(rank([reduce_basis(split(y)[1],live) for y in Y]))
    return min(results)


def audit_forward(all_variants=False):
    cols = [(e,j) for e in range(11) for j in range(min(10,11-e))]
    X = [sum(int(j==k)<<i for i,(e,j) in enumerate(cols)) for k in range(10)]
    Y = [sum(int(e+j==k)<<i for i,(e,j) in enumerate(cols)) for k in range(11)]
    masks = linear_span([sum(int(e==k)<<i for i,(e,j) in enumerate(cols)) for k in range(11)])
    def products(n,switches,words):
        wires = [reduce(xor,X[k::n],0) for k in range(n)]
        rows = []
        for i in reversed(range(len(switches))):
            a,b = switches[i]
            mask = sum((words[e%len(words)]>>i & 1)<<e for e in range(11))
            row = (wires[a]^wires[b]) & masks[mask]
            rows.append(row)
            wires[a] ^= row
            wires[b] ^= row
        return rows
    base = products(3,[(0,1),(0,2),(0,1)],[0,6,3])
    base += products(4,[(0,1),(2,3),(0,2),(1,3)],[0,11,12,7])
    switches = [(1,4),(2,3),(0,3),(0,1),(0,2),(3,4)]
    choices = product([11,26,41,56],[19,51],[9,11,41,43],[0,1,2,3,32,33,34,35])
    if not all_variants:
        choices = [(11,51,9,0)]
    checked = 0
    spaces = set()
    for u,v,w,z in choices:
        words = [0,46,29,51,u,0,46,29,v,w,z]
        signals = base + products(5,switches,words)
        ambient = echelon(X+Y+signals)
        for i in reversed(range(len(ambient))):
            for h in range(i):
                ambient[h] = min(ambient[h],ambient[h]^ambient[i])
        key = tuple(ambient)
        if key not in spaces:
            assert forward_closures(X,Y,masks,signals)==2
            spaces.add(key)
        checked += 1
    assert len(spaces) == (4 if all_variants else 1)
    print(f"Forward: {checked} selector variants, {len(spaces)} distinct spaces, "
          "31 hyperplanes per space, best output deficit 2.")


if __name__ == "__main__":
    import sys
    partial_inverse()
    exclude_staged()
    audit_forward("--all-forward" in sys.argv)
