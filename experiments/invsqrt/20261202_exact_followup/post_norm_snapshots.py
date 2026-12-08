"""Historical affine-snapshot cleanup on the rank-eight inverse CRT shifter.

Give the history all eleven class indicators, all 36 entry wires, every data
value generated during the shifter, and unlimited snapshot storage. A flag
can be freely erased by HMR if all later corrections account for its
measured value; purely Clifford sign corrections span degree <=2 at a cut.
The backwards closure grants every potentially recoverable historical form.
"""
from functools import lru_cache
from hashlib import sha256
from itertools import combinations

from postphaser import SOURCE, DIGEST, MAX_X, parse, pack_rows, step
from post_suffix import trace
import tail_rank8_search as dp

NETS = (
    (((0,2),(1,3),(0,1),(2,3)), (1638,1228,682,682), ((4,6,8,10),(5,7,9,11))),
    (((0,1),(1,2),(0,2)), (1444,1170,310), ((0,2,35),(1,3,35))),
    (((0,1),(2,4),(1,2),(0,3),(0,4),(1,4),(2,3)),
     (850,454,264,924,660,206,602), ((12,14,16,18,35),(13,15,17,19,35))),
)


def columns(values):
    result = {}
    for value in values:
        while value:
            k = value.bit_length()
            if k not in result:
                result[k] = value
                break
            value ^= result[k]
    return list(result.values())


def quadratic(base):
    return columns([*base, *(a&b for a,b in combinations(base,2))])


def intersect(source, span):
    """Basis of source intersect span. span is already echelonized by columns()."""
    table = {v.bit_length():(v,0) for v in span}
    result = []
    for value in source:
        from_source = value
        while value:
            k = value.bit_length()
            if k not in table:
                table[k] = value, from_source
                break
            other, tag = table[k]
            value ^= other
            from_source ^= tag
        else:
            if from_source:
                result.append(from_source)
    return columns(result)


def samples():
    rows = []
    for p in range(0,21,2):
        for leading in (1,2,3):
            for degree in range(3):
                for indices in combinations(range(p),degree):
                    x = (leading<<p) + sum(1<<j for j in indices)
                    if x <= MAX_X:
                        rows.append(x)
    return rows


def switches():
    for edges,masks,lanes in NETS:
        bank = [[(m,l[a],l[b]) for m,(a,b) in zip(masks,edges)] for l in lanes]
        if len(masks) == 4:
            yield from (s for pair in zip(*bank) for s in pair)
        else:
            yield from bank[0] + bank[1]


def history(ops, rows):
    raw = pack_rows(rows,range(22))
    ones = (1<<len(rows))-1
    classes = [sum(1<<i for i,x in enumerate(rows) if 10-(x.bit_length()-1)//2 == e)
               for e in range(11)]
    q = raw + [0]*14
    seen = [ones,*classes]
    for pc,q in trace(ops,q,ones):
        if 33871 <= pc <= 33919:
            seen.extend(q)
        if pc == 33919:
            break
    sw = iter(switches())
    for op,a,guard in ops[33918:34446]:
        assert guard is None
        if op == "CSWAP":
            mask,l,r = next(sw)
            selector = sum(c for i,c in enumerate(classes) if mask>>i&1)
            changed = selector & (q[l]^q[r])
            q[l] ^= changed
            q[r] ^= changed
            seen.extend((q[l],q[r]))
        elif a[-1] != 23:
            assert op in ("CX","X","SWAP")
            step(q,op,a,ones)
    assert next(sw,None) is None and q[:22] == raw
    return raw, classes, columns(seen+raw)


def main():
    src = SOURCE.read_bytes()
    assert sha256(src).hexdigest() == DIGEST
    ops = [parse(s) for s in src.decode("ascii").splitlines()]
    rows = samples()
    raw, cls, seen = history(ops,rows)
    one = (1<<len(rows))-1

    def expand(mask):
        return sum(c for i,c in enumerate(cls) if mask>>i&1)

    @lru_cache(None)
    def clean(s):
        live = columns([one,*raw,expand(dp.A),*(expand(v) for v in s)])
        while True:
            updated = columns(live + intersect(seen,quadratic(live)))
            if len(updated) == len(live):
                return updated
            live = updated

    assert dp.solve(dp.init,3)[0] == 7.125
    states = {s for s,b in dp.actions}
    assert len(rows) == 2297 and len(states) == 1000
    for s in states:
        relax = intersect(cls,clean(s))
        baseline = dp.info(s)[1]
        # Every quadratic in the active flags is already included in the
        # relaxation, so equal dimensions imply equal flag function spaces.
        assert len(relax) == len(baseline), (s,len(relax),len(baseline))
    print(len(rows),"legal witnesses,",len(states),"DP live-flag states; historical span",
          len(seen),"states with extra free class function: 0")


if __name__ == "__main__":
    main()
