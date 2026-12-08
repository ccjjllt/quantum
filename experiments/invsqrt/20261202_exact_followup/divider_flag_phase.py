"""Full-suffix b474 fixed-tape phase witness, including delayed S/S-dagger."""
from itertools import combinations
from random import Random
from hashlib import sha256

from postphaser import parse,pack_rows,MAX_X
from post_suffix import trace,DiagonalCliffords
from tail_compressed import SOURCE,PIN


def audit():
    raw=SOURCE.read_bytes()
    assert sha256(raw).hexdigest()==PIN
    ops=[parse(s) for s in raw.decode().splitlines()]
    rng=Random(27182)
    xs=(list(range(64,256))+list(range(1,64))+list(range(256,16385))
        +[rng.randrange(4**j,min(MAX_X+1,4**(j+1))) for j in range(7,11) for _ in range(4096)])
    one=(1<<len(xs))-1
    q=pack_rows(xs,range(22))+[0]*14
    space=DiagonalCliffords()
    for i,qs in trace(ops,q,one,474):
        pc=i-1
        if pc==9605:
            for a in [one,*qs]:
                space.add_s(a)
                space.signs.reduce(a,True)
            for a,b in combinations(qs,2):
                space.signs.reduce(a&b,True)
        if pc>9605 and ops[pc-1][0] in ('CCX','CSWAP'):
            x=qs[ops[pc-1][1][-1]]
            space.add_s(x)
            for y in qs:space.signs.reduce(x&y,True)
        if pc==10716:
            t=qs[18]&qs[3]&qs[0]
            assert t.bit_count()==47 and t < (1<<192)
    allowed=sum(k<192 for k in space.signs.pivots)
    rank=len(space.signs.pivots)
    residue=space.signs.reduce(t)
    print('Distinct x:',len(set(xs)),'entire-suffix sign rank',rank,
          'class-7 restricted support dimension',allowed,'target adds',int(bool(residue)),flush=True)
    assert (rank,allowed,bool(residue))==(20584,159,True)
    if residue:
        d=space.signs.separator(t)
        print('Separator mask weight',d.bit_count(),'SHA256',sha256(d.to_bytes(len(xs)//8,'little')).hexdigest())


if __name__=='__main__':
    audit()
