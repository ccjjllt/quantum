"""Test angle identities and affine recovery after deleting one CCX in the wide cut."""
from fractions import Fraction
from itertools import product
from random import Random
from mask_prefix import DIGEST, SOURCE, blocks, parse, value_prefix
from mask_mux import echelon, reduce_by
from hashlib import sha256

START, END = 10909, 11077


def replay(lines, entry, deleted=None):
    q=entry.copy()
    rotations=[]
    cuts=[tuple(q)]
    for i in range(START,END):
        if i == deleted:
            continue
        op,w,_,_,_=parse(lines[i])
        if op=="X":
            q[w[0]] ^= q[36]
        elif op=="CX":
            q[w[1]] ^= q[w[0]]
        elif op=="CCX":
            q[w[2]] ^= q[w[0]] & q[w[1]]
            cuts.append(tuple(q))
        elif op=="HMR":
            q[w[0]] = 0
            cuts.append(tuple(q))
        elif op=="Z_POW":
            rotations.append(q[w[0]])
    return q,rotations,cuts


if __name__=="__main__":
    raw=SOURCE.read_bytes()
    assert sha256(raw).hexdigest()==DIGEST
    lines=raw.decode("ascii").splitlines()
    angles=[Fraction(line.split()[2]) for line in lines[START:END] if line.startswith("Z_POW ")]
    unit=max(x.denominator for x in angles)
    ticks=[int(x*unit) for x in angles]
    relations=[c for c in product((-1,0,1),repeat=len(ticks))
               if any(c) and sum(x*y for x,y in zip(c,ticks))%(unit//4)==0]
    print("quarter-turn relations",len(relations),"of",3**len(angles)-1,"denominator",unit)
    inputs=[*range(1,8193),*Random(17992).sample(range(8193,3133453),2048)]
    indices=[divmod(x,65536) for x in inputs]
    prefix=list(blocks(value_prefix(lines,START)))
    entry=[sum(((prefix[block][wire]>>bit)&1)<<j for j,(block,bit) in enumerate(indices))
           for wire in range(37)]
    expected,targets,_=replay(lines,entry)
    for pc in range(START,END):
        if not lines[pc].startswith("CCX "):
            continue
        q,_,cuts=replay(lines,entry,pc)
        assert q==expected
        bases=[echelon(snapshot) for snapshot in set(cuts)]
        missing=[i for i,y in enumerate(targets) if all(reduce_by(y,b) for b in bases)]
        assert missing
        print(pc,"unexposable predicate indices",missing)
