"""Least-significant T exponent certificates for three-product Phaser D routes."""
from itertools import combinations
from pathlib import Path
from random import Random
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"20261202_tgate_carry"))
from phase_search import care, prefix_patterns, residualizer
from forward import parities
from rotation_scan import load, pack_rows, parse, trace
from post_suffix import SignSpace


ROUTES = [
    0x2402503500100250150, 0x3603058035025850158,
    0x240a0100a54a5152551, 0x360b54b590580b52559,
]


def local():
    one,pins,(h,g,u,v,w,z,y),ts = care()
    affine = [one,*pins,g]
    normalize = residualizer(affine)
    target = normalize(ts[0]^ts[1])
    forms = parities(affine)[::2]
    first = {normalize(a&b) for a,b in combinations(forms[1:],2)}-{0}
    options = set(parities([normalize(y),normalize(z),normalize(h)]))
    candidates = {target^v for v in options} & first
    assert target not in options and not candidates
    print("local odd T exponent",hex(target),"first products",len(first),
          "possible quarter-turn root directions",len(candidates))



def fused_four():
    """No prescribed g. Four ANDs must span three independent nonlinear targets."""
    one,pins,(h,g,u,v,w,z,y),ts = care()
    normalize = residualizer([one,*pins,h])
    targets = set(parities([normalize(x) for x in (y,z,ts[0]^ts[1])]))
    assert len(targets)==8
    forms = parities([one,*pins,h])[::2]
    products = [{normalize(a&b) for b in forms} for a in forms]
    first = set.union(*products)-{0}
    assert not (first & targets)
    surviving = []
    for f in first:
        candidates = (targets | {x^f for x in targets})-{0,f}
        if candidates & first:
            surviving.append(f)
            continue
        for a,cosets in zip(forms,products):
            offset = normalize(a&f)
            if any((v^offset) in cosets for v in candidates):
                surviving.append(f)
                break
    print("joint four ANDs","first classes",len(first),"second-stage survivors",len(surviving))
    assert not surviving

def lift(table, words, columns, one):
    result = 0
    for k,word in enumerate(words):
        if not table >> k & 1:
            continue
        term = one
        for i,col in enumerate(columns):
            term &= col if word >> i & 1 else one^col
        result ^= term
    return result


def external():
    lines = load()
    ops = [parse(line) for line in lines]
    words = sorted(prefix_patterns(lines))
    one80,_,(h,g,u,v,w,z,y),ts = care()
    rng = Random(73037)
    xs = sorted(set([*range(1,8193),*rng.sample(range(8193,3133453),4096),
                     *(rng.randrange(1<<i,min(3133453,2<<i)) for i in range(13,22) for _ in range(256))]))
    one = (1<<len(xs))-1
    group_limits = [(10537,11320),(11483,12100),(0,10537),(12100,len(lines))]
    groups = [set() for _ in group_limits]
    for pc,q in trace(ops,pack_rows(xs,range(22))+[0]*14,one,selected_coin=-1):
        offset = pc-1
        if offset==11320:
            pins = [q[i] for i in (20,28,32,33,21,26,34)]
            t,yz,zz,gg,hh = [lift(table,words,pins,one) for table in (ts[0]^ts[1],y,z,g,h)]
            fs = [lift(f,words,pins,one) for f in ROUTES]
            entry = list(q)
        if offset and ops[offset-1][0] not in {"CCX","CSWAP","HMR"} and not any(offset==a for a,b in group_limits):
            continue
        for i,(lo,hi) in enumerate(group_limits):
            if lo<=offset<hi:
                groups[i].update(q)
    base=SignSpace()
    for col in [one,*entry,yz,zz,gg,hh]:
        base.reduce(col,insert=True)
    for i,grp in enumerate([set(),groups[0]|groups[1],groups[2],groups[3]]):
        for col in grp:
            base.reduce(col,insert=True)
        rem=base.reduce(t)
        def contains_f(f):
            if not rem:
                return True
            return not base.reduce(t^f)
        print("external stage",i,"rank",len(base.pivots),"odd T membership",
              [contains_f(f) for f in fs],flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--external",action="store_true")
    args=parser.parse_args()
    local()
    fused_four()
    if args.external:
        external()
