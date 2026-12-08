"""Search the mask preparation and three rotations in a chosen product space."""
from argparse import ArgumentParser
from functools import lru_cache
from hashlib import sha256

from mask_mux import echelon, reduce_by, span
from mask_prefix import DIGEST, SOURCE, blocks, parse, value_prefix, words


def search(ambient, limit, affine, targets, required_end, one):
    """Search two scratch directions modulo affine rows.

    At a CCX, one scratch direction z can remain in the control space. All
    unchanged data directions stay recoverable. HMR can forget either scratch
    direction at any step. This search relaxes all sign and outcome obligations.
    """
    ambient = echelon(ambient)
    pivots = [(v.bit_length()-1, v, 1 << i) for i,v in enumerate(ambient)]

    def project(value):
        value = reduce_by(value, affine)
        tag = 0
        for k,pivot,index in pivots:
            if value >> k & 1:
                value ^= pivot
                tag ^= index
        return value,tag

    assert all(not project(x)[0] for x in (*targets,*required_end))
    target_ids = [project(x)[1] for x in targets]
    end_ids = [project(x)[1] for x in required_end]
    tables = span(ambient)
    free = span(affine)

    # For controls A,B that both include z, AB=A(A+B)+A. The A offset is
    # affine modulo the retained z. Complementary masks give the same space.
    masks = [x for x in free if x and x < (x ^ one)]
    images = []
    for mask in masks:
        classes = {}
        for y in free:
            remainder,tag = project(mask & y)
            classes.setdefault(remainder,set()).add(tag)
        images.append((mask,classes))

    available = {}
    for index,z in enumerate(tables):
        products = set()
        for mask,classes in images:
            remainder,tag = project(mask & z)
            products.update(tag ^ x for x in classes.get(remainder,()))
            products.update(classes.get(0,()))
        available[index] = products

    def canonical(u,v):
        if u == v:
            return 0,u
        return tuple(sorted((u,v,u ^ v))[:2])

    def exposures(state):
        x,y = state
        return sum(1 << i for i,v in enumerate(target_ids) if v in (x,y,x^y))

    @lru_cache(None)
    def moves(state):
        x,y = state
        directions = {0,x,y,x^y}
        result = {}
        for z in directions:
            for target in directions:
                # Targets differing by the retained z give the same output span.
                if target and (target==z or (target^z)<target):
                    continue
                for new_product in available[z]:
                    new = canonical(z,target ^ new_product)
                    if new != state:
                        result.setdefault(new,(z,target,new_product))
        return result

    layer = {((0,0),0):()}
    best = 0
    for k in range(1,limit+1):
        following = {}
        for (state,mask),path in layer.items():
            for new,step in moves(state).items():
                seen = mask | exposures(new)
                best = max(best,seen.bit_count())
                directions = (*new,new[0]^new[1])
                if seen == (1 << len(target_ids))-1 and all(t in directions for t in end_ids):
                    winner = path+((new,step,seen),)
                    print("found",k,winner,flush=True)
                    return k,winner,tables,project
                following.setdefault((new,seen),path+((new,step,seen),))
        layer = following
        print(k,len(layer),best,flush=True)
    return None


def joint(extra,limit):
    raw = SOURCE.read_bytes()
    assert sha256(raw).hexdigest()==DIGEST
    lines = raw.decode("ascii").splitlines()
    wires = (20,28,14,10,35,32,33,21)
    legal = set()
    for q in blocks(value_prefix(lines,11011)):
        legal.update(words([q[i] for i in wires],q[36]))
    rows = sorted(legal)
    columns = [sum((value >> i & 1) << j for j,value in enumerate(rows)) for i in range(8)]
    a,b,c,d,e,r,s,t = columns
    one = (1 << len(rows))-1
    affine = echelon([one,*columns])
    def norm(value):
        return reduce_by(value,affine)

    q = [0]*36
    for wire,column in zip(wires,columns):
        q[wire] = column
    gates = []
    targets = []
    for line in lines[11011:11063]:
        op,w,_,_,_ = parse(line)
        if op=="X":
            q[w[0]] ^= one
        elif op=="CX":
            q[w[1]] ^= q[w[0]]
        elif op=="CCX":
            value = q[w[0]] & q[w[1]]
            gates.append(norm(value))
            q[w[2]] ^= value
        elif op=="HMR":
            q[w[0]] = 0
        elif op=="Z_POW":
            targets.append(norm(q[w[0]]))

    h = (one^r) & (one^s)
    f = (h&t) ^ (r&s)
    # The five-product arithmetic witness in exact_window_reductions/phaser_function.md.
    p5 = (a^b)&e
    p4 = (a^b)&d
    p3 = a&(e^c^d^p4^p5)
    p2 = b&(f^e^d^p3^p4)
    p1 = a&(f^c^d^p3^p4)
    witness = [norm(x) for x in (p5,p4,p3,p2,p1)]
    choices = {"none":0, "ab":a&b, "kc":(r^s)&c, "kd":(r^s)&d, "ke":(r^s)&e,
               "af":a&f, "bf":b&f, "kt":(r^s)&t}
    ambient = echelon([*gates,*witness,norm(choices[extra])])
    print("joint",extra,"words",len(rows),"ambient",len(ambient),flush=True)
    return search(ambient,limit,affine,targets,(),one)


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--extra",default="none")
    parser.add_argument("--limit",type=int,default=7)
    args = parser.parse_args()
    joint(args.extra,args.limit)
