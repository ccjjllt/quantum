"""35-wire KMX splice for the 03b/03c tail, PCs [9139,10505) of pinned m615625.

Returns a physical slice only. Its changing wire numbers are local to this slice.
"""
from fractions import Fraction
from hashlib import sha256
from random import Random
import re

from forward_park import SOURCE, DIGEST, expected_cost, parse, operations, step, plane, insert
from semantics import run

PASSIVE=tuple(q for q in range(36) if q not in (18,19,20))
# Bit 0 is the constant, bit j+1 is qj. At 9472 these describe the limits
# in which q18 = u*v*w*(A*B + L); all additions on bits are XOR.
FORMS=(0x200000000,0x400000000,0x20000000,0x1884c38d89,0x1908415406,0x1844c37de5)
LATE={10096:0x4442,10130:0x400000000,10150:0x278,10232:0x400004b57,10261:0x83e827,10272:0x50202f503}


def certify_forms(rows):
    q=[1<<(j+1) for j in range(36)]
    L=0
    for i in range(9471,9138,-1):
        op,a,_=parse(rows[i])
        if op in {"CX","X"} and a[-1] in PASSIVE:
            assert all(v in PASSIVE for v in a)
            q[a[-1]]^=1 if op=="X" else q[a[0]]
        elif op in {"CX","X"} and a[-1]==20 and 9167<i<9211:
            L^=1 if op=="X" else q[a[0]]
        if i==9167:
            A,B=q[2],q[0]
        if i in (9139,9140):
            assert (q[28],q[32],q[33])==(1<<29,1<<33,1<<34)
    assert (q[32],q[33],q[28],A,B,L)==FORMS


def expose(forms):
    # Extend independent requested parities to a reversible basis on the passive wires.
    masks=[]
    for m in forms:
        assert all(not (m>>(j+1)&1) for j in (18,19,20))
        masks.append(sum(((m>>(j+1))&1)<<i for i,j in enumerate(PASSIVE)))
    basis={}
    assert all(insert(basis,x) for x in masks)
    for j in range(len(PASSIVE)):
        if insert(basis,1<<j):
            masks.append(1<<j)
    reverse=[]
    for i,t in enumerate(PASSIVE):
        j=next(j for j in range(i,len(masks)) if masks[j]>>i&1)
        if j!=i:
            masks[i],masks[j]=masks[j],masks[i]
            reverse.append(f"SWAP q{t} q{PASSIVE[j]}")
        for j,x in enumerate(masks):
            if j!=i and (x>>i)&1:
                masks[j]^=masks[i]
                reverse.append(f"CX q{t} q{PASSIVE[j]}")
    return reverse[::-1]+[f"X q{PASSIVE[j]}" for j,m in enumerate(forms) if m&1]


def mcx(controls,target):
    """Borrow n-2 dirty wires for a 3- or 5-controlled X; restore every borrowed value."""
    if len(controls)==2:
        return [f"CCX q{controls[0]} q{controls[1]} q{target}"]
    dirty=[j for j in PASSIVE if j not in {*controls,target}][:len(controls)-2]
    first=f"CCX q{controls[0]} q{controls[1]} q{dirty[0]}"
    chain=[f"CCX q{dirty[j]} q{controls[j+2]} q{dirty[j+1]}" for j in range(len(dirty)-1)]
    top=f"CCX q{dirty[-1]} q{controls[-1]} q{target}"
    echo=[*chain,top,*reversed(chain)]
    return [first,*echo,first,*echo]


def rare_product(a,b,target):
    # On the q20=1 branch q32 is one. Outside it the middle gate is off.
    # The sandwich therefore restores the borrowed qubit on both branches.
    assert 32 not in (a,b,target)
    prod=f"CCX q{a} q{b} q32"
    return ["X q32",prod,f"CCX q20 q32 q{target}",prod,"X q32"]


def pivot_form(m,avoid=()):
    js=[j for j in PASSIVE if m>>(j+1)&1]
    p=next(j for j in js if j not in avoid)
    assert not set(js)&set(avoid)
    ops=[f"CX q{j} q{p}" for j in js if j!=p]
    if m&1:ops.append(f"X q{p}")
    return p,ops


def splices(rows):
    certify_forms(rows)
    b=expose(FORMS)
    u,v,w,A,B,L=PASSIVE[:6]
    update=f"CCX q{A} q{B} q{L}"
    # b474 is an unconditional uniformly random HMR outcome. At 9211 its
    # phase coefficient is already the product of the two live parent flags.
    edits={9139:["HMR q20 b474",rows[9139]],9211:["CZ q19 q20 if b474"],
           9472:[*b,update,*mcx([u,v,w,L,19],20),update,*reversed(b)],9604:[],
           9616:["HMR q19 b480"]}
    for pc in (10096,10150,10261):
        _,a,_=parse(rows[pc]); other=a[1]
        p,ops=pivot_form(LATE[pc],[other])
        edits[pc]=[*ops,*rare_product(other,p,19),*reversed(ops)]
    edits[10130]=["CZ q20 q33 if b478"]
    p,op=pivot_form(LATE[10232],[16])
    edits[10232]=[*op,f"CCZ q20 q16 q{p} if b479",*reversed(op)]
    p,op=pivot_form(LATE[10272])
    edits[10272]=[*op,f"CZ q20 q{p} if b480",*reversed(op)]
    assert [i for i in range(9139,10505) if "q18" in rows[i].split()]==[9211,9472,9604,9616,10096,10130,10150,10232,10261,10272]
    for i,old in {9139:"CCX q32 q33 q20",9211:"CCX q19 q20 q18",9472:"CCX q18 q19 q20",
        9604:"HMR q18 b474",9616:"CCX q20 q16 q18",10130:"CZ q18 q16 if b478",
        10232:"CZ q18 q16 if b479",10272:"HMR q18 b480"}.items():
        assert rows[i]==old
    return edits


def replaced(rows,a,b,edits):
    return [v for i in range(a,b) for v in edits.get(i,[rows[i]])]


def physical(rows):
    edits=splices(rows)
    result=replaced(rows,9139,10505,edits)
    assert all("q18" not in l.split() for l in result)
    return [re.sub(r"\bq35\b","q18",l) for l in result]


def value(q,m,one):
    x=one if m&1 else 0
    for j in PASSIVE:
        if m>>(j+1)&1:x^=q[j]
    return x


def check(rows):
    edits=splices(rows)
    phys=physical(rows)
    assert max(int(w) for l in phys for w in re.findall(r"\bq(\d+)\b",l))==34
    # The whole original tail has no measurement-controlled data updates. Its
    # forward data before PC9139 obeys the sandwich check in operations().
    prefix=operations(rows)
    for l in rows[9139:10505]:
        o,a,h=parse(l)
        if o in ("X","CX","CCX","HMR","SWAP","CSWAP"):
            assert h is None
            prefix.append((o,a))
        else:
            assert o not in ("PUSH_CONDITION","POP_CONDITION")
            prefix.append(("",()))
    n=1<<16;one=(1<<n)-1; low=[plane(one,j) for j in range(16)]
    total=0; limit=3133452
    for hi in range((limit>>16)+1):
        q=low+[one if hi>>j&1 else 0 for j in range(6)]+[0]*14
        valid=((1<<min(n,limit-(hi<<16)+1))-1)&(~1 if hi==0 else one)
        total+=valid.bit_count()
        for pc,(op,a) in enumerate(prefix):
            if pc==9139:assert (q[18]|q[19]|q[20])&valid==0
            if pc==9472:
                u,v,w,A,B,L=[value(q,m,one) for m in FORMS]
                assert (q[18]^(u&v&w&((A&B)^L)))&valid==0
                assert not q[20]&valid
            if pc==9616:
                assert (q[18]|q[19])&valid==0
                assert q[20]&valid==((1<<64)-2 if hi==0 else 0)
            if pc in (10096,10150,10261):
                assert not (q[20]&~q[32]&valid) and not (LATE[pc]>>(32+1)&1)
            if pc in LATE:
                phi=value(q,LATE[pc],one)
                if pc in (10130,10272):
                    old=q[18]&q[16] if pc==10130 else q[18]
                    assert (old^(q[20]&phi))&valid==0
                else:
                    assert (q[18]^phi)&q[parse(rows[pc])[1][1]]&q[20]&valid==0
                    assert not q[18]&~q[20]&valid
            step(q,op,a,one)
    assert total==limit
    # MCX works for arbitrary dirty workspace; verify both emitted networks.
    for k in (3,5):
        controls=list(range(k));dest=20
        core=mcx(controls,dest)
        occupied=sorted({int(w) for l in core for w in re.findall(r"\bq(\d+)\b",l)})
        one=(1<<(1<<len(occupied)))-1
        q=[0]*36
        for j,w in enumerate(occupied):q[w]=plane(one,j)
        ref=q.copy(); prod=one
        for w in controls:prod&=q[w]
        ref[dest]^=prod
        for l in core:
            op,a,_=parse(l);step(q,op,a,one)
        assert q==ref
    xs=[*range(1,257),*[Random(j).randrange(1,limit+1) for j in range(256)]]
    for mode in (0,1,2):
        def coin(h,i):
            if mode==0:return 0
            if mode==1:return (1<<len(xs))-1
            return Random((h<<16)+i).getrandbits(len(xs))
        before=run(rows[:10505],xs,coin)
        after=run(rows[:9139]+replaced(rows,9139,10505,edits),xs,coin)
        assert before==after
    # 03b/c share original classical IDs. Price in prefix context so b479 is
    # assigned its actual 1/2 probability rather than an unset-bit default.
    for lo,hi,want in [(9139,9605,Fraction(12)),(9605,10505,Fraction(11,2))]:
        original=expected_cost(rows[:hi])
        test=expected_cost(rows[:lo]+replaced(rows,lo,hi,edits))
        delta=test["CCX"]-original["CCX"]
        assert delta==want and all(test[k]==original[k] for k in original if k!="CCX")
        print(f"PC [{lo},{hi}): +{delta} expected Toffoli equivalents.")
    print(f"Both sections: {len(phys)} physical KMX lines, q0..q34. {total:,} legal inputs; 1,536 complete prefix comparisons.")


if __name__=="__main__":
    raw=SOURCE.read_bytes()
    assert sha256(raw).hexdigest()==DIGEST
    check(raw.decode().splitlines())
