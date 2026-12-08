"""Emit one combined physical B18 splice or compare the original and new local KMX.

All ranges use zero-based KMX lines, including the register header.
The original outer PUSH remains in effect around the entire splice.
"""
import argparse
from itertools import product
from collections import Counter
import random
from p3_project import coordinates, gates, repair
from p3_zero import B18

STOP=115993339

def kmx(op,qs,bit=None,cond=None):
    op={"PUSH":"PUSH_CONDITION","POP":"POP_CONDITION"}.get(op,op)
    args=[op]+[f"q{q}" for q in qs]
    if bit is not None:args.append(f"b{bit}")
    if cond is not None:args+=["if",f"b{cond}"]
    return " ".join(args)

def root_tail(table):
    # These two unconditional active-branch HMRs ensure clean creation of the
    # last two flags, even for arbitrary values at the splice entrance.
    for i,q in [(115993176,210),(115993180,103)]:
        assert table[i][:2]==("HMR",(q,)) and table[i][3] is None
    assert table[115993185][:2]==("CCX",(131,156,103))
    assert table[115993188][:2]==("CCX",(103,276,210))
    for prev,nxt,t in [(115993176,115993188,210),(115993180,115993185,103)]:
        assert all(t not in table[i][1] or table[i][0] in ("CZ","Z") for i in range(prev+1,nxt))
    # Lower controls here denote the exact active negative literals.
    for anchor,x,y,z,w,m1,m2,m3 in product(range(2),repeat=8):
        t=anchor*x
        u=t*y
        original=(m1*t)^(m1*anchor*x)^((u*z)*w)^(m2*u*z)^(m2*u*z)^(m3*u)^(m3*anchor*x*y)
        new=(u*z*w)^(m3*u)^(m3*t*y)^(m2*t)^(m2*anchor*x)
        assert original==new
    return [
        ("X q83",None),("X q54",None),("CCZ q210 q83 q54",None),
        ("X q54",None),("X q83",None),
        ("HMR q210 b51113",115993206),("X q276",None),
        ("CZ q103 q276 if b51113",None),("X q276",None),
        ("HMR q103 b49699",115993202),("X q156",None),
        ("CZ q131 q156 if b49699",None),("X q156",None),
    ]

def emission():
    start,end,table,phys=coordinates()
    old=[(kmx(*table[i]),i) for i in range(start,STOP)]
    new=[(kmx(*table[i]),i) for i in range(start,end) if table[i][0]!="CCX"]
    new.extend((kmx(op,qs),None) for op,qs in gates(phys[1:]))
    mask_a,mask_b,_=phys[0]
    for i in range(end,STOP):
        if 115993190<=i<115993214:
            if i==115993190:new.extend(root_tail(table))
            continue
        if i not in B18:
            new.append((kmx(*table[i]),i));continue
        for line in B18[i]:
            if line=="HMR q163 b51176":
                new.append((line,115993338))
                new.extend((kmx(op,qs,cond=c),None) for op,qs,c in repair(mask_a,mask_b,51176))
            else:
                new.append((line,-1 if line=="HMR q163 b51113" else None))
    return start,old,new

def compare(old,new):
    # Bit-parallel basis-state and phase trajectories with identical bindings
    # for each shared HMR. Include arbitrary dirty data and both outer branches.
    rng=random.Random(20261201)
    shots=1024;all_on=(1<<shots)-1
    inputs=[rng.getrandbits(shots) for _ in range(900)]
    randbits={i:rng.getrandbits(shots) for line,i in old if line.startswith("HMR ")}
    randbits[-1]=rng.getrandbits(shots)
    initial={}; outer=rng.getrandbits(shots)
    def run(program):
        qs=inputs.copy();bits=initial.copy();active=[outer];phase=0;cost=0
        for line,label in program:
            op,*tokens=line.split()
            mask=active[-1]
            if "if" in tokens:
                assert tokens[-2]=="if"
                idx=int(tokens[-1][1:])
                if idx not in bits:
                    if idx not in initial:initial[idx]=rng.getrandbits(shots)
                    bits[idx]=initial[idx]
                mask&=bits[idx]
                tokens=tokens[:-2]
            if op=="PUSH_CONDITION":active.append(mask);continue
            if op=="POP_CONDITION":active.pop();continue
            args=[int(x[1:]) for x in tokens]
            a=args[0]
            if op=="CCX":
                b,t=args[1:];qs[t]^=qs[a]&qs[b]&mask;cost+=mask.bit_count()
            elif op=="CX": qs[args[1]]^=qs[a]&mask
            elif op=="X": qs[a]^=mask
            elif op in ("Z","CZ","CCZ"):
                p=mask
                for q in args:p&=qs[q]
                phase^=p
                if op=="CCZ":cost+=mask.bit_count()
            elif op=="HMR":
                b=args[1]
                if b not in initial:initial[b]=rng.getrandbits(shots)
                rnd=randbits[label]
                phase^=rnd&qs[a]&mask;qs[a]&=all_on^mask
                bits[b]=(bits.get(b,initial[b])&(all_on^mask))|(rnd&mask)
            else:raise ValueError(op)
        assert len(active)==1
        return qs,bits,phase,cost
    a,b=run(old),run(new)
    assert a[:3]==b[:3]
    expect=outer.bit_count()+sum((randbits[i]&outer).bit_count() for i in (115993206,115993280))
    assert a[3]-b[3]==expect
    return shots,expect

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--kmx",action="store_true",help="Emit only the replacement KMX lines.")
    args=parser.parse_args()
    start,old,new=emission()
    shots,savings=compare(old,new)
    if args.kmx:
        for line,_ in new:print(line)
    else:
        print("KMX window, zero-based half open",start,STOP)
        for name,p in (("old",old),("new",new)):
            print(name,len(p),"lines",dict(sorted(Counter(s.split()[0] for s,_ in p).items())))
        print("Compared",shots,"coupled arbitrary dirty inputs/phase trajectories including skips. Saved",savings,"executions; exact mean saving 1 per shot.")
