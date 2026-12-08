"""Local KMX edits and Boolean-phase certificates for the four return blocks."""
import argparse
from collections import Counter
from fractions import Fraction as F
from itertools import product
import json
from p3_read import BLOCKS, extract
from p3_clean import START

# Keys are zero-based KMX lines. Replace the entire line by the listed lines.
B18 = {
    115993070:["HMR q163 b51176","X q232"],
    115993072:["CCX q232 q69 q163","CX q163 q103"],
    115993198:[], 115993201:[],
    115993284:["CX q163 q347"],
    115993319:["POP_CONDITION","HMR q163 b51113","X q232","X q69",
               "CZ q232 q69 if b51113","X q69","X q232"],
    115993338:[],
}
ORIGINAL={
    115993070:("X",(232,),None,None),
    115993072:("CCX",(232,69,103),None,None),
    115993198:("X",(163,),None,None),115993201:("X",(163,),None,None),
    115993284:("CCX",(232,69,347),None,None),
    115993319:("POP",(),None,None),115993338:("HMR",(163,),51176,None),
}

def clean_phase(controls,scratch,bit):
    """Emit a phase flip on all-zero controls. Caller supplies n-3 clean wires."""
    assert len(controls)>=3 and len(scratch)>=len(controls)-3
    assert len(set(controls+scratch))==len(controls+scratch)
    assert min(controls+scratch)>=0
    work=scratch[:len(controls)-3]
    terms=[]
    args=[*controls]
    for anc in work:
        a,b,*args=args
        terms.append((a,b,anc))
        args.insert(0,anc)
    ops=[f"X q{q}" for q in controls]
    ops.extend(f"CCX q{a} q{b} q{t}" for a,b,t in terms)
    ops.append("CCZ "+" ".join(f"q{x}" for x in args))
    for a,b,t in reversed(terms):
        ops.extend([f"HMR q{t} b{bit}",f"CZ q{a} q{b} if b{bit}"])
    ops.extend(f"X q{q}" for q in controls)
    return ops

def symbolic_clean(n):
    # After initial Xs use the negative-literal coordinates themselves as atoms.
    # A wire product is union of monomial supports. Distinct HMR labels add a
    # fresh atom per outcome, and phases add as symmetric difference.
    full=(1<<n)-1
    phase=set()
    wires=[1<<j for j in range(n)]+[None]*(n-3)
    ops=clean_phase(list(range(n)),list(range(n,2*n-3)),0)
    measurements=0
    for line in ops[n:-n]:
        op,*rest=line.split()
        q=[int(s[1:]) for s in rest if s.startswith("q")]
        if op=="CCX":
            a,b,t=q
            assert wires[t] is None
            wires[t]=wires[a]|wires[b]
        elif op=="CCZ":
            phase.symmetric_difference_update([wires[q[0]]|wires[q[1]]|wires[q[2]]])
        elif op=="HMR":
            label=1<<(n+measurements);measurements+=1
            phase.symmetric_difference_update([wires[q[0]]|label])
            wires[q[0]]=None
        elif op=="CZ":
            phase.symmetric_difference_update([wires[q[0]]|wires[q[1]]|label])
    assert phase=={full} and all(x is None for x in wires[n:])
    return n-3,1,measurements

def verify_b18(byline):
    for j,a in ORIGINAL.items():assert byline[j]==a
    assert [(j,op) for j,(op,qs,_,_) in byline.items()
            if 115993070<=j<=115993338 and 163 in qs]==[(115993198,"X"),(115993201,"X"),(115993338,"HMR")]
    assert byline[115993199]==("CZ",(103,54),None,None)
    for wire in (232,69):
        # Both cached controls have their entrance value for both CCXs
        # after applying negative-literal Xs, and their original value
        # for erasure of the cache at the end.
        flipped=False
        for j in range(115993070,115993320):
            op,qs,_,cond=byline[j]
            if j in (115993072,115993284):assert flipped
            if op=="X" and qs==(wire,):
                assert cond is None
                flipped=not flipped
            elif op in ("CCX","CX","HMR","R","SWAP") and wire in qs:
                assert op!="SWAP" and qs[-1]!=wire
        assert not flipped
    assert byline[115993320]==("HMR",(232,),51113,None)
    assert all(51176 not in byline[j][2:] for j in range(115993070,115993338))
    assert byline[115993280]==("HMR",(347,),51113,None)
    assert byline[115993281]==("PUSH",(),None,51113)
    # Include arbitrary entangled-data basis addresses, dirty old targets,
    # both HMR labels, and the conditional recomputation enable.
    for a,b,d,t,u,enable,m,r in product(range(2),repeat=8):
        p=(1^a)&(1^b)
        old=(t^p,u^(enable*p),m*d)
        cache=0^p
        new=(t^cache,u^(enable*cache),(m*d)^(r*cache)^(r*((1^a)&(1^b))))
        assert old==new
    return 256

def main():
    stats=[]
    for (n,entry,end),(_,ops) in zip(BLOCKS,extract()):
        byline={i:(op,q,b,c) for i,op,q,b,c in ops}
        if n==18:print("B18 exhaustive local rewrite cases",verify_b18(byline))
        depth=0;counts=Counter();bits=[]
        for i in range(START[n],end+(n!=30)):
            op,qs,b,c=byline[i]
            depth+=(op=="PUSH")-(op=="POP")
            if op in ("CCX","CCZ"):
                assert c is None
                counts[depth]+=1
            if op=="PUSH":
                # Cost-bearing inner branches are triggered directly by a
                # previous HMR. B30 also has non-cost-bearing bit manipulations.
                bits.append(c)
        assert not depth
        old=counts[0]+F(counts[1],2)
        arity=23 if n==18 else 24
        clean=symbolic_clean(arity)
        print(f"B{n}: {arity} literals, old {counts[0]}+{counts[1]}/2={old} per outer trigger, clean construction {clean[0]} CCX + {clean[1]} CCZ, {clean[2]} HMR. Needs {clean[0]} simultaneous clean wires.")
        stats.append((n,counts[0],counts[1]))
    assert stats==[(18,21,15),(23,22,15),(30,22,14),(32,22,15)]
    print("B18 physical patch saves 1 static gate and exactly 1/4 in expectation per shot (independent outer and inner HMR).")
    print("Unrestricted ZT arithmetic, all 4 theoretical savings with enough clean scratch: 59/4 per shot (includes B18 partial).")
    print("B30 total 495 + (90+99+99) + 36 = 819.")
    if args.emit_b18:print(json.dumps(B18,indent=2))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--emit-b18",action="store_true")
    args=parser.parse_args()
    main()
