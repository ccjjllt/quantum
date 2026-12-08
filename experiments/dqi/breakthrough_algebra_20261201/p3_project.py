"""Project the last B18 GF(2^24) multiply onto its 23 phase-observed coordinates."""
import argparse
from pathlib import Path
import sys
from collections import Counter
import json
from p3_read import extract
from p3_zero import verify_b18
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"shared_scalar_rank"))
from physical_sites import independent, synthesize
from single_product import solve_coordinates
from fourier import apply

def parity(x,y):return (x&y).bit_count()%2

def coordinates():
    n,ops=next(extract())
    table={i:(op,qs,b,c) for i,op,qs,b,c in ops}
    verify_b18(table)
    end=115993070
    start=[i for i,op,_,_,_ in ops if 115980236<i<end and op=="CCX"][-99]
    F=[1<<q for q in range(900)]
    G=F.copy()
    terms=[]
    for i in reversed(range(start,end)):
        op,qs,bit,cond=table[i]
        assert bit is None and cond is None
        if op=="CX":
            a,t=qs
            F[t]^=F[a]
            G[a]^=G[t]
        elif op=="X":F[qs[0]]^=1<<900
        elif op=="SWAP":
            a,t=qs
            F[a],F[t]=F[t],F[a]
            G[a],G[t]=G[t],G[a]
        elif op=="CCX":
            a,b,t=qs
            terms.append((F[a],F[b],G[t]))
        else:raise ValueError(op)
    left,right,out=zip(*terms)
    assert all(not parity(v,g) for v in left+right for g in out)
    assert max(left+right).bit_length()<=900
    lbase,rbase,obase=map(independent,(left,right,out))
    assert list(map(len,(lbase,rbase,obase)))==[24,24,24]
    l,r,c=(solve_coordinates(bs,vs) for bs,vs in zip((lbase,rbase,obase),(left,right,out)))
    compact=list(zip(l,r,c))
    def evaluate(terms,x,y):
        z=0
        for a,b,c in terms:
            if parity(a,x) and parity(b,y):z^=c
        return z
    I=[1<<i for i in range(24)]
    E=lambda x,y:evaluate(compact,x,y)
    e=1
    target,=solve_coordinates(obase,[1<<163])
    # Map c[0] to the discarded direction by simultaneous field scalings on left and output.
    Me=[E(e,y) for y in I]
    y0,=solve_coordinates(Me,[c[0]])
    a,=solve_coordinates([E(x,y0) for x in I],[target])
    O=[E(a,y) for y in solve_coordinates(Me,I)]
    R1=[E(x,e) for x in I]
    X=solve_coordinates(R1,[apply(O,v) for v in R1])
    inv=solve_coordinates(X,I)
    rotated=[(sum(parity(u,col)<<i for i,col in enumerate(inv)),v,apply(O,d)) for u,v,d in compact]
    assert len(compact)==99 and rotated[0][2]==target
    assert all(E(x,y)==evaluate(rotated,x,y) for x in I for y in I)
    mask=~(1<<163)
    # Only the singled-out term is dropped; all other components, including
    # their q163 updates, stay in the reversible map.
    phys=[(apply(lbase,u),apply(rbase,v),apply(obase,d)) for u,v,d in rotated]
    assert phys[0][2]==1<<163
    assert all(parity(u,1<<163)==parity(v,1<<163)==0 for u,v,d in phys)
    assert all(not parity(v,g) for u,w,_ in phys for v in (u,w) for _,_,g in phys)
    return start,end,table,phys

def repair(a,b,bit):
    # Z/CZ distributed expansion for a(x)b(x), valid for overlapping supports.
    one=[j for j in range(900) if a>>j&1]
    two=[j for j in range(900) if b>>j&1]
    terms=set()
    for j in one:
        for k in two:
            terms.symmetric_difference_update([tuple(sorted(set((j,k))))])
    for qs in sorted(terms):yield ("Z" if len(qs)==1 else "CZ",qs,bit)

def gates(terms):
    for a,b,c in terms:
        setup,center=synthesize(a,b,c)
        for pair in setup:yield ("CX",pair)
        yield "CCX",center
        for pair in reversed(setup):yield ("CX",pair)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--emit",action="store_true",help="Print local masks in the output frame and the conditioned quadratic HMR repair.")
    args=p.parse_args()
    start,end,table,phys=coordinates()
    a,b,g=phys[0]
    # In the original circuit, these covectors must survive to HMR(q163).
    # Check the published literal window, allowing balanced X pairs on controls.
    for mask in (a,b):
        flips=0
        for i in range(end,115993338):
            op,qs,_,cond=table[i]
            if op=="X" and (mask>>qs[0])&1:flips^=1
            if op in ("CCX","HMR","CX","SWAP"):
                assert not mask>>qs[-1]&1 and (op!="SWAP" or not mask>>qs[0]&1)
        assert not flips
    reps=list(repair(a,b,51176))
    costs=Counter(op for op,qs in gates(phys[1:]))
    assert costs["CCX"]==98
    print(f"B18 KMX [{start},{end}): preserve affine skeleton in order, then apply 98 shears in final frame; after original HMR q163 b51176 apply {len(reps)} conditioned Z/CZ.")
    print("Tensor verified on 24 x 24 independent binary basis pairs. Static saving 1, expectation 1/2 per shot. Combined with cache splice, place this phase repair immediately after the early HMR.")
    if args.emit:
        print(json.dumps({"start":start,"stop":end,"terms":[list(map(hex,t)) for t in phys[1:]],"dropped":list(map(hex,phys[0])),"repair":reps}))
