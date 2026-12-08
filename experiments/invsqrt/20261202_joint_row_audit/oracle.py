"""Synthesize and compile a physical HO or q35 recovery oracle on Kaggle CPU.

Input is the full all-tape reachable table from care.py. Each independent
XOR/AND cone uses a bank of clean wires, ending in an XOR into the output.
The scratch is HMR-erased from children to parents. Only Z3 is non-stdlib.
"""
import argparse
import json
import random
import re
import time
from hashlib import sha256
from pathlib import Path

PIN = "d4da52f7c7c6828693a46a36a802ac061a919356c61fbcf62165a8ed171dab73"
BASES = {"ho": [*range(2,15),24,26], "q35": [*range(15,22),30]}
SLOTS = {"ho": (22,[23,27,30,34,35]), "q35": (35,[22,27,34])}

def ho_value(key):
    r = (key >> 1) & 31
    q24, q26 = (key>>13)&1, (key>>14)&1
    h0,h1,h2,h3 = [((key>>i)&1)^q26 for i in range(9,13)]
    w = int(((key>>6)&7)==0) * q26 * (1-q24)
    s = h0+h1+2*h2+5*h3+2*h3*h1+4*h3*h2+4*q24+w+h3*w
    return 1 ^ (((r+(key&1)+34-s)>>5)&1)

def read_table(path):
    data=json.loads(path.read_text())
    mode=data["mode"]
    wires=data["wires"]
    if data["pin"]!=PIN or mode not in BASES or data["legal_inputs"]!=3133452 or "sample_inputs" in data:
        raise ValueError("Expected a full reachable table for m653125")
    if data["cut"]!={"ho":23770,"q35":20515}[mode]:
        raise ValueError("Wrong oracle cut")
    if wires[:len(BASES[mode])]!=BASES[mode] or len(set(wires))!=len(wires):
        raise ValueError("Unexpected coordinate order")
    out,temps=SLOTS[mode]
    if not set(wires) <= set(range(36)) - {out,*temps}:
        raise ValueError("Inputs must be independent physical lines, excluding output/scratch")
    rows=dict(data["rows"])
    if not rows or len(rows)!=len(data["rows"]):
        raise ValueError("Empty or duplicated keys")
    for key,bit in rows.items():
        if not 0<=key<1<<len(wires) or bit not in (0,1):
            raise ValueError("Invalid truth table row")
        if mode=="ho" and ho_value(key)!=bit:
            raise ValueError("HO reference discrepancy")
    return mode,wires,rows

def parity(mask, key):
    return (mask&key).bit_count() & 1

def evaluate(cones, affine, key, n):
    # Coordinate zero is the constant in each mask.
    inputs=1|(key<<1)
    out=parity(affine,inputs)
    for cone in cones:
        signals=inputs
        for j,(left,right,use) in enumerate(cone):
            product=parity(left,signals)&parity(right,signals)
            if use:
                out^=product
            signals |= product << (n+1+j)
    return out

def solve(wires, rows, sizes, seconds, seed):
    import z3
    rng=random.Random(seed)
    solver=z3.Solver()
    n=len(wires)
    def mask(name,length):
        return [z3.Bool(f"{name}_{j}") for j in range(length)]
    affine=mask("aff",n+1)
    cones=[]
    for i,size in enumerate(sizes):
        cone=[]
        for j in range(size):
            left=mask(f"L{i}_{j}",n+1+j)
            right=mask(f"R{i}_{j}",n+1+j)
            # Order factors by first nonconstant tap. If the pivots coincide,
            # L*R = L*(L xor R) xor L, and the missing affine output can use L.
            # This is a restricted grammar. UNSAT is scoped to the chosen cones.
            solver.add(z3.Or([z3.And(left[p],z3.Not(z3.Or(right[1:p+1])))
                              for p in range(1,len(left))]))
            solver.add(z3.Or(right[1:]))
            use=z3.BoolVal(True) if j==size-1 else z3.Bool(f"tap{i}_{j}")
            cone.append((left,right,use))
        cones.append(cone)
    def xor_many(ts):
        if not ts:
            return z3.BoolVal(False)
        while len(ts)>1:
            ts=[z3.Xor(ts[j],ts[j+1]) if j+1<len(ts) else ts[j]
                for j in range(0,len(ts),2)]
        return ts[0]
    def linear(coeff, active_inputs, intermediates):
        return xor_many([coeff[j] for j in active_inputs] +
                        [z3.And(c,v) for c,v in zip(coeff[n+1:],intermediates)])
    def constrain(key):
        active=[0]+[j+1 for j in range(n) if (key>>j)&1]
        outputs=[linear(affine,active,[])]
        for cone in cones:
            prior=[]
            for left,right,use in cone:
                g=z3.And(linear(left,active,prior),linear(right,active,prior))
                prior.append(g)
                outputs.append(z3.And(g,use))
        solver.add(xor_many(outputs)==bool(rows[key]))
    keys=list(rows)
    rng.shuffle(keys)
    for k in keys[:min(32,len(keys))]:
        constrain(k)
    deadline=time.monotonic()+seconds
    while time.monotonic()<deadline:
        solver.set(timeout=max(1,int(1000*(deadline-time.monotonic()))))
        status=solver.check()
        if status!=z3.sat:
            print(status,solver.reason_unknown() if status==z3.unknown else "in selected grammar",flush=True)
            return None
        model=solver.model()
        def extract(coeff):
            return sum(1<<j for j,c in enumerate(coeff) if z3.is_true(model.eval(c,model_completion=True)))
        a=extract(affine)
        concrete=[[(extract(l),extract(r),bool(extract([u]))) for l,r,u in cone] for cone in cones]
        bad=[]
        for k in keys:
            if evaluate(concrete,a,k,n)!=rows[k]:
                bad.append(k)
                if len(bad)==12:
                    break
        if not bad:
            return concrete,a
        for k in bad:
            constrain(k)
    print("timeout",flush=True)
    return None

def parity_into(wire, mask, signals):
    ops=[f"X q{wire}"] if mask&1 else []
    for j,w in enumerate(signals,1):
        if mask & (1<<j):
            ops.append(f"CX q{w} q{wire}")
    return ops

def arrange(left,right,signals):
    # Replace physical pivot p by the first affine parity. Express the second
    # parity in the changed basis before installing it on another pivot.
    p=(left&~1)&-(left&~1)
    if not p:
        raise ValueError("constant factor")
    if right&p:
        right ^= left^p
    candidates=right&~(p|1)
    q=candidates&-candidates
    if not q:
        raise ValueError("dependent controls")
    u,v=signals[p.bit_length()-2],signals[q.bit_length()-2]
    prep=parity_into(u,left^p,signals)+parity_into(v,right^q,signals)
    return prep,u,v

def compile_ops(cones,affine,wires,out,scratch,fresh):
    ops=parity_into(out,affine,wires)
    for cone in cones:
        history=[]
        for j,(l,r,tap) in enumerate(cone):
            prep,u,v=arrange(l,r,wires+scratch[:j])
            last=j+1==len(cone)
            target=out if last else scratch[j]
            ops.extend([*prep,f"CCX q{u} q{v} q{target}",*reversed(prep)])
            if not last:
                history.append((prep,u,v,target))
                if tap:
                    ops.append(f"CX q{target} q{out}")
            elif not tap:
                raise ValueError("missing cone output")
        for prep,u,v,t in reversed(history):
            ops.extend([*prep,f"HMR q{t} b{fresh}",f"CZ q{u} q{v} if b{fresh}",*reversed(prep)])
            fresh+=1
    return ops

def verify_emission(ops, rows, wires, out, scratch, external=None):
    """Replay actual gates on all keys. Every fresh HMR sign coefficient must cancel."""
    for offset in range(0,len(rows),256):
        keys=rows[offset:offset+256]
        ones=(1<<len(keys))-1
        q=[0]*36
        for i,w in enumerate(wires):
            q[w]=sum(((key>>i)&1)<<j for j,(key,_) in enumerate(keys))
        init=q.copy()
        expected=sum(bit<<j for j,(_,bit) in enumerate(keys))
        phases={}
        for line in ops:
            body,_,guard=line.partition(" if b")
            op,*args=body.split()
            w=[int(x[1:]) for x in args]
            if op in {"X","CX","CCX"}:
                assert not guard
                change=ones
                for a in w[:-1]:
                    change &= q[a]
                q[w[-1]] ^= change
            elif op=="HMR":
                assert not guard and w[1] not in phases
                phases[w[1]]=q[w[0]]
                q[w[0]]=0
            elif op in {"NEG","Z","CZ"}:
                sign=ones
                for j in w:
                    sign &= q[j]
                k=int(guard)
                phases[k]=phases.get(k,0)^sign
            else:
                raise ValueError(line)
        init[out]=expected
        if external is not None:
            phases[external] ^= ones^expected
        assert q==init and not any(phases.values())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("kmx",type=Path)
    p.add_argument("table",type=Path)
    p.add_argument("--cones",default=None,help="ANDs in each sequential cone, e.g. 6,6")
    p.add_argument("--seconds",type=int,default=600)
    p.add_argument("--seed",type=int,default=1202)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    raw=args.kmx.read_bytes()
    if sha256(raw).hexdigest()!=PIN:
        p.error("unexpected KMX digest")
    mode,wires,rows=read_table(args.table)
    out,temps=SLOTS[mode]
    sizes=[int(i) for i in (args.cones or ("6,6" if mode=="ho" else "4,4")).split(",")]
    if not sizes or not all(1<=s<=len(temps)+1 for s in sizes):
        p.error("too few or too many slots for this cone")
    if args.seconds<1:
        p.error("--seconds must be positive")
    result=solve(wires,rows,sizes,args.seconds,args.seed)
    if result is None:
        return
    cones,affine=result
    fresh=1+max(map(int,re.findall(rb"\bb(\d+)\b",raw)))
    ops=compile_ops(cones,affine,wires,out,temps,fresh)
    if mode=="ho":
        ops+=["Z q22 if b291","NEG if b291"]
    verify_emission(ops,list(rows.items()),wires,out,temps,291 if mode=="ho" else None)
    old=raw.decode("ascii").splitlines()
    if mode=="ho":
        # Includes both affine sandwiches on q11..14 and the old b291 payment.
        ops=old[:23770]+ops+old[24221:]
    # q35 mode emits only the clean-input recovery fragment, to be placed after S4.
    with args.output.open("x") as f:
        f.write("\n".join(ops)+"\n")
    print(mode, "complete HO candidate" if mode=="ho" else "q35 recovery fragment",
          "new CCX",sum(sizes),"keys verified",len(rows),"sha256",sha256(args.output.read_bytes()).hexdigest())

if __name__=="__main__":
    main()
