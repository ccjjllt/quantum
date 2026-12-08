"""Recover the long-parked q35 value with Clifford basis changes and limited scratch."""
from itertools import chain
import json
from audit import B, expected_cost, rebase, compare, run

ROOT=B.parents[1]
TABLE=ROOT/"retire_probe_v1/retire_probe_specs.json"

def solution(version,tag):
    d=json.loads((ROOT/f"q35_sat_{version}/q35_sat_{version}_results.json").read_text())
    for batch in d.values():
        if isinstance(batch,list):
            for rec in batch:
                if isinstance(rec,dict) and rec.get("tag")==tag:
                    assert rec["status"]=="SAT"
                    return rec.get("sol",rec)
    raise KeyError(tag)

def vec(inds):
    x=0
    for j in inds:
        if j>=0:
            x ^= 1<<j
    return x

def representation(cols, x):
    piv={}
    for j,y in enumerate(cols):
        h=1<<j
        while y:
            if y.bit_length() not in piv:
                piv[y.bit_length()]=(y,h)
                break
            z,k=piv[y.bit_length()]
            y ^= z
            h ^= k
    h=0
    while x:
        if x.bit_length() not in piv:
            return None
        y,k=piv[x.bit_length()]
        x ^= y
        h ^= k
    return h

def ids(bits):
    return [i for i in range(bits.bit_length()) if bits>>i&1]

def basis_ops(rows):
    """CNOT/SWAP list taking identity to a given binary invertible linear basis."""
    n=len(rows)
    changed=rows.copy()
    ops=[]
    for i in range(n):
        p=next(j for j in range(i,n) if (changed[j]>>i)&1)
        if p!=i:
            ops.append(("SWAP",p,i))
            changed[i],changed[p]=changed[p],changed[i]
        for j in range(n):
            if j!=i and changed[j]>>i&1:
                ops.append(("CX",i,j))
                changed[j] ^= changed[i]
    return ops[::-1]

def update_ops(wires, cols, d, u, v, coin):
    # w <- w + d*(u.w)*(v.w), with both controls annihilating d.
    n=len(wires)
    assert (u&d).bit_count()%2==(v&d).bit_count()%2==0 and u and v and u!=v
    controls=[u,v]
    for j in range(n):
        mask=1<<j
        if not (mask&d).bit_count()%2:
            choices=[mask]
        else:
            pivot=d&-d
            choices=[mask^pivot]
        for c in choices:
            if representation(controls,c) is None:
                controls.append(c)
    assert len(controls)==n-1
    controls.append(d&-d)
    setup=[f"{op} q{wires[i]} q{wires[j]}" for op,i,j in basis_ops(controls)]
    forward=setup+[f"CCX q{wires[0]} q{wires[1]} q{wires[-1]}"]+setup[::-1]
    from functools import reduce
    from operator import xor
    old=[reduce(xor,(cols[i] for i in ids(h)),0) for h in controls]
    expression=representation(old[:-1],old[-1])
    if expression is None:
        return forward,forward
    # HMR of y=old_target+u*v. Repay the complete coefficient under its fresh coin.
    old_names=[wires[i] for i in ids(expression)]
    erase=[f"HMR q{wires[-1]} b{coin}",f"CZ q{wires[0]} q{wires[1]} if b{coin}"]
    erase += [f"Z q{w} if b{coin}" for w in old_names]
    erase += [f"CX q{w} q{wires[-1]}" for w in old_names]
    return forward,setup+erase+setup[::-1]

def oracle(sol, data, work, coin, output=None):
    """Reversible compute. Leave F as an affine parity of the temporary encoding."""
    gates=[(vec(p["left"]),vec(p["right"])) for p in sol["gates"]]
    f=vec(sol["out"])
    n=len(data)
    wires=data+work
    def find(stage,cols):
        mask=(1<<(n+stage))-1
        for z in [f,*chain.from_iterable(gates[stage:])]:
            if representation(cols,z&mask) is None:
                return None
        if stage==len(gates):
            return [],[],representation(cols,f)
        a,b=gates[stage]
        if output is not None and stage==len(gates)-1:
            assert output not in wires and f>>(n+stage)==1
            u,v=representation(cols,a),representation(cols,b)
            direct,_=update_ops(wires+[output],cols+[0],1<<len(wires),u,v,coin+stage)
            parity=representation(cols,f&mask)
            affine=[f"CX q{wires[i]} q{output}" for i in ids(parity)]
            if -1 in sol["out"]:
                affine.append(f"X q{output}")
            return affine+direct,[],0
        for d in sorted(range(1,1<<len(cols)),key=int.bit_count):
            # Append one syndrome coordinate to solve the two parity constraints simultaneously.
            augmented=[x | ((d>>i&1)<<24) for i,x in enumerate(cols)]
            u=representation(augmented,a)
            v=representation(augmented,b)
            if u is None or v is None: continue
            nxt=[x ^ ((d>>i&1)<<(n+stage)) for i,x in enumerate(cols)]
            tail=find(stage+1,nxt)
            if tail is not None:
                ops,back,p=tail
                fwd,undo=update_ops(wires,cols,d,u,v,coin+stage)
                return fwd+ops,back+undo,p
        return None
    answer=find(0,[1<<i for i in range(n)]+[0]*len(work))
    assert answer is not None,(len(gates),len(work))
    ops,undo,m=answer
    return ops,undo,[wires[i] for i in ids(m)],(output is None and -1 in sol["out"])

def parity_wires(ws,compl):
    p=ws[0]
    ops=[f"CX q{j} q{p}" for j in ws[1:]]
    if compl: ops.append(f"X q{p}")
    return p,ops

def recovery():
    # Allocate the output on q22; q27 and q34 start clean. q35 is absent.
    pred=[15,16,17,18,19,20,21,30]
    H=pred[:6]+pred[7:]
    R=pred[:5]+pred[7:]
    dst=22
    rows=[]
    ops,undo,_,_=oracle(solution("v2","H1_k4"),H,[27,34],4020,output=dst)
    rows+=ops+undo
    for j,tag in enumerate(["RH1_Q00_k4","RH1_Q01_k3"]):
        # Enable (~b6)&(~b5) or (~b6)&b5.
        flip=["X q21"]+([] if j else ["X q20"])
        if not j: rows+=flip+["CCX q20 q21 q34"]+flip[::-1]
        ops,undo,ws,compl=oracle(solution("v3",tag),R,[27,34] if j else [27],4030+10*j)
        p,lin=parity_wires(ws,compl)
        if j:
            mux=flip+["CCX q20 q21 q0",f"CCX q0 q{p} q{dst}"]*2+flip[::-1]
        else:
            mux=[f"CCX q34 q{p} q{dst}"]
        rows+=ops+lin+mux+lin[::-1]+undo
        h=4000+j
        if not j: rows+=flip+[f"HMR q34 b{h}",f"CZ q20 q21 if b{h}"]+flip[::-1]
    return rows

def verify():
    parent,ported,pc=rebase()
    assert parent[12088]=="X q35" and parent[20515]=="CX q35 q30"
    assert all("q35" not in l.split() for l in parent[12089:20515])
    assert all(set(l.split()).isdisjoint({"b4000","b4002"}) for l in parent)
    lut=json.loads(TABLE.read_text())["q35_at_20559"]
    assert lut["support"]==[15,16,17,18,19,20,21,30]
    ops=recovery()
    assert expected_cost(ops)=={"CCX":22}
    # Seed the 8 physical inputs from q0..q7 and use q8 as independent dirty lender.
    wires=lut["support"]
    from itertools import product
    import re
    remap={s:i for i,s in enumerate(wires)}
    remap.update({0:8,22:22,27:27,34:34})
    local=[re.sub(r"\bq(\d+)\b",lambda m:f"q{remap[int(m[1])]}",l) for l in ops]
    xs=[x | (dirty<<8) for dirty,x in product(range(2),lut["uk"])]
    expect={x:y for x,y in zip(lut["uk"],lut["ut"])}
    mask=sum(expect[x&255]<<i for i,x in enumerate(xs))
    # Basis values are independent of the coins. Every measured-phase term is linear
    # in one fresh coin; singleton tapes prove equality for all combinations.
    coins=[int(l.split()[2][1:]) for l in local if l.startswith("HMR")]
    assert len(coins)==len(set(coins)) and all(" if " not in l or l.startswith(("Z ","CZ ")) for l in local)
    for active in [None,*coins]:
        q,phase,rot,_=run(local,xs,lambda h,i:-int(h==active))
        for j in range(9):
            assert q[j]==sum((x>>j&1)<<i for i,x in enumerate(xs))
        assert q[22]==mask and q[27]==q[34]==0 and phase==[0,0,0] and not rot
    # Width-35 block with q35 held on physical q22 at *both* interfaces.
    # q22 is free at each conceptual boundary; q35 is absent in the intervening program.
    i,j=pc.index(12089),pc.index(20515)
    body=["HMR q22 b4002"]+ported[i:j]+ops+["Z q22 if b4002","CX q22 q30"]
    assert all("q35" not in l.split() for l in body)
    assert expected_cost(ops+["Z q22 if b4002"])==expected_cost(ops)
    # Free swaps in this comparison convert between the 36-wire reference and
    # compact interface. Neither comparison swap is part of the 35-wire block.
    composed=ported[:i]+["SWAP q22 q35"]+body+["SWAP q22 q35"]+ported[j+1:]
    compare(ported,composed)
    print(f"35Q parking [12089,20516): 191 care keys x 2 dirty values x {2**len(coins)} private coin combinations, 22 CCX.")
    return body

if __name__=="__main__":
    verify()
