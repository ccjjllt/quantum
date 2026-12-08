"""Lower conditional recomputed-AND phase gadgets on their exact parent windows."""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
from random import Random
from semantics import parse, run


def clean_flags(lines, checks):
    """Conservative may-be-dirty analysis for every measurement branch.

    Any possible X/CX/CCX write marks its target dirty. Only an actual reset
    proves it clean again. A reduced Boolean decision diagram computes the
    classical guards exactly, including writes skipped on inactive branches.
    """
    nodes = [(-1,0,0),(-1,1,1)]
    @lru_cache(None)
    def node(v,a,b):
        if a == b:
            return a
        nodes.append((v,a,b))
        return len(nodes)-1
    @lru_cache(None)
    def apply(op,a,b):
        if a>b:
            return apply(op,b,a)
        if a<2 and b<2:
            return (a & b) if op=="and" else (a | b) if op=="or" else (a ^ b)
        if a==b:
            return 0 if op=="xor" else a
        if a==0:
            return 0 if op=="and" else b
        if a==1 and op!="xor":
            return b if op=="and" else 1
        i,x,y=nodes[a]
        j,u,v=nodes[b]
        k=max(i,j)
        if i<k:
            x=y=a
        if j<k:
            u=v=b
        return node(k,apply(op,x,u),apply(op,y,v))
    dirty=[1]*22+[0]*14
    bits=defaultdict(int)
    stack=[1]
    result={}
    for pc,line in enumerate(lines):
        op,a,b=parse(line)
        on=stack[-1] if b is None else apply("and",stack[-1],bits[b])
        if pc in checks:
            t,always_reset=checks[pc]
            result[pc]=dirty[t]==0 if always_reset else apply("and",dirty[t],on)==0
        if op=="PUSH_CONDITION":
            stack.append(on)
        elif op=="POP_CONDITION":
            stack.pop()
        elif op in {"BIT_STORE0","HMR"}:
            off=apply("xor",1,on)
            h=a[-1]
            bits[h]=apply("and",off,bits[h])
            if op=="HMR":
                bits[h]=apply("or",bits[h],apply("and",on,node(pc,0,1)))
                dirty[a[0]]=apply("and",off,dirty[a[0]])
        elif op=="BIT_INVERT":
            bits[a[0]]=apply("xor",on,bits[a[0]])
        elif op in {"X","CX","CCX","SWAP","CSWAP"}:
            for t in (a[-2:] if op in {"SWAP","CSWAP"} else a[-1:]):
                dirty[t]=apply("or",dirty[t],on)
    return result


def gadgets(lines):
    ops=[parse(l) for l in lines]
    for i,(op,a,g) in enumerate(ops):
        if op!="CCX" or g is None or i+19>=len(lines):
            continue
        A,B,t=a
        # A,B here are the wire labels at the product gate. The preceding
        # two CXs encode A=u XOR c and B=v XOR u (with u,v entry wires).
        if ops[i+3][0]!="CX" or ops[i+5][0]!="CX":
            continue
        c=ops[i+3][1][0]
        d,e=ops[i+5][1]
        if len({A,B,c,d,e,t})!=6:
            continue
        sig=[
            ("CX",[A,B],None),("CX",[c,A],None),
            ("CCX",[A,B,t],g),("CX",[c,A],None),("CX",[A,B],None),
            ("CX",[c,t],g),("Z",[t],g),("CX",[d,e],None),("CX",[t,d],None),
            ("CZ",[d,e],g),("CX",[t,d],None),("CX",[d,e],None),("CX",[c,t],g),
            ("CX",[A,B],None),("CX",[c,A],None)]
        if ops[i-2:i+13]!=sig:
            continue
        always=ops[i+13][0]=="HMR"
        hp=i+13 if always else i+14
        if ops[hp][0]!="HMR":
            continue
        h=ops[hp][1][1]
        hmr=("HMR",[t,h],None)
        push=("PUSH_CONDITION",[],g)
        end=[hmr,push] if always else [push,hmr]
        end += [("CZ",[A,B],h),("POP_CONDITION",[],None),("CX",[c,A],None),("CX",[A,B],None)]
        if ops[i+13:i+19]==end:
            yield i,(A,B,t,c,d,e),g,h,always


def compile_leaf(ws,g):
    # On a clean target, write a=u XOR c, b=v XOR u, l=1 XOR d XOR e.
    # Old sign is g*[d*(d XOR e) XOR c*l XOR a*b*l].
    u,v,t,c,d,e=ws
    return [f"PUSH_CONDITION if b{g}",f"Z q{d}",f"CZ q{d} q{e}",
            f"CX q{d} q{e}",f"X q{e}",f"CZ q{c} q{e}",
            f"CX q{u} q{v}",f"CX q{c} q{u}",f"CCZ q{u} q{v} q{e}",
            f"CX q{c} q{u}",f"CX q{u} q{v}",f"X q{e}",f"CX q{d} q{e}",
            "POP_CONDITION"]


def verify_local(original,repl,ws,g,h):
    # Renumber local data below q22 so each input can be initialized. The
    # previous abstract interpretation certifies t=0 on the active branch.
    import re
    ids={w:k for k,w in enumerate(ws)}
    def rename(seq):
        return [re.sub(r"\bq(\d+)\b",lambda m:f"q{ids[int(m[1])]}",s) for s in seq]
    free=[j for j in range(len(ws)) if j!=2]
    xs=[sum(bit<<j for j,bit in zip(free,values)) for values in product((0,1),repeat=len(free))]
    for enabled,outcome in product((0,1), repeat=2):
        setup=[f"BIT_INVERT b{g}"] if enabled else []
        tape=lambda bit,instance: ((1<<len(xs))-1) if outcome and bit==h else 0
        left=run(setup+rename(original),xs,tape)
        right=run(setup+rename(repl),xs,tape)
        assert left[:3]==right[:3]
        assert {k:v for k,v in left[3].items() if k!=h and v}=={k:v for k,v in right[3].items() if k!=h and v}
    # If g=0 a conditionally-reset source can have arbitrary dirty t.
    # Only cancelling pairs of unconditional CX gates survive in that case.
    if len(original)==21 and original[15].startswith("PUSH_CONDITION"):
        xs=[v|(1<<2) for v in xs]
        assert run(rename(original),xs,lambda h,i:0)[:3]==run(rename(repl),xs,lambda h,i:0)[:3]


def norm_entry_clean(lines):
    # Propagate exact GF(2) ANFs from the last reset, with all other wires free.
    assert lines[33874]=="HMR q35 b2114"
    q=[{1<<j} for j in range(36)]
    q[35]=set()
    for line in lines[33875:34463]:
        op,a,b=parse(line)
        if op in {"Z","CZ","BIT_INVERT"}:
            continue
        assert b is None
        if op=="X":
            q[a[0]]^={0}
        elif op=="CX":
            q[a[1]]^=q[a[0]]
        elif op=="HMR":
            q[a[0]]=set()
        elif op=="SWAP":
            u,v=a
            q[u],q[v]=q[v],q[u]
        elif op=="CSWAP":
            c,u,v=a
            delta=set()
            for x in q[c]:
                for y in q[u]^q[v]:
                    delta.symmetric_difference_update([x|y])
            q[u]^=delta
            q[v]^=delta
        else:
            raise ValueError(line)
    return not q[35]


def edits(lines,exclude=()):
    found=list(gadgets(lines))
    clean=clean_flags(lines,{i:(ws[2],always) for i,ws,g,h,always in found})
    uses=Counter(tok for line in lines for tok in line.split() if tok.startswith("b"))
    result={}
    accepted=[]
    for i,ws,g,h,always in found:
        lo,hi=i-2,i+19
        if not clean[i] or any(lo<=p<hi for p in exclude):
            continue
        assert uses[f"b{h}"]==2
        replacement=compile_leaf(ws,g)
        verify_local(lines[lo:hi],replacement,ws,g,h)
        result[lo]=replacement
        for pc in range(lo+1,hi):
            result[pc]=[]
        accepted.append(i)
    # Two early rows use a common XOR mask on the two product inputs.
    extra=[]
    for i in (12555,12585):
        _,(a,b,t),g=parse(lines[i])
        _,(c,_),_=parse(lines[i-2])
        _,(d,e),_=parse(lines[i+6])
        h=parse(lines[i+14])[1][1]
        ab=[f"CX q{c} q{a}",f"CX q{c} q{b}"]
        paid=ab+[f"CCX q{a} q{b} q{t}"]+ab[::-1]+[f"CX q{a} q{t}",f"Z q{t}",
             f"CX q{d} q{t}",f"CX q{d} q{e}",f"CZ q{t} q{e}",f"CX q{d} q{e}",
             f"CX q{d} q{t}",f"CX q{a} q{t}"]+ab
        before=[l+f" if b{g}" for l in paid]+[f"PUSH_CONDITION if b{g}",f"HMR q{t} b{h}",
             f"CZ q{a} q{b} if b{h}","POP_CONDITION"]+[l+f" if b{g}" for l in ab[::-1]]
        assert lines[i-2:i+19]==before and uses[f"b{h}"]==2
        extra.append((i,t))
        r=[f"PUSH_CONDITION if b{g}",f"Z q{d}",f"CZ q{d} q{e}",f"CX q{d} q{e}",
           f"X q{e}",f"CZ q{a} q{e}"]+ab+[f"CCZ q{a} q{b} q{e}"]+ab[::-1]+[
           f"X q{e}",f"CX q{d} q{e}","POP_CONDITION"]
        verify_local(before,r,(a,b,t,c,d,e),g,h)
        result[i-2]=r
        for pc in range(i-1,i+19):
            result[pc]=[]
    assert all(clean_flags(lines,{i:(t,False) for i,t in extra}).values())
    # Terminal unary-flag erasures. Each target is reset just before the next row.
    norm=[]
    ncheck={}
    for g in range(1619,1628):
        i=next(p for p,l in enumerate(lines) if l.startswith("CCX ") and l.endswith(f" if b{g}"))
        h=2115+g-1619
        _,(a,b,t),_=parse(lines[i])
        _,(c,u),_=parse(lines[i+1])
        assert t==u==35 and lines[i+1:i+6]==[f"CZ q{c} q35",f"HMR q35 b{h}",f"PUSH_CONDITION if b{g}",f"CZ q{a} q{b} if b{h}","POP_CONDITION"]
        assert uses[f"b{h}"]==2
        ncheck[i]=(35,True)
        norm.append((i,a,b,c,g,h))
    flags=clean_flags(lines,ncheck)
    assert norm_entry_clean(lines) and all(flags[i] for i in list(ncheck)[1:])
    for i,a,b,c,g,h in norm:
        r=[f"CCZ q{a} q{b} q{c} if b{g}"]
        verify_local(lines[i:i+6],r,(a,b,35,c),g,h)
        result[i]=r
        for pc in range(i+1,i+6):
            result[pc]=[]
    print(f"Ancilla-free phase payments: {len(accepted)+len(extra)} divider leaves, plus {len(norm)} unary flags.")
    return result
