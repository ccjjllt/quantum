"""Measurement-tape decision diagrams for two exact late-divider input witnesses."""
from functools import lru_cache
from pathlib import Path
import re

SOURCE = Path("artifacts/20261201_breakthrough/verify_joint_m565625/invsqrt_joint_m565625.kmx")
def parse(lines):
    ops = []
    for line in lines:
        body, _, guard = line.partition(" if ")
        op, *operands = body.split()
        if op not in {"PUSH_CONDITION","POP_CONDITION","HMR","BIT_INVERT","BIT_STORE0","X","CX","CCX","CSWAP","SWAP"}:
            continue
        args = tuple(int(x[1:]) for x in operands)
        ops.append((op,args,int(guard[1:]) if guard else None))
    return ops

def state(ops, inputs, mask):
    # Branch-valued words have an exact decision graph over measurement tape.
    # Leaves are bit planes over computational-basis inputs.
    nodes = []
    @lru_cache(None)
    def leaf(v):
        nodes.append((-1,v,v))
        return len(nodes)-1
    @lru_cache(None)
    def node(var, low, high):
        if low==high:
            return low
        nodes.append((var,low,high))
        return len(nodes)-1
    zero,one=leaf(0),leaf(mask)
    @lru_cache(None)
    def calc(op,a,b):
        if a>b:
            return calc(op,b,a)
        if a==zero: return b if op=="xor" else zero
        if a==b: return zero if op=="xor" else a
        if a==one and op=="and": return b
        j,x,y=nodes[a]
        k,s,t=nodes[b]
        v=max(j,k)
        if v<0:
            return leaf(x^s if op=="xor" else x&s)
        if j<v: x=y=a
        if k<v: s=t=b
        return node(v,calc(op,x,s),calc(op,y,t))
    q=list(map(leaf,inputs))+[zero]*14
    bits={}
    stack=[one]
    for i,(op,args,b) in enumerate(ops):
        g=stack[-1] if b is None else calc("and",stack[-1],bits.get(b,zero))
        if op=="PUSH_CONDITION": stack.append(g)
        elif op=="POP_CONDITION": stack.pop()
        elif op=="BIT_INVERT": bits[args[0]]=calc("xor",bits.get(args[0],zero),g)
        elif op=="BIT_STORE0": bits[args[0]]=calc("and",bits.get(args[0],zero),calc("xor",one,g))
        elif op=="HMR":
            j,h=args
            # Fresh outcome per physical measurement, written only on the enabled histories.
            new=calc("and",g,node(i,zero,one))
            old=bits.get(h,zero)
            if old: new=calc("xor",new,calc("and",calc("xor",g,one),old))
            bits[h]=new
            q[j]=calc("and",q[j],calc("xor",one,g))
        elif op in ("X","CX","CCX"):
            for j in args[:-1]: g=calc("and",g,q[j])
            q[args[-1]]=calc("xor",q[args[-1]],g)
        elif op in ("SWAP","CSWAP"):
            x,y=args[-2:]
            if op=="CSWAP": g=calc("and",g,q[args[0]])
            d=calc("and",g,calc("xor",q[x],q[y]))
            q[x]=calc("xor",q[x],d)
            q[y]=calc("xor",q[y],d)
    if any(nodes[word][0] >= 0 for word in q):
        raise ValueError("State depends on the measurement tape at this cut")
    return [nodes[word][1] for word in q]


def cache_collision(lines):
    inputs = [1, 65536]
    values = [sum(((x >> j) & 1) << i for i,x in enumerate(inputs)) for j in range(22)]
    words = state(parse(lines[:29832]), values, 3)
    collision = sum((((w & 1) if j != 29 else 0) << j) for j,w in enumerate(words))
    assert words[29] == 1 and all(w in (0, 3) for j,w in enumerate(words) if j != 29)
    return inputs, hex(collision)

