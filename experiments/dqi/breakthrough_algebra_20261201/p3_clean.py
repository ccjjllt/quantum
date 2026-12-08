"""Conservative, branch-aware affine dependence at the four zero-test cuts."""
from itertools import count
from p3_read import BLOCKS, extract
START = {18:115993070,23:117336442,30:122509846,32:123245725}
def dependencies(values):
    basis={}
    deps=[]
    for q,value in enumerate(values):
        v=value>>1
        code=1<<q
        while v:
            p=v.bit_length()-1
            if p not in basis:
                basis[p]=(v,code)
                break
            t,c=basis[p]
            v^=t
            code^=c
        else:
            deps.append((q,code))
    return deps

def inspect(n, entry,ops):
    # Starting just after the last POP that exits any block enclosing the first
    # sampled line avoids assuming the entry state of an enclosing condition.
    depth=0
    for i,op,_,_,_ in reversed([x for x in ops if x[0]<entry]):
        depth += (op=="POP")-(op=="PUSH")
    left_depth=depth
    if left_depth:
        for j,x in enumerate(ops):
            depth += (x[1]=="PUSH")-(x[1]=="POP")
            if not depth:
                ops=ops[j+1:]
                break
    state=[1<<(q+1) for q in range(900)]
    nxt=count(901)
    def fresh():
        return 1<<next(nxt)
    stack=[]
    for i,op,qs,bit,cond in ops:
        if i==START[n]:break
        if i==entry:
            assert op=="PUSH" and not stack
            # Looking at the active branch only.
            print("Entry clean",n,sum(v==0 for v in state))
            continue
        if op=="PUSH":
            stack.append(state[:])
        elif op=="POP":
            other=stack.pop()
            state=[a if a==b else fresh() for a,b in zip(state,other)]
        elif op in ("CX","X","CCX","SWAP","R","HMR","CSWAP"):
            old=[state[q] for q in qs]
            t=qs[-1]
            if op=="CX":state[t]^=old[0]
            elif op=="X":state[t]^=1
            elif op in ("R","HMR"):state[t]=0
            elif op=="SWAP":state[qs[0]],state[t]=old[1],old[0]
            elif op=="CCX":
                a,b,v=old
                prod=b if a==1 else a if b==1 or a==b else 0 if a==0 or b==0 or a^b==1 else fresh()
                state[t]^=prod
            else:raise ValueError(op)
            if cond is not None:
                for q,v in zip(qs,old):
                    if state[q]!=v:state[q]=fresh()
        else:
            assert op in ("Z","CZ","CCZ","STORE","STORE1","INVERT","NEG"),op
    assert not stack
    return state

if __name__=="__main__":
    for (_,entry,_),(n,ops) in zip(BLOCKS,extract()):
        state=inspect(n,entry,ops)
        print("ZT clean",n,[q for q,v in enumerate(state) if not v], "affine spare",len(dependencies(state)))
