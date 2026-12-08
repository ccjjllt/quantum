"""Exact literal KMX window check of the rank-eight tail, without a verifier.

A basis bit indexes all assignments of raw q2..19 and F1. q0, q1, q20
and q21 are spectators after the specified incoming terms have been paid.
Nine legacy data-measurement results select the 512 adaptive branches.
All legacy incoming and auxiliary measurement signs are independent
symbolic coefficients, including every fresh helper coin at each use.
"""
from hashlib import sha256
from itertools import product
from tail_rank8 import LO, HI, PREPAID, PIN, SOURCE, edits
from tail_compressed import parse

INCOMING = (15,16,17,470,501,520,526,528,1618)
FLAG = (32,33,28,26,29,25,31,27,22,24)


def jumps(ops):
    out={}
    stack=[]
    for i,(op,*_) in enumerate(ops):
        if op=="PUSH_CONDITION":
            stack.append(i)
        if op=="POP_CONDITION":
            out[stack.pop()]=i+1
    assert not stack
    return out


def inputs():
    n=1<<19
    one=(1<<n)-1
    p=[(one//(1+(1<<(1<<j))))<<(1<<j) for j in range(19)]
    q=[0]*36
    q[2:20]=p[:18]
    q[32]=p[18]
    for j in range(2,11):
        low=22-2*j
        q[FLAG[j-1]]=q[FLAG[j-2]] & ~(q[low]|q[low+1])
    new=q[:]
    new[33]^=new[24]
    new[28]^=new[22]
    new[29]^=new[31]
    new[24]=new[22]=new[31]=0
    return one,q,new


def eval_ops(ops, skip, initial, one, tape):
    q=initial[:]
    # 1 denotes the constant coefficient. Other bits denote independent coins.
    bits={k:1<<k for k in INCOMING}
    phase={}
    written=set()
    fresh=4000
    charged=0
    def sign(mask,value):
        while mask:
            bit=mask&-mask
            mask^=bit
            phase[bit]=phase.get(bit,0)^value
    i=0
    while i<len(ops):
        op,w,b,guard=ops[i]
        active=1 if guard is None else bits.get(guard,0)
        if op=="PUSH_CONDITION":
            assert active in (0,1)
            i=(i+1 if active else skip[i])
            continue
        i+=1
        if not active or op=="POP_CONDITION":
            continue
        if op=="BIT_INVERT":
            bits[b]=bits.get(b,0)^active
        elif op in {"Z","CZ","CCZ","NEG"}:
            m=one
            for j in w:
                m &= q[j]
            sign(active,m)
            if op=="CCZ":
                assert active==1
                charged+=1
        else:
            assert active==1
            if op=="X":
                q[w[0]]^=one
            elif op=="CX":
                q[w[1]]^=q[w[0]]
            elif op=="CCX":
                q[w[2]]^=q[w[0]]&q[w[1]]
                charged+=1
            else:
                assert op=="HMR"
                if 1619<=b<=1627:
                    bits[b]=(tape>>(b-1619))&1
                elif 2115<=b<=2123:
                    bits[b]=1<<b
                else:
                    assert b in (3100,3101)
                    bits[b]=1<<fresh
                    fresh+=1
                if b<3000:
                    assert b not in written
                    written.add(b)
                sign(bits[b],q[w[0]])
                q[w[0]]=0
    assert written==set(range(1619,1628))|set(range(2115,2124))
    return q, {b:v for b,v in bits.items() if b<3000}, {b:v for b,v in phase.items() if v}, charged


def verify(lines):
    assert [lines[i] for i in sorted(PREPAID)]==[
        "CZ q22 q3 if b520","CZ q24 q1 if b526","CZ q24 q0 if b528","CZ q24 q1 if b528"]
    old=parse([lines[i] for i in range(LO,HI) if i not in PREPAID])
    block=edits(lines)[LO]
    new=parse(block)
    old_jump,new_jump=jumps(old),jumps(new)
    one,entry,encoded=inputs()
    costs=[0,0]
    for tape in range(512):
        left=eval_ops(old,old_jump,entry,one,tape)
        right=eval_ops(new,new_jump,encoded,one,tape)
        assert left[:3]==right[:3],tape
        costs[0]+=left[3]
        costs[1]+=right[3]
    assert costs==[2304,3648],costs
    print(f"Confirmed {len(block)} instructions, {2**19:,} physical input patterns per tape, "
          f"512 tapes, all 36 wires and all independent phase coefficients; charged gates {costs}.")
    return block


if __name__=="__main__":
    raw=SOURCE.read_bytes()
    assert sha256(raw).hexdigest()==PIN
    verify(raw.decode("ascii").splitlines())

