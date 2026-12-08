"""Compile the restricted rank-seven InvNorm decoder and exact endpoint sign taps.

build_decoder returns the five groups used by generate.build_decoder.
candidate_bytes takes an independently synthesized prepaid erasure tail.
All numbering is zero-based on the pinned m615625.
"""
from hashlib import sha256
from argparse import ArgumentParser
import gc

from decoder import BITS, FLAG, F, ONE, SOURCE, PIN, block, toggle, encode, basis_inputs
from decoder import inverse_reachability

NORMALS=(0x50a,0x30c,0xaa,0x5a)
PRODUCTS=((682,240),(1638,1530))
A,B,C=1084,1592,1952
GOAL=[F[0],A,B,F[3],C,0,0,F[7],0,0]
NETWORKS=(
    (((0,2),(1,3),(0,1),(2,3)),
     (0,13,3,14,0,13,3,14,0,13,3),((4,6,8,10),(5,7,9,11))),
    (((0,1),(1,2),(0,2)),(0,6,5,0,6,5,0,3,5,0,3),((0,2,35),(1,3,35))),
    (((0,1),(1,2),(2,4),(0,3),(0,4),(1,4),(2,3)),
     (0,86,60,106,89,0,101,60,11,93,55),((12,14,16,18,35),(13,15,17,19,35))),
)


def conjugate(lane):
    """CNOT/SWAP realization of the invertible cyclic filter g=26."""
    n=len(lane)
    rows=[sum(1<<((i+j)%n) for j in (1,3,4)) for i in range(n)]
    reductions=[]
    for i in range(n):
        pivot=next(k for k in range(i,n) if rows[k]>>i & 1)
        if pivot!=i:
            rows[pivot],rows[i]=rows[i],rows[pivot]
            reductions.append(f"SWAP q{lane[pivot]} q{lane[i]}")
        for j in range(n):
            if j!=i and rows[j]>>i&1:
                rows[j]^=rows[i]
                reductions.append(f"CX q{lane[i]} q{lane[j]}")
    assert rows==[1<<i for i in range(n)]
    return reductions[::-1]


def tap_rows(regs,values,at_output):
    rows=[]
    def tap(h,mask,j):
        gates=toggle(mask,23,regs,values)
        rows.extend(gates+[f"CZ q23 q{j} if b{h}"]+gates[::-1])
    def p(h,j):
        if at_output:
            tap(h,A,j)
        else:
            for mask,k in ((A,j+4),(B,j+6),(F[3],j+8),(C,j+10)):
                tap(h,mask,k)
    for j,h in ((0,528),(1,528),(1,526),(1,520)):
        p(h,j)
    for j in ((1,3) if at_output else (17,19)):
        tap(520,F[7],j)
    return rows


def shifted_rows(lines,regs,values):
    banks=[]
    for edges,words,lanes in NETWORKS:
        masks=[sum(((word>>i)&1)<<e for e,word in enumerate(words)) for i in range(len(edges))]
        assert all(not ((m&z).bit_count()&1) for m in masks for z in NORMALS)
        lane_programs=[]
        for lane in lanes:
            program=[]
            twist=conjugate(lane) if len(lane)==5 else []
            for i,((a,b),m) in enumerate(zip(edges,masks)):
                setup=toggle(m,23,regs,values)
                row=setup+[f"CSWAP q23 q{lane[a]} q{lane[b]}"]+setup[::-1]
                if i==0:row=twist+row
                if i==len(edges)-1:row+=twist[::-1]
                program.append(row)
            lane_programs.append(program)
        if len(lanes[0])==4:
            banks.extend(row for pair in zip(*lane_programs) for row in pair)
        else:
            banks.extend(row for lane in lane_programs for row in lane)
    iterator=iter(banks)
    out=[]
    for line in lines[33918:34446]:
        if line.startswith("CSWAP "):
            out+=next(iterator)
        elif line.split()[-1]!="q23":
            out.append(line)
        else:
            assert line.startswith(("CX ","X "))
    assert next(iterator,None) is None
    return out


def decoder_header():
    regs=FLAG[:4]
    values=BITS.copy()
    ops=[]
    for target,(a,b) in zip(FLAG[4:],PRODUCTS):
        u,v=toggle(a,23,regs,values),toggle(b,34,regs,values)
        ops+=u+v+[f"CCX q23 q34 q{target}"]+v[::-1]+u[::-1]
        regs=regs+[target]
        values=values+[a&b]
    return ops,regs,values


def build_decoder(lines,goal=GOAL):
    head,regs,values=decoder_header()
    u=toggle(F[0],23,regs,values)
    shift=u+lines[33886:33908]+u[::-1]+shifted_rows(lines,regs,values)
    finish=encode(FLAG,values+[0]*4,list(zip(FLAG,goal)))
    return head,tap_rows(regs,values,False),shift,tap_rows(regs,values,True),finish


def candidate_bytes(raw,tail,goal=GOAL):
    """Compose a supplied prepaid tail covering parent [34477,34591)."""
    assert sha256(raw).hexdigest()==PIN
    lines=raw.decode("ascii").splitlines()
    stages=build_decoder(lines,goal)
    result=lines[:33870]+[l for stage in stages for l in stage]+list(tail)+lines[34591:]
    return ("\n".join(result)+"\n").encode("ascii")


def check_restricted_transfer(lines):
    # Reverse the literal switch window from the entire legal raw output subspace.
    old=lines[33918:34446]
    _,regs,values=decoder_header()
    changed=shifted_rows(lines,regs,values)
    raw_count=0
    for e in range(11):
        width=22-2*e
        words=[0]+[1<<j for j in range(width)]
        one=(1<<len(words))-1
        q=[sum(((x>>j)&1)<<i for i,x in enumerate(words)) for j in range(22)]+[0]*14
        alt=q.copy()
        for wire,m in zip(FLAG,(1,2,4,8,3,5,6,7,9,10)):
            q[wire]=one if e&m==m else 0
        for wire,v in zip(regs,values):
            alt[wire]=one if v>>e&1 else 0
        p,_=block(old[::-1],q,one)
        s,_=block(changed[::-1],alt,one)
        assert all(p[i]==s[i] for i in range(36) if i not in FLAG)
        assert all(p[i]==q[i] and s[i]==alt[i] for i in FLAG)
        raw_count+=len(words)
    assert raw_count==143
    print("Reversed physical switch networks matched 132 legal raw basis columns plus eleven zeros.")


def check_physical(lines):
    head,l,shift,r,finish=build_decoder(lines)
    prefix=inverse_reachability.parse(lines[:33870])
    one,low=basis_inputs(12)
    stop=3_133_452
    for start in range(0,stop+1,4096):
        raw=low+[one if start>>j&1 else 0 for j in range(12,22)]
        live=(1<<min(4096,stop-start+1))-1
        if start==0:live^=1
        entry=inverse_reachability.state(prefix,raw,one)
        old,oldphase=block(lines[33870:34477],entry,one)
        before,_=block(head,entry,one)
        out,phase=block(shift,before,one)
        final,_=block(finish,out,one)
        assert all(not (entry[i]&live) for i in range(22,36) if i not in FLAG[:4])
        assert all(not ((x^y)&live) for x,y in zip(old[:22],raw))
        for k,w in enumerate(FLAG,1):
            n=max(0,min(4096,(1<<(22-2*k))-start))
            assert not ((old[w]^((1<<n)-1))&live)
        for j,w in enumerate(FLAG[:4]):
            code=0
            for e,flag in enumerate(FLAG,1):
                if ((e^(e-1))>>j)&1:code^=old[flag]
            assert not ((entry[w]^code)&live)
        for j,wire in enumerate(FLAG):
            bits=GOAL[j]
            expected=one if bits&1 else 0
            for k,flag in enumerate(FLAG,1):
                if ((bits>>k)^(bits>>(k-1)))&1:
                    expected^=old[flag]
            assert not ((final[wire]^expected)&live)
        assert all(not ((old[i]^final[i])&live) for i in range(36) if i not in FLAG)
        assert set(oldphase)==set(phase)=={"b2113","b2114"}
        assert all(not ((oldphase[k]^phase[k])&live) for k in phase)
        early_data,early=block(l,before,one)
        late_data,late=block(r,out,one)
        assert early_data==before and late_data==out
        target={"b520":old[22]&old[3],"b526":old[24]&old[1],"b528":old[24]&(old[0]^old[1])}
        assert not (old[24]&old[3]&live)
        assert all(not ((early[k]^late[k]^target[k])&live) for k in target)
        if start%(4096*12)==0:gc.collect()
    print("All 3,133,452 legal inputs matched on 36 encoded wires, both HMR coefficients and three endpoint payments, with all prefix tapes.")


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--physical",action="store_true")
    args=ap.parse_args()
    raw=SOURCE.read_bytes()
    assert sha256(raw).hexdigest()==PIN
    lines=raw.decode("ascii").splitlines()
    check_restricted_transfer(lines)
    body=[op for stage in build_decoder(lines) for op in stage]
    assert sum(op.startswith("CCX ") for op in body)==3
    assert sum(op.startswith("CSWAP ") for op in body)==28
    assert sum(op.startswith("HMR ") for op in body)==2
    print("Decoder block has two selector CCXs, one data CCX, 28 CSWAP and two original HMR.")
    if args.physical:check_physical(lines)


if __name__=="__main__":
    main()
