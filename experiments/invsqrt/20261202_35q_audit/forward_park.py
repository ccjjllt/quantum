"""Physical KMX for a scale-flag parking bridge and a one-clean-wire 03 selector.

PCs are zero-based lines in m615625. This module constructs local slices in memory.
"""
from hashlib import sha256
from pathlib import Path
import re
import sys

BASE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "20261202_tgate_carry"))
from forward import operations, step
from semantics import expected_cost, parse

SOURCE = BASE / "artifacts/20261201_breakthrough/verify_joint_m615625/invsqrt_joint_m615625.kmx"
DIGEST = "9fb854f82cf5ac48fa6c10a2db549952501b414092e26446eff9779ca005c07d"
# (constant, wire indices) of each POSITIVE factor. q32 has been XORed with r.
FACTORS = [
    (0, [28]), (0, [33]), (1, [32]),
    (0, [0,4,5,6,8,9,10,11,13,15,16,18,19,21,24,25]),
    (0, [4,5,10,12,14,15,16,17,20,24,25,26,29,31]),
    (0, [0,1,2,3,7,15,21,23,25,26]),
    (1, [1,3,5,6,8,9,14,19,21,23,29]), (1, [3,8,10,15,18,20,29]),
]
SCRATCH = [22,27,34,35]
DATA = [q for q in range(36) if q != 30 and q not in SCRATCH]
PARK = ["CX q30 q32", "HMR q30 b3100", "X q32", "CZ q26 q32 if b3100", "X q32"]


def insert(basis, x):
    while x:
        k = x.bit_length()-1
        if k not in basis:
            basis[k] = x
            return True
        x ^= basis[k]
    return False


def affine_basis():
    masks = [sum(1 << DATA.index(j) for j in js) for _,js in FACTORS]
    basis = {}
    assert all(insert(basis,v) for v in masks)
    for i in range(len(DATA)):
        if insert(basis,1<<i):
            masks.append(1<<i)
    reduce = []
    for i in range(len(DATA)):
        j = next(j for j in range(i,len(DATA)) if masks[j] >> i & 1)
        if j != i:
            masks[j],masks[i] = masks[i],masks[j]
            reduce.append(f"SWAP q{DATA[i]} q{DATA[j]}")
        for j in range(len(DATA)):
            if j != i and masks[j] >> i & 1:
                masks[j] ^= masks[i]
                reduce.append(f"CX q{DATA[i]} q{DATA[j]}")
    assert masks == [1<<i for i in range(len(DATA))]
    return reduce[::-1] + [f"X q{DATA[i]}" for i,(v,_) in enumerate(FACTORS) if v]


def and8():
    a,b,c,d = SCRATCH
    wires = DATA[:8]
    rows = []
    def prod(i,j,t):
        rows.append(f"CCX q{i} q{j} q{t}")
    def erase(i,j,t,h):
        rows.extend([f"HMR q{t} b{h}", f"CZ q{i} q{j} if b{h}"])
    for off,top,h in [(0,c,3101),(4,d,3103)]:
        u,v,w,x = wires[off:off+4]
        prod(u,v,a); prod(w,x,b); prod(a,b,top)
        erase(u,v,a,h); erase(w,x,b,h+1)
    prod(c,d,a)
    # Both immediate children are now ghosted. After their HMRs, b,c,d are free.
    rows.extend([f"HMR q{c} b3105",f"HMR q{d} b3106"])
    for off,h in [(0,3105),(4,3106)]:
        u,v,w,x = wires[off:off+4]
        rows.append(f"PUSH_CONDITION if b{h}")
        prod(u,v,b); prod(w,x,c)
        rows.append(f"CZ q{b} q{c}")
        erase(u,v,b,3107+off//2); erase(w,x,c,3108+off//2)
        rows.append("POP_CONDITION")
    return rows


def bridge(lines):
    assert lines[6477:6479] == ["CX q30 q24","HMR q30 b290"]
    assert all("q30" not in line.split() and "q32" not in line.split() for line in lines[898:6477])
    f = affine_basis()
    restore = f + and8() + f[::-1] + ["CX q22 q32","CX q22 q24","HMR q22 b290"]
    # q30 has been released by PARK at entry. Use that physical slot for logical
    # q35 inside the bridge. PARK's entering q35 is clean, as is its exit q30.
    body = lines[898:6477] + restore
    assert all("q30" not in l.split() for l in body)
    physical = [re.sub(r"\bq35\b","q30",l) for l in body]
    assert max(int(w) for l in physical for w in re.findall(r"\bq(\d+)\b",l)) == 34
    return physical,restore


def narrow_selector(lines):
    assert lines[6551] == "CCX q18 q34 q27" and lines[6573] == "CZ q18 q34 if b1702"
    assert [i for i,l in enumerate(lines) if "b1701" in l.split()] == [6567,6568]
    # Incoming q0 is borrowed dirty. Conjugating two copies of CCX(q0,q20;q24)
    # by the temporary update on q0 toggles q24 by (q19 + A*B)*q20.
    change = ["CX q21 q19","X q19","CCX q27 q19 q0","X q19","CX q21 q19","CX q19 q0"]
    return ["CCX q18 q34 q27","CX q21 q27",*change,"CCX q0 q20 q24",
            *reversed(change),"CCX q0 q20 q24","X q24","CX q21 q24","CX q21 q27",
            "HMR q27 b1702","CZ q18 q34 if b1702"]


def narrow_row(lines):
    """Replace the 03 row [6979,7051) using one clean carry slot.

    Dirty MAJ/UMA follows Cuccaro et al., quant-ph/0410184; the top direct
    carry and one clean position follow ThemBones' invsqrt_fw_c1add.py as
    archived in artifacts/20261201_breakthrough/diag_v3_err/generator_sources.txt
    at line 255559. The seven public HMR outcome columns are preserved here.
    """
    assert lines[6979:6982]==["CX q9 q15","CX q9 q10","CCX q15 q10 q22"]
    assert lines[7050]=="HMR q22 b346"
    controls=[15,16,17,18,19,20,21]
    summands=[10,11,12,13,14,26,23]
    row=[f"HMR q27 b{h}" for h in range(340,347)]
    previous=9
    stages=[]
    for j,(z,y) in enumerate(zip(controls[:6],summands[:6])):
        x=previous
        row.extend([f"CX q{z} q{y}",f"CX q{z} q{x}",f"CCX q{x} q{y} q{z}",
                    f"Z q{z} if b{340+j}"])
        stages.append((x,y,z))
        previous=z
    x,y,z=previous,summands[6],controls[6]
    row.extend([f"CX q{x} q{y}",f"CX q{x} q{z}",f"CCX q{z} q{y} q27",
                f"CX q{x} q{z}",f"CX q{x} q27","Z q27 if b346"])
    row.extend(["CX q27 q30","X q27","CCX q27 q30 q35","X q27","CX q27 q35","X q30"])
    row.extend([f"CX q{x} q27",f"CX q{x} q{z}","HMR q27 b3111",
                f"CZ q{z} q{y} if b3111",f"CX q{x} q{z}",f"CX q{z} q{y}"])
    for x,y,z in reversed(stages):
        row.extend([f"CCX q{x} q{y} q{z}",f"CX q{z} q{x}",f"CX q{x} q{y}"])
    return row+["X q9"]


def row_check(lines):
    row=narrow_row(lines)
    old=lines[6979:7051]
    qs=sorted({int(v) for line in old for v in re.findall(r"\bq(\d+)\b",line)}-{22,27})
    one=(1<<(1<<len(qs)))-1
    q=[0]*36
    for j,i in enumerate(qs):q[i]=plane(one,j)
    outputs=[*range(340,347),3111]
    # Both row bodies change data independently of outcomes. Signed phase is
    # linear in the eight coins, so these nine probes prove every coin mixture.
    for k in [None,*outputs]:
        coins={h:one if h==k else 0 for h in outputs}
        u=eval_local(old,q,coins,one); v=eval_local(row,q,coins,one)
        assert u[:2]==v[:2]
        assert all(u[2][h]==v[2][h] for h in range(340,347))
    assert all("q22" not in line.split() for line in row)
    # q35 can be remapped to the now-absent q22 for a standalone 35-wire cut.
    phys=[re.sub(r"\bq35\b","q22",line) for line in row]
    assert max(int(w) for l in phys for w in re.findall(r"\bq(\d+)\b",l))<=34
    assert expected_cost(old)["CCX"]==8 and expected_cost(row)["CCX"]==14
    print(f"PC 6979..7050: full row 8 -> 14 CCX, one clean q27, {1<<len(qs):,} data assignments x 256 coins.")


def family_check(lines):
    from random import Random
    from forward import span

    def names(rows):
        return list(dict.fromkeys(t for l in rows for t in l.split() if t[0] in "qb"))

    def renamed(rows, d):
        return [" ".join(d.get(t,t) for t in row.split()) for row in rows]

    template=lines[6979:7051]
    names0=names(template)
    body=narrow_row(lines)
    candidates={}
    for i in range(6479,9139):
        if not lines[i].startswith("CX "):
            continue
        current=lines[i:i+72]
        names1=names(current)
        d=dict(zip(names0,names1))
        if len(names0)!=len(names1) or renamed(template,d)!=current:
            continue
        # This asserts both carry roles, every data wire and coin mapping via
        # literal equality up to the bijection, not just the opcode sequence.
        assert d["q22"]=="q22" and d["q27"]=="q27"
        assert all(a[0]==b[0] for a,b in d.items())
        d["b3111"]=f"b{3120+len(candidates)}"
        assert all(d["b3111"] not in l.split() for l in lines)
        emitted=renamed(body,d)
        assert "q22" not in names(emitted)
        assert expected_cost(current)["CCX"]==8 and expected_cost(emitted)["CCX"]==14
        candidates[i]=(current,emitted,d)
    assert list(candidates)==[6797,*range(6979,8436,112)]
    rng=Random(127)
    xs=list(range(1,256))+[rng.randint(1,min(1<<k,3133452)) for k in range(1,23) for _ in range(100)]
    one=(1<<len(xs))-1
    q=[sum((x>>j&1)<<i for i,x in enumerate(xs)) for j in range(22)]+[0]*14
    ops=operations(lines)
    witness={i+12 for i in candidates}
    last_write={}
    for i,(op,a) in enumerate(ops[:max(witness)+1]):
        if i in witness:
            assert len(span([one,*q]))==37
        if i in candidates:
            for j in (22,27):
                assert last_write[j]=="HMR"
            current,emitted,d=candidates[i]
            # Check the priced checkpoint on *physical* entry witnesses, with
            # every spectator present. The last 19 instructions are exactly
            # six dirty UMA columns (CCX,CX,CX) followed by the low digit's X.
            assert [l.split()[0] for l in emitted[-19:]] == ["CCX","CX","CX"]*6+["X"]
            H=[int(d[f"b{j}"][1:]) for j in range(340,347)]+[int(d["b3111"][1:])]
            for h in [None,*H]:
                coins={k:one if k==h else 0 for k in H}
                u=eval_local(current,q,coins,one); v=eval_local(emitted,q,coins,one)
                assert u[:2]==v[:2] and all(u[2][k]==v[2][k] for k in H[:-1])
            z,_,_=eval_local(emitted[:-19],q,coins,one)
            E,M,O=[one,*q],[one,*z],[one,*v[0]]
            assert [len(span(s)) for s in [E,M,O,E+M,M+O]]==[35,35,35,43,41]
            assert z[27]==0
        if op in {"X","CX","CCX"}:last_write[a[-1]]=op
        elif op in {"SWAP","CSWAP"}:
            for j in a[-2:]:last_write[j]=op
        elif op=="HMR":last_write[a[0]]=op
        step(q,op,a,one)
    print(f"{len(candidates)} mapped 8-CCX rows including clean entries and phase/coin interfaces; +90 total.")
    print("All 15 have rank 37 at start+12 on 2,455 witnesses. The chosen MAJ checkpoint requires 8+6=14;")
    print("letting q27 retain one arbitrary column at that checkpoint gives a lower bound of 8+5=13.")


def precision_witness(lines):
    # Input pair from the historical full-domain circular-arc scan. Replay the
    # actual m615625 text and inspect all 36 wires, including spectators.
    from math import isqrt
    from semantics import run
    xs=[35416,59691]
    for pc,expected in [(10532,34),(10538,35)]:
        q,phase,rot,cbits=run(lines[:pc],xs,lambda h,i:0)
        assert [j for j,v in enumerate(q) if v in (1,2)]==[expected]
        assert all(v in (0,3) for v in cbits.values())
        assert phase==[0,0,0] and not rot
    r=[isqrt((1<<130)//x) for x in xs]
    ds=abs(((r[0]+1)>>1)-((r[1]+1)>>1))
    distance=min(ds,(1<<64)-ds)
    tolerance=sum(v>>25 for v in r)
    assert (distance,tolerance)==(22518000403108960,10342858933)
    print(f"PC10538 q35-only collision if dropped: {xs}, center distance {distance:,}, tolerance sum {tolerance:,}.")


def plane(ones,j):
    return (ones//((1<<(1<<j))+1))<<(1<<j)


def eval_local(lines, q, coins, one):
    q=q.copy(); b={}; sign=0; stack=[one]
    for l in lines:
        op,a,h=parse(l)
        on=stack[-1] & (one if h is None else b[h])
        if op=="PUSH_CONDITION":
            stack.append(on)
        elif op=="POP_CONDITION":
            stack.pop()
        elif op=="HMR":
            t,h=a
            val=coins[h]&on
            sign ^= q[t]&val
            q[t]&=~on
            b[h]=val
        elif op=="Z":
            sign ^= q[a[0]]&on
        elif op=="CZ":
            sign ^= q[a[0]]&q[a[1]]&on
        else:
            assert on==one or op=="CCX"
            if op=="CCX":
                q[a[2]]^=q[a[0]]&q[a[1]]&on
            else:
                step(q,op,a,one)
    assert stack==[one]
    return q,sign,b


def checks(lines):
    ops=operations(lines)
    physical,restore=bridge(lines)
    assert not any("b"+str(i) in l.split() for i in range(3100,3112) for l in lines)
    for i in SCRATCH:
        # Exact zero proof at the decoding point, all trajectories.
        writes = [(j,o) for j,(o,a) in enumerate(ops[:6477]) if
                  (o in {"X","CX","CCX"} and a[-1]==i) or (o=="HMR" and a[0]==i)
                  or (o in {"SWAP","CSWAP"} and i in a[-2:])]
        assert writes[-1][1]=="HMR"
    # Legal values of r and the three-factor prefilter. Before 898 the only
    # guarded data changes are nine canceling sandwiches, established by operations().
    n=1<<16; one=(1<<n)-1; low=[plane(one,j) for j in range(16)]
    limit=3133452; cases=[*range(4,16),*range(256,1024)]
    for hi in range((limit>>16)+1):
        q=low+[one if hi>>j&1 else 0 for j in range(6)]+[0]*14
        for op,a in ops[:898]:step(q,op,a,one)
        valid=((1<<min(n,limit-(hi<<16)+1))-1)&(~1 if hi==0 else one)
        r,d,b=q[30],q[26],q[32]
        assert (r&~d|d&~b|q[35])&valid==0
        assert r&valid == (sum(1<<x for x in range(4,16)) if hi==0 else 0)
        accept=q[28]&q[33]&(one^(b^r))&valid
        assert accept == (sum(1<<x for x in cases) if hi==0 else 0)
    # On the only surviving 780 rows, prove the truth function at the actual cut.
    one=(1<<len(cases))-1
    q=[sum((x>>j&1)<<i for i,x in enumerate(cases)) for j in range(22)]+[0]*14
    for op,a in ops[:6477]:step(q,op,a,one)
    r=q[30]; q[32]^=r; q[30]=0
    f=one
    for const,js in FACTORS:
        v=one if const else 0
        for j in js:v^=q[j]
        f&=v
    assert f==r==(1<<12)-1
    # Check the emitted Clifford network columns on all independent data bits.
    f=affine_basis(); symbolic=[1<<i for i in range(36)]
    for line in f:
        op,a,_=parse(line); step(symbolic,op,a,1<<36)
    for i,(const,js) in enumerate(FACTORS):
        assert symbolic[DATA[i]] == ((const<<36)^sum(1<<j for j in js))
    # All factor assignments crossed with all ten independent private coin choices.
    one=(1<<(1<<18))-1
    a=[0]*36
    for i,j in enumerate(DATA[:8]):a[j]=plane(one,i)
    coins={3101+i:plane(one,8+i) for i in range(10)}
    q,sign,_=eval_local(and8(),a,coins,one)
    f=one
    for j in DATA[:8]:f&=a[j]
    a[22]=f
    assert q==a and not sign
    assert expected_cost(restore)["CCX"]==9
    sel=narrow_selector(lines)
    one=(1<<(1<<9))-1
    q=[0]*36
    for j,i in enumerate([0,18,19,20,21,24,34]):q[i]=plane(one,j)
    coins={1701:plane(one,7),1702:plane(one,8)}
    before=eval_local(lines[6551:6574],q,coins,one); after=eval_local(sel,q,coins,one)
    assert before[:2]==after[:2] and before[2][1702]==after[2][1702]
    assert "q22" not in " ".join(sel).split()
    assert expected_cost(sel)["CCX"]==5 and expected_cost(lines[6551:6574])["CCX"]==3
    print(f"PC 898..6478: {len(physical)} physical instructions on q0..q34 following entry PARK; +9 expected CCX.")
    print("3,133,452 legal inputs prefiltered; 780 cases replayed; 262,144 AND8 data/coin assignments.")
    print("PC 6551..6573: selector 3 -> 5 CCX, one clean q27, dirty q0 restored, 512 data/coin assignments.")


if __name__=="__main__":
    raw=SOURCE.read_bytes()
    assert sha256(raw).hexdigest()==DIGEST
    lines=raw.decode().splitlines()
    checks(lines)
    row_check(lines)
    family_check(lines)
    precision_witness(lines)
