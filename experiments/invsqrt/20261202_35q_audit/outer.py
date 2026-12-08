"""35-wire implementations of the m615625 forward and inverse normalizers.

PCs refer to zero-based physical lines in the pinned, unmodified parent.
Run as a script for exhaustive prefix support checks and a sampled composition.
All constructed KMX is kept in memory.
"""
from collections import Counter
from functools import reduce
from pathlib import Path
import re
import sys

from audit import B, SHA, rebase

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "20261202_tgate_carry"))
from semantics import compare, parse

PACK_COIN = "b2600"


def rename(line, source, dest):
    return re.sub(rf"\bq{source}\b", f"q{dest}", line)


def outer_prefix(parent):
    """Return the full 35Q prefix, declarations included, ending before parent 898."""
    assert all(PACK_COIN not in row.split() for row in parent)
    assert parent[218] == "HMR q22 b8" and parent[400] == "HMR q22 b9"
    assert all("q22" not in s.split() for s in parent[219:341]+parent[401:637])
    assert all(set(s.split()).isdisjoint({"q25","q28","q31"}) for s in parent[336:401])
    assert all("q14" not in s.split() for s in parent[637:803])
    assert all("q35" not in s.split() for s in parent[:286]+parent[803:898])
    rows = []
    for i,line in enumerate(parent[:898]):
        if i == 336:
            # a=q25, b=q28, c=q31 form a nested thermometer set.
            # w=a+b+c and b give c=w*b, so the HMR sign is Clifford.
            rows += ["CX q28 q25", "CX q31 q25", f"HMR q31 {PACK_COIN}",
                     f"CZ q25 q28 if {PACK_COIN}", "SWAP q22 q31"]
        if i == 401:
            # Parent 400 cleared physical q22. Bring the old q35 back there.
            rows += ["SWAP q22 q31", "CCX q25 q28 q31", "CX q31 q25", "CX q28 q25"]
        if 286 <= i < 637:
            line = rename(line,35,31 if 336 <= i < 401 else 22)
        elif 637 <= i < 803:
            line = rename(line,35,14)
        rows.append(line)
    assert all("q35" not in s.split() for s in rows)
    return rows


def outer_suffix(parent, rows, pcs):
    """Return the full 07a+07b on q0..q34, with all names canonical at exit."""
    assert parent[32886] == "HMR q30 b2060" and parent[32893] == "HMR q35 b2061"
    assert all("q30" not in s.split() for s in parent[32887:])
    assert all("q35" not in s.split() for s in parent[32894:32988])
    assert len(rows) == len(pcs)
    tail = [s for s,p in zip(rows,pcs) if p >= 32988]
    assert all("q30" not in s.split() for s in tail)
    return [rename(s,35,30) for s in tail]


def exhaustive_prefix(parent):
    """Propagate all legal inputs. Paired guarded value changes cancel on every tape."""
    num = 3133453
    one = (1 << num)-1
    valid = one-1   # discard input zero
    def col(j):
        pattern = (bytes(([0xaa,0xcc,0xf0][j],)) if j < 3 else
                   bytes(1 << (j-3)) + bytes([255])*(1 << (j-3)))
        length = (num+7)//8
        return int.from_bytes((pattern*((length+len(pattern)-1)//len(pattern)))[:length],"little") & one
    q = [col(j) for j in range(22)] + [0]*14
    guarded = [(i,parse(s)) for i,s in enumerate(parent[:898])
               if " if " in s and parse(s)[0] in {"HMR","CX","X","CCX","CSWAP","SWAP"}]
    assert len(guarded) == 36
    for k in range(0,len(guarded),4):
        (p,a),(p1,b),(p2,c),(p3,d) = guarded[k:k+4]
        assert a == c and b == d and a[0]=="CX" and b[0]=="X"
        assert a[1][-1]==b[1][0] and a[2]==b[2]
        assert [p1,p2,p3]==[p+1,p+4,p+5] and all(s.startswith("CZ ") for s in parent[p+2:p+4])
    for i,s in enumerate(parent[:898]):
        if i == 336:
            a,b,c = [q[j] for j in (25,28,31)]
            assert not (valid & ((b & ~a) | (c & ~b) | (c ^ ((a^b^c)&b))))
            assert not q[22]&valid
            print("01a nested-flag populations",[(v&valid).bit_count() for v in (a,b,c)])
        if i in (637,803):
            assert not valid & (q[35]|q[14])
            if i==637: assert not valid&q[22]
        if i==897:
            d,a,r,b,c = [q[j] for j in (26,28,30,32,33)]
            assert not valid & ((r & ~d)|(d & ~b)|(r ^ (d & ~(b^r))))
            codes=Counter()
            for h in range(32):
                ws=[w if h>>j&1 else ~w for j,w in enumerate((d,a,r,b,c))]
                count=reduce(int.__and__,ws,valid).bit_count()
                if count:codes[h]=count
            assert len(codes)==10
            print("01a/01b flag populations", dict(codes))
        op,ws,g=parse(s)
        if g is not None:continue
        if op == "X": q[ws[0]] ^= one
        elif op == "CX":q[ws[1]] ^= q[ws[0]]
        elif op == "CCX":q[ws[2]] ^= q[ws[0]] & q[ws[1]]
        elif op in ("SWAP","CSWAP"):
            u,v=ws[-2:]
            t=q[u]^q[v]
            if op=="CSWAP":t &= q[ws[0]]
            q[u]^=t
            q[v]^=t
        elif op=="HMR":q[ws[0]]=0
        else:assert op in ("REGISTER","APPEND_TO_REGISTER","Z","CZ","NEG")


def phaser_pairs(parent, start, end):
    """Park q35 on clean q18 across either of two absolute parent intervals."""
    groups = {(10273,10618): [10553,10585], (10776,10920): [10796,10828], (10776,10923): [10796,10828]}
    selected = groups[start,end]
    block = parent[start:end].copy()
    assert parent[start-1].startswith("HMR q18 ")
    for first in selected:
        # q19=P is copied into q18, which is then idle until the other
        # use of P. Recompute from the restored operands after q19 is measured.
        src=parent[first:first+32]
        assert src[0] == src[2] and src[0].startswith("CX ") and src[1].endswith(" q19")
        assert src[3]=="CX q19 q18" and src[13].startswith("HMR q19 ")
        assert src[26].startswith("HMR q18 ")
        assert all("q18" not in row.split() for row in src[4:19]+src[27:32])
        assert all("q19" not in row.split() for row in src[14:32])
        def any_write(line, wires):
            op,ws,_=parse(line)
            return bool(set(ws[-2:] if op in ("SWAP","CSWAP") else ws[-1:]
                            if op in ("X","CX","CCX") else ws[:1] if op=="HMR" else []) & wires)
        operands=set(parse(src[0])[1]+parse(src[1])[1][:2])
        # The two CX sandwiches before the first HMR restore all operands
        # needed by the recomputation. Other gates in between only change q19.
        assert src[4]==src[8] and src[5]==src[7] and src[4].startswith("CX ") and src[5].startswith("CX ")
        assert parse(src[4])[1][-1] != parse(src[5])[1][0] and parse(src[5])[1][-1] != parse(src[4])[1][0]
        assert not any(any_write(src[i],operands) for i in [6,*range(9,19)])
        assert all(src[i].split()[0] in ("CZ","Z") for i in range(14,19))
        rel=first-start
        block[rel+3]=""
        block[rel+18]=src[18]+"\n"+"\n".join(src[:3])
        for i in range(19,27):
            block[rel+i]=rename(src[i],18,19)
    unpacked=[s for row in block for s in row.splitlines()]
    assert all("q18" not in s.split() for s in unpacked)
    return [rename(s,35,18) for s in unpacked]


def four_rotations(parent):
    """Reduce [10920,11011) to one clean q19, leaving q18 available for q35."""
    from collections import defaultdict
    data=[25,2,6,10,14,35]
    ids=[28,20,*data]
    initial={wire:{1<<j} for j,wire in enumerate(ids)}
    initial.update({18:set(),19:set()})
    state={j:v.copy() for j,v in initial.items()}
    signs=defaultdict(set)
    rotations=[]
    def product(x,y):
        result=set()
        for u in x:
            for v in y:result.symmetric_difference_update([u|v])
        return result
    for line in parent[10920:11011]:
        op,args,g=parse(line)
        if op=="X":state[args[0]]^={0}
        elif op=="CX":state[args[1]]^=state[args[0]]
        elif op=="CCX":state[args[2]]^=product(state[args[0]],state[args[1]])
        elif op=="HMR":
            j,h=args
            signs[h]^=state[j]
            state[j]=set()
        elif op in ("Z","CZ","CCZ"):
            signs[g]^=reduce(product,[state[j] for j in args],{0})
        elif op=="Z_POW":
            rotations.append((state[args[0]].copy(),line.split()[2]))
        else:raise ValueError(line)
    assert state==initial and len(rotations)==4
    assert set(signs)=={291,510,511,512,513}
    def pieces(polynomial):
        groups=[set() for _ in range(4)]
        for v in polynomial:
            d=v>>2
            assert d==0 or d.bit_count()==1
            groups[v&3].add(d.bit_length()-1)  # -1 denotes a constant
        return groups
    sel=[None,28,20,19]
    out=[f"HMR q19 b{h}" for h in range(510,514)]+["CCX q28 q20 q19"]
    for h,terms in signs.items():
        for m,inds in enumerate(pieces(terms)):
            assert m or not inds
            for j in sorted(inds):
                assert j>=0
                out.append(f"CZ q{sel[m]} q{data[j]} if b{h}")
    # Store every non-pivot coordinate as raw_data[j] XOR raw_data[0].
    # Each complete predicate contains the pivot with fixed coefficient 1.
    pivot=data[0]
    basis=[f"CX q{pivot} q{j}" for j in data[1:]]
    out+=basis
    old=[set() for _ in range(4)]
    for terms,angle in [*rotations,({1<<2},None)]:
        grp=pieces(terms)
        for m,t in enumerate(grp):
            assert len(t-{-1})%2 == (m==0)
            t.discard(0)
            diff=sorted(old[m]^t)
            if -1 in diff:
                out.append(f"X q{pivot}" if m==0 else f"CX q{sel[m]} q{pivot}")
                diff.remove(-1)
            if diff and m:
                anc=data[diff[0]]
                lin=[f"CX q{data[j]} q{anc}" for j in diff[1:]]
                out += lin+[f"CCX q{sel[m]} q{anc} q{pivot}"]+lin[::-1]
            elif diff:
                out += [f"CX q{data[j]} q{pivot}" for j in diff]
        old=grp
        if angle is not None:out.append(f"Z_POW q{pivot} {angle}")
    out+=basis[::-1]+["HMR q19 b2601","CZ q28 q20 if b2601"]
    assert all("b2601" not in l.split() for l in parent)
    assert all("q18" not in l.split() for l in out)
    return [rename(l,35,18) for l in out]


def postphaser_fibres(parent):
    """Forget the inactive wires and allow every one of the seven cone inputs."""
    from itertools import combinations
    from collections import defaultdict
    ids=[17,21,22,27,30,34,35]
    assert all(parent[i].startswith(f"HMR q{j} ") for i,j in [(11602,19),(11611,18),(11666,20)])
    one=(1<<128)-1
    q=[0]*36
    for j,wire in enumerate(ids):
        q[wire]=sum(((x>>j)&1)<<x for x in range(128))
    signs=defaultdict(int)
    for line in parent[11669:12088]:
        op,a,g=parse(line)
        if g is not None:
            assert op in ("NEG","Z","CZ","CCZ")
            signs[g]^=reduce(int.__and__,[q[j] for j in a],one)
        elif op=="X":q[a[0]]^=one
        elif op=="CX":q[a[1]]^=q[a[0]]
        elif op=="CCX":q[a[2]]^=q[a[0]]&q[a[1]]
        elif op=="SWAP":u,v=a;q[u],q[v]=q[v],q[u]
        elif op=="HMR":t,h=a;signs[h]^=q[t];q[t]=0
        else:raise ValueError(line)
    fibres=defaultdict(list)
    for x in range(128):
        fibres[tuple(col>>x&1 for col in q)].append(x)
    assert Counter(map(len,fibres.values()))=={1:80,2:24}
    diffs=[sum((((signs[h]>>x)^(signs[h]>>y))&1)<<(h-530) for h in range(530,537))
           for xs in fibres.values() for x,y in combinations(xs,2)]
    hits=lambda tags:all(any((d&t).bit_count()%2 for t in tags) for d in diffs)
    assert not any(hits([k]) for k in range(128))
    assert hits([40,74])
    print("04b arbitrary seven-bit inputs: 80 singleton and 24 double fibres; two phase tags distinguish all.")


def spectator_fibres(parent):
    """Nine legal states at PC 11669 for each dormant wire plus three band bits."""
    from semantics import run
    # F fixes every other physical wire. D fixes every other dormant wire.
    text = """
D 0 8625 34500 138000 552000 2208000 159 636 2544 10176
D 2 120 480 1920 7680 30720 122880 491520 1966080 55609
D 15 757 3028 12112 48448 193792 775168 3100672 17907 71628
D 16 555 2220 8880 35520 142080 568320 2273280 23921 95684
D 24 5898 23592 94368 377472 1509888 117 468 1872 7488
F 1 167 668 2672 10688 42752 171008 684032 2736128 2736129
F 3 159 636 2544 10176 40704 162816 651264 2605056 651265
F 4 162 648 2592 10368 41472 165888 663552 2654208 663554
F 5 161 644 2576 10304 41216 164864 659456 2637824 164865
F 6 64 256 1024 4096 16384 65536 262144 1048576 262146
F 7 64 256 1024 4096 16384 65536 262144 1048576 65537
F 8 64 256 1024 4096 16384 65536 262144 1048576 65538
F 9 64 256 1024 4096 16384 65536 262144 1048576 16385
F 10 64 256 1024 4096 16384 65536 262144 1048576 16386
F 11 170 680 2720 10880 43520 174080 696320 2785280 696043
F 12 2246 8984 35936 143744 574976 2299904 35962 143848 575392
F 13 9435 37740 150960 603840 2415360 9449 37796 151184 604736
F 14 150 600 2400 9600 38400 153600 614400 2457600 612567
F 23 68 272 1088 4352 17408 69632 278528 1114112 1105194
F 25 84 336 1344 5376 21504 86016 344064 1376256 21
F 26 258 1032 4128 16512 66048 264192 1056768 263159 1052636
F 29 128 512 2048 8192 32768 131072 524288 2097152 2
F 31 64 256 1024 4096 16384 65536 262144 1048576 1
"""
    cases=[s.split() for s in text.splitlines() if s]
    xs=[int(x) for row in cases for x in row[2:]]
    assert all(1<=x<=3133452 for x in xs)
    active={17,18,19,20,21,22,27,30,34,35}
    bands={28,32,33}
    dormant=set(range(36))-active-bands
    assert {int(row[1]) for row in cases}==dormant
    for line in parent[11669:12088]:
        touched={int(tok[1:]) for tok in line.split() if tok.startswith("q")}
        assert not touched & (dormant|bands)
    q=run(parent[:11669],xs,lambda h,i:0)[0]
    for k,(kind,s,*inputs) in enumerate(cases):
        quartet=bands|{int(s)}
        fixed=(set(range(36)) if kind=="F" else dormant|bands)-quartet
        shift=k*9
        assert len(inputs)==9
        assert all((q[j]>>shift)&511 in (0,511) for j in fixed)
        codes={tuple((q[j]>>(shift+i))&1 for j in sorted(quartet)) for i in range(9)}
        assert len(codes)==9
    print("04b: all 23 spectator+band quartets need four dormant bits. For 18, the other 32 wires can also be fixed.")


def spectator_degree(parent):
    """Reject degree <=3 recovery of the five remaining candidates at both boundaries."""
    import itertools
    from random import Random
    from semantics import run
    rng=Random(41200)
    xs=list(range(1,1025))+[rng.randrange(4**j,min(4**(j+1),3133453))
                            for _ in range(740) for j in range(5,11)]
    xs += [rng.randrange(1,3133453) for _ in range(1400)]
    one=(1<<len(xs))-1
    def observe(pc,op,args,on,q,bits):
        if pc not in (11669,12088):return
        for target in (0,2,15,16,24):
            columns=[v for j,v in enumerate(q) if j!=target and v not in (0,one)]
            basis={}
            def residual(v):
                while v and v.bit_length() in basis:v^=basis[v.bit_length()]
                return v
            for degree in range(4):
                for terms in itertools.combinations(columns,degree):
                    v=residual(reduce(int.__and__,terms,one))
                    if v:basis[v.bit_length()]=v
            assert len(basis)==5488 and residual(q[target])
    run(parent[:12089],xs,lambda h,i:0,observe)
    print("04b: degree <=3 spectator recovery excluded for q0/2/15/16/24 at both endpoints on 6,864 rows.")


def main():
    parent,rewrite,pcs = rebase()
    exhaustive_prefix(parent)
    postphaser_fibres(parent)
    spectator_fibres(parent)
    spectator_degree(parent)
    front=outer_prefix(parent)
    tail=outer_suffix(parent,rewrite,pcs)
    mixed=front+[s for s,p in zip(rewrite,pcs) if 898<=p<32988]+tail
    compare(rewrite,mixed)
    from semantics import expected_cost
    for start,end in [(10273,10618),(10776,10920)]:
        part=phaser_pairs(parent,start,end)
        assert all("q35" not in l.split() for l in part)
        assert expected_cost(part)["CCX"] == expected_cost(parent[start:end])["CCX"]+2
        lo,hi=pcs.index(start),pcs.index(end)
        assert rewrite[lo:hi] == parent[start:end]
        mixed=rewrite[:lo]+["SWAP q35 q18"]+part+["SWAP q35 q18"]+rewrite[hi:]
        compare(rewrite,mixed)
        print(f"Phaser [{start},{end}) fits 35 wires at +2 CCX")

    phase4=four_rotations(parent)
    lo,hi=pcs.index(10920),pcs.index(11011)
    assert rewrite[lo:hi]==parent[10920:11011]
    assert expected_cost(phase4)["CCX"]-expected_cost(rewrite[lo:hi])["CCX"]==8
    compare(rewrite,rewrite[:lo]+["SWAP q35 q18"]+phase4+["SWAP q35 q18"]+rewrite[hi:])
    print("Phaser [10920,11011) fits 35 wires at +8 CCX.")
    for before,after in [(parent[:898],front),([s for s,p in zip(rewrite,pcs) if p>=32988],tail)]:
        count=lambda seq:sum(s.split()[0] in {"CCX","CCZ","CSWAP"} for s in seq)
        print("Outer source/35Q instructions and static Toffoli-like delta",len(before),len(after),count(after)-count(before))


if __name__=="__main__":
    main()
