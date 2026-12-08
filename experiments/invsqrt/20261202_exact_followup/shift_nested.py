"""Two nested compressed flag pairs for the pinned m615625 inverse normalizer."""
from hashlib import sha256
from itertools import combinations
import sys

from decoder import BITS, FLAG, F, ONE, block, encode, representations, toggle
from tail_compressed import SOURCE, PIN

SPACE = (0xf0,0x30c)
NETWORKS = (
    (((0,2),(1,3),(0,1),(2,3)), (1638,1228,682,682)),
    (((0,1),(1,2),(0,2)), (1334,1170,420)),
    (((0,1),(2,4),(1,2),(0,3),(0,4),(1,4),(2,3)), (602,206,264,924,660,454,850)),
)
A, NA, NB, N6, N4 = range(3250,3255)


def compressed_decoder(lines):
    regs = FLAG[:4]
    vals = BITS.copy()
    body = []
    for target in FLAG[4:8]:
        available = sorted(representations([ONE, *vals]))
        a,b = next((a,b) for a,b in combinations(available,2) if a&b not in available
                   and all(not ((a&b&h).bit_count()&1) for h in SPACE))
        first = toggle(a,23,regs,vals)
        second = toggle(b,34,regs,vals)
        body += first+second+[f"CCX q23 q34 q{target}"]+second[::-1]+first[::-1]
        regs = regs+[target]
        vals.append(a&b)
    def select(mask):
        return toggle(mask,23,regs,vals)
    setup = select(F[0])
    body += setup+lines[33886:33908]+setup[::-1]
    switches = []
    for (edges,masks), lanes in zip(NETWORKS, (
            ((4,6,8,10),(5,7,9,11)),((0,2,35),(1,3,35)),
            ((12,14,16,18,35),(13,15,17,19,35)))):
        bank = [[(m, lane[a], lane[b]) for (a,b),m in zip(edges,masks)] for lane in lanes]
        if len(masks)==4:
            switches.extend(s for pair in zip(*bank) for s in pair)
        else:
            switches.extend(s for lane in bank for s in lane)
    iterator=iter(switches)
    for line in lines[33918:34446]:
        if line.startswith("CSWAP"):
            m,a,b=next(iterator)
            setup=select(m)
            body+=setup+[f"CSWAP q23 q{a} q{b}"]+setup[::-1]
        elif line.split()[-1]!="q23":
            body.append(line)
    assert next(iterator,None) is None
    goal=F.copy()
    for i,j in ((3,9),(5,7)):
        goal[i-1]^=goal[j-1];goal[j-1]=0
    body+=encode(FLAG,vals+[0,0],list(zip(FLAG,goal)))
    return body


def conditional(g,ops):
    return [f"PUSH_CONDITION if b{g}",*ops,"POP_CONDITION"]


def negcoin(out,coin):
    return [f"BIT_INVERT b{out}",f"BIT_INVERT b{out} if b{coin}"]


def measure(i, target=None):
    return f"HMR q{FLAG[i-1] if target is None else target} b{1629-i}"


def aux(i, target=35):
    return f"HMR q{target} b{2125-i}"


def rawpair(i):
    a=22-2*i
    return a,a+1


def direct(i,coin=None):
    a,b=rawpair(i)
    r=FLAG[i-2]
    g=1629-i if coin is None else coin
    return [f"X q{a}",f"X q{b}",f"CCZ q{r} q{a} q{b} if b{g}",f"X q{b}",f"X q{a}"]


def full(i):
    return [measure(i),*direct(i),aux(i)]


def restore(i,j):
    k,c,t=FLAG[i-1],FLAG[5],FLAG[j-1]
    return [f"CX q{c} q{t}",f"CCX q{c} q{k} q{t}",f"CX q{t} q{k}"]


def discharge(i,j,not_high):
    # K=Fi xor Fj was already measured as the old Fj coin. Fi+1 is still live.
    # If g=0 only h*Fi remains. Otherwise pay parent*Zi*(h+Z(i+1)).
    g,h=1629-(i+1),1629-j
    parent=FLAG[i-2]
    scratch=FLAG[j-1]
    a,b=rawpair(i)
    c,d=rawpair(i+1)
    result=[measure(i+1),*negcoin(not_high,g)]
    result+=conditional(not_high,direct(i,h))
    result += [f"X q{a}",f"X q{b}",f"X q{c}",f"X q{d}"]
    result += conditional(g,[f"CCX q{a} q{b} q35",f"CCX q{c} q{d} q{scratch}",
                            f"X q{scratch} if b{h}",f"CCZ q{parent} q35 q{scratch}",
                            f"X q{scratch} if b{h}"])
    result += [aux(i+1,35),aux(i,scratch)]
    result+=conditional(g,[f"CZ q{a} q{b} if b{2125-(i+1)}",
                           f"CZ q{c} q{d} if b{2125-i}"])
    result += [f"X q{d}",f"X q{c}",f"X q{b}",f"X q{a}",measure(i)]
    return result


def tail(lines,prepaid=False):
    out=[]
    for line in lines[34477:34492]:
        if line=="CZ q22 q3 if b520":
            continue
        tokens=line.split()
        if tokens[0]=="Z" and tokens[1] in ("q28","q29","q31"):
            wire=tokens[1];guard=tokens[-1]
            k="q28" if wire=="q28" else "q29"
            if wire!="q31":out.append(f"Z {k} if {guard}")
            out.extend([f"Z q25 if {guard}",f"CZ q25 {k} if {guard}"])
        else:out.append(line)
    out+=[measure(10)]
    if prepaid:
        out += [f"BIT_INVERT b{A} if b1619"]
    else:
        out += [f"BIT_INVERT b{A} if b1619",f"BIT_INVERT b{A} if b520"]
        out += conditional(520,[f"BIT_INVERT b{A} if b1619"])
    out+=negcoin(NA,A)
    out+=conditional(A,restore(3,9)+([] if prepaid else ["CZ q22 q3 if b520"]))
    out+=direct(10)+[aux(10)]
    out+=conditional(A,[measure(9)])+conditional(NA,[measure(9,FLAG[2])])
    out+=direct(9)+[aux(9),measure(8)]
    # NB depends on the just-produced b1621.
    out+=negcoin(NB,1621)+conditional(1621,restore(5,7))+direct(8)+[aux(8)]
    out+=conditional(1621,[measure(7)])+conditional(NB,[measure(7,FLAG[4])])
    out+=direct(7)+[aux(7)]
    out+=conditional(1621,full(6)+full(5))+conditional(NB,discharge(5,7,N6))
    out+=conditional(A,full(4)+full(3))+conditional(NA,discharge(3,9,N4))
    out+=full(2)
    return out


def candidate_bytes(raw,prepaid=False):
    assert sha256(raw).hexdigest()==PIN
    lines=raw.decode("ascii").splitlines()
    cut=lines.index("HMR q35 b2123")+1
    while not (lines[cut]=="X q32" and lines[cut+1]=="CX q20 q32"):
        cut+=1
    assert not any(f"b{z}" in line.split() for z in (A,NA,NB,N6,N4) for line in lines)
    result=lines[:33870]+compressed_decoder(lines)+tail(lines,prepaid)+lines[cut:]
    return ("\n".join(result)+"\n").encode("ascii")

def verify_decoder(lines):
    initial_words=[0]+[1<<j for j in range(22)]
    one=(1<<len(initial_words))-1
    for e in range(11):
        q=[sum(((v>>j)&1)<<i for i,v in enumerate(initial_words)) for j in range(22)]+[0]*14
        for j,w in enumerate(FLAG[:4]):
            q[w]=one if e>>j&1 else 0
        old,p=block(lines[33870:34477],q,one)
        new,p2=block(compressed_decoder(lines),q,one)
        for a,b in ((FLAG[2],FLAG[8]),(FLAG[4],FLAG[6])):
            old[a]^=old[b]
            old[b]=0
        assert (old,p)==(new,p2)


def compiled(lines):
    from tail_compressed import parse
    return parse(lines)


def eval_tail(ops,entry,initial,tape,one):
    q=entry.copy()
    bits=initial.copy()
    stack=[one]
    sign=0
    measured={}
    for op,ws,bit,guard in ops:
        on=stack[-1]
        if guard is not None:
            on &= bits.get(guard,0)
        if op=="PUSH_CONDITION":
            stack.append(on)
        elif op=="POP_CONDITION":
            stack.pop()
        elif not on:
            continue
        elif op=="BIT_INVERT":
            bits[bit]=bits.get(bit,0)^on
        elif op=="HMR":
            assert not (measured.get(bit,0)&on)
            measured[bit]=measured.get(bit,0)|on
            coin=tape[bit]
            sign ^= q[ws[0]]&on&coin
            q[ws[0]] &= one^on
            bits[bit] = (bits.get(bit,0)&(one^on)) ^ (on&coin)
        elif op in ("X","CX","CCX"):
            delta=on
            for w in ws[:-1]:
                delta &= q[w]
            q[ws[-1]] ^=delta
        else:
            assert op in ("Z","CZ","CCZ")
            for w in ws:
                on &= q[w]
            sign ^=on
    assert len(stack)==1 and set(measured)==set(tape) and all(v==one for v in measured.values())
    return q,sign,{k:v for k,v in bits.items() if k not in (A,NA,NB,N6,N4)}


def verify_tail(lines,prepaid=False):
    cut=next(i for i in range(34580,len(lines)) if lines[i:i+2]==["X q32","CX q20 q32"])
    baseline=lines[34477:cut]
    if prepaid:
        baseline=[l for l in baseline if l!="CZ q22 q3 if b520"]
    old,new=compiled(baseline),compiled(tail(lines,prepaid))
    # Raw q0..3 fully independent, lower pairs q4..19 contribute only their
    # joint zero predicate, and F1 is arbitrary. Every tail use of these bits
    # consists of an X pair sandwich around a raw-pair CCX/CCZ/CZ.
    width=1<<13
    base_one=(1<<width)-1
    base_planes=[(base_one//(1+(1<<(1<<i))))<<(1<<i) for i in range(13)]
    auxbits=tuple(range(2115,2124))
    incoming=(15,16,17,470,501,526,528,1618)
    linear=auxbits+incoming
    copies=len(linear)+1
    one=(1<<(width*copies))-1
    rep=sum(1<<(width*j) for j in range(copies))
    planes=[v*rep for v in base_planes]
    q=[0]*36
    q[:4]=planes[:4]
    for i in range(8):
        q[4+2*i]=planes[4+i]
    q[FLAG[0]]=planes[12]
    for i in range(2,11):
        a,b=rawpair(i)
        q[FLAG[i-1]]=q[FLAG[i-2]] & (one^(q[a]|q[b]))
    alt=q.copy()
    for a,b in ((FLAG[2],FLAG[8]),(FLAG[4],FLAG[6])):
        alt[a]^=alt[b]
        alt[b]=0
    vectors={bit:base_one<<(width*(i+1)) for i,bit in enumerate(linear)}
    tapes=range(1<<10)
    for tape in tapes:
        bits={k:vectors[k] for k in incoming}
        bits[520]=one if tape&1 else 0
        outcomes={k:vectors[k] for k in auxbits}
        outcomes.update({1619+i:one if tape>>(i+1)&1 else 0 for i in range(9)})
        original=eval_tail(old,q,bits,outcomes,one)
        trial=eval_tail(new,alt,bits,outcomes,one)
        assert trial==original, (tape,[(i,(x^y).bit_count()) for i,(x,y) in enumerate(zip(original[0],trial[0])) if x!=y], (trial[1]^original[1]).bit_count())
    print("Tail", "prepaid" if prepaid else "physical", len(tapes)*width*copies,
          "wire, transcript, and phase comparisons")


def main():
    from fractions import Fraction
    from semantics import expected_cost
    raw=SOURCE.read_bytes()
    lines=raw.decode("ascii").splitlines()
    verify_decoder(lines)
    prepaid="--prepaid" in sys.argv
    verify_tail(lines,prepaid)
    candidate=candidate_bytes(raw,prepaid)
    original=expected_cost(lines)
    changed=expected_cost(candidate.decode("ascii").splitlines())
    delta={k:v-original[k] for k,v in changed.items()}
    assert delta["CCX"]==(-Fraction(1,4) if prepaid else -Fraction(3,16))
    assert all(v==0 for k,v in delta.items() if k!="CCX")
    print(delta,sha256(candidate).hexdigest())


if __name__=="__main__":
    main()
