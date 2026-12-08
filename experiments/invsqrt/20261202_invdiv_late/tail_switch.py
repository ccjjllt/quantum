"""Search affine flag injections into the two restricted InvNorm CRT lanes.

A parity f before and after a Fredkin on the same payload operand injects
selector*f at both payload endpoints. Propagate these offsets through the
literal remaining switches. A clean terminal q35 can then recover a class
threshold; other offsets must be free parities of the existing flags and
the recovered threshold. All bit masks are on the eleven exponent classes.
"""
from pathlib import Path
from hashlib import sha256
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261202_exact_followup"))
import generate as rank8
import shift_rank7 as restricted
from decoder import FLAG, BITS, F, ONE, block, toggle

ROOT = HERE.parents[2]
BASE = ROOT / "artifacts/20261201_breakthrough/verify_joint_m653125/invsqrt_joint_m653125.kmx"
PIN = "d4da52f7c7c6828693a46a36a802ac061a919356c61fbcf62165a8ed171dab73"
DATA = (*range(22),35)


def echelon(seq):
    table = {}
    for i,x in enumerate(seq):
        track = 1 << i
        while x and x.bit_length() in table:
            y,m = table[x.bit_length()]
            x ^= y
            track ^= m
        if x:
            table[x.bit_length()] = (x,track)
    return table


def reduce(x, table):
    track = 0
    for j in sorted(table,reverse=True):
        if x >> (j-1) & 1:
            y,m = table[j]
            x ^= y
            track ^= m
    return x,track


def trace(rows,regs,values):
    q = [0]*36
    for w,v in zip(regs,values):
        q[w] = v
    ops = []
    for line in rows:
        op,*args = line.split()
        w = tuple(int(v[1:]) for v in args)
        mask = q[w[0]] if op=="CSWAP" else 0
        ops.append((op,w,mask))
        if op=="X": q[w[0]] ^= ONE
        elif op=="CX": q[w[1]] ^= q[w[0]]
        elif op=="SWAP": q[w[0]],q[w[1]] = q[w[1]],q[w[0]]
        elif op=="CSWAP":
            c,u,v = w
            delta = (q[u]^q[v]) & mask
            q[u] ^= delta
            q[v] ^= delta
        else: raise ValueError(line)
    return ops


def offsets(ops, values):
    columns = []
    labels = []
    for i,(op,w,mask) in enumerate(ops):
        if op != "CSWAP": continue
        for f in [ONE,*values]:
            q = [0]*36
            for a in w[1:]:
                q[a] = mask & f
            for op2,ws,c in ops[i+1:]:
                if op2=="CX":
                    q[ws[1]] ^= q[ws[0]]
                elif op2=="SWAP":
                    u,v = ws
                    q[u],q[v] = q[v],q[u]
                elif op2=="CSWAP":
                    _,u,v = ws
                    d = (q[u]^q[v])&c
                    q[u] ^= d
                    q[v] ^= d
            columns.append([q[a] for a in DATA])
            labels.append((i,f))
    return columns,labels


def search(columns, source, goal):
    old = echelon([ONE,*source])
    allowed = echelon([ONE,*source,goal])
    def syndrome(col):
        return sum(reduce(val,old if wire==35 else allowed)[0] << (11*j)
                   for j,(wire,val) in enumerate(zip(DATA,col)))
    rank = echelon(map(syndrome,columns))
    rhs = reduce(goal,old)[0] << (11*(len(DATA)-1))
    remainder, subset = reduce(rhs,rank)
    if remainder:
        return None
    out = [0]*len(DATA)
    for j,col in enumerate(columns):
        if subset>>j&1:
            out = [a^b for a,b in zip(out,col)]
    assert syndrome(out) == rhs
    return subset,out


def layout(code):
    raw = restricted.SOURCE.read_bytes()
    assert sha256(raw).hexdigest() == restricted.PIN
    lines = raw.decode().splitlines()
    if code == 7:
        _,regs,vals = restricted.decoder_header()
        rows = restricted.shifted_rows(lines,regs,vals)
    else:
        regs = FLAG[:7]
        vals = BITS + [a&b for a,b in rank8.PRODUCTS]
        shift = rank8.build_decoder(lines)[2]
        first = next(i for i,l in enumerate(shift) if l.startswith("CSWAP "))
        # Reconstruct the proper zero-selector cut just before its setup.
        prefix = toggle(rank8.BANKS[0][1][0],23,regs,vals)
        rows = shift[first-len(prefix):]
    return rows,regs,vals


def scan():
    assert sha256(BASE.read_bytes()).hexdigest() == PIN
    for k in (7,8):
        rows,regs,vals = layout(k)
        ops = trace(rows,regs,vals)
        cols,labels = offsets(ops,vals)
        # Propagating every singleton exponent separately proves the same
        # invariant even when the injected parity takes arbitrary class values.
        arbitrary,_ = offsets(ops,[1<<e for e in range(11)])
        assert len(arbitrary)==28*12 and all(col[-1]==0 for col in arbitrary)
        print("rank",k,"all 28 x 11 singleton perturbations produce zero final q35")
        for j,g in enumerate(F,1):
            if not reduce(g,echelon([ONE,*vals]))[0]:
                continue
            hit = search(cols,vals,g)
            print(j, None if hit is None else [(labels[n]) for n in range(len(labels)) if hit[0]>>n&1])


if __name__ == "__main__":
    scan()
