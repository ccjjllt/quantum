"""Pinned static row ledger and exact clean-wire verification (Python 3.12, stdlib).

Default: a single pass over the arithmetic prefix. --full-clean on Kaggle CPU
decides any unresolved zero claims on all legal inputs and all HMR tapes.
PCs are zero-based physical line indices, before the instruction.
"""
import argparse
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

PIN = "d4da52f7c7c6828693a46a36a802ac061a919356c61fbcf62165a8ed171dab73"
LAST = 3133452
A = (1791,1968,2127,2269,2411,2568,2724,2906,3073,3225,3362,3484,3597,3691,3772,3840,3895,3945)
B = (3945,4076,4188,4300,4412,4524,4636,4748,4860,4972,5079,5175,5278,5368,5445,5509,5560,5598,5642)
IA = (28521,29370,29513,29635,29777,29978,30211,30484,30796,31148,31499,31761,32004,32232,32456,32751,33023)
IB = (25806,25899,25940,26009,26100,26213,26348,26516,26668,26842,27030,27218,27406,27594,27782,27970,28158,28346,28521)
HO = (5642,6279,6312,6439,6479,6551,6581,6643,6687,6759,6797,6878,6959,7391,10537,12088,21300,22375,22909,23381,23769,23770,24217,24221,24277,24518,25806)
LATE = (29649,29763,29777,29978,30211,30484,30796,31148,31185,31439,31527,31728,32988,33870,33874)
DIV2 = ((9020,9065,12088,12129),(8975,9020,12129,12209),
        (8898,8975,12209,12304),(8812,8898,12337,12454),(8741,8812,12493,12647),
        (8651,8713,12693,12899),(8545,8616,12951,13443),
        (6979,7051,21331,22127),(6797,6869,22393,22862),
        (6687,6751,23022,23361),(6581,6636,23445,23663))
CUTS = set(A+B+IA+IB+HO+LATE) | {i for row in DIV2 for i in row}
for k in range(13):
    CUTS.update((8435-112*k,8507-112*k,13501+587*k,14027+587*k))
CUTS.update((23769,28558,29110,6478,20515))

class Diagram:
    """Decision nodes keyed by physical HMR PC. Leaves hold integers."""
    def __init__(self, mask):
        self.mask = mask
        self.nodes = []
        self.unique = {}
        self.zero = self.leaf(0)
        self.one = self.leaf(mask)
        self.op = lru_cache(maxsize=8192)(self.apply)
        self.prob = lru_cache(maxsize=4096)(self.probability)

    def intern(self, key):
        i = self.unique.get(key)
        if i is None:
            i = self.unique[key] = len(self.nodes)
            self.nodes.append(key)
        return i

    def leaf(self, value):
        return self.intern((-1,value,value))

    def branch(self, var, low, high):
        return low if low == high else self.intern((var,low,high))

    def apply(self, op, a, b):
        if a > b:
            return self.op(op,b,a)
        if a == b:
            return self.zero if op == "^" else a
        if a == self.zero:
            return a if op == "&" else b
        if a == self.one and op != "^":
            return b if op == "&" else a
        j,x,y = self.nodes[a]
        k,s,t = self.nodes[b]
        var = max(j,k)
        if var < 0:
            return self.leaf((x ^ s) if op == "^" else (x & s) if op == "&" else (x | s))
        if j < var:
            x = y = a
        if k < var:
            s = t = b
        return self.branch(var,self.op(op,x,s),self.op(op,y,t))

    def probability(self, node):
        j,x,y = self.nodes[node]
        return Fraction(x) if j < 0 else (self.prob(x) + self.prob(y))/2

    def clear(self):
        self.op.cache_clear()
        self.prob.cache_clear()

def parse(line):
    body, sep, g = line.partition(" if ")
    op,*args = body.split()
    if op in {"REGISTER","APPEND_TO_REGISTER"}:
        return op,[],None
    if op == "Z_POW":
        args = [int(args[0][1:]),Fraction(args[1])]
    else:
        args = [int(w[1:]) for w in args]
    return op,args,int(g[1:]) if sep else None

def control(d, pc, op, w, guard, bits, stack):
    g = stack[-1] if guard is None else d.op("&",stack[-1],bits.get(guard,d.zero))
    if op == "PUSH_CONDITION":
        stack.append(g)
    elif op == "POP_CONDITION":
        stack.pop()
    elif op == "BIT_INVERT":
        bits[w[0]] = d.op("^",bits.get(w[0],d.zero),g)
    elif op in {"BIT_STORE0","HMR"}:
        h = w[-1]
        bits[h] = d.op("&",bits.get(h,d.zero),d.op("^",d.one,g))
        if op == "HMR":
            coin = d.branch(pc,d.zero,d.one)
            bits[h] = d.op("|",bits[h],d.op("&",g,coin))
    return g

def value(op, w, g, q, xor, mul, one):
    if op in {"X","CX","CCX"}:
        for i in w[:-1]:
            g = mul(g,q[i])
        q[w[-1]] = xor(q[w[-1]],g)
    elif op in {"SWAP","CSWAP"}:
        i,j = w[-2:]
        if op == "CSWAP":
            g = mul(g,q[w[0]])
        v = mul(g,xor(q[i],q[j]))
        q[i],q[j] = xor(q[i],v),xor(q[j],v)
    elif op == "HMR":
        q[w[0]] = mul(q[w[0]],xor(one,g))

def examples():
    return sorted({1,2,3,4,5,7,15,16,17,484,1395,65536,1274250,1518773,LAST}
                  | {n for j in range(22) for n in (2**j-1,2**j,2**j+1) if 1 <= n <= LAST}
                  | {n*4**j for j in range(11) for n in (3,5,7,11) if n*4**j <= LAST})

def planes(xs):
    return [sum(((x>>j)&1)<<i for i,x in enumerate(xs)) for j in range(22)]+[0]*14

def audit(lines, cuts):
    # A nonzero affine expression is only a possibility. Zero in this free
    # Boolean algebra is an identity for ordinary inputs and every coin.
    # Opaque products safely forget identities if the small cache evicts them.
    expr = [1 << (i+1) for i in range(22)]+[0]*14
    serial = 22
    def fresh():
        nonlocal serial
        serial += 1
        return 1 << serial
    @lru_cache(maxsize=128)
    def product_atom(a,b):
        return fresh()
    def product(a,b):
        ac,bc = a&1,b&1
        u,v = a^ac,b^bc
        main = 0 if not u or not v else u if u==v else product_atom(min(u,v),max(u,v))
        return main ^ (a if bc else 0) ^ (v if ac else 0)
    d = Diagram(1)
    bits,stack = {},[1]
    guard_values = {0:0,1:1}
    possible = [1]*22+[0]*14
    xs = examples()
    sample = planes(xs)
    mask = (1<<len(xs))-1
    tape = {}
    weights = Counter()
    snapshots = {}
    def witness_guard(k):
        if k in tape:
            return tape[k]
        var,left,right = d.nodes[k]
        if var < 0:
            return mask if left else 0
        # Fixed mixed histories (one per lane). HMRs are independently assignable.
        c = ((int.from_bytes(sha256(str(var).encode()).digest(),"little")) & mask)
        v = (witness_guard(left) & ~c) | (witness_guard(right) & c)
        tape[k] = v
        return v
    guards=[]
    for pc,line in enumerate(lines):
        if pc in cuts:
            zero = {i for i in range(36) if possible[i]==0 or expr[i]==0}
            dirty = {i for i,v in enumerate(sample) if v}
            assert not (zero & dirty), (pc,zero & dirty)
            snapshots[pc] = (zero,set(range(36))-zero-dirty,weights.copy())
        op,w,b = parse(line)
        g = control(d,pc,op,w,b,bits,stack)
        guards.append(g)
        if op in {"CCX","CCZ","CSWAP"}:
            weights[op] += d.prob(g)
        if op=="Z_POW" and (w[1]*4).denominator == 1 and int(w[1]*4)%2:
            weights["T"] += d.prob(g)
        if op not in {"X","CX","CCX","HMR","SWAP","CSWAP"}:
            continue
        if g not in guard_values:
            neg = d.op("^",1,g)
            guard_values[g] = (guard_values[neg]^1) if neg in guard_values else fresh()
            guard_values[neg] = guard_values[g]^1
        value(op,w,guard_values[g],expr,int.__xor__,product,1)
        value(op,w,witness_guard(g),sample,int.__xor__,int.__and__,mask)
        if op in {"X","CX","CCX"}:
            term = g
            for src in w[:-1]:
                term = d.op("&",term,possible[src])
            dest = w[-1]
            possible[dest] = d.op("|",possible[dest],term)
            targets = [dest]
        elif op=="HMR":
            targets = w[:1]
            possible[w[0]] = d.op("&",possible[w[0]],d.op("^",1,g))
        else:
            i,j = w[-2:]
            on = d.op("&",g,possible[w[0]]) if op=="CSWAP" else g
            # CSWAP's off case can occur even when the control might be 1.
            off = 1 if op=="CSWAP" else d.op("^",1,on)
            old_i,old_j = possible[i],possible[j]
            possible[i] = d.op("|",d.op("&",off,old_i),d.op("&",on,old_j))
            possible[j] = d.op("|",d.op("&",off,old_j),d.op("&",on,old_i))
            targets = [i,j]
        for i in targets:
            if not expr[i] or possible[i]==0:
                expr[i] = possible[i] = 0
    # Trace the demanded XOR backwards on every tape. A CCX product is
    # opaque, so this proof stops if its coefficient survives. A conditional
    # reset removes precisely its enabled histories. This recovers zeros
    # hidden by Clifford conjugations around conditional carry erasures.
    def affine_zero(stop, wire):
        need=[0]*36
        need[wire]=1
        const=0
        for i in range(stop-1,max(-1,stop-1800),-1):
            op,w,_=parse(lines[i])
            g=guards[i]
            if op in {"X","CX","CCX"}:
                k=d.op("&",need[w[-1]],g)
                if op=="CCX" and k:
                    return False
                if op=="CX":
                    need[w[0]]=d.op("^",need[w[0]],k)
                elif op=="X":
                    const=d.op("^",const,k)
            elif op in {"SWAP","CSWAP"}:
                a,b=w[-2:]
                k=d.op("&",g,d.op("^",need[a],need[b]))
                if op=="CSWAP" and k:
                    return False
                need[a],need[b]=d.op("^",need[a],k),d.op("^",need[b],k)
            elif op=="HMR":
                need[w[0]]=d.op("&",need[w[0]],d.op("^",1,g))
            if i in snapshots:
                for known_zero in snapshots[i][0]:
                    need[known_zero]=0
            if not any(need):
                return const==0
        return False
    for pc,(zero,unresolved,_) in snapshots.items():
        for w in tuple(unresolved):
            if affine_zero(pc,w):
                zero.add(w)
                unresolved.remove(w)
    d.clear()
    return snapshots

def certify(lines, unresolved, width):
    """Union the possible nonzero values over every tape and legal raw x."""
    todo = {pc:set(w) for pc,w in unresolved.items() if w}
    limit = max(todo,default=0)
    ops = [parse(s) for s in lines[:limit+1]]
    for start in range(1,LAST+1,width):
        if not todo:
            break
        xs = range(start,min(start+width,LAST+1))
        mask = (1<<len(xs))-1
        d = Diagram(mask)
        bits,stack = {},[d.one]
        q = list(map(d.leaf,planes(xs)))
        for pc,(op,w,b) in enumerate(ops):
            if pc in todo:
                for i in tuple(todo[pc]):
                    if q[i] != d.zero:
                        todo[pc].remove(i)
                if not todo[pc]:
                    del todo[pc]
            g = control(d,pc,op,w,b,bits,stack)
            value(op,w,g,q,lambda a,b:d.op("^",a,b),lambda a,b:d.op("&",a,b),d.one)
        d.clear()
        d.nodes.clear()
        d.unique.clear()
    return todo

def names(ws):
    return ",".join(map(str,sorted(ws))) or "–"

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("kmx",type=Path)
    p.add_argument("--full-clean",action="store_true",help="Kaggle CPU: decide unresolved boundary wires exhaustively")
    p.add_argument("--chunk",type=int,default=1024)
    p.add_argument("--cuts",type=int,nargs="*",default=[])
    args=p.parse_args()
    raw=args.kmx.read_bytes()
    if sha256(raw).hexdigest()!=PIN:
        p.error("unexpected parent digest")
    cuts=sorted(CUTS | set(args.cuts))
    lines=raw.decode("ascii").splitlines()
    if cuts[0]<0 or cuts[-1]>=len(lines) or args.chunk<1:
        p.error("invalid physical PC or chunk size")
    ledger=audit(lines[:cuts[-1]+1],set(cuts))
    pending={pc:u for pc,(_,u,_) in ledger.items()}
    exact=certify(lines,pending,args.chunk) if args.full_clean else {}
    print("| PC | Clean q | Unresolved q | Expected CCX / CCZ / CSWAP / T since preceding cut |")
    print("|---:|---|---|---|")
    prev=Counter()
    for pc in cuts:
        z,u,weights=ledger[pc]
        counts=" / ".join(str(weights[k]-prev[k]) for k in ("CCX","CCZ","CSWAP","T"))
        if args.full_clean:
            z,u=z|exact.get(pc,set()),set()
        print(f"| {pc} | {names(z)} | {names(u)} | {counts} |")
        prev=weights

if __name__=="__main__":
    main()
