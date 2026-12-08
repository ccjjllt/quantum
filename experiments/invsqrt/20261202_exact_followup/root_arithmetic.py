"""Whole-window XOR/AND value circuits and a pinned thermometer-prefix lower bound.

No simulator extension or official verifier is used. Product counts assume
free affine wiring and unlimited storage. All bitsets and circuits stay in RAM.
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations

from postphaser import SOURCE, DIGEST, parse, step
from post_suffix import trace


class Program:
    """Masks of affine forms. Bit 0 is 1, bits 1..18 are the inputs."""
    def __init__(self):
        self.gates = []
        self.cache = {}

    def product(self, a, b, label):
        ca, cb = a & 1, b & 1
        a ^= ca
        b ^= cb
        offset = (ca & cb) ^ (b if ca else 0) ^ (a if cb else 0)
        if not a or not b:
            return offset
        if a == b:
            return offset ^ a
        u, v, w = sorted((a,b,a^b))
        # u*w = u*v + u and v*w = u*v + v in the Boolean ring.
        if w in (a,b):
            offset ^= (b if a == w else a)
        if (u,v) not in self.cache:
            self.cache[u,v] = 1 << (19 + len(self.gates))
            self.gates.append((u,v,label))
        return self.cache[u,v] ^ offset

    def counts(self, output):
        needed = 0
        for f in output:
            needed |= f
        counts = Counter()
        for j in reversed(range(len(self.gates))):
            if needed >> (19+j) & 1:
                a,b,label = self.gates[j]
                counts[label] += 1
                needed |= a | b
        return counts

    def evaluate(self, inputs, ones, output):
        wires = [ones,*inputs]
        def affine(mask):
            value = 0
            while mask:
                term = mask & -mask
                value ^= wires[term.bit_length()-1]
                mask ^= term
            return value
        for a,b,_ in self.gates:
            wires.append(affine(a) & affine(b))
        return [affine(f) for f in output]


def truth_variable(j, n):
    width = 1 << j
    v = ((1<<width)-1) << width
    while 2*width < n:
        v |= v << (2*width)
        width *= 2
    return v & ((1<<n)-1)


def lut(table, inputs, p):
    coeff = list(table)
    for j in range(len(inputs)):
        for x in range(len(coeff)):
            if x >> j & 1:
                coeff[x] ^= coeff[x^(1<<j)]
    terms = {0:1, **{1<<j:f for j,f in enumerate(inputs)}}
    def monomial(mask):
        if mask not in terms:
            low = mask & -mask
            terms[mask] = p.product(terms[low],monomial(mask^low),"group LUT")
        return terms[mask]
    result = 0
    for i, coeff_i in enumerate(coeff):
        if coeff_i:
            result ^= monomial(i)
    return result


def carry_save(p, heap):
    result = []
    for k in range(18):
        row = heap[k]
        while True:
            counts = Counter(row)
            row = []
            for w,n in counts.items():
                if w:
                    heap[k+1].extend([w] * (n//2))
                    if n % 2:
                        row.append(w)
            if any(w^1 in row for w in row if not w&1):
                for w in row[:]:
                    if not w&1 and w^1 in row:
                        row.remove(w)
                        row.remove(w^1)
                        row.append(1)
                continue
            if len(row) < 2:
                break
            if len(row) == 2:
                a,b = row
                if k < 17:
                    heap[k+1].append(p.product(a,b,"half compressor"))
                row = [a^b]
            else:
                a,b,c = row[:3]
                if k < 17:
                    heap[k+1].append(b ^ p.product(a^b,b^c,"full compressor"))
                row = row[3:] + [a^b^c]
        result.append(row[0] if row else 0)
    return result


GROUPED = [((0,1,3),-2048),((2,),8192),((4,),32768),((5,),65536),((6,),0)]
SINGLE = [((i,),z) for i,z in enumerate((2048,4096,8192,16384,32768,65536,0))]


def inverse(groups):
    p = Program()
    bits = [1 << (i+1) for i in range(18)]
    m,b,h = bits[:10], bits[10], bits[11:]
    heap = [[] for _ in range(19)]
    constant = 511**2 - 1024
    for group,offset in groups:
        vals = []
        for z in range(1<<len(group)):
            u = sum(2<<i for s,i in enumerate(group) if z >> s & 1)
            vals.append(offset + u*u - 1022*u)
        constant -= offset
        for j in range(18):
            signal = lut([(v>>j)&1 for v in vals],[h[i] for i in group],p)
            if signal == 1:
                constant += 1<<j
            elif signal:
                heap[j].append(signal)
    for aa,bb in combinations(groups,2):
        for i in aa[0]:
            for j in bb[0]:
                heap[i+j+3].append(p.product(h[i],h[j],"intergroup pair"))
    for i,x in enumerate(m):
        heap[i].append(x)
    heap[10].append(b^1)
    for k in range(18):
        if constant>>k&1:
            heap[k].append(1)
    word = carry_save(p,heap)
    word[17] ^= word[16]  # Undo the input's encoded high bit.
    base = word[:]
    # On ordinary rows and odd t, m >= 1+2t. t7=1 forces m>=257.
    exception = p.product(b,h[6],"exception")
    exception = p.product(exception,1^m[8],"exception")
    exception = p.product(exception,1^m[9],"exception")
    for j in range(18):
        if (0x32800 >> j) & 1:
            word[j] ^= exception
    return p,base,word


def add(p, aa, bb, width, carry, label):
    a = (aa+[0]*width)[:width]
    b = (bb+[0]*width)[:width]
    result = []
    for x,y in zip(a,b):
        result.append(x^y^carry)
        carry = y ^ p.product(x^y,y^carry,label)
    return result,carry


def radix4():
    p = Program()
    u = [1 << (i+1) for i in range(18)]
    n = u[:]
    n[17] ^= n[16]
    root = [1]
    rem = [1^n[16],1^n[16]^n[17]]
    for d in reversed(range(4)):
        width = len(root)+5
        arg = (n[4*d:4*d+4]+rem+[0]*width)[:width]
        g3,_ = add(p,[0,0,0]+root,[1,0,0,1]+root,width,0,"third threshold")
        limits = ([1,0,0]+root, [0,0,1,0]+root, g3)
        trials = []
        for limit in limits:
            limit = (limit+[0]*width)[:width]
            trials.append(add(p,arg,[v^1 for v in limit],width,1,"trial subtraction"))
        new = arg[:]
        prev = arg
        for sub,hit in trials:
            for j in range(len(root)+3):
                new[j] ^= p.product(hit,prev[j]^sub[j],"remainder selection")
            prev = sub
        rem = new[:len(root)+3]
        root = [trials[0][1]^trials[1][1]^trials[2][1],trials[1][1]]+root
    b = 1^root[0]
    delta = [b]+[p.product(b,1^v,"remainder encoding") for v in root]
    m,_ = add(p,rem,delta,10,0,"encoding carry")
    out = m + [v^1 for v in root[:8]]
    base = out[:]
    e = p.product(1^u[16],1^u[17],"exception")
    for j in range(18):
        if ((0x087bf ^ 0x2d407) >> j) & 1:
            out[j] ^= e
    return p,base,out


def thermometer(ops):
    dim = 19
    rows = 1<<dim
    ones = (1<<rows)-1
    q = [ones,0]+[truth_variable(i,rows) for i in range(dim)]+[0]*15
    data = ops[:226]
    assert sum(op == "CCX" for op,_,_ in data) == 18
    assert all(guard is None for op,_,guard in data if op == "CCX")
    for start in [45 + 22*i for i in range(9)]:
        batch = data[start-1:start+5]
        assert [op for op,_,_ in batch] == ["CX","X","CZ","CZ","CX","X"]
        assert batch[:2] == batch[-2:] and batch[0][1][1] == batch[1][1][0]
    for pc,q in trace(ops[:227],q,ones):
        if pc == 227:
            assert q[31] == 1
    print("Thermometer before line 227: q31 is the singleton-zero predicate on",
          rows,"legal cube vertices; degree",dim,"tight minimum 18 ANDs.")


def main():
    raw = SOURCE.read_bytes()
    assert sha256(raw).hexdigest() == DIGEST
    ops = [parse(line) for line in raw.decode("ascii").splitlines()]
    thermometer(ops)
    inverse_charge = Counter((op,guard) for op,_,guard in ops[33028:33866] if op in {"CCX","CCZ","CSWAP"})
    assert inverse_charge == {("CCX",None):43, ("CCZ",2334):1}
    assert ops[33858] == ("HMR",[31,2334],None)
    n = 1<<18
    one = (1<<n)-1
    u = [truth_variable(j,n) for j in range(18)]
    scratch = [0]*4 + u + [0]*14
    core = ops[898:1819]
    assert sum(op=="CCX" for op,_,_ in core)==44
    for op,a,b in core:
        if op in {"CCX","CX","HMR","SWAP","CSWAP","X"}:
            assert b is None
            step(scratch,op,a,one)
        else:
            assert op in {"Z","CZ","CCZ","NEG"}
    src = scratch[4:22]
    ordinary = one ^ ((1<<(1<<16))-1)
    special = 1<<0x08000
    care = ordinary | special
    assert sum(((v>>0x08000)&1)<<i for i,v in enumerate(src)) == 0x2d407
    fw,base,full = radix4()
    assert all(not ((a^b)&care) for a,b in zip(fw.evaluate(u,one,full),src))
    print("Four direct radix-4 digits, live products",sum(fw.counts(base).values()),"ordinary;",
          sum(fw.counts(full).values()),"including exception",dict(fw.counts(full)))
    for name,groups in (("singleton",SINGLE),("grouped",GROUPED)):
        inv,base,full = inverse(groups)
        assert all(not ((a^b)&care) for a,b in zip(inv.evaluate(src,one,full),u))
        print(name,"inverse live products",sum(inv.counts(base).values()),"ordinary;",
              sum(inv.counts(full).values()),"including exception",dict(inv.counts(full)))
    print("All 196,608 ordinary 18-bit words plus u=0x08000 matched the pinned forward",
          "value map; its reconstruction returned every original care word.")


if __name__ == "__main__":
    main()
