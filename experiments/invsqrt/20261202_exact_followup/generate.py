"""Emit or exhaustively verify the 36Q rank-eight candidate on pinned m615625.

Run from anywhere with Python 3.12 and -B. --physical checks all legal raw
inputs over the whole prefix with decision diagrams for classical histories.
"""
from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import gc
import re

from decoder import (BITS, FLAG, F, ONE, ROOT, SOURCE, PIN, basis_inputs, block,
                     encode, inverse_reachability, toggle)
import tail_rank8
from tail_rank8_verify import verify as check_tail

# Coordinate ordering of each cyclic CRT component. Bit e of a mask selects
# the corresponding physical swap at exponent e. Each component is run on
# both payload lanes.
BANKS = (
    (((0,2),(1,3),(0,1),(2,3)), (1638,1228,682,682),
     ((4,6,8,10),(5,7,9,11))),
    (((0,1),(1,2),(0,2)), (1444,1170,310), ((0,2,35),(1,3,35))),
    (((0,1),(2,4),(1,2),(0,3),(0,4),(1,4),(2,3)),
     (850,454,264,924,660,206,602), ((12,14,16,18,35),(13,15,17,19,35))),
)
NORMALS = (0xf0,0x30c,0x50a)
PRODUCTS = ((240,828), (361,661), (1371,240))
PAIRS = ((2,10),(3,9),(5,7))


def swaps():
    out = []
    for edges, masks, lanes in BANKS:
        n = len(lanes[0])
        for e in range(11):
            order = list(range(n))
            for (a,b),m in zip(edges,masks):
                if (m>>e)&1:
                    order[a],order[b] = order[b],order[a]
            assert order == [(i+e)%n for i in range(n)]
        programs = [[(m,lane[a],lane[b]) for (a,b),m in zip(edges,masks)] for lane in lanes]
        if n == 4:
            out.extend(g for pair in zip(*programs) for g in pair)
        else:
            out.extend(g for program in programs for g in program)
    return out


def endpoint_taps(regs, values, at_output):
    c2,c3 = F[1]^F[9], F[2]^F[8]
    result = []
    def term(guard, mask, wire):
        if mask == ONE:
            result.append(f'Z q{wire} if b{guard}')
        else:
            setup = toggle(mask, 23, regs, values)
            result.extend(setup + [f'CZ q23 q{wire} if b{guard}'] + setup[::-1])
    for j,h in ((0,528),(1,528),(1,526)):
        if at_output:
            term(h, ONE^c2, j)
        else:
            term(h, ONE, j)
            term(h, F[0], j+2)
    if at_output:
        term(520, ONE^c3, 3)
    else:
        for mask,j in ((ONE^F[0],3),(F[0]^c2,5),(c2^c3,7)):
            term(520, mask, j)
    return result


def build_decoder(lines):
    regs = FLAG[:4]
    values = BITS.copy()
    header = []
    for target,(a,b) in zip(FLAG[4:],PRODUCTS):
        left,right = toggle(a,23,regs,values),toggle(b,34,regs,values)
        header += left+right+[f'CCX q23 q34 q{target}']+right[::-1]+left[::-1]
        regs = regs+[target]
        values.append(a&b)
    assert all((m&h).bit_count()%2 == 0 for m in [ONE,*values] for h in NORMALS)
    setup = toggle(F[0],23,regs,values)
    shift = setup+lines[33886:33908]+setup[::-1]
    schedule = iter(swaps())
    for line in lines[33918:34446]:
        if line.startswith('CSWAP '):
            m,a,b = next(schedule)
            s = toggle(m,23,regs,values)
            shift += s+[f'CSWAP q23 q{a} q{b}']+s[::-1]
        elif line.split()[-1] == 'q23':
            assert line.startswith(('X ', 'CX '))
        else:
            shift.append(line)
    assert next(schedule,None) is None
    goal = F.copy()
    for lo,hi in PAIRS:
        goal[lo-1] ^= goal[hi-1]
        goal[hi-1] = 0
    finish = encode(FLAG,values+[0]*3,list(zip(FLAG,goal)))
    return header, endpoint_taps(regs,values,False), shift, endpoint_taps(regs,values,True), finish


def candidate_bytes(raw):
    assert sha256(raw).hexdigest() == PIN
    lines = raw.decode('ascii').splitlines()
    region = [op for group in build_decoder(lines) for op in group]
    tail = tail_rank8.edits(lines)[tail_rank8.LO]
    result = lines[:33870]+region+tail+lines[tail_rank8.HI:]
    return ('\n'.join(result)+'\n').encode('ascii')


def check_transfer(lines):
    head, _, shift, _, finish = build_decoder(lines)
    words = [0] + [1<<j for j in range(22)]
    one = (1<<len(words))-1
    for e in range(11):
        entry = [sum(((v>>j)&1)<<i for i,v in enumerate(words)) for j in range(22)]+[0]*14
        for j,w in enumerate(FLAG[:4]):
            entry[w] = one if (e>>j)&1 else 0
        old,p = block(lines[33870:34477],entry,one)
        new,p2 = block(head+shift+finish,entry,one)
        for lo,hi in PAIRS:
            old[FLAG[lo-1]] ^= old[FLAG[hi-1]]
            old[FLAG[hi-1]] = 0
        assert old==new and p==p2 and set(p)=={'b2113','b2114'}
    print('Both lanes and all scratch outputs agree on 11 x (22 basis vectors plus zero).')


def compile_taps(rows):
    compiled=[]
    for line in rows:
        body,_,g=line.partition(' if ')
        name,*w=body.split()
        compiled.append((name,[int(j[1:]) for j in w],int(g[1:]) if g else 0))
    return compiled


def eval_taps(rows,q,one):
    q=q.copy()
    assert q[23]==0
    p={520:0,526:0,528:0}
    for op,w,h in rows:
        if op=='X': q[w[0]]^=one
        elif op=='CX': q[w[1]]^=q[w[0]]
        elif op=='CZ': p[h]^=q[w[0]]&q[w[1]]
        else:
            assert op=='Z'
            p[h]^=q[w[0]]
    assert not q[23]
    return p


def check_physical(lines):
    prefix=inverse_reachability.parse(lines[:33870])
    one,low=basis_inputs(12)
    head,left,shift,right,_=build_decoder(lines)
    left,right=map(compile_taps,(left,right))
    stop=3_133_452
    for start in range(0,stop+1,4096):
        raw=low+[one if start>>j&1 else 0 for j in range(12,22)]
        entry=inverse_reachability.state(prefix,raw,one)
        mask=(1<<min(4096,stop-start+1))-1
        if not start:mask^=1
        assert all(not (entry[w]&mask) for w in range(22,36) if w not in FLAG[:4])
        old,_=block(lines[33870:34477],entry,one)
        assert all(not ((a^b)&mask) for a,b in zip(old[:22],raw))
        for j,w in enumerate(FLAG,1):
            n=max(0,min(4096,(1<<(22-2*j))-start))
            assert not ((old[w]^((1<<n)-1))&mask)
        for j,w in enumerate(FLAG[:4]):
            code=0
            for e,flag in enumerate(FLAG,1):
                if ((e^(e-1))>>j)&1:code^=old[flag]
            assert not ((entry[w]^code)&mask)
        before,_=block(head,entry,one)
        after,_=block(shift,before,one)
        early=eval_taps(left,before,one)
        late=eval_taps(right,after,one)
        target={520:old[22]&old[3],526:old[24]&old[1],
                528:old[24]&(old[0]^old[1])}
        assert not (old[24]&old[3]&mask)
        for h in target: assert not ((early[h]^late[h]^target[h])&mask)
        if start%(12*4096)==0:gc.collect()
    print('All 3,133,452 raw inputs and all prefix HMR tapes agree at the data boundary.')
    print('All three incoming phase coefficients matched the emitted normalized/raw endpoint taps.')


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('--physical',action='store_true')
    ap.add_argument('--emit',type=Path,help='New artifact path inside this worktree')
    args=ap.parse_args()
    raw=SOURCE.read_bytes()
    data=candidate_bytes(raw)
    lines=raw.decode().splitlines()
    check_transfer(lines)
    check_tail(lines)
    if args.physical:check_physical(lines)
    # The tail interpreter counts all nine independent guard bits analytically
    # by exact enumeration. The decoder contains 3 rather than 6 ANDs.
    head,lt,shift,rt,end=build_decoder(lines)
    all_ops=head+lt+shift+rt+end
    assert sum(s.startswith('CCX ') for s in all_ops)==4
    assert sum(s.startswith('CSWAP ') for s in all_ops)==28
    assert sum(s.startswith('CCX ') for s in lines[33870:34477])==7
    assert sum(s.startswith('CSWAP ') for s in lines[33870:34477])==28
    assert max(map(int,re.findall(rb'\bq(\d+)\b',data)))==35
    rotations=lambda bs:[l for l in bs.splitlines() if l.startswith(b'Z_POW ')]
    assert rotations(raw)==rotations(data)
    print('Signed Toffoli-like change',-3+Fraction(3648-2304,512),
          'T change 0; SHA-256',sha256(data).hexdigest())
    if args.emit:
        output=args.emit.resolve()
        if not output.is_relative_to((ROOT/'artifacts').resolve()) or output==SOURCE.resolve():
            raise ValueError('Choose a separate artifact in this worktree')
        output.parent.mkdir(parents=True,exist_ok=True)
        with output.open('xb') as f:f.write(data)
    assert sha256(SOURCE.read_bytes()).hexdigest()==PIN

if __name__=='__main__':
    main()
