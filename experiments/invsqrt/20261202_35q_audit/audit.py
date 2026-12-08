"""Pinned, in-memory width audit. All reported PCs refer to unmodified m615625 physical lines."""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parents[3]
TOOLS = ROOT / "experiments/invsqrt/20261202_tgate_carry"
sys.path.insert(0, str(TOOLS))
from phase_leaves import edits, clean_flags, gadgets
from semantics import source_lines, expected_cost, compare, run, parse

B = ROOT / "artifacts/20261201_breakthrough/verify_joint_m615625/invsqrt_joint_m615625.kmx"
SHA = "9fb854f82cf5ac48fa6c10a2db549952501b414092e26446eff9779ca005c07d"
# Operational audit cuts, zero-based half-open. 03b/03c split at HMR b474; 04b begins after scale cleanup.
CUTS = [23, 898, 1819, 6479, 9139, 9605, 10505, 11669, 12088, 23769, 32988, 33870, 34597]
NAMES = ["01a", "01b", "02", "03", "03b", "03c", "04", "04b", "05", "06", "07a", "07b"]

def rebase():
    old = source_lines()
    raw = B.read_bytes()
    assert sha256(raw).hexdigest() == SHA
    new = raw.decode("ascii").splitlines()
    assert new[:11320] == old[:11320] and new[11483:] == old[11451:]
    orig = edits(old)  # performs all 140 local truth-table checks
    loc = {i + 32: v for i,v in orig.items()}
    assert all(i >= 11451 and old[i] == new[i+32] for i in orig)
    # Check dirtiness on the actual new program, independently of the old tape.
    checks = {i:(ws[2],always) for i,ws,g,h,always in gadgets(new) if i-2 in loc}
    for i in (12555+32,12585+32):
        checks[i]=(parse(new[i])[1][-1],False)
    for i,v in loc.items():
        if len(v)==1 and v[0].startswith("CCZ "):
            checks[i]=(35,True)
    assert len(checks)==140
    flags=clean_flags(new,checks)
    exceptional=[i for i in flags if not flags[i]]
    # The first terminal leaf's algebraic proof in edits(old) uses the literal reset-to-entry slice.
    assert set(exceptional) <= {34463+32}
    if exceptional:
        assert old[33874:34464] == new[33906:34496]
    rows = []
    pcmap = []
    for i,line in enumerate(new):
        block = loc.get(i,[line])
        rows.extend(block)
        pcmap.extend([i]*len(block))
    assert expected_cost(rows) == expected_cost(new)
    print("ported",len(rows),sha256(("\n".join(rows)+"\n").encode()).hexdigest(),expected_cost(rows))
    return new, rows, pcmap

def rank(columns):
    piv = {}
    for col in columns:
        while col:
            p = col.bit_length()
            if p not in piv:
                piv[p]=col
                break
            col ^= piv[p]
    return len(piv)

def occupancy(rows,pcmap):
    rng = Random(20261202)
    xs = list(range(1,513))+[rng.randrange(1,3133453) for _ in range(512)]
    xs += [4**i for i in range(11)]
    one = (1<<len(xs))-1
    from bisect import bisect_right
    peak = [[-1,None,0,None] for _ in NAMES]
    counts=[set() for _ in NAMES]
    minabs=[set(range(36)) for _ in NAMES]
    for tape in (0,1,2,3,4):
        def coin(h,i):
            return one if (tape==1 or tape>=2 and Random(tape*99999991+h*12347+i).randrange(2)) else 0
        def visit(pc,op,args,on,q,bits):
            p=pcmap[pc]
            s=bisect_right(CUTS,p)-1
            if s<0: return
            seen=[j for j,v in enumerate(q) if v not in (0,one)]
            k=len(seen)
            if k>peak[s][0]:
                peak[s][:2]=[k,(p,tape,sorted(set(range(36))-set(seen)))]
            if k==36:
                counts[s].add(p)
            if k+1>peak[s][2]:
                r=rank([one,*q])
                if r>peak[s][2]:
                    peak[s][2:]=[r,(p,tape)]
            minabs[s].difference_update(seen)
        run(rows,xs,coin,visit)
    for s,(n,a,r,b) in enumerate(peak):
        assert n==(35 if s>=10 else 36)
        print(NAMES[s],n,a,"rank",r,b,"witnessed full-width parent PCs",len(counts[s]),"always absent on samples",sorted(minabs[s]))

if __name__=="__main__":
    new,rows,pcmap = rebase()
    compare(new,rows)
    occupancy(rows,pcmap)
