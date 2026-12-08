"""Direct adaptive search and exact diagonal bounds on the eleven physical classes.

Run fast mode for all retained class subspaces; --adaptive also checks the
rank-seven measurement-first schedules. No circuit files are written.
"""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent / "20261202_exact_followup"))
import tail_rebase as r
import tail_rank8_search as named

RANK7 = r.canon((1084,1592,1952,r.F[4],r.F[8]))
RANK8 = r.canon(r.basis_start)


def spaces(start):
    found = {start}
    for rank in range(len(start),0,-1):
        for state in list(found):
            if len(state)==rank:
                found.update(sub for _,sub in r.child(state,True))
    return found


def phase_bounds(states):
    counts = Counter()
    for state in states:
        base = (*r.FIX,*state)
        q = r.basis(a&b for i,a in enumerate(base) for b in base[i:])
        cube = r.basis((*q,*(a&b&c for a,b,c in combinations(base,3))))
        # Signals constant on each equal live-class fingerprint are precisely
        # the class-only Boolean functions physically distinguishable here.
        fingerprints = {tuple(v>>e&1 for v in base) for e in range(11)}
        deficit = len(fingerprints)-len(q)
        assert deficit in (0,1) and len(cube)==len(fingerprints)
        counts[deficit] += 1
    return counts


def adaptive():
    r.HIDDEN[:] = r.F[2:]
    @lru_cache(None)
    def measure_first(state):
        reps = r.rankgeometry(state)[0]
        result = list(r.solve(state,3,0))
        for erased,child in r.child(state,True):
            sub = measure_first(child)
            at = r.rankgeometry(child)[2]
            for j,phase in enumerate(reps):
                value = (sub[at[phase]]+sub[at[phase^erased]])/2
                result[j] = min(result[j],value)
        return result
    direct = measure_first(RANK7)[0]
    assert direct==8.125 and measure_first.cache_info().currsize==374
    masks = r.span(r.FIX+RANK7)
    piv = r.basis(r.FIX+RANK7)
    products = sorted({r.red(a&b,piv) for i,a in enumerate(masks) for b in masks[i:]}-{0})
    costs = {x:r.solve(r.plus(RANK7,x),3,0)[0] for x in products}
    assert len(products)==15 and min(costs.values())==7.125
    print("Rank-seven arbitrary measurement-first tail",direct,
          "first single-product quotient directions",costs)
    return direct


if __name__=="__main__":
    arg = ArgumentParser(description=__doc__)
    arg.add_argument("--adaptive",action="store_true")
    opts = arg.parse_args()
    for rank,start,expected in ((7,RANK7,(354,20)),(8,RANK8,(2681,144))):
        result = phase_bounds(spaces(start))
        assert (result[0],result[1])==expected
        print("Rank",rank,"Clifford-saturated and single-CCZ quotient counts",expected)
    assert named.solve(named.init,3)[0]==7.125
    named_states = {r.canon(s) for s,_ in named.actions}
    result = phase_bounds(named_states)
    assert result=={0:1000}
    print("All 1,000 named rank-eight states have Clifford-saturated class functions.")
    if opts.adaptive:
        adaptive()
