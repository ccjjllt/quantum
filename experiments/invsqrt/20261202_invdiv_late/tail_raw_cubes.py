"""Prove local costs of the rank-eight raw-pair phase payments on legal inputs.

A native payment receives the class flags of its specific branch and the
22 physical raw input bits. Search Boolean cubes with affine live flags and
odd target parity. A three-dimensional cube rules out a Clifford sign and
any word with at most three T. A five-dimensional cube excludes all
strictly cheaper CCX/CCZ/T mixtures for the three-unit payment. See notes.
"""
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent / "20261202_exact_followup"))
import tail_rank8_search as dp
import tail_rank8 as emitter

MAX_X = 3133452


def payments(state,phase,budget,seen,found):
    reduced = dp.reduce(phase,dp.info(state)[1])
    key = state,reduced,budget
    if key in seen:
        return
    seen.add(key)
    how,*args = dp.actions[state,budget][reduced]
    if how=="rec":
        _,nxt = args
        payments(nxt,reduced,budget-1,seen,found)
    elif how=="cut":
        v,nxt = args
        payments(nxt,reduced,budget,seen,found)
        payments(nxt,reduced^v,budget,seen,found)
    elif how=="pay":
        event,control,stop,_ = args
        start = (control&-control).bit_length()-1
        found.add((state,event,stop-start))
        payments(state,reduced^event,budget,seen,found)
    else:
        assert how=="done"


@lru_cache(None)
def cubes(degree):
    chosen = {}
    for e in range(2,11):
        p=20-2*e
        anchor = 1<<p
        for axes in combinations(range(p+2,22), degree):
            if anchor+sum(1<<a for a in axes)>MAX_X:
                continue
            signature = e,tuple(10-a//2 for a in axes)
            if signature in chosen:
                continue
            points = [anchor]
            for a in axes:
                points += [v^(1<<a) for v in points]
            labels = [10-(v.bit_length()-1)//2 for v in points]
            parity = 0
            for j in labels:
                parity ^= 1<<j
            checks = []
            for mask,label in enumerate(labels):
                defect = (1<<e)^(1<<label)
                for j in range(degree):
                    if mask>>j&1:
                        defect ^= (1<<e)^(1<<labels[1<<j])
                if defect:
                    checks.append(defect)
            chosen[signature] = (parity,tuple(set(checks)),anchor,axes)
    return list(chosen.values())


def main():
    parent = emitter.SOURCE.read_bytes()
    assert sha256(parent).hexdigest()==emitter.PIN
    base = HERE.parents[2] / "artifacts/20261201_breakthrough/verify_joint_m653125/invsqrt_joint_m653125.kmx"
    physical = base.read_bytes()
    assert sha256(physical).hexdigest()=="d4da52f7c7c6828693a46a36a802ac061a919356c61fbcf62165a8ed171dab73"
    original = parent.decode("ascii").splitlines()
    tail = emitter.edits(original)[emitter.LO]
    suffix = original[emitter.HI:]
    assert physical.decode("ascii").splitlines()[-len(tail)-len(suffix):]==tail+suffix
    print("Matched literal rank-eight tail of",len(tail),"instructions on the pinned baseline.")
    assert dp.solve(dp.init,3)[0]==7.125
    charges = set()
    payments(dp.init,0,3,set(),charges)
    for depth in (1,2):
        group = [(s,e) for s,e,d in charges if d==depth]
        success = 0
        for s,e in sorted(group):
            witness = next(((anchor,axes) for parity,checks,anchor,axes in cubes(2*depth+1)
                            if (parity&e).bit_count()%2 and
                            all(not (f&c).bit_count()%2 for c in checks for f in (dp.A,*s))),None)
            if witness is not None:
                success += 1
            else:
                print("No witness",depth,s,e)
        assert success==len(group)==(9 if depth==1 else 4)
        print("depth",depth,"degree",2*depth+1,"physical witnesses",success,"of",len(group))


if __name__=="__main__":
    main()
