"""Look for arbitrary-angle predicates available on other affine wire bases."""
from hashlib import sha256
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'experiments/invsqrt/20261202_exact_followup'))
from postphaser import pack_rows, parse
from post_suffix import trace

SOURCE = ROOT / 'artifacts/20261201_breakthrough/verify_joint_m653125/invsqrt_joint_m653125.kmx'
DIGEST = 'd4da52f7c7c6828693a46a36a802ac061a919356c61fbcf62165a8ed171dab73'


def load():
    raw = SOURCE.read_bytes()
    assert sha256(raw).hexdigest() == DIGEST
    return raw.decode('ascii').splitlines()


def echelon(cols):
    pivots = {}
    for i, val in enumerate(cols):
        mask = 1 << i
        while val:
            k = val.bit_length()
            if k not in pivots:
                pivots[k] = (val, mask)
                break
            v, m = pivots[k]
            val ^= v
            mask ^= m
    return pivots


def solve(table, val):
    mask = 0
    while val:
        pair = table.get(val.bit_length())
        if not pair:
            return None
        v, m = pair
        val ^= v
        mask ^= m
    return mask


def samples():
    rng = Random(3212)
    return list(range(1,257)) + [rng.randint(4**j, min(4**(j+1)-1,3133452))
                                 for j in range(4,11) for _ in range(350)]


def examine():
    lines = load()
    ops = [parse(l) for l in lines]
    xs = samples()
    ones = (1<<len(xs))-1
    def replay():
        return trace(ops, pack_rows(xs,range(22))+[0]*14, ones, selected_coin=-1)
    angles = {pc-1:q[ops[pc-1][1][0]] for pc,q in replay()
              if 10537<=pc-1<12088 and ops[pc-1][0]=='Z_POW'}
    fits = {i:[] for i in angles}
    for pc,q in replay():
        i=pc-1
        if i and ops[i-1][0] not in ('CCX','HMR','CSWAP'):
            continue
        table = echelon([ones,*q])
        for k,pred in angles.items():
            w = solve(table,pred)
            if w is not None:
                fits[k].append(i)
    for k,hits in fits.items():
        print(k, hits)


if __name__=='__main__':
    examine()
