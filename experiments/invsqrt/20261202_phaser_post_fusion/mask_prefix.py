"""Replay the legal M653125 inputs and identify full-domain Phaser C relations."""
from functools import reduce
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/invsqrt/20261202_norm_phaser"))
from phaser_d import parse

SOURCE = ROOT / "artifacts/20261201_breakthrough/verify_joint_m653125/invsqrt_joint_m653125.kmx"
DIGEST = "d4da52f7c7c6828693a46a36a802ac061a919356c61fbcf62165a8ed171dab73"
N = 65536
LIMIT = 3133452
CUT = 11011


def value_prefix(lines, cut):
    stack = []
    ops = []
    guarded = []
    for pc, line in enumerate(lines[:cut]):
        op, w, b, guard, _ = parse(line)
        if op == "PUSH_CONDITION":
            stack.append(guard)
        elif op == "POP_CONDITION":
            stack.pop()
        elif op in {"X", "CX", "CCX", "CSWAP", "SWAP", "HMR"}:
            if stack or guard is not None:
                guarded.append(pc)
            else:
                ops.append((op,w))
    assert not stack
    skip = []
    for i in range(44, 221, 22):
        assert lines[i:i+2] == lines[i+4:i+6]
        assert [parse(x)[0] for x in lines[i:i+6]] == ["CX","X","CZ","CZ","CX","X"]
        assert parse(lines[i])[1][1:] == parse(lines[i+1])[1]
        skip.extend([i,i+1,i+4,i+5])
    assert guarded == skip
    return ops


def blocks(ops):
    one = (1 << N) - 1
    low = [one // ((1 << (2 << j)) - 1) * (((1 << (1 << j)) - 1) << (1 << j))
           for j in range(16)]
    for start in range(0, LIMIT+1, N):
        valid = (1 << min(N,LIMIT+1-start)) - 1
        if not start:
            valid ^= 1
        q = low + [one if start >> j & 1 else 0 for j in range(16,22)] + [0]*14
        for op,w in ops:
            if op == "X":
                q[w[0]] ^= one
            elif op == "CX":
                q[w[1]] ^= q[w[0]]
            elif op == "CCX":
                q[w[2]] ^= q[w[0]] & q[w[1]]
            elif op == "HMR":
                q[w[0]] = 0
            else:
                a,b = w[-2:]
                v = q[a] ^ q[b]
                if op == "CSWAP":
                    v &= q[w[0]]
                q[a] ^= v
                q[b] ^= v
        yield [v & valid for v in q] + [valid]


def words(columns, valid):
    groups = [(0,valid)]
    for k,col in enumerate(columns):
        groups = [(w | (b << k), subset) for w, group in groups
                  for b,subset in ((0,group & ~col),(1,group & col)) if subset]
    return {w for w,_ in groups}


def kernel(columns):
    pivots = {}
    rel = []
    for j,col in enumerate(columns):
        tag = 1 << j
        while col:
            k = col.bit_length()
            if k not in pivots:
                pivots[k] = (col,tag)
                break
            p,c = pivots[k]
            col ^= p
            tag ^= c
        if not col:
            rel.append(tag)
    return rel


def feature(row, term):
    value = row[term[0]]
    return value if len(term) == 1 else value & row[term[1]]


def relations(all_blocks):
    coords = [i for i in range(36) if i not in (18,19)] + [36]
    terms = [(x,) for x in coords] + list(combinations(coords[:-1],2))
    ids = [divmod(x,N) for x in Random(73912).sample(range(1,LIMIT+1),2048)]
    sample = {i:sum(((all_blocks[block][i] >> k)&1) << j for j,(block,k) in enumerate(ids))
              for i in coords}
    candidates = kernel(feature(sample,term) for term in terms)
    residuals = []
    for word in candidates:
        active = [term for i,term in enumerate(terms) if word >> i & 1]
        residuals.append(sum(reduce(int.__xor__, (feature(block,p) for p in active)) << (N*i)
                             for i,block in enumerate(all_blocks)))
    full = []
    for relation in kernel(residuals):
        mask = reduce(int.__xor__, (word for i,word in enumerate(candidates) if relation >> i & 1))
        full.append([t for i,t in enumerate(terms) if mask >> i & 1])
    return full


if __name__ == "__main__":
    source = SOURCE.read_bytes()
    assert sha256(source).hexdigest() == DIGEST
    lines = source.decode("ascii").splitlines()
    groups = list(blocks(value_prefix(lines,CUT)))
    selectors = set()
    mux = set()
    for q in groups:
        a,b,r,s,t = [q[i] for i in (20,28,32,33,21)]
        f = ((~r) & (~s) & t) ^ (r & s)
        assert not (q[18] | q[19])
        selectors.update(words([a,b,r,s,t],q[36]))
        mux.update(words([a,b,q[14],q[10],q[35],f],q[36]))
    print("selector words",sorted(selectors))
    print("excluded mux words",sorted(set(range(64))-mux))
    print("quadratic kernel",relations(groups))
