"""Batched exact binary output-mask completion for CPU NumPy or Colab T4 CuPy.

One trial fixes left masks and guesses the right masks. Gauss-Jordan over F2
solves for all output masks at once. A zero score certifies a decomposition.
The population walk is heuristic. A bounded nonzero score proves no lower bound.
"""
import argparse
import json

import numpy as np
from fourier import block_terms, verify
from single_product import poly_remainder

# Histograms in order of nonzero four-bit alpha, using X^4+X+1.
HISTOGRAMS = {
    2: (1,1,1,1,1,1,1,1,1,1,1,2,2,1,1),
    3: (1,1,1,2,2,2,2,1,1,2,2,2,2,2,2),
}


def coefficients(m, k, tags, modulus):
    n = m*k
    left = np.array([sum(1 << r for r, a in enumerate(tags) if a & (1 << i))
                     for i in range(m)], dtype=np.uint64)
    rhs = [poly_remainder(1 << (i + j%m), modulus) << (m*(j//m))
           for i in range(m) for j in range(n)]
    return left, np.array(rhs, dtype=np.uint64)


def solve(xp, guesses, left, rhs, rank, output_bits):
    """guesses[trial,j] packs the R beta coefficients on input bit j."""
    batch = len(guesses)
    H = (left[None,:,None] & guesses[:,None,:]).reshape(batch, -1)
    Y = xp.broadcast_to(rhs, H.shape).copy()
    used = xp.zeros(H.shape, dtype=bool)
    trial = xp.arange(batch)
    pivots = []
    for r in range(rank):
        bit = xp.uint64(1 << r)
        has = (H & bit) != 0
        possible = has & ~used
        p = possible.argmax(axis=1)
        exists = possible[trial, p]
        pivots.append((p, exists))
        apply = has & exists[:,None]
        apply[trial, p] = False
        H ^= xp.where(apply, H[trial, p, None], xp.uint64(0))
        Y ^= xp.where(apply, Y[trial, p, None], xp.uint64(0))
        used[trial, p] |= exists
    errors = xp.where(used, xp.uint64(0), Y)
    score = xp.zeros(batch, dtype=xp.int32)
    for j in range(output_bits):
        score += ((errors >> xp.uint64(j)) & xp.uint64(1)).sum(axis=1, dtype=xp.int32)
    solution = xp.stack([xp.where(ok, Y[trial,p], xp.uint64(0)) for p,ok in pivots], axis=1)
    return score, solution


def transpose_masks(right, n):
    return [sum(((b >> j) & 1) << r for r,b in enumerate(right)) for j in range(n)]


def search(args):
    xp = np
    if args.gpu:
        import cupy as xp
    m, k = args.m, args.k
    n = m*k
    if args.tags:
        tags = [int(s, 0) for s in args.tags.split(",")]
    elif m == 4 and k in HISTOGRAMS:
        tags = [a for a,h in enumerate(HISTOGRAMS[k], 1) for _ in range(h)]
    else:
        raise ValueError("supply --tags for this field and batch size")
    r = len(tags)
    if not (0 < r <= 63 and n <= 63 and all(0 < a < 1 << m for a in tags)):
        raise ValueError("the packed implementation requires 1..63 valid tags and at most 63 output bits")
    modulus = {3: 0xB, 4: 0x13, 6: 0x43, 12: 0x1053}[m]
    left, rhs = [xp.asarray(v) for v in coefficients(m,k,tags,modulus)]
    rng = np.random.default_rng(args.seed)
    # Exercise the same backend on a guaranteed solution before the search.
    fixture = block_terms(4,2)
    fleft, frhs = [xp.asarray(v) for v in coefficients(4,2,[a for a,b,c in fixture],0x13)]
    fguess = xp.array([transpose_masks([b for a,b,c in fixture],8)],dtype=xp.uint64)
    fscore, fgamma = solve(xp,fguess,fleft,frhs,len(fixture),8)
    assert int(fscore[0]) == 0
    verify(4,2,[(a,b,int(fgamma[0,j])) for j,(a,b,c) in enumerate(fixture)])
    guesses = rng.integers(1 << r, size=(args.batch,n),dtype=np.uint64)
    best = None
    for step in range(args.steps):
        scores, gamma = solve(xp, xp.asarray(guesses), left, rhs, r, n)
        scores = np.asarray(scores) if xp is np else xp.asnumpy(scores)
        winner = int(scores.argmin())
        best = int(scores[winner]) if best is None else min(best, int(scores[winner]))
        if best == 0:
            beta = [int(w) for w in guesses[winner]]
            terms = [(a, sum(((v >> i)&1) << j for j,v in enumerate(beta)), int(gamma[winner,i]))
                     for i,a in enumerate(tags)]
            for i in range(m):
                for j in range(n):
                    out = 0
                    for a,b,c in terms:
                        if a & (1 << i) and b & (1 << j):
                            out ^= c
                    assert out == int(rhs[i*n+j])
            print(json.dumps([row for row in terms if all(row)]))
            return
        keep = max(1, args.batch//8)
        elites = guesses[np.argsort(scores)[:keep]]
        guesses = elites[rng.integers(keep,size=args.batch)].copy()
        for _ in range(2):
            pos = rng.integers(n,size=args.batch)
            flips = rng.integers(r,size=args.batch,dtype=np.uint64)
            guesses[np.arange(args.batch),pos] ^= np.uint64(1) << flips
        guesses[0] = elites[0]
        fresh = max(1,args.batch//16)
        guesses[-fresh:] = rng.integers(1 << r, size=(fresh,n),dtype=np.uint64)
    print(f"m={m} k={k} rank={r} candidates={args.steps*args.batch} "
          f"best_inconsistent_rhs_bits={best} backend={xp.__name__}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--m",type=int,choices=(3,4,6,12),default=4)
    p.add_argument("--k",type=int,default=2)
    p.add_argument("--tags",help="comma-separated left masks, one per candidate product")
    p.add_argument("--gpu",action="store_true")
    p.add_argument("--batch",type=int,default=256)
    p.add_argument("--steps",type=int,default=32)
    p.add_argument("--seed",type=int,default=1121)
    a = p.parse_args()
    if min(a.batch,a.steps,a.k) < 1:
        p.error("batch, steps and k must be positive")
    search(a)
