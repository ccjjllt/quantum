"""Adaptive single raw zero-pair cache in the named rank-eight erasure scheduler."""
from functools import cache
from heapq import heapify, heappop, heappush
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261202_exact_followup"))
import tail_rank8_search as old


@cache
def state(s):
    span, free, reps, _ = old.info(s)
    quotient = tuple(old.reduce(x, free) for x in range(2048))
    # Each class sign obtains a price from the shortest raw-pair extension.
    # Keep separate intervals to reprice them when a helper persists.
    options = {}
    for control in span:
        if not control:
            continue
        i = (control & -control).bit_length()-1
        if i == 0:
            continue
        for k in range(i+1, 11):
            tail = control & ((1 << k)-1)
            ev = tail
            while ev:
                r = quotient[ev]
                if r:
                    options.setdefault(r, set()).add((i,k))
                ev = (ev-1) & tail
    rec = []
    for interval,(lo,hi) in old.pairs.items():
        if interval not in s or lo in span:
            continue
        child = tuple(sorted([f for f in s if f!=interval]+[lo,hi]))
        flag_product = any((a & b) ^ lo in span for j,a in enumerate(span) for b in span[j:])
        raw = []
        for i in range(1,10):
            if ((lo ^ (1<<i)) in span and any((a&((1<<(i+1))-1)) == 1<<i for a in span)):
                raw.append(i)
        rec.append((child, flag_product, tuple(raw)))
    return reps,quotient,options,rec


@cache
def solve(s, remaining, held, allowed, extended):
    reps,quotient,options,rec = state(s)
    v = {r:0 if not s and not r else 1e6 for r in reps}
    for f in s:
        child=tuple(x for x in s if x!=f)
        cq,cost=solve(child,remaining,held,allowed,extended)
        for r in reps:
            c=(cost[cq[r]]+cost[cq[r^f]])/2
            if c<v[r]:v[r]=c
    if remaining:
        for child,fprod,raw in rec:
            if not (fprod or any(held>>i & 1 for i in raw)):
                continue
            cq,cost=solve(child,remaining-1,held,allowed,extended)
            for r in reps:
                v[r]=min(v[r],1+cost[cq[r]])
        if not extended:
            span=old.info(s)[0]
            for i in range(1,10):
                if not held>>i&1:continue
                if not any((a & ((1<<(i+1))-1)) == 1<<i for a in span):continue
                for f in {1<<i,old.F[i],old.F[i+1]}:
                    if f in span or f^(1<<i) not in span:continue
                    child=tuple(sorted((*s, f)))
                    cq,cost=solve(child,remaining-1,held,allowed,True)
                    for r in reps:
                        v[r]=min(v[r],1+cost[cq[r]])
    # Initially disabled caches may be acquired at any observed transcript.
    for i in range(1,10):
        bit=1<<i
        if allowed & bit and not held & bit and held.bit_count() < MAX_HELD:
            cq,cost=solve(s,remaining,held|bit,allowed,extended)
            for r in reps:
                v[r]=min(v[r],1+cost[cq[r]])
    q=[(d,r) for r,d in v.items() if d<1e6]
    heapify(q)
    pays=[]
    for event,choices in options.items():
        best=min(2*(k-i)-1 - ((held>>i)&((1<<(k-i))-1)).bit_count() for i,k in choices)
        pays.append((event,best))
    while q:
        d,r=heappop(q)
        if v[r]!=d:continue
        for event,w in pays:
            t=r^event
            if d+w < v[t]:
                v[t]=d+w
                heappush(q,(d+w,t))
    return quotient,v


MAX_HELD=1

if __name__=="__main__":
    MAX_HELD=int(sys.argv[1])
    for mask in map(int,sys.argv[2:]):
        print(mask,solve(old.init,3,0,mask,False)[1][0], flush=True)
        solve.cache_clear()
