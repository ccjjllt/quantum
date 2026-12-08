"""Exact costs for the two specified inverse-row carry-pebble action dictionaries."""
from fractions import Fraction
from collections import deque
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"20261202_tgate_carry"))
from midrow_pebble import unpaid

def solve(n,slots,ccz_leaf):
    start=(0,0,0)
    finish=(n,0,0)
    def actions(state):
        frontier,cache,debt=state
        if state==finish:
            return
        for j in range(n):
            bit=1<<j
            if bit&cache:
                after=cache^bit
                yield 0,(frontier,after,unpaid(after,debt)),(frontier,after,unpaid(after,debt^bit))
            elif j<=frontier and cache.bit_count()<slots and ((cache<<1)|1)&bit:
                after=cache|bit
                s=(max(frontier,j+1),after,unpaid(after,debt))
                yield 1,s,s
            if ccz_leaf and bit&debt&((cache<<2)|2):
                s=(frontier,cache,debt^bit)
                yield 1,s,s
    index={start:0}
    queue=deque([start])
    edges=[]
    while queue:
        outgoing=[]
        for cost,a,b in actions(queue.popleft()):
            for s in (a,b):
                if s not in index:
                    index[s]=len(index)
                    queue.append(s)
            outgoing.append((cost,index[a],index[b]))
        edges.append(outgoing)
    assert [i for i,e in enumerate(edges) if not e]==[index[finish]]
    v=[Fraction(0)]*len(edges)
    while True:
        changed=False
        for i,e in enumerate(edges):
            if e:
                t=min(cost+(v[a]+v[b])/2 for cost,a,b in e)
                assert t>=v[i]
                if t!=v[i]:
                    v[i]=t
                    changed=True
        if not changed:
            # Zero-cost moves can only remove stored values. An infinite
            # nonterminal path must therefore contain infinitely many paid moves.
            return 1+v[0]   # unchanged terminal CCX

if __name__=="__main__":
    delta=[Fraction(0),Fraction(0)]
    for n,multiplicity in ((4,1),(5,1),(6,2),(7,13)):
        base=solve(n,3,False)
        assert base==solve(n,3,True)
        two=[solve(n,2,allow) for allow in (False,True)]
        for i in range(2):
            delta[i]+=multiplicity*(two[i]-base)
        print(n,multiplicity,base,*two)
    assert delta==[Fraction(1607,32),Fraction(1229,32)]
    print("17-row deltas in the restricted dictionaries",*delta)
