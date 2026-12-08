"""Deterministic measurement-order search for the rank-eight InvNorm tail.

Bit e of a mask denotes its value in exponent class e. q32 holds F1.
Among the diagonal costs retained here, a raw zero pair and one quantum
flag form a CCZ. Wider nested predicates use helper ANDs and free HMR
corrections. All decisions selected by the search are compiled and checked
by tail_rank8.py.
"""
from functools import lru_cache
import heapq,itertools
N=11; full=(1<<N)-1; F=[full^((1<<i)-1) for i in range(N)]; A=F[1]
X=F[2]^F[10];Y=F[3]^F[9];Z=F[5]^F[7]
init=tuple(sorted([X,Y,Z,F[4],F[6],F[8]]))
pairs={X:(F[2],F[10]),Y:(F[3],F[9]),Z:(F[5],F[7])}
def span(cols):
 v=[0]
 for x in cols:v += [a^x for a in v] if x not in v else []
 return v
def reduce(v,basis):
 for x in basis:
  y=x^v
  if y<v:v=y
 return v
def rref(cols):
 v=[]
 for c in cols:
  r=reduce(c,v)
  if r:v=sorted([x if x^r>x else x^r for x in v]+[r],reverse=True)
 return v
@lru_cache(None)
def info(s):
 base=[full,A,*s]
 S=span(base); free=rref([a&b for i,a in enumerate(base) for b in base[i:]])
 reps=sorted({reduce(x,free) for x in range(full+1)})
 # A live flag L with first set class i can be multiplied by a function of
 # the next k-i raw zero pairs using at most 2(k-i)-1 nonlinear gates.
 # Any subset of the classes i..k-1 admits a nested AND/complement form.
 pay={}
 for val in S:
  if not val:continue
  low=(val&-val).bit_length()-1
  if low==0:continue
  for k in range(low+1,N):
   tail=val&((1<<k)-1)
   ev=tail
   while ev:
    r=reduce(ev,free)
    if r and (r not in pay or pay[r][0]>2*(k-low)-1):pay[r]=(2*(k-low)-1,ev,val,k)
    ev=(ev-1)&tail
 return S,free,reps,pay
@lru_cache(None)
def solve(s,remaining):
 # Each classical outcome is independent and uniform. The search compares
 # measurements of the named live flags and optional restoration of a pair.
 S,free,reps,pay=info(s)
 val={a:(1e6 if s or a else 0) for a in reps}; act={a:('done',) for a in reps}
 for v in s:
  sub=tuple(x for x in s if x!=v);cost=solve(sub,remaining)
  for a in reps:
   n=(cost[a]+cost[a^v])/2
   if n<val[a]:val[a]=n;act[a]=('cut',v,sub)
 if remaining:
  for interval,(a,b) in pairs.items():
   if interval not in s or a in S:continue
   if not any(((x&y)^a) in S for i,x in enumerate(S) for y in S[i:]):continue
   sup=tuple(sorted([v for v in s if v!=interval]+[a,b]))
   cost=solve(sup,remaining-1)
   for z in reps:
    if cost[z]+1<val[z]:val[z]=cost[z]+1;act[z]=('rec',interval,sup)
 # Closure of disjoint sign corrections via Dijkstra on the phase quotient.
 initial=[(v,r) for r,v in val.items() if v<1e6];heapq.heapify(initial)
 charges=list(pay.items())
 while initial:
  v,r=heapq.heappop(initial)
  if v!=val[r]:continue
  for q,(w,ev,L,k) in charges:
   t=r^q
   if v+w<val[t]:
    val[t]=v+w;act[t]=('pay',ev,L,k,r);heapq.heappush(initial,(v+w,t))
 out=[val[reduce(x,free)] for x in range(full+1)]
 actions[s,remaining]=act
 return out
actions={}
if __name__=='__main__':
 import sys
 b=int(sys.argv[1]) if len(sys.argv)>1 else 1
 print(b,solve(init,b)[0],solve.cache_info(),flush=True)

