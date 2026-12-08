"""Optimistic lower bound using every freely restorable historical signal.

The 11,057 basis witnesses cover up to three lower payload variables, for
each legal leading group. Fixed-class degree-three polynomials are thus
checked by interpolation. The history grants all class indicator snapshots
and unbounded workspace. Every sum of class-only cubics in this history
counts as one gate here. Reproduces the 6.5 result for the same named
measurement and reconstruction family as tail_rank8_search.py.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import post_norm_snapshots as p
from postphaser import parse
from itertools import combinations
rows=[]
for pp in range(0,21,2):
 for leading in (1,2,3):
  for degree in range(4):
   for ix in combinations(range(pp),degree):
    v=(leading<<pp)+sum(1<<j for j in ix)
    if v<=p.MAX_X:rows.append(v)
from hashlib import sha256
source=p.SOURCE.read_bytes()
assert sha256(source).hexdigest()==p.DIGEST
ops=[parse(l) for l in source.decode('ascii').splitlines()]
raw,cls,hist=p.history(ops,rows);one=(1<<len(rows))-1
def exp(m):return sum(c for i,c in enumerate(cls) if m>>i&1)
F=[2048-(1<<j) for j in range(11)]
def clean(s):
 live=p.columns([one,*raw,exp(F[1]),*(exp(v) for v in s)])
 a0=live.copy()
 while True:
  more=p.columns(live+p.intersect(hist,p.quadratic(live)))
  if len(more)==len(live):break
  live=more
 return a0,live

def cubic(L):return p.columns([*p.quadratic(L),*(a&b&c for a,b,c in combinations(L,3))])

import tail_rank8_search as dp
from functools import lru_cache
saved=dp.info
import time
z=time.time();affected=[0]
@lru_cache(None)
def relaxed(s):
 S,free,reps,paid=saved(s);paid=paid.copy()
 st,L=clean(s);new=p.intersect(cls,cubic(L))
 def dec(u):return sum(1<<i for i,c in enumerate(cls) if u&c)
 signs=dp.span([dec(a) for a in new])
 for a in signs:
  r=dp.reduce(a,free)
  if r and (r not in paid or paid[r][0]>1):
   paid[r]=(1,a,0,0);affected[0]+=1
 return S,free,reps,paid
def activate():
 dp.solve.cache_clear()
 dp.info=relaxed

if __name__=='__main__':
 activate()
 print('relaxed',dp.solve(dp.init,3)[0],affected,time.time()-z)

