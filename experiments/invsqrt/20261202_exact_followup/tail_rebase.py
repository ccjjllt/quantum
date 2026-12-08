"""Adaptive rank-eight InvNorm flag-erasure search on the eleven class values.

The live space contains the constant and F1. Each hyperplane step can choose
any one-bit measurement and arbitrary surviving affine coordinates. Beyond
the given depth it measures a named threshold or a selected basis vector.
A reconstruction computes one previously hidden threshold by one product.
The reported cost is the expected charge inside this search family. The
--relax-cubic switch additionally lets one gate pay any sum of pure class
cubic signs, making that setting an algebraic relaxation.

For a live affine a whose lowest set exponent is i, a zero pair U at i+1
satisfies a*U = a plus the indicator of class i. Let x,y be the two raw
bits. A single CCZ on a,b XOR x,c XOR y can pay a*b*c and that indicator
together. At e>=i+1 both raw bits vanish. At e<=i the products ab and ac
coincide with b(i)*a and c(i)*a. The remaining terms are Clifford signs.
Larger tested charges also include nested raw-pair signs.
"""
from functools import lru_cache
from itertools import combinations,product
from collections import Counter
from array import array
from heapq import heappush,heappop,heapify
import sys,time
W=2047
F=[2048-(1<<i) for i in range(11)]
A=F[1]
basis_start=(F[2]^F[10],F[3]^F[9],F[5]^F[7],F[4],F[6],F[8])
HIDDEN=[F[i] for i in (2,3,5,7,9,10)]
HPL=2
budget=2
cubic=1
before_rebuild=False
inf=10000
starts=time.time()
def basis(seq):
 p={}
 for v in seq:
  for j in sorted(p,reverse=True):
   if v>>j&1:v^=p[j]
  if v:
   j=v.bit_length()-1
   for k,w in p.items():
    if w>>j&1:p[k]^=v
   p[j]=v
 return tuple(sorted(p.values(),reverse=True))
def span(seq):
 v=[0]
 for x in seq:v.extend([q^x for q in v])
 return v
FIX=basis([W,A])
def red(v,B):
 for b in B:
  if b^v<v:v^=b
 return v
def canon(seq):
 return basis([red(x,FIX) for x in seq])
NAMES=tuple(F[i] for i in range(2,11))+basis_start[:3]+tuple((F[i]^F[j]) for i,j in combinations(range(2,11),2))
@lru_cache(None)
def plus(S,x):
 return canon((*S,x))
@lru_cache(None)
def named(S):
 masks=set(span(S))
 out=[]
 for x in NAMES+S:
  x=red(x,FIX)
  if x in masks and red(x,basis(out)):
   out.append(x)
   if len(out)==len(S):break
 return tuple(out)
@lru_cache(None)
def child(S,allhyper):
 bs=named(S);out=[]
 for c in range(1,1<<len(bs)):
  if not allhyper and c.bit_count()!=1:continue
  j=(c&-c).bit_length()-1;v=bs[j]
  sub=canon([m^(v if c>>h&1 else 0) for h,m in enumerate(bs)])
  out.append((v,sub))
 return out
@lru_cache(None)
def cosets(B):
 redv=array('H',(red(x,B) for x in range(2048)))
 reps=tuple(sorted(set(redv)))
 ix={x:i for i,x in enumerate(reps)}
 return reps,redv,array('H',(ix[v] for v in redv))
@lru_cache(None)
def rankgeometry(S):
 bs=FIX+S;D=basis([a&b for i,a in enumerate(bs) for b in bs[i:]])
 reps,rv,idx=cosets(D)
 return reps,rv,idx,D
@lru_cache(None)
def geometry(S):
 reps,rv,idx,D=rankgeometry(S)
 masks=span(FIX+S)
 subset=set(masks)
 qs={a&b for i,a in enumerate(masks) for b in masks[i:]} if S else set()
 make=tuple(x for x in HIDDEN if x not in subset and any(p^x in subset for p in qs))
 if len(reps)==1:return (),make
 costs={}
 for L in masks:
  if L!=0:
   i=(L&-L).bit_length()-1
   if 0<i<10 and (qq:=rv[1<<i]):costs[qq]=1
 if cubic:
  bs=FIX+S
  cubbasis=basis(rv[a&b&c] for a,b,c in combinations(bs,3))
  if cubic==2:
   for zz in span(cubbasis):
    if zz:costs[zz]=1
  else:
   for g in qs:
    gs=basis(rv[g&a] for a in bs)
    for zz in span(gs):
     if zz:costs[zz]=1
    if all(t in costs for t in span(cubbasis) if t):break
 # Pay a flag cubic and one raw zero-pair event with one mixed CCZ.
 if cubic and len(costs)<len(reps)-1:
  bs=FIX+S
  for a in masks:
   if not a:continue
   i=(a&-a).bit_length()-1
   if not 0<i<10:continue
   delta=rv[1<<i]
   for g in {a&b for b in masks}:
    gs=basis(rv[g&m] for m in bs)
    for zz in span(gs):
     if zz^delta:costs[zz^delta]=1
   if len(costs)+1==len(reps):break
 # raw pay spans arbitrary early intervals of L at cost 2*d-1; unique reps only.
 for d in range(2,10):
  if len(costs)+1==len(reps):break
  for L in masks:
   if not L:continue
   low=(L&-L).bit_length()-1
   if not low or low+d>10:continue
   r=L&((1<<(low+d))-1)
   ev=r
   while ev:
    if (qq:=rv[ev]) and qq not in costs:costs[qq]=2*d-1
    ev=(ev-1)&r
 return tuple((idx[x],w) for x,w in costs.items()),make

@lru_cache(None)
def solve(S,b,h):
 reps,rv,idx,D=rankgeometry(S); charges,make=geometry(S)
 val=[inf]*len(reps)
 if not S:val[0]=0
 for x,sub in child(S,h>0):
  cv=solve(sub,b,max(0,h-1))
  subix=rankgeometry(sub)[2]
  for j,a in enumerate(reps):
   v=(cv[subix[a]]+cv[subix[a^x]])*0.5
   if v<val[j]:val[j]=v
 if b:
  for sup in set(plus(S,x) for x in make):
   # If only one replacement has value, its complement is equivalent modulo S.
   cv=solve(sup,b-1,0 if before_rebuild else h); tab=rankgeometry(sup)[2]
   for j,a in enumerate(reps):
    v=cv[tab[a]]+1
    if v<val[j]:val[j]=v
 if charges:
  Q=[(v,j) for j,v in enumerate(val) if v<inf];heapify(Q)
  while Q:
   v,j=heappop(Q)
   if v!=val[j]:continue
   for z,w in charges:
    t=j^z
    if v+w<val[t]:val[t]=v+w;heappush(Q,(v+w,t))
 return tuple(val)
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument("--hyperplanes", type=int, default=2)
 parser.add_argument("--rebuilds", type=int, default=2)
 parser.add_argument("--first-space", action="store_true")
 parser.add_argument("--before-rebuild", action="store_true")
 parser.add_argument("--relax-cubic", action="store_true")
 args=parser.parse_args()
 HPL,budget=args.hyperplanes,args.rebuilds
 before_rebuild=args.before_rebuild
 cubic=2 if args.relax_cubic else 1
 if args.first_space:
  HIDDEN[:]=F[2:]
  checks=(0xaa,0x30c,0x550)
  basis_start=basis([x for x in range(2048) if not any((x&m).bit_count()%2 for m in checks)])
 print('search',args,flush=True)
 print(solve(canon(basis_start),budget,HPL)[0],solve.cache_info(),geometry.cache_info(),round(time.time()-starts,2),flush=True)

