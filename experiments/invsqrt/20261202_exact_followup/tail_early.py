"""Test accelerated HMR after the last use of a CRT selector.

Each S contains the constant and F1 and can be prepared by an affine change
of basis from the selected rank-eight encoding. At its earliest feasible
cut, every still-needed CSWAP selector belongs to S. Add every same-cut
quadratic of all data and surviving flags through final raw output. Each
class has all three leading payloads and all permitted zero/single/pair
lower-bit columns. At fixed class all CRT payload wires are affine, so these
witnesses determine each tested polynomial of payload degree at most two.
"""
import sys
from pathlib import Path
from functools import lru_cache
sys.path.insert(0,"experiments/invsqrt/20261202_exact_followup")
import post_norm_snapshots as snap
from postphaser import parse,pack_rows,step
from post_suffix import trace

from hashlib import sha256
source=snap.SOURCE.read_bytes()
assert sha256(source).hexdigest()==snap.DIGEST
ops=[parse(l) for l in source.decode("ascii").splitlines()]
rows=snap.samples();ones=(1<<len(rows))-1;classes=[sum(1<<i for i,x in enumerate(rows) if 10-(x.bit_length()-1)//2==e) for e in range(11)]
def bas(vs):
 p={}
 for v in vs:
  while v and (j:=v.bit_length()) in p:v^=p[j]
  if v:p[v.bit_length()]=v
 return p
def fullreduce(v,p):
 a=0
 while v:
  j=v.bit_length()
  if j in p:v^=p[j]
  else:
   b=1<<(j-1);v^=b;a^=b
 return a
def expand(m):return sum(c for i,c in enumerate(classes) if m>>i&1)
wires=list(range(22))+[35]; q=[*pack_rows(rows,range(22)),*([0]*14)];sw=iter(snap.switches())
for pc,q in trace(ops,q,ones):
 if pc==33919:break
D=lambda:[ones]+[q[i] for i in wires]; states=[D()]
indices=[]
for pc,(op,a,guard) in enumerate(ops[33918:34446],33918):
 if op=='CSWAP':
  m,l,r=next(sw);indices.append((pc,m));dd=expand(m)&(q[l]^q[r]);q[l]^=dd;q[r]^=dd
  states.append(D())
 elif a[-1]!=23:step(q,op,a,ones)
assert q[:22]==pack_rows(rows,range(22))
states.append(D())
def data(t):
 B=list(bas(v for st in states[t:] for v in st).values())
 P=bas(v&w for st in states[t:] for i,v in enumerate(st) for w in st[i:])
 # residues are localized to each exponent/payload class and reduced once
 dc=[fullreduce(v,P) for v in classes]
 features=[[fullreduce(c&v,P) for c in classes] for v in B]
 return dc,features
def dmat(S,dat):
 dc,features=dat
 def lin(m,cols):
  x=0
  while m:
   b=m&-m;m^=b;x^=cols[b.bit_length()-1]
  return x
 SS=[2047,2046,*S]
 P=bas([lin(a&b,dc) for j,a in enumerate(SS) for b in SS[j:]]+[lin(a,cols) for a in SS for cols in features])
 # Return masks whose physical expansions are now zero when reduced by P.
 ix={};hits=[]
 for i,t in enumerate(dc):
  u=fullreduce(t,P);co=1<<i
  while u and (j:=u.bit_length()) in ix:
   w,c=ix[j];u^=w;co^=c
  if u:ix[u.bit_length()]=u,co
  else:hits.append(co)
 return hits

def audit_erasures():
    import tail_rebase as rb
    from collections import Counter
    start = rb.canon(rb.basis_start)
    spaces = {start}
    for rank in reversed(range(1,len(start)+1)):
        for space in list(spaces):
            if len(space) == rank:
                spaces.update(s for _,s in rb.child(space,True))
    by_time = Counter()
    combined = lru_cache(None)(data)
    for space in spaces:
        masks = set(rb.span(rb.FIX + space))
        cut = 1 + max((i for i, (_,m) in enumerate(indices) if m not in masks), default=-1)
        recovered = dmat(space,combined(cut))
        assert len(recovered) == len(rb.rankgeometry(space)[3])
        by_time[cut] += 1
    assert len(spaces)==2825
    print("Free class-sign space unchanged for all 2825 retained flag spaces:", sorted(by_time.items()))


def paid_event():
    # states[27] is the cut immediately after the 27th switch. Index zero is one.
    assert indices[26:]==[(34303,206),(34315,602)] and len(states)==30
    y = states[27][1:]
    x = states[-1][1:]
    L, M = expand(1872), expand(602)
    term = y[8] & (y[5]^y[7]^y[9]^y[17]^M)
    target = L & (term^y[17]^x[1]^x[3]^x[4]^x[5]^x[9]^x[11]^x[12]^x[13])
    assert target == classes[8]
    print("Class e=8: one CCZ and nine CZs reproduce all 2297 class-basis witnesses.")


if __name__=="__main__":
    audit_erasures()
    paid_event()

