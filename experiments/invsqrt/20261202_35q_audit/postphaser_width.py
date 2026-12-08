"""
Finite 35Q upper bound for m615625 PC [11620,12088), using an explicit
nine-bit permutation. This construction is intentionally evaluated at its
actual gate count; it serves as a width witness. KMX is built in memory.
"""
from hashlib import sha256
from functools import reduce
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from outer import B,SHA,parse,rename
raw=B.read_bytes()
assert sha256(raw).hexdigest()==SHA
P=raw.decode("ascii").splitlines()
INPUT=[17,21,22,27,30,34,35]
LOCAL=[17,21,22,27,30,34,18,19,20]
OUTPUT=[17,18,19,20,21,30,35]
OUTPHYS=[17,18,19,20,21,30,22]
def truth():
 q=[0]*36;sg=defaultdict(int);allrows=(1<<128)-1
 for i,v in enumerate(INPUT):q[v]=sum((x>>i&1)<<x for x in range(128))
 for row in P[11669:12088]:
  op,a,g=parse(row)
  if g is not None:
   assert op in ("Z","CZ","CCZ","NEG");sg[g]^=reduce(int.__and__,[q[j] for j in a],allrows)
  elif op=="HMR":v,h=a;sg[h]^=q[v];q[v]=0
  elif op=="X":q[a[0]]^=allrows
  elif op=="CX":q[a[1]]^=q[a[0]]
  elif op=="CCX":q[a[2]]^=q[a[0]]&q[a[1]]
  elif op=="SWAP":u,v=a;q[u],q[v]=q[v],q[u]
  else:raise AssertionError(row)
 assert all(not v or i in OUTPUT for i,v in enumerate(q))
 tags=[sg[533]^sg[535],sg[531]^sg[533]^sg[536]]
 fn=[sum((v>>x&1)<<j for j,v in enumerate([q[i] for i in OUTPUT]+tags)) for x in range(128)]
 assert len(set(fn))==128
 return fn,sg
def mcx(controls,t):
 n=len(controls)
 if n<=2:return [" ".join([("X","CX","CCX")[n]]+[f"q{j}" for j in [*controls,t]])]
 dirty=list(range(n-2));assert set(dirty).isdisjoint(controls+[t])
 def cc(a,b,c):return f"CCX q{a} q{b} q{c}"
 seed=cc(controls[0],controls[1],dirty[0])
 mid=[cc(dirty[i-1],controls[i+1],dirty[i]) for i in range(1,n-2)]
 tip=cc(dirty[-1],controls[-1],t)
 return [seed,*mid,tip,*mid[::-1],seed,*mid,tip,*mid[::-1]]
def anf(col):
 a=[col>>x&1 for x in range(128)]
 for j in range(7):
  for x in range(128):
   if x>>j&1:a[x]^=a[x^(1<<j)]
 return [k for k,v in enumerate(a) if v]
def sign(col,coin):
 body=[]
 for mask in anf(col):
  ctr=[LOCAL[j] for j in range(7) if mask>>j&1]
  if len(ctr)<=3:
   body.append(" ".join([["NEG","Z","CZ","CCZ"][len(ctr)],*[f"q{k}" for k in ctr]]))
  else:
   # q10 is a dirty spectator that is restored.
   dirty=10;and_g=mcx(ctr[:-1],dirty);pay=f"CZ q{dirty} q{ctr[-1]}"
   body += and_g+[pay]+and_g[::-1]+[pay]
 return [f"PUSH_CONDITION if b{coin}",*body,"POP_CONDITION"] if body else []
def permutation(fn):
 # Close each open path in the partial injective map with a single new edge.
 image=set(fn);mov={x:y for x,y in enumerate(fn)}
 for x in set(range(128))-image:
  y=x
  while y in mov:y=mov[y]
  mov[y]=x
 # Realize a cycle as transpositions of its head and successive vertices.
 visited=set();rows=[]
 def adj(x,y):
  j=(x^y).bit_length()-1
  assert x^(1<<j)==y
  flip=[f"X q{v}" for k,v in enumerate(LOCAL) if k!=j and not x>>k&1]
  return flip+mcx([v for k,v in enumerate(LOCAL) if k!=j],LOCAL[j])+flip[::-1]
 for x in sorted(mov):
  if x in visited:continue
  visited.add(x);y=mov[x]
  while y!=x:
   assert y not in visited;visited.add(y)
   path=[];z=x
   for j in range(9):
    if (x^y)>>j&1:path.append(adj(z,z^(1<<j)));z^=1<<j
   assert z==y
   for edge in path+path[-2::-1]:rows.extend(edge)
   y=mov[y]
 return rows
def make():
 fn,sg=truth()
 keep=[530,531,532,533,534]
 # h535 and h536 are fresh tag coins; h533+=both and h531+=h536.
 rows=[rename(s,35,18) for s in P[11620:11669]]
 for h in keep:rows.append(f"HMR q19 b{h}")
 for h in [*keep,465,468,469]:rows+=sign(sg[h],h)
 rows+=permutation(fn)
 # Route the nine active output coordinates, then erase both tags in X.
 desired=OUTPHYS+[27,34]
 # The list of nine active tracks is the same on both sides.
 assert set(desired)==set(LOCAL)
 pos=LOCAL.copy()
 for j,w in enumerate(desired):
  if pos[j]==w:continue
  k=pos.index(w);rows.append(f"SWAP q{w} q{pos[j]}");pos[k],pos[j]=pos[j],pos[k]
 rows+=["HMR q27 b535","HMR q34 b536","BIT_INVERT b533 if b535","BIT_INVERT b531 if b536","BIT_INVERT b533 if b536"]
 return rows
def all_cone(rows):
 # Input 7 coherent data bits and every choice of the 10 relevant classical bits.
 # The seven high-output HMR phases are linear in those independent bits.
 count=1<<17;one=(1<<count)-1
 def col(i):
  step=1<<i
  return (one//((1<<(2*step))-1)) * (((1<<step)-1)<<step)
 ids=[*range(530,537),465,468,469]
 new={h:col(7+i) for i,h in enumerate(ids)}
 old=new.copy()
 old[533]^=new[535]^new[536]; old[531]^=new[536]
 def apply(lines,q,coins):
  sign=0;bits={h:new[h] for h in (465,468,469)};stack=[one]
  for line in lines:
   op,a,g=parse(line);on=stack[-1] & (one if g is None else bits[g])
   if op=="PUSH_CONDITION":stack.append(on)
   elif op=="POP_CONDITION":stack.pop()
   elif op=="X":q[a[0]]^=on
   elif op=="CX":q[a[1]]^=q[a[0]]&on
   elif op=="CCX":q[a[2]]^=q[a[0]]&q[a[1]]&on
   elif op=="SWAP":
    u,v=a;d=(q[u]^q[v])&on;q[u]^=d;q[v]^=d
   elif op in ("Z","CZ","CCZ","NEG"):sign^=reduce(int.__and__,[q[j] for j in a],on)
   elif op=="HMR":
    u,h=a;assert on==one;bits[h]=coins[h];sign^=q[u]&bits[h];q[u]=0
   elif op=="BIT_INVERT":bits[a[0]]^=on
   else:raise ValueError(line)
  assert stack==[one]
  return q,sign,bits
 q=[0]*36
 for j,w in enumerate(INPUT):q[w]=col(j)
 # Borrowed dirty data may carry arbitrary information. The cancellation in
 # mcx() is exact for every assignment to each chain's borrowed bits.
 for i in [0,1,2,3,4,5,10]:q[i]=col((i+3)%17)^col((i+8)%17)
 org=apply(P[11669:12088],q.copy(),old)
 q[18],q[35]=q[35],q[18]
 out,sg,bits=apply(rows[49:],q,new)
 out[22],out[35]=out[35],out[22]
 assert (out,sg,bits)==org
 print("04b core: 128 arbitrary inputs x 1,024 coin assignments, all outputs, signs, retained bits match.")
def verify():
 rows=make()
 all_cone(rows)
 assert all("q35" not in s.split() for s in rows)
 # Coupling uses a different basis of the seven HMR outcomes.
 from semantics import run
 from random import Random
 xs=[*range(1,257)]+[Random(i).randint(1,3133452) for i in range(512)]
 def fresh(h,k):return Random(h+100000*k).getrandbits(len(xs))
 def orig(h,k):
  return fresh(h,k) ^ (fresh(535,k) if h==533 else 0) ^ (fresh(536,k) if h in (531,533) else 0)
 before=run(P,xs,orig)
 after=run(P[:11620]+["SWAP q35 q18"]+rows+["SWAP q35 q22"]+P[12088:],xs,fresh)
 assert before==after
 from semantics import expected_cost
 scope=P[:11620]+rows+P[12088:]
 delta=expected_cost(scope)["CCX"]-expected_cost(P)["CCX"]
 print("04b full",len(rows),"physical gates, delta",delta,"35Q; outputs/phase/all classical bits",len(xs))
if __name__=="__main__":verify()
