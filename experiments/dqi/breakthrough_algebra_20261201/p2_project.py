"""Small-window certificates for the projected 24-bit multipliers in B18/B23/B30/B32.

Extract only the contiguous CCX/CX segment of each archived reverse window.
The field test treats every independent projected output dual as a scalar.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'shared_scalar_rank'))
import p3_read as p
from p2_cubic import rank, basis, apply, xors, span
from single_product import solve_coordinates
rngs=[(115993345,116008135),(117336717,117351172),(122510134,122545174),(123246000,123260277)]
def windows():
 p.BLOCKS=[(n,s,hi) for (n,s,_),(lo,hi) in zip(p.BLOCKS,rngs)]
 for (lo,hi),(n,ops) in zip(rngs,p.extract()):
  at=[i for i,o,q,b,c in ops if lo<=i<=hi and o=='CCX']
  win=[(o,q) for i,o,q,b,c in ops if at[0]<=i<=at[-1]]
  assert all(b is None and c is None for i,o,q,b,c in ops if at[0]<=i<=at[-1])
  assert all(o in ('CCX','CX') for o,q in win)
  state=[1<<j for j in range(900)];inputs=[]
  for o,q in win:
   if o=='CX':state[q[1]]^=state[q[0]]
   else:
    a,b,t=q;assert max(state[a],state[b]).bit_length()<=900
    inputs.append((state[a],state[b]));state[t]^=1<<(899+len(inputs))
  directions=[v>>900 for v in state]
  for o,q in reversed(win):
   if o=='CX':directions[q[1]]^=directions[q[0]]
  assert all(apply(directions,v)==0 for ab in inputs for v in ab)
  out=[sum((1<<j) for j,v in enumerate(directions) if v>>i&1) for i in range(len(inputs))]
  yield n,at,win,[(a,b,c) for (a,b),c in zip(inputs,out)]
def chunks(T):
 i=0;blocks=[]
 while i<len(T):
  j=i
  while j<len(T) and all(rank(r[k] for r in T[i:j+1])<=4 for k in range(3)):j+=1
  blocks.append(T[i:j]);i=j
 return blocks
from recognize import irreducible
from single_product import carryless,poly_remainder
def partial(T):
 L,R,G=zip(*T)
 A,B,C=[solve_coordinates(basis(v),v) for v in (L,R,G)]
 d=rank(G); I=[1<<i for i in range(24)]
 slices=[[xors(a for a,b,c in zip(A,B,C) if b>>j&c>>i&1) for j in range(24)] for i in range(d)]
 inv=solve_coordinates(slices[0],I)
 ms=[[apply(h,v) for v in inv] for h in slices]
 for gen in ms[1:]:
  orbit=[1]
  for _ in range(24):orbit.append(apply(gen,orbit[-1]))
  if rank(orbit[:24])<24:continue
  f=(1<<24)|solve_coordinates(orbit[:24],orbit[24:])[0]
  if irreducible(f,24):break
 else:raise AssertionError("missing field")
 assert all(apply(h,gen[j])==apply(gen,h[j]) for h in ms for j in range(24))
 S=solve_coordinates(orbit[:24],[h[0] for h in ms]); assert rank(S)==d
 mul=lambda a,b:poly_remainder(carryless(a,b),f)
 def power(a,n):
  y=1
  while n:
   if n&1:y=mul(y,a)
   a=mul(a,a);n>>=1
  return y
 g=next(z for h in range(2,300) if (z:=power(h,((1<<24)-1)//15)) and power(z,3)!=1 and power(z,5)!=1)
 # Work on binary linear dual V^*: annihilator of S consists of output values
 # invisible to the restricted scalar/form. Transpose multiplication by g
 # rather than using a separately chosen trace-dual basis.
 rc=basis(S); piv=[z.bit_length()-1 for z in rc]
 ker=[(1<<i)|sum(((z>>i)&1)<<p for p,z in zip(piv,rc)) for i in range(24) if i not in piv]
 assert rank(ker)==24-d and not any((v&s).bit_count()%2 for s in S for v in ker)
 action=[mul(g,1<<i) for i in range(24)]
 def tract(v):
  return sum(((z&v).bit_count()%2)<<i for i,z in enumerate(action))
 K=set(span(ker))
 core=[k for k in K if {tract(k),tract(tract(k)),tract(tract(tract(k)))} <= K]
 closure=set(ker)
 for _ in range(3):closure.update(tract(x) for x in list(closure))
 if len(ker)>4:
  # A nondegenerate dual pairing suffices; take the constant coefficient of x*y.
  dual_basis=[sum((mul(1<<i,1<<j)&1)<<j for j in range(24)) for i in range(24)]
  c0=next(v for v in core if v)
  c1=next(v for v in K if v not in core)
  x,y=solve_coordinates(dual_basis,[c0,c1])
  theta=mul(y,power(x,(1<<24)-2))
  assert next(e for e in range(1,7) if power(theta,16**e)==theta)==6
  if len(ker)==6:
   for v in K:
    z=v
    for _ in range(5):
     z=tract(z)
    assert z in K  # K stable under the subfield GF(4).
 return f,len(ker),rank(core),rank(closure)

def check_local_bound():
 # First hyperplane in the standard trace pairing. Every other binary
 # hyperplane of GF(16) is its scalar translate.
 from itertools import combinations
 mul=lambda a,b:poly_remainder(carryless(a,b),0x13)
 def trace(a):
  result=a
  for _ in range(3):
   a=mul(a,a)
   result ^= a
  return result
 H=[j for j in range(1,16) if trace(j)==0]
 inverse={a:next(b for b in range(1,16) if mul(a,b)==1) for a in range(1,16)}
 triples=[(a,b,c) for a,b,c in combinations(H,3)
          if a^b^c and inverse[a]^inverse[b]^inverse[c]==0]
 assert H==[1,2,3,4,5,6,7] and triples==[(2,3,6),(4,5,7)]
 print("GF(16) trace-zero hyperplane independent inverse-zero witnesses",triples)


if __name__ == "__main__":
 check_local_bound()
 for n,at,w,T in windows():
  blocks=chunks(T)
  f,k,core,closure=partial(T)
  assert [k,core,closure]=={18:[4,4,4],23:[5,4,8],30:[4,4,4],32:[6,4,8]}[n]
  # Full GF(16) product on all unprojected sites, including 10 at B18/B30.
  from recognize import recognize
  widths=[]
  for b in blocks:
   dims=[rank(row[j] for row in b) for j in range(3)]
   assert dims[:2]==[4,4]
   if dims[-1]==4:assert recognize(b,4) is not None
   widths.append((len(b),dims[-1]))
  # Any two F16 evaluation output lines in the kernel closure meet K in
  # binary ranks bounded by (4,k-4) when one is the core. Otherwise, each
  # rank is <=k-4, by projection along the core. Outside the closure rank=0.
  deleted={0:0,1:1,2:3,3:5,4:9}
  max_hits=9 if k==4 else max(9+deleted[k-4],2*deleted[k-4])
  assert len(T)==99-max_hits
  print(f"B{n} CCX endpoints {at[0]}..{at[-1]} original {len(T)}, site (count,out-rank) "
        f"{widths}; field {hex(f)}; kernel/core/closure ranks {k}/{core}/{closure}; "
        f"11-site optimum {99-max_hits}.")

