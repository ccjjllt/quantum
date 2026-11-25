import base64, hashlib, io, sys, time, zlib
import numpy as np
sys.path.insert(0,'/Users/zhaohuaxiang/ccjjllt/quantum/data/competition')
import kickmix as km
t0=time.time()
def log(*a): print(f"[{time.time()-t0:6.1f}s]",*a,flush=True)
NV=1219; OUTS=[o for o in range(35) if o%7!=6]
ADDR=np.arange(NV); BANK,LOW=ADDR>>4,ADDR&15
LOW_ANDS=[((2,),3),((0,1),2),((0,1),3),((0,2),3),((1,2),3),((0,1,2),3)]
QUADS=[(0,1),(0,2),(1,2),(0,3),(1,3)]
fun=lambda f:int.from_bytes(np.packbits(np.asarray(f,bool),bitorder='little').tobytes(),'little')
ALL=fun(np.ones(NV,bool))
src=np.load('/tmp/qcc_sub.npz',allow_pickle=False)
W=np.asarray(src['angle_words'],np.int64)  # W17 = base+v17 dead changes
te=np.asarray(src['tree_edges'],np.int64)
AMP=np.zeros((NV,75)); vec=np.zeros((NV,76)); vec[:,0]=1.0
for r,(p,c) in enumerate(te):
    AMP[:,r]=np.abs(vec[:,p]); th=np.pi*W[:,r]/64; pv,cv=vec[:,p].copy(),vec[:,c].copy()
    vec[:,p]=np.cos(th)*pv-np.sin(th)*cv; vec[:,c]=np.sin(th)*pv+np.cos(th)*cv
dead=AMP<1e-9

def basis_of(vs):
    b={}
    for v in vs:
        w=v
        while w:
            q=w.bit_length()-1
            if q in b: w^=b[q]
            else: b[q]=w; break
    return b
def red(b,v):
    w=v
    while w:
        q=w.bit_length()-1
        if q in b: w^=b[q]
        else: return w
    return 0

def word_bits(Wx,k): return np.zeros((35,NV),bool) if k<0 else np.stack([((Wx[:,5*k+j]>>i)&1).astype(bool) for j in range(5) for i in range(7)])
# ---- builder (from v18 cell 5) ----
class Lin:
    def __init__(self): self.b={}; self.add(fun(np.ones(NV,bool)),frozenset(['1']))
    def red(self,v,c):
        while v:
            t=v.bit_length()-1
            if t not in self.b: return v,c
            pv,pc=self.b[t]; v^=pv; c=c^pc
        return 0,c
    def add(self,v,c):
        v,c=self.red(v,c)
        if v: self.b[v.bit_length()-1]=(v,c)
    def expr(self,v):
        r,c=self.red(v,frozenset()); assert r==0; return c-{'1'},'1' in c
def controls(su,cu,sv,cv):
    for qa in sorted(su):
        inA=qa in sv; s2=(sv^su) if inA else sv; cand=[q for q in s2 if q!=qa]
        if cand: break
    qb=min(cand); pre=[('CX',q,qa) for q in sorted(su) if q!=qa]+([('X',qa)] if cu else [])
    pre+=[('CX',q,qb) for q in sorted(s2) if q not in (qb,qa)]+([('CX',qa,qb)] if inA else [])
    return pre+([('X',qb)] if cv^(cu if inA else False) else []),qa,qb
def build_loader(P,sel,wq,anc0=46):
    inv=lambda s:s[::-1]; swap=P['early']>0; nb,nmix=(66,9) if swap else (68,8); ops,names,recs,L=[],['1'],[],Lin(); free=iter(range(anc0,128))
    def track(q,f): names.append(q); L.add(f,frozenset([q]))
    for i,q in enumerate(sel): track(q,fun((ADDR>>i)&1))
    for j,(x,y) in enumerate(QUADS):
        ops.append(('CX',wq[7*j+5],wq[7*j+6])); track(wq[7*j+6],fun((LOW>>x)&1 & (LOW>>y)&1))
    def compute(u,v,q=None):
        pre,qa,qb=controls(*L.expr(u),*L.expr(v)); q=next(free) if q is None else q
        ops.extend(pre+[('CCX',qa,qb,q)]+inv(pre)); return q,pre,qa,qb
    def uncompute(q,pre,qa,qb): ops.extend(pre+[('HMR',q),('CZ',qa,qb)]+inv(pre))
    def cache(u,v): recs.append(compute(u,v)); track(recs[-1][0],u&v)
    gens=[sum(((x>>i)&1)<<x for x in range(77)) for i in range(7)]
    up=lambda b: fun(np.array([(b>>i)&1 for i in range(77)],bool)[BANK])
    def pair(row):
        u=v=0
        for i in row[:3]: u^=gens[i] if i<255 else 0
        for i in row[3:]: v^=gens[i] if i<255 else 0
        return u,v
    for row in P['ands'][:nb]:
        u,v=pair(row); gens.append(u&v); cache(up(u),up(v))
    if swap:
        (u1,v1),(u3,v3)=pair(P['ands'][66]),pair(P['ands'][67]); e1=compute(up(u1),up(v1)); names+=[e1[0],e1[0]]; i1,i3=len(names)-2,len(names)-1
    lb=[fun((LOW>>i)&1) for i in range(4)]
    for s,t in LOW_ANDS:
        u=fun(np.ones(NV,bool))
        for x in s: u&=lb[x]
        cache(u,lb[t])
    for g in range(nmix): recs.append(compute(fun(LOW==P['cols'][0 if g<nmix-4 else 1]),fun(P['B'][g][BANK]))); names.append(recs[-1][0])
    sup=lambda bits,skip=():(frozenset(names[i] for i in np.nonzero(bits)[0] if i and i not in skip),bool(bits[0]))
    def product(u,v,m):
        pre,qa,qb=controls(*sup(u),*sup(v)); tg=[wq[OUTS[i]] for i in np.nonzero(m)[0]]; fan=[('CX',tg[0],q) for q in tg[1:]]
        ops.extend(pre+fan+[('CCX',qa,qb,tg[0])]+inv(fan)+inv(pre))
    prods=list(zip(P['U'],P['V'],P['M']))
    for p in prods[:P['early']]: product(*p)
    if swap:
        ops.extend([('CX',e1[0],wq[o]) for i,o in enumerate(OUTS) if P['R'][i][i1]]); uncompute(*e1); e3=compute(up(u3),up(v3),e1[0])
    for p in prods[P['early']:]: product(*p)
    for i,o in enumerate(OUTS):
        s,c=sup(P['R'][i],(i1,) if swap else ()); ops+=[('CX',q,wq[o]) for q in sorted(s)]+([('X',wq[o])] if c else [])
    for n,r in enumerate(reversed(recs)):
        if swap and n==nmix+6: uncompute(*e3)
        uncompute(*r)
    ops+=[('CX',wq[7*j+5],wq[7*j+6]) for j in reversed(range(5))]
    out=[]
    for t in ops:
        if out and out[-1]==t and t[0] in ('CX','X'): out.pop()
        else: out.append(t)
    return out
def read_loader(path):
    c=km.Circuit.from_file(str(path),'kmb'); b=io.BytesIO(); c.to_file(b,format='kmx'); regs={}; items={}; ops=[]
    for line in b.getvalue().decode().splitlines():
        t=line.split()
        if not t: continue
        if t[0]=='REGISTER': regs[t[1]]=t[2].strip('"')
        elif t[0]=='APPEND_TO_REGISTER': items.setdefault(t[2],[]).append(int(t[1][1:]))
        else: ops.append((t[0],)+tuple(int(x[1:]) for x in t[1:] if x and x[0]=='q'))
    by={regs[r]:items[r] for r in regs}
    return ops,by['selection'],[q for j in range(5) for q in by[f'word_{j}']]
def run_loader(ops,sel,wq,zin):
    S=np.zeros((1+max(max(t[1:]) for t in ops),NV),bool)
    for j,q in enumerate(wq): S[q]=zin[j]
    for i,q in enumerate(sel): S[q]=(ADDR>>i)&1
    for t in ops:
        if t[0]=='CX': S[t[2]]^=S[t[1]]
        elif t[0]=='X': S[t[1]]^=True
        elif t[0]=='CCX': S[t[3]]^=S[t[1]]&S[t[2]]
        elif t[0]=='HMR': S[t[1]]=False
    return S[wq].copy()
def decode(pack_txt, KS, BS):
    pack=open(pack_txt).read().replace('\n',''); blob=base64.b85decode(pack)
    pos=0
    def take(shape):
        nonlocal pos
        n=int(np.prod(shape)); a=np.frombuffer(blob[pos:pos+n],np.uint8).reshape(shape); pos+=n; return a
    L={}
    for row in KS:
        if len(row)==5: k,nP,early,c1,c2=row
        else: k,nP,early=row; c1,c2=(7,14)
        nf,nm=(100,9) if early else (99,8)
        L[k]=dict(early=early,cols=(c1,c2),ands=take((68,6)),B=np.unpackbits(take((nm,10)),axis=1)[:,:77],
            U=np.unpackbits(take((nP,13)),axis=1)[:,:nf],V=np.unpackbits(take((nP,13)),axis=1)[:,:nf],
            M=np.unpackbits(take((nP,4)),axis=1)[:,:30],R=np.unpackbits(take((30,13)),axis=1)[:,:nf])
    for k,n in BS: L[k]=zlib.decompress(bytes(take((n,))))
    return L
KS18=[[2,132,16,7,14],[3,130,0,7,14],[4,131,0,3,7],[6,131,0,4,11],[8,124,0,11,4],[9,130,0,13,7],[10,131,0,7,6],[12,130,0,6,8],[13,125,0,11,3],[14,125,0,6,9]]
BS18=[[5,21000],[7,20921],[11,21078]]
L18=decode('/tmp/v18_pack.txt',KS18,BS18)
# v17 plans
KS17=[[2,132,16],[3,132,17],[4,132,17],[6,132,17],[8,127,0],[9,132,17],[10,132,17],[12,132,17],[13,127,0],[14,124,0]]
L17=decode('/tmp/pack.txt',KS17,[])
base='/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261125_gpu_coopt/v17'
# reproduce W18 for interior chain, seeding W18[1]=W17[1] (public unchanged)
W18=W.copy()
for k in (2,3,4,6,8,9,10,12,13,14):
    sel=list(range(11)); wq=list(range(11,46))
    ops=build_loader(L18[k],sel,wq)
    zin=word_bits(W18,k-1); zout=run_loader(ops,sel,wq,zin)
    for j in range(5): W18[:,5*k+j]=sum(zout[7*j+i].astype(np.int64)<<i for i in range(7))
    log(f"k={k} T={sum(1 for t in ops if t[0]=='CCX')} changed={(W18[:,5*k:5*k+5]!=W[:,5*k:5*k+5]).sum()}")
# test v17 k=14 plan on W18[13]
sel=list(range(11)); wq=list(range(11,46))
ops17=build_loader(L17[14],sel,wq); T17=sum(1 for t in ops17 if t[0]=='CCX')
zout17=run_loader(ops17,sel,wq,word_bits(W18,13))
want=word_bits(W18,14)
match=(zout17==want).all(axis=1)
log(f"v17 k14 plan: T={T17} words_match_on_all={match.all()} mismatch_addresses={(~match).sum()}")
log('mismatch per word-bit:',[int((~match)[7*j:7*j+7].sum()) for j in range(5)])

print("=== mismatch analysis (v17 k14 plan vs W18[14]) ===")
mm=(zout17!=want)  # (35,NV)
for j in range(5):
    d14=dead[:,5*14+j]
    anybad=mm[7*j:7*j+7].any(axis=0)
    print(f"word {j}: mismatch_addrs={int(anybad.sum())} on_dead14={int((anybad&d14).sum())} on_active14={int((anybad&~d14).sum())}")

print("=== coupled feasibility: batch13 masks re-solved, batch14 uses v17 plan ===")
def features2(P):
    F=[ALL]
    for i in range(11): F.append(fun((ADDR>>i)&1))
    for (x,y) in QUADS: F.append(fun(((LOW>>x)&1)&((LOW>>y)&1)))
    gens=[sum(((x>>i)&1)<<x for x in range(77)) for i in range(7)]
    up=lambda b: fun(np.array([(b>>i)&1 for i in range(77)],bool)[BANK])
    def pair(row):
        u=v=0
        for i in row[:3]: u^=gens[i] if i<255 else 0
        for i in row[3:]: v^=gens[i] if i<255 else 0
        return u,v
    for row in P['ands'][:68]:
        u,v=pair(row); gens.append(u&v); F.append(up(u)&up(v))
    for s,t in LOW_ANDS:
        u=ALL
        for x in s: u&=fun((LOW>>x)&1)
        F.append(u&fun((LOW>>t)&1))
    nm=P['B'].shape[0]; need=9 if P['early']>0 else 8; c1,c2=P['cols']
    for g in range(nm):
        F.append(fun(LOW==(c1 if g<need-4 else c2)) & up(int(sum(int(P['B'][g][i])<<i for i in range(77)))))
    return F
def par(F,bits):
    v=0
    for i in np.nonzero(bits)[0]: v^=F[int(i)]
    return v
P13=L18[13]; F13=features2(P13); P13f=[par(F13,P13['U'][p])&par(F13,P13['V'][p]) for p in range(P13['U'].shape[0])]
W12=word_bits(W18,12); W13=word_bits(W18,13)
delta_v17=zout17 ^ word_bits(W18,13)   # v17 plan delta
ok_all=True
for i in range(30):
    o=OUTS[i]; j=o//7; b=o%7
    act13=~dead[:,5*13+j]
    coup=(dead[:,5*13+j]) & (~dead[:,5*14+j])
    mask=fun(act13|coup)
    # target output of batch13: active -> W0[13]; coupling -> W0[14] xor delta_v17 (so batch14 hits W0[14])
    out_t=np.where(act13, ((W[:,5*13+j]>>b)&1).astype(np.uint8), 0)
    req=(W[:,5*14+j]>>b)&1
    out_t=np.where(coup, (req.astype(np.uint8) ^ delta_v17[7*j+b].astype(np.uint8)), out_t)
    tgt_delta=out_t ^ W12[7*j+b].astype(np.uint8)
    tgt=fun(tgt_delta.astype(bool))
    b_=basis_of([x&mask for x in (F13+P13f)])
    if red(b_,tgt&mask): ok_all=False; print(f"  output {i}: INFEASIBLE"); break
print("coupled feasibility all 30:",ok_all)
