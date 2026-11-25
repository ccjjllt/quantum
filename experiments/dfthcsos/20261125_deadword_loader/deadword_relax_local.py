import base64, hashlib, io, json, sys, time, zlib
from pathlib import Path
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
# words + dead mask
src=np.load('/tmp/qcc_sub.npz',allow_pickle=False)
W0=np.asarray(src['angle_words'],np.int64); te=np.asarray(src['tree_edges'],np.int64)
AMP=np.zeros((NV,75)); vec=np.zeros((NV,76)); vec[:,0]=1.0
for r,(p,c) in enumerate(te):
    AMP[:,r]=np.abs(vec[:,p]); th=np.pi*W0[:,r]/64; pv,cv=vec[:,p].copy(),vec[:,c].copy()
    vec[:,p]=np.cos(th)*pv-np.sin(th)*cv; vec[:,c]=np.sin(th)*pv+np.cos(th)*cv
dead=AMP<1e-9
log('dead',int(dead.sum()))
# decode PACK
pack=open('/tmp/v18_pack.txt').read().replace('\n','')
blob=base64.b85decode(pack)
assert hashlib.sha256(blob).hexdigest()=='0d596bc324ddcd789328536ba5763cdc6ca2dfc6cf78d4da594823855c0db4d7'
KS=[[2,132,16,7,14],[3,130,0,7,14],[4,131,0,3,7],[6,131,0,4,11],[8,124,0,11,4],[9,130,0,13,7],[10,131,0,7,6],[12,130,0,6,8],[13,125,0,11,3],[14,125,0,6,9]]
BS=[[5,21000],[7,20921],[11,21078]]
pos=0
def take(shape):
    global pos
    n=int(np.prod(shape)); a=np.frombuffer(blob[pos:pos+n],np.uint8).reshape(shape); pos+=n; return a
LOADER={}
for k,nP,early,c1,c2 in KS:
    nf,nm=(100,9) if early else (99,8)
    LOADER[k]=dict(early=early,cols=(c1,c2),ands=take((68,6)),B=np.unpackbits(take((nm,10)),axis=1)[:,:77],
        U=np.unpackbits(take((nP,13)),axis=1)[:,:nf],V=np.unpackbits(take((nP,13)),axis=1)[:,:nf],
        M=np.unpackbits(take((nP,4)),axis=1)[:,:30],R=np.unpackbits(take((30,13)),axis=1)[:,:nf])
for k,n in BS: LOADER[k]=zlib.decompress(bytes(take((n,))))
assert pos==len(blob)
log('decoded plans',sorted(LOADER))
def features(P):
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
    nm=P['B'].shape[0]; c1,c2=P['cols']
    for g in range(nm):
        F.append(fun(LOW==(c1 if g<nmix-4 else c2)) & up(int(sum(int(P['B'][g][i])<<i for i in range(77))))) if False else None
    return F
# fix nmix availability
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
    nm=P['B'].shape[0]; need_nmix = 9 if P['early']>0 else 8; c1,c2=P['cols']
    for g in range(nm):
        F.append(fun(LOW==(c1 if g<need_nmix-4 else c2)) & up(int(sum(int(P['B'][g][i])<<i for i in range(77)))))
    return F
def par(F,bits):
    v=0
    for i in np.nonzero(bits)[0]: v^=F[int(i)]
    return v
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
def rk(vs): return len(basis_of(vs))
# reproduce delta from plan and T
log("k | nf nP T | dimU | relaxed drop?")
summary={}
for k in (2,14):
    P=LOADER[k]
    if isinstance(P,bytes):
        log(f"{k}: window program, skip re-solve for now"); continue
    F=features2(P); nf=len(F); nP=P['U'].shape[0]
    Pf=[par(F,P['U'][p]) & par(F,P['V'][p]) for p in range(nP)]
    # target delta from plan
    def Tcol(oi):
        r=int(sum(int(P['R'][oi][j])<<j for j in range(nf)))
        t=par(F, [0]+[0]*0) if False else 0
        t=0
        for j in np.nonzero(P['R'][oi])[0]: t^=F[int(j)]
        for p in range(nP):
            if P['M'][p][oi]: t^=Pf[p]
        return t
    # note: R is indexed [output][feature]
    def Tfunc(oi):
        t=0
        for j in np.nonzero(P['R'][oi])[0]: t^=F[int(j)]
        for p in range(nP):
            if P['M'][p][oi]: t^=Pf[p]
        return t
    # outputs are OUTS[i] -> word j=i//7? OUTS excludes bit6; index i in 0..29 maps to OUTS[i]
    # verify vs W_OLD delta on active addresses
    bF=basis_of(F)
    R=[red(bF,Tfunc(i)) for i in range(30)]
    dimU=rk([x for x in R if x])
    # relaxed per-output active masks: free where current word dead
    def active_mask(oi):
        o=OUTS[oi]; j=o//7
        return fun(~dead[:,5*k+j])
    # correctness: on addresses where current and prev words are both active, T must equal W_OLD delta
    bad=0
    for i in range(30):
        o=OUTS[i]; j=o//7; b=o%7
        act=~dead[:,5*k+j]
        if k>0: act=act & (~dead[:,5*(k-1)+j])
        dv=((W0[:,5*k+j]>>b)&1).astype(np.uint8)
        if k>0: dv=dv^((W0[:,5*(k-1)+j]>>b)&1).astype(np.uint8)
        want=fun(dv.astype(bool)); got=Tfunc(i)
        if (want^got)&fun(act): bad+=1
    # check original plan covers on active
    ok=True
    for i in range(30):
        am=active_mask(i); b=basis_of([x&am for x in (F+Pf)]); 
        if red(b,Tfunc(i)&am): ok=False
    # backward elimination under relaxed coverage
    def covers(S):
        PS=[Pf[p] for p in S]
        for i in range(30):
            am=active_mask(i); b=basis_of([x&am for x in (F+PS)])
            if red(b,Tfunc(i)&am): return False
        return True
    assert covers(list(range(nP)))
    keep=list(range(nP)); import random; random.Random(0).shuffle(keep)
    ch=True
    while ch:
        ch=False
        for p in list(keep):
            tr=[q for q in keep if q!=p]
            if covers(tr): keep=tr; ch=True
    log(f"{k}: nf={nf} nP={nP} T={82+nP} | dimU={dimU} active_ok={ok} bad={bad} | relaxed_min={len(keep)} T={82+len(keep)}")
    summary[k]=dict(nf=nf,nP=nP,dimU=dimU,active_ok=bool(ok),bad=bad,relaxed_min=len(keep),T_relaxed=82+len(keep))
json.dump(summary,open('/tmp/deadword_summary.json','w'),indent=1)
log('done')
