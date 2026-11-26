import base64, hashlib, sys, zlib
import numpy as np
sys.path.insert(0,'/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261125_deadword_loader')
import deadword_loader as dl
NV,OUTS=1219,dl.OUTS
NV=1219
d=np.load('/tmp/v21_sub.npz',allow_pickle=False)
W=np.asarray(d['angle_words'],np.int64); te=np.asarray(d['tree_edges'],np.int64)
# dead mask (<1e-9) on the v21 table
wf=W/64.0; v=np.zeros((NV,76)); v[:,0]=1.0; amp=np.zeros((NV,75))
for t,(p,q) in enumerate(te):
    p,q=int(p),int(q); amp[:,t]=np.hypot(v[:,p],v[:,q])
    th=np.pi*wf[:,t]; c,s=np.cos(th),np.sin(th); vp,vq=v[:,p].copy(),v[:,q].copy()
    v[:,p]=c*vp-s*vq; v[:,q]=s*vp+c*vq
dead=amp<1e-9
print('dead <1e-9',int(dead.sum()),'per-k',[int(dead[:,5*k:5*k+5].sum()) for k in range(15)])
# decode v21 PACK
pack=open('/tmp/v21_pack.txt').read().replace('\n','')
blob=base64.b85decode(pack)
assert hashlib.sha256(blob).hexdigest()=='e25fe703cf6f4c4b35745f08a373b903717ec4cf4c8eda3e03d138471ee9169c'
KS=[[2,132,0,4,9],[3,130,0,7,14],[4,131,0,3,7],[6,131,0,4,11],[8,123,0,11,4],[9,130,0,13,7],[10,130,0,7,6],[12,127,0,6,8],[13,124,0,11,3],[14,124,0,6,9]]
BS=[[1,20743],[5,20947],[7,20978],[11,20826]]
pos=0
def take(shape):
    global pos
    n=int(np.prod(shape)); a=np.frombuffer(blob[pos:pos+n],np.uint8).reshape(shape); pos+=n; return a
L={}
for k,nP,early,c1,c2 in KS:
    nf,nm=(100,9) if early else (99,8)
    L[k]=dict(early=early,cols=(c1,c2),ands=take((68,6)),B=np.unpackbits(take((nm,10)),axis=1)[:,:77],
        U=np.unpackbits(take((nP,13)),axis=1)[:,:nf],V=np.unpackbits(take((nP,13)),axis=1)[:,:nf],
        M=np.unpackbits(take((nP,4)),axis=1)[:,:30],R=np.unpackbits(take((30,13)),axis=1)[:,:nf])
for k,n in BS: L[k]=zlib.decompress(bytes(take((n,))))
assert pos==len(blob)
def basis_of(vs):
    b={}
    for x in vs:
        w=x
        while w:
            q=w.bit_length()-1
            if q in b: w^=b[q]
            else: b[q]=w; break
    return b
def red(b,x):
    w=x
    while w:
        q=w.bit_length()-1
        if q in b: w^=b[q]
        else: return w
    return 0
def fun(f): return dl.fun(f)
print('k  nP  T  active_bad  relax_min')
summary={}
for k in (2,3,4,6,9,10,12,13,14,8):
    P=L[k]; F=dl.features(P); nP=P['U'].shape[0]
    Pf=[dl.par(F,P['U'][p]) & dl.par(F,P['V'][p]) for p in range(nP)]
    # plan delta columns
    Tf=[]
    for i in range(30):
        t=0
        for j in np.nonzero(P['R'][i])[0]: t^=F[int(j)]
        for p in range(nP):
            if P['M'][p][i]: t^=Pf[p]
        Tf.append(t)
    # active check vs W (output word alive)
    def amask(i):
        o=OUTS[i]; j=o//7
        m=~dead[:,5*k+j]
        if k>0: m=m & (~dead[:,5*(k-1)+j])
        return fun(m)
    bad=0
    for i in range(30):
        o=OUTS[i]; j=o//7; b=o%7
        prev=np.zeros(NV,np.uint8) if k==0 else ((W[:,5*(k-1)+j]>>b)&1).astype(np.uint8)
        want=fun((((W[:,5*k+j]>>b)&1).astype(np.uint8)^prev).astype(bool))
        am=amask(i)
        bad+=bin((Tf[i]^want)&am).count('1')
    # relaxed cover: T in span(F+P_S) on active masks
    def covers(S):
        PS=[Pf[p] for p in S]
        for i in range(30):
            am=amask(i); b=basis_of([x&am for x in (F+PS)])
            if red(b,Tf[i]&am): return False
        return True
    ok0=covers(list(range(nP)))
    keep=list(range(nP)); import random; random.Random(0).shuffle(keep); ch=True
    while ch:
        ch=False
        for p in list(keep):
            tr=[q for q in keep if q!=p]
            if covers(tr): keep=tr; ch=True
    print(f"{k}: nP={nP} T={82+nP} bad={bad} covered={ok0} relaxed={len(keep)} Trel={82+len(keep)}")
    summary[k]=dict(nP=nP,bad=bad,covered=bool(ok0),relaxed=len(keep))
import json; json.dump(summary,open('/tmp/v21_relax.json','w'),indent=1)
