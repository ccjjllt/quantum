import base64,hashlib,sys,zlib,numpy as np,random
sys.path.insert(0,'/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261125_deadword_loader')
import deadword_loader as dl
NV=1219; OUTS=dl.OUTS
w=np.asarray(np.load('/tmp/v21_sub.npz')['angle_words'],np.int64); te=np.asarray(np.load('/tmp/v21_sub.npz')['tree_edges'],np.int64)
wf=w/64.0; v=np.zeros((NV,76)); v[:,0]=1.0; amp=np.zeros((NV,75))
for t,(p,q) in enumerate(te):
    p,q=int(p),int(q); amp[:,t]=np.hypot(v[:,p],v[:,q]); th=np.pi*wf[:,t]; c,s=np.cos(th),np.sin(th); vp,vq=v[:,p].copy(),v[:,q].copy()
    v[:,p]=c*vp-s*vq; v[:,q]=s*vp+c*vq
dead=amp<1e-9
blob=base64.b85decode(open('/tmp/v27_pack.txt').read().replace('\n','')); print('v27 sha',hashlib.sha256(blob).hexdigest()[:16])
KS=[[2,131,0,5,13],[3,130,0,7,3],[4,130,0,3,7],[6,131,0,4,11],[8,123,0,11,4],[9,130,0,13,7],[10,130,0,7,6],[12,127,0,6,8],[13,124,0,11,3],[14,124,0,6,9]]
BS=[[1,20881],[5,20780],[7,20978],[11,20826]]; pos=0
def take(shape):
    global pos
    n=int(np.prod(shape)); a=np.frombuffer(blob[pos:pos+n],np.uint8).reshape(shape); pos+=n; return a
L={}
for k,nP,e,c1,c2 in KS:
    nf,nm=(100,9) if e else (99,8)
    L[k]=dict(early=e,cols=(c1,c2),ands=take((68,6)),B=np.unpackbits(take((nm,10)),axis=1)[:,:77],U=np.unpackbits(take((nP,13)),axis=1)[:,:nf],V=np.unpackbits(take((nP,13)),axis=1)[:,:nf],M=np.unpackbits(take((nP,4)),axis=1)[:,:30],R=np.unpackbits(take((30,13)),axis=1)[:,:nf])
for k,n in BS: L[k]=zlib.decompress(bytes(take((n,))))
assert pos==len(blob)
def basis_of(vs):
    b={}
    for x in vs:
        t=x
        while t:
            q=t.bit_length()-1
            if q in b: t^=b[q]
            else: b[q]=t; break
    return b
def red(b,x):
    t=x
    while t:
        q=t.bit_length()-1
        if q in b: t^=b[q]
        else: return t
    return 0
T27={0:245,1:240,2:213,3:212,4:212,5:240,6:213,7:240,8:205,9:212,10:212,11:240,12:209,13:206,14:206}
for k in sorted(L):
    P=L[k]
    if isinstance(P,bytes): print(k,'window 240'); continue
    F=dl.features(P); nP=P['U'].shape[0]; Pf=[dl.par(F,P['U'][p]) & dl.par(F,P['V'][p]) for p in range(nP)]
    Tf=[]
    for i in range(30):
        t=0
        for j in np.nonzero(P['R'][i])[0]: t^=F[int(j)]
        for p in range(nP):
            if P['M'][p][i]: t^=Pf[p]
        Tf.append(t)
    def am(i):
        o=OUTS[i]; j=o//7; m=~dead[:,5*k+j]
        if k>0: m=m & (~dead[:,5*(k-1)+j])
        return dl.fun(m)
    def covers(S):
        PS=[Pf[p] for p in S]
        for i in range(30):
            m=am(i); b=basis_of([x&m for x in (F+PS)])
            if red(b,Tf[i]&m): return False
        return True
    keep=list(range(nP)); random.Random(0).shuffle(keep); ch=True
    while ch:
        ch=False
        for p in list(keep):
            tr=[q for q in keep if q!=p]
            if covers(tr): keep=tr; ch=True
    print(f"{k} nP={nP} T={82+nP} v27={T27[k]} relaxed={len(keep)} drop={nP-len(keep)}")
