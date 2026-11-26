import base64, hashlib, sys, zlib, json, itertools, random, time
import numpy as np
sys.path.insert(0,'/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261125_deadword_loader')
import deadword_loader as dl
NV=1219; OUTS=dl.OUTS
w=np.asarray(np.load('/tmp/v21_sub.npz')['angle_words'],np.int64); te=np.asarray(np.load('/tmp/v21_sub.npz')['tree_edges'],np.int64)
# dead mask on the v21/v22 base active words
wf=w/64.0; v=np.zeros((NV,76)); v[:,0]=1.0; amp=np.zeros((NV,75))
for t,(p,q) in enumerate(te):
    p,q=int(p),int(q); amp[:,t]=np.hypot(v[:,p],v[:,q])
    th=np.pi*wf[:,t]; c,s=np.cos(th),np.sin(th); vp,vq=v[:,p].copy(),v[:,q].copy()
    v[:,p]=c*vp-s*vq; v[:,q]=s*vp+c*vq
dead=amp<1e-9
pack=open('/tmp/v22_pack.txt').read().replace('\n',''); blob=base64.b85decode(pack)
print('v22 sha ok', hashlib.sha256(blob).hexdigest())
KS=[[2,131,0,5,13],[3,130,0,7,3],[4,131,0,3,7],[6,131,0,4,11],[8,123,0,11,4],[9,130,0,13,7],[10,130,0,7,6],[12,127,0,6,8],[13,124,0,11,3],[14,124,0,6,9]]
BS=[[1,20881],[5,20896],[7,20978],[11,20826]]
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
def fun(f): return dl.fun(f)
T22={0:245,1:240,2:213,3:212,4:213,5:240,6:213,7:240,8:205,9:212,10:212,11:240,12:209,13:206,14:206}
print('k nP T active_bad')
for k in (2,3,4,6,8,9,10,12,13,14):
    P=L[k]; F=dl.features(P); nP=P['U'].shape[0]
    Pf=[dl.par(F,P['U'][p]) & dl.par(F,P['V'][p]) for p in range(nP)]
    Tf=[]
    for i in range(30):
        t=0
        for j in np.nonzero(P['R'][i])[0]: t^=F[int(j)]
        for p in range(nP):
            if P['M'][p][i]: t^=Pf[p]
        Tf.append(t)
    bad=0
    for i in range(30):
        o=OUTS[i]; j=o//7; b=o%7
        prev=np.zeros(NV,np.uint8) if k==0 else ((w[:,5*(k-1)+j]>>b)&1).astype(np.uint8)
        want=fun((((w[:,5*k+j]>>b)&1).astype(np.uint8)^prev).astype(bool))
        am=fun(~dead[:,5*k+j])
        bad+=bin((Tf[i]^want)&am).count('1')
    print(k,nP,82+nP,bad, 'v22',T22[k])
    if k==2:
        np.save('/tmp/v22_k2_Tf.npy',np.array(Tf,dtype=object),allow_pickle=True)
        np.save('/tmp/v22_k2_Pf.npy',np.array(Pf,dtype=object),allow_pickle=True)
        import pickle; pickle.dump((F,Tf,Pf),open('/tmp/v22_k2.pkl','wb'))
