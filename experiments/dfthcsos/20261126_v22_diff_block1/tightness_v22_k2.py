import pickle, numpy as np
sys_path='/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261125_deadword_loader'
import sys; sys.path.insert(0,sys_path)
import deadword_loader as dl
w=np.asarray(np.load('/tmp/v21_sub.npz')['angle_words'],np.int64); te=np.asarray(np.load('/tmp/v21_sub.npz')['tree_edges'],np.int64)
NV=1219; OUTS=dl.OUTS
wf=w/64.0; v=np.zeros((NV,76)); v[:,0]=1.0; amp=np.zeros((NV,75))
for t,(p,q) in enumerate(te):
    p,q=int(p),int(q); amp[:,t]=np.hypot(v[:,p],v[:,q]); th=np.pi*wf[:,t]; c,s=np.cos(th),np.sin(th); vp,vq=v[:,p].copy(),v[:,q].copy()
    v[:,p]=c*vp-s*vq; v[:,q]=s*vp+c*vq
dead=amp<1e-9
F,Tf,Pf=pickle.load(open('/tmp/v22_k2.pkl','rb'))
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
k=2
def amask(i):
    o=OUTS[i]; j=o//7; m=~dead[:,5*k+j] & (~dead[:,5*(k-1)+j]); return fun(m)
def covers(S):
    PS=[Pf[p] for p in S]
    for i in range(30):
        am=amask(i); b=basis_of([x&am for x in (F+PS)])
        if red(b,Tf[i]&am): return False
    return True
print('full covers',covers(list(range(len(Pf)))))
keep=list(range(len(Pf))); import random; random.Random(0).shuffle(keep); ch=True
while ch:
    ch=False
    for p in list(keep):
        tr=[q for q in keep if q!=p]
        if covers(tr): keep=tr; ch=True
print('nP',len(Pf),'chain-relaxed',len(keep),'T',82+len(keep))
