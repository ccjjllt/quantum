import sys, math, numpy as np
sys.path.insert(0,'/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261126_shape_budget')
from merge_seed import merge_down, ls_weights, model_A, pair_rows
def signed_angles(vectors,edges):
    a=np.array(vectors,float); a/=np.linalg.norm(a,axis=1,keepdims=True)
    th=np.zeros((len(a),len(edges)))
    for t in range(len(edges)-1,-1,-1):
        p,q=edges[t]
        s=np.where(a[:,p]>0,1.0,np.where(a[:,p]<0,-1.0,np.where(a[:,q]>0,-1.0,1.0)))
        th[:,t]=np.arctan2(s*a[:,q],s*a[:,p]); a[:,p]=s*np.hypot(a[:,p],a[:,q]); a[:,q]=0.0
    return th/np.pi
def signed_words(vectors,edges,brot):
    s=1<<(brot-1); k=np.clip(np.round(signed_angles(vectors,edges)*s),-s//2,s//2-1)
    return k.astype(np.int64)%(1<<brot)

z=np.load('/tmp/v21_sub.npz',allow_pickle=False)
U=np.asarray(z['U'],float); W=np.asarray(z['W'],float); edges=np.asarray(z['tree_edges'],np.int64)
WOLD=np.asarray(z['angle_words'],np.int64)
N=76; R,B,_=U.shape; C=W.shape[2]
u0=U/np.linalg.norm(U,axis=2,keepdims=True)
A0=model_A(u0,W)
# merge to B'=105 + exact least squares weights
Bt=105
U1=merge_down(u0,W,Bt); W1=ls_weights(U1,A0,R,C)
d=float(np.linalg.norm(model_A(U1,W1).T@model_A(U1,W1)-A0.T@A0))
print(f"merge B'={Bt}: pair-metric damage {1e3*d:.1f} mHa (accuracy irrelevant; statistics only)")
# official signed 7-bit words for the two-body rows
two=signed_words(U1.reshape(-1,N),edges,7)          # (945,75)
one=WOLD[:76]                                           # keep the one-body rows
W10=np.vstack([one,two])                                # (1021,75)
print('sel=10 table',W10.shape,'two-body words min/max',two.min(),two.max(),'bit5==bit6 frac',float((two[:,5::7]==two[:,6::7]).mean()) if False else '')
np.save('/tmp/w_sel10.npy',W10)
# ---- delta columns + ANF mass + rank ----
def deltas(Wt,sel):
    n=(1<<sel); rows=Wt.shape[0]
    st=Wt[:, :].reshape(rows,15,5)
    out=[]
    for k in range(15):
        d=np.zeros((35,rows),np.uint8)
        for j in range(5):
            for b in range(7):
                v=(st[:,k,j]>>b)&1
                if k>0: v^=((st[:,k-1,j]>>b)&1)
                d[j*7+b]=v
        out.append(d)
    return out
def anf_mass(cols,sel,convention='prior'):
    n=1<<sel; tot=0
    for c in cols:
        v=np.zeros(n,np.uint8); v[:len(c)]=c
        for i in range(sel):
            stp=1<<i; vv=v.reshape(-1,2,stp)
            if convention=='prior': vv[:,0,:]^=vv[:,1,:]
            else: vv[:,1,:]^=vv[:,0,:]
        tot+=int(v.sum())
    return tot
def rank_gf2(vs):
    b={}
    for v in vs:
        w=v
        while w:
            q=w.bit_length()-1
            if q in b: w^=b[q]
            else: b[q]=w; break
    return len(b)
def features(rows,sel):
    a=np.arange(rows); F=[1]
    for i in range(sel): F.append(int.from_bytes(np.packbits(((a>>i)&1).astype(bool),bitorder='little').tobytes(),'little'))
    return F
def column_masks(d):
    out=[]
    for c in range(35):
        m=0
        for x in np.nonzero(d[c])[0]: m|=1<<int(x)
        out.append(m)
    return out

for name,Wt,sel in (('v21/v22 sel=11',WOLD,11),('sel=10 (9,105,46)',W10,10)):
    ds=deltas(Wt,sel); rows=Wt.shape[0]
    F=features(rows,sel)
    mass_prior=0; mass_std=0; ranks=[]
    for k in range(15):
        d=ds[k]
        mass_prior+=anf_mass([d[c] for c in range(35) if c%7!=6],sel,'prior')
        mass_std+=anf_mass([d[c] for c in range(35) if c%7!=6],sel,'std')
        cols=column_masks(d); 
        b={}
        for v in F+cols:
            w=v
            while w:
                q=w.bit_length()-1
                if q in b: w^=b[q]
                else: b[q]=w; break
        ranks.append(len(b)-len({1}))
    print(f"{name}: rows={rows} mass_prior(30 cols)={mass_prior} mass_std={mass_std} sumrank={sum(ranks)} ranks={ranks[:5]}...")
    print(f"   per-column prior mass {mass_prior/(15*30):.1f}  std {mass_std/(15*30):.1f}")

print("\n=== per-batch mass (std ANF, 30 cols) and rank ===")
d11=deltas(WOLD,11); d10=deltas(W10,10)
def mass30(d,sel):
    return anf_mass([d[c] for c in range(35) if c%7!=6],sel,'std')
r11=[];r10=[];m11=[];m10=[]
for k in range(15):
    m11.append(mass30(d11[k],11)); m10.append(mass30(d10[k],10))
    def rk(d,sel):
        F=features(len(WOLD) if sel==11 else len(W10),sel); cols=column_masks(d); b={}
        for v in F+cols:
            w=v
            while w:
                q=w.bit_length()-1
                if q in b: w^=b[q]
                else: b[q]=w; break
        return len(b)-1
    r11.append(rk(d11[k],11)); r10.append(rk(d10[k],10))
print("k: mass11 mass10 ratio rank11 rank10")
for k in range(15): print(f"{k:2d}: {m11[k]:6d} {m10[k]:6d} {m10[k]/m11[k]:.3f} {r11[k]:3d} {r10[k]:3d}")
ratio=sum(m10)/sum(m11); print(f"aggregate mass ratio {ratio:.4f}")
prod11=1763; cache11=1527; banks10=64; banks11=77
prod10=prod11*ratio; cache10=cache11*banks10/banks11
print(f"model T: products {prod10:.0f} + caches {cache10:.0f} = {prod10+cache10:.0f}  (model lo/hi 2158/2603; v22 3306)")
print(f"ancilla cap sel=10: {128-10-35} (sel=11: {128-11-35})")
