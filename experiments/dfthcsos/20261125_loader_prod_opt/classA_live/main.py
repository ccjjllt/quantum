# --- class-A product necessity against the LIVE-AT-READOUT feature set ---
import hashlib, io, json, sys, time, zipfile, itertools
from pathlib import Path
import numpy as np
t0=time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]",*a,flush=True)
inp=Path("/kaggle/input")
v17_zip=next(p for p in inp.rglob("submission.zip") if "qcc-shorter-chemistry" in p.as_posix() or "goodpjw" in p.as_posix())
base=Path("/tmp/v17"); base.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(v17_zip) as zf:
    for info in zf.infolist():
        if info.filename.startswith("dfthcsos/"): (base/Path(info.filename).name).write_bytes(zf.read(info.filename))
ver=next(inp.rglob("verify_submission_dqi.py")).parents[1]
sys.path.insert(0,str(ver.parent/"kickmix")); sys.path.insert(1,str(ver))
import kickmix as km
words=np.asarray(np.load(base/"submission.npz")["angle_words"],dtype=np.int64)
NV=1219;ADDR=np.arange(NV);BANK,LOW=ADDR>>4,ADDR&15;OUTS=[o for o in range(35) if o%7!=6]
fun=lambda f:int.from_bytes(np.packbits(np.asarray(f,bool),bitorder='little').tobytes(),'little')
ALL=fun(np.ones(NV,bool)); xint=[]
for i in range(11):
    v=0
    for a in np.nonzero((ADDR>>i)&1)[0]: v|=1<<int(a)
    xint.append(v)
st=words.reshape(NV,15,5)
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
def read_ops(path):
    c=km.Circuit.from_file(str(path),'kmb'); b=io.BytesIO(); c.to_file(b,format='kmx')
    regs={};items={};ops=[]
    for line in b.getvalue().decode().splitlines():
        t=line.split()
        if not t: continue
        if t[0]=='REGISTER': regs[t[1]]=t[2].strip('"')
        elif t[0]=='APPEND_TO_REGISTER': items.setdefault(t[2],[]).append(int(t[1][1:]))
        elif t[0] in ('CX','X','CCX','HMR','CZ','CCZ'): ops.append((t[0],)+tuple(int(x[1:]) for x in t[1:] if x and x[0]=='q'))
    by={regs[r]:items[r] for r in regs}
    return ops,by['selection'],[q for j in range(5) for q in by[f'word_{j}']],int(c.num_qubits)
def lift(path,k):
    ops,sel,wq,nq=read_ops(path); wqset=set(wq); val=[0]*nq
    for i,q in enumerate(sel): val[q]=xint[i]
    init=list(val); products=[]; caches=[]; last=-1
    for idx,op in enumerate(ops):
        if op[0]=='CCX' and op[3] in wqset: last=idx
    val=[0]*nq
    for i,q in enumerate(sel): val[q]=xint[i]
    init=list(val); products=[]; caches=[]; live=None
    for idx,op in enumerate(ops):
        if op[0]=='CX': val[op[2]]^=val[op[1]]
        elif op[0]=='X': val[op[1]]^=ALL
        elif op[0]=='CCX':
            pr=val[op[1]]&val[op[2]]; val[op[3]]^=pr
            (products if op[3] in wqset else caches).append(pr)
        elif op[0]=='HMR': val[op[1]]=0
        if idx==last:
            live=[val[q] for q in range(46,nq) if val[q]]
    T=[val[q]^init[q] for q in wq]
    return dict(ops=ops,T=T,products=products,caches=caches,live=live,nq=nq,wq=wq,sel=sel)
# candidate caches
cand=[]
for d in (2,3,4,5):
    for S in itertools.combinations(range(4,11),d):
        v=ALL
        for i in S: v&=xint[i]
        cand.append(('bank',v))
for d in (2,3):
    for S in itertools.combinations(range(0,4),d):
        v=ALL
        for i in S: v&=xint[i]
        cand.append(('low',v))
res={}
for k in (0,1):
    L=lift(base/f'angle_k_{k}.kmb',k); nq=L['nq']; T=L['T']; P=L['products']
    # snapshot live cache functions: replay and take vals at live_at_last qubits
    live=L['live']
    Flin=[ALL]+xint[:]
    if k>0:
        for j in range(5):
            for b in range(7): Flin.append(fun(((st[:,k-1,j]>>b)&1)))
    Fread=Flin+live
    bF=basis_of(Fread)
    dimU=rk([x for x in (red(bF,t) for t in T) if x])
    bAll=basis_of(Fread+P)
    covered=all(red(bAll,t)==0 for t in T)
    def cov(S):
        b=basis_of(Fread+[P[p] for p in S]); return all(red(b,t)==0 for t in T)
    ess=sum(1 for p in range(len(P)) if not cov([q for q in range(len(P)) if q!=p]))
    # cache enrichment on Fread
    base_dim=dimU; reds=[]
    if base_dim>0:
        for name,c in cand:
            b=basis_of(Fread+[c])
            d=rk([x for x in (red(b,t) for t in T) if x])
            if d<base_dim: reds.append((name,d))
    res[k]=dict(T=(245 if k==0 else 240),dimU=dimU,live_caches=len(live),
                all_caches=len(L['caches']),products=len(P),covered=bool(covered),
                essential=ess,cache_reducers=len(reds),
                best_dim=min((d for _,d in reds),default=base_dim),examples=reds[:8])
    log(f"k={k}: dimU(read-live)={dimU} liveCaches={len(live)}/{len(L['caches'])} products={len(P)} "
        f"covered={covered} essential={ess}/{len(P)} cacheReducers={len(reds)} bestDim={res[k]['best_dim']}")
json.dump({str(k):v for k,v in res.items()},open('/kaggle/working/classA_live.json','w'),indent=1)
log("DONE")
