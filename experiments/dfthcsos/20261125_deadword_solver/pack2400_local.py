import numpy as np, json, sys
sys.path.insert(0,'/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261125_deadword_sparse')
from pack_search import hill_climb, cells_of, score_dead
w=np.load('/tmp/w18.npy'); te=np.asarray(np.load('/tmp/qcc_sub.npz')['tree_edges'],np.int64)
NA,N=1219,76; RHO,B=9,127
def amp_of(words):
    wf=words/64.0; v=np.zeros((NA,76)); v[:,0]=1.0; amp=np.zeros((NA,75))
    for t,(p,q) in enumerate(te):
        p,q=int(p),int(q); amp[:,t]=np.hypot(v[:,p],v[:,q])
        th=np.pi*wf[:,t]; c,s=np.cos(th),np.sin(th); vp,vq=v[:,p].copy(),v[:,q].copy()
        v[:,p]=c*vp-s*vq; v[:,q]=s*vp+c*vq
    return amp
A=amp_of(w)
dead800=A==0; dead2400=A<1e-9
print('exact0',int(dead800.sum()),'<1e-9',int(dead2400.sum()),'max <1e-9',A[dead2400].max())
print('per-k <1e-9',[int(dead2400[:,5*k:5*k+5].sum()) for k in range(15)])
# pack on the 2400 mask
d0=dead2400[N:]
# signature sort + rhos by weight (replicate pack())
sig=np.array([int(''.join(str(int(x)) for x in d0[i][::-1]),2) for i in range(d0.shape[0])])
weight=d0.sum(1); order=np.zeros((RHO,B),np.int64); rhos=[]
for r in range(RHO):
    rows=np.arange(r*B,(r+1)*B); rows=rows[np.lexsort((sig[rows],-weight[rows]))]; order[r]=rows; rhos.append((int(d0[rows].sum()),r))
rhos.sort(reverse=True); new=np.concatenate([order[r] for _,r in rhos])
print('greedy score',score_dead(d0[new],cells_of(new))[0])
best_s,best_o=hill_climb(d0,new,swaps=30000,seed=1)
print('hill score',best_s)
d=dead2400.copy(); d[N:]=d0[best_o]
blk=cells_of(best_o)
s,M=score_dead(d0[best_o],blk)
# metrics
full=int((M==16).sum()); ge12=int((M>=12).sum()); ge8=int((M>=8).sum()); mx=int(M.max())
print('cells',M.shape,'full16',full,'>=12',ge12,'>=8',ge8,'max',mx,'sum n^2',s)
# low-column alignment: low = addr&15
addr=np.arange(N,N+len(best_o)); low=addr&15
lowdead=[]
for v in range(16):
    m=(low==v); lowdead.append(d[N:][best_o][m].sum(0))  # per word
lowdead=np.array(lowdead)  # (16,75)
print('low-column dead per word: max',int(lowdead.max()),'mean-of-max-per-word',float(lowdead.max(0).mean()))
print('low columns with >=50 per word (max):',int((lowdead.max(0)>=50).sum()))
json.dump(dict(exact0=int(dead800.sum()),dead2400=int(dead2400.sum()),score=int(s),full16=full,ge12=ge12,ge8=ge8,mx=mx,
               per_k=[int(dead2400[:,5*k:5*k+5].sum()) for k in range(15)]),open('/tmp/pack_stats.json','w'))
np.save('/tmp/perm2400.npy',best_o); np.save('/tmp/dead2400.npy',dead2400)
print('saved')
