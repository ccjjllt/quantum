import sys, random, numpy as np, time, types
sys.modules['kickmix']=types.ModuleType('kickmix'); sys.modules['kickmix'].Circuit=object
sys.path.insert(0,'/tmp/loxi')
from milestone_tensor_residual import assemble
from paired_lookup_geometries import delta_at
w=np.asarray(np.load('/tmp/v21_sub.npz')['angle_words'],np.int64)
T21={0:245,1:240,2:214,3:212,4:213,5:240,6:213,7:240,8:205,9:212,10:212,11:240,12:209,13:206,14:206}
def pre_count(nhi1):  # emit(): bank(len(pure_high),4) + bank(16,0)
    def bank(c): return (c-1)-((c-1).bit_length())
    return bank(nhi1)+bank(16)
for k in [int(x) for x in sys.argv[1:]] or list(range(15)):
    d=delta_at(w,5,k); n,slots=d.shape; width=slots*7; powers=1<<np.arange(7)
    planes=((d[:,:,None]>>np.arange(7))&1).reshape(n,width)
    rng=random.Random(930253+k)
    best=None; pc=None
    for attempt in range(8):
        wiring=list(range(width))
        if attempt: rng.shuffle(wiring)
        perm=(planes[:,wiring].reshape(n,slots,7)*powers).sum(2)
        seed=31091+k if attempt==0 else rng.randrange(1<<31)
        t0=time.time(); high,low,terms,sizes=assemble(perm,seed,1); dt=time.time()-t0
        if best is None or len(terms)<best: best=len(terms); pc=pre_count(len(high))
    print(f"k={k} min_terms={best} pre={pc} T_est={pc+best} v21={T21[k]} delta={pc+best-T21[k]}",flush=True)
