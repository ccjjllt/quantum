import sys, types, re, random, time
import numpy as np
class _Stats:
    def __init__(self,n): self.num_toffoli_like=n
class _Circuit:
    def __init__(self, text):
        self.text=text; self.ops=[l for l in text.splitlines() if l.strip()]
        qs=[int(x) for l in self.ops for x in re.findall(r'q(\d+)', l)]
        self.num_qubits=(max(qs)+1) if qs else 0
    def operation_statistics(self):
        return _Stats(sum(1 for l in self.ops if l.split()[0] in ('CCX','CCZ')))
km=types.ModuleType('kickmix'); km.Circuit=_Circuit; sys.modules['kickmix']=km
sys.path.insert(0,'/tmp/loxi')
from milestone_tensor_lookup import emit
from milestone_tensor_residual import assemble
from paired_lookup_geometries import delta_at
w=np.asarray(np.load('/tmp/v21_sub.npz')['angle_words'],np.int64)
T21={0:245,1:240,2:214,3:212,4:213,5:240,6:213,7:240,8:205,9:212,10:212,11:240,12:209,13:206,14:206}
def opt(delta,layer,trials=8):
    AC,slots=delta.shape; width=slots*7; powers=1<<np.arange(7)
    planes=((delta[:,:,None]>>np.arange(7))&1).reshape(AC,width)
    rng=random.Random(930253+layer); best=None; Q=None
    for attempt in range(trials):
        wiring=list(range(width))
        if attempt: rng.shuffle(wiring)
        perm=(planes[:,wiring].reshape(AC,slots,7)*powers).sum(axis=2)
        seed=31091+layer if attempt==0 else rng.randrange(1<<31)
        high,low,raw,_=assemble(perm,seed,1)
        inv=np.argsort(wiring); terms=[]
        for a,b,c,d,mask in raw:
            route=0
            while mask:
                lb=mask&-mask; route|=1<<wiring[lb.bit_length()-1]; mask^=lb
            terms.append((a,b,c,d,route))
        circ=emit(high[:,inv],low[:,inv],terms)
        cost=int(circ.operation_statistics().num_toffoli_like)
        if best is None or cost<best: best,Q=cost,int(circ.num_qubits)
    return best,Q
for layer in [int(x) for x in sys.argv[1:]]:
    t0=time.time(); cost,Q=opt(delta_at(w,5,layer),layer,8)
    print(f"layer {layer}: T={cost} Q={Q} v21={T21[layer]} delta={cost-T21[layer]} ({time.time()-t0:.1f}s)",flush=True)
