"""Upper bound affine clean capacity from actual decoder basis-state witnesses."""
import numpy as np
from p3_read import BLOCKS,ROOT,extract
from p3_clean import START

def rank(rows):
    pivots={}
    for v in rows:
        while v:
            i=v.bit_length()-1
            if i not in pivots:
                pivots[i]=v
                break
            v^=pivots[i]
    return len(pivots)

def witness():
    d=np.load(ROOT/"artifacts/weight_exact_20261201/hmr_snapshots.npz")
    # Archive uses the first 3x64 shots for k=15,16,17, followed by known
    # good k>=18 cases and a natural verifier batch. Use passing inputs only.
    valid=(np.arange(len(d["weights_arr"]))>=192)&~d["val_err_shot"]&~d["phase_err_shot"]
    ncases=int(valid.sum())
    full=(1<<ncases)-1
    print("Archived reachable inputs",ncases)
    arr=d["snap_arr"]
    for (block,entry,end),(_,ops) in zip(BLOCKS,extract()):
        pre=entry-1 if block==30 else entry-2
        raw=arr[list(d["snap_lines"]).index(pre)]
        rows=np.unpackbits(raw.view(np.uint8),axis=1)[:,valid]
        qs=[int.from_bytes(x.tobytes(),"little") for x in np.packbits(rows,axis=1,bitorder="little")]
        def capacity():
            return sum(v==0 for v in qs),901-rank([full]+qs)
        for i,op,w,bit,condition in ops:
            if i<pre:continue
            if i==entry:
                assert op=="PUSH"
                before=capacity()
                # An independent fair HMR outcome can be 1 on every input.
                continue
            if i==START[block]:break
            if op in ("Z","CZ","STORE"):continue
            assert condition is None
            if op=="HMR":qs[w[0]]=0
            elif op=="X":qs[w[0]]^=full
            elif op=="CX":qs[w[1]]^=qs[w[0]]
            elif op=="CCX":qs[w[2]]^=qs[w[0]]&qs[w[1]]
            elif op=="SWAP":qs[w[0]],qs[w[1]]=qs[w[1]],qs[w[0]]
            else:raise ValueError(op)
        print(block,"entry and zero-test (sampled-zero wires, upper bound on simultaneous affine clean wires)",before,capacity())
if __name__=="__main__":witness()
