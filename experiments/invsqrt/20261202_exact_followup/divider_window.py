"""Search for five products in the final six-input divider map. Only Python integers."""
from pathlib import Path
import sys
from hashlib import sha256
from itertools import combinations
from tail_compressed import PIN, ROOT, SOURCE
sys.path.insert(0,str(ROOT/'experiments/invsqrt/20261202_tgate_carry'))
from forward import operations, step
sys.path.insert(0,str(ROOT/'experiments/invsqrt/20261202_uisqrt_bounds'))
from audit_s123_forward import (basis, grow_exact, extend, product_classes,
    relaxed_closure, quadratic_relations, first_relaxed_step, reduce_by)
from decoder import basis_inputs

PINS=(17,18,19,20,21,34)

def care_set(ops):
    mask,low=basis_inputs(12)
    keys=set()
    for start in range(0,3133453,4096):
        q=low+[mask if start>>j&1 else 0 for j in range(12,22)]+[0]*14
        for op,a in ops[:9065]:
            step(q,op,a,mask)
        valid=(1<<min(4096,3133453-start))-1
        if not start:valid^=1
        assert not (q[22]|q[27])&valid
        states=[(0,valid)]
        for j,w in enumerate(PINS):
            states=[(k|t<<j,b) for k,s in states
                    for t,b in ((0,s & ~q[w]),(1,s & q[w])) if b]
        keys.update(k for k,_ in states)
    return sum(1<<k for k in keys)

def search(ops,care):
    xs=[sum(((k>>j)&1)<<k for k in range(64))&care for j in range(6)]
    q=[0]*36
    for w,v in zip(PINS,xs):q[w]=v
    for op,a in ops[9065:9139]:step(q,op,a,care)
    x=[care,*xs]; needed=[q[j] for j in (21,22,27)]
    target=basis(x+needed)
    assert len(target)==10 and len(grow_exact(x,target))==7
    trials=relax=0
    first=product_classes(x,target)
    for cls,h in first.items():
        ambient=extend(target,cls)
        reachable=grow_exact(x+[h],ambient)
        if len(reachable)==len(ambient):
            print('Four products cover the target in space',ambient);return
        relaxed=relaxed_closure(reachable,ambient)
        cached,more=quadratic_relations(relaxed,ambient)
        assert not more
        for cls2,g in product_classes(reachable,ambient).items():
            trials+=1
            candidate=extend(ambient,cls2)
            w=relaxed+[g]
            if len(w)<len(candidate):
                w.extend(first_relaxed_step(relaxed,basis(relaxed),ambient,cached,g))
                if len(w)==len(relaxed)+1 or len(relaxed_closure(w,candidate))<len(candidate):continue
            relax+=1
            if len(grow_exact(reachable+[g],candidate))==len(candidate):
                print('Five-product space found',candidate,'auxiliary directions',h,g,flush=True)
                return
    print('Six required with these six input signals:',len(first),trials,relax,flush=True)

def adder_rows(ops):
    from random import Random
    rng=Random(92)
    xs=list(range(1,513))+[rng.randint(4**j,min(3133452,4**(j+1)-1))
                            for j in range(11) for _ in range(600)]
    one=(1<<len(xs))-1
    q=[sum(((x>>j)&1)<<i for i,x in enumerate(xs)) for j in range(22)]+[0]*14
    cuts=(8741,8812,8898,8975,9020,9065)
    snap={}
    for i,(op,ws) in enumerate(ops[:9066]):
        if i in cuts:snap[i]=q.copy()
        step(q,op,ws,one)
    for lo,hi in zip(cuts,cuts[1:]):
        before=[one,*snap[lo]]
        gain=len(basis(before+snap[hi]))-len(basis(before))
        charged=sum(o=='CCX' for o,_ in ops[lo:hi])
        assert gain==charged
        print('Fixed adder interfaces',lo,hi,'exact minimum',charged)
    # A three-gate implementation of the final two rows would have to keep
    # every generated product within the joint span. Grant every quadratic
    # sum landing there and close. Granting sums only strengthens this test.
    x=[one,*snap[8975]];out=snap[9065]
    current=basis(x)
    joint=basis(x+out)
    from audit_s123_forward import relaxed_closure
    # The relaxation omits self products as these are already in the span.
    final=basis(relaxed_closure(list(current),joint))
    assert (len(current),len(final),len(joint))==(35,36,38)
    print('Fused [8975,9065) requires all four gates with all 36 input wires available.')


if __name__=='__main__':
    raw=SOURCE.read_bytes();assert sha256(raw).hexdigest()==PIN
    ops=operations(raw.decode().splitlines());c=care_set(ops)
    print('Care set',hex(c),c.bit_count(),'on all 3,133,452 inputs',flush=True)
    adder_rows(ops)
    search(ops,c)
