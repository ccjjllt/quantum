"""Compile seven-bit XOR lookups by spanning high-address slices with simple tensors.

A product of an arbitrary high truth table and a low-address function may
toggle any output parity. Two products with the same output parity share one
Toffoli by polarization. Split the mixed output parities into small groups,
complete the space of high-address slices, then recover a basis with as many
same-parity pairs as possible. The last partial row is corrected separately.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import json
import random
import shutil

import kickmix as km
import numpy as np

from grouped_xor import kernel
from paired_lookup_geometries import delta_at
from recover_products import Basis,bits,mobius,packed
from subspace_loader import Writer


def parity_basis(values):
    """Return independent input rows and the route of each basis row to outputs."""
    base=Basis()
    selected=[]
    for val in values:
        if base.reduce(val)[0]:
            base.add(val,len(selected))
            selected.append(val)
    routes=[0]*len(selected)
    for i,v in enumerate(values):
        rem,tag=base.reduce(v)
        assert not rem
        for j in bits(tag):routes[j]|=1<<i
    return selected,routes


def mask_mul(low, route, stride):
    out=0
    for i in bits(route):out|=low<<(i*stride)
    return out


def span_checks(rows,p):
    length=15*p
    columns=[sum(((v>>i)&1)<<j for j,v in enumerate(rows)) for i in range(length)]
    return kernel(columns)


def allowed(checks,p):
    choices={}
    for route in range(1,1<<p):
        narrowed=[]
        for c in checks:
            mask=0
            for k in bits(route):mask^=(c>>(15*k))&32767
            narrowed.append(mask)
        columns=[sum(((a>>i)&1)<<j for j,a in enumerate(narrowed)) for i in range(15)]
        opts=kernel(columns)
        if opts:choices[route]=opts
    return choices


def paired_basis(choices,rows,rng,attempts):
    best=None
    for _ in range(attempts):
        base=Basis();factors=[]
        groups=list(choices.items());rng.shuffle(groups)
        # Each accepted pair can share its high-address control computation.
        leftovers=[]
        for route,low in groups:
            blocks=low.copy()
            if rng.getrandbits(1):
                for i in range(len(blocks)-1):
                    if rng.getrandbits(1):blocks[i]^=blocks[i+1]
            rng.shuffle(blocks)
            pending=None
            for coeff in blocks:
                v=mask_mul(coeff,route,15)
                rem,_=base.reduce(v)
                if not rem:continue
                if pending is None:pending=coeff,v
                else:
                    c,u=pending
                    if not base.reduce(u^v)[0]:continue
                    base.add(u,len(factors));factors.append((route,c))
                    base.add(v,len(factors));factors.append((route,coeff))
                    pending=None
            if pending:leftovers.append((route,*pending))
        for route,c,u in leftovers:
            if base.reduce(u)[0]:
                base.add(u,len(factors));factors.append((route,c))
        high=[0]*len(factors)
        for j,row in enumerate(rows):
            rem,coef=base.reduce(row)
            if rem:break
            for i in bits(coef):high[i]|=1<<(j+1)
        else:
            active={}
            for (route,l),h in zip(factors,high):
                if h:active.setdefault(route,[]).append((h,l<<1))
            cost=sum((len(v)+1)//2 for v in active.values())
            if best is None or cost<best[0]:best=cost,active
    return best


def factor_group(matrices,rng):
    p=len(matrices)
    rows=[sum(((v>>(15*i))&32767)<<(15*j) for j,v in enumerate(matrices)) for i in range(75)]
    checks=span_checks(rows,p)
    # Drop the minimum number of linear constraints needed for rank-one
    # matrices to span the observed slices. Different extensions of equal
    # dimension can admit different same-route pairings.
    best=None
    initial_feasible=None
    for freed in range(len(checks)+1):
        for attempt in range(1 if freed==0 else 4):
            pool=checks.copy()
            for j in range(len(pool)-1):
                if rng.getrandbits(1):pool[j]^=pool[j+1]
            rng.shuffle(pool)
            options=allowed(pool[freed:],p)
            if sum(map(len,options.values()))<75-len(checks):continue
            ans=paired_basis(options,rows,rng,5)
            if ans and (best is None or ans[0]<best[0]):
                best=ans
                if initial_feasible is None:initial_feasible=freed
        # Widening the slice space can increase the number of usable pairs.
        # Every extra dimension beyond this range would itself need storage.
        if initial_feasible is not None and freed>=initial_feasible+2:return best
    if best is not None:return best
    raise ValueError('complete tensor space could not reproduce its rows')


def assemble(delta,seed,rounds):
    n=len(delta); assert 1216<n<=1232
    width=delta.shape[1]*7
    bitplanes=np.stack([(delta[:,i//7]>>(i%7))&1 for i in range(width)],axis=-1)
    pure_low=bitplanes[:16]^bitplanes[0]
    pure_high=bitplanes[::16]
    mixed=bitplanes^pure_low[np.arange(n)%16]^pure_high[np.arange(n)//16]
    payload=np.ascontiguousarray(mixed[:1216].reshape(76,16,width)[1:,1:,:].reshape(-1,width))
    values=[packed(col) for col in payload.T]
    selected,routes=parity_basis(values)
    best=None
    rng=random.Random(seed)
    for it in range(rounds):
        order=list(range(len(selected)))
        if it:rng.shuffle(order)
        active=[]
        for at in range(0,len(order),6):
            group=order[at:at+6]
            _,terms=factor_group([selected[i] for i in group],rng)
            for out,operands in terms.items():
                dest=0
                for i in bits(out):dest^=routes[group[i]]
                for j in range(0,len(operands),2):
                    a,b=operands[j]
                    c,d=operands[j+1] if j+1<len(operands) else (0,0)
                    active.append((a,b,c,d,dest))
        if best is None or len(active)<len(best):best=active
    # The synthesized high selectors had their last coordinate initialized
    # to zero. Only the observed columns of that row require corrections.
    for j,vector in enumerate(mixed[1216:]):
        dest=sum(int(v)<<i for i,v in enumerate(vector))
        if dest:best.append((1<<76,1<<j,0,0,dest))
    return pure_high,pure_low,best,len(selected)


def emit(pure_high,pure_low,terms,word_bits=7):
    width=pure_high.shape[1]
    address_bits=4+(len(pure_high)-1).bit_length()
    w=Writer(allow_constant_phase=True,batch=width//word_bits,word_bits=word_bits,address_bits=address_bits)
    pre=[]
    def bank(count,offset):
        tracks={1<<i:offset+i for i in range((count-1).bit_length())}
        for j in range(1,count):
            if j in tracks:continue
            bit=j&-j;a,b=2<<tracks[bit],2<<tracks[j^bit]
            q=address_bits+width+len(pre);w.product(a,b,[q]);pre.append((a,b,q));tracks[j]=q
        return tracks
    hb,lb=bank(len(pure_high),4),bank(16,0)
    @lru_cache(None)
    def control(h,l):
        value=0
        for v,n,bank in ((h,len(pure_high),hb),(l,16,lb)):
            for j in mobius(v,n):value^=2<<bank[j] if j else 1
        return value
    for j in range(width):
        w.toggle(control(packed(pure_high[:,j]),packed(pure_low[:,j])),address_bits+j)
    for a,b,c,d,r in terms:
        dest=[address_bits+i for i in bits(r)]
        w.product(control(a,d),control(c,b),dest)
        for q in dest:w.toggle(control(a&c,b&d),q)
    for a,b,q in reversed(pre):w.erase(a,b,q)
    out=km.Circuit('\n'.join(w.ops))
    assert out.num_qubits<=128
    return out


def job(args):
    src,dest,k,rounds=args
    with np.load(src) as z:words=z['angle_words']
    h,l,terms,rank=assemble(delta_at(words,5,k),41239+k,rounds)
    c=emit(h,l,terms);c.to_file(dest/f'angle_k_{k}.kmb',format='kmb')
    result=dict(layer=k,mixed_output_rank=rank,products=c.operation_statistics().num_toffoli_like)
    print(result,flush=True)
    return result


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__);ap.add_argument('source',type=Path);ap.add_argument('dest',type=Path)
    ap.add_argument('report',type=Path);ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--rounds',type=int,default=1);ap.add_argument('--layers',type=int,nargs='+',default=list(range(15)))
    a=ap.parse_args();a.dest.mkdir(parents=True,exist_ok=True);shutil.copyfile(a.source,a.dest/'submission.npz')
    with ProcessPoolExecutor(a.workers) as pool:
        rows=list(pool.map(job,[(a.source,a.dest,k,a.rounds) for k in a.layers]))
    a.report.write_text(json.dumps(dict(layers=rows,total=sum(r['products'] for r in rows)),indent=2))