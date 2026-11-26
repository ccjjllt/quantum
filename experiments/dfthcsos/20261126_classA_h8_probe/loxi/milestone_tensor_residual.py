"""Reuse every previously synthesized product when compiling later output planes.

A polarized Toffoli contributes a rank-two mixed high/low matrix. Its output
route can be extended to any later output parity at no additional Toffoli
cost. We use those free routes to remove whole rows and columns of each
subsequent tensor before choosing a rank-one spanning set.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import random
import shutil
import time

import numpy as np
from build_xor import outer_products
from grouped_xor import kernel
from milestone_tensor_lookup import emit, parity_basis
from paired_lookup_geometries import delta_at
from recover_products import Basis,bits,packed


def tensor(h,l,nlo):
    return sum(l<<(i*nlo) for i in bits(h))


def lift(x,mapping):
    return sum(1<<mapping[i] for i in bits(x))


def group_basis(rows,nlo,p,rng):
    if not rows or not any(rows):return []
    def candidate(checks):
        choices={}
        for r in range(1,1<<p):
            vectors=[]
            for c in checks:
                v=0
                for j in bits(r): v^=(c>>(nlo*j))&((1<<nlo)-1)
                vectors.append(v)
            cols=[sum(((v>>j)&1)<<i for i,v in enumerate(vectors)) for j in range(nlo)]
            ker=kernel(cols)
            if ker:choices[r]=ker
        return choices
    cols=[sum(((v>>i)&1)<<j for j,v in enumerate(rows)) for i in range(nlo*p)]
    checks=kernel(cols)
    rank=len(cols)-len(checks)
    best=None
    for nc in range(min(len(checks),nlo+2),max(-1,min(len(checks),nlo-5)-1),-1):
        shuffled=checks.copy()
        rng.shuffle(shuffled)
        for j in range(1,len(shuffled)):
            if rng.getrandbits(1):shuffled[j]^=shuffled[rng.randrange(j)]
        choice=candidate(shuffled[:nc])
        if sum(map(len,choice.values()))<rank:continue
        for trial in range(3):
            basis=Basis();factors=[];pending=[]
            order=list(choice);rng.shuffle(order)
            for route in order:
                supports=choice[route].copy();rng.shuffle(supports)
                first=None
                for l in supports:
                    v=tensor(route,l,nlo)
                    if not basis.reduce(v)[0]:continue
                    if first is None:
                        first=(l,v)
                    elif basis.reduce(v^first[1])[0]:
                        for low,vec in (first,(l,v)):
                            basis.add(vec,len(factors));factors.append((route,low))
                        first=None
                if first:pending.append((route,*first))
            for route,l,v in pending:
                if basis.reduce(v)[0]:
                    basis.add(v,len(factors));factors.append((route,l))
            high=[0]*len(factors)
            for j,row in enumerate(rows):
                rem,co=basis.reduce(row)
                if rem:break
                for i in bits(co):high[i]|=1<<j
            else:
                grouped={}
                for h,(r,l) in zip(high,factors):
                    if h:grouped.setdefault(r,[]).append((h,l))
                plan=[]
                for r,v in grouped.items():
                    for i in range(0,len(v),2):
                        h,l=v[i];h2,l2=v[i+1] if i+1<len(v) else (0,0)
                        plan.append((h,l,h2,l2,r))
                if best is None or len(plan)<len(best):best=plan
        if nc<=nlo-2 and best is not None:break
    if best is not None:return best
    # Any binary matrix is a sum of at most nlo outer products.
    fallback=[]
    for j in range(p):
        cols=[sum(((r>>(j*nlo+i))&1)<<h for h,r in enumerate(rows)) for i in range(nlo)]
        vec=outer_products(cols)
        for i in range(0,len(vec),2):
            h,l=vec[i];c,d=vec[i+1] if i+1<len(vec) else (0,0)
            fallback.append((h,l,c,d,1<<j))
    return fallback


def peel(mats,old,drop_l,drop_h,rng,nhi):
    high=list(range(nhi));low=list(range(15))
    rng.shuffle(high);rng.shuffle(low)
    hs=high[drop_h:];ls=low[drop_l:]
    cells=[h*15+l for h in high[:drop_h] for l in range(15)]
    cells.extend(h*15+l for h in hs for l in low[:drop_l])
    def projection(v):return sum(((v>>c)&1)<<i for i,c in enumerate(cells))
    base=Basis()
    for i,v in enumerate(old):base.add(projection(v),i)
    coefs=[];adjusted=[]
    for mat in mats:
        rem,co=base.reduce(projection(mat))
        if rem:return None
        res=mat
        for i in bits(co):res^=old[i]
        assert not projection(res)
        coefs.append(co);adjusted.append(res)
    ns=len(ls)
    rows=[sum(((mat>>(15*h+l))&1)<<(j*ns+i)
              for j,mat in enumerate(adjusted) for i,l in enumerate(ls)) for h in hs]
    local=group_basis(rows,ns,len(mats),rng)
    terms=[(lift(h,hs),lift(l,ls),lift(c,hs),lift(d,ls),r) for h,l,c,d,r in local]
    for j,mat in enumerate(adjusted):
        check=0
        for h,l,c,d,r in terms:
            if r>>j&1:check^=tensor(h,l,15)^tensor(c,d,15)
        assert check==mat
    return len(terms),terms,coefs,drop_l,drop_h


def price_group(mats,old,rng,nhi):
    d=len(old);candidates=[]
    for nl in range(min(3,d//nhi)+1):
        maxh=max(0,(d-nhi*nl)//(15-nl))
        for nh in sorted({max(0,maxh-1),maxh},reverse=True):
            plan=peel(mats,old,nl,nh,rng,nhi)
            if plan:candidates.append(plan)
    if not candidates:candidates.append(peel(mats,old,0,0,rng,nhi))
    return min(candidates,key=lambda t:t[0])


def assemble(delta,seed,rounds,word_bits=7):
    n,width=len(delta),delta.shape[1]*word_bits
    bulk=(n//16)*16; nhi=bulk//16-1
    planes=np.stack([(delta[:,j//word_bits]>>(j%word_bits))&1 for j in range(width)],axis=-1)
    low=planes[:16]^planes[0];high=planes[::16]
    mixed=planes^high[np.arange(n)//16]^low[np.arange(n)%16]
    data=mixed[:bulk].reshape(nhi+1,16,width)[1:,1:,:].reshape(-1,width)
    selected,routes=parity_basis([packed(v) for v in data.T])
    rng=random.Random(seed)
    best=None
    for trial in range(rounds):
        ids=list(range(len(selected)))
        if trial:rng.shuffle(ids)
        pools=[];terms=[];sizes=[]
        while ids:
            p=6 if len(ids)!=7 else 7
            if len(ids) in (8,):p=8
            group,ids=ids[:p],ids[p:]
            _,prod,coeff,nl,nh=price_group([selected[i] for i in group],pools,rng,nhi)
            for member,co in zip(group,coeff):
                for i in bits(co):terms[i][4]^=routes[member]
            for h,l,c,d,out in prod:
                route=0
                for j in bits(out):route^=routes[group[j]]
                terms.append([h<<1,l<<1,c<<1,d<<1,route])
                pools.append(tensor(h,l,15)^tensor(c,d,15))
            sizes.append([len(group),nl,nh,len(prod)])
        # The final partial row can use any omitted high-value coordinate.
        vecs=[];targets=[]
        for i,(h,l,c,d,r) in enumerate(terms):
            for col,f in [(1,l),(3,d)]:
                if not f:continue
                vec=sum((r if f>>j&1 else 0)<<((j-1)*width) for j in range(1,n-bulk))
                vecs.append(vec);targets.append((i,col-1))
        base=Basis()
        for j,v in enumerate(vecs):base.add(v,j)
        goal=sum(sum(int(b)<<i for i,b in enumerate(row))<<((j-1)*width)
                 for j,row in enumerate(mixed[bulk:]) if j)
        rem,co=base.reduce(goal)
        for j in bits(co):
            i,col=targets[j];terms[i][col]|=1<<(nhi+1)
        for j in range(n-bulk-1):
            r=(rem>>(j*width))&((1<<width)-1)
            if r:terms.append([1<<(nhi+1),1<<(j+1),0,0,r])
        terms=[t for t in terms if t[4]]
        if best is None or len(terms)<len(best[0]):best=terms,sizes
    return high,low,*best


def job(args):
    source,dest,k,rounds,batch,word_bits=args
    w=np.load(source)['angle_words']
    start=time.monotonic()
    h,l,t,s=assemble(delta_at(w,batch,k),31091+k,rounds,word_bits)
    c=emit(h,l,t,word_bits)
    c.to_file(dest/f'angle_k_{k}.kmb',format='kmb')
    result=dict(layer=k,products=c.operation_statistics().num_toffoli_like,groups=s,seconds=time.monotonic()-start)
    print(result,flush=True)
    return result


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('source',type=Path)
    p.add_argument('dest',type=Path);p.add_argument('report',type=Path)
    p.add_argument('--layers',type=int,nargs='+',default=list(range(15)))
    p.add_argument('--workers',type=int,default=3);p.add_argument('--rounds',type=int,default=1)
    p.add_argument('--batch',type=int,default=5);p.add_argument('--bits',type=int,default=7)
    a=p.parse_args();a.dest.mkdir(parents=True,exist_ok=True);shutil.copyfile(a.source,a.dest/'submission.npz')
    with ProcessPoolExecutor(a.workers) as pool:rows=list(pool.map(job,[(a.source,a.dest,k,a.rounds,a.batch,a.bits) for k in a.layers]))
    a.report.write_text(json.dumps(rows,indent=2)+'\n')