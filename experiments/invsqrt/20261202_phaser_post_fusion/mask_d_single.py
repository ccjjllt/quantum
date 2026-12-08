from pathlib import Path
import sys
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"20261202_tgate_carry"))
from phase_search import care,residualizer
from forward import parities
from mask_mux import echelon,reduce_by,span


def search():
    one,pins,(h,g,u,v,w,z,y),ts=care()
    zero_basis=echelon([one,*pins])
    norm=lambda x:reduce_by(x,zero_basis)
    g=norm(g)
    physical_targets=[norm(x) for x in (y,z,ts[0]^ts[1])]
    # Ambient enumeration counts four products after g has been formed.
    red=residualizer([one,*pins,g])
    want=set(parities([red(x) for x in physical_targets]))
    forms=parities([one,*pins,g])[::2]
    products=[{red(a&b) for b in forms} for a in forms]
    first=set.union(*products)-{0}
    assert not want&first
    spaces=set()
    for f in first:
        candidates=(want|{x^f for x in want})-{0,f}
        possible=bool(candidates&first)
        if not possible:
            for a,cosets in zip(forms,products):
                offset=red(a&f)
                if any((v^offset) in cosets for v in candidates):
                    possible=True
                    break
        if possible:
            spaces.add(echelon([g,norm(f),*physical_targets]))
    print("candidate spaces",len(spaces),flush=True)
    data=parities([one,*pins])[::2]
    pf=[{norm(a&b) for b in data} for a in data]
    d0=set.union(*pf)
    target0,target1,target2=physical_targets
    max_exposed=0
    winners=[]
    for space in spaces:
        allowed=set(span(space))
        @lru_cache(None)
        def products_at(retained):
            result=d0&allowed
            if retained:
                for a,c in zip(data,pf):
                    offset=norm(a&retained)
                    result.update(p for p in allowed if p^offset in c)
            return result
        layer={((0,g),0):()}
        for _ in range(4):
            following={}
            for (state,mask),path in layer.items():
                x,y=state
                dirs={0,x,y,x^y}
                for held in dirs:
                    for old in dirs:
                        if old and (old==held or old^held<old):continue
                        for p in products_at(held):
                            val=old^p
                            if held==val:new=(0,held)
                            else:new=tuple(sorted((held,val,held^val))[:2])
                            if new==state:continue
                            onebit,two=new
                            live=(onebit,two,onebit^two)
                            m=mask|int(target0 in live)|(int(target1 in live)<<1)|(int(target2 in live)<<2)
                            desc=(held,old,p,new,m)
                            max_exposed=max(max_exposed,m.bit_count())
                            if m==7:winners.append((space,path+(desc,)))
                            following.setdefault((new,m),path+(desc,))
            layer=following
        products_at.cache_clear()
    print("maximum",max_exposed,"winner paths",len(winners),flush=True)
    if winners:print("first space and path",winners[0])
    return winners


if __name__=="__main__":
    search()
