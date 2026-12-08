"""Recover the forward q35 mirror using two clean physical wires including the output."""
from park_q35 import solution, oracle, parity_wires, expected_cost
from audit import rebase, compare, run
import re
from park_q35 import TABLE
import json


def forward_recovery():
    data=[15,16,17,18,19,30]
    ops,undo,_,_=oracle(solution("v2","H1_k4"),[15,16,17,18,19,20,30],[27],4100,output=22)
    out=ops+undo
    for arm,tag in enumerate(("RH1_Q00_k4","RH1_Q01_k3")):
        flip=["X q21"]+([] if arm else ["X q20"])
        out+=flip+["CCX q20 q21 q27"]+flip[::-1]
        # q27 controls the only data effect outside the temporary subcomputation.
        # When it is 1, q20 = arm and q21 = 0. On the other subspace
        # the entire subcomputation cancels by literal reversal on arbitrary dirty values.
        normalize=["X q20"] if arm else []
        compute,_,ws,comp=oracle(solution("v3",tag),data,[20,21],4110+10*arm)
        p,lin=parity_wires(ws,comp)
        out+=normalize+compute+lin+[f"CCX q27 q{p} q22"]+lin[::-1]+compute[::-1]+normalize
        h=4140+arm
        out+=flip+[f"HMR q27 b{h}",f"CZ q20 q21 if b{h}"]+flip[::-1]
    return out


def main():
    parent, rows, pcs=rebase()
    lo,hi=7182,9064
    assert parent[hi]=="X q35" and all("q35" not in l.split() for l in parent[lo:hi])
    tab=json.loads(TABLE.read_text())["q35_at_20559"]
    r=forward_recovery()
    assert expected_cost(r)=={"CCX":24}
    qmap={w:i for i,w in enumerate(tab["support"])}
    qmap.update({22:22,27:27})
    local=[re.sub(r"\bq(\d+)\b",lambda m:f"q{qmap[int(m[1])]}",l) for l in r]
    coins=[int(l.split()[2][1:]) for l in r if l.startswith("HMR")]
    assert len(set(coins))==len(coins)
    assert all(" if " not in l or l.startswith(("Z ","CZ ")) for l in r)
    xs=tab["uk"]
    mask=sum(v<<i for i,v in enumerate(tab["ut"]))
    for active in [None,*coins]:
        q,phase,rot,_=run(local,xs,lambda h,i:-int(h==active))
        for j in range(8): assert q[j]==sum((x>>j&1)<<i for i,x in enumerate(xs))
        assert phase==[0,0,0] and not rot and q[22]==mask and q[27]==0
    i,j=pcs.index(lo),pcs.index(hi)
    body=["HMR q22 b4150"]+rows[i:j]+r+["Z q22 if b4150","X q22"]
    assert all("q35" not in l.split() for l in body)
    assert all(not (set(l.split()) & {f"b{h}" for h in [4150,*coins]}) for l in parent)
    compare(rows,rows[:i]+["SWAP q22 q35"]+body+["SWAP q22 q35"]+rows[j+1:])
    print(f"35Q [{lo},{hi+1}): +24 CCX, two clean wires including output, {len(xs)} keys, {2**len(coins)} coin assignments.")
    return body


if __name__=="__main__":
    main()
