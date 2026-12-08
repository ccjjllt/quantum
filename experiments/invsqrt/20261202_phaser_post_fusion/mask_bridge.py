"""Bridge the two preceding data rotations into the subsequent mask-and-mux input."""
import argparse
from mask_prefix import SOURCE, blocks, parse, value_prefix, words
from mask_mux import echelon, reduce_by
from mask_joint import search


def bridge(extra,limit):
    lines = SOURCE.read_text().splitlines()
    start,end=10962,11033
    vars=(20,28,14,10,35,32,33,21,2,6)
    legal=set()
    for q in blocks(value_prefix(lines,start)):
        assert not (q[18]|q[19])
        legal.update(words([q[i] for i in vars],q[36]))
    one=(1<<len(legal))-1
    q=[0]*36
    for j,i in enumerate(vars):
        q[i]=sum((w>>j&1)<<k for k,w in enumerate(sorted(legal)))
    affine=echelon([one,*q])
    norm=lambda x:reduce_by(x,affine)
    inputs=q.copy()
    gates=[];targets=[]
    for line in lines[start:end]:
        op,w,_,guard,_=parse(line)
        if op=="X": q[w[0]]^=one
        elif op=="CX": q[w[1]]^=q[w[0]]
        elif op=="CCX":
            add=q[w[0]]&q[w[1]]
            gates.append(norm(add));q[w[2]]^=add
        elif op=="HMR":q[w[0]]=0
        elif op=="Z_POW":targets.append(norm(q[w[0]]))
    assert len(gates)==8 and len(targets)==3
    end_targets=[norm(q[18]),norm(q[19])]
    a,b=inputs[20],inputs[28];c=inputs[14];e=inputs[35]
    r,s,t=inputs[32],inputs[33],inputs[21]
    h=(one^r)&(one^s);f=(h&t)^(r&s)
    choices={"none":0,"ab":a&b,"b_e":b&e,"a_e":a&e,"ab_e":a&b&e,
             "a_f":a&f,"b_f":b&f,"ab_c":a&b&c,"ab_d":a&b&inputs[10],
             "k_e":(r^s)&e}
    ambient=echelon([*gates,norm(choices[extra])])
    print("bridge",start,end,extra,"words",len(legal),"ambient",len(ambient),flush=True)
    return search(ambient,limit,affine,targets[:2],end_targets,one)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--extra",default="none")
    parser.add_argument("--limit",type=int,default=7)
    args=parser.parse_args()
    bridge(args.extra,args.limit)
