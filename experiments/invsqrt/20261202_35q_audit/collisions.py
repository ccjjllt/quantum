"""Single-wire collision and numerical-precision certificates for the ported circuit."""
from math import isqrt
from collections import defaultdict
from audit import rebase, run

# Physical wire, pinned-parent PC, two legal raw x with only that wire different.
WITNESSES = """
0 2200 1048577 1048578
1 2200 1048577 1048579
2 2200 262145 262146
3 2200 262145 262147
4 2200 65537 65538
5 2200 65537 65539
6 2200 16385 16386
7 2200 16385 16387
8 2200 4097 4098
9 2200 4097 4099
10 2200 1025 1026
11 2200 1024 1026
12 2200 1352251 1352887
13 2200 1303193 1307763
14 2200 395450 397969
15 2674 1332396 1350929
16 2200 1198978 1234258
17 2516 2241915 2338771
18 2358 427346 470202
19 2200 2590204 3018492
20 2200 192512 252768
21 2200 1067 2368
22 25742 131069 131070
23 7414 19634 19803
24 7019 4 16
25 5676 16 64
26 2200 16 64
27 11917 27675 60726
28 2200 64 16384
29 4017 16 64
30 2200 4 16
31 9073 16 64
32 2200 64 256
33 2200 64 1024
34 11759 27675 60726
35 10538 35416 59691
"""
# Old research suggested these phaser pairs. The assertions below replay them on m615625.
PHASER = [(25,2777089,2777090),(31,2167130,2167131),(28,199,50944),
          (32,64,256),(33,64,1024),(35,35416,59691)]

def target(x):
    t = isqrt((1 << 130) // x)
    return (t+1)//2, t >> 25

def main():
    _, rows, mapping = rebase()
    bycut = defaultdict(list)
    xs = []
    for line in WITNESSES.splitlines():
        if not line.strip():
            continue
        w,pc,a,b = map(int,line.split())
        bycut[pc].append((w,len(xs)))
        xs += [a,b]
    checked = set()
    def observe(i, op, args, on, q, bits):
        for w,k in bycut.get(mapping[i],[]):
            diff=[j for j,v in enumerate(q) if ((v>>k) ^ (v>>(k+1))) & 1]
            assert diff == [w]
            checked.add(w)
    run(rows,xs,lambda h,i:0,observe)
    assert checked==set(range(36))
    print("Every literal wire has a single-wire collision in [2200,33800].")
    vals=[x for _,a,b in PHASER for x in (a,b)]
    q,_,_,_=run(rows[:mapping.index(10538)],vals,lambda h,i:0)
    for k,(w,a,b) in enumerate(PHASER):
        diff=[j for j,v in enumerate(q) if ((v>>(2*k)) ^ (v>>(2*k+1))) & 1]
        assert set(diff)-{17,24}=={w}
        u,r=target(a)
        v,s=target(b)
        # Permit different discrete phases from any Clifford/T/sign-only part.
        period=1<<61
        g=(u-v)%period
        separation=min(g,period-g)-r-s
        assert separation>0
        print("phaser",w,a,b,"different wires",diff,"incompatible by",separation,"ticks modulo 1/8 turn")
    # Check all adjacent circular target intervals in ticks, streaming in ordinary integer arithmetic.
    left,ltol=target(1)
    first_tol=ltol
    gap=None
    for x in range(2,3133453):
        right,rtol=target(x)
        g=left-right-ltol-rtol
        if gap is None or g<gap[0]:
            gap=(g,x-1,x)
        left,ltol=right,rtol
    wrap=left-ltol-first_tol  # target(1) is zero modulo 2^64
    assert gap[0]>0 and wrap>0
    print("closest adjacent allowed intervals",gap,"ticks; circular end gap",wrap)

if __name__=="__main__":
    main()
