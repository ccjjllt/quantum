"""Build the rank-eight InvNorm tail from the adaptive measurement schedule.

The baseline interval is [34477,34591). The caller pays F9*q3 (b520),
F10*q1 (b526 xor b528), and F10*q0 (b528) earlier. F10*q3 vanishes.
Initial q33,q28,q29 hold F2 xor F10, F3 xor F9, F5 xor F7.
Initial q32,q26,q25,q27 hold F1,F4,F6,F8. All other flag/scratch wires
are zero. On exit only F1 survives, in q32. Scratch coins b3100/3101
are overwritten only after their complete phase corrections.
"""
from functools import lru_cache
from pathlib import Path
from hashlib import sha256
import sys

import tail_rank8_search as dp
from tail_compressed import SOURCE, PIN

LO, HI = 34477, 34591
REG = {dp.A:32, dp.X:33, dp.Y:28, dp.Z:29, dp.F[4]:26, dp.F[6]:25,
       dp.F[8]:27, dp.F[2]:33, dp.F[10]:24, dp.F[3]:28, dp.F[9]:22,
       dp.F[5]:29, dp.F[7]:31}
PREPAID = {34486, 34488, 34490, 34491}


def rep(forms):
    lookup = {0:0}
    for i, f in enumerate(forms):
        lookup.update({k^f: m|(1<<i) for k,m in list(lookup.items()) if k^f not in lookup})
    return lookup


def toggle(s, v, target):
    vals = [dp.full, dp.A, *s]
    mask = rep(vals)[v]
    return (["X q%d" % target] if mask&1 else []) + [
        f"CX q{REG[f]} q{target}" for j,f in enumerate(vals[1:], 1) if mask>>j&1]


def free_sign(s, v, guard=None):
    if v == 0:
        return []
    forms = [dp.full, dp.A, *s]
    gates, features = [], []
    for i, a in enumerate(forms):
        for j in range(i, len(forms)):
            b = forms[j]
            if i == 0:
                g = "NEG" if j == 0 else f"Z q{REG[b]}"
            elif j == i:
                continue
            else:
                g = f"CZ q{REG[a]} q{REG[b]}"
            gates.append(g)
            features.append(a & b)
    mask = rep(features)[v]
    suffix = f" if b{guard}" if guard is not None else ""
    return [g+suffix for i,g in enumerate(gates) if mask>>i&1]


def raw_pair(class_index):
    # U_{i+1} is 1 iff raw bits 20-2i and 21-2i are both zero.
    low = 20 - 2*class_index
    return low, low+1


def paid(s, event, control, k):
    i = (control & -control).bit_length()-1
    depth = k-i
    assert 1 <= depth <= 2
    a,b = raw_pair(i)
    prep = toggle(s, control, 23)
    out = prep + [f"X q{a}",f"X q{b}"]
    c0 = event>>i&1
    if c0:
        out.append("Z q23")
    if depth == 1:
        assert c0
        out.append(f"CCZ q{a} q{b} q23")
    else:
        assert event>>(i+1)&1
        c,d = raw_pair(i+1)
        out += [f"CCX q{a} q{b} q34",f"X q{c}",f"X q{d}",f"CCX q{c} q{d} q35"]
        if not c0:
            out.append("X q35")
        out.append("CCZ q23 q34 q35")
        if not c0:
            out.append("X q35")
        out += ["HMR q35 b3100",f"CZ q{c} q{d} if b3100",f"X q{d}",f"X q{c}",
                "HMR q34 b3101",f"CZ q{a} q{b} if b3101"]
    return out+[f"X q{b}",f"X q{a}"]+prep[::-1]


def rebuild(s, interval):
    lo, hi = dp.pairs[interval]
    all_forms = dp.span([dp.full, dp.A, *s])
    a,b,offset = next((a,b,(a&b)^hi) for a in all_forms for b in all_forms
                      if (a&b)^hi in all_forms)
    u,v = toggle(s,a,23),toggle(s,b,34)
    return (u+v+[f"CCX q23 q34 q{REG[hi]}"]+v[::-1]+u[::-1]+toggle(s,offset,REG[hi])
            +[f"CX q{REG[hi]} q{REG[lo]}"])


@lru_cache(None)
def erasures():
    assert dp.solve(dp.init,3)[0] == 7.125
    def emit(s, phase, budget, steps):
        r=dp.reduce(phase,dp.info(s)[1])
        out=free_sign(s,phase^r)
        which,*args=dp.actions[s,budget][r]
        if which=="done":
            assert r==0 and not s
            return out+[f"HMR q35 b{1619+t}" for t in range(steps,9)]
        if which=="rec":
            interval,nxt=args
            return out+rebuild(s,interval)+emit(nxt,r,budget-1,steps)
        if which=="pay":
            event,L,k,_=args
            return out+paid(s,event,L,k)+emit(s,r^event,budget,steps)
        assert which=="cut"
        v,nxt=args
        h=1619+steps
        n=3070+steps
        return (out+[f"HMR q{REG[v]} b{h}",f"BIT_INVERT b{n}",f"BIT_INVERT b{n} if b{h}",
                     f"PUSH_CONDITION if b{n}"]+emit(nxt,r,budget,steps+1)+["POP_CONDITION",
                     f"PUSH_CONDITION if b{h}"]+emit(nxt,r^v,budget,steps+1)+["POP_CONDITION"])
    return emit(dp.init,0,3,0)


def edits(lines):
    assert lines[LO]=="Z q28 if b15" and lines[HI]=="X q32"
    ids=(*range(3070,3079),3100,3101)
    assert not any(f"b{b}" in l.split() for l in lines for b in ids)
    F=dp.F
    out=free_sign(dp.init,F[3],15)+free_sign(dp.init,F[5],16)+free_sign(dp.init,F[7],17)
    out+=lines[34480:34482]+free_sign(dp.init,F[7],1618)
    for k,b in [(8,501),(8,520),(10,520),(10,528)]:
        out+=free_sign(dp.init,F[k],b)
    # All nine legacy helper outcomes are uniform. Emit each exactly once.
    out += [f"HMR q35 b{b}" for b in range(2115,2124)]
    out += erasures()
    return {i:out if i==LO else [] for i in range(LO,HI)}


if __name__=="__main__":
    raw=SOURCE.read_bytes()
    assert sha256(raw).hexdigest()==PIN
    block=edits(raw.decode("ascii").splitlines())[LO]
    print(f"Compiled {len(block)} instructions.")
    if "--emit-block" in sys.argv:
        print("\n".join(block))

