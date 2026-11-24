"""Structural probes for the d16 70-map: null directions of the left/right spans,
subfield/trace-zero signatures, and whether the map splits as (42-term mult) + rest.
"""
from __future__ import annotations

import collections
import random

GEN = "/Users/zhaohuaxiang/.gemini/antigravity-cli/brain/4b39dc77-f69c-4686-b5cd-a03471b8f391/scratch/taskgen/src/dqi/d16"


def masks(path):
    out = []
    for line in open(path, encoding="ascii"):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        out.append(tuple(int(x, 16) for x in s.split()))
    return out


def nullspace(vecs, n):
    """Basis of {v : <vec, v> = 0 for all vec} as int masks over n bits."""
    piv, red = [], []
    for v in vecs:
        w = v
        for p, r in zip(piv, red):
            if (w >> p) & 1:
                w ^= r
        if w:
            piv.append((w & -w).bit_length() - 1)
            red.append(w)
    piv, red = zip(*sorted(zip(piv, red))) if piv else ((), ())
    used = dict(zip(piv, red))
    free = [i for i in range(n) if i not in used]
    out = []
    for f in free:
        x = 1 << f
        for p, r in used.items():
            if (r >> f) & 1:
                x |= 1 << p
        out.append(x)
    return out


def rank(vecs):
    b = {}
    for v in vecs:
        w = v
        while w:
            lsb = w & -w
            if lsb in b:
                w ^= b[lsb]
            else:
                b[lsb] = w
                break
    return len(b)


def main():
    inp = masks(f"{GEN}/inputs_70.tsv")
    outp = masks(f"{GEN}/outputs_70.tsv")
    L = [a for a, b in inp]
    R = [b for a, b in inp]
    O = [o for (o,) in outp]
    print(f"70-map: terms={len(O)} rankL={rank(L)} rankR={rank(R)} rankLR={rank(L + R)}")
    nl = nullspace(L, 36)
    nr = nullspace(R, 36)
    print(f"  left nullspace dim={len(nl)}: {[hex(v) for v in nl]}")
    print(f"  right nullspace dim={len(nr)}: {[hex(v) for v in nr]}")
    for name, vs in (("left", nl), ("right", nr)):
        for v in vs:
            bits = [i for i in range(36) if (v >> i) & 1]
            print(f"    {name} null vector bits={bits} popcount={len(bits)}")
    # support-pattern census: do the input wires split into groups by co-occurrence?
    def comps(edges, nodes):
        par = {n: n for n in nodes}

        def find(x):
            while par[x] != x:
                par[x] = par[par[x]]
                x = par[x]
            return x

        for a, b in edges:
            ra, rb = find(a), find(b)
            if ra != rb:
                par[ra] = rb
        g = collections.defaultdict(list)
        for n in nodes:
            g[find(n)].append(n)
        return sorted(g.values(), key=len, reverse=True)

    nodes = set()
    edges = set()
    for a in L:
        bits = [i for i in range(36) if (a >> i) & 1]
        nodes.update(bits)
        for x in bits[1:]:
            edges.add((bits[0], x))
    print(f"  left-wire co-occurrence components: {[len(c) for c in comps(edges, nodes)]}")
    nodes = set()
    edges = set()
    for b in R:
        bits = [i for i in range(36) if (b >> i) & 1]
        nodes.update(bits)
        for x in bits[1:]:
            edges.add((bits[0], x))
    print(f"  right-wire co-occurrence components: {[len(c) for c in comps(edges, nodes)]}")
    # output mask co-occurrence
    nodes = set()
    edges = set()
    for o in O:
        bits = [i for i in range(24) if (o >> i) & 1]
        nodes.update(bits)
        for x in bits[1:]:
            edges.add((bits[0], x))
    print(f"  output co-occurrence components: {[len(c) for c in comps(edges, nodes)]}")
    # 12-dim degenerate subspace search on the left (rank(T(u,.)) <= 12 would reveal a mult summand)
    # build A[i][k] masks over outputs
    import sys
    sys.path.insert(0, "scripts")
    from rank_search import coordinates
    lco, nL = coordinates(L)
    rco, nR = coordinates(R)
    nW = 24
    A = [[0] * nR for _ in range(nL)]
    for t in range(len(O)):
        mm = lco[t]
        while mm:
            lsb = mm & -mm
            i = lsb.bit_length() - 1
            kk = rco[t]
            while kk:
                l2 = kk & -kk
                A[i][l2.bit_length() - 1] ^= O[t]
                kk ^= l2
            mm ^= lsb
    rng = random.Random(3)
    hist = collections.Counter()
    for _ in range(20000):
        u = rng.getrandbits(nL)
        rows = [0] * nR
        mm = u
        while mm:
            lsb = mm & -mm
            Ai = A[lsb.bit_length() - 1]
            for k in range(nR):
                rows[k] ^= Ai[k]
            mm ^= lsb
        hist[rank([v for v in rows if v])] += 1
    print(f"  rank(T(u,.)) over 20k random u: {dict(sorted(hist.items()))}")


if __name__ == "__main__":
    main()
