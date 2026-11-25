"""Rebuild tensors_small.json from the exact_rewrite census (reproducibility).

Extracts the depth-1 bilinear blocks (42 / 70 / 99 / 25 CCX) as exact GF(2) slice
tensors in a canonical left/right coordinate basis, plus the known term table.
The 26-CCX family does not exist (see exact_rewrite README section 0.3): the census has
no 26-CCX depth-1 block; 99/70/42/25 are the real families.

usage: python extract_tensors.py <path-to-census.json> <out.json>
"""
import json
import sys


def coords(vecs):
    pd, order = {}, {}
    for v in vecs:
        w = v
        while w:
            lsb = w & -w
            if lsb in pd:
                w ^= pd[lsb]
            else:
                order[lsb] = len(order)
                pd[lsb] = w
                break
    out = []
    for v in vecs:
        row = 0
        w = v
        while w:
            lsb = w & -w
            w ^= pd[lsb]
            row ^= 1 << order[lsb]
        out.append(row)
    return out, len(order)


def extract(census, nccx):
    for sname, info in census["stages"].items():
        for fam in info.get("families", []):
            if fam["key"][0] == nccx and fam.get("reps"):
                rep = fam["reps"][0]
                pt = rep.get("phys_terms")
                if not pt:
                    continue
                L = [int(a, 16) for a, b, t in pt]
                R = [int(b, 16) for a, b, t in pt]
                outs = sorted({q for a, b, t in pt for q in t})
                wm = {q: i for i, q in enumerate(outs)}
                lco, nL = coords(L)
                rco, nR = coords(R)
                nW = len(outs)
                slices = [0] * nW
                masks = []
                for t, (a, b, tg) in enumerate(pt):
                    om = 0
                    for q in tg:
                        om |= 1 << wm[q]
                    masks.append(om)
                    for j in range(nW):
                        if (om >> j) & 1:
                            for i in range(nL):
                                if (lco[t] >> i) & 1:
                                    slices[j] ^= rco[t] << (i * nR)
                return dict(nccx=nccx, stage=sname, nL=nL, nR=nR, nW=nW,
                            nterms=len(pt), rankL=rep.get("rank_L"),
                            rankR=rep.get("rank_R"), inc=rep.get("incidence_total"),
                            slices=[hex(s) for s in slices],
                            known=[[int(l), int(r), int(m)]
                                   for l, r, m in zip(lco, rco, masks)])
    return None


def main():
    census = json.load(open(sys.argv[1]))
    out = {}
    for n in (42, 70, 99, 25):
        e = extract(census, n)
        if e:
            out[str(n)] = e
    json.dump(out, open(sys.argv[2], "w"))
    print("wrote", sys.argv[2], "tensors", list(out))


if __name__ == "__main__":
    main()
