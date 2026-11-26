"""Turn 8 — polynomial-degree census of the 890Q finish/unfinish blocks.

For each maximal pure block, treat wires that are read before written as independent
variables, wires written first as |0>, and propagate the GF(2) polynomial of every wire
through CX / CCX / SWAP / X.  The maximum degree of any surviving wire tells us whether
the block is a bilinear (degree 2) field operation, a cubic/quartic companion product, or
a higher-degree fused chain.

Outputs degree_census.json (family -> degree histogram + T by degree).
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
ART.mkdir(exist_ok=True)
SRC = HERE.parent / "20261125_dqi_890rev4" / "artifacts"
PURE = {"X", "CX", "SWAP", "CCX"}
CAP_MONO = 100_000
CAP_TOTAL = 1_000_000


def blocks(path):
    out, cur, wires = [], [], set()
    for line in Path(path).open():
        s = line.strip()
        if not s or s.startswith(("APPEND", "REGISTER", "SEMANTIC", "ANNOTATION", "INFO_TAG")):
            continue
        p = s.split()
        o = p[0]
        cond = "if" in p
        if o not in PURE or cond:
            if cur:
                out.append((cur, wires))
                cur, wires = [], set()
            continue
        qs = [int(x[1:]) for x in p[1:] if x[0] == "q" and x[1:].isdigit()]
        cur.append((o, qs))
        wires.update(qs)
    if cur:
        out.append((cur, wires))
    return out


def family(n):
    if n == 1:
        return "and1"
    if n == 25:
        return "f25"
    if n == 42:
        return "gf12"
    if n == 70:
        return "f70"
    if n == 84:
        return "f84"
    if n == 99:
        return "dim24"
    if n == 126:
        return "f126"
    if n == 198:
        return "f198"
    if n % 42 == 0 and n >= 504:
        return "chain42"
    if n % 99 == 0 and n >= 396:
        return "chain99"
    return "other"


def poly_degree(ops, wires):
    first = {}
    for o, q in ops:
        if o == "CCX":
            for x in q[:2]:
                first.setdefault(x, "r")
            first.setdefault(q[2], "w")
        elif o == "CX":
            first.setdefault(q[0], "r")
            first.setdefault(q[1], "w")
        elif o == "SWAP":
            first.setdefault(q[0], "r")
            first.setdefault(q[1], "r")
        elif o == "X":
            first.setdefault(q[0], "w")
    inputs = [w for w in sorted(first) if first[w] == "r"]
    idx = {w: i for i, w in enumerate(inputs)}
    poly = {w: ({1 << idx[w]: 1} if w in idx else {}) for w in wires}

    def mul(a, b):
        if not a or not b:
            return {}
        out = defaultdict(int)
        for ma in a:
            for mb in b:
                out[ma | mb] ^= 1
        return {m: 1 for m in out if out[m]}

    for o, q in ops:
        if o == "CX":
            s, t = q[0], q[1]
            for m in poly[s]:
                poly[t][m] = poly[t].get(m, 0) ^ 1
            poly[t] = {m: 1 for m in poly[t] if poly[t][m]}
        elif o == "SWAP":
            poly[q[0]], poly[q[1]] = poly[q[1]], poly[q[0]]
        elif o == "CCX":
            a, b, t = q[0], q[1], q[2]
            prod = mul(poly[a], poly[b])
            for m in prod:
                poly[t][m] = poly[t].get(m, 0) ^ 1
            poly[t] = {m: 1 for m in poly[t] if poly[t][m]}
            if len(poly[t]) > CAP_MONO:
                return -1, 0
        if sum(len(p) for p in poly.values()) > CAP_TOTAL:
            return -1, 0
    md, nm = 0, 0
    for p in poly.values():
        if p:
            md = max(md, max(bin(m).count("1") for m in p))
            nm = max(nm, len(p))
    return md, nm


def main():
    out = {}
    for stage in ("finish", "unfinish"):
        p = SRC / f"{stage}.kmx"
        if not p.exists():
            out[stage] = {"status": "missing"}
            continue
        byfam = defaultdict(list)
        for ops, wires in blocks(p):
            n = sum(1 for o, q in ops if o == "CCX")
            if n:
                byfam[family(n)].append((ops, wires))
        res = {}
        for fam, items in byfam.items():
            deg = Counter()
            tdeg = Counter()
            capped = 0
            nmax = 0
            for ops, wires in items:
                d, nm = poly_degree(ops, wires)
                if d < 0:
                    capped += 1
                else:
                    deg[d] += 1
                    tdeg[d] += sum(1 for o, q in ops if o == "CCX")
                    nmax = max(nmax, nm)
            res[fam] = {"blocks": len(items), "degree_hist": dict(sorted(deg.items())),
                        "T_by_degree": dict(sorted(tdeg.items())), "capped": capped,
                        "max_monomials": nmax}
        out[stage] = res
    (ART / "degree_census.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
