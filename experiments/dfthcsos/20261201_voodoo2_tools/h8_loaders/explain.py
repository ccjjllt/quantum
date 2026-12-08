# Copyright 2026 James Barlow
# SPDX-License-Identifier: Apache-2.0
# Part of h8-loaders (QV2 chemistry loader rebuild). Written with AI assistance (Claude; Anthropic) under the owner's direction.
"""explain: two pictures of what a chemistry loader does and why the H8 rebuild is cheaper (static, exact GF(2)).

    plaid_figure(ir_before, ir_after, out_png, K=2, word=0, bit=0)
    ledger_figure(ir_before, ir_after, plan_json, out_png, K=2)

One output bit of loader K is a grid: 77 banks (address bits 4..10) across, 16 low addresses (bits 0..3) down; bank
76 holds only 3 addresses. A Toffoli in a loader computes u AND v, where each factor is an XOR of wires; on the grid a
factor that is (bank function) XOR (low function) is whole rows XOR whole columns, and their AND is a "plaid". The
loader's readout XORs some plaids, plus free columns (previous word, address bits, cached functions), into each bit.
"""
import json
from pathlib import Path
import numpy as np
import loader_emit as LE

N, NB, NL = 1219, 77, 16


def _grid(v):
    g = np.full((NL, NB), np.nan)
    for a in range(N):
        g[a & 15, a >> 4] = v >> a & 1
    return g


def loader_tables(ir_dir, K):
    """(products [(u, v)], bits [{word, bit, start, prods}], meta) for loader K, from exact truth tables."""
    irs = [json.load(open(Path(ir_dir) / f"angle_k_{k}.ir.json")) for k in range(K + 1)]
    prev = [0] * 35
    for k in range(K):
        _, prev = LE.ir_truth(irs[k], prev)
    ir = irs[K]; cols = ir["readout"]["columns"]; col = {c: i for i, c in enumerate(cols)}
    forms = {f["name"]: f["terms"] for f in ir["linear_forms"]}
    tt, new = LE.ir_truth(ir, prev)

    def ev(txt):
        v = 0
        for t in txt.split(" ^ "):
            t = t.strip()
            for u in (forms[t] if t in forms else ([t] if t and t != "0" else [])):
                v ^= tt[col[u]]
        return v
    prods, pidx = [], {}
    for f in ir["features"]:
        if f["kind"] == "product":
            pidx[col[f["name"]]] = len(prods); prods.append((ev(f["inputs"][0]), ev(f["inputs"][1])))
    bits = []
    for r, row in zip(ir["readout"]["rows"], new):
        free = 0; ps = []
        for j in r["terms"]:
            if j in pidx: ps.append(pidx[j])
            else: free ^= tt[j]
        bits.append(dict(word=r["word"], bit=r["bit"], start=row ^ free, prods=ps))
    meta = dict(toffolis=len(ir["features"]), products=len(prods),
                caches=sum(f["kind"] == "cache" for f in ir["features"]),
                mixed=sum(f.get("role") == "mixed cache" for f in ir["features"]))
    for b in bits:   # exactness: the bit's plaids XOR to its start grid on every table address
        acc = 0
        for i in b["prods"]: acc ^= prods[i][0] & prods[i][1]
        assert (acc ^ b["start"]) & ((1 << N) - 1) == 0
    return prods, bits, meta


def plaid_figure(ir_before, ir_after, out_png, K=2, word=None, bit=None, mid=8):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#eef1f5", "#2a78d6"]); cmap.set_bad("#c9cfd6")
    rows = [("QV2 (team ThemBones' loader)", ir_before, False), ("H8 rebuild (ours)", ir_after, True)]
    if word is None:   # default: the bit H8 paints with the most products
        _, bits, _ = loader_tables(ir_after, K)
        b = max(bits, key=lambda x: len(x["prods"])); word, bit = b["word"], b["bit"]
    fig, ax = plt.subplots(len(rows), 6, figsize=(17, 4.6), constrained_layout=True)
    for i, (name, d, twist) in enumerate(rows):
        prods, bits, meta = loader_tables(d, K)
        b = next(x for x in bits if x["word"] == word and x["bit"] == bit)
        u, v = prods[b["prods"][0]]
        res_mid = b["start"]
        for j in b["prods"][:mid]: res_mid ^= prods[j][0] & prods[j][1]
        panels = [("left to paint (step 0)", b["start"]), ("step 1: factor u", u), ("factor v", v),
                  ("u AND v: one plaid", u & v), (f"left after {mid} plaids", res_mid),
                  (f"after all {len(b['prods'])}: empty", 0)]
        for j, (t, val) in enumerate(panels):
            a = ax[i, j]; a.imshow(np.ma.masked_invalid(_grid(val)), cmap=cmap, vmin=0, vmax=1, aspect="auto",
                                   interpolation="nearest")
            if twist:
                for l in (7, 14):
                    a.add_patch(plt.Rectangle((-0.5, l - 0.5), NB, 1, fill=False, ec="#eb6834", lw=1.4))
            a.set_xticks([]); a.set_yticks([0, 7, 14] if j == 0 else [])
            a.set_title(t, fontsize=10)
        ax[i, 0].set_ylabel(f"{name}\n{meta['toffolis']} Toffolis\nlow address", fontsize=10)
    fig.suptitle(f"Loader k{K}, word {word} bit {bit}: banks across (0-76), low addresses down (0-15). "
                 "Orange: low columns 7 and 14, where H8's factors read 8 cached bank functions.", fontsize=11)
    fig.savefig(out_png, dpi=110); plt.close(fig)
    return word, bit


# Public loaders, measured from their published circuits for comparison only (static GF(2) analysis, 24 Nov).
PUBLIC_K2 = [dict(name="maoxin123 k2 (public)", tof=217, k=8, N=135, fix=0, reg=312, D=262, spec=48),
             dict(name="goodpjw2008 k2 (public)", tof=215, k=9, N=132, fix=0, reg=312, D=260, spec=48)]


def ledger_rows(ir_before, ir_after, plan_json, K=2, nout=24):
    _, _, mb = loader_tables(ir_before, K); _, _, ma = loader_tables(ir_after, K)
    pk = json.load(open(plan_json))["kinds"]
    d_reg = 2 * pk.get("plane", 0) + pk.get("single", 0)
    qv2 = dict(name="QV2 (ThemBones)", tof=mb["toffolis"], k=0, N=mb["products"], fix=0, reg=15 * nout,
               D=2 * mb["products"], spec=0)   # all 15 columns regular; every QV2 product is a rank-2 plane (measured)
    h8 = dict(name="H8 rebuild (ours)", tof=ma["toffolis"], k=ma["mixed"], N=ma["products"],
              fix=ma["products"] - sum(pk.values()), reg=13 * nout, D=d_reg, spec=2 * nout)
    return [qv2, h8] + (PUBLIC_K2 if K == 2 else [])


def ledger_figure(ir_before, ir_after, plan_json, out_png, K=2, nout=24):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rows = ledger_rows(ir_before, ir_after, plan_json, K, nout)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 1.2 + 0.75 * len(rows)), constrained_layout=True)
    C = dict(infra="#8a94a2", k="#eb6834", p="#2a78d6", fix="#6250d6", free="#1baf7a", spec="#eb6834")
    for i, r in enumerate(rows[::-1]):
        x = 0
        for w, c, lab in ((74, C["infra"], "74 caches"), (r["k"], C["k"], str(r["k"]) if r["k"] else ""),
                          (r["N"] - r["fix"], C["p"], f"{r['N'] - r['fix']} products"), (r["fix"], C["fix"], "")):
            if w:
                a1.barh(i, w, left=x, color=c, edgecolor="white"); a1.text(x + w / 2, i, lab, ha="center", va="center", color="white", fontsize=9)
            x += w
        a1.text(x + 2, i, f"{r['tof']}", va="center", fontsize=10)
        e = r["reg"] - r["D"]; x = 0
        a2.barh(i, r["D"], color=C["p"], edgecolor="white"); a2.text(r["D"] / 2, i, f"{r['D']} filled by products", ha="center", va="center", color="white", fontsize=9)
        a2.barh(i, e, left=r["D"], color="white", edgecolor=C["free"], hatch="///"); a2.text(r["D"] + e / 2, i, f"{e} free", ha="center", va="center", fontsize=9)
        if r["spec"]:
            a2.barh(i, r["spec"], left=r["reg"], color=C["spec"], edgecolor="white")
            a2.text(r["reg"] + r["spec"] / 2, i, f"{r['spec']}: cols 7, 14", ha="center", va="center", color="white", fontsize=9)
    for a in (a1, a2):
        a.set_yticks(range(len(rows))); a.set_yticklabels([r["name"] for r in rows[::-1]]); a.spines[["top", "right"]].set_visible(False)
    a1.set_xlim(0, 240); a1.set_title(f"Loader k{K}: Toffolis = 74 fixed caches + column-7/14 caches + products (purple: correction product)", fontsize=10)
    a2.set_xlim(0, 15 * nout); a2.set_title(f"Slots: {nout} outputs x 15 low columns = {15 * nout}; a product fills at most 2", fontsize=10)
    a2.set_yticklabels([])
    fig.savefig(out_png, dpi=110); plt.close(fig)
    return rows
