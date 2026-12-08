#!/usr/bin/env python3
# Copyright 2026 James Barlow
# SPDX-License-Identifier: Apache-2.0
# AI-assisted (Claude, Anthropic), under the repository owner's direction.
"""loader_ir (C59 S1, v0.2): a two-layer, agent-friendly representation of a chemistry loader family.

    python3 loader_ir.py FAMILY_DIR OUT_DIR [--low-bits 4]      # FAMILY_DIR holds angle_k_0.kmx .. angle_k_14.kmx

How the official verifier runs a family (dfthcsos/scoreinfra/circuits.py): loader 0 starts from zero word registers;
loader k > 0 starts from the words loader k-1 left (`reset_between_circuits`), and must leave its own. Then the loaders
run again in reverse order and each must turn its words back into the previous ones. So loader k is a *transition*
(a, words[k-1]) <-> (a, words[k]), and the public loaders read the previous words as free inputs.

The IR of loader k, over inputs v = [1, x0..x10, o<w>_<b>...] (o<w>_<b> = bit b of the previous loader's word w):
  Layer 1, features: every AND the loader computes, `name = (linear form) & (linear form)`, forms being XORs of inputs
    and earlier features, in circuit order. kind: cache (held on a spare wire, erased by measurement) or product
    (written into the words). Semantics (role, ANF degree and support over the address bits, reads_previous_words)
    are of the feature as a function of the address on the verifier's domain (previous words = words[k-1](a)).
  Layer 2, readout: a GF(2) matrix from [1, x, o, features] to the new word bits.
Checks (recorded in each JSON): words_k(a, words[k-1](a)) equals an independent simulation of the circuit started
from those words, on all 2,048 addresses (forward pass); applied to words[k] it returns words[k-1] (reverse pass);
and every feature takes the same value on both passes (so the transition reads the previous words only through
combinations it leaves unchanged). Tier: static (exact classical functions of the circuit files).
Outputs per loader: angle_k_<k>.ir.json and .ir.py (features(a, prev), M, words(a, prev)); family.json (index).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loader_lift as LL  # noqa: E402

NSEL, N = LL.NSEL, LL.N
ALL = (1 << N) - 1
TOOL = "loader_ir 0.2"
SCHEMA = "vqcc.loader_ir/0.2"
XB = [sum(1 << a for a in range(N) if (a >> i) & 1) for i in range(NSEL)]


class Unsupported(ValueError):
    """A loader whose shape these tools do not handle (reported, never silently mis-read)."""


def anf(bitset):
    t = [(bitset >> a) & 1 for a in range(N)]
    for i in range(NSEL):
        s = 1 << i
        for a in range(N):
            if a & s:
                t[a] ^= t[a ^ s]
    return [m for m in range(N) if t[m]]


def bits_of(m):
    return [i for i in range(m.bit_length()) if (m >> i) & 1]


def evaluate(defs, natoms, out_masks, nin, old_bits):
    """Truth tables (bitsets over addresses) of every atom and output bit, given the previous word bits."""
    tt = [ALL] + XB + list(old_bits)
    assert len(tt) == nin

    def ev(m):
        v = 0
        for i in bits_of(m):
            v ^= tt[i]
        return v
    for k in range(nin, natoms):
        _, a, b = defs[k]
        tt.append(ev(a) & ev(b))
    return tt, [ev(m) for w in out_masks for m in w]


def build_loader(path, prev_bits, low_bits=4):
    """IR record of one loader. prev_bits: truth tables of the previous loader's word bits (zeros for loader 0)."""
    named0, _ = LL.parse(path)
    if len(named0["selection"]) != NSEL:
        raise Unsupported(f"unsupported shape: {len(named0['selection'])}-bit address (these tools assume {NSEL})")
    named, ops, atoms, defs, out_masks = LL.lift(path, old_words=True)
    widths = [len(w) for w in LL.word_regs(named)]
    nb = sum(widths)
    nin = 1 + NSEL + nb
    first = not any(prev_bits)
    tt, new_bits = evaluate(defs, len(atoms), out_masks, nin, prev_bits)
    _, back_bits = evaluate(defs, len(atoms), out_masks, nin, new_bits)
    tt_rev, _ = evaluate(defs, len(atoms), out_masks, nin, new_bits)
    # independent simulation of the circuit from the previous words
    init = {q: prev_bits[j] for j, q in enumerate(q for w in LL.word_regs(named) for q in w)}
    val = LL.truth_sim(named["selection"], ops, init)
    sim_bits = [val[q] for w in LL.word_regs(named) for q in w]
    # keep only the atoms the outputs depend on
    used, stack = set(), [i for w in out_masks for m in w for i in bits_of(m)]
    while stack:
        k = stack.pop()
        if k not in used:
            used.add(k)
            if k in defs:
                stack += [i for m in defs[k][1:] for i in bits_of(m)]
    feats = [k for k in sorted(defs) if k in used]
    erased_at = getattr(LL.lift, "erased_at", {})
    step_of = {}                                   # atom count -> number of used features created by then

    def steps_before(natoms_then):
        return sum(1 for k in feats if k < natoms_then)
    # carriers: ANDs accumulated on one non-word wire between two erasures (named C0, C1, ... in order of first use)
    raw = getattr(LL.lift, "carrier", {})
    cer = getattr(LL.lift, "carrier_erased_at", {})
    carrier_name, carriers = {}, []
    for k in feats:
        if k in raw:
            if raw[k] not in {c["wire_epoch"] for c in carriers}:
                carriers.append(dict(name=f"C{len(carriers)}", wire_epoch=raw[k],
                                     erased_after=(steps_before(cer[raw[k]]) - 1 if raw[k] in cer else None), members=[]))
            cobj = next(c for c in carriers if c["wire_epoch"] == raw[k])
            carrier_name[k] = cobj["name"]
    names = {0: "1", **{i + 1: f"x{i}" for i in range(NSEL)}}
    oname, j = {}, 1 + NSEL
    for w, wd in enumerate(widths):
        for b in range(wd):
            names[j] = f"o{w}_{b}"
            j += 1
    omask = sum(1 << i for i in range(1 + NSEL, nin))
    low = set(range(low_bits))
    reads = {}
    feat_rec, taken = [], set()
    for k in feats:
        kind, a, b = defs[k]
        r = bool((a | b) & omask) or any(reads.get(i) for i in bits_of(a | b))
        reads[k] = r
        mons = anf(tt[k])
        support = sorted({i for m in mons for i in range(NSEL) if (m >> i) & 1})
        deg = max((bin(m).count("1") for m in mons), default=0)
        sup = set(support)
        role = ("product" if kind == "product" else
                "low cache" if sup <= low else "high cache" if not (sup & low) else "mixed cache")
        nm = None
        if len(mons) == 1 and deg >= 2:
            vs = [i for i in range(NSEL) if (mons[0] >> i) & 1]
            tag = "l" if set(vs) <= low else ("h" if not set(vs) & low else "m")
            nm = tag + "_".join(str(i) for i in vs)
            if nm in taken:
                nm = None
        if nm is None:
            nm = ("c" if kind == "cache" else "p") + str(len(feat_rec))
        taken.add(nm)
        names[k] = nm
        feat_rec.append(dict(name=nm, kind=kind, role=role, degree=deg, support=[f"x{i}" for i in support],
                             n_monomials=len(mons), reads_previous_words=r,
                             same_on_reverse_pass=tt[k] == tt_rev[k],
                             carrier=carrier_name.get(k), lift_atom=k,
                             erased_after=(steps_before(erased_at[k]) - 1 if k in erased_at else None), _a=a, _b=b))
    form_count = collections.Counter(m for f in feat_rec for m in (f["_a"], f["_b"]))
    forms, fname = [], {}
    for m, c in form_count.most_common():
        if c >= 2 and len(bits_of(m)) >= 2:
            fname[m] = f"L{len(forms)}"
            forms.append(dict(name=fname[m], uses=c, terms=[names[i] for i in bits_of(m)]))

    def form_txt(m):
        return fname.get(m) or (" ^ ".join(names[i] for i in bits_of(m)) if m else "0")
    for f in feat_rec:
        f["inputs"] = [form_txt(f.pop("_a")), form_txt(f.pop("_b"))]
    cols = [names[i] for i in range(nin)] + [names[k] for k in feats]
    colidx = {i: i for i in range(nin)} | {k: nin + j for j, k in enumerate(feats)}
    rows, r_i = [], 0
    for wi, w in enumerate(out_masks):
        for bi, m in enumerate(w):
            rows.append(dict(word=wi, bit=bi, terms=sorted(colidx[i] for i in bits_of(m))))
            r_i += 1
    for c in carriers:
        c["members"] = [f["name"] for f in feat_rec if f["carrier"] == c["name"]]
        del c["wire_epoch"]
    roles = collections.Counter(f["role"] for f in feat_rec)
    rec = dict(
        schema=SCHEMA, tool=TOOL,
        circuit=dict(file=Path(path).name, sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                     qubits=len({x for t in ops for x in t[1:] if x.startswith("q")}),
                     toffolis=sum(1 for t in ops if t[0] == "CCX"), cnots=sum(1 for t in ops if t[0] == "CX")),
        address=dict(bits=NSEL, low_bits=low_bits, note="x_i = bit i of the address a; low = the low_bits lowest"),
        word_bits=widths,
        previous_words=("zero (first loader)" if first else
                        "o<w>_<b> = bit b of word w left by the previous loader (the verifier loads them first)"),
        summary=dict(features=len(feat_rec), cached=sum(f["kind"] == "cache" for f in feat_rec),
                     products=sum(f["kind"] == "product" for f in feat_rec), roles=dict(roles),
                     reading_previous_words=sum(f["reads_previous_words"] for f in feat_rec),
                     carriers=sum(1 for c in carriers if c["members"]),
                     largest_carrier=max((len(c["members"]) for c in carriers), default=0),
                     named_linear_forms=len(forms)),
        linear_forms=forms, features=feat_rec,
        carriers=[c for c in carriers if c["members"]],
        readout=dict(columns=cols, rows=rows,
                     note="new bit(word, bit) = XOR of the listed columns of v = [1, x, o, features]"),
        checks=dict(forward_equals_simulation=new_bits == sim_bits, reverse_returns_previous=back_bits == list(prev_bits),
                    features_same_on_both_passes=all(f["same_on_reverse_pass"] for f in feat_rec), addresses=N,
                    method="symbolic lift evaluated on the verifier's chain vs independent truth-table simulation"))
    return rec, new_bits


def to_python(rec):
    nb = sum(rec["word_bits"])
    L = [f'"""{rec["circuit"]["file"]} as a two-layer loader IR ({rec["schema"]}, {rec["tool"]}).',
         "Inputs: address a and prev, the previous loader's five words (zeros for loader 0).",
         f"features(a, prev): every AND; M: GF(2) readout from v = [1, x0..x10, o.., features] to {nb} bits;",
         f'words(a, prev): the new words (widths {rec["word_bits"]})."""', "", ""]
    if rec["linear_forms"]:
        L.append("# linear forms used more than once (each defined just before its first use)")
        for f in rec["linear_forms"]:
            L.append(f"#   {f['name']} = {' ^ '.join(f['terms'])}   (used {f['uses']}x)")
        L.append("")
    W = rec["word_bits"]
    L += [f"WIDTHS = {W}", "", "",
          "def inputs(a, prev):",
          "    v = {'1': 1}",
          "    for i in range(11):",
          "        v[f'x{i}'] = (a >> i) & 1",
          "    for w, width in enumerate(WIDTHS):",
          "        for b in range(width):",
          "            v[f'o{w}_{b}'] = (prev[w] >> b) & 1",
          "    return v", "", "",
          "def features(a, prev):",
          "    v = inputs(a, prev)",
          "    " + ", ".join(f"x{i}" for i in range(11)) + " = (v[f'x{i}'] for i in range(11))",
          "    o = {k: v[k] for k in v if k.startswith('o')}"]
    forms = {f["name"]: f for f in rec["linear_forms"]}
    emitted = set()
    import re

    def sub(expr):
        return re.sub(r"\bo(\d+)_(\d+)\b", r"o['o\1_\2']", expr)
    L.append("    f = {}")
    for ft in rec["features"]:
        for inp in ft["inputs"]:
            if inp in forms and inp not in emitted:
                L.append(f"    {inp} = " + sub(" ^ ".join(forms[inp]["terms"])))
                emitted.add(inp)
        tag = f"{ft['kind']}, {ft['role']}, degree {ft['degree']}" + (", reads previous words" if ft["reads_previous_words"] else "")
        L.append(f"    {ft['name']} = f['{ft['name']}'] = ({sub(ft['inputs'][0])}) & ({sub(ft['inputs'][1])})   # {tag}")
    L += ["    return f", "", "",
          "COLUMNS = " + json.dumps(rec["readout"]["columns"]),
          "M = " + json.dumps([r["terms"] for r in rec["readout"]["rows"]]) + "   # row r = output bit r: column indices to XOR",
          "", "",
          "def words(a, prev=None):",
          "    prev = prev or [0] * len(WIDTHS)",
          "    v = inputs(a, prev)",
          "    v.update(features(a, prev))",
          "    col = [v[c] for c in COLUMNS]",
          "    bits = [sum(col[j] for j in row) & 1 for row in M]",
          "    out, i = [], 0",
          "    for w in WIDTHS:",
          "        out.append(sum(bits[i + j] << j for j in range(w)))",
          "        i += w",
          "    return out", ""]
    return "\n".join(L)


def to_text(rec):
    s, c = rec["summary"], rec["circuit"]
    return (f"{c['file']}: {c['qubits']} qubits, {c['toffolis']} Toffolis. {s['features']} ANDs = {s['cached']} cached "
            f"+ {s['products']} products ({s['reading_previous_words']} read the previous words); roles {s['roles']}.")


def words_table(bits, widths):
    out, i = [], 0
    for w in widths:
        out.append(bits[i:i + w])
        i += w
    return [[sum(((col[j] >> a) & 1) << j for j in range(len(col))) for col in out] for a in range(N)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("family_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--low-bits", type=int, default=4)
    a = ap.parse_args()
    src, out = Path(a.family_dir), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(src.glob("angle_k_*.kmx"), key=lambda p: int(p.stem.split("_")[-1]))
    prev, index, ok = None, [], True
    for f in files:
        named, _ = LL.parse(f)
        nb = sum(len(w) for w in LL.word_regs(named))
        rec, new_bits = build_loader(f, prev or [0] * nb, a.low_bits)
        src_py = to_python(rec)
        ns = {}
        exec(compile(src_py, "<ir>", "exec"), ns)       # the emitted Python must agree with the record on samples
        prevw = words_table(prev or [0] * nb, rec["word_bits"])
        neww = words_table(new_bits, rec["word_bits"])
        py_ok = all(ns["words"](x, prevw[x]) == neww[x] for x in range(0, N, 7))
        rec["checks"]["python_matches_on_sampled_addresses"] = py_ok
        good = all(v for k, v in rec["checks"].items() if isinstance(v, bool))
        ok &= good
        stem = f.stem
        (out / f"{stem}.ir.json").write_text(json.dumps(rec, indent=1) + "\n")
        (out / f"{stem}.ir.py").write_text(src_py)
        index.append(dict(loader=stem, sha256=rec["circuit"]["sha256"], summary=rec["summary"], checks_pass=good))
        print(("PASS " if good else "FAIL ") + to_text(rec))
        prev = new_bits
    (out / "family.json").write_text(json.dumps(dict(schema=SCHEMA, tool=TOOL, source=str(src), loaders=index), indent=1) + "\n")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
