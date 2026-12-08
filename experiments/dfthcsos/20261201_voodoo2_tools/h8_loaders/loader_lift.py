#!/usr/bin/env python3
# Copyright 2026 James Barlow
# SPDX-License-Identifier: Apache-2.0
# AI-assisted (Claude, Anthropic), under the repository owner's direction.
"""loader_lift: lift a chemistry ANGLE_k loader circuit (.kmx text) back to readable, runnable Python, and prove it.

    python3 loader_lift.py LOADER.kmx [--out lifted.py] [--json summary.json]

A dfthcsos loader maps |a>|0...0> to |a>|word_0(a) ... word_4(a)> (5 angle words of 7 bits, 11-bit address a). Apart
from phases (HMR + conditioned CZ, which erase cached ANDs), it is a classical reversible circuit on basis states.
This tool tracks every wire symbolically as an XOR of named atoms:
  x0..x10         the address bits (selection register; low bits first)
  c<n> = A & B    a cached AND: a CCX onto a wire holding 0, later erased (HMR)
  p<n> = A & B    any other AND term (a "product" written into word or carrier wires)
where A and B are XORs of earlier atoms, exactly as the CNOT network prepared them. Equal AND definitions share one
atom, so compute/uncompute pairs cancel. The output is a Python module whose `words(a)` recomputes the five angle
words from the address with these atoms: the core, non-QROM logic of the loader, without the CNOT plumbing.
Proof: the module is executed on all 2,048 addresses and compared bit for bit with an independent truth-table
simulation of the circuit (the same semantics as loader_cache_census.py). Tier: static (exact classical function).
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

NSEL = 11
N = 1 << NSEL


def word_regs(named):
    """The word registers word_0 .. word_{J-1} in order (J is 5 for most families, fewer for some early ones)."""
    J = sum(1 for k in named if k.startswith("word_"))
    return [named[f"word_{i}"] for i in range(J)]


def parse(path):
    regs, members, ops = {}, collections.defaultdict(list), []
    for line in Path(path).read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        t = line.split()
        if t[0] == "REGISTER":
            regs[t[1]] = t[2].strip('"')
        elif t[0] == "APPEND_TO_REGISTER":
            members[t[2]].append(t[1])
        else:
            ops.append(t)
    named = {regs[r]: qs for r, qs in members.items() if r in regs}
    return named, ops


def truth_sim(sel, ops, init=None):
    """Independent truth-table simulation: wire -> bitset over all addresses. init: optional {wire: bitset} start
    values (e.g. the previous loader's words on the word wires)."""
    ALL = (1 << N) - 1
    val = collections.defaultdict(int)
    val.update(init or {})
    for i, q in enumerate(sel):
        v = 0
        for a in range(N):
            if (a >> i) & 1:
                v |= 1 << a
        val[q] = v
    for t in ops:
        op = t[0]
        if op == "X":
            val[t[1]] ^= ALL
        elif op == "CX":
            val[t[2]] ^= val[t[1]]
        elif op == "CCX":
            val[t[3]] ^= val[t[1]] & val[t[2]]
        elif op == "SWAP":
            val[t[1]], val[t[2]] = val[t[2]], val[t[1]]
        elif op == "HMR":
            val[t[1]] = 0
    return val


def lift(path, old_words=False, record=False):
    """old_words=True: word wires start as input atoms o<w>_<b> (the previous loader's words, as the official verifier
    loads them before every loader but the first) instead of 0."""
    named, ops = parse(path)
    sel = named["selection"]
    words = word_regs(named)
    ONE = 1                                   # bit 0 of every expression mask = the constant 1
    atoms = ["one"] + [f"x{i}" for i in range(len(sel))]
    defs = {}                                 # atom index -> (kind, maskA, maskB)
    by_def = {}                               # (min,max) masks -> atom index
    expr = collections.defaultdict(int)       # wire -> XOR mask over atoms
    for i, q in enumerate(sel):
        expr[q] = 1 << (i + 1)
    if old_words:
        for wi, w in enumerate(words):
            for bi, q in enumerate(w):
                expr[q] = 1 << len(atoms)
                atoms.append(f"o{wi}_{bi}")
    ncache = nprod = 0
    erased_at = {}
    word_wires = {q for w in words for q in w}
    epoch = collections.defaultdict(int)      # wire -> erasure count so far
    carrier = {}                              # atom -> "q<n>.<epoch>" for ANDs landing on a non-word wire
    carrier_erased_at = {}                    # carrier -> number of atoms that existed when it was erased
    events = []                               # record=True: (kind, atom or None, wire, {word wire: mask}) before each
    for t in ops:                             # AND and each erasure
        op = t[0]
        if record and op in ("CCX", "HMR"):
            snap = {q: expr[q] for q in word_wires}
            events.append([op, None, t[3] if op == "CCX" else t[1], snap])
        if op == "X":
            expr[t[1]] ^= ONE
        elif op == "CX":
            expr[t[2]] ^= expr[t[1]]
        elif op == "SWAP":
            expr[t[1]], expr[t[2]] = expr[t[2]], expr[t[1]]
        elif op == "CCX":
            a, b, c = expr[t[1]], expr[t[2]], t[3]
            key = (min(a, b), max(a, b))
            if key in by_def:
                k = by_def[key]
            else:
                k = len(atoms)
                fresh = expr[c] == 0
                if fresh:
                    atoms.append(f"c{ncache}")
                    ncache += 1
                else:
                    atoms.append(f"p{nprod}")
                    nprod += 1
                defs[k] = ("cache" if fresh else "product", a, b)
                by_def[key] = k
            expr[c] ^= 1 << k
            if record:
                events[-1][1] = k
            if c not in word_wires:
                carrier.setdefault(k, f"{c}.{epoch[c]}")
        elif op == "HMR":
            carrier_erased_at.setdefault(f"{t[1]}.{epoch[t[1]]}", len(atoms))
            epoch[t[1]] += 1
            m = expr[t[1]]
            if record:
                events[-1][1] = m                       # an erasure records the mask it erased
            if m and not (m & (m - 1)):                     # the wire held exactly one atom: the original erased it here
                erased_at.setdefault(m.bit_length() - 1, len(atoms))
            expr[t[1]] = 0
    out_masks = [[expr[q] for q in w] for w in words]
    lift.erased_at = erased_at                      # atom index -> number of atoms that existed at its erasure
    lift.carrier = carrier
    lift.events = events
    lift.carrier_erased_at = carrier_erased_at
    return named, ops, atoms, defs, out_masks


def mask_py(mask, atoms):
    terms = [atoms[i] for i in range(mask.bit_length()) if mask >> i & 1]
    return " ^ ".join(terms) if terms else "0"


def render(path, atoms, defs, out_masks):
    used = set()
    stack = [i for w in out_masks for m in w for i in range(m.bit_length()) if m >> i & 1]
    while stack:
        k = stack.pop()
        if k in used:
            continue
        used.add(k)
        if k in defs:
            _, a, b = defs[k]
            stack += [i for m in (a, b) for i in range(m.bit_length()) if m >> i & 1]
    L = [f'"""Lifted from {Path(path).name} by loader_lift.py: the loader\'s caches and products as Python.',
         "words(a) returns the five 7-bit angle words for address a (0 <= a < 2048), bit 0 = the word's first wire.",
         '"""', "", "", "def words(a):",
         "    one = 1",
         "    " + ", ".join(f"x{i}" for i in range(NSEL)) + " = (" + ", ".join(f"(a >> {i}) & 1" for i in range(NSEL)) + ")"]
    for k in sorted(defs):
        if k not in used:
            continue
        kind, a, b = defs[k]
        L.append(f"    {atoms[k]} = ({mask_py(a, atoms)}) & ({mask_py(b, atoms)})   # {kind}")
    L.append("    out = []")
    for wi, w in enumerate(out_masks):
        bits = ", ".join("(" + mask_py(m, atoms) + ")" for m in w)
        L.append(f"    out.append([{bits}])   # word_{wi}")
    L.append("    return [sum(bit << i for i, bit in enumerate(w)) for w in out]")
    src = "\n".join(L) + "\n"
    return src, used


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kmx")
    ap.add_argument("--out")
    ap.add_argument("--json")
    a = ap.parse_args()
    named, ops, atoms, defs, out_masks = lift(a.kmx)
    src, used = render(a.kmx, atoms, defs, out_masks)
    ns = {}
    exec(compile(src, "<lifted>", "exec"), ns)
    val = truth_sim(named["selection"], ops)
    words = word_regs(named)
    bad = 0
    for addr in range(N):
        got = ns["words"](addr)
        want = [sum(((val[q] >> addr) & 1) << i for i, q in enumerate(w)) for w in words]
        bad += got != want
    kinds = collections.Counter(defs[k][0] for k in used if k in defs)
    ccx = sum(1 for t in ops if t[0] == "CCX")
    summary = dict(file=str(a.kmx), ccx=ccx, atoms_defined=len(defs), atoms_used=dict(kinds),
                   lines=src.count("\n"), addresses_checked=N, mismatches=bad, equal=bad == 0)
    print(json.dumps(summary))
    if a.out:
        Path(a.out).write_text(src)
    if a.json:
        Path(a.json).write_text(json.dumps(summary, indent=1) + "\n")
    raise SystemExit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
