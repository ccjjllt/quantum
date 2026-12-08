#!/usr/bin/env python3
# Copyright 2026 James Barlow
# SPDX-License-Identifier: Apache-2.0
# AI-assisted (Claude, Anthropic), under the repository owner's direction.
"""loader_emit (C59 S2, v0.2): emit kickmix loader circuits (.kmx) from loader IRs (loader_ir 0.2 JSON).

    python3 loader_emit.py IR_DIR OUT_DIR [--check]     # IR_DIR from loader_ir.py; writes angle_k_<k>.kmx

The IR may be edited; the emitter builds whatever it describes. A loader is a transition: its word wires start
holding the previous loader's words (inputs o<w>_<b>) and must end holding the new ones (readout rows).
The emitter keeps, for every live wire, its exact content as an XOR mask over the IR columns [1, x, o, features]
(the same symbolic algebra loader_lift uses). Then:
  * linear readout terms (constant, address bits, other words' old bits) are XORed into each word wire first;
  * each feature f = (A) & (B), in IR order: A and B are found as XORs of live wires by GF(2) elimination, built in
    place on one of their own wires (CNOTs, undone after), and one Toffoli writes f: straight into its output bits
    (CNOT fan-out sandwich) when nothing later reads f, otherwise onto a fresh wire, XORed into its output bits;
  * a feature on its own wire is kept while a later form, or a later cache's erasure, still names it; then it is
    erased by measurement: HMR, and CZ of its rebuilt inputs conditioned on the outcome (no Toffoli).
Because contents are tracked symbolically for any previous words, the circuit is right on the verifier's forward and
reverse passes alike. Toffolis = number of features. --check simulates each emitted loader along the family chain,
forward and reverse, and confirms every other wire returns to 0. Quantum phases are checked by the official verifier.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loader_lift as LL  # noqa: E402

NSEL = 11


def gf2_reduce_ops(T, n):
    """Row operations (i ^= j) that reduce the invertible n x n GF(2) matrix T (rows as ints) to the identity,
    and T's inverse. Applying CX(j -> i) for those ops in reverse order maps a register holding v to T v."""
    A, I, ops = list(T), [1 << i for i in range(n)], []
    for c in range(n):
        r = next((r for r in range(c, n) if (A[r] >> c) & 1), None)
        if r is None:
            raise ValueError("singular")
        if r != c:
            A[c] ^= A[r]
            I[c] ^= I[r]
            ops.append((c, r))
        for r2 in range(n):
            if r2 != c and (A[r2] >> c) & 1:
                A[r2] ^= A[c]
                I[r2] ^= I[c]
                ops.append((r2, c))
    return ops, I                      # I = T^-1 (rows)


def matvec(A, v):
    return sum(((bin(row & v).count("1") & 1) << j) for j, row in enumerate(A))


class Unsolvable(Exception):
    def __init__(self, msg, residual=0, step=None):
        super().__init__(msg)
        self.residual, self.step = residual, step


def ir_truth(ir, prev_bits):
    """Truth tables (bitsets over the 2,048 addresses) of every IR column and the new word bits, given the previous
    word bits."""
    N = LL.N
    ALL = (1 << N) - 1
    cols = ir["readout"]["columns"]
    col = {c: i for i, c in enumerate(cols)}
    forms = {f["name"]: f["terms"] for f in ir["linear_forms"]}
    tt = [ALL] + [sum(1 << a for a in range(N) if (a >> i) & 1) for i in range(NSEL)] + list(prev_bits)

    def ev(txt):
        v = 0
        for t in txt.split(" ^ "):
            t = t.strip()
            for u in (forms[t] if t in forms else ([t] if t and t != "0" else [])):
                v ^= tt[col[u]]
        return v
    for f in ir["features"]:
        tt.append(ev(f["inputs"][0]) & ev(f["inputs"][1]))
    new = []
    for r in ir["readout"]["rows"]:
        v = 0
        for j in r["terms"]:
            v ^= tt[j]
        new.append(v)
    return tt, new


def emit(ir, keep=None, pairs=None):
    """keep: {feature name: step} - hold that feature on its own wire at least until that step.
    pairs: per IR column, its truth table on the forward pass | (on the reverse pass << 2048). When a form is not an
    XOR of live wires symbolically, it is looked for on those two domains, the only ones the verifier runs."""
    keep = keep or {}
    step = [0]
    cols = ir["readout"]["columns"]
    col = {c: i for i, c in enumerate(cols)}
    forms = {f["name"]: f["terms"] for f in ir["linear_forms"]}
    widths = ir["word_bits"]
    nb = sum(widths)
    nin = 1 + NSEL + nb
    feats = ir["features"]

    def mask_of(txt):
        m = 0
        for t in txt.split(" ^ "):
            t = t.strip()
            for u in (forms[t] if t in forms else ([t] if t and t != "0" else [])):
                m ^= 1 << col[u]
        return m

    first = False          # loader 0 too: on the reverse pass its word wires start from its own words
    live_o = -1
    A = {f["name"]: (mask_of(f["inputs"][0]) & live_o, mask_of(f["inputs"][1]) & live_o) for f in feats}
    fcol = {f["name"]: col[f["name"]] for f in feats}
    rowmask = [sum(1 << j for j in r["terms"]) & live_o for r in ir["readout"]["rows"]]

    L = []
    cont = {}                                   # live wire -> content mask
    nq = 0
    sel = [f"q{i}" for i in range(NSEL)]
    for i, q in enumerate(sel):
        cont[q] = 1 << (1 + i)
    nq = NSEL
    out_wire = []
    hdr = [f"APPEND_TO_REGISTER {x} r0" for x in sel] + ['REGISTER r0 "selection"']
    j = 1 + NSEL
    for wi, w in enumerate(widths):
        ws = [f"q{nq + b}" for b in range(w)]
        nq += w
        hdr += [f"APPEND_TO_REGISTER {x} r{wi + 1}" for x in ws] + [f'REGISTER r{wi + 1} "word_{wi}"']
        for x in ws:
            cont[x] = 0 if first else 1 << j
            j += 1
        out_wire += ws
    free, peak = [], nq

    def alloc():
        nonlocal nq, peak
        if free:
            w = free.pop()
            cont[w] = 0
            return w
        w = f"q{nq}"
        nq += 1
        peak = max(peak, nq)
        cont[w] = 0
        return w

    def op(s):
        t = s.split()
        if t[0] == "X":
            cont[t[1]] ^= 1
        elif t[0] == "CX":
            cont[t[2]] ^= cont[t[1]]
        L.append(s)

    def solve(target, exclude):
        """Live wires (not in exclude) whose contents XOR to target, allowing the constant 1. Returns (wires, const)."""
        const = target & 1
        target &= ~1
        if not target:
            return [], const
        # fast path: each term sits alone on a wire
        by = {}
        for w, m in cont.items():
            if w not in exclude and m and not (m & (m - 1)):
                by.setdefault(m, w)
        ws, ok, t = [], True, target
        while t:
            low = t & -t
            if low in by:
                ws.append(by[low])
                t ^= low
            else:
                ok = False
                break
        if ok:
            return ws, const
        # Gaussian elimination over the live wire contents (constant bit dropped, then fixed by X)
        basis = []                                  # (pivot bit, vector, wire set)
        for w, m in cont.items():
            if w in exclude:
                continue
            v, s = m & ~1, {w}
            cbit = m & 1
            for pb, bv, bs, bc in basis:
                if v & pb:
                    v ^= bv
                    s ^= bs
                    cbit ^= bc
            if v:
                basis.append((v & -v, v, s, cbit))
        v, s, cbit = target, set(), 0
        for pb, bv, bs, bc in basis:
            if v & pb:
                v ^= bv
                s ^= bs
                cbit ^= bc
        if v and pairs is not None:
            return solve_truth(target | const, exclude)
        if v:
            raise Unsolvable(f"no XOR of live wires gives the form; {bin(v).count('1')} term(s) short", v, step[0])
        return sorted(s), const ^ cbit

    o_end = nin                                      # columns from here on are features

    def pair_of(m):
        v = 0
        for i in range(m.bit_length()):
            if (m >> i) & 1:
                v ^= pairs[i]
        return v

    def solve_truth(target, exclude):
        FULL = pairs[0]
        basis = []
        for w, m in cont.items():
            if w in exclude or not m:
                continue
            v, s_ = pair_of(m), {w}
            for pb, bv, bs in basis:
                if v & pb:
                    v ^= bv
                    s_ ^= bs
            if v:
                basis.append((v & -v, v, s_))
        for tgt, const in ((pair_of(target), 0), (pair_of(target) ^ FULL, 1)):
            v, s_ = tgt, set()
            for pb, bv, bs in basis:
                if v & pb:
                    v ^= bv
                    s_ ^= bs
            if not v:
                return sorted(s_), const
        gone = 0                                     # features the form names that are no longer on a wire of their own
        singles = {m for m in cont.values() if m and not (m & (m - 1))}
        for i in range(o_end, target.bit_length()):
            if (target >> i) & 1 and (1 << i) not in singles:
                gone |= 1 << i
        raise Unsolvable("form not an XOR of live wires on the verifier's domains", gone, step[0])

    def build(target, exclude, avoid=()):
        """Put `target` on one wire, in place, pivoting on a wire not in `avoid` (wires another form still needs);
        a fresh scratch copy when every candidate is avoided. Returns (wire, undo ops)."""
        ws, const = solve(target, exclude)
        if len(ws) == 1 and not const and ws[0] not in avoid:
            return ws[0], []
        piv = [w for w in ws if w not in avoid]
        if not piv:                                 # scratch copy
            p = alloc()
            ops = [f"CX {w} {p}" for w in ws] + ([f"X {p}"] if const else [])
            for s_ in ops:
                op(s_)
            return p, ops + ["FREE " + p]
        p = piv[0]
        ops = [f"CX {w} {p}" for w in ws if w != p] + ([f"X {p}"] if const else [])
        for s_ in ops:
            op(s_)
        return p, ops

    def undo(ops):
        for s in reversed(ops):                        # cleanup first, then release scratch wires
            if not s.startswith("FREE "):
                op(s)
        for s in ops:
            if s.startswith("FREE "):
                free.append(s.split()[1])

    def and_op(a, b, target_wire, gate):
        tw = {target_wire} if target_wire else set()
        sa, _ = solve(a, tw)                        # wires form A will read: B must not pivot on them
        cb, ub = build(b, tw, avoid=set(sa))
        ca, ua = build(a, {cb} | tw)
        if ca == cb:
            raise Unsolvable("both AND inputs landed on one wire")
        L.append(gate(ca, cb))
        undo(ua)
        undo(ub)

    # The readout is new = T.old + (address/constant terms) + M.features, T invertible on the word bits.
    # Everything written into the words before the end is pre-multiplied by T^-1; T itself is a CNOT network at the
    # end, so during the computation word wire j holds old_j + (T^-1 . what has been written)_j.
    o0 = 1 + NSEL
    if first:
        T = [1 << j for j in range(nb)]
    else:
        T = [(rowmask[j] >> o0) & ((1 << nb) - 1) for j in range(nb)]
    t_ops, Tinv = gf2_reduce_ops(T, nb)

    def column(c):                       # which new bits contain column c, as an nb-bit vector
        return sum(((rowmask[j] >> c) & 1) << j for j in range(nb))

    def pre(c):                          # word wires to write column c into, before the final T network
        v = matvec(Tinv, column(c))
        return [out_wire[j] for j in range(nb) if (v >> j) & 1]
    for c in range(o0):                  # constant and address terms
        for ow in pre(c):
            op(f"X {ow}" if c == 0 else f"CX {sel[c - 1]} {ow}")
    feeds = {f["name"]: pre(fcol[f["name"]]) for f in feats}
    # lifetimes
    idx = {f["name"]: k for k, f in enumerate(feats)}

    def feeds_any(n):
        return bool(feeds[n])
    need = {f["name"]: -1 for f in feats}
    for f in feats:
        for m in A[f["name"]]:
            for g in feats:
                if m >> fcol[g["name"]] & 1:
                    need[g["name"]] = max(need[g["name"]], idx[f["name"]])
    cerase = {c["name"]: c["erased_after"] for c in ir.get("carriers", [])}
    scheduled = set()
    for f in feats:                                    # follow the original's erasure point where it had one
        when = f.get("erased_after")
        if when is None and f.get("carrier") in cerase:
            when = cerase[f["carrier"]]
        if when is not None and f["kind"] == "cache":
            need[f["name"]] = max(when, idx[f["name"]])
            scheduled.add(f["name"])
        elif f["kind"] == "product" and feeds_any(f["name"]):
            need[f["name"]] = -1                       # products go straight into the words; later forms read them there
    for n, kk in keep.items():
        need[n] = max(need[n], kk)
    for f in reversed(feats):                          # an erasure rebuilds the inputs: without a recorded
        n = f["name"]                                  # erasure point, they must outlive it (with one, the solver
        if (need[n] >= 0 or f["kind"] == "cache") and n not in scheduled:   # and keep-extension decide)
            end = max(need[n], idx[n])
            for m in A[n]:
                for g in feats:
                    if m >> fcol[g["name"]] & 1:
                        need[g["name"]] = max(need[g["name"]], end)
    wire_of = {}
    pending = {}

    def erase(n):
        w = wire_of.pop(n)
        L.append(f"HMR {w} b0")
        cont[w] = 0
        and_op(A[n][0], A[n][1], None, lambda c1, c2: f"CZ {c1} {c2} if b0")
        del cont[w]
        free.append(w)

    for k, f in enumerate(feats):
        step[0] = k
        n = f["name"]
        outs = feeds[n]
        if need[n] < 0 and outs:                        # nothing later reads it: write it straight into the outputs
            w0, rest = outs[0], outs[1:]
            for wi in rest:
                op(f"CX {w0} {wi}")
            and_op(A[n][0], A[n][1], w0, lambda c1, c2, w0=w0: f"CCX {c1} {c2} {w0}")
            cont[w0] ^= 1 << fcol[n]
            for wi in rest:
                op(f"CX {w0} {wi}")
        else:
            t = alloc()
            and_op(A[n][0], A[n][1], t, lambda c1, c2, t=t: f"CCX {c1} {c2} {t}")
            cont[t] = 1 << fcol[n]
            wire_of[n] = t
            for ow in outs:
                op(f"CX {t} {ow}")
            pending.setdefault(max(need[n], k), []).append(n)
        step[0] = k + 1                                 # erasures after feature k count as step k + 1
        for m in sorted(pending.pop(k, []), key=lambda m: -idx[m]):
            erase(m)
    step[0] = len(feats) + 1
    for kk in sorted(pending):
        for m in sorted(pending[kk], key=lambda m: -idx[m]):
            erase(m)
    for i, j in reversed(t_ops):          # the T network: register v -> T v
        op(f"CX {out_wire[j]} {out_wire[i]}")
    final_ok = all(cont[ow] == rowmask[r] for r, ow in enumerate(out_wire))
    stats = dict(qubits=peak, toffolis=sum(1 for x in L if x.startswith("CCX")),
                 cnots=sum(1 for x in L if x.startswith("CX")), features=len(feats), symbolic_outputs_match=final_ok)
    return "\n".join(hdr + L) + "\n", stats


def emit_auto(ir, max_rounds=400, pairs=None):
    """Emit; when a form is short of features that were already written into the words, keep those features on
    their own wires until that step and emit again. Costs CNOTs and live qubits, never Toffolis."""
    cols = ir["readout"]["columns"]
    fset = {f["name"] for f in ir["features"]}
    keep = {}
    for r in range(max_rounds):
        try:
            text, st = emit(ir, keep, pairs)
            st["kept_for_solvability"] = len(keep)
            st["rounds"] = r + 1
            return text, st
        except Unsolvable as e:
            names = [cols[i] for i in range(e.residual.bit_length()) if (e.residual >> i) & 1]
            if not names or any(n not in fset for n in names):
                raise
            grew = False
            for n in names:
                if keep.get(n, -1) < e.step:
                    keep[n] = e.step
                    grew = True
            if not grew:
                raise
    raise Unsolvable("too many rounds")


def emit_scheduled(ir, ref_path, pairs=None, keep=None):
    """Emit following the original circuit's word-wire schedule.

    ref_path: the original loader (.kmx). Its lift records, before every AND and every erasure, what each word wire held
    (as XOR masks). The emitter steers its own word wires to those contents (CNOTs found by GF(2) elimination over the
    live wires), does each AND where the original did (into the same word wire when the original wrote it there, else
    onto a fresh wire) and erases cached ANDs at the original's erasure points, retrying later if an erasure's inputs
    are not yet recoverable. Features the IR no longer has (edits) are skipped; masks are restricted to the IR's columns.
    keep: {feature: event index} holds a feature's wire at least until that event."""
    keep = keep or {}
    cols = ir["readout"]["columns"]
    col = {c: i for i, c in enumerate(cols)}
    forms = {f["name"]: f["terms"] for f in ir["linear_forms"]}
    widths = ir["word_bits"]
    nb = sum(widths)
    nin = 1 + NSEL + nb
    feats = ir["features"]
    fcol = {f["name"]: col[f["name"]] for f in feats}
    atom2col = {i: i for i in range(nin)} | {f["lift_atom"]: fcol[f["name"]] for f in feats}
    name_of_col = {fcol[f["name"]]: f["name"] for f in feats}

    def mask_of(txt):
        m = 0
        for t in txt.split(" ^ "):
            t = t.strip()
            for u in (forms[t] if t in forms else ([t] if t and t != "0" else [])):
                m ^= 1 << col[u]
        return m

    def conv(m):                                       # lift-atom mask -> IR-column mask (unknown atoms dropped)
        out = 0
        for i in range(m.bit_length()):
            if (m >> i) & 1 and i in atom2col:
                out ^= 1 << atom2col[i]
        return out

    A = {f["name"]: (mask_of(f["inputs"][0]), mask_of(f["inputs"][1])) for f in feats}
    rowmask = [sum(1 << j for j in r["terms"]) for r in ir["readout"]["rows"]]
    named_ref, _ = LL.parse(ref_path)
    LL.lift(ref_path, old_words=True, record=True)
    events = LL.lift.events
    ref_words = [q for w in LL.word_regs(named_ref) for q in w]

    L, cont = [], {}
    sel = [f"q{i}" for i in range(NSEL)]
    for i, q in enumerate(sel):
        cont[q] = 1 << (1 + i)
    nq = NSEL
    out_wire, hdr = [], [f"APPEND_TO_REGISTER {x} r0" for x in sel] + ['REGISTER r0 "selection"']
    j = 1 + NSEL
    for wi, w in enumerate(widths):
        ws = [f"q{nq + b}" for b in range(w)]
        nq += w
        hdr += [f"APPEND_TO_REGISTER {x} r{wi + 1}" for x in ws] + [f'REGISTER r{wi + 1} "word_{wi}"']
        for x in ws:
            cont[x] = 1 << j
            j += 1
        out_wire += ws
    wmap = dict(zip(ref_words, out_wire))
    free, peak = [], nq
    step = [0]

    def alloc():
        nonlocal nq, peak
        if free:
            w = free.pop()
            cont[w] = 0
            return w
        w = f"q{nq}"
        nq += 1
        peak = max(peak, nq)
        cont[w] = 0
        return w

    def op(s_):
        t = s_.split()
        if t[0] == "X":
            cont[t[1]] ^= 1
        elif t[0] == "CX":
            cont[t[2]] ^= cont[t[1]]
        L.append(s_)

    def pair_of(m):
        v = 0
        for i in range(m.bit_length()):
            if (m >> i) & 1:
                v ^= pairs[i]
        return v

    def solve(target, exclude):
        const = target & 1
        target &= ~1
        if not target:
            return [], const
        basis = []
        for w, m in cont.items():
            if w in exclude or not m:
                continue
            v, s_, cb = m & ~1, {w}, m & 1
            for pb, bv, bs, bc in basis:
                if v & pb:
                    v ^= bv
                    s_ ^= bs
                    cb ^= bc
            if v:
                basis.append((v & -v, v, s_, cb))
        v, s_, cb = target, set(), 0
        for pb, bv, bs, bc in basis:
            if v & pb:
                v ^= bv
                s_ ^= bs
                cb ^= bc
        if not v:
            return sorted(s_), const ^ cb
        if pairs is not None:                          # on the verifier's two domains
            FULL = pairs[0]
            tb = []
            for w, m in cont.items():
                if w in exclude or not m:
                    continue
                vv, ss = pair_of(m), {w}
                for pb, bv, bs in tb:
                    if vv & pb:
                        vv ^= bv
                        ss ^= bs
                if vv:
                    tb.append((vv & -vv, vv, ss))
            for tgt, c0 in ((pair_of(target), 0), (pair_of(target) ^ FULL, 1)):
                vv, ss = tgt, set()
                for pb, bv, bs in tb:
                    if vv & pb:
                        vv ^= bv
                        ss ^= bs
                if not vv:
                    return sorted(ss), c0 ^ const
        gone = 0
        singles = {m for m in cont.values() if m and not (m & (m - 1))}
        for i in range(nin, target.bit_length()):
            if (target >> i) & 1 and (1 << i) not in singles:
                gone |= 1 << i
        raise Unsolvable("form not an XOR of live wires", gone, step[0])

    def build(target, exclude, avoid=()):
        ws, const = solve(target, exclude)
        if len(ws) == 1 and not const and ws[0] not in avoid:
            return ws[0], []
        piv = [w for w in ws if w not in avoid]
        if not piv:
            p_ = alloc()
            ops = [f"CX {w} {p_}" for w in ws] + ([f"X {p_}"] if const else [])
            for s_ in ops:
                op(s_)
            return p_, ops + ["FREE " + p_]
        p_ = piv[0]
        ops = [f"CX {w} {p_}" for w in ws if w != p_] + ([f"X {p_}"] if const else [])
        for s_ in ops:
            op(s_)
        return p_, ops

    def undo(ops):
        for s_ in reversed(ops):                       # cleanup first, then release scratch wires
            if not s_.startswith("FREE "):
                op(s_)
        for s_ in ops:
            if s_.startswith("FREE "):
                w = s_.split()[1]
                assert cont[w] == 0, "scratch wire not clean"
                del cont[w]
                free.append(w)

    def and_op(a, b, target_wire, gate):
        tw = {target_wire} if target_wire else set()
        sa, _ = solve(a, tw)
        cb, ub = build(b, tw, avoid=set(sa))
        ca, ua = build(a, {cb} | tw)
        if ca == cb:
            raise Unsolvable("both AND inputs on one wire", 0, step[0])
        L.append(gate(ca, cb))
        undo(ua)
        undo(ub)

    def steer(targets):
        """Make each word wire hold its target mask, word by word."""
        for ow in out_wire:
            d = cont[ow] ^ targets[ow]
            if d:
                ws, const = solve(d, {ow})
                for w in ws:
                    op(f"CX {w} {ow}")
                if const:
                    op(f"X {ow}")

    wire_of, pending_erase = {}, []
    # when each feature must stay on its own wire: the last event whose word targets gain it, and keep
    last_need = {}
    prev_t = None
    for ei, (kind, a, w, snap) in enumerate(events):
        tg = {wmap[q]: conv(m) for q, m in snap.items()}
        if prev_t is not None:
            for ow in out_wire:
                d = tg[ow] ^ prev_t[ow]
                for i in range(nin, d.bit_length()):
                    if (d >> i) & 1 and i in name_of_col:
                        last_need[name_of_col[i]] = ei
        prev_t = tg
    for n, e in keep.items():
        last_need[n] = max(last_need.get(n, -1), e)
    fin = {ow: rowmask[r] for r, ow in enumerate(out_wire)}
    for ow in out_wire:                                # the final readout counts as one more event
        d = fin[ow] ^ (prev_t[ow] if prev_t else 0)
        for i in range(nin, d.bit_length()):
            if (d >> i) & 1 and i in name_of_col:
                last_need[name_of_col[i]] = len(events)

    def try_erasures(ei, force=False):
        for n in list(reversed(pending_erase)):        # newest first: an erasure may need older features
            if last_need.get(n, -1) >= ei and not force:
                continue
            w = wire_of[n]
            saved = (list(L), dict(cont), list(free))
            try:
                L.append(f"HMR {w} b0")
                cont[w] = 0
                and_op(A[n][0], A[n][1], None, lambda c1, c2: f"CZ {c1} {c2} if b0")
            except Unsolvable:
                L[:], free[:] = saved[0], saved[2]
                cont.clear()
                cont.update(saved[1])
                if force:
                    raise
                continue
            del cont[w]
            free.append(w)
            del wire_of[n]
            pending_erase.remove(n)

    feat_by_atom = {f["lift_atom"]: f for f in feats}
    for ei, (kind, a, w, snap) in enumerate(events):
        step[0] = ei
        steer({wmap[q]: conv(m) for q, m in snap.items()})
        if kind == "CCX":
            f = feat_by_atom.get(a)
            if f is None:
                continue
            n = f["name"]
            if w in wmap:                              # the original wrote it straight into a word wire
                t = wmap[w]
                if n in keep:                          # shown to be needed later: own wire, copied into the word
                    c = alloc()
                    and_op(A[n][0], A[n][1], c, lambda c1, c2, c=c: f"CCX {c1} {c2} {c}")
                    cont[c] = 1 << fcol[n]
                    op(f"CX {c} {t}")
                    wire_of[n] = c
                    pending_erase.append(n)
                else:
                    and_op(A[n][0], A[n][1], t, lambda c1, c2, t=t: f"CCX {c1} {c2} {t}")
                    cont[t] ^= 1 << fcol[n]
            else:
                c = alloc()
                and_op(A[n][0], A[n][1], c, lambda c1, c2, c=c: f"CCX {c1} {c2} {c}")
                cont[c] = 1 << fcol[n]
                wire_of[n] = c
                pending_erase.append(n)
        try_erasures(ei)
    step[0] = len(events)
    steer(fin)
    try_erasures(len(events) + 1, force=True)
    final_ok = all(cont[ow] == rowmask[r] for r, ow in enumerate(out_wire))
    stats = dict(qubits=peak, toffolis=sum(1 for x in L if x.startswith("CCX")),
                 cnots=sum(1 for x in L if x.startswith("CX")), features=len(feats), symbolic_outputs_match=final_ok,
                 mode="scheduled")
    return "\n".join(hdr + L) + "\n", stats


def emit_scheduled_auto(ir, ref_path, pairs=None, max_rounds=200):
    """emit_scheduled, extending feature lifetimes when a form is short of erased features."""
    cols = ir["readout"]["columns"]
    fset = {f["name"] for f in ir["features"]}
    keep = {}
    for r in range(max_rounds):
        try:
            text, st = emit_scheduled(ir, ref_path, pairs, keep)
            st["kept_for_solvability"] = len(keep)
            st["rounds"] = r + 1
            return text, st
        except Unsolvable as e:
            names = [cols[i] for i in range(e.residual.bit_length()) if (e.residual >> i) & 1]
            if not names or any(n not in fset for n in names):
                raise
            grew = False
            for n in names:
                if keep.get(n, -1) < e.step:
                    keep[n] = e.step
                    grew = True
            if not grew:
                raise
    raise Unsolvable("too many rounds")


def chain_check(paths):
    """Simulate emitted loaders along the chain, forward then reverse; outputs vs words and clean wires."""
    N = LL.N
    prev, seq = None, []
    for p in paths:
        named, ops = LL.parse(p)
        words = [q for w in LL.word_regs(named) for q in w]
        init = dict(zip(words, prev)) if prev else {}
        val = LL.truth_sim(named["selection"], ops, init)
        dirty = [w for w, v in val.items() if v and w not in words and w not in named["selection"]]
        new = [val[q] for q in words]
        back = LL.truth_sim(named["selection"], ops, dict(zip(words, new)))
        rev_ok = [back[q] for q in words] == (prev or [0] * len(words))
        seq.append(dict(loader=Path(p).name, new=new, clean=not dirty, reverse_ok=rev_ok))
        prev = new
    return seq


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ir_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--reference", help="original kmx family dir: compare chain words loader by loader")
    a = ap.parse_args()
    src, out = Path(a.ir_dir), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    irs = sorted(src.glob("angle_k_*.ir.json"), key=lambda p: int(p.name.split("_")[2].split(".")[0]))
    paths, report = [], []
    prev = None
    for p in irs:
        ir = json.loads(p.read_text())
        nb = sum(ir["word_bits"])
        prev = prev or [0] * nb
        tt_f, new = ir_truth(ir, prev)
        tt_r, back = ir_truth(ir, new)
        pairs = [f | (r << LL.N) for f, r in zip(tt_f, tt_r)]
        prev = new
        try:
            text, st = emit_auto(ir, pairs=pairs)
        except Unsolvable as e:
            report.append(dict(loader=p.name, unsolvable=str(e)))
            continue
        dst = out / p.name.replace(".ir.json", ".kmx")
        dst.write_text(text)
        paths.append(dst)
        report.append(dict(loader=dst.name, **st))
    if a.check:
        mine = chain_check(paths)
        ref = chain_check(sorted(Path(a.reference).glob("angle_k_*.kmx"), key=lambda p: int(p.stem.split("_")[-1]))) if a.reference else None
        if len(paths) == len(irs):
            for i, r in enumerate(report):
                r.update(clean=mine[i]["clean"], reverse_ok=mine[i]["reverse_ok"])
                if ref:
                    r["words_equal_reference"] = mine[i]["new"] == ref[i]["new"]
        else:
            print("chain check skipped: not every loader emitted")
    ok = True
    for r in report:
        print(json.dumps(r))
        ok &= all(v for k, v in r.items() if isinstance(v, bool))
    (out / "emit_report.json").write_text(json.dumps(report, indent=1) + "\n")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
