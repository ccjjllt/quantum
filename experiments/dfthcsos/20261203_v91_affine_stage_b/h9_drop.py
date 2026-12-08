"""Kaggle CPU H9 surgery on vqcc.loader_ir/0.2 wired V91 slots.

Run with h8_loaders and this experiment on sys.path. No work at import time.
Integer bit a denotes real address a. Physical output bit q = 7*word+bit.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
from functools import reduce
from operator import xor
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261201_voodoo2_tools" / "h8_loaders"))
import loader_emit as LE
import kickmix as km
import numpy as np

from evidence import accept_candidate, _geometry, _program, _run

A = 1219
DOMAIN = (1 << A) - 1
LANES = [q for q in range(35) if q % 7 != 6]


def bits(x):
    while x:
        i = (x & -x).bit_length() - 1
        yield i
        x ^= 1 << i


def parity_sum(xs):
    return reduce(xor, xs, 0)


def planes(words, k):
    if k < 0:
        return [0] * 35
    return [int.from_bytes(np.packbits((words[:, 5*k+q//7] >> (q%7)) & 1,
                                       bitorder="little").tobytes(), "little")
            for q in range(35)]


def terms(expr):
    return {t.strip() for t in expr.split("^") if t.strip() not in ("", "0")}


def form(names):
    return " ^ ".join(sorted(names)) or "0"


def expand(ir, expr):
    named = {f["name"]: set(f["terms"]) for f in ir["linear_forms"]}
    return reduce(xor, (named.get(t, {t}) for t in terms(expr)), set())


def values(ir, prev):
    tt, out = LE.ir_truth(ir, prev)
    return dict(zip(ir["readout"]["columns"], (v & DOMAIN for v in tt), strict=True)), [v & DOMAIN for v in out]


def ev(tokens, tt):
    return parity_sum(tt[t] for t in tokens)


def ro_masks(ir):
    cs = ir["readout"]["columns"]
    return {c: sum((i in r["terms"]) << q for q,r in enumerate(ir["readout"]["rows"]))
            for i,c in enumerate(cs)}


class Basis:
    """Rows carry provenance. A canonical remainder is needed before packing syndromes."""
    def __init__(self):
        self.piv = {}
        self.order = ()

    def insert(self, value, tag):
        while value:
            h = value.bit_length() - 1
            if h not in self.piv:
                self.piv[h] = value, tag
                return
            row, ids = self.piv[h]
            value ^= row
            tag ^= ids

    def solve(self, value):
        tag = 0
        while value:
            pv = self.piv.get(value.bit_length() - 1)
            if pv is None:
                return None
            value ^= pv[0]
            tag ^= pv[1]
        return tag

    def remainder(self, value):
        for h, row in self.order:
            if value >> h & 1:
                value ^= row
        return value


def dictionary(columns, tables, mask):
    B = Basis()
    for i,c in enumerate(columns):
        B.insert(tables[c] & mask, 1 << i)
    B.order = sorted(((h,p[0]) for h,p in B.piv.items()), reverse=True)
    return B


def drop_features(ir, dropped):
    old = ir["readout"]["columns"]
    feats = ir["features"] = [f for f in ir["features"] if f["name"] not in dropped]
    new = [c for c in old if c not in dropped]
    idx = {c:i for i,c in enumerate(new)}
    for row in ir["readout"]["rows"]:
        row["terms"] = sorted(idx[old[j]] for j in row["terms"] if old[j] in idx)
    ir["readout"]["columns"] = new
    for f in feats:
        if f["kind"] == "cache":
            f["erased_after"] = len(feats)-1
    ir["carriers"] = []  # independent named caches; explicit cache lifetimes above
    return ir


def slot_structure(ir, old):
    tt, _ = values(ir, old)
    fs = ir["features"]
    high = ["1", *[f"x{i}" for i in range(4,11)], *[f["name"] for f in fs[:68]]]
    if [f["role"] for f in fs[:82]] != ["high cache"]*68 + ["low cache"]*6 + ["mixed cache"]*8:
        raise ValueError("expected the V91 wired H8 layout")
    names = [f["name"] for f in fs[74:82]]
    low, high_forms, locations = [], [], []
    for i,f in enumerate(fs[74:82]):
        forms = [expand(ir,s) for s in f["inputs"]]
        hi = [j for j,ts in enumerate(forms) if ts <= set(high)]
        if len(hi) != 1:
            raise ValueError("mixed cache lacks a unique high operand")
        j = hi[0]
        low.append(forms[1-j])
        high_forms.append(forms[j])
        locations.append(j)
    htables = {c:sum((tt[c] >> (16*b) & 1) << b for b in range(76)) for c in high}
    H = dictionary(high, htables, (1<<76)-1)
    if len(H.piv) != 76:
        raise ValueError("high basis does not span the 76 complete banks")
    specials, codes = [], []
    for s in (0,4):
        lv = ev(low[s], tt)
        l = (lv & -lv).bit_length()-1
        if l not in range(3,16) or any(ev(low[j], tt) != lv for j in range(s,s+4)):
            raise ValueError("expected one common low indicator outside the partial bank")
        if lv != sum(1<<a for a in range(l,A,16)):
            raise ValueError("low form is not a real-address indicator")
        specials.append(l)
        g = [ev(x, htables) for x in high_forms[s:s+4]]
        codes.append([sum((v >> b & 1) << i for i,v in enumerate(g)) for b in range(76)])
    if specials[0] == specials[1]:
        raise ValueError("special lows coincide")
    return high, H, names, low, locations, specials, codes


def set_codes(ir, structure, codes):
    high, H, _, _, locations, _, _ = structure
    for i,f in enumerate(ir["features"][74:82]):
        target = sum(((z >> (i%4)) & 1) << b for b,z in enumerate(codes[i//4]))
        f["inputs"][locations[i]] = form(high[j] for j in bits(H.solve(target)))


def pick_codes(ir, old, want, care, structure, rng, trial):
    # Solve each bank nibble exactly for the frozen decoder after deletion;
    # ties and partial releases give different starts for joint coefficient repair.
    home = structure[-1]
    if trial == 0:
        return home
    scores = [[[0]*16 for _ in range(76)] for _ in range(2)]
    for z in range(16):
        set_codes(ir, structure, [[z]*76, [z]*76])
        _, out = values(ir, old)
        errs = [(v ^ w) & c for v,w,c in zip(out,want,care)]
        for s,l in enumerate(structure[-2]):
            for b in range(76):
                a = 16*b+l
                scores[s][b][z] = sum((err >> a) & 1 for err in errs)
    result = []
    for s,row in enumerate(scores):
        codes = []
        for b,loss in enumerate(row):
            z0 = home[s][b]
            best = min(loss)
            if trial%4 == 1:
                choices = [i for i,v in enumerate(loss) if v == best]
                z = z0 if z0 in choices else rng.choice(choices)
            elif rng.random() < min(.5, .04*(1+trial//4)):
                z = rng.choice([i for i,v in enumerate(loss) if v <= best+1])
            else:
                z = z0
            codes.append(z)
        result.append(codes)
    return result


def _preserves_parity(mask):
    return all(not (((mask >> (7*w+5)) ^ (mask >> (7*w+6))) & 1) for w in range(5))


def _paired_pivot(ir, structure, rng, trial, removed_mask, product, column, side):
    gains = ro_masks(ir)
    names = [f["name"] for f in ir["features"][82:] if f["kind"] == "product"
             and gains[f["name"]] and _preserves_parity(gains[f["name"]])]
    if product is not None:
        if product not in names:
            raise ValueError(f"paired product {product} must survive and preserve control parity")
        name = product
    else:
        if not names:
            return None
        # Alternate between output masks overlapping the removed feature and
        # an unrestricted surviving product. rng fixes all choices for replay.
        overlap = [n for n in names if gains[n] & removed_mask]
        name = rng.choice(overlap if overlap and trial % 2 else names)
    specials = structure[-2]
    if column is not None and column not in specials:
        raise ValueError(f"paired column {column} is outside the two special lows {specials}")
    block = specials.index(column) if column is not None else rng.randrange(2)
    return name, block, side if side is not None else rng.randrange(2)


def _paired_delta(ir, structure, pivot, code):
    name, block, side = pivot
    labels, lows = structure[2:4]
    wedge = [lows[4*block], *[{c} for c in labels[4*block:4*block+4]]]
    delta = reduce(xor, (wedge[i] for i in bits(code)), set())
    feature = next(f for f in ir["features"][82:] if f["name"] == name)
    feature["inputs"][side] = form(expand(ir, feature["inputs"][side]) ^ delta)


def select_regime(ir, old, structure, trial, rng, active_fraction, forced=None):
    # Hold the other operand fixed: every permitted factor edit is exactly linear.
    tt, _ = values(ir, old)
    labels = structure[2]
    low = structure[3]
    high = structure[0]
    wedges = [low[0], *[{c} for c in labels[:4]], low[4], *[{c} for c in labels[4:]]]
    regular = [l for l in range(1,16) if l not in structure[-2]]
    mutations = []
    gains = ro_masks(ir)
    for f in ir["features"][82:]:
        name = f["name"]
        pivot = forced is not None and name == forced[0]
        if not gains[name] or not _preserves_parity(gains[name]):
            continue
        if not pivot and (not active_fraction or rng.random() > active_fraction):
            continue
        sides = [expand(ir,s) for s in f["inputs"]]
        v = [ev(ts, tt) for ts in sides]
        # An opposite factor with constant regular low profile makes high edits
        # especially attractive on a single or a terminal. Always allow them here.
        pure = [all(((w>>l)^w)&1 == 0 for l in regular) for w in v]
        if pivot:
            # The first operand edit has already been applied. The derivative
            # below uses its new value and thus includes delta_x * delta_y.
            side = 1 - forced[2]
        elif pure.count(True) == 1 and trial%3 != 2:
            side = 1-pure.index(True)
        else:
            side = rng.randrange(2)
        other = v[1-side]
        allowed = wedges + ([{c} for c in high] if pure[1-side] else [])
        for delta in allowed:
            change = ev(delta,tt) & other
            if change:
                mutations.append((f,side,delta,change))
    return mutations


def repair(ir, old, want, care, structure, rng, trial, fraction, forced=None):
    tt, out = values(ir, old)
    gains = ro_masks(ir)
    # Preserve each old-word bit5 XOR bit6 in every word on dead rows as well.
    # These equalities protect the input controls and the incumbent invertible
    # old-word readout matrix. Exact reverse truth is independently checked below.
    for w in range(5):
        i = 7*w+5
        if (out[i]^want[i]) != (out[i+1]^want[i+1]):
            return False
    moves = select_regime(ir,old,structure,trial,rng,fraction,forced) if fraction or forced else []
    touched = {m[0]["name"] for m in moves}
    safe = [c for c in tt if not c.startswith("o") and c not in touched]
    bases = {m:dictionary(safe,tt,m) for m in set(care)}
    lanes = [(q,care[q],bases[care[q]]) for q in LANES]

    def syndrome(v, weight):
        parts = {}
        word = 0
        for i,(q,m,B) in enumerate(lanes):
            if weight >> q & 1:
                if m not in parts:
                    parts[m] = B.remainder(v & m)
                word |= parts[m] << (i*A)
        return word

    rhs = sum(B.remainder((out[q]^want[q]) & m) << (i*A)
              for i,(q,m,B) in enumerate(lanes))
    possible = Basis()
    for j,(f,_,_,v) in enumerate(moves):
        mask = gains[f["name"]]
        possible.insert(syndrome(v,mask),1<<j)
    pick = possible.solve(rhs)
    if pick is None:
        return False
    for j in bits(pick):
        f,side,delta,_ = moves[j]
        f["inputs"][side] = form(expand(ir,f["inputs"][side]) ^ delta)
    # All surviving features, including ones just edited, are eligible in the
    # final CARE-masked readout fit. Keep the incumbent old-word action.
    tt,out = values(ir,old)
    safe = [c for c in tt if not c.startswith("o")]
    basis = {m:dictionary(safe,tt,m) for m in set(care)}
    rows = ir["readout"]["rows"]
    cols = {c:i for i,c in enumerate(ir["readout"]["columns"])}
    for q in LANES:
        fit = basis[care[q]].solve((out[q]^want[q]) & care[q])
        if fit is None:
            raise AssertionError("lost exact repair during materialization")
        correction = {cols[safe[i]] for i in bits(fit)}
        for t in ([q,q+1] if q%7==5 else [q]):
            rows[t]["terms"] = sorted(set(rows[t]["terms"]) ^ correction)
    return True


def _try_emitter(build, incoming, new, addresses):
    try:
        kmx, stats = build()
        if stats["qubits"] > 128:
            return None
        # Check the emitted gates on both domains, including each HMR phase.
        program = _program(km.Circuit(kmx))
        if _run(program, incoming, addresses, DOMAIN) != tuple(new):
            return None
        if _run(program, new, addresses, DOMAIN) != tuple(incoming):
            return None
        return kmx, new
    except (LE.Unsolvable, ValueError, AssertionError):
        pass
    return None


def emit(ir, incoming, required=None, reference=None):
    tt,new = LE.ir_truth(ir,incoming)
    rev,back = LE.ir_truth(ir,new)
    new = [w & DOMAIN for w in new]
    if any((a^b)&DOMAIN for a,b in zip(back,incoming)):
        return None
    if required is not None and new != list(required):
        return None
    pairs = [(a & DOMAIN) | ((b & DOMAIN)<<LE.LL.N) for a,b in zip(tt,rev)]
    addresses = tuple(w & DOMAIN for w in tt[1:12])
    result = _try_emitter(lambda: LE.emit_auto(ir, max_rounds=8, pairs=pairs),
                          incoming, new, addresses)
    if result is not None or reference is None:
        return result
    # The scheduled emitter uses lift_atom identifiers from the original
    # circuit. KMB source families are converted only for its text parser.
    reference = Path(reference)
    with TemporaryDirectory(prefix="h9-emit-") as tmp:
        if reference.suffix == ".kmb":
            original = km.Circuit.from_file(str(reference), format="kmb")
            reference = Path(tmp) / "source.kmx"
            reference.write_text(str(original), encoding="utf8")
        return _try_emitter(lambda: LE.emit_scheduled_auto(ir, reference, pairs=pairs, max_rounds=8),
                            incoming, new, addresses)


def refit_neighbor(ir, incoming, target, reference=None):
    # Keep all existing feature inputs and the old-word matrix. Fit the SAME
    # readout coefficients on both domains to restore the whole next batch.
    fwd, of = values(ir,incoming)
    rev, ob = values(ir,target)
    cols = ir["readout"]["columns"]
    fixed = [c for c in cols if not c.startswith("o")]
    pair = {c:fwd[c] | rev[c]<<A for c in fixed}
    B = dictionary(fixed,pair,(1<<(2*A))-1)
    for q,r in enumerate(ir["readout"]["rows"]):
        rhs = (target[q]^of[q]) | (incoming[q]^ob[q])<<A
        tag = B.solve(rhs)
        if tag is None:
            return None
        r["terms"] = sorted(set(r["terms"]) ^ {cols.index(fixed[i]) for i in bits(tag)})
    result = emit(ir,incoming,target,reference)
    return result[0] if result is not None else None


def search(family, ir_dir, mask_path, k, drops, out_dir, *, trials=36,
           seconds=1800, seed=0, paired_branches=4, paired_product=None,
           paired_column=None, paired_side=None):
    """Return integrated evidence on success, or None when the neighborhood is exhausted."""
    if not 0 <= paired_branches <= 32 or paired_side not in (None, 0, 1):
        raise ValueError("paired_branches must be in 0..32 and paired_side in {0,1}")
    if trials < 1 or seconds <= 0:
        raise ValueError("trials and seconds must be positive")
    family, ir_dir = Path(family), Path(ir_dir)
    read = lambda i: json.loads((ir_dir/f"angle_k_{i}.ir.json").read_text())
    with np.load(family/"submission.npz",allow_pickle=False) as f:
        words = f["angle_words"]
        geometric,_ = _geometry(words,f["tree_edges"])
    if not (0 <= k < 15) or words.shape != (A,75):
        raise ValueError("requires a V91 transition with 1,219 addresses")
    supplied = np.load(mask_path,allow_pickle=False)
    if supplied.shape != words.shape or supplied.dtype != np.bool_:
        raise ValueError("incompatible dead mask")
    dead = geometric & supplied
    care = [DOMAIN ^ sum(1<<int(a) for a in np.flatnonzero(dead[:,5*k+q//7])) for q in range(35)]
    original = read(k)
    old,want = planes(words,k-1),planes(words,k)
    if values(original,old)[1] != want:
        raise ValueError("IR/NPZ forward words mismatch")
    struct = slot_structure(original,old)
    names = {f["name"] for f in original["features"] if f["kind"]=="product"}
    if not drops or not set(drops) <= names:
        raise ValueError(f"invalid dropped product name(s): {drops}")
    if any(expand(original,s)&names for f in original["features"] for s in f["inputs"]):
        raise ValueError("this surgery requires product-free controls")
    original_gains = ro_masks(original)
    removed_mask = 0
    for name in drops:
        removed_mask |= original_gains[name]

    def reference(i):
        text = family / f"angle_k_{i}.kmx"
        return text if text.is_file() else family / f"angle_k_{i}.kmb"

    rng = random.Random(seed)
    deadline = time.monotonic() + seconds
    # Check the wall clock before every coefficient solve. A solve or an
    # integrated certification already in progress is allowed to finish.
    for trial in range(trials):
        if time.monotonic() >= deadline:
            break
        base = drop_features(copy.deepcopy(original),set(drops))
        start = 0 if trial < 2 else trial-1
        codes = pick_codes(base,old,want,care,struct,rng,start)
        set_codes(base,struct,codes)
        fraction = (0, .50, .80, 1., .35, .65)[trial%6]
        pivot = None
        branches = [0]
        if paired_branches:
            pivot = _paired_pivot(base, struct, rng, trial, removed_mask,
                                  paired_product, paired_column, paired_side)
            if pivot is not None:
                branches += rng.sample(range(1,32), paired_branches-1)
                # Keep the old readout-only baseline reachable at trial zero.
                if trial == 0:
                    branches.insert(0, None)
        regime_seed = rng.getrandbits(63)
        config = None if pivot is None else (pivot[0], struct[-2][pivot[1]], pivot[2])
        print(f"H9 trial={trial} pivot={config} assignments={branches} "
              f"regime_seed={regime_seed}", flush=True)
        for code in branches:
            if time.monotonic() >= deadline:
                break
            ir = copy.deepcopy(base)
            forced = pivot if code is not None else None
            if forced is not None:
                _paired_delta(ir, struct, forced, code)
            active = 1.0 if forced is not None and not fraction else fraction
            ok = repair(ir,old,want,care,struct,random.Random(regime_seed),
                        trial,active,forced)
            if not ok:
                continue
            tag = None if forced is None else (forced[0],struct[-2][forced[1]],forced[2],code)
            print(f"H9 trial={trial} seed={regime_seed} paired={tag} exact IR repair", flush=True)
            result = emit(ir,old,reference=reference(k))
            if result is None:
                continue
            text,actual = result
            if any((v^t)&m for v,t,m in zip(actual,want,care)):
                raise AssertionError("live readout mismatch")
            try:
                return accept_candidate(family,k,text,mask_path,out_dir)
            except ValueError as err:
                print(f"trial {trial} family check: {err}",flush=True)
            if k < 14 and actual != want:
                neighbor = refit_neighbor(read(k+1),actual,planes(words,k+1),reference(k+1))
                if neighbor is not None:
                    try:
                        return accept_candidate(family,k,text,mask_path,out_dir,companions={k+1:neighbor})
                    except ValueError as err:
                        print(f"trial {trial} companion check: {err}",flush=True)
    return None


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("family","ir_dir","dead_mask","out_dir"):
        p.add_argument(key)
    p.add_argument("k",type=int)
    p.add_argument("drops",nargs="+")
    p.add_argument("--trials",type=int,default=36)
    p.add_argument("--seconds",type=float,default=1800)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--paired-branches",type=int,default=4,metavar="0..32",
                   help="five-bit operand assignments per pivot, 0 disables, 32 covers all")
    p.add_argument("--paired-product",help="pin the surviving IR product name")
    p.add_argument("--paired-column",type=int,help="pin the actual special low address")
    p.add_argument("--paired-side",type=int,choices=(0,1),help="pin the operand to enumerate")
    a = p.parse_args()
    result = search(a.family,a.ir_dir,a.dead_mask,a.k,a.drops,a.out_dir,
                    trials=a.trials,seconds=a.seconds,seed=a.seed,paired_branches=a.paired_branches,
                    paired_product=a.paired_product,paired_column=a.paired_column,paired_side=a.paired_side)
    print(json.dumps(result) if result else "No candidate in this search budget.",flush=True)
