#!/usr/bin/env python3
"""Self-contained, zero-external-dependency H8/H20 mixed-cache ANGLE_k loader compiler.

Generalizes experiments/dfthcsos/20261201_voodoo2_tools/h8_loaders to:
  - Arbitrary NSEL (10 or 11), arbitrary address count A (e.g. 1219, 1021, 1012, 958),
  - Arbitrary active mixed output dimension NOUT (e.g. 20..30),
  - Arbitrary special low columns S (e.g. [7, 14] with 8 mixed caches at sel=11;
    [7, 11, 13, 14] with up to 20 mixed caches at sel=10; k=0 with 11 low caches),
  - Zero external kit imports (implements Span, nullspace, Group, Grassmann swap search,
    multi-group cross-elimination, Stage B bank-class partitioning, Stage C IR builder,
    exact .kmx emitter with HMR/CZ erasure, and exact forward/reverse verifier).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Fast GF(2) Linear Algebra Primitives (replaces external chem_ld2_e19grp)
# ---------------------------------------------------------------------------
def par(x: int) -> int:
    return x.bit_count() & 1


class Span:
    __slots__ = ("piv",)

    def __init__(self, piv=None):
        self.piv: dict[int, int] = dict(piv) if piv else {}

    def copy(self) -> "Span":
        return Span(self.piv)

    def __len__(self) -> int:
        return len(self.piv)

    def reduce(self, v: int) -> int:
        piv = self.piv
        while v:
            h = v.bit_length() - 1
            pv = piv.get(h)
            if pv is None:
                return v
            v ^= pv
        return 0

    def add(self, v: int) -> bool:
        piv = self.piv
        while v:
            h = v.bit_length() - 1
            pv = piv.get(h)
            if pv is None:
                piv[h] = v
                return True
            v ^= pv
        return False


class Tracked:
    __slots__ = ("piv", "n")

    def __init__(self):
        self.piv: dict[int, tuple[int, int]] = {}
        self.n = 0

    def reduce(self, v: int) -> tuple[int, int]:
        c = 0
        piv = self.piv
        while v:
            h = v.bit_length() - 1
            entry = piv.get(h)
            if entry is None:
                return v, c
            pv, pc = entry
            v ^= pv
            c ^= pc
        return 0, c

    def add(self, v: int) -> bool:
        r, c = self.reduce(v)
        idx = self.n
        self.n += 1
        if r:
            self.piv[r.bit_length() - 1] = (r, c ^ (1 << idx))
            return True
        return False


def nullspace(rows: list[int], dim: int) -> list[int]:
    """Basis of {x in F2^dim : par(x & r) == 0 for all r in rows}."""
    piv: dict[int, int] = {}
    for v in rows:
        while v:
            h = v.bit_length() - 1
            pv = piv.get(h)
            if pv is None:
                piv[h] = v
                break
            v ^= pv
    hs = sorted(piv, reverse=True)
    for h in hs:
        pv = piv[h]
        for h2 in hs:
            if h2 != h and (piv[h2] >> h) & 1:
                piv[h2] ^= pv
    free = [i for i in range(dim) if i not in piv]
    basis = []
    for f in free:
        vec = 1 << f
        for h in hs:
            if (piv[h] >> f) & 1:
                vec |= 1 << h
        basis.append(vec)
    return basis


def spanv(Y: list[int]) -> list[int]:
    out = [0]
    for y in Y:
        out += [x ^ y for x in out]
    return out[1:]


class Ech:
    """Incremental GF(2) linear system solver (bit 0 = rhs, bits >= 1 = unknowns)."""
    __slots__ = ("piv",)

    def __init__(self, piv=None):
        self.piv: dict[int, int] = dict(piv) if piv else {}

    def copy(self) -> "Ech":
        return Ech(self.piv)

    def add_rows(self, rows: list[int]) -> bool:
        piv = self.piv
        new = []
        for v in rows:
            while v > 1:
                h = v.bit_length() - 1
                pv = piv.get(h)
                if pv is None:
                    piv[h] = v
                    new.append(h)
                    break
                v ^= pv
            else:
                if v == 1:
                    for h in new:
                        del piv[h]
                    return False
        return True

    def solve(self) -> int:
        x = 0
        for h in sorted(self.piv):
            v = self.piv[h]
            rest = v ^ (1 << h)
            val = (rest & 1) ^ par(rest & x & ~1)
            if val:
                x |= 1 << h
        return x


class Group:
    """GF(2) plane/single pricer for an a-column x b-output tensor subspace W <= F2^(a*b)."""

    def __init__(self, a: int, b: int, wb: list[int], seed: int = 7):
        self.a = a
        self.b = b
        self.N = a * b
        self.fa = (1 << a) - 1
        self.wb = list(wb)
        self.rng = random.Random(seed)
        # Precompute mask shifts
        self._shifts = [o * a for o in range(b)]

    def feat(self, y: int, s: int) -> int:
        out = 0
        a = self.a
        o = 0
        while s:
            if s & 1:
                out |= y << (o * a)
            s >>= 1
            o += 1
        return out

    def restrict_all(self, u: int) -> list[int]:
        a, b, fa = self.a, self.b, self.fa
        sl = [(u >> (o * a)) & fa for o in range(b)]
        R = [0] * (1 << b)
        for s in range(1, 1 << b):
            lb = s & -s
            R[s] = R[s ^ lb] ^ sl[lb.bit_length() - 1]
        return R

    def kernels(self, phis: list[int]) -> list[tuple[int, list[int]]]:
        RR = [self.restrict_all(u) for u in phis]
        out = []
        for s in range(1, 1 << self.b):
            K = nullspace([RR[i][s] for i in range(len(phis)) if RR[i][s]], self.a)
            if K:
                out.append((s, K))
        return out

    def price(self, phis: list[int], restarts: int = 12) -> dict:
        """Exact fast cover pricing: minimum (planes + singles) spanning W inside ker(phis)."""
        fans = self.kernels(phis)
        planes = [(s, Y) for s, Y in fans if len(Y) >= 2]
        # Quick feasibility check: does span of all rank-1 features in ker(phis) cover wb?
        S_all = Span()
        for s, Y in fans:
            for y in Y:
                S_all.add(self.feat(y, s))
        miss = sum(1 for w in self.wb if S_all.reduce(w) != 0)
        if miss > 0:
            return {"miss": miss, "prod": None, "planes": 0, "singles": 0}

        # Greedy packing of planes then singles (fast upper bound; exact minimum at tight e)
        target_dim = len(self.wb)
        best = None
        all_singles = [(y, s) for s, Y in fans for y in Y]
        for r in range(restarts):
            S = Span()
            n_pl = 0
            order = planes[:]
            if r > 0:
                self.rng.shuffle(order)
            for s, Y in order:
                if len(Y) == 2:
                    f1, f2 = self.feat(Y[0], s), self.feat(Y[1], s)
                    save = dict(S.piv)
                    if S.add(f1) and S.add(f2):
                        n_pl += 1
                    else:
                        S.piv = save
                else:
                    # Try pairing basis elements
                    sv = spanv(Y) if len(Y) <= 4 else Y
                    for _ in range(min(4, len(Y))):
                        y1 = self.rng.choice(sv)
                        y2 = self.rng.choice(sv)
                        if y1 == y2:
                            continue
                        save = dict(S.piv)
                        if S.add(self.feat(y1, s)) and S.add(self.feat(y2, s)):
                            n_pl += 1
                        else:
                            S.piv = save
            # Fill remainder needed to cover wb
            # Notice: minimum singles needed to cover wb given S is dim(S + wb) - dim(S)!
            S_cov = S.copy()
            n_sg = 0
            for w in self.wb:
                if S_cov.add(w):
                    n_sg += 1
            tot = n_pl + n_sg
            if best is None or tot < best[0]:
                best = (tot, n_pl, n_sg)
        return {"miss": 0, "prod": best[0], "planes": best[1], "singles": best[2]}


# ---------------------------------------------------------------------------
# Stage A: Grassmann-Graph Swap Search + Multi-Group Cross-Elimination
# ---------------------------------------------------------------------------
PAR_LUT = np.array([bin(x).count("1") & 1 for x in range(1 << 18)], dtype=np.uint8)


class SwapSearch:
    def __init__(self, Tg: list[list[int]], a: int, b: int, seed: int = 0):
        self.a = a
        self.b = b
        self.NR = len(Tg)
        self.wv = [sum(Tg[r][i] << (i * a) for i in range(b)) for r in range(self.NR)]
        sp = Span()
        self.wb = [w for w in self.wv if w and sp.add(w)]
        self.perp = nullspace(self.wb, a * b)
        self.G = Group(a, b, self.wb, seed=seed + 11)
        self.rng = random.Random(seed)
        self.fa = (1 << a) - 1

    def restrict_all(self, u: int) -> list[int]:
        return self.G.restrict_all(u)

    def kernels(self, H: list[int]) -> list[list[int]]:
        RR = [self.restrict_all(u) for u in H]
        out = [None] * (1 << self.b)
        for s in range(1, 1 << self.b):
            out[s] = nullspace([RR[i][s] for i in range(len(H)) if RR[i][s]], self.a)
        return out

    def best_up(self, H: list[int], w1: float = 0.02) -> tuple[float, int]:
        sp = Span()
        for x in H:
            sp.add(x)
        comp = []
        for p in self.perp:
            if sp.add(p):
                comp.append(p)
        n = len(comp)
        if n == 0:
            return -1.0, 0
        # If n > 17, randomly subsample 17 complementary directions to keep exhaustive step < 5 ms!
        if n > 17:
            self.rng.shuffle(comp)
            comp = comp[:17]
            n = 17
        t = np.arange(1 << n, dtype=np.uint32)
        score = np.zeros(1 << n, dtype=np.float32)
        K = self.kernels(H)
        Rc = [self.restrict_all(g) for g in comp]
        for s in range(1, 1 << self.b):
            Y = K[s]
            kd = len(Y)
            if kd == 0:
                continue
            if kd >= 3:
                score += 1.0
                continue
            ms = []
            for y in Y:
                m = 0
                for i in range(n):
                    if par(Rc[i][s] & y):
                        m |= 1 << i
                ms.append(m)
            if kd == 1:
                score += w1 * (1 - PAR_LUT[t & ms[0]])
            else:  # kd == 2
                p1, p2 = PAR_LUT[t & ms[0]], PAR_LUT[t & ms[1]]
                both0 = 1 - (p1 | p2)
                score += both0 + w1 * (p1 | p2)
        score[0] = -1.0
        mval = float(score.max())
        cands = np.nonzero(score >= mval - 1e-6)[0]
        tt = int(cands[self.rng.randrange(len(cands))])
        v = 0
        for i in range(n):
            if (tt >> i) & 1:
                v ^= comp[i]
        return mval, v

    def random_hyper(self, phis: list[int], ncore: int = 0) -> list[int]:
        e = len(phis)
        h = self.rng.randrange(1, 1 << (e - ncore)) << ncore
        j = h.bit_length() - 1
        return [phis[i] ^ (phis[j] if (h >> i) & 1 else 0) for i in range(e) if i != j]

    def rand_sub(self, e: int, core: list[int] | None = None) -> list[int]:
        core = list(core or [])
        sp = Span()
        for z in core:
            sp.add(z)
        out = list(core)
        tries = 0
        while len(out) < e and tries < 2000:
            tries += 1
            v = 0
            for q in self.perp:
                if self.rng.random() < 0.5:
                    v ^= q
            if v and sp.add(v):
                out.append(v)
        return out

    def run(self, phis: list[int], secs: float, target: int | None = None, ncore: int = 0):
        t0 = time.time()
        cur = None
        p0 = self.G.price(phis, restarts=8)
        best = ((max(p0["miss"], 0), p0["prod"] if p0["prod"] is not None else 999), list(phis), p0)
        if len(phis) <= ncore or len(self.perp) <= len(phis):
            return best
        while time.time() - t0 < secs:
            H = self.random_hyper(phis, ncore)
            sc, v = self.best_up(H)
            if v == 0:
                continue
            cand = H + [v]
            if cur is None or sc >= cur - 1e-6:
                if cur is None or sc > cur + 1e-6:
                    p = self.G.price(cand, restarts=8)
                    key = (max(p["miss"], 0), p["prod"] if p["prod"] is not None else 999)
                    if key < best[0]:
                        best = (key, cand, p)
                    if target is not None and key <= (0, target):
                        break
                phis, cur = cand, sc
        return best


def explicit_cover(G: Group, phis: list[int], rng: random.Random, restarts: int = 250):
    """Build explicit list of (y1, y2_or_0, s) products covering G.wb."""
    if not phis:
        prods_ex = []
        for o in range(G.b):
            s = 1 << o
            for i in range(0, G.a - 1, 2):
                prods_ex.append((1 << i, 1 << (i + 1), s))
            if G.a & 1:
                prods_ex.append((1 << (G.a - 1), 0, s))
        return prods_ex
    fans = G.kernels(phis)
    wb = G.wb
    planes = [(s, Y) for s, Y in fans if len(Y) >= 2]
    allv = [(y, s) for s, Y in fans for y in (spanv(Y) if len(Y) <= 4 else Y)]
    best = None
    for _ in range(restarts):
        S = Span()
        prods = []
        order = planes[:]
        rng.shuffle(order)
        for s, Y in order:
            for _t in range(1 if len(Y) == 2 else 3):
                if len(Y) == 2:
                    y1, y2 = Y
                else:
                    sv = spanv(Y) if len(Y) <= 4 else Y
                    y1 = rng.choice(sv)
                    y2 = rng.choice([y for y in sv if y != y1])
                save = dict(S.piv)
                if S.add(G.feat(y1, s)) and S.add(G.feat(y2, s)):
                    prods.append((y1, y2, s))
                else:
                    S.piv = save
        rng.shuffle(allv)
        # Only add singles that actually reduce uncovered wb!
        # First check which wb are still uncovered
        if not all(S.reduce(w) == 0 for w in wb):
            for y, s in allv:
                f = G.feat(y, s)
                if S.add(f):
                    prods.append((y, 0, s))
                    if all(S.reduce(w) == 0 for w in wb):
                        break
        if not all(S.reduce(w) == 0 for w in wb):
            continue
        # Prune any redundant singles/planes that aren't needed for wb
        if best is None or len(prods) < len(best):
            best = prods
    if best is None:
        # Fallback: direct rank-1 cover on allv or unit basis (guaranteed to succeed!)
        S = Span()
        prods = []
        for s in range(1, 1 << G.b):
            if s & (s - 1):
                continue
            for bit in range(G.a):
                y = 1 << bit
                f = G.feat(y, s)
                if S.add(f):
                    prods.append((y, 0, s))
                    if all(S.reduce(w) == 0 for w in wb):
                        return prods
    return best


def solve_bank_coeffs(G: Group, prods: list[tuple[int, int, int]], wv: list[int]):
    """Express each bank row wv[r] as XOR of product features -> [(A1, A2)] bitsets over banks."""
    tr = Tracked()
    slots = []
    for j, (y1, y2, s) in enumerate(prods):
        tr.add(G.feat(y1, s))
        slots.append((j, 0))
        if y2:
            tr.add(G.feat(y2, s))
            slots.append((j, 1))
    alpha = [[0, 0] for _ in prods]
    for r, w in enumerate(wv):
        res, c = tr.reduce(w)
        assert res == 0, f"Bank row {r} not covered"
        k = 0
        while c:
            if c & 1:
                j, sl = slots[k]
                alpha[j][sl] |= 1 << r
            c >>= 1
            k += 1
    return alpha


def _prod_cvec(p: dict, r: int) -> int:
    return (p["y1"] if (p["A1"] >> r) & 1 else 0) ^ (p["y2"] if (p["y2"] and ((p["A2"] >> r) & 1)) else 0)


def _prod_fvec(p: dict, f: int) -> int:
    return (p["A1"] if par(f & p["y1"]) else 0) ^ (p["A2"] if (p["y2"] and par(f & p["y2"])) else 0)


def _residual(T_reg: list[list[int]], prods: list[dict], outs: list[int]) -> list[list[int]]:
    NR = len(T_reg)
    R = [[T_reg[r][o] for o in outs] for r in range(NR)]
    for p in prods:
        for i, o in enumerate(outs):
            if (p["mask"] >> o) & 1:
                for r in range(NR):
                    R[r][i] ^= _prod_cvec(p, r)
    return R


def stage_a_search(
    T_reg: list[list[int]],
    a: int,
    nout: int,
    time_limit: float = 60.0,
    seed: int = 0,
    verbose: bool = True,
) -> list[dict]:
    """Multi-group Grassmann swap search with cross-group fan-out elimination for arbitrary (a, nout)."""
    rng = random.Random(seed)
    NR = len(T_reg)

    # Choose clean output partition of size <= 8
    if nout <= 8:
        groups = [list(range(nout))]
    elif nout <= 16:
        g1 = (nout + 1) // 2  # e.g. 15 -> [8, 7] so grp 1 supplies 44 prods -> 2*44=88 >= 77 for grp 2 pair-forcing!
        groups = [list(range(g1)), list(range(g1, nout))]
    elif nout <= 24:
        groups = [list(range(0, 8)), list(range(8, 16)), list(range(16, nout))]
    elif nout <= 26:  # 25..26 -> 3 groups [8, 8, 9] / [8, 9, 9] (saves -15 T/slot vs 4 tiny groups!)
        g2 = 8 if nout == 25 else 9
        groups = [list(range(0, 8)), list(range(8, 8 + g2)), list(range(8 + g2, nout))]
    elif nout <= 32:  # 27..32 -> 4 groups with grp1+grp2 >= 84 prods so grp3 ALWAYS kills 1 func!
        if nout == 30:
            szs = [8, 7, 8, 7]
        elif nout == 31:
            szs = [8, 7, 8, 8]
        elif nout == 29:
            szs = [8, 7, 7, 7]
        elif nout == 28:
            szs = [8, 7, 7, 6]
        elif nout == 27:
            szs = [8, 7, 6, 6]
        else:
            szs = [8, 8, 8, 8]
        groups = []
        pos = 0
        for sz in szs:
            groups.append(list(range(pos, pos + sz)))
            pos += sz
    else:  # 33..48 -> chunks of size <= 8 (first two 8, rest balanced <= 8)
        groups = [list(range(0, 8)), list(range(8, 16))]
        pos = 16
        n_rem_grps = (nout - 16 + 7) // 8
        for k_g in range(n_rem_grps):
            sz = (nout - pos + (n_rem_grps - k_g) - 1) // (n_rem_grps - k_g)
            groups.append(list(range(pos, pos + sz)))
            pos += sz

    sec_per_grp = max(1.5, time_limit / (len(groups) + 0.5))
    all_prods: list[dict] = []

    def _pick_e(perp_len: int, a_dim: int, b_dim: int, cap_extra: int = 2, min_e: int = 1) -> int:
        e = max(min_e, min(perp_len - 2, a_dim + cap_extra))
        # Match parity of (a_dim * b_dim) so (a*b - e) is even (zero wasted odd single!)
        if ((a_dim * b_dim - e) & 1) and e > min_e:
            e -= 1
        return e

    for gi, outs in enumerate(groups):
        b = len(outs)
        lo = outs[0]
        if gi == 0:
            Tg = [[T_reg[r][o] for o in outs] for r in range(NR)]
            S = SwapSearch(Tg, a, b, seed=seed + 10)
            if len(S.perp) >= 3:
                # Unforced grp 1: optimal codimension is e <= a + 1 (e.g. a=13, b=8 -> e=14 -> 45 prods; a=13, b=7 -> e=13 -> 39 prods!)
                e_opt = _pick_e(len(S.perp), a, b, cap_extra=1)
                tgt_p = (a * b - e_opt + 1) // 2
                best = S.run(S.rand_sub(e_opt), secs=max(sec_per_grp * 1.6, 20.0), target=tgt_p)
                prods = explicit_cover(S.G, best[1], S.rng, restarts=300)
                if sum(1 for p in prods if p[1]) == 0 and e_opt > 2:
                    e_opt = max(1, e_opt - 2)
                    tgt_p = (a * b - e_opt + 1) // 2
                    best = S.run(S.rand_sub(e_opt), secs=max(sec_per_grp, 10.0), target=tgt_p)
                    prods = explicit_cover(S.G, best[1], S.rng, restarts=300)
            else:
                e_opt = 0
                prods = explicit_cover(S.G, [], S.rng, restarts=50)
            al = solve_bank_coeffs(S.G, prods, S.wv)
            P_new = [
                dict(y1=y1, y2=y2, A1=al[j][0], A2=al[j][1], mask=s << lo, grp=1)
                for j, (y1, y2, s) in enumerate(prods)
            ]
            all_prods.extend(P_new)
            if verbose:
                print(f"  [Stage A] grp 1 (outs {outs[0]}..{outs[-1]}, a={a}): {len(P_new)} prods "
                      f"({sum(1 for p in P_new if p['y2'])} planes), dimW={len(S.wb)}, perp={len(S.perp)}, e={e_opt}", flush=True)
            continue

        # For gi >= 1: try killing K >= 1 low functionals via free fan-out bits of all_prods!
        # Notice: each killed functional reduces column dimension a -> a - 1!
        # Also for gi == 1 (when len(all_prods) < NR), try g2's pair-relation method first (works for b in {7, 8})!
        used_g2_pair = False
        if gi == 1 and b in (7, 8) and len(all_prods) < NR:
            # Try H8's pair-relation forcing from Group 1 (n_rel = b//2, i.e. 4 for b=8, 3 for b=7)!
            n_rel = b // 2
            b_mask = (1 << b) - 1

            def Tcol(o, x):
                return sum(par(x & T_reg[r][o]) << r for r in range(NR))

            done_pair = None
            for _ in range(150):
                x1, x2 = rng.randrange(1, 1 << a), rng.randrange(1, 1 << a)
                if x1 == x2:
                    continue
                tr = Tracked()
                for p in all_prods:
                    tr.add(_prod_fvec(p, x1))
                    tr.add(_prod_fvec(p, x2))
                if len(tr.piv) < NR - 10:
                    continue
                res = [tr.reduce(Tcol(outs[k], x1) if k < b else Tcol(outs[k - b], x2))[0] for k in range(2 * b)]
                t2 = Tracked()
                V = []
                for k in range(2 * b):
                    rv, cv = t2.reduce(res[k])
                    if rv == 0:
                        V.append(cv | (1 << k))
                    t2.add(res[k])
                if len(V) < n_rel + 2:
                    continue
                for _ in range(250):
                    rel = []
                    for _i in range(n_rel):
                        v = 0
                        for bv in V:
                            if rng.random() < 0.5:
                                v ^= bv
                        rel.append((v & b_mask, v >> b))
                    sp_r = Span()
                    if sum(1 for x in [x for ab in rel for x in ab] if x and sp_r.add(x)) == 2 * n_rel:
                        done_pair = (x1, x2, rel, tr)
                        break
                if done_pair is not None:
                    break

            if done_pair is not None:
                x1, x2, rel, tr = done_pair
                nP = len(all_prods)
                U_sol = []
                for aa, a2 in rel:
                    rhs = 0
                    for k in range(b):
                        if (aa >> k) & 1:
                            rhs ^= Tcol(outs[k], x1)
                        if (a2 >> k) & 1:
                            rhs ^= Tcol(outs[k], x2)
                    rv, cv = tr.reduce(rhs)
                    assert rv == 0
                    U_sol.append(([((cv >> (2 * j)) & 1) for j in range(nP)], [((cv >> (2 * j + 1)) & 1) for j in range(nP)]))
                rows_r = [x for ab in rel for x in ab]
                n_eq = len(rows_r)
                for j, p in enumerate(all_prods):
                    vals = [U_sol[i][w][j] for i in range(n_rel) for w in (0, 1)]
                    X_bits = 0
                    for cand in range(1 << b):
                        if all(par(cand & rows_r[t]) == vals[t] for t in range(n_eq)):
                            X_bits = cand
                            break
                    p["mask"] |= X_bits << lo
                R_mat = _residual(T_reg, all_prods, outs)
                core = [
                    sum((((x1 if (aa >> o) & 1 else 0) ^ (x2 if (a2 >> o) & 1 else 0)) << (o * a)) for o in range(b))
                    for aa, a2 in rel
                ]
                S = SwapSearch(R_mat, a, b, seed=seed + 20)
                cap_ex = 3 if (b == 8 and len(S.perp) >= a + 6) else 2
                e_opt = _pick_e(len(S.perp), a, b, cap_extra=cap_ex, min_e=len(core) + 1)
                tgt_p = (a * b - e_opt + 1) // 2
                best = S.run(S.rand_sub(e_opt, core=core), secs=sec_per_grp, target=tgt_p, ncore=len(core))
                prods = explicit_cover(S.G, best[1], S.rng, restarts=300)
                if sum(1 for p in prods if p[1]) == 0 and e_opt > len(core) + 2:
                    e_opt = max(len(core) + 1, e_opt - 2)
                    tgt_p = (a * b - e_opt + 1) // 2
                    best = S.run(S.rand_sub(e_opt, core=core), secs=max(sec_per_grp, 10.0), target=tgt_p, ncore=len(core))
                    prods = explicit_cover(S.G, best[1], S.rng, restarts=300)
                al = solve_bank_coeffs(S.G, prods, S.wv)
                P_new = [
                    dict(y1=y1, y2=y2, A1=al[j][0], A2=al[j][1], mask=s << lo, grp=gi + 1)
                    for j, (y1, y2, s) in enumerate(prods)
                ]
                all_prods.extend(P_new)
                used_g2_pair = True
                if verbose:
                    print(f"  [Stage A] grp 2 (pair-forced, outs {outs[0]}..{outs[-1]}, a={a}): {len(P_new)} prods "
                          f"({sum(1 for p in P_new if p['y2'])} planes), dimW={len(S.wb)}, perp={len(S.perp)}, e={e_opt}", flush=True)

        if used_g2_pair:
            continue

        # General multi-functional kill! Find maximal linearly independent set of low functionals f_1, ..., f_K
        # simultaneously killable on ALL outputs of this group using free fan-out bits of all_prods!
        # Note: each functional f_m imposes NR linear equations per output on the len(all_prods) mask bits;
        # we can kill up to K = min(3, a - 4) functionals simultaneously as long as the joint system is solvable!
        cand_fs = list(range(1, 1 << a))
        rng.shuffle(cand_fs)
        killed_fs: list[int] = []
        # Test greedily adding independent functionals f whose combined system has full solvability on all outs!
        # For each trial f, build Tracked over concatenated (m * NR)-bit vectors!
        # Wait: even better, with K=1 or K=2, each product j has 1 scalar bit per output o, so killing K functionals
        # simultaneously means 1 bit x_j^(o) satisfies K * NR equations -> requires len(all_prods) >= K * NR!
        max_K = min(3, max(0, len(all_prods) // max(1, NR - 4)))
        if max_K == 0 and len(all_prods) >= NR - 6:
            max_K = 1
        best_kill_set = []
        best_kill_tr = None

        if max_K >= 1:
            # First find single killable functionals (scan ALL functionals up to 1<<a so a=13 never misses killable f!)
            single_good = []
            max_scan = len(cand_fs) if a <= 13 else min(len(cand_fs), 2000)
            for f in cand_fs[:max_scan]:
                tr = Tracked()
                for p in all_prods:
                    tr.add(_prod_fvec(p, f))
                if all(tr.reduce(sum(par(f & T_reg[r][o]) << r for r in range(NR)))[0] == 0 for o in outs):
                    single_good.append((f, tr))
                    if len(single_good) >= 6:
                        break
            if single_good:
                best_kill_set = [single_good[0][0]]
                best_kill_tr = single_good[0][1]
                # Try upgrading to K=2 if len(all_prods) >= 1.5 * NR!
                if max_K >= 2 and len(single_good) >= 2:
                    for idx1 in range(min(4, len(single_good))):
                        f1 = single_good[idx1][0]
                        for idx2 in range(idx1 + 1, min(10, len(single_good))):
                            f2 = single_good[idx2][0]
                            tr2 = Tracked()
                            for p in all_prods:
                                v12 = _prod_fvec(p, f1) | (_prod_fvec(p, f2) << NR)
                                tr2.add(v12)
                            ok2 = True
                            for o in outs:
                                t1 = sum(par(f1 & T_reg[r][o]) << r for r in range(NR))
                                t2 = sum(par(f2 & T_reg[r][o]) << r for r in range(NR))
                                if tr2.reduce(t1 | (t2 << NR))[0] != 0:
                                    ok2 = False
                                    break
                            if ok2:
                                best_kill_set = [f1, f2]
                                best_kill_tr = tr2
                                break
                        if len(best_kill_set) == 2:
                            break

        # Apply killed functionals to all_prods' masks on `outs`!
        if best_kill_set:
            for o in outs:
                rhs = 0
                for mi, fm in enumerate(best_kill_set):
                    rhs |= sum(par(fm & T_reg[r][o]) << r for r in range(NR)) << (mi * NR)
                rv, cv = best_kill_tr.reduce(rhs)
                assert rv == 0
                for j, p in enumerate(all_prods):
                    if (cv >> j) & 1:
                        p["mask"] |= 1 << o

        R_mat = _residual(T_reg, all_prods, outs)
        # Drop len(best_kill_set) pivot bits from R_mat!
        # Reduce best_kill_set to RREF pivot bits
        K_dim = len(best_kill_set)
        piv_f: dict[int, int] = {}
        for fm in best_kill_set:
            v = fm
            while v:
                h = v.bit_length() - 1
                if h not in piv_f:
                    piv_f[h] = v
                    break
                v ^= piv_f[h]
        # RREF on piv_f
        hs_f = sorted(piv_f, reverse=True)
        for h in hs_f:
            for h2 in hs_f:
                if h2 != h and (piv_f[h2] >> h) & 1:
                    piv_f[h2] ^= piv_f[h]
        free_bits = [bit for bit in range(a) if bit not in piv_f]
        a_red = len(free_bits)

        def drop_vec(v: int) -> int:
            out = 0
            for idx_b, bit in enumerate(free_bits):
                if (v >> bit) & 1:
                    out |= 1 << idx_b
            return out

        def lift_vec(v: int) -> int:
            w = 0
            for idx_b, bit in enumerate(free_bits):
                if (v >> idx_b) & 1:
                    w |= 1 << bit
            for h, fv in piv_f.items():
                if par((fv ^ (1 << h)) & w):
                    w |= 1 << h
            return w

        R_red = [[drop_vec(R_mat[r][i]) for i in range(b)] for r in range(NR)]
        for r in range(NR):
            for i in range(b):
                assert lift_vec(R_red[r][i]) == R_mat[r][i], "lift/drop mismatch"

        S = SwapSearch(R_red, a_red, b, seed=seed + 30 + gi)
        if len(S.perp) >= 3:
            e_opt = _pick_e(len(S.perp), a_red, b, cap_extra=1)
            tgt_p = (a_red * b - e_opt + 1) // 2
            best = S.run(S.rand_sub(e_opt), secs=sec_per_grp, target=tgt_p)
            prods = explicit_cover(S.G, best[1], S.rng, restarts=300)
            if sum(1 for p in prods if p[1]) < max(1, (a_red * b - e_opt) // 4) and e_opt > 2:
                e_opt = max(1, e_opt - 2)
                tgt_p = (a_red * b - e_opt + 1) // 2
                best = S.run(S.rand_sub(e_opt), secs=max(sec_per_grp, 8.0), target=tgt_p)
                prods = explicit_cover(S.G, best[1], S.rng, restarts=300)
        else:
            prods = explicit_cover(S.G, [], S.rng, restarts=50)
            e_opt = 0
        al = solve_bank_coeffs(S.G, prods, S.wv)
        P_new = [
            dict(
                y1=lift_vec(y1),
                y2=lift_vec(y2) if y2 else 0,
                A1=al[j][0],
                A2=al[j][1],
                mask=s << lo,
                grp=gi + 1,
            )
            for j, (y1, y2, s) in enumerate(prods)
        ]
        all_prods.extend(P_new)
        if verbose:
            print(f"  [Stage A] grp {gi+1} (killed {K_dim} funcs, outs {outs[0]}..{outs[-1]}, a_red={a_red}): "
                  f"{len(P_new)} prods ({sum(1 for p in P_new if p['y2'])} planes), dimW={len(S.wb)}, perp={len(S.perp)}, e={e_opt}", flush=True)

    # Assert exact global rebuild on ALL NR banks x nout outputs x a regular cols!
    R_chk = _residual(T_reg, all_prods, list(range(nout)))
    assert all(v == 0 for row in R_chk for v in row), "Stage A global rebuild failed!"
    return all_prods


# ---------------------------------------------------------------------------
# Stage B: Generalized Mixed-Cache Bank-Class Partitioning on Special Cols S
# ---------------------------------------------------------------------------
def _cons_ech(rows: list[list[int]], bs: list[int]) -> Ech | None:
    e = Ech()
    for b in bs:
        if not e.add_rows(rows[b]):
            return None
    return e


def _greedy_partition(rows: list[list[int]], nb_active: int, rng: random.Random) -> list[list[int]]:
    order = list(range(nb_active))
    rng.shuffle(order)
    classes: list[list[int]] = []
    echs: list[Ech] = []
    for b in order:
        for k in sorted(range(len(classes)), key=lambda k: -len(classes[k])):
            if echs[k].add_rows(rows[b]):
                classes[k].append(b)
                break
        else:
            e = Ech()
            assert e.add_rows(rows[b])
            echs.append(e)
            classes.append([b])
    return classes


def _grow_class(rows, ech, members, cands, target, deadline, stats):
    if len(members) >= target:
        return members
    if time.time() > deadline:
        return None
    ok = []
    for b in cands:
        e2 = ech.copy()
        stats[0] += 1
        if e2.add_rows(rows[b]):
            ok.append((b, e2))
    if len(members) + len(ok) < target:
        return None
    for i, (b, e2) in enumerate(ok):
        r = _grow_class(rows, e2, members + [b], [x for x, _ in ok[i + 1 :]], target, deadline, stats)
        if r:
            return r
    return None


def _find_k_partition(rows: list[list[int]], nb_active: int, max_classes: int, rng: random.Random, tlimit: float) -> list[list[int]] | None:
    t0 = time.time()
    deadline = t0 + tlimit
    # 1. Fast randomized greedy tries (often succeeds immediately when enough terminal masks are given!)
    for _ in range(400):
        cl = _greedy_partition(rows, nb_active, rng)
        if len(cl) <= max_classes:
            return cl
        if time.time() > deadline:
            return None

    # 2. Structured DFS search for max_classes balanced classes
    avg = max(1, nb_active // max_classes)
    base_n = max(1, avg - 2)
    stats = [0]
    while time.time() < deadline:
        pool = list(range(nb_active))
        rng.shuffle(pool)
        n0 = min(base_n, avg)
        e = _cons_ech(rows, pool[:n0])
        while e is None and n0 > 1:
            n0 -= 1
            e = _cons_ech(rows, pool[:n0])
        c0 = _grow_class(rows, e, pool[:n0], pool[n0:], avg + 1, min(deadline, time.time() + 10.0), stats)
        if not c0:
            continue
        rest = [b for b in range(nb_active) if b not in c0]
        # Greedily finish rest!
        for _ in range(200):
            rng.shuffle(rest)
            cls = [c0]
            echs = []
            for b in rest:
                for k in range(len(echs)):
                    if echs[k].add_rows(rows[b]):
                        cls[k + 1].append(b)
                        break
                else:
                    ee = Ech()
                    assert ee.add_rows(rows[b])
                    echs.append(ee)
                    cls.append([b])
                if len(cls) > max_classes:
                    break
            if len(cls) <= max_classes:
                return cls
    return None


def _decompose_quot(basis: list[int], r: int) -> int:
    piv: dict[int, tuple[int, int]] = {}
    for i, v in enumerate(basis):
        c = 1 << i
        while v:
            h = v.bit_length() - 1
            if h not in piv:
                piv[h] = (v, c)
                break
            v ^= piv[h][0]
            c ^= piv[h][1]
    c = 0
    while r:
        h = r.bit_length() - 1
        assert h in piv, "residual outside quotient span"
        r ^= piv[h][0]
        c ^= piv[h][1]
    return c


def stage_b_solve(
    P_stageA: list[dict],
    T_full: list[list[int]],  # T_full[bank][low] = nout-bit int (double-centered, banks 0..H-1)
    H: int,
    A_real: int,
    nout: int,
    special_cols: list[int],
    max_classes_per_col: list[int],
    time_limit: float = 40.0,
    seed: int = 0,
    verbose: bool = True,
):
    """Find mixed-cache bank-class partitions + terminal products covering all special_cols!

    Automatically increases terminal product count from minimal upward until all special_cols
    partition cleanly within max_classes_per_col!
    """
    rng = random.Random(seed)
    reg_cols = [l for l in range(1, 16) if l not in special_cols]
    # Prepare a1, a2 bank lists for each Stage A product
    P = []
    for p in P_stageA:
        p2 = dict(p)
        p2["a1"] = [(p["A1"] >> b) & 1 for b in range(H)]
        p2["a2"] = [(p["A2"] >> b) & 1 for b in range(H)] if p["y2"] else None
        P.append(p2)

    singles_idx = [j for j, p in enumerate(P) if not p["y2"]]

    def build_col_rows(col_l: int, quot: list[int], nb_act: int, extra_a2: dict):
        lams = nullspace(quot, nout)
        nx = 2 * len(P)
        rows = []
        for b in range(nb_act):
            rb = []
            tb = T_full[b][col_l]
            for i, lam in enumerate(lams):
                v = par(lam & tb)
                for j, p in enumerate(P):
                    if par(lam & p["mask"]):
                        if p["a1"][b]:
                            v |= 1 << (2 * j + 1)
                        a2 = p["a2"] if p["a2"] is not None else extra_a2.get(j)
                        if a2 is not None and a2[b]:
                            v |= 1 << (2 * j + 2)
                v |= 1 << (nx + 1 + i)
                rb.append(v)
            rows.append(rb)
        return rows, lams

    def solve_col_classes(col_l: int, quot: list[int], rows, lams, classes, extra_a2):
        nx = 2 * len(P)
        xs, kap, coef, cls_of = [], [], [0] * H, {}
        for k, bs in enumerate(classes):
            e = _cons_ech(rows, bs)
            assert e is not None
            x = e.solve()
            x1 = [(x >> (2 * j + 1)) & 1 for j in range(len(P))]
            x2 = [(x >> (2 * j + 2)) & 1 for j in range(len(P))]
            cb = [(x >> (nx + 1 + i)) & 1 for i in range(len(lams))]
            ek = Ech()
            assert ek.add_rows([(lam << 1) | c for lam, c in zip(lams, cb)])
            kappa = ek.solve() >> 1
            for b in bs:
                r = T_full[b][col_l] ^ kappa
                for j, p in enumerate(P):
                    a2 = p["a2"] if p["a2"] is not None else extra_a2.get(j)
                    if (p["a1"][b] & x1[j]) ^ ((a2[b] if a2 is not None else 0) & x2[j]):
                        r ^= p["mask"]
                coef[b] = _decompose_quot(quot, r)
                cls_of[b] = k
            xs.append((x1, x2))
            kap.append(kappa)
        return xs, kap, coef, cls_of

    # Pair special_cols into pairs (c1, c2) so each terminal product covers TWO special columns at once!
    # If odd count, last column is solo.
    pairs = []
    for idx in range(0, len(special_cols), 2):
        if idx + 1 < len(special_cols):
            pairs.append((special_cols[idx], special_cols[idx + 1], max_classes_per_col[idx], max_classes_per_col[idx + 1]))
        else:
            pairs.append((special_cols[idx], None, max_classes_per_col[idx], None))

    col_solutions = {}  # col_l -> (xs, kap, coef, cls_of, classes, quot_tm_list)
    extra_a2: dict[int, list[int]] = {}
    used_single_col = {}
    terminal_prods_spec = []  # list of (c1, c2_or_None, mask_bit, alpha_banks, beta_banks)

    # Order outputs for terminal selection interleaved across Stage-A groups (CRITICAL so every group's
    # 2*nP_g unknown budget stays balanced across outputs, matching h8_loaders' "0,1,8,9,16" spread!)
    grp_buckets: dict[int, list[int]] = {}
    for o in range(nout):
        # Assign each output to the last group whose products touch it
        g_id = max((p.get("grp", 1) for p in P if (p["mask"] >> o) & 1), default=1)
        grp_buckets.setdefault(g_id, []).append(o)
    for g_list in grp_buckets.values():
        rng.shuffle(g_list)
    # Sort groups by smallest (nP_g / len(g)) first so tightest group gets terminals first!
    grp_order = sorted(
        grp_buckets.keys(),
        key=lambda g: sum(1 for p in P if p.get("grp", 1) == g) / max(1, len(grp_buckets[g])),
    )
    out_order = []
    max_gl = max((len(v) for v in grp_buckets.values()), default=0)
    for i_pos in range(max_gl):
        for g_id in grp_order:
            if i_pos < len(grp_buckets[g_id]):
                out_order.append(grp_buckets[g_id][i_pos])

    t_per_pair = max(4.0, time_limit / max(1, len(pairs)))

    for pi, (c1, c2, mc1, mc2) in enumerate(pairs):
        # Active banks for col l: all banks b where 16*b + l < A_real
        nb1 = sum(1 for b in range(H) if 16 * b + c1 < A_real)
        nb2 = sum(1 for b in range(H) if c2 is not None and 16 * b + c2 < A_real)
        # Try increasing number of terminal outputs n_term from minimal upward until BOTH c1 and c2 succeed!
        found_pair = None
        # Compute realistic lower bound on n_term from max class size ~ ceil(nb / mc)
        avg_sz = max(1, (nb1 + mc1 - 1) // mc1)
        est_min = max(1, nout - ((2 * len(P)) // max(1, avg_sz - 1)) - 2)
        min_term = max(1, min(est_min, nout - 1))
        for n_term in range(min_term, nout + 1):
            # Pick n_term distinct output bits evenly interleaved across Stage A groups!
            tm_outs = [out_order[(i + pi) % nout] for i in range(n_term)]
            # Deduplicate preserving order
            tm_outs = list(dict.fromkeys(tm_outs))
            while len(tm_outs) < n_term:
                for o in range(nout):
                    if o not in tm_outs:
                        tm_outs.append(o)
                        break
            tm = [1 << o for o in tm_outs]
            # Split unused singles evenly between c1 and c2 (B4_SPLIT=1) so BOTH special cols get free quotient dims!
            avail_singles = [j for j in singles_idx if j not in extra_a2]
            if c2 is not None and len(avail_singles) >= 2:
                cand_s1, cand_s2 = avail_singles[0::2], avail_singles[1::2]
            else:
                cand_s1, cand_s2 = avail_singles, []
            q1 = list(tm)
            sp_q1 = Span()
            for m in q1:
                sp_q1.add(m)
            used_s1 = []
            for j in cand_s1:
                if sp_q1.add(P[j]["mask"]):
                    q1.append(P[j]["mask"])
                    used_s1.append(j)
            rows1, lams1 = build_col_rows(c1, q1, nb1, extra_a2)
            t_try = min(t_per_pair * 0.45, 10.0) if n_term < nout else 5.0
            cl1 = _find_k_partition(rows1, nb1, mc1, rng, t_try)
            if cl1 is None:
                continue
            xs1, kap1, coef1, cls1 = solve_col_classes(c1, q1, rows1, lams1, cl1, extra_a2)
            ex_tmp = dict(extra_a2)
            for i_s, j_s in enumerate(used_s1):
                ex_tmp[j_s] = [(coef1[b] >> (len(tm) + i_s)) & 1 for b in range(H)]
            if c2 is None:
                found_pair = (tm, cl1, xs1, kap1, coef1, cls1, None, None, None, None, None, ex_tmp, used_s1, [])
                break
            q2 = list(tm)
            sp_q2 = Span()
            for m in q2:
                sp_q2.add(m)
            used_s2 = []
            for j in cand_s2:
                if sp_q2.add(P[j]["mask"]):
                    q2.append(P[j]["mask"])
                    used_s2.append(j)
            rows2, lams2 = build_col_rows(c2, q2, nb2, ex_tmp)
            cl2 = _find_k_partition(rows2, nb2, mc2, rng, t_try)
            if cl2 is None:
                continue
            xs2, kap2, coef2, cls2 = solve_col_classes(c2, q2, rows2, lams2, cl2, ex_tmp)
            for i_s, j_s in enumerate(used_s2):
                ex_tmp[j_s] = [(coef2[b] >> (len(tm) + i_s)) & 1 for b in range(H)]
            found_pair = (tm, cl1, xs1, kap1, coef1, cls1, cl2, xs2, kap2, coef2, cls2, ex_tmp, used_s1, used_s2)
            break

        if found_pair is None:
            raise RuntimeError(f"Stage B failed on special cols ({c1}, {c2})")
        tm, cl1, xs1, kap1, coef1, cls1, cl2, xs2, kap2, coef2, cls2, ex_tmp, used_s1, used_s2 = found_pair
        extra_a2 = ex_tmp
        for j_s in used_s1:
            used_single_col[j_s] = c1
        for j_s in used_s2:
            used_single_col[j_s] = c2
        # Fill inactive banks (e.g. partial last bank >= nb) with class 0
        for b in range(nb1, H):
            cls1[b] = 0
        col_solutions[c1] = (xs1, kap1, coef1, cls1, cl1)
        if c2 is not None:
            for b in range(nb2, H):
                cls2[b] = 0
            col_solutions[c2] = (xs2, kap2, coef2, cls2, cl2)
        for i_m, m_bit in enumerate(tm):
            alpha_b = [(coef1[b] >> i_m) & 1 for b in range(H)]
            beta_b = [(coef2[b] >> i_m) & 1 for b in range(H)] if c2 is not None else [1] * H
            terminal_prods_spec.append((c1, c2, m_bit, alpha_b, beta_b))
        if verbose:
            msg = f"col {c1}: {len(cl1)} classes"
            if c2 is not None:
                msg += f", col {c2}: {len(cl2)} classes"
            print(f"  [Stage B] {msg}, terminal prods={len(tm)}", flush=True)

    # Assemble explicit product list (u[b][l], v[b][l], mask) and mixed caches!
    def lowval(y: int, col_vals: dict[int, int], b: int, l: int) -> int:
        if l == 0:
            return 0
        if l in col_vals:
            return col_vals[l]
        return (y >> reg_cols.index(l)) & 1

    prods_out = []
    for j, p in enumerate(P):
        a2 = p["a2"] if p["a2"] is not None else extra_a2.get(j, [0] * H)
        u_grid = []
        v_grid = []
        for b in range(H):
            u_row = []
            v_row = []
            for l in range(16):
                if l == 0:
                    lv1 = lv2 = 0
                elif l in col_solutions:
                    xs_l, _, _, cls_l, _ = col_solutions[l]
                    ck = cls_l[b]
                    lv1 = xs_l[ck][0][j]
                    if p["a2"] is not None:
                        lv2 = xs_l[ck][1][j]
                    elif used_single_col.get(j) == l:
                        lv2 = 1  # single rides free bank function on its assigned special col
                    else:
                        # Only allow lv2 from xs_l if a2 was ALREADY determined before col l was solved!
                        uc = used_single_col.get(j)
                        if uc is not None and special_cols.index(uc) < special_cols.index(l):
                            lv2 = xs_l[ck][1][j]
                        else:
                            lv2 = 0
                else:
                    idx_r = reg_cols.index(l)
                    lv1 = (p["y1"] >> idx_r) & 1
                    lv2 = (p["y2"] >> idx_r) & 1 if p["y2"] else 0
                u_row.append(a2[b] ^ lv1)
                v_row.append(p["a1"][b] ^ lv2)
            u_grid.append(u_row)
            v_grid.append(v_row)
        prods_out.append(dict(mask=p["mask"], u=u_grid, v=v_grid, kind="plane" if p["a2"] is not None else "single"))

    # Add terminal products!
    for c1, c2, m_bit, alpha_b, beta_b in terminal_prods_spec:
        if c2 is not None:
            # (alpha(b) ^ [l == c2]) & (beta(b) ^ [l == c1]):
            # at l=c1: alpha(b) & (beta(b)^1) ... wait:
            # (alpha_b ^ [l==c2]) & (beta_b ^ [l==c1]) = alpha*beta ^ alpha*[l==c1] ^ beta*[l==c2] (since c1!=c2)!
            # Notice alpha*beta is pure bank (absorbed in readout!), alpha*[l==c1] hits c1, beta*[l==c2] hits c2!
            u_grid = [[alpha_b[b] ^ (1 if l == c2 else 0) for l in range(16)] for b in range(H)]
            v_grid = [[beta_b[b] ^ (1 if l == c1 else 0) for l in range(16)] for b in range(H)]
        else:
            u_grid = [[alpha_b[b] for l in range(16)] for b in range(H)]
            v_grid = [[1 if l == c1 else 0 for l in range(16)] for b in range(H)]
        prods_out.append(dict(mask=m_bit, u=u_grid, v=v_grid, kind="terminal"))

    # Mixed caches: [l == col] & [b in class k], for k = 1..len(classes)-1
    caches_out = []
    for col_l in special_cols:
        xs_l, kap_l, _, _, classes_l = col_solutions[col_l]
        kq = []
        for k, bs in enumerate(classes_l):
            q = kap_l[k]
            b0 = bs[0]
            for pr in prods_out:
                if (pr["u"][b0][col_l] ^ pr["u"][b0][0]) & (pr["v"][b0][col_l] ^ pr["v"][b0][0]):
                    q ^= pr["mask"]
            kq.append(q)
        for k in range(1, len(classes_l)):
            caches_out.append(dict(col=col_l, banks=sorted(classes_l[k]), readout=kq[k] ^ kq[0]))

    # Assert EXACT rebuild on ALL real addresses (0..A_real-1) modulo bank-only & low-only!
    val = [[0] * 16 for _ in range(H)]
    for pr in prods_out:
        m = pr["mask"]
        for b in range(H):
            ub, vb = pr["u"][b], pr["v"][b]
            for l in range(16):
                if ub[l] & vb[l]:
                    val[b][l] ^= m
    for ca in caches_out:
        for b in ca["banks"]:
            val[b][ca["col"]] ^= ca["readout"]
    bad = 0
    for a_idx in range(A_real):
        b, l = a_idx >> 4, a_idx & 15
        if l == 0 or b == 0:
            continue
        got = val[b][l] ^ val[b][0] ^ val[0][l] ^ val[0][0]
        if got != T_full[b][l]:
            bad += 1
    assert bad == 0, f"Stage B exact rebuild failed on {bad} addresses!"
    return dict(
        prods=prods_out,
        caches=caches_out,
        n_stage_a=len(P_stageA),
        n_term=len(terminal_prods_spec),
        n_mixed=len(caches_out),
        special_cols=special_cols,
    )


# ---------------------------------------------------------------------------
# Stage C + Parameterized Exact .kmx Emitter (supports NSEL = 10 or 11!)
# ---------------------------------------------------------------------------
class BitSolver:
    __slots__ = ("piv", "names", "mask")

    def __init__(self, mask: int):
        self.piv: dict[int, tuple[int, int]] = {}
        self.names: list[str] = []
        self.mask = mask

    def add(self, name: str, vec: int) -> bool:
        v = vec & self.mask
        c = 1 << len(self.names)
        self.names.append(name)
        while v:
            h = v.bit_length() - 1
            if h not in self.piv:
                self.piv[h] = (v, c)
                return True
            pv, pc = self.piv[h]
            v ^= pv
            c ^= pc
        return False

    def solve(self, vec: int) -> list[str] | None:
        v = vec & self.mask
        c = 0
        while v:
            h = v.bit_length() - 1
            if h not in self.piv:
                return None
            pv, pc = self.piv[h]
            v ^= pv
            c ^= pc
        return [self.names[i] for i in range(len(self.names)) if (c >> i) & 1]


class BankHyperplaneRejected(AssertionError):
    """This bank dictionary cannot realize the physical plan or readout."""


class NoMoreBankHyperplanes(ValueError):
    """All choices with the required tail and orthogonality have been used."""


class UnexpressibleWire(RuntimeError):
    """The physical wire layout cannot realize an emitted control."""


class SingularReadout(ValueError):
    """The compiled old-word transfer matrix is singular."""


def build_ir_and_emit(
    words_all: np.ndarray,
    slot_k: int,
    plan: dict,
    nsel: int,
    use_hyperplane_bank: bool = False,
    batch_size: int = 5,
    brot: int = 7,
    *,
    include_pfix: bool = True,
    bank_mu: int | None = None,
    bank_mu_trial: int = 0,
    bank_mu_seed: int = 0,
):
    """Compile the physical word transition. Omitting pfix requires all rows to remain solvable."""
    if not include_pfix and not __debug__:
        raise RuntimeError("zero-pfix emission requires Python assertions")
    A = words_all.shape[0]
    n_angles = words_all.shape[1]
    J = batch_size
    nbits = brot * J
    D = (1 << A) - 1
    H = (A + 15) // 16
    nhi = nsel - 4

    def table_bits(k_idx: int) -> list[int]:
        if k_idx < 0:
            return [0] * nbits
        out = []
        for w in range(J):
            gcol = J * k_idx + w
            col = words_all[:, gcol] if gcol < n_angles else np.zeros(A, dtype=np.int64)
            for b in range(brot):
                v = 0
                for a_i in np.flatnonzero((col >> b) & 1):
                    v |= 1 << int(a_i)
                out.append(v)
        return out

    prev_bits = table_bits(slot_k - 1)
    new_bits = table_bits(slot_k)

    # Address bit truth tables over 0..A-1
    xb = [sum(1 << a for a in range(A) if (a >> i) & 1) for i in range(nsel)]

    # Base columns: 1, x0..x{nsel-1}, o0_0..o{J-1}_6
    base_names = ["1"] + [f"x{i}" for i in range(nsel)] + [f"o{w}_{b}" for w in range(J) for b in range(brot)]
    base_tt = [D] + xb + list(prev_bits)

    # Discover ALL invariant incoming word-bit combinations (delta == 0 on D)!
    # These take the exact same value on forward and reverse passes -> FREE controls!
    piv_d: dict[int, tuple[int, int]] = {}
    inv_combos: list[tuple[str, int]] = []
    for q in range(nbits):
        v = (prev_bits[q] ^ new_bits[q]) & D
        c = 1 << q
        while v:
            h = v.bit_length() - 1
            if h not in piv_d:
                piv_d[h] = (v, c)
                break
            pv, pc = piv_d[h]
            v ^= pv
            c ^= pc
        if v == 0:
            names = [f"o{i // brot}_{i % brot}" for i in range(nbits) if (c >> i) & 1]
            val = 0
            for i in range(nbits):
                if (c >> i) & 1:
                    val ^= prev_bits[i]
            inv_combos.append((" ^ ".join(names), val & D))

    S = BitSolver(D)
    S.add("1", D)
    for i in range(nsel):
        S.add(f"x{i}", xb[i])
    for expr, val in inv_combos:
        S.add(expr, val)

    feats = []
    feat_tt: dict[str, int] = {}

    def add_cache(name: str, role: str, f1_names: list[str], f2_names: list[str], val: int):
        expr1 = " ^ ".join(f1_names) if f1_names else "0"
        expr2 = " ^ ".join(f2_names) if f2_names else "0"
        feats.append(dict(name=name, kind="cache", role=role, inputs=[expr1, expr2]))
        feat_tt[name] = val & D
        S.add(name, val & D)

    def tt_of(fn) -> int:
        v = 0
        for a in range(A):
            if fn(a >> 4, a & 15):
                v |= 1 << a
        return v

    # 1. Low-monomial cache (16 low functions; constant + 4 low bits + invariant o combos already in S!)
    low_monos = sorted(range(1, 16), key=lambda m: (m.bit_count(), m))
    n_low_caches = 0
    for m in low_monos:
        if m.bit_count() <= 1:
            continue
        val = tt_of(lambda b, l, m=m: (l & m) == m)
        if S.solve(val) is not None:
            continue
        # Factor m = parent & single_bit
        lsb = m & -m
        parent = m ^ lsb
        b_idx = lsb.bit_length() - 1
        val_p = tt_of(lambda b, l, p=parent: (l & p) == p)
        fp = S.solve(val_p)
        assert fp is not None, f"Low monomial parent {parent} not expressible"
        add_cache(f"lo_{m}", "low cache", fp, [f"x{b_idx}"], val)
        n_low_caches += 1

    # 2. High-bank monomial cache!
    # If use_hyperplane_bank=True (e.g. sel=11 H=77 -> 68 bank caches + 1 pfix to fit 8 mixed caches in 128Q!):
    # Find an annihilator `mu` over banks 0..H-1 with mu[H-1] == 1 that is orthogonal to:
    #   - constant 1 and linear bank bits x4..x{nsel-1} (8 eqs), AND
    #   - all mixed target bits on the partial last bank's real low columns l in 1..last_bank_lows-1 (<= 2*nout eqs)!
    # For H=77, last_bank_lows=3, nout<=24 -> <= 56 eqs in 77 vars -> >= 21-dim nullspace!
    # Then greedily build H - 1 - nhi - 1 (= 68) AND caches all lying inside mu^perp, spanning mu^perp exactly!
    # Flipping bank H-1 on any factor puts it in mu^perp with ZERO corruption on (H-1, l=1..last_bank_lows-1),
    # and ONE pfix product outside mu^perp completes the bank-only readout!
    bank_masks = sorted(range(1, H), key=lambda m: (m.bit_count(), m))
    last_bank_lows = A - (H - 1) * 16
    drop_last_bank = use_hyperplane_bank and (H - 1) > 0 and ((H - 1).bit_count() > 1)
    mu_vec = None
    if drop_last_bank and last_bank_lows < 16:
        # Build parity-check rows on F_2^H for mu:
        eq_rows = [(1 << H) - 1]  # 1
        for i in range(nhi):
            eq_rows.append(sum(((b >> i) & 1) << b for b in range(H)))
        # Add mixed target rows on l in 1..last_bank_lows-1 from prev_bits ^ new_bits!
        for l_c in range(1, last_bank_lows):
            for q_b in range(nbits):
                dq = (new_bits[q_b] ^ prev_bits[q_b]) & D
                v00 = dq & 1
                v0l = (dq >> l_c) & 1
                row_b = 0
                for b in range(H):
                    if b * 16 + l_c < A:
                        vb0 = (dq >> (b * 16)) & 1
                        vbl = (dq >> (b * 16 + l_c)) & 1
                        if vb0 ^ vbl ^ v0l ^ v00:
                            row_b |= 1 << b
                if row_b:
                    eq_rows.append(row_b)
        ns_mu = nullspace(eq_rows, H)
        cands_mu = [v for v in ns_mu if (v >> (H - 1)) & 1]
        if bank_mu is not None:
            if (type(bank_mu) is not int or bank_mu.bit_length() != H or bank_mu <= 0
                    or any(par(bank_mu & row) for row in eq_rows)):
                raise ValueError("invalid bank_mu: expected a tail-one annihilator of every bank constraint")
            mu_vec = bank_mu
        elif cands_mu:
            # XOR several nullspace vectors to get a high-weight mu with mu[H-1] == 1
            mu_vec = cands_mu[0]
            for extra_m in ns_mu:
                if not ((extra_m >> (H - 1)) & 1):
                    mu_vec ^= extra_m
            if bank_mu_trial:
                # Normalize the other nullspace basis elements to have last bit zero.
                origin = cands_mu[0]
                directions = [m ^ origin if m >> (H - 1) else m for m in ns_mu if m != origin]
                choices = 1 << len(directions)
                if not 0 <= bank_mu_trial < choices:
                    raise NoMoreBankHyperplanes("all admissible bank hyperplanes tried")
                rng = random.Random(bank_mu_seed)
                rng.shuffle(directions)
                # Odd multiplication permutes the coordinates, with trial 0 at the historical choice.
                coordinate = (bank_mu_trial * (rng.getrandbits(len(directions)) | 1)) % choices
                for i, m in enumerate(directions):
                    if coordinate >> i & 1:
                        mu_vec ^= m

    if mu_vec is None and bank_mu is not None:
        raise ValueError("an explicit bank_mu requires a partial final bank")
    if mu_vec is None and bank_mu_trial:
        raise NoMoreBankHyperplanes("only the default bank dictionary is available")
    n_hi_caches = 0
    bank_expr_tt = {"1": D}
    for i in range(nhi):
        bank_expr_tt[f"x{4 + i}"] = xb[4 + i]

    if mu_vec is not None:
        # Build (H - 1 - nhi - 1) = 68 high caches spanning mu_vec^perp over banks 0..H-1!
        target_dim = H - 1  # codimension-1 hyperplane mu_vec^perp
        b_rng = random.Random(1337 + slot_k)
        b_names = ["1"] + [f"x{4 + i}" for i in range(nhi)]
        b_vecs = [((1 << H) - 1)] + [sum(((b >> i) & 1) << b for b in range(H)) for i in range(nhi)]
        b_tts = [D] + [xb[4 + i] for i in range(nhi)]
        b_span = Span()
        for bv in b_vecs:
            b_span.add(bv)

        def _bank_to_tt(bv: int) -> int:
            return tt_of(lambda b, l, v=bv: (v >> b) & 1)

        # First try all pure monomials that happen to lie in mu_vec^perp, then random XOR-pair products!
        # Keep track of bank-basis combinations!
        while len(b_span) < target_dim:
            found = False
            # Fast random pairs of sparse linear combos of existing basis elements
            nb_cur = len(b_names)
            for _try in range(4000):
                k1 = b_rng.randint(1, min(4, nb_cur))
                k2 = b_rng.randint(1, min(4, nb_cur))
                idx1 = b_rng.sample(range(nb_cur), k1)
                idx2 = b_rng.sample(range(nb_cur), k2)
                v1 = 0
                for ii in idx1:
                    v1 ^= b_vecs[ii]
                v2 = 0
                for ii in idx2:
                    v2 ^= b_vecs[ii]
                vp = v1 & v2
                if vp and (par(vp & mu_vec) == 0) and b_span.reduce(vp) != 0:
                    b_span.add(vp)
                    f1_list = [b_names[ii] for ii in idx1]
                    f2_list = [b_names[ii] for ii in idx2]
                    t1 = 0
                    for ii in idx1:
                        t1 ^= b_tts[ii]
                    t2 = 0
                    for ii in idx2:
                        t2 ^= b_tts[ii]
                    tp = (t1 & t2) & D
                    cname = f"hi_{n_hi_caches}"
                    add_cache(cname, "high cache", f1_list, f2_list, tp)
                    bank_expr_tt[cname] = tp
                    b_names.append(cname)
                    b_vecs.append(vp)
                    b_tts.append(tp)
                    n_hi_caches += 1
                    found = True
                    break
            if not found:
                raise BankHyperplaneRejected(f"Failed to span mu^perp at dim {len(b_span)}/{target_dim}")
    else:
        dropped_mask = (H - 1) if drop_last_bank else None
        bank_need = [m for m in bank_masks if m.bit_count() > 1 and m != dropped_mask]
        for m in bank_need:
            val = tt_of(lambda b, l, m=m: (b & m) == m)
            if S.solve(val) is not None:
                continue
            lsb = m & -m
            parent = m ^ lsb
            b_idx = 4 + lsb.bit_length() - 1
            val_p = tt_of(lambda b, l, p=parent: (b & p) == p)
            fp = S.solve(val_p)
            assert fp is not None, f"Bank monomial parent {parent} not expressible"
            cname = f"hi_{m}"
            add_cache(cname, "high cache", fp, [f"x{b_idx}"], val)
            bank_expr_tt[cname] = val & D
            n_hi_caches += 1

    # 3. Mixed caches: [l == col] & [b in banks]
    # Note: if drop_last_bank=True (hyperplane), we may flip the partial last bank H-1 if col is outside last bank's real lows!
    last_bank_lows = A - (H - 1) * 16
    for i, ca in enumerate(plan["caches"]):
        col_l = ca["col"]
        banks_set = set(ca["banks"])
        u_val = tt_of(lambda b, l, c=col_l: l == c)
        fu = S.solve(u_val)
        assert fu is not None, f"Mixed cache {i} col {col_l} not expressible"
        # The selector is unobservable on the partial bank if this low is absent.
        # Both possible high-factor extensions matter even when the plan already included that bank.
        extensions = [banks_set]
        if col_l >= last_bank_lows:
            extensions.append(banks_set ^ {H - 1})
        fw = None
        w_val = 0
        for extension in extensions:
            w_val = tt_of(lambda b, l, banks=extension: b in banks)
            fw = S.solve(w_val)
            if fw is not None:
                break
        if fw is None:
            raise BankHyperplaneRejected(f"Mixed cache {i} bank set not expressible")
        add_cache(f"m{i}", "mixed cache", fu, fw, u_val & w_val)

    # 4. Stage A + terminal products!
    for j, pr in enumerate(plan["prods"]):
        def solve_fac(grid):
            for flip in (0, 1):
                val = tt_of(lambda b, l, g=grid, fl=flip: g[b][l] ^ (fl if (b == H - 1 and last_bank_lows < 16) else 0))
                sol = S.solve(val)
                if sol is not None:
                    return sol, val
            return None, 0

        fu, vu = solve_fac(pr["u"])
        fv, vv = solve_fac(pr["v"])
        if fu is None or fv is None:
            raise BankHyperplaneRejected(f"Product {j} factor not expressible")
        pname = f"p{j}"
        feats.append(dict(
            name=pname, kind="product", role="product",
            inputs=[" ^ ".join(fu) if fu else "0", " ^ ".join(fv) if fv else "0"],
        ))
        feat_tt[pname] = (vu & vv) & D

    # 5. If hyperplane bank (codimension 1), add 1 correction product `pfix` covering the missing bank parity!
    if drop_last_bank and include_pfix:
        if mu_vec is not None:
            fix_pair = None
            for i1 in range(1, len(b_names)):
                for i2 in range(i1 + 1, len(b_names)):
                    if par((b_vecs[i1] & b_vecs[i2]) & mu_vec):
                        fix_pair = (b_names[i1], b_names[i2], (b_tts[i1] & b_tts[i2]) & D)
                        break
                if fix_pair is not None:
                    break
            assert fix_pair is not None, "No odd-mu-parity bank product found for pfix"
            feats.append(dict(name="pfix", kind="product", role="product", inputs=[fix_pair[0], fix_pair[1]]))
            feat_tt["pfix"] = fix_pair[2]
        else:
            lsb = dropped_mask & -dropped_mask
            parent = dropped_mask ^ lsb
            b_idx = 4 + lsb.bit_length() - 1
            val_p = tt_of(lambda b, l, p=parent: (b & p) == p)
            fp = S.solve(val_p)
            assert fp is not None
            val_fix = val_p & xb[b_idx]
            feats.append(dict(name="pfix", kind="product", role="product", inputs=[" ^ ".join(fp), f"x{b_idx}"]))
            feat_tt["pfix"] = val_fix & D

    # 6. Solve ALL 35 readout deltas: new_bits[q] ^ prev_bits[q] over [1, x, inv_o, all features]!
    # Expressing delta_q ONLY over [1, x, inv_o, features] guarantees T = I + M_inv, and we check det(T)=1!
    # Even cleaner: first solve delta_q strictly over [1, x, features] (guarantees T = I identically!),
    # falling back to including inv_o only if needed!
    all_cols = base_names + [f["name"] for f in feats]
    col_idx = {name: idx for idx, name in enumerate(all_cols)}
    col_tt = base_tt + [feat_tt[f["name"]] for f in feats]

    R_pure = BitSolver(D)
    R_pure.add("1", D)
    for i in range(nsel):
        R_pure.add(f"x{i}", xb[i])
    for f in feats:
        R_pure.add(f["name"], feat_tt[f["name"]])
    # Also add inv_combos in case a low monomial came from inv_o (note: inv_o only changes T by nilpotent/rank-5
    # terms when o_q is untouched; check invertibility explicitly!)
    R_full = BitSolver(D)
    for n_i in R_pure.names:
        R_full.add(n_i, col_tt[col_idx[n_i]])
    for expr, val in inv_combos:
        R_full.add(expr, val)

    readout_rows = []
    for q in range(nbits):
        delta_q = (new_bits[q] ^ prev_bits[q]) & D
        sol = R_pure.solve(delta_q)
        if sol is None:
            sol = R_full.solve(delta_q)
        if sol is None:
            raise BankHyperplaneRejected(f"Readout bit {q} (word {q//brot} bit {q%brot}) not in span!")
        # Convert expr list into column indices + diagonal old word bit o_{q//brot}_{q%brot}!
        term_set = {col_idx[f"o{q // brot}_{q % brot}"]}
        for expr in sol:
            for tok in expr.split(" ^ "):
                tok = tok.strip()
                if tok and tok != "0":
                    ci = col_idx[tok]
                    if ci in term_set:
                        term_set.remove(ci)
                    else:
                        term_set.add(ci)
        readout_rows.append(dict(word=q // brot, bit=q % brot, terms=sorted(term_set)))

    # Mark all caches to stay live until last feature (H8 standard)
    last_f = len(feats) - 1
    for f in feats:
        if f["kind"] == "cache":
            f["erased_after"] = last_f

    ir = dict(
        nsel=nsel,
        num_addresses=A,
        word_bits=[brot] * J,
        linear_forms=[],
        features=feats,
        readout=dict(columns=all_cols, rows=readout_rows),
        meta=dict(
            slot=slot_k,
            batch_size=J,
            brot=brot,
            n_hi_caches=n_hi_caches,
            n_low_caches=n_low_caches,
            n_mixed_caches=len(plan["caches"]),
            n_products=sum(1 for f in feats if f["kind"] == "product"),
            total_toffolis=len(feats),
        ),
    )
    if not include_pfix:
        ir["meta"]["bank_mu"] = hex(mu_vec) if mu_vec is not None else None
    kmx_text, emit_stats = emit_kmx_general(ir)
    if not include_pfix and emit_stats["qubits"] > 128:
        raise BankHyperplaneRejected(f"Emitted layout needs {emit_stats['qubits']} qubits")
    # Independent exact truth-table forward & reverse check on ALL A addresses!
    verify_kmx_classical(kmx_text, words_all, slot_k, nsel, batch_size=J, brot=brot)
    return ir, kmx_text, emit_stats


def _gf2_reduce_ops(T: list[int], n: int):
    A, I, ops = list(T), [1 << i for i in range(n)], []
    for c in range(n):
        r = next((r for r in range(c, n) if (A[r] >> c) & 1), None)
        if r is None:
            raise SingularReadout("Readout T matrix on word bits is singular!")
        if r != c:
            A[c] ^= A[r]
            I[c] ^= I[r]
            ops.append((c, r))
        for r2 in range(n):
            if r2 != c and (A[r2] >> c) & 1:
                A[r2] ^= A[c]
                I[r2] ^= I[c]
                ops.append((r2, c))
    return ops, I


def _matvec(A: list[int], v: int) -> int:
    return sum(((bin(row & v).count("1") & 1) << j) for j, row in enumerate(A))


def emit_kmx_general(ir: dict) -> tuple[str, dict]:
    """Parameterized kickmix .kmx emitter (exact generalization of loader_emit.py to arbitrary NSEL)."""
    nsel = ir["nsel"]
    cols = ir["readout"]["columns"]
    col = {c: i for i, c in enumerate(cols)}
    widths = ir["word_bits"]
    nb = sum(widths)
    feats = ir["features"]

    def mask_of(txt: str) -> int:
        m = 0
        for t in txt.split(" ^ "):
            t = t.strip()
            if t and t != "0":
                m ^= 1 << col[t]
        return m

    A_in = {f["name"]: (mask_of(f["inputs"][0]), mask_of(f["inputs"][1])) for f in feats}
    fcol = {f["name"]: col[f["name"]] for f in feats}
    rowmask = [sum(1 << j for j in r["terms"]) for r in ir["readout"]["rows"]]

    L: list[str] = []
    cont: dict[str, int] = {}
    sel = [f"q{i}" for i in range(nsel)]
    for i, q in enumerate(sel):
        cont[q] = 1 << (1 + i)
    nq = nsel
    out_wire = []
    hdr = [f"APPEND_TO_REGISTER {x} r0" for x in sel] + ['REGISTER r0 "selection"']
    j = 1 + nsel
    for wi, w in enumerate(widths):
        ws = [f"q{nq + b}" for b in range(w)]
        nq += w
        hdr += [f"APPEND_TO_REGISTER {x} r{wi + 1}" for x in ws] + [f'REGISTER r{wi + 1} "word_{wi}"']
        for x in ws:
            cont[x] = 1 << j
            j += 1
        out_wire += ws
    free: list[str] = []
    peak = nq

    def alloc() -> str:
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

    def op(s: str):
        t = s.split()
        if t[0] == "X":
            cont[t[1]] ^= 1
        elif t[0] == "CX":
            cont[t[2]] ^= cont[t[1]]
        L.append(s)

    def solve_wires(target: int, exclude: set[str]):
        const = target & 1
        target &= ~1
        if not target:
            return [], const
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
        basis = []
        for w, m in cont.items():
            if w in exclude:
                continue
            v, s_, cbit = m & ~1, {w}, m & 1
            for pb, bv, bs, bc in basis:
                if v & pb:
                    v ^= bv
                    s_ ^= bs
                    cbit ^= bc
            if v:
                basis.append((v & -v, v, s_, cbit))
        v, s_, cbit = target, set(), 0
        for pb, bv, bs, bc in basis:
            if v & pb:
                v ^= bv
                s_ ^= bs
                cbit ^= bc
        if v:
            raise UnexpressibleWire(f"Emitter: live wires cannot express form (short {v.bit_count()} terms)")
        return sorted(s_), const ^ cbit

    def build_form(target: int, exclude: set[str], avoid: set[str] = frozenset()):
        ws, const = solve_wires(target, exclude)
        if len(ws) == 1 and not const and ws[0] not in avoid:
            return ws[0], []
        piv = [w for w in ws if w not in avoid]
        if not piv:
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

    def undo(ops: list[str]):
        for s in reversed(ops):
            if not s.startswith("FREE "):
                op(s)
        for s in ops:
            if s.startswith("FREE "):
                w = s.split()[1]
                del cont[w]
                free.append(w)

    def and_op(a: int, b: int, target_wire: str | None, gate_fn):
        tw = {target_wire} if target_wire else set()
        sa, _ = solve_wires(a, tw)
        sb, _ = solve_wires(b, tw)
        if set(sb) <= set(sa) and not (set(sa) <= set(sb)):
            a, b = b, a
            sa, sb = sb, sa
        cb, ub = build_form(b, tw, avoid=set(sa))
        ca, ua = build_form(a, {cb} | tw)
        assert ca != cb, "Both AND inputs landed on one wire"
        L.append(gate_fn(ca, cb))
        undo(ua)
        undo(ub)

    o0 = 1 + nsel
    T_mat = [(rowmask[i] >> o0) & ((1 << nb) - 1) for i in range(nb)]
    t_ops, Tinv = _gf2_reduce_ops(T_mat, nb)

    def pre_wires(c: int) -> list[str]:
        col_bits = sum(((rowmask[i] >> c) & 1) << i for i in range(nb))
        v = _matvec(Tinv, col_bits)
        return [out_wire[i] for i in range(nb) if (v >> i) & 1]

    for c in range(o0):
        for ow in pre_wires(c):
            op(f"X {ow}" if c == 0 else f"CX {sel[c - 1]} {ow}")

    feeds = {f["name"]: pre_wires(fcol[f["name"]]) for f in feats}
    idx = {f["name"]: k for k, f in enumerate(feats)}
    need = {f["name"]: -1 for f in feats}
    for f in feats:
        if f["kind"] == "cache":
            need[f["name"]] = max(f.get("erased_after", len(feats) - 1), idx[f["name"]])
    wire_of: dict[str, str] = {}
    pending: dict[int, list[str]] = {}

    def erase(name: str):
        w = wire_of.pop(name)
        L.append(f"HMR {w} b0")
        cont[w] = 0
        and_op(A_in[name][0], A_in[name][1], None, lambda c1, c2: f"CZ {c1} {c2} if b0")
        del cont[w]
        free.append(w)

    for k, f in enumerate(feats):
        n = f["name"]
        outs = feeds[n]
        if need[n] < 0 and outs:
            w0, rest = outs[0], outs[1:]
            for wi in rest:
                op(f"CX {w0} {wi}")
            and_op(A_in[n][0], A_in[n][1], w0, lambda c1, c2, w0=w0: f"CCX {c1} {c2} {w0}")
            cont[w0] ^= 1 << fcol[n]
            for wi in rest:
                op(f"CX {w0} {wi}")
        else:
            t = alloc()
            and_op(A_in[n][0], A_in[n][1], t, lambda c1, c2, t=t: f"CCX {c1} {c2} {t}")
            cont[t] = 1 << fcol[n]
            wire_of[n] = t
            for ow in outs:
                op(f"CX {t} {ow}")
            pending.setdefault(max(need[n], k), []).append(n)
        for m in sorted(pending.pop(k, []), key=lambda m: -idx[m]):
            erase(m)

    for kk in sorted(pending):
        for m in sorted(pending[kk], key=lambda m: -idx[m]):
            erase(m)

    for i, j in reversed(t_ops):
        op(f"CX {out_wire[j]} {out_wire[i]}")

    assert all(cont[ow] == rowmask[r] for r, ow in enumerate(out_wire)), "Symbolic readout mismatch!"
    stats = dict(
        qubits=peak,
        toffolis=sum(1 for x in L if x.startswith("CCX")),
        cnots=sum(1 for x in L if x.startswith("CX")),
        num_ops=len(L),
    )
    return "\n".join(hdr + L) + "\n", stats


def verify_kmx_classical(kmx_text: str, words_all: np.ndarray, slot_k: int, nsel: int, batch_size: int = 5, brot: int = 7):
    """Exact bit-vector classical forward & reverse simulation on ALL A real addresses (including phase check!)."""
    A = words_all.shape[0]
    n_angles = words_all.shape[1]
    J = batch_size
    nbits = brot * J
    D = (1 << A) - 1
    ops = []
    max_q = 0
    for line in kmx_text.splitlines():
        t = line.split()
        if not t or t[0] in ("APPEND_TO_REGISTER", "REGISTER"):
            continue
        # This emitter uses unconditional reversible data gates and phase-only guards.
        gate = t[0]
        arity = {"X": 1, "CX": 2, "CCX": 3, "HMR": 1, "CZ": 2}.get(gate)
        if arity is None:
            raise ValueError(f"unexpected gate {line}")
        wires = t[1:1 + arity]
        suffix = ["if", "b0"] if gate == "CZ" else ["b0"] if gate == "HMR" else []
        if (len(wires) != arity or len(set(wires)) != arity
                or any(not (q.startswith("q") and q[1:].isdigit()) for q in wires)
                or t[1 + arity:] != suffix):
            raise ValueError(f"invalid emitted gate operands or guard: {line}")
        ops.append(t)
        for tok in wires:
            if tok.startswith("q"):
                max_q = max(max_q, int(tok[1:]) + 1)
    assert max_q <= 128, f"Qubit cap exceeded: {max_q} > 128"

    def get_batch(k_idx: int) -> np.ndarray:
        out = np.zeros((A, J), dtype=np.int64)
        if k_idx < 0:
            return out
        s0 = J * k_idx
        s1 = min(n_angles, s0 + J)
        if s1 > s0:
            out[:, : s1 - s0] = words_all[:, s0:s1]
        return out

    def run_pass(init_words: np.ndarray, expect_words: np.ndarray, label: str):
        val = {f"q{i}": 0 for i in range(max_q)}
        for i in range(nsel):
            val[f"q{i}"] = sum(1 << a for a in range(A) if (a >> i) & 1)
        for w in range(J):
            for b in range(brot):
                qname = f"q{nsel + brot * w + b}"
                col = (init_words[:, w] >> b) & 1
                v = 0
                for a_i in np.flatnonzero(col):
                    v |= 1 << int(a_i)
                val[qname] = v
        # Each overwrite of b0 introduces a fresh measurement outcome. Its phase
        # coefficient must vanish separately, before the next overwrite.
        address_inputs = [val[f"q{i}"] for i in range(nsel)]
        measurement_seen = False
        phase = 0
        for t in ops:
            g = t[0]
            if g == "X":
                val[t[1]] ^= D
            elif g == "CX":
                val[t[2]] ^= val[t[1]]
            elif g == "CCX":
                val[t[3]] ^= val[t[1]] & val[t[2]]
            elif g == "HMR":
                if len(t) != 3 or t[2] != "b0" or phase:
                    raise ValueError(f"{label}: invalid HMR or unpaid preceding phase")
                measurement_seen = True
                phase = val[t[1]]
                val[t[1]] = 0
            elif g == "CZ":
                if not measurement_seen or t[3:] != ["if", "b0"]:
                    raise ValueError(f"{label}: unsupported measurement guard {t}")
                phase ^= val[t[1]] & val[t[2]]
            else:
                raise ValueError(f"Unexpected gate: {t}")
        assert (phase & D) == 0, f"{label}: uncorrected HMR phase on {(phase & D).bit_count()} addresses!"
        if any(val[f"q{i}"] != addr for i, addr in enumerate(address_inputs)):
            raise ValueError(f"{label}: selection register changed")
        # Check workspace clean
        for qi in range(nsel + nbits, max_q):
            assert (val[f"q{qi}"] & D) == 0, f"{label}: dirty workspace q{qi}!"
        # Check output words
        for w in range(J):
            for b in range(brot):
                qname = f"q{nsel + brot * w + b}"
                col = (expect_words[:, w] >> b) & 1
                exp = 0
                for a_i in np.flatnonzero(col):
                    exp |= 1 << int(a_i)
                assert ((val[qname] ^ exp) & D) == 0, f"{label}: word {w} bit {b} mismatch!"

    prev_w = get_batch(slot_k - 1)
    new_w = get_batch(slot_k)
    run_pass(prev_w, new_w, f"k{slot_k} fwd")
    run_pass(new_w, prev_w, f"k{slot_k} rev")


def _compile_slot_lowswap(
    words_all: np.ndarray,
    slot_k: int,
    nsel: int,
    batch_size: int,
    time_limit: float = 90.0,
    seed: int = 0,
    verbose: bool = True,
    brot: int = 7,
):
    """Exact 128-Qubit Low-Cache-Swap Compiler for J=6 when n_hi + n_lo > 75 (e.g. k=0 or unwired J=6)!

    Keeps all (H - 1 - nhi) = 69 high-bank caches live throughout, and cycles the 11 low monomials
    through 3 phases with peak live low caches <= 6 (total workspace <= 75 -> 11 + 42 + 75 = 128 Q!):
      - Phase A (a=10): degree 1..2 low monomials {1,2,4,8, 3,5,6,9,10,12} using lo_3,5,6,9,10,12 (6 lo)
      - Phase B1 (a=3): degree 3..4 monomials {7,11,15} using lo_3 -> lo_7,11,15 (while lo_5,6 stay live -> 6 lo!)
      - Phase B2 (a=2): degree 3 monomials {13,14} using lo_5,6 -> lo_13,14 (4 lo!)
    Zero extra caches, zero bank streaming, exact on all A addresses!
    """
    t0 = time.time()
    A = words_all.shape[0]
    n_angles = words_all.shape[1]
    J = batch_size
    nbits = brot * J
    D = (1 << A) - 1
    H = (A + 15) // 16
    nhi = nsel - 4

    def get_batch(k_idx: int) -> np.ndarray:
        out = np.zeros((A, J), dtype=np.int64)
        if k_idx < 0:
            return out
        s0 = J * k_idx
        s1 = min(n_angles, s0 + J)
        if s1 > s0:
            out[:, : s1 - s0] = words_all[:, s0:s1]
        return out

    prev_w = get_batch(slot_k - 1)
    cur_w = get_batch(slot_k)
    delta = cur_w ^ prev_w

    def table_bits(arr: np.ndarray) -> list[int]:
        out = []
        for w in range(J):
            col = arr[:, w]
            for b in range(brot):
                v = 0
                for a_i in np.flatnonzero((col >> b) & 1):
                    v |= 1 << int(a_i)
                out.append(v)
        return out

    prev_bits = table_bits(prev_w)
    new_bits = table_bits(cur_w)
    xb = [sum(1 << a for a in range(A) if (a >> i) & 1) for i in range(nsel)]
    base_names = ["1"] + [f"x{i}" for i in range(nsel)] + [f"o{w}_{b}" for w in range(J) for b in range(brot)]
    base_tt = [D] + xb + list(prev_bits)

    # Double-center delta bits & pick independent basis (dimension nout <= brot*J)
    bits = ((delta[:, :, None] >> np.arange(brot)) & 1).astype(np.uint8).reshape(A, nbits)
    addr = np.arange(A)
    mixed = bits ^ bits[addr & ~15] ^ bits[addr & 15] ^ bits[0]
    piv: dict[int, int] = {}
    basis_cols: list[int] = []
    for c in range(nbits):
        v = int.from_bytes(np.packbits(mixed[:, c]).tobytes(), "big")
        while v and v.bit_length() in piv:
            v ^= piv[v.bit_length()]
        if v:
            piv[v.bit_length()] = v
            basis_cols.append(c)
    nout = len(basis_cols)

    # Möbius transform on the 4-cube: T_hat[b][M] = XOR_{l subseteq M} T_full[b][l] for M in 1..15!
    T_full = [[0] * 16 for _ in range(H)]
    for a_i in range(A):
        b, l = a_i >> 4, a_i & 15
        wv = 0
        for o, ci in enumerate(basis_cols):
            if mixed[a_i, ci]:
                wv |= 1 << o
        T_full[b][l] = wv
    T_hat = [[0] * 16 for _ in range(H)]
    for b in range(H):
        for M in range(1, 16):
            acc = 0
            for l in range(16):
                if (l & M) == l:
                    acc ^= T_full[b][l]
            T_hat[b][M] = acc

    if verbose:
        print(f"=== Compiling slot k={slot_k} [LOW-SWAP J={J}] (A={A}, sel={nsel}, H={H}, nout={nout}) ===", flush=True)

    # Phase A: M in M_A (10 deg-1..2 monomials) via Stage A (a=10)!
    M_A = [1, 2, 4, 8, 3, 5, 6, 9, 10, 12]
    T_A = []
    for b in range(H):
        row = []
        for o in range(nout):
            v = 0
            for i_m, M in enumerate(M_A):
                if (T_hat[b][M] >> o) & 1:
                    v |= 1 << i_m
            row.append(v)
        T_A.append(row)
    P_A = stage_a_search(T_A, len(M_A), nout, time_limit=time_limit, seed=seed, verbose=verbose)

    # Build IR features in exact live-range order!
    def tt_of(fn) -> int:
        v = 0
        for a_i in range(A):
            if fn(a_i >> 4, a_i & 15):
                v |= 1 << a_i
        return v

    feats: list[dict] = []
    feat_tt: dict[str, int] = {}

    S_bank = BitSolver(D)
    S_bank.add("1", D)
    for i in range(nhi):
        S_bank.add(f"x{4 + i}", xb[4 + i])

    # 1. All 69 high-bank caches (stay live until very end)
    bank_masks = sorted(range(1, H), key=lambda m: (m.bit_count(), m))
    n_hi_caches = 0
    for m in bank_masks:
        if m.bit_count() <= 1:
            continue
        val = tt_of(lambda b, l, m=m: (b & m) == m)
        if S_bank.solve(val) is not None:
            continue
        lsb = m & -m
        parent = m ^ lsb
        b_idx = 4 + lsb.bit_length() - 1
        val_p = tt_of(lambda b, l, p=parent: (b & p) == p)
        fp = S_bank.solve(val_p)
        assert fp is not None
        cname = f"hi_{m}"
        feats.append(dict(name=cname, kind="cache", role="high cache", inputs=[" ^ ".join(fp), f"x{b_idx}"]))
        feat_tt[cname] = val & D
        S_bank.add(cname, val & D)
        n_hi_caches += 1

    def solve_bank_int(mask_b: int) -> list[str]:
        val = tt_of(lambda b, l, mb=mask_b: (mb >> b) & 1)
        sol = S_bank.solve(val)
        assert sol is not None, "Bank mask not in full high-cache span!"
        return sol

    def low_mono_name(m: int) -> str:
        if m == 0:
            return "1"
        if m.bit_count() == 1:
            return f"x{m.bit_length() - 1}"
        return f"lo_{m}"

    def add_lo(m: int, parent: int, bit_idx: int) -> int:
        val = tt_of(lambda b, l, m=m: (l & m) == m)
        cname = f"lo_{m}"
        feats.append(dict(name=cname, kind="cache", role="low cache", inputs=[low_mono_name(parent), f"x{bit_idx}"]))
        feat_tt[cname] = val & D
        return len(feats) - 1

    # 2. Phase A low caches: lo_3, lo_5, lo_6, lo_9, lo_10, lo_12 (6 live -> peak 69 + 6 = 75!)
    idx_lo = {}
    idx_lo[3] = add_lo(3, 1, 1)
    idx_lo[5] = add_lo(5, 1, 2)
    idx_lo[6] = add_lo(6, 2, 2)
    idx_lo[9] = add_lo(9, 1, 3)
    idx_lo[10] = add_lo(10, 2, 3)
    idx_lo[12] = add_lo(12, 4, 3)

    # Emit Phase A products: (A2(b) ^ Y1(l)) & (A1(b) ^ Y2(l))!
    # Wait: (A2 ^ Y1) & (A1 ^ Y2) = A2*A1 ^ A2*Y2 ^ A1*Y1 ^ Y1*Y2 -> mixed part is A1*Y1 ^ A2*Y2 (matches Stage A!).
    lo_tt_map = {m: tt_of(lambda b, l, m=m: (l & m) == m) for m in range(1, 16)}
    p_cnt = 0
    for p in P_A:
        f_a1 = solve_bank_int(p["A1"])
        f_a2 = solve_bank_int(p["A2"]) if p["y2"] else []
        ly1 = [low_mono_name(M_A[i]) for i in range(len(M_A)) if (p["y1"] >> i) & 1]
        ly2 = [low_mono_name(M_A[i]) for i in range(len(M_A)) if (p["y2"] >> i) & 1] if p["y2"] else []
        u_toks = f_a2 + ly1
        v_toks = f_a1 + ly2
        vu = tt_of(lambda b, l, a2=p["A2"] if p["y2"] else 0: (a2 >> b) & 1)
        for i in range(len(M_A)):
            if (p["y1"] >> i) & 1:
                vu ^= lo_tt_map[M_A[i]]
        vv = tt_of(lambda b, l, a1=p["A1"]: (a1 >> b) & 1)
        if p["y2"]:
            for i in range(len(M_A)):
                if (p["y2"] >> i) & 1:
                    vv ^= lo_tt_map[M_A[i]]
        pname = f"pA_{p_cnt}"
        feats.append(dict(name=pname, kind="product", role="product",
                          inputs=[" ^ ".join(u_toks) if u_toks else "0", " ^ ".join(v_toks) if v_toks else "0"]))
        feat_tt[pname] = (vu & vv) & D
        p_cnt += 1

    last_A = len(feats) - 1
    for m_drop in (9, 10, 12):
        feats[idx_lo[m_drop]]["erased_after"] = last_A

    # 3. Phase B1: build lo_7, lo_11, lo_15 from lo_3 (while lo_3, lo_5, lo_6 live -> 6 lo live!)
    idx_lo[7] = add_lo(7, 3, 2)
    idx_lo[11] = add_lo(11, 3, 3)
    idx_lo[15] = add_lo(15, 7, 3)

    # Exact closed-form 1.5*nout products for 3 monomials {7, 11, 15} (3 prods per pair of outputs!)
    def add_mono_prod(name_p: str, b1_int: int, m1: int, b2_int: int, m2: int):
        # (b1 ^ m2) & (b2 ^ m1) = b1*b2 ^ b1*m1 ^ b2*m2 ^ m1*m2
        u_toks = (solve_bank_int(b1_int) if b1_int else []) + ([low_mono_name(m2)] if m2 else [])
        v_toks = (solve_bank_int(b2_int) if b2_int else []) + ([low_mono_name(m1)] if m1 else [])
        vu = (tt_of(lambda b, l, bi=b1_int: (bi >> b) & 1) if b1_int else 0) ^ (lo_tt_map[m2] if m2 else 0)
        vv = (tt_of(lambda b, l, bi=b2_int: (bi >> b) & 1) if b2_int else 0) ^ (lo_tt_map[m1] if m1 else 0)
        feats.append(dict(name=name_p, kind="product", role="product",
                          inputs=[" ^ ".join(u_toks) if u_toks else "0", " ^ ".join(v_toks) if v_toks else "0"]))
        feat_tt[name_p] = (vu & vv) & D

    def bmask_of(M: int, o: int) -> int:
        return sum((((T_hat[b][M] >> o) & 1) << b) for b in range(H))

    o_i = 0
    b1_cnt = 0
    while o_i + 1 < nout:
        o1, o2 = o_i, o_i + 1
        a11, a12, a13 = bmask_of(7, o1), bmask_of(11, o1), bmask_of(15, o1)
        a21, a22, a23 = bmask_of(7, o2), bmask_of(11, o2), bmask_of(15, o2)
        # P3 (shared {o1, o2}): a21*m7 ^ a12*m11
        add_mono_prod(f"pB1_{b1_cnt}", a21, 7, a12, 11); b1_cnt += 1
        # P1 (o1): (a11^a21)*m7 ^ a13*m15
        add_mono_prod(f"pB1_{b1_cnt}", a11 ^ a21, 7, a13, 15); b1_cnt += 1
        # P2 (o2): (a22^a12)*m11 ^ a23*m15
        add_mono_prod(f"pB1_{b1_cnt}", a22 ^ a12, 11, a23, 15); b1_cnt += 1
        o_i += 2
    if o_i < nout:
        a11, a12, a13 = bmask_of(7, o_i), bmask_of(11, o_i), bmask_of(15, o_i)
        add_mono_prod(f"pB1_{b1_cnt}", a11, 7, a12, 11); b1_cnt += 1
        add_mono_prod(f"pB1_{b1_cnt}", a13, 15, 0, 0); b1_cnt += 1

    last_B1 = len(feats) - 1
    for m_drop in (15, 11, 7, 3):
        feats[idx_lo[m_drop]]["erased_after"] = last_B1

    # 4. Phase B2: build lo_13 from lo_5 and lo_14 from lo_6 (4 lo live!) -> 1 prod/output!
    idx_lo[13] = add_lo(13, 5, 3)
    idx_lo[14] = add_lo(14, 6, 3)
    for o in range(nout):
        add_mono_prod(f"pB2_{o}", bmask_of(13, o), 13, bmask_of(14, o), 14)

    last_all = len(feats) - 1
    for f in feats:
        if f["kind"] == "cache" and "erased_after" not in f:
            f["erased_after"] = last_all

    # 5. Solve all nbits readout rows over [1, x, features]!
    all_cols = base_names + [f["name"] for f in feats]
    col_idx = {name: idx for idx, name in enumerate(all_cols)}
    R_pure = BitSolver(D)
    R_pure.add("1", D)
    for i in range(nsel):
        R_pure.add(f"x{i}", xb[i])
    for f in feats:
        R_pure.add(f["name"], feat_tt[f["name"]])

    readout_rows = []
    for q in range(nbits):
        delta_q = (new_bits[q] ^ prev_bits[q]) & D
        sol = R_pure.solve(delta_q)
        assert sol is not None, f"Low-swap readout bit {q} not in span!"
        term_set = {col_idx[f"o{q // brot}_{q % brot}"]}
        for expr in sol:
            for tok in expr.split(" ^ "):
                tok = tok.strip()
                if tok and tok != "0":
                    ci = col_idx[tok]
                    if ci in term_set:
                        term_set.remove(ci)
                    else:
                        term_set.add(ci)
        readout_rows.append(dict(word=q // brot, bit=q % brot, terms=sorted(term_set)))

    ir = dict(
        nsel=nsel,
        num_addresses=A,
        word_bits=[brot] * J,
        linear_forms=[],
        features=feats,
        readout=dict(columns=all_cols, rows=readout_rows),
        meta=dict(
            slot=slot_k,
            batch_size=J,
            mode="low_swap",
            n_hi_caches=n_hi_caches,
            n_low_caches=11,
            n_mixed_caches=0,
            n_products=sum(1 for f in feats if f["kind"] == "product"),
            total_toffolis=len(feats),
        ),
    )
    kmx_text, stats = emit_kmx_general(ir)
    verify_kmx_classical(kmx_text, words_all, slot_k, nsel, batch_size=J, brot=brot)
    if verbose:
        print(f"  >>> VERIFIED k={slot_k} [LOW-SWAP J={J}] in {time.time()-t0:.1f}s: Toffolis={stats['toffolis']} "
              f"(hi={n_hi_caches} lo=11 mix=0 prod={ir['meta']['n_products']}), Q={stats['qubits']} <= 128, ops={stats['num_ops']} <<<", flush=True)
    return ir, kmx_text, stats


# ---------------------------------------------------------------------------
# End-to-End Compilation Driver for One Slot
# ---------------------------------------------------------------------------
def compile_slot(
    words_all: np.ndarray,
    slot_k: int,
    special_cols: list[int] | None = None,
    max_classes: list[int] | None = None,
    time_limit: float = 90.0,
    seed: int = 0,
    verbose: bool = True,
    batch_size: int = 5,
    brot: int = 7,
    *,
    stage_b_solver=None,
    plan_emitter=None,
):
    A = words_all.shape[0]
    n_angles = words_all.shape[1]
    J = batch_size
    nbits = brot * J
    nsel = (A - 1).bit_length()
    H = (A + 15) // 16
    nhi = nsel - 4

    def get_batch(k_idx: int) -> np.ndarray:
        out = np.zeros((A, J), dtype=np.int64)
        if k_idx < 0:
            return out
        s0 = J * k_idx
        s1 = min(n_angles, s0 + J)
        if s1 > s0:
            out[:, : s1 - s0] = words_all[:, s0:s1]
        return out

    prev_w = get_batch(slot_k - 1)
    cur_w = get_batch(slot_k)
    delta = cur_w ^ prev_w

    # Compute exact n_low_actual by checking how many deg>=2 low monomials are outside inv_combos!
    D = (1 << A) - 1
    xb = [sum(1 << a for a in range(A) if (a >> i) & 1) for i in range(nsel)]
    S_chk = BitSolver(D)
    S_chk.add("1", D)
    for i in range(nsel):
        S_chk.add(f"x{i}", xb[i])
    prev_b = [sum(1 << int(a_i) for a_i in np.flatnonzero((prev_w[:, w] >> b) & 1)) for w in range(J) for b in range(brot)]
    new_b = [sum(1 << int(a_i) for a_i in np.flatnonzero((cur_w[:, w] >> b) & 1)) for w in range(J) for b in range(brot)]
    piv_d: dict[int, tuple[int, int]] = {}
    for q in range(nbits):
        v = (prev_b[q] ^ new_b[q]) & D
        c = 1 << q
        while v:
            h = v.bit_length() - 1
            if h not in piv_d:
                piv_d[h] = (v, c)
                break
            pv, pc = piv_d[h]
            v ^= pv
            c ^= pc
        if v == 0:
            val = 0
            for i in range(nbits):
                if (c >> i) & 1:
                    val ^= prev_b[i]
            S_chk.add(f"inv_{q}", val & D)
    n_low_actual = 0
    for m in sorted(range(1, 16), key=lambda m: (m.bit_count(), m)):
        if m.bit_count() <= 1:
            continue
        val_m = sum(1 << a_i for a_i in range(A) if ((a_i & 15) & m) == m)
        if S_chk.solve(val_m) is None:
            S_chk.add(f"lo_{m}", val_m)
            n_low_actual += 1

    ws_budget = 128 - nsel - nbits
    n_hi_full = max(0, H - 1 - nhi)
    if n_hi_full + n_low_actual > ws_budget:
        if n_hi_full + 6 <= ws_budget:
            return _compile_slot_lowswap(
                words_all, slot_k, nsel=nsel, batch_size=J,
                time_limit=time_limit, seed=seed, verbose=verbose, brot=brot,
            )
        raise RuntimeError(f"Slot k={slot_k} J={J}: n_hi={n_hi_full} + 6 > ws_budget={ws_budget}!")

    # Extract nbits raw bits over A addresses, double-center modulo pure bank & pure low!
    bits = ((delta[:, :, None] >> np.arange(brot)) & 1).astype(np.uint8).reshape(A, nbits)
    addr = np.arange(A)
    mixed = bits ^ bits[addr & ~15] ^ bits[addr & 15] ^ bits[0]

    # Pick independent basis of mixed output bits (dimension d_m <= nbits), splitting out
    # any linear combinations supported ONLY on banks 1..4 (1-body frozen rows a=16..79 -> 2 T/output exact!)
    def _bitint(col_arr: np.ndarray) -> int:
        return int.from_bytes(np.packbits(col_arr).tobytes(), "big")

    full_vecs = [_bitint(mixed[:, c]) for c in range(nbits)]
    # Check if there are sparse linear combinations zero on banks >= 5 (a >= 80)!
    sparse_vecs: list[int] = []
    basis_cols: list[int] = []
    if A > 80 and nsel == 11:
        tail_piv: dict[int, tuple[int, int]] = {}  # bit -> (tail_vec, full_vec)
        sparse_piv: dict[int, int] = {}
        for c in range(nbits):
            tv = _bitint(mixed[80:, c])
            fv = full_vecs[c]
            while tv and tv.bit_length() in tail_piv:
                pt, pf = tail_piv[tv.bit_length()]
                tv ^= pt
                fv ^= pf
            if tv:
                tail_piv[tv.bit_length()] = (tv, fv)
                basis_cols.append(c)
            elif fv:
                # fv is nonzero ONLY on a < 80 (banks 1..4 since bank 0 is double-centered to 0)!
                sv = fv
                while sv and sv.bit_length() in sparse_piv:
                    sv ^= sparse_piv[sv.bit_length()]
                if sv:
                    sparse_piv[sv.bit_length()] = sv
                    sparse_vecs.append(fv)
    else:
        piv: dict[int, int] = {}
        for c in range(nbits):
            v = full_vecs[c]
            while v and v.bit_length() in piv:
                v ^= piv[v.bit_length()]
            if v:
                piv[v.bit_length()] = v
                basis_cols.append(c)
    nout = len(basis_cols)
    if verbose and sparse_vecs:
        print(f"  [1-Body Frozen Split] m_total={nout + len(sparse_vecs)} -> m_core={nout} + d_sparse(b=1..4)={len(sparse_vecs)} ({2*len(sparse_vecs)} T exact!)", flush=True)

    # Build T_full[b][l] = nout-bit int for b in 0..H-1, l in 0..15 (0 for padded cells >= A)
    T_full = [[0] * 16 for _ in range(H)]
    for a_i in range(A):
        b, l = a_i >> 4, a_i & 15
        w_val = 0
        for o, ci in enumerate(basis_cols):
            if mixed[a_i, ci]:
                w_val |= 1 << o
        T_full[b][l] = w_val

    # Choose default special_cols / max_classes / bank-hyperplane mode based on (nsel, H, J, n_low_actual)!
    spare = ws_budget - n_hi_full - n_low_actual
    if nsel == 11:
        if special_cols is None:
            if spare >= 7:
                special_cols = [7, 14]
                max_classes = [5, 5] if max_classes is None else max_classes
            elif spare >= 2:
                special_cols = [14]
                max_classes = [min(5, spare + 1)] if max_classes is None else max_classes
            else:
                special_cols = []
                max_classes = []
        elif max_classes is None:
            if not special_cols:
                max_classes = []
            else:
                per = max(2, (spare + 1) // len(special_cols) + 1)
                max_classes = [per] * len(special_cols)
        n_mix_max = sum(mc - 1 for mc in max_classes)
        use_hp = (n_mix_max > spare)
    else:  # nsel == 10 (H <= 64)
        use_hp = False
        if special_cols is None:
            if spare >= 20:
                special_cols = [7, 11, 13, 14]
                max_classes = [6, 6, 6, 6]
            elif spare >= 15:
                special_cols = [7, 11, 14]
                max_classes = [6, 6, 6]
            elif spare >= 8:
                special_cols = [7, 14]
                max_classes = [5, 5]
            elif spare >= 2:
                special_cols = [14]
                max_classes = [min(5, spare + 1)]
            else:
                special_cols = []
                max_classes = []
        elif max_classes is None:
            if not special_cols:
                max_classes = []
            else:
                per = max(2, spare // len(special_cols) + 1)
                max_classes = [per] * len(special_cols)

    reg_cols = [l for l in range(1, 16) if l not in special_cols]
    a_reg = len(reg_cols)
    # Build T_reg[b][o] = a_reg-bit int over banks 0..H-1 (excluding bank 0 which is 0 after double-centering -> NR = H - 1)
    # Note: keep banks 0..H-1 indexed directly (bank 0 is all zeros so it adds 0 to dim(W)!)
    T_reg = []
    for b in range(H):
        row = []
        for o in range(nout):
            v = 0
            for idx_r, l in enumerate(reg_cols):
                if (T_full[b][l] >> o) & 1:
                    v |= 1 << idx_r
            row.append(v)
        T_reg.append(row)

    if verbose:
        print(f"=== Compiling slot k={slot_k} [J={J}] (A={A}, sel={nsel}, H={H}, nout={nout}, n_lo={n_low_actual}, "
              f"special={special_cols}, max_cls={max_classes}, a_reg={a_reg}, hp={use_hp}) ===", flush=True)

    t0 = time.time()
    P_stageA = stage_a_search(T_reg, a_reg, nout, time_limit=time_limit * 0.65, seed=seed, verbose=verbose)
    solve_special = stage_b_solve if stage_b_solver is None else stage_b_solver
    plan = solve_special(
        P_stageA, T_full, H, A, nout, special_cols, max_classes,
        time_limit=time_limit * 0.35, seed=seed + 100, verbose=verbose,
    )
    # Append exact 2-Toffoli bank-disjoint paired products for each 1-body-only (b=1..4) sparse output vector!
    if sparse_vecs:
        nbytes = (A + 7) // 8
        for sv_idx, fv in enumerate(sparse_vecs):
            raw_bits = np.unpackbits(np.frombuffer(fv.to_bytes(nbytes, "big"), dtype=np.uint8))[:A]
            Lb = [[int(raw_bits[b * 16 + l]) for l in range(16)] for b in range(5)]
            if any(Lb[1]) or any(Lb[2]):
                u12 = [[(1 if b == 1 else 0) ^ Lb[2][l] for l in range(16)] for b in range(H)]
                v12 = [[(1 if b == 2 else 0) ^ Lb[1][l] for l in range(16)] for b in range(H)]
                plan["prods"].append(dict(mask=0, u=u12, v=v12, kind="sparse1b"))
            if any(Lb[3]) or any(Lb[4]):
                u34 = [[(1 if b == 3 else 0) ^ Lb[4][l] for l in range(16)] for b in range(H)]
                v34 = [[(1 if b == 4 else 0) ^ Lb[3][l] for l in range(16)] for b in range(H)]
                plan["prods"].append(dict(mask=0, u=u34, v=v34, kind="sparse1b"))
    emit_plan = build_ir_and_emit if plan_emitter is None else plan_emitter
    ir, kmx_text, stats = emit_plan(words_all, slot_k, plan, nsel=nsel, use_hyperplane_bank=use_hp, batch_size=J, brot=brot)
    if verbose:
        print(f"  >>> VERIFIED k={slot_k} [J={J}] in {time.time()-t0:.1f}s: Toffolis={stats['toffolis']} "
              f"(hi={ir['meta']['n_hi_caches']} lo={ir['meta']['n_low_caches']} mix={ir['meta']['n_mixed_caches']} "
              f"prod={ir['meta']['n_products']}), Q={stats['qubits']} <= 128, ops={stats['num_ops']} <<<", flush=True)
    return ir, kmx_text, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz", required=True, help="Path to submission.npz or v91_diag.npz containing angle_words")
    ap.add_argument("--slot", type=int, required=True, help="Batch slot k in 0..K-1")
    ap.add_argument("--out-dir", required=True, help="Output directory for angle_k_<slot>.kmx and summary JSON")
    ap.add_argument("--batch-size", type=int, default=5, help="Batch size J (default 5; e.g. 6 for K=13)")
    ap.add_argument("--brot", type=int, default=7, help="Angle bit width brot (default 7; e.g. 6)")
    ap.add_argument("--time-limit", type=float, default=90.0)
    ap.add_argument("--special-cols", type=str, default="", help="Comma-separated special low cols, e.g. 7,14")
    ap.add_argument("--max-classes", type=str, default="", help="Comma-separated max classes per special col")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with np.load(args.npz, allow_pickle=False) as d:
        words = d["angle_words"].astype(np.int64)

    sc = [int(x) for x in args.special_cols.split(",") if x] if args.special_cols else None
    mc = [int(x) for x in args.max_classes.split(",") if x] if args.max_classes else None
    ir, kmx_text, stats = compile_slot(
        words, args.slot, special_cols=sc, max_classes=mc,
        time_limit=args.time_limit, seed=args.seed, batch_size=args.batch_size, brot=args.brot,
    )
    (out / f"angle_k_{args.slot}.kmx").write_text(kmx_text)
    (out / f"angle_k_{args.slot}.meta.json").write_text(json.dumps({**ir["meta"], **stats}, indent=2))


if __name__ == "__main__":
    main()
