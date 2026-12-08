"""V91 equation planting and physical certification. Run the search on Kaggle CPU."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import reduce
import json
import os
from operator import xor
from pathlib import Path
import random
import sys


class Miss(Exception):
    """A bounded proposal did not produce a witness."""


def ids(x):
    while x:
        bit = x & -x
        yield bit.bit_length() - 1
        x ^= bit


def combo(v, cols):
    return reduce(xor, (cols[i] for i in ids(v)), 0)


def dot(x, y):
    return (x & y).bit_count() & 1


def independent(values):
    s = H.Span()
    return [x for x in values if s.add(x)]


def pack(v, positions, stride):
    return sum(v << (i * stride) for i in ids(positions))


def word_at(words, addr, start):
    if start < 0:
        return 0
    return sum(int(x) << (7 * i) for i, x in enumerate(words[addr, start : start + 5]))


def project(x, forms):
    return sum(dot(x, u) << i for i, u in enumerate(forms))


def representation(cols, goal):
    tr = H.Tracked()
    for v in cols:
        tr.add(v)
    rem, coeff = tr.reduce(goal)
    if rem:
        raise Miss("span membership failed")
    return coeff


def make_grid(words, k, codec=None):
    raw = [word_at(words, a, 5 * k) ^ word_at(words, a, 5 * k - 5) for a in range(len(words))]
    mixed = [x ^ raw[a & ~15] ^ raw[a & 15] ^ raw[0] for a, x in enumerate(raw)]
    if codec is None:
        codec = H.Tracked()
        for v in independent(mixed):
            codec.add(v)
    grid = [[0] * 16 for _ in range(77)]
    for a, v in enumerate(mixed):
        rem, c = codec.reduce(v)
        if rem:
            raise AssertionError("edit escaped the physical mixed span")
        grid[a // 16][a % 16] = c
    return grid, codec


def word_moves(mask, codec, b, low):
    a = 16 * b + low
    if b == 0 or a >= len(mask):
        return []
    # Intersect the full four-bit-per-dead-word space with the physical
    # mixed-output span. Includes combinations when a single bit lies outside.
    cols = [d << (7 * j) for j in range(5) if mask[a, j] for d in (4, 8, 16, 96)]
    tr = H.Tracked()
    for p in independent([v for v, c in codec.piv.values()]):
        tr.add(p)
    n = tr.n
    out = []
    for i, v in enumerate(cols):
        r, c = tr.reduce(v)
        if not r:
            phys = combo((1 << i) ^ (c >> n), cols)
            out.append((codec.reduce(phys)[1], phys))
        tr.add(v)
    return out


class Bank:
    def __init__(self, tensor, moves):
        self.value = tensor
        self.moves = moves  # (tensor delta, low, physical word XOR)
        self.free = [(m[0], 1 << i) for i, m in enumerate(moves)]
        self.point = 0

    def impose(self, phi, rhs):
        delta = dot(self.value, phi) ^ rhs
        hit = next((i for i, (v, _) in enumerate(self.free) if dot(v, phi)), None)
        if hit is None:
            if delta:
                raise AssertionError("inconsistent committed bank equation")
            return
        col, tag = self.free.pop(hit)
        if delta:
            self.value ^= col
            self.point ^= tag
        self.free = [(v ^ col, t ^ tag) if dot(v, phi) else (v, t) for v, t in self.free]


def make_banks(grid, codec, mask, reg):
    d = codec.n
    banks = []
    for b in range(76):
        row = sum(grid[b][l] << (i * d) for i, l in enumerate(reg))
        moves = []
        for l in [0, *reg]:
            support = 8191 if l == 0 else 1 << reg.index(l)
            moves.extend((pack(c, support, d), l, w) for c, w in word_moves(mask, codec, b, l))
        banks.append(Bank(row, moves))
    return banks


def assemble_column(banks, phi):
    return sum(dot(b.value, phi) << i for i, b in enumerate(banks))


def feed(P, f):
    return [H._prod_fvec(p, f) & ((1 << 76) - 1) for p in P]


def try_relation(banks, parts, knobs, admissible, rng, draws):
    """Choose tensor relation components and global feed bits; bank edits stay local.

    parts[i] holds (tensor dual, known prefix contribution on 76 banks).
    knobs are the 76-bank columns of the unfixed prefix feed parameters.
    """
    m = len(parts)
    phis, known = zip(*parts)
    targets = [assemble_column(banks, p) ^ v for p, v in parts]
    pinned = [i for i, b in enumerate(banks) if all(not dot(v, p) for v, _ in b.free for p in phis)]
    allcols = targets + list(knobs)
    tests = [sum(((c >> i) & 1) << j for j, c in enumerate(allcols)) for i in pinned]
    proj = (1 << m) - 1
    possible = independent([x & proj for x in H.nullspace(tests, len(allcols))])
    if not possible:
        raise Miss("no candidate output relation on the fixed banks")
    for trial in range(draws):
        if trial < 2 * len(possible) and trial % 2 == 0:
            sel = possible[trial // 2]
        else:
            sel = combo(rng.getrandbits(len(possible)), possible)
        if not admissible(sel):
            continue
        phi = combo(sel, phis)
        need = combo(sel, targets)
        must = sum((not any(dot(v, phi) for v, _ in b.free)) << i for i, b in enumerate(banks))
        try:
            adjust = representation([v & must for v in knobs], need & must)
        except Miss:
            continue
        rhs = combo(sel, known) ^ combo(adjust, knobs)
        for i, b in enumerate(banks):
            b.impose(phi, (rhs >> i) & 1)
        return sel, adjust
    raise Miss("bank consistency or flag independence")


def rank_add(flag, us):
    return len(independent(flag + us)) == len(flag) + len(us)


def compute_dual_lanes(lane_codes, d):
    """Return dual_lanes[j] (len(lane_codes[j]) dual functionals u in F_2^d) biorthogonal to all lane_codes.

    For every j, j' and bit indices r, s: dot(dual_lanes[j][r], lane_codes[j'][s]) == int(j == j' and r == s).
    """
    primal = [c for xs in lane_codes for c in xs]
    # Complete primal to a full d-dim basis of F_2^d
    sp = H.Span()
    basis = []
    for c in primal:
        assert sp.add(c), "lane_codes not linearly independent"
        basis.append(c)
    for bit in range(d):
        if sp.add(1 << bit):
            basis.append(1 << bit)
    assert len(basis) == d
    # Find dual basis: for each i in 0..len(primal)-1, u_i satisfies dot(u_i, basis[k]) == (k == i)
    dual_all = []
    for i in range(len(primal)):
        others = [basis[k] for k in range(d) if k != i]
        ns = H.nullspace(others, d)
        assert len(ns) == 1 and dot(ns[0], basis[i]) == 1
        dual_all.append(ns[0])
    out = []
    pos = 0
    for xs in lane_codes:
        out.append(dual_all[pos : pos + len(xs)])
        pos += len(xs)
    return out


def rref_killed(killed_list):
    """Return (keep, rref_pivots) in RREF over F_2^13 for 0, 1, or more killed low functionals."""
    if isinstance(killed_list, int):
        killed_list = [killed_list] if killed_list else []
    piv = {}
    for v in killed_list:
        v = int(v)
        while v:
            h = v.bit_length() - 1
            if h not in piv:
                piv[h] = v
                break
            v ^= piv[h]
    for h in sorted(piv):
        for h2 in list(piv):
            if h2 > h and ((piv[h2] >> h) & 1):
                piv[h2] ^= piv[h]
    pbits = sorted(piv, reverse=True)
    keep = [i for i in range(13) if i not in piv]
    return keep, [(h, piv[h]) for h in pbits]


def first_block(banks, d, width, sizes, lane_codes, rng, draws, screen, require_four, trial):
    """Bit-slice reservation tailored to proven B2 + B3 feasibility:
      - w2 == 7 (e.g. (8,7,8)): 1+2+1 split (B1: 5 bits; B2: 10..11 bits; B3: 4..5 bits untouched -> mv_b3~256!)
      - w2 == 8 (e.g. (8,8,7), (7,8,8), (8,8,8)): 1+3 split (B1: 4..5 bits; B2: 14..15 bits; B3: 0..2 bits + full-rank-75 f3 scan!)
    """
    full_lanes = [j for j, xs in enumerate(lane_codes) if len(xs) == 4]
    n_b1 = d - 20
    if len(full_lanes) == 5 and len(sizes) == 3 and n_b1 >= 0:
        w1, w2, w3 = sizes
        perm = [rng.sample([0, 1, 2, 3], 4) for _ in range(5)]
        if w2 == 7:
            # Proven locally: B2(w=7) reliably passes fit_prefix with 11..13 bits (codim 4..6), leaving 2..4 lane bits (mv_b3~100..205) untouched for B3!
            b2_bits = [(j, perm[j][r]) for j in range(5) for r in (1, 2)]
            b3_bits = [(j, perm[j][3]) for j in range(5)]
            n_move = [2, 3, 1][trial % 3]  # 12+3, 13+2, 11+4
            for _ in range(n_move):
                b2_bits.append(b3_bits.pop(rng.randrange(len(b3_bits))))
            blind = [lane_codes[j][r] for j, r in (b2_bits + b3_bits)]
            reserved_spec = ("split3", b2_bits, b3_bits)
        else:
            # w2 == 8: B2 needs 14..15 reserved bits (codim >= 6) so every nonzero dual touches multiple lanes!
            if w1 == 7 and n_b1 == 3 and trial % 3 == 0:
                # 4 lane bits for B1 (dim V1 = 7), 14 for B2, 2 untouched for B3
                order = rng.sample(range(5), 5)
                j_omit = order[0]
                b2_bits = [(j_omit, perm[j_omit][0]), (j_omit, perm[j_omit][1])]
                b3_bits = [(j_omit, perm[j_omit][2]), (j_omit, perm[j_omit][3])]
                for j in order[1:]:
                    b2_bits.extend([(j, perm[j][1]), (j, perm[j][2]), (j, perm[j][3])])
            elif trial % 3 == 1:
                # 5 for B1, 14 for B2, 1 untouched for B3
                b2_bits = [(j, perm[j][r]) for j in range(5) for r in (1, 2, 3)]
                b3_bits = [b2_bits.pop(rng.randrange(len(b2_bits)))]
            else:
                # Classic 1+3: 5 for B1, 15 for B2, 0 for B3 (relies on rank-75 f3 scan!)
                b2_bits = [(j, perm[j][r]) for j in range(5) for r in (1, 2, 3)]
                b3_bits = []
            blind = [lane_codes[j][r] for j, r in (b2_bits + b3_bits)]
            reserved_spec = ("split3", b2_bits, b3_bits)
    else:
        blind = []
        reserved_spec = ("none", [], [])
    V = H.nullspace(blind, d)
    if len(V) < width:
        raise Miss("first block wider than selected dual space")
    flag, core, witness = [], [], []
    # Light rank-1 + rank-2 planting in Block 1 (free bits across 58..71/75 banks)
    try_plant = require_four or (trial % 4 != 3)
    if try_plant and screen:
        dense_odd = [f for n, f in screen if n >= 1 and (f.bit_count() & 1) and f.bit_count() >= 9]
        eligible = dense_odd if dense_odd else [f for n, f in screen if n >= 1]
        if eligible:
            f0 = 0x1FFF if (trial % 3 == 0 and 0x1FFF in eligible) else rng.choice(eligible[:40] if len(eligible) > 40 else eligible)
            all_dense = [x for x in range(1, 8192) if x.bit_count() >= 9 and (x.bit_count() & 1)]
            n1 = 1 if width == 7 else 2
            n2 = 1 if width == 7 else 2
            for typ in range(n1 + n2):
                if typ < n1:
                    spaces = [V]
                    lows_choices = [[f0]] + [[rng.choice(eligible[:40] if len(eligible) > 40 else eligible)] for _ in range(3)]
                else:
                    spaces = [V, V] if len(flag) + 2 <= width else [flag[:], V]
                    lows_choices = [rng.sample(all_dense, 2) for _ in range(5)]
                for lows in lows_choices:
                    parts = [(pack(u, z, d), 0) for pspace, z in zip(spaces, lows) for u in pspace]

                    def decode(sel):
                        us = []
                        for pspace in spaces:
                            us.append(combo(sel & ((1 << len(pspace)) - 1), pspace))
                            sel >>= len(pspace)
                        return us

                    def valid(sel):
                        us = decode(sel)
                        if len(us) == 2:
                            previous = [u for lws, pair in witness if len(lws) == 2 for u in pair]
                            if not rank_add(previous, us):
                                return False
                        return len(independent(us)) == len(us) and len(independent(flag + us)) == min(
                            width, len(flag) + len(us)
                        )

                    try:
                        sel, _ = try_relation(banks, parts, [], valid, rng, min(draws, 60))
                    except Miss:
                        continue
                    us = decode(sel)
                    flag = independent(flag + us)
                    witness.append((lows, us))
                    break
    candidates = V[:]
    rng.shuffle(candidates)
    flag = independent(flag + candidates)[:width]
    for lows, us in witness:
        coeffs = [representation(flag, u) for u in us]
        core.append(reduce(xor, (pack(z, c, 13) for c, z in zip(coeffs, lows)), 0))
    if len(independent(core)) != len(core):
        raise Miss("dependent block-one core")
    return flag, core, witness, reserved_spec


def cells_of_group(banks, flag, P, start, d, keep):
    rows = []
    for i, b in enumerate(banks):
        row = [sum(dot(b.value, u << (l * d)) << j for j, l in enumerate(keep)) for u in flag]
        for p in P:
            y = H._prod_cvec(p, i)
            cut = sum(((y >> l) & 1) << j for j, l in enumerate(keep))
            for q in ids(p["mask"] >> start):
                if q < len(flag):
                    row[q] ^= cut
        rows.append(row)
    return rows


def do_cover(rows, keep, killed, core, group, start, P, rng, seconds, target_e):
    a, b = len(keep), len(rows[0])
    S = H.SwapSearch(rows, a, b, seed=rng.randrange(1 << 30))
    if any(dot(phi, w) for phi in core for w in S.wb):
        raise AssertionError("declared core is outside the annihilator")
    _, killed_rref = rref_killed(killed)

    def lift(y):
        v = sum(((y >> i) & 1) << q for i, q in enumerate(keep))
        for pbit, vec in killed_rref:
            if dot(v, vec):
                v ^= 1 << pbit
        return v

    e_hi = min(len(S.perp), max(len(core), target_e))
    e_cands = list(dict.fromkeys(max(len(core), e_hi - i) for i in range(7)))
    best = None
    for idx_e, e in enumerate(e_cands):
        initial = S.rand_sub(e, core=core)
        secs_e = max(1.2, seconds / (6.0 if idx_e < 2 else 4.2))
        key, phis, _ = S.run(
            initial, secs=secs_e, target=(a * b - e + 1) // 2, ncore=len(core)
        )
        if key[0]:
            continue
        cover = H.explicit_cover(S.G, phis, S.rng, restarts=90)
        if not cover:
            continue
        # The bundled coverer can fall back to unrestricted singles.
        # Reject any fallback violating the core and check real bank membership.
        if any(dot(p, S.G.feat(y, s)) for y1, y2, s in cover for y in (y1, y2) for p in core):
            continue
        # Skip severely bloated single-heavy fallbacks (keep <= 4 singles)
        n_sing = sum(not y for _, y, _ in cover)
        if n_sing > 4:
            continue
        coeff = H.solve_bank_coeffs(S.G, cover, S.wv)
        if best is None or len(cover) < len(best[1]):
            best = e, cover, coeff
            # Since e decreases monotonically, first clean cover (<=1 single) is optimal!
            if n_sing <= 1:
                break
    if best is None:
        raise Miss("no admissible explicit cover")
    e, cover, coeff = best
    for (x, y, s), (c1, c2) in zip(cover, coeff):
        P.append(dict(y1=lift(x), y2=lift(y), A1=c1, A2=c2, mask=s << start, grp=group))
    return dict(
        e=e,
        row_rank=len(S.wb),
        planes=sum(bool(y) for _, y, _ in cover),
        singles=sum(not y for _, y, _ in cover),
        core=core,
    )


def extend_pairs(banks, d, new, P, start, killed, keep, zs, rng, draws, nrel):
    width = len(new)
    a = len(keep)
    killed_list = [killed] if isinstance(killed, int) and killed else (list(killed) if isinstance(killed, (list, tuple)) else [])
    eqs = []
    for kf in killed_list:
        knobs = feed(P, kf)
        eqs.extend(sum(((c >> b) & 1) << i for i, c in enumerate(knobs)) for b in range(1, 76))
    # Kernel of the map from prefix fanout bits to ALL killed columns simultaneously.
    feed_kernel = H.nullspace(eqs, len(P)) if eqs else [1 << i for i in range(len(P))]
    core, components = [], []
    zl, zg = zs

    def embed(z):
        return sum(((z >> i) & 1) << q for i, q in enumerate(keep))

    for _ in range(min(nrel, width // 2)):
        parts = []
        changes = []
        for z in (zl, zg):
            f = embed(z)
            C = feed(P, f)
            for j, u in enumerate(new):
                h = sum(((p["mask"] >> (start + j)) & 1) << i for i, p in enumerate(P))
                parts.append((pack(u, f, d), combo(h, C)))
            changes.extend(combo(h, C) for h in feed_kernel)

        def split(v):
            return [v & ((1 << width) - 1), v >> width]

        try:
            sel, choice = try_relation(
                banks, parts, changes, lambda v: rank_add(components, split(v)), rng, draws
            )
        except Miss:
            break
        us = split(sel)
        n = len(feed_kernel)
        feeds = [combo(choice & ((1 << n) - 1), feed_kernel), combo(choice >> n, feed_kernel)]
        checks = components + us
        duals = [sum(((u >> i) & 1) << j for j, u in enumerate(checks)) for i in range(width)]
        for j, h in enumerate(feeds):
            fan = representation(duals, 1 << (len(components) + j))
            for i in ids(h):
                P[i]["mask"] ^= fan << start
        core.append(pack(zl, us[0], a) ^ pack(zg, us[1], a))
        components += us
    return core


def fit_prefix(banks, d, new, P, specs, *, commit=False, start=0):
    """Joint solve for all higher fanouts and still-legal bank-local word edits.

    Each spec is a sum of (low dual, local output dual). Every occurrence
    of one dead word or one prefix mask bit uses the same variable.
    """
    width = len(new)
    nf = len(P) * width
    phi = []
    feeds = []
    for spec in specs:
        phi.append(reduce(xor, (pack(combo(s, new), f, d) for f, s in spec), 0))
        bybank = [0] * len(banks)
        for f, s in spec:
            for i, c in enumerate(feed(P, f)):
                for b in ids(c):
                    bybank[b] ^= s << (width * i)
        feeds.append(bybank)
    sol = H.Ech()
    offset = nf
    offsets = []
    for b, bank in enumerate(banks):
        rows = []
        offsets.append(offset)
        for j, p in enumerate(phi):
            edit = sum(dot(x, p) << i for i, (x, _) in enumerate(bank.free))
            row = (edit << offset) | feeds[j][b]
            rows.append((row << 1) | dot(bank.value, p))
        if not sol.add_rows(rows):
            return False
        offset += len(bank.free)
    if commit:
        bits = sol.solve() >> 1
        for j, p in enumerate(P):
            p["mask"] |= ((bits >> (width * j)) & ((1 << width) - 1)) << start
        for bank, o in zip(banks, offsets):
            for i in ids((bits >> o) & ((1 << len(bank.free)) - 1)):
                v, t = bank.free[i]
                bank.value ^= v
                bank.point ^= t
            for p in phi:
                bank.impose(p, dot(bank.value, p))
    return True


def low_options(banks, d, earlier, width, P, gi, k, special, rng):
    """Screen every f on permanently fixed banks, then rescore sampled survivors."""
    static = sum((not b.free) << i for i, b in enumerate(banks))
    Fc = [feed(P, 1 << i) for i in range(13)]
    Dc = [[assemble_column(banks, 1 << (i * d + q)) for q in range(d)] for i in range(13)]
    # Gray traversal table for the two successive killed columns.
    # Historical values use exactly these low orderings.
    pinned = {(14, (6, 9)): (0x1FE7, 0x1472), (12, (6, 8)): (0x1AFF, 0x0FA3)}
    warm = pinned.get((k, tuple(sorted(special))), ())
    hint = warm[gi - 1] if gi <= len(warm) else None
    x = [0] * len(P)
    v = [0] * d
    survivors = []
    for i in range(1, 8192):
        t = (i & -i).bit_length() - 1
        x = [a ^ b for a, b in zip(x, Fc[t])]
        v = [a ^ b for a, b in zip(v, Dc[t])]
        F = independent([j & static for j in x])
        recover = d + len(F) - len(independent(F + [j & static for j in v]))
        if recover >= len(earlier) + width:
            f = i ^ (i >> 1)
            survivors.append((f == hint, recover, -len(F), rng.random(), f))
    survivors.sort(reverse=True)
    options = []
    for _, _, _, _, f in survivors[:80]:
        fixed = 0
        for b, bank in enumerate(banks):
            if not bank.free or all(
                not reduce(xor, ((move >> (l * d)) & ((1 << d) - 1) for l in ids(f)), 0)
                for move, _ in bank.free
            ):
                fixed |= 1 << b
        active = feed(P, f)
        F = H.Tracked()
        for x in active:
            F.add(x & fixed)

        # Canonical quotient images, including pivots below a missing bit.
        def quotient(x):
            for j in sorted(F.piv, reverse=True):
                if x >> j & 1:
                    x ^= F.piv[j][0]
            return x

        cols = [quotient(assemble_column(banks, pack(1 << q, f, d)) & fixed) for q in range(d)]
        pool = H.nullspace(
            [sum(((col >> b) & 1) << q for q, col in enumerate(cols)) for b in ids(fixed)], d
        )
        if len(pool) >= len(earlier) + width:
            options.append(
                (f == hint, len(pool), len(P) - len(independent(active)), rng.random(), f, pool)
            )
    options.sort(reverse=True)
    return [(v[-2], v[-1]) for v in options[:6]]


def reserved_lane_low_options(banks, d, P, lane_pair, dual_lanes, k, special, rng):
    """Exact Gray-code screen for Block 2 = two disjoint reserved 4-bit dual words (dual_lanes[wa], dual_lanes[wb]).

    Each lane w in (wa, wb) has its OWN dead-bank mask on f (only ~35..39 live banks <= 39..44 Block-1 products!),
    so f kills ALL 8 outputs simultaneously iff for both lanes w, D_f(dual_lanes[w]) restricted to live_w lies in span(F_1|live_w)!
    Ranks surviving f's by n_inactive = len(P) - rank(F_1) descending so extend_pairs gets maximal feed_kernel!
    """
    wa, wb = lane_pair
    Fc = [feed(P, 1 << i) for i in range(13)]
    all_b = (1 << len(banks)) - 2  # banks 1..75
    # Precompute per-lane movable bank masks for each low t=0..12 and for l=0 (odd popcount(f))
    mov_low = [{t: 0 for t in range(13)} for _ in range(2)]
    mov_l0 = [0, 0]
    for li, w in enumerate((wa, wb)):
        wu = dual_lanes[w]
        for b in range(1, len(banks)):
            for mv, _ in banks[b].free:
                touched = 0
                for t in range(13):
                    if any(dot(mv, u << (t * d)) for u in wu):
                        touched |= 1 << t
                if touched == 8191:
                    mov_l0[li] |= 1 << b
                else:
                    for t in ids(touched):
                        mov_low[li][t] |= 1 << b
    Dc = [
        [assemble_column(banks, 1 << (t * d + q)) for q in range(d)]
        for t in range(13)
    ]
    lane_D = [
        [
            [reduce(xor, (Dc[t][q] for q in ids(u)), 0) for u in dual_lanes[w]]
            for t in range(13)
        ]
        for w in (wa, wb)
    ]
    x = [0] * len(P)
    va = [0] * 4
    vb = [0] * 4
    cands = []
    for i in range(1, 8192):
        f = i ^ (i >> 1)
        t = (i & -i).bit_length() - 1
        x = [a ^ b for a, b in zip(x, Fc[t])]
        va = [a ^ b for a, b in zip(va, lane_D[0][t])]
        vb = [a ^ b for a, b in zip(vb, lane_D[1][t])]
        odd = f.bit_count() & 1
        ma = mov_l0[0] if odd else 0
        mb = mov_l0[1] if odd else 0
        for bit in ids(f):
            ma |= mov_low[0][bit]
            mb |= mov_low[1][bit]
        la = all_b & ~ma
        lb = all_b & ~mb
        # Fast necessary & sufficient check on live_a and live_b!
        Fa = independent([v & la for v in x])
        if len(independent(Fa + [v & la for v in va])) > len(Fa):
            continue
        Fb = independent([v & lb for v in x])
        if len(independent(Fb + [v & lb for v in vb])) > len(Fb):
            continue
        n_inact = len(P) - len(independent(x))
        cands.append((n_inact, ma.bit_count() + mb.bit_count(), rng.random(), f))
    cands.sort(reverse=True)
    return [c[-1] for c in cands[:24]]


def _build_core_specs(kills, core, width, keep):
    a = len(keep)
    mask_a = (1 << a) - 1
    specs = list(kills)
    for p_c in core:
        bylow = {}
        for o in range(width):
            z = (p_c >> (a * o)) & mask_a
            if z:
                f_l = sum(((z >> ii) & 1) << r for ii, r in enumerate(keep))
                bylow[f_l] = bylow.get(f_l, 0) ^ (1 << o)
        if bylow:
            specs.append(list(bylow.items()))
    return specs


def solve_later(banks, d, earlier, width, P, rng, draws, nrel, gi, k, special, reserved_lanes=None, lane_codes=None):
    start = len(earlier)
    original = [(b.value, b.point, b.free[:]) for b in banks]
    masks = [p["mask"] for p in P]

    def restore():
        for b, (v, t, free) in zip(banks, original):
            b.value, b.point, b.free = v, t, free[:]
        for p, m in zip(P, masks):
            p["mask"] = m

    # FAST EXACT PATH for BOTH Block 2 (gi==1) AND Block 3 (gi==2) under bit-slice reservation!
    if isinstance(reserved_lanes, tuple) and reserved_lanes[0] == "split3" and lane_codes and gi in (1, 2):
        dual_lanes = compute_dual_lanes(lane_codes, d)
        _, b2_bits, b3_bits = reserved_lanes

        if gi == 1:
            # Strictly pop13 (0x1FFF) + all 78 pop11 functionals so 11..13 regular lows AND l=0 dead words act!
            odd_dense = [0x1FFF] + [
                0x1FFF ^ (1 << a) ^ (1 << b) for a in range(13) for b in range(a + 1, 13)
            ]
            ranked_f = []
            for f_c in odd_dense:
                n_inact = len(P) - len(independent(feed(P, f_c)))
                ranked_f.append((f_c == 0x1FFF, n_inact, rng.random(), f_c))
            ranked_f.sort(reverse=True)
            res_duals = [dual_lanes[j][r] for j, r in b2_bits]
            dense12 = [z for z in range(1, 4096) if z.bit_count() >= 7]
            best_fallback = None
            for _, _, _, killed in ranked_f[:24]:
                for _draw in range(8):
                    restore()
                    new_cand = []
                    for _t in range(200):
                        if len(new_cand) == width:
                            break
                        u = combo(rng.getrandbits(len(res_duals)), res_duals)
                        if u and rank_add(earlier + new_cand, [u]):
                            new_cand.append(u)
                    if len(new_cand) != width:
                        continue
                    kills = [[(killed, 1 << q)] for q in range(width)]
                    if not fit_prefix(banks, d, new_cand, P, kills, commit=True, start=start):
                        continue
                    keep, _ = rref_killed([killed])
                    if not nrel:
                        return new_cand, [killed], keep, []
                    best_core = []
                    for pi in range(28):
                        zs = rng.sample(dense12, 2) if pi < 20 else rng.sample(range(1, 4096), 2)
                        core = extend_pairs(banks, d, new_cand, P, start, [killed], keep, zs, rng, min(draws, 80), nrel)
                        if len(core) > len(best_core):
                            best_core = core
                        if len(core) >= min(nrel, width // 2):
                            break
                        restore()
                        if not fit_prefix(banks, d, new_cand, P, kills, commit=True, start=start):
                            break
                    if len(best_core) >= 2:
                        restore()
                        specs = _build_core_specs(kills, best_core, width, keep)
                        if fit_prefix(banks, d, new_cand, P, specs, commit=True, start=start):
                            return new_cand, [killed], keep, best_core
                    if best_fallback is None or len(best_core) > len(best_fallback[2]):
                        best_fallback = (killed, new_cand, best_core)
                    break
            if best_fallback is not None:
                killed, new_cand, best_core = best_fallback
                restore()
                kills = [[(killed, 1 << q)] for q in range(width)]
                keep, _ = rref_killed([killed])
                specs = _build_core_specs(kills, best_core, width, keep)
                if fit_prefix(banks, d, new_cand, P, specs, commit=True, start=start):
                    return new_cand, [killed], keep, best_core

        elif gi == 2:
            # Block 3: ANY complement of earlier is 100% algebraically equivalent in fit_prefix!
            # Start with all untouched b3_bits dual vectors, then complete to F_2^d.
            new_3 = []
            for j, r in b3_bits:
                u = dual_lanes[j][r]
                if rank_add(earlier + new_3, [u]):
                    new_3.append(u)
            for bit in range(d):
                if len(new_3) == width:
                    break
                u = 1 << bit
                if rank_add(earlier + new_3, [u]):
                    new_3.append(u)
            if len(new_3) == width:
                # 0.04s FULL 8,191-functional Gray-code scan for highest-active / full-rank-75 f3!
                Fc = [feed(P, 1 << i) for i in range(13)]
                x = [0] * len(P)
                cand_f3 = []
                min_act = 72 if sum(len(b.free) for b in banks[1:]) >= 80 else 74
                for i in range(1, 8192):
                    f_c = i ^ (i >> 1)
                    t = (i & -i).bit_length() - 1
                    x = [a ^ b for a, b in zip(x, Fc[t])]
                    act = sum(bool(v) for v in x)
                    if act >= min_act:
                        cand_f3.append((act, f_c.bit_count() & 1, f_c.bit_count(), rng.random(), f_c))
                cand_f3.sort(reverse=True)
                survivors_3 = []
                for act, is_odd, pop, _, f_c in cand_f3[:96]:
                    kills1 = [[(f_c, 1 << q)] for q in range(width)]
                    if fit_prefix(banks, d, new_3, P, kills1, commit=False, start=start):
                        rk = len(independent(feed(P, f_c)))
                        survivors_3.append((len(P) - rk, is_odd, pop, rng.random(), f_c))
                        if len(survivors_3) >= 16:
                            break
                survivors_3.sort(reverse=True)
                tot_mv_b3 = sum(len(b.free) for b in banks[1:])
                # Step 3B: Attempt DOUBLE-KILL (a = 11!) if plenty of free moves survive in B3
                if len(survivors_3) >= 2 and tot_mv_b3 >= 120:
                    for ia in range(min(8, len(survivors_3))):
                        fa = survivors_3[ia][-1]
                        for ib in range(ia + 1, min(10, len(survivors_3))):
                            fb = survivors_3[ib][-1]
                            kills2 = [[(fa, 1 << q)] for q in range(width)] + [[(fb, 1 << q)] for q in range(width)]
                            if fit_prefix(banks, d, new_3, P, kills2, commit=False, start=start):
                                restore()
                                if fit_prefix(banks, d, new_3, P, kills2, commit=True, start=start):
                                    keep, _ = rref_killed([fa, fb])
                                    return new_3, [fa, fb], keep, []
                # Step 3C: Single-kill (a = 12) + extend_pairs (uses feed_kernel + any untouched b3_bits!)
                dense12 = [z for z in range(1, 4096) if z.bit_count() >= 7]
                best_b3 = None
                for _, _, _, _, fa in survivors_3[:8]:
                    restore()
                    kills1 = [[(fa, 1 << q)] for q in range(width)]
                    if not fit_prefix(banks, d, new_3, P, kills1, commit=True, start=start):
                        continue
                    keep, _ = rref_killed([fa])
                    best_core = []
                    if nrel and (tot_mv_b3 >= 50 or len(P) >= 83):
                        n_try = 24 if tot_mv_b3 >= 50 else 10
                        for pi in range(n_try):
                            zs = rng.sample(dense12, 2) if pi < (n_try * 3 // 4) else rng.sample(range(1, 4096), 2)
                            core = extend_pairs(banks, d, new_3, P, start, [fa], keep, zs, rng, min(draws, 80), nrel)
                            if len(core) > len(best_core):
                                best_core = core
                            if len(core) >= min(nrel, width // 2):
                                break
                            restore()
                            if not fit_prefix(banks, d, new_3, P, kills1, commit=True, start=start):
                                break
                    if len(best_core) >= min(nrel, width // 2):
                        restore()
                        specs = _build_core_specs(kills1, best_core, width, keep)
                        if fit_prefix(banks, d, new_3, P, specs, commit=True, start=start):
                            return new_3, [fa], keep, best_core
                    if best_b3 is None or len(best_core) > len(best_b3[1]):
                        best_b3 = (fa, best_core)
                if best_b3 is not None:
                    fa, best_core = best_b3
                    restore()
                    kills1 = [[(fa, 1 << q)] for q in range(width)]
                    keep, _ = rref_killed([fa])
                    specs = _build_core_specs(kills1, best_core, width, keep)
                    if fit_prefix(banks, d, new_3, P, specs, commit=True, start=start):
                        return new_3, [fa], keep, best_core

    for killed, pool in low_options(banks, d, earlier, width, P, gi, k, special, rng):
        restore()
        new = []
        for j in range(width):
            for i in range(min(40, draws)):
                u = (
                    pool[i]
                    if i < len(pool) and i % 2 == 0
                    else combo(rng.getrandbits(len(pool)), pool)
                )
                if not rank_add(earlier + new, [u]):
                    continue
                cand = new + [u]
                kills = [[(killed, 1 << q)] for q in range(len(cand))]
                if fit_prefix(banks, d, cand, P, kills):
                    new = cand
                    break
            else:
                break
        if len(new) != width:
            continue
        kills = [[(killed, 1 << q)] for q in range(width)]
        if not fit_prefix(banks, d, new, P, kills, commit=True, start=start):
            raise AssertionError("joint prefix witness disappeared")
        keep, _ = rref_killed([killed])
        if not nrel:
            return new, [killed], keep, []
        warm_pairs = {(14, (6, 9), 0x1FE7): (0xF5, 0xA3D), (12, (6, 8), 0x1AFF): (0x47B, 0x1EF)}
        first = warm_pairs.get((k, tuple(sorted(special)), killed))
        best_core = []
        for i in range(24):
            zs = first if i == 0 and first else rng.sample(range(1, 1 << 12), 2)
            core = extend_pairs(banks, d, new, P, start, [killed], keep, zs, rng, draws, nrel)
            if len(core) > len(best_core):
                best_core = core
            if len(core) >= min(nrel, width // 2):
                break
            # Restore before trying another (l, g) pair if extend_pairs partially mutated P/banks
            restore()
            if not fit_prefix(banks, d, new, P, kills, commit=True, start=start):
                raise AssertionError("joint prefix replay failed")
        if best_core:
            core = best_core
            # Re-solve the entire proposed flag system before committing feeds.
            # Covers all accepted pairs and kills in the same dead variables.
            restore()
            specs = _build_core_specs(kills, core, width, keep)
            if not fit_prefix(banks, d, new, P, specs, commit=True, start=start):
                raise AssertionError("joint dead-word and prefix replay failed")
            return new, [killed], keep, core
        # Even if 0 extra pairs fit on this killed f, still allow returning the killed block if gi>=2!
        if gi >= 2:
            return new, [killed], keep, []
    restore()
    raise Miss("no simultaneous kill and requested reduced-block core on the sampled flags")


def lock_group(banks, flag, d):
    for b in banks:
        for u in flag:
            for l in range(13):
                phi = u << (d * l)
                b.impose(phi, dot(phi, b.value))


def joint_regular(grid, codec, mask, reg, flag, P, words, k, rng):
    # Solve one direct-sum GF(2) system from the ORIGINAL words for the
    # fixed flag and lifted product shapes. Include both true tail lows.
    edited = words.copy()
    for p in P:
        p["A1"] = p["A2"] = 0

    def modify(addr, physical):
        for j in range(5):
            edited[addr, 5 * k + j] ^= (physical >> (7 * j)) & 127

    for b in range(1, 77):
        lows = reg if b < 76 else [1, 2]
        index = [reg.index(l) for l in lows]
        entries = []
        for i, p in enumerate(P):
            for name in ("1", "2"):
                lowvec = p["y" + name]
                if lowvec:
                    v = sum(
                        p["mask"] << (j * len(flag)) for j, h in enumerate(index) if lowvec >> h & 1
                    )
                    entries.append((v, ("A" + name, i)))
        moves = []
        for l in [0, *lows]:
            for c, w in word_moves(mask, codec, b, l):
                tags = (1 << len(lows)) - 1 if l == 0 else 1 << lows.index(l)
                moves.append((pack(project(c, flag), tags, len(flag)), ("word", 16 * b + l, w)))
        # Interleave columns to sample physical completions of the same regular cover.
        entries += moves
        rng.shuffle(entries)
        want = sum(project(grid[b][l], flag) << (j * len(flag)) for j, l in enumerate(lows))
        v = representation([x for x, _ in entries], want)
        for i in ids(v):
            op = entries[i][1]
            if op[0] == "word":
                modify(*op[1:])
            else:
                P[op[1]][op[0]] |= 1 << b
    return edited


def split_order(mask, requested):
    pairs = requested or [(6, 9), (4, 8), (5, 11)]
    scores = []
    for pair in pairs:
        if len(pair) != 2 or len(set(pair)) != 2 or any(c not in range(3, 16) for c in pair):
            raise ValueError("special lows must be distinct in 3..15")
        counts = [
            int(
                mask[16 * b : 16 * b + 16].sum()
                - mask[16 * b + pair[0]].sum()
                - mask[16 * b + pair[1]].sum()
            )
            for b in range(1, 76)
        ]
        sp = [int(mask[c:1216:16].sum()) for c in pair]
        scores.append((sum(x == 0 for x in counts), -min(sp), -sum(x >= 2 for x in counts), pair))
    return [v[-1] for v in sorted(scores)]


def run_trial(cfg, trial):
    import numpy as np
    from evidence import _geometry

    root, out = Path(cfg["root"]), Path(cfg["out"])
    k = cfg["slot"]
    seed = cfg["seed"] + trial
    rng = random.Random(seed)
    record = dict(trial=trial, seed=seed, k=k)
    family = root / "family"
    maskpath = root / "qv2_dead_mask.npy"
    with np.load(family / "submission.npz", allow_pickle=False) as z:
        words = z["angle_words"]
        dead, _ = _geometry(words, z["tree_edges"])
        floating = np.ones_like(dead, dtype=bool) if cfg.get("geo_mask") else numeric_mask(words, z["tree_edges"])
    mask = (dead & floating & np.load(maskpath, allow_pickle=False))[:, 5 * k : 5 * k + 5]
    grid, codec = make_grid(words, k)
    d = codec.n
    splits = split_order(mask, cfg["special"])
    special = splits[trial % len(splits)]
    reg = [c for c in range(1, 16) if c not in special]
    if cfg["sizes"]:
        sizes = cfg["sizes"]
    elif d == 23:
        # (8,7,8): 1+2+1 split leaves 5 full lane bits (mv_b3~256) untouched for B3!
        # (8,8,7): P1+P2=85..86 guarantees 15..55 full-rank-75 f3s for B3!
        # (7,8,8): V91 layout (38..39 + 40..41 + 40..41 = 118..121)!
        sizes = [(8, 7, 8), (8, 8, 7), (8, 7, 8), (7, 8, 8)][(trial // len(splits)) % 4]
    elif d >= 15:
        groups = (d + 7) // 8
        sizes = [s for s in ([8] * (groups - 1) + [d - 8 * (groups - 1)]) if s]
    else:
        sizes = [d] if d <= 9 else [8, d - 8]
    if sum(sizes) != d or not 7 <= sizes[0] <= 9 or any(not 1 <= s <= 9 for s in sizes):
        raise ValueError(f"flag {sizes} incompatible with mixed output width {d}")
    profiles = {
        (8, 7, 8): [
            (18, 12, 18),
            (16, 12, 18),
            (18, 11, 16),
            (16, 11, 16),
            (20, 12, 16),
            (18, 10, 18),
        ],
        (8, 8, 7): [
            (18, 16, 12),
            (16, 16, 12),
            (18, 15, 11),
            (16, 15, 11),
            (20, 16, 11),
            (18, 17, 11),
        ],
        (7, 8, 8): [
            (15, 16, 16),
            (13, 16, 16),
            (15, 15, 16),
            (13, 15, 16),
            (15, 17, 16),
            (13, 17, 16),
        ],
        (8, 8, 8): [
            (18, 16, 16),
            (16, 16, 16),
            (18, 15, 16),
            (16, 15, 16),
            (20, 16, 15),
            (18, 17, 15),
        ],
    }
    shapes = profiles.get(tuple(sizes), [[18] + [16] * (len(sizes) - 1)])
    es = shapes[(trial // (len(splits) * (1 if cfg["sizes"] else 4))) % len(shapes)]
    if cfg["codims"]:
        es = cfg["codims"]
        if len(es) != len(sizes) or any(x < 0 for x in es):
            raise ValueError("--codims must provide one nonnegative integer per block")
    banks = make_banks(grid, codec, mask, reg)
    lane_codes = [
        [
            codec.reduce(w << (7 * j))[1]
            for w in (4, 8, 16, 96)
            if codec.reduce(w << (7 * j))[0] == 0
        ]
        for j in range(5)
    ]
    screen = first_screen(banks, d, special, k)
    record.update(
        strict_eligible_words=int(mask.sum()), first_rank1_upper=max(n for n, _ in screen)
    )
    flag = []
    P = []
    blocks = []
    record.update(special=special, sizes=sizes, e_targets=es, blocks=blocks)
    reserved_lanes = []
    try:
        for gi, width in enumerate(sizes):
            if not gi:
                us, core, plant, reserved_lanes = first_block(
                    banks,
                    d,
                    width,
                    sizes,
                    lane_codes,
                    rng,
                    cfg["draws"],
                    screen,
                    cfg["require_four"],
                    trial,
                )
                record["first_equations"] = plant
                record["reserved_lanes"] = reserved_lanes
                killed = []
                keep = list(range(13))
            else:
                # Both G2 and G3 attempt up to width//2 rank-2 pairs (and G3 attempts double-kill a=11 first!)
                nrel = min(4, width // 2)
                us, killed, keep, core = solve_later(
                    banks, d, flag, width, P, rng, cfg["draws"], nrel, gi, k, special,
                    reserved_lanes=reserved_lanes, lane_codes=lane_codes,
                )
            rows = cells_of_group(banks, us, P, len(flag), d, keep)
            info = do_cover(
                rows, keep, killed, core, gi + 1, len(flag), P, rng, cfg["cover_seconds"], es[gi]
            )
            blocks.append(dict(**info, killed=killed, n_killed=len(killed), output_forms=us))
            lock_group(banks, us, d)
            flag += us
        changed = joint_regular(grid, codec, mask, reg, flag, P, words, k, rng)
        exact, _ = make_grid(changed, k, codec)
        target = [[project(v, flag) for v in row] for row in exact]
        for a in range(len(words)):
            b, l = divmod(a, 16)
            if l in reg:
                i = reg.index(l)
                check = reduce(xor, (p["mask"] for p in P if H._prod_cvec(p, b) >> i & 1), 0)
                if check != target[b][l]:
                    raise AssertionError(f"regular reconstruction at {a}")
        # Only complete-bank special cells can move now. A physical inverse is
        # kept per address, also when the encoding of an output axis changes.
        special_moves = {
            (b, c): [(project(x, flag), w) for x, w in word_moves(mask, codec, b, c)]
            for b in range(1, 76)
            for c in special
        }
        dirs = {key: [x for x, _ in moves] for key, moves in special_moves.items()}
        # The 82-cache budget assumes all eight nonempty selectors. The switch
        # permits candidates relying on one or more empty selector bitplanes.
        cache_est = 0 if cfg["flex_cache"] or k not in (2, 3, 4, 6, 8, 9, 10, 12, 13, 14) else 82
        counts = [t for t in (1, 0, 2) if len(P) + cache_est + t <= cfg["cap"]]
        if not counts:
            raise Miss(f"Stage A {len(P)} products exceed regular budget")
        plan, edits = deadplant_stage_b(
            P,
            target,
            77,
            1219,
            d,
            special,
            allowed=dirs,
            codewords=warm_codes(root, k, words, special),
            seed=seed,
            seconds=cfg["affine_seconds"],
            terminal_counts=counts,
            attempt_seconds=cfg["probe_seconds"],
        )
        for (b, l), delta in edits.items():
            mv = special_moves[b, l]
            w = combo(representation([x for x, _ in mv], delta), [y for _, y in mv])
            for j in range(5):
                changed[16 * b + l, 5 * k + j] ^= (w >> (7 * j)) & 127
        check, _ = make_grid(changed, k, codec)
        for a in range(len(words)):
            b, l = divmod(a, 16)
            if project(check[b][l], flag) != (target[b][l] ^ edits.get((b, l), 0)):
                raise AssertionError("physical lift of Stage B changes failed")
        _, kmx, stats = deadplant_zero_pfix(
            changed, k, plan, seed=seed, seconds=cfg["mu_seconds"], max_toffolis=cfg["cap"]
        )
        candidate = out / f"trial-{trial:06d}"
        evidence = finish_candidate(
            family,
            maskpath,
            candidate,
            k,
            kmx,
            expected_words=changed,
            max_toffolis=cfg["cap"],
            pair=cfg["pair"],
            ir_dir=root / "ir",
            max_drift=1e-12 if cfg.get("geo_mask") else 0.0,
        )
        record.update(
            status="accepted",
            stats=stats,
            n_term=plan["n_term"],
            n_mixed=plan["n_mixed"],
            per_pass=evidence["candidate_ccx_per_pass"],
            candidate=str(candidate / "dfthcsos"),
        )
        values, tags = zip(*codec.piv.values())
        basis = [combo(representation(tags, 1 << q), values) for q in range(d)]
        witness = dict(
            physical_mixed_basis=basis,
            flag=flag,
            products=P,
            affine=plan.get("affine_witness"),
            special_edits=[[b, c, x] for (b, c), x in edits.items()],
        )
        (candidate / "factor_witness.json").write_text(json.dumps(witness) + "\n")
        (candidate / "plant.json").write_text(json.dumps(record, indent=2) + "\n")
        return record
    except (Miss, ValueError, RuntimeError, TimeoutError) as exc:
        record.update(status="miss", reason=str(exc))
        return record


# Uses the unmodified affine_stage_b, no_pfix and mu_search from v91_affine_cpu.zip.
def _dp_row_solve(pivots):
    answer = 0
    for pos, row in sorted(pivots.items()):
        answer |= ((row & 1) ^ ((row & answer).bit_count() & 1)) << pos
    return answer


def _dp_extend(pivots, rows):
    added = []
    for row in rows:
        while row > 1:
            pos = row.bit_length() - 1
            if pos not in pivots:
                pivots[pos] = row
                added.append(pos)
                break
            row ^= pivots[pos]
        if row == 1:
            for pos in added:
                del pivots[pos]
            return False
    return True


def _dp_spaces(P, width, tm, assigned, directions):
    from affine_stage_b import _quotient

    global_masks = list(tm)
    used = []
    for j in assigned:
        if _quotient(global_masks)(P[j]["mask"])[0]:
            global_masks.append(P[j]["mask"])
            used.append(j)
    spaces, by_key = [], {}
    for extra in directions:
        key = tuple(sorted(set(int(a) for a in extra if a)))
        if key not in by_key:
            basis = global_masks[:]
            for d in key:
                if not (0 < d < 1 << width):
                    raise ValueError("dead direction exceeds the chosen mixed basis")
                if _quotient(basis)(d)[0]:
                    basis.append(d)
            rem = _quotient(basis)
            # dual[q] dot raw gives bit q of its canonical remainder.
            unit_rem = [rem(1 << h)[0] for h in range(width)]
            dual = [sum(((v >> q) & 1) << h for h, v in enumerate(unit_rem)) for q in range(width)]
            by_key[key] = dict(
                rem=rem,
                dual=dual,
                extra=basis[len(global_masks) :],
                pm=[rem(p["mask"])[0] for p in P],
            )
        spaces.append(by_key[key])
    return spaces, used, global_masks


def _dp_control_value(P, a2, b, code, x, y):
    from affine_stage_b import _eval

    v = 0
    for j, p in enumerate(P):
        dx, dy = _eval(x[j], code), _eval(y[j], code)
        if (((p["A1"] >> b) & dx) ^ ((a2.get(j, 0) >> b) & dy) ^ (dx & dy)) & 1:
            v ^= p["mask"]
    return v


def _dp_frames(P, goals, width, a2, used, spaces, warm, pin, rng, deadline):
    """Construct five GF(2) vertices with a different legal quotient at each bank."""
    from affine_stage_b import _remaining, _xor

    n = len(P)
    offset = 1 + 2 * n
    blocks = []
    for b, (t, sub) in enumerate(zip(goals, spaces)):
        _remaining(deadline)
        rhs = sub["rem"](t)[0]
        eq = [(d << offset) | ((rhs >> q) & 1) for q, d in enumerate(sub["dual"])]
        for j, mask in enumerate(sub["pm"]):
            if j in used:
                continue
            vj = (((P[j]["A1"] >> b) & 1) | (((a2.get(j, 0) >> b) & 1) << 1)) << (1 + 2 * j)
            while mask and vj:
                bit = mask & -mask
                eq[bit.bit_length() - 1] ^= vj
                mask ^= bit
        blocks.append(eq)
    banks = list(range(len(goals)))
    rng.shuffle(banks)
    frames = []
    for b in banks:
        _remaining(deadline)
        for pf in frames:
            if _dp_extend(pf, blocks[b]):
                break
        else:
            if len(frames) < 5:
                pf = {}
                if not _dp_extend(pf, blocks[b]):
                    raise AssertionError("free vertex readout must fit one bank")
                frames.append(pf)
    vs = []
    for pf in frames:
        v = _dp_row_solve(pf)
        x = [(v >> (2 * j + 1)) & 1 for j in range(n)]
        y = [1 if j in used else (v >> (2 * j + 2)) & 1 for j in range(n)]
        # Vertex equations used K = direct + sum(mask*x*y).
        readout = (v >> offset) ^ _xor(p["mask"] for p, a, c in zip(P, x, y) if a & c)
        vs.append((x, y, readout))
    vs += [vs[0]] * (5 - len(vs))

    def interpolate(vals):
        return vals[0] | sum((v ^ vals[0]) << i for i, v in enumerate(vals[1:], 1))

    x = [interpolate([v[0][j] for v in vs]) for j in range(n)]
    y = [interpolate([v[1][j] for v in vs]) for j in range(n)]
    d = [vs[0][2], *(v[2] ^ vs[0][2] for v in vs[1:])]
    labels, errors = [0] * len(banks), [width + 1] * len(banks)
    for code in range(16):
        _remaining(deadline)
        tag = 1 | (code << 1)
        direct = _xor(w for i, w in enumerate(d) if (tag >> i) & 1)
        for b in banks:
            if pin and warm[b] is not None and warm[b] != code:
                continue
            r = goals[b] ^ direct ^ _dp_control_value(P, a2, b, code, x, y)
            loss = spaces[b]["rem"](r)[0].bit_count()
            if loss < errors[b] or (loss == errors[b] and warm[b] == code):
                labels[b], errors[b] = code, loss
    return labels, x, y, d, not any(errors)


def _dp_fixed_codes(P, goals, width, a2, used, spaces, labels, x, y, rng, deadline):
    """Exact packed elimination varying one affine operand per product and all readouts."""
    from affine_stage_b import _eval, _remaining

    side = [None if j in used else rng.randrange(2) if j in a2 else 0 for j in range(len(P))]
    d_offset = 1 + 5 * len(P)
    pf = {}
    for b, code in enumerate(labels):
        _remaining(deadline)
        tag = 1 | code << 1
        sub = spaces[b]
        residual = goals[b] ^ _dp_control_value(P, a2, b, code, x, y)
        rhs = sub["rem"](residual)[0]
        eq = [((rhs >> q) & 1) for q in range(width)]
        for q, dual in enumerate(sub["dual"]):
            if dual:
                for i in range(5):
                    if tag >> i & 1:
                        eq[q] ^= dual << (d_offset + width * i)
        for j, mask in enumerate(sub["pm"]):
            if side[j] is None:
                continue
            opposite = (
                ((P[j]["A1"] >> b) ^ _eval(y[j], code))
                if side[j] == 0
                else ((a2[j] >> b) ^ _eval(x[j], code))
            )
            if opposite & 1:
                term = tag << (1 + 5 * j)
                while mask:
                    bit = mask & -mask
                    eq[bit.bit_length() - 1] ^= term
                    mask ^= bit
        if not _dp_extend(pf, eq):
            return None
    solution = _dp_row_solve(pf)
    x, y = x[:], y[:]
    for j, orient in enumerate(side):
        if orient is not None:
            (x if orient == 0 else y)[j] ^= (solution >> (1 + 5 * j)) & 31
    readout = [(solution >> (d_offset + width * i)) & ((1 << width) - 1) for i in range(5)]
    return labels, x, y, readout


def _dp_smt(P, goals, width, a2, used, spaces, warm, pin, hints, frame, rng, deadline):
    """Packed full quadratic solver. Each group of banks has its own nullspace equations."""
    import time
    import z3
    from affine_stage_b import _xor, _remaining

    nb = len(goals)
    labels, fx, fy, fd = frame[:4]
    bm = (1 << nb) - 1
    zero, ones = z3.BitVecVal(0, nb), z3.BitVecVal(bm, nb)
    solver = z3.SolverFor("QF_BV")
    solver.set(random_seed=rng.randrange(1 << 30))
    initialize = getattr(solver, "set_initial_value", None)
    sel = [z3.BitVec(f"dp_code_{i}", nb) for i in range(4)]
    for i, var in enumerate(sel):
        known = sum(1 << b for b, v in enumerate(warm) if v is not None)
        bits = sum(((v >> i) & 1) << b for b, v in enumerate(warm) if v is not None)
        if pin and known:
            solver.add(var & known == bits)
        if initialize:
            guess = sum(((c >> i) & 1) << b for b, c in enumerate(labels))
            initialize(var, z3.BitVecVal((guess & ~known) | bits, nb))

    def affine(name, hint):
        v = z3.BitVec(name, 5)
        if initialize and hint is not None:
            initialize(v, z3.BitVecVal(int(hint), 5))
        return v, _xor(z3.If(z3.Extract(i, i, v) == 1, w, zero) for i, w in enumerate([ones, *sel]))

    xs, ys, changes = [], [], []
    for j, p in enumerate(P):
        _remaining(deadline)
        if j in used:
            x, y, change = 0, 1, zero
        else:
            x, xv = affine(f"dp_x{j}", hints.get("x", fx)[j])
            if j in a2:
                y, yv = affine(f"dp_y{j}", hints.get("y", fy)[j])
                change = (xv & (p["A1"] & bm)) ^ (yv & (a2[j] & bm)) ^ (xv & yv)
            else:
                y, change = 0, (xv & (p["A1"] & bm))
        xs.append(x)
        ys.append(y)
        changes.append(change)
    ds, residual = [], []
    for q in range(width):
        _remaining(deadline)
        hint = sum(((v >> q) & 1) << i for i, v in enumerate(fd))
        d, dv = affine(f"dp_direct{q}", hint)
        ds.append(d)
        target_q = sum(((v >> q) & 1) << b for b, v in enumerate(goals))
        residual.append(
            _xor([dv, *(v for p, v in zip(P, changes) if (p["mask"] >> q) & 1)]) ^ target_q
        )
    rows = {}
    for b, sub in enumerate(spaces):
        for dual in sub["dual"]:
            if dual:
                rows[dual] = rows.get(dual, 0) | (1 << b)
    for dual, mask in rows.items():
        _remaining(deadline)
        projection = _xor(v for q, v in enumerate(residual) if (dual >> q) & 1)
        solver.add((projection & mask) == zero)
    _remaining(deadline)
    solver.set(timeout=max(1, int(1000 * (deadline - time.monotonic()))))
    if solver.check() != z3.sat:
        return None
    model = solver.model()

    def value(v):
        return v if isinstance(v, int) else model.eval(v, model_completion=True).as_long()

    cb = [value(s) for s in sel]
    labels = [sum(((s >> b) & 1) << i for i, s in enumerate(cb)) for b in range(nb)]
    dv = [value(d) for d in ds]
    d = [sum(((v >> i) & 1) << q for q, v in enumerate(dv)) for i in range(5)]
    return labels, list(map(value, xs)), list(map(value, ys)), d


def _dp_column(P, target, col, width, tm, owned, a2, dirs, warm, pin, hints, rng, deadline):
    from affine_stage_b import _remaining, _solve_column, _xor

    nb = len(dirs)
    if not any(dirs):
        result, why = _solve_column(
            P,
            target,
            col,
            nb,
            width,
            tm,
            owned,
            a2,
            warm,
            pin,
            hints,
            rng.randrange(1 << 30),
            deadline,
        )
        return result, {}, why
    goals = [target[b][col] for b in range(nb)]
    spaces, used_order, gm = _dp_spaces(P, width, tm, owned, dirs)
    used = set(used_order)
    found = None
    if all(c is not None for c in warm):
        x = [
            0 if j in used or v is None else int(v)
            for j, v in enumerate(hints.get("x", [0] * len(P)))
        ]
        y = [
            1 if j in used else 0 if j not in a2 or v is None else int(v)
            for j, v in enumerate(hints.get("y", [0] * len(P)))
        ]
        found = _dp_fixed_codes(P, goals, width, a2, used, spaces, warm, x, y, rng, deadline)
    why = "fixed-code GF(2)"
    if found is None:
        frame = _dp_frames(P, goals, width, a2, used, spaces, warm, pin, rng, deadline)
        why = "five-vertex interpolation"
        if frame[4]:
            found = frame[:4]
        else:
            guess = [c if pin and c is not None else v for c, v in zip(warm, frame[0])]
            found = _dp_fixed_codes(
                P, goals, width, a2, used, spaces, guess, frame[1], frame[2], rng, deadline
            )
            why = "frame and fixed-code GF(2)"
        if found is None:
            try:
                found = _dp_smt(
                    P, goals, width, a2, used, spaces, warm, pin, hints, frame, rng, deadline
                )
                why = "quadratic Z3"
            except ModuleNotFoundError as exc:
                if exc.name != "z3":
                    raise
                # Pure-Python multi-restart frame + fixed-code GF(2) fallback when z3 is absent
                for _re in range(10):
                    frame = _dp_frames(P, goals, width, a2, used, spaces, warm, pin, rng, deadline)
                    if frame[4]:
                        found = frame[:4]
                        why = "five-vertex interpolation (restart)"
                        break
                    guess = [c if pin and c is not None else v for c, v in zip(warm, frame[0])]
                    found = _dp_fixed_codes(
                        P, goals, width, a2, used, spaces, guess, frame[1], frame[2], rng, deadline
                    )
                    if found is not None:
                        why = "frame and fixed-code GF(2) (restart)"
                        break
                if found is None:
                    return None, {}, "incomplete GF(2) frame"
    if found is None:
        return None, {}, "no affine assignment in this probe"
    labels, x, y, readout = found
    coeffs = [0] * len(gm)
    edits = {}
    for b, code in enumerate(labels):
        _remaining(deadline)
        tag = 1 | (code << 1)
        direct = _xor(m for i, m in enumerate(readout) if tag >> i & 1)
        residual = goals[b] ^ direct ^ _dp_control_value(P, a2, b, code, x, y)
        outside, coeff = spaces[b]["rem"](residual)
        if outside:
            raise AssertionError("relaxed Stage B returned an inadmissible residual")
        for i in range(len(gm)):
            coeffs[i] |= ((coeff >> i) & 1) << b
        delta = _xor(w for i, w in enumerate(spaces[b]["extra"], len(gm)) if coeff >> i & 1)
        if delta:
            edits[(b, col)] = delta
    s = dict(
        codes=labels,
        x=x,
        y=y,
        readout=readout,
        terminals=coeffs[: len(tm)],
        assigned=dict(zip(used_order, coeffs[len(tm) :])),
    )
    return s, edits, why


def deadplant_stage_b(
    P,
    target,
    H,
    A_real,
    nout,
    special_cols,
    *,
    allowed,
    seed=0,
    seconds=60,
    codewords=None,
    control_hints=None,
    terminal_mask_sets=None,
    terminal_counts=(0, 1),
    attempt_seconds=12,
):
    """Solve for per-address legal XOR changes at the two leaves, then reconstruct all cells."""
    import time, random
    from affine_stage_b import _emit_plan, _mask_order, _quotient

    special = list(special_cols)
    if len(special) != 2 or len(set(special)) != 2 or any(c not in range(3, 16) for c in special):
        raise ValueError("expected two distinct special lows outside the partial bank")
    counts = list(dict.fromkeys(terminal_counts))
    if not counts or any(n not in (0, 1, 2) for n in counts) or min(seconds, attempt_seconds) <= 0:
        raise ValueError("positive probe budgets and terminal counts 0, 1 or 2 required")
    allow_stock_two = 2 in counts
    affine_counts = [n for n in counts if n in (0, 1, 2)]
    counts = affine_counts
    groups = None if terminal_mask_sets is None else [list(m) for m in terminal_mask_sets]
    if groups is not None:
        if not groups or any(
            len(m) not in counts or any(v <= 0 or v >= 1 << nout for v in m) for m in groups
        ):
            raise ValueError("invalid terminal mask selection")
        for m in groups:
            _quotient(m)
    rng = random.Random(seed)
    P = [{**p, **{k: int(p[k]) for k in ("mask", "A1", "y1", "y2")}} for p in P]
    singles = [j for j, p in enumerate(P) if not p["y2"]]
    base = {j: int(p["A2"]) for j, p in enumerate(P) if p["y2"]}
    sizes = {c: sum(16 * b + c < A_real for b in range(H)) for c in special}
    dirs = {c: [tuple(allowed.get((b, c), ())) for b in range(sizes[c])] for c in special}
    if any(any(dirs[c][0]) for c in special):
        raise ValueError("bank zero is the centering reference and must stay pinned")
    end = time.monotonic() + (seconds * 0.72 if allow_stock_two else seconds)
    if 1 in counts and not any(bank for col in dirs.values() for bank in col):
        # The stock solver supports one terminal and a frozen target. The adapter
        # below also handles zero terminals and address-dependent target subspaces.
        from affine_stage_b import stage_b_solve

        fixed_sets = None if groups is None else [g for g in groups if len(g) == 1]
        if fixed_sets is None or fixed_sets:
            try:
                plan = stage_b_solve(
                    P,
                    target,
                    H,
                    A_real,
                    nout,
                    special,
                    time_limit=seconds / 3,
                    seed=seed,
                    verbose=False,
                    terminal_counts=(1,),
                    terminal_mask_sets=fixed_sets,
                    codewords=codewords,
                    control_hints=control_hints,
                    attempt_seconds=attempt_seconds,
                )
                return plan, {}
            except RuntimeError:
                pass
    attempts, last = 0, "no completed probe"
    while time.monotonic() < end:
        if groups is None:
            nt = counts[attempts % len(counts)]
            tm = _mask_order(P, nout, rng)[:nt] if nt else []
        else:
            tm = groups[attempts % len(groups)]
        pairs, order = singles[:], special[:]
        if attempts:
            rng.shuffle(pairs)
            rng.shuffle(order)
        solutions, edits, a2 = {}, {}, dict(base)
        rounds = len(groups) if groups is not None else len(counts)
        attempt_end = min(end, time.monotonic() + min(attempt_seconds, seconds / rounds))
        for i, col in enumerate(order):
            now = time.monotonic()
            limit = now + (attempt_end - now) / (len(order) - i)
            values = list((codewords or {}).get(col, ()))[: sizes[col]]
            warm = [None if v in (None, -1) else int(v) for v in values]
            warm += [None] * (sizes[col] - len(warm))
            if any(c is not None and c not in range(16) for c in warm):
                raise ValueError("bank nibble outside 0..15")
            hints = (control_hints or {}).get(col, {})
            if any(
                len(v) != len(P) or any(x is not None and not 0 <= x < 32 for x in v)
                for key, v in hints.items()
                if key in ("x", "y")
            ):
                raise ValueError("affine hints require five-bit coefficients per product")
            try:
                s, de, last = _dp_column(
                    P,
                    target,
                    col,
                    nout,
                    tm,
                    pairs[i::2],
                    a2,
                    dirs[col],
                    warm,
                    attempts < rounds,
                    hints,
                    rng,
                    limit,
                )
            except TimeoutError:
                s, last = None, "time budget"
            if s is None:
                break
            solutions[col] = s
            edits.update(de)
            a2.update(s["assigned"])
        attempts += 1
        if len(solutions) == 2:
            final = [list(row) for row in target]
            for (b, c), change in edits.items():
                final[b][c] ^= change
            plan = _emit_plan(P, final, H, A_real, special, tm, solutions, a2)
            return plan, edits
    if allow_stock_two:
        import h8_standalone_brot as _H8
        try:
            plan = _H8.stage_b_solve(
                P,
                target,
                H,
                A_real,
                nout,
                special,
                max_classes_per_col=[5, 5],
                time_limit=max(15.0, seconds * 0.28),
                seed=seed,
                verbose=False,
            )
            if plan is not None and plan.get("n_term", 99) <= 2:
                return plan, {}
        except Exception as exc:
            last = f"{last}; stock5={exc}"
    raise RuntimeError(f"Stage B budget exhausted after {attempts} probes ({last})")


def _dp_mu_fallback(words, k, plan, seed, deadline):
    """Exact bounded GF(2) enumeration of the fixed-fanout physical tail quadratics.

    Represent all 35 quadratic polynomials by their packed vector-valued ANF.
    Enumerate low variables in parallel with Python integers, high ones in Gray order.
    A timeout only exhausts this probe. Every nonempty result solves the actual equations.
    """
    import random
    from affine_stage_b import _xor, _remaining
    from mu_search import _pack, _bits, _expression, _affine_system

    if any(c["col"] in (0, 1, 2) for c in plan["caches"]):
        raise ValueError("bank quadratic expects no mixed cache on a tail low")
    n = 76
    rng = random.Random(seed)

    def delta(b, l):
        a = 16 * b + l
        return sum(
            (int(words[a, 5 * k + i]) ^ (int(words[a, 5 * (k - 1) + i]) if k else 0)) << (7 * i)
            for i in range(5)
        )

    grid = [[delta(b, l) for l in range(16)] for b in range(n)]
    tail = [delta(n, l) for l in (0, 1, 2)]

    def centered(values):
        return [
            values[b][l] ^ values[b][0] ^ values[0][l] ^ values[0][0]
            for b in range(1, n)
            for l in range(1, 16)
        ]

    goals = centered(grid)
    u0, v0, feat = [], [], []
    for p in plan["prods"]:
        _remaining(deadline)
        u, v = p["u"], p["v"]
        for g in (u, v):
            for l in (1, 2):
                shift = g[0][l] ^ g[0][0]
                if any(g[b][l] ^ g[b][0] != shift for b in range(1, n + 1)):
                    raise ValueError("bank-dependent shift on a real tail low")
        u0.append(_pack(u[b][0] for b in range(n)))
        v0.append(_pack(v[b][0] for b in range(n)))
        feat.append(_pack(centered([[u[b][l] & v[b][l] for l in range(16)] for b in range(n)])))
    for cache in plan["caches"]:
        banks = set(cache["banks"])
        feat.append(
            _pack(
                (int(b in banks) ^ int(0 in banks)) * int(l == cache["col"])
                for b in range(1, n)
                for l in range(1, 16)
            )
        )
    masks = _expression(feat, [_pack(g >> q & 1 for g in goals) for q in range(35)], rng)[: len(u0)]
    rows = [(1 << (n + 1)) - 1]
    rows += [_pack(b >> i & 1 for b in range(n + 1)) for i in range(7)]
    for l in (1, 2):
        mixed = [g[l] ^ g[0] ^ grid[0][l] ^ grid[0][0] for g in [*grid, tail]]
        rows.extend(_pack(v >> q & 1 for v in mixed) for q in range(35))
    origin, dirs = _affine_system(rows)
    rng.shuffle(dirs)
    origin ^= _xor(d for d in dirs if rng.getrandbits(1))

    def along_product(indicators):
        return _xor(masks[j] for j in _bits(indicators))

    def banks(d):
        return _pack((d & u).bit_count() & 1 for u in u0), _pack(
            (d & v).bit_count() & 1 for v in v0
        )

    bank_readout = [
        grid[b][0] ^ _xor(m for u, v, m in zip(u0, v0, masks) if (u & v) >> b & 1) for b in range(n)
    ]

    def linear_readout(d):
        return _xor(bank_readout[b] for b in _bits(d))

    def loss(d):
        u, v = banks(d)
        return tail[0] ^ linear_readout(d) ^ along_product(u & v)

    constant = loss(origin)
    u, v = banks(origin)
    uv = [banks(d) for d in dirs]
    linear = [
        linear_readout(d) ^ along_product((a & b) ^ (u & b) ^ (v & a))
        for d, (a, b) in zip(dirs, uv)
    ]
    polar = []
    for i, (a, b) in enumerate(uv):
        _remaining(deadline)
        polar.append(
            [along_product((a & y) ^ (b & x)) if j != i else 0 for j, (x, y) in enumerate(uv)]
        )
    low = min(11, len(dirs))
    sector = 1 << low
    full = (1 << sector) - 1
    coord = [
        sum(((1 << (1 << i)) - 1) << start for start in range(1 << i, sector, 2 << i))
        for i in range(low)
    ]
    pattern = [0] * sector
    for bits in range(1, sector):
        lsb = bits & -bits
        pattern[bits] = pattern[bits ^ lsb] ^ coord[lsb.bit_length() - 1]
    low_q = [0] * 35
    for i in range(low):
        for q in _bits(linear[i]):
            low_q[q] ^= coord[i]
        for j in range(i):
            for q in _bits(polar[i][j]):
                low_q[q] ^= coord[i] & coord[j]
    # High switches change the low variables' coefficients and the sector intercept.
    slopes = [
        [sum(((polar[h][i] >> q) & 1) << i for i in range(low)) for q in range(35)]
        for h in range(low, len(dirs))
    ]
    high_value, high_mask = constant, 0
    low_linear = [0] * 35
    for ksector in range(1 << (len(dirs) - low)):
        if ksector & 31 == 0:
            _remaining(deadline)
        possible = full
        for q in range(35):
            bad = low_q[q] ^ pattern[low_linear[q]]
            possible &= bad if (high_value >> q) & 1 else full ^ bad
            if not possible:
                break
        if possible:
            code = (possible & -possible).bit_length() - 1
            index = (high_mask << low) | code
            mu = origin ^ _xor(dirs[i] for i in _bits(index))
            if loss(mu) or any((r & (mu | 1 << n)).bit_count() & 1 for r in rows):
                raise AssertionError("bank quadratic witness fails its integer equations")
            for l in (0, 1, 2):
                pred = _xor(grid[b][l] for b in _bits(mu))
                for j, p in enumerate(plan["prods"]):
                    pu, pv = p["u"], p["v"]
                    up = ((mu & u0[j]).bit_count() & 1) ^ pu[n][l] ^ pu[n][0]
                    vp = ((mu & v0[j]).bit_count() & 1) ^ pv[n][l] ^ pv[n][0]
                    if (up & vp) ^ (sum(pu[b][l] & pv[b][l] for b in _bits(mu)) & 1):
                        pred ^= masks[j]
                if pred != tail[l]:
                    raise AssertionError("fixed physical readout misses a tail word")
            return mu | (1 << n)
        nxt = ksector + 1
        h = (nxt & -nxt).bit_length() - 1
        i = low + h
        if i < len(dirs):
            high_value ^= linear[i] ^ _xor(polar[i][low + j] for j in _bits(high_mask))
            high_mask ^= 1 << h
            for q in range(35):
                low_linear[q] ^= slopes[h][q]
    return None


def deadplant_zero_pfix(
    words, k, plan, *, seed=0, seconds=30, mu_trials=12, max_toffolis=203, deadline=None
):
    """Budget quadratic search in seconds; deadline can also cap physical dictionary trials."""
    import time
    from no_pfix import build_zero_pfix
    from mu_search import find_bank_mu

    if seconds <= 0:
        raise ValueError("bank-quadratic time budget must be positive")
    end = time.monotonic() + seconds
    if deadline is not None:
        end = min(deadline, end)
    mu, source, notes = None, "emitter dictionary probes", []
    from importlib.util import find_spec

    if find_spec("z3") is not None:
        remaining = end - time.monotonic()
        if remaining > 0:
            try:
                mu = find_bank_mu(words, k, plan, seconds=0.5 * remaining, seed=seed)
            except ValueError as exc:
                notes.append(str(exc))
            if mu is not None:
                source = "Z3 fixed-fanout bank quadratic"
    if mu is None and time.monotonic() < end:
        try:
            mu = _dp_mu_fallback(words, k, plan, seed, end)
        except (TimeoutError, ValueError) as exc:
            notes.append(str(exc))
        if mu is not None:
            source = "Python fixed-fanout bank quadratic"
    ir, kmx, stats = build_zero_pfix(
        words,
        int(k),
        plan,
        max_toffolis=max_toffolis,
        seed=seed,
        mu_trials=mu_trials,
        bank_mu=mu,
        deadline=deadline,
    )
    probe_source = (
        source if mu is not None and stats["bank_mu"] == mu else "emitter dictionary probes"
    )
    return ir, kmx, {**stats, "mu_method": probe_source, "mu_probe_notes": notes}


def finish_candidate(
    family,
    mask,
    out,
    k,
    kmx_text,
    *,
    expected_words,
    max_toffolis=203,
    pair=False,
    ir_dir=None,
    max_drift=0.0,
):
    """Certify physical readout against the chosen table and publish a fresh family.

    expected_words is the full table or the five compiled output columns.
    The primary output is fixed to the requested table. A paired successor
    may restore its frozen output or propagate a legal dead-word XOR.
    The primary gate cap is optional; positive integrated savings are mandatory.
    """
    from hashlib import sha256
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import kickmix as km
    import numpy as np

    from evidence import _family_format, _geometry, _program, accept_candidate, require
    from h9_drop import planes, refit_neighbor

    family, mask, out = Path(family).resolve(), Path(mask).resolve(), Path(out).resolve()
    require(0 <= k < 15 and not (pair and k == 14), "invalid slot or successor")
    require(out != family and family not in out.parents, "output inside source family")
    if out.exists():
        raise FileExistsError(out)
    fmt = _family_format(family)
    with np.load(family / "submission.npz", allow_pickle=False) as src:
        frozen = src["angle_words"]
        edges = src["tree_edges"]
    word_sha = lambda w: sha256(np.asarray(w, dtype="<i8").tobytes(order="C")).hexdigest()
    require(
        word_sha(frozen) == "52fb2fbd1d234cba14e6fe2c94979d6224a02799ef95dc8e92bc65c164f18163",
        "frozen words do not match pinned V91",
    )
    require(
        sha256(mask.read_bytes()).hexdigest()
        == "0218f53ffaa81e6001be40c48c9193cc4b5695f9d76115c2fdfd407d87bd74ab",
        "wrong QV2 mask",
    )
    requested = np.asarray(expected_words)
    window = slice(5 * k, 5 * k + 5)
    require(
        np.issubdtype(requested.dtype, np.integer)
        and np.all((requested >= 0) & (requested <= 127)),
        "word inputs outside uint7",
    )
    require(
        requested.shape in (frozen.shape, frozen[:, window].shape),
        "unexpected expected_words shape",
    )
    intended = frozen.copy()
    intended[:, window] = requested[:, window] if requested.shape == frozen.shape else requested
    if requested.shape == frozen.shape:
        require(np.array_equal(requested, intended), "expected table changes a nonprimary slot")
    geom, original_u = _geometry(frozen, edges)
    mask_array = np.load(mask, allow_pickle=False)
    require(
        mask_array.dtype == np.bool_ and mask_array.shape == frozen.shape, "incompatible QV2 mask"
    )
    changed = intended != frozen
    require(not np.any(changed & ~(geom & mask_array)), "expected table changes a protected word")
    new_geom, expected_u = _geometry(intended, edges)
    require(np.array_equal(geom, new_geom), "expected table changes support")
    drift = float(np.max(np.abs(expected_u - original_u)))
    require(drift <= max_drift, f"expected table has excessive float64 u drift {drift} > {max_drift}")
    primary = _program(km.Circuit(kmx_text))
    gate_count = primary[3]["CCX"]
    require(
        max_toffolis is None or gate_count <= max_toffolis,
        f"k{k} actual CCX count {gate_count} exceeds {max_toffolis}",
    )
    companions = {}
    if pair:
        ir_path = Path(ir_dir) if ir_dir is not None else family.parent / "ir"
        successor = k + 1
        next_window = slice(5 * successor, 5 * successor + 5)
        # Retain identical successor words when possible. A shared eligible
        # delta preserves the original physical transition on overlapping cells.
        num_ok = np.ones_like(geom, dtype=bool) if max_drift > 0 else numeric_mask(frozen, edges)
        eligible = (geom & mask_array & num_ok)[:, next_window]
        shared = np.where(eligible, intended[:, window] ^ frozen[:, window], 0)
        for use_shared in [False, True] if shared.any() else [False]:
            intended[:, next_window] = frozen[:, next_window] ^ (shared if use_shared else 0)
            text = refit_neighbor(
                json.loads((ir_path / f"angle_k_{successor}.ir.json").read_text()),
                planes(intended, k),
                planes(intended, successor),
                family / f"angle_k_{successor}.{fmt}",
            )
            if text is not None:
                companions[successor] = text
                break
        require(successor in companions, f"k{successor} bidirectional refit failed")

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".k14-certificate-", dir=out.parent) as tmp:
        stage = Path(tmp) / "checked"
        report = accept_candidate(family, k, kmx_text, mask, stage, companions=companions)
        require(report["source_ccx_per_pass"] == 3304, "source family differs from V91 cost")
        require(
            report["changed_live_words"] == 0 and report["max_abs_float64_u_difference"] <= max_drift,
            "integrated live-word or drift check failed",
        )
        with np.load(stage / "dfthcsos" / "submission.npz", allow_pickle=False) as candidate:
            actual = candidate["angle_words"]
            if not pair and k < 14:
                # The unchanged suffix is reversible. Allow its measured dead-only
                # propagation while requiring all earlier and primary words verbatim.
                require(
                    np.array_equal(actual[:, : 5 * k + 5], intended[:, : 5 * k + 5]),
                    "primary readout mismatch",
                )
                intended[:, 5 * k + 5 :] = actual[:, 5 * k + 5 :]
            require(
                np.array_equal(actual, intended), "integrated readouts disagree with expected_words"
            )
            with np.load(family / "submission.npz", allow_pickle=False) as source:
                require(set(candidate.files) == set(source.files), "NPZ field set changed")
                for key in source.files:
                    original, new = source[key], candidate[key]
                    require(
                        original.shape == new.shape and original.dtype == new.dtype,
                        f"NPZ layout changed: {key}",
                    )
                    if key != "angle_words":
                        require(
                            original.tobytes() == new.tobytes(), f"frozen NPZ field changed: {key}"
                        )
        changed_slots = {k, *companions}
        for i in sorted(set(range(15)) - changed_slots):
            name = f"angle_k_{i}.{fmt}"
            require(
                report["candidate_loader_sha256"][name] == report["source_loader_sha256"][name],
                f"k{i} source bytes changed",
            )
        report.update(
            {
                "mode": "primary_plus_successor" if pair else "isolated",
                "primary_slot": int(k),
                "primary_ccx_cap": max_toffolis,
                "primary_ccx_actual": int(gate_count),
                "source_angle_words_sha256_i64le": word_sha(frozen),
                "expected_angle_words_sha256_i64le": word_sha(intended),
                "candidate_angle_words_sha256_i64le": word_sha(actual),
                "intended_table_mismatches": 0,
                "unchanged_loader_slots_sha256_verified": sorted(set(range(15)) - changed_slots),
                "source_total_toffolis_from_frozen_cost_model": 6500
                + 2 * report["source_ccx_per_pass"],
                "candidate_total_toffolis_from_frozen_cost_model": 6500
                + 2 * report["candidate_ccx_per_pass"],
            }
        )
        (stage / "evidence.json").write_text(json.dumps(report, indent=2) + "\n")
        out.mkdir()
        try:
            stage.rename(out)
        except BaseException:
            out.rmdir()
            raise
    return report


CORE_SCHEDULES = {
    12: ((6, 8), (82, 125, 165, 206), (8, 8, 8), (86, 81, 83)),
    14: ((6, 9), (82, 121, 161, 202), (7, 8, 8), (78, 81, 83)),
}


def _add(piv, v):
    while v:
        h = v.bit_length() - 1
        if h not in piv:
            piv[h] = v
            return True
        v ^= piv[h]
    return False


def _pivots(vectors):
    piv = {}
    for v in vectors:
        _add(piv, v)
    return piv


def _orthogonal(vectors, width):
    piv = _pivots(vectors)
    ker = []
    for i in range(width):
        if i in piv:
            continue
        x = 1 << i
        for j in sorted(piv):
            x |= ((x & piv[j]).bit_count() % 2) << j
        ker.append(x)
    return ker


def _pack_coordinates(x, indices):
    return sum(((x >> j) & 1) << i for i, j in enumerate(indices))


def _expand_coordinates(x, indices):
    return sum(((x >> i) & 1) << j for i, j in enumerate(indices))


def _core_factors(ir, lows):
    # Bank zero suffices for the regular low profiles. A common tag above the
    # sixteen truth bits checks that each old word enters through its invariant.
    d = {"1": 65535}
    for i in range(11):
        d[f"x{i}"] = sum(((l >> i) & 1) << l for l in range(16))
    for w, (i, j) in enumerate(((0, 1), (0, 2), (1, 2), (0, 3), (1, 3))):
        tag = 1 << (16 + w)
        d[f"o{w}_5"] = tag
        d[f"o{w}_6"] = tag ^ (d[f"x{i}"] & d[f"x{j}"])
    forms = {f["name"]: f["terms"] for f in ir["linear_forms"]}

    def val(name):
        if name in d:
            return d[name]
        return reduce(xor, (val(t) for t in forms[name]), 0)

    profiles = {}
    for f in ir["features"]:
        u, v = [reduce(xor, (val(t) for t in inp.split(" ^ ")), 0) for inp in f["inputs"]]
        if (u | v) >> 16:
            raise ValueError(f"unpaired previous-word dependency at {f['name']}")
        d[f["name"]] = u & v
        if f["kind"] == "product":
            profiles[f["name"]] = tuple(
                _pack_coordinates(x ^ (65535 if x & 1 else 0), lows) for x in (u, v)
            )
    return profiles


def _local_output_coords(masks, group, later):
    trailing = _pivots(masks[j] for j in later)
    tails = sorted(trailing, reverse=True)
    local, representatives, used = {}, [], {}
    for j in group:
        w = masks[j]
        for h in tails:
            if (w >> h) & 1:
                w ^= trailing[h]
        coeff = 0
        while w:
            h = w.bit_length() - 1
            if h not in local:
                tag = 1 << len(local)
                local[h] = w, tag
                representatives.append(w)
                coeff ^= tag
                break
            row, tag = local[h]
            w ^= row
            coeff ^= tag
        used[j] = coeff
    return used, representatives


def _family_census(ker, m, kept):
    a = len(kept)
    mask = (1 << a) - 1
    one, two = defaultdict(list), defaultdict(list)
    phi = 0
    # Every nonzero element exactly once in Gray-code order.
    for i in range(1, 1 << len(ker)):
        phi ^= ker[(i & -i).bit_length() - 1]
        rows = [(phi >> (a * j)) & mask for j in range(m)]
        r = sorted(set(rows) - {0})
        if len(r) == 1:
            one[r[0]].append(sum((v != 0) << j for j, v in enumerate(rows)))
        elif len(r) in (2, 3) and (len(r) == 2 or r[0] ^ r[1] == r[2]):
            h, t, _ = sorted({r[0], r[1], r[0] ^ r[1]})
            u = sum((v in (h, h ^ t)) << j for j, v in enumerate(rows))
            w = sum((v in (t, h ^ t)) << j for j, v in enumerate(rows))
            two[h, t].append(u | (w << m))

    def low_hex(f):
        return hex(_expand_coordinates(f, kept))

    def original_basis(values):
        piv = {}
        return [v for v in sorted(values) if _add(piv, v)]

    rank_one = [
        {
            "low": low_hex(h),
            "count": len(vals),
            "output_basis": list(map(hex, original_basis(vals))),
        }
        for h, vals in sorted(one.items())
    ]
    rank_two = []
    for (h, t), vals in sorted(two.items()):
        basis_pairs = [(v & ((1 << m) - 1), v >> m) for v in original_basis(vals)]
        support_rank = len(_pivots(y for pair in basis_pairs for y in pair))
        rank_two.append(
            {
                "low_pair": [low_hex(h), low_hex(t)],
                "count_exact_rank_two": len(vals),
                "rank_one_on_this_pair": sum(len(one.get(x, ())) for x in (h, t, h ^ t)),
                "rank_two_span_basis": [[hex(u), hex(v)] for u, v in basis_pairs],
                "output_component_rank": support_rank,
                "all_basis_components_independent": support_rank == 2 * len(basis_pairs),
            }
        )
    return rank_one, rank_two


def stage_a_core_audit(ir, k):
    """Certify annihilators of compiled plane cells; this does not recover search history."""
    special, cuts, widths, expected_ranks = CORE_SCHEDULES[k]
    lows = [l for l in range(1, 16) if l not in special]
    profiles = _core_factors(ir, lows)
    read = ir["readout"]
    masks = {j: 0 for j in profiles}
    for row in read["rows"]:
        bit = 1 << (7 * row["word"] + row["bit"])
        for c in row["terms"]:
            name = read["columns"][c]
            if name in masks:
                masks[name] ^= bit
    groups = [[f"p{j}" for j in range(cuts[g], cuts[g + 1])] for g in range(3)]
    for g in (1, 2):
        groups[g].append(f"p{cuts[-1] + g - 1}")
    terminal = f"p{cuts[-1] + 2}"
    if profiles.get(terminal) != (0, 0) or set(profiles) != set(sum(groups, []) + [terminal]):
        raise ValueError("the product list does not match the pinned schedule")
    report = {"k": k, "regular_lows_lsb_first": lows, "terminal": terminal, "blocks": []}
    for gi, group in enumerate(groups):
        used, reps = _local_output_coords(masks, group, sum(groups[gi + 1 :], []))
        m = len(reps)
        killed = _orthogonal([y for j in group for y in profiles[j]], len(lows))
        kill_pivots = set(_pivots(killed))
        kept = [j for j in range(len(lows)) if j not in kill_pivots]
        a = len(kept)
        cells = []
        for j in group:
            for y in profiles[j]:
                compressed = _pack_coordinates(y, kept)
                cells.append(sum(compressed << (a * b) for b in range(m) if (used[j] >> b) & 1))
        ker = _orthogonal(cells, m * a)
        rank = m * a - len(ker)
        if m != widths[gi] or rank != expected_ranks[gi] or len(ker) > 18:
            raise ValueError(f"block {gi + 1} has unexpected dimensions {(m, a, rank)}")
        r1, r2 = _family_census(ker, m, kept)
        report["blocks"].append(
            {
                "block": gi + 1,
                "products": group,
                "quotient_output_basis_physical": list(map(hex, reps)),
                "product_mask_in_quotient": {j: hex(used[j]) for j in group},
                "killed_low_basis": list(map(hex, killed)),
                "low_dimension_after_kill": a,
                "independent_cells": rank,
                "reduced_codimension": len(ker),
                "rank_one_families": r1,
                "rank_two_families": r2,
            }
        )
    return report


def numeric_mask(words, edges):
    import numpy as np

    u = np.zeros((len(words), 76), dtype=np.float64)
    u[:, 0] = 1.0
    available = np.empty(words.shape, dtype=bool)
    for i, (p, c) in enumerate(edges):
        up, uc = u[:, p].copy(), u[:, c].copy()
        available[:, i] = (up == 0) & (uc == 0)
        angle = np.pi * (words[:, i] / 64)
        co, si = np.cos(angle), np.sin(angle)
        u[:, p], u[:, c] = co * up - si * uc, si * up + co * uc
    return available


_FIRST_SCREEN = {}


def first_screen(banks, d, special, k):
    key = (k, tuple(special))
    if key in _FIRST_SCREEN:
        return _FIRST_SCREEN[key]
    fixed_mask = (1 << 76) - 1
    change = [0] * 14
    reg = [i for i in range(1, 16) if i not in special]
    for b, bank in enumerate(banks):
        for _, low, _ in bank.moves:
            change[13 if low == 0 else reg.index(low)] |= 1 << b
    values = [[assemble_column(banks, 1 << (i * d + q)) for q in range(d)] for i in range(13)]
    C = [0] * d
    options = []
    for i in range(1, 8192):
        f = i ^ (i >> 1)
        t = (i & -i).bit_length() - 1
        C = [a ^ b for a, b in zip(C, values[t])]
        movable = reduce(int.__or__, (change[j] for j in ids(f)), 0)
        if f.bit_count() % 2:
            movable |= change[13]
        fixed = fixed_mask ^ movable
        options.append((d - len(independent([c & fixed for c in C])), f))
    _FIRST_SCREEN[key] = options
    return options


def warm_codes(root, k, words, special):
    from h9_drop import planes, slot_structure

    ir = json.loads((root / "ir" / f"angle_k_{k}.ir.json").read_text())
    try:
        *_, lows, labels = slot_structure(ir, planes(words, k - 1))
    except (KeyError, ValueError):
        return {}
    return {l: v for l, v in zip(lows, labels) if l in special}


def worker_init(root):
    global H
    sys.path.insert(0, str(root))
    from no_pfix import _compiler

    H = _compiler()


def resolve_bundle(source, out):
    from zipfile import ZipFile
    from hashlib import sha256

    source = Path(source).resolve()
    if source.is_dir() and (source / "family" / "submission.npz").is_file() and not (source / "SHA256.json").is_file():
        return source
    if source.is_dir() and (source / "SHA256.json").is_file():
        root = source
    else:
        if source.is_dir():
            source = source / "v91_affine_cpu.zip"
        root = out / "bundle"
        root.mkdir()
        with ZipFile(source) as archive:
            for member in archive.infolist():
                dest = (root / member.filename).resolve()
                if root not in dest.parents:
                    raise ValueError("invalid bundle member")
            archive.extractall(root)
    manifest = (root / "SHA256.json").read_bytes()
    if (
        sha256(manifest).hexdigest()
        != "cb900555bbd5fe566999e022454ba95969d885e1ccd1b0a3424a91acc78fd69e"
    ):
        raise ValueError("unexpected bundle manifest")
    for name, expected in json.loads(manifest).items():
        if sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"bundle checksum mismatch: {name}")
    return root


def main():
    import multiprocessing
    import shutil
    from concurrent.futures import wait, FIRST_COMPLETED

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", help="zip, directory containing the zip, or extracted bundle")
    parser.add_argument("out", type=Path, help="new Kaggle output directory")
    parser.add_argument("--slot", type=int, choices=range(15), default=14)
    parser.add_argument("--pair", action="store_true", help="refit k+1 back to frozen outputs")
    parser.add_argument("--cap", type=int, default=203)
    parser.add_argument(
        "--stop-at", type=int, help="stop scheduling new seeds at this actual primary cost"
    )
    parser.add_argument("--trials", type=int, default=96)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--seed", type=int, default=14)
    parser.add_argument(
        "--special", action="append", help="two comma-separated special lows; repeatable"
    )
    parser.add_argument("--all-splits", action="store_true", help="try all pairs from 3..15")
    parser.add_argument("--sizes", help="comma-separated output block widths")
    parser.add_argument("--codims", help="comma-separated target codimensions, in block order")
    parser.add_argument("--draws", type=int, default=120)
    parser.add_argument("--cover-seconds", type=float, default=60)
    parser.add_argument("--affine-seconds", type=float, default=180)
    parser.add_argument("--probe-seconds", type=float, default=40)
    parser.add_argument("--mu-seconds", type=float, default=30)
    cores = parser.add_mutually_exclusive_group()
    cores.add_argument(
        "--require-four",
        dest="require_four",
        action="store_true",
        help="require four rank-one plus two rank-two in G1 (default)",
    )
    cores.add_argument(
        "--adaptive-core",
        dest="require_four",
        action="store_false",
        help="also try smaller rank-one cores and additional rank-two pairs",
    )
    parser.set_defaults(require_four=True)
    parser.add_argument(
        "--flex-cache", action="store_true", help="price short selector sets after reconstruction"
    )
    parser.add_argument(
        "--audit-ir", action="store_true", help="only enumerate archived k12/k14 low-rank cores"
    )
    parser.add_argument(
        "--screen-only", action="store_true", help="only compute strict rank-one upper bounds"
    )
    parser.add_argument(
        "--geo-mask",
        action="store_true",
        help="allow all geometrically dead words (max float64 u drift <= 1e-12 instead of 0.0)",
    )
    args = parser.parse_args()
    if args.slot == 14 and args.pair:
        parser.error("k14 is terminal; use --slot 13 --pair to refit k14")
    if args.all_splits and args.special:
        parser.error("choose --all-splits or --special")
    if (
        min(
            args.trials,
            args.draws,
            args.cap,
            args.cover_seconds,
            args.affine_seconds,
            args.probe_seconds,
            args.mu_seconds,
        )
        <= 0
    ):
        parser.error("cost and search budgets must be positive")
    if not __debug__:
        parser.error("the physical compiler requires assertions")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    root = resolve_bundle(args.bundle, out)
    if args.audit_ir:
        report = [
            stage_a_core_audit(json.loads((root / "ir" / f"angle_k_{k}.ir.json").read_text()), k)
            for k in (12, 14)
        ]
        (out / "core_audit.json").write_text(json.dumps(report, indent=2) + "\n")
        print(out / "core_audit.json")
        return 0
    for name in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    cfg = vars(args).copy()
    cfg.update(
        root=str(root),
        out=str(out),
        sizes=[int(s) for s in args.sizes.split(",")] if args.sizes else None,
        codims=[int(s) for s in args.codims.split(",")] if args.codims else None,
    )
    default_pairs = {
        2: (5, 13),
        3: (7, 3),
        4: (3, 7),
        6: (4, 11),
        8: (11, 4),
        9: (13, 7),
        10: (7, 6),
        12: (6, 8),
        13: (11, 3),
        14: (6, 9),
    }
    if args.all_splits:
        from itertools import combinations

        cfg["special"] = list(combinations(range(3, 16), 2))
    elif args.special:
        cfg["special"] = [tuple(map(int, s.split(","))) for s in args.special]
    else:
        cfg["special"] = list(
            dict.fromkeys([default_pairs.get(args.slot, (6, 9)), (4, 8), (5, 11)])
        )
    (out / "arguments.json").write_text(json.dumps(cfg, indent=2) + "\n")
    if args.screen_only:
        worker_init(root)
        import numpy as np
        from evidence import _geometry

        with np.load(root / "family" / "submission.npz", allow_pickle=False) as z:
            w, edges = z["angle_words"], z["tree_edges"]
        raw = np.load(root / "qv2_dead_mask.npy", allow_pickle=False) & _geometry(w, edges)[0]
        num_ok = np.ones_like(raw, dtype=bool) if args.geo_mask else numeric_mask(w, edges)
        mask = (raw & num_ok)[:, 5 * args.slot : 5 * args.slot + 5]
        grid, codec = make_grid(w, args.slot)
        result = []
        for special in split_order(mask, cfg["special"]):
            reg = [i for i in range(1, 16) if i not in special]
            options = first_screen(make_banks(grid, codec, mask, reg), codec.n, special, args.slot)
            hist = {}
            for n, _ in options:
                hist[n] = hist.get(n, 0) + 1
            moved = [b for b in range(1, 76) if any(mask[b * 16 + l].any() for l in [0, *reg])]
            result.append(
                dict(
                    special=special,
                    geometric_marked=int(raw[:, 5 * args.slot : 5 * args.slot + 5].sum()),
                    strict_words=int(mask.sum()),
                    frozen_regular_banks=75 - len(moved),
                    strict_special_words=[int(mask[c:1216:16].sum()) for c in special],
                    fixed_bank_kernel_bound=hist,
                    eligible_f=[hex(f) for n, f in options if n >= 4],
                )
            )
        (out / "screen.json").write_text(json.dumps(result, indent=2) + "\n")
        print(out / "screen.json")
        return 0
    record = None
    stop_at = args.stop_at if args.stop_at is not None else args.cap
    with (out / "trials.jsonl").open("x", buffering=1) as log:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=worker_init,
            initargs=(root,),
        ) as pool:
            next_seed = 0
            pending = set()
            stop = False
            while pending or (not stop and next_seed < args.trials):
                while not stop and len(pending) < args.workers and next_seed < args.trials:
                    pending.add(pool.submit(run_trial, cfg, next_seed))
                    next_seed += 1
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for job in finished:
                    report = job.result()
                    log.write(json.dumps(report) + "\n")
                    print(
                        report["trial"],
                        report["status"],
                        report.get("reason", report.get("candidate")),
                        flush=True,
                    )
                    if report["status"] == "accepted":
                        if record is None or (report["per_pass"], report["stats"]["toffolis"]) < (
                            record["per_pass"],
                            record["stats"]["toffolis"],
                        ):
                            record = report
                        stop |= report["stats"]["toffolis"] <= stop_at
    if record is None:
        print("Search budget exhausted. No certified candidate.", flush=True)
        return 2
    best = Path(record["candidate"])
    shutil.copytree(best, out / "dfthcsos")
    for name in ("evidence.json", "plant.json", "factor_witness.json"):
        shutil.copyfile(best.parent / name, out / name)
    print(out / "dfthcsos", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
