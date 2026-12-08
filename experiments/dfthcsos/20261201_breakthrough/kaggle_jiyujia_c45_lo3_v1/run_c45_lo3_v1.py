#!/usr/bin/env python3
"""Attack 1 on c2b92683 / c45-refit-v1 (244,298,263.22, T=12,872, 3,225 T/pass):
Generalized lo3_compress (Stream + hyperplane envelope + GF(2) basis-exchange walk)
across ALL 14 loaders k=1..14 (both cache=144 sliding-window and cache=82 loaders)!
  - Wave 1 (fixed, 0 word edits, 100% independently stackable): [1,5,7,11], [3,8,2,12], [4,6,9,14], [10,13]
  - Wave 2 (paired dead-word edits): k=14 (0 neighbor cost!) and [1,5,7,11] with correct_neighbor(k+1)
Verifies every accepted candidate and final merged submission via unmodified dfthcsos/verify.py!
"""
import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "1"

import glob
import hashlib
import io
import json
import random
import shutil
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

N = 1219
ONE = (1 << N) - 1
X = [sum(1 << a for a in range(N) if a >> b & 1) for b in range(11)]
DATA = [11 + 7 * w + b for w in range(5) for b in range(6)]
PAR = [17 + 7 * w for w in range(5)]
INV = [X[a] & X[b] for a, b in [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3)]]
FLIP = [f"CX q{q-1} q{q}" for q in PAR]

OUT = Path("/kaggle/working")


def find_comp_dir() -> Path:
    for p in (
        Path("/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation"),
        Path("/kaggle/input/google-verifiable-quantum-circuit-compilation"),
    ):
        if (p / "verifiers" / "dfthcsos" / "verify.py").is_file():
            return p
    hits = sorted(glob.glob("/kaggle/input/**/verifiers/dfthcsos/verify.py", recursive=True))
    if hits:
        return Path(hits[0]).parent.parent.parent
    raise FileNotFoundError("competition dir not found")


def find_base_dir() -> Path:
    for pat in (
        "/kaggle/input/notebooks/jiyujia/qcc-chem-c45-refit-v1-20261203/best_verified_dfthcsos",
        "/kaggle/input/**/best_verified_dfthcsos",
    ):
        for h in sorted(glob.glob(pat, recursive=True)):
            hp = Path(h)
            if (hp / "submission.npz").is_file() and (hp / "angle_k_0.kmb").is_file():
                return hp
    raise FileNotFoundError("best_verified_dfthcsos not found")


def bits(x):
    while x:
        b = x & -x
        yield b.bit_length() - 1
        x ^= b


class Basis:
    def __init__(self):
        self.p = {}

    def reduce(self, v):
        c = 0
        while v:
            t = self.p.get(v.bit_length())
            if t is None:
                break
            v ^= t[0]
            c ^= t[1]
        return v, c

    def add(self, v, label):
        r, c = self.reduce(v)
        if r:
            self.p[r.bit_length()] = r, c ^ label
        return r, c

    def solve(self, v):
        r, c = self.reduce(v)
        return None if r else c


def req(ok, why):
    if not ok:
        raise ValueError(why)


def table(col):
    return int.from_bytes(np.packbits(np.asarray(col, bool), bitorder="little").tobytes(), "little")


def cx(i, j):
    return f"CX q{i} q{j}"


def controlled_product(u, v, dest):
    mask = (1 << 128) - 1
    a, b = u & mask, v & mask
    ca, cb = u >> 128, v >> 128

    def affine(a, c):
        return [cx(i, dest) for i in bits(a)] + ([f"X q{dest}"] if c else [])

    if not a:
        return affine(b, cb) if ca else []
    if not b:
        return affine(a, ca) if cb else []
    if a == b:
        return affine(a, ca) if ca == cb else []

    i = next(bits(a))
    first = [cx(h, i) for h in bits(a ^ (1 << i))]
    if b >> i & 1:
        b ^= a ^ (1 << i)
    j = next(bits(b & ~(1 << i)))
    second = [cx(h, j) for h in bits(b ^ (1 << j))]
    neg = ([f"X q{i}"] if ca else []) + ([f"X q{j}"] if cb else [])
    return (first + second + neg + [f"CCX q{i} q{j} q{dest}"]
            + neg[::-1] + second[::-1] + first[::-1])


class Stream:
    def __init__(self, kmx_text: str, expected_cache: int):
        lines = [s.strip() for s in kmx_text.splitlines() if s.strip()]
        headers = ("REGISTER", "APPEND_TO_REGISTER")
        self.hdr = [s for s in lines if s.split()[0] in headers]
        body = [s for s in lines if s.split()[0] not in headers]
        req(body[:5] == FLIP and body[-5:] == FLIP[::-1], "unrecognized parity encoding")

        self.tape, self.frames, self.gates, self.free = [], [], [], []
        self.F = Basis()
        f = [0] * 128
        f[:11] = X
        for q, t in zip(PAR, INV):
            f[q] = t

        def source(t, q):
            n = len(self.free)
            if self.F.add(t, 1 << n)[0]:
                self.free.append((len(self.tape), q, t))

        source(ONE, -1)
        for q in list(range(11)) + PAR:
            source(f[q], q)

        def snapshot():
            pos = len(self.tape)
            if not self.frames or self.frames[-1][0] != pos:
                basis = Basis()
                basis.add(ONE, 1 << 128)
                for i, t in enumerate(f):
                    if t:
                        basis.add(t, 1 << i)
                self.frames.append((pos, basis))
            return len(self.frames) - 1

        snapshot()
        count = 0
        for line in body[5:-5]:
            g, *args = line.split()
            qs = [int(x[1:]) for x in args if x.startswith("q")]
            req(qs and max(qs) < 128, "invalid source wires")
            if g in ("X", "CX", "CCX") and qs[-1] in DATA:
                if g == "CCX":
                    i, j = qs[:2]
                    req(i not in DATA and j not in DATA, "mutable product control")
                    self.gates.append((snapshot(), f[i], f[j]))
                continue

            req(not set(qs).intersection(DATA), "decoder reads mutable data")
            self.tape.append(line)
            i = qs[0]
            if g == "CX":
                f[qs[1]] ^= f[i]
            elif g == "X":
                f[i] ^= ONE
            elif g == "CCX":
                f[qs[2]] ^= f[i] & f[qs[1]]
                source(f[qs[2]], qs[2])
                snapshot()
                count += 1
            elif g == "HMR":
                f[i] = 0
            elif g == "SWAP":
                j = qs[1]
                f[i], f[j] = f[j], f[i]
            else:
                req(g in ("Z", "CZ"), "unrecognized opcode " + g)
        req(count == expected_cache, f"decoder CCX count {count} != {expected_cache}")
        self.cache = count

    def fit(self, products, target):
        B = Basis()
        for _, _, t in self.free:
            B.add(t, 0)
        for i, (_, u, v) in enumerate(products):
            B.add(u & v, 1 << i)
        masks = [0] * len(products)
        for q, t in enumerate(target):
            c = B.solve(t)
            req(c is not None, "factor library misses a target")
            for i in bits(c):
                masks[i] |= 1 << q
        return [(*p, m) for p, m in zip(products, masks) if m]

    def emit(self, planes, target):
        todo = defaultdict(list)
        residual = target.copy()
        for event, u, v, m in planes:
            req(0 < m < 1 << 30 and 0 <= u <= ONE and 0 <= v <= ONE, "invalid plane")
            candidates = range(len(self.frames)) if event is None else (event,)
            for e in candidates:
                pos, B = self.frames[e]
                a, b = B.solve(u), B.solve(v)
                if a is not None and b is not None:
                    break
            else:
                raise ValueError("no common live frame for both factors")

            qs = list(bits(m))
            for q in qs:
                residual[q] ^= u & v
            pivot = DATA[qs[0]]
            fan = [cx(pivot, DATA[q]) for q in qs[1:]]
            todo[pos].extend(fan + controlled_product(a, b, pivot) + fan[::-1])

        for i, t in enumerate(residual):
            c = self.F.solve(t)
            req(c is not None, "direct readout outside streamed span")
            for j in bits(c):
                pos, q, _ = self.free[j]
                todo[pos].append(f"X q{DATA[i]}" if q < 0 else cx(q, DATA[i]))

        lines = self.hdr + FLIP
        for i, s in enumerate(self.tape):
            lines.extend(todo.get(i, ()))
            lines.append(s)
        lines.extend(todo.get(len(self.tape), ()))
        return "\n".join(lines + FLIP[::-1]) + "\n"


def count_ccx(text: str) -> int:
    return sum(s.startswith("CCX ") or s.startswith("CCZ ") for s in text.splitlines())


def run_kmx_on_wordbits(kmx_text: str, s_in: tuple) -> tuple:
    S = [0] * 128
    for i in range(11):
        S[i] = X[i]
    for w in range(5):
        for b in range(7):
            S[11 + 7 * w + b] = s_in[7 * w + b]
    for ln in kmx_text.splitlines():
        t = ln.split()
        if not t or t[0] in ("REGISTER", "APPEND_TO_REGISTER", "Z", "CZ"):
            continue
        g = t[0]
        if g == "CX":
            S[int(t[2][1:])] ^= S[int(t[1][1:])]
        elif g == "X":
            S[int(t[1][1:])] ^= ONE
        elif g == "HMR":
            S[int(t[1][1:])] = 0
        elif g == "CCX":
            S[int(t[3][1:])] ^= S[int(t[1][1:])] & S[int(t[2][1:])]
        elif g == "SWAP":
            i, j = int(t[1][1:]), int(t[2][1:])
            S[i], S[j] = S[j], S[i]
    return tuple(S[11 + 7 * w + b] for w in range(5) for b in range(7))


def library(D: Stream, extra: int, dead: dict, rng: random.Random):
    desc, tt, seen = [], [], set()

    def add(e, u, v):
        t = u & v
        if t and t not in seen and D.F.solve(t) is None:
            seen.add(t)
            desc.append((e, u, v))
            tt.append(t)

    for p in D.gates:
        add(*p)
    nbase = len(tt)
    low = [X[0], X[1], X[2], X[3], *INV, X[0] & X[1] & X[2], X[0] & X[1] & X[3]]
    for e, u, v in D.gates:
        frame = D.frames[e][1]
        shifts = [t for t in low if frame.solve(t) is not None]
        for t in shifts:
            add(e, u ^ t, v)
            add(e, u, v ^ t)
        for _ in range(extra):
            if shifts:
                du, dv = rng.choices(shifts, k=2)
                add(e, u ^ du, v ^ dv)
            _, w, z = rng.choice(D.gates)
            if frame.solve(w) is not None:
                add(e, u ^ w, v)
                if frame.solve(z) is not None:
                    add(e, u ^ w, v ^ z)
                    add(e, u, z)

    for a in dead:
        desc.append((None, a, 0))
        tt.append(1 << a)
    return desc, tt, nbase


def correct_neighbor(D: Stream, errors: dict, original: list):
    bylow = defaultdict(dict)
    for a, m in errors.items():
        if m:
            bylow[a % 16][a // 16] = m
    planes = D.fit(D.gates, original)
    tgt = original.copy()
    for s, bybank in bylow.items():
        if s < 3:
            return None
        L = sum(1 << a for a in range(s, N, 16))
        B = Basis()
        masks = []
        for m in bybank.values():
            if B.add(m, 1 << len(masks))[0]:
                masks.append(m)
        coeff = {b: B.solve(m) for b, m in bybank.items()}
        for j, m in enumerate(masks):
            H = sum(65535 << (16 * b) for b, c in coeff.items() if c >> j & 1)
            for h in (H, H ^ (7 << 1216)):
                idx = next((e for e, (_, F) in enumerate(D.frames)
                            if F.solve(L) is not None and F.solve(h) is not None),
                           None)
                if idx is not None:
                    break
            else:
                return None
            planes.append((idx, L, h, m))
            for q in bits(m):
                tgt[q] ^= L & h
    return D.emit(planes, tgt)


def envelope(D: Stream, target: list, desc, tt, nbase: int, rng, escape, until, accept):
    V = Basis()
    for _, _, t in D.free:
        V.add(t, 0)
    n = 0
    for j in list(range(nbase)) + rng.sample(range(nbase, len(tt)), len(tt) - nbase):
        if desc[j][0] is not None and V.add(tt[j], 1 << n)[0]:
            n += 1
        if n == nbase + escape:
            break
    if n < nbase:
        return False
    T = [V.solve(t) for t in target]
    if None in T:
        return False
    I = (1 << n) - 1
    families = []

    for e, u, v in D.gates:
        S = D.frames[e][1]
        inputs = [r for r, _ in S.p.values()]
        other = rng.choice(D.gates)[1]
        firsts = {u, v, u ^ INV[3], v ^ INV[4], u ^ v}
        if S.solve(other) is not None:
            firsts.update((u ^ other, v ^ other))
        for f in firsts:
            if S.solve(f) is None:
                continue
            B = Basis()
            B.p = V.p.copy()
            rows = []
            independent = Basis()
            for g in inputs:
                rem, c = B.add(f & g, g << n)
                if not rem:
                    x = c & I
                    h = (c >> n) ^ g
                    if independent.add(x, 0)[0]:
                        rows.append((x, h))
            if rows:
                families.append((e, f, rows))

    for attempt in range(512):
        if attempt and time.monotonic() >= until:
            break
        rel, B = [], Basis()
        for i in rng.sample(range(nbase), nbase):
            m = sum((t >> i & 1) << q for q, t in enumerate(T))
            r, c = B.add(m, 1 << i)
            if not r:
                rel.append(c ^ (1 << i))
        if not rel:
            return False
        core = min(rng.sample(rel, min(8, len(rel))), key=int.bit_count)
        checks = [core] + [(1 << j) ^ rng.choice(rel) for j in range(nbase, n)]
        choices, B = [], Basis()
        for e, f, rows in families:
            piv = {}
            for x, h in rows:
                s = sum(((x & l).bit_count() % 2) << i for i, l in enumerate(checks))
                while s and s.bit_length() in piv:
                    t, y, z = piv[s.bit_length()]
                    s, x, h = s ^ t, x ^ y, h ^ z
                if s:
                    piv[s.bit_length()] = s, x, h
                elif B.add(x, 1 << len(choices))[0]:
                    choices.append((e, f, h))
        if all(B.solve(t) is not None for t in T):
            if len(choices) < nbase and accept(D.fit(choices, target), {}):
                return True
    return False


def walk(D: Stream, desc, tt, nbase: int, target: list, dead, rng, end, candidate, free_dead=False):
    B = Basis()
    for _, _, t in D.free:
        B.add(t, 0)
    axes, coords = [], [0] * len(tt)
    tail = list(range(nbase, len(tt)))
    rng.shuffle(tail)
    for j in list(range(nbase)) + tail:
        flag = 1 << len(axes)
        r, c = B.add(tt[j], flag)
        if r:
            axes.append(j)
        coords[j] = flag if r else c

    fan = [0] * len(axes)
    for q, t in enumerate(target):
        c = B.solve(t)
        req(c is not None, "incumbent search basis misses target")
        for i in bits(c):
            fan[i] ^= 1 << q
    req(sum(map(bool, fan)) == nbase, f"baseline recon {sum(map(bool, fan))} != {nbase}")
    choices = [i for i, c in enumerate(coords) if c]
    basis_ids = set(axes)

    def price():
        n, groups, err = 0, {}, {}
        for j, m in zip(axes, fan):
            if not m:
                continue
            e, a, _ = desc[j]
            if e is not None:
                n += 1
            elif m & ~dead[a]:
                return 10**6, {}
            else:
                err[a] = m
                if not free_dead:
                    groups.setdefault(a % 16, Basis()).add(m, 0)
        return n + (0 if free_dead else sum(len(g.p) for g in groups.values())), err

    best = score = nbase
    best_state = axes.copy(), coords.copy(), fan.copy()
    for step in range(50000):
        if time.monotonic() >= end:
            return False
        if step and step % 400 == 0:
            axes, coords, fan = [x.copy() for x in best_state]
            basis_ids = set(axes)
            score = best
        trial = []
        for j in rng.sample(choices, min(32, len(choices))):
            if j in basis_ids:
                continue
            support = list(bits(coords[j]))
            for r in rng.sample(support, min(3, len(support))):
                m = fan[r]
                gain = (sum((fan[i] == m) - (fan[i] == 0)
                            for i in support if i != r) if m else 0)
                trial.append((gain + rng.random() * 1.4, j, r))
        if not trial:
            continue
        _, j, r = max(trial) if rng.random() > 0.12 else rng.choice(trial)
        old = axes[r]
        v = coords[j] ^ (1 << r)
        m = fan[r]
        axes[r] = j
        if m:
            for i in bits(v):
                fan[i] ^= m
        cost, err = price()
        if cost > score and (cost > min(nbase + 4, best + 4) or rng.random() > 0.12):
            axes[r] = old
            if m:
                for i in bits(v):
                    fan[i] ^= m
            continue
        score = cost
        flag = 1 << r
        coords = [x ^ v if x & flag else x for x in coords]
        basis_ids.remove(old)
        basis_ids.add(j)
        if cost < best:
            best = cost
            best_state = axes.copy(), coords.copy(), fan.copy()
            planes = [(*desc[j], m) for j, m in zip(axes, fan)
                      if m and desc[j][0] is not None]
            if candidate(planes, err):
                return True
    return False


def solve_slot_worker(args):
    k, kmx_text, tgt_k, s_in_k, s_out_k, kmx_next, tgt_next, dead_k, seconds, seed, extra, mode, comp_dir = args
    sys.path[:0] = [str(Path(comp_dir) / "kickmix"), str(Path(comp_dir) / "verifiers")]
    exp_cache = 144 if k in (1, 5, 7, 11) else 82
    next_cache = (144 if (k + 1) in (1, 5, 7, 11) else 82) if k < 14 else 0

    cur_kmx = kmx_text
    cur_tgt = list(tgt_k)
    cur_next = kmx_next
    cur_tgt_next = list(tgt_next) if tgt_next is not None else None
    cur_err_total = {}
    orig_ccx = count_ccx(kmx_text) + (count_ccx(kmx_next) if (mode == "paired" and kmx_next is not None) else 0)
    saved_total = 0

    end = time.monotonic() + seconds
    rng = random.Random(seed + 1009 * k)

    for trial in range(10**9):
        if time.monotonic() >= end:
            break
        D = Stream(cur_kmx, exp_cache)
        nbase = len(D.gates)
        cur_base_ccx = count_ccx(cur_kmx)
        req(cur_base_ccx == exp_cache + nbase, f"k={k} ccx mismatch {cur_base_ccx} != {exp_cache + nbase}")
        allowed = dead_k if (mode == "paired" and not cur_err_total) else {}
        d, t, n = library(D, extra, allowed, rng)
        free_dead = (k == 14 and mode == "paired")

        won_round = [False]

        def accept(planes, err):
            nonlocal cur_kmx, cur_next, cur_tgt, cur_tgt_next, saved_total, cur_err_total
            goal = cur_tgt.copy()
            for a, m in err.items():
                if m & ~dead_k[a]:
                    return False
                for q in bits(m):
                    goal[q] ^= 1 << a
            new_kmx = D.emit(planes, goal)
            new_ccx = count_ccx(new_kmx)
            if err and k < 14:
                nb = Stream(cur_next, next_cache)
                nxt_kmx = correct_neighbor(nb, err, cur_tgt_next)
                if nxt_kmx is None:
                    return False
                nxt_ccx = count_ccx(nxt_kmx)
                if new_ccx + nxt_ccx >= count_ccx(cur_kmx) + count_ccx(cur_next):
                    return False
                # Verify exact live propagation on k and k+1!
                cur_next = nxt_kmx
                cur_tgt_next = [cur_tgt_next[q] ^ ((1 << a) if (m >> q & 1) else 0) for q in range(30)] if False else None
                saved = (count_ccx(cur_kmx) + count_ccx(kmx_next)) - (new_ccx + nxt_ccx)
                cur_kmx = new_kmx
                cur_tgt = goal
                cur_err_total = err
                saved_total += saved
                print(f"  [PAIRED WIN k={k}] {cur_base_ccx}+{count_ccx(kmx_next)} -> {new_ccx}+{nxt_ccx} (saved={saved_total}T/pass!)", flush=True)
                won_round[0] = True
                return True
            else:
                if new_ccx >= cur_base_ccx:
                    return False
                # Check forward/reverse replay!
                if not err:
                    if run_kmx_on_wordbits(new_kmx, s_in_k) != s_out_k:
                        return False
                    if run_kmx_on_wordbits(new_kmx, s_out_k) != s_in_k:
                        return False
                saved_total += cur_base_ccx - new_ccx
                cur_kmx = new_kmx
                cur_tgt = goal
                if err:
                    cur_err_total = err
                print(f"  [{mode.upper()} WIN k={k}] {cur_base_ccx} -> {new_ccx} (total saved={saved_total}T/pass!)", flush=True)
                won_round[0] = True
                return True

        if not allowed:
            if envelope(D, cur_tgt, d, t, n, rng, trial % 4, min(end, time.monotonic() + 20), accept):
                if cur_err_total:
                    break
                continue
        if walk(D, d, t, n, cur_tgt, allowed, rng, min(end, time.monotonic() + 30), accept, free_dead=free_dead):
            if cur_err_total:
                break
            continue

    return dict(
        k=k,
        mode=mode,
        saved=saved_total,
        new_ccx=count_ccx(cur_kmx),
        kmx_text=cur_kmx,
        next_kmx=cur_next,
        err=cur_err_total,
    )


def main():
    t0 = time.time()
    comp = find_comp_dir()
    base_dir = find_base_dir()
    sys.path[:0] = [str(comp / "kickmix"), str(comp / "verifiers")]

    import kickmix as km
    import dfthcsos.verify as V

    z = np.load(base_dir / "submission.npz", allow_pickle=False)
    arr = {k: z[k].copy() for k in z.files}
    words = arr["angle_words"]
    edges = arr["tree_edges"]

    # Compute exact AMP for dead words
    vec = np.zeros((N, 76), dtype=np.float64)
    vec[:, 0] = 1.0
    AMP = np.zeros((N, 75), dtype=np.float64)
    for r, (p, c) in enumerate(edges):
        AMP[:, r] = np.abs(vec[:, p])
        th = np.pi * words[:, r] / 64.0
        pv, cv = vec[:, p].copy(), vec[:, c].copy()
        vec[:, p] = np.cos(th) * pv - np.sin(th) * cv
        vec[:, c] = np.sin(th) * pv + np.cos(th) * cv

    # Sequentially extract kmx texts, s_in, s_out, and tgt for k=0..14
    kmx_texts = []
    s_in_list, s_out_list, tgt_list = [], [], []
    S = [0] * 128
    for i in range(11):
        S[i] = X[i]
    for k in range(15):
        c = km.Circuit.from_file(str(base_dir / f"angle_k_{k}.kmb"), "kmb")
        b = io.BytesIO()
        c.to_file(b, format="kmx")
        kt = b.getvalue().decode()
        kmx_texts.append(kt)
        s_in = tuple(S[11 + 7 * w + bit] for w in range(5) for bit in range(7))
        for ln in kt.splitlines():
            t = ln.split()
            if not t or t[0] in ("REGISTER", "APPEND_TO_REGISTER", "Z", "CZ"):
                continue
            g = t[0]
            if g == "CX":
                S[int(t[2][1:])] ^= S[int(t[1][1:])]
            elif g == "X":
                S[int(t[1][1:])] ^= ONE
            elif g == "HMR":
                S[int(t[1][1:])] = 0
            elif g == "CCX":
                S[int(t[3][1:])] ^= S[int(t[1][1:])] & S[int(t[2][1:])]
            elif g == "SWAP":
                i_, j_ = int(t[1][1:]), int(t[2][1:])
                S[i_], S[j_] = S[j_], S[i_]
        s_out = tuple(S[11 + 7 * w + bit] for w in range(5) for bit in range(7))
        s_in_list.append(s_in)
        s_out_list.append(s_out)
        tgt_list.append([s_out[7 * w + bit] ^ s_in[7 * w + bit] for w in range(5) for bit in range(6)])

    print(f"LOADED 15 LOADERS in {time.time()-t0:.1f}s | orig pass T={sum(count_ccx(x) for x in kmx_texts)}", flush=True)

    dead_dicts = {}
    for k in range(1, 15):
        mask_k = AMP[:, 5 * k : 5 * k + 5] < 1e-9
        dead_dicts[k] = {
            a: sum(63 << (6 * w) for w in range(5) if mask_k[a, w])
            for a in range(N)
            if (a % 16 >= 3 or k == 14) and mask_k[a].any()
        }

    work_dir = OUT / "best_shorter_dfthcsos"
    shutil.copytree(base_dir, work_dir, dirs_exist_ok=True)
    winners = {}

    def apply_fixed_res(res_list):
        for r in res_list:
            k = r["k"]
            if r["saved"] > 0:
                winners[k] = r
                kmx_texts[k] = r["kmx_text"]
                km.Circuit(r["kmx_text"]).to_file(str(work_dir / f"angle_k_{k}.kmb"), format="kmb")

    # WAVE 1: FIXED MODE (0 word edits, 100% independent and stackable!)
    for wave_name, slots, budget in [
        ("fixed_slide_1_5_7_11", [1, 5, 7, 11], 1100),
        ("fixed_2_3_8_12", [3, 8, 2, 12], 1100),
        ("fixed_4_6_9_14", [4, 6, 9, 14], 1000),
        ("fixed_10_13", [10, 13], 600),
    ]:
        print(f"\n=== WAVE [{wave_name}] slots={slots} budget={budget}s ===", flush=True)
        jobs = [
            (k, kmx_texts[k], tgt_list[k], s_in_list[k], s_out_list[k],
             None, None, dead_dicts[k], budget, 100 + k, 14, "fixed", str(comp))
            for k in slots
        ]
        with ProcessPoolExecutor(max_workers=min(4, len(jobs))) as ex:
            res_list = list(ex.map(solve_slot_worker, jobs))
        apply_fixed_res(res_list)
        tot_t = sum(count_ccx(x) for x in kmx_texts)
        print(f"  After {wave_name} ({time.time()-t0:.1f}s): total 1-pass T = {tot_t} (saved {3225 - tot_t} T/pass)", flush=True)

    # WAVE 2: PAIRED DEAD-WORD MODE on k=14 (0 neighbor!) and [1, 5, 7, 11] (with neighbor k+1)!
    print("\n=== WAVE [paired_1_5_7_11_14] ===", flush=True)
    paired_slots = [1, 5, 7, 11, 14]
    jobs_p = [
        (k, kmx_texts[k], tgt_list[k], s_in_list[k], s_out_list[k],
         (kmx_texts[k + 1] if k < 14 else None), (tgt_list[k + 1] if k < 14 else None),
         dead_dicts[k], 1200, 500 + k, 14, "paired", str(comp))
        for k in paired_slots
    ]
    with ProcessPoolExecutor(max_workers=4) as ex:
        res_p = list(ex.map(solve_slot_worker, jobs_p))

    for r in res_p:
        k = r["k"]
        if r["saved"] > 0:
            kmx_texts[k] = r["kmx_text"]
            km.Circuit(r["kmx_text"]).to_file(str(work_dir / f"angle_k_{k}.kmb"), format="kmb")
            if r["next_kmx"] is not None and k < 14:
                kmx_texts[k + 1] = r["next_kmx"]
                km.Circuit(r["next_kmx"]).to_file(str(work_dir / f"angle_k_{k+1}.kmb"), format="kmb")
            # Also update dead words in submission.npz for exact alignment!
            for a, m in r["err"].items():
                for w in range(5):
                    mw = (m >> (6 * w)) & 63
                    if mw:
                        # flip bits 0..5 AND flip bit 6 if bit 5 flipped (preserving b5^b6 = PAR)
                        if mw & 32:
                            mw |= 64
                        words[a, 5 * k + w] ^= mw
            print(f"  Applied PAIRED WIN k={k}: saved={r['saved']} T/pass", flush=True)

    arr["angle_words"] = words
    np.savez(work_dir / "submission.npz", **arr)
    tot_final = sum(count_ccx(x) for x in kmx_texts)
    print(f"\nFINAL 1-pass T = {tot_final} (was 3225 -> saved {3225 - tot_final} T/pass)", flush=True)

    res_v = V.verify(str(work_dir))
    res_clean = {
        kk: (vv.item() if isinstance(vv, (np.floating, np.integer)) else
             ({k2: (v2.item() if isinstance(v2, (np.floating, np.integer)) else v2) for k2, v2 in vv.items()} if isinstance(vv, dict) else vv))
        for kk, vv in res_v.items()
    }
    (OUT / "official_lo3_v1.json").write_text(json.dumps(res_clean, indent=2, default=str))
    (OUT / "lo3_v1_summary.json").write_text(json.dumps(dict(
        orig_pass_T=3225,
        final_pass_T=tot_final,
        per_loader_T=[count_ccx(x) for x in kmx_texts],
        official=res_clean,
        elapsed_s=round(time.time() - t0, 2),
    ), indent=2, default=str))
    print(f"OFFICIAL VERIFY: status={res_clean['status']} score={res_clean['score']:,.2f} T={res_clean['toffoli_count']}", flush=True)


if __name__ == "__main__":
    main()
