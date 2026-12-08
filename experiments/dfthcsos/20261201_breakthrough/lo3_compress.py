"""Search the attached V91 family. Bit a of a truth table is address a."""
import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import hashlib
import json
import random
import sys
import tempfile
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

N = 1219
ONE = (1 << N) - 1
X = [sum(1 << a for a in range(N) if a >> b & 1) for b in range(11)]
DATA = [11 + 7*w + b for w in range(5) for b in range(6)]
PAR = [17 + 7*w for w in range(5)]
INV = [X[a] & X[b] for a, b in [(0,1), (0,2), (1,2), (0,3), (1,3)]]
FLIP = [f"CX q{q-1} q{q}" for q in PAR]
WORD_HASH = "52fb2fbd1d234cba14e6fe2c94979d6224a02799ef95dc8e92bc65c164f18163"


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
    import numpy as np
    return int.from_bytes(np.packbits(col, bitorder="little").tobytes(), "little")


def delta(words, k):
    d = words[:, 5*k:5*k+5] ^ words[:, 5*k-5:5*k]
    req(((d >> 5 & 1) == (d >> 6 & 1)).all(), "word parity changes")
    return [table(d[:, w] >> b & 1) for w in range(5) for b in range(6)]


def cx(i, j):
    return f"CX q{i} q{j}"


def controlled_product(u, v, dest):
    # Bits 0..127 label physical wires. Bit 128 denotes the constant.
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
    # Wire i now holds a. Rewrite b in the transformed basis.
    if b >> i & 1:
        b ^= a ^ (1 << i)
    j = next(bits(b & ~(1 << i)))
    second = [cx(h, j) for h in bits(b ^ (1 << j))]
    neg = ([f"X q{i}"] if ca else []) + ([f"X q{j}"] if cb else [])
    return (first + second + neg + [f"CCX q{i} q{j} q{dest}"]
            + neg[::-1] + second[::-1] + first[::-1])


class Stream:
    def __init__(self, path, expected_cache):
        lines = [s.strip() for s in path.read_text().splitlines() if s.strip()]
        headers = ("REGISTER", "APPEND_TO_REGISTER")
        self.hdr = [s for s in lines if s.split()[0] in headers]
        body = [s for s in lines if s.split()[0] not in headers]
        req(body[:5] == FLIP and body[-5:] == FLIP[::-1],
            "unrecognized parity encoding")

        self.tape, self.frames, self.gates, self.free = [], [], [], []
        self.F = Basis()
        f = [0]*128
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
            return len(self.frames)-1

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
        req(count == expected_cache, "decoder CCX count mismatch")
        self.cache = count

    def fit(self, products, target):
        B = Basis()
        for _, _, t in self.free:
            B.add(t, 0)
        for i, (_, u, v) in enumerate(products):
            B.add(u & v, 1 << i)
        masks = [0]*len(products)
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
            req(0 < m < 1 << 30 and 0 <= u <= ONE and 0 <= v <= ONE,
                "invalid plane")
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


def library(D, extra, dead, rng):
    # Real entries are (frame,u,v). Virtual entries toggle one intermediate address.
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
    req(nbase == 96, "unexpected baseline plane dictionary")
    low = [X[0], X[1], X[2], *INV, X[0] & X[1] & X[2]]
    for e, u, v in D.gates:
        frame = D.frames[e][1]
        shifts = [t for t in low if frame.solve(t) is not None]
        for t in shifts:
            add(e, u ^ t, v)
            add(e, u, v ^ t)
        for _ in range(extra):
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


def correct_neighbor(D, errors, original):
    bylow = defaultdict(dict)
    for a, m in errors.items():
        if m:
            bylow[a % 16][a // 16] = m
    planes = D.fit(D.gates, original)
    tgt = original.copy()
    for s, bybank in bylow.items():
        req(s >= 3, "unsupported tail repair")
        L = sum(1 << a for a in range(s, N, 16))
        B = Basis()
        masks = []
        for m in bybank.values():
            if B.add(m, 1 << len(masks))[0]:
                masks.append(m)
        coeff = {b: B.solve(m) for b, m in bybank.items()}
        for j, m in enumerate(masks):
            H = sum(65535 << (16*b) for b, c in coeff.items() if c >> j & 1)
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


def envelope(D, target, desc, tt, rng, escape, until, accept):
    # Work modulo free direct readout. Outside directions allow the search
    # to leave the truth span of the original 96 products.
    V = Basis()
    for _, _, t in D.free:
        V.add(t, 0)
    n = 0
    for j in list(range(96)) + rng.sample(range(96, len(tt)), len(tt)-96):
        if desc[j][0] is not None and V.add(tt[j], 1 << n)[0]:
            n += 1
        if n == 96 + escape:
            break
    req(n >= 96, "dependent incumbent modulo free readout")
    T = [V.solve(t) for t in target]
    req(None not in T, "unrepresented target")
    I = (1 << n)-1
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
        for i in rng.sample(range(96), 96):
            m = sum((t >> i & 1) << q for q, t in enumerate(T))
            r, c = B.add(m, 1 << i)
            if not r:
                rel.append(c ^ (1 << i))
        req(bool(rel), "no output-mask dependency")
        core = min(rng.sample(rel, min(8, len(rel))), key=int.bit_count)
        checks = [core] + [(1 << j) ^ rng.choice(rel) for j in range(96, n)]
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
            req(len(choices) <= 95, "hyperplane dimension mismatch")
            if accept(D.fit(choices, target), {}):
                return True
    return False


def walk(D, desc, tt, nbase, target, dead, rng, end, candidate):
    # Exchange basis columns while tracking the exact output fanouts.
    B = Basis()
    for _, _, t in D.free:
        B.add(t, 0)
    axes, coords = [], [0]*len(tt)
    tail = list(range(nbase, len(tt)))
    rng.shuffle(tail)
    for j in list(range(nbase)) + tail:
        flag = 1 << len(axes)
        r, c = B.add(tt[j], flag)
        if r:
            axes.append(j)
        coords[j] = flag if r else c

    fan = [0]*len(axes)
    for q, t in enumerate(target):
        c = B.solve(t)
        req(c is not None, "incumbent search basis misses target")
        for i in bits(c):
            fan[i] ^= 1 << q
    req(sum(map(bool, fan)) == 96, "baseline reconstruction has unexpected cost")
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
                groups.setdefault(a % 16, Basis()).add(m, 0)
        return n + sum(len(g.p) for g in groups.values()), err

    best = score = 96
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
                trial.append((gain + rng.random()*1.4, j, r))
        if not trial:
            continue
        _, j, r = max(trial) if rng.random() > .12 else rng.choice(trial)
        old = axes[r]
        v = coords[j] ^ (1 << r)
        m = fan[r]
        axes[r] = j
        if m:
            for i in bits(v):
                fan[i] ^= m
        cost, err = price()
        if cost > score and (cost > min(100, best+4) or rng.random() > .12):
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


def count(text):
    return sum(s.startswith("CCX ") for s in text.splitlines())


def run_slot(args):
    root, out, k, seconds, seed, extra, mode, cover = args
    sys.path.insert(0, str(root))
    import numpy as np
    import kickmix as km
    import evidence as ev

    fam = root / "family"

    def path(i):
        return fam / f"angle_k_{i}.kmx"

    maskfile = root / "qv2_dead_mask.npy"
    with np.load(fam / "submission.npz", allow_pickle=False) as f:
        words = f["angle_words"]
        edges = f["tree_edges"]
    req(hashlib.sha256(words.astype("<i8").tobytes()).hexdigest() == WORD_HASH,
        "unexpected oracle")
    D = Stream(path(k), 144)
    target = delta(words, k)

    def wordbits(i):
        return tuple(table(words[:, 5*i+w] >> b & 1)
                     for w in range(5) for b in range(7))

    def check(text):
        prog = ev._program(km.Circuit(text))
        req(ev._run(prog, wordbits(k-1), X, ONE) == wordbits(k), "replay forward")
        req(ev._run(prog, wordbits(k), X, ONE) == wordbits(k-1), "replay reverse")

    baseline = D.emit(D.fit(D.gates, target), target)
    req(count(baseline) == 240, "baseline CCX mismatch")
    check(baseline)
    mask = ev._geometry(words, edges)[0] & np.load(maskfile, allow_pickle=False)
    dead = {a: sum(63 << (6*w) for w in range(5) if mask[a, 5*k+w])
            for a in range(N) if a % 16 >= 3 and mask[a, 5*k:5*k+5].any()}
    neighbor = None

    def accept(planes, err):
        nonlocal neighbor
        goal = target.copy()
        for a, m in err.items():
            req(m & ~dead[a] == 0, "invalid intermediate edit")
            for q in bits(m):
                goal[q] ^= 1 << a
        kmx = D.emit(planes, goal)
        if count(kmx) >= 240:
            return False
        partners = {}
        if err:
            if neighbor is None:
                neighbor = Stream(path(k+1), 82)
            nxt = correct_neighbor(neighbor, err, delta(words, k+1))
            if nxt is None or count(kmx) + count(nxt) >= 240 + count(path(k+1).read_text()):
                return False
            partners[k+1] = nxt
        else:
            check(kmx)
        result = ev.accept_candidate(fam, k, kmx, maskfile, out/f"k{k}",
                                     companions=partners)
        expected_changes = sum(sum(bool(m >> (6*w) & 63) for w in range(5))
                               for m in err.values())
        req(result["changed_words"] == expected_changes,
            "unexpected changes after integration")
        print(k, json.dumps(result), flush=True)
        return True

    if cover:
        def parse(x):
            return int(x, 0) if isinstance(x, str) else x
        planes = [(None, parse(p["u"]), parse(p["v"]), parse(p["mask"]))
                  for p in json.loads(Path(cover).read_text())]
        return accept(planes, {})

    end = time.monotonic() + seconds
    rng = random.Random(seed + 1009*k)
    for trial in range(10**9):
        if time.monotonic() >= end:
            break
        allowed = dead if mode == "paired" or (mode == "both" and trial % 2) else {}
        d, t, n = library(D, extra, allowed, rng)
        print(f"k{k} trial {trial} candidates {len(t)} eligible dead addresses {len(allowed)}",
              flush=True)
        if not allowed and envelope(D, target, d, t, rng, (trial//2) % 4,
                                    min(end, time.monotonic()+18), accept):
            return True
        if walk(D, d, t, n, target, allowed, rng,
                min(end, time.monotonic()+30), accept):
            return True
    print(f"k{k} no certified saving in budget", flush=True)
    return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bundle", type=Path)
    p.add_argument("--out", type=Path, default=Path("/kaggle/working/lo3-output"))
    p.add_argument("--slots", type=int, nargs="+", default=[1, 5, 7, 11])
    p.add_argument("--seconds", type=int, default=1800)
    p.add_argument("--seed", type=int, default=91)
    p.add_argument("--extra", type=int, default=12)
    p.add_argument("--mode", choices=["fixed", "paired", "both"], default="both")
    p.add_argument("--cover", help="strict 012 cover JSON for a single slot")
    a = p.parse_args()
    req(len(set(a.slots)) == len(a.slots) and set(a.slots) <= {1, 5, 7, 11},
        "invalid slots")
    req(not a.cover or len(a.slots) == 1, "choose one slot for --cover")
    req(a.extra >= 0 and a.seconds > 0, "invalid search budget")
    req(all(not (a.out/f"k{k}").exists() for k in a.slots), "choose a fresh output path")

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with zipfile.ZipFile(a.bundle) as z:
            for name in ["evidence.py", "qv2_dead_mask.npy", "family/submission.npz",
                         *(f"family/angle_k_{i}.kmx" for i in range(15))]:
                z.extract(name, root)
        jobs = [(root, a.out.resolve(), k, a.seconds, a.seed, a.extra, a.mode, a.cover)
                for k in a.slots]
        with ProcessPoolExecutor(max_workers=min(4, len(jobs))) as pool:
            print(dict(zip(a.slots, pool.map(run_slot, jobs))), flush=True)


if __name__ == "__main__":
    main()
