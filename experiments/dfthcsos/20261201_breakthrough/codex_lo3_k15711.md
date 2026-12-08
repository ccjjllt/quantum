**I did not obtain a certified 239-CCX loader.** I found two obstructions that change which Kaggle search is worth running.

- **The frozen-word `012` route needs all 143 nonlinear high-bank directions**, even after allowing both free mixed profiles. A static rebasing of the high carriers cannot deliver the first saving.
- **A k12 readout-only refit cannot absorb even one changed k11 word and restore the frozen k12 boundary.** A paired search can still work if it changes a successor product or explicitly pays for a correction. The module below implements the latter and requires a net family saving.

The module searches actual truth functions available in the streamed circuit. It can change product controls, projected low profiles, and fanouts together. Its strict search targets 95 products first. Its paired search can use dead words and charges the successor before accepting a result.

## 1. Feasibility on the four slots

Let \(O=\mathbb F_2^{30}\) denote the six mutable bits per word after exposing the five invariant parities. Let \(L=\mathbb F_2^7\) denote low profiles after subtracting the value at low zero. A product with fanout \(s_j\) and stratum-dependent low factors \(u_{jt},v_{jt}\) supplies two centered columns \(s_j\otimes u_{jt},s_j\otimes v_{jt}\). Its bank coefficients are the high parts of the **opposite** controls.

### Route 1 · Frozen words, low bits `012`

There are 76 complete banks of each parity, hence 75 independent bank differences to test per parity. Quotienting by \(D=\langle x_0,x_1\rangle\) leaves \(30\times5=150\) coordinates. All 384 incumbent single-product deletions retain projected rank 150. For a fixed set of lifts, let \(B\) be the projected dyad matrix, \(H\) a kernel basis, \(Bz_b=\bar w_b\), and \(A\) the remaining 60 rows. The exact centered test is

\[
w_{b,D}+Az_b\ \in\operatorname{im}(AH).
\]

At full projected rank the counts are as follows. The last column counts restrictions on arbitrary residual data for **fixed** lifts, assuming \(AH\) attains its maximum rank. The actual rank can give more restrictions.

| Products | CCX at 144 caches | \(\dim\ker B\) | Minimum checks per bank difference | Both strata |
|---:|---:|---:|---:|---:|
| 95 | 239 | 40 | 20 | 3,000 |
| 94 | 238 | 38 | 22 | 3,300 |
| 93 | 237 | 36 | 24 | 3,600 |
| 92 | 236 | 34 | 26 | 3,900 |
| 88 | 232 | 26 | 34 | 5,100 |

At \(P=95\) there are 380 ordered lift bits **per parity**. The two sets can be fitted separately through the centered test. They meet again at the stratum anchors, partial bank, direct readout, and physical decoder. The check counts are neither independent equations in those 380 bits nor an empirical success probability.

There is a decisive follow-up to lines 75–77 of the README. With the original event schedule, original surviving masks and original projected low pairs, **all 384 deletions fail** even with refitted high factors. The recorded audit also excludes replacing up to seven incumbent planes by one fewer in its even-bank neighborhood model. Repeating the unrestricted rank-150 screen would miss both obstructions. [Later fixed-word audit](experiments/dfthcsos/20261201_breakthrough/codex_a2_fixedword_solver.md)

A fresh codimension-20 search is algebraically legitimate but difficult. For a low plane \(\langle u,v\rangle\), a fanout \(s\) must satisfy both contractions against every annihilator. Enumerating the **2,667 low planes** and taking kernels on 30 output bits avoids a \(2^{30}\) fanout loop. For 20 independent uniformly sampled ambient equations, the expected number of incident nonzero fanout–plane pairs is approximately \(2667(2^{30}-1)2^{-40}=2.60\). A successful 95-plane witness is highly structured. This estimate does not model an incumbent-seeded or target-conditioned search. With parity splitting, two independently good annihilators are insufficient because both covers must share fanouts and projected pairs. The rank-149 result on k5 and k11 supplies a projected annihilator, but supplies neither an admissible plane packing nor a schedule.

There is also a **profile-independent high-cache lower bound** in this model. Contract the physical low differences with the five directions in \(D^\perp\). For a product
\[
(A_b+u+p\,d)(B_b+v+p\,e),\qquad p=x_3,\quad d,e\in D,
\]
the terms \(pA_be\) and \(pB_bd\) vanish under contraction. The pure-low terms contribute only bank vectors in \(\langle1,p\rangle\). Thus the surviving bank vectors must belong to the high dictionary. On the 152 complete banks, adjoining \(1,x_3,\ldots,x_{10}\) to these vectors gives **rank 152 on every slot**. Nine free bank directions leave a lower bound of **143**. This argument assumes the frozen transition and the stated control grammar. The incumbent already attains the bound.

### Route 2 · Frozen words, low bits `014`

There are four strata of 38 complete banks. A control’s two \(D\)-coordinates must be affine functions of \((x_2,x_3)\). In particular,
\[
d_{11}=d_{00}+d_{01}+d_{10}.
\]
At \(P=93\), there are 186 columns and **1,116 ordered lift bits** shared across all strata. Choosing four independent lift arrays would introduce 372 spurious degrees of freedom.

| Quantity at \(P=93\) | Value |
|---|---:|
| Nominal cost with 143 high and 3 low caches | 239 CCX |
| Projected target rank pooled after within-stratum centering, k1/k5/k7/k11 | 148 / 147 / 148 / 148 |
| Kernel dimension if the chosen \(B\) has rank 150 | 36 |
| Minimum residual checks under that full-rank assumption | \(4\times37\times24=3,552\) |

For general projected rank \(r\), first require projected containment, then use \(60-\operatorname{rank}(AH)\) per bank difference, with \(\dim H=186-r\). There are additional anchor conditions. After accounting for reference-bank coefficients and each product’s low–low term, the four residual projected anchors must agree, giving 450 scalar equalities. Their four \(D\)-components must sum to zero, giving 60 more. These are counts **before** eliminating reference-bank coefficients. Bank-only readout and the three real tail cells still need a physical solution.

The incumbent `012` controls are poor direct seeds for this split. On every tested incumbent control, the \(x_4\) difference at \(x_0=x_1=0\) varies across banks within a stratum. The four free mixed terms all vanish at those points. **A fresh `014` factorization is necessary to use this route in the proposed grammar.** I have no witness for \(P\le93\). The module prioritizes `012`, where it can start from an exact, scheduled 240-CCX circuit. [Original split proposal](experiments/dfthcsos/20261201_v91_fixed_words/README.md)

### Route 3 · Dead words, planted equations, and the next loader

At \(P=92\), a stratum cover spans at most 184 of 210 dimensions, hence has at least **26 annihilators**. The incumbent full dyad span has 18. Planting a rank-two functional imposes **one scalar equation per centered bank**. Its tensor rank does not give two annihilators or imply a one-gate saving.

The k11 mask has 240 eligible words, distributed **26, 50, 33, 113, 18** across the five lanes. For a proposed equation \(u\otimes f\), contract the frozen transition with \(f\) in each bank. Include low zero when the number of selected nonzero lows is odd. A disagreeing bank can be repaired exactly when a selected low has a dead lane on which \(u\) acts. For several proposed equations, build a matrix per bank with one column per editable word bit. The **same edit vector** must solve all its syndromes. For a rank-two functional, XOR the two contributions to each edit column before computing its rank.

On the 152 complete k11 banks, the single-equation diagnostic found individually plantable rank-one equations on each parity. The cheapest required **15 changed words on even banks** or **16 on odd banks**. Across all 127 nonzero low functionals, **no common nonzero rank-one equation survived both parities**, even allowing separate intercepts. These findings leave split-stratum and rank-two planting open. They give no 92-product witness.

The successor check is stronger than counting overlapping dead cells. Let \(R\) contain all original successor IR readout columns evaluated on the **frozen reverse input**, including the old-word bits. If a predecessor edit in lane \(j\) is to be restored by changing only successor readout, its reverse-output difference must belong to
\[
R\cap\{h:\operatorname{supp}h\subseteq S_j\}.
\]
Its dimension is \(\operatorname{rank}R-\operatorname{rank}(R|_{S_j^c})\).

| Boundary | Reverse readout rank | Dimension supported on each predecessor lane’s dead set | Parity-preserving dead overlaps |
|---|---:|---|---:|
| k11 → k12 | 256 | 0 / 0 / 0 / 0 / 0 | 14 |
| k7 → k8 | 252 | 0 / 0 / 0 / 0 / 0 | 1 |

Consequently **no single k11 dead-word edit can leave the frozen k12 boundary intact under the unchanged circuit or an original-feature readout refit**. The 14 overlaps can carry a difference into a dead k12 word. Only one persists through k13 and none through k14 in the lane-preserving carry model. The k7 overlap disappears at k9.

The module uses a constructive alternative. At a successor low nibble \(s\ge3\), place the desired intermediate differences into a matrix of 76 bank rows by 30 mutable outputs. If that matrix has rank \(r_s\), emit \(r_s\) products of the form
\[
[\,a\bmod16=s\,]\,h_i(\lfloor a/16\rfloor)
\]
with fitted fanouts. The partial bank has no such low, so either extension of its high bit works. The code checks that **both operands coexist at one physical event**. With one successor correction, k11 must reach at most 238 CCX to give a net one-gate family saving. With four corrections, a 236-CCX k11 merely breaks even.

## 2. Streaming, width, and what a cover must supply

V91 has 46 public wires and 82 scratch wires. It exposes the five invariant parities by CNOTing bit 5 into bit 6 in each lane. In k11, the first 81 cache gates precede the first 27 word products. Later cache allocations interleave with products and HMR releases. Some erased carriers are repaid by **several guarded CZs**. Pricing a new schedule as if every HMR could be repaired by one CZ on the original parents can give the wrong answer. The stock `emit_scheduled_auto` follows reference lift atoms, so inserting unrelated new products requires an explicit emission path. [Reference emitter](experiments/dfthcsos/20261201_voodoo2_tools/h8_loaders/loader_emit.py)

The module retains the actual cache and phase-repair tape, removes the mutable-word operations between parity encoding and decoding, and verifies that the retained tape never reads a mutable wire. It records the available Boolean span at cache creation and word-product events. Each new AND gets two in-place parity preparations, one CCX into a mutable fanout pivot, and the inverse parity preparations. Direct readout is emitted at the event where its source wire exists. **This costs 144 caches plus at most one CCX per selected `012` product and uses no new qubit.**

There is a limit to the requested guarantee for **any** new cover. On 153 occupied banks, 143 high caches plus nine affine bank functions span at most 152 dimensions. Even membership in that global span does not imply chronological availability of a pair of controls. A list of abstract centered dyads cannot by itself specify a 128-qubit, 144-cache circuit. The `--cover` path below accepts full factor truth tables and physical fanouts, finds legal frames for them, and solves the readout. It reports the first failed condition if the incumbent decoder cannot realize them. A different decoder might realize such a cover.

## 3. `lo3_compress.py`

With the supplied ZIP attached and competition `kickmix` available, run:

```bash
python lo3_compress.py /kaggle/input/YOUR_DATASET/v91_affine_cpu.zip \
  --slots 1 5 7 11 --seconds 1800 --mode both --out /kaggle/working/lo3-run1
```

The four workers use separate slots. `--seconds` is a search budget per slot. Baseline reconstruction, a factor-space construction already in progress, and acceptance certification can run beyond it. `--mode fixed` spends all attempts on frozen words. `--mode paired` enables dead-word edits on successor lows 3–15. Each accepted directory is an independent full family.

The strict search intersects **all legal second operands for a sampled first operand** with a space of truth functions containing the incumbent. It then tries 95-dimensional subspaces that contain the target. Other attempts add up to three directions outside the incumbent truth span before imposing the rank bound. A second search exchanges basis columns in a larger product library, which also permits changing the intermediate words. Both use exact GF(2) arithmetic. The experiments are bounded heuristics.

For an external strict cover, use `--slots 11 --cover cover.json`. The JSON is an array of `{"u":"0x…","v":"0x…","mask":"0x…"}`. Bit \(a\) of each operand is its absolute value at address \(a\), including its bank offset. The mask uses six bits per lane, least significant lane first. Mutable bit 5 toggles physical bits 5 and 6 together after parity decoding.

```python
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
```

**Verification status.** I checked Python syntax, the reversible two-parity preparation, a kernel-provenance example, and a tiny streamed circuit with multiword fanout, affine readout, and HMR repayment. I also checked the decoder/data-wire separation in the source KMXs. Two local diagnostics enumerated low functionals and short supports despite your instruction to leave brute-force searches to Kaggle. I stopped that work. The full module, candidate search, and official verifier were not run on the laptop.

On Kaggle, the module first requires an exact 240-CCX baseline replay. An improvement is written only through `evidence.accept_candidate`, which checks all 1,219 addresses, all 15 forward and reverse transitions, every HMR phase coefficient, clean workspace, qubit counts, changed live words, and net CCX savings. For dead-word edits, zero chemistry error follows in exact arithmetic from acting on zero-parent rotations. The supplied certificate separately checks float64 vector deviation to \(10^{-12}\). **There is no new official verification result or leaderboard score.**