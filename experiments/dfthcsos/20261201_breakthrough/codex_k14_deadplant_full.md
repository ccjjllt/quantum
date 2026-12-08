# V91 k14 dead-word planting on Kaggle CPU

**V91 k14 uses 205 T. A shorter circuit has not been certified.** The attached module builds candidates and writes a submission directory only after physical certification. All T counts below are CCX counts per forward loader pass. Exactly zero chemistry drift means equality relative to the archived V91 chemistry, including a float64 maximum absolute reconstructed-vector difference of exactly 0.0.

## Which dead words can move?

The supplied mask and the exact tree support give 285 geometrically dead k14 words. With slots 0–13 fixed, **112** of those words have a numerically zero incoming amplitude. A targeted scalar inspection of the marked addresses found absolute incoming amplitudes from 5.48e−33 to 1.74e−16 at the other 173. A mathematically zero quarter-turn cosine can be nonzero in float64. The module recomputes the eligibility using NumPy in the Kaggle environment.

The final five edges, in word order, are (14,13), (60,2), (21,73), (35,74), (51,65). Their ten endpoints are distinct. Each child starts at zero, and no later rotation touches either output of any of these five rotations. With incoming amplitude x, the outputs are x·(cos θ, sin θ). Different seven-bit angles are separated by at least 2·sin(π/128)·|x| in Euclidean distance, well above double-precision rounding for the measured normal amplitudes. Consequently the 173 nonzero-parent words cannot be edited while keeping this particular float64 vector comparison exactly zero. The other 112 permit all four proposed word directions. All 285 remain valid dead words in exact rotation arithmetic. The official chemistry code sends the reconstructed vectors and frozen factorization inputs into its chemistry evaluation. [Official reconstruction and evaluator](/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/dfthcsos/scoreinfra/dfthc_math.py:104)

| Special lows | Geometric regular / low 0 / special / tail | Strict regular / low 0 / special / tail | Banks with no regular or low-0 edit, geometric → strict |
|---|---:|---:|---:|
| 6,9 | 221 / 19 / 44 / 1 | 77 / 12 / 22 / 1 | 5 → 33 |
| 4,8 | 240 / 19 / 25 / 1 | 87 / 12 / 12 / 1 | 4 → 26 |
| 5,11 | 230 / 19 / 35 / 1 | 90 / 12 / 9 / 1 | 4 → 29 |

Regular and low-0 counts refer to complete banks. The last column counts the 75 nonreference complete banks. In special-low order the strict counts are (10,12), (5,7), and (2,7). The two splits with more freedom in Stage A leave fewer legal corrections for Stage B.

The four-dimensional kernel in the question was established with the geometric mask. One small independent check illustrates why it needs rechecking on the strict mask. For **f=0x1fff**, contraction of the completely fixed banks already has rank **23 on each of these three splits**. This rules out even one kernel direction for that particular f. It leaves the other 8,190 f to the Kaggle screen. There was no local sweep over f.

## Exact archived Stage A structure

Low masks index the ascending nonzero nonspecial lows, least significant bit first. Plane ranges in the table use the lifted IR feature names. Both circuits use 68 high, 6 low, and 8 mixed caches, zero pfix, and 128 qubits.

| Slot | Special | Output widths | Plane ranges and counts | Singles by block | Terminal | Independent cells by block | Killed low in blocks 1 / 2 / 3 | T |
|---|---|---|---|---|---|---|---|---:|
| 12 | 6,8 | 8+8+8 | p82–124 = 43, p125–164 = 40, p165–205 = 41 | —, p206, p207 | p208 | 86 / 81 / 83 | — / 0x1aff / 0x0fa3 | 209 |
| 14 | 6,9 | 7+8+8 | p82–120 = 39, p121–160 = 40, p161–201 = 41 | —, p202, p203 | p204 | 78 / 81 / 83 | — / 0x1fe7 / 0x1472 | 205 |

A local output mask below uses coordinates in the current block after quotienting by later regular product fanouts. A pair (u,v) on (h,t) denotes the rank-two equation D_h u + D_t v = 0 on the block residual. Physical bit index is 7·word+bit. The following physical quotient representatives fix the otherwise arbitrary choice of basis.

- **k12 block 1.** Representatives in order are [0xf12, 0x506, 0x17a, 0xc, 0x6c, 0x270, 0x10, 0x4]. At f=0x165f the four rank-one output forms are 0x08, 0x90, 0xa0, 0xc0. At (0x069f,0x09fe) the pairs are (0x99,0x89) and (0xe6,0xda). Their four components and the four rank-one forms span eight output dimensions. These six equations leave the low space of block 1 at dimension 13.
- **k12 block 2.** At f₂=0x1aff, the first 43 planes give 36 independent nonzero contractions and seven zero columns. The recoverable space has dimension 16 including block 1. After dropping pivot bit 12, the low pair (0x047b,0x01ef) gives (0x2d,0x20), (0xc2,0xd0), (0xb4,0xf4), (0xc8,0xb8). The eight components are independent. Physical representatives are [0x19cb81e, 0x198374, 0x9b3b6e, 0x5bd68, 0x30706, 0xb266, 0x3464, 0x1bf1c]. The 83-plane prefix already has bank rank 75 at block 3’s f₃.
- **k14 block 1.** The frozen full-target D_f scan supplied in the question found no rank drop. The archived block has reduced codimension 13. The author describes allocating the dead-word effort to the second block in this construction. Historical search seeds cannot be decoded from the circuit.
- **k14 block 2.** At f₂=0x1fe7, 29 of the 39 G1 contractions are independent and the other ten vanish. After dropping pivot bit 12, the additional rank-two family is on **(0x00f5,0x0a3d)**. Its four pairs are **(0xf0,0x71), (0x56,0x98), (0x36,0x2a), (0xe0,0x40)**, in physical quotient representatives [0x3010, 0x47c, 0x214, 0xa0c, 0x1c, 0x8, 0x4, 0x60]. All eight components are independent. Four small restrictions to fixed output rows identified the low pair, and a linear intersection determined its dimension. Direct substitution gave zero violations in **324** parity identities, four equations on 81 independent cells. This establishes the emitted structure independently of the author's historical description.
- **k14 block 3.** The first 79 planes alone have bank rank 75 on f₃=0x1472. The last 41 planes and one single cover 83 independent cells on 12 retained low dimensions. The archived reduced codimensions are 13,15,13 for k14 and 18,15,13 for k12.

The optional Kaggle audit enumerates all rank-one and rank-two equations of the *compiled cells*, including incidental relations. The pinned author notebook and the fixed-word audit document the construction history and the k12 contractions. [V91 author notebook, local snapshot](</Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/artifacts/public_sources/goodpjw_latest/qcc-shorter-chemistry-loaders-lb-33-4029.ipynb>) · [Fixed-word research record](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_v91_fixed_words/README.md)

## The GF(2) system and flag search

1. Pack the five physical XOR transition words as a 35-bit vector d(b,l). Center with T(b,l)=d(b,l)+d(b,0)+d(0,l)+d(0,0). The full k14 mixed span has dimension 23. All twenty physical directions 0x04, 0x08, 0x10, 0x60 shifted to each of the five lanes lie in this span. For other slots, intersect the permitted physical edit space with the actual mixed span, retaining physical preimages. Freeze bank 0. An edit at regular low l affects that cell. An edit at low 0 affects every nonzero column of its bank. A low functional f sees the latter exactly when popcount(f) is odd.
2. For a split and nonzero f, let B_f contain banks at which no allowed edit can affect the contraction. A necessary bound on the achievable rank-one family is d−rank(D_f restricted to B_f). The screen evaluates all 8,191 possibilities. A bound less than four excludes that f immediately. A bound of four or greater still requires compatible directions at the other banks. Split selection enumerates the requested pairs, prioritizing few fixed regular banks, freedom on both special columns, and multiple regular edits per bank. The optional all-splits screen considers all 78 pairs from 3 through 15, keeping real tail lows 1 and 2 regular.
3. On each bank store one affine word-edit point and a basis of its free edit space including physical provenance. For a proposed relation φ=Σ_r f_r⊗u_r enforce ⟨T_b+Σ_i x_bi E_bi,φ⟩ equal to the applicable prefix contribution. Rows with no remaining local degree of freedom constrain the candidate output components and global feeds. The implementation derives that linear kernel before sampling components. Each accepted scalar relation eliminates a local pivot. A proposed f or flag can fail. The strict mode requires four rank-one relations on f₁ and two rank-two relations on a second, common low pair. For width seven, one rank-two component has to share the span of previously chosen forms. The four components of the two rank-two pairs must still be independent among themselves. Width eight accommodates the k12 pattern directly.
4. Price G1 with its mandatory annihilators fixed at the start of the Grassmann basis, including through every swap. For later groups, C_j(b) is the low profile of prefix product j and h_j is its unknown higher-output fanout. For any fixed list of kills and rank-two relations, the joint equations per bank and relation are

       ⟨T_b + Σ_i x_bi E_bi, Σ_r f_r⊗u_r⟩
           = Σ_j Σ_r ⟨C_j(b),f_r⟩ · ⟨h_j,u_r⟩.

   Here the u_r on the left use physical mixed coordinates and on the right use coordinates in the new block flag. Holding the proposed flag and prefix bank factors fixed makes this an ordinary binary linear system. Every occurrence of h_j and x_bi shares its variable. The implementation screens kills, selects independent new outputs, and solves all kill rows together. It seeks up to four pairs using adjustments in the kernel of the killed-prefix map. After finding pairs it restores the original affine spaces and re-solves **all** accepted pairs and kills together. This lets prefix feeds vary again. G3 repeats the kill with G1+G2, with additional pair probes on selected seeds. Candidate flags, low pairs and covers are bounded search choices.
5. A kill gives a 12-dimensional low hyperplane. Delete its pivot coordinate, price there, and reconstruct the pivot by the killed parity when lifting each factor. For each block use the bundle's SwapSearch with ncore fixed and increased target codimension, then explicit_cover and solve_bank_coeffs. Reject a fallback cover that violates the core. With the complete shapes and physical flag fixed, discard intermediate bank coefficients. Solve a final direct sum over banks for **all original regular word-edit variables and all bank coefficients**, requiring the entire regular tensor to equal the product expansion. This final solve includes the two real nonzero lows in bank 76. It never invents constraints for the thirteen absent tail addresses. The compiler subsequently checks all three real tail cells. A direct reconstruction checks the regular cells after the physical edits have been materialized.

Choosing masks and bank coefficients simultaneously without fixing a flag or a prefix introduces products of unknowns. The exact fixed-proposal solves above are embedded in the search. Neither the bank count nor the six initial equations establish the existence of a 203-T circuit.

## Cost targets

For the 82-cache layout and zero pfix, T=82+planes+singles+terminals. With two singles and one terminal, 118 planes give 203 T, 116 give 201 T, and 114 give 199 T. With zero terminals the corresponding costs are one lower. Each plane spans at most two independent cells. A single spans one. The actual cover and tail synthesis must realize the proposed allocation.

| Flag | Independent cells sought | Example planes per block | Singles per block | Total with 1 terminal |
|---|---|---|---|---:|
| 7+8+8 | 76,79,83 | 38,39,41 | 0,1,1 | 203 |
| 8+8+7 | 84,79,75 | 42,39,37 | 0,1,1 | 203 |
| 8+8+7 | 84,77,75 | 42,38,37 | 0,1,1 | 202 |
| 8+8+7 | 82,77,75 | 41,38,37 | 0,1,1 | 201 |
| 8+8+7 | 80,75,75 | 40,37,37 | 0,1,1 | 199 |

The archived k14 residuals all have bank rank 75. The tempting allocation 43,40,35 planes with two singles can give 203, but its final 35 planes and one single require final residual rank ≤71. The 84,79,75 allocation allows a rank-75 final residual. The program logs the measured row rank, actual planes and singles for every completed block.

## Relaxed Stage B, zero pfix and output

At special low c, each operand shift X,Y is affine in four shared selector bits z_b. For product j the change relative to low 0 is A1_j·X+A2_j·Y+X·Y. Direct readout is affine in z_b. At each bank let E_bc be the image of the allowed strict special-word changes in the completed flag. Project the residual modulo the span of E_bc, actual terminal masks and assigned single masks. The five-vertex constructor uses the corresponding bank-specific dual rows during elimination. Candidate nibbles are evaluated with the full quadratic X·Y. The packed Z3 model imposes each dual row on exactly the banks that require it. Lifting the solution recovers actual single bank functions, terminal factors, and physical word edits. Both columns share the updated single factors. Recompute the entire physically edited centered table before emission.

This extends affine_stage_b's column construction and uses its _emit_plan for real-address reconstruction. Frozen columns can use the original _solve_column and the stock stage_b_solve supports a one-terminal frozen-target probe. The extended driver tries zero and one terminal subject to the gate cap. On an archived split it can warm-start the actual bank nibbles. Fresh product ordering uses fresh control coefficients.

**z3-solver is optional.** Without it the special-column solver builds GF(2) vertex systems and tries a linear fixed-code repair that varies one operand per product and all direct readouts. The zero-pfix fallback constructs the fixed-fanout bank-parity quadratic over the legal hyperplane coordinates and probes it with bit-sliced integer arithmetic. Physical compilation always goes through no_pfix.build_zero_pfix. These paths have finite budgets. Runtime to success and success of the special columns are unmeasured.

An accepted trial contains the family, evidence.json, plant.json and factor_witness.json. The best accepted folder is also copied to OUT/dfthcsos. Each acceptance requires the actual CCX cap, ≤128 qubits, zero pfix, exact live words, 0.0 maximum float64 vector drift, unchanged non-angle NPZ arrays, net family savings, and bidirectional HMR/cleanup evidence over all 1,219 addresses. In the default k14 mode, hashes of all fourteen earlier loader files must match V91, and the reconstructed earlier words must match as well. Interior single-slot mode checks any dead-only propagation through the unchanged suffix. Pair mode tries an adjacent successor readout refit, first to its frozen outputs, then to an eligible shared word delta when available. The primary cap applies to the primary slot. Pair acceptance additionally requires a strict integrated saving. These modes all use the V91 address and five-lane geometry.

## Kaggle CPU entry points

In a Kaggle notebook with the competition's NumPy and kickmix available, place k14_deadplant.py in /kaggle/working and attach v91_affine_cpu.zip. The first command is the exhaustive *necessary-condition* screen. The second launches the requested four-rank-one construction with up to four single-threaded workers. Outputs must be fresh directories.

```python
from pathlib import Path
import subprocess, sys

zip_path, = Path("/kaggle/input").rglob("v91_affine_cpu.zip")
tool = [sys.executable, "/kaggle/working/k14_deadplant.py", str(zip_path)]
subprocess.run(tool + ["/kaggle/working/k14_screen", "--screen-only"], check=True)
run = subprocess.run(tool + [
    "/kaggle/working/k14_plant", "--workers", "4", "--trials", "96",
    "--cap", "203", "--stop-at", "201", "--require-four",
])
print("exit", run.returncode)  # 0 certified witness; 2 exhausted search budget
```

Use --all-splits with --screen-only for a full split comparison. If a split has an empty eligible_f list, no four-rank-one run can succeed on that split under the strict mask. To pursue the gate target with fewer rank-one equations, select --adaptive-core explicitly. To price the 201-T allocation above, the fixed choices are --sizes 8,8,7 --codims 22,19,9. Use --slot 13 --pair for the adjacent batch experiment or --audit-ir for the archived core census. Each --cover-seconds value budgets the Grassmann search per block. GF(2) preparation, explicit covering, physical emission and evidence take additional time. The complete bundle, containing all reused compiler sources, has SHA-256 4aee367ec7e3c3490e37399761f8db78256c4ce7d7fa9bbfc658ec0c3556cb7b.

After an accepted run, the official verifier can be launched manually on Kaggle. The provided family uses KMX. The module never runs the official verifier.

```python
verify, = Path("/kaggle/input").rglob("verifiers/dfthcsos/verify.py")
subprocess.run([sys.executable, str(verify), "/kaggle/working/k14_plant/dfthcsos",
                "--format", "kmx"], check=True)
```

**Validation scope.** Local work comprised archive inspection, small fixed-mask GF(2) certificates, scalar inspection of marked tree paths, Python 3.12 syntax and CLI checks, static name/import checking, and toy elimination, physical-edit and affine-column checks. No local numerical sweep, candidate search, family certification, official validation, or leaderboard submission was performed. The module below is provided in full for execution against the supplied bundle.

## Complete k14_deadplant.py

```python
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


def first_block(banks, d, width, lane_codes, rng, draws, screen, require_four, trial):
    # Blocking an entire lane reserves its dead variables for later groups.
    # Some seeds reserve one or two directions per lane instead.
    mode = rng.randrange(5)
    if mode == 1:
        blind = rng.choice(lane_codes)
    elif mode == 2:
        blind = sum(rng.sample(lane_codes, 2), [])
    elif mode == 3:
        blind = [rng.choice(xs) for xs in lane_codes if xs]
    else:
        blind = []
    V = H.nullspace(blind, d)
    if len(V) < width:
        raise Miss("first block wider than selected dual space")
    maximum = max(n for n, _ in screen)
    n1 = 4 if require_four else min(4, maximum)
    if n1 > maximum:
        raise Miss(f"four rank-one equations excluded by fixed-bank bound {maximum}")
    if not require_four and trial % 5 == 4:
        n1 = max(0, n1 - 1)
    eligible = [f for n, f in screen if n >= n1]
    # Dense functionals expose more movable cells; keep a random component.
    pool = rng.sample(eligible, min(12, len(eligible)))
    f = max(pool, key=int.bit_count) if trial % 3 else rng.choice(pool)
    l, g = rng.sample(range(1, 8192), 2)
    flag, core, witness = [], [], []
    n2 = max(2, (width - n1) // 2)
    for typ in range(n1 + n2):
        if typ < n1:
            spaces, lows = [V], [f]
        else:
            spaces = [V, V] if len(flag) + 2 <= width else [flag[:], V]
            lows = [l, g]
        parts = [(pack(u, z, d), 0) for pool, z in zip(spaces, lows) for u in pool]

        def decode(sel):
            us = []
            for pool in spaces:
                us.append(combo(sel & ((1 << len(pool)) - 1), pool))
                sel >>= len(pool)
            return us

        def valid(sel):
            us = decode(sel)
            if len(us) == 2:
                previous = [u for lows, pair in witness if len(lows) == 2 for u in pair]
                if not rank_add(previous, us):
                    return False
            return len(independent(us)) == len(us) and len(independent(flag + us)) == min(
                width, len(flag) + len(us)
            )

        try:
            sel, _ = try_relation(banks, parts, [], valid, rng, draws)
        except Miss:
            if typ >= n1 + 2:
                break
            raise
        us = decode(sel)
        flag = independent(flag + us)
        witness.append((lows, us))
    candidates = V[:]
    rng.shuffle(candidates)
    flag = independent(flag + candidates)[:width]
    for lows, us in witness:
        coeffs = [representation(flag, u) for u in us]
        core.append(reduce(xor, (pack(z, c, 13) for c, z in zip(coeffs, lows)), 0))
    if len(independent(core)) != len(core):
        raise Miss("dependent block-one core")
    return flag, core, witness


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

    def lift(y):
        v = sum(((y >> i) & 1) << q for i, q in enumerate(keep))
        if killed and dot(v, killed):
            v ^= 1 << (killed.bit_length() - 1)
        return v

    best = None
    for e in dict.fromkeys(min(len(S.perp), max(len(core), target_e - i)) for i in (0, 1, 2)):
        initial = S.rand_sub(e, core=core)
        key, phis, _ = S.run(
            initial, secs=seconds / 3, target=(a * b - e + 1) // 2, ncore=len(core)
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
        coeff = H.solve_bank_coeffs(S.G, cover, S.wv)
        if best is None or len(cover) < len(best[1]):
            best = e, cover, coeff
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
    knobs = feed(P, killed)
    # Kernel of the map from prefix fanout bits to the killed column.
    feed_kernel = H.nullspace(
        [sum(((c >> b) & 1) << i for i, c in enumerate(knobs)) for b in range(1, 76)], len(P)
    )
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
        core.append(pack(zl, us[0], 12) ^ pack(zg, us[1], 12))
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


def solve_later(banks, d, earlier, width, P, rng, draws, nrel, gi, k, special):
    start = len(earlier)
    original = [(b.value, b.point, b.free[:]) for b in banks]
    masks = [p["mask"] for p in P]

    def restore():
        for b, (v, t, free) in zip(banks, original):
            b.value, b.point, b.free = v, t, free[:]
        for p, m in zip(P, masks):
            p["mask"] = m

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
        keep = [i for i in range(13) if i != killed.bit_length() - 1]
        if not nrel:
            return new, killed, keep, []
        warm_pairs = {(14, (6, 9), 0x1FE7): (0xF5, 0xA3D), (12, (6, 8), 0x1AFF): (0x47B, 0x1EF)}
        first = warm_pairs.get((k, tuple(sorted(special)), killed))
        for i in range(8):
            zs = first if i == 0 and first else rng.sample(range(1, 1 << 12), 2)
            core = extend_pairs(banks, d, new, P, start, killed, keep, zs, rng, draws, nrel)
            if core:
                # Re-solve the entire proposed flag system before committing feeds.
                # Covers all accepted pairs and kills in the same dead variables.
                restore()
                specs = list(kills)
                for p in core:
                    bylow = {}
                    for o in range(width):
                        z = (p >> (12 * o)) & 4095
                        if z:
                            f = sum(((z >> i) & 1) << r for i, r in enumerate(keep))
                            bylow[f] = bylow.get(f, 0) ^ (1 << o)
                    specs.append(list(bylow.items()))
                if not fit_prefix(banks, d, new, P, specs, commit=True, start=start):
                    raise AssertionError("joint dead-word and prefix replay failed")
                return new, killed, keep, core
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
        floating = numeric_mask(words, z["tree_edges"])
    mask = (dead & floating & np.load(maskpath, allow_pickle=False))[:, 5 * k : 5 * k + 5]
    grid, codec = make_grid(words, k)
    d = codec.n
    splits = split_order(mask, cfg["special"])
    special = splits[trial % len(splits)]
    reg = [c for c in range(1, 16) if c not in special]
    if cfg["sizes"]:
        sizes = cfg["sizes"]
    elif d == 23:
        sizes = [(8, 8, 7), (7, 8, 8), (8, 7, 8)][(trial // len(splits)) % 3]
    elif d >= 15:
        groups = (d + 7) // 8
        sizes = [s for s in ([8] * (groups - 1) + [d - 8 * (groups - 1)]) if s]
    else:
        sizes = [d] if d <= 9 else [8, d - 8]
    if sum(sizes) != d or not 7 <= sizes[0] <= 9 or any(not 1 <= s <= 9 for s in sizes):
        raise ValueError(f"flag {sizes} incompatible with mixed output width {d}")
    profiles = {
        (8, 8, 7): [
            (20, 17, 9),
            (19, 18, 9),
            (18, 19, 9),
            (18, 15, 13),
            (20, 19, 9),
            (22, 19, 9),
            (22, 21, 9),
            (24, 21, 9),
        ],
        (7, 8, 8): [
            (15, 17, 13),
            (15, 15, 15),
            (16, 16, 13),
            (17, 15, 13),
            (15, 17, 15),
            (15, 19, 15),
            (15, 19, 17),
            (15, 19, 19),
        ],
        (8, 7, 8): [(20, 9, 17), (19, 9, 18), (18, 9, 19)],
    }
    shapes = profiles.get(tuple(sizes), [[18] + [16] * (len(sizes) - 1)])
    es = shapes[(trial // (len(splits) * (1 if cfg["sizes"] else 3))) % len(shapes)]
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
    try:
        for gi, width in enumerate(sizes):
            if not gi:
                us, core, plant = first_block(
                    banks,
                    d,
                    width,
                    lane_codes,
                    rng,
                    cfg["draws"],
                    screen,
                    cfg["require_four"],
                    trial,
                )
                record["first_equations"] = plant
                killed = 0
                keep = list(range(13))
            else:
                # G2 attempts up to four pairs. G3 can try an extra planted core.
                nrel = min(4, width // 2) if gi == 1 else (trial // 3 % 3 == 2)
                us, killed, keep, core = solve_later(
                    banks, d, flag, width, P, rng, cfg["draws"], nrel, gi, k, special
                )
            rows = cells_of_group(banks, us, P, len(flag), d, keep)
            info = do_cover(
                rows, keep, killed, core, gi + 1, len(flag), P, rng, cfg["cover_seconds"], es[gi]
            )
            blocks.append(dict(**info, killed=killed, output_forms=us))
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
        counts = [t for t in (1, 0) if len(P) + cache_est + t <= cfg["cap"]]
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
            affine=plan["affine_witness"],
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
    if not counts or any(n not in (0, 1) for n in counts) or min(seconds, attempt_seconds) <= 0:
        raise ValueError("positive probe budgets and terminal counts 0 or 1 required")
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
    end = time.monotonic() + seconds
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
    family, mask, out, k, kmx_text, *, expected_words, max_toffolis=203, pair=False, ir_dir=None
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
    require(drift == 0.0, f"expected table has nonzero float64 u drift {drift}")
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
        eligible = (geom & mask_array & numeric_mask(frozen, edges))[:, next_window]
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
            report["changed_live_words"] == 0 and report["max_abs_float64_u_difference"] == 0.0,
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
        mask = (raw & numeric_mask(w, edges))[:, 5 * args.slot : 5 * args.slot + 5]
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
```
