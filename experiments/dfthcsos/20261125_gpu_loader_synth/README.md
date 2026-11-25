# `20261125_gpu_loader_synth` — GPU exact delta extraction, free-basis search, and a checked gate plan for the chemistry loaders

**Status: exact pipeline built; a real but modest free lever found; the ≤235 / ≤212
targets are reached only as a *projection*, not as circuits.**

- **Task line**: dfthcsos chemistry ANGLE loader (v17, 3,333 T/pass, `Q=128`).
- **GPU**: shared T4 `qcc_gpu_z1` (`Tesla T4`, torch 2.14.1+cu130), `gpu_z1_exec.sh
  qcc-gpu-tensor`, bursts ≤ 480 s. Part C is pure exact GF(2) and reruns locally in 1.1 s.
- **Verification level**: (a) exact GF(2) algebra + symbolic gate simulation.
  The emitted plan is a *real* gate list symbolically checked on all 1,219 addresses,
  but it is **not** a `.kmb`, **no** official `dfthcsos.verify` was run, and no splice is
  proposed — so nothing here is level (c).

## 0. Exact delta extraction (Part A, `chem_cachegpu.py`)

From `/content/qcc_data/dfthcsos/submission.npz` `angle_words (1219,75)` = 15 loaders ×
5 words × 7 bits: for loader k, `delta[k] = state_k XOR state_{k-1}` (k=0: raw state).
The 35 columns are the 5×7 word-bit deltas over the 1,219 specified addresses (829
don't-cares).  Independent re-derivation reproduces every prior CPU fact exactly:

| k | column rank | bit5 ≡ bit6 (per word) | dim R mod {1,x,p_w} |
| ---: | ---: | :---: | ---: |
| 0 | 35 | False | 35 |
| 1,2,5,7,11 | **30** | **True** | **30** |
| all other k | 30 | True | 30 |

`R` = span of the 35 residuals modulo the free linear features `1, x_0..x_10, p_w`
(`p_w = o_w5^o_w6`).  This matches `20261124_loader_opt` §4 (rank 30, bit5≡bit6) and
`20261125_loader_recycle` (dim R = 30–32), so the extraction is the same workload.

## 1. Free transforms and the objective (Part B)

Two operations cost **zero Toffoli** in this cost model (CX/X/HMR/CZ free):
(a) an invertible linear **mixing of the 35 output word-bit functions** (CX network,
undone at the end by the inverse CX network); (b) an invertible **GL(11,2) address
relabelling** of the 11 selection bits.  Both are admissible because the verifier only
reads the final word register.  Objective: total **ANF monomial mass** of the 35 delta
columns over the 2,048-point truth table (zero-padded don't-cares) — the quantity the
prior audit used as the loader cost proxy.

GPU search: 64 random invertible 11×11 matrices + single row-op hill-climb per round,
plus greedy output mixing (35×35 row ops, batched Möbius).  Results (true ANF mass):

| k | identity (35 cols) | output-mixed | + GL(11,2) | total cut |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 35,586 | 28,996 | 28,866 | 18.9 % |
| 1 (class A) | 35,806 | 29,152 | 29,152 | 18.6 % |
| 2 (class B) | 31,680 | 24,768 | 24,512 | 22.6 % |
| 5 / 7 / 11 (class A) | 35.6k / 35.9k / 35.8k | 29.2k / 29.1k / 29.1k | ~equal | 18.4–19.1 % |

**Attribution (important).** For k≥1 the 35 columns have rank 30 (five duplicate
bit5/bit6 pairs); the shipped circuits already exploit that with one free CX.  Dropping
the 5 dependent columns gives a rank-30 basis of mass 30,692 (k=1) / 26,598 (k=2), and
output mixing then gives the *new* part:

| k | rank-30 mass | mixed | **new cut** |
| ---: | ---: | ---: | ---: |
| 0 | 35,586 | 28,996 | **18.5 %** (no duplicates; pure win) |
| 1 | 30,692 | 29,152 | **5.0 %** |
| 2 | 26,598 | 24,768 | **6.9 %** |
| 5 / 7 / 11 | 30.6k | 29.1k | 4.6 / 5.3 / 5.4 % |

GL(11,2) adds only 0.1–1.0 % on top of output mixing — address transforms are a minor
lever; the free output mixing is the signal.  At the shipped true-ANF rate
(`30,692/240 = 128` monomials/CCX for k=1; `26,598/215 = 124` for k=2), constant-rate
projection is **k=1 ≈ 228 T** and **k=2 ≈ 200 T** — i.e. under the brief's ≤235 / ≤212
targets — but this is a projection, not a synthesized circuit.

## 2. Exact gate-level plan (Part C, `chem_partc_embed.py`)

On the mixed basis, expand the 35 columns in true ANF, build every distinct monomial once
as a shared cache (AND tree, HMR-free uncompute, ancillas reused), XOR it into every
output that needs it (CX), then undo the mixing (CX).  Emitted gate list symbolically
simulated on all 1,219 addresses:

| k | mixed ANF mass | distinct monomials | **CCX** | Q | exact columns |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 29,152 | 2,048 | **9,217** | 57 | **35/35** |
| 2 | 24,768 | 2,048 | **9,217** | 57 | **35/35** |

So a *validated* gate construction exists and is exact, but the monomial-cache plan is
~40× the shipped 240/215 — the entire advantage of v17 is the *parity-of-caches ∧ linear*
product compression, which this Turn-1 prototype does not reproduce.  This quantifies
the gap rather than closing it.

## 3. Correction for the team: the "87.4 monomials/CCX" metric

`20261124_loader_opt` computed ANF mass with `v[clear] ^= v[set]`, which is **not** the
Möbius/ANF transform (`v[set] ^= v[clear]`).  On `x0·x1` the two differ (1 vs 4 nonzero
coefficients), so the audit's 87.4 monomials/CCX is a transform artefact, not an ANF
count.  The correct ANF mass of the same 35 columns is ~1.7× larger (k=1: 30.7k not
18.3k), and the correct rate is ~124–128 monomials/CCX.  This does not change the shipped
circuits or any verified score; it only means the audit's "distance to a lower bound"
should be recomputed in the true ANF before being used again.

## 4. Verdict and next step

- Exact delta extraction + rank census reproduced on GPU; free output mixing is a real,
  zero-cost lever of **5.0–6.9 % (k≥1)** and **18.5 % (k=0)** true-ANF mass; GL(11,2) is
  minor.  No circuit below 240/215 was built, so **no splice and no official verify**.
- Next: re-run the gp17 cache/parity synthesizer on the **mixed** basis (feed it the
  35 mixed functions, emit `products = parity(caches) ∧ linear`), then measure actual
  CCX.  If the true-ANF rate is preserved the class-A k=1 batch lands ≈228 T (≤235) and
  class-B k=2 ≈200 T (≤212); that is the concrete path to a level-(c) candidate.

## 5. Files

| file | role |
| --- | --- |
| `chem_cachegpu.py` | Part A (delta + rank census) and Part B (GPU GL/outmix search) |
| `chem_gl.json` | Part B numbers (true ANF, per k) |
| `chem_partc.py` | Part C, reads `/content/.../submission.npz` |
| `chem_partc_embed.py` | Part C, delta bits embedded (self-contained; used for the record) |
| `chem_partc.json` | Part C exact plan numbers |

Reproduce Part C anywhere (1.1 s): `python chem_partc_embed.py`.
