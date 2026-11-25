# `20261125_loader_prod_opt` — exact dissection + joint product/cache reduction search on the v17 loaders

**Status: no batch beaten ⇒ no splice, no official verifier.** Every v17 loader is at a
verified local minimum of its own (fixed-feature) product set; no candidate cache reduces
the residual; no depth-2/random product lands in it. Gate not met (no `T_k < T_v17[k]`).

- Kernels (Kaggle CPU `qingyu1232`, private, internet off): `qcc-chem-loader-prodopt-20261125`
  **v1 COMPLETE**, `qcc-chem-loader-prodopt-classa-20261125` **v1 COMPLETE**. Outputs in
  `kernel/out/` and `classA_live/out/`.
- Verification level: (a) exact GF(2) + (b) kickmix lift/T of all 15 `.kmb`. No new circuit,
  so nothing at level (c).
- `qcc-chem-coopt` Turn 2 (`20261125_gpu_coopt/README_turn2.md`): **closed the word line, no
  `submission.npz`/new words** ⇒ the coverage API had nothing new to screen.

## 1. Dissection (exact, v17 `1fa6dca4…`)

Interior plans decoded from `PACK` (sha256-checked); class A lifted from the shipped `.kmb`
with kickmix (bitmask simulation over 1,219 addresses).

| k | T | caches | products | HMR | peak anc | Q | features | dim U | mask wt |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 (A) | 245 | 147 | 98 | 147 | **82** | 128 | 147 | 30 | – |
| 1 (A) | 240 | 144 | 96 | 144 | **82** | 128 | 144 | 30 | – |
| 2 | 215 | 82 | 132 | 82 | 82 | 128 | 100 | 25 | 7–18 |
| 8 | 209 | 82 | 127 | 82 | 82 | 128 | 99 | 25 | 7–21 |
| 14 | 205 | 82 | 124 | 82 | 82 | 128 | 99 | 25 | 7–19 |

`U` = 30 (or 25 interior) target columns modulo the feature span; `dim U` is what the
products must span. **The shipped builder leaves exactly 82 ancillas for 82 caches** (Q = 11
addr + 35 word + 82); there is no free ancilla, so any extra cache must be HMR-recycled.
g17 already HMR-recycles inside class A (147/144 caches through 82 ancillas).

## 2. Product irredundancy (correct test)

For a subset S, coverage is `T ∈ span(F ∪ {P_p : p∈S})` (not `U ⊆ span(P_S)`, which is a
different — and wrong — test). Backward elimination (multiple random orders):

| k | nP | removable | minimal nP |
| ---: | ---: | ---: | ---: |
| 2,3,4,6,9,10,12 | 132 | **0** | 132 |
| 8,13 | 127 | **0** | 127 |
| 14 (stale pre-v17 words) | 124 | 0 | 124 |
| 0 (class A) | 98 | **0** | 98 |

So the shipped product sets are **irredundant**: dropping any one product breaks exact
coverage. (Turn-2's "68" was a span-pivot artefact; the correct test confirms 0 removals.)

## 3. Stronger-than-greedy searches (all negative)

- **Joint 30-bit shared mask** is already what the plan is (`m_p` ⊗ `P_p`); mask weights are
  5–21, so masks are genuinely shared (no "unshared masks" slack).
- **2-/3-for-1 exchanges**: removing any 2 (or sampled 3) products leaves span disjoint from
  `U` (covered dim 0), so one new product cannot repair two removals.
- **Coset trick**: 200,000 random products (parities of features) give 196,956 distinct cosets
  of `U` — every bucket size 1, so no two products share a coset and no small affine cover
  exists. The shipped 132 are in 132 distinct cosets.
- **Depth-2 chained products** (`(a·F + Σ P)(b·F + Σ P)`): 40,000 samples → **0** in `U`,
  39,503 distinct cosets. No signal.
- **Class-A cache enrichment**: 112 bank monomials + low/mixed candidates tested against
  `span(F∪U)`: **0 reduce `dim U`** for k=0 and k=1. A cache that reduces no dimension cannot
  pay for its 1 CCX, so the 144-cache / 96-product plan is locally tight. (k=1's "93/96
  essential" from the all-cache feature set is an overcount — the live-at-readout snapshot is
  op-order-sensitive and `covered=False`; the prior `loader_classA` `96/96` result stands.)

## 4. Why the targets (≤220 class A, ≤205 interior) were not reached

`dim U` is 25 (interior) / 30 (class A); the shipped nP is 132/127/124 and 98/96. The product
sets are irredundant, no cache reduces `dim U`, and no random/depth-2/coset product enters
`U`. A smaller plan therefore requires a *designed* new product family (gp17's offline
search), not the free basis change (proved dead in Turn 2) and not cache enrichment. The one
remaining measured lever would be a SAT/ILP search for a smaller spanning product set; none
of the greedy/random/depth-2 probes finds one.

## 5. Files

| file | role |
| --- | --- |
| `kernel/main.py`, `kernel/kernel-metadata.json` | interior dissection + irredundancy + class-A + depth-2 probe |
| `kernel/out/prod_opt_summary.json`, `*.log` | Kaggle v1 output |
| `classA_live/main.py`, `classA_live/out/*` | live-at-readout class-A recheck (inconclusive due to op order) |
| `README.md` | this record |

Reproduce: run `kernel/main.py` with `/kaggle/input` holding the v17 `submission.zip` and the
verifier tree; all algebra is exact GF(2).
