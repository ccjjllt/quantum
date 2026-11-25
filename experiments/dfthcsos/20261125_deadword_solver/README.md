# `20261125_deadword_solver` — 2,400-dead-word bugfix, verified zero-error packing, and the loader-solver gap

**Status: the dead-word bugfix and the 2,400-dead packing are done and officially verified
(zero error change). No strict T beat of 3,315 was produced** — the v18 Block-1/Block-2
loader solver is not shipped (only its plans + emitter), and the v18 plans do not transfer to
the permuted layout. No splice, no official verifier (gate not met).

- Kernel: `qingyu1232/qcc-chem-deadword-solver-20261125`
  v1 ERROR (table discovery missed the zip-mounted v18 table), v2 COMPLETE (metrics broke:
  rho relabel not applied to `H2_I`), **v3 COMPLETE** (fixed; outputs in `kernel/out/`).
- Coopt `20261125_deadword_sparse/`: `submission_packed_base.npz` = exact `(rho,b)` packing
  on the **998** `amp == 0` mask; the corrected `< 1e-9` mask gives **2,400** on v18.

## 1. The 998 → 2,400 bugfix (exact)
`amp == 0.0` misses the round-off of exact `cos(pi/2)` (=6.12e-17). On the v18 table,
`amp < 1e-9` gives **2,400** dead words (max dead AMP 1.8e-16; literal `amp == 0` only 1,000).
Per batch: `5,67,56,214,191,60,110,131,190,222,187,240,195,247,285`. The dead words are
mathematically zero-amplitude rotations; changing them moves the official metrics by <1e-13
mHa, i.e. 0.000000 at the 20 mHa scale.

## 2. Verified zero-error `(rho,b)` packing (Kaggle v3, official `evaluate_words`)
Packing objective `Σ_{column,bank-cell} n²` (n = dead words of that word in that 16-address
bank cell), hill-climbed within each rho + rho block swaps:

| | identity | packed (2,400 dead) |
| --- | ---: | ---: |
| Σ n² | — | **13,786** (coopt 998-mask: 3,560) |
| full **16/16** bank-cells | 0 | **8** |
| cells with n ≥ 12 | 0 | **24** |
| cells with n ≥ 8 | 0 | 51 |
| max cell | 6 | **16** |
| max dead per LOW column | — | 12 / 71 |

**Official metrics, unpacked vs packed** (v18 table + v18 refit weights):
`error_1 0.0199999998801`, `error_2 0.0199999998795`, `Lambda 283.057060436`,
`E_gap 3.914898000017`, **`lambda_eff 46.914311390381656`** — identical, `max|Δ| = 3.2e-16`.
(The rho-block relabel must be applied to `H2_I` as well; without it the packed metrics
break, as v2 showed.) This is the zero-accuracy-cost packed table the loader solver wants.

## 3. Why no loader T beat (the solver gap)
The packing only changes *which* rows are dead where; the v18 plans are functions of
bank/low and do **not** transfer to the permuted table (active-address mismatches 6.6k–7.3k
per loader, measured in Turn 4/5). The v18 gains come from the offline **Block-1/Block-2 +
special-columns** construction (rank-2 planting `s⊗x1 + s'⊗x2` orthogonal to the products;
vanishing a low column of all 8 Block-2 outputs; picking the 2 lowest-equation columns).
That search is not shipped — cell 5 contains only the decoded plans and the emitter. The
free levers were already shown dead: output-basis mixing cannot drop a product (Turn 2),
per-output dead relaxation drops 0 (Turn 4), and the one shorter v17 plan is blocked by an
infeasible stage-13 coupling (Turn 4). A generic product re-solve on the packed table needs
>132 products (the v18 plans' features are tuned to the unpermuted targets).

## 4. Deliverables
- Correct `amp < 1e-9` dead mask (2,400 on v18), vs coopt's 998.
- Verified zero-error packed table (8 full bank-cells) at λ_eff 46.914311390381656.
- `kernel/main.py` reproduces the mask, packing and official comparison end-to-end.

## 5. Strict gate
No batch is strictly below v18 ⇒ **no splice, no official `dfthcsos.verify`**.
Verification level: (b) official `evaluate_words` on the packed factorization; no new
circuit. Nothing at (c).

## 6. Recommended next step
Feed the verified packed table (`8` full 16/16 bank-cells, `24` cells ≥12) to a faithful
Block-1/Block-2 solver: Block 1 plants rank-2 elements in the product-orthogonal space
using the whole-bank dead cells; Block 2 aligns the two dead slots to vanish ≥1 low column
for all 8 outputs; pick the 2 lowest-equation low columns as special. Calibrate on batch 3
(≤212) then run all interior batches. The packed table is already zero-error, so any T cut
translates 1:1.

## 7. Files
| file | role |
| --- | --- |
| `kernel/main.py`, `kernel-metadata.json`, `kernel/out/*` | Kaggle v3 COMPLETE (mask, packing, official metrics) |
| `README.md` | this record |
