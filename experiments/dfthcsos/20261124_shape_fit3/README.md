# 20261124_shape_fit3 — on-grid 1-LSB descent from the shipped words at C=45/44

Kernel: `qingyu1232/qcc-chem-shape-fit3-20261124` v1, CPU private, **COMPLETE**,
576 s. Output: `summary.json`, `shape_c45_quant.npz`.

## Hypothesis
The shipped 7-bit word table is on-grid. At C=45 the only on-grid point within
reach is `U = U0` (shipped words) with `w` refit: **20.3921 mHa** (fit1/probe1).
C=45 only pays off (-0.60% chem, +0.20% GM) if moving words *on the grid* can
recover the 0.39 mHa to the 20.0 gate.

## Method
* `w` init: per-rho SVD truncation of the shipped `w` to C columns + exact
  quartic L-BFGS refit on `w` at fixed `U0`.
* Descent in integer word space: `g = d e2 / d theta` from JAX at
  `theta = k/64`; per round try flipping the top-n angles (n = 32, 128, 512,
  2048, 6000 by |g|) by one 1-LSB step in `-sign(g)`, tabu 2 rounds,
  exact e2 re-evaluation in the packed-pair form, `w` refit after an accepted
  batch.
* Then `onebody.signed_gauge` + `refine.optimize_offsets`/`rotate_columns` +
  `onebody.refresh` + `refine.official` (`evaluate_words`).

## Results
| C | w-only refit from U0 | after descent | official e1 | official e2 | λeff |
|---|---|---|---|---|---|
| 45 | 20.3921 | **20.3921 (no improving batch)** | 12.5759 | 20.39205 | 50.03331 |
| 44 | 21.3710 | 21.3710 (no improving batch) | - | - | - |

Round 0 of both runs found **no batch of 1-LSB moves that lowers e2** (checked at
all five batch sizes). C=45 assembly: `Lambda 308.579`, `E_gap 4.083240`,
`lambda_eff 50.0333` (the offset solver pays λeff to hold accuracy, so the
projected cost 266.2M is worse than the baseline - as expected for a failing e2).

Caveat (fixed in `20261124_shape_fit4`): this run converted the shipped words
with `where(w>31, w-128, w)`, which produced integer words in [-96, 31]; the
flip step was then *clipped* to [-32, 31], blocking the downhill direction for
every angle below -32 (a large fraction: all unsigned words in 32..96). The
no-improvement result is therefore only conclusive for a clipped move set;
fit4 repeats it with the signed-gauge lift of `U0` and wrap-around moves.

## Reading
* C=45's on-grid e2 floor from the shipped U is 20.39 mHa, i.e. **+1.96% over
  the gate**; recovering it needs a coordinated change of many words, not local
  1-LSB moves.
* Continuous headroom (15.47 mHa) does not transfer: progressive rounding from
  the continuous point plateaus at 35.69 mHa (fit2).

## Verification level
(b): official `evaluate_words` metrics on the assembled factorization (no
circuits, no official verifier run). **Not adoptable** (e2 gate fails).

## Files
`main.py`, `kernel-metadata.json`.
