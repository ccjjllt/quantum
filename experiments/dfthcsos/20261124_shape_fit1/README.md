# 20261124_shape_fit1 — C-truncation continuous feasibility + brot=6 one-body floor

Kernel: `qingyu1232/qcc-chem-shape-fit1-20261124` v1, CPU private, internet off,
runtime **2,995 s**, status COMPLETE. Output: `summary.json`,
`c_9_127_45/44/42_cont.npz`, `c_9_127_45/44_quant.npz`, `c_8_127_46_cont.npz`
(all in the kernel output; local copy `/tmp/fit1_out`).

## Hypothesis
1. `(9,127,C)` with C = 45/44/42 (heuristic T 6,422/6,341/6,183 vs 6,500 at C=46;
   Q stays 405; ANGLES unchanged because the QROM address width stays 11 bits):
   a continuous (U,w) refit of the SVD-truncated baseline could reach quantized
   `error_2 <= 20.0 mHa`, giving -0.6% / -1.2% / -2.4% chem cost.
2. `(8,127,46)` (heuristic 6,094, Q 404, -3.3%): the rho=8 block could be absorbed
   by the 8 remaining blocks.
3. brot=6 one-body rows (`evaluate_words` e1) might be reachable from 5 Ha by
   `onebody_quant.quantize_coded` + `onebody.polish` on a non-caterpillar tree.

## Method (all in-kernel)
* Packed-pair error model `e2 = ||A^T A - Tw||`, `A[(r,c),p] = sum_b w u_i u_j * m_p`,
  JAX float64 custom-VJP; validated against the numpy path on the baseline
  (`np = jax = 19.999998 mHa`).
* `fast_refit_w_only`: exact quartic L-BFGS on w for fixed U (K4/Qb packed form).
* `fit_continuous`: L-BFGS-B over the full (U, w) with a wall clock cap.
* Quantization attempt (deliberately naive, as a *negative control*): nearest
  7-bit rounding of `encode.signed_angles`, then a batch gradient-flip discrete
  descent (batch sizes 16/64/256/1024, w refit after each accepted batch).
* Official metrics via `refine.official` -> `dfthcsos.verify.evaluate_words`.

## Results
| point | e2 (mHa) | notes |
|---|---|---|
| baseline submitted | 19.999998 | reference |
| baseline w-only refit (C=46, U=U0) | 19.8624 | probe1 says 19.8339 at 1500 iters |
| C=45 w-refit (fixed U0) | 20.3921 | probe1: 20.3481 |
| C=45 continuous (U,w), 720 evals / 290 s | **15.4671** | big continuous headroom |
| C=45 nearest rounding | 400.9746 | + w refit 348.59 |
| C=45 after 6 batch-flip rounds | 262.6358 | official e1 18.01, λeff 70.46 |
| C=44 w-refit (fixed U0) | 21.3710 | |
| C=44 continuous, 522 evals / 210 s | **16.6290** | |
| C=44 nearest rounding / +w refit | 397.63 / 334.35 | |
| C=44 after 6 batch-flip rounds | 238.6808 | official e1 18.23, λeff 66.59 |
| C=42 w-refit (fixed U0) | 24.3940 | |
| C=42 continuous, 412 evals / 163 s | **19.8755** | |
| (8,127,46) w-refit | 86.0304 | |
| (8,127,46) continuous, 460 evals / 172 s | 35.7642 | far from 20, still descending |

One-body (`h1'` from the baseline quantized two-body rows):
| tree / brot | e1 (mHa) |
|---|---|
| log-depth, brot=7, `refresh` (quantize+polish+kicks) | **12.7127** |
| log-depth, brot=6, quantize -> polish -> refresh | 36.215 -> 35.696 -> **33.868** |
| path tree, brot=6 (same pipeline) | 208.026 -> 205.487 -> **193.916** |
| random rooted chain, brot=6 | 178.259 |

## Findings
1. **The 7-bit two-body grid is the binding constraint, not capacity.** The
   continuous relaxation at C=45 is 15.47 mHa (24% better than the shipped
   20.0), yet nearest grid rounding costs **+385 mHa**: with 75 angles of
   ~0.049 rad granularity a single row's `u u^T` moves by O(0.2), i.e. ~28 mHa
   per row with |w| ~ 0.07, and the 1,143 rows' errors only cancel because the
   shipped words were produced *with the discretization in the loop*. Continuous
   e2 is therefore **not** evidence of quantized feasibility for these shapes.
   Any claim for C<46 must be made by a progressive (r48) quantizer, not by
   rounding a continuous fit (tracked in `20261124_shape_fit2`).
2. The best *on-grid* C=45 point available without moving U is 20.39 mHa
   (w-only refit from the shipped words) - 1.9% above the gate.
3. brot=6 one-body is **closed**: the best measured floor is 33.87 mHa on the
   log-depth tree (1.7x the 20 mHa gate), and non-caterpillar trees are far worse
   (path 194, random chain 178). This matches ABANDONED.md's "brot=6 e1 word
   width floor".
4. `(8,127,46)` is **closed**: continuous only reaches 35.76 mHa after 460 evals
   and is still descending slowly; it would need to reach ~15 mHa continuous to
   have any chance on-grid, and the rho=8 block is not redundant.
5. Useful side fact: at brot=7 `onebody.refresh` gets e1 = **12.71 mHa** vs the
   shipped 19.999998, i.e. the submitted one-body words leave ~7 mHa of gate
   margin unspent (relevant to the loader line, not to the score).

## Verification level
(a) static/count analysis + (b) sampled arithmetic on the official
`evaluate_words` for the assembled candidates (no circuits built, no official
verifier run). **No candidate is adoptable**: all quantized points fail the
20 mHa gate (262.6 / 238.7 mHa).

## Projected costs (if a point had passed; ANGLES held at the baseline 6,714)
| shape | heur T | Q | cost | vs 251,089,554.74 |
|---|---|---|---|---|
| (9,127,46) baseline | 6,500 | 405 | 251,089,554.74 | - |
| (9,127,45) | 6,422 | 405 | 249,594,xxx | -0.60% |
| (9,127,44) | 6,341 | 405 | 248,067,xxx | -1.20% |
| (9,127,42) | 6,183 | 405 | 245,066,xxx | -2.40% |
| (8,127,46) | 6,094 | 404 | 242,774,xxx | -3.31% |

## Next steps
Progressive r48 quantization from the C=45 continuous point (fit2). If the
pipeline plateaus above ~20.3 mHa, C<=45 is dead at brot=7 and the shape line
should stop; the remaining chem levers are the loader (T/pass) and the λ_eff
floor (46.786 vs 46.918, <= 0.28%).

## Files
`main.py` (generator, this dir), `kernel-metadata.json`. Outputs live in the
kernel (not committed): `summary.json`, `*_cont.npz`, `*_quant.npz`.
