# 20261125_shape_sel10 — R>=10 / B<=94 shapes with 76+R*B <= 1024 (10-bit selection)

Kernel: `qingyu1232/qcc-chem-sel10-probe-20261125`, **v4 COMPLETE** (1,750 s).
Earlier versions of the same slug (v1 492 s, v2 467 s, v3 354 s) were trainer/gate
iterations (see "What was tried" below); all are documented because they carry
the negative information about the seed.

## Shapes: exact `heuristic_costs` (verifiers/dfthcsos/verify.py, chi=10, brot=7)
| shape | rows | sel | hT | Q | hT*Q vs (9,127,46) |
|---|---|---|---|---|---|
| (9,127,46) baseline | 1219 | 11 | 6,500 | 405 | - |
| (10,94,46) | 1016 | 10 | 5,931 | 407 | **-8.3%** |
| (12,79,42) | 1024 | 10 | 5,696 | 407 | **-11.9%** |
| (15,63,46) | 1021 | 10 | 5,964 | 389 | **-11.9%** |
| (15,63,36) | 1021 | 10 | 5,300 | 389 | -17.8% (not fitted) |
| (15,63,30) | 1021 | 10 | 4,877 | 388 | -20.2% (not fitted) |
| (10,94,42) | 1016 | 10 | 5,646 | 405 | -13.1% (not fitted) |

(The briefing's Q=404/387/388 numbers reproduce only for C=42 at B=94 and for
(15,63,30); with chi=10, `outer+inner persistent = 83` the exact values are the
table above. nrows <= 1024 does give sel=10 for every R>=10/B<=94 shape.)

## Calibration (required first) — PASS
`(9,127,46)`, initialised by splitting the published `17a76582` table's own
`X_rc` blocks (exact least-squares seed reproduces `e2 = 20.0000 mHa`), then a
float64 packed-pair L-BFGS on (U, w) for 420 s / 658 evals:
**error_2 = 14.8169 mHa (< 15)**. Trainer and objective are correct; the
published-table init is the thing that avoids the NR-0461 bad-init trap.

## New shapes — measured (each: same pipeline, 400 s / ~600 eval L-BFGS)
| shape | seed e2 | **fitted continuous e2** | continuous lambda_eff |
|---|---|---|---|
| (10,94,46) | 1,085.5 mHa | **62.53 mHa** | 53.65 |
| (12,79,42) | 2,731.8 mHa | **95.08 mHa** | 56.75 |
| (15,63,46) | 2,179.4 mHa | **132.59 mHa** | 59.09 |

None is within 4x of the 16.0 mHa bar, so the 7-bit progressive-rounding stage
was **not** entered (the (9,127,46) calibration shows the continuous -> 7-bit
gap is ~5 mHa: 14.8 -> 20.0; a shape needs continuous ~15 mHa to have a chance).

## What was tried (and why the seeds are the blocker)
1. **v1 — Leotang `chem/fit.py` Cholesky seed properly**: pivoted Cholesky of the
   shifted pair tensor (414 leaves, full-metric truncation 7.07 mHa), balanced
   k-means (8 starts, "most compact" 53 orbitals/group), simultaneous OMP
   (B=127 vectors per group, exact weight least squares), then 260 s L-BFGS:
   seed e2 995 mHa -> **148.4 mHa**. This is exactly the NR-0461 bad-init basin;
   the seed's own leaf-fit residual (688 mHa) is not the DF-THC objective and the
   OMP groups are far too broad. Leotang's pipeline spends 20,000 L-BFGS steps
   plus Adam on this.
2. **v2 — repartition the published `X_rc` by orbital-profile k-means, OMP over
   the X's *eigenvectors***: seed 959 mHa -> 88.7 mHa in 620 evals. Same trap:
   the candidate vectors are not the ones the X's were jointly built from.
3. **v3/v4 — split the published blocks (never merge across sources) and keep
   the B most important published vectors, exact least squares**: exact for
   (9,127,46) (seed e2 = 20.0000), but for B < 127 it truncates each block's
   127-vector basis. The published vectors are *all* essential: keeping the top
   63 of 127 (15,63,46) explodes the seed to 2.18 Ha, keeping 94 of 127
   (10,94,46) to 1.09 Ha. A 400 s refit recovers only to 62-133 mHa.

**Core finding**: every published (9,127,46) block needs its full 127 shared
vectors (the |w| spectrum has no tail to truncate), so a B<127 shape cannot be
initialised by repartitioning the published table; it needs a genuine
from-scratch fit at the published compute scale. The 10-bit-selection prize
(hT*Q -8% to -12%, plus the loader's 11->10 address-bit saving) is real but it
sits behind a multi-hour training campaign per shape, with a ~5 mHa
continuous-to-7-bit penalty to clear on top.

## Verification level
(a)/(b): exact arithmetic and the official continuous evaluator
(`dfthc_math.evaluate_dfthc_vectors`). No 7-bit words were produced, no official
`evaluate_words`/verify run for these shapes (none qualified).

## Files
`main.py` (v4, the pushed kernel), `main_v1_cholseed.py` (v1 from-scratch
Cholesky seed), `main_v2_repartition.py` (v2 eigenvector-OMP repartition),
`kernel-metadata.json`; kernel outputs `shape_*_cont.npz` + summary.json.
