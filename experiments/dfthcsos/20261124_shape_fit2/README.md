# 20261124_shape_fit2 — r48-style progressive rounding at (9,127,45)

Kernel: `qingyu1232/qcc-chem-shape-fit2-20261124`. v1/v2 crashed on a shape bug
(<40 s each); v3 ran the whole stage loop and then crashed in
`onebody.signed_gauge` on a 1-D word array (the stage numbers below are valid and
complete). Runtime of the stage loop ~540 s. Output `summary.json`.

## Hypothesis
`(9,127,45)`'s continuous relaxation is 15.47 mHa (see `20261124_shape_fit1`),
i.e. 4.5 mHa of headroom below the 20 mHa gate. If the gap between continuous
and quantized were the usual ~0.2 mHa, a progressive (r48/quantize.py-style)
rounding - freeze the angles whose rounding hurts most, refit the free angles +
w each stage - would land well under 20 mHa and give -0.60% chem cost.

## Method
Start point: `c_9_127_45_cont.npz` from the fit1 kernel (continuous U, w;
e2 = 15.4671 mHa).
Angle space: `encode.signed_angles`, 85,725 angles (1,143 rows x 75).
Per stage (FREE = 0.76, 0.58, 0.44, 0.33, 0.24, 0.17, 0.11, 0.07, 0.035, 0.0):
1. harm of rounding each free angle = `min(2g dv + c dv^2)` over the two
   neighbouring grid points, with `g = d(0.5 e2^2)/dtheta` and `c` the mean
   Gauss-Newton curvature from 2 random symmetric probe matrices;
2. freeze the `need` most harmful angles at their chosen grid value;
3. L-BFGS-B over the remaining free angles + w on `e2 + 2e-5 D(w)`,
   60 iters (stage 0) / 130 iters (later stages), maxcor 25.
Stage "e2" is the exact e2 of the point with frozen angles on the grid and free
angles at the fitted value (a preview of the all-grid limit).

## Result — plateau at 35.69 mHa (fail)
| stage | frozen | e2 preview (mHa) | s |
|---|---|---|---|
| 0 | 0.240 | 58.9387 | 45 |
| 1 | 0.420 | 45.9017 | 106 |
| 2 | 0.560 | 40.5693 | 168 |
| 3 | 0.670 | 38.3869 | 229 |
| 4 | 0.760 | 36.9409 | 290 |
| 5 | 0.830 | 36.2027 | 352 |
| 6 | 0.890 | 35.9103 | 413 |
| 7 | 0.930 | 35.7766 | 476 |
| 8 | 0.965 | 35.7072 | 536 |
| 9 | 1.000 | **35.6918** | 538 |

## Interpretation
* Rounding 24% of the angles costs **+43 mHa** (15.47 -> 58.94): the 7-bit grid
  (pi/64 = 0.049 rad per angle, 75 angles per row) is far too coarse for the
  continuous fit, whose rows are off-grid by ~0.5 LSB everywhere.
* The free-angle + w refits recover monotonically (58.9 -> 35.7) but the
  all-grid limit is 35.69 mHa, i.e. **1.8x the gate**. The continuous headroom
  is not reachable by freezing a drifted continuous point.
* This is *not* evidence that no on-grid C=45 point near the shipped words can
  pass: the shipped words with a w-only refit sit at **20.39 mHa** (fit1), so
  the relevant question is whether 0.39 mHa can be recovered by moving words on
  the grid (see `20261124_shape_fit3`). Lesson for the briefing: continuous
  e2 headroom says nothing about 7-bit feasibility; only on-grid searches do.
* A full-strength version of this recipe (13 stages, 300-2000 iters, Adam +
  polish_words coordinate descent) is what the shipped C=46 table presumably
  used; the ~0.2 mHa continuous->grid loss reported for C=46 is *not*
  reproducible from an unconstrained continuous fit.

## Verification level
(a)/(b): exact arithmetic on the official `evaluate_words` path only, no
candidate produced (the crash was only in the final gauge conversion; the
all-grid e2 = 35.69 mHa is already 78% above the gate).

## Next
`20261124_shape_fit3` runs the decisive on-grid experiment: batch discrete
descent of the *shipped* words (on-grid) at C=45 with w refits, to see whether
20.39 mHa can be pushed under 20.0.
