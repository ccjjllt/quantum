# 20261124_shape_fit4 — wrapped 1-LSB descent at C=45/44/42 (decisive, negative)

Kernel: `qingyu1232/qcc-chem-shape-fit4-20261124` v1, CPU private, **COMPLETE**,
171 s. Output `summary.json`.

## Purpose
Fix the clipping caveat of `20261124_shape_fit3`: lift the shipped words with
`encode.signed_angles(U0)` (a true signed-gauge lift, round-trip check
`e2 = 20.0000 mHa` vs baseline 19.999998 -> the shipped U is exactly on the
7-bit grid) and allow 1-LSB moves to **wrap** instead of clip, so every angle can
move both ways.

## Method
Same batch descent as fit3: per round, gradient `g = d e2/d theta`, try flipping
the top-n angles (n = 32, 128, 512, 2048, 6000 by |g|) one 1-LSB step along
`-sign(g)` with wrap-around, tabu 2 rounds, exact packed-pair e2 re-evaluation,
`w` refit after an accepted batch. `w` init = per-rho SVD truncation of the
shipped `w` + exact quartic L-BFGS refit at fixed `U0`.

## Result — no improving move exists at the 1-LSB neighbourhood
| C | w-only refit from U0 | after descent | verdict |
|---|---|---|---|
| 45 | **20.3921 mHa** | 20.3921 (round 0: no improving batch) | closed |
| 44 | **21.3710 mHa** | 21.3710 (round 0: no improving batch) | closed |
| 42 | **24.3940 mHa** | 24.3940 (round 0: no improving batch) | closed |

## Conclusion
The shipped 7-bit word table is a **1-LSB local optimum**: not one of the five
batched move sets (32 ... 6,000 simultaneous unit flips, chosen by exact
gradient) lowers e2 at C=45. The C-truncation loss (0.39 mHa at C=45) is
structural, not an optimization artefact.

Combined with fit1 (continuous 15.47 mHa but nearest rounding 400 mHa) and
fit2 (progressive r48-style rounding plateaus at 35.69 mHa), the verdict for the
shape line is:

* **(9,127,45) = 20.39 mHa is the best on-grid point reachable from the shipped
  table -> +1.96% over the gate -> CLOSED.**
* **(9,127,44) = 21.37, (9,127,42) = 24.39 -> CLOSED.**
* **(8,127,46): continuous 35.76 mHa and still descending -> CLOSED.**
* **brot=6 one-body: 33.87 mHa floor -> CLOSED.**
* The 7-bit two-body grid (pi/64 per angle, 75 angles/row) is the binding
  constraint on every shape reduction; the only feasible lever left on
  dfthcsos is the loader T/pass and the lambda_eff floor (46.786 vs 46.918,
  <=0.28%).

## Verification level
(b) exact arithmetic on the official `evaluate_words` path. No adoptable
candidate; nothing was assembled at C=44/42 (all fail the 20 mHa gate by 2-22%).

## Files
`main.py`, `kernel-metadata.json`.
