# 20261125_refit_w2 — fair-target lambda_eff refit + e1-free probe (decisive, negative)

Kernel: `qingyu1232/qcc-chem-refit-w2-20261125` v1, **COMPLETE**, 342 s, CPU
private. Same fixed data as `20261125_refit_w1` (v16 words/loaders/shape).

## Why a second run
w1 penalised e1/e2 towards 19.90 mHa, which v16 itself does not satisfy
(v16 sits at 19.9999999 mHa on both). w2 repeats the optimisation with the
targets **just inside the real gates** (e1, e2 <= 19.999 mHa, i.e. 1e-3 mHa
inside; E_gap >= floor + 5e-10) so that v16's own point is feasible and the
optimiser only moves if lambda_eff actually drops.

## Results
| point | lambda_eff | e1 (mHa) | e2 (mHa) | E_gap - floor | note |
|---|---|---|---|---|---|
| v16 (start) | **46.914326416868** | 19.9999999 | 19.9999999 | 1.7e-11 | |
| rotation check (3 seeds) | 46.914326416868 | 0 drift | - | 0 drift | L1 unchanged |
| joint, penalty weight 0.02 | 46.914326677685 | 20.0000 | 20.0000 | 4.4e-8 | nit=5 |
| joint, weight 0.05 | 46.914326586338 | 20.0000 | 20.0000 | 2.8e-8 | nit=3 |
| joint, weight 0.2 | 46.914327183799 | 20.0000 | 20.0000 | 1.3e-7 | nit=2 |
| **probe: no e1 gate at all** (h1p free) | 46.914326562879 | 20.0000 | 20.0000 | 2.4e-8 | nit=4 |

Every candidate is *above* v16. The e1-free probe is the important one: with the
error_1 gate removed entirely (target 10 Ha), L-BFGS still returns
lambda_eff = 46.91432656 and e1 stays at 20.000 mHa - i.e. **the 12.7 mHa
one-body slack buys nothing**, because lambda_eff has no descent direction in
the h1' direction at this (X, w) either.

## Interpretation (why the 46.786 "floor" is not reachable here)
`lambda_eff = sqrt(g (2 Lambda - g))`, so `d lambda_eff = 0.08345 dLambda +
5.95 dg`. At v16 `g = E_gap` is 1.7e-11 above its hard floor (cannot go down)
and
`Lambda = sum|lambda_j| + 0.25 sum_rc (sum_b|w| + |W+sum_b w|)^2 = 12.9083 + 270.1490`.
Cutting lambda_eff by 0.1 needs `dLambda = -1.2` (-0.42% of Lambda):
* the L1 part (95% of Lambda) is already at its optimum over the *entire*
  orthogonal column gauge (13 independent rotation searches, zero change), and
* the only other knob, changing `w`'s magnitudes, must be paid for with
  error_2, which has 1.2e-7 mHa of slack (and vice versa for error_1/h1').

So 46.9143264 is the optimum of the constrained problem *at these words*, and
the 46.786 SDP bound (topic 760029) is an unconstrained bound that the four
gates do not allow to be approached. The earlier estimate "0.28% of chemistry
remains in the lambda_eff refit" is not available: the measured remaining
headroom is < 2e-7 in lambda_eff (< 5e-7 % of chem cost).

## Verification level
(b) exact arithmetic + the reproduction of v16's official metrics (see w1 for
the full official PASS at the same seed). **No candidate**: nothing beat v16, so
nothing was assembled or submitted.

## Recommendation
Close the lambda_eff line for dfthcsos. The only routes left to a smaller
lambda_eff are (i) a different 7-bit table whose error_2 floor is lower (shape
line, closed: C=45 gives 20.39 mHa on-grid) or (ii) different one-body rows that
let h1' move (needs re-emitted loaders, and the probe shows the payoff is ~0
anyway). Spend the remaining chem budget on loaders (T/pass 3,334 -> ?).

## Files
`main.py` (exact pushed kernel), `kernel-metadata.json`.
