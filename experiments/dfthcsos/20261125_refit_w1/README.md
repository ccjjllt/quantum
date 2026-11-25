# 20261125_refit_w1 — lambda_eff refit on goodpjw2008 v16 (fixed angle_words)

Kernel: `qingyu1232/qcc-chem-refit-w1-20261125` **v5, COMPLETE**, 1,532 s, CPU
private, internet off. (v1-v4 of the same slug failed on infrastructure: v1 ran
without the v16 mount, v3/v4 crashed before the refit because the v16 kernel is
not a valid `kernel_sources` entry and the auxiliary blob module is not uploaded
by `kaggle kernels push`; v5 embeds the v16 table + loaders inside `main.py`.)

## What is fixed and what is refitted
* `angle_words` (1219 x 75, recovered from the 15 loaders exactly as the
  verifier does), `U`, `tree_edges`, the 15 `.kmb` loaders and the shape
  `(R,B,C) = (9,127,46)`, `brot=7`, `J=5` stay as in v16.
* Refitted: the lower-case weights `w (9,127,46)` and the identity offsets
  `W (9,46)` (submitted as `W`, `H2_I = W + sum_b w`).

## v16 reproduced exactly (full official verify, `seed=20261125`)
| quantity | value |
|---|---|
| status / score | **PASS / 250,195,979.3541336** |
| T_total = heuristic + ANGLES | 13,168 = 6,500 + 6,668 (3,334/pass) |
| Q_total | 405 |
| error_1 | 0.01999999987999444 (19.99999988 mHa) |
| error_2 | 0.01999999987939715 (19.99999988 mHa) |
| Lambda = sum|lam| + L1 | 283.05724050636684 = 12.908277099593867 + 270.14896340677313 |
| E_gap | 3.914898000017274 (floor + 1.73e-11) |
| lambda_eff | 46.91432641685298 |

My own cheap formulas (JAX, packed-pair e2 + `eigvalsh`) reproduce all five
metrics: e1 0.019999999879994172, e2 0.01999999988025024, Lambda
283.057240506367, E_gap 3.9148980000197753, lambda_eff 46.91432641686787.

**v16 sits on three gates at once**: e1 and e2 are 1.2e-7 mHa below their
20 mHa limits and E_gap is 1.7e-11 Ha above its floor. All of the remaining
lambda_eff headroom has already been spent.

## Lever 1 — exact gate-preserving column rotations (no gain)
For each rho, rotate the copy columns of `A_r = [w_r; w_B,r]` by an orthogonal
`Q`. This preserves `A A^T`, hence `X` (error_2), `h1'` (lambda_j and error_1)
and `sum_c W^2` (E_gap); only the L1 term `0.25 sum_c (sum_b|w| + |W+sum_b w|)^2`
can change. `refine.rotate_columns` (pair sweeps + smoothed O(C) descent + basin
hopping) is the optimizer for exactly this term.
Result: 10 seeds x (3 sweeps + 14 hops) -> **L1 = 270.14896340677313 unchanged,
e1 drift 0.0, gap drift 0.0**. The gauge is converged; v16 (and ozertuu before
it) already ran it.

## Lever 2 — joint (w, W) L-BFGS with e1/e2/gap/Lambda penalties (no gain)
Penalty targets in this kernel were *tighter* than v16's point (e1, e2 <= 19.90
mHa, gap >= floor + 2e-7), which is a handicap; even so the best point is
46.914344648952 (e1 19.9993, e2 20.0000, gap +8.3e-7) i.e. **worse** than v16.
The corrected, fair-target version is `20261125_refit_w2`.

## Verification level
(c) FULL official `dfthcsos.verify` PASS for the reproduced v16 package
(15 loaders + rebuilt `submission.npz`), 21.8 s, 78,016 shots, with the
simulator seed pinned to 20261125 so the Toffoli count is comparable.
No candidate was produced (nothing beat v16), so no candidate was verified.

## Note on the rebuilt npz
The kernel rebuilds `submission.npz` from sha256-pinned copies of v16's
`W`, `H2_I`, `tree_edges` and the 15 loaders, with a **shape-only placeholder
`U`** (zeros) because the verifier never reads `U`'s values: it decodes the
vectors from the circuits (`U` is used only for `shape[-1]`), and `H1_I` /
`Hsym_lower` are replaced by the baseline shifts on load. The reproduced score
is bit-identical to v16's published 250,195,979.35, so the substitution is
behaviourally exact.

## Files
`main.py` (the exact pushed kernel: v16 blob + refit), `kernel-metadata.json`.
