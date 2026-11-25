# 20261125_gpu_coopt / Turn 2 — Kaggle-CPU co-design of the angle words (bit 0)

**Status: closed. No candidate.** The exact loader prize is confirmed (bit 0 of the loaded
words ≡ 0 ⇒ 254 CCX/pass ⇒ `T_total` 13,166 → 12,658 ⇒ **GM 33.21 → 33.65**), but the
accuracy cost of the constraint is **9–19× the available headroom**: the best obtainable
2-body table with bit 0 cleared on just 20 of 75 columns is **e2 = 153.1 mHa** (cold) /
188.4 mHa (warm repair), gate 20,
and the one-body side lands at **e1 = 124 mHa**. Two independent optimisers were used
(cold progressive rounding from the continuous optimum, warm constrained repair from the
shipped on-grid table); both fail by an order of magnitude.

Kernels (all `qingyu1232`, CPU, private, internet off, competition + `aslan007x/qcc-v4-portfolio`
+ `sohier/…starter-kit` + `leotang09/vqcc-t7421-eligible-generators`):
| slug | ver | status | s | purpose |
|---|---|---|---|---|
| `qcc-chem-coopt-bit0-20261125` | v1 | COMPLETE | 1,116 | first cut (two bugs, see §2) |
| `qcc-chem-coopt-bit0b-20261125` | v1 | COMPLETE | 2,746 | fixed: cold pipeline, 4 variants |
| `qcc-chem-coopt-warm-20261125` | v1–v4 | COMPLETE(v4) | 1,565 | raw + warm constrained repair |

## 1. Pipeline validation (level b)

`refine.official` = the official `dfthcsos.verify.evaluate_words` on the supplied word
table. Run on the shipped (aslan v16) table it reproduces the recorded official metrics
bit-for-bit: **e1 = 19.9999980 mHa, e2 = 19.9999985 mHa, Λ = 283.101044, E_gap =
3.914898002, λ_eff = 46.917981628** (recorded: 250,195,979 / 46.917981628). So every
number below is on the official metric path.

## 2. What was built

* `main_turn2.py` — U-space float64 packed-pair L-BFGS fit of the two-body rows (the
  `20261125_shape_sel10` trainer: `e2² = ‖AᵀA − T_w‖²` on 2,926 packed pairs with a custom
  VJP), progressive rounding (`quantize.py`-style curvature-ordered freezing + masked
  L-BFGS refit of the free angles and w), then assembly via
  `refine.Problem/optimize_offsets/rotate_columns` + `onebody` and the official gate.
* `main_turn3.py` — the same with **warm start from the shipped words** and a **pinned
  mask**: the selected columns' bit 0 is projected to 0 first, then the other angles are
  refit continuously and re-rounded. Also the "no angle movement" baselines.
* `main_turn4.py` — weight-tiered variant (prepared, not run: §4 shows it cannot pay).
* `check_candidate.py` — local GF(2) audit of a candidate's bit-0 structure/ANF mass.

Bugs found and fixed on the way (worth recording): the rounding must be
`round(θ/π·64)/64` (a missing `scale` made every first attempt garbage); `onebody_quant`
pulls `quantize.py`, which imports `dfthc` — a stub module is needed on Kaggle; word parity
is preserved by `onebody.signed_gauge` (negation and `+64` are even), so a bit-0 pin
survives the gauge fix.

## 3. Results — 2-body rows, bit 0 ≡ 0 (all e2 in mHa, official path)

Continuous fit from the stored `U`: **14.57 / 14.85** (two runs) — reproduces the
`shape_sel10` calibration.

| variant | batches | cols | raw (no angle movement) | + w refit | **warm repair** | cold pipeline |
|---|---|---|---|---|---|---|
| plain (control) | – | 0 | 20.00 | – | – | **52.95** |
| even4 | 0,1,4,5 | 20 | 735.96 | 350.18 | **188.39** | 153.08 |
| even8 | 0,1,4,5,6,7,10,11 | 40 | 782.88 | 365.90 | **252.24** | 164.71 |
| evenA | all 15 | 75 | – | – | – | 179.56 |

Assembly of the best variants (`refine.official`, 2 offset rounds each):

| table | e1 mHa | e2 mHa | λ_eff | ok |
|---|---|---|---|---|
| plain, cold (52.95) | **13.04** | 52.95 | 48.631 | no |
| even4, cold (153.08) | **141.10** | 153.08 | 54.310 | no |
| even4, warm (188.39) | **123.98** | 188.39 | 54.589 | no |

Two things stand out:
1. **Cold re-rounding cannot even reproduce the shipped 20 mHa** (52.95 mHa), matching
   `20261124_shape_fit2`'s "continuous headroom does not transfer" (35.69 there). The
   shipped table is a much better *on-grid* point than anything progressive rounding finds
   from the continuous optimum.
2. **Warm repair from the shipped point still lands at 188 mHa** for 20 columns: the e2
   trajectory only descends 273 → 188 over seven freezing stages, i.e. the free angles
   cannot absorb a ±1-step change of bit 0 on 20 columns. 20 columns is 26.7% of the table
   but only ~0.5% of the entries — the constraint is *not* a small perturbation.
3. The one-body side fails too: with the same 20 columns pinned even, the refreshed
   one-body rows give e1 = 123.98–141.10 mHa (vs 13.04 mHa unconstrained). Matches Turn 1's
   251.87 mHa for a full one-body bit-0 clear.

## 4. Cost side (exact, local GF(2) — no chemistry)

Per-circuit bit-0 cost of the v17 family (already in Turn 1's census): 48/45/–/–/–/56/–/52/
–/–/–/53/–/–/– = **254 CCX/pass**, all in class A.

| structure of the bit-0 plane | ANF mass (base 77,336) | implied CCX/pass | T saving |
|---|---|---|---|
| bit 0 ≡ 0 (this turn's target) | 0 | 0 | −254 (−3.86%) |
| per-16-block affine (`quantize.py --coded`) | 30,408 (39.3%) | ≈100 | ≈−154 (−2.3%) |
| `bit0 = 0` on the 60% lowest-weight leaves | 76,940 (99.5%) | ≈253 | ≈0 |
| `bit0 = 0` on the 75% lowest-weight leaves | 76,480 (98.9%) | ≈251 | ≈0 |
| `bit0 = 0` on the 85% lowest-weight leaves | 76,048 (98.3%) | ≈250 | ≈0 |

**The weight-tiered idea is dead on the cost side**: zeroing bit 0 on a *subset of rows*
leaves a function whose ANF stays dense over the 11-bit cube (99% of the mass), so the
loader pays nearly the full price. Only a column that is *identically zero* (or exactly
per-16-block affine) is cheap. This also means the `--coded` route's real prize is −2.3%
T, not −3.86%, and it needs 23.7% of the bit-0 bits changed — the same accuracy wall.

## 5. Verification level

(b) — official `evaluate_words` on assembled factorizations (no circuits, so no official
verifier run, no level (c)); the base row of §1 is an exact reproduction of the recorded
official metrics. **No candidate: no submission.npz was produced.** Nothing was submitted.

## 6. Conclusion / recommendation

* Close the **word-coarsening** line for dfthcsos. The constraint's cost (≥ +168 mHa at 20
  columns) is 30× the continuous headroom (5.2 mHa) and 9× the gate; both a cold and a warm
  optimiser fail, and the two failures are mutually consistent.
* The 2-body continuous fit is reproducible and cheap (14.6 mHa in ~380 s on Kaggle CPU);
  what is missing is not headroom but a *word-level* optimiser that can move on-grid, and
  the measurements say none of the obvious ones can (see also `20261124_shape_fit3/fit4`:
  no improving on-grid batch from the shipped table).
* Remaining chem levers are plan-level (loader synthesis on the *existing* table), not
  word-level. If anything is retried here it should be the `--coded` route run as a full
  `quantize.py --coded --x64` job with a proper Adam schedule (100+ stages), which is the
  one configuration whose cost/accuracy frontier is untested end-to-end; its ceiling is
  −2.3% T.

## 7. Files

`main_turn2.py` (v1, buggy), `main_turn2_v2.py`, `main_turn3.py` (warm), `main_turn4.py`
(tiered, prepared), `check_candidate.py`, `k2/ k2b/ k3/ k4/` (kernel-metadata.json +
main.py as pushed), `kaggle/summary_*.json` (all three runs), `kaggle/log_*.log`.
`*.npz` (cont/words/cand, 1.1 MB each) are git-ignored; they are re-downloadable from the
kernel outputs.
