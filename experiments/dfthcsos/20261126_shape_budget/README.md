# 20261126_shape_budget — Turn 5: shape-change feasibility and the A100/L4 budget question

**Status: cost table + convergence probe delivered; recommendation = conditional GO on one
GPU session, NO-GO on any further CPU campaign.** The exact cost model says a `sel=10`
shape (rows ≤ 1024) is worth **−16% to −23% of the chem cost** at the *current* `λ_eff`, and
the `λ_eff` break-even is 59–61 (the measured (10,94,46) continuous value is 53.65, i.e.
comfortably inside). The blocker is not cost and not `λ_eff`: it is the **two-body accuracy**,
and the warm-start route to it is now measured dead — compressing v21's (127-vector × 9-rho ×
46-copy) model to a `sel=10` row count costs **0.28–1.21 Ha** in the pair metric, i.e. 14–60×
the 0.02 Ha error budget.

Kernel (Kaggle CPU qingyu1232, private, internet off):
`qingyu1232/qcc-chem-shape-budget-20261126` v1 (convergence probe, two shapes).
No GPU was used anywhere in this turn.

## 1. Exact cost table (official `SpinFreeData_V1`, chi=10, N=76)

`hT` = `outer + inner + givens` Toffolis, `Q` = the verifier's qubit total
(`persistent + max(temporary)`); `T_load` is my loader model (§2); `T_total = hT + 2·T_load`
(the family runs twice); `λ_be` is the `λ_eff` that exactly ties v21's 249,169,842.41.

| shape | rows | sel | hT | Q | hT·Q | T_load lo–hi | T_total lo–hi | **λ_be** | cost @v21 λ |
|---|---|---|---|---|---|---|---|---|---|
| **v21 (9,127,46,7)** | 1,219 | 11 | 6,500 | 405 | 2.6325 M | 3,306 | 13,112 | 46.92 | 249.13 M |
| (9,127,46,**6**) | 1,219 | 11 | 6,200 | 400 | 2.4800 M | 3,052 | 12,304 | 50.63 | 230.89 M |
| (9,**112**,46,7) | 1,084 | 11 | 6,470 | 405 | 2.6204 M | 3,128 | 12,726 | 48.35 | 241.80 M |
| (9,**105**,46,7) | 1,021 | **10** | 6,042 | 405 | 2.4470 M | 2,158–2,603 | 10,358–11,248 | **59.40** | 196.81 M |
| (9,**96**,46,7) | 940 | **10** | 6,024 | 405 | 2.4397 M | 2,059–2,504 | 10,142–11,032 | **60.66** | 192.70 M |
| (**8**,127,46,7) | 1,092 | 11 | 6,094 | 404 | 2.4620 M | 3,147 | 12,388 | 49.79 | 234.79 M |
| (**10**,94,46,7) | 1,016 | **10** | 5,931 | 407 | 2.4139 M | 2,158–2,603 | 10,247–11,137 | **59.75** | 195.66 M |
| (9,127,**42**,7) | 1,219 | 11 | 6,183 | 405 | 2.5041 M | 3,306 | 12,795 | 48.08 | 243.11 M |

(v21 anchors: λ_eff 46.91430370584927, T_pass 3,307, T_total 13,114, Q 405, cost
249,169,842.41, from the shipped `dfthcsos/submission.npz`.)

Reading the table:
* **Only rows ≤ 1024 change the address width** (sel 11 → 10), and that is where the money is:
  `hT` drops 7–9% (inner prep) *and* the loader products halve (§2). `B=112` and `R8B127`
  keep `sel=11`, so they buy only 2.9–5.5% and give up model capacity for it.
* `Q` is **405, not 404/407**, for the two `B<127, R=9` shapes (the sel-10 saving of one
  selection qubit is absorbed by `max(temporary)`); the earlier (10,94,46) figure of 407 is
  reproduced exactly.
* `brot=6` looks attractive on cost (−6.2%) but is already measured dead on accuracy: 6-bit
  words are the even grid, and forcing it costs e1 = 141–251 mHa and e2 = 858–1,213 mHa
  (20261125_gpu_coopt Turns 2–3).
* `C=42` buys only −2.4% and its on-grid floor at C=45 was already 20.39 mHa
  (20261124_shape_fit3), i.e. it cannot pass.

## 2. Loader model (the low/high bounds in the table)

Anchored on the shipped v21 family (measured: 3,307 T/pass = 1,780 direct products + 1,527
caches, 525 bit-columns = 15 circuits × 5 words × 7 bits, 77 banks of 16 addresses):

* **products ∝ ANF monomial mass**; the mass of one column is `≈2^(sel−1)`
  (measured at sel=11: 538,020/525 = 1,025 ≈ 2^10). So `sel=10` halves it → **lo bound**
  `products ×0.5`; the **hi bound** assumes the rank floor (dim R = 30 over 35 columns) only
  permits `×0.75`.
* **caches ∝ bank count** `ceil(rows/16)`: 77 → 59 banks for `B=96` (×0.77).
* `T_load = 1,780·f_sel·(brot/7) + 1,527·banks/77`, with the ancilla cap at sel=10
  (128−10−35 = 83 slots) ignored, i.e. conservative.
This is a **model, not a re-synthesis**: no loader was rebuilt for these shapes. The
`qcc-gpu-tensor` flip-graph builder is the only way to confirm the product halving.

## 3. The B-reduction wall (the decisive negative, local exact arithmetic)

Warm start as the brief asks — per-rho SVD merge of the least-important vectors, then exact
least-squares re-fit of the weights against v21's `X_rc` — measured in the pair metric
`‖A'ᵀA' − AᵀA‖_F` (a bound on the e2 damage; `A` is (414 × 2926), `‖AᵀA‖ = 12.185`):

| B′ | 120 | 112 | **105** | **96** | 80 |
|---|---|---|---|---|---|
| damage | 0.281 Ha | 0.590 Ha | **0.877 Ha** | **1.213 Ha** | 1.835 Ha |
| in mHa | 281 | 590 | **877** | **1,213** | 1,835 |

**v21's 127-vector basis has no compressible tail**: the weight spectrum is flat
(‖W‖ scatter 0.021 with no decay), so every vector carries independent model content and
merging 22 of them costs 44× the whole error budget. This is why the earlier truncation probe
saw "keeping 94 of 127 gives 1.09 Ha" (`20261125_shape_sel10`): it is not a truncation
artefact, it is the geometry. Consequence: **no `B<127`, `R<9` or `C<46` shape can be reached
from v21 by any warm start** — the only shapes that keep the exact seed are `B=127, R=9,
C=46`, and among those only `brot` changes, which is dead on accuracy.

## 4. Convergence probe (Kaggle CPU, measured)

Two sel=10 shapes, merge seed + the float64 packed-pair L-BFGS trainer, fixed wall-clock
budgets; `e2` as the packed-pair residual, continuous (no 7-bit rounding).

| shape | seed e2 | 625 ev | 1.5–1.6 k | 3.1–3.3 k | 4.7–4.9 k | **final (6.2–6.5 k)** | e2∝N^-p | evals → 15 mHa | cont. λ_eff |
|---|---|---|---|---|---|---|---|---|---|
| **(9,105,46)** | 876.5 | 54.67 | 39.73 | 32.41 | 29.53 | **27.89** | 0.254 | ~72 k | **50.892** |
| (9,96,46) | 1,211.9 | 71.94 | 51.79 | 42.16 | 37.88 | **35.52** | 0.272 | ~155 k | 53.297 |

2,500 s / 6,250 evals per shape at **2.5–2.6 ev/s** on the Kaggle CPU box. The local §3 bound
predicted the two seeds exactly (877.3 / 1,212.8 mHa), so the arithmetic is validated — but the
L-BFGS then *recovers* them by 30–34×, far more than the earlier 400 s probes suggested. The
tail is still flattening (last-quarter exponent −0.16, not −0.25), so 15 mHa is not guaranteed;
what is certain is that 6 k evals is nowhere near the asymptote.

**Cost at the measured `λ_eff` (if the gate were met):** (9,105,46) = 50.892 × 10,358 × 405 =
**213.5 M (−14.3 %, GM 35.0)**; (9,96,46) = 53.297 × 10,142 × 405 = **218.9 M (−12.1 %, GM
34.7)** — both already below v21 *without* the `λ` gains a converged fit would bring
(`Λ` = 320/350 vs v21's 283, still descending).

## 5. GPU budget (A100 vs L4/T4)

One evaluation = `(414×2926)·(2926×2926)` ≈ 7.1 GFLOP + Gram 1 GFLOP, ×~3 for the VJP ≈
**25 GFLOP, fp64**. Measured throughput on Kaggle CPU: see §4. Peak fp64: A100 80GB
9.7 TFLOP/s, L4 0.30, T4 0.25, Kaggle CPU ≈0.05. At 40% efficiency that is
**~150 ev/s (A100) / ~12 (L4/T4) / ~1.5–2.5 (CPU)**, i.e. A100 ≈ 60–100× the CPU box.

| campaign | evals | Kaggle CPU | L4/T4 | A100 |
|---|---|---|---|---|
| one shape, current-probe scale | 650 | 5–7 min | 1 min | 5 s |
| one shape, published scale | 20,000 | 2.5–4 h | 28 min | 2–3 min |
| two shapes + λ/offsets/rounding | 50,000 | 7–10 h | 70 min | 6–8 min |

A ready, resumable script is provided: `train_gpu_checkpoint.py` (custom-VJP packed-pair
objective, cosine-free L-BFGS with `ftol=1e-15`, `ckpt.npz` every 200 evals, `curve.jsonl`,
SIGINT-safe, `--warm v21:<npz>` or `--seed`). **It was not executed anywhere.**

## 6. Go / no-go

* **Cost side: GO.** The `sel=10` prize is −16% to −23% of the chem cost (196.8 M vs 249.2 M
  at `T_load` lo; 209.6 M at hi), i.e. **GM 33.26 → ~35.2–36.0**, worth far more than every
  loader/word line combined. `λ_be` = 59.4–60.7 and the measured analogue is 53.65, so
  `λ_eff` is not in the way.
* **Accuracy: open, but the CPU curve has not plateaued** — 876 → 27.9 mHa (B105) and
  1,212 → 35.5 (B96) in 6.25 k evals, still descending; the power-law fit says 72 k / 155 k
  evals to 15 mHa, the flattening tail says possibly never.
* **Recommendation: one cheap GPU session decides it.** Run `train_gpu_checkpoint.py` on
  **(9,105,46)** (the best B at sel=10: 27.9 mHa, λ 50.9) for **100 k–200 k evals** — on an
  A100 that is **11–22 min**, on an L4/T4 2.3–4.6 h, versus ~22 h on the Kaggle CPU box.
  Kill criterion: **continuous e2 > 15 mHa at 200 k evals ⇒ close the shape line for good**;
  if ≤ 15 mHa, proceed to 7-bit rounding + one-body refresh + loader re-synthesis.
  A from-scratch pivoted-Cholesky/k-means/OMP seed is worth one extra A100 run as a control.
* If a shape does reach ≤15 mHa continuous: then (a) 7-bit progressive rounding + one-body
  refresh must pass the official gate, and (b) the loader worker must confirm the halved
  product count — those are the two remaining gates before it is worth anything.

## 7. Files

`cost_table.py` (exact table, official model), `merge_seed.py` (SVD-merge warm start + damage
bound), `k1/` (probe kernel + metadata), `train_gpu_checkpoint.py` (GPU script, unexecuted),
`kaggle/summary_*.json`, `kaggle/log_*.log` if downloaded.
