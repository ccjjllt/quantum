# `20261126_sel10_rounding_pipeline` — sel=10 post-training pipeline, dry-run end-to-end

**Status: pipeline built and dry-run end-to-end (COMPLETE); it writes a valid `submission.npz`
that reloads exactly in the official `evaluate_words`.** As expected at the 37.5 mHa probe the
7-bit output fails the 20 mHa gate. The measured 7-bit tax at this early checkpoint is large
(e2 +318 mHa); the progressive `quantize.py` refit is the remaining integration.

- Kernel: `qingyu1232/qcc-chem-sel10-rounding-20261126`
  **v1 ERROR** (Kaggle rejects >1 MB code: 400), **v2 ERROR** (extra continuous call, wrong
  `u_all` shape), **v3 ERROR** (missing REF), **v4 COMPLETE** (~30 min).
  Outputs in `kernel/out/`.
- Checkpoint: `20261126_b105_cpu_long/kaggle_probe/ckpt_b105.npz` (1,842 evals, continuous
  e2 37.55 mHa). Embedded float32 in the kernel (the float64 code file exceeded Kaggle's 1 MB).

## 1. Pipeline (what ran)
`pipeline.py`:
1. **7-bit rounding** of the two-body U angles with the *verifier gauge*
   `to_words(tree_angles(U))` (gauge check: `|dU|max = 0.025`; the signed-gauge
   `signed_words` was wrong here — `|dU|max ≈ 2`, which produced a spurious 493 mHa tax in v2).
2. **one-body refresh** from the final `h1'` (via `refine.assemble` / `onebody.refresh`).
3. **offset refinement**: `refine.refine` (column rotations keeping `A A^T`, then L-BFGS on
   `log λ_eff` with the E_gap/Lambda floors), 2 rounds, `maxiter=800`.
4. **write** `submission.npz` (U, W, H2_I, H1_I, Hsym_lower, tree_edges, angle_words, brot).
5. **reload** with the official `load_inputs` + `evaluate_words`.

## 2. Measured (Kaggle CPU, v4 COMPLETE)
| stage | e1 (mHa) | e2 (mHa) | Λ | E_gap | λ_eff |
| --- | ---: | ---: | ---: | ---: | ---: |
| continuous (ckpt) | ~2.9e-11 | **37.55** | 306.94 | 4.0888 | **49.933** |
| raw 7-bit (nearest) | 210.4 | 355.23 | 383.61 | 174.67 | 321.72 |
| refined 7-bit (offsets) | 22.14 | 355.23 | 293.88 | 8.0031 | 68.116 |
| **reloaded npz** | 22.14 | 355.23 | 293.88 | 8.0031 | **68.116** |

- **7-bit e2 tax vs continuous: +317.7 mHa**; e1 goes to 22.1 mHa (the one-body refresh
  recovers most of the raw 210, but stays just over the 20 gate at this checkpoint).
- **Gate: FAIL** (`e2 355 > 20`), as expected at a 37.5 mHa continuous probe.
- `submission.npz` is 1,553,602 B and the official evaluator reproduces the refined metrics
  **exactly** ⇒ the format/keys/`brot` are correct and the file loads cleanly.
- Tax is real, not a bug: `‖Δ(AᵀA)‖` from the 7-bit rounding is 300.9 mHa (a local exact
  bound), and a post-rounding least-squares **W re-fit cuts it to 207.2 mHa** (measured).

## 3. The missing progressive step
`quantize.py` (the Turn-2/3 code) rounds the angles **progressively** (freeze the most
sensitive angles each stage, Adam/L-BFGS refit of the free angles + weights, final w-only
stage, `--brot 7`). It is JAX/optax and heavy on CPU, so the dry run used direct nearest
rounding. The pipeline already accepts its output (`pipeline.py --via-quantize words_w.npz`).
At the converged (≤15 mHa) checkpoint the progressive refit is expected to hold the 7-bit tax
near the v21 analogue (14.8 → 20.0 mHa, +5.2), unlike the +318 seen at 37.5.

## 4. Verification level
(b): official `evaluate_words` on the assembled factorization (no circuits, no `.kmb`
loaders; the loader re-synthesis is still pending). The 20 mHa gate fails; nothing at (c).

## 5. Files
| file | role |
| --- | --- |
| `pipeline.py` | reusable round → one-body refresh → offsets → npz → reload |
| `kernel/{main.py,kernel-metadata.json,out/*}` | the Kaggle v4 COMPLETE run (ckpt embedded) |
| `README.md` | this record |

Reproduce on Kaggle CPU: `python pipeline.py CKPT.npz OUT.npz` (needs the verifier fcidump).
