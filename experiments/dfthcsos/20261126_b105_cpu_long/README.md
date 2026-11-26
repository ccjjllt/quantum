# 20261126_b105_cpu_long — 11-hour CPU convergence run for the sel=10 shape (9,105,46)

**Status: long kernel launched and healthy; turn ends with it running.** Goal: settle whether a
`sel=10` shape can reach **continuous e2 ≤ 15 mHa** (the GO condition for the −16…−21 % chem
shape line). The 11 h budget at the measured 2.69 ev/s is ≈ **106,000 evals**, 1.5× the
power-law estimate (~72 k) from `20261126_shape_budget`, so the run is sized to *decide* the
question either way.

Kernels (all qingyu1232, CPU, private, internet off):
| slug | ver | status | note |
|---|---|---|---|
| `qcc-chem-b105-probe-20261126` | v1 | **COMPLETE** 724 s | throughput + seed probe (same code/source) |
| `qcc-chem-b105-long-20261126` | v1 | ERROR | kernel source `…lb-33-25733` does not exist |
| `qcc-chem-b105-long-20261126` | v2 | ERROR | `jax.value_and_grad` needs `argnums=(0,1)` (2-arg objective) |
| **`qcc-chem-b105-long-20261126`** | **v3** | **RUNNING** | launched 2026-11-26 22:50:01 CST, 11.0 h → ends ≈09:50 CST 11-27 |

## What the run does

* Source table: **goodpjw2008 v23** `qcc-shorter-chemistry-loaders-lb-33-25737`
  (the brief's `…25733` slug does not resolve; the public-best 33.25737 slug is the real one).
  `submission.zip` 78,062,112 B, member `dfthcsos/submission.npz`; **source e2 = 20.000 mHa**
  (sanity, i.e. the table is at the gate as expected).
* Warm start: per-rho **SVD merge** of the 127 vectors down to B=105 + exact-LS weight refit
  (the same seed as `20261126_shape_budget/k1`, which used v21).
* Objective: float64 packed-pair `e2 = ‖AᵀA − T_w‖_F` with the custom VJP; L-BFGS-B,
  **kappa = 0**, `ftol=1e-15`, `gtol=1e-12`, `maxcor=30`.
* Checkpoint: **every 30 min** the *best-so-far* `(U, W)` (the `nonlocal_pack[0]` logic from
  `20261126_a100_sel10/train_a100.py`) is written to `/kaggle/working/ckpt_b105.npz`
  (`U, W, best_e2, evals, seconds, shape`) and a record is appended to `curve.jsonl`.
  `v_f = float(v)` is used as the e2 when `kappa == 0`, so no extra forward pass stalls the CPU;
  the JIT warm-up is excluded from the ev/s clock.
* End: `cont_lambda` from k1 (offsets via `refine.optimize_offsets` → Λ, E_gap, λ_eff).

## Measured launch facts

| quantity | value |
|---|---|
| source | `…lb-33-25737/submission.zip`, `dfthcsos/submission.npz` |
| target shape | (R, B, C) = (9, 105, 46) → rows 1,021, sel = **10** |
| **seed e2** | **876.479 mHa** (k1's v21 seed: 876.5; local `‖Δ(AᵀA)‖` bound: 877.3) |
| **throughput** | **2.69 evals/s** (probe, steady state; k1 at B=105 measured 2.5) |
| 11 h budget | ≈ **106,500 evals** |
| probe curve | 1,000 ev → 46.01 mHa; 1,842 ev → **37.55 mHa** (372 s / 684 s) |
| probe continuous λ_eff | **49.933** at 37.55 mHa (Λ 306.94, E_gap 4.0888, e1 ≈ 3e-14) |

## Kill rule (recorded per the brief)

**Final continuous e2 ≤ 15 mHa ⇒ GO** (proceed to 7-bit progressive rounding + one-body refresh +
loader re-synthesis). **> 15 mHa ⇒ close the sel=10 shape line.**

## Why the number matters

At the probe's own λ_eff (49.933) the shape costs `49.933·10,358·405 = 209.5 M` = **−15.9 %** vs
v22's 249.13 M ⇒ **GM 35.24**; if convergence brings λ back to v21's 46.914 the cost is 196.8 M
⇒ **GM 35.97**. Both are above the 34.50 #1 target, so the accuracy gate is the only thing
between this shape and a #1-class score.

## How to collect the result

The kernel writes to `/kaggle/working`; when it completes (or is killed at the 12 h limit — the
30-min checkpoints protect the work):

```
for i in $(seq 1 10); do KAGGLE_API_TOKEN=$(cat /Users/zhaohuaxiang/.kaggle/access_token_qingyu1232) \
  kaggle kernels output qingyu1232/qcc-chem-b105-long-20261126 -p out >/dev/null 2>&1 && break; sleep 5; done
# out/ckpt_b105.npz (best U,W), out/curve.jsonl, out/summary.json, out/log.txt
```

The Kaggle CLI cannot read a *running* kernel's log (`kernels output`/`files` return nothing), so
the seed/ev/s above were taken from the identical-code probe rather than from the live run.

## Files

`k1/main.py` (the pushed kernel; `HOURS = float(os.environ.get('B105_HOURS', '11.0'))`),
`k1/kernel-metadata.json`, `kaggle_probe/` (probe `summary.json`, `curve.jsonl`, `log.txt`,
`ckpt_b105.npz` at 1,842 evals), `.gitignore` (`*.npz`, logs).
Committed locally on `codex/dfthcsos-research`; no push, no submit, no GPU.
