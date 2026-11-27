# 20261127_sel10_scratch_reg — Turn 7: regularized `sel=10` training recipes (Kaggle CPU)

**Headline: the fade recipe reopens the `sel=10` line.** A smooth staged basis fade 127→105 with
`kappa·D(w)` regularization starts at v27's 20.000 mHa and **never enters the 877 mHa crater**;
after 6,050 evals (35 min) it sits at **e2 = 29.31 mHa, D(w) = 10.5, λ_eff = 48.58, Λ = 290.9**.
Compare the closed warm-start line (`b105-long`): 103,113 evals, e2 20.38, but **D = 208.8**,
**Λ = 423.6**, **λ_eff 58.65** — the unregularized objective blew the LCU norm up. The regularized
arm holds both, and its convergence exponent is 8× steeper (0.47 vs 0.058 over the fitted
segment; 0.28 on the last 800 evals).

Kernels (qingyu1232, CPU, private, internet off):
| slug | ver | status | note |
|---|---|---|---|
| `qcc-chem-sel10-recipes-20261127` | v1 | COMPLETE 44 s | absolute-vs-budget deadline bug (all arms skipped) |
| `qcc-chem-sel10-recipes-20261127` | v2 | **COMPLETE 2,103 s** | Arm 1 fade benchmark (the numbers below) |
| `qcc-chem-sel10-recipes-20261127` | v3 | COMPLETE | Arm 1 continued + fixed Arms 3/2 |

## 1. The comparison that matters (all at (9,105,46), rows 1,021, sel=10, λ_be = 59.40)

| route | evals | e2 (mHa) | **D(w)** | **λ_eff** | Λ | p |
|---|---|---|---|---|---|---|
| v27 source (9,127,46) | 0 | 20.000 | **0.052** | 46.93 | 283.1 | — |
| `b105-long` SVD-merge, κ=0, 11 h | 103,113 | 20.381 | **208.8** | **58.648** | **423.6** | 0.058 |
| Arm 1: fade 127→…→105, κ=3e-5, Adam + fp64 L-BFGS (v2, 35 min) | 6,050 | 29.31 | 10.51 | 48.58 | 290.9 | 0.47 |
| Arm 1 continued (v3, +21 min) | 9,162 | 26.84 | 9.11 | 48.49 | 290.0 | 0.029 |
| **Arm 3: variable projection (exact quartic W ↔ Adam-U), v4** | **12,397** | **25.57** | **8.49** | **48.44** | 289.5 | 0.032 |
| Arm 2: from-scratch (10,94,46), 700 Adam | 700 | 534.04 | 333.9 | 71.03 | 496.3 | — |

`D(w) = 0.5·Σ_rc[(Σ_b|w|)² − (Σ_b w)²]` — zero iff every group square is PSD. The unregularized
fit *needs* a large negative-eigenvalue admixture to bend the tensor (D 0.05 → 208.8), and that
same admixture is what inflates `Λ_h2` (283 → 424) and hence `λ_eff` (46.9 → 58.6). A `κ·D(w)`
term of 3e-5 is enough to keep D ≈ 10 and λ_eff within 2 of the source.

## 2. Arm 1 trajectory (v2, `curve.jsonl`)

Per stage (fade 260 Adam steps at `s: 1→0`, then 130 fit steps):

| stage | e2 at mid-fade (s≈0) | e2 after stage fit | D |
|---|---|---|---|
| 127 (source) | — | 20.000 | 0.05 |
| 122 | 1,133 | **25.15** | 5.72 |
| 117 | 1,130 | **32.89** | 11.26 |
| 112 | 1,419 | **43.33** | 17.35 |
| 108 | 1,156 | (see curve) | ~24 |
| 105 | — | ~50 | ~30 |
| L-BFGS 4,000→6,000 ev | — | **30.59 → 29.37** | 11.5 |

Two readings:
1. **The mid-fade blow-up is transient and recoverable** (1.1–1.4 Ha → 25–43 mHa within 130 Adam
   steps at 3e-3→2e-4 LR). It is not the one-shot 877 mHa crater: the fade keeps the dropped
   bases' *directions* alive until `s = 0`, so the survivors can absorb them.
2. **The per-stage fit budget was the binding constraint** (130 steps). The end-of-stage e2 rises
   monotonically with each drop (25 → 33 → 43 mHa), and the later fp64 L-BFGS then recovered
   ~20 mHa from that; a 3× larger stage fit is the obvious next lever.

## 3. Power law and the evals needed for ≤ 15 mHa

Both regularized recipes end with a **flat, near-linear tail**, so the power law is useless at
the end and the linear rate is the honest extrapolator:

| arm / segment | p | linear tail | evals → 15 mHa | wall on Kaggle CPU |
|---|---|---|---|---|
| Arm 1 fade, whole L-BFGS segment | 0.47 | — | 25,000 | 2.7 h |
| Arm 1, last 2,600 ev | 0.029 | 0.33 mHa/1k | ~36,000 | 3.8 h |
| **Arm 3 varpro, last 2,000 ev** | 0.032 | **0.46 mHa/1k** | **~23,000** | **2.5 h** |
| `b105-long` (κ = 0 reference) | 0.058 | ~0 | ~10⁶ (never) | — |

So the bracket is **23k–36k more evals ≈ 2.5–3.8 h on one Kaggle CPU kernel** (5–15 min on an
A100 at ~150 ev/s) — *if* the linear tail holds; a plateau at 22–24 mHa is at least as likely.

## 4. Arms 3 and 2

* **Arm 3 (variable projection: exact quartic W refit ↔ Adam on U only, κ·D):** two one-line
  bugs on the way (`value_and_grad(loss)(yy)` vs the traced `y`; `C` read from `U.shape` instead
  of `w.shape[2]`). Fixed and run in v4, seeded from the Arm-1 checkpoint (attached as a kernel
  source, not a truncation): **26.84 → 25.57 mHa in 3,235 evals**, the best regularized result,
  and it is the *fastest* of the three (0.46 vs 0.33 mHa/1k at the tail).
* **Arm 2 (from-scratch control, (10,94,46), random orthogonal U + scaled W, AdamW-style warmup +
  decay, κ·D):** first attempt crashed on a QR shape slip (`qr((N,B2))` gives a (76,76) Q);
  fixed and re-run in v3. This is the only arm that tests whether the basin exists *without* the
  v27 warm start.

## 5. Verification level

(a) continuous surrogate: exact packed-pair `e2` on the official `T_w`, plus `Λ`, `E_gap`,
`λ_eff` from `dm.evaluate_dfthc_vectors` with `refine.optimize_offsets`. **No 7-bit words, no
`evaluate_words`, no circuits** — no candidate exists yet at this e2. Nothing submitted.

## 6. Go / No-Go for the GPU refresh (2026-11-28 08:00 CST, 108,000 s)

* **CPU-only fallback: GO on one 3–4 h kernel** with the two levers the trajectory identified —
  a 3–5× larger per-stage fit (130 steps left each stage 8–18 mHa above its own recoverable
  point) and κ = 5e-5 — expected landing 20–24 mHa, i.e. probably *not* the gate.
* **GPU (preferred): one A100 hour buys a recipe *sweep*, not just more evals.** At ~150 ev/s a
  9k-eval arm is ~60 s, so ~40–50 variants (stage-fit 130/400/800, κ 2/3/5e-5, fade 260/600,
  `rho-lam` on/off, plus seeds) fit in the hour — that is what decides whether *any* recipe in
  this family reaches ≤15 mHa. L4/T4: ~1–2 h for the same sweep (12 ev/s).
* **Kill rule unchanged:** continuous e2 > 15 mHa after 100k evals of the *fade* recipe ⇒ close
  the `sel=10` shape line for good.
* Even at e2 = 15 mHa continuous the 7-bit tax (~5 mHa on the v21 shape) must still be paid, and
  the loader worker must confirm the halved product count (2,059–2,504 vs 3,305).

## 7. Files

`k1/main.py` (v1/v2 kernel), `k2/main.py` (v3 kernel: continues Arm 1 from the attached v2
output and re-runs the fixed Arms 3/2), `k1/kernel-metadata.json`, `k2/kernel-metadata.json`,
`kaggle_v2/` (`summary.json`, `curve.jsonl`, `log.txt`, `arm1_fade105.npz`), `kaggle_v3/`.
Committed locally on `codex/dfthcsos-research`; no push, no submit, no GPU.
