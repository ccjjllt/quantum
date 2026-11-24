# 20261124_shapeB_cont111 — v1 (phase A/B valid, C–E invalid: indexing bug)

Worker `qcc-chem-shapeb`. First kernel of the `B≤111` capacity test. **Superseded by
`../20261124_shapeB_cont111b`** for the `(9,111,46)` / `(9,105,46)` numbers; the v1
`(9,127,46)` reference floor below is still the number quoted elsewhere.

## What was run

Kaggle `qingyu1232/qcc-chem-shapeb-cont111-20261124` v1 (COMPLETE, 1,968 s):
* A: shipped words decoded → continuous metrics; reproduces `19.999998/19.9999985 mHa`,
  `Λ 283.1010`, `E_gap 3.914898002`, `λ_eff 46.917982` exactly (packed and official).
* B: free-U packed-pair L-BFGS at the **shipped shape** `(9,127,46)`, 828 evals:
  **e2 = 14.934 mHa**, λ_eff 47.965 (e2-only fit inflates λ_eff; offsets re-optimised).
  Curve: 16.81@100 → 15.64@300 → 15.14@600 → 14.93@800 mHa.
* C–E: **bug** — `drop_indices()` returned the 16 *worst* vectors instead of the
  complement, so `(9,111,46)`/`(9,105,46)` fits actually ran with `B=16` (e2 3.2 Ha),
  and phase D crashed on the shape assertion-free path.

## Why it matters

The shipped-shape free-U floor is **14.93 mHa**, i.e. the bespoke 7-bit word table costs
only ~5.1 mHa over the continuous optimum. That is the quantization headroom any new
shape must fit into; it is what makes `B=111` (continuous 34.0 mHa, see `cont111b`)
hopeless rather than merely hard.

## Verification level

(b) partial: official `dfthc_math` on continuous vectors, packed `error_2` agreement to
1e-9. No quantized candidate, no official verifier run.

## Files

| file | purpose |
|---|---|
| `main.py` | kernel source (v1) |
| `kernel-metadata.json` | slug `qingyu1232/qcc-chem-shapeb-cont111-20261124` |
| `out_v1/summary.json`, `out_v1/*.log` | numbers + log |
| `out_v1/cont_9_127_46.npz` | continuous `(9,127,46)` solution (U, w), 14.934 mHa |
| `README.md` | this file |
