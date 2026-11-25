# 20261125_loader_sym — Mirwald-Schnorr bound, dead-word census and free symmetries on the v17 base

**Status: analysis complete, all three levers negative.** Base = goodpjw2008
`qcc-shorter-chemistry-loaders-lb-33-21179` v17, mounted `submission.zip` SHA-256
**`1fa6dca491e0a1bd907f44e63f5cf3c69a6c10548bfe60d60244a3377cbecda2`**, static T
`[245,240,215,215,215,240,215,240,209,215,215,240,215,209,205]` = **3,333**/pass
(k=14 = 205 as claimed), Q = 128 every circuit, official `tof(fwd+rev) = 6,666`.

Kernels (private CPU, internet off):
`qingyu1232/qcc-chem-loader-sym-20261125` (v1, COMPLETE 49 s) and
`qingyu1232/qcc-chem-loader-sym2-20261125` (v1, COMPLETE 51 s). Sources in this dir
(`main.py` + `kernel-metadata.json`, and `sym2_kernel/`), outputs `sym_summary.json`,
`sym2_summary.json`, `run_v1.log`, `run_v2.log`.

## 1. Lever 1 — Mirwald-Schnorr / polar-rank bound (all 15 `delta_k`)

Per circuit: the 35 delta columns as functions of the 11 address bits (zero-padded
Möbius), the 55×35 quadratic-coefficient matrix `Q`, and per-output-bit alternating polar
matrices `S_o` (11×11). Every AND gate `(A)&(B)` contributes a rank-1 term `(l_A ∧ l_B)⊗m`
to `Q` and rank ≤ 2 to `S_o`, so for **any** AND-XOR circuit (with `o`/cache inputs too)

    T_k >= rank(Q)      and      T_k >= max_o rank(S_o)/2 .

| k | T | ANF mass | rank(Q) | max_o rank(S_o)/2 | Σ_o rank(S_o)/2 | products | caches |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 245 | 35,586 | **35** | 5 | 169 | 98 | 147 |
| 1 | 240 | 35,806 | **30** | 5 | 169 | 96 | 144 |
| 2 | 215 | 31,680 | 30 | 5 | 162 | 132 | 83 |
| 5 | 240 | 35,648 | 30 | 5 | 171 | 96 | 144 |
| 8 | 209 | 31,894 | 30 | 5 | 161 | 127 | 82 |
| 14 | 205 | 31,650 | 30 | 5 | 158 | 123 | 82 |
| (all) | 3,333 | 496,070 | 30 (35 for k=0) | 5 | 155–173 | 1,814 | 1,543 |

**Reading:** the exact bound is `T >= 30` (35 for k=0), i.e. **7× below** the achieved
215–245. The polar part is tiny (`rank(S_o) = 10` → 5 hyperbolic pairs per bit), so the
debited cost is all in degree ≥ 3 monomials: the binding quantity is the ANF mass
(31.6k–35.9k monomial instances per circuit, i.e. ≈147 monomials per Toffoli for the
v17 family). The MS bound therefore **does not certify near-optimality** and prices no
reachable headroom; it confirms only that the quadratic part is nowhere near binding.
The same tables are the targets of both the chain and the strict XOR-oracle loaders (the
bound applies to both, since it holds for arbitrary AND inputs), so the bound is
semantics-independent.

## 2. Lever 2 — dead words / don't-cares (all k = 0…14)

Read the definition off the goodpjw2008 notebook (`kaggle kernels pull … -p /tmp/ocproj/gp17`):
their builder (cell 3) allows **changed words** for a batch when the changed entries "only
occur where the amplitude is zero (below 1e-10)"; they applied it to batch 14 only
(123 words), which is exactly the 209 → 205–206 T step. The two-body vector of row
`(rho,b)` enters the metrics only through `X^(rho c) = Σ_b w_b^(rho c) u_b u_b^T`, so a
row is a genuine don't-care iff its whole 46-vector `w[rho,b,:]` is zero.

Measured on the v17 table (`W` shape (9,127,46) from `submission.npz`):

- **dead two-body rows: 0** (both exact-zero and `|w| ≤ 1e-10`), of 1,143.
- `w` entries: 52,578 total, **11,398 exactly 0 (21.7 %)**, 11,413 `|w| < 1e-6`,
  17,954 `|w| < 1e-3` — but only ~10 zeros per row on average, so no row is (or can be
  made) fully dead by zeroing near-zero entries.
- Zeroing "dead" rows changes total ANF mass by **0.00 %** (496,070 → 496,070), and
  moving them to the top addresses also 0.00 % — there is nothing to move.

**Verdict:** no dead-word headroom left; the only exact don't-cares are individual
`(rho,b,c)` weight zeros, which do not free a row's 75 words. The k=14-style trick is
already exhausted.

## 3. Lever 3 — free verifier-invariant symmetries

Legal freedoms (verify.py `evaluate_words`): one-body rows are matched to eigenpairs by
`|overlap|` (row order and sign free), two-body rows are only summed with `w` over `b`
(`b`-permutation free if `w` is permuted with it).

- **(c) signed Givens gauge:** only **75.1 %** of the words satisfy bit6 == bit5, uniformly
  over all 15 batches (the *deltas* are in the gauge — that is what fourqrom.py asserts);
  the words' gauge is a fixed encoding, not a free per-row choice. Gauge-preserving sign
  flips (`w ^= 96`, i.e. ±π) on 5 % / 25 % of rows change total ANF mass by **+0.06 % /
  +0.04 %** — no gain.
- **(a) row permutations** (10 structured variants: sort one-body rows by word value /
  popcount / first / last word, reversed; sort `b` within each rho the same way; both):
  every variant is **worse** (best = identity 496,070; others +0.9 % to +8.4 %). Random
  permutations were +8 % (kernel v1). The natural row/address order is (locally) optimal
  for the ANF mass.

**Verdict:** no symmetry alignment lowers the cost proxies; identity is the optimum.

## 4. Consequence

No lever produced a family below 3,333 T/pass, so (per the task condition) **no official
`dfthcsos.verify` was run**. The v17 base stays the loader state of the art:
3,333 T/pass (`T_total = 6,500 + 6,666 = 13,166`), cost ≈ λ_eff × 13,166 × 405.

Residual honest statement of headroom: the only quantity that bounds the family from below
is the ANF mass at the achieved rate (≈147 monomials/Toffoli). The three classical escapes
(rank bound, dead rows, free symmetries) are now measured and closed, which leaves only a
different *gate family* (higher monomials per Toffoli) — see the earlier audit's
`87–90`-per-Toffoli saturation analysis.
