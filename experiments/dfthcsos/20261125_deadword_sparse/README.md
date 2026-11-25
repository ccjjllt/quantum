# 20261125_deadword_sparse — Turn 3: dead-word amplification vs the 20 mHa gates

**Status: closed on the big prize, one exact deliverable.** Pruning tiny-amplitude Givens
subtree words does create thousands of exact dead words (up to 10,654), but the e2 gate
fails at the *smallest* threshold tried: **τ=0.003 (5,311 words pruned) already costs
e2 = 48.3 mHa** (gate 20), and it degrades monotonically to 579.7 mHa at τ=0.025. The only
zero-error lever — the exact `(rho,b)` row permutation — is implemented, verified bit-for-bit
and delivered (`submission_packed_base.npz`, `dead_mask_base.npy`).

Kernels (both `qingyu1232`, CPU, private, internet off):
`qingyu1232/qcc-chem-deadword-sparse-20261125` v1 **COMPLETE** 1,477 s;
`qingyu1232/qcc-chem-deadword-bisect-20261125` v1 (achievable-count bisection + v2 packing).

## 1. What the v17 table actually contains (local, exact)

| quantity | measured | brief's figure |
|---|---|---|
| exact zeros of the decoded `V` (1219×76) | **4,607** (4.97%), 4,504 in the two-body block | 9,625 (10.4%) |
| `\|V\| < 0.01` / `< 0.02` | 53,415 (57.7%) / 66,382 (71.7%) | identical |
| **exact dead words** (`amp = hypot(v_p,v_c) == 0`) | **998** (992 two-body) | v18 uses 2,400 |
| `amp < 0.01` / `< 0.03` | **18,559 / 41,629** | identical |

The amplitude statistics match the brief exactly; the exact-zero counts do not. Our count is
the literal `amp == 0` of `reconstruct_u_vectors` on the shipped `angle_words` +
`tree_edges`; v18's 2,400 presumably counts a wider criterion (its loaders see each word
twice, load and unload — ×2 would give ≈2,000).

## 2. Stage A — tree choice (local, level a): small, and unshippable

`amp == 0` at an edge ⟺ the final vector is exactly zero on the group of orbitals merged at
that edge, so maximising dead words is a hierarchical merging problem on the zero-sets
(1143-bit row masks; merge = one AND, gain = one popcount).

| tree | dead words |
|---|---|
| shipped `tree_edges` | 998 |
| greedy co-zero merge tree (75 merges, valid parent-before-child) | **1,234** (+24%) |
| hard ceiling `Σ_rows (z_row − 1)+` | 3,504 |

So a good tree buys at most +24% (ceiling 3.5×), and *any* tree change re-encodes the 75
angles per row, i.e. it needs the 7-bit re-quantisation that Turn 2 measured at 35–53 mHa.
Not shippable; no kernel time spent on it beyond the greedy number.

## 3. Stage B — the big prize (Kaggle, exact official `evaluate_dfthc_angle_words`)

Two-body rows only; the pruned words are set to 0; `e2_raw` is the exact packed-pair
`‖AᵀA−T_w‖`, `e2_wrefit` after an exact quartic L-BFGS refit of `w` (53,700 params).

| τ | pruned | **dead words** | e2 raw | e2 + w refit | e1 (one-body frozen) | e1 (one-body refreshed) |
|---|---|---|---|---|---|---|
| 0.003 | 5,311 | 1,357 | 49.73 | **48.27** | 216.47 | 13.68 |
| 0.005 | 9,056 | 1,654 | 112.66 | **106.06** | 861.50 | 14.54 |
| 0.008 | 14,870 | 2,508 | 223.33 | **197.03** | 1616.44 | 16.84 |
| 0.012 | 21,642 | 4,168 | 366.02 | **302.10** | 2469.02 | 21.69 |
| 0.018 | 29,672 | 7,134 | 565.59 | **443.46** | 3041.32 | 25.46 |
| 0.025 | 36,927 | 10,654 | 778.46 | **579.67** | 4325.56 | 31.71 |

(all e values in mHa; base = 19.9999980 / 19.9999985, λ_eff 46.917981628, 992 dead)

Three things to record:

1. **The damage is systematic, not random.** The local first-order bound
   `‖Δ(AᵀA)‖_F` predicted only **0.58 mHa** at τ=0.003; the measured change is **+28.3 mHa**
   (≈50× larger). All tiny amplitudes are pruned in the same direction, so their effects on
   `X_rc` add coherently instead of cancelling — the opposite of what a
   sum-of-many-small-random-changes estimate would give. This is the same failure mode as
   Turn 2's bit-0 clearing, from the other end of the amplitude distribution.
2. **Freezing the one-body rows does not guarantee e1.** The brief's premise fails as soon as
   `X` moves: e1 goes 20.0 → 216 (τ=0.003) → 4,326 (τ=0.025) with the shipped one-body
   words, because `error_1` sees `h1' = … − Σ W X`. A refreshed one-body block
   (`onebody.refresh`) restores e1 = 13.7–16.8 mHa at τ ≤ 0.008, so e1 is *not* the binding
   constraint — e2 is, by 2.4× at the very first threshold.
3. **Nothing passes**: every τ gives e2 ≥ 48 mHa and λ_eff 48.9–117. No candidate, so the
   "≥5,000 dead words" follow-up condition is not met and no higher-dead-word iteration was
   pushed (the bisection in `k2` pins the achievable count at the gate).

### 3b. How many dead words can the gate actually buy? (bisection, `k2`)

Pruning the n smallest-amplitude two-body words (the exact zeros come first, so n ≤ 992 is a
no-op — V is unchanged and e2 stays 20.0000):

| n pruned | dead words | e2 (official) | e1 (refreshed) | λ_eff | pass |
|---|---|---|---|---|---|
| 50 … 800 | 992 | 20.0000 | 12.5835 | 46.93810 | yes (V unchanged) |
| 1,600 | **1,018** | **20.0000** | 12.7111 | 46.93811 | **yes** |
| 3,200 | 1,297 | 24.1315 | 12.5528 | 46.93368 | no |
| 5,311 | 1,357 | 49.7290 | 13.2585 | 47.27839 | no |

**The gate buys ≈1,020 dead words, not 5,000-25,000**: at 1,018 dead words e2 is exactly at
20 mHa, and the next 280 dead words cost +4.1 mHa. So the brief's 5,000-25,000 target is
~5× out of reach, and the follow-up condition is not met. (The 1,018-word table is saved as
`submission_dead1018.npz`; its λ_eff is 0.043 % above the shipped 46.917982 only because the
offset solver was run from `-p.sum_w` here instead of the shipped split — X is unchanged, so
the shipped weights apply.)

## 4. Stage C — exact `(rho,b)` permutation packing (delivered)

`X = Σ_rho Σ_c (Σ_b w_b u_b u_bᵀ)` and `Λ_h2 = 0.25 Σ_{rho,c}(Σ_b|w| + |H2_I|)²` are sums
over `b`, so permuting `b` inside a rho (and relabelling rho) is an exact isometry; the
offsets `H2_I` and `W_upper` are per `(rho,c)` and do not move.

Hill-climbed the permutation on `Σ_{column,bank-cell} n²` (n = dead words of that column in
that 16-address bank cell), which is exactly the freedom v18 consumes ("four free bits in one
bank"):

| | Σ n² | cells with n ≥ 8 | max cell | official metrics |
|---|---|---|---|---|
| identity order | 1,664 | 0 | 6 | — |
| packed (k1, Σn²) | 3,560 | 25 | 15 | **max\|Δ\| = 5.9e-17**, λ_eff 46.917981628218 identical |
| packed (k2, Σn⁴) | 448,802 | 24 (1 cell **full**) | 16 | **max\|Δ\| = 6.9e-18**, λ_eff identical |

Verified with the official `evaluate_words`: e1, e2, Λ, E_gap and λ_eff all agree to
6e-17 (λ_eff to 12 decimals). Deliverables for the loader worker:
`submission_packed_base.npz` (U/W/H2_I/angle_words/tree_edges + `perm`) and
`dead_mask_base.npy` (1219×75 bool, 998 dead).

## 5. Verification level

(b): exact official `evaluate_words` metrics on assembled factorizations, no circuits, so no
official verifier run and no level (c). The packed submission is the *shipped v17 table* with
the rows relabelled, so its metrics are provably unchanged (and were re-measured).

## 6. Recommendation

* **Close dead-word amplification by pruning.** The e2 cost is 2.4× the whole gate at the
  first threshold that buys any dead words, it grows monotonically, and the mechanism is a
  coherent (not cancelling) shift of `X`. Combined with Turn 2 (bit-0 clearing) and
  `20261124_shape_fit3/fit4` (no improving on-grid batch), every attempt to move the 7-bit
  table off the shipped point now costs ≥1 order of magnitude more than the 1e-7 mHa of slack
  the two gates leave.
* The exploitable dead-word pool is **998 (992 two-body)** as measured; a perfect tree could
  reach 3,504 but cannot be re-encoded at 7 bits. Hand `dead_mask_base.npy` +
  `submission_packed_base.npz` to `qcc-gpu-tensor`: the packing doubles the number of
  bank-cells that are ≥50% dead (0 → 25) at zero accuracy cost, which is the same lever v18
  used for −18 T/pass.
* Any further chem T must come from the loader plan itself, not from the word table.

## 7. Files

`analyze_dead.py` (amplitudes / dead mask / local Δe2 bound), `tree_search.py` (Stage A greedy
+ ceiling), `pack_dead.py`, `pack_search.py` (Stage C packer), `k1/`, `k2/` (kernel sources +
metadata), `kaggle/summary_*.json`, `submission_packed_base.npz`, `dead_mask_base.npy`.
Big intermediates (`words_tau*.npz`) are git-ignored.
