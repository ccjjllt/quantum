# 20261125_gpu_coopt — Wave 4 GPU co-optimisation of the DFTHC angle words & loaders

**Status: infrastructure delivered, headroom decisively measured, no candidate.**
The co-design prize is exactly quantified (**−254 CCX/pass for `bit0`, −1,017 for
`bits 0–1`, −1,451 for `bits 0–2`**, i.e. `T_total` 13,166 → 12,658 / 11,132 / 10,264),
but it is gated by two measured barriers: (i) the loaded words are *defined* by the
circuits (`verify.evaluate_circuits` recovers them), so no word change is shippable
without loader re-synthesis, and (ii) the shipped table sits in a **very sharp local
minimum** of `e1+e2`: clearing one bit plane costs 252–8,319 mHa (gate 20 mHa), and a
6-bit (even-word) refit from that basin does not recover (best 1,467 mHa).

Machine: shared free Colab T4 (`qcc_gpu_z1`), worker `chem_coopt`, 5 bursts, all via
`gpu_z1_exec.sh`, remote dir `/content/qcc_runs/chem_coopt/`. No Kaggle kernel: no
candidate existed, so nothing was verified at level (c) (see §7).

## 1. What v17 actually is

`/content/qcc_data/dfthcsos/submission.npz` keys: `U (9,127,76)`, `W (9,127,46)` (lowercase
`w`), `H2_I (9,46)`, `H1_I`, `Hsym_lower (2926)`, `tree_edges (75,2)`, `angle_words
(1219,75)` (brot = 7, J = 5, 15 batches). Static CCX per circuit **245,240,215,215,215,
240,215,240,209,215,215,240,215,209,205 = 3,333/pass**, Q = 405, `λ_eff =
46.91432538757802`, score `46.91432538757802·13166·405 = 250,157,973.2614`. The words are
**bit-identical to v16 for batches 0–12** (columns 0–64); batches 13–14 (columns 65–74)
were re-targeted: 492 of 91,425 entries differ, all by even amounts (max |Δ| = 124), so the
parity structure — and every bit-plane statistic below — is unchanged (`even frac
0.5098386655728739` in both). All earlier word-level findings transfer.

## 2. GPU float64 differentiable evaluator (deliverable 1) — level (a) PASS

`gpu1.py` ports `scoreinfra/dfthc_math.py` to torch float64 on `cuda`
(`reconstruct_u_vectors` as a 75-step differentiable rotation, `X = Σ_b w_b û_b û_bᵀ`,
`error_1` by the verifier's |overlap| assignment + eigenvalue pairing, `error_2` through
the Gram identity `‖ΣX⊗X−T‖² = ‖G‖² − 2ΣxᵀTx + ‖T‖²`, `Λ`, `E_SOS`, `λ_eff`).

| metric | numpy (official `dfthc_math`) | torch float64 (T4) | rel. diff |
|---|---|---|---|
| error_1 | 0.0199999998799839 | 0.0199999998799841 | 7e-15 |
| error_2 | 0.0199999998794488 | 0.0199999998795397 | 4.5e-12 |
| Lambda | 283.0572281717526 | 283.0572281717525 | 4e-16 |
| E_gap | 3.9148980000209 | 3.9148980000173 | 9e-13 |
| lambda_eff | 46.9143253875780 | 46.9143253875564 | 5e-13 |

One forward+backward ≈ 0.17 s. Verified against the official reference module on the
official FCIDUMP/fixed shifts. (Two bugs were found and fixed while doing this: `error_1`
must compare `h1_prime_qrom` with the *ideal* `h1_prime`, not `H1_THC`, and `E_SOS` uses
the **upper-case** `W = H2_I − Σ_b w`, not `H2_I`.)

## 3. Exact per-(slot,bit) CCX cost of the v17 loaders (new, v17 not v16)

Static census of the 15 downloaded `.kmb` (`census_v17.py`, kickmix on macOS):

| slot \ bit | 0 | 1 | 2 | 3 | 4 | 5 | 6 | Σ |
|---|---|---|---|---|---|---|---|---|
| word_0 | **249** | **744** | **417** | 185 | 94 | 41 | 0 | 1,730 |
| word_1 | 5 | 19 | 17 | 3 | 6 | 1 | 0 | 51 |
| word_2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| word_3 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |
| word_4 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |
| **Σ** | **254** | **763** | **434** | 188 | 100 | 42 | 2 | 1,783 |

(`1,783` direct + `1,550` caches = 3,333; bit 6 is already free, bit 5 ≡ bit 6.) Note how
much worse `bit1` is in v17 than in the v16 set (slot 0: 365 → 744; all slots: 383 → 763):
v17 moved cost into slot 0.

Cumulative saving if the low bit planes were made constant (plan-local deletion; the
per-bit totals are 254 / 763 / 434 / 188 / 100 / 42, so the sums below are 254, 1,017, 1,451):

| change | CCX/pass | T_total | ΔT | chem cost | GM (from 33.21011) |
|---|---|---|---|---|---|
| clear `bit0` | −254 | 12,658 | −3.86% | 240,505,820 | **33.649** |
| clear `bits 0–1` | −1,017 | 11,132 | −15.45% | 211,511,359 | **35.121** |
| clear `bits 0–2` | −1,451 | 10,264 | −22.04% | 195,019,098 | **36.084** |

(assuming `λ_eff` is held; `Q_total` is *not* improvable this way — the angle workspace
82 qubits is absorbed by `max(heuristic_temp=287, 82)`, so `Q = 405` independent of the
loader ancilla count.)

## 4. The "just delete the bit-0 gates" route is closed (new, exact)

Deleting every gate whose target is a `word_j` bit-0 qubit removes exactly 254 CCX/pass,
but bit 0 is also used as a **control** in the shipped plans (7,114 CCX/CX controls on
`word_0` bit 0 alone), so the circuit no longer computes "words with bit0 cleared":
symbolic GF(2) lift of the *v17* patched circuits vs the intended table gives **62,925 /
91,425 mismatched words** (`test_drop_bit0.py`, lifter validated bit-for-bit against
kickmix at baseline, `baseline mismatches = 0`). bits 0–1: 89,993 mismatches. So there is
no free deletion; a rebuilt plan is required.

## 5. Accuracy headroom — the decisive measurement

All from `probeB.py`/`probeD.py` (numpy + torch), full precision, words and weights of v17:

| point | e1 (mHa) | e2 (mHa) | λ_eff |
|---|---|---|---|
| v17 shipped | 20.0000 | 20.0000 | 46.914325 |
| **continuous `U` (2-body) + word 1-body** | 20.0000 | **20.0000** | 46.914325 |
| 7-bit continuous steepest descent + line search, 200 steps | **19.9919** | 20.0015 | 46.90900 |
| clear `bit0`, one-body rows only | 251.8731 | 20.0000 | 46.914325 |
| clear `bit0`, two-body rows only | 4132.18 | 858.31 | 100.959 |
| clear `bit0` everywhere (= 6-bit projection) | 4149.88 | 858.31 | 100.959 |
| clear `bit0` two-body, slot 0 only | 2313.75 | 498.49 | 76.445 |
| clear `bit1` everywhere | 8319.13 | 1686.60 | 161.696 |
| 6-bit STE-QAT, 300 steps, best | 2280.02 | 1466.69 | — (domain lost) |

Three facts:
1. **The 20 mHa is a trained plateau, not a quantisation artifact** — the stored
   continuous `U` gives *exactly* the same 20.0000/20.0000 as the 7-bit words.
2. **It is a hard local floor**: 200 line-searched descent rounds move it by 8e-3 mHa
   (e1 19.9919 / e2 20.0015); the only λ_eff movement found is 46.914325 → 46.90900
   (−0.011%), and it costs e2 = 20.0015 mHa ⇒ **rejected**. This re-confirms
   `20261125_refit_w1/w2` from the other direction (`F = e1+e2` has no descendable
   direction at these words).
3. **Any grid coarsening is catastrophic from this basin**: the table is a sharply tuned
   point, so a one-step (±1/128 in θ) projection costs 252–8,319 mHa and even STE-QAT
   (300 Adam steps at the even grid) stays at 1,467 mHa. There is no local path from the
   7-bit table to a 6-bit one.

`tree_edges` (verifier-visible, zero cost impact — T/Q depend only on N−1 = 75) is also
*not* a free knob: chain, star and 10 random rooted trees all give e1 ≈ 2.6–4.3 × 10^5 mHa
(`probeE.py`). The words are tuned to the exact tree.

## 6. Don't-care addresses (829 free points of the 11-bit cube) — small

The verifier only simulates `a < 1219`, so 829 cube points are free. Greedy minimisation
of the ANF monomial mass over them (flipping `v[a]` toggles exactly the coefficients
`m ⊇ a`; `dontcare.py`) removes only **7.7%** of the mass (538,020 → 496,803), i.e.
≈ −260 CCX/pass at the measured 87.4-monomials/Toffoli rate. Not the large lever one
might hope for; also builder-gated.

## 7. Verification level

- Level (a) for everything above: exact GF(2)/static algebra, plus the torch evaluator
  checked to ≤5e-12 relative against the official `scoreinfra.dfthc_math` on the
  official data.
- Level (b) for the accuracy numbers: they come from `evaluate_dfthc_angle_words`, not
  from a `recover_words_from_circuits` run; but the words are the shipped ones whose
  official metrics are already recorded (`250,157,973.26`).
- **No level (c)**: no candidate circuit family was produced, so no official verifier run
  and no Kaggle kernel. Nothing was submitted.

## 8. Recommendation

The −15.5% (`bits 0–1`) and −22.0% (`bits 0–2`) prizes need **both** a loader builder that
hits ≤ 3,079 / ≤ 2,287 CCX per pass on the new table **and** a word table re-solved from
scratch on the coarse grid. The cheap decisive next experiment is the second half alone:
train a **6-bit-from-scratch** table (85,725 angles, 9·127·46 weights) on the T4 with the
same targets (e1,e2 ≤ 20 mHa, E_gap in domain) and see whether 20 mHa is reachable at all.
The torch evaluator (`gpu1.py`, 0.17 s/step) is exactly the tool; if the from-scratch
6-bit solve reaches < 20 mHa, the builder work becomes worth a turn. Coordinate with
`qcc-gpu-tensor` (they are doing the flip-graph loader synthesis).

## 9. Files

`gpu1.py` (torch evaluator + identity), `probeA.py` (weights-only L-BFGS, stalled),
`probeB.py` (U vs words, projections, Adam), `probeC.py`/`probeD.py` (line-searched
descent + 6-bit STE-QAT, sensitivity breakdown), `probeE.py` (tree probe),
`census_v17.py`+`v17_census.json` (exact per-bit CCX), `test_drop_bit0.py` (gate-deletion
GF(2) test), `anf_mass.py`, `dontcare.py`+`dontcare.json`. `desc_c7.npz`/`desc_q6.npz` (1.1 MB each:
the line-searched 7-bit point and the best 6-bit STE point, `a/w/H2_I/metrics`) and `v17/`
(the 6.6 MB downloaded v17 family) are git-ignored, see `.gitignore`.
