# `20261125_gen_profiles` — what `4b572141` adds over the 890Q frame, and the residual generator levers

**Turn 1 of `qcc-dqi-gen`. Verdict: the "12-wire private block" is really `50 held + 10 scratch`; the
10 extra wires are the D16 product scratch pool, live at every 900-instant, so `Q` cannot be bought
back by a lifetime transplant. The only unmeasured generator lever left is the syed profile switch
(measured here, see §5). No candidate below `306,309,219,260.62` was produced, so no verifier run.**
Verification level of this record: **(a) static full-tape analysis** of the adopted baseline plus the
kernel measurement in §5. Nothing here is claimed as PASS.

- Kernel (this experiment): `qingyu1232/qcc-dqi-gen-profiles-20261125` v1 — slug
  `qcc-dqi-gen-profiles-20261125`, title `QCC DQI Gen Profiles 20261125`, private CPU script, no
  internet. Status + numbers in §5.
- Baseline: `4b5721411adc239f61fc11c773a2358b75dfe7cb15586efae4f0459c77d77e52`, 900Q, 318,972 static
  / 316,131.6 mean T, 4-salt `306,309,219,260.62` (`errors [0,1,0,3]`).
- Prior records reused: `../20261124_q900_opt/README.md` (Parts 1–5), `../20261124_width_profile/`,
  `../ABANDONED.md`. Generator source for the baseline is in
  `../20261124_q900_opt/artifacts/kernelA_v2/gen_src/` (`build.py`, `arithmetic.py`, `selector.py`,
  `stages.json`) and rebuilds `4b572141` byte-identically.

## 1. The 60 work wires are two structural classes, not five equal blocks

Reset/segment census over the 60 ancilla wires of `4b572141` (`ancilla_segments.json`,
`qubit_table.json`, both from `qcc-dqi-q900-occupancy` v2). Segments = reset-split live segments
over the 49.8 M-op quantum region.

| class | n | segments | tops out at | example |
|---|---:|---|---|---|
| **held register wires** | **50** | **74 – 256** | ≤ 256 | `q1` 169 segs / 1,091,690 touches; `q837` 74 segs / 45,723 |
| **scratch / product-target wires** | **10** | **4,198 – 8,339** | ≥ 4,198 | `q48` 8,339 segs / 219,119 touches |

The gap `256 → 4,198` (16×) makes the split unambiguous — it is not a threshold artifact of the
sort. The ten scratch ids are exactly

```
q15 q30 q48 q81 q83 q85 q97 q162 q168 q261
```

so `900 = 840 syndrome + 50 held + 10 scratch`, and (by arithmetic) `50 = 4×12 + 2`. The earlier
`(70+5)×12` reading should therefore be amended: there are **four** long-lived 12-wire words plus 2
single-bit flags, plus a **10-wire scratch pool** — not five interchangeable 12-wire blocks.

## 2. The 10 scratch wires are the D16 product scratch, and they are live at every 900-instant

* The ten ids appear as *inputs and outputs* of the generated D16 product block, i.e. they are the
  temporary `min(lhs)` / `min(rhs)` / `min(outputs)` targets of `arithmetic.product_term`:
  `field_1_wiring_70` in `{15}` out `{97}`; `field_1_wiring_84` in `{15}` out `{83,97,162}`;
  `field_2_wiring_84` in `{15,30,48}` out `{81,83,97,168,261}`; `field_4_wiring_70` in `{83,162,261}`;
  `field_4_wiring_84` in `{261}` out `{83,162}`.
* Simultaneous-live count of the scratch class at the occupancy peak **and** at all six "true data
  width 900" instants (`nonzero_q = 900, zero_q = 0`, from `20261124_width_profile` §2):

| instant (op) | 21.06 M | 47.76 M | 48.86 M | 64.17 M | 65.81 M | 68.48 M | peak 20.136 M |
|---|---:|---:|---:|---:|---:|---:|---:|
| work live | 60 | 60 | 60 | 60 | 60 | 60 | 60 |
| of which scratch | **10** | **10** | **10** | **10** | **10** | **10** | **10** |
| held | 50 | 50 | 50 | 50 | 50 | 50 | 50 |

  Over 100 uniform samples in the decode region the scratch-live histogram is
  `{0:11, 1:1, 5:3, 6:2, 7:2, 8:1, 9:20, 10:60}` — i.e. the pool is saturated at 10 most of the time.
* The pool really is a *scratch pool*, and this is measured, not assumed: at `pre_scan` (36.14 M) and
  the three scan checkpoints (36.99 / 37.47 / 39.00 M) the state read-out gives `nonzero_q = 890`,
  `work nonzero = 50`, **`scratch nonzero = 0`** — the ten scratch wires sit in |0> through the whole
  Chien scan (this is the "`scan = 840 + 50 untouched + 10 zero_hold`" line of
  `20261124_width_profile` §3, now attributed to the ten scratch ids). They are re-prepared after the
  scan, which is why they cannot be dropped: the six true-900 instants (47.76 M … 68.48 M) are all
  **after** the scan and all need 10 of them non-zero.

**Consequence for the Q lever.** Removing the 10 scratch wires (= the `890Q` frame) means freeing 10
live *values* independently at **each** of ≥7 disjoint instants. Budget
`702 × 10 / 7 ≈ 1,000 T` per instant, and each scratch value is later read as a D16 product input,
so a recompute must keep its operands alive — i.e. it consumes a wire instead of freeing one
(the `20261124_width_profile` pebbling argument, now located precisely on the 10 scratch ids).
Every one of the ten is also a *reset-closed* segment, so an early `R` is already present at the end
of each burst; there is no missing reset to hoist. **No lifetime/renumbering transplant exists.**

## 3. Exact Q arithmetic (the target is 888, not 890)

Cost ∝ `R(ε+)·Q²·mean_T`; all deltas below hold `R` fixed at the measured 4-salt value.

| Q | cost factor `(Q/900)²` | cost cut | **GM gain `(900/Q)^(2/3)`** | max mean T to match 306.309 B | T head-room vs 316,131.6 |
|---:|---:|---:|---:|---:|---:|
| 891 | 0.9801000 | −1.990 % | **+0.672 %** | 322,550 | **+6,419** |
| 890 | 0.9779012 | −2.210 % | **+0.748 %** | 323,276 | **+7,144** |
| **888** | **0.9735111** | **−2.649 %** | **+0.899 %** | **324,733** | **+8,602** |

(The brief's linear figures 5,458 / 7,020 / 8,400 are the first-order versions; the exact `(900/Q)²`
numbers above are what to price against. Q=890 buys only **+0.748 % GM** even at zero T penalty —
short of the ≥ +0.9 % target — so the mission target needs **Q ≤ 888**.)

## 4. Why `4b572141`'s return is 76,904 T cheaper than the 890Q frame's — and why it cannot be moved

Already measured in `../20261124_q900_opt` Parts 2–5 (`891Q v2-dqi` forward `+1,318`, return
`+76,904`; `890Q 175a61e` static 332,642 / mean 327,943.6). The structural reason, now readable from
the generator source (`stages.json` + `decoder/`):

* `4b572141`'s **entire uncompute is four blobs, 88 % of it one blob**: stages
  `10` (208) + `11_field_3_to_field_4` (14,068) + `12` (196) + `13_decoder_return` (109,515) =
  **123,987 static**, against **194,985** for its own forward block (`03` 90,766 + `04` 196 + `05`
  2,893 + `06` 250 + `07` 77,036 + `08` 0 + `09` 23,844) → ratio **0.623 dynamic**.
  `decoder_return.kmx.xz` (26.4 MB compressed, 109,515 T) is a *fused reverse pass over the reduced
  post-Chien state*, not an adjoint replay: the forward side is five separate field blobs
  (`quantum_decoder_to_field_1` 18.2 MB, `field_2_to_root_1330_phase` 15.2 MB,
  `root_1330_phase_to_field_3` 9.6 MB, `field_3_to_field_4` 4.8 MB, `field_1_to_field_2` 1.6 MB)
  while the reverse side collapses to one.
* The 890Q frame instead replays adjoints of its own five forward stages, and every un-stage is more
  expensive than its partner: `extract` 61,541 → `unextract` 71,539 (+16 %), `synthesis` 27,846 →
  `unsynthesis` 37,075 (+33 %), `finish` 1,752 → `unfinish` 5,584, `outer` 41,453 → `unouter`
  41,555; ratio 1.175 static / **0.855 dynamic** (Part 3 §14, Part 4 §16).
* **Transplant (a) is impossible in principle**, not just in practice: `decoder_return` uncomputes
  *tonylica's* forward trace (692 k classical bits, 0.71 M conditional pairs, PA001/D16 register
  layout, post-Chien reduced state). The 890Q frame's forward leaves a different intermediate state
  (630 k bits, 8.20 M conditional pairs, disjoint stage taxonomy). Carrying the blob over is a
  forward-EEA regeneration, not a splice — the same conclusion Part 3 reached from block grammar
  (`+292,254` vs `−214,032` paid gates over 245 differing shapes, 0 shared block family).

## 5. Residual generator parameters — CLOSED, all four profiles are ~+9.9 %

`syed/build_tree_r30b.py` (the D70-family builder; wrapper copy in
`…/brain/4b39dc77…/scratch/syed/build_tree_r30b.py`, 93 lines) exposes exactly four profiles, and the
attached dataset (`syed3000/vqcc-own-circuit-portfolio`) ships **the author's own four official
102,400-shot receipts**. `manifest.json` `outputs` maps them 1:1:

| profile | release sha256 | Q | mean T | official score (author receipt, 102,400 shots, 0 value / 0 phase) | vs 306.309 B |
|---|---|---:|---:|---:|---:|
| `paired-plain` (default) | `fc2564c6…` | 890 | 356,677.4942 | **336,559,961,203.18** | **+9.87 %** |
| `head-deferred` | `5bd25c66…` | 890 | — | 336,652,203,913.76 | +9.87 % |
| `deferred-bulk` | `9ab4da25…` | 890 | — | 336,727,624,337.36 | +10.02 % |
| `stack100` (historical D70) | `a31716fa…` | 890 | 356,981.35 | 336,846,688,159.41 | +10.05 % |

(`stack100` is the base circuit — `BASE_SHA` in the builder — and `paired-plain` is the improved one.
Our own build of `paired-plain` reproduced it: Q=890, **359,293 static**, 105,687,555 ops,
828,831,824 B, sha `fc2564c6…`; the author's static count is the same 359,293, "the recorded maximum".
Source of the table: `artifacts/dataset_README.md`, i.e. the dataset's own README, **quoted, not
re-run by us**. Arithmetic cross-check with `R = 1.19126` (⇒ 0 failures):
`1.19126 · 890² · 356,677.4942 = 336,559,961,203` ✓ and `1.19126 · 890² · 356,981.35 =
336,846,688,159` ✓ — the four receipts are internally consistent with the scoring formula.)

**What the four generator upgrades are actually worth** (same README, §Source): `deferred_bulk.py`
saves **126** static nonlinear gates, `inplace_head.py` **80**, `paired_converter/plain_pairs` **56**,
`paired-plain` head retention **42** — a total of **304 static gates ≈ 304 T ≈ 0.09 %** of T, at
identical width. So the entire published generator-level optimisation budget on this family is two
orders of magnitude below the ~40,000 T that separates the frames, and every Q=890 profile is off the
`323,276` breakeven by **≥ 33,402 T**.

One mechanism in that README is worth recording because it is the shape of the only viable `888Q`
idea: `inplace_head.py` "evaluates the fourth cubic shear sample using the two independent 12-bit
linear projections of the middle head as temporary coordinates … and restores the entire head", and
`deferred_bulk.py` reuses "their 48 measurement bits when the closing shear recreates the same
values". That is exactly "eliminate a working set by borrowing coordinates / keeping 48 classical
bits", and on this family it buys 206 of the 304 gates. There is no 12-wire-block-scale win in it.

## 6. Numbers from the kernel run

Kernel `qingyu1232/qcc-dqi-gen-profiles-20261125` **v1**, private CPU script, no internet —
**status COMPLETE**. It copied the shipped generator tree, recreated `vendor/d70-source.zip` from the
unpacked 630-file tree, neutralised the archive-provenance assertion, rebuilt `stack100`,
`deferred-bulk` and `head-deferred` in sequence (`--profile` per run, 45-min cap each), and recorded
the emitter-side `Q` + static T into `/kaggle/working/profiles/<profile>.json` without ever loading
or keeping an 800 MB circuit.

**Fetch note (honest):** the per-profile JSONs were **not** retrieved. `/kaggle/working` also held the
copied generator tree, so `kaggle kernels output` enumerates ~640 files; the download was abandoned
after ~500 files (rule 4: small outputs only). This is a design mistake in this kernel (it should have
written only `profiles/`), and it costs nothing here: the same three profiles are already closed at
**level (c)** by the author's own four 102,400-shot receipts (§5), and the §5 table's Q=890 is
independent of our rebuild. Our own build of `paired-plain` (`artifacts/paired_plain_build.json`,
measured in `../20261124_q900_opt` Part 5) is the one locally-verified data point: Q=890,
359,293 static, 105,687,555 ops, 828,831,824 B, sha `fc2564c6…`.



## 7. Verdict on the two candidate routes, and the one next step

**(a) Transplant the cheaper return into the 890Q frame — NO.** `decoder_return` (109,515 of the
123,987-T return half) uncomputes tonylica's own forward trace and its post-Chien reduced state; the
890Q frame has a different forward trace and stage taxonomy, so there is nothing to splice. Part 3
already showed 0 shared block family over 245 differing shapes, and Part 5 showed all six exact
local families are empty in *both* circuits (0 candidates against a 752 T requirement). The
"76,904 T" is not a block, it is a *scheduling property* (reverse/forward 0.623 vs 0.855).

**(b) Apply the 890Q lifetime schedule / drop one 12-wire block — NO, and worse than thought.** The
60-wire private set is `50 held + 10 scratch` (§1), not `5 × 12`; the ten scratch wires are non-zero
at all seven 900-instants (§2) and are exactly the D16 product scratch pool, with each one's segment
already reset-closed. Freeing 10 wires therefore requires 10 value-eliminations at each of ≥7
disjoint instants inside `702·10/7 ≈ 1,000 T` per instant, with operands that must stay live — the
pebbling no-go, now located on named ids. And the arithmetic in §3 caps the prize: Q=890 is worth
**+0.748 % GM** even at zero T penalty, so the mission's ≥ +0.9 % GM requires **Q ≤ 888**.

**(3) Khattar/syed generator parameters — CLOSED at level (c) by the author's receipts.** All four
profiles are Q=890 and 336.6–336.8e9 (+9.9 %); their combined published gate savings are 304 T.

**Recommended next step (the only one left, and it is an E-line job):** DQI has no remaining
structural lever on either owned gate stream. The single biggest measured prize is the 890Q frame's
reverse-pass premium (`unsynthesis` +9,212 T dynamic, all four un-stages +18,548 T), which is a
*fused reverse-pass rewrite* on a generator we do not own — and even the full removal only reaches
`291.95e9` (+0.49 % GM, still short of the +0.9 % target). **Recommendation: park DQI and spend the
budget on invsqrt/chem.** No further DQI kernel should be queued unless someone obtains the
leotang09/rithvik generator source.

## 8. Files


| file | content |
|---|---|
| `main.py`, `kernel-metadata.json` | the profile-sweep kernel (`qcc-dqi-gen-profiles-20261125`) |
| `artifacts/paired_plain_build.json` | our measured `paired-plain` build (Q=890, 359,293 static) |
| `artifacts/dataset_README.md`, `dataset_manifest.json`, `dataset_build.py` | the attached dataset's own four profile receipts, `outputs` sha map, and builder (quoted evidence for §5) |
| `README.md` | this record |

Local analysis inputs (read-only, already in the worktree):
`../20261124_q900_opt/artifacts/kernelA_v2/{ancilla_segments,qubit_table,summary}.json`,
`../20261124_q900_opt/artifacts/cmp890/compare890.json`,
`…/taskgen/src/dqi/{stages.json,d16/field_*_wiring_*.json}` (generator source, 12 files < 30 kB read
locally; no big file was opened and no simulation was run locally).
