# 2026-11-24 invsqrt profile: 37Q `6b592145` width, liveness and cost anatomy

Sources: existing kernels `qingyu1232/qcc-invsqrt-profile-20261124`,
`qcc-invsqrt-widthaudit-20261124`, `qcc-invsqrt-squeeze-20261124` (v2) and
`qcc-invsqrt-squeeze-p1-20261124`. Outputs read from
`.../brain/20b18f35-ad87-4d4a-bbc0-6ee6f346bccb/scratch/outputs/*`
(`summary.json` + logs). Kernel sources are in the same scratch `kernels/*`.
No new simulation was run for this note; every number below is copied from a
kernel log or derived by hand from it.

## 0. Cost anatomy (the number that drives this line)

Official 1-pass verifier on the baseline (`shots_per_x=1`, 3,133,452 shots,
batch 12, **121.2 s**):

```
score 60,927.56295465577  (= 37 x 1646.690890666372)
toffoli_count 1406.3121123285118      max static toffoli-like 1553
t_count (= static T base) 5.499468637145232
rotation_count 33   rotation_eps 1.8880574198146154e-13
worst_error_over_tolerance 0.9994717987127908 at x=252
```

Decomposition of the 1646.6909 mean toffoli-equivalent per shot:

| part | value | share |
|---|---|---|
| mean Toffoli-like (CCX/CCZ/CSWAP) | 1406.312 | 85.4 % |
| T base / 4 | 1.375 | 0.08 % |
| **33 rotations, synthesised** | **239.00** | **14.5 %** |

Rotation part: `eps = pi*margin/2^64/33 = 1.888e-13`, so each rotation costs
`0.56*log2(1/eps)+5.3 = 28.97` T; `33*28.97/4 = 239.0`. The 14.5 % share is
*structural*: it is set by the phase margin (`worst/tol = 0.99947`, i.e. only
0.05 % slack), so it cannot be bought back by any local edit. Do not spend
effort on it. (A 1 % cut of the whole task = 609 score = 16.5 mean toffolis.)

## 1. Peak width and where it occurs

Static liveness (wire live from first touch after its last `HMR`/reset to its
last touch before the next one), raw and after the value-based X-pair/HMR
cleanup:

* declared qubits **37**, true peak **37** in both; peak width is reached for
  **15,575 / 60,766 ops (25.6 %)** raw, 14,924 after cleanup.
* **347-348 peak runs**, first at op **341**, last at op **60,764** — the peak
  is *not* one register at one place, it is spread over ~76 % of the tape.
* width histogram raw: 37:15,575, 36:13,291, 35:9,764, 34:9,753, 33:2,989,
  32:2,660, 31:2,597, 30:2,023, 29:1,049, 28:543, 27:377, 26:77.
  So the machine runs at 36-37Q for **half** the tape.
* largest single peak run: ops **57,119-60,764** (3,646 ops, only 44 static
  toffolis), wires 22-36 all stay live from ~44k-57k to the end (final
  cleanup/phase tail).
* the 22-qubit `x` register is live for the whole circuit (`intervals` show
  x-wires split only by X-basis measurement, e.g. q0 `[0,13833],[13854,...]`).
  Scratch budget at peak = 37-22 = **15**, and all 15 scratch wires are busy
  at every peak op.
* `peak_spans`/`high_spans_ge36` concentrate in 7,279-10,887, 11,809-13,364
  and the long tail 13,436-36,000+, plus the 57k-60.7k cleanup.

### 1b. Value-based liveness (sharper model, from `20261124_q37_opt`)

The interval model above over-counts: a wire is "live" there even when its value
is already dead and only re-written later. The parallel line
`experiments/invsqrt/20261124_q37_opt` re-ran liveness with a *value* model
(`value != 0 and next access is a read`) and got a much sharper picture:

* true peak 37 in only **190 ops / 11 runs**, at file lines **40,404-42,682** and
  **51,433-51,980**; width >=36 in 504 ops, >=35 in 842, >=34 in 2,097;
* those 190 ops contain **0 Toffolis**: all 11 runs are the same template,
  `X ...; PUSH_CONDITION if b; CZ q_i q (16-17 partners); POP_CONDITION`
  followed by a CCX that recomputes the same wire — i.e. the phase-correction
  cascade of measurement-based uncomputation;
* at all 190 peak ops the 37 live values are pairwise distinct, non-zero and
  **affine-independent** (no `a^b=c`), and all 22 x wires are live and must be
  restored.

So both models agree the 37 is real, but the honest statement is: **37Q is
needed only inside 11 short HMR phase-repayment cascades**, not over 25% of the
tape. The interval histogram is still the right number for the static
`reaction_depth`/op-rank view and for the squeeze tool's search.

## 2. Liveness / interval-colouring result (can dead wires be re-labelled?)

No. Independent checks from the widthaudit + squeeze kernels:

* value-based X-pair cleanup removes 69 X pairs; re-labelling after it needs
  **38 labels for a 37-wide circuit** (`base_rel_stats: num_qubits 38, peak
  37`, `base_relabel: wires before 37, peak busy 37, labels after 38`).
  i.e. interval colouring gains nothing: the live set is already almost
  independent. The earlier tool also reports
  `affine rank at 597 sampled peak ops: min 24 mean 33.79 max 37`.
* links (affine-equivalent product pairs) whose interval keeps >=1 zero wire
  throughout: **0 of 583** sampled links.
* `base_asap` (moving 386 HMRs earlier) changes the width histogram only
  marginally (37:15,575 -> 15,288) and, importantly, **fails the twin
  state/phase check on seeds 1 and 3** (`CHECK FAIL`), so that transform is
  not even trustworthy as an equivalence-preserving rewrite.

## 3. Is 36Q feasible, and at what cost?

No, not within the ~45 Toffoli-eq budget. `-1Q` at Q=37 is worth
`60,927.56/37 = 1,646.7` score = 2.70 % of the task, i.e. **+44.5
toffoli-equivalent of overhead is break-even** (as the brief states).

`squeeze` (exact idle-stretch drops + exact rebuild) on the baseline:

```
relief ops (peak-width ops) 14,924
candidate idle stretches covering relief ops 11,287
  with an exact (affine, 0-CCX) rebuild:   **53**   (255 s)
chosen drops 13, all +0 Toffolis; relief ops left uncovered 14,757
=> NO CHILD: the target width needs drops with nonlinear rebuilds
```

and with one CCX allowed (`SQ_P1=1`, `SQ_MAXCCX=44`):

```
of them with an exact rebuild: 240 (affine 63, one CCX 177) (1,120 s)
then TIMEOUT before choosing drops (1,500 s cap)
```

Pricing this correctly: the peak *is* real but it is concentrated in 11 short
HMR-cascade runs (190 ops, see §1b). Eleven drops would be enough in
principle, but the squeeze tool's free rebuilds are not at those sites, and the
`q37_opt` value census proves no free rebuild can exist there: at the 190 peak
ops the 37 values are pairwise distinct and affine-independent, so a dropped
wire can only be restored by replaying the nonlinear AND chain that produced it
(its inputs are already dead / not in the GF(2) span of the live values). That
is a recompute of tens of CCX per wire, against a total 44.5 budget, and the
tool's whole-tape numbers confirm it: 53 zero-CCX rebuild sites cover 167 of
14,924 interval-peak ops (1.1 %), 240 one-CCX sites would cover <=5 %.
Conclusion: 36Q is not reachable by tape edits at any acceptable price; it
needs a register-level generator redesign (mantissa split / different
lifetime algorithm). Do not fund squeeze-style tape work again.

## 4. Toffoli / T split by section

Static toffoli-like per 3,000-op bucket (from `profile/summary.json`
`buckets`), with the Z_POW distribution overlaid:

| ops | toffoli-like | of which CCX | HMR | Z_POW | w-range |
|---|---|---|---|---|---|
| 0-3k | 148 | 134 (+14 CSWAP) | 108 | 2 | 22-37 |
| 3k-6k | 163 | 163 | 142 | 0 | 30-35 |
| 6k-9k | 189 | 189 | 163 | 0 | 32-37 |
| 9k-12k | 115 | 115 | 98 | 1 | 35-37 |
| 12k-15k | 60 | 59 (+1 CCZ) | 25 | **17** | 35-37 |
| 15k-18k | 33 | 33 | 19 | **17** | 35-37 |
| 18k-21k | 47 | 44 (+3 CCZ) | 17 | 0 | 34-37 |
| 21k-24k | 86 | 86 | 80 | 1 | 34-37 |
| 24k-27k | 89 | 89 | 86 | 0 | 35-37 |
| 27k-30k | 64 | 64 | 60 | 0 | 35-37 |
| 30k-33k | 19 | 18 (+1 CCZ) | 14 | **5** | 35-37 |
| 33k-36k | 53 | 51 (+2 CCZ) | 96 | **12** | 33-37 |
| 36k-39k | 75 | 75 | 69 | 0 | 29-37 |
| 39k-42k | 64 | 64 | 57 | 0 | 29-37 |
| 42k-45k | 51 | 51 | 41 | 0 | 28-37 |
| 45k-48k | 9 | 5 (+4 CCZ) | 7 | 0 | 34-37 |
| 48k-51k | 77 | 68 (+9 CCZ) | 62 | 0 | 31-37 |
| 51k-54k | 67 | 65 (+2 CCZ) | 65 | 0 | 26-37 |
| 54k-57k | 98 | 90 (+8 CCZ) | 52 | 0 | 26-37 |
| 57k-60k | 37 | 7 (+2 CCZ, 28 CSWAP) | 5 | 0 | **37** |
| 60k-60.8k | 9 | 0 (+9 CCZ) | 12 | 0 | **37** |

i.e. **arithmetic** (CCX/CCZ/CSWAP) is spread uniformly over the whole tape
(1,292 unconditional + 261 conditional-in-PUSH), while the **non-Clifford
Z_POW rotations live only in ops 13,696-35,314** (33 rotations + 10 T-class;
17+17+5+12 = 51 of the 55 Z_POW static entries in 12k-36k). The final 4k ops
(57k-60.8k) are pure cleanup: 28 CSWAP + 10 CCZ + 12 HMR and no arithmetic
CCX.

## 5. What `squeeze` tested and found (including the tonylica generator)

`qcc-invsqrt-squeeze` v1/v2 and `-p1` tested:

1. `invsqrt_pp_squeeze.py` 37->36 on the baseline (result: NO CHILD, see §3).
2. The same on the **tonylica 39Q v90-lineage circuit** (public generator
   `tonylica/quantum-ai-32-85306-task-generators`, release sha `68eb8c13`,
   24,387 instructions, 39Q, 1,452 toffoli-like, `texp 1364.5`,
   `39 x 1364.5 = 53,215.5`): squeeze 39->38 found 240 one-CCX rebuilds and
   timed out; v1's "chosen drops 19" run is invalid because the same kernel's
   `base_asap` produced a *state mismatch*, and the pure `SQ_P1` v2 run ended
   with `TIMEOUT` before any coverage number.
3. **Pricing of the tonylica circuit (why it is not a win):** `53,215.5` is
   only the `texp` part; its `angles.json` has 35 `z_pow_exponents` of which
   one is Clifford (0.5) and one T-class (0.25) => **33 rotation-class
   rotations, same as baseline**. Adding the structural 239.0 rotation
   equivalent: `39 x (1364.5 + 239.0 + 0.25) ~ 62,546` > 60,927. So at 39Q it
   is ~2.7 % worse; it would need a successful 39->38 squeeze just to tie,
   and that squeeze is the same unaffordable drop/rebuild problem with a
   *39-wide* peak. Independent confirmation: the public release advertises
   GM 32.85306, below our 33.17 baseline.
4. `SQ_EARLY`/`SQ_MAXCCX` knobs and HMR-ASAP on the baseline produced either
   no gain or a failed equivalence check (`base_asap CHECK FAIL`).

## 6. Practical facts for the next experiment

* Official 1-pass verifier (`shots_per_x=1`, batch_size=12) = **121 s**; the
  full benchmark (`shots_per_x=64`, 200,540,928 shots) should be ~64x that
  (~2.2 h at batch 12), i.e. one Kaggle CPU script kernel can do a full
  2-salt verification (~4.4 h) in one push.
* Every **-1** mean Toffoli-like = **-37 score** = -0.0607 % cost =
  +0.020 % GM. A -0.3 % cost cut needs ~5 deleted toffolis.
* Width is the only large lever (-1Q = -2.7 % / +0.9 % GM) and is closed at
  the tape level; rotations (14.5 % of cost) are structurally fixed.

## Verification level of this note

(a) static/count analysis of already-executed kernels; the only official
verifier data quoted is the earlier agent's 1-pass PASS on the untouched
baseline. No new candidate, no (c) claim.
