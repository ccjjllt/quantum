# `20261126_dqi_h066_probe` — Turn 9: H066 / H195 feasibility on 4b572141

**Verdict: NO-GO for a one-turn prototype. H066's `281 = 182 + 99` chain split is a
property of the SomeJoint homogeneous-node decoder, not of tonylica's BM/EEA
`4b572141`: the native 42-block chain census gives **27 / 22 / 10 / 114** runs for
stages 03 / 07 / 09 / 13, not 182 + 99. The atlas also records its own double-node
generator (H171) at **374,780 static at Q=890**, 3.66 % above the public best — the
−28k..−46k claim was not reached. H195 (last two words at x=0/∞, 12-bit instead of 24-bit)
is model-stage only: the 24-bit `dim24` blocks are present (122 in 03, 124 in 13), but the
continued-fraction word order / value model is not in the native tape, so a blind 99→42
block edit is algebraically invalid. No prototype, no candidate < 316,000, no verifier.**

## Source facts (from `/tmp/qcc-scout/t4/.../the-atlas-of-dead-ends-141-hypotheses-we-tested`)

| id | status | claim |
|---|---|---|
| **H066** | open · model | "Gate passed on paper: the frontier 281 = 182 + 99 is two one-way chains with no return chain (0 mismatches / 28,925 chains); gain revised to −28k..−46k mean T; **not built**." Lesson: the saving is the missing return trip of the scale chain, not per-step measurement. |
| **H171** | open · official | "Own dqi generator with a double-node step: passes verification at Q 890 with **static 374,780**; the ≤369,570 claim is not reached; official cost 0.46 % below stock v12 and **3.66 % above the public best**." |
| **H195** | open · model | "Last two words are rational places x = 0 and x = infinity; **mechanism decoded at gate level; value model, port and build not done**." Lesson: evaluating a continued fraction at 0/∞ uses 12-bit instead of 24-bit arithmetic. |

The atlas's "frontier" for H066 is the SomeJoint homogeneous-node decoder (the family of
the 900Q/893Q `homogeneous groups` circuits in the manifest), not tonylica's BM/EEA
`4b572141`.

## Chain census of 4b572141 (Kaggle CPU, `qcc-dqi-h066-chain-20261126` v2)

Maximal pure runs; a chain is a maximal run of 42-multiple blocks.

| stage | standalone 42 | standalone 99 (dim24) | **42-chain runs** | 42-eq blocks in chains |
|---|---:|---:|---:|---:|
| 03 `quantum_decoder_to_field_1` | 28 | 122 | **27** | 834 |
| 07 `field_2_to_root_1330_phase` | 9 | 34 | **22** | 205 |
| 09 `root_1330_phase_to_field_3` | 7 | 49 | **10** | 174 |
| 13 `decoder_return` | 161 | 124 | **114** | 977 |

The H066 split `182 + 99` does **not** appear. The 03/07/09/13 run total is 173; the return
stage is 114, not 99. The native grammar is 42-block chains embedded in fused multi-block
runs (03 has one 650-block run, 13 has 69/59/43-block runs), not 281 discrete homogeneous
nodes. H066 is therefore not a property of `4b572141`; porting it would mean replacing the
decoder family, which the H171 result already prices at 374,780 static (worse than
318,972).

## H195 on the native tape

The 24-bit arithmetic exists (`dim24` = 99 CCX, `f198` = 2×99), but the tape carries no
word-order or rational-place labels. The "last two words at x=0/∞" would require:
1. the continued-fraction word index and the 24-bit multiply's operand roles, which the
   fused KMX blocks do not expose;
2. a 12-bit evaluation formula for the leading coefficient, which the atlas says is
   "value model, port and build not done."

Replacing the last two `dim24` blocks per chain with 42-blocks would be a blind 99→42 edit;
the 24-bit and 12-bit operations are not the same function, so it would fail the 1,024-shot
decode. No such candidate was built.

## Gate

No prototype achieved mean T < 316,000 with 0/0 errors. No 102,400-shot verifier was run;
no `dqi.kmb` was saved. Verification level: **(a) source inspection + static chain census**.

## Recommendation

Pivot off H066/H195 **for `4b572141`**: the chain split is a different decoder family, and
the atlas's own double-node generator is 3.66 % worse than the public best. If H066 is
pursued, it must be on the SomeJoint homogeneous-node source (e.g. anazemcev's
`quantum-circuits-thc-joint-norm-881q-dqi`), not tonylica's native blocks; H195 needs the
continued-fraction value model first.

## Files

| file | content |
|---|---|
| `chain_split.py` | 42-chain run census of 03/07/09/13 |
| `artifacts/chain_split.json` | run counts/lengths (03 27, 07 22, 09 10, 13 114) |

No file > 50 MB was opened locally; the census ran on Kaggle CPU.
