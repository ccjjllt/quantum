# `20261127_mliston_889q_arch` — Turn 15: from-source mliston 889Q profile & width/T knobs

**Verdict: the mliston 889Q circuit is exactly reproduced (Q 889, static 333,684,
mean T 333,238.3, cost 313.736e9, 0/0 at 4,096 official shots) and its stage ledger is
now exact. The whole +17.1k mean-T gap to `4b572141` is the projective finish
(`finish_fwd` 43,632 + `finish_ret` 49,032 = 92,664 T) against 4b's 07-field + 09 + 11
= 70,663 T (+22,001). Every exposed source knob is small: `cap=890` saves ~114 mean T
(394 unretained static) and loses on Q², `first_tail=19` saves 153 T,
`first_tail=15` costs 165 static T, `max_hops=32` is byte-identical. No ≥1k T cut
exists in this builder; the 10k target requires a new finish/terminal construction,
not a knob.**

## 1. Kernel & verification

- `qingyu1232/qcc-dqi-mliston889-profile-20261127` v1/v2/v3, CPU, no GPU, no internet,
  `mliston/vqcc-milestone-generators-32-30740` + competition data.
- v1: cap sweep 889/890/892/896. 890 built; 889/892/896 died in the shared
  `/tmp/conf_build` race (fixed in v2 by per-variant paths).
- v2: base889, tail15, tail19, retain32. All built.
- v3: base889 + tail19 with a `fusion_hook` marker split of the finish block; exact
  stage ledger.
- Verification: **level (b)** — official verifier at 4,096 shots on our tagged
  `dqi.kmb`; base and tail19 both PASS 0 value / 0 phase. The 102,400-shot run was
  not repeated on our tagged build. Independent check: mliston’s kit records the
  official full result 313,736,314,690.17; our base reproduces it to 2.7e-4 e9.

## 2. Reproduction (v3 base889)

| quantity | value |
|---|---:|
| Q (S 840 + work 49) | **889** |
| static / unretained | **333,684 / 333,740** |
| official 4,096-shot mean T | **333,238.30** |
| cost `R·Q²·T` | **313.7365e9** |
| catalogue full official cost | 313.7363e9 |
| value / phase errors | **0 / 0** |
| retention / andmerge / rankmerge | 52 / 4 / 0 T |

The 56 T post-pass saving is all that the `retain/andmerge/rankmerge` chain finds.
`max_hops=32` produces the identical `dqi.kmb`.

## 3. Exact stage ledger (`@stage:` markers in the unretained full.kmb)

The parser checked `sum(stage) = 333,740 = circuit.operation_statistics().num_toffoli_like`.

| stage | T | share | 4b analogue | Δ |
|---|---:|---:|---|---:|
| `key_fwd` (extractor + key prefix) | 90,647 | 27.2 % | 03 90,766 | −119 |
| `finish_fwd` (outer + finish map) | 43,632 | 13.1 % | 07 field 32,751 | +10,881 |
| `scan` (4,026 Chien point tests) | 44,286 | 13.3 % | 07 scan 44,285 | +1 |
| `finish_ret` (inverse finish) | 49,032 | 14.7 % | 09+11 37,912 | +11,120 |
| `key_ret` (inverse extractor/key) | 106,143 | 31.8 % | 13 109,515 | −3,372 |
| `gauge_open`/`gauge_close` | 0 | 0 | — | — |
| **total** | **333,740** | 100 % | 318,972 | +14,768 |

**Where the +17k is.** The extractor and reverse key are slightly *cheaper* than
4b’s 03/13; the scan is identical. The entire excess is the **projective finish**
(92,664 T vs 70,663 T for 4b’s post-scan 07-field + 09 + 11, +22,001 T). That is the
terminal-17/rank62 construction, not the extractor, scan or reverse.

## 4. Source-knob sweep

`R=1.191260465`, 4b cost 305.041647e9, 4b mean T 316,131.6 at Q900.

| variant | Q | static | mean T | cost | GM vs 4b | note |
|---|---:|---:|---:|---:|---:|---|
| **base889** | 889 | 333,684 | 333,238.30 | 313.736e9 | −0.932 % | reference |
| **tail19** | 889 | 333,519 | 333,084.95 | 313.592e9 | −0.917 % | best knob, −153 T |
| cap890 | 890 | 333,268 | 333,124.74 | 314.336e9 | −0.995 % | −114 mean T but Q² +0.225 % |
| tail15 | 889 | 333,849 | — | — | — | +165 static T |
| retain32 | 889 | 333,684 | — | — | — | identical kmb |

Break-even at Q=889 is mean T **324,003** (−9,235 T); at Q=890 **323,275** (−9,850 T).
The #1 cost 273.15e9 needs mean T **290,129** at Q889 (−43,109 T, −12.94 %), or
Q852 at T 315,875 (a 48-work-qubit cut plus a T cut).

**Width is not a T lever here.** The three `num_allocated+24 > cap` decisions cost
only ~114 mean T (394 unretained static) in total; relaxing them to Q890 buys that
and costs ~750 T of Q². The Turn-14 hope that the narrow path is a 10k T reservoir
is false for this builder. The atlas H075/H076/H084 already refute Q888/Q889
scratch reclamation.

**The other named sources do not supply 10k either.**
- d80 unnormalized pivots / virtual borders: measured 96 + 168 + 308 = 572 T on a
  Q890/359.8k base that is itself 26.6k worse than mliston; not a drop-in and <1k.
- H066 double-node: SomeJoint homogeneous-node family (4b’s chain census is
  27/22/10/114, not 182+99); H171’s own double-node is 374,780 static at Q890
  (316.2e9, +3.66 %), already worse than mliston.
- hw31 `rank64`: a 15-term GF(64) subfield product for a tower inverse, not the
  12-bit/24-bit finish ABI; no measured 12-bit integration.
- `return_peel` / `finish_fusion` / `emit_pairwalk` / `chain_hook` are already in
  the mliston lineage (the final build is the terminal-17 split finish); no unused
  10k pass.

## 5. What would actually move the needle

The only 10k-scale object is the finish block. Replacing the projective
terminal-17/rank62 finish (92.7k) by a 4b-style field/Forney finish (70.7k) would
give ~311.7k static / ~311.3k mean at Q889 = **~293e9** (−3.9 % vs 305.04e9,
≈ +1.3 % GM), but this is a cross-family interface port (Syed-v12 projective words
vs tonylica field words), not a source knob. A cheaper 36-locator/35-numerator
projective terminal of the same family is the alternative. Neither was built here;
both are multi-turn.

## 6. Files / commits

- `main.py`, `kernel-metadata.json`: reproducible driver (per-variant `/tmp` paths,
  stage tags, cap/tail/max_hops patches).
- `artifacts/results.json`: distilled stage/cost table.
- `artifacts/kernel/v2/summary.json`, `artifacts/kernel/v3/summary.json`: raw
  kernel summaries (small).
- No `dqi.kmb`/`.kmx` was downloaded; the kernel kept all large files remote.
