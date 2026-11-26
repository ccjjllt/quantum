# `20261126_dqi_motif_frontier` — Turn 11: motif/rewrite-set frontier

**Verdict: the best verified DQI rewrite set is `6faebf1c` (Arsen Zakaryan), not
`b183c793`, `6f78ecdd` or `4b572141`. It lowers both the default-salt cost and the 4-salt
mean, but only marginally: default **305.032540e9** (0/0) vs 4b572141 **305.041647e9**,
and 4-salt mean **306.083228e9** vs **306.309219e9** (−0.074 %, GM +0.025 %). `b183c793`
verified at **306.380315e9** (worse than baseline); `6f78ecdd` is worse still on the salt
campaign. No motif rewrite set is a #1-scale lever; NO-GO for a large DQI gain.**

## Pulled / studied
- `toshiaki517/qcc-dqi-motif-scan` — qccscope report on `6f78ecdd`: A3 8 dead writes
  (exact, 8 T), A7+0 31 repeated products (sampled, 31 T); A1/A2/A4/A6 = 0. Total
  ~39 T = 0.012 %, negligible.
- `toshiaki517/qcc-dqi-frontier-row-measure` — `dbb2ada3` (6f78ecdd bytes) on sweep-0..3:
  mean 306.432e9, 1 failure every draw.
- `toshiaki517/qcc-dqi-salt-failure-campaign` — official 4-salt table for six candidates
  (see below), best `6faebf1c`.
- `muhakabartay/vqcc-salt-lottery-unit-prices-width-maps` — 11-salt table for
  `6f78ecdd` (mean 1.45 fails) and `b183c793` (mean 0.64 fails); recommends b183c793 over
  6f78ecdd, but does not include 6faebf1c/bb9223cf.
- `ghazarosbarseghyan91/vqcc-dennis-fused-dqi-25735-clean-pick` — ships `6f78ecdd` with
  13,112 T chemistry.

## Salt campaign (official verifier, sweep-0..3, 102,400 shots each)
| candidate | Q | mean cost | fail/draw |
|---|---:|---:|---:|
| **6faebf1c** (Arsen) | 900 | **305.681414e9** | **0.5** |
| **bb9223cf** (Ruijie Zhao666) | 900 | 305.681517e9 | 0.5 |
| 4b572141 (tonylica) | 900 | 306.040715e9 | 0.75 |
| dbb2ada3 = 6f78ecdd bytes | 900 | 306.084318e9 | 0.75 |
| b183c793 (logiclab) | 900 | 306.380580e9 | 1.0 |
| ab262a18 (ThomasG) | 900 | 306.900262e9 | 1.5 |

The muhakabartay 11-salt b183 mean (305.923e9) is not reproduced on the official salt set;
our own b183 run gives 306.380e9 (failures 1,0,2,1).

## Our own 4-salt official verification
`qingyu1232/qcc-dqi-motif-verify-20261126` v1 — b183c793, 4 salts (default +
`vqcc-local-salt-000000..000002`): PASS all, costs 306.4356 / 305.0316 / 307.6223 /
306.4317e9, failures 1/0/2/1, **mean 306.380315e9** (worse than 306.309219e9).

`qingyu1232/qcc-dqi-motif-verify6f-20261126` v1 — **6faebf1c**, same 4 salts:
| salt | cost | mean T | value/phase |
|---|---:|---:|---:|
| default | **305.032540e9** | 316,121.783 | **0 / 0** |
| vqcc-local-salt-000000 | 306.432063e9 | 316,120.357 | 1 / 0 |
| vqcc-local-salt-000001 | 306.431668e9 | 316,119.950 | 1 / 0 |
| vqcc-local-salt-000002 | 306.436643e9 | 316,125.082 | 1 / 0 |
| **4-salt mean** | **306.083228e9** | — | — |

All four PASS; the default salt is 0/0. The 4-salt mean is **−0.0738 %** vs 306.309219e9.
The candidate SHA is `6faebf1cc1f0920ca413b59d484f61d7ef281cde4e4cc135765663842e9d177d`,
Q=900.

## Decision
- `6faebf1c` is the best verified rewrite set on both default and 4-salt mean.
- The gain is **0.003 %** at the default salt and **0.074 %** on the 4-salt mean
  (GM ≈ +0.025 %); it is within the salt lottery and nowhere near the −10.5 % needed for
  the #1 target.
- `b183c793` is not better (306.380e9 on our salts); `6f78ecdd` is worse (1–4 failures on
  the campaign salts).
- The qccscope motif scan finds only ~39 T (0.012 %) of exact/sampled rewrites; no
  rewrite set is a meaningful DQI lever.

**Recommendation:** if the current submission still uses `6f78ecdd`, switch the DQI to
`6faebf1c` (same Q/T, better default-salt reliability); otherwise no DQI change is worth a
submission. NO-GO for a #1-scale DQI gain.

## Verification level
**(c)** for `6faebf1c`: official verifier, 4 salts × 102,400 shots, all PASS; 0/0 at the
default salt, 1 value error at each local salt. **(c)** for `b183c793`: 4 salts, all PASS,
mean 306.380e9. Motif scan is **(a/b)**.

## Files
| file | content |
|---|---|
| `main.py`, `kernel-metadata.json` | b183c793 verifier kernel |
| `main6f.py`, `verify6f/` | 6faebf1c verifier kernel |
| `artifacts/verify_b183.json`, `verify_6faebf1c.json` | exact 4-salt receipts |
| `artifacts/motif/{dqi_salt_camp.json,qccscope_dqi.md,dqi_frontier_row.json}` | campaign/motif evidence |
| `artifacts/logs/` | verifier logs |

One accidental 614 MB `dqi.kmb` from a `kaggle kernels output` fetch was deleted; no DQI
`.kmb` is kept locally. No GPU used.
