# Wave-3 Compact Pareto DQI Candidates (`dqi_wave3_compact0` & `dqi_wave3_compact4`)

## Objective
Produce compact, fast-runtime, large-RAM-margin **900Q** zero-error DQI candidates stacking all verified Wave-1/Wave-2/Wave-3 pure-quantum cuts (Wave-1 `GF(4096)` shared-scalar Fourier `k=7` + Codex `B18` physical splice) with `K_extra = 0` (`1.02 GB`, `167s`/salt) and `K_extra = 4` (`1.40 GB`, `220s`/salt) disjoint full-4024 anchor passes, verified with unmodified official `verify_submission_dqi.py` across 5 independent salts (`512,000` shots each).

## Exact Changes Stacked onto `3fb3bafb`
1. **Wave-1 `GF(4096)` shared-scalar Fourier `k=7` packing** (`-36` static CCX, `-36.00` exact T/shot):
   - Replaces `[97596053, 97641069)` (`714 -> 696` CCX) and `[105070471, 105128533)` (`714 -> 696` CCX); certified on 256 random 900-bit native Kickmix trajectories per site.
2. **Codex `B18` physical window splice** (`-3` static CCX, `-1.00` expected T/shot, `-2` reaction depth `40,915 -> 40,913`):
   - Replaces KMX lines `[115989012, 115993339)` (`130 -> 127` CCX, `5 -> 5` CCZ; decompressed SHA-256 `49b5bf7fa6af4a5414fde806daec576fe7f069137a6afe17746779e397d2c886`).
3. **Optional `K_extra` disjoint full-4024 anchor passes** at KMX line `82,065,720` (74-op in-place comparator, pruned 4023 Batcher OE sort, 5-bit overflow-proof `CNT > BEST4`, zero new bits; all `96,614` scratch bits certified cleared by Konrad cleanup `[82065720..82163467)`):
   - **`dqi_wave3_compact0`**: `K_extra = 0` (`0` inserted classical ops; identical runtime & memory footprint to `3fb3bafb`).
   - **`dqi_wave3_compact4`**: `K_extra = 4` (`anchors = [200, 600, 1000, 1400]`, `44,281,008` inserted classical ops).

## Verification Results (Kaggle CPU `ccjjllt/qcc-dqi-wave3-compact-pareto-20261201` v1)
- **Builder script**: [build_and_verify.py](build_and_verify.py)
- **Raw JSON evidence**: [wave3_compact_verify.json](../../../artifacts/wave3_compact_pareto_20261201/wave3_compact_verify.json)
- **Verified artifacts**:
  - `dqi_wave3_compact0`: [dqi_wave3_compact0.kmb.xz](../../../artifacts/wave3_compact_pareto_20261201/dqi_wave3_compact0.kmb.xz) (`78.55 MB` `.xz`, `1.020 GB` raw `.kmb`), SHA-256 `4fbb562aebe85bf138c5b79acd5d681276132714b543c4341aef2aea463a7bf6`
  - `dqi_wave3_compact4`: [dqi_wave3_compact4.kmb.xz](../../../artifacts/wave3_compact_pareto_20261201/dqi_wave3_compact4.kmb.xz) (`96.53 MB` `.xz`, `1.404 GB` raw `.kmb`), SHA-256 `136b9473092d108397982cbfabc238b7a6e37686ffcfd4257f0a980e8de1f305`

### Paired 2,048-Shot Check (`--seed 42`, unmodified `verify_submission_dqi.py`)
| Circuit | `val_err` | `ph_err` | `mean_T` | Delta vs `3fb3bafb` |
| --- | ---: | ---: | ---: | ---: |
| Baseline `3fb3bafb` | 0 | 0 | `316,100.1353` | — |
| `dqi_wave3_compact0` (`K=0`) | 0 | 0 | `316,063.1309` | **`-37.0044`** |
| `dqi_wave3_compact4` (`K=4`) | 0 | 0 | `316,060.8481` | **`-39.2871`** |

### Full 5-Salt Official Verification (`5 × 102,400 = 512,000` shots each, unmodified `verify_submission_dqi.py`)

#### `dqi_wave3_compact0` (`4fbb562a`, `900Q`, `1.020 GB`, `166.9s`/salt, `static_T = 318,923` `-39`)
| Salt | Status | Val Err | Ph Err | `mean_T` | Official Score | Elapsed |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `""` (default) | PASS | 0 | 0 | `316,075.5808` | `304,987,958,063.84` | `165.9s` |
| `draw-01` | PASS | 3 | 0 | `316,076.7410` | `308,656,302,881.90` | `168.5s` |
| `draw-02` | PASS | 0 | 0 | `316,078.4341` | `304,990,711,283.04` | `166.7s` |
| `draw-03` | PASS | 0 | 0 | `316,073.7506` | `304,986,192,098.27` | `166.6s` |
| `draw-04` | PASS | 1 | 0 | `316,074.4094` | `306,387,523,432.51` | `167.0s` |
| **5-Salt Mean** | **5/5 PASS** | **4/512k** | **0/512k** | **`316,075.7832`** (`-36.46` vs `3fb3bafb`) | **`306,001,737,551.91`** (`0-err cost: 304.988B`, `-35.18M`) | **`166.9s`** |

#### `dqi_wave3_compact4` (`136b9473`, `900Q`, `1.404 GB`, `219.7s`/salt, `static_T = 318,923` `-39`)
| Salt | Status | Val Err | Ph Err | `mean_T` | Official Score | Elapsed |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `""` (default) | PASS | 1 | 0 | `316,072.5384` | `306,385,709,787.21` | `221.0s` |
| `draw-01` | PASS | 0 | 0 | `316,072.3994` | `304,984,888,286.49` | `216.9s` |
| `draw-02` | PASS | 0 | 0 | `316,072.6854` | `304,985,164,240.69` | `219.5s` |
| `draw-03` | PASS | 1 | 0 | `316,074.9894` | `306,388,085,694.84` | `222.7s` |
| `draw-04` | PASS | 0 | 0 | `316,073.1414` | `304,985,604,278.58` | `218.7s` |
| **5-Salt Mean** | **5/5 PASS** | **2/512k** | **0/512k** | **`316,073.1508`** (`-39.09` vs `3fb3bafb`) | **`305,545,890,457.56`** (`0-err cost: 304.986B`, `-37.72M`) | **`219.7s`** |
