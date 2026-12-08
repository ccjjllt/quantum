# Wave-1 DQI Breakthrough: `dqi_wave1_fourier36` (`4fd84ebd`, 900Q, `-36.0` T/shot)

Date: 2026-12-01  
Baseline: `3fb3bafb43fe78f55c2d3f8b8ca996dd20738f177992cef3fca227b481ffcc0f` (`900Q`, `318,962` static Toffoli-like, `316,111.13` default-salt mean T/shot, `305,022,264,877.4` 0-error cost).

## Method & Hypothesis
- **Algebraic Theorem** (`experiments/dqi/shared_scalar_rank/`): Strict shared-scalar subadditivity over `GF(2)` via `GF(16)` Fourier packing (`R_4(7) <= 60 < 63`), lifted through `GF(4096) / GF(4)` (5 rational `GF(4)` places + 3 quadratic `GF(16)` places) to **`R_{12}(7) <= 285` CCX** (vs `294`, `40.714` CCX/word vs `42`) with **0 extra qubits** and **0 garbage**.
- **Exact Physical Splicing on `3fb3bafb`**: Replaced the two disjoint 17-word shared-scalar `GF(4096)` windows (`17 = 2*7 + 3`, `714 -> 696` CCX each = `-36` exact unconditional CCX/shot, `0` extra qubits, `0` errors):
  1. Site 1: KMB op interval `[97,596,053, 97,641,069)` (`714 -> 696` CCX, verified on all `2,448` physical basis pairs + 256 native `kickmix` shots).
  2. Site 2: KMB op interval `[105,070,471, 105,128,533)` (`714 -> 696` CCX, verified on all `2,448` physical basis pairs + 256 native `kickmix` shots).

## Build & Verification Evidence (Kaggle CPU `ccjjllt/qcc-dqi-wave1-fourier36-verify-20261201`)
- **Output SHA-256 (`dqi.kmb`)**: `4fd84ebdf4d5506e6787363fcfc1d01ceca7e01c639af4e045e5783572935a08`
- **Compressed Artifact**: `artifacts/wave1_fourier36_20261201/dqi_wave1_fourier36.kmb.xz` (74.9 MB)
- **Raw Verification Log & JSON**: `artifacts/wave1_fourier36_20261201/wave1_fourier36_verify.json`
- **Qubits**: `900` (unchanged)
- **Static Toffoli-like**: `318,962 -> 318,926` (**exact `-36`**)
- **Paired 2,048-shot (seed=42, unmodified `dqi_ver.verify`)**:
  - `3fb3bafb`: `316,099.963379` T/shot (`0` val err, `0` phase err)
  - `4fd84ebd`: `316,063.963379` T/shot (`0` val err, `0` phase err, **exact `-36.000000` T/shot**)

### Official 5-Salt × 102,400-Shot Verification (Unmodified `verify_submission_dqi.py`, 512,000 shots each)

| Salt | `3fb3bafb` (Baseline) err / mean_T / score | `4fd84ebd` (Wave-1) err / mean_T / score |
| --- | --- | --- |
| `""` (default) | `1 val / 0 ph`, `316,111.1348`, `306,423,123,329.59` | **`0 val / 0 ph`, `316,076.5544`, `304,988,897,561.41`** |
| `"draw-01"` | `1 val / 0 ph`, `316,112.0613`, `306,424,021,400.61` | `2 val / 0 ph`, `316,076.2802`, `307,581,518,004.01` |
| `"draw-02"` | `2 val / 0 ph`, `316,113.5666`, `307,617,802,351.08` | `3 val / 0 ph`, `316,073.4645`, `308,653,103,337.63` |
| `"draw-03"` | `2 val / 0 ph`, `316,113.0620`, `307,617,311,255.91` | `1 val / 0 ph`, `316,076.2962`, `306,389,352,394.34` |
| `"draw-04"` | `1 val / 0 ph`, `316,111.3727`, `306,423,353,929.46` | `1 val / 0 ph`, `316,075.3457`, `306,388,431,092.94` |
| **5-Salt Mean** | **7/512k err, `316,112.2395`, `306,901,122,453.33`** | **7/512k err, `316,075.5882` (`-36.65`), `306,800,260,478.07` (`-100.86M`)** |

- **0-Error Cost**: `304,988,897,561.41` vs `305,022,264,877.4` (**`-33.37M` = `-0.0109%`**; strict new #1 DQI frontier, >12× larger than the gap between public #1 `3fb3bafb` and public #2 `6f292c66`).
- **Verification Scope**: Full unmodified local/Kaggle official `verify_submission_dqi.py` across 5 salts × 102,400 shots (`PASS` on all 5 salts). Not yet submitted to Kaggle LB.
