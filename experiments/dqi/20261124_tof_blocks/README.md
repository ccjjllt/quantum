# `20261124_tof_blocks` — Weight Failure Curve & Pure CX+CCX / Gap-200 Block Decomposition of `4b572141`

## Hypothesis
1. `4b572141`'s rare failures (`0, 1, 0, 3` across 4 salts) may correlate with specific Dicke weights `w` (such as `w <= 17` observed in `salt-gamma-3`: `w=15, 17, 27`) and/or `pa001` (`d16`) field blocks.
2. Profiling `4b572141` stages `03, 05, 07, 09, 11, 13` into maximal `pure_cx_ccx` runs and `gap <= 200` `CCX/CCZ` windows will expose the dominant repeated arithmetic primitives and Chien-scan structure.

## Kernel
- Slug: `qingyu1232/qcc-dqi-tof-blocks-20261124` (v1)
- Status: `COMPLETE` (runtime `175.09 s` inside script)
- Outputs: `/Users/zhaohuaxiang/.gemini/antigravity-cli/brain/4b39dc77-f69c-4686-b5cd-a03471b8f391/scratch/dqi_tof/blocks_out/{blocks_summary.json,block_samples.txt,qcc-dqi-tof-blocks-20261124.log}`

## Observed Results

### 1. Error Diagnosis on `4b572141` & `pa001` (`3e079631`)
Verification level: (b) targeted weight-sampled / batch-targeted `verify_submission_dqi.py` runs (256 shots per weight, plus batches `44, 335, 393` of `salt-gamma-3`).

| Weight `w` (256 shots each) | `val_err` | `phase_err` |
| --- | ---: | ---: |
| `12` | `256` | `0` |
| `14` | `256` | `0` |
| `15` | `256` | `0` |
| `16` | `256` | `0` |
| `17` | `256` | `0` |
| `18` | `0` | `0` |
| `19` | `0` | `0` |
| `25` | `0` | `0` |
| `30` | `0` | `0` |
| `31` | `0` | `0` |
| `35` | `0` | `0` |

- `4b572141` fails **100% of shots (`256/256`) at `w <= 17`** (`12, 14, 15, 16, 17`) with `0` phase errors, and **0% (`0/256`)** for all tested `w in {18, 19, 25, 30, 31, 35}`!
- `pa001` (`3e079631`, replacing `field_1..4` with `d16`) on `salt-gamma-3` failing batches `[44, 335, 393]` reproduced the exact same `1` value error per batch (`3` total) as `4b572141`.

### 2. Stage Block Structure of `4b572141`
- **`07_field_2_to_root_1330_phase`** (`9,093,322` ops):
  - `4,026` identical gap-200 blocks of **`10 CCX + 1 CCZ` (`44,286` Toffolis)** inside `PUSH_CONDITION if b51803` — an 11-Toffoli zero-test chain evaluating `sigma(alpha^i) == 0` step-by-step via `CX`-linear updates on the 12-qubit polynomial state, with `BIT_INVERT b54874` + `PUSH_CONDITION if b54874` / `HMR` uncompute.
- **Dominant `pure_cx_ccx` blocks in `03`, `05`, `09`, `11`, `13`:**
  - `n_ccx = 99`: `119` blocks in `03` (`11,781`), `18` in `07` (`1,782`), `48` in `09` (`4,752`), `133` in `13` (`13,167`) — **>31,482 Toffolis** total across top blocks!
  - `n_ccx = 70`: `81` in `03` (`5,670`), `2` in `05` (`140`), `17` in `07` (`1,190`), `21` in `09` (`1,470`), `83` in `13` (`5,810`) — **>14,280 Toffolis**.
  - `n_ccx = 42` and multiples (`966 = 23*42`, `1470 = 35*42`, `1218 = 29*42`, `1050 = 25*42`, `1680 = 40*42`, `1428 = 34*42`, `1512 = 36*42`, `42`): tens of thousands of Toffolis (`GF(2^12)` 42-term tower multiplies and unreduced/schoolbook polynomial products). `11_field_3_to_field_4` clearly shows inline uncompute of `CCX` accumulators (`42`-term pairs).
  - Single huge `pure_cx_ccx` runs: `9,075` in `03`, `9,141` in `13`, `1,466` in `05`, `1,282` in `07`.
