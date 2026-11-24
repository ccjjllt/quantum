# `20261124_tof_struct` — `4b572141` Named-Stage Profile, Condition-Aware Peepholes & `salt-gamma-3` Diagnosis

- **Kernel:** `qingyu1232/qcc-dqi-tof-struct-20261124` (v2, COMPLETE in 535.96s on Kaggle CPU)
- **Target:** `4b572141` (`4b5721411adc239f61fc11c773a2358b75dfe7cb15586efae4f0459c77d77e52`, 900Q, 69,782,188 ops, 318,972 static paid gates).
- **Verification level:** (a) full static parse across all 15 `stages.json` stages + (b) 1,024-shot per-stage dynamic simulation + `salt-gamma-3` failure capture.

## Stage Breakdown (`stages.json`)

| Stage | Ops | Static Paid | Mean T (1024) | `CCX` | `CCZ` | `HMR` | `R` | `ccx_after_4cx` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `01_lambda_selector` | 19,845,490 | 0 | 0.0 | 0 | 0 | 0 | 0 | 0 |
| `02_classical_decoder_entry` | 138,583 | 0 | 0.0 | 0 | 0 | 0 | 0 | 0 |
| `03_quantum_decoder_to_field_1` | 12,419,616 | 90,766 | 90,686.5 | 90,670 | 96 | 12,016 | 8,574 | 71,482 |
| `04_field_1` (`d16`) | 52,915 | 196 | 196.0 | 196 | 0 | 12 | 12 | 184 |
| `05_field_1_to_field_2` | 831,418 | 2,893 | 2,893.0 | 2,893 | 0 | 271 | 238 | 2,420 |
| `06_field_2` (`d16`) | 69,814 | 250 | 250.0 | 250 | 0 | 60 | 0 | 217 |
| `07_field_2_to_root_1330_phase` | 9,093,322 | 77,036 | 76,946.1 | 73,010 | 4,026 | 43,745 | 31,262 | 24,197 |
| `08_lambda_phase` | 73 | 0 | 0.0 | 0 | 0 | 0 | 0 | 0 |
| `09_root_1330_phase_to_field_3` | 4,431,050 | 23,844 | 23,844.0 | 23,643 | 201 | 3,310 | 7 | 16,906 |
| `10_field_3` (`d16`) | 19,925 | 208 | 208.0 | 208 | 0 | 0 | 0 | 193 |
| `11_field_3_to_field_4` | 3,053,935 | 14,068 | 14,027.0 | 13,766 | 302 | 1,561 | 0 | 11,760 |
| `12_field_4` (`d16`) | 21,410 | 196 | 196.0 | 196 | 0 | 12 | 0 | 183 |
| `13_decoder_return` | 19,804,589 | 109,515 | 106,895.5 | 107,422 | 2,093 | 19,645 | 648 | 86,810 |
| `14_restore_gauges` | 48 | 0 | 0.0 | 0 | 0 | 0 | 0 | 0 |

## Peepholes & Failures

- Condition-aware peepholes: `1` exact `CCX-CZ-CCX -> CZ+CCZ` sandwich (`op 52791735..52791746` in `13_decoder_return`); `0` `CCX-HMR`, `0` `CCX` cancel/xor-factor, `0` fresh-zero reuse, `0` unread `CCX->R`.
- `salt-gamma-3` failing shots (`3` value errors, `0` phase errors): `error_weight = 27` (412 S-bit diffs, 0 ancilla), `error_weight = 15` (411 S-bit diffs, 0 ancilla), `error_weight = 17` (408 S-bit diffs, 0 ancilla). Notably `p(w=15) = 2.44e-8` (`0.003` expected shots per 102,400) and `p(w=17) = 6.14e-7` (`0.063` expected), indicating `4b572141` fails frequently on rare low-weight pole inputs.
