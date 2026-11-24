# `20261124_tof_salts` — 4-Salt Comparison: `4b572141` vs `6f78ecdd`

- **Kernel:** `qingyu1232/qcc-dqi-tof-salts-20261124` (v1, COMPLETE in 1,449.99s on Kaggle CPU)
- **Verification level:** (c) Full official verifier (`102,400` shots each) across 4 salts (`""`, `"salt-alpha-1"`, `"salt-beta-2"`, `"salt-gamma-3"`) on both circuits (`8` runs total = `819,200` shots).

## Results

| Circuit | Salt | Status | Value / Phase Errors | Mean T/shot | R(eps+) | Official Cost |
|---|---|---|---:|---:|---:|---:|
| `4b572141` (tonylica) | `""` (default) | PASS | `0 / 0` | `316,131.2216` | `1.19126046` | `305,041,647,011.40` |
| `4b572141` (tonylica) | `"salt-alpha-1"` | PASS | `1 / 0` | `316,131.5868` | `1.19673150` | `306,442,948,529.10` |
| `4b572141` (tonylica) | `"salt-beta-2"` | PASS | `0 / 0` | `316,129.0198` | `1.19126046` | `305,039,522,470.25` |
| `4b572141` (tonylica) | `"salt-gamma-3"` | PASS | `3 / 0` | `316,134.5544` | `1.20558432` | `308,712,759,031.74` |
| **`4b572141` Mean (4 salts)** | — | — | **4 / 0 total** | **`316,131.5956`** | — | **`306,309,219,260.62`** |
| `6f78ecdd` (10 cuts) | `""` (default) | PASS | `4 / 0` | `316,122.9567` | `1.20946405` | `309,694,874,626.04` |
| `6f78ecdd` (10 cuts) | `"salt-alpha-1"` | PASS | `1 / 0` | `316,126.1607` | `1.19673150` | `306,437,688,731.48` |
| `6f78ecdd` (10 cuts) | `"salt-beta-2"` | PASS | `0 / 0` | `316,122.8613` | `1.19126046` | `305,033,579,989.34` |
| `6f78ecdd` (10 cuts) | `"salt-gamma-3"` | PASS | `4 / 0` | `316,124.2130` | `1.20946405` | `309,696,105,398.28` |
| **`6f78ecdd` Mean (4 salts)** | — | — | **9 / 0 total** | **`316,124.0479`** | — | **`307,715,562,186.29`** |

## Conclusion

`4b572141` has lower 4-salt mean cost (`306.309B` vs `307.716B`, `-0.457%`), fewer total errors (`4` vs `9` in `409,600` shots), and `0/0` errors at default salt. Adopted **`4b572141`** as the base circuit for all subsequent exact rewrites.
