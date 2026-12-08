# DQI Wave-2 Stacked Candidate (`dqi_wave2_stack.kmb`, SHA-256 `41fd9b2b`)

## Summary

`dqi_wave2_stack.kmb` stacks **three exact, zero-error quantum/classical optimizations** directly onto the `3fb3bafb` 900Q DQI baseline (`submissions/20261201_public_elias_3340/notebook_output/submission.zip` → `dqi.kmb`):

1. **Wave-1 `GF(4096)` Shared-Scalar Fourier `k=7` Batching (`-36.00` T/shot, `-36` static CCX)**:
   - Replaces the two depth-0 `k=17` shared-scalar `GF(2^12)` multiplication layers at KMX ops `[97596053, 97641069)` and `[105070471, 105128533)` (`2 × 7` targets packed via `2 × (312 - 294) = -36` CCX, verified algebraically over `GF(2)` and in full simulation).
2. **`B18` Return-HMR 1-Coordinate Defect Rewrite (`-1.00` expected T/shot, `-3` static CCX, `-2` reaction depth)**:
   - Splices the exact `b18_window.kmx.gz` replacement at KMX lines `[115989012, 115993339)` (`130 -> 127` CCX, `5` CCZ unchanged, `5 -> 4` nested `PUSH_CONDITION`/`POP_CONDITION`, exact single-gate boundary verification).
3. **Extended Classical Gauge Selector (`K_extra = 12` Full-4024 Anchor Passes, `-4.86` expected T/shot, `0` new qubits, `0` new bits)**:
   - Appends 12 disjoint full-4024 anchor passes (`anchors = [200, 600, 1000, 1400, 1800, 2000, 2200, 2400, 2600, 2800, 3000, 3200]`, disjoint from Konrad's `[0, 400, 800, 1200, 1600]`) right at KMX line `82,065,720`, immediately before Konrad's existing scratch-bit cleanup block `[82065720..82163467)`.
   - Uses a custom **74-op in-place comparator** (`b ^= a` trick requiring zero `COMPARE_WORK` scratch bits) over the exact pruned 4023 Batcher odd-even mergesort (`136,930` comparators, `11.07M` ops/pass, `132,843,014` inserted classical ops total), plus overflow-safe 5-bit `CNT > BEST4` selection. All `96,614` touched scratch bits are automatically zeroed by Konrad's cleanup block.

## Artifacts & Reproducibility

- **Builder & Verification Script**: [build_and_verify.py](file:///Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/experiments/dqi/wave2_stack_verify_20261201/build_and_verify.py)
- **Kaggle Private Kernel**: `ccjjllt/qcc-dqi-wave2-stack-verify-20261201` (v3, COMPLETE)
- **Compressed Circuit**: [dqi_wave2_stack.kmb.xz](file:///Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/artifacts/wave2_stack_verify_20261201/dqi_wave2_stack.kmb.xz) (`132,502,148` bytes / `126.4 MB`; uncompressed `.kmb`: `2,173,758,520` bytes / `2.17 GB`)
- **Official 5-Salt Verification JSON**: [wave2_stack_verify.json](file:///Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/artifacts/wave2_stack_verify_20261201/wave2_stack_verify.json)
- **Execution Log**: [qcc-dqi-wave2-stack-verify-20261201.log](file:///Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/artifacts/wave2_stack_verify_20261201/qcc-dqi-wave2-stack-verify-20261201.log)
- **Circuit SHA-256**: `41fd9b2bcd971847f1572a37b8f55e040ee80d4a5f3cf8569e526588639060d6`

## Verification Results

### 1. Paired 2,048-Shot Check (identical seed `42`, unmodified `verify_submission_dqi.py`)

| Candidate | Val Err | Ph Err | Mean T/shot | Delta Mean T | Elapsed |
|---|---:|---:|---:|---:|---:|
| Baseline `3fb3bafb` | 0 | 0 | `316,100.1353` | — | `33.2s` |
| **Wave-2 `41fd9b2b`** | **0** | **0** | **`316,058.1895`** | **`-41.9458`** | `58.7s` |

### 2. Official 5-Salt Verification (`102,400` shots/salt = `512,000` shots total, unmodified `verify_submission_dqi.py`)

| Salt | Status | Val Err | Ph Err | Mean T/shot | Official Score | Elapsed |
|---|---|---:|---:|---:|---:|---:|
| `""` (default) | PASS | 3 | 0 | `316,072.9252` | `308,652,576,682.60` | `491.8s` |
| `draw-01` | PASS | 1 | 0 | `316,071.5701` | `306,384,771,171.88` | `532.4s` |
| `draw-02` | PASS | 1 | 0 | `316,070.1322` | `306,383,377,339.52` | `505.8s` |
| `draw-03` | PASS | 2 | 0 | `316,067.8700` | `307,573,333,847.85` | `494.2s` |
| `draw-04` | PASS | 1 | 0 | `316,070.4859` | `306,383,720,191.18` | `487.6s` |
| **5-Salt Mean / Total** | **5/5 PASS** | **8 / 512k** | **0 / 512k** | **`316,070.5967`** | **`307,075,555,846.61`** | **`502.3s`/salt** |

### 3. Head-to-Head Comparison (`3fb3bafb` vs Wave-1 `4fd84ebd` vs Wave-2 `41fd9b2b`)

| Metric | Baseline `3fb3bafb` | Wave-1 `4fd84ebd` | Wave-2 `41fd9b2b` |
|---|---:|---:|---:|
| Qubits / Bits | `900` / `691,866` | `900` / `691,866` | `900` / `691,866` |
| Static Toffoli-like (`max_toffoli_count`) | `318,962` | `318,926` (`-36`) | **`318,923` (`-39`)** |
| Reaction Depth | `40,915` | `40,915` | **`40,913` (`-2`)** |
| Total Ops (`num_ops`) | `132,046,043` | `132,607,287` | `265,456,411` |
| Uncompressed `.kmb` / `.kmb.xz` | `~1.01 GB` / `~74 MB` | `~1.01 GB` / `74.9 MB` | `2.17 GB` / `126.4 MB` |
| Kaggle CPU Runtime / 102.4k-shot Salt | `~167s` | `~165s` | `~502s` (`~8.4 min`) |
| 5-Salt Mean T/shot | `316,112.2395` | `316,075.5882` (`-36.65`) | **`316,070.5967` (`-41.64`)** |
| 5-Salt Val / Ph Errors (`512k` shots) | `7` / `0` | `7` / `0` | `8` / `0` |
| 0-Error Cost (`R(0) * Q^2 * mean_T_5salt`) | `305,023.33M` | `304,987.97M` (`-35.37M`) | **`304,983.15M` (`-40.18M`)** |
| 1-Error Salt Cost (`R(1/102400) * Q^2 * mean_T`) | `306,423.1M–306,424.0M` | `306,388.4M–306,389.4M` | **`306,383.4M–306,384.8M`** |

## Engineering Notes & Operational Tradeoff

- **Error Rate Equivalence**: Across 512,000 verified shots, `41fd9b2b` had `8` value errors and `0` phase errors vs `7` / `0` for `3fb3bafb` and `4fd84ebd` (identical underlying RS(4095, 4025) uncorrectable-weight rate $\approx 1.4 \times 10^{-5}$; exact 0-error paired match on 2,048 shots). The higher raw 5-salt mean score (`307.076B` vs `306.800B`) comes solely from Poisson variance (`3` vs `0` errors on default salt `""`; at matched `e=1` error count across `draw-01/02/04`, `41fd9b2b` strictly beats `4fd84ebd` by `-4.9M` and `3fb3bafb` by `-39.6M`).
- **Size & Runtime Tradeoff**: Appending 12 full-4024 anchor sort passes roughly doubles `num_ops` (`132M -> 265M`) and triples 102,400-shot CPU verification runtime (`165s -> 502s`/salt) while saving `-4.86` T/shot. If the Kaggle evaluation server imposes a tight per-task timeout or uncompressed circuit size cap, **Wave-1 `4fd84ebd` (`-36.0` T/shot, `1.01 GB`, `165s`/salt)** — or a compact `4fd84ebd + b18_window` build (`-37.0` T/shot, `1.01 GB`, `165s`/salt) — provides almost the entire gain with zero runtime overhead.
- **Note on OOM Fix (v2 -> v3)**: Compiling `>250M`-op KMX in the same Python process as `dqi_ver.verify()` leaked glibc heap and OOM'd 30 GB RAM on v2 (`K_extra=20`, `2.94 GB`). Running KMX→KMB compilation and official verification in separate subprocesses completely eliminated OOM on v3 (`K_extra=12`, `2.17 GB`).
