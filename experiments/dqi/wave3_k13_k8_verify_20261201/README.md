# Wave-3 anchor ladder: `K_extra=13` verifier OOM and `dqi_wave3_k8` full 5-salt PASS

Date: 2026-12-01 (kernel `ccjjllt/qcc-dqi-wave3-k13-k8-verify-20261201`; log file mtime 2026-12-02 00:49 local).
Base: `3fb3bafb43fe78f55c2d3f8b8ca996dd20738f177992cef3fca227b481ffcc0f` — `900` qubits, `691,866` bits, `132,046,043` ops, `318,962` static Toffoli-like, paired 2,048-shot `mean_T = 316,100.1353`.

## Objective

Find the largest `K_extra` anchor insertion that the unmodified official DQI verifier can run inside the 30 GB Kaggle CPU instance, then run the full 5-salt × 102,400-shot official verification on the largest candidate that passes the paired check.

`K_extra` counts full-4,024 anchor passes appended on top of the five Konrad anchors `[0, 400, 800, 1200, 1600]` already in `3fb3bafb`. Each pass inserts about `11.07M` classical ops at KMX line `82,065,720` (74-op in-place comparator, pruned 4,023-element Batcher odd-even mergesort with `136,930` comparators, 5-bit `CNT > BEST4`, no new bits). The passes are classical, so they leave the qubit count and static Toffoli-like count unchanged; the candidate's `-39` static delta is the Wave-1 Fourier + B18 composition documented in [`wave3_compact_pareto`](../wave3_compact_pareto_20261201/README.md).

This kernel tested `K_extra=13` (`anchors = [200, 600, 1000, 1400, 1800, 2000, 2200, 2400, 2600, 2800, 3000, 3200, 3400]`) and, after the fallback, `K_extra=8` (`anchors = [200, 600, 1000, 1400, 1800, 2000, 2200, 2400]`).

## `K_extra=13`: 30 GB verifier OOM (`SIGKILL`, `rc=-9`)

From the builder log for `dqi_wave3_k13`:

- inserted `13` anchor passes (`143,913,089` ops);
- compiled `Q=900`, `B=691,866`, `len=276,526,486`, static T `318,962 -> 318,923` (`delta=-39`) in `69.7 s`; compile peak `VmHWM = 4,460,352 kB` (≈ 4.46 GB);
- wrote `/tmp/wave3_k13_k8/dqi_wave3_k13.kmb` (`2.27 GB`), `sha256=01c975bb75f804a743421cfd2a8951d1920842e1d0dcac5bbda09dbd056749d9`;
- the paired 2,048-shot verifier returned `rc=-9` with no output, and the builder logged
  `WARNING: dqi_wave3_k13 (2.27 GB) failed paired verify rc=-9 (likely 30 GB OOM); falling back to next smaller K!`.

The kill lands in the paired check, before any salt, so no 5-salt result exists for `K_extra=13`. The fallback deletes the failed `.kmb`, so only the log line and the SHA-256 above remain; no `.xz` was produced for it.

The larger insertions tried in the sibling kernels fail the same way:

| `K_extra` | kernel | inserted ops | `len` | compile `VmHWM` | `.kmb` | paired verify |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 20 | [`wave3_k20`](../wave3_k20_verify_20261201/) | `221,404,942` | `354,018,339` | `5,775,096 kB` | `2.94 GB` | `SIGKILL` (`<Signals.SIGKILL: 9>`) |
| 16 | [`wave3_k16`](../wave3_k16_verify_20261201/) | `177,123,924` | `309,737,321` | `5,023,704 kB` | `2.56 GB` | `rc=-9` |
| 15 | [`wave3_k16`](../wave3_k16_verify_20261201/) | `166,053,668` | `298,667,065` | `4,835,200 kB` | `2.46 GB` | `rc=-9` |
| 14 | [`wave3_k16`](../wave3_k16_verify_20261201/) | `154,983,438` | `287,596,835` | `4,647,648 kB` | `2.37 GB` | `rc=-9` |
| **13** | **this kernel** | **`143,913,089`** | **`276,526,486`** | **`4,460,352 kB`** | **`2.27 GB`** | **`rc=-9`** |
| **8** | **this kernel** | **`88,562,052`** | **`221,175,449`** | **`3,520,484 kB`** | **`1.79 GB`** | **PASS (0 val / 0 ph)** |

All rows compile to static T `318,923` (`318,962 - 39`). `VmHWM` is the peak RSS of the `kickmix` compile subprocess (`/proc/self/status`), not of the verifier: the verifier is a separate subprocess and its peak was not recorded because it was killed. The `30 GB` figure is the builder's own reason for the paired pre-check ("detect 30 GB RAM OOM cleanly before full 5-salt run").

## Result: `dqi_wave3_k8`

Build: `Q=900`, `B=691,866`, `len=221,175,449`, static T `318,923` (`318,962 - 39`), compile `55.5 s`, compile peak `VmHWM = 3,520,484 kB`.

Identity:

- raw `.kmb`: `1,789,078,102` bytes (`1.79 GB`), `sha256=49f3a25240a62f8c275110620a2537ea47773ffd41497e739a08837ea18bd542`. All five official salts report the same value as `circuit_sha256`.
- compressed artifact: `dqi_wave3_k8.kmb.xz`, `114,518,472` bytes (`114.52 MB`), written in `60.3 s`.

### Paired 2,048-shot check (`--num-shots 2048 --seed 42`, unmodified verifier)

| Circuit | val err | ph err | `mean_T` | score | elapsed |
| --- | ---: | ---: | ---: | ---: | ---: |
| `3fb3bafb` (base) | 0 | 0 | `316100.13525390625` | `1922288079480.5142` | `32.0 s` |
| `dqi_wave3_k8` | 0 | 0 | `316059.25830078125` | `1922039495974.9915` | `67.7 s` |
| **delta** | 0 | 0 | **`-40.876953125`** | — | — |

### Official 5-salt verification (unmodified `verify_submission_dqi.py`, 102,400 shots/salt)

Constant across all salts: `m=4095`, `n=70`, `degree=12`, `r=2016`, `verified_shots=102400`, `max_toffoli_count=318923`, `reaction_depth=40913`, `num_ops=221175449`, `num_qubits=900`, `num_bits=691866`, `circuit_sha256=49f3a25240a62f8c275110620a2537ea47773ffd41497e739a08837ea18bd542`.

| Salt | Status | val err | ph err | `mean_T` | effective err rate | rep. factor | official score | elapsed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `""` | PASS | 1 | 0 | `316070.00146484375` | `0.0009104197583220583` | `1.1967314991687559` | `306383250623.18756` | `462.87 s` |
| `draw-01` | PASS | 0 | 0 | `316073.2340332031` | `0.0008660587301657926` | `1.1912604648115832` | `304985693628.004` | `457.53 s` |
| `draw-02` | PASS | 0 | 0 | `316070.22302734375` | `0.0008660587301657926` | `1.1912604648115832` | `304982788245.29` | `440.87 s` |
| `draw-03` | PASS | 1 | 0 | `316070.8868359375` | `0.0009104197583220583` | `1.1967314991687559` | `306384108859.8834` | `452.18 s` |
| `draw-04` | PASS | 2 | 0 | `316071.6048242187` | `0.0009488155716079551` | `1.2013880602795501` | `307576968305.66223` | `442.19 s` |
| **5-salt mean** | **5/5 PASS** | **4/512,000** | **0/512,000** | **`316071.1900`** | — | — | **`306062561932.41`** | — |

- `4/512,000` total errors, all value errors; `0` phase errors in `512,000` shots.
- Per-salt empirical error rates (default, `draw-01`..`draw-04`): `9.765625e-06`, `0.0`, `0.0`, `9.765625e-06`, `1.953125e-05`.
- The 5-salt mean is the builder's summary line: `mean_T=316071.1900, mean_score=306,062,561,932.41, tot_err=4/512000`.

## Verification scope

- **Full official local verification**: unmodified `verifiers/dqi/verify_submission_dqi.py` from the competition package, five salts × 102,400 shots; `PASS` on all five. This is the strongest evidence in this record.
- **Paired check**: the same verifier at 2,048 shots, seed 42, on base and candidate.
- **Not a leaderboard result**: nothing was submitted to Kaggle; no LB score exists for this candidate.
- **Ceiling bracket**: `8` extra passes pass at `1.79 GB`; `13` extra passes die at `2.27 GB`; `K_extra=9..12` was not run here, and `14/15/16/20` also die. The record brackets the verifier ceiling between `8` and `13` passes, not at a single value.

## Reproduce

Run `build_and_verify.py` as the Kaggle script kernel `ccjjllt/qcc-dqi-wave3-k13-k8-verify-20261201` (CPU, no GPU, no internet; competition source plus the two datasets listed in `kernel-metadata.json`). The script builds `K_extra=13` first, falls back to `K_extra=8` on `rc=-9`, then runs the paired check and the five salts.

## Artifacts

- [`dqi_wave3_k8.kmb.xz`](../../../artifacts/wave3_k13_k8_verify_20261201/dqi_wave3_k8.kmb.xz) — `114,518,472` bytes; raw `.kmb` SHA-256 `49f3a25240a62f8c275110620a2537ea47773ffd41497e739a08837ea18bd542`.
- [`wave3_k13_k8_verify.json`](../../../artifacts/wave3_k13_k8_verify_20261201/wave3_k13_k8_verify.json) — base plus `dqi_wave3_k8` record, including all five salt payloads.
- [`qcc-dqi-wave3-k13-k8-verify-20261201.log`](../../../artifacts/wave3_k13_k8_verify_20261201/qcc-dqi-wave3-k13-k8-verify-20261201.log) — full builder log, including the `K_extra=13` `rc=-9` fallback.
- [`build_and_verify.py`](build_and_verify.py) and [`kernel-metadata.json`](kernel-metadata.json) — builder and kernel definition.
