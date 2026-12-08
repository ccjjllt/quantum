# Wave-3 `R_4` completion: `351,605,554` exact evaluations, negative certificates (GF(16) k=2..6, GF(64) k=2)

Date: 2026-12-01. Kernel: `ccjjllt/qcc-dqi-wave3-r4-completion-20261201` (private, CPU, no internet).

## Objective

Probe the remaining sub-`9k` rank targets for shared-scalar multiplication over GF(16) (`k=2..6`) and the GF(64) `k=2` target (`R=27`) with a solver that scores each candidate decomposition exactly. A score of `0` is an exact completion; every job below returned `best > 0`.

## Method

- One embedded C file, built with `gcc -O3 -march=native -fopenmp` (clean compile, no GPU; the script describes the solver as "4-core OpenMP C exact binary output-mask completion").
- A candidate is a set of `R` alpha tags plus `n = m*k` beta columns. For each candidate the solver builds the `m*n = m^2*k` GF(2) equations and runs bit-packed Gauss-Jordan in one `uint64_t` word, producing the exact optimal output matrix `Gamma` and the residual weight (`popcount` of unsatisfied right-hand-side bits). `score == 0` means exact completion, so scoring is exact per candidate; only the outer choice of tags/beta is searched.
- Outer search: simulated annealing over beta bit flips (single flip, plus a double flip on 1/4 of moves) and, when `allow_alpha=1`, alpha tag mutations on 1/16 of moves. Episodes are `60,000` steps with geometric cooling from `2.8` to `0.08`; restarts run until the per-job wall budget (45-60 s).
- `fixed` jobs pin the alpha tags to the exact surviving histogram from Codex `small_bounds.py` (`allow_alpha=0`); `free` jobs mutate them (`allow_alpha=1`). The two `fixed` probes are the conditional `R_4(2)=17` / `R_4(3)=25` targets named in [`shared_scalar_rank`](../shared_scalar_rank/README.md); `R=27` for GF(64) `k=2` is the rank singled out by that record's line-counting bound.
- Sanity check before the jobs: GF(16) `k=1`, `R=9` returned `best=0` in `967,778` evaluations and `0.20 s`, i.e. the solver does find a known exact completion. The sanity evaluations are not part of the 351M total.

## Results

All seven jobs are in [`r4_completion_results.json`](../../../artifacts/wave3_r4_completion_20261201/r4_completion_results.json); the table is the exact `RESULT` lines from the log.

| Job | Field | `m` | `k` | `n=mk` | `R` | alpha | best residual | exact evals | elapsed |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `GF16_k2_r17_fixed` | GF(16) | 4 | 2 | 8 | 17 | fixed | `6` | `118,618,106` | `45.00 s` |
| `GF16_k3_r26_free` | GF(16) | 4 | 3 | 12 | 26 | free | `19` | `69,103,554` | `60.01 s` |
| `GF16_k3_r25_fixed` | GF(16) | 4 | 3 | 12 | 25 | fixed | `43` | `56,600,209` | `45.01 s` |
| `GF16_k4_r35_free` | GF(16) | 4 | 4 | 16 | 35 | free | `31` | `32,219,323` | `50.02 s` |
| `GF16_k5_r44_free` | GF(16) | 4 | 5 | 20 | 44 | free | `132` | `20,434,551` | `50.03 s` |
| `GF16_k6_r53_free` | GF(16) | 4 | 6 | 24 | 53 | free | `249` | `14,150,830` | `50.05 s` |
| `GF64_k2_r27_free` | GF(64) | 6 | 2 | 12 | 27 | free | `66` | `40,478,981` | `50.02 s` |
| **Total** | | | | | | | | **`351,605,554`** | **`350.14 s`** |

Interpretation:

- No job reached `0`; `SOLUTION_JSON` never appears in the log, so the script's exhaustive Python verification path (which runs only on a zero score) never triggered.
- Every job consumed its full budget (`45`-`60 s`), so these are **bounded negative certificates**: "no exact completion among the candidates visited", not a proof that no completion exists. Scoring is exact for every candidate; the search over candidates is randomized.
- Residual weights are per-problem and not comparable across `k`: the smallest is `6` at GF(16) `k=2`, `R=17`; the largest is `249` at GF(16) `k=6`, `R=53`.
- All probes sit below the `9k` reference for GF(16) (`R = 17`; `26` and `25`; `35`; `44`; `53`) and at `R=27` for GF(64) `k=2`. None of these ranks is realized by the best decomposition found.
- The `fixed` negatives apply to the pinned tag histogram; the `free` negatives apply to the searched tag space.

## Artifacts / reproduce

- [`r4_completion_results.json`](../../../artifacts/wave3_r4_completion_20261201/r4_completion_results.json) — seven `summary` strings, written after each job; no `solution`/`verified` payloads because no job scored `0`.
- [`qcc-dqi-wave3-r4-completion-20261201.log`](../../../artifacts/wave3_r4_completion_20261201/qcc-dqi-wave3-r4-completion-20261201.log) — compile line, sanity line, seven `RESULT` lines, total wall `351.4 s`.
- [`run_search.py`](run_search.py) — embedded C, job list, and the exhaustive Python verifier used on a zero score.
- [`kernel-metadata.json`](kernel-metadata.json) — Kaggle kernel `ccjjllt/qcc-dqi-wave3-r4-completion-20261201`.
