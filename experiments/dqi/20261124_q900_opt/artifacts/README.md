# Artifacts

| Path | What |
| --- | --- |
| `kernelA/` | kernel v1 output (register-role bug: `APPEND_TO_REGISTER b…` ids were parsed as qubit ids). Peak numbers are correct; role split is not. |
| `kernelA_v2/` | kernel v2 output (authoritative). Fixed qubit/bit register split, peak composition, per-qubit and per-ancilla segments. |

`kernelA_v2/summary.json` keys used in the report: `peak_total_segment`, `peak_composition_s`,
`peak_composition_anc`, `peak_op_total`, `ancilla_ids`, `s_register_map`, `window_peak_*`,
`hold_stats`, `q_lower_bound`.

`kernelA_v2/qubit_table.json` — 900 rows: `q, role, touches, first, last, segments, live, resets, cond_resets`.
`kernelA_v2/ancilla_segments.json` — all 80,150 segments of the 60 ancillas (`[start, end, touches]`).
`kernelA_v2/peak_segments.json` — the segment containing op 20,136,461 for each qubit.
`kernelA_v2/gen_src/` — tonylica generator sources (`build.py`, `selector.py`, `arithmetic.py`).

Part 2 (cross-circuit follow-up):

| Path | What |
| --- | --- |
| `inv/` | inventory kernel output: `inventory.json` = every attachable input file + size (34 competition, 183 dataset, 10 notebook files). Shows `leotang09/vqcc-t7421-eligible-generators` is chemistry-only and the only ~890Q DQI is `ahoirg/…-v2/v2-dqi.kmb.xz` (891Q). |
| `cmp/` | `compare.json`: both circuits measured in one kernel — 891Q `v2-dqi` vs 900Q `4b572141`: structure, 1,024-shot dynamic T, per-stage static paid, per-stage gap-50 block census, per-2.5M-window paid counts, and `delta.shape_diff_891_minus_900` (the motif-level difference, sorted by paid contribution). |

Kernels: `qingyu1232/qcc-dqi-q890-inventory-20261124` (v1, ERROR late on a zip-member filename; printed
measurements valid), `qingyu1232/qcc-dqi-q890-stagecmp-20261124` (v2, COMPLETE).
`cmp/main_dyn.py` is the per-stage dynamic profiler (cond-depth-0 chunking), validated locally by
`probes/check_chunked_dynamic.py`; not needed for these two circuits because both execute ≥99 % of
their static paid gates.

Part 3 (the real 890Q artifact):

| Path | What |
| --- | --- |
| `cmp890/` | `compare890.json`: the 890Q member from the `rithvikredrouthu/shut-up-and-calculate-vqcc-32-86114` kernel output (sha256 `175a61e31f5a…`) vs the 900Q `4b572141`, measured in one kernel: structure, 1,024-shot dynamic T, per-stage static paid (890Q carries `extract/synthesis/outer/finish/scan/unfinish/unouter/unsynthesis/unextract` tags), per-stage CCX/CCZ/CSWAP split, 20-bucket relative-position paid density, gap-50 block census, and the breakeven/cost table. |

Kernel: `qingyu1232/qcc-dqi-q890-real-20261124` (COMPLETE). The two public notebooks are attachable as
**kernel sources** (`leotang09/vqcc-t7421-eligible`, `rithvikredrouthu/shut-up-and-calculate-vqcc-32-86114`);
`leotang09`'s dqi member is a different circuit (`3b7b4509…`), and `5291b30cf5a5…` is not the sha256 of
any zip member, so the measurements belong to the `175a61e31f5a` member (cost reproduces 309.447e9).

Part 4 (890Q reverse-premium audit — negative):

| Path | What |
| --- | --- |
| `rev/rev_profile.json` | per-stage block families, CCX neighbours, exact-cancellation scan (0 hits), per-stage HMR/R/BIT counts, for the 890Q (`extract/synthesis/outer/finish/scan/un*`) and the 900Q. |
| `rev/rev_dyn.json` | per-stage **dynamic** T for the 890Q via cond-depth-0 chunking + per-stage execution ratios (`unextract` = 0.9363, everything else ≥ 0.998) + chunked total 327,943.64 matching the standalone run. |
| `rev/src_shut-up-and-calculate-vqcc-32-86114.py` | the 890Q author's notebook source: it is a **packager** (reads `submission_final.pack` from an unattached dataset) and carries the official verifier output for the 890Q (PASS, T 327,945.97, R 1.1912604648, 309,448,968,240.58). The DQI generator itself is not included. |

Kernels: `qingyu1232/qcc-dqi-rev-diag-20261124`, `qingyu1232/qcc-dqi-rev-dyn-20261124` (both COMPLETE).

Part 5 (bounded local-window census on the 890Q — no exact cut):

| Path | What |
| --- | --- |
| `rev/local_census.json` | census v1: the same exact families plus a *superseded* sandwich counter (it did not invalidate on intervening touches, so its 240,103 "S1" figure is spurious and must not be used). Its `N0`–`N3` = 0 are valid. |
| `rev/window_census.json` | **authoritative** corrected census: strict `S1` = 0, `N0`–`N3` = 0, exact cancels = 0, plus per-stage CCX run composition (runs, len-1 runs, all-distinct-target runs, repeated `(a,b,t)` inside runs) and the global run-length histogram. |

Kernels: `qingyu1232/qcc-dqi-rev-local-20261124` (v1), `qingyu1232/qcc-dqi-rev-local2-20261124` (v1, corrected).
