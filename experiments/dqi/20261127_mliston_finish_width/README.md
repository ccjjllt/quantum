# `20261127_mliston_finish_width` — Turn 17: mliston finish width 889 → 877/866

**Verdict: the finish peak is exact and structural. `key_fwd`/`finish_map` enter at
865; `terminal_jet_native.prefix` allocates the **24-bit product temp at 865 → 889**;
`phase_product` allocates a **12-bit temp at 865 → 877**; the scan enters/exits 865
(internal peak 875 per atlas H080). The 24-bit temp cannot be serialized to 12: the
product target must be disjoint from the 24-bit inputs, and the old `vw` is measured
for the phase record after the swap. Q877 would therefore need a new 24-bit product
schedule (or a 12-qubit free), not a scratch split; Q866 additionally needs the 12-bit
phase temp and the scan 875 removed. The global cap sweep (885/877/870/866) fails at
~70 s, before the finish, because it changes the `run_narrow`/`endnode` key path, not
the finish. No working <889Q prototype was built. The T audit confirms the only
isolated reverse piece is 5,400 T; ≥10k needs a new interpolation/product schedule.**

## 1. Kernel & verification
- `qingyu1232/qcc-dqi-finish-width-20261127` v1, CPU, no GPU, no internet; dataset
  `mliston/vqcc-milestone-generators-32-30740` + competition data.
- Base889 rebuilt with `@q:` live-width markers and the Turn-16 function tags:
  **Q 889, static 333,684 (unretained 333,740), mean T 333,238.74, cost 313.737e9**;
  official verifier 4,096 shots PASS **0/0** (Turn-16 exact run; Turn-17 `VERIFY
  base889 rc 0`). Level **(b)**.
- The four cap builds are recorded in the kernel log; their per-cap `build.log` tails
  were not fetchable through the flaky proxy, but all four stop at 67–71 s vs 562 s
  for the base, i.e. in the key/endnode region, not the finish.

## 2. Exact live-width map (base889, `@q:` from the builder)
| point | live Q | meaning |
|---|---:|---|
| `key_fwd:exit` / `finish_map:enter` | **865** | 840 S + 25 work |
| `fwalk`/`multi_div`/`divide_deferred`/`centre_fused`/`final_cells`/`emit_prefix` | 865 | finish base |
| `scan:enter`/`exit` | 865 | internal peak 875 (atlas H080) |
| `phase_product:enter`/`exit` | **877** | 12-bit product temp at 865 |
| **`jet_prefix`** | **889** | 24-bit product temp at 865 |
| `product`/`xor_product`/`transform`/`native_place` (nested in jet_prefix) | 889 | not separate peaks |

The only 889 allocation is `terminal_jet_native.prefix`:
`temp = b.alloc_qubits(24)`; `accumulate_product(left,right,temp,terms)`;
`b.swap(vw,temp)`; `b.hmr(temp,mask)`. The 24-bit product target is disjoint from the
24-bit `left`/`right` (the `accumulate_product` asserts disjointness), and the old
`vw` must survive until the HMR that builds the phase record. A 12-bit scratch cannot
hold the 24-bit product while preserving the input; the split is algebraically
invalid. The 12-bit `phase_product` temp sets a hard 877 floor even if the jet temp
were removed.

## 3. Cap sweep (global `--cap`)
| cap | rc | seconds | output |
|---:|---:|---:|---|
| 885 | 1 | 70.7 | none |
| 877 | 1 | 70.6 | none |
| 870 | 1 | 70.1 | none |
| 866 | 1 | 67.1 | none |
| 889 (base) | 1* | 561.8 | dqi.kmb + full.kmb |

\*rc 1 is the expected `rebuild.py` SHA mismatch from the added `INFO_TAG`s; the
official verifier PASSes. The <889 failures are **before the finish**: the global cap
also lowers the `run_narrow`/`endnode` (`num_allocated+24 > cap`) key paths owned by
`qcc-dqi-algo`, so this sweep cannot isolate the finish. A finish-local patch must
keep the global cap at 889.

## 4. Width arithmetic correction
| Q | base-T cost | vs 4b | T budget vs 4b | base-T headroom |
|---:|---:|---:|---:|---:|
| 877 | 305.324e9 | +0.093 % | **332,930** | **−308 T** (not +8,940) |
| 866 | 297.713e9 | −2.40 % | **341,442** | **+8,203 T** |

Q877 at the current T is a **tie**, not a win: it needs a 308 T cut. Q866 has the
promised +8,203 T headroom, but Q866 means the finish+scan must use ≤1 work qubit above
865; that requires removing the 24-bit jet temp, the 12-bit phase temp and the scan
875 — a full finish/scan redesign, not a scratch serialization.

## 5. T-cut audit (`xor_product` / reverse excess)
The Turn-16 ledger (unchanged): `xor_product` **53,088** (26,544 each direction),
`product` 19,800, `multi_div` 5,952, `restore_divide`+`restore_shared`+`pay_division`
4,848, `fwalk` 5,832, `divide_deferred` 1,536, `jet_prefix` 1,224, `scalar_div` 384.
The `restore_*` functions are the reverse of the forward `divide_deferred`/`jet_prefix`;
batching them (à la `MERGED_QPHASE`) is bounded by 5,400 T, below the 10k target.
`xor_product` is the interpolation product; a ≥10k cut needs a new CRT/interpolation
schedule (fewer cells / shared product banks), not a local rewrite.

## 6. Files / commit
`README.md`, `main.py`, `kernel-metadata.json`, `artifacts/results.json`,
`artifacts/kernel/kernel_v1.jsonl`. Committed locally on `codex/dqi-research`; no
`.kmb`/`.kmx` downloaded; no GPU.

## 7. Next step
A finish-local terminal redesign: a 24-bit field product with 12-bit scratch /
in-place measurement-release that still produces the 24-bit phase mask, plus a 12-bit
phase schedule and the scan 875 removal for Q866. The current `jet_prefix` 24 temp is
the exact 865→889 allocator. No GPU needed for the compiler work.
