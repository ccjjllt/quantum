# `20261126_classA_h8_probe` — loxigicck output-bit-allocation compiler tested on v21 Class A

**Status: negative.** The loxigicck `/` ruijiezhao666 tensor-lookup compiler, with the
eight-way output-bit-allocation search, is **20–29 T worse per loader** than v21 on the same
words — including Class A (k=0: **269 vs 245**, k=1/5/7/11: **269 vs 240**). The h8 / 142
cached-bank Class-A scheme is **not present** in the provided scout sources (manwithacat is a
word-table ledger, no loader code), and the atakan notebook is a v20 wrapper at 3,309 T
(worse than v21's 3,307). No splice, no official verifier (gate not met).

- Kernel: `qingyu1232/qcc-chem-classa-loxi-20261126` **v2 COMPLETE** (v1 errored on the
  missing verifier `kickmix`; fixed with a string-level `Circuit` stub that counts CCX+CCZ
  exactly). Outputs in `kernel/out/`.
- Verification level: (a) exact CCX/CCZ count of the emitted circuits (same string the
  compiler emits), Q = 126 ≤ 128.

## 1. What the lead is
`ruijiezhao666/vqcc-source-built-arithmetic-and-chemistry` embeds loxigicck's full compiler
(`milestone_tensor_lookup`, `milestone_tensor_residual`, `paired_lookup_geometries`,
`recover_products`, `build_xor`, `grouped_xor`, `subspace_loader`, `certify_xor`). Its
`optimize_routes` tries 8 permutations of the 35 output-bit positions, recompiles the tensor
lookup, restores the public register order, and keeps the cheapest verified circuit. This is
a *different* architecture from gp17/v21: a bank of ~80 erased pre-products plus a tensor
`terms` list, `T = |pre| + |terms|`.

## 2. Measured cost on the v21 words (official v21 table)
`assemble` + `emit` (exact Toffoli-like count) for each layer, 8 trials:

| layer | compiler T | Q | v21 T | Δ |
| ---: | ---: | ---: | ---: | ---: |
| 0 (Class A) | **269** | 126 | 245 | **+24** |
| 1 (Class A) | **269** | 126 | 240 | **+29** |
| 2 | 234 | 126 | 214 | +20 |
| 3 | 233 | 126 | 212 | +21 |
| 4 | 233 | 126 | 213 | +20 |
| 6 | 233 | 126 | 213 | +20 |
| 5,7,11 | 269 | 126 | 240 | +29 |
| 8 | 231 | 126 | 205 | +26 |
| 9,10 | 233 | 126 | 212 | +21 |
| 12 | 233 | 126 | 209 | +24 |
| 13 | 230 | 126 | 206 | +24 |
| 14 | 231 | 126 | 206 | +25 |

Every layer is worse; the gap is uniform (+20 interior, +24–29 Class A), so the output-bit
allocation does not help. Kaggle v2 confirms layers 0–3 exactly.

## 3. Why the other two leads do not apply
- **manwithacat** `the-real-150k-was-the-friends-we-made`: a word-table ledger / frontier
  compilation (`wt_*` functions over `parts/` rows). It contains **no loader implementation**
  and no `h8` / `142 cached bank functions` code — grep finds only base64 coincidences. The
  h8 scheme is referenced but not shipped, so it cannot be run here.
- **atakanaldemir** `qcc-shared-products-and-controlled-refits`: a v20 wrapper; its own table
  states 3,309 T/pass with a controlled W/H2_I refit. That is worse than v21 (3,307), and the
  cell is a subprocess worker downloading verified circuits, not a new loader synthesis.

## 4. Packed 2,400-dead table
The loxigicck compiler reads `delta_at(words,5,k)` and builds its own high/low tensor split;
it has no bank/low dead-word division, so the Turn-6 packed table gives it no lever. Since it
is already +20 T, packing cannot close the gap; the v21 Block-1/Block-2 search remains the
only route.

## 5. Strict gate
No loader is shorter than v21 ⇒ **no splice, no `dfthcsos.verify`**. Level (a) only.

## 6. Files
| file | role |
| --- | --- |
| `loxi/*.py` | loxigicck compiler sources extracted from the ruijiezhao666 notebook |
| `loxi/fullcost.py`, `loxi/price.py` | exact cost / pure-`assemble` pre-check |
| `kernel/{main.py,kernel-metadata.json,out/*}` | Kaggle v2 COMPLETE (Class A layers 0–3) |
| `README.md` | this record |

Reproduce: `python3 loxi/fullcost.py 0 1 2 3` (needs `/tmp/v21_sub.npz`).
