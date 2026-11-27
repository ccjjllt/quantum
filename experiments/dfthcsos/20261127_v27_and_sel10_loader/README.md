# `20261127_v27_and_sel10_loader` — v27 dissection + a real sel=10 loader synthesis (measured 3,845 T/pass)

**Status: v27 reproduced and confirmed at the sel=11 dead-word floor; the sel=10 shape's 2,231 T/pass
model is NOT realized — a real synthesizer measures 3,845 T/pass, so `T_total = 13,732 > v27's
13,110`.** The sel=10 shape line is a net loss with the available CPU compiler.

- Kernel: `qingyu1232/qcc-chem-sel10-loader-synth-20261127` **v1 COMPLETE** (no GPU). Outputs in
  `kernel/out/`.
- v27 source: `/tmp/qcc-scout/v27_3325906/…25906.ipynb`; PACK sha256 `cd91c90f…` (decoded);
  output at `submissions/20261127_public_v27_3325906/`.

## 1. v27 (33.25906) vs v22/v23: exact diff
Decoded the v27 `PACK` (`KS`): loader 4 **nP 131→130, T 213→212**, special columns **3,7**
(two corrections in column 3); group-start loader 5 rebuilt for new dead words
(`BS[5]=20780`), 240 T. Everything else equals v22: k2 131/213, k3 130/212, k6 131/213,
k8 123/205, k9 130/212, k10 130/212, k12 127/209, k13 124/206, k14 124/206.
Reproduced T/pass **3,305** (interior 2,101 + class A 1,204 = 3,305), matching v27.

## 2. Is any CPU-reachable cut left in v27? — No
Chain dead-word relaxation (`dead_k ∨ dead_{k−1}` free, exact `T ∈ span(F∪P_S)`, backward
elimination) on the real v27 plans:

| k | 2 | 3 | 4 | 6 | 8 | 9 | 10 | 12 | 13 | 14 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| nP | 131 | 130 | 130 | 131 | 123 | 130 | 130 | 127 | 124 | 124 |
| drops | **0** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Every interior loader is at its fixed-feature/dead-address minimum. v27's k4 cut itself cost
~**12 GPU-hours** of special-column group search (`cols 3,7`, 1,615 triples). **No realistic
≤2 h CPU planted-element/1-tail cut exists**; v27 is near the dead-word floor of the sel=11
(9,127,46) table.

## 3. Real sel=10 (1021,75) loader synthesis — measured, not extrapolated
Used the loxigicck tensor-lookup compiler (`milestone_tensor_{residual,lookup}`, address-count
general: `assemble`+`emit` with 8-way output-bit allocation) on the real Turn-10 table
(`20261126_sel10_loader_probe/w_sel10.npy`, 1021×75). All 15 circuits were synthesized and
verified inside the kernel with the **official** `recover_words_from_circuits` (1021 addresses,
8 shots/address; load **and** unload) and `angles_costs`:

| | measured |
| --- | ---: |
| per-batch T (k0…k14) | 281, 254, 255, 254, 255, 254, 255, 255, 254, 254, 255, 255, 254, 255, 255 |
| **T/pass** | **3,845** (official `toffoli_per_pass`) |
| Q | **113** = 10 selection + 35 word + 68 temporary (≤128) |
| recovered words = table | **True** (forward+reverse clean) |
| hT (sel=10, 9,105,46) | 6,042 |
| **T_total** | **13,732** |
| v27 T_total | 13,110 (**+622 T, +4.7 % worse**) |

**The 2,231 T/pass model is refuted by real synthesis** (3,845, +72 %). The loxigicck compiler's
per-batch cost does not halve with the address width (254–255 vs 234 on sel=11) because its
fixed `~80`-product pre-bank and term count do not follow the gp17 product model. Break-even
`λ_eff` for this T_total is **44.79**, versus the measured (9,105,46) continuous ~50.9–58.7 —
so the shape **cannot** beat v27 at any measured λ.

## 4. Consequence
The sel=10 shape line's cost win (196–210 M) assumed the gp17 loader *product halving* (2,231).
A real CPU synthesis gives 3,845 T/pass and a net loss. Realizing the halving needs the
**goodpjw/gp17 planted-element search** (Block-1/2, special columns), which is not shipped.
Until that search is reproduced, the sel=10 shape is **not** a viable route to the #1 target.

## 5. Verification level
(b): official `recover_words_from_circuits` (load/unload over 1021 addresses) + `angles_costs`
on the synthesized kickmix circuits. No `.kmb` candidate saved (hypothetical shape), no
chemistry gate (the table is at 37.5 mHa), nothing at (c).

## 6. Files
| file | role |
| --- | --- |
| `v27_pack.txt`, `v27_markdown.md` | v27 PACK (sha256 `cd91c90f…`) + method/diff |
| `reproduce_v27.py` | decode v27 → per-loader T + chain relaxation |
| `sel10_synth.py` | local loxigicck-compiler cost on the 1021×75 table |
| `kernel/{main.py,kernel-metadata.json,out/*}` | Kaggle v1 COMPLETE (15 circuits + official check) |
| `README.md` | this record |
