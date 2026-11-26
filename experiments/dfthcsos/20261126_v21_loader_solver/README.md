# `20261126_v21_loader_solver` — v21 reproduction + chain dead-word relaxation audit

**Status: v21 (3,307 T/pass) reproduced exactly and officially validated in-environment; no
strictly shorter loader found.** Both the per-output and the stronger **chain** dead-word
relaxations drop **0 products** on every interior loader: the v21 plans are already tight.
The remaining v21 gains come from its offline GPU search (planted rank-1/rank-2 elements,
special-column corrections), which is not shipped. No splice, no official verifier (gate
not met).

- Source: pulled `goodpjw2008/qcc-shorter-chemistry-loaders-lb-33-25564` (v21) notebook;
  output archive `submissions/20261126_public_v21_3325564/notebook_output/submission.zip`
  SHA-256 `f1f47061167d4a1f03f89387b823ed53c19871f39b40c7a375d4348f3d141c13`.
- v21 numbers: one pass **3,307 T** (T_total 13,114), λ_eff **46.9143037058**, Q=405.
- Kernel: `qingyu1232/qcc-chem-v21-loader-audit-20261126` **v1 COMPLETE** (outputs in
  `kernel/out/`). Local reproduction matches to the bit.

## 1. Exact reproduction (from the v21 `PACK`)
Decoded `PACK` (sha256 `e25fe703…`) and re-derived each interior plan's 30 delta columns;
checked against the v21 table on all **alive** word bits:

| k | nP | T | active mismatch | covered |
| ---: | ---: | ---: | ---: | :---: |
| 2 | 132 | 214 | 0 | yes |
| 3 | 130 | 212 | 0 | yes |
| 4 | 131 | 213 | 0 | yes |
| 6 | 131 | 213 | 0 | yes |
| 8 | 123 | 205 | 0 | yes |
| 9 | 130 | 212 | 0 | yes |
| 10 | 130 | 212 | 0 | yes |
| 12 | 127 | 209 | 0 | yes |
| 13 | 124 | 206 | 0 | yes |
| 14 | 124 | 206 | 0 | yes |

Interior 2,102 + class A 1,205 (k0=245, window k1/5/7/11=240) = **3,307**. Dead mask
`amp < 1e-9` on the v21 table = **2,400** (literal `amp==0` 999).

## 2. Dead-word relaxations (both drop 0)
Coverage is tested as `T ∈ span(F ∪ P_S)` restricted to the alive addresses
(backward elimination, random order):
- **per-output** (free where the output word is dead): every loader `relaxed = nP`.
- **chain** (free where the word is dead at *either* endpoint of the delta, i.e. the
  `dead_k ∨ dead_{k-1}` coupling): still `relaxed = nP` for all 10 interior loaders.

So no product can be removed by any dead-word-address freedom, with or without the chain
coupling. The v21 plans are at a fixed-feature minimum.

## 3. What is left (and why it is not reachable here)
The v21 markdown's remaining lever is an **offline GPU search**:
- Block 1 plants rank-1 `s⊗x` / rank-2 `s⊗x1 + s'⊗x2` elements in the product-orthogonal
  space, using the four free bits a dead word gives in one bank (88→86 dims, etc.).
- Block 2/3 get a zero low column from the block-1/2 products; special columns re-solved
  with 2 corrections (k12) or new dead-word divisions (k10), each needing 50–80 min of GPU
  search over 2,901+ consistent bank groups.

None of that search is in the notebook (cell 5 = decoded plans + emitter only). The free
levers are already exhausted: output-basis mixing cannot drop a product (Turn 2), and both
dead-word address relaxations drop 0 (Turn 4 and this turn). Reproducing the planted-element
search is the open work.

## 4. Strict gate
No loader is shorter than v21 ⇒ **no splice, no `dfthcsos.verify`**. Verification level:
(a) exact GF(2)/value reproduction on the official v21 words.

## 5. Files
| file | role |
| --- | --- |
| `v21_pack.txt` | v21 PACK (sha256 `e25fe703…`) |
| `reproduce_v21.py` | decode + reproduce + chain-relaxation audit |
| `kernel/{main.py,kernel-metadata.json,out/*}` | Kaggle v1 COMPLETE record |
| `src/…ipynb` | pulled v21 notebook source |
| `README.md` | this record |

Reproduce locally: `python3 reproduce_v21.py` (needs `/tmp/v21_pack.txt`, `/tmp/v21_sub.npz`).
