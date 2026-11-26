# `20261126_v22_diff_block1` — v22 diff identified/reproduced; no cheap −1 path; planted-element search still not shipped

**Status: v22 (3,306 T/pass) diff identified and reproduced exactly; no strictly shorter
loader produced.** The −1 is loader 2 (214→213) via special columns 5/13 and a four-slot zero
column, which is the same offline planted-element search; a 2-for-1 product exchange is
impossible for an independent product set, and v22 k2 is tight under the chain dead-word
relaxation (131→131). No splice, no official verifier.

- v22 notebook: `/tmp/qcc-scout/v22_3325733/qcc-shorter-chemistry-loaders-lb-33-25733.ipynb`
  (sha256 `cfeb3930…f8966`); PACK sha256 **`48b38a9696df977e8de79787d860084483ab696340769ff2c794879eeb802d86`**.
- No Kaggle kernel was needed: every check below is exact GF(2) bit algebra (<1 s); there was
  no candidate to verify.

## 1. What v22 changed vs v21 (3,307 → 3,306)
From the v22 markdown and the decoded `PACK` (`KS` lists):

| loader | v21 nP / T | v22 nP / T | change |
| ---: | ---: | ---: | --- |
| **2** | 132 / 214 | **131 / 213** | special columns **4,9 → 5,13**; Block-2 zero column from four slots of batches 1&2 (258→256 dims) |
| 3 | 130 / 212 | 130 / 212 | re-solved for new words; new special cols **7,3** |
| 4 | 131 / 213 | 131 / 213 | re-solved, same length |
| 6,9,10,12,13,14,8 | same | same | (12=127/209, 13/14=124/206, 8=123/205) |
| group-start 1,5 | 240 | 240 | rebuilt for the new words |

Reproduced T from PACK: `k2 213, k3 212, k4 213, k6 213, k8 205, k9 212, k10 212, k12 209,
k13 206, k14 206` → interior 2,101; + class A 1,205 (k0=245, k1/5/7/11=240) = **3,306**.
(The active-word check for k2–k4 needs the v22 words; the T and plan decode are exact.)

## 2. Why no cheap −1 from re-selection
- **Product functions are independent** (Turn 2: 132/132, 127/127 mod features). Removing any
  two products leaves a 2-dimensional deficit in the function space; one new product covers
  one dimension, so a **2-for-1 exchange cannot exist**. A −1 requires a *different* product
  family (the planted-element construction), not a subset/replacement.
- **v22 k2 is tight** under the stronger chain dead-word freedom (`dead_k ∨ dead_{k−1}`):
  coverage `T ∈ span(F ∪ P_S)` on the alive addresses, backward elimination → **131 → 131**
  (one pass, 0.9 s). Same as v21 (Turn 7: all 10 interior loaders 0 drops).

## 3. The planted-element solver (not shipped)
v22's −1 comes from the same offline construction the markdown describes: choose the two
special LOW columns with most dead words; plant rank-1 `s⊗x` / rank-2 `s⊗x1+s'⊗x2` elements in
the product-orthogonal space using each dead word's four free bank bits; zero a low column in
Block 2 from the dead slots + Block-1 products; re-solve the special columns with 2 corrections.
Each such solve is 50–80 min of GPU search over ≥2,901 consistent 15-bank groups. The notebook
ships only the decoded plans + emitter, so this solver cannot be reproduced in a CPU turn.
Our verified 2,400-dead packed layout (Turn 6: 8 full 16/16 bank-cells) is the right input,
but it needs this search — a generic re-solve of the shipped plans is dominated (Turn 8) and
the address relaxations drop 0 (Turn 7 + here).

## 4. Strict gate
No loader is shorter than v22 ⇒ **no splice, no official `dfthcsos.verify`**.
Level: (a) exact GF(2) plan reproduction + chain-relaxation audit.

## 5. Files
| file | role |
| --- | --- |
| `v22_pack.txt` | v22 PACK (sha256 `48b38a96…`) |
| `v22_markdown.md` | v22 method/diff text |
| `reproduce_v22.py` | decode + per-loader T + plan delta |
| `tightness_v22_k2.py` | chain dead-word relaxation (131→131) |
| `README.md` | this record |

Reproduce: `python3 reproduce_v22.py` and `python3 tightness_v22_k2.py` (need `/tmp/v21_sub.npz`).
