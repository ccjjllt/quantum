# `20261125_loader_synth_coverage` — can the free output-basis / GL(11,2) transform shorten the gp17 loaders?

**Status: decisive negative for the proposed pairing, plus a delivered arbitrary-words coverage API.**
The free CX output-basis mixing (and GL(11,2) address relabelling) **provably cannot remove a
single Toffoli** from the gp17 interior loaders, because their products are linearly independent
modulo the feature space and the target uses every one with coefficient 1.  No batch beats v17
⇒ **no splice, no official `dfthcsos.verify`** (the stated condition was not met).

- Kernel: `qingyu1232/qcc-chem-loader-synth-20261125` **v1, COMPLETE** (~8 s, CPU, private,
  internet off). Output: `kernel/out/synth_summary.json`, `kernel/out/*.log`.
- Local reproduction: identical numbers (pure GF(2), <1 s).
- Verification level: (a) exact GF(2) + (b) official baseline T (kickmix read of the 15 `.kmb`).
  No new circuit was produced, so there is nothing at level (c).

## 1. Setup (exact)

v17 base `1fa6dca4…` (`Q=128`), static T `[245,240,215,215,215,240,215,240,209,215,215,240,215,209,205]`
= **3,333**. The 10 interior loaders are decoded from the gp17 notebook (`PACK`, sha256-checked)
into: 99/100 features = `1`, 11 address bits, 5 quads `o_w5^o_w6`, 68 bank ANDs, 6 low ANDs,
8/9 mixed caches; plus `nP` products `(parity of features) ∧ (parity of features)` with a
30-bit output mask, and a feature readout.

## 2. The no-go proof

Write the loaded 30×1219 tensor as `T = Σ_j r_j ⊗ F_j + Σ_p m_p ⊗ P_p` (features `F_j` with
readout masks `r_j`, product functions `P_p` with output masks `m_p`).  The free output-basis
mixing is `T ↦ (I⊗G)T` for invertible `G` on the 30 word bits; it sends `r_j ↦ G r_j` and
`m_p ↦ G m_p` and leaves every `F_j, P_p` unchanged.  Since `G` is invertible, linear
independence and the coefficient (=1) of each product are preserved.  A product can therefore be
dropped only if `m_p = 0`, which is false.  **|products| is invariant.**

Measured on the actual plans (exact GF(2) rank over 30×1219 tensors):

| k | features | nP | rank(features) | rank(all) | product directions |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,3,4,6,9,10,12 | 100 | 132 | 100 | 232 | **132 = 132** |
| 8,13 | 99 | 127 | 99 | 226 | **127 = 127** |
| 14 | 99 | 124 | 99 | 223 | **124 = 124** |

Every product is independent modulo the features, and `T`'s unique representation uses all of
them with coefficient 1.  Hence the Turn-1 true-ANF mass cut (5–7 % for k≥1) is a **metric**
effect only; it cannot reduce CCX.  This also explains why `20261125_loader_classA` found all 96
class-A products necessary.

## 3. Arbitrary-words coverage API (deliverable 2)

`coverage(angle_words, k, arch_k)` (`kernel/main.py`) takes any `(1219,75)` table, builds the
gp17 BANK/LOW + mixed-cache architecture for a template interior loader, and answers exactly:
how many dimensions of the 30 delta columns lie **outside** `span(features + plan products)`.
Residual rank 0 ⇒ loadable at the architecture's T with a free-CX readout; r>0 ⇒ a rebuild is
required (r is the number of extra product directions).

| table | k | residual rank | reading |
| --- | ---: | ---: | --- |
| v17 words | 2 | **0** | loads at **T=215** (reproduces v17 exactly) |
| v17 words | 1 (class A) | 30 | class A needs its own 144-cache architecture (240 T) |
| synthetic 2-body `bit0=0` | 2 | **5** | not loadable at 215; ≥5 new product directions ⇒ rebuild, T ≥ 220 |
| synthetic 2-body `bit0=0` | 1 | 30 | rebuild needed |

So the API is ready for `qcc-chem-coopt`: feed its refit `angle_words`, read the residual rank.
A rank-0 table is a **drop-in 215 T** loader; a positive rank quantifies the rebuild cost.

## 4. Why the targets were not reached

- Interior 215→205 needs 10 fewer products; §2 proves the free transform removes none, and
  `20261125_loader_recycle` proved extra mixed caches cannot replace products.
- Class A 240→230 needs the shipped 96 products reduced; `20261125_loader_classA` proved all
  necessary, and lb=4 costs ≥63–70 extra products.
- The only remaining route is a genuinely new product set (gp17's offline search), not a free
  basis change.

## 5. Files

| file | role |
| --- | --- |
| `kernel/main.py` | self-contained Kaggle kernel: plan decode, no-go rank proof, coverage API |
| `kernel/kernel-metadata.json` | kernel v1 metadata |
| `kernel/out/synth_summary.json`, `*.log` | Kaggle v1 output |
| `README.md` | this record |

Reproduce locally: run `kernel/main.py` with `/kaggle/input` replaced by a directory holding
`submission.zip` (dfthcsos v17) and the verifier tree; all algebra is pure GF(2).
