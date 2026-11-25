# `20261125_deadword_loader` — dead-word-aware loader compiler + exact v18 reproduction, and why the obvious dead-word cuts fail

**Status: v18 reproduced exactly; no strict beat of 3,315 T/pass found.** The two concrete
levers available without the offline gp17 search were tested and are blocked (details below).
No splice, no official verifier (gate not met).

- Kernel: `qingyu1232/qcc-chem-deadword-loader-20261125`. **v1 ERROR** (grabbed the
  competition `sample_submission` with a wrong-shaped table), **v2 COMPLETE** (fixed
  shape-validated discovery). Outputs in `kernel/out/`.
- `qcc-chem-coopt` `20261125_deadword_sparse/` (arrived during the turn): delivered
  `submission_packed_base.npz` + `dead_mask_base.npy` — the **exact `(rho,b)` permutation** of
  the v17 table at zero accuracy change, with **998 exact dead words** (not ≥5,000; coopt
  closed the pruning line: τ=0.003 already costs e2=48 mHa).  The v18 plans do **not** cover
  the permuted table (`active_exact=False`, 6.6k–7.3k active mismatches per loader; e.g. k=2
  6,935, k=14 7,314), so compiling it needs the offline re-solve — no drop-in loader.
- Verification level: (a) exact GF(2)/value simulation + (b) kickmix-free v18 reproduction.

## 1. Dead mask validated exactly (2,400)

From `angle_words` (1219×75) and `tree_edges` (75×2), the rotation amplitudes give
`AMP[a, 5k+j] = |vec_p|` before rotation `5k+j`; a word is dead where `AMP < 1e-9`
(max dead AMP 1.8e-16). Total **2,400**, per batch:
`k:  0  1  2  3   4   5   6   7   8   9  10  11  12  13  14`
`dead:5 67 56 214 191 60 110 131 190 222 187 240 195 247 285`
(batch 11 = 240, batch 7 = 131, batch 14 = 285 — matches the brief).

## 2. v18 reproduced exactly (Kaggle + local)

Decoding the v18 `PACK` and re-emitting the 10 interior plans reproduces the shipped T on
the nose: `k=2:215, 3:212, 4:213, 6:213, 8:206, 9:212, 10:213, 12:212, 13:207, 14:207`
(interior 2,110 = the v18 table). The emitter was also validated end-to-end by
`deadword_loader.py`: on the reproduced v18 table every interior loader is **exact on all
active word bits** (`bad_active = 0`), T as above.

## 3. Lever A — per-output dead-address relaxation (negative)

For loader k and output word j, the output is free where `dead[:,5k+j]`; re-solving the
product cover with those addresses projected out (correct `T ∈ span(F ∪ P_S)` test,
backward elimination) drops **nothing**:

| k | dead/word (avg) | shipped nP | relaxed min nP |
| ---: | ---: | ---: | ---: |
| 2 | ~11 | 132 | **132** |
| 14 | ~57 | 125 | **125** |

The v18 gains came from *joint structural* use (Block-1/Block-2 low-column vanishing,
special columns), not from per-output address freedom. Class A (k=5,7,11) are opaque
window programs and would need the same offline search.

## 4. Lever B — transplant the shorter v17 k=14 plan (206) (blocked by the stage-13 coupling)

The only v18 batch that is *longer* than its v17 plan is k=14 (207 vs v17 124 products /
T=205–206). Applying the v17 k=14 plan to the v18 chain gives T=206 but mismatches on
active addresses (101/16/33/30/46 per word). Cause: batch 14 sees batch 13's dead words,
which v18 changed; on `dead13 ∧ alive14` addresses the required incoming value differs.
Re-solving batch 13's 125-product masks to *also* satisfy those coupling constraints is
**infeasible already at output 2** (exact GF(2) span test). Making it feasible needs an
extra batch-13 product, which cancels the −1. So the coupled fix cannot yield a strict
beat with the shipped architectures.

## 5. Deliverable — reusable `deadword_loader.py`

```
import deadword_loader as dl
dm  = dl.dead_mask(angle_words, tree_edges)         # (1219,75) bool
res = dl.compile_deadword_loaders(angle_words, dm)  # {k: {T, active_exact, bad_active}}
ops = dl.build_loader(plan, sel, wq)                # optional gate list (Q<=128)
```
It decodes the v18 plans (`v18_pack.txt`, sha256-checked), computes the dead mask, re-emits
each loader, and checks exactness **on active word bits only** (dead bits free). Validated:
on the v18 table all 10 interior loaders give `active_exact=True` at the shipped T; feeding
a different table reports the exact active-address mismatch count (the rebuild signal).

## 6. Outcome / gate

No batch is strictly below v18 ⇒ **no splice and no `dfthcsos.verify`**. The measured
blockers are: per-output dead freedom buys 0 products; the only shorter v17 plan is blocked
by an infeasible stage-13 coupling. The remaining route is the v18 offline joint search
(Block-1/Block-2 low-rank planting + special columns) run on a permuted dead-word layout —
not a free transform.

## 7. Files

| file | role |
| --- | --- |
| `deadword_loader.py` | reusable dead-word-aware compiler/checker |
| `v18_pack.txt` | v18 plans (sha256 `0d596bc3…`) |
| `reproduce_v18_and_k14.py` | local reproduction + k14 transplant + coupling feasibility |
| `deadword_relax_local.py` | per-output dead-address relaxation search |
| `kernel/{main.py,kernel-metadata.json,out/*}` | Kaggle v2 COMPLETE record |
| `README.md` | this record |
