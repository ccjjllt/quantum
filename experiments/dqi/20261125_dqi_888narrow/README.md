# `20261125_dqi_888narrow` — Turn 2A: can `4b572141` reach `Q ≤ 888` by a v9-style copy/restore?

**Verdict: NO candidate exists. At the true binding instant (generator op 44,000,000 =
`.kmb` 43,945,928) all 60 work values are needed again within 2.96 M ops — 11 of the 12
coldest within 16.9–17.5 k ops — so any recomputation lands inside the 12.09 M-op
900-live window and restores the peak. There is also no redundant 12-wire copy: the 60
work wires have 60 distinct 256-shot value signatures and GF(2) rank 60 at that instant,
and the gate stream has 0 CX-only 12-tuples. The v9 `convert_v.py` technique is a
linear-copy rewiring of the Schur conversion's 12-qubit `lead` word to the existing `ai`
register; `4b572141` has no such word.**

Verification level: **(a) static tape analysis** + **(b) 256-shot state read-out** of the
binding instant. No ≤888Q candidate was built, so no 102,400-shot verifier run and no
submission.

- Kernels (all `qingyu1232`, private CPU script, no internet):
  - `qcc-dqi-888-narrow-static-20261125` **v1** — COMPLETE (copy/tuple census).
  - `qcc-dqi-888-narrow-state-20261125` **v1** — COMPLETE (256-shot signatures at the
    binding instant).
- Baseline: `4b572141…` 900Q, 69,782,188 ops, static T 318,972, mean T 316,131.6,
  cost 305.0416e9. Q=888 break-even mean T = **324,733** (budget **+8,602 T**).
- Prior evidence reused: `../20261125_algo_wordmap/` (binding instants, next-read
  distances), `../20261124_width_profile/` (900-live window 12.09 M ops),
  `../20261125_dqi_890rev/` (Turn 1).

## 1. The binding instant is tighter than a "word" move

`static_probe.py` reproduces the wordmap coordinates exactly (`gen_total 69,836,260 →
69,782,188`) and arms a read-ahead query at generator op **44,000,000**:

| quantity | value |
|---|---:|
| work wires occupied / read-ahead / dead | **60 / 60 / 0** |
| `.kmb` op at query | 43,945,928 |
| 12 coldest next-read distances | **2,961,873**, then 16,881–17,464 (11 wires) |
| median next-read distance | 16,780 ops |
| 900-live window containing this instant | **12.09 M ops** |

A de-residence must remove 12 values at *every* 900-live instant. Here all 60 values are
needed again long before the 12.09 M-op window ends. Freeing the 11 values that return at
~17 k ops restores 48 + 11 = **59** live at the recompute point; only the single wire with
the 2.96 M return (wire **162**) could stay absent for a while, i.e. at most **Q = 899**,
not 888. Wire 162's recompute cone is the stage-03 EEA (90,670 T), **126×** the 702 T/qubit
break-even and 10.5× the whole 8,602 T budget.

## 2. No v9-style redundant copy

`static_probe.py` clusters 12-wire operand tuples (350 tuples, 40 dumped) and records
write kinds. **0 copy candidates**: every tuple has `n_cx_only = 0`; no work wire is
written only by a single CX source, and every tuple's wires carry CCX/X-target writes. The
17 highest-count tuples all have `n_sources = 900` over the tape, i.e. no fixed 12-wire
source set.

`state_probe.py` assembles the generator prefix to op 44,000,000 (43,945,856 `.kmb` ops,
header + selector + stages 02–08 + 1,494,625 lines of stage 09), simulates **256** random
DQI shots with the official kickmix simulator, and reads all 900 qubits. The packed
(900, 256) matrix is `artifacts/sigs.npy`; `analyze_sigs.py` gives:

| test | result |
|---|---|
| distinct signatures among the 60 work wires | **60 / 60** |
| duplicate signature groups (exact copy) | **0** |
| complement-equal pairs (copy with X inversions) | **0** |
| constant work wires | **0** |
| GF(2) rank of the 60×256 work-wire signature matrix | **60** |
| GF(2) rank of all 900×256 | 256 |

An exact copy word would produce 12 signature collisions; a linear (CX) recomputation
would produce a GF(2) dependency. Neither exists. So the binding instant's 60 values are
linearly independent functions of the syndrome on the sampled shots.

## 3. What v9's `convert_v.py` actually does (and why it does not transfer)

The published `ahmedberatozer/vqcc-v9-components` dataset ships `src/dqi_narrow/` and
`convert_v.py`. Its docstring is explicit: the short-Hankel conversion's 12-qubit **lead
(history) word only ever holds `q1 = ai`, the clipped root inverse**, which the root's
pre/post actions already hold in their own `ai` register. The patch:

* uses `ai` directly wherever the lead word was an operand in the root's `m`/`c` ops;
* replaces the gap-swap pivot `p = lead` by the constant 1 (the swap only fires on a
  root-gap chart, where `q1 = 1`), implemented as a CX on bit 0;
* keeps the **same Toffoli count**; the conversion peak goes 879 → 867.

That is a **linear-copy rewiring**, not recomputation: it requires a 12-wire word that is
bit-for-bit a copy of a register held elsewhere. Section 2 shows `4b572141` has no such
word (no exact/complement copy, no GF(2) dependency), so the v9 trick has no target. The
other v9 changes (forward/reverse jet narrowing, 24-scratch division fallback,
undo-synthesis folds) are rewrites of the *SomeJoint/Schur* kernel source; `4b572141`'s
EEA is frozen native KMX with no equivalent source.

## 4. Budget accounting

Q=888 needs 12 values removed; +8,602 mean T total ⇒ **~717 T per removed value** on
average if amortised. The only value with a long absence (wire 162, 2.96 M ops) would need
a recompute worth 90,670 T (the full stage-03 EEA). The other 11 return in ~17 k ops and
cannot be absent at the peak at all. So the achievable local drop is at most one wire
(Q=899, +0.07 % GM), and even that is not clearly global because the 900-live window
contains other instants where wire 162 may be read.

## 5. Recommendation

**Park the `4b572141` Q route.** The binding instant is a 60-value, 138-op-tight point;
Q≤888 requires reordering the EEA reads across the 12.09 M-op window — a new schedule,
not a copy/restore or a word lifetime move. This closes Turn 2A with a measured negative,
consistent with `20261125_algo_wordmap` and `20261124_width_profile`.

If a DQI win is still wanted, the remaining option is the same E-line resynthesis already
identified in Turn 1 (the 890Q reverse is 29,580 CCX larger than tonylica's; a fused
reverse is a full arithmetic rewrite). Otherwise the budget should move to invsqrt/chem.

## 6. Files

| file | content |
|---|---|
| `static_probe.py`, `kernel-metadata.json` | copy/tuple/binding-instant census (`…-888-narrow-static-20261125` v1) |
| `state_probe.py`, `state/` | prefix assembly + 256-shot signature read-out (`…-888-narrow-state-20261125` v1) |
| `analyze_sigs.py` | local signature rank/duplicate analysis |
| `artifacts/static.json` | binding instant 60/60/0, 0 copy candidates, tuples |
| `artifacts/state_meta.json`, `artifacts/sigs.npy` | 900×256 packed signatures |
| `artifacts/signature_analysis.json` | 60 distinct, rank 60, 0 duplicates/complements |
| `artifacts/logs/*.log` | kernel logs |

No file > 50 MB was opened locally; the 44 M-op prefix and simulation ran on Kaggle CPU.
