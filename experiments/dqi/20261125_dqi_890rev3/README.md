# `20261125_dqi_890rev3` — Turn 4 / 2C: 890Q reverse E-line build attempt

**Verdict: no candidate was built. The 900Q `13_decoder_return` transplant is impossible:
on the exact same 1,024 DQI shots, 0 of the 60 nontrivial 900Q work bits is an affine
GF(2) function of the 890Q post-scan state (stage-10 entry), and only 1/60 at the stage-13
entry, and that one is the constant 0. The two syndrome boundaries also differ in ~50 % of
their bits. The 890Q `unfinish` is a genuine fused arithmetic stage: 26/50 work outputs are
linear in the 50 entry bits and 24/50 are nonlinear, while the 13 parked wires are
bit-for-bit unchanged by `unfinish` (no redundant recomputation to copy). The +3,832 T is
1,344 f84 + 714 GF12 + 1,692 fused-other + 99 AND + 25 f25 + 126 f126 of real field-4
recomputation. No mean T ≤ 323,276 candidate exists from the local tools, so no 102,400-shot
verifier was run.**

Verification level: **(a) static census** + **(b) 1,024-shot same-instance state
comparison and 256-shot stage snapshots**. Not (c).

- Kernels (all `qingyu1232`, private CPU, no internet):
  - `qcc-dqi-890rev3-statepair-20261125` **v2** — COMPLETE (0/60 at 900Q stage-13 entry;
    v1 ERROR on a `kickmix.q` metadata cast, no data lost).
  - `qcc-dqi-890rev3-statepair10-20261125` **v1** — COMPLETE (0/60 at 900Q stage-10 entry).
  - `qcc-dqi-890rev3-snap-20261125` **v1** — COMPLETE (four boundaries, 256 shots).
- Baselines: `175a61e3` 890Q, Q=890, static 332,642, mean 327,943.6, cost 309.447e9;
  break-even mean T 323,276 (save 4,668); target ≤ 314,781 (+0.89 % GM) or ≤ 296,178
  (+2.96 % GM).

## 1. Objective 1 — same-shot GF(2) bridge test (DECISIVE NEGATIVE)

`statepair.py` assembles the 890Q prefix to `@enter:unfinish` (79,426,383 ops) and the 900Q
generator prefix through stage 12 (49,977,551 ops), writes the **same 1,024 syndromes and
MBUC masks**, and reads all qubits. `statepair10.py` repeats the 900Q side at
`@enter:10_field_3` (through stage 09).

| boundary | 900Q work bits affine in 890Q state | syndrome-bit mismatches vs 890Q | vs input syndrome (900Q / 890Q) |
|---|---:|---:|---:|
| 900Q `10_field_3` entry | **0 / 60** | 430,558 / 860,160 | 429,777 / 430,725 |
| 900Q `13_decoder_return` entry | **1 / 60** (the one is constant 0) | 429,241 / 860,160 | 429,292 / 430,725 |

The GF(2) solve uses 1,024 equations and 891 variables (1 + 840 S + 50 work), i.e. 133
overdetermined rows; a spurious affine fit has probability ≈ 2⁻¹³³. The work-only map
(51 variables) has the same result. **There is no CX/X bridge from the 890Q state to either
900Q reverse-entry state.** Both circuits transform the syndrome into different bases; the
work states are not even linearly related, so a nonlinear bridge would have to reconstruct
the 900Q algebra — the E-line itself. (Independently, the 900Q `13` needs its 60-wire
register file; the 890Q has 50, so invoking it would also cost Q=900.)

## 2. Objective 2 — snapshots and `unfinish` algebra

`snap890.py` reads all 890 qubits at four boundaries on the same 256 shots:

| boundary | live work wires | zero work wires | distinct / rank |
|---|---:|---:|---:|
| `@enter:finish` | 25 | 25 | 26 / 25 |
| `@enter:scan` (after finish) | 37 | 13 | 38 / 37 |
| `@enter:unfinish` (after scan) | 37 | 13 | 38 / 37 |
| `@enter:unouter` (after unfinish) | 37 | 13 (different set) | 38 / 37 |

- The 13 parked wires (`845 846 847 849 850 859 860 861 866 868 870 884 889`) are **bit-for-bit
  unchanged** by `unfinish`; they are idle through `unfinish`, `unouter` and `unsynthesis`.
- `unfinish` does not write the 13 zero wires (they stay |0> at its exit); they are used by
  `unouter`. The stage's active set is the other 24 wires + the 13 parked (idle).
- The entry→exit map of `unfinish` is linear on **26/50** work bits and nonlinear on **24/50**;
  it cannot be replaced by a CX network.
- `unfinish` premium composition (from `20261125_dqi_890rev2/census890.json`): **1,344 f84 +
  714 GF12 + 1,692 fused-other + 99 AND + 25 f25 + 126 f126 ≈ 3,832 T**. These are
  recomputations of field-4 products that the forward `finish` consumed/erased, **not**
  copies of the parked state (the parked wires are unchanged and no active output equals a
  parked signature).
- `unsynthesis` +9,229 T has the same structure; `unouter` +102 T is already symmetric;
  `unextract` +9,998 T has 0 idle wires.

## 3. Why no prototype / no candidate

The exact algebra exists in the attached sources:
- `alexchilton/uncompute-dqi-port`: the `uncompute` library and the `discovered` DQI circuit
  (`bm.reverse()` journal, `omega`/`omega_restore`, `sweep`, `euclid_inv`; measurement
  demolition + phase fixups, 0-Toffoli erasures).
- `ahmedberatozer/vqcc-v9-components`: `src/dqi_narrow/` (the 889→877 Schur narrowing,
  `convert_v.py`, jet forward/reverse, `unsynthesize`/`unextract` kernels).
- `syed3000/vqcc-own-circuit-portfolio`: D70 generator (different 890Q family).
- local `hw31/`: GF(4096) Euclid/companion toolkit for the 892Q HW-31 line.

But the 890Q tape is a **fused native-KMX implementation** with its own wire layout and gate
schedule; the algebraic journal is not present. A local replacement would have to decode the
fused stage back into BM/omega/sweep operations and re-emit them — the E-line port itself.
The `uncompute` `bm.reverse()` and `omega_restore` are the concrete templates, but porting
them is a multi-turn build, not a one-pass tape edit. Hence no candidate met the
`T ≤ 323,276` gate and no 102,400-shot run was made.

## 4. Next-turn build target (concrete)

1. Map the 890Q stages to the `uncompute` algebra: `extract`≈`bm`/`euclid`,
   `synthesis`≈`omega`, `outer`≈`sweep`, `finish`≈`cleanup`/`unmonicize`,
   `unfinish`≈`unmonicize`/cleanup reverse, `unouter`≈`sweep` reverse,
   `unsynthesis`≈`omega_restore`, `unextract`≈`reverse`/`euclid_inv`.
2. Re-emit `unfinish`, `unouter`, `unsynthesis` with the journaled reverse (measurement
   demolition + recompute only erased values), using the 13 parked wires as scratch and
   restoring them before `unextract`.
3. Target the measured +13,163 T idle-window premium; accept only mean T ≤ 323,276, then
   run the official 102,400-shot verifier at default + 4 salts.
4. Do **not** retry the 900Q `13` transplant: 0/60 at both boundaries, and Q=900 is required
   for its 60-wire file even if a bridge existed.

## 5. Files

| file | content |
|---|---|
| `statepair.py`, `statepair10.py` | same-1,024-shot 890Q/900Q state comparison (stage 13 / stage 10) |
| `snap890.py`, `snap/` | four 256-shot boundary snapshots |
| `analyze_pair.py` | GF(2) affine-map solver |
| `artifacts/pair_analysis.json`, `artifacts/stage10/pair10_analysis.json` | 0/60 and 1/60-constant results |
| `artifacts/sigs890.npz`, `sigs900.npz`, `shots.npz` | packed same-shot state matrices |
| `artifacts/snap/*.npz` | finish/scan/unfinish/unouter snapshots |
| `artifacts/logs/` | kernel logs |

No file > 50 MB was opened locally; all 105 M-op tape work and simulation ran on Kaggle CPU.
