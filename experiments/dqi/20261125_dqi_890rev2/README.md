# `20261125_dqi_890rev2` — Turn 2B: 890Q post-Chien state and the E-line reverse re-synthesis

**Verdict: the 890Q's post-Chien state does NOT structurally prevent a smaller reverse. It
is *richer* in scratch than the 900Q: at entry to the reverse, 37 of the 50 work wires hold
live values and 13 are |0>; and a further 13 live wires are **idle through the whole
`unfinish` + `unouter` + `unsynthesis` span** (they are only read in the final `unextract`).
The reverse premium in that idle-window span is **+13,163 T** (`unfinish` +3,832,
`unouter` +102, `unsynthesis` +9,229), enough for **+0.89 % GM** if a 900Q-style 42-block
re-synthesis uses the 13 parked + 13 zero wires as workspace and restores the parked values
before `unextract`. The remaining `unextract` premium (+9,998 T) has 0 idle wires and needs
a separate plan. No candidate was built: the re-synthesis needs the algebraic schedule,
which is not in the native tape.**

Verification level: **(a) static block/wire census** + **(b) 256-shot post-Chien state
read-out**. No candidate built → no 102,400-shot verifier run.

- Kernels (all `qingyu1232`, private CPU, no internet):
  - `qcc-dqi-890rev2-census-20261125` **v1** — COMPLETE (Toffoli-family census).
  - `qcc-dqi-890rev2-state-20261125` **v1** — COMPLETE (256-shot post-Chien state).
  - `qcc-dqi-890rev2-scratch-20261125` **v1** — COMPLETE (900Q scratch usage).
  - `qcc-dqi-890rev2-timeline-20261125` **v2** — COMPLETE (wire timeline).
  - `qcc-dqi-890rev2-idle-20261125` **v1** — COMPLETE (idle set per reverse stage).
- Baseline: `175a61e3…` Q=890, 105,772,226 ops, static T 332,642, mean 327,943.6,
  cost 309.447e9. Q=890 break-even vs 900Q is mean **T ≤ 323,276** (save **4,668**).

## 1. Post-Chien quantum state (256 shots, entry to `unfinish`)

Prefix = 79,480,528 lines / 79,426,383 `.kmb` ops, simulated with the official kickmix
Simulator on 256 random DQI shots. All 890 qubits read:

| quantity | value |
|---|---:|
| work wires live (nonzero on ≥1 shot) | **37 / 50** |
| work wires exactly |0> on all 256 shots | **13** |
| distinct signatures among the 50 | **38** (the 13 zero wires share one) |
| GF(2) rank of the 50×256 work-wire matrix | **37** |
| syndrome wires | 840, all live |

The 13 zero wires are `q841 q844 q856 q864 q871 q872 q876 q877 q879 q881 q883 q885 q886`.
They are the `unfinish` scratch. The 37 live values are linearly independent: no copy,
no linear relation, so there is no redundancy to remove at the entry.

**Classical E-words:** 4,095 × 12 = **49,140 classical bits** (plus 630,255 total bits in
the circuit). They are the MBUC mask inputs; the reverse reads them heavily (e.g.
`unouter`: 2.50 M `BIT_INVERT`, 320 k `BIT_STORE0`, 331 k `PUSH_CONDITION`; `unextract`:
1.01 M `BIT_INVERT`, 52 k `BIT_STORE0`, 26.7 k `PUSH_CONDITION`). All of this is 0 T and
cannot store quantum intermediates; the reverse's quantum state is exactly the 50 work
wires + 840 syndrome.

## 2. The 13-wire parked set (the actionable structure)

Per-stage idle census over the reverse (`idle890.json`):

| stage | idle work wires |
|---|---:|
| `unfinish` | **13** — `845 846 847 849 850 859 860 861 866 868 870 884 889` |
| `unouter` | **13** — the same set |
| `unsynthesis` | **13** — the same set |
| `unextract` | **0** |

These 13 are **live at the reverse entry** (nonzero) but are not read or written until
`unextract`. They are a parked state, not free wires; borrowing them for the first three
reverse stages requires restoring their values before `unextract`. But the window is huge
(≈ 14 M ops) and the parked set is exactly 12+1 wires.

The other 13 zero wires are the `unfinish` scratch. So the reverse has, in total,
**13 zero scratch + 13 parked-borrowable wires**, more workspace than the 900Q's 10-wire
D16 scratch pool.

## 3. Toffoli anatomy: the 890Q reverse is a fused chain, not a bigger product schedule

| stage | CCX | syndrome-touching CCX | all-work CCX | HMR | CCZ/CSWAP | `other` fused CCX | GF12-eq | dim24-eq |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `unfinish` | 5,584 | 4,696 | 888 | 1,831 | 0 | 1,692 | 20 | 16 |
| `unouter` | 39,305 | 36,984 | 2,321 | 4,033 | 2,250 | 27,864 | 142 | 40 |
| `unsynthesis` | 36,850 | 35,004 | 1,846 | 4,198 | 9 + 216 | 27,670 | 102 | 16 |
| `unextract` | 69,433 | 57,621 | 11,812 | 10,142 | 1,902 + 204 | 63,226 | 11 | 2 |
| **reverse** | **151,172** | **134,305 (88.8 %)** | **16,867** | **20,204** | **4,161 / 420** | **120,452** | **275** | **74** |
| **900Q `13`** | **107,422** | **105,283 (98.0 %)** | **2,139** | **19,645** | **2,093 / 0** | **41,345** | **885** | **138** |

The 890Q reverse is **not** a larger multiplication schedule: it has only 275 GF12-equivalent
blocks against the 900Q's 885. It is a **fused chain**: 120,452 CCX in arbitrary-size
`other` blocks against 41,345, and 16,867 all-work CCX against 2,139. That is the adjoint of
the 890Q's fused forward (`extract` is 56,319 `other` of 61,337), not a re-synthesis.

The 900Q's `13` uses its 10-wire scratch pool in only 6,809/107,422 CCX (6.3 %); the pool's
heavy use is in Chien (`07`: 42,405/73,010 = 58 %). So the 900Q's smaller reverse does not
need a 10-wire pool in the return itself, and the 890Q's 13 zero + 13 parked wires are
enough workspace to attempt the same schedule in the first three stages.

## 4. Can an E-line re-synthesis cut the premium?

The reverse premiums relative to the matching forward stages are:

| stage | forward | reverse | premium |
|---|---:|---:|---:|
| `finish` / `unfinish` | 1,752 | 5,584 | **+3,832** |
| `outer` / `unouter` | 41,453 | 41,555 | **+102** |
| `synthesis` / `unsynthesis` | 27,846 | 37,075 | **+9,229** |
| `extract` / `unextract` | 61,541 | 71,539 | **+9,998** |
| **total** | 132,592 | 155,753 | **+23,161** |

- The **first three stages** (+13,163 T) run entirely inside the 13-wire parked/13-wire zero
  window. A 900Q-style 42-block re-synthesis can use that workspace and restore the parked
  values before `unextract`. The premium is the natural budget.
- `unextract` (+9,998 T) has **0 idle wires**; it is fully active. It needs a different
  treatment (e.g. a schedule that frees wires inside the stage, or a 42-block rewrite that
  uses the 13 zero wires before they are consumed).
- A local HMR/release cut is already closed: 88.8 % of reverse CCX touch syndrome, the
  16,867 all-work CCX are not segment-ending (Turn 1), and the circuit already uses 20,204
  HMR.

Pricing (`R=1.191260465`, Q=890, base T=327,943.6):

| cut | new mean T | cost | GM vs combine-1 |
|---:|---:|---:|---:|
| 4,668 (Q=890 break-even) | 323,275.6 | 305.04e9 | 0.00 % |
| **13,163 (idle-window premium)** | **314,780.6** | **297.03e9** | **+0.89 %** |
| 15,754 (GM 33.6) | 312,189.6 | 294.58e9 | +1.17 % |
| 23,161 (all four premiums) | 304,782.6 | 287.59e9 | +1.98 % |
| 31,766 (match 900Q reverse) | 296,177.6 | 279.47e9 | +2.96 % |

## 5. Verdict and next-turn build target

**The 890Q post-Chien state does not structurally prevent a smaller reverse.** It provides a
13-wire parked set + 13-wire zero scratch, and the first three reverse stages carry +13,163 T
of premium inside that window. The 890Q's extra T is a **fused-schedule artifact**, not a
wire shortage: it has more scratch than the 900Q's 10-wire pool, and the 900Q's `13` uses
only 6.3 % of that pool in the return.

**Turn 2C build target (concrete):**
1. Re-synthesize `unfinish`, `unouter`, `unsynthesis` with the 900Q `13` block grammar
   (42-CCX GF(2^12) multiplies, 126/198/99 blocks) using the 13 zero wires plus the 13
   parked wires as scratch; keep the parked values' restore cone as small as possible.
2. Restore the 13 parked values immediately before `unextract`; measure the restore T.
3. Accept only if total new mean T ≤ 323,276 (break-even) — target ≤ 314,781 for +0.89 % GM.
4. Then attack `unextract` (+9,998 T) separately: it has no idle wires, so it needs an
   intra-stage wire reuse or a 42-block rewrite that consumes the 13 zero wires early.
5. Full verification: 102,400 shots, default + 4 salts, 0/0.

The upper bound of the idle-window route is **+0.89 % GM**; the full reverse match is
**+2.96 % GM**, but that requires `unextract` too.

## 6. Files

| file | content |
|---|---|
| `census890.py` | per-stage Toffoli-family census (`…-census-20261125` v1) |
| `state890.py`, `state/` | post-Chien 256-shot state read-out (`…-state-20261125` v1) |
| `scratch900.py`, `scratch/` | 900Q scratch usage (`…-scratch-20261125` v1) |
| `timeline890.py`, `timeline/` | per-wire scan/unfinish timeline (`…-timeline-20261125` v2) |
| `idle890.py`, `idle/` | idle set per reverse stage (`…-idle-20261125` v1) |
| `artifacts/census890.json` | per-stage CCX families and syndrome/work split |
| `artifacts/state890_meta.json`, `sigs890.npy` | 890×256 packed post-Chien signatures |
| `artifacts/timeline890.json`, `idle890.json` | wire timelines and the 13-wire parked set |
| `artifacts/scratch900.json` | 900Q `13` scratch usage (6.3 %) |
| `artifacts/logs/*.log` | kernel logs |

No file > 50 MB was opened locally; all 105 M-op tape work and simulation ran on Kaggle CPU.
