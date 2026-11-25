# 2026-11-25 invsqrt Wave-4: `src_dq18c` stage dissection + zero-accumulator (`R91`) budget

Role `qcc-invsqrt-arch`, worktree `codex/invsqrt-research`, dir
`experiments/invsqrt/20261125_invsqrt_zeroacc`.

Kernels (private CPU script kernels):
* `qingyu1232/qcc-invsqrt-arch-recon-20261125` **v1 COMPLETE** (source recon, 2.2 MB source tree dumped).
* `qingyu1232/qcc-invsqrt-arch-stage1-20261125` **v1 COMPLETE** 645 s: Path-B microbenchmarks,
  full clean rebuild of the 39Q generator with the generator's own stage tags instrumented,
  official 1-pass over all 3,133,452 x.

No circuit from this turn is a candidate; nothing was submitted.

## 0. What was asked, and the one-line answer

The Wave-4 brief proposed two paths: (A) cut `src_dq18c` 39Q -> 37Q by fan-out
reordering, (B) a clean-slate 40Q quadratic with the `R91` "zero accumulator"
carry discipline, claiming the multiplier can drop from ~2 to ~1 Toffoli per
product bit and C from ~1,787 to <1,523.

Measured answer: **both are closed**. `R91` is a one-debt phase-repair patch
(+29.1 Toffoli saved on the tape), not an adder. The 1,787 already *is* the
one-way (1x) arithmetic cost; a full circuit costs 1,900-3,288. Path B's best
physically impossible variant is C = 2,278 -> score@40Q = 91,120, 50 % above the
40Q break-even 1,523. Path A's width is the digit-recurrence state held across
DIV1/DIV2/H1/MAIN/END; the measured cap price is +163..215 C per wire against a
+29.4 budget.

## 1. Rebuild: exact stage-by-stage decomposition (new)

Same m9dev-off recipe as `20261124_src36` (popped `_fc18m9`, published-file
comparisons skipped). The generator's own `Circ.tags` / `stage_peaks` /
`stage_counts` were printed from `invsqrt_fw_fcpolrun.py` after `build_full`.
Reproduced bit-exactly: final sha256 `e2787831…`, 39 qubits, 24,894 ops,
static 1,500, official 1-pass **PASS 63,074.762, C = 1,617.3016** (55.5 s).

Forward tags (kit op accounting; `peak` = allocator live; `live0` = live at tag):

| stage | ops | Toffoli-like | peak live | live at tag | notes |
|---|---:|---:|---:|---:|---|
| NORM | 586 | 52 | 38 | 26 | 32 CSWAP, ANDC 20 / ANDE 13 |
| ROOT | 696 | 35 | 35 | 26 | 35 ANDC / 35 ANDE |
| CENTRE | 189 | 9 | 36 | 26 | |
| **DIV1** | 1,894 | 125 | **39** | 32 | 113 ANDC, 84 HMR, 12 CCX |
| **DIV2** | 1,882 | 123 | **39** | 31 | 111 ANDC, 84 HMR, 12 CCX |
| **H1** (word un-add) | 1,364 | 88 | **39** | 32 | 83 ANDC; the S5LEND q11-lend block |
| **MAIN** | 2,709 | 185 | **40** | 40 | 157 ANDC, 147 HMR, 28 CCX |
| **END** (`emit_ring`) | 796 | 123 | **40** | 40 | 37 Z_POW (33 rotations + 4 T), 75 CSWAP |
| UNDO (mirror) | 14,835 | 753 | 40 | 40 | 493 ANDC + **155 CANDC** (50 % execute), 434 ANDE |

Totals: forward **740** static Toffolis, UNDO **753** (of which 155 classically
conditioned -> 675.5 expected), static 1,493, expected 1,402.4 (kit model);
P1 + R91 turn that into the final 1,500 / 1,379.88. Per-stage **mean** Toffoli =
static for every forward stage (no conditioned Toffoli there); the only discount
is UNDO's 675.5. Per-stage `mean_T`: only END has Z_POW (33 rotations + 4 T,
official `eps = 2.679e-13`, rotation-eq 239.0); every other stage 0. The 33->28
rotation move (F=27, ratio 0.931) is worth only 194-201 C (vs 239), 38-45 C.

Consequences:

1. The 39/40-wide region is **not** one block: DIV1, DIV2 and H1 each reach 39,
   MAIN and END reach 40 (the relabel removes the 40th wire, live at only 5
   ops). The final 39-wide plateau is the digit-recurrence accumulator plus the
   lent word across all of those stages, i.e. the 2-wire cut must shrink the
   *state*, not a fan-out list.
2. The forward arithmetic is **740** Toffolis. The clean-slate quadratic core's
   forward is 1,787 (stage-2). The tape is cheaper by 2.4x in the *forward*
   alone, before any uncompute accounting.
3. Why END peaks at 40: `emit_ring` starts (`live0`) with the 40-wire lent word
   already live; its lane budget is `min(ep_max, c.cap - c.live)` i.e. exactly
   the spare count. At cap 37 it needs 2 lanes and is given 1
   (`('endpoint lanes', 2, 1)`, `20261125_src_multitemp`): the END peak is not a
   fan-out list that can be reordered, it is the state the endpoint consumes.

## 2. Exact `R91` mechanism (from the shipped source + cfg)

`cfg_b312g.json` ships exactly **one** `r91_splitdebt` entry, `b312`:
`{"hmr": "HMR q38 b{K}", "block": [CCX q12 q13 q29 if b, CZ q12 q14 if b,
PUSH_CONDITION if b], "t_gate": "CCX q11 q29 q33", "g_terms": 8, "h_terms": 2}`.
`invsqrt_fc_s19r91pass.py` finds that HMR, calls
`r91_inv_step_build_exact.py`, which solves on **all 3,133,452 inputs**

    f_b = g(wires live right after the HMR) + h(wires at the later point t)

exactly over GF(2) (g, h degree <= 2, Gauss-Jordan + all-input verification,
`ALIVE`/`DEAD`), then `r91_inv_step_build_patch.py` deletes the coin's repair
span and inserts the Clifford monomials (`Z`, `CZ`, `NEG`) at H and at t.
Effect measured in the pipeline: mean Toffoli 1,408.5 -> **1,379.374** (-29.1),
zero Toffolis added. It is a *phase-debt repayment*, one measured wire; it is
**not** a carry/adder discipline and it cannot touch the 1,106 multiply carries.

## 3. Path B: exact bottom-up budget (measured, not modelled)

Blocks measured with the verifier's kickmix (F=26, same widths as stage 2),
counted forward and under each uncompute discipline:

| block | products | carries | forward | full mirror (2x) | products re-made (C) | all kept, one-way (B) |
|---|---:|---:|---:|---:|---:|---:|
| MUL1 `c1*t` (20-bit c1, nt14) | 189 | 378 | 567 | 1,134 | 756 | 567 |
| MUL2a `c2*t` (14-bit c2) | 105 | 378 | 483 | 966 | 588 | 483 |
| MUL2b `(c2 t)*t` | 103 | 350 | 453 | 906 | 556 | 453 |
| **sum** | **397** | **1,106** | **1,503** | **3,006** | **1,900** | **1,503** |

Real narrow QROM (kickmix `init_lookup`, what a 40Q layout can hold):
8 address bits = **254 ANDs, 30 qubits** (6 bits 62/26q, 7 bits 126/28q).
NORM 230 both directions, CPA 52 both (stage-2 measured). Rotations: 37 slots at
margin 0.25 = 258.0 C; 33 slots = 239.0 C.

| discipline | arith | +table 254 | C (rot 33) | score @36 | @38 | @40 | @42 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A full mirror | 3,288 | 3,542 | **3,781** | 136,116 | 143,678 | 151,240 | 158,802 |
| C products re-made | 2,182 | 2,436 | **2,675** | 96,300 | 101,650 | 107,000 | 112,350 |
| B all kept, one-way | 1,785 | 2,039 | **2,278** | 82,008 | 86,564 | **91,120** | 95,676 |

With the 28-slot (F=27) rotation ladder instead of 33, subtract 38 C: variant B
becomes 2,240 -> 89,600 @40Q, still +47 %.

Break-evens: Q36 1,692.4, Q37 1,646.7, Q38 1,603.4, Q40 1,523.2, Q42 1,450.7.
Even variant B (which needs **468 qubits** for the multiply block alone,
measured, vs a 40Q floor) is 755 C / +50 % above the 40Q break-even. **Path B
cannot beat 60,927 at any Q.** The brief's halving premise double-counted: the
stage-2 multipliers are forward-only, one-way counts; the tape's 1,379.88
already *is* the one-way number over the whole circuit.

## 4. Path A: what the 2-wire cut costs

39Q control C = 1,617.3016. At 37Q the slack is +29.4 C; at 36Q +75.1; 38Q needs
-13.9 (worthless). The stage table shows the width is held by DIV1/DIV2/H1
state (39) and MAIN/END state (40), and the measured re-plan price (623a
`20261125_src_refactor`) is **+214.9 C (39->38), +162.9 C (38->37) with no width
change**, 5-7x the budget per wire. No fan-out reordering of `emit_ring` or
`block23_skipe` can remove state wires; the CZ lists are diagonal and free and
do not change liveness (also measured in `20261125_arch36_split`).

## 5. The only remaining zero-cost idea (next turn)

`R91`'s exact quadratic solver has only ever been used to repay one debt
(`b312`). The same machinery can drop a *width* wire: HMR a wire that is live
across the 39-wide plateau, turn its remaining value uses into classical
controls (free `CX if b`), and repay the phase debt with the all-input
`r91_inv_step_build_exact.py` solution (ALIVE/DEAD, degree <= 2). Cost 0
Toffolis if ALIVE. A 37Q build would score 59,840 (C 1,617.3) or 58,223 at 36Q.
This is a solver run per candidate wire (one all-input simulation each), not a
generator cap change.

## 6. Verification level

* (a) exact stage accounting from the generator's own counters + measured
  kickmix microbenchmarks (products/carries/disciplines/QROM);
* (b) official 1-pass over **all 3,133,452 x** on the rebuilt control (PASS,
  C = 1,617.3016, sha `e2787831…`);
* no (c) 200M run: nothing this turn beats 60,927.56, so the 200M budget was
  correctly not spent.

## 7. Files

`main.py` (kernel), `budget.py` (pure arithmetic, runnable), `summary.json`
(kernel output), `emit.log` (stage table), `artifacts/final_invsqrt.kmb`
(verified control, 218,987 B), `artifacts/emit_invsqrt.kmx`, `artifacts/stage1_stdout.log`.
