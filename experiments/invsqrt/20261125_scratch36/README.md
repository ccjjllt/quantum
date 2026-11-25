# 2026-11-25 invsqrt: clean-slate Q<=36 architectue — measured budget, and why it is closed

Role `qcc-invsqrt-poly`, dir `experiments/invsqrt/20261125_scratch36`.  Kernel
`qingyu1232/qcc-invsqrt-scratch36-20261125` **v1 (design/budget, ERROR after the
sweep: a summary-block `KeyError`, all model numbers in the log) and v2 (measured
stage costs, COMPLETE)**.  No ThemBones code touched; the competition's own
`nr_reference_circuit` row/normalise helpers are used as **measurement** blocks only.

Mission was: a standalone emitter at Q <= 36 (or 35) using (i) the reclaimed x_21
ancilla and (ii) a 192-row (WH0=6) degree-2 core streamed in narrow waves.  This
directory delivers the **architecture validation and the measured Pareto frontier**,
which is the fallback the mission asked for if <= 36Q is infeasible.  It is.

## 1. Full-domain arithmetic (exact, all 3,133,452 inputs)

Uniform 8-wire address = x_norm bits 21..14 (parity + 7 mantissa bits; 192 of 256 rows
reachable), residual t = x_norm bits 13..0 (exact, no input bit dropped), coefficient
words quantised at absolute 2^-F:

| core | fit error a=0 / a=1 | worst `ratio = err/tol` | table rows | mult ANDs (model) |
|---|---|---|---|---|
| WH0=6, deg 2, F=26 | 2^-24.7 / 2^-27.7 | **0.897** | 256 | 702 |
| WH0=6, deg 2, F=28 | 2^-24.7 / 2^-27.7 | 0.651 | 256 | 828 |
| WH0=7, deg 2, F=26 | 2^-27.7 / 2^-30.7 | 0.838 | 512 | 596 |
| WH0=7, deg 2, F=28 | 2^-27.7 / 2^-30.7 | **0.227** | 512 | 710 |
| WH0=5, deg 3, F=26 | 2^-29.0 / 2^-32.9 | 1.107 (fails) | 128 | 998 |

So the piecewise-quadratic core is real and cheap in *precision* terms (a 0.10-0.77
margin instead of the tape's 0.0005), and WH0=6/F=26 is the smallest that passes
(0.897).  That was the easy half.

## 2. Table: the ESOP idea is a dead end (measured)

The coefficients are smooth in the segment index, so I tested emitting each table as
an AND/CNOT ESOP (algebraic normal form over the 8 address bits, one Toffoli per
monomial):

| address | ESOP monomials / ANDs | unary-iteration QROM | tree QROM (no wide mask) |
|---|---|---|---|
| 8 bits (WH0=6) | 552 / **1731** | 255 | 769 |
| 9 bits (WH0=7) | 1120 / **4013** | 511 | ~1800 |

The coefficient *low* bits are erratic in the address (they are the precision!), so the
ANF does not compress: the ESOP is 3-8x worse than a plain QROM.  The team's
solver-built lookup blocks are the right answer, and a unary mask wide enough to make a
QROM cost 255 ANDs is 256 wires, which no 40-wire design can hold - the *narrow* form
costs 769.

## 3. Width floor: Q <= 36 is architecturally impossible

The in-place schedule consumes t left to right and grows the accumulator into the freed
x wires, so at row i the live count is `(22 - i - 1) + (i + W) + exp` and the peak is at
the end of the multiply, when the accumulator spans F+1 bits while only `nt` x wires are
free, plus the binary exponent (5 wires, needed until the shift is undone):

    Q_floor = 22 (x) + 5 (exponent) + max(0, F+1 - nt)
            = 40  (F=26, nt=14)   41  (F=27)   42  (F=28)   38  (F=24, ratio > 1)

Measured confirmation: the reference normalisation block (forward + inverse, unary
flags) is **230 Toffolis and 32 qubits** - i.e. the normalise/unnormalise phase fits
comfortably, the accumulator does not.  The reclaimed x_21 ancilla is worth exactly one
wire (it is inside the 22, usable once `cx(parity, x_21)` zeroes it), which is what
makes 40 rather than 41; it cannot reach 36.

## 4. Measured stage costs, and the frontier

Real kickmix blocks (v2 kernel, `num_toffoli_like`, all at F=26):

| block | what | Toffolis |
|---|---|---|
| NORM | `_normalize` + inverse on 22 x wires, 10 flags | **230** |
| MUL1 | `c1 * t`: 14 rows, `init_and(t_i, c1 bits) -> scratch` + truncated `isub` | **567** |
| MUL2a | `c2 * t` (14-bit c2) | **483** |
| MUL2b | `(c2 t) * t` | **455** |
| CPA | 27-bit carry-propagate add, both directions | **52** |
| table | unary 255 / tree 769 (not built) | 255-769 |
| rotations | 37 slots, `eps = pi*0.25*2^-24/1770/37` = 7.15e-13 -> 27.90 T each | **258.0** |

    arith (measured)                       = 1787
    C = 1787 + table(255..769) + 258       = 2300 .. 2814
    break-even at the achievable Q=40      = 1523

so the clean-slate core is **1.24-1.55x the tape's entire C (1646.7)** before any
routing, and the best score this architecture can reach is

    Q_floor 40 x C 2045 (no table at all) = 81,801   (1.34x worse than 60,927)
    Q_floor 40 x C 2300 (unary table)     = 92,001   (1.51x worse)
    Q_floor 42 x C 2825 (tree table)      = 118,663  (1.95x worse)

The frontier is monotone the wrong way: widening (42 wires, F=28, table tree) always
beats narrowing, so there is no width lever to trade - **no Q makes this design beat
60,927**.

## 5. Where the 1.5x goes (the actionable number)

MUL1's 567 Toffolis for 14 rows covers ~189 product ANDs; the remaining ~378 is the
`isub` adder chain (~27 per row, 2 Toffolis per product bit).  The tape pays ~1 per
product bit because it folds the add into a zero-initialised accumulator and repays the
carries with conditional phases (its "R91 debt" / PUSH_CONDITION machinery).  If the
row adds were free the arithmetic would be ~600 and C ~1100, i.e. **Q=40 -> 44,000, a
28 % win**.  So the whole question is the adder discipline, not the arithmetic, not the
width, and not the table - and that discipline is exactly the ThemBones engineering
already being pursued in `20261125_src_refactor`.

## 6. Verification level

(a) exact full-domain arithmetic over all 3,133,452 inputs + **measured** stage Toffoli
counts from real kickmix blocks.  No full circuit was emitted, no simulator run, no
official verifier run: nothing here is a candidate, and **no .kmb was saved** because
the measured C (2300-2814) is 1.4-1.7x over the break-even at every achievable width.

## 7. Files

- `main.py` — v1 kernel: model + ESOP + width schedule + budget (its numbers are quoted
  from the log in §1-§3).
- `main_stage2.py` — v2 kernel: measured NORM/MUL1/MUL2a/MUL2b/CPA/QROM/rotation costs.
- raw: `.../scratch/opencode/qcc-invsqrt-poly/outputs/scratch36_v{1,2}/{summary.json,*.log}`.
