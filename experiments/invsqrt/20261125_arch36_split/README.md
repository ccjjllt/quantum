# 2026-11-25 invsqrt: the 11 peak cascades — fan-out split / copy elimination test

Kernels:
* `qingyu1232/qcc-invsqrt-arch36-split-20261125` **v1 COMPLETE** — parse the 11
  value-peak cascades, exact ALAP ("compute-late") move test on every live
  scratch wire, build 3 children, width-step each.
* `qingyu1232/qcc-invsqrt-arch36-split2-20261125` **v1 COMPLETE** — the stronger
  zero-cost transform: eliminate the peak's copy wires by *source substitution*
  (`CZ r b` -> `CZ r a`, delete the creating `CX a b`) and width-step.
Code: `split_probe.py`, `substitute_copies.py`.

## 1. What the cascade actually is (and why splitting the CZ list cannot help)

Text of the first cascade (`6b592145`, lines 40396-40430):

```
CX q5 q23 ; CX q5 q22 ; CX q5 q19 ; SWAP q17 q5 ; CX q3 q23 ; CX q2 q29 ; CX q2 q27 ; X q17 ; X q29
PUSH_CONDITION if b837
  CZ q0 q36 ; CZ q1 q36 ; ... ; CZ q35 q36            (17 lines, one HMR bit b837)
POP_CONDITION
CCX q5 q17 q36                                          (q36 recomputed)
```

`CZ` is diagonal: it changes no wire's value, it reads both operands, and it
commutes with every other diagonal gate. Splitting the 17-line list into two
rounds (with or without an HMR between) therefore **cannot change the busy
width at all** — the 17 partners are read once each and are live for their own
reasons. The only wires whose *availability* the cascade could affect are the
temporary `q36` and any snapshot/pre-computed value that is parked across it.
So the coordinator's "fan-out split" was re-expressed in its exact two forms and
both were tested:

* **A. compute-late (ALAP)**: move the creating gate of a parked value to just
  before its first read (pure reorder, 0 gates).
* **B. source substitution**: if `CX a b` leaves `b` holding exactly `a` (b was
  a clean |0> ancilla) and `a` is not written until `b`'s last use, replace `b`
  by `a` at every use and delete the CX — `b` disappears for the whole span.

## 2. Kernel A: measured peak structure and ALAP result

At **each of the 11 peaks exactly 15 scratch wires are live** (22 x wires are
always live), consistent with Q=37. Per peak, 2-7 of those 15 are *parked*
(written before the peak, first read after it); the creator is always a `CX`
copy/accumulation, e.g. `CX q5 q22`, `CX q3 q23`, `CX q9 q28`.

The exact ALAP condition (every control of the creating gate is *not written*
between creation and the new position; target untouched in between) was met for
2-7 wires per peak (e.g. q23 at op 38390 -> 38462, q27 at 38392 -> 38509,
q28 at 38378 -> 38483). Three children were built (one move each, 0 Toffoli) and
width-stepped (`early -> xpair -> relabel`):

```
child0 (q23 move): wires before 37, peak busy 37, labels after 37
child1 (q27 move): wires before 37, peak busy 37, labels after 37
child2 (q28 move): wires before 37, peak busy 37, labels after 37
```

So a single-wire ALAP move does not move the relabelled width: the 37-wide
plateau is reproduced by other ops. No candidate.

## 3. Kernel B: source substitution — exact obstruction (this is the answer)

Full-tape scan for the substitution pattern (b >= 22, b's previous write is a
reset or none, all uses read-only CZ/Z/Z_POW/CX-control/CCX-control, no
self-operand, source unwritten until the last use):

```
copy wires found: 0
```

Quantified (independent local count on the same tape, `CX a b` with `b` written
only after a reset):

| quantity | value |
|---|---|
| CX into a clean ancilla (b >= 22) | **40** |
| of those, single-writer *copies* consumed before any rewrite | **2** |
| fully freeable under substitution (drift 0, read-only uses, no self-operand) | **0** |
| source drift (writes of `a` before `b`'s last use), worst case | **8 writes** (one case: 6 uses, drift 8) |

**The obstruction, stated exactly.** Every wire that looks like a snapshot at a
peak is a snapshot *of a moving accumulator*: `b` is set by `CX a b` precisely
because `a` is written again before `b` is consumed (`q5`, `q3`, `q2`, `q9`,
`q11` are the hot accumulators; e.g. `CX q5 q23` at 38390 with `q5` rewritten
before the 38462 `CZ q21 q23`). Substituting the source is therefore invalid
(`CZ r a` would apply a different phase), and keeping the snapshot is what the
circuit is for. Re-creating the snapshot on demand needs the accumulator's
delta over the gap, whose inputs are dead at the use point — the same GF(2)-span
failure q37_opt measured independently at the longest park (q29, 894 ops).

So on this tape the 37 -> 36 step needs **new gates**, not a split: the peak's
15th wire carries information that exists nowhere else at that instant. This
closes the last zero-cost family; the complete list of closed mechanisms is now
relabel/colouring, affine+1-CCX squeeze, dead/degenerate/cancellation/constant
controls, free HMR measure-and-repay (0/11 peaks), ALAP compute-late (no width
change) and source substitution (0 candidates).

## 4. Why a 36Q circuit can still exist (and what it must do differently)

Nothing above forbids a 36Q circuit; it forbids *deriving* one from this tape for
free. A 36Q layout must not create the 15th value at all, i.e. it must schedule
the accumulator so that at most 14 values are simultaneously materialised. The
budget is real: `36 x C < 60,927` -> mean Toffoli < 1,453.4 with 33 rotations,
i.e. **+46 mean Toffoli** over our 1,406.3 (or 36 x (1,379.9 + 240) = 58,316 on
the cheaper ThemBones arithmetic). The peer's exact 37/36 ratio (same C at 36Q)
suggests a generator that never materialises the 15th value, not a compaction.

## 5. Verification level

(a) exact static analysis of the tape + two build attempts, all width-stepped.
No <=36Q tape was produced, so **no (b)/(c) claim and no .kmb saved**. Reference
numbers unchanged: 37Q baseline official PASS 60,927.56.
