# 2026-11-25 invsqrt Wave-4 Turn 2: R91 solver on the 39-wide plateau — route closed

Role `qcc-invsqrt-arch`, worktree `codex/invsqrt-research`, dir
`experiments/invsqrt/20261125_r91_widthdrop`.

Kernels (private CPU script kernels):
* `qingyu1232/qcc-invsqrt-arch-plateau-20261125` **v3 COMPLETE** (v1 genpatch path error,
  v2 monomial-index `KeyError`; v3 ran): 39-wire tape rebuilt (`emit -> xpair -> relabel`,
  sha-identical circuit family to Turn 1), degree<=2 phase test at `t=t0`/`t=last peak`.
* `qingyu1232/qcc-invsqrt-arch-plateau2-20261125` **v2 COMPLETE**: the decisive
  *value*-repair test (affine in the later wires, the HMR wire excluded) plus the
  phase test at the wire's next write. v1 is superseded: its affine test allowed the
  HMR wire itself as a source, so every candidate came back trivially ALIVE with one
  term; v2 removes that source and is the run quoted below.

Nothing was built and no official run was spent: there is no passing candidate.

## 0. The question and the one-line answer

For every scratch wire live on the 39-wide plateau, is its measurement bit `b`
repairable with degree<=2 GF(2) Cliffords only, at 0 Toffoli? **Phase: yes for all.
Value: no for every non-trivial case.** HMR is an X-basis measurement, so the
returned coin is random, *not* the wire's value; the value is destroyed. A drop is
valid only if (i) the value is never read again, or (ii) it can be re-created later
with affine (X/CX) gates. (i) is false for all 17 scratch wires (all are used in the
UNDO at ops ~24.7-25.0k), and (ii) is **DEAD** for all of them. Route closed.

## 1. Tape and plateau (exact)

`emit -> ghost_early -> xpair -> relabel`: 39 qubits, 25,120 ops. Occupancy model of
`invsqrt_pp_width.py` (nonzero value + touched + whole PUSH block): peak **39** at
3,514 ops, first/last 0..22,282. The 17 scratch wires are q22..q38. Every one is
used after the plateau (last accesses 24.7k-25.0k), so no wire can simply be erased.

## 2. What the R91 test actually is

The shipped solver (`r91_inv_step_build_exact.py`) simulates all 3,133,452 inputs and
solves `f_b = g(H) + h(T)` on GF(2), degree <=2, where `f_b` is the measured wire's
value just before the HMR, H the wires right after it, T the wires at a later op.
`invsqrt_fc_s19r91pass.py` uses it for exactly one coin (`b312`, `HMR q38`, 8 g + 2 h
terms) and the patch replaces that coin's repair span with `Z/CZ/NEG` (saving 29.1
mean Toffoli). It repairs **phase**, not a stored value.

## 3. Measurements (all-input, exact)

Test A (phase, degree<=2): 34 candidates (the two largest write-free intervals of
each scratch wire), at `t=t0` and `t=last peak` (22,282), coins=one. 49/68 **ALIVE**;
every ALIVE re-tested with a random coin seed stays ALIVE. At `t = the wire's next
write` the phase test is **ALIVE 34/34** under coins=one. So the phase debt of every
plateau wire is degree<=2 repayable.

Test B (value, affine = Clifford X/CX only, the HMR wire excluded from the sources):
**DEAD 27/34**, and all 7 ALIVE are trivial or invalid:
* 6 are the `t0=0` interval with `f = 0` (`affine_terms=0`, peak coverage 95-154 ops
  at the very start) — nothing to repair, no width win;
* 1 is q36 at 14,929..15,570 (`affine_terms=2`, 192 peak ops) but the wire is **read
  28 times** inside the span, so HMR would destroy a live value.

The 8 non-trivial zero-read candidates (the only legitimate 0-Toffoli drop class; six
more `t0=0` cases hold `f=0` and have nothing to drop) are q25/q26/q27/q28 at their
two long intervals (661-1,436 peak ops each): **phase ALIVE, value DEAD** for all 8.

| wire | interval | peak ops | reads | phase deg2 | value affine |
|---|---|---|---|---|---|
| q25 | 11658..17055 | 1325 | 0 | ALIVE | **DEAD** |
| q26 | 11449..17054 | 1362 | 0 | ALIVE | **DEAD** |
| q27 | 11240..17053 | 1399 | 0 | ALIVE | **DEAD** |
| q28 | 11031..17052 | 1436 | 0 | ALIVE | **DEAD** |
| q25/q26/q27/q28 | ~6.45k..~8.6k | 661-787 | 0 | ALIVE | **DEAD** |

## 4. Why (the exact obstruction)

A dropped wire must satisfy both:
1. **phase**: the HMR debt `(-1)^{b f}` is repaid by `Z/CZ/NEG if b` -> degree<=2 in
   the live wires. This is universally true here.
2. **value**: the erased `f` must be re-created at its next use with X/CX only, i.e.
   `f` affine in the wires then present. This is **false** for every used wire: the
   solver proves `f` is not degree<=2 in the live wires (a sampled inconsistency is a
   proof on all inputs), so a value repair needs AND ladders (Toffolis), not
   Cliffords. Degree<=2 phase repair is not a value repair: a quadratic *value* needs
   a CCX, only a quadratic *phase* is a CZ.

So the R91 solver alone cannot cut a wire; the missing piece is the value, and the
value's degree is >2 for every candidate. `b312` succeeded precisely because it is a
phase debt with no remaining value use.

## 5. Verification level

(a) exact all-input solver (3,133,452 inputs; coins=one and seeded random) + exact
static plateau census; (b) the reference control remains Turn 1's official 1-pass
PASS 63,074.762 (C = 1,617.3016, sha `e2787831…`). No (c)/(d): no candidate exists,
so the official verifier was correctly not run on a patched file.

## 6. Files

`main.py` (plateau2 kernel), `plateau2.py` + `intervals.py` (local census),
`summary.json` (Test B), `artifacts/summary_phase_v1.json` (Test A t0/last),
`artifacts/summary_phase_t0_tlast.json`, `artifacts/kernel.log`.
