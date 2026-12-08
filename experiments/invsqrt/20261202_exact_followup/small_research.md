# Small-x bounds and adaptive inverse-normalizer erasure

All offsets are zero-based on the 36-qubit m615625 KMX, SHA-256 `9fb854f82cf5ac48fa6c10a2db549952501b414092e26446eff9779ca005c07d`. The numerical checks in this directory use pure Python and keep candidate instructions in memory.

## Seven nonlinear updates in 03c are necessary

In `[9605,10505)` the parent uses seven CCXs. On the 700 legal inputs x=1..700, let A be the span of the constant and all 36 input wires. Let Q contain every product of two forms in A. Adjoining the 36 output wires raises the dimension of A from 33 to 39 and the dimension of Q from 528 to 534. The six new directions can also be represented by the indicators for x=1, x in {2,3}, x=3, x=4..15, x in {8,14}, and x=14.

Fix the HMR transcript. Every XOR/AND arithmetic circuit that matches these outputs needs at least six independent products modulo A. With exactly six, their combined span with A would equal the input/output span. Its intersection with Q is A by the second rank computation, whereas its first AND is in Q. This excludes six products and proves the seven-product lower bound for the fixed entry/exit value problem. The argument permits affine basis changes and HMR erasures on the fixed physical transcript.

The b474 sign outside the original window is also constrained. On a transcript with b474=1 and 7,741 legal inputs, the signs of all simultaneous Z/CZ taps over cuts 9605..12250 have rank 3072, increasing to 3073 with the required `q18 q3 q0` sign. Over cuts 9605..10742 the 73-dimensional union of affine wire forms yields a quadratic span of dimension 1639 even when products between different cuts are granted. The target raises it to 1640. By the diagonal Clifford plus at-most-three-T sign argument in `../20261202_tgate_carry/norm.py`, this excludes a three-T replacement on the fixed basis path across this interval. These bounds contribute zero to the candidate saving.

## Rank-eight terminal circuit

The arithmetic search in `tail_rank8_search.py` uses the class indicators F1,F4,F6,F8 and three intervals F2 XOR F10, F3 XOR F9 and F5 XOR F7. The compiler expects these intervals on q33,q28,q29, F4,F6,F8 on q26,q25,q27, and F1 on q32. The other original flag wires start clear. The selected class check rows are (0xf0,0x30c,0x50a).

The emitted interval `[34477,34591)` has 4,899 instructions. The four legacy instructions at 34486, 34488, 34490 and 34491 correspond to three predicates that the combined construction pays earlier. The separate `post_norm_payments.py` check covers these predicates. The F10 times q3 sign at 34487 vanishes on the flag domain.

Each state of the search specifies surviving flags and an outstanding sign as eleven class values. It allows free Z and CZ signs, measures a remaining flag or restores a pair with a CCX, and chooses follow-up operations independently for the uniform measurement outcomes. For a surviving affine flag L whose lowest active class is i, the zero predicate for raw bits 20-2i and 21-2i can select class i. The chosen branches require either one such pair or two adjacent pairs. One controlled phase costs one CCZ. With two, the literal circuit computes each pair into a scratch qubit, uses one CCZ, then incurs only HMR and Clifford gates to erase those helpers. The compiler restores all 18 legacy measurement outputs on every branch. It uses fresh branch bits b3070..b3078 and helper outcomes b3100,b3101.

The baseline spends 2,304 charged gates across its 512 main measurement tapes. The replacement spends 3,648, or 7.125 per shot against the original 4.5. This adds 2.625 per shot for erasure. The three-gate decoder saving gives a net reduction of 0.375 per shot when all prepayments and the corresponding shifter are included. This is an instruction-model expectation, not an official score.

The independent literal check covers 524,288 assignments of F1 and every raw wire q2..q19, times all 512 main measurement tapes. All 36 outputs, all legacy classical results and the complete sign matched. Each incoming classical coefficient and each individual use of a helper HMR outcome was an independent symbolic phase coefficient. Every operation in the replacement contributes only sign or basis permutation, so these comparisons cover its phase modulo eight as well. The surviving spectator bits q0,q1,q20,q21 are untouched after the specified prepayments.

```sh
../../.venv/bin/python -B experiments/invsqrt/20261202_exact_followup/small_bounds.py
../../.venv/bin/python -B experiments/invsqrt/20261202_exact_followup/tail_rank8_verify.py
../../.venv/bin/python -B experiments/invsqrt/20261202_exact_followup/tail_compressed.py --prepaid
```

The shorter `tail_compressed.py` applies to the separate one-interval candidate F7 XOR F9. With its b520 prepayment, the erasure penalty is 7/8 and the one-gate decoder gives a net saving of 1/8. Without prepayment these figures are 15/16 and 1/16. The 7/8 branch comparison covers 9,437,184 raw/control/coefficient cases. The two decoder candidates overlap.

