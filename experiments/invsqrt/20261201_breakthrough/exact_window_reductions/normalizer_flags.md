# Normalizer scratch and flag erasure

Baseline circuit binary SHA-256 prefix `c04bf1d0`. The audit script reports the full SHA-256 of its KMX input. Numbering starts with the first executable operation at 0.

## Clean scratch at the lane boundaries

The forward odd-lane preprocessing has five literal zeros at entry 614, on q13, q14, q22, q33 and q35. The CCX at 617 consumes q22. Before 621, q13, q14, q33 and q35 are literal zero. Before the first forward odd-lane Fredkin at 677, q14 and q33 are literal zero. Two additional independent affine relations hold both before 677 and directly after 753.

```text
q1 + q3 + q5 + q7 + q9 + q11 + q13 = 0
q1 + q3 + q5 + q15 + q17 + q20 + q34 + q35 = 0
```

Here addition denotes XOR. Undoing each parity into its final named wire yields two further clean coordinates when conjugating the encoded lane. The literal-zero and affine checks used all 4,194,304 assignments to the input register, with zero HMR outcomes. Before 677 the only measurement-conditioned nondiagonal operations are canceled CX/X pairs. The listed affine relations therefore also hold for the other measurement outcomes.

The fifth forward spare can be recovered by postponing ops 614–620. They only write q22, to `(~q19) & (1 + q2 + q34)`, and q22 is not read until 780. Skip the seven gates, use q22 as scratch, restore it to zero, then insert the following directly before the original op 780.

```text
X q19
CX q7 q3
CX q9 q3
CX q11 q3
CX q15 q3
CX q34 q3
CCX q19 q3 q22
CX q34 q3
CX q15 q3
CX q11 q3
CX q9 q3
CX q7 q3
X q19
```

When q19=0, the remaining thermometer flags q23–q31 are also zero. On that control branch, tracking all CXs and selected Fredkins symbolically from 621 to 779 gives the exit parity q3+q7+q9+q11+q15+q34 exactly equal to the entry 1+q2+q34. When q19=1, both versions write zero. The factor identity and q19 restoration also passed direct checks across every 22-bit input. This changes only the location of the existing CCX.

At inverse entry 34878 the literal zeros are q23, q30, q34 and q35. The last baseline occurrence of q30 is `HMR q30 b2060` at 33713. The HMRs at 34778 and 34780 reset q34 and q35. The symmetric CX networks at 34750–59 and 34782–91 restore q23. Let F be the XOR of q32, q33, q28, q26, q29, q25, q31, q27, q22 and q24. The gates at 34761–72 set

```text
q20_new = q20_old + q34
q21_new = 1 + q34 + F + q20_old
```

Hence `1 + F + q20_new + q21_new = 0`. Conjugating the inverse lane with X and CX on q21 gives a fifth effective clean coordinate, independently of the lane data and transcript. Leave q20 alone. Undo this conjugation after restoring the flags.

## Decoder rank

Let `a,b,c,d` be q32, q33, q28 and q26. The decoder creates `ab,ac,bc,abc,ad,bd` on q29, q25, q31, q27, q22 and q24. For exponents 0 through 10 the constant, four input bits and six newly computed monomials evaluate to the 11 independent columns of the subset-zeta matrix (monomial masks 0 through 10). Each CCX can add at most one dimension beyond the existing affine output span. The six-output flag-only decoder requires all six CCXs. Operation 34760 is a seventh CCX. Its value `q23 & q20` adds a dimension beyond the affine span of all 36 physical qubits at that operation in the complete basis-value replay.

## Measurement-conditioned erasure

After 35350 the threshold flags F1 through F10 occupy q32, q33, q28, q26, q29, q25, q31, q27, q22 and q24. On legal inputs,

```text
F1 = 1 + x20 + x21
F(j+1) = F(j) * (1+x[21-2j]) * (1+x[20-2j]),  j=1..9
```

For one block, write A and B for the two already complemented data wires, P for the parent flag, m for the flag HMR outcome and h for the q35 HMR outcome. The scratch stores `mAB`. Its CZ contributes `mABP`, its HMR contributes `hmAB`, and the nested conditional CZ contributes `hmAB` again. Thus the net sign in addition to the flag HMR is exactly `(-1)^(mABP)` for both h. The direct, conditional negative-control CCZ costs the same and can keep the scratch HMR on zero for the original classical transcript. The stock nine blocks use 4.5 Toffolis per shot in expectation.

A lower bound applies to linear rebasing of the flags and immediate ± phase repair after each HMR. Keep the raw data, any linear combinations of surviving flags, and clean or affine scratch between erasures. Fix x21=0 and x0=1, a subcube of legal inputs. F1 is affine and G_i=F_(i+1) has algebraic degree 2i+1, for i=1..9. A product of two threshold predicates equals their deeper predicate. Let m and j be the greatest index represented before and after an erasure. At a depth drop, the erased parity has degree 2m+1. In the surviving physical signals a sign correction using k Toffoli-like gates has degree at most k+2. Indeed, a Z/CZ sign starts at degree at most two, CCZ consumes a gate and starts at three, and backward substitution through a CCX or controlled swap increases monomial degree by at most one. An HMR contributes a linear sign and a zero reset for fixed outcomes. Substituting the surviving signals, a monomial with at least one flag contributes at most 2j+1 raw degree from the product of the flags and at most k+1 from other factors. The resulting degree is at most 2j+k+2, including j=0 for purely raw signals. At least one of the two equally probable HMR branches consequently requires k ≥ 2(m−j)−1 ≥ m−j. The drops telescope from 9 to 0. In this model the mean is at least 4.5 and the original ordering reaches it. The proof covers sign-gate repairs and affine flag rebasing. General syntheses retaining nonlinear helpers or deferring phase debt across boundaries require a separate analysis.

## Manual check

From the invsqrt worktree, run

```sh
../../.venv/bin/python experiments/invsqrt/20261201_breakthrough/exact_window_reductions/audit_normalizer_flags.py artifacts/20261201_breakthrough/exact_window_reductions/baseline_c04bf1d0.kmx
```

The Python 3.12 run exited 0. It checked the 32 local phase truth-table entries, eleven decoder-column ranks, physical wire dependencies on all 22-bit inputs with zero HMR outcomes, and the ten thresholds on every competition input at that transcript. This is a local audit.

## Lower bounds for selector-controlled linear synthesis

For fixed exponent e an s15-style gate implements a linear data transfer. Its one nonlinear operation is a rank-one update selected by a Boolean function of e. A Fredkin also has this form because its difference from the identity on its two data wires is rank one. Mark each of k gates with the binary value of its selector in class e, obtaining an activation word c_e. For any e,f, telescoping the enlarged-space transfers gives

```text
rank((M_e − M_f)|V) ≤ HammingDistance(c_e,c_f)
```

on every shared admissible data subspace V. Each term in the telescoping sum contains a rank-zero or rank-one update between common-size matrices. Common embeddings, projections and fixed HMR zero resets do not increase rank. The s15 measurement corrections are diagonal for each transcript. This argument permits arbitrary selector functions, linear basis changes, and clean scratch. It applies to a common gate schedule of selector-times-linear-data updates. A circuit computing new nonlinear data predicates or exploiting coherences outside this model needs another proof.

For the full ten-bit inverse transfer, set `M(x)=(x>>1) ^ (0x2c6*(x&1))`. The ranks of `M^d−I` for d=1 through 10 are 9, 8, 7, 6, 5, 6, 9, 6, 7 and 4. The 55 pair distances among the eleven classes sum to at least 392. A selector separates at most 5×6=30 class pairs. Therefore a single full lane requires at least 14 gates, which the stock circuit attains. Two full lanes considered jointly require at least 27, since the ranks double. This full-map result allows arbitrary ten-bit data at each exponent.

For the restricted inverse domain `U_e={v : M^e(v)<2^min(10,11−e)}`, intersect the domains for class pairs (0,1), (0,2) and (1,2). The three ranks are 9, 8 and 9. One selector separates at most two pairs of a triple, so a single restricted lane still requires at least 13 gates. The support calculation leaves 13 open.

For the forward shift `d→d<<e` in 11 output coordinates, classes 0, 1 and 2 have supported widths 10, 10 and 9. The three pair differences over the common input spaces are injective, since they multiply polynomials by distinct-power binomials. Their ranks are 10, 9 and 9. Thus the complete forward odd-lane transformation including op 617 requires at least 14 gates (stock uses 15). Op 617 supplies the duplicate d0 on q22 only when e=0. Tracing q22 through ops 780–805 gives its eleven-bit output vector `0x58d` in order q22, q34, q17, q20, q15, q7, q9, q11, q5, q1, q3. Removing that supplied term gives pair ranks 9, 8 and 9 for the core with those affine wrappers. More generally the one already computed selector gate distinguishes at most two pairs and accounts for at most two units of the original rank sum. At least 13 further updates are necessary even if that helper is reused. A 14 to 13 saving remains possible in this model. A reduction to 12 further updates is excluded.
