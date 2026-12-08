# Carry-phase rewrites on m565625

**Verified net saving per shot is 0 Toffoli-equivalents. The scored Toffoli-like delta is 0, the T delta is 0, and the projected 36-qubit cost is 59,955.60.** The separate candidate removes 140 HMR instructions and the associated scratch-product computations. The 59,500 target requires a further 12.6556 Toffoli-equivalents per shot.

| Quantity | Change |
|---|---:|
| Expected literal CCX per shot | −34.5 |
| Expected literal CCZ per shot | +34.5 |
| Expected CSWAP per shot | 0 |
| Expected T per shot | 0 |
| Physical instructions | −967 |
| Physical CCX / CCZ / HMR | −141 / +139 / −140 |

The 140 replacements carry exactly the same execution guards as their charged predecessors. Two additional Toffoli-like instructions were guarded by the never-written, initially clear bit b2124. The old and new expected charged counts are both 45,711/32 Toffoli-like gates, 9/2 T gates and 33 other rotations. The phase predicates for those 33 rotations are preserved. The 36-qubit projection uses the supplied parent estimate. There is no measured salt score for this file.

## Reproduce

From this research directory run `python3.12 -B generate.py`. The generator checks the parent digest, proves the local replacements, compares both complete circuits in memory and writes `artifacts/20261202_tgate_carry/invsqrt_phase_leaves.kmx`. The parent SHA-256 is `17d8a2a2bcdc72aea7484135645f1961844e4bf85e7c10aee3500bfe3a3d8803`. The 33,598-line candidate SHA-256 is `6354461e1662688ad1372c62255e9a3a577e5876404498044709f0e283d07856`. All original PC references below count physical lines from zero. The transformation uses zero new classical IDs. The omitted HMR outcomes each have a single private correction read.

## Divider identity implemented at 131 sites

The parent uses a guarded scratch AND to pay a sign. The modified circuit pays it with one guarded CCZ and Clifford gates, with the scratch free throughout the replacement. There are 111 sites in [12040,23750) and 20 sites in [23750,32680).

At 129 sites let the entry data be bits \(u,v,c,d,e\), the incoming guard be \(g\), and the scratch be zero on the enabled path. All polynomial additions in this paragraph are XOR. The two CXs before the original CCX form \(A=u+c\) and \(B=v+u\). After storing \(AB\), the parent adds \(c\) to that scratch. Write \(w=AB+c\). Its guarded Z followed by the conjugated CZ contributes the sign exponent

\[
g\,[w+(d+w)(e+d)] = g\,[d(e+d)+cL+ABL],\qquad L=1+d+e.
\]

The later conjugations restore the scratch to \(AB\). Its HMR sign \(hAB\) cancels the conditional CZ on \(A,B\) for both possible outcomes. If the reset runs on a disabled branch, the scratch is certified clean there as well. In the replacement, Z on \(d\) and CZ on \(d,e\) give \(d(e+d)\). A temporary affine change exposes \(L\). CZ on \(c,L\) and CCZ on \(A,B,L\) pay the other two terms. Reversing the affine changes restores every data wire. At the other two sites, PCs 12555 and 12585, \(A=u+c, B=v+c, w=AB+u\). The proof uses \(uL\) in place of \(cL\).

A Boolean decision diagram proves the scratch preconditions on all measurement histories. It conservatively marks a wire possibly dirty on every possible value-changing write and clears it only on enabled resets. The local verifier checks each literal source and replacement on every assignment to its five data bits, both guard choices and both HMR choices. Conditional resets allow an arbitrary dirty scratch on the disabled path, which is checked separately. Untouched wires pass through identically. All emitted signs agree exactly, and hence agree modulo eight eighth-turns.

## Nine inverse-normalizer rows

At each of b1619 through b1627 let \(a,b\) be the complemented raw pair inside the X sandwich, \(c\) the next unary flag, \(g\) the control bit, and \(h\) the private scratch measurement. The parent writes \(t=gab\) into q35, applies CZ on \(c,t\), then measures \(t\) and applies the guarded correction. Its sign exponent is

\[
ct+ht+ghab=gabc.
\]

One CCZ on \(a,b,c\) under \(g\) implements this sign. Both branches leave q35 clear. A separate exact algebraic-normal-form propagation from the reset at PC 33874 proves the first q35 precondition even with every other wire at that reset arbitrary. Each of the nine local comparisons covers all eight data assignments and both choices of each coin.

An eight-input physical witness for each of these targets, and for b2334, makes every available wire affine while the sign has odd cubic parity. On such a cube a parity-only T circuit needs all seven nonconstant parity types. This rules out a three-T isolated substitution. For b474, b522 and b534 the required signs each increase the quadratic rank on 3,826 legal inputs with the actual gate enabled. The proof in `norm.py` rules out a pure sign from at most three parity T gates plus free diagonal Cliffords on those same wires.

## Carry and forward search

The integer identity is exact for all 32 choices of \(a_0,b_0,c_{in},a_1,b_1\).

\[
4c_1=2(a_1+b_1-s_1)+a_0+b_0+c_{in}-s_0.
\]

When \(c_{in}=0\), three of the corresponding eighth-turn coefficients are odd. Applying it as a circuit also requires the indicated versions of the wires at times when the guard is available. In particular, the b602 gate is PC 12416. Its cubic sign lies outside the same-cut quadratic span on active physical inputs, excluding a same-cut three-parity T repair. The analysis leaves open changes of data schedule that expose the missing operands.

| Parent PC envelope | Guarded CCX | Guarded CCZ |
|---|---:|---:|
| [12040,23750) | 364 | 4 |
| [23750,32680) | 74 | 8 |
| Broader audit [11635,33838) | 438 | 14 |

For the representative 05b row [13468,13995), exact Bellman iteration over 840 reachable states gives 37/4 expected CCX for seven carries plus one terminal CCX. The resulting 41/4 matches independent guard accounting on the parent. The model allows three clean carry slots, adaptive erasure and delayed phase debts. A different arithmetic representation lies outside that bound. The executable certificate is `midrow_pebble.py`.

The census includes guards inherited from PUSH_CONDITION. In the broader audit the one inactive gate is at PC 21249. All 451 other sites executed on the witness set. Their individual value or phase has no free same-cut affine or quadratic substitute, respectively. All 17 b1601–b1617 erasure coefficients also failed the specified 350-PC search for payments using S, Z and CZ. The seven-T b1408 payment resisted a wider search with the first two rows' q2/q27 exposed. On 15,278 legal inputs and 111 candidate parity columns, the search rejected every subset of weight at most six, including 1,177,816 weight-six subsets surviving the parity filter. These bounds apply to the indicated wire and timing choices.

The forward scan covered 566 unconditional CCXs in [904,9139). The nonconsecutive-pair scan examined all 186,966 pairs among 612 forward product events. Five pairs survived the output-direction filter on m565625 and all failed the one-product value test. The same method recovered the previous parent's 6349/6406 pair. The proof assumes the intervening product values are preserved. On m565625, q24 before PC 6541 equals q24 after PC 6921 on all 4,194,304 raw inputs and all transcripts. At the intervening PC 6657 the affine rank of the 36 current wires, the constant, and that saved q24 is 38. A free wire for retaining the saved bit does not follow from the endpoint equality.

Across the entire parent, `unconditional.py` traced the data effect of individually dropping each of the 1,200 syntactically unguarded CCXs through affine operations and resets. In the 28 cases where that difference disappeared within the tracked operations, it reached a non-eighth-turn rotation. The search stops at a nonlinear control or unresolved conditional data update. It gives no global optimality claim.

A joint increment for the first two b1408 rows can save upper-word data gates in isolation. Discarding the retained first carry then leaves an HMR-dependent sign. No phase-correct, cheaper implementation of that fusion entered the artifact.

## Verification record

The generator compared all 36 final wires, the three phase bit planes, and all 33 arbitrary-angle predicates on 4,364 input/transcript pairs, including all-zero, all-one and seeded mixed transcripts. Another 1,024 pairs matched all retained classical IDs as well. By assigning independent fair coins by HMR destination and occurrence, removing a private measurement preserves the distribution of the remaining outcomes. The local proofs establish equivalence for all inputs meeting the proven preconditions. The complete-circuit runs are samples. No official verifier, kickmix import or Kaggle action was used.

Manual audit commands from this directory, in addition to the generator, are `python3.12 -B inverse.py`, `python3.12 -B inverse_increment_bound.py`, `python3.12 -B norm.py`, `python3.12 -B forward.py --extra`, `python3.12 -B forward_pairs.py`, `python3.12 -B unconditional.py` and `python3.12 -B midrow_pebble.py`. All seven exited successfully.
