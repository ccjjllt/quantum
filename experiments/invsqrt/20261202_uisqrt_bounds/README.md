# Exact bounds for the m428125 square-root windows

## Result

Verified saving is 0.00 Toffoli/shot. The parent is `artifacts/20261201_breakthrough/verify_joint_m428125/invsqrt_joint_m428125.kmx`, SHA-256 `10279a33f611b2c99bb6c6a2a2d09b6f60c9cdb137df3339388cdea06e0cc413`. All indices are zero-based, end-exclusive indices into the physical text, including register declarations. No candidate was installed, packaged or scored.

## Entry support and phase

Replaying the parent prefix on every integer 1 through 3,133,452 reaches exactly the 49 top words `{8} ∪ {16,…,63}`, in little-endian q16 through q21 order. Only the raw input 2 reaches 8. Its data register is 0x080001. Scratch q22, q23, q24, q25, q27, q29, q31, q34 and q35 is zero throughout the entry support. The other five scratch wires q26, q28, q30, q32 and q33 can carry band data. The only outcome-dependent value updates through the cut consist of paired affine gates that cancel for either outcome. The prefix can carry its own phase into the window.

For each of the 49 rows and all 32 choices of b1630 through b1634, the incumbent [898,988) gives identical values on all 36 wires and zero local phase. Each measured AND and its following CZ have identical controls at the correction point, so each independent outcome has zero net phase coefficient. The exhaustive raw-input replay also checks the [0,988) output against that local table with every spectator preserved and the incoming phase carried through. The cubic identity holds even on all 64 mathematical rows. With x and y the input and output of this slice,

`x19 = y19 XOR y21 XOR (y16 AND y17 AND y18).`

The installed inverse ops_45 is [34786,34829). The proposed start index 34740 falls inside the preceding inverse stage. Operations [1791,1819) are the affine completion of the stage-eight arithmetic encoding.

## Lower bound model

Fix the measurement outcomes of a basis-preserving KMX computation. An X, CX or SWAP changes the affine representation, and HMR gives a zero reset on the measured wire. Diagonal phase gates do not generate a value function. Each active CCX contributes at most one new Boolean product direction. A CSWAP contributes the single product of its control with the XOR of the swapped wires. Grant arbitrary affine operations and retention of all prior values. A value lower bound in this relaxation applies on each fixed transcript, including circuits with feed-forward and extra clean or parked wires. All witness sets below come from physical raw inputs, and the scripts check the span of the parked wires.

### S1+S2

On raw inputs `t << 10`, 16 ≤ t ≤ 63, the six active wires attain all 48 ordinary states and the other 30 wires are constant. Write I for the span of 1 and the input columns and T for the joint input/output span. Their dimensions on these rows are 7 and 11. Four ANDs would therefore all have to land in T and increase the rank at every step. Exhaustive multiplication of all affine pairs gives 12 qualifying pairs at rank 7, 48 at rank 8, and zero at rank 9. Each of the first two sets represents only one direction modulo the current span. Representatives, with a,b,c the incoming q16,q17,q18, are ab and (a XOR b XOR ab)c. The rank-9 search covers all 130,816 unordered pairs of distinct forms. The original five CCXs attain the bound. The 49th physical row can only strengthen it.

### Forward fused stages

| Window | Physical slice | Witness rows | Exact minimum value-changing Toffoli-like gates |
| --- | --- | ---: | ---: |
| S1+S2 | [898,988) | 48 | 5 |
| S2+S3 | [919,1074) | 192 | 7 |
| S3+S4 | [988,1181) | 768 | 9 |
| S4+S5 | [1074,1309) | 3,072 | 11 |
| S5+S6 | [1181,1458) | 12,288 | 13 |
| S6+S7 | [1309,1628) | 49,152 | 15 |
| S7+S8 | [1458,1791) | 196,608 | 17 |
| S1+S2+S3 | [898,1074) | 192, restricted to 48 | 9 |

For an adjacent pair, let r be the rank gain of T over I. The certificate grants two independent truth columns in T beyond I, making a space W. In any hypothetical K-gate circuit the full generated space A contains T and has at most K−r directions outside T. Granting W for free permits replay of the original circuit, skipping dependent products. Within the first K−r+1 independent products after W there must be a new linear combination in T outside W. This combination has degree at most K−r+2 in W. To see the degree bound, substitute each gate backwards into a square-free Boolean polynomial. Each AND substitution adds at most one to the degree.

For S3+S4 and S4+S5 the degree-four and degree-five spaces respectively contain no such target direction. For the three larger pairs the audit exhibits affine cubes of dimensions 7, 8 and 9 on W. XOR over each cube annihilates every polynomial of degree below its dimension. The resulting target parity vectors have full ranks 6, 7 and 8 on T modulo W. All cube vertices occur on physical input rows. The masks, vertices and row checks are in `audit_windows.py`.

For S2+S3, two more ANDs have the restricted form required for the first new target direction. A parity of their outputs lies either in the quadratic space or in W plus an affine form times a quadratic. This follows by writing the first product as g and expanding the second in g, using g²=g. The audit checks the quadratic space and all 2,046 nonconstant affine forms on W.

For S1+S2+S3 the joint rank is 15, starting at 9. Two input-computable target directions can be granted first and charged against the total rank budget. Fixing the two low bits to 01 makes these directions affine. An eight-product solution would give six products on the remaining 48 rows, where only two dimensions can fall outside T. `audit_s123_forward.py` exhausts 605 first outside directions and 1,495,242 second extensions. A quadratic relaxation admits 1,091, and exact single-product closure eliminates all of them.

These window minima use each specified output interface. They cannot be added to prove the whole 44-gate forward square root optimal.

## Arithmetic and inverse synthesis

On the ordinary normalized subdomain for k stages, let u be the incoming top 2k+2 bits. Undo its top-bit encoding by setting N = u XOR ((u AND 2^(2k)) << 1). Let R = floor(sqrt(N)), t = 2^(k+1)−1−R and b = t mod 2. At the canonical stage cut the high k bits equal t and the low k+2 equal m, where

`N = m + (R+b)^2 − b·2^(k+2).`

For S1 at cut 919 all four result bits are complemented. For S8 the audit applies its affine completion through 1819. The audit checks the identity against every ordinary top word at each stage, including all 196,608 rows at S8. This identity permits direct squaring and lookup-based inverse designs. The exceptional x=2 is handled by physical replay in the entry and window checks.

Two inverse Boolean constructions are reproduced by the control and output masks in `audit_windows.py`.

| Window | Parent cost | Boolean construction | Exact check | HMR obstruction for this construction |
| --- | ---: | ---: | ---: | --- |
| S3+S2+S1 [34700,34829) | 8.50 | 7 products | 192 rows | Joint rank 16. Quadratic reverse closure reaches 11, and adding arbitrary cubic terms then saturating reaches 12. |
| S4+S3 [34616,34786) | 9.00 | 8 products | 768 rows | Joint rank 19. Quadratic reverse closure stops at 13. Even arbitrary cubic terms contribute no further direction there. |

The S3+S2+S1 network uses the repository's existing four-product top-output solution from `artifacts/20261201_breakthrough/uisqrt_mc_sat_v1/uisqrt_mc_sat_results.json` and a three-product low-output network. The S4+S3 masks were found by searching outside the incumbent product span. The audit derives the inputs and desired outputs of both directly from the parent KMX.

Both inverse product counts are tight for the active Boolean value maps. For the triple, a six-product computation would have to stay inside the dimension-15 joint span. Exact single-product closure from the inputs stops at dimension 12. For S4+S3, three of the eight products are independent target directions and give a dimension-14 space W. A seven-product computation could have at most four independent gates left after granting W. Every output would then lie in degree five over W. On the 768 rows, adding the outputs to that degree-five space raises the rank from 715 to 716. A physical zero-transcript replay to 34616 on raw inputs `v << 10`, 256 ≤ v ≤ 1023, gives rank 11 across all 36 wires including the constant, equal to the active input rank.

For the cleanup check, start from the output affine span and adjoin every linear combination of the retained values that can be expressed as a quadratic in the surviving span. Repeat to closure. This models affine rebasing and HMR with arbitrary Z/CZ sign sums, in reverse erase order. Expanding with all cubic polynomials relaxes single-CCZ repayment. Failure certifies the stated obstruction for the specified intermediate span and cleanup model. Wider inverse fusions, alternative intermediate spans, deferred carries and a whole-window radix change remain open.

## Manual verification

Both commands ran in Python 3.12 and exited 0. Truth tables and Gaussian elimination stayed in memory. These are local algebraic checks. No official verifier or Kaggle run was performed, and the three existing salt results apply to the parent.

```sh
../../.venv/bin/python -B experiments/invsqrt/20261202_uisqrt_bounds/audit_windows.py artifacts/20261201_breakthrough/verify_joint_m428125/invsqrt_joint_m428125.kmx
../../.venv/bin/python -B experiments/invsqrt/20261202_uisqrt_bounds/audit_s123_forward.py
```
