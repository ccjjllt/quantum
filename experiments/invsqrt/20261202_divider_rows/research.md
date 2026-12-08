# 2.25 fewer expected CCXs per shot, 1.375 fewer Toffoli-equivalents per shot

The joint 36-qubit patch saves **49.50 cost** against the specified m428125 circuit. Subtracting the exact expected reduction from the reported three-salt cost of 60,005.10 gives **59,955.60 projected**. The forward edit alone removes one unconditional CCX, worth 36.00 cost. All new results below are local. The only new classical IDs are b2500 and b2501.

| Physical source PCs (half-open) | Original expected CCXs | New expected CCXs | Added expected T-angle gates | Net saving in Toffoli-equivalents/shot |
| --- | ---: | ---: | ---: | ---: |
| [6347,6415) | 7 | 6 | 0 | 1 |
| Five adder bodies in [24498,26711) | 37.75 | 36.50 | 3.50 | 0.375 |
| Combined edited bodies | 44.75 | 42.50 | 3.50 | **1.375** |

Each T-angle gate costs one quarter of a Toffoli-equivalent. The two S-angle endpoint gates are free. Every added rotation has an exact dyadic Clifford or T angle. The calculation keeps the source's general-rotation count and ideal output phases. An official cost for the new binary would also reflect its seeded measurement sample.

## Proof for the two forward carries

All Boolean additions below are XOR. At PC 6347 set f=q7 and c=q34. At PC 6404 of the original set p=q35 and d=q27. The first old top carry is C=f OR c. The middle gates leave the low summand for the second top carry equal to g=1+f+c. The second top carry is D=maj(g,p,d), and the final q7 is s=g+p+d. The original q23 output is O=C+D.

The reachability certificate is **(c,p,d) is neither 000 nor 111**. The full 22-bit prefix realizes both values of f for each of the six remaining triples. On precisely those 12 rows,

    C + D = 1 + f + f*s.

For example, when f=0, the mixed triple gives C+D=1. When f=1, C=1, g=c, and the majority of a mixed triple equals 1+c+p+d, giving C+D=c+p+d=s. Substituting f=1 into the right-hand side also gives s.

The replacement saves f in q23, holds c in q22, computes s on q7, then computes O with a single product f*s. The four following CNOTs into q23 and the X clear its stored f because s+p+d+c+1=f. SWAP delivers O to q23 and returns q34 to zero. HMR releases q22 and q27 with the original c and d coefficients for b277 and b282. The middle three HMRs for b279..b281 sample the same functions as in the source.

Two HMRs on clean q35 draw independent fair outcomes for b2500 and b2501. The BIT_INVERT instructions copy them to the original b278 and b283, initially zero, for every later consumer. With h=b278 and k=b283 the replacement emits h*C+k*C early using C=f+c+f*c. Its final Z emits k*O. Together those terms are exactly h*C+k*D, the original two measurement phases. This preserves the correlation of each outcome with the phase paid by the suffix.

## Proof for the five inverse rows

Write w=u+2v with integer addition, u=q3, v=q4, sampled just before the row body. For each row let c_i be the incoming carry that toggles q3. Both branch schedules produce the same sum, with u'=u XOR c_i and v'=v XOR (u*c_i). In the short schedule q34 holds c_i at the specified insertion PC. In the long schedule the terminal scratch holds t=u*c_i. Its extra Z(t) and CZ(t,v') produce the sign with Boolean exponent t*(1 XOR v')=t*v. This is the overflow o_i of the two-bit increment. The existing external phases, including the conditional samples of the two carries, agree between schedules. The per-row replay below checks the complete bodies.

In integers,

    w_i + c_i - w_(i+1) = 4*o_i.

Between successive row bodies the source flips each of q3 and q4 exactly twice. Hence the same word starts the next increment. With omega=exp(i*pi/4), the product of the five extra signs when b1408=1 is exactly

    omega ** (w_start + c_1 + c_2 + c_3 + c_4 + c_5 - w_end).

The patch implements this phase on the short path, which now runs for both values of b1408. The five carry rotations and two q3 endpoint rotations are T angles. The two q4 endpoint rotations are S angles. All nine execute only for b1408=1, a fair outcome of the unguarded HMR at PC 24480. The exact change in the five-body charge is 37.75 − (36.50 + 3.50/4) = **0.375** per shot.

## Complete KMX patch

All PCs are zero-based physical lines of the original KMX, including its register declarations. Apply edits in descending source order, or use `patch(source_bytes)` from the companion script. The literal text below, together with the listed deletions, specifies every edit.

Replace [6347,6358) with

```text
CX q7 q23
HMR q35 b2500
BIT_INVERT b278 if b2500
HMR q35 b2501
BIT_INVERT b283 if b2501
Z q7 if b278
Z q34 if b278
CZ q7 q34 if b278
Z q7 if b283
Z q34 if b283
CZ q7 q34 if b283
CX q34 q7
X q7
SWAP q22 q34
```

Replace [6404,6415) with

```text
CX q35 q7
CX q27 q7
CCX q23 q7 q34
CX q23 q34
X q34
CX q7 q23
CX q35 q23
CX q27 q23
CX q22 q23
X q23
SWAP q34 q23
HMR q22 b277
HMR q27 b282
Z q23 if b283
```

For each inverse row, delete the one line in the second column and the full half-open interval in the last column. Insert the carry block immediately **before** the PC in the third column.

| Row | Delete PC | Insert carry block before PC | Delete interval |
| --- | ---: | ---: | --- |
| 1 | 24499 | 24585 | [24660,24879) |
| 2 | 24920 | 25008 | [25085,25304) |
| 3 | 25437 | 25530 | [25611,25839) |
| 4 | 25976 | 26060 | [26128,26303) |
| 5 | 26384 | 26468 | [26536,26711) |

Carry block, repeated at all five PCs

```text
PUSH_CONDITION if b1408
Z_POW q34 0.25
POP_CONDITION
```

Insert before PC 24498

```text
PUSH_CONDITION if b1408
Z_POW q3 0.25
Z_POW q4 0.5
POP_CONDITION
```

Insert before PC 26711

```text
PUSH_CONDITION if b1408
Z_POW q3 1.75
Z_POW q4 1.5
POP_CONDITION
```

## Exact verification

Run the standard-library script from the InvSqrt worktree. Its normal entry point constructs the full candidate in memory and prints its digest.

```sh
../../.venv/bin/python experiments/invsqrt/20261202_divider_rows/divider_rows.py
```

- The forward check propagates all **4,194,304** raw inputs to the actual cut. Before it, the only HMR-controlled data-changing gates are nine CX/X sandwiches. The simulator checks their syntax, common target, matching guards, and intervening diagonal gates. Thus one Boolean trajectory per input suffices for every measurement transcript. It checks q22, q23, q35 are clean, the 12-row carry certificate, all 36 outputs, the copies into the suffix's classical IDs, and every sign coefficient b277..b283 separately.
- For the five inverse rows the free local input counts are **11, 14, 15, 15, 15**. Each row exhausts all assignments to those inputs, with arbitrary untouched spectators. For b1408=0 and b1408=1 the numbers of discrete schedules checked are respectively **(2,16), (2,16), (2,16), (1,2), (1,2)**. These choices cover every HMR that can affect a later quantum data operation or a later reset in either schedule. The checker retains all other classical guards as exact Boolean polynomials, specializes only the schedule bits, and compares every remaining monomial coefficient. Each of the three eighth-turn phase planes matches after including the telescoping payments. This includes global sign terms.
- The entry scratch wires for row 1 have unconditional last resets at PCs 24431 (q23), 24317 (q27), 24424 (q30), 24215 (q34) and 24417 (q35). The script checks the actual guard stack and last writes. Each verified row returns its scratch to zero. Exact Boolean-polynomial propagation through the four intervening source intervals proves the next entry preconditions. All classical destinations written inside each row are private to it. The untouched portions therefore compose with the verified edits for arbitrary outcome histories.
- The source SHA-256 is `10279a33f611b2c99bb6c6a2a2d09b6f60c9cdb137df3339388cdea06e0cc413`. The result is **34,565 physical lines**, 36 qubits, SHA-256 `17d8a2a2bcdc72aea7484135645f1961844e4bf85e7c10aee3500bfe3a3d8803`. No kickmix import, official verifier run, or Kaggle submission was performed.

## Other regions inspected

The physical late window [30720,32681) contains 70 unconditional CCXs and 25 single-guard CCXs, or **82.5** expected per shot. The 17 isolated repair blocks on their existing wires have sign degrees 3, 4 and 5 for their respective one-, two- and three-gate costs. This investigation produced no further phase-verified saving on the seven late rows.

For FwdDiv2, q24 just before PC 6535 equals q24 just after PC 6915 on every 22-bit raw input. This equality depends on reachable states. A 36-qubit schedule that uses the identity to remove the four Q4 gates remains open. The b1180 rows were inspected as well. They use changing guards and high addend digits and are outside the proven five-increment identity above. No savings from these regions enter the total.
