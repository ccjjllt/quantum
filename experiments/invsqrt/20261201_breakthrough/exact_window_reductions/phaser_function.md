# Exact phaser function

The phaser dump contains executable operations 10540 through 11674, inclusive. The adjacent eleven CXs at 11675–11685 and the X on q33 at 11686 complete the outer unpreparation. The included window has 34 `Z_POW` gates, including the T-angle gate at 11435, and 36 HMR measurements.

The generated `artifacts/20261201_breakthrough/exact_window_reductions/phaser_function.json` gives the exact open-window function in algebraic normal form, with independent Boolean variables for **all 36** entry wires and all HMR outcomes. It lists each final wire, every rotation predicate and its full original exponent, all five classical XOR outputs, and the signed coefficient of each surviving transcript bit. Regenerate it from the three-file audit directory by running `python experiments/invsqrt/20261201_breakthrough/exact_window_reductions/phaser_function.py` in this worktree. The generator also compares the exported expressions to a separate packed-bit evaluation for 256 joint assignments.

## Four rotation groups

These more compact tables use the reachable scratch initialization. Within each group set `e=q20, p=q28` using the physical values at the named low or high subblock entrance. Each row gives the operands **before** the original surrounding X gates. A gate whose table value is `v` applies its original half-turn exponent to `1 xor v`. Bracketed tuples follow the temporal ordering of rotations within the indicated low or high subblock, even where original angles are out of significance order.

| Group | Active data (a,b,c,d,j,k) | Low rotation ops | High rotation ops |
|---|---|---|---|
| I | q31,q3,q7,q11,q26,q34 after prep | 10577,10584,10601,10614,10633,10646 | 10666,10675 |
| II | q25,q2,q6,q10,q14,q35 after prep | 10836,10843,10860,10873,10892,10905 | 10810,10819 |
| III | q25,q2,q6,q10,q14,q35 after midpoint | 10960,10967,10992,10998,11038,11044 | 11084,11097,11113 |
| IV | q31,q3,q7,q11,q26,q34 after midpoint | 11505,11522,11555,11561,11613,11619 | 11435,11472,11480 |

In these tables `+` is XOR. The common high input F is the value of q18 at op 10660, 10804, 11080 or 11391 respectively, after the group's decoded high predicate was formed. At 11391 this is before the CCX that injects q28*q34.

| e,p | I and II low | I and II high |
|---|---|---|
| 0,0 | a,b,d,c,k,j | 0,F |
| 0,1 | a,a,c,b,j,d | F,k |
| 1,0 | a,b,b,a,d,c | k,j |
| 1,1 | a,a,b+c+d,a+b+c,d+j+k,c+d+j | F,F+j+k |

| e,p | III low | III high | IV low | IV high |
|---|---|---|---|---|
| 0,0 | a,b,c,d,j,k | 0,0,F | a,b,c,d,j,k | 0,F,0 |
| 0,1 | a,a,b,c,d,j | 0,F,k | a,a,b,c,d,j | 0,k,F |
| 1,0 | a,b,a,b,c,d | F,k,j | a,b,a,b,c,d | F,j,k |
| 1,1 | a,a,d,a,b,c | F+k,F+j,F+d | a,a,a+c+d,a,c+j+k,c | F+k,j+k+1,j |

Let r=q32, s=q33 and t=q21 **before op 10542**. The four corner indicators are A0=rs, A1=(1+r)s, A2=(1+r)(1+s) and A3=r(1+s). The groups' F values are respectively

- F0 = A0(1+t)+s
- F1 = A1(1+t)+r+s
- F2 = A2(1+t)+r+s+1
- F3 = A3(1+t)+s+1

The low two exponent bits use e=q20 and p=q28. Between I and II the update is `(e,p) -> (e+A0*p, p+A0)`. Between II and III it is `(e,p) -> (e+(r+s)*p, p+r+s)`. Between III and IV update p to p+A3, then add A3 times that **updated** p into e. The composite takes (e,p) to (e+s*p,p+s). The interior gates also use temporary XOR encodings of e,p, restored at these landmarks.

## Guarded signs

The net sign after reducing classical XOR/AND dependencies has 11 transcript coefficients in the JSON. Two of them are b493 times (entry q19 + entry q20*q32), and b496 times entry q18. They vanish on the pinned entry initialization. The complete symbolic result also has coefficients for b291, b474, b501, b513, b514, b519, b520, b525 and b528, without presuming independence between unreachable circuit states. In particular, the value of b517 is b513 OR b514. The Elias patch's nested guards simplify individually, so the b513 and b514 entries in the JSON include the full late patch. Arbitrary-precision half-turn literals are copied verbatim.

## Three-rotation arithmetic and its live-space constraint

The six CCXs beginning at 11080 produce three rotation features. Put F=q18, a=q35, b=q14, c=q10, u=q28, and v=q20 at that entrance. Five scalar products suffice for the three feature functions in unrestricted straight-line arithmetic:

```text
P5 = (u+v)*a
P4 = (u+v)*c
P3 = v*(a+b+c+P4+P5)
P2 = u*(F+a+c+P3+P4)
P1 = v*(F+b+c+P3+P4)
Y0 = P1
Y1 = P2+P5
Y2 = F+P1+P2+P3
```

The baseline also delivers W=F+v*b+(u+v)*c to the b515 HMR and Y2+W to the b514 HMR. The three b291 taps multiply their signs by the parity Y0+Y1+Y2+W. A hypothetical schedule ending in F and Y2+F could restore the sign with a Clifford correction (b291+b514+b515)*(v*b+(u+v)*c). The arithmetic identity alone does not establish a physical 36-qubit replacement. Searches over five-product circuits using Clifford changes of data basis found no schedule meeting the examined live-space and measured-phase constraints. The five-product identity is excluded from the scored savings.
