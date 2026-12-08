**Verified saving: 2.25 expected CCXs per shot, or 1.375 Toffoli-equivalents per shot after charging the added T gates.** At 36 qubits that saves **49.50 cost**, projecting **59,955.60** from the reported 60,005.10. The forward edit alone saves 36.00 cost and projects 59,969.10.

[Complete patched KMX](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/artifacts/20261202_divider_rows/invsqrt_joint_divider_rows.kmx) · [Research record and literal patch](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_divider_rows/research.md) · [Pure-Python generator and verification](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_divider_rows/divider_rows.py)

| Edited region | Original CCX/shot | Patched CCX/shot | Added T gates/shot | Net Toffoli-equivalent saving |
|---|---:|---:|---:|---:|
| `02_FwdDiv1 [6347,6415)` | 7 | 6 | 0 | **1.000** |
| Five `06b_InvDiv1_b14` adder bodies | 37.75 | 36.50 | 3.50 | **0.375** |

### Why the forward edit saves one unconditional CCX

At PC 6347 let \(f=q7\) and \(c=q34\). At original PC 6404 let \(p=q35\) and \(d=q27\). The two old top carries are \(C=f\lor c\) and \(D=\operatorname{maj}(1\oplus f\oplus c,p,d)\). The final value on `q7` is \(s=1\oplus f\oplus c\oplus p\oplus d\), and `q23` needs \(C\oplus D\).

The exact prefix establishes that \((c,p,d)\) takes all six mixed triples and never takes `000` or `111`. On those triples, \(C\oplus D=1\) when \(f=0\), and \(C\oplus D=s\) when \(f=1\). Thus a single CCX computes the required output

\[
O=C\oplus D=1\oplus f\oplus fs.
\]

The two original HMR phases are preserved individually. Fresh `b2500` and `b2501` supply the fair outcomes copied into `b278` and `b283`. Writing those outcomes as \(h,k\), the early Clifford gates pay \((h\oplus k)C\), and the final `Z q23 if b283` pays \(kO\). Their sum is exactly \(hC\oplus kD\).

### Why the five inverse rows share one phase correction

Let \(w_i=q3+2q4\) be the integer represented by the top two bits before row \(i\), and let \(c_i\) be the carry entering `q3`. Each row increments this word by \(c_i\) modulo four. The extra sign on the original `b1408=1` path is the overflow \(o_i\), so

\[
4o_i=w_i+c_i-w_{i+1}.
\]

Between rows, each of `q3` and `q4` flips twice. The five intermediate word contributions therefore cancel. With \(\omega=e^{i\pi/4}\), the complete correction is

\[
(-1)^{\sum_i o_i}=\omega^{\,w_1+\sum_i c_i-w_6}.
\]

This lets both branches use the cheaper carry schedule. Its five carry rotations and two `q3` endpoint rotations cost seven T gates when `b1408=1`. The two `q4` endpoint rotations are free Clifford gates. Since `b1408` is fair, the net saving is \(1.25-3.5/4=0.375\) per shot.

### Ready-to-paste KMX edits

All PCs below are **zero-based physical lines of the original m428125 KMX**, including register declarations. Intervals are half-open.

Replace `[6347,6358)` with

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

Replace `[6404,6415)` with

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

Apply these five inverse-row edits using the original PCs.

| Delete single PC | Insert carry block before PC | Delete interval |
|---:|---:|---|
| 24499 | 24585 | `[24660,24879)` |
| 24920 | 25008 | `[25085,25304)` |
| 25437 | 25530 | `[25611,25839)` |
| 25976 | 26060 | `[26128,26303)` |
| 26384 | 26468 | `[26536,26711)` |

Use this carry block at each of the five insertion PCs.

```text
PUSH_CONDITION if b1408
Z_POW q34 0.25
POP_CONDITION
```

Insert before PC `24498`

```text
PUSH_CONDITION if b1408
Z_POW q3 0.25
Z_POW q4 0.5
POP_CONDITION
```

Insert before PC `26711`

```text
PUSH_CONDITION if b1408
Z_POW q3 1.75
Z_POW q4 1.5
POP_CONDITION
```

### Exact local verification

- **Forward divider.** On all **4,194,304** raw 22-bit inputs, all 36 output wires matched and every phase coefficient `b277..b283` matched individually. The check also established that the prefix’s guarded data operations cancel for every measurement transcript.
- **Five inverse rows.** Each row was checked on every assignment to its independent local inputs, for both values of `b1408` and every HMR choice that changes the data schedule. All remaining classical outcomes were retained symbolically. Every output wire matched, every residual classical phase monomial vanished, and the total phase difference was zero modulo eight eighth-turns. The source resets and intervening gates establish the clean-scratch preconditions at all five entries.
- **Other targets.** I found no additional phase-verified reduction for the seven `06d_late` rows, the `b1180` rows, or `03_FwdDiv2`. In Target 3, `q24` before PC 6535 does equal `q24` after PC 6915 on all \(2^{22}\) inputs. A 36-qubit schedule exploiting that equality remains open.

The saved candidate matches the in-memory generator byte for byte. Its SHA-256 is `17d8a2a2bcdc72aea7484135645f1961844e4bf85e7c10aee3500bfe3a3d8803`. Verification used pure Python in memory, without importing `kickmix` or running the official verifier. **59,955.60 is a projection; the new candidate has no measured salt score.**