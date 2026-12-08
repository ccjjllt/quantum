**The all-eleven-shift problem remains open.** I found a 14-CCX even circuit that matches the physical baseline on shifts \(0,1,2,3\). Together with the existing odd lane, it gives 27 CCXs jointly on those four shifts. Shift \(4\) supplies an explicit counterexample to extending this circuit by retuning its selectors. I have no verified full-window patch or \(-36.00\) cost saving.

| Selector-controlled circuit | Exact minimum on shifts \(0,1,2,3\) | Bounds on all eleven shifts |
|---|---:|---:|
| Even lane | **14** | **14–15** |
| Odd and even jointly | **27** | **27–28** |

Thus a proof of either larger lower bound must use information beyond the first four shifts.

### Physical domain and scratch

Immediately before zero-based line 637, the five literal-zero wires are **q13, q14, q22, q33, q35**. The swaps after `HMR q16 b14` move several of the earlier zeros. Of these five wires, q22 becomes an even-lane output.

The logical even input wires in ascending coefficient order are `(34,20,17,15,11,7,9,3,5,1)`, with \(x_0=q34\oplus q2\oplus1\). The output order is `(22,34,17,20,15,7,9,11,5,1,3)`, with the corresponding affine correction on q3. Line 829 also performs `CX q31 q2` and belongs to the requested window.

The exact domain is
\[
W_e=\{x\in\mathbb F_2[t]\mid \deg x<\min(10,11-e)\},
\qquad S_e(x)=t^e x.
\]
The widths are **10, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1**, giving 65 basis columns and 3,070 class-tagged payloads. I checked reachability of every one of those payloads using legal raw inputs with q2 fixed to one and the other lane zero at the cut. The KMX text SHA-256 is `90b930f125dc81002ff4aadc5dfd7ffdd39763e3edc319f510265b8f0910800a`. [Baseline KMX](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/artifacts/20261201_breakthrough/exact_window_reductions/baseline_c04bf1d0.kmx)

### Verified four-shift construction

This is the partial circuit in the S15 tuple format. Its selector masks specify classes **0 through 3 only**.

```python
GATES = [
    (10, 3), (10, 12), (10, 48), (10, 192), (2, 768),
    (12, 1026), (12, 2056), (12, 4128), (12, 8320),
    (1, 32769), (9, 99332), (9, 198672), (9, 397376), (9, 270592),
]
OUTPUTS = [
    524288, 33794, 1573889, 100360, 3147780, 200736,
    6295568, 401536, 12591168, 279040, 8405248,
]
COMPILE_ORDER = [0, 5, 9, 1, 6, 10, 2, 7, 11, 3, 8, 12, 4, 13]
```

The in-memory compilation used **14 CCXs, five extra wires including q22, and eight HMRs** with bits `b2180` through `b2187`. I compared all 36 wires against baseline `[637,830)` on all 2,816 even payloads in the four classes, with both values of the q2 offset. Every individual HMR outcome had zero residual phase coefficient. A separate replay matched all 36 wires on all **3,117,069 legal raw inputs** in those classes.

The failure at \(e=4\) is particularly simple. For the legal input \(x=t\), the required output is \(t^5\), encoded as 32. Exhausting all \(2^{14}\) selector words on this datapath produces exactly `{2, 4, 8, 13, 16, 25, 28}`.

### All 55 pairwise bounds admit both budgets

The following are selector **masks**, one integer per gate, with bit \(e\) selecting shift \(e\). Repeated masks belong to distinct gates.

```python
EVEN_14 = [
    156, 236, 426, 430, 886, 970, 1030, 1030, 1206, 1372,
    1554, 1580, 1658, 1754,
]
JOINT_27 = [
    106, 202, 316, 402, 428, 428, 428, 438, 582, 666, 678,
    678, 678, 714, 884, 1052, 1100, 1338, 1338, 1526, 1586,
    1802, 1820, 1950, 2014, 2014, 2026,
]
```

Both schedules satisfy every pairwise rank bound. The joint calculation accounts for the odd lane mapping \(x_0\) to \(y_9\) at **both** \(e=9\) and \(e=10\), so the joint difference rank for that pair is one. The pairwise constraints leave considerable freedom. For example, fixing the first ten even codewords leaves exactly \(2^{14}-10=16{,}374\) choices for the last word.

I also checked all **1,023 nonempty even subsets** for the common-domain XOR ranks. The depth-one selector-parity bound cannot be imposed on a serial circuit. Two selectors can each have even parity on four classes while their product has odd parity.

For a stronger test valid at arbitrary depth, stack the class maps into \(S\) and let a binary matrix \(L\) mix classes. Restrict inputs \(x\) so that both \(x\) and \(Lx\) are legal in each class. Every circuit obeys
\[
\operatorname{rank}\bigl((LS-SL)|_{\mathrm{legal}}\bigr)
\le \sum_j\operatorname{rank}(L D_j-D_j L),
\]
where \(D_j\) is diagonal with gate \(j\)'s selector bits. This follows by telescoping through the circuit. Class-independent linear operations commute with \(L\), and each controlled product has one data direction.

**The same two schedules above survived** every off-diagonal binary \(L\) on every four-class subset, and every such \(L\) on the first five classes. That is \(330\cdot2^{12}+2^{20}=2{,}400{,}256\) tests per schedule. These witnesses establish selector feasibility for those inequalities. The data operands and output directions remain undetermined.

### A stronger requirement on serial reuse

**Any full 14-gate even solution needs at least five gates whose data operand uses an earlier product. A 27-gate joint solution needs at least seven.**

On classes \(0,1,2,3\), sum the six selector distances and add the rank of the four-map XOR. A gate using only original payload data contributes at most four to this sum. A gate reusing a product can contribute at most five, attained only by a two-against-two selector split. With \(r\) gates and \(k\) reusing gates, the sum is therefore at most \(4r+k\).

For even, the six required pair ranks sum to 52 and the four-map XOR has rank 8. The required perimeter on triangle \(0,2,3\) is odd, so the actual pair distances must supply at least one extra unit. Hence \(56+k\ge52+1+8\), giving **\(k\ge5\)**.

For joint, the six pair ranks sum to 98 and the four-map XOR has rank 15. All four required triangle perimeters are odd. One extra unit on an edge repairs only two triangles, so the pair distances must supply at least two extra units. Hence \(108+k\ge98+2+15\), giving **\(k\ge7\)**.

I also ruled out extending the fixed `ALG_10` input/output table with one additional selector-controlled rank-one correction, even allowing fixed linear input and output basis changes and a free linear input bypass. The tight triangle would require core ranks \(10,8,8\) or \(9,9,8\). The table’s invariant output parity excludes rank 10. Across its 8,192 selector settings, I checked all **688,128** ordered candidate triples for the \(9,9,8\) case. Zero attained rank eight on the third edge.

All computation stayed in memory. No files were written, `kickmix` was never imported, and the official verifier was never run.