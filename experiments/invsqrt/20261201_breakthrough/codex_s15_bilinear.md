**Problem 1 has exact minimum 13 CCXs.** This holds for InvNorm and FwdNorm odd, allows arbitrary sequential reuse, and is attained with three extra clean ancillas.

**Problem 2 has \(14\le r\le15\).** Thirteen is impossible. I did not settle whether 14 is attainable. I verified a 15-CCX table that uses only the eleventh output wire beyond the ten inputs, and ruled out every 14-gate circuit whose intermediate signals stay in the span of that table. Across the four lanes synthesized independently, the only remaining possible saving is one Toffoli per shot on FwdNorm even.

| Lane | Arbitrary-depth minimum | Verified CCXs | Peak wires beyond 10 inputs | Compiled HMRs | Valid payloads checked |
|---|---:|---:|---:|---:|---:|
| InvNorm, either lane | **13** | 13 | 3 | 6 | 2,047 per lane |
| FwdNorm odd | **13** | 13 | 3 | 6 | 2,048 |
| FwdNorm even | **14 or 15** | 15 | 1, the eleventh output | 0 | 3,070 |

### Why sequential reuse cannot reach 12

Let \(c_e=(f_0(e),\ldots,f_{r-1}(e))\) be the selector word for shift \(e\). Fixing the word makes the circuit linear in the payload. Flipping one selector bit changes one gate value by a single linear form in \(x\). Every downstream gate has a fixed selector, so the output change is a fixed output vector times that form. Its rank is at most one. Telescoping between two selector words gives
\[
d_H(c_e,c_f)\ \ge\ \operatorname{rank}\big((S_e-S_f)|_{W_e\cap W_f}\big).
\]

On the common legal inputs, the difference multiplies the input polynomial by \(t^e+t^f\). The product fits in the specified output width and multiplication is injective. Thus the rank equals the common input width.

| Problem | \(d_{01}\) at least | \(d_{02}\) at least | \(d_{12}\) at least | Sum |
|---|---:|---:|---:|---:|
| 1 | 9 | 8 | 8 | 25 |
| 2 | 10 | 9 | 9 | 28 |

Each binary selector contributes either zero or two to the perimeter of this triangle. Therefore \(2r\ge25\) for Problem 1 and \(2r\ge28\) for Problem 2, regardless of depth or scratch space. At 14 gates for Problem 2, **every selector must be nonconstant on shifts \(0,1,2\)**. Exactly five selectors isolate shift 0, five isolate shift 1, and four isolate shift 2, counting complementary masks as the same split.

### Verified tables

Both tuples are already in execution order. The first works unchanged for all three 10-output lanes. Every selector has bits 9 and 10 equal to zero, so FwdNorm odd uses the same transfer at \(e=10\) as at \(e=9\). On the legal input \(x_0\), that transfer gives \(y_9=x_0\).

```python
ALG_10 = (
    [
        (292, 877), (438, 731), (5, 8), (146, 438),
        (170, 102), (341, 511), (409, 33109), (3, 5),
        (1, 1), (204, 295082), (6, 414820), (14, 149095),
        (3, 3276807),
    ],
    [
        262144, 4194304, 1441792, 2101248, 6380720,
        8108410, 1982532, 2183202, 7183454, 3832333,
    ],
)
```

The second tuple expresses the baseline even-lane transfer entirely in CCX form. Its products are ordered `out_0` through `out_10`, including both boundary coefficients.

```python
ALG_EVEN_15 = (
    [
        (1, 1), (1170, 731), (1462, 2925), (292, 4827),
        (682, 819), (682, 204), (1638, 49493), (1228, 49834),
        (924, 99), (1717, 262309), (1453, 786729),
        (726, 262738), (858, 3670115), (198, 5505189),
        (462, 3146520),
    ],
    [
        1024, 26835243, 12217644, 27847852, 24488348,
        30314629, 33388905, 27946020, 24439949, 5614476,
        21402625,
    ],
)
```

I checked the tuples on all 55, 56, and 65 legal input basis columns respectively. I then ran `compile_lane` in memory and checked its emitted operations on every payload counted in the table, including output values, restoration of flags and scratch, and cancellation of every HMR outcome’s phase coefficient. These are local lane checks. No files were written.

### Two obstructions for a 14-gate even lane

**Depth one requires at least 16 gates.** On shifts \(0,1,2,3\), the six pairwise difference ranks sum to \(10+9+9+8+8+8=52\). The XOR of all four maps has rank 8 on their common eight inputs, since it multiplies by \(1+t+t^2+t^3\). A depth-one gate contributes to at most four of these seven differences. Hence \(4r\ge60\). At \(r=15\), all seven inequalities would be tight, forcing the Hamming triangle on shifts \(0,2,3\) to have perimeter \(9+8+8=25\), which is impossible. A 14-gate construction therefore needs genuine reuse of earlier products.

**A 14-gate circuit must introduce a signal outside the baseline signal space.** Represent each signal by its truth vector on the 65 legal basis columns. Let \(W\) span the inputs and required outputs, and \(U\) span the inputs and all products of `ALG_EVEN_15`. I obtained \(\dim W=20\) and \(\dim U=25\). A 14-gate solution staying in \(U\) would fit inside one of the **31** dimension-24 subspaces \(H\) with \(W\subset H\subset U\).

I checked all 31. For each \(H\), I started with the input span \(V\) and repeatedly added \((mV)\cap H\) for every selector mask \(m\), until the span stopped growing. This allows arbitrary operands, selectors, gate orders, and depth inside \(H\). **Zero of the 31 closures contained all outputs.** The largest reached dimension 22. As a control, the same calculation on the full \(U\) reached dimension 25 and recovered every output.

That leaves a precise target for the unresolved case: a 14-gate cascaded even-lane circuit with the forced \(5/5/4\) selector split and at least one intermediate signal outside the verified 15-gate baseline span.