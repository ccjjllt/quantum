**I found no verified strict cost reduction to patch.** Both Target 3 windows are already optimal at **1.5 Toffolis/shot** in the requested gate set. Four CCXs are impossible for Target 2. Five CCXs for Target 2 and a cheaper complete Target 1 circuit remain open.

### Target 1 · `win_11690`

**A CCZ-free replacement must compute at least one intermediate outside the linear span of the original circuit’s AND results and inputs.** This rules out removing the conditional CCZ solely by changing the linear gates, HMR order, or assignment of exit debts.

I checked this on all 95 care rows. Let \(S\) be the span of the constant, seven input columns, and twelve original AND-result columns. Its dimension is 20. Starting with the span \(C\) of the constant and final outputs, I iterated

\[
C \leftarrow S\cap\bigl(Q(C)+\operatorname{span}(D_{534},D_{535},D_{536})\bigr).
\]

Here \(Q(C)\) includes all linear terms and pairwise products. This is a necessary backward check. Reversing a CCX adds a product of surviving controls. Reversing an HMR requires its measured value to be accounted for by subsequent phase corrections and the allowed exit debts. The dimensions were **8 → 10 → 11 → 12 → 12**. The input columns for **q22, q27, and q34** remained outside the fixed point. A separate search found 2,407 six-AND Stage 2 value constructions in the family examined. Every one failed a necessary cleanup check.

**One patching detail changes after the final SWAP.** The external phase tables match these gates on 95/95 rows when emitted on the **final** wires:

```text
Z q18 if b465
Z q21 if b468
Z q22 if b469
```

### Target 2 · `win_21130`

**The minimum for the q34 value is either five or six ANDs.** I checked all **28,790,265** normalized first-two-AND prefixes for a four-AND circuit. Of these, 37,715 passed the necessary cubic-degree check. None admitted two independent final products. For dependent final products, 59 selectors survived the first cofactor check and all 59 failed the opposite cofactor. Fixing the HMR transcript to zero makes this value lower bound apply to the requested KMX circuits as well.

There is also an exact link to Target 1. In the supplied little-endian input orders, map a packed Stage 1 input \(x\) to \(y\) by XORing the following columns indexed by the set bits of \(x\):

```text
[64, 32, 79, 16, 1, 77, 68]
```

This maps the 95 Stage 1 care rows bijectively onto the 95 Target 2 rows, with **`q18_mid(x) == q34(y)` on all 95**, without an output correction. A five-AND value construction for either function therefore transfers to the other. The remaining five-AND case requires a serial final pair with a selector that depends on an earlier nonlinear result.

### Target 3 · both two-Toffoli replacements are impossible

| Phase window | Care rows | Rank of cubic evaluations | Four-dimensional subspaces checked | Matches |
|---|---:|---:|---:|---:|
| `b1262_phase` | 117 | 90 | 200,787 | **0** |
| `b1315_phase` | 111 | 81 | 200,787 | **0** |

Fix the external control to 1 and all internal HMR outcomes to zero. With at most two CCX/CCZ gates, the phase modulo cubics is either zero or one product of four linear forms. For example, two dependent CCXs can be normalized to \(t=ab\) and \(s=(t+c)d\). The quartic contribution from a free quadratic phase \(sM+\gamma ts\) is then \(abd(M+\gamma c)\). Independent CCXs and a CCX followed by a CCZ also give at most one such product.

Four independent forms spanning the same subspace have the same product modulo cubics. I checked one basis product for **every** four-dimensional subspace of \(\mathbb F_2^8\). Neither target was cubic on its care set, and adding any basis product failed to make it cubic. Failure on this one required transcript excludes an implementation correct on every transcript.

All checks used in-memory Boolean truth columns from the supplied JSON. No files were written, and no full-circuit simulation or official verification was run.