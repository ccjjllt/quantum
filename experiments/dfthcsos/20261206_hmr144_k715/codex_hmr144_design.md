**For \(k=7,1,5\), search for a hyperplane in the span of the 96 existing products that still contains all required output columns and is spanned by realizable products.** A hit gives at most 95 products, with explicit control masks and a linear readout. The 238-CCX result for \(k=11\) motivates this search. It does not establish that any of the other three loaders has a hit.

## 1. What the bank caches eliminate

Let \(H\subseteq\mathbb F_2^{153}\) be the column span of the constant, eight high address bits, and 143 high-only caches, evaluated once per bank. Compute its rank **separately for each loader**. At rank 152, compute the unique nonzero \(h\) satisfying \(h^\top H=0\). An allowed bank profile \(u\) then obeys exactly one constraint, \(h^\top u=0\).

For any 1,219-bit truth column \(y\), the following is an **exact quotient by the available bank functions**:
\[
y\longmapsto
\left(
  (y_{b,\ell}\oplus y_{b,0})_{\ell>0\ \mathrm{occupied}},
  \quad \bigoplus_{b:h_b=1}y_{b,0}
\right).
\]
It leaves \(152\cdot7+2=1066\) within-bank differences and **one parity bit**. Its kernel is precisely the lifted \(H\). You may choose \(\tau=e_{152}\) as a complementary vector **iff** \(h_{152}=1\). The parity check \(h\) itself cannot be a singleton because the constant belongs to \(H\).

Concretely, write two controls as \(s+u,t+v\), where \(s,t\) use the low bits, old-word bits and mixed cache \(c_0\), and \(u,v\in H\). Within bank \(b\),
\[
(s+u_b)(t+v_b)=st+u_b t+v_b s+u_bv_b.
\]
Centering removes the last term from the slot differences. The two middle terms survive, with bank-dependent coefficients. **This is the limit of the decoupling.** The old-word bits and \(c_0\) must be evaluated on the actual occupied slots. There is no reduction to one eight-row truth table, and the bank count alone gives no bound of 94 or 95 products.

For synthesis, let \(F\) be the span of all permitted control columns on the occupied rows, including \(c_0\) and the old words. Write \(g_i=A_iB_i\) for the incumbent products and \(Y_j=\Delta_j\) for the 35 output columns. The concrete interpretation of a “planted super-vector subspace” that you can test is
\[
D=\operatorname{span}\{[Y_j]\}\ \subseteq\
S=\operatorname{span}\{[g_i]\}\ \subseteq\ \mathbb F_2^{1219}/F.
\]
Brackets denote reduction modulo \(F\). Since the old-word columns belong to \(F\), \([\Delta_j]=[\mathrm{new}_j]\). A measured new-word rank of 30 therefore gives **\(\dim D\le30\)** on the forward rows. Measure the quotient rank to get the actual value. The synthesis problem is finding a small collection of *products* spanning \(D\). Neither the quoted phrase nor the 93/1 physical target split identifies maoxin123’s particular subspace or algorithm.

## 2. Exact-first search on Kaggle

Use Python to export packed truth columns and physical operand masks from the lifted IR. Use C99 for elimination. First reconstruct the incumbent’s 35 outputs from \(F\) and its products and require `diff_all == 0`. This catches an old/new convention or bit-order error before the search.

**A. Obtain product coordinates.** Insert a basis of \(F\) into a GF(2) pivot table, then select a maximal independent subset of the 96 actual products modulo \(F\). Let its size be \(r\). If \(r\le95\), refit the 35 readouts immediately. Otherwise \(r=96\). Give the selected products unit coordinates \(e_i\), and reduce each \(Y_j\) to its 96-bit coordinate \(d_j\).

**B. Find whole families of replacement products cheaply.** Fix one candidate left operand \(A\). Compute
\[
U_A=\{[AB]\in S:B\in F\}.
\]
This is a *linear* space all of whose members cost at most one product, since \(AB_1+AB_2=A(B_1+B_2)\). Start with every incumbent left operand, right operand, and within-gate XOR \(A_i+B_i\), deduplicated. Then try pairwise XORs of incumbent operands up to the deadline.

The following is the complete inner elimination. Each pivot record has a truth bitset `x`, a product coordinate `c`, and a right-operand mask `b`.

```text
base = empty pivot table
insert each independent F column f       as (f,   0,   0)
insert each selected original product gi as (gi,  ei,  0)

#pragma omp parallel for schedule(dynamic,1) num_threads(4)
for each left operand A:
    T = private copy of base
    for each physical feature column fj:
        z = (A & fj, 0, unit_bit(j))
        while z.x != 0:
            p = first set bit of z.x
            if T[p] is empty:
                T[p] = z
                break
            z ^= T[p]                    // XOR all three fields
        if z.x == 0 and z.c != 0:
            insert z.c into basis U[A], carrying z.b through every XOR
```

Every dependency found this way gives an actual right operand `z.b` with \([A B]=\texttt{z.c}\). Column elimination finds a basis for the entire family for that \(A\). Forward-only records need **20 `uint64_t` truth limbs, two coordinate limbs, and three operand limbs** for the stated 191 features. Use `__builtin_ctzll` on nonzero limbs. Parallelize over \(A\), with one writer per `U[A]`. Compile on Kaggle with `gcc -O3 -march=native -std=c99 -fopenmp`.

**C. Remove one dimension.** Seek a nonzero 96-bit mask \(\lambda\) such that
\[
\lambda\cdot d_j=0\qquad\text{for every output }j.
\]
Then \(H_\lambda=\ker\lambda\) has dimension 95 and contains \(D\). To enumerate sparse candidates, give coordinate \(i\) the 35-bit signature \(m_i=(d_{0i},\ldots,d_{34i})\). A support \(J\) is valid exactly when \(\bigoplus_{i\in J}m_i=0\). Try zero signatures, equal pairs, triples via a pair-XOR lookup, then disjoint pairs with equal pair-XOR. Follow with seeded combinations of a Gaussian basis of \(\ker D^\top\), taking \(D\) here as the matrix with columns \(d_j\).

For each \(\lambda\):

1. Keep every original \(g_i\) with \(\lambda_i=0\).
2. For each \(U_A\), keep its basis vectors of even \(\lambda\)-parity. If there are odd vectors, choose one odd pivot and XOR it into every **other** odd vector, carrying the right-operand masks. This gives a basis of \(U_A\cap H_\lambda\). Combine witnesses only within the same \(A\).
3. Insert these products into a coordinate basis. As soon as all 35 \(d_j\) reduce to zero, recover the selected actual products. There are at most 95. Recompute each \(Y_j\) from the original truth columns using those products and \(F\), recovering the full readout including its affine part.

The equal-signature case illustrates the gain. If \(m_i=m_j\), the outputs only need the combination \([g_i]+[g_j]\) after retaining the other 94 products. One actual product realizing that combination modulo the survivors finishes the reduction. The hyperplane procedure also handles dependencies involving more than two gates.

**A bank-aware fallback for a promising pair.** This lets both controls change their bank profiles at once. Let \(V=F+\operatorname{span}(\text{94 survivors})\), \(C\) be the full 153-dimensional space of bank constants, and \(w=g_i+g_j\) for an equal-signature pair. Fix nonbank control parts \(s,t\), initially from the span of the dropped gates’ four nonbank operand parts. Solve the linear system
\[
s v+t u=w+st\pmod{V+C},\qquad u,v\in H.
\]
For every solution, \(E=w+(s+u)(t+v)\) lies in \(V+C\). Since \(H\subseteq V\), \(\dim((V+C)/V)\le1\). If it is one, take a linear functional on \(V+C\) with kernel \(V\). Applied to \(E\), it gives **one Boolean quadratic** in the free parameters of the linear solution. Evaluate it at zero, each unit vector, and each pair of unit vectors. If all evaluations are one, it is identically one. Otherwise a zero gives the two operands. This handles the missing bank direction exactly, including the three-slot last bank.

## 3. Dead words, the neighbor, and the emitted circuit

**Option I — exact words.** Prefer a hit with `diff_all == 0` on all \(1219\times35\) bits. Verify the emitted loader on the forward and required reverse traversal, including scratch cleanup and phase behavior. If the interface agrees, **keep \(k+1\) byte-for-byte**. When the lifted product model also holds on reverse inputs, you can stack forward and reverse examples during synthesis. Re-evaluate the old-word features and \(c_0\) on each traversal.

**Option II — strict-dead edits.** First try deleting each incumbent product and fitting each output bit \(j\) on its own care mask \(M_j\). For a broader search, run A–C on the common rows \(\bigcap_j M_j\), then re-evaluate each proposed product on **all rows** and refit each output using its own \(M_j\). Dropping a whole address wherever any word is dead is valid for candidate generation only. Reject any final mismatch outside the supplied strict-dead words or any violation of the `H1_I` constraints.

For every surviving edited table \(W'_k\), emit and check the **pair**:

- Verify \(k\) maps the original incoming words to \(W'_k\), including its required reverse action.
- Feed \(W'_k\) into the original \(k+1\). Re-evaluate its mixed cache and products. Require the **entire original** \(W_{k+1}\) on output, so the change stops there.
- If the original neighbor works in both directions, include that unchanged neighbor in the pair. Otherwise refit its readout against \(W'_k\oplus W_{k+1}\) using its re-evaluated features and products. Verify the reverse mapping \(W_{k+1}\mapsto W'_k\). Reject a failed refit or a pair without a net CCX saving.

Finally, a truth-table hit still needs a physical implementation. Reuse the cache schedule. At each assigned CCX slot, solve for the two controls using the **currently live wires excluding the target**. Two independent affine masks can be exposed by reversible Gaussian elimination on those wires, followed by CCX and the inverse basis change. Check that the final readout can be emitted reversibly and that the original HMR cleanup still works. Score the emitted KMB at \(Q\le128\) with the required phase and rotation counts. A forward fit alone cannot certify these properties.

For a **40-minute total cap**, I would allocate seven minutes of exact search per batch in order \(7,1,5\), four minutes of masked search per unresolved batch, and reserve seven minutes for emission and verification. Enforce one wall-clock deadline across all four threads. The search is exact for each tested family and hyperplane, but it can miss a solution outside the incumbent product span or the sampled operands. No local search or verification was run, and no new 239-CCX result is claimed.