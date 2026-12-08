I recovered the batch-12 flag from the frozen V91 words and reconstructed both special columns, including the 31 remaining banks. **The first block was planted, and the special-column decoder is genuinely quadratic.** On column 6, omitting the quadratic cross terms gives 25 wrong banks. On column 8 it gives 24. Including them gives **zero discrepancies on all 76 banks of both columns**.

For a strictly word-preserving improvement, my first choice is **the four 240-Toffoli loaders**. Each already carries two mixed functions that none of its 192 product controls uses. I found a useful starting certificate for all four. **The verified count remains 3,304 Toffolis/pass.** I did not produce a shorter circuit or run a new official Kaggle verification.

I saved the derivations, search procedures, and a runnable audit in the worktree. [Research record](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_v91_fixed_words/README.md) · [Executable audit and candidate checker](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_v91_fixed_words/audit_v91.py)

## 1. Fact A — the exact flag and the 43-plane first block

Number the 13 regular low coordinates in increasing order from 1 to 15, omitting 6 and 8, least significant bit first. Double-center the transition word by XORing away the reference bank and low-0 contributions. This gives 75 independent bank coordinates. Write \(D_f u\in\mathbb F_2^{75}\) for the contraction of the target against output functional \(u\) and low functional \(f\). Write \(C_j f\) for the corresponding contraction of product \(j\), before applying its output mask.

**The first eight output directions can be recovered from the target itself.**

1. Scan all 8,191 nonzero \(f\). Exactly one, **`0x165f`**, has \(\operatorname{rank}D_f<24\). Its rank is 20. Take the four output directions of its kernel.
2. Form the paired map
   \[
   (u,v)\longmapsto D_{\tt 0x069f}u+D_{\tt 0x09fe}v.
   \]
   Its kernel has dimension two. Take **both output components** of each of its two basis vectors.
3. Those four components and the four directions from step 1 are independent. Their span is exactly the eight-dimensional first output subspace: every one of the later plane masks annihilates it.

This recovers the mixed basis without guessing a \(GL(24)\) matrix. It also identifies the four rank-one and two rank-two relations available to seed `G1_CORE`. The author describes choosing block 1 among outputs insensitive to two word slots and jointly using **435 dead words from batches 11 and 12**. Block 1 obtained the four rank-one relations on a common low direction and two paired relations. The 43 planes span 86 cells in an ambient space of 104, giving \(e=18\). The six planted relations explain how the search was biased. An explicit cover and bank-coefficient solve establish the other dimensions. [Author’s construction, versions 19–21](https://www.kaggle.com/code/goodpjw2008/qcc-shorter-chemistry-loaders-lb-33-40293)

**The rank 36 determines the second block once you use the right kernel.** For a prefix \(I\), compute
\[
F_f=\operatorname{span}\{C_jf:j\in I\},\qquad
K_f=\ker\bigl(u\mapsto D_fu\bmod F_f\bigr).
\]
An output can have its \(f\)-column canceled by free prefix fanout **if and only if** it belongs to \(K_f\).

| Prefix | Low functional | Measured result |
|---|---|---|
| First 43 planes | **`0x1aff`** | Seven zero contractions. The other 36 are independent. \(\dim K_f=16\). |
| First 43 planes | Every other nonzero \(f\) | \(\dim K_f=8\), including the already solved first block. |
| First 83 planes | **`0x0fa3`** | The contractions span all 75 bank directions. Every final output is cancelable. |

Thus `0x1aff` is the **unique** direction that extends the first block by eight outputs. The second flag space is exactly \(K_{\tt 0x1aff}\). No coordinate output needs to qualify individually. For each new output, its 36 active fanout bits are uniquely fixed, and the seven products with zero contraction retain one free bit each.

Those seven bits also explain how to construct the next planted constraints. Drop pivot bit 12 after killing `0x1aff`. In the remaining 12 coordinates, contract the seven free products on **`0x47b` and `0x1ef`**. Their contractions span a nine-dimensional bank space \(G\). For the eight residual outputs \(R\), compute
\[
\ker\bigl((a,b)\mapsto R_{\tt 0x47b}a+R_{\tt 0x1ef}b\bmod G\bigr).
\]
Its dimension is four, and the eight output components of its four basis pairs form a basis. Express each paired residual through \(G\), then solve an \(8\times8\) fanout system for each free product. This plants four rank-two relations while preserving the canceled column. The native block dimensions are **86, 81, 83**. They cost **43 planes, 40 planes plus one single, and 41 planes plus one single**. One terminal brings the total to 127 products.

**For a smaller cover, search the first block and its future fanout together.** Fix a trial first flag, eight extension outputs, and \(f_2\). Give each bank a 112-bit target consisting of the \(8\times13\) first-block entries and the eight required \(f_2\) contractions of the extension. For a trial plane with low pair \(y_1,y_2\), first-block mask \(s\), and extension mask \(h\), insert the two columns
\[
\bigl(s\otimes y_i,\ f_2(y_i)h\bigr),\qquad i=1,2.
\]
Containment of all bank rows in the span is an **exact joint feasibility test**. Its expansion coefficients are the bank factors. This is the test I would put inside the plane search before pricing Stage B.

There is a rigorous reason to use a broad search. With the other original contributions frozen, saving one plane within the three k12 blocks requires touching at least **29, 33, and 30 original planes**, respectively. The audit computes this by enumerating the bank-coefficient kernel. Replacing \(r\) original planes with \(r-1\) requires two independent kernel words supported on those \(r\) coordinate pairs. The minimum union of two such supports gives the bound. This leaves `42+39+39` open, but rules out reaching it by a handful of local replacements. [Lower-bound implementation](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_v91_fixed_words/audit_v91.py)

## 2. Fact B — why all the checks vanish

The four selector bits encode **five affinely independent templates** with labels \(1,2,4,8,0\). Every four-bit pattern has a unique representation as an **odd subset** of those five vertices. The fifth barycentric coordinate is \(1+\operatorname{parity}(p)\).

The same allocation occurs in all 20 H8 special columns I examined.

| Banks | Emitted patterns | Interpretation |
|---:|---|---|
| 15 each | `1`, `2`, `4` | Three individually solved template groups |
| 1 | `7` | The odd bank already matched by templates 1, 2, 3 |
| 15 total | `8,11,13,14` | Fourth template plus an even subset of the first three |
| 15 total | Even-parity four-bit patterns | Fifth template plus an even subset of the first four |

For k12 the odd bank is **14 on column 6** and **70 on column 8**. The remaining patterns do not all occur. Column 6 omits `6`. Column 8 omits `3` and `12`. An affine relabeling of `b4.py`’s five disjoint classes could yield at most five patterns, so that routine alone cannot generate this witness.

**The 31-bank completion has a precise product law.** Let \(x_{ji},y_{ji}\) be the two control shifts of product \(j\) at template \(i\), \(a_j(b),b_j(b)\) its base-bank factors, and \(w_j\) its output mask. Fold the within-template product constants and direct readout into \(\kappa_i\), and set
\[
F_b(i)=\kappa_i+\sum_j w_j\bigl(a_j(b)y_{ji}+b_j(b)x_{ji}\bigr).
\]
For an odd subset \(I\), the output shift is
\[
F_b(I)=
\sum_{i\in I}F_b(i)
+\sum_{\substack{i<k\\i,k\in I}}\sum_j
w_j\bigl(x_{ji}y_{jk}+x_{jk}y_{ji}\bigr).
\]
This follows by expanding the product of the two affine control shifts. I fitted each \(\kappa_i\) using just **one representative bank per vertex**. The formula then recovered all 76 banks in each column.

It also gives an actionable solver. Build three lists of consistent 15-bank groups with incremental GF(2) elimination. Join disjoint triples and test candidate odd banks with the displayed formula. To introduce vertex \(r=4,5\), try \(I=\{r\}\cup J\) with \(J\) an even subset of the earlier vertices. There are four choices per bank for group 4 and eight for group 5. **Once the earlier templates are fixed, every polar term containing the new template is linear in its unknown shifts.** Branch over the subset choices, add the resulting rows to an echelon system, and backtrack on inconsistency. Preserve alternative solutions of underdetermined earlier systems. This reconciles the quadratic decoder with the author’s list search and linear solves. [Author’s group-search account](https://www.kaggle.com/code/goodpjw2008/qcc-shorter-chemistry-loaders-lb-33-40293)

**The 46 checks were measured after the author had chosen the words.** I reproduced all six 15-bank systems at all three reported depths. I then restored the four allowed physical word directions at each structurally dead current or predecessor word on those banks. The table gives the number of independent consistency checks left in those class systems.

| Column, pattern | First block | First two blocks | 21-output diagnostic | Native 22-output solve |
|---|---:|---:|---:|---:|
| Frozen words, every class | **14** | **30** | **46** | **59** |
| 6, `1` with historical word freedom | 0 | 2 | 18 | 31 |
| 6, `2` | 2 | 3 | 18 | 31 |
| 6, `4` | 0 | 6 | 22 | 35 |
| 8, `1` | 1 | 7 | 22 | 35 |
| 8, `2` | 6 | 7 | 22 | 35 |
| 8, `4` | 7 | 8 | 22 | 35 |

The **21-output diagnostic** discards both singles and the terminal. The physical solve has **two arbitrary bank corrections per column**: masks 124 and 126 on column 6, masks 125 and 126 on column 8. The opposite single supplies one scalar shift on a known bank vector. This gives 330 rows and rank 271 in the native system.

So the same 15 banks pass the prefix checks because the completed solution projects to every prefix. The other 31 banks use the polar formula. And \(\log_2 {46\choose15}=38.90\), while \(\log_2 {76\choose15}=51.34\). Neither count can be compared to 46 as a success exponent without a distribution on the RHS and the search choices. For batch 12, the author reports 62 dead words across the two columns and 50 and 80 GPU minutes for the historical searches. A fresh strict-word run has fewer degrees of freedom. [Measured systems and generation details](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_v91_fixed_words/README.md)

## 3. Three fixed-word upgrades, in implementation order

I used **zero word changes** literally. All 91,425 words, including the 285 dead words in batch 14, must stay equal to V91. H9 can explain how the incumbent was made. Spending those bits again gives a different deliverable. Batch 14’s position removes a successor dependency, but its emitted words would still change.

| Priority | First experiment | Conditional saving | Assessment for 1–2 hours |
|---|---|---:|---|
| **1** | Free mixed controls in `k=1,5,7,11` | 4/pass if all four reach 95 products, 16/pass at 92, 32/pass at 88, at unchanged decoder cost | Strongest measured starting point. One CPU worker per slot. |
| **2** | Joint flag and plane search on one 213 slot, with k12 as a reproduction control | 4–6/pass for a 213→209–207 success | Exact regular feasibility test. Special-column completion is the main risk. |
| **3** | Three special columns using eight static mixed caches | One per net product removed at the same cache count | Cheap rank rejection. Highest uncertainty for a complete new loader. |

These are conditional gains. The experiments do not establish a positive expected saving or a one-hour success probability.

### 1. Use the two free mixed controls in the 240-Toffoli loaders

For each incoming word, XOR bits 5 and 6. Across the five words this exposes
\[
x_0x_1,\quad x_0x_2,\quad x_1x_2,\quad \mathbf{x_3x_0},\quad \mathbf{x_3x_1}.
\]
The values are identical on forward and reverse traversal. With `lo=3`, \(x_3\) is bank parity. **All 192 incumbent product controls in each of these four loaders have the same centered low profile on even and odd banks.** The last two functions let a control’s odd-bank profile change by any \(d\in D=\langle x_0,x_1\rangle\), for zero new cache Toffolis.

I dropped each product individually and projected the remaining plane columns modulo \(D\). **All 384 deletions retain rank 150**, the full \(5\times30\) quotient. The open problem is now explicit: restore the two missing low directions on both bank parities and emit the resulting high functions.

```text
For each dropped product, keep the other masks and projected low pairs.
Build B from their projected dyads. Compute H = basis(kernel B).
For each bank b solve B z_b = projected_target_b once.

For even and odd banks separately:
    choose the two missing low coefficients of every retained control
    build A from the resulting dyads on those 2 × 30 coordinates
    require target_missing_b + A z_b in image(A H) for every bank
    recover the bank coefficients from these linear solves

Check both parity reference banks, low×low offsets, and the three tail addresses.
Price and schedule the high decoder. Emit only if the total improves.
```

The membership test is necessary and sufficient for the centered rows at fixed lifts. The even and odd lifts can be selected independently because their difference lies in \(D\). For implementation, use a bounded XOR-SAT neighborhood around V91, or enumerate small lift neighborhoods and eliminate bank coefficients exactly. A new decoder is a real cost: the author reports billions of trials constructing the incumbent’s initial high-function basis.

A paid `lo=3` special column is less attractive as the first experiment. Four additional mixed caches give **\(148+P\)**. With 88 regular products there is room for only three extra products to beat 240. Also, \(2R\) is 176–192 for \(R=88\ldots96\). The meaningful streaming test is the suffix demand at a particular cut.

For the `lo=4` alternative, the four group starts have a budget of **149 total products** to reach 231 at 82 caches. I would try `8+8+7+7` first. For **k0**, the incoming word register is zero on the forward pass and supplies none of those five quadratics. Its regular output rank is 30 on the tested four-bit split, but a full standalone low dictionary costs 11 low CCXs. At \(68+11+8=87\) caches it needs **144 total products** for 231.

### 2. Search H8 covers globally and price the singles and terminal immediately

At 82 caches, 209 requires \(P\le127\), 207 requires \(P\le125\), and 201 requires \(P\le119\), **including every single, terminal, and emitted bank correction**. Thus `42+39+39` with two singles and one terminal would give **205**. On \(m=23\), 117 planes with those same extras would give **202**.

Use the joint 112-coordinate test above, recover the second flag by quotient elimination, then price both special columns before accepting a cover. Change the actual special split and the tensor supplied to the H8 search. The local `common.py` hard-codes 7 and 14, whereas V91 k12 uses 6 and 8.

I tested two shortcuts across the family. Every existing word product is independent modulo the free inputs and **all** incumbent cache truth columns, even granting simultaneous access to streamed caches. The product masks are also nonzero and pairwise distinct. That rules out any direct two-products-to-one replacement with all other truth columns frozen, even if the one replacement could compute an arbitrary Boolean function. I also tested all **16 H8 terminal deletions**, freeing plane shifts on each incumbent singleton-pattern class and granting arbitrary bank corrections along the surviving single and terminal masks. **All 96 class systems failed.** Spend the search budget on different plane bank factors, different groups, or a new correction-mask space. [Candidate screens](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_v91_fixed_words/audit_v91.py)

### 3. Break the two-special-column layout with a static rank test

Three special columns do not inherently require twelve caches. Try budgets **`(4,2,2)` or `(3,3,2)`** first. For non-indicator low functions there is an exact optimization for any proposed set of factor controls.

Let \(D_s\) be the bank-by-control matrix of required mixed differences on special column \(s\), after removing realizable pure terms. For \(v\in\mathbb F_2^3\setminus\{0\}\), let \(M_v\) collect caches with that low support. Then
\[
\min \#\mathrm{mixed}
=\min \sum_{v\ne0}\operatorname{rank}M_v,\qquad
D_s=\sum_{v:v_s=1}M_v.
\]
One cache contributes one rank-one bank-by-control matrix. Conversely, a rank factorization of each \(M_v\) constructs the caches. Constrain the bank factors to the legal high dictionary and include required direct readouts as additional columns. Only the four matrices indexed by masks of weight two or three need be chosen; they determine the three singleton matrices. Reject a candidate immediately if a tensor flattening has rank above eight. The current H8 controls already have pooled bank rank **eight** across their two special columns in every slot, so a third column needs redesigned controls or shared structure.

**The proposed early HMR cut fails on unchanged k12.** After product 83, the remaining controls still require **all 82** old directions modulo free inputs and invariant word functions. At cuts 86, 87, 88 the ranks are 81, 80, 78. Even at cut 88, dropping any third regular column leaves bank flattening rank 74 for the whole 39-product tail. With the prefix contributions fixed, at least 37 replacements are needed. Four extra caches there can save at most two products. Likewise, on the original regular split, 64 high caches plus seven high address bits span at most 71 centered bank directions against the required 75.

A different streaming construction remains possible. At each cut, check the projected rank of **future controls, future cache parents, readout, and phase-repair obligations**, then check their chronological availability. HMR frees a wire. A guarded Z/CZ identity must still repay the truth function erased from it.

## Budget and verification

Even the optimistic combination of six H8 slots at 207, four at 201, and all five other slots at 231 totals **3,201/pass**. Crossing 3,200 requires two further savings beyond that combination. Crossing 3,100 requires 102. The evidence supports spending the first hour on the free-parity search; it does not yet support forecasting either family target.

The audit checked the original 15 KMBs on all 1,219 addresses in both directions, with clean workspace and zero phase for **every** measurement outcome. I also removed one guarded CZ in memory and confirmed that the checker detected its unpaid phase. To check a candidate against the pinned words, then run the unmodified official verifier on Kaggle CPU:

```sh
python audit_v91.py "$V91_ZIP" --candidate "$CANDIDATE"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python "$VERIFIERS/dfthcsos/verify.py" "$CANDIDATE" --format kmb
```

`CANDIDATE` is the directory containing the 15 KMBs and the original `submission.npz`. The first command is an exhaustive check for the supported loader gate set. The second supplies the official chemistry metrics, scored resource totals, and default **78,016-shot** result. [Official verifier](/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/dfthcsos/verify.py)