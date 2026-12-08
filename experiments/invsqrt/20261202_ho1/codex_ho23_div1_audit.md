**The best 36Q target is the 22.71875-TE carry comparator at `[23770,24221)`.** A 12-product replacement on the reachable inputs would save **10.71875 TE/shot**, or **385.875 cost**, using scratch wires already clean at that cut. I wrote a Kaggle CPU solver that emits a complete KMX if it finds such a circuit. **No new saving or salt score was verified.** [Full audit and Kaggle commands](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_joint_row_audit/research.md)

### HO2 and HO2b3

HO2 performs two four-bit additions. If `w` is the incoming q7 and `Y` its final value, the outgoing control is `C = w AND NOT Y`. HO2b3 uses `C` to increment q8…q14, then enters terminal-divider preparation. Its 45 forward CCXs split into **6 for the increment, 26 for four short adders, and 13 for four selectors**. On independent row inputs, all four adders and three selectors already attain their multiplication lower bounds. [Wire-by-wire formulas and phase obligations](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_joint_row_audit/ho.md)

The exact HO2b3 inverse costs **54.96875 TE**. The inverse increment costs 6, the earlier arithmetic and selector work costs 26.25, and reconstructing the discarded control costs 22.71875. That explains the **+9.96875** excess. The four highlighted bits are fair HMR outcomes. `b1179`, `b1262` and `b536` control phase corrections. `b1180` combines with forward coins `b339`, `b332` and `b326` to select three inverse row branches. The window also imports the matching forward carry outcomes and exports `b1407`. [Exact bit definitions, PCs and costs](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_joint_row_audit/ho.md:45)

Two findings narrow the search. The reconstructed function has algebraic degree **14** on its unrestricted 15-bit interface, giving a **13-product lower bound** and a standalone savings ceiling of **9.71875 TE**. A 10-TE win therefore needs reachable-state information, additional physical inputs, or a changed joint representation. Also, on legal input **`x=2`**, the forward control is zero and the inverse needs one. Simply retaining the forward control fails. [Degree proof and counterexample](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_joint_row_audit/ho.md:73)

### DIV1 and DIV2

**DIV1’s matched inverse ends at PC 33023.** Extending it to 33874 adds **43.5 TE** of inverse-root work. The 35 matched rows cost **272 forward and 301.125 inverse**. The fused q31/q25 transition accounts for **26.25** of that **29.125** premium by itself. [All 35 rows and checkpoint recomputes](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_joint_row_audit/div1.md)

| DIV1 inverse interval | Matched forward | Inverse | Excess |
|---|---:|---:|---:|
| `[25806,29649)` | 139 | 160.125 | +21.125 |
| `[29649,31728)` | 81 | 90 | +9 |
| `[31728,33023)` | 52 | 51 | −1 |

That leaves **20.125 TE of matched excess outside the eight late rows**. Using the original endpoint gives 63.625 outside, including the 43.5 from inverse-root work.

The literal DIV2 windows cost **154 forward and 183 inverse**. The 17 arithmetic pairs common to both windows cost **117 and 146.25**, an excess of **29.25**. A repeated full row costs 8 forward and 10.25 inverse. Three POST3 forward rows have their inverses inside the requested DIV2 window, which explains much of POST3’s apparent inverse discount. [DIV2 row pairs and cross-window HMR matches](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_joint_row_audit/div2.md)

### Ranked optimization targets

| Rank | Target | Conditional TE/shot and cost reduction | 36Q feasibility |
|---:|---|---|---|
| 1 | HO reachable-input comparator | **10.71875 / 385.875** if a 12-product fit succeeds | Five clean temporaries plus q22 are certified. The synthesis result is open. |
| 2 | Fourth carry slot across 17 DIV2 bodies | **11.75 − K / 423 − 36K**, where `K` is q35 recovery cost | Existing adders provide the gross saving. Known recovery costs 22 and loses 369 points. An 8-product recovery would save 135. |
| 3 | DIV1 fused-transition accumulator decoder | **8 / 288 gross** from 19→11 products | Direct retention takes 39Q and gives wrong predicates at `x=2,3`. Correction and 36Q storage must together cost under 8 TE. |
| 4 | Extra carry slots in the eight late DIV1 rows | **4 / 144 gross** with one extra slot, **7 / 252 gross** with two | The row schedules are priced. A lender covering the required lifetimes remains open. |
| 5 | Six signed radix-4 terminal-row pairs | **12 / 432** at a 34.5-TE round-trip price per pair and zero shared overhead | Highest implementation risk. The intermediate sign, selection of `d` or `3d`, and phase cleanup all count toward that target. |

The audit certifies the exact clean wires at **195 physical cuts**, including every DIV1 row boundary. The main local pass took **0.056 seconds and 32.3 MB peak RSS**. Local work comprised static analysis, algebra and small witness checks. The solver, full-domain checks and official verifier were left unrun. [Clean-wire ledger](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_joint_row_audit/boundaries.md) · [Kaggle synthesis driver](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_joint_row_audit/oracle.py) · [Independent comparator verifier](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_joint_row_audit/verify_ho.py)