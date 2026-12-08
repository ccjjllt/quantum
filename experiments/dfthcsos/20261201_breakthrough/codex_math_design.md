**The 63×63 block eigensolve is exact, and V91’s five expensive loaders already have the upper-bit structure you wanted to add.** I implemented the block solver, recovered the V91 words from its circuits, and checked a zero-error transformation that puts every angle into the requested 64-word alphabet. The full design includes the initialization, gradients, quantization schedule, loader construction, pseudocode, and verification checks. [Two-track research design](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough/codex_math_design.md)

## Track A — B=63

**Initialize by splitting V91’s factor columns before removing any atoms.** Distribute its 414 columns into 15 groups of 27–28 or 14 groups of 29–30. Give each new group the full dictionaries of its contributing donors, copy the corresponding weights and identity offsets, and zero-pad spare columns. With contiguous donor ordering, each group needs at most two temporary 127-atom dictionaries. Both initializations reproduced V91’s \(19.9999999900\) mHa two-body error, with Gram discrepancy \(1.58\times10^{-15}\). This gives the fade a physically correct starting point and makes the loss from each subsequent compression measurable.

One additional shape deserves a parallel pilot: **\((18,52,23)\)**. Each V91 group splits exactly into two groups of 23, so every new group starts with a single donor dictionary. It costs **4,669 heuristic Toffolis and 387 qubits**. Its measured common-orbital-support bound for the initial factor assignment is also better than the contiguous \((15,63,29)\) split. That bound measures factor approximation difficulty; final chemistry still requires fitting. The November history also contains a relevant comparison: a previous \((15,63,46)\) truncation-and-refit run reached **132.59 mHa** continuously. [Initialization and shape comparisons](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough/codex_math_design.md:27)

For the exact update, form \(P=[\operatorname{svec}(u_bu_b^T)]_b=QA\), let \(F_s=P_sw_s\), and hold the other groups fixed. Compute

\[
D=T_{\rm pair}-\sum_{s\ne r}F_sF_s^T,\qquad
Q^TDQ=V\operatorname{diag}(\mu)V^T.
\]

With eigenvalues in descending order, solve
\[
Aw_r=V_{:C}\operatorname{diag}\!\left(\sqrt{\max(\mu_{1:C},0)}\right).
\]
The exact block minimum is \(\|D\|_F^2-\sum_{j\le C}\max(\mu_j,0)^2\). The implementation handles redundant atoms, returns the sphere gradient, and evaluates the full residual in FP64 tiles. On V91, updating **one group** reduced \(e_2\) from **19.99999999 to 19.96472885 mHa**. A centered finite-difference check of the profiled gradient differed by \(1.4\times10^{-9}\). This step optimized \(e_2\) alone. [FP64 PyTorch implementation](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough/block_varpro.py)

For physical optimization, use the eigensolve as a proposal, then update the weights and offsets against the actual \(e_1,e_2,\Lambda,E_{\rm gap}\). Simultaneously right-rotate the file’s `W` and `H2_I` within each group to reduce \(\Lambda_{H2}\) while preserving both errors and the gap. The design gives the exact orbital derivative of the penalized objective, including the one-body term on a fixed Hungarian-assignment branch. Near V91, a 0.01 Ha increase in gap costs about **0.0595** in \(\lambda_{\rm eff}\), which makes offset control material. [Physical gradients and constrained refit](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough/codex_math_design.md:86)

At \(\lambda_{\rm eff}=48\), the loader budgets are:

| Shape | Heuristic T | Q | Max T/pass for 15% gain | Max T/pass for 25% gain |
|---|---:|---:|---:|---:|
| \((15,63,29)\) | 4,792 | 386 | 3,316.46 | 2,644.40 |
| \((14,63,31)\) | 4,787 | 386 | 3,318.96 | 2,646.90 |
| \((18,52,23)\) | 4,669 | 387 | 3,363.19 | 2,692.88 |
| \((15,63,36)\) | 5,300 | 389 | 3,018.40 | 2,351.53 |

**The 20-mixed-cache budget depends on the incoming words.** At 1,021 addresses, 57 bank ANDs provide the full bank span. Six paid low ANDs suffice when five independent nonlinear low-address functions are already available from incoming word rails. A literal constant parity, or the initial zero batch, requires eleven paid low ANDs for that span. At 958 addresses only 60 banks are occupied, so 53 bank ANDs suffice. Four special columns with six classes each, or five with five classes each, fit 20 mixed slots. Their class equations, terminal products, and emitted peak width still require verification. An illustrative family with fourteen 205-T interiors and a 230-T initial loader gives **3,100/pass and an 18.22% gain** on \((15,63,29)\). The 25% target needs an average of **176.29 T/loader**. [Loader architecture and product ledger](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough/codex_math_design.md:186)

## Track B — what the five expensive loaders need

Circuit recovery matched **all 91,425 V91 words**. In every batch, the five lanes’ `bit5 XOR bit6` values are the same five nonlinear functions of low address. The distinction appears after removing bank-only and low-address-only functions from each transition:

| V91 slots | Measured T/pass per slot | Independent mixed output bits | LSB structure |
|---|---:|---:|---|
| \(0,1,5,7,11\) | 240–245 | 30 | All five LSB transitions have mixed dependence |
| Other ten | 205–213 | 23–24 | All five LSB transitions separate into bank XOR low, with further bit-1 relations |

The integer tree gauge set `bit5 XOR bit6 = 0` everywhere. It changed **32,203 words**, preserved every LSB, and changed projector entries by at most \(9.99\times10^{-16}\). The official `evaluate_words` path returned the same \(\lambda_{\rm eff}=46.91059989852\) for the original and transformed tables. **The five expensive slots stayed at mixed rank 30; the ten cheap slots rose to 25.** This establishes zero physical tax for the upper-bit code on an existing quantized table. The continuous-to-seven-bit tax remains a separate experimental target. [Reproducible angle audit](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough/angle_codes.py)

I would run **fixed-word replanning first**, alongside a GPU pilot targeting one or two lower-bit relations. For that pilot, optimize a whole run of transitions. For example, changing batch 11 alone to acquire a separable LSB necessarily breaks that lane’s existing wiring at batch 12 if its absolute words stay frozen. Propagating the parity edit through batches 11–14 preserves the three cheap differences. Price the two signed one-LSB moves by chemistry sensitivity, refit `W` and `H2_I` against the newly decoded words, and synthesize as soon as one useful relation survives. [Run-wise refit algorithm](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough/codex_math_design.md:230)

At unchanged \(\lambda_{\rm eff}\) and \(Q\), Track B needs **132 saved Toffolis/pass for 2%** and **197 for 3%**. Five 30-Toffoli wins would yield **2.29%**. The checks completed here cover baseline circuit recovery, word-level physics, exact gauges, and numerical optimization kernels. Neither track has a newly synthesized, officially verified lower-cost candidate.