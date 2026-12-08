**NO-GO for the clean-sheet schedules I could price.** None reaches \(Q^2\bar T\le220\)B within 900 qubits and the 2.15 GB raw cap. The explicit BM and Euclid schedules fail on width. The direct remainder schedule fails on gates and, with Bennett replay, on bytes. A different in-place representation remains mathematically possible. [Full architecture study](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/experiments/dqi/20261206_cleansheet_dqi/codex_dqi_cleansheet.md)

The verifier supplies **70 twelve-bit syndromes for arbitrary GF(4096) error magnitudes** and checks restoration of all 840 input wires, zero ancillas, and the masked phase. A single error at \(x=1\) with \(e\notin\mathbb F_2\) gives \(S_0=S_1=e\) but \(S_1\ne S_0^2\). This rules out the 35-step binary BCH SiBM shortcut. Folded RS RiBM can reuse hardware across updates, but the KMB circuit still has to process 70 syndrome constraints. [Verifier](/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/dqi/verify_submission_dqi.py:236) · [Binary BCH SiBM](https://research.ibm.com/publications/optimized-algorithms-for-binary-bch-codes) · [Folded RS RiBM](https://doi.org/10.5573/JSTS.2010.10.3.193)

### What the budget actually permits

All costs in this table are raw \(Q^2\bar T\), using the banked \(316{,}071.19\) T/shot as the sensitivity baseline. The width changes are hypothetical.

| Q | Mean T ceiling for 220B | Unchanged T | −30k T | −50k T | −100k T |
|---:|---:|---:|---:|---:|---:|
| 840 | 311,791.38 | 223.020B | 201.852B | 187.740B | 152.460B |
| 865 | 294,029.20 | 236.492B | 214.046B | 199.081B | 161.670B |
| 889 | 278,367.90 | 249.798B | 226.088B | 210.282B | 170.766B |
| 900 | 271,604.94 | 256.018B | 231.718B | 215.518B | 175.018B |
| 920 | 259,924.39 | 267.523B | 242.131B | 225.203B | 183.883B |

At 900Q, width-only savings can reach at most **12.89%** by dropping to the 840Q floor. Using the audit’s **44,195.64 T** root-cell replay as a proxy, deleting the whole scan still leaves **220.219B** at 900Q. Keeping it leaves **227,409.30 T** for solver, conversion, and undo at 900Q, or **234,172.27 T** at 889Q. Reaching **260k total T at 900Q** tightens the former allowance to **215,804.36 T**, a **56,071.19 T** reduction from the baseline total. [Root-cell replay and banked counts](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/experiments/dqi/macro_algebra_audit_20261202/CODEX_MACRO_AUDIT.md:85)

At the default 102,400 shots, **220B raw scores 262.077B, 263.281B, or 264.305B** with zero, one, or two observed failures. Under the supplied leaderboard comparison, it clears 263.4B with at most one failure. A 250B scored target with one failure requires **208.902B raw**. [Official scoring formula](/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/dqi/verify_submission_dqi.py:406)

### Where the schedules fail

| Schedule | Named width | Counted arithmetic | Raw cost for that arithmetic |
|---|---:|---:|---:|
| A. Padded inversionless BM | 1,737Q before history | 288,120 T forward | 869.307B |
| A. Literal uniform RiBM with input overlay | 2,565Q before history | 620,340 T forward | 4,081.356B |
| B. Explicit Euclid with projective interpolation and unit degree drops | 1,704Q before scratch | 214,452 T for both passes, before pivots and phase | 622.686B |
| C. Dense Horner \(P\bmod L\) at degree 35 | At least 840Q | 5,966,730 T forward | At least 4,210.125B |

**A. BM and multiplier cleanup.** Padded iBM reserves \(840+12(36+36+2)+9=1{,}737\) qubits and issues \(1{,}890+70(36+35)=6{,}860\) products. Uniform RiBM reserves \(12(106+106+1)+9=2{,}565\) qubits and issues \(70(105+106)=14{,}770\) products. These are counts for the stated padded rows. For a disjoint multiply-XOR \(c\mathrel{\oplus}=ab\), the constructive costs are **144 CCX** for schoolbook ANF, **54** for Karatsuba with six-product leaves, and **42** for seven GF(8) interpolation sites. The 42-CCX emitter uses **zero extra qubits beyond the three words** and passed all 144 ordered basis-product checks. Computing, copying, and Bennett-clearing a temporary product costs 84 CCX. HMR can clear the pure product at zero additional counted gates when both operands survive and conditioned CZs pay the bilinear phase. An overwritten BM word needs its own reconstruction or phase correction. [RiBM recurrence](https://shanbhag.ece.illinois.edu/publications/sarwt-tvlsi-2001.pdf#page=9) · [Multiplier certificate](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/experiments/dqi/shared_scalar_rank/single_product.py:128)

**B. Euclid and half-GCD.** The explicit Euclid schedule holds two remainders and two cofactors, totaling **142 field words** even when it overwrites the syndrome. Projective interpolation reduces the regular-path arithmetic to \(2(71+34\cdot73)\cdot42=214{,}452\) T. That arithmetic makes a compressed Euclid schedule worth distinguishing from the explicit layout. The hard part is packing it and handling degree drops. I checked a legal weight-35 input with \(S_{35}=1915\) and \(S_{36},\ldots,S_{69}=0\), which forces the **first quotient to have degree 35**. A literal 17-step half-GCD transfer matrix also takes 68 words, or **1,656Q** beside the syndrome before applying it. The historical narrow Euclid variant saved about 19.5k gates on regular pivots, while its gap-aware double window cost **8,100 more** than the original window. [Half-GCD](https://www.texmacs.org/joris/gcd/gcd.html) · [Historical comparison](/Users/zhaohuaxiang/ccjjllt/quantum/docs/abandoned-research.md:9)

**C. Root scan and direct phase.** Chien and Gao–Mateer both evaluate at fixed points with field-linear operations. A streamed FFT can change the Clifford count and file size. The independent root-conditioned phase still costs **11 counted gates per cell** in that model. Materializing one complete FFT spectrum takes **49,152 qubits**. The trace identity is exact and its final pairing is Clifford, but literal reduction of the classical mask polynomial performs \(4{,}059\cdot35=142{,}065\) variable products after the first classical quotient. At **12,030 serialized instruction bytes** per isolated multiplier, full Bennett replay costs **3,418,083,900 bytes** in multiplier bodies alone. A fast reduction would need a new reversible schedule that fits beside the live locator. [Gao–Mateer](https://www.math.clemson.edu/~sgao/papers/GM10.pdf) · [Phase identity and independent-cell model](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/experiments/dqi/macro_algebra_audit_20261202/CODEX_MACRO_AUDIT.md:85) · [KMB format](https://github.com/quantumlib/Qualtran/blob/main/docs/kickmix/kickmix_binary_format.md)

**D. Strict lower bound.** The physical floor is **840Q**. For an exact Kickmix oracle, I obtain
\[
Q^2\bar T\ \ge\ 840^2\cdot62(1-2^{-48300})
=43{,}747{,}200(1-2^{-48300}).
\]
On a binary subspace generated by restricting a weight-71 parity-check kernel word, the decoder switches from a subset to its complement at weight 36. For masks that distinguish the two, the phase contains a Boolean threshold of degree 64. On a fixed measurement branch, \(T\) counted gates give phase degree at most \(T+2\). Weight-71 words span the kernel, yielding the stated uniform-mask bound. This applies to an oracle exact on every legal input and measurement branch. It leaves the sampled-error architecture target open. [Proof in the research record](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/experiments/dqi/20261206_cleansheet_dqi/codex_dqi_cleansheet.md) · [Kickmix semantics](https://github.com/quantumlib/Qualtran/blob/main/docs/kickmix/kickmix_instructions.md)

The concrete hurdle for a 900Q build is a **gap-complete in-place solver that leaves a scan-ready representation, restores the syndrome, and fits solver, conversion, and undo inside 60 scratch bits and 227,409 mean T**. The available schedules do not establish that combination. I saved the arithmetic and local checks in the DQI worktree. No full circuit was emitted, so candidate byte size, verifier RAM, runtime, and error rate remain unmeasured.