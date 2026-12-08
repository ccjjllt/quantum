**Decision: NO-GO for a new five-salt verification run.** I found no new circuit with a demonstrated gain of at least 50 T/shot-equivalent and a raw `.kmb` within 2.15 GB. **The stronger claim that the 900Q architecture is macroscopically locked remains unproved.** There are specific reasons for that distinction. The public 889Q decoder is too expensive as built, two-step fusion has an exact obstruction in a clean field-arithmetic model, and several CRT and uncomputation strategies can be excluded. The unrestricted binary polynomial ranks, global masked-phase complexity, and optimal measurement schedule still have gaps.

Three findings materially change the starting assumptions:

- The **“$150K” notebook selects an existing DQI file**. Its pinned manifest selects `3fb3bafb`. It supplies no independent 150,000-Toffoli decoder. [Notebook selection and copy logic](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/artifacts/public_sources/manwithacat_150k/the-real-150k-was-the-friends-we-made.txt:119)
- The banked compact circuit **already executes fewer than 44,275 Chien-cell gates on average in a targeted replay**. I measured **44,195.6367** over 256 masks. The binary has **4,026 guarded cells and 44,286 static gates** in those cells. Treating 44,275 as its measured mean would credit an existing saving to a new design. [Root-cell census](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/experiments/dqi/frontier_algebra_20261201/frontier_counts.py:47)
- **All four published D16 pairs satisfy the defect-transport check in `3fb3bafb`**, including the two after the root scan. The saving is 56 gates already present in the parent. I found no certified fifth pair. [Physical wiring](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/artifacts/inspect_20261201/tony_d16_wiring.json) · [Release stages](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/artifacts/public_sources/tonylica/dqi/dqi/stages.json:15)

## Q1. Decoder identity and the width–cost frontier

The verifier requires the 840 syndrome qubits to finish in **their input state** and the other qubits to finish at zero. All sampled errors have weight at most 35. The banked circuits pass the statistical acceptance test and have observed value errors on this legal input distribution. Their five-salt records therefore establish measured performance, not correctness on every correctable word. [Official contract](/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/dqi/verify_submission_dqi.py:7) · [Value and phase checks](/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/dqi/verify_submission_dqi.py:375)

Let \(x_j=\alpha^j\). The common mathematical key equation is

\[
\sum_{i\ge0}S_i z^i
=\sum_{j:e_j\ne0}\frac{e_jx_j}{1-x_jz}
=\frac{\Omega(z)}{\Lambda(z)},\qquad
\Lambda(z)=\prod_{j:e_j\ne0}(1-x_jz).
\]

Thus \(\Lambda\sum_{i=0}^{69}S_i z^i=\Omega\bmod z^{70}\), with \(\deg\Omega<\deg\Lambda\le35\). BM, Euclid and rational interpolation can recover equivalent mathematical objects. The equation alone cannot identify the algorithm compiled into a binary.

| Source | Architecture supported by the files |
|---|---|
| Tony Li `4b572141`, then Konrad `3fb3bafb` | A classical mask-gauge selector, inherited native quantum decoder stages, field and polynomial arithmetic, a root-conditioned phase scan, and partial-fraction undo. Tony generates the selector and four D16 substitutions around recovered KMX. Konrad changes the classical selector and incorporates ten public gate rewrites. The released source does not recover the upstream optimizer or a high-level recurrence sufficient to identify the whole circuit as textbook BM, Sugiyama, PGZ, Welch–Berlekamp or Gao. [Tony’s release description](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/artifacts/public_sources/tonylica/dqi/dqi/README.md:13) · [Konrad’s lineage](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/artifacts/public_sources/konrad_nb/qcc-best-per-task-merge-lb-33-31051.txt:19) · [Partial-fraction evidence](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/artifacts/public_sources/konrad_nb/qcc-best-per-task-merge-lb-33-31051.txt:364) |
| Elias expanded 889Q source, pinned `3c03fa53` | A Liston/Syed **confluent continued-fraction and CRT decoder**. It uses 33 quadratic head slots, one single node and 16 doubled nodes, plus \(X^2\) at zero and two conditions at infinity. A half-step implements \((n,d)\mapsto((d+P(\alpha)n)/\kappa,n)\) with an auxiliary Wronskian update. A sequential end node and 33 reverse-index synthesis steps produce 35 numerator and 36 denominator words. Closing restores the representation and pays measurement debts. [Pinned source identity](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/artifacts/public_sources/elias_dqi_889q/README.md:3) · [Half-step](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/artifacts/public_sources/elias_dqi_889q_code/vqcc-dqi-889q-source-tree/code/confluent_ext.py:414) · [Synthesis and return](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/artifacts/public_sources/elias_dqi_889q_code/vqcc-dqi-889q-source-tree/code/confluent_ext.py:802) |
| `manwithacat_150k` | A portfolio assembler. I checked the manifest SHA against the notebook pin. Among 166 scored DQI entries, `3fb3bafb` has the lowest zero-failure proxy. The notebook checks the selected binary’s digest and copies it. [Pinned manifest](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/artifacts/public_sources/manwithacat_manifest/manifest.csv) · [Copy operation](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/artifacts/public_sources/manwithacat_150k/the-real-150k-was-the-friends-we-made.txt:182) |

From the individual shot totals, the banked stack has

\[
T_0=\frac{80\,914\,072\,747}{256\,000}
=316\,070.59666796875,\qquad
B=900^2T_0=256\,017\,183\,301.0546875.
\]

At equal failure multiplier, a candidate must have \(T<B/Q^2\). If the multipliers differ, the threshold is \(B R_{\rm ref}/(Q^2R_{\rm new})\). [Five-salt verifier JSON](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/artifacts/wave2_stack_verify_20261201/wave2_stack_verify.json)

| Width | Break-even mean T | Consequence |
|---:|---:|---|
| 889 | 323,940.7574 | The public 889Q file has \(T=333,238.0130\), \(Q^2T=263,364,999,655.19\), inferred from its manifest zero-failure proxy. It needs **9,297.26 fewer T/shot** to beat the bank. |
| 899 | 316,774.1481 | Removing one qubit permits 703.55 additional T/shot. |
| 900 | 316,070.5967 | This is the banked comparator. Tony’s release has a manifest-implied default-draw mean of 316,131.2216. |
| 901 | 315,369.3865 | One extra qubit must save more than 701.21 T/shot. |
| 912 | 307,807.6708 | One extra field word must save more than 8,262.93 T/shot. |
| 924 | 299,864.5819 | Two extra field words must save more than 16,206.01 T/shot. |
| 996 | 258,077.6755 | A 96-qubit increase must save more than 57,992.92 T/shot. |

At unchanged T, removing 11 qubits is worth **7,678.95 T/shot-equivalent at 900Q**. The extra T one may spend *at 889Q* is **7,870.16**. Importing that width advantage requires importing or replacing the different state representation. Five peak cuts in the related `b183c793` binary have sampled augmented affine rank 901, excluding fixed affine compression at those cuts. The 889Q generator itself reaches 889 inside key extraction. Neither observation bounds nonlinear resynthesis. [Peak-cut evidence](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/artifacts/public_sources/konrad_nb/qcc-best-per-task-merge-lb-33-31051.txt:359) · [889Q allocation record](/Users/zhaohuaxiang/ccjjllt/quantum/docs/abandoned-research.md:21)

**Two-step fusion has an exact field-level obstruction.** Let \(A,B\) be independent linear quotient polynomials, \(\deg U\le d-1,\deg V\le d\), and require both outputs

\[
U'=U+AV,\qquad V'=V+BU'.
\]

Allow arbitrary quotient-only preprocessing and fixed field-linear wiring. Charge one operation for each payload-dependent nonlinear gate producing a field scalar. The exact minimum is **\(2d+5\)** for the degrees here. To prove the lower bound, replace each of the \(r\) charged gate outputs by a formal scalar. All mixed differences in quotient and payload inputs then lie in the span of at most \(r\) fixed output directions. At \(B=0\), varying \(A\) spans all \(d+2\) directions of the first output alone. Fixing \(A=X\) and varying \(B\) spans all \(d+3\) directions of the second alone, since \(U+XV\) ranges over every polynomial of degree at most \(d+1\). Separate projective interpolations attain the sum. Thus a clean two-step rewrite cannot save **field products** in this model. This does not supply a factor-42 binary lower bound.

For three alternating shears, the corresponding output-span argument gives only \(2d+7\), against \(3d+9\) sequential products. For the last first-output update, set \(A=B=X\). Its multiplier acts on \(XU+(1+X^2)V\), which spans all degrees through \(d+2\) by coprimality of \(X\) and \(1+X^2\). At \(d=33\) the resulting interval is **73–108**. Three-step fusion remains open.

**The physical bottleneck is the live intermediate state and its return.** I recounted 27,726 forward CCXs and at most 14,064 three-qubit executions in the proposed return interval. All 1,470 right controls in the second studied round depend on the first, across 24 HMRs and 36 resets. A dense four-step transfer matrix consumes 96 additional qubits even when the original quotient storage is reused, and its direct construction costs 798 CCXs before applying it. If those 96 qubits raise the peak to 996, deleting **all 41,790 gates** in the two intervals would still lose. A historical regular-pivot Euclid rewrite saved about 19,516 gates on its restricted path. Handling actual degree drops brought the double window to 113,553 against 105,453 originally. These results exclude the priced schedules. A streamed half-GCD would need its own pivot-safe circuit and peak-liveness accounting. [Continuant counts](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/experiments/dqi/breakthrough_algebra_20261201/REPORT.md:28) · [Historical Euclid comparison](/Users/zhaohuaxiang/ccjjllt/quantum/docs/abandoned-research.md:9)

## Q2. The three-site GF(64) construction

Let \(s=d+1\). The map is \((a_0+a_1X)B(X)\), with \(s\) payload words and \(s+1\) output words. I reran the physical certificate. The 1,134-gate example has **27 distinct slopes** and passes 93,312 binary matrix-entry checks. The 1,470-gate example has **35 distinct slopes** and passes 120,960. The 147-round, 128,438-CCX census does not establish 147 copies of that exact tensor. Indeed, 128,438 is not divisible by 42, and the adjacent 1,470-gate windows have different right-input ranks. [Physical certificate](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/experiments/dqi/breakthrough_algebra_20261201/p1_physical.py:29) · [Census scope](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/experiments/dqi/shared_scalar_rank/README.md:39)

| \(d\) | Unrestricted separated binary rank | Lower bound for three independent GF(64) sites | Largest winning rank per site if all three use one formula |
|---:|---:|---:|---:|
| 25 | 692–1,134 | 1,026 | 377 |
| 33 | 904–1,470 | 1,341 | 489 |

Over \(K=\mathrm{GF}(q)\), the exact coefficient-field rank is \(s+\lceil s/q\rceil\). Each nonzero scalar pair acts injectively on \(s\) payload coefficients. A left factor in a rank-one decomposition vanishes on one of the \(q+1\) projective lines, giving \(qr\ge(q+1)s\). Interpolation on blocks of at most \(q\) payload words attains the bound. Over GF(4096) this proves **\(d+2\) field products**. Invertible basis changes preserve binary tensor rank by conjugating a decomposition in both directions. They also preserve the trivial intersections of the distinct left slope spaces. Accordingly, a basis change alone cannot turn these lanes into the seven copies of one scalar needed by the Fourier construction. The repository proves the witnesses \(R_4(7)\le60\) and \(R_{12}(7)\le285\). Its 351,605,554 completion evaluations scored each visited candidate exactly, with a randomized outer search. [Rank bounds](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/experiments/dqi/breakthrough_algebra_20261201/REPORT.md:16) · [Fourier inequalities](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/experiments/dqi/shared_scalar_rank/README.md:55) · [Completion search scope](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/experiments/dqi/wave3_r4_completion_20261201/README.md:29)

**A further obstruction covers small nonrational CRT factors.** Work at one GF(64) coefficient site. Suppose a local factor \(p^j\) has irreducible \(p\) of degree at least two, total degree \(h=j\deg p\le s\), and is evaluated independently with its complete residue output. Every nonzero \(a_0+a_1X\) is a unit modulo \(p^j\). Its action on the full residue space therefore has binary rank \(6h\). The left tags of any separated \(r\)-term decomposition form a binary linear code of dimension 12 and minimum distance at least \(6h\).

For \(h=2,3\), Griesmer gives \(r\ge31,44\), respectively. For \(h=4\), a hypothetical \(r\le55\) would give a length-55 code of size 4,096 and distance 24 after padding. The polynomial
\[
16(24-x)(30-x)(31-x)(55-x)
\]
has binary Krawtchouk coefficients \((7920,6840,1096,360,24)\). Its signs on the allowed distances give a code-size bound of **2,480**, hence \(r\ge56\). I checked this certificate with the repository’s integer calculator. A simple rational point costs 15. Consequently, square-free CRT with places of degrees 1–4 and independently computed full residues costs at least \(14\sum h\ge14(d+2)\) **per site**, hence at least **\(42(d+2)\)** for three sites. This proof allows arbitrary separated binary decompositions inside each residue. [Integer certificate calculator](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/experiments/dqi/breakthrough_algebra_20261201/p1_codes.py:20) · [GF(64) single-product rank](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/experiments/dqi/shared_scalar_rank/README.md:68)

There is a precise remaining gap. At larger places, the left operand lives in the short subspace \(a_0+a_1X\). Charging a full extension-field multiplier can substantially overprice that restriction. Joint residue outputs and non-contiguous trace encodings also escape the proof. The archived contiguous GF(64) trace family stops at **15 payload words**, below the requested minimum of 16. **I obtained no verified formula below \(42(d+2)\) for any \(15\le d\le33\).** [Trace search and open cases](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/experiments/dqi/breakthrough_algebra_20261201/REPORT.md:24)

## Q3. Joint Chien, Forney and the single phase bit

**Measured root-cell cost.** I replayed the classical guard instructions of hash-checked `4fbb562a` in memory on eight batches of 32 masks, using SHAKE256 streams labeled `DQI-root-audit-20261202/<batch>` and a separate `/HMR` stream. The 4,026 cells executed **11,314,083 gates across 256 shots**, or **44,195.63671875 per shot**. As a cross-check, I conservatively counted every cell whose guard could depend on HMR as active on every lane. Even that upper bound for these same masks was **44,219.5703125**. This was a local guard replay, with no claim of a new verifier mean. The compact binary already realizes the literal sub-44,275 target at 900Q and 1.020 GB. [Compact circuit and official verification](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/experiments/dqi/wave3_compact_pareto_20261201/README.md:29) · [Archived conditional-gate anatomy](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/artifacts/anatomy_20261201/qcc-dqi-anatomy-20261201.log:5)

**There is an exact worst-case obstruction for the linear-gauge, independent-cell method.** Use trace-dual coordinates \(\mu_j\) so that \(e_j\cdot M_j=\operatorname{Tr}(e_j\mu_j)\). Every syndrome-linear phase removes a mask word of the form
\[
G(x)=\sum_{i=0}^{69}u_i x^{i+1}=x h(x),\qquad \deg h\le69.
\]
Indeed, \(\sum_j\operatorname{Tr}(e_jG(x_j))=\operatorname{Tr}(\sum_i u_i S_i)\), payable by classically controlled Z gates. Conversely, testing weight-one errors at every position and every field value forces this form for any syndrome-linear phase. Interpolation always fits 70 prescribed masks. For the mask \(\mu(x)=x^{71}\), agreement requires \(x^{70}=h(x)\) on nonzero \(x\), so **at most 70** positions can agree. The worst-case optimum is therefore exactly **4,025 residual words**, or **44,275 gates** when every nonzero residual is assigned its independent 11-gate cell. With 70 fixed interpolation positions and uniform masks, the expected cell count in gates is instead \(11\cdot4025(1-1/4096)=44,264.190673828125\). [Gauge identity and selector model](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/experiments/dqi/frontier_algebra_20261201/README.md:88)

The same weight-one argument gives an exact information bound. After allowing a free syndrome-linear phase, a summary of the masks that must serve **every** legal syndrome needs at least \(12(4095-70)=48,300\) bits to distinguish the gauge cosets. One field word for each of 65 or 273 multiplicative cosets cannot suffice for that purpose. This bounds mask summaries. Classical mask processing is free in the T metric, so the argument does not establish a quantum gate lower bound.

I also tightened the bound for the archived **two-parameter selector model**. Let \(p_t=\Pr[\mathrm{Bin}(4024,1/4096)\ge t]\), and let \(Z\) be ordinary agreements less the two special-root activation penalties. Grouping all \((\lambda,\mu)\) by how many parameters are nonzero gives
\[
\mathbb E\max Z\le\sum_{t\ge1}\min\!\left\{1,\,
 p_t+2(4095)p_{t+1}+4095^2p_{t+2}\right\}<8.152331 .
\]
The retained one-line mode has expected net agreement at least 5.193985 in that model. Thus even exhaustive two-parameter selection buys **less than 32.55 T/shot** over a selector retaining that line. This requires independent uniform ordinary residuals and the documented pivot penalties. It is a bound on the selector model, separate from the physical guard replay above. [Model and occupancy calculation](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/experiments/dqi/frontier_algebra_20261201/selector_bounds.py:16)

**A direct phase identity shows why the global question stays open.** Interpolate the classical polynomial \(P\) of degree at most 4,094 satisfying \(x_jP(x_j)=\mu_j\). For the error-support polynomial \(L(X)=\prod_{e_j\ne0}(X-x_j)\), write \(P\bmod L=\sum_{i<\deg L}r_iX^i\). Then
\[
\boxed{\displaystyle \phi=\operatorname{Tr}\!\left(\sum_{i<\deg L}r_i S_i\right).}
\]
This follows by evaluating the remainder on each root and exchanging the sums. It needs no list of positions and no individual Forney division. I checked the field identity and the verifier’s bit-dot-product convention on examples of weights 0, 1, 2, 17 and 35. The final trace pairing is a Clifford phase if both coefficient sets are available. The expensive operation is reducing a **dense classical polynomial modulo a quantum locator** and restoring the working representation. At weight 35, ordinary long division has 4,060 quotient positions, each updating as many as 35 field coefficients. I found no reversible reduction circuit within the width and gate budgets. Multiplying the single-cell lower bound by 4,025 cannot exclude an algorithm for this identity.

## Q4. Reversible cleanup and the four D16 pairs

D16 pairs an 84-gate companion with a 70-gate dirty product. At each GF(4) atom the unwanted quadratic is \(D_g=x_gv_g+y_gu_g\). Across 14 atoms the value defect is
\[
(\mathtt{0x047}\,H,H),\qquad H=\sum_g V_gD_g,
\]
with a nine-dimensional binary output space. The companion injects the corresponding defects into specific physical output directions. A forward/reverse field-multiplication match alone is insufficient. The intervening gates must transport those directions correctly, preserve the payload parities, and pay the phase for every applicable measurement outcome. [D16 derivation](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/experiments/dqi/frontier_algebra_20261201/README.md:5) · [Product emitter](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/artifacts/public_sources/tonylica/dqi/dqi/arithmetic.py:19)

These are the four pairs I checked against the binary. Offsets are zero-based KMB instructions, with exclusive upper endpoints.

| Site | 84-gate body | Intervening instructions | 70-gate body |
|---|---:|---:|---:|
| 1 | [94,674,322, 94,704,548) | 8,319 | [94,712,867, 94,719,153) |
| 2 | [95,562,566, 95,599,240) | 13,344 | [95,612,584, 95,618,870) |
| 3 | [109,147,077, 109,157,275) | 1,976 | [109,159,251, 109,165,537) |
| 4 | [112,220,853, 112,231,687) | 2,972 | [112,234,659, 112,240,945) |

At every site the 24 payload coordinates survive, and the 14 formal defect directions reach the required endpoints without shifting a CCX control, phase endpoint or measured/reset wire. The branch joins agree in the second gap. The released 6,286-instruction 70-body opcode signature occurs four times. All four bodies execute unconditionally, accounting for the full \(4(84-70)=56\) saving. The release explicitly says the upstream formula selector was not recovered. The files establish **why these four work** but cannot establish why the author stopped at four. [Reference checker](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/experiments/dqi/frontier_algebra_20261201/check_d16.py:74) · [All-site wiring](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/artifacts/inspect_20261201/tony_d16_wiring.json) · [Release provenance](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/artifacts/public_sources/tonylica/dqi/dqi/README.md:18)

Two quantitative limits matter for extending it:

- **Repairing the complete value defect separately costs at least 22 parity products.** The contraction-rank sum is 5,436, and one parity product contributes to at most 256 of the contractions in that accounting. Thus \(70+\lceil5436/256\rceil=92>84\). A defect reaching HMR can have a cheaper *phase* repair when the right live operands survive. For an erased value \(f\), that debt is exactly \((-1)^{m f}\). The 22 bound applies to standalone value repair. [Contraction proof](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/experiments/dqi/frontier_algebra_20261201/README.md:48)
- **The retention results cover a specific schedule.** The corrected scan found 120,616 idle intervals and saved zero gates at zero extra qubits with up to three transfers. The anatomy found 175 earlier product fingerprints at HMR-related CCZs, with zero still held as the needed wire. The 44 adjacent 42/42 pairs sharing physical controls are candidates for semantic analysis. Even granting a free 14-gate saving to every one buys only 616, below the 701.21 cost of adding one peak qubit. At 900Q, four additional always-executed, fully compatible pairs would buy 56. No such four were certified. [Corrected retention scan](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/artifacts/retain_fixed_bblocks_20261201/qcc-dqi-retain-fixed-and-b18-b32-dissect-20261201.log:2) · [Pair census](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/experiments/dqi/frontier_algebra_20261201/README.md:112)

The four B-blocks likewise cannot be booked as roughly 1,020 reclaimable gates. Their executed arithmetic reconstructs values and repays conditioned phases. For their isolated zero-test tails, even granting the missing clean space yields only 14.75 expected gates in total before overlap with the banked B18 work. A global Bennett or HMR rewrite would need a different live-state schedule and a proof of every value and phase handoff. [B-block space and firing bounds](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/experiments/dqi/breakthrough_algebra_20261201/REPORT.md:128)

## Q5. Banked result

| Hash | Q | Five-salt mean T | \(Q^2\bar T\), billions | Raw bytes | Value / phase errors in 512k |
|---|---:|---:|---:|---:|---:|
| `4fbb562a` | 900 | 316,075.7832 | 256.021384 | 1,019,716,114 | 4 / 0 |
| `136b9473` | 900 | 316,073.1508 | 256.019252 | 1,404,396,946 | 2 / 0 |
| `49f3a252` | 900 | 316,071.1900 | 256.017664 | 1,789,078,102 | 4 / 0 |
| `41fd9b2b` | 900 | 316,070.5967 | 256.017183 | 2,173,758,520 | 8 / 0 |

**`49f3a252` has the lowest measured \(Q^2\bar T\) among the banked files meeting the stated 2.15 GB limit.** `41fd9b2b` remains the arithmetic comparator and exceeds that limit by 23,758,520 bytes. Its **304.983149B** is the zero-failure proxy. Its observed five-salt mean official score was **307.075556B**. The `K_extra=13` run records `SIGKILL` at 2.27 GB, with verifier peak RSS unavailable. [Compact verification records](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/artifacts/wave3_compact_pareto_20261201/wave3_compact_verify.json) · [K8 verification and K13 kill](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/experiments/dqi/wave3_k13_k8_verify_20261201/README.md:14) · [Stack verification](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/experiments/dqi/wave2_stack_verify_20261201/README.md:32)

The audit was read-only. I checked archived verifier outputs, binary structure, local algebraic certificates, and root-guard executions. No files were modified and no official verifier or leaderboard run was performed. The unresolved questions that prevent an architecture-lock theorem are a cheaper joint binary pencil, a width-feasible direct masked-phase reduction, and a new cross-pass defect or measurement schedule with certified transport.