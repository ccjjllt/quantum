**I would run \(R=15,B=63,C=44\) at seven bits first, then test six bits on the same geometry. I would give \(B=47\) a separate experiment.** The evidence does not establish a minimum feasible \(B\), or a passing six-bit candidate. It does establish three limits that change how to run the search:

- **Pruning V91 cannot reach the target.** Any choice of 945 of its 1,143 original two-body atoms has \(e_2\ge25.23\) mHa, even with arbitrary weights and unrestricted mixing across groups. A \(15\times63\) search must introduce new orbital projectors.
- **Direct six-bit coarsening fails even with optimal coefficient freedom.** For V91 rounded to nearest with ties to even, the fixed-dictionary lower bound is **336.11 mHa**. Changing the tie rule improves this to **287.57 mHa**, still over fourteen times the verifier limit.
- **Clustering created dead angles but lost V91’s loader structure.** At seven bits, dead cells increased from **2,401 to 13,590**. The average mixed output rank per loader increased from **25.8 to 30.0**. There were **zero all-zero angle columns** in either table.

### Ranked Kaggle CPU experiments

The heuristic Toffolis and \(Q\) below come from the official cost model. Total \(T\) and scores are **planning scenarios**. I used 220 Toffolis per forward loader for the five-word case and 250 for the seven-word cases. V91 actually averages \(3304/15=220.27\) for five words. A seven-word, six-bit H8 family has yet to establish its cost. The two score columns show the sensitivity to the achieved normalization. [Official resource calculation](/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/dfthcsos/verify.py:472) · [Archived V91 verification](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261201_breakthrough/diag_out/diag_summary.json)

| Priority and experiment | \(R,B,C\) | `brot`, \(J,K\) | Heuristic \(T\) | \(Q\) | Scenario \(T_{\rm total}\) | Score at \(\lambda_{\rm eff}=48\) | Score at 50 | V91 break-even \(\lambda_{\rm eff}\) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **1. New-atom seven-bit control** | 15, 63, 44 | 7, 5, 15 | 5,831 | 389 | 12,431 | 232.11M | 241.78M | 51.500 |
| **2. Six-bit exchange and full-rank diagnostic** | 15, 63, 48 | 6, 7, 11 | 5,796 | 396 | 11,296 | **214.71M** | 223.66M | 55.673 |
| **3. Test the \(B=47\) tradeoff** | 20, 47, 40 | 6, 7, 11 | 5,285 | 397 | 10,785 | **205.52M** | **214.08M** | 58.164 |

1. **For the seven-bit control**, reuse the existing R15/C44 runner. Split V91’s 414 factor columns into 15 temporary groups while retaining their donor dictionaries, which preserves the starting chemistry. Compress those groups while admitting new atoms from the largest **algebraic** eigenmodes of the residual. Track the pooled-span lower bound after each sweep. While it exceeds 18 mHa, further weight fitting on those words cannot reach the research target. [Existing R15 exchange runner](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough/build_jiyujia_r15_b63_c44_profx.py:218) · [Loss-preserving initialization](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough/codex_math_design.md)
2. **For six bits**, retain the best seven-bit dictionary as the control. On each proposed six-bit dictionary, fit \(C=63\) first to diagnose the capacity of those words, then evaluate \(C=48\) and \(44\). Include both roundings of half-grid coordinates and paired moves \(k\mapsto k+s_i e_i+s_j e_j\), \(s_i,s_j\in\{-1,1\}\), among the most sensitive coordinates. Score the shortlist with the normalization calculation below. At \(C=48,\lambda_{\rm eff}=50\), **2,531 Toffolis per forward pass** is the budget for 215M, or **230.12 per slot**. At \(C=63\), that budget falls to **2,035 per pass**, or **185.03 per slot**.
3. **For \(B=47\)**, use \(20\times47\), giving 1,016 addresses and 64 banks. Keep continuous, seven-bit and six-bit results for the same grouping. The archived \(22,47,20\) continuous run reached **63.243 mHa at \(\Lambda_{H2}=271.237\)**. This is evidence of an accuracy problem at that shape. Its normalization was already close to V91’s 270.047. Increasing both the number of factors per group and the freedom to exchange orbitals is the informative comparison. [B47 checkpoint results](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261201_breakthrough/gpu_monster_out/gpu_monster_summary.json)

### 1. What the actual FeMoCo spectrum proves about low \(B\)

I used the **fixed-shift, orthonormal symmetric-pair tensor** that the verifier scores. For \(i=(p,q)\), \(p\ge q\), let \(s_i=1\) on diagonal pairs and \(\sqrt2\) otherwise. Then

\[
T_{ij}=s_i s_j\left[(pq|rs)+\tfrac12(S_{pq}\delta_{rs}+\delta_{pq}S_{rs})\right].
\]

The cached diagonalization contains **all 2,926 FP64 eigenvalues**. I checked the official FCIDUMP and shift hashes, and 197 sampled integrals reproduced the cached shifted entries with maximum absolute difference zero. \(\|T\|_F=12.184184978\), \(\operatorname{tr}T=53.297000570\). There are 2,925 positive eigenvalues and one negative eigenvalue, \(-0.000297649784\) Ha. [Full numerical spectrum, `eigvals_all`](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261201_breakthrough/diag_out/femoco_exact.npz) · [Tensor construction and diagonalization](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough/kaggle_diag/diag.py:310)

For the orbital operators below, \(L_k=\operatorname{svec}^{-1}(v_k)\) has unit Frobenius norm. The fourth column gives the nuclear norm when the eigenvalue is absorbed into the factor.

| Mode \(k\) | Eigenvalue | \(\|L_k\|_*\) | \(\|\sqrt{\lambda_k}L_k\|_*\) | Orbital rank for 99% / 99.9% energy |
|---:|---:|---:|---:|---:|
| 1 | 7.237492 | 8.426152 | 22.668529 | 74 / 76 |
| 2 | 5.091224 | 7.779075 | 17.552502 | 63 / 68 |
| 3 | 3.802879 | 6.298122 | 12.281951 | 48 / 57 |
| 4 | 3.779036 | 6.380785 | 12.404082 | 48 / 57 |
| 5 | 3.250893 | 6.022433 | 10.858586 | 47 / 60 |

Retaining the best \(B=15,31,47,63\) orbital directions captures respectively **31.92%, 61.45%, 82.06%, 93.65%** of the first eigenoperator’s squared Frobenius norm. Using that result as a minimum-\(B\) test would give the wrong conclusion. V91 mixes eigenmodes. Independently factoring the first 414 eigenoperators gives \(\frac14\sum_{k\le414}\lambda_k\|L_k\|_*^2=566.504\) Ha. V91’s 414 mixed operators give **130.49279 Ha** for the corresponding nuclear-norm sum.

The actual V91 coefficients explain the difference:

- All 414 orbital operators have rank 76 at absolute tolerance \(10^{-8}\). At \(10^{-3}\), the median rank is **43**, range **24–66**. Median ranks for 99%, 99.9%, and 99.99% energy are **16, 30, 40**.
- **41,398 of 52,578** weights are nonzero. The median column uses **100 of 127** atoms, and **377 of 414** columns have a single sign among their nonzero weights.
- \(\frac14\sum_{rc}\|w_{rc}\|_1^2=\mathbf{130.50248}\) Ha, only **0.00969 Ha** above the operator nuclear-norm sum. If \(e_2\le18\) mHa, the trace witness already requires this weight term to be at least \((521.849238-76\times0.018)/4=\mathbf{130.12031}\) Ha. There is little room to improve this part of V91’s normalization. [Decoded atoms, weights and reconstructed operators](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261201_breakthrough/diag_out/v91_diag.npz)

**The universal necessary condition at 18 mHa is \(R\min(B,C)\ge296\).** The optimal unconstrained PSD rank-295 approximation has error 18.25950 mHa. Rank 296 first crosses the target at 17.94036. The corresponding minimum ranks for 19.5 and 20 mHa are 292 and 290. A separate trace inequality, \((\operatorname{tr}L)^2\le B\|L\|_F^2\), gives \(B\ge10\). These bounds leave all four proposed widths open when \(R,C\) are sufficiently large. They do rule out, for example, \(R=15,B=15\) for **any** \(C\): its rank-225 floor is **52.407 mHa**.

**There is a stronger result for any scheme that reuses V91 atoms.**

| Maximum original V91 atoms retained | Example shape | Certified minimum \(e_2\), arbitrary regrouping |
|---:|---|---:|
| 999 | \(9\times111\) | 22.27 mHa |
| 945 | \(15\times63\) or \(63\times15\) | **25.23 mHa** |
| 940 | \(20\times47\) | **25.49 mHa** |
| 930 | \(30\times31\) | **26.00 mHa** |

To reproduce the certificate, form the full atom matrix \(P=QR\), \(A=Q^TTQ\), and \(F^2=\|T\|_F^2-\|A\|_F^2\). For atom \(j\), normalize \(z_j=R^{-T}e_j/\|R^{-T}e_j\|\), set \(a_j=\|Az_j\|\), \(y_j=Az_j/a_j\), and \(s_j=1/\max(a_j,0.0023678422692321125)\). Define \(Y_j=s_j(z_jy_j^T+y_jz_j^T)/2\). Omitting atom \(j\) makes every reconstruction on the retained span orthogonal to \(Y_j\), while \(\langle A,Y_j\rangle=s_ja_j\). For \(m\) omissions this gives

\[
e_2^2\ \ge\ F^2+
\frac{\text{sum of the }m\text{ smallest }(s_ja_j)^2}
{\lambda_{\max}([\langle Y_i,Y_j\rangle_F]_{ij})}.
\]

I used the conservative Schatten upper bound **383,977.90** for the denominator and rounded the table down. The same certificate requires at least **1,066 original atoms** for 18 mHa if every atom is drawn from V91. Moving the orbitals is precisely how an exchange algorithm can escape this bound.

**Verdict on \(B=31\) versus \(47\) versus \(63\).** No measured candidate establishes that 31 or 47 beats 63 at the requested accuracy. No nuclear-norm certificate rules either out. The strongest archived \(18,63,26\) result I found reached **27.976 mHa continuously**, already at \(\Lambda_{H2}=343.476\). At V91’s gap, that two-body term alone implies \(\lambda_{\rm eff}\ge51.71\). The \(B=47\) checkpoint exhibited the opposite tradeoff: lower normalization and higher residual. That is why I rank a matched \(B=47\) experiment ahead of \(B=31\). [B63 result](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261201_breakthrough/gpu_turbo_v2_out/gpu_turbo_v2_summary.json)

The qubit cliff also depends on \(R,C,\texttt{brot}\). For example, seven-bit \(J=5\) gives **351 qubits and 3,631 heuristic T** at \((30,15,15)\), but **626 qubits** at \((30,31,31)\). Changing the latter to six-bit \(J=7\) gives **378 qubits and 4,709 heuristic T**. The verifier changes the inner QROAM block size. \(B=47\) and \(63\) both use six basis-index bits. [Official QROAM selection](/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/dfthcsos/scoreinfra/costs_prepare.py:83)

### 2. Quantization after optimal group refitting

For fixed other groups, write \(D_r=T-\sum_{s\ne r}X_sX_s^T\) and let \(Q_r\) span the proposed group’s projector columns. If \(\mu_j\) are the descending eigenvalues of \(G_r=Q_r^TD_rQ_r\), the **exact one-group minimum** is

\[
e_{2,r,\min}^2=\|D_r\|_F^2-\sum_{j=1}^{C}\max(\mu_j,0)^2.
\]

I applied this to V91’s decoded physical words. The pooled floor allows arbitrary mixing across all groups. The sweep visits all nine groups sequentially and exactly refits each against the current others. These give a lower bound and an attained error for the fixed dictionary.

| V91 words | Grid step | Pooled floor, mHa | After one exact block sweep, mHa | \(\lambda_{\rm eff}\) after sweep, old native offsets and aligned factors |
|---|---:|---:|---:|---:|
| Original 7-bit | \(\pi/64\) | **12.7163** | **19.8629** | 48.3726 |
| Nearest 6-bit, ties even | \(\pi/32\) | **336.1147** | **641.9614** | 138.8616 |
| Nearest 5-bit, ties even | \(\pi/16\) | **449.3175** | **1,033.4828** | 2,893.8725 |

Changing **only one** V91 group to six bits, leaving the other eight at their submitted values, gives exact post-refit errors of **281.49, 186.76, 227.24, 226.81, 231.50, 219.23, 235.49, 197.47, 134.74 mHa**, in group order. Every group fails this isolated replacement test. Conversely, the seven-bit control shows why minimizing \(e_2\) alone is risky: one sweep improved \(e_2\) while increasing \(\lambda_{\rm eff}\) from **46.9106 to 48.3726**. [Block eigensolver](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough/block_varpro.py)

**For \(15,63,C\), I found the C44 runner but no locally archived optimized C44/C48/C63 dictionary.** I therefore measured an explicit control: take the archived \(17,63,27\) G2 dictionary, drop groups 10 and 14, the two smallest by \(\|X_rX_r^T\|_F\), and keep the remaining groups in order. The numbers below characterize that particular 945-atom initialization. [G2 donor](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261201_breakthrough/gpu_monster_out/G2_R17_B63_C27_cont.npz)

| R15/B63 control | Pooled floor, mHa | One exact sweep C44 | C48 | C63 |
|---|---:|---:|---:|---:|
| Continuous | 114.453 | 583.2473 | 583.2479 | 583.2481 |
| 7-bit | 229.281 | 661.2343 | 661.2336 | 661.2338 |
| 6-bit | 395.676 | 860.1595 | 860.1596 | 860.1597 |
| 5-bit | 737.085 | 1,445.3375 | 1,445.3375 | 1,445.3375 |

The tiny differences across \(C\) after a sweep reflect the changing other groups. At \(C=B\), the **joint** fixed-word problem is convex:
\[
\min_{M_r\succeq0}\left\|T-\sum_rP_rM_rP_r^T\right\|_F .
\]
This is the full-rank diagnostic I would use on a promising checkpoint. A lower bound above 19.5 mHa means the words must change. A feasible C63 result followed by a C48 failure isolates the rank restriction. The controls above give **no empirical basis yet** for forecasting \(e_2\le19.5\) and \(\lambda_{\rm eff}\le50\) at six bits. Five bits has still weaker evidence.

**A normalization penalty that can be priced before committing an exchange.** In the submission, `W` stores \(w\), and `H2_I` stores \(a=W_{\rm native}+\sum_b w_b\). For each group stack \(V_r=[w_r;\,a_r^T]\). Then

\[
\Lambda_{H2}=\tfrac14\sum_{r,c}\|V_{r,:,c}\|_1^2
\ \ge\ \tfrac14\sum_r\|V_rV_r^T\|_{1,\mathrm{entry}}.
\]

This lower bound is invariant under right-orthogonal rotations of the factors. On V91 it gives **270.02720** against actual **270.04673**. On the B63 checkpoint it gives **260.28859** against **343.47633**. That 83.19 Ha difference justifies trying a better factor rotation, although the bound does not guarantee that the entire difference is recoverable. [Native coordinate convention](/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/dfthcsos/verify.py:151)

Use exact eigenvalue capture to shortlist moves. For each finalist, solve for the factors, align to the incumbent, update the native offsets, and evaluate \(e_1,e_2,\Lambda,E_{\rm gap}\). Jointly rotating \(w_r,W_{\rm native,r}\) preserves both errors and the gap and can lower the actual columnwise cost. At gap \(g\), the exact normalization budget for target \(\ell\) is \(\Lambda\le(\ell^2+g^2)/(2g)\). For \(\ell=50\) at the V91 gap this is **321.25057 Ha total**, or **308.28472 Ha for \(H_2\)** if the one-body term stays at its V91 value. The runner’s “55×” describes the proposal calculation; I found no end-to-end timing that establishes that speedup for a six-bit run. [Current proposal scoring and QR rebuild](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough/build_jiyujia_r15_b63_c44_profx.py:357)

### 3. Custom tree, entropy and H8

The verifier accepts an ordered spanning tree rooted at **0**. Every parent must have been visited and every child must be new. V91 starts with \((0,4),(0,14),(4,63),(4,60),(14,19)\). Its 1,143 two-body orbitals have mean support **30.16** at \(|u_i|>0.01\) and **9.30** at \(|u_i|>0.05\). Orbital magnitudes contain real correlation: the maximum off-diagonal Pearson correlation is **0.7751** for orbitals 0 and 1. [Verifier tree checks](/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/dfthcsos/scoreinfra/dfthc_math.py:419)

I clustered the 76 profiles \(|u_{:,i}|\) by average linkage using cosine distance, retained the smallest orbital index as each merged cluster’s representative, and reversed the merge-edge list. This increased mean edge cosine **0.1591 → 0.4934**. I re-encoded by reverse signed `hypot`/`atan2`, rounded to the grid, and restored the original low-address upper-bit parity gauge. Entropies below are computed separately for each of the 75 columns over all 1,219 addresses and then averaged. “Dead” means zero incoming amplitude, so the stored word is physically free.

| Table | Literal zero words / 91,425 | Dead cells | Word entropy | Sum of bit entropies | Mean mixed rank, \(J=5\) |
|---|---:|---:|---:|---:|---:|
| V91 submitted, 7-bit | 3,609 | 2,401 | 6.4980 | 6.9707 | **25.8** |
| Original tree re-encoded, 7-bit | 5,392 | 2,401 | 6.4365 | 6.9528 | 30.0 |
| Cluster tree, 7-bit | 5,628 | 13,590 | 6.3051 | 6.9207 | 30.0 |
| Original tree re-encoded, 6-bit | 6,811 | 18,639 | 5.4334 | **5.9026** | 25.0 |
| Cluster tree, 6-bit | 7,071 | 27,721 | **5.4070** | 5.9114 | 25.0 |

The six-bit comparison is particularly telling. Clustering created **9,082 more dead cells**, yet produced only **260 more literal zero words**, slightly increased marginal bit entropy and left mixed rank unchanged. At seven bits the per-column sum of bit entropies ranged from **6.788 to 6.998** on submitted V91 and **6.450 to 6.999** on the clustered tree. H8 prices transitions between batches after removing bank-only and low-address-only functions. Single-column entropy misses those relations. [Mixed-rank and gauge implementation](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough/angle_codes.py:12)

The chemistry also changed materially. On the clustered tree, at frozen V91 weights, the diagonal-pair sector alone gives \(e_2\ge\mathbf{112.84}\) mHa at seven bits and **294.59 mHa** at six bits. The corresponding full \(e_1\) values are **1,792.55** and **4,373.10 mHa**. I also screened **560 commuting column swaps and 31 single tree transformations** that preserve the projectors exactly. None reduced the sum of mixed ranks. I would keep the original tree for the first two experiments. The clustered tree is worth revisiting if its free cells can be assigned jointly to preserve cheap transitions; the measured tables do not support a **500–2,000 T** saving.

**H8 does need a six-bit change.** `h8_standalone.py` accepts arbitrary \(J\), but both IR paths write `word_bits=[7]*J`. Bit extraction, readout indices, the low-cache fallback and the classical checker also contain literal sevens. Propagate `brot` through those paths and the CLI. In the exchange runner also change modulus 128 to \(2^{\rm brot}\), the step to \(2\pi/2^{\rm brot}\), and the quarter-turn offset 32 to \(2^{\rm brot-2}\). At \(A=1021\), six-bit \(J=6/7\) leaves **82/76** workspace qubits after selection and word rails, with **13/11** loaders and **3/2** final zero-padding words. Rebuild the forward and reverse tables at those widths before assigning a loader saving. [H8 IR](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough/h8_standalone.py:1314) · [H8 width accounting](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough/h8_standalone.py:2304) · [Official padding check](/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/dfthcsos/scoreinfra/circuits.py:537)

All new numerical results above are short, read-only diagnostics. The **249,036,178.11** baseline is from the archived official 78,016-shot verification. I did not launch Kaggle work, synthesize new loaders or run local `kickmix`.