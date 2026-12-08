Start with **\((R,B,C)=(16,47,28)\) at `brot=7`**, keep \((12,63,38)\) as the wider-dictionary comparison, and advance \((24,31,19)\) only after a six-bit accuracy probe. The verifier prices \(B=47\) at three inner QROAM rows per \(RC\), versus four at \(B=63\). At the baseline normalization and the proposed linear loader rate, \((16,47,28)\) projects to **159.27M at seven bits** and **140.58M at six bits**. The six-bit \((24,31,19)\) projects to **124.51M**. These projections use \(J=5\). The exact 25% and 40% reduction targets are **183.194M** and **146.555M**.

I read the listed source files and evaluated the resource formulas in memory. The FeMoCo spectrum, candidate accuracy, emitted loader counts, and official scores remain unmeasured.

## 1. Exact resource model and shape selection

Write \(\beta=\texttt{brot}\), \(A=76+RB\), \(P=RC\), \(n=\lceil\log_2 A\rceil\), and let \(G_J\) be the ANGLES Toffolis **per pass**. The family contains \(K=\lceil75/J\rceil\) circuits, with zero padding in the last batch. \(J\) can be any positive register count consistent with the width cap, including values that divide neither \(A\) nor 75. The address drops from 11 bits at \(A=1219\) to 10 bits for \(513\le A\le1024\), or \(RB\le948\) in that range. [circuits.py](/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/dfthcsos/scoreinfra/circuits.py:461)

Use \(\ell(x)=\lceil\log_2x\rceil\). Define
\[
\operatorname{QR}(L,m)=
\left(k_*,\,\left\lceil L/2^{k_*}+m(2^{k_*}-1)\right\rceil\right),
\qquad \operatorname{QI}(L)=\operatorname{QR}(L,1).
\]
Here \(k_*\) minimizes the unrounded expression over the floor and ceiling of \(\max(0,\tfrac12\log_2(L/m))\), with ties going to the lower \(k\). Write \(\operatorname{QR}_k,\operatorname{QR}_T\) for its two outputs. Set
\[
x=76+P,\quad m=\ell(x),\quad b_o=m+10,\quad
b_i=\ell(B)+11,\quad v=\ell(B+1),\quad k_o=\operatorname{QR}_k(x,b_o).
\]
The inner workspace choice \(k_q\) is the largest \(k\), starting at \(\operatorname{QR}_k(PB,b_i)\) and descending, that satisfies
\[
\ell\!\left(P\left\lceil B/2^k\right\rceil\right)+(2^k-1)b_i<75\beta.
\]
The inner Toffoli routine additionally clips to \(k_t=\min(k_q,\lfloor\log_2B\rfloor)\). The qubit routine uses \(k_q\). The resulting costs are
\[
\begin{aligned}
T_o&=8m+\operatorname{QR}_T(x,b_o)+\operatorname{QI}_T(x)+2b_o+1,\\
T_i&=P\left\lceil(B+1)/2^{k_t}\right\rceil+2^{k_t}b_i+
      \operatorname{QR}_T(P,B+1)+(B+1)+76+b_i+8v,\\
H&=T_o+T_i+150(2\beta-1),\\
Q_p&=(b_o+10+m+2)+(v+2+b_i+10+\ell(R)+2),\\
Q_o&=\ell(x/2^{k_o})+2^{k_o}b_o+\max(0,m-2),\\
Q_i&=\ell\!\left(P\left\lceil(B+1)/2^{k_q}\right\rceil\right)
                 +(2^{k_q}-1)b_i+\max(0,v-2).
\end{aligned}
\]
For a loader with at most \(q_a\) scratch qubits, the cap is \(n+J\beta+q_a\le128\), and the score is
\[
Q(J)=Q_p+J\beta+\max(Q_o,Q_i,q_a),\qquad
\mathrm{cost}=\lambda_{\rm eff} Q(J)(H+2G_J).
\]
For every shape below, \(Q_i\) dominates scratch from any cap-compliant loader. The 10-bit address helps synthesis and width. The drop in scored \(Q\) comes from the state-preparation arithmetic and \(J\beta\). \(B=63\) keeps both \(\ell(B)\) and \(\ell(B+1)\) at six. At \(B=64\), the alias index still uses six bits and the \(B+1\) uniform register grows to seven. \(C\) enters through \(P\), while \(R\) also contributes \(\ell(R)\) persistent qubits. [costs_prepare.py](/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/dfthcsos/scoreinfra/costs_prepare.py:84) · [verify.py](/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/dfthcsos/verify.py:472)

The following comparison uses \(J=5\), \(\lambda_{\rm eff}=46.8616\), and the **assumed** \(G_J=2.65A\beta/7\). The \(H\) and \(Q\) columns are exact under the verifier model.

| \((R,B,C)\) | \(A\) | \(RC\) | \(H\), 7 / 6 bits | \(Q\), 7 / 6 bits | Projected cost, 7 / 6 bits |
|---|---:|---:|---:|---:|---:|
| \((15,63,32)\) | 1021 | 480 | 5020 / 4720 | 388 / 383 | 189.67M / 167.96M |
| \((14,63,34)\) | 958 | 476 | 5001 / 4701 | 388 / 383 | 183.25M / 162.48M |
| \((12,63,38)\) | 832 | 456 | 4905 / 4605 | 388 / 383 | 169.36M / 150.49M |
| \((12,79,36)\) | 1024 | 432 | 5266 / 4966 | 405 / 400 | 202.95M / 180.28M |
| \((10,94,42)\) | 1016 | 420 | 5646 / 5346 | 405 / 400 | 209.35M / 186.73M |
| **\((16,47,28)\)** | **828** | **448** | **4371 / 4071** | **388 / 383** | **159.27M / 140.58M** |
| \((18,47,25)\) | 922 | 450 | 4379 / 4079 | 389 / 384 | 168.90M / 148.77M |
| **\((24,31,19)\)** | **820** | **456** | **3854 / 3554** | **625 / 365** | **240.17M / 124.51M** |

The \(B=31\) row has a verifier-specific cliff. At seven bits, \(k_q=5\) and \(k_t=4\), giving 508 inner temporary qubits. At six bits the tighter workspace test selects \(k_q=k_t=4\), giving 253. This is the reason to reserve that shape for six bits.

**Choosing \(J\).** A shape determines the optimal \(J\) only after specifying \(G_J\). Holding the linear estimate fixed gives the formal optimum \(J=1\), because each additional word costs \(\beta\) qubits. With the concrete 16-address block compiler in §4 and a model that charges rank four per block, the model optimum for **each listed shape** is \(J=13\) at seven bits and \(J=15\) at six bits. For \((16,47,28)\) that model gives \(G_{13}=1626\), \(Q=444\), and 158.61M at seven bits, and \(G_{15}=1355\), \(Q=443\), and 140.77M at six bits. Compile the actual table across admissible \(J\) and select the minimum \(Q(J)(H+2G_J)\).

For target score \(S_*\), the exact loader budget is
\[
G_J < \frac12\left(\frac{S_*}{\lambda_{\rm eff}Q(J)}-H\right).
\]
At \(J=5\) and baseline normalization, \((16,47,28)\) permits \(G_5<2852.21\) for a 25% cut at seven bits and \(G_5<2047.28\) for a 40% cut at six bits. The six-bit \((24,31,19)\) permits \(G_5<2507.12\) for a 40% cut. The six-bit \((12,63,38)\) needs \(G_5<1876.24\) for 150M, about 13.59 below its linear estimate.

## 2. Six-bit Givens sensitivity and the one-body test

**The relevant depth is the number of amplitude splits.** Each ordered edge \((p,c)\) introduces a fresh child. With incoming amplitude \(a_e\) on \(p\), it produces \(a_e\cos\theta_e\) on the retained wire and \(a_e\sin\theta_e\) on the new wire. Unfolding the retained wires gives a binary splitting tree. A physical star is a comb in this representation, and a path can also reach 75 splits. A bounded-degree binary graph may use two sequential splits at one vertex. To get depth seven, recursively split the **orbital set** into halves, keep the current representative in its half, introduce a representative for the other half, and recurse. Start with representative 0. This constructs a legal ordered edge list with maximum split depth seven. [dfthc_math.py](/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/dfthcsos/scoreinfra/dfthc_math.py:104) · [dfthc_math.py](/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/dfthcsos/scoreinfra/dfthc_math.py:419)

The angle Jacobian columns are orthogonal for every legal order. At a later split, pull the older and newer tangents back through that rotation. The older tangent has zero component on the fresh child, and the newer tangent lies entirely on that child. Hence
\[
\|du\|_2^2=\sum_e a_e^2\,d\theta_e^2,\qquad
\sum_e a_e^2=\sum_{p=0}^{75}d_pu_p^2,
\]
where \(d_p\) is the split depth of final orbital \(p\). With grid spacing \(\Delta_\beta=2\pi/2^\beta\), integrating along the straight segment in angle space gives the deterministic nearest-rounding bound \(\|\hat u-u\|_2\le(\Delta_\beta/2)\sqrt{d_{\max}}\). An independent uniform rounding model gives first-order RMS at most \(\Delta_\beta\sqrt{d_{\max}/12}\).

| `brot` | Grid step | Depth-7 deterministic bound | Depth-7 first-order RMS bound | Depth-75 deterministic bound |
|---:|---:|---:|---:|---:|
| 6 | 0.098175 rad | 0.12987 | 0.07498 | 0.42511 |
| 7 | 0.049087 rad | 0.06494 | 0.03749 | 0.21255 |

The one-body test measures the **signed matrix residual**. Let \(H_1'=V\operatorname{diag}(\epsilon)V^\top\), and let \(q_i\) denote the decoded rows in the verifier’s Hungarian assignment. Then
\[
F_1=\sum_i\epsilon_i q_iq_i^\top-H_1',\qquad e_1=\|F_1\|_F .
\]
An exact sufficient condition is
\[
\sqrt2\sum_i|\epsilon_i|\sqrt{1-(q_i^\top v_i)^2}\le0.020.
\]
It can be conservative because projector errors cancel. In the eigenbasis, the first-order residual is \(Y\operatorname{diag}(\epsilon)+\operatorname{diag}(\epsilon)Y^\top\), with \(Y_{ji}=v_j^\top(q_i-v_i)\). Skew perturbations enter through eigenvalue differences. The symmetric part from independently quantized rows enters through eigenvalue sums. Under the independent centered rounding model,
\[
\mathbb E[e_{1,\mathrm{lin}}^2]
 =\frac{\Delta_\beta^2}{6}\sum_p d_p[(H_1')^2]_{pp}.
\]
The indicative depth-weighted threshold is **\(0.249\ \mathrm{Ha}^2\)** at six bits and **\(0.996\ \mathrm{Ha}^2\)** at seven bits. That fourfold variance margin explains why a change of one bit can change feasibility. A length-limited Huffman tree on weights \([(H_1')^2]_{pp}\) minimizes this proxy among the corresponding split hierarchies. Include a second tree weighted by two-body sensitivity and compare hard residuals. The historical six-bit result and FeMoCo’s six-bit feasibility remain unestablished by the listed files. [dfthc_math.py](/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/dfthcsos/scoreinfra/dfthc_math.py:166)

Use three passes on `angle_words[:76, :]`.

1. **Initialize each row by exact grid-overlap dynamic programming.** At a leaf store the target coordinate as both extrema. At a split, for each grid angle, compute the minimum and maximum of \(\cos\theta\,L+\sin\theta\,R\) from the child extrema, choosing the endpoints according to the signs of sine and cosine. Take extrema across angles and backtrack the largest absolute root overlap. This costs \(O(76\,2^\beta)\) per row and gives the best individual projector overlap for that fixed tree.
2. **Optimize the joint residual.** With assignment fixed for screening, a row replacement \(q_i\to q_i'\) changes \(e_1^2\) by
   \[
   2\epsilon_i(q_i'^\top F_1q_i'-q_i^\top F_1q_i)
   +2\epsilon_i^2\bigl[1-(q_i'^\top q_i)^2\bigr].
   \]
   Sweep word steps \(\{-2,-1,1,2\}\) modulo \(2^\beta\). Recompute assignment and exact \(e_1\) before committing a move.
3. **Alternate with a bounded native-offset refit.** Write \(H_1'=H_0-\sum_{rc}a_{rc}X_{rc}\). At fixed decoded two-body factors and current matching, the residual Jacobian for \(a_{rc}\) is
   \[
   \partial_{a_{rc}}F_1=X_{rc}-\sum_i(v_i^\top X_{rc}v_i)q_iq_i^\top.
   \]
   Fit the offset step by damped least squares, monitor the residual orthogonal to the Jacobian’s range as a local diagnostic, and accept using the exact new eigensystem, assignment, gap, and normalization. This changes the one-body target while holding \(e_2\) fixed. Simultaneously rotating the copies and their offsets by the same orthogonal transformation preserves \(H_1'\) and the gap, and can improve the LCU norm.

Six bits is therefore a concrete optimization hypothesis. The deciding quantity is the **matched hard-grid residual after joint descent and offset fitting**. The tree bound and the per-row optimum quantify the search headroom.

## 3. Float64 DF-THC training and exact discrete polish

Use native \(w=\texttt{W}\), native offset \(a=\texttt{H2\_I}-\sum_b w_{rbc}\), and stored identity field \(t_{rc}=a_{rc}+\sum_b w_{rbc}\). \(S\) and \(\beta_1\) come from the fixed-shift archive, including its float32 rounding of \(S\). The existing C44 script passes `H2_I` where `evaluate_dfthc_angle_words` expects the native offset in its full-metric calls. Its offset gap derivative also has the opposite sign on the spectral contraction. Use the conversion and derivative below for new candidates. [verify.py](/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/dfthcsos/verify.py:151) · [reference.py](/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/dfthcsos/scoreinfra/reference.py:29) · [c44_discrete_colab.py](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261206_c44_discrete_colab/c44_discrete_colab.py:234)

### Exact packed objective and initialization

Use the Frobenius-isometric packing \(\operatorname{svec}(X)_{pq}=\sqrt{2-\delta_{pq}}X_{pq}\) for \(p\ge q\). Pack the ERI matrix with the scale on **both** pair axes and form
\[
T=T_{\rm ERI,pack}
+\tfrac12\left(\operatorname{svec}(S)\operatorname{svec}(I)^\top+
               \operatorname{svec}(I)\operatorname{svec}(S)^\top\right).
\]
With \(M=2926\), \(V_r[:,b]=\operatorname{svec}(u_{rb}u_{rb}^\top)\), \(Y_r=V_rw_r\), \(Y=[Y_1|\cdots|Y_R]\), and \(D=YY^\top-T\),
\[
\begin{aligned}
e_2^2&=\|D\|_F^2=\|Y^\top Y\|_F^2-2\langle Y,TY\rangle+\|T\|_F^2,\\
Z&=\nabla_Y e_2^2=4\bigl[Y(Y^\top Y)-TY\bigr],\\
\nabla_{w_r}e_2^2&=V_r^\top Z_r,\qquad
\nabla_{V_r}e_2^2=Z_rw_r^\top,\qquad
\nabla_{u_{rb}}e_2^2=2\operatorname{svec}^{-1}((Z_rw_r^\top)[:,b])\,u_{rb}.
\end{aligned}
\]
For normalized raw vectors, apply the pullback \((I-uu^\top)/\|u_{\rm raw}\|\). Exact signed eigenfactors give \(T=F\,\mathrm{diag}(s)\,F^\top\), \(TY=F[\mathrm{diag}(s)(F^\top Y)]\) and \(\|T\|_F^2=\sum_j\sigma_j^2\), where \(F_j=\sqrt{|\sigma_j|}v_j\) and \(s_j=\mathrm{sign}(\sigma_j)\). The dictionary GEMMs cost \(O(RBCM)\). The full exact iteration also includes \(O(MP^2+MKP)\) for the cross-copy Gram and target multiplication with \(K\) signed factors. Dense \(T\) takes 68.49 MB, and 600 factors take 14.04 MB in float64. A truncated factorization is suitable for initialization, with \(|e_2(T)-e_2(T_K)|\le\|T-T_K\|_F\). Use dense \(D\) squared directly for final residuals to avoid cancellation in the trace formula. [dfthc_math.py](/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/dfthcsos/scoreinfra/dfthc_math.py:324) · [c44_discrete_colab.py](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261206_c44_discrete_colab/c44_discrete_colab.py:338)

For initialization:

1. Diagonalize symmetric \(T\). A Cholesky seed is appropriate when \(T\) is positive semidefinite. For indefinite \(T\), keep the signed spectrum in the objective and seed from the largest positive modes. With \(p=R\min(B,C)\), the best unrestricted PSD rank-\(p\) residual is
   \[
   e_{\rm rank}(p)=\left(\sum_{\sigma<0}\sigma^2+\sum_{j>p,\ \sigma_j>0}\sigma_j^2\right)^{1/2},
   \]
   with the positive spectrum descending. All table shapes have \(p\ge405\), so, conditional on baseline acceptance against the same \(T\), this floor is already at most 20 mHa for them. Its distance below 20 mHa measures available headroom.
2. Group the positive factors into balanced groups of \(C\) by **shared orbital support**. For unpacked factor matrices \(F_{ri}\), use the top \(B\) eigenvectors of \(\sum_i F_{ri}^2\) as a common-support seed when \(B<76\). Compare a few capacity-constrained groupings using the discarded support energy. This matters because every \(X_{rc}\) in a group has range in the same at-most-\(B\)-dimensional subspace.
3. Fit a **signed** rank-one dictionary in each group. With current dictionary projector \(\Pi\), target factor residual columns \(E_r=(I-\Pi)F_r\), and \(v_\perp=(I-\Pi)\operatorname{svec}(uu^\top)\), the exact factor-LS gain from a new atom is \(\|E_r^\top v_\perp\|^2/\|v_\perp\|^2\). Seed \(u\) from largest-magnitude eigenvectors of unpacked residuals, maximize the gain on the sphere, and update QR and signed least squares. Refine \(u,w\) jointly on the Gram objective. The factor-fit step allows both signs because the target matrices and verifier weights do.

### Normalization and gap gradients

Let \(H=H_1'\) in this subsection, with eigenvalues \(\epsilon_i\) and eigenvectors \(v_i\). For \(\phi(x)=|x|\) or \(\phi_\tau(x)=\sqrt{x^2+\tau^2}\), set
\[
s_{rc}=\sum_b\phi(w_{rbc})+\phi(t_{rc}),\quad
\Lambda_\phi=\sum_i\phi(\epsilon_i)+\tfrac14\sum_{rc}s_{rc}^2,\quad
g_\phi=E_{\rm upper}-e_{\rm core}+\eta\beta_1+
       \sum_i\phi(\epsilon_i)-\operatorname{tr}H+\tfrac12\sum_{rc}a_{rc}^2 .
\]
The exact quantities use \(\phi=|\cdot|\). For an objective \(f(\Lambda_\phi,g_\phi)\), define \(\mu=f_\Lambda,\ \nu=f_g\) and
\[
L_H=(\mu+\nu)V\operatorname{diag}(\phi'(\epsilon_i))V^\top-\nu I .
\]
Then
\[
\begin{aligned}
\partial_{w_{rbc}} f
 &=\tfrac{\mu s_{rc}}2[\phi'(w_{rbc})+\phi'(t_{rc})]
   -a_{rc}u_{rb}^\top L_Hu_{rb},\\
\partial_{a_{rc}} f
 &=\tfrac{\mu s_{rc}}2\phi'(t_{rc})-\langle L_H,X_{rc}\rangle_F+\nu a_{rc},\\
\nabla_{u_{rb}} f
 &=-2\sum_c a_{rc}w_{rbc}L_Hu_{rb}.
\end{aligned}
\]
In stored coordinates \((w,t)\), subtract \(\partial_{a_{rc}}f\) from each corresponding \(\partial_{w_{rbc}}f\), and use \(\partial_{t_{rc}}f=\partial_{a_{rc}}f\). For \(f=\lambda_{\rm eff}^2=g(2\Lambda-g)\), use \((\mu,\nu)=(2g,2(\Lambda-g))\). This preserves the correct slope on both sides of \(g=\Lambda\). Optimize this objective with penalties or augmented-Lagrangian terms for the two residuals and interior margins. Candidate acceptance uses exact \(\Lambda>49\), \(g>3.914898\), \(g<2\Lambda\), and the verifier’s radicand consistency check. [dfthc_math.py](/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/dfthcsos/scoreinfra/dfthc_math.py:234) · [verify.py](/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/dfthcsos/verify.py:363)

### Hard-forward QAT and discrete refinement

Encode the continuous vectors on the selected tree and train float64 angles in radians. Use
\[
q_{\rm STE}(\theta)=\theta+\alpha(t)\operatorname{stopgrad}
  \left(\Delta_\beta\,\mathrm{round}(\theta/\Delta_\beta)-\theta\right),
\qquad
\alpha(t)=\tfrac12(1-\cos\pi t).
\]
Finish with \(\alpha=1\) and integer words modulo \(2^\beta\). If \(x_j=G_jx_{j-1}\) and \(g_j\) is the cotangent at \(x_j\), the exact continuous-angle pullback is \(\partial_{\theta_j}\mathcal L=g_j^\top J_{p,c}x_j\), followed by \(g_{j-1}=G_j^\top g_j\). \(J_{p,c}\) maps the two coordinates to \((-x_c,x_p)\). The STE uses that derivative at the hard-forward decoded state. For one-body training with a locally fixed assignment, use \(\nabla_{q_i}e_1^2=4\epsilon_iF_1q_i\) and \(\nabla_{H_1'}e_1^2=2\sum_i(q_i^\top F_1q_i)v_iv_i^\top-2F_1\). Refresh the assignment during training and on accepted hard steps.

For a discrete two-body move in row \((r,b)\), let \(d=\operatorname{svec}(u'u'^\top-uu^\top)\), \(z=Y_rw_{rb,:}^\top\), and \(a_2=\|w_{rb,:}\|^2\). Holding weights fixed gives
\[
\begin{aligned}
\Delta D &= zd^\top+dz^\top+a_2dd^\top,\\
\Delta e_2^2&=4d^\top Dz+2a_2d^\top Dd+2\|z\|^2\|d\|^2+2(z^\top d)^2\\
 &\quad+4a_2(z^\top d)\|d\|^2+a_2^2\|d\|^4.
\end{aligned}
\]
Generate all four word neighbors using cached incoming parent amplitudes \(a_j\) and suffix-rotated coordinate directions \(p_j,c_j\). The candidate is \(u'=u+a_j[(\cos\theta'-\cos\theta)p_j+(\sin\theta'-\sin\theta)c_j]\). Tile the candidate contraction on GPU. With signed target factors, \(d^\top Dd=\|Y^\top d\|^2-(F^\top d)^\top\mathrm{diag}(s)(F^\top d)\). Rank the single moves, propose a batch, and evaluate the **joint** residual before committing. If the batch stalls, halve it or recompute and commit the best single move. Interleave with fixed-word signed weight refits and the one-body pass. The C44 reduced-QR weight refit is reusable for this stage after parameterizing widths and removing the hard-coded batch map. Benchmark the sweep on T4 with a representative tile to set the iteration budget. [c44_discrete_colab.py](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261206_c44_discrete_colab/c44_discrete_colab.py:114) · [c44_discrete_colab.py](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261206_c44_discrete_colab/c44_discrete_colab.py:164)

## 4. ANGLE synthesis with a countable compression target

**Contract.** Every circuit declares identical, disjoint little-endian qubit registers `selection` of width \(n\) and `word_0` through `word_{J-1}` of width \(\beta\). Form zero-padded absolute batches \(B_k(a)\), set \(B_{-1}=0\), and implement
\[
|a,z,0\rangle\longmapsto|a,z\oplus D_k(a),0\rangle,\qquad
D_k(a)=B_{k-1}(a)\oplus B_k(a).
\]
Pad before taking the XOR. The last transition can have nonzero bits in padding positions because it clears the previous batch there. The verifier runs the **same circuits** in reverse order, checks restoration of the prior batch and final zero, and checks unchanged selection, clean workspace, and zero residual phase after each circuit in both directions. It prohibits `Z_POW`. The default is 64 shots per valid address, with executed CCX, CCZ and CSWAP counted across both traversals. An unconditional address-only CCX construction has a per-pass count equal to its static CCX sum. [circuits.py](/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/dfthcsos/scoreinfra/circuits.py:308) · [circuits.py](/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/dfthcsos/scoreinfra/circuits.py:433)

The existing IR and emitter specialize address handling to 11 bits. Their reusable ideas are GF(2) linear forms, output fanout, feature lifetimes, and HMR cleanup. For a new shape, generate an address-only IR with the identity old-word block. This gives the XOR map on arbitrary incoming words. The optional paired domain solver in the existing emitter reasons over the two chain states, and the scheduled emitter uses a reference circuit. A fresh address-only schedule avoids both dependencies. [loader_ir.py](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_voodoo2_tools/h8_loaders/loader_ir.py:79) · [loader_emit.py](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_voodoo2_tools/h8_loaders/loader_emit.py:95) · [loader_emit.py](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_voodoo2_tools/h8_loaders/loader_emit.py:341)

1. **Split and factor the bitplanes.** Choose \(s\) low bits and \(h=n-s\) high bits. For each batch \(k\) and high block \(H\), subtract the base row by XOR and factor the \((2^s-1)\times J\beta\) matrix \(A_{kH}(v)=D_{kH}(v)\oplus D_{kH}(0)\) over GF(2). If \(A_{kH}=L_{kH}M_{kH}\), each factor is a low-address Boolean function times a fixed output XOR mask. Try paired low rows and invertible affine address transforms to expose duplicate or sparse factors. Traverse Gray-ordered linear forms when it saves CNOTs. The CCX savings come from removing factors or sharing their controls.
2. **Cache the low functions and stream the high selectors.** Up to \(2^s-s-1\) CCX prepare all degree-two-and-higher low ANF monomials. XOR the coefficients of one chosen function into scratch. With a high prefix \(P\) and the next bit \(x\), create \(Px\) with a CCX and obtain the sibling by XOR with \(P\). Stream the high tree depth first. At each leaf, CNOT the base row and use one CCX per rank factor. To fan out one product into several dirty outputs, CNOT from one output pivot to the others, apply the CCX into the pivot, and repeat the CNOTs.
3. **Erase with phase correction.** Restore a toggled prefix to its original product before erasing. For a cache \(f=ab\), `HMR` produces phase \((-1)^{mf}\). Apply `CZ a b if m` and release the cache, with the original control forms still available or rebuilt. Erase caches in dependency order. Emit contiguous `angle_k_0` through `angle_k_{K-1}` in one format. Parse each KMX as a kickmix circuit and serialize with `format="kmb"` when producing KMB. Compare the complete emitted family against the source table and reverse transitions before official simulation.

For this schedule, with \(H_A=\lceil A/2^s\rceil\) contiguous active high blocks, the count and width are
\[
\begin{aligned}
G_J &= \sum_k\left(T_{{\rm hi},k}+f_{{\rm low},k}
                         +\sum_H \operatorname{rank}_{\mathbb F_2} A_{kH}\right),\\
T_{{\rm hi},k}&\le \sum_{d=1}^{h-1}\left\lceil H_A/2^{h-d}\right\rceil,\qquad
f_{{\rm low},k}\le2^s-s-1,\qquad
q_{\rm ANGLE}\le n+J\beta+h-1+f_{\rm low}+1 .
\end{aligned}
\]
At \(n=10,s=4\) this uses at most 17 scratch qubits. For the primary \(A=828\) shape, \(H_A=52\) and decoder overhead is at most \(52+11=63\) CCX per circuit. With \(J=13,\beta=7\), the linear rate permits mean block rank **5.82**. With \(J=15,\beta=6\), the 150M score budget is tighter than the linear rate and permits mean rank **4.85**. Arbitrary tables can approach rank 15 per block. The compiler gives an exact resource test, and the target depends on learned or discovered structure.

First reduce rank with chemistry-preserving moves. Permute \(b\) rows with their corresponding weights, permute whole \(r\) blocks, and permute the first 76 rows. Within a tree, intermediate sign gauges transform a word \(m\) into one of \(m,-m,2^{\beta-1}-m,2^{\beta-1}+m\) modulo \(2^\beta\). Compensate the downstream signs to preserve the final projector. Search these moves against actual \(G_J\). If rank remains high, parameterize \(D_{kH}(v)=b_{kH}\oplus L_{kH}(v)M_{kH}\) during late QAT. At fixed low code \(L_{kH}\), each output bitplane has at most \(2^{r+1}\) affine patterns to try. Rank them by weighted circular word loss, then accept against exact errors and compiled cost. Use batch-specific codes to avoid limiting each block to \(2^r\) distinct **full** vectors. A local edit of \(B_k\) affects \(D_k\) and \(D_{k+1}\), so reprice both and preserve padding closure.

## 5. Probe sequence and decisions

| Probe | Work | Go / no-go |
|---|---|---|
| **1A — spectrum and six-bit tree** | Compute the signed packed spectrum once. Record \(e_{\rm rank}\) at each proposed \(RC\). On a known decoded two-body fit, freeze \(X\) to isolate one-body sensitivity. Compare path/star, depth-seven splitting, and weighted splitting at both precisions using row DP, joint descent, and bounded offset fitting. Then recompute \(H_1'\) with actual six-bit two-body rows. | **Hard no-go** for any shape with \(e_{\rm rank}>0.020\). Advance six-bit joint QAT if a representative fit reaches matched \(e_1\le0.0195\) with a valid gap and competitive normalization after offset refitting. If only the frozen-\(X\) fit passes, use it as a six-bit one-body witness and keep two-body feasibility open. If six-bit trees stall above 20 mHa within the probe budget, proceed with seven bits. |
| **1B — one four-hour free-T4 session** | Start with \((16,47,28),\beta=7\). Allocate 25 min to seeds and kernel timing, 50 min to continuous fit, 75 min to hard-forward QAT, 55 min to discrete and weight polish, and 20 min to compile and reprice, leaving 15 min of reserve. Save resumable checkpoints about every five minutes with shape, tree, words, continuous angles, native weights and offsets, optimizer state, and metrics. | Use continuous \(e_2\le0.0185\) as the working QAT promotion target. If several reasonable seeds plateau above 20 mHa in the continuous fit, move to \((12,63,38)\). Promote a hard-grid candidate with both residuals \(\le0.0195\), strict normalization and gap margins, and an emitted family satisfying the score budget at its **own** \(\lambda_{\rm eff}\). Advance \((24,31,19),\beta=6\) only after the six-bit probe passes and the \(B=31\) continuous fit shows comparable headroom. |

Export decoded two-body rows as `U`, native \(w\) as `W`, and \(a+\sum_bw\) as `H2_I`, with the fixed-shift fields and `tree_edges`. Compare the packed metrics against metrics from **loader-recovered words**. At that point a manual official Kaggle CPU verification distinguishes a resource projection and a word-level check from a fully verified candidate. [reference.py](/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/dfthcsos/scoreinfra/reference.py:237) · [verify.py](/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/dfthcsos/verify.py:558)