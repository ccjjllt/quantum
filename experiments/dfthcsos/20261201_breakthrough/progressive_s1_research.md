# S1 seven-bit quantization and the progressive CPU experiment

## Hypothesis and target

A useful grid move can involve several words and a change in the weights of every group. Test whether choosing the words against the current tensor residual and re-optimizing unlocked angles can improve the fully discrete S1 error. The seed is S1 hinge, \(R=9,B=111,C=48\). The research target is \(e_2<19.5\) mHa, measured from exact integers and refitted weights. The previous homotopy attained 48.6579 mHa in its saved archive and 42.5581 mHa in its polishing log. These are the comparisons for the new run. Use four Kaggle CPU cores and a nominal three-hour budget.

## What the old run establishes

| S1 measurement | mHa |
|---|---:|
| Continuous seed | 17.7017 |
| First independent snap, original weights / three group-weight sweeps | 363.62 / 205.5983 |
| Continuous after three slack blocks | 17.6866 |
| Continuous at \(\rho=6\) / fitted hard shadow | 41.9084 / 48.9756 |
| Continuous at \(\rho=250\) / hard raw / hard fitted | 48.4846 / 48.9461 / 48.6579 |
| Hard after 70 minutes of profile exchange | 42.5581 |

The last snap added 0.4615 mHa, and the final weight refit recovered 0.2882. Between \(\rho=6\) and 250 the continuous error grew by 6.5762 mHa while the fitted shadow improved by only 0.3177. The quantity \(\sqrt{48.6579^2-17.7017^2}=45.3237\) mHa is a quadrature equivalent. The squared-error increase is 2,054.24 mHa². The target allows only 66.90 mHa² above the same starting level. The run recorded neither the residual cross term nor changes in individual word assignments.

For \(E=\sum_rX_rX_r^T-T\), let \(X_r=P_rw_r\), \(p_b=\operatorname{svec}(u_bu_b^T)\), \(z=X_rw_b^T\) and \(v_j=\partial_j u_b\). The original code computes
\[
h_j=\|\partial_jE\|_F^2=4\|z\|^2\|v_j\|^2+
 8\big(v_j^T\operatorname{mat}(z)u_b\big)^2.
\]
The grid potential has curvature \(2\rho h_{\rm well}\cos(128\theta)\), so it scales correctly against the \(2h_j\) GN diagonal of the actual loss in Ha². At a grid valley the single-coordinate barrier divided by the unprofiled quadratic cost of moving half a word is \(4\rho h_{\rm well}/(\pi^2h_j)\). For \(h_{\rm well}=h_j\), this reaches 101.3 at the final stage. Simultaneous penalties also oppose nearly cost-free *combined* directions in which angle and coefficient perturbations cancel. The optimizer uses a full forward loss, an angle-only diagonal coordinate scaling and a single limited-memory optimizer.

The smooth normalization penalty is \(5\,10^{-7}[\Lambda_{H2}-268]_+^2\). Its derivative vanishes below the cap. The capital offset \(W\) enters only this term. The continuous value 235.04 belongs to the pre-snap coefficients. The stored discrete weights and stored offsets give 238.5015 using the exact absolute-value convention. Small changes in a scalar normalization do not determine the displacement of \(w\).

[Generator](./build_ccjjllt_lbfgs_hhomotopy.py) · [S1 and S2 log](../../../artifacts/20261201_breakthrough/cc_lbfgs_hhomotopy_out/qcc-chem-lbfgs-hhomotopy-20261201.log)

## Physical-word comparison

The two inspected NPZs were the S2 hinge output's copy of V91, matching the run's input path, and the S1 homotopy checkpoint. For V91 remove 76 one-body rows. Decode the physical tree in forward order. Start with unit mass at the root. Each split with incoming mass \(m\) contributes \(m=\|\partial_{\theta_j}u\|^2\) to the row sum and sends \(m\cos^2\theta,m\sin^2\theta\) to its two outputs. Set axis zeros exactly from the integer word.

| Two-body measurement | V91 | S1 hard |
|---|---:|---:|
| Atoms / physical words | 1,143 / 85,725 | 999 / 74,925 |
| Word 0 / word 64 | 3,511 / 1,173 | 3,136 / 1,314 |
| Word equal to 0 modulo 32 | 7,071 | 6,788 |
| Zero incoming mass | 2,365 | 2,107 |
| Mean / median sum of incoming masses per atom | 6.30316 / 6.19930 | 6.30248 / 6.19769 |

There is no reduction of mean sensitivity per V91 atom in these measurements. Identifying constructive or destructive rounding correlations would require a specified continuous precursor and coefficient fit for the same dictionary. V91 has 144 more atoms, a different value of \(C\), and different group spans. The archived fixed-word experiment gives V91 19.8629 mHa after one weight sweep.

## Exact loss and what a small final batch buys

For any change, \(e_{\rm new}^2-e_{\rm old}^2=10^6(2\langle E,D\rangle+\|D\|_F^2)\) in mHa², where \(D\) is the change in the modeled tensor in Ha. At fixed weights on a wave of rows, \(\delta X_r=\sum_b(p'_b-p_b)w_b\) and
\[
D=\sum_r(\delta X_r X_r^T+ X_r\delta X_r^T+\delta X_r\delta X_r^T).
\]
After the final snap the exact optimal hard error is the distance to the set
\(\{\sum_r P'_r A_r P_r'^T:A_r\succeq0,\ \mathrm{rank}(A_r)\le C\}\), times 1,000. At fixed other groups, a thin basis \(Q_r\) of \(P'_r\) reduces the exact block response to keeping the \(C\) largest positive eigenvalues of \(Q_r^T(T-\sum_{s\ne r}X_sX_s^T)Q_r\). Several alternating sweeps give an attained value.

In a linearization, let \(J_B\) act on the new lock displacements \(d\) and let \(J_F\) contain every still-free variable, including all weights. With \(\Pi_F=J_FJ_F^\dagger\), the exact squared *linear-model* minimum is \(\|(I-\Pi_F)(E+J_Bd)\|^2\) after vectorizing \(E\). Under independent zero-mean uniform subword offsets the extra mean square at a stationary point is \(\Delta^2\|(I-\Pi_F)J_B\|_F^2/12\). The offsets and column space change at each wave. The factor-of-ten argument about \(\|z\|\) can suppress the final batch's leading variance by a factor of 100 at matched geometry. It does not erase the preceding residual.

On the very same S1 hinge seed, a previous partially wired 7-bit progressive run reached 18.9797 after four locks, 19.8940 after eight and 21.5895 after twelve. The final 19 light rows changed 59.7712 to 60.1689. On an earlier unwired C48 seed the first eight locks reached 20.3837, all locks gave 57.6319 and coordinate descent reached 50.8740. The early word choices are therefore the primary part to change. Reopening a block can lower its previous constrained fit. Accept a new hard state against its incumbent using the decoded Frobenius error with weight refitting.

[Same-seed progressive log](../../../artifacts/20261201_breakthrough/cc_s1_hinge_leaf_out/qcc-chem-s1-hinge-leaf-20261201.log) · [Unwired S1 log](../../../artifacts/20261201_breakthrough/s1_c48_fine_out/qcc-chem-s1-c48-fine-20261201.log)

## Solver choice and validation scope

The prior S1 STE's best shadow was its initial iterate. The previous V91 deletion and profile-exchange trajectory reached 66.1224 mHa at B111. A prior certificate gives \(e_2\ge22.27\) mHa for any selection of at most 999 original V91 atoms, even with arbitrary regrouping. At 945 original atoms the bound is 25.23 and also applies to any smaller subset. A V91 compression path therefore needs new physical projectors. Use a shape's own best continuous seed when it has headroom. If the current B63 basin is far above target, changing the grouping or starting dictionary is the first experiment.

[STE summary](../../../artifacts/20261201_breakthrough/s1_ste_b111_out/s1_ste_b111_summary.json) · [V91 compression](../../../artifacts/20261201_breakthrough/v91_profx_b105_out/v91_profx_b105_summary.json) · [Subset certificate](./codex_a3_lowb_brot6_tree.md)

The new experiment is specified in [the S1 builder](./build_ccjjllt_progressive_s1.py). The local comparison used standard-library ZIP/NPY reads and scalar arithmetic, about 0.055 s with 16.4 MB peak RSS. Old run metrics above are archived Kaggle research results. The new pilot has no measured runtime, achieved hard candidate, official verification result or leaderboard score at the time of this record.
