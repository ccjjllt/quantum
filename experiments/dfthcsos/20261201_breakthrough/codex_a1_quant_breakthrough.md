**The bottleneck is the span of the quantized orbital projectors.** With the saved S1 words, even an optimizer allowed unlimited copies, indefinite coefficients, and perfect weight fitting within each group can only reach **48.2597 mHa**. The corresponding S2 floor is **53.4880 mHa**. Their realized errors are 50.8783 and 56.4151 mHa. A better fixed-word optimizer can recover at most 2.62 and 2.93 mHa, respectively.

**My recommendation is to start from the saved discrete S1, \(R=9,B=111,C=48\), replace whole lattice vectors, and score each replacement after analytically refitting its entire group.** S1 has the lower measured floor and more continuous headroom. Below is executable CPU code for this search, including the path to the unmodified verifier. In a read-only pilot, the first 12 row visits accepted 12 replacements and lowered S1 from 50.8783 to 50.8643 mHa. That checks the update on the real instance. **I did not obtain a sub-20 candidate or run full official verification.** The four-hour limit below is a runtime bound, not a prediction that the search will pass.

## A. What distinguishes V91 from S1 and S2

I used the two-body rows decoded from `angle_words` for discrete candidates, normalized the continuous rows in FP64, and used the verifier’s symmetric-pair Frobenius convention, including the \(\sqrt 2\) on off-diagonals. All errors in this table are mHa.

| Two-body dictionary | Realized \(e_2\) | Floor allowing all groups to mix | Floor retaining the 9 groups, unlimited \(C\) |
|---|---:|---:|---:|
| V91 exact words | 20.000000 | 12.7163 | 17.9013 |
| S1 C48 continuous | 17.797715 | 9.4139 | 16.056 approximately |
| S1 independently rounded, original weights | 360.3575 | 141.1028 | — |
| S1 saved after locking, CD and pull | 50.878284 | 34.3896 | **48.2597** |
| S2 C48 `sinwell_cont` | 19.962359 | 11.0962 | — |
| S2 `sinwell_cont` independently rounded, original weights | 388.4673 | 148.9040 | — |
| S2 saved after locking, CD and pull | 56.415083 | 38.0947 | **53.4880** |

The last S2 row comes from `s2_c48_fine_out`. Its own continuous precursor was **19.968266**. The separately named `sinwell_cont` file is the **19.962359** candidate. The archived sinwell log stops at an overlap assertion **before the first homotopy stage**. Its minimum overlap, `0.999999846685539`, equals the minimum norm I measured in the saved FP32-derived rows. The current source already renormalizes in FP64 before that check. The archived run supplies a continuous starting point; it supplies no result about the effectiveness of its sinwell schedule. [S1 summary](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261201_breakthrough/s1_c48_fine_out/s1_c48_fine_summary.json) · [S2 fine summary](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261201_breakthrough/s2_c48_fine_out/s2_c48_fine_summary.json) · [S2 sinwell log](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261201_breakthrough/s2_sinwell_b105_out/qcc-chem-s2-sinwell-b105-20261201.log) · [Current normalization](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough/kaggle_jiyujia_s2_sinwell_b105/run_s2_sinwell_b105.py:1415)

### Why the floors apply

Let \(p_{rb}=\operatorname{svec}(u_{rb}u_{rb}^{T})\in\mathbb R^{2926}\), put these columns in \(P_r\), and write \(X_r=P_rw_r\). For the fixed shifted target \(T\),

\[
e_2=\left\|\sum_r X_rX_r^T-T\right\|_F.
\]

If \(Q\) spans all columns of all \(P_r\), every possible reconstruction is supported on \(Q\). Its distance to \(T\) is at least \(\|T-Q(Q^TTQ)Q^T\|_F\). This gives the third column.

For the stronger bound, take separate thin QR bases \(Q_r\) and solve the linear least-squares problem
\[
\min_{A_r=A_r^T}
\left\|T-\sum_r Q_r A_r Q_r^T\right\|_F^2.
\]
Every legal \(w_r\) produces a member of this family. The relaxation removes both PSD and rank restrictions. It is small enough to solve by matrix-free conjugate gradients with \(H_{rs}=Q_r^TQ_s\) and normal operator \(A\mapsto\{\sum_s H_{rs}A_sH_{sr}\}_r\).

There is also a check on convergence. For residual \(Z\), put \(g_r=Q_r^TZQ_r\) and \(H=[Q_1,\ldots,Q_9]^T[Q_1,\ldots,Q_9]\). On these full-column-rank instances the optimal squared error lies between
\[
\|Z\|_F^2-\frac{\sum_r\|g_r\|_F^2}{\lambda_{\min}(H)^2}
\quad\text{and}\quad \|Z\|_F^2.
\]
At 400 iterations the resulting S1 interval was **[48.259370, 48.259665] mHa**, and S2 was **[53.487767, 53.487996] mHa**. These are FP64 evaluations of a rigorous inequality. The separation from 20 mHa is much larger than the numerical uncertainty.

### Angles, sparsity and curvature

| Measurement on two-body rows | V91 | S1 continuous | S2 continuous |
|---|---:|---:|---:|
| Exact zero entries in \(w\) | 21.26% | 0% | 0% |
| Orbital entries with \(\lvert u_i\rvert<0.01\) | 60.31% | 60.32% | 60.74% |
| Median mass in largest 10 orbital components | 99.01% | 98.98% | 99.04% |
| Median distance to nearest lattice angle, in steps | 0 | 0.2442 | 0.2429 |
| Condition number of stacked \(RC\times2926\) factors | 266.7 | 357.1 | 397.0 |
| Median numerical rank of a physical \(76\times76\) \(X_{rc}\), relative cutoff \(10^{-6}\) | 75 | 70 | 69 |
| Median \(\kappa\) of an individual physical \(X_{rc}\) | \(1.72\times10^6\) | \(2.23\times10^7\) | \(2.93\times10^7\) |

The stacked factors have full row rank in all three cases. Their largest singular values are all about 2.690, and all require 226 singular directions to account for 99% of their squared norm. The distinction between individual-factor conditioning and stacked-factor conditioning matters here.

On V91, **5.464%** of angles are exactly \(0\bmod\pi\) and **2.785%** exactly \(\pi/2\bmod\pi\). Neither continuous solution has exact axis angles under the inverse-tree encoding used here. Counting angles within **half a lattice step** of either axis gives this distribution.

| Depth | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Edges | 1 | 2 | 4 | 8 | 16 | 32 | 12 |
| V91, % | 0 | 0.30 | 1.34 | 1.60 | 4.62 | 11.95 | 11.98 |
| S1, % | 0 | 0.35 | 1.38 | 1.53 | 4.43 | 13.86 | 14.89 |
| S2, % | 0.11 | 0.48 | 1.35 | 1.49 | 4.49 | 13.73 | 14.96 |

The continuous vectors already have similar amplitude concentration and slightly *more* near-axis deep angles. For S1, rounding **only one depth**, holding all other angles and weights continuous, gives \(e_2=[153.7,148.6,163.0,137.1,149.0,120.3,57.2]\) mHa across depths 1–7. Even the final 12 edges alone exceed the budget.

I also measured 18 true \(75\times75\) angle Hessian blocks per candidate, two rows per group, seed `20261202`, for \(L=\tfrac12e_2^2\) in radians. The pooled eigenvalue 10th/50th/90th percentiles were:

| | P10 | Median | P90 | Median block \(\operatorname{tr}(H)/\lambda_{\max}\) |
|---|---:|---:|---:|---:|
| V91 | \(1.11\times10^{-6}\) | \(4.00\times10^{-5}\) | \(1.13\times10^{-2}\) | 6.05 |
| S1 | \(6.91\times10^{-7}\) | \(4.47\times10^{-5}\) | \(9.91\times10^{-3}\) | 6.15 |
| S2 | \(8.00\times10^{-7}\) | \(4.97\times10^{-5}\) | \(1.07\times10^{-2}\) | 6.06 |

These are local principal blocks. They establish strong angle-coordinate anisotropy in **all three** candidates. V91 does not have exceptionally flat sampled curvature.

**Why V91 is at 20.0000.** Its archived official values are \(e_1=19.9999999906\) mHa, \(e_2=19.9999999900\) mHa and \(E_{\rm gap}=3.914898000013636\) Ha. I kept its words fixed and ran three exact single-group weight-refit sweeps on the two-body objective. They gave **19.86291, 19.85429, 19.85084 mHa**. Thus the 20.0000 figure is demonstrably above the two-body optimum on those very words. The simultaneous proximity to three acceptance boundaries is consistent with a score-optimized constrained solution. The experiment establishes two-body slack only; changing \(w\) can change both \(e_1\) and the score. [Archived V91 official metrics](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261201_breakthrough/v91_prune_c_out/v91_prune_c_summary.json:45)

## B. Why locking fails, and which alternatives deserve CPU time

A lock changes the available **subspace**. A free-vector heal can compensate a bad choice by moving other projectors. The next lock quantizes those compensating vectors, and the earlier choices stay fixed. S1’s final group-structured floor is about **32.2 mHa above its continuous floor**. That accounts for nearly all the observed degradation. FP64 weight fitting after the last lock cannot reverse it.

Warmgrid illustrates the same mechanism. Its B111 trajectory was **611.094 → 49.7998** with 639 rows fixed and 360 still free, **64.3578** immediately after locking the last free row, **59.4810** after CD, and **59.4883** after the pull. The quoted \(+9.7\) is the net increase **including the subsequent repair**. The starting point for that comparison was already 29.8 mHa outside the feasible region. [Warmgrid log](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261201_breakthrough/warmgrid_j6_out/qcc-chem-warmgrid-j6-20261201.log) · [Warmgrid summary](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261201_breakthrough/warmgrid_j6_out/warmgrid_j6_summary.json)

I rank the alternatives as follows.

1. **Discrete vector replacement with an exact whole-group weight response.** Start from S1’s best saved words. Reopen every row on each sweep. Score single-angle, paired-angle, multi-angle, and V91-donor replacements under the actual PSD/rank-\(C\) objective. This directly changes the quantity implicated by the bounds. The exact inner problem and code are below.

2. **Joint angle homotopy with curvature scaling and an independently measured hard shadow.** For \(z=X_rw_{rb,:}^T\), \(Z=\operatorname{unsvec}(z)\), and \(J_j=\partial u/\partial\theta_j\), the single-row Gauss–Newton diagonal for \(\tfrac12e_2^2\) is
   \[
   h_j=4\|z\|^2\|J_j\|^2+8(J_j^TZu)^2.
   \]
   An experiment I would run is a penalty \(\sum_j\rho h_j\sin^2(64\theta_j)/(2\cdot64^2)\), with \(h_j\) detached and refreshed each outer iteration. Its well curvature is \(\rho h_j\). Use \(\rho=1/16,1/8,1/4,1/2,1,2,4\), 40 continuous steps per stage, a trust limit of half a word per angle per step, and a hard snap plus two exact weight sweeps every 10 steps. Retain the best hard state and roll back a stage if its hard error increases twice. For STE, the same \(h_j\) can scale the shadow update; evaluate acceptance on decoded words. This is a testable schedule. The artifacts provide no evidence that a schedule guarantees 20.

3. **V91 pruning with compensating replacements.** I tested sequential deletion using the *exact global-span loss*, with a quota of 16 deletions per group. Even this favorable relaxation went from **12.7163** to **22.0798** after 54 deletions and **42.5050 mHa** after all 144. Direct QR on the retained B111 dictionary reproduced 42.5050. Dropping the smallest weight norms gave **58.3820** at B111 and **77.2138** at B105. This rules out those particular retained sets. V91 remains valuable as a donor of lattice vectors. If starting from V91, alternate deletion and replacement while still at intermediate \(B\); waiting until B111 leaves a substantial deficit.

4. **Nearest-vector DP or Hessian beam search as a standalone quantizer.** The exact Euclidean nearest-projector problem on the unrestricted tree is cheap. In reverse split order choose the grid angle maximizing \(a\cos\theta+b\sin\theta\), then propagate that attained maximum. Child signs are available on the full 128-word grid. On S1 this improved the mean projector error from **0.04729393 to 0.04729358**, while the fixed-weight \(e_2\) went from **360.36 to 361.32 mHa**. For the anisotropic case, on the orbital tangent space the single-vector Gauss–Newton matrix is \(4\|z\|^2 I+8tt^T\), \(t=(I-uu^T)Zu\). Much of the angle-coordinate conditioning comes from subtree amplitudes. A beam can use that curvature to generate proposals. Dense residual terms couple the two children, so the scalar Euclidean DP recurrence does not give an exact minimizer for the chemistry objective.

The gauge and 1-body decoupling are useful **in every route**. Enforce `b56` after the physical search by re-encoding the entire row and propagating subtree signs. Adding \(\pi\) to an isolated angle with all descendants held fixed can change the projector. For fixed words and \(w\), the native offset \(d_{rc}=H2\_I_{rc}-\sum_b w_{rbc}\) leaves \(e_2\) exactly invariant. It changes the one-body target by \(-\sum d_{rc}X_{rc}\), and changes \(E_{\rm gap}\) and \(\Lambda\). Fitting \(d\) to match V91’s one-body target is a least-squares initialization; the remaining target mismatch and Hungarian eigenvalue assignment still need evaluation. Increasing \(C\) makes positive residual eigenmodes available within each group. The grouped floors already allow infinitely many such modes. [Verifier definitions](/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/dfthcsos/verify.py:270)

## C. Executable four-core experiment

For a row \(b\) in group \(r\), freeze the other eight groups and set \(D=T-\sum_{s\ne r}X_sX_s^T\). Let \(Q_-\) span the other \(B-1\) atoms in group \(r\). For each proposed replacement \(p\), normalize \(v=(I-Q_-Q_-^T)p\), and form
\[
K(p)=[Q_-,v]^TD[Q_-,v].
\]
The **exact** squared error after optimally refitting every weight in group \(r\) is
\[
\|D\|_F^2-\sum_{i=1}^{C}\max(\lambda_i(K(p)),0)^2,
\qquad \lambda_1\ge\cdots\ge\lambda_B.
\]
This follows by orthogonal projection followed by the best PSD rank-\(C\) approximation. All proposals share the upper-left \((B-1)\times(B-1)\) block. Keeping the old word among the candidates makes each accepted update monotone. Right-aligning the new factors to the previous ones by orthogonal Procrustes preserves their Gram matrix and reduces arbitrary changes of factor coordinates. [Existing block best-response implementation](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough/block_varpro.py:33) · [Eckart and Young, 1936](https://doi.org/10.1007/BF02288367)

The implementation uses **at most 49 proposals per row**, 999 row visits per sweep, up to 50 sweeps or three hours of elapsed search time. For \(M=2926\) and \(k\le49\), the straightforward batched implementation costs \(O(M^2(B+k)+MB^2+kB^3)\) per row visit. The wall clock controls the number completed on Kaggle. The last portion of the budget is reserved for one-body fitting, H8 compilation and verification.

Save the following as `exchange_tail.py` **on Kaggle**. It reuses the setup and named helpers in the supplied v3 runner. Mount the official competition data, V91 baseline, and `cand_S1_R9_B111_C48_unwired_q7.npz`.

```python
from itertools import combinations
from tempfile import mkdtemp
from time import monotonic
from scipy.linalg import solve_triangular

src = locate_npz("cand_S1_R9_B111_C48_unwired_q7.npz")
if src is None:
    raise FileNotFoundError("Mount the saved discrete S1 C48 candidate")
pack = np.load(src, allow_pickle=False)
w = pack["w"].astype(np.float64)
R, B, C = w.shape
assert (R, B, C) == (9, 111, 48)
words = pack["angle_words"][N:].reshape(R, B, N-1).astype(np.int64)
delta = np.pi / 64
unit = np.eye(N-1, dtype=np.int64)
rng = np.random.default_rng(91)
out = Path(mkdtemp(prefix="exchange_", dir=OUT))
stop = monotonic() + max(0., 10800. - (time.time() - t0))

def decode(k):
    return decode_theta_np(k * delta)

def atoms(u):
    return (u[:, pair_rows] * u[:, pair_cols] * pair_scale_64).T

def unpack(v):
    a = np.empty((N, N))
    a[pair_rows, pair_cols] = a[pair_cols, pair_rows] = v / pair_scale_64
    return a

def snap(u):
    v = u.copy()
    k = np.empty((len(v), N-1), dtype=np.int64)
    for j in reversed(range(N-1)):
        a, b = edges_list[j]
        t = np.rint(np.arctan2(v[:, b], v[:, a]) / delta).astype(int)
        k[:, j] = t % 128
        v[:, a] = v[:, a]*np.cos(t*delta) + v[:, b]*np.sin(t*delta)
    return k

def fit(P, D, previous):
    q, h = np.linalg.qr(P, mode="reduced")
    a = q.T @ (D @ q)
    val, V = np.linalg.eigh((a+a.T)/2)
    y = V[:, -C:] * np.sqrt(np.maximum(val[-C:], 0))
    U, _, Vt = np.linalg.svd((q@y).T @ previous, full_matrices=False)
    y = y @ (U@Vt)
    return solve_triangular(h, y), q@y

P = [atoms(decode(k)) for k in words]
X = [a@b for a,b in zip(P,w)]
donor = W_v91[N:]
ud = decode(donor)
F = np.hstack(X)
e = np.linalg.norm(F@F.T - T_64)
assert abs(1000*e - 50.8783) < .01

for sweep in range(50):
    for r in rng.permutation(R):
        if monotonic() >= stop or e < .01998:
            break
        other = np.hstack([x for s,x in enumerate(X) if s != r])
        D = T_64 - other@other.T
        w[r], X[r] = fit(P[r], D, X[r])

        for b in rng.permutation(B):
            if monotonic() >= stop:
                break
            row = words[r,b]
            u = decode(row[None])[0]
            z = X[r] @ w[r,b]
            ez = X[r] @ (X[r].T @ z) - D@z

            # Exact derivative of u for each angle via +/- pi/2 shifts.
            J = (decode(row+32*unit) - decode(row-32*unit))/2
            drive = unpack(ez)@u
            g = 4 * (J@drive)
            h = 4*(z@z)*np.sum(J*J,axis=1) + 8*(J@(unpack(z)@u))**2
            top = np.argsort(np.abs(g)*delta - .5*h*delta**2)[::-1][:8]

            cand = [row.copy()]
            for j in top:
                cand.extend((row+unit[j], row-unit[j]))
            for j,k in combinations(top[:4],2):
                for a in (-1,1):
                    for c in (-1,1):
                        cand.append(row+a*unit[j]+c*unit[k])
            for count in (4,8):
                ids = top[:count]
                jump = np.zeros_like(row)
                jump[ids] = np.clip(np.rint(-g[ids]/(delta*h[ids]+1e-25)), -3, 3)
                cand.append(row+jump)

            drive -= u*(u@drive)
            drive /= max(np.linalg.norm(drive),1e-30)
            cand.extend(snap(u-np.array([.025,.07,.16])[:,None]*drive))
            cand.extend(donor[np.argsort(np.abs(ud@u))[-3:]])
            code = np.unique(np.asarray(cand)%128, axis=0)

            Q, _ = np.linalg.qr(np.delete(P[r],b,axis=1), mode="reduced")
            Z = atoms(decode(code))
            Z -= Q@(Q.T@Z)
            lens = np.linalg.norm(Z,axis=0)
            valid = lens > 1e-9
            code, Z = code[valid], Z[:,valid]/lens[valid]
            old = np.flatnonzero((code==row).all(axis=1)).item()

            DQ = D@Q
            H = Q.T@DQ
            cores = np.empty((len(code), B, B))
            cores[:,:-1,:-1] = (H+H.T)/2
            cores[:,-1,:-1] = cores[:,:-1,-1] = Z.T@DQ
            cores[:,-1,-1] = np.sum(Z*(D@Z), axis=0)
            vals = np.linalg.eigvalsh(cores)[:,-C:]
            capture = np.sum(np.maximum(vals,0)**2,axis=1)
            i = np.argmax(capture)
            if capture[i] > capture[old] + 2e-12:
                words[r,b] = code[i]
                P[r][:,b] = atoms(decode(code[i:i+1]))[:,0]
                w[r], X[r] = fit(P[r],D,X[r])

        F = np.hstack(X)
        error = np.linalg.norm(F@F.T-T_64)
        if not np.isfinite(error) or error > e + 1e-8:
            raise RuntimeError("Profile update disagrees with dense residual")
        e = error
        print(sweep, r, "e2_mHa", 1000*e, flush=True)
        np.savez(out/"two_body.npz", words=words, w=w, e2_mHa=1000*e)

    if monotonic() >= stop or e < .01998:
        break

if e >= .020:
    print("Search ended at", 1000*e, "mHa", out)
    return

g56, fg, first = build_b0_model_and_W1((N+R*B+15)//16, set(), 5)
raw = decode(words.reshape(-1,N-1))
k2 = encode_batch_vecs_b0(raw, N+np.arange(R*B), set(), fg, g56, 5)
assert np.min(np.abs(np.sum(raw*decode(k2),axis=1))) > 1-1e-12
k1, offsets = solve_1body_v91_warmstart(
    k2, w, np.zeros((R,C)), set(), g56, fg, first, 5, "exchange")
all_k = np.vstack((k1,k2))
st = eval_full_np(all_k,w,offsets)
print(st, flush=True)
if not (st["e2_mha"] < 20 and st["e1_mha"] <= 20 and
        st["Lam"] > 49 and 3.914898 < st["e_gap"] < 2*st["Lam"]):
    return

stage = out/"dfthcsos"
stage.mkdir()
write_submission_npz(stage/"submission.npz", all_k, w, offsets)
compile_loaders(all_k, stage, out.name, batch_size=5)
report = official_verify(stage)
(out/"official.json").write_text(json.dumps(report,indent=2))
print(report)
```

Run it using a working copy assembled from the original v3 setup. This preserves the unmodified competition verifier and its default shots. I syntax-checked the combined source. The numerical pilot exercised the exchange kernel; the final H8 and verifier branch remains untested for a new candidate. [V3 runner](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough/kaggle_ccjjllt_gpu_turbo_v3/run_gpu_turbo_v3.py) · [Official rejection checks](/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/dfthcsos/verify.py:525)

```bash
V3=$(find /kaggle/input -name run_gpu_turbo_v3.py -print -quit)
test -n "$V3" || exit 1
RUN=/kaggle/working/run_exchange.py
awk '/^    MISSIONS = \[/{exit} {print}' "$V3" > "$RUN"
sed 's/^/    /' exchange_tail.py >> "$RUN"
printf '\nmain()\n' >> "$RUN"

KM=$(find /kaggle/input -name kickmix.so -print -quit)
timeout -k 5s 14300s env CUDA_VISIBLE_DEVICES="" \
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  PYTHONPATH="${KM%/*}:${PYTHONPATH:-}" python -u "$RUN"
```

Finally, **the score has a separate break-even condition**. At the proposed S2 \(T=12{,}782\) and \(Q=405\), beating V91 requires \(\lambda_{\rm eff}<48.1070\). Matching V91’s \(\lambda_{\rm eff}\) would score **242.84M**; 240M requires **46.3615**. Both loader cost and fitted \(\lambda_{\rm eff}\) therefore matter after feasibility. The strongest result established here is that the saved S1 and S2 words need a different projector span, and that every proposed change to that span can be scored exactly under a full group refit before spending CPU time on loaders.