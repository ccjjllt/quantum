**V91’s four mixed caches encode a shared four-bit bank label. Each product reads two affine functions of that label, and its AND supplies the quadratic terms that make the construction work.** The expanded equation matched the frozen IR on all **1,520 special-column addresses** across the ten H8 loaders.

Both Kaggle CPU algorithms are implemented. The bundle contains the code, all 15 lifted IRs, the reference KMX family, `submission.npz`, and the dead mask. **No new 204-T candidate or official score has been established.** [Kaggle input ZIP](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261203_v91_affine_stage_b/v91_affine_cpu.zip) · [Ready-to-paste Kaggle cells](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261203_v91_affine_stage_b/README.md:62)

## What the IR actually computes

| Slot | Special lows, in c74 / c78 order | Distinct four-bit labels | Planes + singles + terminals | Terminal names |
|---|---|---|---|---|
| k2 | 5, 13 | 15, 16 | 127 + 2 + 2 | `p211`, `p212` |
| k8 | 11, 4 | 15, 15 | 120 + 2 + 1 | `p204` |
| k12 | 6, 8 | 15, 14 | 124 + 2 + 1 | `p208` |
| k13 | 11, 3 | 15, 16 | 120 + 2 + 2 | `p204`, `p205` |
| k14 | 6, 9 | 15, 15 | 120 + 2 + 1 | `p204` |

For k14, the incoming word parities reduce `L0` to \(x_1x_2(1+x_0)(1+x_3)=[l=6]\) and `L1` to \(x_0x_3(1+x_1)(1+x_2)=[l=9]\). Thus `c74..c77` are \([l=6]g_i(b)\), and `c78..c81` use a separate nibble at low 9. Each \(g_i\) is an XOR over the constant, seven high address bits and 68 high caches. [Exact IR and mask conventions](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261203_v91_affine_stage_b/README.md:5)

Fix one special low \(s\), write \(z=g(b)\), and take all operations over GF(2). At low zero, product \(j\) has controls \(U_j(b),V_j(b)\). At \(s\), its controls become \(U_j+X_j(z),V_j+Y_j(z)\). Each of \(X_j,Y_j\) has five coefficients, including its constant. With physical fanout mask \(W_j\) and direct affine readout \(d_s\), the exact word-delta equation is

\[
D(b,s)+D(b,0)
=d_s(z)+\sum_j W_j\big[U_j(b)Y_j(z)+V_j(b)X_j(z)+X_j(z)Y_j(z)\big].
\]

**The ten bits per product are shared across banks.** The bank-dependent multipliers \(U_j,V_j\) change from row to row. The direct readout supplies an affine output vector. If \(u_{ji},v_{ji}\) are the selector coefficients of \(X_j,Y_j\), the coefficient of \(z_i z_h\), \(i<h\), is exactly \(\sum_j W_j(u_{ji}v_{jh}+u_{jh}v_{ji})\). Diagonal terms fold into the linear readout since \(z_i^2=z_i\).

A concrete witness is k14 `p83` at low 6. Its shifts are \(X=1+z_0+z_1\), \(Y=1+z_0+z_3\), with `W = 0x1e399bc12` in physical bit order `7*w+t`. Summed over the whole column, the \(z_0z_1\) coefficient is `0x02ed93362`. Removing the six off-diagonal terms gives wrong words on **24/76 banks at low 6 and 25/76 at low 9**. At k13 low 11, raw code zero never occurs, so a reconstruction that requires an observed bank at every affine vertex would also fail.

For **k14’s degree count**, the terminal and one assigned single supply two independent correction-mask directions on each special column. Projecting those out leaves 21 output coordinates and \(76\times21=1,596\) scalar entries. The 120 planes supply 1,200 shift bits, the bank labels supply 304 bits, and the direct projected affine readout supplies 105 bits. These are parameter counts with gauge freedom. Actual coverage requires the same labels, shifts and quadratic terms to satisfy every row. [Derivation and k12/k13 counts](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261203_v91_affine_stage_b/README.md:32)

## Algorithm 1 — H9 product drop

`search()` deletes the named products, proposes bank labels using the live physical residual, realizes those labels in the high-cache basis, and jointly fits surviving factor coefficients. For one pivot product it can enumerate all 32 affine shifts on one operand at one special low. It solves the other operand against the updated first operand, retaining the exact cross-term. The final readout uses a separate masked GF(2) basis for each physical word’s CARE addresses. A failed neighborhood returns no candidate. [Product-drop implementation](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261203_v91_affine_stage_b/h9_drop.py:403)

```python
from h9_drop import search

record = search(root/"family", root/"ir", root/"qv2_dead_mask.npy",
                14, ["p204"], root/"k14_drop",
                seed=14, trials=48, seconds=1800, paired_branches=32)
```

The supplied mask is conservative on this exact V91 family. **All 2,400 marked words are geometrically dead.** V91 has one additional dead word at address 781, angle 46, which the code keeps pinned. One historical detail matters here: the prior construction record reports using dead words during batch-12 synthesis. The opportunity is to choose those words again for a cheaper circuit. [Prior construction record](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_v91_fixed_words/README.md:25)

For earlier slots, the code propagates actual words through the family and can refit `k+1` on stacked forward and reverse equations. It writes the candidate KMX and updated NPZ only after checking all 1,219 addresses, every live word, both directions, measurement phases, clean workspace, the 128-qubit cap and a strict net CCX saving. For **k4**, the correct deletion target is `p211`: its split is **126 planes, three singles and one terminal**. [Family acceptance and NPZ writer](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261203_v91_affine_stage_b/evidence.py:145)

## Algorithm 2 — affine Stage B for a fresh cover

The replacement `stage_b_solve()` accepts the existing Stage A interface. It fits five affine vertex templates by GF(2) elimination, evaluates all 16 interpolated labels with the quadratic term, and uses that result to seed a bounded bit-vector solve when needed. It reconstructs the paired terminal and shared single-bank coefficients, then checks every real double-centered entry. The wrapper also solves the partial bank’s quadratic parity condition and checks all **105 physical tail bits** before accepting a zero-`pfix` circuit. [Stage B replacement](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261203_v91_affine_stage_b/affine_stage_b.py:432) · [Zero-`pfix` parity solver](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261203_v91_affine_stage_b/mu_search.py:73)

```python
from affine_stage_b import compile_affine_slot

ir, kmx, stats = compile_affine_slot(
    W, 12, special_cols=[6, 8], terminal_counts=(1, 2),
    max_toffolis=210, seed=12, time_limit=600, mu_seconds=30,
)
```

**204–210 T depends on the regular cover.** With 82 caches, 210 T allows 128 products total and 204 T allows 122. The existing k2 cover already has 129 products before adding a terminal. For newly wired k11 or k7, `W` must contain the rewired words. The wrapper enforces the requested cap on emitted KMX. [Compiler entry point](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261203_v91_affine_stage_b/affine_stage_b.py:529)

Local validation covered the small IR and mask inspections, a hand-constructed 32-address nonlinear example, compilation of all eight packaged Python sources, and all 42 bundle-member hashes. Full-size searches and official verification remain unrun. With the supplied baseline score and unchanged chemistry and qubit factors, one saved CCX per pass would project to **248,998,180.52**, a reduction of **37,997.59**.