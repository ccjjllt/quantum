**Verified saving: 0.00 Toffoli/shot.** The forward S1+S2 window requires **at least 5 CCXs on every shot**, and the incumbent attains that bound. I also found tight forward bounds for every adjacent stage pair and for S1+S2+S3. Two inverse constructions reduce the number of value products, but neither passes HMR phase cleanup. There is no verified KMX patch to paste.

### Target A — why 4 CCXs cannot work

Replaying `[0,898)` on **all 3,133,452 inputs across all 11 bands** found exactly **49** entry words on `q16..q21`. The usual 48 are `16..63`. The sole exception is raw input `x=2`, which gives word `8`, with both `q20` and `q21` zero. The clean scratch wires are `q22,q23,q24,q25,q27,q29,q31,q34,q35`. Wires `q26,q28,q30,q32,q33` can carry band data.

The cubic identity is exact even on **all 64** six-bit words. Writing \(x\) and \(y\) for the input and output wires of `[898,988)`,

\[
x_{19}=y_{19}\oplus y_{21}\oplus y_{16}y_{17}y_{18}.
\]

The obstruction is computing the output values. On the 48 physical inputs `t << 10`, for `t=16..63`, all 30 spectator wires are constant. The affine input span has dimension 7. Adjoining the required outputs raises it to 11. A four-CCX circuit would therefore have to generate four independent products, each inside that joint span. Exhaustive multiplication gives:

| Current rank | Affine-control pairs producing a new direction inside the joint span | Distinct new directions modulo the current span |
|---:|---:|---:|
| 7 | 12 | 1 |
| 8 | 48 | 1 |
| 9 | 0 | 0 |

With \(a=q16,\ b=q17,\ c=q18\), the first two directions can be represented by \(ab\) and \((a\oplus b\oplus ab)c\). At rank 9, **none of the 130,816 unordered pairs** produces a third direction. Fixing any HMR transcript leaves this value bound intact. A conditional CCZ changes only phase.

For the incumbent, all **49 states × 32 local HMR transcripts** gave identical output values on all 36 wires and zero local phase. Each of the five HMR phase coefficients cancels individually. The full `[0,988)` replay agreed with the local output table for every competition input and preserved every spectator. [Reproducible window audit](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_uisqrt_bounds/audit_windows.py)

### Target B — fusion results

| Forward window | Incumbent CCXs | Proved minimum |
|---|---:|---:|
| S1+S2 | 5 | **5** |
| S2+S3 | 7 | **7** |
| S3+S4 | 9 | **9** |
| S4+S5 | 11 | **11** |
| S5+S6 | 13 | **13** |
| S6+S7 | 15 | **15** |
| S7+S8 | 17 | **17** |
| S1+S2+S3 | 9 | **9** |

These bounds allow new intermediate products and use physical input witnesses. For S1+S2+S3, an eight-gate circuit would induce a six-gate circuit on a 48-row restriction. The exhaustive search checked **605** first auxiliary directions and **1,495,242** second extensions. Of the **1,091** that passed the quadratic relaxation, **zero** passed exact single-product closure. The larger-pair certificates use degree bounds on reachable affine subcubes, with up to 196,608 physical witness rows. [Triple certificate](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_uisqrt_bounds/audit_s123_forward.py) · [Pair proofs and arithmetic encoding](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_uisqrt_bounds/README.md)

The inverse search produced two exact value maps:

| Inverse window | Parent cost | Exact value minimum | HMR cleanup result for the construction |
|---|---:|---:|---|
| S3+S2+S1 `[34700,34829)` | 8.50 | **7 products**, verified on 192 states | Quadratic corrections recover rank 11 of the required 16. Allowing arbitrary cubic corrections reaches 12 and stops. |
| S4+S3 `[34616,34786)` | 9.00 | **8 products**, verified on 768 states | Quadratic corrections recover rank 13 of 19. Even arbitrary cubic corrections add no direction there. |

The installed `ops_45` starts at **34786** in this file. The previously quoted start `34740` falls inside inverse S3. The eight-product S4+S3 map also reproduced the parent’s data and touched scratch outputs on **all 3,133,452 raw inputs** with HMR outcomes fixed to zero. Its unresolved phase prevents counting the one-product reduction as a saving.

The **44-CCX full forward window remains open**. The pair bounds retain each pair’s output interface, so they do not establish a lower bound of 44 for a radix change or a carry representation spanning more stages. Both manual Python 3.12 audits exited successfully. No `kickmix` import, official verifier run, or new score was involved.