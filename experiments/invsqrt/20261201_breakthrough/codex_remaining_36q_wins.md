**Verified saving: 0.375 Toffoli-equivalents per shot.** The signed changes are **ΔCCX-like = −0.375**, **ΔT = 0**, and **net ΔToff_eq = −0.375**. At 36Q, the projected cost is **59,924.15** from `59,937.65`. The candidate saves **13.50** cost points and remains **24.15 points above 59,900**.

[Verified candidate KMX](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/artifacts/20261202_exact_followup/invsqrt_rank8.kmx) · [Deterministic generator](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_exact_followup/generate.py) · [Exact proofs and research record](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_exact_followup/research.md)

Candidate SHA-256 is `d4da52f7c7c6828693a46a36a802ac061a919356c61fbcf62165a8ed171dab73`. The generator reproduced the saved file byte-for-byte.

### Where the saving comes from

The reduction is in `07b_InvNorm`. Three products replace the six CCXs that decode the exponent for both shift lanes. In eleven-bit truth-table notation, where bit \(e\) denotes exponent class \(e\), the products are `240 & 828 = 48`, `361 & 661 = 1`, and `1371 & 240 = 80`. Their span with the four incoming exponent bits and the constant supplies every switch control. Each lane still uses 14 Fredkins.

The compressed flags cost more to erase. Across all 512 equally likely cleanup tapes, the parent executes 2,304 CCXs. The replacement executes 1,536 CCXs and 2,112 CCZs. Including the decoder, the literal per-shot changes are **−4.5 CCX, +4.125 CCZ, and 0 CSWAP**. The net is therefore \(-3+(3648-2304)/512=-3/8\). Fresh classical IDs in the emitted KMX are `b3070`–`b3077`, `b3100`, and `b3101`. [Cleanup generator and algebra](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_exact_followup/small_research.md)

A second, restricted-domain decoder reached **two CCXs** and passed the full physical-domain check. Its verified cleanup spends the additional gate saved, so the two constructions tie. The **13-gate inverse lane and 14-gate even forward lane remain open**. [Restricted decoder and search certificates](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_exact_followup/shift_research.md)

### Exact local verification

Pure-Python replay covered **all 3,133,452 legal inputs and every prefix HMR history**. The cleanup check compared **524,288 input and flag assignments × 512 tapes**, or **268,435,456 comparisons**. All 36 output wires, all legacy classical results, and every independent measurement-phase coefficient matched. The changed operations contribute only exponents 0 or 4 modulo 8, so coefficient equality proves exact mod-8 cancellation. A separate whole-circuit replay on 1,247 input/transcript pairs also matched all 33 arbitrary-angle predicates. [Executable cleanup check](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_exact_followup/tail_rank8_verify.py)

| Other target | Result on the pinned parent |
|---|---|
| `04b_postPhaser` | Exactly 95 reachable local inputs and 93 outputs. The folded six-variable function requires five ANDs. A cheaper complete 12.5-equivalent window remains open. [Truth table and proof](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_exact_followup/post_research.md) |
| `03c_smallx` and `b474` | Seven CCXs are necessary at the `03c` value interfaces. For `b474`, the required sign raises the full-suffix diagonal-Clifford rank from 20,584 to 20,585 on a fixed active tape. A basis-changing repair remains open. [Full-suffix certificate](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_exact_followup/divider_flag_phase.py) |
| `03_FwdDiv2` | The five fixed adder rows require 7, 6, 5, 3, and 1 CCXs. The final two together still require four. The following six-input map requires six products on its 47 reachable words. [Divider search](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_exact_followup/divider_window.py) |
| Thermometer and global `Uisqrt` | The forward thermometer attains its 18-product lower bound. The tested full radix-4 forward design used 174 value products and the grouped carry-save inverse used 62, including `x=2`, versus incumbents of 44 and 43.5. [Arithmetic constructions and bounds](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_exact_followup/root_arithmetic.md) |

The protected parent retained its supplied hash. Its existing `s2` receipt records **PASS at 59,937.61214148139** on 36Q. The new candidate’s `59,924.15` is a projection. I imported no `kickmix` and ran no official verifier. [Parent `s2` receipt](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/artifacts/20261201_breakthrough/verify_joint_m615625/s2/verify_joint_m615625_private-2.json)