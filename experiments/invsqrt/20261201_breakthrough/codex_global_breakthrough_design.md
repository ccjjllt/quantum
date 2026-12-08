**The shortest new path below 59,900 is a one-CCX saving in Phaser C.** The pinned window has eight unconditional CCXs. A seven-CCX realization with the same rotation predicates and measurement phases would project to **59,888.13–59,888.15** across the three baseline receipts. The independent Kaggle search and its certificate checker are ready. The best verified circuit remains `m653125`. [Research record and Kaggle commands](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_global_arch/research.md)

## 1. What pins the rotation margin

The exact minimum margin is **58,803,256 ticks at `x=1395`**. The worst relative error occurs at `x=484`, whose margin is 58,803,288 ticks. Replaying the pinned physical divider also identifies where the error arises. Here \(U\) is the correction entering the terminal division, \(U^*\) is its ideal value, and \(U_2\) is the exact quadratic Taylor approximation.

| Input | Actual phase error, ticks | Recovered \(U\) | Total numerator deficit \(U^*-U\) | Higher-order remainder \(U^*-U_2\) |
|---:|---:|---:|---:|---:|
| 484 | −49,918,997,974 | 381,297 | 3.363636 | 7.633692 |
| 1,395 | −29,379,496,470 | 90,916 | 4.957844 | 0.104113 |
| 1,274,250 | −915,227,128 | 377,283 | 8.166074 | 7.396026 |

At **`x=1,274,250`**, the deficit is already present before terminal division. The ideal normalized word is `60,876,899.128118`, the physical divider produces `60,876,895`, and the downstream nominal phase encoding recovers one bin. Terms beyond the ideal quadratic account for **90.57%** of the incoming numerator deficit. At **`x=1395`**, they account for only 0.104113 of 4.957844 units. These two binding inputs need different repairs. [Physical divider derivation](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_global_arch/actual_divider.md)

A one-magnitude-bit signed cubic correction reduced the error at `1,274,250` from **−915,227,128 to +80,916,495 ticks** in the small replay. It left `1395` unchanged. That makes the joint angle refit essential. The Kaggle evaluator tests one to three correction bits, actual divider carry taps, and deletion of up to two selected rotations. It reports integer all-input margins and can certify the continuous LP optimum for the selected support, winding and coefficient bounds. [Margin evaluator](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_global_arch/eval_margin_tradeoff.py)

For \(k\) additional round-trip TE per shot and \(r\) general rotations, the exact score change is \(36[k+R(r,m)-235.840794416]\), where \(R(r,m)=r[0.14\log_2(2^{64}r/(\pi m))+1.325]\). Each cell below gives **rotation TE saved / largest integer \(k\)** that still projects below 59,900 using the most expensive baseline receipt.

| New margin | 33 rotations | 32 rotations | 31 rotations |
|---:|---:|---:|---:|
| 58,803,256 | 0 / none | 7.345576 / 6 | 14.684840 / 14 |
| 250,000,000 | 9.646376 / 8 | 16.699638 / 16 | 23.746587 / 23 |
| 450,000,000 | 13.564122 / 12 | 20.498664 / 19 | 27.426894 / 26 |

At **250M and 33 rotations**, eight added TE project to **59,864.88**. Nine give **59,900.88** and miss. At **450M and 31 rotations**, zero extra arithmetic projects to **58,936.78**.

## 2. Narrower arithmetic and fewer rotations

**The pinned divider already uses a seven-variable-bit odd divisor.** Its ordinary square-root result has eight variable bits, but the physical row at PC 6979 adds \(d=R\mathbin{\mathrm{OR}}1\), carried by seven variable wires plus fixed endpoint bits. The archived Rithvik `BDIV=8` switch therefore does not establish an eight-to-seven saving on this parent. Across the public split models, root/residual/flags occupy **26 wires** at all three widths, and root/numerator/flags occupy **31**. [Architecture and source accounting](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_global_arch/architecture.md)

- **Six-bit root.** The exact maximum \(|u|\) is **0.015563030**, below \(2^{-6}\). A specified fixed-point cubic has an analytic all-input relative error bound of **\(5.31030\times10^{-8}\)** and at least **67,753,689 ticks** of margin with its native dyadic readout. The reversible full-feed row uses **17 participating wires and 14 CCXs per direction**, versus 19 wires and 16 CCXs at seven bits. In that explicit row schedule, the full-row round trip falls from **672 to 616 CCXs**. Tapered rows, correction arithmetic, retained quotient bits and cleanup still require a whole-circuit allocation. A 35Q implementation can spend **46.869 additional total TE/shot** over the current expected charge and still beat 59,900. [Integer precision prototype](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_global_arch/b6_integer.py) · [Reversible row generator](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_global_arch/divider_row.py)
- **30 arbitrary rotations.** A non-power-of-two phase grid wraps modulo an eighth turn and interleaves at half spacing where large inputs require the most precision. With ideal target predicates, **30 general rotations, one T and two Cliffords** guarantee at least **75,745,600 ticks** after serializing the angles. That leaves **22.88 additional nonrotation TE/shot at 36Q**. Replacing the whole existing Phaser gives the new implementation a **122.63 TE** budget including routing, the T gate and phase repair. The script accepts an actual arithmetic phase feed so the combined margin can be measured. [Folded phase encoder](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_global_arch/folded_phase_code.py)
- **Direct table and polynomial alternatives.** A literal per-bin quadratic emitter already needs at least **510 general rotations** on the exponent-zero band, costing over **95,784 at 26Q** before arithmetic. A shared arithmetic decoder remains open. At the current per-shot charge, 34Q would score **56,595.02**, and 30Q would score **49,936.79**. The latter leaves only **2.107 additional TE/shot** for a sub-50,000 implementation. [Alternative architecture budgets](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_global_arch/research.md)

## 3. Remaining immediate targets

1. **Phaser C `[10909,11010)`** is the first search I would run after the existing normalizer job. It permits mixed data/selector controls and keeps an intermediate across old HMR boundaries. A hit must reproduce five rotation predicates, the output wires and every measurement-phase coefficient on all 256 local rows before the script emits a window. **Payoff: 1 TE/shot, or 36 points.** [Standalone search](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_global_arch/phaser_c7.py) · [Search scope](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_global_arch/phaser_c7.md)
2. **Full postPhaser with a changed `q18` intermediate** remains open on the 95-word care set. An 11-CCX construction retaining at most the current half-active CCZ would save **at least 1 TE/shot**. It must carry the seven outputs and phase debts across the middle of the old 12-CCX circuit. The existing fixed-intermediate and suffix bounds explain why another isolated deletion does not establish this saving. [Care set and phase obligations](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_exact_followup/post_research.md)

Local work was limited to source inspection, algebra, tiny fixed witnesses and the 256-row existing-window replay. **No local search, solver, full-domain run, official verification or Kaggle job was launched.** The new scores above are projections.