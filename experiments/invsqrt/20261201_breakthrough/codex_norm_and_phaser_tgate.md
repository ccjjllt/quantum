**Verified expected saving: 0.50 Toffoli-equivalents per shot.** Phaser D saves **18.00 projected cost** on 36 qubits, bringing the estimate from ~59,955.60 to **~59,937.60**.

| Per-shot change | Delta |
|---|---:|
| Unconditional CCX | −1.00 |
| Expected guarded CCZ | +0.25 |
| **ΔCCX including Toffoli-like gates** | **−0.75** |
| **ΔT** | **+1.00** |
| **Net ΔToff_eq = ΔCCX + ΔT/4** | **−0.50** |

### Patch and proof

Replace zero-based lines **`[11320,11451)`** of the pinned KMX. The complete 163-line replacement uses fresh bits `b2800` through `b2804`. The generator returns the candidate bytes in memory, or prints the ready-to-paste block with `--emit-block`. [KMX patch and generator](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_norm_phaser/phaser_d.py:19)

The replacement computes the two original arbitrary-angle predicates with five CCXs. It splits the original T† predicate into two **disjoint** predicates whose union equals the original on all 88 selector/data assignments. The four new HMR outcomes \((u_0,u_1,u_2,u_3)\) reproduce the old transcript as \((u_0,u_1,u_2,u_2\oplus u_3)\). After the Clifford corrections, one CCZ pays the remaining sign when \(u_1\lor u_3\), with probability \(3/4\). The original CCZ fired with probability \(1/2\). [Algebra and phase-cancellation proof](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_norm_phaser/research.md:20)

**Exact local verification passed.** Pure-Python prefix replay covered all **3,133,452 legal inputs** and found 80 reachable cut words. The block check enlarged that domain to all 88 words and independently varied both spectator bits, six incoming guards, and all 16 HMR tuples. Across **360,448 comparisons**, all 36 output wires, every legacy classical bit, both arbitrary-angle predicates, and the complete mod-8 phase matched. [Executable verification](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_norm_phaser/phaser_d.py:337)

Patched in-memory SHA-256: `9fb854f82cf5ac48fa6c10a2db549952501b414092e26446eff9779ca005c07d`. The pinned file retained its supplied hash. I ran neither `kickmix` nor the official verifier.

### Other targets

| Target | Result |
|---|---|
| Restricted InvNorm | The 13-gate lane matches **63/65 basis columns and 3,006/3,070 payloads**. Its two failing columns are \((e,j)=(4,2),(4,4)\), both with XOR residual `0x77`. An exact rank certificate excludes 86,016 combinations in the tested seven-gate-prefix family across all 128 surviving wraps. General 13-gate synthesis remains open. |
| FwdNorm even | The 256 selector variants produced four distinct signal spaces outside the published baseline span. In every space, the best 14-gate closure still lacked two independent output directions. General 14-gate synthesis remains open. |
| `L10904 + blk5 + blk6` and Phaser C | Seven products exposed at most four of five predicates in the first search and two of three in the second. Their eight-product controls recovered every predicate. These bounds apply to the searched signal spaces. |
| Standalone conditional CCZs | `b474` remains open. Fixed-transcript certificates exclude Clifford plus ≤3 T for `b522` and `b534` over the documented windows with unchanged wire-value evolution. For `b2334`, an eight-input witness requires **seven T** in that model across the entire remaining suffix. |

The near misses contribute zero to the reported saving. [Normalizer constructions and checks](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_norm_phaser/normalizers.py) · [Conditional CCZ certificates](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_norm_phaser/phase_bounds.py)