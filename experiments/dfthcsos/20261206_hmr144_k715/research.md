# C=45 HMR=144 子空间与超平面搜索实验记录（2026-12-06）

## 研究假设

2026-12-06 公开前沿 `maoxin123/qcc-33-625-3-224-ccx-chemistry-loader` 将 `angle_k_11.kmb`（`f4c95d1e`）从 `239 -> 238 CCX`（`P=95 -> 94`，总化学 loader 开销 `3,225 -> 3,224 CCX/pass`）。经 `loader_lift` 结构解析，发现 Aaron Flouro 的 `k=1, 5, 7, 11` 共享完全相同的 **`HMR=144`** 模板（`c0 = x0 * (o2_5 ^ o2_6)` + 143 个 `x3..x10` 高位 cache，所有乘积仅耦合低位 `x0..x2, c0` 与三组高位奇偶 `o0_5^o0_6, o1_5^o1_6, o2_5^o2_6`）。本实验在正交的 `k=7, 1, 5`（均为 `240T = 144 + 96`，且 `k=7` 拥有 `120` 几何 / `45` 严格死词）上检验：在现有 `P` 个乘积张成的商空间 `S = span([g_i]) / F` 中是否存在满足所有输出要求的 `<= P - 1` 维超平面替代解。

## 算法设计与算力

- 理论推导：[codex_hmr144_design.md](file:///Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261206_hmr144_k715/codex_hmr144_design.md)（`gpt-6.2-astra ultra`）
- 实现脚本：[hmr144_search.py](file:///Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261206_hmr144_k715/hmr144_search.py)
- 算力：Kaggle 4 核 CPU（`jiyujia/qcc-chem-c45-hmr144-k715-20261206` v3，`COMPLETE`，`46.2s`），以 C99 + OpenMP 编译运行。
- 搜索模式：同时验证（1）正反向 2,438 行全精确等价；（2）正向 1,219 行全精确；（3）`strict_dead` 掩码公共有效行。对 `candA = 5,000` 个候选左操作数并行构建 `U_A = {[A & B] in S : B in F}`，并枚举 `ker(D^T)` 稀疏超平面（`wt = 1, 2, 3, 4` 及随机基组合，共至多 120,000 个）。

## 实测结果（[hmr144_summary.json](file:///Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261206_phase2a/hmr144_k715_out/hmr144_summary.json)）

| Batch `k` | `P`（Aaron） | 有效行数 (`fwd+rev` / `fwd` / `masked`) | 商秩 `r` | `dim_D` | 等签名对 `eq_pairs` | 超平面命中 `hit` |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `11`（自检） | 95 | `2438` / `1219` / `1121` | `95` | `30` | `0` | `0` |
| `7` | 96 | `2438` / `1219` / `1180` | `96` | `30` | `0` | `0` |
| `1` | 96 | `2438` / `1219` / `1202` | `96` | `30` | `0` | `0` |
| `5` | 96 | `2438` / `1219` / `1206` | `96` | `30` | `0` | `0` |

## 结论

1. 所有 4 个 batch 在全部三种模式下均通过 `0`-diff 前反向一致性校验，但商秩均满秩（`r = P`）且均无相同签名的可替代超平面命中（`eq_pairs = 0, hit = 0`）。
2. 连已知存在 `239 -> 238` 解的 `k=11` 在原有 95 个乘积基内也无超平面替换解（`maoxin123` 的 `f4c95d1e` 将低位乘积对数从 41 重构为 77 对新的非零低位耦合基），说明要压低 `k=7/1/5` 同样需要跳出原乘积张成空间从零合成新的 95-product 基，已超出当前超平面局部重参搜索范围，遂锁定采纳 Apache-2.0 的 `maoxin123` `angle_k_11.kmb`（`238 CCX`，`3,224 CCX/pass`）。
