# C=44 精确离散格点 ±1 + GPU Float64 L-BFGS 实验记录（2026-12-06）

## 研究假设

针对 `C=45` 基线 `aaronflouro/vqcc-33-62172-bundle`（固定词表下 SVD 截断至 `C=44` 经 `1,500` 步 L-BFGS-B 的最低 `error_2 = 0.02056122`，较 `0.020000` 门槛高 `0.561 mHa`）：此前 `c44_probe` 使用一阶梯度并发更新 20–200 个离散词会破坏 `T_perp`，导致 `error_2` 恶化。本实验假定如果在 GPU Float64 下对单个离散 `±1`（或 `±2`）格点扰动计算**零泰勒近似的精确 Rank-2 二次增量 `Δ(e2^2)`**，先在 `k=0` / `{k=0,1}` 再扩展至全部 15 个 batch 交替贪心离散更新与 `W` (`C=44`) L-BFGS-B 重拟合，验证是否能将 `error_2` 压至 `<= 0.020000`。

## 实验设计与算力

- 脚本：[c44_discrete_colab.py](file:///Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261206_c44_discrete_colab/c44_discrete_colab.py)
- 算力：**免费 Colab Tesla T4**（账号 `smshiliangyao`，会话 `c44_t4`，运行完即销毁；未消耗 Kaggle GPU 或 `rainer`）
- 基准校验：`[CHECK C=45]` GPU float64 与 `scoreinfra.dfthc_math.evaluate_dfthc_angle_words` 偏差 **`1.388e-17`**；5 组单步 Rank-2 公式校验偏差均 `< 1e-12`。

## 实测结果

总计耗时 `1914.8s`，详见 [c44_discrete_summary.json](file:///Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261206_phase2a/c44_discrete_colab_out/c44_discrete_summary.json) 与 [run.log](file:///Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261206_phase2a/c44_discrete_colab_out/run.log)：

1. `init`（固定词表 `C=44` SVD + 1,200 步 L-BFGS）：`e2 = 0.02056917`
2. `stage1a_k0`（仅允许改 `k=0`）：变更 `1` 个 word 后无改善移动，`e2 = 0.02054900`（`141.2s`）
3. `stage1b_k0_1`（仅允许改 `k in {0, 1}`）：累计变更 `71` 个 words 后无改善移动，`e2 = 0.02054450`（`274.1s`）
4. `stage2_all15_from_s1b`（允许改全部 15 个 batch，45 轮交替 Rank-2 `±1`/`±2` + GPU L-BFGS）：累计变更 **`1,663` 个 words**（`per_k = [1, 72, 141, 147, 65, 29, 86, 73, 171, 200, 65, 99, 173, 200, 141]`），收敛到 **`e2 = 0.02042795`**（`1405.7s`）。

## 结论

在 Aaron Flouro 既定 Givens 树与 `(U, W)` 离散格点邻域内，即使允许跨全 15 个 batch 修改 1,663 个离散角词，精确 Rank-2 离散坐标下降 + Float64 `W` 重拟合的 `C=44` 最低 `error_2` 仍停留在 **`20.428 mHa`**（高于 `20.000 mHa` 验收门限 `+0.428 mHa`），且需同步重构 15 个 loader。因此不再继续围绕该邻域强行压 `C=44`。
