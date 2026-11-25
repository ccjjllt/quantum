# `20261125_algo_failattr` — `4b572141` 失败归因：两个机制、真实速率 6.5e-6/shot、以及“不是算法错”

- **任务线**：DQI 失败消除（问题 2）。目标电路 `4b572141`（sha `4b572141…d77e52`，900Q）。
- **Kernel**：`qingyu1232/qcc-dqi-algo-failattr-20261125`（**v3 COMPLETE**；v1 ERROR = 输入路径 bug，v2 ERROR = ready-kernel 只发布 `submission.zip` 而非裸 `dqi.kmb`，v3 修好后重跑）。
- **验证级别**：**(b) 部分/定向量测**：用官方 verifier 的**同一套采样、同一套 seed**（`_initial_seed` + `SeedSequence(pool_size=8)`）在 6 个 salt 上各跑 102,400 shots，但只统计/归因，不宣称 PASS（未做 `operation_statistics` 计数）。
- 没有修改任何电路、没有生成候选、没有碰 617 MB 文件到本地。

## 0. 结论速览

1. **6 salt × 102,400 = 614,400 shots，4 个失败，权重 `[15, 17, 27, 34]`**：
   `""`(热) 0 · `salt-alpha-1` 1 (`k=34`) · `salt-beta-2` 0 · `salt-gamma-3` 3 (`k=27,15,17`) ·
   `salt-delta-4` 0 · `salt-epsilon-5` 0。失败率 **6.51e-6/shot = 0.667 次 / 102,400**。
   （本 kernel 完全复现了上一轮 4-salt 的 `[0,1,0,3]` ⇒ 归因可信。）
2. 失败**不是算法不可解**：对 4 个失败 shot 的 syndrome 做 numpy BM+Chien，
   **`deg σ = L = n_roots = k` 全部成立**（34/34/34、27/27/27、15/15/15、17/17/17），
   即 syndrome 是合法且唯一可解的 —— 缺陷在**电路**（测量/条件路径），不在 RS 解码本身。
3. **两个机制**：
   - **(A) `k ≤ 17` 确定性 100% 失败**（既有 256/256 证据）。期望命中 0.474 次 / 614,400 shots
     （P(k≤17)=7.71e-7）；观测 2 次（约 3σ 偏高，但量级一致）。单独消除该机制只值
     **−0.036% DQI 成本 ⇒ +0.012% GM ⇒ +0.004 分**（证实上一轮“买不到东西”的判断）。
   - **(B) `k ≥ 18` 罕见失败**：2 次 / 614,400（**3.3e-6/shot**），落在 `k=27`（20,722 shots 中 1 次）
     与 `k=34`（56,677 shots 中 1 次）。`zero_syndromes=0`，即与“syndrome 字为零”无关。
4. **总价**：6-salt 均值成本 **305.887e9**（R 均值 1.194560），相对零失败 305.033e9 只贵 **+0.277%**。
   全部消除 ⇒ **+0.092% GM ⇒ +0.031 分**（在 GM 33.21 上）。上一轮 4-salt 的 306.309e9 是抽样高侧
   （4 salt 里 1 次/3 次的组合），不是期望值。
5. **不可用经典补丁修**：`lambda_selector`（19,845,490 条经典门，0 T）只读 **E（MBUC）字**
   （`residual_maps.tsv` = 4,024 行 × 72 个 E 字，覆盖全部 4,095 个），与 syndrome 无关，
   因此它不参与解码正确性；机制 (B) 只能来自量子流里的测量/条件路径，**不可免费修**。

## 1. 方法与输入校验

- 输入：`tonylica/quantum-ai-32-85306-ready` 的 `submission.zip!dqi.kmb`，**成员 sha256 =
  `4b572141…d77e52` ✓**（同时列出 `aslan007x/qcc-v4-portfolio` 成员 = `6f78ecdd…]`、
  competition `sample_submission/dqi.kmb` = `959471d0…`，均按 sha 拒收）。
- 采样与 seed 逐字复刻官方 verifier：`base = sha256(circuit_hash+salt)`、
  `SeedSequence(base, pool_size=8).generate_state(...)`、`batch_size=256`、4 worker fork。
  `sample_shots(...)` 的 rng 消耗顺序也被复刻（先 `choice(37,p=w²)`，再逐 shot 抽位置/值），
  因此每个 shot 的**真实误差权重**可精确对齐。
- 每个 shot 读 `S0..S69` 的差分 + 全部 ancilla（`junk`）⇒ `val_err`；`phase_err` 按官方
  `(phase_flipped ^ phases) & ~val_err`。

## 2. 失败明细（`failattr.json`）

| salt | global shot | k | zero syndromes | deg σ | n_roots | 判定 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| salt-alpha-1 | 87,303 | 34 | 0 | 34 | 34 | 电路缺陷 |
| salt-gamma-3 | 11,371 | 27 | 0 | 27 | 27 | 电路缺陷 |
| salt-gamma-3 | 85,826 | 15 | 0 | 15 | 15 | 机制 (A) |
| salt-gamma-3 | 100,635 | 17 | 0 | 17 | 17 | 机制 (A) |

全部 `phase_err = 0`、`num_nonzero_ancillas = 0`、`num_syndrome_bit_diffs ≈ 408–412 / 840`
（即约一半 syndrome 位错 ⇒ 修正被施加到了错误位置，而不是“没解码”）。

## 3. 定价（官方公式，n=102,400，log2_delta=-128）

| 失败数 k | eps_plus | R | 相对 R(0) |
| ---: | ---: | ---: | ---: |
| 0 | 8.6606e-4 | 1.191260 | — |
| 1 | 9.1042e-4 | 1.196731 | +0.4593% |
| 2 | 9.4882e-4 | 1.201388 | +0.8502% |
| 3 | 9.8391e-4 | 1.205584 | +1.2024% |

- 6-salt 实测 `[0,1,0,3,0,0]` ⇒ 均值 R 1.194560，成本 305.8868e9（= 零失败 305.0337e9 的 +0.277%）。
- 修复全部失败 ⇒ +0.092% GM ⇒ **+0.031 分**（GM 33.21 口径）。
- 只修 (A)（k≤17）⇒ +0.004 分。**只修 (B) 也拿不到整数分**，且 (B) 需要重写不透明量子流。

## 4. 判决

- 失败线**不是** +0.05 GM 的免费午餐：真实期望是 **+0.031 分**，且可及部分（(A)）只有 +0.004 分。
- 维持 **`4b572141`**，不要为了“零失败”去换 `6f78ecdd`（8-salt 13 次失败，实测更差）。
- 任何一个 DQI 改动仍应把 (A)(B) 当作 gate：本 kernel 的 6-salt 复现就是现成的 gate
  （0.667 次/102,400 是当前基线期望）。

## 5. 复现

- kernel：`qingyu1232/qcc-dqi-algo-failattr-20261125` v3，`main.py`（本目录），
  输出 `failattr.json`（已存 `artifacts/`），运行 ≈ 22 min（6 salt × 102,400 shots，无 T 计数）。
- 关键日志行：`total failures 4 weights [15, 17, 27, 34]` / `total shots 614400`。
