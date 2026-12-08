# 2026-12-06 最终提交档案 B（对冲）：`20261206_final_k8`（Kaggle 线上 **`33.67465` COMPLETE**，三验证默认盐 `33.623302`）

本目录保存由私有 Kaggle CPU 核 `ccjjllt/qcc-final-e2e-k8-20261206` 从零重装 `submission.zip` 并在解包目录上完整跑通三个**未修改官方验证器**的全部产物（2026-12-06）。已于 `2026-12-06T13:49:33.603Z` 使用 `ccjjllt` 账号完成线上提交并获 `COMPLETE`。

## 文件与校验（`18/18` 成员 SHA-256 零失配）

- **提交压缩包**：[submission.zip](file:///Users/zhaohuaxiang/ccjjllt/quantum/submissions/20261206_final_k8_33675/notebook_output/submission.zip)（`261,545,855` 字节，SHA-256 `f94558f758169e9d1908430e24ca8d38e44c6852055e0bf62277ed93ee88408c`）
- **成员清单与哈希**：[sha256-members.json](file:///Users/zhaohuaxiang/ccjjllt/quantum/submissions/20261206_final_k8_33675/notebook_output/sha256-members.json)
- **官方三验证回执**：[receipt.json](file:///Users/zhaohuaxiang/ccjjllt/quantum/submissions/20261206_final_k8_33675/notebook_output/receipt.json)
- **开源许可与署名**：[NOTICE.txt](file:///Users/zhaohuaxiang/ccjjllt/quantum/submissions/20261206_final_k8_33675/notebook_output/NOTICE.txt)、[LICENSE.txt](file:///Users/zhaohuaxiang/ccjjllt/quantum/submissions/20261206_final_k8_33675/notebook_output/LICENSE.txt)（Apache-2.0）
- **组装源码**：[run_final_e2e.py](file:///Users/zhaohuaxiang/ccjjllt/quantum/artifacts/20261206_final_e2e/k8/run_final_e2e.py)

## 组成与端到端官方验证结果（Kaggle 4 核 CPU）

| 任务 | 选用版本与 SHA-256 前缀 | 关键指标 | 官方成本（默认盐 `""`） | 备注 |
| :--- | :--- | :--- | ---: | :--- |
| **`invsqrt`** | 自研 `invsqrt_joint_m8015625` (`d8c12135...`) | `36Q`，`33.0 Z_POW`，`200,540,928` shots PASS | **`59,870.711830`** | 胜 `19ac00a3` `-257.08` |
| **`dqi`** | 自研 `dqi_wave3_k8` (`49f3a252...`) | `900Q`，`1.789 GB`，`102,400` shots 默认盐 `1v / 0p`，`Tof/shot = 316,070.00` | **`306,383,250,623.19`** | 0 错盐下约 **`304.9837B`**（预计 GM **`33.67465`**） |
| **`dfthcsos`** | `aaronflouro` 14 loader + `maoxin123` `angle_k_11.kmb` (`f4c95d1e...`) + `f39f4d3b...` | `405Q`，`T = 12,870`，`λ_eff = 46.86158679 Ha`，`78,016` shots PASS | **`244,258,991.93`** | 与公开 12-06 SOTA 化学持平 |

- **默认盐实测 GM**：`33.623302`（因默认盐抽中 1 次 value error；在线上私有盐重抽中如命中 0 错，则反超至 **`~33.67465`**）。建议在 Kaggle 最终 **2 选 1 评榜** 中同时勾选本包与 [20261206_final_compact0_33674](file:///Users/zhaohuaxiang/ccjjllt/quantum/submissions/20261206_final_compact0_33674/README.md) 形成双盐对冲。

## 线上提交回执

- **提交账号**：`ccjjllt`（UTC `2026-12-06` 第 `2` 次提交，提交后当日剩余 `3/5`）
- **Submission Ref**：**`59444061`**（`2026-12-06T13:49:33.603Z` 提交，约 `39.3` 分钟后完成评分）
- **最终状态**：`SubmissionStatus.COMPLETE`
- **线上公开分 (`publicScore`)**：**`33.67465`**（刷新账户历史最高分，精确命中提交前 `0` 错盐预测 `33.67465`）
- **对比对照**：
  - 较 2026-12-06 公开 SOTA（`33.62520`）高 **`+0.04945`**；
  - 较方案 A（[20261206_final_compact0_33674](file:///Users/zhaohuaxiang/ccjjllt/quantum/submissions/20261206_final_compact0_33674/README.md)，Ref `59441830`，线上 `33.62306`）高 **`+0.05159`**；
  - 较 `ccjjllt` 此前最高（`2026-12-01` Ref `59189846`，`33.40293`）高 **`+0.27172`**；
  - 本方案默认盐（`""`）官方本地实测为 `33.623302`（抽中 `1v/0p`），线上公开盐命中 `0` 错从而完整兑现 `33.67465`；建议 Kaggle 最终 **2 选 1 评榜** 勾选本包（`59444061`）与方案 A（`59441830`）形成双盐对冲。

## 复现提交命令（已执行）

```bash
export HTTPS_PROXY=http://127.0.0.1:7897
export KAGGLE_API_TOKEN=$(cat ~/.kaggle/access_token_ccjjllt_check)
uv run kaggle competitions submit -c google-verifiable-quantum-circuit-compilation \
  -f /Users/zhaohuaxiang/ccjjllt/quantum/submissions/20261206_final_k8_33675/notebook_output/submission.zip \
  -m "2026-12-06 final k8 hedge: invsqrt d8c12135 (59870.71) + dqi k8 49f3a252 + dfthcsos 3224 CCX"
```
