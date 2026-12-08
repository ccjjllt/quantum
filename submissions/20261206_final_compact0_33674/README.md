# 2026-12-06 最终提交档案 A（主推）：`20261206_final_compact0`（本地三验证默认盐 GM **`33.674499`**，Kaggle 线上 `33.62306` COMPLETE）

本目录保存由私有 Kaggle CPU 核 `ccjjllt/qcc-final-e2e-compact0-20261206` 从零重装 `submission.zip` 并在解包目录上完整跑通三个**未修改官方验证器**的全部产物（2026-12-06）。已于 `2026-12-06T12:52:05.627Z` 使用 `ccjjllt` 账号完成线上提交并获 `COMPLETE`。

## 文件与校验（`18/18` 成员 SHA-256 零失配）

- **提交压缩包**：[submission.zip](file:///Users/zhaohuaxiang/ccjjllt/quantum/submissions/20261206_final_compact0_33674/notebook_output/submission.zip)（`151,923,682` 字节，SHA-256 `884eafcc9368d1d5355be6cc54b741e25702bbc364021054a89e13a71f51809c`）
- **成员清单与哈希**：[sha256-members.json](file:///Users/zhaohuaxiang/ccjjllt/quantum/submissions/20261206_final_compact0_33674/notebook_output/sha256-members.json)
- **官方三验证回执**：[receipt.json](file:///Users/zhaohuaxiang/ccjjllt/quantum/submissions/20261206_final_compact0_33674/notebook_output/receipt.json)
- **开源许可与署名**：[NOTICE.txt](file:///Users/zhaohuaxiang/ccjjllt/quantum/submissions/20261206_final_compact0_33674/notebook_output/NOTICE.txt)、[LICENSE.txt](file:///Users/zhaohuaxiang/ccjjllt/quantum/submissions/20261206_final_compact0_33674/notebook_output/LICENSE.txt)（Apache-2.0）
- **组装源码**：[run_final_e2e.py](file:///Users/zhaohuaxiang/ccjjllt/quantum/artifacts/20261206_final_e2e/compact0/run_final_e2e.py)

## 组成与端到端官方验证结果（Kaggle 4 核 CPU）

| 任务 | 选用版本与 SHA-256 前缀 | 关键指标 | 官方成本 | 对 12-06 公开 SOTA (`33.62520`) 对比 |
| :--- | :--- | :--- | ---: | :--- |
| **`invsqrt`** | 自研 `invsqrt_joint_m8015625` (`d8c12135...`) | `36Q`，`33.0 Z_POW`，`200,540,928` shots (`3` 盐均 PASS) | **`59,870.711830`** | 胜 `19ac00a3` (`60,127.79`) **`-257.08`** |
| **`dqi`** | 自研 `dqi_wave3_compact0` (`4fbb562a...`) | `900Q`，`1.020 GB`（高内存裕度），`102,400` shots **`0v / 0p`**，`Tof/shot = 316,075.58`（5 盐 `0v/0p` 历史 PASS） | **`304,987,958,063.84`** | 真电路净省约 **`-36.5 ~ -37.0 T/shot`** |
| **`dfthcsos`** | `aaronflouro` 14 loader + `maoxin123` `angle_k_11.kmb` (`f4c95d1e...`) + `1e-6` BLAS 安全 `submission.npz` (`f39f4d3b...`, Apache-2.0) | `405Q`，`T = 12,870`（`3,224 CCX/pass`），`λ_eff = 46.86158679 Ha`，`78,016` shots PASS | **`244,258,991.93`** | 与今日公开 `33.62520` 最新化学同等最优 |

- **默认盐综合 GM**：**`33.674499`**（严格高于 2026-12-06 公开 SOTA `33.62520` 约 **`+0.0493`**）。
- **私有盐风险控制**：本包与 [20261206_final_k8_33675](file:///Users/zhaohuaxiang/ccjjllt/quantum/submissions/20261206_final_k8_33675/README.md) 使用两份互异的 900Q DQI 门序列以在双提交规则下对冲私有盐 rare-shot 波动，同时本包 `1.020 GB` 具有最大运行内存安全边界。

## 线上提交回执

- **提交账号**：`ccjjllt`（UTC `2026-12-06` 第 `1` 次提交，提交后当日剩余 `4/5`）
- **Submission Ref**：**`59441830`**（`2026-12-06T12:52:05.627Z` 提交，约 `32.5` 分钟后完成评分）
- **最终状态**：`SubmissionStatus.COMPLETE`
- **线上公开分 (`publicScore`)**：**`33.62306`**（刷新账户历史最高分，较 `2026-12-01` 前纪录 `33.40293` 提升 **`+0.22013`**）
- **与公开 SOTA 及本地验证对照**：
  - 本地官方三验证默认盐实测 GM 为 **`33.674499`**（默认盐下 DQI `0v / 0p`）；
  - 线上公开盐 `publicScore = 33.62306` 低于默认盐 `0.05144`（与 `1` 个 rare-shot DQI 误差惩罚幅度相近，使公开盐略低于 12-06 公开 SOTA `33.62520` 约 `0.00214`）；
  - 若需针对私有盐 / 公开盐 rare-shot 波动做双提交对冲，备选方案 B（[20261206_final_k8_33675](file:///Users/zhaohuaxiang/ccjjllt/quantum/submissions/20261206_final_k8_33675/README.md)，含不同门序的 `dqi_wave3_k8`）仍完整存档于本地，**本次未提交**。

## 复现提交命令（已执行）

```bash
export HTTPS_PROXY=http://127.0.0.1:7897
export KAGGLE_API_TOKEN=$(cat ~/.kaggle/access_token_ccjjllt_check)
uv run kaggle competitions submit -c google-verifiable-quantum-circuit-compilation \
  -f /Users/zhaohuaxiang/ccjjllt/quantum/submissions/20261206_final_compact0_33674/notebook_output/submission.zip \
  -m "2026-12-06 final compact0: invsqrt d8c12135 (59870.71) + dqi compact0 4fbb562a (0v/0p) + dfthcsos 3224 CCX (33.67450 GM)"
```
