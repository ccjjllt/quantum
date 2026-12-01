# 2026-12-01 公开方案 b05204047elias 33.40 提交档案（线上 33.40293 COMPLETE）

本目录记录当前公开最高分方案 `b05204047elias/vqcc-33-40-sota-deferred-phase-repair`（Version 1，`2026-12-01T04:18:24Z` 运行）的下载、核对与提交。该包沿用公开前沿的 DQI 与 V91 化学载荷，并把 invsqrt 从 maoxin123 的 `c52e0b94`（36Q，`60,566.49`）通过三处 deferred phase-repair 改写为 `c04bf1d0`（36Q，`60,159.25`，默认盐），作者报告 GM 从 `33.3279` 提升约 `+0.075`。

## 来源与本地校验

- **Kernel 来源**：`b05204047elias/vqcc-33-40-sota-deferred-phase-repair`（`submission.zip` + `sha256-members.json` + `NOTICE.txt` + `LICENSE.txt`）
- **上游**：`b05204047elias/when-fewer-qubits-cost-less`（内含 `c52e0b94` 基线包与源码级 patch 数据）
- **压缩包路径**：`notebook_output/submission.zip`（已被 `.gitignore` 忽略，不入 Git）
- **包体积与校验**：`151,392,904` 字节，SHA-256 `c60ebb7731aa71230031863442ae0a9b5354c1c46b094c4e0b18435658200cf5`（与 notebook 日志一致）
- **全部 18 个成员 SHA-256**：与 `sha256-members.json` 逐一核对，`0` 失配
- **与 goodpjw2008 最新包的关系**：`dqi.kmb` 与 15 个 `dfthcsos/angle_k_*.kmb` 完全相同；`invsqrt.kmb` 换成 `c04bf1d0`；`dfthcsos/submission.npz` 为不同序列化（`ebad3710` 对 `1d30fb22`），但官方化学成本均在 `249,036,178.1`–`249,036,178.6`、`λ_eff` 同为 `46.910599986`

| 成员 | 核心规格 | SHA-256 |
| --- | --- | --- |
| `invsqrt.kmb` | `c04bf1d0`（36Q，35,471 ops，默认盐成本 `60,159.250841`，3 盐 PASS） | `c04bf1d09ff7e51bede10680cdeef79e87781dfa5c179fa2bea34f28a4cafa87` |
| `dqi.kmb` | `3fb3bafb`（900Q，默认盐成本 `306,423,123,329.59`，102,400 shots `1` value / `0` phase） | `3fb3bafb43fe78f55c2d3f8b8ca996dd20738f177992cef3fca227b481ffcc0f` |
| `dfthcsos/submission.npz` | V91 权重，`λ_eff = 46.91059998613483` | `ebad371037aba2ff68f2e3fecd5319feb4ae8e3cb1b379685c46bf6fdb5c2961` |
| `dfthcsos/angle_k_*.kmb` | 15 个 loader，全套 **`13,108` T**，`Q = 405`，成本 **`249,036,178.57`** | 见 `sha256-members.json` |

## 验证范围（作者 notebook 日志，非本仓库复跑）

- **`invsqrt`（Level c 等价）**：官方 `verify_submission_invsqrt.py`，3 个盐 × `200,540,928` shots 全 PASS；默认盐 `60,159.250841`，`private-1` `60,159.288295`，`private-2` `60,159.255395`；另有一次 live `25.1M` shots PASS（`60,159.221266`）。源码级 patch 在 notebook 内由 `c52e0b94` 重建并与 `c04bf1d0` 逐字节一致。
- **`dqi`**：官方 `verify_submission_dqi.py`，默认盐 `102,400` shots，成本 `306,423,123,329.59`，`1` value error / `0` phase error；`seed 777` 复验 `306,425,709,304.61`。
- **`dfthcsos`**：官方 `verify.py`，`78,016` shots PASS，成本 `249,036,178.57`，`T=13,108`，`Q=405`，`e1/e2=20.0 mHa`，`E_gap=3.914898`。
- **notebook 报告的 GM**：默认盐基线 `33.27706` → 本包 `33.35198`（`+0.07492`）；作者按公开 LB `33.3279` 外推约 `33.40294`。线上分数以 Kaggle 回执为准。

## 线上提交回执

- **提交账号**：`ccjjllt`（UTC `2026-12-01` 第 `1` 次提交，提交后当日剩余 `4/5`）
- **Submission Ref**：**`59189846`**（`2026-12-01T04:43:47.673Z`）
- **最终状态**：`SubmissionStatus.COMPLETE`
- **线上公开分 (`publicScore`)**：**`33.40293`**（刷新账户最高分，较上一份 `33.25906` 高 `+0.14387`）
- **与本地预测对照**：默认盐 `33.35198`，公开盐下 DQI 恢复为 0 失败后与作者外推 `33.40294` 一致（差 `1e-5`）
