# 2026-11-26 公开方案 goodpjw2008 v21 提交档案（线上 33.25564 COMPLETE）

本目录记录按用户授权直接从 Kaggle 下载并提交的公开最高分组合包 `goodpjw2008/qcc-shorter-chemistry-loaders-lb-33-25564`（Version 21）。

## 来源与本地校验

- **Kernel 来源**：`goodpjw2008/qcc-shorter-chemistry-loaders-lb-33-25564`（v21，`2026-11-25T21:55Z` 运行）
- **压缩包路径**：`notebook_output/submission.zip`（已被 `.gitignore` 忽略，不入 Git）
- **包体积与校验**：`78,063,653` 字节，SHA-256 `f1f47061167d4a1f03f89387b823ed53c19871f39b40c7a375d4348f3d141c13`
- **全部 18 个成员 SHA-256**：与 `notebook_output/receipt.json` 逐一核对完全一致。

| 成员 | 核心规格 | SHA-256 |
| --- | --- | --- |
| `invsqrt.kmb` | prvsiyan `6b592145`（37Q，200M-shot PASS，`60,927.55`） | `6b59214530108d8c49c648f96c53b963d9b8477f8813db1edcf478bf45f6cf03` |
| `dqi.kmb` | `4b572141` + 10 处门重写（900Q，receipt 默认 salt `4` 次值错误、`309.69B`；paired salt `1` 次错误、`306.44B`） | `6f78ecdd636051d4d2dd8f24aaece1d454eb220aaf0df2c1d64c3d96fe22081d` |
| `dfthcsos/submission.npz` | `v21` 死词改写 + 权重重拟合（`λ_eff = 46.91430370584927`） | `9f472ae472b2eae95940a55cf899fb000861c624a294feb021a4d6ffd6340d67` |
| `dfthcsos/angle_k_0..14.kmb` | `3,307 T/pass`，`T_total = 13,114`，`Q = 405`，成本 `249,169,842.41` | 见 `notebook_output/receipt.json` |

- **notebook receipt `gm`**：`33.087907`（因其自带默认 salt 下 DQI `6f78ecdd` 出现 `4` 次值错误；线上私有 salt 评测得 **`33.25564`**）。

## 线上提交回执

- **提交账号**：`ccjjllt`（当天第 `1` 次提交，提交后剩余 `4/5`）
- **Submission Ref**：**`58919153`**（`2026-11-26T01:13:43.017Z`）
- **最终状态**：`SubmissionStatus.COMPLETE`
- **线上公开分 (`publicScore`)**：**`33.25564`**（账户此前最高 `33.21011`）
