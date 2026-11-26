# 2026-11-26 公开方案 goodpjw2008 v22 提交档案（线上 33.25733 COMPLETE）

本目录记录按用户授权直接从 Kaggle 下载并提交的最新公开最高分组合包 `goodpjw2008/qcc-shorter-chemistry-loaders-lb-33-25733`（Version 22，较 v21 再减 1 T/pass 并刷新账户最高分）。

## 来源与本地校验

- **Kernel 来源**：`goodpjw2008/qcc-shorter-chemistry-loaders-lb-33-25733`（v22，`2026-11-26T01:56:20Z` 运行）
- **压缩包路径**：`notebook_output/submission.zip`（已被 `.gitignore` 忽略，不入 Git）
- **包体积与校验**：`78,063,188` 字节，SHA-256 `683abe517ae488bf809dde9002f8e7a243a77e8f5a37228d44d4d2beeea01950`
- **全部 18 个成员 SHA-256**：与 `notebook_output/receipt.json` 逐一核对完全一致（`0` 失配）。

| 成员 | 核心规格 | SHA-256 |
| --- | --- | --- |
| `invsqrt.kmb` | prvsiyan `6b592145`（37Q，200M-shot PASS，`60,927.55`） | `6b59214530108d8c49c648f96c53b963d9b8477f8813db1edcf478bf45f6cf03` |
| `dqi.kmb` | `4b572141` + 10 处门重写（900Q，receipt 默认 salt `4` 次值错误、`309.69B`；paired salt `1` 次错误、`306.44B`） | `6f78ecdd636051d4d2dd8f24aaece1d454eb220aaf0df2c1d64c3d96fe22081d` |
| `dfthcsos/submission.npz` | `v22` 死词改写 + 权重重拟合（`λ_eff = 46.91430370584927`） | `25ac10da813d2f298bc06d7d313b0d6bf04df2b8f2235b119d4eec6b2522301c` |
| `dfthcsos/angle_k_0..14.kmb` | `3,306 T/pass`（Loader 2 从 `214 -> 213`），`T_total = 13,112`，`Q = 405`，成本 `249,131,841.83` | 见 `notebook_output/receipt.json` |

- **notebook receipt `gm`**：`33.089589`（因自带默认 salt 下 DQI `6f78ecdd` 出现 `4` 次值错误；线上私有 salt 评测得 **`33.25733`**）。

## 线上提交回执

- **提交账号**：`ccjjllt`（当天第 `3` 次提交，提交后剩余 `2/5`）
- **Submission Ref**：**`58922212`**（`2026-11-26T02:38:00.303Z`）
- **最终状态**：`SubmissionStatus.COMPLETE`
- **线上公开分 (`publicScore`)**：**`33.25733`**（账户当前最高分）
