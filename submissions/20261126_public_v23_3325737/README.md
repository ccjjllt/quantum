# 2026-11-26 公开方案 goodpjw2008 v23(v26) 提交档案（线上 33.25737 COMPLETE）

本目录记录直接从 Kaggle 下载并提交的当前公开最高分组合包 `goodpjw2008/qcc-shorter-chemistry-loaders-lb-33-25737`（Version 26，沿用 v22 化学 loader 并在 `dfthcsos/submission.npz` 与 `dqi.kmb` 上推进，刷新账户公开最高分）。

## 来源与本地校验

- **Kernel 来源**：`goodpjw2008/qcc-shorter-chemistry-loaders-lb-33-25737`（v26，`2026-11-26T12:29:04Z` 运行）
- **压缩包路径**：`notebook_output/submission.zip`（已被 `.gitignore` 忽略，不入 Git）
- **包体积与校验**：`78,062,112` 字节，SHA-256 `08e62470093892083aa0cd9876a95139d291379c6c43c4a5cdef14c72f9c88af`
- **全部 18 个成员 SHA-256**：与 `notebook_output/receipt.json` 逐一核对完全一致（`0` 失配）；相对 v22 仅变更 `dfthcsos/submission.npz` 与 `dqi.kmb`。

| 成员 | 核心规格 | SHA-256 |
| --- | --- | --- |
| `invsqrt.kmb` | prvsiyan `6b592145`（37Q，200M-shot PASS，`60,927.55`） | `6b59214530108d8c49c648f96c53b963d9b8477f8813db1edcf478bf45f6cf03` |
| `dqi.kmb` | logiclab `b183c793`（`6f78ecdd` + 3 处 `CCX -> CX`；receipt 默认 `306.44B` [1/0]、paired `306.43B` [1/0]） | `b183c793b6b7c7a2a246b7756958cbdad943abc3350dcf0ff61c8857bb441e3d` |
| `dfthcsos/submission.npz` | 多轮小步重拟合权重（`λ_eff = 46.91426562414372`） | `25cab2c621e78711480aa975f42a8386414f1f2e1466c3d1f01d5be3e31cae20` |
| `dfthcsos/angle_k_0..14.kmb` | 同 v22（`3,306 T/pass`，`T_total = 13,112`，`Q = 405`，成本 `249,131,639.60`） | 见 `notebook_output/receipt.json` |

- **notebook receipt `gm`**：`33.206498`（线上私有 salt 评测得 **`33.25737`**）。

## 线上提交回执

- **提交账号**：`ccjjllt`（UTC `2026-11-26` 第 `4` 次提交，提交后当日剩余 `1/5`）
- **Submission Ref**：**`58951972`**（`2026-11-26T14:35:35.023Z`）
- **最终状态**：`SubmissionStatus.COMPLETE`
- **线上公开分 (`publicScore`)**：**`33.25737`**（账户当前最高分）
