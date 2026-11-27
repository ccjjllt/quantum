# 2026-11-27 公开方案 goodpjw2008 v27 提交档案（线上 33.25906 COMPLETE）

本目录记录直接从 Kaggle 下载并提交的当前公开最高分组合包 `goodpjw2008/qcc-shorter-chemistry-loaders-lb-33-25906`（Version 27，沿用 v26 权重/`dqi.kmb`/`invsqrt.kmb`，并将 Loader 4 从 `213 → 212` T、重建 Group-start Loader 5，刷新账户最高分）。

## 来源与本地校验

- **Kernel 来源**：`goodpjw2008/qcc-shorter-chemistry-loaders-lb-33-25906`（v27，`2026-11-26T16:34:13Z` 运行）
- **压缩包路径**：`notebook_output/submission.zip`（已被 `.gitignore` 忽略，不入 Git）
- **包体积与校验**：`78,061,809` 字节，SHA-256 `04e8fd09584754d1617cf89aaba51b854dcbd1bbe26c3162b41ce4ec10ec7c6d`
- **全部 18 个成员 SHA-256**：与 `notebook_output/receipt.json` 逐一核对完全一致（`0` 失配）；相对 v23/v26（`33.25737`）仅变更 3 个成员：`dfthcsos/angle_k_4.kmb`（`213 → 212` T，减少 1 个 tail product，`col 3` 双修正）、`dfthcsos/angle_k_5.kmb`（随新 dead words 重建，仍为 `240` T）与 `dfthcsos/submission.npz`（`2,257` dead words 更新，`λ_eff` 保持 `46.91426562414372`）。

| 成员 | 核心规格 | SHA-256 |
| --- | --- | --- |
| `invsqrt.kmb` | prvsiyan `6b592145`（37Q，200M-shot PASS，`60,927.55`） | `6b59214530108d8c49c648f96c53b963d9b8477f8813db1edcf478bf45f6cf03` |
| `dqi.kmb` | logiclab `b183c793`（`6f78ecdd` + pos 13–15 `CCX -> CX`；receipt paired `306.436B` [1/0]） | `b183c793b6b7c7a2a246b7756958cbdad943abc3350dcf0ff61c8857bb441e3d` |
| `dfthcsos/submission.npz` | dead words 更新，权重同 v26（`λ_eff = 46.91426562414372`） | `1545fbbd08686bb30442715009412d90e871e9e37eda8c79200d9ebe6cec8f93` |
| `dfthcsos/angle_k_4.kmb` | Loader 4 减 1 tail product（`213 → 212` T） | `2a6374806f1e1420ee7ac2da27e43cbecc51d95e59c3c63cb21e2687f22f3eb4` |
| `dfthcsos/angle_k_5.kmb` | Group-start Loader 5 按新 dead words 重建（`240` T） | `165947144fd363272f73ff6f21cf5e627d716ba74596f68d6d51072357efb650` |
| 其余 `dfthcsos/angle_k_*.kmb` | 同 v23/v26（全套一趟 **`3,305` T/pass**，`T_total = 13,110`，`Q = 405`，成本 **`249,093,639.04`**） | 见 `notebook_output/receipt.json` |

- **notebook receipt `gm`**：`33.20818635590737`（对比 v23 `33.2064978326749`）。

## 线上提交回执

- **提交账号**：`ccjjllt`（UTC `2026-11-27` 第 `2` 次提交，提交后当日剩余 **`3/5`**）
- **Submission Ref**：**`58979098`**（`2026-11-27T03:18:43.007Z`）
- **最终状态**：`SubmissionStatus.COMPLETE`
- **线上公开分 (`publicScore`)**：**`33.25906`**（刷新账户最高分，与目标公开方案完全一致）
