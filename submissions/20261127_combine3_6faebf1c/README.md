# 2026-11-27 组合方案 combine-3（v23 化学 + invsqrt 6b592145 + DQI 6faebf1c）

本目录留档自主整合验证的候选提交包 `combine-3-20261126`（在 Kaggle CPU 私有脚本 `qingyu1232/qcc-combine-3-20261126` v2 内完成打包与多盐验证，耗时 `891.54 s`），按用户确认于 UTC `2026-11-27` 提交检验。

## 组合构成与校验

- **`invsqrt`**：`6b59214530108d8c49c648f96c53b963d9b8477f8813db1edcf478bf45f6cf03`（来源 `goodpjw2008/qcc-shorter-chemistry-loaders-lb-33-25737` / prvsiyan 37Q；**Level (b)** 1-pass 3,133,452-shot PASS，`60,927.562955`）。
- **`dqi`**：`6faebf1cc1f0920ca413b59d484f61d7ef281cde4e4cc135765663842e9d177d`（Arsen Zakaryan 改写集，来源 `arsen123/qcc-public-frontier-full-independent-audit`，经 `qingyu1232/qcc-dqi-motif-verify6f-20261126` 复验；**Level (c)** 4 组 salt × 102,400 shots 全 PASS）。
- **`dfthcsos`**：`goodpjw2008/qcc-shorter-chemistry-loaders-lb-33-25737`（v23/v26 化学载荷：`3,306 T/pass`，`T_total = 13,112`，`Q = 405`，`submission.npz` SHA-256 `25cab2c621e78711480aa975f42a8386414f1f2e1466c3d1f01d5be3e31cae20`，`λ_eff = 46.91426562414372`；**Level (c)** 完整官方验证 PASS，成本 `249,131,639.60`）。
- 压缩包：`notebook_output/submission.zip`（`78,062,117` 字节，SHA-256 `a595a0c500f982dcc51d830fe7157e66e50c158922e26bba7847ca82ae95861a`，全部 18 个成员 SHA-256 与 `receipt.json` 核对一致；`.gitignore` 已忽略，不入 Git）。

## Kaggle CPU 官方验证汇总（`qingyu1232/qcc-combine-3-20261126` v2）

| 任务 | 验证级别 | 实测成本 | 关键指标 |
| --- | --- | ---: | --- |
| `dfthcsos` | **(c) 完整官方验证 PASS**（默认 salt） | `249,131,639.60` | `T=13,112`, `Q=405`, `λ_eff=46.914265624`, `e1/e2=19.99999996 mHa`, `E_gap=3.914898` |
| `invsqrt` | **(b) 1-pass 3,133,452-shot PASS** | `60,927.562955` | `T_eq=1,646.690891`, `33` rotations, `worst_ratio=0.9994718 @ x=252` |
| `dqi` (`salt=""`) | **(c) 完整 102,400-shot PASS** | `305,032,539,778.15` | `val=0, ph=0`, `R=1.191260`, `mean T=316,121.783` → **默认 salt GM = `33.257332`** |
| `dqi` (`salt-alpha-1`) | **(c) 完整 102,400-shot PASS** | `305,031,629,058.59` | `val=0, ph=0` |
| `dqi` (`salt-beta-2`) | **(c) 完整 102,400-shot PASS** | `306,433,466,510.24` | `val=1, ph=0` |
| `dqi` (`salt-gamma-3`) | **(c) 完整 102,400-shot PASS** | `306,434,883,175.40` | `val=1, ph=0` |
| **DQI 4 盐均值** | **(c) 4×102,400-shot** | `305,733,129,630.59` | `2` 次失败 / `409,600` shots → **4 盐均值 GM = `33.231910`** |

## 线上提交回执

- **提交账号**：`ccjjllt`（UTC `2026-11-27` 第 `1` 次提交，提交后当日剩余 `4/5`）
- **Submission Ref**：**`58974589`**（`2026-11-27T01:11:52.917Z`）
- **最终状态**：`SubmissionStatus.COMPLETE`
- **线上公开分 (`publicScore`)**：**`33.25734`**（与本地默认 salt 预测 `33.257332` 一致；同一公开 salt 下 `v23` 的 `b183c793` 得 `33.25737` 略高 `+0.00003`，而 `combine-3` 的 `6faebf1c` 在 4 盐均值上比 `combine-2` 稳 `+0.022544`）。
