# 2026-11-26 组合方案 combine-2（invsqrt 6b592145 + DQI 4b572141 + v21 化学）

本目录留档自主整合验证的候选提交包 `combine-2-20261126`（在 Kaggle CPU 私有脚本 `qingyu1232/qcc-combine-2-20261126` v1 内完成打包与多盐验证，总耗时 `827.59 s`）。按用户授权，使用当前公开最优的 `goodpjw2008` v21 化学载荷替换此前已被超越的 v18。

## 组合构成与校验

- **`invsqrt`**：`6b59214530108d8c49c648f96c53b963d9b8477f8813db1edcf478bf45f6cf03`（`aslan007x/qcc-v4-portfolio` / prvsiyan 37Q；**Level (b)** 1-pass 3,133,452-shot PASS，`60,927.562955`，与公开 200M-shot 通过件逐字节一致）。
- **`dqi`**：`4b5721411adc239f61fc11c773a2358b75dfe7cb15586efae4f0459c77d77e52`（`tonylica/quantum-ai-32-85306-ready`；900Q 精确父电路，未含 `6f78ecdd` 近似零检测削门；**Level (c)** 4 组 salt × 102,400 shots 全 PASS）。
- **`dfthcsos`**：`goodpjw2008/qcc-shorter-chemistry-loaders-lb-33-25564`（v21，`3,307 T/pass`，`T_total = 13,114`，`Q = 405`，`λ_eff = 46.91430370584927`；**Level (c)** 完整官方验证 PASS，成本 `249,169,842.41`）。
- 压缩包：`notebook_output/submission.zip`（`78,063,636` 字节，SHA-256 `a513425b9730f23d50ce561e64a1e34843f75b27029b3889c5a9800e7262a42d`，全部 18 个成员与 `receipt.json` 核对一致；`.gitignore` 已忽略，不入 Git）。

## Kaggle CPU 官方验证汇总（`qingyu1232/qcc-combine-2-20261126` v1）

| 任务 | 验证级别 | 实测成本 | 关键指标 |
| --- | --- | ---: | --- |
| `dfthcsos` | **(c) 完整官方验证 PASS**（默认 salt） | `249,169,842.41` | `T=13,114`, `Q=405`, `λ_eff=46.91430371`, `e1=19.99999988 mHa`, `e2=19.99999988 mHa`, `E_gap=3.91489800002` |
| `invsqrt` | **(b) 1-pass 3,133,452-shot PASS** | `60,927.562955` | `T_eq=1,646.690891`, `33` rotations, `worst_ratio=0.999472 @ x=252` |
| `dqi` (`salt=""`) | **(c) 完整 102,400-shot PASS** | `305,041,647,011.40` | `val=0, ph=0`, `R=1.191260`, `mean T=316,131.22` → **默认 salt GM = `33.255301`** |
| `dqi` (`salt-alpha-1`) | **(c) 完整 102,400-shot PASS** | `306,442,948,529.10` | `val=1, ph=0`, `R=1.196731`, `mean T=316,131.59` |
| `dqi` (`salt-beta-2`) | **(c) 完整 102,400-shot PASS** | `305,039,522,470.25` | `val=0, ph=0`, `R=1.191260`, `mean T=316,129.02` |
| `dqi` (`salt-gamma-3`) | **(c) 完整 102,400-shot PASS** | `308,712,759,031.74` | `val=3, ph=0`, `R=1.205584`, `mean T=316,134.55` |
| **DQI 4 盐均值** | **(c) 4×102,400-shot** | `306,309,219,260.62` | → **4 盐均值 GM = `33.209366`** |

## 线上提交回执

- **提交账号**：`ccjjllt`（当天第 `2` 次提交，提交后剩余 `3/5`）
- **Submission Ref**：`58920657`
- **最终状态**：`SubmissionStatus.COMPLETE`
- **线上公开分 (`publicScore`)**：**`33.25526`**（对比同化学载荷下带 10 处改写 DQI `6f78ecdd` 的 v21 `33.25564` 低 `0.00038`，验证了该公开评测 salt 下 `6f78ecdd` 仍小幅占优，二者均显著高于 `33.21011`）。
