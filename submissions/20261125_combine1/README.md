# 2026-11-25 组合方案 combine-1（Option 2，待用户确认是否提交）

本目录留档自主整合构建的候选提交包 `combine-1-20261125`（在 Kaggle CPU 私有脚本 `qingyu1232/qcc-combine-1-20261124` v3 内完成打包与多盐验证）。**尚未提交 Kaggle，等待用户确认后决定是否提交。**

## 组合构成与来源

- **invsqrt**：`6b59214530108d8c49c648f96c53b963d9b8477f8813db1edcf478bf45f6cf03`（来自 `aslan007x/qcc-v4-portfolio` v6，prvsiyan 37Q 重构；1-pass 实测 `60,927.562955`，`T_eq = 1,646.690891`，`mean Toffoli = 1,406.3121`，`33` rotations）。
- **DQI**：`4b5721411adc239f61fc11c773a2358b75dfe7cb15586efae4f0459c77d77e52`（来自 `tonylica/quantum-ai-32-85306-ready`，未含 `6f78ecdd` 10 处零测试近似削门的精确父电路；`900Q`，静态 `318,972` T，默认 salt `""` `0` 次失败、成本 **`305,041,647,011.40`**；4 组 salt 均值 **`306,309,219,260.62`**，错误 `[0, 1, 0, 3]`，明显优于公开 `6f78ecdd` 4 盐均值 `307,715,562,186.29` / `[4, 1, 0, 4]`）。
- **dfthcsos**：来自 `goodpjw2008/qcc-shorter-chemistry-loaders-lb-33-21179` **v17**（输入 `submission.zip` SHA-256 `1fa6dca491e0a1bd907f44e63f5cf3c69a6c10548bfe60d60244a3377cbecda2`；batch 14 由 206 再降至 **205**，单 pass 装载 **`3,333`** T，`T_total = 13,166`，`Q = 405`，`λ_eff = 46.91432538757802`，成本 **`250,157,973.2614051`**）。

## Kaggle CPU 验证结果（`qingyu1232/qcc-combine-1-20261124` v3，532.09 s）

| 任务 | 验证级别 | 实测成本 | 关键指标 / 备注 |
|---|---|---:|---|
| `dfthcsos` | **(c) 完整官方验证 PASS**（默认 salt） | `250,157,973.26` | `T=13,166`, `Q=405`, `λ_eff=46.91432539`, `error_1=19.99999988 mHa`, `error_2=19.99999988 mHa`, `E_gap=3.91489800002` |
| `invsqrt` | **(b) 1-pass 3,133,452-shot PASS**（`batch_size=12`） | `60,927.562955` | 与公开 200M-shot 通过件 `6b592145` 逐字节一致（`worst_ratio=0.999472 @ x=252`） |
| `dqi` (`salt=""`) | **(c) 完整 102,400-shot 官方验证 PASS** | `305,041,647,011.40` | `val=0, ph=0`, `R=1.191260`, `mean T=316,131.22` → **默认 salt GM = `33.211457`** |
| `dqi` (`salt-alpha-1`) | **(c) 完整 102,400-shot 官方验证 PASS** | `306,442,948,529.10` | `val=1, ph=0`, `R=1.196731`, `mean T=316,131.59` |
| `dqi` (`salt-beta-2`) | **(c) 完整 102,400-shot 官方验证 PASS** | `305,039,522,470.25` | `val=0, ph=0`, `R=1.191260`, `mean T=316,129.02` |
| `dqi` (`salt-gamma-3`) | **(c) 完整 102,400-shot 官方验证 PASS** | `308,712,759,031.74` | `val=3, ph=0`, `R=1.205584`, `mean T=316,134.55` |
| **DQI 4 盐均值** | **(c) 4×102,400-shot** | `306,309,219,260.62` | → **4 盐均值 GM = `33.165582`** |

## 压缩包与成员校验（本机 SHA-256 与 `receipt.json` 逐一核对一致）

- `notebook_output/submission.zip`：`78,017,045` 字节，SHA-256 `97ac364b8938f89b58cd6325879b8d4e4f4587f145c75aaf7805c23ca4ef2d1f`

| 成员 | 字节数 | SHA-256 |
|---|---:|---|
| `invsqrt.kmb` | 523,327 | `6b59214530108d8c49c648f96c53b963d9b8477f8813db1edcf478bf45f6cf03` |
| `dqi.kmb` | 617,641,621 | `4b5721411adc239f61fc11c773a2358b75dfe7cb15586efae4f0459c77d77e52` |
| `dfthcsos/submission.npz` | 1,864,776 | `116eadffb7a0a4962de2ec0f117477638850337368ccbf707ce3d457e4c88e49` |
| `dfthcsos/angle_k_0.kmb` | 501,906 | `f2004c1f1d12f4a0028252aa3febd713856d246ff21134ca91a92348c4bf2994` |
| `dfthcsos/angle_k_1.kmb` | 495,144 | `55d06dd8ca615a9347d1f5e7f56995dbfc98271a9e7dcd41afcfa1471322e1ab` |
| `dfthcsos/angle_k_2.kmb` | 288,555 | `7524f701f453d6a843c75e980d420eca44779131f74af173a121898c456a79a5` |
| `dfthcsos/angle_k_3.kmb` | 288,219 | `0e76c2ca0c93e5eed5c0a7c7aa5a652a64167c45b3a0c44dd2673e7367784d99` |
| `dfthcsos/angle_k_4.kmb` | 291,261 | `f2a51bbeeb5acd26fce7193443b6ad3fdaad67fd98a56988705abb7c1168bbd6` |
| `dfthcsos/angle_k_5.kmb` | 494,427 | `6596b8f24e9fe2591ae5a9cfd63d3f4ed10d1b740cab1799b91eed55d1350da5` |
| `dfthcsos/angle_k_6.kmb` | 289,346 | `7eb8bef5da67b07f5161249ed0f0ee000dd99cb3a48da2c8e6bec4e45f1e9999` |
| `dfthcsos/angle_k_7.kmb` | 494,173 | `f76cbba9b71e0f0601b2e906dd4c698438c1d8be7e65bb858c7f1626f3710c6e` |
| `dfthcsos/angle_k_8.kmb` | 278,975 | `5107abb4bb79ff4f8b29a9f6f413a3abcb041494192b95268aba588ccf83f80f` |
| `dfthcsos/angle_k_9.kmb` | 291,152 | `6dee8e7b2fe106b78f7d376b57af01d8be2c5b19b7f70cb1b76047e2b0419b0f` |
| `dfthcsos/angle_k_10.kmb` | 289,128 | `042263af2894685e198599093ea6372d9304dd97c32f50f12be93313fdd7bda1` |
| `dfthcsos/angle_k_11.kmb` | 495,152 | `6d8ca06817049162d67d89aaf1ae0fd88acbb7ee984c4c28d222cd14e512ffda` |
| `dfthcsos/angle_k_12.kmb` | 287,450 | `c15a8f31418789a59bea50ab9f3511150b299276bb71bda9a69113487a2220e4` |
| `dfthcsos/angle_k_13.kmb` | 278,684 | `7825bbbafd0c55d1b4dbabbace6536a37a33595ba318d2b483f62da97a690c00` |
| `dfthcsos/angle_k_14.kmb` | 271,254 | `962ed332ab44e476e662f422c9052025efe519e0cea14c4d479605179d2e5327` |

## 验证范围与风险说明

- **验证范围**：本机已核对全部 18 个成员的 SHA-256 与 `receipt.json` 完全一致；未在本机运行 `kickmix` 仿真。Kaggle 私有脚本完成 `dfthcsos` 完整官方验证（默认 salt）、`DQI` 4 组 salt × 102,400 shots 完整官方验证，以及 `invsqrt` 1-pass 3,133,452 shots 校验（成员本身与公开 200M-shot 验证通过的 `6b592145` 逐字节一致）。
- **风险 1（Topic 760938 合规风险）**：`dfthcsos` 沿用 `goodpjw2008` v17 / `maoxin123` v4 的 `prev_words` 链式装载，非严格任意初态 XOR-oracle，仍待主办方最终裁定（严格替代fallback 为 `.worktree/dfthcsos` 已验证的 `258.37M` 方案）。
- **风险 2（DQI 线上抽样方差）**：Kaggle 线上按每次提交包哈希 + 私有盐单次抽取 102,400 shots。`4b572141` 在多盐实测中（4 盐 `[0,1,0,3]` 均值 `306.31B`；6 盐均值 `305.89B`；8 盐仅 `2` 次失败）显著优于 `6f78ecdd`（4 盐 `[4,1,0,4]` 均值 `307.72B`；8 盐 `13` 次失败），预期线上更稳、均值更高。
