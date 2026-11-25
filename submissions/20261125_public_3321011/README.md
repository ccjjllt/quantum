# 2026-11-25 公开 33.21011 方案（Option 1，原样留档）

本目录原样留档公开 notebook [goodpjw2008/qcc-shorter-chemistry-loaders-lb-33-21011](https://www.kaggle.com/code/goodpjw2008/qcc-shorter-chemistry-loaders-lb-33-21011) v16 的输出包（作者报告公开 LB **33.21011**，v15 为 33.21010；`ozertuu`/`areebbb`/`mizeroluckygall` 同期 33.2101 公开包均同源复现该组合）。已于 2026-11-25 提交 Kaggle（`58858653`）并确认线上得分 **33.21011**。

## 回执

- **Submission Ref**：`58858653`
- **提交账号**：`ccjjllt`
- **提交时间（UTC）**：`2026-11-25T01:01:07Z`
- **最终状态**：`SubmissionStatus.COMPLETE`
- **线上 Public Score**：**`33.21011`**（新账号最高分，较此前 `33.17067` 提升 `+0.03944`）

## 公开来源与选件

- **invsqrt**：`bb676b95f94c923cc5482f6cd8d457ab5ff3e8180c8f7cfd2c9678335d0ba56b`（varianceofx 三项 T 门相位改写，父电路 rithvikredrouthu `d2148a7c`，37Q，`60,927.5774`）。
- **DQI**：`6f78ecdd636051d4d2dd8f24aaece1d454eb220aaf0df2c1d64c3d96fe22081d`（goodpjw2008 在 tonylica `4b572141` 上的 10 处零测试削门：8 处 CCX→CX、evgendvorkin CCZ→CZ、ozertuu 删除 CCZ；900Q，`316,122.96` mean T）。
- **dfthcsos**：maoxin123 v4 词表 `ec85d969` 与 5 个装载电路（`k=0,1,5,7,11`）+ goodpjw2008 缩短的 10 个内部装载电路（`k=2,3,4,6,8,9,10,12,13,14`，总装载从 3,357 降至 **3,334 T/pass**，`T_total = 13,168`，`Q = 405`）+ 从 ozertuu 重拟合起点继续优化的权重表 `submission.npz`（`573d10be...`，`λ_eff = 46.91432641685298`，成本 `250,195,979.3541336`）。

作者 `receipt.json` 自检 GM（默认 salt）为 **33.04260495618115**（该默认 salt 下 DQI 失败 4 次，成本 `309,694,874,626.04`）；无失败时理论组合 GM 约 33.210。

## 压缩包与成员校验（本地 SHA-256 核对）

- `notebook_output/submission.zip`：`78,016,598` 字节，SHA-256 `51ed5e50d60a3ef3cc0a5bb43d1309a6719464a9b9ca4855724465e232344374`

| 成员 | 字节数 | SHA-256 |
|---|---:|---|
| `invsqrt.kmb` | 523,327 | `bb676b95f94c923cc5482f6cd8d457ab5ff3e8180c8f7cfd2c9678335d0ba56b` |
| `dqi.kmb` | 617,641,568 | `6f78ecdd636051d4d2dd8f24aaece1d454eb220aaf0df2c1d64c3d96fe22081d` |
| `dfthcsos/submission.npz` | 1,864,776 | `573d10bed90b4ad707a0af214575b43085d75549af36d459e89c49cc84ce5fce` |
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
| `dfthcsos/angle_k_14.kmb` | 272,505 | `adfd935a0a5fbb74658b15f3093976e61898405bf62c61ef0d0ee8894a6b9ec5` |

## 验证范围与风险说明

- **验证范围**：本机已核对全部 18 个成员的 SHA-256 与 `receipt.json` 完全一致；未在本地运行官方验证器。`receipt.json` 记录原作者在 Kaggle 上用官方验证器跑通三项（默认 salt）。
- **风险 1（Topic 760938 合规风险）**：化学装载电路（沿用 maoxin123 v4 与 goodpjw2008 缩短版本）读取 `prev_words` 寄存器，仅在验证器顺序链调用下成立，非严格任意初态 XOR-oracle，主办方尚未就该用法作出最终裁定。
- **风险 2（DQI 近似改写风险）**：`6f78ecdd` 的 10 处零测试削门非精确等价改写；本仓库在 Kaggle 上用 4 组 salt 各跑 102,400 shots 的实测中，`6f78ecdd` 出现 `[4, 1, 0, 4]` 次失败（4 盐均值 `307.72B`），高于未削门的精确父本 `4b572141`（`[0, 1, 0, 3]` 次失败，4 盐均值 `306.31B`）。

## 致谢

goodpjw2008、maoxin123、ozertuu、varianceofx、rithvikredrouthu、tonylica、evgendvorkin、Syed Asad Ali、ThemBones、Atakan Aldemir 等公开贡献者（Apache-2.0）。
