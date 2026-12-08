# s63 rank-2 quadratic solver (9551 CCX / b473, -0.50 T/shot)

脚本：`gpu_s63_rank2.py`（自包含，Colab T4，`nvcc -arch=sm_75` + ctypes）。
数据：`s63_matrix.json`（30 条 active wire、255 点 31-bit 行、基线 61 点 survivor 集），
已作为 Python 字面量内嵌，脚本不读 Kaggle 数据、不 import kickmix。

## 假设

`[9133..9665]` 小 x 检测器可以用两级秩 2 二次型替代：

- Stage-1 `Q1 = (L1 & L2) ^ L3`，要求 63 个 S1 点全为 1，survivors 尽量少；
- Stage-2 `Q2 = (L4 & L5) ^ (L6 & L7) ^ L8`，在 `M = 63 + surv` 点上精确等于
  `y`（S1 为 1，survivor 为 0）；
- 合取 `Q1 & Q2 == [x <= 63]` 在全部 255 点上成立，即去掉 9551: CCX if b473。

代价：M 越小越好，目标 `surv <= 48..52`（`M <= 111..115`），基线 `surv = 61`（`M = 124`）。

## 关键做法

1. **Phase 1**（65536 线程，~45 s 预算）：每线程一个 restart
   - 31 列 4×uint64 位掩码（255 点）上对 `L3` 爬山，代理目标 `o0 + w*z1`（w∈[1.2,4]）；
   - 每 L3 做 64 次：在 `O1` 中随机取 `30 - z1` 个点作 T，解
     `L1 = 1 on Z1, 0 on T`（30×31 GF(2)，1 维仿射解，两个解都试）；
   - `|Z1| + |A| <= 30` 通过后，构造 L2 的精确 RREF 仿射空间并用 **真实目标**
     `surv = popcount((L3 ^ (L1 & L2)) & S0)` 做最速下降；
   - Python 端逐点复核 `Q1 == 1 on S1` 与精确 surv，保留前 32 个不同解，基线作 #0；
   - 内核把当前全局最优 L3 作为 warm start（1–3 bit 变异）反馈回去。

2. **Phase 2**（每个 L6 一次 65536 线程 launch）：商空间
   `P = left null(A_aff)`、`Q_dim = M - 31 - rank_L6 <= 55`，
   `G[b][c] = Heff @ (col_b & col_c)`（31×31 uint64，`Heff = H6 @ P`），
   条件化为 `t ∈ span{ XOR_b L4_b G[b][c] }`；内核用 Gray code 走 L4
   （翻一位只 xor 31 个预算好的 G[b][*]），命中即停。
   命中后 Python 解 L5（带系数追踪）、L7（商空间残差）、L8（col_span 残差），
   在 M 点上精确验证，再做 255 点合取验证，输出 `===S63_HIT_JSON===` 块并写
   `/tmp/s63_rank2_hit.json`。

## 本地验证范围（macOS，未跑 nvcc / 未跑 CUDA）

- `python3 -m py_compile`：通过。
- `python3 gpu_s63_rank2.py --check`：内嵌数据检查 + 合成 M=75 实例的
  商空间/重构/验证全流程通过。
- 用 g++ 加 CUDA 垫片编译**同一份 kernel 源码**（仅本地逻辑校验，非 GPU）：
  - Phase 1：20000 restarts，13994 个候选全部经 Python 复核
    `Q1 == 1 on S1` 且 surv 精确一致；最好 surv = 58–60（M = 121–123）。
  - Phase 2：合成 M=83（Q_dim=23），内核报出 L4，Python 重构 L5/L7/L8 后
    在 M 点上 100% 精确；另用 M=73 走通驱动全链路（含 JSON 输出）。
- 驱动层：mock GPU 后端跑通 Phase 1 → 池合并/验证 → Phase 2 → JSON 全流程。

**未验证**：真实 T4 上的 CUDA 编译与运行、`surv <= 52` 是否能在 45 s 内达到、
`M <= 115` 的真实 Phase-2 成功、以及 Kaggle 官方分数。这些必须由 Colab 运行结果确认。

## 资源成本

- Colab 免费 T4：`--phase1-seconds 45` + `--phase2-seconds 300`，单次 nvcc 约 10–20 s。
- 本机只做纯 Python / g++ 逻辑校验（单线程 20000 restarts ≈ 1.6 s），未在本机跑重计算。

## 运行

```bash
export COLAB_PROXY=http://127.0.0.1:7897
colabx exec -s <session> -f gpu_s63_rank2.py --timeout 1800
# 可选：--phase1-seconds 90 --max-qdim 58 --attempts 64 --seed 20261201
```
