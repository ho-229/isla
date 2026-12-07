# Stage 1 v4 预注册方案（已冻结）：自持续零假设门控、修正 `β` 尺度与 DG 稀疏效用分离

- 日期：2026-12-07
- 状态：**已冻结**（2026-12-07；基于 v3 报告 [stage1-v3-results-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage1-v3-results-zh.md) 与已查看种子 `2540/2541` 事后机制验算冻结；v1/v2/v3 全部失败判定保持原样不改判）
- 目标仓库：`/run/media/ho229/Document/Projects/rust/isla`（仅修改 `isla-core::graph` 与 `isla-bench::stage1`）
- **全新未见确认种子**：**`2640..=2651`**（12 颗；`2340..=2351`、`2440..=2451`、`2540..=2551` 均已查看，不复用为确认门）
- **先验边界不变**：`isla-core::graph` 完全不感知 `(width, height)`、2D 邻域、物体标签、试次边界或裁判标志；零 BP/autodiff、零 GPU；保持 `H = 64, k = 8`。

---

## 1. 相对 v3 的 3 项最小数学修正（全部局部、领域无关、零额外稠密矩阵）

1. **1-bit Markov 自持续零假设 `L_persist[d]`**（直击 `G4_xor_switch` 与未来 Stage 2 静态墙/砖背景）：
   - 每通道维护两个局部标量条件率 $p_{01,d} = \hat{P}(s_{t+1,d}=1 \mid s_{t,d}=0)$ 与 $p_{11,d} = \hat{P}(s_{t+1,d}=1 \mid s_{t,d}=1)$（初值 `0.5`，仅 `learn && action_transition_valid` 使用**更新前**预测算 prequential `L_persist[d]` 后以 $\alpha_p = \tfrac{1}{64}$ 更新）。
   - 反馈门零假设升级为 $L_{\text{ref},d} = \min(L_{\text{base},d},\; L_{\text{persist},d})$（回稳 `SKILL_DEADZONE = 0.005, SKILL_RAMP = 0.045`）：
     - 静态/慢消耗背景（$s_{t+1}=s_t$）：$L_{\text{persist}} \approx 0 \Rightarrow g^{\text{fb}}_d = 0$（不占用隐层）；
     - 纯白噪声：$L_{\text{model}} \ge L_{\text{base}} \Rightarrow g^{\text{fb}}_d = 0$；
     - 跨通道/动作条件非线性规律（G1/G2/G4_xor `y`、移动物体）：$L_{\text{model}} \ll L_{\text{ref}} \Rightarrow g^{\text{fb}}_d = 1$；
     - **同期消融**：`no_persist_null`（退回仅用 `L_base`）。
2. **修正尺度自适应 `β` 下界并回稳 `η_h`**（修复 v3 `1.25 * 0.28 = 0.35` 把 `β` 砍半的问题）：
   - $\beta_{\text{eff}} = \max(1.0,\; 2.5\, s_u)$（$s_u = \max(\text{std}(\mathbf{u}^- - \boldsymbol{\theta}),\; 0.25)$），`η_h = 0.20`；$\boldsymbol{\delta} = \mathbf{0}$ 仍精确零写入（保留 `fixed_beta` 退回固定 `0.75` 对照）。
3. **稀疏 DG 模式分离效用头 `ValueHead`**（直击 `G3_depth3` 的 `|V_mid| = 0.253` 中间节点串扰，感觉图零改动）：
   - 遵循 `AGENTS.md` 海马 DG 稀疏分离假说：将瞬时非零观测 $\mathbf{s}$ 经确定性无状态有界 Rademacher 符合投影（$w^{\text{dg}}_{dj} \in \{-1, +1\} + U[-0.05, 0.05]$，由 `SplitMix64` 按 `(seed, d, j)` 实时生成，零矩阵存储）投至 $H_{\text{dg}} = 256$、取严格 1-bit `top-4`（稀疏度 `1.56%`；全零输入返回 $v_0$），仅更新 `256` 维权重 $u^V_j$ 与偏置 $v_0$（步长 $\eta_v (u - \hat{u}) / (1 + k_{\text{dg}})$，$\eta_v = 0.2$，总内存 1 KB）。
   - 效用头与 `sensory_context_bytes` 继续严格隔离；`edge_visits` 计入 DG 投影访问次数。

其余方程、情景门超参（`BLOCK_LEN=24, WIN=6, REC_WARM=2, ACT_DEADZONE=0.15, δ_sw=0.08, δ_rec=0.15, REC_DECAY=0.75, η_rec=0.35, η_o=0.20, λ_in=3e-3, λ_o=5e-4, W_max=6.0`）及 Weber 慢迹死区 + 低频稀有事件增益与 v3 完全一致。

---

## 2. 冻结验收门（与 v3 完全一致，零降门槛；12 颗全新未见种子 `2640..=2651`）

| 门 ID | 主线（`SpikingBinary`）验收门（`SparseScalar` 参照分列） |
|---|---|
| `G1_full` | ≥10/12 `acc ≥ 0.90 & brier < 0.10` 且 `full > fixed_hidden`（4,096 训 / 1,024 测） |
| `G2_t4_2048` | ≥10/12 `@2048 ≥ 0.85`（同报 `@512` 中期检查点） |
| `G2_t16_2048` | ≥10/12 `@2048 ≥ 0.85` 且较 `single_fast_trace` 高 `≥ +0.25`（同报 `@512`） |
| `G2_t32_report` | 报告项（预期 ≥ 0.75，同报 `@512`） |
| `G3_depth2` | ≥11/12 `init&rev ≥ 0.90` & 三点感觉/情景逐字节一致 |
| `G3_depth3` | ≥10/12 `init&rev ≥ 0.85` & 三点感觉/情景逐字节一致（同报 `path` 与 `|V_mid|`） |
| `G4_continuous` | ≥10/12 分化+持续恢复+后半 `C/T ≥ 0.80`+零写入+跳变 ≤ 1 |
| `G4_reconnect_128` | ≥10/12 分化+持续恢复+后半 `C/T ≥ 0.55`（上限 `80/128=0.625`）+ `C/(C+E) ≥ 0.98`+零写入+跳变 ≤ 1 |
| `G4_xor_switch` | ≥10/12 非线性 XOR 切换分化+持续恢复+后半 `C/T ≥ 0.80`+零写入+跳变 ≤ 1（对照 `no_persist_null` 与 `single_slot`） |
| `G4_sham_deplete` | ≤1/12 误裂 |
| **工程硬门** | `crates/isla-core/src/graph.rs` **< 900 行**（含单测）、0 警告、全量单测与 `verify` 通过、报单核 release 吞吐与整拍 `edge_visits` |

**回退线**：所有失败门保持 FAIL，不调参挑种子；无论本轮哪些门通过/失败，都如实报告后再决定是否转入 Stage 2（接 `sensory_2d` 跑 `arcade` + `grid`）。
