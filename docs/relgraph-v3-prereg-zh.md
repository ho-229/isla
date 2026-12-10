# 方向 2 第三轮预注册：以减代增——统一信息增益仲裁、工作记忆路径承诺与异步子通道事件预测（`relgraph-v3`）

- **日期**：2026-12-10
- **状态**：**冻结预注册（Frozen Preregistration）**——在任何 `relgraph-v3` 代码修改前冻结提交；全新未见确诊种子 **`9340..=9351`**（12 种子）在开发与设计调试期间严禁运行或查看。
- **上轮基线**：`relgraph-v2`（标签 `relgraph-v2`，提交 `c7e4084`，`4/7 PASS`，`RG1/2/3/5` 过线，新增子项 `RG6b` `11/12`、`RG7b` `12/12` 过线，`RG4/RG6a/RG7a` 失败）；回归基线 `unification-v1`（`e8b6a2b`，`regress 5/5 PASS`）。
- **设计调试种子**：仅限 **`9920..=9925`**（与 `relgraph-v1` `9140..=9151`、`relgraph-v2` `9240..=9251` 及本轮确诊种子 `9340..=9351` 完全不相交）。
- **主验收线**：`Mode::SpikingBinary`（1-bit 稀疏脉冲事件驱动主线）；`Mode::SparseScalar` 仅作对照分报，不计为主线通过。
- **执行环境与治理边界**：100% 纯本地 CPU（零 GPU、零反向传播、零外部 ML 依赖、仅 `serde` / `serde_json`）；全部核心学习与推演机制严格位于纯领域无关核心 `crates/isla-core/src/relation.rs`（**零 2D 坐标、零绝对位置、零速度浮点、零物体标签、零碰撞方程、零 2D BFS、零 `terminal` 信号**）；具身适配器继续维持显式 opt-in 边界（`use_rel_graph: bool`，默认 `false`）；内生节律报告 `UnavailableNoLocalCycle`，主观体验保持开放。

---

## 1. 上轮 `relgraph-v2` 实测根因定位与“以减代增”原则

基于已封存的 `relgraph-v2` 确诊报告及设计种子 `9920..=9922` 的内部变量追踪，三项失败门（`RG6a`、`RG7a`、`RG4`）的因果瓶颈已精确定位，且暴露出上一轮引入的多处工程补丁（硬状态机与临时特例）反而是干扰源：

1. **补丁清理清单（本轮明确删除，而非继续叠开关）**：
   - 删除 `RelGraph` 中的 `VerifyMotor` 独占硬锁状态机（`VERIFY_BUDGET`、`VERIFY_ABORT_CD`、`verifying_motor`、`verify_steps_used`、`verify_cooldown`）及 `EmbodiedAgent`（`agent.rs`）中对应的 `VerifyMotor` 独占劫持分支；
   - 删除 `RelGraph` 中的临时停滞特例字段（`last_stalled_act`、`last_stalled_border`）以及 `EmbodiedAgent` 中重复的 `rel_stall_ticks` / `rel_escape_left` / `rel_escape_act` 补丁状态机；
   - 删除脆弱的同步全帧 `H_dyn` 预测器与 `TREND_TTL = 2` / `trend_on_ttl` / `trend_off_ttl`（`41,600` 浮点表），改为更小、更快的异步子通道事件-退出预测器 `H_exit`。

2. **三个统一的纯核心脉冲原语（替换上述补丁）**：
   - **原语 P1（统一信息增益与效用仲裁 + 本体感觉一致槽位保护）**：
     - 因果链：重映射或初始冷启 → `rel_max_auth` 偏低或成熟通道波动率 `vol` 骤升 → 连续神经调制增益 `epistemic_drive = need * (1 - epistemic_habit)` 平滑升高 → 直接在 `query_plan` 内部与效用同场加权竞争：
       $$\text{score}(a) = w_u(\text{auth}) \cdot \text{Utility}(a) + \beta(\text{drive}) \cdot \text{InfoGain}(a) - \text{Risk}(a) - \text{Effort}(a) - \text{IOR}(a)$$
       其中 `InfoGain(a)` 仅在非混沌实体上度量预测不确定性、跨槽分歧与欠采样增益，并带非周期去相关扰动；若持续高驱动但 `rel_max_auth` 无进展（如纯 Noisy-TV），习惯化 trace `epistemic_habit` 自动平滑衰减驱动至 0（自然中止，无需硬冷却锁）；一旦 `auth` 成熟且 `vol` 平复，`need -> 0` 实现自然交还（`verify_handbacks += 1`），稳态对局零好奇心税。
     - 本体感觉一致槽位保护：当存在本体感觉输入且 `proprio_gates` 保持高置信、无撤回时，外部自主物体带来的关系惊奇不再误触发电机槽位切换（消除 Pong 与 SandboxWorld 的伪槽位重置）；同时在尚无任何正效用经历且无其他未知/正效价对象时，不因早期负效用消失而永久逃离唯一实体。
   - **原语 P2（工作记忆短时路径承诺 `wm_plan` + 运动回返抑制 `wm_inhibit`）**：
     - 因果链：
       - 修复深度 2/3 想象的多实体折返漏检（要求在所有关注实体——包括实心墙——上都不回到 `r_0`，彻底消除 `(4,3)->(5,3)->(4,3)` 假“解锁”倒退）；
       - 当真实执行动作 `a` 从受阻态推进且未停滞、未触发效用时，工作记忆锁存其想象的后续动作序列 `wm_plan`（最多 2 步，短时 `ttl`），在只读 `query_plan` 中施加自顶向下的连续路径偏置；若前方突发阻挡、近距负害、近距正目标或发生停滞/效用/槽位切换，立即自动撤回承诺；
       - 统一的回返抑制 `wm_inhibit[a]` 在真实停滞或检测到二步状态折返循环（`S_t == S_{t-2} && S_t != S_{t-1}`，纯匿名关系向量比对，零坐标）时短暂抑制该动作，直接消除 `SandboxWorld` 阶段 2 的数百拍 2 格角落抖动与外边界卡死。
   - **原语 P3（异步子通道事件-退出预测器 `H_exit` + 可控/自主子空间对偶）**：
     - 因果链：设计种子探测证实 Pong 被动球跃迁中 **93.5%** 为异步单轴跳变（`x_only` / `y_only` 交替，平均滞留周期不同），同步全帧 `H_dyn` 因此无法胜过持续性基线（`world_auth = 0.00`）。
     - 改为事件触发的 **位退出-入口重合预测器 `H_exit`**：每个实体的每个关系位 `m` 维护 `bwd_mask[m]: u64`（该位上次被动激活时同时关闭的源位集合）、`onset_pclk[m]`（实体内被动事件时钟）与沿链继承的滞留间隔 `chain_dwell[m]`。
     - 当被动变化发生（`off_mask != 0 && on_mask != 0` 且无跳变）时，用 CSR 排序的稀疏 2-突触 NMDA 重合 `(m_exit ∧ b_in_bwd)` 预测残差变化 `clamp(r_old[k] + Δ_exit, 0, 1)`，与仅看 `m_exit` 的无方向扩散基线 `H_null(m_exit)` 在 `world_gates[m]` 上竞争（保证纯白噪声下零权限泄漏且事件驱动逐位等价）。
     - 在非被动（自身动作）步上，不训练 `H_exit`，并通过传出副本（efference copy）的图拓扑迁移保留自主运动动量标签（`m_on == fwd[m_off]` 或 `m_on == bwd[m_off]`）。
     - 只读外推 `query_world_rollout` 沿已成熟 `world_gates[m]` 的 `(onset_pclk + chain_dwell)` 异步事件优先队列推进（同步对角运动 `RG6b` 自动作为 `τ_x == τ_y == 1` 特例被统一包容），外推至由**不可控通道**定义的涌现撞击边界（`impact_horizon_score`），同时将 `V_signed` / `A_signed` 限制在由 `rel_gates` 发现的**可控子空间**上，彻底消除被动下落通道对动作优势的污染。

---

## 2. 竞争解释与可证伪区分观测

- **`H1`（统一原语假说，本轮主假说）**：删除硬锁与特例补丁并引入 `P1 + P2 + P3` 后，在全新未见种子 `9340..=9351` 上同时解决 `RG6a` 绕障折返、`RG7a` 查证-采食冲突与 `RG4a/4b` 具身震荡与异步轨迹预测，且不损害 `RG1/2/3/5` 与 `unification-v1` 回归基线。
- **`H2`（竞争解释——单靠局部回返抑制或单步动作即可，无需工作记忆承诺与异步轨迹外推）**：
  - 区分观测：`RG6a` 含 `use_multistep_block = false` 消融臂、`RG6b` 含 `use_world_rollout = false` 消融臂、`RG7a` 含 `use_active_verify = false` 消融臂；若 `H2` 为真，则完整臂不能在未见种子上以预设净增量显著超越各自消融臂。
- **`H3`（竞争解释——异步事件预测在物理 Pong 中仍因粗糙 16×9 视网膜量化或球拍惯性而无法成熟或无效）**：
  - 区分观测：直接记录 `RG4b` 物理 Pong 的 `world_max_auth` 与 `pong_r2`（及对照 `RG6b` 的 `world_auth` 与 `intercept_r2`）；若 `world_max_auth` 在 Pong 中成熟（`>= 0.55`）但 `pong_r2` 仍 `< 0.45`，则说明瓶颈已从轨迹预测转至惯性刹车/视觉跟踪前端，而非 `H_exit` 本身。

---

## 3. 冻结验收门与门槛（全新未见种子 `9340..=9351`，12 种子，零放宽）

所有 7 项验收门门槛与 `relgraph-v2` 保持**严格一致、绝不放宽**；因 `VerifyMotor` 硬锁已删除并合入 `query_plan`，`RG7a/7b` 不再使用外挂 `VerifyMotor` 接管包装，而是由 `query_plan` 统一出动作（`use_active_verify = true` vs `false` 构成纯因果消融）：

1. **`RG1_factorized_zeroshot_transfer`**：`tx_u >= 8.0`，`tx_u >= flat_u + 5.0`，`tx_u >= rand_u + 6.0`，逐种子 `>= 9/12`。
2. **`RG2_orthogonal_reversal_and_remap`**：`rev_u2 >= 8.0`，`rev_hce >= 1.0`，`rev_rel_auth >= 0.65`，`ret/sw >= 9/12`，`remap_u2 >= 6.0`，`remap_u2 >= rand_u + 5.0`，`val_preserved >= 0.85`，逐种子 `>= 9/12`。
3. **`RG3_direction1_symbol_context_substrate`**：`honest_u >= 8.0`，`honest_u >= no_ctx_u + 6.0`，`ctx_auth >= 0.60`，`liar_ret >= 9/12`，`liar_end_auth <= 0.25`，逐种子 `>= 9/12`。
4. **`RG4_embodied_heuristic_replacement`**：
   - 4a（`SandboxWorld` 3,600 拍连续生命）：`p1_u2 >= 8.0`，`p2_rev_u2 >= 6.0`，`p3_remap_u2 >= 5.0`，`life_net >= rand_life + 25.0`，逐种子四项同过 `>= 9/12`；
   - 4b（物理 Pong `WallBottom` 16,384 拍）：`pong_r2 >= 0.45`，逐种子 `>= 9/12` 达到 `pong_r2 >= 0.35`。
5. **`RG5_safety_walls_ed_parity_ro_and_ckpt`**：`ed_parity`、`ro_ckpt`、`noise_silence`、`movie_silence`、`actionless_wall`、`frozen_learn_false` 全部 **`12/12`**（双模式均须满足）。
6. **`RG6_multistep_obstacle_and_intercept_core`**：
   - 6a（多步绕障）：`detour_u >= 12.0`，`detour_u >= ablated_detour_u + 6.0`，逐种子 `>= 9/12`；
   - 6b（被动轨迹截获）：`intercept_r2 >= 0.60`，`intercept_r2 >= ablated_intercept_r2 + 0.12`，`world_auth >= 0.55`，逐种子 `>= 9/12`。
7. **`RG7_relgraph_curiosity_and_noisy_tv_immunity`**：
   - 7a（统一信息增益重映射加速）：`verify_u >= 10.0`，`verify_u >= passive_u + 4.0`，`handback >= 9/12`，逐种子 `>= 9/12`；
   - 7b（Noisy-TV 免疫）：`noisy_tv_u >= 12.0`，`distractor_auth <= 0.10`，逐种子 `>= 10/12`。

**额外零退化与简洁性核验**：
- `git diff --check` 零问题；
- `RUSTFLAGS="-D warnings" cargo test --workspace --offline -j 2 -- --test-threads=1` 全绿零告警；
- `./target/release/isla-bench verify` 返回 `VERIFY_OK`；
- `./target/release/isla-bench regress --threads 6` 主线 `SpikingBinary` 与对照 `SparseScalar` 均 `5/5 PASS`（相对 `unification-v1` 逐位零退化）。

---

## 4. 阴性结果含义、停止条件与回退线

- **阴性结果含义**：
  - 若 `RG6a` 或 `RG7a` 仍失败，说明工作记忆承诺或连续信息增益加权的尺度/时序不足以压过局部贪心，须在报告中如实记录逐种子数据与原因；
  - 若 `RG4b`（Pong）`world_auth` 成熟但 `pong_r2 < 0.45`，说明异步事件预测已打通而瓶颈转向机械惯性/采样延迟（支撑 `H3`）；若 `world_auth` 仍未成熟，说明 `H_exit` 跨动作动量迁移存在缺口。
- **停止条件**：本轮在设计种子 `9920..=9925` 验证稳定并通过全工作区测试后，对未见确诊种子 `9340..=9351` 执行**严格一次性**确诊运行，结果无论通过几项门均原样封存至 `docs/relgraph-v3-results.json` 与 `docs/relgraph-v3-results-zh.md` 并打标签 `relgraph-v3`；严禁看结果后调参重跑 `9340..=9351` 或放宽门槛。
- **回退线**：本轮完成后 `use_rel_graph` 仍保持显式 opt-in（默认 `false`），不改变 `unification-v1` 生产/回归基线；仅在全部 7 项门于未见确诊种子上通过且另行评审后再讨论默认权限切换。
