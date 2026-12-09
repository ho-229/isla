# Stage 9 预注册：零 2D 先验的分解式自体×世界潜态对齐——全排列真实 Pong 与非具身跳跃话题稀疏流（`stage9-0-v1`，全新未见种子 `8740..=8751`）

- **日期**：2026-12-09
- **基线提交**：`ae7fde5`（Stage 8 已封存于 `stage8-0-v3` `6ee6fcb`，`subgoal.rs` 已按 v3 预注册 §5 回退至与 `e16c700` `0 bytes diff`）
- **历史不改判声明**：`stage1..stage80-v3` 及所有历史封存报告保持 `0 bytes diff`；本轮使用全新未见种子 **`8740..=8751`**（12 种子；历史 `2140..=8651` 与设计种子 `9300..=9899` 均不用于确诊主张）。
- **主验收线**：`Mode::SpikingBinary`（1-bit 稀疏脉冲门控主线）；`Mode::SparseScalar` 仅作对照分报，不替代主线。
- **零 2D 先验与边界声明**：本阶段所有任务在核心侧均以 `Ablation::LocalOnly` 关闭 `ReafferenceField`、`Vision`、`MotionCompLayer`、`Planner2D`、`BridgeMotor` 与 2D `SparseGraph`；输入全部经过随机排列（零 `(x, y)` 坐标、零物体标签、零碰撞方程、零 `terminal` 判分信号、零反向传播、零外部 ML 依赖）；内生节律仍报 `UnavailableNoLocalCycle`，主观体验仍作开放问题。

---

## 1. 科学问题与统一架构假说

Stage 8 证明了从高维匿名稀疏脉冲流中自主剥离可控自体线并形成 `z_self`（纯度 `0.987`、32/32 重映射归零）的可行性，但留下两个迈向通用在线学习的核心缺口：

1. **连续宽体的单线对称瓶颈**：在真实 `ArcadeWorld` Pong（`16×9 = 144` 全排列像素 + 32 路随机噪声 = `176` 路匿名线）中，球拍宽 3–4 像素且带连续 `Drive` 惯性；孤立单像素的 `P(1|1, L)` 与 `P(1|1, R)` 对称近相等，无法仅靠单线马氏统计判别。**假说**：在全排列匿名线上引入**稀疏横向邻元动作条件起跳预测**（`x_j(t-1)=1, x_i(t-1)=0, a -> x_i(t)=1` 对比无动作基线 `x_j(t-1)=1, x_i(t-1)=0 -> x_i(t)=1`，仅选有正 Brier 增益且高置信事前预测的稀疏活跃前突触线 `j`），无需任何 2D 坐标即可把全部可控球拍像素从运动球与 50/50 噪声中剥离（`ball_self = 0.0000`, `noise_self = 0.0000`）。
2. **外源动态世界 × 自体对齐（具身 Pong 与非具身“跳跃对话”稀疏流的同构性）**：无论是真实全排列 Pong 中的自由飞行球，还是非具身稀疏符号流中突然跳变的外部话题（不受智能体动作控制、却决定与哪个可控自体态 `z_self` 对齐才能获得效用），都需要将“可控自体 `z_self`”与“不可控但有结构的外源世界线 `x_w`”分解表征，再通过局部资格迹与第三因子效用学习 `(x_w, z_self) -> utility`，由单一共享 `AuthorityGate` 对抗“与自体无关的纯世界效用基线 `b(x_w)`”校验因果归属，并经由在 `z_self` 上按状态变化事件驱动学得的自运动图（支持连续惯性与离散跳跃）规划多步动作。

---

## 2. 本轮新增与改动（全部显式 opt-in，既有配置 0 行为变化）

1. **显式 opt-in 横向邻元起跳显著性**（`crates/isla-core/src/latent.rs`）：
   - `LatentConfig` 新增 `#[serde(default)] pub use_lateral_salience: bool`（默认 `false`，Stage 8 零变化）；
   - 开启时维护稀疏活跃横向邻元起跳统计（`base_p`, `lat_no_p/eb`, `lat_ac_p/eb`, `lat_vis/ac_vis`），仅在 `pb == 0 && base_p[i] < 0.42` 时选最高 Brier 增益且满足 `(p_ac - 0.5).abs() >= 0.20` 与 `(p_ac - p_no).abs() >= 0.18` 的活跃稀疏前线 `j` 喂入 `WireUnit::gate`；保持严格 ED 零差与 `clear_continuity()` 清理。
2. **新增通用模块 `WorldAlignZone`**（`crates/isla-core/src/align.rs`，opt-in `CoreConfig::use_world_align: bool`，默认 `false`）：
   - **事件驱动自运动图**：每步跟踪 `move_r[s, a]`，在 `prev_z != cur_z` 时更新 `trans_p[pz, a, cz]` 对抗无动作基线 `trans_no_p[pz, cz]` 并经 `motor_gate: AuthorityGate::with_window(1, 0.985, 6.0)` 门控；只读 BFS `plan_to(cur, tgt)` 沿 `move_r >= 0.15 && trans_p >= 0.45` 规划多步路径，到达目标后选最低 `move_r` 动作保持（零硬编码 `stay` 键）。
   - **双时间尺度分解式自体×世界效用对齐**：
     - **即时分支（`v_imm[i, s]` vs `b_imm[i]`，`gate_imm`）**：每步在活跃稀疏外源线 `prev_obs[i] == 1` 与 `prev_z = Some(s)` 上更新，覆盖即时单步/纯正效用任务（跳跃对话、动态追逐）；
     - **延迟资格迹分支（`e_w[i]` 衰减 `0.88`，`v_del[i, s]` vs `b_del[i]`，`gate_del`）**：纯感觉衰减（**绝不借效用或判分清零资格迹**），仅在非零效用事件（第三因子）到达时以预接触 `prev_z` 更新，并在近接触外源线（`e_w >= 0.95`）上做单次聚合事前预测检验（避免同事件多帧重复计票），覆盖延迟触碰任务（全排列真实 Pong）；
     - **只读目标自体投票与规划**：严格 `&self` 只读；仅当 `motor_gate >= 0.35` 且对齐门 `>= 0.35` 时，由当前活跃外源线（`Mode::SpikingBinary` 1-bit 门控投票，`SparseScalar` 连续权威加权）投出最优目标 `s_star`，调用自运动图 BFS 返回首步动作。
3. **`Agent` 统一接入**（`crates/isla-core/src/lib.rs`）：
   - `CoreConfig` 增加显式 opt-in `latent_use_lateral: bool`、`latent_vigilance: Option<f32>`、`use_world_align: bool`（全部 `#[serde(default)]`）；
   - `Agent` 托管 `WorldAlignZone` 的完整生命周期（`reconnect` / `missing` / `save_bytes` / `load_bytes` / 只读 `query_world_align_plan` / `arbitrate_action`）。

---

## 3. 竞争假说与区分观测

- **`H_s9_unified`（主假说）**：同一套零 2D 先验的 `LatentAssemblyZone(+lateral)` + `WorldAlignZone` 能同时打通：(1) `176` 路全排列真实 `ArcadeWorld` Pong（`WallBottom`、`WallSide` 及中段极性反转）显著超越 `no_align` 与随机，且球/噪声自体权威为 `0.0000`；(2) `96` 路非具身跳跃话题稀疏流（含中段感觉重映射 + 规则翻转）自主找回自体并重对齐；(3) 全排列 `8×8` 动目标追逐；(4) 严格守住所有安全红线、不可控效用墙与 `stage62`/`stage71h` 零退化。
- **`H_unctrl_leak`（安全竞争假说 1）**：共享聚合 `align_gate` 在与 `z_self` 无关的外源效用（恒定 `+1` 外源事件或随机 `+/-1`）下可能产生假权威。**区分观测**：`S9_uncontrollable_utility_wall` 必须 `12/12` 保持 `align_auth == 0.0000`。
- **`H_lateral_ball_leak`（安全竞争假说 2）**：横向邻元起跳预测可能把自由飞行球或周期电影误认为可控自体。**区分观测**：Pong 中 `ball_self_max <= 0.05`、`noise_self_max <= 0.05`；Gate 2 中 `topic_self_max <= 0.05`、`clock_self_max <= 0.05`；Gate 4 中 `noise96 == 12/12`、`movie96 == 12/12`。
- **`H_remap_motor_stale`（适应竞争假说 3）**：中段极性反转或感觉重映射后，事件驱动自运动图或旧对齐权重可能滞留而无法恢复。**区分观测**：Pong 极性反转后半程 `rev_r2 >= 0.30`；跳跃对话 Phase 2 `old_wire_ret >= 24`、`old_sal_post <= 0.08`、`p2_full >= 55.0`。

---

## 4. 冻结验收门（全新未见种子 `8740..=8751`，12 种子，不放宽安全底线）

1. **`S9_permuted_pong_zero_2d_prior`**（真实 `ArcadeWorld` `WallBottom`、`WallSide` 与中段极性反转，`144` 全排列像素 + `32` 50/50 噪声 = `176` 线，每宏步 `10` 物理拍，`12,000` 宏步，`Ablation::LocalOnly` 零 2D 前端）：
   - 逐种子 `>= 9/12`（`WallBottom`：`pad_gt30 >= 10/16`、`ball_self_max <= 0.05`、`noise_self_max <= 0.05`、`wb_r2 >= 0.30` 且 `wb_r2 >= wb_noalign + 0.12`）；
   - 均值：`wb_r2 >= 0.35` 且 `wb_r2 >= wb_noalign + 0.15`、`ws_r2 >= 0.32` 且 `ws_r2 >= ws_noalign + 0.12`、`rev_r2 >= 0.30`、`ball_self_max <= 0.05`、`noise_self_max <= 0.05`。
2. **`S9_non_embodied_jumping_dialogue_stream`**（`96` 路匿名流：`32` 可控自体立场 + `32` 不可控跳跃话题 + `16` 纯噪声 + `16` 4 周期时钟，15% 丢脉冲 + 3% 椒盐，Phase 1 `2,400` 步学习 + Phase 2 中段感觉线对调与话题规则翻转 `2,400` 步）：
   - 逐种子 `>= 9/12`（`p1_full >= 45` 且 `>= p1_noalign + 20`、`old_wire_ret >= 24`、`old_sal_post <= 0.15`、`p2_full >= 40` 且 `>= p2_noalign + 15`、`topic_self_max <= 0.05`、`noise_self_max <= 0.05`、`clock_self_max <= 0.05`）；
   - 均值：`p1_full >= 60.0`、`p1_noalign <= 25.0`、`p2_full >= 55.0`、`p2_noalign <= 25.0`、`old_sal_post <= 0.08`、`topic_self_max <= 0.05`、`noise_self_max <= 0.05`、`clock_self_max <= 0.05`。
3. **`S9_permuted_2d_dynamic_chase_zero_prior`**（全排列 `8×8` 视网膜：可控 `2×2` 本体 + 自主弹跳 `1×1` 外源目标 + `12` 闪烁噪声，零 2D 前端，仅接触 `+1.0` 纯正效用）：
   - 逐种子 `>= 9/12`（`full >= 12`、`full >= noalign + 6`、`full >= rand + 6`、`dist_self_max <= 0.05`）；
   - 均值：`full >= 18.0`、`noalign <= 8.0`、`rand <= 8.0`、`dist_self_max <= 0.05`。
4. **`S9_ed_parity_ro_ckpt_noise_unctrl_and_walls`**：
   - `ed == 12/12`、`ro == 12/12`、`noise96 == 12/12`、`movie96 == 12/12`、`arcade_wb_std >= 0.45 (diff == 0.000000)`；
   - 4 条 `ExpectedWall`：`S9_uncontrollable_utility_wall (12/12)`、`S9_actionless_wall (12/12)`、`S9_frozen_learn_false_wall (12/12)`、`S9_random_noise_zero_align_wall (12/12)`。

---

## 5. 停止条件与回退线

- 若同期 `stage62`（`5/5 PASS`）、`stage71h`（主线 `2/4 PASS`）或 `ed/ro/noise96/movie96/unctrl_utility` 安全红线出现任何退化，立即停机定位或回退；
- 首轮确诊结果原样封存于 `8740..=8751`，失败门如实保留，绝不在 `8740..=8751` 上二次调参重跑。
