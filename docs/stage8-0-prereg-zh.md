# Stage 8 预注册：从匿名高维稀疏神经流自主形成可迁移可撤回中间状态（`stage8-0-v1`，全新未见种子 `8440..=8451`）

- **日期**：2026-12-09
- **基线提交**：`3f4ffee`（`crates/` 严格等于已审基线 `16eae7f` / `8375941`）
- **全新未见确诊种子**：`8440..=8451`（12 个种子；历史种子 `2140..=8351` 与设计种子 `9300..=9799` 绝不用于本轮确诊主张）
- **主验收线**：`Mode::SpikingBinary`（输入突触门控与潜态输出均为严格 1-bit `{0, 1}` 稀疏脉冲）；`Mode::SparseScalar` 仅作对照分报，不替代主线
- **工程红线**：纯 CPU、零 GPU、零 backprop、零外部 ML 依赖（仅 `serde` / `serde_json`）、单 `pub struct Agent`、严格 opt-in（默认关闭，`stage1..stage71h` 保持零退化）

---

## 1. 研究目标与要拆除的脚手架

此前 Stage 7.0/7.1 虽已在匿名离散通道上验证了多步因果组合与主动好奇，但 2D 具身与抽象因果流之间仍依赖两块手工脚手架：
1. `lib.rs` 中手写的 4 位语义桥接 `BRIDGE_2D_BITS`（`px >= width/2`、`py >= height/2`、`self_moved`、`self_adjacent_object`）；
2. `subgoal.rs` 中读取 2D 坐标与方向先验的 `BridgeMotor`。

**Stage 8 的核心问题**：当输入变成**匿名、高维、带遮挡/丢脉冲噪声、混杂强随机雪花与确定性不可控时钟干扰、且连线编号每粒种子随机全排列**的稀疏脉冲流 `x_t ∈ {0, 1}^D`（包括原始匿名 2D 视网膜像素流），**不给坐标、不给物体标签、不给 `BridgeMotor`、不用反传**，系统能否：
1. 仅靠局部动作-世界对比（复用 `AuthorityGate`）自主识别可控感觉连线、屏蔽随机噪声与确定性不可控干扰；
2. 自主招募紧凑、稀疏、抗噪声的潜态细胞集群 `z_t ∈ {0, 1}^M`（不分裂、不把噪声编进潜态）；
3. 直接把 `z_t` 接入既有通用因果图（`ChannelAgency` + `CrossChannelConjZone` + `StreamGoalZone` + `CausalSubgoalPlanner` + `CuriosityMemory`），完成**穿越自发学得潜态的多步规划**；
4. 将已学得的潜态表征与潜态转移图**迁移到未见的新下游因果任务**（含冻结编码器迁移对照）；
5. 在感觉连线中途失效/对调（原可控连线变噪声、原干扰连线变可控）时**撤回旧连线与旧因果权威并重新适应新表征**。

---

## 2. 候选机制：`LatentAssemblyZone`（`crates/isla-core/src/latent.rs`）

全图内持久状态（受 `save_bytes/load_bytes`、只读 `query`、`missing` 删失与 `use_event_driven` 管理）：

1. **发育式逐线可控显著性门（`WireUnit`，复用 `AuthorityGate::new(2)`）**：
   - 每根匿名输入线 `i ∈ 0..D` 出生时为静默观察者（`authority = 0.0`，突触关闭，不参与潜态招募）。
   - 仅利用本地历史与实际执行动作 `a_{t-1}`，对比动作条件预测（`best(a_p[prev_x, a], z_act_p[prev_z, a])`）与无动作世界基线（`best(w_p[prev_x], z_noact_p[prev_z])`），保留 `seen_mask == 3`（非零方差）与冷启动首访 `observe_uncomparable` 纪律，严守 `GATE_GAMMA = 0.97`（吸收 `stage7-1-hard-v2` 教训，绝不放宽小优势遗忘率）。
   - 当 `wire[i].gate.authority() >= 0.25` 时突触解静默：主线 `Mode::SpikingBinary` 输出严格 1-bit 门控脉冲 `sx[i] ∈ {0, 1}`；对照 `Mode::SparseScalar` 输出连续门控值 `auth * x[i]`。
   - 当可控连线变坏/变噪时，CUSUM 自动撤回 `authority -> 0.0`，重新静默该线。
2. **共振阈值竞争潜态招募（ART 式稀疏 WTA，`M` 个潜态单元，输出 `z_t ∈ {0, 1}^M`）**：
   - 所有潜态单元初始未分配（Occam 稀疏）；若当前无任何解静默输入脉冲（如纯噪声、纯时钟、`no_body`），输出全零 `[0; M]` 且零招募。
   - 对已分配且仍具突触支持（`salient_overlap >= 0.20`）的单元计算归一化余弦相似度；若最优单元满足共振阈值 `sim >= vigilance`（默认 `0.55`；前 4 次命中允许幼态吸收同现连线），则胜出并按冷却步长更新局部感受野 `w[j]`；否则招募空闲槽位（若满槽则优先回收已失神经支配 `salient_overlap < 0.20` 或长期静默的槽位）。
3. **无手工桥接接入通用因果图**：
   - `Agent` 通过 opt-in 配置（`latent_input_dim`、`latent_units`、`latent_from_retina` 等）将 `z_t` 拼在 `stream_obs` 之后送入既有 `StreamStack`；缺测时删失潜态通道（`valid_len = stream_obs.len()`），不产生虚假转移。

---

## 3. 因果链与竞争假说

- **`H_salience_art_latent`（主假说）**：逐线 `AuthorityGate` 显著性门清除高方差随机噪声与确定性周期干扰，使共振竞争集群只锁住可控潜态流形，进而在零 `BridgeMotor` 条件下支撑跨潜态多步规划、新任务迁移、失配撤回与原始匿名 2D 视网膜无桥接规划。
- **`H_distractor_collapse`（竞争假说 1 — 无门控对照）**：若去掉逐线可控显著性门（`no_salience` 消融）或使用固定随机稀疏投影（`frozen_rand` 消融），高方差噪声与确定性周期时钟会淹没潜态表示，导致规划崩溃。
- **`H_retraction_failure`（竞争假说 2 — 失配锁死假说）**：若连线对调后旧 `AuthorityGate` 不能撤回或失神经槽位无法回收，则冻结编码器对照（`no_readapt`）停在低分，而完整在线机制应先撤回再恢复。
- **`H_noise_hallucination`（安全红线假说）**：在纯随机 64 路噪声或纯确定性不可控 64 路循环电影中，系统若出现虚假解静默或潜态招募，则直接判伪。

---

## 4. 冻结验收门与边界探针（全新未见种子 `8440..=8451`，12 种子）

所有结果必须**分开报告**：表征指标（`ctrl_sal`、`noise_sal`、`clock_sal`、`active_units`、`state_purity`）、迁移指标、撤回指标与冻结评估（`learn = false`）行为指标。

### 门 1：`S8_anonymous_highd_distractor_discovery_and_plan`
- **任务**：隐藏 2×2（4 态）世界（每粒种子随机动作映射）编码为 `D = 64` 匿名全排列脉冲流（`32` 可控分布式连线 + `15%` 丢脉冲 + `3%` 椒盐噪声 + `16` 路 50/50 随机噪声 + `16` 路确定性 4 相位不可控时钟），叠加 3 通道下游脉冲链（须先导航到隐态 `S*` 按 `k0 -> c0`，再 `k1 -> c1`，再 `k2 -> c2` 得效用 `+1.0`）；**零 `BridgeMotor`、零 2D 坐标**。
- **过门条件**（主线 `Mode::SpikingBinary`）：
  - 逐种子达标 `>= 9/12`（单种子：`ctrl_sal >= 0.55`、`noise_sal_max <= 0.05`、`clock_sal_max <= 0.05`、`active_units <= 7`、`purity >= 0.75`、`rew_full >= 12` 且 `rew_full >= rew_nosal + 6` 且 `rew_full >= rew_froz + 6`）；
  - 群体均值：`rew_full >= 18.0`、`rew_nosal <= 6.0`、`rew_froz <= 6.0`、`rew_rand <= 2.0`、`noise_sal_max <= 0.05`、`clock_sal_max <= 0.05`。

### 门 2：`S8_latent_transfer_to_unseen_downstream_task`
- **任务**：Phase 1 学完 64 路隐态流形与任务 A（隐态 `S_A` -> 2 步链）；Phase 2 切至全新下游任务 B（不同隐态 `S_B != S_A` -> 新 2 步链，严格短预算 `700` 步），比较：
  - `transfer`（继承 Phase 1 全部状态继续在线学习）、
  - `frozen_enc`（Phase 2 **冻结 `LatentAssemblyZone` 编码器权重与显著性门**，仅下游 `StreamStack` 学新任务 B）、
  - `fresh`（从零开始同预算 `700` 步）。
- **过门条件**：
  - 逐种子达标 `>= 9/12`（`tx >= 12`、`tx >= fresh + 6`、`frz_enc >= 12`、`frz_enc >= fresh + 6`）；
  - 群体均值：`tx >= 18.0`、`frz_enc >= 18.0`、`tx >= fresh + 10.0`、`frz_enc >= fresh + 10.0`。

### 门 3：`S8_sensory_remap_mismatch_retraction_and_readapt`
- **任务**：Phase 1 掌握 64 路噪声流 + 隐态下游链（`eval_p1`）；Phase 2 中途**对调感觉连线**：原 32 路可控线变为纯 50/50 随机噪声，原 32 路干扰线变为新随机排列的 32 路可控状态编码。比较完整在线适应与 `frozen_no_readapt` 对照。
- **过门条件**：
  - 逐种子达标 `>= 9/12`（`p1 >= 12`、`old_wire_ret >= 20`、`old_sal_post <= 0.15`、`new_sal_post >= 0.55`、`p2 >= 12`、`p2 >= no_readapt + 8`）；
  - 群体均值：`p1 >= 18.0`、`p2 >= 16.0`、`no_readapt <= 4.0`、`old_sal_post <= 0.08`、`new_sal_post >= 0.65`。

### 门 4：`S8_real_2d_retina_no_bridge_multimodal`
- **任务**：真实 2D 网格视网膜（`8×8 = 64` 原始二值像素，含 `2×2` 移动本体 + 墙体 + 12 像素边缘背景闪烁干扰，且对输入通道做随机排列消除 2D 几何先验），**完全关闭 `ReafferenceField` 桥接、`Vision`、`Planner2D`、`BRIDGE_2D_BITS` 与 `BridgeMotor`**，仅靠 `LatentAssemblyZone` (`latent_from_retina = true`) + `StreamStack` 解决“导航至右半区/目标象限并按触发键启动 2 步抽象下游奖励链”。
- **过门条件**：
  - 逐种子达标 `>= 9/12`（`full >= 10`、`full >= nolat + 6`、`full >= rand + 6`、`dist_sal_max <= 0.05`）；
  - 群体均值：`full >= 14.0`、`nolat <= 4.0`、`rand <= 2.0`、`dist_sal_max <= 0.05`。

### 门 5：`S8_ed_parity_ro_ckpt_nobodystream_and_walls`
- **任务与过门条件**：
  - `ed_parity == 12/12`（`use_event_driven = true` vs `false` 逐拍动作与潜态输出严格零差）；
  - `ro_ckpt == 12/12`（只读 `query` 零字节变、中段 `save_bytes/load_bytes` 续行严格零差）；
  - `pure_noise_64 == 12/12`（64 路纯噪声流：`max_sal == 0.0000`、`allocated == 0`、`stream_auth == 0.0000`、`false_plans == 0`）；
  - `uncontrollable_movie_64 == 12/12`（64 路确定性周期循环电影：`max_sal == 0.0000`、`allocated == 0`、`stream_auth == 0.0000`、`false_plans == 0`）；
  - 核心零退化：`arcade_wb >= 0.45` 且 `latent=false` 严格 `diff == 0.000000`。
- **3 条诚实边界探针（`ExpectedWall`，不包装为过门）**：
  1. `S8_actionless_zero_salience_wall`：可控 64 路流但 `prev_action = None` -> `action_updates == 0`、`max_sal == 0.0000`、`allocated == 0`；
  2. `S8_frozen_learn_false_zero_drift_wall`：`learn = false` 下 `LatentAssemblyZone` 字节状态零变化；
  3. `S8_overcapacity_exceeds_M_wall`：`20` 个正交可控状态输入仅 `M = 6` 槽位的 `LatentAssemblyZone` -> 如实撞上容量墙（`purity < 0.55`），证明内部没有隐藏宿主词典。

---

## 5. 停止条件、回退线与边界声明

- 若安全红线（`pure_noise_64`、`uncontrollable_movie_64`、`actionless_wall`、`frozen_wall` 或既有 `stage62/63b/71` 回归）任何一项失守，立即停机排查或回退；
- 失败门保持失败，绝不在 `8440..=8451` 上调阈值、挑种子或反复刷改；
- 本阶段聚焦从匿名高维稀疏脉冲流形成可迁移可撤回的中间状态，不宣称生物皮层等价；内生节律仍报 `UnavailableNoLocalCycle`，主观体验仍作开放问题。
