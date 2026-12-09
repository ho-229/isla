# 架构大统一与连续多物体沙盒预注册（`unification-v1`，全新未见种子 `9040..=9051`）

- **日期**：2026-12-10
- **历史归档分支**：`archive/stages-1-to-9`（固定于 `b4b5752` / `tag: stage9-0-v1`，完整保留 31 个 `stage*.rs` 历史脚本与全部已封存记录；历史实验不改判）
- **主验收线**：`Mode::SpikingBinary`（1-bit 稀疏脉冲主线）；`Mode::SparseScalar` 仅作对照分报，不替代主线。
- **边界声明**：纯 CPU、零 GPU、零反向传播、仅 `serde = "=1.0.229"` 与 `serde_json = "=1.0.137"`；核心学习器只接收感觉活动、实际执行动作副本、在线 utility、effort、missingness；不向核心传递坐标/物体标签/碰撞方程/`terminal` 判分信号；内生节律仍报 `UnavailableNoLocalCycle`，主观体验仍作开放问题。

---

## 1. 三 Crate 清晰边界（核心图独立，应用与视觉预处理外置）

1. **`crates/isla-core`（纯领域无关核心图与通用认知原语，零 2D/像素/窗口概念）**：
   - `ops`：稀疏位/动作校验、PRNG、稀疏 top-k 与稳态工具；
   - `authority`：`AuthorityGate`（L3 发育式二阶 CUSUM/LCB 权限门）与 `SelfMonitor`；
   - `memory`：`EpisodicMemory`（DG/CA3 一次性稀疏模式分离与图内自发神经重放）、`PlasticValenceNet`（无反传局部竞争 Hebbian + 稳态 + 第三因子排斥）、`ContextMemoryZone`（事件门控慢工作记忆）；
   - `graph`：`SparseGraph`（动作条件预测图、上下文槽切换与多步只读推演）；
   - `zone`：`ZoneGraph`（多区域稀疏集群图研究变体，与未来新图变体同居 `isla-core`）；
   - `stream` / `stream_zones` / `recruit` / `subgoal` / `latent`：领域无关稀疏二进制流因果栈（`ChannelAgency`、`ConjunctiveDelayZone`、`CrossChannelConjZone`、`ResidualRecruitZone`、`StreamGoalZone`、`CausalSubgoalPlanner`、`CuriosityMemory`、`LatentAssemblyZone`），通过领域无关 trait `MotorBridge` 接受外部运动器桥接，**彻底移除 `isla-core` 对 `ReafferenceField` / 2D 视网膜宽高 / `ContactToolTracker` 的任何耦合**。
   - **清理项**：从主分支 `isla-core` 移除 Stage 9 扁平像素查表实验（`align.rs` 与 `LateralState` 的 `D×D` 像素穷举表，已在 `archive/stages-1-to-9` 完整保留）。

2. **`crates/isla-embodied`（2D 视觉预处理与统一具身玩家）**：
   - `events`：`SensoryInput`、`EventLayer`（2D 稀疏亮灭事件提取）；
   - `motion`：`MotionCompLayer`（全局相机平移补偿）与 `rollout_external_target`；
   - `agency`：`ReafferenceField`（2D 自体再传入与多槽身体图谱）；
   - `tool`：`ContactToolTracker`（2D 接触推动工具解耦，从原 `stream.rs` 迁出）；
   - `frontend`：`VisualFrontend`（2D 追踪、注意焦点、2D Bellman 价值波，桥接 `isla_core::memory`）；
   - `planner2d`：`Planner2D`（2D 工具/钥匙门多步只读规划）；
   - `agent`：**唯一统一具身玩家 `EmbodiedAgent` 与精简配置 `PlayerConfig`**（默认开启全部成熟能力：`body_slots`、`planner2d`、`event_driven`、`neural_replay`、`plastic_cortex`、`wm_zone`、`tool_zone`、`episodic`、`cost_gate`；将 42 个历史微调开关收口为少量清晰架构选项 + 可选抽象流挂载，且所有默认环境均使用**同一套默认 `PlayerConfig`**，零按任务切开关）。

3. **`crates/isla-bench`（精简核心回归套件 + 连续多物体交互沙盒）**：
   - 主分支删除 31 个 `stage*.rs` 历史脚本（完整留在 `archive/stages-1-to-9`），收口为 4 条清晰命令：
     - `info`：工作区架构摘要；
     - `verify`：跨 14 环境 × 2 模式的只读查询、检查点续行、缺测与 efference 强不变式核验；
     - `regress`：**核心回归套件**（5 项核心验收门 + 单核吞吐，涵盖真实 Pong 与极性反转、2D 工具/钥匙门/CLS 重放、纯 `isla-core` 抽象流/工作记忆/3 元招募、匿名高维潜态发现与撤回、ED 零差/RO/检查点/四道安全墙）；
     - `sandbox`：**全新连续生命多物体交互沙盒**（全新未见种子 `9040..=9051`）。

---

## 2. 冻结验收门

### A. 核心回归套件 `isla-bench regress`（检验重构零退化，12 种子）

1. **`R1_unified_arcade_pong_and_polarity`**（同一默认 `PlayerConfig` 跑 `WallBottom`、`WallSide` 与中段极性反转）：
   - `wb_r2 >= 0.45`、`ws_r2 >= 0.40`、`rev_post >= 0.35`、`body_auth >= 0.70`。
2. **`R2_2d_tool_keydoor_cls_and_plastic_cortex`**（2D 钥匙门/推箱规划 + 情景记忆 1-shot + CLS 重放 + 可塑皮层）：
   - `keydoor_full >= 0.55` 且 `>= keydoor_noplan + 0.25`；`cls_replay >= cls_sham + 0.15`；`plastic_acc >= 0.75`。
3. **`R3_pure_core_stream_wm_3way_and_subgoal`**（纯 `isla-core`，零 `isla-embodied` 依赖：工作记忆 + 3 元双钥匙招募 + 深度子目标）：
   - `lock_full >= 0.25` 且 `>= lock_norec + 0.15`、`two_way_occ == 0.0000`、`noise_mx == 0.0000`、`wm_recall >= 0.85`。
4. **`R4_pure_core_latent_salience_and_remap`**（纯 `isla-core`：`LatentAssemblyZone` 96 线发现、纯度与中段重映射撤回）：
   - `ctrl_sal >= 0.75`、`purity >= 0.90`、`noise_mx <= 0.05`、`clock_mx <= 0.05`、`old_wire_ret >= 28/32`、`old_sal_post <= 0.05`。
5. **`R5_safety_walls_ed_parity_ro_and_ckpt`**（`EmbodiedAgent` 与纯 `isla-core` 全线安全红线）：
   - `ed_parity == 12/12`、`ro_ckpt == 12/12`、`noise_silence == 12/12`、`movie_silence == 12/12`、`actionless_wall == 12/12`、`frozen_learn_false == 12/12`。

### B. 全新连续生命多物体交互沙盒 `isla-bench sandbox`（全新未见种子 `9040..=9051`，12 种子）

**单一默认 `EmbodiedAgent`（零阶段特调开关、零重置、零 `terminal` 标志）** 在 `16×12` 连续演化的多物体世界里度过完整一生（4 个连续阶段，共 `4,800` 拍，每阶段 `1,200` 拍，同时存在 `2×2` 可控本体、2 个移动正效用食物 `+1.0`、2 个移动负效用危险物 `-1.0`、静态障碍墙与周期闪烁干扰物；不同类别物体具不同局部轮廓）：

- **Phase 1（冷启觅食，`t = 1..1200`）**：自主定位自体、区分食物与危险物、取得正净效用；
- **Phase 2（中段善恶效价翻转，`t = 1201..2400`）**：食物与危险物轮廓对应的 `+1.0 / -1.0` 效用瞬间互换（不断流、不告知）；检验高置信错误检测、旧效价撤回与后半段效用回正；
- **Phase 3（中段按键重映射 + 相机平移，`t = 2401..3600`）**：4 方向按键轮换重映射并伴随偶发全局平移（不断流、不告知）；检验主体/运动权限撤回、主动查证再锚定与后半段效用回正；
- **Phase 4（强干扰风暴持续适应，`t = 3601..4800`）**：场景边角加入高活跃不可控闪烁干扰群，同时继续动态觅食避险。

对照消融（同种子 `9040..=9051`）：`full`（统一默认玩家）vs `no_memory`（关闭情景记忆与可塑皮层）vs `random`（随机基线）。

**冻结门槛（主线 `Mode::SpikingBinary`）**：
1. **`S_P1_bootstrap_foraging`**：后半段净效用均值 `p1_u2 >= 6.0` 且 `>= p1_rand + 5.0`，逐种子 `>= 9/12`；
2. **`S_P2_valence_reversal_readapt`**：善恶翻转后后半段净效用均值 `p2_u2 >= 4.0` 且 `>= p2_nomem + 3.0`，且发生实际高置信错检测与撤回/重适应（`p2_hce_mean >= 1.0`），逐种子 `>= 9/12`；
3. **`S_P3_remap_shift_recovery`**：按键重映射+相机平移后后半段净效用均值 `p3_u2 >= 4.0` 且 `>= p3_rand + 3.0`，`verify_episodes >= 1`（`>= 9/12` 种子），逐种子 `>= 9/12`；
4. **`S_P4_distractor_storm_and_lifetime`**：干扰风暴阶段后半段均值 `p4_u2 >= 5.0`、`lifetime_full >= lifetime_nomem + 15.0`、`lifetime_full >= lifetime_rand + 20.0`、全生命周期 `ed_parity == 12/12` 与 `ro_ckpt == 12/12`，逐种子 `>= 9/12`。

---

## 3. 停止条件与回退线

- 若 `R1..R5` 任一核心回归或安全红线出现退化，必须先定位修复至全部回归清零；
- `sandbox` 在 `9040..=9051` 的首轮确诊结果原样封存，不调阈值、不在确诊种子上二次调参重跑；所有历史阶段可随时从 `archive/stages-1-to-9` 分支完整复现。
