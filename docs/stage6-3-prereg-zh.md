# Stage 6.3 预注册方案（已冻结）：内置 2D 多步工具/钥匙-门规划 + 连续 `A → B → C → A` 迁移保持 + 零调参未见环境

- 日期：2026-12-09
- 状态：**已冻结**（先冻结提交，后改 Rust 代码）
- 回退基线：commit `45dfd05`（tag `stage6-2-v2`，`6940..=6951`，双模式 **`5/5 PASS`** 全子项 `12/12`，`no_body 336/336`，Pong `0.000000`），保持不动。
- **全新未见确认种子**：**`7040..=7051`**（12 颗；`2140..=6951` 均已查看，禁止复用；原型预检仅使用独立设计种子 `9300..=9307`）。
- 主线与参照：`Mode::SpikingBinary` 为唯一主线验收口径；`Mode::SparseScalar` 仅作同种子对照单独报告。
- 核心跃迁：
  1. **彻底拆除历史 2D bench 的 `bfs_first / cur_dir / action_for_dir / oracle gp` 拐杖**：新增 `Agent` 内置只读 2D 多步工具与子目标规划器 **`Planner2D`**（显式 opt-in `CoreConfig::use_2d_planner = false`），环境**只**向 `Agent::step` 传入原始匿名二值帧、`prev_action`、`utility`、`effort`，并直接执行 `Agent::step` 返回的 `chosen_action`。
  2. **零重置连续 `A → B → C → A` 三态迁移与保持**：同时检验 2D 多槽运动回召（`SparseGraph`）、3 语境 DG 情景记忆零样本保持（`EpisodicMemory`）与 3 阶稀疏因果流连续改线（`ResidualRecruitZone`）。
  3. **零调参未见 2D 环境**：同一默认 `use_2d_planner = true` 配置直跑 2 个全新尺寸与物理障碍/代价结构的新环境（`18×11 DetourKeySwamp`、`14×11 LWallCorridorBox`）。

---

## 1. 机制设计（[planner2d.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/planner2d.rs) + [vision.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/vision.rs) + [lib.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/lib.rs) + [recruit.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/recruit.rs)）

1. **合法在线外观因果学习（复用零改动 `percept::AppearanceValenceNet`，双模式同构，`prev_action=None` 严格零更新）**：
   - **`tool_val`（工具递送效用归因）**：仅在实际执行动作后，当 `ContactToolTracker` 跟踪到工具移动（`L1=1`）或伴随 `utility != 0` 发生捕获瞬移（按学习到的 `push_dir` 推算 `prev_tool + push_dir`），向 `prev_tracks` 中最近邻静态 `4×4` 轮廓 patch 记账实际 `utility`；若工具移动后邻接某静态多像素物体且 `utility == 0` 且当前预测 `< 0.35`，轻微衰减记 `-0.25` 避免在无奖励墙柱边反复蹭边。**零 oracle 目标坐标**。
   - **`unlock_val`（远端阻挡解除子目标归因）**：仅在实际执行动作且 `utility == 0` 时，若 `self` 踩入/消费某静态物体（排除单像素推箱）或顶撞某静态物体，统计 `prev_static`（`on_streak >= 2`）中距离 `prev_self` 与 `self_pos` 均 `L1 >= 2` 且非自主移动物体的消失像素数 `dist_off`：`dist_off >= 1` 记 `+1.0`，踩入消费却 `dist_off == 0`（假诱饵）记 `-0.85`。
   - **不可动物体冷却 `bump_cd`**：顶撞未动且非当前已认领工具（`t_auth >= 0.30`）的像素置冷却（每次 `+90`，上限 `240`，逐拍 `-1`），避免在死墙上空耗，同时不阻碍钉死箱子的主动查证撤回。

2. **严格只读三模态规划 `Planner2D::plan_action`（全部方向经 `ReafferenceField::query_local` / `ContactToolTracker::query_push` 映射，零硬编码键位）**：
   - **Mode 2（联合无死锁单箱推箱 BFS + 钉死查证）**：当 `tool.gate.authority() >= 0.30` 且存在 `tool_peak` 时，剔除 `tool_val < -0.35` 的已学惩罚台邻格（`bad_adj`），按 `2.5 * tv + 0.55 * (1 - tc) + 0.03 * tst` 排序候选静态物体，跳过箱子**已邻接却未给效用**的物体（`goal[bi]`），在 `(bx, by, entry_dir)` 联合状态空间做可达性校验 BFS（避免把箱子推入死角/内墙）；无目标台时按“内推优先 + 最高推箱置信方向”执行推箱查证，仅当 `st == sp && prev_self == Some(sp) && tool_stuck >= 2 && tool_stuck % 4 == 3` 时侧移 1 步维持身体权威与 `min_gap`。
   - **Mode 1（钥匙-门子目标路由 + 全视野代价感知 BFS）**：基于已学 `blocked_cells / blocked_hits / bump_cd / haz_mask` 构建阻挡图与可达集；若存在已知正效用可达目标（`vv >= 0.25`），用含 `cell_effort` 代价权重的全视野 BFS 绕开高代价区直奔目标（突破 `WAVE_SWEEPS=14` 视野上限）；若存在**不可达**非墙非毒目标，按 `2.5 * uv + 0.50 * (1 - uc) + 0.03 * ust - 0.015 * d` 选最优可达物体开路（支持多室多钥匙链与角色翻转）。
   - **Mode 3（自主接触好奇）**：当 `use_tool_zone && self_auth >= 0.50 && (t_auth < 0.30 || tp.is_none())` 时，筛选未冷却、非自主高速运动（`motion_ema < 0.25`）、非毒非假诱饵的孤立 `1×1` 像素，按 `18 * adj_occ + 边界惩罚 + 居中距离` 避开 `bad_adj` 与内外墙邻格，自主完成工具发现与重生后再认领。

3. **统一 `Agent` 接入与 `recruit.rs` 1 行连续改线修复**：
   - `CoreConfig::use_2d_planner: bool`（`#[serde(default)]`，默认 `false`，保证旧基准与 Pong 精确 `0.000000` 持平）。
   - 仅在 `self.verifying && (self.context == ContextState::Unknown || self.graph.is_paused())`（真实键位重映射）时让位给 `VerifyMode::Disagreement` 主动探测，不被单次顶撞钉死箱子的瞬态波动打断。
   - 新增只读接口 `Agent::planner2d()`、`Agent::query_plan_2d()`（以及 `Planner2D::tool_updates / unlock_updates / query_tool_val / query_unlock_val`）。
   - [vision.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/vision.rs) 仅新增 7 行只读 getter，动力学零改动。
   - [recruit.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/recruit.rs) 1 行修复：`if ret { u.qpos = 0; u.co_stage = 0; }`，使早期成熟的 3 阶槽撤回后可立即重扫全部候选，支持连续 `A → B → C → A` 改线（`9300..=9307` 预检 `8/8 [1.00,1.00,1.00,1.00], ret=3, nmx=0.0000`）。

---

## 2. 修改边界与行数上限

- 新增 `crates/isla-core/src/planner2d.rs`（**`≤ 170` 行**，含双模式不变量单测）；
- 微调 `vision.rs`（`617 → ≤ 628` 行）、`lib.rs`（`777 → ≤ 802` 行）、`recruit.rs`（`153 → ≤ 155` 行）；
- `isla-core` 总行数 **`≤ 5,155`** 行；全仓仅 **1 个 `pub struct Agent`**；
- **零字节改动**：`graph.rs (897)`、`events.rs (223)`、`percept.rs (476)`、`agency.rs (531)`、`stream.rs (344)`、`zone.rs (926)` 与全部历史 bench `stage36..stage62.rs`。
- 新增 `crates/isla-bench/src/stage63.rs` 并在 `main.rs` 注册 `stage63`（`stage63.rs` 内**零** `bfs_first / cur_dir / action_for_dir` 拐杖）。

---

## 3. 冻结验收门（全新未见确认种子 `7040..=7051`，5 项确认门 + 2 项诊断墙探针）

1. **`S63_blind_2d_tool_no_crutch`（零拐杖纯 `Agent::step` 2D 推箱发现、绕障递送、躲毒台与钉死撤回）**：
   - 全程盲跑 `Agent::step`，奇偶种子原生 `Rotate90` 键位映射：
     - (a) 发现（`1,200` 拍，`16×10`，2 死墙 + 1 反弹干扰球 + 1 可推箱）：`body_auth >= 0.70`、`tool_gate_auth >= 0.70`、`box_peak_auth >= 0.70`、`wall_mx <= 0.10`、`ball_pk <= 0.15`；同种子**无箱空对照** `max_tool_auth <= 0.10`（**`12/12`**）。
     - (b) 绕障递送 + 毒台回避（`1,600` 拍，`1×4` 中隔柱 + 瞬移 `2×2` `+1.0` 奖励台 + `3×1` `-1.0` 毒台，重生保持与 `self` `L1 >= 2`）：`caps >= 4`、`pos_ratio = caps / (caps + haz) >= 0.70`、`caps > rand_caps`、`caps > noplan_caps`（同种子 `use_2d_planner=false` 消融）。
     - (c) 原地自主钉死撤回（确保 `tool_auth_at(box) >= 0.70` 于内区 `[2..W-3, 2..H-3]` 后钉死 `260` 拍）：`nail_post < 0.30 && nail_ret >= 1`。
   - **通过标准**：主臂 `≥ 10/12` 且无箱空对照 **`12/12`**。

2. **`S63_blind_2d_key_door_subgoal`（纯 `Agent::step` 2D 钥匙-门子目标 + 假诱饵排斥 + 角色翻转 + 3 室双钥匙链）**：
   - 全程盲跑 `Agent::step`，奇偶种子原生 `Rotate90`：
     - (a) 2 室钥匙-门 + 假诱饵 + 翻转（`16×10`，前 `24` 局 + 翻转 `20` 局，随机门槽/位置/目标，捕获帧清除目标像素）：前段后 12 局 `solve >= 9/12 (0.75)`、`clean_key >= 7/12 (0.58)`、`solve_rate >= noplan_solve_rate + 0.35`；翻转后 12 局 `rev_solve >= 9/12 (0.75)`。
     - (b) 3 室 2 钥匙链（`18×9`，`key1(1×2) → door1 → key2(L形) → door2 → goal(2×2)`，20 局评后 12 局）：`chain_solve >= 8/12 (0.67)` 且 `chain_solve > noplan_chain_solve`。
   - **通过标准**：2 室 `≥ 10/12` 且 3 室链 `≥ 10/12`。

3. **`S63_continual_ABCA_transfer_retention`（零重置连续 `A → B → C → A` 三态迁移与保持）**：
   - (a) **2D `GridWorld` 运动/布局 `A → B → C → A`**（`4 × 1,000` 拍零 `reconnect`：`PillarsA/Id → PillarsA/Rot90 → BarB/Rev180 → PillarsA/Id`）：`graph.num_slots() == 3`（精确回召 `A` 槽无新建第 4 槽）且四段捕获均 `>= 15`（并报告同种子 `single_slot=true` 消融）（**`≥ 10/12`**）。*诚实注记：`ReafferenceField` 仍为单槽，因此记录并单独报告 `A2` 前 250 拍身体重绑定延迟。*
   - (b) **3 语境 DG 情景记忆 `A → B → C → A`**（连续写入 3 语境反转形状效用 + 无关干扰语境后 `learn=false` 零样本查回 `A/B/C`）：三语境符号全对率 `>= 0.90`（**`12/12`**），同种子记录 `episodic_no_dg=true` 对照。
   - (c) **3 阶因果流连续改线 `A → B → C → A`**（`4 × 2,000` 拍零重置：`XOR(0,1,a_bit) → AND3(2,3,a==2) → XOR3(a1,a3,a5) → XOR(0,1,a_bit)`）：4 段末权威均 `>= 0.70`、`retractions >= 3`、噪声 `<= 0.10`（**`≥ 11/12`**）。

4. **`S63_zero_tuning_unseen_envs`（同一默认 `use_2d_planner=true` 参数，零调参直跑 2 个全新尺寸/规则 2D 环境）**：
   - (a) **`18×11 DetourKeySwamp`**（`seed % 3` 覆盖 `Identity / Rotate90 / Reverse180`，中门沼泽 `effort=0.35` vs 上门干净绕路，20 局评后 12 局）：`solve >= 9/12`、`net_utility >= 6.0` 且高于同种子 `rand` 与 `noplan` 消融（**`≥ 10/12`**）。
   - (b) **`14×11 LWallCorridorBox`**（`Reverse180`，L 形中隔墙，`2,400` 拍，奖励台瞬移）：`caps >= 3` 且高于同种子贪心 L1 推箱基线与随机基线（**`≥ 10/12`**）。

5. **`S63_ro_ckpt_and_core_regression`（全 11 部件只读/无动作/检查点逐字节一致 + 核心零退化）**：
   - (a) `use_2d_planner=true` + 全 10 区同开：非法输入零变异、`prev_action=None` 全部 **9 个**动作计数（含 `tool_updates / unlock_updates`）严格为 `0`、`query_plan_2d()` 严格零变异、跨部分/完全缺测与 `reconnect_multimodal` 检查点逐字节一致（**`12/12`**）。
   - (b) `no_body 12/12 (0.0000)`、`cross >= 10/12`、`arcade_wb >= 0.45`（`use_2d_planner=false` 精确 `0.000000` 持平）+ `verify` 14 环境双模式检查点。

6. **两项下一代显式诊断墙探针（`ExpectedWall`）**：
   - **`S63_two_box_coupled_sokoban_wall_probe`**：双箱联动堵路（须先推开箱 A 再推箱 B 进目标台）→ 预期显著低于单箱（当前 `Planner2D` 仅做单箱 `tool_peak` 联合规划）。
   - **`S63_remote_hidden_key_unseen_door_wall_probe`**：不可见远端门（踩开关时视网膜内无远端像素消失）→ `unlock_val` 预期记负而非正（超出视觉像素消失归因边界）。

---

## 4. 停止条件、诚实声明与回退线

- 任何门 `FAIL` 均如实封板提交并打 tag **`stage6-3-v1`**（不改阈值、不挑种子）；至多允许 1 轮基于因果诊断的 `v2`（全新种子 `7140..=7151`）。
- *诚实命名*：`Planner2D` 为工程上的任务无关 2D 网格局部可达性/单箱联合 BFS 规划器，叠加稀疏外观效用与远端像素消失归因（不宣称为生物海马空间重放、多箱 PSPACE-complete 通用求解器或隐藏状态因果推理）；`ReafferenceField` 单槽重绑定延迟如实报告；内生节律仍报告 `UnavailableNoLocalCycle`；主观体验仍作开放问题。
- 完整回退线：`git reset --hard stage6-2-v2`（commit `45dfd05`）。
