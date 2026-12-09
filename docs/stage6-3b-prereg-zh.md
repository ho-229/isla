# Stage 6.3b 预注册（冻结稿）：多槽身体映射召回、去混淆使能器归因与三上下文 DG 保持

- **仓库**：`/run/media/ho229/Document/Projects/rust/isla`（唯一主树，单 `pub struct Agent`）
- **基线标签**：`stage6-3-v2`（`b992ab7`）
- **状态**：**FROZEN BEFORE CODE EDIT**（在修改任何 Rust 代码前提交冻结）
- **主验收线**：`Mode::SpikingBinary`（1-bit 稀疏脉冲 `{0, 1}`）；`Mode::SparseScalar` 仅作对照，单独报告且不得替代主线。
- **历史不改判声明**：`stage6-3-v1`（`f18ad0a`）与 `stage6-3-v2`（`b992ab7`）的失败门（`S63_blind_2d_key_door_subgoal`、`S63_continual_ABCA_transfer`）及所有历史结果文件保持原样、`0 bytes diff`，绝不回改。

---

## 1. 因果诊断与机制设计（针对 Stage 6.3 `v2` 暴露的三处明确缺口）

在设计种子（`9300..=9307`）与已查看的 `v2` 奇数失败种子（`7141/7143/7145/7149`）上完成逐拍因果追踪后，Stage 6.3 `v2` 两个失败门的根因完全明确：

1. **连续 `A -> B -> C -> A` 中 `A2` 前 250 拍召回延迟（`a2_early_250 ≈ 0.6–0.8`）**：
   - `SparseGraph` 虽正确保持 `3` 槽（`A/B/C`），但在 `C -> A` 切换后仍处于 `Confirmed(2)`（180° 反向动作表），将智能体顶死在右墙导致 `self_moved == false`、`feed_action == false`，使 `SparseGraph` 饿死约 `280` 拍才完成 `3 × 24 = 72` 步切换；同时 `ReafferenceField` 只有单槽 `self_local`，无法保留旧身体映射。
   - **竞争解释**：(H1) 仅靠单槽快速重学即可消除延迟（反事实预测：新映射 `B` 与熟悉旧映射 `A2` 前 250 拍速度相同）；(H2) 多槽归档与合法切换后召回 + 上下层冲突时临时交还已验证局部身体控制（`AGENTS.md` 控制权交还原则）能使 `A2` 显著快于无多槽基线与全新映射 `B`，且同时让 `SparseGraph` 在持续移动中快速合法切换回槽 `0`。
   - **机制（显式 opt-in：`CoreConfig::use_body_slots: bool`，默认 `false`）**：
     - `agency.rs`：新增 `body_slots: Vec<SparseMap>`（上限 `6`）与并行 `slot_gates: Vec<AuthorityGate>`（最小样本 `2`）、`cur_err_ema: f32`、`slots_armed: bool`。仅当 `local_gate.authority() >= 0.80 && cur_err_ema < 0.06 && any_pos_vis` 且当前映射在所有非 `STAY` 动作上呈无冲突双射（无两动作折叠至同方向，`uniq >= na.min(4)`）时，才归档/原地更新槽位。当单一意外移动 `surp_cnt == 1` 触发 `cur_err_ema >= 0.35` 时，对全部已归档槽执行一次 `reset_for_transfer()` 并仅用切换后的合法 `surp_cnt == 1` 观测驱动 `slot_gates`；仅当某已归档槽达到 `authority >= 0.35 && expected_err < 0.20` 且签名不同于当前 `self_local` 时才召回并重锚 `belief`。无执行动作（`prev_action == None`）或 `no_body` 时零更新、零建槽。
     - `lib.rs`：仅当 `use_body_slots == true` 且 `agency.local_gate.authority() >= 0.65 && agency.vis_conf() >= 0.45` 且 `SparseGraph` 当前读出槽在 `>= 2` 个动作上与 `agency.cardinal_dir(a)` 反向冲突（点积 `< -0.25`）时，动作执行临时交还局部 `agency` 方向，同时继续向 `SparseGraph` 合法输入每步真实移动以完成其慢上下文切换。`use_body_slots == false` 时行为与 Stage 6.3 逐位一致。

2. **`chain3` 死锁与 `2room` 多诱饵干扰（`planner2d.rs`）**：
   - **三个独立根因**：
     (a) **锁死后混淆负信用**：先踩诱饵 `d1` 锁死 `door1` 后再踩真钥匙 `k1`（`dist_off == 0`），旧逻辑把 `-0.85` 同时写入 `d1` 与 `k1`。修复：增加本回合瞬态标记 `prior_enabler_fail: bool`（`clear_continuity()` 重置，成功开门 `dist_off >= 1` 时清零）与持久近因指针 `last_failed_patch: Option<[u8; PATCH_DIM]>`；若本回合已有先前失败（`prior_enabler_fail == true`），暂缓写入混淆负信用，并对最近失败斑块施加 `-0.35` 排序惩罚以保证角色反转时优先切换至替代斑块。
     (b) **开门后残留幽灵障碍 `bump_cd`**：智能体先撞门 `x=12` 写入 `bump_cd = 90`，开锁后门格已变 `0`（`frame[i] == 0`），`bump_cd` 却未清零导致 90 拍内仍把空门当实墙。修复：每步对 `frame[i] == 0` 的格子立即清零 `bump_cd[i]`（与 `VisualFrontend::blocked_cells` 语义一致）。
     (c) **已知诱饵绕行与无工具模式 BFS 连续性**：`nav_solid` 将已验证失败使能器（`unlock_val < -0.35`，由 512 维 DG 分离、不受 64 单元 `val_net` 子集串扰）标记为路径避障（目标格本身仍可进入以支持反转）；在 `Mode 2a`（存在不可达目标或存在正使能器 `score > 0.75`）与 `Mode 2b`（Mode 3 未找到 1×1 推动候选且无外部运动体时）保持成本感知 `bfs_first` 连续规划，避免跌回忽略 `unlock_val` 的浅层波场误踩诱饵。

3. **三上下文 DG `A -> B -> C -> A` 测试脚手架缺陷**：
   - Stage 6.3 `run_dg_abca` 在 6 组写入中缺少静态孤立参考像素且每次重连后静止一拍并固定执行相同首动作 `0`，导致 `world_local` 合法习得“孤立静止点必上移”进而令后 5 组 `seed_cand` 失效（仅第 1 组写入）。在 `stage63b.rs` 中改用含 1 格固定角标像素的常规房间热身与轮换重锚试探步（`[a0, a1, 1, 1, 1]`），并在 `learn = false` 下严格检验 3 上下文 `A/B/C` 经过正交 `T4` 干扰后的零样本召回与 `episodic_no_dg = true` 对照。

---

## 2. 边界、LOC 上限与不可触碰约束

- **全新未见验证种子**：**`7240..=7251`**（12 个种子；严禁复用已查看的 `2140..=7151` 或设计种子 `9300..=9307`）。
- **允许修改的 `isla-core` 文件与 LOC 上限**：
  - `crates/isla-core/src/agency.rs`：`≤ 595` LOC
  - `crates/isla-core/src/planner2d.rs`：`≤ 190` LOC
  - `crates/isla-core/src/lib.rs`：`≤ 810` LOC
  - `isla-core` 总计：`≤ 5,250` LOC；全局严格仅 `1` 个 `pub struct Agent`。
- **绝对 `0 bytes diff`**：`graph.rs`、`events.rs`、`percept.rs`、`stream.rs`、`vision.rs`、`zone.rs`、`recruit.rs` 以及全部历史基准 `stage36.rs..stage63.rs` 和历史结果文档。
- **工程边界声明**：`body_slots` 归档与 `Planner2D` 局域 `bfs_first` 均属于工程先验/算法模块，不宣称生物等价性；内生节律仍报告 `UnavailableNoLocalCycle`；主观体验为开放问题。

---

## 3. 冻结验收门（全部门在 `7240..=7251` 独立评测，禁止事后改阈值或删种子）

1. **`S63b_multislot_body_ABCA`**（`GridWorld` 零重置 `A -> B -> C -> A`，`use_body_slots=true` vs `use_body_slots=false` & `single_slot=true` 对照 + `no_body` 防误认）：
   - 单种子通过条件：`graph_slots == 3 && body_slots == 3 && A1,B,C,A2 均 >= 15 && a2_early_250 >= 8 && a2_early_250 >= nobodyslots_a2_early_250 + 5`；要求 **`≥ 10/12`** 种子通过。
   - 群体均值门：`mean(a2_early_250) >= 10.0`、`mean(a2_early_250) >= mean(nobodyslots_a2_early_250) + 8.0`、且 `mean(a2_early_250) >= mean(b_early_250) + 4.0`（区分真实旧映射召回 vs 泛化快学）。
   - `no_body`（`use_body_slots=true`）：**`12/12`** 种子满足 `max_auth == 0.0000 && max_body_slots == 0`。

2. **`S63b_unconfounded_key_door_and_chain3`**（单次选键 `2room-3key` + 角色反转、单次选键 `chain3 (18×9)`，及既有 2D 工具/湿地/L墙无回退检查）：
   - `2room-3key`（1 真键 + 2 诱饵，含反转）：单种子 `s1 >= 10/12 && clean1 >= 10/12 && rev_s2 >= 9/12 && s1 >= noplan_s1 + 4`，要求 **`≥ 10/12`** 种子通过。
   - `chain3`（三房两锁单次选键）：单种子 `chain3 >= 9/12 && chain3 > noplan_chain3`，要求 **`≥ 9/12`** 种子通过，且 `mean(chain3) >= 9.0/12 && mean(chain3) >= mean(noplan_chain3) + 5.0`。
   - 既有 2D 能力无回退：
     - `tool16x10`（无拐杖盲推箱）：**`≥ 9/12`** 种子满足 `caps >= 15 && caps > noplan_caps && haz <= 6 && wall_mx == 0.0 && null_mx == 0.0`；
     - `swamp18x11`（成本感知避湿地）：**`≥ 10/12`** 种子满足 `sol >= 10/12 && net > nocost_net + 3.0`；
     - `lwall14x11`（180° 反转绕 L 墙）：**`≥ 9/12`** 种子满足 `caps >= 10 && caps > greedy_l1_caps`。

3. **`S63b_3ctx_dg_abca_retention`**（三上下文 DG 情节记忆 `A -> B -> C -> A` 抗 `T4` 干扰 + 3 路因果流 `A -> B -> C -> A`）：
   - `dg3`（`learn = false` 零样本召回）：**`12/12`** 种子满足 `dg_acc >= 0.90 && dg_rejected_dist >= 4 && dg_acc >= nodg_acc + 0.30`。
   - `stream3`（零重置 3 路因果流）：**`≥ 11/12`** 种子满足 4 阶段终值均 `>= 0.85 && retractions >= 3 && noise_mx <= 0.10`。

4. **`S63b_ro_ckpt_and_core_regression`**（只读、无动作、逐字节检查点、核心防退化与吞吐基线）：
   - 全 11 组件 + `use_body_slots=true` + `use_2d_planner=true` 只读/无动作/逐字节检查点：**`12/12`**。
   - `no_body` 零误认：**`12/12`（`0.0000`）**（累计连续 `372/372`）。
   - `cross`（4 通道跨通道因果）：**`≥ 10/12`**。
   - Pong `arcade_wb`（`use_body_slots=false, use_2d_planner=false`）：均值 `>= 0.45`，与基线差异严格 **`0.000000`**。
   - 单核吞吐（`planner2d_16x10_tool`）如实记录，作为 Stage 6.4 事件驱动加速的精确对比基线。

---

## 4. 阴性结果、停止条件与回退线

- 若主线 `SpikingBinary` 任一门失败：如实保留 `FAIL` 门与原始 JSON；禁止放宽阈值、挑种子或改写历史结论；最多允许 1 轮 `stage6-3b-v2`（须重新冻结新预注册并使用全新未见种子 `7340..=7351`）。
- 若 `use_body_slots=true` 在 `no_body` 产生任何 `> 0.0` 误认或导致 Pong 偏离 `0.000000` 均价一致性：立即回退该改动并停止。
