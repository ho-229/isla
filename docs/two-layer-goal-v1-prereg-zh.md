# 极简两层目标-执行统一架构预注册：`two-layer-goal-v1`

- **日期**：2026-12-11
- **基线与回退线**：`world-planner-v1`（`c5fddb7`，未见种子 `10240..=10251`）及架构清理检查点 `7e52498`（已删除证伪的 `W2` 与全部死缓存、修复视觉奖励/拟议动作泄漏、抽出 `ContextChannel`/`PlanBeliefs`/`SubgoalState`/`ToolCausalityState`）
- **全新未见确诊种子**：**`10340..=10351`**（12 颗全新种子，与历史确诊集 `9140..=10251` 及开发集 `9900..=9999` 严格互斥；确诊前严禁运行）
- **主验收线**：`Mode::SpikingBinary`（1-bit 稀疏脉冲主线）；`Mode::SparseScalar` 仅作对照分报；内生节律继续报告 `UnavailableNoLocalCycle`
- **纪律承诺**：
  1. 严格保持零旁路发育边界与零 `HashSet`/零 `VecDeque`（`crates/isla-core/src/` 全仓零图搜索队列）；
  2. 不下调 `RG1..RG10` 任何门槛，不改写 `RG5` 任何安全墙；
  3. 仅作为“极简两层（WHAT/HOW）统一”落地与下一阶段生态双向符号接口的干净底座，跑完一次性确诊即封存，不反复调小参。

---

## 1. 精确架构改动清单（`L1`–`L3`）

### L1：严格切分 WHAT（上层目标提议）与 HOW（下层统一执行）
- 在 `crates/isla-core/src/relation/plan.rs` 定义统一上层目标提议枚举 `GoalProposal`：
  - `ExecuteAction { action, weight, authority }`（已就位执行目标动作）；
  - `BufferAction { entity_idx, avoid_action, weight, authority }`（满足 `min_gap` 的非误触缓冲步）；
  - `ReachPose { entity_idx, desired_action, weight, authority }`（以 `entity_idx` 的学得关系位姿 `push_pose[desired_action]` 为目标，且避免从非 `desired_action` 方向误触）。
- 将 `indirect.rs` 中的 `query_tool_push_scores`、`query_tool_probe_scores` 重构为纯上层目标提议函数 `propose_tool_push_goal` 与 `propose_tool_probe_goal`（均返回 `Option<GoalProposal>`）：**彻底从 `indirect.rs` 删除 `navigate_to_push_pose` 以及所有动作打分、`act_effort`、`wm_inhibit` 计算**，使全系统所有动作打分与底层避障导航严格收敛于 `plan.rs` 单一入口（`PlanBeliefs` 接触/避害执行 + `execute_goal_proposal` 位姿执行）。

### L2：`plan.rs` 统一感知固体障碍的固定束宽 `H_act` 位姿执行器（零队列、零哈希表）
- `plan.rs::execute_goal_proposal` 在执行 `GoalProposal::ReachPose` 时，复用与 `RG6a` 相同的最近固体障碍筛选（按 `predict_v(&ew.rel)` 选取至多 3 个最近固体实体 `solids[wi] >= 0.25 && wi != entity_idx`）；
- 对每个合法首步 `a1 in 0..na`（跳过 `p_blk1[a1] >= 0.45` 或误触 `hits_wrong_contact`），在 `config.use_tool_rollout == true` 下沿 `step = 2..=6` 进行**固定束宽 `K = 2`、无去重哈希表、无 BFS 队列**的联合 `H_act` 前向滚动（最多 `4 × 2 × 5 = 40` 次单步转移）：
  - 每步联合推进目标关系 `rn = imagine_orbit_step_rel(slot, &node.r_tgt, an)` 与各近邻固体墙关系 `wn = imagine_step_rel(slot, &node.walls[i], an)`；
  - 凡任一近邻固体墙在当前节点 `node.walls[i]` 上对动作 `an` 构成阻挡（`event_score(w) >= 0.22 && solids_w * predict_block(w, an) >= 0.35`），或构成对目标实体的误触（`hits_wrong_contact`），或停滞/回退到前驱或起点，即剪枝；
  - 命中 `is_push_ready_pose(&rn, desired_action)` 时记录最短步数胜出首步 `a1`；否则按 `pose_potential(&rn) + 0.10 * (an == node.last_a)` 保留本步去重（仅在束内 2 项比较）后的 Top-2 延续状态继续前推。

### L3：纯关系“目标施力位已被固体墙占据”一致性检查
- 在 `indirect.rs` 的 `propose_tool_push_goal` 与 `propose_tool_probe_goal` 挑选目标方向 `ap` 时，除原有“前方障碍检查 `pair_blocked(A, W, ap)`”外，增加纯匿名关系检查：若存在固体实体 `W` 使已观测的成对关系 `pair_rel(W, A)` 满足 `is_push_ready_pose(slot, pair_rel(W, A), ap)`（即实体 `W` 当前正占据主体执行 `ap` 所需的施力位姿，零 2D 坐标、零硬编码反方向表），则跳过该不可站立方向 `ap`。

---

## 2. 竞争假说与诚实裁决口径（`10340..=10351` 一次性跑 `relgraph` + `audit`）

- **`H_L1`（极简两层统一净收益）**：
  - 架构：`indirect.rs` 彻底清除底层动作打分与 `navigate_to_push_pose`，全仓 `isla-core` 保持零 `HashSet`/`VecDeque`，`plan.rs` 成为唯一底层动作执行器；
  - 零回归：`RG1/RG2/RG3/RG5(6/6)/RG6` 保持 PASS，`RG4a`/`RG9`/`A5` 不退化；
  - 行为改善：主线 `SpikingBinary` 零 BFS 2D 具身推箱 `RG10b`（`A2 full`）相对 `world-planner-v1` 的 `3.08` 明显回升并重新拉开对 `no_bfs` 的因果优势；`A3` 从被 `W2` 拉崩的 `0.50` 恢复至不低于无 `W2` 水平（同时诚实预期：在无上层 2 步抽象推箱规划的前提下，`A3` 仍不会自动满通）。
- **`H_L0`（统一执行器收益有限或引入干扰）**：
  - 若 `RG10b` 仍与 `no_bfs` 无差异、或任一核心门发生明显退化，如实封存记录，不调门槛、不恢复过程式 BFS。
