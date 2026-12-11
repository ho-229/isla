# 块 2：统一世界模型多步实体-障碍推演与删除过程式 BFS 预注册：`world-planner-v1`

- **日期**：2026-12-11
- **基线与回退线**：`epistemic-probe-v1`（`fd1c05a`）与 `body-constancy-v1`（`174fee3`）
- **全新未见确诊种子**：**`10240..=10251`**（12 颗全新种子，与历史确诊集 `9140..=10151` 及开发集 `9900..=9999` 严格互斥；确诊前严禁运行）
- **主验收线**：`Mode::SpikingBinary`（1-bit 稀疏脉冲主线）；`Mode::SparseScalar` 仅作参考对照分报；内生节律继续报告 `UnavailableNoLocalCycle`
- **纪律承诺**：
  1. 严格保持零旁路发育边界（`C1.1/C1.2`、`E2/E3` 原样保留，不恢复任何零权限旁路）；
  2. 彻底清除 `isla-core` 内的过程式 `VecDeque + HashSet` 96 态绕箱 BFS（响应 Codex P1-3）；
  3. 不下调 `RG1..RG10` 任何既有门槛；代码实现与本预注册逐条严格一致；在 `10240..=10251` 上一次性运行 `relgraph` 与 `audit`，原样封存 JSON 与 SHA-256。

---

## 1. 精确架构改动清单

### W0：回退 `body-constancy-v1` 已实证的两处副作用（保留三项净收益）
1. **`crates/isla-embodied/src/frontend.rs`**：回退 `B1.1`（移除 `self_shift` 中阻塞 `2×1` 推箱像素位移的 `intact_other` 拦截），**保留 `B1.2`**（静止从未移动碎片的 Gestalt 自愈）。
2. **`crates/isla-core/src/relation/indirect.rs`**：回退 `B2.1`（`update_subgoal_on_utility` 恢复返回 `(hce, u_cl > 0.0)`，避免钥匙-门首次开门污染 `epi_plain`），**保留 `B2.2`**（`wm_evt` 下存在直接正效用时不强行探测墙体）与 **`B3`**（`plan.rs` Depth-2 步 1 踩毒截断）。

### W1：彻底删除 `HashSet + VecDeque` 96 态过程式 BFS，改为 4 分支 × 6 步纯 `H_act` 前向滚动（`crates/isla-core/src/relation/indirect.rs`）
- 移除 `use std::collections::{HashSet, VecDeque};`（使整个 `isla-core` crate 实现**零图搜索队列**）；
- 将 `navigate_to_push_pose` 改写为**固定预算、无去重表、无 BFS 队列**的纯 `H_act` 海马式前向滚动（`config.use_orbit_bfs == true` 启用最多 6 步多步滚动，`false` 退化为严格 1 步贪心，保持与 `A2` 消融开关的向后兼容）：
  - 对每个合法首步动作 `a1 in 0..na`（跳过 `p_blk1[a1] >= 0.45` 或 `hits_tool_wrong(ea_rel, a1)`）：
    - 计算 `r1 = imagine_orbit_step_rel(slot, ea_rel, a1)`；若 `r1 == ea_rel`（远端粗桶）则回落直接梯度 `0.65 * adv1`；若 `is_push_ready_pose(&r1, a_push)` 则直接命中深度 1；
    - 否则从 `(rc = r1, r_prev = ea_rel, last_a = a1)` 沿 `step = 2..=6` 线性滚动（最多 5 步，4 分支总预算 `<= 24` 次 `H_act` 推演）：
      - 每步仅检查 `an in 0..na` 中非 `hits_tool_wrong(&rc, an)`、非停滞（`rn != rc`）、非折返（`rn != r_prev && rn != ea_rel`）的候选；
      - 若任一 `rn` 命中 `is_push_ready_pose(&rn, a_push)`，记录最短命中路径并终止该分支；
      - 否则按 `pose_potential(&rn) + 0.15 * if an == last_a { 1.0 } else { 0.0 }` 选择单条最优延续前推一步，并记录沿途折扣势能增益 `disc * (pose_potential(&rn) - pot0)`（`disc *= 0.90`）。

### W2：匿名实体对上的 Depth-2/3 `H_act` 实体-障碍绕行推演（攻克 `A3` 内部挡箱墙，`crates/isla-core/src/relation/indirect.rs`）
- 在 `query_tool_push_scores` 为候选 `(tool A, target B)` 选择推动方向 `a_push` 时：
  1. 先计算每个动作 `ap in 0..na` 的 1 步阻挡状态 `blk1[ap] = pair_blocked(init_aw, ap)` 与 1 步进度 `prog1[ap]`（与原逻辑完全一致，仅不提前丢弃被墙挡住的 `prog1[ap]`，用于识别“某条有正收益的推动方向被固体墙阻挡”）；
  2. 当 `self.config.use_orbit_bfs == true`（多步工具世界模型推演启用）且存在至少一个 `blk1[ap_b] && prog1[ap_b] > 0.08`（目标推动方向正被固体障碍阻挡）时，对每个**未阻挡**且非大幅倒退（`prog1[ap1] >= -0.25`）的首步推动 `ap1` 运行与 `RG6a` 同构的 Depth-2/3 `H_act` 成对推演（零 2D 坐标、零队列）：
     - 推演推动 `A` 一步后的关系：`r_ab1 = imagine_step_rel(slot, r_ab_c, ap1)`，以及对所有近邻固体墙 `w` 同步推演 `aw1[w] = imagine_step_rel(slot, r_aw[w], ap1)`；
     - **Depth-2**（`ap1 -> ap2`）：遍历 `ap2 in 0..na`，若 `ap2` 在 `aw1` 下**不再被任何固体墙阻挡**、不回退到 `r_ab_c`、且 `blk1[ap2] && prog1[ap2] > 0.08 && prog2 > 0.05`（侧推 `ap1` 成功解开了被挡方向 `ap2`！），则赋予解锁收益 `unlock2 = 0.40 + 0.50 * prog1[ap2] + 0.60 * prog2`；
     - **Depth-3**（`ap1 -> ap1 -> ap3`，绕过两格宽障碍）：若 `ap1` 在 `aw1` 下仍未受阻且不回退，再推演一步 `r_ab2` / `aw2`，若 `ap3` 在 `aw2` 下不再被阻挡且 `blk1[ap3] && prog1[ap3] > 0.08 && prog3 > 0.05`，赋予 `unlock3 = 0.85 * (0.35 + 0.45 * prog1[ap3] + 0.55 * prog3)`；
     - 用 `eff_prog = prog1[ap1].max(best_unlock)` 纳入 `push_cands` 排序，从而在箱子紧贴内部墙 `(3,2)/(3,4)` 时自主侧推绕过墙体再推入目标。

---

## 2. 竞争假说与诚实裁决口径（`10240..=10251` 一次性跑 `relgraph` + `audit`）

- **`H_W1`（无 BFS 纯前向滚动等价或更优 + 内部墙突破）**：
  - 彻底删除 `HashSet + VecDeque` 96 态 BFS 后，`RG10a` 与 `RG10b` 在 `W0+W1` 下恢复至不低于 `epistemic-probe-v1`（`10a ~ 6..8/12`, `10b` 脱离 `body-constancy-v1` 的 `1.92` 副作用回升）；
  - `A3`（内部挡箱墙 `(3,2)/(3,4)` + 随机 ID + 观测打乱）在 `W2` 上线后，清关均值相对 `epistemic-probe-v1`（主线 `1.92`、对照 `1.17`）显著跃升（例如主线 `>= 8.0` 且大幅高于消融 `~0.6`），且 `RG5` 6/6、`RG6`、`RG7b 12/12`、`rigid 12/12` 零退化；
  - `A2` 的 `no_bfs`（实为关闭多步滚动 `use_orbit_bfs=false`）对比 `full` 继续给出清晰的多步滚动纯因果增益。
- **`H_W0`（纯前向滚动不足以替代 BFS 或粗桶下成对推演失效）**：
  - 若删除 `VecDeque+HashSet` BFS 后 `RG10a/b` 显著塌缩，或 `A3` 在 16-bit 粗关系编码下仍无法绕过内部墙（`< 4.0` 清关），诚实记录该结构限制，不调门槛、不恢复旁路。
