# 方向 2 第六轮预注册：纯 `RelGraph` 原生实体间间接因果——内生工作记忆子目标与条件可控工具因果（`relgraph-v6`）

- **日期**：2026-12-11
- **状态**：**冻结预注册（Frozen Preregistration）**——在任何 `relgraph-v6` 代码改动前冻结提交；全新未见确诊种子 **`9640..=9651`**（12 种子）在开发与设计调试期间严禁运行或查看。
- **上轮基线**：`pure-relgraph-v1`（标签 `pure-relgraph-v1`，提交 `ceddefa`；工作区已完成纯 `RelGraph` 单轨收口，移除旧 2D `ContactToolTracker` + `Planner2D` 双轨并永久归档于 `archive/unification-v1-dual`）；最近封存基准 `relgraph-v5`（提交 `d676685`，主线 `5/8 PASS`：`RG1/2/3/5/6` 全部过线、`RG4b 12/12` 过线、`RG7b` 过线）。
- **设计调试种子**：仅限旧设计种子 **`9920..=9925`** 与单测 **`9910`**（与历史确诊种子 `9540..=9551` 及本轮全新确诊种子 `9640..=9651` 严格不相交）。
- **主验收线**：`Mode::SpikingBinary`（1-bit 稀疏脉冲事件驱动主线）；`Mode::SparseScalar` 仅作对照分报，不计为主线通过。
- **执行环境与治理边界**：100% 纯本地 CPU（零 GPU、零反向传播、零外部 ML 依赖、仅 `serde` / `serde_json`）；纯领域无关核心 `crates/isla-core/src/relation/` 保持**零像素/零分辨率/零 2D 网格/零绝对坐标/零物体标签/零碰撞方程/零 `terminal` 信号**；所有新增机制均可通过 `RelConfig` 显式消融开关对照检验（`use_subgoal: bool`、`use_indirect_tool: bool`，默认 `true`）；内生节律报告 `UnavailableNoLocalCycle`，主观体验保持开放；文中涉及的认知/神经科学概念（Rescorla-Wagner 误差阻断、工作记忆事件门控、工具性子目标回传）仅作功能启发与机制参照，不宣称生物等价。

---

## 1. 因果链与架构缺口解剖

当前 `pure-relgraph-v1` 的 `RelGraph` 仅接收以 `self` 为中心的单跳星形观测 `{ (id_i, content_i, rel(self, i)) }`，且只在 `utility != 0.0` 时向内容记忆写效价，导致两类经典的实体间间接因果在机制上不可解（不仅是未测）：

1. **缺口 I1（零即时效用前置条件 / 钥匙→门子目标链）**：
   - 接触前置实体 `A`（如钥匙/开关）时即时 `utility == 0.0`（`A` 消失或改变外观），随后目标实体 `B`（如原先 `solid_mem` 阻挡或零效用的门）才在接触时释放正效用 `utility > 0.0`；
   - 当前路径缺口：`wm_ctx` 仅接收外部显式 `ctx` 通道，不会内生锁存自身刚刚交互的零效用实体内容；`epi_plain` 无法区分“未持有 `A` 时的 `B`”与“已交互 `A` 后的 `B`”；也没有把终局效用沿 Rescorla-Wagner 未解释正惊讶回传给零效用前置实体 `A` 的机制。
2. **缺口 I2（实体间空间工具因果 `self -> A -> B` / 推箱子）**：
   - 当 `self` 推动可移动物体 `A` 去接触目标 `B` 时，`rel(self, A)` 在推动瞬间保持不变，真正发生动作条件化变化的是**实体对之间的相对关系 `rel(A, B)`**，且 `utility > 0.0` 发生在 `A` 与 `B` 接触而非 `self` 与 `B` 接触；
   - 当前路径缺口：图输入缺少实体间有向关系 `PairRelObs { src_id, dst_id, rel }`；缺少区分“条件可控工具 `A`”与“静止硬墙 / 刚体连体 / 自主运动干扰体”的可撤回信任门；也缺少纯关系空间内“先想象并导航到推击位姿 `push_pose[a]`，再沿 `a` 推 `A` 向 `B`”的只读规划路径。

---

## 2. 本轮两项领域无关核心机制（零 2D 硬编码，零 `Planner2D`）

### 机制 M1：内生事件工作记忆 + Rescorla-Wagner 子目标回传（`use_subgoal`）

- **单次写入主张与状态归属**（全部属图状态，受 `save_bytes` / `load_bytes` / `clear_continuity` / `query` 只读管理）：
  1. **内生事件工作记忆 `wm_evt: ContextMemoryZone`**（`dim = content_dim`，事件门控）：当且仅当存在实际执行动作 `prev_action = Some(a)`、当前 `utility == 0.0`、非符号模式（`!has_signed_mode()`）且出现非混沌实体的接触消失或接触内容跳变时，将交互实体内容 `c_A` 锁存进 `wm_evt`（并重置内生事件保持计时 `wm_evt_ttl`；在 `clear_continuity()`、超时无后续解锁、或消耗了依赖它的正效用事件后清空）。
  2. **事件条件化情景记忆 `epi_evt: EpisodicMemory`（键 `wm_evt || content_B`）与阻挡覆写 `solid_evt: EpisodicMemory`**：
     - **竞争解释**：`M_evt`（条件于 `wm_evt` 预测 `B` 的效用/通畅性） vs **`M_plain`（不依赖 `wm_evt` 的 `epi_plain(B)`）**，由 2 阶发育门 `evt_ctx_gate: AuthorityGate` 竞争。两者预测相同（`|err_plain - err_evt| <= 0.05`）时**零增益**；高置信错判触发 `high_conf_error` 与撤回。
     - **冷启动可探查性**：当 `wm_evt` 处于新锁存状态且 `(wm_evt, B)` 尚未检验过时，允许对原先静态阻挡体 `B` 进行一次受限试探；若试探仍被阻挡，立即写入 `solid_evt(wm_evt || B) = +1.0` 并对 `subgoal_mem(wm_evt)` 写入负反馈，停止重复无效碰撞。
  3. **工具性子目标记忆 `subgoal_mem: EpisodicMemory`（键 `content_A`）与发育门 `subgoal_gate: AuthorityGate`**：
     - **Rescorla-Wagner 误差阻断**：仅当 `wm_evt` 活跃且后续出现 `utility > 0.0` 时，按**未被 `epi_plain` 解释的净正惊讶** `delta = (u_cl - plain_pre.max(0.0)).max(0.0)` 更新 `subgoal_mem(c_A)`；若目标 `B` 本身无须前置即稳定给正效用（如 `SandboxWorld` 食物），`delta -> 0`，**不产生虚假子目标**。
     - **反证与撤回**：若 `wm_evt = c_A` 期间 `subgoal_mem(c_A)` 已预测可解锁，但随后撞上预期目标仍被阻挡（如**钥匙互换**）或超时过期无解锁，则向 `subgoal_mem(c_A)` 写入负值并在 `subgoal_gate` 记录损失与高置信错判，触发撤回并转向新钥匙 `A'`。
  4. **只读规划集成（`query_plan`）**：
     - `wm_evt` 活跃时：按 `evt_ctx_gate` 信任度将 `epi_evt(wm_evt || c_B)` 融入 `B` 的效价，并在解锁置信度高时解除 `solid_mem(B)` 阻挡惩罚，直接走向已解锁目标；
     - `wm_evt` 为空时：仅在不存在更优直接正效用目标时，将经 `subgoal_gate` 发育调节的 `subgoal_mem(c_A)` 作为工具性正价值引导 `self` 前往前置实体 `A`。

### 机制 M2：实体间有向关系 `PairRelObs` + 条件可控工具与关系位姿规划（`use_indirect_tool`）

- **纯关系输入扩展（零 2D 坐标）**：
  - 新增 `PairRelObs { src_id: u32, dst_id: u32, rel: Vec<u8> }`，复用与 `EntityObs::rel` **完全相同的 `rel_dim` 编码空间**（`VisualFrontend` 对任意两追踪实体直接调用同一 `encode_rel_log_scale` 编码，天然分辨率无关）；
  - 新增 `RelGraph::step_relational(...)` 与 `RelGraph::query_plan_relational(...)`，原有 `step` / `step_with_proprio` / `query_plan` 保持完全兼容（传入 `pairs = None`）。
- **单次写入主张、竞争基线与三重证伪**：
  1. **条件可控工具记忆 `tool_mem: EpisodicMemory`（键 `content_A`）与 `tool_gate: AuthorityGate`**：
     - **推动事件判据**：在 `prev_action = Some(a)` 且 `self` 真实发生位移（`!self_stalled`）的时步，若存在实体 `A` 满足：① `rel(self, A)` 保持接触且不变；② `A` 对至少一个静止参照实体 `L` 的关系 `pair_rel(A, L)` 发生变化，且该变化误差 **`err_tool` 严格低于静止空假设 `M_null`（`pair_rel` 不变）** 并与 `MotorSlot::predict_rel(pair_rel(A, L), a)` 同向一致；
     - **三重反证与防误认**：
       - **静止硬墙反证**：撞墙时 `self_stalled == true` 且 `pair_rel(W, L)` 不变，`M_null` 胜出，墙写入 `solid_mem = +1.0` 且 `tool_mem <= 0`；
       - **钉死 / 失效反证（机制切换）**：若 `self` 处于已学 `push_pose[a]` 并执行 `a`，前方无其他 `solid_mem` 实体阻挡 `A`，但 `self` 停滞且 `pair_rel(A, L)` 不变，则判定工具预测失败，`tool_gate` 记损失/高置信错判并**撤回**，`tool_mem(A)` 回落；
       - **刚体连体 / 自主运动反证**：若实体 `A` 在非推击方向（如 `self` 远离或侧移、多于 1 个不匹配动作）下持续随 `self` 刚性移动，或在 `self` 未接触 / 无动作时自主改变 `pair_rel(A, L)`，则标记不可分离/自主运动，压低 `tool_mem(A)` 并拒绝授予工具权限。
  2. **动作推击位姿原型 `push_pose[a]`（属于 `MotorSlot`，随槽位切换自动独立！）**：
     - 每当动作 `a` 真实推动某工具 `A` 时，直接记录推前接触关系 `rel(self, A)` 到 `slot.push_pose[a]`（无需任何 2D 几何或 `-dx, -dy` 公式）。
  3. **实体间间接效用归因 `indirect_val_mem: EpisodicMemory`（键 `content_A || content_B`）与 `tool_goal_gate: AuthorityGate`**：
     - 当 `utility != 0.0` 且不存在 `self` 直接接触消失实体（或消失/触发实体 `B` 与工具 `A` 的 `pair_rel(A, B)` 接触度显著高于 `rel(self, B)`）时，将效用归因给 `(content_A || content_B)`，与直接效价基线 `epi_plain(content_B)` 在 `tool_goal_gate` 上竞争；同时复用 `pair_rel(A, B)` 补充学习 `vanish_rel` 与 `V(rel)`（使 `Box -> Goal` 在没有任何 `self` 直接吃豆经验的世界里也能从零学会接触与趋近！）。
  4. **纯关系空间只读规划（`query_plan_relational`，零 2D BFS）**：
     - 对满足 `tool_mem(A) > 0` 与 `indirect_val_mem(A || B) > 0`（或无已知正奖励时受限探索已知可推工具与未知静态实体配对）的 `(A, B)`：
       1. 直接复用 `MotorSlot` 评估 `pair_rel(A, B)`（并检查 `pair_rel(A, Wall)` 避免把 `A` 推死进墙角），选出最优推击动作 `a_push`；
       2. 若当前 `rel(self, A)` 已匹配 `slot.push_pose[a_push]`，**直接输出 `a_push` 推动 `A`**；
       3. 否则将 `A` 视为不可误推的临时阻挡体，用 `H_act`（深度 1..3 关系想象）选择令 `rel(self, A)` 最快逼近 `push_pose[a_push]` 且不误撞 `A` 或墙的绕行导航动作（自然实现“先绕到箱子背面再推”）。

---

## 3. 竞争假说与可证伪区分观测

- **`H1`（主假说——纯 `RelGraph` 原生支持两类间接因果）**：落地 M1 + M2 后，在全新未见确诊种子 `9640..=9651` 上主线 `SpikingBinary` 通过新增 `RG9`（纯核心 + 2D 像素钥匙-门含诱饵与钥匙互换撤回）与 `RG10`（纯核心 + 2D 像素推箱子含钉死撤回与刚体连体拒绝），且均大幅超越 `no_subgoal` / `no_tool` 消融对照，同时 `RG1/2/3/5/6` 全部保持 PASS、`RG4b` 保持 `>= 0.45`、`RG7b` 保持 PASS、全部 `RG5` 安全红线在启用 `PairRelObs` / M1 / M2 时 `12/12` 过线。
- **`H2`（竞争假说——纯核心关系推理成立，但 2D 像素接触分离或箱子推角死锁主导具身失败）**：
  - 区分观测：若 `RG9a` 与 `RG10a`（纯核心抽象关系世界）均稳定过线，但 `RG9b` 或 `RG10b`（2D 匿名像素环境）未过线，则明确表明核心因果图机制已成立，剩余瓶颈在 2D 视觉前端贴合分割或死角不可逆局面的长视野搜索。
- **`H3`（竞争假说——关系空间深度 2..3 绕箱想象在背面长路径下存在局部震荡）**：
  - 区分观测：若 `RG10a` 中 `tool_gate` 成熟且钉死/刚体证伪均过线，但背面绕箱成功推入率偏低且 `wm_inhibit` 震荡频繁，则证明纯关系位姿匹配需要更长想象视野或阶段性子目标航点，不得通过偷偷塞入 2D BFS 掩盖。

---

## 4. 冻结验收门与门槛（全新未见确诊种子 `9640..=9651`，12 种子，共 10 门）

- **`RG1..RG8`**：全部沿用 `relgraph-v5` 冻结门槛（零放宽、零修改），在全新未见种子 `9640..=9651` 上同步重跑并如实报告；其中 **`RG5`** 额外纳入 `PairRelObs` + `use_subgoal` + `use_indirect_tool` 下的 ED 逐位一致性、RO 只读查询、检查点续行、无动作墙、白噪/电影静默与 `learn=false` 冻结校验（全部须 **`12/12`**）。
- **`RG9_zero_utility_subgoal_and_key_door`**（零即时效用前置条件与钥匙-门）：
  - **9a（纯核心钥匙-门 + 零效用诱饵 + 钥匙互换撤回，600+600 拍连续运行零 `terminal`）**：
    - Phase 1（`Key A -> Door` 解锁并拒绝 `Decoy D`）：`p1_clears >= 6.0`；
    - Phase 2（第 600 拍起 `Key A` 失效、`Decoy D` 接管为真钥匙）：`p2_swap_clears >= 4.0`，且撤回计数 `retractions >= 1`（`>= 9/12` 种子触发撤回）；
    - 消融对照（`use_subgoal = false`）：`total_clears >= ablated_clears + 6.0`，单种子综合达标 **`>= 9/12`**。
  - **9b（2D 匿名像素钥匙-门竞技场 `10×8`，1,600 拍连续运行，纯 `EmbodiedAgent` 零 `Planner2D`）**：
    - `emb_clears >= 5.0`，`emb_clears >= emb_ablated + 3.0`，单种子达标 **`>= 9/12`**。
- **`RG10_indirect_tool_push_and_falsification`**（实体间条件可控推箱子与三重证伪）：
  - **10a（纯核心推箱子 + 钉死撤回 + 刚体连体拒绝）**：
    - Phase 1（`7×7` 连续多轮推 `Box` 进 `Goal` 含静态墙阻挡，900 拍）：`push_clears >= 5.0`，`push_clears >= ablated_clears + 3.5`，`tool_auth >= 0.60`，墙误认率 `wall_tool_val <= 0.10`；
    - Phase 2（钉死反证，250 拍）：`nail_retracted` 达成 **`>= 10/12`**（`tool_gate.retractions >= 1` 且末态 `tool_auth < 0.35`）；
    - Phase 3（刚体连体反证，200 拍独立对照）：`rigid_end_auth <= 0.15` 达成 **`>= 11/12`**；
    - 单种子综合达标 **`>= 9/12`**。
  - **10b（2D 匿名像素推箱子竞技场 `10×8`，1,600 拍连续运行，纯 `EmbodiedAgent` 零 `ContactToolTracker` / 零 `Planner2D`）**：
    - `emb_push_clears >= 4.0`，`emb_push_clears >= emb_ablated + 2.5`，单种子达标 **`>= 9/12`**。

**工程与安全质量核验（确诊前完成）**：
- `git diff --check` 干净；
- `RUSTFLAGS="-D warnings" cargo test --workspace --offline -j 2 -- --test-threads=1` 全绿零告警（新增 `RelGraph` 与 `EmbodiedAgent` 针对 M1/M2 的双模式单测）；
- `./target/release/isla-bench verify` 返回 `VERIFY_OK`。

---

## 5. 阴性结果含义、停止条件与回退线

- **阴性结果含义**：
  - 若 `RG9a / RG10a` 过线而 `RG9b / RG10b` 未过线，按 `H2` 定性为 2D 像素前端接触分割/具身采样问题，绝不篡改纯核心门槛或向核心回灌 2D 启发式；
  - 若 `RG10a` 推入清关未达标但 `tool_gate` 与钉死/刚体证伪过线，按 `H3` 定位关系空间绕箱导航深度瓶颈；
  - 任何未达标门保持 **FAIL**，绝不放宽门槛、不删失败种子、不调 tie-break、不回看 `9640..=9651` 调参重跑。
- **停止条件**：仅在设计种子 `9920..=9925` 与单测 `9910` 调通并通过全部单测与 `verify` 后，对全新未见确诊种子 `9640..=9651` 执行**严格一次性**确诊运行，原样封存至 `docs/relgraph-v6-results.json` 与 `docs/relgraph-v6-results-zh.md` 并打标签 `relgraph-v6`。
- **回退线**：若本轮改动破坏任何 `RG5` 安全红线或导致 `RG1/2/3/6` 纯核心门退化，立即回退至已封存基线标签 `pure-relgraph-v1`（提交 `ceddefa`）。
