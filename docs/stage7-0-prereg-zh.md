# Stage 7 预注册（冻结稿）：从实际效用形成的层级子目标与通用因果图策略组合（`CausalSubgoalPlanner`）

- **仓库**：`/run/media/ho229/Document/Projects/rust/isla`（唯一主树，单 `pub struct Agent`）
- **基线标签**：`stage6-5-v2`（`2bf25b1`）
- **状态**：**FROZEN BEFORE CODE EDIT**（在修改任何 Rust 代码前提交冻结）
- **全新未见验证种子**：**`7840..=7851`**（12 个种子；严禁复用已查看的 `2140..=7751` 或设计种子 `9300..=9607`）
- **主验收线**：`Mode::SpikingBinary`（1-bit 稀疏脉冲 `{0, 1}`）；`Mode::SparseScalar` 仅作对照，单独报告且不得替代主线。
- **历史不改判声明**：`stage1..stage6-5-v2` 全部历史基准与结果文件保持 `0 bytes diff`，所有历史 `FAIL` 门原样保留。

---

## 1. 因果问题、竞争假说与核心机制

Stage 6 的 `plan_stream_action` 使用固定深度 `d ≤ 5` 的扁平树搜索（`O(A^d)`），在以下 4 类通用在线学习核心能力上存在硬壁：
1. **深度指数爆炸**：`6` 步及以上因果链超出 `depth = 3..5` 视野，扁平树退化至随机探索；
2. **无显式子目标形成与 AND 策略组合**：面对需要同时先满足两条独立前置分支再过 3 路汇聚门（`RecruitSSA`）的菱形 DAG，扁平搜索无法分解和组合子策略；
3. **无跨模态统一规划**：`Planner2D` 与抽象流各自为战，2D 具身空间与抽象因果链无法通过同一套因果图规划器联动；
4. **策略与因果知识分离验证不足**：需要前瞻反事实证据证明效用翻转可零样本重规划、中段断边经 CUSUM 撤回后可自动重路由、行动努力成本可驱动低代价路径选择。

### 核心机制：`crates/isla-core/src/subgoal.rs`（`CoreConfig::use_subgoal_planner: bool`，默认 `false`）
严格只读（`&self`，零图状态变异）、零任务先验、零反向传播的**通用因果图反向链 AND/OR 子目标规划器**：
1. **从实际效用形成顶层目标**：仅从 `StreamGoalZone` 成熟正效用通道（`gate >= 0.50 && w_u >= 0.15`）提取目标 `(c_goal, 1)`，从成熟负效用通道（`gate >= 0.50 && w_u <= -0.15`）构建副作用危险防线；零效用经历时绝不捏造目标（返回 `None`）。
2. **无先验因果算子抽取**：仅查询已成熟边（`ChannelAgency` 单通道、`CrossChannelConjZone::mature_plan_edges` 2 路、`ResidualRecruitZone::mature_ssa_edges` 3 路、`best_state_relay` 被动中继）的只读转移概率，自动发现所有能将 `c` 推向目标值 `tgt_bit` 的 `(preconditions, action, expected_steps)` 算子（支持高确定性 `p >= 0.65` 及跨步推进算子 `p >= 0.30 && p >= best_other + 0.25`，步数估计 `1 / p`），无需硬编码门逻辑（`AND/XOR/NOT/LATCH`）。
3. **带环检测与非破坏序的反向链 AND/OR 求解（最大深度 `12`，线性 `O(C · A)` 复杂度）**：
   - 前置均已满足 → 直接执行动作 `a`；
   - 1 个未满足前置 `(p, b)` → 递归求解顺序子目标；
   - 2 个未满足前置 `[(p1, b1), (p2, b2)]`（如 3 路汇聚锁）→ 递归分别求解并做 **AND 策略组合**，依据只读持久性检验优先完成锁存型子目标、再触发瞬态脉冲型子目标，避免后置步骤破坏前置状态；
   - 多路径 / 多目标（OR 分支）→ 按折扣净值 `0.90^{steps - 1} * w_u - effort_cost + hazard_penalty` 择优；断边被 CUSUM 撤回至 `authority < 0.50` 时自动从图中脱落并切换备选路径。
4. **统一闭环仲裁与只读内省**：`Agent::query_subgoal_plan(&self) -> Option<SubgoalPlan>` 返回完整可审计结构（`goal_channel, subgoal_chain, planned_steps, first_action, expected_net_value, goal_auth`），允许将**因果边成熟度、子目标形成、策略组合与行动绩效分开报告**（`AGENTS.md`）。当 `use_subgoal_planner = true` 时，无论纯流还是多模态（2D 视觉 + 桥接流），成熟子目标规划均直接参与动作选择（`use_subgoal_planner = false` 时与基线 100% 逐位一致）。

### 工程边界声明
- `CausalSubgoalPlanner` 是基于已学习稀疏脉冲因果图的只读反向链 AND/OR 图规划算法，不宣称与生物前额叶皮层脉冲电路等价；`Planner2D` 在历史 2D 工具/钥匙基准上仍按原合同保留，本阶段通过 Gate 4 实证在**完全关闭 `Planner2D`** 时纯靠统一因果子目标图即可跨模态驱动 2D 具身与抽象链组合；内生节律仍报 `UnavailableNoLocalCycle`，主观体验仍作开放问题。

---

## 2. 允许修改范围与 LOC 预算

- 新增：`crates/isla-core/src/subgoal.rs`、`crates/isla-bench/src/stage70.rs`。
- 仅修改：`crates/isla-core/src/stream_zones.rs`、`recruit.rs`、`lib.rs` 及 `crates/isla-bench/src/main.rs`。
- 严格 **`0 bytes diff`**：`graph.rs`、`events.rs`、`zone.rs`、`agency.rs`、`percept.rs`、`vision.rs`、`stream.rs`、`planner2d.rs`、`ops.rs` 及全部历史基准 `stage1..stage65.rs`。
- `isla-core` 总计 **`≤ 5,850` LOC**；全局严格 **`1` 个 `pub struct Agent`**。

---

## 3. 冻结验收门（全新未见种子 `7840..=7851`，12 个种子；边学习、子目标形成与策略绩效分开报告）

1. **`S70_deep_6step_causal_chain_vs_flat_wall`**（8 通道匿名流中的 **6 步串行锁存因果链** `a0->c0 -> c1 -> c2 -> c3 -> c4 -> c5(+1.0)` + 2 干扰噪声通道；2,400 拍纯随机在线探索后冻结评估 `180` 拍，同权重对比 `SUBGOAL_FULL` vs `FLAT_D3` vs `NO_PLANNER`）：
   - 单种子通过（要求 **`≥ 10/12`**）：`rewards_sub >= 18 && rewards_sub >= rewards_flat * 2 && rewards_sub >= rewards_rand * 2 && planned_steps_init >= 5 && subgoal_chain_len >= 5 && noise_auth <= 0.10`。
   - 群体均值：`mean(rewards_sub) >= 22.0 && mean(rewards_sub) >= mean(rewards_flat) * 2.5 && mean(plan_us) <= 40.0`。

2. **`S70_conjunctive_and_diamond_strategy_composition`**（8 通道 **6 步菱形 AND 策略组合 DAG**：分支 A `a0->c0, (c0,a1)->c1` 与分支 B `a2->c2, (c2,a3)->c3` 经 3 路 `RecruitSSA` 汇聚脉冲 `(c1=1 AND c3=1, a0)->c4` 再触发 `(c4=1, a1)->c5(+1.0)`；3,200 拍在线探索后冻结评估 `180` 拍，对比 `SUBGOAL_FULL` vs `FLAT_D3` vs `NO_RECRUIT`）：
   - 单种子通过（要求 **`≥ 10/12`**）：`rewards_sub >= 15 && rewards_sub >= rewards_flat * 2 && rewards_sub > rewards_norec * 2 && subgoal_chain_len >= 5`。
   - 群体均值：`mean(rewards_sub) >= 20.0 && mean(rewards_sub) >= mean(rewards_flat) * 2.5 && mean(rewards_sub) >= mean(rewards_norec) * 3.0`。

3. **`S70_zeroshot_goal_transfer_reroute_and_cost`**（效用隔离驱动的三重适应性检验）：
   - **A. 零样本目标迁移**：先在双 3 步分支（Route A `c0->c1->c2(+1)`、潜伏 Route B `c3->c4->c5(0)`）在线学习后，切换目标为 `c2(-1), c5(+1)`（仅让 `StreamGoalZone` 经历新效用，**不重新训练因果转移边**），测 `120` 拍新目标收益 `tx_sub` vs `tx_old_goal_hits`。
   - **B. 中段断边实时重路由**：2 步主路径 `c0->c1(+1)` 与 5 步备选路径 `c2->c3->c4->c5->c6(+1)` 共存；阶段 1 走主路径（`p1_main_frac >= 0.80`）；阶段 2 切断 `(c0, a1)->c1` 经 CUSUM 撤回后自动切换至 5 步备选路径（`p2_backup_sub >= 14 && p2_backup_sub >= p2_backup_flat * 2`）。
   - **C. 努力成本敏感择路**：2 步高努力路径（`effort=0.40`）vs 3 步低努力路径（`effort=0.01`）同给 `+1.0`，`use_cost_gate=true` 净效用显著高于 `use_cost_gate=false`（`net_cost_on > net_cost_off + 2.0`）。
   - 单种子通过（要求 **`≥ 10/12`**）：`tx_sub >= 24 && tx_haz <= 2 && p1_main_frac >= 0.80 && p2_backup_sub >= 14 && p2_backup_sub >= p2_backup_flat * 2 && net_cost_on > net_cost_off + 2.0`。
   - 群体均值：`mean(tx_sub) >= 28.0 && mean(p2_backup_sub) >= 18.0 && mean(net_cost_on) >= mean(net_cost_off) + 4.0`。

4. **`S70_multimodal_2d_stream_subgoal_composition`**（**跨模态 2D 具身 + 4 步抽象链联合子目标组合，完全关闭 `Planner2D`！**）：
   - `4×4` 2D 房间 + 4 通道抽象流 + `bridge_2d_to_stream=true`（`use_2d_planner=false`）；身体从左侧 `(0,1)` 出发，必须先自主走到右半区使桥接位 `b0(right_half)=1`，再依次触发 4 步抽象链 `(b0, a0)->c0 -> (c0, a2)->c1 -> (c1, a1)->c2 -> (c2, a0)->c3(+1.0)` 并重置身体回左半区。
   - 3 臂对照：`SUBGOAL+BRIDGE` vs `NO_BRIDGE` vs `NO_SUBGOAL`（2,400 拍在线探索后冻结评估 `200` 拍）。
   - 单种子通过（要求 **`≥ 10/12`**）：`rewards_full >= 15 && rewards_full >= rewards_nobridge * 2 && rewards_full >= rewards_nosub * 2 && body_auth >= 0.70`。
   - 群体均值：`mean(rewards_full) >= 20.0 && mean(rewards_full) >= mean(rewards_nobridge) * 2.5 && mean(rewards_full) >= mean(rewards_nosub) * 2.5`。

5. **`S70_ro_ckpt_ed_parity_and_core_regression`**（事件驱动逐拍等价、只读/检查点与核心无退化）：
   - `use_subgoal_planner=true` 下 `ed=true` vs `ed=false` 逐拍等价：**`12/12`** 种子 `action_diffs == 0`；
   - 全 12 部件 + `use_subgoal_planner=true` 只读查询（含 `query_subgoal_plan()`）/ 非法输入 / 无动作 / 逐字节检查点：**`12/12`**；
   - `no_body`（`full_player + use_subgoal_planner=true`）：**`12/12 (0.0000)`**（累计连续 **`444/444`**）；
   - Pong `arcade_wb`（默认关闭新开关）：`mean >= 0.45` 且与基线差异严格 **`0.000000`**；
   - 诚实边界探针（`ExpectedWall`）：
     - `S70_zero_utility_no_subgoal_wall`：成熟因果图但零效用经历时 `query_subgoal_plan()` 严格返回 `None`（`false_plans == 0`）；
     - `S70_noise_stream_no_hallucinated_chain_wall`：纯随机噪声流 + 随机效用下 `false_plans == 0`。

---

## 4. 阴性结果、停止条件与回退线

- 任一主线门失败均如实保留 `FAIL` 与原始 JSON，禁止调阈值或挑种子；最多允许 1 轮 `stage7-0-v2`（须重新冻结新预注册并使用全新未见种子 `7940..=7951`）。
- 若 `query_subgoal_plan()` 变异任何状态、在零效用下捏造目标，或在 `ed=true/false` 上产生动作偏离，立即回退修复。
