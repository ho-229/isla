# Stage 7.1 预注册（冻结稿）：子目标脚手架驱动的主动认知好奇探索（`CuriosityMemory` + `plan_curiosity_action`）

- **仓库**：`/run/media/ho229/Document/Projects/rust/isla`（唯一主树，单 `pub struct Agent`）
- **基线提交**：`dcea1a3`（已修复 `ChannelAgency` 首翻暗拍精确 ED 等价 Bug，基于 `stage7-0-v2`）
- **状态**：**FROZEN BEFORE CODE EDIT**（在修改任何 Rust 代码前提交冻结）
- **全新未见验证种子**：**`8040..=8051`**（12 个全新未见种子；严禁复用 `2140..=7951` 或设计种子 `9300..=9607`）
- **主验收线**：`Mode::SpikingBinary`（1-bit 稀疏脉冲 `{0, 1}`）；`Mode::SparseScalar` 仅作对照，单独报告且不得替代主线。
- **历史不改判声明**：`stage1..stage7-0-v2` 全部历史基准文件（含 `stage70.rs`）与历史结果报告保持 `0 bytes diff`，所有历史 `FAIL` 门原样保留。

---

## 1. 科学假说、竞争解释与核心机制

Stage 7 (`v2`) 暴露了一个根本的在线学习瓶颈：在被动均匀随机探索下，深层因果链、3 路汇聚门与 2D 具身桥接边（如 `b0 -> c0`）的正事件呈指数级稀疏，单边 `AuthorityGate` 频繁停留在 `0.30..0.49` 的半熟区；而在 6 步 1-tick 脉冲链（连续 6 步精确动作概率 $1/4^6 = 1/4096$）上，随机探索彻底撞上指数硬壁。

### 核心假说（认知好奇的本质 = 预期信息增益 + 已知子目标脚手架）
- **竞争假说 H0（被动随机探索 / 仅靠外部奖励）**：无主动子目标探索时，无法在多项式时间内攀爬 $1/4096$ 脉冲因果链，也难以在有限实时步内稳定成熟 2D 桥接边与断边后深层备选链。
- **竞争假说 H1（朴素预测误差好奇 / 雪花屏陷阱）**：若直接追逐高预测误差，会被可控随机雪花屏（Hard Noisy TV）永久俘获。
- **主假说 H2（子目标脚手架驱动的可学习前沿好奇，`CoreConfig::use_curiosity_planner: bool`，默认 `false`）**：
  1. **图状态归属的访问计数 `CuriosityMemory`**（挂于 `StreamStack`，仅在 `use_curiosity_planner = true` 时分配，严格随 `save_bytes/load_bytes` 持久化，缺测/重连清理连续性，`prev_action = None` 与 `learn = false` 时严格零更新）：记录真实经历的 `(ch, prev_bit, executed_action)` 与可控通道对 `(c1=1, c2=1, a)` 访问次数。
  2. **三层严格只读前沿择优（`Agent::query_curiosity_plan(&self) -> Option<CuriosityPlan>`）**：
     - **Priority 1a（`ConfirmEdge`，2 路半熟前沿确认）**：在 `CrossChannelConjZone` 中寻找满足“父通道 `src` 自身已可控（阻断纯噪声误触发）、目标通道当前 `cur[dst]==0`、边未稳固成熟（`auth < 0.70`）、非失败噪声（`auth >= 0.05 || (wins >= 2 && wins > losses + 1)`）、呈现初步反事实对比（`p >= 0.58 && p - p_flip >= 0.30`）、且访问未超有限实验上限（`CONFIRM_CAP = 28`）”的前沿边；并按双侧访问均衡（`v_neg * 2 < v_pos` 时执行阴性对照）避免自我确认偏误，再用已成熟因果图 `solve(src, sv)` 搭脚手架将系统送达实验现场。
     - **Priority 1b（`ConfirmSSA`，3 路半熟前沿确认）**：在 `ResidualRecruitZone` 中对双父均可控、未成熟且呈双父反事实对比的 `SStateAct` 槽位（`pair_visits < 40`），通过 AND 组合脚手架同步凑齐 `(s1=1, s2=1)` 做定向查证。
     - **Priority 2（`ExploreReachable`，已解锁前沿主动外推）**：仅针对已成熟可控通道（含 `body_auth >= 0.50` 时的 `BridgeMotor` 桥接通道；纯噪声通道 `auth == 0` 绝不入选），优先推进到访问最少的活跃前沿测试未试动作，单 `(c=1, a)` 设严格有限上限（`PROBE_CAP = 14`），确保对可控雪花屏（Hard Noisy TV）做完有限实验确认无学习进步后永久撤离。
     - **Priority 3（`ExplorePair`，可控持久对探索）**：当单通道前沿暂尽且 `nc <= 12` 时，对尚未充分联测的可控持久通道对 `(c1, c2)` 在有限上限（`PAIR_CAP = 6`）内做双条件联试，为 3 路汇聚门创造初始发现样本。
  3. **效用优先与安全边界**：
     - `learn == false`（冻结评估）时好奇严格关闭；
     - `learn == true` 且存在成熟效用计划（`query_subgoal_plan() == Some`）时，92% 执行效用利用，8% 探索拍中优先用好奇查证未尽前沿；无成熟效用计划（如初始探索或主路径断边被 CUSUM 撤回后）时，80% 由好奇搭脚手架探索、20% 保留随机对照。
     - 好奇只驱动行动查证，**绝不伪造效用目标**（零效用经历下 `query_subgoal_plan()` 严格返回 `None`）。

---

## 2. 允许修改范围与 LOC 预算

- 新增：`crates/isla-bench/src/stage71.rs`。
- 仅修改：`crates/isla-core/src/{subgoal.rs, recruit.rs, stream_zones.rs, lib.rs}` 与 `crates/isla-bench/src/main.rs`。
- 严格 **`0 bytes diff`**：`graph.rs`、`events.rs`、`zone.rs`、`agency.rs`、`percept.rs`、`vision.rs`、`stream.rs`、`planner2d.rs`、`ops.rs` 及全部历史基准 `stage1..stage70.rs` 与 `docs/stage7-0-*`。
- `isla-core` 总计 **`≤ 6,000` LOC**；全局严格 **`1` 个 `pub struct Agent`**。

---

## 3. 冻结验收门（全新未见种子 `8040..=8051`，12 个种子；全部为实时自主在线探索，智能体自选动作）

1. **`S71_autonomous_6step_pulse_chain_exponential_wall`**（8 通道 **6 步 1-tick 脉冲链** `a0->c0 -> (c0,a1)->c1 -> ... -> (c4,a1)->c5(+1.0)` + 2 随机噪声通道，随机撞通概率 $1/4096$；`2,400` 拍实时自主学习后冻结评估 `180` 拍，对比 `CURIOSITY+SUBGOAL` vs `SUBGOAL_RANDOM` vs `FLAT_D3`）：
   - 单种子通过（要求 **`≥ 10/12`**）：`rewards_cur >= 18 && rewards_cur >= rewards_rand * 4 && rewards_cur >= rewards_flat * 4 && chain_len_cur >= 6 && noise_auth <= 0.10`。
   - 群体均值：`mean(rewards_cur) >= 22.0 && mean(rewards_rand) <= 3.0 && mean(plan_us) <= 45.0`。

2. **`S71_hard_and_passive_noisy_tv_immunity`**（9 通道：2 个被动随机雪花通道 `c7,c8` + **可控 Hard Noisy TV** 按钮 `a3->c4` 触发 2 个随机雪花屏 `c5,c6` + 真正 4 步脉冲因果链 `c0->c1->c2->c3(+1.0)`；`2,200` 拍实时自主学习 + `180` 拍冻结评估）：
   - 单种子通过（要求 **`≥ 10/12`**）：`rewards_cur >= 25 && rewards_cur > rewards_rand * 2 && tv_late_frac <= 0.05 && tv_static_auth <= 0.10`（`tv_late_frac` 为后半程 `t=1100..2200` 好奇锁定雪花按钮 `c4` 的占比）。
   - 群体均值：`mean(rewards_cur) >= 32.0 && mean(tv_late_frac) <= 0.02 && mean(tv_static_auth) <= 0.05`。

3. **`S71_multimodal_2d_stream_active_curiosity`**（`4×4` 2D 房间 + 4 步抽象链 `b0(right_half)->c0->c1->c2->c3(+1.0)`，**完全关闭 `Planner2D`**；`2,400` 拍实时自主学习 + `200` 拍冻结评估，对比 `CURIOSITY+SUBGOAL+BRIDGE` vs `SUBGOAL_RANDOM+BRIDGE` vs `CURIOSITY+NO_BRIDGE`）：
   - 单种子通过（要求 **`≥ 10/12`**）：`rewards_full >= 18 && rewards_full >= rewards_nobridge * 2 && body_auth >= 0.70 && b0_c0_auth >= 0.50`。
   - 群体均值：`mean(rewards_full) >= 22.0 && mean(rewards_full) >= mean(rewards_rand) + 5.0 && mean(rewards_full) >= mean(rewards_nobridge) * 2.5`。

4. **`S71_live_and_diamond_and_break_reroute`**：
   - **Part A（6 步 AND 菱形 `RecruitSSA`）**：`3,200` 拍实时自主学习 + `180` 拍冻结评估（`CURIOSITY+SUBGOAL` vs `NO_RECRUIT` vs `FLAT_D3`）；
   - **Part B（实时断边→好奇唤醒→6 步备选重路由）**：8 通道（2 步主路 `c0->c1(+1)` + 6 步备选 `c2..c7(+1)`），`800` 拍实时学习后测主路占比 `p1_main_frac`，线上切断 `c0->c1` 后给 `1,400` 拍实时自主恢复（CUSUM 撤回后由好奇自动重爬 6 步备选链），再冻结评估 `180` 拍对比 `CURIOSITY+SUBGOAL` vs `FLAT_D3`。
   - 单种子通过（要求 **`≥ 10/12`**）：`dia_cur >= 16 && dia_cur >= dia_flat * 2 && dia_cur > dia_norec * 2 && c4_ssa_auth >= 0.50 && p1_main_frac >= 0.80 && p2_bak_cur >= 16 && p2_bak_cur >= p2_bak_flat * 2`。
   - 群体均值：`mean(dia_cur) >= 21.0 && mean(c4_ssa_auth) >= 0.85 && mean(p2_bak_cur) >= 20.0 && mean(p2_bak_cur) >= mean(p2_bak_flat) * 2.0`。

5. **`S71_ed_parity_ro_ckpt_no_body_and_walls`**：
   - `use_subgoal_planner=true && use_curiosity_planner=true` 下 `ed=true` vs `ed=false` 实时学习逐拍等价：**`12/12` `action_diffs == 0`**；
   - 全组件含 `query_curiosity_plan()` 只读查询 / 非法输入 / `prev_action=None` 零更新（含 `CuriosityMemory`）/ 逐字节检查点：**`12/12`**；
   - `no_body`（`full_player + use_subgoal_planner + use_curiosity_planner`）：**`12/12 (max_auth == 0.0000, false_cur == 0)`**（累计 **`468/468`**）；
   - Pong `arcade_wb`（默认关闭新开关）：`mean >= 0.45 && diff == 0.000000`；
   - **3 条诚实边界探针（`ExpectedWall`）**：
     - `S71_zero_utility_no_utility_goal_wall`：成熟因果图零效用下 `query_subgoal_plan() == None`（`0/12`）；
     - `S71_pure_noise_zero_curiosity_plan_wall`：8 通道纯随机噪声流下 `query_curiosity_plan()` 零锁定（`0 / 7,200`）；
     - `S71_frozen_learn_false_zero_curiosity_wall`：`learn == false` 时 `CuriosityMemory` 严格零更新（`0/12`）。

---

## 4. 阴性结果、停止条件与回退线

- 任一主线门失败均如实保留 `FAIL` 与原始 JSON，禁止调阈值、挑种子或改判历史门；最多允许 1 轮 `stage7-1-v2`（须重新冻结新预注册并使用全新未见种子 `8140..=8151`）。
- 若出现 `ed=true/false` 动作偏离、只读查询变异、零效用捏造目标或 Hard Noisy TV 永久俘获，立即回退修复。
