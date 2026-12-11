# 方向 A：统一假说-查证-撤回经济机制预注册：`epistemic-probe-v1`

- **日期**：2026-12-11
- **基线与回退线**：`audit-cleanup-v1`（commit `cebe0cc`，`RG1/2/3/5/6/9` 双模式 `6/10 PASS`，零旁路铁律基线）
- **全新未见确诊种子**：**`10040..=10051`**（12 颗全新种子，与全部历史确诊种子 `9140..=9851` 及开发种子 `9900..=9999` 严格互斥；确诊前严禁运行）
- **主验收线**：`Mode::SpikingBinary`（1-bit 稀疏脉冲主线）；`Mode::SparseScalar` 仅作参考对照分报；内生节律继续报告 `UnavailableNoLocalCycle`
- **纪律承诺（零旁路 & 零预注册漂移）**：
  1. 严格保留 `audit-cleanup-v1` 的全部零旁路边界：`n_eval == 0` 不写入工具记忆、`et + 0.05 < en` 是唯一合法工具写入门、目标导向工具交付仍严格要求 `tool_gate.authority() >= 0.10` 且 `RelPlan.authority` 如实报告 `tool_gate.authority()`；
  2. 不下调 `RG1..RG10` 任何既有门槛；代码实现必须与本预注册公式与常数逐条严格一致；
  3. 仅在全部单元与开发种子验证通过后，在 `10040..=10051` 上一次性运行 `relgraph` 与 `audit`，原样封存 JSON 与 SHA-256。

---

## 1. 开发种子根因诊断证据（`9910..=9915`，非确诊集）

在冻结本预注册前，于开发种子 `9910..=9915`（`SpikingBinary`）观测到两条明确因果链：

1. **`RG7a`（运动重映射主动查证反亏本）**：
   - `act_visits[ai]` 在 `self_stalled == true` 时不递增，叠加 `compute_info_gain` 中 `visit_term(0) = 1.15` 与 `if learned_flips == 0 { 0.45 }`，使贴边界时撞墙动作反获最高信息增益（例如 `9913` 撞墙 `29` 次，`mat = 79` 拍反慢于被动 `54` 拍）；
   - `compute_info_gain` 在 `v_cnt >= 2` 后退化为随机 `tie_break (0.15)`，既不尊重 `AuthorityGate` 的 `min_gap = 2` 间隔，也不在 `slot 0` 高波动崩塌期间提前插播诊断动作。
2. **`RG10a`（无旁路工具冷启动 + `wall_tool_conf = 0.000`）**：
   - `6/6` 开发种子均已靠偶发接触取得 `2..7` 次真实竞争胜利（`l = 0`、`box_tv = (+1.0, 0.85..0.99)`），但因每次早期竞争胜出只累加约 `0.25..0.55` 到 `win_m`，需约 `8..12` 次相隔竞争推动才能使 `AuthorityGate`（Beta(1.2, 1.2) 1.96σ LCB）自然跨过 `0.10`；期间系统对刚产生因果惊奇的实体完全缺乏有限预算的主动查证，导致 `4/6` 种子停在 `a = 0.00`；
   - 撞击静止墙体受阻时，`update_indirect_tool_step` 因 `tc < 0.20 || tv <= 0.25` 直接跳过，从未写入负非工具证据，故全部种子 `wall_tool_conf = 0.000`。

---

## 2. 精确机制改动清单（全部位于环境无关的 `isla-core`，零 2D/像素/标签耦合）

### E1：抗卡墙、尊重 `min_gap`、机会成本让权的经济型运动假说查证（`slot.rs`, `mod.rs`, `plan.rs`）
1. **`MotorSlot` 新增持久化图状态**（纳入序列化与 `RG5` 动作边界校验；`prev_action = None` 绝不写入）：
   - `act_last_tick: Vec<u64>`（长度 `na`，初值 `0`）：记录该动作在当前槽最近一次合法执行（含受阻尝试）的 `self.tick`；
   - `act_stall_cd: Vec<u8>`（长度 `na`，初值 `0`）：每次合法执行 `ai` 时，先将所有动作的 `act_stall_cd` 递减 `1`（下限 `0`），若 `self_stalled` 再将 `act_stall_cd[ai]` 置为 `4`。
2. **`compute_info_gain` 精确公式（`plan.rs`）**：
   - `visit_term = if v_cnt < 6 { 1.40 / (1.0 + 0.65 * v_cnt as f32) } else { 0.0 }`；
   - 预测不确定度：仅当 `v_cnt < 4 && slot.act_stall_cd[a] == 0` 时计算 `unc = 1.0 - mean_conf`（彻底移除撞墙诱饵 `if learned_flips == 0 { 0.45 }`）；
   - 间隔因子：`gap_mul = if slot.act_last_tick[a] > 0 && self.tick.saturating_sub(slot.act_last_tick[a]) < 2 { 0.15 } else { 1.0 }`；
   - 撞墙冷却因子：`stall_mul = if slot.act_stall_cd[a] > 0 { 0.05 } else { 1.0 }`；
   - 随机破平项从 `0.15` 压低至 `0.04`：
     `ig[a] = ((visit_term + 0.45 * unc) * gap_mul * stall_mul + 0.04 * tie_break - 0.60 * inh).max(0.0)`。
3. **查证目标与机会成本让权（`mod.rs`, `plan.rs`）**：
   - `mod.rs` 中 `auth_tgt = if slot.min_act_visits() >= 4 { 0.30 } else { 0.42 }`；
   - `plan.rs` 中在 `!has_sg` 且 `eff_v < 0.0` 时，将已访问动作的避毒条件从 `v_cnt >= 2` 提前到 `v_cnt >= 1`（查证期一旦见过该动作会撞向已知毒物即尽量避开）；
   - `beta_cold` 与 `beta` 机会成本仲裁：
     - `!can_util`：`beta = 1.00 * epistemic_drive`；
     - `can_util` 且当前槽高波动突发矛盾（`slot.mature_max_volatility() >= 0.38 && epistemic_drive >= 0.20`）：`beta = 0.45 * epistemic_drive`（仅在旧槽疑似重映射崩溃时加速诊断，平稳运行期 `epistemic_drive == 0.0` 零干扰）；
     - `can_util` 且非高波动、但 `min_v_slot < 3 && epistemic_drive >= 0.15`：仅当 `u_max < 0.25`（当前无明显高把握直接正效用）时取 `beta = 0.40 * epistemic_drive`，一旦 `u_max >= 0.25` 立刻让权 `beta = 0.0`。

### E2：不可推动实体的接触受阻负证据证伪（`indirect.rs`）
- 在 `update_indirect_tool_step` 的 `else if self_stalled && utility == 0.0` 分支（严格位于 `let Some(a) = prev_action else { return info; };` 之后）：
  - 若 `self` 沿 `ai` 正面撞上无直接正效用的非混沌实体 `A`（满足 `pm >= 0.80` 或 `event_score(pe_a.rel) >= 0.45 && predict_adv(pe_a.rel, ai) >= 0.25`），且 `A` 尚未被认定为工具（`tc < 0.20 || tv <= 0.25`）：
    - 若 `A` 沿 `ai` 背后无其他阻挡实体且 `A` 自身相对参照物未发生位移，向 `self.tool_mem` 写入负非工具证据 `self.tool_mem.write_signed(&pe_a.content, -0.55)`；
    - 该写入严格受 `prev_action = Some(a)` 与 `learn = true` 保护，使实际撞过的静态墙体获得真实负工具值与正置信度（不再是 `wall_tool_conf = 0.000`）。

### E3：严格零旁路发育门下的有限预算工具假说主动查证（`mod.rs`, `indirect.rs`, `plan.rs`）
1. **`RelGraph` 新增持久化图状态与透明审计字段**（全部纳入 `save_bytes`、`learned_fingerprint_bytes` 语义边界及 `RG5` 字节级 `actionless_wall` 核验）：
   - 状态：`tool_probe_budget: u16`、`tool_probe_episodes: u8`、`tool_probe_last_act: Option<u16>`、`tool_probe_same_dir_streak: u8`、`tool_probe_last_tick: u64`；
   - 证据来源分账审计计数：`tool_spontaneous_wins: u64`、`tool_probe_wins: u64`、`tool_probe_steps: u64`、`tool_probe_handbacks: u64`、`tool_probe_aborts: u64`（严格区分自发偶发推动证据与主动查证样本）。
2. **假说激活、预算消耗、交还与中止生命周期（仅在 `learn == true && prev_action.is_some()` 中推进）**：
   - 发生一次合法竞争推动胜利（`et + 0.05 < en`）时：
     - 若 `tool_probe_budget > 0` 则 `tool_probe_wins += 1`，否则 `tool_spontaneous_wins += 1`；
     - 记录 `tool_probe_last_tick = self.tick`；更新同向连推计数（若 `tool_probe_last_act == Some(a)` 则 `+1`，否则置 `1` 且 `tool_probe_last_act = Some(a)`）；
     - 若 `self.tool_gate.authority() >= 0.10`：立刻交还（若 `tool_probe_budget > 0` 则 `tool_probe_handbacks += 1`，`tool_probe_budget = 0`）；
     - 否则若 `config.use_active_verify && tool_probe_budget == 0 && tool_probe_episodes < 3`：激活一次有限查证周期（`tool_probe_budget = 72`，`tool_probe_episodes += 1`）。
   - 若 `tool_probe_budget > 0`（在未产生 `utility != 0.0` 的常规执行拍中）：
     - 递减 `tool_probe_budget -= 1`，累加 `tool_probe_steps += 1`；
     - 若发生刚性伴随证伪、自主运动证伪、工具连续受阻 `tool_stall_streak >= 3`，或预算归零且 `tool_gate.authority() < 0.10`：立即中止（`tool_probe_aborts += 1`、`tool_probe_budget = 0`）；
     - 若 `tool_gate.authority() >= 0.10`：立即交还（`tool_probe_handbacks += 1`、`tool_probe_budget = 0`）。
3. **只读工具假说查证打分 `query_tool_probe_scores`（`indirect.rs` & `plan.rs`）**：
   - 触发条件严格限定为：`config.use_active_verify && config.use_indirect_tool && tool_probe_budget > 0 && tool_gate.authority() < 0.10 && tool_gate.wins >= 1 && rel_auth >= 0.25 && !any_direct_pos && !has_signed_mode() && pairs.is_some_and(|p| !p.is_empty())`；
   - **绝不读取 `indirect_val_mem`，绝不朝任何目标 `B` 做交付规划**：只选当前置信最高、未标为混沌/自主/刚性的待查候选实体 `A`（`tool_mem >= 0.25`），测试 `A` 在接触推动下是否可重复胜过静止空假设 `M_null`；
   - 方向选择原则：在所有未受已知固体阻挡且不在 `tool_stall_mask` 内的动作 `ap` 中，优先选择（a）远离近邻实体/阻挡的开阔方向、（b）若连续同向推动 `>= 2` 次优先轮换新方向（既防把箱子推死在墙角，又可在第 2 拍立刻证伪刚性伴随物）；
   - 间距与绕位：若 `self` 已在 `is_ready_pose(&ea.rel, ap)`，当 `self.tick.saturating_sub(self.tool_probe_last_tick) >= 2`（尊重 `tool_gate` 的 `min_gap = 2`）时执行 `ap`，否则执行不误推 `A` 的缓冲动作；若不在推位，则复用与成熟规划完全相同的 `config.use_orbit_bfs` 开关逻辑（`true` 有界关系 BFS，`false` 仅 1 步贪心）绕至推位；
   - 返回的 `RelPlan.authority` 如实报告 `self.tool_gate.authority()`（绝不虚报权威）。

---

## 3. 评测与归因验证（`isla-bench`）

- 确诊种子：`SEEDS = [10040..=10051]`；
- `RG1..RG10` 全部既有通过门槛**一字不改**；
- `RG5` 的 `action_tool_state_view` 纳入 `E1`/`E3` 新增字段，校验 `prev_action = None` 全字节零写入；
- `audit` 套件在 `A2` 新增第 6 臂 **`no_active_verify`**（`push_prior=true, orbit_bfs=true, indirect_tool=true, active_verify=false`）并在 `A2`/`A3` 报告 `spontaneous_wins`、`probe_wins`、`probe_steps`、`probe_handbacks`、`probe_aborts`，直接分离主动查证的纯因果效应，并在非地板区重新拆解 `push_prior` 与 `orbit_bfs`。

---

## 4. 竞争假说与诚实裁决线

- **`H1`（统一假说查证闭环成立）**：
  - 主线 `SpikingBinary` 上 `RG7a` 净收益明显翻正（`verify > passive` 且 `RG7b` Noisy-TV 维持 `>= 10/12, d_auth <= 0.10`）；
  - `RG10a` 与 `RG10b` 在严格零旁路下借合法查证恢复显著成熟（`>= 8/12` 或清关大幅优于 `no_active_verify` 与 `ablation_same_pairs`），`RG10a`/`A3` 接触过的墙体出现真实负工具值与 `wall_tool_conf > 0`，`rigid`、`nail` 与 `RG5` 全 6 项安全墙零退化。
- **`H2`（`A2` 非地板区先验/BFS 归因明确化）**：
  - 当 `full_strict` 脱离地板区后，通过对比 `full_strict` vs `no_push_prior` vs `no_orbit_bfs` vs `no_prior_no_bfs` vs `no_active_verify` vs `ablation_same_pairs`，明确给出前端推移先验与多步绕箱 BFS 的真实占比。
- **`H0`（阴性/安全退化停止线）**：
  - 若 `RG5` 任一安全墙或 `RG7b`/`rigid`/`nail` 发生退化，或 `RG7a` 与 `RG10` 在未见种子上未能通过 `H1`，诚实报告失败结果并维持基线，绝不调门槛、绝不加回旁路。
