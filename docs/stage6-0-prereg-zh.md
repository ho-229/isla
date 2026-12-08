# Stage 6.0 预注册方案（已冻结）：纯效用驱动的多步抽象因果规划

- 日期：2026-12-09
- 状态：**已冻结**（先冻结提交，后改 Rust 代码）
- 回退基线：commit `7f0349a`（tag `stage5-3-v1`，`6340..=6351`，`4/5 PASS` 双模式，`CrossChannelConjZone` `12/12`、`wrong_mx = 0.0000`、Pong `0.000000`、`no_body 264/264`），保持不动。
- **全新未见确认种子**：**`6440..=6451`**（12 颗；`2140..=6351` 均已查看，禁止复用；数学预检仅使用独立设计种子 `9100..=9111`）
- 主线与参照：`Mode::SpikingBinary` 为唯一主线验收口径；`Mode::SparseScalar` 仅作同种子对照单独报告。
- 核心跃迁：落地 `AGENTS.md` 核心定义——**“目标内容从实际经历的 utility 中形成；策略是穿过已学习的、动作条件化因果世界表示的路径”**。零硬编码目标通道号、零外部 bench 规划器、零反传、全仓仍仅 **1 个 `pub struct Agent`**。

---

## 1. 三个极简、可解释、可消融的机制改动（均接入统一 `Agent`）

1. **`CrossChannelConjZone` 补齐自身前一拍条件化 `self_prev`（[zone.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/zone.rs)）**：
   - 将 `CoincMap` 类空间从 `(sv, a)` (`2 * na`) 扩展为 `(pv, sv, a)` (`4 * na`，其中 `pv = state_hist[0][ch]`)，与 [stream.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/stream.rs) 中 `ChannelAgency` 保持一致，使同一区统一覆盖**持续锁存（钥匙→门→宝箱）、条件翻转、瞬时脉冲链与 `XOR / EQ / noisy XOR`**。
   - **严格因果奥卡姆替代同步补齐**：在 `H_alt` 中加入单通道自身条件假说 `H_self(pv, la, a)`（`sa_p / sa_eb`，`lr = 0.08`），确保纯单通道 `toggle` / `latch` 仍保持严格奥卡姆静默 `0.0000`。
   - 保持 `new()` / `query_cross()` 既有签名不变；新增只读规划查询 `query_cross_from`、`best_plan_edge`（在成熟 `la == 1` 边中优先最低 `brier_ema + 0.001 * ls` 以选出直接近端因果父节点）、`best_state_relay`（仅当 `s_eb < 0.08 && s_eb + 0.08 < ew_base.min(ew_hist)` 返回纯被动状态中继）、`state_bit` 与 `base_prob`。
   - [stream.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/stream.rs) 仅新增 2 个只读查询：`prev_bit` 与 `query_channel_from`。

2. **在线稀疏效用归因区 `StreamGoalZone`（[zone.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/zone.rs)）**：
   - 仅接收实际感觉脉冲 `obs_t`、实际执行动作副本 `prev_action`、实际 `utility_t` 与 `effort_t`。
   - 用在线归一化 Rescorla-Wagner（`base_u` 慢基率 `lr = 0.03`，活跃通道 `w_u[c]` `lr = 0.25 / (1 + k_act)`，双模式 `SpikingBinary` 1-bit 脉冲 / `SparseScalar` `sigmoid` 归一化）自动解释掉上游相关通道并支持**多目标与正负效用（奖励+惩罚）共存**。
   - 每通道用**零改动**二阶 `AuthorityGate(1)` 做**留一反事实归因**：比较 `pw = clamp(u_hat, -1, 1)` 与移除通道 `c` 后的 `pwo = clamp(u_hat - w_u[c]*av, -1, 1)` 的无截断归一化 Brier 误差 `min(1.0, 0.25 * (p - u)^2)`；当 `obs[c] == 1` 且 `|w_u[c]*av| < 0.25` 落在死区时调用既有 `decay_absent(0.90)` 完成消退撤回；当成熟通道 `w_u[c]` 发生正负号反转（`old_w * new_w < 0` 且 `authority >= 0.30`）时调用既有 `reset_for_transfer()` 触发撤回并要求新极性重新积累证据。
   - 按实际 `prev_action` 维护每动作 realized effort EMA（`0.85 / 0.15`）；`prev_action = None` 时 `action_updates` 严格为 `0`。

3. **纯只读多步因果规划 `plan_stream_action` / `Agent::query_plan_stream`（[zone.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/zone.rs) + [lib.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/lib.rs)）**：
   - `CoreConfig` 新增 `use_stream_planner: bool`（`#[serde(default)]`，默认 `false` 显式 opt-in）与 `stream_plan_depth: u8`（默认 `3`，合法范围 `1..=5`）。
   - 仅从**已成熟**效用目标（`gate.authority >= 0.50 && |u_w| >= 0.15`）出发，沿**已成熟**因果边（`min_auth = 0.50`：`stream_cross` 优先 → `stream` 单滞后 → 被动 `relay` → 基率）取祖先闭包，执行深度 `D`、折扣 `γ = 0.88` 的多线性期望前瞻展开（支持 `ls = 1..=2`），每步扣减 `if use_cost_gate { act_effort[a] } else { 0.0 }`。
   - 仅当 `max_q - min_q > 0.02` 时返回 `Some((best_a, best_q, goal_auth))`（否则返回 `None`，绝不凭空编造偏好）。严格只读（`&self`），不产生 observed transition、plasticity 或 replay。
   - 接入统一 `Agent::step_multimodal` 蒙眼模式（`frame = None` 且非查证期）：以 `ε = 0.08` 保留在线探索，其余按 `query_plan_stream(stream_plan_depth)` 输出 `AuthoritySource::UpperProposal`。

---

## 2. 修改边界与行数上限

- 仅允许修改 `isla-core` 中 **`stream.rs`（`338 → ≤ 348` 行）**、**`zone.rs`（`812 → ≤ 945` 行）** 与 **`lib.rs`（`721 → ≤ 765` 行）**；`isla-core` 总行数 `≤ 4,765` 行；全仓仅 **1 个 `pub struct Agent`**。
- **零字节改动**：`graph.rs (897)`、`events.rs (223)`、`percept.rs (476)`、`agency.rs (531)`、`vision.rs (591)` 与全部历史 bench `stage36..stage53.rs`。
- 新增 `crates/isla-bench/src/stage60.rs` 并在 `main.rs` 注册 `stage60`；在 `zone.rs` 扩展 `StreamGoalZone` 与 `plan_stream_action` 双模式不变量单测。

---

## 3. 冻结验收门（全新未见确认种子 `6440..=6451`，6 项确认门 + 2 项下一代诊断墙探针）

1. **`S60_multistep_latch_and_reval`（潜伏学习 + 3 步持续锁存链 + `D=1` 消融 + 效用反转 + 纯 toggle 奥卡姆）**：
   - 8 路匿名流、4 动作：`0: keyA (a0)`、`1: doorA (ch0 & a1)`、`2: chestA (ch1 & a2, 重置 0/1)`、`3: keyB (a3)`、`4: chestB (ch3 & a1, 重置 3)`、`5: pure toggle (a2)`、`6: rand50`、`7: ch6(t-1)`。
   - 阶段 1（`2,200` 拍随机探索，仅 `ch2 = +1.0`，`ch4 = 0.0` 潜伏学习）：`goal_auth(2) >= 0.70`、错目标 `<= 0.10`、纯 toggle 跨通道奥卡姆 `<= 0.10`、噪声/中继跨通道奥卡姆 `<= 0.10`；纯 `Agent` 闭环 `step_multimodal` 评估（`300` 拍，`learn=false`）：`rate_d3 >= 0.25`（理论上限 `0.333`）且 `rate_d3 >= rate_d1 + 0.12`。
   - 阶段 2（效用反转，`500` 拍在线混合：`ch2: +1 → -1` 惩罚、`ch4: 0 → +1` 奖励）：评估（`300` 拍，`learn=false`）：`ch2` 效用门发生撤回（`ret >= 1`）且 `w_u(2) <= -0.45`；`ch4` 效用门 `>= 0.70` 且 `w_u(4) >= 0.55`；净效用 `rev_net_rate >= 0.36`（理论上限 `0.500`），避开 `ch2`（`<= 18` 次），收获 `ch4`（`>= 115` 次）。
   - **通过标准**：`≥ 11/12`。

2. **`S60_transient_pulse_and_relay_chain`（无锁存 3 步瞬时脉冲链 + 被动状态中继跨步桥接）**：
   - (a) 3 步 1-tick 脉冲链 `ch0=(a==0) → ch1=ch0&(a==1) → ch2=ch1&(a==2) [+1]`（随机命中率仅 `1/64`，`3,200` 拍探索 + `300` 拍闭环评估）：`pulse_d3 >= 0.22` 且 `pulse_d3 >= pulse_d1 + 0.15`；
   - (b) 被动中继桥接 `ch3=(a==3) → ch4=ch3(t-1) [纯被动] → ch5=ch4&(a==1) [+1]`（`1,800` 拍探索 + `300` 拍闭环评估）：`relay_d3 >= 0.22` 且 `relay_d3 >= relay_d1 + 0.14`。
   - **通过标准**：`≥ 11/12`。

3. **`S60_cut_reroute_and_effort_cost`（断链自动改道 + 努力代价路径选择 + 双断停损）**：
   - (a) 主路 `ch0(a0) → ch1(ch0 & a1, +1.0)` 与备路 `ch2(a2) → ch3(ch2 & a3, +0.6)`（`2,000` 拍探索）：断前选主路 `ch1_rate >= 0.35 && ch1_hits > ch3_hits`；剪断 `ch1=0` 后 `350` 拍**纯 `Agent` 在线闭环**自主发现断链（`cross_gate(1,0,1,1) < 0.30 && ret >= 1`）；断后评估自动改走备路 `ch3_rate >= 0.35`。
   - (b) 5 动作等收益 `+1.0` 双路，按 `seed % 2` 严格对调哪条路便宜（`0.02 + 0.02` vs `0.35 + 0.05`，`a4` 免费 `0.00`）：`use_cost_gate=true` 选便宜路 `cheap_share >= 0.80`，且批次均值 `mean(net_cost) >= mean(net_nocost) + 0.05`；随后双路全剪断（`400` 拍在线闭环），双边均撤回 `< 0.30`，断后评估平均努力 `post_eff <= 0.06`（停损停在免费 `a4`）。
   - **通过标准**：(a)(b) 逐种子均 `≥ 11/12`，且 `mean(net_cost) >= mean(net_nocost) + 0.05`。

4. **`S60_null_and_random_utility`（零假目标 / 零假规划对照）**：
   - (a) 零效用 8 路空世界（`1,600` 拍）：`goal_max == 0.0`、`stream_max <= 0.10`、`plan_proposed == 0`；
   - (b) 偏态随机 `+1`（`15%`）8 路世界（`2,000` 拍）：`goal_max <= 0.10`；
   - (c) 随机 `±1`（`20%`）8 路世界（`2,000` 拍）：`goal_max <= 0.10`。
   - **通过标准**：三项均 **`12/12`**。

5. **`S60_ro_ckpt_and_s53_compat`（全 9 区 + 6 动作学习器只读/检查点一致 + Stage 5.3 向后兼容）**：
   - 非法输入零变异、`prev_action=None` 全部 6 个动作计数严格为 `0`、全部只读查询（含 `query_plan_stream` / `query_plan_stream_scores` / `query_utility` / `query_cross_from` / `query_channel_from`）零变异、跨部分/完全缺测与 `reconnect_multimodal` 检查点逐字节一致（**`12/12`**）；
   - `self_prev` 升级后复测 Stage 5.3 核心跨通道项（`XOR(0,1,2) >= 0.70`、`EQ(0,2,1) >= 0.70`、`XOR_n10_2h >= 0.55`、派生中继 `NOT(ch1(t-1)) <= 0.10`、`wrong_triple_max <= 0.10`、纯 `toggle <= 0.10`）：**`≥ 11/12`**。

6. **`S60_core_regression`（零退化抽检，`6440..=6451`）**：
   - `no_body 12/12 (0.0000)`、`cross >= 10/12`、`arcade_wb >= 0.45`（含同种子 `tool=false` 持平检查），加 `verify` 14 环境双模式检查点。

7. **两项下一代显式诊断墙探针（`ExpectedWall`）**：
   - **`S60_horizon_5step_wall_probe`**：5 步锁存链 `ch0 → ch1 → ch2 → ch3 → ch4 (+1)` 在 `depth = 3` 下的表现（记录 `D=3` 受限于视野深度，对比 `D=5`）。
   - **`S60_3way_precond_wall_probe`**：同时双钥匙锁 `ch2 = ch0(t-1) AND ch1(t-1) AND (a == 2)`（3 阶 `state × state × action` 前置条件，预期超出成对 `CrossChannelConjZone`，对接 Stage 6.2 残差按需招募）。

---

## 4. 停止条件、诚实声明与回退线

- 任何门 `FAIL` 均如实封板提交并打 tag **`stage6-0-v1`**（不改阈值、不挑种子）；至多允许 1 轮基于因果诊断的 `v2`（全新种子 `6540..=6551`）。
- *诚实命名*：`StreamGoalZone` 与 `plan_stream_action` 为显式稀疏脉冲因果图上的工程前瞻规划与效用归因模块，不宣称为生物海马-前额叶等价或神经 replay（当前不含图内自发离线重放）；主观体验仍作开放问题。
- 完整回退线：`git reset --hard stage5-3-v1`（commit `7f0349a`）。
