# Stage 6.2 预注册方案（已冻结）：残差驱动的按需稀疏招募

- 日期：2026-12-09
- 状态：**已冻结**（先冻结提交，后改 Rust 代码）
- 回退基线：commit `47ee7ce`（tag `stage6-1-v2`，`6740..=6751`，双模式 **`5/5 PASS`**，`no_body 312/312`，Pong `0.000000`），保持不动。
- **全新未见确认种子**：**`6840..=6851`**（12 颗；`2140..=6751` 均已查看，禁止复用；原型预检仅使用独立设计种子 `9200..=9205`）。
- 主线与参照：`Mode::SpikingBinary` 为唯一主线验收口径；`Mode::SparseScalar` 仅作同种子对照单独报告。
- 核心跃迁：终结“每多一阶就暴力枚举 `O(C^k)` / 手写专用 Zone”的模式。新增固定槽位预算的**残差驱动按需稀疏招募区 `ResidualRecruitZone`**，**直接接入 Stage 6.0 规划器 `plan_stream_action`**，同时击穿两道历史 3 阶墙：
  1. `XOR3(a(t-1), a(t-3), a(t-5))`（Stage 5.0 动作 3 阶墙）；
  2. `XOR(s1(t-1), s2(t-1), a_bit(t-1))`（Stage 5.3 跨通道 3 阶墙）与**同时双钥匙锁 `key0 & key1 & a2 → chest (+1)`**（Stage 6.0 3 阶前置条件墙）；
  3. 验证 **32 路与 64 路大流**下已解释通道**严格零招募**、**2 阶奥卡姆静默 `0.0000`** 与**空世界零假阳性 `0.0000`**。

---

## 1. 机制设计（[recruit.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/recruit.rs) + [zone.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/zone.rs) + [lib.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/lib.rs)）

1. **轻量 1 阶残差监测（每通道 `O(C + L)`，绝不 `O(C^3)`）**：
   - 复用 [zone.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/zone.rs) 的 `world_pred`（6-bit 稀疏历史 + `0.96/0.04` 慢 `base_p`）、单滞后动作 `H_act(1..=max_a_lag)` 与单滞后跨通道中继 `H_state(src != ch, ls=1)`；
   - 预热后（`t >= 80` 追踪正事件残差 `pos_err_ema`，`t >= 200` 才开放招募），仅当通道满足 `(be1 >= 0.08 || (pos_cnt >= 5 && pos_err_ema >= 0.14))`、且未被外部低阶区（`stream_cross / stream_conj` 已成熟 `brier_ema < 0.04`）或自身已成熟槽位解释时，才按需分配候选槽。
   - **恒定/周期/纯中继/纯单滞后动作通道：招募数严格 `0`**；一旦某 3 阶槽位成熟且 `brier_ema < 0.04`，自动释放其余探索槽位停止招募；扫完一轮无果的纯噪声通道进入静默（仅在已成熟槽位发生撤回后才重置队列重新探索）。

2. **固定预算稀疏候选池（每未解释通道上限 `max_slots`，默认 `24`）**：
   - 支持两类 3 阶稀疏脉冲 `CoincMap`（复用 `zone.rs::CoincMap`，扩展 `new_init(..., init_p = base_p)` 消除稀有 `AND3` 初态 `0.50` 假负分！）与**零改动**二阶 `AuthorityGate(2)`：
     - `SStateAct(s1, s2, la=0)`：`4 * na` 类（`lr = 0.22`，预热 `64` 拍，剪枝期 `160` 拍）；
     - `ActActAct(l1, l2, l3)`：`na^3` 类（`lr = 0.24`，预热 `160` 拍，剪枝期 `420` 拍；仅当 `max_a_lag >= 3 && na <= 4` 时生成）。
   - **双轨招募策略**：正事件 `>= 8` 次时先对 `co_on[src] = EMA(src | y==1)` 前 5 源做一次共现优先突击（`64` 路 `1,953` 对中首轮即命中稀疏 `AND3`！）；其余槽位按种子洗牌的无放回游标顺序覆盖（零重复浪费，跳过零翻转常量源）。
   - **严格 2 阶奥卡姆自备替代假说**：每个 3 阶槽自带 3 张低阶成对子表 `(p12, p13, p23)` 及 Brier EMA；`AuthorityGate(2)` 竞争 `min(H_1way, p12, p13, p23)`，确保任何 1 阶或 **2 阶**（如 `XOR(s, a)`、`XOR(a1, a2)`）均被更快的成对子表解释掉，3 阶权威严格 **`0.0000`**。
   - **剪枝回收与撤回审计**：到期（`age >= prune_age`）且 `auth < 0.10 && wins <= losses + 1 && brier_ema >= last_be * 0.82` 的无效槽立即回收腾位；回收前将 `gate.retractions` 累加进通道 `retractions` 计数器（断线/改线可审计）。

3. **无缝接入统一 `Agent` 与 Stage 6.0 规划器**：
   - `CoreConfig::use_stream_recruit: bool`（`#[serde(default)]`，默认 `false` 显式 opt-in）。
   - `plan_stream_action` 新增 `PlanEdge::RecruitSSA(s1, s2)`（仅 6 行，位于 `Cross` 之前，因 3 阶仅在 2 阶失败时成熟），把 `s1, s2` 一并纳入祖先闭包并做精确 4 项多线性期望展开。
   - 新增只读接口 `Agent::stream_recruit()`、`query_recruit_ssa(ch, s1, s2, a_now)`、`query_recruit_ssa_from`、`query_recruit_aaa(ch, l1, l2, l3, a_now)`、`best_slot`、`channel_recruits`、`channel_retractions`；`stream_max_auth()` 同步纳入外部通道 `0..K` 的 `stream_recruit` 最大权威。

---

## 2. 修改边界与行数上限

- 新增 `crates/isla-core/src/recruit.rs`（**`≤ 155` 行**）；仅微调 `zone.rs`（`924 → ≤ 948` 行）与 `lib.rs`（`764 → ≤ 792` 行）；`isla-core` 总行数 **`≤ 4,965`** 行；全仓仅 **1 个 `pub struct Agent`**。
- **零字节改动**：`graph.rs (897)`、`events.rs (223)`、`percept.rs (476)`、`agency.rs (531)`、`stream.rs (344)`、`vision.rs (591 → 617)` 与全部历史 bench `stage36..stage61.rs`。
- 新增 `crates/isla-bench/src/stage62.rs` 并在 `main.rs` 注册 `stage62`；在 `recruit.rs` 添加双模式不变量单测（无动作零更新、非法输入零变异、只读查询零变异、检查点逐字节一致）。

---

## 3. 冻结验收门（全新未见确认种子 `6840..=6851`，5 项确认门 + 2 项下一代诊断墙探针）

1. **`S62_3way_walls_and_2way_occam`（击穿 `XOR3(1,3,5)` 与 `XOR(s1,s2,a)` 墙 + 独立 2 阶奥卡姆静默 + 闭环 + 剪线）**：
   - 8 路匿名流（4 动作，`max_lag = 5`，`use_stream_cross = false`、`use_stream_conj = false` 独立考验 `ResidualRecruitZone` 自身 2 阶奥卡姆！`2,800` 拍）：`0: ext0 (r50)`、`1: ext1 (r50)`、`2: XOR(0, 1, a_bit)`、`3: XOR3(a1, a3, a5)`、`4: AND3(0, 1, a==2)`、`5: 2way_XOR(0, a_bit)`、`6: pure_relay = ch0(t-1)`、`7: pure_act = (a_{t-1}==1)`。
   - 检查：`ch2` 最佳为 `SSA(0,1) >= 0.70`、`ch3` 最佳为 `AAA(1,3,5) >= 0.70`、`ch4` 最佳为 `SSA(0,1) >= 0.70`；2 阶 `ch5 <= 0.10`（纯靠自备 2 阶子表奥卡姆静默！）；已解释 `ch6 / ch7` **招募数均为 `0`** 且权威 `<= 0.10`；噪声 `ch0 / ch1 <= 0.10`；闭环控制 `ch2`（`300` 拍 `ε=0.10`）`>= 0.80` vs 随机 `≈ 0.50`；随后 `ch2` 剪线（`400` 拍）`post < 0.30 && ret >= 1`；无招募消融 `ch2/ch3/ch4` 上 `stream` 均 `<= 0.10`（`12/12`）。
   - **通过标准**：`≥ 11/12` 且消融 `12/12`、已解释零招募 `12/12`。

2. **`S62_2key_simultaneous_lock_plan`（击穿 `S60_3way_precond_wall_probe`：纯效用驱动双钥匙多步闭环规划）**：
   - 6 路匿名流（4 动作，`max_lag = 2`，`stream + stream_cross + stream_recruit + stream_goal`，`2,200` 拍探索）：`0: key0 (a0 锁存)`、`1: key1 (a1 锁存)`、`2: chest (key0 & key1 & a2 → +1.0 效用并重置 0/1)`、`3: pure_toggle (a3)`、`4: rand50`、`5: relay(4)`。
   - 纯 `Agent` 蒙眼闭环 `step_multimodal` 评估（`300` 拍，`learn=false`，`depth=3`）：
     - `recruit` 习得 `ch2` `SSA(0,1) >= 0.70`，`goal(2) >= 0.70`，`ch3/4/5` 招募权威 `<= 0.10`；
     - **`rate_full >= 0.25`**（理论上限 `0.333`）且 **`rate_full >= rate_norecruit + 0.10`**（对比同种子 `use_stream_recruit=false` 成对消融！）且 **`rate_full >= rate_d1 + 0.12`**（对比 `depth=1` 消融！）。
   - **通过标准**：`≥ 11/12`。

3. **`S62_large_stream_32_64_scaling`（32 路全扫 + 64 路共现优先扩展 + 32 路空世界零假阳性）**：
   - (a) **32 路流**（`max_slots = 24` vs 暴力 `465` 对小 **`20×`**，`5,400` 拍）：`0..7` 常量/周期 `2..5`、`8..15` 纯中继、`16..23` 纯单滞后动作（共 `24` 路已解释）、`24` 2 阶 `XOR(25, a_bit)`、`25..28` `rand50`、`29` `AND3(25, 26, a==2)`、`30` `XOR(27, 28, a_bit)`、`31` `XOR3(a1, a3, a5)`：
     - `0..23` 总招募数 **`== 0`**；`ch24 (2-way) <= 0.10`；`ch25..28 (noise) <= 0.10`；`ch29 / ch30 / ch31` 均 **`>= 0.70`**（`≥ 11/12`）。
   - (b) **64 路流**（`max_slots = 24` vs 暴力 `1,953` 对小 **`81×`**，`2,000` 拍，`60` 路已解释 + `2` 路 `rand50` + `1` 路 `AND3(60, 61, a==2)` + `1` 路 `2way_XOR(60, a_bit)`）：
     - `0..59` 总招募数 **`== 0`**；`AND3 >= 0.70`；`2way / noise <= 0.10`（`≥ 11/12`）。
   - (c) **32 路纯空世界**（`2,400` 拍，`24` 已解释 + `8` 随机）：最大权威 **`<= 0.10`**（`12/12`）。

4. **`S62_ro_ckpt_all_10_zones`（全 10 区 + 7 动作学习器同开只读与检查点逐字节一致）**：
   - 非法输入零变异、`prev_action=None` 全部 7 个动作计数严格为 `0`、只读查询零变异、跨部分/完全缺测与 `reconnect_multimodal` 检查点逐字节一致（**`12/12`**）。

5. **`S62_core_regression`（零退化抽检，`6840..=6851`）**：
   - `no_body 12/12 (0.0000)`、`cross >= 10/12`、`arcade_wb >= 0.45`（含同种子 `tool=false` 持平检查），加 `verify` 14 环境双模式检查点。

6. **两项下一代显式诊断墙探针（`ExpectedWall`）**：
   - **`S62_4way_xor_wall_probe`**：4 阶 `XOR(ext0, ext1, ext2, a_bit)` → 预期严格 `≈ 0.0000`（超出最大 3 阶招募目数）。
   - **`S62_lag2_ssa_wall_probe`**：滞后 2 拍 3 阶 `XOR(ext0(t-2), ext1(t-2), a_bit(t-1))` → 预期严格 `≈ 0.0000`（当前 `SSA` 候选生成器限于 `ls=1, la=1`）。

---

## 4. 停止条件、诚实声明与回退线

- 任何门 `FAIL` 均如实封板提交并打 tag **`stage6-2-v1`**（不改阈值、不挑种子）；至多允许 1 轮基于因果诊断的 `v2`（全新种子 `6940..=6951`）。
- *诚实命名*：`ResidualRecruitZone` 为工程上的固定预算残差触发稀疏候选池与剪枝回收机制（不宣称为生物突触发生等价或无界阶数通用发现）；主观体验仍作开放问题；内生节律仍报告 `UnavailableNoLocalCycle`。
- 完整回退线：`git reset --hard stage6-1-v2`（commit `47ee7ce`）。

---

## 5. 运行前修订（Pre-run Amendment，未编译/未运行任何 `6840..=6851` 种子）

在首次编译与运行 `6840..=6851` 之前，基于 `step_2key` 马尔可夫平稳分布与 64 路共现分布的纯代数核对，冻结以下 3 处实现细节（**验收门、阈值、种子 `6840..=6851` 与行数上限零改动**）：
1. **外部已解释掩码 `ext_solved`**：由单一 `brier_ema < 0.04` 收紧为 `brier_ema < 0.02 && expected_err() < 0.08`。原因：在 `step_2key`（`π=(0.2,0.2,0.2,0.4), P(chest=1)=0.10`）中，仅看单钥匙的部分 2 阶边 `stream_cross(k0, a)` 精确贝叶斯 Brier 为 `0.15 × 2/9 = 0.0333 < 0.04`（且 `GATE_BRIER_ALPHA=0.05` 在 `a!=2` 空档期衰减更快），但其在可辨试次上的失误率 `expected_err ≈ 0.364 >> 0.08`；收紧后仍屏蔽确定性 1/2 阶通道（`expected_err < 0.02`），不再误杀稀疏 3 阶 `AND3` 招募槽。
2. **共现优先统计 `co_on`**：由初值 `0.50` 的固定 `α=0.10` EMA 改为无偏在线均值（`co_on` 初值 `0`，`α = 1 / min(pos_cnt, 25)`，正事件 `pos_cnt >= 12` 触发一次 top-5 突击），消除 64 路中 5 条同相位低基率周期通道（`base_p=0.20`）在 `pos_cnt=8` 时因 `0.50` 初值偏置挤占全部 top-5 槽位的偏差。
3. **残差监测预热窗**：`pos_err` 于 `obs_ticks >= 120` 累计、招募/剪枝维护于 `obs_ticks >= 220`（每 `20` 拍）启动（在设计种子 `9200..=9211` 的 228 条周期通道上 `worst_be=0.0070 < 0.08, worst_pe=0.0167 < 0.14`）。
4. **只读 API 对齐**：补齐 `ResidualRecruitZone::query_aaa(ch, l1, l2, l3, a_now)` 及双模式单测覆盖。
