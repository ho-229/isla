# Stage 3.8 预注册方案（已冻结）：分歧驱动主动查证、代价结算、控制权交还与换体迁移（B 部分）

- 日期：2026-12-08
- 状态：**已冻结**（先冻结提交，后改代码；对应路线 **A → B** 中的 **B 部分**）
- 回退基线：commit `7990b13`（tag `stage3-7-v2`，`4840..=4851`，`11/11 PASS`；历史阶段判定全部保持不动）
- **全新未见确认种子**：**`4940..=4951`**（12 颗；`2140..=4851` 均已查看，禁止复用）
- 声称边界：本阶段研究**功能上的自我监测、主动查证与协调**，主观体验另作开放问题，不宣称生物等价。主线为 `Mode::SpikingBinary`（1-bit 稀疏脉冲），`Mode::SparseScalar` 仅作参照分别报告。

---

## 1. 因果链与竞争解释

- **当前短板（`stage3-7-v2`）**：
  1. 遇到不确定性（`ContextState::Unknown` / `graph.is_paused()` / 二阶 `volatility` 突增）时，[lib.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/lib.rs) 仍退回盲目 `50%` 随机按键（`eps_num = 500`），无法挑出能让竞争解释产生不同预测的试探动作；
  2. 缺少独立账本区分**主动自选查证样本**与**被动观察/正常任务样本**、可分辨事件与平手事件，也未结算查证消耗的真实时间、努力与效用代价；
  3. [agency.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/agency.rs) 在远距重锚到新候选对象（换体）时直接继承旧主体的 `local_auth = 1.0`，未把旧动作规律 `K(a)` 视为对新来源的**可撤回试探预测**；且原主体冻结断连在空地时不会发出 `STAY` 反证，导致 `local_auth` 长期滞留 `1.0`。
- **竞争解释与区分观测**：
  - **H1（真正的分歧驱动主动查证与交还）**：在部分重映射（`Identity ↔ FlipX`，`Up/Down` 同预测、`Left/Right` 分歧）与漂移歧义下，`Disagreement` 显著提高信息动作比例（胜 `RandomOnly` 与 `Disabled`），证据充分后交还控制权（`verify_handbacks ≥ 1`）；在正常无变化对局中查证占比极低（`≤ 5%`），避免 `Always` 过度查证的分数与努力代价。
  - **H2（只是多随机乱按）**：若收益仅来自多探索，`Disagreement` 与 `RandomOnly` 的信息动作比例无差异，且在正常对局上会付出类似 `Always` 的代价。
  - **H3（换体只是重新盲学或盲目继承假自体）**：若未真正复用旧 `K(a)`，同规则换体在确认速度与初始预测准确率上不会胜过零基础 `fresh_scratch`；若盲目继承旧信任，则断连后的自主反弹诱饵会造成高 `false_auth_2h`。

---

## 2. 精确机制改动（`graph.rs / zone.rs / events.rs / vision.rs` **0 字节改动**）

### 改动 1：证据来源与代价账本 + 迁移重置（[percept.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/percept.rs)）
- `AuthorityGate` 新增 `pub transfer_proposals: u64` 与 `reset_for_transfer(&mut self)`：保留已学经验误差率 `(err_m, var_m, cnt_m)`，仅将认知样本 `(win_m, loss_m, cusum)` 归零（`authority → 0.0`，通过 `update_latch` 如实记撤权），迫使新候选来源通过实际执行动作与感觉后果自行确认。
- `SelfMonitor` 扩展持久化账本（零 host 历史表）：
  - `verify_ticks`、`verify_episodes`、`verify_handbacks`、`verify_aborts`
  - `verify_distinguishable`、`verify_equal_ties`、`verify_self_sampled_wins`（与 `passive_wins` / `active_wins` 严格分开）
  - `verify_effort`、`verify_utility`（在下一拍真实结果到达时按执行动作的真实 `effort / utility` 结算）

### 改动 2：只读世界先验查询、可撤回远距换体与冻结断连撤权（[agency.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/agency.rs)）
- 新增严格只读 `query_world_at_peak(&self) -> [f32; 9]`：读取 `belief_peak()` 处的 `world_local` 预测并叠加局部惯性 / `vel_x, vel_y`（`vel_age ≤ 48`）/ `STAY` 先验（若无峰值则返回 `STAY = 1.0`）。
- 远距重锚可撤回迁移：记录 `last_anchor: Option<(i32, i32)>`（`any_pos_vis` 时更新）；当 `reanchor` 跳至距离 `> 3` 格的新位置时，**保留 `self_local` 权重 `K(a)` 作为先验预测**，并调用 `local_gate.reset_for_transfer()`（计 `transfer_proposals += 1`），防止 1 帧巧合诱饵继承旧主体 `1.0` 信任。
- 冻结断连反证：当 `!occluded && k_dir != (0, 0)` 且前方相邻格 `open_ahead`（屏内且 `curr[px+dx, py+dy] == 0`，排除撞墙/贴边）时累计 `stale_peak`；达到 `stale_lim` 且无重锚候选与 `gate_sample` 时，向 `local_gate` 提交真实的 `STAY` 矛盾（`es = 1.0, ew = 0.0`），令断连冻结主体在 `2–3` 次间隔采样后干净撤权 `< 0.30`。

### 改动 3：分歧驱动主动查证、预算中止与交还（[lib.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/lib.rs)）
- `AuthoritySource` 新增 `Verification`；`CoreConfig` 新增 `#[serde(default)] pub verify_mode: VerifyMode`（`Disagreement` [默认] / `RandomOnly` / `Disabled` / `Always` [过度查证对照]）。
- 新增严格只读 `Agent::query_disagreement(&self, candidate: u16) -> Result<f32, CoreError>`：
  - **多槽上下文分歧**（复用 `&self` `SparseGraph::predict_slot`）：`d_slot = max_{s1 < s2} sum_i |p_{s1}(a)_i - p_{s2}(a)_i|`；
  - **双通路自体分歧**（`query_local(a)` vs `query_world_at_peak()`）：`d_agency = ps[d] * (1.0 - pw[d])`（当候选动作预测与当前漂移/静止一致时严格趋近 `0`，与漂移正交/反向时趋近 `1`）；
  - 当 `num_slots >= 2` 且处于上下文不确定（`Unknown || paused`）时以 `d_slot` 为主（`2.0 * d_slot + 0.1 * d_agency`），否则以 `d_agency + 0.5 * d_slot` 为主。
- **零浪费覆盖与滞回交还/预算中止**：
  - 仅在 `slot_unc`（`Unknown || paused`）、`ag_vol`（`local_gate.volatility() >= 0.45`）或 `post_ret`（`!sf && retractions > 0 && distinguishable > 0`）且 `verify_cooldown == 0` 时进入 `verifying`（`verify_episodes += 1`）；
  - 正常任务最优动作 `best_a` 若本身已具分辨力（`disagree(best_a) >= 0.50 * max_d`），**不打断任务执行**；仅当 `best_a` 与替代解释混淆（`< 0.50 * max_d`）时，才切入 `Verification` 选择最大分歧动作（带轻微新鲜度惩罚避免连续死按同一键/撞同一墙；若 `slot_unc && num_slots < 2` 尚无第二槽，则交替试探高 `d_agency` 动作以覆盖各键）；
  - 证据充分（`sf && context != Unknown && !paused && vol < 0.25 && local_auth >= 0.65`）时立刻交还控制权（`verify_handbacks += 1`，短冷却 `4 * base_hold`）；
  - 达到预算上限（`12 * base_hold` 拍）仍未确认（如断连后无可控对象）则中止查证（`verify_aborts += 1`），进入长冷却 `48 * base_hold` 拍，避免无限过度查证。

---

## 3. 冻结验收门（15 项，全新未见种子 `4940..=4951`）

### 新增 B 部分功能自我专用门（4 项）
1. **`S38_active_verify_remap`**（部分重映射 `Identity ↔ FlipX`，`Up/Down` 同预测、`Left/Right` 分歧）：
   - 在 `Unknown/paused` 且目标竖直对齐（`dx = 0`，任务动作 `Up/Down` 混淆）的 `A2` 切回段中：
     - `Disagreement` 的 `Left/Right` 信息动作占比均值 **`≥ 0.80`**，且较同种子 `RandomOnly` 高出 **`≥ +0.20`**；
     - `Disagreement` 的 `A2` 重确认率 `a2_ct` 均值严格高于 `Disabled`；
     - 至少 **`≥ 10/12`** 种子记录 `verify_handbacks ≥ 1` 且 `verify_distinguishable > 0`（同期报告 `Always`、`verify_self_sampled_wins`、`verify_equal_ties`、`verify_effort`）。
2. **`S38_drift_verify_cost`**（漂移歧义分辨 + 正常对局过度查证代价）：
   - **(a) 漂移歧义（`12/12`）**：面对向右漂移 `(1, 0)` 对象时，只读 `query_disagreement` 对正交/反向键严格高于 `Right` 键，且实时 `Disagreement` 查证的非漂移占比均值 **`≥ 0.90`**、严格高于 `RandomOnly`；
   - **(b) 正常对局代价**（无突变 `AsyncShapeGrid BarPair Identity`）：`Disagreement` 保持 `verify_frac ≤ 0.05`、`prec_2h ≥ 0.85` 达 **`≥ 10/12`**，且严格优于 `Always` 过度查证对照（`Always` `verify_frac ≥ 0.35` 且均值 `net_2h` 更低、`verify_effort` 更高）。
3. **`S38_body_transfer`**（**`≥ 10/12`** 种子通过全部 3 项子条件，经由唯一 `Agent`）：
   - **(a) 同规则换体（`Body A → Body B` 复用旧 `K(a)`）**：`2h true_B ≥ 0.85`、`wrong_A ≤ 0.05`、`end_auth_B ≥ 0.70`、`transfer_proposals ≥ 1`；全种子均值上，迁移后前 20 拍预测准确率 **`> fresh_scratch`** 且锚定后确认拍数 **`< fresh_scratch`**（并如实报告总确认拍数）；
   - **(b) 旋转规则换体（`Body A [rot] → Body B [rot+1]` 推翻并重学）**：`retractions ≥ 1`、`2h true_B ≥ 0.80`、`end_auth_B ≥ 0.70`；
   - **(c) 断连冻结 + 自主反弹诱饵（无可控对象）**：`retractions ≥ 1`、`end_auth < 0.30`、`2h false_auth ≤ 0.15`、`verify_aborts ≥ 1`、`s2 verify_frac ≤ 0.30`。
4. **`S38_passive_continue`**（**`≥ 11/12`**，无可控对象时继续观察学习外部世界）：
   - 零主体 `16×10` 对角反弹球（`4,096` 拍）：`max_local_auth ≤ 0.10`、`max_ego_auth ≤ 0.10`、`verify_ticks == 0`，且 `ext_graph` 正常成熟 **`end_ext_auth ≥ 0.70`**、后半程反弹预测率 **`≥ 0.85`**（同期如实报告“先控体后断连”变体）。

### 既有全部 11 项 Stage 3.7 v2 门（阈值逐字不变，零放宽）
5–15：`S38_noise_vs_shift (12/12)`、`S38_calibration (12/12)`、`S38_l3_revoke (≥11/12)`、`S38_agent_no_body (12/12)`、`S38_agent_cross (≥11/12)`、`S38_agent_first_person (≥11/12)`、`S38_agent_offscreen (≥11/12)`、`S38_agent_async (5/5 ≥10/12)`、`S38_agent_grid_rot (12/12 zw, ≥10/12 diff)`、`S38_agent_arcade (wb ≥ 0.50, pad ≥ 0.75, bfp ≤ 0.10 + 报告 verify_frac 代价)`、`S38_ro_ckpt (12/12，含 query_disagreement 只读不变性与中途存档)`。

- **工程边界**：`agency.rs ≤ 525` 行；`isla-core ≤ 3,800` 行；仅 **1 个 `pub struct Agent`**；`graph.rs / zone.rs / events.rs / vision.rs` **0 字节改动**；`0` 警告、全单测通过、`VERIFY_OK`。
- **停止条件**：仅当出现明确可定位缺陷时允许最多 1 轮 `v2`（须新冻结预注册与未见种子），否则如实封板并准备转入 **C 部分（多区域脉冲耦合重构）**。
