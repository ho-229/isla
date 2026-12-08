# Stage 5.3 预注册方案（已冻结）：击穿两道下一代能力墙 — 事件门控长程工作记忆（墙 3b）与跨通道/跨模态状态×动作合取（墙 4）

- 日期：2026-12-08
- 状态：**已冻结**（先冻结提交，后改 Rust 代码）
- 回退基线：commit `844fecc`（tag `stage5-2-v2`，`6240..=6251`，`4/5 PASS` 双模式，Pong `0.000000` 逐比特持平，`no_body 252/252`），保持不动。
- **全新未见确认种子**：**`6340..=6351`**（12 颗；`2140..=6251` 均已查看，禁止复用；数学预检仅使用独立设计种子 `9000..=9011`）
- 主线与参照：`Mode::SpikingBinary` 为唯一主线验收口径；`Mode::SparseScalar` 仅作同种子对照单独报告。
- 设计原则：保持极简、单职责、可直接只读检查、单开关可消融；全仓仍仅 **1 个 `pub struct Agent`**。

---

## 1. 两个新增可解释机制（均接入统一 `Agent`）

1. **事件门控长程工作记忆 `ContextMemoryZone::with_event_gate`（[zone.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/zone.rs) + [vision.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/vision.rs) + [lib.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/lib.rs) — 专打墙 3b：`65..160` 拍空白延迟）**：
   - `ContextMemoryZone` 新增 `#[serde(default)] event_gated: bool`（`new()` 默认 `false` 保持既有被动衰减语义不变；`with_event_gate(bool)` 显式开启）。
   - 开启后：非空线索到达时前馈侧抑制立即覆写锁定（支持中局换线索）；全 `0` 空白延迟期双稳态循环保持激活不衰减（突破 `γ=0.975, θ=0.25` 约 `54` 拍被动衰减窗）；`missing()` / `reconnect()` 立即清零。
   - `CoreConfig::wm_event_gated: bool`（`#[serde(default = "default_true")]`，默认 `true`，单开关可消融回被动衰减）。
   - *诚实命名与局限*：工程上为事件触发覆写的双稳态保持锁存区（不宣称生物前额叶门控等价性）；因采用自底向上“任意非空地标即覆写”策略，对延迟期插入的**无关新奇干扰地标**没有选择性过滤（由下述 `S53_distractor_wm_wall_probe` 诚实记录为下一代墙）。

2. **跨通道/跨模态状态×动作合取区 `CrossChannelConjZone`（[zone.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/zone.rs) + [lib.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/lib.rs) — 专打墙 4：`XOR(ext_ch(t-1), a_bit(t-2)) = 0.0000`）**：
   - 复用 [zone.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/zone.rs) 既有的互不相交稀疏脉冲 `CoincMap`（`2 * na` 格，`CONJ_K = 4`，`lr_c = 0.10`）与**零改动**二阶 `AuthorityGate(2)`，扫描全部 `(src != ch, 1 <= ls <= max_s_lag, 1 <= la <= max_a_lag)` 三元组（**零**硬编码通道号、滞后或逻辑门）。
   - **严格因果奥卡姆替代假说 `H_alt(ch, src, ls, la)`**：每拍结果前从 `{H_world (6-bit 稀疏历史/基率), H_act(ch, 1..=max_a_lag), H_state(ch, all s!=ch, 1..=max_s_lag), p_add = clamp(p_state + p_act - base_p, 0, 1)}` 中选折扣 Brier EMA 最低者，经对称截断 Brier 误差 `min(1.0, 2*(p-y)^2)` 更新 `AuthorityGate(2)`。
   - *性质*：纯单滞后动作通道、纯跨通道状态中继、**乃至其他合取通道的时移派生中继 `NOT(ch_xor(t-1))`** 均由更简单的单变量假说 0 误差解释，保持**严格奥卡姆静默 `0.0000`**；随机/周期/空世界 `0.0000`；仅当存在真实跨通道状态×动作非线性交互时才成熟，并支持只读 `query_cross(ch, src, ls, a_now)` 闭环条件控制与剪线撤回。
   - 由 `CoreConfig::use_stream_cross: bool`（`#[serde(default)]` 默认 `false` 显式 opt-in，零开销影响既有纯 2D / 仅单滞后任务）接入统一 `Agent::step_multimodal` / `reconnect_multimodal` / `missing_stream` / `stream_max_auth()` / `save_bytes` / `load_bytes`。

---

## 2. 修改边界与行数上限

- 仅允许修改 `isla-core` 中的 **`zone.rs`（`715 → ≤ 815` 行）**、**`vision.rs`（`591 → ≤ 596` 行）** 与 **`lib.rs`（`716 → ≤ 745` 行）**；`isla-core` 总行数 `≤ 4,615` 行；全仓仅 **1 个 `pub struct Agent`**。
- **零字节改动**：`graph.rs (897)`、`events.rs (223)`、`percept.rs (476)`、`agency.rs (531)`、`stream.rs (338)` 与全部历史 bench `stage36..stage52.rs`。
- 新增 `crates/isla-bench/src/stage53.rs` 并在 `main.rs` 注册 `stage53`；在 `zone.rs` 扩展事件门控 WM 与 `CrossChannelConjZone` 双模式不变量单测。

---

## 3. 冻结验收门（全新未见确认种子 `6340..=6351`，5 项确认门 + 2 项下一代诊断墙探针）

1. **`S53_event_gated_long_wm`（击穿墙 3b：`65` 拍与 `160` 拍超长空白工作记忆）**：
   - (a) `65` 拍空白延迟 4 房间 1-shot：`event_gated=true` `acc >= 0.85`（对比同种子被动衰减 `wm_event_gated=false` 消融）；
   - (b) `160` 拍超长空白延迟 4 房间 1-shot：`event_gated=true` `acc >= 0.85`（且 `mean(eg) >= mean(passive) + 0.60`）；
   - (c) `40` 拍空白后中局换线索再空白 `40` 拍：按最新线索选择 `acc >= 0.85`；
   - (d) 跨 `reconnect()` 隔离：活跃比特严格为 `0`（`12/12`）。
   - **通过标准**：`≥ 11/12` 满足 (a)(b)(c)、`12/12` 满足 (d)、且 `mean(eg_160) >= mean(passive_160) + 0.60`。

2. **`S53_cross_channel_state_action`（击穿墙 4：统一 `Agent` 内跨通道 `XOR / EQ / noisy XOR` + 派生中继奥卡姆静默 + 消融 + 闭环 + 剪线）**：
   - 同步 2D `16×10` 移动身体 + 11 路匿名流（`0..9` 确认门通道 + `ch10` 为 3 阶诊断墙探针；4 动作，`max_s_lag=2, max_a_lag=4`，`2,400` 拍）：`0: ext_r50`、`1: xm_xor(0, ls=1, la=2)`、`2: xm_eq(0, ls=2, la=1)`、`3: xm_xor(0, ls=1, la=1)`、`4: xm_n10(0, ls=1, la=2, 10% 噪声)`、`5: derived_relay = NOT(ch1(t-1))`、`6: pure_relay = ch9(t-1)`（实现前修订：原 `ch0(t-1)` 会导致 `ch6(t-1) ≡ ch0(t-2)`，使 `(6,1,1)` 与 `ch2` 的真三元组 `(0,2,1)` 逐拍恒等；改为中继独立 iid `ch9` 保持纯跨通道中继检验且无恒等别名）、`7: pure_act_lag2 = (a_{t-2}==1)`、`8: blink_p4`、`9: rand50`、`10: probe_xor3 = XOR(ch0(t-1), ch9(t-1), a_bit(t-1))`。
   - 检查：2D `body_auth >= 0.70`；`ch1` 最佳 `(0,1,2) >= 0.70`、`ch2` 最佳 `(0,2,1) >= 0.70`、`ch3` 最佳 `(0,1,1) >= 0.70`、`ch4` 后半程最佳 `(0,1,2)` 均值 `>= 0.55`；错三元组 `<= 0.10`；奥卡姆静默：`ch5 (derived_relay) / ch6 (pure_relay) / ch7 (pure_act_lag2)` 上 `cross_max <= 0.10`（同时单滞后 `stream()` 正确习得 `ch7 >= 0.70`）；`ch0 / ch8 / ch9` 及独立 8 路联合空世界全 `<= 0.10`（`12/12`）；同种子 `use_stream_cross=false` 消融在 `ch1/ch2/ch3` 上全 `<= 0.10`（`12/12`）；闭环条件控制 `ch3`（`300` 拍，`ε=0.10`，`query_cross`）`>= 0.80` vs 随机 `≈ 0.50`，随后贪婪剪线撤回 `< 0.30 && ret >= 1`。
   - **通过标准**：`≥ 11/12`，且空世界 `12/12`、消融 `12/12`。

3. **`S53_2d_coupled_cross_modal`（真实 2D 空间状态 × 动作跨模态条件开关）**：
   - `16×10` 2D 身体（`rot90` 奇数种子）随机游走，匿名流 `ch0` 实时报告 `ax >= 8`（房间右半区 1-bit 信号，零标签），`ch1 = XOR(ch0(t-1), a_bit(t-1))`（左右半区极性相反的动作开关！），`ch2 = rand50`、`ch3 = blink_p4`（`2,200` 拍）。
   - 检查：2D `body_auth >= 0.70`、`ch1` 最佳 `(0,1,1) >= 0.70`、噪声 `ch2/ch3 <= 0.10`、闭环控制 `ch1 >= 0.80` vs 随机 `≈ 0.50`（跨房间半区动态切换动作极性！）。
   - **通过标准**：`≥ 11/12`。

4. **`S53_ro_ckpt_all_zones`（全部 8 区同步开启只读查询与检查点字节一致）**：
   - `agency + tool + wm_zone[event_gated] + episodic + cost_gate + stream + stream_conj + stream_cross` 全开：非法输入零变异、`prev_action=None` 全部 5 个学习器动作更新全 `0`、只读查询零变异、跨部分/完全缺测与 `reconnect_multimodal` 检查点逐字节一致（`12/12`）。

5. **`S53_core_regression`（零退化抽检，`6340..=6351`）**：
   - `no_body 12/12 (0.0000)`、`cross >= 10/12`、`arcade_wb >= 0.45`（含同种子 `tool=false` 持平检查），加 `verify` 14 环境双模式检查点。

6. **两项下一代显式诊断墙探针（`ExpectedWall`）**：
   - **`S53_distractor_wm_wall_probe`**：`80` 拍空白延迟中在 `t=30` 插入 `1` 拍无关新奇干扰地标 `T4` → 预期自底向上覆写型事件门控 WM 被干扰覆盖（需未来“习得相关性门控 WM”）。
   - **`S53_3way_ssa_wall_probe`**：3 阶 `XOR(ext0(t-1), ext1(t-1), a_bit(t-1))` → 预期成对 `CrossChannelConjZone` 严格 `≈ 0.0000`。

---

## 4. 停止条件与回退线

- 任何门 `FAIL` 均如实封板提交并打 tag **`stage5-3-v1`**（不改阈值、不挑种子）；至多允许 1 轮基于因果诊断的 `v2`（全新种子 `6440..=6451`）。
- 完整回退线：`git reset --hard stage5-2-v2`（commit `844fecc`）。
