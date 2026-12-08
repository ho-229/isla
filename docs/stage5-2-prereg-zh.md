# Stage 5.2 预注册方案（已冻结）：Part 1 诊断定点修复 + Part 2 抽象流多模态统一接入 `Agent`

- 日期：2026-12-08
- 状态：**已冻结**（先冻结提交，后改 Rust 代码）
- 回退基线：commit `bc6b407`（tag `stage5-1-v2`，`6040..=6051`，`2/5 PASS` SB / `3/5 PASS` SS）；历史基线 `stage5-1-v1`（`7d45747`）、`stage5-0-v2`（`e5651cf`）均保持不动。
- **全新未见确认种子**：**`6140..=6151`**（12 颗；`2140..=6051` 均已查看，禁止复用）
- 主线与参照：`Mode::SpikingBinary` 为唯一主线验收口径；`Mode::SparseScalar` 仅作同种子对照单独报告。
- 诊断依据（均在已查看种子 `6040..=6051` 上只读验证）：
  - `arcade_wb` 同种子消融：`use_tool_zone=false` **`0.5017`** vs `true` **`0.4000`（`-10.17pp`，9/12 受损）** — 确认是球拍贴墙右移时 `comp` 含墙导致 `rigid=false`、误把球拍自身像素 `P1` 标为 `detached=1` 的真实 bug。
  - `weld_shift`（`0.99 → 0.37`）：`step=0` 触发 `L=1`，`step=1` 跨 `min_gap=2` 正确跟踪到 `(8,4)`，`step=2` 因峰值暂留 `(7,4)`（`self_pos == prev_self`）跳过了连动检查。
  - `birth_touch`（`post_detach=0.00`）：`s=1..2` 纯右推期 `pk` 合理落在 `(6,5)`（`0.75`）而 `(5,5)` 持有 `0.25`；`s=3` 撤离时 `peak_left=false`，`agency.rs:324` 未检查源格 `pre_belief_at(x, y) > 0.08`。

---

## 1. 两部分修改（仍保持全仓唯一 `pub struct Agent`）

### Part 1：3 处极简因果修复（零阈值放宽）
1. **修复球拍贴墙误标 `detached`（[stream.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/stream.rs)）**：
   - 簇内撤离判定 `curr[qi] == 1 && !rigid` 增加 **`&& self.idx(px + ox + dx, py + oy + dy).is_some_and(|ni| curr[ni] == 0)`**，确保只有“真正留在原地且沿运动方向前格已空出”的像素才标为 `detached=1`（刚性球拍内格 `P1+d = P2` 为 `1`，永不误标）。
2. **修复 `weld_shift` 峰值暂留漏检（[stream.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/stream.rs)）**：
   - 刚性连动反证改用已习得的动作预测方向 `self_dir = (sdx, sdy)`（在 `prev_self` 的前格 `curr[pi + d] == 1` 确认发生位移的前提下），即使 `belief_peak` 短暂留在 `prev_self` 也能在 `step=2` 触发第 2 次 CUSUM 损失完成 `Tool → Body` 撤回。
3. **撤离第 1 拍后验平局消歧（[agency.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/agency.rs)）**：
   - 行 324 增加 `|| (delta > 0.25 && self.pre_belief_at(x, y) > 0.08)`：若源格 `(x, y)` 在动作前本就持有真实后验信念（`> 0.08`），且执行了令 `world_local` 惊讶的精确指令位移（`es < 0.5, delta > 0.25`），立即获得 `+0.85` 似然更新（`no_body` 中 `pre_belief` 恒为 `0`，严格零影响）。

### Part 2：抽象流多模态统一接入 `Agent`（[lib.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/lib.rs)）
4. **`CoreConfig` 向后兼容配置项**（全部 `#[serde(default)]`）：
   - `stream_channels: u16`（默认 `0` — 纯 2D 任务**零**内存/CPU 开销）；
   - `stream_max_lag: u8`（默认 `6`，`stream_channels > 0` 时校验 `1..=16`）；
   - `use_stream_conj: bool`（默认 `true`，单开关可消融 `ConjunctiveDelayZone`）。
5. **统一 `Agent` 拥有 `stream: Option<ChannelAgency>` 与 `stream_conj: Option<ConjunctiveDelayZone>`**：
   - 保持既有 `step(input, learn)` 与 `reconnect(opening)` 签名 **100% 不变**；
   - 新增 **`step_multimodal(input, stream_obs: Option<&[u8]>, learn)`** 与 **`reconnect_multimodal(opening: Option<SensoryInput>, stream_opening: Option<&[u8]>)`**（原子输入校验，非法长度/非二值输入零状态变异）：
     - `(Some(frame), Some(stream))`：**同步多模态**（2D 视网膜 + 匿名抽象流共享同一 `tick`、同一已执行 `prev_action`、同一 `SelfMonitor` 与检查点生命周期）；
     - `(Some(frame), None)`：**部分模态缺测**（仅清空抽象流延迟连续性，绝不破坏 2D 身体追踪或跨空档虚构责任）；
     - `(None, Some(stream))`：**纯非 2D 蒙眼模式**（仅清空 2D 连续性；复用同一 `Agent`、`SelfMonitor` 与 `VerifyMode::Disagreement` 主动分歧查证，记入同一 `verify_ticks / verify_effort / verify_distinguishable / verify_equal_ties` 账本）；
     - `(None, None)`：完全缺测（清空全部模态并递增 `missing_ticks`）。
   - 只读访问与查询（`&self` 零变异）：`stream()`, `stream_conj()`, `query_stream_disagreement(action)`, `stream_max_auth()`。

---

## 2. 修改边界与行数上限

- 仅允许修改 `isla-core` 中的 **`stream.rs`（`319 → ≤ 342` 行）**、**`agency.rs`（`531 → ≤ 536` 行）** 与 **`lib.rs`（`657 → ≤ 735` 行）**；`isla-core` 总行数 `≤ 4,515` 行；全仓仅 **1 个 `pub struct Agent`**。
- **零字节改动**：`graph.rs (897)`、`events.rs (223)`、`percept.rs (476)`、`vision.rs (591)`、`zone.rs (715)` 及所有历史 bench `stage36/40/41/50/51.rs`。
- 新增 `crates/isla-bench/src/stage52.rs` 并在 `main.rs` 注册 `stage52`；在 `lib.rs` 增加多模态原子校验、部分缺测与检查点单测。

---

## 3. 冻结验收门（全新未见确认种子 `6140..=6151`，5 项确认门 + 1 项跨模态墙探针）

1. **`S52_multimodal_2d_plus_stream`（同一 `Agent` 同步学 2D 身体 + 单滞后流 + 合取流）**：
   - `16×10` 2D 移动身体（`rot90` 奇数种子）**同步**接收 8 路匿名抽象通道（`2,400` 拍，4 动作，`max_lag=6`）：`direct_set`、`lag3`、`xor_1_4`、`eq_2_5`、`blink_p4`、`rand25`、`rand50`、`relay`。
   - 检查：2D `body_auth >= 0.70`；单滞后 `set >= 0.70, lag3 >= 0.70` 且合取奥卡姆静默 `occam_max <= 0.10`；合取 `xor_1_4` 最佳对 `(1,4)` 且 `>= 0.70`、`eq_2_5` 最佳对 `(2,5)` 且 `>= 0.70`、错滞后对 `<= 0.10`；4 路干扰全 `<= 0.10`；同种子 `use_stream_conj=false` 消融 `xor/eq <= 0.10`（`12/12`）；独立 `no_body + null_stream` 联合空世界 2D 与流均 `<= 0.10`（`12/12`）。
   - **通过标准**：`≥ 11/12`，且联合空世界 `12/12`、合取消融 `12/12`。

2. **`S52_partial_dropout_and_blindfold`（部分模态缺测隔离 + 统一 `Agent` 纯非 2D 蒙眼查证与剪线）**：
   - **(a) 部分流缺测**：2D + 流运行中插入周期性 `stream=None` 空档，2D `body_auth >= 0.70` 不受扰动，且对仅在空档前后凑巧对齐的伪流通道保持 `<= 0.10`（`12/12`）。
   - **(b) 纯非 2D 蒙眼模式（`frame=None, stream=Some`）**：同一 `Agent` 学会 `direct_set / toggle / lag4`（`>= 0.70`）、拒绝随机/周期干扰（`<= 0.10`）；动作重映射后由 `Agent` 自身 `VerifyMode::Disagreement` 触发主动查证（`verify_ticks > 0`，撤回步数 `mean(k_dis) < mean(k_rnd)`）并重新交还（`>= 0.70`）；随后剪线撤回（`< 0.30, ret >= 1`）。
   - **通过标准**：`≥ 11/12` 达标，且空档零幽灵 `12/12`，`mean(k_dis) < mean(k_rnd)`。

3. **`S52_wall2_and_ident_fixed`（Part 1 定点修复复验：身体/工具双向可辨性 + 墙 2 对照）**：
   - **(a) `body_vs_tool_ident`**：沿用 `S51` 全部原阈值 — `weld_2x1 12/12 (body>=0.70, tool<=0.10)`、`birth_touch push_only 12/12 (<=0.10) -> post_detach >= 11/12 (>=0.70)`、`weld_shift Tool→Body >= 11/12 (pre>=0.70, post<0.30, ret>=1, body>=0.70)`。
   - **(b) `indirect_tool_2d_bidir`**：沿用 `S40/S51` 原阈值（`>= 11/12`，`null 12/12`，且 `hijack_bidir < hijack_oneway`）。

4. **`S52_ro_ckpt_multimodal`（全区开启只读查询与检查点字节一致）**：
   - `2D agency + tool + wm_zone + episodic + cost_gate + stream + stream_conj` 全开：`prev_action=None` 全部 4 个学习器 `action_updates == 0`；非法流输入零变异；只读查询零变异；跨部分缺测（`frame=None, stream=Some` 与 `frame=Some, stream=None`）、完全缺测 `(None, None)` 与 `reconnect_multimodal` 检查点逐字节一致（`12/12`）。

5. **`S52_core_regression_and_pong_parity`（零退化 + Pong 球拍修复因果对照，`6140..=6151`）**：
   - `no_body 12/12 (0.0000)`、`cross >= 10/12`、`arcade WallBottom (use_tool_zone=true) >= 0.45`，**且同种子 `mean(tool=true) >= mean(tool=false) - 0.05`**（直接验证 `-10.2pp` 球拍贴墙 bug 已消除），加 `verify` 14 环境双模式检查点。

6. **`S52_cross_modal_xor_wall_probe`（下一代诊断墙探针 — `ExpectedWall`）**：
   - 通道 `ch_xm = XOR(stream_rand_ext(t-1), action_bit(t-2))`（跨通道外部状态 × 动作合取）：预期当前仅做动作×动作符合的 `ConjunctiveDelayZone` 报告 `≈ 0.0000`（`ExpectedWall`，诚实锚定跨通道/跨模态状态条件合取墙）。

---

## 4. 停止条件与回退线

- 任何门 `FAIL` 均如实封板提交并打 tag **`stage5-2-v1`**（不改阈值、不挑种子）；至多允许 1 轮基于因果诊断的 `v2`（全新种子 `6240..=6251`）。
- 完整回退线：`git reset --hard stage5-1-v2`（commit `bc6b407`）。
