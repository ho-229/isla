# Stage 7.1 (`stage7-1-v2`) 预注册（冻结稿）：上升权威前沿上限、零瞬移 2D 闭环与脉冲分支菱形组合

- **仓库**：`/run/media/ho229/Document/Projects/rust/isla`（唯一主树，单 `pub struct Agent`）
- **基线标签**：`stage7-1-v1`（`abf19bc`，双模式 `2/5 PASS`，原样永久保留，不改判、不覆写）
- **状态**：**FROZEN BEFORE CODE EDIT**（在修改任何 Rust 代码前提交冻结）
- **全新未见验证种子**：**`8140..=8151`**（12 个全新未见种子；严禁复用 `2140..=8051` 或设计种子 `9300..=9607`）
- **主验收线**：`Mode::SpikingBinary`（1-bit 稀疏脉冲 `{0, 1}`）；`Mode::SparseScalar` 仅作对照，单独报告且不得替代主线。
- **零阈值放松承诺**：Gates 1–5 全部数值门槛与 `stage7-1-v1` 预注册（`93f6a16`）**100% 逐项一致**，一字不松。

---

## 1. 基于 `stage7-1-v1` 实证诊断的精确修复

1. **核心修复（`crates/isla-core/src/subgoal.rs`）**：
   - **区分“未起权威试探”与“已证明上升前沿”的有限实验上限**：在 `ConfirmEdge` 中，对 `auth < 0.05`（包含任何 Hard Noisy TV，其 `auth` 恒为 `0.0000`）维持严格上限 `CONFIRM_CAP = 44`，保证雪花屏免疫与低 `tv_late_frac`；对已实证权威上升的真实前沿边（`auth >= 0.05 && auth < 0.70`），将实验上限放宽至 `CONFIRM_RISING_CAP = 110`，消除深层第 5/6 阶脉冲边因冷启动 `losses` 在 `auth = 0.41..0.45` 处被提前掐断的问题（同时解决 Gate 1 与 Gate 4B）。
   - **撤回后阴性状态对照再验证**：若高确定性边（`p >= 0.85 && p - pf >= 0.65 && brier_ema < 0.05`）发生撤回（`retractions > 0`）且阴性状态对照样本偏少（`vn < vp`），允许在 `cur[src] == 1 - sv` 时执行有限阴性对照 `a`，破除高速利用导致的自我确认偏误。
2. **基准物理连续性与结构修正（`crates/isla-bench/src/stage71.rs`，全部验收阈值 100% 不变）**：
   - **Gates 1、2、5**：动力学与阈值与 `v1` 100% 相同，仅切换至全新未见种子 `8140..=8151` 并写入独立文件 `docs/stage7-1-v2-results.json`（保留 `docs/stage7-1-results.{json,md}` 零改动）。
   - **Gate 3（零瞬移物理连续 2D + 4 步抽象链，`Planner2D = OFF`）**：移除 `v1` 中 `fire` 触发无 `reconnect` 硬瞬移 `dx = -3`（导致高分拿奖反而破坏 `ReafferenceField`）的物理瑕疵，改为自然物理往返循环：`b0(bx>=2) && a_up -> c0`，`(c0, a_left) -> c1`（物理左移 1 格），`(c1, a_left) -> c2`（物理左移回到左半区 `b0=0`），`(c2, a_up) -> c3(+1.0)` 并重置 `s`——全程零瞬移、零伪 `reconnect`、严格依赖 `b0 -> c0 -> c1 -> c2 -> c3`。
   - **Gate 4A（6 步脉冲起点 AND 菱形）**：保留完全相同的 8 通道 6 步 3 路汇聚 `RecruitSSA` 结构（`a0->c0 -> (c0,a1)->c1`，`a2->c2 -> (c2,a3)->c3`，`(c1&&c3,a0)->c4`，`(c4,a1)->c5(+1.0)`），仅令两分支入口 `c0/c2` 为 1-tick 脉冲、汇聚锁 `c1/c3` 为锁存，消除 `c0` 锁存重置冲突并真正拉开 `CURIOSITY+SUBGOAL` 与近视 `FLAT_D3` 的深度差距。

---

## 2. 允许修改范围与预算

- 仅修改：`crates/isla-core/src/subgoal.rs` 与 `crates/isla-bench/src/stage71.rs`。
- 严格 **`0 bytes diff`**：`graph.rs`、`events.rs`、`zone.rs`、`agency.rs`、`percept.rs`、`vision.rs`、`stream.rs`、`planner2d.rs`、`ops.rs`、`recruit.rs`、`stream_zones.rs`、`lib.rs`、全部历史基准 `stage1..stage70.rs` 及 `docs/stage7-0-*`、`docs/stage7-1-results.{json,md}`。
- `isla-core` 总计 **`≤ 6,000` LOC**；全局严格 **`1` 个 `pub struct Agent`**。
- 停止条件：本轮为 `stage7-1-v2` 最终确诊轮，无论通过几门均如实记录原始 JSON、SHA-256 并封存 `stage7-1-v2` 标签，不再加轮。
