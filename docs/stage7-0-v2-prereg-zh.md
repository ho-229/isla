# Stage 7 (`stage7-0-v2`) 预注册（冻结稿）：反事实因果对比、3 路保护与具身桥接统一子目标规划

- **仓库**：`/run/media/ho229/Document/Projects/rust/isla`（唯一主树，单 `pub struct Agent`）
- **基线标签**：`stage7-0-v1`（`12690fb`，`1/5 PASS` 原样永久保留，不改判、不覆写）
- **状态**：**FROZEN BEFORE CODE EDIT**（在修改任何 Rust 代码前提交冻结）
- **全新未见验证种子**：**`7940..=7951`**（12 个全新未见种子；严禁复用 `2140..=7851` 或设计种子 `9300..=9607`）
- **主验收线**：`Mode::SpikingBinary`（1-bit 稀疏脉冲 `{0, 1}`）；`Mode::SparseScalar` 仅作对照，单独报告且不得替代主线。
- **零阈值放松承诺**：Gates 1–5 全部数值门槛与 `stage7-0-v1` 预注册（`5456368`）**100% 逐项一致**，一字不松。

---

## 1. 基于 `stage7-0-v1` 实证诊断的机制修复（3 项纯通用核心修复）

1. **反事实因果对比 + 转移可靠性筛选（`crates/isla-core/src/subgoal.rs`）**：
   - `tier_ops(1)`（2 路 `Cross`）检查目标通道全部已成熟边（不再用混合 `0->1` 与 `1->0` 的全局 `brier_ema` 误删 SET 边），对每个候选 `(s, ls, sv, a)` 显式要求当前目标转移的反事实父节点对比 `p(sv) - p(1 - sv) >= 0.45`（若翻转源位不改变目标转移，则该源位不是当前转移的因果使能者），并在同层仅保留高可靠性算子 `p >= (max_p - 0.08).max(0.65)`，根除下游重置边（`p ≈ 0.67..0.84`）覆盖确定性使能边（`p = 1.00`）导致的跳步死循环。
   - `tier_ops(0)`（3 路 `RecruitSSA`）同样要求双父反事实对比 `p(v1, v2) - p(1 - v1, v2) >= 0.40 && p(v1, v2) - p(v1, 1 - v2) >= 0.40` 与 `p >= (max_p - 0.08).max(0.65)`。
2. **稀疏 3 路脉冲招募保护（`crates/isla-core/src/stream_zones.rs`）**：
   - `StreamStack::step` 传递给 `ResidualRecruitZone::step_with_solved` 的 `ext_solved` 条件由 `brier_ema < 0.02 && expected_err < 0.08` 收紧至 `brier_ema < 0.005 && expected_err < 0.025`：仅当 1 路/2 路在活动事件上已真正近乎零误差时才抑制 3 路招募，既保留确定性 1/2 路通道的 Occam 静默，又防止稀疏 3 路汇聚脉冲（占空比 ~12%、活动误差 ~0.08–0.11）被提前清退。
3. **具身 2D→流桥接的只读本体运动接地（`crates/isla-core/src/subgoal.rs`、`stream_zones.rs`、`lib.rs`）**：
   - 新增只读视图 `BridgeMotor<'a> { offset, width, height, agency: &'a ReafferenceField }`（仅当 `bridge_2d_to_stream == true` 时由 `Agent::query_subgoal_plan` 传入；**完全不调用 `Planner2D`**）。
   - 当 `agency.local_gate.authority() >= 0.50` 时，允许 Tier 2 将已成熟本体运动映射 `agency.cardinal_dir(a)` 接地至自身本体桥接位（`offset+0: right_half`、`offset+1: bottom_half`、`offset+2: self_moved`），步数由 `belief_peak()` 估计（瞬态重锚拍保守估计 `2.0`）。无可控身体时（`body_auth < 0.50`，如 `no_body`）与关闭桥接时（`NO_BRIDGE`）严格不发射任何算子；动作键映射完全由在线 2D 像素自发学得，零硬编码键位与任务先验。

---

## 2. 基准修正说明（严格保持全部阈值不变）

- **Gates 1、2、4、5**：环境动力学与全部判定阈值与 `v1` 100% 相同，仅切换至全新未见种子 `7940..=7951` 并写入独立结果文件 `docs/stage7-0-v2-results.json`（保留 `docs/stage7-0-results.json` 零改动）。
- **Gate 3A（零样本目标迁移）**：修正 `v1` 中 Route A (`k0,k1,k2`) 与 Route B (`k3,k2,k1`) 共用动作键导致 8% 固定探索下连神谕都会触发 `Poisson(2.4)` 次 hazard 的测试瑕疵，改为两路动作键分离（Route A `k0->k1->k0`，Route B `k2->k3->k2`），阈值 `tx_sub >= 24 && tx_haz <= 2` 与 `mean(tx_sub) >= 28.0` 不变。
- **Gate 3B（中段断边重路由）**：将备选链从 5 步加长至**更难的 6 步**（8 通道，主路 2 步 `c0->c1(+1)` vs 6 步备选 `c2->c3->c4->c5->c6->c7(+1)`），真正跨出 `FLAT_D3` (`depth=3`) 视野；阈值 `p1_main_frac >= 0.80 && p2_backup_sub >= 14 && p2_backup_sub >= p2_backup_flat * 2` 与 `mean(p2_backup_sub) >= 18.0` 不变。

---

## 3. 允许修改范围与预算

- 仅修改：`crates/isla-core/src/{subgoal.rs, stream_zones.rs, lib.rs}` 与 `crates/isla-bench/src/stage70.rs`。
- 严格 **`0 bytes diff`**：`graph.rs`、`events.rs`、`zone.rs`、`agency.rs`、`percept.rs`、`vision.rs`、`stream.rs`、`planner2d.rs`、`ops.rs`、`recruit.rs`、全部历史基准 `stage1..stage65.rs` 及 `docs/stage7-0-results.{json,md}`。
- `isla-core` 总计 **`≤ 5,850` LOC**；全局严格 **`1` 个 `pub struct Agent`**。
- 停止条件：本轮为 `stage7-0-v2` 最终确诊轮，无论通过几门均如实记录原始 JSON、SHA-256 并封存 `stage7-0-v2` 标签，不再加轮。
