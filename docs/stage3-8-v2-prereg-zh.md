# Stage 3.8 v2 预注册方案（已冻结）：收紧 `reset_for_transfer`、修复冷却期交还计数与漂移/重映射测试构造

- 日期：2026-12-08
- 状态：**已冻结**（先冻结提交，后改代码；Stage 3.8 唯一允许的 1 轮诊断修复，跑完无论结果如实封板）
- 回退基线：commit `89f004a`（tag `stage3-8-v1`，`4940..=4951`，`12/15 PASS` 保持不动）
- **全新未见确认种子**：**`5040..=5051`**（12 颗；`2140..=4951` 均已查看，禁止复用）
- 声称边界与全部既有门槛与 v1 一致，不放宽任何行为阈值。

---

## 基于 v1 事后定位的仅 3 项精准修复

1. **收紧 `agency.rs` 远距换体重置条件（[agency.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/agency.rs)）**：
   - 将 `reset_for_transfer()` 限定在 `bmax >= 0.08 && self.stale_peak >= stale_lim && dist > 3`（即从**仍可见且停滞的旧主体**跳往远处新候选），不再对交叉遮挡短暂丢峰（`bmax < 0.08`）后重锚回同一主体误清零 `local_gate`。
2. **修复 `lib.rs` 冷却期漏记交还与 `slot_unc` 预算对齐块长（[lib.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/lib.rs)）**：
   - 新增持久化标志 `verify_pending_hb: bool`：凡发过至少 1 次主动查证动作即置位，待 `resolved` 成立时（无论块是在查证期还是刚进入冷却期结算完成）准确计 `verify_handbacks += 1` 并清零。
   - 当 `slot_unc`（上下文多槽不确定）时，单次查证预算对齐 `SparseGraph` 单块长度 `24 * base_hold`（`post_ret` 与 `ag_vol` 仍保持 `12 * base_hold` 与 `48 * base_hold` 冷却，确保断连诱饵 `verify_frac ≤ 0.20`）。
   - 在 `VerifyMode::Disabled` 且 `slot_unc` 时将探索率 `eps_num` 置 `0`（使“不查证对照”真正不触发残余 `4%` 随机探索）。
3. **修复 `stage38.rs` 两处测试构造缺陷（[stage38.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-bench/src/stage38.rs)）**：
   - `run_drift_cost`：用 `1×1` 主体热身使 `self_local` 学全 4 个方向键（而非 `3×1` 横条上下平动 `n_on > 1` 漏学 `Up/Down`）；实测漂移波动率试探时 `3×1` 横条每 4 拍向右漂移 1 格（使 `vel_age = 3..4` 命中 `slow_inert_match` 并超过 `min_gap = 4`）。
   - `run_remap`：在 `A2` 切回段中同时记录全段 `a2_ct_full`（`0..SEG`）、后半段 `a2_ct_2h`（`SEG/2..SEG`）与首次确认延迟 `confirm_tick`，`S38_active_verify_remap` 以 `a2_ct_full`（及更快确认）比较 `Disagreement` vs `Disabled`，避免后半段 `1.000 vs 1.000` 天花板平局掩盖差异。

---

## 冻结验收门（15 项，种子 `5040..=5051`）

- `S38_active_verify_remap`：`info_frac ≥ 0.80`、`info_frac - rnd ≥ +0.20`、`a2_ct_full > off`（同期报告 `a2_ct_2h` 与 `confirm_tick`）、`hb ≥ 1 && dist > 0` 达 `≥ 10/12`。
- `S38_drift_verify_cost`：`ro = 12/12`、`non_drift ≥ 0.90 && > rnd`；正常对局 `norm ≥ 10/12 (prec ≥ 0.85, vf ≤ 0.05)`、`alw_vf ≥ 0.35`、`norm_net > alw_net`、`norm_eff < alw_eff`。
- `S38_body_transfer`：`≥ 10/12`（同规则 + 旋转换体 + 断连诱饵三项全过），均值 `pre20 > scratch` 且 `pc < scratch`。
- `S38_passive_continue`：`≥ 11/12`（零主体 `loc ≤ 0.10, ego ≤ 0.10, vt == 0, ext ≥ 0.70, bacc ≥ 0.85`）。
- 既有全部 11 项 Stage 3.7 v2 门阈值逐字不变。
- 工程边界：`agency.rs ≤ 525`、`isla-core ≤ 3,800`、仅 **1 个 `pub struct Agent`**、`graph.rs / zone.rs / events.rs / vision.rs` **0 字节改动**、`0` 警告、全单测与 `VERIFY_OK`。
- **停止条件**：本轮 v2 无论 `15/15` 或仍有未达线门，均立即如实封板打 tag `stage3-8-v2`。
