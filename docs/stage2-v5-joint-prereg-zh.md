# Stage 2 v5 联合预注册方案（已冻结）：清除 v4 暴露的 3 处 1 行 bug

- 日期：2026-12-07
- 状态：**已冻结**（基于 [stage2-v4-results-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage2-v4-results-zh.md) `d78d4bc` 与已查看 `3140..=3151` 探针结果冻结；v1–v4 失败判定保持原样）
- 回退基线：commit `d78d4bc`（裸图基线 `f3e8100`）
- **核心边界不变**：`graph.rs < 900` 行；`isla-core < 2,500` 行；纯 CPU、零外部 ML/GUI 依赖；`SpikingBinary` 主线与 `SparseScalar` 参照分列报告；全部门槛沿用原合同零放宽。
- **全新未见确认种子**：**`3240..=3251`**（12 颗；`2340..=3151` 均已查看）。

## 本轮仅允许的 3 项最小修复

1. **`graph.rs` 成熟槽有效统计门限（修复 `G3_depth3` 与 `G2` 回退，保留 `S2D 12/12`、`G1 11/12`、`G4 retSlot=1.0`）**：
   - `has_stat = self.block_weight_sum >= 8.0`：仅当宏块内至少有 `8` 个动作相关加权步时，才更新 `slot_loss_ema[m]` 与判定 `spike`（避免 `G2_t16` 单探针 `block_weight_sum = 1.0` 误触惊喜暂停）。
   - `is_mature(m)` 要求 `self.slot_loss_ema[m] >= 0.0`（至少结算过 1 个有效动作块，避免 `G3_depth3` 每 3 步 `reconnect()` 清空 `learn_buf` 导致永久零写回）。
   - 移除单块 `rec_ahead`（`mean_m - mean_rec >= DELTA_REC`）写回跳过，并将 `SURPRISE_PAD` 设为 `0.65`（`spike = ema >= 0.0 && mean_m[m] > 2.0 * ema + 0.65`）。
2. **`vision.rs` 实心障碍效价防护与碰撞证伪（修复 `S2C` / `S2D` 爱上实心柱）**：
   - 非吸收效价归因过滤 `t.blocked_hits == 0`；`pick_focus` 严格跳过 `tr.blocked_hits >= 1`；
   - 当 `!graph_uncertain && !self_moved && utility == 0.0` 真实撞上静止轨迹（`motion_ema < 0.05`）时，不再因 `tr.valence > 0.0` 跳过阻挡记录，而是标记 `blocked_cells`/`blocked_hits` 并将被反证的正效价清零（`tr.valence = tr.valence.min(0.0)`）。
3. **`vision.rs` 静止可控性衰减速率 `0.992 → 0.999`（修复 `arcade` 等球丢身被球劫持）**：
   - 半衰期由 `86` 拍放宽至 `693` 拍（球拍等球 60 拍保留 `94.2%`，长期静止误认物仍自然衰减释放 `self_id`），保持 `total >= 4.0`。

## 验收门与回退线

- 全部沿用 Stage 1 v5 与 Stage 2 v1–v4 原冻结门槛（`G1–G4`、`S2A–S2E`），同期运行 `stage2` 与 `stage1`。若 `G3` / `G4` 原通过门仍回退则立即停止并回退。
