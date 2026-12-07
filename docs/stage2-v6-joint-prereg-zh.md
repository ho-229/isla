# Stage 2 v6 联合预注册方案（已冻结）：按掌握度巩固 + 防伪出界锁死 + 查证提速

- 日期：2026-12-08
- 状态：**已冻结**（基于 [stage2-v5-results-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage2-v5-results-zh.md) `02e9bf1` 与已查看 `3240..=3251` 事后诊断冻结；v1–v5 所有失败判定保持原样）
- 回退基线：commit `02e9bf1`
- **核心边界不变**：零权重回滚；`graph.rs < 900` 行；`isla-core < 2,500` 行；纯 CPU、零外部 ML/GUI 依赖；`SpikingBinary` 主线与 `SparseScalar` 参照分列报告；全部验收门槛沿用原合同零放宽。
- **全新未见确认种子**：**`3340..=3351`**（12 颗；`2340..=3251` 均已查看）。

## 本轮仅允许的 3 项最小修复

1. **`graph.rs` 按预测掌握度触发槽巩固（恢复 `G2` 并拉回 `S2D 12/12`，无权重回滚）**：
   - 将成熟判定 `is_mature(m)` 收紧为 `effective_max_slots() > 1 && slot_loss_ema[m] >= 0.0 && slot_loss_ema[m] <= 0.35 && models[m].writes >= MATURE_WRITES`（未掌握的高熵/噪声流如 `G2` `ema ≈ 0.69` 保持逐拍在线学习；已掌握的低误差动作规律如 `G4 / S2D / S2B` `ema ≈ 0.03..0.15` 自动进入块级惊喜写保护）。
   - `SURPRISE_PAD` 由 `0.65` 回调至 `0.40`（保持 `has_stat = block_weight_sum >= 8.0`，加速 `S2D` 与 `S2B` 招募新槽，同时核验 `G4_sham_deplete <= 1/12`）。
2. **`vision.rs` 消除接触面积伪位移与单轴误禁键（修复 `ws-3242` 等拖尾种子）**：
   - 自身 `clean_self_move` 与 `ever_moved_x / ever_moved_y` 更新要求轮廓面积未突变（`self_da == 0`），过滤球与拍擦碰时的 1 像素面积涨落造成的伪横向位移；
   - `score_motion` 的 `-3.0` 出界/实心罚分仅在**对应方向轴已有真实观测位移**（或两轴均尚未观测）时生效，防止一次噪声偏移让垂直/水平单轴执行器在固定边界上永久封杀某个按键。
3. **`lib.rs` 收窄滑行过滤窗口并提高矛盾期主动查证率**：
   - `coast_ambig` 窗口由 `key_streak < 12` 收窄至 `key_streak < 8`，且 `prev_key_dir` 仅保留 `since_self_move <= 6` 拍内的余速方向（保住 `bricks` 与 `S2B` 的合法位移样本，仍过滤释放按键后的瞬时滑行）；
   - `base_hold > 1` 稳态 `eps_num: 4 → 8`（约 `4.5%` 探索）；当图显式报告 `ContextState::Unknown || graph.is_paused()` 时，主动查证率 `eps_num: 220 → 500`（确认新槽后立即回落）。

## 验收门与回退线

- 同期运行完整 `stage2` 与 `stage1`（`3340..=3351`），沿用全部原冻结门槛（`G1–G4`、`S2A–S2E`），零放宽；任何未过项如实保留 FAIL。若 `G3` / `G4` 原通过门回退则立即停止并回退至 `02e9bf1`。
