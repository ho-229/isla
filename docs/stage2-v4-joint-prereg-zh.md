# Stage 2 v4 联合预注册方案（已冻结）：成熟槽惊喜写保护 + 前端 3 项定向修复

- 日期：2026-12-07
- 状态：**已冻结**（基于 Stage 2 v3 报告 [stage2-v3-results-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage2-v3-results-zh.md) `db7078b` 及已查看种子 `3040..=3051` 的逐块/逐帧探针结果冻结；v1–v3 所有失败判定保持原样）
- 回退基线：commit `db7078b`（裸图基线 `f3e8100`）
- **核心边界不变**：`graph.rs < 900` 行；`isla-core < 2,500` 行；纯 CPU、零外部 ML/GUI 依赖；禁止 1D 轴向假设、墙面反弹方程、物体/裁判标签、simulator state 读取；`SpikingBinary` 主线与 `SparseScalar` 参照分列报告。
- **全新未见确认种子**：**`3140..=3151`**（12 颗，用于本轮 `stage2` 全部门及 `stage1` 回归核验；`2340..=3051` 均已查看）。

## 1. 事后探针确认的 4 条因果链（均来自已查看 `3040..=3051`）

1. **`S2B` / `S2D` 分槽 `0/12`（`graph.rs` 慢槽自覆写）**：`S2B-3040` 在 `t=8192` 反转后 1 个宏块（`blk 16→17`）内 `a0` 从 `-0.90` 被覆写至 `+0.25`；`S2D-3043` 在 `t=2048` 旋转后 2 个宏块（`blk 84→86`）内 4 个动作全部覆写，快于 `refutes(0)` 暂停门所需的 3 个宏块（72 拍）。
   - *竞争解释*：若为慢槽覆写过快，则成熟槽按块先验比较、遇惊喜先冻结写入即可让 `S2B` / `S2D` 在 4–5 个宏块内招募新槽并保持 `G4_sham_deplete <= 1/12`；若仍不分槽，则说明 `w^{act}` 或 `passes_recruit` 统计量在闭环样本下信噪比不足。
2. **`grid` 后半 2 格往返（`3044`: `(9,4) ↔ (9,5)` `536` 上 / `537` 下）**：`score_motion` 仅在 `if blocked_direct` 时运行 `wavefront_dir`，当邻近墙格部分已撞、部分未撞时，已撞侧由 BFS 推向未撞侧，未撞侧 `blocked_direct == false` 退回贪心推回已撞侧。
3. **`self_id` 锁死静止物 / 被反弹球劫持（`grid-3042` `gev=76`、`bricks-3046` `gev 486→488`）**：`CTRL_DECAY` 仅在 `moved == true` 时衰减，导致静止轨迹保留过期高可控性；且 `total < 2.0` 允许反弹球凭 2 帧巧合刷出 `spread = 4.0` 夺走 `self_id`。
4. **`arcade` 滑行污染 `a=1` 与 41%–47% 随机探索（`wall-side-3046` `a1=+0.37, exp=3376`）**：释放方向键切到中性键后，惯性余速在第 3–8 拍跨过 1 格边界被 `key_streak >= 3` 误记给 `a=1`，导致对准等待时 `trying_to_move() == true`、每 24 拍触发 12 拍随机爆冲。

## 2. 本轮仅允许的 4 项改动（1 项 `graph.rs` + 3 项前端）

1. **`graph.rs` 成熟槽块级惊喜写保护（保持 `< 900` 行）**：
   - 为每个读出槽 `m` 维护块均动作加权损失慢迹 `slot_loss_ema: Vec<f64>`（`alpha = 0.15`，初值 `NaN` 于首个有效块初始化，完整纳入 `Serialize/Deserialize`、`save/load` 与 `sensory_context_bytes()`）。
   - 当 `effective_max_slots() > 1` 且可写槽 `m` 已成熟（`models[m].writes >= 4 * BLOCK_LEN`）时，将 `models[m]` 的读出权重更新延迟至 `settle_block()`：
     - 定义惊喜：`surprised = slot_loss_ema[m].is_finite() && mean_m[m] > 2.0 * slot_loss_ema[m] + 0.40`（或 `recent_blocks >= REC_WARM && mean_m[m] - mean_rec >= DELTA_REC`）；
     - 若 `!paused && !surprised` 且本块未招募新槽：对 `learn_buf` 执行 `fit_samples(..., &mut models[m], &samples, ETA_O)` 并更新 `slot_loss_ema[m]`；
     - 若 `surprised`：跳过本块对 `models[m]` 的写入（零污染保护旧槽），且单槽时同步置 `self.paused = true` 触发主动查证；招募新槽仍严格要求原 `passes_recruit`（`4/4` 块、`mean >= 0.15`、`t >= 3.0`），不放宽误裂门。若 `models.len() == 1 && paused && !surprised` 且 `recent` 连续 2 块不胜出（`<= 0.0`）则自动解除暂停。
   - **因修改 `graph.rs`，本轮强制同时运行 `stage1`（`3140..=3151` 核验 `G1–G4` 无回退）与 `stage2`（`3140..=3151`）！**
2. **`vision.rs` 无条件局部波前 `wavefront_dir`**：
   - 在 `score_motion` 中去掉 `if blocked_direct` 门控，只要 `self` 与目标格不同即运行 144 格 `wavefront_dir`（仅使用智能体亲身学到的 `blocked_cells` 与 `valence < -0.15` 像素）；不可达时回退符号差。
3. **`vision.rs` 静止轨迹可控性缓慢衰减与最小样本门限**：
   - `Track::controllability()` 最小有效样本 `total < 2.0 → total < 4.0`；
   - 当 `learn && prev_action.is_some()` 且 `!moved` 时，对 `act_dx / act_dy / act_cnt` 乘 `0.992`（停拍 30 拍保留 `79%`，长期静止误认物自然衰减释放 `self_id`）。
4. **`lib.rs` 惯性滑行去伪与稳态探索率修正**：
   - 维护上一次有效自身位移方向 `last_move_dir: (i8, i8)` 与当前连续按键期间的位移次数 `key_moves: u16`；当 `base_hold > 1` 切键后若 `key_streak < 12 && key_moves == 1` 且位移方向与上一键遗留方向相同（与惯性滑行不可分辨），跳过该拍对新键的因果写入（反向、静止起步、连续 `≥2` 次位移或 `key_streak >= 12` 均正常写入）。
   - `quantize_step` 阈值 `0.15 → 0.25`；`base_hold > 1` 时稳态 `eps_num: 15 → 4`（`paused || Unknown` 仍保持 `220` 主动查证），`stall_ticks` 仅在 `trying_to_move() && !aligned_with_focus()` 时累加且阈值 `base_hold * 5`（30 拍），`stay_sample` 阈值 `24 → 22`（`> 1` 整粗格行程）。

## 3. 事前冻结验收门（全部沿用 Stage 1 v5 与 Stage 2 v1–v3 原门槛，零放宽）

- **Stage 1 回归硬门（`3140..=3151`，`SpikingBinary` 主线）**：`G3_depth2 ≥ 11/12`、`G3_depth3 ≥ 10/12`、`G4_continuous ≥ 10/12`、`G4_reconnect_128 ≥ 10/12`、`G4_sham_deplete ≤ 1/12`、`G1 / G2` 完整分列报告（不得显著退化）。
- **Stage 2 行为与工程门（`3140..=3151`）**：`S2A`（4 场）、`S2B`（极性反转）、`S2C`（6 组 `grid`）、`S2D`（90° 旋转切换）、`S2E`（0 警告、单测全绿、`VERIFY_OK`、`graph.rs < 900` 行、`isla-core < 2,500` 行）。

## 4. 阴性结果与停止线

- 任何未过门槛如实保留 FAIL，不调阈值、不挑种子、不复用 `3140..=3151`。若 `graph.rs` 改动导致 Stage 1 原有通过门回退（如 `G4_sham_deplete > 1/12` 或 `G3/G4` 掉门），立即回退至 `db7078b`。
