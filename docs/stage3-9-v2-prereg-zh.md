# Stage 3.9 v2 预注册方案（已冻结）：删除 `MIN_CONF` 补丁，改为让 `self_local` 在线学习 `STAY` 静止后果

- 日期：2026-12-08
- 状态：**已冻结**（先冻结提交，后改代码；Stage 3.9 最终轮，跑完无论结果如实封板，立即进入 **第 ② 步 D：间接工具 / 非 2D 感官 / 多目标冲突 + `EpisodicMemory`**）
- 回退基线：commit `e3f31b4`（tag `stage3-9-v1`，`5140..=5151`，`13/16 PASS` 保持不动）
- **全新未见确认种子**：**`5240..=5251`**（12 颗；`2140..=5151` 均已查看，禁止复用）
- 声称边界与全部既有 16 项行为门槛保持严格不变。

---

## 基于 v1 四臂消融的仅 2 项核心改动 + 1 处测试修复

1. **彻底删除 `MIN_CONF = 0.35` 硬门槛（[agency.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/agency.rs)）**：
   - *v1 因果证据*：四臂消融证明 `disjoint`、`attn_damp` 与 `ray_open` 全部正向；仅将 `MIN_CONF` 置 `0` 即将 `cross` 从 `1/12` 拉至 **`12/12`（`true=0.9692, 2hands=0.8534`）**、`offscreen 12/12 (1.0000)`、`async 59/60 (sf=0.991)`、`remap PASS (hb=12/12)`。
   - 恢复纯 `argmax(ps) == d && ps[d] >= 0.40`（`agency.rs` 中同时保持 **0 处 `base_hold > 1` / `let inertial`** 与 **0 处 `MIN_CONF`**）。
2. **用真实 `STAY` 在线学习取代 `MIN_CONF` 补丁（[agency.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/agency.rs)，1 行）**：
   - *物理根因*：`ArcadeWorld` 此前依赖 `MIN_CONF = 0.35` 只是因为 `self_local` 只在发生位移时更新、从未在中性 `Stay` 键保持静止时学习 `STAY (dir=4)`。
   - 当 `learn && !any_pos_vis && !self.occluded && self.local_gate.authority() >= 0.30`、`ps_vec` 有效（已通过 `key_streak >= base_hold.min(3)`）且 `belief_peak()` 停在屏内亮像素上且 `(k_dir == (0, 0) || ray_open)`（排除撞墙/贴边）时，执行 `self.self_local.update(aoh, STAY, 0.018 * hold_scale)`。
   - 稳态推导：`ArcadeWorld`（`base_hold=6`）真实移动键 `p[move] ≈ 0.77..0.81 >> 0.40`（`argmax = move`），中性 `Stay` 键 `p[STAY] ≈ 0.75..0.90, p[Left/Right] ≈ 0.10 << 0.40`（`argmax = STAY`）；离散 `base_hold=1` 移动键因 `any_pos_vis==true` 零触发，未执行键严格 `0.000000` 零泄漏，执行过的空键（`na=12`）真实学出 `p[STAY]` 且非 `STAY` 方向泄漏严格 `0.0000`。
   - 对应 `stage39.rs` 中 `na12_null_max_p` 检查 8 个已执行中性键的**最大非 `STAY` 方向虚假概率**（`k != 4`，`≤ 0.05`），并额外记录其学到的 `na12_null_stay_mean`；`measure_leak`（未执行键）仍检查全部 9 维严格 `≤ 1e-6`。
3. **修复 `stage38.rs::run_drift_cost` 末拍 `prev_action` 错位**：热身循环结束（`t = 419`）后先用真实 `pa` 结算最后一次位移，再执行 `while x > 2` 归位（消除 `s=5141` `x==2` 时 `prev_action` 错传 1 拍的测试 bug）。

---

## 冻结验收门（16 项，种子 `5240..=5251`）

- 全部 16 项行为门阈值与 Stage 3.9 v1 逐字一致（`S39_zero_crosstalk` + Stage 3.8 全部 15 门）。
- 工程边界：`agency.rs ≤ 525` 行、**0 处 `base_hold > 1` / `base_hold <= 1` / `let inertial` / `MIN_CONF`**、`isla-core ≤ 3,805` 行、仅 **1 个 `pub struct Agent`**、`graph.rs / zone.rs / events.rs / vision.rs / percept.rs` **0 字节改动**、`0` 警告、全单测与 `VERIFY_OK`。
- **停止条件**：本轮跑完无论 `16/16` 或仍有未达线门，均立即如实封板打 tag `stage3-9-v2`，转入 **D 部分**。
