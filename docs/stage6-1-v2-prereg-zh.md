# Stage 6.1 v2 预注册方案（已冻结 — 零核心改动，纯 harness 因果消融修正）

- 日期：2026-12-09
- 状态：**已冻结**（先冻结提交，后改 Rust 代码）
- 基线与历史封板：`stage6-1-v1`（commit `9a1f9c2`，`6640..=6651`，双模式 **`3/5 PASS`**，`S61_relevance_gated_wm_4choice 12/12` 满分、`no_body 300/300`、Pong `0.000000`，保持不动、不改判）；回退线：`stage6-0-v2`（`cd7b1e3`）。
- **全新未见确认种子**：**`6740..=6751`**（12 颗；`2140..=6651` 均已查看，禁止复用）。
- 主线与参照：`Mode::SpikingBinary` 唯一主线验收；`Mode::SparseScalar` 仅作同种子对照单独报告。

---

## 1. 来自 `stage6-1-v1`（已查看 `6640/6641/6645/6648/6651`）的只读诊断证据

1. **`PROX`（`6641/6645/6648/6651`）**：核心学习器 **`12/12` 全部精确学准**（`best0 = Some((6, 1, 1.000, 1e-6..6e-4))`、`best1 = Some((0, 1, 0.88..1.00, 2e-6..2e-4))`、`goal = 1.000`、`abl = 0.0000`）。`v1` 中 `probe_at([(1,3),(2,3),(3,3)], 0)` 在 `reconnect()` 后仅走 **2 步同向直线**，在 5 像素（4 基座 + 1 自身）均匀先验下 4 颗种子 `belief_peak()` 尚未突破锐度门返回 `None`（发育门诚实保持 `sb6 = 0` 暗静默）。
2. **`BXOR` 无桥消融（`6640/6645`）**：`st0 = 1.000, xc0 = 0.000` —— 因 2D 随机游走末段长时间停留在单一半区，`ch0` 局部退化为纯单滞后 `a_bit` 或 `NOT(a_bit)`，`abl.stream()` 合法报瞬时高权威，但在跨左右半区交替闭环控制上无法切换极性（预期仅 `≈ 0.50` 盲猜分 vs 桥接主臂 `0.951`）。
3. **`fine_coord` 探针**：`v1` 的 `XOR(ax % 2, a_bit)` 在 2D 网格上代数等价于纯单通道奇偶 toggle（`st4 = 1.000, xc4 = 0.000`）。改为真正与 `right_half / bottom_half` 正交且非奇偶 toggle 的**中心带条件开关** `XOR(4 <= ax < 12, a_bit)`。

---

## 2. 极简改动（**`isla-core` 零字节改动！**）

- **`isla-core` 全部文件零字节改动**（`4,776` 行不变，唯一 `pub struct Agent` 不变）。
- 仅修改 [stage61.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-bench/src/stage61.rs)：
  1. 切换确认种子至全新未见 **`6740..=6751`**；
  2. `S61_2d_proximity_2step_lock` 的 `probe_at` 改为 `reconnect()` 后走 **4 步含转弯真实运动**（`[(0,2),(1,2),(1,3),(2,3),(3,3)]` 与 `[(0,0),(1,0),(1,1),(2,1),(1,1)]`），让 `ReafferenceField` 仅凭合法视觉运动稳定 re-anchor（零 oracle 坐标）；**所有主臂阈值一字不改**；
  3. `S61_2d_bridge_xor_utility_plan` 的无桥消融改用**同种子 `4×75` 左右交替闭环控制分**检验真实因果必要性：`abl_ctrl_rate <= 0.65`（`12/12`）且 **`mean(ctrl_bridge) >= mean(ctrl_nobridge) + 0.35`**（主臂 `body/c0/c1/g0/wg_mx/n_mx/ctrl >= 0.80` 一字不改；仍记录 `abl_xc0` 供审计）；
  4. `S61_fine_coord_bridge_wall_probe` 改为 `XOR(4 <= ax < 12, a_bit)`（并在报告中保留 `v1` `ax % 2` 奇偶 toggle 发现）。

---

## 3. 停止条件与回退线

- 本轮为 Stage 6.1 唯一允许的 `v2`；无论结果均如实封板提交并打 tag **`stage6-1-v2`**（写入 `docs/stage6-1-v2-results.json` 与 `docs/stage6-1-v2-results-zh.md`，绝不覆盖 `v1`）。
- 完整回退线：`git reset --hard stage6-1-v1`（`9a1f9c2`）。
