# Stage 6.0 v2 预注册方案（已冻结 — 唯一一轮因果修复）

- 日期：2026-12-09
- 状态：**已冻结**（先冻结提交，后改 Rust 代码）
- 基线与历史封板：`stage6-0-v1`（commit `d909817`，`6440..=6451`，双模式 **`3/6 PASS`**，保持不动、不改判）；完整回退线：`stage5-3-v1`（`7f0349a`）。
- **全新未见确认种子**：**`6540..=6551`**（12 颗；`2140..=6451` 均已查看，禁止复用；50 种子空世界预检仅用独立设计种子 `9100..=9149`）。
- 主线与参照：`Mode::SpikingBinary` 唯一主线验收；`Mode::SparseScalar` 仅作同种子对照单独报告。

---

## 1. 来自 `stage6-0-v1`（已查看 `6440/6442/6443`）的因果诊断证据

1. **`StreamGoalZone` 1 行 Brier 缩放缺陷**：[percept.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/percept.rs#L278-L292) 的 `AuthorityGate::observe` 直接使用原始 `m = adv.abs()`（无 `/ 0.25` 放大）。`v1` 在 [zone.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/zone.rs) 中乘了 `0.25 * (p - u)^2`，导致：
   - **`CUT`（`6440`）**：`x3 = (2, 1, auth=1.000, brier=3.4e-9)` 与 `w_u[3] = 0.600` 均已精确习得、断链后 `x1` 已成功撤回（`x1 = None`），但 `adv = 0.25 * 0.36 = 0.09` 使稳态 `win_m = 0.09 * 0.74 / 0.03 = 2.22` → Beta LCB `= 0.377 < 0.50` → **`g3.auth` 永久锁死在 `0.000`**（解释 `cut = 0/12`）；
   - **`PULSE`（`6442`）**：整条 3 步链均已成熟（`s0=1.000, x1=0.857, x2=1.000`），`cnt2=46` 中 `45` 胜 `w=0.989`，但 `g2.auth = 0.496` 差 `0.004` 未跨 `0.500`；
   - **`LATCH` 反转**：`12/12` 阶段 1 满分（`0.311 vs 0.110`）、`12/12` `ch2` 撤回并翻负（`-0.77..-0.85`）、`12/12` `wu4 = 0.94..1.05`，仅 `g4` 被 `0.25` 压到 `0.33..0.68`。
2. **`passive_relay` 流水线稀有状态采样不足（`6443`）**：`rel1 = (0, 6e-45, 1.000)` 已精确习得，但连续两拍命中 `a3,a3,a1,a1` 所需的 `(pv=1, sv=1, a=1)` 转移在均匀随机探索下概率仅 `1/256`（`1,800` 拍仅约 `7` 次，未越过 `γ^2 = 0.774`），使 `D=3` 停在 `0.317`（`1/3`）而非最优流水线 `~0.46`（`2/4`）。

---

## 2. 极简改动（零放松任何验收阈值！）

1. **`isla-core` 仅 1 行改动**（[zone.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/zone.rs) `StreamGoalZone::step`）：去掉多余的 `0.25 *`，直接使用截断平方效用误差 `((pw - u).powi(2)).min(1.0)` 与 `((pwo - u).powi(2)).min(1.0)`（与 `percept.rs` 原始 `m = adv.abs()` 对齐；独立 `50` 种子 `9100..=9149` 预检验证 `rand+ = 0.0000`、`rand+- = 0.0000`、`g06_min = 1.000`、`pulse_min = 1.000`、`reval4_min = 1.000`、`flip = 12/12`、`ext = 12/12`）。
   - `isla-core` 行数不变（`4,721 ≤ 4,765`）；其余全部 `isla-core` 文件 **零字节改动**。
2. **`isla-bench`（[stage60.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-bench/src/stage60.rs)）**：
   - 切换种子至全新未见 **`6540..=6551`**；
   - `passive_relay` 随机探索预算由 `1,800 → 3,600` 拍（让 `P=1/256` 流水线状态获得约 `14` 次访问；**`relay_d3 >= 0.22 && relay_d3 >= relay_d1 + 0.14` 等全部 6 项门阈值一字不改！**）。

---

## 3. 停止条件与回退线

- 本轮为 Stage 6.0 唯一允许的 `v2`；无论结果均如实封板提交并打 tag **`stage6-0-v2`**（写入 `docs/stage6-0-v2-results.json` 与 `docs/stage6-0-v2-results-zh.md`，绝不覆盖 `v1` 证据）。
- 完整回退线：`git reset --hard stage6-0-v1`（`d909817`）或 `stage5-3-v1`（`7f0349a`）。
