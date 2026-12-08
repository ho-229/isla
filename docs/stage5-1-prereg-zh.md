# Stage 5.1 预注册方案（已冻结）：攻克 Part D 墙 2 — 无色刚性推挤的身体 ↔ 工具双向解耦与 `Agent` 统一接入

- 日期：2026-12-08
- 状态：**已冻结**（先冻结提交，后改 Rust 代码）
- 回退基线：commit `e5651cf`（tag `stage5-0-v2`，`5840..=5851`，`5/6 PASS` 双模式）；历史基线 `stage4-0-v2`（`7e08791`，`5440..=5451`，`S40_indirect_tool_2d 6/12` SB / `7/12` SS）保持不动。
- **全新未见确认种子**：**`5940..=5951`**（12 颗；`2140..=5851` 均已查看，禁止复用）
- 主线与参照：`Mode::SpikingBinary` 为唯一主线验收口径；`Mode::SparseScalar` 仅作同种子对照单独报告。
- 设计目标：在**单通道无色匿名二值视网膜**（零物体 ID、零颜色、零标签、零先验尺寸）上，将 `ContactToolTracker` 作为单一职责、可直接只读检查、可单开关消融（`CoreConfig::use_tool_zone`，默认 `true`）的工具估计区接入唯一 `pub struct Agent`，并与 `ReafferenceField` 建立**严格因果双向校验闭环**，击穿 Part D 最后一道未破的能力墙（墙 2：`6/12 → ≥11/12`）。

---

## 1. 因果机制与物理可辨性规则

在单帧内，`1×1` 身体 `A` 推动 `1×1` 箱子 `B`（`A B . → . A B`）与刚性 `2×1` 身体 `A S` 右移（`A S . → . A S`）几何上完全同构。本阶段不靠调阈值，而采用任务无关的**连通簇刚性平移 / 脱离检验 + 严格因果双向反馈**：

1. **脱离与连动反证（[stream.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/stream.rs) `ContactToolTracker`）**：
   - 维护图内持久状态 `detached: Vec<u8>`（初值全 `0`，跨 `missing/reconnect` 或非零全局相机平移 `global_shift != (0, 0)` 时清零）及可消融开关 `use_detach_gate: bool`（默认 `true`）。
   - **推挤更新（`A B . → . A B`）**：当 `use_detach_gate == true` 时，仅当 `detached[qi] != 0`（已证明 `qi` 独立于身体）才把该次推进计为 `IndirectTool` 证据并将 `detached` 与 `belief` 同步前移 `qi → q2i`；若 `detached[qi] == 0`（从未见过独立静止或撤离残留，如刚性 `2×1` 棒、出生即贴合且尚未撤离测试的邻格、或 `3×1` Pong 球拍），**保持未知、零加分**（与 `DirectBody` 等预测零相对优势）。
   - **独立静止 / 撤离脱离（证明 `detached = 1`）**：当 `self` 发生真实物理 1 步位移 `d = self_pos - prev_self`（`|d|=1` 且 `prev_self` 在 `prev` 中的 4-连通簇 `C` 至少有 1 格熄灭 `1→0`，避免静止大球拍 `belief_peak` 内部抖动误触发）：
     - 簇外（`i ∉ C`）所有 `prev[i]==1 && curr[i]==1 && auto_moved[i]==0` 像素置 `detached[i] = 1`；
     - 簇内（`q ∈ C`）：计算 `rigid_shift = ∀c∈C, in_bounds(c+d) && curr[c+d]==1`。若 `!rigid_shift`，则对 `prev_self` 的非推进邻格 `q = prev_self + o`（`o ≠ d`）中 `curr[q]==1`（撤离/侧移后**留在原地**）者置 `detached[q] = 1`。
   - **刚性连动反证（`IndirectTool → DirectBody` 逆向体制切换！）**：若 `self` 沿 `d` 撤离/侧移时，非推进邻格 `q`（`o ≠ d, auto_moved[q]==0`）发生 `curr[q]==0 && curr[q+d]==1 && (prev[q+d]==0 || q+d==prev_self)`（未被推挤却**刚性跟随** `self`），则立即清零 `detached[q]` 与 `detached[q+d]`；若 `learn && belief[q] >= 0.30`，向 `gate` 记一次高置信证伪损失（孤立 1 拍容错，连续 2 次触发二阶 CUSUM 撤回 `auth < 0.30, retractions += 1` 后彻底清零 `belief`）。
   - 保持 `step(...)` 兼容签名，新增 `step_shifted(...)`、`set_detach_gate(bool)` 与只读 `detached_mask(&self) -> &[u8]`。
2. **严格因果反向抑制（[agency.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/agency.rs) `ReafferenceField`）**：
   - 新增 `step_with_external(..., ext_detached: Option<&[u8]>)`（原 `step(...)` 透传 `None` 保持零破坏）。
   - 在 **t 拍** 读取 `ContactToolTracker` 在 **`t - 1` 拍** 已提交的 `detached_mask`（零前瞻、零循环依赖）：
     - **前缘劫持抑制**：刚性多像素前缘循环中，若尾随邻格 `b_idx = (x-ox, y-oy)` 满足 `ext_detached[b_idx] != 0`，则跳过向 `(x, y)` 注入 `+0.60` 身体信念与 `seed_cand`/`self_local` 覆盖（`3×1` Pong 球拍与焊接 `2×1` 棒的 `detached` 恒为 `0`，完全不受影响）。
     - **`ray_open` 障碍识别**：在 `s == 1` 若前方紧邻格 `curr[idx] == 1 && ext_detached[idx] != 0`，判定为外部障碍阻挡（`ray_open = false`），避免顶撞 `1×1` 墙或查证钉死箱子时把前方误判为空旷并腐蚀 `self_local`（空旷冻结时 `curr[idx] == 0`，冻结检测与 `no_body` 完全不变）。
3. **统一 `Agent` 接入（[lib.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/lib.rs)）**：
   - `CoreConfig` 新增 `use_tool_zone: bool`（`#[serde(default = "default_true")]`，默认 `true`）；`Agent` 拥有 `tool: ContactToolTracker` 并提供只读 `pub fn tool(&self)`；`reconnect` / `missing` / `save_bytes` / `load_bytes` 完整纳入图状态生命周期；全仓仍仅 **1 个 `pub struct Agent`**。

---

## 2. 竞争解释与修改边界

- **H1（双向解耦真实有效）**：启用双向反馈（`use_tool_zone=true, use_detach_gate=true`）后，`S51_indirect_tool_2d_bidir` 从 `6/12` 跃升至 `≥ 11/12`，推挤劫持率显著低于同种子单向消融；刚性焊接 `2×1` 身体保持 `tool_auth ≤ 0.10`（同种子无脱离门消融则会误报 `≥ 0.70`）；出生即贴合箱子推挤期保持未知、撤离后习得 `≥ 0.70`；中途焊接箱子触发 `gate` 撤回 `< 0.30`；Pong `3×1` 球拍与 `no_body` 零退化。
- **H2（过度抑制破坏多像素刚体）**：若 `detached` 误标刚性球拍/焊接棒像素，则 `arcade WallBottom` 掉分或焊接棒 `body_auth` 崩溃；由 `S51_welded_stick_and_weld_shift` 与 `S51_core_regression` 直接证伪。
- **行数上限与零改动文件**：
  - `stream.rs`（`267 → ≤ 330` 行）、`agency.rs`（`523 → ≤ 540` 行）、`lib.rs`（`647 → ≤ 672` 行）；`isla-core` 总行数 `≤ 4,440` 行。
  - **零字节改动**：`graph.rs (897)`、`events.rs (223)`、`percept.rs (476)`、`vision.rs (591)`、`zone.rs (715)`，以及历史 bench 文件 `stage36.rs / stage40.rs / stage41.rs / stage50.rs`。
  - 新增 `crates/isla-bench/src/stage51.rs` 并在 `main.rs` 注册 `stage51`。

---

## 3. 冻结验收门（全新未见确认种子 `5940..=5951`，5 项确认门 + 1 项下一代诊断墙探针）

1. **`S51_indirect_tool_2d_bidir`（击穿墙 2 + 同种子单向消融对照）**：
   - 严格沿用 Stage 4.0 `S40_indirect_tool_2d` 全部物理环境与阈值（`16×10` 无色匿名、`rot90` 奇数种子、2 个 `1×1` 墙、1 个自主弹球、1 个可推 `1×1` 箱子 `B`、独立无箱空世界、900 拍闭环推箱进 `2×2` 目标 vs 随机与直奔目标基线、Phase 3 主动查证钉死撤回）：
     - `body >= 0.70 && box >= 0.70 && wall <= 0.10 && ball_end <= 0.10 && ball_peak <= 0.15 && caps >= 3 && caps > rand && caps > no_tool && nail_post < 0.30 && nail_ret >= 1`。
   - **同时记录同种子单向消融**（`use_tool_zone=false` + 外部无反馈 `ContactToolTracker`）的通过数与推挤瞬间身体劫持率 `push_hijack_rate`（`self_pos == (bx, by)`）。
   - **通过标准**：双向 `≥ 11/12` 全过，且无箱空世界 `null_tool <= 0.10` 达 `12/12`，且 `mean(hijack_bidir) < mean(hijack_oneway)`（或 `mean(hijack_bidir) <= 0.01`）。

2. **`S51_body_vs_tool_identifiability`（身体 vs 工具双向可辨性：3 项严格反事实）**：
   - **(a) 刚性焊接 `2×1` 身体 `A S`**（全 4 方向同动，`id/rot90`）：`body_auth >= 0.70` 且 **`max_tool_auth <= 0.10`（`12/12`）**；同种子无脱离门消融（`use_detach_gate=false`）记录误报率以验证必要性。
   - **(b) 出生即贴合箱子 `B`**（`t=0` `A=(6,5), B=(7,5)` 零空隙）：仅沿右向连推期 **`push_only_max <= 0.10`（`12/12`，诚实保持未知）**；随后 1 次撤离 + 推挤后 **`post_detach_auth >= 0.70`（`≥ 11/12`）**。
   - **(c) 逆向体制切换（中途焊接 `Tool → Body`）**：箱子 `B` 先推至 `tool_auth >= 0.70`，随后**胶合焊接**到 `A` 上在撤离/侧移时刚性跟随 → **`weld_post_auth < 0.30 && weld_ret >= 1 && body_auth >= 0.70`（`≥ 11/12`）**。

3. **`S51_multi_zone_coexistence`（统一 `Agent` 内多区域共存零干扰）**：
   - 在**同一 `Agent` 实例**同时开启 `use_tool_zone=true + use_wm_zone=true + use_episodic=true + use_cost_gate=true` 下，复验 4 房间消失线索 1-shot（`full >= 0.85`）与中局换线索（`>= 0.85`），并记录 `tool.max_tool_auth() <= 0.10`（吃掉静态 `2×1` 目标不得误触发工具权限！）。
   - **通过标准**：`≥ 11/12` 行为达标且 `12/12` `tool_fp <= 0.10`。

4. **`S51_ro_ckpt`（只读查询与检查点字节一致）**：
   - 含活跃 `tool + wm_zone + episodic + cell_effort` 的统一 `Agent`：`prev_action=None` 零动作更新、只读查询零变异、跨 `missing / reconnect` 与推挤过程检查点逐字节一致（`12/12`）。

5. **`S51_core_regression`（统一 `Agent` 不退化抽检，`5940..=5951`）**：
   - `no_body 12/12 (0.0000)`、`cross >= 10/12`、`arcade WallBottom >= 0.45`（验证 `3×1` 刚性球拍零受损），加 `verify` 14 环境双模式检查点。

6. **`S51_chain_push_wall_probe`（下一代显式诊断墙探针 — `ExpectedWall`）**：
   - 双箱刚性列车推挤 `A B C . → . A B C`：记录单跳 `ContactToolTracker` 对间接第 2 节箱子 `C` 的 `tool_auth_at(C)`（预期 `≈ 0.0000`，诚实锚定多跳传递工具链墙）。

---

## 4. 停止条件与回退线

- 任何门 `FAIL` 均如实封板提交并打 tag **`stage5-1-v1`**（不改阈值、不挑种子）；至多允许 1 轮基于因果诊断的 `v2`（全新种子 `6040..=6051`）。
- 完整回退线：`git reset --hard stage5-0-v2`（commit `e5651cf`）。
