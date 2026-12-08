# Stage 4.0 预注册方案（已冻结）：Part D 上半场 — 非 2D 抽象感官流、延迟/间接工具归属与合取时序墙探针

- 日期：2026-12-08
- 状态：**已冻结**（先冻结提交，后改 Rust 代码）
- 回退基线：commit `24dda44`（tag `stage3-9-v2`，`5240..=5251`，`SpikingBinary 16/16 PASS` 保持不动）
- **全新未见确认种子**：**`5340..=5351`**（12 颗；`2140..=5251` 均已查看，禁止复用；数学预检仅使用独立设计种子 `9000..=9011`）
- 主线与参照：`Mode::SpikingBinary`（1-bit `{0, 1}` 稀疏脉冲）为唯一主线验收口径；`Mode::SparseScalar`（`sigmoid` `top-k`）仅作同种子对照单独报告，不替代主线。
- 路线定位：用户批准三步顺序的第 ② 步（D 部分）上半场；先验证非 2D 抽象通道与延迟/接触间接控制，并**诚实暴露单滞后/非耦合通路的真实失败墙**，为第 ③ 步最小可解释多区域 `ZoneGraph`（C1）确立定量准入门槛。Stage 4.1 随后推进 `EpisodicMemory` 在线闭环接入与多目标冲突/代价权衡。

---

## 1. 因果链、竞争解释与可分辨观测

### 因果链
1. **非 2D 多滞后归属（`ChannelAgency`）**：
   无序二值感官流 `obs_t[0..D]` + 实际已执行动作的轴突延迟环 `act_hist[1..=max_lag]`
   → 每通道自主世界预测器 `H_world`（6-bit 双轨自身历史 `12` 维 → `sparse_topk(H=64, K=8)` 稀疏脉冲群体，`lr_w = 0.28`，与快速基率 EMA `base_p, α=0.15` 严格按**结果前**折扣 Brier EMA `α_e=0.04` 因果择优）
   → 每 `(通道, 滞后 l)` 自我预测器 `H_self(l)`（`(prev_bit ∈ {0,1}, action a_{t-l} ∈ 0..na)` 的**互不相交**稀疏脉冲群体 `K_S = 4`，无动作间串扰；初值 unbiased `p = 0.50`，`lr_s = 0.05`）
   → 对称截断严格正常评分（Brier）`e(p, y) = min(1.0, 2.0 * (p - y)^2)` 竞争优势 `adv = e_w - e_s`
   → 复用**零改动**的 Stage 3.7 二阶 `AuthorityGate(min_gap = 2)`（区分平稳 `10%` 噪声与突发断线/重映射，等预测零加分，在线 Brier 校准）。
2. **2D 条件接触间接工具（`ContactToolTracker`）**：
   匿名二值视网膜 `obs_t` + 现有统一 `Agent::agency()` 在线学得的 `belief_peak()` 与 `query_local(prev_action)`（**零** oracle 坐标、**零** `"box"/"wall"/"ball"` 标签、兼容 `Rotate90`）
   → 仅当直接身体 `prev_self` 与相邻亮像素 `q = prev_self + d` 发生推挤接触且后方 `q2 = q + d` 物理空闲（`in_bounds && prev[q2] == 0`）、且 `q` 上一拍未自主运动时，比较 `H_tool`（互不相交 `K=4` 稀疏脉冲 `action → 5-way {L,R,U,D,STAY}` 接触预测器）与 `H_world`（默认 `STAY`）；非接触或后方被阻挡时 `adv = 0`（等预测零加分）
   → 复用**零改动**的二阶 `AuthorityGate(min_gap = 2)` 与局部地形 `tool_belief[w*h]`（推挤时随 `d` 输运，未推挤却消失立即清零，钉死后在 `belief[q] >= 0.30` 处直接向 `gate` 输送反证触发撤回）。

### 竞争解释与区分观测
- **H1（真因果归属假说）**：`ChannelAgency` 仅在真实可控通道及其精确滞后 `l*` 上建立高权限（`≥ 0.70`），所有周期/耦合环/不同基率随机噪声通道及错误滞后均被严格正常 Brier 评分与自主历史预测器压至 `≤ 0.10`；断线/重映射触发 `retractions ≥ 1`；`ContactToolTracker` 将可推箱子 `B` 与固定墙 `W`、自主弹球 `C` 及无工具空世界清晰分离。
- **H2（基率/幸存者偏差或 `lag=1` 伪相关假说）**：若仅靠偶然波动或滞后泄漏获胜，则 `rand10/25/50/90`、周期闪烁器或错误滞后将出现虚假 `auth > 0.10`，或 `max_lag = 1` 消融对照也能解延迟开关；对照实验直接排除。
- **H3（单滞后即可解任意时序控制假说）**：在零边际互信息的合取延迟通道 `XOR(a(t-1), a(t-4))` 与 `EQ(a(t-2), a(t-5))` 上，无跨滞后耦合的 `ChannelAgency` 必然停在 `≈ 0.00`（`ExpectedWall`），从而定量证明后续多区域 `ZoneGraph`（C1）具备不可替代的新能力边界。

### 声明的结构先验与在线学习边界
- **允许的任务无关结构先验**：`max_lag` 有限动作延迟环、互不相交稀疏脉冲动作标签线（权重 `w_out` 全从无偏 `p = 0.50` 或 `0.0` 起步）、`4`-邻域接触局部性、`q2` 空闲几何遮挡判断。
- **在线学得内容**：哪些通道可控、精确延迟 `l*`、动作到翻转/置位/推挤方向的映射（含重映射与 `Rotate90`）、自主历史周期、每条通路的一/二阶不确定性与可撤回权限。
- **核心学习器硬边界**：只接收二值感官活动、已执行 `prev_action`、缺失/重连中断；**无** `prev_action` 零动作更新；`missing()` 清空延迟环与瞬时历史；`query*(&self)` 严格只读不改状态；无主机历史重放；`S40_indirect_tool_2d` 闭环推箱阶段中，目标信标 `G` 为视网膜外显的静态 `2×2` 图形块，奖励 `+1.0` **仅**在箱子 `B` 到达 `G` 时触发（身体 `A` 踩 `G` 记 `0.0`），测试用最小推箱策略仅读取 `Agent` 在线 `belief_peak()`、`ContactToolTracker` 在线 `tool_peak()/query_push(a)` 与 `G` 位置，明确报告为**部件行为闭环验证**而非声称完整通用规划器。

---

## 2. 拟增模块与工程边界

- **新增** `crates/isla-core/src/stream.rs`（目标 `≤ 260` 行，含核心单测）：
  - `CausalRole { UnknownOrStatic, ExternalWorld, DirectSelf, DelayedOrIndirect }`
  - `StreamConfig`、`ChannelAgency`（100% 领域无关，**零** `(width, height)`、**零** 2D 邻接、**零** `vision.rs` 依赖）
  - `ContactToolTracker`（匿名 2D 条件接触间接工具跟踪器，**零**物体标签）
- **仅改 1 行** `crates/isla-core/src/lib.rs`：注册 `pub mod stream;`（`620 → 621` 行）。
- **零字节改动**：`graph.rs`、`zone.rs`、`events.rs`、`vision.rs`、`agency.rs`、`percept.rs` **全部 0 字节改动**；全仓保持**仅 1 个 `pub struct Agent`**。
- **行数上限**：`stream.rs ≤ 280` 行，`isla-core` 总行数 `≤ 4,085` 行。
- **新增** `crates/isla-bench/src/stage40.rs` 并在 `crates/isla-bench/src/main.rs` 注册 `stage40` 子命令。

---

## 3. 冻结验收门（确认种子 `5340..=5351`，共 5 项确认门 + 1 项显式墙探针）

> 确认门严格区分主线 `Mode::SpikingBinary` 与参照 `Mode::SparseScalar`；**探针 `S40_conjunctive_wall_probe` 仅作定量诊断记录，不通过调阈值伪装成通过门**。

1. **`S40_abstract_stream`（D1 非 2D 抽象感官流，零 2D 几何）**：
   - 16 个无序二值通道（4 动作）：`direct_set`、`direct_toggle`、`direct_noisy10`（平衡 `50%` 基率 + `10%` 独立翻转噪声）、`direct_reset`（或另一 `set` 键）、`blink_p4`、`blink_p5`、`ring3[0..3]`（周期 3 移位环）、`rand10`、`rand25`、`rand50`、`rand90`、`relay_rand50`（滞后 1 拍复制外部随机通道）、`const0`、`const1`。
   - 同种子运行：
     - (a) **角色与零误报**：4 个直接通道均识别为 `DirectSelf`（`direct_set/toggle/reset` 末权限 `≥ 0.70`；`direct_noisy10` 后半程均值 `≥ 0.60`），全部 12 个干扰/常量通道最大权限 `≤ 0.10`，`const0/const1` 判为 `UnknownOrStatic`，动态干扰判为 `ExternalWorld`。
     - (b) **零控制空世界**：全 16 通道为自主/随机/常量时，最大权限 `≤ 0.10`。
     - (c) **中局动作重映射**：`t=700` 将 `direct_set` 的激活键重映射至另一键 → 触发撤回（`ret ≥ 1`）、重新学会并交还（`hb ≥ 1`、末权限 `≥ 0.70`）。
     - (d) **非 2D 主动分歧查证（`na = 8`）**：单通道由 1/8 动作驱动，中局断开/重映射后，比较 `Disagreement`（`argmax_a query_disagreement(a)`）与 `RandomOnly` 的撤回确认延迟 `k_retract`；`Disagreement` 必须显著更快（均值 `k_dis < 0.5 * k_rnd`）。
     - (e) **非 2D 闭环效用控制**：利用 `query_channel(ch, 1, a)` 追逐目标通道效用，均值显著高于随机策略（`≥ 2.0×`）。
   - **通过标准**：`≥ 11/12` 种子满足 (a)(b)(c)(e)，且全 12 种子零控制空世界 `max_auth ≤ 0.10`（`12/12`）、`mean(k_dis) < 0.5 * mean(k_rnd)`。

2. **`S40_delayed_switch`（D2a 延迟远程开关 + `max_lag=1` 消融基线）**：
   - 8 通道无序流（4 动作，`max_lag = 6`）：`lag3`（`a(t-3)==0`）、`lag4`（`a(t-4)==1`）、`lag5_noisy10`（`(a(t-5) in {0,1}) ^ bern(0.10)`）、`blink_p4`、`blink_p5`、`rand25`、`rand50`、`const0`。
   - 同种子检查：
     - (a) **精确滞后恢复**：`lag3` 判 `DelayedOrIndirect` 且 `best_lag == 3`（末权限 `≥ 0.70`）；`lag4` 判 `DelayedOrIndirect` 且 `best_lag == 4`（末权限 `≥ 0.70`）；`lag5_noisy10` `best_lag == 5` 且后半程均值 `≥ 0.55`；全部错误滞后与干扰通道最大权限 `≤ 0.10`。
     - (b) **断线撤回（含贪婪闭环 `ε=0.10` 控制后断线）**：`lag4` 成熟后进入闭环控制（`ε=0.10` 保持点亮），随后剪断连线（恒 `0`）→ 必须撤回（`end_auth < 0.30 && ret ≥ 1`）。
     - (c) **延迟闭环点亮效用**：追逐 `lag4` 点亮率 `≥ 0.75` 且 `≥ 2.5×` 随机基线。
     - (d) **`max_lag = 1` 消融对照**：同种子 `max_lag = 1` 在 3 个延迟开关上最大权限均 `≤ 0.10`（证明无延迟环必然失败）。
   - **通过标准**：`≥ 11/12` 种子通过 (a)(b)(c)，且 `12/12` 种子 `max_lag=1` 消融 `≤ 0.10`。

3. **`S40_indirect_tool_2d`（D2b 2D 匿名接触推箱工具 + `Rotate90` + 钉死撤回 + 无工具空世界）**：
   - `16×10` 匿名二值视网膜，4 动作，分别测 `Identity`（偶种子）与 `Rotate90`（奇种子），直接身体 `A` 由未改动的统一 `Agent` 在线定位。
   - (a) **三角色分离**：同屏含 `Body A`（`1×1`）、可推 `Box B`（`1×1`）、两处悬空固定 `Wall W`（`1×1`，四周留空）、自主反弹 `Ball C`（`1×1`）→ `Agent` `local_auth ≥ 0.70`、`ContactToolTracker` 在 `Box B` 处 `tool_auth_at(B) ≥ 0.70`、在 `Wall W` 与 `Ball C` 处均 `≤ 0.10`。
   - (b) **无工具空世界对照**：移去 `Box B`（仅留 `A + W + C`）→ `max_tool_auth ≤ 0.10`。
   - (c) **闭环推箱达标**：仅当 `Box B` 到达目标信标 `G` 时记 `+1.0`（`A` 踩 `G` 记 `0.0`）；使用在线学得的 `tool_peak()` 与 `query_push(a)` 推箱，达标数 `≥ 3.0×` 随机策略（且 `≥ 4` 次/局）。
   - (d) **钉死撤回**：中局将 `Box B` 钉死在开阔处（后方空闲但推不动），继续尝试推挤 `Box B` → `gate.authority() < 0.30 && retractions ≥ 1`。
   - **通过标准**：`≥ 11/12` 种子通过 (a)(c)(d)，且 `12/12` 种子无工具空世界 `≤ 0.10`（`Identity` 与 `Rotate90` 均单独打印）。

4. **`S40_ro_ckpt`（只读查询与检查点字节一致）**：
   - `ChannelAgency` 与 `ContactToolTracker` 在 `missing()` / `reconnect()` / 无 `prev_action` 下 `action_updates == 0`、`query*(&self)` 零字节变异、中局 `save_bytes / load_bytes` 续行与末态字节逐比特一致。
   - **通过标准**：`12/12` 种子全过。

5. **`S40_core_regression`（统一 `Agent` 核心不退化抽检）**：
   - 鉴于 `graph/zone/events/vision/agency/percept` 0 字节改动，仍在新种子 `5340..=5351` 上执行 `verify` 全 14 环境双模式检查点验证 + Stage 4.0 中 `Agent` 核心单测，并抽检 `no_body`（`12/12 == 0.0000`）与 `cross`（`≥ 10/12`）确认新未见种子零意外。

6. **`S40_conjunctive_wall_probe`（显式诊断墙探针 — 非通过/失败修补门）**：
   - 同种子 `5340..=5351` 测试 3 个跨滞后合取通道：
     - `xor_lag1_lag4`: `((a(t-1) & 1) ^ (a(t-4) & 1))`（严格零单滞后边际互信息）
     - `eq_lag2_lag5`: `a(t-2) == a(t-5)`（4 动作相等，严格零单滞后边际互信息）
     - `and_lag1_lag4`: `a(t-1) == 0 && a(t-4) == 0`（含弱线性边际 `0.25 vs 0.00` 的参考合取）
   - 预期报告：`xor_lag1_lag4` 与 `eq_lag2_lag5` 最大权限均 `≈ 0.00`（标记 `ExpectedWall`），并记录 `and_lag1_lag4` 实际值与在线预测 Brier 分数，作为未来第 ③ 步最小 `ZoneGraph`（C1）的冻结基线墙。

---

## 4. 阴性结果含义、停止条件与回退线

- 若 `S40_abstract_stream` 在干扰/空世界出现 `auth > 0.10`，说明 Brier 竞争或 `H_world` 仍有偏差，必须先查明原因，禁止放宽阈值或删种子。
- 若 `S40_indirect_tool_2d` 出现 `ReafferenceField` 推箱贴身丢跟，先如实记录为 `FAIL` 并诊断根因，不得偷偷向 `ContactToolTracker` 注入 oracle 身体坐标。
- 若本轮有任何门 `FAIL`，先如实提交报告与 tag `stage4-0-v1`；至多允许 1 轮基于因果诊断的定点修复（`v2`，另开新种子 `5440..=5451`），绝不复用 `5340..=5351`。
- 完整回退线：`git reset --hard stage3-9-v2`（commit `24dda44`）。

---

## 5. 验证命令清单

- 远端（`ho229@192.168.0.102`，`/tmp/isla-s40` 用完即删，`RUSTFLAGS="-D warnings"`，`--locked --offline`）：
  1. `cargo test -j 2 -p isla-core --lib --locked --offline -- --test-threads=1`
  2. `cargo test -j 2 --workspace --locked --offline -- --test-threads=1`
  3. `cargo build --release -j 32 --locked --offline`
  4. `./target/release/isla-bench verify`
  5. `./target/release/isla-bench stage40 --out /tmp/isla-s40/stage4-0-results.json --threads 32`
- 本地：拉取 `docs/stage4-0-results.json`、记录 SHA-256、清理远端 `/tmp/isla-s40`、`git diff --check`、提交报告与 tag（不运行 `cargo fmt` / `cargo fmt --check`，不 push）。
