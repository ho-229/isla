# Stage 5.0 v1 确认实验报告（`5740..=5751`，已封板）— `3/6 PASS`（两项 C1 新区域首战双双 `12/12` 击穿墙 1 与墙 3；`conflict` `0/12 → 11/12`）

- 日期：2026-12-08
- 预注册文档：[stage5-0-prereg-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage5-0-prereg-zh.md)（冻结 commit `c8002c9`）
- 回退与历史基线：[stage4-1-v2-results-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage4-1-v2-results-zh.md)（tag `stage4-1-v2` `1adfc48`，`5640..=5651`，`2/6 PASS`）与 [stage4-0-v2-results-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage4-0-v2-results-zh.md)（tag `stage4-0-v2` `7e08791`，`5440..=5451`，`4/5 PASS`），历史失败门均保持不动。
- 原始 JSON：[stage5-0-results.json](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage5-0-results.json)
  - SHA-256：`249d85ab1f87b89bff737b069822adffd12e07759da0af5291f70d3e2974e9be`
- 确认种子：**`5740..=5751`**（12 颗全新未见种子；已查看，后续若做 `v2` 须从 **`5840..=5851`** 起步）
- 远端运行：`ho229@192.168.0.102`（`cargo` 命令 `-j 2`、`--test-threads=1`、`stage50 --threads 32`，耗时 `11.24s`，`/tmp/isla-s50` 已立即删除确认 `REMOTE_CLEAN`）
- 工程验证：`RUSTFLAGS="-D warnings"` **0 警告**；`26/26` 单测通过（`22 isla-core + 4 isla-bench`）；`VERIFY_OK envs=14 graph_modes=2`；`git diff --check` 空。
- 行数与边界：`percept.rs=469 (≤476)`、`vision.rs=591 (≤605)`、`lib.rs=647 (≤660)`、`zone.rs=715 (≤730)`、`isla-core=4,332 (≤4,375)`；`graph.rs (897) / events.rs (223) / agency.rs (523) / stream.rs (267)` **0 字节改动**；全仓仅 **1 个 `pub struct Agent`**。

---

## 1. 总表（主线 `SpikingBinary` 与参照 `SparseScalar` 严格分开）

### 主线 `Mode::SpikingBinary`（**`3/6 PASS`**）

| 门 ID | 通过种子 / 要求 | 结果 | 关键指标（均值 / 区间） |
|---|---:|---|---|
| **`S50_conjunctive_xor_eq`** *(C1 墙 1)* | **`12/12`** *(≥11)* | **PASS** | `xor_1_4 = 1.0000` (`min 1.0000`)、`eq_2_5 = 1.0000` (`min 1.0000`)、`and_1_4 = 0.9088` (`0.7716..1.0000`)、`xn10_2h = 0.7779` (`0.5654..0.8619`)；**错滞后对 `wrong_max = 0.0000`**、**单滞后奥卡姆静默 `occam_max = 0.0000`**（同期单滞后 `ChannelAgency` `direct=1.0000, lag4=1.0000`）、**干扰 `dist_max = 0.0000`**、**空世界 `12/12 (0.0000)`**、**单滞后消融 `12/12 (0.0000)`**；闭环 `ctrl = 0.9557` vs `rnd = 0.5009`；剪线 **`1.0000 → 0.0000 (12/12)`** |
| **`S50_vanished_cue_wm`** *(C1 墙 3)* | **`12/12`** *(≥11)* | **PASS** | 4 房间消失线索 **`0.9931`** (`0.9583..1.0000`) vs `no_wm = 0.2083` (**`+78.5pp`**)；中局换线索 **`1.0000`** (`12/12` 全对)；跨 `reconnect()` 隔离 **`12/12`**（活跃比特严格为 `0`） |
| `S50_cleanup_mem` *(Part D 收尾)* | `oneshot 0/12`, **`conflict 11/12`** | **FAIL** | `oneshot` 行为 **`full = 1.0000 (288/288)`、`1st_ret = 1.0000 (48/48)`** vs `no_epi = 0.2465` / `no_dg = 0.3125`；**新奇度大幅压低** `nov_mean = 0.0408`（**`11/12 < 0.25`**，仅 `s=5743` 为 `0.2699`）；仅 `mem_auth = 0.0830 (max 0.3987)` 未过。**`conflict` 由 `0/12` 跃升至 `11/12` 达标**：`hce = 12/12`、`conf = 0.8734 → 0.4126`、`r0 = 0.9896`、`r1 = 1.0000`、噪声撤回 `0.9371 (min 0.7873) → 0.1560 (12/12)`（仅 `s=5751` 比值 `0.4164/0.8310 = 0.5011` 超 `<0.50` 线 `0.0011`） |
| `S50_cleanup_cost_rev` *(Part D 收尾)* | `effort 10/12`, `rev_vcost 5/12` | **FAIL** | `effort`：`9/12 → 10/12`（`detour_2h = 1.0000 [144/144, +17.33 vs -6.30]`、`open_r = 0.9167`、`mud_s_2h = 0.7564`、**`12/12` 净效用全胜 `18.86 vs 14.73`**；仅 `s=5741 = 0.692 [18/26]` 与 `s=5751 = 0.615 [16/26]`）；`rev_vcost`：`pre_a = 0.9896`、`haz = 0.0023`、`v_eff = 7.50 / 14.40 / 68.38`、`norm = 0.0000 (12/12)`、`post_b = 0.4740`（4 颗 `1.00`、1 颗 `0.812`、1 颗 `0.562`、1 颗 `0.312`、5 颗 `0.000`） |
| **`S50_ro_ckpt`** | **`12/12`** *(12/12)* | **PASS** | `ConjunctiveDelayZone` 与含 `ContextMemoryZone + EpisodicMemory + cell_effort` 的统一 `Agent`：`prev_action=None` 零动作更新、只读查询零字节变异、跨 `missing/reconnect` 检查点逐字节一致 |
| `S50_core_regression` | `no_body 12/12`, `cross 12/12`, `wb 0.4357` | **FAIL** | **`no_body = 12/12 (0.0000)`**（累计 16 批 **`192/192`** 零虚假自我）、**`cross = 12/12 (0.9654, post_cross=0.9807)`**；`arcade_wb rate_2h = 0.4357`（`0.242..0.680`，`rate_1h = 0.4449`，较 `0.45` 差 `0.0143`） |
| `S50_xor3_wall_probe` *(诊断墙)* | — | **WALL** | `ExpectedWall`：`XOR(a(t-1), a(t-3), a(t-5))` 成对 `ConjunctiveDelayZone` `max_auth = 0.0000`（`12/12`） |
| `S50_long_blank_wm_probe` *(诊断墙)* | — | **WALL** | `ExpectedWall`：`65` 拍超长空白延迟（超 `γ=0.975, θ=0.25` 约 `54` 拍窗）`acc = 0.0417`、`wm_active = 0/12` |

### 参照 `Mode::SparseScalar`（**`4/6 PASS`**，仅作对照不计为主线）

| 门 ID | 结果 | 关键指标 |
|---|---|---|
| `S50_conjunctive_xor_eq` | **PASS** | `12/12`（`xor=1.0000, eq=1.0000, and=0.9088, xn10_2h=0.7760, wrong/occam/dist/null/single_abl = 0.0000, ctrl=0.9557 vs 0.5009, cut=1.0000→0.0000 [12/12]`） |
| `S50_vanished_cue_wm` | **PASS** | `12/12`（`vanished_4r=0.9931 vs 0.2083, mid_switch=1.0000, reconnect_iso=12/12`） |
| `S50_cleanup_mem` | **FAIL** | `oneshot=0/12 (full=1.0000, 1st=1.0000, nov_mean=0.0408 [11/12 < 0.25, max=0.2699], ma=0.0740)` \| `conflict=11/12 (hce=12/12, c=0.8734→0.4126, r0=0.9896, r1=1.0000, ns=0.9352→0.1518 [12/12])` |
| `S50_cleanup_cost_rev` | **FAIL** | `effort=10/12 (R=0.9010, mudS=0.7500, net=18.89 vs 14.59 [12/12], det=1.0000 [17.34/-6.28])` \| `rev_vcost=4/12 (A=0.9896, B=0.4375, haz=0.0023, veff=7.50/14.40/68.25, norm=0.0000)` |
| `S50_ro_ckpt` | **PASS** | `12/12` |
| `S50_core_regression` | **PASS** | `no_body=12/12 (0.0000), cross=12/12 (0.9615), arcade_wb=0.4828` |
| `S50_xor3_wall_probe` / `S50_long_blank_wm_probe` | **WALL** | `xor3 max_auth = 0.0000`；`65`-tick blank `acc = 0.0000, wm_active = 0/12` |

### 单核吞吐（`16,384` 拍）

- `SpikingBinary conj_8ch_lag6`：**`24,048 ticks/s`**（`41.58 us/tick`）
- `SparseScalar conj_8ch_lag6`：`27,915 ticks/s`（`35.82 us/tick`）

---

## 2. 两道 Part D 墙的定量前后对比（主线 `SpikingBinary`）

| 能力墙 | Stage 4.x 基线（`5340..=5651`） | Stage 5.0 v1（`5740..=5751`） | 净变化 |
|---|---|---|---|
| **墙 1：合取延迟 `XOR(1,4)` / `EQ(2,5)`** | `0.0000` / `0.0000`（24 种子） | **`1.0000` / `1.0000`（`12/12`）**，单滞后奥卡姆 `0.0000` | **`+1.0000`** |
| **墙 3：消失线索 4 房间 1-shot** | `0.192–0.196`（24 种子） | **`0.9931`（`12/12`）**，中局换线索 **`1.0000`** | **`+79.7pp`** |
| *Part D 收尾*：`conflict` 冲突反转与撤回 | `0/12`（`hce=0/12`） | **`11/12`（`hce=12/12, ns=0.94→0.16 [12/12]`）** | **`+11/12`** |
| *Part D 收尾*：新奇房间 `novel_conf < 0.25` | `2/12`（`max=0.618`） | **`11/12`（`mean=0.0408, max=0.2699`）** | **`+9/12`** |

---

## 3. 未过 3 门的诚实事后诊断（严格标为已查看数据 `5740..=5751` 的事后描述）

1. **`S50_cleanup_mem` — 仅 `oneshot.mem_auth = 0.0830` 未过（`conflict` 已 `11/12` 达标、`oneshot` 行为 `288/288` 满分、新奇拒绝 `11/12`）**：
   - 在 [stage50.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-bench/src/stage50.rs#L396-L403)（`conflict`）中，平衡暴露 `+1/-1` 时 `monitor.memory` **`12/12` 成熟至 `0.787..1.000`（均 `0.9371`）**，证明轮换 4 方向锚定后 `memory` 权限门本身工作正常。
   - 在 [stage50.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-bench/src/stage50.rs#L374-L386)（`oneshot`）中，智能体在 24 轮自由对局里 **100% 贪婪命中 `+1.0`（12× `H=+1` + 12× `V=+1`）**，将无上下文替代解释 `val_net`（[vision.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/vision.rs#L315-L321)）也推向 `H ≈ +1, V ≈ +1`。按**等预测零加分**规则（[lib.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/lib.rs#L289-L292)），这 24 次自采样全胜不给 `epi_mem` 增加相对优势；随后 20 次探测（`round=0..5`）中 `round=0,2,4`（12 次）仍是全 `+1.0` 平局，**仅有 8 次 `-1.0` 可分辨反例**，不足以让二阶 `AuthorityGate`（Wilson LCB `z=1.96`）单独越过 `0.70` 成熟线。这是“自采样正例不虚增相对信任”原则在测验设计上的直接体现。
2. **`S50_cleanup_cost_rev` — `effort 10/12`（差 1 颗）与 `rev_vcost 5/12`**：
   - `effort`：`12/12` 种子净效用全胜（`18.86 vs 14.73`）、`detour_2h = 1.0000 (144/144)`；仅 `s=5741 (mud_s_2h = 18/26 = 0.692)` 与 `s=5751 (16/26 = 0.615)` 略低于 `0.70`。
   - `rev_vcost`：`norm = 0.0000 (12/12)`、`v_eff = 7.50 / 14.40 / 68.38`、`pre_a = 0.9896`、`haz = 0.0023` 全优；反转后 `post_b` 呈双峰（4 颗 `1.000`、1 颗 `0.812`、1 颗 `0.562`、1 颗 `0.312`、5 颗 `0.000`：`5741/5742/5744/5749/5751`）。待追踪的两个竞争解释：(a) 前 16 轮连吃 `H (+1.00)` 将慢语义 `val_net(H)` 拉高，而反转后 `H` 仍为正效用 `+0.20`（未翻负），混合打分下 `H` 压过仅 1-shot `+0.30` 的 `V`；(b) 空房间上下文全 `0` 下 `H` 与 `V` 偶发 DG 神经元共享，在覆盖 `H: +1.00→+0.20` 时把 `V` 一并下拉至 `< +0.20`。*在未做逐拍 trace 核对前，此处明确标为待验证假说。*
3. **`S50_core_regression` — `arcade_wb = 0.4357`（较 `0.45` 差 `0.0143`；参照 `SparseScalar = 0.4828 PASS`）**：
   - `no_body = 12/12 (0.0000)`（16 批累计 **`192/192`**）与 `cross = 12/12 (0.9654)` 全过；`agency.rs` 与 `graph.rs` 0 字节改动。待确认 `0.4357` 是 12 颗新种子的随机波动（`min=0.242, max=0.680`），还是 `use_wm_zone=true` 在 Pong 下产生了意外副作用（尚未做同种子 `use_wm_zone=false` 对照，标为未知）。

---

## 4. 诚实边界与未解决墙

- **功能类比声明**：`EpisodicMemory` 的稀疏模式分离（`DG`）、`ContextMemoryZone`（带侧抑制重置与 `γ=0.975` 指数衰减的持久活动区）与 `ConjunctiveDelayZone`（两两动作延迟符合检测区）均为**任务无关的工程功能模块**，不宣称与生物海马齿状回、前额叶微回路或皮层树突的生物学等价性，也不涉及主观体验。
- **已接入与独立模块边界**：`ContextMemoryZone` 已接入统一 `Agent` / `VisualFrontend`（`CoreConfig::use_wm_zone`，默认 `true`，可单开关消融）；`ConjunctiveDelayZone`（`zone.rs`）与 `ChannelAgency` / `ContactToolTracker`（`stream.rs`）当前为独立可组合的抽象流模块，尚未并入统一多模态前端。
- **仍未跨越的定量墙**：
  1. **墙 2（Stage 4.0，未动）**：无色刚性推挤 `A B . → . A B` 的身体/工具双向解耦（`S40_indirect_tool_2d 6/12` SB / `7/12` SS）。
  2. **下一代墙 1b（本轮探针）**：3 阶及以上合取延迟 `XOR(t-1, t-3, t-5)`（`0.0000`）。
  3. **下一代墙 3b（本轮探针）**：超长空白工作记忆 `65` 拍（被动衰减至 `0/12` 活跃，`acc = 0.0417`）。

按冻结预注册 [stage5-0-prereg-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage5-0-prereg-zh.md) 纪律，如实封板提交并打 tag **`stage5-0-v1`**（不改阈值、不挑种子）。
