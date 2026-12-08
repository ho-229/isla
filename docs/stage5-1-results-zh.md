# Stage 5.1 v1 确认实验报告（`5940..=5951`，已封板）— `4/5 PASS`（墙 2 首战即 `11/12` 击穿！劫持率降 **44×**、闭环推箱翻倍至 **`16.9`**）

- 日期：2026-12-08
- 预注册文档：[stage5-1-prereg-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage5-1-prereg-zh.md)（冻结 commit `e20f76e`）
- 回退基线：[stage5-0-v2-results-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage5-0-v2-results-zh.md)（tag `stage5-0-v2` `e5651cf`，`5840..=5851`，`5/6 PASS`）；历史对照 `stage4-0-v2`（`7e08791`，`S40_indirect_tool_2d 6/12` SB / `7/12` SS），保持不动。
- 原始 JSON：[stage5-1-results.json](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage5-1-results.json)
  - SHA-256：`056107694811676b780226e403cdcf1937dd2cd3fdcc576a3c88452eddebf597`
- 确认种子：**`5940..=5951`**（12 颗全新未见种子；已查看，后续 `v2` 须从 **`6040..=6051`** 起步）
- 远端运行：`ho229@192.168.0.102`（`cargo -j 2 --test-threads=1`，`stage51 --threads 32`，耗时 `11.61s`，`/tmp/isla-s51` 已清理 `REMOTE_CLEAN`）
- 工程验证：`RUSTFLAGS="-D warnings"` **0 警告**；`26/26` 单测通过（`22 isla-core + 4 isla-bench`，含 `ContactToolTracker` 出生焊接零误报、中途焊接撤回、钉死撤回双模式单测）；`VERIFY_OK envs=14 graph_modes=2`；`git diff --check` 空。
- 行数与边界：`stream.rs = 319 (≤330)`、`agency.rs = 531 (≤540)`、`lib.rs = 657 (≤672)`、`isla-core = 4,409 (≤4,440)`；`graph.rs / events.rs / percept.rs / vision.rs / zone.rs` 与历史 bench `stage36/40/41/50.rs` **0 字节改动**；全仓仅 **1 个 `pub struct Agent`**。

---

## 1. 总表（主线 `SpikingBinary` 与参照 `SparseScalar` 分开报告）

### 主线 `Mode::SpikingBinary`（**`4/5 PASS`**）

| 门 ID | 通过种子 / 要求 | 结果 | 关键指标 |
|---|---:|---|---|
| **`S51_indirect_tool_2d_bidir`** *(击穿墙 2)* | **`11/12`** *(≥11)* | **PASS** | **双向 `11/12` vs 同种子单向消融 `4/12`（`+7/12` 因果增益）**；**`null=12/12 (0.0000)`**、**`body=1.00 (12/12)`、`box=1.00 (12/12)`、`wall_max=0.0000`、`ball_peak=0.0000`**；**闭环推箱 `caps = 16.9`（vs 单向消融 `7.1` [`2.38×`]、vs 随机 `0.2`、vs 无工具 `0.7`）**；**推挤劫持率骤降：`5/2,030 = 0.0025`（种子均 `0.0031`）vs 单向 `137/1,265 = 0.1083`（种子均 `0.1099`，降 44×）**；`nail=11/12`（唯一未过：`s=5950` `body=1.00, box=1.00, caps=16/0/1, nail=0.94→0.94 [0], hij=4/130`） |
| `S51_body_vs_tool_ident` | `weld 12/12`, `push 12/12`, `detach 0/12`, `shift 0/12` | **FAIL** | (a) 刚性焊接 `2×1` 身体 **`12/12`（`body=1.00, tool_max=0.0000`）**（`naive_abl=0.00`）；(b) 出生贴合仅推挤 **`12/12 (0.0000)`**；(b) `post_detach=0/12` 与 (c) `weld_shift=0/12`（`0.00→0.00`）因 `stage51.rs` 测试脚本 `reconnect()` 后第 `s=0` 拍尚未完成 `ReafferenceField` 2 拍重锚（详见 §2） |
| **`S51_multi_zone_coexist`** | **`12/12`** *(≥11)* | **PASS** | 统一 `Agent` 同时开启 `tool + wm_zone + episodic + cost_gate`：**`vanished_4r = 1.000`（`288/288`）、`mid_switch = 1.000`（`192/192`）、`tool_fp_max = 0.0000`（`12/12`）** |
| **`S51_ro_ckpt`** | **`12/12`** *(12/12)* | **PASS** | 无动作零更新（`tool` 与 `agency` 均为 `0`）、只读查询零字节变异、跨 `missing/reconnect` 与推挤过程检查点逐字节一致 |
| **`S51_core_regression`** | **`PASS`** | **PASS** | **`no_body = 12/12 (0.0000)`**（累计 18 批 **`216/216`** 零虚假自我）、**`cross = 11/12 (0.9576)`**、**`arcade_wb = 0.5024`**（`3×1` 刚性 Pong 球拍零受损） |
| `S51_chain_push_wall_probe` *(探针)* | — | **WALL** | `ExpectedWall`：`distant_box_C_max = 0.0000`（注：同因 `reconnect` 后未等 2 拍重锚，`box_B_max = 0.000`，将在 `v2` 中补齐锚定步复测） |

### 参照 `Mode::SparseScalar`（**`4/5 PASS`**，不计为主线）

| 门 ID | 结果 | 关键指标 |
|---|---|---|
| `S51_indirect_tool_2d_bidir` | **PASS** | **`11/12`** vs 同种子单向消融 `4/12`，`null=12/12 (0.0000)`，`body=1.00, box=1.00, wall/ball=0.0000, caps=16.9/0.2/0.7`（单向 `7.2`），`nail=11/12`，总劫持 **`5/2,030 (0.0025)` vs `135/1,259 (0.1072)`** |
| `S51_body_vs_tool_ident` | **FAIL** | `weld_2x1=12/12 (body=1.00, tool_mx=0.0000), birth push_only=12/12 (0.0000), post_detach=0/12, weld_shift=0/12` |
| `S51_multi_zone_coexist` | **PASS** | `12/12 (vanished=1.000, mid_switch=1.000, tool_fp=0.0000)` |
| `S51_ro_ckpt` | **PASS** | `12/12` |
| `S51_core_regression` | **PASS** | `no_body=12/12 (0.0000), cross=12/12 (0.9579), arcade_wb=0.5093` |

- 单核吞吐（`agent_bidir_16x10`，`16,384` 拍）：`SpikingBinary 22,688 ticks/s (44.08 us/tick)`；`SparseScalar 26,422 ticks/s (37.85 us/tick)`。

---

## 2. `S51_body_vs_tool_ident` 事后诊断（严格标为测试脚本重锚时序缺陷）

- 底层 `ContactToolTracker` 的出生焊接零误报与中途焊接撤回已在 `stream::tests::contact_tool_tracker_learns_push_ignores_wall_and_retracts_on_nail` 双模式通过。
- 在 [stage51.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-bench/src/stage51.rs) 的 `run_ident`（b）（c）及 `chain_push` 探针中，每回合调用 `ag.reconnect(fr)` 后**立即在第 `s=0` 拍执行唯一一次撤离或跨空隙贴近**；而 `ReafferenceField` 在 `reconnect()` 清空瞬态信念后需要 `2` 拍物理位移（`has_prev1 → has_prev2 → anchor`）才能重新锚定 `self_pos`，导致 `s=0, 1` 时 `sp == None`，脱离步骤被跳过、`detached[B]` 全程保持 `0`。
- 按预注册纪律先如实封板提交 **`stage5-1-v1`**（`4/5 PASS`），下一步执行**零 `isla-core` 改动**的 `stage5-1-v2`（仅在 `stage51.rs` `run_ident` 中补齐 `reconnect()` 后重锚步与 `naive_abl` 单向连续推挤对照），在全新未见种子 **`6040..=6051`** 上完成确认。

*(声称边界：所有结果均为任务无关的工程功能实验，不宣称生物等价性或主观体验。)*
