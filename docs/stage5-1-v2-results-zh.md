# Stage 5.1 v2 确认实验报告（`6040..=6051`，已封板）— `2/5 PASS`（`isla-core` 零改动；跨 `v1+v2` 24 种子双向解耦 **`18/24` vs 单向 `6/24`**、劫持降 **46.7×**）

- 日期：2026-12-08
- 预注册文档：[stage5-1-v2-prereg-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage5-1-v2-prereg-zh.md)（冻结 commit `6c141ed`）
- 历史对照：[stage5-1-results-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage5-1-results-zh.md)（tag `stage5-1-v1` `7d45747`，`5940..=5951`，`4/5 PASS` 双模式，保持不动）
- 原始 JSON：[stage5-1-v2-results.json](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage5-1-v2-results.json)
  - SHA-256：`a7f702f4b3c7e0856b440f156b57409b79375b5a48101e3118c56c0722c8f1c6`
- 确认种子：**`6040..=6051`**（12 颗全新未见种子；已查看，后续实验须从 **`6140..=6151`** 起步）
- 远端运行：`ho229@192.168.0.102`（`cargo -j 2 --test-threads=1`，`stage51 --threads 32`，耗时 `12.12s`，`/tmp/isla-s51v2` 已清理 `REMOTE_CLEAN`）
- 工程验证：`RUSTFLAGS="-D warnings"` **0 警告**；`26/26` 单测通过（`22 isla-core + 4 isla-bench`）；`VERIFY_OK envs=14 graph_modes=2`；`crates/isla-core/` **0 字节改动**（`4,409` 行，仅 **1 个 `pub struct Agent`**）；`git diff --check` 空。

---

## 1. 总表与 `v1 + v2` 24 种子汇总（主线 `SpikingBinary` 与参照 `SparseScalar` 分开报告）

### 主线 `Mode::SpikingBinary`（本轮 **`2/5 PASS`**）

| 门 ID | v1 (`5940..=5951`) | v2 (`6040..=6051`) | 结果 (v2) | 关键指标（v2 + 24 种子累计） |
|---|---:|---:|---|---|
| `S51_indirect_tool_2d_bidir` | **`11/12` (PASS)** | `7/12` *(vs 单向 `2/12`)* | **FAIL** | **跨 24 种子稳健因果优势**：双向 **`18/24 (75%)`** vs 同种子单向消融 **`6/24 (25%)`（`3.0×`）**；总推挤劫持 **`10/3,987 (0.25%)`**（v2 `5/1,957`）vs 单向 **`287/2,451 (11.71%)`（v2 `150/1,186`，降 `46.7×`！）**；闭环推箱 **`15.8`**（v1 `16.9`，均 **`16.35`** vs 单向 `6.95` [`2.35×`]、vs 随机 `0.2`、vs 无工具 `0.85`）；**`null=24/24 (0.0000)`、`wall_max=0.0000`、`ball_peak=0.0000`**。v2 5 颗未过：`s=6044/6046` 均为 `body=1.00, box=1.00, hij=0, caps=17/15` 仅 `nail` 未撤回；`s=6043/6047/6049` `caps=13/21/15` 且 **`nail` 全撤回**，仅 `t=1,520` 单拍快照瞬时掉权（`body=0.03/0.00` 或 `box=0.00`） |
| `S51_body_vs_tool_ident` | `0/12` | `0/12` | **FAIL** | (a) 刚性焊接 `2×1` 身体 **`12/12 (body=1.00, tool_max=0.0000)`**（24/24 满分，`naive_abl=0.00`）；(b) 出生贴合仅推挤 **`12/12 (0.0000)`**，`post_detach=0/12 (0.00)`；(c) **中途焊接 `Tool → Body` 全部 `12/12` 种子稳定成熟并急跌 `0.99 → 0.37`（`body=1.00`）**，仅停在 `0.37`（距 `< 0.30` 差 `0.07`，未触发 `ret >= 1`） |
| **`S51_multi_zone_coexist`** | **`12/12`** | **`12/12`** | **PASS** | `tool + wm_zone + episodic + cost_gate` 同步开启：**`vanished_4r=0.997`（v1 `1.000`）、`mid_switch=1.000`（24/24 满分）、`tool_fp_max=0.0000`（24/24 零误报）** |
| **`S51_ro_ckpt`** | **`12/12`** | **`12/12`** | **PASS** | 24/24 零动作更新、只读零变异、跨 `missing/reconnect` 检查点逐字节一致 |
| `S51_core_regression` | **PASS** (`wb=0.5024`) | `wb=0.4000` | **FAIL** | **`no_body=12/12 (0.0000)`**（累计 19 批 **`228/228`** 零虚假自我）、**`cross=11/12 (0.9575)`**；`arcade_wb=0.4000`（`0.194..0.593`，v1+v2 24 种子均 `0.4512`） |
| `S51_chain_push_wall_probe` *(探针)* | `0.0000` | **`0.0000`** | **WALL** | `ExpectedWall`：`box_B_max=0.000, distant_box_C_max=0.0000`（单跳 `prev[q2i]==0` 无法绑定双箱列车） |

### 参照 `Mode::SparseScalar`（本轮 **`3/5 PASS`**，不计为主线）

| 门 ID | 结果 | 关键指标 |
|---|---|---|
| `S51_indirect_tool_2d_bidir` | **FAIL** | `7/12` vs 单向 `2/12`，`null=12/12 (0.0000)`，`caps=15.7/0.2/1.0`（单向 `6.5`），`hij=5/1,952 (0.0026)` vs `136/1,101 (0.1235)`，`nail=10/12` |
| `S51_body_vs_tool_ident` | **FAIL** | `weld=12/12 (0.0000), birth push_only=12/12 (0.0000), post_detach=0/12, weld_shift=0/12 (0.99→0.37)` |
| `S51_multi_zone_coexist` | **PASS** | `12/12 (vanished=0.997, mid_switch=1.000, tool_fp=0.0000)` |
| `S51_ro_ckpt` | **PASS** | `12/12` |
| `S51_core_regression` | **PASS** | `no_body=12/12 (0.0000), cross=12/12 (0.9627), arcade_wb=0.4595`（v1+v2 24 种子均 `0.4844`） |

- 单核吞吐（`agent_bidir_16x10`，`16,384` 拍）：`SpikingBinary 22,212 ticks/s (45.02 us/tick)`；`SparseScalar 25,941 ticks/s (38.55 us/tick)`。

---

## 2. 诚实事后观察（已查看种子 `6040..=6051`）

1. **双向解耦效果极大但尚未做到 24/24 全稳**：
   - 把 `ContactToolTracker::detached_mask` 严格因果反馈给 `ReafferenceField` 后，**劫持率从 `11.71%` 压到 `0.25%`（46.7×）**，**闭环推箱翻倍（`6.95 → 16.35`）**，通过率从 **`6/24 → 18/24`（`3.0×`）**，且 **`24/24` 零误报（`wall/ball/null = 0.0000`）**。
   - 剩余 `6/24` 失分（v1 `5950` + v2 `6043/6044/6046/6047/6049`）几乎都已不再是推挤劫持（`hij = 0..1`），而是：(a) Phase 1 末尾单拍 `t=1,520` 偶发 `body_auth` 瞬时波动（3 颗，Phase 2 均拿到 `13–21` 分且 Phase 3 全部撤回），与 (b) `nail` 在 3 颗上未撤回（待 trace 核对是否因 `belief` 位置偏离或箱子贴角）。
2. **`weld_shift` 在真实 `Agent` 上全部 `12/12` 从 `0.99 → 0.37`**：
   - 说明中途焊接反证在完整 `Agent` 闭环里确实触发了（1 拍连动把二阶 `AuthorityGate` 从 `0.99` 砸到 `0.37`）；之所以停在 `0.37` 而未跌破 `0.30`，待验证假说是第 1 次连动清零 `detached` 后，后续步中 `ReafferenceField` 的 `belief_peak` 滑到焊接像素 `B` 上导致 `belief[q]` 失去邻格跟踪。`birth_touch post_detach = 0.00` 同样待验证是否在 `s=0..1` 未脱离推挤期间 `belief_peak` 停在了前缘像素 `B` 上。
3. **`arcade_wb` 24 种子均 `0.4512`（v1 `0.5024` / v2 `0.4000`；SS 均 `0.4844`）**：
   - 尚未在 `6040..=6051` 上跑同种子 `use_tool_zone=false` 对照，暂无法区分是 Pong 12 种子固有方差（`0.194..0.593`）还是 `use_tool_zone` 对 `ray_open` 的轻微影响，诚实标为未知。

按冻结止损线 [stage5-1-v2-prereg-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage5-1-v2-prereg-zh.md)（`6c141ed`）如实封板提交并打 tag **`stage5-1-v2`**（不刷 `v3`）。

*(声称边界：所有结果均为工程功能性实验，不宣称生物等价性或主观体验。)*
