# Stage 5.2 v1 确认实验报告（`6140..=6151`，已封板）— `3/5 PASS` SB / `4/5 PASS` SS（全部 3 项多模态新门 + 全部 4 项身体/工具可辨性反事实均 **`12/12` 满分**！）

- 日期：2026-12-08
- 预注册文档：[stage5-2-prereg-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage5-2-prereg-zh.md)（冻结 commit `a390891`）
- 回退与历史基线：[stage5-1-v2-results-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage5-1-v2-results-zh.md)（tag `stage5-1-v2` `bc6b407`，`6040..=6051`）、`stage5-1-v1`（`7d45747`）、`stage5-0-v2`（`e5651cf`），均保持不动。
- 原始 JSON：[stage5-2-results.json](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage5-2-results.json)
  - SHA-256：`e8b2e5262f21b0aa4afdb44b6b8ebc140864f5cc77727dc289f909498aba472b`
- 确认种子：**`6140..=6151`**（12 颗全新未见种子；已查看，后续实验须从 **`6240..=6251`** 起步）
- 远端运行：`ho229@192.168.0.102`（`cargo -j 2 --test-threads=1`，`stage52 --threads 32`，耗时 `19.86s`，`/tmp/isla-s52` 已清理 `REMOTE_CLEAN`）
- 工程验证：`RUSTFLAGS="-D warnings"` **0 警告**；**`27/27` 单测通过**（`23 isla-core + 4 isla-bench`，新增 `multimodal_stream_partial_dropout_and_checkpoint_invariants` 双模式单测）；`VERIFY_OK envs=14 graph_modes=2`；`git diff --check` 空。
- 行数与边界：`agency.rs = 531 (≤536)`、`stream.rs = 338 (≤342)`、`lib.rs = 716 (≤735)`、`isla-core = 4,487 (≤4,515)`；`graph.rs / events.rs / percept.rs / vision.rs / zone.rs` 及历史 bench `stage36/40/41/50/51.rs` **0 字节改动**；全仓仅 **1 个 `pub struct Agent`**。

---

## 1. 总表（主线 `SpikingBinary` 与参照 `SparseScalar` 严格分开）

### 主线 `Mode::SpikingBinary`（**`3/5 PASS`**）

| 门 ID | 通过种子 / 要求 | 结果 | 关键指标 |
|---|---:|---|---|
| **`S52_multimodal_2d_stream`** *(新：同步多模态)* | **`12/12`** *(≥11)* | **PASS** | 同一 `Agent` 同步学会 **`2D_body=1.00`、`set=1.00`、`lag3=1.00`、`xor_1_4=1.00`、`eq_2_5=1.00`**；**`occam_max=0.0000`、`wrong_pair_max=0.0000`、`dist_max=0.0000`**；**联合空世界 `12/12 (0.0000)`**、**同种子合取消融 `12/12 (0.0000)`** |
| **`S52_dropout_and_blindfold`** *(新：部分缺测+蒙眼)* | **`12/12`** *(≥11)* | **PASS** | (a) 周期性 `stream=None` 缺测：`2D_body=1.00, live_ch=1.00`、**跨空档幽灵通道 `phantom_ok=12/12 (max=0.0000)`**；(b) 纯非 2D 蒙眼（`frame=None, stream=Some`）：**`set=1.00, tog=1.00, lag4=1.00, dist_max=0.0000`**，内置 `VerifyMode::Disagreement` 主动查证 **`k_dis=10.0`（均 `3.6` 查证拍）vs `k_rnd=13.2`**，重映射交还 **`1.00`**，剪线撤回 **`0.00 (12/12)`** |
| `S52_wall2_and_ident_fixed` *(Part 1 复验)* | ident **`12/12`** \| tool `9/12` | **FAIL** | **4 项身体/工具可辨性反事实全部 `12/12` 满分！** `weld_2x1=12/12 (0.0000)`、`birth push_only=12/12 (0.0000)`、**`birth post_detach: 0/12 → 12/12 (mean=1.00)`**、**`weld_shift (Tool→Body): 0/12 → 12/12 (0.99 → 0.00)`**。`indirect_tool_2d`：**`body=12/12 (1.00)`、`nail=12/12 (0.00, ret=1)`、`caps=12/12 (16.5 vs oneway 10.4)`、`wall/ball/null=12/12 (0.0000)`、`hij=0.0030 vs 0.1031`（降 34×）**；总通过 **`bidir=9/12` vs `oneway=5/12`**（3 颗 `s=6141/6143/6147` 仅在 `t=1,520` 单拍快照 `box=0.00`，但随后 Phase 2 拿到 `7/18/17` 分且 Phase 3 全部撤回） |
| **`S52_ro_ckpt_multimodal`** | **`12/12`** *(12/12)* | **PASS** | 全部 7 区同步开启：非法流输入零变异、`prev_action=None` 4 个学习器动作更新全 `0`、只读查询零变异、跨 `(None, Some)` / `(Some, None)` / `(None, None)` / `reconnect_multimodal` 检查点逐字节一致 |
| `S52_core_reg_pong_parity` | `wb=0.4667` vs `0.5544` | **FAIL** | **`no_body=12/12 (0.0000)`**（**累计连续 20 批 `240/240` 零虚假自我！**）、**`cross=11/12 (0.9703)`**、`arcade_wb (tool=true) = 0.4667 (≥0.45)`，但低于同种子 `tool=false = 0.5544` **`-0.0877`**（超 `-0.05` 容差 `0.0377`，`8/12` 种子偏低） |
| `S52_cross_modal_xor_wall_probe` *(探针)* | — | **WALL** | `ExpectedWall`：`XOR(ext_ch(t-1), a_bit(t-2))` `max_auth = 0.0000`（`12/12`） |

### 参照 `Mode::SparseScalar`（**`4/5 PASS`**，不计为主线）

| 门 ID | 结果 | 关键指标 |
|---|---|---|
| `S52_multimodal_2d_stream` | **PASS** | `12/12`（`body/set/lag3/xor/eq=1.00, occam/wrong/dist/null/conj_abl=0.0000`） |
| `S52_dropout_and_blindfold` | **PASS** | `12/12`（`phantom=0.0000, drop 1.00/1.00, bf 1.00/1.00/1.00, k_dis=9.8 vs k_rnd=11.5, hb=1.00, cut=12/12`） |
| `S52_wall2_and_ident_fixed` | **FAIL** | `ident 12/12`（4 项全满分：`detach=1.00, shift=0.99→0.00`）；`tool bidir=9/12` vs `oneway=5/12`（`caps=17.1 vs 9.8, hij=0.0030 vs 0.1022`，同 3 颗 `6141/6143/6147` 快照 `box=0.00`，Phase 2 `14/18/17` 且 `nail=12/12`） |
| `S52_ro_ckpt_multimodal` | **PASS** | `12/12` |
| **`S52_core_reg_pong_parity`** | **PASS** | `no_body=12/12 (0.0000), cross=12/12 (0.9580), arcade_wb tool=true:0.5220 vs tool=false:0.5260 (-0.0039, 6/12 更高)` |

- 单核吞吐（`agent_mm_16x10_8ch`，2D 16×10 + 8 路单滞后 + 8 路合取同步运行，`16,384` 拍）：`SpikingBinary 9,826 ticks/s (101.77 us/tick)`；`SparseScalar 10,088 ticks/s (99.13 us/tick)`。（注：纯 2D 任务 `stream_channels=0` 时不分配流模块，零额外开销。）

---

## 2. 跨 3 批 36 颗未见种子的墙 2 汇总与残余项诊断（事后描述）

1. **身体/工具 4 项可辨性反事实已从 `0/12` 全部拉至 `12/12`（双模式 `24/24`）**：
   - `agency.rs:324` 撤离第 1 拍后验消歧将 `birth_touch post_detach` 从 `0/12 → 12/12 (1.00)`，同时把 `oneway` 基线推箱从 `6.95` 拉升至 `10.4`；
   - `stream.rs` `self_dir` 刚性连动回退将 `weld_shift (Tool → Body)` 从 `0/12 (0.99→0.37)` 拉至 **`12/12 (0.99→0.00)`**。
2. **墙 2 跨 36 颗未见种子（`5940..=6151`）对比**：
   - `bidir`：**`27/36 (75%)`**（`11/12 + 7/12 + 9/12`）vs `oneway`：**`11/36 (31%)`**（`4/12 + 2/12 + 5/12`）；本轮 `body=12/12, nail=12/12, caps=12/12 (16.5)`，唯一未过的 3 颗（`6141/6143/6147`）均是 `t=1,520` 单拍快照 `box=0.00`（`hij=0.0000/0.0000/0.0087`）。
3. **关于 `arcade_wb` 残余差值（待查证）**：
   - 在 `SparseScalar` 上已完全拉平（`0.5220 vs 0.5260, -0.0039`），但在 `SpikingBinary` 上连续两批偏低（`6040..=6051: -0.1017 [9/12 负]`，`6140..=6151: -0.0877 [8/12 负]`，合计 `17/24` 偏低，均 `-0.095`）。
   - 待验证的候选原因：Pong（`base_hold=6`）中多像素球拍内部像素是否仍在其他路径（例如球拍与墙壁断开时 `comp` 外的残留像素、或 `ray_open` 碰到带 `detached=1` 的边框/球拍残格）受到 `ext_detached` 反馈影响；在未打印 Pong 实测 `detached` 命中计数前标为未知。最简工程隔离选项之一也是让 `tool_feedback` 仅在 `self` 刚推过或非大球拍时生效，或在定位真实误标像素后再修复（待 `v2` 或下一阶段确认）。

按冻结预注册纪律如实封板提交并打 tag **`stage5-2-v1`**（不改阈值、不挑种子）。

*(声称边界：所有结果均为纯 CPU、零反向传播、任务无关的工程功能实验，不宣称生物等价性或主观体验。)*
