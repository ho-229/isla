# Stage 5.2 v2 确认实验报告（`6240..=6251`，已封板）— `4/5 PASS` 双模式（Pong 球拍 **`0.000000`** 逐比特持平！多模态 `24/24` + 身体/工具反事实 `24/24` 全满分）

- 日期：2026-12-08
- 预注册文档：[stage5-2-v2-prereg-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage5-2-v2-prereg-zh.md)（冻结 commit `7b8bffa`）
- 历史对照：[stage5-2-results-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage5-2-results-zh.md)（tag `stage5-2-v1` `fe8986b`，`6140..=6151`，`3/5 PASS` SB / `4/5 PASS` SS，保持不动）
- 原始 JSON：[stage5-2-v2-results.json](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage5-2-v2-results.json)
  - SHA-256：`32c3c1b0f752625951e068bd179acb9f5a0976a29d386cd422de0d43e39a0028`
- 确认种子：**`6240..=6251`**（12 颗全新未见种子；已查看，后续 **Stage 5.3** 须从 **`6340..=6351`** 起步）
- 远端运行：`ho229@192.168.0.102`（`cargo -j 2 --test-threads=1`，`stage52 --threads 32`，耗时 `19.42s`，`/tmp/isla-s52v2` 已清理 `REMOTE_CLEAN`）
- 工程验证：`RUSTFLAGS="-D warnings"` **0 警告**；`27/27` 单测通过（`23 isla-core + 4 isla-bench`）；`VERIFY_OK envs=14 graph_modes=2`；`isla-core` 仅 [lib.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/lib.rs) **1 行改动**（`wins >= 2` 发育门控，`4,487` 行不变，仅 **1 个 `pub struct Agent`**）；`git diff --check` 空。

---

## 1. 总表（主线 `SpikingBinary` **`4/5 PASS`** / 参照 `SparseScalar` **`4/5 PASS`**）

### 主线 `Mode::SpikingBinary`（**`4/5 PASS`**）

| 门 ID | v1 (`6140..=6151`) | v2 (`6240..=6251`) | 结果 (v2) | 关键指标（v2） |
|---|---:|---:|---|---|
| **`S52_multimodal_2d_stream`** | `12/12` | **`12/12`** | **PASS** | 累计 **`24/24` 满分**：`2D_body/set/lag3/xor/eq = 1.00`，`occam/wrong/dist = 0.0000`，`null = 12/12`，`conj_abl = 12/12` |
| **`S52_dropout_and_blindfold`** | `12/12` | **`12/12`** | **PASS** | 累计 **`24/24` 满分**：`phantom = 0.0000 (12/12)`、`drop: body/live = 1.00`；蒙眼 `set/tog/lag4 = 1.00, dist = 0.0000, k_dis = 14.1 vs k_rnd = 19.1, hb = 1.00, cut = 0.00 (12/12)` |
| `S52_wall2_and_ident_fixed` | `ident 12 \| tool 9` | `ident 12 \| tool 8` | **FAIL** | **`ident` 累计 `24/24` 4 项全满分**（`weld=12/12, push=12/12, detach=12/12 [1.00], shift=12/12 [0.81→0.10]`）；`tool`：**`body=12/12`、`caps=12/12 (16.9 vs oneway 11.0)`、`null=12/12 (0.0000)`、`hij=0.0024 vs 0.1091`（降 `45.5×`）**、`bidir=8/12 vs oneway=7/12`（4 颗未过 `6240/6243/6246/6247` 均 `hij=0.0000, caps=16/17/15/9`；其中 `6240/6246/6247` `box=0.00`、`6243/6246` `nail=1.00`）。*跨 4 批 48 颗未见种子累计：`bidir 35/48 (73%)` vs `oneway 18/48 (38%)`。* |
| **`S52_ro_ckpt_multimodal`** | `12/12` | **`12/12`** | **PASS** | 累计 **`24/24` 满分** |
| **`S52_core_reg_pong_parity`** | `-0.0877` (FAIL) | **`+0.0000`** | **PASS** | **`no_body=12/12 (0.0000)`（累计连续 21 批 `252/252`！）**、**`cross=12/12 (0.9684)`**、**`arcade_wb tool=true: 0.4966 vs tool=false: 0.4966`（全部 12 颗 `max_abs_diff = 0.000000`！）** |
| `S52_cross_modal_xor_wall_probe` *(探针)* | `0.0000` | **`0.0000`** | **WALL** | `ExpectedWall`：`XOR(ext_ch(t-1), a_bit(t-2)) = 0.0000` |

### 参照 `Mode::SparseScalar`（**`4/5 PASS`**，不计为主线）

- `S52_multimodal_2d_stream`: **PASS `12/12`**；`S52_dropout_and_blindfold`: **PASS `12/12`**（`k_dis=11.1 vs k_rnd=19.1`）；`S52_ro_ckpt_multimodal`: **PASS `12/12`**；`S52_core_reg_pong_parity`: **PASS**（`no_body=12/12, cross=12/12 [0.9679], arcade_wb=0.4718 vs 0.4718 [max_abs_diff=0.000000]`）；`S52_wall2_and_ident_fixed`: **FAIL**（`ident 12/12`, `tool bidir=8/12 vs oneway=8/12, caps=17.0 vs 10.3, hij=0.0024 vs 0.1106`）。
- 单核吞吐（`agent_mm_16x10_8ch`）：`SpikingBinary 9,917 ticks/s (100.84 us/tick)`；`SparseScalar 10,227 ticks/s (97.78 us/tick)`。

按冻结止损线如实封板提交并打 tag **`stage5-2-v2`**（不刷 `v3`），立即转入第 2 步 **Stage 5.3（攻克下一代新墙，全新种子 `6340..=6351`）**。
