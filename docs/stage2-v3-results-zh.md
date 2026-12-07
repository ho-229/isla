# Stage 2 v3 评测结果报告（全新未见种子 `3040..=3051`）

- 日期：2026-12-07
- 对应冻结预注册：[stage2-v3-sensory2d-prereg-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage2-v3-sensory2d-prereg-zh.md)（commit `a06d7d9`，SHA-256 `6605013049221f42d08f18c9f3f3bb8b37cab8ea01e073f31b895d7ef08b49f4`）
- 原始证据 JSON：[stage2-v3-results.json](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage2-v3-results.json)（166 KB，SHA-256 `8af937958742a0145a63928b7feea8f775289d500425b5488e67cdb43b673a22`）
- 运行环境：`ho229@192.168.0.102`（`RUSTFLAGS="-D warnings"`，`--locked --offline -j 32`，测试 `--test-threads=1`；`stage2 --threads 32` 总耗时 **5.37s**；远端 `/tmp/isla-s2v3` 已清理）
- 已查看种子：`3040..=3051`（后续 Stage 2 v4 须改用全新未见种子 **`3140..=3151`**）
- **总判定：工程硬门 `S2E` 全 PASS（`graph.rs` 0 字节改动 `879` 行、`isla-core` `2,487` 行 `< 2,500`、0 警告、13/13 单测、`VERIFY_OK envs=14 graph_modes=2`），**首次通过 Stage 2 行为门 `S2A_wall-bottom`（`0.6115`, `diff=+0.4422` vs rand，`11/12` 种子 `≥0.50`、峰值 `0.84`）**，单核吞吐翻倍至 **45k–66k ticks/s**；其余行为门如实保留 FAIL，且全线指标较 v2 大幅抬升。**

---

## 1. 事前冻结验收门（v2 `2940..=2951` vs v3 `3040..=3051`，门槛零放宽）

| 门 ID | 冻结门槛 | v2 (`2940..`) | v3 (`3040..`) | 判定 |
|---|---|---|---|---|
| `S2A_wall-side` | `2h≥0.55 & +0.25` | `0.3427` (`+0.1489`) | **`0.5006`** (`1h=0.5436`, vs `rand 0.1693`, **`+0.3313`**, 峰 `0.71`), `sf=0.985`, `gev=804` | **FAIL** |
| `S2A_wall-bottom` | `2h≥0.55 & +0.25` | `0.2304` (`+0.0366`) | **`0.6115`** (`1h=0.5951`, vs `rand 0.1693`, **`+0.4422`**, 峰 `0.84`), `sf=0.918`, `gev=1105` | **PASS** |
| `S2A_bricks-side` | `2h≥0.50 & +0.25` | `0.2616` (`+0.0835`) | **`0.3215`** (`1h=0.4496`, vs `rand 0.2094`, `+0.1121`, 峰 `0.61`, `bricks=23.6`), `sf=0.992` | **FAIL** |
| `S2A_bricks-bottom` | `2h≥0.50 & +0.25` | `0.2466` (`+0.0685`) | **`0.3571`** (`1h=0.4654`, vs `rand 0.2094`, `+0.1477`, 峰 `0.73`, `bricks=27.0`), `sf=0.941` | **FAIL** |
| `S2B_arcade_polarity` | `B-rand≥0.20, A2≥0.55, zw=12/12` | `0.389 / 0.433 / 0.340` | **`A1=0.528 B=0.506` (`rand=0.197, +0.309`) `A2=0.482`** (`ss=0.506/0.500`), `diff=0/12, zw=12/12, gev=1144` | **FAIL** |
| `S2C_grid-pillars-a_id` | `prec≥0.70 & net≥+15` | `0.2500 / +0.2` | `prec=0.3202 net=+5.2` (`no_respawn +0.2; rand -1.3`), `sf=0.998, gev=2967` | **FAIL** |
| `S2C_grid-pillars-a_rot90` | `prec≥0.70 & net≥+15` | `0.0417 / -0.1` | `prec=0.4037 net=+5.6` (`no_respawn -0.2; rand +0.5`), `sf=0.998, gev=3810` | **FAIL** |
| `S2C_grid-pillars-a_rev180` | `prec≥0.70 & net≥+15` | `0.1667 / +0.5` | `prec=0.4167 net=+4.7` (`no_respawn -1.1; rand +1.1`), `sf=0.998, gev=3302` | **FAIL** |
| `S2C_grid-bar-b_id` | `prec≥0.70 & net≥+15` | `0.1944 / +0.2` | `prec=0.4464 net=+3.3` (`no_respawn -0.3; rand +2.3`), `sf=0.995, gev=3308` | **FAIL** |
| `S2C_grid-bar-b_rot90` | `prec≥0.70 & net≥+15` | `0.0000 / +0.0` | `prec=0.3725 net=+3.8` (`no_respawn -0.5; rand -0.3`), `sf=0.996, gev=4018` | **FAIL** |
| `S2C_grid-bar-b_rev180` | `prec≥0.70 & net≥+15` | `0.0833 / +0.2` | `prec=0.2897 net=+1.5` (`no_respawn -0.2; rand +0.8`), `sf=0.996, gev=3168` | **FAIL** |
| `S2D_grid_rotate` | `diff≥10/12, rec≥10/12, zw=12/12, net>+5` | `diff=0/12, [-0.2,-0.1,0.0]` | `diff=0/12, rec_ok=0/12, zw=12/12, net=[+1.5,+0.0,-0.1] (ss=[1.5,0.0,-0.1])` | **FAIL** |
| `S2E` 工程门 | 0 警告、`verify`、`graph.rs` 0 改动、`<2500` | `2,401` 行 | `2,487` 行、`graph.rs` 0 改动 (`879` 行)、13/13 单测、`VERIFY_OK` | **PASS** |

- **单核 release 吞吐（较 v2 约翻倍）**：
  - `wall-side`：**61,359 ticks/s**（`16.30 µs/tick`，`gev=1788`，`mean_edge_visits=201.2`）
  - `bricks-side`：**65,644 ticks/s**（`15.23 µs/tick`，`gev=1210`，`mean_edge_visits=144.6`）
  - `grid-pillars-a`：**45,135 ticks/s**（`22.16 µs/tick`，`gev=8392`，`mean_edge_visits=1802.8`）

---

## 2. 事后描述性统计与 3 项精准根因（不改判失败门）

1. **`S2C` 汇总精度已达 `88.5%–92.8%`（后半活跃种子 `91%–100%`），FAIL 源于墙角 2 格往返震荡**：
   - 合并 12 种子总拾取（`pos / neg`）：`pillars-a_id` **`(226, 21) = 91.5%`**、`rot90` **`(264, 24) = 91.7%`**、`rev180` **`(205, 16) = 92.8%`**、`bar-b_id` **`(305, 30) = 91.0%`**、`rot90` **`(196, 21) = 90.3%`**、`rev180` **`(185, 24) = 88.5%`**（合计 **`1,381` 正 vs `136` 负 = `91.0%`**；后半合计 **`314` 正 vs `25` 负 = `92.6%`**，其中 `pillars-a_rev180` 后半 **`56/0 = 100.0%`**）。
   - 多颗未震荡种子后半已单颗过门（如 `pillars-a_id s=3043: (20,0)`、`rot90 s=3043: (20,0)`、`bar-b_rot90 s=3048: (23,1)`）。
   - **为什么仍有 5–8/12 颗种子 `gev ≈ 4,050`（每拍都在动）却 `2h = (0, 0)`（按均值计为 `prec = 0.00`）**：`score_motion` 仅在 `if blocked_direct` 时才调用 `wavefront_dir`。当智能体绕到柱/墙端点的斜对角格（如 `(4,1)`，直行邻格 `(5,1)` 与 `(4,2)` 均无阻挡）时，`blocked_direct` 变 `false`，退回贪心 `(sx_u=+1, sy_u=+1)`；若向下动作预测略大，则步回 `(4,2)`，而 `(4,2)` 处 `blocked_direct` 又为 `true`，`wavefront_dir` 再推回 `(4,1)`，形成永久 2 格往返（`self_moved == true` 故不触发 `stall_ticks`）。
   - *最小修法*：无条件使用 144 格 `wavefront_dir`（单次 BFS 仅约 `1 µs`）替代 `if blocked_direct` 门控。
2. **`S2B` / `S2D` 情景分槽仍 `0/12`（证实了预注册第 4 节的 `graph.rs` 慢槽过快覆写假说）**：
   - `S2D` 已有 `gev = 3,300..5,976`（每段 **45–83 个宏块**），`S2B` 也有 `gev = 1,144`（且 `B = 0.506` 成功适配反转极性），但 `sl = 1, utr = 0`。
   - 数学根因在 [graph.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/graph.rs) `ActionHead::update`：在 `Stage 1` `G4` 中目标依赖多维输入上下文 `x`（`bias ≈ 0`），同一上下文每块仅更新 ~1.5 次；而在 Stage 2 纯本体动作-位移（`input_dim = 6`）中，`bias` 未经归一化（满额 `ETA_O = 0.20`），叠加 `w_out`（`0.178`）与 `w_skip`（`0.20`），**单步总 logit 改变量约 `0.58`**，24 拍（1 个宏块）内 `models[0]` 就直接把 `seg A` 权重从 `+5` 覆写到 `-2`，快于 `refutes(0)` 暂停门所需的 **3 个宏块（72 拍）**，因此 `recent` 只赢 1 块即追平，永远无法触发暂停与招募。
   - *后续评估*：若在 Stage 2 v4 修复该项（例如统一归一化 `ActionHead::update` 步长或成熟槽降低 `ETA_O`），须先单独冻结 prereg 并**同时重跑 `stage1` 与 `stage2` 全套确认门**，不得破坏 Stage 1 v5 的 `G1–G4` 成绩。
3. **`S2A` `wall-side`（`0.501`, 距 `0.55` 差 `4.9 pp`）与 `bricks` 后半回落（`0.450 → 0.322`, `0.465 → 0.357`）**：
   - `prev_owner` 把 `self_found` 提升到了 **`0.985`（`wall-side`）与 `0.992`（`bricks-side`）**，`wall-bottom` 达 `0.6115`（PASS，峰值 `0.84`），`S2B` 单颗种子达 `A1=0.86, B=0.67, A2=0.77`；说明去毒害 + 6-bit 去混淆完全奏效。
   - 砖场后半回落与部分 `wall-side` 种子方差（`0.27..0.71`）待在 v4 结合 `bricks` 碎砖/接触后 `offset` 归属与 `ActionHead` 步长一并核查。
