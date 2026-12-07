# Stage 2 v1 评测结果报告（全新未见种子 `2840..=2851`）

- 日期：2026-12-07
- 对应冻结预注册：[stage2-sensory2d-prereg-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage2-sensory2d-prereg-zh.md)（commit `5c64a7c`，SHA-256 `9b6b4389fa37139ba16b0fc56a7747b914965b7b3cad5ba9e3bcc0edec8933ee`）
- 原始证据 JSON：[stage2-v1-results.json](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage2-v1-results.json)（166 KB，SHA-256 `7484959a86df7832199725828dea1a3790cc29224df6721d0a1596a166e66df3`）
- 运行环境：`ho229@192.168.0.102`（`--locked --offline -j 32`，测试 `--test-threads=1`；`stage2 --threads 32` 总耗时 **13.09s**；远端 `/tmp/isla-s2*` 已清理）
- 已查看种子：`2840..=2851`（后续 Stage 2 v2 确认实验须用 `2940..=2951`）
- **总判定：工程硬门全 PASS（`graph.rs` 0 改动 879 行、全 `isla-core` `2,336` 行 `< 2,500`、0 警告、13/13 单测、`VERIFY_OK envs=14 graph_modes=2`），行为门全部保留 FAIL——13 秒精准暴露 3 处纯 `sensory_2d` 前端/选键 bug（与 `SparseGraph` 无关）。**

---

## 1. 事前冻结验收门（全部 12 种子 `2840..=2851`）

| 门 ID | 冻结门槛 | 实测结果 | 判定 |
|---|---|---|---|
| `S2A_wall-side` | `2h≥0.55` & `diff≥+0.25` | `2h=0.3688` (`1h=0.2764`, 峰 `0.56`) vs `rand=0.1904` (`+0.1783`), `sf=0.877`, `sl≤1` | **FAIL** |
| `S2A_wall-bottom` | `2h≥0.55` & `diff≥+0.25` | `2h=0.3532` (`1h=0.2910`, 峰 `0.48`) vs `rand=0.1904` (`+0.1628`), `sf=0.909`, `sl≤1` | **FAIL** |
| `S2A_bricks-side` | `2h≥0.50` & `diff≥+0.25` | `2h=0.1846` vs `rand=0.1487` (`+0.0360`), `sf=0.906`, `bricks=15.1` | **FAIL** |
| `S2A_bricks-bottom` | `2h≥0.50` & `diff≥+0.25` | `2h=0.2211` vs `rand=0.1487` (`+0.0725`), `sf=0.912`, `bricks=19.2` | **FAIL** |
| `S2B_arcade_polarity` | `B-rand≥0.20, A2≥0.55, zw=12/12` | `A1=0.325, B=0.332 (rand=0.171, +0.161), A2=0.254`, `diff=0/12`, `zw=12/12` | **FAIL** |
| `S2C_grid` (6 组) | `prec≥0.70 & net≥+15` | 后半几乎停滞（12 种子合计 `2h_pos=0..4, 2h_neg=0..3`），**但前半全线学出高纯度**（如 `bar-b_id` `tot 31 pos vs 10 neg = 75.6%`、`pillars-a_id` `25 vs 10 = 71.4%`、`bar-b_rev180` `24 vs 10 = 70.6%`，vs 随机 `~50%`），`sf=0.989..0.997` | **FAIL** (6/6) |
| `S2D_grid_rotate` | `diff≥10/12, rec≥10/12, zw=12/12` | `diff=1/12, zw=12/12, net=[+0.0, +0.2, +0.0]` | **FAIL** |
| `S2E` 工程门 | 0 警告、`verify`、`graph.rs` 0 改动、`<2500` 行 | 0 警告、13/13 单测、`VERIFY_OK envs=14 graph_modes=2`、`graph.rs` 0 改动 (879)、`isla-core` **`2,336` 行** | **PASS** |

- **单核 release 吞吐**：`wall-side` **26,857 ticks/s** (`37.2 µs/tick`, `gev=2442`)、`bricks-side` **27,584 ticks/s** (`gev=1870`)、`grid-pillars-a` **16,387 ticks/s** (`gev=16186`)。

---

## 2. 事后精准定位的 3 处纯 `sensory_2d` 前端 bug（`self` 发现率已达 88%–99.7%）

1. **`grid` 墙前 2 格死循环 ping-pong（解释为何前半 `71%–76%` 纯度、后半 `pos=0..4`）**：`score_motion` 中绕障时仅减去 `0.40 * cell_heat`，而跨开 1 格后 `sy_u = +1.0` 仍压过 `-0.40 * 0.90`，导致主体在墙前两格来回横跳（且因每拍都在动，`stall_ticks` 永远归零！）。用基于**仅已观测/已学障碍格**的局部各向同性 2D 势场（或足够强的热度/最短无阻方向）即可彻底消除死循环。
2. **直线连续位移被 `SparseGraph` `is_dup` 合并（解释 `S2B` `0/12` 与 `S2D` `1/12`）**：连续向右走时 20-bit 相对方向与位移向量每拍完全相同，被 `graph.rs` 的相邻重复合并跳过，导致宏块极少结算。在 `vision.rs` 编码中加入 `self` 的 2-bit 2D 位置奇偶相位 `(sx & 1, sy & 1)`（纯局部网格相位，不改 `graph.rs` 一行），每次真实位移即与上一拍不同、宏块正常结算。
3. **`arcade` 刹车惯性误记与发球初态焦点偏砖**：`Drive::apply` 换向时有 2 拍刹车滑行，换向首拍仍沿旧方向滑过半格却被记到新 `prev_action` 名下（仅在同键连续保持 `key_streak >= 3` 或 `base_hold == 1` 时喂 `SparseGraph` 位移事件）；`bricks-*` 中刚发球时 `motion_ema` 尚低易短时瞄向近砖（加入累计运动计数 `total_moves` 显著性权重）。
