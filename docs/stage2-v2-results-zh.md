# Stage 2 v2 评测结果报告（全新未见种子 `2940..=2951`）

- 日期：2026-12-07
- 对应冻结预注册：[stage2-v2-sensory2d-prereg-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage2-v2-sensory2d-prereg-zh.md)（commit `9fa62f3`，SHA-256 `7725722b8be9eb086806bd970f4fc854a3a97fd0adf7b89fc04068a779c78a0a`）
- 原始证据 JSON：[stage2-v2-results.json](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage2-v2-results.json)（166 KB，SHA-256 `e21df820a42b4196c7dde27ffcb729365de2b36d1b4c5a97cf4007aac16dc6ba`）
- 运行环境：`ho229@192.168.0.102`（`--locked --offline -j 32`，测试 `--test-threads=1`；`stage2 --threads 32` 总耗时 **10.80s**；远端 `/tmp/isla-s2v2*` 已清理）
- 已查看种子：`2940..=2951`（后续 Stage 2 v3 须改用 `3040..=3051`）
- **总判定：工程硬门全 PASS（`graph.rs` 0 改动 879 行、`isla-core` `2,401` 行 `< 2,500`、0 警告、13/13 单测、`VERIFY_OK envs=14 graph_modes=2`），`S2B` 反转极性 B 段已达 `0.433`（较随机 `0.165` **`+26.7 pp`**，过 `+20 pp` 子项，峰值 `0.70`），`bricks-side` 从 `0.185 → 0.262`（前半 `0.319`），但全部综合行为门保留 FAIL。**

---

## 1. 事前冻结验收门（`2940..=2951`）

| 门 ID | 冻结门槛 | v1 (`2840..`) | v2 (`2940..`) | 判定 |
|---|---|---|---|---|
| `S2A_wall-side` | `2h≥0.55 & +0.25` | `0.369` (`+0.178`) | `0.343` (`1h=0.369`, vs `rand 0.194`, `+0.149`), `sf=0.904` | **FAIL** |
| `S2A_wall-bottom` | `2h≥0.55 & +0.25` | `0.353` (`+0.163`) | `0.230` (`1h=0.272`, vs `rand 0.194`, `+0.037`), `sf=0.865` | **FAIL** |
| `S2A_bricks-side` | `2h≥0.50 & +0.25` | `0.185` (`+0.036`) | **`0.262`** (`1h=0.319`, vs `rand 0.178`, `+0.084`, `bricks=21.3`), `sf=0.882` | **FAIL** |
| `S2A_bricks-bottom` | `2h≥0.50 & +0.25` | `0.221` (`+0.072`) | **`0.247`** (`vs rand 0.178`, `+0.069`, `bricks=20.2`), `sf=0.920` | **FAIL** |
| `S2B_arcade_polarity` | `B-rand≥0.20, A2≥0.55, zw=12/12` | `A1=0.325 B=0.332 A2=0.254` | **`A1=0.389 B=0.433` (`rand=0.165, +0.267`, 峰 `0.70`) `A2=0.340`**, `diff=0/12, zw=12/12` | **FAIL** |
| `S2C_grid` (6 组) | `prec≥0.70 & net≥+15` | 后半 `0..4` | `tot=(18..42 pos, 15..33 neg)`，后半 `2h=(0..8, 0..6)`, `gev=519..1564`, `sf=0.989..0.996` | **FAIL** |
| `S2D_grid_rotate` | `diff≥10/12, rec≥10/12, zw=12/12` | `diff=1/12` | `diff=0/12, zw=12/12, net=[-0.2,-0.1,0.0]` | **FAIL** |
| `S2E` 工程门 | 0 警告、`verify`、`graph.rs` 0 改动、`<2500` | `2,336` 行 | `2,401` 行、`graph.rs` 0 改动 (879)、`VERIFY_OK` | **PASS** |

- **单核 release 吞吐**：`wall-side` **31,336 ticks/s** (`31.9 µs/tick`, `+16.7%`)、`bricks-side` **30,892 ticks/s**、`grid-pillars-a` **24,917 ticks/s**。

---

## 2. 事后精准定位的 2 个深层根因（供 Stage 2 v3 修复）

1. **`grid` 后半失焦停摆（`gev` 仅 `519..1564 / 4096`）**：
   - **贴墙新目标在 24 拍后并入 `blocked` 墙体**：`PillarsA`（12% 空格）与 `BarB`（15% 空格）中一旦 `target` 刷在墙体 4-邻域内，绕路超过 `SUSTAINED_AGE = 24` 拍后，`target` 的 `on_streak` 达 24 并直接与已标 `blocked_hits ≥ 1` 的持续墙体合并为同一连通分量，`target` 轨迹彻底消失，`focus_id` 变 `None`；`score_motion` 对所有动作返回 `0.0`，默认 `a=0` 顶死边界。
   - **未充分探索的动作 `|d_hat| < 0.35`**：`quantize_step` 返回 `(0, 0)` 时同时绕过了 `is_oob_or_solid` 惩罚与 `trying_to_move()` 失速计数，导致智能体顶墙卡死不触发脱困。
   - *最小修法*：按像素维护 `blocked_cells[i]`（不整块吞并新点亮像素）且只把 `on_streak` **差值小**（如同步存在的老像素）合并为静态墙；`focus_id == None` 时自动回退探索而非固定 `a=0`；`self_moved == false` 持续停滞（非主动选择零位移键）时强制探索脱困。
2. **`arcade` 闭环观测混淆（`AGENTS.md` 提到的“自我选择样本偏差”）**：
   - `wall-side` 与 `S2B` 单颗种子已可达 **`0.55..0.70`**（含反转极性），但 `1h > 2h` 且种子方差大（`0.10..0.70`）。
   - 原因：策略接管后，`a=0` 几乎只在“球在上方 `b[6]=1`”时执行、`a=2` 几乎只在“球在下方 `b[7]=1`”时执行，`SparseGraph` 把 `b[6]/b[7]` 与 `self` 位移共线拟合；反事实查询 `query_depth(a=2)` 时 `b[6]=1` 落入未见组合，导致动作预测退化，且 `a=1`（停拍）从未被喂入零位移样本。
   - *最小修法*：解耦身体动作-位移查询（仅用本体状态/边界位与动作 `a` 预测自身位移，或定期插入中性/反向查证样本），并在 `focus_vel` 上加一步 2D 提前量；对 `S2B` 同时喂入 `self` 零位移（`a=1`）样本以分离 3 个动作的预测极差。
