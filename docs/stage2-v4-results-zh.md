# Stage 2 v4 联合评测结果报告（未见种子 `3140..=3151`，触发回归回退线）

- 日期：2026-12-07
- 对应冻结预注册：[stage2-v4-joint-prereg-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage2-v4-joint-prereg-zh.md)（commit `eddfa8b`，SHA-256 `67e2c2f8ce25139140d445d02756ca6e3eb1c77a0cadfebefb72644c160622d7`）
- 原始证据 JSON：
  - [stage2-v4-results.json](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage2-v4-results.json)（SHA-256 `220ac95b428ccccb568faf47a1228d05caea7726dff89deb2e19c5c2f0b6146e`）
  - [stage1-v4-reg-results.json](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage1-v4-reg-results.json)（SHA-256 `d1a7549da71af7cfbeb66d07802bc11fcd785abccd2313c2ac9b710c7273d2ee`）
- 运行环境：`ho229@192.168.0.102`（`RUSTFLAGS="-D warnings"`，`--locked --offline -j 32`，单测 `--test-threads=1`，`VERIFY_OK`，`stage2` `6.83s` + `stage1` `71.42s`；远端 `/tmp/isla-s2v4` 已清理）
- 代码规模：`graph.rs = 898` 行（`< 900` PASS），`isla-core = 2,488` 行（`< 2,500` PASS）
- 已查看种子：`3140..=3151`（后续 Stage 2 v5 改用全新未见种子 **`3240..=3251`**）
- **总判定：触发预注册第 4 节回退线（`G3_depth3` 由 `12/12` 回退至 `1/12`），全部失败门如实保留 FAIL；同时因果验证了 3 项重大突破——`S2D_grid_rotate` 分槽 `0/12 → 12/12`（`rec_ok=12/12, zw=12/12, a2_ct=1.000, jumps=0`）、`G1_full` `3/12 → PASS 11/12 (0.9536, brier=0.0624)`、`G4` `retSlot = 1.0000`（`G4_xor_switch` 脉冲 `0/12 → 4/12`）。**

---

## 1. Stage 2 v4 冻结验收门（`3140..=3151`）

| 门 ID | v3 (`3040..`) | v4 (`3140..`) | 判定 |
|---|---|---|---|
| `S2A_wall-side` | `0.5006` (`+0.3313`) | `0.2976` (`1h=0.3186`, `+0.1294`), `sf=0.938` | FAIL |
| `S2A_wall-bottom` | **`0.6115` (PASS)** | `0.4284` (`1h=0.5228`, `+0.2602`), `sf=0.868` | FAIL |
| `S2A_bricks-side` | `0.3215` (`+0.1121`) | `0.2532` (`1h=0.3038`, `+0.0812`), `sf=0.909` | FAIL |
| `S2A_bricks-bottom` | `0.3571` (`+0.1477`) | `0.3167` (`1h=0.3864`, `+0.1447`), `sf=0.848` | FAIL |
| `S2B_arcade_polarity` | `0.528 / 0.506 / 0.482` | `0.288 / 0.248 / 0.241` (`ss=0.430/0.390`), `diff=1/12, zw=12/12` | FAIL |
| `S2C_grid` (6 组) | `net +1.5..+5.6` | `2h net 0.0..+1.7`（但 1h 汇总 `tot net +14.6..+24.9, prec 0.900..0.944`） | FAIL |
| `S2D_grid_rotate` | `diff=0/12` | **`diff=12/12 rec_ok=12/12 zw=12/12 b_ct=0.867 a2_ct=1.000 jumps=0`**, `net=[0,+0.6,0]` | FAIL |
| `S2E` 工程门 | `2,487` 行 | `2,488` 行（`graph.rs 898`）、0 警告、13/13 单测、`VERIFY_OK` | **PASS** |

- 单核吞吐：`wall-side` **58,404 ticks/s**、`bricks-side` **60,360 ticks/s**、`grid-pillars-a` **34,283 ticks/s**。

## 2. Stage 1 回归核验（`3140..=3151`，主线 vs 参照分列）

| 门 ID | `SpikingBinary`（主线） | `SparseScalar`（参照） |
|---|---|---|
| `G1_full` | **PASS `11/12`**（**`0.9536`**, `fh=0.6441`, `brier=0.0624`） | FAIL `0/12`（`0.7965`, `brier=0.1335`） |
| `G2_t4_2048` | FAIL `3/12`（`0.7396`, `sft=0.5260`） | FAIL `0/12`（`0.5579`） |
| `G2_t16_2048` | FAIL `0/12`（`0.5391`） | FAIL `0/12`（`0.4961`） |
| `G2_t32_report` | FAIL `0/12`（`0.5378`） | FAIL `0/12`（`0.5234`） |
| `G3_depth2` | **PASS `12/12`**（`1.0000 / 1.0000`） | **PASS `11/12`**（`0.9688 / 0.9688`） |
| `G3_depth3` | **FAIL `1/12`（回退！）**（`0.6250 / 0.6250`, `path=0.1562`） | FAIL `0/12`（`0.5911`） |
| `G4_continuous` | **PASS `12/12`**（`b_ct=0.9429, retAuto=1.0000, retSlot=1.0000, zw=12/12, jumps=0`） | **PASS `12/12`**（`retSlot=1.0000`） |
| `G4_reconnect_128` | **PASS `12/12`**（`diff=12/12, wipe=0/12, retAuto=0.9928, retSlot=1.0000`） | **PASS `12/12`**（`retSlot=1.0000`） |
| `G4_xor_switch` | FAIL `4/12`（较 v5 `0/12` 跃升，`a2_2h=1.0000, jumps=0`） | FAIL `6/12`（`diff=7/12`） |
| `G4_sham_deplete` | **PASS `0/12`** | **PASS `0/12`** |

## 3. 事后精确归因（3 处 1 行 bug，供 Stage 2 v5 清除）

1. **`S2C` / `S2D` 后半归零（`vision.rs` 墙体正效价误归因）**：无条件 `wavefront_dir` 让 1h 拾取暴涨（`grid-3140` 单颗 **`57` 正 / `2` 负 = `96.6%`**；`pillars-a_rev180` 12 种子 **`318/19 = 94.4%`**，全部 6 组总精度 **`90.0%–94.4%`**）；但一旦墙边发生 1 次非吸收拾取，`radius=4` 把实心柱标成 `valence = +0.50`，绕过 `blocked_hits >= 1 && valence <= 0.0` 过滤，智能体在柱心 `(10,4)` 前循环 `(11,4)→(11,3)→(11,4)→(11,5)` 耗尽整个后半。
2. **`S2A` / `S2B` 回退（`vision.rs` `!moved` 衰减 `0.992` 过快）**：半衰期仅 86 拍，球拍等球 60 拍即跌破 `total=4.0` 丢掉 `self_id`，被每 3 拍移动的球反手劫持 `self_id` 灌入横向 `dx = -0.53`。
3. **`G3_depth3` / `G2` 回退（`graph.rs` 单块 `rec_ahead` 误跳过写回）**：稳态学习中途 `recent` 偶发单块领先 `>= 0.15` 即跳过 `models[0]` 写回，饿死深度 3 树叶与稀疏延迟 XOR 读出。
