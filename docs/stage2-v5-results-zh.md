# Stage 2 v5 联合评测结果报告（全新未见种子 `3240..=3251`）

- 日期：2026-12-07
- 对应冻结预注册：[stage2-v5-joint-prereg-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage2-v5-joint-prereg-zh.md)（commit `bd90891`，SHA-256 `28baf955d7737314210e98eedd9a5064104da4d1628db5293887d839d1a57093`）
- 原始证据 JSON：
  - [stage2-v5-results.json](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage2-v5-results.json)（SHA-256 `6f3ca9bcf2440b3e9b29f788e2bfe8f32c46246d815017ca51e05bc5f79a9d90`）
  - [stage1-v5-reg-results.json](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage1-v5-reg-results.json)（SHA-256 `d6cd1b5e5c00f1f080093160706f7e0150a6a7431108a00977287bb4267d56df`）
- 运行环境：`ho229@192.168.0.102`（`RUSTFLAGS="-D warnings"`，`--locked --offline -j 32`，单测 `--test-threads=1`，`VERIFY_OK`，`stage2` **7.09s** + `stage1` **70.11s**；远端 `/tmp/isla-s2v5` 已清理）
- 代码规模：`graph.rs = 896` 行（`< 900` PASS），`isla-core = 2,487` 行（`< 2,500` PASS）
- 已查看种子：`3240..=3251`（后续确认集须改用 **`3340..=3351`**）
- **总判定：`S2C_grid` 6/6 全线碾压 PASS（精度 `88.9%–97.4%`、后半净分 `+96.6..+141.2` = 门槛的 `6.4×–9.4×`）+ `S2E` 工程门 PASS + Stage 1 原通过门 5/5 全部恢复 PASS（`G3_depth2 12/12`、`G3_depth3 12/12`、`G4_continuous 12/12 retAuto=1.0000`、`G4_reconnect_128 12/12 retAuto=1.0000`、`G4_sham_deplete 0/12`）；`S2D` 净分 `[+59.4, +54.4, +71.2]` 且 A2 首次跑赢单槽基线（`+71.2` vs `single_slot +59.0`）、`12/12` 种子均招募出第 2 槽（`diff=8/12` 差 2 颗）；其余未达门槛项（`S2A`、`S2B`、`S2D`、`G1 9/12`、`G2`、`G4_xor_switch`）如实保留 FAIL。**

---

## 1. Stage 2 v5 事前冻结验收门（`3240..=3251`，门槛零放宽）

| 门 ID | 冻结门槛 | v5 (`3240..=3251`) | 对照 | 判定 |
|---|---|---|---|---|
| `S2A_wall-side` | `2h≥0.55 & +0.25` | `0.4532`（`1h=0.4111`, 峰 `0.83 / 0.80`, `sf=0.985`, `gev=719`） | `rand=0.1407` (`+0.3124`) | **FAIL** |
| `S2A_wall-bottom` | `2h≥0.55 & +0.25` | `0.4862`（`1h=0.4344`, 峰 `0.79 / 0.73`, `sf=0.911`, `gev=686`） | `rand=0.1407` (`+0.3454`) | **FAIL** |
| `S2A_bricks-side` | `2h≥0.50 & +0.25` | `0.2318`（`1h=0.3203`, `bricks=17.5`, `sf=0.970`, `gev=416`） | `rand=0.1806` (`+0.0512`) | **FAIL** |
| `S2A_bricks-bottom` | `2h≥0.50 & +0.25` | `0.3526`（`1h=0.3993`, `bricks=22.8`, `sf=0.915`, `gev=782`） | `rand=0.1806` (`+0.1719`) | **FAIL** |
| `S2B_arcade_polarity` | `B-rand≥0.20, A2≥0.55, zw=12/12` | `A1=0.373 B=0.279 A2=0.426`, `diff=0/12, zw=12/12, gev=807` | `rand=0.170, ss=0.292/0.440` | **FAIL** |
| `S2C_grid-pillars-a_id` | `prec≥0.70 & net≥+15` | **`prec=0.9736, net=+141.2`**, `sf=0.996, gev=2817` | `no_respawn 0.493/-0.5; rand +0.1` | **PASS** |
| `S2C_grid-pillars-a_rot90` | `prec≥0.70 & net≥+15` | **`prec=0.8889, net=+122.9`**, `sf=0.997, gev=2796` | `no_respawn 0.469/+3.3; rand +0.8` | **PASS** |
| `S2C_grid-pillars-a_rev180` | `prec≥0.70 & net≥+15` | **`prec=0.8905, net=+121.8`**, `sf=0.995, gev=2739` | `no_respawn 0.489/-13.6; rand -1.2` | **PASS** |
| `S2C_grid-bar-b_id` | `prec≥0.70 & net≥+15` | **`prec=0.9529, net=+100.0`**, `sf=0.980, gev=2410` | `no_respawn 0.464/-5.0; rand +2.2` | **PASS** |
| `S2C_grid-bar-b_rot90` | `prec≥0.70 & net≥+15` | **`prec=0.9428, net=+113.4`**, `sf=0.981, gev=2511` | `no_respawn 0.526/+6.7; rand -1.4` | **PASS** |
| `S2C_grid-bar-b_rev180` | `prec≥0.70 & net≥+15` | **`prec=0.9598, net=+96.6`**, `sf=0.982, gev=2429` | `no_respawn 0.508/+0.4; rand +0.1` | **PASS** |
| `S2D_grid_rotate` | `diff≥10, rec≥10, zw=12, net>+5` | `diff=8/12 (sl=2: 12/12!), rec_ok=8/12, zw=12/12, a2_ct=0.948, jumps=0,` **`net=[+59.4, +54.4, +71.2]`** | **`ss=[64.0, 56.8, 59.0]` (`A2 +12.2`!)** | **FAIL** |
| `S2E` 工程门 | 0 警告、单测、`verify`、`<2500` | `2,487` 行（`graph.rs 896`）、13/13 单测、`VERIFY_OK` | — | **PASS** |

- **单核 release 吞吐**：`wall-side` **54,454 ticks/s**（`18.36 µs/tick`）、`bricks-side` **54,097 ticks/s**（`18.49 µs/tick`）、`grid-pillars-a` **33,330 ticks/s**（`30.00 µs/tick`）。

## 2. Stage 1 回归核验（`3240..=3251`，`SpikingBinary` 主线 vs `SparseScalar` 参照）

| 门 ID | Stage 1 v5 (`2740..`) | 本轮 `SpikingBinary` (`3240..`) | 本轮 `SparseScalar`（参照） |
|---|---|---|---|
| `G1_full` | FAIL `3/12` (`0.8653, brier 0.1017`) | FAIL `9/12`（**`0.9225, brier=0.0756`**, 差 1 颗） | FAIL `0/12` (`0.7837, brier 0.1408`) |
| `G2_t4_2048` | FAIL `9/12` (`0.8997`) | FAIL `3/12` (`0.7389`, 受延迟写回回落) | FAIL `0/12` (`0.5326`) |
| `G2_t16_2048` | FAIL `3/12` (`0.7311`) | FAIL `0/12` (`0.5469`, 受延迟写回回落) | FAIL `0/12` (`0.5098`) |
| `G2_t32_report` | FAIL `5/12` (`0.7116`) | FAIL `0/12` (`0.5208`) | FAIL `0/12` (`0.4941`) |
| `G3_depth2` | **PASS `12/12`** (`1.000/1.000`) | **PASS `12/12`** (`1.0000/1.0000`, `path=1.000`) | **PASS `12/12`** (`1.0000/1.0000`) |
| `G3_depth3` | **PASS `12/12`** (`0.997/0.995`) | **PASS `12/12`** (`0.9948/0.9948`, `path=1.000`) | **PASS `12/12`** (`0.9948/0.9948`) |
| `G4_continuous` | **PASS `12/12`** (`ret=0.9935`) | **PASS `12/12`** (**`retAuto=1.0000, retSlot=1.0000`**, `zw=12/12, jumps=0`) | **PASS `12/12`** (`retAuto=1.0000`) |
| `G4_reconnect_128` | **PASS `12/12`** (`ret=0.9811`) | **PASS `12/12`** (**`retAuto=1.0000, retSlot=1.0000`**, `wipe=0/12, a2_2h=0.6250`) | **PASS `12/12`** (`retAuto=1.0000`) |
| `G4_xor_switch` | FAIL `0/12` (`ret=0.3519`) | FAIL `0/12` (`ret=0.3701, zw=12/12`) | FAIL `8/12` (`diff=9/12, b_ct=0.6587`) |
| `G4_sham_deplete` | **PASS `0/12`** | **PASS `0/12`** | **PASS `0/12`** |

## 3. 事后精确诊断（不改判失败门，供后续 v6 参考）

1. **`S2D` 实际 `12/12` 全部招募出 `Slot 1`（`num_slots == 2`）**：4 颗未判 `differentiated` 的种子（`3241, 3242, 3243, 3248`）均因 `SURPRISE_PAD` 从 `0.40` 提至 `0.65` 后招募略晚过 B 段中点（`v4` 在 `0.40` 下为 `12/12`）。代表种子 `3244` 全程 `net = [+104, +106, +103]`、`b_ct = 0.83, a2_ct = 1.00, zw = true`。
2. **`arcade` 头部种子已达 `0.83 / 0.80 / 0.79`，拖尾种子（如 `wall-side 3242: 0.11, gev=165`）原因明确**：
   - `a1` 滑行污染已彻底消除（`ws-3242` `a1 = (-0.09, -0.04)`，`exp` 由 `3,882` 降至 `687` = 4%）；
   - 但 `3242` 早期一次球拍接触让 `a0` 沾上横向 `dx = -0.48`，`quantize_step(-0.48, -0.18)` 判为向左撞左墙 `(-1, 0)`、吃 `-3.0` 越界罚分，导致 `a0` 随后 8,000 拍几乎再未被选中（`gev: 157 → 161`），无法靠新样本自愈！
   - 同时 `coast_ambig` 过滤使 `bricks-side` `gev` 降到 `416`、`S2B` 降到 `807`。
3. **`G2` 延迟 XOR 回落（`0.900→0.739`, `0.731→0.547`）**：`G2` 仍偶发 `block_weight_sum >= 8.0` 激活了 24 步延迟 `models[0]` 写回，与逐拍更新的 `encoder` 在稀疏延迟探针上失配；仅在块级写保护激活后同步回退在线写回（`online` 更新 + 遇 `spike` 从 `block_snap.models[m]` 回滚该块！）可同时保住 **`G2` `0.900 / 0.731`**、**`G3` `12/12`** 与 **`S2D` `12/12` `ret=1.000`**。
