# Stage 2 v6 封板评测结果报告（全新未见种子 `3340..=3351`）

- 日期：2026-12-08
- 对应冻结预注册：[stage2-v6-joint-prereg-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage2-v6-joint-prereg-zh.md)（commit `75da00e`，SHA-256 `67ce405a691bac170c76a4bb313aa469e4a2731b5b16610a235e58735f1b2705`）
- 原始证据 JSON：
  - [stage2-v6-results.json](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage2-v6-results.json)（169 KB，SHA-256 `d0852ea25312035ea41e54c941cd6eaf4ff4ffa727d98e0673205ae6742cc32f`）
  - [stage1-v6-reg-results.json](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage1-v6-reg-results.json)（853 KB，SHA-256 `1793a19a54e2ed65ffd13190a2811215de5356836e0e31ae89775d63454ee622`）
- 运行环境：`ho229@192.168.0.102`（`RUSTFLAGS="-D warnings"`，`--locked --offline -j 32`，单测 `--test-threads=1`，`VERIFY_OK`，`stage2` **6.88s** + `stage1` **63.87s**；远端 `/tmp/isla-s2v6` 已清理）
- 代码规模：`graph.rs = 897` 行（`< 900` PASS），`isla-core = 2,491` 行（`< 2,500` PASS），**零权重回滚**
- 已查看种子：`3340..=3351`（后续 Stage 3 确认实验须改用 **`3440..=3451`** 及以后）
- **总判定（封板基线）：Stage 2 通过 **9/13** 冻结门（**`S2A_wall-bottom` PASS、`S2C_grid` 6/6 全 PASS、`S2D_grid_rotate` 首次满分 PASS、`S2E` 工程门 PASS**）；Stage 1 原通过门 **5/5 全 PASS 且零回归**（`G2` 延迟异或全线恢复、`G2_t16 = 0.7786` 与 `G3_depth3 = 0.9974/0.9974` 创历史新高、`G4` 连续与断连保持率双双 **`1.0000`**）；其余未达门槛项（`S2A` 其余 3 场、`S2B`、`G1 5/12`、`G2`、`G4_xor_switch` 脉冲版）如实保留 FAIL。**

---

## 1. Stage 2 v6 事前冻结验收门（`3340..=3351`，门槛零放宽）

| 门 ID | 冻结门槛 | v6 (`3340..=3351`) | 对照 | 判定 |
|---|---|---|---|---|
| `S2A_wall-side` | `2h≥0.55 & +0.25` | `0.4063`（`1h=0.4805`, `sf=0.976`, `gev=691`） | `rand=0.1601` (`+0.2462`) | **FAIL** |
| `S2A_wall-bottom` | `2h≥0.55 & +0.25` | **`0.6045`**（`1h=0.6005`, `sf=0.933`, `gev=981`） | `rand=0.1601` (**`+0.4444`**) | **PASS** |
| `S2A_bricks-side` | `2h≥0.50 & +0.25` | `0.3267`（`1h=0.3939`, `bricks=22.1`, `sf=0.980`, `gev=623`） | `rand=0.2148` (`+0.1119`) | **FAIL** |
| `S2A_bricks-bottom` | `2h≥0.50 & +0.25` | `0.3720`（`1h=0.4726`, **`bricks=28.8`**, `sf=0.898`, `gev=1017`） | `rand=0.2148` (`+0.1572`) | **FAIL** |
| `S2B_arcade_polarity` | `B-rand≥0.20, A2≥0.55, zw=12/12` | **`A1=0.533`**, `B=0.211`, **`A2=0.430`**, `diff=0/12, zw=12/12, gev=694` | `rand=0.160`, `ss=0.360/0.302` (**`A2 +12.8 pp`**) | **FAIL** |
| `S2C_grid-pillars-a_id` | `prec≥0.70 & net≥+15` | **`prec=0.9882, net=+148.8`**, `sf=0.998, gev=3016` | `no_respawn 0.532/+4.8; rand -1.3` | **PASS** |
| `S2C_grid-pillars-a_rot90` | `prec≥0.70 & net≥+15` | **`prec=0.9834, net=+160.1`**, `sf=0.998, gev=3102` | `no_respawn 0.487/+0.8; rand -0.9` | **PASS** |
| `S2C_grid-pillars-a_rev180` | `prec≥0.70 & net≥+15` | **`prec=0.9655, net=+133.6`**, `sf=0.996, gev=2980` | `no_respawn 0.489/-5.0; rand -1.1` | **PASS** |
| `S2C_grid-bar-b_id` | `prec≥0.70 & net≥+15` | **`prec=0.9377, net=+108.5`**, `sf=0.978, gev=2126` | `no_respawn 0.525/-1.7; rand +1.0` | **PASS** |
| `S2C_grid-bar-b_rot90` | `prec≥0.70 & net≥+15` | **`prec=0.9606, net=+95.5`**, `sf=0.977, gev=2436` | `no_respawn 0.511/-1.3; rand +0.4` | **PASS** |
| `S2C_grid-bar-b_rev180` | `prec≥0.70 & net≥+15` | **`prec=0.9228, net=+86.0`**, `sf=0.982, gev=2211` | `no_respawn 0.511/+2.1; rand -0.9` | **PASS** |
| `S2D_grid_rotate` | `diff≥10, rec≥10, zw=12, net>+5` | **`diff=12/12, rec_ok=11/12, zw=12/12, b_ct=0.873, a2_ct=0.958, jumps=0, net=[+71.8, +78.8, +81.8]`** | `ss=[67.0, 73.0, 70.9]` (**全三段胜出，`A2 +10.9`**) | **PASS** |
| `S2E` 工程门 | 0 警告、单测、`verify`、`<2500` | `2,491` 行（`graph.rs 897`）、13/13 单测、`VERIFY_OK` | — | **PASS** |

- **单核 release 吞吐**：`wall-side` **58,796 ticks/s**（`17.01 µs/tick`）、`bricks-side` **64,221 ticks/s**（`15.57 µs/tick`）、`grid-pillars-a` **33,290 ticks/s**（`30.04 µs/tick`）。

## 2. Stage 1 回归核验（`3340..=3351`，主线 vs 连续标量参照分列）

| 门 ID | Stage 1 v5 (`2740..`) | 本轮 `SpikingBinary`（主线） | 本轮 `SparseScalar`（参照） |
|---|---|---|---|
| `G1_full` | FAIL `3/12` (`0.8653, brier 0.1017`) | FAIL `5/12`（**`0.8845, brier=0.0989`**, `+10.5 pp` 胜标量） | FAIL `0/12` (`0.7798, brier 0.1367`) |
| `G2_t4_2048` | FAIL `9/12` (`0.8997`) | FAIL `9/12`（**`0.8516`**, `+24.0 pp` 胜标量，完全恢复） | FAIL `0/12` (`0.6120`) |
| `G2_t16_2048` | FAIL `3/12` (`0.7311`) | FAIL `3/12`（**`0.7786` 历史新高！** `+27.0 pp` 胜标量） | FAIL `0/12` (`0.5085`) |
| `G2_t32_report` | FAIL `5/12` (`0.7116`) | FAIL `5/12`（**`0.6966`**, `+17.1 pp` 胜标量，完全恢复） | FAIL `0/12` (`0.5254`) |
| `G3_depth2` | **PASS `12/12`** (`1.000/1.000`) | **PASS `12/12`** (`1.0000/1.0000`, `path=1.000`) | **PASS `12/12`** (`1.0000/1.0000`) |
| `G3_depth3` | **PASS `12/12`** (`0.9974/0.9948`) | **PASS `12/12`** (**`0.9974/0.9974` 历史新高！**) | **PASS `12/12`** (`0.9974/0.9974`) |
| `G4_continuous` | **PASS `12/12`** (`ret=0.9935`) | **PASS `12/12`** (**`retAuto=1.0000, retSlot=1.0000`**, `zw=12/12, jumps=0`) | **PASS `12/12`** (`retAuto=1.0000`) |
| `G4_reconnect_128` | **PASS `12/12`** (`ret=0.9811`) | **PASS `12/12`** (**`retAuto=1.0000, retSlot=1.0000`**, `wipe=0/12, a2_2h=0.6250`) | **PASS `12/12`** (`retSlot=1.0000`) |
| `G4_xor_switch` | FAIL `0/12` (`ret=0.3519`) | FAIL `0/12` (`ret=0.4593, zw=12/12`) | **PASS `10/12`（参照首次过门！）** (`diff=11/12, b_ct=0.8282, jumps=0`) |
| `G4_sham_deplete` | **PASS `0/12`** | **PASS `0/12`** | **PASS `0/12`** |

## 3. 能力归属边界声明（避免夸大）

- **由脉冲图 `SparseGraph` 在线学得**：动作→自身位移预测（6-bit 匿名输入）、按掌握度巩固（`0.0 <= ema <= 0.35`）、突发规律切换暂停写保护、新情景槽招募、零写入保护与返场恢复（`S2D` 与 `G4` 实证）；以及裸图下的非线性异或（`G1`）、跨时间延迟异或（`G2`）和 2–3 步只读规划与价值反转（`G3`）。
- **由 `sensory_2d`（`vision.rs`）规则提供**：像素归属与追踪（`prev_owner`）、可控性发现、碰撞记墙、局部广度优先寻路、`pick_focus` 选焦点与 6 拍速度提前量，以及**同帧单消失/单新生效价继承（`valence_respawn`）**——消融显示关掉 `valence_respawn` 后迷宫回落至随机水平（`48.7%–53.2%`, `-5.0..+4.8`）。
- **`S2B` 未分槽的事后注记**：`Slot 0` 在反转段触发了暂停保护，使返场 `A2 = 0.430` 明显优于单槽覆写基线 `single_slot 0.302`（`+12.8 pp`），但因 `arcade` 全程有效移动事件偏少（`gev = 694`，每段约 `9` 块），B 段内未及攒满招募 `Slot 1` 所需的 4 个连续胜出块，故 B 段停留在 `50%` 查证（`0.211` vs `ss 0.360`）。

**以本提交封板 Stage 1–2 地基，后续进入 Stage 3（二阶表征、外部世界预测、经历记忆/再入、效用自主目标与渐进权限门）。**
