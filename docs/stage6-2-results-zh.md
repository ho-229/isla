# Stage 6.2 `v1` 确认结果（封板保留，不改判）

- 日期：2026-12-09
- 预注册方案：[stage6-2-prereg-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage6-2-prereg-zh.md)（首冻 `211bb31`，运行前纯代数修订 `a243a68`）
- 确认种子：**`6840..=6851`**（12 颗全新未见种子；`2140..=6751` 未复用）
- 原始结果：[stage6-2-results.json](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage6-2-results.json)
  - SHA-256：`1c125f44a316cf34a6abc71ce6c589155992eca1570c6a5002f0667883d3e5a9`
- 编译与单测：`RUSTFLAGS="-D warnings"` 零警告；`cargo test -j 2 --workspace --locked --offline -- --test-threads=1` **`28/28 PASS`**（`isla-core 24 + isla-bench 4`）；`isla-bench verify` **`VERIFY_OK envs=14 graph_modes=2`**；耗时 `19.89s`（32 线程，远端 `/tmp/isla-s62` 已删除确认 `REMOTE_CLEAN`）。
- 行数与边界：`recruit.rs` `153 ≤ 155`、`zone.rs` `926 ≤ 948`、`lib.rs` `777 ≤ 792`、`isla-core` 总计 **`4,944 ≤ 4,965`** 行；全仓仅 **1 个 `pub struct Agent`**；`graph / events / percept / agency / stream / vision` 与 `stage36..stage61.rs` **零字节改动**。

---

## 1. 验收门汇总（主线与参照分开报告；失败门保持 `FAIL`）

### 主线：`Mode::SpikingBinary` — **`2/5 PASS`**

| 门 ID | 结论 | 关键指标 |
|---|---|---|
| `S62_3way_walls_and_2way_occam` | **FAIL** | 主臂 **`12/12`**（`x_ssa=1.00, x3_aaa=1.00, and3=1.00`, `2way_occ=0.0000`, `noise=0.0000`, **`zero_rec=12/12`**, `ctrl=0.951 [0.928..0.972]` vs `0.495`, **`cut=0.00 (12/12)`**）；仅 `abl=11/12`（`s=6843: 0.2995`） |
| `S62_2key_simultaneous_lock_plan` | **PASS** | **`11/12`**（`rec=0.92`, `goal=1.00`, `dist_mx=0.0000`, **`full=0.298`** vs `norec=0.096` vs `d1=0.137`；11 颗通过种子均 `rec=1.00, full=0.310..0.320`；仅 `s=6849: rec=0.00, full=0.103`） |
| `S62_large_stream_32_64_scaling` | **FAIL** | `32ch=8/12`（**`sol_rec=0`**, `and3=1.00`, **`x_ssa=0.67`** [`6844/6845/6849/6850=0.0`], `x3=1.00`, `2w=0.0000`, `n=0.0000`）；**`64ch=11/12`**（**`sol_rec=0`**, `and3=0.92` [`6851=0.0`], `fp=0.0000`）；`null32=11/12`（`s=6848 mx=0.1052`） |
| `S62_ro_ckpt_all_10_zones` | **PASS** | **`12/12`**（全 10 区 + 7 动作学习器同开） |
| `S62_core_regression` | **FAIL** | **`no_body=12/12 (0.0000)`**（连续 27 批 **`324/324`**）、**`cross=12/12 (0.9693)`**、`arcade_wb` `0.4473` vs `0.4473`（精确 `0.000000` 持平，较 `0.45` 低 `0.0027`） |

### 参照：`Mode::SparseScalar` — **`3/5 PASS`**

| 门 ID | 结论 | 关键指标 |
|---|---|---|
| `S62_3way_walls_and_2way_occam` | **FAIL** | 主臂 **`12/12`**（`1.00/1.00/1.00`, `2way_occ=0.0000`, `noise=0.0000`, `zero_rec=12/12`, `ctrl=0.951` vs `0.495`, `cut=0.00 [12/12]`）；`abl=11/12`（`s=6843: 0.2959`） |
| `S62_2key_simultaneous_lock_plan` | **PASS** | **`11/12`**（`rec=0.92`, `goal=1.00`, `dist_mx=0.0000`, `full=0.298` vs `norec=0.096` vs `d1=0.138`；仅 `s=6849: rec=0.00`） |
| `S62_large_stream_32_64_scaling` | **FAIL** | `32ch=8/12`（`sol_rec=0`, `and3=1.00`, `x_ssa=0.67`, `x3=1.00`, `2w=0.0000`, `n=0.0000`）；`64ch=11/12`（`sol_rec=0`, `and3=0.92`, `fp=0.0000`）；`null32=11/12`（`s=6848 mx=0.1052`） |
| `S62_ro_ckpt_all_10_zones` | **PASS** | **`12/12`** |
| `S62_core_regression` | **PASS** | `no_body=12/12 (0.0000)`、`cross=10/12 (0.9606)`、`arcade_wb` `0.5294` vs `0.5294`（`max_abs_diff=0.000000`） |

### 下一代诊断墙探针（`ExpectedWall`）

- `S62_4way_xor_wall_probe`：双模式 `max_auth = 0.0000`（如预期超出 3 阶目数）
- `S62_lag2_ssa_wall_probe`：双模式 `max_auth = 0.0000`（如预期超出 `ls=1` 生成器）

### 单核吞吐（`recruit_32ch_24slot`，`8,192` 拍）

- `SpikingBinary`：**`6,224 ticks/s`（`160.67 us/tick`）**
- `SparseScalar`：`6,092 ticks/s`（`164.15 us/tick`）

---

## 2. 事实记录与后续

- **已验证突破**：`ResidualRecruitZone` 在双模式均实现 `XOR3(1,3,5)`、`XOR(s1,s2,a)`、`AND3(s1,s2,a==2)` 主臂 **`12/12 (1.00)`**、独立 2 阶奥卡姆静默 **`0.0000`**、32 路（`288 × 2 = 576` 条）与 64 路（`720 × 2 = 1,440` 条）已解释通道**严格零招募（`0`）**、64 路 `81×` 压缩共现突击 **`11/12`**，以及纯效用驱动双钥匙同时锁闭环规划 **`11/12 PASS`（`0.298` vs `0.096 / 0.137`，通过种子 `0.310..0.320` 接近理论上限 `0.333`）**。
- **失败项（保留 `FAIL` 待只读因果诊断）**：
  1. `S62_3way_walls_and_2way_occam` 仅 `abl=11/12`（`6843: 0.2995`）；
  2. `S62_large_stream_32_64_scaling`：`s32_xor_ssa=8/12`（`6844/6845/6849/6850` 为 `0.0`）、`null32=11/12`（`6848: 0.1052`）；另记录 `s64_and3` 仅 `6851=0.0`、`2key` 仅 `6849=0.0`；
  3. `S62_core_regression` 主线未改动 `arcade_wb` 为 `0.4473`（精确 `0.000000` 持平，较 `0.45` 低 `0.0027`）。
- **诚实边界**：`ResidualRecruitZone` 为工程上的固定预算残差触发稀疏候选池与剪枝回收机制，不宣称为生物突触发生等价或无界阶数发现；内生节律仍报告 `UnavailableNoLocalCycle`；主观体验仍作开放问题。
- 本轮 `v1` 封板打 tag **`stage6-2-v1`**；按预注册规则允许在已查看种子 `6840..=6851` 上做只读因果诊断后，冻结 1 轮 `stage6-2-v2` 并在全新未见种子 **`6940..=6951`** 上验证。
