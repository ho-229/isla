# Stage 6.2 `v2` 确认结果（双模式 `5/5 PASS`，全子项 `12/12` 满贯）

- 日期：2026-12-09
- 预注册方案：[stage6-2-v2-prereg-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage6-2-v2-prereg-zh.md)（冻结 commit `2f7f123`）
- 历史 `v1`（保持不动、不改判）：tag `stage6-2-v1`（commit `8dfeb21`，`6840..=6851`，主线 `2/5 PASS`、参照 `3/5 PASS`，详见 [stage6-2-results-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage6-2-results-zh.md)）
- 确认种子：**`6940..=6951`**（12 颗全新未见种子；`2140..=6851` 未复用）
- 原始结果：[stage6-2-v2-results.json](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage6-2-v2-results.json)
  - SHA-256：`dc917fd16381e89fc1d2b1fa6f0fd9c184ea9f76393f922f2f81a5d903af357d`
- 编译与单测：`RUSTFLAGS="-D warnings"` 零警告；`cargo test -j 2 --workspace --locked --offline -- --test-threads=1` **`28/28 PASS`**（`isla-core 24 + isla-bench 4`）；`isla-bench verify` **`VERIFY_OK envs=14 graph_modes=2`**；耗时 `19.13s`（32 线程，远端 `/tmp/isla-s62v2` 已删除确认 `REMOTE_CLEAN`）。
- 改动与行数边界：相对 `v1` 仅改动 [recruit.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/recruit.rs)（`+9/-9`，净 `0` 行，仍 **`153 ≤ 155`**）与 [stage62.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-bench/src/stage62.rs)（`+10/-9`）；`zone.rs 926 ≤ 948`、`lib.rs 777 ≤ 792`、`isla-core` 总计 **`4,944 ≤ 4,965`** 行；全仓仅 **1 个 `pub struct Agent`**；`graph / events / percept / agency / stream / vision` 与 `stage36..stage61.rs` **零字节改动**。

---

## 1. 验收门汇总（主线与参照分开报告）

### 主线：`Mode::SpikingBinary` — **`5/5 PASS`（全部子项 `12/12`）**

| 门 ID | 结论 | 关键指标（含逐种子极值） |
|---|---|---|
| `S62_3way_walls_and_2way_occam` | **PASS** | **`12/12`**（`abl=12/12`：`abl_xor_mx=0.0000, abl_c4_max=0.0178`；`zero_rec=12/12`）｜ `x_ssa / x3_aaa / and3` 全部 **`min=1.0000`** ｜ `2way_occ=0.0000, noise=0.0000` ｜ `ctrl=0.949 [0.921..0.966]` vs `0.508` ｜ **`cut=0.00 (12/12, ret>=1)`** |
| `S62_2key_simultaneous_lock_plan` | **PASS** | **`12/12`** ｜ `rec=1.00, goal=1.00, dist_mx=0.0000` ｜ **`full=0.314 [0.307..0.320]`**（理论上限 `0.333`）vs `norec=0.066 [0.010..0.120]`（最小差 `+0.193`）vs `d1=0.143 [0.120..0.177]`（最小差 `+0.130`） |
| `S62_large_stream_32_64_scaling` | **PASS** | **`32ch=12/12`**（`24` 槽 vs 暴力 `465` 对 **`20×`** 压缩；`sol_rec=0` / `288` 通道；`and3 / x_ssa / x3` 全部 **`min=1.0000`**；`2w=0.0000, n=0.0000`）｜ **`64ch=12/12`**（`24` 槽 vs 暴力 `1,953` 对 **`81×`** 压缩；`sol_rec=0` / `720` 通道；`and3 min=1.0000`；`fp=0.0000`）｜ **`null32=12/12 (mx=0.0000)`** |
| `S62_ro_ckpt_all_10_zones` | **PASS** | **`12/12`**（全 10 区 + 7 动作学习器同开：非法输入零变异、无动作零更新、只读查询零变异、跨缺测/重连检查点逐字节一致） |
| `S62_core_regression` | **PASS** | **`no_body=12/12 (0.0000)`**（连续 28 批 **`336/336`** 零假自我）、**`cross=12/12 (0.9634)`**、`arcade_wb` **`0.5125`** `[0.212..0.794]` vs `tool=false: 0.5125`（精确 **`0.000000`** 持平） |

### 参照：`Mode::SparseScalar` — **`5/5 PASS`（全部子项 `12/12`）**

| 门 ID | 结论 | 关键指标（含逐种子极值） |
|---|---|---|
| `S62_3way_walls_and_2way_occam` | **PASS** | **`12/12`**（`abl=12/12`：`abl_xor_mx=0.0000, abl_c4_max=0.0241`；`zero_rec=12/12`）｜ `x_ssa / x3_aaa / and3` **`min=1.0000`** ｜ `2way_occ=0.0000, noise=0.0000` ｜ `ctrl=0.949 [0.921..0.966]` vs `0.508` ｜ `cut=0.00 (12/12)` |
| `S62_2key_simultaneous_lock_plan` | **PASS** | **`12/12`** ｜ `rec=1.00, goal=1.00, dist_mx=0.0000` ｜ `full=0.313 [0.307..0.320]` vs `norec=0.066 [0.010..0.120]` vs `d1=0.144 [0.120..0.177]` |
| `S62_large_stream_32_64_scaling` | **PASS** | **`32ch=12/12`**（`sol_rec=0`, `1.00/1.00/1.00`, `2w=0.0000, n=0.0000`）｜ **`64ch=12/12`**（`sol_rec=0`, `and3=1.00`, `fp=0.0000`）｜ **`null32=12/12 (mx=0.0000)`** |
| `S62_ro_ckpt_all_10_zones` | **PASS** | **`12/12`** |
| `S62_core_regression` | **PASS** | `no_body=12/12 (0.0000)`、`cross=12/12 (0.9727)`、`arcade_wb` **`0.5417`** `[0.235..0.731]` vs `tool=false: 0.5417`（精确 `0.000000` 持平） |

*注：即便按 `v1` 更严的 `abl_c4 <= 0.10` 口径，本批 `abl_c4_max` 也仅 `0.0178 (SB) / 0.0241 (SS)`，同样 `12/12` 通过。*

### 下一代显式诊断墙探针（`ExpectedWall`）

- `S62_4way_xor_wall_probe`：双模式 `max_auth = 0.0000`（4 阶 `XOR(e0,e1,e2,a_bit)` 超出 3 阶目数上限）
- `S62_lag2_ssa_wall_probe`：双模式 `max_auth = 0.0000`（滞后 2 拍 3 阶 `XOR(e0(t-2),e1(t-2),a(t-1))` 超出 `ls=1` 生成器）

### 单核吞吐（`recruit_32ch_24slot`，`8,192` 拍）

- `SpikingBinary`：**`6,465 ticks/s`（`154.67 us/tick`）**（较 `v1` `6,224` 略快）
- `SparseScalar`：`6,437 ticks/s`（`155.36 us/tick`）

---

## 2. `v1 → v2` 因果改进核对

- **幅度加权剪枝**（`evidence() <= 0.5` 替换未加权整数随机游走 `wins <= losses + 1`）：`32ch x_ssa` 从 `8/12 (0.67)` 升至 **`12/12 (min=1.0000)`**（设计种子 `24/24` + 未见确认 `24/24` 双模式合计）。
- **瞬态外部掩码恢复**（`ext_ok && !sol` 回收槽位时回绕 `qpos = 0, co_stage = 0`）：`2key` 从 `11/12 (0.298)` 升至 **`12/12 (0.314 vs 0.066 / 0.143)`**。
- **两阶段共现突击**（`pos_cnt >= 12` 与 `40`）：`64ch AND3` 从 `11/12 (0.92)` 升至 **`12/12 (min=1.0000)`**。
- **空世界极值抑制**（`AuthorityGate::new(3)` + `SSA lr=0.18`）：`null32_mx` 从 `0.1052 (11/12)` 降至 **`0.0000 (12/12)`**（双模式全零）。
- 全部已解释通道（`v1 + v2` 合计 `32ch` `1,152` 通道 + `64ch` `2,880` 通道 = **`4,032` 条已解释通道**）招募数**严格为 `0`**。

---

## 3. 诚实边界与未解决项

- `ResidualRecruitZone` 为工程上的固定预算残差触发稀疏候选池与剪枝回收机制，不宣称为生物突触发生等价或无界阶数通用发现；
- 当前仍限于 3 阶与 `ls=1` `SSA` 候选生成（两项 `ExpectedWall` 探针诚实保持 `0.0000`）；
- 内生节律仍报告 `UnavailableNoLocalCycle`；主观体验仍作开放问题；
- 本轮结果封板提交并打 tag **`stage6-2-v2`**，`stage6-2-v1`（`8dfeb21`）保持不可变追溯。
