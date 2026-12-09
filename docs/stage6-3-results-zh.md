# Stage 6.3 `v1` 确认结果（封板保留，不改判）

- 日期：2026-12-09
- 预注册方案：[stage6-3-prereg-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage6-3-prereg-zh.md)（冻结 commit `c9d9525`）
- 确认种子：**`7040..=7051`**（12 颗全新未见种子；`2140..=6951` 未复用）
- 原始结果：[stage6-3-results.json](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage6-3-results.json)
  - SHA-256：`3117d4b7ce9cef8136465de7ea667e203464e756e609e9d884dff36bc135b85a`
- 编译与单测：`RUSTFLAGS="-D warnings"` 零警告；`cargo test -j 2 --workspace --locked --offline -- --test-threads=1` **`29/29 PASS`**（`isla-core 25 + isla-bench 4`）；`isla-bench verify` **`VERIFY_OK envs=14 graph_modes=2`**；耗时 `28.79s`（32 线程，远端 `/tmp/isla-s63` 已删除确认 `REMOTE_CLEAN`）。
- 行数与边界：`planner2d.rs 167 ≤ 170`、`vision.rs 624 ≤ 628`、`lib.rs 792 ≤ 802`、`recruit.rs 153 ≤ 155`、`isla-core` 总计 **`5,133 ≤ 5,155`** 行；全仓仅 **1 个 `pub struct Agent`**；`graph / events / percept / agency / stream / zone` 与 `stage36..stage62.rs` **零字节改动**；`stage63.rs` **零** `bfs_first / cur_dir / action_for_dir` 拐杖。

---

## 1. 验收门汇总（主线与参照分开报告；失败门保持 `FAIL`）

### 主线：`Mode::SpikingBinary` — **`2/5 PASS`**

| 门 ID | 结论 | 关键指标 |
|---|---|---|
| `S63_blind_2d_tool_no_crutch` | **PASS** | **`10/12`**（**`null=12/12 mx=0.0000`**）｜ **`caps=56.5, haz=1.0`**（`98.3%` 精度）vs `noplan=0.0` vs `rand=0.0` ｜ **`nail_ok=12/12`**, `wall=0.0000, ball=0.0000`（未过：`7040` `ga=0.05` 但后续 `caps=62`；`7042` `caps=0, haz=1`） |
| `S63_blind_2d_key_door_subgoal` | **FAIL** | `2room=0/12`（主臂 **`s1=12.0/12, rev=12.0/12`**, `clean=7.2/12` [`7040/7044/7048=0`]；但 90 拍过宽使 `noplan` 也扫完房间得 `12.0/12`）｜ `chain3=6/12`（**`11.6/12`** vs `noplan=6.3/12`，因 110 拍下 6 颗 `noplan` 碰巧 `12/12`） |
| `S63_continual_ABCA_transfer` | **FAIL** | **`grid=11/12`**（**`slots=3.00`** 精确 3 槽回召 `A`，`A2=62.2`，`early250=1.2` [单槽 `ReafferenceField` 重绑定延迟] vs `1slot_A2=59.7`）｜ **`stream3=12/12`**（`ret=3.0, nmx=0.0000`）｜ `dg3=0/12`（`0.000, rej=0`，harness 喂入 `prev_action=None` 致 `self_hint=None`） |
| `S63_zero_tuning_unseen_envs` | **FAIL** | `swamp18x11=2/12`（主臂 **`sol=12.0/12, net=11.74`** vs `rand=-5.77`；但 `noplan` 内置 `val_field` 也含 `cell_effort` 达 `11.65`，10/12 颗同打满 `12.00` 严格不等式无法超越）｜ **`lwall14x11=12/12`**（**`caps=26.8 [10..33]`** vs `greedy_L1=0.0` vs `rand=0.0`） |
| `S63_ro_ckpt_and_core_regression` | **PASS** | **`ro=12/12`**（全 11 部件 + 9 动作计数）｜ **`no_body=12/12 (0.0000)`**（连续 29 批 **`348/348`**）｜ **`cross=12/12 (0.9624)`** ｜ **`arcade_wb=0.4791`** vs `0.4791`（精确 `0.000000` 持平） |

### 参照：`Mode::SparseScalar` — **`0/5 PASS`**

| 门 ID | 结论 | 关键指标 |
|---|---|---|
| `S63_blind_2d_tool_no_crutch` | **FAIL** | `9/12`（`null=12/12 mx=0.0000`, `caps=50.8, haz=1.2` vs `noplan=0.0, rand=0.0`, `nail=12/12`, `wall=0.0000, ball=0.0000`；未过 `7040` `ga=0.05/caps=62`, `7042/7046` `caps=0, haz=1`） |
| `S63_blind_2d_key_door_subgoal` | **FAIL** | `2room=0/12`（`s1=12.0/12, rev=12.0/12, clean=6.0/12` vs `noplan=12.0/12`）｜ `chain3=5/12`（`9.8/12` vs `noplan=5.2/12`） |
| `S63_continual_ABCA_transfer` | **FAIL** | **`grid=11/12`**（`slots=3.00, A2=58.8, early250=0.4` vs `1slot_A2=35.1`）｜ **`stream3=12/12`**（`ret=3.0, nmx=0.0000`）｜ `dg3=0/12`（`0.000`） |
| `S63_zero_tuning_unseen_envs` | **FAIL** | `swamp18x11=2/12`（`sol=12.0/12, net=11.83` vs `np=11.65, rn=-5.77`）｜ **`lwall14x11=12/12`**（**`caps=25.4 [10..33]`** vs `greedy=0.0, rn=0.0`） |
| `S63_ro_ckpt_and_core_regression` | **FAIL** | `ro=12/12`、`no_body=12/12 (0.0000)`、`cross=12/12 (0.9517)`、`arcade_wb=0.4269` vs `0.4269`（精确 `0.000000` 持平，种子波动低于 `0.45`） |

### 下一代诊断墙探针（`ExpectedWall`）

- `S63_two_box_coupled_sokoban_wall_probe`：双模式 `mean_caps = 0.17`（对比单箱 `56.5` 降 **`332×`**）
- `S63_remote_hidden_key_unseen_door_wall_probe`：双模式 `mean_uv = 0.000`

### 单核吞吐（`planner2d_16x10_tool`，`8,192` 拍）

- `SpikingBinary`：`2,680 ticks/s`（`373.09 us/tick`，全程运行联合推箱 BFS）
- `SparseScalar`：`10,279 ticks/s`（`97.29 us/tick`，`s=7040` 延迟获得工具）

---

## 2. 根因记录（用于冻结唯一 `v2`）

1. **`AppearanceValenceNet`（64 隐元）子集形状串扰**：
   - `2room` 中 `decoy (2×1)` 是 `goal (2×2)` 的严格像素子集，导致 `7040/7044/7048` 等种子 `vis.track_valence(decoy) >= 0.25` 误入 `pos_goals`（`clean1 = 0/12`）；
   - `tool` 中 `hz (3×1)` 负效用串扰到 `gp (2×2)`（`7042/7046: caps=0, haz=1`）。
   - 修复：在 `planner2d.rs` 中（a）`tool_val` 改用既有零改动 `EpisodicMemory(16, 2, ..., true)`（DG 512 维正交分离，消除 `3×1 → 2×2` 串扰），（b）`pos_goals` 排除 `unlock_val < -0.30` 的已知假诱饵并要求 `vv >= 0.45`。
2. **三项纯 harness 区分度/时序缺陷**：
   - `run_dg_abca`：仅 `reconnect` 后 1 拍 `prev_action=Some(1)` 未等 `self_hint` 锁定，且 `prev_action=None` 致 `dg_acc=0.000, rej=0`；
   - `2room / chain3`：`90 / 110` 拍步预算过宽，`noplan` 顺手扫光全房间也 `12/12`；`swamp18x11` 与 `noplan` 同达理论上限 `12.00`（严格不等式 `12.00 > 12.00` 恒假），应改用单选锁/紧步预算与 `use_cost_gate=false` 代价消融；
   - `tool` Phase (a)：`7040` 在 `1,200` 拍时刚起势（`ga=0.05`，Phase (b) 实得 `caps=62`），`1,400` 拍即可充分覆盖随机起步波动。
- **诚实边界**：`Planner2D` 为工程任务无关 2D 网格局部可达性/单箱联合 BFS + 稀疏外观归因；`ReafferenceField` 单槽重绑定延迟如实报告；内生节律仍为 `UnavailableNoLocalCycle`；主观体验仍作开放问题。
- 本轮封板打 tag **`stage6-3-v1`**；按预注册规则允许 1 轮冻结 `stage6-3-v2`（全新未见种子 **`7140..=7151`**）。
