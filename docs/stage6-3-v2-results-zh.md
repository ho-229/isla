# Stage 6.3 `v2` 确认结果（双模式 `3/5 PASS`，封板保留不追加 `v3`）

- 日期：2026-12-09
- 预注册方案：[stage6-3-v2-prereg-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage6-3-v2-prereg-zh.md)（冻结 commit `cf2018e`，声明本轮为唯一允许 `v2`，不改阈值、不挑种子、不追加 `v3`）
- 历史 `v1`（保持不动、不改判）：tag `stage6-3-v1`（commit `f18ad0a`，`7040..=7051`，主线 `2/5 PASS`、参照 `0/5 PASS`，见 [stage6-3-results-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage6-3-results-zh.md)）
- 确认种子：**`7140..=7151`**（12 颗全新未见种子；`2140..=7051` 未复用）
- 原始结果：[stage6-3-v2-results.json](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage6-3-v2-results.json)
  - SHA-256：`20bfc3c4ec3d2fe350f50ec406178a94618cfa6566b3d8a25c84b7fca045e099`
- 编译与单测：`RUSTFLAGS="-D warnings"` 零警告；`cargo test -j 2 --workspace --locked --offline -- --test-threads=1` **`29/29 PASS`**（`isla-core 25 + isla-bench 4`）；`isla-bench verify` **`VERIFY_OK envs=14 graph_modes=2`**；耗时 `42.46s`（32 线程，远端 `/tmp/isla-s63v2` 已删除确认 `REMOTE_CLEAN`）。
- 改动与行数边界：相对 `v1` 仅改动 [planner2d.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/planner2d.rs)（`+13/-13`，净 `0` 行，仍 **`167 ≤ 170`**）与 [stage63.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-bench/src/stage63.rs)（`+73/-59`）；`vision.rs 624 ≤ 628`、`lib.rs 792 ≤ 802`、`recruit.rs 153 ≤ 155`、`isla-core` 总计 **`5,133 ≤ 5,155`** 行；全仓仅 **1 个 `pub struct Agent`**；`graph / events / percept / agency / stream / zone` 与 `stage36..stage62.rs` **零字节改动**；`stage63.rs` **零** `bfs_first / cur_dir / action_for_dir` 拐杖。

---

## 1. 验收门汇总（主线与参照分开报告；失败门保持 `FAIL`）

### 主线：`Mode::SpikingBinary` — **`3/5 PASS`**

| 门 ID | 结论 | 关键指标（含逐种子分布） |
|---|---|---|
| `S63_blind_2d_tool_no_crutch` | **PASS** | **`10/12`**（**`null=12/12 mx=0.0000`**）｜ **`caps=57.1, haz=1.0`**（`98.3%` 精度）vs `noplan=0.0` vs `rand=0.0` ｜ **`nail_ok=12/12`**, `wall=0.0000, ball=0.0000`（未过：`7143` `ga=0.0` 但 Phase b 实得 `caps=64, haz=0`；`7146` `caps=2, haz=3`） |
| `S63_blind_2d_key_door_subgoal` | **FAIL** | `2room=9/12`（主臂 **`143/144 (11.9/12, 99.3%)`**, **`clean=11.9/12 (99.3%)`**, **`rev=144/144 (12.0/12, 100%)`** vs `noplan=5.8/12` [`+6.1/12`]；仅 3 颗 `noplan` 偶得 `9/11/9` 差值 `< +4`）｜ `chain3=7/12`（`7.8/12` vs `noplan=1.3/12` [`6×`]；8 颗 `11..12/12`，4 颗奇种子锁死后混淆记负得 `0/12`） |
| `S63_continual_ABCA_transfer` | **FAIL** | **`grid=12/12`**（**`slots=3.00`** 精确 3 槽回召 `A` 无新建第 4 槽，`A2=61.6`, `early250=0.8` [单槽 `ReafferenceField` 重绑定延迟] vs `1slot_A2=65.5`）｜ **`stream3=12/12`**（`ret=3.0, nmx=0.0000`）｜ `dg3=0/12`（`0.222, rej=2.5` vs `nodg=0.208`，见 §2 说明） |
| `S63_zero_tuning_unseen_envs` | **PASS** | **`swamp18x11=10/12`**（**`sol=12.0/12`**, **`net=11.74`** vs **`nocost=-0.86` [`+12.60` 代价回避增益]** vs `np=11.74` vs `rn=-3.85`）｜ **`lwall14x11=10/12`**（**`caps=23.2`** [通过 10 颗 `14..37`] vs `greedy_L1=0.0` vs `rn=0.0`） |
| `S63_ro_ckpt_and_core_regression` | **PASS** | **`ro=12/12`**（全 11 部件 + 9 动作计数）｜ **`no_body=12/12 (0.0000)`**（连续 30 批 **`360/360`** 零假自我）｜ **`cross=12/12 (0.9661)`** ｜ **`arcade_wb=0.5585`** vs `0.5585`（精确 **`0.000000`** 持平） |

### 参照：`Mode::SparseScalar` — **`3/5 PASS`**

| 门 ID | 结论 | 关键指标 |
|---|---|---|
| `S63_blind_2d_tool_no_crutch` | **PASS** | **`10/12`**（`null=12/12 mx=0.0000`, `caps=55.2, haz=0.9` [`98.4%`] vs `noplan=0.0, rand=0.0`, `nail=12/12`, `wall=0.0000, ball=0.0000`；未过 `7140` `2/3`, `7143` `ga=0.0 / caps=64`） |
| `S63_blind_2d_key_door_subgoal` | **FAIL** | `2room=9/12`（`s1=11.9/12, clean=11.9/12, rev=12.0/12` vs `noplan=6.0/12`）｜ `chain3=8/12`（`7.9/12` vs `noplan=1.5/12`） |
| `S63_continual_ABCA_transfer` | **FAIL** | **`grid=10/12`**（`slots=3.00, A2=55.1, early250=0.6` vs `1slot_A2=52.9`）｜ **`stream3=12/12`**（`ret=3.0, nmx=0.0000`）｜ `dg3=0/12`（`0.222, rej=2.5` vs `nodg=0.208`） |
| `S63_zero_tuning_unseen_envs` | **PASS** | **`swamp18x11=10/12`**（`sol=12.0/12, net=11.74` vs `nocost=-0.89`, `np=11.88`, `rn=-3.85`）｜ **`lwall14x11=10/12`**（`caps=23.7` [通过 10 颗 `14..45`] vs `greedy=0.0, rn=0.0`） |
| `S63_ro_ckpt_and_core_regression` | **PASS** | **`ro=12/12`**、`no_body=12/12 (0.0000)`、`cross=12/12 (0.9675)`、`arcade_wb=0.4774` vs `0.4774`（精确 `0.000000` 持平） |

### 下一代显式诊断墙探针（`ExpectedWall`）

- `S63_two_box_coupled_sokoban_wall_probe`：双模式 `mean_caps = 0.17`（对比单箱 `57.1` 低 **`336×`**，如预期超出单箱 `tool_peak` 规划边界）
- `S63_remote_hidden_key_unseen_door_wall_probe`：双模式 **`mean_uv = -0.850`**（精确命中 `-0.85`，如预期超出可见像素消失归因边界）

### 单核吞吐（`planner2d_16x10_tool`，`8,192` 拍）

- `SpikingBinary`：`1,314 ticks/s`（`760.95 us/tick`，含每拍对静态轨迹做 512 维 DG `EpisodicMemory` 编码 + 联合推箱 BFS）
- `SparseScalar`：`1,330 ticks/s`（`751.90 us/tick`）

---

## 2. 已证实突破与两项 `FAIL` 门的真实机理记录

- **已证实突破**：
  1. **历史 2D 拐杖彻底拆除**：在零 `bfs_first / cur_dir / action_for_dir / oracle gp`、原生 `Rotate90` 下，纯 `Agent::step` 双模式通过 `S63_blind_2d_tool_no_crutch`（`caps=57.1/55.2 vs 0.0`, `haz=1.0/0.9`, `nail=12/12`, `wall/ball/null=0.0000`）。
  2. **零调参未见环境双模式通过**：`18×11 DetourKeySwamp`（`sol=12.0/12, net=11.74 vs nocost=-0.86 [+12.60], rn=-3.85`）与 `14×11 LWallCorridorBox`（`Rev180`, `caps=23.2/23.7 vs greedy_L1=0.0, rn=0.0`）使用同一默认 `use_2d_planner=true` 配置零调参通过。
  3. **DG 512 维正交 `EpisodicMemory` 消除子集串扰**：`2room` 干净选真钥匙率从 `v1` 的 `7.2/12 (SB) / 6.0/12 (SS)` 飙升至 **`11.9/12 (143/144 = 99.3%)`**，翻转后 **`12.0/12 (144/144 = 100%)`**。
  4. **连续 `A → B → C → A`**：2D `GridWorld` **`12/12 (SB) / 10/12 (SS)`** 精确保持 `3.00` 槽回召 `A`；3 阶因果流改线 **`12/12`** 双模式（`ret=3.0, nmx=0.0000`）；`no_body` 续写连续 30 批 **`360/360`** 零假自我。
- **两项 `FAIL` 门真实发现（不改判，留作后续研究线索）**：
  1. **`S63_blind_2d_key_door_subgoal`**：`2room` 主臂 `143/144` 仅因 3 颗 `noplan` 偶得 `9..11/12` 以 `9/12` 差 1 颗未达 `10/12`；**`chain3` 暴露了真实的“锁死后混淆归因”现象**——4 颗种子（`7141/7143/7145/7149`）在首局先踩假诱饵 `d1` 锁死门后，继续踩真钥匙 `k1` 见门未开，便把 `k1` 也写成 `-0.85`（在缺乏“门已被前序动作锁死”隐状态条件化时，双双记负致死锁 `0/12`）。
  2. **`S63_continual_ABCA_transfer` 的 `dg3` 子项**：仅 `1/6` 或 `2/6` 写入命中（`rej=2` 或 `4`），系 `run_dg_abca` 固定单向重锚定 `[0, 2, 1, 1, 1]` 导致多数语境下消费帧 `self_hint` 失锁（注：4 选 1 情景记忆 + `T4` 干扰项拒写本身已在 `stage6-1-v1/v2` 双模式确认 `24/24 = 1.000`）。
- **诚实边界**：`Planner2D` 为工程任务无关 2D 网格局部可达性/单箱联合 BFS + DG 外观因果归因（512 维 DG 每拍查表将 `planner2d_16x10_tool` 单核吞吐从 `v1` `2,680` 降至 `1,314 ticks/s`）；`ReafferenceField` 仍为单槽（`A2` 前 250 拍 `early=0.8 (SB) / 0.6 (SS)`）；不宣称生物突触/海马等价、多箱通用求解或隐状态因果推理；内生节律仍报告 `UnavailableNoLocalCycle`；主观体验仍作开放问题。
