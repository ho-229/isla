# Stage 7.1 (`stage7-1-v2`) 确诊实验结果（`8140..=8151`）

- **对应冻结预注册**：[stage7-1-v2-prereg-zh.md](stage7-1-v2-prereg-zh.md)（提交 `9fb1139`）
- **原始结果 JSON**：[stage7-1-v2-results.json](stage7-1-v2-results.json)
- **JSON SHA-256**：`b41273fd2c82e54987ee6f83e1ff97523fdc3475adf04a2b6e98c347ed62674a`
- **验证种子**：全新未见 `8140..=8151`（12 个种子；耗时 `17.33s`，远端 32 线程，完成后已清空 `/tmp/isla-s71-v2` 并确认 `REMOTE_CLEAN`）
- **历史不改判与边界声明**：`stage7-1-v1`（标签 `stage7-1-v1`，提交 `abf19bc`，双模式 `2/5 PASS`）与 `docs/stage7-1-results.{json,md}` 保持 `0 bytes diff`；受保护核心模块（`graph.rs`、`events.rs`、`zone.rs`、`agency.rs`、`percept.rs`、`vision.rs`、`stream.rs`、`planner2d.rs`、`ops.rs`、`recruit.rs`、`stream_zones.rs`、`lib.rs`）与历史基准 `stage1..stage70.rs` 均 `0 bytes diff`；`isla-core = 6,000 LOC`（满足 `≤ 6,000`），单 `pub struct Agent`，本地 `36/36` 单元测试与 `VERIFY_OK` 全部通过。

---

## 1. 验收门总表（主线与对照严格分报，失败门如实保留）

### 主验收线：`Mode::SpikingBinary`（**1/5 PASS**）

| 验收门 | 结论 | 关键指标（均值 / 逐种子通过数） | 实证亮点与未过门原因 |
|---|---|---|---|
| `S71_autonomous_6step_pulse_chain_exponential_wall` | **FAIL** | `ok=6/12` \| `cur=12.6` vs `rand=0.0` vs `flat=0.0` \| `plan=1.9 us/q` | 首次打穿 $1/4096$ 脉冲链指数壁（`8140=29, 8143=21, 8146=34, 8148=19, 8149=25, 8150=21`，而 `rand` 与 `flat` 全 12 种子均为 `0`），另 6 种子呈明显双峰 `{0, 25}` 截断 |
| `S71_hard_and_passive_noisy_tv_immunity` | **FAIL** | `ok=6/12` \| `cur=29.5` vs `rand=0.6` \| `tv_late=0.0336` \| `static_auth=0.0000` | `static_auth=0.0000`（12/12 零雪花权威）；6 种子达标（最高 `53`），另 4 种子遇同一冷启动截断致 `tv_late` 微超 `0.02` |
| `S71_multimodal_2d_stream_active_curiosity` | **FAIL** | **`ok=10/12`** \| **`full=26.5` vs `nobridge=8.3`（3.2×）** \| **`b0->c0=0.97`（12/12），`body_auth=1.00`（12/12）**（`Planner2D=OFF`） | 单种子达标 `10/12`、均值 `26.5 >= 22.0`、`3.2× >= 2.5×` 均过线；**仅**因零瞬移后 `SUBGOAL_RANDOM+BRIDGE` 也飙升至 `25.7` 而未满足 `full >= rand + 5.0` |
| `S71_live_and_diamond_and_break_reroute` | **FAIL** | `ok=3/12` \| `dia=18.4` vs `flat=9.0` vs `norec=4.9 (c4=0.75)` \| `p1=1.00 -> bak=12.2 vs 0.0` | 菱形门 `8/12` 打出 `24–28`；断边后 6 步脉冲备选链 `6/12` 自主重爬打出 `18–30 vs 0`（其余 6 种子呈同源 `{0, 25}` 双峰） |
| `S71_ed_parity_ro_ckpt_no_body_and_walls` | **PASS** | **`ed=12/12`** \| **`ro=12/12`** \| **`no_body=12/12 (mx=0.0000，累计 468/468)`** \| **`arcade_wb=0.4655 (diff=0.000000)`** | 全 12/12 逐拍等价、只读/检查点与零回归 |

- **3 条诚实边界探针（`ExpectedWall`）**：
  - `S71_zero_utility_no_utility_goal_wall`：`false_plans = 0/12`
  - `S71_pure_noise_zero_curiosity_plan_wall`：`false_plans = 0 / 7,200`
  - `S71_frozen_learn_false_zero_curiosity_wall`：`visit_deltas = 0/12`
- **单核规划吞吐**：`419,856 queries/s`（**`2.38 us/query`**）

### 对照参考：`Mode::SparseScalar`（**1/5 PASS**，仅作参考，不替代主线）

| 验收门 | 结论 | 关键指标 |
|---|---|---|
| `S71_autonomous_6step_pulse_chain_exponential_wall` | **FAIL** | `ok=4/12` \| `cur=9.7` vs `rand=0.0` vs `flat=0.0` |
| `S71_hard_and_passive_noisy_tv_immunity` | **FAIL** | `ok=9/12` \| `cur=44.3` vs `rand=0.6` \| `tv_late=0.0283` \| `static_auth=0.0000` |
| `S71_multimodal_2d_stream_active_curiosity` | **FAIL** | `ok=6/12` \| `full=17.6` vs `rand=21.5` vs `nobridge=8.3` \| `b0->c0=0.98` |
| `S71_live_and_diamond_and_break_reroute` | **FAIL** | `ok=2/12` \| `dia=15.1` vs `flat=7.5` vs `norec=4.9 (c4=0.58)` \| `p1=1.00 -> bak=8.4 vs 0.0` |
| `S71_ed_parity_ro_ckpt_no_body_and_walls` | **PASS** | `ed=12/12` \| `ro=12/12` \| `no_body=12/12 (mx=0.0000)` \| `arcade_wb=0.4776 (diff=0.000000)` |

- 3 条 `ExpectedWall` 探针全 `0`。

---

## 2. 科学总结与深层根因定位（严格遵守停止条件，不再加轮）

### 本阶段已获得的决定性因果实证
1. **跨模态 2D 具身 + 4 步抽象链完全脱离 `Planner2D` 跑通**：在零瞬移物理房间中，主线达到 **`10/12`、`full = 26.5 vs nobridge = 8.3 (3.2×)`、`body_auth = 1.00 (12/12)`、`b0->c0 = 0.97 (12/12)`**；且不开启好奇的 `SUBGOAL_RANDOM+BRIDGE` 也达到 `25.7`，证实 `CausalSubgoalPlanner + BridgeMotor` 已在纯 2D-抽象锁存任务上完全成熟。
2. **好奇首次实证打穿 $1/4096$ 指数脉冲壁与断边深链重爬**：在随机探索与 `FLAT_D3` 全部 `0.0`（24/24 次归零）的 6 步 1-tick 脉冲链（Gate 1 与 Gate 4B）上，子目标脚手架好奇在 6/12 种子上自主攀爬全链打出 **`19–34`** 与 **`18–30`** 收益，且对被动+硬可控雪花屏保持 **`static_auth = 0.0000`**（双轮 24/24 种子全零）和 3 条 `ExpectedWall` 全零。
3. **事件驱动精确等价闭环稳固**：`ChannelAgency` 懒回放修复后，带完整好奇与子目标规划的 `ed = 12/12` 逐拍等价、`no_body` 累计 **`468/468 (0.0000)`**。

### 唯一共同的底层瓶颈：`CrossChannelConjZone` 的暗通道冷启动 `0.50` 惩罚（导致 `{0, 25}` 双峰）
`pulse6`（`[29, 0, 1, 21, 1, 0, 34, 0, 19, 25, 21, 0]`）、`p2_bak_cur`（`[0, 18, 19, 2, 22, 27, 28, 1, 0, 30, 0, 0]`）与 `noisy_tv` 均呈现极清晰的**全通或全零双峰**：
- **直接机制**：[stream_zones.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/stream_zones.rs)（本轮预注册锁定 `0 bytes diff`）中，`CrossUnit::new` 将所有未观测过的 2 路读出 `c_maps` 统一初始化为 `0.50`，而 `world` 衰减更快。深层脉冲通道在首次被好奇爬到之前一直保持 `0`，导致其 `AuthorityGate` 在**从未见过一次正事件之前就被迫记下 `40–60` 次虚假的冷启动 `losses`**！
- 于是凡在 `CONFIRM_CAP = 44` 内勉强跨过 `auth = 0.05` 的种子（解锁上升上限 `110`），立刻一口气冲到 `21–34` 分；而停在 `auth = 0.03..0.04` 的种子在 44 次时被截断归零。
- 这说明问题已经不在规划器或好奇算法本身，而在上游 `CrossChannelConjZone`（与 `ChannelAgency`）的**暗通道冷启动先验**：未观察到任何 `1` 脉冲的静默通道（`flips == 0`）本就不该给 `AuthorityGate` 记入冷启动 `losses`（或 `c_maps` 应随 `world.base_p` 同步冷启动而非硬置 `0.50`）。

> **工程边界声明**：`CausalSubgoalPlanner` 与 `plan_curiosity_action` 是构建在已学习稀疏脉冲因果图上的只读图算法，不宣称生物 PFC/多巴胺电路等价；内生节律仍报 `UnavailableNoLocalCycle`，主观体验仍作开放问题。
