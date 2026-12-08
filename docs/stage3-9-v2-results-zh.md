# Stage 3.9 v2 封板确认报告（轻量删补丁 — **0 `base_hold > 1`、0 `MIN_CONF`、`16/16` 全过**）

- 日期：2026-12-08
- 状态：**封板（`stage3-9-v2`）**——主线 `Mode::SpikingBinary` **`16/16` 全部冻结门 PASS**（胜过连续率参照 `SparseScalar` `15/16`；三步路线第 **① 步“轻量删补丁”圆满收尾**，下一步转入 **② D 部分：间接工具 / 非 2D 感官 / 多目标冲突 + `EpisodicMemory`**）
- 冻结预注册：[stage3-9-v2-prereg-zh.md](stage3-9-v2-prereg-zh.md)（commit `30d05c6`，SHA-256 `052179fb9179779b7d07133d19647ba0ea6954e1270a31f16a43e1056a93d504`）
- 原始结果 JSON：[stage3-9-v2-results.json](stage3-9-v2-results.json)（SHA-256 `46eaab803340a9e6110a8341490b2e6e5b199ae139de09d523d1711cf380cb9a`）
- 历史记录全部保持不动：`stage3-9-v1`（`5140..=5151`，`13/16`）、`stage3-8-v2`（`15/15`）、`stage3-7-v2`（`11/11`）。
- 全新未见确认种子：**`5240..=5251`**（12 颗；`2140..=5251` 均已查看，下次未见种子起点 **`5340..=5351`**）
- 运行环境：`ho229@192.168.0.102`（纯 CPU，`--threads 32`，`--locked --offline`，`RUSTFLAGS="-D warnings"`，耗时 `2m27s`；远端 `/tmp/isla-s39v2` 已清理）

---

## 1. 总判定与工程核验

- **主线 `Mode::SpikingBinary`（1-bit 稀疏脉冲）：`16/16` PASS**（胜参照 `SparseScalar` `15/16`）。
- **参照 `Mode::SparseScalar`（仅作对照）：`15/16` PASS**（`S39_active_verify_remap` `ct_full=0.842 vs 0.845, hb=9/12` FAIL）。
- **真正删掉的补丁（`agency.rs`）**：
  - `base_hold > 1` / `base_hold <= 1` / `let inertial`：**`0` 处**；
  - `MIN_CONF = 0.35` 硬门槛：**`0` 处**（改由 `self_local` 在线真实学习 `STAY` 静止后果取代）；
  - `self_local` / `ego_self` / `ego_world` 改用任务无关的互不重叠 `K=8` 稀疏集群（`w_out` 全从 `0.0` 起步，隐层从 `256` 缩至 `na × 8 = 24..32`）；
  - 上层二阶精度门控连续注意衰减 `1 - 0.80 * local_auth * vis_conf` 与统一几何 `ray_open` 全线生效。
- **工程边界（全通过）**：`agency.rs = 523 ≤ 525` 行；`isla-core = 3,800 ≤ 3,805` 行；仅 **1 个 `pub struct Agent`**；`graph.rs / zone.rs / events.rs / vision.rs / percept.rs` **0 字节改动**；`0` 警告；单测 **`23/23`**（`19 isla-core + 4 isla-bench`）；`VERIFY_OK envs=14 graph_modes=2`；单核吞吐双任务均快于参照（`async_saccade 10,104` vs `10,102 ticks/s`、`arcade_wall_bot 22,236` vs `22,032 ticks/s`）。

---

## 2. 冻结门总表（`5240..=5251`，`SpikingBinary` 主线）

| 门 ID | 主线 `SpikingBinary`（v2） | 同种子消融 / 参照对照 | 判定 |
|---|---|---|---|
| `S39_zero_crosstalk` | **`12/12`**：`leak=0.000000`；`na=12` `true=1.0000, a=1.00, dir_null=0.0000`, **8 个中性键真实学出 `p[STAY]=0.95`** | 随机哈希 `rh`: `leak=0.096`（**`45.3%` 键泄漏**），`na12 dir_null=0.014` | **PASS** |
| `S39_active_verify_remap` | **`info=0.999`** vs `rnd=0.448`（**`+0.551`**），`ct_full=0.854 vs off=0.849`（`k=298 vs 310`），`hb&dist=11/12`，`caps=178.7 vs alw=31.8` | 参照 `SparseScalar` FAIL (`hb=9/12`) | **PASS** |
| `S39_drift_verify_cost` | **`ro=12/12`**，**`non_drift=1.000`** vs `rnd=0.747`（`22.0/24`）；正常对局 `11/12`：**`vf=0.0070`**，`net=+220`，`eff=0.2` | `Always`: `vf=0.500, net=+124, eff=101.2` | **PASS** |
| `S39_body_transfer` | **`12/12` 满分**：`same=1.000 (pre20=1.00 vs 0.58, pc=35.5 vs 42.4)`、`rot=1.000`、`dec_a=0.00 (fa=0.000, ab=17.0, vf=0.20)` | 零误认、有界中止 | **PASS** |
| `S39_passive_continue` | **`11/12`**：零主体 `loc≤0.000, vt=0, ext_a=1.00, bacc=0.9586`；断连后 **`bacc=0.986`** | `SparseScalar 0.9457 / 0.976` | **PASS** |
| `S39_noise_vs_shift` | **`12/12`**：`p10=0.893/sf=0.955/ret=6.3` vs `fo=0.623/0.702/60.8`（`9.7×`），`k=2.6/n85=2.92`，`drift=0.000` | `p15=0.745/0.928` vs `fo=0.432/0.502` | **PASS** |
| `S39_calibration` | **`12/12`**：`err_mae=0.0100, var_mae=0.0039, vol=(0.085→0.786), brier=(0.0040→0.580)` | `conf=(0.767 > 0.000)` | **PASS** |
| `S39_l3_revoke` | **`12/12`**：`s2=0.4747` vs `always_on=0.3143`（`+16.0 pp`） | `ret=1.0, hb=1.0` | **PASS** |
| `S39_agent_no_body` | **`12/12` 全 `0.0000`** | 累计 **132/132** 零误认 | **PASS** |
| `S39_agent_cross` | **`11/12`**：`true=0.9505, wrong=0.0162, la=0.966, post=0.9643, 2hands=0.8178` | 同种子 `fo` **FAIL `10/12`** | **PASS** |
| `S39_agent_first_person` | **`11/12`**：`ego=[1,1,1], ret=1.7, hb=1.7, nav=413.8 vs 19.2`（`21.6×`） | `SparseScalar 11/12` | **PASS** |
| `S39_agent_offscreen` | **`12/12` 全 `1.0000`** | 屏外 / 遮挡 / 盲回全满分 | **PASS** |
| `S39_agent_async` | **`5/5`（`59/60`）**：`id/rot/tri/rev` 全 `12/12`，`sacc 11/12 (0.901 vs 0.542), sf=0.990` | `rsp=0` | **PASS** |
| `S39_agent_grid_rot` | **`12/12`（`a2_ct=1.000`）**：`net=[+88.4,+86.3,+87.5], jumps=0` | `SparseScalar 12/12` | **PASS** |
| `S39_agent_arcade` | **`wb=0.5223` PASS**（`pad=0.913, sf=0.762, wb_vf=0.0875`）；**`ws=0.4024`（较 v1 `+8.5 pp`）**、`bs=0.3109`、`bb=0.4323` | **`fo_wb=0.4954` FAIL**；**`rh_wb=0.4723` FAIL**（`+5.0 pp`）；胜参照 `wb/ws/bs` | **PASS** |
| `S39_ro_ckpt` | **`12/12`**（`async/arcade/ro_disagree` 全 `12/12`） | `SparseScalar 12/12` | **PASS** |

---

## 3. 诚实保留边界

- `lib.rs` 中仍保留面向惯性事件采样的 `base_hold` 过滤项（`coast_ambig`、`stay_sample`、`stall_lim`），本轮聚焦于 `agency.rs` 自体场内部去补丁（已完全清零）。
- `ArcadeWorld` 上去掉 `MIN_CONF = 0.35` 后，侧墙 `ws` 大涨（`0.317 → 0.402`），底墙 `wb` 为 `0.522`（低于 v1 带 `MIN_CONF` 的 `0.601`，高于同种子 `fo 0.495` 与 `rh 0.472`）——按计划不继续在 Pong 分数上精调，直接转入 **第 ② 步（D 部分，未见种子 `5340..=5351`）**。
