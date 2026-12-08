# Stage 3.9 v1 确认报告（轻量删补丁：互不重叠稀疏动作集群 + 移除 `agency.rs` `base_hold > 1` 分叉）

- 日期：2026-12-08
- 状态：**如实记录并封存为 `stage3-9-v1`（`13/16 PASS / 3/16 FAIL`）**；按预注册，将冻结唯一 1 轮 **Stage 3.9 v2**（全新未见种子 `5240..=5251`）：删去 `MIN_CONF` 补丁、让 `self_local` 真正学习 `STAY` 静止后果，并修 `run_drift_cost` `t=419` 末拍 `prev_action` 错位。
- 冻结预注册：[stage3-9-prereg-zh.md](stage3-9-prereg-zh.md)（commit `2302bb4`，SHA-256 `41d9da8f5cec686a088f5edcfddad3225bdd2ca64feade683afc377fe1010401`）
- 原始结果 JSON：[stage3-9-results.json](stage3-9-results.json)（SHA-256 `09c78e9c923375315ce634e7e4807752824325f1e2b72fbf2a12cdf9fa45f949`）
- 确认种子：**`5140..=5151`**（12 颗；未放宽阈值、未挑种子、未重跑；`2140..=5151` 均已查看）
- 运行环境：`ho229@192.168.0.102`（纯 CPU，`--threads 32`，`--locked --offline`，`RUSTFLAGS="-D warnings"`，耗时 `2m26s`；远端已清理）

---

## 1. 总判定与亮点

- **主线 `Mode::SpikingBinary`：`13/16 PASS`，`3/16 FAIL`**（参照 `Mode::SparseScalar` 亦 `13/16 PASS`）。
- **工程边界（全通过）**：`agency.rs = 522 ≤ 525` 行且 **0 处 `base_hold > 1` / `base_hold <= 1` / `let inertial`**；`isla-core = 3,799 ≤ 3,805` 行；仅 **1 个 `pub struct Agent`**；`graph.rs / zone.rs / events.rs / vision.rs / percept.rs` **0 字节改动**；`0` 警告；单测 **`23/23`**；`VERIFY_OK envs=14 graph_modes=2`；吞吐 `arcade 20,763 ticks/s`、`async_saccade 9,318 ticks/s`。
- **关键突破**：
  - `S39_zero_crosstalk` **`12/12`**：`max_leak = 0.000000` vs 随机哈希 `0.123`（**`34.1%`** 未训练键泄漏）；`na = 12` `true = 1.0000, null_max = 0.0000` vs `rh 0.190`。
  - `S39_agent_arcade` **历史新高**：`wall-bottom = 0.6006`（vs `rh_wb = 0.5591`，`+4.2 pp`；参照 `SparseScalar = 0.6516` vs `rh = 0.5650`，`+8.7 pp`！）、`bricks-bottom = 0.5448`（已追平/超过 Stage 3.4 手写 `Track::controllability()` `0.6063 / 0.4914`）。
  - `S39_body_transfer` **`12/12` 满分**；`S39_agent_no_body` **`12/12` 全 `0.0000`（累计 `120/120` 零误认）**。
- **3 项 FAIL（如实保留）**：`S39_agent_cross`（`1/12, true=0.8442`，同种子 `rh=1/12`）、`S39_active_verify_remap`（`info=0.732`）、`S39_drift_verify_cost`（`ro=11/12`，`s=5141` 测试脚本 `x==2` 末拍 `prev_action` 错位）。

---

## 2. 事后单因素消融（已查看种子 `5140..=5151`，不冒充未见确认）

| 消融臂（远端临时目录，已清理） | 主线通过 | `cross`（`true / 2hands`） | `offscreen` | `async sf` | `remap` | `arcade wb`（`sf`） |
|---|---:|---|---:|---:|---|---:|
| `base`（完整 v1） | `13/16` | `1/12`（`0.844 / 0.756`） | `11/12` | `0.925` | FAIL (`0.732`) | **`0.6006`** (`0.804`) |
| **`no_minconf`（`MIN_CONF=0`）** | **`15/16`** | **`12/12`（`0.969 / 0.853`）** | **`12/12` (`1.000`)** | **`0.991`** | **PASS (`0.958, hb=12/12`)** | `0.4817` (`0.683`) |
| `no_attn`（去掉精度注意） | `12/16` | `0/12`（`0.797 / 0.676`） | `11/12` | `0.930` | FAIL | `0.5421` (`0.738`) |
| `old_ray`（去掉 `ray_open`） | `13/16` | `1/12`（`0.784 / 0.755`） | `11/12` | `0.937` | FAIL | `0.5785` (`0.811`) |

- **结论**：`disjoint`、`attn_damp` 与 `ray_open` 三者**全部正向**；离散回退由 `MIN_CONF = 0.35` 单一引起（证实部分 H2：单次干扰物弹跳令 `top1 - top2` 跌破 `0.35`）。而 `ArcadeWorld` 依赖 `MIN_CONF = 0.35` 是因为 `self_local` 从未在静止时学习 `STAY (dir=4)` 的真实后果。
