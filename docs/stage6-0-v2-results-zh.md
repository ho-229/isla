# Stage 6.0 实验结果（v2，已封板 — 主线 `6/6 PASS`）

- 日期：2026-12-09
- 预注册方案：[stage6-0-v2-prereg-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage6-0-v2-prereg-zh.md)（冻结 commit `ae9da71`；历史 `v1` 证据 [stage6-0-results-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage6-0-results-zh.md) / tag `stage6-0-v1` `d909817` 完整保留、不改判）
- 确认种子：**`6540..=6551`**（12 颗全新未见种子；`2140..=6451` 均未复用；50 种子空世界预检仅用独立设计种子 `9100..=9149`）
- 原始证据：[stage6-0-v2-results.json](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage6-0-v2-results.json)
  - SHA-256：`2b0a0dfc058fa9772b1f39321dbd9a9c7050f779a16ad875e32d6094a7abac07`
- 改动极简度：**`isla-core` 仅 1 行**（[zone.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/zone.rs#L761) 去掉 `StreamGoalZone` 多余的 `0.25 *`，直接使用截断平方效用误差对齐 `AuthorityGate::observe` 原始 `m = adv.abs()`；行数仍为 **`4,721 ≤ 4,765`**）+ [stage60.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-bench/src/stage60.rs) 切种子与 `passive_relay` 探索 `1,800 → 3,600` 拍；**全部 6 项验收门阈值一字未改**。
- 远端执行：`ho229@192.168.0.102`（`RUSTFLAGS="-D warnings"`，`--threads 32`，耗时 `18.24s`；远端已清理 `REMOTE_CLEAN`）

---

## 1. 工程验证

- **单测**：`27/27 PASS`（`isla-core` `23/23` + `isla-bench` `4/4`，`0` 警告）。
- **环境检查点校验**：`VERIFY_OK envs=14 graph_modes=2`。
- **单树约束**：全仓仅 **1 个 `pub struct Agent`**（[lib.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/lib.rs#L153)）。

---

## 2. 冻结验收门结果

### 主线：`Mode::SpikingBinary` — **`6/6 PASS`**

| 门 ID | 判定 | 关键指标（`6540..=6551`） |
|---|---|---|
| `S60_multistep_latch_and_reval` | **PASS** | **`12/12`** \| 阶段 1 `d3=0.312 [0.303..0.323] vs d1=0.112`（理论上限 `0.333`） \| 反转 `rev_net=0.458 [0.437..0.473]`（理论上限 `0.500`，避开 `-1` `cA=2.7`、收获 `+1` `cB=139.9`） \| `g2_ret=12/12`、`tog_occ=0.0000`、`wg_mx=0.0000` |
| `S60_transient_pulse_and_relay` | **PASS** | **`11/12`** \| 3 步瞬时脉冲 **`pulse: d3=0.290 vs d1=0.049`**（`5.9×`；`12/12` 达标） \| 被动中继 **`passive_relay: d3=0.440 vs d1=0.184`**（自主发现 `2/4` 拍 `a3,a3,a1,a1` 流水线；唯一失手 `s=6548` 为 `0.317 vs 0.200`） |
| `S60_cut_reroute_and_effort` | **PASS** | **`cut=12/12`**（`pre_c1=0.462 → g1=0.007 [max 0.068] → post_c3=0.463 [0.450..0.475]`） \| **`eff=11/12`**（`cheap=0.970`、`net=0.444 vs 0.339 [+0.105]`、双断停损 `dbl_eff=0.0083`；唯一失手 `s=6547` 已停损 `eff=0.0034, cheap=0.946`，仅 `dbl_g1=0.49` 刚跌破规划门 `0.50` 停按而未低于 `0.30`） |
| `S60_null_and_random_utility` | **PASS** | **`zero=12/12`**（`g_mx=0.0000, s_mx=0.0000, prop=0`） \| **`rand+=12/12`**（`0.0000`） \| **`rand+-=12/12`**（`0.0000`） |
| `S60_ro_ckpt_and_s53_compat` | **PASS** | **`ro_ckpt=12/12`**（9 区 + 6 动作学习器全开逐字节一致） \| **`s53_compat=12/12`**（`c1=1.00 c2=1.00 c4_2h=0.80 [0.677..0.912] der=0.0000 tog=0.0000 wrong=0.0000`） |
| `S60_core_regression` | **PASS** | **`no_body=12/12 (0.0000)`**（**连续 24 批 `288/288`**）、`cross=11/12 (0.9607; s=6549 tsf=0.967 end_auth=0.0)`、**`arcade_wb 0.5366 vs 0.5366 (max_abs_diff=0.000000)`** |

### 参照（仅作对照，不替代主线）：`Mode::SparseScalar` — **`5/6 PASS`**

- 全部 **5 项 Stage 6.0 新门均 `PASS`**（`latch 12/12`、`pulse/relay 11/12`、`cut 12/12 + eff 11/12`、`null 12/12×3`、`ro_ckpt 12/12 + s53_compat 12/12`，数值与主线一致）。
- **`S60_core_regression` 如实 `FAIL`**：`no_body=12/12 (0.0000)`、`cross=12/12 (0.9786)`、未改动的 `arcade_wb` 为 **`0.4466 vs 0.4466`**（差 `0.0034` 低于 `0.45`，但 `tool=true vs false` 仍严格 **`max_abs_diff = 0.000000`**）。

### 下一代诊断墙探针（`ExpectedWall`）

- **`S60_horizon_5step_wall_probe`**：`d3_rate=0.065 (zero_state_none=9/12) vs d5_rate=0.060`（受限于 `3,200` 拍随机探索下 5 步链末端稀疏与 `depth=3` 视野上限）。
- **`S60_3way_precond_wall_probe`**：`and3_brier_min=0.0286, xor3_max_auth=0.0000`（同时双钥匙 `state × state × action` 3 阶前置条件超出成对 `CrossChannelConjZone`，对接 Stage 6.2 残差按需招募）。

### 单核吞吐（`stream_plan_8ch_d3`，`16,384` 拍）

- **`Mode::SpikingBinary`：`14,664 ticks/s`（`68.20 us/tick`）** — 比连续率参照快 **`1.43×`**！
- `Mode::SparseScalar`：`10,249 ticks/s`（`97.57 us/tick`）。

---

## 3. 诚实边界声明

- `StreamGoalZone` 与 `plan_stream_action` 是显式稀疏脉冲因果图上的工程效用归因与有限深度前瞻规划模块（不宣称生物海马-前额叶等价或神经 replay）；当前仅检验功能性自我监测、因果归属与目标导向选择，主观体验仍作开放问题；内生节律无网络自发周期，仍报告 `UnavailableNoLocalCycle`。
- Stage 6.0 规划当前覆盖匿名二进制流与 `depth 1..=5` 成对因果边；2D 内部表征自桥接与相关性门控 WM 将在 Stage 6.1 处理，高阶 3 阶前置条件在 Stage 6.2 处理。
