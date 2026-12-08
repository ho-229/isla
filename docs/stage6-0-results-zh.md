# Stage 6.0 实验结果（v1，已封板）

- 日期：2026-12-09
- 预注册方案：[stage6-0-prereg-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage6-0-prereg-zh.md)（冻结 commit `3a8ea20`）
- 确认种子：**`6440..=6451`**（12 颗全新未见种子；`2140..=6351` 均未复用；设计预检仅用独立种子 `9100..=9111`）
- 原始证据：[stage6-0-results.json](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage6-0-results.json)
  - SHA-256：`7ad2ba08c4efe45c93dd1feb00c4fe322ded7cc354f2fa7c3b4fbfe2de049143`
- 回退基线：`stage5-3-v1`（commit `7f0349a`）
- 远端执行：`ho229@192.168.0.102`（`RUSTFLAGS="-D warnings"`，`--threads 32`，耗时 `18.45s`；远端已清理 `REMOTE_CLEAN`）

---

## 1. 代码边界与工程验证

- **单测**：`27/27 PASS`（`isla-core` `23/23` + `isla-bench` `4/4`，`0` 警告；含 `StreamGoalZone` 与 `plan_stream_action` 双模式不变量）。
- **环境检查点校验**：`VERIFY_OK envs=14 graph_modes=2`。
- **单树约束**：全仓仅 **1 个 `pub struct Agent`**（[lib.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/lib.rs#L153)）。
- **行数上限检查（全部达标）**：
  - [stream.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/stream.rs)：`338 → 344`（上限 `≤ 348`）
  - [zone.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/zone.rs)：`812 → 924`（上限 `≤ 945`）
  - [lib.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/lib.rs)：`721 → 735`（上限 `≤ 765`）
  - `isla-core` 总计：**`4,721`**（上限 `≤ 4,765`）；`graph / events / percept / agency / vision` 与 `stage36..stage53.rs` **零字节改动**。

---

## 2. 冻结验收门结果（双模式均 `3/6 PASS`；失败门如实保留 `FAIL`）

### 主线：`Mode::SpikingBinary`（`3/6 PASS`）

| 门 ID | 判定 | 关键指标（`6440..=6451`） |
|---|---|---|
| `S60_multistep_latch_and_reval` | **FAIL** | `5/12` \| 阶段 1 `12/12` (`d3=0.311 [0.297..0.320] vs d1=0.110`, `tog_occ=0.0000`, `wg_mx=0.0000`) \| 反转 `g2_ret=12/12`, `wu2=[-0.85..-0.77]`, `wu4=[0.94..1.05]`, `rev_net=0.322 (cA=9.8, cB=106.4)`（7 颗未过均因 `goal4_post=0.33..0.68` 未跨阈值；`g4>=0.50` 的 8 颗 `rev_net=0.453..0.477`） |
| `S60_transient_pulse_and_relay` | **FAIL** | `2/12` \| `pulse: d3=0.136 vs d1=0.038`（5 颗 `0.290..0.313`，7 颗未跨 `goal(2)>=0.50` 为 `0.007..0.033`） \| `passive_relay: d3=0.317 [0.307..0.327] vs d1=0.186`（`6443/6447` `d1=0.290/0.267` 拉小差值） |
| `S60_cut_reroute_and_effort` | **FAIL** | `cut=0/12` (`pre_c1=0.470 -> post_c3=0.122`, `g1=0.029`, `ret=12/12`) \| **`eff=12/12`** (`cheap=0.969 [0.938..0.989]`, `net=0.447 vs 0.368 [+0.080]`, 双断停损 `dbl_eff=0.0078`) |
| `S60_null_and_random_utility` | **PASS** | **`zero=12/12`** (`g_mx=0.0000, s_mx=0.0000, prop=0`) \| **`rand+=12/12`** (`0.0000`) \| **`rand+-=12/12`** (`0.0000`) |
| `S60_ro_ckpt_and_s53_compat` | **PASS** | **`ro_ckpt=12/12`**（9 区 + 6 动作学习器全开逐字节一致） \| **`s53_compat=12/12`** (`c1=1.00 c2=1.00 c4_2h=0.77 der=0.0000 tog=0.0000 wrong=0.0000`) |
| `S60_core_regression` | **PASS** | **`no_body=12/12 (0.0000)`**（**连续 23 批 `276/276`**）、**`cross=12/12 (0.9714)`**、**`arcade_wb 0.5421 vs 0.5421 (max_abs_diff=0.000000)`** |

### 参照（仅作对照，不替代主线）：`Mode::SparseScalar`（`3/6 PASS`）

| 门 ID | 判定 | 关键指标（`6440..=6451`） |
|---|---|---|
| `S60_multistep_latch_and_reval` | **FAIL** | `5/12` \| `d3=0.311 vs d1=0.110` \| `rev_net=0.322 (cA=9.8, cB=106.4)` \| `g2_ret=12/12 tog_occ=0.0000 wg_mx=0.0000` |
| `S60_transient_pulse_and_relay` | **FAIL** | `2/12` \| `pulse: d3=0.136 vs d1=0.038` \| `passive_relay: d3=0.317 vs d1=0.186` |
| `S60_cut_reroute_and_effort` | **FAIL** | `cut=0/12` (`pre_c1=0.470 -> post_c3=0.122`, `g1=0.029`) \| `eff=11/12`（`s=6443 dbl_g3=0.314`；`cheap=0.969, net=0.447 vs 0.368, dbl_eff=0.0078`） |
| `S60_null_and_random_utility` | **PASS** | `12/12 + 12/12 + 12/12`（全 `0.0000`） |
| `S60_ro_ckpt_and_s53_compat` | **PASS** | `ro_ckpt=12/12` \| `s53_compat=12/12` (`wrong=0.0000, der=0.0000, tog=0.0000`) |
| `S60_core_regression` | **PASS** | `no_body=12/12 (0.0000)`、`cross=12/12 (0.9672)`、`arcade_wb 0.5443 vs 0.5443 (max_abs_diff=0.000000)` |

### 下一代诊断墙探针（`ExpectedWall`）

- `S60_horizon_5step_wall_probe`：`d3_rate=0.058 (zero_state_none=8/12) vs d5_rate=0.062`（`3,200` 拍随机游走下 5 步锁存链末端命中仍稀疏，同时 `depth=3` 从零状态无法直达 5 步目标）。
- `S60_3way_precond_wall_probe`：`and3_brier_min=0.0285, xor3_max_auth=0.0000`（`XOR3` 严格不可见；`AND3` 因 `P(c2)=1/16` 全局 Brier 看似低但条件预测无法区分双钥匙）。

### 单核吞吐（`stream_plan_8ch_d3`，`16,384` 拍）

- **`Mode::SpikingBinary`：`16,467 ticks/s`（`60.73 us/tick`）** — 比连续率参照快 **`1.58×`**！
- `Mode::SparseScalar`：`10,447 ticks/s`（`95.72 us/tick`）。

---

## 3. 初步事后观察（供拟定唯一一轮 `stage6-0-v2` 因果诊断核实）

1. **`StreamGoalZone` Brier 尺度减半**：[zone.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/zone.rs) 用了 `0.25 * (p - u)^2`，仅为 `2.0 * ((p+1)/2 - (u+1)/2)^2 = 0.50 * (p - u)^2` 的一半，导致：
   - 反转后 `ch4` 权重已学到 `0.94..1.05` (`12/12`)，但 `goal4_post` 仅 `0.33..0.68`（`7/12` 未过 `0.70`）；
   - 瞬时 3 步脉冲链（`P=1/64`）`7/12` 未跨过 `goal(2) >= 0.50`（跨过的 5 颗全部 `0.290..0.313`！）；
   - 备路 `ch3 (+0.6)` 的优势被压到 `0.25 * 0.36 = 0.09` 紧贴死区（待实测核对 `cut=0/12` 是 `goal(3)` 还是 `s_need` / `st.gate(1,1)` 导致）。
2. **`passive_relay` 的 `d1` 偏高**（`0.186`，`6443/6447` 达 `0.290/0.267`）：因 `ch2 = ch1(t-1) & (a==1)` 时 `D=1` 在 `ch1=1` 拍直接按 `a1`，若随机探索恰按 `a3` 两拍后即可得分，需核对 `r_d3 = 0.317` 为何未达 `~0.44`（`a3, a1` 流水线理论值）。
