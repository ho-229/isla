# Stage 6.1 实验结果（v1，已封板）

- 日期：2026-12-09
- 预注册方案：[stage6-1-prereg-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage6-1-prereg-zh.md)（冻结 commit `81c3080`）
- 确认种子：**`6640..=6651`**（12 颗全新未见种子；`2140..=6551` 均未复用）
- 原始证据：[stage6-1-results.json](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage6-1-results.json)
  - SHA-256：`1fc2f6b9294f9757811afc0f1bfcbc1b30a3eed34195a09a2b8386cc17ef53e4`
- 回退基线：`stage6-0-v2`（commit `cd7b1e3`）
- 远端执行：`ho229@192.168.0.102`（`RUSTFLAGS="-D warnings"`，`--threads 32`，耗时 `21.68s`；远端已清理 `REMOTE_CLEAN`）

---

## 1. 代码边界与工程验证

- **单测**：`27/27 PASS`（`isla-core` `23/23` + `isla-bench` `4/4`，`0` 警告）。
- **环境检查点校验**：`VERIFY_OK envs=14 graph_modes=2`。
- **单树约束**：全仓仅 **1 个 `pub struct Agent`**（[lib.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/lib.rs#L157)）。
- **行数上限检查（仅改 2 个核心文件，共 `+55` 行，全部达标）**：
  - [vision.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/vision.rs)：`591 → 617`（上限 `≤ 628`）
  - [lib.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/lib.rs)：`735 → 764`（上限 `≤ 778`）
  - `isla-core` 总计：**`4,776`**（上限 `≤ 4,798`）；`graph / events / percept / agency / stream / zone` 与 `stage36..stage60.rs` **零字节改动**。

---

## 2. 冻结验收门结果（双模式均 `3/5 PASS`；失败门如实保留 `FAIL`）

### 主线：`Mode::SpikingBinary`（`3/5 PASS`）

| 门 ID | 判定 | 关键指标（`6640..=6651`） |
|---|---|---|
| `S61_relevance_gated_wm_4choice` | **PASS** | **`12/12` (`rc=12/12`)** \| `160t` 4 选一 **`1.000 vs pas=0.250 [+0.750]`**（彻底收口 Stage 5.3 差值） \| `T4` 3 次干扰 **`1.000 vs ungated=0.250 [+0.750]`**（每颗种子均精确拒写 `≥ 48` 次） \| 真切换 `sw=1.000` \| **Kamin 阻断 `0.965 [min 0.917]`**（`rel(T4)_mx=0.0011`, `promos=0/12`） \| **反作弊 1-shot 晋升**（每颗种子精确 `promo_cnt=1`, `rel_min=0.907`）：**`t4=1.000` 且 `r0=1.000`（零遗忘）** |
| `S61_2d_bridge_xor_utility_plan` | **FAIL** | **主臂 `12/12` 满分**（`body=1.00, c0=[5,1,1]:1.00, c1=[6,1,1]:1.00, g0=1.00, wg_mx=0.0000, n_mx=0.0000`, 纯 `query_plan_stream` 零 `ch0` 闭环 **`ctrl=0.951 [0.937..0.968] vs 0.513`** [`L=129/R=155`]）；**仅因无桥消融 `abl=6/12 (mx=1.000)`**（见 §3） |
| `S61_2d_proximity_2step_lock` | **FAIL** | `8/12`（**`abl=12/12 mx=0.0000`**） \| **`body=1.00, g_unlock=1.00 (12/12), g_chest=0.98 [0.88..1.00] (12/12), goal=1.00 (12/12), r_mx=0.0000`** \| `plan(unl=2: 12/12, far=None: 12/12, adj=0: 8/12)`（`6641/6645/6648/6651` 返回 `None`，待 §3 核实） |
| `S61_ro_ckpt_and_null_bridge` | **PASS** | **`ro_ckpt=12/12`** \| **`null=12/12`**（`body_mx=0.0000, ext_mx=0.0000, goal_mx=0.0000`） |
| `S61_core_regression` | **PASS** | **`no_body=12/12 (0.0000)`**（**连续 25 批 `300/300`**）、**`cross=12/12 (0.9557)`**、**`arcade_wb 0.4828 vs 0.4828 (max_abs_diff=0.000000)`** |

### 参照（仅作对照，不替代主线）：`Mode::SparseScalar`（`3/5 PASS`）

- 与主线逐门一致：`wm_4choice PASS 12/12 (1.000/1.000/1.000)`、`ro_null PASS 12/12`、`core_reg PASS`（`no_body=12/12, cross=12/12 [0.9664], arcade_wb 0.4701 vs 0.4701 [max_abs_diff=0.000000]`）；`bxor FAIL`（主臂 `12/12`, `ctrl=0.951`, `abl=6/12`）；`prox FAIL`（`8/12`, `abl=12/12`, `unl=1.00, ch=0.99, goal=1.00`）。

### 下一代诊断墙探针（`ExpectedWall`）

- **`S61_familiar_distractor_wm_wall_probe`**：双模式均 **`keep_r0=0.000, follow_r1=1.000`**（符合预期：熟悉且有效用经验的 `R1` 被当作合法中局任务切换接纳）。
- **`S61_fine_coord_bridge_wall_probe`**：双模式均 **`max_auth=1.0000`（意外发现！）**——在 2D 网格上 `x_t mod 2 = x_{t-1} mod 2 ^ (dx mod 2)`，因此 `XOR(ax%2, a_bit)` 在代数上等价于**纯单通道 toggle**，`ChannelAgency` 无需 2D 坐标桥接就自行学到了网格奇偶守恒律！

### 单核吞吐（`bridge_2d_4ext_4int`，`16,384` 拍）

- `Mode::SpikingBinary`：**`7,941 ticks/s`（`125.93 us/tick`）**
- `Mode::SparseScalar`：**`8,208 ticks/s`（`121.83 us/tick`）**

---

## 3. 初步事后观察

1. **`bxor` 无桥消融 `abl=6/12`**：2D 随机游走有约 `93%` 半区自相关，当末段约 `80` 拍停留在同一半区时 `ch0` 暂时退化为纯单滞后 `a_bit` 或 `NOT(a_bit)`，`abl.stream()` 因而合法给出瞬时高权威（但跨左右半区闭环控制只能拿到约 `0.50` 盲猜分，而 `abl` 未检验 `abl_ctrl_rate`）。
2. **`prox` `adj=0: 8/12`**：全部 12 颗种子 `g_unlock = 1.000`、`g_chest >= 0.88`、`goal = 1.000` 均已满分成熟，仅 `6641/6645/6648/6651` 在 `probe_at([(1,3),(2,3),(3,3)], 0)` 返回 `None`；待跑只读诊断核实是 2 步 re-anchor 未满还是 `best_plan_edge` 20 拍短窗 `brier_ema` 选边问题。
