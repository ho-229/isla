# Stage 5.3 实验结果（v1，已封板）

- 日期：2026-12-08
- 预注册方案：[stage5-3-prereg-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage5-3-prereg-zh.md)（首版冻结 commit `038a260`，实现前修订 `657b3c1`：将 `ch6` 纯中继源由 `ch0(t-1)` 改为独立 iid `ch9(t-1)` 以消除 `ch6(t-1) ≡ ch0(t-2)` 与 `ch2` 真三元组 `(0,2,1)` 的逐拍恒等别名，并显式列出 `ch10` 3 阶探针）
- 确认种子：**`6340..=6351`**（12 颗全新未见种子；`2140..=6251` 均未复用）
- 原始证据：[stage5-3-results.json](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage5-3-results.json)
  - SHA-256：`622a1f8d90a93926598da50272f68917a9f796a3141930fbbf934a474d49bc12`
- 回退基线：`stage5-2-v2`（commit `844fecc`）
- 远端执行：`ho229@192.168.0.102`（`RUSTFLAGS="-D warnings"`，`--threads 32`，耗时 `23.99s`；远端临时目录已清理 `REMOTE_CLEAN`）

---

## 1. 代码边界与工程验证

- **单测**：`27/27 PASS`（`isla-core` `23/23` + `isla-bench` `4/4`，`0` 警告；含 `ContextMemoryZone::with_event_gate` 180 拍保持/覆写/清零与 `CrossChannelConjZone` 无动作零更新/只读 `query_cross`/检查点逐字节一致双模式不变量）。
- **环境检查点校验**：`VERIFY_OK envs=14 graph_modes=2`（4 街机场地 × 2 极性 + 2 网格布局 × 3 动作映射 + `SparseGraph`）。
- **单树约束**：全仓仅 **1 个 `pub struct Agent`**（[lib.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/lib.rs#L149)）。
- **行数上限检查（全部达标）**：
  - [zone.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/zone.rs)：`715 → 812`（上限 `≤ 815`）
  - [vision.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/vision.rs)：`591 → 591`（上限 `≤ 596`）
  - [lib.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/lib.rs)：`716 → 721`（上限 `≤ 745`）
  - `isla-core` 总计：**`4,589`**（上限 `≤ 4,615`）
  - **零字节改动**：`graph.rs (897)`、`events.rs (223)`、`percept.rs (476)`、`agency.rs (531)`、`stream.rs (338)` 与全部历史 bench `stage36..stage52.rs`。
- *实现注记*：`CrossChannelConjZone` 中 `base_p` 采用与 Brier EMA 匹配的 `0.96 / 0.04` 慢基率平滑（期望 Brier `0.2551 < 0.2632` 错三元组 `CoincMap` 期望 Brier），消除快基率 `0.15` 自身方差高于 `CoincMap(lr=0.10)` 导致的假阳性漂移。

---

## 2. 冻结验收门结果（双模式均 `4/5 PASS`；失败门按纪律如实保留 `FAIL`）

### 主线：`Mode::SpikingBinary`（`4/5 PASS`）

| 门 ID | 判定 | 关键指标（`6340..=6351`） |
|---|---|---|
| `S53_event_gated_long_wm` | **FAIL**（见 §3） | `12/12` (`rc=12/12`) \| `65t: eg=1.000 vs pas=0.500` (`pas_act=0/12`) \| `160t: eg=1.000 (age=160) vs pas=0.500` (`pas_act=0/12`, `delta=+0.500 < +0.600`) \| `sw40+40=1.000` |
| `S53_cross_channel_state_action` | **PASS** | `12/12` (`null=12/12, abl=12/12`) \| `body=1.00 c1=1.00 c2=1.00 c3=1.00 c4_2h=0.77 [0.652..0.918]` \| `wrong_mx=0.0000`（`3,792` 错三元组全 `0`） \| `occ(d/r/a)=0.0000/0.0000/0.0000` \| `st7=1.00 dist_mx=0.0000` \| `ctrl=0.949 [0.931..0.972] vs 0.483` \| `cut=0.00 (12/12, pre_min=1.000, post_max=0.0000)` |
| `S53_2d_coupled_cross_modal` | **PASS** | `12/12` \| `body=1.00 ch1=1.00 (0,1,1) noise_mx=0.0000 xings=78.7 [43..110]` \| `ctrl=0.948 [0.932..0.963] vs 0.501` (`L=160 [56..263] / R=136 [33..240]`) |
| `S53_ro_ckpt_all_zones` | **PASS** | `12/12`（全部 8 区 + 5 个动作学习器同步开启；无动作零更新、非法输入与只读查询零变异、跨缺测/`reconnect_multimodal` 逐字节一致） |
| `S53_core_regression` | **PASS** | `no_body=12/12 (mx=0.0000)`（**连续 22 批 `264/264`**）、`cross=12/12 (0.9524)`、`arcade_wb tool=true:0.5360 vs tool=false:0.5360 (max_abs_diff=0.000000)` |

### 参照（仅作对照，不替代主线）：`Mode::SparseScalar`（`4/5 PASS`）

| 门 ID | 判定 | 关键指标（`6340..=6351`） |
|---|---|---|
| `S53_event_gated_long_wm` | **FAIL**（见 §3） | `12/12` (`rc=12/12`) \| `65t: eg=1.000 vs pas=0.500` \| `160t: eg=1.000 (age=160) vs pas=0.500` (`delta=+0.500`) \| `sw40+40=1.000` |
| `S53_cross_channel_state_action` | **PASS** | `12/12` (`null=12/12, abl=12/12`) \| `body=1.00 c1=1.00 c2=1.00 c3=1.00 c4_2h=0.77 [0.654..0.917]` \| `wrong_mx=0.0000` \| `occ(d/r/a)=0.0000/0.0000/0.0000` \| `st7=1.00 dist_mx=0.0000` \| `ctrl=0.949 vs 0.483` \| `cut=0.00 (12/12)` |
| `S53_2d_coupled_cross_modal` | **PASS** | `12/12` \| `body=1.00 ch1=1.00 noise_mx=0.0000 xings=78.7` \| `ctrl=0.948 vs 0.501` (`L=160 / R=136`) |
| `S53_ro_ckpt_all_zones` | **PASS** | `12/12` |
| `S53_core_regression` | **PASS** | `no_body=12/12 (0.0000)`、`cross=11/12 (0.9601; s=6349 end_local_auth=0.690)`、`arcade_wb tool=true:0.4503 vs tool=false:0.4503 (max_abs_diff=0.000000)` |

### 下一代显式诊断墙探针（`ExpectedWall`）

- **`S53_distractor_wm_wall_probe`**：双模式均 **`acc = 0.500`、`wm_overwritten = 12/12`**（`80` 拍空白中 `t=32` 仅闪 `1` 拍未见过的新奇地标 `T4`，自底向上覆写型事件门控 WM 被直接覆盖，1-shot 准确率从 `1.000` 跌回二选一盲猜 `0.500`）。
- **`S53_3way_ssa_wall_probe`**：双模式均 **`max_auth = 0.0000`**（3 阶 `XOR(ext0(t-1), ext1(t-1), a_bit(t-1))` 严格超出成对 `CrossChannelConjZone` 表达范围，且零假阳性）。

### 单核吞吐（16×10 2D + 8 路流 + 全部 8 区同步开启，`16,384` 拍）

- `Mode::SpikingBinary` (`agent_cross_8ch`)：**`5,508 ticks/s`（`181.56 us/tick`）**
- `Mode::SparseScalar` (`agent_cross_8ch`)：**`5,326 ticks/s`（`187.75 us/tick`）**

---

## 3. `S53_event_gated_long_wm` 字面 `FAIL` 的精确数学原因（不改判）

- 机制表现已达理论满分：全部 12 颗种子、双模式合计 `384/384` 次 `65` 拍试次、`384/384` 次 `160` 拍试次、`384/384` 次 `40+40` 中局换线索试次均 **`1.000`**，跨 `reconnect()` 隔离 **`12/12`**；同种子被动衰减消融 `pas_65_active = 0/12`、`pas_160_active = 0/12`（工作记忆彻底清零）。
- 触发 `FAIL` 的唯一子句是预注册中的 `mean(eg_160) >= mean(passive_160) + 0.60`：
  - [stage50.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-bench/src/stage50.rs#L335-L337) 旧探针中 `+1` 物体恒在左侧 `x=3`，导致盲猜恒向右走的被动基线得 `0.000`；
  - [stage53.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-bench/src/stage53.rs#L101) 按左右严格配平 `(tr / 4) % 2` 后，二选一（`H` vs `V`）盲猜基线的精确期望为 **`0.500`**（每颗种子均精确 `0.500`），因此即使满分 `1.000`，差值 **`1.000 - 0.500 = +0.500`** 在数学上不可能达到 `+0.600`（除非准确率 `≥ 110%`）。
- 按预注册纪律，**不修改已冻结阈值**，`stage5-3-v1` 如实保留 `S53_event_gated_long_wm = FAIL`（`4/5 PASS`）。核心机制无需改动。

---

## 4. 边界与诚实声明

- `ContextMemoryZone::with_event_gate` 是工程上的事件触发覆写双稳态锁存区，不宣称与生物前额叶门控等价；对延迟期内无关干扰地标无选择性过滤（已由 `S53_distractor_wm_wall_probe` 证伪并量化）。
- `CrossChannelConjZone` 覆盖成对跨通道 `state(t-ls) × action(t-la)` 交互，不宣称高阶（≥3 阶）组合或通用世界模型（已由 `S53_3way_ssa_wall_probe` 证伪）；当前仅检验功能性自我监测与因果归属，主观体验仍作开放问题。
