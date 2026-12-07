# Stage 1 v3 评测结果报告（全新未见种子 `2540..=2551`）

- 日期：2026-12-07
- 对应冻结预注册：[stage1-v3-graph-prereg-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage1-v3-graph-prereg-zh.md)（commit `837bf86`，SHA-256 `e7383c0b4ab32d36f3b334c40b1a4435f4eb84d9c0c885dbfc05831189415132`）
- 原始证据 JSON：[stage1-v3-results.json](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage1-v3-results.json)（751 KB，SHA-256 `e244e6323120b3fe53291c7bb4aad1de61ce8d5768265a0c3292a08d95616ea3`）
- 运行环境：`ho229@192.168.0.102`（`--locked --offline -j 32`，测试 `--test-threads=1`；`stage1 --threads 32` 总耗时 **54.76s**；远端 `/tmp/isla-s1v3*` 已清理）
- 已查看种子：`2540..=2551`（连同 v1 `2340..=2351`、v2 `2440..=2451` 均已查看；后续确认实验须用 `2640+`）
- **总判定：5/9 冻结门 PASS（+ 工程/代码量硬门全 PASS），4 门保留 FAIL。核心突破：1-bit 稀疏脉冲 `SpikingBinary` 首次攻克连续流无 episode 标志的延迟 XOR（`G2_t4 11/12, 0.9141`），并以 `+36.9 pp` 碾压同构连续标量参照 `SparseScalar`（`0/12, 0.5449`）；`G3_depth2` 12/12 满分 `1.0000`；`G3_depth3` 96/96 条 3 步完整路径 100% 精确；原 `G4` 3 项再次 36/36 满分。**

---

## 1. 事前冻结验收门（主线 vs 参照分列）

| 门 ID | 冻结门槛 | `SpikingBinary`（主线） | `SparseScalar`（参照） |
|---|---|---|---|
| `G1_full` | ≥10/12 `acc≥0.90 & brier<0.10` 且 `>fh` | **FAIL** `0/12`（`full=0.7783`, `fh=0.6295`, `fixed_beta=0.8072`, `brier=0.1409`, `swaps=0.24`, `sg_y=0.99`, `sg_n=0.00`） | **FAIL** `0/12`（`full=0.7157`, `fh=0.6144`, `fb=0.7397`） |
| `G2_t4_2048` | ≥10/12 `@2048≥0.85` | **PASS `11/12`**（**`@2048=0.9141`**, `@512=0.5658`, `sft=0.5078`, **`+40.6 pp`**, 峰 `1.000`） | **FAIL** `0/12`（`@2048=0.5449`, `@512=0.4896`, `+4.4 pp`） |
| `G2_t16_2048` | ≥10/12 `≥0.85` 且 `diff≥+0.25` | **FAIL** `2/12`（`@2048=0.7109`, `@512=0.5410`, `sft=0.4766`, **`+23.4 pp`**, 峰 `0.969`） | **FAIL** `0/12`（`@2048=0.5007`, `sft=0.4863`） |
| `G2_t32_report` | 报告项（预期 ≥0.75） | **FAIL** `1/12`（`@2048=0.6191`, `@512=0.5495`, `sft=0.4961`, **`+12.3 pp`**, 峰 `0.852`） | **FAIL** `0/12`（`@2048=0.5117`, `sft=0.5085`） |
| `G3_depth2` | ≥11/12 `init&rev≥0.90` & 三点逐字节不变 | **PASS `12/12`**（**`init=1.0000, rev=1.0000`**, `path=1.0000`, `3pt_exact=12/12`, `soft=0.8854`） | **PASS `11/12`**（`init=0.9792, rev=0.9792`, `path=1.0000`, `3pt_exact=12/12`） |
| `G3_depth3` | ≥10/12 `init&rev≥0.85` & 三点逐字节不变 | **FAIL** `8/12`（`init=0.8828, rev=0.8750`, **`path=1.0000`**, `3pt_exact=12/12`, `|V_mid|=0.253`, `soft=0.849/0.841`） | **FAIL** `6/12`（`init=0.8438, rev=0.8385`, `path=1.0000`, `3pt_exact=12/12`） |
| `G4_continuous` | ≥10/12 分化+恢复+后半≥0.80+零写入+跳变≤1 | **PASS `12/12`**（`slots=2..2`, `b_ct=0.937`, **`a2_2h=1.000`**, `conf=1.000`, `jumps=0`, `zw=12/12`, `retAuto=retSlot=0.924`） | **PASS `12/12`**（`b_ct=0.936`, `a2_2h=1.000`, `jumps=0`, `ret=0.935`） |
| `G4_reconnect_128` | ≥10/12 分化+恢复+后半≥0.55+`conf≥0.98`+零写入+跳变≤1（满 128 分母） | **PASS `12/12`**（`diff=12/12` vs **`wipe=0/12`**, `b_ct=0.597`, **`a2_2h=0.6250`** = 精确 `80/128`, `conf=1.000`, `jumps=0`, `zw=12/12`, `ret=0.974`） | **PASS `12/12`**（`diff=12/12` vs `wipe=0/12`, `a2_2h=0.6250`, `ret=0.993`） |
| `G4_sham_deplete` | ≤1/12 误裂 | **PASS `0/12`**（`slots=1..1`, `ret=1.000`） | **PASS `0/12`**（`slots=1..1`, `ret=1.000`） |
| `G4_xor_switch` *(新增)* | ≥10/12 非线性 XOR 切换（纯 `skip` 固定 50%） | **FAIL** `0/12`（`diff=0/12`, `retAuto=retSlot=0.490`, `single_slot=0.490`, `zw=12/12`） | **FAIL** `1/12`（`diff=1/12`, `ret=0.486`） |

### 工程硬门与单核吞吐（全部 PASS）

- **代码规模**：`crates/isla-core/src/graph.rs` **`863` 行**（含 5 组单测，**PASS `< 900` 硬门**，较 v1 1,606 行缩减 **`-46.3%`**）；整个 `isla-core` 仅 **`1,718` 行**；`stage1.rs` `789` 行。
- 编译警告：**0**；单测：**13/13 通过**（`isla-core` 9/9 `0.03s`，`isla-bench` 4/4 `0.00s`）；`verify`：**`VERIFY_OK envs=14 graph_modes=2`**。
- **单核 release 吞吐（含完整整拍 `edge_visits`）**：
  - `SpikingBinary`：`g1_d9_online` **67,948 ticks/s** (`14.72 µs/tick`, `edge_visits=4620.4`)；`g4_d8_context` **85,581 ticks/s** (`11.68 µs/tick`, `edge_visits=6218.1`)。
  - `SparseScalar`：`g1_d9_online` **80,828 ticks/s** (`12.37 µs/tick`, `edge_visits=5018.1`)；`g4_d8_context` **89,756 ticks/s** (`11.14 µs/tick`, `edge_visits=6286.8`)。

---

## 2. 关键因果发现（含 1-bit 脉冲优于连续率的内在机制）

1. **离散 1-bit 脉冲阈值在连续流上的真实数学优势（G2 `+36.9 pp`）**：
   - `SpikingBinary` 在 G2 非探针拍上平均仅换 **`0.03..0.27` 对**（微弱残差 `δ = -0.004` 跨不过离散 `k-WTA` 边界 → 自动零写入、不触发 `w_in *= 0.997`）；
   - 同构连续参照 `SparseScalar` 因 `sigmoid` 平滑，任何 `δ ≠ 0` 都改变全部 8 个活跃神经元，非探针拍平均改写 **`3.99..4.09` 对**（每拍都衰减 `W^{in}`），导致 `G2` 全部停在 `0.50..0.54`！
2. **G2 稀有事件增益与可预测性门均获强因果验证（`SpikingBinary`, `@2048`）**：
   - `T=4`：`full 0.9141 (11/12)` > `no_rare_gain 0.7546 (+16.0 pp)` > `no_skill_gate 0.6960 (+21.8 pp)` > `uncentered_peak 0.5514` > `single_fast_trace 0.5078 (+40.6 pp)`；
   - `T=16`：`full 0.7109 (峰 0.969)` > `no_rare_gain 0.5664 (+14.5 pp)` > `uncentered_peak 0.5137` > `no_skill_gate 0.4928` > `single_fast_trace 0.4766 (+23.4 pp)`；
   - `T=32`：`full 0.6191 (峰 0.852)` > `uncentered_peak 0.5098` > `no_skill_gate 0.5052` > `single_fast_trace 0.4961` > `no_rare_gain 0.4922 (+12.7 pp)`。
3. **`REC_DECAY = 0.75` 对 G4 记忆保持与槽数收敛的因果贡献**：
   - `continuous`：`full ret=0.924, slots=2..2` vs `no_rec_decay ret=0.682, slots=2..3` (**`+24.2 pp`**) vs `single_slot 0.000`；
   - `reconnect_128`：`full ret=0.974, slots=2..2` vs `no_rec_decay ret=0.739, slots=2..4` (**`+23.5 pp`**) vs `wipe_on_reconnect diff=0/12` vs `single_slot 0.000`。
4. **G3 100% 转移精确与三点字节零泄漏**：
   - 修正 `trace_mean/obs_mean` 仅在 `learn && action_transition_valid` 更新后，`3pt_exact = 12/12` 全部恢复，反转掉分彻底消失（`d3 init=0.8828 vs rev=0.8750`），**全部 96/96 条 3 步完整 2-hot 推演路径 100.00% 精确命中**（`path = 1.0000`）。

---

## 3. 剩余 4 项 FAIL 的精确事后诊断（post-hoc）

1. **`G1` 较 v2 回落（`0.886 → 0.778`, `fixed_beta = 0.807`）**：`s_u = std(u^- - θ)` 实测仅 ~`0.28`，因此 `β_rel * s_u = 1.25 * 0.28 = 0.35` **反而把 `β` 从 v2 的 `0.75` 砍半**，使 `swaps` 从 `0.395` 掉到 `0.24`（同时 `η_h` 从 `0.20` 升至 `0.25` 增大了边界抖动）。
2. **`G2_t16` (`0.711`, 峰 `0.969`) / `G2_t32` (`0.619`, 峰 `0.852`)**：同一 `β` 偏小原因 + 慢迹延迟拉长后 `c0..p1` 仍打开门控（`sg=[0.81, 0.81, 1.0, 0.99]`），在更长延迟段制造累积衰减。
3. **`G3_depth3` (`8/12`, `init=0.883, rev=0.875`)**：转移图本身 **`path = 1.0000`（零错误）**，唯一误差源正是 Codex 预言的 `ValueHead` 中间节点串扰（`|V_mid| = 0.253`；仅 `2541` 一颗种子掉到 `0.344`，其余 11 颗均值 **`0.932`**，5 颗满分 `1.000`）。
4. **`G4_xor_switch` (`0/12`, `single_slot = full = 0.490`)**：`single_slot` 在 B 段后测 A 仍为 `0.490`（而非被反转后的 `0.000`），说明底图在 4 个 99.5% 线性可预测慢耗砖（`sg[4..7] = 1.0`）+ 偏小 `β ≈ 0.35` 下根本没在 A/B 段把 `(x1^x2)^a` 训收敛——这为 Stage 2 真实 2D 静态背景/砖块场景提前暴露了极有价值的问题（对线性 `skip` 已能预测的持久位，不应把 `h^-` 反馈门常开，即需要以 `min(L_base, L_skip)` 而非仅 `L_base` 作为 `h^-` 的竞争零假设）。
