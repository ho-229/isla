# Stage 4.1 v2 确认实验报告（`5640..=5651`，已封板）— `2/6 PASS`（行为核心全面拉满，按停止线如实封板）

- 日期：2026-12-08
- 预注册文档：[stage4-1-v2-prereg-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage4-1-v2-prereg-zh.md)（冻结 commit `4217dfc`）
- 历史对照：[stage4-1-results-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage4-1-results-zh.md)（tag `stage4-1-v1`，`5540..=5551`，`2/6 PASS`，保持不动）
- 原始 JSON：[stage4-1-v2-results.json](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage4-1-v2-results.json)
  - SHA-256：`d89758300dd9489710d913e61a56e8a7acb1cf3265022c90b95b7e5a734eb06c`
- 确认种子：`5640..=5651`（12 颗全新未见种子；已查看，后续 Stage 5 / C1 须从 **`5740..=5751`** 起步）
- 远端运行：`ho229@192.168.0.102`（`--threads 32`，耗时 `10.42s`，`/tmp/isla-s41-v2` 已清理 `REMOTE_CLEAN`）
- 工程验证：`RUSTFLAGS="-D warnings"` **0 警告**；`25/25` 单测通过（`21 isla-core + 4 isla-bench`）；`VERIFY_OK envs=14 graph_modes=2`；`agency.rs=523 (+0)`、`percept.rs=468 (≤470)`、`vision.rs=580 (≤595)`、`lib.rs=644 (≤655)`、`isla-core=4,148 (≤4,185)`；仅 **1 个 `pub struct Agent`**。

---

## 1. 总表与 v1→v2 对比（主线 `SpikingBinary` 与参照 `SparseScalar` 分开报告）

### 主线 `Mode::SpikingBinary`（`2/6 PASS`）

| 门 ID | v1 (`5540..=5551`) | v2 (`5640..=5651`) | 结果 | 关键指标（v2） |
|---|---:|---:|---|---|
| `S41_episodic_oneshot` | `0/12` (`full=0.903`) | `0/12` (**`full=0.997`**) | **FAIL** | **1-shot 行为准确率拉满**：`11/12` 颗 **`1.000`**、`1/12` 颗 `0.958`（均 **`0.997`**，**首轮回访 `1.000 = 48/48`**！）vs **`no_epi=0.250 (+74.7pp)`** vs **`no_dg=0.323 (+67.4pp)`**；未过子项：`novel_max=0.618`（仅 `2/12 < 0.25`）与 `mem_auth=0.00` |
| `S41_episodic_conflict` | `0/12` | `0/12` | **FAIL** | `hce=0/12, conf=0.61→0.61`（未写入反转帧）、`r0_post=0.000, r1_keep=1.000`、`noise=0.00→0.00` |
| `S41_effort_detour` | `8/12` | **`9/12`** *(+1)* | **FAIL** | **`detour_2h=1.000`（`144/144` 全绕行！净效用 `+17.22` vs `nocost -6.21` `[+23.43]`）**；`open_R=0.927`、`mud_S_2h=0.742`（**`12/12` 种子净效用全胜**：`+16.03` vs `+13.11`；仅 3 颗 `mudS = 0.59/0.64/0.68 < 0.70`） |
| `S41_goal_rev_vcost` | `0/12` (`norm=6.0`) | **`6/12`** *(+6)* | **FAIL** | **`norm=0.000`（`12/12` 完美）**、`v_eff cost=7.50` vs `nocost=14.40 (-48%)` vs `alw=68.38 (9.1×)`、`pre_A=0.958, haz=0.030`、`post_B: 0.297→0.583`（6 颗 `0.94..1.00`，1 颗 `0.69`，1 颗 `0.44`，4 颗 `0.00`） |
| `S41_ro_ckpt` | `12/12` | **`12/12`** | **PASS** | 只读查询零变异，含活跃 `EpisodicMemory` 与 `cell_effort` 的检查点跨 `missing/reconnect` 逐字节一致 |
| `S41_core_regression` | `24/24, wb=0.5821` | **`23/24, wb=0.5418`** | **PASS** | **`no_body=12/12 (0.0000)`**（累计 15 批 **`180/180`** 零虚假自我），**`cross=11/12 (0.9616)`**，**`arcade_wb=0.5418`** |
| `S41_vanished_cue_probe` *(探针)* | `0.192 vs 0.992` | **`0.196 vs 0.996`** | **WALL** | `ExpectedWall`（无跨拍工作记忆区）：线索闪现 3 拍后消失 **`0.196`** vs 可见对照 **`0.996`（`-80.0pp`）** |

### 参照 `Mode::SparseScalar`（`2/6 PASS`，不计为主线）

| 门 ID | 结果 | 关键指标（v2） |
|---|---|---|
| `S41_episodic_oneshot` | **FAIL** | `0/12`（**`full=1.000 [288/288], 1st_ret=1.000 [48/48]`** vs `no_epi=0.250` vs `no_dg=0.326, novel_max=0.618, mem_auth=0.00`） |
| `S41_episodic_conflict` | **FAIL** | `0/12`（`hce=0/12, conf=0.55→0.55, r0_post=0.000, r1_keep=1.000`） |
| `S41_effort_detour` | **FAIL** | `9/12`（`open_R=0.927, mud_S_2h=0.742, net=16.03 vs 13.11, detour_2h=1.000, net=17.22 vs -6.23`） |
| `S41_goal_rev_vcost` | **FAIL** | `6/12`（`pre_A=0.953, post_B=0.583, haz=0.030, v_eff=7.50/14.40/68.38, norm=0.000`） |
| `S41_ro_ckpt` | **PASS** | `12/12` |
| `S41_core_regression` | **PASS** | `no_body=12/12 (0.0000), cross=12/12 (0.9620), arcade_wb=0.5374` |
| `S41_vanished_cue_probe` *(探针)* | **WALL** | `vanished_cue_acc=0.200` vs `visible_cue_ctrl=0.996` |

- 单核吞吐（`agent_epi_16x10`）：`SpikingBinary 11,320 ticks/s (88.34 us/tick)`；`SparseScalar 12,016 ticks/s (83.22 us/tick)`。

---

## 2. 残余未过子项的诚实因果记录（事后描述，供后续修复或立项参考）

1. **`conflict` 反转写入被跳过 & `mem_auth = 0.00` & `rev_verify` 4 颗 `post_B = 0.00`**：
   - `agency.rs:402` 加 `&& prev_action.is_some()` 后，`oneshot` 从 `0.903 → 0.997`、`effort` 从 `8/12 → 9/12`、`rev_verify` 从 `0/12 → 6/12`；
   - 但在高频重复吃掉 **`2×1` 静态目标 `H`（`(3,5),(4,5)`）** 时，当身体从 `(5,5)` 向左踏入 `(4,5)` 且 `H` 消失，左侧 `(3,5)` 发生 `1→0` 熄灭而 `(4,5)` 保持亮着——对单像素无色 `ReafferenceField` 而言，这在接触瞬间形似一个**向右的 `rigid_trail` 反向位移**，与已执行的 `Left` 动作冲突，连续重复接触把 `local_gate` 压低至 `< 0.30`（`diag41` 实测：`round 1..2` 连续每次跌 ~`0.17`），进而使后续接触跳过 `self_id` 绑定（注意这在 `conflict` 5 轮 20 次连吃时必现）。
2. **`novel_conf` 仅 `2/12 < 0.25`（均 `~0.39`）**：
   - 虽然换了 5 种 `area=4` 地标，但 `T4`（`[1,1,1,0,0,1]`）与 `4×1`（`[1,1,1,1]`）在 `key[16..32]` 仍共享 3 个 `1`、加上目标 `H` 共享 2 个 `1`（合计 `5/8` 比特重合），在 `H_DG=256, K_DG=8` 的随机投影下仍触发部分重叠 DG 神经元（说明 `EpisodicMemory` 现配置可实现 **99.7%–100.0%** 的 4 房间双条件分离，但对**半相似新奇房间**的“严格未知拒绝 `< 0.25`”需要更高维/更稀疏或正交化的 DG 分离，或基于真实新奇度校准的置信度）。
3. **`effort_detour` `9/12`（差 2 颗）**：
   - **全部 `12/12` 种子**在两个子任务上净效用均严格高于 `use_cost_gate=false`（`+16.03 vs +13.11` 与 **`+17.22 vs -6.21`**），`detour_2h = 1.000`（12/12 满分）；仅 3 颗在 44 回合泥潭探索中后半程 `mudS` 落在 `0.59 / 0.64 / 0.68`（略低于 `0.70`）。

---

## 3. Part D（Stage 4.0 + Stage 4.1）收官总结：三条已定量锚定的真实能力墙

按预注册停止条件如实封板打 tag **`stage4-1-v2`**（不刷 v3）。至此用户批准的第 ② 步（Part D）已完成，在 **纯 CPU、零反向传播、零外部 ML 依赖、1-bit 稀疏脉冲主线** 下，既验证了多项跨模态/延迟/记忆/代价能力，也诚实锚定了 **3 道单通路无法跨过的定量能力墙**，可直接作为第 ③ 步 **最小可解释多区域 `ZoneGraph`（C1）** 的客观考题：

| 墙 | 来源阶段 | 当前基线实测（`SpikingBinary`） | 缺失的机制 |
|---|---|---|---|
| **墙 1：合取延迟时序** | Stage 4.0 (`5340..=5451`, 24 种子) | `XOR(t-1,t-4) = 0.0000`, `EQ(t-2,t-5) = 0.0000` | 跨滞后非线性联合/循环群体 |
| **墙 2：无色刚性推挤身体/工具解耦** | Stage 4.0 (`5340..=5451`, 24 种子) | `S40_indirect_tool_2d 6/12`（零误报、推箱 `24/24`，但连推偶发把箱子当自身前缘；含 S4.1 吃 `2×1` 目标伪反向 `offset`） | 身体估计与外部/工具估计的双向校验 |
| **墙 3：消失线索跨拍工作记忆** | Stage 4.1 (`5540..=5651`, 24 种子) | `vanished_cue_acc = 0.192–0.196` vs 可见对照 `0.992–0.996`（**`-80.0pp`**） | 跨空白延迟维持上下文的慢/循环工作记忆区 |

*(声称边界：所有结果均为功能性在线学习、记忆与代价权衡实验，不宣称生物等价性或主观体验。)*
