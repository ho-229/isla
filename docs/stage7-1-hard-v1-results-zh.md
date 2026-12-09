# Stage 7.1 硬审计确诊结果（`stage7-1-hard-v1`，`8240..=8251`）

- **对应冻结预注册**：[stage7-1-hard-prereg-zh.md](stage7-1-hard-prereg-zh.md)（提交 `3e3efce`）
- **被测核心提交**：`16eae7f`（`crates/isla-core/src/` 严格 **`0 bytes diff`**，零核心改动、零调参）
- **原始结果 JSON**：[stage7-1-hard-v1-results.json](stage7-1-hard-v1-results.json)
- **JSON SHA-256**：`b0b7cd0201e674993a9c87e0d295b506ccbb7d7e9f5740ce4a492a34d1206ac3`
- **验证种子**：全新未见 `8240..=8251`（12 个种子；耗时 `17.51s`，远端 32 线程，完成后已清空 `/tmp/isla-s71h` 并确认 **`REMOTE_CLEAN`**）
- **历史封存不动**：`stage1.rs..stage71.rs` 与 `docs/stage7-1-results.*`、`docs/stage7-1-v2-results.*` 全程 `0 bytes diff`；本地 `38/38` 单元测试与零编译告警全部通过。

---

## 1. 验收门总表（主线与对照严格分报，失败门如实保留）

### 主验收线：`Mode::SpikingBinary`（**2/4 PASS**）

| 验收门 | 结论 | 关键指标（均值 / 逐种子通过数） | 实证亮点与未过门根因 |
|---|---|---|---|
| `S71H_nonperiodic_6step_pulse_chain_and_perm` | **PASS** | **`ok=9/12`** \| **`cur=19.5` vs `rand=0.1` vs `flat=0.1` vs `cyc4=0`（全部 340 条周期 `1..4` 盲循环最大值 `=0`）** \| `chain=4.4` \| `n_mx=0.0000` \| `2.6 us/q` | 彻底堵死周期-4 盲循环漏洞并全排列通道后，**仍一次过门**（含 `[0,0,0,1,1,0]` 三连同键也打出 `26 vs 0`）；未过 3 种子恰为全部 3 个末尾双同键 `code[4]==code[5]`（`8243/8245/8250`） |
| `S71H_nonperiodic_noisy_tv_perm_and_exec_audit` | **PASS** | **`ok=10/12`** \| **`cur=38.5` vs `rand=0.7` vs `cyc4=0`** \| **`tv_exec=0.0074`**, `tv_plan=0.0054` \| `static_mx=0.0000` | 全 12 种子奖励均在 `33–41`，7/12 种子后半程实执行打 TV 占比为 `0.0000`，全 12 种子雪花屏权威 `0.0000` |
| `S71H_nonperiodic_break_reroute_and_diamond_perm` | **FAIL** | `ok=1/12` \| `dia=8.4` vs `flat=8.8` vs `norec=4.9 (ssa=0.89)` \| **`p1=1.00 -> bak=17.2` vs `rand=0.1` vs `cyc4=0`（全周期 `1..4` 最大值 `=0`）** | Part B 断边重爬 6 步非周期脉冲备选链在 **9/12** 种子打出 `11–28 vs 0`；**失败集中在 Part A 随机化菱形**：`11/12` 种子已学会 `ssa_auth=0.73..1.00`，但边动作随机碰撞时 `solve_pair` 缺乏联合动作冲突检验导致 `dia_cur` 仅 `8.4` |
| `S71H_full_ed_state_parity_active_nobodystream_ro_and_walls` | **FAIL** | `ed_full=9/12`（`action_diffs=0` **12/12**，3 种子 `state_diffs=2`）\| **`ro=12/12`** \| **`active_no_body=12/12 (b=0.0000, s=0.0000, fc=0)`** \| **`arcade_wb=0.6277 (diff=0.000000)`** | 活跃好奇 `no_body`+6 路噪声流+桥接实现 `12/12` 全零误认；仅因把 ED 验收扩严至 `ResidualRecruitZone` 内部槽数后，暴露出 `ResidualRecruitZone` 暗目标 `world.update_dark` 与 dense `world.update` 存在微小 Brier 漂移，在 3 个种子上导致招募槽数差 1–2 个（逐拍动作仍 `12/12` 全零差） |

- **3 条诚实边界探针（`ExpectedWall`）**：
  - `S71H_zero_utility_no_utility_goal_wall`：`false_plans = 0/12`
  - `S71H_pure_noise_zero_curiosity_plan_wall`：`false_plans = 0 / 7,200`
  - `S71H_frozen_learn_false_zero_curiosity_wall`：`visit_deltas = 0/12`
- **单核规划吞吐**：`289,675 queries/s`（**`3.45 us/query`**）

### 对照参考：`Mode::SparseScalar`（**1/4 PASS**，仅作参考，不替代主线）

| 验收门 | 结论 | 关键指标 |
|---|---|---|
| `S71H_nonperiodic_6step_pulse_chain_and_perm` | **FAIL** | `ok=8/12` \| `cur=15.8` vs `rand=0.1` vs `flat=0.1` vs `cyc4=0 (all_p1..4_max=0)` \| `chain=4.7` \| `n_mx=0.0000` |
| `S71H_nonperiodic_noisy_tv_perm_and_exec_audit` | **PASS** | `ok=9/12` \| `cur=35.0` vs `rand=0.7` vs `cyc4=0` \| `tv_exec=0.0106`, `tv_plan=0.0062` \| `static_mx=0.0000` |
| `S71H_nonperiodic_break_reroute_and_diamond_perm` | **FAIL** | `ok=4/12` \| `dia=15.4` vs `flat=8.6` vs `norec=4.9 (ssa=0.87)` \| `p1=1.00 -> bak=15.8` vs `rand=0.1` vs `cyc4=0` |
| `S71H_full_ed_state_parity_active_nobodystream_ro_and_walls` | **FAIL** | `ed_full=9/12`（`action_diffs=0` 12/12，3 种子 `state_diffs=1..2`）\| `ro=12/12` \| `active_no_body=12/12 (0.0000, 0.0000, fc=0)` \| `arcade_wb=0.6158 (diff=0.000000)` |

- 3 条 `ExpectedWall` 探针全 `0`。

---

## 2. 科学结论与未过门事实诊断（严格遵守停止条件，不在本轮改核心重跑）

### 已扎实成立的对抗证据
1. **主动好奇打穿 6 步脉冲链并非周期-4 漏洞假象**：在全部 **340 条周期 `1..4` 盲循环脚本全部归零**、且 8 个通道随机全排列的全新种子 `8240..=8251` 上，零改动核心 `16eae7f` 主线一次通过 Gate 1（**`9/12 PASS`，`19.5 vs rand=0.1 vs flat=0.1 vs all_p1..4=0`**），且在 Part B 断边重爬中也以 `9/12` 种子打出 `11–28 vs 0`（均值 `17.2`）。
2. **实执行口径 Noisy TV 免疫与活跃好奇 `no_body` 零误认均成立**：在非周期+全排列条件下，实执行好奇误打 TV 开关均值仅 **`0.0074`**（7/12 种子 `0.0000`），且完整挂载 6 路纯噪声流与多模态桥接的活跃好奇 `no_body` 臂实现 `12/12` 全零身体权威、全零流权威与全零误发计划。

### 本轮硬审计新暴露的 3 个具体短板（事后归因）
1. **末尾连续同键 `code[4] == code[5]`（Gate 1 全部 3 个失败种子）**：主线 `pulse6` 中 `9/9` 个 `code[4] != code[5]` 种子全过（`22–29` 分），全部 3 个失败种子（`8243=[2,0,1,1,3,3]`、`8245=[0,0,3,0,3,3]`、`8250=[1,2,3,1,0,0]`）均满足末两步同键；原因在于 `ConfirmEdge` 对 `c3->c4` 做 1:1 交替采样时不在连续拍重复同一键，延迟了最后一级奖励发现。
2. **随机化菱形的动作冲突（Gate 3 Part A）**：`11/12` 种子已学出 3 路汇合门 `ssa_auth = 0.73..1.00`，但当左右分支与汇合/目标键随机碰撞时，`subgoal.rs` 的 `solve_pair` 仅独立求解两前提再拼接，未检验第二个前提是否破坏第一个，直接印证了独立审查对 AND 组合规划的判断。
3. **`ResidualRecruitZone` 暗目标 `world.update_dark` 的微小近似差（Gate 4 `ed_full=9/12`）**：24/24 次运行逐拍动作全零差异（`action_diffs=0`），但暗目标在 ED 下用 `world.update_dark(0.04)` 近似跳过 `HistoryWorldPred` 的 `w_out` 更新，导致 3 个种子在首亮后招募槽数相差 1–2 个。

> **工程边界声明**：本轮仅验证已知匿名二进制通道集合上的非周期因果探索与规划，仍未解决从高维匿名稀疏表征中自主发现可迁移中间状态的问题；内生节律仍报 `UnavailableNoLocalCycle`，主观体验仍作开放问题。
