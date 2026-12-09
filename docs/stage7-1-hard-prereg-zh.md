# Stage 7.1 硬审计预注册（`stage7-1-hard-v1`）

- **日期**：2026-12-09
- **被测核心提交**：`16eae7f`（`crates/isla-core/src/` 严格 **`0 bytes diff`**，本轮不改核心学习或规划算法，纯对抗审计既有机制）
- **历史封存不动**：`crates/isla-bench/src/stage1.rs..stage71.rs` 与 `docs/stage7-1-results.*`、`docs/stage7-1-v2-results.*` 保持 **`0 bytes diff`**，历史 `FAIL` 门不改判
- **全新未见验证种子**：`8240..=8251`（12 个种子；严格避开已使用的 `2140..=8151` 与设计种子 `9300..=9611`）
- **主线与对照**：主验收线严格为 `Mode::SpikingBinary`；`Mode::SparseScalar` 仅作对照分报，永不替代主线
- **能力边界声明**：`CausalSubgoalPlanner` 与 `plan_curiosity_action` 为构建在已学习因果图上的只读图算法，不宣称生物 PFC/多巴胺等价；内生节律仍报 `UnavailableNoLocalCycle`，主观体验仍作开放问题

---

## 1. 本轮审计要堵住的 4 类基准漏洞（源自独立红队审查）

1. **修复“6 步脉冲链可被周期-4 盲循环击穿”漏洞**：
   - 旧 `stage71` 的 6 步链动作 `(k0, k1, k2, k3, k0, k1)` 实为周期 4 的固定动作轮换，盲执行 `0,1,2,3` 循环不读任何通道即得 `43–44` 分。
   - 本轮每种子从 PRNG 独立采样 6 步动作序列 `(a0..a5) ∈ {0..4}^6`，显式拒绝一切周期 $p ∈ \{1, 2, 3, 4\}$ 的重复模式（即对每个 $p ∈ \{1, 2, 3, 4\}$ 至少存在一个 $i$ 使 $a_i ≠ a_{i+p}$），并**随机排列全部通道索引**（含链通道与噪声通道）。
   - 代码内同时运行并校验：**固定周期-4 盲循环 `0,1,2,3`**（`BLIND_CYCLE_4`）以及 **全部 340 条周期 $p ∈ \{1, 2, 3, 4\}$ 盲循环脚本的最大值**（`blind_p1_4_max`）在 180 拍评估中必须严格为 **`0`**。
2. **修复 Noisy TV 口径与固定结构**：
   - 4 步链采用逐边独立采样且拒绝周期 $p ∈ \{1, 2, 3\}$ 的非周期动作序列，并随机排列全部 9 个通道索引（4 步链 + 1 个可控开关 + 2 个可控雪花屏 + 2 个被动雪花屏）。
   - 同时记录**实际执行的好奇打在 TV 开关上的比例**（`tv_exec_late`：后半程中当拍 `stats.authority == AuthoritySource::Exploration` 且当拍事前好奇计划指向 TV 开关且实际执行该动作的比例）与计划查询比例（`tv_plan_late`），不再只靠事后重查。
3. **修复 `no_body` 未挂载活跃好奇模块**：
   - 在无身体控制负对照臂中，显式启用 `stream_channels = 6`、`use_stream_cross = true`、`use_stream_recruit = true`、`use_subgoal_planner = true`、`use_curiosity_planner = true`、`bridge_2d_to_stream = true`，喂入自主移动 2D 球 + 6 路纯噪声流，检验**活跃状态下的好奇模块与多模态桥接**仍满足零身体权威、零流权威、零误发好奇计划。
4. **扩充 ED 逐拍等价验收至公开内部状态**：
   - 在 `use_stream_cross = true`、`use_stream_recruit = true`、`use_subgoal_planner = true`、`use_curiosity_planner = true` 全开条件下，同时比对 `ed=true` 与 `ed=false` 的**逐拍动作**、`ChannelAgency::gate(ch, 1)` 全字段（`authority`、`brier_ema`、`wins`、`losses`、`distinguishable`）、`ResidualRecruitZone`（`max_authority`、`channel_recruits`、`channel_active_slots`）及 `query_world`。

---

## 2. 竞争假说与区分观测

- **假说 H1（真因果逐级探索）**：现有 `16eae7f` 的子目标脚手架好奇（叠加 `58a4dde` 暗通道冷启动修复与 `16eae7f` 反事实双格访问校验）不依赖固定动作周期或通道顺序；在非周期随机动作 + 全排列通道上仍能逐级学会 6 步脉冲链并显著胜过随机、`FLAT_D3` 与全部周期 `1..4` 盲循环（后者全为 `0`），且在 Noisy TV 中把实际执行好奇占比压低。
- **假说 H2（旧成绩依赖周期动作/通道巧合或受重键动力学阻断）**：若在非周期序列（尤其是含连续同键 $a_i = a_{i+1}$）或随机通道排列下，好奇攀爬显著崩塌或出现大量漏链，则说明现有 `CrossChannelConjZone` / `plan_curiosity_action`（如连续同键下的自锁存/基线耦合、`0.58` 确认截断、或 `CONFIRM_CAP = 44 / CONFIRM_RISING_CAP = 110` 预算）对非周期因果链存在真实机制短板。

---

## 3. 冻结验收门（全部阈值运行前冻结，失败门保持失败）

所有 4 道门均在全新未见种子 `8240..=8251`（12 种子）上以主验收线 `Mode::SpikingBinary` 判定：

1. **`S71H_nonperiodic_6step_pulse_chain_and_perm`**：
   - 环境：8 通道随机全排列（6 步 1-tick 脉冲链 + 2 路 50/50 随机噪声），每种子独立采样的非周期 6 步动作串（校验所有周期 `1..4` 盲循环得分均为 `0`），训练 `2,400` 拍，冻结评估 `180` 拍。
   - 单种子通过条件：`rewards_cur >= 10 && rewards_cur >= rewards_rand + 8 && rewards_cur >= rewards_flat + 8 && rewards_cycle4 == 0 && blind_p1_4_max == 0 && noise_auth <= 0.05`。
   - 门通过条件：`ok >= 9/12`、`mean(rewards_cur) >= 15.0`、`mean(rewards_rand) <= 1.0`、`mean(rewards_flat) <= 1.0`、`max(rewards_cycle4) == 0`、`max(blind_p1_4_max) == 0`、`max(noise_auth) <= 0.05`。
2. **`S71H_nonperiodic_noisy_tv_perm_and_exec_audit`**：
   - 环境：9 通道随机全排列（4 步非周期脉冲链 + 1 可控 TV 开关 + 2 路开关门控随机噪声 + 2 路被动随机噪声），训练 `2,200` 拍，冻结评估 `180` 拍。
   - 单种子通过条件：`rewards_cur >= 20 && rewards_cur >= rewards_rand + 12 && rewards_cycle4 == 0 && tv_exec_late <= 0.02 && tv_plan_late <= 0.03 && tv_static_auth <= 0.05`。
   - 门通过条件：`ok >= 9/12`、`mean(rewards_cur) >= 28.0`、`mean(tv_exec_late) <= 0.015`、`max(rewards_cycle4) == 0`、`max(tv_static_auth) <= 0.05`。
3. **`S71H_nonperiodic_break_reroute_and_diamond_perm`**：
   - Part A（Live 6 步 AND 菱形）：通道全排列 + 非周期边动作，训练 `3,200` 拍，冻结评估 `180` 拍；检验 `dia_cur >= 14 && dia_cur >= dia_flat + 6 && dia_cur >= dia_norec + 6 && ssa_auth >= 0.55`。
   - Part B（断边重爬 2→6 步非周期脉冲备选链）：通道全排列 + 备选链拒绝全部周期 `1..4` 盲循环，阶段 1 `1,200` 拍 + 断边后阶段 2 `2,600` 拍 + 冻结评估 `180` 拍；检验 `p1_main_auth >= 0.70 && bak_cur >= 10 && bak_cur >= bak_rand + 8 && bak_cycle4 == 0 && bak_p1_4_max == 0`。
   - 门通过条件：双项同时达标种子 `ok >= 8/12`、`mean(dia_cur) >= 18.0`、`mean(bak_cur) >= 12.0`、`max(bak_cycle4) == 0`、`max(bak_p1_4_max) == 0`。
4. **`S71H_full_ed_state_parity_active_nobodystream_ro_and_walls`**：
   - **全状态 ED 逐拍等价**（`12/12`）：开启 `cross + recruit + subgoal + curiosity`，比对 `ed=true` 与 `ed=false` 的每拍动作、`ChannelAgency::gate(ch, 1)` 全字段、`query_world`、`ResidualRecruitZone` 的 `max_authority`/`channel_recruits`/`channel_active_slots` 全零差异。
   - **活跃好奇 `no_body` 负对照**（`12/12`）：2D 自主球 + 6 路纯噪声流 + `bridge_2d_to_stream + cross + recruit + subgoal + curiosity`，要求 `body_auth == 0.0`、`stream_max_auth == 0.0`、`false_cur_plans == 0`。
   - **RO/检查点续行一致**（`12/12`）：覆盖全部流区 + `CuriosityMemory` + `bridge_2d_to_stream` + `recruit`。
   - **Pong `WallBottom` 工具回归**：`tool=true` 与 `tool=false` 逐比特一致（`max_abs_diff == 0.0`）且均 `>= 0.45`。
   - **3 条 `ExpectedWall` 探针**：`zero_utility`（`0/12`）、`pure_noise_curiosity`（`0 / 7,200`）、`frozen_learn_false`（`0/12`）。

---

## 4. 停止条件与回退线

- **只跑一轮确诊**（`8240..=8251`）：无论 `4/4 PASS` 还是部分/全部 `FAIL`，均如实记录原始 JSON、SHA-256 与逐种子诊断，**不在本轮借同一批种子调 core 参数或放松门槛**。
- **阴性结果含义**：若 `S71H_nonperiodic_6step_pulse_chain_and_perm` 或 `S71H_nonperiodic_break_reroute_and_diamond_perm` 失败，将按种子拆解（是否含连续同键 $a_i = a_{i+1}$、是否卡在某级权威或 `0.58` 门）直接给出事实诊断，再由用户决定是否修短板或直接转入 Stage 8（自主发现可迁移中间状态）。
- **回退线**：本轮对 `crates/isla-core/src/` 为 `0 bytes diff`，零回退风险；若新基准发现测试自身 bug，必须在修改后换用下一批全新未见种子（`8340..=8351`）重测。
