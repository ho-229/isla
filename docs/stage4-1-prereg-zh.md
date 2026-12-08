# Stage 4.1 预注册方案（已冻结）：Part D 下半场 — `EpisodicMemory` 在线闭环接入与多目标/真实代价权衡

- 日期：2026-12-08
- 状态：**已冻结**（先冻结提交，后改 Rust 代码）
- 回退基线：commit `7e08791`（tag `stage4-0-v2`，`5440..=5451`，`4/5 PASS` 保持不动）
- **全新未见确认种子**：**`5540..=5551`**（12 颗；`2140..=5451` 均已查看，禁止复用）
- 主线与参照：`Mode::SpikingBinary`（1-bit `{0, 1}` 稀疏脉冲）为唯一主线验收口径；`Mode::SparseScalar`（`sigmoid` `top-k`）仅作同种子对照单独报告。
- 路线定位：用户批准三步顺序的第 ② 步（D 部分）下半场；完成后即具备完整的非 2D/延迟/间接/情景记忆/多目标代价基准与定量能力墙，供第 ③ 步最小可解释多区域 `ZoneGraph`（C1）验证新能力。

---

## 1. 因果链、竞争解释与可分辨观测

### 因果链
1. **D3 — 1-shot `EpisodicMemory` 实时接入统一 `Agent`**：
   - 无标签二值视网膜 `frame` → `VisualFrontend` 提取当前可见持久化地标（`total_moves == 0 && area >= 4`）的 `32`-bit 场景上下文 `ctx_32`（`16`-bit `4×4` 粗空间占用 + `16`-bit 轮廓 OR 拼贴）与候选目标 `16`-bit `4×4` 轮廓 `patch` → 组成 `48`-bit 合取键 `key = [ctx_32, patch_16]`。
   - 接入既有图内稀疏 DG 分离情景记忆 `EpisodicMemory(key_dim=48, out_dim=2, H_DG=256, K_DG=8)`（零主机历史列表，全部状态在 `w_mem / fam / conflict`）；新增 4 行 `write_signed(&mut self, key, utility)`，分别写入正通道 `u.max(0.0)` 与负通道 `(-u).max(0.0)`，既保留 **1-shot 写入/召回与冲突置信度骤降**（符号反转或幅度跳变 `≥ 0.55` 触发 `conflict += 1.0, fam *= 0.5`），又**不压平 `+0.30` 与 `+1.00` 等正效用幅度差**。
   - **显式替代解释竞争（`SelfMonitor::memory: AuthorityGate(min_gap=1)`）**：在每次 `utility != 0` 接触更新**之前**，同时查询情景预测 `H_epi(key)` 与去上下文语义预测 `H_sem(patch)`（`AppearanceValenceNet`）；仅当 `epi_conf >= 0.25` 时以对称截断 Brier 误差 `min(1.0, 2*(p-y)^2)` 送入 `monitor.memory.observe(...)`（二者等预测时 `adv = 0`，零虚假加分；线索失效/噪声化时触发撤回 `retractions ≥ 1`）。
   - 精度加权融合：新奇键（`epi_conf < 0.05`）完全退回 `AppearanceValenceNet`（零幻觉泛化）；已记住且无冲突的 `(ctx, patch)` 键优先于去上下文均值；当 `monitor.memory` 累计 `losses >= 3 && auth < 0.10 && expected_err > 0.40`（`mem_distrust`）时自动降权情景通路。
2. **D4 — 真实努力代价波与查证代价预算**：
   - 仅从实际经历的 `input.effort` 在线更新局部格点努力估计 `cell_effort[w*h]`（`α = 0.60`，缓慢遗忘 `* 0.9992/拍`；无努力环境 `effort == 0` 严格恒为 `0.0`，对历史阶段 **0.000000 扰动**）。
   - `VisualFrontend::relax_value_field()` 改为 1 行 Bellman 净效用传播：`buf[i] = src[i].max((WAVE_GAMMA * mx - self.cell_effort[i]).max(0.0))` → 自动权衡“低努力中等收益 vs 高努力高收益”、绕开泥潭、拒绝净收益为负的努力陷阱。
   - `Agent` 主动查证（`VerifyMode::Disagreement`）增加单回合努力预算上限 `episode_verify_effort >= 1.5`（`use_cost_gate = true`，低/零努力任务 `0.0 < 1.5` 零影响；高探查代价下自动中止并拉长冷却，避免过度查证）。

### 竞争解释与区分观测
- **H1（情景记忆 + DG 模式分离 + 净效用代价假说）**：完整 `Agent` 在 4 房间双条件 XOR（`H/V` 边际均值为 `0`）中 1-shot 召回 `≥ 0.85`、新奇房间保持低置信（`< 0.25`）、单房间规则反转后立即报高置信错误并降置信且不遗忘另一房间；面对泥潭自动切换廉价目标或绕行，净收益高于消融臂。
- **H2（去上下文均值 / 线性叠加即可解假说）**：同种子消融 `use_episodic = false` 与 `episodic_no_dg = true`（关闭稀疏 DG 分离的线性记忆）在 4 房间 XOR 下均应显著失败（`full - ablation ≥ +0.25`），直接排除。
- **H3（无代价感知也能靠折扣赢假说）**：同种子消融 `use_cost_gate = false` 在高努力泥潭桥与绕行任务中盲追 `+1.00`，净效用 `cumulative_utility - cumulative_effort` 低于完整 `Agent`，直接排除。
- **H4（跨拍工作记忆缺失墙）**：当房间线索仅在入场 `t=0..=2` 闪现随后**消失**时，仅读当前帧地标的 `Agent` 必然落回 `≈ 0.50` 猜测（`ExpectedWall`），定量暴露第 ③ 步最小循环多区域 `ZoneGraph`（C1）的新能力需求。

### 声明的先验与边界
- 仍只使用 **1 个 `pub struct Agent`**；核心学习器只接收二值视网膜帧、实际执行动作 `prev_action`、实时 `utility`、实时 `effort` 及 `missing/reconnect` 中断。
- **零**主机历史重放列表、**零**硬编码物体/房间名、**零** oracle 成本图或目标坐标。
- `scene_context_32` 使用任务无关的尺寸区分先验（`area >= 4` 静态结构视作场景地标），在线学得全部 `(地标×形状) → 带符号效用` 与 `cell_effort`；单次写入仅主张记住该具体经历的效用，信任门 `monitor.memory` 须经多次可分辨对比经历形成并在反证下撤回。

---

## 2. 拟改文件与工程边界

- `crates/isla-core/src/percept.rs`（`446 → ≤ 470` 行）：`EpisodicMemory::write_signed`、`SelfMonitor::memory: AuthorityGate(1)` 及单测。
- `crates/isla-core/src/vision.rs`（`545 → ≤ 595` 行）：接入 `epi_mem`、`cell_effort`、1 行 Bellman 净效用波、只读 `query_episode / episodic / cell_effort_at`。
- `crates/isla-core/src/lib.rs`（`621 → ≤ 655` 行）：`CoreConfig` 新增 `use_episodic`（默认 `true`）、`episodic_no_dg`（默认 `false`）、`use_cost_gate`（默认 `true`）；`monitor.memory.observe(...)` 竞争更新；`episode_verify_effort >= 1.5` 查证代价中止；只读查询 getter（`StepStats` 字段不变，保证全部历史阶段零破坏）。
- **零字节改动**：`graph.rs`、`zone.rs`、`events.rs`、`agency.rs`、`stream.rs`。
- `isla-core` 总行数上限 `≤ 4,185` 行；全仓仅 **1 个 `pub struct Agent`**。
- 新增 `crates/isla-bench/src/stage41.rs` 并在 `crates/isla-bench/src/main.rs` 注册 `stage41` 子命令。

---

## 3. 冻结验收门（确认种子 `5540..=5551`，6 项确认门 + 1 项显式墙探针）

1. **`S41_episodic_oneshot_recall`（D3a 4 房间在线闭环 1-shot 双条件 XOR + 双消融）**：
   - `16×10` 匿名二值视网膜，4 房间各由角落 `2×2` 静态地标区分；`H (2×1)` 与 `V (1×2)` 在房间 `{0,2}` 为 `(+1,-1)`、在 `{1,3}` 为 `(-1,+1)`，每回合左右位置交替防方向偏置。
   - 每个 `(房间, 形状)` 先经 **1 次真实接触写入**（`1-shot`），再在交替房间中测 **24 回合在线闭环自由选择**（含首轮回访 1-shot 准确率），另附平衡双结果探针验证 `monitor.memory` 在非自选可分辨样本上成熟（`auth ≥ 0.70`），并测未见房间 4 的只读 `query_episode` 置信度（`< 0.25`）。
   - 同种子对比 **Full** vs **`no_episodic`** vs **`no_dg_sep`**。
   - **通过标准**：`≥ 11/12` 种子满足 `acc >= 0.85 && novel_conf < 0.25 && mem_auth >= 0.70`；且 `mean(first_ret_acc) >= 0.85`、`mean(full) >= mean(no_epi) + 0.25`、`mean(full) >= mean(no_dg) + 0.25`。

2. **`S41_episodic_conflict_revoke`（D3b 单房间中局反转、高置信错误、置信度骤降与噪声线索撤回）**：
   - 2 房间双条件成熟后，**仅反转 Room 0**（`H: +1→-1, V: -1→+1`），**Room 1 保持不变**（`H=-1, V=+1`）。
   - 验证：(a) 反转首击触发 `epi_hce == true`、`query_episode(Room 0, H)` 置信度骤降（`conf_post < 0.5 * conf_pre`）且预测值 1-shot 翻负（`< 0.0`）；(b) 反转后闭环选择 `Room 0 acc >= 0.80` **且** `Room 1 acc >= 0.85`（无灾难性遗忘）；(c) 独立对照：将成熟后的房间线索改为 50% 随机噪声 → `monitor.memory` 撤回（`end_auth < 0.30 && retractions >= 1`）。
   - **通过标准**：`≥ 11/12` 种子同时满足 (a)(b)(c)。

3. **`S41_effort_tradeoff_detour`（D4a 多目标净效用权衡 + 在线泥潭绕行）**：
   - (a) `15×5` 场馆，中点 `(7,2)` 出发，左廉价目标 `S (2×1, +0.45, dist=3)`，右高收益目标 `R (1×2, +1.00, dist=4)`：Phase 1 畅通（`effort=0.01/步`）偏好 `R`（`r_frac_p1 >= 0.70`）；Phase 2 右侧 `x∈{9,10}` 出现泥潭（`effort=0.30/步`）→ 后半程切换偏好 `S`（`s_frac_p2 >= 0.70`），且净效用 `utility - effort` 高于 `use_cost_gate = false` 消融。
   - (b) `14×5` 绕行场馆：单目标 `R (+1.00)`，短直路 `y∈{2,3,4}, x∈{5..=8}` 泥潭（`effort=0.30/步`），上方 `y∈{0,1}` 畅通（`effort=0.01/步`）→ 后半程绕行率 `detour_frac >= 0.70`，净效用高于 `use_cost_gate = false`。
   - **通过标准**：`≥ 11/12` 种子满足 (a)(b)，且两项均满足 `mean(net_full) > mean(net_nocost)`。

4. **`S41_goal_reversal_and_verify_cost`（D4b 正效用幅度反转 + 避害 + 高代价主动查证预算）**：
   - (a) 同屏 `Goal A (+1.00)`、`Goal B (+0.30)`、`Hazard Z (-0.85)`；中局互换 **`A: +1.00→+0.20, B: +0.30→+1.00`**（`Z` 仍 `-0.85`）→ 反转前 `a_frac >= 0.70`、反转后 `b_frac >= 0.70`、首见后 `haz_rate <= 0.10`（同时证明情景记忆未压平幅度）。
   - (b) 失联/不确定状态下施加高探查努力（`effort = 0.30/拍`）：`Disagreement + cost_gate` 的查证总努力 `< 0.20 * always_effort`、且 `<= nocost_effort`；正常无扰动对局 `normal_verify_eff <= 0.10`。
   - **通过标准**：`≥ 11/12` 种子同时满足 (a)(b)。

5. **`S41_ro_ckpt`（只读查询与检查点字节一致）**：
   - 含活跃 `EpisodicMemory` 与非零 `cell_effort` 的 `Agent`：`query / query_disagreement / query_episode` 零字节变异，跨 `missing/reconnect` 检查点续行逐比特一致（`12/12`）。

6. **`S41_core_regression`（统一 `Agent` 不退化抽检，种子 `5540..=5551`）**：
   - `no_body 12/12 (0.0000)`、`cross >= 10/12`、`arcade WallBottom mean >= 0.45`（外加 `verify` 14 环境双模式检查点）。

7. **`S41_vanished_cue_wall_probe`（显式诊断墙探针 — 非通过/失败修补门）**：
   - 与 2 房间双条件相同，但 `2×2` 房间地标仅在入场 `t=0..=2` 闪现随后**消失** → 如实记录 `Agent` 在无跨拍工作记忆区时的准确率（预期 `≈ 0.50`, `ExpectedWall`），作为第 ③ 步 `ZoneGraph`（C1）的第 3 道定量考题。

---

## 4. 停止条件与回退线

- 若有任何门 `FAIL`，先如实提交 `stage4-1-v1` 报告与 tag；至多允许 1 轮基于因果诊断的 `v2` 定点修复（全新种子 `5640..=5651`），绝不复用 `5540..=5551` 或放宽阈值。
- 完整回退线：`git reset --hard stage4-0-v2`（commit `7e08791`）。
