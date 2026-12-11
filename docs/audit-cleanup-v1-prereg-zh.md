# 独立审计 P0 清算与因果归因拆解预注册：`audit-cleanup-v1`

- **日期**：2026-12-11
- **依据审计**：[codex-audit-relgraph-v6-v2-zh.md](codex-audit-relgraph-v6-v2-zh.md)（审计对象 `b3aaae3` / tag `relgraph-v6-v2`）
- **基线与回退线**：
  - 既有五门稳定基线：`pure-relgraph-v1`（`ceddefa`）与 `relgraph-v6-v2`（`b3aaae3`，`RG1/2/3/5/6` PASS）
- **全新未见确诊种子**：**`9840..=9851`**（12 颗全新种子，与 `9540..=9551`、`9640..=9651`、`9740..=9751` 及开发种子 `9900..=9999` 严格互斥；确诊前严禁运行或回看）
- **主验收线**：`Mode::SpikingBinary`（1-bit 稀疏脉冲主线）；`Mode::SparseScalar` 仅作参考对照分报
- **纪律承诺（响应 Codex P0-4）**：
  1. 本轮冻结后，**代码实现必须与本预注册逐条严格一致，不得隐式修改阈值、公式或搜索深度**；
  2. **不调整 `RG1..RG10` 任何既有门槛**，不追求靠叠补丁凑 `7/10`，本轮核心目标是**修清 P0 边界/授权/测试硬伤**，并在同一批全新种子上**诚实拆清感知先验、竞争授权、过程式绕行与在线学习的各自真实贡献**；
  3. 仅在确认后一次性运行 `relgraph` 与 `audit`，原样封存 JSON 与 SHA-256，绝不回改重跑。

---

## 1. P0 与 P2 精确代码修复清单（必须逐条吻合）

### C1（响应 Codex P0-2）：工具与子目标的严格竞争写入与发育授权门禁
1. **`crates/isla-core/src/relation/indirect.rs`（M2 `update_indirect_tool_step`）**：
   - 删除 `n_eval == 0` 时的固定误差 `0.15 vs 0.90` 伪胜分支；当 `n_eval == 0` 时仅调用 `self.tool_gate.observe_uncomparable(0.0, false, None)`，**不写入** `tool_mem`、`solid_mem` 或 `push_pose`。
   - 当 `n_eval > 0` 时，先计算 `et`、`en`、`cf` 并调用 `self.tool_gate.observe(self.tick, et, en, cf, false, Some(f64::from(et)))`；**仅当严格胜过静止空假设（`et + 0.05 < en`）时**，才允许更新 `push_pose`、写入 `tool_mem = +1.0`、`solid_mem = -1.0` 并标记 `pushed_tool_id`（与 `AuthorityGate` 的 `0.05` 判平线完全一致）。
2. **`crates/isla-core/src/relation/plan.rs` & `indirect.rs`（去除 M2 零权限旁路）**：
   - `plan.rs` 中 `has_tool_ready` 去除 `self.tool_gate.wins >= 1` 与 `push_pose_n >= 1` 旁路，改为严格要求 **`self.tool_gate.authority() >= 0.10`**。
   - `query_tool_push_scores` 入口严格要求 **`t_auth >= 0.10`**（权限不足时仅静默旁观学习，绝不偏置动作）；去除 `0.50 + 0.50 * t_auth` 托底系数，改为随 `t_auth` 线性发育增长：
     - 已学到正间接效用（`ic >= 0.20 && iv >= 0.25`）：当 `tg_auth >= 0.10` 时权重为 `iv * t_auth * (0.25 + 0.75 * tg_auth)`，否则为 `0.50 * iv * t_auth * ic.sqrt()`；
     - 冷启动探索目标（`ic < 0.20 && vanish_pos_events == 0`）：权重为 `0.50 * t_auth * tc.sqrt() * solid_mul`（`t_auth < 0.10` 时严格为 `0.0`）。
   - `plan.rs` 中工具规划返回 `RelPlan.authority` 如实报告 **`self.tool_gate.authority()`**，不再用 `rel_auth.max(tool_auth)` 掩盖未成熟工具门。
3. **`crates/isla-core/src/relation/indirect.rs`（M1 收紧）**：
   - `update_subgoal_on_utility` 去除手动 `if was_solid { 0.0 } else { plain_pre }` 覆盖，直接用真实 `plain_pre` 与 `ev_pre` 竞争。
   - `apply_subgoal_plan_modulation` 取消权限不足时的 `0.85` 强拉旁路：当 `evt_ctx_gate.authority() < 0.10` 时将暂态 `epi_evt` 混合上限压至 `0.45 * ec`；当 `subgoal_gate.authority() < 0.10` 时将暂态 `subgoal_mem` 系数压至 `0.45 * sc`（仅在门权限 `>= 0.10` 后按实际权限放大）。
4. **两个架构级归因开关（默认 `true`，仅用于因果拆解对照）**：
   - `RelConfig::use_orbit_bfs: bool`（默认 `true`）：设为 `false` 时，`query_tool_push_scores` 禁用多步 BFS 队列搜索，仅保留 1 步前瞻打分。
   - `PlayerConfig::use_push_prior: bool` 与 `VisualFrontend::use_push_prior: bool`（默认 `true`）：设为 `false` 时，`extract_blobs` 禁用 `pushed_owners` 同向推移播种，仅保留纯自体平移与 Voronoi 接触分割。

### C2（响应 Codex P0-3 & P2-3 & P2-4）：无动作严格零写入、缺测隔离、RG5/RG7b 时序修复与校验加固
1. **`crates/isla-core/src/relation/indirect.rs`**：将 `let Some(a) = prev_action else { return info; };` 移至 `update_indirect_tool_step` 顶部（在自主运动检测之前），确保 `prev_action = None` 对 `auto_moved_ids`、`tool_mem`、`tool_gate` 等工具状态零写入；且自主运动判定要求 `total_refs >= 2`（消除单参照物归因歧义）。
2. **`crates/isla-core/src/relation/mod.rs`**：
   - 将 `ticks_since_pos` 更新移至 `let Some(ents) = entities else { ... }` 之后，使缺测帧（`entities = None`）不消费 `utility` 改变饥饿计数。
   - 加固 `validate_state()`（P2-3）：校验 `exit_m_off[0] == 0`、单调非降、`exit_m_off[r] == h_exit`，以及 `exit_synapses` 每对索引均 `< r` 且 `m != b`。
3. **`crates/isla-bench/src/relgraph.rs`（RG5 & RG7b 修复与加固）**：
   - 修复 `RG5` 续行段与 `RG7b` 干扰探针的动作回执时序错误（先用上一拍 `pa` 调 `step`，再选新动作 `a`，最后推进环境并记 `pa = Some(a)`）。
   - 加固 `RG5` 的 `ed_parity`：每步比对 `r0 == r1` 且独立比对 `g0` 与 `g1` 的 `query_plan_relational` 输出；160 步结束时仅归一化 `config.use_event_driven` 字段后比对完整 `save_bytes()`，要求全图权重/门/状态逐字节一致。
   - 加固 `RG5` 的 `actionless_wall`：记录 250 步 `prev_action = None`（含 `PairRelObs`）前后的动作与工具相关状态（`action_updates`、`slots`、`tool_mem`、`tool_gate`、`subgoal_mem`、`subgoal_gate`、`indirect_val_mem`、`tool_goal_gate`、`epi_plain`、`epi_evt`、`auto_moved_ids`、`rigid_suspect`），要求**字节级完全未写入**。
   - 明确 `RG5` 的 `noise_silence`（含 `world_max_auth <= 0.05`）与 `movie_silence`（`rel_max_auth <= 0.05`、`valence_gate <= 0.05`、`tool_gate <= 0.05`、`subgoal_gate <= 0.05`；单独记录被动世界门 `movie_world_auth` 而不将其误判为控制泄漏，因为确定性电影的被动规律允许被 `H_world` 预测）。
   - 在 `RG10a` 与 `RG10b` 的消融臂中保持传递相同的 `pairs`（同观测预算下仅关闭 `use_indirect_tool`），并在 `Rg10Seed` 中同时记录 `wall_tool_conf`（消除无置信度猜测）。
   - 在 `RG8b` 跨分辨率冻结评测前调用 `rg_frozen.clear_continuity()`（避免把 `16×9` 的旧实体轨迹 ID 带入 `32×18` / `64×36`）。
4. **`README.md` & `crates/isla-bench/src/main.rs`（P2-4）**：更新滞后的 `RG1..RG8` 文案为 `RG1..RG10` + `audit`，并如实说明 `verify` 的精确覆盖范围。

---

## 2. 因果归因拆解实验套件（`isla-bench audit`，同批全新种子 `9840..=9851`）

在完全相同的 12 颗未见种子 `9840..=9851` 上，对 `SpikingBinary`（主线）与 `SparseScalar`（对照）运行 5 项可区分替代解释的诊断实验，输出至 `docs/audit-cleanup-v1-results.json`：

- **`A1`（响应 P0-1：`RG1` 三段拆解）**：
  - `stage0_pre_feedback`：替换新内容后、首次接触前的 30 拍冻结收益（检验零信息泄漏）；
  - `stage1_oneshot_frozen`：严格只给 **1 次正实体接触 + 1 次负实体接触**（`learn = true`），随后彻底冻结 **`learn = false`** 运行 200 拍，比较 `RelGraph` vs `FlatConcat` vs `Random`（检验真正的单样本因子迁移）；
  - `stage2_online_250`：250 拍持续在线迁移收益（诚实标为在线迁移而非单样本）。
- **`A2`（响应 P1-2 / P1-3：`RG10b` 2D 推箱五臂因子拆解，同像素同 1600 拍预算）**：
  1. `full_strict`（`push_prior=true`, `orbit_bfs=true`, `indirect_tool=true`，严格 C1 竞争门）
  2. `no_push_prior`（`push_prior=false`, `orbit_bfs=true`, `indirect_tool=true`）——剥离前端推移分割先验
  3. `no_orbit_bfs`（`push_prior=true`, `orbit_bfs=false`, `indirect_tool=true`）——剥离过程式多步绕箱 BFS
  4. `no_prior_no_bfs`（`push_prior=false`, `orbit_bfs=false`, `indirect_tool=true`）——两者同时剥离
  5. `ablation_same_pairs`（`push_prior=true`, `orbit_bfs=true`, `indirect_tool=false`，仍传相同 `pairs`）——同观测预算消融工具机制
- **`A3`（响应 RG10a 强度质疑：内部墙阻挡 + 实体 ID 随机重编号 + 观测顺序打乱）**：
  - 在 `7×7` 内部推箱区域放置实际能挡箱的内部墙 `(3, 2)` 与 `(3, 4)`，每轮随机重编号实体 ID 且每拍打乱实体/pair 顺序，报告清关数、`tool_auth`、`(wall_tool_val, wall_tool_conf)`、钉死撤回率。
- **`A4`（响应 RG9b 固定形状无互换质疑：随机角色 + 中途钥匙互换）**：
  - 按种子随机指派 `2×1` 或 `1×2` 谁为真钥匙、谁为诱饵，并在 `t = 800` 执行中途钥匙互换，分报 `p1_clears`、`p2_swap_clears`、`swap_retractions` 与消融对照。
- **`A5`（响应 RG8b 条件对齐质疑：全拍覆盖率 + 冻结策略真实闭环击球率）**：
  - 在 `32×18` 与 `64×36` 上除报告原有条件对齐率外，同时报告覆盖率（评测帧 / 有效对齐帧、评测帧 / 总帧）以及**冻结 `16×9` `RelGraph`（`learn = false`）实际接管球拍动作的闭环击球率 `cl_r2_32` / `cl_r2_64`**（与随机球拍对照）。

---

## 3. 竞争假说与诚实裁决口径

- **`H_A`（核心在线学习贡献成立）**：
  - `A1` 在严格 `1-shot frozen (learn=false)` 下 `RelGraph` 显著高于 `FlatConcat` 与 `Random`（均值 `>= +6.0` 且 `>= 9/12` 种子胜出）；
  - `C1` 严格竞争门禁上线后，`RG10a` / `RG10b` 在 `t_auth` 真正通过竞争自发成熟后仍显著高于同观测预算消融臂；
  - `RG5` 全部 6 项在加固断言与修复时序后仍维持双模式 `12/12` 满通。
- **`H_B`（前端推移先验或过程式 BFS 主导 RG10b）**：
  - 在 `A2` 中，`no_push_prior` 或 `no_orbit_bfs` 相对 `full_strict` 出现大幅坍塌（例如跌至接近 `ablation_same_pairs`），证明 `RG10b` 的高清关高度依赖该特定先验/搜索器，后续必须如实归因并作为减法重构靶点。
- **`H_C`（严格发育门导致冷启动吞吐受限）**：
  - 去除 `tool_gate` 零权限旁路后，`RG10a` / `RG10b` 因 5 次以上自发竞争推动耗时更长而清关数明显下降；此为有价值的发育代价实证，**绝不为了拉高分数重新加回旁路**。

---

## 4. 验收与封存流程

1. 确诊前验证：`git diff --check`、`RUSTFLAGS="-D warnings" cargo test --workspace --offline -j 2 -- --test-threads=1`、`RUSTFLAGS="-D warnings" cargo build --release --offline -j 2 -p isla-bench`、`./target/release/isla-bench verify`。
2. 严格一次性运行（全新未见种子 `9840..=9851`）：
   - `./target/release/isla-bench relgraph --threads 6 --out docs/audit-cleanup-v1-relgraph.json`
   - `./target/release/isla-bench audit --threads 6 --out docs/audit-cleanup-v1-results.json`
3. 核对两份 JSON 的 SHA-256，编写零粉饰报告 `docs/audit-cleanup-v1-results-zh.md`（禁止用舍入小分母算倍数、禁止误称“历史新高”、逐条对照本预注册核验无偏离），提交并打标签 `audit-cleanup-v1`（严禁 `git push`）。
