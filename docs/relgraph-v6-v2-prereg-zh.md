# 方向 2 第六轮收口预注册：`relgraph-v6-v2`（纯 `RelGraph` 尾部缺陷收口：单侧正交阻挡、无信号角落锁定与平台逃逸绕行）

- **日期**：2026-12-11
- **基线提交**：
  - 上轮确诊提交：`relgraph-v6`（commit `9dc89cb`，种子 `9640..=9651`）
  - 生产回退基线：`pure-relgraph-v1`（commit `ceddefa`）
- **全新未见确诊种子**：**`9740..=9751`**（12 颗全新种子，与 `9540..=9551`、`9640..=9651` 及所有开发/设计种子 `9900..=9999` 严格互斥；确诊前不得运行或回看）
- **主验收线**：`Mode::SpikingBinary`（1-bit 稀疏脉冲事件驱动主线）；`Mode::SparseScalar` 仅作对照分报，不计为主线通过
- **工程与学习边界**：100% 纯本地 CPU、零 GPU、零反向传播、零 `Planner2D`、零 `ContactToolTracker`、`isla-core` 零 2D 坐标/像素/网格/物体标签、`serde` / `serde_json` 为唯一外部依赖；内生节律报告 `UnavailableNoLocalCycle`。所有 10 项门控门槛与 `relgraph-v6` **完全冻结一致，不放松任何一项门槛**。

---

## 1. 对已查看基线（`relgraph-v6` 种子 `9640..=9651`）的事后因果诊断

以下定位严格基于已封存基线 `relgraph-v6`（[relgraph-v6-results.json](relgraph-v6-results.json)）的失败轨迹，标为事后分析（Post-Hoc），不作未见确认：

1. **尾部缺口 1（`RG6a` `8/12` 差 1 颗，失败种子 `9644/9648/9650/9651`）——单侧 `vanish_rel` 下的正交接触漏检**：
   - 对照实测显示 `use_subgoal=true` 与 `use_subgoal=false` 在这 4 颗种子上逐位相同（`net=0, 2, 0, 3`），说明并非 M1 引入的退化，而是 `pure-relgraph-v1` 的潜在冷启动边界。
   - 失败轨迹的完整因果链：4 颗失败种子在前 120 步随机期内仅发生 2–4 次纵向拾取（`dx==0, dy=+1`），导致 `vanish_rel` 呈现单侧偏置（仅 `dx==0, dy>0, d==1, |dy|==1` 为 1）。当智能体随后横向撞击墙面（`dx=+1, dy=0, d==1, |dx|==1`）时，仅共享 1 个稀缺接触位 `d==1`，使 `event_score = 1.00 / 3.46 = 0.289 < 0.40`（`std_contact` 门槛），且 `has_contact_peak_bits` 因 `bg[dx==0]==0.00` 误将单侧轴位视为必选峰位，导致 `cands` 为空 -> `w_block(dx=+1, RIGHT)` 恒为 `0.00` -> `p_blk1[RIGHT] < 0.35` -> Depth-2/3 绕障规划与 `wm_plan` 从未激活。
2. **尾部缺口 2（`RG9a` `8/12` 差 1 颗，失败种子 `9641/9645/9646/9651`，及 `RG6a` 后期）——`wm_inhibit` 伪造分数极差引发的角落死锁**：
   - 因果链：当仅经历 1–2 次单侧拾取时，未访问远端象限的原始效用分数近乎平坦（如 `[-0.01, -0.02, 0.00, -0.01]`，`raw_mx <= 0.02`）。此时任意一次撞边界使 `wm_inhibit[a]` 扣减 `-0.64`，造成最终 `scores` 极差 `mx - mn = 0.65 >> 0.015`，骗过 `plan.rs` 的弃权检查 `if mx - mn <= 0.015 { return Ok(None); }`。于是 `query_plan` 持续返回 `Some(best_action)` 而从不退回探索，智能体被锁定在远端角落往复 400+ 步；在 `9646/9651` 上还导致 `wm_evt_ttl=96` 超时误将真钥匙写入 `subgoal_mem = -0.20`。
3. **尾部缺口 3（`RG10b` 主线 `8/12` 差 1 颗，失败种子 `9644/9646/9647/9650`）——非点状实体多格平台在 `H_act` 绕行搜索中的 `rn == rc` 剪枝 + 首次推动无先验排序**：
   - 因果链 A（`9644/9647/9650`）：在 `2×1` 像素箱上方两格 `(bx, by-1)` 与 `(bx+1, by-1)` 编码为相同的 25-bit 关系 `[1, 5, 6, 18]`（`|ux|=0.5 <= 0.55`），使 `H_act` 对横向移动学到混合分布（实测 `9650`: `act=3` 输出 `bit 0=0.37, bit 1=0.61, bit 6=0.61, bit 8=0.21, bit 11=0.33`，`50%` 留在平台内、`50%` 离开平台）。固定 `0.50` 阈值将其压回 `rn == rc`，被 `indirect.rs` 绕行 BFS 剪枝，导致 `goal_path = None` 无法绕到对侧推箱，陷入长达 1200 步的无效来回推拉并最终污染 `w_lin_adv`。
   - 因果链 B（`9646`）：首次推箱（`vanish_events == 0`）时，远端静止 `1×2` 目标柱在 `self` 纵向移动 1 格时恰保持 `|uy| = 0.5 <= 0.55` 关系不变且与移动的箱子间 `pair_rel` 发生变化，在缺乏接触稀缺度先验时抢占了 Push #1 并污染 `push_pose[DOWN]`，随后在 `t=172` 用被污染的 `push_pose[DOWN]` 反向证伪了真箱子（`box_t -> -0.60`）。

---

## 2. 本轮联合干预设计（3 项纯领域无关机制修复）

### 修复 F1：单侧 `vanish_rel` 下的纯关系正交阻挡识别（`mod.rs` + `plan.rs` + `world.rs`）
- **机制**：
  1. 在 `world.rs` 增加纯统计稀缺接触位判定 `matches_rare_contact_bit(&self, rel)`：只要 `rel` 激活了至少一个高提升稀有接触位（`vanish_rel[k] >= 0.85 && bg_rel[k] < 0.25 && (vanish_rel[k] - bg_rel[k]) >= 0.70`），即视为潜在正交接触候选（零硬编码位索引）。
  2. 在 `mod.rs` 实体阻挡归因中，当 `self_stalled && !wm_active && self.vanish_events >= 1` 时，若 `ev >= 0.20` 且 `matches_rare_contact_bit(&pe.rel)` 且 `H_act` 在该动作下未见过该关系自由移动（`r1_pred == pe.rel`），允许该实体进入阻挡候选；并在候选打分中优先非移动/已知实体阻挡物（同时收紧对已知正效用实体 `plain_content_val >= 0.25` 的保护，仅在 `wm_active` 或 `adv_toward >= 0.25 && has_contact_peak_bits` 时才允许覆盖）。
  3. 在 `plan.rs` 中将 `prox_g` 分母由 `0.30` 放宽至 `0.22`（`ev = 0.0` 的远距障碍仍为 `0.0`，单侧正交接触 `ev ≈ 0.25..0.29` 获得完整 `1.0` 阻挡权重）。
- **合法性与稳定条件**：仅在 `self_stalled` 实际发生后更新 `w_block`，所有自由移动步骤仍按原有机制清零非阻挡关系的 `w_block`；不影响无动作/白噪/电影安全墙（`RG5`）。

### 修复 F2：区分原始效用梯度与 `wm_inhibit` 的诚实弃权 + 未成熟子目标超时保护（`plan.rs` + `indirect.rs`）
- **机制**：
  1. 在 `plan.rs` 中分别记录未扣除 `wm_inhibit` 前的原始效用极值 `(raw_mx, raw_mn)`；当未激活 Depth-2 绕障、非 Pong 符号对齐模式且主动查证未主导（`!used_d2 && !has_sg && beta < 0.05`）时，若原始效用几乎平坦（`raw_mx - raw_mn <= 0.020`），或持续饥饿（`ticks_since_pos >= 25`）且没有任何动作提供正向效用（`raw_mx <= 0.025`）且无近距离惩罚需规避（`sum_neg_per_a` 均 `> -0.10`），则 `query_plan` 诚实返回 `Ok(None)`，交还探索而非由 `wm_inhibit` 伪造角落往复策略。
  2. 在 `indirect.rs` 中，`wm_evt_ttl` 超时仅在至少已获 `>= 2` 次终态正效用（`vanish_pos_events >= 2`）且运动导航成熟后才对 `subgoal_mem` 写入负向超时惩罚；真正钥匙失效/互换仍由撞门反证（`update_subgoal_on_stall`）即时撤回。

### 修复 F3：绕行想象平台逃逸转移 + 首次推箱接触稀缺度排序（`indirect.rs`）
- **机制**：
  1. 在 `indirect.rs` 的只读绕箱 BFS 规划器内部使用 `imagine_orbit_step_rel`：先调用 `imagine_step_rel`；仅当非被动动作的常规 `0.50` 阈值停留在同一状态（`out == rel`）且预测概率相对 `rel` 存在显著单向逃逸信号（`max_k |p[k] - rel[k]| >= 0.22`）时，按平台逃逸阈值（`rel[k]==0 && p[k]>=0.20 -> 1`，`rel[k]==1 && p[k]<=0.78 -> 0`）提取离开该平台的关系态，从而使任何跨多格宽度的实体在纯关系空间内都可完整规划反侧绕行。常规 `imagine_step_rel` 保持不变，零副作用。
  2. 在 `update_indirect_tool_step` 首次推箱候选打分 `cand_sc` 中加入纯背景信息稀缺度项（`tick >= 10` 时，`mean(1.0 - bg_rel[k])` over active bits of `pe_a.rel`，系数 `1.2`），使处于稀有接触关系的真实被推工具自然排在远端常见距离分箱的静止地标之前；同时限制 `pm_fail` 单次证伪 `tool_mem` 仅在早期冷启动总推动次数 `<= 3` 时生效，避免单一污染姿态抹杀已跨多方向确认的真实工具。

---

## 3. 竞争假说与可证伪观测

- **`H1`（主假说：三项尾部根因确为主要瓶颈）**：在全新未见种子 `9740..=9751` 上，主线 `Mode::SpikingBinary` 保持 `RG1/RG2/RG3/RG5` 全部 `PASS`（且 `RG5` 全部 6 项 `12/12`、`RG4b` / `RG6b` / `RG7b` 不退化），并使 **`RG6`、`RG9`、`RG10` 三项门在主线上全部转为 `PASS`**（即主线至少 **`7/10 PASS`：`RG1/2/3/5/6/9/10`**）。
- **`H2`（部分修复/脉冲量化瓶颈假说）**：`RG6` 与 `RG9` 主线 `PASS`，但 `RG10b` 在 1-bit `SpikingBinary` 下因 2D 像素推箱高频噪声或 `w_lin_adv` 漂移仍低于 `9/12`（而 `SparseScalar` 通过 `RG10`），说明除平台绕行外仍存在 1-bit 脉冲表示或推向持续性瓶颈。
- **`H3`（干扰/回归假说）**：放宽正交接触阻挡或原始效用弃权阈值导致误标食物为固体、降低 `RG1/2/3` 收益、或破坏 `RG5` / `RG10a` 墙误认与刚体/钉死反证。

---

## 4. 验收标准、停止条件与回退线

1. **确诊前必过门**：
   - `git diff --check` 干净；
   - `RUSTFLAGS="-D warnings" cargo test --workspace --offline -j 2 -- --test-threads=1` 全绿零告警；
   - `RUSTFLAGS="-D warnings" cargo build --release --offline -j 2 -p isla-bench` 零告警；
   - `./target/release/isla-bench verify` 输出 `VERIFY_OK`。
   - 仅可在开发种子（如 `9920..=9925`）和已查看历史种子上核对机制行为，**严禁在确诊前以任何方式运行 `9740..=9751`**。
2. **严格一次性确诊**：
   - 将 `crates/isla-bench/src/relgraph.rs` 种子更新为 `9740..=9751`，仅运行一次：
     `./target/release/isla-bench relgraph --threads 6 --out docs/relgraph-v6-v2-results.json`
   - 计算 SHA-256，原样封存 [relgraph-v6-v2-results.json](relgraph-v6-v2-results.json) 与 [relgraph-v6-v2-results-zh.md](relgraph-v6-v2-results-zh.md)，**确诊后禁止回看改代码或重跑**。
3. **停止条件与回退线**：
   - 若 `RG5` 任一安全红线 `< 12/12`，或 `RG1/RG2/RG3` 任一门由 `PASS` 转为 `FAIL`，立即触发回退，保持 `pure-relgraph-v1`（`ceddefa`）为稳定基线并如实记录阴性结果。
   - 若 `RG1/2/3/5/6/9/10` 在主线 `SpikingBinary` 上全部 `PASS`，则 `relgraph-v6-v2` 成为新的纯净单轨 `RelGraph` 稳定基线，并进入外部独立 `codex` 全量成果审计。
   - 若阴性结果出现（如仍有个别门未过线），严格按冻结结果如实报告，不改门槛、不挑种子、不重跑。
