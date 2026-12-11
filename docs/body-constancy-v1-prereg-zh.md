# 块 1（方向 B）：连续变化下的物体恒常性与跨模块边界隔离预注册：`body-constancy-v1`

- **日期**：2026-12-11
- **基线与回退线**：`epistemic-probe-v1`（commit `fd1c05a`，`RG1/2/3/5/6` 双模式 `5/10 PASS`，`RG4a = 2/12`）
- **全新未见确诊种子**：**`10140..=10151`**（12 颗全新种子，与历史确诊集 `9140..=10051` 及开发集 `9900..=9999` 严格互斥；确诊前严禁运行）
- **主验收线**：`Mode::SpikingBinary`（1-bit 稀疏脉冲）；`Mode::SparseScalar` 仅作参考对照分报；内生节律继续报告 `UnavailableNoLocalCycle`
- **纪律承诺**：
  1. 本轮只做**纯结构性边界修复（`B1`、`B2`、`B3`）**，**不微调任何性格小参**，不恢复任何零权限旁路，不降低 `RG1..RG10` 任何既有门槛；
  2. 代码实现必须与本预注册逐条严格一致；
  3. 验证通过后在 `10140..=10151` 上一次性运行 `relgraph` 封存 JSON 与 SHA-256。

---

## 1. 开发种子实证根因（`9910..=9917`，非确诊集）

在 `SandboxWorld` 三阶段连续变化（`RG4a`）中，开发种子诊断排除“眼跳/重映射丢失自体”假说（`MotionComp` 眼跳 `wrong_shift = 0`、`ReafferenceField` 90° 方向恢复准确且 `nosf = 0`），直接锁定三条真实结构漏洞：

1. **静态墙撕裂与永久碎片化（`VisualFrontend::extract_blobs`）**：
   - `self_shift` 未在常规通道禁止覆盖“全像素仍在场、未移动的其他完整轨道”，导致 `2×2` 自体掠过 `3×1` 静态墙时偶尔切下 `2×1`（与 2 像素食物同 16-bit 切片，污染 `solid_mem`）+ `1×1` 孤立碎片；且 Gestalt 共命运愈合跳过静止碎片，使墙体在余下数千拍里保持碎裂并不断制造零效用假消失。
2. **M1 子目标工作记忆越界劫持无条件觅食（`indirect.rs`）**：
   - `update_subgoal_on_utility` 无条件返回 `suppress_plain_overwrite = (u_cl > 0.0)`，一旦假碎片触发 `wm_evt`，即便吃下的是**非固体无条件食物**也会阻断 `epi_plain` 写入，直接破坏 Phase 2 好坏反转（如 `9910` 食物停在 `v=+0.09`、`9913` 停在 `v=+0.18`）；
   - `apply_subgoal_plan_modulation` 在 `wm_evt.is_active()` 时，即使场上已存在明确直接正食物（`any_direct_pos == true`），仍把所有静态墙翻成 `solids=0, eff_vals=0.55` 强行撞墙探测（如 `9916` Phase 3 后半耗掉 `173/600` 拍）。
3. **Depth-2 绕障规划器“穿毒走捷径”（`plan.rs`）**：
   - 当近邻墙体触发 Depth-2（`need_d2 == true`）时，循环只截断 `p_blk1[a1] >= 0.45`，对步 1 直接踩向 `-1.0` 毒药的动作（`sum_neg_per_a[a1] <= -0.25`）仍按 `0.45 * imm1 + 0.90 * d2_term` 展开步 2 美食收益，把致命毒药步反推为最高正分（如 `9916 t=3098` 踩毒动作获 `+0.30` 夺冠）。

---

## 2. 精确结构修复清单（全部与预注册逐条严格一致）

### B1：静态物体抗撕裂与静止碎片自愈（`crates/isla-embodied/src/frontend.rs`）
1. **`extract_blobs` 的 `self_shift` 完整物体保护**：
   - 当 `oid != 0 && oid != st.id && !pushed_ok` 时，检查 `intact_other`（该轨道 `ot.age >= 2` 且 `ot.cells` 全部仍在当前帧 `cells[oc] != 0`）；
   - 无论 `blocked_cells[ni]` 是否已标记，只要 `intact_other` 为真（即一个完整未消失、未被推动的既有物体），禁止 `self_shift` 覆盖其像素（`ok = false; break;`）。被吃掉的食物/钥匙像素已消失（不会满足全像素仍在场），被推走的箱子已由 `pushed_ok` 放行，故绝不影响正常吃食、拿钥匙与推箱。
2. **`extract_blobs` Gestalt 静止同源愈合**：
   - 在已有“同速共动碎片愈合”循环旁，对同一 4-连通分量内的相邻轨道对 `(ti, tj)`，若二者均**从未移动过**（`ti.total_moves == 0 && tj.total_moves == 0 && ti.age >= 2 && tj.age >= 2`）且均非自体（`self.self_id != Some(ti.id) && self.self_id != Some(tj.id)`），将二者合并回同一静态物体（不影响可推箱子 `total_moves >= 1` 与分开放置的钥匙/门）。

### B2：M1 子目标与无条件觅食的因果边界隔离（`crates/isla-core/src/relation/indirect.rs`）
1. **`update_subgoal_on_utility`**：
   - 仅当目标实体此前已被确认为固体屏障（`was_solid = self.entity_solid_prob(target_content) >= 0.25`，在覆盖 `solid_evt` 前读取）且 `u_cl > 0.0` 时，才返回 `suppress_plain_overwrite = true`（保护钥匙-门 `RG9` 中锁门状态不被抹除，同时允许普通非固体食物在反转时正常更新 `epi_plain`）。
2. **`apply_subgoal_plan_modulation`**：
   - 在进入 `if self.wm_evt.is_active()` 前先计算 `any_direct_pos = (0..entities.len()).any(|i| vals[i].0 >= 0.25 && vals[i].1 >= 0.20 && solids[i] < 0.25)`；
   - 仅当 `!any_direct_pos` 时，才在 `wm_evt` 激活期间对未测试固体屏障发起 `solids[ei] = 0.0; eff_vals[ei] = eff_vals[ei].max(0.55)` 的试探性解锁探测（已知条件解锁目标 `ec >= 0.20 && ev >= 0.25` 仍照常生效；钥匙-门中无直接正食物，行为 100% 保持）。

### B3：Depth-2 绕障规划器步 1 致命危险截断（`crates/isla-core/src/relation/plan.rs`）
- 在 `need_d2` 的外层 `for a1 in 0..na` 循环中，紧跟 `if p_blk1[a1] >= 0.45` 之后加入：
  ```rust
  if sum_neg_per_a[a1] <= -0.25 {
      scores[a1] = imm1[a1] - 1.25 * p_blk1[a1];
      continue;
  }
  ```
- 防止 Depth-2 将步 1 踩向已知 `-1.0` 危险物的负分按 `0.45` 稀释并被步 2 远端食物正分反超。

---

## 3. 竞争假说与诚实裁决线

- **`H_B1`（三项结构修复显著提升连续变化稳健性）**：
  - 全新未见种子 `10140..=10151` 上，主线 `SpikingBinary` 的 `RG4a` 显著高于基线 `2/12`（理想情况跨过 `>= 8/12` 拿下 `RG4 PASS`，且 `p2_rev` 与 `p3_remap` 均值大幅抬升）；
  - 同时 `RG1/2/3/5/6` 保持 `PASS`，`RG9`（钥匙-门）与 `RG10`（推箱）均无任何机制退化。
- **`H_B0`（仍有未捕获的 Phase 2/3 结构短板）**：
  - 若 `RG4a` 仍低于 `8/12` FAIL，如实报告提升幅度与剩余失败种子的准确原因，不调门槛、不微调小参，按计划推进块 2。
