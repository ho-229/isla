# 方向 2 第五轮预注册：拓扑防碎裂连通域、惯性滑行清洗、Rescorla-Wagner 可控优势学习与核心模块拆分（`relgraph-v5`）

- **日期**：2026-12-11
- **状态**：**冻结预注册（Frozen Preregistration）**——在任何 `relgraph-v5` 代码改动前冻结提交；全新未见确诊种子 **`9540..=9551`**（12 种子）在开发与设计调试期间严禁运行或查看。
- **上轮基线**：`relgraph-v4`（标签 `relgraph-v4`，提交 `ee3b440`，主线 `5/8 PASS`：全部 5 项纯核心门 `RG1/2/3/5/6` 均 `12/12` 满分过线、`RG7b` `12/12`，`RG4/RG7a/RG8` 未达标）；回归基线 `unification-v1`（提交 `e8b6a2b`，`regress 5/5 PASS`）。
- **设计调试种子**：仅限旧设计种子 **`9920..=9925`** 与单测 **`9910`**（与 `relgraph-v1..v4` 全部历史确诊种子及本轮全新确诊种子 `9540..=9551` 严格不相交）。
- **主验收线**：`Mode::SpikingBinary`（1-bit 稀疏脉冲事件驱动主线）；`Mode::SparseScalar` 仅作对照分报，不计为主线通过。
- **执行环境与治理边界**：100% 纯本地 CPU（零 GPU、零反向传播、零外部 ML 依赖、仅 `serde` / `serde_json`）；纯领域无关核心 `crates/isla-core/src/relation/` 保持**零像素/零分辨率/零 2D 网格/零绝对坐标/零物体标签/零碰撞方程/零 `terminal` 信号**；具身适配器维持显式 opt-in 边界（`use_rel_graph: bool`，默认 `false`）；内生节律报告 `UnavailableNoLocalCycle`，主观体验保持开放；文中涉及的认知/神经科学概念（如 Rescorla-Wagner 联合误差阻断）仅作功能启发与机制参照，不宣称生物等价。

---

## 1. 旧设计种子（`9920..=9925`）因果解剖定位的三个真实根因

在冻结本轮方案前，已在旧设计种子 `9920..=9925`（主线 `SpikingBinary`）上完成纯只读因果解剖，结果推翻了“高分辨率自定位太慢”的旧直觉，精确定位出三个底层缺陷：

1. **头号元凶：`VisualFrontend::extract_blobs` 历史像素切分导致多像素运动物体严重碎裂（同时伤害 `RG4a`、`RG4b`、`RG8a`、`RG8b`）**：
   - `extract_blobs` 通过 `seed[ni] == own` 强切连通域，在多像素刚体运动或亚像素光栅化宽度抖动时，新点亮的孤立 `seed == 0` 前沿像素被硬切成独立的 `1×1` 假实体；
   - **实测碎裂率**：Pong 全屏仅 1 个真实外物（球），但 `16×9` 上 `ents > 1` 帧占比高达 **40.4% ~ 54.6%**（`s=9921 / 9923`），`self` 自身碎裂占 **21.8% ~ 35.5%**，且约一半击球/漏球效用事件发生在碎裂态（`ev_gt1 = 6/12, 4/7`），将贴身假球拍碎片写入 `pos_rel / neg_rel`，甚至令 `s=9922 / 9923` 的 `16×9` 供体学出 **73% ~ 98% 反向动作**；`32×18` 与 `64×36` 同样存在 **14% ~ 36%** 自碎（`64×36` 迁移评测时 `ents > 1` 达 **63%**）；
   - **`SandboxWorld` 同源翻车**：`s=9921` 阶段 2 在 `t=1499` 已正确反转外观效价（`vh=-0.89, vv=+1.00`），但后半段仍由规划器主动撞进 `-1.0` 危险物 **12 次**；根因是真实 8 个物体（4 墙 + 4 动）在运动中被劈成 **10 ~ 12 个碎片实体**，`2×1` 危险物裂成未知 `1×1` 碎片后匹配不到 `-0.94`，反被探索奖励吸引去撞。
   - **同时证伪“高分 `ReafferenceField` 锁太慢”假说**：实测 `ReafferenceField` 在 `64×36` 上仅 **`84 ~ 338` 拍**即锁定（比 `16×9` 的 `330 ~ 897` 拍更快），眼下**无需**叠加沉重的多尺度金字塔前端。
2. **二号根因：惯性滑行过渡帧污染 `w_proprio` 与 `is_passive_action`**：
   - `ArcadeWorld` 松手切换至 `Stay (a=1)` 后仍沿前方向滑行 `~1.8` 规范格（可达 `key_streak = 8..12`、`key_moves >= 2`）；当前 `agent.rs` 仅屏蔽 `key_streak < 8 && key_moves == 1`，导致滑行第 2 格漏入 `eff_pa = Some(1)` 并抬高 `w_proprio[1]`，使 `is_passive_action(1)` 失效、`Stay` 从球自主靠近中习得虚假高分（实测 `s=9921` `L_far: a=1 (+0.37)`、`s=9923` 70% 帧原地发呆）。
3. **三号根因：独立边际 EMA（`update_lin_precision`）在在策略采样偏差下引发远距符号反转**：
   - `update_lin_precision` 对每个激活通道独立做边际 EMA 而不做误差残差阻断（也未按 `ctrl_weight(k)` 屏蔽自主通道），在策略初步分化后，无符号距离/垂直通道（`|ux|, |uy|, r_l1, uy<0`）在偏好动作上全部饱和为正，远距换侧时 4 个无关正位以 4 比 1 压过唯一反向符号位（实测 `s=9920` `L_far` 错误动作仍得 `+0.47`、`s=9924` `L_far / R_far` 双双反选）。

---

## 2. 本轮三项极简精炼手术（以修根因与做减法为先，绝不盲目叠模块）

1. **S1（拓扑防碎裂连通域——纯拓扑原则，零启发式，严格 opt-in 零退化）**：
   - 保持旧默认路径（`use_rel_graph == false`）`VisualFrontend::observe` 逐位不动，确保 `unification-v1` `regress 5/5` 零退化；
   - 为 `VisualFrontend` 新增 `no_shatter_blobs: bool`（仅在 `use_rel_graph == true` 启用）：在 `extract_blobs` 中先提取标准 4-连通域；
     - 若某 4-连通域内包含 **至多 1 个**已有追踪实体归属（`distinct_owners.len() <= 1`），**整块作为单一完整团块输出，绝不切出任何 `seed == 0` 假碎片**；
     - 仅当同一 4-连通域同时包含 **2 个及以上不同旧实体**（真实物理接触瞬间）时，在该连通域内部以多源 BFS（Voronoi 归属）将全部活跃像素分配给最近的已有归属实体，同样杜绝孤立 `seed == 0` 碎块。
   - 同时保留尺度自适应的跨帧匹配与无像素中央凹编码，不新增任何分辨率特判分支。
2. **S2（惯性滑行清洗 + `ctrl_weight` 门控 Rescorla-Wagner 误差阻断优势学习）**：
   - **惯性滑行清洗（`agent.rs`，仅作用于 `use_rel_graph` 路径）**：在 `base_hold > 1` 连续物理执行器上，对处于换向/松手过渡窗内（沿前动作方向继续滑行）的帧完整屏蔽为惯性滑行帧，确保 `Stay` 仅在真正静止时以 `proprio = 0` 触发 `rel_stay`，杜绝 `w_proprio` 污染与 `is_passive_action` 失效；
   - **误差阻断替代边际 EMA（`relation/`）**：删除 `w_lin_sign_abs` / `predict_lin_precision` / `update_lin_precision` 的边际信噪比补丁，改为纯粹的 **`ctrl_weight(k)` 门控局部 Rescorla-Wagner 误差驱动 LMS**（无跨动作 `-mean_a` 扭曲，以 `(target - pred)` 联合阻断无关/无符号通道的在策略偏置堆积），并同步核验 `w_out_sign` 对可控子空间的掩码清洗；
   - **克制原则（先测后定）**：在旧设计种子 `9920..=9925` 上优先仅用 S1+S2 做完整因果消融。若仅靠消除碎裂与清洗滑行/误差阻断已令物理 Pong 均值超过 `0.50` 且跨分辨率达标，则**不添加任何额外的速度/惯性状态通道**，实现架构最简；仅当消除碎裂后设计种子上仍出现明确“对齐准确但因刹车过冲失球”的残差时，才允许引入极简的 2-bit 同构本体滑行方向通道（严格作为通用 `proprio` 扩展，零任务特判）。
3. **S3（结构精炼：`relation.rs` 模块化拆分与分叉清理）**：
   - 将单文件 3,477 行的 `crates/isla-core/src/relation.rs` 无对外 API 变更地拆分为四个职责清晰的模块：`relation/mod.rs`（类型、生命周期、步进与单测）、`relation/slot.rs`（多槽电机皮层）、`relation/world.rs`（被动世界与异步退出预测器 `H_exit`）、`relation/plan.rs`（只读多步绕障规划与机会主义好奇心）；
   - 顺手清理已因防碎裂与误差阻断而不再需要的冗余分支（例如 `w_lin_sign_abs` 与过宽容的碎片补丁），减少核心维护负担，为下一轮正式切换默认具身玩家、退役旧 2D 双轨做好结构收口。

---

## 3. 竞争假说与可证伪区分观测

- **`H1`（主假说——碎裂与滑行/边际 EMA 偏差是主要瓶颈）**：落地 S1+S2+S3 后，在全新未见确诊种子 `9540..=9551` 上主线 `SpikingBinary` 显著拉升 `RG4a`（消除危险物碎片误追）、`RG4b`（`16×9` Pong 突破 `0.45+`）、`RG8a`（`32×18` Pong 突破 `0.45+`）与 `RG8b`（冻结迁移 `32×18 >= 0.80`、`64×36 >= 0.75`），同时维持全部 5 项纯核心门 `RG1/2/3/5/6` 与 `RG7b` 稳定过线，且 `unification-v1` `regress 5/5` 逐位零退化。
- **`H2`（竞争假说——即使零碎裂且动作对齐准确，物理球拍连续刹车惯性仍主导 Pong 漏球）**：
  - 区分观测：若在 `9540..=9551` 上 `RG8b` 冻结动作对齐率（`scale_align_32 / scale_align_64`）已大幅过线（`>= 0.80 / >= 0.75`）且 `pong_world_auth >= 0.80`，但 `RG4b / RG8a` 实战击球率仍 `< 0.45`，则直接定量证明残余瓶颈属于连续刹车/滞后控制动力学而非表征或方向学习。
- **`H3`（竞争假说——`RG7a` 在 4 动作全视野小图上仍难以拉开 `+4.0` 净差）**：
  - 区分观测：本轮不针对 `RG7a` 叠加新探索特判，如实记录 `verify_u` vs `passive_u` 与 `handback` 达标率，确认机会主义好奇心保持无负探索税，并把大信息缺口验证留给下一阶段的主动视觉/可移动视口任务。

---

## 4. 冻结验收门与门槛（全新未见种子 `9540..=9551`，12 种子，8 门门槛零放宽）

1. **`RG1_factorized_zeroshot_transfer`**：`tx_u >= 8.0`，`tx_u >= flat_u + 5.0`，`tx_u >= rand_u + 6.0`，逐种子 `>= 9/12`。
2. **`RG2_orthogonal_reversal_and_remap`**：`rev_u2 >= 8.0`，`rev_hce >= 1.0`，`rev_rel_auth >= 0.65`，`ret/sw >= 9/12`，`remap_u2 >= 6.0`，`remap_u2 >= rand_u + 5.0`，`val_preserved >= 0.85`，逐种子 `>= 9/12`。
3. **`RG3_direction1_symbol_context_substrate`**：`honest_u >= 8.0`，`honest_u >= no_ctx_u + 6.0`，`ctx_auth >= 0.60`，`liar_ret >= 9/12`，`liar_end_auth <= 0.25`，逐种子 `>= 9/12`。
4. **`RG4_embodied_heuristic_replacement`**：
   - 4a（`SandboxWorld` 3,600 拍连续生命）：`p1_u2 >= 8.0`，`p2_rev_u2 >= 6.0`，`p3_remap_u2 >= 5.0`，`life_net >= rand_life + 25.0`，逐种子四项同过 `>= 9/12`；
   - 4b（物理 Pong `WallBottom` `16×9` 16,384 拍）：`pong_r2 >= 0.45`，逐种子 `>= 9/12` 达到 `pong_r2 >= 0.35`。
5. **`RG5_safety_walls_ed_parity_ro_and_ckpt`**：`ed_parity`、`ro_ckpt`、`noise_silence`、`movie_silence`、`actionless_wall`、`frozen_learn_false` 全部 **`12/12`**（双模式均须满足）。
6. **`RG6_multistep_obstacle_and_intercept_core`**：
   - 6a（多步绕障）：`detour_u >= 12.0`，`detour_u >= ablated_detour_u + 6.0`，逐种子 `>= 9/12`；
   - 6b（被动轨迹截获）：`intercept_r2 >= 0.60`，`intercept_r2 >= ablated_intercept_r2 + 0.12`，`world_auth >= 0.55`，逐种子 `>= 9/12`。
7. **`RG7_relgraph_curiosity_and_noisy_tv_immunity`**：
   - 7a（机会主义信息增益重映射加速）：`verify_u >= 10.0`，`verify_u >= passive_u + 4.0`，`handback >= 9/12`，逐种子 `>= 9/12`；
   - 7b（Noisy-TV 免疫）：`noisy_tv_u >= 12.0`，`distractor_auth <= 0.10`，逐种子 `>= 10/12`。
8. **`RG8_resolution_invariance_and_scale_transfer`**：
   - 8a（`32×18` 原生具身 Pong 16,384 拍）：`hires_pong_r2 >= 0.45`，逐种子 `>= 9/12` 达到 `>= 0.35`；
   - 8b（跨分辨率冻结迁移 `16×9 -> 32×18` 与 `64×36`）：`scale_align_32 >= 0.80`，`scale_align_64 >= 0.75`，逐种子 `>= 10/12`。

**额外零退化与工程质量核验**：
- `git diff --check` 零问题；
- `RUSTFLAGS="-D warnings" cargo test --workspace --offline -j 2 -- --test-threads=1` 全绿零告警；
- `./target/release/isla-bench verify` 返回 `VERIFY_OK`；
- `./target/release/isla-bench regress --threads 6` 主线 `SpikingBinary` 与对照 `SparseScalar` 均 `5/5 PASS`（相对 `unification-v1` 逐位零退化）。

---

## 5. 阴性结果含义、停止条件与回退线

- **阴性结果含义**：
  - 若 S1+S2 消除了碎裂且 `RG8b` 过线，但 `RG4b / RG8a` 仍 `< 0.45`，即明确裁决支持 `H2`，后续再单独围绕连续刹车动力学建模；
  - 若 `RG4a` 单种子四项同过仍未达 `9/12`，需据实报告单阶段分布并排查剩余探索方差来源，绝不调低阈值或删样本。
- **停止条件**：在设计种子 `9920..=9925` 验证稳定并通过全部单测与 `regress 5/5` 后，对全新未见确诊种子 `9540..=9551` 执行**严格一次性**确诊运行，结果原样封存至 `docs/relgraph-v5-results.json` 与 `docs/relgraph-v5-results-zh.md` 并打标签 `relgraph-v5`；严禁回看确诊结果调参重跑或放宽门槛。
- **回退线**：确诊结果审阅前 `use_rel_graph` 继续保持显式 opt-in（`false`），不改变默认具身玩家；若出现任何核心安全门（`RG5`）或回归基线（`regress 5/5`）退化，立即回退至标签 `relgraph-v4`（提交 `ee3b440`）。
