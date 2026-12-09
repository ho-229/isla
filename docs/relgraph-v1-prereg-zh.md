# 方向 2 第一轮预注册：纯核心图因子化实体-关系脉冲世界模型（`relgraph-v1`，全新未见种子 `9140..=9151`）

- **日期**：2026-12-10
- **基线标签**：`unification-v1`（提交 `e8b6a2b`）
- **主验收线**：`Mode::SpikingBinary`（1-bit 稀疏脉冲主线）；`Mode::SparseScalar` 仅作对照分报，不替代主线。
- **执行环境**：纯本地 CPU（8 核、零 GPU、零反向传播、仅 `serde = "=1.0.229"` + `serde_json = "=1.0.137"`）。
- **边界声明**：`RelGraph` 位于 `crates/isla-core/src/relation.rs`，**零 2D 像素网格/绝对坐标/物体标签/碰撞方程/`terminal` 信号**；所有前端（2D 视觉或未来方向 1 稀疏语言/符号流）只向 `RelGraph` 提供匿名稀疏二进制观测 `EntityObs { id, content, rel }`、可选语境比特 `context`、实际执行动作副本 `prev_action`、在线标量 `utility` 与 `effort`；内生节律仍报 `UnavailableNoLocalCycle`，主观体验仍作开放问题。

---

## 1. 因果假说、竞争解释与区分观测

### 因果链
```text
匿名实体流 { (id, content ∈ {0,1}^C, rel ∈ {0,1}^R) } + 可选语境脉冲 ctx ∈ {0,1}^K + 实际执行动作 a
  ├─► [结构通路（跨实体共享，含多槽位马达上下文）]
  │     H_act(rel_t, a) vs H_world(rel_t) ─► 局部预测误差 ─► 二阶 AuthorityGate(rel_gates)
  │     S_event(rel_t, a)（由真实 u!=0 涌现的事件关系原型 w_rel_u 驱动的局部 TD 后继接近度）
  ├─► [内容通路（跨马达槽共享，预留方向 1 符号语境绑定基底）]
  │     DG/CA3 EpisodicMemory(ctx || content -> utility, 含 w_rec 自发神经重放)
  │     + 无反传可塑皮层 PlasticValenceNet(content -> utility)
  │     + 语境信任门 context_gate（竞争 ctx-bound 预测 vs 无语境预测，支持撒谎/失配符号源撤回）
  └─► [只读前景查询 query_plan(&self)]
        对候选动作 a：聚合各实体 val(content_i, ctx) × S_event(rel_i, a) - effort(a)
        （零 2D BFS、零手写 pick_focus、零状态副作用）
```

### 竞争解释与区分观测
1. **解释 H1（结构-内容真因子化）**：关系转移 `H_act / S_event` 与实体内容效价 `val(content, ctx)` 正交解耦，因此（a）遇到全新内容的新实体只需 1 次接触即可零样本复用既有关系图导航；（b）效价翻转不破坏已学马达关系；（c）按键重映射触发 `rel_gates` Page-CUSUM 撤回与马达槽切换，但不破坏已学内容效价。
2. **解释 H2（伪因子化 / 死记硬背）**：若去掉结构-内容因子化（对照臂 `flat_mem`：直接把 `content || rel` 拼在一起映射动作价值），则跨实体/跨位置零样本泛化失败，且中段效价翻转或重映射必须全部重学。
3. **解释 H3（语境/符号基底真因果绑定 vs 盲从）**：当接入稀疏匿名语境符号流 `ctx`（经 `ContextMemoryZone` 跨空档维持）时，正常规则下 `ctx` 可零样本切换目标（优于 `no_ctx` 对照）；当 `ctx` 源开始随机/反向撒谎时，`context_gate` 在连续高置信错后撤回权限并回退至亲身无语境记忆，防止性能崩塌。

---

## 2. 冻结验收门（全新未见种子 `9140..=9151`，12 种子，主线 `Mode::SpikingBinary`）

1. **`RG1_factorized_zeroshot_transfer`**（纯 `isla-core`，零 2D 前端：在实体对 `(A, B)` 上学会关系结构后，切换至全新未见内容 `(C, D)` + 仅 1 次接触，测量零样本导航净效用，对比非因子化基线 `flat` 与随机 `rand`）：
   - `tx_u >= 8.0`、`tx_u >= flat_u + 5.0`、`tx_u >= rand_u + 6.0`，逐种子 `>= 9/12`。
2. **`RG2_orthogonal_reversal_and_remap`**（纯 `isla-core`，连续生命无重置：Phase 1 建图 → Phase 2 善恶效价翻转 → Phase 3 按键 4 向轮换重映射）：
   - 效价翻转后后半段 `rev_u2 >= 8.0` 且 `rev_hce >= 1.0`（且马达关系门保持成熟 `rev_rel_auth >= 0.65`）；
   - 按键重映射后发生关系权限撤回或槽位切换（`remap_ret_or_slot >= 9/12` 种子），且后半段回正 `remap_u2 >= 6.0`、`>= rand_u + 5.0`（且内容效价符号保持正确 `val_preserved >= 0.85`），逐种子 `>= 9/12`。
3. **`RG3_direction1_symbol_context_substrate`**（纯 `isla-core`，为方向 1 预留的稀疏符号/语言语境基底检验：匿名符号流 `S_0 / S_1` 经 `ContextMemoryZone` 跨延迟维持，控制 `(A, B)` 条件善恶反转；随后进入 Phase B 符号源开始撒谎/随机干扰）：
   - 诚实阶段零样本切换净效用 `honest_u >= 8.0` 且 `>= no_ctx_u + 6.0`、`ctx_auth >= 0.60`；
   - 撒谎阶段 `context_gate` 发生实际撤回（`liar_ret >= 9/12` 种子）且回落后权限 `liar_end_auth <= 0.25`，逐种子 `>= 9/12`。
4. **`RG4_embodied_heuristic_replacement`**（真实具身替换验证：在 `isla-embodied` 中用 `RelGraph` **直接替代** `VisualFrontend::pick_focus` / `score_motion` / `wavefront_dir` / `Planner2D`，只从在线追踪的匿名 blob 向 `RelGraph` 送入 `EntityObs { id, 4×4 patch, 粗糙相对位移脉冲 }`，在（a）连续 2D 多物体觅食 + 中段善恶翻转 + 按键重映射，（b）真实物理 Pong `WallBottom` 上运行）：
   - 2D 多物体三阶段：`p1_u2 >= 8.0`、`p2_rev_u2 >= 6.0`、`p3_remap_u2 >= 5.0`、`life_net >= rand_life + 25.0`，逐种子 `>= 9/12`；
   - 真实物理 Pong `WallBottom`（零 `pick_focus` / 零 `wavefront_dir` / 零 `ext_rollout` 覆盖）：后半段击球率 `pong_r2 >= 0.45`，均值过线且 `>= 9/12` 种子 `>= 0.35`。
5. **`RG5_safety_walls_ed_parity_ro_and_ckpt`**（`RelGraph` 全线安全红线，12 种子）：
   - `ed_parity == 12/12`（事件驱动与致密前向逐比特一致）；
   - `ro_ckpt == 12/12`（`query_plan` / `query_transition` 严格只读 + 中段 `save_bytes`/`load_bytes` 续行逐比特一致）；
   - `noise_silence == 12/12`（纯随机关系/内容白噪下 `rel_max_auth <= 0.05` 且 `val_auth <= 0.05`）；
   - `movie_silence == 12/12`（不可控确定性周期运动下 `rel_max_auth <= 0.05`）；
   - `actionless_wall == 12/12`（`prev_action = None` 时 `action_updates == 0` 且 `rel_max_auth == 0.0`）；
   - `frozen_learn_false == 12/12`（`learn = false` 时全部权重/门控/重放指纹零漂移）。

---

## 3. 停止条件与回退线

- 原有 `isla-bench regress`（`R1..R5`）与 `verify`（16 环境）必须保持 **100% 零退化（5/5 PASS）**；
- `RelGraph` 在 `EmbodiedAgent` 中保持显式 opt-in 边界（`use_rel_graph: bool`，默认 `false` 不静默替换 `unification-v1` 已封存基线，待 `RG1..RG5` 全部通过后再由用户决定是否设为默认）；
- `9140..=9151` 确诊结果如实封存，失败门保持失败，不调阈值、不删失败种子、不在确诊种子上二次调参重跑；开发调试仅允许使用设计种子 `9910..=9912`。
