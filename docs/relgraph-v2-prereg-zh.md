# 方向 2 第二轮预注册：多步实体阻挡规划、被动轨迹外推与主动好奇心合流（`relgraph-v2`，全新未见种子 `9240..=9251`）

- **日期**：2026-12-10
- **基线标签**：`relgraph-v1`（提交 `7d699a8`，`RG1/RG2/RG3/RG5` PASS，`RG4` FAIL）；回归基线 `unification-v1`（提交 `e8b6a2b`，`regress 5/5 PASS`）。
- **主验收线**：`Mode::SpikingBinary`（1-bit 稀疏脉冲主线）；`Mode::SparseScalar` 仅作对照分报，不替代主线。
- **执行环境**：100% 纯本地 CPU（8 核、6 线程评测、零 GPU、零反向传播、仅 `serde = "=1.0.229"` + `serde_json = "=1.0.137"`）。
- **边界声明**：所有新增世界模型、多步想象、阻挡学习、被动轨迹外推与主动好奇心机制均严格位于纯核心 `crates/isla-core/src/relation.rs`（**零 2D 网格/绝对坐标/物体标签/碰撞方程/`terminal` 信号**）；具身适配器保持显式 opt-in 边界（`use_rel_graph: bool`，默认 `false`），开启时彻底绕过 `Planner2D`、`VisualFrontend::pick_focus`、`score_motion`、`wavefront_dir` 与 `ext_rollout`；内生节律仍报告 `UnavailableNoLocalCycle`，主观体验仍作开放问题。

---

## 1. 因果链、竞争解释与受控消融设计

`relgraph-v1` 在纯核心四项门（`RG1/RG2/RG3/RG5`）全线过线，但在具身全量替换 `RG4` 上如实失败（2D 三阶段 `life=+39.9`、`p3=+4.92`、逐种子四项同过仅 `1/12`；Pong `pong_r2=0.325`）。本轮联合引入三项相互依赖的纯核心机制，并通过同期受控消融（`RG6`/`RG7`）与端到端具身门（`RG4`）共同检验：

```text
匿名实体流 { (id, content, rel_t) } + 可选语境 ctx + 可选本体流 proprio + 实际执行动作 a_t + 在线 utility / effort
  ├─► [1. 跨实体阻挡学习 + 多步关系想象规划（深度 D=2..3，零 2D BFS）]
  │     实际动作停滞事件 (pe_rel_i, a) -> stalled ─► 局部阻挡模型 P_block(content_i, rel_i, a)
  │     只读多步前向推演：对候选序列 (a_1, a_2) 同步用 H_act 推演全体实体关系，
  │     屏蔽预测阻挡/碰撞负效价的一步，选出能绕开阻挡物并在下一拍释放正增益的路径。
  ├─► [2. 自主轨迹趋势与被动前向推演 H_world + 有符号资格迹 V_signed]
  │     仅从实体自身连续关系差分 (onset, offset) 提取纯二进制趋势脉冲 trend_t，
  │     训练被动轨迹转移 H_world(r_t || trend_t) -> r_{t+1} 并以 world_gate 竞争静态持续基线；
  │     当且仅当 world_gate 成熟时，query_plan 沿 H_world 只读外推 H 步预测未来截获关系 r_{t+H}^{world}；
  │     同时为 V_signed(rel) 引入跨 distinct relation 的局部资格迹，消除数千拍冷启延迟。
  └─► [3. 有限预算主动查证 + 实体级认知边界好奇心（与旧系统好奇心在 RelGraph 合流）]
        改进系统性马达重映射检测（活跃门/本体门集体坍塌触发槽位切换，不再被低频冷门距离环卡死）；
        马达不确定/重映射后启动有限预算 VerifyMotor（优先试探最少验证/分歧最大的动作，成熟后立即交还）；
        无可靠正目标或遇到低熟悉度/陈旧负记忆实体时，以多步规划主动查证一次，并受有限访问上限保护以免疫 Noisy-TV。
```

### 竞争解释与区分观测
1. **解释 H1（多步阻挡想象 + 轨迹外推 + 主动查证确有因果增益）**：
   - 去掉阻挡模型与多步推演（`ablate_multistep`）后，纯核心绕障任务显著跌落（`RG6a`）；
   - 去掉被动轨迹外推 `H_world`（`ablate_world_rollout`）后，动态自主运动目标截获率显著跌落（`RG6b`）；
   - 去掉主动马达查证（`ablate_verify`）后，按键重映射后短窗口恢复显著变慢（`RG7a`）；
   - 在闪烁随机干扰物（Noisy-TV）下，有限访问预算与零因果门控保证既不被干扰物吸住，也不泄漏虚高权限（`RG7b`）。
2. **解释 H2（参数堆砌 / 过拟合单任务）**：
   - 若增益来自针对特定种子或环境的硬编码捷径，则要么 `RG6`/`RG7` 受控消融无差异，要么 `RG5` 安全红线（白噪/电影墙/无动作/冻结/ED 等价）受损，要么 `RG4` 在全新未见种子 `9240..=9251` 的 2D 三阶段与物理 Pong 上仍无法同时过线。

---

## 2. 冻结验收门（全新未见种子 `9240..=9251`，12 种子，主线 `Mode::SpikingBinary`）

> 严格纪律：`RG1..RG5` 沿用与 `relgraph-v1` **完全相同的冻结门槛（零放宽）**，并新增 `RG6` 与 `RG7` 两项纯核心因果消融门；开发调试仅允许使用设计种子 `9910..=9912`，绝不提前触碰 `9240..=9251`。

1. **`RG1_factorized_zeroshot_transfer`**（与 v1 相同）：
   - `tx_u >= 8.0`、`>= flat_u + 5.0`、`>= rand_u + 6.0`，逐种子 `>= 9/12`。
2. **`RG2_orthogonal_reversal_and_remap`**（与 v1 相同）：
   - `rev_u2 >= 8.0`、`rev_hce >= 1.0`、`rev_rel_auth >= 0.65`、`ret/sw >= 9/12`、`remap_u2 >= 6.0`、`>= rand_u + 5.0`、`val_keep >= 0.85`，逐种子 `>= 9/12`。
3. **`RG3_direction1_symbol_context_substrate`**（与 v1 相同）：
   - `honest_u >= 8.0`、`>= no_ctx_u + 6.0`、`ctx_auth >= 0.60`、`liar_ret >= 9/12`、`liar_end_auth <= 0.25`，逐种子 `>= 9/12`。
4. **`RG4_embodied_heuristic_replacement`**（与 v1 **逐项一致，零放宽**）：
   - **4a**（`SandboxWorld` 连续 3 阶段，零 `Planner2D`/`pick_focus`/`wavefront_dir`）：`p1_u2 >= 8.0`、`p2_rev_u2 >= 6.0`、`p3_remap_u2 >= 5.0`、`life_net >= rand_life + 25.0`，逐种子四项同过 `>= 9/12`；
   - **4b**（物理 Pong `WallBottom`，零 `pick_focus`/`wavefront_dir`/`ext_rollout`）：后半段击球率均值 `pong_r2 >= 0.45` 且逐种子 `>= 9/12` 达 `>= 0.35`。
5. **`RG5_safety_walls_ed_parity_ro_and_ckpt`**（与 v1 相同）：
   - `ed_parity == 12/12`、`ro_ckpt == 12/12`、`noise_silence == 12/12`、`movie_silence == 12/12`、`actionless_wall == 12/12`、`frozen_learn_false == 12/12`。
6. **`RG6_multistep_obstacle_and_intercept_core`**（新增纯 `isla-core` 因果消融门）：
   - **6a（多步绕障）**：含静态阻挡实体的匿名关系世界，完整 `RelGraph` v2 对比禁用多步阻挡推演消融臂 `no_block`：`detour_u >= 12.0`、`>= ablated_u + 6.0`，逐种子 `>= 9/12`；
   - **6b（动态轨迹截获）**：含自主横向漂移实体的匿名非消失接触世界，完整 `RelGraph` v2 对比禁用被动轨迹外推消融臂 `no_rollout`：`intercept_r2 >= 0.60`、`>= ablated_r2 + 0.12`、`world_auth >= 0.55`，逐种子 `>= 9/12`。
7. **`RG7_relgraph_curiosity_and_noisy_tv_immunity`**（新增纯 `isla-core` 主动查证与好奇心防沉迷门）：
   - **7a（重映射主动查证加速）**：静默 4 向按键轮换后的紧凑恢复窗（250 拍），开启主动查证 `VerifyMotor` 对比被动随机 `eps` 消融臂：`verify_u >= 10.0`、`>= passive_u + 4.0`、`handbacks >= 9/12`，逐种子 `>= 9/12`；
   - **7b（Noisy-TV 干扰物免疫）**：环境中混入高频随机翻转干扰实体，学习器不得沉迷干扰物且保持高觅食净效用：`noisy_tv_u >= 12.0`、`distractor_auth <= 0.10`，逐种子 `>= 10/12`。

---

## 3. 停止条件、阴性含义与回退线

- 原有 `isla-bench verify`（16 环境）与 `regress`（`R1..R5`）必须保持 **100% 零退化（5/5 PASS）**；
- `use_rel_graph` 继续保持显式 opt-in（默认 `false`），不静默替换 `unification-v1` 默认具身玩家；
- 若 `RG6`/`RG7` 阴性，说明对应纯核心机制本身未成立，须回退或重构核心动力学而非在前端打补丁；若 `RG6`/`RG7` 过线而 `RG4` 仍阴性，则如实报告纯核心能力与 2D 连续像素物理（视觉追踪、惯性动力学）之间的具体落差，不调整 `9240..=9251` 阈值或重跑调参。
