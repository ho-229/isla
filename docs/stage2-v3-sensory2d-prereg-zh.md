# Stage 2 v3 预注册方案（已冻结）：`sensory_2d` 因果去混淆、残差表面连续性与毒害误归因修复

- 日期：2026-12-07
- 状态：**已冻结**（基于 Stage 2 v2 报告 [stage2-v2-results-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage2-v2-results-zh.md) `e54d69b` 与 `2940..=2951` 逐种子记录的事后诊断冻结；v1/v2 所有失败判定保持原样）
- 回退基线：commit `e54d69b`
- **核心不变量不变**：**`crates/isla-core/src/graph.rs`（879 行）保持 0 字节改动**；全 `isla-core < 2,500` 行；纯 CPU、零外部 ML/GUI 依赖；禁止 1D 轴向假设、墙面反弹方程、物体/裁判标签、simulator state 读取。
- **全新未见确认种子**：**`3040..=3051`**（12 颗；`2840..=2851` 与 `2940..=2951` 均已查看，禁止复用为确认集）。

## 1. 因果链与竞争解释（基于已查看 `2940..=2951` 事后核查）

1. **`arcade` 掉分与 `1h > 2h` / 种子方差 `0.10..0.70` / `wall-bottom 0.230`**：
   - *解释 A（主假说）*：`vision.rs` 的 `vanished_near`（`box_l1_cells <= 2`）在擦边漏球（`utility = -0.65`）时将唯一新发球赋 `valence = -0.6`，触发 `pick_focus` 跳过（`< -0.15`）；同时 `VISUAL_FEAT_DIM = 20` 塞入 14 个非本体位，在策略接管后与动作共线混淆，且未训练的 `a=1`（`p = 0.5`）在常数/焦点位产生约 `0.35` 的虚假 `w^{act}`，将 `b[0..4]` 真实位移权重稀释约 5 倍（导致 `S2B` 分槽 `0/12`）。
   - *解释 B（竞争假说）*：16,384 拍纯 CPU 预算或 `SparseGraph` 自身容量不足以驱动 `arcade` 控拍或极性切换。
   - *可区分观测*：若仅修前端（`graph.rs` 0 改动）后 `S2A` 显著抬升且 `2h >= 1h`、`S2B` 出现真实双槽分化（`full` 相对 `single_slot` 在 A2 恢复/零写入保持成立），则支持解释 A；若仍 `1h > 2h` 或 `diff_slots = 0/12`，则说明需转向 `SparseGraph` 上下文门或更强视觉速度表示（解释 B）。
2. **`grid` 后半失焦停摆（`gev` 低至 `20..47` 及 `2h = (0,0)`）与正负精度塌陷**：
   - *解释 A（主假说）*：随机预热 8 步后约 35% 种子漏测至少 1 个方向，`quantize_step < 0.35` 同时绕过阻挡惩罚与 `stall_ticks`；且 `extract_blobs` 仅按 `on_streak >= 24` 二分，导致 `agent` 贴近 `hazard` 时融合销毁其负效价、贴墙 `target` 满 24 拍后并入 `blocked` 墙体、`contains_cell` 用轴对齐包围盒误封空地。
   - *解释 B（竞争假说）*：局部波前绕障或 `valence_respawn` 规则本身在 4,096 拍内无法支撑 `net >= +15`。
   - *可区分观测*：观察 `gev` 是否恢复接近活跃步数、`S2C` 后半 `prec / net` 相对 `no_valence_respawn` 与 `local_only` 是否拉开差距，以及 `S2D` 是否在 2,048 拍/段内出现 `diff_slots >= 10/12`。

## 2. 本轮仅允许的 4 项纯 `sensory_2d` / `Agent` 改动

1. **严格质心吸收归因（修复近距离漏球毒害新球）**：
   - `valence_respawn` 仅当 `self_moved` 且存在消失轨迹 `vt` 满足质心吸收 `(vt.cx2 - self_tr.cx2).abs() + (vt.cy2 - self_tr.cy2).abs() <= 1` 时，将唯一新生轨迹赋 `0.6 * sign`。
   - 非吸收情形下，负效价（`utility < 0`）仅归因于真实像素重叠（`box_l1_cells == 0`），避免未接触的近邻或远端物体被误标为毒害体。
2. **解耦本体动作-位移 `SparseGraph` 特征（`VISUAL_FEAT_DIM: 20 → 6`）与无遮挡静止样本**：
   - 馈入 `SparseGraph` 的匿名二值向量缩减为纯本体 6-bit：`[dx<0, dx>0, dy<0, dy>0, par0, par1]`，其中 `par0 = (cx2 + cy2) & 1`、`par1 = ((cx2 >> 1) + (cy2 >> 1)) & 1`。移除 10 位 `focus` 方位/速度与 4 位墙邻接位，消除闭环共线混淆与虚假 `w^{act}` 稀释。
   - 当 `base_hold > 1` 且满足 `!self_moved && self_da == 0 && since_self_move >= 24 && key_streak >= 24 && key_streak % 24 == 0` 且沿已观测运动轴（`ever_moved_x / ever_moved_y`）未贴边/贴障时，向 `SparseGraph` 喂入 `[0, 0, 0, 0, par0, par1]`（依赖 `SparseGraph` 原有 `is_dup` 防止连续静止刷屏），令中性键预测收敛至零、未动轴 `w^{act}` 收敛至零。
3. **轻量运动输运 + 残差出生（`prev_owner`）与像素级 `blocked_cells`**：
   - 维护逐像素上一帧归属 `prev_owner: Vec<u32>`：
     - 持续亮格（`on_streak >= 2`）保留 `prev_owner`，不同非零 `prev_owner` 的像素永不合并（接触与 `on_streak == 24` 均不粘连）；
     - 新亮格（`on_streak == 1`）若 4-邻接本拍熄灭格（`offset`），继承其 `prev_owner`（1 格运动输运连续性；多候选时确定性优先最小 `id`）；
     - 否则仅当 4-邻接多像素已动轮廓（`area >= 2 && total_moves >= 1`）时吸纳亚像素光栅边缘；邻接静态或单像素轮廓时作为独立残差新生轨迹。
   - 维护逐像素障碍计数 `blocked_cells: Vec<u8>`（仅在 `!graph_uncertain`、邻格为亮且对应轨迹 `valence <= 0` 时累加；像素熄灭、`self` 踏入、或情景切换/进入 `Unknown`/暂停时清理），用精确像素归属替代包围盒 `contains_cell` 判障与判害。
   - 若所有非害轨迹均已有像素被标障，`pick_focus` 回退指向最近未撞非害亮格（覆盖第 0 拍天生贴墙目标）；`self` 踏入占格且旧格熄灭并伴 `utility != 0.0` 时 `cost -= 3`，防止探索或旋转拾取时丢失自身轨迹。
4. **动作覆盖预热、失速主动查证与各向同性 2D 速度提前量**：
   - 初始预热按轮询（优先采样观察次数最少的动作）直到每个动作至少 3 次有效 `SparseGraph` 转移（或 `graph_events >= 3 * num_actions` 且均 `>= 1`；若单键长期无位移如中性键，按总预热上限 `num_actions * base_hold * 6` 自动退出不阻塞）。
   - `quantize_step` 阈值 `0.35 → 0.15`；无有效焦点时执行探索而非固定 `a = 0`；当 `!self_moved && self_found && (trying_to_move || (has_focus && !aligned_with_focus))` 时累加 `stall_ticks`，达到阈值（`base_hold > 1` 为 `base_hold * 4` 拍，`base_hold == 1` 为 `4` 拍）后切换为**不同于刚停滞动作**的候选，持续 `2 * base_hold`（`base_hold > 1`）或连续 `3` 步随机探索（`base_hold == 1`）。
   - 每条 `Track` 维护各向同性 2D 速度慢迹 `vx_ema, vy_ema`（`0.90` 衰减），`score_motion` 使用截断在视网膜边界内的 `6.0` 拍线性提前量（对静止 `grid` 目标精确为 `0.0`）。

## 3. 事前冻结验收门（与 v1/v2 完全一致，零放宽）

- **`S2A_wall-side` / `S2A_wall-bottom`**：`2h >= 0.55` 且 `2h - rand >= +0.25`（16,384 拍，12 种子均值）。
- **`S2A_bricks-side` / `S2A_bricks-bottom`**：`2h >= 0.50` 且 `2h - rand >= +0.25`（16,384 拍，12 种子均值）。
- **`S2B_arcade_polarity`**：`B - rand >= +0.20`、`A2 >= 0.55`、`old_slot_a_zero_write == 12/12`（另如实报告 `diff_slots` 与 `single_slot` 对照）。
- **`S2C_grid`（6 组：2 布局 × 3 动作映射）**：`2h prec >= 0.70` 且 `2h net >= +15.0`（同期报告 `no_valence_respawn`、`local_only` 及 `gev`）。
- **`S2D_grid_rotate`**：`diff >= 10/12`、`rec_ok >= 10/12`、`zw == 12/12`、`A1/B/A2` 后半净分均 `> +5.0`（同期报告 `single_slot` 对照）。
- **`S2E` 工程硬门**：0 警告、全部单测通过（`--test-threads=1`）、`VERIFY_OK envs=14 graph_modes=2`、`graph.rs` 0 字节改动（`879` 行）、`isla-core < 2,500` 行。

## 4. 阴性结果含义与停止条件

- 若本轮全部或部分门仍 FAIL，**严禁**调阈值、挑种子或复用 `3040..=3051`；如实归档结果并在报告中区分：前端追踪/阻挡残余问题、本体位移预测/提前量问题，或 `SparseGraph` `BLOCK_LEN / REC_DECAY / ETA_O` 在闭环非平稳采样下的分槽瓶颈（若证实属后者，才在 Stage 2 v4 评估是否需要触碰 `graph.rs`）。
