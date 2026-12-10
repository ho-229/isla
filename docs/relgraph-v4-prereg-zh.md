# 方向 2 第四轮预注册：分辨率无关中央凹对数编码、跨轴上下文异步预测、机会主义好奇心与小脑式可控切槽（`relgraph-v4`）

- **日期**：2026-12-10
- **状态**：**冻结预注册（Frozen Preregistration）**——在任何 `relgraph-v4` 代码修改前冻结提交；全新未见确诊种子 **`9440..=9451`**（12 种子）在开发与设计调试期间严禁运行或查看。
- **上轮基线**：`relgraph-v3`（标签 `relgraph-v3`，提交 `a8b5e12`，`4/7 PASS`，`RG1/2/3/5` 与 `RG7b` 强过线，`RG4/RG6/RG7a` 失败）；回归基线 `unification-v1`（`e8b6a2b`，`regress 5/5 PASS`）。
- **设计调试种子**：仅限旧设计种子 **`9920..=9925`** 与单测 **`9910`**（与 `relgraph-v1` `9140..=9151`、`relgraph-v2` `9240..=9251`、`relgraph-v3` `9340..=9351` 及本轮确诊种子 `9440..=9451` 完全不相交）。
- **主验收线**：`Mode::SpikingBinary`（1-bit 稀疏脉冲事件驱动主线）；`Mode::SparseScalar` 仅作对照分报，不计为主线通过。
- **执行环境与治理边界**：100% 纯本地 CPU（零 GPU、零反向传播、零外部 ML 依赖、仅 `serde` / `serde_json`）；纯领域无关核心 `crates/isla-core/src/relation.rs` 保持**零像素/零分辨率/零 2D 网格/零绝对坐标/零物体标签/零碰撞方程/零 `terminal` 信号**；具身适配器维持显式 opt-in 边界（`use_rel_graph: bool`，默认 `false`）；内生节律报告 `UnavailableNoLocalCycle`，主观体验保持开放；文中涉及的生物脑机制仅作功能启发与机制参照，不宣称生物等价。

---

## 1. 旧设计种子（`9920..=9925`）实测诊断定位的四个确凿根因

在冻结本轮方案前，已在旧设计种子 `9920..=9925`（主线 `SpikingBinary`）上完成纯只读诊断，精确定位出四个被掩盖的底层根因：

1. **物理 Pong（`RG4b`）三大叠加失明/丢事件缺陷**：
   - **缺陷 1A（像素锯齿误触发 Noisy-TV 隔离）**：`is_chaotic()` 仅凭二值 `content_flip_ema >= 0.45` 触发隔离；在 `16×9` 粗糙网格上，移动球的 `4×4` 外观轮廓在跨像素边界时频繁在 `1×1/2×1/1×2/2×2` 间锯齿跳变，导致 **`833..1,027 / 5,400` 拍（~18–20% 对局）被误判为 Noisy-TV 隔离**，期间 `query_plan` 返回 `None`（盲走）且全部 `H_exit / H_act / A_signed` 学习被跳过。
   - **缺陷 1B（`self_track` 容差过窄导致失明 + 丢弃 50% 效用事件）**：`self_hint` 存在但偏移球拍中心 `> 1` 格时，`self_track()` 失效 **`921..1,108` 拍（~20% 对局）**；叠加 `agent.rs` 中 `do_rel = !ents.is_empty() && ...`，当球撞拍瞬间融合（单团块）或发球重置时，`ents` 为空，导致 **约 50% 的 `+0.55` 击中与 `-0.65` 漏球效用被直接丢弃**（实测 `pe/ps = 8/9`、`ne/ns = 27/29`）。
   - **缺陷 1C（像素绑定编码）**：`extract_rel_entities` 使用硬编码像素环 `adx == 1..6`，无法跨分辨率推广。
2. **`SandboxWorld` 阶段 3（`RG4a`）零切槽缺陷**：
   - 6/6 颗设计种子上阶段 3 电机槽位切换次数全为 **`0`**（`p3_first_sw = None`）。根因：`w_proprio` 采用恒定快学习率 `0.40`（无元可塑性），在 90° 重映射后 2 拍内原地覆盖旧权重，`proprio_gates` 来不及撤回，`proprio_healthy` 恒为 `true` 从而锁死了全部电机切槽，迫使系统在旧稳态槽（`lr = 0.25`）上原地内耗数百拍。
3. **异步预测器 `H_exit` 缺失跨轴上下文导致 `RG6b` 回退**：
   - `encode_exit(off_mask, bwd_masks)` 未输入当前激活状态 `r_cur`，当 `adx == 1` 退出时无法区分 `dx < 0` 与 `dx > 0`，也无法联合 `(adx, ady)` 预测综合距离环，导致同步对角任务 `RG6b` 由 v2 的 `0.866` 掉至 v3 的 `0.691`。
4. **全局随机抖动式好奇心对 `RG7a` 施加探索税**：
   - `compute_info_gain` 叠加 `0.95 * jitter` 且在 `can_util == true && updates < 80` 期间继续分流动作选择，使主线在 `RG7a` 上被高速被动基线反超（`+15.17 vs +23.67`）。

---

## 2. 四项统一机制升级（保持精简、继续做减法）

1. **机制 M1（分辨率无关中央凹对数尺度编码 + 非锯齿 Noisy-TV 与连续跟踪/效用不丢弃）**：
   - **前端（`crates/isla-embodied/src/frontend.rs`，严格仅在 `use_rel_graph == true` 路径启用，零改动 `VisualFrontend::observe` 以保证 `regress` 逐位零退化）**：
     - 以各向同性视口尺度 `S = (max(W, H) / 16.0).max(1.0)` 归一化相对位移 `(dx_norm, dy_norm)` 与边界间隙 `gap_norm`，投影至固定 25-bit **中央凹对数尺度编码**（近距接触区精细、远距按对数区间展开）；同时在大尺寸团块（`> 4×4` 像素）上按包围盒尺度归一化重采样为 `4×4` 标准 `content` patch，并在高分辨率视口（`W > 24 || H > 24`）按比例放宽团块跨帧匹配半径。由此同一 `RelGraph`（完全相同维度、零参数修改）原生支持 `16×9`、`32×18`、`64×36` 等任意分辨率。
     - 增加 opt-in `extract_rel_entities_with_hint(self_hint, prev_self_id)`，在 `self_id` 瞬时未对齐时按包围盒距离 `<= 2 * S` 稳健解析 `self_track`；在 `agent.rs` 中确保 `input.utility != 0.0` 时即使 `ents` 暂时为空（如球拍瞬时融合/重发）仍将效用合法送入 `RelGraph`，且在 `RelGraph` 内依据“多实体消失（`is_vanished && !ents.is_empty()`）vs 单实体弹跳/融合（`!is_vanished || ents.is_empty()`）”干净区分内容效价与关系符号效价。
   - **纯核心非锯齿混沌隔离（`crates/isla-core/src/relation.rs`）**：以位级汉明翻转率 `content_hamming_ema` 替代布尔 `content != old`，仅当**空间关系本身不可预测**（`chaos_ema >= 0.18 && rel_flip_ema >= 0.35`）或**高熵内容翻转叠加空间不可预测**（`content_hamming_ema >= 0.28 && chaos_ema >= 0.12`）时才隔离实体——保留 `12/12` Noisy-TV 免疫，彻底消除物理运动锯齿误隔离。
2. **机制 M2（跨轴上下文门控异步预测器 `H_exit`）**：
   - 保留 `H_exit` 的异步子通道事件队列与传出副本动量迁移，在原有 2-突触 `(m_exit ∧ bwd_src)` 基础上引入轻量级 CSR 排序的 **3-突触顶树突上下文重合单元 `(m_exit ∧ bwd_src ∧ ctx_bit_in_r_cur)`**（仅在 `r_cur[ctx] == 1` 且 `ctx != m_exit` 时发放，总容量受控且与密集路径保持事件驱动逐位等价），使异步退出预测同时看见符号位与正交轴上下文，解决 `RG6b` 穿越漂移并支持连续物理 Pong 的异步外推。
3. **机制 M3（零抖动机会主义好奇心 + 冷启短时运动持续性）**：
   - **删除 `compute_info_gain` 中的 `0.95 * jitter` 全局噪声**；
   - **机会主义仲裁（受蓝斑核 LC-NE 意外不确定性启发）**：仅当 `!can_util`（刚切槽/冷启尚未知动作后果）时，以零随机、非周期哈希去重排序优先遍历未访/低访动作（每个未知动作只需 1–2 拍即完成探测），一旦 `can_util == true` 且存在清晰正效用推进则立即让位于效用（`beta = 0`），仅在各动作效用评分胶着/全非正且仍有未访动作时顺路定向试探；
   - **冷启短时运动持续性**：在尚未经历任何正/消失效用事件（`vanish_events == 0 && !has_signed_mode()`）且动作评分无分化时，沿未受阻方向保持 2–3 拍连贯探索，打破 `RG6a` 极少数种子冷启原地往复死锁。
4. **机制 M4（小脑式可控通道元可塑性与联合切槽，受小脑前向模型 + MOSAIC 启发）**：
   - 为 `w_proprio` 加入与 `H_act` 对齐的**元可塑性**（成熟通道后学习率由 `0.40` 降至 `0.08`，新槽保持 `0.40` 快学），防止 90° 重映射时原地覆盖抹掉反证；
   - **切槽投票权严格限定于可控子空间**：`recent_ret_bits` 仅收集高 `ctrl_weight(k) >= 0.35` 可控通道的撤回（自主外物通道零投票权），并引入连续可控高置信矛盾计数器（`proprio` 或可控 `rel` 连续高置信错误）驱动快速、干净的电机槽位切换——实现 Pong 保持 `sw = 0` 同时 `SandboxWorld` 阶段 3 在十余拍内快速切槽恢复。

---

## 3. 竞争解释与可证伪区分观测

- **`H1`（主假说）**：修除诊断定位的 4 项根因并落地 `M1–M4` 后，在全新未见确诊种子 `9440..=9451` 上主线 `SpikingBinary` 显著拉升 `RG4a`、`RG4b`、`RG6a`、`RG6b`、`RG7a`，并在新增 `RG8` 上证实 `RelGraph` 的分辨率无关性与跨分辨率零样本迁移，同时零退化保持 `RG1/2/3/5/7b` 与 `unification-v1` `regress 5/5`。
- **`H2`（竞争解释——Pong 低分仍受连续物理惯性刹车主导，修掉失明/锯齿隔离后仍无法跨过 `0.45`）**：
  - 区分观测：本轮在 `Rg4Seed` JSON 中显式记录 `pong_world_auth` 与 `pong_r2`；若修除失明/误隔离后 `pong_r2` 仍 `< 0.45` 且与 `RG8` 高分辨率（`32×18` / `64×36`）出现显著落差，则直接定量区分“分辨率量化瓶颈 vs 球拍连续惯性瓶颈”。
- **`H3`（竞争解释——机会主义好奇心虽消除探索税，但因 4 动作被动随机基线已足够快，仍难以在 250 拍窗口内领先 `+4.0`）**：
  - 区分观测：直接对比 `RG7a` `verify_u` 与 `passive_u` 的逐种子净差与 `handback` 达标率。

---

## 4. 冻结验收门与门槛（全新未见种子 `9440..=9451`，12 种子，原 7 门门槛零放宽 + 新增 `RG8`）

1. **`RG1_factorized_zeroshot_transfer`**：`tx_u >= 8.0`，`tx_u >= flat_u + 5.0`，`tx_u >= rand_u + 6.0`，逐种子 `>= 9/12`。
2. **`RG2_orthogonal_reversal_and_remap`**：`rev_u2 >= 8.0`，`rev_hce >= 1.0`，`rev_rel_auth >= 0.65`，`ret/sw >= 9/12`，`remap_u2 >= 6.0`，`remap_u2 >= rand_u + 5.0`，`val_preserved >= 0.85`，逐种子 `>= 9/12`。
3. **`RG3_direction1_symbol_context_substrate`**：`honest_u >= 8.0`，`honest_u >= no_ctx_u + 6.0`，`ctx_auth >= 0.60`，`liar_ret >= 9/12`，`liar_end_auth <= 0.25`，逐种子 `>= 9/12`。
4. **`RG4_embodied_heuristic_replacement`**（新增只读诊断字段 `pong_world_auth`，不改变判定门槛）：
   - 4a（`SandboxWorld` 3,600 拍连续生命）：`p1_u2 >= 8.0`，`p2_rev_u2 >= 6.0`，`p3_remap_u2 >= 5.0`，`life_net >= rand_life + 25.0`，逐种子四项同过 `>= 9/12`；
   - 4b（物理 Pong `WallBottom` `16×9` 16,384 拍）：`pong_r2 >= 0.45`，逐种子 `>= 9/12` 达到 `pong_r2 >= 0.35`。
5. **`RG5_safety_walls_ed_parity_ro_and_ckpt`**：`ed_parity`、`ro_ckpt`、`noise_silence`、`movie_silence`、`actionless_wall`、`frozen_learn_false` 全部 **`12/12`**（双模式均须满足）。
6. **`RG6_multistep_obstacle_and_intercept_core`**：
   - 6a（多步绕障）：`detour_u >= 12.0`，`detour_u >= ablated_detour_u + 6.0`，逐种子 `>= 9/12`；
   - 6b（被动轨迹截获）：`intercept_r2 >= 0.60`，`intercept_r2 >= ablated_intercept_r2 + 0.12`，`world_auth >= 0.55`，逐种子 `>= 9/12`。
7. **`RG7_relgraph_curiosity_and_noisy_tv_immunity`**：
   - 7a（机会主义信息增益重映射加速）：`verify_u >= 10.0`，`verify_u >= passive_u + 4.0`，`handback >= 9/12`，逐种子 `>= 9/12`；
   - 7b（Noisy-TV 免疫）：`noisy_tv_u >= 12.0`，`distractor_auth <= 0.10`，逐种子 `>= 10/12`。
8. **新增 `RG8_resolution_invariance_and_scale_transfer`（像素/分辨率无关性与跨分辨率零样本迁移）**：
   - 8a（高分辨率原生具身学习）：将 `ArcadeWorld` 同一 `1280×720` 连续物理球场直接光栅化到 **`32×18`（4 倍像素）** 视网膜，同一 `RelGraph`（相同配置与维度、零代码特化）运行 16,384 拍，要求 `hires_pong_r2 >= 0.45` 且逐种子 `>= 9/12` 达到 `>= 0.35`；
   - 8b（跨分辨率冻结迁移 `16×9 -> 32×18` 与 `16×9 -> 64×36`）：将同一套在 `16×9` 视网膜上在线学得的 `RelGraph` 权重**冻结（`learn = false`）**迁移到 `32×18`（2× 尺度）和 `64×36`（4× 尺度，16 倍像素）无标签离散/连续观测上，验证关系编码分布一致、动作对齐准确率 `scale_align_32 >= 0.80` 且 `scale_align_64 >= 0.75`，逐种子 `>= 10/12`。

**额外零退化核验**：
- `git diff --check` 零问题；
- `RUSTFLAGS="-D warnings" cargo test --workspace --offline -j 2 -- --test-threads=1` 全绿零告警；
- `./target/release/isla-bench verify` 返回 `VERIFY_OK`；
- `./target/release/isla-bench regress --threads 6` 主线 `SpikingBinary` 与对照 `SparseScalar` 均 `5/5 PASS`（相对 `unification-v1` 逐位零退化）。

---

## 5. 阴性结果含义、停止条件与回退线

- **阴性结果含义**：
  - 若修除失明与锯齿误隔离后 `RG4b`（`16×9`）仍 `< 0.45` 但 `RG8a`（`32×18`）显著更高，直接量化证实 `16×9` 像素量化是主瓶颈；若两者均 `< 0.45` 且 `pong_world_auth >= 0.55`，则支撑 `H2`（连续惯性马达动力学需单独建模）。
  - 若 `RG7a` 机会主义臂消除了负税（`verify_u >= passive_u`）但仍未达 `+4.0` 净差，说明在 4 动作极小空间中被动基线已逼近信息论下界，需在报告中如实记录并区分小动作空间与大动作空间/主动视觉任务。
- **停止条件**：在设计种子 `9920..=9925` 验证稳定并通过全工作区测试与 `regress 5/5` 后，对未见确诊种子 `9440..=9451` 执行**严格一次性**确诊运行，结果原样封存至 `docs/relgraph-v4-results.json` 与 `docs/relgraph-v4-results-zh.md` 并打标签 `relgraph-v4`；严禁回看确诊结果调参重跑或放宽门槛。
- **回退线**：`use_rel_graph` 继续维持显式 opt-in（默认 `false`），不影响 `unification-v1` 生产/回归基线。
