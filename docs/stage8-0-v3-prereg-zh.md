# Stage 8 v3 预注册：恰当 Brier 评分 + 事前预测分离度 + 零副作用跨阶段 `ConfirmEdge` 回退（`stage8-0-v3`，全新未见种子 `8640..=8651`）

- **日期**：2026-12-09
- **基线提交**：`8585ca6`（`stage8-0-v2` 封存于 `5ed330b` / `8540..=8551`，`subgoal.rs` 已按 v2 预注册 §5 精准回退至与 `e16c700` `0 bytes diff`）
- **历史不改判声明**：`stage80.rs`、`stage80v2.rs` 与 `docs/stage8-0-results.*`、`docs/stage8-0-v2-results.*` 保持 `0 bytes diff`；本轮使用全新未见种子 **`8640..=8651`**（12 种子；历史 `2140..=8551` 与设计种子 `9300..=9899` 均不用于确诊主张）。
- **主验收线**：`Mode::SpikingBinary`（输入突触解静默脉冲与潜态输出均为严格 1-bit `{0, 1}`）；`Mode::SparseScalar` 仅作对照分报，不替代主线。

---

## 1. 事后因果诊断（基于已封存 `stage8-0-v2` / `8540..=8551`）

对已封存 `8540..=8551` 的逐线/逐边状态核查确认了唯一核心机制短板与一处跨阶段预算锁定：

1. **核心机制短板 — `WireUnit` 策略锁相下高频误撤回（单运行 32 根真可控线累计 `175–231` 次误撤回）**：
   - **成因 A（非恰当 L1 评分 + 更快历史步长）**：`wire_err(p, y) = 1.25 * |p - y|` 在 `Bernoulli(0.85)` 上不是恰当评分规则（过度自信的 `p = 0.95` 比真概率 `0.85` 在 85% 时刻以 `+0.125 > 0.05` 胜出），且 `LR_HIST = 0.25 > LR_Z = 0.15` 使 6-bit 历史在策略收敛后反向压制真可控线。
   - **成因 B（`0.05` 平局死区对近似相同事前预测的二次非对称放大）**：当智能体进入 92% on-policy 固定循环时，无动作基线 `z_no_p / hist_p` 学到 `~0.78`，与动作预测 `z_ac_p = 0.85` 的**事前预测差仅 `0.07`**（实质相同预测！）；但在 `0.05` 误差死区下，`y=1`（78% 拍）的微小优势（`0.024 <= 0.05`）全部被当作平局丢弃，而 `y=0`（14% 丢脉冲拍）却因高斜率产生 `-0.108 < -0.05` 的满额失败，导致 32 根真可控线在策略最稳时反而连续误撤回（直接引发 Gate 1 `ctrl_sal` 跌破 `0.55`、`u=8..10` 碎片分裂、Gate 2 `z(s_b)` 迁移入边断链及 Gate 3 高分种子 `new_sal` 下滑）。
2. **跨阶段 `ConfirmEdge` 终生计数锁定**：Phase 1（`2,400` 步）后，旧潜态源 `(z(s_b), 1, kb0)` 的终生访问数 `vp = mem.sa(...)` 已超过 `cap (44/110)`，导致 Phase 2 全新下游通道 `c2` 刚出现（`g.wins >= 2, g.losses == 0, brier_ema < 0.04`）就被 `vp >= cap` 永久跳过；而 `v2` 中无条件把 `vp` 全局替换为 `g.distinguishable` 又影响了 `stage71h` 主线 `pulse6`（`9/12 -> 7/12`）。
3. **4 态盲游走下界事实澄清**：在 `stage80v2` 的 4 态隐世界里，`nosal` / `froz` / `no_readapt` 仍持有外部通道 `StreamStack`，仅凭随机游走命中 `(s_tgt, k0)` 的解析期望即达 `180/16 = 11.25`（2 外部通道，实测 `11.3`）与 `~8.5`（3 外部通道，实测 `8.2`），不可能满足 `v2` 中低估的 `nosal <= 6.0` / `no_readapt <= 4.0`。本轮保持**与 `stage80v2` 完全同构的 5 个环境**（严格 apples-to-apples，不简化环境），并将主臂收益与净优势门槛**上调至更严标准**（`full >= 24.0` 且 `>= nosal + 12.0`、`>= froz + 12.0`；`p2 >= 24.0` 且 `>= no_readapt + 12.0`）。

---

## 2. 本轮定向改动（严格限定 `percept.rs`、`latent.rs` 与 `subgoal.rs`，确诊前预冻结）

1. **`AuthorityGate::with_window` 显式噪声线窗口构造器**（`crates/isla-core/src/percept.rs`）：
   - 为 `AuthorityGate` 增加 `with_window(min_gap, gamma, h_vol)`（带 `#[serde(default)]`，原有 `AuthorityGate::new()` 严格保持 `gamma = 0.97, h_vol = 4.5`，`stage1..stage71h` 全部既有模块 100% 比特不变）；
   - `WireUnit` 使用 `with_window(1, 0.99, 7.0)`（有效窗口 ~100 样本，消除 15% 单线独立丢脉冲在 33 样本窗口内产生的二项 LCB 误跌破，同时保持重映射下 Page-CUSUM 100% 快速撤回）。
2. **`WireUnit` 改用恰当 Brier 评分 + 事前预测分离度门控 + 均衡历史步长**（`crates/isla-core/src/latent.rs`）：
   - `wire_err(p, y)` 改用与 `stream.rs` / `stream_zones.rs` 完全一致的恰当 Brier 缩放 `(2.0 * (p - y).powi(2)).min(1.0)`；
   - `comparable` 增加**观测 `y` 之前**的严格事前预测分离度条件 `(mod_p - alt_p).abs() >= 0.18`（仅当动作模型与无动作替代解释在观测前确实作出不同预测时才结算相对胜负，否则计入 `observe_uncomparable`，严格遵守“相同预测不增减相对优势”原则）；
   - `LR_HIST` 由 `0.25` 调平至 `0.15`（与 `LR_ACT = 0.15`、`LR_Z = 0.15` 一致）。
3. **`ConfirmEdge` 跨阶段溢出回退（`vp < cap` 路径零改动）**（`crates/isla-core/src/subgoal.rs`）：
   - 当 `vp < cap` 时，判定、优先级打分与探针选择与基线 `8585ca6` / `e16c700` **逐分支一致**（保障 `stage71h` 零退化）；
   - 仅当 `vp >= cap && !ret_ctrl`（源通道已在旧阶段用满终生计数）且该具体边本身为干净新涌现边（`g.wins >= 2 && g.losses * 4 <= g.wins && g.brier_ema() < 0.04`）时，允许按该边自身 `edge_tries = g.distinguishable.min(u16::MAX)` 作为有界上限 `edge_tries < cap` 进入确认。

> **运行前修订注记**：上述 `AuthorityGate::with_window(1, 0.99, 7.0)` 修订完全基于设计种子 `9700..=9715` 的二项波动诊断在**未运行任何 `8640..=8651` 种子之前**完成并冻结。

---

## 3. 竞争假说与区分观测

- **`H_v3_full`（主假说）**：恰当 Brier + 事前分离度 `>= 0.18` + `LR_HIST = 0.15` 将策略锁相下真可控线误撤回清至接近零，使 Gate 1 `ctrl_sal >= 0.65`、`u <= 6`、`pur >= 0.90`、`full >= 24.0`，Gate 3 `ret >= 28/32`、`old_sal <= 0.05`、`new_sal >= 0.65`、`p2 >= 24.0`，同时 Gate 4 零桥接 2D 视网膜保持 `PASS`、Gate 5 保持 `12/12` 全通；`ConfirmEdge` 跨阶段溢出回退使 Gate 2 `tx` 与 `frz_enc` 双双突破 `16.0`（`>= 9/12`）且 **`stage62` (`5/5`) 与 `stage71h` (`SB pulse6 >= 9/12`, `noisy_tv PASS`) 严格零退化**。
- **`H_sep_blocks_remap`（竞争假说 1）**：`sep >= 0.18` 可能在重映射后随着 `mod_p` 回落而提前终止撤回，导致 `old_sal_post > 0.08` 或 `old_wire_ret < 24`。**区分观测**：Gate 3 `old_wire_ret >= 24` 且 `old_sal_post <= 0.08`。
- **`H_sep_hurts_retina`（竞争假说 2）**：`sep >= 0.18` 可能阻滞 8×8 视网膜中心像素解静默。**区分观测**：Gate 4 `ok >= 9/12`、`full >= 14.0`、`u >= 7.5`、`dist_mx <= 0.05`。
- **`H_s71h_spillover`（回归竞争假说 3）**：即使仅在 `vp >= cap` 触发回退，仍可能扰动 `stage71h` `SB pulse6` 或 Noisy TV。**区分观测**：同期远端复验 `stage71h` 必须保持 `SB pulse6 >= 9/12 PASS` 且 `noisy_tv PASS (tv_exec <= 0.015)`。

---

## 4. 冻结验收门（全新未见种子 `8640..=8651`，12 种子，同构 `stage80v2` 全部 5 个环境）

1. **`S8v3_anonymous_highd96_distractor_discovery_and_plan`**：
   - 逐种子 `>= 9/12`（`ctrl_sal >= 0.60`、`noise_sal_max <= 0.05`、`clock_sal_max <= 0.05`、`active_units <= 7`、`purity >= 0.80`、`rew_full >= 16` 且 `>= nosal + 8` 且 `>= froz + 8`）；
   - 均值：`full >= 24.0`、`full >= nosal + 12.0`、`full >= froz + 12.0`、`rand <= 2.0`、`noise_sal_max <= 0.05`、`clock_sal_max <= 0.05`。
2. **`S8v3_latent_transfer_to_unseen_downstream_task`**（Phase 2 短预算 `700` 步，去蹲点对角重置）：
   - 逐种子 `>= 9/12`（`tx >= 10`、`tx >= fresh + 6`、`frz_enc >= 10`、`frz_enc >= fresh + 6`、`noise_sal_max <= 0.05`、`clock_sal_max <= 0.05`）；
   - 均值：`tx >= 16.0`、`frz_enc >= 16.0`、`tx >= fresh + 8.0`、`frz_enc >= fresh + 8.0`。
3. **`S8v3_sensory_remap_mismatch_retraction_and_readapt`**（96 路中段 32 可控/32 噪声对调，去蹲点对角重置）：
   - 逐种子 `>= 9/12`（`p1 >= 14`、`old_wire_ret >= 24`、`old_sal_post <= 0.15`、`new_sal_post >= 0.60`、`p2 >= 16` 且 `p2 >= no_readapt + 8`）；
   - 均值：`p1 >= 22.0`、`p2 >= 24.0`、`p2 >= no_readapt + 12.0`、`old_sal_post <= 0.08`、`new_sal_post >= 0.65`。
4. **`S8v3_real_2d_retina_no_bridge_multimodal`**（全排列原始 8×8 视网膜，零 2D 前端/零 `BridgeMotor`，得奖重置到对角）：
   - 逐种子 `>= 9/12`（`full >= 10`、`full >= nolat + 6`、`full >= rand + 6`、`dist_sal_max <= 0.05`）；
   - 均值：`full >= 14.0`、`nolat <= 4.0`、`rand <= 2.0`、`dist_sal_max <= 0.05`。
5. **`S8v3_ed_parity_ro_ckpt_nobodystream_and_walls`**：
   - `ed == 12/12`、`ro == 12/12`、`noise96 == 12/12`、`movie96 == 12/12`、`arcade_wb >= 0.45 (diff == 0.000000)`；
   - 3 条 `ExpectedWall`（无动作静默 `12/12`、冻结 `learn=false` 零漂移 `12/12`、20 态挤入 `M=6` 容量墙 `purity < 0.55`）。

---

## 5. 停止条件与回退线

- 若同期 `stage62`（`5/5`）、`stage71h`（主线 `pulse6 >= 9/12 PASS` 与 `noisy_tv PASS`）或 `noise96/movie96/ed/ro` 安全红线出现任何退化，立即按因果归因回退触发退化的模块；
- 本轮为 Stage 8 收口确诊封存轮，失败门如实保留，绝不在 `8640..=8651` 上二次调参重跑；完成后直接转入 Stage 9。
