# Stage 8 v2 预注册：6-bit 线历史去同频、潜态防混叠、迁移边确认与去蹲点硬基准（`stage8-0-v2`，全新未见种子 `8540..=8551`）

- **日期**：2026-12-09
- **基线提交**：`e16c700`（标签 `stage8-0-v1`，已封存于 `8440..=8451`）
- **历史不改判声明**：`docs/stage8-0-results.{json,md}` 与 `stage80`（`8440..=8451`）保持 `0 bytes diff`；本轮使用全新未见种子 **`8540..=8551`**（12 种子；历史 `2140..=8451` 与设计种子 `9300..=9899` 均不用于确诊主张）。
- **主验收线**：`Mode::SpikingBinary`（输入突触解静默脉冲与潜态输出均为严格 1-bit `{0, 1}`）；`Mode::SparseScalar` 仅作对照分报，不替代主线。

---

## 1. 事后因果诊断（基于已封存 `stage8-0-v1` / `8440..=8451`）

1. **策略-时钟同频锁相（Gate 1 `clk_mx = 1.0000`）**：`WireUnit` 仅有 1-bit 自身历史 `w_p: [f32; 2]`，无法预测 `0,0,0,1` 周期外部干扰灯；当智能体学会 4 步奖励循环时与外部 4 周期灯同频，`z_ac_p` 趁机在 6/12 种子上夺取假显著性（随机探索下的 `movie64` 为 `0.0000` 12/12）。
2. **2D 视网膜相邻位置混叠（Gate 4 `u=6.2/9`，`8443/8445` 仅 `1–2` 分）**：对 `8443/8444/8445/8450` 的逐像素权威与 `3×3` 位置映射核查证实，全部 16 个可控像素均已解静默（`dist_mx = 0.0000`），且目标角拥有独立潜态的 `8444/8450` 已打出 `31/28` 分；失败种子是因为早期 1 像素未亮时，相邻 `2×2` 位置共享 `2/3` 像素（余弦 `0.667 >= vigilance 0.55`），导致目标角与邻格混叠进同一潜态单元。
3. **跨任务迁移 `ConfirmEdge` 被旧阶段计数锁死（Gate 2 `tx=20.1, frz_enc=13.2`）**：`subgoal.rs` 中 `ConfirmEdge` 使用全局终生访问计数 `mem.sa(src, sv, a) >= 44` 作为上限；Phase 1 跑完 `2,400` 步后该计数早已饱和，导致 Phase 2 新下游通道 `c2` 刚出现（`g.distinguishable = 2`）就被误判为已测满而跳过主动确认。
4. **首轮基准原地蹲点漏洞**：首轮 `stage80` 得奖后未把隐态重置离 `s_tgt`，当随机 `k0/k1` 恰为 `s_tgt` 的停留键时，`no_readapt` 与 `nosal` 无需任何潜态即可在 `s_tgt` 原地连按 `k0->k1` 刷出 `61–75` 分（并阻断 Phase 2 对新连线的探索）。

---

## 2. 本轮定向改动（3 处小幅核心修正 + 去蹲点 `stage80-v2` 基准）

### 核心改动（严格限定 `latent.rs` 与 `subgoal.rs`）
1. **`WireUnit` 增补 6-bit 自身脉冲历史世界基线**（`crates/isla-core/src/latent.rs`）：
   - 每根线维护 `hist: u8`、`hist_valid: u8`、`hist_p: Vec<f32>`（64 项）、`hist_vis: Vec<u8>`（64 项）与 `hist_eb: f32`（与既有 `HistoryWorldPred` 一致的 6-bit 自身短历史，无相位编码、无外部时钟、无宿主表）；
   - `alt_p` 在 `{w_p, hist_p (hist_valid >= 4), z_no_p}` 中取最低误差无动作基线；`clear_continuity()` 清零 `hist/hist_valid`，保留严格 ED 零差与断点续行。
2. **`LatentConfig` 默认共振阈值调整为 `0.68`**（`crates/isla-core/src/latent.rs`）：
   - 严格高于相邻 `2×2` 位置 3 像素阶段的 `2/3 = 0.667`，防止相邻位置混叠，同时在 8 线分布式码 15% 丢脉冲 + 3% 椒盐噪声下（同态期望余弦 `~0.88`，3 丢 1 噪仍 `0.722 >= 0.68`）保持单态聚类纯度。
3. **`ConfirmEdge` 有限预算改按边自身 `g.distinguishable` 计费**（`crates/isla-core/src/subgoal.rs`）：
   - 将 `if vp >= cap && !ret_ctrl` 改为 `let edge_tries = g.distinguishable.min(u64::from(u16::MAX)) as u16; if edge_tries >= cap && !ret_ctrl`；仍严格有界（每边至多 `44/110` 次），不伤 Noisy TV 免疫，且允许旧潜态在新任务阶段主动确认全新下游因果边。

### 基准强化（新增 `stage80-v2`，不改原 `stage80`）
- **去原地蹲点**：Gate 1/2/3 每次触发奖励后将隐态重置至对角 `(s_tgt + 3) % 4`；Gate 4 每次触发奖励后将 2D 本体重置至对角 `(4 - tx, 4 - ty)`，强迫每次领奖都必须穿越自发学得的潜态图重新导航；
- **提高随机干扰能量**：Gate 1/2/3 输入扩至 **`D = 96`**（`32` 可控 + `48` 路 50/50 随机噪声 + `16` 路 4 周期确定性时钟，噪声活跃脉冲能量为可控信号的 `3×`），真实检验 `no_salience` 与 `frozen_rand` 消融的必要性。

---

## 3. 竞争假说与区分观测

- **`H_v2_full`（主假说）**：6-bit 线历史彻底清除同频时钟假显著性（`clk_mx <= 0.05`），`vigilance=0.68` 使全排列 8×8 视网膜稳定形成独立目标角位置细胞，按边 `g.distinguishable` 计费打通 Phase 2 短预算迁移（含冻结编码器 `frz_enc`），且 `stage62` 与 `stage71h` 零退化。
- **`H_6bit_slowdown`（竞争假说 1）**：6-bit `hist_p` 在可控线上可能因拟合过多短历史而抢占部分优势、降低 `ctrl_sal` 或拖慢重映射适应。**区分观测**：Gate 1 `ctrl_sal >= 0.55`、`pur >= 0.80` 与 Gate 3 `new_sal_post >= 0.55`。
- **`H_vigilance_split`（竞争假说 2）**：`vigilance = 0.68` 在 15% 丢脉冲 + 3% 椒盐噪声下可能导致状态分裂（`active_units > 7`）。**区分观测**：Gate 1 `active_units <= 7` 且 `pur >= 0.75`。
- **`H_noisy_tv_leak`（安全竞争假说 3）**：`ConfirmEdge` 改按 `g.distinguishable` 计费可能削弱 Noisy TV 免疫。**区分观测**：同期远端复验 `stage71h` 的 `S71H_nonperiodic_noisy_tv_perm_and_exec_audit` 必须保持 `PASS`（`tv_exec <= 0.015`、`static_mx == 0.0000`）。

---

## 4. 冻结验收门（全新未见种子 `8540..=8551`，12 种子，不放宽安全底线）

1. **`S8v2_anonymous_highd96_distractor_discovery_and_plan`**：
   - 逐种子 `>= 9/12`（`ctrl_sal >= 0.55`、`noise_sal_max <= 0.05`、`clock_sal_max <= 0.05`、`active_units <= 7`、`purity >= 0.75`、`rew_full >= 10` 且 `>= nosal + 6` 且 `>= froz + 6`）；
   - 均值：`full >= 16.0`、`nosal <= 6.0`、`froz <= 6.0`、`rand <= 2.0`、`noise_sal_max <= 0.05`、`clock_sal_max <= 0.05`。
2. **`S8v2_latent_transfer_to_unseen_downstream_task`**（Phase 2 短预算 `700` 步，每次得奖重置到对角）：
   - 逐种子 `>= 9/12`（`tx >= 10`、`tx >= fresh + 6`、`frz_enc >= 10`、`frz_enc >= fresh + 6`、`noise_sal_max <= 0.05`、`clock_sal_max <= 0.05`）；
   - 均值：`tx >= 16.0`、`frz_enc >= 16.0`、`tx >= fresh + 8.0`、`frz_enc >= fresh + 8.0`。
3. **`S8v2_sensory_remap_mismatch_retraction_and_readapt`**（96 路中段对调 32 可控线与 32 噪声线，每次得奖重置到对角）：
   - 逐种子 `>= 9/12`（`p1 >= 10`、`old_wire_ret >= 24`、`old_sal_post <= 0.15`、`new_sal_post >= 0.55`、`p2 >= 10`、`p2 >= no_readapt + 8`）；
   - 均值：`p1 >= 16.0`、`p2 >= 16.0`、`no_readapt <= 4.0`、`old_sal_post <= 0.08`、`new_sal_post >= 0.60`。
4. **`S8v2_real_2d_retina_no_bridge_multimodal`**（全排列原始 8×8 视网膜，零 2D 前端/零 `BridgeMotor`，得奖重置到对角）：
   - 逐种子 `>= 9/12`（`full >= 10`、`full >= nolat + 6`、`full >= rand + 6`、`dist_sal_max <= 0.05`）；
   - 均值：`full >= 14.0`、`nolat <= 4.0`、`rand <= 2.0`、`dist_sal_max <= 0.05`。
5. **`S8v2_ed_parity_ro_ckpt_nobodystream_and_walls`**：
   - `ed == 12/12`、`ro == 12/12`、`noise96 == 12/12`、`movie96 == 12/12`、`arcade_wb >= 0.45 (diff == 0.000000)`；
   - 3 条 `ExpectedWall`（无动作静默 `12/12`、冻结 `learn=false` 零漂移 `12/12`、20 态挤入 `M=6` 容量墙 `purity < 0.55`）。

---

## 5. 停止条件与回退线

- 若 `stage62`、`stage71h`（含 Noisy TV 实执行门）或 `noise96/movie96/ed/ro` 安全红线出现任何退化，立即停机排查或回退；
- 本轮为 Stage 8 的 `v2` 确诊封存轮，失败门保持失败，绝不在 `8540..=8551` 上二次调参重跑。
