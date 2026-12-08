# Stage 3.7 预注册方案（已冻结）：二阶不确定性自评（`AuthorityGate`）与 `agency.rs` 均匀尺度去分叉

- 日期：2026-12-08
- 状态：**已冻结**（先冻结提交，后改代码；对应路线 **A → B** 中的 **A 部分**）
- 回退基线：commit `fcc5a94`（tag `stage3-6-v4`；所有历史阶段判定与失败门保持不动）
- **全新未见确认种子**：**`4740..=4751`**（12 颗；`2140..=4651` 均已查看，禁止复用）
- 声称边界：二阶预期/意外不确定性分工是**计算与功能假说**（受 Yu & Dayan / 贝叶斯变点检测启发），**不宣称生物等价**。主线为 `Mode::SpikingBinary`（1-bit 稀疏脉冲），`Mode::SparseScalar` 仅作参照分别报告。

---

## 1. 因果链与竞争解释

- **已定位基线失败原因**（`stage3-6-v4`）：
  1. [percept.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/percept.rs) 中旧版 `AuthorityGate` 仅维护一阶标量 `evidence`，单次高置信失误即 `-2.5*(1+c)` 再 `*= 0.4`（满格 `12.0 → 2.9`，`auth = 0.18 < 0.30`）；在线计算的 `mean_brier` 只用于日志，未参与可靠性估计。
  2. 在 `ArcadeWorld` 挡板定位已达 `90.1%–92.1%`、胜负比 `~341/27`（约 `7%–10%` 孤立换向刹停抖动）的条件下，单拍失误反复把 `self_found` 压到 `0.51..0.62`，使 `Agent` 约 `38%` 拍子退回随机探索，拖低 `wall-bottom` 接球率（`0.4034`）；同样原因导致 `cross` 种子 `4645/4649` 在末拍偶发 `end_local_auth < 0.70`（`9/12`）。
  3. [agency.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/agency.rs) 仍保留 `let inertial = self.cfg.base_hold > 1;` 的硬分叉（两套学习率、两套远像素降权与两套 `min_conf`）。
- **竞争解释与区分观测**：
  - **H1（真正的二阶预期/意外不确定性分离）**：在 `7%–15%` 稳态独立噪声下误撤权率较一阶基线下降 `≥ 65%`、`ArcadeWorld` `self_found` 与接球率明显抬升，**同时**在真实突变（`10% → 100% / 85%`、`S37_l3_revoke` 静默损坏、`first_person` `Rotate90`）上仍在 `2–4` 次可分辨事件内果断撤权，且无主体/45% 抛硬币通道保持静默。
  - **H2（仅仅是变钝/不肯撤权）**：若仅靠调软惩罚抬高稳态分，会在 `S37_noise_vs_shift` 突变延迟（`> 4`）、渐进退化（`5% → 48%` 仍 `≥ 0.30`）、`S37_l3_revoke`（退化到 `always_on`）或 `first_person`（`ret == 0`）上立刻暴露。
  - **H3（`agency.rs` 均匀去分叉破坏离散或惯性环境）**：通过 `ArcadeWorld` / `cross` **同种子 `first_order_gate` 消融对照**，以及 `async`、`offscreen`、`grid_rot`、`no_body` 全套门控直接区分。

---

## 2. 精确机制改动（零外部依赖、零反传、零 host 历史表、全部状态归属图/门控结构体）

### 改动 1：二阶在线 `AuthorityGate`（[percept.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/percept.rs)）
每次写入仅针对单次**可分辨**（`|adv| > 0.05`，`adv = alt_err - model_err`）且**时间相隔**（`gap >= min_gap`）的真实经历；平手预测严格 `0` 增益。

1. **折扣经验一阶/二阶误差矩（预期不确定性，`γ = 0.97`）**：
   - 在观察更新**之前**计算先验基线误差 `mu_pre = (err_m + 0.5) / (cnt_m + 1.0)`；
   - 更新 `err_m = err_m * γ + m * y`、`var_m = var_m * γ + m * (y - mu_pre)^2`、`cnt_m = cnt_m * γ + m`（`m = |adv|.clamp(0, 1)`，`y = 1` 若 `adv < 0` 否则 `0`）；
   - 暴露只读二阶量：`expected_err() = (err_m + 0.25) / (cnt_m + 0.5)`、`err_var() = (var_m + 0.0625) / (cnt_m + 0.5)`。
2. **置信度加权折扣 Beta 后验（认知不确定性，`PRIOR = 1.2, Z_LCB = 1.96, LCB_SPAN = 0.22`）**：
   - 胜：`win_m += m * (0.35 + 0.65 * c)`（信任增幅严格依赖事前置信度 `c`）；负：`loss_m += m * (0.65 + 0.35 * c)`；
   - 后验均值 `mu = (win_m + PRIOR) / (win_m + loss_m + 2 * PRIOR)`，标准误 `se = sqrt(mu * (1 - mu) / (n + 1))`（`epistemic_se()`），保守下界 `lcb = mu - Z_LCB * se`，`base = clamp((lcb - 0.50) / LCB_SPAN, 0, 1)`；
   - 缺席衰减 `decay_absent(factor)` 按比例折扣 `(win_m, loss_m, err_m, var_m, cnt_m, cusum)`，自然退回中性先验，不伪造反证。
3. **Page-CUSUM 似然比变点检测（意外不确定性 / 波动率，`P1 = 0.68, H_VOL = 4.5`）**：
   - 对比通道自身学到的基线 `p0 = clamp(mu_pre, 0.04, 0.35)` 与规则损坏假设 `P1 = 0.68`：
     - 负：`llr = m * (0.75 + 0.45 * c) * ln(P1 / p0)`（高置信错加重波动率，并继续累计 `high_conf_errors`）；
     - 胜：`llr = m * ln((1 - P1) / (1 - p0))`；
     - `cusum = max(0, cusum + llr)`，`volatility() = clamp(cusum / H_VOL, 0, 1)`；
   - 孤立噪声软抑制：`authority = base * max(0, 1 - 0.40 * vol^2)`；
   - 连续/成簇反证变点重置：仅当 **`win_m > loss_m && cusum >= H_VOL`**（推翻既有优势通道，避免在 50% 抛硬币流上擦除 `loss_m`）时执行贝叶斯重置：`win_m = 0, loss_m = 0`，半保留误差尺度（`err_m/var_m/cnt_m *= 0.5`），`cusum = 0`；当 `win_m <= loss_m` 时 `cusum = 0`。
4. **滞回撤权锁存 `armed: bool` + 在线 `brier_ema()`（`α = 0.05`）**：
   - `authority >= 0.50` 时置位 `armed = true`，此后跌破 `0.30`（无论单步还是多步平滑回落）均准确记录 `retractions += 1`、`armed = false`、`was_mature = true`；重返 `>= 0.65` 记录 `handbacks += 1`。
   - 保留显式 opt-in 消融构造 `AuthorityGate::new_first_order(min_gap)` 与 `CoreConfig::first_order_gate: bool`（默认 `false`），**仅用于同种子 A/B 因果对照**，复现 Stage 3.6 旧版一阶扣分公式。

### 改动 2：消除 `agency.rs` 的 `base_hold > 1` 人工分叉（[agency.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/agency.rs)）
- 持续按键多帧共同责任学习率：`hold_scale = 1.0 / sqrt(base_hold)`，`blr = 0.35 * hold_scale`、`llr = 0.25 * hold_scale`（`base_hold=1` 时为 `0.35/0.25`，`base_hold=6` 时为 `0.143/0.102`）。
- 精度门控连续空间注意衰减：对非遮挡且远离 `prior_peak` 的像素，学习权重乘以 `attn_damp = 1.0 - 0.80 * local_gate.authority() * vis_conf`（取代 `if inertial && vis_conf >= 0.50 { 0.20 } else { 1.0 }`；撤权时自动恢复 `1.0` 全图搜索）。
- 统一相对胜者间隔：`ps_conf >= 0.55 * ps[d]`（即次高方向不超过最高方向的 `45%`，取代 `if inertial { 0.35 } else { 0.0 }`）。
- 统一边界驻留 `at_border`（去掉 `inertial &&`）与 `key_streak >= base_hold.min(3)`。**`agency.rs` 中不再存在 `let inertial` / `base_hold > 1` 分支。**

---

## 3. 冻结验收门（11 项，全新未见种子 `4740..=4751`）

### 新增二阶自评专用门（3 项）
1. **`S37_noise_vs_shift`**（`12/12` 种子，同一组默认参数零调参）：
   - `0%` 无噪：稳态均值 `auth ≥ 0.95`，突变至 `100%` 错撤权延迟 `≤ 3`；
   - `10%` 稳态噪声：稳态均值 `auth ≥ 0.78`、`sf(≥0.30) ≥ 0.88`、误撤权次数 `< 0.35 × first_order`，突变至 `100%` 延迟 `≤ 4`，且 12 种子 `10% → 85%` 含噪突变平均延迟 `≤ 5`；
   - `15%` 稳态噪声：稳态均值 `auth ≥ 0.60`、`sf ≥ 0.78` 且严格高于 `first_order`；
   - `45%` 抛硬币通道：稳态均值 `auth ≤ 0.15` 且末值 `≤ 0.15`；
   - 渐进退化（`5% → 48%`）：末值 `auth < 0.30`；
   - 平手预测流（500 拍 `model_err == alt_err`）：严格 `auth == 0.0` 且 `distinguishable == 0`。
2. **`S37_calibration`**（`12/12` 种子）：
   - `{0%, 10%, 15%, 45%}` 四档稳态下 `|expected_err() - p_true|` 均值 `≤ 0.06`；
   - `|err_var() - p_true*(1 - p_true)|` 均值 `≤ 0.05`；
   - 8 次无噪胜后 `conf=0.95` 的 `authority` 严格高于 `conf=0.10`；
   - 突变期 `volatility()` 均值较 `10%` 稳态基线高出 `≥ 0.30`；
   - `brier_ema()` 在校准无噪流 `< 0.10`，在高置信错误突发后 `> 0.30`。
3. **`S37_l3_revoke`**（`≥ 11/12`，真实 `SparseGraph` 半速反弹截球静默损坏）：
   - `pre_s2_auth ≥ 0.70`、`min_auth_s2 < 0.30`、`retractions ≥ 1`、`handbacks ≥ 1`、`end_auth_s3 ≥ 0.70`，且全种子平均 `s2_catch_full > s2_catch_always_on`。

### 既有统一 `Agent` 全部 8 门（阈值与 Stage 3.6 逐字一致，不放宽）
4. **`S37_agent_no_body`**：`12/12`（`false_self ≤ 0.02`，静态/抖动/自动卷轴全 `≤ 0.10`）。
5. **`S37_agent_cross`**：`≥ 11/12`（`true ≥ 0.90, wrong ≤ 0.05, end_local_auth ≥ 0.70`）；同期报告同种子 `first_order_gate` 消融。
6. **`S37_agent_first_person`**：`≥ 11/12`（三段 `ego ≥ 0.70, ret ≥ 1, hb ≥ 1, loc ≤ 0.10, pred ≥ 0.90, pure_sacc ≤ 0.10, nav ≥ 3× rand`）。
7. **`S37_agent_offscreen`**：`≥ 11/12`（屏外 `≥ 0.85` & 诱饵差 `≥ 0.30`、4×4 遮挡 `≥ 0.85`、内置盲走回屏 `≥ 0.90`）。
8. **`S37_agent_async`**：5 子项全 `≥ 10/12`、`sacc > no_mc`、`respawn == 0`。
9. **`S37_agent_grid_rot`**：`diff ≥ 10/12, zw == 12/12`，三段净分均值均 `> +30`。
10. **`S37_agent_arcade`**：`wall-bottom` 2h 接球均值 `≥ 0.50`、`pad ≥ 0.75`、`ball_fp ≤ 0.10`（如实报告 4 球场 + `wall-bottom` 同种子 `first_order_gate` 消融）。
11. **`S37_ro_ckpt` & 工程边界**：`12/12` `async` 与 `arcade` 只读 `query` 及中途存档字节一致；`agency.rs ≤ 500` 行且 **0 处 `base_hold > 1` / `let inertial`**；`isla-core ≤ 3,660` 行；仅 **1 个 `pub struct Agent`**；`graph.rs / zone.rs / events.rs` **0 字节改动**；`0` 警告、全单测通过、`VERIFY_OK`。

---

## 4. 阴性结果解释与停止条件

- 若 `S37_noise_vs_shift` 失败：说明该 Beta + Page-CUSUM 二阶门控公式本身未能分离噪声与突变，直接证伪并回退分析。
- 若 `S37_noise_vs_shift` 通过且 `ArcadeWorld` `self_found ≥ 0.80`，但 `wall-bottom` 接球率仍 `< 0.50`：说明剩余瓶颈已不再是 `AuthorityGate` 误撤权失明，而是下游挡板控制/视觉跟踪或球路提前量。
- 仅当出现明确可定位的程序缺陷时允许最多 1 轮 `v2`（须先冻结新预注册并换新未见种子）；不进行无边界调参，封板后转入 **B 部分（主动查证、控制权交还与换体迁移）**。
