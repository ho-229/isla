# Stage 1 v3 预注册方案（已冻结）：尺度自适应两相脉冲图与非线性情景切换

- 日期：2026-12-07
- 状态：**已冻结**（2026-12-07；在 v2 结果报告 [stage1-v2-results-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage1-v2-results-zh.md)、Codex（`gpt-6.2-astra`, `high`）定向复核与已查看种子 `2440` 事后诊断基础上冻结；v1/v2 所有失败判定保持原样不改判）
- 目标仓库：`/run/media/ho229/Document/Projects/rust/isla`（仅修改 `isla-core::graph` 与 `isla-bench::stage1`）
- **全新未见确认种子**：**`2540..=2551`**（12 颗；`2340..=2351` 与 `2440..=2451` 已查看，均不复用为确认门）
- **先验边界不变**：`isla-core::graph` 完全不感知 `(width, height)`、2D 邻域、物体标签、试次边界或裁判标志；零 BP/autodiff、零 GPU。

---

## 1. 相对 v2 的最小修正（采纳 Codex 实 bug 修复，拒绝过度工程）

1. **独立原始位频率 `obs_mean[d]` + 严格动作转移门控**：
   - 修复 Codex 指出的 `single_fast_trace` 消融污染（v2 误用 `α=0.5` peak 迹均值 `2/3` 替代原始位频率 `1/2` 算 `L_base`）：所有臂共用 `obs_mean[d]`（$\alpha_{\text{bg}} = \tfrac{1}{256}$）。
   - 修复 v2 `G3` `exact=0/12` 与 3 步反转掉分（`0.898 → 0.773`）：`trace_mean` 与 `obs_mean` 仅在 `learn && action_transition_valid` 时更新（与 `l_base/l_model` 对齐，`prev_action=None` 仅更新解耦效用头 `V`）。
2. **Weber 慢迹死区 + 低频稀有事件局部增益**（仅依赖匿名通道自身慢均值，零任务标签）：
   - `l = 0`：$\tau_0 = 0.08$，增益 `1.0`；
   - `l ≥ 1`：$\tau_{\ell,d} = 0.08 + 0.15\,\bar{r}^{(\ell)}_d$（抑制 `p=0.5` 高频白噪声的 `l=1` 拖尾），且
     $$g^{\text{rare}}_d = 1 + 2\max(0,\; 1 - 2\,\text{obs\_mean}_d), \qquad q^{(\ell)}_d \leftarrow \text{clamp}\big(g^{\text{rare}}_d (r^{(\ell)}_d - \bar{r}^{(\ell)}_d),\; -1,\; 1\big)$$
   - 对 `p ≥ 0.5` 噪声 `g^{rare} = 1.0` 不放大；对低频稀有脉冲（G2 规则灯 / 未来稀疏视网膜事件）恢复至与瞬时探针同量级（配 `no_rare_gain` 消融）。
3. **尺度自适应两相反馈 `β` + 收紧噪声门死区**（保持 `H = 64, k = 8` 不扩容）：
   - $s_u = \max(\text{std}(\mathbf{u}^- - \boldsymbol{\theta}),\; 0.25)$，$u^+_j = u^-_j + \beta_{\text{rel}}\, s_u \sum_d g^{\text{fb}}_d W^{\text{fb}}_{jd} \delta_d$（$\beta_{\text{rel}} = 1.25,\; \eta_h = 0.25$；配 `fixed_beta` 消融退回固定 $\beta = 0.75$）。$\boldsymbol{\delta} = \mathbf{0}$ 时仍精确零写入。
   - `SKILL_DEADZONE = 0.01, SKILL_RAMP = 0.04`（压掉 v2 中 `d0..d2` 残余 ~`0.08` 门控抖动）。
4. **效用头降低单位线性串扰**（响应 Codex 对 G3 深度 3 重叠 2-hot 中间节点虚假效用的诊断）：
   - `ValueHead` 以稀疏共激活隐元 $\mathbf{h}^{\text{obs}}_t$ 为主读出，线性单位项缩权 `0.25`：$\hat{u}(\mathbf{s}) = v_0 + 0.25 \sum_{d:s_d=1} w^V_d + \sum_{j \in \mathbf{h}^{\text{obs}}} u^V_j h^{\text{obs}}_j$（步长仍按有效范数归一化，感觉图零改动）。
5. **诚实口径补全**：
   - `edge_visits` 计入整拍全部突触访问（`minus` 编码 + 读出 + `plus` 反馈 + 块 prequential 评分 + 效用瞬时编码）；
   - `G3` 在**首次叶暴露前、初学后、反转后**三点重连根节点逐字节校验，并同报整路径精确 2-hot 命中率与中间节点均值 `|V|`；
   - `G4(b)` 将 `reconnect` 拍本身显式计为 `U`（严格 128 拍/段分母，理论 `C/T` 上限 `80/128 = 0.625`），并新增 `no_rec_decay`（`REC_DECAY = 1.0`）消融与**固定动作后仍需 XOR 的非线性切换 `G4_xor_switch`**（检验情景门不依赖线性 `skip`）。
   - `crates/isla-core/src/graph.rs` 精简至 **< 900 行**（含单测）。

其余方程与情景门超参（`BLOCK_LEN=24, WIN=6, REC_WARM=2, ACT_DEADZONE=0.15, δ_sw=0.08, δ_rec=0.15, REC_DECAY=0.75, η_rec=0.35, η_o=0.20, λ_in=3e-3, λ_o=5e-4, W_max=6.0`）与 v2 完全一致。

---

## 2. 冻结验收门（12 颗全新未见种子 `2540..=2551`，主线 `SpikingBinary` 与参照 `SparseScalar` 分列）

沿用三条反作弊规则（未分化 B 段 `C/T` 强制 `0.0`；持续恢复需连续 $\ge 2$ 结算宏块；`wrong_slot_jumps` 与 `unknown_transitions` 拆分）：

| 门 ID | 任务构造 | 主线（`SpikingBinary`）验收门 | 消融/学习曲线透明报告 |
|---|---|---|---|
| **G1_full** | $D=9, A=2$，$(x_1 \oplus x_2) \oplus (g \land a_t)$ + 5 随机干扰（4,096 训 / 1,024 测） | **≥ 10/12** `acc ≥ 0.90 & brier < 0.10` 且 `full > fixed_hidden` | `fixed_beta`, `no_skill_gate`, `no_rare_gain`, `uncentered_peak`, `positive_only`, `fixed_hidden`, `fa_random_fb`；报 `swap_pairs` 与 `margin_k` |
| **G2_t4_2048 / G2_t16_2048** | $D=8, A=2$ 连续流互斥灯 → $T \in \{4,16,32\}$ → 探针+`a` → $p \oplus c \oplus a$ → $2T$ 间隔（**2,048** 训 / 128 测；同步冻结报告 **512** 试次中期检查点） | $T=4,16$ **≥ 10/12 `acc ≥ 0.85`** 且 $T=16$ 较 `single_fast_trace` 高 **≥ +0.25**（$T=32$ 报告项，预期 ≥ 0.75） | **不隐藏 512 试次成绩**（同报 512 与 2,048 曲线）；对照 `single_fast_trace`, `no_rare_gain`, `no_skill_gate`, `uncentered_peak`；报 8 位 `skill_gate` 与探针/非探针翻转 |
| **G3_depth2 / G3_depth3** | $D=12, A=2$ 唯一 2-hot 全分支树（2 步 4 叶 / 3 步 8 叶）+ 末端叶效用 + 奖惩对调 | 2 步 **≥ 11/12 `init&rev ≥ 0.90`**；3 步 **≥ 10/12 `init&rev ≥ 0.85`**；**三点**感觉/情景字节全一致 | 对照 `soft_marginal_rollout`；报整路径精确命中率与中间节点 `mean(|V|)` |
| **G4_continuous** | $D=8, A=2$ 4 态 1-hot 置换 `A→B→A`（各 2,048 拍）+ 4 慢耗砖 | **≥ 10/12** 分化、持续恢复、后半 `C/T ≥ 0.80`、零写入、跳变 ≤ 1 | `single_slot`, `no_rec_decay`, `plastic_shared_win`；同报自主与强制槽 `ret` |
| **G4_reconnect_128** | 同上，每 128 拍 `reconnect()`（重连拍显式计 `U`，满 128 分母） | **≥ 10/12** 分化、持续恢复、后半 `C/T ≥ 0.55`（上限 `80/128=0.625`）且 `C/(C+E) ≥ 0.98`、零写入、跳变 ≤ 1 | `wipe_on_reconnect`（预期 ≤ 1/12 分化） |
| **G4_sham_deplete** | `A→A→A` 加速耗砖假切换 | **≤ 1/12** 误裂 | — |
| **G4_xor_switch** *(新增非线性)* | $D=8, A=2$（`x1, x2` + 1 快干扰 + 输出 `y` + 4 慢耗砖）：A 为 $(x_1 \oplus x_2) \oplus a$，B 翻转为 $\neg(x_1 \oplus x_2) \oplus a$（各 3,072 拍；纯线性 `skip` 固定 50%） | **≥ 10/12** 分化、持续恢复、后半 `C/T ≥ 0.80`、零写入、跳变 ≤ 1 | `single_slot`, `no_rec_decay`, `plastic_shared_win` |

**工程硬门**：`crates/isla-core/src/graph.rs` **< 900 行**（含单测）、0 警告、全量单测与 `verify` 通过、报单核 release `ticks/sec`、`mean_spikes/tick` 与整拍 `edge_visits/tick`。

**回退线**：所有失败门保持 FAIL；如全部核心门通过则进入 Stage 2（接显式 `sensory_2d` 跑 `arcade` + `grid`）；如仅某项未过则按新增诊断定位，不调阈值、不挑种子。
