# Stage 3.1 v4 预注册方案（已冻结）：去时间错配反向翻转 + 局部双室树突重合门控

- 日期：2026-12-08
- 状态：**已冻结**（基于 [stage3-1-v3-results-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage3-1-v3-results-zh.md) `be5934c` 的 `no_z2_fb` 发现及已查看种子 `3640..=3643` 的树突门控核对冻结；v1–v3 历史 FAIL 判定保持原样）
- 回退基线：commit `be5934c`（Stage 1–2 v6 封板基线 `2189461` 保持 0 改动）
- **核心边界不变**：`graph.rs`（897 行）、`vision.rs`（533 行）、`events.rs`（223 行）、`lib.rs`（839 行）**0 字节改动**；`crates/isla-core/src/zone.rs ≤ 550` 行；纯 CPU、零反向传播、零额外权重矩阵；`Mode::SpikingBinary` 主线与 `Mode::SparseScalar` 参照分列报告。
- **全新未见确认种子**：**`3740..=3751`**（12 颗；`2340..=3651` 均已查看）。

## 两项任务无关结构改动（附完整单因子消融）

1. **移除默认零延迟 `Z2 → Z1` 反向翻转投影（保留 `with_z2_fb` 对照臂）**：
   - `Z2` 在答案拍依赖 `{2, 4, 8}` 延迟槽与 `0.0625` 慢迹，将其误差按零延迟倒灌回当前 `Z1` 会破坏 `Z2` 延迟环里已存旧脉冲的编码基。v4 默认关闭该时间错配投影（`Z1` 仍保留自身局部预测误差可塑性），并以 `with_z2_fb` 臂同种子对比。
2. **局部“基底 × 顶端”双室树突重合门控（零额外参数，附 `no_dend` 消融臂）**：
   - 对具有多时间尺度输入的 `Zone`（`Z2`，`dend_gain = 1.0`；`Z1` 为 `0.0`），将同一神经元 `j` 的输入自然拆为**基底即时室** `u_fast`（`lv == 0`）与**顶端历史/横向室** `u_hist`（`lv >= 1` 延迟/慢迹 + 零对角横向回连 `w_rec`）：
     - 前向膜电位：`u_j = bias_j - ADAPT_GAIN * adapt_j + u_fast + u_hist + g * clamp(u_fast, -2, 2) * clamp(u_hist, -2, 2)`（全暗无输入时 `u_fast = u_hist = 0`，严格保持 `0` 脉冲静默）；
     - 局部两相可塑性（受同一神经元自身双室电位调制，类比皮层第 5 层锥体细胞顶端 Ca²⁺ 平台电位，无跨层反向传播）：基底突触（`i < in_dim`）乘 `clamp(1 + g * clamp(u_hist, -2, 2), -2.5, 2.5)`，顶端与横向突触乘 `clamp(1 + g * clamp(u_fast, -2, 2), -2.5, 2.5)`。
   - **温和稳态阈值步长**：`ETA_THETA: 0.01 → 0.015`（改善 `T4` 活跃覆盖率同时避免过度扰动 `T3` 原型集群）。

## 事前冻结验收门（全部沿用 v1 原门槛，零放宽）

- `S3_T1_order`、`S3_T1_swap`、`S3_T2_rel`、`S3_T2_swap`、`S3_T3_complete`、`S3_T4_assembly`、`S3_E_eng`（含 `zone.rs ≤ 550` 行）全部保持原门槛，绝不用消融臂替代 `full` 臂判过。
- 新增单因子消融报告：`no_dend`（关双室树突重合）、`with_z2_fb`（恢复零延迟 `Z2 → Z1` 反向翻转）、`no_delay`（关 `{0,2,4,8}` 延迟环），以及 `T3` 的 `no_dend / no_delay / with_hebb`。
- **事前预期与停止线**：预期保持 `S3_T1_order / S3_T1_swap / S3_E_eng` PASS，并显著拉升 `T2`（`full > no_dend`、`full > with_z2_fb`、`full > no_delay`、`SpikingBinary > SparseScalar`）；`T2 ≥ 0.80 (9/12)`、`T2_swap ≥ 0.70 (9/12)`、`T3 ≥ 0.85 (10/12)`、`T4` 均为真实高难度检验，未过项如实记 FAIL。**无论 `T2/T3/T4` 本轮通过几项，归档 v4 后按用户确认的 `A → B` 路线直接推进 Stage 3.2。**
