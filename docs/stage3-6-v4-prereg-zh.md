# Stage 3.6 v4 预注册方案（已冻结）：`self_local` `H=256` 稀疏去串扰 + 按执行器时间尺度（`base_hold > 1`）收口

- 日期：2026-12-08
- 状态：**已冻结**（先冻结提交，后改代码）
- 回退基线：commit `0ffb20b`（tag `stage3-6-v3`；v1 `4340..=4351`、v2 `4440..=4451`、v3 `4540..=4551` 全部判定保持不动）
- **全新未见确认种子**：**`4640..=4651`**（12 颗；`2340..=4551` 均已查看）
- **门槛声明**：**全部 8 项冻结门阈值与 v1 / v2 / v3 逐字一致，不做任何放宽。**

## 仅有的 2 项精准改动（[agency.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/agency.rs)，任务无关、不查环境名，`base_hold` 为已声明的执行器时间尺度参数）

1. **`self_local` 隐层扩至 `H = 256, K = 8`**（与 `world_local`、`EpisodicMemory` 统一）：将随机动作投影 `≥3` 神经元碰撞概率降低近 10 倍，同时消除离散 4 键随机串扰（v3 `4546/4550`）与 `ArcadeWorld` 中性 `Stay` 键从 `Left/Right` 继承的权重串扰。
2. **按执行器时间尺度区分多拍惯性门控（`base_hold > 1`）**：
   - `base_hold == 1`（单拍离散步进）：恢复 v2 已验证 **`async 60/60`、`offscreen 12/12 1.0000`、`cross 0.941`** 的 `min_conf = 0.0`、`dw = 1.0`、`stale_lim = 16`。
   - `base_hold > 1`（多拍连续亚像素惯性）：保留 v3 已验证 **四球场挡板定位 `90.0%–93.2%`、`ball_fp 1.2%–2.1%`、胜负比 `16.3:1`** 的 `min_conf = 0.35`、`lr = 0.14 / 0.10`、`dw = 0.20`、`at_border` 与 `stale_lim = 16 * base_hold.min(4)`。

## 冻结验收门（与 v1 / v2 / v3 逐字一致，种子 `4640..=4651`）

- `S36_agent_no_body`：`12/12`（`false_self ≤ 0.02`，静态/抖动/自动卷轴全 `≤ 0.10`）
- `S36_agent_cross`：`≥ 11/12`（`true ≥ 0.90, wrong ≤ 0.05, end_local_auth ≥ 0.70`）
- `S36_agent_first_person`：`≥ 11/12`（零像素主体三段 `ego ≥ 0.70, ret ≥ 1, hb ≥ 1, loc ≤ 0.10, pred ≥ 0.90, pure_sacc ≤ 0.10, nav ≥ 3× rand`）
- `S36_agent_offscreen`：`≥ 11/12`（屏外 `≥ 0.85` & 诱饵差 `≥ 0.30`、4×4 遮挡 `≥ 0.85`、内置盲走回屏 `≥ 0.90`）
- `S36_agent_async`：5 子项全 `≥ 10/12`、`sacc > no_mc`、`respawn == 0`
- `S36_agent_grid_rot`：`diff ≥ 10/12, zw == 12/12`，三段净分均值均 `> +30`
- `S36_agent_arcade`：`wall-bottom` 2h 接球均值 `≥ 0.50` 且 `paddle_hit ≥ 0.75`、`ball_fp ≤ 0.10`（其余 3 场如实报告）
- `S36_eng` / `S36_ro_ckpt`：`agency.rs ≤ 500`、`isla-core ≤ 3,600`、`vision.rs` 0 `fn controllability`、`0` 警告、全单测与 `VERIFY_OK`、`12/12` 只读与中途存档

- 停止条件：无论 v4 为 8/8 或仍有 1–2 门未达线，均如实封板存档，不再对 `agency.rs` 连续微调参数。
