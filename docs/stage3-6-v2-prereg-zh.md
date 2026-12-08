# Stage 3.6 v2 预注册方案（已冻结）：中性键惯性滑行弃权 + 同格拆分歧义跳过

- 日期：2026-12-08
- 状态：**已冻结**（先冻结提交，后改代码）
- 回退基线：commit `65f3c70`（tag `stage3-6`；v1 在 `4340..=4351` 的 6/8 PASS / 2/8 FAIL 保持原判不动）
- **全新未见确认种子**：**`4440..=4451`**（12 颗；`2340..=4351` 均已查看）
- **门槛声明**：**全部 8 项冻结门阈值与 Stage 3.6 v1 逐字一致，不做任何放宽。**

## 仅有的 2 处 1 行修复（[agency.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/agency.rs)，零新变量、`vision.rs` 仍 0 `fn controllability`、`graph/zone/events` 0 改动）

1. **中性/未成核按键在惯性滑行拍弃权**（修复 v1 `ArcadeWorld` `Stay` 键滑行误扣 `l = 116.8` 导致 `sf = 0.213`）：
   - 当 `k_dir == (0, 0)`（当前按键未形成明确方向预测 `max(ps) < 0.40`，如无力 `Stay` 键）且实测位移符合惯性（`ew < 0.5`）时，视为弃权，不向 `local_gate` 记反证惩罚（也绝不加分；`no_body` 零误认与 `Rotate90` 撤权均不受损）。
   - 多拍惯性环境（`base_hold > 1`）的 `clean_a` 门槛由 `key_streak >= 3` 微调至 `key_streak >= 4`（跳过反转刹停后 1 拍光栅残留）。
2. **多像素同格重叠拆分拍（`n_on >= 2`）跳过 `local_gate` 记账**（修复 v1 `S36_agent_cross` 末拍重叠瞬间误拉低 `end_local_auth`，与既有权重更新 `if n_on == 1` 口径一致）。

## 冻结验收门（与 Stage 3.6 v1 完全一致，种子 `4440..=4451`）

- `S36_agent_no_body`：`12/12`（`false_self ≤ 0.02`，静态/抖动/自动卷轴峰值全 `≤ 0.10`）
- `S36_agent_cross`：`≥ 11/12`（`true ≥ 0.90, wrong ≤ 0.05, end_local_auth ≥ 0.70`）
- `S36_agent_first_person`：`≥ 11/12`（零像素主体三段 `ego ≥ 0.70, ret ≥ 1, hb ≥ 1, loc ≤ 0.10, pred ≥ 0.90, pure_sacc ≤ 0.10, nav ≥ 3× rand`）
- `S36_agent_offscreen`：`≥ 11/12`（屏外 `≥ 0.85` & 诱饵差 `≥ 0.30`、4×4 遮挡 `≥ 0.85`、内置盲走回屏 `≥ 0.90`）
- `S36_agent_async`：5 子项全 `≥ 10/12`、`sacc > no_mc`、`respawn == 0`
- `S36_agent_grid_rot`：`diff ≥ 10/12, zw == 12/12`，三段净分均值均 `> +30`
- `S36_agent_arcade`：`wall-bottom` 2h 接球均值 `≥ 0.50` 且 `paddle_hit ≥ 0.75`、`ball_fp ≤ 0.10`（其余 3 场如实报告）
- `S36_eng` / `S36_ro_ckpt`：`agency.rs ≤ 500`、`isla-core ≤ 3,600`、`vision.rs` 0 `fn controllability`、`0` 警告、全单测与 `VERIFY_OK`、`12/12` 只读与中途存档

- 任何失败门严格保留 **FAIL**，不调阈值、不挑种子、不重跑 `4440..=4451`。
