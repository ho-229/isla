# Stage 3.6 v3 预注册方案（已冻结）：基于 `4440` 实测诊断修复 `self_local` 噪声污染与置信度门槛

- 日期：2026-12-08
- 状态：**已冻结**（先冻结提交，后改代码）
- 回退基线：commit `93baaff`（tag `stage3-6-v2`；v1 `4340..=4351` 与 v2 `4440..=4451` 全部判定保持不动）
- **全新未见确认种子**：**`4540..=4551`**（12 颗；`2340..=4451` 均已查看）
- **门槛声明**：**全部 8 项冻结门阈值与 v1 / v2 逐字一致，不做任何放宽。**

## `4440` 事后诊断实测依据（不盲猜）

在已查看种子 `4440` 上运行只读诊断 `diag_s36`：
- `wall-bottom`：`wins = 219, losses = 79`，按键分布 `[key0: 17, key1(Stay): 48, key2: 14]`，`kd0 = 0`（`key1_non0 = 48`），位置 `on_pad = 55, on_ball = 14, other = 10`；`Stay` 末期被单次滑行/球反弹训成 `p = [Left 0.31, Right 0.62]`，绝大多数 `loss` 的 `top1 - top2` 置信度仅 `0.00..0.31`（真键为 `0.91..0.92`），且 `key0` 多次被远端球反弹污染成 `kd = (0, 1)`。
- `wall-side`：`wins = 172, losses = 76`，按键分布 `[19, 37, 20]`，`kd0 = 0`（`key1_non0 = 37`），`Stay` 末期被球训成 `(-1, 0) = 0.65`。
- 挡板顶住边界墙 `19` 拍时，`stale_peak >= 16` 把已锁定的 `belief` 误重锚定到反弹球上（`on_ball = 14..24`）。

## 仅有的 3 项精准改动（[agency.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/agency.rs)，零新 `Track` / `extract_blobs` / `Agent`、`graph/zone/events` 0 改动）

1. **`top1 - top2 ≥ 0.35` 明确方向置信度门槛**：`k_dir` 与 `es == 0` 均要求 `p[d] >= 0.40 && ps_conf >= 0.35`。模糊/多峰预测（如中性 `Stay` 键 `0.31 vs 0.31` 或被噪声拉平的键）归类为未知 `k_dir = (0, 0)`，既不能白赚正分，在惯性拍（`ew < 0.5`）上也 cleanly 弃权不罚分。
2. **抑制远端非 `belief` 像素污染 + 亚像素平滑学习率**：
   - 当 `base_hold > 1` 时，`self_local` 学习率由 `0.35 / 0.25` 降至 `0.14 / 0.10`（同时恢复 `clean_a` 为 `key_streak >= 3` 以保住 v1 的 `0.794` 挡板命中）；`base_hold == 1` 保持 `0.35` 快速适应 `Rotate90`。
   - 当 `vis_conf >= 0.50 && !occluded`（当前已稳定可见锁定主体）时，远离 `prior_peak`（`L1 > 2`）像素对 `self_local` 的更新权重乘以 `0.20`（防止远端球反弹污染动作核；一旦发生静默换键，`belief` 清空、`vis_conf < 0.50`，立即恢复 `1.0×` 全速重学）。
3. **边界顶墙不计 `stale_peak`（且多拍环境 `stale_lim = 16 * base_hold.min(4)`）**：当 `belief_peak` 沿 `k_dir` 已紧贴视网膜边界（越界即出屏但 `curr == 1` 顶住）时，不累加 `stale_peak`，避免顶墙等待拍被远端球撞墙抢走 `belief`。

## 冻结验收门（与 Stage 3.6 v1 / v2 完全一致，种子 `4540..=4551`）

- `S36_agent_no_body`：`12/12`（`false_self ≤ 0.02`，静态/抖动/自动卷轴全 `≤ 0.10`）
- `S36_agent_cross`：`≥ 11/12`（`true ≥ 0.90, wrong ≤ 0.05, end_local_auth ≥ 0.70`）
- `S36_agent_first_person`：`≥ 11/12`（零像素主体三段 `ego ≥ 0.70, ret ≥ 1, hb ≥ 1, loc ≤ 0.10, pred ≥ 0.90, pure_sacc ≤ 0.10, nav ≥ 3× rand`）
- `S36_agent_offscreen`：`≥ 11/12`（屏外 `≥ 0.85` & 诱饵差 `≥ 0.30`、4×4 遮挡 `≥ 0.85`、内置盲走回屏 `≥ 0.90`）
- `S36_agent_async`：5 子项全 `≥ 10/12`、`sacc > no_mc`、`respawn == 0`
- `S36_agent_grid_rot`：`diff ≥ 10/12, zw == 12/12`，三段净分均值均 `> +30`
- `S36_agent_arcade`：`wall-bottom` 2h 接球均值 `≥ 0.50` 且 `paddle_hit ≥ 0.75`、`ball_fp ≤ 0.10`（其余 3 场如实报告）
- `S36_eng` / `S36_ro_ckpt`：`agency.rs ≤ 500`、`isla-core ≤ 3,600`、`vision.rs` 0 `fn controllability`、`0` 警告、全单测与 `VERIFY_OK`、`12/12` 只读与中途存档

- 任何失败门严格保留 **FAIL**，不调阈值、不挑种子、不重跑 `4540..=4551`。
