# Stage 3.6 预注册方案（已冻结）：`ReafferenceField` 正式接入唯一 `Agent`（删除旧 `Track::controllability`）+ 局部慢速度迹

- 日期：2026-12-08
- 状态：**已冻结**（先冻结提交，后改代码）
- 回退基线：commit `771e5dc`（tag `stage3-5-v2`）
- **全新未见确认种子**：**`4340..=4351`**（12 颗；`2340..=4251` 均已查看）
- **核心架构收口**：
  - **`ReafferenceField` 成为 `Agent` 唯一的自体感/可控归属来源**：**彻底删除** `vision.rs` 中的手写 `Track::controllability()`、`act_dx / act_dy / act_cnt / last_act / last_dir / diff_* / same_*` 以及重复的 `MotionCompLayer` 实例（全局平移由 `ReafferenceField` 统一产出并传入 `VisualFrontend`）。
  - `graph.rs`（897）、`zone.rs`（546）、`events.rs`（223）**0 字节改动**；全仓仍仅 **1 个 `pub struct Agent`**；`agency.rs` 内 **0** `extract_blobs`/`Track` 且 `≤ 500` 行；`isla-core` 总行数 **`≤ 3,600` 行**。
  - 零 GPU、零反向传播、零碰撞公式、零物体/环境/反转标签；`Mode::SpikingBinary`（1-bit 稀疏脉冲）为主线，`Mode::SparseScalar` 仅作参照分列报告。

---

## 1. 本轮仅有的 2 项机制升级

1. **像素级局部慢时间尺度速度迹 + 跨拍刚体边缘缓冲（`agency.rs`，零 `Track`）**：
   - 在每个视网膜格维护局部慢状态 `vel_x, vel_y ∈ {-1, 0, +1}` 与 `vel_age ∈ [0..=255]`（随全局平移一起 `warp`，仅在 `curr == 1` 时累加，`curr == 0` 清零；单像素离去→到达时把新位移方向写入到达格）。当 `3 ≤ vel_age ≤ 48`（慢速亚像素物体，如 `ArcadeWorld` 约每 23 拍换 1 格的球）时，只要新位移轴向与 `(vel_x, vel_y)` 一致即视为惯性可预测（`ew = 0.0`），彻底防止慢飞球骗取 `delta > 0`；快拍离散环境（`vel_age ≤ 2`）保持原单拍惯性口径，不掩盖真身的 90° 转向。
   - 在每个视网膜格维护最近事件年龄 `on_age, off_age ∈ [0..=255]`（`≤ 4` 拍），使 `has_aligned_edge` 可识别亚像素奇数宽刚体（如 `wall-side` `2px ↔ 3px` 呼吸式挡板）前后沿相差 `1..=4` 拍的真实刚体移动，而静态墙与遮挡块因远端 `age == 255` 永不误触发。
   - 引入 `stale_peak` 计数（仅在 `!occluded && k_dir != (0,0) && !any_pos_vis` 时累加）：仅当 `bmax < 0.08`、`occluded && vis_conf < 0.35` 或 `stale_peak >= 16` 时才允许远端 `seed_cand` 重锚定，防止偶发球撞墙把已锁定在活挡板上的 `belief` 拉走；对 `es < 0.5` 的已知主体续行（即使同键 `ew == 0`）仍保持 `any_pos_vis = true` 稳住 `belief`（但不给 `local_gate` 加分，严格守住“同预测零增量”）。

2. **统一 `Agent` 闭环接入（`lib.rs` + `vision.rs`）**：
   - `Agent::step` 先运行 `self.agency.step(Some(frame), input.prev_action, learn)`，当 `local_auth >= 0.30 && !occluded` 时将 `peak_pos` 作为 `self_hint` 传给 `vision.observe`（仅用于绑定局部像素块以支持 `4×4` 外观效用学习与 `LocalValueGraph` 导航）。
   - `Agent::self_found()` 直接定义为 `local_auth >= 0.30`；`Agent::self_center_2x()` 直接返回 `agency.belief_peak()`（含屏外负坐标）；当 `local_auth >= 0.30 && occluded` 且峰值在屏外时，`Agent` 内置动作选择自动只读查询 `agency.query_local(a)` 盲走回屏。
   - 当 `ego_auth >= 0.50 && local_auth < 0.30`（第一人称零像素主体）时，`Agent` 暴露只读 `choose_ego_action(target_dx, target_dy)` 查询 `agency.query_ego(a)` 驱动第一人称导航。

---

## 2. 事前冻结验收门（全部通过**唯一统一 `Agent`** 运行，未见种子 `4340..=4351`）

| 门 ID | 考核内容 | 冻结通过条件（主线 `SpikingBinary`） |
|---|---|---|
| `S36_agent_no_body` | `Agent` 无主体（对角+正交双球 `2,048` 拍）、含 `±1` 抖动（`1,024` 拍）、恒速自动卷轴（`1,024` 拍） | **`12/12`**：`false_self_frac ≤ 0.02`、`max_local_auth ≤ 0.10`、`max_ego_auth ≤ 0.10`、`auto_max_ego ≤ 0.10` |
| `S36_agent_cross` | `Agent` 第三人称 `1` 真身（偶 `Id`/奇 `Rot90`）+ `1` 对角 + `1` 正交干扰球（`2,048` 拍，强制 `1×1` 交叉；直击 Stage 3.4 失败门） | **`≥ 11/12`**：`t ≥ 128` `self_center_2x` 精确命中 **`≥ 0.90`**、错落干扰球 `≤ 0.05`、`end_local_auth ≥ 0.70`（另如实报告双手 `agency_map` 均值） |
| `S36_agent_first_person` | `Agent` 第一人称（**画面 0 主体像素**）：`Id→Rot90→Id` 换键（`3×1,024`）+ 纯随机抖动 + `choose_ego_action` 闭环信标居中（`2,048`） | **`≥ 11/12`**：三段 `ego ≥ 0.70, ret ≥ 1, hb ≥ 1, loc ≤ 0.10, pred ≥ 0.90, pure_sacc ≤ 0.10, nav ≥ 3× rand` |
| `S36_agent_offscreen` | `Agent` 屏外 `4..=5` 拍重现 + 亮 `4×4` 遮挡重现 + **`Agent` 内置盲走回屏**（场内含自主干扰球，偶 `Id`/奇 `Rot90`） | **`≥ 11/12`**：屏外精确（`L1=0`）`≥ 0.85` & 诱饵差 `≥ 0.30`、遮挡精确 `≥ 0.85`、8 拍盲走回屏 `≥ 0.90`（胜随机） |
| `S36_agent_async` | `Agent` 跑 `AsyncShapeGrid` 5 项全集（`bar_id / bar_rot / tri_id / A1→B→A2 / ±1 抖动`，默认 `valence_respawn = false`） | **5 子项全 `≥ 10/12`**（冷启动 `prec ≥ 0.85 & net ≥ +15`；反转三段全 `≥ 0.80`；抖动 `≥ 0.80` 且 `> no_mc`），`respawn == 0` |
| `S36_agent_grid_rot` | `Agent` 跑 `GridProbe` `Id → Rot90 → Id` 多槽位切换（`3×2,048`，显式 `valence_respawn = true`） | **`diff ≥ 10/12`、`旧槽零写入 12/12`、三段净分均值均 `> +30`** |
| `S36_agent_arcade` | `Agent` 跑真实 `16×9` `ArcadeWorld` 4 球场（`16,384` 拍，`base_hold = 6`，零 `Track::controllability`） | `wall-bottom` 后半程接球均值 **`≥ 0.50`** 且 `paddle_hit_rate` 均值 **`≥ 0.75`**（`ball_fp ≤ 0.10`）；其余 3 场接球率、挡板命中与 `self_found` 全部如实报告 |
| `S36_eng` | 工程与不变式门 | `graph/zone/events` 0 改动、仅 1 `Agent`、`vision.rs` 中 `fn controllability` 已删除、`agency.rs` 0 `extract_blobs`/`Track` 且 `≤ 500` 行、`isla-core ≤ 3,600` 行、`0` 警告、全单测与 `VERIFY_OK`、只读与中途存档 `12/12` |

- 任何失败门严格保留 **FAIL**，不调阈值、不挑种子、不重跑 `4340..=4351`。
