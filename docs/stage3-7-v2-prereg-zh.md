# Stage 3.7 v2 预注册方案（已冻结）：修复 `decay_absent` 过度抹零与 `ps_conf >= 0.55*p` 离散回退

- 日期：2026-12-08
- 状态：**已冻结**（先冻结提交，后改代码；Stage 3.7 唯一允许的 1 轮诊断修复，跑完无论结果如实封板并转入 **B 部分：主动查证与控制权交还**）
- 回退基线：commit `c591fa7`（tag `stage3-7-v1`，`4740..=4751`，`7/11 PASS` 保持不动）
- **全新未见确认种子**：**`4840..=4851`**（12 颗；`2140..=4751` 均已查看，禁止复用）
- **核心门控不变**：`AuthorityGate` 二阶 Beta + Page-CUSUM 公式与全部参数（`γ=0.97, PRIOR=1.2, Z_LCB=1.96, LCB_SPAN=0.22, P1=0.68, H_VOL=4.5`）**保持零改动**；全部 **11 项行为门阈值与 v1 逐字一致，不做任何放宽**。

---

## 基于 v1 事后诊断（`diag_s37`，`4740/4741/4745/4747`）的仅 2 项精准修复

1. **修复 `ArcadeWorld` 滑行清空 `belief` + `decay_absent(0.92)` 抹零（[agency.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/agency.rs) & [percept.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/percept.rs)）**：
   - *v1 因果证据*：二阶门控已把负样本撤权压至仅 `2–3` 次/16,384 拍（`15..30` 次孤立单错全 `0` 撤权），但 `decay_absent(0.92)` 导致了 **`1,332..9,751` 拍**失明（`s=4747` 占 `81%`），并把 `exp_err` 抹回 `0.47..0.50`。
   - **(1a) 像素局部滑行延续（0 物体追踪器）**：在 `transport_belief` 处，当 `k_dir == (0, 0)`（按键切换前 2 拍滑行或 `Stay`）、`prior_peak = (px, py)` 在屏内非遮挡且刚熄灭（`curr[px,py] == 0`）时，若其 `4` 邻格存在唯一延续亮像素（`prev1 == 1 && curr == 1`，刚体尾像素脱落）或沿自身慢速速度迹 `(vel_x, vel_y)`（`vel_age <= 48`）唯一亮像素，则将 `belief` 局部平移 1 格；若主体真正消失（邻格全灭），仍清空为 `0` 并走缺席衰减。
   - **(1b) 缺席衰减按执行器尺度缩放 + 保留已学误差率尺度**：
     - `agency.rs` 缺席衰减改为 `0.92f32.powf(1.0 / f32::from(self.cfg.base_hold))`（`base_hold=1` 仍为 `0.92`，`base_hold=6` 为 `0.9862`，半衰期 ~50 拍，真消失约 ~150 拍内仍干净撤权 `< 0.30`）；
     - `AuthorityGate::decay_absent(factor)` 只衰减认知样本量 `(win_m, loss_m, cusum)`（令 `epistemic_se()` 扩大、自然退回 `authority = 0.0`），不再把已学到的经验噪声基线 `(err_m, var_m, cnt_m)` 抹回 `0.50`（未观察不等于通道变吵）。
2. **回退 v1 已证伪（H3）的 `ps_conf >= 0.55 * ps[d]` 与离散远像素降权（[agency.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/agency.rs)）**：
   - *v1 因果证据*：`ps_conf >= 0.55 * ps[d]` 在 `p[d]≈0.98` 时要求 `top1-top2 ≥ 0.54`，封锁 `H=256` 偶发哈希重叠的离散键，导致同种子 `first_order` 消融在 `cross` 上从 `9/12` 暴跌至 `1/12`、`offscreen 4745/4751` 为 `0.000`。
   - 恢复 `stage3-6-v4` 已验证的 `min_conf`、`dw` 与 `at_border`（保留平滑的 `hold_scale = 1.0 / sqrt(base_hold)` 共同责任学习率），并如实记入工程说明：消除 `base_hold > 1` 的 `min_conf` 需待后续用去相关/正交动作编码替换随机哈希 `SparseMap`，而非靠 `0.55 * ps[d]` 截断。

---

## 冻结验收门（11 项，全部行为阈值与 v1 逐字一致，种子 `4840..=4851`）

- `S37_noise_vs_shift`：`12/12`（且 `p10 → 85%` 均值 `≤ 5.0`）
- `S37_calibration`：`12/12`
- `S37_l3_revoke`：`≥ 11/12` 且 `s2_full > s2_always_on`
- `S37_agent_no_body`：`12/12`（`≤ 0.02` / 全 `≤ 0.10`）
- `S37_agent_cross`：`≥ 11/12`（`true ≥ 0.90, wrong ≤ 0.05, end_local_auth ≥ 0.70`）+ 同种子 `first_order_gate` 消融
- `S37_agent_first_person`：`≥ 11/12`
- `S37_agent_offscreen`：`≥ 11/12`
- `S37_agent_async`：`5/5` 子项全 `≥ 10/12`、`sacc > no_mc`、`respawn == 0`
- `S37_agent_grid_rot`：`diff ≥ 10/12, zw == 12/12`，三段净分均 `> +30`
- `S37_agent_arcade`：`wall-bottom` 2h 接球均值 `≥ 0.50`、`pad ≥ 0.75`、`ball_fp ≤ 0.10` + 四球场与同种子 `first_order_gate` 消融
- `S37_ro_ckpt` & 工程边界：`12/12` 只读与中途存档；`agency.rs ≤ 500` 行；`isla-core ≤ 3,660` 行；仅 **1 个 `pub struct Agent`**；`graph.rs / zone.rs / events.rs / vision.rs` **0 字节改动**；`0` 警告、全单测通过、`VERIFY_OK`。

- **停止条件**：本轮 v2 无论 `11/11` 或仍有未达线门，均**立即如实封板打 tag `stage3-7-v2`**，不再开 v3，直接进入 **B 部分（主动查证、控制权交还与换体迁移）**。
