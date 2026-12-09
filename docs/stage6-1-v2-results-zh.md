# Stage 6.1 实验结果（v2，已封板 — 双模式均 `5/5 PASS`）

- 日期：2026-12-09
- 预注册方案：[stage6-1-v2-prereg-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage6-1-v2-prereg-zh.md)（冻结 commit `6140da3`；历史 `v1` 证据 [stage6-1-results-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage6-1-results-zh.md) / tag `stage6-1-v1` `9a1f9c2` 完整保留、不改判）
- 确认种子：**`6740..=6751`**（12 颗全新未见种子；`2140..=6651` 均未复用）
- 原始证据：[stage6-1-v2-results.json](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage6-1-v2-results.json)
  - SHA-256：`381dcec26b2bf737a1983a5dd4f6d9074872501427af1875751e86fa2d6b2aed`
- 核心改动量：**`isla-core` 零字节改动**（`4,776 ≤ 4,798` 行不变，唯一 `pub struct Agent` 位于 [lib.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/lib.rs#L157)）；仅改 [stage61.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-bench/src/stage61.rs)（4 步含转弯真实 re-anchor、无桥消融改测同种子 `4×75` 闭环控制分、探针改用正交中心带 `XOR(4<=ax<12, a_bit)`）。
- 远端执行：`ho229@192.168.0.102`（`RUSTFLAGS="-D warnings"`，`--threads 32`，耗时 `21.88s`；远端已清理 `REMOTE_CLEAN`）

---

## 1. 工程验证

- **单测**：`27/27 PASS`（`isla-core` `23/23` + `isla-bench` `4/4`，`0` 警告）。
- **环境检查点校验**：`VERIFY_OK envs=14 graph_modes=2`。

---

## 2. 冻结验收门结果（双模式均 **`5/5 PASS`**）

### 主线：`Mode::SpikingBinary` — **`5/5 PASS`**

| 门 ID | 判定 | 关键指标（`6740..=6751`） |
|---|---|---|
| `S61_relevance_gated_wm_4choice` | **PASS** | **`12/12` (`rc=12/12`)**（v1+v2 累计 **`24/24`**） \| `160t` 4 选一 **`1.000 vs pas=0.250 [+0.750]`** \| `T4` 3 次干扰 **`1.000 vs ungated=0.250 [+0.750]`**（`rej >= 48`） \| 真切换 `sw=1.000` \| **Kamin 阻断 `0.958 [min 0.917]`**（`rel_mx=0.0044`, `promos=0/12`） \| **反作弊 1-shot 晋升**（`promo_cnt=1` 全 `12/12`）：**`t4=1.000` 且 `r0=1.000`** |
| `S61_2d_bridge_xor_utility_plan` | **PASS** | **`12/12`**（无桥消融 `abl_ctrl<=0.65: 12/12`, `abl_xc0_mx=0.0000`） \| `body=1.00 c0=1.00 c1=1.00 g0=1.00 wg_mx=0.0000 n_mx=0.0000` \| 零 `ch0` 零目标提示纯效用闭环 **`ctrl=0.954 [0.933..0.975]` vs `nobridge=0.493 [0.447..0.535]` (`[+0.461]`) vs `rnd=0.494`**（`L=142 / R=142`） |
| `S61_2d_proximity_2step_lock` | **PASS** | **`11/12`**（`abl=12/12 mx=0.0000`） \| `body=1.00 unl=1.00 ch=1.00 goal=1.00 r_mx=0.0000` \| `plan(adj=0: 12/12, unl=2: 12/12, far=None: 11/12)`（唯一失手 `s=6749` `far=Some(3)`，仍拒绝无用 `a=0`） |
| `S61_ro_ckpt_and_null_bridge` | **PASS** | **`ro_ckpt=12/12`** \| **`null=12/12`**（`body_mx=0.0000, ext_mx=0.0000, goal_mx=0.0000`） |
| `S61_core_regression` | **PASS** | **`no_body=12/12 (0.0000)`**（**连续 26 批 `312/312`**）、**`cross=12/12 (0.9623)`**、**`arcade_wb 0.5372 vs 0.5372 (max_abs_diff=0.000000)`** |

### 参照（仅作对照，不替代主线）：`Mode::SparseScalar` — **`5/5 PASS`**

- `wm_4choice 12/12`（`1.000/1.000/1.000`, `kamin=0.965`）、`bxor 12/12`（`ctrl=0.954 vs nobridge=0.493`）、`prox 12/12`（`adj=0: 12/12, unl=2: 12/12, far=None: 12/12`, `abl=12/12`）、`ro_null 12/12`、`core_reg`（`no_body=12/12`, `cross=12/12 [0.9589]`, `arcade_wb 0.4571 vs 0.4571 [max_abs_diff=0.000000]`；主线 SB 在 Pong 上领先参照 `+8.0pp`）。

### 下一代诊断墙探针（`ExpectedWall`）

- **`S61_familiar_distractor_wm_wall_probe`**：双模式均 **`keep_r0=0.000, follow_r1=1.000`**（熟悉且有效用经验的 `R1` 作为合法切换接纳）。
- **`S61_fine_coord_bridge_wall_probe`**：双模式均 **`xc_max=0.0000`**（正交中心带 `XOR(4<=ax<12, a_bit)` 在跨通道合取区严格不可见；`st_max=1.0000` 为末段停留中心带内的单滞后局部退化；另 `v1` 的 `XOR(ax%2, a_bit)` 被 `ChannelAgency` 自行发现为 2D 网格奇偶守恒 toggle）。

### 单核吞吐（`bridge_2d_4ext_4int`，`16,384` 拍）

- `Mode::SpikingBinary`：**`7,974 ticks/s`（`125.41 us/tick`）**
- `Mode::SparseScalar`：**`8,264 ticks/s`（`121.01 us/tick`）**

---

## 3. 诚实边界声明

- `ctx_rel + wm_cand` 与 `bridge_2d_to_stream` 为工程预测误差门控锁存与 4-bit 粗内部自桥接，不宣称生物前额叶/基底节等价；仅检验功能性注意、自我监测与因果归属，主观体验仍作开放问题；内生节律仍报告 `UnavailableNoLocalCycle`。
- 下一步路线图进入 **Stage 6.2（残差驱动的按需稀疏招募，击穿 3 阶 `XOR3` / 同时双钥匙前置条件墙并支持 32–64 路大流扩展，全新种子 `6840..=6851`）**。
