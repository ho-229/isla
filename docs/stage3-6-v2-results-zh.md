# Stage 3.6 v2 确认评测报告（`ReafferenceField` 统一 `Agent`）

- 日期：2026-12-08
- 冻结预注册：[stage3-6-v2-prereg-zh.md](stage3-6-v2-prereg-zh.md)（commit `1e9bdec`，SHA-256 `85c7d9492941724bd610650db1b517e6f88a9be01fb6b42f1a468d6243b4179c`）
- 原始结果 JSON：[stage3-6-v2-results.json](stage3-6-v2-results.json)（SHA-256 `57df04ac89530c19ab6076b456c0d6db6de519027befa6b47324b45cd47da6ce`）
- 历史 v1 记录保持原判不动：[stage3-6-results-zh.md](stage3-6-results-zh.md)（tag `stage3-6`，种子 `4340..=4351`，6/8 PASS）
- 未见确认种子：**`4440..=4451`**（12 颗；未放宽阈值、未挑种子、未重跑；`2340..=4451` 均已查看，下次未见种子起点 **`4540..=4551`**）
- 运行环境：`ho229@192.168.0.102`（纯 CPU，`--threads 32`，`--locked --offline`，`RUSTFLAGS="-D warnings"`，耗时 `27.84s`；远端 `/tmp/isla-s36v2` 已清理）

---

## 1. 总判定与工程核验

- **主线 `Mode::SpikingBinary`（1-bit 稀疏脉冲）：6/8 冻结门 PASS（全部 6 门均 `12/12` 满分，含 `async` 60/60 零卡停），2/8 如实保留 FAIL**（`S36_agent_cross` `10/12`、`S36_agent_arcade` `0.1841`）。
- **参照 `Mode::SparseScalar`（连续 `sigmoid` `top-k`，仅作对照）：7/8 PASS**（`S36_agent_cross` `11/12` 过线，但 `async tri` `10/12` 弱于脉冲 `12/12`），`S36_agent_arcade` FAIL。
- **静态工程门（全通过）**：`agency.rs = 479 ≤ 500`、`isla-core = 3,578 ≤ 3,600`、`vision.rs` 零 `fn controllability`、`agency.rs` 零 `extract_blobs`/`Track`、唯一 `Agent`、`graph/zone/events` **0 改动**、**0 警告**、单测 **20/20**、`VERIFY_OK`。

---

## 2. 冻结门总表（`4440..=4451`，唯一统一 `Agent`）

| 门 ID | 主线 `SpikingBinary`（v2） | 参照 `SparseScalar`（v2） | 判定（主线） |
|---|---|---|---|
| `S36_agent_no_body` | **`12/12` 全 `0.0000`！**（`false_self=0.0000`，静态/抖动/自动卷轴全 `0.000`） | `12/12` 全 `0.0000` | **PASS** |
| `S36_agent_cross` | **`10/12`**（较 v1 `9/12` 升 1 颗，距 `11/12` 差 1 颗）：`true = 0.9405`、**`wrong = 0.0112`**、`la = 0.924`、`cross = 88.4`、`post = 0.9481`（双手 `0.7954`）。未过 2 颗：`4447 (true=0.887, wrong=0.011, la=1.000, cross=90)`、`4449 (true=0.872, wrong=0.017, la=0.093, cross=130)` | `11/12`（`0.9454, la=0.998`） | **FAIL** |
| `S36_agent_first_person` | **`12/12` 满分（0 像素主体）**：`ego=[1.00,1.00,1.00]`、`ret=1.8, hb=1.8`、`loc=0.000`、预测 **`1.0000`**、纯抖动 `0.000`、导航 **`418.2` vs `19.8`（`21.1×`）** | `12/12` | **PASS** |
| `S36_agent_offscreen` | **`12/12` 满分 `1.0000`！** 屏外 **`1.0000`**（诱饵差 `+0.637`）、4×4 遮挡 **`1.0000`**、内置盲走回屏 **`1.0000`**（随机 `0.2188`） | `12/12` | **PASS** |
| `S36_agent_async` | **5/5 子项全 `12/12 = 60/60` 零卡停！** `id 0.976 (+357)`、`rot 0.986`、`tri 0.983`、`rev 0.986/0.992/0.978`、`sacc 0.985 vs 0.512`、`sf=0.992, rsp=0` | `tri 10/12 (0.944)`，其余 `12/12` | **PASS** |
| `S36_agent_grid_rot` | **`12/12` 满分！** `diff=12/12, zw=12/12`、**`a2_ct = 1.000`**、`jumps=0`、净分 **`[+92.0, +88.9, +96.2]`** | `12/12` (`1.000`, `[+89.0,+90.2,+96.1]`) | **PASS** |
| `S36_agent_arcade` | **`0/12` 接球 FAIL**：`wb 0.1841 (pad=0.724, bfp=0.084, sf=0.181, w=245.5/l=86.5)`、`ws 0.2308 (pad=0.723, w=174/l=68)`、`bs 0.1844 (pad=0.676, w=155/l=69)`、`bb 0.2387 (pad=0.696, w=251/l=87)` | `wb 0.2075 (pad=0.730, sf=0.193)` | **FAIL** |
| `S36_eng` / `S36_ro_ckpt` | **`12/12`**；单核吞吐 `arcade 27,472 ticks/s`（快于参照 `27,063`）、`async_saccade 9,226 ticks/s` | `12/12` | **PASS** |

---

## 3. 诚实证伪与下一步核查要求

- **被证实**：`n_on == 1` 拆分拍跳过确实提升了 `S36_agent_cross` 权限稳定性（主线 `la: 0.865 → 0.924`，`9/12 → 10/12`，`wrong: 0.0139 → 0.0112`；参照线升至 **`11/12` PASS**，`la = 0.998`）；同时主线 `S36_agent_async` 达成 **60/60 全满分**、`S36_agent_grid_rot` 连续两轮 `12/12` **`a2_ct = 1.000`**。
- **被证伪**：v2 事前假说“`ArcadeWorld` 的 `l = 116.8` 来自 `k_dir == (0,0)` 中性键弃权未跳过”**未能消除 `local_losses`**（`w/l` 仅随 `key_streak >= 4` 等比例从 `300.5/116.8 [2.57:1]` 变为 `245.5/86.5 [2.84:1]`，`sf` 仍为 `0.181`）。
- **待实测核对（不盲猜）**：下轮改代码前，须先在**已查看种子 `4440`** 上直接打印前 30 条 `local_gate` 记 `loss` 的真实拍日志 `(tick, clean_a, key_streak, k_dir, ps[d], d_obs, ew, es, rigid_trail/leading, is_paddle_vs_ball)`，区分究竟是：(1) `Stay (a=1)` 被单次滑行 `0.35+0.25` 误训出了 `k_dir != (0,0)`；(2) `EDGE_WIN = 4` 在快速反转后把旧方向边缘与新按键错配；还是 (3) 偶发球/挡板接触误触发。
