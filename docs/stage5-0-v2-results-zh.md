# Stage 5.0 v2 确认实验报告（`5840..=5851`，已封板）— `5/6 PASS`（本轮 3 项定点修复全部全绿通过；按停止线如实封板）

- 日期：2026-12-08
- 预注册文档：[stage5-0-v2-prereg-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage5-0-v2-prereg-zh.md)（冻结 commit `55f2a3a`）
- 历史对照：[stage5-0-results-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage5-0-results-zh.md)（tag `stage5-0-v1` `3ae66f6`，`5740..=5751`，主线 `3/6 PASS` / 参照 `4/6 PASS`，保持不动）
- 原始 JSON：[stage5-0-v2-results.json](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage5-0-v2-results.json)
  - SHA-256：`63aceea175fabcfdfc2f4ad77e577e96f45ae2086b1c7bb30e0bdaf099647b56`
- 确认种子：**`5840..=5851`**（12 颗全新未见种子；已查看，后续 **Stage 5.1** 须从 **`5940..=5951`** 起步）
- 远端运行：`ho229@192.168.0.102`（`cargo -j 2 --test-threads=1`，`stage50 --threads 32`，耗时 `11.27s`，`/tmp/isla-s50v2` 已清理 `REMOTE_CLEAN`）
- 工程验证：`RUSTFLAGS="-D warnings"` **0 警告**；`26/26` 单测通过（`22 isla-core + 4 isla-bench`，含子集 `V` vs 超集 `L3` E/I 平衡 DG 分离与暗静默单测）；`VERIFY_OK envs=14 graph_modes=2`；`git diff --check` 空。
- 行数与边界：`percept.rs = 476 (≤478)`、`vision.rs = 591 (≤595)`、`isla-core = 4,339 (≤4,345)`；`graph.rs / events.rs / agency.rs / stream.rs / zone.rs / lib.rs` 相对 `v1` **0 字节改动**；全仓仅 **1 个 `pub struct Agent`**。

---

## 1. 总表与 v1 → v2 对比（主线 `SpikingBinary` 与参照 `SparseScalar` 分开报告）

### 主线 `Mode::SpikingBinary`（**`5/6 PASS`**）

| 门 ID | v1 (`5740..=5751`) | v2 (`5840..=5851`) | 结果 | 关键指标（v2） |
|---|---:|---:|---|---|
| `S50_conjunctive_xor_eq` *(未改动)* | `12/12` | `10/12` | **FAIL** | **`xor=1.0000, eq=1.0000`（`12/12` 满分）**、`and=0.90`、`xn10_2h=0.80`、**`occam_max=0.0000`、`dist_max=0.0000`、`null=12/12 (0.0000)`、`single_abl=12/12 (0.0000)`**、`ctrl=0.947 vs rnd=0.502`、`cut=1.00→0.00 (12/12)`；2 颗差线：`s=5840 wrong_pair_max=0.2293`、`s=5846 and_auth=0.6966`（差 `0.0034`，`wrong_max=0.0000`）。*跨 v1+v2 累计 `22/24` 通过。* |
| **`S50_vanished_cue_wm`** | `12/12` | **`12/12`** | **PASS** | 4 房间消失线索 **`1.0000`（`288/288` 满分！）** vs `no_wm = 0.2222` (**`+77.8pp`**)；中局换线索 **`1.0000`（`192/192`）**；跨 `reconnect()` 隔离 **`12/12`** |
| **`S50_cleanup_mem`** | `0/12 \| 11/12` | **`12/12 \| 12/12`** | **PASS** | `oneshot`：**`full=0.9931, 1st_ret=1.0000 (48/48)`** vs `0.2535 / 0.3542`、**`nov_mean=0.0018 (max=0.0039, 12/12 < 0.25)`**、**`mem_auth=1.0000 (min=1.0000, 12/12)`**；`conflict`：**`hce=12/12`、`conf=0.9093→0.3776 (max_ratio=0.4412 < 0.50)`、`r0=0.9896, r1=1.0000`、`noise=0.9930→0.1389 (12/12)`** |
| **`S50_cleanup_cost_rev`** | `10/12 \| 5/12` | **`11/12 \| 12/12`** | **PASS** | `effort`：`open_r=0.9323, mud_s_2h=0.8205`、**`12/12` 净效用全胜 `19.09 vs 15.36`**、`detour_2h=0.9861 (16.98 vs -6.32)`（仅 `s=5850 mud_s_2h=0.692 [18/26]`）；`rev_vcost`：**`pre_a=1.0000 (192/192)`、`post_b=0.9948 (191/192, min=0.9375)`、`haz=0.0000 (0/432)`、`v_eff=7.48/14.40/68.18`、`norm=0.0000 (12/12)`** |
| **`S50_ro_ckpt`** | `12/12` | **`12/12`** | **PASS** | 无动作零更新、只读查询零变异、跨 `missing/reconnect` 检查点逐字节一致 |
| **`S50_core_regression`** | `no_body 12, cross 12, wb 0.4357` | **`12/12 + 12/12, wb=0.4997`** | **PASS** | **`no_body=12/12 (0.0000)`**（累计 17 批 **`204/204`** 零虚假自我）、**`cross=12/12 (0.9697)`**、**`arcade_wb=0.4997`** |
| `S50_xor3_wall_probe` *(探针)* | `0.0000` | **`0.0000`** | **WALL** | `ExpectedWall`：3 阶 `XOR(1,3,5)` 严格 `0.0000` |
| `S50_long_blank_wm_probe` *(探针)* | `0.0417` | **`0.0000`** | **WALL** | `ExpectedWall`：`65` 拍空白延迟 `acc=0.0000, wm_active=0/12` |

### 参照 `Mode::SparseScalar`（**`5/6 PASS`**，不计为主线）

| 门 ID | 结果 | 关键指标 |
|---|---|---|
| `S50_conjunctive_xor_eq` | **FAIL** | `10/12`（与主线同两颗差线：`s=5840 wrong_max=0.2293`、`s=5846 and_auth≈0.70`；`xor/eq=1.00, occam/dist/null/single_abl=0.0000, ctrl=0.947, cut=12/12`） |
| `S50_vanished_cue_wm` | **PASS** | `12/12`（`vanished_4r=1.0000 vs 0.2222, mid_switch=1.0000, reconnect_iso=12/12`） |
| `S50_cleanup_mem` | **PASS** | `oneshot=12/12 (full=0.9931, 1st=1.0000, nov_max=0.0039, ma=1.0000)` \| `conflict=12/12 (c=0.9093→0.3776, r0=0.9896, r1=1.0000, ns=0.9911→0.1390)` |
| `S50_cleanup_cost_rev` | **PASS** | `effort=11/12 (R=0.9323, mudS=0.8269, net=19.10 vs 15.40 [12/12], det=0.9861)` \| `rev_vcost=12/12 (A=1.0000, B=0.9948, haz=0.0000, veff=7.48/14.40/68.25, norm=0.0000)` |
| `S50_ro_ckpt` | **PASS** | `12/12` |
| `S50_core_regression` | **PASS** | `no_body=12/12 (0.0000), cross=12/12 (0.9773), arcade_wb=0.4908` |

- 单核吞吐（`conj_8ch_lag6`，`16,384` 拍）：`SpikingBinary 25,051 ticks/s (39.92 us/tick)`；`SparseScalar 29,892 ticks/s (33.45 us/tick)`。

---

## 2. 因果验证与诚实权衡

1. **三项定点修复全部在新种子上获得强因果确认**：
   - E/I 平衡 DG 颗粒细胞窗口（[percept.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/percept.rs)）一举消除了真子集 `V` vs 超集 `L3` 的串扰：`rev_vcost` 从 `5/12 (post_b=0.474)` 跃升至 **`12/12 (post_b=0.9948, haz=0.0000)`**，`novel_conf` 最大值从 `0.2699` 压至 **`0.0039`（`< 0.25` 裕度 64×）**，`conflict` 从 `11/12` 升至 **`12/12`（`max_ratio=0.4412`）**。*诚实代价*：对离散键的 1-bit 抖动敏感，平滑视觉泛化继续由保持线性的 `AppearanceValenceNet` 负责。
   - `cell_effort` `0.25/0.75` + `0.9996`（[vision.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-core/src/vision.rs)）将 `effort` 推至 **`11/12 (mud_s_2h=0.8205)`**（`12/12` 净效用全胜）。
   - 交错平衡探测（[stage50.rs](file:///run/media/ho229/Document/Projects/rust/isla/crates/isla-bench/src/stage50.rs)）将 `oneshot.mem_auth` 恢复至 **`1.0000`（`12/12` 满分）**。
2. **关于 `S50_conjunctive_xor_eq` `10/12`（未改动 `zone.rs`）**：
   - 在 `v1` 为 `12/12`、本轮 `v2` 为 `10/12`（合计 `22/24`），`xor_1_4` 与 `eq_2_5` 在全部 `24/24` 种子上均为 `1.0000`，`occam_max / dist_max / null_max / single_abl` 在全部 `24/24` 种子上均为 `0.0000`，`cut` 为 `24/24`。
   - `s=5840` 出现一次瞬时错误滞后对 `wrong_pair_max = 0.2293`（可能源于 `and_1_4` 的非零边际 `(1, k)` / `(k, 4)` 短暂波动胜过 `H_single`，未做 trace 暂标待验），`s=5846` 的 `and_auth = 0.6966` 略低于 `0.70`。
   - 按冻结止损线 **不改阈值、不刷 `v3`**，如实封板提交并打 tag **`stage5-0-v2`**，立即转入第 2 步 **Stage 5.1（攻克墙 2：无色刚性推挤身体/工具双向解耦，全新种子 `5940..=5951`）**。

*(声称边界：所有结果均为工程功能性实验，不宣称生物等价性或主观体验。)*
