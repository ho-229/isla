# Stage 4.1 v1 确认实验报告（`5540..=5551`）— `2/6 PASS`（诚实记录，核心因果差距显著）

- 日期：2026-12-08
- 预注册文档：[stage4-1-prereg-zh.md](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage4-1-prereg-zh.md)（冻结 commit `c420a70`）
- 原始 JSON：[stage4-1-results.json](file:///run/media/ho229/Document/Projects/rust/isla/docs/stage4-1-results.json)
  - SHA-256：`081e70c21418903521e6d005d8a1de9ff0c30f46f72730b285cb5d276741983e`
- 确认种子：`5540..=5551`（12 颗全新未见种子；已查看，后续 `v2` 须用 **`5640..=5651`**）
- 远端运行：`ho229@192.168.0.102`（`--threads 32`，耗时 `9.97s`，`/tmp/isla-s41` 已清理 `REMOTE_CLEAN`）
- 工程验证：`RUSTFLAGS="-D warnings"` **0 警告**；`25/25` 单测通过；`VERIFY_OK envs=14 graph_modes=2`；`percept.rs=468 (≤470)`、`vision.rs=580 (≤595)`、`lib.rs=644 (≤655)`、`isla-core=4,148 (≤4,185)`；仅 **1 个 `pub struct Agent`**；`graph/zone/events/agency/stream` **0 字节改动**。

---

## 1. 总表（主线 `SpikingBinary` 与参照 `SparseScalar` 分开报告）

### 主线 `Mode::SpikingBinary`（`2/6 PASS`）

| 门 ID | 结果 | 关键指标（`5540..=5551`） |
|---|---|---|
| `S41_episodic_oneshot` | **FAIL** | `0/12`（主因 `novel_max=0.601 >= 0.25` 与 `mem_auth=0.00`）；**但行为准确率差距极大**：**`full=0.903 (1st_ret=0.792)`** vs **`no_epi=0.236 (+66.7pp)`** vs **`no_dg=0.340 (+56.3pp)`**（`6/12` 种子 `full=1.00, 1st_ret=1.00`） |
| `S41_episodic_conflict` | **FAIL** | `0/12`（`hce=0/12, conf=0.47→0.47` 完全未变、`noise=0.00→0.00`、`r0_post=0.146, r1_keep=0.979`） |
| `S41_effort_detour` | **FAIL** | **`8/12`**（差 3 颗过 `11/12`）：`open_R=0.906`、`mud_S_2h=0.723`（`net=+16.30` vs `nocost=+12.60` **[12/12 净赢]**）；**绕行 `detour_2h=0.993`（`net=+17.27` vs `nocost=-6.06` `[+23.33]`）** |
| `S41_goal_rev_vcost` | **FAIL** | `0/12`：`pre_A=0.964, haz=0.028`、`v_eff cost=7.48` vs `nocost=14.40 (-48%)` vs `alw=68.28 (9.1×)`；未过项为 `post_B=0.297` 与 `norm=6.000`（测试无 `reconnect()` 瞬移触发了正当主动查证） |
| `S41_ro_ckpt` | **PASS** | **`12/12`** |
| `S41_core_regression` | **PASS** | **`no_body=12/12 (0.0000)`**（累计 14 批 **`168/168`** 零虚假自我），**`cross=12/12 (0.9698)`**，**`arcade_wb=0.5821`**（高于 S3.9 `0.5223`，零退化） |
| `S41_vanished_cue_probe` *(探针)* | **WALL** | `ExpectedWall`：**`vanished_cue_acc=0.192`** vs **`visible_cue_ctrl=0.992`（`-80.0pp` 跨拍工作记忆墙）** |

### 参照 `Mode::SparseScalar`（`2/6 PASS`，不计为主线）

| 门 ID | 结果 | 关键指标 |
|---|---|---|
| `S41_episodic_oneshot` | **FAIL** | `0/12`（`full=0.885, 1st_ret=0.854` vs `no_epi=0.236` vs `no_dg=0.337, novel_max=0.601, mem_auth=0.00`） |
| `S41_episodic_conflict` | **FAIL** | `0/12`（`hce=0/12, conf=0.45→0.45, r0_post=0.146, r1_keep=0.979, noise=0.00→0.00`） |
| `S41_effort_detour` | **FAIL** | `8/12`（`open_R=0.906, mud_S_2h=0.731, net=16.27 vs 12.46, detour_2h=0.986, net=17.22 vs -5.99`） |
| `S41_goal_rev_vcost` | **FAIL** | `0/12`（`pre_A=0.964, post_B=0.297, haz=0.028, v_eff=7.48/14.40/68.28, norm=6.000`） |
| `S41_ro_ckpt` | **PASS** | `12/12` |
| `S41_core_regression` | **PASS** | `no_body=12/12 (0.0000), cross=12/12 (0.9656), arcade_wb=0.5545` |
| `S41_vanished_cue_probe` *(探针)* | **WALL** | `vanished_cue_acc=0.187` vs `visible_cue_ctrl=0.992` |

- 单核吞吐（`agent_epi_16x10`）：`SpikingBinary 12,102 ticks/s (82.63 us/tick)`；`SparseScalar 12,823 ticks/s (77.98 us/tick)`。

---

## 2. 初步事后发现（待微诊断确认后冻结 `Stage 4.1 v2`）

1. **`novel_max=0.601`（6/7 输入比特重叠）**：5 个房间地标全用相同 `2×2` 块（`key[16..32]` 占 4 个相同 `1`），加上目标 `patch`（2 个相同 `1`），房间位置 `key[0..16]` 仅占 1 个 `1`——6/7 比特完全重合，导致未见 Room 4 与已见房间在 `sparse_topk` 上共享大量 DG 神经元。
2. **`conflict` 中 `conf_pre == conf_post`（12/12 逐位相同）与 `mem_auth == 0.00`**：须直接打印单种子 `expose_single` 接触帧 `hit_vt`、`self_id`、`contact_epi` 确认精确根因（绝不猜测）。
3. **`norm = 6.000`（测试 bug）**：`stage41.rs::run_v` 正常臂在 `(2,2)` 直接瞬移 `ax=12, ay=7` 未调 `reconnect()`，触发了 `Agent` 正当的主动身体查证。
4. **`effort_detour` `8/12`（`mudS` 差一点 `0.64/0.68/0.68`）与 `rev_verify` `post_B = 0.297`**：`effort` 全部 `12/12` 种子净效用已严格战胜 `no_cost`（`+16.30 vs +12.60`，绕行 `+17.27 vs -6.06`）；`rev_verify` 3 颗 `0.94..1.00`、8 颗 `0.00`（双稳态未触发重访 `B`）。

---

## 3. 下一步

- 按预注册规则保持 `stage4-1-v1` 失败门不变并打 tag；
- 对已查看种子 `5540` 执行只读微诊断定位 `expose_single / mem_auth / post_B` 确切原因，随后冻结唯一 1 轮 `Stage 4.1 v2`（全新未见种子 **`5640..=5651`**）。
