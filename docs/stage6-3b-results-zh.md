# Stage 6.3b v1 冻结结果报告（全新未见种子 `7240..=7251`）

- **预注册**：[stage6-3b-prereg-zh.md](stage6-3b-prereg-zh.md)（冻结提交 `ce99e1d`）
- **原始结果 JSON**：[stage6-3b-results.json](stage6-3b-results.json)（SHA-256: `05d140e3baa85aa1b9ea0c17960ef96c59033ba1a099525f7e8d38b8b04237a2`）
- **本地验证**：`31/31 PASS`（`isla-core` `27/27` + `isla-bench` `4/4`，`-D warnings` 零警告），`VERIFY_OK envs=14 graph_modes=2`，`isla-core` 共 `5,228` LOC（`agency.rs 594 ≤ 595`，`planner2d.rs 189 ≤ 190`，`lib.rs 802 ≤ 810`，总计 `≤ 5,250`；单 `pub struct Agent`）。
- **历史不改判声明**：`stage6-3-v1/v2` 的失败门与结果文件 `0 bytes diff` 保持原样；本轮 `v1` 的 `FAIL` 门同样原样保留不改判。

---

## 1. 冻结门总表（`7240..=7251`，12 个全新未见种子）

### 主验收线：`Mode::SpikingBinary`（**3/4 PASS**）

| 门 ID | 判定 | 关键指标 |
|---|---|---|
| `S63b_multislot_body_ABCA` | **PASS** | `grid=12/12`（`g3=12/12, b3=12/12`, `A2=76.7` vs `nobslots=54.8` vs `1slot=52.8`; **`a2_e250=13.3` vs `nobslots=0.5` [`26.6×`] vs `b_e250=1.9` [`7.0×`]**）; `no_body_bs=12/12 (0.0000)` |
| `S63b_unconfounded_key_door_and_chain3` | **FAIL** | `2room3k=9/12`（`s1=11.7, clean=11.7, rev=9.8` vs `noplan=2.6`）；**`chain3=11/12`（`11.6/12` vs `noplan=1.7`，零 `0/12` 死锁！）**；无回退 `tool=12/12 (61.8)`、`swamp=12/12 (11.8)`、`lwall=10/12 (22.4)` |
| `S63b_3ctx_dg_abca_retention` | **PASS** | `dg3=12/12`（`acc=1.000` vs `nodg=0.500, rej=6.0`）；`stream3=12/12`（`ret=3.0, nmx=0.0000`） |
| `S63b_ro_ckpt_and_core_regression` | **PASS** | `ro=12/12`（11 部件 + `body_slots` + `p2d`）；**`no_body=12/12 (0.0000)`（累计 `372/372`）**；`cross=11/12 (0.9605)`；`arcade_wb=0.5366 vs 0.5366 (diff=0.000000)` |

### 对照参考（仅参考，不替代主线）：`Mode::SparseScalar`（**3/4 PASS**）

| 门 ID | 判定 | 关键指标 |
|---|---|---|
| `S63b_multislot_body_ABCA` | **FAIL** | `grid=9/12`（`g3=12/12, b3=12/12`, `A2=75.8` vs `57.2` vs `40.7`; `a2_e250=13.7` vs `0.5` vs `2.0`; 3 种子边界略低：`7240 a2e=6, 7244 a2e=7, 7251 C=3`）；`no_body_bs=12/12 (0.0000)` |
| `S63b_unconfounded_key_door_and_chain3` | **PASS** | `2room3k=10/12`（`s1=11.7, clean=11.7, rev=10.2` vs `2.9`）；**`chain3=12/12`（`11.6/12` vs `1.5`）**；无回退 `tool=11/12 (56.4)`、`swamp=12/12 (11.8)`、`lwall=11/12 (25.5)` |
| `S63b_3ctx_dg_abca_retention` | **PASS** | `dg3=12/12`（`acc=1.000` vs `0.500, rej=6.0`）；`stream3=12/12`（`ret=3.0, nmx=0.0000`） |
| `S63b_ro_ckpt_and_core_regression` | **PASS** | `ro=12/12`；`no_body=12/12 (0.0000)`；`cross=12/12 (0.9633)`；`arcade_wb=0.5243 vs 0.5243 (diff=0.000000)` |

### 单核吞吐基线（Stage 6.4 事件驱动加速前基准）

- `SpikingBinary` `planner2d_16x10_tool`: `1,294 ticks/s`（`772.99 us/tick`）
- `SparseScalar` `planner2d_16x10_tool`: `1,313 ticks/s`（`761.78 us/tick`）

---

## 2. 事后失败定位（为 `stage6-3b-v2` 提供精确因果依据）

主线 `SpikingBinary` 唯一未通过项为 `2room3k=9/12`（仅差 1 个种子达 `10/12`）：
- `7247`：`s1=12, clean=12, rev=11`，仅因盲走对照 `noplan=9` 偶然高分未满足 `+4` 差值；
- **`7249` 与 `7251`**：`s1=12, clean=12`，但反转后 **`rev=0`**（`SparseScalar` 同样在 `7249/7251` 出现 `rev=4 / 0`）——根因明确：**单元素 `last_failed_patch: Option<[u8; PATCH_DIM]>` 在 3 键反转中产生 2-键往复循环**。当 `kv` 在反转后失效写入 `-0.85` 且记为最近失败斑块，下一回合若先踩常驻诱饵 `kl`，`last_failed_patch` 被 `kl` 覆盖，随后下一回合 `kv` 解除惩罚再次先于 `kh` 被选中，形成 `kv ↔ kl` 无限乒乓而始终未尝试第 3 个键 `kh`。
- **对策（冻结入 `stage6-3b-v2` 预注册，全新未见种子 `7340..=7351`）**：将 `last_failed_patch: Option<_>` 扩展为有界失败集合 `failed_patches: Vec<[u8; PATCH_DIM]>`（上限 `8`，任一使能器成功 `dist_off >= 1` 时清空；所有失败过的斑块均受 `-0.45` 排序惩罚），从机制上消除多诱饵反转的 2-键往复乒乓。
