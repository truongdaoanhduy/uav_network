# KẾ HOẠCH HỢP NHẤT SỬA LỖI TẬN GỐC (PHASE 4 DUAL-FIX SYNTHESIZER) — V387 DOMAIN Y2

> **Phân hệ:** Active Neighbor82 Pipeline, World Wrappers, Hybrid MATD3/MASAC, Replay Buffers, Masked Adam, Precision/Optimization & Checkpointing
> **Nguồn sự thật duy nhất:** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v387_arbiter_reports/domainY2_arbiter.md`
> **Tổng hợp từ:** `domainY2_fixA.md` + `domainY2_fixB.md` + đối chiếu trực tiếp mã nguồn V387 (`READ-ONLY`)
> **Độ phủ:** **26/26** vấn đề đã xác nhận (`Y2-C01` .. `Y2-C26`), phân tách rạch ròi:
> - **Nhóm 1 — `CODE_BUG` (21 vấn đề Active/Shared, bắt buộc vá):** Wave 0 (7 lỗi CRITICAL/HIGH/Regression) + Wave 1 (14 lỗi Core/Active).
> - **Nhóm 2 — `RESEARCH_DESIGN` (3 vấn đề: `Y2-C07`, `Y2-C09`, `Y2-C15`):** Thiết kế dưới dạng **cờ ablation / config opt-in (`use_*` / `enable_*`)**, giữ nguyên hành vi baseline V387 khi chưa bật.
> - **Nhóm 3 — `LEGACY` / `DEAD_CODE` (2 vấn đề: `Y2-C25`, `Y2-C26`):** Đánh dấu rõ để không tốn công vá nhầm nhánh không chạy; chỉ áp dụng khi dùng làm baseline đối chứng.
> - **Loại trừ tuyệt đối (3 `ARBITER_REJECTED` — KHÔNG sửa):** `Y2-R01` (`metrics_v313.py`), `Y2-R02` (`precision.py` nhánh `applied += 1`), `Y2-R03` (`canonical_continuous.py`).

---

## 1. BẢNG PHÂN GIẢI XUNG ĐỘT A vs. B & PHÂN LOẠI (26/26 VẤN ĐỀ)

| Mã lỗi | Nhóm | Mức độ | Trạng thái V387 | So sánh Fix A vs. Fix B & Quyết định hợp nhất | Wave |
|---|---|---|---|---|---|
| `Y2-C01` | `CODE_BUG` | `CRITICAL` | `REGRESSION_V387` | Đồng thuận 100%: sửa `targets_c.append(target_c.sum() / count)` tại `masac/learner.py:403`. | Wave 0 |
| `Y2-C02` | `CODE_BUG` | `HIGH` | `PARTIAL_FIX_V387` | Đồng thuận: lọc `eligible` cho `share_actor_parameters=True`, mask `expected_q` bằng `next_alive`, mask `_sample()`. **Hợp nhất A+B** vào `learner_update_utils_v388.py` (gồm cả `rf = -1.0` khi dead/`not learn_power` của A). | Wave 0 |
| `Y2-C03` | `CODE_BUG` | `HIGH` | `REGRESSION_V387` | Đồng thuận 100%: đổi `counts.get(key, int(state['episodes']) - 1) + 1` thành `counts.get(key, 0) + 1` tại `one_hop_episode_metrics_v383.py:42`. | Wave 0 |
| `Y2-C04` | `CODE_BUG` | `HIGH` | `REGRESSION_V387` | A đề xuất `flight_tol_j = max(1e-3, 5e-4 * prop.size)`; B kiểm tra per-world `world_prop < -2e-3` và tổng `-2e-3 * envs`. **Hợp nhất A+B:** check `world_prop < -2e-3` trong ledger **và** xuất `flight_tol_j = max(1e-3, 5e-4 * float(prop.size))` cho L296. | Wave 0 |
| `Y2-C06` | `CODE_BUG` | `HIGH` | `PARTIAL_FIX_V387` | Đồng thuận 100%: snapshot `neighbor82_gcs_metrics` trước `auto_reset_gpu()` ở `t == end_step - 1`, và tách bộ đếm `valid_*` trong `one_hop_metrics_v387.py` để 1 episode lỗi không xóa trắng PDR/delay. | Wave 0 |
| `Y2-C08` | `CODE_BUG` | `HIGH` | `UNFIXED_IN_V387` | **XUNG ĐỘT:** A giữ canon ABI `[0.025, 0.5] W` cho cả obs & critic/replay; B đổi ngược critic/replay/`one_hop_action_units_v383.py`. **Chọn A** để không vỡ ABI V371–V383 + đặt `init_prior_w = min(POWER_REF, max_learned_power_w)`. | Wave 0 |
| `Y2-C10` | `CODE_BUG` | `HIGH` | `UNFIXED_IN_V387` | Đồng thuận: single-device CUDA RNG, không dùng `torch.from_numpy(uint32)`, check `isfinite` + atomic save, `random.seed(seed)`, check subset khóa Warp. **Hợp nhất A+B** vào `rng_state_v388.py`. | Wave 0 |
| `Y2-C14` | `CODE_BUG` | `HIGH` | `UNFIXED_IN_V387` | Cả hai thêm discrete logit reg và bỏ qua target/metric khi `optimized_actors == 0`. **Hợp nhất A+B:** dùng mean-centered logit reg trên hành động hợp lệ (`mask_i`) và hàng sống (`active_i`). | Wave 1 |
| `Y2-C17` | `CODE_BUG` | `HIGH` | `UNFIXED_IN_V387` | **Chọn `freeze_bn_stats` (A) + `sync_target_module` (B)** trong `learner_update_utils_v388.py` (không đổi chữ ký `DeterministicActor.forward`, giảm LOC `matd3/learner.py`). | Wave 1 |
| `Y2-C18` | `CODE_BUG` | `HIGH` | `UNFIXED_IN_V387` | Đồng thuận: `canonical_continuous` (và `joint_action`) đặt RF về `-1.0`, `MATD3.update_actor` dùng `masked_mean(..., active_i)` và skip nếu `not active_i.any()`. | Wave 1 |
| `Y2-C20` | `CODE_BUG` | `HIGH` | `UNFIXED_IN_V387` | **Chọn A (`last_applied[group]` đặt trực tiếp trong `if/else` của `precision.py`)**, gate `updates`, `actor_updates`, `update_targets()`, `alpha_step`, `critic_gradient_clipped`. | Wave 1 |
| `Y2-C05` | `CODE_BUG` | `MEDIUM` | `PARTIAL_FIX_V387` | Đồng thuận 100%: thêm `'energy_unattributed_radio_j': 0.` vào `sum_fields` và cộng dồn `ledger['unattributed_radio_j']` ở `train_one_hop_power_v365.py:305`. | Wave 1 |
| `Y2-C11` | `CODE_BUG` | `MEDIUM` | `UNFIXED_IN_V387` | Đồng thuận 100%: nhân `float(world.params.dt_s)` vào `sum_fields['active_uav_seconds']` tại `train_one_hop_power_v365.py:311`. | Wave 1 |
| `Y2-C12` | `CODE_BUG` | `MEDIUM` | `UNFIXED_IN_V387` | Đồng thuận 100%: thêm `'replay_capacity'` vào `operational` của `one_hop_cli_v383.py:129`; check `peek_checkpoint_next_step >= end_step` trước khi alloc replay. | Wave 1 |
| `Y2-C13` | `CODE_BUG` | `LOW` | `UNFIXED_IN_V387` | Đồng thuận 100%: xóa import chết `_frame_radio_energy_j_per_world`, `_sample` ở `train_one_hop_power_v365.py:24`. | Wave 1 |
| `Y2-C16` | `CODE_BUG` | `MEDIUM` | `UNFIXED_IN_V387` | Đồng thuận 100%: bỏ `s.now[e] - last >= ROUTE_TTL_US` ở `one_hop_world_v365.py:52`, thống nhất dùng `s.route_expiry[e, u, neighbor] <= s.now[e]`. | Wave 1 |
| `Y2-C19` | `CODE_BUG` | `MEDIUM` | `UNFIXED_IN_V387` | **Hợp nhất A+B:** khóa `(group_idx, param_idx)` + ownership check (`ValueError` nếu param ngoại lai), `step(masks=...)` + `finally: clear()`, tuần tự hóa `pending_masks` trong `state_dict()`. | Wave 1 |
| `Y2-C21` | `CODE_BUG` | `LOW` | `UNFIXED_IN_V387` | Đồng thuận `MIN_GRAD_SCALE = 1.0`. **Chọn A** thêm fail-fast `FloatingPointError` nếu tràn liên tiếp ở sàn `1.0` (giữ `applied += 1` theo `Y2-R02`). | Wave 1 |
| `Y2-C22` | `CODE_BUG` | `LOW` | `UNFIXED_IN_V387` | Đồng thuận: đổi mặc định `UAV_HYBRID_PINNED_STAGING="1"` trên CUDA và thống nhất tham số `replace: bool = True` trên cả `HybridMeasuredReplay` và `JointTensorReplayV383`. | Wave 1 |
| `Y2-C23` | `CODE_BUG` | `MEDIUM` | `UNFIXED_IN_V387` | **Chọn đường FP32 `log_probs` + `valid_mask` (B)** tránh FP16 underflow `probs == 0`, và dùng `argmax` tất định mặc định cho `target_actions()`. | Wave 1 |
| `Y2-C24` | `CODE_BUG` | `LOW` | `UNFIXED_IN_V387` | Đồng thuận: chặn `masac.actor_batch_norm=True` trong `schema.py`, mặc định `state_dict(copy=True)` trong `hybrid_replay.py`, và lưu `rng_state_v388` trong `checkpoints.py`. | Wave 1 |
| `Y2-C07` | `RESEARCH_DESIGN` | `MEDIUM` | `PARTIAL_FIX_V387` | Giữ mặc định V387 (`use_marginal_idle_baseline=False`), thêm switch `use_marginal_idle_baseline: bool = False` và `enable_idle_pa_dc_guard: bool = True` trong `v380_neighbor82_schema.py`. | Ablation |
| `Y2-C09` | `RESEARCH_DESIGN` | `MEDIUM` | `UNFIXED_IN_V387` | Tách bỏ gọi thừa `model.act()` + dead code `* 0.` thành `CODE_BUG` sửa ngay; giữ phân phối XY mặc định và thêm switch `use_uniform_disk_warmup: bool = False`. | Ablation |
| `Y2-C15` | `RESEARCH_DESIGN` | `MEDIUM` | `UNFIXED_IN_V387` | Giữ mặc định V387 (`use_shared_team_critic=False`, `use_epsilon_annealing=False`), mở cờ opt-in cho ablation. | Ablation |
| `Y2-C25` | `LEGACY` | `HIGH` | `UNFIXED_IN_V387` | Nhánh `vanilla.py` / `vanilla_masac.py` không chạy trong Active Neighbor82; chỉ vá khi dùng làm baseline đối chứng (không sửa `canonical_continuous.py` theo `Y2-R03`). | Legacy |
| `Y2-C26` | `LEGACY` | `MEDIUM` | `UNFIXED_IN_V387` | Runner `train_joint_radio_v345.py` & `train_localobs_v376.py`; chỉ vá nếu chạy đối chứng qua entrypoint cũ. | Legacy |

---

## 2. KIẾN TRÚC TÁCH MODULE BẢO ĐẢM `<= 500 LOC/FILE`

Đo đạc trực tiếp trên `V387_FULL_SOURCE_97_ISSUE_CPU_EVIDENCE_20261210/SOURCE`:
- `uav_network/algorithms/masac/learner.py`: **494 LOC** (chỉ còn 6 dòng!)
- `scripts/gpu/train_one_hop_power_v365.py`: **494 LOC** (chỉ còn 6 dòng!)
- `uav_network/algorithms/matd3/learner.py`: **464 LOC**

Tách **3 helper module sạch sẽ** để mọi tệp luôn nằm an toàn dưới trần `500 LOC`:

| File | LOC V387 | Hành động | LOC dự kiến sau vá | Trạng thái (`<= 500`) |
|---|---:|---|---:|---|
| `uav_network/algorithms/masac/learner.py` | **494** | Rút helper sang `learner_update_utils_v388.py` + vá `C01, C02, C20` | **~452** | ĐẠT (dư ~48 dòng) |
| `scripts/gpu/train_one_hop_power_v365.py` | **494** | Rút helper sang `one_hop_step_utils_v388.py` + xóa import chết L24 + vá `C04..C13, C15` | **~442** | ĐẠT (dư ~58 dòng) |
| `uav_network/algorithms/core/learner_update_utils_v388.py` *(mới)* | 0 | `mask_dead_masac_sample_v388`, `masked_expected_q_v388`, `masked_mean`, `force_dead_discrete_silent`, `freeze_bn_stats`, `sync_target_module`, `relaxed_destination_from_log_probs` | **~82** | ĐẠT |
| `scripts/gpu/one_hop_step_utils_v388.py` *(mới)* | 0 | `sample_unit_disk_xy_v388`, `sample_warmup_actions_v388`, `next_prior_powers_v388`, `peek_checkpoint_next_step`, `linear_epsilon_schedule` | **~108** | ĐẠT |
| `uav_network/algorithms/core/rng_state_v388.py` *(mới)* | 0 | `capture_rng_state_v388`, `restore_rng_state_v388` (1 GPU + fallback `torch_cuda_all`, an toàn `uint32`) | **~55** | ĐẠT |
| `uav_network/algorithms/matd3/learner.py` | 464 | Dùng `learner_update_utils_v388.py` + vá `C17, C18, C20, C23` | **~472** | ĐẠT (dư ~28 dòng) |
| `scripts/gpu/one_hop_energy_ledger_v386.py` | 87 | Vá `C04`, `C07` | **~96** | ĐẠT |
| `scripts/gpu/one_hop_metrics_v387.py` | 55 | Vá `C06` (`valid_*` accumulators) | **~66** | ĐẠT |
| `scripts/gpu/one_hop_episode_metrics_v383.py` | 61 | Vá `C03` | **~61** | ĐẠT |
| `scripts/gpu/one_hop_checkpoint_v383.py` | 87 | Vá `C10` (dùng `rng_state_v388.py`) | **~102** | ĐẠT |
| `scripts/gpu/one_hop_cli_v383.py` | 177 | Vá `C12` | **~180** | ĐẠT |
| `scripts/gpu/one_hop_world_v365.py` | 250 | Vá `C16` | **~249** | ĐẠT |
| `scripts/gpu/v380_neighbor82_schema.py` | 100 | Vá `C07` | **~110** | ĐẠT |
| `uav_network/algorithms/baselines/hybrid_matd3_v344.py` | 335 | Vá `C14, C15` | **~388** | ĐẠT |
| `uav_network/algorithms/core/models.py` | 252 | Vá `C17, C23` | **~268** | ĐẠT |
| `uav_network/algorithms/core/action_utils.py` | 33 | Vá `C18` | **~42** | ĐẠT |
| `uav_network/algorithms/core/precision.py` | 231 | Vá `C20, C21` | **~252** | ĐẠT |
| `uav_network/algorithms/core/masked_adam_v383.py` | 49 | Vá `C19` | **~82** | ĐẠT |
| `uav_network/algorithms/core/hybrid_replay.py` | 252 | Vá `C22, C24` | **~272** | ĐẠT |
| `uav_network/algorithms/core/one_hop_replay_v383.py` | 65 | Vá `C22` | **~74** | ĐẠT |
| `uav_network/algorithms/core/checkpoints.py` | 78 | Vá `C24` (dùng `rng_state_v388.py`) | **~86** | ĐẠT |
| `uav_network/algorithms/configuration/schema.py` | 178 | Vá `C24` | **~182** | ĐẠT |

---

## 3. NHÓM 1 — `CODE_BUG` (BẮT BUỘC ÁP DỤNG: WAVE 0 → WAVE 1)

### 3.1. Helper dùng chung (Tạo trước khi vá Wave 0 & Wave 1)

1. **`uav_network/algorithms/core/learner_update_utils_v388.py` (~82 LOC):**
   - `mask_dead_masac_sample_v388(continuous, probs, logs, observation, destinations, *, learn_power, motion_dim)`: ép UAV chết (`observation[:, 9] <= 0.5`) sang `SILENT` (`[1, 0, ...]`), `logs = 0.0`, motion `0.0`, và kênh RF `-1.0` (`25 mW`).
   - `masked_expected_q_v388(probs, q, next_alive)`: tính `((probs * q).sum(-1) * next_alive).sum(-1) / next_alive.sum(-1).clamp_min(1.0)`.
   - `masked_mean(values, mask)`, `force_dead_discrete_silent(probs, log_probs, active)`, `freeze_bn_stats(module)`, `sync_target_module(target, source, tau)`, `relaxed_destination_from_log_probs(log_probs, valid_mask, tau=1.0)`.
2. **`scripts/gpu/one_hop_step_utils_v388.py` (~108 LOC):**
   - `sample_unit_disk_xy_v388`, `sample_warmup_actions_v388(obs, model, *, use_uniform_disk_warmup=False)`, `next_prior_powers_v388(h, d, done, active_post, *, init_prior_w)`, `peek_checkpoint_next_step(path)`, `linear_epsilon_schedule(...)`.
3. **`uav_network/algorithms/core/rng_state_v388.py` (~55 LOC):**
   - `capture_rng_state_v388(device)` & `restore_rng_state_v388(saved, device)` (1 GPU active + fallback `torch_cuda_all`, NumPy `list` -> `np.uint32`, Python `random`, PyTorch CPU).

---

### 3.2. WAVE 0 — Chặn Hỏng Học, NaN, Crash & Regressions V387 (7 lỗi: `C01, C02, C03, C04, C06, C08, C10`)

- **`[Y2-C01]` (`CRITICAL`, `REGRESSION_V387`) — `uav_network/algorithms/masac/learner.py:403`:**
```diff
-                targets_c.append(target_c.mean())
+                targets_c.append(target_c.sum() / count)
```
  *Lý do:* Khi `count < B` và `target_continuous_entropy < 0`, `.mean()` co `tc` về `0` làm `hc - tc < 0` đẩy `log_alpha_continuous` kịch trần `+5.0`.

- **`[Y2-C02]` (`HIGH`, `PARTIAL_FIX_V387`) — `uav_network/algorithms/masac/learner.py:91-109, 286, 414-421`:**
  - Trong `_sample()`: gọi `continuous, probs, logs = mask_dead_masac_sample_v388(...)` và `logp = torch.where(active_bool, logp, torch.zeros_like(logp))`.
  - Tại L286: thay `(probs * q).sum(-1).mean(-1)` bằng `expected_q = masked_expected_q_v388(probs, q, next_alive)`.
  - Tại L414–421: tính `eligible = [i for i in range(self.num_uavs) if bool(active_mask[:, i].any())]` chung cho cả 2 nhánh; khi `share_actor_parameters=True`, đặt `step_losses = [torch.stack([actor_losses[i] for i in eligible]).mean()]`.

- **`[Y2-C03]` (`HIGH`, `REGRESSION_V387`) — `scripts/gpu/one_hop_episode_metrics_v383.py:42`:**
```diff
                 counts=state.setdefault('counts',{})
-                counts[key]=counts.get(key,int(state['episodes'])-1)+1
+                counts[key]=counts.get(key,0)+1
```
  *Lý do:* Khối L14–21 đã nâng cấp state legacy trước vòng lặp, nên mọi khóa mới xuất hiện sau đó bắt đầu từ `0`, không phải `episodes - 1`.

- **`[Y2-C04]` (`HIGH`, `REGRESSION_V387`) — `scripts/gpu/one_hop_energy_ledger_v386.py:55-62`, `scripts/gpu/train_one_hop_power_v365.py:296`:**
  - Hợp nhất A+B: kiểm tra theo từng world `world_prop = prop.sum(axis=-1)` với ngưỡng `-2e-3` trong `decompose_step_energy_v386()`, đồng thời trả thêm `flight_tol_j = max(1e-3, 5e-4 * float(prop.size))` và cập nhật `train_one_hop_power_v365.py:296`:
    `if not np.isfinite(propulsion_j) or propulsion_j < -ledger['flight_tol_j']: raise RuntimeError(...)`.

- **`[Y2-C06]` (`HIGH`, `PARTIAL_FIX_V387`) — `scripts/gpu/train_one_hop_power_v365.py:386-391, 462` & `scripts/gpu/one_hop_metrics_v387.py:47-54`:**
  - Trong `train_one_hop_power_v365.py`: chụp `final_gcs_metrics = read_neighbor82_gcs_metrics_v381(world.network)` tại `t == end_step - 1` **trước** `world.auto_reset_gpu()`, gán vào `result['neighbor82_gcs_metrics']` ở L462 (giữ nguyên `neighbor82_production_metrics` theo `Y2-R01`).
  - Trong `one_hop_metrics_v387.py`: tách bộ đếm `valid_generated_to_gcs`, `valid_delivered_to_gcs`, `valid_delay_ms_total` chỉ cộng khi `not x['cohort_invalid']`; tính `mean_e2e_delay_ms` và `completed_pdr_percent` trên các episode hợp lệ thay vì gán `None` toàn đợt khi `invalid_episodes > 0`.

- **`[Y2-C08]` (`HIGH`) — `scripts/gpu/train_joint_radio_v345.py:30-40` & `scripts/gpu/train_one_hop_power_v365.py:154-155, 395-396`:**
  - Chọn Fix A (giữ canon ABI `[0.025, 0.5] W` cho cả obs & critic/replay): thêm `action_space_max_w: float = 0.5` trong `_normalize_prior_power_v385` dùng `span_max = max(float(max_power_w), float(action_space_max_w))`, và khởi tạo/reset `init_prior_w = min(POWER_REF, float(max_learned_power_w))`.

- **`[Y2-C10]` (`HIGH`) — `scripts/gpu/one_hop_checkpoint_v383.py:21-87` & `scripts/gpu/train_one_hop_power_v365.py:134`:**
  - Thêm `random.seed(seed)` tại `train_one_hop_power_v365.py:134`.
  - Trong `one_hop_checkpoint_v383.py`: kiểm tra `torch.isfinite(t).all()` trên mọi weights trước khi lưu, ghi atomic `.tmp` + `fsync` + `os.replace`, dùng `rng_state_v388.py`, và kiểm tra tập con bắt buộc `set(saved['world']) - set(arrays)` thay vì `!=`.

---

### 3.3. WAVE 1 — Đúng Thuật Toán, Shared Core & Stability Active (14 lỗi: `C14, C17, C18, C20, C05, C11, C12, C13, C16, C19, C21, C22, C23, C24`)

1. **`[Y2-C14]` (`HIGH`, `hybrid_matd3_v344.py:280-335`):** Thêm `discrete_reg_coef: float = 1e-3`, tính mean-centered logit regularization trên `(mask_i, active_i)` để bất biến dịch chuyển softmax; khi `optimized_actors == 0`, đặt `result['actor_loss'] = None` và bỏ qua `target_actors` Polyak.
2. **`[Y2-C17]` (`HIGH`, `models.py:14-27`, `matd3/learner.py:337-350, 428-448`):** Thêm `_freeze_stats` vào `RolloutBatchNorm1d`, bọc `output_regularization` và `pre_tanh_penalty` trong `with freeze_bn_stats(self.actors):`; dùng `sync_target_module(target, source, tau)` (`lerp_` params, `copy_` buffers).
3. **`[Y2-C18]` (`HIGH`, `action_utils.py:20-26`, `matd3/learner.py`):** Trong `canonical_continuous()` và `joint_action()`, đặt kênh RF của UAV chết/`SILENT` về `-1.0` (`25 mW`); trong `MATD3.update_actor()`, dùng `force_dead_discrete_silent` và `masked_mean(..., active_i)`, bỏ qua optimizer step nếu `not bool(active_i.any())`.
4. **`[Y2-C20]` (`HIGH`, `precision.py:138-160`, `matd3/learner.py`, `masac/learner.py`):** Lưu `self.last_applied[group]` trực tiếp trong nhánh `if/else` của `precision.py` + `was_applied(group) -> bool`; gate `updates`, `actor_updates`, `update_targets()`, `alpha_step`, và `critic_gradient_clipped`.
5. **`[Y2-C05]` (`MEDIUM`, `train_one_hop_power_v365.py:169, 305`):** Thêm `'energy_unattributed_radio_j': 0.` vào `sum_fields` và cộng dồn `float(ledger['unattributed_radio_j'])` để khép kín đồng nhất thức `funded_radio_j`.
6. **`[Y2-C11]` (`MEDIUM`, `train_one_hop_power_v365.py:311`):** Sửa thành `sum_fields['active_uav_seconds'] += float((battery_pre > 0).sum()) * float(world.params.dt_s)`.
7. **`[Y2-C12]` (`MEDIUM`, `one_hop_cli_v383.py:129`, `train_one_hop_power_v365.py:156, 202`):** Thêm `'replay_capacity'` vào `operational`; kiểm tra `peek_checkpoint_next_step(resume_path) >= end_step` trước khi cấp phát `JointTensorReplayV383`.
8. **`[Y2-C13]` (`LOW`, `train_one_hop_power_v365.py:24`):** Xóa import chết `_frame_radio_energy_j_per_world`, `_sample`.
9. **`[Y2-C16]` (`MEDIUM`, `one_hop_world_v365.py:50-59`):** Bỏ `or s.now[e] - last >= ROUTE_TTL_US` ở L52, chỉ giữ `if last < 0 or s.now[e] < last: return False` và kiểm tra TTL duy nhất bằng `s.route_expiry[e, u, neighbor] <= s.now[e]`.
10. **`[Y2-C19]` (`MEDIUM`, `masked_adam_v383.py:10-49`):** Khóa theo `(group_idx, param_idx)` + kiểm tra sở hữu (`ValueError` nếu param ngoại lai), thêm `step(closure=None, *, masks=None)` + `finally: self._pending_masks.clear()`, và tuần tự hóa `pending_masks` trong `state_dict()`.
11. **`[Y2-C21]` (`LOW`, `precision.py:55, 151-159`):** Đặt `MIN_GRAD_SCALE = 1.0`, kẹp `max(MIN_GRAD_SCALE, before * backoff_factor)` và ném `FloatingPointError` nếu tràn liên tiếp 16 bước ở sàn `1.0` (giữ `applied += 1` theo `Y2-R02`).
12. **`[Y2-C22]` (`LOW`, `hybrid_replay.py`, `one_hop_replay_v383.py`):** Đổi mặc định `UAV_HYBRID_PINNED_STAGING="1"` trên CUDA và hỗ trợ `replace: bool = True` đồng nhất ở cả hai replay.
13. **`[Y2-C23]` (`MEDIUM`, `models.py:136`, `matd3/learner.py:100-107, 160, 169`):** Thêm `forward_with_log_probs` trên `DeterministicActor`, truyền FP32 `(log_probs, valid_mask)` vào `relaxed_destination_from_log_probs`, và dùng `argmax` tất định có mask trong `target_actions()` (kèm switch `target_discrete_mode="deterministic"|"gumbel"`).
14. **`[Y2-C24]` (`LOW`, `schema.py`, `hybrid_replay.py:207`, `checkpoints.py`):** Cấm `masac.actor_batch_norm=True` trong `LearnerConfig.validate()`; đổi mặc định `HybridMeasuredReplay.state_dict(*, copy: bool = True)`; dùng `rng_state_v388.py` trong `checkpoints.py`.

---

## 4. NHÓM 2 — `RESEARCH_DESIGN` (CỜ ABLATION OPT-IN, KHÔNG TỰ ĐỔI BASELINE)

| Mã lỗi | File & Vị trí | Cờ Ablation Opt-in (Mặc định = Baseline V387) | Hành vi khi bật (`True`) & Kiểm định thực nghiệm |
|---|---|---|---|
| `Y2-C07` | `one_hop_energy_ledger_v386.py:71-86`, `v380_neighbor82_schema.py:93` | `use_marginal_idle_baseline: bool = False` *(giữ `rx_only_v387` làm mặc định)*; `enable_idle_pa_dc_guard: bool = True` (`allow_super_idle: bool = False`) | Khi `True`: `non_tx_s = dt_s`, chỉ phạt chi phí biên `(P_TX_DC - idle_w) * t_tx`. Guard chặn `idle_power_w > rx_power_w` (và `> pa_dc_w` nếu bật marginal). Đối chứng 3 seed (`44, 45, 46`) đo tỷ lệ `SILENT` vs `PEER/GCS`. |
| `Y2-C09` | `train_one_hop_power_v365.py:221-250`, `one_hop_step_utils_v388.py` | **Sửa ngay `CODE_BUG`:** bỏ gọi thừa `model.act()` khi `in_warmup=True` và xóa dead code `* 0.`. **Cờ Ablation:** `use_uniform_disk_warmup: bool = False` | Khi `False`: giữ phân phối chiếu vuông V385–V387 (`21.46%` mẫu trên biên). Khi `True`: lấy mẫu cực $r=\sqrt{u}, \theta=2\pi v$ đều diện tích trên đĩa. So sánh tốc độ khám phá 0–50k transitions. |
| `Y2-C15` | `hybrid_matd3_v344.py:45-64, 150`, `train_one_hop_power_v365.py:46, 221` | `use_shared_team_critic: bool = False`, `use_epsilon_annealing: bool = False` (kèm `epsilon_end: float = 0.05`, `epsilon_decay_steps: int = 0`) | Khi `use_shared_team_critic=True`: dùng 1 cặp twin critic (giảm 6× compute/VRAM). Khi `use_epsilon_annealing=True`: giảm tuyến tính `epsilon -> epsilon_end` sau warmup qua `linear_epsilon_schedule()`. |

---

## 5. NHÓM 3 — `LEGACY` / `DEAD_CODE` (KHÔNG CHẠY TRONG ACTIVE NEIGHBOR82)

- **`[Y2-C25]` (`HIGH`, `LEGACY`) — `uav_network/algorithms/baselines/vanilla.py`, `vanilla_masac.py`:**
  - *Trạng thái:* Không được gọi bởi `train_one_hop_power_v365.py` hay `MATD3`/`MASAC` chính. **Chỉ vá nếu chạy lại thí nghiệm đối chứng trên `VanillaMATD3`/`VanillaMASAC`:** đổi `GPUHybridReplayBuffer` mặc định `torch.float32`, thêm `alive` mask + chiếu đĩa XY + `error_if_nonfinite=True`, dùng `MaskedAdamV383` cho `alpha_d_opt` + clamp `[-10.0, 5.0]`, và thêm cờ `use_per_agent_actor_update: bool = True`. Tuyệt đối không sửa `canonical_continuous.py` (`Y2-R03`).
- **`[Y2-C26]` (`MEDIUM`, `LEGACY`) — `scripts/gpu/train_joint_radio_v345.py`, `scripts/gpu/train_localobs_v376.py`:**
  - *Trạng thái:* Entrypoint thế hệ V345/V376 cũ. **Chỉ vá nếu cần tái lập/so sánh qua các CLI legacy này:** gỡ trần `steps <= 1000`, dùng `JointTensorReplayV383`, warmup RF `-1.0`, `funded_idle_baseline_v386`, active-only power mean (`train_joint_radio_v345.py`), và forward 6 cờ checkpoint/replay (`train_localobs_v376.py`).

---

## 6. MA TRẬN NON-MOCKED REGRESSION TESTS (`tests/v388/`) & THỨ TỰ ÁP DỤNG

> **Thứ tự áp dụng không xung đột:**
> 1. Tạo 3 helper mới (`learner_update_utils_v388.py`, `one_hop_step_utils_v388.py`, `rng_state_v388.py`).
> 2. Áp dụng **Wave 0** (`C01, C02, C03, C04, C06, C08, C10`) -> chạy `test_y2_wave0.py`.
> 3. Áp dụng **Wave 1** (`C14, C17, C18, C20` -> `C05, C11, C12, C13, C16, C19, C21..C24`) -> chạy `test_y2_wave1.py`.
> 4. Gắn **Nhóm 2 (`RESEARCH_DESIGN` opt-in flags)** (`C07, C09, C15`) -> chạy `test_y2_ablation_flags.py`.
> 5. *(Tùy chọn nếu chạy baseline cũ)* Áp dụng **Nhóm 3 (`LEGACY`)** (`C25, C26`) -> chạy `test_y2_legacy.py`.

| File Test (`tests/v388/`) | Mã lỗi phủ | Kịch bản thật & Assertion bất biến (Invariant) |
|---|---|---|
| `test_y2_wave0.py` | `Y2-C01..C04`, `C06`, `C08`, `C10` | `MASAC` với `alive_fraction=0.5`: `target_continuous_entropy` giữ nguyên `-3.0` (`C01`); `share_actor_parameters=True` với 3/6 agent chết + `_sample()` dead trả `SILENT` (`C02`); 9 episode `truth=0` + ep 10 `truth=1, tp=1` cho `mean_target_coverage == 1.0` (`C03`); 8 env rounding `-1e-4 J/UAV` không crash (`C04`); `neighbor82_gcs_metrics['rows'][0]['time_us'] > 0` sau terminal `auto_reset` & 1 ep `cohort_invalid` không xóa trắng PDR `80%` (`C06`); `_normalize_prior_power_v385(0.05, 0.05) < 0` (`C08`); `rng_state_v388` roundtrip bit-exact (`C10`). |
| `test_y2_wave1.py` | `Y2-C14`, `C17..C24`, `C05`, `C11..C13`, `C16` | `HybridMATD3V344` batch dead trả `actor_loss is None` & target bất biến (`C14`); `RolloutBatchNorm1d` tăng `num_batches_tracked` đúng `+1` (`C17`); `canonical_continuous` RF dead == `-1.0` (`C18`); `precision.was_applied('critic') == False` không tăng `updates` & `critic_gradient_clipped == 0.0` (`C20`); `energy_unattributed_radio_j` khép kín `funded_radio_j` (`C05`); `active_uav_seconds` tỷ lệ theo `dt_s=0.5` (`C11`); CLI `--config --replay-capacity 1024` & resume fail trước alloc (`C12`); AST không còn import chết (`C13`); TTL biên `route_expiry` khớp Warp (`C16`); `MaskedAdamV383` ném `ValueError` với param ngoại lai & auto-clear (`C19`); `scale >= 1.0` (`C21`); `JointTensorReplayV383` `replace=True/False` (`C22`); FP16 underflow vẫn giữ grad (`C23`); `schema` chặn `masac.actor_batch_norm=True` & `state_dict()` cô lập (`C24`). |
| `test_y2_ablation_flags.py` | `Y2-C07`, `Y2-C09`, `Y2-C15` | Xác nhận mặc định bảo toàn 100% hành vi V387 khi 3 cờ `use_*` bằng `False`; khi bật `use_marginal_idle_baseline=True`, chênh lệch đúng `idle_w * tx_s * funded_fraction`; khi bật `use_uniform_disk_warmup=True`, `< 1%` mẫu ở `r > 0.999`; khi bật `use_shared_team_critic=True`, tham số critic giảm `6×`. |
| `test_y2_legacy.py` | `Y2-C25`, `Y2-C26` | `GPUHybridReplayBuffer.obs.dtype == torch.float32`; `VanillaMASAC` đóng băng `log_alpha_d` khi `multi_opt=False`; `train_localobs_v376.py --steps 3000` hợp lệ. |

```bash
# Cổng kiểm định cuối cùng: 100% file <= 500 LOC và pytest pass toàn bộ
wc -l uav_network/algorithms/masac/learner.py \
      scripts/gpu/train_one_hop_power_v365.py \
      uav_network/algorithms/core/learner_update_utils_v388.py \
      scripts/gpu/one_hop_step_utils_v388.py \
      uav_network/algorithms/core/rng_state_v388.py \
      uav_network/algorithms/matd3/learner.py
pytest -q tests/v388/
```
