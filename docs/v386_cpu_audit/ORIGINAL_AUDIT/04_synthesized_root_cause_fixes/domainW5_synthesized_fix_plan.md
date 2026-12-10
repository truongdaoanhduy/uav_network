# KẾ HOẠCH VÁ LỖI HỢP NHẤT (PHASE 4 DUAL-FIX SYNTHESIS) — V385 DOMAIN W5

- **Phạm vi Domain W5:** Dempster–Shafer (DS) Evidence Theory, Age of Information (AoI), Reward Hacking & IDLE Exemption V385, Chuẩn hóa công suất `_normalize_prior_power_v385`, POMDP Privacy, CPU/GPU Parity, Metrics & Experiments
- **Nguồn sự thật Trọng tài:** `v385_arbiter_reports/domainW5_arbiter.md` (**17/17 lỗi đã xác nhận**: `V385-W5-C01` – `V385-W5-C17`; `12 CONSENSUS_ACCEPTED`, `5 ARBITER_CONFIRMED`, `0 ARBITER_REJECTED`)
- **Đầu vào hợp nhất:** `v385_fix_reports/domainW5_fixA.md` & `v385_fix_reports/domainW5_fixB.md`, đối chiếu trực tiếp (READ-ONLY) trên `src_v385/V385_FULL_SOURCE_ROOT_CAUSES_CPU_EVIDENCE_20261210/SOURCE`
- **Tài liệu chuẩn toán học:** Zhang et al. (2024, *IEEE T-IV*, Eq. 16, 26–31) & Xue et al. (2026, *Electronics* 15:1875, Eq. 6–14)

---

## 1. TỔNG QUAN HỢP NHẤT, KIỂM SOÁT QUY TẮC `<= 500 LOC` & PHÂN GIẢI XUNG ĐỘT A/B

### 1.1. Kiểm soát trần `<= 500 LOC` trên mã nguồn V385 (đã đo trực tiếp bằng `wc -l`)

| Tệp mã nguồn V385 | LOC hiện tại | Các bản vá chạm vào | Kế hoạch giữ `<= 500 LOC` | LOC dự kiến sau vá |
| :--- | :---: | :--- | :--- | :---: |
| `scripts/gpu/train_one_hop_power_v365.py` | **500** *(sát trần!)* | `C01`, `C04`, `C05`, `C13`, `C15` | **Tách module bắt buộc:** Chuyển toàn bộ tính `avoidable_radio_j`, thống kê `active_power`, và đóng gói `result` sang helper mới `scripts/gpu/one_hop_accounting_v386.py` (~105 LOC) | **~445 LOC** |
| `scripts/gpu/episode_metrics_v87.py` | 437 | `C12` | Sửa tại chỗ (+1 dòng) | **438 LOC** |
| `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py` | 303 | `C08` | Sửa tại chỗ (+3 dòng) | **306 LOC** |
| `scripts/gpu/train_joint_radio_v345.py` | 300 | `C01`, `C04`, `C13` | Bỏ nhánh tính `idle_baseline` thủ công (-4 dòng) | **~296 LOC** |
| `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py` | 261 | `C01`, `C14` | Sửa tại chỗ (+5 dòng) | **266 LOC** |
| `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py` | 211 | `C17` | Sửa tại chỗ (+15 dòng) | **226 LOC** |
| `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py` | 182 | `C16` | Sửa tại chỗ (+6 dòng) | **188 LOC** |
| `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py` | 163 | `C09` | Sửa tại chỗ (+12 dòng) | **175 LOC** |
| `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py` | 162 | `C02`, `C03`, `C14` | Thay vòng lặp thô bằng `_fuse_uq88_v364` (+2 dòng) | **164 LOC** |
| `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py` | 57 | `C04` | Sửa tại chỗ (+10 dòng) | **67 LOC** |
| `scripts/gpu/one_hop_episode_metrics_v383.py` | 39 | `C05` | Mở rộng KPI đầy đủ (+38 dòng) | **77 LOC** |

> **Kết luận kiến trúc LOC:** Fix Architect B không kiểm tra trần `500 LOC` của `train_one_hop_power_v365.py` (đang đúng `500` dòng). Kế hoạch hợp nhất bắt buộc áp dụng chiến lược tách `scripts/gpu/one_hop_accounting_v386.py` của Fix Architect A ngay từ **Wave 0**.

---

### 1.2. Ma trận tổng hợp 17/17 lỗi & quyết định phân giải xung đột A vs. B

| ID | Mức độ | Reachability | V385 Status | Wave | Chiến lược | Xung đột A vs. B đã phân giải |
| :--- | :---: | :--- | :--- | :---: | :--- | :--- |
| `V385-W5-C01` | CRITICAL | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED` | **Wave 0** | **Hybrid (A+B)** | High-watermark `gcs_min_u_v386` qua `_fuse_uq88_v364` của A (chống AoI re-farming) + tắt thưởng peer gossip (`w_peer = 0.0`) của B + `cooldown_steps = 5` của A |
| `V385-W5-C02` | CRITICAL | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED` | **Wave 0** | **Đồng thuận (A=B)** | One-shot monotonic latch `tp_latched[e, c]` + bắt buộc `truth[e, c] != 0` |
| `V385-W5-C03` | CRITICAL | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED` | **Wave 0** | **Hybrid (A+B)** | Đọc GCS ledger (`rx = N_UAV`) qua `_fuse_uq88_v364` (A) + cờ `use_gcs_ledger_only = 1` & `target_cleared` Xue Eq. (12) không ghi đè `truth` (B) + assert chống double-count `_reward_v79` (A) |
| `V385-W5-C04` | HIGH | `ACTIVE_NEIGHBOR82` | `NEW_REGRESSION` | **Wave 0** | **Hybrid (A+B)** | Tính trực tiếp `radio_avoidable_energy_j` & `radio_idle_exempt_j` per-UAV trong `debit_actual_radio_v383` (A — tránh bù chéo khi `battery < joules`) + log `exempt_logged` chỉ khi `failed == 0` (B) + manifest (A+B) |
| `V385-W5-C05` | HIGH | `ACTIVE_NEIGHBOR82` | `NEW_REGRESSION` | **Wave 1** | **Hybrid (A+B)** | Early-exit `if not np.any(done)` tránh D2H copy (A) + fallback khóa & nhân `dt_s` cho `mean_aoi_s` + `valid_episode_counts` (B) |
| `V385-W5-C06` | HIGH | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED` | **Wave 1** | **Đồng thuận (A=B)** | Gỡ cấm `zhang_max + ds_aoi_eta > 0`, sửa `aoi_ewma = not static_raw_count`, chiết khấu khối tin Shafer Xue Eq. (9) đồng nhất CPU/GPU |
| `V385-W5-C07` | HIGH | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED` | **Wave 1** | **Hybrid (A+B)** | Kernel 22D phi-oracle (`rx = u`): patch $3\times 3$ (18D) + 4 hướng biên N/S/E/W (B) với chữ ký `ep_step` chuẩn V385 (A), bật qua `local_ds_patch_v386=True` |
| `V385-W5-C08` | HIGH | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED` | **Wave 1** | **Hybrid (A+B)** | Sửa đủ 3 mẫu số `obs[11..13]` + bỏ `dst == u` ở cả 2 nhánh `wm_cnt` (A+B); cắt `[-13:-10]` trong `local_power_obs_v376.py` cho Neighbor82 (A) và đồng bộ `[78:80]` từ `hop_mask_v365` cho ABI 90D legacy (B) |
| `V385-W5-C09` | MEDIUM | `ACTIVE_NEIGHBOR82` | `INCOMPLETE_V385` | **Wave 2** | **Hybrid (A+B)** | Thống nhất `_obstacle3_v385` cho cả DSDV/HELLO110 (giữ `legacy_obstacle3_zero_pad_v332` opt-in của B), đổi sang vector bề mặt `(edx, edy)` + LOS occlusion có lùi biên `1e-3` tránh tự cắt số học |
| `V385-W5-C10` | HIGH | `SHARED_CORE` | `OPEN_UNFIXED` | **Wave 1** | **Hybrid (A+B)** | `cooldown_steps = 5` ở mode `static_raw_count=1` (A) + trọng số AR(1) $w = 1 - \rho^{\Delta t}$ ở mode UQ8.8 `static_raw_count=0` (B) + sửa `MAX` & `reset()` trong `ds_correlation_mitigation.py` |
| `V385-W5-C11` | HIGH | `LEGACY` | `OPEN_UNFIXED` | **Wave 2** | **Hybrid (A+B)** | Xóa `self.battery_j[p_id] > 0.0`, thêm `sent_at > now`, thêm `has_e2e_ack_window_capacity` & công thức `eta` sạch theo `static_evidence_mode` (B) + đồng bộ thứ tự `transition.py` |
| `V385-W5-C12` | HIGH | `SHARED_CORE` | `OPEN_UNFIXED` | **Wave 1** | **Hybrid (A+B)** | `dual_fidelity_eval`: pooled `np.percentile` khi có `aoi_samples_s` else `None` (A), `precision = tp/(tp+fp)`, `safety_violations==0`; `source_workload`: `try/finally` + hash seed + `overflow==0`; `hello_data_experiment_v338`: chia `dt_s` & mask invalid (B); gỡ hardcode `6` UAV / `15` target |
| `V385-W5-C13` | MEDIUM | `ACTIVE_NEIGHBOR82` | `INCOMPLETE_V385` | **Wave 2** | **Hybrid (A+B)** | `init_hello_w = fixed_h or min(POWER_REF, max_learned_power_w)` (A=B); bỏ default `.5` ở `_obs95` / `hop_observation95_v365`, bắt buộc truyền tường minh `max_power_w` (B) để chặn lỗi nén dải âm thầm |
| `V385-W5-C14` | HIGH | `SHARED_CORE` | `OPEN_UNFIXED` | **Wave 0** | **Fix A (đồng bộ B)** | Hợp nhất mọi phép đọc UQ8.8 (`/ 256.0` + Xue Eq. 9) trong `mission_v288.py` & `mac_delivery_v383.py` qua một `@wp.func _fuse_uq88_v364` duy nhất (đi kèm `C01`/`C03`/`C06`) |
| `V385-W5-C15` | HIGH | `ACTIVE_NEIGHBOR82` | `NEW_REGRESSION` | **Wave 1** | **Hybrid (A+B)** | Lọc `active` khi cộng `power_hello_sum`/`power_data_sum` & chia `active_power_samples` (A=B) + sửa dòng 61 `compare_rf100_learner_v375.py` dùng `energy_total_consumed_j` (A) |
| `V385-W5-C16` | HIGH | `ACTIVE_NEIGHBOR82` | `NEW_REGRESSION` | **Wave 1** | **Đồng thuận (A=B)** | Kiểm tra `v383_control_lost_total + control_lost` cho DSDV; đổi tên chính xác 5 khóa `all_at_stop_{control,trigger}_*` sang `legacy_storage_*` cho Neighbor82 |
| `V385-W5-C17` | HIGH | `SHARED_CORE` | `INCOMPLETE_V385` | **Wave 1** | **Fix B** | Dùng 2 bitmask 6-bit `end_collided_mask` & `swept_collided_mask` (15 cặp, đối xứng tuyệt đối, loại 100% phạt đúp bằng `& (~end_collided_mask)`) |

---

## 2. KẾ HOẠCH THỰC THI THEO WAVE & THỨ TỰ PHỤ THUỘC FILE

### 2.1. Phân tầng Wave thực thi
- **Wave 0 — P0 Active Neighbor82 Blockers (5 lỗi: `C06[core]`, `C14`, `C01`, `C02`, `C03`, `C04`):**
  Chặn toàn bộ đường khai thác reward vô hạn (hover-farming, 5× gossip-farming, unlatched `r2`, omniscient fusion), giải mã UQ8.8 `/ 256.0` thống nhất, sửa hồi quy IDLE Exemption V385 (0% chiết khấu TX, 0% bù chéo UAV chết), và tách `scripts/gpu/one_hop_accounting_v386.py` để đưa `train_one_hop_power_v365.py` xuống dưới 500 LOC.
- **Wave 1 — P1 Shared/Core & Active Metrics/Privacy (9 lỗi: `C05`, `C06`, `C07`, `C08`, `C10`, `C12`, `C15`, `C16`, `C17`):**
  Hoàn thiện Xue Eq. (9) AoI-DS trên Neighbor82, sửa hồi quy `one_hop_episode_metrics_v383.py`, mở rộng quan sát DS cục bộ 22D, sửa mẫu số `obs[11..13]` & xóa mâu thuẫn `mission_mask[77:80]`, nối AR(1)/cooldown vào GPU, sửa cụm metrics (`dual_fidelity_eval`, `source_workload`, `hello_data_experiment`, `episode_metrics`, `v177`), khôi phục cổng `compare_rf100_learner_v375.py`, kiểm tra `v383_control_lost_total` + đổi tên 5 khóa Neighbor82, và đưa `_extra_swept_penalty_v306` về $O(k)$.
- **Wave 2 — P2/P3 & Legacy Parity (3 lỗi: `C09`, `C13`, `C11`):**
  Thống nhất cảm biến vật cản `_obstacle3_v385` (bề mặt + LOS lùi biên) cho cả Neighbor82 và DSDV/HELLO110, vá cắt ngọn `POWER_REF = 0.1 W` khi `max_learned_power_w < 0.1 W` + gỡ default `.5 W`, và đồng bộ hoàn toàn CPU reference (`observations.py`, `transition.py`, `delivery.py`).

### 2.2. Thứ tự phụ thuộc giữa các file (Merge Order)
```text
Bước 1 (Buffer & Pure Math — nền chung cho Wave 0 & 1):
  1. research/zhang_xue/src/zhang_xue/gpu/state_v67.py
     (thêm: gcs_min_u_v386, gcs_du_gain_v386, radio_idle_exempt_j, radio_avoidable_energy_j)
  2. research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py          [C06]
  3. research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_ds.py          [C06, C14]
  4. research/zhang_xue/src/zhang_xue/belief/dempster_shafer.py              [C06]
  5. research/zhang_xue/src/zhang_xue/belief/ds_correlation_mitigation.py    [C10]

Bước 2 (GPU Kernels — Wave 0 & Wave 1):
  6. research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py       [C04]
  7. research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py       [C01, C14]
  8. research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py               [C01]
  9. research/zhang_xue/src/zhang_xue/gpu/mission_v288.py                    [C02, C03, C14]
 10. research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py     [C10]
 11. research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py   [C08]
 12. research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py             [C07]
 13. research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py            [C17]
 14. research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py            [C09]

Bước 3 (Wrappers, Accounting Helper & Trainers — bảo đảm <= 500 LOC):
 15. research/zhang_xue/src/zhang_xue/gpu/mission_v79.py                     [C01, C06, C10]
 16. scripts/gpu/one_hop_accounting_v386.py (FILE MỚI ~105 LOC)              [C01, C04, C15]
 17. scripts/gpu/one_hop_episode_metrics_v383.py                             [C05]
 18. scripts/gpu/radio_listen_world_v345.py                                  [C03]
 19. scripts/gpu/compact_actor_obs_v370.py & local_power_obs_v376.py         [C08]
 20. scripts/gpu/one_hop_world_v365.py                                       [C08, C13]
 21. scripts/gpu/train_joint_radio_v345.py                                   [C01, C04, C13]
 22. scripts/gpu/train_one_hop_power_v365.py (giảm xuống ~445 LOC)           [C01, C04, C05, C13, C15]
 23. scripts/gpu/effective_runtime_manifest_v378.py                          [C04]

Bước 4 (Metrics, Audits & CPU Reference Parity):
 24. research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py                    [C16]
 25. scripts/gpu/compare_rf100_learner_v375.py                               [C15]
 26. scripts/audit/compare_zhang_max_sum_v363.py                             [C13]
 27. uav_network/experiments/dual_fidelity_eval.py                           [C12]
 28. research/zhang_xue/src/zhang_xue/gpu/source_workload_v330.py            [C12]
 29. scripts/gpu/{hello_data_experiment_v338,episode_metrics_v87,v177_model_metrics}.py [C12]
 30. research/zhang_xue/src/zhang_xue/environment/{observations,transition}.py & communication/delivery.py [C11]
```

---

## 3. PHƯƠNG ÁN VÁ HỢP NHẤT TẬN GỐC CHO TỪNG LỖI (17/17 LỖI)

---

### WAVE 0 — P0 ACTIVE NEIGHBOR82 BLOCKERS (`C01`, `C02`, `C03`, `C04`, `C14`)

---

#### `[V385-W5-C01]` Hover Count-Farming & 5× Peer Gossip-Farming vô hạn qua `gcs_max_gain_v364` / `peer_max_gain_v364`
- **So sánh A vs. B:** Cả hai thay thưởng tuyến tính theo số đếm thô bằng mức giảm độ bất định DS $\Delta m(U) \in [0, 1]$/ô. **Fix A** vượt trội ở việc dùng high-watermark `gcs_min_u_v386[e, cid]` (chặn AoI re-farming khi bật `ds_aoi_eta > 0`), gọi hàm hợp nhất `_fuse_uq88_v364` (giải quyết luôn `C14`), và bật `sensor_revisit_cooldown_steps = 5`. **Fix B** vượt trội ở việc đặt thưởng peer gossip trực tiếp bằng `0.0` (loại 100% động cơ tạo vòng lặp gossip giữa 5 peer).
- **Quyết định Hợp nhất (Hybrid A+B):** Dùng high-watermark `gcs_min_u_v386` + `_fuse_uq88_v364` của A, tắt thưởng peer gossip trực tiếp (`w_peer = 0.0`) của B (chỉ giữ `peer_novel_evidence_v364` cho telemetry), và bật `sensor_revisit_cooldown_steps = 5` ở `mission_v79.py:82` (liên kết `C10`).
- **Bản vá hợp nhất (V385):**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py
@@ -181,23 +181,21 @@
                 if new_info != 0 and (int(np_v) > old_pos or int(nn_v) > old_neg):
                     if rx == dims.gcs_id:
                         wp.atomic_add(s.gcs_novel_evidence_v362, e, 1)
                     else:
                         wp.atomic_add(s.peer_novel_evidence_v364, e, 1)
-                    prev_pmax = old_pos
-                    prev_nmax = old_neg
-                    for other in range(dims.n_uav):
-                        if other != org and int(s.ledger_gen[e, rx, other, cid]) >= 0:
-                            prev_pmax = wp.max(prev_pmax, int(s.ledger_pos[e, rx, other, cid]))
-                            prev_nmax = wp.max(prev_nmax, int(s.ledger_neg[e, rx, other, cid]))
-                    gain_pos = wp.max(0, int(np_v) - prev_pmax)
-                    gain_neg = wp.max(0, int(nn_v) - prev_nmax)
-                    gain_counts = gain_pos + gain_neg
-                    if gain_counts > 0:
-                        if rx == dims.gcs_id:
-                            wp.atomic_add(s.gcs_max_gain_v364, e, gain_counts)
-                        else:
-                            wp.atomic_add(s.peer_max_gain_v364, e, gain_counts)
+                    # V386 (C01 + C14): Chỉ thưởng giảm bất định đơn điệu tại GCS (high-watermark <= 1.0/ô).
+                    # Peer gossip KHÔNG được thưởng trực tiếp (w_peer=0.0) để triệt tiêu 5x gossip-farming.
+                    if rx == dims.gcs_id:
+                        ds_post = _fuse_uq88_v364(
+                            s, e, rx, cid, int(s.now[e] // 1000000),
+                            dims.logmf, dims.logme, dims.ds_aoi_eta,
+                            dims.static_raw_count, dims.zhang_max_fusion,
+                        )
+                        mu_post = ds_post[2]
+                        old_min_u = s.gcs_min_u_v386[e, cid]
+                        if mu_post < old_min_u:
+                            s.gcs_min_u_v386[e, cid] = mu_post
+                            wp.atomic_add(s.gcs_du_gain_v386, e, old_min_u - mu_post)
```
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v79.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v79.py
@@ -79,3 +79,3 @@
-    sensor_revisit_cooldown_steps: int = 0
+    sensor_revisit_cooldown_steps: int = 5
```
*(Khởi tạo `s.gcs_min_u_v386[e, :] = 1.0` và `s.gcs_du_gain_v386[e] = 0.0` trong `reset_v67.py`; xóa `+ 0.2 * peer_novel_entries` trong `train_joint_radio_v345.py:86`.)*

---

#### `[V385-W5-C02]` Phần thưởng `r2` (`OMEGA2_V288 = 10.0`) không chốt (unlatched) và bỏ qua `truth[e, c]`
- **So sánh A vs. B:** Đồng thuận 100% — đổi `above` thành chốt vĩnh viễn 1 chiều (`tp_latched` / `ever_crossed`) và kiểm tra `truth[e, c] != wp.uint8(0)`.
- **Quyết định Hợp nhất (A = B):**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
@@ -77,8 +77,8 @@
         currently_above=ds[0]>=threshold
-        if currently_above and above[e,c]==wp.uint8(0):
+        if currently_above and truth[e,c]!=wp.uint8(0) and tp_latched[e,c]==wp.uint8(0):
             crossings[e,c]=wp.uint8(1)
-        above[e,c]=wp.uint8(1) if currently_above else wp.uint8(0)
+            tp_latched[e,c]=wp.uint8(1)
```

---

#### `[V385-W5-C03]` Omniscient Global Fusion trong `mission_v288.py`, double-counting `_reward_v79` & thiếu reset ô Xue Eq. (12)
- **So sánh A vs. B:** Cả hai chuyển `mission_v288` sang đọc sổ cái GCS (`rx = N_UAV`) và chặn double-counting với `_reward_v79`. **Fix A** sạch hơn ở việc dùng `_fuse_uq88_v364` (giải mã UQ8.8 + AoI, đồng thời đóng `C14`) và assert `w_explore == 0.0 and r_tp == 0.0` trong `radio_listen_world_v345.py`. **Fix B** tốt hơn ở việc giữ cờ `use_gcs_ledger_only: int = 1` (hỗ trợ ablation Zhang 2024 không mạng) và tách mảng `target_cleared[e, c]` cho Xue Eq. (12) để không ghi đè `truth[e, c]`.
- **Quyết định Hợp nhất (Hybrid A+B):** Dùng `_fuse_uq88_v364` trên `rx = N_UAV` (hoặc `use_gcs_ledger_only == 0` cho ablation), cộng cập nhật `prev_u[e, c]` đơn điệu (`if ds[2] < prev_u[e, c]` để không bị AoI re-farming), `target_cleared[e, c]` cho Xue Eq. (12), và assert chặn double-counting ở `radio_listen_world_v345.py`.
- **Bản vá hợp nhất (V385):**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
@@ -47,36 +47,34 @@
     @wp.kernel
     def _compute_zhang_reward_v288(
         net: NetworkBuffersV67,
+        ep_step: wp.array(dtype=wp.int32),
         prev_u: wp.array2d(dtype=wp.float32),
-        above: wp.array2d(dtype=wp.uint8),
+        tp_latched: wp.array2d(dtype=wp.uint8),
+        truth: wp.array2d(dtype=wp.uint8),
+        target_cleared: wp.array2d(dtype=wp.uint8),
         deltas: wp.array2d(dtype=wp.float32),
         crossings: wp.array2d(dtype=wp.uint8),
         blocked: wp.array(dtype=wp.uint8),
         failed: wp.array(dtype=wp.uint8),
-        logmf: float,logme:float,threshold:float,
-        zhang_max: int):
+        logmf: float, logme: float, eta: float, threshold: float,
+        static_raw_count: int, zhang_max: int,
+        use_gcs_ledger_only: int, xue_clear_confirmed: int):
         e,c=wp.tid()
         deltas[e,c]=0.0
         crossings[e,c]=wp.uint8(0)
         if blocked[e]!=wp.uint8(0) or failed[e]!=wp.uint8(0):
             return
-        p=float(0.0)
-        n=float(0.0)
-        for u in range(N_UAV):
-            if net.ledger_gen[e,u,u,c] >= 0:
-                plus=float(net.ledger_pos[e,u,u,c])
-                minus=float(net.ledger_neg[e,u,u,c])
-                ...
-        ds=_ds_v79(p,n,logmf,logme)
-        deltas[e,c]=prev_u[e,c]-ds[2]
-        prev_u[e,c]=ds[2]
+        # Network-coupled GCS fusion (rx = N_UAV) qua _fuse_uq88_v364 (C03 + C14)
+        ds = _fuse_uq88_v364(
+            net, e, N_UAV, c, int(ep_step[e]),
+            logmf, logme, eta, static_raw_count, zhang_max,
+        ) if use_gcs_ledger_only != 0 else _fuse_team_oracle_v386(net, e, c, int(ep_step[e]), logmf, logme, eta, static_raw_count, zhang_max)
+        if ds[2] < prev_u[e, c]:
+            deltas[e, c] = prev_u[e, c] - ds[2]
+            prev_u[e, c] = ds[2]
+        currently_above = ds[0] >= threshold
+        if currently_above and truth[e, c] != wp.uint8(0) and tp_latched[e, c] == wp.uint8(0):
+            crossings[e, c] = wp.uint8(1)
+            tp_latched[e, c] = wp.uint8(1)
+            if xue_clear_confirmed != 0:
+                target_cleared[e, c] = wp.uint8(1)
```
```diff
--- a/scripts/gpu/radio_listen_world_v345.py
+++ b/scripts/gpu/radio_listen_world_v345.py
@@ -68,6 +68,10 @@
+        if getattr(self.params, "zhang_reward_align_v288", False):
+            if float(self.params.w_explore) != 0.0 or float(self.params.r_tp) != 0.0:
+                raise ValueError(
+                    "Double-counting guard (C03): zhang_reward_align_v288 requires w_explore=0.0 and r_tp=0.0 in _reward_v79"
+                )
```

---

#### `[V385-W5-C04]` Lỗi hồi quy cơ chế miễn trừ IDLE V385 (`radio_idle_baseline_j`)
- **Kiểm chứng mã nguồn V385 (`radio_energy_v383.py:14-57`):** Ở dòng 49, `actual[e, u] = wp.min(battery[e, u], joules)` kẹp năng lượng trừ thực tế khi UAV vừa cạn pin trong bước đó. Nếu dùng cách của Fix B (chỉ xuất `radio_idle_exact_j` rồi trừ ở tầng world-sum `clamp(sum(actual) - sum(idle_exact), 0)`), trường hợp UAV cạn pin có `actual < joules` vẫn có thể tạo ra sai lệch bù chéo nhẹ sang UAV khác.
- **Quyết định Hợp nhất (Hybrid A+B):**
  1. Chọn thiết kế **per-UAV trực tiếp của Fix A** trong `debit_actual_radio_v383`: xuất đồng thời `net.radio_idle_exempt_j[e, u]` và `net.radio_avoidable_energy_j[e, u] = wp.max(0.0, tx_joules + rx_excess_j)` (0% chiết khấu TX, 0% bù chéo UAV chết).
  2. Lấy thêm **logging chuẩn trên `failed == 0`** của Fix B (`exempt_logged = torch.where(failed == 0, idle_exempt, 0.0)`), sửa đồng bộ `train_joint_radio_v345.py:189-190`, ghi `reward_shaping_contract` vào `effective_runtime_manifest_v378.py`, và đưa logic kế toán sang `scripts/gpu/one_hop_accounting_v386.py` để giữ `train_one_hop_power_v365.py <= 500 LOC`.
- **Bản vá hợp nhất (V385):**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
@@ -14,6 +14,8 @@
     e,u=wp.tid()
     actual[e,u]=0.0
     net.radio_listen_energy_j[e,u]=0.0
+    net.radio_idle_exempt_j[e,u]=0.0
+    net.radio_avoidable_energy_j[e,u]=0.0
     if blocked[e]!=wp.uint8(0):
         return
@@ -35,12 +37,16 @@
     if dims.data_power_control!=0:
         joules+=net.data_extra_energy_j[e,u]
     joules+=(ack_tx_w_v383(dims,net.tx_power_current[e])-net.tx_power_current[e])*5.e-6*float(ack_us)
+    tx_joules = joules
+    rx_excess_j = float(0.0)
     if dims.radio_listen_energy!=0:
         listen_s=wp.max(0.0,dt_s-float(total_us)*1.e-6)
         decoded_s=wp.min(listen_s,wp.max(0.0,float(net.rx_decoded_airtime_us[e,u])*1.e-6))
-        listen_j=idle_w*listen_s+(rx_w-idle_w)*decoded_s
+        idle_j = idle_w * listen_s
+        rx_excess_j = (rx_w - idle_w) * decoded_s
+        listen_j = idle_j + rx_excess_j
         net.radio_listen_energy_j[e,u]=listen_j
+        net.radio_idle_exempt_j[e,u]=idle_j
         joules+=listen_j
+    net.radio_avoidable_energy_j[e,u]=wp.max(0.0, tx_joules + rx_excess_j)
```
```diff
--- a/scripts/gpu/train_joint_radio_v345.py
+++ b/scripts/gpu/train_joint_radio_v345.py
@@ -72,19 +72,11 @@
-def _reward_from_novel_gcs_evidence_v362(mission,novel_entries,peer_novel_entries,radio_energy,tries,failed=None,*,radio_idle_baseline_j=None):
-    avoidable_energy=radio_energy
-    if radio_idle_baseline_j is not None:
-        ...
-        avoidable_energy=torch.clamp(radio_energy-idle,min=0.)
-    shaping = 2.*novel_entries + .2*peer_novel_entries - 10.*avoidable_energy - .02*tries
+def _reward_from_novel_gcs_evidence_v362(mission,gcs_du_gain,avoidable_radio_energy,tries,failed=None):
+    shaping = 2.0 * gcs_du_gain - 10.0 * avoidable_radio_energy - 0.02 * tries
     if failed is not None:
         shaping = torch.where(failed.to(device=mission.device) == 0,
                               shaping, torch.zeros_like(shaping))
     return mission + shaping
@@ -183,8 +175,8 @@
-        radio_energy=_frame_radio_energy_j_per_world(world)
+        avoidable_j = wp.to_torch(world.network.data['radio_avoidable_energy_j'])[:, :6].to(torch.float32).sum(-1)
         mission=wp.to_torch(world.buffers['reward']).float().clone()
-        reward=_reward_from_novel_gcs_evidence_v362(mission,novel,peer,radio_energy,tries,
+        reward=_reward_from_novel_gcs_evidence_v362(mission,gcs_du,avoidable_j,tries,
               failed=wp.to_torch(world.buffers['failed']))
```
```diff
--- a/scripts/gpu/effective_runtime_manifest_v378.py
+++ b/scripts/gpu/effective_runtime_manifest_v378.py
@@ -75,4 +75,11 @@
             'actor_local_obs_dim': int(actor_obs_dim),
             'world_device': p['device'],
+            'radio_idle_exemption_mode': 'per_uav_listen_only_v386',
+            'shaping_weights': {
+                'gcs_du_weight': 2.0,
+                'peer_du_weight': 0.0,
+                'avoidable_radio_j_weight': -10.0,
+                'mac_retry_weight': -0.02,
+            },
         },
```

---

#### `[V385-W5-C14]` Thiếu chia chuẩn hóa UQ8.8 (`/ 256.0`) và suy giảm `exp(-eta * age)` trong `mission_v288.py` & `mac_delivery_v383.py`
- **So sánh A vs. B:** Cả hai chia `/ 256.0` khi `static_raw_count == 0` và áp dụng chiết khấu AoI nhất quán với `C06`. **Fix A** sạch hơn vì định tuyến cả `mission_v288.py` và `mac_delivery_v383.py` qua một hàm chuẩn duy nhất `_fuse_uq88_v364(...)` thay vì lặp lại logic giải mã ở 2 nơi.
- **Quyết định Hợp nhất (Fix A):** Hợp nhất triệt để qua `_fuse_uq88_v364` (đã tích hợp sẵn trong diff `C01` và `C03`), áp dụng `_xue_eq9_discount_v386` từ `C06`. 1 quan sát UQ8.8 (`256`) cho đúng $m_T = 0.80, m_U = 0.20$ (triệt tiêu 100% phóng đại `256×`).

---

### WAVE 1 — P1 SHARED/CORE & ACTIVE METRICS / PRIVACY (`C05`, `C06`, `C07`, `C08`, `C10`, `C12`, `C15`, `C16`, `C17`)

---

#### `[V385-W5-C05]` Lỗi hồi quy trong `one_hop_episode_metrics_v383.py`
- **So sánh A vs. B:** Đồng thuận hoàn toàn về 3 sửa gốc: dùng `gcs_tp_active`/`gcs_fp`, đếm mẫu số riêng `counts[key]` khi có `None`, bổ sung `mean_aoi_s`, `team_coverage_pct`, `gcs_delivered_coverage_pct`, `safety_failed`, `mission_success`. **Fix A** tối ưu hiệu năng hơn nhờ early-exit `if not np.any(done):` (tránh copy GPU$\to$CPU mỗi bước). **Fix B** cẩn trọng hơn khi nhân `float(world.params.dt_s)` vào `mean_aoi_s`, có fallback khóa và xuất thêm `valid_episode_counts`.
- **Quyết định Hợp nhất (Hybrid A+B):**
```diff
--- a/scripts/gpu/one_hop_episode_metrics_v383.py
+++ b/scripts/gpu/one_hop_episode_metrics_v383.py
@@ -3,37 +3,71 @@
 import numpy as np
 
 def new_episode_state(envs):
-    return dict(returns=[0.0]*envs,episodes=0,totals={},termination_reasons={},recent=[])
+    return dict(returns=[0.0]*envs,episodes=0,totals={},counts={},termination_reasons={},recent=[])
 
 def capture_completed_episodes(world,reward,state):
     b=world.buffers
     returns=np.asarray(state['returns'],dtype=np.float64)+reward.detach().cpu().numpy()
     done=b['done'].numpy().astype(bool)
+    if not np.any(done):
+        state['returns']=returns.tolist()
+        return
+    net_data=world.network.data
+    truth_np=b['truth'].numpy()
+    tp_np=(b['gcs_tp_active'] if 'gcs_tp_active' in b else b['gcs_tp']).numpy()
+    fp_np=(b['gcs_fp'] if 'gcs_fp' in b else b['gcs_fp_ever']).numpy()
+    failed_np=b['failed'].numpy()
+    ep_step_np=b['episode_step'].numpy()
+    now_s=net_data['now'].numpy().astype(np.float64)*1e-6
+    gcs_latest=net_data['gcs_latest'].numpy()
+    ledger_gen=net_data['ledger_gen'].numpy()
+    n_uav=int(world.network.dims.n_uav)
+    gcs_id=int(world.network.dims.gcs_id)
+    dt_s=float(world.params.dt_s)
     for e in np.flatnonzero(done):
-        targets=int(b['truth'].numpy()[e].sum())
-        tp=int(b['gcs_tp'].numpy()[e].sum())
+        targets=int(truth_np[e].sum())
+        tp_active=int(tp_np[e].sum())
+        fp_active=int(fp_np[e].sum())
+        safety_fail=float(int(failed_np[e])!=0)
+        known_gcs=gcs_latest[e]>=0
+        mean_aoi_s=float(np.mean(np.maximum(0.0,now_s[e]-gcs_latest[e,known_gcs]*dt_s))) if np.any(known_gcs) else None
+        team_known=np.any(ledger_gen[e,:n_uav,:,:]>=0,axis=(0,1))
+        gcs_known=np.any(ledger_gen[e,gcs_id,:n_uav,:]>=0,axis=0)
+        mission_ok=float(targets>0 and tp_active>=targets and safety_fail==0.0)
         record=dict(world=int(e),episode_id=int(b['episode_id'].numpy()[e]),
-            length_steps=int(b['episode_step'].numpy()[e]),
-            return_=float(returns[e]),gcs_true_positives=tp,
-            gcs_false_positives=int(b['gcs_fp_ever'].numpy()[e].sum()),
-            target_coverage=tp/targets if targets else None,
+            length_steps=int(ep_step_np[e]),
+            return_=float(returns[e]),gcs_true_positives=tp_active,
+            gcs_false_positives=fp_active,
+            target_coverage=tp_active/targets if targets else None,
+            mean_aoi_s=mean_aoi_s,
+            team_coverage_pct=float(100.0*team_known.mean()),
+            gcs_delivered_coverage_pct=float(100.0*gcs_known.mean()),
+            safety_failed=safety_fail,
+            mission_success=mission_ok,
             termination_reason=int(b['termination_reason'].numpy()[e]),
             terminated=bool(b['terminated'].numpy()[e]),truncated=bool(b['truncated'].numpy()[e]))
         record['return']=record.pop('return_')
         state['episodes']+=1
-        for key in ('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage'):
+        for key in ('length_steps','return','gcs_true_positives','gcs_false_positives',
+                    'target_coverage','mean_aoi_s','team_coverage_pct',
+                    'gcs_delivered_coverage_pct','safety_failed','mission_success'):
             if record[key] is not None:
                 state['totals'][key]=state['totals'].get(key,0.0)+record[key]
+                state['counts'][key]=state['counts'].get(key,0)+1
         reason=str(record['termination_reason'])
         state['termination_reasons'][reason]=state['termination_reasons'].get(reason,0)+1
         state['recent'].append(record)
         state['recent']=state['recent'][-32:]
         returns[e]=0.0
     state['returns']=returns.tolist()
 
 def episode_summary(state):
     n=state['episodes']
+    counts=state.get('counts',{})
     return dict(episodes=n,
-        **{'mean_'+key:(total/n if n else None) for key,total in state['totals'].items()},
+        **{'mean_'+key:(total/counts[key] if counts.get(key,0)>0 else None) for key,total in state['totals'].items()},
+        valid_episode_counts=dict(counts),
         termination_reasons=dict(state['termination_reasons']),recent_episodes=list(state['recent']),
         scope='training rollouts; no held-out evaluation',recent_episode_limit=32)
```

---

#### `[V385-W5-C06]` Vô hiệu hóa Xue (2026) AoI-DS (`ds_aoi_eta=0.0`), `aoi_ewma=True` hardcode & sai số count-aging +80.8%..+127.6%
- **So sánh A vs. B:** Đồng thuận 100%: gỡ `ValueError` khóa `zhang_max_fusion_v364` + `ds_aoi_eta > 0`, đặt `aoi_ewma = (not bool(params.static_raw_count))` ở `mission_v79.py:144`, và cài đặt chiết khấu khối tin Shafer chuẩn **Xue (2026) Eq. (9)** $m'(F) = \psi m(F),\; m'(E) = \psi m(E),\; m'(\Theta) = 1 - m'(F) - m'(E)$ ($\psi = e^{-\eta \Delta t}$) đồng nhất trên cả CPU (`dempster_shafer.py`) và GPU (`mission_v79_ds.py`).
- **Quyết định Hợp nhất (A = B):**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py
@@ -14,3 +14,5 @@
-        if self.zhang_max_fusion_v364 and (not self.static_raw_count or self.ds_aoi_eta != 0.0):
-            raise ValueError("V364 Zhang Eq16 MAX requires nondecaying raw cumulative DS sensor counts")
+        if self.ds_aoi_eta < 0.0 or not math.isfinite(self.ds_aoi_eta):
+            raise ValueError("ds_aoi_eta must be finite and non-negative")
+        if self.static_raw_count and self.ds_aoi_eta > 0.0:
+            raise ValueError("static_raw_count=True requires ds_aoi_eta == 0.0; set static_raw_count=False for Xue Eq.(9) AoI-DS")
```
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v79.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v79.py
@@ -141,4 +141,4 @@
-            aoi_ewma=True,
+            aoi_ewma=(not bool(params.static_raw_count)),
```
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_ds.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_ds.py
@@ -51,0 +52,11 @@
+    @wp.func
+    def _xue_eq9_discount_v386(mass: wp.vec3, dt_s: float, eta: float) -> wp.vec3:
+        """Xue et al. (2026) Eq. (9): exact Shafer mass discounting."""
+        if eta <= 0.0 or dt_s <= 0.0:
+            return mass
+        psi = wp.exp(-eta * dt_s)
+        mf = psi * mass[0]
+        me = psi * mass[1]
+        mu = wp.max(0.0, 1.0 - mf - me)
+        return wp.vec3(mf, me, mu)
```
*(Đồng bộ hàm `shafer_discount_xue_eq9` + `dempster_combine_binary` trên `dempster_shafer.py`.)*

---

#### `[V385-W5-C07]` Actor 88D/89D/90D chỉ quan sát duy nhất 1 ô DS cục bộ 50 m (`obs[14:16]`)
- **So sánh A vs. B:** Cả hai bổ sung kernel 22D thuần cục bộ (`rx = u`, zero-oracle) gồm patch $3\times 3$ (18D `(m_F, m_U)`, OOB = `(0.0, 0.0)`) + 4D la bàn ignorance trung bình, bật qua cờ `local_ds_patch_v386=True` để không phá ABI checkpoint 88D/90D cũ. Fix A dùng 4 góc phần tư (NE/NW/SE/SW) với chữ ký `ep_step` chuẩn V385; Fix B dùng 4 hướng trực giao (E/W/N/S) căn thẳng trục điều khiển `(vx, vy)`.
- **Quyết định Hợp nhất (Hybrid A+B):** Dùng chữ ký chuẩn V385 (`ep_step`) của A + 4 hướng trực giao E/W/N/S của B trong `_local_ds_patch3x3_compass_v386` (file `zhang_local_ds_v280.py` ~115 LOC `<= 500`).

---

#### `[V385-W5-C08]` Bão hòa `obs[11]` tại 16.7% Data-Mule, sai mẫu số `obs[12..13]` và mâu thuẫn 3 chiều legacy `mission_mask` (`[77:80]`)
- **So sánh A vs. B:** Đồng thuận 100% về sửa 3 mẫu số trong `mission_v79_reset_obs.py:215-238` (Fix A bổ sung `if dst == u: continue` ở cả 2 nhánh `wm_cnt`). Về 3 chiều `[77:80]`: Fix A cắt bỏ `[-13:-10]` trong `local_power_obs_v376.py` cho Neighbor82 mới; Fix B bổ sung đồng bộ `[78:80]` từ `hop_mask_v365` nếu giữ ABI 90D cũ.
- **Quyết định Hợp nhất (Hybrid A+B):** Áp dụng diff `mission_v79_reset_obs.py` (Fix A) + cắt `[-13:-10]` cho Neighbor82 trong `local_power_obs_v376.py` (Fix A) + đồng bộ `[78:80]` từ `hop_mask_v365` trong `compact_actor_obs_v370.py` khi chạy chế độ tương thích ABI 90D (Fix B).
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py
@@ -215,17 +215,19 @@
-        obs[e, u, 11] = wp.min(1.0, float(dirty_cnt) / float(NUM_CELLS))
+        dirty_cap = float(N_UAV * NUM_CELLS) if dims.enable_data_mule != 0 else float(NUM_CELLS)
+        obs[e, u, 11] = wp.min(1.0, float(dirty_cnt) / dirty_cap)
         wm_cnt = int(0)
         if dims.enable_data_mule != 0:
             for dst in range(N_UAV + 1):
+                if dst == u: continue
                 for idx in range(N_UAV * NUM_CELLS):
                     if int(net.ack_origin_gen[e, u, dst, idx]) >= 0:
                         wm_cnt += 1
-            obs[e, u, 12] = float(wm_cnt) / float((N_UAV + 1) * N_UAV * NUM_CELLS)
+            obs[e, u, 12] = float(wm_cnt) / float(N_UAV * N_UAV * NUM_CELLS)
         else:
             own_base = u * NUM_CELLS
             for dst in range(N_UAV + 1):
+                if dst == u: continue
                 for cid in range(NUM_CELLS):
                     if int(net.ack_origin_gen[e, u, dst, own_base + cid]) >= 0:
                         wm_cnt += 1
-            obs[e, u, 12] = float(wm_cnt) / float((N_UAV + 1) * NUM_CELLS)
+            obs[e, u, 12] = float(wm_cnt) / float(N_UAV * NUM_CELLS)
@@ -236,2 +238,2 @@
-        obs[e, u, 13] = float(rcount) / 7.0
+        obs[e, u, 13] = float(rcount) / float(N_UAV)
```
```diff
--- a/scripts/gpu/local_power_obs_v376.py
+++ b/scripts/gpu/local_power_obs_v376.py
@@ -39,5 +39,5 @@
-    leading=obs[...,:-10]
+    leading = obs[..., :-13]  # Loại bỏ 3D legacy DSDV mission_mask mâu thuẫn với hop_mask_v365 ([-8:])
     route_mask=obs[...,-8:]
```

---

#### `[V385-W5-C10]` `ds_correlation_mitigation.py` không nối vào runtime GPU; `cooldown_steps = 0` gây bùng phát FP sau 2 bước
- **So sánh A vs. B:** Cả hai đưa khử tương quan cảm biến vào `_sense_visible_lane_v249` (`mission_v79_kernels.py:304-323`) và sửa `ds_correlation_mitigation.py` (`MAX` + xóa `uav_pos_mask` khi `reset()`). **Fix A** đặt `cooldown_steps = 5` mặc định cho `static_raw_count=1`; **Fix B** dùng công thức AR(1) chuẩn xác $w_{\text{eff}}(\Delta t) = 1 - \rho^{\Delta t}$ nhân trực tiếp vào lượng cộng UQ8.8 `int(wp.round(256.0 * w_eff))` cho `static_raw_count=0` (khi $\rho = 0.7, \Delta t = 1$: $w = 0.30 \implies m_T = 1 - 0.2^{1.3} = 0.8766 < 0.95$).
- **Quyết định Hợp nhất (Hybrid A+B):** Dùng `cooldown_steps = 5` khi `static_raw_count != 0` (Fix A) và trọng số AR(1) $w_{\text{eff}} = 1 - \rho^{\Delta t}$ khi `static_raw_count == 0` (Fix B), đồng thời cập nhật `ds_correlation_mitigation.py` (`MAX` + `reset()`).
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py
@@ -308,6 +308,14 @@
+        last_g = int(net.ledger_gen[e, u, u, cid])
+        dt_revisit = step_now - last_g
+        if static_raw_count != 0:
+            if cooldown_steps > 0 and last_g >= 0 and dt_revisit < cooldown_steps:
+                continue
+            w_corr = 1.0
+        else:
+            if last_g < 0 or rho_corr <= 0.0:
+                w_corr = 1.0
+            elif dt_revisit <= 0:
+                continue
+            else:
+                w_corr = wp.clamp(1.0 - wp.pow(rho_corr, float(dt_revisit)), 0.05, 1.0)
```

---

#### `[V385-W5-C12]` Cụm lỗi Metrics & Thực nghiệm chưa vá trong V385 (5 file)
- **So sánh A vs. B:**
  - `dual_fidelity_eval.py`: **Fix A** trả `p95_aoi = None` khi không có `aoi_samples_s` (đúng thống kê — không tính trung bình của phân vị!); **Fix B** thêm nhánh `if pooled: np.percentile(pooled, 95)` nhưng fallback về trung bình phân vị. **Hợp nhất:** `np.percentile(pooled, 95)` khi có `aoi_samples_s`, còn khi thiếu trả `None` (fail-closed như A); kết hợp `confirmation_precision_pct = 100.0 * tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else None` (B) và `mission_success_rate_pct` đòi hỏi `total_targets > 0 and targets_delivered >= total_targets and safety_violations == 0` (A=B).
  - `source_workload_v330.py`: Bọc `net.dims.data_header_us = 4328` trong `try ... finally` (A=B), băm seed độc lập `random.Random(f"v330:{seed}:{source}")` (A), trả `pdr_percent = None` khi `generated == 0 or overflow != 0` (B).
  - `hello_data_experiment_v338.py:130`: **Fix B** phát hiện `window_goodput_kbps` thiếu nhân `dt_s` và thiếu mask `None` khi `np.any(invalid != 0)` (Fix A bỏ sót file này) $\implies$ áp dụng đầy đủ sửa của **Fix B**.
  - `episode_metrics_v87.py:213` & `v177_model_metrics.py`: Đọc động `n_uavs` và `max_targets` (thêm `strict_v157: bool = False` từ A).
- **Quyết định Hợp nhất (Hybrid A+B):**
```diff
--- a/uav_network/experiments/dual_fidelity_eval.py
+++ b/uav_network/experiments/dual_fidelity_eval.py
@@ -74,10 +74,10 @@
         w_sum = sum(e.targets_delivered for e in valid_aoi_eps)
         mean_aoi = float(sum(float(e.mean_aoi_s) * e.targets_delivered for e in valid_aoi_eps) / w_sum)
-        p95_vals = [float(e.p95_aoi_s) * e.targets_delivered for e in valid_aoi_eps if e.p95_aoi_s is not None]
-        p95_aoi = float(sum(p95_vals) / w_sum) if p95_vals else None
+        pooled = [float(s) for e in valid_aoi_eps if getattr(e, "aoi_samples_s", None) for s in e.aoi_samples_s]
+        p95_aoi = float(np.percentile(np.asarray(pooled, dtype=np.float64), 95)) if pooled else None
@@ -88,8 +88,10 @@
-    "confirmation_precision_pct": _safe_ratio(tot_disc, total_reported, 100.0),
+    "confirmation_precision_pct": (100.0 * tot_tp / (tot_tp + tot_fp)) if (tot_tp + tot_fp) > 0 else None,
     ...
-    "mission_success_rate_pct": 100.0 * sum(e.targets_delivered >= e.total_targets for e in eps) / n,
+    "mission_success_rate_pct": 100.0 * sum(
+        e.total_targets > 0 and e.targets_delivered >= e.total_targets and e.safety_violations == 0 for e in eps
+    ) / n,
```
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/source_workload_v330.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/source_workload_v330.py
@@ -76,2 +76,2 @@
-        rng=random.Random(seed + source)
+        rng=random.Random(f"v330:{seed}:{source}")
@@ -103,18 +103,22 @@
-    net.dims.data_header_us=4328
+    prev_header_us = net.dims.data_header_us
+    net.dims.data_header_us = 4328
+    try:
         # ... existing stepping loop ...
+    finally:
+        net.dims.data_header_us = prev_header_us
     return dict(generated=generated,delivered=delivered,overflow=overflow,
-                pdr_percent=100*delivered/generated if generated else 0.,
+                pdr_percent=(100.0*delivered/generated) if (generated>0 and overflow==0) else None,
                 offered_gcs_mission=int(net.data["pdr_gcs_offered"].numpy()[0]),
                 source_workload=True)
```
*(Kèm sửa `window_goodput_kbps` theo `dt_s` + mask `invalid` ở `hello_data_experiment_v338.py:130`, `torch.arange(int(gen.shape[1] - 1), ...)` ở `episode_metrics_v87.py:213`, và `strict_v157=False` + `max_targets` động ở `v177_model_metrics.py`.)*

---

#### `[V385-W5-C15]` UAV chết bị ép `P_MIN = 0.025 W` nhưng vẫn tính vào `mean_p_hello_w`/`mean_p_data_w`
- **Kiểm chứng mã nguồn V385 (`compare_rf100_learner_v375.py:61`):** Xác nhận dòng 61 thực sự kiểm tra `abs(r['energy_flight_j'] + r['radio_energy_j'] - r['energy_total_battery_drain_j']) > 0.05`, vốn sẽ fail khi UAV retire mất pin dự trữ nếu không so với `energy_total_consumed_j` — đúng như Fix A phát hiện!
- **Quyết định Hợp nhất (Hybrid A+B, tách sang `one_hop_accounting_v386.py` để giữ `<= 500 LOC`):**
```diff
--- a/scripts/gpu/train_one_hop_power_v365.py
+++ b/scripts/gpu/train_one_hop_power_v365.py
@@ -266,5 +266,8 @@
-        max_hello_setting=max(max_hello_setting,float(h.max()))
-        max_data_setting=max(max_data_setting,float(d.max()))
-        power_hello_sum+=float(h.sum())
-        power_data_sum+=float(d.sum())
+        if bool(active.any()):
+            max_hello_setting=max(max_hello_setting,float(h[active].max()))
+            max_data_setting=max(max_data_setting,float(d[active].max()))
+            power_hello_sum+=float(h[active].sum())
+            power_data_sum+=float(d[active].sum())
+            sum_fields['active_power_samples']+=int(active.sum())
@@ -453,4 +456,5 @@
-            'mean_p_hello_w':power_hello_sum/(envs*6*end_step),
-            'mean_p_data_w':power_data_sum/(envs*6*end_step),
+            'mean_p_hello_w':(power_hello_sum/sum_fields['active_power_samples'] if sum_fields['active_power_samples']>0 else None),
+            'mean_p_data_w':(power_data_sum/sum_fields['active_power_samples'] if sum_fields['active_power_samples']>0 else None),
```
```diff
--- a/scripts/gpu/compare_rf100_learner_v375.py
+++ b/scripts/gpu/compare_rf100_learner_v375.py
@@ -60,2 +60,2 @@
-    if abs(r['energy_flight_j']+r['radio_energy_j']-r['energy_total_battery_drain_j'])>0.05:
+    if abs(r['energy_flight_j']+r['radio_energy_j']-r['energy_total_consumed_j'])>0.05:
         raise RuntimeError('Battery total not consistent with propulsion/radio')
```

---

#### `[V385-W5-C16]` `metrics_v313.py` bỏ qua `v383_control_lost_total` qua reset & bỏ sót 5 khóa `all_at_stop_*` khi đổi tên cho Neighbor82
- **So sánh A vs. B:** Đồng thuận 100%. Fix B liệt kê tường minh đúng 5 khóa cần đổi tên (an toàn hơn `startswith` nếu tương lai thêm khóa mới).
- **Quyết định Hợp nhất (A = B, dùng danh sách tường minh của B):**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py
@@ -33,3 +33,11 @@
     for key in list(result):
         if key.startswith('active_dsdv_'):
             result['legacy_storage_' + key[len('active_dsdv_'):]] = result.pop(key)
+        elif key in (
+            'all_at_stop_control_enqueued',
+            'all_at_stop_control_fifo_lost',
+            'all_at_stop_trigger_generated',
+            'all_at_stop_trigger_rx',
+            'all_at_stop_trigger_rebroadcast',
+        ):
+            result['legacy_storage_' + key] = result.pop(key)
@@ -73,5 +81,6 @@
     control_enqueued = get('dsdv_control_enqueued')
     control_lost = get('dsdv_control_lost')
+    total_control_lost = get('v383_control_lost_total') + control_lost
     control_backlog = net.data['dsdv_ctrl_count'].numpy().astype(np.int64)
-    if np.any(control_lost > 0) and net.routing_profile == 'dsdv':
+    if np.any(total_control_lost > 0) and net.routing_profile == 'dsdv':
         raise RuntimeError('Bounded Warp DSDV control FIFO dropped packet(s); source parity INVALID')
```

---

#### `[V385-W5-C17]` `_extra_swept_penalty_v306` trong `zhang_no_shield_v284.py` vẫn phạt bậc hai $O(k^2)$ & có thể phạt đúp cùng UAV
- **So sánh A vs. B (đã đối chiếu `zhang_no_shield_v284.py:135-211`):** Fix A duyệt 30 cặp (`for i in range(6): for j in range(6):`); **Fix B** dùng 2 bitmask 6-bit `end_collided_mask` & `swept_collided_mask` với vòng lặp tam giác trên 15 cặp (`for j in range(i+1, 6)`), nhanh gấp đôi, đối xứng tuyệt đối và đảm bảo $S_{\text{swept}} \cap S_{\text{end}} = \emptyset$ qua `swept_collided_mask & (~end_collided_mask)`.
- **Quyết định Hợp nhất (Chọn Fix B):**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
@@ -143,4 +143,16 @@
         extra_building = int(0)
         extra_pair = int(0)
+        end_collided_mask = int(0)
+        for a in range(6):
+            if battery[e, a] <= 0.0:
+                continue
+            for b in range(a + 1, 6):
+                if battery[e, b] <= 0.0:
+                    continue
+                ex = pos[e, a, 0] - pos[e, b, 0]
+                ey = pos[e, a, 1] - pos[e, b, 1]
+                if ex * ex + ey * ey < safe_distance * safe_distance:
+                    end_collided_mask = end_collided_mask | (1 << a) | (1 << b)
+        swept_collided_mask = int(0)
@@ -198,4 +210,9 @@
                 mdx = start_dx+t*mov_dx
                 mdy = start_dy+t*mov_dy
                 if mdx*mdx+mdy*mdy < safe_distance*safe_distance:
-                    extra_pair += 2
+                    swept_collided_mask = swept_collided_mask | (1 << i) | (1 << j)
+        new_swept_mask = swept_collided_mask & (~end_collided_mask)
+        for u in range(6):
+            if (new_swept_mask & (1 << u)) != 0:
+                extra_pair += 1
```

---

### WAVE 2 — P2/P3 & LEGACY PARITY (`C09`, `C13`, `C11`)

---

#### `[V385-W5-C09]` `_obstacle3_v385` chỉ áp dụng khi `neighbor82_v377=True` và vẫn rò rỉ tâm `(cx, cy)` không che khuất LOS
- **Kiểm chứng mã nguồn V385 (`zhang_obstacle3_v332.py:109-163`):** `buildings` lưu `(cx, cy, hx, -hy)`. Fix A gọi `_segment_hits_rect_xy_v234(x, y, nearest_x, nearest_y, ...)` trực tiếp tới biên dễ gây corner-grazing nếu 2 tòa nhà sát nhau; Fix B giữ cờ opt-in `legacy_obstacle3_zero_pad_v332` cho test byte-exact cũ nhưng thiếu LOS occlusion.
- **Quyết định Hợp nhất (Hybrid A+B):** Thống nhất `_obstacle3_v385` cho cả Neighbor82 và DSDV/HELLO110 (giữ `legacy_obstacle3_zero_pad_v332=False` opt-in của B), đổi sang vector bề mặt `(edx, edy)`, và thêm kiểm tra che khuất LOS có lùi điểm cuối tia `tx = nearest_x + 1e-3 * edx, ty = nearest_y + 1e-3 * edy` khi `edge2 > 1e-6`.
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py
@@ -120,10 +120,21 @@
                 if edge2<=radius2:
-                    dx=x-cx
-                    dy=y-cy
+                    occluded = int(0)
+                    if edge2 > 1.0e-6:
+                        tx = nearest_x + 1.0e-3 * edx
+                        ty = nearest_y + 1.0e-3 * edy
+                        for m in range(count):
+                            if m == j: continue
+                            midx = e*stride+m if stride>0 else m
+                            if _segment_hits_rect_xy_v234(x, y, tx, ty,
+                                    buildings[midx,0], buildings[midx,1], buildings[midx,2], -buildings[midx,3]) != 0:
+                                occluded = 1; break
+                    if occluded != 0:
+                        continue
+                    dx=edx
+                    dy=edy
@@ -156,2 +167,2 @@
-    kernel = _obstacle3_v385 if getattr(p,'neighbor82_v377',False) else _obstacle3_v332
+    kernel = _obstacle3_v332 if getattr(p,'legacy_obstacle3_zero_pad_v332',False) else _obstacle3_v385
```

---

#### `[V385-W5-C13]` Lỗi tồn dư `_normalize_prior_power_v385`: cắt ngọn `POWER_REF = 0.1 W` khi `max_learned_power_w < 0.1 W` & default `.5 W`
- **So sánh A vs. B:** Đồng thuận 100% về `init_hello_w = float(fixed_h) if fixed_h is not None else min(POWER_REF, float(max_learned_power_w))` cho cả khởi tạo và reset. Đối với `_obs95` / `hop_observation95_v365`: **Fix B** yêu cầu truyền tường minh keyword-only `*, max_power_w: float` (ném `TypeError` nếu caller quên) — an toàn hơn fallback âm thầm `.5` của Fix A.
- **Quyết định Hợp nhất (Hybrid A+B):** Áp dụng `init_hello_w`/`init_data_w` (A=B) + bắt buộc truyền tường minh `max_power_w` (Fix B) và cập nhật đầy đủ các caller (bao gồm `scripts/audit/compare_zhang_max_sum_v363.py:144`).

---

#### `[V385-W5-C11]` Phân kỳ CPU vs GPU (`observations.py`, `transition.py`, `delivery.py`) & xóa oracle pin đồng đội
- **So sánh A vs. B:** Đồng thuận về xóa `self.battery_j[p_id] > 0.0` (dòng 129) và thêm `sent_at > now` (dòng 153). **Fix B** sạch và đầy đủ hơn khi dùng `eta = 0.0 if self.cfg.static_evidence_mode == "raw_u16_count" else self.cfg.ds_aoi_eta`, thêm kiểm tra cửa sổ E2E ACK `has_e2e_ack_window_capacity(u, p_id)` khớp `inject_v67.py:96-105`, và đồng bộ thứ tự `transition.py` (`inject -> network -> move -> sense -> zhang_reward_and_penalty -> gcs_metrics -> observe`).
- **Quyết định Hợp nhất (Chọn Fix B):** Áp dụng trọn vẹn bản vá `observations.py`, `delivery.py` và `transition.py` của Fix B.

---

## 4. BỘ REGRESSION TEST THỰC CHẤT (KHÔNG MOCK GIẢ TẠO) THEO TỪNG WAVE

Tất cả test chạy trực tiếp trên kernel Warp GPU thật và mô-đun CPU thật tại `tests/v385_w5/`:

1. **Gate Wave 0 (`tests/v385_w5/test_wave0_blockers.py` — `C01`, `C02`, `C03`, `C04`, `C14`):**
   - `test_c01_hover_and_5x_peer_gossip_bounded`: 1 UAV đứng yên 500 bước trên 11 ô FoV phát sang GCS + 5 peer $\implies$ `gcs_du_gain_v386 <= 11.0 + 1e-4`, peer gossip shaping `== 0.0`, tổng shaping `<= 22.0 + 1e-3`; chuỗi gói `(1, 2, 3)` bằng đúng gói đơn `(3)` (`< 1e-6`).
   - `test_c02_c03_latched_truth_r2_and_zero_data_silent`: (a) chuỗi dao động 8 tick `(2,0)->(2,1)->...->(5,3)` cho `0.0` trên ô `truth=0` và đúng `+10.0` (1 lần) trên ô `truth=1`; (b) 6 UAV im lặng (`chosen == 0`) 40 bước qua mục tiêu $\implies$ `r1 == 0.0, r2 == 0.0`.
   - `test_c04_exact_per_uav_idle_exemption`: (a) `tx_s=0.01s, P_RF=0.025W (P_DC=0.625W)` với cả `idle_w=0.2W` và `idle_w=0.8W` $\implies$ `radio_avoidable_energy_j == 0.00625 J` (0% chiết khấu); (b) UAV 0 retire trước `debit_actual_radio_v383`, 5 UAV còn lại phát `40ms @ 100mW` $\implies$ tổng `avoidable_j == 0.200 J` (0% bù chéo); (c) `failed == 1` $\implies$ `exempt_logged == 0.0`.
   - `test_c14_uq88_256_equals_raw_1`: `static_raw_count=0, raw_pos=256` khớp tuyệt đối `static_raw_count=1, raw_pos=1` ($m_T = 0.80, m_U = 0.20, \text{lệch} < 10^{-6}$).

2. **Gate Wave 1 (`tests/v385_w5/test_wave1_core_metrics_privacy.py` — `C05`, `C06`, `C07`, `C08`, `C10`, `C12`, `C15`, `C16`, `C17`):**
   - `test_c05_episode_metrics_active_and_non_null_denom`: `ep1(targets=15, tp_active=10, gcs_tp=15, gcs_fp=0, gcs_fp_ever=2)` + `ep2(targets=0 -> None)` $\implies$ `mean_target_coverage == 10/15`, `mean_gcs_false_positives == 0.0`, có đủ `mean_aoi_s`, `mean_team_coverage_pct`, `mean_mission_success`.
   - `test_c06_c10_xue_eq9_and_ar1_2tick_fp_block`: (a) $N_+=3, m_f=0.8, \eta=0.02, \Delta t=50\text{s}$ cho `0.364936` (`< 1e-6`) trên cả CPU & GPU, `aoi_ewma == (0 if static_raw_count else 1)`; (b) 2 tick báo giả liên tiếp trên ô trống ($\rho=0.7$ UQ8.8 hoặc `cooldown=5` raw) giữ $m_T < 0.95$.
   - `test_c07_c08_spatial_ds_privacy_and_obs_denominators`: đột biến sổ cái UAV `1..5` & GCS $\implies \Delta \text{local\_ds}_0 \equiv 0$; `1200` dirty Data-Mule $\implies$ `obs[11] == 0.5`; `6` tuyến hợp lệ $\implies$ `obs[13] == 1.0`.
   - `test_c12_c15_c16_c17_integrity_and_gates`: (a) `dual_fidelity_eval` trả `p95_aoi=None` khi thiếu mẫu thô, `safety_violations=5 => mission_success=0%`; (b) `source_workload_v330` hoàn nguyên `data_header_us` kể cả khi exception; (c) `fixed_both_learn_route` với 1 UAV chết ở bước 50/100 vẫn qua cổng `compare_rf100_learner_v375.py` (`mean_p_hello_w == 0.100`); (d) DSDV `v383_control_lost_total=[5]` ném `RuntimeError`, Neighbor82 đổi tên đủ 5 khóa `legacy_storage_all_at_stop_*`; (e) 6 UAV cắt ngang nhau giữa bước $\implies$ `extra_pair == 6, dr == -180.0`, không phạt đúp UAV đã va chạm cuối bước.

3. **Gate Wave 2 (`tests/v385_w5/test_wave2_obstacle_power_cpu_parity.py` — `C09`, `C11`, `C13`):**
   - `test_c09_unified_obstacle3_los_and_dsdv_parity`: `neighbor82_v377=True` và `False` cho đầu ra trùng khớp tuyệt đối (`max_abs_diff == 0.0`), slot trống `(1, 1, 1)`, tòa nhà B sau tòa nhà A bị che khuất.
   - `test_c13_prior_power_sub_100mw_and_required_cap`: `max_learned_power_w = 0.05 W` giữ `prior_hello <= 0.05 W` tại `t = 0` và sau reset; gọi `_obs95(world, h, d)` thiếu `max_power_w` ném `TypeError`.
   - `test_c11_cpu_zero_battery_oracle_and_parity`: đặt `env.battery_j[1] = 0.0` không đổi `obs[0]` / `mask[0]`; `sent_at > now` bị loại; CPU vs GPU DS mass khớp `< 1e-5`.

```bash
# Chạy kiểm định theo từng Wave + kiểm tra trần <= 500 LOC
pytest -q tests/v385_w5/test_wave0_blockers.py
pytest -q tests/v385_w5/test_wave1_core_metrics_privacy.py
pytest -q tests/v385_w5/test_wave2_obstacle_power_cpu_parity.py
wc -l scripts/gpu/train_one_hop_power_v365.py  # Bắt buộc <= 500
```
