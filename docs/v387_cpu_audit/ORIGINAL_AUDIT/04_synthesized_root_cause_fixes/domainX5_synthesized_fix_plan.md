# KẾ HOẠCH TỔNG HỢP VÁ LỖI TẬN GỐC V386 — DOMAIN X5
**(DS Evidence Theory, AoI, Reward Hacking, `funded_idle_baseline_v386`, `_normalize_prior_power_v385`, POMDP Privacy, CPU/GPU Parity, Metrics & Experiments)**

- **Phạm vi:** Hợp nhất phương án từ Fix Architect A (`domainX5_fixA.md`) và Fix Architect B (`domainX5_fixB.md`) dựa trên phán quyết Trọng tài (`domainX5_arbiter.md`) và đối chiếu trực tiếp mã nguồn V386 (`V386_FULL_SOURCE_99_ISSUE_CPU_EVIDENCE_20261210/SOURCE`).
- **Tổng số lỗi xác nhận:** **18/18** (`X5-C01` – `X5-C18`: `17 CONSENSUS_ACCEPTED` + `1 ARBITER_CONFIRMED`).
  - **Mức độ:** `CRITICAL` (2: `C01, C02`), `HIGH` (12: `C03, C05–C09, C11–C15, C18`), `MEDIUM` (4: `C04, C10, C16, C17`).
  - **Phân loại hành động:**
    - `CODE_BUG` (bắt buộc vá tận gốc, tuân thủ `<= 500 LOC/file`): `C01, C04–C07, C09, C11–C18` + phần lỗi code của `C02, C03, C08`.
    - `RESEARCH_DESIGN` (giữ công tắc cấu hình / ablation có kiểm soát): `C10` + phần lựa chọn công thức của `C02, C03, C08`.
  - **Khả năng chạm tới:** `ACTIVE_NEIGHBOR82` (13), `SHARED_CORE` (4: `C05, C12–C14`), `LEGACY` (1: `C15`).

---

## 1. KẾ HOẠCH KIỂM SOÁT KÍCH THƯỚC TỆP (`<= 500 LOC/file`)

Qua kiểm tra `wc -l` trực tiếp trên mã nguồn V386, hai tệp trung tâm đang vượt hoặc sát ngưỡng 500 dòng:
1. `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py`: **537 LOC** (đã vượt 500 LOC).
   - **Giải pháp tách module:** Tách các hàm toán học DS/AoI thuần túy (`_ds_v79`, `_fuse_uq88_v364`, `_ds_aoi_discount_v386`, `_ds_effective_counts_v386`) sang module mới `research/zhang_xue/src/zhang_xue/gpu/kernels/ds_fusion_v386.py` (~110 LOC). Khi đó `mission_v79_kernels.py` giảm xuống ~420 LOC (`<= 500 LOC`).
2. `scripts/gpu/train_one_hop_power_v365.py`: **481 LOC** (rất sát ngưỡng 500 LOC; nếu chèn thêm các bản vá `X5-C01`, `X5-C07`, `X5-C16`, `X5-C18` sẽ vượt 500 LOC).
   - **Giải pháp tách module:** Tách các hàm tổng hợp chỉ số RF100/năng lượng/GCS snapshot (`summarize_rf100_power_v386`, `capture_final_gcs_metrics_v386`) sang `scripts/gpu/one_hop_metrics_helpers_v386.py` (~75 LOC). Khi đó `train_one_hop_power_v365.py` còn ~435 LOC (`<= 500 LOC`).
3. Các tệp sát ngưỡng khác (`transition.py` = 476 LOC, `mission_v79.py` = 451 LOC) chỉ áp dụng bản vá phẫu thuật (`< 25 LOC`), đảm bảo giữ nguyên `<= 500 LOC`.

---

## 2. ĐỐI CHIẾU FIX A vs FIX B & PHƯƠNG ÁN HỢP NHẤT (`X5-C01` – `X5-C18`)

### WAVE 0 — P0 BLOCKERS (`X5-C01`, `X5-C02`, `X5-C03`, `X5-C04`, `X5-C05`, `X5-C18`)

#### `X5-C01` [CRITICAL | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386`]
**Triệu chứng:** Bay lơ lửng tại chỗ vẫn cộng dồn `ledger_pos/neg` ở tần số 1 Hz trên 11–12 ô FoV ngay cả khi $m(U) \to 0$, và gossip 6 UAV tạo vòng lặp khuếch đại phần thưởng `+32,400..+66,000`/tập (gấp nhiều lần trần nhiệm vụ `+12,615`).
- **So sánh A vs B:**
  - *Fix A:* Dùng `_fuse_uq88_v364` kết hợp thanh ghi đơn điệu `gcs_min_u_v386` (high-watermark dưới AoI) + nhánh `peer_min_u_v386 / (n_uav - 1)` có cổng `gcs_min_u > 0.05` + `sensor_revisit_cooldown_steps = 5`.
  - *Fix B:* Đặt `w_peer = 0.0` (triệt tiêu hoàn toàn shaping gossip giữa các peer để chặn 5x gossip-farming) + tính `u_drop = ds_prev[2] - ds_new[2]`.
- **Phân giải xung đột & Hợp nhất tối ưu:** Kết hợp điểm mạnh nhất của cả hai: dùng **high-watermark đơn điệu `gcs_min_u_v386`** qua `_fuse_uq88_v364` + **`sensor_revisit_cooldown_steps = 5`** của Fix A (để không bị farm AoI hồi phục khi bay lơ lửng) **VÀ** đặt **`w_peer = 0.0`** mặc định của Fix B (loại bỏ triệt để kênh khuếch đại gossip 5x trên Neighbor82, giữ công tắc ablation `w_peer_shaping: float = 0.0`).
- **Tệp đích:** `mac_delivery_v383.py`, `mission_v79.py`, `train_one_hop_power_v365.py`, `train_joint_radio_v345.py`.
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py
@@ -194,14 +194,14 @@
-    ds_prev = _ds_v79(prev_pos, prev_neg, logmf, logme)
-    ds_new = _ds_v79(new_pos, new_neg, logmf, logme)
-    gain = wp.max(0.0, ds_prev[2] - ds_new[2])
+    ds_new = _fuse_uq88_v364(new_pos, new_neg, net.gcs_latest[e, c], now_us, logmf, logme, eta, static_raw_count)
+    prev_min_u = net.gcs_min_u_v386[e, c]
+    gain = wp.max(0.0, prev_min_u - ds_new[2])
+    if ds_new[2] < prev_min_u:
+        net.gcs_min_u_v386[e, c] = ds_new[2]
```
Và tại `train_one_hop_power_v365.py` / `train_joint_radio_v345.py`: đặt mặc định `w_peer = 0.0` và `sensor_revisit_cooldown_steps = 5` trong `mission_v79.py`.

---

#### `X5-C02` [CRITICAL | `CODE_BUG` + `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V386`]
**Triệu chứng:** Trong `mission_v288.py:78-82`, `above[e, c]` bị gán lại về `0` khi `m(F)` dao động dưới ngưỡng `threshold`, cho phép kích hoạt thưởng `+10.0` nhiều lần trên cùng 1 ô (Monte Carlo TB `1.221` lần/ô, tối đa `6` lần = `+60.0`).
- **So sánh A vs B:** Cả Fix A và Fix B đồng thuận 100%:
  1. `CODE_BUG`: Chuyển `above[e, c]` thành chốt một chiều vĩnh viễn (`latch`: chỉ reset khi hết tập).
  2. `RESEARCH_DESIGN`: Thêm công tắc `v288_require_truth: bool = False` (mặc định `False` theo Zhang Eq. 28, bật `True` khi chạy ablation đối chứng).
- **Tệp đích:** `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:55-83`.
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
@@ -78,6 +78,7 @@
         prev_u[e,c]=ds[2]
         currently_above=ds[0]>=threshold
-        if currently_above and above[e,c]==wp.uint8(0):
+        truth_ok = (truth[e,c] != wp.uint8(0)) if require_truth != 0 else True
+        if currently_above and truth_ok and above[e,c]==wp.uint8(0):
             crossings[e,c]=wp.uint8(1)
-        above[e,c]=wp.uint8(1) if currently_above else wp.uint8(0)
+            above[e,c]=wp.uint8(1)
```

---

#### `X5-C03` [HIGH | `RESEARCH_DESIGN` + `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386`]
**Triệu chứng:** `mission_v288.py:64-75` dùng chung bảng `ledger[e,u,u,c]` toàn cục (+12,150) áp đảo phần thưởng giao hàng 802.11b về GCS (+465) gấp `26.13x`; đồng thời dòng `117` ghi `components[e,1] += r2` làm nhiễm bẩn cột telemetry `delivered` của GCS và thiếu chế độ reset ô theo Xue Eq. (12).
- **So sánh A vs B:**
  - *Xung đột telemetry `components[e, 1]` (`CODE_BUG`):* Fix A vẫn ghi `components[e,1] += r2` khi `gcs_grounded != 0 and r_tp == 0`; Fix B chuyển `r2` sang `components[e,6] += r2` để giữ `components[e,1]` hoàn toàn thuần khiết cho số liệu giao hàng GCS ở mọi chế độ.
  - *Phần `RESEARCH_DESIGN`:* Cả hai đều thêm công tắc `v288_gcs_ledger_only` và chế độ reset ô theo Xue Eq. (12).
- **Phân giải xung đột & Hợp nhất tối ưu:** Chọn phương án của **Fix B** cho `components[e,6] += r2` (bảo toàn bất biến tổng 8 thành phần `sum(components[e,:]) == reward[e]` và không bao giờ làm nhiễu `components[e,1]` của GCS), kết hợp các công tắc ablation `v288_gcs_ledger_only` và `v288_xue_eq12_reset`.
- **Tệp đích:** `mission_v288.py:64-75, 113-117`, `radio_listen_world_v345.py`.
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
@@ -114,4 +114,4 @@
-        # component0 = Zhang cognitive; component1 = GCS delivery + new crossing.
         components[e,0]+=r1
-        components[e,1]+=r2
+        components[e,6]+=r2  # X5-C03: tách riêng Zhang discovery crossing khỏi cột GCS delivery (components[e,1])
```

---

#### `X5-C04` [MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V386`]
**Triệu chứng:** `funded_idle_baseline_v386` trên CPU ước lượng xấp xỉ `idle_exposure` và đối chiếu `min(listen, idle_exposure)` gây sai số khi có `rx_decoded_airtime_us > 0` và UAV cạn pin giữa bước; đồng thời `train_joint_radio_v345.py` và `effective_runtime_manifest_v378.py` chưa ghi nhận đầy đủ `funded_idle_baseline_v386`.
- **So sánh A vs B:**
  - *Fix A:* Tính ngược `funded_frac` trên CPU bên trong `one_hop_energy_ledger_v386.py`.
  - *Fix B:* Sửa trực tiếp kernel `debit_actual_radio_v383` trong `radio_energy_v383.py` (chỉ 62 LOC) để xuất chính xác `net.radio_idle_exact_j[e, u] = idle_w * listen_s * funded_fraction` (sai số bằng `0.0`).
- **Phân giải xung đột & Hợp nhất tối ưu:** Chọn **Fix B** cho độ chính xác tuyệt đối tại kernel `radio_energy_v383.py`, kết hợp đồng bộ `one_hop_energy_ledger_v386.py`, `train_joint_radio_v345.py:189-190` và `effective_runtime_manifest_v378.py` (ghi nhận `funded_idle_baseline_v386`).
- **Tệp đích:** `radio_energy_v383.py:15,52-55`, `one_hop_energy_ledger_v386.py:61-65`, `train_joint_radio_v345.py:189-190`, `effective_runtime_manifest_v378.py`.
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
@@ -15,2 +15,3 @@
     actual[e,u]=0.0
     net.radio_listen_energy_j[e,u]=0.0
+    net.radio_idle_exact_j[e,u]=0.0
@@ -52,3 +53,4 @@
     if dims.radio_listen_energy!=0:
         funded_fraction=actual[e,u]/joules if joules>0.0 else 0.0
         net.radio_listen_energy_j[e,u]=listen_j*funded_fraction
+        net.radio_idle_exact_j[e,u]=idle_w*listen_s*funded_fraction
```

---

#### `X5-C05` [HIGH | `CODE_BUG` | `SHARED_CORE` | `PARTIAL_FIX_V386`]
**Triệu chứng:** `mission_v288.py:66-68` đã chia `/256.0` nhưng thiếu hệ số suy giảm AoI `wp.exp(-eta * age_s)` (lệch `+0.6069` tại `age=100 s, eta=0.02`); trong khi `mac_delivery_v383.py:196-203` hoàn toàn thiếu `/256.0` (khuếch đại `256x`).
- **So sánh A vs B:** Fix A định tuyến cả hai qua helper hợp nhất `_fuse_uq88_v364` (trong `ds_fusion_v386.py`); Fix B viết nội tuyến `wp.exp(-eta * age_s) / 256.0` trong `mission_v288.py`.
- **Phân giải xung đột & Hợp nhất tối ưu:** Chọn **Fix A** — định tuyến cả `mission_v288.py` và `mac_delivery_v383.py` qua `_fuse_uq88_v364` trong `ds_fusion_v386.py` để đảm bảo parity 100% và giảm trùng lặp code (`<= 500 LOC`).
- **Tệp đích:** `ds_fusion_v386.py`, `mission_v288.py:65-68`, `mac_delivery_v383.py:196-203`.

---

#### `X5-C18` [HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386`]
**Triệu chứng:** `train_one_hop_power_v365.py:376-377` gọi `world.auto_reset_gpu()` ngay khi `done.any()`, xóa trắng bộ đếm `pdr_gcs_offered`, `pdr_gcs_received`, `stats_gcs_delivery_delay_us_v312`, `stats_control_generated_v312` trước khi dòng `449` gọi `read_neighbor82_gcs_metrics_v381(world.network)` nếu tập kết thúc ở bước cuối `t = end_step - 1`.
- **So sánh A vs B:** Cả hai đồng thuận chụp snapshot `read_neighbor82_gcs_metrics_v381(world.network)` **trước** `world.auto_reset_gpu()` tại bước cuối (Fix B thêm cờ `if neighbor82_v377 and (t + 1 == end_step)` để không tốn chi phí đọc ở các bước trung gian).
- **Hợp nhất tối ưu:** Đặt logic chụp snapshot vào helper `capture_final_gcs_metrics_v386` trong `scripts/gpu/one_hop_metrics_helpers_v386.py` (giữ `train_one_hop_power_v365.py <= 500 LOC`) và gọi ngay trước `world.auto_reset_gpu()` khi `t + 1 == end_step`.
- **Tệp đích:** `scripts/gpu/train_one_hop_power_v365.py:376-377, 449`, `scripts/gpu/one_hop_metrics_helpers_v386.py`.

---

### WAVE 1 — HIGH SEVERITY SHARED/CORE & METRICS (`X5-C06`, `X5-C07`, `X5-C08`, `X5-C09`, `X5-C11`, `X5-C12`, `X5-C13`, `X5-C14`, `X5-C15`)

#### `X5-C06` [HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V386`]
**Triệu chứng:** `one_hop_episode_metrics_v383.py:13-22` đọc `gcs_tp` (chưa lọc ô đang active/tươi) và `gcs_fp_ever`, gộp chung phần thưởng shaping với phần thưởng nhiệm vụ, và thiếu các chỉ số `mean_aoi_s`, `team_coverage_pct`, `mission_success`.
- **Đối chiếu mã nguồn V386 (giải quyết xung đột A vs B):** Kiểm tra trực tiếp `one_hop_episode_metrics_v383.py:9-22` cho thấy `world.buffers` hiện chỉ có `truth`, `gcs_tp`, `gcs_fp_ever`, `episode_id`, `episode_step`, `termination_reason`, `terminated`, `truncated` — **không tồn tại** các key `b['mean_aoi_s']` hay `b['team_tp_active']` như Fix A giả định!
- **Phân giải xung đột & Hợp nhất tối ưu:** Áp dụng phương pháp tính toán trực tiếp từ `world.network.data` (`gcs_latest`, `ledger_gen`, `now_us`) và `world.buffers` của **Fix B**, tách rõ `mission_return` và `return` (shaping), đồng thời xuất `mean_aoi_s`, `team_coverage_pct`, `mission_success = (tp == targets and fp == 0 and safety_ok)`.
- **Tệp đích:** `scripts/gpu/one_hop_episode_metrics_v383.py:8-42`, `scripts/gpu/train_one_hop_power_v365.py:375`.

---

#### `X5-C07` [HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386`]
**Triệu chứng:** Tính trung bình công suất RF100 chia cho tổng số UAV (`6`) cả khi có UAV cạn pin (inactive) và chia `active_uav_seconds` thiếu nhân `dt_s`.
- **So sánh A vs B:** Gần như giống hệt (`h[active].sum()`, `active_uav_steps`, `active_uav_seconds *= dt_s`). Xung đột nhỏ: Fix A dùng `max(1, active_uav_steps)`; Fix B trả về `None` khi `active_uav_steps == 0` để tránh làm méo trung bình bằng `0.0`.
- **Phân giải xung đột & Hợp nhất tối ưu:** Chọn **Fix B** (trả về `None` khi `active_uav_steps == 0`) và đặt hàm tổng hợp vào `one_hop_metrics_helpers_v386.py` để giữ `train_one_hop_power_v365.py <= 500 LOC`.
- **Tệp đích:** `scripts/gpu/train_one_hop_power_v365.py:261-270,307,436-437`, `scripts/gpu/compare_rf100_learner_v375.py:63-66`, `scripts/gpu/one_hop_metrics_helpers_v386.py`.

---

#### `X5-C08` [HIGH | `RESEARCH_DESIGN` + `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386`]
**Triệu chứng:** `mission_v79_parameters.py:15-16` khóa cứng `aoi_ewma` sai ngữ nghĩa với `static_raw_count`, cấm tổ hợp `zhang_max + ds_aoi_eta > 0`, và thiếu phép chiết khấu khối lượng Shafer theo Xue Eq. (9): $m'(T) = \psi m(T), m'(F) = \psi m(F), m'(\Theta) = 1 - \psi(m(T)+m(F))$ với $\psi = e^{-\eta \Delta t}$.
- **Phân giải & Hợp nhất tối ưu:**
  - `CODE_BUG`: Sửa `aoi_ewma = not bool(params.static_raw_count)`.
  - `RESEARCH_DESIGN`: Thêm công tắc ablation `allow_zhang_max_with_aoi: bool = False` và `ds_aoi_discount_mode: str = "count_aging" | "xue_mass_discount"` (mặc định giữ backward-compat, mở đường chạy thực nghiệm Xue Eq. 9).
  - Tách các hàm DS/AoI thuần túy sang `ds_fusion_v386.py` để kéo `mission_v79_kernels.py` từ 537 LOC xuống ~420 LOC (`<= 500 LOC`).
- **Tệp đích:** `mission_v79_parameters.py:15-16`, `mission_v79.py:144`, `mission_v79_kernels.py` -> `ds_fusion_v386.py`, `mac_delivery_v383.py`.

---

#### `X5-C09` [HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386`]
**Triệu chứng:** Sai mẫu số chuẩn hóa trong `mission_v79_reset_obs.py`: `obs[11]` chia thiếu `N_UAV * NUM_CELLS`, `obs[12]` đếm cả `dst == u`, `obs[13]` chia sai mẫu số `N_UAV`, và mask 3D legacy `mask[e,u,0..2]` lệch pha với `hop_mask_v365`.
- **So sánh A vs B:** Đồng thuận 100%.
- **Tệp đích:** `mission_v79_reset_obs.py:208-252`, `compact_actor_obs_v370.py`, `local_power_obs_v376.py`, `one_hop_world_v365.py`.

---

#### `X5-C11` [HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386`]
**Triệu chứng:** `metrics_v313.py` kiểm tra thiếu `v383_control_lost_total + control_lost` và dùng 5 key `all_at_stop_*` sai ngữ nghĩa cho Neighbor82.
- **So sánh A vs B (Xung đột):** Fix A ném `RuntimeError` cho **cả** `dsdv` và `neighbor82` khi `control_fifo` thiếu đồng bộ; Fix B ném `RuntimeError` cho `dsdv` và thêm cờ boolean `control_fifo_valid` cho cả hai.
- **Phân giải xung đột & Hợp nhất tối ưu:** Kết hợp cả hai: luôn xuất cờ `control_fifo_valid: bool` trên mọi bản ghi và ném `RuntimeError` nghiêm ngặt khi `strict_control_fifo_check=True` (mặc định `True` cho `dsdv` và `neighbor82` ở chế độ production). Đồng thời đổi tên 5 key `all_at_stop_*` sang `neighbor82_stop_trigger_*` khi chạy Neighbor82.
- **Tệp đích:** `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:33-35, 76-77, 120-124`.

---

#### `X5-C12` [HIGH | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V386`]
**Triệu chứng:** `ds_correlation_mitigation.py` dùng `SUM` thay vì `MAX` khi gộp tương quan, thiếu `reset()`, và hệ số làm mượt thời gian chưa đồng bộ giữa chế độ động và tĩnh.
- **So sánh A vs B (Xung đột công thức):**
  - *Fix A:* Hệ số hiệu chỉnh tương quan hiệu dụng $(1 - \hat{\rho}^{\Delta t}) / (1 + \hat{\rho}^{\Delta t})$ + `cooldown = 5`.
  - *Fix B:* Hệ số $(1 - \hat{\rho}^{\Delta t})$ + `cooldown = 3` cho chế độ tĩnh.
- **Phân giải xung đột & Hợp nhất tối ưu:** Dùng **công thức chuẩn Bartlett/AR(1)** $(1 - \hat{\rho}^{\Delta t}) / (1 + \hat{\rho}^{\Delta t})$ của **Fix A** (hội tụ đúng giới hạn $N_{\text{eff}} = 1$ khi $\hat{\rho} \to 1, \Delta t = 1$ và $N_{\text{eff}} \to \Delta N$ khi $\hat{\rho} \to 0$) với `sensor_revisit_cooldown_steps = 5`, đồng bộ `SUM -> MAX` và bổ sung `reset()` đầy đủ trong `ds_correlation_mitigation.py`.
- **Tệp đích:** `ds_correlation_mitigation.py`, `mission_v79.py:82`, `mission_v79_kernels.py:304-338` (qua `ds_fusion_v386.py`).

---

#### `X5-C13` [HIGH | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V386`]
**Triệu chứng:** `zhang_no_shield_v284.py:183-210` phạt trùng lặp nhiều lần nếu UAV va chạm liên tiếp khi cắt ngang nhau thay vì giới hạn theo 6 UAV.
- **So sánh A vs B:** Đồng thuận 100%: dùng bitmask 6-bit `swept_mask & (~end_collided_mask)` để chặn tối đa `6` UAV/bước (`-180.0`).
- **Tệp đích:** `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:183-210`.

---

#### `X5-C14` [HIGH | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V386`]
**Triệu chứng:** Cụm 4 lỗi metrics & thực nghiệm:
  1. `dual_fidelity_eval.py`: hardcode `120.0` cho `censored_aoi`, chia `p95_aoi` cho `w_sum` (cả các tập `None`), thiếu kiểm tra `safety_ok` trong `success`.
  2. `source_workload_v330.py`: `random.Random(seed + source)` gây đụng hạt giống giữa các cặp `(seed, source)`, dùng `round` thay vì `ceil`, và ghi đè `net.dims.data_header_us` không khôi phục.
  3. `hello_data_experiment_v338.py`: hardcode `p_dc_tx = 1.0` và chia `goodput_bps` cho `steps` thay vì `steps * dt_s`.
  4. `v177_model_metrics.py`: hardcode `(553, 3318, 6, 2)` và `num_targets = 15`.
- **So sánh A vs B:** Đồng thuận 100% trên cả 4 tệp.
- **Tệp đích:** `dual_fidelity_eval.py`, `source_workload_v330.py`, `hello_data_experiment_v338.py`, `v177_model_metrics.py`.

---

#### `X5-C15` [HIGH | `CODE_BUG` | `LEGACY` | `UNFIXED_IN_V386`]
**Triệu chứng:** Phân kỳ CPU vs GPU và rò rỉ POMDP oracle trên môi trường CPU legacy:
  1. `observations.py:129`: đọc `self.battery_j[p_id] > 0.0` khi `compact3_decentralized_peer_select=False`.
  2. `observations.py:153`: thiếu kiểm tra `now < sent_at` và cửa sổ E2E ACK (`has_e2e_ack_window_capacity`).
  3. `delivery.py:125`: ép `eta = 0.0` khi `ds_fusion_mode != "sum"`, phân kỳ với `allow_zhang_max_with_aoi`.
  4. `transition.py:109-190`: thứ tự bước `step()` lệch pha với vòng lặp Warp GPU.
- **Hợp nhất tối ưu:** Áp dụng cả hai bổ sung an toàn: bỏ hoàn toàn nhánh đọc `self.battery_j[p_id]` (chỉ dùng `active_routes`), thêm `sent_at > now` + `has_e2e_ack_window_capacity(u, p_id)` của Fix B, đồng bộ `eta` trong `delivery.py` với `allow_zhang_max_with_aoi`, và căn chỉnh thứ tự `step()` trong `transition.py` (giữ `<= 500 LOC`).
- **Tệp đích:** `observations.py`, `delivery.py`, `transition.py`.

---

### WAVE 2 — MEDIUM SEVERITY & ABLATION (`X5-C10`, `X5-C16`, `X5-C17`)

#### `X5-C10` [MEDIUM | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386`]
**Triệu chứng:** `zhang_local_ds_v280.py:33-41` chỉ đọc 1 ô `50 m x 50 m` dưới tâm UAV (9.1% FoV), làm Actor MLP không có trí nhớ bị mù hướng gradient bất định trong FoV.
- **Hợp nhất tối ưu (`RESEARCH_DESIGN` Ablation Switch):** Giữ `local_ds_obs_mode = "single_cell_zhang_2d"` (2D) làm mặc định để bảo toàn ABI 88D/89D/90D; thêm chế độ ablation `"patch3x3_compass_22d"` (18D lưới `3x3` quanh UAV + 4D la bàn trung bình $m(U)$ theo 4 hướng trong bán kính FoV 100 m, hoàn toàn non-oracle từ bộ nhớ cục bộ `rx = u`).
- **Tệp đích:** `research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py:14-70`.

---

#### `X5-C16` [MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V386`]
**Triệu chứng:** `train_one_hop_power_v365.py:151-152, 382-383` khởi tạo/reset `prior_hello/data = POWER_REF (0.1 W)` bị cắt ngọn khi `max_learned_power_w < 0.1 W`; `_obs95` và `hop_observation95_v365` giữ mặc định `max_power_w = 0.5 W`.
- **So sánh A vs B (Xung đột):** Fix A dùng default `None` rồi fallback về `world.params.max_learned_power_w`; Fix B bỏ hoàn toàn default `.5` và ép `TypeError` nếu caller không truyền tường minh `max_power_w`.
- **Phân giải xung đột & Hợp nhất tối ưu:** Chọn **Fix A** với hỗ trợ tách kênh `max_hello_power_w` / `max_data_power_w` + tự đọc `world.params.max_learned_power_w` khi `None` (vừa không làm gãy các script caller hiện hữu, vừa hết lỗi nén dải 0.5 W), đồng thời dùng `init_hello_w = min(POWER_REF, max_hello_power_w)` (hoặc `fixed_h` nếu cố định) trong `train_one_hop_power_v365.py`.
- **Tệp đích:** `train_one_hop_power_v365.py:151-152, 382-383`, `train_joint_radio_v345.py:43-50`, `one_hop_world_v365.py:185-186`.

---

#### `X5-C17` [MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V386`]
**Triệu chứng:** `zhang_obstacle3_v332.py:157` chỉ bật `_obstacle3_v385` (padding `(1,1,1)`) cho `neighbor82_v377=True`, để DSDV/HELLO110 dùng zero-padding `(0,0,0)`; dòng `121-122` trả vector tâm `(cx, cy)` thay vì biên gần nhất `(edx, edy)`.
- **So sánh A vs B:** Đồng thuận 100% sửa `dx = edx, dy = edy` và dùng `_obstacle3_v385` mặc định cho mọi giao thức (Fix B giữ thêm công tắc ngược `legacy_obstacle3_zero_pad_v332` nếu cần tái lập baseline cũ).
- **Tệp đích:** `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:120-122, 156-158`.

---

## 3. LỘ TRÌNH TRIỂN KHAI THEO WAVE & THỨ TỰ PHỤ THUỘC

| Wave | Thứ tự phụ thuộc | Mã lỗi | Tệp thay đổi (đảm bảo `<= 500 LOC`) |
| :--- | :--- | :--- | :--- |
| **Wave 0 (P0)** | 1. Tách module DS thuần túy | `X5-C05, X5-C08` | Tạo `ds_fusion_v386.py`; rút gọn `mission_v79_kernels.py` |
| **Wave 0 (P0)** | 2. Kernel radio & MAC delivery | `X5-C01, X5-C04, X5-C05` | `radio_energy_v383.py`, `mac_delivery_v383.py`, `mission_v79.py` |
| **Wave 0 (P0)** | 3. Reward & Telemetry V288/Ledger | `X5-C02, X5-C03, X5-C04` | `mission_v288.py`, `one_hop_energy_ledger_v386.py`, `effective_runtime_manifest_v378.py`, `radio_listen_world_v345.py` |
| **Wave 0 (P0)** | 4. Tách helper & snapshot GCS | `X5-C01, X5-C18` | Tạo `one_hop_metrics_helpers_v386.py`; cập nhật `train_one_hop_power_v365.py`, `train_joint_radio_v345.py` |
| **Wave 1 (P1)** | 5. DS/AoI, Tương quan & Va chạm | `X5-C08, X5-C12, X5-C13` | `mission_v79_parameters.py`, `ds_correlation_mitigation.py`, `zhang_no_shield_v284.py` |
| **Wave 1 (P1)** | 6. Quan sát Actor & Metrics | `X5-C06, X5-C07, X5-C09, X5-C11` | `one_hop_episode_metrics_v383.py`, `compare_rf100_learner_v375.py`, `mission_v79_reset_obs.py`, `compact_actor_obs_v370.py`, `local_power_obs_v376.py`, `one_hop_world_v365.py`, `metrics_v313.py` |
| **Wave 1 (P1)** | 7. Thực nghiệm & Legacy CPU Parity | `X5-C14, X5-C15` | `dual_fidelity_eval.py`, `source_workload_v330.py`, `hello_data_experiment_v338.py`, `v177_model_metrics.py`, `observations.py`, `delivery.py`, `transition.py` |
| **Wave 2 (P2)** | 8. Ablation & Edge-case Power/Obs | `X5-C10, X5-C16, X5-C17` | `zhang_local_ds_v280.py`, `zhang_obstacle3_v332.py`, `train_one_hop_power_v365.py`, `train_joint_radio_v345.py`, `one_hop_world_v365.py` |

---

## 4. MA TRẬN KIỂM THỬ HỒI QUY KHÔNG MOCK (NON-MOCKED REGRESSION TESTS)

Tất cả kiểm thử chạy trực tiếp trên Warp CPU/GPU world và bộ giải toán học thật tại `tests/regression/test_domain_x5_v386.py` (`<= 350 LOC`, **không dùng `unittest.mock`**):

| Nhóm Test | Mã lỗi bao phủ | Kịch bản thực thi thật (Warp GPU / CPU) | Điều kiện Pass (Assertions) |
| :--- | :--- | :--- | :--- |
| **1. `test_ds_axioms_xue_eq9_anti_farming`** | `X5-C01, X5-C05, X5-C08, X5-C12` | Chạy `_fuse_uq88_v364` + 1 UAV bay lơ lửng 10 bước trên ô trống (`pf=0.2, cooldown=5, rho=0.7, w_peer=0.0`) | $m_T+m_F+m_\Theta=1\pm10^{-6}$; `xue_mass_discount` tại $N_+=3, m_f=0.8, \Delta t=50\text{ s}$ khớp `0.3649 ± 1e-3`; `gcs_min_u_v386` đơn điệu giảm, không farm thưởng |
| **2. `test_v288_latch_and_telemetry`** | `X5-C02, X5-C03` | Chạy `WarpParallelMissionV288`: vượt ngưỡng xác nhận lần 1, cho suy giảm rồi vượt ngưỡng lần 2 | `v288_discoveries` tăng đúng 1 lần (`latch`); `components[e,1]` thuần GCS delivery, `components[e,6]` chứa `r2`, tổng 8 thành phần khớp `reward[e]` |
| **3. `test_funded_idle_exact_and_manifest`** | `X5-C04` | Chạy `debit_actual_radio_v383` với UAV có `rx_decoded > 0` và cạn pin ở 50% chi phí bước | `net.radio_idle_exact_j == idle_w * listen_s * funded_fraction`; `effective_runtime_manifest_v378` ghi nhận `funded_idle_baseline_v386` |
| **4. `test_neighbor82_metrics_rf100_and_reset`** | `X5-C06, X5-C07, X5-C11, X5-C16, X5-C18` | Chạy `train_one_hop_power_v365` với `steps == horizon` (`done.all()` bước cuối), 1 UAV cạn pin giữa tập, `fixed_hello=0.1 W, max_learned_power_w=0.05 W` | `neighbor82_gcs_metrics['rows'][0]['generated_to_gcs'] > 0`; `abs(mean_p_hello_w - 0.1) < 1e-6`; `prior_data <= 0.05`; tách biệt `mission_return` vs `return`; `metrics_v313` không còn key `all_at_stop_*` |
| **5. `test_obs_safety_obstacle3_and_eval`** | `X5-C09, X5-C13, X5-C14, X5-C17` | Kiểm tra `obs[11..13]`, va chạm 6 UAV cắt ngang, `dual_fidelity_eval`, và `obstacle3_from_world_v332` | `obs[13] == 1.0` khi đủ 6 kết nối; phạt va chạm chặn ở `-180.0`; `success == False` khi `safety_violations > 0`; `torch.equal(obs_n82, obs_dsdv)` |
| **6. `test_cpu_gpu_parity_and_pomdp_privacy`** | `X5-C15, X5-C10` | Đặt `battery_j[peer] = 0.0` trên CPU env (`compact3_decentralized_peer_select=False`) và so sánh 1 bước với Warp GPU | `mask[u, 2]` bất biến trước khi HELLO hết hạn (0 bit rò rỉ oracle); sai lệch DS giữa CPU và Warp GPU `< 1e-5`; `patch3x3_compass_22d` xuất đủ `22D` |
