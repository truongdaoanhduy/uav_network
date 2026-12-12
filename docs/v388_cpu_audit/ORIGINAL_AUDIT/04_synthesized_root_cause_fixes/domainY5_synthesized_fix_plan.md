# KẾ HOẠCH TỔNG HỢP VÁ LỖI TẬN GỐC V387 — DOMAIN Y5
**(Dempster-Shafer Evidence Theory, AoI, Reward Formulation, Telemetry, POMDP Privacy, CPU/GPU Parity & Metrics)**

- **Nguồn đối chiếu:**
  - Báo cáo Arbiter: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v387_arbiter_reports/domainY5_arbiter.md`
  - Thiết kế Fix A: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v387_fix_reports/domainY5_fixA.md`
  - Thiết kế Fix B: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v387_fix_reports/domainY5_fixB.md`
  - Mã nguồn V387 (READ-ONLY): `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v387/V387_FULL_SOURCE_97_ISSUE_CPU_EVIDENCE_20261210/SOURCE`
- **Tổng số lỗi xác nhận:** **17/17** (`16 CONSENSUS_ACCEPTED`: `Y5-C01`..`Y5-C16` + `1 ARBITER_CONFIRMED`: `Y5-C17`; `0 ARBITER_REJECTED`).
  - **Mức độ nghiêm trọng:** `CRITICAL` (2: `C02, C03`), `HIGH` (7: `C01, C04–C07, C10, C17`), `MEDIUM` (7: `C08, C09, C11–C14, C16`), `LOW` (1: `C15`).
  - **Phân tách 3 nhóm hành động bắt buộc:**
    1. **Nhóm `CODE_BUG` (13 mục — Wave 0 / Wave 1):** `Y5-C01, Y5-C02, Y5-C03, Y5-C05, Y5-C06, Y5-C07, Y5-C08, Y5-C10, Y5-C12, Y5-C14, Y5-C15, Y5-C16, Y5-C17` (cùng phần sửa code `aoi_ewma` của `Y5-C09`).
    2. **Nhóm `RESEARCH_DESIGN` (4 mục — Cờ ablation opt-in có kiểm soát):** `Y5-C04` (`v288_gcs_ledger_only`, `reward_balance_mode_v387`, `peer_information_gain_weight_v387`), `Y5-C09` (`xue_shafer_discount_v387`), `Y5-C11` (`local_ds_mode`), `Y5-C13` (`sensor_ar1_rho` / `sensor_revisit_cooldown_steps`), cùng công tắc tái lập Zhang Eq. (28) `zhang_once_per_cell_v387=False` ở `Y5-C03`.
    3. **Nhóm `LEGACY` (3 mục theo Reachability):** `Y5-C07`, `Y5-C15`, `Y5-C16` (vá đồng bộ parity và bảo toàn POMDP privacy trên các nhánh CPU/GPU cũ).

---

## 1. KIỂM SOÁT KÍCH THƯỚC TỆP (`<= 500 LOC/file`)

Qua kiểm tra `wc -l` trực tiếp trên mã nguồn V387:
- `scripts/gpu/train_one_hop_power_v365.py`: **494 LOC** (rất sát ngưỡng `500 LOC`).
  - **Quy tắc bắt buộc:** Tuyệt đối không chèn thêm hàm mới hay khối logic lớn vào tệp này. Mọi logic mới (lọc `valid_novel`, chụp snapshot cuối tập `capture_final_neighbor82_metrics_v387`, tích lũy `active_uav_seconds`) được đặt trong `scripts/gpu/one_hop_metrics_v387.py` (hiện `55 LOC` $\to$ ~`120 LOC`) hoặc `scripts/gpu/gcs_information_gain_v387.py` (hiện `61 LOC` $\to$ ~`80 LOC`). `train_one_hop_power_v365.py` chỉ sửa tối đa 4–5 dòng gọi hàm, giữ ở mức ~`497 LOC <= 500 LOC`.
- `research/zhang_xue/src/zhang_xue/environment/configuration.py`: **476 LOC** (sát ngưỡng `500 LOC`).
  - Chỉ thêm tối đa 1–2 dòng cờ ablation (`sensor_ar1_rho: float = 0.0`, `xue_shafer_discount_v387: bool = False`), giữ nguyên `<= 480 LOC`.
- `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py`: **453 LOC** (`<= 460 LOC` sau vá).
- Tất cả các tệp khác (`one_hop_world_v365.py` 250 LOC, `mission_v288.py` 171 LOC, `mac_delivery_v383.py` 261 LOC, `mission_v79_reset_obs.py` 303 LOC, `metrics_v313.py` 182 LOC, `zhang_no_shield_v284.py` 210 LOC, `train_joint_radio_v345.py` 300 LOC) đều nằm sâu dưới ngưỡng `500 LOC/file`.

---

## 2. ĐỐI CHIẾU FIX A vs FIX B & PHƯƠNG ÁN HỢP NHẤT (`Y5-C01` – `Y5-C17`)

### PHẦN A — NHÓM `CODE_BUG` (WAVE 0: CRITICAL & ACTIVE V387 FAILURES)

#### `Y5-C02` [CRITICAL | `CODE_BUG` | `SHARED_CORE` | `PARTIAL_FIX_V387`]
**Hover Count-Farming & 5× Peer Gossip-Farming vẫn mở trên nhánh ngoài Neighbor82 (`DSDV` / `HELLO90` / `HELLO110` / `V345`)**
- **So sánh A vs B:** Cả Fix A và Fix B đồng thuận 100%:
  1. `scripts/gpu/one_hop_world_v365.py:215-216`: đổi mặc định `if network_information_gain_reward_v387 is None: network_information_gain_reward_v387 = True` thay vì `neighbor82_v377`.
  2. Fix A đồng thời vá `scripts/gpu/train_joint_radio_v345.py:180-190` để dùng `gcs_information_gain_v387(world)` và `peer = torch.zeros_like(novel)` khi `network_information_gain_reward_v387=True` (bắt buộc để đóng cùng lỗ hổng trên V345, liên thông với `Y5-C07`).
- **Phương án hợp nhất:** Áp dụng cả hai sửa đổi của Fix A (cập nhật `one_hop_world_v365.py:215-216` và `train_joint_radio_v345.py:177-190`), giữ cờ `network_information_gain_reward_v387=False` làm tham số opt-in chỉ dành cho kiểm thử hồi quy V364.
```diff
--- a/scripts/gpu/one_hop_world_v365.py
+++ b/scripts/gpu/one_hop_world_v365.py
@@ -214,3 +214,3 @@
     if network_information_gain_reward_v387 is None:
-        network_information_gain_reward_v387=neighbor82_v377
+        network_information_gain_reward_v387=True
```

---

#### `Y5-C03` [CRITICAL | `CODE_BUG` (+ `RESEARCH_DESIGN` opt-in) | `SHARED_CORE` | `PARTIAL_FIX_V387`]
**`zhang_once_per_cell_v387=False` mặc định vẫn mở Discovery Oscillation Farming ($r_2$) ngoài Neighbor82**
- **So sánh A vs B:** Cả Fix A và Fix B đồng thuận:
  - `CODE_BUG`: Đặt `zhang_once_per_cell_v387 = True` làm mặc định an toàn trong `one_hop_world_v365.py:209-212` và đồng bộ `once_per_cell: bool = True` trong `mission_v79_parameters.py` / `mission_v288.py`.
  - `RESEARCH_DESIGN`: Giữ tham số tường minh `zhang_once_per_cell_v387=False` làm công tắc ablation opt-in cho thí nghiệm tái lập công thức gốc Zhang (2024) Eq. (28) cho phép re-crossing qua ngưỡng $\tau$.
- **Phương án hợp nhất:**
```diff
--- a/scripts/gpu/one_hop_world_v365.py
+++ b/scripts/gpu/one_hop_world_v365.py
@@ -207,6 +207,4 @@
     if zhang_once_per_cell_v387 is None:
-        # Default factory MUST preserve Zhang Eq.(28) upward recrossing.
-        # One-shot discovery is a distinct Neighbor82 trainer ablation.
-        zhang_once_per_cell_v387=False
+        zhang_once_per_cell_v387=True
```

---

#### `Y5-C01` [HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `NEW_IN_V387`]
**`gcs_information_gain_v387.py` thiếu kiểm tra `blocked` / `failed` và hardcode `400` ô lưới**
- **So sánh A vs B:** Cả hai đồng thuận truyền `blocked` và `failed` vào kernel `update_gcs_info_v387`, zero hóa `delta[e, c] = 0.0` và `return` sớm khi `blocked[e] != 0 or failed[e] != 0`, và thay `400` bằng `int(world.network.dims.num_cells)`. Fix A bổ sung fallback `b['post_step_blocked'] if 'post_step_blocked' in b else b['step_blocked']`; Fix B bổ sung mask `failed == 0` khi cộng `sum_fields['gcs_info_gain_v387']` trong `train_one_hop_power_v365.py`.
- **Phương án hợp nhất:** Kết hợp fallback `blocked` của Fix A trong `gcs_information_gain_v387.py` + mask `failed == 0` của Fix B tại `train_one_hop_power_v365.py:349-350` + thay `400` bằng `int(self.network.dims.num_cells)` trong `one_hop_world_v365.py:146-147, 153`.
```diff
--- a/scripts/gpu/gcs_information_gain_v387.py
+++ b/scripts/gpu/gcs_information_gain_v387.py
@@ -24,11 +24,16 @@
 @wp.kernel
 def update_gcs_info_v387(s:NetworkBuffersV67,d:SimDimsV67,
          minimum:wp.array2d(dtype=wp.float32),
          delta:wp.array2d(dtype=wp.float32),
+         blocked:wp.array(dtype=wp.uint8),
+         failed:wp.array(dtype=wp.uint8),
          logmf:float,logme:float,raw_count:int,zhang_max:int):
     e,c=wp.tid()
+    delta[e,c]=0.0
+    if blocked[e]!=wp.uint8(0) or failed[e]!=wp.uint8(0):
+        return
     p=float(0.0)
     n=float(0.0)
@@ -52,10 +57,12 @@
     if not world.params.network_information_gain_reward_v387:
         raise ValueError('GCS information shaping is disabled in this ablation')
     b=world.buffers
-    world._launch(update_gcs_info_v387,(world.envs,400),[
+    n_cells=int(world.network.dims.num_cells)
+    blocked=b['post_step_blocked'] if 'post_step_blocked' in b else b['step_blocked']
+    world._launch(update_gcs_info_v387,(world.envs,n_cells),[
         world.network.state,world.network.dims,b['gcs_min_u_v387'],
-        b['gcs_info_delta_v387'],float(world.logmf),float(world.logme),
+        b['gcs_info_delta_v387'],blocked,b['failed'],float(world.logmf),float(world.logme),
         int(world.params.static_raw_count),int(world.params.zhang_max_fusion_v364)])
     value=np.sum(b['gcs_info_delta_v387'].numpy().astype(np.float64),axis=1)
     return torch.as_tensor(value,dtype=torch.float32)
```

---

#### `Y5-C17` [HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `NEW_IN_V387` (`ARBITER_CONFIRMED`)]
**`mean_active_power_v387` trả `None` khi `active_samples == 0` gây crash `TypeError` ở downstream, và `active_uav_seconds` thiếu `* dt_s`**
- **So sánh A vs B:**
  - *Điểm đồng thuận:* Giữ `mean_active_power_v387 -> float | None` trung thực (không bịa `0.025 W`), nhân `* float(world.params.dt_s)` cho `active_uav_seconds` ở `train_one_hop_power_v365.py:311`, và xử lý `None -> 'NA'` trong `compare_neighbor82_power_v377.py`.
  - *Điểm khác biệt nhỏ:* Trong `compare_rf100_learner_v375.py:63-66`, Fix A ném `RuntimeError('Fixed HELLO not 100mW')` nếu `mean_p_hello_w is None`; Fix B đặt `hello_err = None if p_h is None else ...`.
- **Phân giải & Hợp nhất:** Chọn **Fix A** cho `compare_rf100_learner_v375.py` (vì RF100 gate là bài kiểm tra chứng minh công suất cố định đang phát đúng `100 mW`, không thể bỏ qua khi `None` mà không báo `RuntimeError` rõ ràng thay vì `TypeError`), kết hợp lọc `is not None` + `'NA'` ở `compare_neighbor82_power_v377.py` và nhân `* float(world.params.dt_s)` (kèm `active_uav_step_samples` của Fix B) trong `train_one_hop_power_v365.py:311`.

---

### PHẦN B — NHÓM `CODE_BUG` (WAVE 1: SHARED_CORE & TELEMETRY)

#### `Y5-C05` [HIGH | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V387`]
**UQ8.8 `/256.0` thiếu `wp.exp(-eta * age)` trong `mission_v288` & `gcs_information_gain_v387`; `mac_delivery_v383` phóng đại `256×` & nhầm `gen` với giây**
- **So sánh A vs B:** Cả hai đồng thuận hoàn toàn về 3 điểm sửa:
  1. `mac_delivery_v383.py:162, 172`: sửa `wp.max(0.0, rx_now_s - float(gen))` thành `wp.max(0.0, rx_now_s - float(gen) * dims.dt_s)`.
  2. `mac_delivery_v383.py:196-203`: khi `dims.static_raw_count == 0` (hoặc `dims.aoi_ewma != 0`), dịch phải `raw_gain >> 8` (tức chia `256`) để không phóng đại `256×` `gcs_max_gain_v364` / `peer_max_gain_v364`.
  3. `mission_v288.py:65-68` và `gcs_information_gain_v387.py:33-37`: truyền `ep_step` (`now_step`), `eta`, `dt_s` và tính `age = wp.max(0.0, float(now_step - gen_u) * dt_s)`, nhân `factor = (wp.exp(-eta * age) / 256.0)` khi `static_raw_count == 0`.
- **Phương án hợp nhất:** Áp dụng đồng bộ cả 3 tệp (`mac_delivery_v383.py`, `mission_v288.py`, `gcs_information_gain_v387.py`). *(Lưu ý: `dims.static_raw_count == 0` là điều kiện chuẩn xác cho UQ8.8 trên cả `mac_delivery_v383` lẫn 2 kernel reward).*

---

#### `Y5-C06` [HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V387`]
**`one_hop_metrics_v387.py` cộng dồn `cohort_invalid`, khóa vĩnh viễn `completed_pdr_percent`/`mean_e2e_delay_ms`, và `train_one_hop_power_v365.py:462` đọc sau `auto_reset_gpu()`**
- **Đối chiếu mã nguồn V387 (Phân giải xung đột chữ ký A vs B):**
  - Kiểm tra `one_hop_metrics_v387.py:35` cho thấy hàm thực tế trong V387 là `accumulate_neighbor82_completed_v387(network, done_mask, old=None)` (khớp **Fix A**; Fix B đã giả định nhầm chữ ký `(acc, summary)`).
  - Tuy nhiên ở `train_one_hop_power_v365.py:462-463`, **Fix B** đưa ra diff cụ thể chụp `final_gcs_metrics` và `final_prod_metrics` tại `is_last_step = (t == steps - 1)` **trước** `world.auto_reset_gpu()`.
- **Phương án hợp nhất:**
  1. Giữ nguyên chữ ký `accumulate_neighbor82_completed_v387(network, done_mask, old=None)` của **Fix A**: bỏ qua `x['cohort_invalid']` khi tích lũy `generated_to_gcs`, `delivered_to_gcs`, `wire_bits`, `delivered_delay_ms_total`; tách riêng `matured_generated_to_gcs` / `matured_delivered_to_gcs` cho `matured_pdr_percent`; không khóa `None` toàn cục khi có 1 episode invalid.
  2. Thêm hàm helper `capture_final_neighbor82_metrics_v387(network, done_mask)` vào `one_hop_metrics_v387.py` để `train_one_hop_power_v365.py` gọi tại `t == steps - 1` trước `world.auto_reset_gpu()` và gán vào `result['neighbor82_gcs_metrics']` / `result['neighbor82_production_metrics']` ở dòng `462-463` (chỉ thêm 4 dòng vào `train_one_hop_power_v365.py`, giữ `<= 498 LOC`).

---

#### `Y5-C10` [HIGH | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V387`]
**Lỗi chuẩn hóa `mission_v79_reset_obs.py`: `obs[11]` bão hòa ở `16.7%`, `obs[13]` chia cho `7.0` (`max=6/7`)**
- **So sánh A vs B:** Đồng thuận 100%.
- **Phương án hợp nhất:**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py
@@ -214,3 +214,4 @@
                 if int(net.ledger_gen[e, u, org, cid]) > int(net.ack_origin_gen[e, u, N_UAV, base + cid]):
                     dirty_cnt += 1
-        obs[e, u, 11] = wp.min(1.0, float(dirty_cnt) / float(NUM_CELLS))
+        dirty_denom = float(N_UAV * NUM_CELLS) if dims.enable_data_mule != 0 else float(NUM_CELLS)
+        obs[e, u, 11] = wp.min(1.0, float(dirty_cnt) / dirty_denom)
@@ -236,3 +237,3 @@
             if net.route_hop[e, u, peer] >= 0 and net.route_expiry[e, u, peer] > net.now[e]:
                 rcount += 1
-        obs[e, u, 13] = float(rcount) / 7.0
+        obs[e, u, 13] = float(rcount) / float(N_UAV)
```

---

#### `Y5-C08` [MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V387`]
**`one_hop_episode_metrics_v383.py` dùng `gcs_tp`/`gcs_fp_ever` chốt cứng & `effective_runtime_manifest_v378.py` thiếu cờ V386/V387**
- **Đối chiếu mã nguồn V387 (Phân giải xung đột A vs B):**
  - Trong `one_hop_episode_metrics_v383.py:24-34`, `world.buffers` có `reward_components` chứ không có `b['mission_reward']` (như Fix B giả định). Do đó phương án tính `mission_return = float(comp[0]+comp[2]+comp[3]+comp[4]+comp[5])` của **Fix A** chính xác với schema buffer V387.
  - Ở `effective_runtime_manifest_v378.py`, cả A và B đều thêm 4 khóa V386–V387 (`zhang_once_per_cell_v387`, `network_information_gain_reward_v387`, `idle_power_w`, `rx_power_w`, `funded_idle_baseline_v386`) và sửa logic `xue_style_aoi_decay_in_ds` xét đến `zhang_max_fusion_v364`.
- **Phương án hợp nhất:** Dùng `comp[0]+comp[2]+comp[3]+comp[4]+comp[5]` cho `mission_return` + `gcs_tp_active`/`gcs_fp` (fallback `gcs_tp`/`gcs_fp_ever`) của Fix A trong `one_hop_episode_metrics_v383.py`, và cập nhật đủ manifest trong `effective_runtime_manifest_v378.py`.

---

#### `Y5-C12` [MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387`]
**`metrics_v313.py` bỏ qua `control_lost > 0` trên Neighbor82, bỏ qua `v383_control_lost_total`, và rò rỉ 5 khóa `all_at_stop_*` DSDV**
- **So sánh A vs B:**
  - Fix A kiểm tra `total_control_lost = get('v383_control_lost_total') + control_lost` cho **cả** `('dsdv', 'neighbor82')` và đổi tên rạch ròi: `all_at_stop_trigger_*` $\to$ `legacy_storage_all_at_stop_trigger_*`, `all_at_stop_control_*` $\to$ `neighbor82_hello_fifo_*`.
  - Fix B chỉ kiểm tra `dsdv` và gộp hết vào `legacy_storage_all_at_stop_*`.
- **Phân giải & Hợp nhất:** Chọn **Fix A** để không bỏ lọt mất gói điều khiển HELLO trên Neighbor82 qua các lần reset và giữ sạch ngữ nghĩa schema JSON của Neighbor82.

---

#### `Y5-C14` [MEDIUM | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V387`]
**`_extra_swept_penalty_v306` phạt va chạm quét $O(k^2)$ (`extra_pair += 2`) bất đối xứng với va chạm điểm cuối**
- **So sánh A vs B:** Đồng thuận 100%: dùng bitmask 6-bit `swept_mask & (~end_collided_mask)` trong `zhang_no_shield_v284.py:183-210`, đếm số UAV vi phạm duy nhất ($O(N)$, tối đa `6` UAV / `-180.0` mỗi bước).
- **Phương án hợp nhất:** Áp dụng diff bitmask của Fix B cho `zhang_no_shield_v284.py:183-210`.

---

### PHẦN C — NHÓM `LEGACY` (`Y5-C07`, `Y5-C15`, `Y5-C16`)

#### `Y5-C07` [HIGH | `CODE_BUG` | `LEGACY` | `UNFIXED_IN_V387`]
**`train_joint_radio_v345.py` chưa vá theo V386–V387**
- **So sánh A vs B:** Cả hai đồng thuận đồng bộ `train_joint_radio_v345.py:180-215`:
  1. Dùng `gcs_information_gain_v387(world)` + `peer = torch.zeros_like(novel)` (đóng count-farming & 256× UQ8.8).
  2. Dùng `funded_idle_baseline_v386(world, active, idle_power_w)` của **Fix A** (chính xác hơn ước lượng thô của Fix B khi UAV cạn pin giữa bước) truyền vào `radio_idle_baseline_j`.
  3. Dùng `powered_sample_v387(p_hello, p_data, active)` từ `one_hop_metrics_v387.py` để thống kê công suất TX trung bình chỉ trên UAV còn sống.

---

#### `Y5-C16` [MEDIUM | `CODE_BUG` | `LEGACY` | `UNFIXED_IN_V387`]
**Lỗi tương đương CPU/GPU & legacy (`observations.py:129`, `delivery.py:100-105`, `train_one_hop_power_v365.py:395-396`, `zhang_obstacle3_v332.py:37-77, 157`)**
- **So sánh A vs B:** Đồng thuận 100% trên cả 4 điểm:
  1. `observations.py:129`: xóa nhánh đọc oracle `self.battery_j[p_id] > 0.0`, chỉ dựa vào `active_routes` cục bộ.
  2. `delivery.py:100-105`: đồng bộ hợp nhất MAX/EWMA (`max(decayed_old, new_val)`) khi `not aoi_ewma_end_to_end` để khớp 1-1 với `mac_delivery_v383.py`.
  3. `train_one_hop_power_v365.py:395-396`: kẹp giá trị reset `prior_hello` / `prior_data` về `min(POWER_REF, float(max_learned_power_w))`.
  4. `zhang_obstacle3_v332.py:157`: dùng thống nhất `_obstacle3_v385` (padding `(1,1,1)` và vector bề mặt gần nhất `(edx, edy)`) cho cả `DSDV`/`HELLO110` lẫn `Neighbor82`.

---

#### `Y5-C15` [LOW | `CODE_BUG` | `LEGACY` | `UNFIXED_IN_V387`]
**Sai lệch công thức KPI phụ trợ (`dual_fidelity_eval.py`, `source_workload_v330.py`, `v177_model_metrics.py`)**
- **So sánh A vs B:**
  - *Điểm đồng thuận:* `dual_fidelity_eval.py` lấy `horizon_s` động thay vì `120.0`, chuẩn hóa trọng số `p95_aoi` trên tập có `p95_aoi_s is not None` (hoặc tính trên raw samples nếu có), và yêu cầu `total_targets > 0 and targets_delivered >= total_targets and safety_violations == 0`; `source_workload_v330.py:125` trả `None` khi `generated == 0`.
  - *Lưu ý đối chiếu Arbiter cho `v177_model_metrics.py:98`:* Arbiter xác nhận dòng `98` hardcode `v <= 15` cho `local_targets_found` (khớp **Fix A**: tham số hóa `num_targets: int = 15`, chứ không phải `v_max` tốc độ như Fix B suy đoán). Chọn **Fix A**.

---

### PHẦN D — NHÓM `RESEARCH_DESIGN` (CỜ ABLATION OPT-IN CÓ KIỂM SOÁT)

Các mục dưới đây ảnh hưởng trực tiếp đến giả thiết thuật toán/bài báo nên được thiết kế dưới dạng **công tắc cấu hình opt-in** (giữ nguyên hành vi mặc định để không làm gãy parity của các baseline đang chạy):

1. **`Y5-C04` [HIGH | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82`]** — *Cân bằng tỷ lệ `mission_v288` (`+12,150`) vs `gcs_information_gain_v387` (`+800`) và động lực relay (`peer_novel`):*
   - **Hợp nhất A & B:** Bổ sung 2 cờ trực giao vào `MissionV79Params` / `make_one_hop_world_v365`:
     - `v288_gcs_ledger_only: bool = False` (Fix B — khi `True`, `mission_v288` đọc `net.ledger_*[e, gcs_id, u, c]` thay vì self-origin, triệt tiêu hoàn toàn `+12,150` thưởng không qua mạng).
     - `reward_balance_mode_v387: str = "zhang_canonical"` (Fix A — chế độ `"gcs_dominant_v387"` hạ `omega1=2.0, omega2=1.0`, nâng `gcs_info_weight=10.0`) + `peer_information_gain_weight_v387: float = 0.0` (khi `> 0.0`, dùng `peer_min_u_v387` đơn điệu có trần theo từng UAV nhận `rx` để thưởng relay 2-hop mà không mở lại gossip-farming).
2. **`Y5-C09` [MEDIUM | `RESEARCH_DESIGN` + `CODE_BUG` | `ACTIVE_NEIGHBOR82`]** — *`ds_aoi_eta=0.0` ở Neighbor82, `aoi_ewma=True` hardcode và Xue (2026) Eq. (9):*
   - **Phần `CODE_BUG`:** Sửa `mission_v79.py:146` thành `aoi_ewma = not bool(params.static_raw_count)` và bỏ ép `ds_aoi_eta = 0.0` trong `one_hop_world_v365.py`.
   - **Phần `RESEARCH_DESIGN`:** Thêm `xue_shafer_discount_v387: bool = False` (mặc định `False` giữ baseline Zhang-MAX; khi `True`, chiết khấu trực tiếp khối tin Shafer: $m'_T = \psi m_T$, $m'_F = \psi m_F$, $m'_\Theta = 1 - m'_T - m'_F$ với $\psi = e^{-\eta \Delta t}$).
3. **`Y5-C11` [MEDIUM | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82`]** — *Mở rộng quan sát DS cục bộ của Actor (`zhang_local_ds_v280.py`):*
   - Giữ `local_ds_mode: str = "center_cell"` (2D) làm mặc định bảo toàn ABI 88D/89D/90D.
   - Bổ sung chế độ opt-in `"patch3x3_frontier"` (22D: lưới `3×3` quanh UAV `[m_T, m_F]` = 18D + 4D trung bình bất định $m(U)$ theo 4 hướng N/E/S/W trong FoV `100 m`, tính thuần từ sổ cái cục bộ `rx == u` để bảo toàn tuyệt đối POMDP privacy).
4. **`Y5-C13` [MEDIUM | `RESEARCH_DESIGN` | `SHARED_CORE`]** — *Giảm thiểu tương quan cảm biến theo thời gian (`ds_correlation_mitigation.py`, `mission_v79.py:82`, `configuration.py:85`):*
   - Giữ mặc định `sensor_ar1_rho: float = 0.0` và `sensor_revisit_cooldown_steps: int = 0` cho baseline i.i.d.
   - Khi bật opt-in (`sensor_ar1_rho > 0.0` hoặc `sensor_revisit_cooldown_steps > 0`), nối trực tiếp trọng số suy giảm AR(1) $w = \frac{1 - \rho^{\Delta t}}{1 + \rho^{\Delta t}}$ vào `_sense_visible_lane_v249` trên Warp GPU để chặn nổ xác nhận giả ($m(F) = 0.9600$ sau 2 hit liên tiếp).

---

## 3. THỨ TỰ ÁP DỤNG PATCH KHÔNG XUNG ĐỘT (WAVE 0 $\to$ WAVE 1 $\to$ WAVE 2)

| Wave | Bước phụ thuộc | Mã lỗi | Tệp áp dụng (đều `<= 500 LOC/file`) |
| :--- | :--- | :--- | :--- |
| **Wave 0 (P0)** | 1. Metrics helper & chống crash `None` | `Y5-C17, Y5-C06` | `scripts/gpu/one_hop_metrics_v387.py`, `scripts/gpu/compare_rf100_learner_v375.py`, `scripts/gpu/compare_neighbor82_power_v377.py` |
| **Wave 0 (P0)** | 2. Đóng count-farming, oscillation & guard `blocked`/`failed` | `Y5-C01, Y5-C02, Y5-C03` | `scripts/gpu/gcs_information_gain_v387.py`, `scripts/gpu/one_hop_world_v365.py`, `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py` |
| **Wave 0 (P0)** | 3. Nối snapshot & `* dt_s` vào trainer chính | `Y5-C01, Y5-C06, Y5-C17` | `scripts/gpu/train_one_hop_power_v365.py` (chỉ sửa ~6 dòng tại chỗ, giữ `<= 498 LOC`) |
| **Wave 1 (P1)** | 4. Đồng bộ UQ8.8 `/256.0`, `exp(-eta*age)` & `dt_s` | `Y5-C05` | `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py`, `mission_v288.py`, `gcs_information_gain_v387.py` |
| **Wave 1 (P1)** | 5. Chuẩn hóa Actor Obs `obs[11]`, `obs[13]` | `Y5-C10` | `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py` |
| **Wave 1 (P1)** | 6. Telemetry, FIFO check & Va chạm quét $O(N)$ | `Y5-C08, Y5-C12, Y5-C14` | `scripts/gpu/one_hop_episode_metrics_v383.py`, `scripts/gpu/effective_runtime_manifest_v378.py`, `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py`, `zhang_no_shield_v284.py` |
| **Wave 1 (P1)** | 7. Đồng bộ nhánh `LEGACY` & CPU/GPU parity | `Y5-C07, Y5-C15, Y5-C16` | `scripts/gpu/train_joint_radio_v345.py`, `observations.py`, `delivery.py`, `zhang_obstacle3_v332.py`, `dual_fidelity_eval.py`, `source_workload_v330.py`, `v177_model_metrics.py` |
| **Wave 2 (Opt-in)** | 8. Cờ ablation `RESEARCH_DESIGN` | `Y5-C04, Y5-C09, Y5-C11, Y5-C13` | `mission_v79.py`, `mission_v79_parameters.py`, `configuration.py`, `zhang_local_ds_v280.py`, `ds_correlation_mitigation.py` |

---

## 4. DANH SÁCH NON-MOCKED REGRESSION TESTS

Tất cả kiểm thử chạy trực tiếp trên Warp CPU/GPU world và kernel toán học thật tại `tests/regression/test_domain_y5_v387.py` (`<= 300 LOC`, **không dùng `unittest.mock`**):

1. **`test_y5_c01_c02_c03_default_guards_and_anti_farming`**:
   - Khởi tạo `make_one_hop_world_v365(envs=1, neighbor82_v377=False)` (DSDV/HELLO90/110): khẳng định `network_information_gain_reward_v387 is True` và `zhang_once_per_cell_v387 is True`.
   - Đánh dấu `world.buffers['failed'][0] = 1` và bơm bằng chứng vào `ledger_pos`: khẳng định `gcs_information_gain_v387(world)` trả về `0.0` và `gcs_min_u_v387[0, 10]` không bị giảm.
   - Bắn lặp 20 lần cùng ô (kể cả dao động qua ngưỡng $\tau$): khẳng định `r2` chỉ cộng `+10.0` đúng 1 lần và `gcs_information_gain_v387` bị chặn trên $\le \text{num\_cells}$.
2. **`test_y5_c05_uq88_age_and_dt_parity`**:
   - Chạy `mac_delivery_v383` với `dt_s = 0.5, gen = 10, rx_now_s = 6.0, static_raw_count = 0, np_v = 256`: khẳng định `ledger_rx_age_s == pytest.approx(1.0, abs=1e-2)`, `gcs_max_gain_v364 == 1` (không phải `256`), và `mission_v288` / `gcs_information_gain_v387` khớp chính xác `exp(-eta * age) / 256.0`.
3. **`test_y5_c06_c08_c12_c17_metrics_and_none_safety`**:
   - Chạy `train_one_hop_power_v365` với `steps = horizon` (kết thúc đúng bước cuối), `dt_s = 0.5`, và tích lũy 1 episode hợp lệ (`gen=10, dlv=8, delay=15.0`) + 1 episode `cohort_invalid=True`: khẳng định `completed_pdr_percent == pytest.approx(80.0)` (không bị khóa `None`), `neighbor82_production_metrics['completed_episodes_count'] > 0`, `active_uav_seconds` nhân đúng `0.5`, và `compare_neighbor82_power_v377` / `compare_rf100_learner_v375` xử lý đúng `mean_p_hello_w is None` (không sập `TypeError`).
   - Đặt `v383_control_lost_total[0] = 1` trên cả `dsdv` và `neighbor82`: khẳng định `metrics_v313` ném `RuntimeError` và không chứa khóa `all_at_stop_trigger_*`.
4. **`test_y5_c10_c14_obs_and_swept_collision_bounds`**:
   - Bơm `1200` ô bẩn với `enable_data_mule=1` và bật đủ `6` route: khẳng định `obs[0, 0, 11] == pytest.approx(0.5)` và `obs[0, 0, 13] == pytest.approx(1.0)`.
   - Cho 6 UAV cắt đường nhau giữa bước (và 1 cặp va chạm điểm cuối): khẳng định phạt swept đếm theo bitmask duy nhất (`<= 6`, không tăng $O(k^2)$).
5. **`test_y5_c07_c15_c16_legacy_and_pomdp_privacy`**:
   - Chạy `train_joint_radio_v345` với 1 UAV `battery_j = 0`: khẳng định `radio_idle_baseline_j > 0`, `mean_p_hello_w` không bị pha loãng bởi UAV chết, và `prior_hello` sau reset `<= max_learned_power_w` (`0.05 W`).
   - Đặt `battery_j[peer] = 0.0` trên CPU env (`observations.py`): khẳng định `mask[u, 2]` bất biến trước khi HELLO route hết hạn, và `dual_fidelity_eval` trả `success=False` khi `total_targets == 0` hoặc `safety_violations > 0`.
6. **`test_y5_c04_c09_c11_c13_research_ablation_switches`**:
   - Xác minh 4 cờ opt-in (`v288_gcs_ledger_only=True`, `xue_shafer_discount_v387=True`, `local_ds_mode='patch3x3_frontier'`, `sensor_ar1_rho=0.8, cooldown=5`) đều giữ nguyên baseline khi tắt và thỏa bất biến đơn hình / POMDP privacy / chống FP kép khi bật.
