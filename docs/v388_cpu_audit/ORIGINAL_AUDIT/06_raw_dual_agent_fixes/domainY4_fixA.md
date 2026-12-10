# KIẾN TRÚC SỬA LỖI ĐỘC LẬP V387 — DOMAIN Y4 (FIX ARCHITECT A)
**(Mission Dynamics, Obstacles, NFZ/No-Shield, Energy Conservation & Moving PHY)**

- **Nguồn sự thật duy nhất (Arbiter Report):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v387_arbiter_reports/domainY4_arbiter.md`
- **Mã nguồn V387 đối chiếu (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v387/V387_FULL_SOURCE_97_ISSUE_CPU_EVIDENCE_20261210/SOURCE`
- **Phạm vi bao phủ:** **21/21 issue đã xác nhận** (`10 CONSENSUS_ACCEPTED`: `Y4-C01`..`Y4-C10` + `11 ARBITER_CONFIRMED`: `Y4-C11`..`Y4-C21`). Bỏ qua hoàn toàn 3 mục `ARBITER_REJECTED` (`Y4-R01`, `Y4-R02`, `Y4-R03`).
- **Nguyên tắc thiết kế:**
  - Phân tách rạch ròi **`CODE_BUG` (19 lỗi)** $\rightarrow$ sửa tận gốc trực tiếp, bảo toàn năng lượng & hình học 3D, và **`RESEARCH_DESIGN` (2 mục)** $\rightarrow$ đóng gói thành cờ ablation / config opt-in tường minh để giữ công bằng khi đối chiếu Zhang (2024) / Xue (2026).
  - Tuân thủ nghiêm ngặt giới hạn **`<= 500 LOC/file`** trên mọi file đề xuất sửa hoặc tách mới.

---

## TỔNG QUAN PHÂN BỔ WAVE & QUẢN TRỊ `<= 500 LOC/FILE`

| Nhóm / Wave | Mức độ | Số mục | Danh sách ID |
|---|---|---:|---|
| **Phần I — `CODE_BUG`: Wave 1** | `HIGH` | **9** | `Y4-C01`, `Y4-C02`, `Y4-C03`, `Y4-C04`, `Y4-C06`, `Y4-C10`, `Y4-C11`, `Y4-C18`, `Y4-C20` |
| **Phần I — `CODE_BUG`: Wave 2** | `MEDIUM` | **8** | `Y4-C07`, `Y4-C08`, `Y4-C09`, `Y4-C12`, `Y4-C13`, `Y4-C14`, `Y4-C15`, `Y4-C19` |
| **Phần I — `CODE_BUG`: Wave 3** | `LOW` | **2** | `Y4-C16`, `Y4-C17` |
| **Phần II — `RESEARCH_DESIGN`** | `CRITICAL` / `HIGH` | **2** | `Y4-C21` (`CRITICAL`), `Y4-C05` (`HIGH`) |

### Quản trị giới hạn `<= 500 LOC/file`
Trong V387, `train_one_hop_power_v365.py` đang ở `495 LOC`, `mission_v80_shield.py` ở `508 LOC`, và `mission_v79_kernels.py` ở `538 LOC`. Để không vượt 500 LOC:
1. Tạo `research/zhang_xue/src/zhang_xue/gpu/kernels/energy_kahan_v387.py` (~65 LOC): gom `@wp.func` dùng chung `_kahan_debit_battery_v387` (trả về `actual = bat0 - battery_post`, xóa `comp = 0.0` khi pin về `0.0`) và `_zeng_propulsion_power_gpu_v387`. Thay thế các khối Kahan + Zeng lặp lại giúp đưa `mission_v80_shield.py` xuống `~488 LOC` và `mission_v79_kernels.py` xuống `~495 LOC`.
2. Đưa logic tính `active_motion_mask`, kiểm tra `unattributed_radio_j`, và phân tách `avionics_sense_j` vào `scripts/gpu/one_hop_energy_ledger_v386.py` (~88 $\to$ ~112 LOC), giúp `train_one_hop_power_v365.py` giảm nhẹ còn `~490 LOC`.

---

## PHẦN I: CÁC LỖI MÃ NGUỒN (`CODE_BUG` — 19 LỖI)

### WAVE 1 — `HIGH` (9 LỖI)

#### [Y4-C01] `active_uav_seconds` thiếu `* dt_s` và đếm cả UAV đã nghỉ preflight; `powered_sample_v387` dùng trạng thái trước preflight; `energy_flight_j` gộp `15 W` avionics và thiếu `E_sense`
- **Bug_Class:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **V387_Status:** `PARTIAL_FIX_V387` (`X4-C11`)
- **File & Line:** `scripts/gpu/train_one_hop_power_v365.py:268-274, 307-314`, `scripts/gpu/one_hop_energy_ledger_v386.py:48-62`, `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:135-140`
- **Root Cause:** `train_one_hop_power_v365.py:270` truyền `active` (chụp từ `obs[..., 9] > 0.5` *trước* `step_radio_power` và *trước* `preflight`) vào `powered_sample_v387`; dòng `311` cộng `(battery_pre > 0).sum()` mà không nhân `dt_s` và không loại trừ `preflight_retire_v383 != 0`. Đồng thời `one_hop_energy_ledger_v386.py:55-59` gộp chung `15.0 W` avionics (và `E_sense` nếu bật) vào `flight_j = float(prop.sum())`.
- **Root-Cause Fix:**
```diff
--- a/scripts/gpu/one_hop_energy_ledger_v386.py
+++ b/scripts/gpu/one_hop_energy_ledger_v386.py
@@ -55,11 +55,18 @@
     prop=drain-radio-retired
     if bool((prop<-2e-3).any()) or bool(((radio+retired-drain)>2e-3).any()):
         raise RuntimeError(f'V386 unfunded radio/retirement debit: min_flight={prop.min()}')
+    retired_mask=(w['preflight_retire_v383'].numpy()!=0) if 'preflight_retire_v383' in w else np.zeros((post.shape[0],6),dtype=bool)
+    active_motion=(np.asarray(battery_pre,dtype=np.float64)>0.) & (~retired_mask)
+    active_uav_s=float(active_motion.sum())*float(world.params.dt_s)
+    avionics_nom=np.where(active_motion,15.0*float(world.params.dt_s),0.0)
+    avionics_j=float(np.minimum(np.maximum(0.,prop),avionics_nom).sum())
+    propulsion_only_j=float(np.maximum(0.,prop).sum())-avionics_j
     return dict(hello_j=float(hh.sum()),data_j=float(dd.sum()),ack_j=float(aa.sum()),
         listen_j=float(l.sum()),flight_j=float(prop.sum()),
+        propulsion_only_j=propulsion_only_j,avionics_sense_j=avionics_j,
+        active_uav_seconds=active_uav_s,active_motion_mask=active_motion,
         drain_j=float(drain.sum()),retired_j=float(retired.sum()),
         radio_per_uav=radio,ack_us=ack_us,hu=hu,du=du,us=us,
         funded_radio_j=float(radio.sum()),unattributed_radio_j=float(unattributed.sum()))
```
Trong `train_one_hop_power_v365.py`: chuyển lời gọi `powered_sample_v387(h, d, torch.as_tensor(ledger['active_motion_mask']))` xuống *sau* `decompose_step_energy_v386` (dùng mặt nạ sau preflight), dùng `sum_fields['active_uav_seconds'] += ledger['active_uav_seconds']`, và ghi nhận thêm `energy_propulsion_only_j`, `energy_avionics_sense_j` (giữ nguyên `energy_flight_j` cho ABI cũ).
- **Non-mocked Regression Test:** `test_y4_c01_active_uav_seconds_dt_and_preflight_mask`: Tạo `OneHopWorldV365` với UAV 0 có `battery = 100 J < reserve_j` (bị preflight retire), `dt_s = 1.0`: xác nhận `ledger['active_uav_seconds'] == 5.0` (chỉ 5 UAV bay thực tế), `powered_sample_v387` loại trừ UAV 0, và `propulsion_only_j + avionics_sense_j == flight_j`.

#### [Y4-C02] Cộng dồn `total_us` (Mode-2 ACK sidecar chồng lấp) mâu thuẫn hợp khoảng RX trong `radio_energy_v383.py` & `funded_idle_baseline_v386`, và vượt trần `steady_full_step_reserve_j`
- **Bug_Class:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **V387_Status:** `PARTIAL_FIX_V387` (`X4-C02`)
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:3-4, 25-45`, `source_overlap_v383.py:94-102`, `scripts/gpu/one_hop_energy_ledger_v386.py:72-80`, `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:45-53`
- **Root Cause:** Mode-2 cộng dồn `tx_airtime` (`total_us`) qua khung chính + các ACK sidecar chồng lấp (có thể `> dt_s`), nhưng cả `radio_energy_v383.py:40` và `one_hop_energy_ledger_v386.py:73` lại trừ `total_us` khỏi `dt_s` thay vì trừ hợp thời gian phát thực `tx_union_airtime_us`. Đồng thời `steady_full_step_reserve_j` thiếu cận trên cho ACK sidecar chồng lấp và `radio_rx_power_w`.
- **Root-Cause Fix:**
  1. Thêm `tx_union_airtime_us` vào `NetworkBuffersV67` (`state_v67.py`), tích lũy trong `source_overlap_v383.py` mỗi khi `rx_txing` là `True`.
  2. Trong `radio_energy_v383.py:40` và `one_hop_energy_ledger_v386.py:72-73`: khi `dims.route_mode == 2`, đọc `tx_union_airtime_us` để tính `listen_s = dt_s - union_us * 1e-6` và `non_tx_s`.
  3. Cập nhật `steady_full_step_reserve_j` (`rotary_energy.py:45-53`) cộng thêm `max(rf_pa_dc_power_w(tx_power_w), radio_rx_power_w)` + `max_concurrent_ack_streams * rf_pa_dc_power_w(ack_power_w)` (và truyền từ `mission_v80.py:163-166`).
- **Non-mocked Regression Test:** `test_y4_c02_mode2_union_tx_and_reserve_bound`: Đặt khung chính `850_000 us` + ACK sidecar chồng lấp `250_000 us` (`tx_airtime=1_100_000`, `tx_union_airtime_us=850_000`) và `rx_decoded_airtime_us=100_000`: xác nhận `listen_s == 0.15 s` và `funded_idle_baseline_v386` miễn trừ đúng `idle_w * 0.15 * funded_fraction`, đồng thời `steady_full_step_reserve_j >= max_step_j`.

#### [Y4-C03] UAV đã cạn pin (`battery <= 0`) biến mất khỏi kiểm tra va chạm No-Shield, `_zhang_penalty_v284` thiếu kiểm tra `failed[e]`, và bước bay cuối miễn phí khi tắt preflight
- **Bug_Class:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **V387_Status:** `UNFIXED_IN_V387` (`X4-C03`)
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:21-50, 66, 99, 141, 184`, `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:323-330, 381-396`
- **Root Cause:** `_zhang_penalty_v284` và `_extra_swept_penalty_v306` bỏ qua `battery[e, j] <= 0.0` ở vòng trong `j` (coi xác UAV hết pin như biến mất), thiếu `or failed[e] != 0` ở đầu kernel, và `_move_nominal_force_v284` di chuyển hết `dt_s` ngay cả khi pin chỉ còn `0.001 J` (`preflight=False`).
- **Root-Cause Fix:**
  - Trong `_move_nominal_force_v284`: tính `step_j` trước, dùng `dt_eff = dt_s * wp.clamp(avail_j / wp.max(1e-6, step_j), 0.0, 1.0)` khi `avail_j < step_j` để UAV dừng đúng lúc cạn pin.
  - Trong `_zhang_penalty_v284` & `_extra_swept_penalty_v306`: thêm `or failed[e] != wp.uint8(0): return` (truyền `w["failed"]` từ `mission_v80.py`) và **giữ UAV `j` đã cạn pin trong kiểm tra va chạm** của UAV `i` còn sống (chỉ bỏ qua `battery[e, i] <= 0.0` ở vòng ngoài).
- **Non-mocked Regression Test:** `test_y4_c03_dead_uav_obstacle_failed_guard_and_partial_step`: UAV 1 hết pin tại `(200, 200)`, UAV 0 bay qua `(200, 200)` nhận `violation_counts[0, 1] == 1`; `failed[0] == 1` không nhận thêm phạt; `battery=1.0 J` (`preflight=False`, `v=40 m/s`) chỉ đi được `< 0.1 m`.

#### [Y4-C04] `_extra_swept_penalty_v306` cộng đôi `extra_pair += 2` (tăng bậc hai $k(k-1)$) và mặc định `swept_penalty_optin=False` cho phép xuyên hầm va chạm
- **Bug_Class:** `CODE_BUG` | **Reachability:** `SHARED_CORE` | **V387_Status:** `UNFIXED_IN_V387` (`X4-C04`)
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:130-211`, `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:23, 395-402`
- **Root Cause:** `_extra_swept_penalty_v306:201` cộng `extra_pair += 2` theo cặp thay vì đếm nhị phân mỗi UAV qua bitmask 6-bit (Zhang Eq. 31) và không trừ các UAV đã bị phạt đầu mút ở `_zhang_penalty_v284`; `mission_v80.py:23` đặt `swept_penalty_optin = False`.
- **Root-Cause Fix:** Bật mặc định `swept_penalty_optin: bool = True` trong `GPUWorldV80Params`; trong `_extra_swept_penalty_v306`, xây dựng `end_coll_mask` (6-bit) từ khoảng cách cuối bước, tích lũy `swept_coll_mask` (6-bit) cho các cặp giao cắt chưa nằm trong `end_coll_mask`, và cộng `extra_pair = popcount(swept_coll_mask)` (tối đa $\le 6$, tuyến tính $O(k)$).
- **Non-mocked Regression Test:** `test_y4_c04_swept_3uav_crossing_linear_cap`: 3 UAV cắt tâm nhau tại $t=0.5\text{ s}$ và tách nhau ở $t=1.0\text{ s}$: xác nhận `violation_counts[0, 1] == 3` (`-90.0`), không phải `6` (`-180.0`).

#### [Y4-C06] `_obstacle3_v385` bị khóa sau cờ `neighbor82_v377=True` (bỏ rơi DSDV V365 trên `_obstacle3_v332`), trộn khoảng cách mép với vector tâm, thiếu bán kích thước `(hx, hy)`, và hardcode `map_size=1000.0`
- **Bug_Class:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **V387_Status:** `UNFIXED_IN_V387` (`X4-C06`)
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:82-163`
- **Root Cause:** `obstacle3_from_world_v332:157` chỉ chọn `_obstacle3_v385` khi `neighbor82_v377=True`, để DSDV V365 chạy `_obstacle3_v332` cũ (zero-padding + lọc tâm). Bản thân `_obstacle3_v385` trộn `edge2` với vector tâm `(x-cx, y-cy)` thiếu `(hx, hy)`, dùng sentinel `(1, 1, 1)` gián đoạn, gắn cứng `map_size = 1000.0`, và bỏ qua cao độ `z`.
- **Root-Cause Fix:** Trong `_obstacle3_v385`: tính signed boundary distance `sdist` (âm bên trong tòa nhà theo cạnh gần nhất) + vector tới điểm biên gần nhất `(vx, vy)` (trả hướng thoát ngắn nhất bên trong), sentinel liên tục `(radius/map_size, 0.0, 0.0)`, bỏ qua khi `roof_height_m > 0.0 and z >= roof_height_m`, truyền `area_size_m` thay `1000.0`, và áp dụng `_obstacle3_v385` cho cả DSDV V365 và Neighbor82.
- **Non-mocked Regression Test:** `test_y4_c06_obstacle3_signed_boundary_3d_and_dsdv`: Hai tòa nhà cùng tâm `(hx=40, hy=20)` vs `(hx=40, hy=70)` tại `z=50 m` cho quan sát khác nhau (`sdist < 0` bên trong); ở `z=100 m > 75 m` không báo vật cản; `neighbor82_v377=False` chạy cùng logic.

#### [Y4-C10] `train_joint_radio_v345.py` bỏ qua hoàn toàn `one_hop_energy_ledger_v386.py`, trộn TX chưa kẹp với `radio_listen_energy_j` đã kẹp, thiếu `radio_idle_baseline_j`, và chia sai mẫu số công suất
- **Bug_Class:** `CODE_BUG` | **Reachability:** `LEGACY` | **V387_Status:** `UNFIXED_IN_V387` (`X4-C13`)
- **File & Line:** `scripts/gpu/train_joint_radio_v345.py:58-69, 183-190, 212-215, 261-275`
- **Root Cause:** `train_joint_radio_v345.py` không dùng `decompose_step_energy_v386` / `funded_idle_baseline_v386`, hardcode `1.0 W` TX trong `_frame_radio_energy_j_per_world`, bỏ qua ACK extra, không trừ `idle_baseline`, và chia `mean_hello_power_w` / `mean_data_power_w` cho `envs * 6 * steps` thay vì `active_uav_seconds` thực tế.
- **Root-Cause Fix:** Thay `_frame_radio_energy_j_per_world` bằng `decompose_step_energy_v386(world, battery_pre, ack_power_w)`, truyền `radio_idle_baseline_j=funded_idle_baseline_v386(world, active, radio_idle_power_w)` vào `_reward_from_novel_gcs_evidence_v362`, chia trung bình công suất theo `active_samples` sau preflight, và cập nhật `caveat` dòng `273` phản ánh đúng Mode-2 CCA-busy union.
- **Non-mocked Regression Test:** `test_y4_c10_joint_radio_v345_uses_ledger_and_idle_baseline`: Chạy `run_joint_radio_cpu_v345` với `radio_idle_power_w=0.2, radio_rx_power_w=0.5`: xác nhận tổng `radio_energy == step_radio_energy_j.sum()`, idle không bị phạt trong reward, và mẫu số công suất khớp số UAV active.

#### [Y4-C11] `flight_j = float(prop.sum())` có dấu che giấu ngưỡng âm per-UAV; `radio_energy_v383.py` dùng `actual` trước Kahan `comp`; và `unattributed_radio_j` bị bỏ qua ở mọi caller
- **Bug_Class:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **V387_Status:** `PARTIAL_FIX_V387` (`X4-C10`)
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:49-61`, `scripts/gpu/one_hop_energy_ledger_v386.py:48-62`, `scripts/gpu/train_one_hop_power_v365.py:296`, `scripts/gpu/moving_network_endurance_v372.py:78-90`
- **Root Cause:** `radio_energy_v383.py:49` gán `actual` *trước* phép trừ Kahan có `comp[e, u]`, làm `drain` lệch `actual` tới `±0.0078 J` tại `220 kJ` FP32; `one_hop_energy_ledger_v386.py:59` chỉ trả về `prop.sum()` để `train_one_hop_power_v365.py:296` kiểm tra tổng có dấu (che giấu UAV âm cục bộ); `unattributed_radio_j` chưa được assert ở caller.
- **Root-Cause Fix:**
  1. Trong `radio_energy_v383.py`: chạy `_kahan_debit_battery_v387` **trước** rồi gán `actual[e, u] = wp.max(0.0, bat_before - battery[e, u])` (khớp bit-level với `drain`), rồi mới tính `funded_fraction`.
  2. Trong `one_hop_energy_ledger_v386.py`: kiểm tra chặt `prop.min() < -1e-5` (sau khi Kahan `actual` đã khớp `drain`), trả thêm `min_propulsion_per_uav_j=float(prop.min())`.
  3. Trong `train_one_hop_power_v365.py` và `moving_network_endurance_v372.py`: kiểm tra `ledger['min_propulsion_per_uav_j'] >= -1e-4` và `ledger['unattributed_radio_j'] <= 1e-4`.
- **Non-mocked Regression Test:** `test_y4_c11_kahan_actual_matches_drain_and_per_uav_prop_nonneg`: Đặt `battery = 220_000.0 J, comp = -0.0078 J`, chạy `debit_actual_radio_v383` không chạy đẩy: xác nhận `actual == battery_pre - battery_post` (`< 1e-6`) và `min_propulsion_per_uav_j >= 0.0`.

#### [Y4-C18] Thiếu xóa `battery_comp[e, u] = 0.0` khi kẹp `battery` về `0.0` trong cả 3 kernel đẩy và `radio_listen_v345.py`
- **Bug_Class:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **V387_Status:** `UNFIXED_IN_V387` (`X4-C18`)
- **File & Line:** `zhang_no_shield_v284.py:45-50`, `mission_v80_shield.py:470-475`, `mission_v79_kernels.py:229-234`, `radio_listen_v345.py:29-34`
- **Root Cause:** Bỏ sót `battery_comp[e, u] = 0.0` khi `battery[e, u]` bị kẹp về `0.0`.
- **Root-Cause Fix:** Thay toàn bộ 4 khối Kahan trên bằng lời gọi `@wp.func _kahan_debit_battery_v387` từ `energy_kahan_v387.py` (tự động đặt `battery = 0.0; comp = 0.0; radio_alive = 0` khi cạn pin).
- **Non-mocked Regression Test:** `test_y4_c18_kahan_comp_reset_on_depletion`: Chạy bước cạn pin (`b0=199.44199, step_j=788.49054`) trên cả 4 kernel: xác nhận `battery == 0.0` và `battery_comp == 0.0`.

#### [Y4-C20] Khai thác lặp "discovery farming" vẫn mở trên DSDV V365 & `train_joint_radio_v345.py`, cùng các lỗi legacy `_move_v79`, `_v232_unit_counter` và AoI decay trong `mission_v288.py`
- **Bug_Class:** `CODE_BUG` | **Reachability:** `SHARED_CORE` | **V387_Status:** `PARTIAL_FIX_V387` (`X4-C07 / X4-C20`)
- **File & Line:** `scripts/gpu/one_hop_world_v365.py:212`, `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:56, 66-68, 79-88`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:228`, `research/zhang_xue/src/zhang_xue/gpu/kernels/random_scene_v230.py:17`
- **Root Cause:** (1) `one_hop_world_v365.py:212` để mặc định `zhang_once_per_cell_v387 = False`, khiến DSDV V365 và `train_joint_radio_v345.py` vẫn bị discovery farming; (2) `mission_v288.py:66-68` không nhân `exp(-eta * age)` khi `static_raw_count == 0` và `ds_aoi_eta > 0`; (3) `mission_v79_kernels.py:228` thiếu `* dt_s`; (4) `random_scene_v230.py:17` bị XOR aliasing 32-bit.
- **Root-Cause Fix:** Đặt mặc định `zhang_once_per_cell_v387 = True` trong `one_hop_world_v365.py:212` (giữ cờ `False` nếu chỉ định ablation lặp); thêm `ep_step` và `eta` vào `_compute_zhang_reward_v288` để nhân `wp.exp(-eta * float(wp.max(0, int(ep_step[e]) - gen)))` khi `static_raw_count == 0`; nhân `* dt_s` tại `mission_v79_kernels.py:228`; và chuyển `_v232_unit_counter` sang gọi `_v240_unit_counter`.
- **Non-mocked Regression Test:** `test_y4_c20_dsdv_no_discovery_farming_aoi_decay_dt_and_splitmix`: (1) `make_one_hop_world_v365(neighbor82_v377=False)` không cho `crossings > 1` khi `ds[0]` dao động qua `threshold`; (2) `mission_v288` suy giảm đúng `exp(-eta * age)`; (3) `_move_v79` ở `dt_s=0.5` trừ đúng nửa năng lượng `dt_s=1.0`; (4) `_v232_unit_counter(seed=0, e=1) != _v232_unit_counter(seed=1, e=0)`.

---

### WAVE 2 — `MEDIUM` (8 LỖI)

#### [Y4-C07] Moving PHY V330 dừng ở `0.99`, ghi đè snapshot PHY/HELLO sau tràn giữa tick, bỏ qua `_update_phy` và áp dụng gain tại thời điểm giải mã
- **Bug_Class:** `CODE_BUG` | **Reachability:** `SHARED_CORE` | **V387_Status:** `UNFIXED_IN_V387` (`X4-C08`)
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:183-213, 347-348`, `source_overlap_v383.py:146-148`
- **Root Cause:** Vòng lặp `range(100)` dừng tại `0.99`, không kiểm tra `reject_mac_overflow_v248` trong mỗi slice nên slice sau vẫn ghi đè `s.gain` / `hello_offer_pose`, và bỏ qua cập nhật cuối bước tại `fraction = 1.0`.
- **Root-Cause Fix:** Gọi `reject_mac_overflow_v248` sau mỗi slice `n.step(...)` trong `_network_moving_phy_v330`, và chạy 1 pha đồng bộ tại `fraction = 1.0` sau vòng lặp cho các world chưa bị chặn.
- **Non-mocked Regression Test:** `test_y4_c07_v330_fraction_1_and_overflow_freeze`: Chạy V330 `v=40 m/s` kiểm tra `rf_positions == positions` (`< 1e-5`); ép `max_events=5` kiểm tra snapshot đóng băng sau lát overflow.

#### [Y4-C08] `roof_diffraction_v250.py` trả về `0.00 dB` cho liên kết nội khối và lệch góc 2D/3D (`+4.53 dB` ở `45°`, `+9.05 dB` ở `60°`)
- **Bug_Class:** `CODE_BUG` | **Reachability:** `SHARED_CORE` | **V387_Status:** `UNFIXED_IN_V387` (`X4-C09`)
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py:30, 44-49, 54-63, 90`
- **Root Cause:** Bỏ qua trường hợp `t0 <= 0 and t1 >= 1` (trả `0.0 dB` khi cả hai đầu ở trong tòa nhà) và dùng `d2d = hypot(dx, dy)` thay cho `d3d = sqrt(dx^2 + dy^2 + dz^2)` cùng `h_perp = (roof - z - t*dz) * (d2d / d3d)`.
- **Root-Cause Fix:** Trả `INDOOR_BLOCKAGE_DB = 60.0` khi `t0 <= 0.0 and t1 >= 1.0` và `min(z, z + dz) < roof`; dùng `d3d` và nhân `cos_theta = d2d / d3d` vào `h_perp` trên cả Python và Warp.
- **Non-mocked Regression Test:** `test_y4_c08_roof_diffraction_indoor_and_3d_slant`: Liên kết nội thất dưới mái trả `60.0 dB`; góc ngẩng $45^\circ$ khớp ITU-R P.526-16 3D và CPU/GPU parity `< 1e-4 dB`.

#### [Y4-C09] `update_gcs_info_v387` không kiểm tra `failed[e]` hoặc `post_step_blocked[e]`, vẫn cập nhật `gcs_min_u_v387` và cộng `gcs_info_gain_v387` trên world đã failed
- **Bug_Class:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **V387_Status:** `NEW_IN_V387` (`NEW`)
- **File & Line:** `scripts/gpu/gcs_information_gain_v387.py:26-62`, `scripts/gpu/train_one_hop_power_v365.py:345-355`
- **Root Cause:** Kernel `update_gcs_info_v387` không nhận `failed` và `post_step_blocked`, nên world đã fail/blocked vẫn đột biến `gcs_min_u_v387` và cộng `gcs_info_delta_v387` vào reward/metrics.
- **Root-Cause Fix:**
```diff
--- a/scripts/gpu/gcs_information_gain_v387.py
+++ b/scripts/gpu/gcs_information_gain_v387.py
@@ -26,10 +26,15 @@
 def update_gcs_info_v387(s:NetworkBuffersV67,d:SimDimsV67,
          minimum:wp.array2d(dtype=wp.float32),
          delta:wp.array2d(dtype=wp.float32),
+         failed:wp.array(dtype=wp.uint8),
+         blocked:wp.array(dtype=wp.uint8),
          logmf:float,logme:float,raw_count:int,zhang_max:int):
     e,c=wp.tid()
+    delta[e,c]=0.0
+    if failed[e]!=wp.uint8(0) or blocked[e]!=wp.uint8(0):
+        return
```
Và truyền `b['failed'], b['post_step_blocked']` trong `gcs_information_gain_v387(world)`.
- **Non-mocked Regression Test:** `test_y4_c09_gcs_info_gain_skips_failed_and_blocked_worlds`: Đặt `failed[0] = 1`, bơm dữ liệu mới vào `ledger_pos[0, 6, 0, 0]`, gọi `gcs_information_gain_v387(world)`: xác nhận trả về `0.0` và `gcs_min_u_v387[0, 0]` vẫn bằng `1.0`.

#### [Y4-C12] Các kernel Warp vẫn hardcode độ dốc PA `5.0e-6` (`1/0.20`) dù `mission_v79` truyền `pa_slope` cho ledger, và `debit_actual_radio_v383` trộn `pa_dc_w` với `tx_power_current`
- **Bug_Class:** `CODE_BUG` | **Reachability:** `SHARED_CORE` | **V387_Status:** `PARTIAL_FIX_V387` (`X4-C13`)
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:139`, `radio_energy_v383.py:32, 37`, `event_finish_v383.py:89, 93`, `events_v67.py:156, 160, 428, 432`, `ack_power_v373.py:34`
- **Root Cause:** `pa_slope` (`1 / eta_pa`) chỉ lưu ở Python (`mission_v79.py:139`) mà không lưu vào `SimDimsV67` nên các kernel Warp gắn cứng `5.0e-6`, và `radio_energy_v383.py:32` dùng `pa_dc_w` cache tĩnh thay vì `pa_static_w + pa_slope * net.tx_power_current[e]`.
- **Root-Cause Fix:** Thêm `pa_static_w: float = 0.5` và `pa_slope_dc_per_w: float = 5.0` vào `SimDimsV67` (tính từ `mission_v79.py`), thay mọi hằng `5.0e-6` trong `event_finish_v383.py`, `events_v67.py`, `ack_power_v373.py`, `radio_energy_v383.py` bằng `dims.pa_slope_dc_per_w * 1.0e-6`, và dùng `live_pa_dc_w = dims.pa_static_w + dims.pa_slope_dc_per_w * wp.max(0.0, net.tx_power_current[e])` tại `radio_energy_v383.py:32`.
- **Non-mocked Regression Test:** `test_y4_c12_pa_slope_consistency_and_live_tx_power`: Đặt `pa_slope = 4.0` ($\eta = 0.25$) và `tx_power_current[0] = 0.5, ack_power=0.1`: xác nhận `debit_actual_radio_v383` và `decompose_step_energy_v386` khớp `0.0 J` sai số và không âm năng lượng.

#### [Y4-C13] `_zhang_penalty_v284` và `_extra_swept_penalty_v306` hardcode biên AoI `[0, 1000]` và coi tòa nhà là lăng trụ 2D cao vô hạn
- **Bug_Class:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **V387_Status:** `UNFIXED_IN_V387` (`X4-C14`)
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:66-195`, `mission_v80.py:383-396`
- **Root Cause:** Gắn cứng `1000.0` và bỏ qua `pos[e, i, 2] >= roof_height_m`.
- **Root-Cause Fix:** Truyền `map_size = float(p.area_size_m)` và `roof_height_m = float(p.rect_building_height_m)` (hoặc `0.0` nếu cột NFZ vô hạn); bỏ qua tòa nhà khi `roof_height_m > 0.0 and z >= roof_height_m`.
- **Non-mocked Regression Test:** `test_y4_c13_3d_roof_clearance_and_map_size`: UAV bay qua tâm tòa nhà `75 m` ở `z=100 m` nhận `0` phạt; ở `z=50 m` nhận `-30.0`.

#### [Y4-C14] `_source_overlap_energy_v384` dùng `wp.max(p_ch1, p_ch6, p_ch11)` trên đa kênh làm triệt tiêu công suất các kênh còn lại
- **Bug_Class:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **V387_Status:** `UNFIXED_IN_V387` (`X4-C12`)
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:96-102`
- **Root Cause:** Máy thu phát đơn chỉ điều hưởng 1 kênh `rx_ch = int(s.dsdv_purge_due[e, rx + 2 * n])`; dùng `wp.max` trên cả 3 kênh khiến lưu lượng trên 2 kênh không điều hưởng kích hoạt giả `rx_decoded_airtime_us` (tới $3\times$).
- **Root-Cause Fix:** Khi `dims.source_multichannel != 0`, chỉ lấy công suất trên kênh đang nghe `rx_ch`: `busy_rf_w = p_ch1 if rx_ch == SOURCE_CH_0 else (p_ch6 if rx_ch == SOURCE_CH_1 else p_ch11)`.
- **Non-mocked Regression Test:** `test_y4_c14_multichannel_rx_busy_single_tuned_channel`: Nút `rx=0` trên kênh 1, chỉ phát trên kênh 6 và 11 $\rightarrow$ `rx_decoded_airtime_us[0, 0] == 0`.

#### [Y4-C15] Shield V80/V96 hardcode biên `[10, 990]`, `dt=1.0`, và nhánh return sớm khi `phys_fail != 0` không hoàn lại radio debit
- **Bug_Class:** `CODE_BUG` | **Reachability:** `LEGACY` | **V387_Status:** `UNFIXED_IN_V387` (`X4-C15`)
- **File & Line:** `mission_v80_shield.py:440-443`, `mission_v96_backup.py:103, 169-170`, `mission_v79_kernels.py:62-126`, `mission_v80.py:302-340`
- **Root Cause:** `debit_actual_radio_v383` trừ pin trước `_move_v80_open`, khi `phys_fail != 0` kernel thoát sớm không rollback pin/radio debit và không đặt `vel = 0`; các hàm cũ gắn cứng `[10, 990]` và `dt = 1.0`.
- **Root-Cause Fix:** Trong `_move_v80_open`, khi `phys_fail != 0` đặt `vel = 0` và hoàn tác `battery, battery_comp, step_radio_energy_j` về snapshot trước radio; tham số hóa `dt_s, map_size, margin` ở `_safe_xy_v79`, `_pair_safe_v79`, và `mission_v96_backup.py`.
- **Non-mocked Regression Test:** `test_y4_c15_shield_phys_fail_atomicity`: Ép `phys_fail = 1` sau TX radio: xác nhận `battery == battery_pre_step`, `step_radio_energy_j == 0.0`, `velocities == 0.0`.

#### [Y4-C19] 4 bộ đệm V383/V384 không được reset trong `_reset_with_device_mask` (`mission_v79.py` & `one_hop_world_v365.py`)
- **Bug_Class:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **V387_Status:** `UNFIXED_IN_V387` (`X4-C19`)
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:156-160`, `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:243-256`, `scripts/gpu/one_hop_world_v365.py:150-155`
- **Root Cause:** `mission_v80.py:156-160` tạo `battery_pre_motion_v384`, `step_radio_energy_j`, `preflight_retire_v383`, `step_retired_writeoff_j`, nhưng `_reset_with_device_mask` bỏ sót xóa 4 buffer này theo `done_wp`.
- **Root-Cause Fix:** Thêm `clear_v383_energy_buffers_v387` trong `diagnostic_reset_v383.py` và gọi từ `_reset_with_device_mask` trong `mission_v80.py`.
- **Non-mocked Regression Test:** `test_y4_c19_selective_reset_zeros_v383_buffers`: Ghi giá trị khác 0 vào cả 4 buffer trên world 0 và 1, reset world 0 $\rightarrow$ world 0 về `0`, world 1 giữ nguyên.

---

### WAVE 3 — `LOW` / LEGACY (2 LỖI)

#### [Y4-C16] Các kernel radio và nghỉ hưu legacy (`radio_listen_v345.py`, `mission_energy_v252.py`, `hello_power_v337.py`, `data_power_v343.py`, `ack_power_v373.py`) vẫn tồn tại với công thức khấu trừ không đồng nhất
- **Bug_Class:** `CODE_BUG` | **Reachability:** `LEGACY` | **V387_Status:** `UNFIXED_IN_V387` (`X4-C16`)
- **File & Line:** `radio_listen_v345.py:27-34`, `mission_energy_v252.py:25-33`, `hello_power_v337.py:29-33`, `data_power_v343.py:23-27`, `ack_power_v373.py:34-38`
- **Root-Cause Fix:** Đồng bộ `radio_listen_v345.py` dùng `_kahan_debit_battery_v387` và ghi `radio_listen_energy_j = listen_j * (actual / joules)`; thêm guard pin chết + chặn vượt `e_max_j` ở 3 kernel `hello/data/ack_power`; đồng bộ `radio_alive = 0` và `writeoff` tùy chọn ở `mission_energy_v252.py`.
- **Non-mocked Regression Test:** `test_y4_c16_legacy_radio_listen_pro_rata`: `battery=0.05 J, listen_j=0.20 J` qua `apply_radio_listen_energy_v345` $\rightarrow$ `radio_listen_energy_j == 0.05`.

#### [Y4-C17] `third_party/UavNetSim/energy/energy_model.py` dùng hệ số không khớp và trừ pin tuyến tính tách rời khỏi Warp
- **Bug_Class:** `CODE_BUG` | **Reachability:** `LEGACY` | **V387_Status:** `UNFIXED_IN_V387` (`X4-C17`)
- **File & Line:** `third_party/UavNetSim/energy/energy_model.py:1-100`
- **Root-Cause Fix:** Sửa `energy_monitor()` trừ `self.power_consumption(speed) * 0.1` từ `residual_energy`, tách `power_breakdown(speed)` cho `test()` (hết crash `TypeError`), dùng nghịch đảo ổn định `1.0 / (math.hypot(1.0, x) + x)` cho `induced`, và đồng bộ hằng số Zeng (2019) khớp `ZengBatteryConfig`.
- **Non-mocked Regression Test:** `test_y4_c17_uavnetsim_energy_model_simpy_parity`: Chạy SimPy `1.0 s` ở `10 m/s`: `residual_energy` giảm đúng `zeng_propulsion_power_w(10.0) * 1.0`.

---

## PHẦN II: THIẾT KẾ NGHIÊN CỨU & CỜ ABLATION (`RESEARCH_DESIGN` — 2 MỤC)

### [Y4-C21] Kiến trúc Global Oracle Team-Belief chia sẻ tức thời bản đồ niềm tin không qua mạng 802.11
- **Bug_Class:** `RESEARCH_DESIGN` | **Mức độ:** `CRITICAL` | **Reachability:** `ACTIVE_NEIGHBOR82` | **V387_Status:** `UNFIXED_IN_V387` (`X4-C21`)
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:64-75`
- **Phân tích:** `mission_v288.py` đọc `net.ledger_*[e, u, u, c]` phản ánh trung thực giả định chia sẻ toàn cục lý tưởng của Zhang (2024) Eq. (16)–(17), (27)–(28), đóng vai trò **Oracle Upper Bound**. Khi dùng trong bài toán mạng truyền thông thực tế (như V365/Neighbor82), cần công tắc tường minh thay vì trộn ngầm.
- **Thiết kế cờ Ablation:**
  - Thêm `v288_belief_source: str = "gcs_delivered"` vào `GPUWorldV80Params` (chấp nhận `"gcs_delivered"` hoặc `"oracle_team"`).
  - Trong `make_one_hop_world_v365` / `make_radio_energy_world_v345` (khi mạng CSMA/CA quyết định phân phối thông tin): mặc định `"gcs_delivered"` (`holder = 6`, đọc `net.ledger_*[e, 6, u, c]`).
  - Trong các thí nghiệm tái lập Zhang (2024) thuần túy: truyền tường minh `v288_belief_source="oracle_team"` (`holder = u`) và gắn nhãn metadata `"belief_reward_mode": "oracle_team_upper_bound"`.
- **Non-mocked Regression Test:** `test_y4_c21_belief_source_ablation_switch`: Đội UAV im lặng (`discrete = 0`) $\rightarrow$ `v288_belief_source="gcs_delivered"` cho `v288_cognitive_bonus == 0.0` và `v288_discovery_bonus == 0.0`; `"oracle_team"` cho thưởng dương tương ứng cận trên Zhang-2024.

### [Y4-C05] Mô hình công suất đẩy cánh quay bỏ qua thành phần gia tốc / độ nghiêng lực đẩy (Zeng 2019 Eq. 12) trong tất cả kernel Warp & `steady_full_step_reserve_j`
- **Bug_Class:** `RESEARCH_DESIGN` | **Mức độ:** `HIGH` | **Reachability:** `ACTIVE_NEIGHBOR82` | **V387_Status:** `UNFIXED_IN_V387` (`X4-C05`)
- **File & Line:** `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:28-55`, `mission_v79.py:125-150`, `mission_v80.py:280-335`
- **Phân tích:** Công thức bay ngang ổn định Zeng (2019) Eq. (12) (`enable_accel_energy=False`) là chuẩn so sánh công bằng với Zhang (2024); khi muốn mô phỏng động học gia tốc mạnh (`40 m/s, a_max = 8 m/s²`), cần bật công thức đầy đủ Zeng (2019) Appendix A Eq. (69) đồng bộ cả GPU lẫn preflight reserve.
- **Thiết kế cờ Ablation:**
  - Giữ `enable_accel_energy: bool = False` làm mặc định cho baseline Zhang-2024, nhưng nối thông suốt `int(p.enable_accel_energy)` vào `_zeng_propulsion_power_gpu_v387(vx0, vy0, vx1, vy1, dt_s, enable_accel)` trong `energy_kahan_v387.py` cho cả 3 kernel đẩy GPU.
  - Cập nhật `steady_full_step_reserve_j(..., a_max_mps2=..., enable_accel_energy=...)` cộng thêm $P_i \kappa_{\max}^{3/2}$ và $\Delta KE_{\max}/(\eta_{\text{prop}}\Delta t)$ khi `enable_accel_energy=True`.
- **Non-mocked Regression Test:** `test_y4_c05_accel_energy_optin_gpu_cpu_parity`: Tăng tốc `(32, 0) -> (40, 0) m/s` (`dt=1.0 s`): `enable_accel_energy=False` trừ `721.94 J`; `enable_accel_energy=True` trừ `1387.02 J` (khớp `zeng_propulsion_power_with_accel_w + 15.0` trong `< 0.1 J`) và `full_step_reserve_j >= step_j`.
