# BÁO CÁO TRỌNG TÀI ĐỘC LẬP V387 — DOMAIN Y4
**(Mission Dynamics, Obstacles, NFZ & Energy Conservation)**

- **Mã nguồn kiểm chứng V387 (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v387/V387_FULL_SOURCE_97_ISSUE_CPU_EVIDENCE_20261210/SOURCE`
- **Báo cáo đầu vào:** `domainY4_agentA.md` (18 mục: `Y4-A-01`..`Y4-A-18`) và `domainY4_agentB.md` (13 mục: `Y4-B-01`..`Y4-B-13`)
- **Giao thức:** 2-Agent Consensus + 3rd-Agent Independent Code Verification trên mã nguồn V387

---

## BẢNG TỔNG HỢP KẾT QUẢ TRỌNG TÀI V387 — DOMAIN Y4

| Hạng mục | Số lượng | Chi tiết |
|---|---:|---|
| Tổng phát hiện từ Agent A | 18 | `Y4-A-01` .. `Y4-A-18` |
| Tổng phát hiện từ Agent B | 13 | `Y4-B-01` .. `Y4-B-13` |
| **CONSENSUS_ACCEPTED** | **10** | `Y4-C01` .. `Y4-C10` |
| **ARBITER_CONFIRMED** | **11** | `Y4-C11` .. `Y4-C21` |
| **Tổng số lỗi được chấp nhận** | **21** | `Y4-C01` .. `Y4-C21` |
| **ARBITER_REJECTED (False Positive / Non-Bug)** | **2** (+ 1 tiểu mục) | `Y4-R01` (`Y4-A-17`), `Y4-R02` (`Y4-A-18`), `Y4-R03` (tiểu mục `m=1 vs 2 kg` của `Y4-B-13`) |

### Phân bố 21 mục được chấp nhận (`Y4-C01`..`Y4-C21`)

| Tiêu chí | Phân loại | Số lượng | Danh sách ID |
|---|---|---:|---|
| **Mức độ nghiêm trọng** | `CRITICAL` | 1 | `Y4-C21` |
| | `HIGH` | 10 | `Y4-C01`, `Y4-C02`, `Y4-C03`, `Y4-C04`, `Y4-C05`, `Y4-C06`, `Y4-C10`, `Y4-C11`, `Y4-C18`, `Y4-C20` |
| | `MEDIUM` | 8 | `Y4-C07`, `Y4-C08`, `Y4-C09`, `Y4-C12`, `Y4-C13`, `Y4-C14`, `Y4-C15`, `Y4-C19` |
| | `LOW` | 2 | `Y4-C16`, `Y4-C17` |
| **Bug_Class** | `CODE_BUG` | 19 | `Y4-C01`..`Y4-C04`, `Y4-C06`..`Y4-C20` |
| | `RESEARCH_DESIGN` | 2 | `Y4-C05`, `Y4-C21` |
| **Reachability** | `ACTIVE_NEIGHBOR82` | 12 | `Y4-C01`, `Y4-C02`, `Y4-C03`, `Y4-C05`, `Y4-C06`, `Y4-C09`, `Y4-C11`, `Y4-C13`, `Y4-C14`, `Y4-C18`, `Y4-C19`, `Y4-C21` |
| | `SHARED_CORE` | 5 | `Y4-C04`, `Y4-C07`, `Y4-C08`, `Y4-C12`, `Y4-C20` |
| | `LEGACY` | 4 | `Y4-C10`, `Y4-C15`, `Y4-C16`, `Y4-C17` |
| **Trạng thái V387** | `NEW_IN_V387` | 1 | `Y4-C09` |
| | `PARTIAL_FIX_V387` | 5 | `Y4-C01`, `Y4-C02`, `Y4-C11`, `Y4-C12`, `Y4-C20` |
| | `UNFIXED_IN_V387` | 15 | `Y4-C03`..`Y4-C08`, `Y4-C10`, `Y4-C13`..`Y4-C19`, `Y4-C21` |

### Ghi nhận các bản vá V387 đã được Trọng tài xác minh đóng kín
1. **`funded_idle_baseline_v386` (`scripts/gpu/one_hop_energy_ledger_v386.py:73-85`):** Đã sửa lỗi `X4-C01` bằng cách tính `requested_listen = idle_exposure + (rx_w - idle_w) * decoded_s`, `funded_fraction = torch.clamp(listen / torch.clamp(requested_listen, min=1e-12), 0.0, 1.0)`, và nhân `idle_exposure * funded_fraction` trước khi tính `exempt`.
2. **Xử lý `ack_power_w <= 0` (`scripts/gpu/one_hop_energy_ledger_v386.py:28`):** Đã thêm `ack_rf = float(ack_power_w) if float(ack_power_w) > 0. else base_rf`, khớp với hành vi `ack_tx_w_v383`.
3. **`zhang_once_per_cell_v387` cho Neighbor82 (`research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:56, 84-88`, `scripts/gpu/train_one_hop_power_v365.py:142`):** Khi bật `once_per_cell != 0`, kernel chốt `above[e, c] = 1` vĩnh viễn theo episode để chặn discovery farming trên Neighbor82 (tuy nhiên vẫn tắt mặc định ở `one_hop_world_v365.py:212`, xem `Y4-C20`).
4. **Chuẩn hóa thứ tự đầu mút vật lý (`research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:195-200`):** Đã sắp xếp cặp `(ax, ay, az) <= (bx1, by1, bz1)` cho mọi `obstacle_model_id`.

---

## PHẦN 1: CÁC LỖI ĐỒNG THUẬN (`CONSENSUS_ACCEPTED`)

### [Y4-C01] `active_uav_seconds` thiếu `* dt_s` và đếm cả UAV đã nghỉ preflight; `powered_sample_v387` dùng trạng thái trước preflight; `energy_flight_j` gộp `15 W` avionics và thiếu `E_sense`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** PARTIAL_FIX_V387
- **Mã V386 tương ứng:** X4-C11
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `scripts/gpu/train_one_hop_power_v365.py:268-274, 307-314`, `scripts/gpu/one_hop_energy_ledger_v386.py:17-20, 48-59`, `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:135-140`
- **Bằng chứng mã nguồn V387:** `train_one_hop_power_v365.py:270` tính `powered_sample_v387 = active.to(dtype=torch.bool)` từ `battery_pre > 0.0` trước khi `step_motion_preflight` chạy; dòng `:311` tính `active_uav_seconds = float((battery_pre > 0.0).sum().item())` không nhân `dt_s` và dùng `battery_pre` thay vì mặt nạ sau preflight. Trong `one_hop_energy_ledger_v386.py:48-59`, `flight_j = float(prop.sum())` đọc thẳng `step_propulsion_energy_j` (đã gộp `15.0 W` avionics từ `mission_v79.py:137`) và thiếu công suất cảm biến `E_sense`.
- **Nguyên nhân gốc (Root Cause):** Chỉ số `active_uav_seconds` đếm số UAV sống trước bước preflight thay vì tích phân thời gian hoạt động thực tế sau khi kiểm tra ngưỡng dự phòng (`step_motion_preflight`), khiến UAV cạn pin ngay đầu tick vẫn được tính là `active` cho cả `active_uav_seconds` lẫn `powered_sample_v387`. Đồng thời ledger chưa tách riêng thành phần avionics `15 W` và công suất cảm biến khỏi `energy_flight_j`.
- **Tác động:** Khi `dt_s != 1.0` hoặc có UAV bị `retired_j` ở preflight, mẫu số `active_uav_seconds` và bộ lọc `powered_sample_v387` bị sai lệch, làm méo các chỉ số công suất trung bình (`W/UAV`) và phân bổ chi phí năng lượng bay.

### [Y4-C02] Cộng dồn `total_us` (Mode-2 ACK sidecar chồng lấp) mâu thuẫn hợp khoảng RX trong `radio_energy_v383.py` & `funded_idle_baseline_v386`, và vượt trần `steady_full_step_reserve_j`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** PARTIAL_FIX_V387
- **Mã V386 tương ứng:** X4-C02
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:3-4, 25-45`, `scripts/gpu/one_hop_energy_ledger_v386.py:72-80`, `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:45-53`
- **Bằng chứng mã nguồn V387:** `radio_energy_v383.py:40-44` tính `listen_s = wp.max(0.0, dt_s - float(total_us) * 1.e-6)` và `decoded_s = wp.min(listen_s, ...)`. `one_hop_energy_ledger_v386.py:72-76` cũng tính `non_tx_s = torch.clamp(float(world.params.dt_s) - tx_us * 1e-6, min=0.)`. Trong khi đó `rotary_energy.py:45-53` (`steady_full_step_reserve_j`) chỉ dự phòng `1.0 * dt_s * rf_pa_dc_power_w(tx_power_w)` mà không tính ACK sidecar chồng lấp hay `ack_power_w_v373 > tx_power_w`.
- **Nguyên nhân gốc (Root Cause):** Ở Mode-2, `tx_airtime` (`total_us`) cộng dồn tuyến tính thời lượng phát chính + các ACK sidecar chồng lấp (có thể vượt `dt_s`), vi phạm bảo toàn phân hoạch thời gian bán song công và không khớp với hợp khoảng thời gian `rx_decoded_airtime_us`. Dù V387 đã sửa hệ số `funded_fraction` trong `funded_idle_baseline_v386`, công thức gốc `dt_s - tx_us * 1e-6` vẫn bị giữ nguyên.
- **Tác động:** Khi `main_tx = 0.85 s` và ACK sidecar chồng lấp `0.25 s` (`total_us = 1.1 s > 1.0 s`), `listen_s` và `idle_exposure` bị kẹp về `0.0 s` dù thực tế vẫn còn `0.15 s` nghe, đồng thời tổng tiêu thụ radio có thể vượt trần dự phòng `steady_full_step_reserve_j`.

### [Y4-C03] UAV đã cạn pin (`battery <= 0`) biến mất khỏi kiểm tra va chạm No-Shield, `_zhang_penalty_v284` thiếu kiểm tra `failed[e]`, và bước bay cuối miễn phí khi tắt preflight
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X4-C03
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/kernels/zhang_no_shield_v284.py:66, 99, 141, 184`, `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:424-455`
- **Bằng chứng mã nguồn V387:** Trong `zhang_no_shield_v284.py:99` (`_zhang_penalty_v284`) và `:184` (`_extra_swept_penalty_v306`), vòng lặp bỏ qua bất kỳ UAV nào có `battery[e, i] <= 0.0` hoặc `battery[e, j] <= 0.0`, đồng thời hàm không kiểm tra `failed[e]` ở `:66` và `:141`. Ở `mission_v79.py`, khi `energy_full_step_preflight=False`, UAV không đủ pin cho bước đầy đủ vẫn di chuyển tự do hết tick rồi mới kẹp `battery` về `0.0`.
- **Nguyên nhân gốc (Root Cause):** Coi UAV cạn pin như đã biến mất khỏi không gian vật lý thay vì trở thành vật cản tĩnh hoặc đánh dấu thất bại ngay lập tức; đồng thời thiếu cờ `failed[e]` trong kernel phạt va chạm.
- **Tác động:** Cho phép UAV đi xuyên qua UAV cạn pin mà không chịu phạt va chạm, tiếp tục tính phạt trên world đã thất bại, và tạo ra bước bay miễn phí ở cuối vòng đời khi tắt preflight.

### [Y4-C04] `_extra_swept_penalty_v306` cộng đôi `extra_pair += 2` (tăng bậc hai $k(k-1)$) và mặc định `swept_penalty_optin=False` cho phép xuyên hầm va chạm
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X4-C04
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/kernels/zhang_no_shield_v284.py:130-195`, `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:23, 395-402`
- **Bằng chứng mã nguồn V387:** Trong `_extra_swept_penalty_v306`, mỗi UAV bị phạt quét đoạn tăng `extra_pair += 2` cho cặp `(i, j)` thay vì `1` (hoặc chia đôi), dẫn đến tổng số cặp phạt tăng theo $k(k-1)$ khi có nhiều va chạm; đồng thời `mission_v80.py:23, 395-402` đặt mặc định `swept_penalty_optin=False`.
- **Nguyên nhân gốc (Root Cause):** Đếm trùng cả hai chiều `(i, j)` và `(j, i)` kèm hệ số `2`, và tắt kiểm tra va chạm quét đoạn (`swept segment`) theo mặc định.
- **Tác động:** Khi tắt `swept_penalty_optin`, UAV tốc độ cao có thể bay xuyên qua nhau giữa hai tick (tunneling) mà không bị phạt; khi bật, mức phạt cặp bị nhân đôi bất thường.

### [Y4-C05] Mô hình công suất đẩy cánh quay bỏ qua thành phần gia tốc / độ nghiêng lực đẩy (Zeng 2019 Eq. 12) trong tất cả kernel Warp & `steady_full_step_reserve_j`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** RESEARCH_DESIGN
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X4-C05
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:28-55`, `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:125-150`, `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:280-335`
- **Bằng chứng mã nguồn V387:** Mọi hàm tính công suất đẩy (`rotary_propulsion_power_w`, `steady_full_step_reserve_j`) và các kernel Warp chỉ dùng tốc độ tức thời `v` theo công thức bay thẳng đều (steady-level flight), hoàn toàn không đưa gia tốc $\mathbf{a}$ và độ nghiêng lực đẩy $T = \|\mathbf{a} + g\hat{z} + \mathbf{F}_{\text{drag}}/m\|$ vào tính công suất.
- **Nguyên nhân gốc (Root Cause):** Lựa chọn đơn giản hóa mô hình vật lý chỉ dùng công thức bay đều thay vì phương trình đầy đủ của Zeng et al. (2019) Eq. (12).
- **Tác động:** Khi tăng tốc mạnh (ví dụ `32 -> 40 m/s` với `a = 8 m/s^2`), công suất thực tế bị đánh giá thấp hơn tới `-665.08 W` (sai lệch `+94.1%`), đồng thời `steady_full_step_reserve_j` không bao phủ đủ năng lượng khi tăng tốc.

### [Y4-C06] `_obstacle3_v385` bị khóa sau cờ `neighbor82_v377=True` (bỏ rơi DSDV V365 trên `_obstacle3_v332`), trộn khoảng cách mép với vector tâm, thiếu bán kích thước `(hx, hy)`, và hardcode `map_size=1000.0`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X4-C06
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:349-388`, `research/zhang_xue/src/zhang_xue/gpu/kernels/zhang_obstacle3_v332.py:1-140`
- **Bằng chứng mã nguồn V387:** `mission_v80.py:349-388` chỉ kích hoạt `_obstacle3_v385` khi `neighbor82_v377=True`, để nhánh DSDV V365 tiếp tục dùng `_obstacle3_v332`. Trong thân hàm, khoảng cách tới mép hộp được trộn với vector nối tới tâm chướng ngại vật mà thiếu chuẩn hóa theo `(hx, hy)`, và `map_size=1000.0` bị hardcode.
- **Nguyên nhân gốc (Root Cause):** Cổng điều kiện nhánh không đồng bộ giữa hai pipeline huấn luyện và lỗi hình học trong phép chiếu tiếp tuyến/đẩy ra khỏi hộp chữ nhật.
- **Tác động:** Pipeline DSDV V365 tiếp tục chịu lỗi vật cản cũ của `_obstacle3_v332`; trên Neighbor82, góc tiếp xúc hoặc chướng ngại vật hình chữ nhật dẹt bị đẩy lệch hướng và sai kích thước bản đồ nếu `map_size != 1000.0`.

### [Y4-C07] Moving PHY V330 dừng ở `0.99`, ghi đè snapshot PHY/HELLO sau tràn giữa tick, bỏ qua `_update_phy` và áp dụng gain tại thời điểm giải mã
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X4-C08
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:183-213, 347-348`
- **Bằng chứng mã nguồn V387:** Trong `mission_v80.py:183-213, 347-348`, vòng lặp Moving PHY chia bước tới `0.99` của tick, sau đó cập nhật snapshot PHY/HELLO bất chấp `overflow` giữa tick, bỏ qua `_update_phy` trong một số nhánh chuyển tiếp và áp dụng hệ số khuếch đại tại thời điểm giải mã thay vì thời điểm truyền.
- **Nguyên nhân gốc (Root Cause):** Thiếu đồng bộ trạng thái giữa chuyển động liên tục trong MAC sub-window với cơ chế snapshot PHY và cờ `overflow`.
- **Tác động:** Làm lệch công suất thu/SINR giữa các gói tin đang bay qua ranh giới sub-window và mất tính nhất quán khi xảy ra tràn hàng đợi sự kiện.

### [Y4-C08] `roof_diffraction_v250.py` trả về `0.00 dB` cho liên kết nội khối và lệch góc 2D/3D (`+4.53 dB` ở `45°`, `+9.05 dB` ở `60°`)
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X4-C09
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py:30, 44-49, 54-63, 90`
- **Bằng chứng mã nguồn V387:** `roof_diffraction_v250.py:30, 44-49` trả về `0.00 dB` khi khoảng cách ngang nhỏ hoặc liên kết nằm trên/trong cùng ô mái nhà; dòng `:54-63, 90` dùng khoảng cách 2D thay vì khoảng cách xiên 3D để tính tham số nhiễu xạ Fresnel-Kirchhoff.
- **Nguyên nhân gốc (Root Cause):** Bỏ qua thành phần độ cao $\Delta z$ trong hình học cạnh nhiễu xạ (gây sai số `+4.53 dB` tại góc phương vị `45°` và `+9.05 dB` tại `60°`) và đặt nhánh thoát `0.00 dB` quá sớm.
- **Tác động:** Đánh giá sai suy hao kênh NLoS qua mái nhà, làm méo tỷ lệ nhận gói (PDR) và quyết định chọn chặng tiếp theo trong môi trường đô thị 3D.

### [Y4-C09] `update_gcs_info_v387` không kiểm tra `failed[e]` hoặc `post_step_blocked[e]`, vẫn cập nhật `gcs_min_u_v387` và cộng `gcs_info_gain_v387` trên world đã failed
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** NEW_IN_V387
- **Mã V386 tương ứng:** NEW
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `scripts/gpu/gcs_information_gain_v387.py:26-49`, `scripts/gpu/train_one_hop_power_v365.py:345-355`
- **Bằng chứng mã nguồn V387:** Trong `gcs_information_gain_v387.py:26-49`, kernel `update_gcs_info_v387` cập nhật trực tiếp `gcs_min_u[e, r, c]` và `info_delta[e]` mà không có tham số hay điều kiện kiểm tra `failed[e] != 0` hoặc `post_step_blocked[e] != 0`. Ở `train_one_hop_power_v365.py:350`, giá trị `info_delta` sau đó được cộng thẳng vào `sum_fields['gcs_info_gain_v387']`.
- **Nguyên nhân gốc (Root Cause):** Hàm mới bổ sung ở V387 thiếu guard bỏ qua các environment đã rơi vào trạng thái `failed` hoặc `post_step_blocked` ở bước hiện tại.
- **Tác động:** Các episode đã thất bại (hết pin, va chạm, hoặc lỗi vật lý) vẫn tiếp tục tích lũy `gcs_info_gain_v387` và làm biến đổi bộ đệm `gcs_min_u_v387`, gây nhiễu số liệu đánh giá và huấn luyện.

### [Y4-C10] `train_joint_radio_v345.py` bỏ qua hoàn toàn `one_hop_energy_ledger_v386.py`, trộn TX chưa kẹp với `radio_listen_energy_j` đã kẹp, thiếu `radio_idle_baseline_j`, và chia sai mẫu số công suất
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** LEGACY
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X4-C13
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `scripts/gpu/train_joint_radio_v345.py:58-69, 183-190, 212-215, 261-275`
- **Bằng chứng mã nguồn V387:** `train_joint_radio_v345.py:183-190` tự tính năng lượng TX từ `tx_airtime * 1e-6` + `hello_extra_energy_j` + `data_extra_energy_j` (hardcode `1.0 W`, bỏ qua `ack_extra` và không kẹp theo pin thực tế), cộng với `radio_listen_energy_j` (đã kẹp bởi `radio_energy_v383.py`), không trừ `radio_idle_baseline_j` (dòng `:212-215`), và chia công suất trung bình cho `envs * 6 * steps` (`:261-264`), kèm caveat lỗi thời ở `:273`.
- **Nguyên nhân gốc (Root Cause):** Script huấn luyện `train_joint_radio_v345.py` không được nâng cấp để dùng `one_hop_energy_ledger_v386.py` như `train_one_hop_power_v365.py` và `moving_network_endurance_v372.py`.
- **Tác động:** Phá vỡ bảo toàn năng lượng khi cạn pin, phạt nhầm trạng thái IDLE trong hàm thưởng, và báo cáo sai công suất radio trung bình trên toàn bộ pipeline `train_joint_radio_v345.py`.

---

## PHẦN 2: CÁC LỖI ĐƯỢC TRỌNG TÀI XÁC MINH ĐỘC LẬP (`ARBITER_CONFIRMED`)

### [Y4-C11] `flight_j = float(prop.sum())` có dấu che giấu ngưỡng âm per-UAV; `radio_energy_v383.py` dùng `actual` trước Kahan `comp`; và `unattributed_radio_j` bị bỏ qua ở mọi caller
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** PARTIAL_FIX_V387
- **Mã V386 tương ứng:** X4-C10
- **Nguồn phát hiện:** Agent A (`Y4-A-01`)
- **Vị trí (File:Line trong V387):** `scripts/gpu/one_hop_energy_ledger_v386.py:48-62`, `scripts/gpu/train_one_hop_power_v365.py:296`, `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:49-58`, `scripts/gpu/moving_network_endurance_v372.py:78-90`
- **Bằng chứng mã nguồn V387:** `one_hop_energy_ledger_v386.py:55-59` tính `flight_j = float(prop.sum())` sau khi kiểm tra từng phần tử `prop >= -2e-3`, trong khi `train_one_hop_power_v365.py:296` chỉ báo lỗi khi `propulsion_j < -1e-3`. Ở `radio_energy_v383.py:49-58`, `actual = wp.min(battery[e, u], joules)` được dùng để chia tỷ lệ trước khi cập nhật Kahan `compensation`, và trường `unattributed_radio_j` (`one_hop_energy_ledger_v386.py:62`) không được `train_one_hop_power_v365.py` hay `moving_network_endurance_v372.py` kiểm tra hoặc log cảnh báo.
- **Nguyên nhân gốc (Root Cause):** Kiểm tra tổng có dấu thay vì kiểm tra `min(prop)` theo từng UAV và không nối phần dư `unattributed_radio_j` ra cơ chế giám sát/khẳng định bảo toàn năng lượng.
- **Tác động:** Giá trị âm cục bộ đến `-2e-3 J` trên một UAV có thể bị che khuất bởi UAV khác, và sai lệch phân bổ radio không được phát hiện ở cấp caller.

### [Y4-C12] Các kernel Warp vẫn hardcode độ dốc PA `5.0e-6` (`1/0.20`) dù `mission_v79` truyền `pa_slope` cho ledger, và `debit_actual_radio_v383` trộn `pa_dc_w` với `tx_power_current`
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V387:** PARTIAL_FIX_V387
- **Mã V386 tương ứng:** X4-C13
- **Nguồn phát hiện:** Agent A (`Y4-A-02` phần 1 & 2)
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:139`, `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:37`, `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:89, 93`, `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:156, 160, 428, 432`, `research/zhang_xue/src/zhang_xue/gpu/kernels/ack_power_v373.py:34`
- **Bằng chứng mã nguồn V387:** `mission_v79.py:139` trích xuất `self.pa_slope = 1.0 / 0.20` (hoặc theo cấu hình), nhưng trong các kernel Warp (`event_finish_v383.py:89,93`, `events_v67.py:156,160,428,432`, `ack_power_v373.py:34`, `radio_energy_v383.py:37`) hệ số `* 5.0e-6` vẫn bị viết cứng trực tiếp. Ngoài ra `debit_actual_radio_v383` trộn công suất DC tổng `pa_dc_w` với `net.tx_power_current[e]`.
- **Nguyên nhân gốc (Root Cause):** Không truyền tham số `pa_slope` xuống các kernel Warp khi mở rộng cấu hình PA ở tầng Python.
- **Tác động:** Nếu thay đổi hiệu suất PA khác `0.20`, mức trừ pin trong GPU và số liệu đối soát ở ledger sẽ bất đồng bộ hoàn toàn.

### [Y4-C13] `_zhang_penalty_v284` và `_extra_swept_penalty_v306` hardcode biên AoI `[0, 1000]` và coi tòa nhà là lăng trụ 2D cao vô hạn
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X4-C14
- **Nguồn phát hiện:** Agent A (`Y4-A-09`)
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/kernels/zhang_no_shield_v284.py:66-195`
- **Bằng chứng mã nguồn V387:** Kernel sử dụng hằng số `1000.0` cho biên ngoài AoI và chỉ kiểm tra hình chiếu 2D `(x, y)` khi tính va chạm chướng ngại vật mà không xét chiều cao `z <= building_height`.
- **Nguyên nhân gốc (Root Cause):** Hardcode kích thước bản đồ mặc định và bỏ qua trục `z` trong kernel phạt No-Shield.
- **Tác động:** UAV bay cao hơn đỉnh tòa nhà vẫn bị tính là va chạm chướng ngại vật, và kích thước bản đồ khác `1000 m` bị kiểm tra sai biên.

### [Y4-C14] `_source_overlap_energy_v384` dùng `wp.max(p_ch1, p_ch6, p_ch11)` trên đa kênh làm triệt tiêu công suất các kênh còn lại
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X4-C12
- **Nguồn phát hiện:** Agent A (`Y4-A-10`)
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:96-102`
- **Bằng chứng mã nguồn V387:** `_source_overlap_energy_v384` lấy `wp.max(p_ch1, p_ch6, p_ch11)` thay vì tổng công suất nhiễu/tín hiệu hoặc xử lý độc lập từng kênh trực giao.
- **Nguyên nhân gốc (Root Cause):** Áp dụng phép toán `max` thay cho phép cộng năng lượng chồng lấp hoặc phân tách kênh.
- **Tác động:** Khi nhiều kênh (1, 6, 11) hoạt động đồng thời, năng lượng chồng lấp trên các kênh yếu hơn bị bỏ qua khỏi phép tính.

### [Y4-C15] Shield V80/V96 hardcode biên `[10, 990]`, `dt=1.0`, và nhánh return sớm khi `phys_fail != 0` không hoàn lại radio debit
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** LEGACY
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X4-C15
- **Nguồn phát hiện:** Agent A (`Y4-A-13`)
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:80-160`, `research/zhang_xue/src/zhang_xue/gpu/mission_v96_backup.py:1-120`, `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:250-290`
- **Bằng chứng mã nguồn V387:** Shield hardcode vùng an toàn `[10, 990]` và `dt = 1.0`. Trong `_move_v80_open`, khi `phys_fail != 0`, kernel thoát sớm mà không hoàn tác khoản trừ năng lượng radio đã ghi trước đó.
- **Nguyên nhân gốc (Root Cause):** Thiếu tham số hóa kích thước bản đồ/bước thời gian và thiếu rollback giao dịch năng lượng khi bước di chuyển thất bại.
- **Tác động:** Các cấu hình legacy dùng Shield V80/V96 bị kẹt biên cố định `[10, 990]` và sai lệch bảo toàn năng lượng khi gặp lỗi vật lý.

### [Y4-C16] Các kernel radio và nghỉ hưu legacy (`radio_listen_v345.py`, `mission_energy_v252.py`, `hello_power_v337.py`, `data_power_v343.py`, `ack_power_v373.py`) vẫn tồn tại với công thức khấu trừ không đồng nhất
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** LOW
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** LEGACY
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X4-C16
- **Nguồn phát hiện:** Agent A (`Y4-A-15`)
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_listen_v345.py`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_energy_v252.py`, `research/zhang_xue/src/zhang_xue/gpu/kernels/hello_power_v337.py`, `research/zhang_xue/src/zhang_xue/gpu/kernels/data_power_v343.py`, `research/zhang_xue/src/zhang_xue/gpu/kernels/ack_power_v373.py`
- **Bằng chứng mã nguồn V387:** Các file kernel legacy này vẫn nằm trong package `kernels/` với công thức khấu trừ tách rời (không có `step_radio_energy_j` hay hệ số `pa_slope` thống nhất).
- **Nguyên nhân gốc (Root Cause):** Chưa dọn dẹp hoặc chuyển hướng các kernel năng lượng đời cũ sang `radio_energy_v383.py`.
- **Tác động:** Nguy cơ tái sử dụng nhầm công thức khấu trừ cũ nếu có script legacy gọi tới.

### [Y4-C17] `third_party/UavNetSim/energy/energy_model.py` dùng hệ số không khớp và trừ pin tuyến tính tách rời khỏi Warp
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** LOW
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** LEGACY
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X4-C17
- **Nguồn phát hiện:** Agent A (`Y4-A-16`)
- **Vị trí (File:Line trong V387):** `third_party/UavNetSim/energy/energy_model.py:1-100`
- **Bằng chứng mã nguồn V387:** Module CPU `UavNetSim` dùng các hằng số tiêu thụ riêng (`0.25`/`0.35`) và trừ năng lượng tuyến tính độc lập với mô hình Warp/rotary_energy.
- **Nguyên nhân gốc (Root Cause):** Hai nhánh mô phỏng CPU (`UavNetSim`) và GPU (`zhang_xue/gpu`) chưa được hợp nhất tham số năng lượng.
- **Tác động:** Kết quả mô phỏng đối chiếu trên CPU (`UavNetSim`) không thể so sánh trực tiếp 1-1 với GPU V387.

### [Y4-C18] Thiếu xóa `battery_comp[e, u] = 0.0` khi kẹp `battery` về `0.0` trong cả 3 kernel đẩy và `radio_listen_v345.py`
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X4-C18
- **Nguồn phát hiện:** Agent B (`Y4-B-04`)
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:145-175`, `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:305-340`, `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_listen_v345.py:30-55`
- **Bằng chứng mã nguồn V387:** Khi `t <= 0.0` và `battery[e, u]` bị kẹp về `0.0`, biến bù Kahan `battery_comp[e, u]` vẫn giữ giá trị dư từ phép cộng trước đó thay vì được gán về `0.0` (như cách `ack_power_v373.py:40` đã làm).
- **Nguyên nhân gốc (Root Cause):** Quên đặt lại trạng thái bù sai số dấu phẩy động (Kahan summation state) tại điểm bão hòa biên `0.0`.
- **Tác động:** Phần bù Kahan tồn dư có thể cộng ngược hoặc làm sai lệch phép kiểm tra năng lượng còn lại/đã dùng nếu có thao tác đọc hoặc tái nạp sau đó.

### [Y4-C19] 4 bộ đệm V383/V384 không được reset trong `_reset_with_device_mask` (`mission_v79.py` & `one_hop_world_v365.py`)
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X4-C19
- **Nguồn phát hiện:** Agent B (`Y4-B-09`)
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:156-160`, `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:243-256`, `scripts/gpu/one_hop_world_v365.py:150-155`
- **Bằng chứng mã nguồn V387:** `mission_v80.py:156-160` cấp phát 4 bộ đệm `step_radio_energy_j`, `step_radio_idle_baseline_j`, `step_radio_rx_decode_j`, `radio_listen_energy_j`. Tuy nhiên `_reset_with_device_mask` (`mission_v79.py:243-256`) không xóa 4 bộ đệm này khi reset episode theo mask, và `one_hop_world_v365.py:150-155` chỉ mới bổ sung reset cho `gcs_min_u_v387` và `gcs_info_delta_v387`.
- **Nguyên nhân gốc (Root Cause):** Quên bổ sung các bộ đệm thống kê bước của V383/V384 vào danh sách xóa khi reset từng environment (`env_mask`).
- **Tác động:** Dữ liệu năng lượng radio từ bước cuối của episode cũ bị rò rỉ sang episode mới ngay sau khi reset theo mask.

### [Y4-C20] Khai thác lặp "discovery farming" vẫn mở trên DSDV V365 & `train_joint_radio_v345.py`, cùng các lỗi legacy `_move_v79`, `_v232_unit_counter` và AoI decay trong `mission_v288.py`
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V387:** PARTIAL_FIX_V387
- **Mã V386 tương ứng:** X4-C07 / X4-C20
- **Nguồn phát hiện:** Agent B (`Y4-B-12`)
- **Vị trí (File:Line trong V387):** `scripts/gpu/one_hop_world_v365.py:212`, `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:56, 66-68, 79-88`, `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:228`, `scripts/gpu/train_joint_radio_v345.py:15-30`
- **Bằng chứng mã nguồn V387:** Dù V387 đã bật `zhang_once_per_cell_v387=True` cho `train_one_hop_power_v365.py:142`, tham số mặc định trong `one_hop_world_v365.py:212` vẫn là `False`, khiến DSDV V365 và `train_joint_radio_v345.py` tiếp tục cho phép bay qua lại để thu hoạch điểm khám phá lặp (`mission_v288.py:79-88`). Đồng thời vẫn còn các lỗi: `mission_v288.py:66-68` bỏ qua suy giảm AoI khi `ds_aoi_eta > 0`, `mission_v79.py:228` (`_move_v79`) thiếu `* dt_s`, và `_v232_unit_counter:17` bị XOR aliasing.
- **Nguyên nhân gốc (Root Cause):** Chỉ bật cờ chống discovery farming ở một script huấn luyện thay vì mặc định ở `one_hop_world_v365.py`, và chưa khắc phục các lỗi tính toán tồn đọng ở tầng nhiệm vụ/đếm đơn vị.
- **Tác động:** Agent trên DSDV V365 và `train_joint_radio_v345.py` vẫn có thể tối ưu hóa phần thưởng giả bằng cách lượn vòng quanh các ô đã biết thay vì mở rộng tìm kiếm thực sự.

### [Y4-C21] Kiến trúc Global Oracle Team-Belief chia sẻ tức thời bản đồ niềm tin không qua mạng 802.11
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** CRITICAL
- **Phân loại (Bug_Class):** RESEARCH_DESIGN
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X4-C21
- **Nguồn phát hiện:** Agent B (`Y4-B-13` phần chính)
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:64-75`
- **Bằng chứng mã nguồn V387:** `mission_v288.py:64-75` cập nhật trực tiếp một tensor niềm tin dùng chung toàn đội (`global belief`) ngay khi bất kỳ UAV nào quan sát được ô lưới, không phụ thuộc vào việc gói tin chia sẻ bản đồ có truyền thành công qua lớp MAC/PHY 802.11 hay không.
- **Nguyên nhân gốc (Root Cause):** Thiết kế mô hình hợp tác theo kiểu chia sẻ trạng thái toàn cục (Oracle) tách rời khỏi kênh truyền thông mạng.
- **Tác động:** Làm vô hiệu hóa động lực truyền thông mạng thực tế đối với nhiệm vụ trinh sát: ngay cả khi mạng 802.11 bị nghẽn hoặc mất kết nối, toàn đội vẫn nắm được bản đồ niềm tin tức thời.

---

## DANH SÁCH BÁC BỎ (ARBITER_REJECTED / FALSE POSITIVES)

### [Y4-R01] Lấy mẫu 1 tia tại tâm ô lưới 3D trong cảm biến (`Y4-A-17`)
- **Trạng thái thẩm định:** ARBITER_REJECTED
- **Nguồn phát hiện:** Agent A (`Y4-A-17`)
- **Vị trí tham chiếu:** `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py`
- **Lý do bác bỏ (Bằng chứng mã nguồn V387):** Việc kiểm tra tầm nhìn (LoS) từ vị trí UAV tới tâm ô lưới là phép rời rạc hóa chuẩn cho bản đồ xác suất theo ô (belief grid) nhằm giữ chi phí GPU $O(1)$ mỗi ô. Đây không phải lỗi lập trình hay sai sót toán học.

### [Y4-R02] Tích phân Euler bán ẩn `pos += v_new * dt` (`Y4-A-18`)
- **Trạng thái thẩm định:** ARBITER_REJECTED
- **Nguồn phát hiện:** Agent A (`Y4-A-18`)
- **Vị trí tham chiếu:** `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py`, `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py`
- **Lý do bác bỏ (Bằng chứng mã nguồn V387):** Phép cập nhật `v_new` trước rồi mới tính `pos += v_new * dt` khớp đúng với phương trình động học rời rạc Eq. (1) trong bài báo gốc Zhang (2024) và hoàn toàn nhất quán với việc đánh dấu `above[e, c]` theo vị trí cuối bước trong `zhang_once_per_cell_v387`.

### [Y4-R03] Tiểu mục chênh lệch `uav_mass_kg = 2.0` vs `m = 1.0` trong Shield (`Y4-B-13` tiểu mục)
- **Trạng thái thẩm định:** ARBITER_REJECTED
- **Nguồn phát hiện:** Agent B (`Y4-B-13` tiểu mục)
- **Vị trí tham chiếu:** `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:99-106`
- **Lý do bác bỏ (Bằng chứng mã nguồn V387):** Trong `mission_v80_shield.py:99-106`, lực đẩy tối đa được tính theo `Fmax = m * a_max` rồi chia lại cho `m` khi tính gia tốc giới hạn nên giá trị `uav_mass_kg` tự triệt tiêu hoàn toàn, không gây sai lệch động lực học.
