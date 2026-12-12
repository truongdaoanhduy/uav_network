# Các lựa chọn thiết kế, phản biện false positive và tradeoff từ 5 kế hoạch GỐC

Tệp này trích **nguyên nội dung phần hướng dẫn quyết định có chủ đích** (chỉ chuẩn hóa whitespace cuối dòng) từ kế hoạch từng miền, để không bỏ sót các quyết định **ngoài** 111 bug đã xác nhận. Đọc kèm toàn bộ `audit/domain*/D*_ORIGINAL_FIX_PLAN*.md` được giữ nguyên trong ZIP.

# Miền 1 — audit/domain1/D1_OPTIMAL_FIX_PLAN_ORIGINAL.md

Tổng số mục đề cập trong kế hoạch không phải mặc định là số lỗi production. Các quyết định chi tiết được giữ nguyên dưới đây.

## 3. Hướng Dẫn Quyết Định Cho Các Mục Thiết Kế Có Chủ Đích (`R1-01` – `R1-05`)

Cả Fix A và Fix B đều **đồng thuận 100% giữ nguyên không sửa hành vi** đối với 5 mục `INTENTIONAL_DESIGN_OR_RESEARCH_TRADEOFF` sau:

| ID | Nội dung thiết kế | Quyết định & Lý do giữ nguyên |
| --- | --- | --- |
| **`R1-01`** | Cho phép treo $v_{\min} = 0$ (không kẹp $v_{\min} > 0$) & ánh xạ ô `floor(x / 50)` | **Giữ nguyên**. UAV 4 cánh (Zeng et al. 2019) có thể bay treo ở $v = 0$; `floor(x/50)` với tâm `(c+0.5)*50` chia đều `[0, 1000]^2` thành đúng 400 ô không bị lỗi nửa ô ở biên. |
| **`R1-02`** | Va chạm tòa nhà 2D XY vs Chiều cao tòa nhà 3D `75 m` cho cảm biến/RF | **Giữ nguyên**. Khớp chuẩn Zhang et al. (2024) (NFZ là vùng cấm trụ đứng 2D độc lập độ cao bay `100 m`), đồng thời giữ mô hình che khuất LOS/RF 3D. |
| **`R1-03`** | Padding `(0.0, 0.0, 0.0)` trong kernel cũ `_obstacle3_v332` | **Giữ nguyên bit-exact** cho tái lập ablation DSDV cũ; V394 Neighbor82 hiện đã dùng `_obstacle3_v385` với padding `(1.0, 1.0, 1.0)` không aliasing. Chỉ thêm guard `fourth < 0.0` (`D1-14`). |
| **`R1-04`** | Hardcode `6` UAV / `7` Radio / lưới `20x20` (`1000 m`) trong kernel Warp | **Giữ nguyên**. Unroll tĩnh giúp tối ưu thanh ghi GPU CUDA, và `mission_v79_parameters.py:196-197` + `mission_v80.py:256` đã fail-closed nếu sai kích thước. |
| **`R1-05`** | Dùng lại kênh `components[e, 4]` cho phạt mềm Zhang ở chế độ no-shield | **Giữ nguyên**. Ở no-shield, `failed[e]` không bị bật nên kênh 4 ban đầu bằng `0.0`; tái sử dụng kênh 4 giữ nguyên bất biến 8 kênh `sum(components[e]) == reward[e]` và schema log/checkpoint. |

---

# Miền 2 — audit/domain2/D2_ORIGINAL_FIX_PLAN.md

Tổng số mục đề cập trong kế hoạch không phải mặc định là số lỗi production. Các quyết định chi tiết được giữ nguyên dưới đây.

## 3. Hướng Dẫn Ra Quyết Định Cho Các Hạng Mục Thiết Kế / Đánh Đổi Nghiên Cứu (`INTENTIONAL_DESIGN_OR_RESEARCH_TRADEOFF`)

Cả Fix A và Fix B đồng thuận 100% trên toàn bộ 4 hạng mục dưới đây (cùng với `D2R-01` đã bị bác bỏ là cảnh báo sai vì `eq26_footprint_from_world_v287:85` đã chặn đầu vào):

| Mã Log | Tệp:Dòng | Bản chất & Đánh đổi | Quyết định khuyến nghị |
| :--- | :--- | :--- | :--- |
| **D2R-02** | `mission_v79_kernels.py:218-239` | Dùng `floor(x / 50.0)` chia `[0, 1000)` thành đúng 20 ô đều `50 m` (`0..19`) và hỗ trợ FoV hình tròn `fov_radius_m` cho kịch bản đô thị. | **Giữ nguyên thiết kế.** Khi đã áp dụng `D2-20` (`[0, 1000)`), `cx == 20` không thể xảy ra. |
| **D2R-03** | `gimbal_cone.py`, `keyed_rng.py`, `mission_v79_parameters.py:189-195` | Hai mô-đun thử nghiệm chỉ hỗ trợ CPU, đã có chốt fail-closed ném `ValueError` trên Warp trong `from_scenario_v79`. | **Giữ cơ chế fail-closed.** Chỉ áp dụng vá kiểm định đầu vào ở `D2-21`; chỉ port sang Warp nếu sau này có hạng mục nghiên cứu 3D gimbal riêng. |
| **D2R-04** | `dempster_shafer.py:297-300` | Giữ hằng số legacy `DENG_MAX_BITS = log2(3)` song song với `DENG_THEORETICAL_MAX_BITS = log2(5)`. | **Giữ bí danh tương thích ngược.** Bắt buộc dùng `DENG_THEORETICAL_MAX_BITS` trong toàn bộ mã và kiểm thử mới. |
| **D2R-05** | `mac_delivery_v383.py:218-219`, `sensing_v267.py`, `mission_v288.py`, `gcs_information_gain_v387.py` | Toàn bộ kernel Domain 2 hiện an toàn đa luồng trên lưới `(E,)`, `(E, 6)`, `(E, 400)`. Dòng `s.next_pid[e] = pid + 1` là rủi ro tiềm ẩn chỉ khi song song hóa MAC theo radio. | **Không bắt buộc đổi ngay.** Khuyến nghị tùy chọn đổi 1 dòng sang `pid = wp.atomic_add(s.next_pid, e, 1)` (giống `inject_v67.py:375`) để phòng ngừa tương lai với chi phí bằng 0. |

---

---

# Miền 3 — audit/domain3/D3_ORIGINAL_FIX_PLAN.md

Tổng số mục đề cập trong kế hoạch không phải mặc định là số lỗi production. Các quyết định chi tiết được giữ nguyên dưới đây.

## 3. Hướng Dẫn Quyết Định Cho Các Mục Đánh Đổi Thiết Kế (`INTENTIONAL_DESIGN_OR_RESEARCH_TRADEOFF`)

| ID | Hành vi hiện tại | Khuyến nghị quyết định & cách trình bày trong nghiên cứu |
|---|---|---|
| **T3-01** | Mô hình PA DC tuyến tính (`0.5 + 5.0 * P_tx`) và các mở rộng PHY opt-in (RX/IDLE listen, rooftop diffraction, chiều cao anten GCS) so với UavNetSim chỉ trừ `0.1 W` RF (`phy.py:10-15`). | **Giữ mặc định cho thực nghiệm phần cứng + bật cấu hình đối chứng UavNetSim thuần RF**: Nhờ `D3-06`, cung cấp rõ 2 preset: `"linear_pa_dc"` (`pa_static_w=0.5, pa_slope=5.0`) và `"uavnetsim_rf_only"` (`pa_static_w=0.0, pa_slope=1.0`). Ghi rõ cấu hình PA, listen power, diffraction và độ cao anten GCS trong mục Methodology của bài báo. |
| **T3-02** | Làm mới snapshot PHY toàn cục mỗi 10 ms trong `phy_motion_v330.py` thay vì đánh giá lười theo sự kiện của UavNetSim. | **Giữ nguyên** để đảm bảo vector hóa song song trên GPU/Warp. Sau khi vá `D3-02` và `D3-16`, các chuyển tiếp blackout/chết radio chính xác ngay ở độ phân giải 10 ms; tiếp tục mô tả là xấp xỉ rời rạc 10 ms thay vì tương đương từng bit với SimPy. |
| **T3-03** | Cộng dồn thời lượng phát TX cho các ACK sidecar song song ở `route_mode == 2` (`radio_energy_v383.py:3-4, 43`). | **Giữ nguyên** để bảo toàn độ trung thực với `Phy.unicast()` của UavNetSim-v1 (trong khi `tx_union_airtime_us_v388` vẫn dùng cho phần thời gian nghe bổ sung). Bản vá `D3-18` đảm bảo dự trữ preflight không bao giờ bị vi phạm. |
| **T3-04** | Bỏ qua `_update_phy` sau bước di chuyển ở `t = 1.0` khi bật `source_dynamic_phy_v330=True` (`mission_v80.py:361-365`). | **Giữ nguyên** như tài liệu để tránh ghi đè ngầm bộ nhớ đệm 100 ms / 1 m theo từng liên kết. Bản vá `D3-02` đảm bảo mọi sự kiện vượt blackout hoặc cạn pin đều cập nhật ngay ở lát `0` của bước kế tiếp. |
| **T3-05** | Bộ bảo vệ `wp.max(1, duration)` chống chia cho 0 trong `_source_frame_sinr_v319`. | **Giữ nguyên** — bảo vệ an toàn FP32 không tốn chi phí; mọi thời lượng khung vật lý đều dương chặt. |

---

---

# Miền 4 — audit/domain4/D4_ORIGINAL_FIX_PLAN.md

Tổng số mục đề cập trong kế hoạch không phải mặc định là số lỗi production. Các quyết định chi tiết được giữ nguyên dưới đây.

Không tìm thấy section thiết kế riêng biệt bằng tiêu đề. Xem toàn bộ kế hoạch nguyên bản trong ZIP.

---

# Miền 5 — audit/domain5/D5_ORIGINAL_FIX_PLAN.md

Tổng số mục đề cập trong kế hoạch không phải mặc định là số lỗi production. Các quyết định chi tiết được giữ nguyên dưới đây.

## 4. Hướng Dẫn Quyết Định Cho Các Lựa Chọn Thiết Kế / Đánh Đổi Nghiên Cứu (`T5-01` – `T5-04`)

Cả 4 mục dưới đây đều là **lựa chọn thiết kế có chủ đích** (không phải lỗi). **Không tự ý thay đổi mặc định** nếu chưa có quyết định thực nghiệm rõ ràng:

| ID | Hành vi hiện tại trong V394 | Khuyến nghị hợp nhất cho bài báo & thực nghiệm |
| :--- | :--- | :--- |
| **`T5-01`** (`zhang_once_per_cell_v387`) | Mặc định `False` ở factory gốc (giữ đúng Zhang 2024 Eq. 28 cho phép vượt ngưỡng nhiều lần), còn `train_one_hop_power_v365.py:168` bật `True` cho Neighbor82 và `dsdv_anti_farm_v394`. | **Giữ nguyên cấu trúc tách biệt**, đồng thời log `zhang_once_per_cell_v387` nổi bật ở **cả top-level metrics lẫn `effective_config['resolved_semantics']`** để không bao giờ trộn lẫn bảng kết quả Zhang-baseline và anti-farm. |
| **`T5-02`** (NFZ tâm tòa nhà `v286` vs biên footprint `v285`) | `zhang_eq26_nfz_v286.py` dùng điều kiện tâm-trong-FOV; `zhang_building_fov_v285.py` dùng điểm-gần-nhất-trên-footprint. | **Giữ cả hai như 2 biến thể ablation rõ ràng** (sau khi đã sửa dấu và trần bán kính của `v285` ở `D5-05`). Dùng `v286` khi tái lập đúng Zhang Eq. (26); ưu tiên `v285` (hoặc thêm cờ `nfz_detection_mode: Literal['center', 'footprint']`) cho bản đồ đô thị có tòa nhà rộng (`half_width > fov_radius_m`). |
| **`T5-03`** (Preset phần thưởng `one_hop_reward_v393.py`) | 4 preset (`zhang_oracle_v392`, `gcs_delivered_v393`, `gcs_balanced_v393`, `weighted_gcs_v394`) xây trên bộ trọng số Zhang ($\omega_1=30, \omega_2=10, \omega_3=30, \omega_4=20$). | **Giữ bất biến 4 preset** để bảo toàn khả năng tái lập. Khi so sánh chéo giữa các preset trong bài báo, luôn báo cáo các **chỉ số nhiệm vụ không trọng số** (GCS true positives, target coverage, tổng năng lượng, PDR) song song với shaped return và ghi rõ `(reward_information_mode_v393, local_weight, gcs_weight)`. |
| **`T5-04`** (Độ lệch thang chuẩn hóa `prior_power` vs replay buffer) | Actor quan sát `prior_power` chuẩn hóa trên `[0.025, max_learned_power_w]`, trong khi hành động thực thi trong replay buffer giữ thang toàn cục `[0.025, 0.5]` W. | **Giữ nguyên** để bảo vệ tương thích ABI checkpoint và giữ toàn bộ dải động cho Actor ở `max_learned_power_w=0.1`. Ghi chú rõ hợp đồng dual-scale này trong `one_hop_action_units_v383.py` và áp dụng `_normalize_prior_power_v385` đồng nhất cho `prior_ack` (`D5-06`). |

*(Lưu ý: 4+1 phát hiện bị bác bỏ `R5-01`–`R5-05` trong `D5_adjudicated.md` — bao gồm `battery_pre_motion_v384`, giới hạn `0.1 W` của learned ACK, hook `_validate_application_actions`, `SOURCE_PHY_ACK_CAP`, và `_clear_masked_diagnostics_v79` — đã được kiểm chứng là hoạt động đúng, tuyệt đối không chỉnh sửa.)*

---

---
