# Báo cáo nguyên nhân 99 cáo buộc V385 — kết quả V386 CPU

**Bảng gốc 99 dòng của người kiểm toán không tự chứng minh rằng 99 lỗi là thật.** Chỉ RED/GREEN mới được xếp FIX; các khác biệt mục tiêu nghiên cứu không tự động đổi code.

## Phân loại: {'CPU_FIX_REPRODUCED': 12, 'NOT_INDEPENDENTLY_VERIFIED': 76, 'PARTIAL_CPU_FIX': 11}

Nguồn nguyên văn: `ORIGINAL_AUDIT/` và các tệp kế hoạch 5 miền; bản này gắn từng phát hiện với source, khả năng tiếp cận, hướng sửa do auditor đề xuất và **giới hạn bằng chứng**.

## V385-W1-C01: Bản vá V385 `V2-C15` tính `idle_baseline` cả cho UAV đã bị preflight-retire (`0 J` radio), tạo thưởng ảo trợ cấp năng lượng TX/RX đồng đội và cộng sai telemetry trên world `failed`

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `BRAND_NEW_BUG`.
- **Vị trí tác giả chỉ ra:** scripts/gpu/train_one_hop_power_v365.py:260, 356-361`; `scripts/gpu/train_joint_radio_v345.py:72-90, 189-190`; `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:271-278, 302-316.
- **Phương án trong ZIP gốc:** ### [V385-W1-C01] & [V385-W1-C09] & [V385-W1-C12] Tách `one_hop_step_accounting_v386.py`: Kẹp `idle_baseline` per-UAV, Kẹp `radio_listen_energy_j` & Dùng `step_radio_energy_j`, Chuẩn hóa `rf_power_caps_v386` - **Phân giải A vs. B**: - Hợp nhất điểm mạnh nhất của cả hai: (1) kẹp `net.radio_listen_energy_j[e, u] = listen_j * (actual / joules)` ngay trong kernel `radio_energy_v383.py` (**Fix A**), (2) tính `exempt_u = min(actual_u, nominal_u)` theo **từng UAV** để triệt tiêu 100% trợ cấp chéo ngay cả khi `energy_full_step_preflight=False` (**Fix A**), (3) hàm `compute_funded_idle_baseline_v386` trả tuple `(idle_baseline, exempt_valid)` tách rõ world `failed == 0` (**Fix B**), và (4) gom `rf_power_caps_v386` dùng chung cho `C05` và `C12` (**Fix A**). - Giảm `scripts/gpu/train_one_hop_power_v365.py` từ **500 → ~452 LOC**. - **Bản vá hợp nhất (Kernel Diff + Module Mới + Trainer Diffs)**: [code proposal exists inside original V385 audit ZIP] [code proposal exists inside original V385 audit ZIP] [code proposal exists inside original V385 audi.
- **Trạng thái kiểm chứng V386:** `CPU_FIX_REPRODUCED`.
- **Đã sửa/đã làm:** Funded-only IDLE exemption; exclude preflight retirees and no-listen worlds.
- **Bằng chứng:** 005_W1_C01_initial.log;007_W4_C02_actual_learning_smoke.log.
- **Chưa đóng vì:** .

## V385-W1-C02: Phán quyết dứt khoát về `V3-C24`: `compute_channel_gain_v67` bản Warp thực sự vi phạm đối xứng điện từ (`gain[i,j] != gain[j,i]`) dưới FP32 và `FINAL_REPORT` mâu thuẫn với CSV

- **V385 auditor:** HIGH, SHARED_CORE, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:192-226`; `research/zhang_xue/src/zhang_xue/gpu/kernels/rect_geometry_v234.py:12-75`; `research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py:66-86`; `tests/test_v385_wave1_red.py:34-55`; `docs/v385_cpu_reverification/FINAL_REPORT_V385_CPU_20261210.md:33, 40`; `docs/v385_cpu_reverification/116_ISSUE_V385_INDEPENDENT_ADJUDICATION.csv` (dòng `V382-V3-C24`).
- **Phương án trong ZIP gốc:** ### [V385-W1-C02] Khôi phục Đối xứng Điện từ 0-ULP (`V3-C24`) bằng Chuẩn hóa Thứ tự Từ điển `(x, y, z)` - **Phân giải A vs. B**: Chọn chuẩn hóa thứ tự từ điển tọa độ `(x, y, z)` của **Fix A** cho cả 3 file (`phy_v67.py`, `rect_geometry_v234.py`, `roof_diffraction_v250.py`) thay vì chỉ so chỉ số `i < j` ở `phy_v67.py` (Fix B), giúp bảo đảm đối xứng bit-exact kể cả khi gọi trực tiếp các `@wp.func` hình học hoặc hoán đổi ID nút. Đồng thời đính chính nhãn `V382-V3-C24` trong `116_ISSUE_V385_INDEPENDENT_ADJUDICATION.csv` & `FINAL_REPORT_V385_CPU_20261210.md` thành `FIX_REPRODUCED_CPU`. - **Bản vá hợp nhất (V385 Unified Diff)**: [code proposal exists inside original V385 audit ZIP] [code proposal exists inside original V385 audit ZIP] [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `CPU_FIX_REPRODUCED`.
- **Đã sửa/đã làm:** RoOftop FP32 PHY ray sorted by canonical unordered endpoints, no change to A2A modes 0/1/2/4.
- **Bằng chứng:** 014_W3_C07_ROOF_RED.log;015_W3_C07_ROOF_GREEN.log;016_W3_C07_2048_WORLD_GREEN.log.
- **Chưa đóng vì:** .

## V385-W1-C03: Mục duy nhất `ALLEGATION_REFUTED_BY_CPU` (`V382-V2-C12`) bị gán sai nhãn sau khi đã âm thầm vá trong V383, để lại mã chết và vẫn sót sai lệch mục tiêu entropy khi `learn_power=True`

- **V385 auditor:** HIGH, SHARED_CORE, `INCOMPLETE_V385_FIX`.
- **Vị trí tác giả chỉ ra:** uav_network/algorithms/masac/learner.py:382-387`; `tests/test_v383_masac_entropy_target.py:6-18`; `docs/v385_cpu_reverification/116_ISSUE_V385_INDEPENDENT_ADJUDICATION.csv` (dòng `V382-V2-C12`).
- **Phương án trong ZIP gốc:** ### [V385-W1-C03] Xóa Mã Chết & Khôi phục Đúng Mục tiêu Entropy Liên tục của MASAC (`V2-C12`) - **Phân giải A vs. B**: Chọn công thức của **Fix A**: mặc định tính `per_dim = target / continuous_dim`, nhưng khi `learn_power=True` và người dùng giữ nguyên giá trị mặc định 2D `target_continuous_entropy == -motion_dim` (`-2.0`), đặt `per_dim = -1.0`. Nhờ đó: (1) ở cấu hình mặc định: `SILENT` (`P=1`) cho đúng `-2.0` và `TX` (`P=0`) cho đúng `-3.0`; (2) khi người dùng truyền tường minh `-3.0` hay `-4.5` cho 3 chiều thì không bị nhân phóng đại sai thành `-4.5` / `-6.75` như công thức chia `motion_dim` của Fix B. Đồng thời đính chính nhãn `V382-V2-C12` trong CSV thành `FIX_REPRODUCED_CPU`. - **Bản vá hợp nhất (V385 Unified Diff)**: [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W1-C04: Module mới `one_hop_episode_metrics_v383.py` chia `mean_target_coverage` cho tổng số episode gồm cả episode `targets == 0` (`None`)

- **V385 auditor:** MEDIUM, ACTIVE_NEIGHBOR82, `BRAND_NEW_BUG`.
- **Vị trí tác giả chỉ ra:** scripts/gpu/one_hop_episode_metrics_v383.py:13-39.
- **Phương án trong ZIP gốc:** ### [V385-W1-C04] Tách mẫu số `counts[key]` theo từng khóa trong `one_hop_episode_metrics_v383.py` - **Phân giải A vs. B**: Đồng thuận 100%; giữ tương thích ngược checkpoint V385 cũ thiếu khóa `counts` và luôn xuất đủ 5 khóa `mean_*` (trả `None` khi mẫu số bằng `0`). - **Bản vá hợp nhất (V385 Unified Diff)**: [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `CPU_FIX_REPRODUCED`.
- **Đã sửa/đã làm:** Coverage denominator changed to count of episodes with defined coverage.
- **Bằng chứng:** 010_W5_COVERAGE_RED.log;011_W5_COVERAGE_GREEN.log.
- **Chưa đóng vì:** .

## V385-W1-C05: Bản vá `V5-C06` dùng chung trần `max_learned_power_w` cho cả `prior_hello` và `prior_data` (kẹp bão hòa khi `fixed_hello_w_override > max_learned_power_w`) và bỏ sót `run_joint_radio_cpu_v345`

- **V385 auditor:** MEDIUM, ACTIVE_NEIGHBOR82, `INCOMPLETE_V385_FIX`.
- **Vị trí tác giả chỉ ra:** scripts/gpu/train_joint_radio_v345.py:30-49, 130, 174`; `scripts/gpu/train_one_hop_power_v365.py:188, 203, 319`; `scripts/gpu/one_hop_cli_v383.py:103-104.
- **Phương án trong ZIP gốc:** ### [V385-W1-C05] Tách trần chuẩn hóa `max_hello_power_w` / `max_data_power_w` trong `_obs95` & `hop_observation95_v365` - **Phân giải A vs. B**: Kiểm chứng `train_joint_radio_v345.py:117` xác nhận `model.max_learned_power_w` tồn tại → chọn **Fix B** (`max_power_w=model.max_learned_power_w` thay vì hardcode `.5`), đồng thời truyền `(h_cap, d_cap)` từ `rf_power_caps_v386(...)` tại `train_one_hop_power_v365.py:188, 203, 319`. - **Bản vá hợp nhất (V385 Unified Diff)**: [code proposal exists inside original V385 audit ZIP] [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W1-C06: Điểm mù hệ thống trong bộ 61 file test mới (`test_v383/384/385_*.py`) và biên an toàn 0 dòng ở `train_one_hop_power_v365.py`

- **V385 auditor:** MEDIUM, SHARED_CORE, `BRAND_NEW_BUG`.
- **Vị trí tác giả chỉ ra:** tests/test_v385_wave1_red.py:34-55`; `tests/test_v383_masac_entropy_target.py:6-18`; `tests/test_v383_actual_radio_debit.py:5-20`; `tests/test_v383_preflight_snapshot.py:19-32`; `tests/test_v384_data_mule_topk.py:8-33`; `tests/test_v384_rx_union_energy.py`; `tests/test_v383_episode_snapshot.py`; `tests/test_v383_owned_module_sizes.py`; `scripts/gpu/train_one_hop_power_v365.py` (đúng `500/500` dòng).
- **Phương án trong ZIP gốc:** ### [V385-W1-C06] Vá 8 Điểm mù Kiểm thử, Cập nhật `test_v383_owned_module_sizes.py` & Đính chính Hồ sơ Kiểm toán 1. **Giám sát `<= 500 LOC`**: thêm `scripts/gpu/one_hop_step_accounting_v386.py` vào `tests/test_v383_owned_module_sizes.py`: [code proposal exists inside original V385 audit ZIP] 2. **Nâng cấp 7 file test có điểm mù** (thay test ngẫu nhiên/nông bằng kiểm chứng biên thực chất): - `tests/test_v385_wave1_red.py`: thêm phản ví dụ FP32 hình trụ, hình hộp chữ nhật 1-ULP và nhiễu xạ mái `|dx| < 1e-6` (`C02`). - `tests/test_v383_masac_entropy_target.py`: bổ sung ma trận `learn_power=True` tại `P(SILENT) ∈ {0.0, 0.5, 1.0}` và custom `target_continuous_entropy=-3.0` (`C03`). - `tests/test_v383_actual_radio_debit.py`: bổ sung tắt 1/2 hoặc 2/2 cờ power control với `ack_power_w=0.5 W` + khung vắt ngang biên step (`C07`) và cạn pin ở pha debit (`C09`). - `tests/test_v383_preflight_snapshot.py`: bổ sung 1 UAV preflight-retire + 5 UAV sống + 1 world `failed=1` (`C01`). - `tests/test_v384_data_mule_topk.py`: bổ sung `own=0, peer=80 -> 62 p.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W1-C07: `debit_actual_radio_v383` nuốt trọn HELLO/DATA airtime vào `ack_us` và tính sai năng lượng PA theo `ack_tx_power_w` khi tắt một trong hai cờ power control

- **V385 auditor:** CRITICAL, SHARED_CORE, `BRAND_NEW_BUG`.
- **Vị trí tác giả chỉ ra:** research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:25-37`; `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:78-86`; `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:151, 302-308.
- **Phương án trong ZIP gốc:** ### [V385-W1-C07] Tách phân loại `hello/data_tx_airtime_us` khỏi cờ power control trong `event_finish_v383.py` VÀ `events_v67.py` - **Phân giải A vs. B**: Cả A và B cùng sửa `event_finish_v383.py:72-86`, nhưng đối chiếu trực tiếp mã nguồn V385 phát hiện `events_v67.py:151-158` (trừ `carry_us` đầu bước) và `421-428` (cộng `carry_us` cuối bước) **cũng** bị khóa bởi `dims.data_power_control != 0` / `dims.hello_power_control != 0`. Phải vá đồng thời cả 2 file để không gây âm `ack_us` khi khung phát vắt ngang ranh giới bước 1 giây. - **Tác động LOC**: `events_v67.py` tăng `480 → 484 LOC` (`<= 500 LOC`). - **Bản vá hợp nhất (V385 Unified Diff)**: [code proposal exists inside original V385 audit ZIP] [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `CPU_FIX_REPRODUCED`.
- **Đã sửa/đã làm:** HELLO and DATA frame airtime classification independent of learned-power flags.
- **Bằng chứng:** 001_W1_C07_RED.log;002_W1_C07_GREEN.log;024_W1_C07_E2E_CLASSIFICATION_GREEN.log.
- **Chưa đóng vì:** .

## V385-W1-C08: Bản vá `V3-C03` (`inject_v67.py`) cắt 75.8% dung lượng gói Data Mule (chỉ gửi 15/62 ô) khi UAV chuyển tiếp có `own_eligible = 0, peer_eligible > 62`

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `NEW_REGRESSION`.
- **Vị trí tác giả chỉ ra:** research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:482-489.
- **Phương án trong ZIP gốc:** ### [V385-W1-C08] Khôi phục 100% Dung lượng Gói Data Mule (`62/62` ô) với thuật toán Work-Conserving dừng sớm - **Phân giải A vs. B**: Chọn thuật toán **Fix A** — đếm `peer_avail` dừng sớm tại `peer_quota = max(1, K // 4) = 15` (nhanh hơn ~160× so với quét toàn bộ `n_uav * num_cells` của Fix B), sau đó đóng `own` tối đa `K - peer_avail` và `peer` tối đa `K - cnt`. Đã kiểm chứng `tests/test_v384_data_mule_topk.py` bất biến với thứ tự index. - **Bản vá hợp nhất (V385 Unified Diff)**: [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W1-C09: `train_one_hop_power_v365.py` tính `propulsion_j` bằng năng lượng radio chưa kẹp thay vì `step_radio_energy_j`, gây âm và crash `RuntimeError` khi cạn pin trong pha debit radio

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `INCOMPLETE_V385_FIX`.
- **Vị trí tác giả chỉ ra:** scripts/gpu/train_one_hop_power_v365.py:287-307`; `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:44-53.
- **Phương án trong ZIP gốc:** ### [V385-W1-C01] & [V385-W1-C09] & [V385-W1-C12] Tách `one_hop_step_accounting_v386.py`: Kẹp `idle_baseline` per-UAV, Kẹp `radio_listen_energy_j` & Dùng `step_radio_energy_j`, Chuẩn hóa `rf_power_caps_v386` - **Phân giải A vs. B**: - Hợp nhất điểm mạnh nhất của cả hai: (1) kẹp `net.radio_listen_energy_j[e, u] = listen_j * (actual / joules)` ngay trong kernel `radio_energy_v383.py` (**Fix A**), (2) tính `exempt_u = min(actual_u, nominal_u)` theo **từng UAV** để triệt tiêu 100% trợ cấp chéo ngay cả khi `energy_full_step_preflight=False` (**Fix A**), (3) hàm `compute_funded_idle_baseline_v386` trả tuple `(idle_baseline, exempt_valid)` tách rõ world `failed == 0` (**Fix B**), và (4) gom `rf_power_caps_v386` dùng chung cho `C05` và `C12` (**Fix A**). - Giảm `scripts/gpu/train_one_hop_power_v365.py` từ **500 → ~452 LOC**. - **Bản vá hợp nhất (Kernel Diff + Module Mới + Trainer Diffs)**: [code proposal exists inside original V385 audit ZIP] [code proposal exists inside original V385 audit ZIP] [code proposal exists inside original V385 audi.
- **Trạng thái kiểm chứng V386:** `PARTIAL_CPU_FIX`.
- **Đã sửa/đã làm:** Trainer uses funded radio per UAV and no virtual negative propulsion; not claiming every legacy energy branch.
- **Bằng chứng:** 003_W4_C02_RED.log;004_W4_C02_GREEN.log;007_W4_C02_actual_learning_smoke.log.
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W1-C10: Bản vá `V1-C03`/`V5-C15` (`metrics_v313.py:76`) tắt hoàn toàn kiểm tra `dsdv_control_lost > 0` trên Neighbor82 mà không đánh dấu `valid = False`

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `INCOMPLETE_V385_FIX`.
- **Vị trí tác giả chỉ ra:** research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:74-77, 121.
- **Phương án trong ZIP gốc:** ### [V385-W1-C10] & [V385-W1-C11] Kiểm tra Toàn bộ `v383_control_lost_total + dsdv_control_lost` & Đánh dấu Invalid Cho Neighbor82 trong `metrics_v313.py` - **Phân giải xung đột lớn A vs. B**: Kiểm chứng `tests/test_v383_neighbor_metric_validity.py:16-22` trên V385 xác nhận test bắt buộc `read_neighbor82_production_metrics_v381` **không được ném ngoại lệ** khi `dsdv_control_lost = 1` trên Neighbor82 (bản vá ném `RuntimeError` trên Neighbor82 của Fix B sẽ làm đỏ test này!). **Chọn Fix A**: - Tính `total_control_lost = historical_control_lost + control_lost` (đóng `C11`). - Với `net.routing_profile == 'dsdv'`: giữ `raise RuntimeError(...)` khi `np.any(total_control_lost > 0)`. - Với `neighbor82`: không crash; gắn `control_fifo_overflow = True`, `control_fifo_valid = False` và cộng các world có `control_lost > 0` (cả lịch sử lẫn hiện tại) vào `completed_invalid` / `all_invalid` để tự động vô hiệu hóa (`None`) các chỉ số PDR/delay (đóng `C10`). - **Bản vá hợp nhất (V385 Unified Diff)**: [code proposal exists inside original V385 audit ZIP.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W1-C11: `metrics_v313.py:76` bỏ sót kiểm tra `v383_control_lost_total` từ các episode đã hoàn tất trước khi reset

- **V385 auditor:** MEDIUM, ACTIVE_NEIGHBOR82, `INCOMPLETE_V385_FIX`.
- **Vị trí tác giả chỉ ra:** research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:74-77, 121`; `research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:37-38.
- **Phương án trong ZIP gốc:** ### [V385-W1-C10] & [V385-W1-C11] Kiểm tra Toàn bộ `v383_control_lost_total + dsdv_control_lost` & Đánh dấu Invalid Cho Neighbor82 trong `metrics_v313.py` - **Phân giải xung đột lớn A vs. B**: Kiểm chứng `tests/test_v383_neighbor_metric_validity.py:16-22` trên V385 xác nhận test bắt buộc `read_neighbor82_production_metrics_v381` **không được ném ngoại lệ** khi `dsdv_control_lost = 1` trên Neighbor82 (bản vá ném `RuntimeError` trên Neighbor82 của Fix B sẽ làm đỏ test này!). **Chọn Fix A**: - Tính `total_control_lost = historical_control_lost + control_lost` (đóng `C11`). - Với `net.routing_profile == 'dsdv'`: giữ `raise RuntimeError(...)` khi `np.any(total_control_lost > 0)`. - Với `neighbor82`: không crash; gắn `control_fifo_overflow = True`, `control_fifo_valid = False` và cộng các world có `control_lost > 0` (cả lịch sử lẫn hiện tại) vào `completed_invalid` / `all_invalid` để tự động vô hiệu hóa (`None`) các chỉ số PDR/delay (đóng `C10`). - **Bản vá hợp nhất (V385 Unified Diff)**: [code proposal exists inside original V385 audit ZIP.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W1-C12: Hồi quy guard trần công suất DATA trong `train_one_hop_power_v365.py:264-265` làm crash `fixed_100mw` khi `max_learned_power_w < 0.1`

- **V385 auditor:** MEDIUM, ACTIVE_NEIGHBOR82, `NEW_REGRESSION`.
- **Vị trí tác giả chỉ ra:** scripts/gpu/train_one_hop_power_v365.py:141-144, 241-244, 264-265.
- **Phương án trong ZIP gốc:** ### [V385-W1-C01] & [V385-W1-C09] & [V385-W1-C12] Tách `one_hop_step_accounting_v386.py`: Kẹp `idle_baseline` per-UAV, Kẹp `radio_listen_energy_j` & Dùng `step_radio_energy_j`, Chuẩn hóa `rf_power_caps_v386` - **Phân giải A vs. B**: - Hợp nhất điểm mạnh nhất của cả hai: (1) kẹp `net.radio_listen_energy_j[e, u] = listen_j * (actual / joules)` ngay trong kernel `radio_energy_v383.py` (**Fix A**), (2) tính `exempt_u = min(actual_u, nominal_u)` theo **từng UAV** để triệt tiêu 100% trợ cấp chéo ngay cả khi `energy_full_step_preflight=False` (**Fix A**), (3) hàm `compute_funded_idle_baseline_v386` trả tuple `(idle_baseline, exempt_valid)` tách rõ world `failed == 0` (**Fix B**), và (4) gom `rf_power_caps_v386` dùng chung cho `C05` và `C12` (**Fix A**). - Giảm `scripts/gpu/train_one_hop_power_v365.py` từ **500 → ~452 LOC**. - **Bản vá hợp nhất (Kernel Diff + Module Mới + Trainer Diffs)**: [code proposal exists inside original V385 audit ZIP] [code proposal exists inside original V385 audit ZIP] [code proposal exists inside original V385 audi.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W1-C13: Module tách mới `source_overlap_v383.py` thiếu điều kiện bảo vệ `s.radio_alive[e, other] == 0` khi tính nhiễu RF và thời gian bận RX union

- **V385 auditor:** MEDIUM, ACTIVE_NEIGHBOR82, `BRAND_NEW_BUG`.
- **Vị trí tác giả chỉ ra:** research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:26-38, 71-95` (đối chiếu `mac_v67.py:51, 143`).
- **Phương án trong ZIP gốc:** ### [V385-W1-C13] Chốt `s.radio_alive[e, other/target] == 0` đủ 4 vòng lặp trong `source_overlap_v383.py` - **Phân giải A vs. B**: Chọn bản vá đầy đủ 4 điểm của **Fix B** (bảo vệ cả `target` lẫn `other` ở `_accumulate_rf_v383` và `_source_overlap_energy_v384`, khớp 100% với `mac_v67.py:51, 143`). - **Bản vá hợp nhất (V385 Unified Diff)**: [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W1-C14: Bản vá `V1-C09` không chặn `legacy_ls >= steps` (gây 0 cập nhật âm thầm) và `v380_neighbor82_schema.py` thiếu kiểm tra sớm `batch_size > envs * steps`

- **V385 auditor:** MEDIUM, ACTIVE_NEIGHBOR82, `INCOMPLETE_V385_FIX`.
- **Vị trí tác giả chỉ ra:** scripts/gpu/train_one_hop_power_v365.py:112-130`; `scripts/gpu/train_joint_radio_v345.py:101-111`; `scripts/gpu/v380_neighbor82_schema.py:52-60.
- **Phương án trong ZIP gốc:** ### [V385-W1-C14] Chặn `legacy_ls >= steps` & `batch_size > min(replay_capacity, envs * steps)` qua `warmup_units_v380.py` - **Phân giải A vs. B**: Cả A và B đồng thuận tuyệt đối (bỏ qua nhánh false positive `V385-W1-R01` vì `v380_neighbor82_schema.py:58-60` đã chặn `learning_starts_transitions > envs * steps`). Gom 1 hàm `validate_update_feasibility_v386` vào `warmup_units_v380.py` và gọi từ `v380_neighbor82_schema.py`, `train_one_hop_power_v365.py`, `train_joint_radio_v345.py` (giảm thêm 4 dòng ở `v365`). - **Bản vá hợp nhất (V385 Unified Diff)**: [code proposal exists inside original V385 audit ZIP] [code proposal exists inside original V385 audit ZIP] > Tại `train_one_hop_power_v365.py:114-130` và `train_joint_radio_v345.py:101-111`, thay 2 nhánh kiểm tra rời rạc bằng một lời gọi duy nhất `validate_update_feasibility_v386(...)`. ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W1-C15: `optimization.py` âm thầm vô hiệu hóa tham số `check_finite=False`, ép đồng bộ host-GPU vô điều kiện

- **V385 auditor:** MEDIUM, SHARED_CORE, `BRAND_NEW_BUG`.
- **Vị trí tác giả chỉ ra:** uav_network/algorithms/core/optimization.py:70-72, 100-108.
- **Phương án trong ZIP gốc:** ### [V385-W1-C15] Khôi phục đúng ngữ nghĩa `check_finite=False` trong `optimization.py` - **Phân giải A vs. B**: Đồng thuận 100%; giữ mặc định `check_finite=True`, chỉ gọi `torch.isfinite(...)` và truyền `error_if_nonfinite=bool(check_finite)` khi `check_finite` bật. - **Bản vá hợp nhất (V385 Unified Diff)**: [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W1-C16: Bản vá `V2-C10` trong `canonical_continuous.py` tắt `requires_grad_(False)` trên critics nhưng không bọc `try...finally`

- **V385 auditor:** MEDIUM, LEGACY, `INCOMPLETE_V385_FIX`.
- **Vị trí tác giả chỉ ra:** uav_network/algorithms/baselines/canonical_continuous.py:251-261, 433-447.
- **Phương án trong ZIP gốc:** ### [V385-W1-C16] Bọc `try...finally` khôi phục `requires_grad_(True)` trong `canonical_continuous.py` - **Phân giải A vs. B**: Đồng thuận 100% cho cả `CanonicalContinuousMATD3` (dòng 251–261) và `CanonicalContinuousMASAC` (dòng 433–447). - **Bản vá hợp nhất (V385 Unified Diff)**: [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Legacy/optional branch has no isolated regression in V386; untested changes may break frozen parity and baseline..

## V385-W1-C17: Bản vá `V3-C18` (`mac_storage_v383.py:78-100`) chỉ kích hoạt nhường chỗ `PKT_E2E_ACK` trên Neighbor82 và để nguyên `pdr_gcs_admitted` của gói DATA bị đẩy

- **V385 auditor:** LOW, ACTIVE_NEIGHBOR82, `INCOMPLETE_V385_FIX`.
- **Vị trí tác giả chỉ ra:** research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:78-100.
- **Phương án trong ZIP gốc:** ### [V385-W1-C17] Mở rộng nhường chỗ `PKT_E2E_ACK` cho DSDV (`route_mode == 2`) mà không phá `NetworkBuffersV67` ABI - **Phân giải A vs. B**: Chọn **Fix B** — đổi `dims.neighbor82_v377 != 0` thành `dims.route_mode == 2` (bao phủ cả Neighbor82 và DSDV, giữ nguyên legacy `route_mode != 2`), giữ nguyên `NetworkBuffersV67` & checkpoint ABI, và giữ `pdr_gcs_admitted` đơn điệu (`>= pdr_gcs_offered >= pdr_gcs_received`) với `stats_drop` ghi nhận real eviction. - **Bản vá hợp nhất (V385 Unified Diff)**: [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `PARTIAL_CPU_FIX`.
- **Đã sửa/đã làm:** Neighbor82 ACK eviction now invalidates pending; PDR offer loss deliberately stays counted; full routing audit open.
- **Bằng chứng:** 008_W3_C01_RED.log;009_W3_C01_GREEN.log.
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W2-C01: `mean_target_coverage` chia sai mẫu số `n = state['episodes']` khi có episode `targets == 0` và gây trôi lược đồ (schema drift)

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `NEW_REGRESSION`.
- **Vị trí tác giả chỉ ra:** scripts/gpu/one_hop_episode_metrics_v383.py:19, 23-26, 34-39.
- **Phương án trong ZIP gốc:** ### `V385-W2-C01` — Sai mẫu số `mean_target_coverage` khi có episode `targets == 0` - **File:** `scripts/gpu/one_hop_episode_metrics_v383.py` (L5–39) - **So sánh A vs. B:** - **Fix A:** Bám sát đúng tên hàm/key thực tế trong V385 (`new_episode_state`, `capture_completed_episodes`, `episode_summary`, `METRIC_KEYS = ('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage')`), thêm `counts: dict[str, int]` trong `state` và chia từng key theo `counts[key]` (có fallback `state.get('counts', {}).get(key, n)` cho checkpoint cũ). - **Fix B:** Đoán nhầm tên hàm (`init_episode_metrics_state`) và tên metric (`offered/delivered/pdr`), không khớp mã nguồn V385. - **Quyết định hợp nhất:** **Chọn Fix A 100%**, bổ sung thêm trường `target_coverage_episodes` trong `episode_summary` để báo cáo rõ số episode hợp lệ có `targets > 0`. - **Bản vá chuẩn (`scripts/gpu/one_hop_episode_metrics_v383.py`):** [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `CPU_FIX_REPRODUCED`.
- **Đã sửa/đã làm:** Distinct per-key episode metric observation counts; checkpoint state retains counts.
- **Bằng chứng:** 010_W5_COVERAGE_RED.log;011_W5_COVERAGE_GREEN.log;012_W5_COVERAGE_checkpoint_GREEN.log.
- **Chưa đóng vì:** .

## V385-W2-C02: `read_neighbor82_gcs_metrics_v381` đọc sau `world.auto_reset_gpu()` làm mất sạch bộ đếm per-episode của các world vừa terminal

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `BRAND_NEW_BUG`.
- **Vị trí tác giả chỉ ra:** scripts/gpu/train_one_hop_power_v365.py:395-400, 465-469`; `research/zhang_xue/src/zhang_xue/gpu/metrics_v312.py:22-73.
- **Phương án trong ZIP gốc:** ### `V385-W2-C02` — `neighbor82_gcs_metrics` bị xóa trắng bởi `auto_reset_gpu()` ở bước cuối - **File:** `scripts/gpu/train_one_hop_power_v365.py` (L394–401, L465–469) - **Lưu ý loại trừ Partial FP (`W2-A-02`):** Tuyệt đối KHÔNG thay đổi `neighbor82_production_metrics` (`metrics_v313.py`) vì mảng `prod_*` không bị xóa khi reset; chỉ snapshot `neighbor82_gcs_metrics` (`metrics_v312.py`). - **So sánh A vs. B:** Cả hai đồng thuận hoàn toàn: khi `neighbor82_v377` bật và `t + 1 == end_step`, phải chụp `read_neighbor82_gcs_metrics_v381(world.network)` **trước** `if bool(done.any()): world.auto_reset_gpu()`. - **Quyết định hợp nhất:** Dùng `snapshot_neighbor82_gcs_before_reset(world)` từ `one_hop_step_utils_v386.py` để giữ `train_one_hop_power_v365.py <= 500 LOC`. - **Bản vá chuẩn (`scripts/gpu/train_one_hop_power_v365.py`):** [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `PARTIAL_CPU_FIX`.
- **Đã sửa/đã làm:** Coverage checkpoint counts corrected; post-reset neighbor metrics still not independently audited.
- **Bằng chứng:** 011_W5_COVERAGE_GREEN.log;012_W5_COVERAGE_checkpoint_GREEN.log.
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W2-C03: Trừ `idle_baseline` theo tổng cả đội bằng mask `active` đầu bước tạo thưởng ảo khi UAV chết giữa bước và miễn phí TX khi `idle_power_w > 0.625 W`

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `INCOMPLETE_V385_FIX`.
- **Vị trí tác giả chỉ ra:** scripts/gpu/train_one_hop_power_v365.py:260, 354-361`; `scripts/gpu/train_joint_radio_v345.py:66, 72-90.
- **Phương án trong ZIP gốc:** ### `V385-W2-C03` — Miễn trừ năng lượng idle ở mức world cho phép UAV nhàn rỗi che giấu TX/RX của UAV khác - **File:** `scripts/gpu/train_one_hop_power_v365.py` (L355–361), `scripts/gpu/train_joint_radio_v345.py` (L58–90) - **So sánh A vs. B:** Đồng thuận 100% công thức per-UAV: $$E_{\text{avoid}}[e] = \sum_{u=0}^{5} \Big( E_{\text{tx}}[e, u] + \max\big(0,\, E_{\text{listen}}[e, u] - \mathbf{1}[\text{active\_pre}[e,u]] P_{\text{idle}} \Delta t\big) \Big)$$ Fix A tính thêm $E_{\text{exempt}}[e, u] = \min(E_{\text{listen}}[e, u], \mathbf{1}[\text{active\_pre}[e,u]] P_{\text{idle}} \Delta t)$ để báo cáo `radio_idle_baseline_exempt_j` chính xác (không vượt quá năng lượng listen thực đo). - **Quyết định hợp nhất:** Chọn Fix A, gọi `per_world_avoidable_radio_energy_v386(world, active, idle_power_w=idle_power_w)` từ `one_hop_step_utils_v386.py`. Truyền `avoidable_j` trực tiếp vào `_reward_from_novel_gcs_evidence_v362(..., radio_idle_baseline_j=None)` (giữ tham số `radio_idle_baseline_j=None` backward-compatible cho các caller/test cũ). - **B.
- **Trạng thái kiểm chứng V386:** `CPU_FIX_REPRODUCED`.
- **Đã sửa/đã làm:** IDLE discount only funded listened RF; exclusion for retired/failed worlds.
- **Bằng chứng:** 005_W1_C01_initial.log;007_W4_C02_actual_learning_smoke.log.
- **Chưa đóng vì:** .

## V385-W2-C04: Pha loãng `mean_p_hello_w`/`mean_p_data_w` bởi UAV chết, quên nhân `dt_s` trong `active_uav_seconds`, và trễ 1 bước `prior_hello`/`prior_data`

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `INCOMPLETE_V385_FIX`.
- **Vị trí tác giả chỉ ra:** scripts/gpu/train_one_hop_power_v365.py:260-269, 318-319, 401-402, 455-456.
- **Phương án trong ZIP gốc:** ### `V385-W2-C04` — Lệch thống kê công suất trung bình, sai đơn vị `active_uav_seconds`, và rò rỉ `prior_hello/prior_data` của UAV chết - **File:** `scripts/gpu/train_one_hop_power_v365.py` (L150–175, L295–350, L401–409, L455–456) - **So sánh A vs. B:** - Đồng thuận: (1) chỉ cộng `power_hello_sum`/`power_data_sum` trên UAV sống (`active`), chia cho `active_uav_steps` thay vì `envs * 6 * end_step`; (2) `active_uav_seconds += float(active_count) * float(world.params.dt_s)`; (3) cập nhật `prior_hello/prior_data` dựa trên `battery_post > 0` (chết trong bước này). - **Ưu điểm của A:** Cập nhật cả `next_obs` bằng `prior_hello_next/prior_data_next` (sau bước) và lưu `active_uav_steps` vào `sum_fields` (tự động được checkpoint lưu/phục hồi, không bị mất khi resume!). - **Quyết định hợp nhất:** Chọn Fix A + dùng `next_prior_powers_v386` từ `one_hop_step_utils_v386.py`. - **Bản vá chuẩn (`scripts/gpu/train_one_hop_power_v365.py`):** [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W2-C05: Chuỗi lỗi độ bền & tính tái lập trong `one_hop_checkpoint_v383.py` (crash đa GPU, thiếu `isfinite`, thiếu `random.seed`, kiểm tra khóa Warp mong manh)

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `BRAND_NEW_BUG`.
- **Vị trí tác giả chỉ ra:** scripts/gpu/one_hop_checkpoint_v383.py:21-24, 37-42, 47-58, 66-87`; `scripts/gpu/train_one_hop_power_v365.py:131-132, 186-197.
- **Phương án trong ZIP gốc:** ### `V385-W2-C05` — Checkpoint Active Neighbor82 thiếu atomic write, không kiểm tra NaN/Inf, lỗi CUDA multi-GPU RNG và thiếu `random` seed - **File:** `scripts/gpu/one_hop_checkpoint_v383.py` (L1–87), `scripts/gpu/train_one_hop_power_v365.py` (khởi tạo `random.seed(seed)`) - **So sánh A vs. B:** - Cả hai đều sửa: kiểm tra `torch.isfinite(p).all()` trước khi lưu, ghi file tạm `.tmp` + `fsync` + `os.replace`, dùng single-device CUDA RNG, đồng bộ Python `random`, và cho phép Warp lazy-array keys tồn tại thêm trên world đích khi resume. - **Kết hợp:** Dùng `capture_rng_state` / `restore_rng_state` từ `rng_state_v386.py` (của A) kèm fallback `torch_cuda_all` (của B) và thêm hàm nhẹ `peek_checkpoint_next_step(path)` phục vụ `V385-W2-C12`. - **Bản vá chuẩn (`scripts/gpu/one_hop_checkpoint_v383.py`):** [code proposal exists inside original V385 audit ZIP] - Trong `save_one_hop_checkpoint`: gọi `_assert_model_finite(model)`, lưu `rng=capture_rng_state(device=model.device)` (cộng `progress['rng_state']`), và ghi bằng `_atomic_torch_save(payload.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W2-C06: `MASAC` không mask UAV chết trong `_sample()` / `update_actor()` và để `log_alpha` không kẹp biên

- **V385 auditor:** HIGH, SHARED_CORE, `INCOMPLETE_V385_FIX`.
- **Vị trí tác giả chỉ ra:** uav_network/algorithms/masac/learner.py:54-55, 91-109, 281-298, 378-396, 411-434.
- **Phương án trong ZIP gốc:** ### `V385-W2-C06` — `MASAC` không mask UAV đã chết trong `_sample()` / `update_actor()` và thiếu clamp `log_alpha` - **File:** `uav_network/algorithms/masac/learner.py` - **So sánh A vs. B:** - Đồng thuận hoàn toàn về việc ép UAV chết sang `SILENT` + `log_prob = 0` trong `_sample()`, và tính trung bình actor loss + entropy (`hc`, `hd`, `tc`, `td`) bằng `masked_mean(..., active)` trong `update_actor()`. - **Khác biệt ở biên clamp `log_alpha`:** Fix A dùng `[-10.0, 5.0]` (`alpha` trong $[4.5 \times 10^{-5}, 148.4]$ — an toàn tuyệt đối dưới FP16 autocast); Fix B dùng `[-20.0, 10.0]` (`exp(10) ≈ 22026`, gần ngưỡng tràn FP16 `65504` khi nhân với Q-value/entropy). - **Quyết định hợp nhất:** **Chọn clamp của Fix A `[-10.0, 5.0]`**, sử dụng `masked_mean` và `force_dead_discrete_silent` từ `learner_update_utils_v386.py`, và **bỏ qua hoàn toàn bước cập nhật actor + alpha** nếu `not bool(active.any())` (trả về metric không tăng counter). - **Bản vá chuẩn (`uav_network/algorithms/masac/learner.py`):** [code proposal exists inside original V385 au.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W2-C07: `RolloutBatchNorm1d` cập nhật thống kê BN nhiều lần mỗi bước `update_actor` và Polyak `lerp_` gây trễ EMA bậc hai

- **V385 auditor:** HIGH, SHARED_CORE, `NEW_REGRESSION`.
- **Vị trí tác giả chỉ ra:** uav_network/algorithms/matd3/learner.py:337-350, 420-450`; `uav_network/algorithms/core/models.py:14-27.
- **Phương án trong ZIP gốc:** ### `V385-W2-C07` — Ô nhiễm thống kê `BatchNorm` trên lượt phụ của Actor và độ trễ double-EMA 15.86× ở Target BN buffers - **File:** `uav_network/algorithms/core/models.py`, `uav_network/algorithms/matd3/learner.py` (L335–355 & `update_targets()`) - **So sánh A vs. B:** - Cả hai đều sửa hai gốc rễ: 1. Đóng băng BN running stats trong các lượt forward phụ (`_actor_output_regularization`, `pre_tanh_penalty`) để `running_mean`/`running_var` chỉ cập nhật đúng 1 lần/bước trên lượt forward chính của actor. 2. Trong `update_targets()` / `soft_update`: đối với non-parameter buffers (`running_mean`, `running_var`, `num_batches_tracked`) của BatchNorm, dùng `target_buf.copy_(source_buf)` thay vì Polyak `lerp_(source_buf, tau)` (loại bỏ triệt để hiện tượng double-EMA làm trễ phân phối thống kê tới 15.86×). - **Chọn kiến trúc:** Dùng `with freeze_bn_stats(self.actors):` (Fix A, nằm trong `learner_update_utils_v386.py`) thay vì sửa chữ ký `forward_raw` (Fix B), giữ `matd3/learner.py` gọn nhẹ `<= 476 LOC` và không làm gãy bất kỳ caller nào gọi `Det.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W2-C08: Bộ baseline `VanillaMATD3` / `VanillaMASAC` / `GPUHybridReplayBuffer` chưa đồng bộ các bản vá V383/V385

- **V385 auditor:** MEDIUM, LEGACY, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** uav_network/algorithms/baselines/vanilla.py:94-103, 123-131, 174-189, 297-354`; `uav_network/algorithms/baselines/vanilla_masac.py:46-78, 128, 137-198.
- **Phương án trong ZIP gốc:** ### `V385-W2-C08` & `V385-W2-C09` — Pipeline Legacy `train_joint_radio_v345.py` tính sai idle baseline mức world và rò rỉ `prior_hello/prior_data` sau chết/reset - **File:** `scripts/gpu/train_joint_radio_v345.py` - **So sánh A vs. B:** Đồng thuận hoàn toàn — tái sử dụng trực tiếp hai hàm chuẩn của Wave 0 trong `scripts/gpu/one_hop_step_utils_v386.py`. - **Bản vá chuẩn (`scripts/gpu/train_joint_radio_v345.py`):** - **`C08`:** Thay `_frame_radio_energy_j_per_world(world)` + trừ `idle_baseline` mức world bằng `total_j, avoidable_j, _ = per_world_avoidable_radio_energy_v386(world, active_pre, idle_power_w=radio_idle_power_w)` và truyền `avoidable_j` vào `_reward_from_novel_gcs_evidence_v362(..., radio_idle_baseline_j=None)`. - **`C09`:** Sau `world.step()`, tính `active_post = torch.as_tensor(world.buffers['battery'].numpy() > 0.0, dtype=torch.bool)` và cập nhật `prior_hello, prior_data` bằng `next_prior_powers_v386(h, d, done, active_post, init_power_w=POWER_REF)` (cũng dùng `prior_hello_post, prior_data_post` cho `next_obs` trước khi r.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Legacy/optional branch has no isolated regression in V386; untested changes may break frozen parity and baseline..

## V385-W2-C09: Pipeline `train_joint_radio_v345.py` chưa nhận các bản vá V383/V385 (warmup RF=0.0, thiếu `radio_idle_baseline_j`, khóa `steps <= 1000`, replay list 4096)

- **V385 auditor:** MEDIUM, LEGACY, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** scripts/gpu/train_joint_radio_v345.py:105, 138-144, 156, 189-197, 261-262.
- **Phương án trong ZIP gốc:** ### `V385-W2-C08` & `V385-W2-C09` — Pipeline Legacy `train_joint_radio_v345.py` tính sai idle baseline mức world và rò rỉ `prior_hello/prior_data` sau chết/reset - **File:** `scripts/gpu/train_joint_radio_v345.py` - **So sánh A vs. B:** Đồng thuận hoàn toàn — tái sử dụng trực tiếp hai hàm chuẩn của Wave 0 trong `scripts/gpu/one_hop_step_utils_v386.py`. - **Bản vá chuẩn (`scripts/gpu/train_joint_radio_v345.py`):** - **`C08`:** Thay `_frame_radio_energy_j_per_world(world)` + trừ `idle_baseline` mức world bằng `total_j, avoidable_j, _ = per_world_avoidable_radio_energy_v386(world, active_pre, idle_power_w=radio_idle_power_w)` và truyền `avoidable_j` vào `_reward_from_novel_gcs_evidence_v362(..., radio_idle_baseline_j=None)`. - **`C09`:** Sau `world.step()`, tính `active_post = torch.as_tensor(world.buffers['battery'].numpy() > 0.0, dtype=torch.bool)` và cập nhật `prior_hello, prior_data` bằng `next_prior_powers_v386(h, d, done, active_post, init_power_w=POWER_REF)` (cũng dùng `prior_hello_post, prior_data_post` cho `next_obs` trước khi r.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Legacy/optional branch has no isolated regression in V386; untested changes may break frozen parity and baseline..

## V385-W2-C10: Lệch miền chuẩn hóa công suất `_normalize_prior_power_v385` giữa observation (`max_learned_power_w`) và critic action (`0.5 W`), kèm bão hòa `POWER_REF`

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `NEW_REGRESSION`.
- **Vị trí tác giả chỉ ra:** scripts/gpu/train_joint_radio_v345.py:30-40`; `scripts/gpu/train_one_hop_power_v365.py:71, 150, 203, 319, 401-402`; `uav_network/algorithms/baselines/hybrid_matd3_v344.py:57, 122-128.
- **Phương án trong ZIP gốc:** ### `V385-W2-C10` — Bất đồng nhất thang chuẩn hóa công suất RF giữa Observation và Critic/Replay/PHY (XUNG ĐỘT A vs. B) - **File:** `scripts/gpu/train_joint_radio_v345.py` (L30–40), `scripts/gpu/train_one_hop_power_v365.py` (L150–151, L188, L203) - **Phân giải xung đột dựa trên V385 SOURCE:** - `hybrid_matd3_v344.py:53-57, 122-137` và `one_hop_action_units_v383.py:3-10` đều cố định **executed/replay/critic/PHY ABI** trên `[P_MIN=0.025, P_MAX=0.5] W` (`0.1 W -> -0.68421`), chỉ nén đầu ra actor bằng `_learned_power_scale = (max_learned_power_w - 0.025) / (0.5 - 0.025)`. - V385 đột ngột thay `_normalize_prior_power_v385(power, max_power_w)` sang chia theo `(max_power_w - 0.025)`, khiến cùng mức `0.1 W` lại mang giá trị `+1.0` trong observation nhưng `-0.68421` trong replay/critic/fixed-power! - **Phương án B** (đổi toàn bộ critic + replay + `normalized_power_w_v365` sang `[0.025, max_learned_power_w]`) sẽ làm hỏng hoàn toàn chế độ `fixed_hello_power_w > max_learned_power_w`, phá vỡ tương thích checkpoint V371–V383 và yêu cầu sửa hàng loạ.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W2-C11: Chiếu hình vuông lên đĩa đơn vị gây dồn `21.46%` mẫu warmup lên biên, lệch co hướng tâm khi target smoothing và lãng phí `model.act()`

- **V385 auditor:** MEDIUM, ACTIVE_NEIGHBOR82, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** scripts/gpu/train_one_hop_power_v365.py:217-230`; `uav_network/algorithms/baselines/hybrid_matd3_v344.py:110-120, 157-159, 228-231.
- **Phương án trong ZIP gốc:** ### `V385-W2-C11` — Warmup lấy mẫu hình vuông bị dồn biên đĩa, vẫn chạy `model.act()` lãng phí, và target smoothing làm lệch biên lực đẩy - **File:** `scripts/gpu/train_one_hop_power_v365.py` (L214–235), `uav_network/algorithms/baselines/hybrid_matd3_v344.py` (target smoothing) - **So sánh A vs. B:** Đồng thuận 100%: 1. Warmup bỏ qua hoàn toàn `model.act(obs, ...)` và gọi trực tiếp `sample_warmup_actions_v386(obs, model, max_learned_power_w=max_learned_power_w)` (lấy mẫu đĩa đều $r=\sqrt{u}, \theta=2\pi v$ từ `one_hop_step_utils_v386.py`). 2. Trong target policy smoothing của `HybridMATD3V344`, sau khi cộng nhiễu Gaussian đã clip vào `xy`, nếu bán kính $r = \|xy\| > 1$, dùng **phản xạ bán kính** $r' = \max(0, 2 - r)$ (tức $xy' = xy \cdot \frac{\max(0, 2 - r)}{r}$) thay vì chiếu dính cứng lên đường tròn biên $r=1$ (giảm hiện tượng tập trung mật độ giả tại biên lực đẩy). - **Bản vá chuẩn (`hybrid_matd3_v344.py`):** [code proposal exists inside original V385 audit ZIP] - **Bản vá chuẩn (`train_one_hop_power_v365.py` L214–235):** [code pr.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W2-C12: `--replay-capacity` bị loại khỏi danh sách cờ `operational` nên bị từ chối khi dùng `--config`, buộc cấp phát `500,000` transitions trước kiểm tra `start_step >= end_step`

- **V385 auditor:** MEDIUM, ACTIVE_NEIGHBOR82, `NEW_REGRESSION`.
- **Vị trí tác giả chỉ ra:** scripts/gpu/one_hop_cli_v383.py:129-144`; `scripts/gpu/train_one_hop_power_v365.py:53, 152, 198-199.
- **Phương án trong ZIP gốc:** ### `V385-W2-C12` — `one_hop_cli_v383.py` chặn `--replay-capacity` đi kèm `--config`, và `train_one_hop_power_v365.py` cấp phát 2.31 GB replay trước khi kiểm tra `start_step >= end_step` - **File:** `scripts/gpu/one_hop_cli_v383.py` (L129, L156–161), `scripts/gpu/train_one_hop_power_v365.py` (L152, L185–199) - **So sánh A vs. B:** Đồng thuận hoàn toàn. - **Bản vá chuẩn (`scripts/gpu/one_hop_cli_v383.py`):** [code proposal exists inside original V385 audit ZIP] - **Bản vá chuẩn (`scripts/gpu/train_one_hop_power_v365.py`):** [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W2-C13: `MaskedAdamV383` lập chỉ mục mask theo `id(p)`, không xóa mask sau `step()`, và không lưu mask trong `state_dict()`

- **V385 auditor:** MEDIUM, SHARED_CORE, `BRAND_NEW_BUG`.
- **Vị trí tác giả chỉ ra:** uav_network/algorithms/core/masked_adam_v383.py:10-49.
- **Phương án trong ZIP gốc:** ### `V385-W2-C13` — `MaskedAdamV383` giữ trạng thái `_pending_masks` dễ rò rỉ khi có ngoại lệ và không xác thực quyền sở hữu tham số - **File:** `uav_network/algorithms/core/masked_adam_v383.py` (L1–49) - **So sánh A vs. B:** - Cả hai thêm API không trạng thái `step(closure=None, *, masks=None)` và bọc `try ... finally: self._pending_masks.clear()`. - **Ưu điểm của A:** Lập chỉ mục mask theo `(group_idx, param_idx)` thông qua bảng ánh xạ `id(p) -> (g, i)` và ném `ValueError` ngay nếu caller truyền mask cho một `Parameter` không thuộc optimizer này (tránh âm thầm bỏ qua mask sai). - **Quyết định hợp nhất:** **Chọn Fix A**. - **Bản vá chuẩn (`uav_network/algorithms/core/masked_adam_v383.py`):** [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W2-C14: `precision.py` giảm `state["scale"]` trong nhánh `norm_reduction_overflow` không có sàn dương, có thể underflow về `0.0`

- **V385 auditor:** LOW, SHARED_CORE, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** uav_network/algorithms/core/precision.py:55, 152-159.
- **Phương án trong ZIP gốc:** ### `V385-W2-C14` — `precision.py` thiếu sàn `MIN_GRAD_SCALE = 1.0` cho `norm_reduction_overflow` (dễ tụt scale về 0) - **File:** `uav_network/algorithms/core/precision.py` - **Lưu ý loại trừ Partial FP (`W2-A-13`):** Không đụng nhánh `applied += 1` (vốn đã đúng). - **So sánh A vs. B:** Cả hai đặt `MIN_GRAD_SCALE = 1.0`. Fix A bổ sung bộ đếm `consecutive_floor_overflows` và ném `FloatingPointError` (fail-fast) sau `max_floor_overflows = 16` bước overflow liên tiếp ở sàn `1.0` thay vì bỏ qua im lặng vô hạn. - **Quyết định hợp nhất:** **Chọn Fix A**. - **Bản vá chuẩn (`uav_network/algorithms/core/precision.py`):** [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W2-C15: `HybridReplayBuffer.sample()` gọi `rows.pin_memory()` mỗi bước khi mặc định `UAV_HYBRID_PINNED_STAGING=0` và lệch ngữ nghĩa lấy mẫu có hoàn lại

- **V385 auditor:** LOW, SHARED_CORE, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** uav_network/algorithms/core/hybrid_replay.py:137-144, 167-177`; `uav_network/algorithms/core/one_hop_replay_v383.py:43.
- **Phương án trong ZIP gốc:** ### `V385-W2-C15` — Pinned staging tắt mặc định (`"0"`) và `one_hop_replay_v383.py` lấy mẫu `O(N)` (`rng.choice(..., replace=False)`) gây nghẽn cổ chai ở 500k - **File:** `uav_network/algorithms/core/hybrid_replay.py`, `uav_network/algorithms/core/one_hop_replay_v383.py` - **So sánh A vs. B:** - Cả hai đổi mặc định `os.environ.get("UAV_HYBRID_PINNED_STAGING", "1")` từ `"0"` sang `"1"` trong `hybrid_replay.py`. - Trong `one_hop_replay_v383.py`: Fix A đặt mặc định `replace: bool = True` dùng `rng.integers(0, self._size, size=batch_size)` (`O(B)`, nhanh hơn 50–100× ở dung lượng 500k), trong khi Fix B giữ mặc định `replace=False` (vẫn là `O(N)` nếu không truyền cờ). - **Quyết định hợp nhất:** **Chọn Fix A (`replace: bool = True` mặc định)** trong `JointTensorReplayV383.sample(batch_size, rng, *, replace=True)`, vẫn hỗ trợ `replace=False` cho test đơn vị hoặc buffer nhỏ. - **Bản vá chuẩn (`uav_network/algorithms/core/one_hop_replay_v383.py`):** [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W2-C16: `MATD3._relaxed_destination` vẫn mask nhầm hành động hợp lệ khi `probs == 0` do underflow, và `target_actions()` vẫn dùng Gumbel ngẫu nhiên `tau=1.0`

- **V385 auditor:** MEDIUM, SHARED_CORE, `INCOMPLETE_V385_FIX`.
- **Vị trí tác giả chỉ ra:** uav_network/algorithms/matd3/learner.py:100-107, 160, 169.
- **Phương án trong ZIP gốc:** ### `V385-W2-C16` — `_relaxed_destination()` bị mất độ phân giải FP16 (underflow `probs == 0`) và `target_actions()` dùng Gumbel ngẫu nhiên thay vì `argmax` tất định - **File:** `uav_network/algorithms/core/models.py` (L136–140), `uav_network/algorithms/matd3/learner.py` (L100–175) - **So sánh A vs. B (Khác biệt tinh tế quan trọng):** - Fix A vẫn truyền `probs` (đã qua `.exp()` ở FP16, có thể bị làm tròn thành `0.0` trước khi tính `log()`) vào `_relaxed_destination(probs, valid_mask)`. - Fix B truyền trực tiếp **FP32 `log_probs`** từ `masked_log_probabilities(self.destination(hidden), mask)` kèm `valid_mask` tường minh, hoàn toàn tránh hiện tượng FP16 underflow thành `0.0`! - Cả hai đều đồng thuận đổi `target_actions()` sang `argmax` tất định có mask (không còn Gumbel noise ngẫu nhiên gây phương sai TD target). - **Quyết định hợp nhất:** **Kết hợp đường FP32 `log_probs` của B** (`forward_with_log_probs` trên `DeterministicActor` + `relaxed_destination_from_log_probs` trong `learner_update_utils_v386.py`) với cách tích hợp sạch của A t.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W2-C17: `schema.py` chặn `masac.critic_batch_norm=True` nhưng âm thầm cho phép `masac.actor_batch_norm=True` dù `HybridActor` không hỗ trợ

- **V385 auditor:** LOW, SHARED_CORE, `INCOMPLETE_V385_FIX`.
- **Vị trí tác giả chỉ ra:** uav_network/algorithms/configuration/schema.py:140-141`; `uav_network/algorithms/masac/learner.py:48-49`; `uav_network/algorithms/core/models.py:64-74.
- **Phương án trong ZIP gốc:** ### `V385-W2-C17` — `hybrid_replay.py` thiếu kiểm tra biên `batch_size` / `replace=False` và kích thước staging - **File:** `uav_network/algorithms/core/hybrid_replay.py` - **So sánh A vs. B:** Đồng thuận hoàn toàn. - **Bản vá chuẩn (`uav_network/algorithms/core/hybrid_replay.py`):** - Xác thực `batch_size >= 1`, `self.size > 0`, và khi `not replace and batch_size > self.size` ném `ValueError` tường minh. - Đảm bảo pinned staging tensor cấp phát lại đúng khi `batch_size` thay đổi động giữa các lệnh gọi (không index tràn buffer cũ). ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W2-C18: Wrapper `train_localobs_v376.py` vẫn bị khóa `steps <= 1000` và không chuyển tiếp `replay_capacity`, checkpoint hay resume

- **V385 auditor:** LOW, LEGACY, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** scripts/gpu/train_localobs_v376.py:20-26, 58-62, 65-73.
- **Phương án trong ZIP gốc:** ### `V385-W2-C18` — `train_localobs_v376.py` kiểm tra biên `steps` / `learning_starts` chưa nhất quán với cấu hình chạy thực tế - **File:** `scripts/gpu/train_localobs_v376.py` (L58–75) - **So sánh A vs. B:** Đồng thuận giữ nguyên strict schema `V376_LOCAL_RADIO_MODE_100MW_V1` / `V380_LOCAL_RADIO_MODE_NEIGHBOR82_100MW_V1`, đồng thời xác thực rõ ràng `batch_size <= envs * steps` khi `updates_per_step > 0` và `learning_starts < steps` (tránh cấu hình vượt qua parser rồi mới sập giữa chừng trong `run_one_hop_cpu_v365`). - **Bản vá chuẩn (`scripts/gpu/train_localobs_v376.py` L58–63):** [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Legacy/optional branch has no isolated regression in V386; untested changes may break frozen parity and baseline..

## V385-W2-C19: Các khiếm khuyết còn tồn đọng trong `HybridMATD3V344` (thiếu regularization cho discrete logits, Polyak update target actor khi `optimized_actors == 0`, siêu tham số cứng, 6 critic dư thừa)

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `INCOMPLETE_V385_FIX`.
- **Vị trí tác giả chỉ ra:** uav_network/algorithms/baselines/hybrid_matd3_v344.py:83, 88-89, 150, 298-300, 312, 330-334`; `scripts/gpu/train_one_hop_power_v365.py:217.
- **Phương án trong ZIP gốc:** ### `V385-W2-C19` — `HybridMATD3V344` thiếu discrete logit regularization, cập nhật target actor khi `optimized_actors == 0`, hardcode hyperparameter và thiếu tùy chọn `share_critics` - **File:** `uav_network/algorithms/baselines/hybrid_matd3_v344.py` (L35–96, L240–335) - **So sánh A vs. B:** - Cả hai đồng thuận mở tham số `lr=3e-4`, `gumbel_tau=1.0`, `noise_std=0.2`, `epsilon_end=0.05`, `discrete_logit_reg=1e-3`, `share_critics: bool = False`, và chỉ Polyak `target_actors` + trả `actor_loss` khác `None` khi `optimized_actors > 0`. - **Ưu điểm toán học của A:** Dùng **mean-centered** logit regularization trên các hành động hợp lệ: $$\mathcal{L}_{\text{logit}} = \frac{1}{|V|}\sum_{a \in V} \big(z_a - \bar{z}_V\big)^2$$ Vì $\text{softmax}(z + c) = \text{softmax}(z)$, việc trừ trung bình $\bar{z}_V$ ngăn bão hòa logit mà không tạo lực kéo giả về 0 làm lệch phân phối khi chỉ số lượng hành động hợp lệ $|V|$ thay đổi theo từng UAV. - **Quyết định hợp nhất:** Chọn Fix A (mean-centered logit reg) + giữ mặc định `share_critics=False` để bảo to.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W2-C20: Lệch biên TTL (`328–350 us`) trong `_one_hop_allowed_v365` giữa `hello_rx_at_us` và `route_expiry`

- **V385 auditor:** MEDIUM, ACTIVE_NEIGHBOR82, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** scripts/gpu/one_hop_world_v365.py:50-59.
- **Phương án trong ZIP gốc:** ### `V385-W2-C20` — Lệch biên bất đẳng thức TTL 1-hop (`>=` vs `<=`) trong `one_hop_world_v365.py` - **File:** `scripts/gpu/one_hop_world_v365.py` (L50–60) - **So sánh A vs. B:** Đồng thuận hoàn toàn: tại `L52` (`s.now[e] - last >= ROUTE_TTL_US`) và `L58` (`s.route_expiry[e, u, neighbor] <= s.now[e]`), khi `enable_peer_telemetry != 0` cần bảo vệ đồng nhất cả điều kiện `last < 0`, `s.now[e] < last`, và dùng cùng biên hết hạn nghiêm ngặt `s.now[e] - last >= ROUTE_TTL_US` khớp với `s.route_expiry[e, u, neighbor] <= s.now[e]` (đồng thời kiểm tra `int(s.route_expiry[e, u, neighbor]) <= int(s.now[e])` bằng `int64` để tránh lệch ép kiểu). - **Bản vá chuẩn (`scripts/gpu/one_hop_world_v365.py` L50–60):** [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W2-C21: Rò rỉ gradient UAV chết trong `MATD3` và `canonical_continuous()` vẫn gán `0.0` (`262.5 mW`) cho đầu công suất RF

- **V385 auditor:** HIGH, SHARED_CORE, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** uav_network/algorithms/matd3/learner.py:109-143, 155-201, 373-378`; `uav_network/algorithms/core/action_utils.py:20-26.
- **Phương án trong ZIP gốc:** ### `V385-W2-C21` — `canonical_continuous()` và `joint_action()` dùng `0.0` thay vì `-1.0` cho kênh công suất RF của UAV chết/SILENT - **File:** `uav_network/algorithms/core/action_utils.py` (L1–33), `uav_network/algorithms/matd3/learner.py` - **So sánh A vs. B:** - **Fix A:** Đọc chính xác chữ ký thực tế V385 `canonical_continuous(continuous, observation, destination, *, learn_power=True)` và phát hiện luôn lỗi tương ứng trong `joint_action()` (cả hai đều đặt kênh công suất RF về `0.0` — tương ứng `0.2625 W` thay vì `-1.0` tức `P_MIN = 0.025 W`). - **Fix B:** Đoán sai chữ ký hàm và bỏ sót nhánh `joint_action()`. - **Quyết định hợp nhất:** **Chọn Fix A 100%**. Khi UAV không hoạt động (`~active`) hoặc chọn `SILENT` (`destination == 0`), kênh chuyển động (`:2` hoặc `:3`) đặt về `0.0`, còn kênh công suất RF (kênh cuối khi `learn_power=True`) đặt về `-1.0` (nhất quán với `_mask_inactive_cont` trong `hybrid_matd3_v344.py:141-143`). - **Bản vá chuẩn (`uav_network/algorithms/core/action_utils.py`):** [code proposal exists inside original V38.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W2-C22: FP16 AMP bỏ qua bước optimizer không thông báo lại caller → vẫn tăng `updates`, vẫn Polyak-update target, vẫn chạy `alpha_step` và log sai `critic_gradient_clipped = 1.0`

- **V385 auditor:** HIGH, SHARED_CORE, `BRAND_NEW_BUG`.
- **Vị trí tác giả chỉ ra:** uav_network/algorithms/core/precision.py:138-160`; `uav_network/algorithms/matd3/learner.py:284, 295, 408, 452-456`; `uav_network/algorithms/masac/learner.py:318, 329, 432-434, 460.
- **Phương án trong ZIP gốc:** ### `V385-W2-C22` — Learner vẫn tăng `updates`, chạy `update_targets()` và `alpha_step` ngay cả khi AMP `GradScaler` bỏ qua bước optimizer do overflow - **File:** `uav_network/algorithms/core/precision.py`, `uav_network/algorithms/matd3/learner.py`, `uav_network/algorithms/masac/learner.py` - **Lưu ý loại trừ Partial FP (`W2-A-13`):** `precision.py` vốn KHÔNG tăng `self.applied` trong nhánh overflow; lỗi nằm ở chỗ `step()` không phơi bày cờ `was_applied(group)` cho learner, khiến learner mặc định giả sử optimizer đã step. - **So sánh A vs. B:** - **Fix A:** Ghi trực tiếp `self.last_applied[group] = False` trong nhánh overflow và `self.last_applied[group] = True` trong nhánh thực thi; cung cấp phương thức `was_applied(group) -> bool`. - **Fix B:** So sánh `scale_after >= scale_before` — dễ dương tính giả/âm tính giả khi `scale` đã chạm sàn `MIN_GRAD_SCALE` (`C14`) hoặc chạm trần. - **Quyết định hợp nhất:** **Chọn Fix A 100%**. Gate toàn bộ `self.updates`, `self.actor_updates`, `self.update_targets()`, `MASAC` `alpha_step`, và cờ teleme.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W2-C23: `HybridReplayBuffer.state_dict(copy=False)` trả về view bộ nhớ sống khi đầy và `checkpoints.py` không lưu/khôi phục RNG

- **V385 auditor:** LOW, SHARED_CORE, `BRAND_NEW_BUG`.
- **Vị trí tác giả chỉ ra:** uav_network/algorithms/core/hybrid_replay.py:207-221`; `uav_network/algorithms/core/checkpoints.py:21-78.
- **Phương án trong ZIP gốc:** ### `V385-W2-C23` — `checkpoints.py` gọi `torch.cuda.get_rng_state_all()` gây lỗi trên cấu hình đa GPU / khác số lượng GPU khi resume và thiếu Python `random` state - **File:** `uav_network/algorithms/core/checkpoints.py` (L1–78) - **So sánh A vs. B:** Đồng thuận hoàn toàn — tái sử dụng trực tiếp `capture_rng_state` / `restore_rng_state` từ `uav_network/algorithms/core/rng_state_v386.py` (đã có sẵn fallback đọc checkpoint cũ chứa `torch_cuda_all`). - **Bản vá chuẩn (`uav_network/algorithms/core/checkpoints.py`):** [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W3-C01: Priority `PKT_E2E_ACK` eviction trong `_qpush_v67` làm kẹt `pending_valid=1` (deadlock 10 giây), tạo cohort PDR mồ côi và vô tác dụng trên GCS

- **V385 auditor:** CRITICAL, ACTIVE_NEIGHBOR82, `INCOMPLETE_V385_FIX`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:78-100.
- **Phương án trong ZIP gốc:** ### 3.1. `[V385-W3-C01]` + `[V385-W3-C17]` — Dọn sạch `pending_*` & `pdr_seq_v308` khi eviction `PKT_E2E_ACK`, fallback 2 tầng GCS, và bảo vệ head slot `ST_DIFS`/`ST_BACKOFF` - **Phân giải A vs. B:** - Cả A và B đều phát hiện `mac_storage_v383.py:78-100` đẩy mất `PKT_DATA` mà không giải phóng `pending_valid` (gây đóng băng truyền 10 s), không xóa `pdr_seq_v308` (làm tụt oan PDR), bị rơi gói trên GCS (khi 100% hàng đợi là `PKT_E2E_ACK`), và có thể đẩy nhầm gói đầu đang `ST_DIFS`/`ST_BACKOFF` khi `active_slot == -1` (`C17`). - **Hợp nhất tối ưu:** Dùng helper `_protected_contending_slot_v386` (B, kiểm tra thêm `q_expiry > now`) + `_release_evicted_data_v386` (B, dọn sạch toàn bộ `pending_valid/seq/deadline/entries/origin_gen`) + `_pdr_remove_evicted_v386` (B, thu gọn danh sách `pdr_seq_v308`) + **fallback 2 tầng cho GCS của A** (ưu tiên đẩy `PKT_E2E_ACK` cũ nhất có **cùng `dst`** để gộp ACK mới nhất cho UAV đó trước khi chạm tới `dst` khác). - **File sửa:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/pdr_v251.py` - `research/zhang_x.
- **Trạng thái kiểm chứng V386:** `CPU_FIX_REPRODUCED`.
- **Đã sửa/đã làm:** ACK victim clears matching own-source pending snapshot, forbids DIFS/BACKOFF/SIFS eviction.
- **Bằng chứng:** 008_W3_C01_RED.log;009_W3_C01_GREEN.log.
- **Chưa đóng vì:** .

## V385-W3-C02: Vòng lặp sự kiện một lượt (`for r in range(dims.n_radio)`) tạo thiên lệch thứ tự theo chỉ số radio tại cùng mốc `t_min`

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:229-304, 306-411.
- **Phương án trong ZIP gốc:** ### 3.2. `[V385-W3-C02]` + `[V385-W3-C13]` — Tách `event_phases_v386.py` thành hàng rào 3 pha tuần tự tại `t_min` & sửa đếm thừa `stats_retry` - **Phân giải A vs. B:** Cả A và B hoàn toàn đồng thuận về cấu trúc 3 pha tại cùng mốc `t_min` và tách `event_phases_v386.py` để đưa `events_v67.py` xuống `~325 LOC <= 500 LOC`. - **Phase 1 (`_phase1_finish_events_v386`):** Hoàn tất mọi `ST_TX`/`ST_TX_ACK` (`deadline == t_min`), mọi `direct_ack_end == t_min`, và `dsdv_purge_due` (có guard `dims.neighbor82_v377 == 0` của `C10`). Toàn bộ nút giải phóng kênh **trước** khi bất kỳ nút nào kiểm tra CCA hay bắt đầu phát. - **Phase 2 (`_phase2_timers_and_polls_v386`):** Chụp `st` / `ready_mask` sau Phase 1, xử lý `ST_DIFS`, `ST_BACKOFF`, `ST_SIFS`, `ST_WAIT_ACK` / `decouple_wait_ack` (đưa `wp.atomic_add(s.stats_retry, e, 1)` vào nhánh `else:` cho `C13`), `source_listen_poll_due`, `hello_due`, và `direct_ack_due`. - **Phase 3 (`_phase3_arm_idle_v386`):** Chỉ tái nạp `ST_IDLE -> ST_DIFS` sau khi Phase 1 & 2 đã xong hoàn toàn, loại bỏ hoàn toàn thiên vị c.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W3-C03: Direct PHY ACK vi phạm bán song công (Half-Duplex) và tự gây nhiễu trên cùng một radio 802.11b

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:250-257.
- **Phương án trong ZIP gốc:** ### 3.3. `[V385-W3-C03]` + `[V385-W3-C22]` — Khôi phục bán song công (Half-Duplex) IEEE 802.11 cho Neighbor82 qua `ST_SIFS -> ST_TX_ACK` & sửa mẫu số `finished_us` - **Phân giải xung đột lớn A vs. B (đã kiểm chứng trên V385 `SOURCE`):** - Fix A đề xuất giữ kiến trúc direct PHY ACK sidecar cho Neighbor82 và chỉ hoãn `direct_ack_due`. Tuy nhiên, giữ sidecar vẫn để ngỏ khả năng 1 radio vừa `ST_TX` vừa giải mã gói đến, đồng thời duy trì đường dẫn đặc thù khác hẳn IEEE 802.11 DCF. - Qua kiểm tra trực tiếp `events_v67.py:348-349`, `mac_v67.py:237`, `frame_rf_v383.py:12-14`, và `event_finish_v383.py:89-128`, cơ chế bán song công chuẩn **`ST_SIFS -> ST_TX_ACK` đã được nối dây sẵn 100% cho `dims.route_mode == 2`** (chỉ bị chặn bởi `if dims.route_mode == 2:` tại dòng 250 và lỗi gọi lại `_frame_airtime_v67` tại dòng 101 của `C22`)! - **Quyết định chọn Fix B:** 1. Trong `event_finish_v383.py:250`: đổi `if dims.route_mode == 2:` thành `if dims.route_mode == 2 and dims.neighbor82_v377 == 0:`. Kết quả: DSDV UavNetSim-v1 vẫn dùng sidecar đúng chuẩn g.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires explicit model objective choice and/or against-source differential trace. Do not replace Zhang team belief with GCS belief, or the pinned UavNetSim sidecar ACK with half-duplex, solely because audit proposes it. Keep science ablation separate from real bugs..

## V385-W3-C04: `_v316_start_source_direct_ack` đóng băng/hủy ngay `ST_DIFS`/`ST_BACKOFF` của listener mà bỏ qua cơ chế `source_listen_poll_due` (1 µs / 20 µs)

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:305-317.
- **Phương án trong ZIP gốc:** ### 4.1. `[V385-W3-C04]` — `_v316_start_source_direct_ack` phải lên lịch `source_listen_poll_due` thay vì đóng băng backoff tức thì - **Phân giải A vs. B:** Đồng thuận 100%. Trên đường dẫn DSDV UavNetSim-v1 (`route_mode == 2, neighbor82_v377 == 0`), `_start_v67` (`mac_v67.py:251-258`) hẹn `source_listen_poll_due` sau `1 µs` / ranh giới slot thay vì đóng băng tức thì, khớp `UavNetSim/mac/csma_ca.py:188-209`. Tuy nhiên `_v316_start_source_direct_ack` (`event_queue_v383.py:305-317`) vẫn đóng băng ngay lập tức. - **File sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:305-318` [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W3-C05: Xung đột giữa `total_us` cộng dồn trong `radio_energy_v383.py:39` và `rx_decoded_airtime_us` hợp nhất (union) làm trừ lẹm năng lượng Listen

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `BRAND_NEW_BUG`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:25-45.
- **Phương án trong ZIP gốc:** ### 4.2. `[V385-W3-C05]` + `[V385-W3-C06]` + `[V385-W3-C19]` + `[V385-W3-C21]` — Tích hợp hợp nhất trên `source_overlap_v383.py`, `radio_energy_v383.py` và `events_v67.py` Do 4 lỗi (`C05`, `C06`, `C19`, `C21`) cùng chạm trực tiếp vào `source_overlap_v383.py`, bản vá dưới đây hợp nhất **một lần duy nhất, 0 xung đột, 0 thêm `wp.array` mới**: - **Phân giải xung đột A vs. B:** 1. **`C05` (ABI conflict):** Grep mã nguồn V385 xác nhận `s.rx_lock_dur_us[e, rx]` **100% không được sử dụng trong `route_mode == 2`** (chỉ dùng khi `overlap_weighted_sinr_optin != 0`). Chọn **Fix A (Zero-ABI)**: tái dùng `s.rx_lock_dur_us[e, rx]` làm bộ tích lũy `tx_union_us` trong `route_mode == 2` (xóa về `0` ở đầu mỗi `step_v67`, cộng `dt` khi `rx_txing` là `True`), sau đó `debit_actual_radio_v383` dùng `tx_union_us` để tính `listen_s = max(0.0, dt_s - tx_union_us * 1e-6)` thay vì trừ `total_us` cộng dồn. 2. **`C06` (Dead radio ghost RF):** Đồng thuận A + B — bỏ qua `s.radio_alive[e, other] == wp.uint8(0)` trong cả `_accumulate_rf_v383` lẫn `_source_overlap_ener.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W3-C06: `_accumulate_rf_v383` và `_source_overlap_energy_v384` bỏ qua kiểm tra `s.radio_alive[e, other]`

- **V385 auditor:** HIGH, SHARED_CORE, `BRAND_NEW_BUG`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:26-38, 71-95.
- **Phương án trong ZIP gốc:** ### 4.2. `[V385-W3-C05]` + `[V385-W3-C06]` + `[V385-W3-C19]` + `[V385-W3-C21]` — Tích hợp hợp nhất trên `source_overlap_v383.py`, `radio_energy_v383.py` và `events_v67.py` Do 4 lỗi (`C05`, `C06`, `C19`, `C21`) cùng chạm trực tiếp vào `source_overlap_v383.py`, bản vá dưới đây hợp nhất **một lần duy nhất, 0 xung đột, 0 thêm `wp.array` mới**: - **Phân giải xung đột A vs. B:** 1. **`C05` (ABI conflict):** Grep mã nguồn V385 xác nhận `s.rx_lock_dur_us[e, rx]` **100% không được sử dụng trong `route_mode == 2`** (chỉ dùng khi `overlap_weighted_sinr_optin != 0`). Chọn **Fix A (Zero-ABI)**: tái dùng `s.rx_lock_dur_us[e, rx]` làm bộ tích lũy `tx_union_us` trong `route_mode == 2` (xóa về `0` ở đầu mỗi `step_v67`, cộng `dt` khi `rx_txing` là `True`), sau đó `debit_actual_radio_v383` dùng `tx_union_us` để tính `listen_s = max(0.0, dt_s - tx_union_us * 1e-6)` thay vì trừ `total_us` cộng dồn. 2. **`C06` (Dead radio ghost RF):** Đồng thuận A + B — bỏ qua `s.radio_alive[e, other] == wp.uint8(0)` trong cả `_accumulate_rf_v383` lẫn `_source_overlap_ener.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W3-C07: Vi phạm đối xứng kênh vật lý (Reciprocity `G(i,j) != G(j,i)`) trong phép dò tia `float32` ở `compute_channel_gain_v67`

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:73, 123-124, 171-238.
- **Phương án trong ZIP gốc:** ### 4.3. `[V385-W3-C07]` + `[V385-W3-C20]` — Khôi phục đối xứng thuận nghịch `G(i, j) == G(j, i)` (float32) & sửa biên Manhattan cho NumPy oracle - **Phân giải A vs. B:** Đồng thuận 100% trên cả `C07` và `C20`. Chuẩn hóa cặp đầu mút `(p0, p1)` theo thứ tự từ điển `(x, y, z)` trước khi gọi kiểm tra cắt hộp tòa nhà (`_ray_hits_box_v234`) để loại bỏ sai khác làm tròn `float32` giữa tia $i \to j$ và $j \to i$ (như phản ví dụ Trọng tài: box `(500,500,20,20,75)`, `p_i=[439.05,502.05,71.85]`, `p_j=[504.70,466.70,76.90]`), đồng thời bổ sung kiểm tra biên ngoài lưới `[0, grid_w * cell_size_m)` cho `_in_bo` khi `blackout_shape == "manhattan"`. - **File sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py` [code proposal exists inside original V385 audit ZIP] *(Áp dụng chuẩn hóa đầu mút `(ax, ay, az, bx, by, bz)` tương tự trong `compute_channel_gain_v67_np` để NumPy oracle và Warp kernel đối xứng và khớp nhau bit-for-bit.)* ---.
- **Trạng thái kiểm chứng V386:** `CPU_FIX_REPRODUCED`.
- **Đã sửa/đã làm:** Reproduced mode-3 roof diffraction reciprocity FP32 and canonicalized endpoint arithmetic.
- **Bằng chứng:** 014_W3_C07_ROOF_RED.log;015_W3_C07_ROOF_GREEN.log;016_W3_C07_2048_WORLD_GREEN.log.
- **Chưa đóng vì:** .

## V385-W3-C08: `_deliver_data_v67` dùng điều kiện đơn điệu `int(np_v) > old_pos` trên thang Q8 khi `aoi_ewma != 0` làm chặn bằng chứng tươi và thổi phồng `max_gain` 256×

- **V385 auditor:** HIGH, SHARED_CORE, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:156-203.
- **Phương án trong ZIP gốc:** ### 4.4. `[V385-W3-C08]` — Đếm bằng chứng tươi bị suy giảm EWMA (Q8) & giải lượng tử hóa `/256` cho `gcs_max_gain_v364` / `peer_max_gain_v364` - **Phân giải A vs. B:** Đồng thuận 100%. Khi `dims.aoi_ewma != 0`, giá trị Q8 có thể nhỏ hơn giá trị cũ dù thế hệ `gen > old_g` mới hơn do suy giảm $e^{-\eta\Delta t}$; và hiệu Q8 phải chia `256` (làm tròn `(delta_q8 + 128) // 256`, tối thiểu 1 nếu `delta_q8 > 0`) để không thổi phồng 256×. Nhánh `aoi_ewma == 0` giữ nguyên 100%. - **File sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:169-203` [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W3-C09: `GPUWorldV80Params.validate()` khóa cứng Neighbor82, Power Control và Radio Listen Energy ở `device == 'cpu'` và cấm `source_dynamic_phy_v330`

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:48-53, 63-64, 69-73, 78-81, 84-86, 94-95, 98-102` *(Lưu ý: đường dẫn chính xác là `gpu/mission_v80.py`, đính chính đường dẫn `env/mission_v80.py` trong báo cáo Agent B)*.
- **Phương án trong ZIP gốc:** ### 4.5. `[V385-W3-C09]` + `[V385-W3-C18]` — Mở khóa CUDA & V330 cho Neighbor82, sửa kế thừa `ack_tx_power_w`, và hạch toán `data/hello_tx_airtime_us` vô điều kiện - **Phân giải A vs. B:** - `C09`: Đồng thuận 100% — gỡ bỏ điều kiện chặn `self.device != 'cpu'` và `self.source_dynamic_phy_v330` trong `GPUWorldV80Params.validate()`. - `C18`: **Kết hợp điểm mạnh của A và B:** - Trong `mission_v80.py`: đổi trường `ack_power_w_v373: float | None = None` (mặc định `None` → `dims.ack_tx_power_w = 0.0` để `ack_tx_w_v383` kế thừa `tx_power_current` ngay cả khi `tx_power_w != 0.1`; nếu người dùng truyền số tường minh khác `tx_power_w` thì gán đúng giá trị đó). - Trong `event_finish_v383.py:79-86` và `events_v67.py:151-158, 421-428`: **luôn** cộng/trừ `data_tx_airtime_us` (cho mọi `ST_TX` unicast gồm cả `PKT_DATA` lẫn `PKT_E2E_ACK`, theo phát hiện quan trọng của A vì `PKT_E2E_ACK` phát ở `tx_power_current`, không phải `ack_tx_w_v383`!) và `hello_tx_airtime_us` (cho `ST_TX` broadcast), chỉ đặt cờ `dims.data_power_control != 0` / `dims.hello_power_.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W3-C10: Bộ đếm DSDV `waiting_list` 600 ms (`dsdv_purge_due[e, r + dims.n_radio]`) vẫn được cài đặt và kích hoạt no-op trong Neighbor82

- **V385 auditor:** MEDIUM, ACTIVE_NEIGHBOR82, `INCOMPLETE_V385_FIX`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:137-139.
- **Phương án trong ZIP gốc:** ### 5.1. `[V385-W3-C10]` — Tắt bộ đếm `DSDV_WAITING_POLL_US` 600 ms trong Neighbor82 (phòng vệ 2 lớp) - **Phân giải A vs. B:** Chọn **Fix B** — ngoài việc tắt `dsdv_purge_due[e, r + dims.n_radio]` tại `reset_v67.py:139`, thêm guard `if dims.route_mode == 2 and dims.neighbor82_v377 == 0:` trong vòng quét `t_min` của `events_v67.py:210-213` (và Phase 1 của `event_phases_v386.py`). [code proposal exists inside original V385 audit ZIP] [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W3-C11: Lệch pha `328 µs` giữa `hello_rx_at_us` (mốc bắt đầu phát) và `route_expiry` (mốc kết thúc nhận + `ROUTE_TTL_US`)

- **V385 auditor:** MEDIUM, ACTIVE_NEIGHBOR82, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:179.
- **Phương án trong ZIP gốc:** ### 5.2. `[V385-W3-C11]` — Triệt tiêu độ lệch `328 µs` giữa `hello_rx_at_us` và `route_expiry` - **Phân giải xung đột ngữ nghĩa A vs. B:** - Fix A gán `hello_rx_at_us = s.now[e]` (`t_end`), làm sai lệch 328 µs ý nghĩa vật lý của `hello_rx_at_us` (mốc chụp `hello_offer_pose` tại thời điểm bắt đầu phát `t_start`, dùng cho tính tuổi pose / AoI). - **Chọn Fix B:** Neo `route_expiry = tx_stamp + ROUTE_TTL_US` với `tx_stamp = s.hello_active_at_us[e, tx]` khi có telemetry (giữ `hello_rx_at_us = tx_stamp`). Bảo toàn độ chính xác tuổi pose VÀ đạt bất biến tuyệt đối 0 µs: `route_expiry[e, rx, tx] == hello_rx_at_us[e, rx, tx] + ROUTE_TTL_US`, khớp 100% giữa bảng tuyến MAC và `_one_hop_allowed_v365` / `_peer_allowed_v341`. [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W3-C12: Mặc định `cw_inclusive_upper = 1` rút backoff trong `[0, CW]` thay vì `[0, CW - 1]` của `UavNetSim`

- **V385 auditor:** MEDIUM, ACTIVE_NEIGHBOR82, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py:77.
- **Phương án trong ZIP gốc:** ### 5.3. `[V385-W3-C12]` — Mặc định `cw_inclusive_upper = 0` (`[0, CW - 1]`) cho `dsdv`/`neighbor82` khớp `UavNetSim/mac/csma_ca.py:68-70` - **Phân giải A vs. B:** Chọn **Fix B** (tương đương A nhưng bổ sung chặn `isinstance(cw_inclusive_upper, (bool, np.bool_))`). [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W3-C13: `stats_retry` đếm thừa lần hết hạn retry cuối cùng (retry-exhaustion drop) như một lần truyền lại

- **V385 auditor:** MEDIUM, ACTIVE_NEIGHBOR82, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:351-355, 382-386.
- **Phương án trong ZIP gốc:** ### 3.2. `[V385-W3-C02]` + `[V385-W3-C13]` — Tách `event_phases_v386.py` thành hàng rào 3 pha tuần tự tại `t_min` & sửa đếm thừa `stats_retry` - **Phân giải A vs. B:** Cả A và B hoàn toàn đồng thuận về cấu trúc 3 pha tại cùng mốc `t_min` và tách `event_phases_v386.py` để đưa `events_v67.py` xuống `~325 LOC <= 500 LOC`. - **Phase 1 (`_phase1_finish_events_v386`):** Hoàn tất mọi `ST_TX`/`ST_TX_ACK` (`deadline == t_min`), mọi `direct_ack_end == t_min`, và `dsdv_purge_due` (có guard `dims.neighbor82_v377 == 0` của `C10`). Toàn bộ nút giải phóng kênh **trước** khi bất kỳ nút nào kiểm tra CCA hay bắt đầu phát. - **Phase 2 (`_phase2_timers_and_polls_v386`):** Chụp `st` / `ready_mask` sau Phase 1, xử lý `ST_DIFS`, `ST_BACKOFF`, `ST_SIFS`, `ST_WAIT_ACK` / `decouple_wait_ack` (đưa `wp.atomic_add(s.stats_retry, e, 1)` vào nhánh `else:` cho `C13`), `source_listen_poll_due`, `hello_due`, và `direct_ack_due`. - **Phase 3 (`_phase3_arm_idle_v386`):** Chỉ tái nạp `ST_IDLE -> ST_DIFS` sau khi Phase 1 & 2 đã xong hoàn toàn, loại bỏ hoàn toàn thiên vị c.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W3-C14: Hardcode cố định `6` UAV / `7` radio / `r == 6` và mức công suất nền `0.1` W trong nhiều kernel mạng

- **V385 auditor:** MEDIUM, ACTIVE_NEIGHBOR82, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** - `scripts/gpu/one_hop_world_v365.py:71, 73.
- **Phương án trong ZIP gốc:** ### 5.4. `[V385-W3-C14]` — Loại bỏ hardcode `6` UAV / `7` radio / `r == 6` và công suất nền `0.1 W` - **Phân giải A vs. B:** Chọn **Fix B** cho `gcs_rf_v323.py` (dùng `r == logical_positions.shape[1] - 1` không phá vỡ chữ ký gọi hiện hữu), kết hợp tham số hóa `d.n_uav`/`d.gcs_id`/`self.num_uavs`/`self.radio_n` và `net.tx_power_current[e]` trên cả 5 file. [code proposal exists inside original V385 audit ZIP] [code proposal exists inside original V385 audit ZIP] [code proposal exists inside original V385 audit ZIP] *(Áp dụng tương tự thay `6`/`7` bằng `d.n_uav`/`discrete.shape[1]` trong `dest_v341.py:36,43,57,60,78` và `self.num_uavs`/`self.radio_n` trong `mission_v80.py:140-359`.)* ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W3-C15: Lỗi tồn đọng nhánh Legacy DSDV & refactor: vòng lặp vô hạn `_v315_purge_dsdv` và gán lặp `q_expiry` / tăng dư `next_pid`

- **V385 auditor:** MEDIUM, LEGACY, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py:120-149` (đối chiếu `third_party/UavNetSim/routing/dsdv/dsdv_routing_table.py:62-75`).
- **Phương án trong ZIP gốc:** ### 5.5. `[V385-W3-C15]` — Sửa vòng lặp re-poison vô hạn `_v315_purge_dsdv` & xóa dòng `q_expiry` trùng / tăng dư `next_pid` - **Phân giải A vs. B:** Chọn **Fix B** vì ngoài guard `route_dist >= 127`, còn đặt `route_expiry = NEVER_US`, `dsdv_last_nh = -1`, và đảm bảo chuẩn số thứ tự lẻ DSDV (`cur_seq + 1 if (cur_seq & 1) == 0 else cur_seq`). [code proposal exists inside original V385 audit ZIP] [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Legacy/optional branch has no isolated regression in V386; untested changes may break frozen parity and baseline..

## V385-W3-C16: Data-Mule Top-K Packing lãng phí 75.8% dung lượng gói khi `own == 0` và `peer > K` (kèm lệch xoay vòng theo giây thay vì packet seq)

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `NEW_REGRESSION`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:283-356, 482-489.
- **Phương án trong ZIP gốc:** ### 4.6. `[V385-W3-C16]` — Tách `inject_pack_v386.py` (`<= 500 LOC`), thu hồi động slot `own` dư cho `peer` & xoay tie-break theo `next_seq` - **Phân giải A vs. B:** - Cả A và B đều tách Top-K packer ra module mới để hạ `inject_v67.py` từ **536 LOC xuống ~445 LOC (`<= 500 LOC`)** và thay `now // 1_000_000` bằng `rot = int(s.next_seq[e])`. - **Hợp nhất A + B:** Dùng công thức hạn mức đối xứng chặt chẽ của **B** (`peer_floor = min(peer_avail, max(1, k_entries // 4))`, `own_limit = min(own_avail, k_entries - peer_floor)`, `peer_limit = min(peer_avail, k_entries - own_limit)` — chứng minh toán học `own_limit + peer_limit == min(k_entries, own_avail + peer_avail)` luôn lấp đầy 62/62 slot) **kết hợp** guard bổ sung của **A** trong vòng `pass_id` (`g > ack_origin_gen` và `_inflight_covers_v305 == 0` khi `lo == 0`). - **File tạo mới & sửa:** - Tạo mới: `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_pack_v386.py` (~115 LOC) - Sửa: `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py` (536 → ~445 LOC) [code proposal exists inside o.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W3-C17: Bản vá `V3-C18` chỉ bảo vệ `active_slot`, cho phép đẩy gói `PKT_DATA` đang trong `ST_DIFS`/`ST_BACKOFF` (`active_slot == -1`)

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `INCOMPLETE_V385_FIX`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:86-93.
- **Phương án trong ZIP gốc:** ### 3.1. `[V385-W3-C01]` + `[V385-W3-C17]` — Dọn sạch `pending_*` & `pdr_seq_v308` khi eviction `PKT_E2E_ACK`, fallback 2 tầng GCS, và bảo vệ head slot `ST_DIFS`/`ST_BACKOFF` - **Phân giải A vs. B:** - Cả A và B đều phát hiện `mac_storage_v383.py:78-100` đẩy mất `PKT_DATA` mà không giải phóng `pending_valid` (gây đóng băng truyền 10 s), không xóa `pdr_seq_v308` (làm tụt oan PDR), bị rơi gói trên GCS (khi 100% hàng đợi là `PKT_E2E_ACK`), và có thể đẩy nhầm gói đầu đang `ST_DIFS`/`ST_BACKOFF` khi `active_slot == -1` (`C17`). - **Hợp nhất tối ưu:** Dùng helper `_protected_contending_slot_v386` (B, kiểm tra thêm `q_expiry > now`) + `_release_evicted_data_v386` (B, dọn sạch toàn bộ `pending_valid/seq/deadline/entries/origin_gen`) + `_pdr_remove_evicted_v386` (B, thu gọn danh sách `pdr_seq_v308`) + **fallback 2 tầng cho GCS của A** (ưu tiên đẩy `PKT_E2E_ACK` cũ nhất có **cùng `dst`** để gộp ACK mới nhất cho UAV đó trước khi chạm tới `dst` khác). - **File sửa:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/pdr_v251.py` - `research/zhang_x.
- **Trạng thái kiểm chứng V386:** `CPU_FIX_REPRODUCED`.
- **Đã sửa/đã làm:** No ACK DATA eviction in MAC DIFS/BACKOFF/SIFS; in-flight active slot preserved.
- **Bằng chứng:** 008_W3_C01_RED.log;009_W3_C01_GREEN.log.
- **Chưa đóng vì:** .

## V385-W3-C18: `WarpParallelMissionV80.__init__` ghi đè vô điều kiện `dims.ack_tx_power_w = 0.1` + `radio_energy_v383.py` áp nhầm chênh lệch công suất ACK lên DATA/HELLO khi tắt power control

- **V385 auditor:** HIGH, SHARED_CORE, `BRAND_NEW_BUG`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:133.
- **Phương án trong ZIP gốc:** ### 4.5. `[V385-W3-C09]` + `[V385-W3-C18]` — Mở khóa CUDA & V330 cho Neighbor82, sửa kế thừa `ack_tx_power_w`, và hạch toán `data/hello_tx_airtime_us` vô điều kiện - **Phân giải A vs. B:** - `C09`: Đồng thuận 100% — gỡ bỏ điều kiện chặn `self.device != 'cpu'` và `self.source_dynamic_phy_v330` trong `GPUWorldV80Params.validate()`. - `C18`: **Kết hợp điểm mạnh của A và B:** - Trong `mission_v80.py`: đổi trường `ack_power_w_v373: float | None = None` (mặc định `None` → `dims.ack_tx_power_w = 0.0` để `ack_tx_w_v383` kế thừa `tx_power_current` ngay cả khi `tx_power_w != 0.1`; nếu người dùng truyền số tường minh khác `tx_power_w` thì gán đúng giá trị đó). - Trong `event_finish_v383.py:79-86` và `events_v67.py:151-158, 421-428`: **luôn** cộng/trừ `data_tx_airtime_us` (cho mọi `ST_TX` unicast gồm cả `PKT_DATA` lẫn `PKT_E2E_ACK`, theo phát hiện quan trọng của A vì `PKT_E2E_ACK` phát ở `tx_power_current`, không phải `ack_tx_w_v383`!) và `hello_tx_airtime_us` (cho `ST_TX` broadcast), chỉ đặt cờ `dims.data_power_control != 0` / `dims.hello_power_.
- **Trạng thái kiểm chứng V386:** `PARTIAL_CPU_FIX`.
- **Đã sửa/đã làm:** Fixed HELLO/DATA airtime attribution when learning flag off; source ack power init override not audited.
- **Bằng chứng:** 001_W1_C07_RED.log;002_W1_C07_GREEN.log;024_W1_C07_E2E_CLASSIFICATION_GREEN.log.
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W3-C19: Đánh giá SINR theo `decode-time gain` kết hợp bước nhảy kênh 1 s và `rx_lock == -1` cho phép giải mã xuyên Blackout/NLoS

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `INCOMPLETE_V385_FIX`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:9-39, 139-154.
- **Phương án trong ZIP gốc:** ### 4.2. `[V385-W3-C05]` + `[V385-W3-C06]` + `[V385-W3-C19]` + `[V385-W3-C21]` — Tích hợp hợp nhất trên `source_overlap_v383.py`, `radio_energy_v383.py` và `events_v67.py` Do 4 lỗi (`C05`, `C06`, `C19`, `C21`) cùng chạm trực tiếp vào `source_overlap_v383.py`, bản vá dưới đây hợp nhất **một lần duy nhất, 0 xung đột, 0 thêm `wp.array` mới**: - **Phân giải xung đột A vs. B:** 1. **`C05` (ABI conflict):** Grep mã nguồn V385 xác nhận `s.rx_lock_dur_us[e, rx]` **100% không được sử dụng trong `route_mode == 2`** (chỉ dùng khi `overlap_weighted_sinr_optin != 0`). Chọn **Fix A (Zero-ABI)**: tái dùng `s.rx_lock_dur_us[e, rx]` làm bộ tích lũy `tx_union_us` trong `route_mode == 2` (xóa về `0` ở đầu mỗi `step_v67`, cộng `dt` khi `rx_txing` là `True`), sau đó `debit_actual_radio_v383` dùng `tx_union_us` để tính `listen_s = max(0.0, dt_s - tx_union_us * 1e-6)` thay vì trừ `total_us` cộng dồn. 2. **`C06` (Dead radio ghost RF):** Đồng thuận A + B — bỏ qua `s.radio_alive[e, other] == wp.uint8(0)` trong cả `_accumulate_rf_v383` lẫn `_source_overlap_ener.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W3-C20: NumPy Oracle `compute_channel_gain_v67_np._in_bo` thiếu kiểm tra ngoài biên Manhattan Blackout so với Warp `_in_blackout_v67`

- **V385 auditor:** MEDIUM, SHARED_CORE, `BRAND_NEW_BUG`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:52-65` (NumPy oracle `_in_bo`).
- **Phương án trong ZIP gốc:** ### 4.3. `[V385-W3-C07]` + `[V385-W3-C20]` — Khôi phục đối xứng thuận nghịch `G(i, j) == G(j, i)` (float32) & sửa biên Manhattan cho NumPy oracle - **Phân giải A vs. B:** Đồng thuận 100% trên cả `C07` và `C20`. Chuẩn hóa cặp đầu mút `(p0, p1)` theo thứ tự từ điển `(x, y, z)` trước khi gọi kiểm tra cắt hộp tòa nhà (`_ray_hits_box_v234`) để loại bỏ sai khác làm tròn `float32` giữa tia $i \to j$ và $j \to i$ (như phản ví dụ Trọng tài: box `(500,500,20,20,75)`, `p_i=[439.05,502.05,71.85]`, `p_j=[504.70,466.70,76.90]`), đồng thời bổ sung kiểm tra biên ngoài lưới `[0, grid_w * cell_size_m)` cho `_in_bo` khi `blackout_shape == "manhattan"`. - **File sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py` [code proposal exists inside original V385 audit ZIP] *(Áp dụng chuẩn hóa đầu mút `(ax, ay, az, bx, by, bz)` tương tự trong `compute_channel_gain_v67_np` để NumPy oracle và Warp kernel đối xứng và khớp nhau bit-for-bit.)* ---.
- **Trạng thái kiểm chứng V386:** `CPU_FIX_REPRODUCED`.
- **Đã sửa/đã làm:** NumPy blackout guard outside grid matches Warp Manhattan mode.
- **Bằng chứng:** 020_W3_C20_RED.log;021_W3_C20_GREEN.log.
- **Chưa đóng vì:** .

## V385-W3-C21: Năng lượng RX đa kênh (`source_multichannel != 0`) gộp `busy_rf_w = max(p_ch1, p_ch6, p_ch11)` xuyên kênh trực giao

- **V385 auditor:** MEDIUM, SHARED_CORE, `BRAND_NEW_BUG`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:96-102.
- **Phương án trong ZIP gốc:** ### 4.2. `[V385-W3-C05]` + `[V385-W3-C06]` + `[V385-W3-C19]` + `[V385-W3-C21]` — Tích hợp hợp nhất trên `source_overlap_v383.py`, `radio_energy_v383.py` và `events_v67.py` Do 4 lỗi (`C05`, `C06`, `C19`, `C21`) cùng chạm trực tiếp vào `source_overlap_v383.py`, bản vá dưới đây hợp nhất **một lần duy nhất, 0 xung đột, 0 thêm `wp.array` mới**: - **Phân giải xung đột A vs. B:** 1. **`C05` (ABI conflict):** Grep mã nguồn V385 xác nhận `s.rx_lock_dur_us[e, rx]` **100% không được sử dụng trong `route_mode == 2`** (chỉ dùng khi `overlap_weighted_sinr_optin != 0`). Chọn **Fix A (Zero-ABI)**: tái dùng `s.rx_lock_dur_us[e, rx]` làm bộ tích lũy `tx_union_us` trong `route_mode == 2` (xóa về `0` ở đầu mỗi `step_v67`, cộng `dt` khi `rx_txing` là `True`), sau đó `debit_actual_radio_v383` dùng `tx_union_us` để tính `listen_s = max(0.0, dt_s - tx_union_us * 1e-6)` thay vì trừ `total_us` cộng dồn. 2. **`C06` (Dead radio ghost RF):** Đồng thuận A + B — bỏ qua `s.radio_alive[e, other] == wp.uint8(0)` trong cả `_accumulate_rf_v383` lẫn `_source_overlap_ener.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires explicit model objective choice and/or against-source differential trace. Do not replace Zhang team belief with GCS belief, or the pinned UavNetSim sidecar ACK with half-duplex, solely because audit proposes it. Keep science ablation separate from real bugs..

## V385-W3-C22: Nhánh `ST_TX_ACK` trong `_finish_tx_v67` gọi lại `_frame_airtime_v67` sau khi đã gán `s.state[e, tx] = ST_IDLE`

- **V385 auditor:** MEDIUM, LEGACY, `BRAND_NEW_BUG`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:77, 87, 89, 100-101.
- **Phương án trong ZIP gốc:** ### 3.3. `[V385-W3-C03]` + `[V385-W3-C22]` — Khôi phục bán song công (Half-Duplex) IEEE 802.11 cho Neighbor82 qua `ST_SIFS -> ST_TX_ACK` & sửa mẫu số `finished_us` - **Phân giải xung đột lớn A vs. B (đã kiểm chứng trên V385 `SOURCE`):** - Fix A đề xuất giữ kiến trúc direct PHY ACK sidecar cho Neighbor82 và chỉ hoãn `direct_ack_due`. Tuy nhiên, giữ sidecar vẫn để ngỏ khả năng 1 radio vừa `ST_TX` vừa giải mã gói đến, đồng thời duy trì đường dẫn đặc thù khác hẳn IEEE 802.11 DCF. - Qua kiểm tra trực tiếp `events_v67.py:348-349`, `mac_v67.py:237`, `frame_rf_v383.py:12-14`, và `event_finish_v383.py:89-128`, cơ chế bán song công chuẩn **`ST_SIFS -> ST_TX_ACK` đã được nối dây sẵn 100% cho `dims.route_mode == 2`** (chỉ bị chặn bởi `if dims.route_mode == 2:` tại dòng 250 và lỗi gọi lại `_frame_airtime_v67` tại dòng 101 của `C22`)! - **Quyết định chọn Fix B:** 1. Trong `event_finish_v383.py:250`: đổi `if dims.route_mode == 2:` thành `if dims.route_mode == 2 and dims.neighbor82_v377 == 0:`. Kết quả: DSDV UavNetSim-v1 vẫn dùng sidecar đúng chuẩn g.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Legacy/optional branch has no isolated regression in V386; untested changes may break frozen parity and baseline..

## V385-W3-C23: `_sum_interf_v67` dùng nhầm kênh phát chính thay vì kênh direct ACK khi `rx_lock_direct_ack == 1`

- **V385 auditor:** MEDIUM, LEGACY, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:57, 64.
- **Phương án trong ZIP gốc:** ### 5.6. `[V385-W3-C23]` — `_sum_interf_v67` đọc đúng kênh direct ACK (`excl + 3*n_radio`) khi `rx_lock_direct_ack == 1` - **Phân giải A vs. B:** Đồng thuận 100%. [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Legacy/optional branch has no isolated regression in V386; untested changes may break frozen parity and baseline..

## V385-W4-C01: Cộng dồn `total_us` (Mode-2 ACK sidecar chồng lấp) mâu thuẫn hợp khoảng RX, cắt xén `listen_s`/`decoded_s` và làm thiếu cận dự trữ `steady_full_step_reserve_j`

- **V385 auditor:** CRITICAL, ACTIVE_NEIGHBOR82, `INCOMPLETE_V385_FIX`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:3-4,25-45.
- **Phương án trong ZIP gốc:** ### [V385-W4-C01] Cộng dồn `total_us` (Mode-2 ACK sidecar chồng lấp) cắt xén `listen_s`/`decoded_s` và thiếu cận dự trữ `steady_full_step_reserve_j` - **So sánh A vs. B & Quyết định:** Cả A và B hoàn toàn đồng thuận về căn nguyên và giải pháp lõi: thêm `tx_union_airtime_us` vào `NetworkBuffersV67`, cộng `dt` khi `rx_txing` là `True` trong `_source_overlap_energy_v384`, dùng `tx_union_airtime_us` (thay cho `total_us`) tính `listen_s` trong `debit_actual_radio_v383` khi `route_mode == 2`, và bổ sung phần ACK sidecar + RX/IDLE + gia tốc vào `steady_full_step_reserve_j`. - *Kết hợp tinh gọn:* Lấy kiểm tra tràn `union_us < 0 or float(union_us)*1e-6 > dt_s + 1e-5` của A (phát hiện sớm sai lệch bất biến thời gian), lấy `max(p_tx_main, rx_power_w, idle_power_w)` của B + biên gia tốc `enable_accel_energy` của A trong `steady_full_step_reserve_j`, và truyền `max_tx_w = max(p.tx_power_w, 0.5 if (p.hello_power_control_v337 or p.data_power_control_v343) else 0.0)` của B tại `mission_v80.py:155-160`. - **Bản vá hợp nhất (Unified Diff trên V385):** .
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires explicit model objective choice and/or against-source differential trace. Do not replace Zhang team belief with GCS belief, or the pinned UavNetSim sidecar ACK with half-duplex, solely because audit proposes it. Keep science ablation separate from real bugs..

## V385-W4-C02: Hạch toán năng lượng radio không clamp đối nghịch pin bị clamp về `0.0` (`step_radio_energy_j` bị bỏ quên $\Rightarrow$ crash `propulsion_j < 0`) và `moving_network_endurance_v372` không trừ `step_retired_writeoff_j`

- **V385 auditor:** CRITICAL, ACTIVE_NEIGHBOR82, `INCOMPLETE_V385_FIX`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:152,304-308.
- **Phương án trong ZIP gốc:** ### [V385-W4-C02] Hạch toán năng lượng không clamp (`step_radio_energy_j` bị bỏ quên $\Rightarrow$ crash `propulsion_j < 0`) và `moving_network_endurance_v372` quên trừ `step_retired_writeoff_j` - **So sánh A vs. B & Quyết định:** Cả A và B đều tách 1 helper module mới dưới `scripts/gpu/` (đưa `train_one_hop_power_v365.py` từ 501 LOC xuống `< 480 LOC`) đọc trực tiếp `step_radio_energy_j` và `step_retired_writeoff_j`, dùng chung cho cả `train_one_hop_power_v365.py` và `moving_network_endurance_v372.py`. - *Kết hợp tối ưu:* Kết hợp ghi trực tiếp **`step_flight_energy_j`** (của A — không suy ngược bằng hiệu số) + ghi tách **`step_avionics_energy_j`** (của B — minh bạch $E_{\text{fly}}$ vs $E_{\text{sense}}$ theo Zhang/Xue), rồi chuẩn hóa tỷ lệ các thành phần radio theo $\alpha_{e,u} = \text{step\_radio\_energy\_j} / \text{radio\_nom}$ và kiểm tra đồng nhất thức bảo toàn tuyệt đối $\left|\Delta E_{\text{bat}} - (E_{\text{fly}} + E_{\text{sense}} + E_{\text{radio}}^{\text{actual}} + E_{\text{retired}})\right| \le 10^{-3}\text{ J}$. - **Bản.
- **Trạng thái kiểm chứng V386:** `PARTIAL_CPU_FIX`.
- **Đã sửa/đã làm:** Actual radio debit and funded listen pro-rata; mission/endurance audited in bounded CPU pilots, not all battery corner-cases.
- **Bằng chứng:** 003_W4_C02_RED.log;004_W4_C02_GREEN.log;017_W4_C02_ENDURANCE_SMOKE.log.
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W4-C03: Bẫy farm thưởng khám phá vô hạn (`above[e,c]` bị unlatch) và thiếu hệ số chia `/256.0` UQ8.8 khi `static_raw_count == 0` trong `mission_v288.py`

- **V385 auditor:** CRITICAL, ACTIVE_NEIGHBOR82, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:64-81.
- **Phương án trong ZIP gốc:** ### [V385-W4-C03 & V385-W4-C09] Bẫy farm thưởng khám phá (`above` unlatch), thiếu giải mã UQ8.8 (`/256.0` + AoI), và rò rỉ Oracle niềm tin toàn đội trong `mission_v288.py` - **So sánh A vs. B & Quyết định:** A và B đồng thuận **100%** trên cả `C03` và `C09`: 1. Biến `above[e, c]` thành chốt một chiều đơn điệu trong suốt episode (xóa `else wp.uint8(0)` — đúng Zhang 2024 Eq. 28). 2. Khi `static_raw_count == 0`, chia `/ 256.0` (UQ8.8) và nhân suy giảm $\exp(-\eta \cdot \max(0, t_{\text{now}} - \text{gen}))$ dùng `episode_step[e]`. 3. Mặc định `v288_use_gcs_belief: bool = True` trên `GPUWorldV80Params` và `RadioListenWorldV345` để đọc sổ cái đã truyền tới GCS (`holder = 6`), chỉ cho phép `False` khi bật cờ ablation truyền thông lý tưởng tường minh. - **Bản vá hợp nhất (Unified Diff trên V385):** [code proposal exists inside original V385 audit ZIP] [code proposal exists inside original V385 audit ZIP] *(Tại `apply_zhang_reward_v288`: truyền `b['episode_step']`, `float(world.params.ds_aoi_eta)`, `int(world.params.static_raw_count)`, `int(g.
- **Trạng thái kiểm chứng V386:** `PARTIAL_CPU_FIX`.
- **Đã sửa/đã làm:** UQ8.8 reward branch reads /256 when raw_count false; r2 repeat/latch and truth-vs-observation is research choice.
- **Bằng chứng:** 018_W5_UQ88_RED.log;019_W5_UQ88_GREEN.log.
- **Chưa đóng vì:** Requires explicit model objective choice and/or against-source differential trace. Do not replace Zhang team belief with GCS belief, or the pinned UavNetSim sidecar ACK with half-duplex, solely because audit proposes it. Keep science ablation separate from real bugs..

## V385-W4-C04: Bản vá `_obstacle3_v385` chưa hoàn chỉnh: trộn khoảng cách biên với vector tâm mà thiếu `(hx, hy)`, chỉ bật cho `neighbor82_v377`, sentinel `(1,1,1)` gây gián đoạn và bỏ qua chiều cao 3D

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `INCOMPLETE_V385_FIX`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:82-162.
- **Phương án trong ZIP gốc:** ### [V385-W4-C04] Hoàn thiện `_obstacle3_v385`: Signed Boundary Exit Vector (đúng dấu hướng ra ngoài), xếp hạng theo `sdist`, sentinel liên tục & áp dụng chung cho DSDV + Neighbor82 - **So sánh A vs. B & Quyết định:** Phân giải triệt để 2 điểm vênh giữa A và B: 1. **Dấu vector nội thất (`edge2 == 0`):** Chọn **Fix B** (`vx = pen_x if x >= cx else -pen_x`, trỏ hướng ra mặt thoát gần nhất, liên tục hướng với `edx = x - nearest_x` bên ngoài; Fix A bị đảo dấu trỏ ngược vào tâm). 2. **Khóa xếp hạng:** Chọn **Fix A** (xếp hạng theo `sdist` có dấu, ưu tiên tòa nhà bị xuyên sâu nhất `sdist < 0` trước tòa nhà bên ngoài `sdist > 0`; Fix B giữ nhầm `edge2` khiến mọi tòa nhà nội thất đều bằng `0`). 3. **Chiều cao 3D & DSDV:** Chọn cờ `building_nfz_2d` tường minh của B (`if nfz_2d == 0 and z >= rect_height_m: continue`), tham số hóa `map_size`, sentinel liên tục `(radius / map_size, 0.0, 0.0)`, và bật mặc định `_obstacle3_v385` cho cả DSDV V365 lẫn Neighbor82 (chỉ fallback về `_obstacle3_v332` khi `legacy_obstacle3_v332=True`). - **Bản vá hợp nhất.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W4-C05: UAV đã cạn pin (`battery <= 0`) bị bỏ qua khỏi kiểm tra va chạm, `_zhang_penalty_v284` thiếu kiểm tra `failed[e]`, và bước bay cuối miễn phí khi tắt preflight

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `INCOMPLETE_V385_FIX`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:48,66,73,98-106,146,184.
- **Phương án trong ZIP gốc:** ### [V385-W4-C05 & V385-W4-C06] UAV cạn pin là vật cản va chạm, kiểm tra `failed[e]`, cắt bước cạn pin theo tỷ lệ, `swept_penalty_optin` tự phân giải & khử trùng bitmask tuyến tính $k\omega_3$ - **So sánh A vs. B & Quyết định:** - **`C05`:** Đồng thuận 100% — bỏ điều kiện `or battery[e, j] <= 0.0` ở vòng trong kiểm tra va chạm (xác UAV chết vẫn là vật cản vật lý), thêm `or failed[e] != wp.uint8(0)` vào `_zhang_penalty_v284` và `_extra_swept_penalty_v306`, và khi `battery < step_j` (trường hợp `preflight=False`) chỉ cho bay theo tỷ lệ `frac = clamp(battery / step_j, 0, 1)` rồi dừng `vel = 0` (chặn bước bay `~700 J` miễn phí). - **`C06` (Phân giải bẫy chung của A & B):** Cả A và B đều đặt `swept_penalty_optin: bool = True` nhưng quên rằng `mission_v80.py:104` ném `ValueError` khi `swept_penalty_optin=True` và `zhang_reward_no_shield=False`! **Bản vá hợp nhất** đổi thành `swept_penalty_optin: bool | None = None` và tự phân giải trong `validate()` thành `bool(self.zhang_reward_no_shield)`. Dùng buffer `uav_coll_mask` truyền từ `_zhang_pen.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W4-C06: Mặc định `swept_penalty_optin=False` bỏ lọt xuyên vật cản/va chạm đối đầu; bật opt-in lại gây phạt kép và tăng bậc hai `extra_pair += 2`

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:23,388-396.
- **Phương án trong ZIP gốc:** ### [V385-W4-C05 & V385-W4-C06] UAV cạn pin là vật cản va chạm, kiểm tra `failed[e]`, cắt bước cạn pin theo tỷ lệ, `swept_penalty_optin` tự phân giải & khử trùng bitmask tuyến tính $k\omega_3$ - **So sánh A vs. B & Quyết định:** - **`C05`:** Đồng thuận 100% — bỏ điều kiện `or battery[e, j] <= 0.0` ở vòng trong kiểm tra va chạm (xác UAV chết vẫn là vật cản vật lý), thêm `or failed[e] != wp.uint8(0)` vào `_zhang_penalty_v284` và `_extra_swept_penalty_v306`, và khi `battery < step_j` (trường hợp `preflight=False`) chỉ cho bay theo tỷ lệ `frac = clamp(battery / step_j, 0, 1)` rồi dừng `vel = 0` (chặn bước bay `~700 J` miễn phí). - **`C06` (Phân giải bẫy chung của A & B):** Cả A và B đều đặt `swept_penalty_optin: bool = True` nhưng quên rằng `mission_v80.py:104` ném `ValueError` khi `swept_penalty_optin=True` và `zhang_reward_no_shield=False`! **Bản vá hợp nhất** đổi thành `swept_penalty_optin: bool | None = None` và tự phân giải trong `validate()` thành `bool(self.zhang_reward_no_shield)`. Dùng buffer `uav_coll_mask` truyền từ `_zhang_pen.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W4-C07: Moving PHY V330 (`_network_moving_phy_v330`) dừng ở `fraction=0.99`, tiếp tục biến đổi trạng thái PHY/HELLO sau overflow giữa tick, bỏ qua `_update_phy` và áp dụng `s.gain` lúc giải mã cho tích phân phơi nhiễm

- **V385 auditor:** HIGH, SHARED_CORE, `INCOMPLETE_V385_FIX`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:176-207,341-345.
- **Phương án trong ZIP gốc:** ### [V385-W4-C07] Moving PHY V330: Midpoint + Finalize đầy đủ tại `fraction = 1.0`, đóng băng ngay khi overflow giữa lát, và SINR động theo `rx_interf_energy` - **So sánh A vs. B & Quyết định:** Kết hợp ưu điểm mạnh nhất của cả hai (đã kiểm chứng chỉ mục `n + frame * n + rx` trực tiếp trên `source_overlap_v383.py:113,124,126,144`): 1. Trong vòng lặp `for slice_index in range(100):` dùng **điểm giữa `(slice_index + 0.5) / 100.0`** (của B) và gọi `reject_mac_overflow_v248` ngay sau mỗi `n.step(...)` để đóng băng lập tức mọi world vừa overflow (cả A & B). 2. Sau vòng lặp, chạy **đầy đủ cụm đồng bộ `fraction = 1.0`** (`predict_rf_pose_v330` + `compute_channel_gain_v67_unfailed` + `apply_source_snapshot_policy_v330` — của A) để cả `rf_positions` lẫn `s.gain` khớp vị trí cuối bước. 3. Trong `_source_frame_sinr_v319` (`source_overlap_v383.py:143-149`), khi `dims.dynamic_phy_v330 != 0` đọc thẳng `received = s.rx_interf_energy[e, n + frame * n + rx]` (của B — tích phân chính xác $\int P_{\text{other}}(t) g(t)\,dt$ không tốn thêm VRAM, giữ nguy.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W4-C08: `roof_diffraction_v250.py` trả `0.0 dB` khi liên kết nằm trong tòa nhà và dùng khoảng cách 2D ngang thay cho khoảng cách nghiêng 3D (sai số `+4.53 dB` ở $45^\circ$)

- **V385 auditor:** MEDIUM, SHARED_CORE, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py:30,44-49,54-63,90.
- **Phương án trong ZIP gốc:** ### [V385-W4-C08] Nhiễu xạ mái nhà `roof_diffraction_v250.py`: Suy hao nội thất & khoảng cách nghiêng 3D ITU-R P.526-16 §4.1 - **So sánh A vs. B & Quyết định:** A và B đồng thuận **100%** về công thức 3D slant-path ($d_{3D} = \sqrt{dx^2+dy^2+dz^2}$, $\cos\theta = d_{2D}/d_{3D}$, $h_\perp = (z_{\text{roof}} - z - t\,dz)\cos\theta$, tương đương $\nu_{3D} = \nu_{2D}\cos^{3/2}\theta$) và nhánh chặn nội thất `t0 <= 0.0 and t1 >= 1.0`. Chọn đúng tên hàm thực của V385 (`roof_loss_rect_db`, `_roof_edge_v250`, `_roof_loss_rect_v250` — như A; B ghi sai tên hàm Python) với hằng `INDOOR_BLOCKAGE_DB = 60.0` (đồng nhất CPU–GPU `< 1e-4 dB`). - **Bản vá hợp nhất (Unified Diff trên V385):** [code proposal exists inside original V385 audit ZIP] *(Áp dụng tương ứng 1-1 cho `_roof_edge_v250` và `_roof_loss_rect_v250` trong Warp.)* ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W4-C09: Rò rỉ Oracle niềm tin toàn đội trong `mission_v288.py` (kích hoạt trực tiếp bởi `radio_listen_world_v345.py`)

- **V385 auditor:** CRITICAL, ACTIVE_NEIGHBOR82, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:64-74.
- **Phương án trong ZIP gốc:** ### [V385-W4-C03 & V385-W4-C09] Bẫy farm thưởng khám phá (`above` unlatch), thiếu giải mã UQ8.8 (`/256.0` + AoI), và rò rỉ Oracle niềm tin toàn đội trong `mission_v288.py` - **So sánh A vs. B & Quyết định:** A và B đồng thuận **100%** trên cả `C03` và `C09`: 1. Biến `above[e, c]` thành chốt một chiều đơn điệu trong suốt episode (xóa `else wp.uint8(0)` — đúng Zhang 2024 Eq. 28). 2. Khi `static_raw_count == 0`, chia `/ 256.0` (UQ8.8) và nhân suy giảm $\exp(-\eta \cdot \max(0, t_{\text{now}} - \text{gen}))$ dùng `episode_step[e]`. 3. Mặc định `v288_use_gcs_belief: bool = True` trên `GPUWorldV80Params` và `RadioListenWorldV345` để đọc sổ cái đã truyền tới GCS (`holder = 6`), chỉ cho phép `False` khi bật cờ ablation truyền thông lý tưởng tường minh. - **Bản vá hợp nhất (Unified Diff trên V385):** [code proposal exists inside original V385 audit ZIP] [code proposal exists inside original V385 audit ZIP] *(Tại `apply_zhang_reward_v288`: truyền `b['episode_step']`, `float(world.params.ds_aoi_eta)`, `int(world.params.static_raw_count)`, `int(g.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires explicit model objective choice and/or against-source differential trace. Do not replace Zhang team belief with GCS belief, or the pinned UavNetSim sidecar ACK with half-duplex, solely because audit proposes it. Keep science ablation separate from real bugs..

## V385-W4-C10: Miễn trừ `idle_baseline` của V385 dùng mặt nạ `active` trước preflight $\Rightarrow$ tạo thưởng ảo `+2.0` khi UAV nghỉ hưu ở preflight

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `NEW_REGRESSION`.
- **Vị trí tác giả chỉ ra:** - `scripts/gpu/train_one_hop_power_v365.py:260,354-361.
- **Phương án trong ZIP gốc:** ### [V385-W4-C10] Miễn trừ `idle_baseline` dùng mặt nạ `active` trước preflight $\Rightarrow$ thưởng ảo `+2.0` & hardcode `1.0 W` trong `_frame_radio_energy_j_per_world` - **So sánh A vs. B & Quyết định:** Cả A và B đều loại UAV `preflight_retire_v383 != 0` khỏi mặt nạ `funded_active`, đọc `step_radio_energy_j` theo từng UAV, và clamp `torch.clamp(e_uav - idle_uav, min=0.0)` **trước** khi `.sum(-1)`. - *Chọn thiết kế sạch hơn của B:* Thêm `_frame_radio_energy_j_per_uav(world)` trong `train_joint_radio_v345.py` (tự động dùng `step_radio_energy_j` khi `_actual_radio_v383=True`, fallback dùng `pa_base = 0.5 + tx_power_w / 0.2` thay vì `1.0 W`), và cho phép `_reward_from_novel_gcs_evidence_v362` nhận đầu vào 2D `(envs, 6)` hoặc 1D `(envs,)` tương thích ngược. - **Bản vá hợp nhất (Unified Diff trên V385):** [code proposal exists inside original V385 audit ZIP] *(Tại `_reward_from_novel_gcs_evidence_v362:85`: nếu `radio_energy.ndim == 2`, tính `avoidable_energy = torch.clamp(radio_energy - idle, min=0.0).sum(-1)`. Tại `train_one_hop_power_v.
- **Trạng thái kiểm chứng V386:** `CPU_FIX_REPRODUCED`.
- **Đã sửa/đã làm:** Funded IDLE and preflight retirement exemption fixed.
- **Bằng chứng:** 005_W1_C01_initial.log;007_W4_C02_actual_learning_smoke.log.
- **Chưa đóng vì:** .

## V385-W4-C11: Thiếu xóa biến bù Kahan `battery_comp[e, u] = 0.0` khi pin chạm `0.0` trong cả 3 kernel lực đẩy và `radio_listen_v345.py`

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `INCOMPLETE_V385_FIX`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:45-50.
- **Phương án trong ZIP gốc:** ### [V385-W4-C11 & V385-W4-C13] Bất biến Kahan (`battery_comp = 0` khi cạn pin) & Công suất gia tốc Zeng (2019) Appendix A Eq. 69 trên GPU (`energy_kahan_v386.py`) - **So sánh A vs. B & Quyết định:** Cả A và B hoàn toàn đồng nhất về toán học (xóa `battery_comp = 0` khi `battery <= 0` ở cả 3 kernel đẩy + `radio_listen_v345.py`, và đưa Zeng Eq. 69 lên GPU khớp `rotary_energy.py:56-81` với `prop_efficiency = 0.70`, `v_avg = 0.5*(v0+v1)`). - *Kết hợp tối ưu:* Gộp vào **1 module SSOT duy nhất** `research/zhang_xue/src/zhang_xue/gpu/kernels/energy_kahan_v386.py` (~65 LOC), đọc hằng số trực tiếp từ `ZengBatteryConfig()` (điểm mạnh của B: không bao giờ lệch hằng số CPU–GPU) và trả về lượng năng lượng thực bị trừ `actual` (điểm mạnh của A: nối trực tiếp với `step_flight_energy_j` của `C02` và giảm LOC cho `mission_v80_shield.py` & `mission_v79_kernels.py`). Bật `enable_accel_energy: true` trên `production_uavnetsim_a2a_dsdv_v336_alt100_autofov.yaml:51`. - **Bản vá hợp nhất (`research/zhang_xue/src/zhang_xue/gpu/kernels/energy_kahan_v386.py`, m.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W4-C12: Kế toán bận RX đa kênh Mode-2 dùng `wp.max(p_ch1, p_ch6, p_ch11)` (ngầm giả định 3 bộ thu song song, phóng đại tới 3×) và caveat lỗi thời trong `train_joint_radio_v345.py:273`

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `NEW_REGRESSION`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:96-102.
- **Phương án trong ZIP gốc:** ### [V385-W4-C12] Đa kênh Mode-2 RX-busy dùng `wp.max(p_ch1, p_ch6, p_ch11)` (phóng đại 3×) & `caveat` lỗi thời - **So sánh A vs. B & Quyết định:** A và B đồng thuận **100%** (và đã xác minh trên `source_overlap_v383.py:18,76,96-102` rằng `int(s.dsdv_purge_due[e, rx + 2 * n])` lưu đúng kênh điều hưởng của máy thu đơn `rx`). - **Bản vá hợp nhất (Unified Diff trên V385):** [code proposal exists inside original V385 audit ZIP] *(Cập nhật chuỗi `'caveat'` tại `scripts/gpu/train_joint_radio_v345.py:273` phản ánh đúng ngữ nghĩa union-merged CCA-busy trên kênh điều hưởng của Mode-2.)* ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W4-C13: `enable_accel_energy: false` trên toàn bộ YAML và các kernel lực đẩy GPU bỏ qua năng lượng gia tốc/nghiêng lực đẩy (đánh giá thấp `+94.1%` khi tăng tốc `32 -> 40 m/s`)

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:38-44.
- **Phương án trong ZIP gốc:** ### [V385-W4-C11 & V385-W4-C13] Bất biến Kahan (`battery_comp = 0` khi cạn pin) & Công suất gia tốc Zeng (2019) Appendix A Eq. 69 trên GPU (`energy_kahan_v386.py`) - **So sánh A vs. B & Quyết định:** Cả A và B hoàn toàn đồng nhất về toán học (xóa `battery_comp = 0` khi `battery <= 0` ở cả 3 kernel đẩy + `radio_listen_v345.py`, và đưa Zeng Eq. 69 lên GPU khớp `rotary_energy.py:56-81` với `prop_efficiency = 0.70`, `v_avg = 0.5*(v0+v1)`). - *Kết hợp tối ưu:* Gộp vào **1 module SSOT duy nhất** `research/zhang_xue/src/zhang_xue/gpu/kernels/energy_kahan_v386.py` (~65 LOC), đọc hằng số trực tiếp từ `ZengBatteryConfig()` (điểm mạnh của B: không bao giờ lệch hằng số CPU–GPU) và trả về lượng năng lượng thực bị trừ `actual` (điểm mạnh của A: nối trực tiếp với `step_flight_energy_j` của `C02` và giảm LOC cho `mission_v80_shield.py` & `mission_v79_kernels.py`). Bật `enable_accel_energy: true` trên `production_uavnetsim_a2a_dsdv_v336_alt100_autofov.yaml:51`. - **Bản vá hợp nhất (`research/zhang_xue/src/zhang_xue/gpu/kernels/energy_kahan_v386.py`, m.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires explicit model objective choice and/or against-source differential trace. Do not replace Zhang team belief with GCS belief, or the pinned UavNetSim sidecar ACK with half-duplex, solely because audit proposes it. Keep science ablation separate from real bugs..

## V385-W4-C14: Bốn buffer mới của V383/V384 (`battery_pre_motion_v384`, `step_radio_energy_j`, `preflight_retire_v383`, `step_retired_writeoff_j`) không được xóa trong `_reset_with_device_mask`

- **V385 auditor:** MEDIUM, ACTIVE_NEIGHBOR82, `NEW_REGRESSION`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:150-154.
- **Phương án trong ZIP gốc:** ### [V385-W4-C14] Xóa chọn lọc toàn bộ buffer năng lượng/an toàn V383/V384/V386 trong `_reset_with_device_mask` - **So sánh A vs. B & Quyết định:** Cả A và B đều thêm kernel `clear_v383_energy_buffers_v386` vào `diagnostic_reset_v383.py`. Hợp nhất xóa đủ **toàn bộ 7 buffer** (`step_radio_energy_j`, `step_flight_energy_j`, `step_avionics_energy_j`, `preflight_retire_v383`, `step_retired_writeoff_j`, `battery_pre_motion_v384`, và `uav_coll_mask`) chỉ cho các world có `mask[e] != 0`, gọi trong override `_reset_with_device_mask` của `mission_v80.py` (gọn hơn, không làm phình `mission_v79.py`). - **Bản vá hợp nhất (`research/zhang_xue/src/zhang_xue/gpu/kernels/diagnostic_reset_v383.py`):** [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W4-C15: `_zhang_penalty_v284` kiểm tra tòa nhà 2D cao vô hạn (bỏ qua độ cao `z` của UAV) và gắn cứng biên AoI `[0, 1000]`

- **V385 auditor:** MEDIUM, ACTIVE_NEIGHBOR82, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:77,87-94.
- **Phương án trong ZIP gốc:** ### [V385-W4-C15] Kiểm tra chiều cao tòa nhà 3D (`building_nfz_2d`) & tham số hóa `map_size_m` thay cho hằng `1000.0` - **So sánh A vs. B & Quyết định:** A và B đồng thuận hoàn toàn; chọn cờ tường minh `building_nfz_2d: bool = True` và `map_size_m: float = 1000.0` (mặc định bảo toàn 100% giả định NFZ 2D Zhang 2024, nhưng đặt `building_nfz_2d=False` ở các kịch bản 3D `alt100` để UAV bay ở `z=100m > roof=75m` không bị phạt đâm tòa nhà). Áp dụng đồng nhất trong `_zhang_penalty_v284`, `_extra_swept_penalty_v306`, `_obstacle3_v385` (`C04`), và `_sense_visible_v79/v249` (`mission_v79_kernels.py:254`). - **Bản vá hợp nhất (Unified Diff trên V385):** [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W4-C16: `debit_actual_radio_v383` trộn lẫn `pa_dc_w` cache lúc khởi tạo với `net.tx_power_current[e]` động trong phần bù ACK

- **V385 auditor:** LOW, SHARED_CORE, `NEW_REGRESSION`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:32-37.
- **Phương án trong ZIP gốc:** ### [V385-W4-C16] `debit_actual_radio_v383` suy ra `pa_dc_live` trực tiếp từ `net.tx_power_current[e]` - **So sánh A vs. B & Quyết định:** A và B đồng thuận **100%** (khớp bit-level khi `tx_power_w` không đổi, loại bỏ hoàn toàn `joules < 0` khi `tx_power_current[e]` thay đổi động). Giữ nguyên chữ ký tham số `pa_dc_w` để không phá ABI gọi kernel hiện có. - **Bản vá hợp nhất (Unified Diff trên V385):** [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `PARTIAL_CPU_FIX`.
- **Đã sửa/đã làm:** ACK airtime attribution repaired; full PA cache/current power consistency requires independent mode2 trace.
- **Bằng chứng:** 001_W1_C07_RED.log;002_W1_C07_GREEN.log;024_W1_C07_E2E_CLASSIFICATION_GREEN.log.
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W4-C17: Các lỗi còn tồn đọng trong Safety Shield V79/V80/V96: gắn cứng `dt=1.0`, biên `[10, 990]`, thiếu `* dt_s` ở `_move_v79:228`, và `_move_v80_open` thoát sớm khi `phys_fail != 0` không hoàn tác radio debit hay đặt `vel = 0`

- **V385 auditor:** HIGH, LEGACY, `INCOMPLETE_V385_FIX`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:66-77,119-125,228.
- **Phương án trong ZIP gốc:** ### [V385-W4-C17] Safety Shield Legacy V79/V80/V96: Tham số hóa `dt_s`/biên `[10, 990]`, nhân `* dt_s` tại `_move_v79:228` & hoàn tác radio debit + đặt `vel=0` khi `_move_v80_open` gặp `phys_fail != 0` - **So sánh A vs. B & Quyết định:** - Đồng thuận 100% trên `mission_v79_kernels.py` (truyền `dt_s`, `map_size_m`, `margin_m`, nhân `* dt_s` ở dòng 228 và gọi `_kahan_debit_battery_v386`) và `mission_v96_backup.py` (thay `[10.001, 989.999]` bằng `margin_m + 1e-3`, `map_size_m - margin_m - 1e-3`). - Cho nhánh `phys_fail != 0` trong `mission_v80_shield.py:440-443`: chọn phương án của **B** (cộng ngược trực tiếp `battery[e, u] = wp.min(e_max_j, battery[e, u] + step_radio_energy_j[e, u])`, đặt `battery_comp = 0.0`, `step_radio_energy_j = 0.0`, `vel = 0.0`, `v_actual = 0.0`) vì **không cần cấp phát thêm 2 buffer mới** `battery_pre_radio` và `comp_pre_radio` như A, giữ nguyên gọn nhẹ VRAM và `mission_v80_shield.py <= 486 LOC`. - **Bản vá hợp nhất (Unified Diff trên V385):** [code proposal exists inside original V385 audit ZIP] [code proposal e.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Legacy/optional branch has no isolated regression in V386; untested changes may break frozen parity and baseline..

## V385-W4-C18: Các kernel năng lượng legacy chưa sửa lỗi (`hello_power_v337`, `data_power_v343`, `ack_power_v373`, `mission_energy_v252`, `radio_listen_v345`) và lỗi XOR aliasing trong `_v232_unit_counter`

- **V385 auditor:** LOW, LEGACY, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/hello_power_v337.py:29-33.
- **Phương án trong ZIP gốc:** ### [V385-W4-C18] Legacy Energy Kernels & Lỗi XOR Aliasing trong `_v232_unit_counter` - **So sánh A vs. B & Quyết định:** Chọn **Fix A 100%** (đã kiểm chứng trên `random_scene_v230.py:12-25` rằng `_v232_unit_counter` có chữ ký 6 tham số `(e, ep, drone, trial, seed_value, axis)` và `_v240_unit_counter` SplitMix64 64-bit đã có sẵn ngay bên dưới; Fix B bịa sai chữ ký 3 tham số). Gắn guard chống hồi sinh (`if battery[e,u] <= 0.0: comp[e,u]=0.0; return`) + đánh dấu `DEPRECATED` cho 5 kernel legacy (`hello_power_v337`, `data_power_v343`, `ack_power_v373`, `mission_energy_v252`, `radio_listen_v345`). - **Bản vá hợp nhất (Unified Diff trên V385):** [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Legacy/optional branch has no isolated regression in V386; untested changes may break frozen parity and baseline..

## V385-W4-C19: Mã bên thứ ba `UavNetSim/energy/energy_model.py` không bao giờ trừ năng lượng bay và `test()` crash `TypeError`

- **V385 auditor:** LOW, LEGACY, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** - `third_party/UavNetSim/energy/energy_model.py:52-60,62-75,82.
- **Phương án trong ZIP gốc:** ### [V385-W4-C19] `third_party/UavNetSim/energy/energy_model.py`: Trừ năng lượng bay trong `energy_monitor()`, ổn định hóa `induced`, và sửa `test()` `TypeError` - **So sánh A vs. B & Quyết định:** Chọn **Fix A 100%** (đã kiểm chứng trên `energy_model.py:45-83` rằng V385 dùng `self.my_drone.simulator.env.timeout(1 * 1e5)` và các hằng `self.delta/omega/r/k/w/u_tip/v0/d0`; Fix B bịa sai `self.env`, `self.p_0`, `self.p_i`). Tách `power_breakdown(speed)` trả 4-tuple cho `test()` và giữ `power_consumption(speed)` trả `float` tương thích ngược. - **Bản vá hợp nhất (Unified Diff trên V385):** [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Legacy/optional branch has no isolated regression in V386; untested changes may break frozen parity and baseline..

## V385-W5-C01: Hover Count-Farming & 5× Peer Gossip-Farming vô hạn qua `gcs_max_gain_v364` và `peer_max_gain_v364` (trầm trọng hơn sau IDLE Exemption V385)

- **V385 auditor:** CRITICAL, ACTIVE_NEIGHBOR82, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:181-203.
- **Phương án trong ZIP gốc:** #### `[V385-W5-C01]` Hover Count-Farming & 5× Peer Gossip-Farming vô hạn qua `gcs_max_gain_v364` / `peer_max_gain_v364` - **So sánh A vs. B:** Cả hai thay thưởng tuyến tính theo số đếm thô bằng mức giảm độ bất định DS $\Delta m(U) \in [0, 1]$/ô. **Fix A** vượt trội ở việc dùng high-watermark `gcs_min_u_v386[e, cid]` (chặn AoI re-farming khi bật `ds_aoi_eta > 0`), gọi hàm hợp nhất `_fuse_uq88_v364` (giải quyết luôn `C14`), và bật `sensor_revisit_cooldown_steps = 5`. **Fix B** vượt trội ở việc đặt thưởng peer gossip trực tiếp bằng `0.0` (loại 100% động cơ tạo vòng lặp gossip giữa 5 peer). - **Quyết định Hợp nhất (Hybrid A+B):** Dùng high-watermark `gcs_min_u_v386` + `_fuse_uq88_v364` của A, tắt thưởng peer gossip trực tiếp (`w_peer = 0.0`) của B (chỉ giữ `peer_novel_evidence_v364` cho telemetry), và bật `sensor_revisit_cooldown_steps = 5` ở `mission_v79.py:82` (liên kết `C10`). - **Bản vá hợp nhất (V385):** [code proposal exists inside original V385 audit ZIP] [code proposal exists inside original V385 audit ZIP] *(Khởi tạo `s.gcs_min_u.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires explicit model objective choice and/or against-source differential trace. Do not replace Zhang team belief with GCS belief, or the pinned UavNetSim sidecar ACK with half-duplex, solely because audit proposes it. Keep science ablation separate from real bugs..

## V385-W5-C02: Phần thưởng `r2` (`OMEGA2_V288 = 10.0`) không chốt (unlatched) và bỏ qua ground-truth `truth[e, c]` trong `mission_v288.py`

- **V385 auditor:** CRITICAL, ACTIVE_NEIGHBOR82, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:78-81, 108-116.
- **Phương án trong ZIP gốc:** #### `[V385-W5-C02]` Phần thưởng `r2` (`OMEGA2_V288 = 10.0`) không chốt (unlatched) và bỏ qua `truth[e, c]` - **So sánh A vs. B:** Đồng thuận 100% — đổi `above` thành chốt vĩnh viễn 1 chiều (`tp_latched` / `ever_crossed`) và kiểm tra `truth[e, c] != wp.uint8(0)`. - **Quyết định Hợp nhất (A = B):** [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `PARTIAL_CPU_FIX`.
- **Đã sửa/đã làm:** UQ8.8 scaling corrected in legacy reward; r2 threshold recross/unlatched policy unchanged pending objective definition.
- **Bằng chứng:** 018_W5_UQ88_RED.log;019_W5_UQ88_GREEN.log.
- **Chưa đóng vì:** Requires explicit model objective choice and/or against-source differential trace. Do not replace Zhang team belief with GCS belief, or the pinned UavNetSim sidecar ACK with half-duplex, solely because audit proposes it. Keep science ablation separate from real bugs..

## V385-W5-C03: Omniscient Global Fusion trong `mission_v288.py` bỏ qua hoàn toàn mạng 802.11b/Neighbor82, double-counting với `_reward_v79` và thiếu reset ô theo Xue Eq. (12)

- **V385 auditor:** CRITICAL, ACTIVE_NEIGHBOR82, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:64-77, 107-116.
- **Phương án trong ZIP gốc:** #### `[V385-W5-C03]` Omniscient Global Fusion trong `mission_v288.py`, double-counting `_reward_v79` & thiếu reset ô Xue Eq. (12) - **So sánh A vs. B:** Cả hai chuyển `mission_v288` sang đọc sổ cái GCS (`rx = N_UAV`) và chặn double-counting với `_reward_v79`. **Fix A** sạch hơn ở việc dùng `_fuse_uq88_v364` (giải mã UQ8.8 + AoI, đồng thời đóng `C14`) và assert `w_explore == 0.0 and r_tp == 0.0` trong `radio_listen_world_v345.py`. **Fix B** tốt hơn ở việc giữ cờ `use_gcs_ledger_only: int = 1` (hỗ trợ ablation Zhang 2024 không mạng) và tách mảng `target_cleared[e, c]` cho Xue Eq. (12) để không ghi đè `truth[e, c]`. - **Quyết định Hợp nhất (Hybrid A+B):** Dùng `_fuse_uq88_v364` trên `rx = N_UAV` (hoặc `use_gcs_ledger_only == 0` cho ablation), cộng cập nhật `prev_u[e, c]` đơn điệu (`if ds[2] < prev_u[e, c]` để không bị AoI re-farming), `target_cleared[e, c]` cho Xue Eq. (12), và assert chặn double-counting ở `radio_listen_world_v345.py`. - **Bản vá hợp nhất (V385):** [code proposal exists inside original V385 audit ZIP] [code proposal exi.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires explicit model objective choice and/or against-source differential trace. Do not replace Zhang team belief with GCS belief, or the pinned UavNetSim sidecar ACK with half-duplex, solely because audit proposes it. Keep science ablation separate from real bugs..

## V385-W5-C04: Lỗi mới trong cơ chế miễn trừ IDLE V385 (`radio_idle_baseline_j`): chiết khấu TX 20–32%, bù chéo 250 ms TX miễn phí khi UAV retire giữa bước, bỏ sót `train_joint_radio_v345.py` và thiếu manifest

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `NEW_REGRESSION`.
- **Vị trí tác giả chỉ ra:** - `scripts/gpu/train_one_hop_power_v365.py:354-361.
- **Phương án trong ZIP gốc:** #### `[V385-W5-C04]` Lỗi hồi quy cơ chế miễn trừ IDLE V385 (`radio_idle_baseline_j`) - **Kiểm chứng mã nguồn V385 (`radio_energy_v383.py:14-57`):** Ở dòng 49, `actual[e, u] = wp.min(battery[e, u], joules)` kẹp năng lượng trừ thực tế khi UAV vừa cạn pin trong bước đó. Nếu dùng cách của Fix B (chỉ xuất `radio_idle_exact_j` rồi trừ ở tầng world-sum `clamp(sum(actual) - sum(idle_exact), 0)`), trường hợp UAV cạn pin có `actual < joules` vẫn có thể tạo ra sai lệch bù chéo nhẹ sang UAV khác. - **Quyết định Hợp nhất (Hybrid A+B):** 1. Chọn thiết kế **per-UAV trực tiếp của Fix A** trong `debit_actual_radio_v383`: xuất đồng thời `net.radio_idle_exempt_j[e, u]` và `net.radio_avoidable_energy_j[e, u] = wp.max(0.0, tx_joules + rx_excess_j)` (0% chiết khấu TX, 0% bù chéo UAV chết). 2. Lấy thêm **logging chuẩn trên `failed == 0`** của Fix B (`exempt_logged = torch.where(failed == 0, idle_exempt, 0.0)`), sửa đồng bộ `train_joint_radio_v345.py:189-190`, ghi `reward_shaping_contract` vào `effective_runtime_manifest_v378.py`, và đưa logic kế toán sang `.
- **Trạng thái kiểm chứng V386:** `CPU_FIX_REPRODUCED`.
- **Đã sửa/đã làm:** Free-IDLE subsidy constrained by funded listened air-time; energy reward uses actual debit.
- **Bằng chứng:** 005_W1_C01_initial.log;007_W4_C02_actual_learning_smoke.log.
- **Chưa đóng vì:** .

## V385-W5-C05: Lỗi hồi quy trong `one_hop_episode_metrics_v383.py`: dùng `gcs_tp`/`gcs_fp_ever` thay vì trạng thái active, chia sai mẫu số khi `targets == 0`, và thiếu AoI/Coverage/Success

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `NEW_REGRESSION`.
- **Vị trí tác giả chỉ ra:** - `scripts/gpu/one_hop_episode_metrics_v383.py:8-39.
- **Phương án trong ZIP gốc:** #### `[V385-W5-C05]` Lỗi hồi quy trong `one_hop_episode_metrics_v383.py` - **So sánh A vs. B:** Đồng thuận hoàn toàn về 3 sửa gốc: dùng `gcs_tp_active`/`gcs_fp`, đếm mẫu số riêng `counts[key]` khi có `None`, bổ sung `mean_aoi_s`, `team_coverage_pct`, `gcs_delivered_coverage_pct`, `safety_failed`, `mission_success`. **Fix A** tối ưu hiệu năng hơn nhờ early-exit `if not np.any(done):` (tránh copy GPU$\to$CPU mỗi bước). **Fix B** cẩn trọng hơn khi nhân `float(world.params.dt_s)` vào `mean_aoi_s`, có fallback khóa và xuất thêm `valid_episode_counts`. - **Quyết định Hợp nhất (Hybrid A+B):** [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `PARTIAL_CPU_FIX`.
- **Đã sửa/đã làm:** Coverage denominator fixed, but gcs_tp vs active-state semantics not proven.
- **Bằng chứng:** 010_W5_COVERAGE_RED.log;011_W5_COVERAGE_GREEN.log.
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W5-C06: Production Neighbor82 vô hiệu hóa hoàn toàn Xue (2026) AoI-DS (`ds_aoi_eta=0.0`), `mission_v79.py:144` hardcode `aoi_ewma=True`, và count-aging sai lệch +80.8% đến +127.6% so với Xue Eq. (9)

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py:15-16.
- **Phương án trong ZIP gốc:** #### `[V385-W5-C06]` Vô hiệu hóa Xue (2026) AoI-DS (`ds_aoi_eta=0.0`), `aoi_ewma=True` hardcode & sai số count-aging +80.8%..+127.6% - **So sánh A vs. B:** Đồng thuận 100%: gỡ `ValueError` khóa `zhang_max_fusion_v364` + `ds_aoi_eta > 0`, đặt `aoi_ewma = (not bool(params.static_raw_count))` ở `mission_v79.py:144`, và cài đặt chiết khấu khối tin Shafer chuẩn **Xue (2026) Eq. (9)** $m'(F) = \psi m(F),\; m'(E) = \psi m(E),\; m'(\Theta) = 1 - m'(F) - m'(E)$ ($\psi = e^{-\eta \Delta t}$) đồng nhất trên cả CPU (`dempster_shafer.py`) và GPU (`mission_v79_ds.py`). - **Quyết định Hợp nhất (A = B):** [code proposal exists inside original V385 audit ZIP] [code proposal exists inside original V385 audit ZIP] [code proposal exists inside original V385 audit ZIP] *(Đồng bộ hàm `shafer_discount_xue_eq9` + `dempster_combine_binary` trên `dempster_shafer.py`.)* ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires explicit model objective choice and/or against-source differential trace. Do not replace Zhang team belief with GCS belief, or the pinned UavNetSim sidecar ACK with half-duplex, solely because audit proposes it. Keep science ablation separate from real bugs..

## V385-W5-C07: Actor 88D/89D/90D chỉ quan sát duy nhất 1 ô DS cục bộ 50 m (`obs[14:16]`), mù hoàn toàn với phần còn lại của FoV và bằng chứng đồng đội

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py:33-41.
- **Phương án trong ZIP gốc:** #### `[V385-W5-C07]` Actor 88D/89D/90D chỉ quan sát duy nhất 1 ô DS cục bộ 50 m (`obs[14:16]`) - **So sánh A vs. B:** Cả hai bổ sung kernel 22D thuần cục bộ (`rx = u`, zero-oracle) gồm patch $3\times 3$ (18D `(m_F, m_U)`, OOB = `(0.0, 0.0)`) + 4D la bàn ignorance trung bình, bật qua cờ `local_ds_patch_v386=True` để không phá ABI checkpoint 88D/90D cũ. Fix A dùng 4 góc phần tư (NE/NW/SE/SW) với chữ ký `ep_step` chuẩn V385; Fix B dùng 4 hướng trực giao (E/W/N/S) căn thẳng trục điều khiển `(vx, vy)`. - **Quyết định Hợp nhất (Hybrid A+B):** Dùng chữ ký chuẩn V385 (`ep_step`) của A + 4 hướng trực giao E/W/N/S của B trong `_local_ds_patch3x3_compass_v386` (file `zhang_local_ds_v280.py` ~115 LOC `<= 500`). ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires explicit model objective choice and/or against-source differential trace. Do not replace Zhang team belief with GCS belief, or the pinned UavNetSim sidecar ACK with half-duplex, solely because audit proposes it. Keep science ablation separate from real bugs..

## V385-W5-C08: Bão hòa `obs[11]` tại 16.7% dung lượng Data-Mule, sai mẫu số `obs[12..13]` (`6/7`), và giữ lại 3 chiều legacy `mission_mask` (`[77:80]`) mâu thuẫn với `hop_mask_v365`

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py:208-252.
- **Phương án trong ZIP gốc:** #### `[V385-W5-C08]` Bão hòa `obs[11]` tại 16.7% Data-Mule, sai mẫu số `obs[12..13]` và mâu thuẫn 3 chiều legacy `mission_mask` (`[77:80]`) - **So sánh A vs. B:** Đồng thuận 100% về sửa 3 mẫu số trong `mission_v79_reset_obs.py:215-238` (Fix A bổ sung `if dst == u: continue` ở cả 2 nhánh `wm_cnt`). Về 3 chiều `[77:80]`: Fix A cắt bỏ `[-13:-10]` trong `local_power_obs_v376.py` cho Neighbor82 mới; Fix B bổ sung đồng bộ `[78:80]` từ `hop_mask_v365` nếu giữ ABI 90D cũ. - **Quyết định Hợp nhất (Hybrid A+B):** Áp dụng diff `mission_v79_reset_obs.py` (Fix A) + cắt `[-13:-10]` cho Neighbor82 trong `local_power_obs_v376.py` (Fix A) + đồng bộ `[78:80]` từ `hop_mask_v365` trong `compact_actor_obs_v370.py` khi chạy chế độ tương thích ABI 90D (Fix B). [code proposal exists inside original V385 audit ZIP] [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W5-C09: Bản vá `_obstacle3_v385` chỉ áp dụng khi `neighbor82_v377=True`, giữ nguyên aliasing `(0,0,0)` ở nhánh DSDV/HELLO110 và vẫn rò rỉ tâm `(cx, cy)` không che khuất 3D

- **V385 auditor:** MEDIUM, ACTIVE_NEIGHBOR82, `INCOMPLETE_V385_FIX`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:24-77, 110-136, 157.
- **Phương án trong ZIP gốc:** #### `[V385-W5-C09]` `_obstacle3_v385` chỉ áp dụng khi `neighbor82_v377=True` và vẫn rò rỉ tâm `(cx, cy)` không che khuất LOS - **Kiểm chứng mã nguồn V385 (`zhang_obstacle3_v332.py:109-163`):** `buildings` lưu `(cx, cy, hx, -hy)`. Fix A gọi `_segment_hits_rect_xy_v234(x, y, nearest_x, nearest_y, ...)` trực tiếp tới biên dễ gây corner-grazing nếu 2 tòa nhà sát nhau; Fix B giữ cờ opt-in `legacy_obstacle3_zero_pad_v332` cho test byte-exact cũ nhưng thiếu LOS occlusion. - **Quyết định Hợp nhất (Hybrid A+B):** Thống nhất `_obstacle3_v385` cho cả Neighbor82 và DSDV/HELLO110 (giữ `legacy_obstacle3_zero_pad_v332=False` opt-in của B), đổi sang vector bề mặt `(edx, edy)`, và thêm kiểm tra che khuất LOS có lùi điểm cuối tia `tx = nearest_x + 1e-3 * edx, ty = nearest_y + 1e-3 * edy` khi `edge2 > 1e-6`. [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W5-C10: Module `ds_correlation_mitigation.py` hoàn toàn không được nối vào runtime GPU; `cooldown_steps = 0` gây bùng phát False Positive sau 2 bước

- **V385 auditor:** HIGH, SHARED_CORE, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/belief/ds_correlation_mitigation.py:55-153.
- **Phương án trong ZIP gốc:** #### `[V385-W5-C10]` `ds_correlation_mitigation.py` không nối vào runtime GPU; `cooldown_steps = 0` gây bùng phát FP sau 2 bước - **So sánh A vs. B:** Cả hai đưa khử tương quan cảm biến vào `_sense_visible_lane_v249` (`mission_v79_kernels.py:304-323`) và sửa `ds_correlation_mitigation.py` (`MAX` + xóa `uav_pos_mask` khi `reset()`). **Fix A** đặt `cooldown_steps = 5` mặc định cho `static_raw_count=1`; **Fix B** dùng công thức AR(1) chuẩn xác $w_{\text{eff}}(\Delta t) = 1 - \rho^{\Delta t}$ nhân trực tiếp vào lượng cộng UQ8.8 `int(wp.round(256.0 * w_eff))` cho `static_raw_count=0` (khi $\rho = 0.7, \Delta t = 1$: $w = 0.30 \implies m_T = 1 - 0.2^{1.3} = 0.8766 < 0.95$). - **Quyết định Hợp nhất (Hybrid A+B):** Dùng `cooldown_steps = 5` khi `static_raw_count != 0` (Fix A) và trọng số AR(1) $w_{\text{eff}} = 1 - \rho^{\Delta t}$ khi `static_raw_count == 0` (Fix B), đồng thời cập nhật `ds_correlation_mitigation.py` (`MAX` + `reset()`). [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires explicit model objective choice and/or against-source differential trace. Do not replace Zhang team belief with GCS belief, or the pinned UavNetSim sidecar ACK with half-duplex, solely because audit proposes it. Keep science ablation separate from real bugs..

## V385-W5-C11: Phân kỳ CPU vs GPU (`observations.py`, `transition.py`, `delivery.py` vs Warp) và lỗ hổng POMDP oracle pin đồng đội `self.battery_j[p_id] > 0.0`

- **V385 auditor:** HIGH, LEGACY, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/environment/observations.py:18, 33, 129, 153.
- **Phương án trong ZIP gốc:** #### `[V385-W5-C11]` Phân kỳ CPU vs GPU (`observations.py`, `transition.py`, `delivery.py`) & xóa oracle pin đồng đội - **So sánh A vs. B:** Đồng thuận về xóa `self.battery_j[p_id] > 0.0` (dòng 129) và thêm `sent_at > now` (dòng 153). **Fix B** sạch và đầy đủ hơn khi dùng `eta = 0.0 if self.cfg.static_evidence_mode == "raw_u16_count" else self.cfg.ds_aoi_eta`, thêm kiểm tra cửa sổ E2E ACK `has_e2e_ack_window_capacity(u, p_id)` khớp `inject_v67.py:96-105`, và đồng bộ thứ tự `transition.py` (`inject -> network -> move -> sense -> zhang_reward_and_penalty -> gcs_metrics -> observe`). - **Quyết định Hợp nhất (Chọn Fix B):** Áp dụng trọn vẹn bản vá `observations.py`, `delivery.py` và `transition.py` của Fix B. ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Legacy/optional branch has no isolated regression in V386; untested changes may break frozen parity and baseline..

## V385-W5-C12: Cụm lỗi Metrics & Thực nghiệm chưa được vá trong V385 (`dual_fidelity_eval.py`, `source_workload_v330.py`, `hello_data_experiment_v338.py`, `episode_metrics_v87.py`, `v177_model_metrics.py`)

- **V385 auditor:** HIGH, SHARED_CORE, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** - `uav_network/experiments/dual_fidelity_eval.py:67-95.
- **Phương án trong ZIP gốc:** #### `[V385-W5-C12]` Cụm lỗi Metrics & Thực nghiệm chưa vá trong V385 (5 file) - **So sánh A vs. B:** - `dual_fidelity_eval.py`: **Fix A** trả `p95_aoi = None` khi không có `aoi_samples_s` (đúng thống kê — không tính trung bình của phân vị!); **Fix B** thêm nhánh `if pooled: np.percentile(pooled, 95)` nhưng fallback về trung bình phân vị. **Hợp nhất:** `np.percentile(pooled, 95)` khi có `aoi_samples_s`, còn khi thiếu trả `None` (fail-closed như A); kết hợp `confirmation_precision_pct = 100.0 * tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else None` (B) và `mission_success_rate_pct` đòi hỏi `total_targets > 0 and targets_delivered >= total_targets and safety_violations == 0` (A=B). - `source_workload_v330.py`: Bọc `net.dims.data_header_us = 4328` trong `try ... finally` (A=B), băm seed độc lập `random.Random(f"v330:{seed}:{source}")` (A), trả `pdr_percent = None` khi `generated == 0 or overflow != 0` (B). - `hello_data_experiment_v338.py:130`: **Fix B** phát hiện `window_goodput_kbps` thiếu nhân `dt_s` và thiếu mask `None` khi `.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W5-C13: Lỗi tồn dư của `_normalize_prior_power_v385`: khởi tạo/reset `POWER_REF = 0.1 W` bị cắt ngọn khi `max_learned_power_w < 0.1 W` và giữ mặc định `0.5 W` ở các caller khác

- **V385 auditor:** MEDIUM, ACTIVE_NEIGHBOR82, `INCOMPLETE_V385_FIX`.
- **Vị trí tác giả chỉ ra:** - `scripts/gpu/train_one_hop_power_v365.py:71-72, 150-151, 401-402.
- **Phương án trong ZIP gốc:** #### `[V385-W5-C13]` Lỗi tồn dư `_normalize_prior_power_v385`: cắt ngọn `POWER_REF = 0.1 W` khi `max_learned_power_w < 0.1 W` & default `.5 W` - **So sánh A vs. B:** Đồng thuận 100% về `init_hello_w = float(fixed_h) if fixed_h is not None else min(POWER_REF, float(max_learned_power_w))` cho cả khởi tạo và reset. Đối với `_obs95` / `hop_observation95_v365`: **Fix B** yêu cầu truyền tường minh keyword-only `*, max_power_w: float` (ném `TypeError` nếu caller quên) — an toàn hơn fallback âm thầm `.5` của Fix A. - **Quyết định Hợp nhất (Hybrid A+B):** Áp dụng `init_hello_w`/`init_data_w` (A=B) + bắt buộc truyền tường minh `max_power_w` (Fix B) và cập nhật đầy đủ các caller (bao gồm `scripts/audit/compare_zhang_max_sum_v363.py:144`). ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W5-C14: Thiếu chia chuẩn hóa UQ8.8 (`/ 256.0`) và suy giảm `exp(-eta * age)` trong `mission_v288.py` và `mac_delivery_v383.py` khi `static_raw_count == 0`

- **V385 auditor:** HIGH, SHARED_CORE, `OPEN_UNFIXED_FROM_V382`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:64-74.
- **Phương án trong ZIP gốc:** #### `[V385-W5-C14]` Thiếu chia chuẩn hóa UQ8.8 (`/ 256.0`) và suy giảm `exp(-eta * age)` trong `mission_v288.py` & `mac_delivery_v383.py` - **So sánh A vs. B:** Cả hai chia `/ 256.0` khi `static_raw_count == 0` và áp dụng chiết khấu AoI nhất quán với `C06`. **Fix A** sạch hơn vì định tuyến cả `mission_v288.py` và `mac_delivery_v383.py` qua một hàm chuẩn duy nhất `_fuse_uq88_v364(...)` thay vì lặp lại logic giải mã ở 2 nơi. - **Quyết định Hợp nhất (Fix A):** Hợp nhất triệt để qua `_fuse_uq88_v364` (đã tích hợp sẵn trong diff `C01` và `C03`), áp dụng `_xue_eq9_discount_v386` từ `C06`. 1 quan sát UQ8.8 (`256`) cho đúng $m_T = 0.80, m_U = 0.20$ (triệt tiêu 100% phóng đại `256×`). ---.
- **Trạng thái kiểm chứng V386:** `PARTIAL_CPU_FIX`.
- **Đã sửa/đã làm:** UQ8.8 count /256 corrected in mission_v288; AoI age discount and MAC delivery are still separate incomplete model.
- **Bằng chứng:** 018_W5_UQ88_RED.log;019_W5_UQ88_GREEN.log.
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W5-C15: UAV chết bị ép `P_MIN = 0.025 W` nhưng vẫn tính vào `mean_p_hello_w`/`mean_p_data_w`, làm sập cổng kiểm định `compare_rf100_learner_v375.py`

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `NEW_REGRESSION`.
- **Vị trí tác giả chỉ ra:** - `scripts/gpu/train_one_hop_power_v365.py:260-269, 455-456.
- **Phương án trong ZIP gốc:** #### `[V385-W5-C15]` UAV chết bị ép `P_MIN = 0.025 W` nhưng vẫn tính vào `mean_p_hello_w`/`mean_p_data_w` - **Kiểm chứng mã nguồn V385 (`compare_rf100_learner_v375.py:61`):** Xác nhận dòng 61 thực sự kiểm tra `abs(r['energy_flight_j'] + r['radio_energy_j'] - r['energy_total_battery_drain_j']) > 0.05`, vốn sẽ fail khi UAV retire mất pin dự trữ nếu không so với `energy_total_consumed_j` — đúng như Fix A phát hiện! - **Quyết định Hợp nhất (Hybrid A+B, tách sang `one_hop_accounting_v386.py` để giữ `<= 500 LOC`):** [code proposal exists inside original V385 audit ZIP] [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `PARTIAL_CPU_FIX`.
- **Đã sửa/đã làm:** Per-world IDLE discount funded-only; UAV dead in power mean still untested.
- **Bằng chứng:** 005_W1_C01_initial.log.
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W5-C16: `metrics_v313.py` bỏ qua `v383_control_lost_total` qua reset khi kiểm tra tràn FIFO DSDV và bỏ sót 5 khóa DSDV trigger mới khi đổi tên cho Neighbor82

- **V385 auditor:** HIGH, ACTIVE_NEIGHBOR82, `NEW_REGRESSION`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:33-35, 76-77, 120-124.
- **Phương án trong ZIP gốc:** #### `[V385-W5-C16]` `metrics_v313.py` bỏ qua `v383_control_lost_total` qua reset & bỏ sót 5 khóa `all_at_stop_*` khi đổi tên cho Neighbor82 - **So sánh A vs. B:** Đồng thuận 100%. Fix B liệt kê tường minh đúng 5 khóa cần đổi tên (an toàn hơn `startswith` nếu tương lai thêm khóa mới). - **Quyết định Hợp nhất (A = B, dùng danh sách tường minh của B):** [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..

## V385-W5-C17: Vá dở dang phạt va chạm trong `zhang_no_shield_v284.py`: `_extra_swept_penalty_v306` vẫn phạt bậc hai $O(k^2)$ (`extra_pair += 2`) và có thể phạt đúp cùng UAV

- **V385 auditor:** HIGH, SHARED_CORE, `INCOMPLETE_V385_FIX`.
- **Vị trí tác giả chỉ ra:** - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:183-210.
- **Phương án trong ZIP gốc:** #### `[V385-W5-C17]` `_extra_swept_penalty_v306` trong `zhang_no_shield_v284.py` vẫn phạt bậc hai $O(k^2)$ & có thể phạt đúp cùng UAV - **So sánh A vs. B (đã đối chiếu `zhang_no_shield_v284.py:135-211`):** Fix A duyệt 30 cặp (`for i in range(6): for j in range(6):`); **Fix B** dùng 2 bitmask 6-bit `end_collided_mask` & `swept_collided_mask` với vòng lặp tam giác trên 15 cặp (`for j in range(i+1, 6)`), nhanh gấp đôi, đối xứng tuyệt đối và đảm bảo $S_{\text{swept}} \cap S_{\text{end}} = \emptyset$ qua `swept_collided_mask & (~end_collided_mask)`. - **Quyết định Hợp nhất (Chọn Fix B):** [code proposal exists inside original V385 audit ZIP] ---.
- **Trạng thái kiểm chứng V386:** `NOT_INDEPENDENTLY_VERIFIED`.
- **Đã sửa/đã làm:** No change for this exact allegation; V385 auditor recommendation not independently reproduced and validated on V386 CPU..
- **Bằng chứng:** No exact V386 RED/GREEN test for this ID..
- **Chưa đóng vì:** Requires reproducing exact claimed failure under the active effective config, then a relevant regression and source/paper parity check; not enough evidence to claim fix..
