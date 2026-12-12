# V394 — Sổ kiểm toán xuyên suốt 5 miền: đủ 111/111 lỗi (từ D1-01 đến D5-27)

> **Phạm vi chứng minh:** Báo cáo căn cứ trên chỉ mục kiểm toán gốc và 5 hồ sơ kết quả của các nhánh đã commit. `CPU_PASS` nghĩa là có xác minh phù hợp ở CPU; KHÔNG nghĩa là chứng nhận toàn repository hoặc CUDA. Nhiều mục chỉ có source review / regression, không tự nhận RED→GREEN riêng cho từng mục.

## Chốt danh sách, nguồn và trạng thái

- Tổng **111** ID duy nhất, so khớp tuyệt đối với `ORIGINAL_111_UNMODIFIED.csv` (SHA256 của 4 bản gốc D1, D2, D3, D5 đồng nhất).
- Miền 1 **22**; Miền 2 **21**; Miền 3 **21**; Miền 4 **20**; Miền 5 **27**.
- Theo hồ sơ từng miền: **90 CPU_PASS** (gồm hai mục D4-15/D4-16 sửa từ D3); **15 PARTIAL_CPU_PASS**; **4 DEFERRED**; **1 REJECTED_CONFLICT**; **1 NOT_REPRODUCED**.
- Mục `D5-EXTRA-01` được phát hiện ngoài 111 ban đầu; ghi riêng để không bóp méo mẫu số.
- Production dùng **Neighbor82** (Actor chọn người nhận/GCS); DSDV chỉ có nguồn kiểm thử/so sánh legacy. Không restore DSDV.
- Mã nguồn tích hợp đi từ V394 gốc tới Domain5 HEAD; từng patch và log được giữ nguyên trong `audit/domain1..domain5/`.

## Cách đọc một hồ sơ lỗi

Mỗi ID dưới đây gồm **vấn đề**, **nguyên nhân**, **bản sửa hoặc quyết định**, **trạng thái**, **bằng chứng có đường dẫn thật trong ZIP** và **giới hạn**. Vị trí `source_location_original` theo mã trước khi fix, số dòng có thể đã thay đổi; tra patch/grep nguồn hiện tại để xác minh.

## Miền 1 — 22 lỗi

### D1-01 — Battery-Depleted Stationary UAVs Excluded from Collision Penalties in Zhang No-Shield Mode

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `CRITICAL`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** No-shield bỏ qua UAV chết trong phép duyệt va chạm; không kiểm tra vật cản đứng yên.
- **Đã sửa / quyết định giữ nguyên:** Bỏ điều kiện loại UAV cạn pin trong _zhang_penalty_v284; xét dead UAV trong swept pairs.
- **Bằng chứng & giới hạn:** trước collision_count=0 dù cách 5 m; sau =1.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain1/D1_01_BEFORE.log`, `audit/domain1/D1_01_AFTER.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:120-122, 146-154 (_zhang_penalty_v284)
- **Đọc đầy đủ:** `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`; kế hoạch `audit/domain1/D1_OPTIMAL_FIX_PLAN_ORIGINAL.md`; bảng trạng thái `audit/domain1/RESULTS_22.json`.

### D1-02 — Energy Preflight Reserve Under-Estimates Actual Step Energy and Violates Mid-Step Exhaustion Invariant

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `CRITICAL`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Preflight ước lượng không đủ TX learned, RX/listening/ACK sidecar; writeoff quên bù Kahan.
- **Đã sửa / quyết định giữ nguyên:** Bổ sung bound theo công suất tối đa, RX/listen và 8 ACK sidecar, cộng margin 1e-5; bù Kahan chính xác.
- **Bằng chứng & giới hạn:** 2 ca fail->pass; đo lower bound năng lượng. Bảo thủ nên có thể retire sớm.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain1/D1_02_BEFORE.log`, `audit/domain1/D1_02_AFTER.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:45-53, 57-78
- **Đọc đầy đủ:** `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`; kế hoạch `audit/domain1/D1_OPTIMAL_FIX_PLAN_ORIGINAL.md`; bảng trạng thái `audit/domain1/RESULTS_22.json`.
- **Đối chiếu liên miền:** D5-15 (atomic radio debit), D5-17 (upper-bound still partial), D5-19 (Kahan) cập nhật kiểm chứng; CPU_PASS D1 không có nghĩa proof upper-bound mọi lịch ACK.

### D1-03 — Hard `device != 'cpu'` Guards Block CUDA Execution for Active V394 Features

- **Trạng thái:** `DEFERRED_GPU` — nhóm thống kê `DEFERRED`; mức `CRITICAL`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Nhiều validation cấm device CUDA ở mission_v80 và script; phụ thuộc D5 race/host-readback.
- **Đã sửa / quyết định giữ nguyên:** Cố ý CHƯA gỡ guard CPU: người dùng yêu cầu CPU ổn trước; GPU/CUDA driver không khả dụng.
- **PHẦN CHƯA SỬA / tại sao chưa sửa (hoặc tại sao bác bỏ):** D5-01 đã loại một phần CPU-only guard, nhưng V330 moving PHY vẫn cố ý chặn CUDA và runner còn CPU host-sync. Sandbox báo CUDA driver không có; không thể chạy tính đúng/sai, GPU-vs-CPU parity và race trên device; gỡ toàn bộ guard không có chứng cứ sẽ làm runtime fail/misreport. PHỤ THUỘC D5-01/D5-02.
- **Bằng chứng & giới hạn:** Chưa có CUDA parity, không thể gọi là fixed. Phải sửa D5 race + chạy CUDA riêng.
- **Chứng cứ trực tiếp:** chỉ đối chiếu source/kế hoạch và báo cáo; không gắn log RED→GREEN riêng cho mục này.
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:59-64, 80-84, 89-92, 95-97, 105-106, 109-113
- **Đọc đầy đủ:** `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`; kế hoạch `audit/domain1/D1_OPTIMAL_FIX_PLAN_ORIGINAL.md`; bảng trạng thái `audit/domain1/RESULTS_22.json`.
- **Đối chiếu liên miền:** D5-01 CPU-only restrictions parcialmente eased; CUDA vẫn chưa được xác minh.

### D1-04 — Zero-Copy Scratch Buffer Aliasing in `obstacle3_from_world_v332` Silently Overwrites Stored Observations

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `HIGH`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** obstacle3_from_world trả tensor view alias scratch Warp làm observation bước trước biến đổi.
- **Đã sửa / quyết định giữ nguyên:** Return copy=True để snapshot observation độc lập.
- **Bằng chứng & giới hạn:** quan sát cũ bị overwrite trước; test tensor immutability pass sau.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain1/D1_04_BEFORE.log`, `audit/domain1/D1_04_AFTER.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:152-162
- **Đọc đầy đủ:** `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`; kế hoạch `audit/domain1/D1_OPTIMAL_FIX_PLAN_ORIGINAL.md`; bảng trạng thái `audit/domain1/RESULTS_22.json`.
- **Đối chiếu liên miền:** D5-03 tiếp tục sửa scratch aliasing cho 4 helper FOV khác.

### D1-05 — Unbounded Out-of-AoI Drift (Missing Zhang Padding Area) & False Border-Cell Aliasing in `_observe_map_v79`

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `HIGH`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** No-shield cho phép XY trôi vô hạn ngoài AoI và clamp ô border khi observation ngoài vùng.
- **Đã sửa / quyết định giữ nguyên:** Thêm padding hữu hạn mặc định 200 m, clamp sau move, giữ penalty; ngoài AoI obs border=0.
- **Bằng chứng & giới hạn:** x=-300 trước giữ nguyên; sau chặn -200 m và phạt biên. Giới hạn padding là quyết định thiết kế.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain1/D1_05_BEFORE.log`, `audit/domain1/D1_05_AFTER.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:37-40, 84-87
- **Đọc đầy đủ:** `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`; kế hoạch `audit/domain1/D1_OPTIMAL_FIX_PLAN_ORIGINAL.md`; bảng trạng thái `audit/domain1/RESULTS_22.json`.

### D1-06 — Strict `<` vs Inclusive `<=` Building Boundary Mismatch & FP32 `x0 = x1 - vel * dt_s` Reconstruction Drift

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `HIGH`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Segment sweep dựng x0 từ x_end-v*dt làm sai khi velocity reset; dấu < bỏ sót tiếp xúc biên.
- **Đã sửa / quyết định giữ nguyên:** Lưu pos_prev_xy trước motion, dùng segment chính xác, check dấu <= cho tiếp xúc và dead stationary peers.
- **Bằng chứng & giới hạn:** 12 passed + 2 CUDA skipped trong nhóm motion; chưa test CUDA.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain1/P0_MOTION_PYTEST.log`, `audit/domain1/P0_MOTION_PYTEST2.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:135-137, 200-201, 210-215, 231-232, 241-242
- **Đọc đầy đủ:** `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`; kế hoạch `audit/domain1/D1_OPTIMAL_FIX_PLAN_ORIGINAL.md`; bảng trạng thái `audit/domain1/RESULTS_22.json`.

### D1-07 — Hardcoded `dt_s = 1.0` in `_safe_xy_v79`, `_pair_safe_v79`, `_move_v79` & Seconds-vs-Ticks Mismatch in `_reward_v79` / `transition.py`

- **Trạng thái:** `DEFERRED_FIXED_DT` — nhóm thống kê `DEFERRED`; mức `HIGH`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Các hàm legacy dùng đơn vị dt=1s trực tiếp; chuyển sang dt khác sẽ sai vận tốc/phạt/thời gian.
- **Đã sửa / quyết định giữ nguyên:** KHÔNG parameterize vì V394 có validation dt_s==1.0 và người dùng khóa dt=1s; cần thí nghiệm riêng để đổi.
- **PHẦN CHƯA SỬA / tại sao chưa sửa (hoặc tại sao bác bỏ):** Baseline V394 ràng buộc dt_s=1.0 giây. Kernel legacy còn dùng hằng số 1s và phép quy đổi giây/tick; sửa riêng 1 hàm sẽ làm không khớp MAC, sensing, reward và năng lượng. Chưa có yêu cầu thí nghiệm dt khác hay oracle xác minh; muốn hỗ trợ phải version hóa toàn bộ timebase.
- **Bằng chứng & giới hạn:** Source chứng minh hardcode, nhưng không phát sinh sai số dt ở baseline hiện tại; không sửa lan sang runner.
- **Chứng cứ trực tiếp:** chỉ đối chiếu source/kế hoạch và báo cáo; không gắn log RED→GREEN riêng cho mục này.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:25-30, 67-89, 133, 181-182, 192, 434-436, 454
- **Đọc đầy đủ:** `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`; kế hoạch `audit/domain1/D1_OPTIMAL_FIX_PLAN_ORIGINAL.md`; bảng trạng thái `audit/domain1/RESULTS_22.json`.
- **Đối chiếu liên miền:** D5-13 cũng chủ động không thay đổi kịch bản cố định 1000m/6 UAV/1s.

### D1-08 — Procedural Scene Generator Bugs (`scene_v240`) — CPU `UnboundLocalError` for Circles, GPU `half_len = 0.0` Off-Map/GCS-Clearance Bug, Blackout Cells-vs-Metres Mismatch, and CPU 2-Tuple Unpack Crash

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `HIGH`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** CPU scene_v240 UnboundLocalError và radius/circle_m vs grid cells sai; Warp circle bound/GCS radius sai.
- **Đã sửa / quyết định giữ nguyên:** Khởi tạo hx,hy circle và chuẩn hóa bán kính; Warp sửa exclusion hình học và blackout scaling.
- **Bằng chứng & giới hạn:** CPU scene từ exception sang pass; 64 Warp CPU worlds trước vi phạm biên, sau pass.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain1/D1_08_BEFORE.log`, `audit/domain1/D1_08_WARP_MANY_AFTER.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/environment/random_scene_v230.py:81-93, 135-142, 150
- **Đọc đầy đủ:** `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`; kế hoạch `audit/domain1/D1_OPTIMAL_FIX_PLAN_ORIGINAL.md`; bảng trạng thái `audit/domain1/RESULTS_22.json`.

### D1-09 — GPU Scene Generator Ignores `uav_initialization_id == 0` Under `scene_v240 != 0`, Bypasses `e`/`ep_id` Bounds Guard, and Uses FP32 for 50 m Spawn Separation

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `HIGH`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** scene_v240 luôn sinh spawn ngẫu nhiên ngay khi uav_initialization_id=0; thiếu ep ID limit và khoảng cách FP64.
- **Đã sửa / quyết định giữ nguyên:** Tách nhánh fixed/random, guard episode_id<524287 và ID world, dùng khoảng cách FP64.
- **Bằng chứng & giới hạn:** 2 regression fail->pass.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain1/D1_09_BEFORE.log`, `audit/domain1/D1_09_AFTER.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/kernels/random_scene_v230.py:73-120, 104, 148
- **Đọc đầy đủ:** `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`; kế hoạch `audit/domain1/D1_OPTIMAL_FIX_PLAN_ORIGINAL.md`; bảng trạng thái `audit/domain1/RESULTS_22.json`.

### D1-10 — Missing `if HAS_WARP:` Guards in `propulsion_energy_v393.py`, `energy_preflight_v383.py`, and `radio_energy_v383.py`

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `MEDIUM`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** @wp.func/@wp.kernel ở cấp module gây lỗi import khi thiếu Warp.
- **Đã sửa / quyết định giữ nguyên:** Guard HAS_WARP ở 4 module năng lượng/ACK, deferred import type và helper.
- **Bằng chứng & giới hạn:** subprocess giả lập không cài Warp trước AttributeError, sau import pass.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain1/D1_10_BEFORE.log`, `audit/domain1/D1_10_AFTER.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/kernels/propulsion_energy_v393.py:7-9
- **Đọc đầy đủ:** `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`; kế hoạch `audit/domain1/D1_OPTIMAL_FIX_PLAN_ORIGINAL.md`; bảng trạng thái `audit/domain1/RESULTS_22.json`.

### D1-11 — Stale `per_env_penalty[e]` Telemetry Leak on Blocked Environments & Dead-UAV Action Penalization in `_v215_post_reward_disk_excess_open`

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `MEDIUM`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** disk penalty blocked world giữ giá trị cũ; UAV chết vẫn bị phạt action.
- **Đã sửa / quyết định giữ nguyên:** Gán penalty=0 khi blocked, thêm battery guard và truyền battery từ world.
- **Bằng chứng & giới hạn:** penalty cũ 9.5 trước; sau =0, UAV dead không bị tính.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain1/D1_11_BEFORE.log`, `audit/domain1/D1_11_AFTER2.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/gpu/kernels/disk_penalty_v388.py:14-29, 39-43, 46-56
- **Đọc đầy đủ:** `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`; kế hoạch `audit/domain1/D1_OPTIMAL_FIX_PLAN_ORIGINAL.md`; bảng trạng thái `audit/domain1/RESULTS_22.json`.

### D1-12 — `_move_v79` Missing `failed[e]` Entry Guard and Asymmetric Phase-2 Depleted-UAV Pairwise Blind Spot

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `HIGH`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Legacy _move_v79 chạy ngay cả khi failed, phase 2 bỏ qua dead UAV có index thấp.
- **Đã sửa / quyết định giữ nguyên:** Fail-fast failed[e] từ đầu; kiểm tra mọi unordered UAV pair, dead stationary.
- **Bằng chứng & giới hạn:** failed world làm đổi v_safe trước, sau không đổi; kiểm thử hồi quy passed.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain1/D1_12_BEFORE.log`, `audit/domain1/D1_12_AFTER.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:104-108, 142-157
- **Đọc đầy đủ:** `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`; kế hoạch `audit/domain1/D1_OPTIMAL_FIX_PLAN_ORIGINAL.md`; bảng trạng thái `audit/domain1/RESULTS_22.json`.

### D1-13 — Inflated-AABB vs Euclidean Corner Geometry Mismatch in Rectangular Building Safety Checks & GPU/CPU Wall-Tolerance Parity Mismatch

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `MEDIUM`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** AABB nở margin tạo va chạm góc giả với hình chữ nhật, CPU/GPU không thống nhất dung sai tường.
- **Đã sửa / quyết định giữ nguyên:** Exact rounded rectangle segment/corner distance cho 2D CPU + Warp; thống nhất wall tolerance 1e-4m.
- **Bằng chứng & giới hạn:** góc cách 2.4m pass, 1.9m fail; 1ULP wall test pass. Chưa khẳng định 3D margin parity toàn phần.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain1/D1_13_BEFORE.log`, `audit/domain1/D1_13_WALL_AFTER.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:33-40, 45-63
- **Đọc đầy đủ:** `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`; kế hoạch `audit/domain1/D1_OPTIMAL_FIX_PLAN_ORIGINAL.md`; bảng trạng thái `audit/domain1/RESULTS_22.json`.

### D1-14 — `zhang_obstacle3_v332.py` Hardcoded `n != 10` Rejects Valid V240 15/20-Building Scenes & Unconditional `-buildings[idx, 3]` Negation

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `MEDIUM`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Obstacle adapter hardcode đúng 10 buildings; circular 4th field bị hiểu sai là -hy.
- **Đã sửa / quyết định giữ nguyên:** Adapter chấp nhận n>=1 và giữ 10 slots output; circle dùng khoảng cách radial thay vì rectangle.
- **Bằng chứng & giới hạn:** n=15 và circle radius test fail->pass; baseline 10 tòa nhà không đổi.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain1/D1_14_BEFORE.log`, `audit/domain1/D1_14_AFTER.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:54, 114, 146-147 (vs gpu/mission_v79_parameters.py:76)
- **Đọc đầy đủ:** `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`; kế hoạch `audit/domain1/D1_OPTIMAL_FIX_PLAN_ORIGINAL.md`; bảng trạng thái `audit/domain1/RESULTS_22.json`.

### D1-15 — Selective Reset Leaks in `reset_world_v67` (`q_expiry` Segment 0 Unwiped; `rng` Reuses `hello_due` Draw)

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `MEDIUM`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** reset chọn lọc bỏ sót q_expiry; RNG legacy không advance initial draw.
- **Đã sửa / quyết định giữ nguyên:** Clear q_expiry tất cả slot ở env reset; advance MAC RNG riêng legacy, giữ mode-2 Neighbor82.
- **Bằng chứng & giới hạn:** 2 ca reset/legacy RNG pass sau, non-reset env giữ nguyên.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain1/D1_15_BEFORE.log`, `audit/domain1/D1_15_FULL_AFTER.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:115-116, 133-136, 212-217 *(secondary note: mission_v79_reset_obs.py:33-107 does not clear scratch v_safe/candidates, which are overwritten on step 1)*
- **Đọc đầy đủ:** `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`; kế hoạch `audit/domain1/D1_OPTIMAL_FIX_PLAN_ORIGINAL.md`; bảng trạng thái `audit/domain1/RESULTS_22.json`.

### D1-16 — Velocity Not Zeroed Upon Mid-Step Battery Exhaustion, Leaking Non-Zero Velocity for Dead UAVs for 1 Step

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `MEDIUM`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Pin về 0 giữa step làm radio chết nhưng velocity vẫn khác 0 trong state.
- **Đã sửa / quyết định giữ nguyên:** Set velocity XY=0 khi depleted cho cả Warp legacy/shield/no-shield và CPU.
- **Bằng chứng & giới hạn:** chạy cùng test trên V394 original: FAIL; nhánh patch: PASS.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain1/D1_16_BEFORE_ORIGINAL.log`, `audit/domain1/D1_16_AFTER.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:35-50, 82-98
- **Đọc đầy đủ:** `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`; kế hoạch `audit/domain1/D1_OPTIMAL_FIX_PLAN_ORIGINAL.md`; bảng trạng thái `audit/domain1/RESULTS_22.json`.

### D1-17 — Dead Steady-Level Propulsion Calculation (3 Redundant `wp.sqrt`) in `_move_nominal_force_accel_v393`

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `LOW`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Gia tốc mover dư thừa phép tính Zeng blade/ind/par không sử dụng.
- **Đã sửa / quyết định giữ nguyên:** Bỏ các phép tính chết, giữ công suất có accel hiện có.
- **Bằng chứng & giới hạn:** kiểm tra source và hồi quy năng lượng, không có benchmark throughput định lượng.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain1/D1_16_18_REGRESSIONS.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:88-95
- **Đọc đầy đủ:** `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`; kế hoạch `audit/domain1/D1_OPTIMAL_FIX_PLAN_ORIGINAL.md`; bảng trạng thái `audit/domain1/RESULTS_22.json`.

### D1-18 — CPU `transition.py` Continues Computing and Debiting Energy for Already-Dead UAVs

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `LOW`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** CPU legacy vẫn gọi uav_step_energy_j và thao tác pin cho UAV đã chết.
- **Đã sửa / quyết định giữ nguyên:** Skip nhánh dead trước propulsion debit, set radio và vel zero.
- **Bằng chứng & giới hạn:** kiểm tra control-flow và 16 energy regressions pass; chưa có monkeypatch call-count độc lập.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain1/D1_16_18_REGRESSIONS.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/environment/transition.py:236-251
- **Đọc đầy đủ:** `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`; kế hoạch `audit/domain1/D1_OPTIMAL_FIX_PLAN_ORIGINAL.md`; bảng trạng thái `audit/domain1/RESULTS_22.json`.

### D1-19 — Hardcoded Zeng Propulsion Constants and Zhang Penalty Weights (`30.0`, `20.0`) Ignore Config Overrides

- **Trạng thái:** `PARTIAL_CPU_PASS` — nhóm thống kê `PARTIAL_CPU_PASS`; mức `LOW`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Trọng số reward 30/20 và các hằng số Zeng hardcode thay vì params.
- **Đã sửa / quyết định giữ nguyên:** Đã thêm zhang_omega3/zhang_omega4, wire vào cả endpoint+sweep; chưa port Zeng struct configurability.
- **PHẦN CHƯA SỬA / tại sao chưa sửa (hoặc tại sao bác bỏ):** Phần Zhang penalty 30/20 đã tham số hóa và test override CPU PASS, nhưng hệ số Zeng trong Warp propulsion còn literal. Đổi toàn bộ mô hình lực đẩy thành configurable cần API/đơn vị chuẩn và ablation hiệu chuẩn, nếu sửa cục bộ có thể làm sai energy budget so với V394.
- **Bằng chứng & giới hạn:** test override reward 45/25 PASS; hằng số Zeng ở Warp vẫn hardcode => chưa khắc phục triệt để.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain1/D1_19_BEFORE.log`, `audit/domain1/D1_19_AFTER.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/kernels/propulsion_energy_v393.py:17-25
- **Đọc đầy đủ:** `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`; kế hoạch `audit/domain1/D1_OPTIMAL_FIX_PLAN_ORIGINAL.md`; bảng trạng thái `audit/domain1/RESULTS_22.json`.
- **Đối chiếu liên miền:** D5-27 xác nhận PA slope configurable ở debit; mô hình Zeng tổng thể vẫn chưa parameterize.

### D1-20 — Unclamped Negative `joules` in `debit_battery_v388` Silently Charges Battery

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `LOW`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** debit_battery_v388 nhận joules âm và làm tăng pin.
- **Đã sửa / quyết định giữ nguyên:** Guard joules<=0.
- **Bằng chứng & giới hạn:** trước battery 100 -> 149.95; sau giữ 100.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain1/D1_20_BEFORE.log`, `audit/domain1/D1_20_AFTER.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/gpu/kernels/battery_debit_v388.py:6-16
- **Đọc đầy đủ:** `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`; kế hoạch `audit/domain1/D1_OPTIMAL_FIX_PLAN_ORIGINAL.md`; bảng trạng thái `audit/domain1/RESULTS_22.json`.

### D1-21 — Legacy `commit_retirement_v252` Post-MAC Retirement Hazard

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `LOW`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Hàm legacy commit_retirement_v252 nếu gọi sau MAC gây retirement sai thời điểm.
- **Đã sửa / quyết định giữ nguyên:** Disable/fail-closed legacy API; V394 dùng snapshot_preflight_v383 + commit_retirement_v383.
- **Bằng chứng & giới hạn:** trước phát lỗi API kernel không rõ nghĩa; sau RuntimeError hướng tới API đúng.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain1/D1_21_BEFORE.log`, `audit/domain1/D1_21_AFTER.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/gpu/kernels/mission_energy_v252.py:24-33
- **Đọc đầy đủ:** `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`; kế hoạch `audit/domain1/D1_OPTIMAL_FIX_PLAN_ORIGINAL.md`; bảng trạng thái `audit/domain1/RESULTS_22.json`.

### D1-22 — CPU `building_segment_hits` Strict 4-Tuple Unpack & Sub-`1e-12` Shirley-Chiu Parity

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `LOW`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** CPU unpack strict 4 cột bỏ tùy chọn cylinder 5; Shirley-Chiu near-zero vector dùng exact zero.
- **Đã sửa / quyết định giữ nguyên:** Unpack b[:4], threshold norm<1e-12.
- **Bằng chứng & giới hạn:** 5 tuple trước lỗi, sau pass; near-zero được xác nhận qua source, chưa stress numeric exhaustive.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain1/D1_22_BEFORE.log`, `audit/domain1/D1_22_AFTER.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/environment/rect_geometry_v234.py:59-61
- **Đọc đầy đủ:** `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`; kế hoạch `audit/domain1/D1_OPTIMAL_FIX_PLAN_ORIGINAL.md`; bảng trạng thái `audit/domain1/RESULTS_22.json`.

## Miền 2 — 21 lỗi

### D2-01 — Mutual Exclusion of Zhang Eq. (16) MAX Fusion and Xue Eq. (9) AoI Freshness Decay

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `CRITICAL`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Code cấm Zhang MAX + Xue AoI (eta>0), mặc dù raw counts đã giữ provenance riêng.
- **Đã sửa / quyết định giữ nguyên:** Cho phép MAX + AoI nếu static_raw_count=True; từ chối tổ hợp UQ8.8 không có eta và provenance sai.
- **Bằng chứng & giới hạn:** Khởi tạo/validation RED->GREEN; baseline V394 vẫn eta=0 theo frozen scenario.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain2/D2_01_09_BEFORE.log`, `audit/domain2/D2_01_09_AFTER.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py:15-16, 183-184
- **Đọc đầy đủ:** `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`; kế hoạch `audit/domain2/D2_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain2/STATUS_21.json`.

### D2-02 — Xue Eq. (9) Upload-Time Mass Discounting Replaced by Continuous Post-Delivery EWMA Count Decay; `ledger_rx_age_s` Dead in Warp

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `CRITICAL`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Hợp nhất EWMA suy giảm sau khi giao gói và không sử dụng ledger_rx_age_s tại thời điểm nhận.
- **Đã sửa / quyết định giữ nguyên:** Thêm fusion_v395; chiết khấu bằng exp(-eta*receive_delay) một lần, giải mã số đếm tương đương và giữ snapshot GCS qua thời gian.
- **Bằng chứng & giới hạn:** m(F): .8*0.5=.4; hai nguồn MAX=.8 và SUM=.88; không tự decay khi t=999. CUDA chưa thử.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain2/D2_02_05_BEFORE.log`, `audit/domain2/D2_10_11_AFTER_EXTRA.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:163, 173
- **Đọc đầy đủ:** `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`; kế hoạch `audit/domain2/D2_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain2/STATUS_21.json`.
- **Đối chiếu liên miền:** D5-04 chuyển ledger_rx_age_s sang FP32, hỗ trợ Xue upload AoI.

### D2-03 — Xue Verification-Disallowed-in-Blackout Constraint (`C3 / Eq. 18`) Violated in `mission_v288.py` and `_reward_v79`

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `CRITICAL`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** V288 thưởng khám phá dựa vào map chỉ tồn tại trên UAV dù không giao về GCS trong blackout.
- **Đã sửa / quyết định giữ nguyên:** Cờ enforce_xue_blackout_c3_v395 mặc định True: reward dùng DS tại GCS; local-only không còn xác minh.
- **Bằng chứng & giới hạn:** Test riêng: local-only 0, có GCS 1; giữ Zhang-only ablation riêng để so sánh.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain2/D2_03_07_10_BEFORE.log`, `audit/domain2/D2_03_07_10_AFTER.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:48-89 (_compute_zhang_reward_v288)
- **Đọc đầy đủ:** `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`; kế hoạch `audit/domain2/D2_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain2/STATUS_21.json`.
- **Đối chiếu liên miền:** D5-EXTRA-01 sửa GCS reward-once gate; kịch bản Xue-C3 vẫn bật.

### D2-04 — `mission_v288.py` and `gcs_information_gain_v387.py` Omit `exp(-eta * age)` Decay in UQ8.8 Mode

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `CRITICAL`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Reward V288/GCS getter quên eta khi đọc UQ8.8/DS; có nguy cơ thưởng dù thông tin đã cũ.
- **Đã sửa / quyết định giữ nguyên:** Cùng fusion_v395 (eta) cho V288 và GCS information gain; chặn trùng r_tp.
- **Bằng chứng & giới hạn:** Kiểm thử công thức và hồi quy; chưa có independent reward gradient sensitivity trên nhiều eta.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain2/D2_10_11_AFTER_EXTRA.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:48-89, 130-135
- **Đọc đầy đủ:** `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`; kế hoạch `audit/domain2/D2_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain2/STATUS_21.json`.

### D2-05 — Hardcoded `aoi_ewma=True` in `WarpParallelMissionV79.__init__` Breaks `static_raw_count=True`, Kills Monotonic MAC Branch & Causes 256× Amplification

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `CRITICAL`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** World V79 hardcode aoi_ewma=True, branch raw-count không được phép, gây diễn giải UQ8.8 sai 256x.
- **Đã sửa / quyết định giữ nguyên:** World dùng (not static_raw_count), bỏ NotImplemented raw; bộ nguồn cung cấp monotonie counts và ACK generation.
- **Bằng chứng & giới hạn:** Test thực 18 bước: 102 DATA, 102 E2E ACK, overflow0; 3 ca packet-level RAW/UQ8.8 pass; chỉ seed44 một kịch bản.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain2/D2_02_05_BEFORE.log`, `audit/domain2/D2_05_06_12_DELIVERY_E2E_GREEN.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:148
- **Đọc đầy đủ:** `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`; kế hoạch `audit/domain2/D2_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain2/STATUS_21.json`.

### D2-06 — 256× UQ8.8 Scaling Inflation & Unbounded EWMA Oscillation / Hover Farming in `gcs_max_gain_v364` / `peer_max_gain_v364`

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `CRITICAL`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** MAX gain dùng số đếm UQ8.8 như integer thật và mất chống lặp/dao động tại nhiều origin.
- **Đã sửa / quyết định giữ nguyên:** Bộ nhớ HWM pos/neg mỗi cell; gain tăng chỉ khi vượt mức cao nhất, UQ8.8 chia 256 đúng.
- **Bằng chứng & giới hạn:** Gói trùng/nguồn mới không tăng HWM; 256 raw = 1 count. Các counters lưu trên GPU device.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain2/D2_05_06_12_DELIVERY_TEST.log`, `audit/domain2/D2_05_06_12_DELIVERY_E2E_GREEN.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:182-204
- **Đọc đầy đủ:** `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`; kế hoạch `audit/domain2/D2_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain2/STATUS_21.json`.

### D2-07 — Target Discovery Oscillation Farming (`once_per_cell=0`), False-Positive Payment & Double-Rewarding in `mission_v288.py`

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `CRITICAL`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Nhận thưởng lặp khi crossing rồi uncrossing, trả thưởng false alarm và cộng đồng thời r_tp + Zhang bonus.
- **Đã sửa / quyết định giữ nguyên:** Neighbor82 default once-per-cell=True, truth gate, Xue C3, r_tp=0, fail closed nếu dùng V288+rtp khác 0.
- **Bằng chứng & giới hạn:** Test không thưởng local/false/repeat; old Zhang Eq28 recrossing chỉ khi ablation explicit.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain2/D2_03_07_10_BEFORE.log`, `audit/domain2/D2_07_PRODUCTION_ANTIFARM_REGRESSION.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:79-88, 144-147, 168-171
- **Đọc đầy đủ:** `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`; kế hoạch `audit/domain2/D2_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain2/STATUS_21.json`.

### D2-08 — `gcs_information_gain_v387.py` CUDA Device-Mismatch Crash, Synchronous `.numpy()` Stall, Side-Effecting Getter & Missing `done[e]` Guard

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `HIGH`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Getter gcs_information_gain đọc `.numpy()` mỗi bước gây CPU/GPU stall và thay đổi state khi gọi lặp.
- **Đã sửa / quyết định giữ nguyên:** Hợp nhất trực tiếp Warp, reduce tensor trên device; cache last_ep,last_step và reset chọn lọc.
- **Bằng chứng & giới hạn:** Nhiều lần đọc cùng tick trả cached value; next tick mới update; không đo CUDA throughput vì chưa có driver.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain2/D2_08_INITIAL_REGRESSION.log`, `audit/domain2/D2_08_AFTER.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - scripts/gpu/gcs_information_gain_v387.py:34, 56-70
- **Đọc đầy đủ:** `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`; kế hoạch `audit/domain2/D2_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain2/STATUS_21.json`.

### D2-09 — Persistent Scratch Buffer Aliasing Silently Overwrites Stored Observations in `zhang_local_ds_v280.py` and `zhang_eq26_footprint_v287.py`

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `HIGH`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Observation localDS55/footprint95 trả view vào scratch buffer, bước sau overwrite dữ liệu bước trước.
- **Đã sửa / quyết định giữ nguyên:** Trả copy=True cho cả hai output; snapshot bất biến.
- **Bằng chứng & giới hạn:** Cả hai trường hợp alias RED->GREEN trên CPU.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain2/D2_01_09_BEFORE.log`, `audit/domain2/D2_01_09_AFTER.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py:58-70
- **Đọc đầy đủ:** `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`; kế hoạch `audit/domain2/D2_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain2/STATUS_21.json`.

### D2-10 — Missing Per-UAV Blackout AoI Counter $\theta_t^k$ (Xue Eq. 8, 15, 20) & Unmasked Blackout TX in Legacy `WarpParallelMissionV79`

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `HIGH`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Thiếu per-UAV blackout dwell theta, legacy V79 không lọc send intention theo action mask và lưu stale dest nếu failed.
- **Đã sửa / quyết định giữ nguyên:** Thêm theta/norm, reset chọn lọc, penalty opt-in; V79 dùng unfailed mask resolver; xóa stale dest=-1.
- **Bằng chứng & giới hạn:** theta 5 bước=5, norm 5/30; 2 env selective reset; fail/mask phải không gửi. Blackout penalty mặc định 0 để giữ reward baseline.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain2/D2_03_07_10_BEFORE.log`, `audit/domain2/D2_10_TX_FAIL_CLOSED_AFTER.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py:203-210
- **Đọc đầy đủ:** `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`; kế hoạch `audit/domain2/D2_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain2/STATUS_21.json`.

### D2-11 — Post-Delivery Decay in `_reward_v79` Drops `tp_active` While `tp` Remains Latched, Causing Mission-Success vs. Reward Divergence

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `HIGH`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** tp_active bị gỡ sau khi DS decay xuống dưới ngưỡng, trong khi tp mission latch không mất.
- **Đã sửa / quyết định giữ nguyên:** Bỏ unlink true-positive trong reward decay; chỉ quản lý false-positive unlatch hợp lệ.
- **Bằng chứng & giới hạn:** Sửa source + hồi quy 512 PASS; chưa có dedicated test GCS TP latch decay nhiều lần.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain2/FINAL_D2_D1_NEIGHBOR82_CPU_REGRESSIONS.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:423-462 (_reward_v79)
- **Đọc đầy đủ:** `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`; kế hoạch `audit/domain2/D2_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain2/STATUS_21.json`.

### D2-12 — `mac_delivery_v383.py` Drops Novel EWMA Observations from Gain Metrics, Lets Stale Confirming Uploads Claim Zero-Delay AoI Bonus & Non-EWMA Timestamp Desync

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `HIGH`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Timestamp last-receive/latest không phân biệt gói mới thực sự kích hoạt bằng chứng, EWMA gen mới vẫn có thể lạm dụng novelty.
- **Đã sửa / quyết định giữ nguyên:** Tách gcs_trigger_gen/rx_us; accepted gain theo tăng count; stale packet không lùi gcs_latest, E2E true.
- **Bằng chứng & giới hạn:** Test many origins, older novel packet and EWMA gen without higher counts; GCS latest monotonic.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain2/D2_05_06_12_DELIVERY_TEST.log`, `audit/domain2/D2_05_06_12_DELIVERY_E2E_GREEN.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:157-212
- **Đọc đầy đủ:** `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`; kế hoạch `audit/domain2/D2_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain2/STATUS_21.json`.

### D2-13 — `dempster_shafer.py` Sentinel Bypass (`gen_ts_s < 0`), Missing `eta` Validation, Rejuvenation Discounting, Negative Mass Leak & Uncapped Single-FA Confirmation

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `MEDIUM`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** CPU DS không bỏ sentinel gen=-1, thiếu eta validation và mass cap cho một false alarm.
- **Đã sửa / quyết định giữ nguyên:** Bỏ slot chưa xác nhận, eta>=0, clamp mass, mặc định max_mass=.8 (uncapped None explicit), UQ8.8 validate.
- **Bằng chứng & giới hạn:** 5 hàm CPU test red/green, historical raw likelihood test chuyển explicit max_mass=None.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain2/D2_BELIEF_BEFORE.log`, `audit/domain2/D2_13_14_AFTER.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/belief/dempster_shafer.py:183, 220-230, 233-254, 279-292, 311-312, 342-358
- **Đọc đầy đủ:** `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`; kế hoạch `audit/domain2/D2_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain2/STATUS_21.json`.

### D2-14 — `v149_ds_reference.py` Independent `n_eff_cap=25` Clamping Destroys Zhang Eq. (17), Unshifted FP64 Underflow Crash & Silent NaN Propagation

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `MEDIUM`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** FP64 reference dùng cap n_eff=25 sai lệch Eq17; thiếu log-shift và kiểm tra NaN/negative.
- **Đã sửa / quyết định giữ nguyên:** StableDSOptions default cap=None, log-domain stable shift, kiểu float64 nội bộ, lỗi NaN/negative fail-fast.
- **Bằng chứng & giới hạn:** Thử 30/25 counts, near-singular, NaN; không khẳng định parity tất cả GPU/cap modes.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain2/D2_BELIEF_BEFORE.log`, `audit/domain2/D2_13_14_AFTER.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/v149_ds_reference.py:20-39
- **Đọc đầy đủ:** `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`; kế hoạch `audit/domain2/D2_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain2/STATUS_21.json`.

### D2-15 — Default `confirm_th=0.90` & `ds_uncertainty_ceiling=0.20` Drift from Zhang (2024) Table II ($\tau=0.95$, No Ceiling)

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `MEDIUM`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Code default tau=.90 và uncertainty_ceiling=.20 không khớp Zhang tau=.95 không gate phụ.
- **Đã sửa / quyết định giữ nguyên:** Đổi defaults .95/1.0 tại GPUWorldV79Params và DS correlation helper; explicit YAML/user override giữ nguyên.
- **Bằng chứng & giới hạn:** Cấu hình Neighbor82 hiệu lực đã in tau=.95, ceiling=1.0; YAML cũ chưa bị sửa.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain2/D2_15_20_BEFORE.log`, `audit/domain2/D2_BASELINE_FIXES_V2.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:88-89
- **Đọc đầy đủ:** `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`; kế hoạch `audit/domain2/D2_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain2/STATUS_21.json`.

### D2-16 — `_ds_v79` Missing Negative/NaN Input Guards, FP32 Asymmetric Cancellation (`mf != me`) & `_deng_norm_v79` `1e-7` Cutoff

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `MEDIUM`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** DS Warp thiếu guard negative/NaN; FP32 hủy chữ số khi logmf != logme; Deng bỏ hạng thấp ở 1e-7.
- **Đã sửa / quyết định giữ nguyên:** wp.float64 log evidence internals (fp32 output), validation, giảm cutoff entropy 1e-30, cập nhật call ABI.
- **Bằng chứng & giới hạn:** Đối chiếu oracle asymmetric 10000/13684, invalid count, full CPU regressions; CUDA chưa chạy.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain2/D2_16_BEFORE.log`, `audit/domain2/D2_16_AFTER4.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_ds.py:15-24, 27-61
- **Đọc đầy đủ:** `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`; kế hoạch `audit/domain2/D2_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain2/STATUS_21.json`.

### D2-17 — `ds_correlation_mitigation.py` Hardcodes SUM Fusion, Freezes `indep_pos_hits` on Hover & Never Clears `uav_pos_mask`

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `MEDIUM`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Mitigator dùng SUM bất chấp Zhang MAX, hover không tăng independent count sau cooldown, mask positive không clear.
- **Đã sửa / quyết định giữ nguyên:** Thêm fusion_mode=zhang_max default, last_indep_pos_step, mask clear khi net negative evidence chiếm ưu thế.
- **Bằng chứng & giới hạn:** Test 11 ticks cooldown 5 -> 3 independent observations, support negative mask release.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain2/D2_BELIEF_BEFORE.log`, `audit/domain2/D2_17_21_AFTER.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/belief/ds_correlation_mitigation.py:108-124, 132-134, 149-151
- **Đọc đầy đủ:** `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`; kế hoạch `audit/domain2/D2_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain2/STATUS_21.json`.

### D2-18 — Sensing RNG Hazards: Legacy `_sense_visible_v79` Overflow & FoV Coupling, Silent RNG Stream Switch in `sensing_v267.py` & Unchecked Bitfield Packing

- **Trạng thái:** `PARTIAL_CPU_PASS` — nhóm thống kê `PARTIAL_CPU_PASS`; mức `MEDIUM`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** RNG legacy dùng int32 XOR có rủi ro overflow/coupling FoV; bitfield không mask, alias khi episode>524287.
- **Đã sửa / quyết định giữ nguyên:** Per-cell draw độc lập + mask 13/19/11/3/9 bits, sensor mode truyền explicit; FoV common-cell parity CPU.
- **PHẦN CHƯA SỬA / tại sao chưa sửa (hoặc tại sao bác bỏ):** Đã mask bitfield và có draw per-cell, nhưng khóa episode 19-bit có thể alias nếu episode>=524288; scene_v240 hiện guard giới hạn, không có key encoding phổ quát an toàn ngoài miền đó. Không có CUDA để chứng minh common-random-number/bit parity; thay encoding thay đổi RNG và kết quả nghiên cứu.
- **Bằng chứng & giới hạn:** Supported key-domain tests PASS; episode>=524288 vẫn có thể alias do 19-bit field (ngoài scene_v240 guard), CUDA CRN parity chưa thử.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain2/D2_18_RNG_AFTER.log`, `audit/domain2/D2_18_19_07_FOCUSED.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:226, 272
- **Đọc đầy đủ:** `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`; kế hoạch `audit/domain2/D2_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain2/STATUS_21.json`.
- **Đối chiếu liên miền:** D5 không mở rộng RNG episode key ngoài ngưỡng 19-bit.

### D2-19 — UQ8.8 Fixed-Point Saturation Ceiling (`255.996`) When `ds_aoi_eta == 0.0` and Zero-Trap Underflow Below `0.001953`

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `MEDIUM`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** UQ8.8 saturates 65535 khi eta=0 và decay quá nhỏ làm lượng dương thành 0 vĩnh viễn.
- **Đã sửa / quyết định giữ nguyên:** Cấm UQ8.8 eta0 (yêu cầu raw-count), giữ ít nhất 1 LSB khi lượng dương nhưng làm tròn 0.
- **Bằng chứng & giới hạn:** Lặp sensing sau t=400s vẫn positive>=1 LSB; dtype bounded ushort.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain2/D2_01_09_BEFORE.log`, `audit/domain2/D2_18_19_07_FOCUSED.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:285-298
- **Đọc đầy đủ:** `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`; kế hoạch `audit/domain2/D2_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain2/STATUS_21.json`.

### D2-20 — Domain Boundary Inconsistency at `x == 1000.0` / `y == 1000.0` Across Sensing, Local DS & Blackout Kernels

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `LOW`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** x=y=1000 được kẹp sang ô19 dù domain DS là [0,1000).
- **Đã sửa / quyết định giữ nguyên:** Dùng >=1000 ngoài domain trong sensor/local map; unknown thay vì alias ô biên.
- **Bằng chứng & giới hạn:** Test local DS x=1000 -> unknown (F=0,U=1), source half-open; blackout shape contract giữ nguyên.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain2/D2_15_20_BEFORE.log`, `audit/domain2/D2_BASELINE_FIXES_V2.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:215, 218
- **Đọc đầy đủ:** `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`; kế hoạch `audit/domain2/D2_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain2/STATUS_21.json`.

### D2-21 — Harness & Utility Validation / Hardcoding Bugs (`peer_ds_evidence_v340.py`, `aoi_metrics.py`, `coverage_metrics.py`, `keyed_rng.py`, `gimbal_cone.py`)

- **Trạng thái:** `PARTIAL_CPU_PASS` — nhóm thống kê `PARTIAL_CPU_PASS`; mức `LOW`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Peer harness hardcode 24 steps, coverage index không validate, keyed RNG overflow, AoI dt=1, gimbal bool.
- **Đã sửa / quyết định giữ nguyên:** Peer harness chấp nhận steps/device param; validate dt/bounds/dedup/uint32; gimbal slew validation.
- **PHẦN CHƯA SỬA / tại sao chưa sửa (hoặc tại sao bác bỏ):** CPU helpers và validation đã được test. Harness peer-then-mule vẫn cấp phát World ở CPU; chưa có đường GPU end-to-end và test throughput/parity của harness; tự đổi device có thể làm hỏng replay/metadata.
- **Bằng chứng & giới hạn:** CPU helpers PASS; run_peer_then_mule_v340 vẫn chọn device=cpu, GPU harness/eval chưa port nên chưa toàn phần.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain2/D2_BELIEF_BEFORE.log`, `audit/domain2/D2_17_21_AFTER.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - scripts/gpu/peer_ds_evidence_v340.py:52, 61, 66, 69, 82
- **Đọc đầy đủ:** `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`; kế hoạch `audit/domain2/D2_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain2/STATUS_21.json`.

## Miền 3 — 21 lỗi

### D3-01 — Decode-Time Gain Evaluation in `_source_frame_sinr_v319` Retroactively Erases Interference From Dead/Blackout Radios and Permits Mid-Frame Blackout Bypass

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `HIGH`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Dùng gain tại thời điểm kết thúc khung làm mất nhiễu đã phát và có thể nhận dữ liệu sau blackout.
- **Đã sửa / quyết định giữ nguyên:** Tích phân P_rx(t)=P_tx,gain(t) theo mỗi lát PHY, tích phân nhiễu cùng kênh, fail-closed khi tín hiệu ngắt.
- **Bằng chứng & giới hạn:** Test gain đổi trong khung và chồng lấn 3/7,3/8; không đồng nhất với pinned UavNetSim decode-time gain trên kênh động.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain3/P0_PHY_BEFORE_VALID.log`, `audit/domain3/P0_PHY_CROSS_AFTER2.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:9-40, 147-161; phy_v67.py:178-191
- **Đọc đầy đủ:** `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`; kế hoạch `audit/domain3/D3_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain3/STATUS_21.json`.

### D3-02 — `apply_source_snapshot_policy_v330` Caches Stale Non-Zero Gains Across Blackout-Zone Crossings and Radio Death for Up to 100 ms

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `HIGH`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Snapshot 100 ms/1m giữ link cũ dù blackout/radio chết trong giữa khoảng làm mới.
- **Đã sửa / quyết định giữ nguyên:** Chuyển zero-gain/positive ngay, radio chết xóa gain và cache timestamp; duy trì lịch 10ms.
- **Bằng chứng & giới hạn:** Biên sự kiện kiểm tra ở 10ms thay vì event-by-event SimPy.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain3/P0_PHY_BEFORE_VALID.log`, `audit/domain3/P2_TOPOLOGY_AFTER.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/gpu/kernels/phy_motion_v330.py:56-88 (specifically lines 71–83)
- **Đọc đầy đủ:** `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`; kế hoạch `audit/domain3/D3_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain3/STATUS_21.json`.

### D3-03 — `_source_overlap_energy_v384` Hardcodes `{1, 6, 11}` Buckets, Mis-Isolates Non-Multichannel Diagnostics, and Charges RX Listen Energy Across All 3 Channels Simultaneously

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `HIGH`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Năng lượng nghe/CCA cộng cả 3 kênh và sai điều kiện chồng phổ khi các radio chọn kênh khác.
- **Đã sửa / quyết định giữ nguyên:** Dùng selected CCA channel và abs(ch1-ch2)<5, nhiễu RX chỉ cộng phát đúng kênh, giữ TX/RX half duplex.
- **Bằng chứng & giới hạn:** Đã kiểm tra ch1, ch3/7 có chồng, ch3/8 không chồng, và busy RX theo một kênh.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain3/P0_PHY_BEFORE_VALID.log`, `audit/domain3/P0_PHY_CROSS_AFTER2.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:70-101, 104-110, 118-130
- **Đọc đầy đủ:** `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`; kế hoạch `audit/domain3/D3_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain3/STATUS_21.json`.

### D3-04 — `_source_overlap_energy_v384` Subtracts Static `ack_tx_w_v383` Instead of Latched `ack_sidecar_w_v392`, Corrupting Diagnostic `rx_interf_energy`

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `MEDIUM`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Năng lượng tín hiệu ACK sidecar bị tính theo công suất fallback chứ không phải công suất lúc bắt đầu.
- **Đã sửa / quyết định giữ nguyên:** `ack_sidecar_w_v392` đã chốt theo slot, dùng chính xác trong tích phân desired/interference.
- **Bằng chứng & giới hạn:** ACK ở 0.5W x 0.01gain x100µs cho exposure 0.5, nhiễu0.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain3/D3_04_21_14_GREEN.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:94-95, 130
- **Đọc đầy đủ:** `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`; kế hoạch `audit/domain3/D3_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain3/STATUS_21.json`.

### D3-05 — `_v337_main_tx_w` Ignores Latched ACK Power in `s.frame_tx_power` in `route_mode in (0, 1)` Without HELLO/DATA Power Control

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `MEDIUM`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Main ACK ST_TX_ACK trong route mode legacy đọc power thiết lập lại, không đọc frame latched.
- **Đã sửa / quyết định giữ nguyên:** `_v337_main_tx_w` dùng frame_tx_power khi ST_TX_ACK ở mọi route mode.
- **Bằng chứng & giới hạn:** Test legacy frame_tx_power 0.4W -> output 0.4W.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain3/P1_ENERGY_FOCUSED3.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/gpu/kernels/frame_rf_v383.py:6-14; mac_v67.py:227-239, 249
- **Đọc đầy đủ:** `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`; kế hoạch `audit/domain3/D3_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain3/STATUS_21.json`.

### D3-06 — Hardcoded PA Slope `5.0e-6` (`η = 0.20`) Across 11 Active Kernel Expressions Violates Energy Conservation if PA Efficiency or `pa_dc_w` Changes

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `HIGH`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Hệ số chuyển công suất PA bị mã hóa cứng 5e-6 trong 11 đường PHY/MAC active.
- **Đã sửa / quyết định giữ nguyên:** Thêm pa_static_w,pa_slope cho params/SimDims, thay 11 vị trí dùng dims.pa_slope; validation số hữu hạn.
- **Bằng chứng & giới hạn:** Test slopes 1/5/7 có debit khác nhau; các kernel legacy không nhận SimDims còn là giới hạn D3-13.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain3/P1_ENERGY_FOCUSED3.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:32, 40 (5.e-6)
- **Đọc đầy đủ:** `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`; kế hoạch `audit/domain3/D3_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain3/STATUS_21.json`.
- **Đối chiếu liên miền:** D5-27 kiểm tra PA slope được dùng trong main radio debit; legacy kernel D3-13 còn hạn chế.

### D3-07 — `phy_v67.py` `_in_blackout_v67` Uses `if bo_stride > 0:` Instead of Column Count, Causing OOB Memory Read on 2-Column Per-Env Arrays and Dropping Column 2 on Shared 3-Column Arrays

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `HIGH`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** _in_blackout_v67 kiểm tra bo_stride để đọc radius per-row, làm mất radius khi shared (M,3) stride0.
- **Đã sửa / quyết định giữ nguyên:** Dùng shape[1]>=3 để chọn radius per-row; giữ unit radius theo shape.
- **Bằng chứng & giới hạn:** Shared 2x3 blackout test đúng; source validation shape.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain3/P0_PHY_BEFORE_VALID.log`, `audit/domain3/P0_PHY_CROSS_AFTER2.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:60 (NumPy) vs. 143-145 (Warp)
- **Đọc đầy đủ:** `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`; kế hoạch `audit/domain3/D3_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain3/STATUS_21.json`.

### D3-08 — `roof_diffraction_v250.py` Uses 2D Horizontal Projection (Overestimating Fresnel `v` on Steep 3D Links), Returns `0.0 dB` Inside Building Footprints, and Hardcodes Wavelength

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `HIGH`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Nhiễu xạ rooftop lấy 2D horizontal thay slant 3D, bỏ qua đoạn truyền qua nội thất mái.
- **Đã sửa / quyết định giữ nguyên:** Viết lại `roof_diffraction_v250.py`, slant ray, h_perp, λ nguồn UavNetSim, interior-footprint, Warp/NumPy parity.
- **Bằng chứng & giới hạn:** 7 pass 1 CUDA skip; vẫn chỉ single-dominant-edge xấp xỉ, không chứng minh mô hình nhiều cạnh.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain3/P0_ROOF_AFTER.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py:13, 30-49, 54-90
- **Đọc đầy đủ:** `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`; kế hoạch `audit/domain3/D3_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain3/STATUS_21.json`.

### D3-09 — `phy_v67.py` CPU/Warp Parity Divergence on `rooftop_knife_edge` With Cylinders and Missing Physical-Coordinate Endpoint Sorting in NumPy

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `MEDIUM`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** CPU/Warp rooftop có xử lý khác nhau với cylinder, hướng đầu mút khiến sai số float32.
- **Đã sửa / quyết định giữ nguyên:** Host rejects cylinder trong rooftop mode; Warp fail-closed cylinder; xếp thứ tự đầu mút trước geometry intersection.
- **Bằng chứng & giới hạn:** Kiểm tra code reject và các rooftop reciprocal tests; CUDA parity chưa chạy.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain3/P3_LEGACY_PHY_IMPORT_CHECK.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:77-89, 195-211
- **Đọc đầy đủ:** `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`; kế hoạch `audit/domain3/D3_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain3/STATUS_21.json`.

### D3-10 — Legacy `phy.py` Warp Kernel Has Wrong `g0` (+0.0945%), Broken FP32 Reciprocity, Missing `z >= 0` Vertical Check, and Out-of-World Blackout Clamping

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `MEDIUM`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** `kernels/phy.py` legacy dùng gain g0 lệch pinned nguồn, clamp ngoài bản đồ và thiếu lower z/reciprocity.
- **Đã sửa / quyết định giữ nguyên:** Dùng source UavNetSim g0 và NLoS, reject outside blackout, thêm z>=0, sort XYZ đầu mút trước kiểm tra vật cản.
- **Bằng chứng & giới hạn:** NumPy và Warp legacy 7 radio đối chiếu FP32/đảo đầu mút, 17 historical tests pass.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain3/P3_LEGACY_PHY_IMPORT_CHECK.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/gpu/kernels/phy.py:25, 67-68, 96, 166-167, 187, 230-247
- **Đọc đầy đủ:** `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`; kế hoạch `audit/domain3/D3_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain3/STATUS_21.json`.

### D3-11 — CPU Reference `communication/channel.py` Deviates From UavNetSim-v1 PHY (Peak vs. Overlap SINR, Single-Lock RX, Single-Channel, Missing `radio_alive`, Unlatched TX Power)

- **Trạng thái:** `PARTIAL_CPU_PASS` — nhóm thống kê `PARTIAL_CPU_PASS`; mức `MEDIUM`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** CPU reference `communication/channel.py` không loại dead TX, power không chốt, chỉ một kênh và SINR nhiễu đỉnh.
- **Đã sửa / quyết định giữ nguyên:** Sửa radio_alive, channel overlap, tx-frame-power latch, ACK channel; giữ peak-lock legacy để tránh phá nghiệm thu cũ.
- **PHẦN CHƯA SỬA / tại sao chưa sửa (hoặc tại sao bác bỏ):** CPU reference mới sửa alive, channel và công suất chốt, nhưng vẫn dùng peak single-lock SINR thay vì tích phân theo đoạn giao nhau và bộ nhận nhiều lock. Chưa dựng đủ trace so sánh trên cùng thứ tự sự kiện với UavNetSim, port vội sẽ làm thay đổi benchmark legacy.
- **Bằng chứng & giới hạn:** Chưa port tích phân overlap 10% nhiều lock và source-multi-channel full parity cho NumPy reference; không tuyên bố tương đương UavNetSim.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain3/D3_11_CPU_REFERENCE_PARTIAL.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/communication/channel.py:6-27, 94-112, 129, 159
- **Đọc đầy đủ:** `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`; kế hoạch `audit/domain3/D3_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain3/STATUS_21.json`.
- **Đối chiếu liên miền:** D4-02/D4-08 còn thiếu exhaustive source packet trace parity.

### D3-12 — `radio_energy_v383.py:57` Computes `actual[e, u]` Without Kahan Compensation `comp[e, u]`, Causing Battery-Ledger Drift Near Depletion

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `MEDIUM`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Radio actual spend bị min(battery,joules), bỏ qua số dư hiệu dụng Kahan compensation.
- **Đã sửa / quyết định giữ nguyên:** Giới hạn actual bằng max(0,battery-comp), funded RX fraction clamp 0..1.
- **Bằng chứng & giới hạn:** Test battery=.08 comp=.03 => actual=.05 và battery về 0.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain3/P1_ENERGY_FOCUSED3.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:57, 63-66
- **Đọc đầy đủ:** `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`; kế hoạch `audit/domain3/D3_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain3/STATUS_21.json`.

### D3-13 — Uncalled Legacy Energy Kernels (`radio_listen_v345.py`, `ack_power_v373.py`, `hello_power_v337.py`, `data_power_v343.py`) Remain Importable With Active Defects

- **Trạng thái:** `PARTIAL_CPU_PASS` — nhóm thống kê `PARTIAL_CPU_PASS`; mức `LOW`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** 4 kernel energy legacy không gọi ở đường active, nhưng dead battery, RX union và API thiếu giới hạn pin tối đa / PA scalar.
- **Đã sửa / quyết định giữ nguyên:** Thêm dead/overflow guard cho listen, TX union khi có, funded energy min, ACK âm airtime guard; giữ nguyên ABI 4 kernel.
- **PHẦN CHƯA SỬA / tại sao chưa sửa (hoặc tại sao bác bỏ):** Bốn energy kernel legacy chưa dùng trên production, API cũ không nhận đủ PA slope/e_max_j và một nhánh ACK còn dùng 5e-6. Đã thêm guard/capping ở các ca tương thích; muốn xóa sai số còn lại phải thay API + callers + hồi quy legacy, không có kiểm thử tương ứng.
- **Bằng chứng & giới hạn:** Các test legacy và API cũ pass; nhánh ACK legacy vẫn 5e-6 và không có e_max_j (không thể sửa đầy đủ mà không thêm API), đây là legacy-only.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain3/D3_13_LEGACY_ENERGY_GREEN.log`, `audit/domain3/D3_13_BACKWARD_COMPAT_FIX.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** radio_listen_v345.py:22-33; ack_power_v373.py:29-38; hello_power_v337.py:29-33; data_power_v343.py:23-27
- **Đọc đầy đủ:** `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`; kế hoạch `audit/domain3/D3_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain3/STATUS_21.json`.
- **Đối chiếu liên miền:** D5-15 thay main radio debit hai pha; các kernel cũ D3-13 vẫn legacy.

### D3-14 — Hardcoded 6-UAV / `gcs_id == 6` Topology in `gcs_rf_v323.py`, `phy_motion_v330.py`, and `mission_v80.py`

- **Trạng thái:** `PARTIAL_CPU_PASS` — nhóm thống kê `PARTIAL_CPU_PASS`; mức `MEDIUM`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Các kernel RF và launcher ghi cứng 6/7 radio dù MAC network có n_uav biến đổi.
- **Đã sửa / quyết định giữ nguyên:** GCS RF index shape-1, prediction kernel dùng radio_n, buffers dynamic/n_radio ở V80, 4/8 test.
- **PHẦN CHƯA SỬA / tại sao chưa sửa (hoặc tại sao bác bỏ):** GCS RF standalone cho 4/8 UAV đã cải thiện, nhưng full mission observation, reward, actor action shape, launcher và replay ABI vẫn 6 UAV/7 radio. Chuyển đồng loạt thành topology biến đổi cần thay hợp đồng training và GPU memory sizing; chưa có regression multi-swarm.
- **Bằng chứng & giới hạn:** Kernel standalone 4/8 pass; toàn kịch bản observation, reward, actor ABI vẫn thiết kế 6 UAV, chưa port toàn world.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain3/D3_04_21_14_GREEN.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** gcs_rf_v323.py:18; phy_motion_v330.py:27, 30, 47; mission_v80.py:151-155
- **Đọc đầy đủ:** `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`; kế hoạch `audit/domain3/D3_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain3/STATUS_21.json`.
- **Đối chiếu liên miền:** D4-10 và D5-13 tiếp tục xác nhận full mission 6 UAV cố định.

### D3-15 — Missing `if HAS_WARP:` Guards in `ack_rf_v383.py`, `radio_energy_v383.py`, and `ack_carry_energy_v392.py` Crash Non-Warp Imports

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `MEDIUM`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Import Warp-only symbols/decorators ở top-level làm import fail khi không cài Warp.
- **Đã sửa / quyết định giữ nguyên:** Dời imports của 8 modules vào if HAS_WARP, giữ state metadata guard; test subprocess force sys.modules[warp]=None.
- **Bằng chứng & giới hạn:** 8/8 modules import thành công; chưa chứng minh mọi package trong repo import được không Warp.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain3/D3_15_GUARD_POST_REGRESSION.log`, `audit/domain3/P3_LEGACY_PHY_IMPORT_CHECK.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** ack_rf_v383.py:4, 9, 16; radio_energy_v383.py:9; ack_carry_energy_v392.py:7
- **Đọc đầy đủ:** `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`; kế hoạch `audit/domain3/D3_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain3/STATUS_21.json`.

### D3-16 — `phy_motion_v330.py` `predict_rf_pose_v330` Extrapolates Unclamped 2D Linear Positions Without World-Boundary or Acceleration-Profile Alignment

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `MEDIUM`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** RF moving pose nội suy XY không kiểm tra finite và clamp world bounds khi shield được bật.
- **Đã sửa / quyết định giữ nguyên:** Kernel `predict_rf_pose_clamped_v396` có isfinite, clamp nếu safety shield, giữ out-of-bounds khi Zhang no-shield.
- **Bằng chứng & giới hạn:** Cấu hình 4/8 UAV: x995,v20,half -> clamp1000 vs no-shield1005. Một số nonfinite ở pos chưa phải scope.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain3/D3_04_21_14_GREEN.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/gpu/kernels/phy_motion_v330.py:25-31
- **Đọc đầy đủ:** `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`; kế hoạch `audit/domain3/D3_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain3/STATUS_21.json`.

### D3-17 — `_sum_interf_v67` Reads Main-Frame Channel Instead of Locked Direct-ACK Channel When `rx_lock_direct_ack == 1`

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `MEDIUM`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Interference khi RX lock là ACK tra kênh main frame thay vì kênh ACK latched.
- **Đã sửa / quyết định giữ nguyên:** `_sum_interf_v67` chuyển wanted channel sang ACK khi rx_lock_direct_ack; các kênh phát khác xét overlap.
- **Bằng chứng & giới hạn:** Lock ACK ch6, interferer ch6 => nhận đúng 0.001W.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain3/P1_ENERGY_FOCUSED3.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:57, 64
- **Đọc đầy đủ:** `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`; kế hoạch `audit/domain3/D3_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain3/STATUS_21.json`.

### D3-18 — `energy_full_step_preflight` Reserve (`full_step_reserve_j`) Under-Reserves Mode-2 Concurrent ACK Sidecars and Bare V80 `radio_rx_power_w_v345`

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `MEDIUM`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Dự trữ điện năng cả bước không tính ACK sidecar đồng thời hoặc max(RX,TX) ở V80.
- **Đã sửa / quyết định giữ nguyên:** Thêm override `radio_power_w` cho conservative reserve; dùng max TX/RX + concurrent ACK slots, loại reserve trùng ở V345.
- **Bằng chứng & giới hạn:** Có case RX10W, PA1, ACK slots >0; giới hạn có thể over-retire, chưa có exhaustive safety proof.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain3/P1_RESERVE_AFTER.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:166-175; radio_energy_v383.py:25, 32, 44-45
- **Đọc đầy đủ:** `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`; kế hoạch `audit/domain3/D3_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain3/STATUS_21.json`.

### D3-19 — `radio_energy_v383.py` & `ack_carry_energy_v392.py` Edge-Case Accounting Bugs (FP32 Tiny-Negative Sticky Overflow, Missing `radio_alive` Guard on Direct-ACK Carry, Cross-Window `tx_p` Drift)

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `MEDIUM`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Báo overflow khi joules âm cỡ rounding, carry ACK từ radio chết, đổi TX power giữa slices của cùng window.
- **Đã sửa / quyết định giữ nguyên:** Tolerance -1e-6 clamp về 0, guard ACK radio_alive, reject mixed-window tx_power, Kahan funded debit.
- **Bằng chứng & giới hạn:** Tiny negative không overflow, -1e-4 fault; không thay base power không xóa accumulator.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain3/P1_ENERGY_FOCUSED3.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** radio_energy_v383.py:54-56; ack_carry_energy_v392.py:24-31; events_v67.py:157, 161-164, 430, 434-437
- **Đọc đầy đủ:** `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`; kế hoạch `audit/domain3/D3_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain3/STATUS_21.json`.

### D3-20 — `communication/common.py:is_in_blackout` Lacks Out-of-World Manhattan Bounds Guard Present in `phy_v67.py`

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `LOW`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** `is_in_blackout` NumPy Manhattan clamp ngoài 1km vào ô biên tạo blackout giả.
- **Đã sửa / quyết định giữ nguyên:** Fail closed out-of-map [0,W*cell), dùng math.floor.
- **Bằng chứng & giới hạn:** Ngoài rìa -10/1000m -> False, các ô đúng vẫn True.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain3/D3_20_BORDER_PASS.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/communication/common.py:224-227 vs. phy_v67.py:55, 138
- **Đọc đầy đủ:** `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`; kế hoạch `audit/domain3/D3_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain3/STATUS_21.json`.

### D3-21 — `_accumulate_rf_v383` Lacks `radio_alive` Guard on `target` Loop

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `LOW`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Frame đã lưu exposure vẫn có thể decode nếu máy phát bị vô hiệu ở cuối frame.
- **Đã sửa / quyết định giữ nguyên:** Skip dead TX ở tích phân và _source_frame_sinr_v319 return0 nếu TX hoặc RX đã chết.
- **Bằng chứng & giới hạn:** Test RED 30000 SINR -> GREEN 0 sau chết TX, vẫn xử lý loss theo packet events.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain3/D3_04_21_14_REPRO.log`, `audit/domain3/D3_04_21_14_GREEN.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:15-24
- **Đọc đầy đủ:** `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`; kế hoạch `audit/domain3/D3_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain3/STATUS_21.json`.

## Miền 4 — 20 lỗi

### D4-01 — `_start_v67` Attempt-Table Overflow Spin & Missing Mid-Loop `s.overflow[e]` Abort

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `HIGH`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Trong `_start_v67`, khi `dims.route_mode == 2` và `_source_attempt_bucket_v318(...) < 0`, hàm gán `s.overflow[e] = wp.uint8(1)` và `return` sớm **sau khi** đã ghi đè `rx_interf_energy`/`rx_rf_exposure_v383` (174–175), tăng `stats_retransmit_started_v393` (193) và `q_upstream_ttl` (194–196), đồng thời để nguyên `s.state[e, tx] == ST_BACKOFF`, `s.deadline[e, tx] == t_min`. Vì `_step_v67_lane` chỉ kiểm tra `s.overflow[e]` ở đầu kernel (`events_v67.py:137`) mà không kiểm tra trong `while ev <= max_ev:`, lane chọn lại đúng `t_min` và quay vòng tới `ev == max_ev`. Tương tự, overflow từ `_prepare_starts_v93`, `_v315_ctrl_enqueue`, `_v315_seen_trigger`, `_v324_enqueue_source_phy_ack` cũng không dừng vòng lặp.
- **Đã sửa / quyết định giữ nguyên:** Preflight attempt-cap before changing frame/TTL; stop event loop on overflow
- **Bằng chứng & giới hạn:** Chỉ xác minh trên CPU, giới hạn parity xem báo cáo Miền 4.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain4/P0_P1_RED_VALID.log`, `audit/domain4/P0_P1_GREEN_A2.log`, `audit/domain4/D4_OVERFLOW_DIRECT_FIRST.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:169-206
- **Đọc đầy đủ:** `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`; kế hoạch `audit/domain4/D4_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain4/STATUS_20.json`.

### D4-02 — Simultaneous-Event Radio-Index Tie-Breaking Bias & Single-Loop Phase Interleaving in `_step_v67_lane`

- **Trạng thái:** `PARTIAL_CPU_PASS` — nhóm thống kê `PARTIAL_CPU_PASS`; mức `HIGH`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** `_step_v67_lane` chạy 6 pha phụ thuộc nhân quả trong cùng một vòng lặp `for r in range(dims.n_radio):` (`233-308`), và chạy `_arm_idle_v67` (`415`) bên trong vòng lặp phát (`310-415`). Radio chỉ số nhỏ (`r0 < r1`) bị cảm biến kênh trước khi `r1` kết thúc TX, phát direct ACK trước khi `r1` kết thúc TX hoặc tham gia `ready_mask`, và vào `ST_DIFS` trước khi `r1` gọi `_start_v67`.
- **Đã sửa / quyết định giữ nguyên:** Barrier-based ordered TX-finish/listen/timer/start/arm event schedule; CPU timeline tests pass, no exhaustive randomized radio-ID permutation/CUDA
- **PHẦN CHƯA SỬA / tại sao chưa sửa (hoặc tại sao bác bỏ):** Các event barrier đã xác nhận một số timeline CPU, nhưng chưa stress mọi phép hoán vị radio ID và trường hợp nhiều TX/ACK/CCA trùng microsecond trên CUDA; không thể kết luận radio-index invariance/SimPy source parity cho mọi lịch.
- **Bằng chứng & giới hạn:** Barrier-based ordered TX-finish/listen/timer/start/arm event schedule; CPU timeline tests pass, no exhaustive randomized radio-ID permutation/CUDA
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain4/P0_EVENT_PHASES_SECOND.log`, `audit/domain4/D4_REAL_NEIGHBOR82_18_STEP.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:233-308, 310-415
- **Đọc đầy đủ:** `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`; kế hoạch `audit/domain4/D4_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain4/STATUS_20.json`.

### D4-03 — Mid-Flight `hello_dv_*` Buffer Overwrite & Torn Snapshot Missing `hello_dv_seq`

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `HIGH`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Mỗi radio chỉ có 1 bộ đệm `s.hello_dv_{seq,hop,dist,mask}[e, r, :]` cho khung HELLO đang bay. Dù TX-start đã gọi `_v315_snapshot_hello`, ba điểm enqueue/trigger trong `routing_v312.py` (`147`, `174`, `311`) vẫn gọi `_v315_snapshot_hello` mà không kiểm tra `ST_TX`. Nghiêm trọng hơn, `events_v67.py:275-286` ghi đè `hello_dv_{hop,dist,mask}` khi `hello_due <= t_min` (`neighbor82_v377 == 0`) mà **không cập nhật `hello_dv_seq`**, tạo snapshot bị xé (seq cũ ghép với hop/dist mới).
- **Đã sửa / quyết định giữ nguyên:** TX-start DSDV DV snapshot only; guard in-flight HELLO immutability
- **Bằng chứng & giới hạn:** Chỉ xác minh trên CPU, giới hạn parity xem báo cáo Miền 4.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain4/P3_D4_TARGETED_A2.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py:147, 170-174, 311
- **Đọc đầy đủ:** `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`; kế hoạch `audit/domain4/D4_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain4/STATUS_20.json`.

### D4-04 — `route_mode == 2` Retry-Budget Reset on Transient Route Loss & Unbounded Duplicate Retransmission

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `HIGH`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Trong UavNetSim (`drone.py:336`, `csma_ca.py:171`), `number_retransmission_attempt[drone_id]` gắn bền vững theo `(gói, nút)` và không bao giờ reset. Trong Warp `event_queue_v383.py:113`, mất tuyến tạm thời xóa `s.retries[e, r] = 0`; khi tuyến hồi phục, cả `_select_routable_slot_v67` lẫn nhánh timeout (`events_v67.py:358, 389`) chỉ kiểm tra `s.retries` mà không kiểm tra `source_attempt_count >= dims.max_retx`, cấp thêm hạn mức retry mới và cho phép bản sao relay trùng lặp phát vượt quá `max_retx`.
- **Đã sửa / quyết định giữ nguyên:** Packet-scoped attempt budgets survive temporary route loss; bounded retry and no fictitious retransmission
- **Bằng chứng & giới hạn:** Chỉ xác minh trên CPU, giới hạn parity xem báo cáo Miền 4.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain4/P1_RETRY_AFTER3.log`, `audit/domain4/D4_OVERFLOW_DIRECT_FIRST.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:100-115
- **Đọc đầy đủ:** `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`; kế hoạch `audit/domain4/D4_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain4/STATUS_20.json`.

### D4-05 — `_qpush_v67` Eviction Unconditionally Clears `pending_valid` for Already-Transmitted DATA & Skips Legacy `pdr_expiry`

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `HIGH`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Khi `_qpush_v67` đẩy một gói DATA nguồn ra khỏi hàng đợi đầy để nhường chỗ cho `PKT_E2E_ACK`, đoạn `140–150` đã kiểm tra `q_upstream_ttl == 0` cho `pdr_expiry_v308` nhưng đoạn `151–159` lại xóa `s.pending_valid` vô điều kiện (làm hỏng việc nhận E2E ACK nếu bản sao đã truyền tới relay đi tiếp được đến GCS). Đồng thời nhánh `pdr_cohort_v308_enabled[e] == 0` không cập nhật vòng `pdr_expiry` legacy.
- **Đã sửa / quyết định giữ nguyên:** Only evicting never-TX source DATA clears E2E pending; already-attempted packet retains custody
- **Bằng chứng & giới hạn:** Chỉ xác minh trên CPU, giới hạn parity xem báo cáo Miền 4.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain4/P0_P1_RED_VALID.log`, `audit/domain4/P0_P1_GREEN_A2.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:130-160
- **Đọc đầy đủ:** `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`; kế hoạch `audit/domain4/D4_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain4/STATUS_20.json`.

### D4-06 — DSDV Relay `visited`-Bitmask Loop Rejection & `max_hops` Cap Diverge from UavNetSim DSDV in `route_mode == 2`

- **Trạng thái:** `PARTIAL_CPU_PASS` — nhóm thống kê `PARTIAL_CPU_PASS`; mức `MEDIUM`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** UavNetSim DSDV (`drone.py:439`, `dsdv_routing_table.py:39-51`) không dùng bitmask `visited` và không có trần `max_hops`, chỉ kết thúc vòng lặp bằng `current_ttl >= n_drones + 1` (đã có tại `event_finish_v383.py:210`). Warp kiểm tra thêm `hops <= dims.max_hops` và bit `visited` ngay cả trong `route_mode == 2`, làm tắt hop ACK và ép nút phát đốt MAC retry.
- **Đã sửa / quyết định giữ nguyên:** DSDV DATA relay no local visited/max_hops early blocking; E2E ACK retains loop guard. Upstream packet-trace parity not fully proved. DSDV is not production routing
- **PHẦN CHƯA SỬA / tại sao chưa sửa (hoặc tại sao bác bỏ):** Đường DSDV legacy đã nới visited/max_hops cho DATA; upstream packet-level parity trong mọi queue/topology chưa được chứng minh. Production là Neighbor82, nên không bật lại DSDV; còn sót chỉ ở đường so sánh/legacy, cần event-trace oracle UavNetSim.
- **Bằng chứng & giới hạn:** DSDV DATA relay no local visited/max_hops early blocking; E2E ACK retains loop guard. Upstream packet-trace parity not fully proved. DSDV is not production routing
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain4/P2_PDR_CHUNK_AFTER2.log`, `audit/domain4/V38_V39_RESEARCH_CPU_FIRST.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:221-223, 270-273
- **Đọc đầy đủ:** `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`; kế hoạch `audit/domain4/D4_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain4/STATUS_20.json`.

### D4-07 — Post-`ST_IDLE` `_frame_airtime_v67` Call Corrupts `ST_TX_ACK` SINR in `route_mode == 2`

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `MEDIUM`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Dòng 78 đã tính đúng `finished_us = _frame_airtime_v67(s, dims, e, tx)` trước khi dòng 105 đặt `s.state[e, tx] = wp.int8(ST_IDLE)`. Dòng 119 (và 175) gọi lại `_frame_airtime_v67` khi state đã là `ST_IDLE`, khiến nhánh `ST_TX_ACK` bị bỏ qua và trả về 328–2216 µs thay vì 120 µs (`TX_MAC_ACK_US`), thổi phồng SINR gấp 2.7×–18.5×.
- **Đã sửa / quyết định giữ nguyên:** Use finished frame duration before state mutation in source SINR
- **Bằng chứng & giới hạn:** Chỉ xác minh trên CPU, giới hạn parity xem báo cáo Miền 4.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain4/P2_PDR_CHUNK_AFTER2.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:78, 105, 119, 175
- **Đọc đầy đủ:** `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`; kế hoạch `audit/domain4/D4_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain4/STATUS_20.json`.

### D4-08 — Direct PHY ACK Interrupts Bypass `source_listen_poll_due` (1 µs) & `wait_idle_channel` (20 µs)

- **Trạng thái:** `PARTIAL_CPU_PASS` — nhóm thống kê `PARTIAL_CPU_PASS`; mức `MEDIUM`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Với DATA/HELLO ở `route_mode == 2`, `mac_v67.py:255-262` đặt `source_listen_poll_due[e, rx] = s.now[e] + 1`, để tại `t + 1` đóng băng backoff và vào chu kỳ `wait_idle_channel` 20 µs. Ngược lại, `_v316_start_source_direct_ack` cưỡng ép về `ST_IDLE` ngay tại `t_min` mà không đặt `source_listen_poll_due`, giúp listener bỏ qua hoàn toàn cơ chế thăm dò 20 µs của UavNetSim (`csma_ca.py:188-209`).
- **Đã sửa / quyết định giữ nguyên:** Direct hop ACK introduces 1us source-listener poll after main TX contenders; no full same-timestamp adversarial parity matrix
- **PHẦN CHƯA SỬA / tại sao chưa sửa (hoặc tại sao bác bỏ):** Đã chèn poll direct-ACK 1us sau phân xử main TX; chưa tạo exhaustive adversarial matrix với cùng timestamp, channel busy và nhiều sidecar ACK để xác minh chính xác thứ tự CCA/listener/ACK; test CPU smoke không thay thế full PHY/MAC event parity.
- **Bằng chứng & giới hạn:** Direct hop ACK introduces 1us source-listener poll after main TX contenders; no full same-timestamp adversarial parity matrix
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain4/P0_EVENT_PHASES_SECOND.log`, `audit/domain4/D4_REAL_NEIGHBOR82_18_STEP.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:306-318
- **Đọc đầy đủ:** `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`; kế hoạch `audit/domain4/D4_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain4/STATUS_20.json`.

### D4-09 — CSMA/CA DIFS-Interrupt Backoff Redraw & Cross-Frame Frozen-Backoff Carryover

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `MEDIUM`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** (1) UavNetSim (`csma_ca.py:70-71, 148-154`) rút backoff 1 lần trước DIFS và giữ nguyên nếu bị ngắt trong DIFS; Warp trì hoãn rút `_rand_slot_v67` tới cuối DIFS nên mỗi lần ngắt DIFS lại rút mới. (2) Ở lần thử đầu (`retries == 0`), `active_slot == -1` trong suốt `ST_DIFS`/`ST_BACKOFF`, nên khi khung đầu hàng đợi hết hạn hoặc bị `PKT_E2E_ACK`/HELLO chen ngang, `frozen`/`backoff_rem` bị rò rỉ sang khung khác.
- **Đã sửa / quyết định giữ nguyên:** Packet-owned DIFS backoff selected before DIFS, frozen through interrupts; owner PID separate storage, no new descriptors
- **Bằng chứng & giới hạn:** Chỉ xác minh trên CPU, giới hạn parity xem báo cáo Miền 4.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain4/P1_DIFS_BACKOFF_FIRST.log`, `audit/domain4/P3_D4_TARGETED_A2.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:78-106
- **Đọc đầy đủ:** `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`; kế hoạch `audit/domain4/D4_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain4/STATUS_20.json`.

### D4-10 — Hardcoded 6-UAV / 7-Radio Constants Break Parameterized Swarm Sizes (`n_uav != 6`)

- **Trạng thái:** `PARTIAL_CPU_PASS` — nhóm thống kê `PARTIAL_CPU_PASS`; mức `MEDIUM`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** `mission_v89_hello_peer.py` viết cứng `if tx < 6:`, `for peer in range(6):`; `mission_v79.py` launch cứng `(self.envs, 7)` và `(self.envs, 6)`; `dest_v341.py` viết cứng `range(6)` và `code == 7`; `neighbor_hello_v377.py` từ chối `sender_id > 6` dù định dạng wire `!BBH` chứa được `0..255`.
- **Đã sửa / quyết định giữ nguyên:** Stand-alone 8-UAV HELLO codec/V89 telemetry working; full mission actor and some reward kernels still hardcode six UAVs
- **PHẦN CHƯA SỬA / tại sao chưa sửa (hoặc tại sao bác bỏ):** HELLO codec và nhận diện 8 UAV chỉ pass dạng standalone; actor/motion/reward/obs/full world vẫn hardcode 6 UAV, 7 radio. Để generalize phải đổi tensor shapes và action schema, có nguy cơ phá checkpoint; chưa triển khai variant 8-UAV end-to-end.
- **Bằng chứng & giới hạn:** Stand-alone 8-UAV HELLO codec/V89 telemetry working; full mission actor and some reward kernels still hardcode six UAVs
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain4/P3_D4_TARGETED_A2.log`, `audit/domain4/P3_TOPOLOGY_ABI_AFTER3.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v89_hello_peer.py:25, 67, 70 (and mission_v79.py:340, 342, 387)
- **Đọc đầy đủ:** `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`; kế hoạch `audit/domain4/D4_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain4/STATUS_20.json`.
- **Đối chiếu liên miền:** D5-13 cùng vướng versioned full-mission Actor/Obs/Reward ABI.

### D4-11 — Neighbor82 / V89 Peer Telemetry TTL Phase Mismatch (TX-Start / Create-Time vs RX-End)

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `MEDIUM`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Bảng định tuyến tính `route_expiry = t_rx_end + ROUTE_TTL_US`, trong khi `hello_rx_at_us` lưu `t_tx_start` (Warp) hoặc `pkt.create_us` (CPU). Trong cửa sổ `[t_tx_start + ROUTE_TTL_US, t_rx_end + ROUTE_TTL_US)` (328 µs ở Neighbor82; nhiều ms ở CPU), tuyến vẫn sống nhưng `observe_hello_peers_v89` và `mask_recipient8_v341` báo peer đã mất.
- **Đã sửa / quyết định giữ nguyên:** Neighbor RX cache timestamp is successful decode time, TTL equals route TTL, stale pose cannot be reanimated by two-hop route
- **Bằng chứng & giới hạn:** Chỉ xác minh trên CPU, giới hạn parity xem báo cáo Miền 4.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain4/P3_TOPOLOGY_ABI_AFTER3.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:179
- **Đọc đầy đủ:** `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`; kế hoạch `audit/domain4/D4_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain4/STATUS_20.json`.

### D4-12 — `compute_dirty_dest_v67` Ignores `_inflight_covers_v305`, Inflating `pdr_gcs_requested` vs `pdr_gcs_offered` When `W > 1`

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `MEDIUM`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** `_compute_dirty_dest_v67_lane` đánh dấu `dirty_dest = 1` ngay khi `ledger_gen > ack_origin_gen` mà không kiểm tra `_inflight_covers_v305`. Khi `W > 1` và mọi ô bẩn đã nằm trong gói pending đang bay, resolver tăng `pdr_gcs_requested` rồi `_inject_v67_lane` lọc hết (`cnt == 0`) và không tạo gói.
- **Đã sửa / quyết định giữ nguyên:** W>1 dirty marking ignores in-flight-covered generations; avoids false PDR GCS requests
- **Bằng chứng & giới hạn:** Chỉ xác minh trên CPU, giới hạn parity xem báo cáo Miền 4.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain4/P3_D4_TARGETED_A2.log`, `audit/domain4/P2_PDR_CHUNK_AFTER2.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:86-112, 148-150, 213-214, 263, 334, 368-369
- **Đọc đầy đủ:** `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`; kế hoạch `audit/domain4/D4_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain4/STATUS_20.json`.

### D4-13 — CPU Reference `delivery.py:168` Overcounts `stats["e2e_ack_rx"]` Before Validating `e2e_pending`

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `MEDIUM`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Dòng 168 tăng `self.stats["e2e_ack_rx"] += 1` trước khi kiểm tra `pending` tồn tại, đúng `app_src` và chưa hết hạn, làm lệch với bản Warp V326 (`mac_delivery_v383.py:225-238`).
- **Đã sửa / quyết định giữ nguyên:** CPU reference counts only valid, unexpired E2E ACK with matching pending destination
- **Bằng chứng & giới hạn:** Chỉ xác minh trên CPU, giới hạn parity xem báo cáo Miền 4.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain4/D4_CPU_REFERENCE_DIRECT_FIRST.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/communication/delivery.py:166-172
- **Đọc đầy đủ:** `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`; kế hoạch `audit/domain4/D4_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain4/STATUS_20.json`.

### D4-14 — CPU Reference `scheduler.py`, `lifecycle.py`, `ledger.py` Queue-Cap, Retry-Reset, TTL-Drop, Lock-Leak & Coalescing Bugs

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `MEDIUM`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** (1) `scheduler.py:232` tính gói hết TTL trong `ST_WAIT_ACK` vào `drop_retx` thay vì `drop_ttl`; (2) `scheduler.py:254-257` đẩy ngược gói vào đầu hàng đợi vượt `queue_cap` và reset `r.retx_cnt = 0`; (3) `lifecycle.py:224-236` không giải phóng `other.rx_locked_tx == radio_id` khi radio chết; (4) `ledger.py:138-162` bỏ sót `r.active_pkt` khi gom trùng lặp.
- **Đã sửa / quyết định giữ nguyên:** CPU reference TTL/retry classification, bounded requeue, durable retry, dead TX receiver-lock cleanup, active queue coalescing
- **Bằng chứng & giới hạn:** Chỉ xác minh trên CPU, giới hạn parity xem báo cáo Miền 4.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain4/D4_CPU_REFERENCE_DIRECT_FIRST.log`, `audit/domain4/P3_CPU_REFERENCE_AFTER2.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/communication/scheduler.py:232-233, 254-257
- **Đọc đầy đủ:** `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`; kế hoạch `audit/domain4/D4_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain4/STATUS_20.json`.

### D4-15 — `_sum_interf_v67` Reads Main-Frame Channel Instead of Direct-ACK Channel When `rx_lock_direct_ack == 1`

- **Trạng thái:** `CPU_PASS_IN_D3` — nhóm thống kê `CPU_PASS`; mức `LOW`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Dòng 57 và 64 đều đọc kênh của `excl` tại `excl + 2 * dims.n_radio` ngay cả khi `rx_lock_direct_ack[e, rx] == 1` (kênh direct ACK nằm ở `excl + 3 * dims.n_radio`).
- **Đã sửa / quyết định giữ nguyên:** Already fixed in D3: exclusion channel when decoded frame is direct ACK, source multichannel tests
- **Bằng chứng & giới hạn:** Chỉ xác minh trên CPU, giới hạn parity xem báo cáo Miền 4.
- **Tệp bằng chứng hiện diện trong gói:** `tests/test_v394_domain3_energy.py`.
- **Ghi chú kiểm toán gốc:** D3 baseline diff inspection
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:57, 64
- **Đọc đầy đủ:** `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`; kế hoạch `audit/domain4/D4_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain4/STATUS_20.json`.
- **Đối chiếu liên miền:** Đã sửa trong D3 chứ không lặp lại thay đổi code ở D4.

### D4-16 — `_source_overlap_energy_v384` Subtracts `ack_tx_w_v383` Instead of `ack_sidecar_w_v392` in Diagnostic `rx_interf_energy`

- **Trạng thái:** `CPU_PASS_IN_D3` — nhóm thống kê `CPU_PASS`; mức `LOW`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Dòng 94 cộng `ack_sidecar_w_v392(...) * gain` vào `p_ch*`, nhưng dòng 130 lại trừ `ack_tx_w_v383(dims, tx_p) * gain`, gây sai số tự nhiễu trong mảng chẩn đoán `rx_interf_energy` khi bật V392 ACK power control (SINR thật đọc `rx_rf_exposure_v383` không bị ảnh hưởng).
- **Đã sửa / quyết định giữ nguyên:** Already fixed in D3: integral source overlap excludes desired ACK sidecar power, not fixed default ACK power
- **Bằng chứng & giới hạn:** Chỉ xác minh trên CPU, giới hạn parity xem báo cáo Miền 4.
- **Tệp bằng chứng hiện diện trong gói:** `tests/test_v394_domain3_phy.py`.
- **Ghi chú kiểm toán gốc:** D3 baseline diff inspection
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:94, 130
- **Đọc đầy đủ:** `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`; kế hoạch `audit/domain4/D4_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain4/STATUS_20.json`.
- **Đối chiếu liên miền:** Đã sửa trong D3 chứ không lặp lại thay đổi code ở D4.

### D4-17 — Legacy PDR Ring (`pdr_v251.py`) Signed-Modulo OOB Hazard & Late-Delivery Wrap Invalidation

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `LOW`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** (1) `(born / PDR_BUCKET_US) % PDR_RING_V67` dùng modulo kiểu C có dấu trong Warp, tạo chỉ số âm (OOB) nếu `born = expiry - PKT_TTL_US < 0`; (2) `runtime_v67.py` cho phép cấu hình sai `routing_profile="dsdv"` với `pdr_cohort_v308_optin=False`, làm vòng 11 bucket bị báo `pdr_invalid = 1` khi gói giao muộn vượt 11 s.
- **Đã sửa / quyết định giữ nguyên:** Safe Euclidean modulo for born<0 and automatic PDR v308 cohorts for source-compatible mode2 profiles
- **Bằng chứng & giới hạn:** Chỉ xác minh trên CPU, giới hạn parity xem báo cáo Miền 4.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain4/P3_D4_TARGETED_A2.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/kernels/pdr_v251.py:22, 32, 50-79
- **Đọc đầy đủ:** `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`; kế hoạch `audit/domain4/D4_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain4/STATUS_20.json`.

### D4-18 — Redundant `next_pid` Increment on `route_mode == 2` DATA Relays

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `LOW`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Dòng 249 giữ nguyên `s.q_pid[e, tx, slot]` khi relay `PKT_DATA` ở `route_mode == 2` (không tiêu thụ `s.next_pid[e]`), nhưng dòng 259 vẫn tăng `s.next_pid[e]` vô điều kiện.
- **Đã sửa / quyết định giữ nguyên:** Relay DATA copies keep source PID and do not increment global next_pid
- **Bằng chứng & giới hạn:** Chỉ xác minh trên CPU, giới hạn parity xem báo cáo Miền 4.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain4/D4_18_RELAY_PID_DIRECT_FIRST.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:249, 259
- **Đọc đầy đủ:** `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`; kế hoạch `audit/domain4/D4_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain4/STATUS_20.json`.

### D4-19 — Mid-Step Overflow (`completed == 0`) Bills Truncated Carry-Airtime & Unused `step_v316_masked_chunk` Lacks Global Event Budget

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `LOW`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Khi `completed == 0`, `events_v67.py:422-437` vẫn cộng carry-airtime cắt cụt cho môi trường đã tràn ngân sách; riêng kernel thử nghiệm `step_v316_masked_chunk` (hiện chưa có caller) không nhận `clear_accumulators` và `event_budget_start`.
- **Đã sửa / quyết định giữ nguyên:** Fail-closed event budget, no extra carry airtime after failed lane, chunked experimental path has same global budget
- **Bằng chứng & giới hạn:** Chỉ xác minh trên CPU, giới hạn parity xem báo cáo Miền 4.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain4/D4_OVERFLOW_DIRECT_FIRST.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:416-438
- **Đọc đầy đủ:** `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`; kế hoạch `audit/domain4/D4_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain4/STATUS_20.json`.

### D4-20 — Deprecated Legacy `gpu/mac_functions.py` Queue-Pop, Single-TX CCA, and Hardcoded 7-Radio Bugs

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `LOW`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Module legacy (`compat/warp_mac.py`) kiểm tra CCA theo từng TX đơn lẻ (`sig >= cca`) thay vì tổng công suất nhiễu, `_finish` pop `q_head` thay vì `active_slot`, và viết cứng hằng `7`/`6`/`400`.
- **Đã sửa / quyết định giữ nguyên:** Deprecated V54 MAC: sum interference for CCA, remove active queue slot on ACK instead of head, named fixed-topology constants
- **Bằng chứng & giới hạn:** Chỉ xác minh trên CPU, giới hạn parity xem báo cáo Miền 4.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain4/D4_20_LEGACY_MAC_DIRECT_FIRST.log`, `audit/domain4/P3_LEGACY_MAC_SECOND.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/gpu/mac_functions.py:17, 26, 131, 134, 170, 319, 336
- **Đọc đầy đủ:** `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`; kế hoạch `audit/domain4/D4_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain4/STATUS_20.json`.

## Miền 5 — 27 lỗi

### D5-01 — Khóa cứng CPU-only và hardcode thiết bị CPU xuyên suốt Runtime, Factory, Trainer, Checkpoint và Metrics

- **Trạng thái:** `PARTIAL_CPU_PASS` — nhóm thống kê `PARTIAL_CPU_PASS`; mức `P0`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** 6 điều kiện trong `GPUWorldV80Params.validate()` ném `ValueError` khi `self.device != 'cpu'`; `make_world_params` chặn `device != 'cpu'`; `make_one_hop_world_v365` thiếu tham số `device`; `hop_mask_v365` và `_obs95` hardcode `learner_device='cpu'`; `one_hop_final_metrics_v392.py` hardcode `'world_device': 'cpu'` và `'cuda_parity_tested': False`; `one_hop_checkpoint_v383.py:48` khóa cứng `world.device != 'cpu'`.
- **Đã sửa / quyết định giữ nguyên:** Bỏ một số CPU-only guard và thêm device ở factory; trainer vẫn tạo CPU World; V330 cố ý chỉ CPU; CUDA chưa chạy.
- **PHẦN CHƯA SỬA / tại sao chưa sửa (hoặc tại sao bác bỏ):** Một số factory/obs/checkpoint đã nhận CUDA device, nhưng trainer V365 vẫn khởi tạo World CPU và V330 moving PHY giữ CPU-only; không có CUDA driver để compile/run Warp CUDA, vì vậy không xác nhận GPU/CPU parity, OOM, async streams hay full execution.
- **Bằng chứng & giới hạn:** Bỏ một số CPU-only guard và thêm device ở factory; trainer vẫn tạo CPU World; V330 cố ý chỉ CPU; CUDA chưa chạy.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain5/D5_01_CPU_NON_CUDA.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:61, 82, 90, 96, 105, 110
- **Đọc đầy đủ:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`; kế hoạch `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain5/STATUS_27.json`.

### D5-02 — Bão đồng bộ Host-Device (`.numpy()` / `.cpu()` / `bool(...all())`) mỗi bước và trả về tensor CPU bắt buộc

- **Trạng thái:** `PARTIAL_CPU_PASS` — nhóm thống kê `PARTIAL_CPU_PASS`; mức `P0`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Các hàm trong vòng lặp nóng liên tục chép mảng Warp sang NumPy/CPU (`gcs_information_gain_v387`, `funded_idle_baseline_v386`, `decompose_step_energy_v386`, `post_preflight_active_v388`, `capture_completed_episodes` gọi 8 lần `.numpy()` *bên trong* vòng `for e in np.flatnonzero(done):`, cùng hàng loạt `bool(...all())` trong các hàm kiểm tra đầu vào).
- **Đã sửa / quyết định giữ nguyên:** Energy ledger, idle baseline và GCS delta giữ tensor trên thiết bị; trainer vẫn sync và snapshot host ở một số bước.
- **PHẦN CHƯA SỬA / tại sao chưa sửa (hoặc tại sao bác bỏ):** Đã để một số sổ cái năng lượng/obs và GCS credit trên Torch device, nhưng vòng train vẫn đọc .numpy(), chuyển CPU và tách scalar nhiều lần. Chưa profile bằng GPU/đo sync throughput; xóa readback hàng loạt mà không sửa replay/metrics có thể tạo sai trạng thái/log.
- **Bằng chứng & giới hạn:** Energy ledger, idle baseline và GCS delta giữ tensor trên thiết bị; trainer vẫn sync và snapshot host ở một số bước.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain5/D5_02_LEDGER_GREEN.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - scripts/gpu/gcs_information_gain_v387.py:69-70 (np.sum(b['gcs_info_delta_v387'].numpy().astype(np.float64), axis=1) -> returns CPU tensor)
- **Đọc đầy đủ:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`; kế hoạch `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain5/STATUS_27.json`.

### D5-03 — Aliasing zero-copy bộ đệm scratch làm hỏng quan sát đã lưu ở cả 4 hàm Zhang FOV

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `P0`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Cả 4 hàm FOV tái sử dụng một mảng Warp scratch cố định gắn trên `world` (`_zhang_*_scratch*`) và trả về `wp.to_torch(cache).to(device=learner_device, dtype=torch.float32)`. Khi `world.device == learner_device` (CPU→CPU hoặc CUDA→CUDA), `.to(...)` trả về view không sao chép; bước tiếp theo ghi đè tại chỗ làm hỏng `obs` cũ và replay buffer.
- **Đã sửa / quyết định giữ nguyên:** Bốn helper Zhang FOV trả tensor copy=True, không alias scratch của Warp; kiểm chứng sentinel/đột biến scratch.
- **Bằng chứng & giới hạn:** Đã test bất biến CPU; không có CUDA driver.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain5/P0_D5_03_GREEN.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/zhang_building_fov_v285.py:86
- **Đọc đầy đủ:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`; kế hoạch `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain5/STATUS_27.json`.

### D5-04 — `ledger_rx_age_s` dùng FP16 (`wp.float16` / `np.float16`), vi phạm chuẩn FP32

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `P1`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** `ledger_rx_age_s` là trường dấu phẩy động duy nhất bị lưu bằng IEEE 754 binary16 thay vì FP32, gây lượng tử hóa bước 0.5 s ở chân trời 512–900 s (1.0 s trên 1024 s).
- **Đã sửa / quyết định giữ nguyên:** Age ledger FP32 xuyên suốt layout, state, reset, sensing, MAC delivery; kiểm chứng 700.125s.
- **Bằng chứng & giới hạn:** Đã test bất biến CPU; không có CUDA driver.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain5/D5_P1P2_GREEN2.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/state_v67.py:256 (ledger_rx_age_s: wp.array4d(dtype=wp.float16))
- **Đọc đầy đủ:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`; kế hoạch `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain5/STATUS_27.json`.

### D5-05 — Nhập nhằng `0.0` trong Peer FOV, hiển thị UAV đã chết, ngược dấu Building FOV & lệch trần bán kính FOV

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `P1`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** (1) `_peer_fov_v333` mã hóa peer ngoài tầm là `(0.0, 0.0, 0.0)` trùng hệt va chạm `0 m` và không lọc UAV hết pin (`battery <= 0`); (2) `zhang_building_fov_v285.py:54-55` trả về `(bx - x)/map_m` ngược dấu với Zhang Eq. (26) và `v286` `(px - bx)/map_m`; (3) Trần `fov_radius_m` vênh nhau giữa `250.0 m`, `200.0 m` và `4 * uav_alt_m`.
- **Đã sửa / quyết định giữ nguyên:** Peer không thấy dead UAV, điểm trùng 0m khác sentinel vô hình; building X/Y sign và giới hạn bán kính; CPU test.
- **Bằng chứng & giới hạn:** Đã test bất biến CPU; không có CUDA driver.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain5/D5_05_FOV_CPU.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/zhang_peer_fov_v333.py:17-36
- **Đọc đầy đủ:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`; kế hoạch `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain5/STATUS_27.json`.

### D5-06 — Thiếu `prior_ack` trong quan sát Actor khi học công suất ACK & sai giá trị khởi tạo/reset của fixed-power prior

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `P1`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** (1) `_obs95` / `hop_observation95_v365` chỉ ghép `[prior_hello, prior_data]`, bỏ qua `prior_ack` khi `ack_power_mode == 'learned'` (phá vỡ tính Markov ở V392); (2) `train_one_hop_power_v365.py:181-182, 460-461` luôn khởi tạo/reset `prior_hello` và `prior_data` về `0.1 W` kể cả khi `fixed_hello_w_override != 0.1`.
- **Đã sửa / quyết định giữ nguyên:** Learned ACK có prior_ack trong Actor 96D/91D, cập nhật prior sau step/auto-reset và checkpoint, replay shape/Mask; training 6-step.
- **Bằng chứng & giới hạn:** Đã test bất biến CPU; không có CUDA driver.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain5/D5_06_ACK_OBS_CPU.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - scripts/gpu/train_joint_radio_v345.py:43-50 (_obs95)
- **Đọc đầy đủ:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`; kế hoạch `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain5/STATUS_27.json`.

### D5-07 — Thiếu hệ số suy giảm theo thời gian `exp(-eta * age)` trong `_compute_zhang_reward_v288` và `update_gcs_info_v387`

- **Trạng thái:** `PARTIAL_CPU_PASS` — nhóm thống kê `PARTIAL_CPU_PASS`; mức `P1`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Cả 2 kernel chỉ tính `factor = 1.0 if static_raw_count != 0 else 1.0/256.0` và bỏ hoàn toàn `wp.exp(-eta * age)`, khiến chế độ EWMA (`static_raw_count=False, ds_aoi_eta > 0`) lệch khỏi bản đồ niềm tin suy giảm trong `_reward_v79`.
- **Đã sửa / quyết định giữ nguyên:** Xue upload decay một lần theo rx_age và GCS fusion đã có từ D2; default eta=0 đúng baseline Zhang; chưa chứng minh trọn parity reward mọi mode.
- **PHẦN CHƯA SỬA / tại sao chưa sửa (hoặc tại sao bác bỏ):** Một phần chiết khấu Xue đã tích hợp theo tuổi upload trong D2, baseline Zhang giữ eta=0; còn thiếu ma trận kiểm thử mode UQ8.8 vs raw_count, local vs GCS gain, no-farming theo tuổi và kiểm chứng đối chiếu paper. Không tùy tiện áp dụng exp(-eta*age) thêm lần hai gây double-discount.
- **Bằng chứng & giới hạn:** Xue upload decay một lần theo rx_age và GCS fusion đã có từ D2; default eta=0 đúng baseline Zhang; chưa chứng minh trọn parity reward mọi mode.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain5/FINAL_D1_D2_D3_D4_D5_CPU_REGRESSIONS.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:64-75
- **Đọc đầy đủ:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`; kế hoạch `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain5/STATUS_27.json`.

### D5-08 — Rò rỉ trạng thái khi selective reset, chạy full-batch không mask & `gcs_hello_power_w_v373` vô hiệu ở V80

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `P1`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** (1) `mission_v80.py:340` `wp.copy` toàn bộ `battery` đè lên `battery_pre_motion_v384` của env đã `step_blocked`; (2) `build_rf_positions_v323` và `_observe_*` chạy trên mọi env không lọc `failed`; (3) `_v330_*`, `candidates`, `v_safe`, `q_expiry[0:Q]` và payload `q_word0/1`, `pending_word0/1` không được xóa sạch khi reset; (4) `gcs_hello_power_w_v373` chỉ được áp dụng ở `OneHopWorldV365`, bị bỏ qua khi dùng trực tiếp `WarpParallelMissionV80`.
- **Đã sửa / quyết định giữ nguyên:** Reset chọn lọc giữ world sibling, xóa payload queue/pending và scratch theo mask; GCS HELLO power chạy trước warmup ở V80.
- **Bằng chứng & giới hạn:** Đã test bất biến CPU; không có CUDA driver.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain5/D5_08_21_24_CPU.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:89-92, 150-155, 340
- **Đọc đầy đủ:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`; kế hoạch `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain5/STATUS_27.json`.

### D5-09 — `accumulate_energy_stats_v388` tính cả GCS & env bị block vào quãng đường + trùng khóa `energy_other_tx_j`

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `P2`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** `distance` lấy norm trên cả 7 chỉ số radio (gồm GCS số 6) và mọi env chưa lọc `active & ~step_blocked`; `energy_other_tx_j` trùng hệt `energy_ack_tx_j` dễ gây cộng đúp ở script hậu xử lý.
- **Đã sửa / quyết định giữ nguyên:** Distance/active UAV-second chỉ cộng UAV sống và world không blocked; bỏ double-count other-TX trong ledger mới.
- **Bằng chứng & giới hạn:** Đã test bất biến CPU; không có CUDA driver.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain5/D5_09_20_22_CPU.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** scripts/gpu/one_hop_energy_stats_v388.py:9, 14, 16-18, 21-22
- **Đọc đầy đủ:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`; kế hoạch `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain5/STATUS_27.json`.

### D5-10 — Decorator `@wp.kernel` / `@wp.func` không có guard `if HAS_WARP:`

- **Trạng thái:** `DEFERRED` — nhóm thống kê `DEFERRED`; mức `P2`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Các decorator `@wp.kernel`/`@wp.func` (và `import warp as wp` trực tiếp tại `one_hop_world_v365.py:24`) chạy vô điều kiện khi import, gây lỗi trên môi trường không cài `warp-lang`.
- **Đã sửa / quyết định giữ nguyên:** Một số file vẫn dùng @wp.kernel/@wp.func không HAS_WARP guard; phụ thuộc Warp hợp lệ ở môi trường hiện hành, chưa xây dựng fallback import-only.
- **PHẦN CHƯA SỬA / tại sao chưa sửa (hoặc tại sao bác bỏ):** Một số module vẫn đặt @wp.kernel/@wp.func ngoài HAS_WARP. Môi trường sản xuất có Warp 1.18, các test CPU pass, nhưng import-only khi không cài Warp chưa được tái hiện/kiểm thử trên runner không Warp. Sửa rời rạc dễ làm thiếu symbol và thay đổi module import contract.
- **Bằng chứng & giới hạn:** Một số file vẫn dùng @wp.kernel/@wp.func không HAS_WARP guard; phụ thuộc Warp hợp lệ ở môi trường hiện hành, chưa xây dựng fallback import-only.
- **Chứng cứ trực tiếp:** chỉ đối chiếu source/kế hoạch và báo cáo; không gắn log RED→GREEN riêng cho mục này.
- **Ghi chú kiểm toán gốc:** not_tested
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/kernels/diagnostic_reset_v383.py:4 (clear_violations_v383 outside if HAS_WARP: at L9)
- **Đọc đầy đủ:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`; kế hoạch `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain5/STATUS_27.json`.

### D5-11 — Trôi lệch Schema/Manifest V378–V394 và đọc `os.environ` mỗi bước trong `mission_v80.py`

- **Trạng thái:** `PARTIAL_CPU_PASS` — nhóm thống kê `PARTIAL_CPU_PASS`; mức `P2`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** (1) `v380_neighbor82_schema.py:45` báo nhầm khóa tùy chọn hợp lệ vào `extra` và thiếu các khóa V392–V394; (2) `effective_runtime_manifest_v378.py` thiếu cờ công suất/lắng nghe/ưu tiên và 4 cờ `os.environ` chuyển động; (3) `mission_v80.py:260-284` đọc 4 biến `os.environ` ở mỗi bước `step()`.
- **Đã sửa / quyết định giữ nguyên:** Manifest ghi cờ radio, ACK và env ablation; schema tùy chọn được đồng bộ một phần; chưa cache os.environ trong step để tránh đổi nghiệm runtime.
- **PHẦN CHƯA SỬA / tại sao chưa sửa (hoặc tại sao bác bỏ):** Đã bổ sung trường schema/manifest, nhưng các biến UAV_V215/UAV_V218 vẫn được os.environ đọc mỗi step. Chưa khóa quyết định nên cho ablation thay đổi giữa run hay snapshot ở đầu run/checkpoint; fix triệt để đòi một contract config+resume mới và hồi quy tương đương.
- **Bằng chứng & giới hạn:** Manifest ghi cờ radio, ACK và env ablation; schema tùy chọn được đồng bộ một phần; chưa cache os.environ trong step để tránh đổi nghiệm runtime.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain5/D5_11_SCHEMA_MANIFEST_CPU.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - scripts/gpu/v380_neighbor82_schema.py:43-45
- **Đọc đầy đủ:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`; kế hoạch `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain5/STATUS_27.json`.

### D5-12 — Tính toán công suất đẩy FP32 thừa (dead code) trong `_move_nominal_force_accel_v393`

- **Trạng thái:** `NOT_REPRODUCED` — nhóm thống kê `NOT_REPRODUCED`; mức `P2`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Dòng 88–92 tính `v`, `x`, `p_blade`, `p_ind`, `p_par` (gồm 3 phép `wp.sqrt`) rồi bỏ hoàn toàn, dùng `_zeng_accel_power_w_v393(...)` ở dòng 94.
- **Đã sửa / quyết định giữ nguyên:** Đoạn code công suất đẩy thừa được nêu trong kế hoạch không còn tồn tại trong HEAD D4; đã dùng _zeng_accel_power_w_v393, không cần patch tương ứng.
- **PHẦN CHƯA SỬA / tại sao chưa sửa (hoặc tại sao bác bỏ):** Khi đọc D4 HEAD không còn phép FP32 propulsion dư thừa như kết luận audit; đang sử dụng _zeng_accel_power_w_v393. Không có ca lỗi tái hiện nên không vá để tránh tạo diff vô ích; kết luận giới hạn ở phiên bản D4/D5, có chứng cứ kiểm tra source chứ không test RED.
- **Bằng chứng & giới hạn:** Đoạn code công suất đẩy thừa được nêu trong kế hoạch không còn tồn tại trong HEAD D4; đã dùng _zeng_accel_power_w_v393, không cần patch tương ứng.
- **Chứng cứ trực tiếp:** chỉ đối chiếu source/kế hoạch và báo cáo; không gắn log RED→GREEN riêng cho mục này.
- **Ghi chú kiểm toán gốc:** source_inspection
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:88-92
- **Đọc đầy đủ:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`; kế hoạch `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain5/STATUS_27.json`.

### D5-13 — Hardcode biên bản đồ `1000.0` trong `_zhang_penalty_v284` & hằng số cứng `6` UAV / `7` Radio / `20×20` lưới

- **Trạng thái:** `DEFERRED` — nhóm thống kê `DEFERRED`; mức `P2`; phát hiện gốc `CONSENSUS_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Biên sân bay `1000.0`, số UAV `6`, số radio `7`, số ô `400` và offset lát quan sát bị ghi cứng thay vì lấy từ `SimDimsV67` / `GPUWorldV79Params`.
- **Đã sửa / quyết định giữ nguyên:** World hiện cố định 6 UAV, 7 radio, 20×20 và map 1000m; generalized layout/ABI đổi lớn cần benchmark và CUDA độc lập.
- **PHẦN CHƯA SỬA / tại sao chưa sửa (hoặc tại sao bác bỏ):** V394 định nghĩa map 1000m, DS 20x20, 6 UAV/7 radio theo kịch bản thí nghiệm. Viết lại boundary logic/ABI cho kích thước biến đổi không phải sửa nội bộ đơn lẻ; cần thiết kế schema version mới, tái huấn luyện model và benchmark CPU/CUDA, chưa thực hiện.
- **Bằng chứng & giới hạn:** World hiện cố định 6 UAV, 7 radio, 20×20 và map 1000m; generalized layout/ABI đổi lớn cần benchmark và CUDA độc lập.
- **Chứng cứ trực tiếp:** chỉ đối chiếu source/kế hoạch và báo cáo; không gắn log RED→GREEN riêng cho mục này.
- **Ghi chú kiểm toán gốc:** not_tested
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:125 (x < 0.0 or x > 1000.0 or y < 0.0 or y > 1000.0)
- **Đọc đầy đủ:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`; kế hoạch `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain5/STATUS_27.json`.

### D5-14 — Thứ tự `__init__` chạy warmup 600 ms trước khi cờ `dims` & buffer lớp con tồn tại

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `P0`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** `WarpParallelMissionV79.__init__` gọi `self.reset()` ở dòng 242 — thực thi 600 ms warmup MAC/DSDV qua `step_v67_masked` — *trước* khi các lớp con (`WarpParallelMissionV80`, `WarpParallelMissionV288`, `RadioListenWorldV345`, `OneHopWorldV365`) kịp bật các cờ `self.network.dims` (`hello_power_control`, `data_power_control`, `ack_tx_power_w`, `radio_listen_energy`, `ack_power_control_v392`) hoặc cấp phát các buffer riêng.
- **Đã sửa / quyết định giữ nguyên:** Hook super pre-reset đảm bảo mọi cờ radio, GCS info cache và mask đã khởi tạo trước warmup Episode 0.
- **Bằng chứng & giới hạn:** Đã test bất biến CPU; không có CUDA driver.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain5/P0_D5_14_GREEN.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:242 (self.reset() at end of WarpParallelMissionV79.__init__)
- **Đọc đầy đủ:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`; kế hoạch `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain5/STATUS_27.json`.

### D5-15 — Race condition ghi đè pin giữa các UAV cùng môi trường khi overflow trong `debit_actual_radio_v383`

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `P0`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** `debit_actual_radio_v383` chạy song song trên lưới `(envs, n_uav)` vừa kiểm tra lỗi (`ack_us < 0`, `busy_us > dt_s*1e6+1`, `joules < 0`) vừa trừ trực tiếp `battery[e, u]` mà không có barrier. Khi luồng `(e, u)` gặp lỗi và bật `net.overflow[e] = 1`, các luồng anh em `(e, u')` vẫn ghi đè `battery[e, u']`, `comp[e, u']`, `actual[e, u']`, `radio_alive[e, u']` gây hỏng trạng thái và lệch giữa CPU/CUDA.
- **Đã sửa / quyết định giữ nguyên:** Validate tất cả UAV theo environment trước khi commit pin; barrier Warp giữa hai kernel, giữ compatibility ABI serial safe.
- **Bằng chứng & giới hạn:** Đã test bất biến CPU; không có CUDA driver.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain5/P0_D5_15_GREEN.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:318-327
- **Đọc đầy đủ:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`; kế hoạch `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain5/STATUS_27.json`.

### D5-16 — `reset_world_v67` hardcode công suất `0.1 W`, làm sai lệch warmup & cấu hình fixed-power khác `0.1 W`

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `P1`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** `reset_world_v67` gán cứng `0.1` cho `direct_ack_power_v392`, `hello_power_setting`, `data_power_setting`, `ack_power_setting_v392`, `frame_tx_power`, bỏ qua `dims.tx_power_w`, `dims.ack_tx_power_w` và `gcs_hello_power_w_v373`.
- **Đã sửa / quyết định giữ nguyên:** Reset sử dụng dims.tx_power_w, ack_tx_power_w, gcs_hello_tx_power_w, không hardcode 0.1W.
- **Bằng chứng & giới hạn:** Đã test bất biến CPU; không có CUDA driver.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain5/D5_P1P2_GREEN2.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:169, 196-198, 205
- **Đọc đầy đủ:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`; kế hoạch `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain5/STATUS_27.json`.

### D5-17 — `full_step_reserve_j` không đủ chặn trên khi ACK sidecar chồng lấn trong Mode-2

- **Trạng thái:** `PARTIAL_CPU_PASS` — nhóm thống kê `PARTIAL_CPU_PASS`; mức `P1`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** `full_step_reserve_j` giả định airtime TX bị chặn bởi `dt_s` và bù trừ với RX/IDLE, nhưng ở Mode-2 (`dsdv`/`neighbor82`), `radio_energy_v383.py:3-4, 32-53` tính cộng dồn `total_us = main_tx_us + ack_us` đồng thời vẫn tính `listen_s = dt_s - busy_us * 1e-6`. UAV vừa qua preflight vẫn có thể bị âm/cắt pin khi ACK chồng lấn.
- **Đã sửa / quyết định giữ nguyên:** V80 dự trù ACK sidecar SOURCE_PHY_ACK_CAP và radio bound; chưa có chứng minh upper-bound mọi lịch ACK/chunk và CUDA.
- **PHẦN CHƯA SỬA / tại sao chưa sửa (hoặc tại sao bác bỏ):** V80 đã có reserve dựa trên SOURCE_PHY_ACK_CAP/radio-bound và CPU smoke không overflow, nhưng chưa có chứng minh upper bound cho mọi lịch ACK chồng lấn, công suất PA cực đại, full-step overlap và CUDA concurrency. Thiếu oracle adversarial nên chỉ PARTIAL, không nói energy-safe tuyệt đối.
- **Bằng chứng & giới hạn:** V80 dự trù ACK sidecar SOURCE_PHY_ACK_CAP và radio bound; chưa có chứng minh upper-bound mọi lịch ACK/chunk và CUDA.
- **Chứng cứ trực tiếp:** chỉ đối chiếu source/kế hoạch và báo cáo; không gắn log RED→GREEN riêng cho mục này.
- **Ghi chú kiểm toán gốc:** source_inspection
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:166-175
- **Đọc đầy đủ:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`; kế hoạch `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain5/STATUS_27.json`.

### D5-18 — `violation_counts` bị xóa trắng cho env đã `blocked`/`done` trong `_zhang_penalty_v284`

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `P2`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Vòng `for k in range(3): violation_counts[e, k] = 0` chạy *trước* `if blocked[e] != wp.uint8(0): return`.
- **Đã sửa / quyết định giữ nguyên:** World blocked không xóa violations cuối episode; chỉ selective reset xóa evidence, test cũ cập nhật minh bạch.
- **Bằng chứng & giới hạn:** Đã test bất biến CPU; không có CUDA driver.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain5/D5_18_SEMANTICS_CHANGED.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:113-115
- **Đọc đầy đủ:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`; kế hoạch `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain5/STATUS_27.json`.

### D5-19 — Thiếu bù Kahan trong `actual` radio debit và retirement writeoff khi cạn pin

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `P2`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** `debit_actual_radio_v383` và `commit_retirement_v383` tính phần năng lượng thực trừ chỉ từ `battery[e, u]` mà bỏ qua `comp[e, u]` trước khi xóa `comp` về `0.0`.
- **Đã sửa / quyết định giữ nguyên:** Bù Kahan trong writeoff và giới hạn actual fund, CPU epsilon/retirement regression.
- **Bằng chứng & giới hạn:** Đã test bất biến CPU; không có CUDA driver.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain5/D5_19_27_KAHAN_SLOPE_CPU.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:57-68
- **Đọc đầy đủ:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`; kế hoạch `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain5/STATUS_27.json`.

### D5-20 — Hàm legacy `_frame_radio_energy_j_per_world` thiếu năng lượng ACK và hardcode `pa_dc_w = 1.0`

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `P2`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Tính tay `us*1e-6 + hello_extra + data_extra + radio_rx_idle` bỏ qua `step_radio_energy_j`, `world.pa_dc_w`, và phần ACK.
- **Đã sửa / quyết định giữ nguyên:** Thống kê radio ưu tiên step_radio_energy_j đã funded thay vì tái dựng PA/ACK sai.
- **Bằng chứng & giới hạn:** Đã test bất biến CPU; không có CUDA driver.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain5/D5_09_20_22_CPU.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** scripts/gpu/train_joint_radio_v345.py:58-69
- **Đọc đầy đủ:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`; kế hoạch `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain5/STATUS_27.json`.

### D5-21 — `safety_reason` bị ghi đè bằng `=` thay vì `|=`

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `P2`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Gán trực tiếp `=` xóa mất các bit cờ cảnh báo trước đó (khác với `_extra_swept_penalty_v306` dùng `|`).
- **Đã sửa / quyết định giữ nguyên:** Các cờ safety_reason từ swept/overflow dùng phép OR, không mất cờ đã có.
- **Bằng chứng & giới hạn:** Đã test bất biến CPU; không có CUDA driver.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain5/D5_08_21_24_CPU.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:158 (safety_reason[e] = wp.uint8(flags))
- **Đọc đầy đủ:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`; kế hoạch `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain5/STATUS_27.json`.

### D5-22 — Sổ cái năng lượng tin `ack_power_w` từ caller và dung thứ airtime ACK âm (`>= -2 us`)

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `P2`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** `decompose_step_energy_v386` cho phép `other_us >= -2` (trái với `radio_energy_v383.py:29` bắt lỗi mọi `ack_us < 0`) và dùng `ack_power_w` caller truyền vào thay vì `world.network.dims.ack_tx_power_w`.
- **Đã sửa / quyết định giữ nguyên:** Bác mọi airtime ACK âm, kiểm tra công suất ACK caller khớp dims (trừ learned mode).
- **Bằng chứng & giới hạn:** Đã test bất biến CPU; không có CUDA driver.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain5/D5_09_20_22_CPU.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** scripts/gpu/one_hop_energy_ledger_v386.py:19-20, 28-34 (compare radio_energy_v383.py:29)
- **Đọc đầy đủ:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`; kế hoạch `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain5/STATUS_27.json`.

### D5-23 — `metrics_v313.py` bỏ qua `control_lost > 0` với `neighbor82`

- **Trạng thái:** `REJECTED_CONFLICT` — nhóm thống kê `REJECTED_CONFLICT`; mức `P2`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Dòng 76 chỉ kiểm tra `net.routing_profile == 'dsdv'`, bỏ sót `neighbor82` dù dùng chung FIFO điều khiển hữu hạn.
- **Đã sửa / quyết định giữ nguyên:** Giữ Neighbor82 không có DSDV source-parity exception; loss vẫn được ghi metrics. Nếu đổi theo plan sẽ phá contract D4.
- **PHẦN CHƯA SỬA / tại sao chưa sửa (hoặc tại sao bác bỏ):** Bác đề xuất thay đổi hành vi: Neighbor82 chủ động khác DSDV, mất HELLO/FIFO control phải được đếm bằng metric chứ không gắn nhãn DSDV packet-trace source parity exception. Bản sửa thử ban đầu xung đột D4 Neighbor82 tests; đã hoàn nguyên và có log xung đột/test.
- **Bằng chứng & giới hạn:** Giữ Neighbor82 không có DSDV source-parity exception; loss vẫn được ghi metrics. Nếu đổi theo plan sẽ phá contract D4.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain5/D5_23_CONFLICT_ADJUDICATED.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:76
- **Đọc đầy đủ:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`; kế hoạch `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain5/STATUS_27.json`.
- **Đối chiếu liên miền:** Thử nghiệm sửa theo kế hoạch bị bác vì xung đột hợp đồng Neighbor82 D4; không nhận là CPU_PASS.

### D5-24 — `min_ack_setting` (`0.1`) và `max_*_setting` (`0.0`) trả giá trị giả khi `power_active_samples == 0`

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `P2`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Khởi tạo biến min/max bằng `0.1`/`0.0` khiến báo cáo cuối xuất giá trị giả thay vì `None` khi không có mẫu hoạt động nào.
- **Đã sửa / quyết định giữ nguyên:** Không có sample hoạt động thì min/max power None, không phát số giả.
- **Bằng chứng & giới hạn:** Đã test bất biến CPU; không có CUDA driver.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain5/D5_08_21_24_CPU.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - scripts/gpu/train_one_hop_power_v365.py:208-211
- **Đọc đầy đủ:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`; kế hoạch `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain5/STATUS_27.json`.

### D5-25 — Mâu thuẫn kiểm tra `routing_profile` giữa `mission_v80.py` và `runtime_v67.py`

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `P2`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** `mission_v80.py:61` cho phép `(neighbor82_v377=True, routing_profile='dsdv')` trong khi `runtime_v67.py:117-118` bác bỏ ngay sau đó.
- **Đã sửa / quyết định giữ nguyên:** Mọi Neighbor82 production cần routing_profile=neighbor82; legacy DSDV không được đưa trở lại.
- **Bằng chứng & giới hạn:** Đã test bất biến CPU; không có CUDA driver.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain5/D5_P1P2_GREEN2.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** - research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:61 (self.routing_profile not in ('dsdv', 'neighbor82'))
- **Đọc đầy đủ:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`; kế hoạch `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain5/STATUS_27.json`.

### D5-26 — `actor_continuous_learned_dim` hardcode `0/2/3` thay vì đọc từ `model`

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `P2`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Trả về hằng cứng `2`/`3` cho các mode cố định thay vì đọc thuộc tính thực tế của `model`.
- **Đã sửa / quyết định giữ nguyên:** actor_continuous_learned_dim đọc model.actor_policy_cont_dim thay vì hardcode 0/2/3.
- **Bằng chứng & giới hạn:** Đã test bất biến CPU; không có CUDA driver.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain5/D5_09_20_22_CPU.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** scripts/gpu/one_hop_final_metrics_v392.py:96-99
- **Đọc đầy đủ:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`; kế hoạch `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain5/STATUS_27.json`.

### D5-27 — Hardcode `pa_slope = 5.0` (`5.e-6`) trong `radio_energy_v383.py`

- **Trạng thái:** `CPU_PASS` — nhóm thống kê `CPU_PASS`; mức `P2`; phát hiện gốc `ADJUDICATOR_CONFIRMED`.
- **Nguyên nhân từ hồ sơ kiểm toán:** Hệ số dốc PA bị ghi cứng `5.e-6` thay vì truyền qua `SimDimsV67.pa_slope`.
- **Đã sửa / quyết định giữ nguyên:** PA slope trong debit dùng dims.pa_slope; test độ dốc 4.0 và preflight kiểm tra.
- **Bằng chứng & giới hạn:** Đã test bất biến CPU; không có CUDA driver.
- **Tệp bằng chứng hiện diện trong gói:** `audit/domain5/D5_19_27_KAHAN_SLOPE_CPU.log`.
- **Vị trí nguồn nêu trong kiểm toán gốc:** research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:40
- **Đọc đầy đủ:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`; kế hoạch `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`; bảng trạng thái `audit/domain5/STATUS_27.json`.

## Mục mới ngoài 111: D5-EXTRA-01 — GCS credit idempotence

`scripts/gpu/gcs_information_gain_v387.py`: ghi dấu episode/tick của world đang bị blocked/failed khiến không thể thưởng hợp lệ sau khi bỏ cờ trong cùng tick; getter có thể giữ delta lần trước khi gọi lần nữa. Sửa chỉ mark sau khi cập nhật hợp lệ và xóa delta trước nhánh idempotence. **CPU_PASS ở test đích**, log `audit/domain5/D5_DISCOVERED_GCS_MARK_CPU.log`, `audit/domain5/D5_GCS_ONCE_ONLY_CONTRACT.log`; source code và test có trong ZIP. Không tính mục này vào tổng 111.

## Các giả thuyết / đánh đổi KHÔNG nằm trong 111 phát hiện xác nhận

Từng kế hoạch gốc D1–D5 còn ghi rõ các mục `INTENTIONAL_DESIGN_OR_RESEARCH_TRADEOFF`, `REJECTED_FALSE_POSITIVE` và một số lựa chọn nghiên cứu khác (ví dụ: R1-01..05, T3-01..05, R5-01..05, T5-01..04). **Chúng không phải 111 bug đã xác nhận và không được cộng vào số bug chưa fix.** Nội dung nguyên văn nằm trong các `D*_ORIGINAL_FIX_PLAN*.md`, giữ nguyên trong gói; xem `DESIGN_AND_REJECTED_ITEMS_README.md`.

## Bằng chứng tổng và giới hạn

- `audit/domain5/FINAL_D1_D2_D3_D4_D5_CPU_REGRESSIONS.log`: **412 passed + 143 subtests passed**, bộ hồi quy tích hợp có chọn lọc, không phải full repo.
- `audit/domain5/D5_REAL_NEIGHBOR82_18_STEP.log`: Neighbor82 18 steps, **102 DATA đến GCS, 102 E2E ACK, không overflow, GCS 51 DS cells**.
- `audit/domain5/D5_SECONDARY_CPU_REGRESSIONS.log`: **130 passed + 1 fail** tại V386 UQ8.8 với eta=0; được giữ làm bằng chứng chưa kết thúc full legacy regressions.
- CUDA Toolkit thấy được nhưng NVIDIA driver không khả dụng; **Warp CUDA False**, **Torch CUDA False**, chưa có kiểm chứng GPU parity/OOM, multi-seed 1000 steps hoặc source-trace tương đương UavNetSim tuyệt đối.
- Không có quyền suy diễn các kết luận trên CPU thành proof safety toàn cục. Mỗi mục `CPU_PASS` vẫn có giới hạn ở trường evidence.

## Nhật ký commit, test và kiến trúc gói

- `GIT_HISTORY_D1_TO_D5.json` — commit/tên nhánh/nguồn cho từng miền.
- `EVIDENCE_VERIFICATION_111.json` — mọi đường dẫn chứng cứ của 111 issue có tệp thực tế; không có file `.log` tham chiếu bị thiếu.
- `UNRESOLVED_21_ROOT_CAUSE_WHY_NOT_FIXED_VI.md` — tất cả 21 mục không được gọi là CPU_PASS; nêu gốc, lý do/giới hạn và kiểm tra tiếp.
- `KNOWN_TEST_FAILURES_AND_LIMITS.md` — phạm vi test, các failing/updated fixture lịch sử và test còn phải làm.
- `MASTER_111_ISSUES_FULL.csv`/`.json` — tra lọc tự động đầy đủ 111 ID.
- `SOURCE_SHA256_MANIFEST.txt` — hash từng tệp trong ZIP, tính SHA256 ZIP ngoài file; `RELEASE_METADATA.json` bao gồm commit, tình trạng CRC.
