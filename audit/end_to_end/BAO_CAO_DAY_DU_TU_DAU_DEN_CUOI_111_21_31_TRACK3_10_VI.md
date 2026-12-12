# V394 — Báo cáo kiểm toán ĐẦY ĐỦ từ Miền 1–5 → Track 1 → Track 3 → Track 2

**Mục đích:** Không bỏ sót bất kỳ dòng kiểm toán nào từ hồ sơ 2+1 cho 21 mục, mở khóa CUDA, notebook 2×T4 và hồ sơ `adjudication/track2_adjudicated.md`.

## 0. Đếm đúng, không trộn trạng thái của các vòng

- **111 kết luận D1–D5**: 90 `CPU_PASS`, 15 `PARTIAL_CPU_PASS`, 4 `DEFERRED`, 1 `NOT_REPRODUCED`, 1 `REJECTED_CONFLICT` (**trạng thái lịch sử**).
- **21 kết luận Track 1** thẩm định lại chính **21 ID chưa CPU_PASS từ D1–D5**. Đây không phải 21 bug hoàn toàn mới, mà là phiên bản *mới hơn* của 21 ID đã có.
- **31 kết luận Track 2** là mã riêng T2-01…T2-31: 18 canonical CPU pass nhưng legacy unchanged, 2 canonical+legacy patched, 9 partial, 2 rejected.
- **163 hồ sơ theo giai đoạn = 111 + 21 + 31**, tương ứng **142 mã lỗi duy nhất = 111 + 31**; giữ nguyên cả bản gốc và phán quyết mới nhất. **Track 3** không có bộ ID cùng kiểu mà có **10 giới hạn được chính báo cáo gốc liệt kê** (thêm vào mục C, không tự nâng tổng 142).
- **6 mục D1–D5 thiếu log trực tiếp tại thời điểm kiểm toán cũ**: `D1-03`, `D1-07`, `D5-10`, `D5-12`, `D5-13`, `D5-17`. Đây là hồ sơ `SOURCE_REVIEW_ONLY`, *không* được tuyên bố đã có test tại giai đoạn đó. Một số được bổ sung kiểm thử sau tại Track 1.
- **CPU selected regression cuối**: `501 passed, 144 subtests passed`. Đây là tập test chọn lọc, **không** phải mọi test của repo; lịch sử V386 UQ8.8 eta0 từng fail trên wide suite vẫn giữ log.
- **CUDA driver vắng mặt**: `audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.json` (`torch_cuda_available=false`,`warp_cuda_available=false`, `visible_cuda_devices=0`). Không có test GPU CUDA parity, VRAM T4 hay 2×T4 end-to-end.

## 1. Những phần đã sửa có chứng cứ kiểm tra

- **D1–D5:** đọc từng mã D1-01…D5-27 phía dưới; 90 CPU_PASS theo hồ sơ lịch sử, không suy rộng GPU.
- **Track 1:** cấu hình devices CUDA có gate CPU nhưng chưa chạy device; 5 HAS_WARP import guards, ACK preflight/cap bounds, Zhang MAX UQ8.8 helper, giảm một phần readback, cache env flags production. RED 4 lỗi, 424 CPU passed trên tập hồi quy khi hoàn thành Track 1.
- **Track 3:** đã đối chiếu đúng 14 hàng sửa đổi trong báo cáo Track3; triển khai replay FP32 1,000,448 slots (E1024×T977), batch 2048, nén `next_obs` với `pending_next`, full strict FP32, `terminated` tách `truncated`, thực thi real Neighbor82 CPU, 13-cell Kaggle notebook 2×T4, device preflight. CUDA chưa chạy, VRAM chỉ estimator.
- **Track 2:** canonical MATD3 và MASAC CTDE/shared-independent, mask alive/valid, RF cap và fixed head entropy đúng, per-agent masked FP32 Adam không drift momentum UAV chết, replay-invalid critic freeze, V344 sửa Gumbel mask order và RNG global. Tổng CPU selected suite 501 tests.

## 2. Cách đọc trường trạng thái

- `CPU_PASS` ở D1–D5 là kết luận lịch sử của domain audit, không phải xác nhận trên GPU hay lại với cùng test khi thay thuật toán sau Track2.
- `CPU_PASS_PRODUCTION` hoặc `CPU_CONFIG_PASS_GPU_DEFERRED` của Track 1 phản ánh *phần CPU* pass; thông tin `why_not_full` nói rõ phần chưa làm.
- `CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED`: code canonical đã có kiểm tra CPU nhưng **không sửa** toàn bộ `learner.py`/`vanilla.py` cũ.
- `PARTIAL_CPU_VERIFIED_OPEN`: chỉ một phần được kiểm thử, không được kết luận đã giải quyết triệt để.
- `NOT_REPRODUCED` = không có bug RED tái hiện để sửa; `REJECTED` = không áp dụng đề xuất vì xung đột hoặc sai thuật toán. Hai trạng thái này không mặc định là lỗi production đang mở.

## 3. Danh mục D1–D5: 111/111 dòng gốc (kèm cập nhật Track1 mới nhất)

### D1-01 — Battery-Depleted Stationary UAVs Excluded from Collision Penalties in Zhang No-Shield Mode

**Domain 1 · mức độ CRITICAL · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:120-122, 146-154 (_zhang_penalty_v284)

**Nguyên nhân:** No-shield bỏ qua UAV chết trong phép duyệt va chạm; không kiểm tra vật cản đứng yên.

**Bản vá/quyết định tại Domain:** Bỏ điều kiện loại UAV cạn pin trong _zhang_penalty_v284; xét dead UAV trong swept pairs.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain1/D1_01_BEFORE.log`, `audit/domain1/D1_01_AFTER.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`.

### D1-02 — Energy Preflight Reserve Under-Estimates Actual Step Energy and Violates Mid-Step Exhaustion Invariant

**Domain 1 · mức độ CRITICAL · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:45-53, 57-78

**Nguyên nhân:** Preflight ước lượng không đủ TX learned, RX/listening/ACK sidecar; writeoff quên bù Kahan.

**Bản vá/quyết định tại Domain:** Bổ sung bound theo công suất tối đa, RX/listen và 8 ACK sidecar, cộng margin 1e-5; bù Kahan chính xác.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain1/D1_02_BEFORE.log`, `audit/domain1/D1_02_AFTER.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`.

### D1-03 — Hard `device != 'cpu'` Guards Block CUDA Execution for Active V394 Features

**Domain 1 · mức độ CRITICAL · kết luận lịch sử `DEFERRED`.** **Track 1 sau đó: `CPU_CONFIG_PASS_GPU_DEFERRED`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:59-64, 80-84, 89-92, 95-97, 105-106, 109-113

**Nguyên nhân:** Nhiều validation cấm device CUDA ở mission_v80 và script; phụ thuộc D5 race/host-readback.

**Bản vá/quyết định tại Domain:** Cố ý CHƯA gỡ guard CPU: người dùng yêu cầu CPU ổn trước; GPU/CUDA driver không khả dụng.

**Tại sao chưa sửa hết / giới hạn ở Domain:** D5-01 đã loại một phần CPU-only guard, nhưng V330 moving PHY vẫn cố ý chặn CUDA và runner còn CPU host-sync. Sandbox báo CUDA driver không có; không thể chạy tính đúng/sai, GPU-vs-CPU parity và race trên device; gỡ toàn bộ guard không có chứng cứ sẽ làm runtime fail/misreport. PHỤ THUỘC D5-01/D5-02.

**Đường dẫn bằng chứng trực tiếp:** Không có log trực tiếp trong giai đoạn này (SOURCE_REVIEW_ONLY).

**Loại chứng cứ:** `SOURCE_REVIEW_ONLY`. Nguồn chi tiết: `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`.

**Track 1 cập nhật cách giải quyết:** Thêm cờ opt-in `allow_unverified_cuda_v330` mặc định False; chỉ cho phép kết hợp V330 moving PHY+CUDA khi người chạy bật cờ, không làm thay đổi production Neighbor82 vì V330 là nhánh DSDV experiment riêng.

**Track 1 nguyên nhân còn tồn tại/chưa áp dụng:** Chưa chứng minh Warp event-time 100-slice đúng/race-free trên CUDA. Test chỉ kiểm tra validate contract trên CPU, không thực thi CUDA. Nếu chưa chạy GPU parity phải giữ cờ False.

**Track 1 đường dẫn code:** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py`

**Track 1 log:** `audit/track1/GREEN_EXTENDED_CPU_CASES.log`, `audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.json`.

### D1-04 — Zero-Copy Scratch Buffer Aliasing in `obstacle3_from_world_v332` Silently Overwrites Stored Observations

**Domain 1 · mức độ HIGH · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:152-162

**Nguyên nhân:** obstacle3_from_world trả tensor view alias scratch Warp làm observation bước trước biến đổi.

**Bản vá/quyết định tại Domain:** Return copy=True để snapshot observation độc lập.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain1/D1_04_BEFORE.log`, `audit/domain1/D1_04_AFTER.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`.

### D1-05 — Unbounded Out-of-AoI Drift (Missing Zhang Padding Area) & False Border-Cell Aliasing in `_observe_map_v79`

**Domain 1 · mức độ HIGH · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:37-40, 84-87

**Nguyên nhân:** No-shield cho phép XY trôi vô hạn ngoài AoI và clamp ô border khi observation ngoài vùng.

**Bản vá/quyết định tại Domain:** Thêm padding hữu hạn mặc định 200 m, clamp sau move, giữ penalty; ngoài AoI obs border=0.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain1/D1_05_BEFORE.log`, `audit/domain1/D1_05_AFTER.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`.

### D1-06 — Strict `<` vs Inclusive `<=` Building Boundary Mismatch & FP32 `x0 = x1 - vel * dt_s` Reconstruction Drift

**Domain 1 · mức độ HIGH · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:135-137, 200-201, 210-215, 231-232, 241-242

**Nguyên nhân:** Segment sweep dựng x0 từ x_end-v*dt làm sai khi velocity reset; dấu < bỏ sót tiếp xúc biên.

**Bản vá/quyết định tại Domain:** Lưu pos_prev_xy trước motion, dùng segment chính xác, check dấu <= cho tiếp xúc và dead stationary peers.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain1/P0_MOTION_PYTEST.log`, `audit/domain1/P0_MOTION_PYTEST2.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`.

### D1-07 — Hardcoded `dt_s = 1.0` in `_safe_xy_v79`, `_pair_safe_v79`, `_move_v79` & Seconds-vs-Ticks Mismatch in `_reward_v79` / `transition.py`

**Domain 1 · mức độ HIGH · kết luận lịch sử `DEFERRED`.** **Track 1 sau đó: `DEFERRED_FIXED_DT`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:25-30, 67-89, 133, 181-182, 192, 434-436, 454

**Nguyên nhân:** Các hàm legacy dùng đơn vị dt=1s trực tiếp; chuyển sang dt khác sẽ sai vận tốc/phạt/thời gian.

**Bản vá/quyết định tại Domain:** KHÔNG parameterize vì V394 có validation dt_s==1.0 và người dùng khóa dt=1s; cần thí nghiệm riêng để đổi.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Baseline V394 ràng buộc dt_s=1.0 giây. Kernel legacy còn dùng hằng số 1s và phép quy đổi giây/tick; sửa riêng 1 hàm sẽ làm không khớp MAC, sensing, reward và năng lượng. Chưa có yêu cầu thí nghiệm dt khác hay oracle xác minh; muốn hỗ trợ phải version hóa toàn bộ timebase.

**Đường dẫn bằng chứng trực tiếp:** Không có log trực tiếp trong giai đoạn này (SOURCE_REVIEW_ONLY).

**Loại chứng cứ:** `SOURCE_REVIEW_ONLY`. Nguồn chi tiết: `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`.

**Track 1 cập nhật cách giải quyết:** Giữ nguyên dt_s=1s đúng V394 baseline, không sửa từng module timebase đơn lẻ.

**Track 1 nguyên nhân còn tồn tại/chưa áp dụng:** Thay dt yêu cầu điều chỉnh đồng bộ MAC/sensing/kinematics/energy và test lại full timebase, ngoài phạm vi Track1 GPU enable.

**Track 1 đường dẫn code:** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py`

**Track 1 log:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.

### D1-08 — Procedural Scene Generator Bugs (`scene_v240`) — CPU `UnboundLocalError` for Circles, GPU `half_len = 0.0` Off-Map/GCS-Clearance Bug, Blackout Cells-vs-Metres Mismatch, and CPU 2-Tuple Unpack Crash

**Domain 1 · mức độ HIGH · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/environment/random_scene_v230.py:81-93, 135-142, 150

**Nguyên nhân:** CPU scene_v240 UnboundLocalError và radius/circle_m vs grid cells sai; Warp circle bound/GCS radius sai.

**Bản vá/quyết định tại Domain:** Khởi tạo hx,hy circle và chuẩn hóa bán kính; Warp sửa exclusion hình học và blackout scaling.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain1/D1_08_BEFORE.log`, `audit/domain1/D1_08_WARP_MANY_AFTER.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`.

### D1-09 — GPU Scene Generator Ignores `uav_initialization_id == 0` Under `scene_v240 != 0`, Bypasses `e`/`ep_id` Bounds Guard, and Uses FP32 for 50 m Spawn Separation

**Domain 1 · mức độ HIGH · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/kernels/random_scene_v230.py:73-120, 104, 148

**Nguyên nhân:** scene_v240 luôn sinh spawn ngẫu nhiên ngay khi uav_initialization_id=0; thiếu ep ID limit và khoảng cách FP64.

**Bản vá/quyết định tại Domain:** Tách nhánh fixed/random, guard episode_id<524287 và ID world, dùng khoảng cách FP64.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain1/D1_09_BEFORE.log`, `audit/domain1/D1_09_AFTER.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`.

### D1-10 — Missing `if HAS_WARP:` Guards in `propulsion_energy_v393.py`, `energy_preflight_v383.py`, and `radio_energy_v383.py`

**Domain 1 · mức độ MEDIUM · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/kernels/propulsion_energy_v393.py:7-9

**Nguyên nhân:** @wp.func/@wp.kernel ở cấp module gây lỗi import khi thiếu Warp.

**Bản vá/quyết định tại Domain:** Guard HAS_WARP ở 4 module năng lượng/ACK, deferred import type và helper.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain1/D1_10_BEFORE.log`, `audit/domain1/D1_10_AFTER.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`.

### D1-11 — Stale `per_env_penalty[e]` Telemetry Leak on Blocked Environments & Dead-UAV Action Penalization in `_v215_post_reward_disk_excess_open`

**Domain 1 · mức độ MEDIUM · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/gpu/kernels/disk_penalty_v388.py:14-29, 39-43, 46-56

**Nguyên nhân:** disk penalty blocked world giữ giá trị cũ; UAV chết vẫn bị phạt action.

**Bản vá/quyết định tại Domain:** Gán penalty=0 khi blocked, thêm battery guard và truyền battery từ world.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain1/D1_11_BEFORE.log`, `audit/domain1/D1_11_AFTER2.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`.

### D1-12 — `_move_v79` Missing `failed[e]` Entry Guard and Asymmetric Phase-2 Depleted-UAV Pairwise Blind Spot

**Domain 1 · mức độ HIGH · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:104-108, 142-157

**Nguyên nhân:** Legacy _move_v79 chạy ngay cả khi failed, phase 2 bỏ qua dead UAV có index thấp.

**Bản vá/quyết định tại Domain:** Fail-fast failed[e] từ đầu; kiểm tra mọi unordered UAV pair, dead stationary.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain1/D1_12_BEFORE.log`, `audit/domain1/D1_12_AFTER.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`.

### D1-13 — Inflated-AABB vs Euclidean Corner Geometry Mismatch in Rectangular Building Safety Checks & GPU/CPU Wall-Tolerance Parity Mismatch

**Domain 1 · mức độ MEDIUM · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:33-40, 45-63

**Nguyên nhân:** AABB nở margin tạo va chạm góc giả với hình chữ nhật, CPU/GPU không thống nhất dung sai tường.

**Bản vá/quyết định tại Domain:** Exact rounded rectangle segment/corner distance cho 2D CPU + Warp; thống nhất wall tolerance 1e-4m.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain1/D1_13_BEFORE.log`, `audit/domain1/D1_13_WALL_AFTER.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`.

### D1-14 — `zhang_obstacle3_v332.py` Hardcoded `n != 10` Rejects Valid V240 15/20-Building Scenes & Unconditional `-buildings[idx, 3]` Negation

**Domain 1 · mức độ MEDIUM · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:54, 114, 146-147 (vs gpu/mission_v79_parameters.py:76)

**Nguyên nhân:** Obstacle adapter hardcode đúng 10 buildings; circular 4th field bị hiểu sai là -hy.

**Bản vá/quyết định tại Domain:** Adapter chấp nhận n>=1 và giữ 10 slots output; circle dùng khoảng cách radial thay vì rectangle.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain1/D1_14_BEFORE.log`, `audit/domain1/D1_14_AFTER.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`.

### D1-15 — Selective Reset Leaks in `reset_world_v67` (`q_expiry` Segment 0 Unwiped; `rng` Reuses `hello_due` Draw)

**Domain 1 · mức độ MEDIUM · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:115-116, 133-136, 212-217 *(secondary note: mission_v79_reset_obs.py:33-107 does not clear scratch v_safe/candidates, which are overwritten on step 1)*

**Nguyên nhân:** reset chọn lọc bỏ sót q_expiry; RNG legacy không advance initial draw.

**Bản vá/quyết định tại Domain:** Clear q_expiry tất cả slot ở env reset; advance MAC RNG riêng legacy, giữ mode-2 Neighbor82.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain1/D1_15_BEFORE.log`, `audit/domain1/D1_15_FULL_AFTER.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`.

### D1-16 — Velocity Not Zeroed Upon Mid-Step Battery Exhaustion, Leaking Non-Zero Velocity for Dead UAVs for 1 Step

**Domain 1 · mức độ MEDIUM · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:35-50, 82-98

**Nguyên nhân:** Pin về 0 giữa step làm radio chết nhưng velocity vẫn khác 0 trong state.

**Bản vá/quyết định tại Domain:** Set velocity XY=0 khi depleted cho cả Warp legacy/shield/no-shield và CPU.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain1/D1_16_BEFORE_ORIGINAL.log`, `audit/domain1/D1_16_AFTER.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`.

### D1-17 — Dead Steady-Level Propulsion Calculation (3 Redundant `wp.sqrt`) in `_move_nominal_force_accel_v393`

**Domain 1 · mức độ LOW · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:88-95

**Nguyên nhân:** Gia tốc mover dư thừa phép tính Zeng blade/ind/par không sử dụng.

**Bản vá/quyết định tại Domain:** Bỏ các phép tính chết, giữ công suất có accel hiện có.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain1/D1_16_18_REGRESSIONS.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`.

### D1-18 — CPU `transition.py` Continues Computing and Debiting Energy for Already-Dead UAVs

**Domain 1 · mức độ LOW · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/environment/transition.py:236-251

**Nguyên nhân:** CPU legacy vẫn gọi uav_step_energy_j và thao tác pin cho UAV đã chết.

**Bản vá/quyết định tại Domain:** Skip nhánh dead trước propulsion debit, set radio và vel zero.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain1/D1_16_18_REGRESSIONS.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`.

### D1-19 — Hardcoded Zeng Propulsion Constants and Zhang Penalty Weights (`30.0`, `20.0`) Ignore Config Overrides

**Domain 1 · mức độ LOW · kết luận lịch sử `PARTIAL_CPU_PASS`.** **Track 1 sau đó: `DEFERRED_ZENG_CALIBRATION`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/kernels/propulsion_energy_v393.py:17-25

**Nguyên nhân:** Trọng số reward 30/20 và các hằng số Zeng hardcode thay vì params.

**Bản vá/quyết định tại Domain:** Đã thêm zhang_omega3/zhang_omega4, wire vào cả endpoint+sweep; chưa port Zeng struct configurability.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Phần Zhang penalty 30/20 đã tham số hóa và test override CPU PASS, nhưng hệ số Zeng trong Warp propulsion còn literal. Đổi toàn bộ mô hình lực đẩy thành configurable cần API/đơn vị chuẩn và ablation hiệu chuẩn, nếu sửa cục bộ có thể làm sai energy budget so với V394.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain1/D1_19_BEFORE.log`, `audit/domain1/D1_19_AFTER.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`.

**Track 1 cập nhật cách giải quyết:** Giữ giá trị vật lý Zeng của baseline, Zhang omega3/4 đã tham số hóa từ D1.

**Track 1 nguyên nhân còn tồn tại/chưa áp dụng:** Mở biến mọi hằng Zeng sẽ thay mô hình năng lượng khoa học cần ablation/calibration; không phải CUDA blocker.

**Track 1 đường dẫn code:** `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py`

**Track 1 log:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.

### D1-20 — Unclamped Negative `joules` in `debit_battery_v388` Silently Charges Battery

**Domain 1 · mức độ LOW · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/gpu/kernels/battery_debit_v388.py:6-16

**Nguyên nhân:** debit_battery_v388 nhận joules âm và làm tăng pin.

**Bản vá/quyết định tại Domain:** Guard joules<=0.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain1/D1_20_BEFORE.log`, `audit/domain1/D1_20_AFTER.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`.

### D1-21 — Legacy `commit_retirement_v252` Post-MAC Retirement Hazard

**Domain 1 · mức độ LOW · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/gpu/kernels/mission_energy_v252.py:24-33

**Nguyên nhân:** Hàm legacy commit_retirement_v252 nếu gọi sau MAC gây retirement sai thời điểm.

**Bản vá/quyết định tại Domain:** Disable/fail-closed legacy API; V394 dùng snapshot_preflight_v383 + commit_retirement_v383.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain1/D1_21_BEFORE.log`, `audit/domain1/D1_21_AFTER.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`.

### D1-22 — CPU `building_segment_hits` Strict 4-Tuple Unpack & Sub-`1e-12` Shirley-Chiu Parity

**Domain 1 · mức độ LOW · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/environment/rect_geometry_v234.py:59-61

**Nguyên nhân:** CPU unpack strict 4 cột bỏ tùy chọn cylinder 5; Shirley-Chiu near-zero vector dùng exact zero.

**Bản vá/quyết định tại Domain:** Unpack b[:4], threshold norm<1e-12.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain1/D1_22_BEFORE.log`, `audit/domain1/D1_22_AFTER.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`.

### D2-01 — Mutual Exclusion of Zhang Eq. (16) MAX Fusion and Xue Eq. (9) AoI Freshness Decay

**Domain 2 · mức độ CRITICAL · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py:15-16, 183-184

**Nguyên nhân:** Code cấm Zhang MAX + Xue AoI (eta>0), mặc dù raw counts đã giữ provenance riêng.

**Bản vá/quyết định tại Domain:** Cho phép MAX + AoI nếu static_raw_count=True; từ chối tổ hợp UQ8.8 không có eta và provenance sai.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain2/D2_01_09_BEFORE.log`, `audit/domain2/D2_01_09_AFTER.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`.

### D2-02 — Xue Eq. (9) Upload-Time Mass Discounting Replaced by Continuous Post-Delivery EWMA Count Decay; `ledger_rx_age_s` Dead in Warp

**Domain 2 · mức độ CRITICAL · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:163, 173

**Nguyên nhân:** Hợp nhất EWMA suy giảm sau khi giao gói và không sử dụng ledger_rx_age_s tại thời điểm nhận.

**Bản vá/quyết định tại Domain:** Thêm fusion_v395; chiết khấu bằng exp(-eta*receive_delay) một lần, giải mã số đếm tương đương và giữ snapshot GCS qua thời gian.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain2/D2_02_05_BEFORE.log`, `audit/domain2/D2_10_11_AFTER_EXTRA.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`.

### D2-03 — Xue Verification-Disallowed-in-Blackout Constraint (`C3 / Eq. 18`) Violated in `mission_v288.py` and `_reward_v79`

**Domain 2 · mức độ CRITICAL · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:48-89 (_compute_zhang_reward_v288)

**Nguyên nhân:** V288 thưởng khám phá dựa vào map chỉ tồn tại trên UAV dù không giao về GCS trong blackout.

**Bản vá/quyết định tại Domain:** Cờ enforce_xue_blackout_c3_v395 mặc định True: reward dùng DS tại GCS; local-only không còn xác minh.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain2/D2_03_07_10_BEFORE.log`, `audit/domain2/D2_03_07_10_AFTER.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`.

### D2-04 — `mission_v288.py` and `gcs_information_gain_v387.py` Omit `exp(-eta * age)` Decay in UQ8.8 Mode

**Domain 2 · mức độ CRITICAL · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:48-89, 130-135

**Nguyên nhân:** Reward V288/GCS getter quên eta khi đọc UQ8.8/DS; có nguy cơ thưởng dù thông tin đã cũ.

**Bản vá/quyết định tại Domain:** Cùng fusion_v395 (eta) cho V288 và GCS information gain; chặn trùng r_tp.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain2/D2_10_11_AFTER_EXTRA.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`.

### D2-05 — Hardcoded `aoi_ewma=True` in `WarpParallelMissionV79.__init__` Breaks `static_raw_count=True`, Kills Monotonic MAC Branch & Causes 256× Amplification

**Domain 2 · mức độ CRITICAL · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:148

**Nguyên nhân:** World V79 hardcode aoi_ewma=True, branch raw-count không được phép, gây diễn giải UQ8.8 sai 256x.

**Bản vá/quyết định tại Domain:** World dùng (not static_raw_count), bỏ NotImplemented raw; bộ nguồn cung cấp monotonie counts và ACK generation.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain2/D2_02_05_BEFORE.log`, `audit/domain2/D2_05_06_12_DELIVERY_E2E_GREEN.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`.

### D2-06 — 256× UQ8.8 Scaling Inflation & Unbounded EWMA Oscillation / Hover Farming in `gcs_max_gain_v364` / `peer_max_gain_v364`

**Domain 2 · mức độ CRITICAL · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:182-204

**Nguyên nhân:** MAX gain dùng số đếm UQ8.8 như integer thật và mất chống lặp/dao động tại nhiều origin.

**Bản vá/quyết định tại Domain:** Bộ nhớ HWM pos/neg mỗi cell; gain tăng chỉ khi vượt mức cao nhất, UQ8.8 chia 256 đúng.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain2/D2_05_06_12_DELIVERY_TEST.log`, `audit/domain2/D2_05_06_12_DELIVERY_E2E_GREEN.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`.

### D2-07 — Target Discovery Oscillation Farming (`once_per_cell=0`), False-Positive Payment & Double-Rewarding in `mission_v288.py`

**Domain 2 · mức độ CRITICAL · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:79-88, 144-147, 168-171

**Nguyên nhân:** Nhận thưởng lặp khi crossing rồi uncrossing, trả thưởng false alarm và cộng đồng thời r_tp + Zhang bonus.

**Bản vá/quyết định tại Domain:** Neighbor82 default once-per-cell=True, truth gate, Xue C3, r_tp=0, fail closed nếu dùng V288+rtp khác 0.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain2/D2_03_07_10_BEFORE.log`, `audit/domain2/D2_07_PRODUCTION_ANTIFARM_REGRESSION.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`.

### D2-08 — `gcs_information_gain_v387.py` CUDA Device-Mismatch Crash, Synchronous `.numpy()` Stall, Side-Effecting Getter & Missing `done[e]` Guard

**Domain 2 · mức độ HIGH · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - scripts/gpu/gcs_information_gain_v387.py:34, 56-70

**Nguyên nhân:** Getter gcs_information_gain đọc `.numpy()` mỗi bước gây CPU/GPU stall và thay đổi state khi gọi lặp.

**Bản vá/quyết định tại Domain:** Hợp nhất trực tiếp Warp, reduce tensor trên device; cache last_ep,last_step và reset chọn lọc.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain2/D2_08_INITIAL_REGRESSION.log`, `audit/domain2/D2_08_AFTER.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`.

### D2-09 — Persistent Scratch Buffer Aliasing Silently Overwrites Stored Observations in `zhang_local_ds_v280.py` and `zhang_eq26_footprint_v287.py`

**Domain 2 · mức độ HIGH · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py:58-70

**Nguyên nhân:** Observation localDS55/footprint95 trả view vào scratch buffer, bước sau overwrite dữ liệu bước trước.

**Bản vá/quyết định tại Domain:** Trả copy=True cho cả hai output; snapshot bất biến.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain2/D2_01_09_BEFORE.log`, `audit/domain2/D2_01_09_AFTER.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`.

### D2-10 — Missing Per-UAV Blackout AoI Counter $\theta_t^k$ (Xue Eq. 8, 15, 20) & Unmasked Blackout TX in Legacy `WarpParallelMissionV79`

**Domain 2 · mức độ HIGH · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py:203-210

**Nguyên nhân:** Thiếu per-UAV blackout dwell theta, legacy V79 không lọc send intention theo action mask và lưu stale dest nếu failed.

**Bản vá/quyết định tại Domain:** Thêm theta/norm, reset chọn lọc, penalty opt-in; V79 dùng unfailed mask resolver; xóa stale dest=-1.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain2/D2_03_07_10_BEFORE.log`, `audit/domain2/D2_10_TX_FAIL_CLOSED_AFTER.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`.

### D2-11 — Post-Delivery Decay in `_reward_v79` Drops `tp_active` While `tp` Remains Latched, Causing Mission-Success vs. Reward Divergence

**Domain 2 · mức độ HIGH · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:423-462 (_reward_v79)

**Nguyên nhân:** tp_active bị gỡ sau khi DS decay xuống dưới ngưỡng, trong khi tp mission latch không mất.

**Bản vá/quyết định tại Domain:** Bỏ unlink true-positive trong reward decay; chỉ quản lý false-positive unlatch hợp lệ.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain2/FINAL_D2_D1_NEIGHBOR82_CPU_REGRESSIONS.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`.

### D2-12 — `mac_delivery_v383.py` Drops Novel EWMA Observations from Gain Metrics, Lets Stale Confirming Uploads Claim Zero-Delay AoI Bonus & Non-EWMA Timestamp Desync

**Domain 2 · mức độ HIGH · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:157-212

**Nguyên nhân:** Timestamp last-receive/latest không phân biệt gói mới thực sự kích hoạt bằng chứng, EWMA gen mới vẫn có thể lạm dụng novelty.

**Bản vá/quyết định tại Domain:** Tách gcs_trigger_gen/rx_us; accepted gain theo tăng count; stale packet không lùi gcs_latest, E2E true.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain2/D2_05_06_12_DELIVERY_TEST.log`, `audit/domain2/D2_05_06_12_DELIVERY_E2E_GREEN.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`.

### D2-13 — `dempster_shafer.py` Sentinel Bypass (`gen_ts_s < 0`), Missing `eta` Validation, Rejuvenation Discounting, Negative Mass Leak & Uncapped Single-FA Confirmation

**Domain 2 · mức độ MEDIUM · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/belief/dempster_shafer.py:183, 220-230, 233-254, 279-292, 311-312, 342-358

**Nguyên nhân:** CPU DS không bỏ sentinel gen=-1, thiếu eta validation và mass cap cho một false alarm.

**Bản vá/quyết định tại Domain:** Bỏ slot chưa xác nhận, eta>=0, clamp mass, mặc định max_mass=.8 (uncapped None explicit), UQ8.8 validate.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain2/D2_BELIEF_BEFORE.log`, `audit/domain2/D2_13_14_AFTER.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`.

### D2-14 — `v149_ds_reference.py` Independent `n_eff_cap=25` Clamping Destroys Zhang Eq. (17), Unshifted FP64 Underflow Crash & Silent NaN Propagation

**Domain 2 · mức độ MEDIUM · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/v149_ds_reference.py:20-39

**Nguyên nhân:** FP64 reference dùng cap n_eff=25 sai lệch Eq17; thiếu log-shift và kiểm tra NaN/negative.

**Bản vá/quyết định tại Domain:** StableDSOptions default cap=None, log-domain stable shift, kiểu float64 nội bộ, lỗi NaN/negative fail-fast.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain2/D2_BELIEF_BEFORE.log`, `audit/domain2/D2_13_14_AFTER.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`.

### D2-15 — Default `confirm_th=0.90` & `ds_uncertainty_ceiling=0.20` Drift from Zhang (2024) Table II ($\tau=0.95$, No Ceiling)

**Domain 2 · mức độ MEDIUM · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:88-89

**Nguyên nhân:** Code default tau=.90 và uncertainty_ceiling=.20 không khớp Zhang tau=.95 không gate phụ.

**Bản vá/quyết định tại Domain:** Đổi defaults .95/1.0 tại GPUWorldV79Params và DS correlation helper; explicit YAML/user override giữ nguyên.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain2/D2_15_20_BEFORE.log`, `audit/domain2/D2_BASELINE_FIXES_V2.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`.

### D2-16 — `_ds_v79` Missing Negative/NaN Input Guards, FP32 Asymmetric Cancellation (`mf != me`) & `_deng_norm_v79` `1e-7` Cutoff

**Domain 2 · mức độ MEDIUM · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_ds.py:15-24, 27-61

**Nguyên nhân:** DS Warp thiếu guard negative/NaN; FP32 hủy chữ số khi logmf != logme; Deng bỏ hạng thấp ở 1e-7.

**Bản vá/quyết định tại Domain:** wp.float64 log evidence internals (fp32 output), validation, giảm cutoff entropy 1e-30, cập nhật call ABI.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain2/D2_16_BEFORE.log`, `audit/domain2/D2_16_AFTER4.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`.

### D2-17 — `ds_correlation_mitigation.py` Hardcodes SUM Fusion, Freezes `indep_pos_hits` on Hover & Never Clears `uav_pos_mask`

**Domain 2 · mức độ MEDIUM · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/belief/ds_correlation_mitigation.py:108-124, 132-134, 149-151

**Nguyên nhân:** Mitigator dùng SUM bất chấp Zhang MAX, hover không tăng independent count sau cooldown, mask positive không clear.

**Bản vá/quyết định tại Domain:** Thêm fusion_mode=zhang_max default, last_indep_pos_step, mask clear khi net negative evidence chiếm ưu thế.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain2/D2_BELIEF_BEFORE.log`, `audit/domain2/D2_17_21_AFTER.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`.

### D2-18 — Sensing RNG Hazards: Legacy `_sense_visible_v79` Overflow & FoV Coupling, Silent RNG Stream Switch in `sensing_v267.py` & Unchecked Bitfield Packing

**Domain 2 · mức độ MEDIUM · kết luận lịch sử `PARTIAL_CPU_PASS`.** **Track 1 sau đó: `DEFERRED_RNG_ABI`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:226, 272

**Nguyên nhân:** RNG legacy dùng int32 XOR có rủi ro overflow/coupling FoV; bitfield không mask, alias khi episode>524287.

**Bản vá/quyết định tại Domain:** Per-cell draw độc lập + mask 13/19/11/3/9 bits, sensor mode truyền explicit; FoV common-cell parity CPU.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Đã mask bitfield và có draw per-cell, nhưng khóa episode 19-bit có thể alias nếu episode>=524288; scene_v240 hiện guard giới hạn, không có key encoding phổ quát an toàn ngoài miền đó. Không có CUDA để chứng minh common-random-number/bit parity; thay encoding thay đổi RNG và kết quả nghiên cứu.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain2/D2_18_RNG_AFTER.log`, `audit/domain2/D2_18_19_07_FOCUSED.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`.

**Track 1 cập nhật cách giải quyết:** Giữ giới hạn RNG episode 19-bit kèm guard của D2, không đổi seed/key packing khi chuẩn bị GPU.

**Track 1 nguyên nhân còn tồn tại/chưa áp dụng:** Thay key RNG phá reproducibility, chưa có GPU common-random parity; scope V394 dưới 524288 episode.

**Track 1 đường dẫn code:** `research/zhang_xue/src/zhang_xue/gpu/kernels/sensing_v267.py`

**Track 1 log:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.

### D2-19 — UQ8.8 Fixed-Point Saturation Ceiling (`255.996`) When `ds_aoi_eta == 0.0` and Zero-Trap Underflow Below `0.001953`

**Domain 2 · mức độ MEDIUM · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:285-298

**Nguyên nhân:** UQ8.8 saturates 65535 khi eta=0 và decay quá nhỏ làm lượng dương thành 0 vĩnh viễn.

**Bản vá/quyết định tại Domain:** Cấm UQ8.8 eta0 (yêu cầu raw-count), giữ ít nhất 1 LSB khi lượng dương nhưng làm tròn 0.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain2/D2_01_09_BEFORE.log`, `audit/domain2/D2_18_19_07_FOCUSED.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`.

### D2-20 — Domain Boundary Inconsistency at `x == 1000.0` / `y == 1000.0` Across Sensing, Local DS & Blackout Kernels

**Domain 2 · mức độ LOW · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:215, 218

**Nguyên nhân:** x=y=1000 được kẹp sang ô19 dù domain DS là [0,1000).

**Bản vá/quyết định tại Domain:** Dùng >=1000 ngoài domain trong sensor/local map; unknown thay vì alias ô biên.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain2/D2_15_20_BEFORE.log`, `audit/domain2/D2_BASELINE_FIXES_V2.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`.

### D2-21 — Harness & Utility Validation / Hardcoding Bugs (`peer_ds_evidence_v340.py`, `aoi_metrics.py`, `coverage_metrics.py`, `keyed_rng.py`, `gimbal_cone.py`)

**Domain 2 · mức độ LOW · kết luận lịch sử `PARTIAL_CPU_PASS`.** **Track 1 sau đó: `CPU_PASS_GPU_DEFERRED`.**

**Nguồn code:** - scripts/gpu/peer_ds_evidence_v340.py:52, 61, 66, 69, 82

**Nguyên nhân:** Peer harness hardcode 24 steps, coverage index không validate, keyed RNG overflow, AoI dt=1, gimbal bool.

**Bản vá/quyết định tại Domain:** Peer harness chấp nhận steps/device param; validate dt/bounds/dedup/uint32; gimbal slew validation.

**Tại sao chưa sửa hết / giới hạn ở Domain:** CPU helpers và validation đã được test. Harness peer-then-mule vẫn cấp phát World ở CPU; chưa có đường GPU end-to-end và test throughput/parity của harness; tự đổi device có thể làm hỏng replay/metadata.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain2/D2_BELIEF_BEFORE.log`, `audit/domain2/D2_17_21_AFTER.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`.

**Track 1 cập nhật cách giải quyết:** Peer-then-mule evaluation harness nhận tham số/CLI device; cấp phát Torch/Warp xy, dest, HELLO power cùng device; CPU smoke đã chạy thực tế, không chỉ inspect signature.

**Track 1 nguyên nhân còn tồn tại/chưa áp dụng:** Chưa chạy peer evidence harness trên CUDA; không đạt GPU parity/throughput cho peer+data mule nên giữ deferred phần GPU.

**Track 1 đường dẫn code:** `scripts/gpu/peer_ds_evidence_v340.py`

**Track 1 log:** `audit/track1/GREEN_EXTENDED_CPU_CASES.log`, `audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.json`.

### D3-01 — Decode-Time Gain Evaluation in `_source_frame_sinr_v319` Retroactively Erases Interference From Dead/Blackout Radios and Permits Mid-Frame Blackout Bypass

**Domain 3 · mức độ HIGH · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:9-40, 147-161; phy_v67.py:178-191

**Nguyên nhân:** Dùng gain tại thời điểm kết thúc khung làm mất nhiễu đã phát và có thể nhận dữ liệu sau blackout.

**Bản vá/quyết định tại Domain:** Tích phân P_rx(t)=P_tx,gain(t) theo mỗi lát PHY, tích phân nhiễu cùng kênh, fail-closed khi tín hiệu ngắt.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain3/P0_PHY_BEFORE_VALID.log`, `audit/domain3/P0_PHY_CROSS_AFTER2.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`.

### D3-02 — `apply_source_snapshot_policy_v330` Caches Stale Non-Zero Gains Across Blackout-Zone Crossings and Radio Death for Up to 100 ms

**Domain 3 · mức độ HIGH · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/gpu/kernels/phy_motion_v330.py:56-88 (specifically lines 71–83)

**Nguyên nhân:** Snapshot 100 ms/1m giữ link cũ dù blackout/radio chết trong giữa khoảng làm mới.

**Bản vá/quyết định tại Domain:** Chuyển zero-gain/positive ngay, radio chết xóa gain và cache timestamp; duy trì lịch 10ms.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain3/P0_PHY_BEFORE_VALID.log`, `audit/domain3/P2_TOPOLOGY_AFTER.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`.

### D3-03 — `_source_overlap_energy_v384` Hardcodes `{1, 6, 11}` Buckets, Mis-Isolates Non-Multichannel Diagnostics, and Charges RX Listen Energy Across All 3 Channels Simultaneously

**Domain 3 · mức độ HIGH · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:70-101, 104-110, 118-130

**Nguyên nhân:** Năng lượng nghe/CCA cộng cả 3 kênh và sai điều kiện chồng phổ khi các radio chọn kênh khác.

**Bản vá/quyết định tại Domain:** Dùng selected CCA channel và abs(ch1-ch2)<5, nhiễu RX chỉ cộng phát đúng kênh, giữ TX/RX half duplex.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain3/P0_PHY_BEFORE_VALID.log`, `audit/domain3/P0_PHY_CROSS_AFTER2.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`.

### D3-04 — `_source_overlap_energy_v384` Subtracts Static `ack_tx_w_v383` Instead of Latched `ack_sidecar_w_v392`, Corrupting Diagnostic `rx_interf_energy`

**Domain 3 · mức độ MEDIUM · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:94-95, 130

**Nguyên nhân:** Năng lượng tín hiệu ACK sidecar bị tính theo công suất fallback chứ không phải công suất lúc bắt đầu.

**Bản vá/quyết định tại Domain:** `ack_sidecar_w_v392` đã chốt theo slot, dùng chính xác trong tích phân desired/interference.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain3/D3_04_21_14_GREEN.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`.

### D3-05 — `_v337_main_tx_w` Ignores Latched ACK Power in `s.frame_tx_power` in `route_mode in (0, 1)` Without HELLO/DATA Power Control

**Domain 3 · mức độ MEDIUM · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/gpu/kernels/frame_rf_v383.py:6-14; mac_v67.py:227-239, 249

**Nguyên nhân:** Main ACK ST_TX_ACK trong route mode legacy đọc power thiết lập lại, không đọc frame latched.

**Bản vá/quyết định tại Domain:** `_v337_main_tx_w` dùng frame_tx_power khi ST_TX_ACK ở mọi route mode.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain3/P1_ENERGY_FOCUSED3.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`.

### D3-06 — Hardcoded PA Slope `5.0e-6` (`η = 0.20`) Across 11 Active Kernel Expressions Violates Energy Conservation if PA Efficiency or `pa_dc_w` Changes

**Domain 3 · mức độ HIGH · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:32, 40 (5.e-6)

**Nguyên nhân:** Hệ số chuyển công suất PA bị mã hóa cứng 5e-6 trong 11 đường PHY/MAC active.

**Bản vá/quyết định tại Domain:** Thêm pa_static_w,pa_slope cho params/SimDims, thay 11 vị trí dùng dims.pa_slope; validation số hữu hạn.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain3/P1_ENERGY_FOCUSED3.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`.

### D3-07 — `phy_v67.py` `_in_blackout_v67` Uses `if bo_stride > 0:` Instead of Column Count, Causing OOB Memory Read on 2-Column Per-Env Arrays and Dropping Column 2 on Shared 3-Column Arrays

**Domain 3 · mức độ HIGH · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:60 (NumPy) vs. 143-145 (Warp)

**Nguyên nhân:** _in_blackout_v67 kiểm tra bo_stride để đọc radius per-row, làm mất radius khi shared (M,3) stride0.

**Bản vá/quyết định tại Domain:** Dùng shape[1]>=3 để chọn radius per-row; giữ unit radius theo shape.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain3/P0_PHY_BEFORE_VALID.log`, `audit/domain3/P0_PHY_CROSS_AFTER2.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`.

### D3-08 — `roof_diffraction_v250.py` Uses 2D Horizontal Projection (Overestimating Fresnel `v` on Steep 3D Links), Returns `0.0 dB` Inside Building Footprints, and Hardcodes Wavelength

**Domain 3 · mức độ HIGH · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py:13, 30-49, 54-90

**Nguyên nhân:** Nhiễu xạ rooftop lấy 2D horizontal thay slant 3D, bỏ qua đoạn truyền qua nội thất mái.

**Bản vá/quyết định tại Domain:** Viết lại `roof_diffraction_v250.py`, slant ray, h_perp, λ nguồn UavNetSim, interior-footprint, Warp/NumPy parity.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain3/P0_ROOF_AFTER.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`.

### D3-09 — `phy_v67.py` CPU/Warp Parity Divergence on `rooftop_knife_edge` With Cylinders and Missing Physical-Coordinate Endpoint Sorting in NumPy

**Domain 3 · mức độ MEDIUM · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:77-89, 195-211

**Nguyên nhân:** CPU/Warp rooftop có xử lý khác nhau với cylinder, hướng đầu mút khiến sai số float32.

**Bản vá/quyết định tại Domain:** Host rejects cylinder trong rooftop mode; Warp fail-closed cylinder; xếp thứ tự đầu mút trước geometry intersection.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain3/P3_LEGACY_PHY_IMPORT_CHECK.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`.

### D3-10 — Legacy `phy.py` Warp Kernel Has Wrong `g0` (+0.0945%), Broken FP32 Reciprocity, Missing `z >= 0` Vertical Check, and Out-of-World Blackout Clamping

**Domain 3 · mức độ MEDIUM · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/gpu/kernels/phy.py:25, 67-68, 96, 166-167, 187, 230-247

**Nguyên nhân:** `kernels/phy.py` legacy dùng gain g0 lệch pinned nguồn, clamp ngoài bản đồ và thiếu lower z/reciprocity.

**Bản vá/quyết định tại Domain:** Dùng source UavNetSim g0 và NLoS, reject outside blackout, thêm z>=0, sort XYZ đầu mút trước kiểm tra vật cản.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain3/P3_LEGACY_PHY_IMPORT_CHECK.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`.

### D3-11 — CPU Reference `communication/channel.py` Deviates From UavNetSim-v1 PHY (Peak vs. Overlap SINR, Single-Lock RX, Single-Channel, Missing `radio_alive`, Unlatched TX Power)

**Domain 3 · mức độ MEDIUM · kết luận lịch sử `PARTIAL_CPU_PASS`.** **Track 1 sau đó: `DEFERRED_UPSTREAM_REFERENCE`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/communication/channel.py:6-27, 94-112, 129, 159

**Nguyên nhân:** CPU reference `communication/channel.py` không loại dead TX, power không chốt, chỉ một kênh và SINR nhiễu đỉnh.

**Bản vá/quyết định tại Domain:** Sửa radio_alive, channel overlap, tx-frame-power latch, ACK channel; giữ peak-lock legacy để tránh phá nghiệm thu cũ.

**Tại sao chưa sửa hết / giới hạn ở Domain:** CPU reference mới sửa alive, channel và công suất chốt, nhưng vẫn dùng peak single-lock SINR thay vì tích phân theo đoạn giao nhau và bộ nhận nhiều lock. Chưa dựng đủ trace so sánh trên cùng thứ tự sự kiện với UavNetSim, port vội sẽ làm thay đổi benchmark legacy.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain3/D3_11_CPU_REFERENCE_PARTIAL.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`.

**Track 1 cập nhật cách giải quyết:** Không thay kênh Python NumPy CPU tham chiếu; Warp dùng PHY kernel khác.

**Track 1 nguyên nhân còn tồn tại/chưa áp dụng:** Tương đương packet event interference/overlap với UavNetSim cần trace oracle riêng, không thể kết luận từ test Warp đơn lẻ.

**Track 1 đường dẫn code:** `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py`

**Track 1 log:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.

### D3-12 — `radio_energy_v383.py:57` Computes `actual[e, u]` Without Kahan Compensation `comp[e, u]`, Causing Battery-Ledger Drift Near Depletion

**Domain 3 · mức độ MEDIUM · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:57, 63-66

**Nguyên nhân:** Radio actual spend bị min(battery,joules), bỏ qua số dư hiệu dụng Kahan compensation.

**Bản vá/quyết định tại Domain:** Giới hạn actual bằng max(0,battery-comp), funded RX fraction clamp 0..1.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain3/P1_ENERGY_FOCUSED3.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`.

### D3-13 — Uncalled Legacy Energy Kernels (`radio_listen_v345.py`, `ack_power_v373.py`, `hello_power_v337.py`, `data_power_v343.py`) Remain Importable With Active Defects

**Domain 3 · mức độ LOW · kết luận lịch sử `PARTIAL_CPU_PASS`.** **Track 1 sau đó: `DEFERRED_LEGACY_ENERGY`.**

**Nguồn code:** radio_listen_v345.py:22-33; ack_power_v373.py:29-38; hello_power_v337.py:29-33; data_power_v343.py:23-27

**Nguyên nhân:** 4 kernel energy legacy không gọi ở đường active, nhưng dead battery, RX union và API thiếu giới hạn pin tối đa / PA scalar.

**Bản vá/quyết định tại Domain:** Thêm dead/overflow guard cho listen, TX union khi có, funded energy min, ACK âm airtime guard; giữ nguyên ABI 4 kernel.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Bốn energy kernel legacy chưa dùng trên production, API cũ không nhận đủ PA slope/e_max_j và một nhánh ACK còn dùng 5e-6. Đã thêm guard/capping ở các ca tương thích; muốn xóa sai số còn lại phải thay API + callers + hồi quy legacy, không có kiểm thử tương ứng.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain3/D3_13_LEGACY_ENERGY_GREEN.log`, `audit/domain3/D3_13_BACKWARD_COMPAT_FIX.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`.

**Track 1 cập nhật cách giải quyết:** Giữ 4 kernel năng lượng legacy chưa còn active trong production thay vì sửa API lén.

**Track 1 nguyên nhân còn tồn tại/chưa áp dụng:** Cần version API/trace compatibility khi mở lại legacy, không ảnh hưởng main radio_energy_v383 theo contract V394.

**Track 1 đường dẫn code:** `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py`

**Track 1 log:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.

### D3-14 — Hardcoded 6-UAV / `gcs_id == 6` Topology in `gcs_rf_v323.py`, `phy_motion_v330.py`, and `mission_v80.py`

**Domain 3 · mức độ MEDIUM · kết luận lịch sử `PARTIAL_CPU_PASS`.** **Track 1 sau đó: `DEFERRED_FIXED_SWARM`.**

**Nguồn code:** gcs_rf_v323.py:18; phy_motion_v330.py:27, 30, 47; mission_v80.py:151-155

**Nguyên nhân:** Các kernel RF và launcher ghi cứng 6/7 radio dù MAC network có n_uav biến đổi.

**Bản vá/quyết định tại Domain:** GCS RF index shape-1, prediction kernel dùng radio_n, buffers dynamic/n_radio ở V80, 4/8 test.

**Tại sao chưa sửa hết / giới hạn ở Domain:** GCS RF standalone cho 4/8 UAV đã cải thiện, nhưng full mission observation, reward, actor action shape, launcher và replay ABI vẫn 6 UAV/7 radio. Chuyển đồng loạt thành topology biến đổi cần thay hợp đồng training và GPU memory sizing; chưa có regression multi-swarm.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain3/D3_04_21_14_GREEN.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`.

**Track 1 cập nhật cách giải quyết:** Giữ n_uav=6 và n_radio=7 theo 95D/90D Actor contract.

**Track 1 nguyên nhân còn tồn tại/chưa áp dụng:** Mở biến shape thay Actor/Critic/checkpoint/Warps layout; không sửa được đúng bằng một thay đổi số nguyên.

**Track 1 đường dẫn code:** `scripts/gpu/one_hop_world_v365.py`

**Track 1 log:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.

### D3-15 — Missing `if HAS_WARP:` Guards in `ack_rf_v383.py`, `radio_energy_v383.py`, and `ack_carry_energy_v392.py` Crash Non-Warp Imports

**Domain 3 · mức độ MEDIUM · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** ack_rf_v383.py:4, 9, 16; radio_energy_v383.py:9; ack_carry_energy_v392.py:7

**Nguyên nhân:** Import Warp-only symbols/decorators ở top-level làm import fail khi không cài Warp.

**Bản vá/quyết định tại Domain:** Dời imports của 8 modules vào if HAS_WARP, giữ state metadata guard; test subprocess force sys.modules[warp]=None.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain3/D3_15_GUARD_POST_REGRESSION.log`, `audit/domain3/P3_LEGACY_PHY_IMPORT_CHECK.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`.

### D3-16 — `phy_motion_v330.py` `predict_rf_pose_v330` Extrapolates Unclamped 2D Linear Positions Without World-Boundary or Acceleration-Profile Alignment

**Domain 3 · mức độ MEDIUM · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/gpu/kernels/phy_motion_v330.py:25-31

**Nguyên nhân:** RF moving pose nội suy XY không kiểm tra finite và clamp world bounds khi shield được bật.

**Bản vá/quyết định tại Domain:** Kernel `predict_rf_pose_clamped_v396` có isfinite, clamp nếu safety shield, giữ out-of-bounds khi Zhang no-shield.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain3/D3_04_21_14_GREEN.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`.

### D3-17 — `_sum_interf_v67` Reads Main-Frame Channel Instead of Locked Direct-ACK Channel When `rx_lock_direct_ack == 1`

**Domain 3 · mức độ MEDIUM · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:57, 64

**Nguyên nhân:** Interference khi RX lock là ACK tra kênh main frame thay vì kênh ACK latched.

**Bản vá/quyết định tại Domain:** `_sum_interf_v67` chuyển wanted channel sang ACK khi rx_lock_direct_ack; các kênh phát khác xét overlap.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain3/P1_ENERGY_FOCUSED3.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`.

### D3-18 — `energy_full_step_preflight` Reserve (`full_step_reserve_j`) Under-Reserves Mode-2 Concurrent ACK Sidecars and Bare V80 `radio_rx_power_w_v345`

**Domain 3 · mức độ MEDIUM · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:166-175; radio_energy_v383.py:25, 32, 44-45

**Nguyên nhân:** Dự trữ điện năng cả bước không tính ACK sidecar đồng thời hoặc max(RX,TX) ở V80.

**Bản vá/quyết định tại Domain:** Thêm override `radio_power_w` cho conservative reserve; dùng max TX/RX + concurrent ACK slots, loại reserve trùng ở V345.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain3/P1_RESERVE_AFTER.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`.

### D3-19 — `radio_energy_v383.py` & `ack_carry_energy_v392.py` Edge-Case Accounting Bugs (FP32 Tiny-Negative Sticky Overflow, Missing `radio_alive` Guard on Direct-ACK Carry, Cross-Window `tx_p` Drift)

**Domain 3 · mức độ MEDIUM · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** radio_energy_v383.py:54-56; ack_carry_energy_v392.py:24-31; events_v67.py:157, 161-164, 430, 434-437

**Nguyên nhân:** Báo overflow khi joules âm cỡ rounding, carry ACK từ radio chết, đổi TX power giữa slices của cùng window.

**Bản vá/quyết định tại Domain:** Tolerance -1e-6 clamp về 0, guard ACK radio_alive, reject mixed-window tx_power, Kahan funded debit.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain3/P1_ENERGY_FOCUSED3.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`.

### D3-20 — `communication/common.py:is_in_blackout` Lacks Out-of-World Manhattan Bounds Guard Present in `phy_v67.py`

**Domain 3 · mức độ LOW · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/communication/common.py:224-227 vs. phy_v67.py:55, 138

**Nguyên nhân:** `is_in_blackout` NumPy Manhattan clamp ngoài 1km vào ô biên tạo blackout giả.

**Bản vá/quyết định tại Domain:** Fail closed out-of-map [0,W*cell), dùng math.floor.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain3/D3_20_BORDER_PASS.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`.

### D3-21 — `_accumulate_rf_v383` Lacks `radio_alive` Guard on `target` Loop

**Domain 3 · mức độ LOW · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:15-24

**Nguyên nhân:** Frame đã lưu exposure vẫn có thể decode nếu máy phát bị vô hiệu ở cuối frame.

**Bản vá/quyết định tại Domain:** Skip dead TX ở tích phân và _source_frame_sinr_v319 return0 nếu TX hoặc RX đã chết.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain3/D3_04_21_14_REPRO.log`, `audit/domain3/D3_04_21_14_GREEN.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`.

### D4-01 — `_start_v67` Attempt-Table Overflow Spin & Missing Mid-Loop `s.overflow[e]` Abort

**Domain 4 · mức độ HIGH · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:169-206

**Nguyên nhân:** Trong `_start_v67`, khi `dims.route_mode == 2` và `_source_attempt_bucket_v318(...) < 0`, hàm gán `s.overflow[e] = wp.uint8(1)` và `return` sớm **sau khi** đã ghi đè `rx_interf_energy`/`rx_rf_exposure_v383` (174–175), tăng `stats_retransmit_started_v393` (193) và `q_upstream_ttl` (194–196), đồng thời để nguyên `s.state[e, tx] == ST_BACKOFF`, `s.deadline[e, tx] == t_min`. Vì `_step_v67_lane` chỉ kiểm tra `s.overflow[e]` ở đầu kernel (`events_v67.py:137`) mà không kiểm tra trong `while ev <= max_ev:`, lane chọn lại đúng `t_min` và quay vòng tới `ev == max_ev`. Tương tự, overflow từ `_prepare_starts_v93`, `_v315_ctrl_enqueue`, `_v315_seen_trigger`, `_v324_enqueue_source_phy_ack` cũng không dừng vòng lặp.

**Bản vá/quyết định tại Domain:** Preflight attempt-cap before changing frame/TTL; stop event loop on overflow

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain4/P0_P1_RED_VALID.log`, `audit/domain4/P0_P1_GREEN_A2.log`, `audit/domain4/D4_OVERFLOW_DIRECT_FIRST.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`.

### D4-02 — Simultaneous-Event Radio-Index Tie-Breaking Bias & Single-Loop Phase Interleaving in `_step_v67_lane`

**Domain 4 · mức độ HIGH · kết luận lịch sử `PARTIAL_CPU_PASS`.** **Track 1 sau đó: `CPU_BASELINE_PASS_GPU_GATE_DEFERRED`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:233-308, 310-415

**Nguyên nhân:** `_step_v67_lane` chạy 6 pha phụ thuộc nhân quả trong cùng một vòng lặp `for r in range(dims.n_radio):` (`233-308`), và chạy `_arm_idle_v67` (`415`) bên trong vòng lặp phát (`310-415`). Radio chỉ số nhỏ (`r0 < r1`) bị cảm biến kênh trước khi `r1` kết thúc TX, phát direct ACK trước khi `r1` kết thúc TX hoặc tham gia `ready_mask`, và vào `ST_DIFS` trước khi `r1` gọi `_start_v67`.

**Bản vá/quyết định tại Domain:** Barrier-based ordered TX-finish/listen/timer/start/arm event schedule; CPU timeline tests pass, no exhaustive randomized radio-ID permutation/CUDA

**Tại sao chưa sửa hết / giới hạn ở Domain:** Các event barrier đã xác nhận một số timeline CPU, nhưng chưa stress mọi phép hoán vị radio ID và trường hợp nhiều TX/ACK/CCA trùng microsecond trên CUDA; không thể kết luận radio-index invariance/SimPy source parity cho mọi lịch.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain4/P0_EVENT_PHASES_SECOND.log`, `audit/domain4/D4_REAL_NEIGHBOR82_18_STEP.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`.

**Track 1 cập nhật cách giải quyết:** Giữ 6-barrier MAC D4 đã kiểm CPU; tạo gate độc lập chạy cùng scenario/seed trên CPU vs một CUDA GPU, so sánh event_count, retries, ACK, source poll timing, airtime, battery.

**Track 1 nguyên nhân còn tồn tại/chưa áp dụng:** Không có CUDA driver nên gate trả exit=3 DEFERRED_NO_CUDA; chưa chứng minh radio-ID permutation invariance, mọi event tại cùng microsecond và không có race. Gate đã viết là smoke/parity cơ bản, chưa exhaustive.

**Track 1 đường dẫn code:** `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py`, `research/zhang_xue/src/zhang_xue/gpu/kernels/event_phases_v395.py`, `audit/track1/kaggle_2xt4_parity_gate_v395.py`

**Track 1 log:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`, `audit/track1/CUDA_GATE_CPU_SMOKE.json`, `audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.json`.

### D4-03 — Mid-Flight `hello_dv_*` Buffer Overwrite & Torn Snapshot Missing `hello_dv_seq`

**Domain 4 · mức độ HIGH · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py:147, 170-174, 311

**Nguyên nhân:** Mỗi radio chỉ có 1 bộ đệm `s.hello_dv_{seq,hop,dist,mask}[e, r, :]` cho khung HELLO đang bay. Dù TX-start đã gọi `_v315_snapshot_hello`, ba điểm enqueue/trigger trong `routing_v312.py` (`147`, `174`, `311`) vẫn gọi `_v315_snapshot_hello` mà không kiểm tra `ST_TX`. Nghiêm trọng hơn, `events_v67.py:275-286` ghi đè `hello_dv_{hop,dist,mask}` khi `hello_due <= t_min` (`neighbor82_v377 == 0`) mà **không cập nhật `hello_dv_seq`**, tạo snapshot bị xé (seq cũ ghép với hop/dist mới).

**Bản vá/quyết định tại Domain:** TX-start DSDV DV snapshot only; guard in-flight HELLO immutability

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain4/P3_D4_TARGETED_A2.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`.

### D4-04 — `route_mode == 2` Retry-Budget Reset on Transient Route Loss & Unbounded Duplicate Retransmission

**Domain 4 · mức độ HIGH · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:100-115

**Nguyên nhân:** Trong UavNetSim (`drone.py:336`, `csma_ca.py:171`), `number_retransmission_attempt[drone_id]` gắn bền vững theo `(gói, nút)` và không bao giờ reset. Trong Warp `event_queue_v383.py:113`, mất tuyến tạm thời xóa `s.retries[e, r] = 0`; khi tuyến hồi phục, cả `_select_routable_slot_v67` lẫn nhánh timeout (`events_v67.py:358, 389`) chỉ kiểm tra `s.retries` mà không kiểm tra `source_attempt_count >= dims.max_retx`, cấp thêm hạn mức retry mới và cho phép bản sao relay trùng lặp phát vượt quá `max_retx`.

**Bản vá/quyết định tại Domain:** Packet-scoped attempt budgets survive temporary route loss; bounded retry and no fictitious retransmission

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain4/P1_RETRY_AFTER3.log`, `audit/domain4/D4_OVERFLOW_DIRECT_FIRST.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`.

### D4-05 — `_qpush_v67` Eviction Unconditionally Clears `pending_valid` for Already-Transmitted DATA & Skips Legacy `pdr_expiry`

**Domain 4 · mức độ HIGH · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:130-160

**Nguyên nhân:** Khi `_qpush_v67` đẩy một gói DATA nguồn ra khỏi hàng đợi đầy để nhường chỗ cho `PKT_E2E_ACK`, đoạn `140–150` đã kiểm tra `q_upstream_ttl == 0` cho `pdr_expiry_v308` nhưng đoạn `151–159` lại xóa `s.pending_valid` vô điều kiện (làm hỏng việc nhận E2E ACK nếu bản sao đã truyền tới relay đi tiếp được đến GCS). Đồng thời nhánh `pdr_cohort_v308_enabled[e] == 0` không cập nhật vòng `pdr_expiry` legacy.

**Bản vá/quyết định tại Domain:** Only evicting never-TX source DATA clears E2E pending; already-attempted packet retains custody

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain4/P0_P1_RED_VALID.log`, `audit/domain4/P0_P1_GREEN_A2.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`.

### D4-06 — DSDV Relay `visited`-Bitmask Loop Rejection & `max_hops` Cap Diverge from UavNetSim DSDV in `route_mode == 2`

**Domain 4 · mức độ MEDIUM · kết luận lịch sử `PARTIAL_CPU_PASS`.** **Track 1 sau đó: `DEFERRED_DSDV_LEGACY`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:221-223, 270-273

**Nguyên nhân:** UavNetSim DSDV (`drone.py:439`, `dsdv_routing_table.py:39-51`) không dùng bitmask `visited` và không có trần `max_hops`, chỉ kết thúc vòng lặp bằng `current_ttl >= n_drones + 1` (đã có tại `event_finish_v383.py:210`). Warp kiểm tra thêm `hops <= dims.max_hops` và bit `visited` ngay cả trong `route_mode == 2`, làm tắt hop ACK và ép nút phát đốt MAC retry.

**Bản vá/quyết định tại Domain:** DSDV DATA relay no local visited/max_hops early blocking; E2E ACK retains loop guard. Upstream packet-trace parity not fully proved. DSDV is not production routing

**Tại sao chưa sửa hết / giới hạn ở Domain:** Đường DSDV legacy đã nới visited/max_hops cho DATA; upstream packet-level parity trong mọi queue/topology chưa được chứng minh. Production là Neighbor82, nên không bật lại DSDV; còn sót chỉ ở đường so sánh/legacy, cần event-trace oracle UavNetSim.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain4/P2_PDR_CHUNK_AFTER2.log`, `audit/domain4/V38_V39_RESEARCH_CPU_FIRST.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`.

**Track 1 cập nhật cách giải quyết:** Không phục hồi DSDV production; Neighbor82 tiếp tục chọn trực tiếp next-hop/GCS theo policy.

**Track 1 nguyên nhân còn tồn tại/chưa áp dụng:** DSDV visited/max_hops chỉ legacy; phải có packet trace oracle nguồn nếu muốn chứng minh tương đương DSDV chứ không được đổi Neighbor82.

**Track 1 đường dẫn code:** `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py`

**Track 1 log:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.

### D4-07 — Post-`ST_IDLE` `_frame_airtime_v67` Call Corrupts `ST_TX_ACK` SINR in `route_mode == 2`

**Domain 4 · mức độ MEDIUM · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:78, 105, 119, 175

**Nguyên nhân:** Dòng 78 đã tính đúng `finished_us = _frame_airtime_v67(s, dims, e, tx)` trước khi dòng 105 đặt `s.state[e, tx] = wp.int8(ST_IDLE)`. Dòng 119 (và 175) gọi lại `_frame_airtime_v67` khi state đã là `ST_IDLE`, khiến nhánh `ST_TX_ACK` bị bỏ qua và trả về 328–2216 µs thay vì 120 µs (`TX_MAC_ACK_US`), thổi phồng SINR gấp 2.7×–18.5×.

**Bản vá/quyết định tại Domain:** Use finished frame duration before state mutation in source SINR

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain4/P2_PDR_CHUNK_AFTER2.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`.

### D4-08 — Direct PHY ACK Interrupts Bypass `source_listen_poll_due` (1 µs) & `wait_idle_channel` (20 µs)

**Domain 4 · mức độ MEDIUM · kết luận lịch sử `PARTIAL_CPU_PASS`.** **Track 1 sau đó: `CPU_BASELINE_PASS_GPU_GATE_DEFERRED`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:306-318

**Nguyên nhân:** Với DATA/HELLO ở `route_mode == 2`, `mac_v67.py:255-262` đặt `source_listen_poll_due[e, rx] = s.now[e] + 1`, để tại `t + 1` đóng băng backoff và vào chu kỳ `wait_idle_channel` 20 µs. Ngược lại, `_v316_start_source_direct_ack` cưỡng ép về `ST_IDLE` ngay tại `t_min` mà không đặt `source_listen_poll_due`, giúp listener bỏ qua hoàn toàn cơ chế thăm dò 20 µs của UavNetSim (`csma_ca.py:188-209`).

**Bản vá/quyết định tại Domain:** Direct hop ACK introduces 1us source-listener poll after main TX contenders; no full same-timestamp adversarial parity matrix

**Tại sao chưa sửa hết / giới hạn ở Domain:** Đã chèn poll direct-ACK 1us sau phân xử main TX; chưa tạo exhaustive adversarial matrix với cùng timestamp, channel busy và nhiều sidecar ACK để xác minh chính xác thứ tự CCA/listener/ACK; test CPU smoke không thay thế full PHY/MAC event parity.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain4/P0_EVENT_PHASES_SECOND.log`, `audit/domain4/D4_REAL_NEIGHBOR82_18_STEP.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`.

**Track 1 cập nhật cách giải quyết:** Giữ direct ACK poll due=now+1us có từ D4; gate so sánh source_listen_poll_due, source_direct_ack_phy_ok với CPU và phân biệt chính xác status khi thiếu GPU.

**Track 1 nguyên nhân còn tồn tại/chưa áp dụng:** Chưa xây dựng exhaustive adversarial matrix nhiều ACK sidecar cùng 1us và channel busy trên T4; không tuyên bố tương đương upstream full timeline.

**Track 1 đường dẫn code:** `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py`, `audit/track1/kaggle_2xt4_parity_gate_v395.py`

**Track 1 log:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`, `audit/track1/CUDA_GATE_CPU_SMOKE.json`, `audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.json`.

### D4-09 — CSMA/CA DIFS-Interrupt Backoff Redraw & Cross-Frame Frozen-Backoff Carryover

**Domain 4 · mức độ MEDIUM · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:78-106

**Nguyên nhân:** (1) UavNetSim (`csma_ca.py:70-71, 148-154`) rút backoff 1 lần trước DIFS và giữ nguyên nếu bị ngắt trong DIFS; Warp trì hoãn rút `_rand_slot_v67` tới cuối DIFS nên mỗi lần ngắt DIFS lại rút mới. (2) Ở lần thử đầu (`retries == 0`), `active_slot == -1` trong suốt `ST_DIFS`/`ST_BACKOFF`, nên khi khung đầu hàng đợi hết hạn hoặc bị `PKT_E2E_ACK`/HELLO chen ngang, `frozen`/`backoff_rem` bị rò rỉ sang khung khác.

**Bản vá/quyết định tại Domain:** Packet-owned DIFS backoff selected before DIFS, frozen through interrupts; owner PID separate storage, no new descriptors

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain4/P1_DIFS_BACKOFF_FIRST.log`, `audit/domain4/P3_D4_TARGETED_A2.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`.

### D4-10 — Hardcoded 6-UAV / 7-Radio Constants Break Parameterized Swarm Sizes (`n_uav != 6`)

**Domain 4 · mức độ MEDIUM · kết luận lịch sử `PARTIAL_CPU_PASS`.** **Track 1 sau đó: `DEFERRED_FIXED_SWARM`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v89_hello_peer.py:25, 67, 70 (and mission_v79.py:340, 342, 387)

**Nguyên nhân:** `mission_v89_hello_peer.py` viết cứng `if tx < 6:`, `for peer in range(6):`; `mission_v79.py` launch cứng `(self.envs, 7)` và `(self.envs, 6)`; `dest_v341.py` viết cứng `range(6)` và `code == 7`; `neighbor_hello_v377.py` từ chối `sender_id > 6` dù định dạng wire `!BBH` chứa được `0..255`.

**Bản vá/quyết định tại Domain:** Stand-alone 8-UAV HELLO codec/V89 telemetry working; full mission actor and some reward kernels still hardcode six UAVs

**Tại sao chưa sửa hết / giới hạn ở Domain:** HELLO codec và nhận diện 8 UAV chỉ pass dạng standalone; actor/motion/reward/obs/full world vẫn hardcode 6 UAV, 7 radio. Để generalize phải đổi tensor shapes và action schema, có nguy cơ phá checkpoint; chưa triển khai variant 8-UAV end-to-end.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain4/P3_D4_TARGETED_A2.log`, `audit/domain4/P3_TOPOLOGY_ABI_AFTER3.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`.

**Track 1 cập nhật cách giải quyết:** Giữ full mission 6-UAV/7-radio ABI, có các helper standalone 8-UAV nhưng không bật full launcher.

**Track 1 nguyên nhân còn tồn tại/chưa áp dụng:** Nâng 8-UAV cần thiết kế actor masks, memory, critic và checkpoint phiên bản mới.

**Track 1 đường dẫn code:** `scripts/gpu/one_hop_world_v365.py`

**Track 1 log:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.

### D4-11 — Neighbor82 / V89 Peer Telemetry TTL Phase Mismatch (TX-Start / Create-Time vs RX-End)

**Domain 4 · mức độ MEDIUM · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:179

**Nguyên nhân:** Bảng định tuyến tính `route_expiry = t_rx_end + ROUTE_TTL_US`, trong khi `hello_rx_at_us` lưu `t_tx_start` (Warp) hoặc `pkt.create_us` (CPU). Trong cửa sổ `[t_tx_start + ROUTE_TTL_US, t_rx_end + ROUTE_TTL_US)` (328 µs ở Neighbor82; nhiều ms ở CPU), tuyến vẫn sống nhưng `observe_hello_peers_v89` và `mask_recipient8_v341` báo peer đã mất.

**Bản vá/quyết định tại Domain:** Neighbor RX cache timestamp is successful decode time, TTL equals route TTL, stale pose cannot be reanimated by two-hop route

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain4/P3_TOPOLOGY_ABI_AFTER3.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`.

### D4-12 — `compute_dirty_dest_v67` Ignores `_inflight_covers_v305`, Inflating `pdr_gcs_requested` vs `pdr_gcs_offered` When `W > 1`

**Domain 4 · mức độ MEDIUM · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:86-112, 148-150, 213-214, 263, 334, 368-369

**Nguyên nhân:** `_compute_dirty_dest_v67_lane` đánh dấu `dirty_dest = 1` ngay khi `ledger_gen > ack_origin_gen` mà không kiểm tra `_inflight_covers_v305`. Khi `W > 1` và mọi ô bẩn đã nằm trong gói pending đang bay, resolver tăng `pdr_gcs_requested` rồi `_inject_v67_lane` lọc hết (`cnt == 0`) và không tạo gói.

**Bản vá/quyết định tại Domain:** W>1 dirty marking ignores in-flight-covered generations; avoids false PDR GCS requests

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain4/P3_D4_TARGETED_A2.log`, `audit/domain4/P2_PDR_CHUNK_AFTER2.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`.

### D4-13 — CPU Reference `delivery.py:168` Overcounts `stats["e2e_ack_rx"]` Before Validating `e2e_pending`

**Domain 4 · mức độ MEDIUM · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/communication/delivery.py:166-172

**Nguyên nhân:** Dòng 168 tăng `self.stats["e2e_ack_rx"] += 1` trước khi kiểm tra `pending` tồn tại, đúng `app_src` và chưa hết hạn, làm lệch với bản Warp V326 (`mac_delivery_v383.py:225-238`).

**Bản vá/quyết định tại Domain:** CPU reference counts only valid, unexpired E2E ACK with matching pending destination

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain4/D4_CPU_REFERENCE_DIRECT_FIRST.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`.

### D4-14 — CPU Reference `scheduler.py`, `lifecycle.py`, `ledger.py` Queue-Cap, Retry-Reset, TTL-Drop, Lock-Leak & Coalescing Bugs

**Domain 4 · mức độ MEDIUM · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/communication/scheduler.py:232-233, 254-257

**Nguyên nhân:** (1) `scheduler.py:232` tính gói hết TTL trong `ST_WAIT_ACK` vào `drop_retx` thay vì `drop_ttl`; (2) `scheduler.py:254-257` đẩy ngược gói vào đầu hàng đợi vượt `queue_cap` và reset `r.retx_cnt = 0`; (3) `lifecycle.py:224-236` không giải phóng `other.rx_locked_tx == radio_id` khi radio chết; (4) `ledger.py:138-162` bỏ sót `r.active_pkt` khi gom trùng lặp.

**Bản vá/quyết định tại Domain:** CPU reference TTL/retry classification, bounded requeue, durable retry, dead TX receiver-lock cleanup, active queue coalescing

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain4/D4_CPU_REFERENCE_DIRECT_FIRST.log`, `audit/domain4/P3_CPU_REFERENCE_AFTER2.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`.

### D4-15 — `_sum_interf_v67` Reads Main-Frame Channel Instead of Direct-ACK Channel When `rx_lock_direct_ack == 1`

**Domain 4 · mức độ LOW · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:57, 64

**Nguyên nhân:** Dòng 57 và 64 đều đọc kênh của `excl` tại `excl + 2 * dims.n_radio` ngay cả khi `rx_lock_direct_ack[e, rx] == 1` (kênh direct ACK nằm ở `excl + 3 * dims.n_radio`).

**Bản vá/quyết định tại Domain:** Already fixed in D3: exclusion channel when decoded frame is direct ACK, source multichannel tests

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `tests/test_v394_domain3_energy.py`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`.

### D4-16 — `_source_overlap_energy_v384` Subtracts `ack_tx_w_v383` Instead of `ack_sidecar_w_v392` in Diagnostic `rx_interf_energy`

**Domain 4 · mức độ LOW · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:94, 130

**Nguyên nhân:** Dòng 94 cộng `ack_sidecar_w_v392(...) * gain` vào `p_ch*`, nhưng dòng 130 lại trừ `ack_tx_w_v383(dims, tx_p) * gain`, gây sai số tự nhiễu trong mảng chẩn đoán `rx_interf_energy` khi bật V392 ACK power control (SINR thật đọc `rx_rf_exposure_v383` không bị ảnh hưởng).

**Bản vá/quyết định tại Domain:** Already fixed in D3: integral source overlap excludes desired ACK sidecar power, not fixed default ACK power

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `tests/test_v394_domain3_phy.py`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`.

### D4-17 — Legacy PDR Ring (`pdr_v251.py`) Signed-Modulo OOB Hazard & Late-Delivery Wrap Invalidation

**Domain 4 · mức độ LOW · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/kernels/pdr_v251.py:22, 32, 50-79

**Nguyên nhân:** (1) `(born / PDR_BUCKET_US) % PDR_RING_V67` dùng modulo kiểu C có dấu trong Warp, tạo chỉ số âm (OOB) nếu `born = expiry - PKT_TTL_US < 0`; (2) `runtime_v67.py` cho phép cấu hình sai `routing_profile="dsdv"` với `pdr_cohort_v308_optin=False`, làm vòng 11 bucket bị báo `pdr_invalid = 1` khi gói giao muộn vượt 11 s.

**Bản vá/quyết định tại Domain:** Safe Euclidean modulo for born<0 and automatic PDR v308 cohorts for source-compatible mode2 profiles

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain4/P3_D4_TARGETED_A2.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`.

### D4-18 — Redundant `next_pid` Increment on `route_mode == 2` DATA Relays

**Domain 4 · mức độ LOW · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:249, 259

**Nguyên nhân:** Dòng 249 giữ nguyên `s.q_pid[e, tx, slot]` khi relay `PKT_DATA` ở `route_mode == 2` (không tiêu thụ `s.next_pid[e]`), nhưng dòng 259 vẫn tăng `s.next_pid[e]` vô điều kiện.

**Bản vá/quyết định tại Domain:** Relay DATA copies keep source PID and do not increment global next_pid

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain4/D4_18_RELAY_PID_DIRECT_FIRST.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`.

### D4-19 — Mid-Step Overflow (`completed == 0`) Bills Truncated Carry-Airtime & Unused `step_v316_masked_chunk` Lacks Global Event Budget

**Domain 4 · mức độ LOW · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:416-438

**Nguyên nhân:** Khi `completed == 0`, `events_v67.py:422-437` vẫn cộng carry-airtime cắt cụt cho môi trường đã tràn ngân sách; riêng kernel thử nghiệm `step_v316_masked_chunk` (hiện chưa có caller) không nhận `clear_accumulators` và `event_budget_start`.

**Bản vá/quyết định tại Domain:** Fail-closed event budget, no extra carry airtime after failed lane, chunked experimental path has same global budget

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain4/D4_OVERFLOW_DIRECT_FIRST.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`.

### D4-20 — Deprecated Legacy `gpu/mac_functions.py` Queue-Pop, Single-TX CCA, and Hardcoded 7-Radio Bugs

**Domain 4 · mức độ LOW · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/gpu/mac_functions.py:17, 26, 131, 134, 170, 319, 336

**Nguyên nhân:** Module legacy (`compat/warp_mac.py`) kiểm tra CCA theo từng TX đơn lẻ (`sig >= cca`) thay vì tổng công suất nhiễu, `_finish` pop `q_head` thay vì `active_slot`, và viết cứng hằng `7`/`6`/`400`.

**Bản vá/quyết định tại Domain:** Deprecated V54 MAC: sum interference for CCA, remove active queue slot on ACK instead of head, named fixed-topology constants

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain4/D4_20_LEGACY_MAC_DIRECT_FIRST.log`, `audit/domain4/P3_LEGACY_MAC_SECOND.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`.

### D5-01 — Khóa cứng CPU-only và hardcode thiết bị CPU xuyên suốt Runtime, Factory, Trainer, Checkpoint và Metrics

**Domain 5 · mức độ P0 · kết luận lịch sử `PARTIAL_CPU_PASS`.** **Track 1 sau đó: `PARTIAL_CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:61, 82, 90, 96, 105, 110

**Nguyên nhân:** 6 điều kiện trong `GPUWorldV80Params.validate()` ném `ValueError` khi `self.device != 'cpu'`; `make_world_params` chặn `device != 'cpu'`; `make_one_hop_world_v365` thiếu tham số `device`; `hop_mask_v365` và `_obs95` hardcode `learner_device='cpu'`; `one_hop_final_metrics_v392.py` hardcode `'world_device': 'cpu'` và `'cuda_parity_tested': False`; `one_hop_checkpoint_v383.py:48` khóa cứng `world.device != 'cpu'`.

**Bản vá/quyết định tại Domain:** Bỏ một số CPU-only guard và thêm device ở factory; trainer vẫn tạo CPU World; V330 cố ý chỉ CPU; CUDA chưa chạy.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Một số factory/obs/checkpoint đã nhận CUDA device, nhưng trainer V365 vẫn khởi tạo World CPU và V330 moving PHY giữ CPU-only; không có CUDA driver để compile/run Warp CUDA, vì vậy không xác nhận GPU/CPU parity, OOM, async streams hay full execution.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain5/D5_01_CPU_NON_CUDA.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`.

**Track 1 cập nhật cách giải quyết:** Thêm world_device/learner_device/replay_device cpu,cuda:0,cuda:1 cho trainer, schema, CLI, World, replay và checkpoint; enforce đúng CUDA index; hỗ trợ torch prior trên World device, không còn np.asarray done_mask trên CUDA.

**Track 1 nguyên nhân còn tồn tại/chưa áp dụng:** Chưa có GPU driver để chạy thật các mode CUDA mixed-device, lưu/tải checkpoint trên GPU và đo VRAM/race. Các đường thu thập metric vẫn có copy về CPU; không tuyên bố pipeline zero-sync hay đã chạy CUDA.

**Track 1 đường dẫn code:** `scripts/gpu/train_one_hop_power_v365.py`, `scripts/gpu/one_hop_action_units_v383.py`, `scripts/gpu/one_hop_checkpoint_v383.py`, `scripts/gpu/v380_neighbor82_schema.py`, `scripts/gpu/one_hop_cli_v383.py`, `uav_network/algorithms/core/one_hop_replay_v383.py`, `scripts/gpu/one_hop_metrics_v387.py`, `scripts/gpu/one_hop_final_metrics_v392.py`

**Track 1 log:** `audit/track1/RED_ACTUAL_CPU_FAIL.log`, `audit/track1/GREEN_STAGE3_TRAIN_AND_RESUME.log`, `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`, `audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.json`.

### D5-02 — Bão đồng bộ Host-Device (`.numpy()` / `.cpu()` / `bool(...all())`) mỗi bước và trả về tensor CPU bắt buộc

**Domain 5 · mức độ P0 · kết luận lịch sử `PARTIAL_CPU_PASS`.** **Track 1 sau đó: `PARTIAL_CPU_PASS`.**

**Nguồn code:** - scripts/gpu/gcs_information_gain_v387.py:69-70 (np.sum(b['gcs_info_delta_v387'].numpy().astype(np.float64), axis=1) -> returns CPU tensor)

**Nguyên nhân:** Các hàm trong vòng lặp nóng liên tục chép mảng Warp sang NumPy/CPU (`gcs_information_gain_v387`, `funded_idle_baseline_v386`, `decompose_step_energy_v386`, `post_preflight_active_v388`, `capture_completed_episodes` gọi 8 lần `.numpy()` *bên trong* vòng `for e in np.flatnonzero(done):`, cùng hàng loạt `bool(...all())` trong các hàm kiểm tra đầu vào).

**Bản vá/quyết định tại Domain:** Energy ledger, idle baseline và GCS delta giữ tensor trên thiết bị; trainer vẫn sync và snapshot host ở một số bước.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Đã để một số sổ cái năng lượng/obs và GCS credit trên Torch device, nhưng vòng train vẫn đọc .numpy(), chuyển CPU và tách scalar nhiều lần. Chưa profile bằng GPU/đo sync throughput; xóa readback hàng loạt mà không sửa replay/metrics có thể tạo sai trạng thái/log.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain5/D5_02_LEDGER_GREEN.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`.

**Track 1 cập nhật cách giải quyết:** Giảm nhiều lần đọc lặp O(N_done) của metrics episode xuống 1 snapshot/tensor cho mỗi trường, chuyển tích lũy return trên World device khi CUDA, bỏ ép CPU của một số action/replay/energy path; bộ nhớ CPU JSON legacy vẫn tương thích.

**Track 1 nguyên nhân còn tồn tại/chưa áp dụng:** Chưa triệt tiêu host-sync: phép đo instrument 2 vector steps thực tế vẫn có 131 gọi WarpArray.numpy(), 65.5 calls/step (bao gồm khởi tạo/kết quả cuối); còn `_counters`, `metrics_v313`, kiểm tra strict và số liệu per-step. NVIDIA Warp xác nhận .numpy() GPU đồng bộ D2H. Chưa đo CUDA stream stalls, >95-110 con số đầu chỉ là giả thuyết dự đoán, không phải phép đo.

**Track 1 đường dẫn code:** `scripts/gpu/one_hop_episode_metrics_v383.py`, `scripts/gpu/train_one_hop_power_v365.py`, `scripts/gpu/one_hop_action_units_v383.py`, `scripts/gpu/one_hop_energy_ledger_v386.py`, `scripts/gpu/one_hop_energy_stats_v388.py`, `scripts/gpu/hello_data_experiment_v338.py`

**Track 1 log:** `audit/track1/RED_ACTUAL_CPU_FAIL.log`, `audit/track1/NUMPY_READBACKS_NEW.log`, `audit/track1/GREEN_EPISODE_JSON_BACKWARD_COMPAT.log`, `audit/track1/SECONDARY_WIDE_CPU_AFTER_EPISODE_FIX.log`.

### D5-03 — Aliasing zero-copy bộ đệm scratch làm hỏng quan sát đã lưu ở cả 4 hàm Zhang FOV

**Domain 5 · mức độ P0 · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/zhang_building_fov_v285.py:86

**Nguyên nhân:** Cả 4 hàm FOV tái sử dụng một mảng Warp scratch cố định gắn trên `world` (`_zhang_*_scratch*`) và trả về `wp.to_torch(cache).to(device=learner_device, dtype=torch.float32)`. Khi `world.device == learner_device` (CPU→CPU hoặc CUDA→CUDA), `.to(...)` trả về view không sao chép; bước tiếp theo ghi đè tại chỗ làm hỏng `obs` cũ và replay buffer.

**Bản vá/quyết định tại Domain:** Bốn helper Zhang FOV trả tensor copy=True, không alias scratch của Warp; kiểm chứng sentinel/đột biến scratch.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain5/P0_D5_03_GREEN.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`.

### D5-04 — `ledger_rx_age_s` dùng FP16 (`wp.float16` / `np.float16`), vi phạm chuẩn FP32

**Domain 5 · mức độ P1 · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/state_v67.py:256 (ledger_rx_age_s: wp.array4d(dtype=wp.float16))

**Nguyên nhân:** `ledger_rx_age_s` là trường dấu phẩy động duy nhất bị lưu bằng IEEE 754 binary16 thay vì FP32, gây lượng tử hóa bước 0.5 s ở chân trời 512–900 s (1.0 s trên 1024 s).

**Bản vá/quyết định tại Domain:** Age ledger FP32 xuyên suốt layout, state, reset, sensing, MAC delivery; kiểm chứng 700.125s.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain5/D5_P1P2_GREEN2.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`.

### D5-05 — Nhập nhằng `0.0` trong Peer FOV, hiển thị UAV đã chết, ngược dấu Building FOV & lệch trần bán kính FOV

**Domain 5 · mức độ P1 · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/zhang_peer_fov_v333.py:17-36

**Nguyên nhân:** (1) `_peer_fov_v333` mã hóa peer ngoài tầm là `(0.0, 0.0, 0.0)` trùng hệt va chạm `0 m` và không lọc UAV hết pin (`battery <= 0`); (2) `zhang_building_fov_v285.py:54-55` trả về `(bx - x)/map_m` ngược dấu với Zhang Eq. (26) và `v286` `(px - bx)/map_m`; (3) Trần `fov_radius_m` vênh nhau giữa `250.0 m`, `200.0 m` và `4 * uav_alt_m`.

**Bản vá/quyết định tại Domain:** Peer không thấy dead UAV, điểm trùng 0m khác sentinel vô hình; building X/Y sign và giới hạn bán kính; CPU test.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain5/D5_05_FOV_CPU.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`.

### D5-06 — Thiếu `prior_ack` trong quan sát Actor khi học công suất ACK & sai giá trị khởi tạo/reset của fixed-power prior

**Domain 5 · mức độ P1 · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - scripts/gpu/train_joint_radio_v345.py:43-50 (_obs95)

**Nguyên nhân:** (1) `_obs95` / `hop_observation95_v365` chỉ ghép `[prior_hello, prior_data]`, bỏ qua `prior_ack` khi `ack_power_mode == 'learned'` (phá vỡ tính Markov ở V392); (2) `train_one_hop_power_v365.py:181-182, 460-461` luôn khởi tạo/reset `prior_hello` và `prior_data` về `0.1 W` kể cả khi `fixed_hello_w_override != 0.1`.

**Bản vá/quyết định tại Domain:** Learned ACK có prior_ack trong Actor 96D/91D, cập nhật prior sau step/auto-reset và checkpoint, replay shape/Mask; training 6-step.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain5/D5_06_ACK_OBS_CPU.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`.

### D5-07 — Thiếu hệ số suy giảm theo thời gian `exp(-eta * age)` trong `_compute_zhang_reward_v288` và `update_gcs_info_v387`

**Domain 5 · mức độ P1 · kết luận lịch sử `PARTIAL_CPU_PASS`.** **Track 1 sau đó: `CPU_PASS_LATENT_MODE`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:64-75

**Nguyên nhân:** Cả 2 kernel chỉ tính `factor = 1.0 if static_raw_count != 0 else 1.0/256.0` và bỏ hoàn toàn `wp.exp(-eta * age)`, khiến chế độ EWMA (`static_raw_count=False, ds_aoi_eta > 0`) lệch khỏi bản đồ niềm tin suy giảm trong `_reward_v79`.

**Bản vá/quyết định tại Domain:** Xue upload decay một lần theo rx_age và GCS fusion đã có từ D2; default eta=0 đúng baseline Zhang; chưa chứng minh trọn parity reward mọi mode.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Một phần chiết khấu Xue đã tích hợp theo tuổi upload trong D2, baseline Zhang giữ eta=0; còn thiếu ma trận kiểm thử mode UQ8.8 vs raw_count, local vs GCS gain, no-farming theo tuổi và kiểm chứng đối chiếu paper. Không tùy tiện áp dụng exp(-eta*age) thêm lần hai gây double-discount.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain5/FINAL_D1_D2_D3_D4_D5_CPU_REGRESSIONS.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`.

**Track 1 cập nhật cách giải quyết:** Thêm MAX/SUM branch cho cả UQ8.8 trong _fuse_uq88_v364; RED test hai origin trước đây MAX==SUM; GREEN test phân biệt MAX=.80 vs SUM=.96 theo test synthetic.

**Track 1 nguyên nhân còn tồn tại/chưa áp dụng:** V394 schema chủ động từ chối static_raw_count=False cùng zhang_max_fusion_v364=True ở production. Đây là lỗi latent helper được vá để parity logic, không thể coi là bug đang kích hoạt trong cấu hình V394 hiện tại; không tự mở kết hợp schema.

**Track 1 đường dẫn code:** `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_fusion_v395.py`, `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py`

**Track 1 log:** `audit/track1/RED_ACTUAL_CPU_FAIL.log`, `audit/track1/GREEN_EXTENDED_CPU_CASES.log`.

### D5-08 — Rò rỉ trạng thái khi selective reset, chạy full-batch không mask & `gcs_hello_power_w_v373` vô hiệu ở V80

**Domain 5 · mức độ P1 · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:89-92, 150-155, 340

**Nguyên nhân:** (1) `mission_v80.py:340` `wp.copy` toàn bộ `battery` đè lên `battery_pre_motion_v384` của env đã `step_blocked`; (2) `build_rf_positions_v323` và `_observe_*` chạy trên mọi env không lọc `failed`; (3) `_v330_*`, `candidates`, `v_safe`, `q_expiry[0:Q]` và payload `q_word0/1`, `pending_word0/1` không được xóa sạch khi reset; (4) `gcs_hello_power_w_v373` chỉ được áp dụng ở `OneHopWorldV365`, bị bỏ qua khi dùng trực tiếp `WarpParallelMissionV80`.

**Bản vá/quyết định tại Domain:** Reset chọn lọc giữ world sibling, xóa payload queue/pending và scratch theo mask; GCS HELLO power chạy trước warmup ở V80.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain5/D5_08_21_24_CPU.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`.

### D5-09 — `accumulate_energy_stats_v388` tính cả GCS & env bị block vào quãng đường + trùng khóa `energy_other_tx_j`

**Domain 5 · mức độ P2 · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** scripts/gpu/one_hop_energy_stats_v388.py:9, 14, 16-18, 21-22

**Nguyên nhân:** `distance` lấy norm trên cả 7 chỉ số radio (gồm GCS số 6) và mọi env chưa lọc `active & ~step_blocked`; `energy_other_tx_j` trùng hệt `energy_ack_tx_j` dễ gây cộng đúp ở script hậu xử lý.

**Bản vá/quyết định tại Domain:** Distance/active UAV-second chỉ cộng UAV sống và world không blocked; bỏ double-count other-TX trong ledger mới.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain5/D5_09_20_22_CPU.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`.

### D5-10 — Decorator `@wp.kernel` / `@wp.func` không có guard `if HAS_WARP:`

**Domain 5 · mức độ P2 · kết luận lịch sử `DEFERRED`.** **Track 1 sau đó: `CPU_PASS_FIVE_IMPORTS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/kernels/diagnostic_reset_v383.py:4 (clear_violations_v383 outside if HAS_WARP: at L9)

**Nguyên nhân:** Các decorator `@wp.kernel`/`@wp.func` (và `import warp as wp` trực tiếp tại `one_hop_world_v365.py:24`) chạy vô điều kiện khi import, gây lỗi trên môi trường không cài `warp-lang`.

**Bản vá/quyết định tại Domain:** Một số file vẫn dùng @wp.kernel/@wp.func không HAS_WARP guard; phụ thuộc Warp hợp lệ ở môi trường hiện hành, chưa xây dựng fallback import-only.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Một số module vẫn đặt @wp.kernel/@wp.func ngoài HAS_WARP. Môi trường sản xuất có Warp 1.18, các test CPU pass, nhưng import-only khi không cài Warp chưa được tái hiện/kiểm thử trên runner không Warp. Sửa rời rạc dễ làm thiếu symbol và thay đổi module import contract.

**Đường dẫn bằng chứng trực tiếp:** Không có log trực tiếp trong giai đoạn này (SOURCE_REVIEW_ONLY).

**Loại chứng cứ:** `SOURCE_REVIEW_ONLY`. Nguồn chi tiết: `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`.

**Track 1 cập nhật cách giải quyết:** Bọc guard HAS_WARP cho đúng 5 module nêu trong thẩm định: one_hop_world, gcs_information_gain, events.py, injection.py, reset.py. RED simulated no-Warp 5 FAIL, GREEN simulated no-Warp 5 PASS. Fallback khi gọi World không có Warp từ chối bằng RuntimeError dễ hiểu.

**Track 1 nguyên nhân còn tồn tại/chưa áp dụng:** Không khẳng định toàn repo hỗ trợ import/runtime không Warp; còn nhiều module khác hard-depend Warp. CUDA execution kernels bên trong vẫn chưa kiểm GPU.

**Track 1 đường dẫn code:** `scripts/gpu/one_hop_world_v365.py`, `scripts/gpu/gcs_information_gain_v387.py`, `research/zhang_xue/src/zhang_xue/gpu/kernels/events.py`, `research/zhang_xue/src/zhang_xue/gpu/kernels/injection.py`, `research/zhang_xue/src/zhang_xue/gpu/kernels/reset.py`

**Track 1 log:** `audit/track1/D5_10_NO_WARP_IMPORT_NEGATIVE.log`, `audit/track1/D5_10_NO_WARP_IMPORT_AFTER_GUARDS.log`, `audit/track1/D5_10_GUARDS_CPU_REGRESSION.log`, `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.

### D5-11 — Trôi lệch Schema/Manifest V378–V394 và đọc `os.environ` mỗi bước trong `mission_v80.py`

**Domain 5 · mức độ P2 · kết luận lịch sử `PARTIAL_CPU_PASS`.** **Track 1 sau đó: `CPU_PASS_PRODUCTION`.**

**Nguồn code:** - scripts/gpu/v380_neighbor82_schema.py:43-45

**Nguyên nhân:** (1) `v380_neighbor82_schema.py:45` báo nhầm khóa tùy chọn hợp lệ vào `extra` và thiếu các khóa V392–V394; (2) `effective_runtime_manifest_v378.py` thiếu cờ công suất/lắng nghe/ưu tiên và 4 cờ `os.environ` chuyển động; (3) `mission_v80.py:260-284` đọc 4 biến `os.environ` ở mỗi bước `step()`.

**Bản vá/quyết định tại Domain:** Manifest ghi cờ radio, ACK và env ablation; schema tùy chọn được đồng bộ một phần; chưa cache os.environ trong step để tránh đổi nghiệm runtime.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Đã bổ sung trường schema/manifest, nhưng các biến UAV_V215/UAV_V218 vẫn được os.environ đọc mỗi step. Chưa khóa quyết định nên cho ablation thay đổi giữa run hay snapshot ở đầu run/checkpoint; fix triệt để đòi một contract config+resume mới và hồi quy tương đương.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain5/D5_11_SCHEMA_MANIFEST_CPU.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`.

**Track 1 cập nhật cách giải quyết:** World Neighbor82 ghi snapshot 4 cờ môi trường trước reset và chỉ dùng snapshot trong step, checkpoint contract và manifest. MATD3 learner cache UAV_FAST_TRAINING tại __init__. Giữ động học env cũ cho những scenario legacy không phải Neighbor82 để không phá contract của tests V248/V283/V348.

**Track 1 nguyên nhân còn tồn tại/chưa áp dụng:** Chưa đo throughput GPU; snapshot immutability và backward compatibility đã qua test CPU. Cờ env của legacy có chủ đích vẫn đọc lại vì hợp đồng lịch sử.

**Track 1 đường dẫn code:** `research/zhang_xue/src/zhang_xue/gpu/mission_v80_runtime_env_v395.py`, `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py`, `scripts/gpu/data_power_world_v343.py`, `scripts/gpu/effective_runtime_manifest_v378.py`, `uav_network/algorithms/matd3/learner.py`

**Track 1 log:** `audit/track1/GREEN_EXTENDED_CPU_CASES.log`, `audit/track1/LEGACY_FLAG_COMPAT_CPU.log`, `audit/track1/GREEN_DSDV_LEGACY_AND_V377_CONTRACT.log`.

### D5-12 — Tính toán công suất đẩy FP32 thừa (dead code) trong `_move_nominal_force_accel_v393`

**Domain 5 · mức độ P2 · kết luận lịch sử `NOT_REPRODUCED`.** **Track 1 sau đó: `NOT_REPRODUCED_CLOSED`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:88-92

**Nguyên nhân:** Dòng 88–92 tính `v`, `x`, `p_blade`, `p_ind`, `p_par` (gồm 3 phép `wp.sqrt`) rồi bỏ hoàn toàn, dùng `_zeng_accel_power_w_v393(...)` ở dòng 94.

**Bản vá/quyết định tại Domain:** Đoạn code công suất đẩy thừa được nêu trong kế hoạch không còn tồn tại trong HEAD D4; đã dùng _zeng_accel_power_w_v393, không cần patch tương ứng.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Khi đọc D4 HEAD không còn phép FP32 propulsion dư thừa như kết luận audit; đang sử dụng _zeng_accel_power_w_v393. Không có ca lỗi tái hiện nên không vá để tránh tạo diff vô ích; kết luận giới hạn ở phiên bản D4/D5, có chứng cứ kiểm tra source chứ không test RED.

**Đường dẫn bằng chứng trực tiếp:** Không có log trực tiếp trong giai đoạn này (SOURCE_REVIEW_ONLY).

**Loại chứng cứ:** `SOURCE_REVIEW_ONLY`. Nguồn chi tiết: `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`.

**Track 1 cập nhật cách giải quyết:** Đối chiếu D4 HEAD và current: zhang_no_shield trực tiếp dùng _zeng_accel_power_w_v393, không còn đoạn FP32 propulsion trùng lặp nêu trong audit gốc.

**Track 1 nguyên nhân còn tồn tại/chưa áp dụng:** Không có RED testcase/bug tái hiện để vá; thay source khi không có lỗi sẽ gây diff vô nghĩa. Giữ kết luận không tái hiện theo revision.

**Track 1 đường dẫn code:** `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py`

**Track 1 log:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.

### D5-13 — Hardcode biên bản đồ `1000.0` trong `_zhang_penalty_v284` & hằng số cứng `6` UAV / `7` Radio / `20×20` lưới

**Domain 5 · mức độ P2 · kết luận lịch sử `DEFERRED`.** **Track 1 sau đó: `DEFERRED_FIXED_GEOMETRY_ABI`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:125 (x < 0.0 or x > 1000.0 or y < 0.0 or y > 1000.0)

**Nguyên nhân:** Biên sân bay `1000.0`, số UAV `6`, số radio `7`, số ô `400` và offset lát quan sát bị ghi cứng thay vì lấy từ `SimDimsV67` / `GPUWorldV79Params`.

**Bản vá/quyết định tại Domain:** World hiện cố định 6 UAV, 7 radio, 20×20 và map 1000m; generalized layout/ABI đổi lớn cần benchmark và CUDA độc lập.

**Tại sao chưa sửa hết / giới hạn ở Domain:** V394 định nghĩa map 1000m, DS 20x20, 6 UAV/7 radio theo kịch bản thí nghiệm. Viết lại boundary logic/ABI cho kích thước biến đổi không phải sửa nội bộ đơn lẻ; cần thiết kế schema version mới, tái huấn luyện model và benchmark CPU/CUDA, chưa thực hiện.

**Đường dẫn bằng chứng trực tiếp:** Không có log trực tiếp trong giai đoạn này (SOURCE_REVIEW_ONLY).

**Loại chứng cứ:** `SOURCE_REVIEW_ONLY`. Nguồn chi tiết: `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`.

**Track 1 cập nhật cách giải quyết:** Giữ map 1000×1000m, DS 20×20, 6 UAV cố định V394.

**Track 1 nguyên nhân còn tồn tại/chưa áp dụng:** Grid/world size dynamic là thay phiên bản nghiên cứu, không thuộc nhiệm vụ bật CUDA hoặc sửa lỗi nguồn Track1.

**Track 1 đường dẫn code:** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py`

**Track 1 log:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.

### D5-14 — Thứ tự `__init__` chạy warmup 600 ms trước khi cờ `dims` & buffer lớp con tồn tại

**Domain 5 · mức độ P0 · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:242 (self.reset() at end of WarpParallelMissionV79.__init__)

**Nguyên nhân:** `WarpParallelMissionV79.__init__` gọi `self.reset()` ở dòng 242 — thực thi 600 ms warmup MAC/DSDV qua `step_v67_masked` — *trước* khi các lớp con (`WarpParallelMissionV80`, `WarpParallelMissionV288`, `RadioListenWorldV345`, `OneHopWorldV365`) kịp bật các cờ `self.network.dims` (`hello_power_control`, `data_power_control`, `ack_tx_power_w`, `radio_listen_energy`, `ack_power_control_v392`) hoặc cấp phát các buffer riêng.

**Bản vá/quyết định tại Domain:** Hook super pre-reset đảm bảo mọi cờ radio, GCS info cache và mask đã khởi tạo trước warmup Episode 0.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain5/P0_D5_14_GREEN.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`.

### D5-15 — Race condition ghi đè pin giữa các UAV cùng môi trường khi overflow trong `debit_actual_radio_v383`

**Domain 5 · mức độ P0 · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:318-327

**Nguyên nhân:** `debit_actual_radio_v383` chạy song song trên lưới `(envs, n_uav)` vừa kiểm tra lỗi (`ack_us < 0`, `busy_us > dt_s*1e6+1`, `joules < 0`) vừa trừ trực tiếp `battery[e, u]` mà không có barrier. Khi luồng `(e, u)` gặp lỗi và bật `net.overflow[e] = 1`, các luồng anh em `(e, u')` vẫn ghi đè `battery[e, u']`, `comp[e, u']`, `actual[e, u']`, `radio_alive[e, u']` gây hỏng trạng thái và lệch giữa CPU/CUDA.

**Bản vá/quyết định tại Domain:** Validate tất cả UAV theo environment trước khi commit pin; barrier Warp giữa hai kernel, giữ compatibility ABI serial safe.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain5/P0_D5_15_GREEN.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`.

### D5-16 — `reset_world_v67` hardcode công suất `0.1 W`, làm sai lệch warmup & cấu hình fixed-power khác `0.1 W`

**Domain 5 · mức độ P1 · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:169, 196-198, 205

**Nguyên nhân:** `reset_world_v67` gán cứng `0.1` cho `direct_ack_power_v392`, `hello_power_setting`, `data_power_setting`, `ack_power_setting_v392`, `frame_tx_power`, bỏ qua `dims.tx_power_w`, `dims.ack_tx_power_w` và `gcs_hello_power_w_v373`.

**Bản vá/quyết định tại Domain:** Reset sử dụng dims.tx_power_w, ack_tx_power_w, gcs_hello_tx_power_w, không hardcode 0.1W.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain5/D5_P1P2_GREEN2.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`.

### D5-17 — `full_step_reserve_j` không đủ chặn trên khi ACK sidecar chồng lấn trong Mode-2

**Domain 5 · mức độ P1 · kết luận lịch sử `PARTIAL_CPU_PASS`.** **Track 1 sau đó: `CPU_PASS_BOUND_GPU_DEFERRED`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:166-175

**Nguyên nhân:** `full_step_reserve_j` giả định airtime TX bị chặn bởi `dt_s` và bù trừ với RX/IDLE, nhưng ở Mode-2 (`dsdv`/`neighbor82`), `radio_energy_v383.py:3-4, 32-53` tính cộng dồn `total_us = main_tx_us + ack_us` đồng thời vẫn tính `listen_s = dt_s - busy_us * 1e-6`. UAV vừa qua preflight vẫn có thể bị âm/cắt pin khi ACK chồng lấn.

**Bản vá/quyết định tại Domain:** V80 dự trù ACK sidecar SOURCE_PHY_ACK_CAP và radio bound; chưa có chứng minh upper-bound mọi lịch ACK/chunk và CUDA.

**Tại sao chưa sửa hết / giới hạn ở Domain:** V80 đã có reserve dựa trên SOURCE_PHY_ACK_CAP/radio-bound và CPU smoke không overflow, nhưng chưa có chứng minh upper bound cho mọi lịch ACK chồng lấn, công suất PA cực đại, full-step overlap và CUDA concurrency. Thiếu oracle adversarial nên chỉ PARTIAL, không nói energy-safe tuyệt đối.

**Đường dẫn bằng chứng trực tiếp:** Không có log trực tiếp trong giai đoạn này (SOURCE_REVIEW_ONLY).

**Loại chứng cứ:** `SOURCE_REVIEW_ONLY`. Nguồn chi tiết: `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`.

**Track 1 cập nhật cách giải quyết:** Sửa thứ tự ACK flag trước super preflight; dự phòng SOURCE_PHY_ACK_CAP thay vì n_radio-1 và chặn `ack_us > cap*dt` trong hai kernel debit/validate. Test đối kháng 9x1s ACK yêu cầu overflow trước khi trừ pin của bất kỳ UAV nào.

**Track 1 nguyên nhân còn tồn tại/chưa áp dụng:** Thiếu stress CUDA worst-case nhiều sidecar ACK, và proof analytic complete của mọi timeline; cap là cận thiết kế, không phải bằng chứng packet-trace UavNetSim. Bỏ giới hạn này sẽ gây nguy cơ âm pin.

**Track 1 đường dẫn code:** `scripts/gpu/one_hop_world_v365.py`, `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py`, `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py`

**Track 1 log:** `audit/track1/RED_ACTUAL_CPU_FAIL.log`, `audit/track1/GREEN_EXTENDED_CPU_CASES.log`, `audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.json`.

### D5-18 — `violation_counts` bị xóa trắng cho env đã `blocked`/`done` trong `_zhang_penalty_v284`

**Domain 5 · mức độ P2 · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:113-115

**Nguyên nhân:** Vòng `for k in range(3): violation_counts[e, k] = 0` chạy *trước* `if blocked[e] != wp.uint8(0): return`.

**Bản vá/quyết định tại Domain:** World blocked không xóa violations cuối episode; chỉ selective reset xóa evidence, test cũ cập nhật minh bạch.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain5/D5_18_SEMANTICS_CHANGED.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`.

### D5-19 — Thiếu bù Kahan trong `actual` radio debit và retirement writeoff khi cạn pin

**Domain 5 · mức độ P2 · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:57-68

**Nguyên nhân:** `debit_actual_radio_v383` và `commit_retirement_v383` tính phần năng lượng thực trừ chỉ từ `battery[e, u]` mà bỏ qua `comp[e, u]` trước khi xóa `comp` về `0.0`.

**Bản vá/quyết định tại Domain:** Bù Kahan trong writeoff và giới hạn actual fund, CPU epsilon/retirement regression.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain5/D5_19_27_KAHAN_SLOPE_CPU.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`.

### D5-20 — Hàm legacy `_frame_radio_energy_j_per_world` thiếu năng lượng ACK và hardcode `pa_dc_w = 1.0`

**Domain 5 · mức độ P2 · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** scripts/gpu/train_joint_radio_v345.py:58-69

**Nguyên nhân:** Tính tay `us*1e-6 + hello_extra + data_extra + radio_rx_idle` bỏ qua `step_radio_energy_j`, `world.pa_dc_w`, và phần ACK.

**Bản vá/quyết định tại Domain:** Thống kê radio ưu tiên step_radio_energy_j đã funded thay vì tái dựng PA/ACK sai.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain5/D5_09_20_22_CPU.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`.

### D5-21 — `safety_reason` bị ghi đè bằng `=` thay vì `|=`

**Domain 5 · mức độ P2 · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:158 (safety_reason[e] = wp.uint8(flags))

**Nguyên nhân:** Gán trực tiếp `=` xóa mất các bit cờ cảnh báo trước đó (khác với `_extra_swept_penalty_v306` dùng `|`).

**Bản vá/quyết định tại Domain:** Các cờ safety_reason từ swept/overflow dùng phép OR, không mất cờ đã có.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain5/D5_08_21_24_CPU.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`.

### D5-22 — Sổ cái năng lượng tin `ack_power_w` từ caller và dung thứ airtime ACK âm (`>= -2 us`)

**Domain 5 · mức độ P2 · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** scripts/gpu/one_hop_energy_ledger_v386.py:19-20, 28-34 (compare radio_energy_v383.py:29)

**Nguyên nhân:** `decompose_step_energy_v386` cho phép `other_us >= -2` (trái với `radio_energy_v383.py:29` bắt lỗi mọi `ack_us < 0`) và dùng `ack_power_w` caller truyền vào thay vì `world.network.dims.ack_tx_power_w`.

**Bản vá/quyết định tại Domain:** Bác mọi airtime ACK âm, kiểm tra công suất ACK caller khớp dims (trừ learned mode).

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain5/D5_09_20_22_CPU.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`.

### D5-23 — `metrics_v313.py` bỏ qua `control_lost > 0` với `neighbor82`

**Domain 5 · mức độ P2 · kết luận lịch sử `REJECTED_CONFLICT`.** **Track 1 sau đó: `REJECTED_CONFLICT_CLOSED`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:76

**Nguyên nhân:** Dòng 76 chỉ kiểm tra `net.routing_profile == 'dsdv'`, bỏ sót `neighbor82` dù dùng chung FIFO điều khiển hữu hạn.

**Bản vá/quyết định tại Domain:** Giữ Neighbor82 không có DSDV source-parity exception; loss vẫn được ghi metrics. Nếu đổi theo plan sẽ phá contract D4.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Bác đề xuất thay đổi hành vi: Neighbor82 chủ động khác DSDV, mất HELLO/FIFO control phải được đếm bằng metric chứ không gắn nhãn DSDV packet-trace source parity exception. Bản sửa thử ban đầu xung đột D4 Neighbor82 tests; đã hoàn nguyên và có log xung đột/test.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain5/D5_23_CONFLICT_ADJUDICATED.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`.

**Track 1 cập nhật cách giải quyết:** Giữ nguyên metric control HELLO FIFO for Neighbor82, không ép exception theo DSDV.

**Track 1 nguyên nhân còn tồn tại/chưa áp dụng:** Bản đề xuất trái production contract: Neighbor82 mất control được đếm metric; DSDV parity only legacy. D4 có test conflict/bác patch đã lưu.

**Track 1 đường dẫn code:** `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py`

**Track 1 log:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.

### D5-24 — `min_ack_setting` (`0.1`) và `max_*_setting` (`0.0`) trả giá trị giả khi `power_active_samples == 0`

**Domain 5 · mức độ P2 · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - scripts/gpu/train_one_hop_power_v365.py:208-211

**Nguyên nhân:** Khởi tạo biến min/max bằng `0.1`/`0.0` khiến báo cáo cuối xuất giá trị giả thay vì `None` khi không có mẫu hoạt động nào.

**Bản vá/quyết định tại Domain:** Không có sample hoạt động thì min/max power None, không phát số giả.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain5/D5_08_21_24_CPU.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`.

### D5-25 — Mâu thuẫn kiểm tra `routing_profile` giữa `mission_v80.py` và `runtime_v67.py`

**Domain 5 · mức độ P2 · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** - research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:61 (self.routing_profile not in ('dsdv', 'neighbor82'))

**Nguyên nhân:** `mission_v80.py:61` cho phép `(neighbor82_v377=True, routing_profile='dsdv')` trong khi `runtime_v67.py:117-118` bác bỏ ngay sau đó.

**Bản vá/quyết định tại Domain:** Mọi Neighbor82 production cần routing_profile=neighbor82; legacy DSDV không được đưa trở lại.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain5/D5_P1P2_GREEN2.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`.

### D5-26 — `actor_continuous_learned_dim` hardcode `0/2/3` thay vì đọc từ `model`

**Domain 5 · mức độ P2 · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** scripts/gpu/one_hop_final_metrics_v392.py:96-99

**Nguyên nhân:** Trả về hằng cứng `2`/`3` cho các mode cố định thay vì đọc thuộc tính thực tế của `model`.

**Bản vá/quyết định tại Domain:** actor_continuous_learned_dim đọc model.actor_policy_cont_dim thay vì hardcode 0/2/3.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain5/D5_09_20_22_CPU.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`.

### D5-27 — Hardcode `pa_slope = 5.0` (`5.e-6`) trong `radio_energy_v383.py`

**Domain 5 · mức độ P2 · kết luận lịch sử `CPU_PASS`.**

**Nguồn code:** research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:40

**Nguyên nhân:** Hệ số dốc PA bị ghi cứng `5.e-6` thay vì truyền qua `SimDimsV67.pa_slope`.

**Bản vá/quyết định tại Domain:** PA slope trong debit dùng dims.pa_slope; test độ dốc 4.0 và preflight kiểm tra.

**Tại sao chưa sửa hết / giới hạn ở Domain:** Trạng thái CPU_PASS lịch sử: không ghi tồn đọng riêng ở vòng domain; không suy ra GPU parity đã pass.

**Đường dẫn bằng chứng trực tiếp:** `audit/domain5/D5_19_27_KAHAN_SLOPE_CPU.log`

**Loại chứng cứ:** `DIRECT_OR_REGRESSION_LOG`. Nguồn chi tiết: `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`.

## 4. Track 1: đúng đủ 21/21 record tái thẩm định độc lập

Bảng này cố ý lặp lại ID D1–D5 ở góc nhìn **Track 1 sau cùng**. Không gộp lịch sử làm mất lần sửa/đánh giá.

### Track 1 D5-01 — Tier 1 · `PARTIAL_CPU_PASS`

**Tên lỗi gốc:** Khóa cứng CPU-only và hardcode thiết bị CPU xuyên suốt Runtime, Factory, Trainer, Checkpoint và Metrics

**Nguyên nhân kiểm toán:** 6 điều kiện trong `GPUWorldV80Params.validate()` ném `ValueError` khi `self.device != 'cpu'`; `make_world_params` chặn `device != 'cpu'`; `make_one_hop_world_v365` thiếu tham số `device`; `hop_mask_v365` và `_obs95` hardcode `learner_device='cpu'`; `one_hop_final_metrics_v392.py` hardcode `'world_device': 'cpu'` và `'cuda_parity_tested': False`; `one_hop_checkpoint_v383.py:48` khóa cứng `world.device != 'cpu'`.

**Thực hiện sửa / quyết định:** Thêm world_device/learner_device/replay_device cpu,cuda:0,cuda:1 cho trainer, schema, CLI, World, replay và checkpoint; enforce đúng CUDA index; hỗ trợ torch prior trên World device, không còn np.asarray done_mask trên CUDA.

**Chưa sửa được/không sửa vì:** Chưa có GPU driver để chạy thật các mode CUDA mixed-device, lưu/tải checkpoint trên GPU và đo VRAM/race. Các đường thu thập metric vẫn có copy về CPU; không tuyên bố pipeline zero-sync hay đã chạy CUDA.

**Source đã kiểm:** `scripts/gpu/train_one_hop_power_v365.py`, `scripts/gpu/one_hop_action_units_v383.py`, `scripts/gpu/one_hop_checkpoint_v383.py`, `scripts/gpu/v380_neighbor82_schema.py`, `scripts/gpu/one_hop_cli_v383.py`, `uav_network/algorithms/core/one_hop_replay_v383.py`, `scripts/gpu/one_hop_metrics_v387.py`, `scripts/gpu/one_hop_final_metrics_v392.py`

**Bằng chứng:** `audit/track1/RED_ACTUAL_CPU_FAIL.log`, `audit/track1/GREEN_STAGE3_TRAIN_AND_RESUME.log`, `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`, `audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.json`.

### Track 1 D5-02 — Tier 1 · `PARTIAL_CPU_PASS`

**Tên lỗi gốc:** Bão đồng bộ Host-Device (`.numpy()` / `.cpu()` / `bool(...all())`) mỗi bước và trả về tensor CPU bắt buộc

**Nguyên nhân kiểm toán:** Các hàm trong vòng lặp nóng liên tục chép mảng Warp sang NumPy/CPU (`gcs_information_gain_v387`, `funded_idle_baseline_v386`, `decompose_step_energy_v386`, `post_preflight_active_v388`, `capture_completed_episodes` gọi 8 lần `.numpy()` *bên trong* vòng `for e in np.flatnonzero(done):`, cùng hàng loạt `bool(...all())` trong các hàm kiểm tra đầu vào).

**Thực hiện sửa / quyết định:** Giảm nhiều lần đọc lặp O(N_done) của metrics episode xuống 1 snapshot/tensor cho mỗi trường, chuyển tích lũy return trên World device khi CUDA, bỏ ép CPU của một số action/replay/energy path; bộ nhớ CPU JSON legacy vẫn tương thích.

**Chưa sửa được/không sửa vì:** Chưa triệt tiêu host-sync: phép đo instrument 2 vector steps thực tế vẫn có 131 gọi WarpArray.numpy(), 65.5 calls/step (bao gồm khởi tạo/kết quả cuối); còn `_counters`, `metrics_v313`, kiểm tra strict và số liệu per-step. NVIDIA Warp xác nhận .numpy() GPU đồng bộ D2H. Chưa đo CUDA stream stalls, >95-110 con số đầu chỉ là giả thuyết dự đoán, không phải phép đo.

**Source đã kiểm:** `scripts/gpu/one_hop_episode_metrics_v383.py`, `scripts/gpu/train_one_hop_power_v365.py`, `scripts/gpu/one_hop_action_units_v383.py`, `scripts/gpu/one_hop_energy_ledger_v386.py`, `scripts/gpu/one_hop_energy_stats_v388.py`, `scripts/gpu/hello_data_experiment_v338.py`

**Bằng chứng:** `audit/track1/RED_ACTUAL_CPU_FAIL.log`, `audit/track1/NUMPY_READBACKS_NEW.log`, `audit/track1/GREEN_EPISODE_JSON_BACKWARD_COMPAT.log`, `audit/track1/SECONDARY_WIDE_CPU_AFTER_EPISODE_FIX.log`.

### Track 1 D5-11 — Tier 1 · `CPU_PASS_PRODUCTION`

**Tên lỗi gốc:** Trôi lệch Schema/Manifest V378–V394 và đọc `os.environ` mỗi bước trong `mission_v80.py`

**Nguyên nhân kiểm toán:** (1) `v380_neighbor82_schema.py:45` báo nhầm khóa tùy chọn hợp lệ vào `extra` và thiếu các khóa V392–V394; (2) `effective_runtime_manifest_v378.py` thiếu cờ công suất/lắng nghe/ưu tiên và 4 cờ `os.environ` chuyển động; (3) `mission_v80.py:260-284` đọc 4 biến `os.environ` ở mỗi bước `step()`.

**Thực hiện sửa / quyết định:** World Neighbor82 ghi snapshot 4 cờ môi trường trước reset và chỉ dùng snapshot trong step, checkpoint contract và manifest. MATD3 learner cache UAV_FAST_TRAINING tại __init__. Giữ động học env cũ cho những scenario legacy không phải Neighbor82 để không phá contract của tests V248/V283/V348.

**Chưa sửa được/không sửa vì:** Chưa đo throughput GPU; snapshot immutability và backward compatibility đã qua test CPU. Cờ env của legacy có chủ đích vẫn đọc lại vì hợp đồng lịch sử.

**Source đã kiểm:** `research/zhang_xue/src/zhang_xue/gpu/mission_v80_runtime_env_v395.py`, `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py`, `scripts/gpu/data_power_world_v343.py`, `scripts/gpu/effective_runtime_manifest_v378.py`, `uav_network/algorithms/matd3/learner.py`

**Bằng chứng:** `audit/track1/GREEN_EXTENDED_CPU_CASES.log`, `audit/track1/LEGACY_FLAG_COMPAT_CPU.log`, `audit/track1/GREEN_DSDV_LEGACY_AND_V377_CONTRACT.log`.

### Track 1 D1-03 — Tier 1 · `CPU_CONFIG_PASS_GPU_DEFERRED`

**Tên lỗi gốc:** Hard `device != 'cpu'` Guards Block CUDA Execution for Active V394 Features

**Nguyên nhân kiểm toán:** Nhiều validation cấm device CUDA ở mission_v80 và script; phụ thuộc D5 race/host-readback.

**Thực hiện sửa / quyết định:** Thêm cờ opt-in `allow_unverified_cuda_v330` mặc định False; chỉ cho phép kết hợp V330 moving PHY+CUDA khi người chạy bật cờ, không làm thay đổi production Neighbor82 vì V330 là nhánh DSDV experiment riêng.

**Chưa sửa được/không sửa vì:** Chưa chứng minh Warp event-time 100-slice đúng/race-free trên CUDA. Test chỉ kiểm tra validate contract trên CPU, không thực thi CUDA. Nếu chưa chạy GPU parity phải giữ cờ False.

**Source đã kiểm:** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py`

**Bằng chứng:** `audit/track1/GREEN_EXTENDED_CPU_CASES.log`, `audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.json`.

### Track 1 D5-17 — Tier 2 · `CPU_PASS_BOUND_GPU_DEFERRED`

**Tên lỗi gốc:** `full_step_reserve_j` không đủ chặn trên khi ACK sidecar chồng lấn trong Mode-2

**Nguyên nhân kiểm toán:** `full_step_reserve_j` giả định airtime TX bị chặn bởi `dt_s` và bù trừ với RX/IDLE, nhưng ở Mode-2 (`dsdv`/`neighbor82`), `radio_energy_v383.py:3-4, 32-53` tính cộng dồn `total_us = main_tx_us + ack_us` đồng thời vẫn tính `listen_s = dt_s - busy_us * 1e-6`. UAV vừa qua preflight vẫn có thể bị âm/cắt pin khi ACK chồng lấn.

**Thực hiện sửa / quyết định:** Sửa thứ tự ACK flag trước super preflight; dự phòng SOURCE_PHY_ACK_CAP thay vì n_radio-1 và chặn `ack_us > cap*dt` trong hai kernel debit/validate. Test đối kháng 9x1s ACK yêu cầu overflow trước khi trừ pin của bất kỳ UAV nào.

**Chưa sửa được/không sửa vì:** Thiếu stress CUDA worst-case nhiều sidecar ACK, và proof analytic complete của mọi timeline; cap là cận thiết kế, không phải bằng chứng packet-trace UavNetSim. Bỏ giới hạn này sẽ gây nguy cơ âm pin.

**Source đã kiểm:** `scripts/gpu/one_hop_world_v365.py`, `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py`, `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py`

**Bằng chứng:** `audit/track1/RED_ACTUAL_CPU_FAIL.log`, `audit/track1/GREEN_EXTENDED_CPU_CASES.log`, `audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.json`.

### Track 1 D5-07 — Tier 2 · `CPU_PASS_LATENT_MODE`

**Tên lỗi gốc:** Thiếu hệ số suy giảm theo thời gian `exp(-eta * age)` trong `_compute_zhang_reward_v288` và `update_gcs_info_v387`

**Nguyên nhân kiểm toán:** Cả 2 kernel chỉ tính `factor = 1.0 if static_raw_count != 0 else 1.0/256.0` và bỏ hoàn toàn `wp.exp(-eta * age)`, khiến chế độ EWMA (`static_raw_count=False, ds_aoi_eta > 0`) lệch khỏi bản đồ niềm tin suy giảm trong `_reward_v79`.

**Thực hiện sửa / quyết định:** Thêm MAX/SUM branch cho cả UQ8.8 trong _fuse_uq88_v364; RED test hai origin trước đây MAX==SUM; GREEN test phân biệt MAX=.80 vs SUM=.96 theo test synthetic.

**Chưa sửa được/không sửa vì:** V394 schema chủ động từ chối static_raw_count=False cùng zhang_max_fusion_v364=True ở production. Đây là lỗi latent helper được vá để parity logic, không thể coi là bug đang kích hoạt trong cấu hình V394 hiện tại; không tự mở kết hợp schema.

**Source đã kiểm:** `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_fusion_v395.py`, `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py`

**Bằng chứng:** `audit/track1/RED_ACTUAL_CPU_FAIL.log`, `audit/track1/GREEN_EXTENDED_CPU_CASES.log`.

### Track 1 D4-02 — Tier 2 · `CPU_BASELINE_PASS_GPU_GATE_DEFERRED`

**Tên lỗi gốc:** Simultaneous-Event Radio-Index Tie-Breaking Bias & Single-Loop Phase Interleaving in `_step_v67_lane`

**Nguyên nhân kiểm toán:** `_step_v67_lane` chạy 6 pha phụ thuộc nhân quả trong cùng một vòng lặp `for r in range(dims.n_radio):` (`233-308`), và chạy `_arm_idle_v67` (`415`) bên trong vòng lặp phát (`310-415`). Radio chỉ số nhỏ (`r0 < r1`) bị cảm biến kênh trước khi `r1` kết thúc TX, phát direct ACK trước khi `r1` kết thúc TX hoặc tham gia `ready_mask`, và vào `ST_DIFS` trước khi `r1` gọi `_start_v67`.

**Thực hiện sửa / quyết định:** Giữ 6-barrier MAC D4 đã kiểm CPU; tạo gate độc lập chạy cùng scenario/seed trên CPU vs một CUDA GPU, so sánh event_count, retries, ACK, source poll timing, airtime, battery.

**Chưa sửa được/không sửa vì:** Không có CUDA driver nên gate trả exit=3 DEFERRED_NO_CUDA; chưa chứng minh radio-ID permutation invariance, mọi event tại cùng microsecond và không có race. Gate đã viết là smoke/parity cơ bản, chưa exhaustive.

**Source đã kiểm:** `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py`, `research/zhang_xue/src/zhang_xue/gpu/kernels/event_phases_v395.py`, `audit/track1/kaggle_2xt4_parity_gate_v395.py`

**Bằng chứng:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`, `audit/track1/CUDA_GATE_CPU_SMOKE.json`, `audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.json`.

### Track 1 D4-08 — Tier 2 · `CPU_BASELINE_PASS_GPU_GATE_DEFERRED`

**Tên lỗi gốc:** Direct PHY ACK Interrupts Bypass `source_listen_poll_due` (1 µs) & `wait_idle_channel` (20 µs)

**Nguyên nhân kiểm toán:** Với DATA/HELLO ở `route_mode == 2`, `mac_v67.py:255-262` đặt `source_listen_poll_due[e, rx] = s.now[e] + 1`, để tại `t + 1` đóng băng backoff và vào chu kỳ `wait_idle_channel` 20 µs. Ngược lại, `_v316_start_source_direct_ack` cưỡng ép về `ST_IDLE` ngay tại `t_min` mà không đặt `source_listen_poll_due`, giúp listener bỏ qua hoàn toàn cơ chế thăm dò 20 µs của UavNetSim (`csma_ca.py:188-209`).

**Thực hiện sửa / quyết định:** Giữ direct ACK poll due=now+1us có từ D4; gate so sánh source_listen_poll_due, source_direct_ack_phy_ok với CPU và phân biệt chính xác status khi thiếu GPU.

**Chưa sửa được/không sửa vì:** Chưa xây dựng exhaustive adversarial matrix nhiều ACK sidecar cùng 1us và channel busy trên T4; không tuyên bố tương đương upstream full timeline.

**Source đã kiểm:** `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py`, `audit/track1/kaggle_2xt4_parity_gate_v395.py`

**Bằng chứng:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`, `audit/track1/CUDA_GATE_CPU_SMOKE.json`, `audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.json`.

### Track 1 D2-21 — Tier 2 · `CPU_PASS_GPU_DEFERRED`

**Tên lỗi gốc:** Harness & Utility Validation / Hardcoding Bugs (`peer_ds_evidence_v340.py`, `aoi_metrics.py`, `coverage_metrics.py`, `keyed_rng.py`, `gimbal_cone.py`)

**Nguyên nhân kiểm toán:** Peer harness hardcode 24 steps, coverage index không validate, keyed RNG overflow, AoI dt=1, gimbal bool.

**Thực hiện sửa / quyết định:** Peer-then-mule evaluation harness nhận tham số/CLI device; cấp phát Torch/Warp xy, dest, HELLO power cùng device; CPU smoke đã chạy thực tế, không chỉ inspect signature.

**Chưa sửa được/không sửa vì:** Chưa chạy peer evidence harness trên CUDA; không đạt GPU parity/throughput cho peer+data mule nên giữ deferred phần GPU.

**Source đã kiểm:** `scripts/gpu/peer_ds_evidence_v340.py`

**Bằng chứng:** `audit/track1/GREEN_EXTENDED_CPU_CASES.log`, `audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.json`.

### Track 1 D5-10 — Tier 2 · `CPU_PASS_FIVE_IMPORTS`

**Tên lỗi gốc:** Decorator `@wp.kernel` / `@wp.func` không có guard `if HAS_WARP:`

**Nguyên nhân kiểm toán:** Các decorator `@wp.kernel`/`@wp.func` (và `import warp as wp` trực tiếp tại `one_hop_world_v365.py:24`) chạy vô điều kiện khi import, gây lỗi trên môi trường không cài `warp-lang`.

**Thực hiện sửa / quyết định:** Bọc guard HAS_WARP cho đúng 5 module nêu trong thẩm định: one_hop_world, gcs_information_gain, events.py, injection.py, reset.py. RED simulated no-Warp 5 FAIL, GREEN simulated no-Warp 5 PASS. Fallback khi gọi World không có Warp từ chối bằng RuntimeError dễ hiểu.

**Chưa sửa được/không sửa vì:** Không khẳng định toàn repo hỗ trợ import/runtime không Warp; còn nhiều module khác hard-depend Warp. CUDA execution kernels bên trong vẫn chưa kiểm GPU.

**Source đã kiểm:** `scripts/gpu/one_hop_world_v365.py`, `scripts/gpu/gcs_information_gain_v387.py`, `research/zhang_xue/src/zhang_xue/gpu/kernels/events.py`, `research/zhang_xue/src/zhang_xue/gpu/kernels/injection.py`, `research/zhang_xue/src/zhang_xue/gpu/kernels/reset.py`

**Bằng chứng:** `audit/track1/D5_10_NO_WARP_IMPORT_NEGATIVE.log`, `audit/track1/D5_10_NO_WARP_IMPORT_AFTER_GUARDS.log`, `audit/track1/D5_10_GUARDS_CPU_REGRESSION.log`, `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.

### Track 1 D1-07 — Tier 3 · `DEFERRED_FIXED_DT`

**Tên lỗi gốc:** Hardcoded `dt_s = 1.0` in `_safe_xy_v79`, `_pair_safe_v79`, `_move_v79` & Seconds-vs-Ticks Mismatch in `_reward_v79` / `transition.py`

**Nguyên nhân kiểm toán:** Các hàm legacy dùng đơn vị dt=1s trực tiếp; chuyển sang dt khác sẽ sai vận tốc/phạt/thời gian.

**Thực hiện sửa / quyết định:** Giữ nguyên dt_s=1s đúng V394 baseline, không sửa từng module timebase đơn lẻ.

**Chưa sửa được/không sửa vì:** Thay dt yêu cầu điều chỉnh đồng bộ MAC/sensing/kinematics/energy và test lại full timebase, ngoài phạm vi Track1 GPU enable.

**Source đã kiểm:** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py`

**Bằng chứng:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.

### Track 1 D1-19 — Tier 3 · `DEFERRED_ZENG_CALIBRATION`

**Tên lỗi gốc:** Hardcoded Zeng Propulsion Constants and Zhang Penalty Weights (`30.0`, `20.0`) Ignore Config Overrides

**Nguyên nhân kiểm toán:** Trọng số reward 30/20 và các hằng số Zeng hardcode thay vì params.

**Thực hiện sửa / quyết định:** Giữ giá trị vật lý Zeng của baseline, Zhang omega3/4 đã tham số hóa từ D1.

**Chưa sửa được/không sửa vì:** Mở biến mọi hằng Zeng sẽ thay mô hình năng lượng khoa học cần ablation/calibration; không phải CUDA blocker.

**Source đã kiểm:** `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py`

**Bằng chứng:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.

### Track 1 D2-18 — Tier 3 · `DEFERRED_RNG_ABI`

**Tên lỗi gốc:** Sensing RNG Hazards: Legacy `_sense_visible_v79` Overflow & FoV Coupling, Silent RNG Stream Switch in `sensing_v267.py` & Unchecked Bitfield Packing

**Nguyên nhân kiểm toán:** RNG legacy dùng int32 XOR có rủi ro overflow/coupling FoV; bitfield không mask, alias khi episode>524287.

**Thực hiện sửa / quyết định:** Giữ giới hạn RNG episode 19-bit kèm guard của D2, không đổi seed/key packing khi chuẩn bị GPU.

**Chưa sửa được/không sửa vì:** Thay key RNG phá reproducibility, chưa có GPU common-random parity; scope V394 dưới 524288 episode.

**Source đã kiểm:** `research/zhang_xue/src/zhang_xue/gpu/kernels/sensing_v267.py`

**Bằng chứng:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.

### Track 1 D3-11 — Tier 3 · `DEFERRED_UPSTREAM_REFERENCE`

**Tên lỗi gốc:** CPU Reference `communication/channel.py` Deviates From UavNetSim-v1 PHY (Peak vs. Overlap SINR, Single-Lock RX, Single-Channel, Missing `radio_alive`, Unlatched TX Power)

**Nguyên nhân kiểm toán:** CPU reference `communication/channel.py` không loại dead TX, power không chốt, chỉ một kênh và SINR nhiễu đỉnh.

**Thực hiện sửa / quyết định:** Không thay kênh Python NumPy CPU tham chiếu; Warp dùng PHY kernel khác.

**Chưa sửa được/không sửa vì:** Tương đương packet event interference/overlap với UavNetSim cần trace oracle riêng, không thể kết luận từ test Warp đơn lẻ.

**Source đã kiểm:** `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py`

**Bằng chứng:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.

### Track 1 D3-13 — Tier 3 · `DEFERRED_LEGACY_ENERGY`

**Tên lỗi gốc:** Uncalled Legacy Energy Kernels (`radio_listen_v345.py`, `ack_power_v373.py`, `hello_power_v337.py`, `data_power_v343.py`) Remain Importable With Active Defects

**Nguyên nhân kiểm toán:** 4 kernel energy legacy không gọi ở đường active, nhưng dead battery, RX union và API thiếu giới hạn pin tối đa / PA scalar.

**Thực hiện sửa / quyết định:** Giữ 4 kernel năng lượng legacy chưa còn active trong production thay vì sửa API lén.

**Chưa sửa được/không sửa vì:** Cần version API/trace compatibility khi mở lại legacy, không ảnh hưởng main radio_energy_v383 theo contract V394.

**Source đã kiểm:** `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py`

**Bằng chứng:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.

### Track 1 D3-14 — Tier 3 · `DEFERRED_FIXED_SWARM`

**Tên lỗi gốc:** Hardcoded 6-UAV / `gcs_id == 6` Topology in `gcs_rf_v323.py`, `phy_motion_v330.py`, and `mission_v80.py`

**Nguyên nhân kiểm toán:** Các kernel RF và launcher ghi cứng 6/7 radio dù MAC network có n_uav biến đổi.

**Thực hiện sửa / quyết định:** Giữ n_uav=6 và n_radio=7 theo 95D/90D Actor contract.

**Chưa sửa được/không sửa vì:** Mở biến shape thay Actor/Critic/checkpoint/Warps layout; không sửa được đúng bằng một thay đổi số nguyên.

**Source đã kiểm:** `scripts/gpu/one_hop_world_v365.py`

**Bằng chứng:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.

### Track 1 D4-06 — Tier 3 · `DEFERRED_DSDV_LEGACY`

**Tên lỗi gốc:** DSDV Relay `visited`-Bitmask Loop Rejection & `max_hops` Cap Diverge from UavNetSim DSDV in `route_mode == 2`

**Nguyên nhân kiểm toán:** UavNetSim DSDV (`drone.py:439`, `dsdv_routing_table.py:39-51`) không dùng bitmask `visited` và không có trần `max_hops`, chỉ kết thúc vòng lặp bằng `current_ttl >= n_drones + 1` (đã có tại `event_finish_v383.py:210`). Warp kiểm tra thêm `hops <= dims.max_hops` và bit `visited` ngay cả trong `route_mode == 2`, làm tắt hop ACK và ép nút phát đốt MAC retry.

**Thực hiện sửa / quyết định:** Không phục hồi DSDV production; Neighbor82 tiếp tục chọn trực tiếp next-hop/GCS theo policy.

**Chưa sửa được/không sửa vì:** DSDV visited/max_hops chỉ legacy; phải có packet trace oracle nguồn nếu muốn chứng minh tương đương DSDV chứ không được đổi Neighbor82.

**Source đã kiểm:** `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py`

**Bằng chứng:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.

### Track 1 D4-10 — Tier 3 · `DEFERRED_FIXED_SWARM`

**Tên lỗi gốc:** Hardcoded 6-UAV / 7-Radio Constants Break Parameterized Swarm Sizes (`n_uav != 6`)

**Nguyên nhân kiểm toán:** `mission_v89_hello_peer.py` viết cứng `if tx < 6:`, `for peer in range(6):`; `mission_v79.py` launch cứng `(self.envs, 7)` và `(self.envs, 6)`; `dest_v341.py` viết cứng `range(6)` và `code == 7`; `neighbor_hello_v377.py` từ chối `sender_id > 6` dù định dạng wire `!BBH` chứa được `0..255`.

**Thực hiện sửa / quyết định:** Giữ full mission 6-UAV/7-radio ABI, có các helper standalone 8-UAV nhưng không bật full launcher.

**Chưa sửa được/không sửa vì:** Nâng 8-UAV cần thiết kế actor masks, memory, critic và checkpoint phiên bản mới.

**Source đã kiểm:** `scripts/gpu/one_hop_world_v365.py`

**Bằng chứng:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.

### Track 1 D5-13 — Tier 3 · `DEFERRED_FIXED_GEOMETRY_ABI`

**Tên lỗi gốc:** Hardcode biên bản đồ `1000.0` trong `_zhang_penalty_v284` & hằng số cứng `6` UAV / `7` Radio / `20×20` lưới

**Nguyên nhân kiểm toán:** Biên sân bay `1000.0`, số UAV `6`, số radio `7`, số ô `400` và offset lát quan sát bị ghi cứng thay vì lấy từ `SimDimsV67` / `GPUWorldV79Params`.

**Thực hiện sửa / quyết định:** Giữ map 1000×1000m, DS 20×20, 6 UAV cố định V394.

**Chưa sửa được/không sửa vì:** Grid/world size dynamic là thay phiên bản nghiên cứu, không thuộc nhiệm vụ bật CUDA hoặc sửa lỗi nguồn Track1.

**Source đã kiểm:** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py`

**Bằng chứng:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.

### Track 1 D5-12 — Tier 3 · `NOT_REPRODUCED_CLOSED`

**Tên lỗi gốc:** Tính toán công suất đẩy FP32 thừa (dead code) trong `_move_nominal_force_accel_v393`

**Nguyên nhân kiểm toán:** Dòng 88–92 tính `v`, `x`, `p_blade`, `p_ind`, `p_par` (gồm 3 phép `wp.sqrt`) rồi bỏ hoàn toàn, dùng `_zeng_accel_power_w_v393(...)` ở dòng 94.

**Thực hiện sửa / quyết định:** Đối chiếu D4 HEAD và current: zhang_no_shield trực tiếp dùng _zeng_accel_power_w_v393, không còn đoạn FP32 propulsion trùng lặp nêu trong audit gốc.

**Chưa sửa được/không sửa vì:** Không có RED testcase/bug tái hiện để vá; thay source khi không có lỗi sẽ gây diff vô nghĩa. Giữ kết luận không tái hiện theo revision.

**Source đã kiểm:** `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py`

**Bằng chứng:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.

### Track 1 D5-23 — Tier 3 · `REJECTED_CONFLICT_CLOSED`

**Tên lỗi gốc:** `metrics_v313.py` bỏ qua `control_lost > 0` với `neighbor82`

**Nguyên nhân kiểm toán:** Dòng 76 chỉ kiểm tra `net.routing_profile == 'dsdv'`, bỏ sót `neighbor82` dù dùng chung FIFO điều khiển hữu hạn.

**Thực hiện sửa / quyết định:** Giữ nguyên metric control HELLO FIFO for Neighbor82, không ép exception theo DSDV.

**Chưa sửa được/không sửa vì:** Bản đề xuất trái production contract: Neighbor82 mất control được đếm metric; DSDV parity only legacy. D4 có test conflict/bác patch đã lưu.

**Source đã kiểm:** `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py`

**Bằng chứng:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.

## 5. Track 3: Kaggle 2×T4 và đúng đủ 10 giới hạn/nhiệm vụ chưa hoàn thành

Nguồn: `audit/track3/TRACK3_KAGGLE_2XT4_IMPLEMENTATION_EVIDENCE_VI.md` và `reference_input/track3_adjudicated.md`.


### T3-LIMIT-01

**Tồn đọng nguyên văn:** **CUDA MAC/PHY parity**: chưa có NVIDIA driver trong Sandbox, chưa chạy `cuda:0/1`, D4-02/D4-08/D5-17 upstream trace/ACK order vẫn cần GPU tests.

**Chứng cứ kiểm tra và giới hạn:** `audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.json`, `audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.log`

**Vì sao chưa tuyên bố FIX:** Không có kết quả gate GPU hoặc hành vi end-to-end mà mô tả trên yêu cầu; phần CPU/estimator không thay thế được phép đo GPU thật. Với giới hạn legacy cần test và ngữ nghĩa baseline riêng.

### T3-LIMIT-02

**Tồn đọng nguyên văn:** **Kaggle/Clore 2×T4 VRAM + throughput thật**: 0 GPU samples. Không khẳng định 5.557GiB, 1.98–2.00× speedup hay >=20k episodes.

**Chứng cứ kiểm tra và giới hạn:** `audit/track3/FP32_1024_1M_2048_Q200_LAYOUT_BUDGET.json`, `audit/track3/GPU_VALIDATION_GUARD_CPU_REGRESSION.log`

**Vì sao chưa tuyên bố FIX:** Không có kết quả gate GPU hoặc hành vi end-to-end mà mô tả trên yêu cầu; phần CPU/estimator không thay thế được phép đo GPU thật. Với giới hạn legacy cần test và ngữ nghĩa baseline riêng.

### T3-LIMIT-03

**Tồn đọng nguyên văn:** **D5-02 toàn bộ sync**: chỉ sửa và/hoặc loại một phần CPU readbacks; GPU profiler/host stall remains. Core World vẫn có thể sync khi ghi thống kê, loss checks, Warp `wp.to_torch`, context, eval worker.

**Chứng cứ kiểm tra và giới hạn:** `audit/track1/NUMPY_READBACKS_NEW.log`, `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`

**Vì sao chưa tuyên bố FIX:** Không có kết quả gate GPU hoặc hành vi end-to-end mà mô tả trên yêu cầu; phần CPU/estimator không thay thế được phép đo GPU thật. Với giới hạn legacy cần test và ngữ nghĩa baseline riêng.

### T3-LIMIT-04

**Tồn đọng nguyên văn:** **Tỷ lệ mất gói PDR held-out của policy học**: generic vectorized evaluator có return/GCS chosen count, **chưa nghiệm thu terminal matured-PDR thật với actor policy**. Bài PDR 24/24 stationary là kiểm soát protocol.

**Chứng cứ kiểm tra và giới hạn:** `audit/track3/TERMINAL_PDR_BEFORE_TRACK3.json`, `audit/track3/TERMINAL_PDR_AFTER_TRACK3.json`, `audit/track3/GREEN_TERMINAL_PDR_CPU.log`

**Vì sao chưa tuyên bố FIX:** Không có kết quả gate GPU hoặc hành vi end-to-end mà mô tả trên yêu cầu; phần CPU/estimator không thay thế được phép đo GPU thật. Với giới hạn legacy cần test và ngữ nghĩa baseline riêng.

### T3-LIMIT-05

**Tồn đọng nguyên văn:** **Boundary ring F32768**: quá nhiều ended transitions hơn cap trong T-window có thể invalid hoá 1 số mẫu. Loss masking bằng `valid_mask` bảo vệ học sai nhưng không được gọi hoàn toàn lossless; cần theo dõi tỷ lệ invalid/resampling trên GPU.

**Chứng cứ kiểm tra và giới hạn:** `audit/track3/GREEN_REPLAY_STAGE1_CPU.log`, `audit/track3/FP32_1024_1M_2048_Q200_LAYOUT_BUDGET.json`

**Vì sao chưa tuyên bố FIX:** Không có kết quả gate GPU hoặc hành vi end-to-end mà mô tả trên yêu cầu; phần CPU/estimator không thay thế được phép đo GPU thật. Với giới hạn legacy cần test và ngữ nghĩa baseline riêng.

### T3-LIMIT-06

**Tồn đọng nguyên văn:** **Checkpoint exact resume**: model/optimizer saved; World/RNG/replay chưa saved trong cùng pipeline. Ring có state_dict độc lập, chưa kết nối full simulator checkpoint/optimizer replay training restoration.

**Chứng cứ kiểm tra và giới hạn:** `audit/track3/REAL_NEIGHBOR82_MASAC_CPU_CHECKPOINT.log`, `audit/track3/GREEN_DUAL_SEED_CHECKPOINT_CPU.log`

**Vì sao chưa tuyên bố FIX:** Không có kết quả gate GPU hoặc hành vi end-to-end mà mô tả trên yêu cầu; phần CPU/estimator không thay thế được phép đo GPU thật. Với giới hạn legacy cần test và ngữ nghĩa baseline riêng.

### T3-LIMIT-07

**Tồn đọng nguyên văn:** **MASAC action geometry**: baseline MASAC reference chủ ý `project_xy=False` để giữ TanhNormal log-Jacobian; World có thể áp vật lý chiếu vòng, cần làm ablation behavior-policy support trước khi công bố parity MAPPO/MATD3/MASAC.

**Chứng cứ kiểm tra và giới hạn:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/TRACK2_ALL_31_DETAILED_REPORT_VI.md`

**Vì sao chưa tuyên bố FIX:** Không có kết quả gate GPU hoặc hành vi end-to-end mà mô tả trên yêu cầu; phần CPU/estimator không thay thế được phép đo GPU thật. Với giới hạn legacy cần test và ngữ nghĩa baseline riêng.

### T3-LIMIT-08

**Tồn đọng nguyên văn:** **Mode B async_eval, CUDA Graph/torch.compile, mixed-stream**: code cấu trúc có nhưng chưa có GPU tests; để optional, không mặc định tuyên bố chạy đạt hiệu năng.

**Chứng cứ kiểm tra và giới hạn:** `audit/track3/GREEN_STREAM_PREFLIGHT_LAUNCHER_CPU.log`, `audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.json`

**Vì sao chưa tuyên bố FIX:** Không có kết quả gate GPU hoặc hành vi end-to-end mà mô tả trên yêu cầu; phần CPU/estimator không thay thế được phép đo GPU thật. Với giới hạn legacy cần test và ngữ nghĩa baseline riêng.

### T3-LIMIT-09

**Tồn đọng nguyên văn:** **Scientific code provenance**: MATD3/MASAC canonical modules được nhập từ ZIP người dùng, CPU contracts PASS; chưa audit độc lập đầy đủ với commit BenchMARL/FastTD3/FlashSAC. Track2 độc lập chưa được đánh dấu hoàn thành.

**Chứng cứ kiểm tra và giới hạn:** `audit/track2/reference_input/track2_adjudicated.md`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`

**Vì sao chưa tuyên bố FIX:** Không có kết quả gate GPU hoặc hành vi end-to-end mà mô tả trên yêu cầu; phần CPU/estimator không thay thế được phép đo GPU thật. Với giới hạn legacy cần test và ngữ nghĩa baseline riêng.

### T3-LIMIT-10

**Tồn đọng nguyên văn:** **Legacy V386 UQ8.8 eta=0**: có test cũ FAIL được lưu trong báo cáo Track1 `audit/track1/SECONDARY_WIDE_CPU_AFTER_EPISODE_FIX.log`; không sửa riêng ở Track3, không nói toàn repo đã PASS.

**Chứng cứ kiểm tra và giới hạn:** `audit/track1/SECONDARY_WIDE_CPU_AFTER_EPISODE_FIX.log`, `audit/master_domains_1_to_5/KNOWN_TEST_FAILURES_AND_LIMITS.md`

**Vì sao chưa tuyên bố FIX:** Không có kết quả gate GPU hoặc hành vi end-to-end mà mô tả trên yêu cầu; phần CPU/estimator không thay thế được phép đo GPU thật. Với giới hạn legacy cần test và ngữ nghĩa baseline riêng.

## 5A. Track 3: đủ 14/14 bản sửa triển khai + RED/GREEN + giới hạn đã ghi nhận

Danh mục 14 hàng lấy nguyên văn từ bảng §3 Track3. Đây là bản triển khai, KHÔNG cộng thành 14 ID lỗi mới vào 142.

### T3-FIX-01 — Frontier T-1 bị loại khỏi sampling

**Test RED hoặc kiểm nguồn:** `RED_REFERENCE_REPLAY_CPU.log`

**Đã sửa:** `pending_next` + T sampleable trong `gpu_ring_replay_1m_fp32.py`, `GREEN_REPLAY_STAGE1_CPU.log`

**Còn thiếu/chưa chứng minh:** F32768 không bảo đảm tất cả boundary lịch sử nếu live boundary churn >F

**Log hoặc source:** `audit/track3/RED_REFERENCE_REPLAY_CPU.log`, `audit/track3/GREEN_REPLAY_STAGE1_CPU.log`

**Loại bằng chứng:** `LOG_REFERENCED_IN_SOURCE`. **Nguyên dòng trong Track3:** | Frontier T-1 bị loại khỏi sampling | `RED_REFERENCE_REPLAY_CPU.log` | `pending_next` + T sampleable trong `gpu_ring_replay_1m_fp32.py`, `GREEN_REPLAY_STAGE1_CPU.log` | F32768 không bảo đảm tất cả boundary lịch sử nếu live boundary churn >F |

### T3-FIX-02 — Boundary sink cùng 1 slot bị ghi nhiều E ở CUDA

**Test RED hoặc kiểm nguồn:** Inspect source; test memory/readback CPU

**Đã sửa:** Dùng mỗi env 1 sink độc lập, kiểm tra byte estimator

**Còn thiếu/chưa chứng minh:** CUDA concurrent scatter chưa test trên T4

**Log hoặc source:** `audit/track3/TRACK3_KAGGLE_2XT4_IMPLEMENTATION_EVIDENCE_VI.md`

**Loại bằng chứng:** `SOURCE_REVIEW_ONLY`. **Nguyên dòng trong Track3:** | Boundary sink cùng 1 slot bị ghi nhiều E ở CUDA | Inspect source; test memory/readback CPU | Dùng mỗi env 1 sink độc lập, kiểm tra byte estimator | CUDA concurrent scatter chưa test trên T4 |

### T3-FIX-03 — FP16 bị tự động cast sang FP32

**Test RED hoặc kiểm nguồn:** `RED_REFERENCE_REPLAY_CPU.log`

**Đã sửa:** Fail closed chỉ nhận `torch.float32`, bit-exact int32 view

**Còn thiếu/chưa chứng minh:** Không dùng FP16/AMP

**Log hoặc source:** `audit/track3/RED_REFERENCE_REPLAY_CPU.log`

**Loại bằng chứng:** `LOG_REFERENCED_IN_SOURCE`. **Nguyên dòng trong Track3:** | FP16 bị tự động cast sang FP32 | `RED_REFERENCE_REPLAY_CPU.log` | Fail closed chỉ nhận `torch.float32`, bit-exact int32 view | Không dùng FP16/AMP |

### T3-FIX-04 — Replay không có state_dict để kiểm checkpoint

**Test RED hoặc kiểm nguồn:** `RED_REFERENCE_REPLAY_CPU.log`

**Đã sửa:** ring `state_dict/load_state_dict` CPU snapshot + shape/dtype guard

**Còn thiếu/chưa chứng minh:** Full trainer checkpoint chưa tích hợp World/replay/RNG

**Log hoặc source:** `audit/track3/RED_REFERENCE_REPLAY_CPU.log`

**Loại bằng chứng:** `LOG_REFERENCED_IN_SOURCE`. **Nguyên dòng trong Track3:** | Replay không có state_dict để kiểm checkpoint | `RED_REFERENCE_REPLAY_CPU.log` | ring `state_dict/load_state_dict` CPU snapshot + shape/dtype guard | Full trainer checkpoint chưa tích hợp World/replay/RNG |

### T3-FIX-05 — Launcher mặc định Synthetic thay vì World thật

**Test RED hoặc kiểm nguồn:** `RED_RUNNER_CPU.log`

**Đã sửa:** Bắt buộc real World production, Synthetic chỉ `--self-test`

**Còn thiếu/chưa chứng minh:** World GPU chưa test

**Log hoặc source:** `audit/track3/RED_RUNNER_CPU.log`

**Loại bằng chứng:** `LOG_REFERENCED_IN_SOURCE`. **Nguyên dòng trong Track3:** | Launcher mặc định Synthetic thay vì World thật | `RED_RUNNER_CPU.log` | Bắt buộc real World production, Synthetic chỉ `--self-test` | World GPU chưa test |

### T3-FIX-06 — Factory khởi tạo 2 Warp Worlds để đổi horizon

**Test RED hoặc kiểm nguồn:** `RED_RUNNER_CPU.log`

**Đã sửa:** `horizon` opt-in factory trước initial reset, 1 world init

**Còn thiếu/chưa chứng minh:** CPU PASS

**Log hoặc source:** `audit/track3/RED_RUNNER_CPU.log`

**Loại bằng chứng:** `LOG_REFERENCED_IN_SOURCE`. **Nguyên dòng trong Track3:** | Factory khởi tạo 2 Warp Worlds để đổi horizon | `RED_RUNNER_CPU.log` | `horizon` opt-in factory trước initial reset, 1 world init | CPU PASS |

### T3-FIX-07 — Import sai Compact90, swallow exception → obs95

**Test RED hoặc kiểm nguồn:** `RED_RUNNER_CPU.log`

**Đã sửa:** import đúng `compact_actor_obs_v370.compact_peer_distance_v370`, không swallow; obs90 thật

**Còn thiếu/chưa chứng minh:** CUDA obs/mask parity cần gate

**Log hoặc source:** `audit/track3/RED_RUNNER_CPU.log`

**Loại bằng chứng:** `LOG_REFERENCED_IN_SOURCE`. **Nguyên dòng trong Track3:** | Import sai Compact90, swallow exception → obs95 | `RED_RUNNER_CPU.log` | import đúng `compact_actor_obs_v370.compact_peer_distance_v370`, không swallow; obs90 thật | CUDA obs/mask parity cần gate |

### T3-FIX-08 — Power 0.5W trong Track3 reference

**Test RED hoặc kiểm nguồn:** Inspect source và kiểm output

**Đã sửa:** Kẹp max `.1W` tại adapter, theo V394 Neighbor82 learning baseline

**Còn thiếu/chưa chứng minh:** Công suất max là lựa chọn khoa học ở baseline, không khẳng định tối ưu

**Log hoặc source:** `audit/track3/TRACK3_KAGGLE_2XT4_IMPLEMENTATION_EVIDENCE_VI.md`

**Loại bằng chứng:** `SOURCE_REVIEW_ONLY`. **Nguyên dòng trong Track3:** | Power 0.5W trong Track3 reference | Inspect source và kiểm output | Kẹp max `.1W` tại adapter, theo V394 Neighbor82 learning baseline | Công suất max là lựa chọn khoa học ở baseline, không khẳng định tối ưu |

### T3-FIX-09 — Track3 raw mission reward khác V394 trainer

**Test RED hoặc kiểm nguồn:** `RED_REWARD_SEMANTICS_CPU.log`

**Đã sửa:** Sử dụng `compose_information_reward_v393` + GCS gain, funded radio, idle và retry thật

**Còn thiếu/chưa chứng minh:** `zhang_oracle_v392` only; không chứng minh parity tuyệt đối mọi episode/traces

**Log hoặc source:** `audit/track3/RED_REWARD_SEMANTICS_CPU.log`

**Loại bằng chứng:** `LOG_REFERENCED_IN_SOURCE`. **Nguyên dòng trong Track3:** | Track3 raw mission reward khác V394 trainer | `RED_REWARD_SEMANTICS_CPU.log` | Sử dụng `compose_information_reward_v393` + GCS gain, funded radio, idle và retry thật | `zhang_oracle_v392` only; không chứng minh parity tuyệt đối mọi episode/traces |

### T3-FIX-10 — Terminal PDR evaluator tốn 2 World + `.numpy` mỗi step

**Test RED hoặc kiểm nguồn:** Compare before/after

**Đã sửa:** tạo 1 World, tích lũy overflow/done on-device, đọc 1 lần cuối; 13 CPU PASS

**Còn thiếu/chưa chứng minh:** Controlled 24/24 không phải policy held-out PDR

**Log hoặc source:** `audit/track3/TRACK3_KAGGLE_2XT4_IMPLEMENTATION_EVIDENCE_VI.md`

**Loại bằng chứng:** `SOURCE_REVIEW_ONLY`. **Nguyên dòng trong Track3:** | Terminal PDR evaluator tốn 2 World + `.numpy` mỗi step | Compare before/after | tạo 1 World, tích lũy overflow/done on-device, đọc 1 lần cuối; 13 CPU PASS | Controlled 24/24 không phải policy held-out PDR |

### T3-FIX-11 — GPU fast path gây host-sync khi validate nhiều tensor

**Test RED hoặc kiểm nguồn:** Inspect Track1 D5-02

**Đã sửa:** Bổ sung `strict=False` opt-in khi dùng GPU cho HELLO/DATA/ACK checks, CPU strict giữ nguyên, diagnostics gom đến log boundary

**Còn thiếu/chưa chứng minh:** Warp/obs internals vẫn có thể sync, CUDA nặng chưa đo; input NaN có thể làm lỗi trước log

**Log hoặc source:** `audit/track3/TRACK3_KAGGLE_2XT4_IMPLEMENTATION_EVIDENCE_VI.md`

**Loại bằng chứng:** `SOURCE_REVIEW_ONLY`. **Nguyên dòng trong Track3:** | GPU fast path gây host-sync khi validate nhiều tensor | Inspect Track1 D5-02 | Bổ sung `strict=False` opt-in khi dùng GPU cho HELLO/DATA/ACK checks, CPU strict giữ nguyên, diagnostics gom đến log boundary | Warp/obs internals vẫn có thể sync, CUDA nặng chưa đo; input NaN có thể làm lỗi trước log |

### T3-FIX-12 — Kịch bản 2 GPU không có cổng VRAM

**Test RED hoặc kiểm nguồn:** CPU memory test

**Đã sửa:** exact replay+network estimator, `require_free_vram` fail-closed

**Còn thiếu/chưa chứng minh:** Không đo VRAM/hardware

**Log hoặc source:** `audit/track3/TRACK3_KAGGLE_2XT4_IMPLEMENTATION_EVIDENCE_VI.md`

**Loại bằng chứng:** `SOURCE_REVIEW_ONLY`. **Nguyên dòng trong Track3:** | Kịch bản 2 GPU không có cổng VRAM | CPU memory test | exact replay+network estimator, `require_free_vram` fail-closed | Không đo VRAM/hardware |

### T3-FIX-13 — Mode A thiếu chứng cứ process pin/seed

**Test RED hoặc kiểm nguồn:** CPU mock test

**Đã sửa:** `test_t3_14`: verify đúng GPU 0/1, seed44/45, child `cuda:0`, model dirs tách

**Còn thiếu/chưa chứng minh:** Không chứng minh thông lượng ~2×

**Log hoặc source:** `audit/track3/TRACK3_KAGGLE_2XT4_IMPLEMENTATION_EVIDENCE_VI.md`

**Loại bằng chứng:** `SOURCE_REVIEW_ONLY`. **Nguyên dòng trong Track3:** | Mode A thiếu chứng cứ process pin/seed | CPU mock test | `test_t3_14`: verify đúng GPU 0/1, seed44/45, child `cuda:0`, model dirs tách | Không chứng minh thông lượng ~2× |

### T3-FIX-14 — Model checkpoint không rõ resume

**Test RED hoặc kiểm nguồn:** CPU smoke/test

**Đã sửa:** manifest `exact_resume_supported=False`, no overwrite, save optimizer

**Còn thiếu/chưa chứng minh:** Không lưu replay+World, không training resume bitwise

**Log hoặc source:** `audit/track3/TRACK3_KAGGLE_2XT4_IMPLEMENTATION_EVIDENCE_VI.md`

**Loại bằng chứng:** `SOURCE_REVIEW_ONLY`. **Nguyên dòng trong Track3:** | Model checkpoint không rõ resume | CPU smoke/test | manifest `exact_resume_supported=False`, no overwrite, save optimizer | Không lưu replay+World, không training resume bitwise |

## 6. Track 2: đúng đủ 31/31 mục MATD3/MASAC, kể cả bác bỏ và legacy chưa sửa

Nguồn gốc `audit/track2/reference_input/track2_adjudicated.md` được giữ đúng nội dung; mỗi trạng thái sau CPU tách rõ code canonical, V344 production và legacy learner cũ.

### T2-01 — `CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED` (phán quyết gốc `CONSENSUS_CONFIRMED`)

**Nguyên nhân:** Legacy Vanilla action/target/alpha không mask UAV chết, gradient có thể lệch.

**Đã sửa/test CPU:** Canonical MATD3/MASAC che alive ở act, target, entropy và actor loss; masked optimizer ngăn cả momentum drift sau warm-up.

**Còn thiếu / không sửa / không áp dụng bởi:** Legacy vanilla.py/vanilla_masac.py chưa sửa tại chỗ; GPU behavior chưa xác minh.

**Bằng chứng:** `audit/track2/RED_ALGO_MOMENTUM_FP32_ABI_CPU.log`, `audit/track2/GREEN_STAGE2_ALGO_CPU.log`, `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`.

**Dòng gốc 2+1 nguyên văn:** | **T2-01** | **P0 (Nghiêm trọng)** | Alive-Masking | `baselines/vanilla.py:298-354`, `baselines/vanilla_masac.py:131-199` | Hoàn toàn thiếu mặt nạ UAV còn sống (`obs[..., 9] > 0.5`) trong `act()`, `target_actions`, `actor_loss`, `_joint_entropy_term_v382`, và `alpha_c_loss`. UAV đã cạn pin vẫn phát hành động khác 0, bơm nhiễu `log_pi_c` vào soft Bellman target và làm sai lệch `log_alpha_c`. | `CONSENSUS_CONFIRMED` |

### T2-02 — `CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED` (phán quyết gốc `CONSENSUS_CONFIRMED`)

**Nguyên nhân:** Legacy vanilla dùng done cho bootstrap nên time-limit truncation làm mất critic target.

**Đã sửa/test CPU:** Canonical chỉ dùng terminated cho Bellman; replay Track3 giữ terminated/truncated riêng và bit-exact next_obs.

**Còn thiếu / không sửa / không áp dụng bởi:** Legacy vanilla chưa migrate; không xác minh CUDA parity.

**Bằng chứng:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track3/GREEN_REPLAY_STAGE1_CPU.log`.

**Dòng gốc 2+1 nguyên văn:** | **T2-02** | **P0 (Nghiêm trọng)** | Terminated vs Truncated | `baselines/vanilla.py:101,115,186,327`, `baselines/vanilla_masac.py:142,152` | `GPUHybridReplayBuffer`, `VanillaMATD3`, và `VanillaMASAC` dùng `dones` thay vì `terminated` trong `1.0 - dones`, vô tình triệt tiêu giá trị bootstrap tại các bước cắt hết thời gian (time-limit truncation), vi phạm FlashSAC và Pardo et al. (2018). | `CONSENSUS_CONFIRMED` |

### T2-03 — `PARTIAL_CPU_VERIFIED_OPEN` (phán quyết gốc `CONSENSUS_CONFIRMED`)

**Nguyên nhân:** Legacy core 2/3D action và D=7 trái với Neighbor82 C4/C5 D8, kênh fixed không khớp critic.

**Đã sửa/test CPU:** Canonical Neighbor82ActionAdapter hỗ trợ C4/C5 D8, dead RF=-1, fixed_hello/fixed_data, cap 100mW; MASAC bỏ entropy fixed head; RED->GREEN.

**Còn thiếu / không sửa / không áp dụng bởi:** Fixed-head actor MLP vẫn sinh raw logits cho tọa độ fixed (không gradient) thay vì lược tham số; các core legacy 2/3D chưa đổi và GPU chưa đo.

**Bằng chứng:** `audit/track2/RED_FIXED_HEAD_ENTROPY_CPU.log`, `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/GREEN_STAGE2_ALGO_CPU.log`.

**Dòng gốc 2+1 nguyên văn:** | **T2-03** | **P0 (Nghiêm trọng)** | Neighbor82 Hybrid ABI | `core/action_utils.py:21-38`, `matd3/learner.py:39,115,164,190`, `masac/learner.py:38,99,126` | `canonical_continuous()` và `joint_action()` chỉ coi chiều cuối `continuous[..., -1:]` là công suất RF (giả định `cont_dim ∈ {2, 3}`), `destinations = n + 1 = 7` (Neighbor82 cần `D = 8`: `0=SILENT, 1..6=UAV0..5, 7=GCS`). Gây lỗi nghiêm trọng cho Neighbor82 4D/5D (`[ax, ay, p_hello, p_data, (p_ack)]`) khi gán 0 cho `p_hello`/`p_data` của UAV chết thay vì $P_{\min} = -1$. | `CONSENSUS_CONFIRMED` |

### T2-04 — `CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED` (phán quyết gốc `CONSENSUS_CONFIRMED`)

**Nguyên nhân:** Các actor legacy trừ HybridMATD3V344 thiếu projection XY disk, critic học action ngoài khả thi.

**Đã sửa/test CPU:** MATD3 canonical project_xy=True khả vi; MASAC giữ TanhNormal không projection để tránh Jacobian suy biến; World áp ràng buộc vận động.

**Còn thiếu / không sửa / không áp dụng bởi:** Khác biệt support MASAC/XY world đang là tradeoff nghiên cứu; chưa chứng minh density policy thực thi sau projection.

**Bằng chứng:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`.

**Dòng gốc 2+1 nguyên văn:** | **T2-04** | **P0 (Nghiêm trọng)** | Lệch Vật Lý XY Disk | `matd3/learner.py`, `masac/learner.py`, `baselines/vanilla.py`, `baselines/vanilla_masac.py`, `baselines/canonical_continuous.py`, `baselines/benchmarl_matd3_reference.py` | Thiếu phép chiếu đĩa đơn vị $a_{xy} / \max(1, \|a_{xy}\|_2)$ ở tất cả các learner ngoại trừ `HybridMATD3V344` (`hybrid_matd3_v344.py:118-128`). Trong khi Warp thực thi gia tốc trên đĩa đơn vị, các critic này huấn luyện trên hình vuông $[-1, 1]^2$ (góc có chuẩn $\sqrt{2}$). *(Lưu ý: cần xử lý khác nhau giữa MATD3 và MASAC — xem Mục 2).* | `CONSENSUS_CONFIRMED` |

### T2-05 — `CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED` (phán quyết gốc `CONSENSUS_CONFIRMED`)

**Nguyên nhân:** MASAC canonical_continuous trước đây chỉ trừ entropy của một UAV dù Q thưởng nhóm.

**Đã sửa/test CPU:** MASAC canonical dùng team_next_ent.sum(-1) qua toàn UAV sống, target critic kiểm thử bằng oracle số độc lập.

**Còn thiếu / không sửa / không áp dụng bởi:** Legacy canonical_continuous.py chưa rewrite.

**Bằng chứng:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`.

**Dòng gốc 2+1 nguyên văn:** | **T2-05** | **P0 (Nghiêm trọng)** | Lỗi Toán Học MASAC | `baselines/canonical_continuous.py:413` | `CanonicalContinuousMASAC` dùng phần thưởng nhóm chung `rew` nhưng soft Bellman target chỉ trừ entropy của riêng agent `i` (`tq - alpha[i] * next_logps[i]`) thay vì tổng $\sum_{j=1}^N m'_j \alpha_j \log \pi_j$, làm thiếu hụt trọng số entropy $N=6$ lần và khiến $N$ critic bất nhất. | `CONSENSUS_CONFIRMED` |

### T2-06 — `PARTIAL_CPU_VERIFIED_OPEN` (phán quyết gốc `CONSENSUS_CONFIRMED`)

**Nguyên nhân:** Legacy V344 nhiều boolean/float/.numpy GPU sync, 12 Adam, CPU replay; Track3 mới không chứng minh zero-sync toàn hệ.

**Đã sửa/test CPU:** Có canonical Torch-first World/replay, tensor-only masks và optimizer tự viết FP32, no host sync trong masked step API.

**Còn thiếu / không sửa / không áp dụng bởi:** Optimizer mới không còn fused Adam (chi phí CUDA chưa đo); toàn bộ Warp/World CUDA sync/throughput vẫn chưa audit bằng GPU profiler.

**Bằng chứng:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track3/FP32_1024_1M_2048_Q200_LAYOUT_BUDGET.json`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`.

**Dòng gốc 2+1 nguyên văn:** | **T2-06** | **P0 (Nghiêm trọng)** | Đồng Bộ GPU→CPU & Thông Lượng | `baselines/hybrid_matd3_v344.py:107-347`, `core/masked_adam_v383.py:30,44`, `core/optimization.py:49-59,71,96-97,107,115`, `core/one_hop_replay_v383.py:15,27,29,46`, `core/parallel_critics.py:19-20` | **>70 điểm đồng bộ chặn GPU→CPU mỗi bước `update()`** ở `HybridMATD3V344` (`_as_obs`, `_validated`, `isfinite`, `float()`, `any()`); vòng lặp Python `for i in range(6)` tuần tự; 12 bộ `Adam` không fused; vòng lặp Polyak từng tham số; `MaskedAdamV383` dùng `bool(mask.any())` chặn GPU và ép kiểu `torch.float64` (tốc độ 1/32 trên T4); `JointTensorReplayV383` nằm cứng trên CPU (`device='cpu'`, 6 lệnh `isfinite`, `rng.choice(..., replace=False)`); `parallel_critics.py` gọi `torch.stack` lại toàn bộ tham số mỗi lần forward. | `CONSENSUS_CONFIRMED` |

### T2-07 — `PARTIAL_CPU_VERIFIED_OPEN` (phán quyết gốc `CONSENSUS_CONFIRMED`)

**Nguyên nhân:** Dead-agent actor loss=0 không bảo đảm Adam state/momentum không làm trôi tham số, hardcode ref 6x95.

**Đã sửa/test CPU:** Test warm momentum cho independent/shared actor; ZeroDriftMaskedAdamFP32 mask theo UAV ngăn drift tham số + optimizer state.

**Còn thiếu / không sửa / không áp dụng bởi:** Legacy benchmarl_matd3_reference.py chưa sửa; canonical mặc định 6x90 cho Neighbor82, GPU benchmark chưa đo.

**Bằng chứng:** `audit/track2/RED_ALGO_MOMENTUM_FP32_ABI_CPU.log`, `audit/track2/GREEN_STAGE2_ALGO_CPU.log`, `audit/track2/RED_CTDE_MATH_ORACLES_CPU.log`.

**Dòng gốc 2+1 nguyên văn:** | **T2-07** | **P1 (Cao)** | Alive-Masking & Hardcoded ABI | `baselines/benchmarl_matd3_reference.py:33,45-49,176-188` | `actor_loss = -q1(q_input).mean()` và `actor_pre_tanh_regularization * z.square().mean()` (mặc định `1e-3`) không che mặt nạ UAV chết; `opt.step()` vẫn chạy dù agent chết cả batch (trôi momentum Adam). Khóa cứng `N=6, obs_dim=95, act_dim=2` và `compact_3` (`event_driven_comm_action_torch`). | `CONSENSUS_CONFIRMED` |

### T2-08 — `CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED` (phán quyết gốc `CONSENSUS_CONFIRMED`)

**Nguyên nhân:** Legacy target rời rạc bơm Gumbel noise, double log_softmax clamp làm gradient thiếu ổn định.

**Đã sửa/test CPU:** Canonical MATD3 target deterministic valid-masked argmax, only continuous Gaussian smoothing; ST masked Gumbel dùng trong actor.

**Còn thiếu / không sửa / không áp dụng bởi:** Legacy matd3/learner.py vẫn nguyên vẹn làm đối chứng, chưa chạy upstream packet-scale differential.

**Bằng chứng:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`.

**Dòng gốc 2+1 nguyên văn:** | **T2-08** | **P1 (Cao)** | Sai Lệch TD3 Target & Double-Log | `matd3/learner.py:100-107,160,169`, `core/models.py:139` | `target_actions()` dùng ST-Gumbel-Softmax ngẫu nhiên (`tau=1.0`) trên nhánh rời rạc thay vì `argmax` tất định có mặt nạ, bơm phương sai định tuyến lớn vào Bellman target. `_relaxed_destination()` chạy chuỗi `log_softmax → exp → clamp_min(1e-12) → log → masked_fill(probs==0, -1e9) → gumbel_softmax`, gây mất gradient dưới `1e-12`, nguy cơ che nhầm tuyến hợp lệ khi underflow, và cộng nhiễu Gumbel *sau* khi điền `-1e9`. | `CONSENSUS_CONFIRMED` |

### T2-09 — `CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED` (phán quyết gốc `CONSENSUS_CONFIRMED`)

**Nguyên nhân:** Vanilla GPUHybridReplay dùng FP16 và sao chép obs/state, double storage và host validation.

**Đã sửa/test CPU:** Track3 GpuRingReplayFP32 fail closed FP16, không lưu state full duplicate, 1,000,448 slot có frontier pending_next; strict FP32 tests.

**Còn thiếu / không sửa / không áp dụng bởi:** Vanilla FP16 experiment giữ nguyên, full GPU memory/OOM chưa đo; boundary F có tỷ lệ invalid khi churn quá F.

**Bằng chứng:** `audit/track3/RED_REFERENCE_REPLAY_CPU.log`, `audit/track3/GREEN_REPLAY_STAGE1_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`.

**Dòng gốc 2+1 nguyên văn:** | **T2-09** | **P1 (Cao)** | Độ Chính Xác FP16 & VRAM | `baselines/vanilla.py:94-103,123-131` | `GPUHybridReplayBuffer` lượng tử hóa `obs, next_obs, state, next_state` sang FP16 (mất độ chính xác ~3 chữ số thập phân, vi phạm tiêu chuẩn baseline FP32), nhân đôi VRAM do lưu trùng `state = obs.flatten(1)`, và chạy **12 lệnh đồng bộ `isfinite`/giới hạn** trong `add_batch()`. | `CONSENSUS_CONFIRMED` |

### T2-10 — `CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED` (phán quyết gốc `CONSENSUS_CONFIRMED`)

**Nguyên nhân:** Legacy alpha_d đếm cả state chỉ một lựa chọn SILENT, làm loãng gradient.

**Đã sửa/test CPU:** MASAC canonical dùng multi_opt=alive & valid_count>1 cho cnt và gradient; 10 bước warm momentum + 5 bước multi_opt rỗng không đổi alpha optimizer state.

**Còn thiếu / không sửa / không áp dụng bởi:** Legacy masac/learner.py không migrate; CUDA graph/compile chưa nghiệm thu.

**Bằng chứng:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`.

**Dòng gốc 2+1 nguyên văn:** | **T2-10** | **P1 (Cao)** | Pha Loãng Alpha Rời Rạc | `masac/learner.py:382,385-387,419-424` | Khi `mask_aware_discrete_entropy_target=True`, `hd` và `target_d` chia cho `count = active.sum()` bao gồm cả trạng thái chỉ có 1 lựa chọn (`SILENT`, `valid_count == 1`). Khi đa số bước chỉ có 1 lựa chọn, gradient `alpha_d` bị pha loãng gấp nhiều lần trong khi bộ đếm Adam vẫn tăng. | `CONSENSUS_CONFIRMED` |

### T2-11 — `CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED` (phán quyết gốc `CONSENSUS_CONFIRMED`)

**Nguyên nhân:** Legacy LOG_STD_MIN -20 gây near-zero sigma/numeric instability.

**Đã sửa/test CPU:** Canonical MASAC clamp [-5,+2] với stable tanh log-Jacobian; kiểm thử dữ liệu extreme và FP32.

**Còn thiếu / không sửa / không áp dụng bởi:** Legacy -20 config chưa đổi để giữ benchmark cũ; không có full-run numerical stability trên T4.

**Bằng chứng:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`.

**Dòng gốc 2+1 nguyên văn:** | **T2-11** | **P1 (Cao)** | Ổn Định Số Học (`LOG_STD_MIN`) | `core/models.py:10`, `baselines/canonical_continuous.py:362` | `LOG_STD_MIN = -20.0` cho phép $\sigma \approx 2\times 10^{-9}$, gây bùng nổ đột biến `log_prob` và mất ổn định `alpha` (chuẩn BenchMARL / FlashSAC / `vanilla_masac.py:35` là `[-5.0, 2.0]`). | `CONSENSUS_CONFIRMED` |

### T2-12 — `PARTIAL_CPU_VERIFIED_OPEN` (phán quyết gốc `CONSENSUS_CONFIRMED`)

**Nguyên nhân:** Legacy MASAC critic mở rộng N*K, double actor-forward chi phí lớn.

**Đã sửa/test CPU:** Canonical MASAC dùng một lần actor forward, ST-Gumbel 8-way và 1 critic forward shared; independent dùng N bmm counterfactual.

**Còn thiếu / không sửa / không áp dụng bởi:** Chưa triển khai exact enumeration hybrid SAC tùy chọn; không chứng minh speed/FP32 CUDA kernel parity với upstream.

**Bằng chứng:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`.

**Dòng gốc 2+1 nguyên văn:** | **T2-12** | **P1 (Cao)** | Bùng Nổ $N \times K$ & Lấy Mẫu Kép | `masac/learner.py:159-241,337,348-355` | Liệt kê vét cạn toàn bộ $K$ đích cho cả $N$ agent tạo tensor `(N, B, K, N, A)` = $48 \cdot B$ hàng critic mỗi bước. Đồng thời `update_actor()` gọi `_joint_sample()` (L337) rồi lập tức lấy mẫu lại từ `self.actors` (L348–355), gấp đôi chi phí forward actor. | `CONSENSUS_CONFIRMED` |

### T2-13 — `CANONICAL_AND_LEGACY_CPU_PATCHED` (phán quyết gốc `CONSENSUS_CONFIRMED`)

**Nguyên nhân:** Active HybridMATD3V344 masked logits -1e9 trước F.gumbel_softmax; noise vẫn áp vùng cấm.

**Đã sửa/test CPU:** Sửa trực tiếp V344: cộng Gumbel rồi mask, softmax+argmax ST; 2 RED -> GREEN cùng legacy G11 regressions.

**Còn thiếu / không sửa / không áp dụng bởi:** GPU race/throughput chưa đo; no-op masks cần theo dõi all-invalid fail closed ở caller.

**Bằng chứng:** `audit/track2/RED_LEGACY_ACTIVE_HYBRID_CPU.log`, `audit/track2/GREEN_LEGACY_HYBRID_CPU.log`.

**Dòng gốc 2+1 nguyên văn:** | **T2-13** | **P1 (Cao)** | Thứ Tự Che Mặt Nạ Gumbel | `baselines/hybrid_matd3_v344.py:154-155,290-291` | Điền `-1e9` vào logits *trước* khi truyền vào `F.gumbel_softmax`, khiến nhiễu Gumbel được cộng vào cả các ô bị cấm. Chuẩn an toàn (`vanilla.py:59-66`) phải cộng nhiễu Gumbel và chia `tau` trước, sau đó mới `masked_fill(~valid, -1e9)`. | `CONSENSUS_CONFIRMED` |

### T2-14 — `CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED` (phán quyết gốc `CONSENSUS_CONFIRMED`)

**Nguyên nhân:** Vanilla entropy dùng log(clamp_min) tạo gradient rò rỉ ở vùng xác suất 0.

**Đã sửa/test CPU:** Canonical MASAC tính log_softmax+where(valid, probs*logprob,0), rời rạc gradient masked test.

**Còn thiếu / không sửa / không áp dụng bởi:** Vanilla old code nguyên vẹn; categorical entropy là Rao-Blackwell expectation, không phải sampled categorical logpi.

**Bằng chứng:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`.

**Dòng gốc 2+1 nguyên văn:** | **T2-14** | **P1 (Cao)** | Rò Rỉ Gradient Entropy Rời Rạc | `baselines/vanilla_masac.py:74-76` | `-(probs * torch.log(probs.clamp_min(1e-8))).sum(-1)` có đạo hàm $\ln(10^{-8}) = -18.42$ tại `probs = 0` thay vì 0, gây rò rỉ gradient qua softmax trên các tuyến bị che/xác suất tiệm cận 0. Phải dùng `F.log_softmax(masked_logits)` và `torch.where(valid, probs * log_probs, 0.0)`. | `CONSENSUS_CONFIRMED` |

### T2-15 — `PARTIAL_CPU_VERIFIED_OPEN` (phán quyết gốc `CONSENSUS_CONFIRMED`)

**Nguyên nhân:** Legacy actor encoder forward lặp, gradient clipping global ảnh hưởng chéo khi N critic.

**Đã sửa/test CPU:** Canonical bmm independent, clipping theo UAV; CPU CTDE frozen/independent tests và gradients dead validated.

**Còn thiếu / không sửa / không áp dụng bởi:** Legacy matd3/learner.py & masac/learner.py còn lặp; new zero-drift optimizer có các Python ops/parameter, CUDA speed chưa đánh giá.

**Bằng chứng:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`.

**Dòng gốc 2+1 nguyên văn:** | **T2-15** | **P2 (Trung bình)** | Lặp Forward Actor & Pha Loãng Clip | `matd3/learner.py:79,271-281,300-312,345-348,417`, `masac/learner.py:61,306` | (1) `_actor_output_regularization`, `pre_tanh_penalty`, và `_actor_output_diagnostics` chạy lại toàn bộ encoder actor nhiều lần; (2) dùng 1 `critic_optimizer` chung với `grad_clip_mode="global"` cho $N$ critic độc lập làm thu nhỏ ngưỡng clip hiệu dụng theo $1/\sqrt{N}$ và gây ảnh hưởng chéo giữa các UAV. | `CONSENSUS_CONFIRMED` |

### T2-16 — `CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED` (phán quyết gốc `ADJUDICATOR_CONFIRMED`)

**Nguyên nhân:** Legacy continuous MASAC actor loss dùng teammates replay cũ, lệch Q^pi.

**Đã sửa/test CPU:** Hook Q forward thật chứng minh canonical MASAC counterfactual teammates lấy từ current pi.detach(), không lấy replay; MATD3 giữ replay.

**Còn thiếu / không sửa / không áp dụng bởi:** Legacy continuous module không rewrite; cần upstream exact parity audit riêng.

**Bằng chứng:** `audit/track2/RED_CTDE_MATH_ORACLES_CPU.log`, `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`.

**Dòng gốc 2+1 nguyên văn:** | **T2-16** | Chỉ 2A | `baselines/canonical_continuous.py:436-439` | `CanonicalContinuousMASAC.update()` dùng hành động đồng đội cũ từ replay (`joint_i = act_cont.clone()`) trong cập nhật actor thay vì hành động lấy mẫu từ chính sách hiện tại $\pi_{-i}(\cdot\|o_{-i})$, gây lệch off-policy so với soft Bellman target (L406 dùng `next_acts` từ chính sách hiện tại) và sai khác BenchMARL `Masac`. | `ADJUDICATOR_CONFIRMED` |

### T2-17 — `CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED` (phán quyết gốc `ADJUDICATOR_CONFIRMED`)

**Nguyên nhân:** Legacy log_alpha unclamped, có thể overflow hoặc giảm về 0 khi log_std quá thấp.

**Đã sửa/test CPU:** Canonical BranchlessMaskedAdamFP32 kẹp [-10,2], log_std[-5,2], numerical and drift tests.

**Còn thiếu / không sửa / không áp dụng bởi:** Legacy original vẫn không clamp; optimizer code mới CUDA unverified.

**Bằng chứng:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`.

**Dòng gốc 2+1 nguyên văn:** | **T2-17** | Chỉ 2A | `baselines/canonical_continuous.py:304,451-458` | `self.log_alpha` hoàn toàn không được kẹp (`clamp_`) trong suốt quá trình huấn luyện; kết hợp với `LOG_STD_MIN = -20.0` (L362) dễ gây tràn `inf`/`0.0`. | `ADJUDICATOR_CONFIRMED` |

### T2-18 — `CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED` (phán quyết gốc `ADJUDICATOR_CONFIRMED`)

**Nguyên nhân:** Legacy critic requires_grad(False) không try/finally khi actor loss throws.

**Đã sửa/test CPU:** Canonical MATD3/MASAC dùng try...finally restore; 4 mode CPU test asserts requires_grad True after updates.

**Còn thiếu / không sửa / không áp dụng bởi:** Exception path injected test chưa phủ hết runtime lỗi CUDA; legacy modules chưa sửa.

**Bằng chứng:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`.

**Dòng gốc 2+1 nguyên văn:** | **T2-18** | Chỉ 2A | `baselines/canonical_continuous.py:251-261,433-447` (và `vanilla.py:339-350`, `vanilla_masac.py:162-176`) | Không bọc `critic.requires_grad_(False)` trong khối `try...finally`. Nếu xảy ra ngoại lệ khi backward actor, tham số critic bị đóng băng vĩnh viễn. | `ADJUDICATOR_CONFIRMED` |

### T2-19 — `PARTIAL_CPU_VERIFIED_OPEN` (phán quyết gốc `ADJUDICATOR_CONFIRMED`)

**Nguyên nhân:** Legacy MATD3 target critic EMA skip nếu actor skipped dù critic updated.

**Đã sửa/test CPU:** Canonical MATD3 cập nhật target theo delay nhưng target critic có mask valid sample; test critic target không drift khi replay invalid.

**Còn thiếu / không sửa / không áp dụng bởi:** T2-19 yêu cầu policy-delay / actor-skip independence theo upstream còn có xung đột với target actor; chưa chứng minh đầy đủ mọi trường hợp actor-only skip; legacy matd3/learner.py chưa sửa.

**Bằng chứng:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/RED_CTDE_MATH_ORACLES_CPU.log`.

**Dòng gốc 2+1 nguyên văn:** | **T2-19** | Chỉ 2A | `matd3/learner.py:467-471` | `if self.actor_updates != actor_before: self.update_targets()` bỏ qua luôn việc cập nhật `target_critics` khi `update_actor` bị skip (batch toàn UAV chết ở L319 hoặc tràn FP16 ở L399), dù `critics` đã cập nhật. | `ADJUDICATOR_CONFIRMED` |

### T2-20 — `CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED` (phán quyết gốc `ADJUDICATOR_CONFIRMED`)

**Nguyên nhân:** Legacy MASAC independent tính team entropy giống nhau N lần trong Python loop.

**Đã sửa/test CPU:** Canonical precompute team_next_ent 1 lần, broadcast vào N-Q targets; oracle 2 UAV alive xác nhận.

**Còn thiếu / không sửa / không áp dụng bởi:** Legacy masac/learner.py vẫn Python loop.

**Bằng chứng:** `audit/track2/RED_CTDE_MATH_ORACLES_CPU.log`, `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`.

**Dòng gốc 2+1 nguyên văn:** | **T2-20** | Chỉ 2A | `masac/learner.py:278-288` | Khi `share_critic_parameters=False`, `entropy_bonus` (giống hệt nhau cho mọi critic) bị tính lặp lại $N=6$ lần bên trong vòng lặp `for i, critic in enumerate(self.target_critics)`. | `ADJUDICATOR_CONFIRMED` |

### T2-21 — `REJECTED_NO_CODE_CHANGE` (phán quyết gốc `REJECTED`)

**Nguyên nhân:** Đề xuất 2A coi soft critic target update sau actor skip là lỗi, trái cơ chế SAC.

**Đã sửa/test CPU:** Từ chối sửa logic: MASAC target_critic tracking online critics sau critic update là đúng; canonical target critic update mask valid critic, không phụ thuộc actor optimization.

**Còn thiếu / không sửa / không áp dụng bởi:** REJECTED theo adjudicator gốc; không được tính là lỗi chưa sửa.

**Bằng chứng:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`.

**Dòng gốc 2+1 nguyên văn:** | **T2-21** | Chỉ 2A | `masac/learner.py:466-471` | **Phản bác nhận định của 2A** rằng `update_targets()` chạy vô điều kiện khi `update_actor` return sớm là lỗi: dòng 468 đã kiểm tra `if self.updates == before: return critic`. Trong SAC, `target_critics` chỉ bám theo `critics` (không có `target_actors`), nên khi `critics` đã cập nhật (`self.updates != before`), việc cập nhật `target_critics` kể cả khi `update_actor` bỏ qua là **đúng về mặt thuật toán**. | `REJECTED` |

### T2-22 — `CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED` (phán quyết gốc `ADJUDICATOR_CONFIRMED`)

**Nguyên nhân:** Legacy entropy telemetry average bao gồm dead UAV làm loãng thống kê.

**Đã sửa/test CPU:** Canonical MASAC entitlement entropy_c/d numerator/denominator theo alive/multi_opt và valid sample; 4-mode CPU checks.

**Còn thiếu / không sửa / không áp dụng bởi:** Telemetry cũ ở masac/learner.py chưa sửa; metric riêng có thể khác do mẫu không hợp lệ.

**Bằng chứng:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`.

**Dòng gốc 2+1 nguyên văn:** | **T2-22** | Chỉ 2A | `masac/learner.py:454-456` | Telemetry `hc.mean()`, `hd.mean()`, `tc.mean()` tính trung bình trên cả $N$ agent bao gồm cả agent chết hoàn toàn (có giá trị `0.0`), làm lệch chỉ số theo dõi entropy (trái với `actor_loss` ở L453 đã lọc `[active_mask.any(0)]`). | `ADJUDICATOR_CONFIRMED` |

### T2-23 — `CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED` (phán quyết gốc `ADJUDICATOR_CONFIRMED`)

**Nguyên nhân:** Legacy masked logp dựa vào probs==0 do exp underflow chứ không che bằng valid mask.

**Đã sửa/test CPU:** Canonical `where(valid_disc, probs*log_probs, 0)` rõ ràng và independent test gradient invalid logits zero.

**Còn thiếu / không sửa / không áp dụng bởi:** Legacy masac/learner.py chưa sửa; numeric GPU edge case chưa profiler.

**Bằng chứng:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`.

**Dòng gốc 2+1 nguyên văn:** | **T2-23** | Chỉ 2A | `masac/learner.py:97` | `logs = logs.masked_fill(probs == 0, 0)` phụ thuộc vào việc `exp(-3.4e38) == 0` thay vì che tường minh bằng `~mask`. | `ADJUDICATOR_CONFIRMED` |

### T2-24 — `CANONICAL_AND_LEGACY_CPU_PATCHED` (phán quyết gốc `ADJUDICATOR_CONFIRMED`)

**Nguyên nhân:** Active V344 constructor gọi torch.manual_seed toàn cục, phá seed state của caller.

**Đã sửa/test CPU:** Sửa trực tiếp V344 torch.random.fork_rng(...) giữ seeded deterministic initialization mà không đổi global RNG; 2 RED->GREEN.

**Còn thiếu / không sửa / không áp dụng bởi:** CUDA selected-device RNG fork path chưa test GPU, CPU caller RNG passed.

**Bằng chứng:** `audit/track2/RED_LEGACY_ACTIVE_HYBRID_CPU.log`, `audit/track2/GREEN_LEGACY_HYBRID_CPU.log`.

**Dòng gốc 2+1 nguyên văn:** | **T2-24** | Chỉ 2A | `baselines/hybrid_matd3_v344.py:93` | `torch.manual_seed(seed)` trong `__init__` làm thay đổi trạng thái RNG toàn cục của PyTorch mà không dùng `fork_rng`. | `ADJUDICATOR_CONFIRMED` |

### T2-25 — `CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED` (phán quyết gốc `ADJUDICATOR_CONFIRMED`)

**Nguyên nhân:** Legacy MATD3 và MASAC khác hệ số 0.5 trong twin-Q critic MSE.

**Đã sửa/test CPU:** Canonical MATD3/MASAC dùng MSE1+MSE2, masked sample denominator chuẩn hóa; 4-mode updates CPU passed.

**Còn thiếu / không sửa / không áp dụng bởi:** Legacy masac/learner.py giữ historical 0.5 scale để phân biệt baseline cũ.

**Bằng chứng:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`.

**Dòng gốc 2+1 nguyên văn:** | **T2-25** | 2A & 2B (tệp khác nhau) | `matd3/learner.py:274` vs `masac/learner.py:299`; `canonical_continuous.py:232` vs `416`; `vanilla_masac.py:155` | Bất nhất hệ số `2×` ở hàm mất mát critic: `matd3/learner.py`, `vanilla.py`, `vanilla_masac.py`, `CanonicalContinuousMATD3` dùng `mse1 + mse2`, còn `masac/learner.py` và `CanonicalContinuousMASAC` dùng `0.5 * (mse1 + mse2)`. Cần thống nhất 1 chuẩn duy nhất (`mse1 + mse2`) để so sánh công bằng cùng learning rate. | `ADJUDICATOR_CONFIRMED` |

### T2-26 — `PARTIAL_CPU_VERIFIED_OPEN` (phán quyết gốc `ADJUDICATOR_CONFIRMED`)

**Nguyên nhân:** Legacy mixed-precision FP16 sync + replay fancy-indexing and state duplicates.

**Đã sửa/test CPU:** Canonical Track3 GpuRingReplayFP32 T×E time slice, sample FP32, no duplicated flatten state, strict dtype reject; CPU exact memory oracle.

**Còn thiếu / không sửa / không áp dụng bởi:** Legacy core/replay.py and precision.py không bị xóa/sửa; GPU performance memory real not measured.

**Bằng chứng:** `audit/track3/FP32_1024_1M_2048_Q200_LAYOUT_BUDGET.json`, `audit/track3/GREEN_REPLAY_STAGE1_CPU.log`.

**Dòng gốc 2+1 nguyên văn:** | **T2-26** | Chỉ 2A | `core/precision.py:95,128,142`; `core/replay.py:85-88` | `MixedPrecision` dùng `cache_enabled=False` và 2 lệnh đồng bộ `torch.isfinite().all()` mỗi bước FP16; `TensorReplayBuffer.add_batch()` dùng fancy-indexing scatter `self.data[name][indices] = tensor` thay vì slice liên tục và lưu trùng 4 tensor `obs/next_obs/state/next_state`. | `ADJUDICATOR_CONFIRMED` |

### T2-27 — `PARTIAL_CPU_VERIFIED_OPEN` (phán quyết gốc `ADJUDICATOR_CONFIRMED`)

**Nguyên nhân:** Legacy sparse independent critic ngoại lệ online Q khiến backprop N*K.

**Đã sửa/test CPU:** Canonical MASAC ST-Gumbel vectorized counterfactual N, no K enumeration; test Q input actor teammates correct.

**Còn thiếu / không sửa / không áp dụng bởi:** Exact `K` enumeration option của đặc tả chưa triển khai, không kết luận parity với BenchMARL exact distribution.

**Bằng chứng:** `audit/track2/RED_CTDE_MATH_ORACLES_CPU.log`, `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`.

**Dòng gốc 2+1 nguyên văn:** | **T2-27** | Chỉ 2B | `masac/learner.py:198-199` | Tối ưu thưa `shared_critic_mode == "valid_routes"` loại trừ tường minh critic online (`and critic is not self.critics[0]`), khiến `update_actor` luôn phải chịu toàn bộ chi phí backward $N \cdot B \cdot K = 48 \cdot B$. | `ADJUDICATOR_CONFIRMED` |

### T2-28 — `CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED` (phán quyết gốc `ADJUDICATOR_CONFIRMED`)

**Nguyên nhân:** Legacy alpha_d optimizer Adam cập nhật momentum dù all single-option states.

**Đã sửa/test CPU:** Canonical BranchlessMaskedAdamFP32 no drift in log_alpha_d,m,v,step after warmed momentum; CPU 4-mode test.

**Còn thiếu / không sửa / không áp dụng bởi:** VanillaMASAC old path unchanged; CUDA speed/check still pending.

**Bằng chứng:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`.

**Dòng gốc 2+1 nguyên văn:** | **T2-28** | Chỉ 2B | `baselines/vanilla_masac.py:182-188` | Khi `multi_opt.sum() == 0`, `alpha_d_loss = 0` (`grad = 0`) nhưng `self.alpha_opt.step()` (Adam thường) vẫn chạy và đẩy `log_alpha_d` trôi theo momentum cũ đã lưu. | `ADJUDICATOR_CONFIRMED` |

### T2-29 — `PARTIAL_CPU_VERIFIED_OPEN` (phán quyết gốc `ADJUDICATOR_CONFIRMED`)

**Nguyên nhân:** Legacy train_one_hop_power_v365.py tạo World CPU dù learner GPU, copies .numpy per step.

**Đã sửa/test CPU:** Track3 mới có WarpOneHopZeroSyncAdapter with device selectable + CPU World real smoke MATD3/MASAC, auto-reset, shared stream prototype.

**Còn thiếu / không sửa / không áp dụng bởi:** Old trainer V365 remains CPU; new CUDA pipeline never run because Sandbox no NVIDIA driver; no full zero-sync proof.

**Bằng chứng:** `audit/track2/REAL_NEIGHBOR82_matd3_MASKED_OPTIMIZER_CPU_SMOKE.log`, `audit/track2/REAL_NEIGHBOR82_masac_MASKED_OPTIMIZER_CPU_SMOKE.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`.

**Dòng gốc 2+1 nguyên văn:** | **T2-29** | Chỉ 2B | `scripts/gpu/train_one_hop_power_v365.py:158-168,254-463` | Trainer hiện hành gọi `make_one_hop_world_v365(...)` không truyền `device='cuda:0'` (chạy Warp trên CPU dù learner ở GPU), thực hiện ~15 lệnh `.numpy()`/`.cpu()` mỗi bước môi trường. Điểm tốt cần giữ: **đã tách đúng `terminated` (L416, lưu vào replay ở L420) khỏi `done` (L417, dùng cho `auto_reset_gpu()` ở L456-460)**. | `ADJUDICATOR_CONFIRMED` |

### T2-30 — `CANONICAL_CPU_VERIFIED_LEGACY_UNCHANGED` (phán quyết gốc `ADJUDICATOR_CONFIRMED`)

**Nguyên nhân:** Vanilla MATD3/MASAC chỉ shared actor, lưu one-hot và mask/replay duplicated, không checkpoint optimizer.

**Đã sửa/test CPU:** Canonical supports shared/independent actor & critic, uint8 replay route, module save/load optimizer, Track3 ring store mask derived.

**Còn thiếu / không sửa / không áp dụng bởi:** Vanilla original remains limited; exact full-world resume not supported.

**Bằng chứng:** `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`, `audit/track2/FINAL_TRACK1_TRACK2_TRACK3_SELECTED_CPU_REGRESSIONS.log`.

**Dòng gốc 2+1 nguyên văn:** | **T2-30** | Chỉ 2B | `baselines/vanilla.py:99,102,251,270`, `baselines/vanilla_masac.py:80,101` | `VanillaMATD3` / `VanillaMASAC` chỉ hỗ trợ `share_param=True` (không chạy được CTDE độc lập), đặt mặc định `grad_clip_norm=0.5`, lưu `act_disc` dạng FP32 one-hot thay vì chỉ số `uint8`, lưu trùng `mask = obs[..., -D:]`, không kế thừa `nn.Module` và không có `save()`/`load()`. | `ADJUDICATOR_CONFIRMED` |

### T2-31 — `REJECTED_NO_CODE_CHANGE` (phán quyết gốc `REJECTED`)

**Nguyên nhân:** Đề xuất 2B dùng a_replay[-i] cho MASAC independent actor, sai on-policy Q^pi teammates.

**Đã sửa/test CPU:** Không áp dụng: MASAC teammates=current policy detached, MATD3 teammates=replay, hook Q inputs CPU chứng minh.

**Còn thiếu / không sửa / không áp dụng bởi:** REJECTED theo adjudicator gốc; kiểm tra là selected tensor inputs, không chứng minh bit-exact TorchRL.

**Bằng chứng:** `audit/track2/RED_CTDE_MATH_ORACLES_CPU.log`, `audit/track2/GREEN_FIXED_HEAD_MATD3_MASAC_CPU.log`.

**Dòng gốc 2+1 nguyên văn:** | **T2-31** | Đề xuất của 2B (§4.3) | `track2_B.md:189` vs BenchMARL `Masac` & `masac/learner.py:337` | **Bác bỏ đề xuất của 2B** về việc dùng hành động đồng đội từ replay `(a_replay_{-i}, a_pi_i)` cho nhánh `share_actor=False` trong **MASAC**. Trong SAC/MASAC, hàm mềm $Q^\pi$ gắn với phân phối chính sách hiện tại $\pi$; do đó hành động đồng đội $\mathbf{a}_{-i}$ trong actor loss PHẢI là mẫu (detached) từ chính sách hiện tại $\pi_{-i}(\cdot\|\mathbf{o}_{-i})$, không phải từ replay cũ. (Ngược lại, dùng `a_replay_{-i}` là chuẩn của **MATD3** độc lập theo MADDPG Eq. 5 / Ackermann Alg. 1.) | `REJECTED` |

## 7. Các rào cản xuyên Track phải giải quyết trước khi nghiên cứu GPU và công bố

1. **Thiếu CUDA hardware/driver**. Gate phản chứng `DEFERRED_NO_CUDA` chứng minh **chưa được phép kết luận GPU PASS**, không chứng minh code GPU sai: `audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.json`. Mọi PHY/MAC event/ACK parity, Warp CUDA + Torch stream, CUDA optimizer, 2xT4 throughput vẫn hoãn.
2. **Host sync >0**: `audit/track1/NUMPY_READBACKS_NEW.log` đo 131 Warp `.numpy()` calls qua 2 vector steps CPU (kể cả setup/summaries); chưa chứng minh zero-sync GPU. Cần profiler trên T4 và smoke/long-run.
3. **Cùng mã 2 pipeline khác nhau**: `scripts/gpu/train_one_hop_power_v365.py` vẫn dùng `HybridMATD3V344` trên CPU; `baselines_clean/fast_train_eval_2xt4.py` dùng canonical MATD3/MASAC. Tránh gọi mọi đường trainer là đã migrate.
4. **Thận trọng với optimizer mới**: `baselines_clean/zero_drift_adam_fp32.py` có state mask đúng CPU so oracle nhưng hiện là custom tensor ops, **không fused**. Cần benchmark để tránh GPU slowdown. Checkpoint Adam kiểu scalar cũ không tự động tương thích với per-agent step vector.
5. **VRAM E1024/1M batch2048 chưa đo trên T4**. Theo báo cáo Track3: replay 2.186958GiB, radio SoA 1.438845GiB, tổng 3.625803GiB trước buffers/runtime overhead, cộng preflight dự phòng 3GiB; chưa kiểm chứng OOM trên GPU thật.
6. **Full training resume chưa chính xác**: checkpoint lưu model/optimizer nhưng World, ring replay, RNG không cùng snapshot; `exact_resume_supported=False`, do đó không hứa kết quả tiếp tục giống byte.
7. **PDR học thật chưa nghiệm thu**: 24/24 controlled stationary packets là baseline network, không phải PDR actor MATD3/MASAC sau train. Cần held-out evaluation có learning.
8. **Giới hạn kịch bản cố định**: 6 UAV, 7 radio, 20x20 DS, 1000m, dt1s, 15 target. Mở biến thành 8 UAV/dt khác đòi refactor ABI/checkpoint/observable/paper, không thay số đơn lẻ.
9. **Legacy V386 historical failure**: `audit/track1/SECONDARY_WIDE_CPU_AFTER_EPISODE_FIX.log` chứa thất bại UQ8.8 `ds_aoi_eta=0` bị config từ chối; Track1 selected 424 pass và Track2 selected 501 pass không phải full test suite.
10. **No bitwise scientific upstream parity**: UavNetSim pinned `c2703f24...` kèm code, BenchMARL/FastTD3/FlashSAC là tham khảo, chưa có GPU run hoặc proof math/source toàn phần. DSDV chỉ so legacy; Neighbor82 đang production.

## 8. Lưu vết/khôi phục từng bước

- `audit/domain1`…`audit/domain5`: original domain logs + source fix reports + original results.
- `audit/master_domains_1_to_5/MASTER_REPORT_111_FROM_DOMAIN1_TO_DOMAIN5_VI.md`: 111/111 hồ sơ lịch sử.
- `audit/track1/TRACK1_21_ADJUDICATED_REPORT_VI.md` và `TRACK1_21_STATUS_AFTER_CPU.json`: 21/21 tái thẩm định.
- `audit/track3/TRACK3_KAGGLE_2XT4_IMPLEMENTATION_EVIDENCE_VI.md`: 2×T4 pipeline + 10 giới hạn.
- `audit/track2/TRACK2_ALL_31_DETAILED_REPORT_VI.md` và `TRACK2_31_STATUS_AFTER_CPU.json`: 31/31 algorithm.
- `audit/end_to_end/ALL_163_AUDIT_RECORDS_WITH_CAUSES_AND_EVIDENCE.json` và `.csv`: 163/163 record, trạng thái, nguyên nhân, vì sao chưa sửa, log.
- `audit/end_to_end/UNIQUE_142_ISSUES_LATEST_RECORDED_STATUS.json`: 142 mã duy nhất, ưu tiên Track1 cho ID D* và Track2 cho T2*.
- `audit/end_to_end/TRACK3_10_LIMITATIONS_WITH_EVIDENCE.json`: 10 giới hạn Track3.
- `audit/end_to_end/TRACK3_14_IMPLEMENTATION_FIXES_AND_EVIDENCE.json`: 14 hàng sửa đổi Track3, RED/Green và giới hạn.
- `audit/end_to_end/VERIFY_CONSOLIDATED_ZIP.py`: xác minh source hash toàn bộ, 163/142, ZIP 111+21+31 và submodule.

## 9. Độ tin cậy bằng chứng / giới hạn hệ thống

- Mã nguồn và test đã chạy là các tệp hiện hữu trong ZIP; *CPU PASS* là kiểm tra hành vi trên CPU được chọn.
- Với 6 mã `SOURCE_REVIEW_ONLY` tại Domain, không có test log trực tiếp **tại giai đoạn đó**; nếu Track1 có log tương ứng thì được ghi rõ riêng, không sửa lại lịch sử.
- GPU driver không có là nguyên nhân khách quan **chưa thể kiểm CUDA**, nhưng không phải bằng chứng rằng lỗi CUDA không thể sửa bằng code.
- Việc chọn chưa sửa các ABI legacy/dt/grid là **quyết định giữ reproducibility/scope**, không phải khẳng định về mặt kỹ thuật bất khả thi.
- Các nhận định của 2+1 là bản nguồn do người dùng cung cấp; việc đối chiếu code/test hiện tại là tự kiểm duyệt bằng một mô hình, không phải bài phản biện độc lập đã xuất bản.
