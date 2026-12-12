# V394 — BÁO CÁO SỬA LỖI MIỀN 1 (HÌNH HỌC / RESET / ĐỘNG HỌC / AN TOÀN / NĂNG LƯỢNG)

> Đánh giá độc lập trên mã nguồn thật. Trạng thái `CPU_PASS` KHÔNG tương đương chứng nhận CUDA hoặc chứng minh an toàn vật lý tuyệt đối.

## 1. Phiên bản và bảo toàn nguồn

- Original V394 HEAD: `5c97de4ec7f81a81e069a49bffd1dca930899e6e` (working tree gốc sạch).
- Bản sửa trên Git worktree riêng: `fix/v394-domain1-cpu-20261211` tại `/home/aduy/Downloads/UAV_NETWORK_V394_D1_CPU_FIXES_20261211`.
- Không checkout, commit hoặc push nhánh gốc. Không thay đổi action/obs 90D, không chuyển Neighbor82 sang DSDV.
- Các thử nghiệm kiểm toán gốc thuộc `V394_DEEP_SCENARIO_AUDIT_AND_FIXES_20261211.zip`, xem D1_OPTIMAL_FIX_PLAN.md và ORIGINAL_AUDIT_111.csv.

## 2. Tổng kết có điều kiện

- **19/22** mục đã sửa và có kiểm thử CPU/hồi quy phù hợp; **1/22** sửa một phần; **2/22** tạm hoãn có lý do và bằng chứng.
- Một số mục có test đỏ/xanh trực tiếp; một số mục chỉ có đối chiếu đường đi mã nguồn và kiểm thử hồi quy, thể hiện minh bạch bên dưới.
- **Final targeted suite:** `347 passed, 4 skipped, 140 subtests passed`, log `FINAL_DOMAIN1_CPU_REGRESSIONS.log` (đã chạy lại sau khi bổ sung test D1-16).
- **Cross-suite:** `58 passed, 5 skipped, 24 subtests passed`, 2 FAIL xuất hiện ngay trên original V394. Log `SCENARIO_NEIGHBOR82_CROSS_REGRESSION.log` và `CROSS_REGRESSION_ORIGINAL_V394_FAILS.log`.
- Hai FAIL có sẵn: (a) test MAX/AoI yêu cầu ValueError cũ — thuộc Miền 2, (b) legacy `run_v81_real_rollout.py` dài 1125 dòng — không phải thay đổi Miền 1.
- Sandbox có Warp 1.18.0 chạy `cpu`, **không có NVIDIA CUDA driver**. Tất cả test có GPU được skip; KHÔNG tuyên bố GPU PASS.

## 3. Danh sách đủ 22 phát hiện kiểm toán, nguyên nhân, cách sửa, chứng cứ CPU

| ID | Mức | Trạng thái sau sửa | Phát hiện chính | Bằng chứng |
|---|---|---|---|---|
| **D1-01** | CRITICAL | `CPU_PASS` | No-shield bỏ qua UAV chết trong phép duyệt va chạm; không kiểm tra vật cản đứng yên. | `D1_01_BEFORE.log, D1_01_AFTER.log` |
| **D1-02** | CRITICAL | `CPU_PASS` | Preflight ước lượng không đủ TX learned, RX/listening/ACK sidecar; writeoff quên bù Kahan. | `D1_02_BEFORE.log, D1_02_AFTER.log` |
| **D1-03** | CRITICAL | `DEFERRED_GPU` | Nhiều validation cấm device CUDA ở mission_v80 và script; phụ thuộc D5 race/host-readback. | `Source review only` |
| **D1-04** | HIGH | `CPU_PASS` | obstacle3_from_world trả tensor view alias scratch Warp làm observation bước trước biến đổi. | `D1_04_BEFORE.log, D1_04_AFTER.log` |
| **D1-05** | HIGH | `CPU_PASS` | No-shield cho phép XY trôi vô hạn ngoài AoI và clamp ô border khi observation ngoài vùng. | `D1_05_BEFORE.log, D1_05_AFTER.log` |
| **D1-06** | HIGH | `CPU_PASS` | Segment sweep dựng x0 từ x_end-v*dt làm sai khi velocity reset; dấu < bỏ sót tiếp xúc biên. | `P0_MOTION_PYTEST.log, P0_MOTION_PYTEST2.log` |
| **D1-07** | HIGH | `DEFERRED_FIXED_DT` | Các hàm legacy dùng đơn vị dt=1s trực tiếp; chuyển sang dt khác sẽ sai vận tốc/phạt/thời gian. | `Source review only` |
| **D1-08** | HIGH | `CPU_PASS` | CPU scene_v240 UnboundLocalError và radius/circle_m vs grid cells sai; Warp circle bound/GCS radius sai. | `D1_08_BEFORE.log, D1_08_WARP_MANY_AFTER.log` |
| **D1-09** | HIGH | `CPU_PASS` | scene_v240 luôn sinh spawn ngẫu nhiên ngay khi uav_initialization_id=0; thiếu ep ID limit và khoảng cách FP64. | `D1_09_BEFORE.log, D1_09_AFTER.log` |
| **D1-10** | MEDIUM | `CPU_PASS` | @wp.func/@wp.kernel ở cấp module gây lỗi import khi thiếu Warp. | `D1_10_BEFORE.log, D1_10_AFTER.log` |
| **D1-11** | MEDIUM | `CPU_PASS` | disk penalty blocked world giữ giá trị cũ; UAV chết vẫn bị phạt action. | `D1_11_BEFORE.log, D1_11_AFTER2.log` |
| **D1-12** | HIGH | `CPU_PASS` | Legacy _move_v79 chạy ngay cả khi failed, phase 2 bỏ qua dead UAV có index thấp. | `D1_12_BEFORE.log, D1_12_AFTER.log` |
| **D1-13** | MEDIUM | `CPU_PASS` | AABB nở margin tạo va chạm góc giả với hình chữ nhật, CPU/GPU không thống nhất dung sai tường. | `D1_13_BEFORE.log, D1_13_WALL_AFTER.log` |
| **D1-14** | MEDIUM | `CPU_PASS` | Obstacle adapter hardcode đúng 10 buildings; circular 4th field bị hiểu sai là -hy. | `D1_14_BEFORE.log, D1_14_AFTER.log` |
| **D1-15** | MEDIUM | `CPU_PASS` | reset chọn lọc bỏ sót q_expiry; RNG legacy không advance initial draw. | `D1_15_BEFORE.log, D1_15_FULL_AFTER.log` |
| **D1-16** | MEDIUM | `CPU_PASS` | Pin về 0 giữa step làm radio chết nhưng velocity vẫn khác 0 trong state. | `D1_16_BEFORE_ORIGINAL.log, D1_16_AFTER.log` |
| **D1-17** | LOW | `CPU_PASS` | Gia tốc mover dư thừa phép tính Zeng blade/ind/par không sử dụng. | `D1_16_18_REGRESSIONS.log` |
| **D1-18** | LOW | `CPU_PASS` | CPU legacy vẫn gọi uav_step_energy_j và thao tác pin cho UAV đã chết. | `D1_16_18_REGRESSIONS.log` |
| **D1-19** | LOW | `PARTIAL_CPU_PASS` | Trọng số reward 30/20 và các hằng số Zeng hardcode thay vì params. | `D1_19_BEFORE.log, D1_19_AFTER.log` |
| **D1-20** | LOW | `CPU_PASS` | debit_battery_v388 nhận joules âm và làm tăng pin. | `D1_20_BEFORE.log, D1_20_AFTER.log` |
| **D1-21** | LOW | `CPU_PASS` | Hàm legacy commit_retirement_v252 nếu gọi sau MAC gây retirement sai thời điểm. | `D1_21_BEFORE.log, D1_21_AFTER.log` |
| **D1-22** | LOW | `CPU_PASS` | CPU unpack strict 4 cột bỏ tùy chọn cylinder 5; Shirley-Chiu near-zero vector dùng exact zero. | `D1_22_BEFORE.log, D1_22_AFTER.log` |

## 4. Diễn giải kỹ thuật từng mục (có limitations)

### D1-01 — Battery-Depleted Stationary UAVs Excluded from Collision Penalties in Zhang No-Shield Mode

- **Nguyên nhân gốc:** No-shield bỏ qua UAV chết trong phép duyệt va chạm; không kiểm tra vật cản đứng yên.
- **Bản sửa/quyết định:** Bỏ điều kiện loại UAV cạn pin trong _zhang_penalty_v284; xét dead UAV trong swept pairs.
- **Bằng chứng & giới hạn:** trước collision_count=0 dù cách 5 m; sau =1.
- **Trạng thái:** `CPU_PASS`.

### D1-02 — Energy Preflight Reserve Under-Estimates Actual Step Energy and Violates Mid-Step Exhaustion Invariant

- **Nguyên nhân gốc:** Preflight ước lượng không đủ TX learned, RX/listening/ACK sidecar; writeoff quên bù Kahan.
- **Bản sửa/quyết định:** Bổ sung bound theo công suất tối đa, RX/listen và 8 ACK sidecar, cộng margin 1e-5; bù Kahan chính xác.
- **Bằng chứng & giới hạn:** 2 ca fail->pass; đo lower bound năng lượng. Bảo thủ nên có thể retire sớm.
- **Trạng thái:** `CPU_PASS`.

### D1-03 — Hard `device != 'cpu'` Guards Block CUDA Execution for Active V394 Features

- **Nguyên nhân gốc:** Nhiều validation cấm device CUDA ở mission_v80 và script; phụ thuộc D5 race/host-readback.
- **Bản sửa/quyết định:** Cố ý CHƯA gỡ guard CPU: người dùng yêu cầu CPU ổn trước; GPU/CUDA driver không khả dụng.
- **Bằng chứng & giới hạn:** Chưa có CUDA parity, không thể gọi là fixed. Phải sửa D5 race + chạy CUDA riêng.
- **Trạng thái:** `DEFERRED_GPU`.

### D1-04 — Zero-Copy Scratch Buffer Aliasing in `obstacle3_from_world_v332` Silently Overwrites Stored Observations

- **Nguyên nhân gốc:** obstacle3_from_world trả tensor view alias scratch Warp làm observation bước trước biến đổi.
- **Bản sửa/quyết định:** Return copy=True để snapshot observation độc lập.
- **Bằng chứng & giới hạn:** quan sát cũ bị overwrite trước; test tensor immutability pass sau.
- **Trạng thái:** `CPU_PASS`.

### D1-05 — Unbounded Out-of-AoI Drift (Missing Zhang Padding Area) & False Border-Cell Aliasing in `_observe_map_v79`

- **Nguyên nhân gốc:** No-shield cho phép XY trôi vô hạn ngoài AoI và clamp ô border khi observation ngoài vùng.
- **Bản sửa/quyết định:** Thêm padding hữu hạn mặc định 200 m, clamp sau move, giữ penalty; ngoài AoI obs border=0.
- **Bằng chứng & giới hạn:** x=-300 trước giữ nguyên; sau chặn -200 m và phạt biên. Giới hạn padding là quyết định thiết kế.
- **Trạng thái:** `CPU_PASS`.

### D1-06 — Strict `<` vs Inclusive `<=` Building Boundary Mismatch & FP32 `x0 = x1 - vel * dt_s` Reconstruction Drift

- **Nguyên nhân gốc:** Segment sweep dựng x0 từ x_end-v*dt làm sai khi velocity reset; dấu < bỏ sót tiếp xúc biên.
- **Bản sửa/quyết định:** Lưu pos_prev_xy trước motion, dùng segment chính xác, check dấu <= cho tiếp xúc và dead stationary peers.
- **Bằng chứng & giới hạn:** 12 passed + 2 CUDA skipped trong nhóm motion; chưa test CUDA.
- **Trạng thái:** `CPU_PASS`.

### D1-07 — Hardcoded `dt_s = 1.0` in `_safe_xy_v79`, `_pair_safe_v79`, `_move_v79` & Seconds-vs-Ticks Mismatch in `_reward_v79` / `transition.py`

- **Nguyên nhân gốc:** Các hàm legacy dùng đơn vị dt=1s trực tiếp; chuyển sang dt khác sẽ sai vận tốc/phạt/thời gian.
- **Bản sửa/quyết định:** KHÔNG parameterize vì V394 có validation dt_s==1.0 và người dùng khóa dt=1s; cần thí nghiệm riêng để đổi.
- **Bằng chứng & giới hạn:** Source chứng minh hardcode, nhưng không phát sinh sai số dt ở baseline hiện tại; không sửa lan sang runner.
- **Trạng thái:** `DEFERRED_FIXED_DT`.

### D1-08 — Procedural Scene Generator Bugs (`scene_v240`) — CPU `UnboundLocalError` for Circles, GPU `half_len = 0.0` Off-Map/GCS-Clearance Bug, Blackout Cells-vs-Metres Mismatch, and CPU 2-Tuple Unpack Crash

- **Nguyên nhân gốc:** CPU scene_v240 UnboundLocalError và radius/circle_m vs grid cells sai; Warp circle bound/GCS radius sai.
- **Bản sửa/quyết định:** Khởi tạo hx,hy circle và chuẩn hóa bán kính; Warp sửa exclusion hình học và blackout scaling.
- **Bằng chứng & giới hạn:** CPU scene từ exception sang pass; 64 Warp CPU worlds trước vi phạm biên, sau pass.
- **Trạng thái:** `CPU_PASS`.

### D1-09 — GPU Scene Generator Ignores `uav_initialization_id == 0` Under `scene_v240 != 0`, Bypasses `e`/`ep_id` Bounds Guard, and Uses FP32 for 50 m Spawn Separation

- **Nguyên nhân gốc:** scene_v240 luôn sinh spawn ngẫu nhiên ngay khi uav_initialization_id=0; thiếu ep ID limit và khoảng cách FP64.
- **Bản sửa/quyết định:** Tách nhánh fixed/random, guard episode_id<524287 và ID world, dùng khoảng cách FP64.
- **Bằng chứng & giới hạn:** 2 regression fail->pass.
- **Trạng thái:** `CPU_PASS`.

### D1-10 — Missing `if HAS_WARP:` Guards in `propulsion_energy_v393.py`, `energy_preflight_v383.py`, and `radio_energy_v383.py`

- **Nguyên nhân gốc:** @wp.func/@wp.kernel ở cấp module gây lỗi import khi thiếu Warp.
- **Bản sửa/quyết định:** Guard HAS_WARP ở 4 module năng lượng/ACK, deferred import type và helper.
- **Bằng chứng & giới hạn:** subprocess giả lập không cài Warp trước AttributeError, sau import pass.
- **Trạng thái:** `CPU_PASS`.

### D1-11 — Stale `per_env_penalty[e]` Telemetry Leak on Blocked Environments & Dead-UAV Action Penalization in `_v215_post_reward_disk_excess_open`

- **Nguyên nhân gốc:** disk penalty blocked world giữ giá trị cũ; UAV chết vẫn bị phạt action.
- **Bản sửa/quyết định:** Gán penalty=0 khi blocked, thêm battery guard và truyền battery từ world.
- **Bằng chứng & giới hạn:** penalty cũ 9.5 trước; sau =0, UAV dead không bị tính.
- **Trạng thái:** `CPU_PASS`.

### D1-12 — `_move_v79` Missing `failed[e]` Entry Guard and Asymmetric Phase-2 Depleted-UAV Pairwise Blind Spot

- **Nguyên nhân gốc:** Legacy _move_v79 chạy ngay cả khi failed, phase 2 bỏ qua dead UAV có index thấp.
- **Bản sửa/quyết định:** Fail-fast failed[e] từ đầu; kiểm tra mọi unordered UAV pair, dead stationary.
- **Bằng chứng & giới hạn:** failed world làm đổi v_safe trước, sau không đổi; kiểm thử hồi quy passed.
- **Trạng thái:** `CPU_PASS`.

### D1-13 — Inflated-AABB vs Euclidean Corner Geometry Mismatch in Rectangular Building Safety Checks & GPU/CPU Wall-Tolerance Parity Mismatch

- **Nguyên nhân gốc:** AABB nở margin tạo va chạm góc giả với hình chữ nhật, CPU/GPU không thống nhất dung sai tường.
- **Bản sửa/quyết định:** Exact rounded rectangle segment/corner distance cho 2D CPU + Warp; thống nhất wall tolerance 1e-4m.
- **Bằng chứng & giới hạn:** góc cách 2.4m pass, 1.9m fail; 1ULP wall test pass. Chưa khẳng định 3D margin parity toàn phần.
- **Trạng thái:** `CPU_PASS`.

### D1-14 — `zhang_obstacle3_v332.py` Hardcoded `n != 10` Rejects Valid V240 15/20-Building Scenes & Unconditional `-buildings[idx, 3]` Negation

- **Nguyên nhân gốc:** Obstacle adapter hardcode đúng 10 buildings; circular 4th field bị hiểu sai là -hy.
- **Bản sửa/quyết định:** Adapter chấp nhận n>=1 và giữ 10 slots output; circle dùng khoảng cách radial thay vì rectangle.
- **Bằng chứng & giới hạn:** n=15 và circle radius test fail->pass; baseline 10 tòa nhà không đổi.
- **Trạng thái:** `CPU_PASS`.

### D1-15 — Selective Reset Leaks in `reset_world_v67` (`q_expiry` Segment 0 Unwiped; `rng` Reuses `hello_due` Draw)

- **Nguyên nhân gốc:** reset chọn lọc bỏ sót q_expiry; RNG legacy không advance initial draw.
- **Bản sửa/quyết định:** Clear q_expiry tất cả slot ở env reset; advance MAC RNG riêng legacy, giữ mode-2 Neighbor82.
- **Bằng chứng & giới hạn:** 2 ca reset/legacy RNG pass sau, non-reset env giữ nguyên.
- **Trạng thái:** `CPU_PASS`.

### D1-16 — Velocity Not Zeroed Upon Mid-Step Battery Exhaustion, Leaking Non-Zero Velocity for Dead UAVs for 1 Step

- **Nguyên nhân gốc:** Pin về 0 giữa step làm radio chết nhưng velocity vẫn khác 0 trong state.
- **Bản sửa/quyết định:** Set velocity XY=0 khi depleted cho cả Warp legacy/shield/no-shield và CPU.
- **Bằng chứng & giới hạn:** chạy cùng test trên V394 original: FAIL; nhánh patch: PASS.
- **Trạng thái:** `CPU_PASS`.

### D1-17 — Dead Steady-Level Propulsion Calculation (3 Redundant `wp.sqrt`) in `_move_nominal_force_accel_v393`

- **Nguyên nhân gốc:** Gia tốc mover dư thừa phép tính Zeng blade/ind/par không sử dụng.
- **Bản sửa/quyết định:** Bỏ các phép tính chết, giữ công suất có accel hiện có.
- **Bằng chứng & giới hạn:** kiểm tra source và hồi quy năng lượng, không có benchmark throughput định lượng.
- **Trạng thái:** `CPU_PASS`.

### D1-18 — CPU `transition.py` Continues Computing and Debiting Energy for Already-Dead UAVs

- **Nguyên nhân gốc:** CPU legacy vẫn gọi uav_step_energy_j và thao tác pin cho UAV đã chết.
- **Bản sửa/quyết định:** Skip nhánh dead trước propulsion debit, set radio và vel zero.
- **Bằng chứng & giới hạn:** kiểm tra control-flow và 16 energy regressions pass; chưa có monkeypatch call-count độc lập.
- **Trạng thái:** `CPU_PASS`.

### D1-19 — Hardcoded Zeng Propulsion Constants and Zhang Penalty Weights (`30.0`, `20.0`) Ignore Config Overrides

- **Nguyên nhân gốc:** Trọng số reward 30/20 và các hằng số Zeng hardcode thay vì params.
- **Bản sửa/quyết định:** Đã thêm zhang_omega3/zhang_omega4, wire vào cả endpoint+sweep; chưa port Zeng struct configurability.
- **Bằng chứng & giới hạn:** test override reward 45/25 PASS; hằng số Zeng ở Warp vẫn hardcode => chưa khắc phục triệt để.
- **Trạng thái:** `PARTIAL_CPU_PASS`.

### D1-20 — Unclamped Negative `joules` in `debit_battery_v388` Silently Charges Battery

- **Nguyên nhân gốc:** debit_battery_v388 nhận joules âm và làm tăng pin.
- **Bản sửa/quyết định:** Guard joules<=0.
- **Bằng chứng & giới hạn:** trước battery 100 -> 149.95; sau giữ 100.
- **Trạng thái:** `CPU_PASS`.

### D1-21 — Legacy `commit_retirement_v252` Post-MAC Retirement Hazard

- **Nguyên nhân gốc:** Hàm legacy commit_retirement_v252 nếu gọi sau MAC gây retirement sai thời điểm.
- **Bản sửa/quyết định:** Disable/fail-closed legacy API; V394 dùng snapshot_preflight_v383 + commit_retirement_v383.
- **Bằng chứng & giới hạn:** trước phát lỗi API kernel không rõ nghĩa; sau RuntimeError hướng tới API đúng.
- **Trạng thái:** `CPU_PASS`.

### D1-22 — CPU `building_segment_hits` Strict 4-Tuple Unpack & Sub-`1e-12` Shirley-Chiu Parity

- **Nguyên nhân gốc:** CPU unpack strict 4 cột bỏ tùy chọn cylinder 5; Shirley-Chiu near-zero vector dùng exact zero.
- **Bản sửa/quyết định:** Unpack b[:4], threshold norm<1e-12.
- **Bằng chứng & giới hạn:** 5 tuple trước lỗi, sau pass; near-zero được xác nhận qua source, chưa stress numeric exhaustive.
- **Trạng thái:** `CPU_PASS`.

## 5. Các mục thiết kế R1-01 đến R1-05 được giữ nguyên

- R1-01: UAV có thể hover ở v=0; mapping DS 20×20 dùng floor (không đổi).
- R1-02: phân biệt va chạm footprint XY và che khuất RF/sensor 3D; không biến blackout thành NFZ.
- R1-03: giữ legacy padding 0D để tái lập, Neighbor82 V394 dùng (1,1,1) khi không nhìn thấy building.
- R1-04: Warp compile-time 6 UAV, 7 radio, DS20×20, giữ nguyên để không đổi nền nghiên cứu.
- R1-05: reward component channel hiện hữu được tái sử dụng no-shield; không thay 8 kênh reward.

## 6. Tại sao không mở GPU hoặc bỏ fixed dt

- D1-03 GPU code guard có thật, nhưng còn liên quan race Warp, host `.numpy()` và device compatibility của D5; mở guard bây giờ không an toàn. Giữ nguyên để làm ở wave GPU sau khi CPU xanh.
- D1-07 hardcode dt=1 trong legacy kernels có thật; V394 chủ động `validate` yêu cầu dt==1 nên không là lỗi vận hành ở cấu hình chính. Parameterize cần đồng bộ PHY/MAC/tick/sensor/reward ngoài Miền 1, đã hoãn.
- D1-19 chỉ thay đổi trọng số penalty. Chưa triển khai Warp `PropulsionConfig`/Zeng parameterization toàn cục; thay vào V394 không có ablation xác minh sẽ làm lệch số liệu. Đây là **còn tồn**.

## 7. Lệnh tái lập bằng CPU

```bash
cd /home/aduy/Downloads/UAV_NETWORK_V394_D1_CPU_FIXES_20261211
export PYTHONPATH=.:src:research/zhang_xue/src
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v394_domain1_fixes.py
/home/aduy/miniconda3/bin/python audit/domain1/repro_d1_01.py
/home/aduy/miniconda3/bin/python -m pytest -q research/zhang_xue/tests
git diff --check
```

## 8. Nội dung artifact và checksum

- `PATCH_V394_D1.diff`: diff từ commit gốc sang bản sửa (không gồm file untracked, có bài test mới riêng trong ZIP).
- `RESULTS_22.csv`, `RESULTS_22.json`, `D1_OPTIMAL_FIX_PLAN_ORIGINAL.md`: tra cứu 22 bug, cách sửa và giới hạn.
- `D1_*BEFORE*.log` vs `D1_*AFTER*.log`: ca test đỏ/xanh; `FINAL_DOMAIN1_CPU_REGRESSIONS.log`: tổng nghiệm thu.
- `SCENARIO_NEIGHBOR82_CROSS_REGRESSION.log`, `CROSS_REGRESSION_ORIGINAL_V394_FAILS.log`: phân biệt hồi quy thật và fail tồn tại sẵn.
- Full-source ZIP chứa tracked source từ V394 + thay đổi của Miền 1 + submodule UavNetSim, unit tests và audit. Không đóng gói checkpoint/model/log runtime ngoài audit.

## 9. Việc còn lại trước khi có thể tuyên bố V394 hoàn thiện toàn kịch bản

- Hoàn thiện Warp Zeng config (D1-19), test GPU riêng cho D1-03 và race D5 (chưa làm).
- Nếu có yêu cầu dt !=1: cần thiết kế phiên bản thí nghiệm mới (D1-07), giữ V394 baseline nguyên.
- D1-02: thử over-retire/sensitivity với reward/coverage/PDR sau preflight mới, không lấy CPU pass thay thế ablation khoa học.
- Miền 2 đến 5 tổng cộng 89 lỗi ngoài phạm vi yêu cầu này; không tự nhận đã sửa.
