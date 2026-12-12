# V394 — 21/111 mục CHƯA được xác nhận CPU_PASS, đầy đủ lý do và chứng cứ

**Phân biệt:** 15 chỉ sửa một phần, 4 hoãn, 1 bác bỏ phương án vì xung đột Neighbor82, 1 không tái hiện ở D4 HEAD. Không coi 2 mục sau là lỗi production đang mở. Các đánh giá này lấy từ hồ sơ Domain1–Domain5 chứ không khẳng định toàn bộ source đã được chứng minh đúng.

| Miền | ID | Trạng thái | Nguyên nhân chưa hoàn tất / quyết định |
|---|---|---|---|
| D1 | D1-03 | `DEFERRED_GPU` | D5-01 đã loại một phần CPU-only guard, nhưng V330 moving PHY vẫn cố ý chặn CUDA và runner còn CPU host-sync. Sandbox báo CUDA driver không có; không thể chạy tính đúng/sai, GPU-vs-CPU parity và race trên device; gỡ toàn bộ guard không có chứng cứ sẽ làm runtime fail/misreport. PHỤ THUỘC D5-01/D5-02. |
| D1 | D1-07 | `DEFERRED_FIXED_DT` | Baseline V394 ràng buộc dt_s=1.0 giây. Kernel legacy còn dùng hằng số 1s và phép quy đổi giây/tick; sửa riêng 1 hàm sẽ làm không khớp MAC, sensing, reward và năng lượng. Chưa có yêu cầu thí nghiệm dt khác hay oracle xác minh; muốn hỗ trợ phải version hóa toàn bộ timebase. |
| D1 | D1-19 | `PARTIAL_CPU_PASS` | Phần Zhang penalty 30/20 đã tham số hóa và test override CPU PASS, nhưng hệ số Zeng trong Warp propulsion còn literal. Đổi toàn bộ mô hình lực đẩy thành configurable cần API/đơn vị chuẩn và ablation hiệu chuẩn, nếu sửa cục bộ có thể làm sai energy budget so với V394. |
| D2 | D2-18 | `PARTIAL_CPU_PASS` | Đã mask bitfield và có draw per-cell, nhưng khóa episode 19-bit có thể alias nếu episode>=524288; scene_v240 hiện guard giới hạn, không có key encoding phổ quát an toàn ngoài miền đó. Không có CUDA để chứng minh common-random-number/bit parity; thay encoding thay đổi RNG và kết quả nghiên cứu. |
| D2 | D2-21 | `PARTIAL_CPU_PASS` | CPU helpers và validation đã được test. Harness peer-then-mule vẫn cấp phát World ở CPU; chưa có đường GPU end-to-end và test throughput/parity của harness; tự đổi device có thể làm hỏng replay/metadata. |
| D3 | D3-11 | `PARTIAL_CPU_PASS` | CPU reference mới sửa alive, channel và công suất chốt, nhưng vẫn dùng peak single-lock SINR thay vì tích phân theo đoạn giao nhau và bộ nhận nhiều lock. Chưa dựng đủ trace so sánh trên cùng thứ tự sự kiện với UavNetSim, port vội sẽ làm thay đổi benchmark legacy. |
| D3 | D3-13 | `PARTIAL_CPU_PASS` | Bốn energy kernel legacy chưa dùng trên production, API cũ không nhận đủ PA slope/e_max_j và một nhánh ACK còn dùng 5e-6. Đã thêm guard/capping ở các ca tương thích; muốn xóa sai số còn lại phải thay API + callers + hồi quy legacy, không có kiểm thử tương ứng. |
| D3 | D3-14 | `PARTIAL_CPU_PASS` | GCS RF standalone cho 4/8 UAV đã cải thiện, nhưng full mission observation, reward, actor action shape, launcher và replay ABI vẫn 6 UAV/7 radio. Chuyển đồng loạt thành topology biến đổi cần thay hợp đồng training và GPU memory sizing; chưa có regression multi-swarm. |
| D4 | D4-02 | `PARTIAL_CPU_PASS` | Các event barrier đã xác nhận một số timeline CPU, nhưng chưa stress mọi phép hoán vị radio ID và trường hợp nhiều TX/ACK/CCA trùng microsecond trên CUDA; không thể kết luận radio-index invariance/SimPy source parity cho mọi lịch. |
| D4 | D4-06 | `PARTIAL_CPU_PASS` | Đường DSDV legacy đã nới visited/max_hops cho DATA; upstream packet-level parity trong mọi queue/topology chưa được chứng minh. Production là Neighbor82, nên không bật lại DSDV; còn sót chỉ ở đường so sánh/legacy, cần event-trace oracle UavNetSim. |
| D4 | D4-08 | `PARTIAL_CPU_PASS` | Đã chèn poll direct-ACK 1us sau phân xử main TX; chưa tạo exhaustive adversarial matrix với cùng timestamp, channel busy và nhiều sidecar ACK để xác minh chính xác thứ tự CCA/listener/ACK; test CPU smoke không thay thế full PHY/MAC event parity. |
| D4 | D4-10 | `PARTIAL_CPU_PASS` | HELLO codec và nhận diện 8 UAV chỉ pass dạng standalone; actor/motion/reward/obs/full world vẫn hardcode 6 UAV, 7 radio. Để generalize phải đổi tensor shapes và action schema, có nguy cơ phá checkpoint; chưa triển khai variant 8-UAV end-to-end. |
| D5 | D5-01 | `PARTIAL_CPU_PASS` | Một số factory/obs/checkpoint đã nhận CUDA device, nhưng trainer V365 vẫn khởi tạo World CPU và V330 moving PHY giữ CPU-only; không có CUDA driver để compile/run Warp CUDA, vì vậy không xác nhận GPU/CPU parity, OOM, async streams hay full execution. |
| D5 | D5-02 | `PARTIAL_CPU_PASS` | Đã để một số sổ cái năng lượng/obs và GCS credit trên Torch device, nhưng vòng train vẫn đọc .numpy(), chuyển CPU và tách scalar nhiều lần. Chưa profile bằng GPU/đo sync throughput; xóa readback hàng loạt mà không sửa replay/metrics có thể tạo sai trạng thái/log. |
| D5 | D5-07 | `PARTIAL_CPU_PASS` | Một phần chiết khấu Xue đã tích hợp theo tuổi upload trong D2, baseline Zhang giữ eta=0; còn thiếu ma trận kiểm thử mode UQ8.8 vs raw_count, local vs GCS gain, no-farming theo tuổi và kiểm chứng đối chiếu paper. Không tùy tiện áp dụng exp(-eta*age) thêm lần hai gây double-discount. |
| D5 | D5-10 | `DEFERRED` | Một số module vẫn đặt @wp.kernel/@wp.func ngoài HAS_WARP. Môi trường sản xuất có Warp 1.18, các test CPU pass, nhưng import-only khi không cài Warp chưa được tái hiện/kiểm thử trên runner không Warp. Sửa rời rạc dễ làm thiếu symbol và thay đổi module import contract. |
| D5 | D5-11 | `PARTIAL_CPU_PASS` | Đã bổ sung trường schema/manifest, nhưng các biến UAV_V215/UAV_V218 vẫn được os.environ đọc mỗi step. Chưa khóa quyết định nên cho ablation thay đổi giữa run hay snapshot ở đầu run/checkpoint; fix triệt để đòi một contract config+resume mới và hồi quy tương đương. |
| D5 | D5-12 | `NOT_REPRODUCED` | Khi đọc D4 HEAD không còn phép FP32 propulsion dư thừa như kết luận audit; đang sử dụng _zeng_accel_power_w_v393. Không có ca lỗi tái hiện nên không vá để tránh tạo diff vô ích; kết luận giới hạn ở phiên bản D4/D5, có chứng cứ kiểm tra source chứ không test RED. |
| D5 | D5-13 | `DEFERRED` | V394 định nghĩa map 1000m, DS 20x20, 6 UAV/7 radio theo kịch bản thí nghiệm. Viết lại boundary logic/ABI cho kích thước biến đổi không phải sửa nội bộ đơn lẻ; cần thiết kế schema version mới, tái huấn luyện model và benchmark CPU/CUDA, chưa thực hiện. |
| D5 | D5-17 | `PARTIAL_CPU_PASS` | V80 đã có reserve dựa trên SOURCE_PHY_ACK_CAP/radio-bound và CPU smoke không overflow, nhưng chưa có chứng minh upper bound cho mọi lịch ACK chồng lấn, công suất PA cực đại, full-step overlap và CUDA concurrency. Thiếu oracle adversarial nên chỉ PARTIAL, không nói energy-safe tuyệt đối. |
| D5 | D5-23 | `REJECTED_CONFLICT` | Bác đề xuất thay đổi hành vi: Neighbor82 chủ động khác DSDV, mất HELLO/FIFO control phải được đếm bằng metric chứ không gắn nhãn DSDV packet-trace source parity exception. Bản sửa thử ban đầu xung đột D4 Neighbor82 tests; đã hoàn nguyên và có log xung đột/test. |

## Hồ sơ chi tiết cho từng mục

### D1-03 — Hard `device != 'cpu'` Guards Block CUDA Execution for Active V394 Features

**Lỗi/căn nguyên:** Nhiều validation cấm device CUDA ở mission_v80 và script; phụ thuộc D5 race/host-readback.

**Đã làm:** Cố ý CHƯA gỡ guard CPU: người dùng yêu cầu CPU ổn trước; GPU/CUDA driver không khả dụng.

**Chưa làm / vì sao:** D5-01 đã loại một phần CPU-only guard, nhưng V330 moving PHY vẫn cố ý chặn CUDA và runner còn CPU host-sync. Sandbox báo CUDA driver không có; không thể chạy tính đúng/sai, GPU-vs-CPU parity và race trên device; gỡ toàn bộ guard không có chứng cứ sẽ làm runtime fail/misreport. PHỤ THUỘC D5-01/D5-02.

**Giới hạn & chứng minh:** Chưa có CUDA parity, không thể gọi là fixed. Phải sửa D5 race + chạy CUDA riêng.

**Nguồn đối chiếu:** `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`, `audit/domain1/D1_OPTIMAL_FIX_PLAN_ORIGINAL.md`, `audit/domain1/RESULTS_22.json`.

### D1-07 — Hardcoded `dt_s = 1.0` in `_safe_xy_v79`, `_pair_safe_v79`, `_move_v79` & Seconds-vs-Ticks Mismatch in `_reward_v79` / `transition.py`

**Lỗi/căn nguyên:** Các hàm legacy dùng đơn vị dt=1s trực tiếp; chuyển sang dt khác sẽ sai vận tốc/phạt/thời gian.

**Đã làm:** KHÔNG parameterize vì V394 có validation dt_s==1.0 và người dùng khóa dt=1s; cần thí nghiệm riêng để đổi.

**Chưa làm / vì sao:** Baseline V394 ràng buộc dt_s=1.0 giây. Kernel legacy còn dùng hằng số 1s và phép quy đổi giây/tick; sửa riêng 1 hàm sẽ làm không khớp MAC, sensing, reward và năng lượng. Chưa có yêu cầu thí nghiệm dt khác hay oracle xác minh; muốn hỗ trợ phải version hóa toàn bộ timebase.

**Giới hạn & chứng minh:** Source chứng minh hardcode, nhưng không phát sinh sai số dt ở baseline hiện tại; không sửa lan sang runner.

**Nguồn đối chiếu:** `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`, `audit/domain1/D1_OPTIMAL_FIX_PLAN_ORIGINAL.md`, `audit/domain1/RESULTS_22.json`.

### D1-19 — Hardcoded Zeng Propulsion Constants and Zhang Penalty Weights (`30.0`, `20.0`) Ignore Config Overrides

**Lỗi/căn nguyên:** Trọng số reward 30/20 và các hằng số Zeng hardcode thay vì params.

**Đã làm:** Đã thêm zhang_omega3/zhang_omega4, wire vào cả endpoint+sweep; chưa port Zeng struct configurability.

**Chưa làm / vì sao:** Phần Zhang penalty 30/20 đã tham số hóa và test override CPU PASS, nhưng hệ số Zeng trong Warp propulsion còn literal. Đổi toàn bộ mô hình lực đẩy thành configurable cần API/đơn vị chuẩn và ablation hiệu chuẩn, nếu sửa cục bộ có thể làm sai energy budget so với V394.

**Giới hạn & chứng minh:** test override reward 45/25 PASS; hằng số Zeng ở Warp vẫn hardcode => chưa khắc phục triệt để.

**Nguồn đối chiếu:** `audit/domain1/REPORT_V394_DOMAIN1_FIX_RESULTS_VI.md`, `audit/domain1/D1_OPTIMAL_FIX_PLAN_ORIGINAL.md`, `audit/domain1/RESULTS_22.json`, `audit/domain1/D1_19_BEFORE.log`, `audit/domain1/D1_19_AFTER.log`.

### D2-18 — Sensing RNG Hazards: Legacy `_sense_visible_v79` Overflow & FoV Coupling, Silent RNG Stream Switch in `sensing_v267.py` & Unchecked Bitfield Packing

**Lỗi/căn nguyên:** RNG legacy dùng int32 XOR có rủi ro overflow/coupling FoV; bitfield không mask, alias khi episode>524287.

**Đã làm:** Per-cell draw độc lập + mask 13/19/11/3/9 bits, sensor mode truyền explicit; FoV common-cell parity CPU.

**Chưa làm / vì sao:** Đã mask bitfield và có draw per-cell, nhưng khóa episode 19-bit có thể alias nếu episode>=524288; scene_v240 hiện guard giới hạn, không có key encoding phổ quát an toàn ngoài miền đó. Không có CUDA để chứng minh common-random-number/bit parity; thay encoding thay đổi RNG và kết quả nghiên cứu.

**Giới hạn & chứng minh:** Supported key-domain tests PASS; episode>=524288 vẫn có thể alias do 19-bit field (ngoài scene_v240 guard), CUDA CRN parity chưa thử.

**Nguồn đối chiếu:** `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`, `audit/domain2/D2_ORIGINAL_FIX_PLAN.md`, `audit/domain2/STATUS_21.json`, `audit/domain2/D2_18_RNG_AFTER.log`, `audit/domain2/D2_18_19_07_FOCUSED.log`.

### D2-21 — Harness & Utility Validation / Hardcoding Bugs (`peer_ds_evidence_v340.py`, `aoi_metrics.py`, `coverage_metrics.py`, `keyed_rng.py`, `gimbal_cone.py`)

**Lỗi/căn nguyên:** Peer harness hardcode 24 steps, coverage index không validate, keyed RNG overflow, AoI dt=1, gimbal bool.

**Đã làm:** Peer harness chấp nhận steps/device param; validate dt/bounds/dedup/uint32; gimbal slew validation.

**Chưa làm / vì sao:** CPU helpers và validation đã được test. Harness peer-then-mule vẫn cấp phát World ở CPU; chưa có đường GPU end-to-end và test throughput/parity của harness; tự đổi device có thể làm hỏng replay/metadata.

**Giới hạn & chứng minh:** CPU helpers PASS; run_peer_then_mule_v340 vẫn chọn device=cpu, GPU harness/eval chưa port nên chưa toàn phần.

**Nguồn đối chiếu:** `audit/domain2/REPORT_V394_DOMAIN2_FIX_RESULTS_VI.md`, `audit/domain2/D2_ORIGINAL_FIX_PLAN.md`, `audit/domain2/STATUS_21.json`, `audit/domain2/D2_BELIEF_BEFORE.log`, `audit/domain2/D2_17_21_AFTER.log`.

### D3-11 — CPU Reference `communication/channel.py` Deviates From UavNetSim-v1 PHY (Peak vs. Overlap SINR, Single-Lock RX, Single-Channel, Missing `radio_alive`, Unlatched TX Power)

**Lỗi/căn nguyên:** CPU reference `communication/channel.py` không loại dead TX, power không chốt, chỉ một kênh và SINR nhiễu đỉnh.

**Đã làm:** Sửa radio_alive, channel overlap, tx-frame-power latch, ACK channel; giữ peak-lock legacy để tránh phá nghiệm thu cũ.

**Chưa làm / vì sao:** CPU reference mới sửa alive, channel và công suất chốt, nhưng vẫn dùng peak single-lock SINR thay vì tích phân theo đoạn giao nhau và bộ nhận nhiều lock. Chưa dựng đủ trace so sánh trên cùng thứ tự sự kiện với UavNetSim, port vội sẽ làm thay đổi benchmark legacy.

**Giới hạn & chứng minh:** Chưa port tích phân overlap 10% nhiều lock và source-multi-channel full parity cho NumPy reference; không tuyên bố tương đương UavNetSim.

**Nguồn đối chiếu:** `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`, `audit/domain3/D3_ORIGINAL_FIX_PLAN.md`, `audit/domain3/STATUS_21.json`, `audit/domain3/D3_11_CPU_REFERENCE_PARTIAL.log`.

### D3-13 — Uncalled Legacy Energy Kernels (`radio_listen_v345.py`, `ack_power_v373.py`, `hello_power_v337.py`, `data_power_v343.py`) Remain Importable With Active Defects

**Lỗi/căn nguyên:** 4 kernel energy legacy không gọi ở đường active, nhưng dead battery, RX union và API thiếu giới hạn pin tối đa / PA scalar.

**Đã làm:** Thêm dead/overflow guard cho listen, TX union khi có, funded energy min, ACK âm airtime guard; giữ nguyên ABI 4 kernel.

**Chưa làm / vì sao:** Bốn energy kernel legacy chưa dùng trên production, API cũ không nhận đủ PA slope/e_max_j và một nhánh ACK còn dùng 5e-6. Đã thêm guard/capping ở các ca tương thích; muốn xóa sai số còn lại phải thay API + callers + hồi quy legacy, không có kiểm thử tương ứng.

**Giới hạn & chứng minh:** Các test legacy và API cũ pass; nhánh ACK legacy vẫn 5e-6 và không có e_max_j (không thể sửa đầy đủ mà không thêm API), đây là legacy-only.

**Nguồn đối chiếu:** `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`, `audit/domain3/D3_ORIGINAL_FIX_PLAN.md`, `audit/domain3/STATUS_21.json`, `audit/domain3/D3_13_LEGACY_ENERGY_GREEN.log`, `audit/domain3/D3_13_BACKWARD_COMPAT_FIX.log`.

### D3-14 — Hardcoded 6-UAV / `gcs_id == 6` Topology in `gcs_rf_v323.py`, `phy_motion_v330.py`, and `mission_v80.py`

**Lỗi/căn nguyên:** Các kernel RF và launcher ghi cứng 6/7 radio dù MAC network có n_uav biến đổi.

**Đã làm:** GCS RF index shape-1, prediction kernel dùng radio_n, buffers dynamic/n_radio ở V80, 4/8 test.

**Chưa làm / vì sao:** GCS RF standalone cho 4/8 UAV đã cải thiện, nhưng full mission observation, reward, actor action shape, launcher và replay ABI vẫn 6 UAV/7 radio. Chuyển đồng loạt thành topology biến đổi cần thay hợp đồng training và GPU memory sizing; chưa có regression multi-swarm.

**Giới hạn & chứng minh:** Kernel standalone 4/8 pass; toàn kịch bản observation, reward, actor ABI vẫn thiết kế 6 UAV, chưa port toàn world.

**Nguồn đối chiếu:** `audit/domain3/REPORT_V394_DOMAIN3_FIX_RESULTS_VI.md`, `audit/domain3/D3_ORIGINAL_FIX_PLAN.md`, `audit/domain3/STATUS_21.json`, `audit/domain3/D3_04_21_14_GREEN.log`.

### D4-02 — Simultaneous-Event Radio-Index Tie-Breaking Bias & Single-Loop Phase Interleaving in `_step_v67_lane`

**Lỗi/căn nguyên:** `_step_v67_lane` chạy 6 pha phụ thuộc nhân quả trong cùng một vòng lặp `for r in range(dims.n_radio):` (`233-308`), và chạy `_arm_idle_v67` (`415`) bên trong vòng lặp phát (`310-415`). Radio chỉ số nhỏ (`r0 < r1`) bị cảm biến kênh trước khi `r1` kết thúc TX, phát direct ACK trước khi `r1` kết thúc TX hoặc tham gia `ready_mask`, và vào `ST_DIFS` trước khi `r1` gọi `_start_v67`.

**Đã làm:** Barrier-based ordered TX-finish/listen/timer/start/arm event schedule; CPU timeline tests pass, no exhaustive randomized radio-ID permutation/CUDA

**Chưa làm / vì sao:** Các event barrier đã xác nhận một số timeline CPU, nhưng chưa stress mọi phép hoán vị radio ID và trường hợp nhiều TX/ACK/CCA trùng microsecond trên CUDA; không thể kết luận radio-index invariance/SimPy source parity cho mọi lịch.

**Giới hạn & chứng minh:** Barrier-based ordered TX-finish/listen/timer/start/arm event schedule; CPU timeline tests pass, no exhaustive randomized radio-ID permutation/CUDA

**Nguồn đối chiếu:** `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`, `audit/domain4/D4_ORIGINAL_FIX_PLAN.md`, `audit/domain4/STATUS_20.json`, `audit/domain4/P0_EVENT_PHASES_SECOND.log`, `audit/domain4/D4_REAL_NEIGHBOR82_18_STEP.log`.

### D4-06 — DSDV Relay `visited`-Bitmask Loop Rejection & `max_hops` Cap Diverge from UavNetSim DSDV in `route_mode == 2`

**Lỗi/căn nguyên:** UavNetSim DSDV (`drone.py:439`, `dsdv_routing_table.py:39-51`) không dùng bitmask `visited` và không có trần `max_hops`, chỉ kết thúc vòng lặp bằng `current_ttl >= n_drones + 1` (đã có tại `event_finish_v383.py:210`). Warp kiểm tra thêm `hops <= dims.max_hops` và bit `visited` ngay cả trong `route_mode == 2`, làm tắt hop ACK và ép nút phát đốt MAC retry.

**Đã làm:** DSDV DATA relay no local visited/max_hops early blocking; E2E ACK retains loop guard. Upstream packet-trace parity not fully proved. DSDV is not production routing

**Chưa làm / vì sao:** Đường DSDV legacy đã nới visited/max_hops cho DATA; upstream packet-level parity trong mọi queue/topology chưa được chứng minh. Production là Neighbor82, nên không bật lại DSDV; còn sót chỉ ở đường so sánh/legacy, cần event-trace oracle UavNetSim.

**Giới hạn & chứng minh:** DSDV DATA relay no local visited/max_hops early blocking; E2E ACK retains loop guard. Upstream packet-trace parity not fully proved. DSDV is not production routing

**Nguồn đối chiếu:** `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`, `audit/domain4/D4_ORIGINAL_FIX_PLAN.md`, `audit/domain4/STATUS_20.json`, `audit/domain4/P2_PDR_CHUNK_AFTER2.log`, `audit/domain4/V38_V39_RESEARCH_CPU_FIRST.log`.

### D4-08 — Direct PHY ACK Interrupts Bypass `source_listen_poll_due` (1 µs) & `wait_idle_channel` (20 µs)

**Lỗi/căn nguyên:** Với DATA/HELLO ở `route_mode == 2`, `mac_v67.py:255-262` đặt `source_listen_poll_due[e, rx] = s.now[e] + 1`, để tại `t + 1` đóng băng backoff và vào chu kỳ `wait_idle_channel` 20 µs. Ngược lại, `_v316_start_source_direct_ack` cưỡng ép về `ST_IDLE` ngay tại `t_min` mà không đặt `source_listen_poll_due`, giúp listener bỏ qua hoàn toàn cơ chế thăm dò 20 µs của UavNetSim (`csma_ca.py:188-209`).

**Đã làm:** Direct hop ACK introduces 1us source-listener poll after main TX contenders; no full same-timestamp adversarial parity matrix

**Chưa làm / vì sao:** Đã chèn poll direct-ACK 1us sau phân xử main TX; chưa tạo exhaustive adversarial matrix với cùng timestamp, channel busy và nhiều sidecar ACK để xác minh chính xác thứ tự CCA/listener/ACK; test CPU smoke không thay thế full PHY/MAC event parity.

**Giới hạn & chứng minh:** Direct hop ACK introduces 1us source-listener poll after main TX contenders; no full same-timestamp adversarial parity matrix

**Nguồn đối chiếu:** `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`, `audit/domain4/D4_ORIGINAL_FIX_PLAN.md`, `audit/domain4/STATUS_20.json`, `audit/domain4/P0_EVENT_PHASES_SECOND.log`, `audit/domain4/D4_REAL_NEIGHBOR82_18_STEP.log`.

### D4-10 — Hardcoded 6-UAV / 7-Radio Constants Break Parameterized Swarm Sizes (`n_uav != 6`)

**Lỗi/căn nguyên:** `mission_v89_hello_peer.py` viết cứng `if tx < 6:`, `for peer in range(6):`; `mission_v79.py` launch cứng `(self.envs, 7)` và `(self.envs, 6)`; `dest_v341.py` viết cứng `range(6)` và `code == 7`; `neighbor_hello_v377.py` từ chối `sender_id > 6` dù định dạng wire `!BBH` chứa được `0..255`.

**Đã làm:** Stand-alone 8-UAV HELLO codec/V89 telemetry working; full mission actor and some reward kernels still hardcode six UAVs

**Chưa làm / vì sao:** HELLO codec và nhận diện 8 UAV chỉ pass dạng standalone; actor/motion/reward/obs/full world vẫn hardcode 6 UAV, 7 radio. Để generalize phải đổi tensor shapes và action schema, có nguy cơ phá checkpoint; chưa triển khai variant 8-UAV end-to-end.

**Giới hạn & chứng minh:** Stand-alone 8-UAV HELLO codec/V89 telemetry working; full mission actor and some reward kernels still hardcode six UAVs

**Nguồn đối chiếu:** `audit/domain4/REPORT_V394_DOMAIN4_FIX_RESULTS_VI.md`, `audit/domain4/D4_ORIGINAL_FIX_PLAN.md`, `audit/domain4/STATUS_20.json`, `audit/domain4/P3_D4_TARGETED_A2.log`, `audit/domain4/P3_TOPOLOGY_ABI_AFTER3.log`.

### D5-01 — Khóa cứng CPU-only và hardcode thiết bị CPU xuyên suốt Runtime, Factory, Trainer, Checkpoint và Metrics

**Lỗi/căn nguyên:** 6 điều kiện trong `GPUWorldV80Params.validate()` ném `ValueError` khi `self.device != 'cpu'`; `make_world_params` chặn `device != 'cpu'`; `make_one_hop_world_v365` thiếu tham số `device`; `hop_mask_v365` và `_obs95` hardcode `learner_device='cpu'`; `one_hop_final_metrics_v392.py` hardcode `'world_device': 'cpu'` và `'cuda_parity_tested': False`; `one_hop_checkpoint_v383.py:48` khóa cứng `world.device != 'cpu'`.

**Đã làm:** Bỏ một số CPU-only guard và thêm device ở factory; trainer vẫn tạo CPU World; V330 cố ý chỉ CPU; CUDA chưa chạy.

**Chưa làm / vì sao:** Một số factory/obs/checkpoint đã nhận CUDA device, nhưng trainer V365 vẫn khởi tạo World CPU và V330 moving PHY giữ CPU-only; không có CUDA driver để compile/run Warp CUDA, vì vậy không xác nhận GPU/CPU parity, OOM, async streams hay full execution.

**Giới hạn & chứng minh:** Bỏ một số CPU-only guard và thêm device ở factory; trainer vẫn tạo CPU World; V330 cố ý chỉ CPU; CUDA chưa chạy.

**Nguồn đối chiếu:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`, `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`, `audit/domain5/STATUS_27.json`, `audit/domain5/D5_01_CPU_NON_CUDA.log`.

### D5-02 — Bão đồng bộ Host-Device (`.numpy()` / `.cpu()` / `bool(...all())`) mỗi bước và trả về tensor CPU bắt buộc

**Lỗi/căn nguyên:** Các hàm trong vòng lặp nóng liên tục chép mảng Warp sang NumPy/CPU (`gcs_information_gain_v387`, `funded_idle_baseline_v386`, `decompose_step_energy_v386`, `post_preflight_active_v388`, `capture_completed_episodes` gọi 8 lần `.numpy()` *bên trong* vòng `for e in np.flatnonzero(done):`, cùng hàng loạt `bool(...all())` trong các hàm kiểm tra đầu vào).

**Đã làm:** Energy ledger, idle baseline và GCS delta giữ tensor trên thiết bị; trainer vẫn sync và snapshot host ở một số bước.

**Chưa làm / vì sao:** Đã để một số sổ cái năng lượng/obs và GCS credit trên Torch device, nhưng vòng train vẫn đọc .numpy(), chuyển CPU và tách scalar nhiều lần. Chưa profile bằng GPU/đo sync throughput; xóa readback hàng loạt mà không sửa replay/metrics có thể tạo sai trạng thái/log.

**Giới hạn & chứng minh:** Energy ledger, idle baseline và GCS delta giữ tensor trên thiết bị; trainer vẫn sync và snapshot host ở một số bước.

**Nguồn đối chiếu:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`, `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`, `audit/domain5/STATUS_27.json`, `audit/domain5/D5_02_LEDGER_GREEN.log`.

### D5-07 — Thiếu hệ số suy giảm theo thời gian `exp(-eta * age)` trong `_compute_zhang_reward_v288` và `update_gcs_info_v387`

**Lỗi/căn nguyên:** Cả 2 kernel chỉ tính `factor = 1.0 if static_raw_count != 0 else 1.0/256.0` và bỏ hoàn toàn `wp.exp(-eta * age)`, khiến chế độ EWMA (`static_raw_count=False, ds_aoi_eta > 0`) lệch khỏi bản đồ niềm tin suy giảm trong `_reward_v79`.

**Đã làm:** Xue upload decay một lần theo rx_age và GCS fusion đã có từ D2; default eta=0 đúng baseline Zhang; chưa chứng minh trọn parity reward mọi mode.

**Chưa làm / vì sao:** Một phần chiết khấu Xue đã tích hợp theo tuổi upload trong D2, baseline Zhang giữ eta=0; còn thiếu ma trận kiểm thử mode UQ8.8 vs raw_count, local vs GCS gain, no-farming theo tuổi và kiểm chứng đối chiếu paper. Không tùy tiện áp dụng exp(-eta*age) thêm lần hai gây double-discount.

**Giới hạn & chứng minh:** Xue upload decay một lần theo rx_age và GCS fusion đã có từ D2; default eta=0 đúng baseline Zhang; chưa chứng minh trọn parity reward mọi mode.

**Nguồn đối chiếu:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`, `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`, `audit/domain5/STATUS_27.json`, `audit/domain5/FINAL_D1_D2_D3_D4_D5_CPU_REGRESSIONS.log`.

### D5-10 — Decorator `@wp.kernel` / `@wp.func` không có guard `if HAS_WARP:`

**Lỗi/căn nguyên:** Các decorator `@wp.kernel`/`@wp.func` (và `import warp as wp` trực tiếp tại `one_hop_world_v365.py:24`) chạy vô điều kiện khi import, gây lỗi trên môi trường không cài `warp-lang`.

**Đã làm:** Một số file vẫn dùng @wp.kernel/@wp.func không HAS_WARP guard; phụ thuộc Warp hợp lệ ở môi trường hiện hành, chưa xây dựng fallback import-only.

**Chưa làm / vì sao:** Một số module vẫn đặt @wp.kernel/@wp.func ngoài HAS_WARP. Môi trường sản xuất có Warp 1.18, các test CPU pass, nhưng import-only khi không cài Warp chưa được tái hiện/kiểm thử trên runner không Warp. Sửa rời rạc dễ làm thiếu symbol và thay đổi module import contract.

**Giới hạn & chứng minh:** Một số file vẫn dùng @wp.kernel/@wp.func không HAS_WARP guard; phụ thuộc Warp hợp lệ ở môi trường hiện hành, chưa xây dựng fallback import-only.

**Nguồn đối chiếu:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`, `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`, `audit/domain5/STATUS_27.json`.

### D5-11 — Trôi lệch Schema/Manifest V378–V394 và đọc `os.environ` mỗi bước trong `mission_v80.py`

**Lỗi/căn nguyên:** (1) `v380_neighbor82_schema.py:45` báo nhầm khóa tùy chọn hợp lệ vào `extra` và thiếu các khóa V392–V394; (2) `effective_runtime_manifest_v378.py` thiếu cờ công suất/lắng nghe/ưu tiên và 4 cờ `os.environ` chuyển động; (3) `mission_v80.py:260-284` đọc 4 biến `os.environ` ở mỗi bước `step()`.

**Đã làm:** Manifest ghi cờ radio, ACK và env ablation; schema tùy chọn được đồng bộ một phần; chưa cache os.environ trong step để tránh đổi nghiệm runtime.

**Chưa làm / vì sao:** Đã bổ sung trường schema/manifest, nhưng các biến UAV_V215/UAV_V218 vẫn được os.environ đọc mỗi step. Chưa khóa quyết định nên cho ablation thay đổi giữa run hay snapshot ở đầu run/checkpoint; fix triệt để đòi một contract config+resume mới và hồi quy tương đương.

**Giới hạn & chứng minh:** Manifest ghi cờ radio, ACK và env ablation; schema tùy chọn được đồng bộ một phần; chưa cache os.environ trong step để tránh đổi nghiệm runtime.

**Nguồn đối chiếu:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`, `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`, `audit/domain5/STATUS_27.json`, `audit/domain5/D5_11_SCHEMA_MANIFEST_CPU.log`.

### D5-12 — Tính toán công suất đẩy FP32 thừa (dead code) trong `_move_nominal_force_accel_v393`

**Lỗi/căn nguyên:** Dòng 88–92 tính `v`, `x`, `p_blade`, `p_ind`, `p_par` (gồm 3 phép `wp.sqrt`) rồi bỏ hoàn toàn, dùng `_zeng_accel_power_w_v393(...)` ở dòng 94.

**Đã làm:** Đoạn code công suất đẩy thừa được nêu trong kế hoạch không còn tồn tại trong HEAD D4; đã dùng _zeng_accel_power_w_v393, không cần patch tương ứng.

**Chưa làm / vì sao:** Khi đọc D4 HEAD không còn phép FP32 propulsion dư thừa như kết luận audit; đang sử dụng _zeng_accel_power_w_v393. Không có ca lỗi tái hiện nên không vá để tránh tạo diff vô ích; kết luận giới hạn ở phiên bản D4/D5, có chứng cứ kiểm tra source chứ không test RED.

**Giới hạn & chứng minh:** Đoạn code công suất đẩy thừa được nêu trong kế hoạch không còn tồn tại trong HEAD D4; đã dùng _zeng_accel_power_w_v393, không cần patch tương ứng.

**Nguồn đối chiếu:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`, `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`, `audit/domain5/STATUS_27.json`.

### D5-13 — Hardcode biên bản đồ `1000.0` trong `_zhang_penalty_v284` & hằng số cứng `6` UAV / `7` Radio / `20×20` lưới

**Lỗi/căn nguyên:** Biên sân bay `1000.0`, số UAV `6`, số radio `7`, số ô `400` và offset lát quan sát bị ghi cứng thay vì lấy từ `SimDimsV67` / `GPUWorldV79Params`.

**Đã làm:** World hiện cố định 6 UAV, 7 radio, 20×20 và map 1000m; generalized layout/ABI đổi lớn cần benchmark và CUDA độc lập.

**Chưa làm / vì sao:** V394 định nghĩa map 1000m, DS 20x20, 6 UAV/7 radio theo kịch bản thí nghiệm. Viết lại boundary logic/ABI cho kích thước biến đổi không phải sửa nội bộ đơn lẻ; cần thiết kế schema version mới, tái huấn luyện model và benchmark CPU/CUDA, chưa thực hiện.

**Giới hạn & chứng minh:** World hiện cố định 6 UAV, 7 radio, 20×20 và map 1000m; generalized layout/ABI đổi lớn cần benchmark và CUDA độc lập.

**Nguồn đối chiếu:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`, `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`, `audit/domain5/STATUS_27.json`.

### D5-17 — `full_step_reserve_j` không đủ chặn trên khi ACK sidecar chồng lấn trong Mode-2

**Lỗi/căn nguyên:** `full_step_reserve_j` giả định airtime TX bị chặn bởi `dt_s` và bù trừ với RX/IDLE, nhưng ở Mode-2 (`dsdv`/`neighbor82`), `radio_energy_v383.py:3-4, 32-53` tính cộng dồn `total_us = main_tx_us + ack_us` đồng thời vẫn tính `listen_s = dt_s - busy_us * 1e-6`. UAV vừa qua preflight vẫn có thể bị âm/cắt pin khi ACK chồng lấn.

**Đã làm:** V80 dự trù ACK sidecar SOURCE_PHY_ACK_CAP và radio bound; chưa có chứng minh upper-bound mọi lịch ACK/chunk và CUDA.

**Chưa làm / vì sao:** V80 đã có reserve dựa trên SOURCE_PHY_ACK_CAP/radio-bound và CPU smoke không overflow, nhưng chưa có chứng minh upper bound cho mọi lịch ACK chồng lấn, công suất PA cực đại, full-step overlap và CUDA concurrency. Thiếu oracle adversarial nên chỉ PARTIAL, không nói energy-safe tuyệt đối.

**Giới hạn & chứng minh:** V80 dự trù ACK sidecar SOURCE_PHY_ACK_CAP và radio bound; chưa có chứng minh upper-bound mọi lịch ACK/chunk và CUDA.

**Nguồn đối chiếu:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`, `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`, `audit/domain5/STATUS_27.json`.

### D5-23 — `metrics_v313.py` bỏ qua `control_lost > 0` với `neighbor82`

**Lỗi/căn nguyên:** Dòng 76 chỉ kiểm tra `net.routing_profile == 'dsdv'`, bỏ sót `neighbor82` dù dùng chung FIFO điều khiển hữu hạn.

**Đã làm:** Giữ Neighbor82 không có DSDV source-parity exception; loss vẫn được ghi metrics. Nếu đổi theo plan sẽ phá contract D4.

**Chưa làm / vì sao:** Bác đề xuất thay đổi hành vi: Neighbor82 chủ động khác DSDV, mất HELLO/FIFO control phải được đếm bằng metric chứ không gắn nhãn DSDV packet-trace source parity exception. Bản sửa thử ban đầu xung đột D4 Neighbor82 tests; đã hoàn nguyên và có log xung đột/test.

**Giới hạn & chứng minh:** Giữ Neighbor82 không có DSDV source-parity exception; loss vẫn được ghi metrics. Nếu đổi theo plan sẽ phá contract D4.

**Nguồn đối chiếu:** `audit/domain5/REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md`, `audit/domain5/D5_ORIGINAL_FIX_PLAN.md`, `audit/domain5/STATUS_27.json`, `audit/domain5/D5_23_CONFLICT_ADJUDICATED.log`.

## Các rủi ro chung chưa thể tuyên bố hoàn thành

1. Thiếu NVIDIA CUDA driver => không thể chạy, đo parity hoặc chứng minh GPU. Lệnh kiểm tra Torch/Warp được lưu trong kết quả Domain5.
2. Chưa có bộ full-repository green; suite thứ hai vẫn có test V386 eta=0 không hợp lệ.
3. UavNetSim packet-trace equivalence toàn bộ kịch bản, stress multi-sidecar ACK, deadlock/retry mọi lịch, 1.000 steps×multi-seed còn chưa chứng minh.
4. Kịch bản sản xuất V394 đang cố định 6 UAV, 20×20 DS, GCS một node, dt=1s; generalize topology hoặc timebase là một phiên bản thí nghiệm mới.
5. Bảo toàn 21 mục chưa đủ chứng cứ trong báo cáo, không tự ý nâng mức từ PARTIAL/DEFERRED lên PASS.
