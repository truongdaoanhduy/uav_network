# BÁO CÁO KIỂM TOÁN ĐỘC LẬP — V385 DISCOVERY AGENT B (DOMAIN W3: NETWORKING)

- **Vai trò**: V385 Discovery Agent B (Kiểm toán viên độc lập về Wireless/PHY/MAC/Routing/PDR & độ trung thực so với `third_party/UavNetSim`).
- **Mã nguồn kiểm toán (READ-ONLY)**: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v385/V385_FULL_SOURCE_ROOT_CAUSES_CPU_EVIDENCE_20261210/SOURCE`
- **Tham chiếu UavNetSim (pinned SHA `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`)**: `.../SOURCE/third_party/UavNetSim`
- **Cam kết độc lập**: Không đọc `domainW3_agentA.md` hay bất kỳ báo cáo nào của Agent A.
- **Tổng số phát hiện**: **14 issues** (`W3-B-01` đến `W3-B-14`): **1 P0**, **7 P1**, **6 P2** (trong đó **11 ACTIVE_NEIGHBOR82**, **1 SHARED_CORE / TEST_ORACLE**, **1 CONDITIONAL / MULTICHANNEL**, **1 LEGACY / SHARED_CORE**; bao gồm **2 hồi quy mới sinh trong V384/V385** và **3 lỗi mới phát hiện trong V385**).

---

## 1. Xác minh các bản vá đã hoàn tất thực sự trong V385 (So với V382)

Trước khi liệt kê các lỗi còn tồn đọng hoặc hồi quy mới, kiểm toán độc lập xác nhận các hạng mục sau **đã được vá đúng** trong V385:
- `resolve_one_hop_v365` đã tăng `pdr_gcs_requested` khi một gói dữ liệu 1-hop được tạo (`scripts/gpu/one_hop_world_v365.py:93-94`).
- `SOURCE_PHY_ACK_CAP = 8` đã được kích hoạt cho `route_mode == 2` kể cả khi `source_multichannel == 0` (`event_queue_v383.py:406`).
- Gói HELLO82 xếp hàng đã lưu `seq` trong `dsdv_ctrl_ids[e, r, tail + 2 * DSDV_CTRL_CAP]` (`routing_v312.py:37`, `events_v67.py:327`).
- `_v377_receive_neighbor_only` đã chốt cổng cập nhật `hello_rx_at_us` và `hello_rx_pose` **sau khi** kiểm tra hợp lệ `seq` (`mac_delivery_v383.py:45-48`, `routing_v312.py:292-295`).
- Công suất phát ACK `ack_tx_w_v383` đã được dùng thống nhất trong `_busy_v67` (`mac_v67.py:154`) và `_start_v67` (`mac_v67.py:225, 231`).
- `tx_power_current[e] = tx_p` đã được cập nhật vô điều kiện (`events_v67.py:142`, `mac_v67.py:163`).
- `debit_actual_radio_v383` đã kiểm tra `radio_alive` và `battery <= 0` (`radio_energy_v383.py:19-24`).
- `dsdv_feed_poll_phase` đã được cập nhật sau khi phát HELLO (`event_finish_v383.py:271-274`).
- `pdr_register_admitted_v384` đã được dời vào trong nhánh `if slot >= 0` (`inject_v67.py:505-508`).
- `reset_world_v67` đã xóa sạch toàn bộ `rx_interf_energy` và `rx_rf_exposure_v383` (`reset_v67.py:69-71`).

---

## 2. Danh sách chi tiết các phát hiện (`W3-B-01` .. `W3-B-14`)

### [W3-B-01] Priority ACK Eviction trong `_qpush_v67` làm kẹt `pending_valid` (Deadlock 10 giây) và tạo PDR Cohort mồ côi
- **Severity**: **P0 (Critical)**
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `REGRESSION_INTRODUCED_IN_V385` / `PARTIAL_OR_CONTESTED (V3-C18)`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:78-100` (`_qpush_v67`)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:96-105, 506-516` (`_compute_dirty_dest_v67_lane`, `_inject_data_v67`)
  - `scripts/gpu/one_hop_world_v365.py:60`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/runtime_v67.py:87`
- **Evidence**:
  - Trong V385 (`mac_storage_v383.py:78-100`), để xử lý `V3-C18` (tránh rớt `PKT_E2E_ACK` khi hàng đợi MAC đầy), `_qpush_v67` bổ sung cơ chế priority eviction: khi `q_cnt >= q_cap` và gói đến là `PKT_E2E_ACK`, hàm tìm một gói `PKT_DATA` nằm cuối hàng đợi (`victim_phys`), ghi đè slot vật lý đó bằng `PKT_E2E_ACK` và tăng bộ đếm drop.
  - Tuy nhiên, `_qpush_v67` **HOÀN TOÀN KHÔNG** giải phóng bản ghi tương ứng trong bảng `pending_valid[e, r, p_idx]` (vốn đã được cấp phát lúc `_inject_data_v67` tại `inject_v67.py:506-516`) và **KHÔNG** dọn dẹp trạng thái theo dõi PDR `pdr_seq_v308` của gói `PKT_DATA` bị đá ra.
  - Ngoài ra, ở `runtime_v67.py:87`, cấu hình mặc định của cửa sổ mỗi đích là `window_per_destination = 1` (`w = p_cap // n_uav = 1`). Tại `_compute_dirty_dest_v67_lane` (`inject_v67.py:96-105`), hàm đếm số gói `pending_valid` đang hoạt động cho đích `dst`; nếu `active >= w` (tức `active == 1`), nó đặt `dirty_dest[e, r, dst] = 0`.
  - Đồng thời, trên GCS (`r == 6`), trong chế độ Neighbor82, GCS không bao giờ tự đẩy `PKT_DATA` vào hàng đợi phát của mình (`one_hop_world_v365.py:60`), nên vòng quét tìm `victim_phys` mang loại `PKT_DATA` trên hàng đợi của GCS luôn thất bại — bản vá `V3-C18` vô tác dụng tại chính nút nhận/phản hồi ACK quan trọng nhất.
- **Root Cause**: Eviction chỉ xóa tầng lưu trữ hàng đợi MAC (`q_*`) mà phá vỡ bất biến liên tầng giữa hàng đợi MAC (`mac_storage_v383.py`), bảng `pending_*` của tầng tiêm gói (`inject_v67.py`), và bộ đếm PDR (`pdr_v251.py`).
- **Impact**:
  1. **Deadlock truyền dữ liệu 10 giây**: Ngay khi một gói `PKT_DATA` tới đích `dst` bị `PKT_E2E_ACK` đá khỏi hàng đợi, `pending_valid[e, r, p_idx]` vẫn bằng `1` cho đến khi hết `PKT_TTL_US = 10_000_000` (10 giây). Với `window_per_destination = 1`, UAV bị khóa cứng `dirty_dest[e, r, dst] = 0` và **không thể gửi thêm bất kỳ gói DATA mới nào tới `dst` trong suốt 10 giây** dù hàng đợi trống hoàn toàn ngay sau đó.
  2. **Sai lệch PDR**: Gói bị đá đã được đăng ký qua `pdr_register_admitted_v384` nhưng không bao giờ được phát hay nhận ACK, tạo thành bản ghi mồ côi rơi vào `v313_censored_unreceived_at_reset` hoặc làm giảm giả tạo PDR.
  3. **Mù trên GCS**: Hàng đợi đầy tại GCS toàn chứa `PKT_E2E_ACK` / HELLO, không có `PKT_DATA` để evict nên `PKT_E2E_ACK` của GCS vẫn bị rớt.
- **Repro / Counterexample**:
  - Giả sử UAV `r = 2` có `q_cap = 10`, đang giữ 10 gói `PKT_DATA` trong hàng đợi, trong đó slot cuối cùng (`victim_phys = 9`) là `PKT_DATA` gửi tới GCS (`dst = 6`, `p_idx = 4`, `pending_valid[e, 2, 4] = 1`, `pending_exp[e, 2, 4] = t0 + 10_000_000`).
  - Tại `t0 + 100 us`, UAV 2 cần trả về một `PKT_E2E_ACK`. `_qpush_v67` đá `victim_phys = 9` và ghi đè `PKT_E2E_ACK` vào slot 9.
  - Tại `t0 + 50_000 us`, hàng đợi UAV 2 đã phát hết, rỗng hoàn toàn. UAV 2 có dữ liệu bản đồ mới cần gửi tới GCS (`dst = 6`).
  - `_compute_dirty_dest_v67_lane` kiểm tra `pending_valid[e, 2, 4] == 1` -> `active = 1 >= w (1)` -> set `dirty_dest[e, 2, 6] = 0`. UAV 2 ngừng truyền tới GCS trong suốt **9.95 giây tiếp theo**!

---

### [W3-B-02] Data-Mule Top-K Packing lãng phí 75.8% dung lượng gói khi `own == 0` và `peer > K` (Bị `test_v384_data_mule_topk.py` bỏ sót)
- **Severity**: **P1 (High)**
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `REGRESSION_INTRODUCED_IN_V384_V385` (được ghi nhận đã vá `V3-C03` trong ma trận V385 nhưng thực tế tạo lỗi quota cứng)
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:283-356, 482-489`
  - `tests/test_v384_data_mule_topk.py:8-33`
- **Evidence**:
  - Tại `inject_v67.py:283-356`, khi tổng số mục dirty `own + peer > K` (`K = 62`, tức `too_many == 1`), thuật toán đặt hạn mức cứng cho dữ liệu chuyển tiếp từ peer: `peer_quota = max(1, 62 // 4) = 15`.
  - Vòng lặp đóng gói chạy `tier = 1` (peer) trước và dừng ngay khi nạp đủ `peer_quota = 15` mục; sau đó chạy `tier = 0` (own) để nạp tối đa `K - cnt` mục.
  - **Không có bước hoàn trả (reclaim)** các slot `own` còn dư ngược lại cho `peer` khi `own < K - peer_quota`.
  - Ngoài ra, có sai lệch giữa chú thích và code: chú thích tại `inject_v67.py:288` tuyên bố xoay vòng theo packet sequence, nhưng code tại `inject_v67.py:294, 337, 343` thực tế xoay vòng theo `now // 1000000` (tức khóa cứng cùng một cửa sổ mục trong cả 1 giây, không đổi giữa các gói liên tiếp trong cùng giây).
  - Bài test `tests/test_v384_data_mule_topk.py:8-33` chỉ kiểm thử trường hợp có nhiều `own` và một ít `peer`, hoàn toàn không kiểm thử kịch bản data-mule điển hình (`own == 0, peer > 62`).
- **Root Cause**: Thiết kế hai lượt (`tier=1` capped cứng ở `15`, rồi `tier=0`) bỏ qua việc dùng hạn mức động `peer_cap = max(peer_quota, K - own_count)`.
- **Impact**: Một UAV đóng vai trò data-mule bay từ vùng sâu về gần GCS (hoặc tiếp sức giữa các UAV) khi không còn bản ghi `own` mới (`own = 0`) nhưng đang giữ hàng trăm bản ghi `peer` (`peer = 63..200`) chỉ đóng gói được đúng **15 / 62 mục** trên mỗi gói DATA — **lãng phí 47 / 62 slot (75.8% băng thông payload)**, làm tăng gấp 4 lần số gói cần truyền, kéo dài AoI và tăng nghẽn MAC.
- **Repro / Counterexample**:
  - Đầu vào: `K = 62`, `own = 0`, `peer = 63`.
  - Điều kiện `own + peer = 63 > 62` -> `too_many = 1` -> `peer_quota = max(1, 62 // 4) = 15`.
  - Lượt `tier = 1`: nạp tối đa `15` mục peer (`cnt = 15`).
  - Lượt `tier = 0`: `own = 0` nên nạp thêm `0` mục.
  - Kết quả: Gói DATA được phát đi chỉ chứa **15 mục** thay vì **62 mục**, bỏ lại **47 slot trống** dù bộ đệm peer còn tới 48 mục chưa gửi!

---

### [W3-B-03] Vòng lặp sự kiện một lượt (`for r in range(dims.n_radio)`) tạo thiên lệch thứ tự theo chỉ số Radio ở cùng mốc `t_min`
- **Severity**: **P1 (High)**
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `UNFIXED` / `NOT_INDEPENDENTLY_VERIFIED (V3-C09)`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:229-304`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:305-317`
- **Evidence**:
  - Tại `events_v67.py:229-304`, khi nhiều radio có sự kiện xảy ra tại đúng cùng thời điểm `t_min`, kernel duyệt **một vòng lặp duy nhất** `for r in range(dims.n_radio)` và xen kẽ thực thi ngay lập tức trong cùng một lượt:
    - `source_listen_poll_due` (`lines 234-252`),
    - `_finish_tx_v67` (`line 295`),
    - `_v316_finish_source_direct_ack` (`line 302`),
    - `_v316_start_source_direct_ack` (`line 304`).
  - Mỗi hàm trên đều đọc và ghi trực tiếp vào trạng thái kênh dùng chung (`tx_active`, `tx_power`, `direct_ack_active`, `rx_interf_energy`, v.v.) ngay tại bước của radio `r`, trước khi các radio `r' > r` hoàn tất sự kiện cùng mốc `t_min`.
- **Root Cause**: Không tách pha (phase separation) theo chuẩn mô phỏng sự kiện rời rạc (DES) — vốn phải hoàn tất toàn bộ sự kiện kết thúc (`finish TX` / `finish ACK`) của mọi radio tại `t_min` trước khi đánh giá cảm nhận kênh (`CCA` / `listen poll`) và khởi phát sự kiện mới (`start TX` / `start ACK`).
- **Impact**: Tạo **radio-index ordering bias** có hệ thống: radio có chỉ số nhỏ (`r = 0, 1`) hoàn tất phát hoặc chiếm kênh sớm hơn so với radio có chỉ số lớn (`r = 5, 6`) ở đúng cùng một microsecond `t_min`, làm sai lệch công bằng MAC (throughput/PDR giữa UAV 0 và UAV 5) và khác biệt với lịch sự kiện SimPy của `third_party/UavNetSim`.
- **Repro / Counterexample**:
  - Tại `t_min = 500_000 us`: Radio `r = 1` có `source_listen_poll_due == t_min` (chuẩn bị đo CCA để phát) và Radio `r = 4` có `tx_end == t_min` (đang kết thúc phát).
  - Vì vòng lặp chạy `r = 1` trước `r = 4`, Radio 1 thấy kênh **BẬN** (do Radio 4 chưa gọi `_finish_tx_v67`) nên phải hoãn/backoff; ngược lại nếu hoán đổi chỉ số (Radio 1 kết thúc phát, Radio 4 poll CCA), Radio 4 thấy kênh **RẢNH** và chiếm kênh ngay lập tức.

---

### [W3-B-04] Đánh giá SINR ở thời điểm giải mã (`decode-time gain`) bỏ qua Blackout/NLoS trong suốt 98.75% thời lượng gói
- **Severity**: **P1 (High)**
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `CONTESTED_UNFIXED` (được ghi nhận đã vá `V3-C22` nhưng bản chất vật lý xuyên tick vẫn sai)
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:9-39, 139-154`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:163-190`
- **Evidence**:
  - Trong `source_overlap_v383.py:9-39, 139-154`, `_source_frame_sinr_v319` tích lũy năng lượng/phơi nhiễm phát `rx_rf_exposure_v383` (chỉ dựa trên công suất phát và thời gian trùng lắp) nhưng đến tận thời điểm kết thúc khung mới nhân `rx_rf_exposure_v383` và `desired_w` với `s.gain` tại thời điểm giải mã (`decode-time`).
  - Trong `route_mode == 2` (Neighbor82), `rx_lock == -1` nên các kiểm tra hỏng khung xuyên ranh giới tick (`cross-tick corrupt checks` tại `events_v67.py:163-190`) bị bỏ qua.
- **Root Cause**: Không tích phân tích số `P_tx(t) * G(t) * dt` (received energy) theo từng khoảng thời gian kênh thay đổi, mà tích lũy ở miền phát rồi nhân hệ số kênh tại đúng 1 điểm thời gian cuối khung.
- **Impact**:
  1. **Giải mã ảo xuyên Blackout**: Một khung dữ liệu (ví dụ dài `800 us`) nằm trọn trong vùng blackout (`gain = 0`) suốt `790 us` (98.75% thời lượng phát) nhưng vừa ra khỏi blackout ở ranh giới tick `10 us` cuối cùng sẽ được giải mã với `100% LoS gain` như thể toàn bộ khung đều có đường truyền hoàn hảo.
  2. **Nhiễu ngược thời gian**: Một nút gây nhiễu nằm trong vùng blackout (`gain = 0`) ở tick $k$ nhưng bước ra vùng LoS ở tick $k+1$ sẽ cộng toàn bộ năng lượng phơi nhiễm từ tick $k$ vào nhiễu của tick $k+1$ bằng độ lợi LoS mới!
- **Repro / Counterexample**:
  - Gói DATA dài `800 us` bắt đầu tại `t = 0.999210 s` (trong vùng Manhattan blackout, `gain_tick0 = 0.0`) và kết thúc tại `t = 1.000010 s` (sau ranh giới tick `1.0 s`, UAV thoát blackout, `gain_tick1 = 1e-7`).
  - Tổng `790 us` (98.75%) gói bị che khuất hoàn toàn (SNR = $-\infty$ dB), nhưng tại `t = 1.000010 s`, `_source_frame_sinr_v319` nhân toàn bộ thời lượng bằng `gain_tick1 = 1e-7` -> gói vẫn vượt ngưỡng SINR và được giải mã thành công!

---

### [W3-B-05] Direct PHY ACK vi phạm bán song công (Half-Duplex), ngắt listener bất nhất và làm sai hạch toán năng lượng Listen
- **Severity**: **P1 (High)**
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `PARTIAL_OR_CONTESTED (V3-C10)` + **HỆ LỤY NĂNG LƯỢNG MỚI TRONG V385**
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:261-319`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:251-258`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:25-45`
- **Evidence**:
  - `event_queue_v383.py:261-319`: `_v316_start_source_direct_ack` khởi phát truyền Direct PHY ACK trực tiếp từ hàng đợi ACK riêng mà **không kiểm tra** xem chính nút đó có đang phát khung chính (`ST_TX_DATA` / `ST_TX_HELLO`) hay không — cho phép cùng một transceiver vật lý phát đồng thời hai khung trên một antenna (vi phạm half-duplex).
  - Khi Direct PHY ACK bắt đầu phát, nó ngắt các listener ngay lập tức nhưng **không đặt** `source_listen_poll_due`, trái ngược hoàn toàn với cách `_start_v67` xử lý kênh bận tại `mac_v67.py:251-258`.
  - Tại `radio_energy_v383.py:25-45`, thời lượng phát tổng được cộng đại số `total_us = main_us + ack_us`, sau đó tính thời gian nghe còn lại bằng `listen_s = max(0.0, dt_s - total_us * 1e-6)` (line 39).
- **Root Cause**: Mô hình hóa Direct PHY ACK như một kênh phát song song tách rời khỏi máy trạng thái bán song công của MAC, nhưng lại cộng dồn thời gian phát của nó trực tiếp vào ngân sách wall-clock của radio trong `radio_energy_v383.py`.
- **Impact**:
  - Vật lý RF không hợp lệ (một UAV vừa phát DATA/HELLO vừa phát PHY ACK cùng lúc).
  - Khi `main_us` và `ack_us` chồng lấn nhau về thời gian thực, tổng `main_us + ack_us` lớn hơn thời lượng phát thực tế (thậm chí vượt quá `dt_s`), khiến `listen_s` bị trừ lẹm (under-counted) và `decoded_s` bị cắt cụt sai lệch trong báo cáo tiêu thụ năng lượng vô tuyến.
- **Repro / Counterexample**:
  - Trong một tick `dt = 1000 us` (hoặc cửa sổ đồng thời), nút `r` đang phát khung chính `main_us = 800 us` và đồng thời phát 2 Direct PHY ACK trùng lắp với `ack_us = 400 us`.
  - Thời gian tường (wall-clock) thực sự bận phát chỉ là `800 us` (còn `200 us` nghe), nhưng `total_us = 800 + 400 = 1200 us > 1000 us` -> `radio_energy_v383.py:39` tính `listen_s = 0.0` và tính tiền năng lượng TX vượt quá `dt_s`.

---

### [W3-B-06] Vi phạm đối xứng kênh vật lý (Reciprocity `G(i,j) != G(j,i)`) trong Float32 Slab-Intersection (Chứng minh bằng phản ví dụ thực nghiệm)
- **Severity**: **P1 (High)**
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `UNFIXED_PROVEN_BY_COUNTEREXAMPLE` / `NOT_INDEPENDENTLY_VERIFIED (V3-C24)`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:73, 123-124, 171-238`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/rect_geometry_v234.py:12-75`
  - `tests/test_v385_wave1_red.py:34-55`
- **Evidence**:
  - Tại `phy_v67.py:171-238`, kernel tính riêng rẽ cho từng cặp có hướng `(i, j)` mà không chuẩn hóa thứ tự đầu mút (`min(i,j) -> max(i,j)` hay phản chiếu ma trận tam giác trên).
  - Bên trong `rect_geometry_v234.py:12-75`, phép kiểm tra cắt hộp tòa nhà (rotated-box slab intersection) thực hiện biến đổi tọa độ sang hệ cục bộ của tòa nhà và giải bất đẳng thức `t_min`, `t_max` trên `float32` theo hướng từ `p_start` đến `p_end`. Do sai số làm tròn không đối xứng của `float32` khi đảo dấu `d = p_end - p_start` vs `-d`, điều kiện cắt cạnh/mái tòa nhà cho kết quả `hit(i -> j) != hit(j -> i)`.
  - Bài test `tests/test_v385_wave1_red.py:34-55` không quét đủ các tia tiếp tuyến mép mái tòa nhà trong không gian `float32` nên không bắt được lỗi này.
- **Root Cause**: Không đối xứng hóa đầu vào `(p_a, p_b)` theo thứ tự từ điển hoặc không tính một nửa ma trận (`i < j`) rồi gán `G[j, i] = G[i, j]`.
- **Impact**: Phá vỡ định lý tương hỗ điện từ (Lorentz reciprocity) trên kênh song công TDD 802.11: cùng một cặp UAV-UAV hoặc UAV-GCS tại cùng một thời điểm có thể nhận **LoS ở chiều đi** nhưng **NLoS hoặc 0.0 (chặn hoàn toàn) ở chiều về** — sai lệch từ **12 dB đến $\infty$ dB**, gây rớt ACK 1 chiều giả tạo và làm hỏng Neighbor82 handshake.
- **Repro / Counterexample (Đã chạy kiểm chứng bằng `np.float32` khớp từng phép toán của `rect_geometry_v234.py:12-75`)**:
  - Tòa nhà trong bản đồ `[0, 1000]`: `(cx, cy, half_x, half_y, height) = (500.0, 500.0, 20.0, -20.0, 75.0)` (tức hộp `[480, 520] x [480, 520] x [0, 75]`).
  - Tọa độ `np.float32` hoàn toàn hợp lệ trong bản đồ:
    - `p_i = np.float32([439.05, 502.05, 71.85])` -> chính xác `(439.04998779296875, 502.04998779296875, 71.8499984741211)`
    - `p_j = np.float32([504.70, 466.70, 76.90])` -> chính xác `(504.70001220703125, 466.70001220703125, 76.9000015258789)`
  - Kết quả thực nghiệm `rect_geometry_v234`:
    - Chiều đi `i -> j`: `hit == 1` (NLoS / bị tòa nhà chặn, độ lợi giảm mạnh hoặc bằng `0.0`).
    - Chiều về `j -> i`: `hit == 0` (LoS thông thoáng hoàn toàn).
  - Sai lệch tương hỗ `|G(i,j) - G(j,i)|` lên tới **12 dB – $\infty$ dB**!

---

### [W3-B-07] Bộ lọc bằng chứng mới của GCS (`gcs_novel_evidence_v362`) chặn nhầm dữ liệu tươi khi bật `aoi_ewma`
- **Severity**: **P1 (High)**
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `PARTIAL_OR_CONTESTED (V3-C20)`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:156-203`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:64-77`
- **Evidence**:
  - Khi `aoi_ewma != 0` (mặc định là `True`), phép cập nhật niềm tin bản đồ nhân suy giảm hàm mũ `exp(-eta * dt)` lên các số đếm chứng cứ cũ trước khi cộng chứng cứ mới (`inject_v67.py:64-77`).
  - Do đó, một quan sát hoàn toàn mới (`gen > old_g`) sau khoảng thời gian `dt` có thể cho giá trị sau suy giảm `np_v <= old_pos` (và `nn_v <= old_neg`).
  - Tuy nhiên, tại `mac_delivery_v383.py:181`, việc ghi nhận `gcs_novel_evidence_v362` và tính `gcs_max_gain_v364` vẫn bị chốt cổng bởi điều kiện đơn điệu cũ: `int(np_v) > old_pos or int(nn_v) > old_neg`.
- **Root Cause**: Kế thừa điều kiện so sánh đếm tích lũy không suy giảm từ phiên bản trước khi có EWMA (`aoi_ewma`) mà không xét `gen > old_g`.
- **Impact**: Làm mất tín hiệu phần thưởng (reward signal) về bằng chứng mới và thông tin thu được tại GCS (`gcs_novel_evidence_v362`, `gcs_max_gain_v364`) trong huấn luyện MARL mỗi khi UAV quay lại thăm lại một ô bản đồ sau một khoảng thời gian `dt` khiến EWMA decay kéo tổng xuống nhỏ hơn hoặc bằng giá trị cũ.
- **Repro / Counterexample**:
  - Tại `t = 10 s`, ô bản đồ `c` ở GCS có `old_pos = 10, old_neg = 0, old_g = 10`.
  - Sau `dt = 50 s` (với `exp(-eta * 50) = 0.5`), UAV quét lại ô `c` và thu được 1 phát hiện dương mới (`gen = 60 > old_g`). Giá trị sau EWMA là `np_v = 10 * 0.5 + 1 = 6 <= old_pos (10)`.
  - Khi gói tới GCS, `mac_delivery_v383.py:181` kiểm tra `6 > 10 or 0 > 0` -> `False` -> GCS bỏ qua không cộng `gcs_novel_evidence_v362` và `gcs_max_gain_v364` dù đây là quan sát tươi mới hơn 50 giây!

---

### [W3-B-08] Neighbor82 & Power Control bị khóa cứng trên CPU (`device == 'cpu'`) và cấm `source_dynamic_phy_v330`
- **Severity**: **P1 (High)**
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `UNFIXED` / `NOT_INDEPENDENTLY_VERIFIED (V3-C15)`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/env/mission_v80.py:48-86, 165-193`
- **Evidence**:
  - `mission_v80.py:48-86` và `165-193` ép buộc điều kiện `device == 'cpu'` khi kích hoạt `neighbor82_v377` / `power_mode='learned_both'` và cấm bật `source_dynamic_phy_v330`.
- **Root Cause**: Ràng buộc tạm thời từ quá trình đối chiếu parity CPU chưa được gỡ bỏ hoặc chuyển sang hỗ trợ Warp CUDA và cập nhật PHY động trong tick.
- **Impact**:
  1. **Đóng băng kênh vật lý suốt 1.0 s**: Cấm `source_dynamic_phy_v330` buộc kênh vô tuyến phải giữ nguyên độ lợi `G` trong suốt cả 1 giây mỗi bước điều khiển dù UAV bay 15–20 m/s (di chuyển qua nhiều góc tòa nhà/mái nhà trong 1 s), gây sai lệch lớn so với mô phỏng chuyển động liên tục của `UavNetSim`.
  2. **Chặn huấn luyện GPU**: Không thể chạy quy mô lớn trên CUDA/T4 cho cấu hình chính thức Neighbor82 + learned power control.
- **Repro / Counterexample**:
  - Khởi tạo môi trường `mission_v80` với `neighbor82_v377=True, power_mode='learned_both', device='cuda'` hoặc `source_dynamic_phy_v330=True` -> bị từ chối ngay ở bước validate cấu hình (`ValueError` / assertion).

---

### [W3-B-09] Sự kiện `DSDV_WAITING_POLL_US = 600_000` vẫn được lên lịch cho cả 7 radio trong Neighbor82 dù Waiting-List đã bị tắt
- **Severity**: **P2 (Medium)**
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `NEW_IN_V385` (vá chưa triệt để `V3-C11`)
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:137-139`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:212-213, 256-258`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:119, 126`
- **Evidence**:
  - Trong V385, `event_queue_v383.py:119, 126` đã vô hiệu hóa gắn thẻ waiting-list trong Neighbor82 (`route_mode == 2`), nhưng `reset_v67.py:137-139` vẫn khởi tạo lịch `DSDV_WAITING_POLL_US = 600_000` cho tất cả 7 radio và `events_v67.py:212-213, 256-258` vẫn tiếp tục đánh thức vòng lặp sự kiện mỗi 600 ms chỉ để chạy no-op.
- **Root Cause**: Tắt logic tiêu thụ sự kiện ở `event_queue_v383.py` nhưng quên tắt nguồn sinh/tái lập lịch sự kiện ở `reset_v67.py` và `events_v67.py`.
- **Impact**: Lãng phí ngân sách số sự kiện tối đa mỗi tick (`max_events`) và tăng chi phí vòng lặp DES mỗi 600 ms trên toàn bộ 7 nút dù không thực hiện tác vụ định tuyến nào.
- **Repro / Counterexample**:
  - Chạy Neighbor82 trong 10 giây: có $7 \times \lfloor 10 / 0.6 \rfloor = 112$ sự kiện `DSDV_WAITING_POLL` rỗng bị tiêu thụ vào `max_events` của vòng lặp sự kiện.

---

### [W3-B-10] NumPy Oracle `compute_channel_gain_v67_np` thiếu kiểm tra biên Manhattan Blackout so với Warp `_in_blackout_v67`
- **Severity**: **P2 (Medium)**
- **Reachability**: `SHARED_CORE / TEST_ORACLE`
- **V385_Status**: `NEW_IN_V385`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:52-65` (NumPy reference)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:134-137` (Warp `_in_blackout_v67`)
- **Evidence**:
  - Trong V383/V385, Warp `_in_blackout_v67` (`phy_v67.py:134-137`) đã được bổ sung điều kiện kiểm tra ngoài biên bản đồ (`x < 0 or y < 0 or x >= grid_w * cell_size_m or y >= grid_w * cell_size_m`) để trả về `0` (không nằm trong ô blackout).
  - Tuy nhiên, hàm tham chiếu NumPy `compute_channel_gain_v67_np` (`phy_v67.py:52-65`) **không có** kiểm tra ngoài biên này, vẫn tính chỉ số ô bằng phép chia lấy nguyên và truy cập mảng (với tọa độ âm như `x = -10.0`, NumPy indexing âm còn wrap-around sang mép đối diện của mảng blackout!).
- **Root Cause**: Cập nhật chỉ áp dụng trên Warp kernel mà quên đồng bộ với hàm tham chiếu NumPy trong cùng file.
- **Impact**: Làm sai lệch hàm đối chiếu (test oracle) giữa CPU NumPy và Warp PHY bất cứ khi nào một nút hoặc bài test kiểm tra tọa độ ở mép/ngoài biên bản đồ.
- **Repro / Counterexample**:
  - Với `grid_w = 100, cell_size_m = 10.0`, ô `(99, 1)` là blackout (`blackout[99, 1] == 1`).
  - Tại vị trí `x = -10.0, y = 10.0`: Warp `_in_blackout_v67` trả về `0` (ngoài biên), trong khi `compute_channel_gain_v67_np` tính `ix = -1, iy = 1` và đọc `blackout[-1, 1] == blackout[99, 1] == 1` -> kết luận nhầm là blackout (`gain = 0.0`).

---

### [W3-B-11] Lệch pha `328 us` giữa `hello_rx_at_us` (TX start) và `route_expiry` (TX end) làm hết hạn láng giềng sớm
- **Severity**: **P2 (Medium)**
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `PARTIAL_OR_CONTESTED (V3-C25)`
- **File:Line**:
  - `scripts/gpu/one_hop_world_v365.py:50-59`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:179`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py:288, 293`
- **Evidence**:
  - `hello_rx_at_us` được ghi dấu thời gian tại thời điểm **bắt đầu phát** HELLO (`mac_v67.py:179`), trong khi `route_expiry` được tính cộng TTL từ thời điểm **kết thúc nhận** HELLO (`routing_v312.py:288, 293`). Với khung HELLO 82 byte (thời lượng truyền `328 us`), hai mốc thời gian này lệch nhau đúng `328 us`.
  - Tại `one_hop_world_v365.py:50-59`, phép kiểm tra láng giềng hợp lệ lại dùng `hello_rx_at_us` để tính tuổi đường đi.
- **Root Cause**: Không thống nhất mốc chuẩn thời gian (đều lấy `rx_end_us` theo đúng hành vi nhận gói của tầng mạng trong `UavNetSim`).
- **Impact**: Che khuất (mask out) các tuyến láng giềng thực chất vẫn còn hạn trong `328 us` cuối của mỗi chu kỳ HELLO TTL, gây rớt gói hoặc đổi đích chọn không cần thiết ở vùng biên chu kỳ.
- **Repro / Counterexample**:
  - HELLO 82 byte phát lúc `t = 0 us`, kết thúc nhận lúc `t = 328 us`. Với `TTL = 3_000_000 us`: `route_expiry = 3_000_328 us`, nhưng `hello_rx_at_us + TTL = 3_000_000 us`. Trong khoảng `t ∈ [3_000_000, 3_000_328)` us, tuyến bị coi là hết hạn sớm `328 us`.

---

### [W3-B-12] Sai lệch CW Backoff (`cw_inclusive_upper = 1`) và đếm dư `stats_retry` ở lần timeout cuối cùng (+25%)
- **Severity**: **P2 (Medium)**
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `PARTIAL_OR_CONTESTED (V3-C16 & V3-C26)`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/runtime_v67.py:77`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:48-50`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:351-355, 382-386`
- **Evidence**:
  - **CW Backoff (`V3-C16`)**: `runtime_v67.py:77` đặt mặc định `cw_inclusive_upper = 1`, khiến `mac_storage_v383.py:48-50` bốc số slot backoff trong `[0, CW]` ($CW+1$ giá trị) thay vì `randint(0, CW - 1)` ($CW$ giá trị) như `third_party/UavNetSim`.
  - **Đếm dư `stats_retry` (`V3-C26`)**: Tại `events_v67.py:351-355` và `382-386`, khi hết thời gian chờ ACK (`ACK timeout`), kernel tăng `stats_retry` **trước** hoặc bất kể `ret == max_retx` (lần hết hạn cuối dẫn đến drop gói chứ không thực sự truyền lại).
- **Root Cause**: Hai bất nhất nhỏ về biên trên phân phối backoff và thứ tự tăng biến thống kê trước khi kiểm tra điều kiện drop.
- **Impact**:
  - Kỳ vọng thời gian backoff tăng thêm $+0.5$ slot mỗi lần tranh chấp so với `UavNetSim`.
  - Với `max_retx = 4`, mỗi gói bị rớt do hết số lần thử lại bị tính `stats_retry = 5` thay vì `4` (**thổi phồng chỉ số retry thêm +25%**).
- **Repro / Counterexample**:
  - Một gói `PKT_DATA` truyền 1 lần đầu + 4 lần retry (tổng 5 lần phát, 4 lần retry thực tế) đều mất ACK. Ở lần timeout thứ 5 (`ret == 4 == max_retx`), gói bị hủy nhưng `stats_retry` vẫn tăng lên `5`.

---

### [W3-B-13] Năng lượng RX đa kênh (`source_multichannel == 1`) tính sai `busy_rf_w` xuyên kênh trực giao và bỏ qua `radio_alive`
- **Severity**: **P2 (Medium)**
- **Reachability**: `CONDITIONAL / MULTICHANNEL`
- **V385_Status**: `NEW_IN_V384_V385`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:26-38, 96-102`
- **Evidence**:
  - Tại `source_overlap_v383.py:26-38`, `busy_rf_w` được tính bằng `max(p_ch1, p_ch6, p_ch11)` bất kể nút nhận đang lắng nghe trên kênh nào.
  - Tại `_accumulate_rf_v383` (`source_overlap_v383.py:96-102`), vòng lặp cộng công suất phát từ các nút `other` không kiểm tra `radio_alive[e, other]`.
- **Root Cause**: Gom chung cả 3 kênh trực giao (CH1, CH6, CH11) vào một biến đo độ bận kênh vật lý duy nhất để trừ năng lượng RX, và thiếu cổng `radio_alive`.
- **Impact**: Khi bật `source_multichannel == 1`, một radio đang nghe trên CH1 vẫn bị tính tiền năng lượng thu (RX power) chỉ vì có nút khác đang phát trên CH6 hoặc CH11 (trực giao hoàn toàn). Nếu có trạng thái tàn dư của nút đã hết pin (`radio_alive == 0`), công suất của nó vẫn bị cộng vào nền RF.
- **Repro / Counterexample**:
  - Bật `source_multichannel = 1`. Nút A nghe trên CH1 (không có ai phát trên CH1). Nút B phát trên CH6 với công suất thu được tại A vượt ngưỡng CCA. `busy_rf_w = max(0, p_ch6, 0) = p_ch6` -> Nút A bị trừ năng lượng RX trên CH1 dù kênh CH1 hoàn toàn im lặng.

---

### [W3-B-14] Các lỗi tồn đọng trên nhánh Legacy / Shared Core (Thứ tự `ST_TX_ACK`, trùng dòng `q_expiry`, `_sum_interf_v67` sai kênh, DSDV purge loop, hardcode `r == 6`)
- **Severity**: **P2 (Medium)**
- **Reachability**: `LEGACY / SHARED_CORE`
- **V385_Status**: `UNFIXED (V3-C19 & V3-C18 phần phụ)`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:77, 87, 101, 230-234`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:57, 64`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py:140-141`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/gcs_rf_v323.py:18`
- **Evidence**:
  1. `event_finish_v383.py:77, 87, 101`: Trong nhánh hoàn tất `ST_TX_ACK`, `s.state = ST_IDLE` được gán trước khi gọi `_frame_airtime_v67`, làm hàm tính thời lượng khung đọc nhầm trạng thái `ST_IDLE`.
  2. `event_finish_v383.py:230-234`: Dòng gán `q_expiry` bị lặp trùng và `next_pid += 1` bị tăng dư thừa.
  3. `mac_v67.py:57, 64`: `_sum_interf_v67` vẫn dùng kênh chính thay vì kênh ACK khi `rx_lock_direct_ack == 1`.
  4. `routing_v312.py:140-141`: Trong DSDV cổ điển (`route_mode == 1`), khi xóa tuyến hết hạn (`purge`), hàm đặt lại bộ đếm kích hoạt cập nhật vô hạn mỗi 2 giây ngay cả khi topology không đổi.
  5. `gcs_rf_v323.py:18`: Hardcode chỉ số GCS là `r == 6` thay vì `dims.n_uav` / `dims.gcs_id`, sẽ sai ngay khi thay đổi số lượng UAV khác 6.
- **Root Cause**: Nợ kỹ thuật chưa được dọn dẹp đồng bộ trong đợt refactor tách file `*_v383.py`.
- **Impact**: Ảnh hưởng trực tiếp đến mọi kịch bản chạy DSDV cổ điển (`route_mode == 1`), đa kênh, hoặc mở rộng số lượng UAV $N \neq 6$.
- **Repro / Counterexample**:
  - Cấu hình `n_uav = 8` (GCS ở `r = 8`): `gcs_rf_v323.py:18` kiểm tra `r == 6` nên áp dụng đặc tính RF của GCS nhầm cho UAV số 6 thay vì GCS số 8.

---

## 3. Bảng tổng hợp kiểm toán Concurrency / Warp Race & Overflow

| Hạng mục kiểm toán | Cơ chế trong V385 | Trạng thái & Rủi ro | Mã lỗi liên quan |
|---|---|---|---|
| **Warp Thread Concurrency (Multi-Env)** | Mỗi Warp thread xử lý 1 environment `e` độc lập; bên trong 1 env là vòng lặp tuần tự `for r in range(dims.n_radio)`. | Không có data race liên-thread giữa các `e`, **nhưng** có **radio-index race/ordering bias** trong cùng 1 env tại mốc `t_min`. | `W3-B-03` |
| **Queue Overflow & Priority ACK Eviction (`V3-C18`)** | `_qpush_v67` đá gói `PKT_DATA` cuối hàng đợi khi `q_cnt >= q_cap` để nhường cho `PKT_E2E_ACK`. | **Hỏng nặng (P0)**: Không xóa `pending_valid` -> deadlock 10 s; không xóa `pdr_seq_v308` -> orphan cohort; vô dụng trên GCS. | `W3-B-01` |
| **Payload Overflow (Data-Mule Top-K)** | `inject_v67.py` chia quota cứng `peer_quota = 15` khi `own + peer > 62`. | **Hồi quy (P1)**: Lãng phí 75.8% dung lượng gói khi `own == 0, peer > 62`; không xoay vòng theo packet seq. | `W3-B-02` |
| **Event Budget Overflow (`max_events`)** | `DSDV_WAITING_POLL_US = 600_000` vẫn chạy cho 7 radio trong Neighbor82. | **Lãng phí (P2)**: Tiêu thụ 112 sự kiện rỗng/10 s, tăng nguy cơ chạm trần `max_events`. | `W3-B-09` |
| **Energy Accounting Overflow (`total_us > dt_s`)** | `radio_energy_v383.py` cộng đại số `main_us + ack_us` từ Direct PHY ACK vi phạm half-duplex. | **Sai số (P1)**: `listen_s` bị cắt về `0.0` và tổng thời gian TX vượt `dt_s`. | `W3-B-05` |
| **Reciprocity & Float32 Boundary (`V3-C24`)** | `phy_v67.py` tính riêng `G(i,j)` và `G(j,i)` bằng `rect_geometry_v234.py` trên `float32`. | **Đã chứng minh vi phạm (P1)**: Phản ví dụ trong `[0, 1000]` cho `hit(i->j)=1`, `hit(j->i)=0`. | `W3-B-06` |

---

## 4. Thứ tự ưu tiên khắc phục đề xuất cho V386 (Triage Order)

1. **Khẩn cấp (P0 — Chặn phát hành)**:
   - **`W3-B-01`**: Khi `_qpush_v67` evict một `PKT_DATA`, bắt buộc đồng bộ giải phóng `pending_valid[e, r, p_idx] = 0` và đánh dấu/gỡ bản ghi PDR; đồng thời thiết kế hàng đợi riêng (hoặc bảo lưu slot) cho `PKT_E2E_ACK` trên cả UAV và GCS.
2. **Ưu tiên cao (P1 — Ảnh hưởng trực tiếp đến kết quả khoa học & MARL)**:
   - **`W3-B-02`**: Sửa quota động `peer_cap = max(peer_quota, K - own_count)` trong `inject_v67.py` và bổ sung test `own=0, peer=63` vào `test_v384_data_mule_topk.py`.
   - **`W3-B-06`**: Chuẩn hóa thứ tự đầu mút hoặc tính tam giác trên `i < j` rồi gán `G[j, i] = G[i, j]` trong `phy_v67.py`, thêm phản ví dụ `p_i/p_j` vào bộ test hồi quy.
   - **`W3-B-07`**: Mở khóa `gcs_novel_evidence_v362` và `gcs_max_gain_v364` theo `gen > old_g` khi `aoi_ewma != 0`.
   - **`W3-B-03`**: Tách pha vòng lặp sự kiện tại `t_min` (Pha 1: Finish TX/ACK -> Pha 2: Listen/CCA -> Pha 3: Start TX/ACK).
   - **`W3-B-04` & `W3-B-05`**: Tích phân năng lượng thu theo `G(t)` trên từng đoạn tick (hoặc kiểm tra corrupt xuyên tick cho mode 2) và cưỡng chế bán song công + hợp nhất khoảng thời gian (union interval) khi hạch toán `radio_energy_v383.py`.
   - **`W3-B-08`**: Gỡ khóa `device == 'cpu'` và hỗ trợ `source_dynamic_phy_v330` cho Neighbor82.
3. **Ưu tiên trung bình (P2 — Độ trung thực UavNetSim & bảo trì)**:
   - **`W3-B-09` .. `W3-B-14`**: Tắt `DSDV_WAITING_POLL` ở mode 2, đồng bộ bounds check cho `compute_channel_gain_v67_np`, thống nhất mốc `rx_end_us` cho `hello_rx_at_us`, chỉnh `cw_inclusive_upper = 0` và `stats_retry`, sửa `busy_rf_w` theo kênh đang nghe, và dọn các lỗi legacy/hardcode `r == 6`.
