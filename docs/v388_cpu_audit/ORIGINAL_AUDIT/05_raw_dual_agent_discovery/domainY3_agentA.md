# Báo Cáo Kiểm Toán Độc Lập V387 — Domain Y3 (Phase 1 Discovery Agent A)

**Phạm vi:** Networking Stack (IEEE 802.11 CSMA/CA MAC, PHY/SINR & Reciprocity, Power Control, Priority E2E_ACK Queue, Data-Mule Top-K Packing, Event Scheduler Fairness, Radio Energy, DSDV/Neighbor82) đối chiếu trực tiếp `third_party/UavNetSim/`.
**Mã nguồn kiểm toán (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v387/V387_FULL_SOURCE_97_ISSUE_CPU_EVIDENCE_20261210/SOURCE`
**Ngày lập báo cáo:** 2026-12-10

---

## 1. Tóm Tắt Điều Hành (Executive Summary)

Kiểm toán độc lập toàn bộ phân hệ mạng trên phiên bản **V387** (đặc biệt kiểm tra 3 tệp kernel mạng vừa sửa: `inject_v67.py`, `mac_storage_v383.py`, `phy_v67.py`, cùng toàn bộ các kernel mạng còn lại và `third_party/UavNetSim/`) ghi nhận **16 vấn đề còn mở hoặc sửa chưa triệt để trên V387** (`Y3-A-01` đến `Y3-A-16`):

| Phân loại | Số lượng | Chi tiết mã lỗi |
|---|---|---|
| **Severity P1 (High)** | **11** | `Y3-A-01`, `Y3-A-04`, `Y3-A-05`, `Y3-A-06`, `Y3-A-07`, `Y3-A-08`, `Y3-A-09`, `Y3-A-10`, `Y3-A-11`, `Y3-A-12`, `Y3-A-16` |
| **Severity P2 (Medium)** | **5** | `Y3-A-02`, `Y3-A-03`, `Y3-A-13`, `Y3-A-14`, `Y3-A-15` |
| **Bug_Class `CODE_BUG`** | **13** | `Y3-A-01`–`Y3-A-09`, `Y3-A-12`, `Y3-A-13`, `Y3-A-15`, `Y3-A-16` |
| **Bug_Class `RESEARCH_DESIGN`** | **3** | `Y3-A-10`, `Y3-A-11`, `Y3-A-14` |
| **Reachability `ACTIVE_NEIGHBOR82`** | **12** | `Y3-A-01`–`Y3-A-06`, `Y3-A-09`–`Y3-A-11`, `Y3-A-13`–`Y3-A-15` |
| **Reachability `SHARED_CORE`** | **3** | `Y3-A-07`, `Y3-A-08`, `Y3-A-12` |
| **Reachability `LEGACY`** | **1** | `Y3-A-16` |

---

## 2. Bảng Xác Minh 3 Bản Vá Mạng Mới Của V387

| Tệp mạng vừa sửa ở V387 | Nội dung bản vá V387 | Trạng thái kiểm chứng độc lập |
|---|---|---|
| `phy_v67.py:195-238` (`290 LOC`) | Sắp xếp tọa độ đầu mút vật lý `(ax,ay,az) <= (bx1,by1,bz1)` cho **cả 5 mode vật cản (`0..4`)**, áp dụng cho cả tòa nhà hộp (`_segment_hits_rect3d_height_v251`, `_roof_loss_rect_v250`) lẫn vật cản trụ (`fx,fy = ax-bx, ay-by`; `z_lo,z_hi = az + t*dz`). | **VERIFIED_FIXED** trên Warp kernel (cả 5 mode `0..4` đều đối xứng và bất biến hoán vị chỉ số nút). |
| `inject_v67.py:486-504` (`550 LOC`) | Biến `peer_quota` thành mức sàn tối thiểu (`if own_eligible < dims.k_entries - peer_quota: peer_quota = dims.k_entries - own_eligible`), xóa bỏ lãng phí 75.8% dung lượng gói khi `own == 0`. Đã xác minh `_pack_pending_entry_v276:270-274` **có sẵn** bộ lọc `gen <= ack_origin_gen` và `_inflight_covers_v305 != 0` nên không đóng gói trùng ô đã ACK/in-flight. | **PARTIAL_FIX_GAP**: Đóng phần work-conserving quota & lọc ACK/inflight, nhưng tệp phình lên **550 LOC (> 500 LOC)** và tie-break dòng 294/337/343 vẫn xoay theo giây `now // 1_000_000` (`Y3-A-03`). |
| `mac_storage_v383.py:78-100` (`232 LOC`) | Bỏ guard toàn cục theo `state`, thay bằng bảo vệ `p == 0` khi `state in (ST_DIFS, ST_BACKOFF, ST_SIFS)` để cho phép đẩy DATA ở đuôi hàng đợi (`p >= 1`). | **PARTIAL_FIX_GAP**: Còn 2 lỗi bảo vệ contending slot (`p >= 1` khi `p=0` unroutable và `ST_IDLE` với `frozen==1` -> `Y3-A-01`), cộng thêm chưa có fallback GCS thực tế và `v313_censored_unreceived_at_reset` (`Y3-A-02`). |

---

## 3. Chi Tiết 16 Phát Hiện Kiểm Toán Trên V387 (`Y3-A-01` – `Y3-A-16`)

### [Y3-A-01] Guard `not (protects_head and p == 0)` trong `mac_storage_v383.py:86-100` bỏ sót 2 tình huống thực tế: contending slot ở `p >= 1` và gói đầu đang `ST_IDLE` với `frozen == 1`

- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `PARTIAL_FIX_GAP`
- **Prior_V386_ID:** `V386-X3-A-01`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:86-100`
  - Đối chiếu: `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:93-135` (`_select_routable_slot_v67`)
- **Evidence:**
  ```python
  # mac_storage_v383.py:89-100
  for p in range(cnt-1, -1, -1):
      ph = int(s.q_order[e, r, p])
      protects_head=(int(s.state[e,r])==ST_DIFS or
                     int(s.state[e,r])==ST_BACKOFF or
                     int(s.state[e,r])==ST_SIFS)
      if (s.q_used[e, r, ph] != wp.uint8(0)
              and int(s.q_type[e, r, ph]) == PKT_DATA
              and ph != int(s.active_slot[e, r])
              and not (protects_head and p==0)):
          victim_pos = p
          victim_phys = ph
          break
  ```
- **Root Cause:**
  1. **`p == 0` không phải lúc nào cũng là gói đang tranh chấp:** `_select_routable_slot_v67` (`mac_v67.py:93-135`) bỏ qua các gói đã hết hạn hoặc mất tuyến (`route_hop < 0` / `route_expiry <= now`) để chọn gói routable đầu tiên ở vị trí `p >= 1`. Nếu `p == 0` là gói unroutable và `p == 1` là gói `PKT_DATA` đang đếm `ST_DIFS`/`ST_BACKOFF` (`active_slot == -1`), điều kiện `not (protects_head and p == 0)` **vẫn cho phép đẩy chính gói ở `p == 1`**!
  2. **Không bảo vệ trạng thái `ST_IDLE` khi `frozen == 1` (`backoff_rem > 0`, `active_slot == -1`):** Khi một khung DATA từ peer đến trên cùng kênh, radio `r` bị đóng băng backoff và chuyển từ `ST_BACKOFF` về `ST_IDLE` với `frozen[e, r] = 1, backoff_rem[e, r] > 0`. Ngay khi khung DATA đó kết thúc giải mã và gọi `_qpush_v67(PKT_E2E_ACK)`, vì `s.state[e, r] == ST_IDLE`, biến `protects_head` bằng `False` -> nếu `q_cap == 1` (hoặc chỉ còn 1 gói `PKT_DATA` ở `p == 0`), `_qpush_v67` đẩy gói đang đóng băng backoff ra ngoài mà **không xóa `frozen`/`backoff_rem`**, khiến `PKT_E2E_ACK` thừa hưởng trái phép phần backoff còn dư của gói bị xóa.
- **Impact:** Phá vỡ tính toàn vẹn máy trạng thái CSMA/CA ở 2 tình huống cạnh tranh hàng đợi thực tế (mất tuyến tạm thời ở đầu hàng đợi hoặc đóng băng backoff đồng kênh).

---

### [Y3-A-02] Không có cơ chế fallback eviction thực tế trên GCS khi đầy `PKT_E2E_ACK`, và `pdr_seq_v308` vẫn gây đếm nhầm `v313_censored_unreceived_at_reset`

- **Severity:** P2
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `PARTIAL_FIX_GAP`
- **Prior_V386_ID:** `V386-X3-A-02`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:88-120`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:54-59`
  - Đối chiếu test: `tests/test_v387_x3_c01_ack_no_starve.py:1, 11-12, 31`
- **Evidence:**
  1. `mac_storage_v383.py:95` chỉ tìm nạn nhân có `int(s.q_type[e, r, ph]) == PKT_DATA`. Đáng chú ý, bài test mới `tests/test_v387_x3_c01_ack_no_starve.py:11-12, 31` tuyên bố *"including GCS"*, nhưng lại **bơm giả 2 gói `PKT_DATA` vào hàng đợi của GCS (`radio=2`)**! Trong vận hành Neighbor82 thực tế, GCS không bao giờ tạo hay chuyển tiếp `PKT_DATA` (100% hàng đợi GCS là `PKT_E2E_ACK`), nên khi GCS nghẽn, vòng lặp luôn trả về `victim_pos = -1` và drop `PKT_E2E_ACK` mới thay vì thay thế ACK cũ hơn có cùng `dst`.
  2. Gói `PKT_DATA` gửi GCS bị evict cục bộ vẫn giữ `pdr_seq_v308 > 0` đến hết 10 giây; nếu reset xảy ra trong khoảng này, `reset_v67.py:58-59` cộng nhầm vào `v313_censored_unreceived_at_reset`.
- **Root Cause:** Thiếu nhánh fallback đẩy `PKT_E2E_ACK` cũ nhất cùng `dst` trên GCS, và chưa phân biệt gói "đã evict cục bộ" với gói "đang in-flight" khi tổng kết censoring cuối episode.

---

### [Y3-A-03] `inject_v67.py` vi phạm giới hạn `<= 500 LOC` (550 LOC) và xoay tie-break thô theo giây (`now // 1_000_000`) trái với docstring

- **Severity:** P2
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `PARTIAL_FIX_GAP`
- **Prior_V386_ID:** `V386-X3-A-05` (`W3-C16`)
- **Bug_Class:** `CODE_BUG`
- **File:Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:288, 294, 337, 343` (tổng **550 LOC**)
- **Evidence:**
  - Bản vá V387 thêm 14 dòng vào `inject_v67.py` nâng tổng độ dài lên **550 LOC** (vượt trần chuẩn 500 LOC/module) thay vì tách `_pack_mule_tier_topk_v384` ra module riêng.
  - Dòng 288 ghi chú `# ties rotate source order by packet sequence to avoid fixed-ID bias.`, nhưng cả 3 vị trí xoay vòng (dòng 294, 337, 343) đều dùng `int(s.now[e]) // 1000000` thay vì `int(s.next_seq[e])`.
- **Root Cause:** Không đồng bộ biểu thức xoay tie-break với chú thích thiết kế và không tách module packer.
- **Impact:** Mọi gói DATA bơm trong cùng một giây đều chịu chung thứ tự ưu tiên `org`/`cid` cố định khi đồng hạng `gen`; giảm khả năng bảo trì module.

---

### [Y3-A-04] `radio_energy_v383.py:40` trừ `total_us` cộng dồn khỏi `dt_s` mâu thuẫn với `rx_decoded_airtime_us` hợp nhất (union)

- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `OPEN_UNFIXED`
- **Prior_V386_ID:** `V386-X3-A-04` (`W4-C01`)
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:39-44`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:67, 86-102`
- **Evidence:**
  ```python
  # radio_energy_v383.py:39-44
  if dims.radio_listen_energy!=0:
      listen_s=wp.max(0.0,dt_s-float(total_us)*1.e-6)
      decoded_s=wp.min(listen_s,wp.max(0.0,float(net.rx_decoded_airtime_us[e,u])*1.e-6))
      listen_j=idle_w*listen_s+(rx_w-idle_w)*decoded_s
  ```
- **Root Cause:** Trong mode-2, `total_us` cộng dồn cả `ST_TX` lẫn direct PHY ACK chồng lấn (`total_us > tx_union_us`), trong khi `source_overlap_v383.py:67,86-102` tính `rx_decoded_airtime_us` trên tập hợp bù `not rx_txing` (tức `dt_s - tx_union_s`). Trừ `total_us` làm trừ kép khoảng chồng lấn và cắt xén sai `listen_s`/`decoded_s`. (Sửa dùng `tx_union_us` là sửa lỗi hạch toán nội bộ, hoàn toàn không thay đổi sidecar ACK của UavNetSim.)
- **Impact:** Thiếu hụt năng lượng nghe/rỗi (`radio_listen_energy_j`) ở các bước có chồng lấn TX và PHY ACK.

---

### [Y3-A-05] Thiên lệch theo thứ tự chỉ số radio (`for r in range(dims.n_radio)`) tại cùng mốc `t_min` trong `_step_v67_lane`

- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `OPEN_UNFIXED`
- **Prior_V386_ID:** `V386-X3-A-08` (`W3-C02`)
- **Bug_Class:** `CODE_BUG`
- **File:Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:296-306, 308-413`
- **Evidence:** Loop 1 (296-306) gộp finish TX, finish direct ACK và start direct ACK trong cùng vòng `for r`; Loop 2 (308-413) gộp `_start_v67(r)` và `_arm_idle_v67(r)` trong cùng vòng `for r`.
- **Root Cause:** Không tách hàng rào 3 pha tuần tự (Phase 1: all finishes -> Phase 2: all timers/starts -> Phase 3: all idle re-arms) tại cùng `t_min`.
- **Impact:** Vi phạm tính công bằng theo hoán vị chỉ số UAV (`radio-ID fairness`).

---

### [Y3-A-06] `_v316_start_source_direct_ack` đóng băng/hủy ngay `ST_DIFS`/`ST_BACKOFF` của listener, bỏ qua `listen()` 1 µs và `wait_idle_channel()` 20 µs của UavNetSim

- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `OPEN_UNFIXED`
- **Prior_V386_ID:** `V386-X3-A-09` (`W3-C04`)
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:305-317`
  - Đối chiếu UavNetSim: `third_party/UavNetSim/mac/csma_ca.py:188-209`
- **Evidence:** Dòng 305-317 chuyển thẳng listener từ `ST_DIFS`/`ST_BACKOFF` sang `ST_IDLE` ngay tại `now` (hủy cả trường hợp `deadline == now`) và cho phép re-arm ngay lập tức khi ACK kết thúc thay vì thăm dò theo lưới `SLOT_DURATION = 20 µs`.
- **Root Cause:** Bỏ qua cơ chế `source_listen_poll_due` vốn đã có ở `_start_v67`.
- **Impact:** Lệch xác suất va chạm và thời điểm tranh chấp kênh so với `CsmaCa` của UavNetSim.

---

### [Y3-A-07] `_accumulate_rf_v383` và `_source_overlap_energy_v384` thiếu kiểm tra `s.radio_alive[e, other]`

- **Severity:** P1
- **Reachability:** `SHARED_CORE`
- **V387_Status:** `OPEN_UNFIXED`
- **Prior_V386_ID:** `V386-X3-A-07` (`W3-C06`)
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:15-38, 71-95`
  - Đối chiếu: `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:51, 143`
- **Evidence:** Hai vòng lặp `for other in range(n):` trong `source_overlap_v383.py` không kiểm tra `s.radio_alive[e, other] == wp.uint8(0)`.
- **Root Cause:** Quên kiểm tra trạng thái sống của máy phát; nếu radio chết giữa `ST_TX`/`direct_ack_end` mà `gain` chưa bị xóa (ví dụ `set_radio_alive` trực tiếp hoặc cache gain 100 ms trong `source_dynamic_phy_v330`), radio chết trở thành nguồn nhiễu vĩnh viễn.
- **Impact:** Hỏng SINR và thổi phồng `rx_decoded_airtime_us`.

---

### [Y3-A-08] `WarpParallelMissionV80.__init__` ghi đè vô điều kiện `dims.ack_tx_power_w = 0.1`, vô hiệu hóa nhánh thừa kế `ack_tx_w_v383` khi `tx_power_w != 0.1`

- **Severity:** P1
- **Reachability:** `SHARED_CORE`
- **V387_Status:** `OPEN_UNFIXED`
- **Prior_V386_ID:** `V386-X3-A-06`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:139`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/ack_rf_v383.py:6`
- **Evidence:** `mission_v80.py:139` luôn gán `self.network.dims.ack_tx_power_w = float(params.ack_power_w_v373)` (`0.1`), khiến nhánh `else tx_p` của `ack_tx_w_v383` không bao giờ chạy trong `WarpParallelMissionV80`.
- **Root Cause:** Không kiểm tra điều kiện override ACK power trước khi ghi đè giá trị mặc định `0.0`.
- **Impact:** Mọi thí nghiệm cố định `tx_power_w != 0.1` trên `WarpParallelMissionV80` đều phát ACK ở `0.1W`.

---

### [Y3-A-09] Bộ đếm DSDV `waiting_list` 600 ms (`dsdv_purge_due[e, r + n_radio]`) vẫn kích hoạt trong Neighbor82

- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `OPEN_UNFIXED`
- **Prior_V386_ID:** `V386-X3-A-10` (`W3-C10`)
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:137-139`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:214-215, 258-260`
- **Evidence:** `reset_v67.py:139` thiếu điều kiện `and dims.neighbor82_v377 == 0` cho `DSDV_WAITING_POLL_US = 600_000`.
- **Root Cause:** Sót điều kiện khi tắt timer DSDV không dùng trong Neighbor82.
- **Impact:** Lãng phí ~14.000 sự kiện vô ích/episode/world và gọi thừa `_source_overlap_energy_v384`.

---

### [Y3-A-10] Direct PHY ACK phát song song với `ST_TX` (full-duplex tự gây nhiễu) trong giao thức tùy chỉnh Neighbor82

- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `OPEN_UNFIXED`
- **Prior_V386_ID:** `V386-X3-A-11` (`W3-C03`)
- **Bug_Class:** `RESEARCH_DESIGN`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:257-264`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:261-285`
  - Đối chiếu UavNetSim: `third_party/UavNetSim/routing/dsdv/dsdv.py:201-207`, `phy/phy.py:17-23`, `mac/csma_ca.py:104-118`, `phy/channel.py:75-102`
- **Evidence:** Đối chiếu UavNetSim xác nhận chế độ DSDV gốc thực sự có quirk SimPy bỏ qua `channel_states[tx]` khi gọi `phy.unicast(ack_packet)` (hợp lệ cho parity DSDV `neighbor82_v377 == 0`), nhưng giữ nguyên trong giao thức tùy chỉnh Neighbor82 (`neighbor82_v377 == 1`) làm radio 802.11b đơn ăng-ten vừa phát DATA vừa phát PHY ACK và tự gây nhiễu lên chính mình.
- **Root Cause:** Dùng chung nhánh `if dims.route_mode == 2:` cho cả DSDV và Neighbor82.
- **Impact:** Hành vi full-duplex phi vật lý trong các thí nghiệm Neighbor82.

---

### [Y3-A-11] `GPUWorldV80Params.validate()` vẫn khóa cứng Neighbor82, Power Control và Radio Listen Energy chỉ chạy trên `device == 'cpu'`

- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `OPEN_UNFIXED`
- **Prior_V386_ID:** `V386-X3-A-12`
- **Bug_Class:** `RESEARCH_DESIGN`
- **File:Line:** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:54-59, 75-101`
- **Evidence:** Tất cả các điều kiện kiểm định cho `neighbor82_v377`, `ack_power_w_v373`, `gcs_hello_power_w_v373`, `radio_listen_energy_v345`, `data_power_control_v343` vẫn ép `self.device == 'cpu'`.
- **Root Cause:** Chưa mở khóa và xác minh parity CUDA.
- **Impact:** Chặn hoàn toàn việc chạy huấn luyện MARL Neighbor82 V387 trên GPU CUDA.

---

### [Y3-A-12] `_deliver_data_v67` so sánh thô `int(np_v) > old_pos` trên giá trị EWMA Q8 khi `aoi_ewma == 1` và `static_raw_count == False`

- **Severity:** P1
- **Reachability:** `SHARED_CORE`
- **V387_Status:** `OPEN_UNFIXED`
- **Prior_V386_ID:** `V386-X3-A-13`
- **Bug_Class:** `CODE_BUG`
- **File:Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:181-203`
- **Evidence:** Khi `aoi_ewma == 1` và `static_raw_count == False`, `_deliver_data_v67` cộng trực tiếp chênh lệch Q8 (nhân 256×) vào `gcs_max_gain_v364`/`peer_max_gain_v364` và bỏ sót quan sát mới bị suy giảm có `np_v <= old_pos`.
- **Root Cause:** Chưa đồng bộ thang UQ8.8 như đã làm trong `mission_v288.py`.
- **Impact:** Thổi phồng 256× chỉ số max-gain ở các cấu hình bật `aoi_ewma=1, static_raw_count=False`.

---

### [Y3-A-13] `stats_retry` đếm thừa lần hết hạn retry cuối cùng (retry-exhaustion drop)

- **Severity:** P2
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `OPEN_UNFIXED`
- **Prior_V386_ID:** `V386-X3-A-14` (`W3-C13`)
- **Bug_Class:** `CODE_BUG`
- **File:Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:353-357, 384-388`
- **Evidence:** Tăng `stats_retry` trước khi kiểm tra `if ret >= dims.max_retx:` để drop gói.
- **Root Cause:** Không đặt `wp.atomic_add(s.stats_retry, e, 1)` vào nhánh `else:` khi thực sự truyền lại.
- **Impact:** Đếm thừa `+1` retry cho mỗi gói bị drop vì cạn retry.

---

### [Y3-A-14] Mặc định `cw_inclusive_upper = 1` rút backoff `[0, CW]` (32 slot, kẹp trần 1023) thay vì `[0, CW - 1]` (31 slot, không kẹp trần) của UavNetSim

- **Severity:** P2
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `OPEN_UNFIXED`
- **Prior_V386_ID:** `V386-X3-A-15`
- **Bug_Class:** `RESEARCH_DESIGN`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py:77`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:47-50`
  - Đối chiếu UavNetSim: `third_party/UavNetSim/mac/csma_ca.py:68-70`
- **Evidence:** Warp rút `[0, cw]` (32 giá trị ở `cw_min=31`), trong khi UavNetSim dùng `randint(0, contention_window - 1)` (31 giá trị).
- **Root Cause:** Mặc định theo IEEE 802.11 chuẩn thay vì khớp `csma_ca.py:70`.
- **Impact:** Lệch +0.5 slot backoff trung bình ở lần thử đầu khi đối chiếu trực tiếp với UavNetSim.

---

### [Y3-A-15] Lệch pha 328 µs giữa `hello_rx_at_us` và `route_expiry`, kèm hardcode 6 UAV / 7 radio và `0.1` W nền

- **Severity:** P2
- **Reachability:** `ACTIVE_NEIGHBOR82` / `SHARED_CORE`
- **V387_Status:** `OPEN_UNFIXED`
- **Prior_V386_ID:** `V386-X3-A-16` & `V386-X3-A-17`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:179`, `routing_v312.py:288,293`, `scripts/gpu/one_hop_world_v365.py:52`
  - `scripts/gpu/one_hop_world_v365.py:71,73,162,169,178`, `dest_v341.py:36,57`, `mission_v80.py:146,246,279,286,288,310`, `ack_power_v373.py:34`
- **Evidence:** (1) `hello_rx_at_us` ghi mốc bắt đầu phát còn `route_expiry` tính theo mốc kết thúc giải mã (+328 µs); (2) hardcode `6` UAV / `7` radio ở nhiều kernel/world và `0.1` W trong `ack_power_v373.py:34`.
- **Root Cause:** Thiếu đồng nhất mốc thời gian và thiếu tham số hóa kích thước đàn / công suất cơ sở.
- **Impact:** Cửa sổ lệch 328 µs ở biên hết hạn láng giềng và không thể đổi `n_uav != 6`.

---

### [Y3-A-16] Cụm lỗi nhánh Legacy / DSDV (`event_finish_v383.py`, `events_v316_chunk.py`, `routing_v312.py`)

- **Severity:** P1
- **Reachability:** `LEGACY`
- **V387_Status:** `OPEN_UNFIXED`
- **Prior_V386_ID:** `V386-X3-A-18` (`W3-C22`)
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:77, 94, 108, 237, 240`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v316_chunk.py:14-24`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py:120-149` (đối chiếu `third_party/UavNetSim/routing/dsdv/dsdv_routing_table.py:62-75`)
- **Evidence:**
  1. `event_finish_v383.py:94,108` (`W3-C22`): gọi lại `_frame_airtime_v67` sau khi đã gán `s.state[e, tx] = ST_IDLE` trong nhánh `ST_TX_ACK`, làm sai mẫu số thời lượng khi tính `_source_frame_sinr_v319`.
  2. `event_finish_v383.py:237,240`: vẫn gán trùng lặp `s.q_expiry[e,rx,ns + 2*dims.q_cap]` hai lần liên tiếp.
  3. `events_v316_chunk.py:14-24`: `step_v316_masked_chunk` không xóa về 0 bộ tích lũy airtime/energy theo bước.
  4. `routing_v312.py:120-149`: `_v315_purge_dsdv` đầu độc lặp lại các tuyến đã có `route_dist == 127`, gây bão triggered HELLO trong DSDV thuần (khớp quirk thượng nguồn của `dsdv_routing_table.py:62-75`).
- **Root Cause:** Quên tái dùng `finished_us`, sót lệnh copy-paste, mã chunk legacy chưa đồng bộ và kế thừa quirk purge DSDV.
- **Impact:** Sai SINR nếu bật `ST_TX_ACK` trong mode 2, sai hạch toán năng lượng trên chunk runner và bão gói control trong DSDV thuần.
