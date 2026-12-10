# BÁO CÁO TRỌNG TÀI ĐỘC LẬP V385 — DOMAIN W3 (NETWORKING: CSMA/CA MAC, PHY/SINR, POWER CONTROL, PRIORITY ACK QUEUE, EVENT QUEUE, NEIGHBOR82/DSDV VS UAVNETSIM)

- **Vai trò:** 3rd-Agent Independent Arbiter & Consensus Verifier (V385 — Domain W3).
- **Mã nguồn xác minh (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v385/V385_FULL_SOURCE_ROOT_CAUSES_CPU_EVIDENCE_20261210/SOURCE`
- **Tham chiếu UavNetSim:** `.../SOURCE/third_party/UavNetSim` (pinned SHA `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`)
- **Báo cáo đầu vào:**
  - Discovery Agent A: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v385_audit_reports/domainW3_agentA.md` (17 mục: `W3-A-01` .. `W3-A-17`)
  - Discovery Agent B: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v385_audit_reports/domainW3_agentB.md` (14 mục: `W3-B-01` .. `W3-B-14`)
- **Ngày lập báo cáo:** 2026-12-10

## BẢNG TỔNG HỢP TRỌNG TÀI

| Hạng mục | Số lượng | Chi tiết / Mã lỗi chuẩn |
| :--- | :---: | :--- |
| Tổng lỗi Discovery Agent A | **17** | `W3-A-01` .. `W3-A-17` |
| Tổng lỗi Discovery Agent B | **14** | `W3-B-01` .. `W3-B-14` |
| **`CONSENSUS_ACCEPTED`** (Cả A & B) | **15** | `V385-W3-C01` .. `V385-W3-C15` |
| **`ARBITER_CONFIRMED`** (Chỉ 1 Agent, xác minh đúng) | **8** | `V385-W3-C16` .. `V385-W3-C23` (2 chỉ từ A: `C17`, `C18`; 6 chỉ từ B: `C16`, `C19`..`C23`) |
| **`ARBITER_REJECTED`** (False Positive) | **1** | `V385-W3-R01` (từ Agent A `W3-A-17` #1) |
| **Tổng số lỗi xác nhận duy nhất** | **23** | `V385-W3-C01` .. `V385-W3-C23` |

### Phân bố theo Mức độ (Severity), Reachability và `V385_Status` (23 lỗi xác nhận)

| Phân loại | Nhóm | Số lượng | Danh sách ID |
| :--- | :--- | :---: | :--- |
| **Severity** | `CRITICAL` | **1** | `V385-W3-C01` |
| **Severity** | `HIGH` | **12** | `C02`, `C03`, `C04`, `C05`, `C06`, `C07`, `C08`, `C09`, `C16`, `C17`, `C18`, `C19` |
| **Severity** | `MEDIUM` | **10** | `C10`, `C11`, `C12`, `C13`, `C14`, `C15`, `C20`, `C21`, `C22`, `C23` |
| **Severity** | `LOW` | **0** | — |
| **Reachability** | `ACTIVE_NEIGHBOR82` | **15** | `C01`, `C02`, `C03`, `C04`, `C05`, `C07`, `C09`, `C10`, `C11`, `C12`, `C13`, `C14`, `C16`, `C17`, `C19` |
| **Reachability** | `SHARED_CORE` | **5** | `C06`, `C08`, `C18`, `C20`, `C21` |
| **Reachability** | `LEGACY` | **3** | `C15`, `C22`, `C23` |
| **`V385_Status`** | `NEW_REGRESSION` | **1** | `C16` |
| **`V385_Status`** | `INCOMPLETE_V385_FIX` | **4** | `C01`, `C10`, `C17`, `C19` |
| **`V385_Status`** | `BRAND_NEW_BUG` | **6** | `C05`, `C06`, `C18`, `C20`, `C21`, `C22` |
| **`V385_Status`** | `OPEN_UNFIXED_FROM_V382` | **12** | `C02`, `C03`, `C04`, `C07`, `C08`, `C09`, `C11`, `C12`, `C13`, `C14`, `C15`, `C23` |

## PHẦN 1: CÁC LỖI ĐỒNG THUẬN ĐƯỢC CHẤP NHẬN (`CONSENSUS_ACCEPTED`)

### [V385-W3-C01] Priority `PKT_E2E_ACK` eviction trong `_qpush_v67` làm kẹt `pending_valid=1` (deadlock 10 giây), tạo cohort PDR mồ côi và vô tác dụng trên GCS
- **Mức độ:** CRITICAL
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W3-A-01`, `W3-B-01`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** INCOMPLETE_V385_FIX
- **Prior_V382_ID:** V382-V3-C18
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:78-100`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:96-105, 505-516`
  - `research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py:87`
  - `scripts/gpu/one_hop_world_v365.py:60`
- **Bằng chứng code & đối chiếu UavNetSim/Paper:**
  Trong `mac_storage_v383.py:78-100`, bản vá `V3-C18` bổ sung cơ chế đẩy gói `PKT_DATA` cuối hàng đợi khi `cnt >= dims.q_cap and ptype == PKT_E2E_ACK and dims.neighbor82_v377 != 0`:
  ```python
  if victim_pos >= 0:
      s.q_used[e, r, victim_phys] = wp.uint8(0)
      for p in range(victim_pos, cnt-1):
          s.q_order[e, r, p] = s.q_order[e, r, p+1]
      cnt -= 1
      s.q_count[e, r] = wp.uint8(cnt)
      wp.atomic_add(s.stats_drop, e, 1)  # real DATA eviction
  ```
  Trực tiếp đối chiếu với `inject_v67.py:505-516`, ngay khi `_qpush_v67` cấp phát `slot >= 0` cho `PKT_DATA`, kernel đã ghi `pdr_register_admitted_v384(s, e, u, seq, now + PKT_TTL_US)` (nếu `dst == dims.gcs_id`) và đánh dấu `s.pending_valid[e, u, p_idx] = wp.uint8(1)` với `pending_expiry = now + PKT_TTL_US` (`10_000_000 µs`). Trong `_compute_dirty_dest_v67_lane` (`inject_v67.py:96-105`), với cấu hình mặc định `window_per_destination = 1` (`runtime_v67.py:87`), chỉ cần 1 mục `pending_valid == 1` còn hạn là `s.dirty_dest[e, u, dst]` bị ép bằng `0`. Khi `_qpush_v67` đẩy `victim_phys` ra khỏi hàng đợi MAC, nó **không hề giải phóng** `pending_valid[e, r, p_idx]` (với gói do chính `r` sinh ra) và **không gỡ bỏ/đánh dấu** bản ghi tương ứng trong `pdr_seq_v308`. Ngoài ra, trên GCS (`r == gcs_id`), GCS không tự sinh `PKT_DATA`, nên vòng quét tìm `PKT_DATA` luôn thất bại (`victim_pos == -1`) khi hàng đợi GCS đầy `PKT_E2E_ACK`.
- **Nguyên nhân gốc (Root Cause):** Cơ chế priority eviction chỉ thao tác trên cấu trúc hàng đợi MAC (`q_used`/`q_order`/`q_count`) mà phá vỡ bất biến liên tầng với bảng cửa sổ in-flight (`pending_*`) của tầng tiêm gói và vòng kiểm toán PDR (`pdr_seq_v308`).
- **Tác động định lượng / phản ví dụ cụ thể:**
  1. **Blackhole đích 10 giây (10 bước RL):** UAV `r=2` có hàng đợi đầy `q_cap=8`, slot cuối là `PKT_DATA` gửi tới GCS (`dst=6`, `seq=42`, `pending_valid=1`, `pending_expiry = t0 + 10_000_000`). Tại `t0 + 100 µs`, một `PKT_E2E_ACK` đến và đẩy `seq=42` ra khỏi hàng đợi. Dù 50 ms sau hàng đợi đã trống hoàn toàn, `compute_dirty_dest_v67` vẫn thấy `active == 1 >= w (1)` và khóa cứng `dirty_dest[e, 2, 6] = 0` trong suốt **9.95 giây tiếp theo**.
  2. **Sai lệch PDR & censoring:** `seq=42` đã ghi vào `pdr_gcs_admitted` và `pdr_seq_v308`, tạo cohort mồ côi làm giảm giả PDR hoặc cộng oan `+1` vào `v313_censored_unreceived_at_reset` nếu episode kết thúc trong vòng 10 giây.
  3. **Vô tác dụng trên GCS:** Khi hàng đợi GCS đầy toàn `PKT_E2E_ACK`, mọi `PKT_E2E_ACK` mới vẫn bị rớt.

### [V385-W3-C02] Vòng lặp sự kiện một lượt (`for r in range(dims.n_radio)`) tạo thiên lệch thứ tự theo chỉ số radio tại cùng mốc `t_min`
- **Mức độ:** HIGH
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W3-A-07`, `W3-B-03`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V3-C09
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:229-304, 306-411`
- **Bằng chứng code & đối chiếu UavNetSim/Paper:**
  Trong `_step_v67_lane`:
  - **Vòng lặp 1 (`events_v67.py:229-304`):** Trong cùng một vòng `for r in range(dims.n_radio):`, mỗi radio `r` thực thi liên tiếp `source_listen_poll_due` (dòng 234–252), `_finish_tx_v67(r)` (dòng 295), `_v316_finish_source_direct_ack(r)` (dòng 302) và `_v316_start_source_direct_ack(r)` (dòng 304). Trạng thái kênh dùng chung (`state`, `direct_ack_end`) bị đọc và sửa ngay tại bước của `r` trước khi các radio `r' > r` hoàn tất sự kiện kết thúc ở cùng mốc `t_min`.
  - **Vòng lặp 2 (`events_v67.py:306-411`):** Tương tự, `_start_v67(r)` (dòng 338, 344, 349) và `_arm_idle_v67(r)` (dòng 411) chạy xen kẽ trong cùng một vòng lặp theo chỉ số `r`.
- **Nguyên nhân gốc (Root Cause):** Không tách pha sự kiện đồng thời tại mốc `t_min` theo chuẩn DES (Pha 1: hoàn tất mọi `finish TX/ACK` -> Pha 2: đánh giá `CCA/listen poll` -> Pha 3: khởi phát mọi `start TX/ACK` -> Pha 4: re-arm các radio `ST_IDLE`).
- **Tác động định lượng / phản ví dụ cụ thể:**
  Tại `t_min = 500_000 µs`, nếu `r=1` có `source_listen_poll_due == t_min` (hoặc `r=0` có `direct_ack_due == t_min`) và `r=4` kết thúc `ST_TX` tại `deadline == t_min`: do `r=1` chạy trước `r=4`, `_busy_v67` thấy `state[e, 4] == ST_TX` nên kết luận kênh **BẬN** và hoãn backoff; nếu hoán đổi chỉ số `r=1 <-> r=4`, nút thăm dò chạy sau nên thấy kênh **RẢNH** và chiếm kênh ngay lập tức. Phá vỡ tính đối xứng theo hoán vị chỉ số UAV.

### [V385-W3-C03] Direct PHY ACK vi phạm bán song công (Half-Duplex) và tự gây nhiễu trên cùng một radio 802.11b
- **Mức độ:** HIGH
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W3-A-09`, `W3-B-05` phần 1)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V3-C10
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:250-257`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:261-285`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:31, 36`
  - Đối chiếu UavNetSim: `third_party/UavNetSim/routing/dsdv/dsdv.py:201-207`
- **Bằng chứng code & đối chiếu UavNetSim/Paper:**
  Tại `event_finish_v383.py:250-257`, khi `dims.route_mode == 2`, `_v324_enqueue_source_phy_ack` lên lịch direct PHY ACK sau `10 µs` bất kể `s.state[e, rx]` đang là `ST_TX`. Tại `event_queue_v383.py:261-285`, `_v316_start_source_direct_ack` ghi `s.direct_ack_end[e, ack_index] = s.now[e] + TX_MAC_ACK_US` song song với `ST_TX` trên cùng radio `tx`. Trong `_accumulate_rf_v383` (`source_overlap_v383.py:31, 36`), điều kiện loại trừ chỉ là `not (target==other and kind==0)` và `not (target==other and kind==1+k)`, nên khung chính (`kind==0`) và direct ACK (`kind==1+k`) trên cùng một radio tự cộng công suất nhiễu cho nhau. Mặc dù đây là quirk lịch sử của SimPy trong `UavNetSim` DSDV, chế độ `neighbor82_v377` là giao thức thiết kế riêng của dự án nhưng vẫn giữ hành vi full-duplex phi vật lý này.
- **Nguyên nhân gốc (Root Cause):** Kế thừa nguyên trạng sidecar direct PHY ACK của `route_mode == 2` cho `neighbor82_v377 == 1` mà không ràng buộc tài nguyên thu-phát bán song công.
- **Tác động định lượng / phản ví dụ cụ thể:**
  UAV `r` giải mã DATA lúc `t=1000 µs` -> đặt `direct_ack_due = 1010 µs`. Lúc `t=1005 µs`, `r` hết backoff và phát khung DATA chính (`ST_TX` đến `t=2000 µs`). Lúc `t=1010 µs`, `_v316_start_source_direct_ack` vẫn phát PHY ACK đến `t=1314 µs`, chồng lấn `304 µs` trên cùng một ăng-ten, gây tự nhiễu RF và làm tổng `tx_airtime` cộng dồn vượt thời gian thực `dt_s`.

### [V385-W3-C04] `_v316_start_source_direct_ack` đóng băng/hủy ngay `ST_DIFS`/`ST_BACKOFF` của listener mà bỏ qua cơ chế `source_listen_poll_due` (1 µs / 20 µs)
- **Mức độ:** HIGH
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W3-A-06`, `W3-B-05` phần 2)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V3-C10
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:305-317`
  - Đối chiếu nội bộ: `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:251-258`
  - Đối chiếu UavNetSim: `third_party/UavNetSim/mac/csma_ca.py:188-209`
- **Bằng chứng code & đối chiếu UavNetSim/Paper:**
  Trong `_start_v67` (`mac_v67.py:251-258`), khi DATA/HELLO bắt đầu phát ở `route_mode == 2`, các listener đang ở `ST_DIFS`/`ST_BACKOFF` được hẹn `source_listen_poll_due[e, rx] = s.now[e] + 1` (khớp `listen()` poll mỗi `1 µs` của `csma_ca.py:209`), và khi poll thấy bận (`events_v67.py:251-252`) sẽ đặt `source_listen_poll_due[e, r + n_radio] = t_min + dims.slot_us` (`20 µs`, khớp `wait_idle_channel()` ở `csma_ca.py:188-190`). Ngược lại, `_v316_start_source_direct_ack` (`event_queue_v383.py:305-317`) lập tức ép `s.state[e, listener] = ST_IDLE`, `deadline = NEVER_US`, `frozen = 1` ngay tại `s.now[e]` và **không đặt** `source_listen_poll_due` (`1 µs` lẫn `20 µs`).
- **Nguyên nhân gốc (Root Cause):** Xử lý ngắt kênh bận cho direct PHY ACK bỏ qua máy trạng thái poll `1 µs` / `20 µs` đã xây dựng cho DATA/HELLO trong `route_mode == 2`.
- **Tác động định lượng / phản ví dụ cụ thể:**
  Nếu UAV `0` có `direct_ack_due == T` và UAV `2` có `ST_BACKOFF` hết hạn tại đúng `deadline == T`: vì Loop 1 (`_v316_start_source_direct_ack`) chạy trước Loop 2 (`ST_BACKOFF` expiry), UAV `2` bị hủy phát và kẹt với `backoff_rem = 0, frozen = 1`; đồng thời ngay khi ACK kết thúc, UAV `2` được `_arm_idle_v67` kích hoạt lại sớm hơn `1–20 µs` so với `UavNetSim`.

### [V385-W3-C05] Xung đột giữa `total_us` cộng dồn trong `radio_energy_v383.py:39` và `rx_decoded_airtime_us` hợp nhất (union) làm trừ lẹm năng lượng Listen
- **Mức độ:** HIGH
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W3-A-05`, `W3-B-05` phần 3)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** BRAND_NEW_BUG
- **Prior_V382_ID:** NONE
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:25-45`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:67, 86-102`
- **Bằng chứng code & đối chiếu UavNetSim/Paper:**
  Trong `source_overlap_v383.py:67, 86-102`, `rx_decoded_airtime_us` được đo theo **hợp nhất khoảng thời gian** không phát (`not rx_txing`), nên tổng thời gian rỗi/nghe thực tế là `dt_s - tx_union_s`. Thế nhưng `radio_energy_v383.py:39-43` tính:
  ```python
  listen_s=wp.max(0.0,dt_s-float(total_us)*1.e-6)
  decoded_s=wp.min(listen_s,wp.max(0.0,float(net.rx_decoded_airtime_us[e,u])*1.e-6))
  listen_j=idle_w*listen_s+(rx_w-idle_w)*decoded_s
  ```
  Do mode-2 cho phép direct PHY ACK chồng lấn `ST_TX` (`V385-W3-C03`), `total_us = main_tx_us + direct_ack_us` mang tính **cộng dồn** (`total_us > tx_union_us`, thậm chí có thể vượt `dt_s`).
- **Nguyên nhân gốc (Root Cause):** `debit_actual_radio_v383` trừ `total_us` cộng dồn khỏi ngân sách thời gian tường `dt_s` thay vì dùng thời lượng phát hợp nhất `tx_union_us`.
- **Tác động định lượng / phản ví dụ cụ thể:**
  Trong `dt_s = 1.0 s`, UAV `u` có `500 ms` `ST_TX` trùng hoàn toàn với `200 ms` direct PHY ACK (`tx_union_s = 0.5 s`, `total_us = 700_000 µs`), và `500 ms` còn lại bận CCA (`rx_decoded_airtime_us = 500_000`). `radio_energy_v383.py:39` tính `listen_s = 1.0 - 0.7 = 0.3 s` và cắt `decoded_s` xuống `0.3 s`, làm hụt `200 ms` năng lượng RX/Listen; nếu chồng lấn nặng khiến `total_us >= dt_s * 1e6`, `listen_s` bị cắt về `0.0`.

### [V385-W3-C06] `_accumulate_rf_v383` và `_source_overlap_energy_v384` bỏ qua kiểm tra `s.radio_alive[e, other]`
- **Mức độ:** HIGH
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W3-A-03`, `W3-B-13` phần 2)
- **Reachability:** SHARED_CORE
- **V385_Status:** BRAND_NEW_BUG
- **Prior_V382_ID:** NONE
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:26-38, 71-95`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:195-196, 230-231`
  - Đối chiếu nội bộ: `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:51, 143`
- **Bằng chứng code & đối chiếu UavNetSim/Paper:**
  Trong `mac_v67.py:51` (`_sum_interf_v67`) và `mac_v67.py:143` (`_busy_v67`), mọi vòng lặp quét nguồn phát `other` đều có chốt `if other == rx or s.radio_alive[e, other] == wp.uint8(0): continue`. Ngược lại, trong module mới `source_overlap_v383.py:26-38` (`_accumulate_rf_v383`) và `source_overlap_v383.py:71-95` (`_source_overlap_energy_v384`), vòng lặp `for other in range(n):` **không kiểm tra `s.radio_alive[e, other]`**. Vì `events_v67.py:195, 230` bỏ qua hoàn toàn radio chết, một radio tắt giữa lúc `ST_TX` hoặc `direct_ack_end != NEVER_US` sẽ không bao giờ gọi `_finish_tx_v67` / `_v316_finish_source_direct_ack`.
- **Nguyên nhân gốc (Root Cause):** Khi tách phép tích lũy năng lượng RF sang `source_overlap_v383.py`, tác giả quên mang theo điều kiện lọc `s.radio_alive[e, other] == wp.uint8(0)`. (Đường dẫn `mute_unfunded_v252` tình cờ xóa `gain = 0` nên che lấp lỗi trong luồng chuẩn, nhưng bất kỳ caller nào gọi `set_radio_alive(..., 0)` trực tiếp hoặc dùng `source_dynamic_phy_v330` có cache gain đều lộ lỗi.)
- **Tác động định lượng / phản ví dụ cụ thể:**
  Trên `WarpCompressedRadioNetworkV67` (mode 2), UAV `0` đang ở `ST_TX` thì bị tắt bằng `set_radio_alive` (không xóa `gain`). Ở mọi sự kiện kế tiếp, `state[0, 0]` kẹt vĩnh viễn ở `ST_TX`, khiến `_accumulate_rf_v383` cộng nhiễu `main_w * dt` vô hạn vào `rx_rf_exposure_v383` và giữ `busy_rf_w >= cca_th` làm tăng giả `rx_decoded_airtime_us` của toàn đàn.

### [V385-W3-C07] Vi phạm đối xứng kênh vật lý (Reciprocity `G(i,j) != G(j,i)`) trong phép dò tia `float32` ở `compute_channel_gain_v67`
- **Mức độ:** HIGH
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W3-A-15`, `W3-B-06`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V3-C24
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:73, 123-124, 171-238`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/rect_geometry_v234.py:12-75`
- **Bằng chứng code & đối chiếu UavNetSim/Paper:**
  Khác với hàm tham chiếu NumPy `compute_channel_gain_v67_np` (`phy_v67.py:73, 123-124`) chỉ tính tam giác trên `j > i` rồi sao chép `gain[e, j, i] = gain[e, i, j]`, kernel Warp `compute_channel_gain_v67` (`phy_v67.py:171-238`) tính độc lập theo hướng `(i -> j)` và `(j -> i)`. Bên trong `_segment_hits_rect3d_height_v251` (`rect_geometry_v234.py:44-75`), các phép trừ `(cx ± hw - x0) / dx` và `(height - z0) / dz` thực hiện trên `float32` không bất biến khi đảo đầu mút `(x0, y0, z0) <-> (x1, y1, z1)`.
- **Nguyên nhân gốc (Root Cause):** Không chuẩn hóa thứ tự từ điển cho cặp đầu mút `(p_a, p_b)` trước khi gọi phép cắt hộp Liang–Barsky trên `float32`.
- **Tác động định lượng / phản ví dụ cụ thể (Trọng tài đã chạy tái lập trực tiếp bằng `np.float32`):**
  Với hộp tòa nhà `(cx, cy, hw, hh, height) = (500.0, 500.0, 20.0, 20.0, 75.0)` và hai tọa độ hợp lệ trong `[0, 1000]`:
  - `p_i = np.float32([439.05, 502.05, 71.85])`
  - `p_j = np.float32([504.70, 466.70, 76.90])`
  Kết quả chạy chính xác thuật toán `rect_geometry_v234.py:12-75`: **`hit(i -> j) = 1`** (NLoS/chặn), trong khi **`hit(j -> i) = 0`** (LoS thông thoáng) — phá vỡ tính tương hỗ kênh TDD 802.11 với sai lệch từ **12 dB đến $\infty$ dB**, gây rớt ACK một chiều giả tạo.

### [V385-W3-C08] `_deliver_data_v67` dùng điều kiện đơn điệu `int(np_v) > old_pos` trên thang Q8 khi `aoi_ewma != 0` làm chặn bằng chứng tươi và thổi phồng `max_gain` 256×
- **Mức độ:** HIGH
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W3-A-11`, `W3-B-07`)
- **Reachability:** SHARED_CORE
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V3-C20
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:156-203`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:64-77`
- **Bằng chứng code & đối chiếu UavNetSim/Paper:**
  Khi `dims.aoi_ewma != 0` (`inject_v67.py:64-77`), số đếm chứng cứ được nhân suy giảm hàm mũ `exp(-eta * dt)` rồi mã hóa fixed-point Q8 (`round(ep * 256.0)`). Khi nhận gói ở `mac_delivery_v383.py:156-162`, bảng sổ cái cập nhật đúng theo `if gen > old_g: new_info = 1`, nhưng ngay bên dưới ở dòng 181–203:
  ```python
  if new_info != 0 and (int(np_v) > old_pos or int(nn_v) > old_neg):
      ...
      gain_pos = wp.max(0, int(np_v) - prev_pmax)
      gain_neg = wp.max(0, int(nn_v) - prev_nmax)
  ```
  Điều kiện dòng 181 vẫn dùng phép so sánh đơn điệu của đếm thô, và dòng 196–198 cộng trực tiếp chênh lệch Q8 vào `gcs_max_gain_v364` / `peer_max_gain_v364`. *(Ghi chú phạm vi: cấu hình Neighbor82 chuẩn với `zhang_max_fusion_v364=True` đặt `aoi_ewma=0`, nhưng mặc định của `WarpCompressedRadioNetworkV67` ở `runtime_v67.py:74` là `aoi_ewma=True`, nên lỗi ảnh hưởng trực tiếp mọi cấu hình bật EWMA.)*
- **Nguyên nhân gốc (Root Cause):** Tái sử dụng logic cổng thưởng và tính chênh lệch của raw uint16 count trực tiếp lên biểu diễn Q8 EWMA có suy giảm theo thời gian.
- **Tác động định lượng / phản ví dụ cụ thể:**
  1. **Mất tín hiệu bằng chứng tươi:** Tại `t=10 s`, ô `c` có `old_pos = 10*256 = 2560`. Sau `dt=50 s` (`exp(-eta*50) = 0.5`), UAV quét lại ô `c` và thêm 1 phát hiện dương (`gen = 60 > 10`) -> `np_v = 6*256 = 1536 <= 2560`. Dòng 181 trả `False`, GCS bỏ qua `gcs_novel_evidence_v362` và `gcs_max_gain_v364`.
  2. **Sai lệch thang đo 256×:** Ngược lại, 1 quan sát mới trên ô trống (`old_pos = 0`) cho `np_v = 256`, cộng `256` vào `gcs_max_gain_v364` thay vì `1`.

### [V385-W3-C09] `GPUWorldV80Params.validate()` khóa cứng Neighbor82, Power Control và Radio Listen Energy ở `device == 'cpu'` và cấm `source_dynamic_phy_v330`
- **Mức độ:** HIGH
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W3-A-10`, `W3-B-08`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V3-C15
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:48-53, 63-64, 69-73, 78-81, 84-86, 94-95, 98-102` *(Lưu ý: đường dẫn chính xác là `gpu/mission_v80.py`, đính chính đường dẫn `env/mission_v80.py` trong báo cáo Agent B)*
- **Bằng chứng code & đối chiếu UavNetSim/Paper:**
  ```python
  # research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:48-53
  if self.neighbor82_v377 and (
          self.hello90_only_v369 or not self.obs_schema_v2 or
          self.device!='cpu' or self.routing_profile not in ('dsdv','neighbor82') or
          not self.hello_power_control_v337 or
          self.source_dynamic_phy_v330):
      raise ValueError("V377 neighbor82 requires CPU, 20B decoded HELLO telemetry, source-compatible MAC, Zhang actor")
  ```
  Tương tự, các dòng 63 (`hello_power_control_v337`), 71 (`ack_power_w_v373 != 0.1`), 79 (`gcs_hello_power_w_v373 != 0.1`), 85 (`radio_listen_energy_v345`) và 94 (`data_power_control_v343`) đều khóa cứng `device == 'cpu'` và cấm bật `source_dynamic_phy_v330`.
- **Nguyên nhân gốc (Root Cause):** Các chốt bảo vệ pilot CPU chưa được kiểm định parity CUDA và mở khóa trước khi phát hành V385.
- **Tác động định lượng / phản ví dụ cụ thể:**
  1. Không thể huấn luyện MARL cấu hình Neighbor82 + power control trên GPU CUDA dù toàn bộ kernel viết bằng NVIDIA Warp.
  2. Cấm `source_dynamic_phy_v330` buộc kênh vô tuyến đóng băng suốt 1.0 s (UAV bay 15–20 m giữa hai lần cập nhật `gain`), làm lệch lớn so với chuyển động liên tục của `UavNetSim` và tạo tiền đề cho lỗi `V385-W3-C19`.

### [V385-W3-C10] Bộ đếm DSDV `waiting_list` 600 ms (`dsdv_purge_due[e, r + dims.n_radio]`) vẫn được cài đặt và kích hoạt no-op trong Neighbor82
- **Mức độ:** MEDIUM
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W3-A-08`, `W3-B-09`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** INCOMPLETE_V385_FIX
- **Prior_V382_ID:** V382-V3-C11
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:137-139`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:212-213, 256-258`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:119, 126`
- **Bằng chứng code & đối chiếu UavNetSim/Paper:**
  ```python
  # reset_v67.py:137-139
  s.dsdv_purge_due[e, r] = (DSDV_PURGE_US if dims.route_mode == 2 and dims.neighbor82_v377 == 0
                           else NEVER_US)  # V379: no unused DSDV purge events in Neighbor82
  s.dsdv_purge_due[e, r + dims.n_radio] = DSDV_WAITING_POLL_US if dims.route_mode == 2 else NEVER_US
  ```
  Dù `event_queue_v383.py:119, 126` đã tắt hoàn toàn gắn thẻ waiting-list khi `dims.neighbor82_v377 != 0`, dòng 139 của `reset_v67.py` quên thêm điều kiện `and dims.neighbor82_v377 == 0`.
- **Nguyên nhân gốc (Root Cause):** Sót điều kiện tắt timer `DSDV_WAITING_POLL_US` tương ứng khi tắt `DSDV_PURGE_US` cho Neighbor82.
- **Tác động định lượng / phản ví dụ cụ thể:**
  Cả 7 radio trong Neighbor82 đều bắn sự kiện `DSDV_WAITING_POLL_US = 600_000 µs` vô ích mỗi 0.6 giây ($7 \times \lfloor 1200 / 0.6 \rfloor = 14{,}000$ sự kiện rỗng/episode 1200 s/world), tiêu tốn ngân sách `max_events` và kích hoạt lặp lại `_source_overlap_energy_v384`.

### [V385-W3-C11] Lệch pha `328 µs` giữa `hello_rx_at_us` (mốc bắt đầu phát) và `route_expiry` (mốc kết thúc nhận + `ROUTE_TTL_US`)
- **Mức độ:** MEDIUM
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W3-A-13`, `W3-B-11`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V3-C25
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:179`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py:288, 292-295`
  - `scripts/gpu/one_hop_world_v365.py:50-59`
- **Bằng chứng code & đối chiếu UavNetSim/Paper:**
  `mac_v67.py:179` ghi `s.hello_active_at_us[e, tx] = s.now[e]` lúc **bắt đầu phát** HELLO (`t_start`). Khi `rx` giải mã xong tại `t_end = t_start + 328 µs` (`NEIGHBOR82_TX_US = 328 µs`), `routing_v312.py:288` đặt `route_expiry = s.now[e] + ROUTE_TTL_US` (`t_end + ROUTE_TTL_US`), còn dòng 293 chép `hello_rx_at_us = s.hello_active_at_us[e, tx]` (`t_start`). Tại `one_hop_world_v365.py:52`, mặt nạ kiểm tra `s.now[e] - last >= ROUTE_TTL_US` dựa trên `hello_rx_at_us`.
- **Nguyên nhân gốc (Root Cause):** Không đồng nhất mốc chuẩn thời gian (`t_start` vs `t_end`) giữa bảng telemetry láng giềng và bảng hạn tuyến MAC.
- **Tác động định lượng / phản ví dụ cụ thể:**
  HELLO phát tại `t = 0 µs`, giải mã tại `t = 328 µs` -> `hello_rx_at_us = 0`, `route_expiry = ROUTE_TTL_US + 328`. Trong cửa sổ `t ∈ [ROUTE_TTL_US, ROUTE_TTL_US + 328)` µs, mặt nạ hành động `one_hop_world_v365.py:52` loại láng giềng sớm `328 µs` trong khi tầng MAC vẫn coi tuyến còn hợp lệ.

### [V385-W3-C12] Mặc định `cw_inclusive_upper = 1` rút backoff trong `[0, CW]` thay vì `[0, CW - 1]` của `UavNetSim`
- **Mức độ:** MEDIUM
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W3-A-12`, `W3-B-12` phần 1)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V3-C16
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py:77`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:47-50`
  - Đối chiếu UavNetSim: `third_party/UavNetSim/mac/csma_ca.py:68-70`
- **Bằng chứng code & đối chiếu UavNetSim/Paper:**
  `runtime_v67.py:77` đặt mặc định `cw_inclusive_upper: int = 1`, khiến `_rand_slot_v67` (`mac_storage_v383.py:48-50`) dùng `span = cw + 1` (rút trong `[0, CW]` và kẹp trần `1023`). Trong khi đó, `third_party/UavNetSim/mac/csma_ca.py:68-70` dùng `self.rng_mac.randint(0, contention_window - 1)` (rút trong `[0, CW - 1]`, không kẹp trần `1023`).
- **Nguyên nhân gốc (Root Cause):** Giữ mặc định IEEE 802.11 (`cw_inclusive_upper = 1`) ngay cả ở chế độ `route_mode == 2` vốn thiết kế để bám sát `UavNetSim`.
- **Tác động định lượng / phản ví dụ cụ thể:**
  Ở `retries = 0, cw_min = 31`: `UavNetSim` rút đều trên `{0..30}` (`E[slots] = 15.0`, `300 µs`), còn V385 rút trên `{0..31}` (`E[slots] = 15.5`, `310 µs`), tăng trung bình `+0.5 slot (+10 µs)` mỗi lần tranh chấp kênh.

### [V385-W3-C13] `stats_retry` đếm thừa lần hết hạn retry cuối cùng (retry-exhaustion drop) như một lần truyền lại
- **Mức độ:** MEDIUM
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W3-A-14`, `W3-B-12` phần 2)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V3-C26
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:351-355, 382-386`
- **Bằng chứng code & đối chiếu UavNetSim/Paper:**
  Trong cả hai nhánh timeout ACK (`events_v67.py:351-355` và `382-386`):
  ```python
  ret = int(s.retries[e, r]) + 1
  s.retries[e, r] = wp.uint8(ret)
  wp.atomic_add(s.stats_retry, e, 1)
  if ret >= dims.max_retx:
      wp.atomic_add(s.stats_drop, e, 1)
  ```
  `stats_retry` được tăng **trước** kiểm tra `if ret >= dims.max_retx:`.
- **Nguyên nhân gốc (Root Cause):** Tăng bộ đếm `stats_retry` vô điều kiện ngay khi mất ACK thay vì chỉ tăng khi thực sự lên lịch truyền lại (`ret < dims.max_retx`).
- **Tác động định lượng / phản ví dụ cụ thể:**
  Với `max_retx = 4` (tức 1 lần phát đầu + 3 lần truyền lại, hoặc 4 lần timeout trước khi drop), lần timeout cuối cùng hủy gói không hề phát lại nhưng vẫn cộng `+1` vào `stats_retry` (thổi phồng `+25%` đến `+100%` ở ngưỡng `max_retx` nhỏ).

### [V385-W3-C14] Hardcode cố định `6` UAV / `7` radio / `r == 6` và mức công suất nền `0.1` W trong nhiều kernel mạng
- **Mức độ:** MEDIUM
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W3-A-16`, `W3-B-14` #5)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V3-C19
- **Vị trí (File:Line trong V385):**
  - `scripts/gpu/one_hop_world_v365.py:71, 73`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/dest_v341.py:36, 57`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:140-144, 240, 273, 280, 282, 304`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/gcs_rf_v323.py:18`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/ack_power_v373.py:34`
- **Bằng chứng code & đối chiếu UavNetSim/Paper:**
  - `gcs_rf_v323.py:18`: `if r == 6: rf_positions[e, r, 2] = ...` (hardcode GCS là radio `6`).
  - `one_hop_world_v365.py:71, 73`, `dest_v341.py:36, 57`, `mission_v80.py:140-144, 240, 273, 280, 282, 304`: hardcode hằng số `6` UAV và `7` radio.
  - `ack_power_v373.py:34`: `delta = (ack_rf_w - 0.1) * 5.0e-6 * float(ack_us)` hardcode nền `0.1` W thay vì đọc `net.tx_power_current[e]`.
- **Nguyên nhân gốc (Root Cause):** Không tham số hóa theo `dims.n_uav`, `dims.n_radio`, `dims.gcs_id` và `net.tx_power_current[e]`.
- **Tác động định lượng / phản ví dụ cụ thể:**
  Khi thay đổi quy mô đàn sang `n_uav = 8` (GCS ở `r = 8`), `gcs_rf_v323.py:18` nâng cao độ ăng-ten GCS nhầm cho UAV số 6, còn `mission_v80.py` / `one_hop_world_v365.py` cắt xén hoặc lỗi kích thước mảng `(E, 6, 2)` / `(E, 7, 7)`.

### [V385-W3-C15] Lỗi tồn đọng nhánh Legacy DSDV & refactor: vòng lặp vô hạn `_v315_purge_dsdv` và gán lặp `q_expiry` / tăng dư `next_pid`
- **Mức độ:** MEDIUM
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W3-A-17` #2-#3, `W3-B-14` #2, #4)
- **Reachability:** LEGACY
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V3-C19
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py:120-149` (đối chiếu `third_party/UavNetSim/routing/dsdv/dsdv_routing_table.py:62-75`)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:223, 230-234`
- **Bằng chứng code & đối chiếu UavNetSim/Paper:**
  1. Trong `_v315_purge_dsdv` (`routing_v312.py:120-149`), khi một tuyến hết hạn, hàm đặt `route_dist = 127`, `route_expiry = t + ROUTE_TTL_US`, giữ nguyên `dsdv_last_nh = archived`, tăng `route_seq += 1` và bắn triggered HELLO. Sau `ROUTE_TTL_US`, vì vòng lặp không kiểm tra `route_dist == 127`, tuyến đã chết tiếp tục hết hạn và tăng `route_seq` vô hạn (chẵn -> lẻ -> chẵn...), khớp với bug thượng nguồn ở `dsdv_routing_table.py:62-75`. (Trong Neighbor82 không kích hoạt vì `dsdv_purge_due[e, r] == NEVER_US`.)
  2. Trong `event_finish_v383.py:230-234`:
     ```python
     230: s.q_expiry[e,rx,ns + 2*dims.q_cap] = s.q_expiry[e,tx,slot + 2*dims.q_cap]
     231: if dims.route_mode != 0 and ptype == PKT_DATA:
     232:     s.q_upstream_ttl[e, rx, ns] = s.q_upstream_ttl[e, tx, slot]
     233: s.q_expiry[e,rx,ns + 2*dims.q_cap] = s.q_expiry[e,tx,slot + 2*dims.q_cap]
     234: s.next_pid[e] = s.next_pid[e] + 1
     ```
     Dòng 233 trùng lặp y hệt dòng 230; dòng 234 tăng `next_pid` ngay cả khi dòng 223 đã tái sử dụng `s.q_pid[e, tx, slot]` (ở `route_mode == 2 and ptype == PKT_DATA`).
- **Nguyên nhân gốc (Root Cause):** Chép nguyên bug DSDV purge từ UavNetSim và lỗi copy-paste khi tách module `event_finish_v383.py`.
- **Tác động định lượng / phản ví dụ cụ thể:**
  Ở chế độ DSDV thuần (`neighbor82_v377=False`), một UAV tách đàn sẽ gây bão gói triggered HELLO định kỳ mỗi `ROUTE_TTL_US` kéo dài suốt phần còn lại của episode.

## PHẦN 2: CÁC LỖI ĐƠN LẺ ĐƯỢC TRỌNG TÀI XÁC MINH ĐỘC LẬP (`ARBITER_CONFIRMED`)

### [V385-W3-C16] Data-Mule Top-K Packing lãng phí 75.8% dung lượng gói khi `own == 0` và `peer > K` (kèm lệch xoay vòng theo giây thay vì packet seq)
- **Mức độ:** HIGH
- **Trạng thái xác minh:** ARBITER_CONFIRMED (Chỉ Agent B: `W3-B-02`; Trọng tài đã xác minh trực tiếp mã nguồn)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** NEW_REGRESSION
- **Prior_V382_ID:** V382-V3-C03
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:283-356, 482-489`
  - `tests/test_v384_data_mule_topk.py:8-33`
- **Bằng chứng code & đối chiếu UavNetSim/Paper:**
  Trực tiếp kiểm tra `inject_v67.py:482-489`:
  ```python
  if too_many!=0:
      cnt=0
      peer_quota=wp.max(1,dims.k_entries//4)
      cnt=_pack_mule_tier_topk_v384(s,dims,e,u,dst,p_idx,cnt,1,peer_quota)
      cnt=_pack_mule_tier_topk_v384(s,dims,e,u,dst,p_idx,cnt,0,dims.k_entries-cnt)
  ```
  - Khi `own + peer > k_entries` (`too_many != 0`, mặc định `k_entries = 62`), lượt `tier = 1` (peer) bị chặn trần cứng ở `peer_quota = max(1, 62 // 4) = 15`. Sau đó lượt `tier = 0` (own) nhận phần còn lại `62 - cnt`. **Hoàn toàn không có bước hoàn trả (reclaim)** các slot `own` chưa dùng cho `peer` khi `own < 62 - 15 = 47`.
  - Chú thích `inject_v67.py:288` ghi *"ties rotate source order by packet sequence"*, nhưng dòng `294, 337, 343` thực tế xoay vòng theo `int(s.now[e]) // 1000000` (khóa cứng cùng một thứ tự trong cả 1 giây).
  - Bài kiểm thử `tests/test_v384_data_mule_topk.py:14-17` chỉ đặt `own=71, peer=71`, hoàn toàn bỏ sót trường hợp `own=0, peer > 62`.
- **Nguyên nhân gốc (Root Cause):** Thiết kế đóng gói 2 lượt với trần cứng `peer_quota` mà không dùng hạn mức động `peer_cap = max(peer_quota, k_entries - own_count)` (hoặc lượt thứ 3 đổ đầy bằng `peer`).
- **Tác động định lượng / phản ví dụ cụ thể:**
  UAV data-mule có `own = 0`, `peer = 63`, `k_entries = 62` -> `too_many = 1`. Lượt `tier=1` đóng gói đúng **15 mục**, lượt `tier=0` đóng gói **0 mục** -> gói phát ra chỉ chứa **15 / 62 mục**, **lãng phí 47 / 62 slot (75.8% dung lượng payload)** dù bộ đệm peer vẫn còn 48 mục chưa gửi, làm tăng gấp 4 lần lưu lượng MAC và AoI.

### [V385-W3-C17] Bản vá `V3-C18` chỉ bảo vệ `active_slot`, cho phép đẩy gói `PKT_DATA` đang trong `ST_DIFS`/`ST_BACKOFF` (`active_slot == -1`)
- **Mức độ:** HIGH
- **Trạng thái xác minh:** ARBITER_CONFIRMED (Chỉ Agent A: `W3-A-02`; Trọng tài đã xác minh trực tiếp mã nguồn)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** INCOMPLETE_V385_FIX
- **Prior_V382_ID:** V382-V3-C18
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:86-93`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:342`
- **Bằng chứng code & đối chiếu UavNetSim/Paper:**
  Trong `mac_storage_v383.py:86-93`, vòng lặp tìm nạn nhân kiểm tra `ph != int(s.active_slot[e, r])`. Tuy nhiên, `s.active_slot[e, r]` chỉ được gán khi bắt đầu phát sóng ở `events_v67.py:342` (`s.active_slot[e, r] = wp.int16(phys0)`), nên luôn bằng `-1` suốt giai đoạn `ST_DIFS` và `ST_BACKOFF` của lần truyền đầu tiên (`retries == 0`).
- **Nguyên nhân gốc (Root Cause):** Kiểm tra `ph != active_slot` không nhận diện được gói `PKT_DATA` đang ở đầu hàng đợi và sở hữu bộ đếm `ST_DIFS`/`ST_BACKOFF` ở lượt truyền đầu.
- **Tác động định lượng / phản ví dụ cụ thể:**
  Khi radio `r` có 1 gói `PKT_DATA` routable duy nhất đang đếm `ST_BACKOFF` lần đầu (`active_slot == -1`, `deadline = t + 140 µs`) và hàng đợi đầy: tại `t + 20 µs`, `_qpush_v67(PKT_E2E_ACK)` thấy `ph != -1` nên xóa luôn gói `PKT_DATA` đó mà không reset `state`/`deadline`/`backoff_rem`/`frozen`; gói `PKT_E2E_ACK` mới thừa hưởng trái phép phần backoff còn lại và phát đi ngay tại `t + 140 µs`.

### [V385-W3-C18] `WarpParallelMissionV80.__init__` ghi đè vô điều kiện `dims.ack_tx_power_w = 0.1` + `radio_energy_v383.py` áp nhầm chênh lệch công suất ACK lên DATA/HELLO khi tắt power control
- **Mức độ:** HIGH
- **Trạng thái xác minh:** ARBITER_CONFIRMED (Chỉ Agent A: `W3-A-04`; Trọng tài đã xác minh trực tiếp mã nguồn)
- **Reachability:** SHARED_CORE
- **V385_Status:** BRAND_NEW_BUG
- **Prior_V382_ID:** NONE
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:133`
  - `research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py:203`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/ack_rf_v383.py:5-6`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:25-37`
- **Bằng chứng code & đối chiếu UavNetSim/Paper:**
  - `ack_rf_v383.py:6`: `return dims.ack_tx_power_w if dims.ack_tx_power_w > 0.0 else base_w`, và `runtime_v67.py:203` khởi tạo `dims.ack_tx_power_w = 0.0` để mặc định kế thừa `tx_p`.
  - Tuy nhiên `mission_v80.py:133` gán vô điều kiện: `self.network.dims.ack_tx_power_w = float(params.ack_power_w_v373)` (mặc định `0.1`), làm nhánh `else base_w` trở thành dead code trong mọi phiên bản `WarpParallelMissionV80`.
  - Trong `radio_energy_v383.py:25-37`: `ack_us = total_us - hello_us - data_us`, sau đó cộng `(ack_tx_w_v383(dims, net.tx_power_current[e]) - net.tx_power_current[e]) * 5.e-6 * float(ack_us)`. Vì `hello_us` và `data_us` chỉ được tích lũy khi `hello_power_control != 0` / `data_power_control != 0` (`event_finish_v383.py:79-86`), khi tắt hai cờ này thì `ack_us == total_us`.
- **Nguyên nhân gốc (Root Cause):** Gán cứng `ack_tx_power_w` không điều kiện trong `mission_v80.py:133` kết hợp giả định sai ở `radio_energy_v383.py` rằng `hello_us`/`data_us` luôn được đếm.
- **Tác động định lượng / phản ví dụ cụ thể:**
  Khởi tạo `GPUWorldV80Params(tx_power_w=0.25, hello_power_control_v337=False, data_power_control_v343=False, ack_power_w_v373=0.1)`: mọi ACK bị ép phát ở `0.1 W` thay vì `0.25 W`; đồng thời khi UAV phát 1 gói DATA `1000 µs` (`hello_us=0, data_us=0`), `ack_us` bị tính là `1000 µs` và `debit_actual_radio_v383` trừ nhầm `(0.1 - 0.25) * 5e-6 * 1000` J trên toàn bộ thời lượng DATA/HELLO.

### [V385-W3-C19] Đánh giá SINR theo `decode-time gain` kết hợp bước nhảy kênh 1 s và `rx_lock == -1` cho phép giải mã xuyên Blackout/NLoS
- **Mức độ:** HIGH
- **Trạng thái xác minh:** ARBITER_CONFIRMED (Chỉ Agent B: `W3-B-04`; Trọng tài đã xác minh trực tiếp mã nguồn & UavNetSim)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** INCOMPLETE_V385_FIX
- **Prior_V382_ID:** V382-V3-C22
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:9-39, 139-154`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:163-190`
  - Đối chiếu UavNetSim: `third_party/UavNetSim/phy/channel.py:143-198`
- **Bằng chứng code & đối chiếu UavNetSim/Paper:**
  `_accumulate_rf_v383` (`source_overlap_v383.py:38`) chỉ tích lũy `power * dt` ở miền phát, rồi đến cuối khung `_source_frame_sinr_v319` (`source_overlap_v383.py:146-153`) mới nhân toàn bộ phơi nhiễm và `desired_w` với `s.gain` tại thời điểm giải mã. Trong `UavNetSim` (`channel.py:143-198`), việc đánh giá gain ở cuối khung chỉ sai lệch không đáng kể vì UAV di chuyển liên tục (~1.6 cm trong `800 µs`) và không có vùng blackout bước nhảy. Trái lại, ở V385 Neighbor82, `source_dynamic_phy_v330` bị cấm (`V385-W3-C09`) khiến vị trí và `s.gain` nhảy bậc tới 15–20 m tại ranh giới tick `1.0 s`, đồng thời `rx_lock == -1` trong `route_mode == 2` bỏ qua hoàn toàn khối kiểm tra hỏng khung xuyên tick ở `events_v67.py:163-190`.
- **Nguyên nhân gốc (Root Cause):** Áp dụng công thức `decode-time gain` của mô phỏng liên tục `UavNetSim` lên mô hình kênh bước nhảy rời rạc `1.0 s` mà không tích phân `P_tx(t) * G(t) * dt` qua ranh giới tick hoặc không kiểm tra corrupt khi `gain` thay đổi giữa tick.
- **Tác động định lượng / phản ví dụ cụ thể:**
  Gói DATA dài `800 µs` bắt đầu lúc `t = 0.999210 s` trong vùng Manhattan blackout (`gain = 0.0` suốt `790 µs`, tức **98.75% thời lượng gói**) và kết thúc lúc `t = 1.000010 s` sau khi UAV nhảy khỏi blackout (`gain = 1e-7`). Tại `t = 1.000010 s`, `_source_frame_sinr_v319` áp `gain = 1e-7` cho toàn bộ khung -> gói vẫn vượt ngưỡng SINR và được giải mã thành công phi vật lý. Tương tự, một nguồn nhiễu nằm trong blackout ở tick $k$ nhưng thoát blackout ở tick $k+1$ sẽ gây nhiễu ngược thời gian với hệ số LoS mới.

### [V385-W3-C20] NumPy Oracle `compute_channel_gain_v67_np._in_bo` thiếu kiểm tra ngoài biên Manhattan Blackout so với Warp `_in_blackout_v67`
- **Mức độ:** MEDIUM
- **Trạng thái xác minh:** ARBITER_CONFIRMED (Chỉ Agent B: `W3-B-10`; Trọng tài xác minh và đính chính cơ chế clamp)
- **Reachability:** SHARED_CORE
- **V385_Status:** BRAND_NEW_BUG
- **Prior_V382_ID:** NONE
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:52-65` (NumPy oracle `_in_bo`)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:134-137` (Warp `_in_blackout_v67`)
- **Bằng chứng code & đối chiếu UavNetSim/Paper:**
  Warp `_in_blackout_v67` (`phy_v67.py:134-135`) kiểm tra ngoài biên trước khi clamp:
  ```python
  if blackout_shape_id == 0 and (x<0.0 or y<0.0 or x>=float(grid_w)*cell_size_m or y>=float(grid_w)*cell_size_m):
      return 0
  ```
  Trong khi đó, NumPy oracle `_in_bo` (`phy_v67.py:52-65`) **không có** điều kiện trả `False` khi tọa độ ngoài biên mà lập tức clamp:
  ```python
  cx = max(0, min(grid_w - 1, int(math.floor(x / cell_size_m))))
  cy = max(0, min(grid_w - 1, int(math.floor(y / cell_size_m))))
  ```
  *(Đính chính kỹ thuật từ Trọng tài: Agent B nhầm rằng NumPy thực hiện negative wrap-around `blackout[-1, 1] == blackout[99, 1]`; thực tế `_in_bo` dùng `max(0, ...)` nên **clamp vào ô biên `0`**, không wrap về `99`. Tuy nhiên, lỗi bất nhất giữa Oracle và Warp ở tọa độ ngoài biên là hoàn toàn có thật.)*
- **Nguyên nhân gốc (Root Cause):** Bổ sung chốt kiểm tra ngoài biên trong Warp `_in_blackout_v67` nhưng quên đồng bộ vào hàm đối chiếu `compute_channel_gain_v67_np._in_bo`.
- **Tác động định lượng / phản ví dụ cụ thể:**
  Với `grid_w = 100, cell_size_m = 10.0`, vùng Manhattan blackout đặt tại ô biên `(0, 1)` với `radius = 0`. Tại vị trí ngoài biên `x = -10.0, y = 10.0`: Warp `_in_blackout_v67` trả về `0` (không blackout, `gain > 0`), còn NumPy `_in_bo` clamp về `cx = 0, cy = 1` và trả về `True` (blackout, `gain = 0.0`).

### [V385-W3-C21] Năng lượng RX đa kênh (`source_multichannel != 0`) gộp `busy_rf_w = max(p_ch1, p_ch6, p_ch11)` xuyên kênh trực giao
- **Mức độ:** MEDIUM
- **Trạng thái xác minh:** ARBITER_CONFIRMED (Chỉ Agent B: `W3-B-13` phần 1; Trọng tài đã xác minh trực tiếp mã nguồn)
- **Reachability:** SHARED_CORE
- **V385_Status:** BRAND_NEW_BUG
- **Prior_V382_ID:** NONE
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:96-102`
- **Bằng chứng code & đối chiếu UavNetSim/Paper:**
  ```python
  if dims.radio_listen_energy != 0 and not rx_txing:
      busy_rf_w = (p_ch1 + p_ch6 + p_ch11 if dims.source_multichannel == 0
                   else wp.max(p_ch1, wp.max(p_ch6, p_ch11)))
      if busy_rf_w >= cca_th:
          s.rx_decoded_airtime_us[e,rx] += dt
  ```
  Khi `dims.source_multichannel != 0`, `busy_rf_w` lấy giá trị lớn nhất trên cả 3 kênh trực giao CH1, CH6, CH11 thay vì kênh mà radio `rx` đang lắng nghe.
- **Nguyên nhân gốc (Root Cause):** Không theo dõi kênh thu hiện hành của `rx` trong phép tính `busy_rf_w` cho `radio_listen_energy`.
- **Tác động định lượng / phản ví dụ cụ thể:**
  Khi bật `source_multichannel = 1` và `radio_listen_energy = 1`: nút A nghe trên CH1 (im lặng), nút B phát trên CH6 với công suất thu tại A vượt `cca_th`. `busy_rf_w = p_ch6 >= cca_th` khiến nút A bị cộng `rx_decoded_airtime_us` và trừ năng lượng RX cho lưu lượng trên kênh trực giao.

### [V385-W3-C22] Nhánh `ST_TX_ACK` trong `_finish_tx_v67` gọi lại `_frame_airtime_v67` sau khi đã gán `s.state[e, tx] = ST_IDLE`
- **Mức độ:** MEDIUM
- **Trạng thái xác minh:** ARBITER_CONFIRMED (Chỉ Agent B: `W3-B-14` #1; Trọng tài đã xác minh trực tiếp mã nguồn)
- **Reachability:** LEGACY
- **V385_Status:** BRAND_NEW_BUG
- **Prior_V382_ID:** NONE
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:77, 87, 89, 100-101`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:227-235`
- **Bằng chứng code & đối chiếu UavNetSim/Paper:**
  Trong `event_finish_v383.py`:
  ```python
   77: finished_us=_frame_airtime_v67(s,dims,e,tx)
  ...
   87: s.state[e, tx] = wp.int8(ST_IDLE)
   88: s.deadline[e, tx] = NEVER_US
   89: if st == ST_TX_ACK:
  ...
  100:     if dims.route_mode == 2:
  101:         sinr = _source_frame_sinr_v319(s,dims,e,tx,rx,0,_frame_airtime_v67(s,dims,e,tx),noise_w)
  ```
  Hàm `_frame_airtime_v67` (`event_queue_v383.py:228-235`) kiểm tra `if int(s.state[e, tx]) == ST_TX_ACK: return TX_MAC_ACK_US`. Do dòng 87 đã gán `s.state[e, tx] = ST_IDLE`, lời gọi ở dòng 101 không còn thấy `ST_TX_ACK` và trả sai thời lượng (HELLO hoặc DATA thay vì `TX_MAC_ACK_US`), dù `finished_us` đã được tính đúng ở dòng 77.
- **Nguyên nhân gốc (Root Cause):** Gọi lại `_frame_airtime_v67` thay vì dùng biến `finished_us` đã lưu trước khi reset `s.state`.
- **Tác động định lượng / phản ví dụ cụ thể:**
  Trong mọi kịch bản rơi vào `st == ST_TX_ACK` với `route_mode == 2`, mẫu số `duration` của `_source_frame_sinr_v319` bị chia sai từ `TX_MAC_ACK_US` (`304 µs`) thành `NEIGHBOR82_TX_US` (`328 µs`) hoặc độ dài gói DATA (`> 2000 µs`), làm méo SINR của khung ACK.

### [V385-W3-C23] `_sum_interf_v67` dùng nhầm kênh phát chính thay vì kênh direct ACK khi `rx_lock_direct_ack == 1`
- **Mức độ:** MEDIUM
- **Trạng thái xác minh:** ARBITER_CONFIRMED (Chỉ Agent B: `W3-B-14` #3; Trọng tài đã xác minh trực tiếp mã nguồn)
- **Reachability:** LEGACY
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V3-C19
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:57, 64`
- **Bằng chứng code & đối chiếu UavNetSim/Paper:**
  Trong `_sum_interf_v67` (`mac_v67.py:57, 64`), phép kiểm tra chồng kênh `_channel_overlaps_v323` luôn truyền tham số kênh mục tiêu là `int(s.dsdv_purge_due[e, excl + 2*dims.n_radio])` (kênh phát chính của `excl`), ngay cả khi `s.rx_lock_direct_ack[e, rx] == wp.uint8(1)` (lúc này khung đang khóa là direct ACK có kênh lưu tại `excl + 3*dims.n_radio`).
- **Nguyên nhân gốc (Root Cause):** Không rẽ nhánh chỉ số kênh theo cờ `s.rx_lock_direct_ack[e, rx]` trong `_sum_interf_v67`.
- **Tác động định lượng / phản ví dụ cụ thể:**
  Khi bật `source_multichannel == 1` trên đường dẫn sử dụng `rx_lock` (`route_mode != 2`), nếu `excl` phát khung chính trên CH1 và direct ACK trên CH6, `_sum_interf_v67` so sánh nhiễu của direct ACK theo CH1 thay vì CH6, bỏ sót nhiễu đồng kênh CH6 và tính nhầm nhiễu từ CH1.

## CÁC PHÁT HIỆN BỊ BÁC BỎ (ARBITER_REJECTED)

### [V385-W3-R01] Bác bỏ cáo buộc `step_v316_masked_chunk` thiếu bước zero-out các bộ tích lũy airtime/energy (Agent A: `W3-A-17` #1)
- **Nguồn phát hiện:** Chỉ Agent A (`W3-A-17` #1 — `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v316_chunk.py:14-24`).
- **Kết luận trọng tài:** **`ARBITER_REJECTED (False Positive)`**
- **Bằng chứng bác bỏ từ mã nguồn V385:**
  1. **Đúng hợp đồng thiết kế của `step_v67`:** Kiểm tra trực tiếp `events_v67.py:433-446` (`step_v67`) và `events_v316_chunk.py:14-24` (`step_v316_masked_chunk`): cả hai kernel đều chỉ gọi trực tiếp `_step_v67_lane(e, s, dims, dur_us, max_ev, tx_p, cca_th, noise_w, snr_th)` và **đều dựa vào hợp đồng xóa bộ đệm từ phía host caller** (`runtime_v67.py`) trước mỗi bước mô phỏng. Việc `step_v316_masked_chunk` không tự zero-out bên trong kernel là hành vi nhất quán 100% với `step_v67`, không phải lỗi thiếu sót.
  2. **Không có caller sản xuất nào:** Kết quả `grep -rn "step_v316_masked_chunk"` trên toàn bộ mã nguồn V385 xác nhận **0 production callers**; hàm này chỉ được gọi duy nhất tại bài test tương đương `tests/test_v316_chunk_equivalence.py:29`.
