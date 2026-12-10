# BÁO CÁO TRỌNG TÀI ĐỘC LẬP V387 — DOMAIN Y3 (NETWORKING VS UAVNETSIM)

- **Vai trò:** 3rd-Agent Independent Arbiter & Consensus Verifier (Phase 2 — V387 Domain Y3).
- **Mã nguồn V387 xác minh (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v387/V387_FULL_SOURCE_97_ISSUE_CPU_EVIDENCE_20261210/SOURCE`
- **Tham chiếu UavNetSim:** `.../SOURCE/third_party/UavNetSim` (pinned SHA `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`)
- **Báo cáo đầu vào:**
  - Discovery Agent A: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v387_audit_reports/domainY3_agentA.md` (16 mục: `Y3-A-01` .. `Y3-A-16`)
  - Discovery Agent B: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v387_audit_reports/domainY3_agentB.md` (20 mục: `Y3-B-01` .. `Y3-B-20`)
- **Ngày lập báo cáo:** 2026-12-10

## BẢNG TỔNG HỢP TRỌNG TÀI V387 DOMAIN Y3

| Chỉ tiêu | Số lượng | Chi tiết |
| :--- | :---: | :--- |
| Tổng phát hiện Agent A | **16** | `Y3-A-01` .. `Y3-A-16` |
| Tổng phát hiện Agent B | **20** | `Y3-B-01` .. `Y3-B-20` |
| **`CONSENSUS_ACCEPTED`** (A + B) | **17** | `Y3-C01` .. `Y3-C17` |
| **`ARBITER_CONFIRMED`** (Single-Agent) | **4** | `Y3-C18` (chỉ A), `Y3-C19` (chỉ B), `Y3-C20` (chỉ B), `Y3-C21` (chỉ B) |
| **`ARBITER_REJECTED`** (False Positive) | **1** | `Y3-R01` (từ A `Y3-A-16` #3) |
| **Tổng mục xác nhận duy nhất** | **21** | `Y3-C01` .. `Y3-C21` |
| **Phân loại `Bug_Class`** | **17 `CODE_BUG` / 4 `RESEARCH_DESIGN`** | `RESEARCH_DESIGN`: `Y3-C09`, `Y3-C10`, `Y3-C13`, `Y3-C17` |
| **Phân bố Mức độ** | **0 CRITICAL / 9 HIGH / 10 MEDIUM / 2 LOW** | `HIGH`: `C01`, `C02`, `C04`, `C05`, `C06`, `C07`, `C11`, `C12`, `C19`; `MEDIUM`: `C03`, `C08`, `C09`, `C10`, `C13`, `C14`, `C15`, `C16`, `C18`, `C20`; `LOW`: `C17`, `C21` |
| **Phân bố Reachability** | **14 `ACTIVE_NEIGHBOR82` / 5 `SHARED_CORE` / 2 `LEGACY`** | `SHARED_CORE`: `C06`, `C07`, `C11`, `C20`, `C21`; `LEGACY`: `C16`, `C17`; còn lại 14 mục thuộc `ACTIVE_NEIGHBOR82` |
| **Phân bố Trạng thái V387** | **4 `PARTIAL_FIX_V387` / 1 `NEW_IN_V387` / 16 `UNFIXED_IN_V387`** | `PARTIAL_FIX_V387`: `C01`, `C03`, `C18`, `C21`; `NEW_IN_V387`: `C15`; còn lại 16 mục `UNFIXED_IN_V387` |

### Xác Minh Các Bản Vá Mạng V387 (Đối Chiếu Trực Tiếp Mã Nguồn V387)

1. **`phy_v67.py:195-238` (290 LOC — `X3-C02`):** **ĐÃ VÁ ĐÚNG TRÊN WARP KERNEL.** Kernel Warp đã sắp xếp tọa độ đầu mút vật lý `(ax,ay,az) <= (bx1,by1,bz1)` cho toàn bộ **5 mode vật cản (`0..4`)**, bao gồm `uavnetsim_a2a` (`id=4`), và truyền đầu mút đã chuẩn hóa vào cả `_segment_hits_rect3d_height_v251`, `_roof_loss_rect_v250` lẫn các kiểm tra hình trụ. Chỉ còn phần sót nhỏ `LOW` trên hàm tham chiếu NumPy `compute_channel_gain_numpy_v67` (`phy_v67.py:77-129`, tách thành `Y3-C21`).
2. **`mac_storage_v383.py:78-124` (232 LOC — `X3-C01`):** **VÁ CHƯA KÍN (`PARTIAL_FIX_V387`).** V387 đã thay guard toàn cục `state` bằng `protects_head` cho `p == 0`, nhưng vẫn bỏ sót nhánh `s.frozen[e, r] == 1` (khi `state == ST_IDLE, active_slot == -1`), nhánh contending slot ở `p >= 1` khi `p == 0` unroutable (`Y3-C01`), và thiếu cơ chế fallback eviction thực tế trên GCS trong khi `tests/test_v387_x3_c01_ack_no_starve.py:11-12` bơm giả `PKT_DATA` vào `radio=2` (`Y3-C18`).
3. **`inject_v67.py:486-504` (550 LOC — `X3-C04`):** **VÁ CHƯA KÍN (`PARTIAL_FIX_V387`).** Đã vá đúng phần work-conserving `own_eligible` (`if own_eligible < dims.k_entries - peer_quota: peer_quota = dims.k_entries - own_eligible`) và xác nhận `_pack_pending_entry_v276:270-274` có sẵn bộ lọc `ack_origin_gen` / `_inflight_covers_v305`, nhưng vẫn giữ tie-break xoay theo giây `int(s.now[e]) // 1000000` (trái docstring dòng 288) và vượt ngưỡng 500 LOC (`Y3-C03`).

---

## DANH SÁCH LỖI XÁC NHẬN (`Y3-C01` – `Y3-C21`)

### [Y3-C01] Guard `not (protects_head and p == 0)` trong `mac_storage_v383.py:78-124` bỏ sót `frozen == 1` (`ST_IDLE`) và contending slot ở `p >= 1`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** PARTIAL_FIX_V387
- **Mã V386 tương ứng:** X3-C01
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:78-124`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:93-135`, `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:247-252`, `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:312-317`
- **Bằng chứng mã nguồn V387:**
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
  Trong khi đó, khi radio bị đóng băng backoff (`events_v67.py:247-252`, `mac_v67.py:262-267`, `event_queue_v383.py:312-317`), code đặt `s.frozen[e,r] = wp.uint8(1)`, giữ `s.backoff_rem[e,r] > 0`, nhưng chuyển `s.state[e,r] = wp.int8(ST_IDLE)` với `active_slot == -1`. Ngoài ra `_select_routable_slot_v67` (`mac_v67.py:93-135`) có thể chọn gói routable đầu tiên ở `p >= 1` khi `p == 0` mất tuyến.
- **Nguyên nhân gốc (Root Cause):** Điều kiện `not (protects_head and p == 0)` giả định sai rằng gói đang tranh chấp luôn nằm ở `p == 0` và chỉ tồn tại khi `state in (ST_DIFS, ST_BACKOFF, ST_SIFS)`, bỏ qua cả trạng thái đóng băng `ST_IDLE` với `frozen == 1` lẫn gói đang tranh chấp thực tế ở `p >= 1`.
- **Tác động:** Khi `frozen == 1` trên hàng đợi có `PKT_DATA` ở `p == 0`, `_qpush_v67(PKT_E2E_ACK)` evict nhầm gói head `p == 0` mà không xóa `frozen`/`backoff_rem`, làm `PKT_E2E_ACK` thừa hưởng trái phép bộ đếm backoff cũ; đồng thời có thể evict gói `PKT_DATA` đang tranh chấp ở `p >= 1`.

### [Y3-C02] `radio_energy_v383.py:34-44` và `one_hop_energy_ledger_v386.py:72-73` trừ `total_us` (`main_us + ack_us`) cộng dồn thay vì `tx_union_s`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X3-C03
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:34-44`, `scripts/gpu/one_hop_energy_ledger_v386.py:71-75`, `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:67, 86-102`
- **Bằng chứng mã nguồn V387:**
  ```python
  # radio_energy_v383.py:39-44
  if dims.radio_listen_energy!=0:
      listen_s=wp.max(0.0,dt_s-float(total_us)*1.e-6)
      decoded_s=wp.min(listen_s,wp.max(0.0,float(net.rx_decoded_airtime_us[e,u])*1.e-6))
      listen_j=idle_w*listen_s+(rx_w-idle_w)*decoded_s
  ```
  Và trong bản cập nhật V387 `scripts/gpu/one_hop_energy_ledger_v386.py:72-75`:
  ```python
  tx_us=wp.to_torch(n['tx_airtime']).detach().cpu()[:,:6].float()
  non_tx_s=torch.clamp(float(world.params.dt_s)-tx_us*1e-6,min=0.)
  ```
- **Nguyên nhân gốc (Root Cause):** Trong mode-2, `total_us = main_us + ack_us` cộng dồn cả `ST_TX` lẫn direct PHY ACK sidecar chạy song song (`total_us > tx_union_us`), trong khi `source_overlap_v383.py:67,86-102` tính `rx_decoded_airtime_us` trên phần bù `not rx_txing` (`dt_s - tx_union_s`). Trừ `total_us` gây trừ kép phần chồng lấn.
- **Tác động:** Thiếu hụt `listen_s`, cắt xén sai `decoded_s`, làm sai lệch cả `radio_listen_energy_j` lẫn khoản hoàn trừ `funded_idle_baseline_v386` (nhất là khi TX và PHY ACK chồng lấn lớn trong bước `dt_s`).

### [Y3-C03] `_pack_mule_tier_topk_v384` (`inject_v67.py`) vẫn xoay tie-break theo `now // 1_000_000` trái docstring và phình lên 550 LOC
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** PARTIAL_FIX_V387
- **Mã V386 tương ứng:** X3-C04
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:288, 294, 337, 343, 486-504` (550 LOC)
- **Bằng chứng mã nguồn V387:**
  ```python
  # inject_v67.py:288, 294, 337, 343
  # ties rotate source order by packet sequence to avoid fixed-ID bias.
  ...
  org=(kk+u+(int(s.now[e])//1000000)) % dims.n_uav if tier==1 else kk
  ...
  cid=(jj+(int(s.now[e])//1000000)) % dims.num_cells
  ```
  Bản vá V387 đã sửa đúng nhánh work-conserving `own_eligible` ở dòng `486-504` và `_pack_pending_entry_v276:270-274` đã lọc `ack_origin_gen` / `_inflight_covers_v305`, nhưng 3 biểu thức xoay vòng vẫn dùng `int(s.now[e]) // 1000000` và tổng số dòng đạt 550 LOC (> 500 LOC).
- **Nguyên nhân gốc (Root Cause):** Chỉ vá phần phân bổ quota mà quên đổi offset xoay vòng sang `int(s.next_seq[e])` như chú thích dòng 288 và không tách packer ra module riêng.
- **Tác động:** Mọi gói DATA bơm trong cùng một giây nhận cùng thứ tự ưu tiên cố định khi đồng hạng `gen`; vượt ngưỡng độ dài module chuẩn 500 LOC.

### [Y3-C04] Vòng lặp 1 lượt `for r in range(dims.n_radio)` tạo thiên lệch theo chỉ số radio tại các sự kiện đồng thời `t_min`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X3-C05
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:231-413`
- **Bằng chứng mã nguồn V387:**
  Loop 1 (`events_v67.py:296-306`) gộp finish TX, finish direct ACK và start direct ACK trong cùng một vòng `for r`; Loop 2 (`events_v67.py:308-413`) cập nhật `state[e, r] = ST_TX` tại chỗ trong cùng vòng `for r in range(dims.n_radio)` với `_arm_idle_v67(r)`.
- **Nguyên nhân gốc (Root Cause):** Không tách hàng rào 3 pha tuần tự tại cùng mốc `t_min` (tất cả finish -> tất cả timer/start đồng thời -> tất cả idle re-arm).
- **Tác động:** Khi UAV ID nhỏ và UAV ID lớn hết backoff tại cùng `t_min`, UAV ID nhỏ luôn chiếm kênh trước và ép UAV ID lớn đóng băng backoff thay vì xảy ra va chạm thật, phá vỡ tính công bằng hoán vị chỉ số UAV.

### [Y3-C05] `_v316_start_source_direct_ack` đóng băng `ST_DIFS`/`ST_BACKOFF` ngay lập tức, bỏ qua `listen()` 1 µs và `wait_idle_channel()` 20 µs của `UavNetSim`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X3-C08
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:305-317`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:251-258`, `third_party/UavNetSim/mac/csma_ca.py:188-209`
- **Bằng chứng mã nguồn V387:**
  `event_queue_v383.py:305-317` chuyển thẳng listener từ `ST_DIFS`/`ST_BACKOFF` về `ST_IDLE` ngay tại `now` (kể cả khi `deadline == now`) mà không dùng cơ chế polling `source_listen_poll_due` 1 µs và lưới `SLOT_DURATION = 20 µs` như `_start_v67`.
- **Nguyên nhân gốc (Root Cause):** Bỏ qua hàng rào polling cảm nhận kênh `1 µs` của `UavNetSim` khi khởi phát direct PHY ACK sidecar.
- **Tác động:** Tạo bất nhất quán giữa DATA/HELLO và Direct PHY ACK về thời điểm đóng băng và re-arm tranh chấp kênh, làm lệch xác suất va chạm so với `CsmaCa` của `UavNetSim`.

### [Y3-C06] `_accumulate_rf_v383` và `_source_overlap_energy_v384` thiếu kiểm tra `s.radio_alive[e, other]`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X3-C07
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:15-38, 71-95`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:51, 143`
- **Bằng chứng mã nguồn V387:**
  Các vòng lặp `for other in range(n):` trong `_accumulate_rf_v383` và `_source_overlap_energy_v384` đọc thẳng `s.gain[e, other, rx]` mà không kiểm tra `s.radio_alive[e, other] == wp.uint8(0)`.
- **Nguyên nhân gốc (Root Cause):** Quên kiểm tra cờ sống `radio_alive` và phụ thuộc ngầm vào việc `gain` được xóa về `0.0` ở lần cập nhật PHY kế tiếp.
- **Tác động:** Nếu radio chết hoặc cạn pin giữa bước (hoặc khi bật cache gain 100 ms trong `source_dynamic_phy_v330`), radio chết vẫn cộng nhiễu giả vào SINR và `rx_decoded_airtime_us` của các node sống.

### [Y3-C07] `WarpParallelMissionV80.__init__` ghi đè vô điều kiện `dims.ack_tx_power_w = 0.1`, vô hiệu hóa nhánh thừa kế `ack_tx_w_v383`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X3-C06
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:139`, `research/zhang_xue/src/zhang_xue/gpu/kernels/ack_rf_v383.py:6`
- **Bằng chứng mã nguồn V387:**
  `mission_v80.py:139` luôn gán `self.network.dims.ack_tx_power_w = float(params.ack_power_w_v373)` (mặc định `0.1`), khiến nhánh kế thừa công suất phát của `ack_tx_w_v383` (`else tx_p`) không bao giờ được kích hoạt trong `WarpParallelMissionV80`.
- **Nguyên nhân gốc (Root Cause):** Không kiểm tra điều kiện override công suất ACK trước khi ghi đè giá trị mặc định `0.0` trong `dims`.
- **Tác động:** Mọi thí nghiệm cố định `tx_power_w != 0.1 W` (như `0.05 W` hoặc `0.5 W`) trên `WarpParallelMissionV80` đều bị ép phát ACK ở `0.1 W`, gây bất đối xứng vùng phủ chiều đi/chiều về.

### [Y3-C08] Bộ định thời DSDV `waiting_list` 600 ms (`dsdv_purge_due[e, r + n_radio]`) vẫn kích hoạt trong Neighbor82
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X3-C09
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:137-139`, `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:212-215, 258-260`
- **Bằng chứng mã nguồn V387:**
  `reset_v67.py:139` thiếu điều kiện `and dims.neighbor82_v377 == 0` khi đặt lịch `DSDV_WAITING_POLL_US = 600_000` cho `dsdv_purge_due[e, r + n_radio]`.
- **Nguyên nhân gốc (Root Cause):** Sót điều kiện loại trừ khi tắt timer DSDV không dùng trong Neighbor82.
- **Tác động:** Lãng phí hàng nghìn lần đánh thức sự kiện no-op và gọi thừa `_source_overlap_energy_v384` mỗi episode.

### [Y3-C09] Direct PHY ACK sidecar phát song song với `ST_TX` (full-duplex tự gây nhiễu) trong giao thức tùy chỉnh Neighbor82
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** RESEARCH_DESIGN
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X3-C10
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:257-264`, `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:261-285`, `third_party/UavNetSim/routing/dsdv/dsdv.py:201-207`, `third_party/UavNetSim/entities/drone.py:432-458`, `third_party/UavNetSim/phy/channel.py:164-166, 182-187`
- **Bằng chứng mã nguồn V387:**
  Đối chiếu `third_party/UavNetSim/` xác nhận DSDV gốc gọi thẳng `phy.unicast(ack_packet, src_drone_id)` sau `SIFS_DURATION` mà không khóa `channel_states[tx]` và gán `gain = 1.0` trên cùng transmitter. V387 dùng chung nhánh `if dims.route_mode == 2:` cho cả DSDV và Neighbor82.
- **Nguyên nhân gốc (Root Cause):** Bảo toàn quirk SimPy của `UavNetSim-v1` ở tầng PHY/MAC khi mở rộng sang giao thức tùy chỉnh Neighbor82 (`neighbor82_v377 == 1`).
- **Tác động:** Hợp lệ để giữ parity DSDV gốc, nhưng tạo hành vi full-duplex phi vật lý (radio đơn ăng-ten vừa phát DATA vừa phát PHY ACK và tự gây nhiễu) trong các thí nghiệm Neighbor82; cần ghi rõ trong giả định/Limitations.

### [Y3-C10] `GPUWorldV80Params.validate()` khóa cứng Neighbor82, Power Control và Radio Listen Energy chỉ chạy trên `device == 'cpu'`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** RESEARCH_DESIGN
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X3-C11
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:54-108`
- **Bằng chứng mã nguồn V387:**
  Các điều kiện kiểm định trong `GPUWorldV80Params.validate()` (`mission_v80.py:54-108`) vẫn ép `self.device == 'cpu'` và cấm `source_dynamic_phy_v330` khi bật `neighbor82_v377`, `ack_power_w_v373`, `gcs_hello_power_w_v373`, `radio_listen_energy_v345`, `data_power_control_v343`.
- **Nguyên nhân gốc (Root Cause):** Rào chắn an toàn có chủ đích trong giai đoạn pilot CPU trước khi hoàn tất kiểm chứng CUDA parity.
- **Tác động:** Chặn việc chạy huấn luyện MARL Neighbor82 V387 trên GPU CUDA cho đến khi hoàn tất đối chứng parity.

### [Y3-C11] `_deliver_data_v67` so sánh thô `int(np_v) > old_pos` trên giá trị EWMA Q8 khi `aoi_ewma == 1` và `static_raw_count == False`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X3-C12
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:156-203`
- **Bằng chứng mã nguồn V387:**
  Khi `aoi_ewma == 1` và `static_raw_count == False`, `_deliver_data_v67` (`mac_delivery_v383.py:181-203`) so sánh `int(np_v) > old_pos` trên thang Q8 (`256x`), cộng trực tiếp chênh lệch Q8 vào `gcs_max_gain_v364`/`peer_max_gain_v364` và bỏ qua cập nhật mới hơn nếu giá trị EWMA Q8 không lớn hơn chặt giá trị cũ.
- **Nguyên nhân gốc (Root Cause):** Chưa đồng bộ thang UQ8.8 và chưa tách điều kiện độ tươi bằng chứng (`gen` mới hơn) khỏi điều kiện đơn điệu giá trị.
- **Tác động:** Thổi phồng `256x` chỉ số max-gain và làm rớt âm thầm bằng chứng mới tươi hơn khi bật `aoi_ewma == 1, static_raw_count == False`.

### [Y3-C12] `stats_retry` đếm thừa lần hết hạn retry cuối cùng (+25% sai lệch so với `UavNetSim`)
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X3-C13
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:351-357, 382-388`, `third_party/UavNetSim/mac/csma_ca.py:171-181`
- **Bằng chứng mã nguồn V387:**
  Cả hai nhánh timeout ACK (`ST_WAIT_ACK` và `decouple_wait_ack`) đều gọi `wp.atomic_add(s.stats_retry, e, 1)` trước khi kiểm tra `if ret >= dims.max_retx:` để hủy gói, trái với `UavNetSim/mac/csma_ca.py:171-181`.
- **Nguyên nhân gốc (Root Cause):** Đặt lệnh cộng `stats_retry` trước nhánh rẽ `else:` (phát lại thật sự).
- **Tác động:** Mỗi gói rớt vì cạn retry bị cộng thừa `+1` lần retry (với `MAX_RETRANSMISSION_ATTEMPT = 5`, số đếm ghi `5` thay vì `4`, sai lệch `+25%`).

### [Y3-C13] Mặc định `cw_inclusive_upper = 1` lấy mẫu backoff `[0, CW]` thay vì `[0, CW - 1]` của `UavNetSim`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** RESEARCH_DESIGN
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X3-C14
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py:77`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:47-50`, `third_party/UavNetSim/mac/csma_ca.py:68-70`
- **Bằng chứng mã nguồn V387:**
  `runtime_v67.py:77` đặt mặc định `cw_inclusive_upper: int = 1` (rút `[0, cw]` = 32 giá trị tại `cw_min = 31`), trong khi `UavNetSim/mac/csma_ca.py:70` rút `randint(0, contention_window - 1)` (31 giá trị). (`mission_v79_parameters.py:100-103` đã ép `= 0` cho `uavnetsim_a2a`, nhưng gọi trực tiếp `WarpCompressedRadioNetworkV67` vẫn giữ `1`).
- **Nguyên nhân gốc (Root Cause):** Mặc định theo chuẩn IEEE 802.11 `[0, CW]` thay vì khớp quirk `randint(0, cw - 1)` của `UavNetSim`.
- **Tác động:** Lệch `+0.5` slot (`+10 µs`) backoff trung bình ở lần thử đầu khi benchmark trực tiếp `WarpCompressedRadioNetworkV67` mà không truyền `cw_inclusive_upper=0`.

### [Y3-C14] Lệch pha 328 µs giữa `hello_rx_at_us` và `route_expiry` tại biên TTL trong mặt nạ one-hop
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X3-C15
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `scripts/gpu/one_hop_world_v365.py:50-59`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:179`, `research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py:288, 293`
- **Bằng chứng mã nguồn V387:**
  `hello_rx_at_us` lưu mốc bắt đầu phát HELLO (sớm hơn `~328 µs`), còn `route_expiry` tính theo mốc kết thúc giải mã HELLO (`t_rx + ROUTE_TTL_US`), trong khi `_one_hop_allowed_v365` kiểm tra đồng thời cả hai điều kiện.
- **Nguyên nhân gốc (Root Cause):** Không đồng nhất mốc thời gian tham chiếu giữa `hello_rx_at_us` và `route_expiry`.
- **Tác động:** Tạo cửa sổ lệch pha `328 µs` trước khi hết hạn tuyến, nơi bảng định tuyến vẫn mở nhưng mặt nạ hành động đã khóa láng giềng.

### [Y3-C15] Hardcode cứng `6` UAV / `7` radio và `0.1 W` nền tiếp tục tồn tại và phát sinh thêm lát cắt `[:, :6]` mới tại `one_hop_energy_ledger_v386.py:74`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** NEW_IN_V387
- **Mã V386 tương ứng:** X3-C16
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `scripts/gpu/one_hop_energy_ledger_v386.py:15-27, 71-74`, `scripts/gpu/one_hop_world_v365.py:71, 73, 162, 169, 178`, `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:146, 246, 279, 286, 288, 310`
- **Bằng chứng mã nguồn V387:**
  ```python
  # scripts/gpu/one_hop_energy_ledger_v386.py:71-74 (dòng 74 mới thêm ở V387)
  listen=wp.to_torch(n['radio_listen_energy_j']).detach().cpu()[:,:6].float()
  tx_us=wp.to_torch(n['tx_airtime']).detach().cpu()[:,:6].float()
  non_tx_s=torch.clamp(float(world.params.dt_s)-tx_us*1e-6,min=0.)
  decoded_us=wp.to_torch(n['rx_decoded_airtime_us']).detach().cpu()[:,:6].float()
  ```
- **Nguyên nhân gốc (Root Cause):** Không tham số hóa theo `world.params.num_uavs` / `dims.n_uav` mà tiếp tục cắt lát cứng `[:, :6]` và `range(6)` ngay cả trong mã mới sửa ở V387.
- **Tác động:** Hỏng hoặc cắt xén dữ liệu UAV khi mở rộng cấu hình đàn `n_uav != 6`.

### [Y3-C16] Cụm lỗi nhánh Legacy `ST_TX_ACK` (`event_finish_v383.py:94, 108, 237, 240`, `mac_v67.py:57, 64`)
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** LEGACY
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X3-C17
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:77, 94, 108, 237, 240`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:57, 64`
- **Bằng chứng mã nguồn V387:**
  1. `event_finish_v383.py:94, 108`: đặt `s.state[e, tx] = ST_IDLE` ở dòng 94 trước khi gọi `_frame_airtime_v67(s, dims, e, tx)` ở dòng 108 thay vì tái dùng `finished_us` (dòng 77).
  2. `event_finish_v383.py:237, 240`: gán trùng lặp `s.q_expiry[e,rx,ns + 2*dims.q_cap]` hai lần liên tiếp.
  3. `mac_v67.py:57, 64`: `_sum_interf_v67` đọc sai kênh khi `rx_lock_direct_ack == 1`.
- **Nguyên nhân gốc (Root Cause):** Quên tái dùng `finished_us`, sót lệnh copy-paste và nhánh legacy chưa đồng bộ với logic kênh direct ACK.
- **Tác động:** Sai mẫu số thời lượng tính `_source_frame_sinr_v319` và nhiễu nếu bật nhánh legacy `ST_TX_ACK`.

### [Y3-C17] Vòng lặp purge DSDV vô hạn mỗi 2 giây (`routing_v312.py:120-149`) khớp quirk thượng nguồn `UavNetSim`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** LOW
- **Phân loại (Bug_Class):** RESEARCH_DESIGN
- **Khả năng chạm tới (Reachability):** LEGACY
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X3-C18
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py:120-149`, `third_party/UavNetSim/routing/dsdv/dsdv_routing_table.py:62-75`
- **Bằng chứng mã nguồn V387:**
  `_v315_purge_dsdv` tiếp tục cập nhật lại timestamp cho các mục đã có `route_dist == 127` thay vì bỏ qua, khớp trực tiếp với `self.table[key2][3] = self.env.now` trong `third_party/UavNetSim/routing/dsdv/dsdv_routing_table.py:62-75`.
- **Nguyên nhân gốc (Root Cause):** Tái hiện có chủ đích quirk purge DSDV của `UavNetSim-v1` để bảo toàn parity DSDV thuần (`neighbor82_v377 == 0`).
- **Tác động:** Gây lặp triggered HELLO trong chế độ DSDV thuần (không ảnh hưởng Neighbor82).

### [Y3-C18] Thiếu fallback eviction thực tế trên GCS khi đầy `PKT_E2E_ACK` (test V387 bơm giả `PKT_DATA` vào GCS) và `pdr_seq_v308` đếm nhầm `v313_censored_unreceived_at_reset`
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** PARTIAL_FIX_V387
- **Mã V386 tương ứng:** X3-C19
- **Nguồn phát hiện:** Agent A (kèm đối chiếu phần đúng của Agent B về kế toán PDR)
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:88-120`, `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:365`, `research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:54-59`, `tests/test_v387_x3_c01_ack_no_starve.py:11-12, 31`
- **Bằng chứng mã nguồn V387:**
  1. `mac_storage_v383.py:95` chỉ tìm `int(s.q_type[e, r, ph]) == PKT_DATA`. Trong chạy thật, `inject_v67.py:365` chặn `if u >= dims.n_uav: return` nên GCS không bao giờ có `PKT_DATA`, khiến vòng lặp luôn trả `victim_pos = -1` và drop `PKT_E2E_ACK` mới khi GCS nghẽn; bài test `tests/test_v387_x3_c01_ack_no_starve.py:11-12` tự nhồi giả 2 gói `PKT_DATA` vào `radio=2` để vượt kiểm thử.
  2. Khi gói `PKT_DATA` gửi GCS bị evict cục bộ khỏi hàng đợi UAV, `pdr_seq_v308 > 0` vẫn được giữ nguyên (đúng cho mẫu số PDR như Agent B nhận xét), nhưng `reset_v67.py:58-59` lại đếm mọi `seq > 0` còn hạn vào `v313_censored_unreceived_at_reset`.
- **Nguyên nhân gốc (Root Cause):** Thiếu nhánh fallback thay thế `PKT_E2E_ACK` cũ hơn cùng `dst` trên GCS, và dùng chung một cờ `pdr_seq_v308` cho cả gói đã drop cục bộ lẫn gói in-flight bị cắt ngang bởi reset.
- **Tác động:** GCS vẫn drop `PKT_E2E_ACK` mới dưới nghẽn thực tế, và chỉ số `v313_censored_unreceived_at_reset` bị thổi phồng nếu có eviction trong 10 giây cuối episode.

### [Y3-C19] Đánh giá SINR theo `decode-time gain` kết hợp `rx_lock == -1` cho phép giải mã xuyên 98,75% blackout
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X3-C20
- **Nguồn phát hiện:** Agent B
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:9-39, 139-154`, `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:163-190`
- **Bằng chứng mã nguồn V387:**
  `_source_frame_sinr_v319` (`source_overlap_v383.py:139-154`) nhân toàn bộ phơi nhiễm và `desired_w` với `s.gain` tại thời điểm giải mã, đồng thời `rx_lock == -1` ở mode 2 bỏ qua khối kiểm tra hỏng khung xuyên tick (`events_v67.py:163-190`).
- **Nguyên nhân gốc (Root Cause):** Đánh giá gain tại cuối khung trên kênh bước nhảy 1.0 s mà không tích phân `P_tx(t) * G(t) * dt` theo từng đoạn thời gian.
- **Tác động:** Khung DATA 8,0 ms nằm trong blackout (`gain == 0`) suốt 7,9 ms đầu (98,75%) nhưng thoát blackout ở 0,1 ms cuối đúng lúc giải mã vẫn được tính `gain > 0` và giải mã thành công trọn vẹn.

### [Y3-C20] `busy_rf_w = max(p_ch1, p_ch6, p_ch11)` tính CCA/năng lượng thu xuyên kênh trực giao khi bật `source_multichannel`
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X3-C21
- **Nguồn phát hiện:** Agent B
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:96-102`
- **Bằng chứng mã nguồn V387:**
  `busy_rf_w = (p_ch1 + p_ch6 + p_ch11 if dims.source_multichannel == 0 else wp.max(p_ch1, wp.max(p_ch6, p_ch11)))` lấy công suất cực đại trên cả 3 kênh trực giao CH1/CH6/CH11.
- **Nguyên nhân gốc (Root Cause):** Không lọc theo kênh đang lắng nghe của radio `rx` khi bật đa kênh.
- **Tác động:** Radio nghe trên kênh rỗi vẫn bị báo bận CCA hoặc tính nhầm `rx_decoded_airtime_us` khi có truyền dẫn trên kênh trực giao khác.

### [Y3-C21] Hàm tham chiếu NumPy `compute_channel_gain_numpy_v67` chưa sắp xếp đầu mút theo tọa độ vật lý như bản Warp V387
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** LOW
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V387:** PARTIAL_FIX_V387
- **Mã V386 tương ứng:** X3-C02
- **Nguồn phát hiện:** Agent B
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:77-129`
- **Bằng chứng mã nguồn V387:**
  Trong V387, kernel Warp (`phy_v67.py:195-238`) đã sắp xếp `(ax,ay,az) <= (bx1,by1,bz1)` cho cả 5 mode, nhưng hàm tham chiếu CPU/NumPy `compute_channel_gain_numpy_v67` (`phy_v67.py:77-129`) vẫn duyệt `for j in range(i + 1, r_n)` và truyền thẳng `(p[e, i], p[e, j])` chưa sắp xếp theo tọa độ vật lý vào `segment_box_hit` / `roof_loss_rect_db`.
- **Nguyên nhân gốc (Root Cause):** Quên đồng bộ logic chuẩn hóa đầu mút vật lý từ kernel Warp sang hàm tham chiếu NumPy cùng tệp.
- **Tác động:** Khi hoán vị chỉ số `(i, j)` của 2 UAV trên tia lướt cạnh, bản NumPy có thể lật kết quả LoS/NLoS và lệch với bản Warp V387.

---

## DANH SÁCH BÁC BỎ (ARBITER_REJECTED / FALSE POSITIVES)

### [Y3-R01] Bác bỏ cáo buộc `step_v316_masked_chunk` thiếu bước zero-out các bộ tích lũy airtime/energy
- **Trạng thái thẩm định:** ARBITER_REJECTED
- **Nguồn phát hiện:** Agent A (`Y3-A-16` #3)
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v316_chunk.py:14-24`, `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:433-446`
- **Bằng chứng bác bỏ từ mã nguồn V387:**
  1. `step_v316_masked_chunk` và `step_v67` đều chỉ gọi trực tiếp `_step_v67_lane(...)` và tuân theo cùng một hợp đồng xóa bộ đệm từ phía host caller trước mỗi bước.
  2. Tệp `events_v316_chunk.py` không có caller sản xuất nào trong mã nguồn V387 (chỉ dùng trong kiểm thử đối chứng).
