# BÁO CÁO TRỌNG TÀI ĐỘC LẬP V386 — DOMAIN X3 (NETWORKING VS UAVNETSIM)

- **Vai trò:** 3rd-Agent Independent Arbiter & Consensus Verifier (Phase 2 — V386 Domain X3).
- **Mã nguồn V386 xác minh (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v386/V386_FULL_SOURCE_99_ISSUE_CPU_EVIDENCE_20261210/SOURCE`
- **Tham chiếu UavNetSim:** `.../SOURCE/third_party/UavNetSim` (pinned SHA `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`)
- **Báo cáo đầu vào:**
  - Discovery Agent A: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v386_audit_reports/domainX3_agentA.md` (18 mục: `X3-A-01` .. `X3-A-18`)
  - Discovery Agent B: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v386_audit_reports/domainX3_agentB.md` (20 mục: `X3-B-01` .. `X3-B-20`)
- **Ngày lập báo cáo:** 2026-12-10

## BẢNG TỔNG HỢP TRỌNG TÀI V386 DOMAIN X3

| Chỉ tiêu | Số lượng | Chi tiết |
| :--- | :---: | :--- |
| Tổng phát hiện Agent A | **18** | `X3-A-01` .. `X3-A-18` |
| Tổng phát hiện Agent B | **20** | `X3-B-01` .. `X3-B-20` |
| **`CONSENSUS_ACCEPTED`** (A + B) | **18** | `X3-C01` .. `X3-C18` |
| **`ARBITER_CONFIRMED`** (Single-Agent) | **3** | `X3-C19` (chỉ A), `X3-C20` (chỉ B), `X3-C21` (chỉ B) |
| **`ARBITER_REJECTED`** (False Positive) | **1** | `X3-R01` (từ A `X3-A-18` #3) |
| **Tổng mục xác nhận duy nhất** | **21** | `X3-C01` .. `X3-C21` |
| **Phân loại `Bug_Class`** | **17 `CODE_BUG` / 4 `RESEARCH_DESIGN`** | `RESEARCH_DESIGN`: `X3-C10`, `X3-C11`, `X3-C14`, `X3-C18` |
| **Phân bố Mức độ** | **1 CRITICAL / 10 HIGH / 9 MEDIUM / 1 LOW** | `CRITICAL`: `C04`; `HIGH`: `C01`, `C02`, `C03`, `C05`, `C06`, `C07`, `C08`, `C12`, `C13`, `C20`; `MEDIUM`: `C09`, `C10`, `C11`, `C14`, `C15`, `C16`, `C17`, `C19`, `C21`; `LOW`: `C18` |
| **Phân bố Reachability** | **15 `ACTIVE_NEIGHBOR82` / 4 `SHARED_CORE` / 2 `LEGACY`** | `SHARED_CORE`: `C06`, `C07`, `C12`, `C21`; `LEGACY`: `C17`, `C18`; còn lại 15 mục thuộc `ACTIVE_NEIGHBOR82` |

### Phán Quyết Dứt Khoát Về Phản Biện `W3-C03` & `W4-C01` (Đối Chiếu Trực Tiếp `third_party/UavNetSim/`)

1. **`W3-C03` (Direct PHY ACK sidecar chạy song song với `ST_TX` — `X3-C10`):** **XÁC NHẬN LÀ `RESEARCH_DESIGN` (Ủng hộ cơ sở `UavNetSim-v1`).**
   - Kiểm tra trực tiếp `third_party/UavNetSim/entities/drone.py:432-458` và `third_party/UavNetSim/routing/dsdv/dsdv.py:201-207, 227-233`: `packet_reception()` gọi thẳng `self.my_drone.mac_protocol.phy.unicast(ack_packet, src_drone_id)` sau `SIFS_DURATION` **mà không khóa `channel_states[tx]`**, và `third_party/UavNetSim/phy/channel.py:164-166, 182-187` gán `gain = 1.0` cho tự nhiễu trên cùng transmitter. Giữ sidecar ACK là bắt buộc để bảo toàn parity với `UavNetSim-v1` trong chế độ DSDV (riêng với giao thức tùy chỉnh Neighbor82, việc kế thừa quirk full-duplex này là giả định mô hình hóa cần ghi rõ trong Limitations).
2. **`W4-C01` (Trừ `total_us` cộng dồn khỏi `dt_s` trong `radio_energy_v383.py:40` — `X3-C03`):** **BÁC BỎ PHẢN BIỆN CỦA TÁC GIẢ V386 → `CODE_BUG`.**
   - `third_party/UavNetSim/phy/phy.py:10-15` và `third_party/UavNetSim/energy/energy_model.py:1-97` **hoàn toàn không có `radio_listen_energy` hay RX/idle energy**. Toàn bộ mô hình `radio_listen_energy` là mở rộng nội bộ của dự án. Dù giữ nguyên sidecar ACK của `UavNetSim`, thời gian không phát thực tế (`listen_s`) trên đồng hồ tường vẫn phải là `dt_s - tx_union_s` (đồng bộ với `rx_decoded_airtime_us` vốn đã union trong `source_overlap_v383.py:67, 86-102`), không thể trừ `total_us = main_us + ack_us`.

---

## DANH SÁCH LỖI XÁC NHẬN (`X3-C01` – `X3-C21`)

### [X3-C01] Guard toàn cục `state != ST_DIFS/ST_BACKOFF/ST_SIFS` trong `_qpush_v67` chặn oan eviction khi nghẽn, vẫn để lọt `frozen == 1` và vô tác dụng trên GCS
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** PARTIAL_FIX_V386
- **Mã V385 tương ứng:** W3-C01 / W3-C17
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:78-120`
- **Bằng chứng mã nguồn V386:**
  ```python
  if (cnt >= dims.q_cap and ptype == PKT_E2E_ACK
          and dims.neighbor82_v377 != 0
          and int(s.state[e,r]) != ST_DIFS
          and int(s.state[e,r]) != ST_BACKOFF
          and int(s.state[e,r]) != ST_SIFS):
  ```
  V386 đã khắc phục đúng việc xóa `pending_valid` (dòng 103–114), nhưng lại thêm guard cấp toàn radio ở dòng 80–82 thay vì chỉ bảo vệ gói đầu hàng đang tranh chấp. Ngoài ra dòng 93 chỉ tìm `PKT_DATA`, nên trên GCS (`r == gcs_id`) luôn trả `victim_pos = -1`.
- **Nguyên nhân gốc (Root Cause):** Khi hàng đợi đầy, radio hầu như luôn ở `ST_DIFS`/`ST_BACKOFF`/`ST_SIFS` để phát gói ở vị trí `0`; guard toàn cục cấm luôn việc đẩy gói DATA chưa chạm tới ở cuối hàng đợi (`victim_pos > 0`). Ngược lại, khi radio bị đóng băng (`ST_IDLE` với `frozen == 1, backoff_rem > 0, active_slot == -1`), guard lại cho phép đẩy chính gói DATA đầu hàng mà không reset trạng thái CSMA.
- **Tác động:** Vô hiệu hóa cơ chế ưu tiên `PKT_E2E_ACK` dưới tải nghẽn thực tế (E2E ACK vẫn bị drop cả trên UAV lẫn GCS) và có thể chuyển giao trái phép `backoff_rem` cũ sang `PKT_E2E_ACK` khi `frozen == 1`.

### [X3-C02] Vá đối xứng kênh vật lý `W3-C07` chỉ sửa `obstacle_model_id == 3`, bỏ sót mode active `uavnetsim_a2a` (`id=4`) và các mode `0/1/2`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** PARTIAL_FIX_V386
- **Mã V385 tương ứng:** W3-C07
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:196-239`, `research/zhang_xue/src/zhang_xue/gpu/kernels/rect_geometry_v234.py:44-75`
- **Bằng chứng mã nguồn V386:**
  ```python
  ax,ay,az=float(xi),float(yi),float(zi)
  bx1,by1,bz1=float(xj),float(yj),float(zj)
  if obstacle_model_id == 3 and i > j:
      ax,ay,az=float(xj),float(yj),float(zj)
      bx1,by1,bz1=float(xi),float(yi),float(zi)
  ...
  if bh < 0.0:
      if _segment_hits_rect3d_height_v251(xi,yi,zi,xj,yj,zj,bx,by,br,-bh,_rectangle_height_v251(buildings,e*b_stride+b))!=0:
  ```
  Dòng 198 chỉ chuẩn hóa đầu mút cho `obstacle_model_id == 3`, còn dòng 214 và 219 vẫn chạy theo hướng `(xi,yi,zi) -> (xj,yj,zj)` trên `float32` cho cả `obstacle_model_id == 4` (`uavnetsim_a2a`).
- **Nguyên nhân gốc (Root Cause):** Phép chia slab `float32` trong `_segment_hits_rect3d_height_v251` không đối xứng khi đảo chiều đầu mút; bản vá V386 bỏ sót mode `0, 1, 2, 4`.
- **Tác động:** Kiểm chứng trực tiếp với tòa nhà `(500, 500, 20, 20, 75)` tại `p_i=(468.735382, 516.205750, 72.086792)`, `p_j=(491.463837, 479.375305, 77.964729)` cho kết quả **`hit(i->j) = 0` (LoS)** nhưng **`hit(j->i) = 1` (NLoS)**, gây sai lệch tương hỗ ~`36.4 dB` và rớt ACK một chiều giả tạo.

### [X3-C03] `radio_energy_v383.py:40` trừ `total_us` cộng dồn khỏi `dt_s` mâu thuẫn với `rx_decoded_airtime_us` hợp nhất và thiếu dự trữ trong `steady_full_step_reserve_j`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W3-C05
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:39-45`, `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:67, 86-102`, `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:45-53`
- **Bằng chứng mã nguồn V386:**
  ```python
  listen_s=wp.max(0.0,dt_s-float(total_us)*1.e-6)
  decoded_s=wp.min(listen_s,wp.max(0.0,float(net.rx_decoded_airtime_us[e,u])*1.e-6))
  listen_j=idle_w*listen_s+(rx_w-idle_w)*decoded_s
  ```
  Trong khi `source_overlap_v383.py:67, 86-102` đo `rx_decoded_airtime_us` theo hợp nhất (`not rx_txing`), `radio_energy_v383.py:40` lại trừ `total_us = main_us + ack_us` cộng dồn.
- **Nguyên nhân gốc (Root Cause):** Trừ trùng khoảng thời gian chồng lấn giữa `ST_TX` và direct PHY ACK khỏi ngân sách thời gian tường `dt_s`, và `steady_full_step_reserve_j` không dự trữ phần `radio_listen_energy` lẫn PA sidecar ACK cộng dồn.
- **Tác động:** Khi `main_us = 0.6 s` trùng `ack_us = 0.5 s` trong `dt_s = 1.0 s`, thời gian nghe thực tế là `0.4 s`, nhưng `listen_s` bị cắt về `0.0 s`, làm mất trắng 100% năng lượng RX/idle và sai lệch `funded_idle_baseline_v386`.

### [X3-C04] `_pack_mule_tier_topk_v384` bỏ quên bộ lọc `ack_origin_gen` & `_inflight_covers_v305` trong vòng `pass_id`, lãng phí 75.8% payload khi `own == 0` và xoay vòng theo giây
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** CRITICAL
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W3-C16
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:283-356, 482-489`
- **Bằng chứng mã nguồn V386:**
  ```python
  # inject_v67.py:344-350 (vòng đóng gói pass_id sau binary search)
  g=int(s.ledger_gen[e,u,org,cid])
  if pass_id==0 and g<=lo:
      continue
  if pass_id==1 and g!=lo:
      continue
  cnt=_pack_pending_entry_v276(s,dims,e,u,dst,p_idx,org,cid,cnt)
  ```
  1. Dòng 344–349 thiếu hoàn toàn hai điều kiện lọc `g > int(s.ack_origin_gen[...])` và `_inflight_covers_v305(...) == 0` vốn có ở dòng 328–329.
  2. Dòng 487–489 chặn cứng `peer_quota = max(1, dims.k_entries // 4) = 15` mà không hoàn trả slot `own` dư lại cho `peer` khi `own == 0`.
  3. Dòng 294, 337, 343 xoay vòng theo `int(s.now[e]) // 1000000` (theo giây thay vì packet seq).
- **Nguyên nhân gốc (Root Cause):** Sót điều kiện lọc ở vòng xuất Top-K, phân bổ `peer_quota` không work-conserving và dùng đồng hồ giây thô làm tie-breaker.
- **Tác động:** Khi nhánh overflow kích hoạt, mọi ô đã được ACK hoặc đang in-flight có `g >= lo` đều bị đóng gói lại đẩy văng ô mới; khi `own == 0, peer > 62`, gói DATA chỉ chứa `15/62` mục (lãng phí `75.8%` băng thông payload).

### [X3-C05] Thiên lệch thứ tự chỉ số radio (`for r in range(dims.n_radio)`) tại cùng mốc `t_min` trong `_step_v67_lane`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W3-C02
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:231-413`
- **Bằng chứng mã nguồn V386:**
  Loop 1 (`231-306`) chạy xen kẽ `source_listen_poll_due`, `_finish_tx_v67(r)`, `_v316_finish_source_direct_ack(r)`, và `_v316_start_source_direct_ack(r)` trong một vòng `for r in range(dims.n_radio):`. Loop 2 (`308-413`) chạy `_start_v67(r)` và `_arm_idle_v67(r)` trong cùng vòng lặp theo chỉ số `r`.
- **Nguyên nhân gốc (Root Cause):** Chưa tách hàng rào theo pha (tất cả finish -> tất cả CCA/listen -> tất cả start -> tất cả idle re-arm) tại cùng thời điểm `t_min`.
- **Tác động:** Tạo thiên lệch ưu tiên có hệ thống giữa UAV chỉ số nhỏ (`0, 1`) và lớn (`4, 5, 6`) khi xảy ra sự kiện đồng thời ở cùng microsecond.

### [X3-C06] `WarpParallelMissionV80.__init__` ghi đè vô điều kiện `dims.ack_tx_power_w = 0.1`, vô hiệu hóa thừa kế `ack_tx_w_v383` khi `tx_power_w != 0.1`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V386:** PARTIAL_FIX_V386
- **Mã V385 tương ứng:** W3-C18
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:133`, `research/zhang_xue/src/zhang_xue/gpu/kernels/ack_rf_v383.py:6`
- **Bằng chứng mã nguồn V386:**
  ```python
  # mission_v80.py:133
  self.network.dims.ack_tx_power_w = float(params.ack_power_w_v373)
  ```
  Mặc dù V386 đã sửa phân loại `hello_us`/`data_us` độc lập ở `event_finish_v383.py:81-93`, dòng `133` vẫn gán mặc định `0.1` vào `ack_tx_power_w` khiến nhánh `else base_w` của `ack_tx_w_v383` trở thành dead code.
- **Nguyên nhân gốc (Root Cause):** Không kiểm tra xem người dùng có chủ động bật override công suất ACK hay không trước khi ghi đè `0.0`.
- **Tác động:** Mọi cấu hình `WarpParallelMissionV80` chạy `tx_power_w != 0.1` (ví dụ `0.25 W` hoặc `0.5 W`) vẫn âm thầm phát mọi gói ACK ở `0.1 W`, tạo bất đối xứng đường truyền 2 chiều.

### [X3-C07] `_accumulate_rf_v383` và `_source_overlap_energy_v384` thiếu kiểm tra `s.radio_alive[e, other]`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W3-C06
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:26-38, 71-95`
- **Bằng chứng mã nguồn V386:**
  Cả hai vòng lặp `for other in range(n):` trong `source_overlap_v383.py` đều thiếu chốt `if s.radio_alive[e, other] == wp.uint8(0): continue` (khác với `mac_v67.py:51, 143`), trong khi `events_v67.py:195, 230` bỏ qua không đóng trạng thái `ST_TX`/`direct_ack_end` của radio chết.
- **Nguyên nhân gốc (Root Cause):** Bỏ sót bộ lọc `radio_alive` khi tách logic tích lũy RF sang `source_overlap_v383.py`.
- **Tác động:** Khi `radio_alive` chuyển về `0` mà `gain` chưa bị xóa về `0` đồng thời, radio chết trở thành nguồn nhiễu và nguồn bận CCA vĩnh viễn.

### [X3-C08] `_v316_start_source_direct_ack` đóng băng/hủy ngay `ST_DIFS`/`ST_BACKOFF` của listener, bỏ qua `source_listen_poll_due` (1 µs / 20 µs)
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W3-C04
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:305-317`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:251-258`, `third_party/UavNetSim/mac/csma_ca.py:188-209`
- **Bằng chứng mã nguồn V386:**
  Dòng `305-317` ép thẳng `s.state[e, listener] = ST_IDLE`, `deadline = NEVER_US`, `frozen = 1` ngay tại `s.now[e]` mà không hẹn `source_listen_poll_due` `1 µs` hay `20 µs` như `_start_v67` (`mac_v67.py:251-258`).
- **Nguyên nhân gốc (Root Cause):** Xử lý ngắt kênh bận tức thời cho direct PHY ACK thay vì dùng lịch poll đồng bộ với `CsmaCa.listen()`/`wait_idle_channel()`.
- **Tác động:** Hủy nhầm radio có `ST_BACKOFF` hết hạn tại đúng mốc `t_min` và re-arm sớm hơn `UavNetSim` `1–20 µs`.

### [X3-C09] Bộ định thời `DSDV_WAITING_POLL_US = 600_000` vẫn kích hoạt no-op cho cả 7 radio trong Neighbor82
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W3-C10
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:137-139`, `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:214-215, 258-260`
- **Bằng chứng mã nguồn V386:**
  `reset_v67.py:139` vẫn đặt `s.dsdv_purge_due[e, r + dims.n_radio] = DSDV_WAITING_POLL_US if dims.route_mode == 2 else NEVER_US` dù waiting-list đã tắt trong Neighbor82 (`event_queue_v383.py:119, 126`).
- **Nguyên nhân gốc (Root Cause):** Thiếu điều kiện `and dims.neighbor82_v377 == 0` ở dòng 139 của `reset_v67.py`.
- **Tác động:** Tạo ~`14.000` sự kiện rỗng/episode/world, tiêu tốn ngân sách `max_events` và gọi lặp lại `_source_overlap_energy_v384`.

### [X3-C10] Direct PHY ACK sidecar chạy song song với `ST_TX` (giả định phi half-duplex kế thừa từ `UavNetSim-v1`)
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** RESEARCH_DESIGN
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W3-C03
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:257-264`, `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:261-285`, `third_party/UavNetSim/routing/dsdv/dsdv.py:201-207`, `third_party/UavNetSim/entities/drone.py:432-458`, `third_party/UavNetSim/phy/channel.py:164-166, 182-187`
- **Bằng chứng mã nguồn V386:**
  `event_finish_v383.py:257-264` gọi `_v324_enqueue_source_phy_ack` bất kể `state[e, rx] == ST_TX`, khớp chính xác hành vi coroutine `Drone.receive()` / `Dsdv.packet_reception()` trong `UavNetSim-v1` (không khóa `channel_states[tx]`).
- **Nguyên nhân gốc (Root Cause):** Lựa chọn thiết kế giữ tương đương 1-1 với `UavNetSim-v1` trên nhánh `route_mode == 2`, dù với giao thức tùy chỉnh Neighbor82 điều này đánh đổi tính bán song công phần cứng 802.11b.
- **Tác động:** Radio có thể tự phát đồng thời DATA và PHY ACK rồi tự gây nhiễu cho chính mình; cần tách bạch khỏi `X3-C03` (`W4-C01`) và nêu rõ trong mục Limitations của bài báo.

### [X3-C11] `GPUWorldV80Params.validate()` khóa cứng Neighbor82, Power Control và Radio Listen Energy ở CPU-only và cấm `source_dynamic_phy_v330`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** RESEARCH_DESIGN
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W3-C09
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:48-102`
- **Bằng chứng mã nguồn V386:**
  Các khối kiểm tra ở dòng `48-53, 63-64, 69-73, 78-81, 84-86, 94-95, 98-102` ném `ValueError` nếu `self.device != 'cpu'` hoặc bật `source_dynamic_phy_v330`.
- **Nguyên nhân gốc (Root Cause):** Rào chắn kiểm soát phạm vi kiểm định CPU parity của tác giả trước khi mở khóa chạy CUDA.
- **Tác động:** Chặn huấn luyện GPU CUDA quy mô lớn và đóng băng độ lợi kênh `gain` suốt 1.0 s mỗi tick.

### [X3-C12] `_deliver_data_v67` so sánh đơn điệu `int(np_v) > old_pos` trên giá trị EWMA Q8 khi `aoi_ewma != 0`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W3-C08
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:156-203`
- **Bằng chứng mã nguồn V386:**
  Dòng `181-198` dùng `if new_info != 0 and (int(np_v) > old_pos or int(nn_v) > old_neg):` và cộng trực tiếp `int(np_v) - prev_pmax` vào `gcs_max_gain_v364`/`peer_max_gain_v364` ngay cả khi `dims.aoi_ewma != 0` (giá trị mã hóa Q8 suy giảm theo thời gian).
- **Nguyên nhân gốc (Root Cause):** Tái sử dụng công thức đếm thô không suy giảm lên biểu diễn fixed-point UQ8.8 EWMA.
- **Tác động:** Bỏ sót tín hiệu bằng chứng mới bị suy giảm (`np_v <= old_pos`) và thổi phồng `max_gain` lên 256× khi bật `aoi_ewma=1, static_raw_count=False`.

### [X3-C13] `stats_retry` đếm thừa lần hết hạn retry cuối cùng khi gói bị drop
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W3-C13
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:352-356, 383-387`, `third_party/UavNetSim/mac/csma_ca.py:171-181`
- **Bằng chứng mã nguồn V386:**
  ```python
  ret = int(s.retries[e, r]) + 1
  s.retries[e, r] = wp.uint8(ret)
  wp.atomic_add(s.stats_retry, e, 1)
  if ret >= dims.max_retx:
      wp.atomic_add(s.stats_drop, e, 1)
  ```
  Cả hai nhánh timeout ACK đều cộng `stats_retry` trước `if ret >= dims.max_retx:`.
- **Nguyên nhân gốc (Root Cause):** Tăng bộ đếm truyền lại vô điều kiện ở lần timeout cuối dẫn đến drop gói.
- **Tác động:** Thổi phồng `+1` lần retry cho mọi gói bị rớt do cạn retry (ví dụ `+25%` khi `max_retx = 4`).

### [X3-C14] Mặc định `cw_inclusive_upper = 1` trong `runtime_v67.py:77` rút backoff `[0, CW]` thay vì `[0, CW - 1]` của `UavNetSim`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** RESEARCH_DESIGN
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W3-C12
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py:77`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:47-50`, `third_party/UavNetSim/mac/csma_ca.py:68-70`
- **Bằng chứng mã nguồn V386:**
  `runtime_v67.py:77` giữ `cw_inclusive_upper: int = 1` (theo chuẩn IEEE 802.11 `[0, CW]` và kẹp trần `1023`), khác với `UavNetSim` `randint(0, cw - 1)` (dù `mission_v79_parameters.py` đặt `0` cho cấu hình `uavnetsim_a2a`).
- **Nguyên nhân gốc (Root Cause):** Giữ mặc định IEEE 802.11 ở lớp cơ sở `WarpCompressedRadioNetworkV67`.
- **Tác động:** Các bài test hoặc caller gọi trực tiếp `WarpCompressedRadioNetworkV67` có kỳ vọng backoff lớn hơn `+0.5 slot (+10 µs)` ở `retries=0`.

### [X3-C15] Lệch pha `328 µs` giữa `hello_rx_at_us` (mốc bắt đầu phát) và `route_expiry` (mốc kết thúc nhận + `ROUTE_TTL_US`)
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W3-C11
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `scripts/gpu/one_hop_world_v365.py:50-59`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:179`, `research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py:288, 293`
- **Bằng chứng mã nguồn V386:**
  `hello_rx_at_us` lấy từ `hello_active_at_us` lúc bắt đầu phát HELLO (`mac_v67.py:179`), còn `route_expiry` cộng `ROUTE_TTL_US` lúc giải mã xong (`routing_v312.py:288`), tạo độ lệch `NEIGHBOR82_TX_US = 328 µs` trong `_one_hop_allowed_v365`.
- **Nguyên nhân gốc (Root Cause):** Không thống nhất mốc chuẩn thời gian (`t_start` vs `t_end`) giữa mặt nạ hành động và bảng tuyến MAC.
- **Tác động:** Mặt nạ hành động loại láng giềng sớm `328 µs` so với bảng định tuyến MAC ở biên hết hạn `ROUTE_TTL_US`.

### [X3-C16] Hardcode cứng `6` UAV / `7` radio / `0.1 W` ở các module cũ và tái xuất hiện ngay trong file mới `one_hop_energy_ledger_v386.py`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** NEW_IN_V386
- **Mã V385 tương ứng:** W3-C14
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `scripts/gpu/one_hop_energy_ledger_v386.py:15-27, 62-63`, `scripts/gpu/one_hop_world_v365.py:71, 73`, `research/zhang_xue/src/zhang_xue/gpu/kernels/dest_v341.py:36, 57`, `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:140, 240, 273, 280, 282, 304`, `research/zhang_xue/src/zhang_xue/gpu/kernels/ack_power_v373.py:34`
- **Bằng chứng mã nguồn V386:**
  File mới V386 `one_hop_energy_ledger_v386.py:15-27, 62-63` cắt cứng `[:, :6]` trên toàn bộ tensor năng lượng/airtime; các module khác tiếp tục hardcode `6`/`7` và nền `0.1 W` (`ack_power_v373.py:34`).
- **Nguyên nhân gốc (Root Cause):** Không tham số hóa theo `dims.n_uav`, `dims.n_radio`, `dims.gcs_id` và `net.tx_power_current[e]`.
- **Tác động:** Mọi thí nghiệm mở rộng đàn `num_uavs != 6` sẽ cắt xén sai UAV hoặc hỏng kích thước mảng.

### [X3-C17] Lỗi nhánh Legacy: `ST_TX_ACK` gọi lại `_frame_airtime_v67` sau `ST_IDLE`, gán lặp `q_expiry`/`next_pid` và `_sum_interf_v67` sai kênh
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** LEGACY
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W3-C22 / W3-C23
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:77, 94, 108, 237-241`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:57, 64`
- **Bằng chứng mã nguồn V386:**
  1. `event_finish_v383.py:94` gán `s.state[e, tx] = ST_IDLE`, sau đó dòng `108` trong nhánh `if st == ST_TX_ACK:` gọi lại `_frame_airtime_v67` (lúc này đọc `ST_IDLE` và trả sai thời lượng thay vì `finished_us` ở dòng 77).
  2. `event_finish_v383.py:237, 240` lặp trùng 2 lần phép gán `s.q_expiry[e,rx,ns + 2*dims.q_cap]`, và dòng `241` tăng `next_pid` dù dòng `230` tái sử dụng `s.q_pid[e,tx,slot]`.
  3. `mac_v67.py:57, 64`: `_sum_interf_v67` đọc kênh chính thay vì kênh ACK khi `rx_lock_direct_ack == 1`.
- **Nguyên nhân gốc (Root Cause):** Lỗi copy-paste và quên tái sử dụng biến khi tách module `*_v383.py`.
- **Tác động:** Sai SINR khi dùng nhánh legacy `ST_TX_ACK` ở mode 2 hoặc đa kênh với `rx_lock_direct_ack == 1`.

### [X3-C18] Vòng lặp purge DSDV vô hạn mỗi 2 giây (`routing_v312.py:120-149`) — Kế thừa quirk `UavNetSim-v1`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** LOW
- **Phân loại (Bug_Class):** RESEARCH_DESIGN
- **Khả năng chạm tới (Reachability):** LEGACY
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W3-C15
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py:120-149`, `third_party/UavNetSim/routing/dsdv/dsdv_routing_table.py:62-75`
- **Bằng chứng mã nguồn V386:**
  `_v315_purge_dsdv` đặt `route_dist = 127` nhưng gia hạn `route_expiry = t + ROUTE_TTL_US` và không lọc `route_dist == 127` ở chu kỳ sau, khớp chính xác hành vi `self.table[key2][3] = self.env.now` trong `third_party/UavNetSim/routing/dsdv/dsdv_routing_table.py:62-75`. (Không chạy trong Neighbor82.)
- **Nguyên nhân gốc (Root Cause):** Tái hiện trung thực quirk thượng nguồn của `UavNetSim-v1` cho chế độ DSDV parity.
- **Tác động:** Gây bão triggered HELLO mỗi 2 giây trong DSDV legacy khi có nút tách đàn.

### [X3-C19] Bản vá `V3-C18` V386 giữ nguyên `pdr_seq_v308 > 0` cho gói DATA bị evict, làm sai lệch `v313_censored_unreceived_at_reset`
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** PARTIAL_FIX_V386
- **Mã V385 tương ứng:** W3-C01
- **Nguồn phát hiện:** Agent A
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:98-120`, `research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:54-59`
- **Bằng chứng mã nguồn V386:**
  Trong `mac_storage_v383.py:98-120`, tác giả V386 xóa `pending_*` nhưng giữ nguyên `pdr_seq_v308[e, r, k] > 0` và `pdr_expiry_v308 > now` cho gói bị evict. Khi episode reset trong vòng 10 giây kể từ lúc evict, `reset_v67.py:58-59` kiểm tra `if seq > 0 and s.pdr_expiry_v308[e, u, k] > s.now[e]:` và cộng gói đã bị xóa cục bộ vào `v313_censored_unreceived_at_reset`.
- **Nguyên nhân gốc (Root Cause):** Không phân biệt trạng thái "đã drop cục bộ khỏi hàng đợi" với "đang bay in-flight bị cắt ngang bởi reset" trong vòng `pdr_seq_v308`.
- **Tác động:** Thổi phồng chỉ số kiểm duyệt `v313_censored_unreceived_at_reset` mỗi khi có eviction gần cuối episode.

### [X3-C20] Đánh giá SINR theo `decode-time gain` kết hợp bước nhảy kênh 1 s và `rx_lock == -1` cho phép giải mã xuyên Blackout/NLoS
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W3-C19
- **Nguồn phát hiện:** Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:9-39, 139-154`, `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:163-190`
- **Bằng chứng mã nguồn V386:**
  `_source_frame_sinr_v319` (`source_overlap_v383.py:139-154`) nhân toàn bộ phơi nhiễm `rx_rf_exposure_v383` và `desired_w` với `s.gain` tại thời điểm giải mã, đồng thời `rx_lock == -1` ở mode 2 bỏ qua khối kiểm tra hỏng khung xuyên tick (`events_v67.py:163-190`).
- **Nguyên nhân gốc (Root Cause):** Áp dụng đánh giá gain tại cuối khung lên kênh bước nhảy 1.0 s mà không tích phân `P_tx(t) * G(t) * dt` qua ranh giới tick.
- **Tác động:** Khung nằm trong blackout (`gain = 0`) suốt 98.75% thời lượng nhưng thoát blackout ngay trước khi kết thúc ở ranh giới tick 1.0 s vẫn được giải mã thành công phi vật lý.

### [X3-C21] `busy_rf_w = max(p_ch1, p_ch6, p_ch11)` tính năng lượng thu/CCA xuyên kênh trực giao khi bật `source_multichannel`
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W3-C21
- **Nguồn phát hiện:** Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:96-102`
- **Bằng chứng mã nguồn V386:**
  `busy_rf_w = (p_ch1 + p_ch6 + p_ch11 if dims.source_multichannel == 0 else wp.max(p_ch1, wp.max(p_ch6, p_ch11)))` lấy công suất lớn nhất trên cả 3 kênh trực giao CH1/CH6/CH11.
- **Nguyên nhân gốc (Root Cause):** Không lọc theo kênh mà radio `rx` đang lắng nghe khi bật đa kênh.
- **Tác động:** Radio nghe trên kênh rỗi vẫn bị tính `rx_decoded_airtime_us` và trừ năng lượng RX khi có node khác phát trên kênh trực giao.

---

## DANH SÁCH BÁC BỎ (ARBITER_REJECTED / FALSE POSITIVES)

### [X3-R01] Bác bỏ cáo buộc `step_v316_masked_chunk` thiếu bước zero-out các bộ tích lũy airtime/energy
- **Trạng thái thẩm định:** ARBITER_REJECTED
- **Nguồn phát hiện:** Agent A (`X3-A-18` #3)
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v316_chunk.py:14-24`, `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:433-446`
- **Bằng chứng bác bỏ từ mã nguồn V386:**
  1. `step_v316_masked_chunk` và `step_v67` đều chỉ gọi trực tiếp `_step_v67_lane(...)` và tuân theo cùng một hợp đồng xóa bộ đệm từ phía host caller trước mỗi bước.
  2. Tệp `events_v316_chunk.py` có **0 production callers** trong toàn bộ mã nguồn V386 (chỉ được gọi trong `tests/test_v316_chunk_equivalence.py`).
