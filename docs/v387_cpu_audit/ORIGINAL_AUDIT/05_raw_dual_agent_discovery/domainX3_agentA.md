# Báo Cáo Kiểm Toán Độc Lập V386 — Domain X3 (Phase 1 Discovery Agent A)

**Phạm vi:** Networking Stack (IEEE 802.11 CSMA/CA MAC, PHY/SINR, Power Control, Priority E2E_ACK Eviction, Event Scheduler, Data-Mule Top-K Packing, DSDV/Neighbor82 & Đối chiếu `third_party/UavNetSim`).
**Mã nguồn kiểm toán (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v386/V386_FULL_SOURCE_99_ISSUE_CPU_EVIDENCE_20261210/SOURCE`
**Ngày lập báo cáo:** 2026-12-10

---

## 1. Tóm Tắt Điều Hành (Executive Summary)

Kiểm toán độc lập toàn bộ phân hệ mạng trên phiên bản **V386** (tập trung vào 5 tệp mạng vừa sửa: `event_finish_v383.py`, `events_v67.py`, `mac_storage_v383.py`, `phy_v67.py`, `radio_energy_v383.py`, cùng toàn bộ các kernel mạng còn lại và đối chiếu trực tiếp mã nguồn `third_party/UavNetSim/`) ghi nhận **18 vấn đề còn mở hoặc sửa chưa triệt để trên V386** (`X3-A-01` đến `X3-A-18`):

| Phân loại | Số lượng | Chi tiết mã lỗi |
|---|---|---|
| **Severity P1 (High)** | **13** | `X3-A-01`, `X3-A-03`, `X3-A-04`, `X3-A-05`, `X3-A-06`, `X3-A-07`, `X3-A-08`, `X3-A-09`, `X3-A-10`, `X3-A-11`, `X3-A-12`, `X3-A-13`, `X3-A-18` |
| **Severity P2 (Medium)** | **5** | `X3-A-02`, `X3-A-14`, `X3-A-15`, `X3-A-16`, `X3-A-17` |
| **Bug_Class `CODE_BUG`** | **15** | `X3-A-01`–`X3-A-10`, `X3-A-13`, `X3-A-14`, `X3-A-16`, `X3-A-17`, `X3-A-18` |
| **Bug_Class `RESEARCH_DESIGN`** | **3** | `X3-A-11`, `X3-A-12`, `X3-A-15` |
| **Reachability `ACTIVE_NEIGHBOR82`** | **14** | `X3-A-01`–`X3-A-05`, `X3-A-08`–`X3-A-12`, `X3-A-14`–`X3-A-17` |
| **Reachability `SHARED_CORE`** | **3** | `X3-A-06`, `X3-A-07`, `X3-A-13` |
| **Reachability `LEGACY`** | **1** | `X3-A-18` |

---

## 2. Thẩm Định Độc Lập Phản Biện Của Tác Giả V386 Về `UavNetSim` (`W3-C03` & `W4-C01`)

Trong `docs/v386_cpu_audit/99_ISSUE_ROOT_CAUSES_ACTIONS_AND_OPEN_GAPS_V386.md:437, 647`, tác giả V386 bác bỏ cả `V385-W3-C03` lẫn `V385-W4-C01` với cùng một lập luận:
> *"Do not replace Zhang team belief with GCS belief, or the pinned UavNetSim sidecar ACK with half-duplex, solely because audit proposes it. Keep science ablation separate from real bugs."*

Kiểm tra trực tiếp mã nguồn gốc trong `SOURCE/third_party/UavNetSim/` cho thấy **bằng chứng thực tế** như sau:

1. **Quá trình nhận và trả lời PHY ACK trong `third_party/UavNetSim/`:**
   - `entities/drone.py:432-458`: `Drone.receive()` chạy như một coroutine SimPy độc lập, lấy `reception = yield self.inbox.get()` và gọi `yield self.env.process(self.routing_protocol.packet_reception(packet, reception.transmitter_id))`.
   - `routing/dsdv/dsdv.py:201-207` (và nhánh relay `227-233`):
     ```python
     yield self.simulator.env.timeout(config.SIFS_DURATION)  # switch from receiving to transmitting
     # unicast the ack packet immediately without contention for the channel
     if not self.my_drone.sleep:
         ack_packet.increase_ttl()
         self.my_drone.mac_protocol.phy.unicast(ack_packet, src_drone_id)
         yield self.simulator.env.timeout(ack_packet.packet_length / config.BIT_RATE * 1e6)
     ```
     Hàm `packet_reception()` **KHÔNG hề yêu cầu** khóa `self.channel_states[self.my_drone.identifier]` (vốn chỉ được yêu cầu trong `CsmaCa.mac_send()` tại `mac/csma_ca.py:104-105`: `with self.channel_states[self.my_drone.identifier].request() as req: yield req`).
   - `phy/phy.py:17-23`: `Phy.unicast()` chỉ trừ năng lượng (`_consume_transmit_energy`) và gọi thẳng `channel.transmit(...)` mà không có bất kỳ kiểm tra bán song công nào.
   - `phy/channel.py:75-102, 143-198`: `Channel.transmit()` luôn nối thêm một bản ghi `Transmission` mới vào `self.transmissions`. Khi đánh giá SINR (`_evaluate`), dòng 147 chỉ bỏ qua `candidate.identifier == target.identifier` và dòng 183-187 áp gain `1.0` nếu `candidate.transmitter_id == receiver_id`, còn lại dùng `estimates[(candidate.transmitter_id, receiver_id)].nominal`.

2. **Kết luận thẩm định tách bạch 3 trường hợp:**
   - **Với `W3-C03` ở chế độ DSDV parity (`neighbor82_v377 == 0`): PHẢN BIỆN CỦA TÁC GIẢ ĐÚNG SỰ THẬT.** Mã nguồn `third_party/UavNetSim` **thực sự** cho phép PHY ACK phát song song với DATA/HELLO của cùng một drone (do quirk SimPy bỏ qua `channel_states[tx]`) và gây tự nhiễu tại máy thu. Giữ sidecar ACK cho DSDV parity là lựa chọn **`RESEARCH_DESIGN`** hợp lý.
   - **Với `W3-C03` ở chế độ Neighbor82 (`neighbor82_v377 == 1`): CHƯA THUYẾT PHỤC (`RESEARCH_DESIGN`).** Neighbor82 không bám parity DSDV UavNetSim (20B HELLO, bỏ bảng định tuyến DSDV, tự định nghĩa `V3-C18` E2E ACK eviction). Việc kế thừa quirk full-duplex phi vật lý này cho radio 802.11b đơn ăng-ten trong giao thức thiết kế mới là điểm yếu mô hình hóa (xem `X3-A-11`).
   - **Với `W4-C01` (`radio_energy_v383.py:40`): PHẢN BIỆN CỦA TÁC GIẢ HOÀN TOÀN SAI LOGIC (`CODE_BUG`).** Ngay cả khi **giữ nguyên 100%** cơ chế sidecar ACK của UavNetSim, chính V386 đã đo thời gian RX bận theo **hợp nhất (union)** trong `source_overlap_v383.py:67, 86-102` (`not rx_txing`), nhưng `radio_energy_v383.py:40` lại trừ **`total_us` cộng dồn** (gấp đôi khoảng chồng lấn TX + direct ACK) khỏi `dt_s` để tính `listen_s`! Sửa `listen_s` dùng `tx_union_us` **không hề thay đổi** cơ chế sidecar ACK hay parity UavNetSim; bác bỏ `W4-C01` bằng lập luận half-duplex là sai bản chất (xem `X3-A-04`).

---

## 3. Bảng Xác Minh 5 Bản Vá Mạng V386

| Bản vá V386 | Tệp:Dòng trên V386 | Đánh giá độc lập |
|---|---|---|
| Phân loại HELLO/DATA/E2E_ACK độc lập power control | `event_finish_v383.py:81-93`, `events_v67.py:151-160, 423-432` | **VERIFIED_FIXED** (đóng lỗi quy nhầm airtime DATA/HELLO sang `ack_us`; nhưng `mission_v80.py:133` vẫn mở -> `X3-A-06`) |
| NumPy Manhattan blackout guard ngoài lưới | `phy_v67.py:53-56` | **VERIFIED_FIXED** (đóng hoàn toàn `V385-W3-C20`) |
| Scale `radio_listen_energy_j` theo `funded_fraction` khi cạn pin | `radio_energy_v383.py:50-54` | **VERIFIED_FIXED** (đóng phần clamp `W4-C02`, nhưng `W4-C01` dòng 40 vẫn mở -> `X3-A-04`) |
| Bản vá `W3-C01`/`W3-C17`: xóa `pending_*` khi evict DATA & chặn `ST_DIFS`/`ST_BACKOFF`/`ST_SIFS` | `mac_storage_v383.py:78-120` | **PARTIAL_FIX_GAP** (đóng deadlock 10s, nhưng phát sinh/còn sót 3 lỗi ở `X3-A-01` & `X3-A-02`) |
| Bản vá `W3-C07`: chuẩn hóa thứ tự đầu mút `obstacle_model_id == 3` | `phy_v67.py:196-211` | **PARTIAL_FIX_GAP** (chỉ sửa mode 3 roof, bỏ sót hoàn toàn 4 mode `0, 1, 2, 4` gồm `uavnetsim_a2a` -> `X3-A-03`) |

---

## 4. Chi Tiết 18 Phát Hiện Kiểm Toán Trên V386 (`X3-A-01` – `X3-A-18`)

### [X3-A-01] Guard toàn cục `state != ST_DIFS/ST_BACKOFF/ST_SIFS` trong `_qpush_v67` vừa chặn oan eviction các gói phía sau vừa để lọt eviction gói đầu đang `ST_IDLE` với `frozen == 1`

- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `PARTIAL_FIX_GAP`
- **Prior_V385_ID:** `V385-W3-C17` (`W3-A-02`)
- **Bug_Class:** `CODE_BUG`
- **File:Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:78-97`
- **Evidence:**
  ```python
  # mac_storage_v383.py:78-82
  if (cnt >= dims.q_cap and ptype == PKT_E2E_ACK
          and dims.neighbor82_v377 != 0
          and int(s.state[e,r]) != ST_DIFS
          and int(s.state[e,r]) != ST_BACKOFF
          and int(s.state[e,r]) != ST_SIFS):
  ```
- **Root Cause:** V386 dùng điều kiện chặn cấp toàn radio (`state[e, r]`) thay vì bảo vệ đúng duy nhất **slot đầu đang tranh chấp** (`protected_slot = _select_routable_slot_v67(...)`).
  1. **Chặn oan (Over-blocking):** Khi `source_multichannel != 0` (hoặc tín hiệu đến dưới ngưỡng CCA nhưng giải mã được), radio `r` đang `ST_DIFS`/`ST_BACKOFF` cho gói ở vị trí `0` trong hàng đợi 8 gói DATA. Guard toàn cục từ chối hoàn toàn việc đẩy gói DATA ở vị trí `7` (nằm sau cùng, chưa hề đụng vào MAC), khiến `PKT_E2E_ACK` bị drop vô lý.
  2. **Lọt khe (Under-blocking):** Khi radio `r` bị đóng băng backoff bởi một gói DATA đang đến trên cùng kênh, trạng thái của `r` bị chuyển về `ST_IDLE` kèm `frozen[e, r] = 1, backoff_rem[e, r] > 0, active_slot[e, r] = -1`. Tại thời điểm gói DATA đó giải mã xong và gọi `_qpush_v67(PKT_E2E_ACK)`, điều kiện `state != ST_DIFS/ST_BACKOFF/ST_SIFS` **đi qua**, và nếu `q_cap == 1` (hoặc chỉ có 1 gói `PKT_DATA` ở đầu hàng đợi), chính gói `PKT_DATA` đang giữ `frozen == 1, backoff_rem > 0` bị đẩy ra ngoài mà không reset `frozen`/`backoff_rem` — chuyển giao trái phép backoff cũ sang `PKT_E2E_ACK`.
- **Impact:** Giảm hiệu quả bảo vệ `PKT_E2E_ACK` trong môi trường đa kênh và vẫn làm sai lệch máy trạng thái CSMA khi gói đầu đang bị đóng băng backoff.

---

### [X3-A-02] Bản vá `V3-C18` V386 vẫn không có fallback eviction trên GCS và để lại `pdr_seq_v308 > 0` làm sai lệch `v313_censored_unreceived_at_reset`

- **Severity:** P2
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `PARTIAL_FIX_GAP`
- **Prior_V385_ID:** `V385-W3-C01` (`W3-A-01`)
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:88-120`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:54-59`
  - `research/zhang_xue/src/zhang_xue/gpu/metrics_v312.py:48` & `metrics_v313.py:82-84`
- **Evidence:**
  1. Dòng 93 chỉ tìm nạn nhân có `int(s.q_type[e, r, ph]) == PKT_DATA`. Trên GCS (`r == gcs_id`), 100% hàng đợi chứa `PKT_E2E_ACK`, nên `victim_pos` luôn bằng `-1` và mọi `PKT_E2E_ACK` mới khi GCS nghẽn đều bị drop (không có fallback đẩy ACK cũ hơn cùng `dst` để ưu tiên ACK mới nhất).
  2. Dòng 101-102 giữ nguyên `pdr_seq_v308 > 0` cho gói DATA bị evict nhằm giữ đúng mẫu số loss của PDR. Tuy nhiên, nếu episode kết thúc trong vòng 10 giây kể từ lúc evict, `reset_v67.py:58-59` kiểm tra `if seq > 0 and s.pdr_expiry_v308[e, u, k] > s.now[e]:` sẽ cộng oan gói đã bị xóa cục bộ vào `v313_censored_unreceived_at_reset` (nhầm giữa gói đang bay in-flight bị cắt ngang với gói đã bị hủy rõ ràng).
- **Root Cause:** Không tách riêng trạng thái "đã mất cục bộ" khỏi "đang in-flight" trong vòng `pdr_seq_v308`, và không có chính sách gộp/thay thế ACK cũ cùng đích trên GCS.

---

### [X3-A-03] Bản vá đối xứng kênh vật lý `W3-C07` chỉ sửa `obstacle_model_id == 3`, bỏ sót 4 mode PHY còn lại (`0, 1, 2, 4` gồm cả `uavnetsim_a2a`)

- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `PARTIAL_FIX_GAP`
- **Prior_V385_ID:** `V385-W3-C07` (`W3-A-15`)
- **Bug_Class:** `CODE_BUG`
- **File:Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:196-239`
- **Evidence:**
  ```python
  # phy_v67.py:196-219
  ax,ay,az=float(xi),float(yi),float(zi)
  bx1,by1,bz1=float(xj),float(yj),float(zj)
  if obstacle_model_id == 3 and i > j:
      ax,ay,az=float(xj),float(yj),float(zj)
      bx1,by1,bz1=float(xi),float(yi),float(zi)
  dx, dy, dz = bx1 - ax, by1 - ay, bz1 - az
  ...
  if bh < 0.0:
      if _segment_hits_rect3d_height_v251(xi,yi,zi,xj,yj,zj,bx,by,br,-bh,_rectangle_height_v251(buildings,e*b_stride+b))!=0:
          n_blocks += 1
  ...
  fx, fy = xi - bx, yi - by
  ```
- **Root Cause:** Tác giả V386 chỉ chuẩn hóa cặp đầu mút `(ax,ay,az)-(bx1,by1,bz1)` khi `obstacle_model_id == 3`. Ở cả 4 mode còn lại (`0`: standard NLOS, `1`: per-building dB, `2`: hard block, `4`: `uavnetsim_a2a` — **mode đang chạy mặc định trong Neighbor82**), dòng 214 vẫn truyền `(xi,yi,zi,xj,yj,zj)` trực tiếp vào `_segment_hits_rect3d_height_v251`, và dòng 219-236 vẫn chạy phép cắt trụ theo chiều `(xi,yi,zi) -> (xj,yj,zj)` trên `float32`.
- **Impact:** Các tia tiếp tuyến (grazing rays) đi sát mép tòa nhà hộp hoặc trụ trong mode `uavnetsim_a2a` (`id=4`) và mode `0/1/2` vẫn có thể cho `gain[e, i, j] != gain[e, j, i]` (một chiều LOS, chiều ngược lại NLOS chênh ~20 dB), trong khi bản tham chiếu NumPy (`phy_v67.py:127-128`) luôn gán đối xứng `gain[e, j, i] = gain[e, i, j]`.

---

### [X3-A-04] `radio_energy_v383.py:40` trừ `total_us` cộng dồn khỏi `dt_s` mâu thuẫn với `rx_decoded_airtime_us` hợp nhất (phản biện UavNetSim của tác giả không hợp lệ)

- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `OPEN_REBUTTED_INVALIDLY`
- **Prior_V385_ID:** `V385-W4-C01` (`W3-A-05`)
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
  Trong khi đó, `source_overlap_v383.py:67, 86-102` tích lũy `rx_decoded_airtime_us` chỉ khi `not rx_txing` (tức hợp nhất `tx_union_s` của main TX và mọi direct ACK sidecar).
- **Root Cause:** Khi main `ST_TX` chồng lấn với direct PHY ACK, `total_us = main_tx_us + direct_ack_us > tx_union_us`. Trừ `total_us` khỏi `dt_s` làm trừ **hai lần** khoảng thời gian chồng lấn, cắt xén sai `listen_s` và ép giảm `decoded_s` qua `wp.min(listen_s, ...)`. Như đã phân tích tại Mục 2, việc dùng `tx_union_us` để tính `listen_s` là sửa lỗi hạch toán nội bộ, **không thay đổi** hành vi sidecar ACK của UavNetSim.
- **Impact:** Hạch toán thiếu năng lượng nghe/rỗi (`radio_listen_energy_j`) khi tải cao có chồng lấn TX và PHY ACK.

---

### [X3-A-05] `_pack_mule_tier_topk_v384` bỏ quên bộ lọc `ack_origin_gen` & `_inflight_covers_v305` trong vòng đóng gói overflow, lãng phí 75.8% gói khi `own == 0`, và xoay tie-break theo giây

- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `OPEN_UNFIXED`
- **Prior_V385_ID:** `V385-W3-C16`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:283-356, 482-489`
- **Evidence:**
  1. **Lỗi nghiêm trọng nhất (bỏ sót bộ lọc khi đóng gói overflow — `inject_v67.py:335-355`):**
     Trong vòng tìm kiếm nhị phân (dòng 327-329), hàm lọc đúng:
     ```python
     if (g>=mid and g>int(s.ack_origin_gen[e,u,dst,org*dims.num_cells+cid])
             and _inflight_covers_v305(s,dims,e,u,dst,org,cid,g)==0):
     ```
     Nhưng ở vòng đóng gói thực tế ngay bên dưới (`inject_v67.py:344-350`), cả hai điều kiện lọc bị **quên hoàn toàn**:
     ```python
     g=int(s.ledger_gen[e,u,org,cid])
     if pass_id==0 and g<=lo:
         continue
     if pass_id==1 and g!=lo:
         continue
     cnt=_pack_pending_entry_v276(s,dims,e,u,dst,p_idx,org,cid,cnt)
     ```
     Mọi ô đã có `g >= lo` — **kể cả các ô đã được `dst` ACK rồi hoặc đang nằm trong gói in-flight** — đều bị đóng gói lại, đẩy văng các ô mới chưa ACK ra khỏi gói!
  2. **Lãng phí 75.8% dung lượng gói khi làm Data-Mule (`inject_v67.py:486-489`):**
     ```python
     cnt=0
     peer_quota=wp.max(1,dims.k_entries//4)
     cnt=_pack_mule_tier_topk_v384(s,dims,e,u,dst,p_idx,cnt,1,peer_quota)
     cnt=_pack_mule_tier_topk_v384(s,dims,e,u,dst,p_idx,cnt,0,dims.k_entries-cnt)
     ```
     Khi UAV không còn ô tự quan sát nào chưa ACK (`own == 0`) nhưng đang mang 100 ô của peer (`peer > 62`), tier 1 bị khóa cứng tối đa `peer_quota = 62 // 4 = 15` ô; sau đó tier 0 đóng thêm 0 ô -> chỉ gửi **15/62 ô** (bỏ trống 47/62 = 75.8% dung lượng gói).
  3. **Xoay tie-break thô theo giây (`inject_v67.py:294, 337, 343`):** Dùng `int(s.now[e]) // 1000000` khiến mọi gói sinh trong cùng 1 giây đều ưu tiên cùng một `org`/`cid` đầu tiên.
- **Root Cause:** Viết thiếu điều kiện lọc trong `pass_id` của Top-K packer và cấp phát `peer_quota` một chiều (chỉ trả slot thừa của peer cho own, không trả slot thừa của own cho peer).
- **Impact:** Tụt mạnh thông lượng dữ liệu mới tới GCS và gây lặp lại dữ liệu đã ACK mỗi khi kích hoạt nhánh `too_many != 0` / `over != 0`.

---

### [X3-A-06] `WarpParallelMissionV80.__init__` vẫn ghi đè vô điều kiện `dims.ack_tx_power_w = 0.1`, vô hiệu hóa thừa kế `ack_tx_w_v383` khi `tx_power_w != 0.1`

- **Severity:** P1
- **Reachability:** `SHARED_CORE`
- **V386_Status:** `PARTIAL_FIX_GAP`
- **Prior_V385_ID:** `V385-W3-A-04`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:133`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/ack_rf_v383.py:6`
- **Evidence:**
  ```python
  # mission_v80.py:133
  self.network.dims.ack_tx_power_w = float(params.ack_power_w_v373)  # mặc định 0.1
  ```
  *(Ghi chú: V386 đã sửa xong phần phân loại `data_tx_airtime_us`/`hello_tx_airtime_us` ở `event_finish_v383.py:81-93` và `events_v67.py:151-160, 423-432`, nên `ack_us` không còn bị gộp nhầm airtime DATA/HELLO. Tuy nhiên dòng `mission_v80.py:133` vẫn chưa sửa.)*
- **Root Cause:** Gán vô điều kiện `0.1` vào `dims.ack_tx_power_w` thay vì giữ `0.0` khi không bật override ACK power.
- **Impact:** Mọi cấu hình `WarpParallelMissionV80` chạy công suất cố định `tx_power_w != 0.1` (ví dụ `0.25W` hoặc `0.5W`) vẫn âm thầm phát mọi gói PHY ACK / MAC ACK / `PKT_E2E_ACK` ở `0.1W` thay vì kế thừa `tx_power_w`.

---

### [X3-A-07] `_accumulate_rf_v383` và `_source_overlap_energy_v384` vẫn thiếu kiểm tra `s.radio_alive[e, other]`

- **Severity:** P1
- **Reachability:** `SHARED_CORE`
- **V386_Status:** `OPEN_UNFIXED`
- **Prior_V385_ID:** `V385-W3-C06` (`W3-A-03`)
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:15-38, 71-95`
  - Đối chiếu: `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:51, 143`
- **Evidence:** Cả hai vòng lặp `for other in range(n):` trong `source_overlap_v383.py` đều không kiểm tra `if s.radio_alive[e, other] == wp.uint8(0): continue`, trái ngược với `mac_v67.py:51, 143`.
- **Root Cause:** Quên kiểm tra trạng thái sống của máy phát khi tách module V383. Nếu radio chết giữa `ST_TX` / `direct_ack_end != NEVER_US` mà `gain` chưa bị xóa về 0 (caller gọi `set_radio_alive` trực tiếp hoặc cache gain 100 ms ở `source_dynamic_phy_v330`), radio chết trở thành nguồn gây nhiễu vĩnh viễn.
- **Impact:** Hỏng SINR và thổi phồng `rx_decoded_airtime_us` trong mọi đường dẫn không xóa `gain` đồng thời với `radio_alive`.

---

### [X3-A-08] Thiên lệch theo thứ tự chỉ số radio (`for r in range(n_radio)`) tại cùng mốc `t_min` trong `_step_v67_lane`

- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `OPEN_UNFIXED`
- **Prior_V385_ID:** `V385-W3-C02` (`W3-A-07`)
- **Bug_Class:** `CODE_BUG`
- **File:Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:296-306, 308-413`
- **Evidence:**
  1. Loop 1 (`296-306`): Chạy `_finish_tx_v67(r)`, `_v316_finish_source_direct_ack(r)`, và `_v316_start_source_direct_ack(r)` trong cùng vòng `for r in range(dims.n_radio)` -> radio `r` nhỏ khởi phát direct ACK sẽ nhìn thấy radio `r'` lớn hơn đang kết thúc TX ở cùng `t_min` như vẫn đang phát.
  2. Loop 2 (`308-413`): Chạy `_start_v67(r)` và `_arm_idle_v67(r)` trong cùng vòng `for r` -> radio `r` nhỏ đang `ST_IDLE` được arm vào `ST_DIFS` trước khi radio `r'` lớn hết backoff và bắt đầu phát.
- **Root Cause:** Chưa tách hàng rào 3 pha (Phase 1: all finishes -> Phase 2: all starts/timers -> Phase 3: all idle re-arms) tại cùng mốc `t_min`.
- **Impact:** Phá vỡ tính đối xứng hoán vị giữa các chỉ số UAV khi có sự kiện đồng thời.

---

### [X3-A-09] `_v316_start_source_direct_ack` đóng băng/hủy ngay `ST_DIFS`/`ST_BACKOFF` của listener, bỏ qua cơ chế `listen()` 1 µs và `wait_idle_channel()` 20 µs của UavNetSim

- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `OPEN_UNFIXED`
- **Prior_V385_ID:** `V385-W3-C04` (`W3-A-06`)
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:305-317`
  - Đối chiếu UavNetSim: `third_party/UavNetSim/mac/csma_ca.py:188-209`
- **Evidence:** Dòng 305-317 ép thẳng các listener đang `ST_DIFS`/`ST_BACKOFF` về `ST_IDLE` ngay tại timestamp khởi phát direct ACK (kể cả khi `deadline == now`), không qua `source_listen_poll_due` 1 µs và không chờ lưới `SLOT_DURATION = 20 µs` của `wait_idle_channel()`.
- **Root Cause:** Đồng bộ tức thời thay vì dùng lịch poll 1 µs / 20 µs như `_start_v67` và `CsmaCa`.
- **Impact:** Hủy nhầm các radio có `ST_BACKOFF` hết hạn đúng mốc `t_min` và re-arm sớm hơn UavNetSim từ 1–20 µs.

---

### [X3-A-10] Bộ đếm DSDV `waiting_list` 600 ms (`dsdv_purge_due[e, r + n_radio]`) vẫn kích hoạt đều đặn trong Neighbor82

- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `OPEN_UNFIXED`
- **Prior_V385_ID:** `V385-W3-C10` (`W3-A-08`)
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:137-139`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:214-215, 258-260`
- **Evidence:** `reset_v67.py:139` vẫn đặt `s.dsdv_purge_due[e, r + dims.n_radio] = DSDV_WAITING_POLL_US if dims.route_mode == 2 else NEVER_US` mà thiếu `and dims.neighbor82_v377 == 0`, dù waiting-list đã tắt hoàn toàn trong Neighbor82 (`event_queue_v383.py:119, 126`).
- **Root Cause:** Quên thêm điều kiện `neighbor82_v377 == 0` khi tắt timer DSDV.
- **Impact:** Lãng phí ~14.000 sự kiện vô ích/episode/world và gọi thừa `_source_overlap_energy_v384`.

---

### [X3-A-11] Direct PHY ACK phát song song với `ST_TX` (full-duplex tự gây nhiễu) trong giao thức tùy chỉnh Neighbor82

- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `OPEN_REBUTTED_PARTIAL`
- **Prior_V385_ID:** `V385-W3-C03` (`W3-A-09`)
- **Bug_Class:** `RESEARCH_DESIGN`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:257-264`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:261-285`
  - Đối chiếu UavNetSim: `third_party/UavNetSim/routing/dsdv/dsdv.py:201-207`, `phy/phy.py:17-23`, `phy/channel.py:75-102`
- **Evidence:** Đã xác nhận chi tiết ở Mục 2: `third_party/UavNetSim` **có** quirk full-duplex này cho DSDV (`neighbor82_v377 == 0`), nên đó là parity có chủ đích ở DSDV. Tuy nhiên với Neighbor82 (`neighbor82_v377 == 1`), việc giữ sidecar full-duplex khiến radio 802.11b đơn ăng-ten tự phát đồng thời DATA và PHY ACK rồi tự gây nhiễu lên chính mình trong `_accumulate_rf_v383`.
- **Root Cause:** Dùng chung nhánh `if dims.route_mode == 2:` cho cả DSDV UavNetSim-parity và giao thức tùy chỉnh Neighbor82.
- **Impact:** Phi vật lý đối với mô hình radio bán song công 802.11b trong các thí nghiệm Neighbor82.

---

### [X3-A-12] `GPUWorldV80Params.validate()` vẫn khóa cứng Neighbor82, Power Control và Radio Listen Energy chỉ chạy trên `device == 'cpu'`

- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `OPEN_UNFIXED`
- **Prior_V385_ID:** `V385-W3-A-10`
- **Bug_Class:** `RESEARCH_DESIGN`
- **File:Line:** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:48-53, 69-73, 78-81, 84-86, 94-95`
- **Evidence:** Tất cả 5 khối kiểm tra trong `validate()` đều từ chối `self.device != 'cpu'` bằng `ValueError`.
- **Root Cause:** Chưa kiểm thử và mở khóa parity CUDA cho cấu hình V386 Neighbor82.
- **Impact:** Ngăn cản hoàn toàn việc chạy huấn luyện MARL Neighbor82 trên GPU CUDA dù toàn bộ kernel viết bằng Warp.

---

### [X3-A-13] `_deliver_data_v67` so sánh thô `int(np_v) > old_pos` trên giá trị EWMA Q8 khi `aoi_ewma == 1` và `static_raw_count == False`

- **Severity:** P1
- **Reachability:** `SHARED_CORE`
- **V386_Status:** `OPEN_UNFIXED`
- **Prior_V385_ID:** `V385-W3-A-11`
- **Bug_Class:** `CODE_BUG`
- **File:Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:181-203`
- **Evidence:** Trong khi V386 đã sửa tỷ lệ `/256.0` UQ8.8 cho `mission_v288.py:66-68`, `mac_delivery_v383.py:181-203` vẫn so sánh trực tiếp `int(np_v) > old_pos` và cộng nguyên chênh lệch Q8 (256×) vào `gcs_max_gain_v364`/`peer_max_gain_v364`. *(Không kích hoạt ở `OneHopWorldV365` do `static_raw_count=True`, nhưng kích hoạt khi bật `aoi_ewma=1, static_raw_count=False`.)*
- **Root Cause:** Quên đồng bộ xử lý UQ8.8 trong `_deliver_data_v67` khi vá `mission_v288.py`.
- **Impact:** Thổi phồng `gcs_max_gain_v364`/`peer_max_gain_v364` lên 256× và bỏ sót bằng chứng suy giảm.

---

### [X3-A-14] `stats_retry` đếm thừa lần hết hạn retry cuối cùng (retry-exhaustion drop) như một lần truyền lại

- **Severity:** P2
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `OPEN_UNFIXED`
- **Prior_V385_ID:** `V385-W3-C13` (`W3-A-14`)
- **Bug_Class:** `CODE_BUG`
- **File:Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:353-357, 384-388`
- **Evidence:** Cả hai nhánh `ST_WAIT_ACK` (dòng 355) và `decouple_wait_ack` (dòng 386) đều gọi `wp.atomic_add(s.stats_retry, e, 1)` **trước** `if ret >= dims.max_retx:`.
- **Root Cause:** Tăng bộ đếm retry trước khi kiểm tra xem gói có thực sự được truyền lại hay bị hủy.
- **Impact:** Đếm thừa `+1` retry cho mỗi gói bị drop do cạn retry.

---

### [X3-A-15] Mặc định `cw_inclusive_upper = 1` rút backoff từ `[0, CW]` (32 slot) thay vì `[0, CW - 1]` (31 slot) của UavNetSim

- **Severity:** P2
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `OPEN_UNFIXED`
- **Prior_V385_ID:** `V385-W3-A-12`
- **Bug_Class:** `RESEARCH_DESIGN`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py:77`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:47-50`
  - Đối chiếu UavNetSim: `third_party/UavNetSim/mac/csma_ca.py:70`
- **Evidence:** Warp rút đều trên `[0, cw]` (32 giá trị ở `CW_MIN=31`, kèm chặn trần `min(1023, ...)`), còn UavNetSim rút `randint(0, contention_window - 1)` (31 giá trị, không chặn trần `1023`).
- **Root Cause:** Mặc định theo chuẩn IEEE 802.11 thay vì khớp UavNetSim `csma_ca.py:70`.
- **Impact:** Sai khác nhẹ (+0.5 slot trung bình ở lần thử đầu) khi đối chứng vi mô với UavNetSim.

---

### [X3-A-16] Lệch pha 328 µs giữa `hello_rx_at_us` (mốc bắt đầu phát) và `route_expiry` (mốc kết thúc phát + `ROUTE_TTL_US`)

- **Severity:** P2
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `OPEN_UNFIXED`
- **Prior_V385_ID:** `V385-W3-A-13`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:179`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py:288, 293`
  - `scripts/gpu/one_hop_world_v365.py:52`
- **Evidence:** `hello_rx_at_us` lưu mốc bắt đầu phát HELLO, trong khi `route_expiry` tính theo `now + ROUTE_TTL_US` lúc giải mã xong (+328 µs).
- **Root Cause:** Không đồng nhất mốc tham chiếu thời gian giữa tầng chọn đích và tầng định tuyến MAC.
- **Impact:** Tạo cửa sổ 328 µs mà `_one_hop_allowed_v365` loại láng giềng trong khi MAC vẫn định tuyến bình thường.

---

### [X3-A-17] Hardcode `6` UAV / `7` radio và mức công suất nền `0.1` W

- **Severity:** P2
- **Reachability:** `ACTIVE_NEIGHBOR82` / `SHARED_CORE`
- **V386_Status:** `OPEN_UNFIXED`
- **Prior_V385_ID:** `V385-W3-A-16`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `scripts/gpu/one_hop_world_v365.py:71, 73, 162, 169, 178`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/dest_v341.py:36, 57`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:140, 240, 273, 280, 282, 304`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/ack_power_v373.py:34`
- **Evidence:** Ghi cứng kích thước đàn `6`/`7` thay vì `dims.n_uav`/`dims.n_radio`, và ghi cứng `0.1` W trong `ack_power_v373.py:34`.
- **Root Cause:** Thiếu tham số hóa theo kích thước đàn và công suất cơ sở.
- **Impact:** Không thể mở rộng `n_uav != 6` mà không lỗi chỉ số/kích thước mảng.

---

### [X3-A-18] Cụm lỗi nhánh Legacy / DSDV (`event_finish_v383.py`, `events_v316_chunk.py`, `routing_v312.py`)

- **Severity:** P1
- **Reachability:** `LEGACY`
- **V386_Status:** `OPEN_UNFIXED`
- **Prior_V385_ID:** `V385-W3-C22` & `V385-W3-A-17`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:77, 94, 108, 237, 240`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v316_chunk.py:14-24`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py:120-149` (đối chiếu `third_party/UavNetSim/routing/dsdv/dsdv_routing_table.py:62-75`)
- **Evidence:**
  1. **`event_finish_v383.py:94, 108` (`W3-C22`):** Dòng 94 đặt `s.state[e, tx] = ST_IDLE`, sau đó trong nhánh `if st == ST_TX_ACK:`, dòng 108 lại gọi `_frame_airtime_v67(s, dims, e, tx)` thay vì dùng biến `finished_us` đã lưu ở dòng 77 -> `_frame_airtime_v67` đọc `state == ST_IDLE` nên trả về sai thời lượng (DATA/HELLO thay vì `TX_MAC_ACK_US = 304`) khi tính SINR cho MAC ACK ở mode 2!
  2. **`event_finish_v383.py:237, 240`:** Vẫn tồn tại 2 dòng gán trùng `s.q_expiry[e,rx,ns + 2*dims.q_cap] = s.q_expiry[e,tx,slot + 2*dims.q_cap]`.
  3. **`events_v316_chunk.py:14-24`:** `step_v316_masked_chunk` không xóa về 0 các bộ tích lũy airtime/energy theo bước.
  4. **`routing_v312.py:120-149`:** `_v315_purge_dsdv` tiếp tục tăng `route_seq` và bắn triggered HELLO lặp đi lặp lại cho các tuyến đã có `route_dist == 127` (khớp quirk thượng nguồn của `third_party/UavNetSim/routing/dsdv/dsdv_routing_table.py:62-75`).
- **Root Cause:** Quên tái sử dụng `finished_us` ở dòng 108, sót lệnh copy-paste dòng 240, mã legacy chunk lỗi thời và kế thừa quirk purge DSDV.
- **Impact:** Tính sai SINR nếu kích hoạt `ST_TX_ACK` trong mode 2 (ví dụ khi chuyển Neighbor82 sang half-duplex), sai số liệu năng lượng ở chunk runner và bão gói control trong DSDV thuần.
