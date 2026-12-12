# Kế Hoạch Sửa Lỗi Tối Ưu — Domain 4 (MAC CSMA/CA, Event Queue, Packet Custody, ACK, DSDV/Neighbor Routing & PDR)

**Vai trò**: Domain 4 Fix Synthesizer  
**Phiên bản mã nguồn**: V394 (`UAV_NETWORK_V394_SOURCE`)  
**Nguồn đối chiếu**:
- Báo cáo thẩm định: `/working_dir/c_1576c711e877ab7e/audit_out/adjudication/D4_adjudicated.md`
- Phương án A: `/working_dir/c_1576c711e877ab7e/audit_out/fixes/D4_fixA.md`
- Phương án B: `/working_dir/c_1576c711e877ab7e/audit_out/fixes/D4_fixB.md`

**Chuẩn tham chiếu**: `third_party/UavNetSim/` (`mac/csma_ca.py`, `entities/drone.py`, `routing/dsdv/dsdv.py`, `routing/dsdv/dsdv_routing_table.py`, `phy/channel.py`)  
**Ràng buộc thực thi**: Song song NVIDIA Warp (đồng nhất CPU & GPU/CUDA), ổn định FP32, không tăng descriptor `wp.array` trong `NetworkBuffersV67`, giữ vệ sinh kích thước module `<= 500` LOC.

---

## 1. Bảng Tổng Hợp Điều Hành (Executive Summary)

- **Tổng số lỗi đã xác nhận**: **20 lỗi** (`0 Critical · 5 High · 9 Medium · 6 Low`; gồm `9 CONSENSUS_CONFIRMED` và `11 ADJUDICATOR_CONFIRMED`).
- **Mức độ đồng thuận Fix A vs Fix B**:
  - **Đồng thuận tuyệt đối (`HIGHEST CONFIDENCE`)**: **6 lỗi** (`D4-05`, `D4-07`, `D4-13`, `D4-15`, `D4-16`, `D4-18`).
  - **Đồng thuận hướng gốc, khác biệt cấu trúc / chi tiết phụ (chọn bản tối ưu hoặc gộp)**: **9 lỗi** (`D4-01`, `D4-02`, `D4-03`, `D4-04`, `D4-10`, `D4-12`, `D4-14`, `D4-19`, `D4-20`).
  - **Khác biệt kỹ thuật quan trọng (đã xác minh trực tiếp mã nguồn & chọn phương án an toàn hơn)**: **5 lỗi** (`D4-06`, `D4-08`, `D4-09`, `D4-11`, `D4-17`).
- **Mục thiết kế chủ đích (`INTENTIONAL_DESIGN_OR_RESEARCH_TRADEOFF`)**: **5 mục** (giữ nguyên hành vi mặc định, kèm hướng dẫn quyết định ở Mục 4).
- **Lộ trình triển khai 4 đợt**:
  - **P0 (Vòng lặp sự kiện lõi & an toàn fail-closed)**: `D4-01`, `D4-02`, `D4-08`, `D4-19`
  - **P1 (Ngữ nghĩa MAC Backoff, Retry, Custody & HELLO Snapshot)**: `D4-03`, `D4-04`, `D4-05`, `D4-09`
  - **P2 (DSDV Loop, PHY SINR, Telemetry TTL, Injection & PDR)**: `D4-06`, `D4-07`, `D4-11`, `D4-12`, `D4-15`, `D4-16`, `D4-17`, `D4-18`
  - **P3 (Khả năng mở rộng `n_uav != 6`, CPU Reference Parity & Legacy)**: `D4-10`, `D4-13`, `D4-14`, `D4-20`

| Bug ID | Severity | Reachability | Fix Agreement A vs B | Target File:Line | Wave |
|---|---|---|---|---|---|
| **`D4-01`** | **HIGH** | Active (`route_mode == 2`, CPU & CUDA) | Đồng thuận gốc · Gộp (A+B: thêm `return wp.uint32(0)` ở `_prepare_starts_v93`) | `gpu/kernels/mac_v67.py:163-215`, `gpu/kernels/events_v67.py:96-102, 196-418` | **P0** |
| **`D4-02`** | **HIGH** | Active (mọi bước `route_mode == 2`, `_arm_idle_v67` mọi mode) | Đồng thuận gốc · Chọn B (tách `event_phases_v395.py` giữ `<= 500` LOC + `ready_mask`) | `gpu/kernels/events_v67.py:233-415`, *(mới)* `gpu/kernels/event_phases_v395.py` | **P0** |
| **`D4-03`** | **HIGH** | Active (`route_mode == 2` DSDV & `route_mode == 0`) | Đồng thuận gốc · Chọn B (thêm guard `ST_TX` trong `_v315_snapshot_hello` + hợp nhất mode 0) | `gpu/kernels/routing_v312.py:96-106, 147, 174, 311`, `gpu/kernels/event_phases_v395.py` | **P1** |
| **`D4-04`** | **HIGH** | Active (`route_mode == 2` DSDV & Neighbor82) | Đồng thuận gốc · Gộp (B fail-closed + `not expired`, cộng A `prev_attempts > 0` ở `mac_v67.py`) | `gpu/kernels/mac_storage_v383.py:252-274`, `gpu/kernels/event_queue_v383.py:77-94`, `gpu/kernels/mac_v67.py:192-193`, `gpu/kernels/event_phases_v395.py` | **P1** |
| **`D4-05`** | **HIGH** | Active (`neighbor82_v377 != 0` hoặc `dsdv_app_ack_priority_v388 != 0`) | **HIGHEST CONFIDENCE** (đồng thuận tuyệt đối · dùng helper `_legacy_bucket_v395` của B) | `gpu/kernels/mac_storage_v383.py:14-18, 130-160` | **P1** |
| **`D4-06`** | **MEDIUM** | Active (`route_mode == 2` DSDV multi-hop) | Khác biệt quan trọng · Chọn B (chỉ bỏ `visited`/`max_hops` cho `PKT_DATA`, giữ cho `PKT_E2E_ACK`) | `gpu/kernels/event_finish_v383.py:221-224`, `gpu/kernels/routing_v312.py:199-200` | **P2** |
| **`D4-07`** | **MEDIUM** | Latent (unit test / đường `ST_TX_ACK` trong `route_mode == 2`) | **HIGHEST CONFIDENCE** (giống nhau 100%) | `gpu/kernels/event_finish_v383.py:119, 175` | **P2** |
| **`D4-08`** | **MEDIUM** | Active (`route_mode == 2` khi direct PHY ACK ngắt listener) | Khác biệt quan trọng · Chọn B (lập lịch `source_listen_poll_due = now + 1` khớp `mac_v67.py` & UavNetSim) | `gpu/kernels/event_queue_v383.py:261-265, 304-319` | **P0** |
| **`D4-09`** | **MEDIUM** | Active (mọi mode khi tranh chấp kênh) | Khác biệt quan trọng · Chọn B (mở rộng `backoff_rem` `(2*r_n,)` lưu `owner_pid`, giữ nguyên RNG mode 0) | `gpu/layout_v67.py:150`, `gpu/kernels/reset_v67.py:184`, `gpu/kernels/event_queue_v383.py:85-115, 186-225`, `gpu/kernels/events_v67.py:78-106` | **P1** |
| **`D4-10`** | **MEDIUM** | Active khi `n_uav != 6` (`mission_v79` gọi `mission_v89_hello_peer`) | Đồng thuận gốc · Chọn B (truyền nhất quán `dims: SimDimsV67` + `wp.uint32(0)`) | `gpu/kernels/mission_v89_hello_peer.py:13-75`, `gpu/mission_v79.py:334-390`, `gpu/kernels/dest_v341.py:31-92`, `communication/neighbor_hello_v377.py:40-64` | **P3** |
| **`D4-11`** | **MEDIUM** | Active (Neighbor82/V89, Greedy, CPU `obs_schema_v2`) | Khác biệt quan trọng · Chọn B (neo `hello_rx_at_us = now` tại RX-end, tránh hồi sinh pose 2-hop) | `gpu/kernels/routing_v312.py:222, 293`, `gpu/kernels/mac_delivery_v383.py:56, 65`, `communication/delivery.py:29` | **P2** |
| **`D4-12`** | **MEDIUM** | Active khi `window_per_destination > 1` (`W = 2` hoặc `4`) | Đồng thuận gốc · Chọn B (thêm short-circuit `active == 0`) | `gpu/kernels/inject_v67.py:96-112` | **P2** |
| **`D4-13`** | **MEDIUM** | Active (CPU reference `SevenRadioCsmaCaNetwork`) | **HIGHEST CONFIDENCE** (giống nhau 100%) | `communication/delivery.py:166-175` | **P3** |
| **`D4-14`** | **MEDIUM** | Active (CPU reference `SevenRadioCsmaCaNetwork`) | Đồng thuận gốc · Chọn B (Fix A sai tên trường `RadioState`: `rx_corrupt`/`rx_interf_w`) | `communication/common.py:299`, `communication/scheduler.py:80, 232-258`, `communication/lifecycle.py:224-236`, `communication/ledger.py:138-162` | **P3** |
| **`D4-15`** | **LOW** | Latent (`source_multichannel` hiện giới hạn ở `route_mode == 2`) | **HIGHEST CONFIDENCE** (giống nhau 100%) | `gpu/kernels/mac_v67.py:49-66` | **P2** |
| **`D4-16`** | **LOW** | Active khi `ack_power_control_v392 != 0` (chỉ ảnh hưởng mảng chẩn đoán) | **HIGHEST CONFIDENCE** (giống nhau 100%) | `gpu/kernels/source_overlap_v383.py:130` | **P2** |
| **`D4-17`** | **LOW** | Latent (chỉ khi `pdr_cohort_v308_enabled == 0`) | Khác biệt quan trọng · Chọn B (modulo Euclid + default `None` tự bật cho `dsdv`/`neighbor82`) | `gpu/kernels/pdr_v251.py:14-37, 72-74`, `gpu/runtime_v67.py:90, 131-132` | **P2** |
| **`D4-18`** | **LOW** | Active trên mọi relay `PKT_DATA` trong `route_mode == 2` | **HIGHEST CONFIDENCE** (giống nhau 100%) | `gpu/kernels/event_finish_v383.py:247-260` | **P2** |
| **`D4-19`** | **LOW** | Chỉ kích hoạt khi overflow (`events_v316_chunk.py` chưa có caller) | Đồng thuận gốc · Chọn B (tách helper `_clear_step_accumulators_v395` dùng chung) | `gpu/kernels/events_v67.py:416-438`, `gpu/kernels/events_v316_chunk.py:13-25` | **P0** |
| **`D4-20`** | **LOW** | Deprecated (`compat/warp_mac.py` và test v57/v58) | Đồng thuận gốc · Chọn B (thay thêm hằng `7`/`6`/`400` bằng `N_RADIO`/`N_UAV`/`CELLS`) | `gpu/mac_functions.py:16-30, 131-143, 333-342` | **P3** |

---

## 2. Chi Tiết Giải Pháp Tối Ưu Cho Từng Lỗi (`D4-01` – `D4-20`)

---

### D4-01 — Vòng Lặp Vô Hạn Khi Tràn Bảng Attempt Trong `_start_v67` & Thiếu Kiểm Tra `s.overflow[e]` Giữa Vòng Lặp
- **Mức độ**: **HIGH** | **Trạng thái**: `CONSENSUS_CONFIRMED` | **Đợt triển khai**: **P0**
- **Vị trí**: `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:163-215`, `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:96-102, 196-418`
- **Nguyên nhân gốc**: Trong `_start_v67`, khi `dims.route_mode == 2` và `_source_attempt_bucket_v318(...) < 0`, hàm gán `s.overflow[e] = wp.uint8(1)` và `return` sớm **sau khi** đã ghi đè `rx_interf_energy`/`rx_rf_exposure_v383` (174–175), tăng `stats_retransmit_started_v393` (193) và `q_upstream_ttl` (194–196), đồng thời để nguyên `s.state[e, tx] == ST_BACKOFF`, `s.deadline[e, tx] == t_min`. Vì `_step_v67_lane` chỉ kiểm tra `s.overflow[e]` ở đầu kernel (`events_v67.py:137`) mà không kiểm tra trong `while ev <= max_ev:`, lane chọn lại đúng `t_min` và quay vòng tới `ev == max_ev`. Tương tự, overflow từ `_prepare_starts_v93`, `_v315_ctrl_enqueue`, `_v315_seen_trigger`, `_v324_enqueue_source_phy_ack` cũng không dừng vòng lặp.
- **Bằng chứng**: `mac_v67.py:193-206` tăng `stats_retransmit_started_v393` và `q_upstream_ttl` trước nhánh `if bucket < 0: s.overflow[e] = wp.uint8(1); return`; `events_v67.py:196-415` không có bất kỳ lệnh kiểm tra `s.overflow[e]` nào.
- **Đối chiếu Fix A vs Fix B**: Cả hai đều đồng thuận kiểm tra trước `_source_attempt_bucket_v318` ở đầu `_start_v67` (fail-before-mutate), thêm `if s.overflow[e] != wp.uint8(0): break` giữa vòng lặp và bảo toàn mã lỗi khác 0 (như mã `4`). **Gộp A + B**: bổ sung thêm `return wp.uint32(0)` ngay khi `bucket < 0` trong `_prepare_starts_v93` (từ Fix B) để chặn xử lý tiếp các radio còn lại trong cùng bước.
- **Giải pháp tối ưu đề xuất**:

```python
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py
@@ -160,6 +160,21 @@
         nh: int, is_ack: int, pid: int, tx_p: float, cca_th: float, noise_w: float, snr_th: float,
         ready_mask: wp.uint32,
     ):
+        # D4-01: Kiểm tra sức chứa bảng attempt TRƯỚC mọi thay đổi trạng thái/thống kê.
+        attempt_bucket = int(-1)
+        attempt_org = int(-1)
+        attempt_seq = int(0)
+        if dims.route_mode == 2 and nh >= 0 and is_ack == 0:
+            pre_slot = int(s.active_slot[e, tx])
+            if pre_slot >= 0 and int(s.q_type[e, tx, pre_slot]) == PKT_DATA:
+                attempt_org = int(s.q_src[e, tx, pre_slot])
+                attempt_seq = int(s.q_seq[e, tx, pre_slot])
+                if 0 <= attempt_org and attempt_org < dims.n_uav and attempt_seq > 0:
+                    attempt_bucket = _source_attempt_bucket_v318(s, e, tx, attempt_org, attempt_seq, s.now[e])
+                    if attempt_bucket < 0:
+                        s.overflow[e] = wp.uint8(1)
+                        return
         s.tx_power_current[e] = tx_p
@@ -194,24 +209,15 @@
                 s.q_upstream_ttl[e, tx, slot] = wp.uint16(
                     wp.min(65535, int(s.q_upstream_ttl[e, tx, slot]) + 1)
                 )
-                if dims.route_mode == 2:
-                    org = int(s.q_src[e,tx,slot])
-                    seq = int(s.q_seq[e,tx,slot])
-                    if 0 <= org and org < dims.n_uav and seq > 0:
-                        bucket = _source_attempt_bucket_v318(s, e, tx, org, seq, s.now[e])
-                        if bucket < 0:
-                            s.overflow[e] = wp.uint8(1)
-                            return
-                        key = s.source_attempt_key[e,tx,org,bucket]
-                        if key != seq or s.source_attempt_expiry[e,tx,org,bucket] <= s.now[e]:
-                            s.source_attempt_count[e,tx,org,bucket] = wp.uint8(0)
-                        s.source_attempt_key[e,tx,org,bucket] = seq
-                        s.source_attempt_expiry[e,tx,org,bucket] = s.q_expiry[e,tx,slot]
-                        s.source_attempt_count[e,tx,org,bucket] = wp.uint8(
-                            wp.min(255,int(s.source_attempt_count[e,tx,org,bucket])+1)
-                        )
+                if dims.route_mode == 2 and attempt_bucket >= 0:
+                    key = s.source_attempt_key[e, tx, attempt_org, attempt_bucket]
+                    if key != attempt_seq or s.source_attempt_expiry[e, tx, attempt_org, attempt_bucket] <= s.now[e]:
+                        s.source_attempt_count[e, tx, attempt_org, attempt_bucket] = wp.uint8(0)
+                    s.source_attempt_key[e, tx, attempt_org, attempt_bucket] = attempt_seq
+                    s.source_attempt_expiry[e, tx, attempt_org, attempt_bucket] = s.q_expiry[e, tx, slot]
+                    s.source_attempt_count[e, tx, attempt_org, attempt_bucket] = wp.uint8(
+                        wp.min(255, int(s.source_attempt_count[e, tx, attempt_org, attempt_bucket]) + 1)
+                    )
```
```python
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py
@@ -96,6 +96,7 @@
                                 if bucket < 0:
                                     s.overflow[e] = wp.uint8(1)
+                                    return wp.uint32(0)
```
*(Kết hợp kiểm tra `if s.overflow[e] != wp.uint8(0): break` sau từng barrier trong `D4-02` và giữ nguyên mã lỗi khác 0 ở `D4-19`.)*
- **Kiểm thử xác minh**: Điền đầy `SOURCE_ATTEMPT_CAP = 512` mục chưa hết hạn cho `(e=0, tx=0, org=0)`, đẩy thêm gói DATA `seq=9999`, chạy `step_v67` với `max_ev=5000`. Xác nhận `overflow[0] == 1`, `event_count[0] <= 10` (không quay vòng tới 5000), `stats_retransmit_started_v393[0] == 0`, `q_upstream_ttl[0, 0, slot] == 0`. Lặp lại cho tràn `DSDV_CTRL_CAP` và `SOURCE_PHY_ACK_CAP` (`overflow[0] == 4`) trên cả `cpu` và `cuda`.

---

### D4-02 — Thiên Lệch Theo Chỉ Số Radio Khi Sự Kiện Đồng Thời & Trộn Lẫn Pha Trong `_step_v67_lane`
- **Mức độ**: **HIGH** | **Trạng thái**: `CONSENSUS_CONFIRMED` | **Đợt triển khai**: **P0**
- **Vị trí**: `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:233-415`, *(mới)* `research/zhang_xue/src/zhang_xue/gpu/kernels/event_phases_v395.py`
- **Nguyên nhân gốc**: `_step_v67_lane` chạy 6 pha phụ thuộc nhân quả trong cùng một vòng lặp `for r in range(dims.n_radio):` (`233-308`), và chạy `_arm_idle_v67` (`415`) bên trong vòng lặp phát (`310-415`). Radio chỉ số nhỏ (`r0 < r1`) bị cảm biến kênh trước khi `r1` kết thúc TX, phát direct ACK trước khi `r1` kết thúc TX hoặc tham gia `ready_mask`, và vào `ST_DIFS` trước khi `r1` gọi `_start_v67`.
- **Bằng chứng**: `events_v67.py:238-256` (`source_listen_poll_due`) chạy trước `_finish_tx_v67` (`299`); `_v316_start_source_direct_ack` (`308`) chạy trước `_prepare_starts_v93` (`309`); `_arm_idle_v67` (`415`) nằm trong vòng `for r` khởi phát TX (`310-415`).
- **Đối chiếu Fix A vs Fix B**: Cả hai đều tách vòng lặp theo thứ tự nhân quả bất biến theo hoán vị chỉ số radio. **Chọn Fix B**:
  1. `events_v67.py` hiện đã dài **489 LOC**; viết inline như Fix A sẽ vượt ngưỡng `500 LOC`. Fix B tách 6 barrier sang `event_phases_v395.py` (~185 LOC), đưa `events_v67.py` xuống ~270 LOC.
  2. Fix B truyền `ready_mask` vào `_v316_start_source_direct_ack` (tăng độ an toàn tuyệt đối cho các radio đồng thời khởi phát) và đặt `ST_WAIT_ACK` timeout ở Barrier 3 (sau Barrier 1 nên ACK kết thúc đúng `t_min` luôn hủy timeout bất kể thứ tự `r`).
- **Giải pháp tối ưu đề xuất**:
  1. Tạo `research/zhang_xue/src/zhang_xue/gpu/kernels/event_phases_v395.py` gồm 4 hàm barrier `@wp.func`:
     - `_barrier1_finish_tx_v395`: hoàn tất mọi `ST_TX`/`ST_TX_ACK` (`deadline == t_min`) cho tất cả `r`, rồi hoàn tất mọi `direct_ack_end == t_min` cho tất cả `(r, ack_k)`.
     - `_barrier2_listen_polls_v395`: đánh giá `source_listen_poll_due` (`r + n_radio` và `r`) trên trạng thái kênh sạch sau Barrier 1.
     - `_barrier3_timers_and_timeouts_v395`: xử lý `dsdv_purge_due`, waiting-list poll, `hello_due` (kèm bản vá `D4-03`), và `ST_WAIT_ACK` / `wait_ack_deadline` timeout (qua helper dùng chung `_handle_ack_timeout_v395` kèm bản vá `D4-04`).
     - `_barrier5_start_tx_v395`: khởi phát mọi `ST_BACKOFF` (thuộc `ready_mask`) và `ST_SIFS` cho tất cả `r`, sau đó mới khởi phát mọi `direct_ack_due == t_min` (truyền `ready_mask`).
  2. Trong `events_v67.py:232-415`:

```python
            s.now[e] = t_min
            ev = ev + 1
            _barrier1_finish_tx_v395(s, dims, e, t_min, noise_w, snr_th)
            if s.overflow[e] != wp.uint8(0):
                break
            _barrier2_listen_polls_v395(s, dims, e, t_min, tx_p, cca_th)
            _barrier3_timers_and_timeouts_v395(s, dims, e, t_min)
            if s.overflow[e] != wp.uint8(0):
                break
            ready_mask = _prepare_starts_v93(s, dims, e, t_min, tx_p, cca_th)
            if s.overflow[e] != wp.uint8(0):
                break
            _barrier5_start_tx_v395(s, dims, e, t_min, tx_p, cca_th, noise_w, snr_th, ready_mask)
            if s.overflow[e] != wp.uint8(0):
                break
            # Barrier 6: Chỉ đưa radio nhàn rỗi vào ST_DIFS sau khi toàn bộ TX/ACK tại t_min đã khởi phát.
            for r in range(dims.n_radio):
                if s.radio_alive[e, r] != wp.uint8(0):
                    _arm_idle_v67(s, dims, e, r, t_min, tx_p, cca_th)
```
- **Kiểm thử xác minh**: Xây dựng topo 2-UAV + GCS đối xứng với 3 kịch bản trùng `t_min`: (a) `r0` listen poll vs `r1` TX kết thúc, (b) `r0` direct ACK khởi phát vs `r1` backoff kết thúc, (c) `r0` idle arm vs `r1` TX khởi phát. Hoán vị chỉ số `(0, 1) <-> (1, 0)` với cùng seed RNG và ma trận gain đối xứng; xác nhận `tx_airtime`, `stats_mac_ack`, `stats_retry` và timestamp `deadline` khớp tuyệt đối trên CPU & CUDA.

---

### D4-03 — Ghi Đè Bộ Đệm `hello_dv_*` Đang Bay & Snapshot Bị Xé Thiếu `hello_dv_seq`
- **Mức độ**: **HIGH** | **Trạng thái**: `CONSENSUS_CONFIRMED` | **Đợt triển khai**: **P1**
- **Vị trí**: `research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py:96-106, 147, 174, 311`, `research/zhang_xue/src/zhang_xue/gpu/kernels/event_phases_v395.py` (tách từ `events_v67.py:275-286, 337-342`)
- **Nguyên nhân gốc**: Mỗi radio chỉ có 1 bộ đệm `s.hello_dv_{seq,hop,dist,mask}[e, r, :]` cho khung HELLO đang bay. Dù TX-start đã gọi `_v315_snapshot_hello`, ba điểm enqueue/trigger trong `routing_v312.py` (`147`, `174`, `311`) vẫn gọi `_v315_snapshot_hello` mà không kiểm tra `ST_TX`. Nghiêm trọng hơn, `events_v67.py:275-286` ghi đè `hello_dv_{hop,dist,mask}` khi `hello_due <= t_min` (`neighbor82_v377 == 0`) mà **không cập nhật `hello_dv_seq`**, tạo snapshot bị xé (seq cũ ghép với hop/dist mới).
- **Bằng chứng**: `events_v67.py:284-286` không chạm vào `hello_dv_seq`; `routing_v312.py:147, 174, 311` ghi đè trực tiếp `hello_dv_*` khi enqueue.
- **Đối chiếu Fix A vs Fix B**: Cả hai đều xóa 3 lệnh gọi `_v315_snapshot_hello` tại thời điểm enqueue và khóa vòng lặp `hello_due` chỉ cho `dims.route_mode == 0`. **Chọn Fix B**: bổ sung guard phòng thủ `if int(s.state[e, r]) == ST_TX and int(s.active_slot[e, r]) < 0: return` ngay bên trong `_v315_snapshot_hello` và dùng chung hàm này lúc TX-start cho cả `route_mode == 2` lẫn `route_mode == 0` (gọn và không lặp code như Fix A).
- **Giải pháp tối ưu đề xuất**:

```python
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py
@@ -96,6 +96,9 @@
     @wp.func
     def _v315_snapshot_hello(s: NetworkBuffersV67, dims: SimDimsV67, e: int, r: int):
         if dims.neighbor82_v377 != 0:
             return
+        # D4-03: Không bao giờ ghi đè bộ đệm DV của một gói HELLO đang bay.
+        if int(s.state[e, r]) == ST_TX and int(s.active_slot[e, r]) < 0:
+            return
         for d in range(dims.n_radio):
             s.hello_dv_seq[e, r, d] = s.route_seq[e, r, d]
             s.hello_dv_hop[e, r, d] = s.route_hop[e, r, d]
```
- Xóa 3 dòng gọi `_v315_snapshot_hello(s, dims, e, r/rx)` tại `routing_v312.py:147`, `174`, `311` (nhớ import `ST_TX` từ `zhang_xue.gpu.state_v67`).
- Trong `_barrier3_timers_and_timeouts_v395` (`hello_due <= t_min`): chỉ tỉa route hết hạn khi `dims.route_mode == 0`, **không** ghi vào `s.hello_dv_*`.
- Trong `_barrier5_start_tx_v395` (khi bắt đầu phát HELLO): gọi `_v315_snapshot_hello(s, dims, e, r)` cho cả `dims.route_mode == 2` và `dims.route_mode == 0`.
- **Kiểm thử xác minh**: Bắt đầu phát DSDV HELLO trên radio 0 tại `t = 1000 µs` (kết thúc `1328 µs`) với `(seq=10, dist=1)` cho đích 2. Tại `t = 1100 µs` (giữa chuyến bay), kích hoạt `dsdv_purge_due` (đầu độc đích 2 thành `seq=11, dist=127`) và `hello_due`. Xác nhận tại `t = 1328 µs`, radio 1 giải mã đúng bộ nguyên vẹn `(seq=10, dist=1)`, không bao giờ thấy `(seq=10, dist=127)`.

---

### D4-04 — Reset Hạn Mức Retry Khi Mất Tuyến Tạm Thời & Truyền Lại Bản Sao Không Giới Hạn Ở `route_mode == 2`
- **Mức độ**: **HIGH** | **Trạng thái**: `ADJUDICATOR_CONFIRMED` | **Đợt triển khai**: **P1**
- **Vị trí**: `gpu/kernels/mac_storage_v383.py:252-274`, `gpu/kernels/event_queue_v383.py:77-94`, `gpu/kernels/mac_v67.py:192-193`, `gpu/kernels/event_phases_v395.py`
- **Nguyên nhân gốc**: Trong UavNetSim (`drone.py:336`, `csma_ca.py:171`), `number_retransmission_attempt[drone_id]` gắn bền vững theo `(gói, nút)` và không bao giờ reset. Trong Warp `event_queue_v383.py:113`, mất tuyến tạm thời xóa `s.retries[e, r] = 0`; khi tuyến hồi phục, cả `_select_routable_slot_v67` lẫn nhánh timeout (`events_v67.py:358, 389`) chỉ kiểm tra `s.retries` mà không kiểm tra `source_attempt_count >= dims.max_retx`, cấp thêm hạn mức retry mới và cho phép bản sao relay trùng lặp phát vượt quá `max_retx`.
- **Bằng chứng**: `event_queue_v383.py:113` gán `s.retries[e, r] = wp.uint8(0)`; `events_v67.py:358, 389` chỉ kiểm tra `ret >= dims.max_retx`.
- **Đối chiếu Fix A vs Fix B**: Cả hai đều thêm hàm tra cứu `source_attempt_count`, lọc gói cạn hạn mức trong `_select_routable_slot_v67` và kiểm tra `eff_ret = wp.max(ret, attempts)` lúc timeout. **Gộp ưu điểm A + B**:
  - Lấy từ **Fix B**: `_source_attempts_used_v395` trả về `dims.max_retx` (fail-closed) khi `bucket < 0`, kiểm tra `not expired` trước khi tra bảng, và gom logic timeout vào `_handle_ack_timeout_v395`.
  - Lấy từ **Fix A**: vá thêm `mac_v67.py:192-193` kiểm tra `int(s.retries[e, tx]) > 0 or prev_attempts > 0` để `stats_retransmit_started_v393` không bị thiếu lượt truyền lại sau khi `s.retries` bị reset do mất tuyến tạm thời (Fix B bỏ sót điểm này).
- **Giải pháp tối ưu đề xuất**:

```python
# 1. Thêm vào cuối research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py
    @wp.func
    def _source_attempts_used_v395(
        s: NetworkBuffersV67, dims: SimDimsV67, e: int, r: int, phys: int, now_us: int,
    ) -> int:
        if dims.route_mode != 2 or phys < 0 or int(s.q_type[e, r, phys]) != PKT_DATA:
            return 0
        org = int(s.q_src[e, r, phys])
        seq = int(s.q_seq[e, r, phys])
        if org < 0 or org >= dims.n_uav or seq <= 0:
            return 0
        bucket = _source_attempt_bucket_v318(s, e, r, org, seq, now_us)
        if bucket < 0:
            s.overflow[e] = wp.uint8(1)
            return dims.max_retx
        if (
            s.source_attempt_key[e, r, org, bucket] == seq
            and s.source_attempt_expiry[e, r, org, bucket] > now_us
        ):
            return int(s.source_attempt_count[e, r, org, bucket])
        return 0
```
```python
# 2. Trong event_queue_v383.py:77-94 (_select_routable_slot_v67)
        while pos < int(s.q_count[e, r]):
            phys = int(s.q_order[e, r, pos])
            expired = (
                s.q_expiry[e, r, phys] < t_min
                or (s.q_expiry[e, r, phys] == t_min
                    and (dims.route_mode != 2 or s.q_expiry[e, r, phys + dims.q_cap] == 0))
            )
            exhausted = (
                not expired
                and dims.route_mode == 2
                and _source_attempts_used_v395(s, dims, e, r, phys, t_min) >= dims.max_retx
            )
            if expired or exhausted:
                if (phys == int(s.active_slot[e, r])
                        or s.q_pid[e, r, phys] == s.backoff_rem[e, r + dims.n_radio]):
                    if phys == int(s.active_slot[e, r]):
                        s.active_slot[e, r] = wp.int16(-1)
                        s.retries[e, r] = wp.uint8(0)
                    s.frozen[e, r] = wp.uint8(0)
                    s.backoff_rem[e, r] = 0
                    s.backoff_rem[e, r + dims.n_radio] = 0
                _qpop_pos_v67(s, e, r, pos)
                wp.atomic_add(s.stats_ttl if expired else s.stats_drop, e, 1)
            else:
                pos = pos + 1
```
```python
# 3. Trong mac_v67.py:192-193 (dùng attempt_bucket đã kiểm tra ở D4-01)
                prev_attempts = int(0)
                if dims.route_mode == 2 and attempt_bucket >= 0:
                    if (s.source_attempt_key[e, tx, attempt_org, attempt_bucket] == attempt_seq
                            and s.source_attempt_expiry[e, tx, attempt_org, attempt_bucket] > s.now[e]):
                        prev_attempts = int(s.source_attempt_count[e, tx, attempt_org, attempt_bucket])
                if int(s.retries[e, tx]) > 0 or prev_attempts > 0:
                    wp.atomic_add(s.stats_retransmit_started_v393, e, 1)
```
*(Trong `_handle_ack_timeout_v395` ở `event_phases_v395.py`, kiểm tra `eff_ret = wp.max(ret, _source_attempts_used_v395(s, dims, e, r, slot, t_min))` với `dims.max_retx`.)*
- **Kiểm thử xác minh**: Với `max_retx = 3` trong `route_mode = 2`, cho radio 0 phát DATA 2 lần không nhận ACK (`source_attempt_count == 2`), làm hết hạn tuyến đến GCS, rồi khôi phục tuyến qua HELLO. Xác nhận radio 0 chỉ phát thêm tối đa 1 lần (tổng 3 lần, không bao giờ 5), `stats_retransmit_started_v393` tăng đúng ở lần 3 và gói bị drop ở timeout thứ 3. Chèn thêm bản sao trùng `(org, seq)` tại relay đã có `source_attempt_count == 3` và xác nhận 0 lần phát mới (`stats_drop += 1`).

---

### D4-05 — Eviction Trong `_qpush_v67` Xóa `pending_valid` Vô Điều Kiện Với DATA Đã Phát & Bỏ Qua `pdr_expiry` Legacy
- **Mức độ**: **HIGH** | **Trạng thái**: `CONSENSUS_CONFIRMED` / `ADJUDICATOR_CONFIRMED` | **Đợt triển khai**: **P1**
- **Vị trí**: `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:14-18, 130-160`
- **Nguyên nhân gốc**: Khi `_qpush_v67` đẩy một gói DATA nguồn ra khỏi hàng đợi đầy để nhường chỗ cho `PKT_E2E_ACK`, đoạn `140–150` đã kiểm tra `q_upstream_ttl == 0` cho `pdr_expiry_v308` nhưng đoạn `151–159` lại xóa `s.pending_valid` vô điều kiện (làm hỏng việc nhận E2E ACK nếu bản sao đã truyền tới relay đi tiếp được đến GCS). Đồng thời nhánh `pdr_cohort_v308_enabled[e] == 0` không cập nhật vòng `pdr_expiry` legacy.
- **Bằng chứng**: `mac_storage_v383.py:143` có điều kiện `s.q_upstream_ttl[e,r,victim_phys] == wp.uint16(0)`, trong khi vòng `for pend` ở `151–159` không có điều kiện này.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE** — cả hai đồng thuận tuyệt đối. Chọn cách viết sạch của Fix B: bọc cả hai khối vào `if never_tx:` và dùng chung helper `_legacy_bucket_v395` từ `pdr_v251.py` (tích hợp với `D4-17`).
- **Giải pháp tối ưu đề xuất**:

```python
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py
@@ -137,29 +137,35 @@
                 if int(s.q_src[e, r, victim_phys]) == r:
                     evicted_seq = int(s.q_seq[e, r, victim_phys])
                     evicted_dst = int(s.q_dst[e, r, victim_phys])
+                    evicted_exp = s.q_expiry[e, r, victim_phys]
+                    # D4-05: Chỉ hủy cohort & pending_valid khi gói CHƯA TỪNG được phát.
+                    never_tx = s.q_upstream_ttl[e, r, victim_phys] == wp.uint16(0)
+                    if never_tx:
+                        if evicted_dst == dims.gcs_id and dims.enable_pdr_audit != 0:
+                            if s.pdr_cohort_v308_enabled[e] != 0:
+                                total = int(s.pdr_offer_idx[e, r])
+                                for back in range(wp.min(total, PDR_RING_V308)):
+                                    bucket = (total - 1 - back) & PDR_RING_MASK_V308
+                                    if (s.pdr_seq_v308[e, r, bucket] == evicted_seq
+                                            and s.pdr_expiry_v308[e, r, bucket] == evicted_exp):
+                                        s.pdr_expiry_v308[e, r, bucket] = s.now[e]
+                                        break
+                            else:
+                                bucket = _legacy_bucket_v395(evicted_exp - PKT_TTL_US)
+                                if (s.pdr_seq[e, r, bucket] == evicted_seq
+                                        and s.pdr_expiry[e, r, bucket] == evicted_exp):
+                                    s.pdr_expiry[e, r, bucket] = s.now[e]
+                        for pend in range(dims.p_cap):
+                            if (s.pending_valid[e, r, pend] != wp.uint8(0)
+                                    and int(s.pending_seq[e, r, pend]) == evicted_seq
+                                    and int(s.pending_dst[e, r, pend]) == evicted_dst):
+                                s.pending_valid[e, r, pend] = wp.uint8(0)
+                                s.pending_seq[e, r, pend] = 0
+                                s.pending_expiry[e, r, pend] = 0
+                                s.pending_entries[e, r, pend] = wp.uint8(0)
+                                s.pending_dst[e, r, pend] = wp.int8(-1)
```
- **Kiểm thử xác minh**: Điền đầy hàng đợi radio 0 với DATA nguồn (`q_upstream_ttl == 1` ở gói nạn nhân, `pending_valid == 1`), đẩy `PKT_E2E_ACK` để kích hoạt eviction. Xác nhận `pending_valid` vẫn bằng `1` và `_deliver_e2e_ack_v67` sau đó cập nhật `ack_origin_gen` + `stats_e2e`. Lặp lại với `q_upstream_ttl == 0`, `pdr_cohort_v308_enabled == 0` và xác nhận `pending_valid == 0` cùng `pdr_expiry == now`.

---

### D4-06 — Kiểm Tra Bitmask `visited` & Trần `max_hops` Khi Relay DSDV Sai Lệch Với UavNetSim Ở `route_mode == 2`
- **Mức độ**: **MEDIUM** | **Trạng thái**: `CONSENSUS_CONFIRMED` | **Đợt triển khai**: **P2**
- **Vị trí**: `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:221-224`, `research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py:199-200`
- **Nguyên nhân gốc**: UavNetSim DSDV (`drone.py:439`, `dsdv_routing_table.py:39-51`) không dùng bitmask `visited` và không có trần `max_hops`, chỉ kết thúc vòng lặp bằng `current_ttl >= n_drones + 1` (đã có tại `event_finish_v383.py:210`). Warp kiểm tra thêm `hops <= dims.max_hops` và bit `visited` ngay cả trong `route_mode == 2`, làm tắt hop ACK và ép nút phát đốt MAC retry.
- **Bằng chứng**: `event_finish_v383.py:223` và `270-271` tăng `stats_loop` và để `ack_eligible = 0`; `routing_v312.py:200` đầu độc tuyến nếu `candidate > dims.max_hops`.
- **Đối chiếu Fix A vs Fix B**: **Khác biệt an toàn rất quan trọng — Chọn Fix B**. Fix A bỏ qua `visited`/`max_hops` cho mọi gói khi `dims.route_mode == 2`. Fix B phát hiện ra `PKT_E2E_ACK` **không tăng `q_upstream_ttl`**, nên nếu bỏ guard cho `PKT_E2E_ACK` thì E2E ACK gặp vòng lặp tạm thời sẽ lặp vô hạn đến khi hết 10s TTL! Do đó phải giới hạn điều kiện bỏ qua chỉ cho `dims.route_mode == 2 and ptype == PKT_DATA`.
- **Giải pháp tối ưu đề xuất**:

```python
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py
@@ -220,7 +220,12 @@
-                hops = int(s.q_hops[e, tx, slot]) + 1
+                hops = wp.min(255, int(s.q_hops[e, tx, slot]) + 1)
                 vis = s.q_visited[e, tx, slot]
-                if hops <= dims.max_hops and (vis & (wp.uint32(1) << wp.uint32(rx))) == wp.uint32(0):
+                # D4-06: DSDV DATA chỉ dừng theo q_upstream_ttl >= n_radio+1 (dòng 210).
+                # Giữ guard visited/max_hops cho legacy/greedy và PKT_E2E_ACK (không tăng q_upstream_ttl).
+                allow_relay = (
+                    (dims.route_mode == 2 and ptype == PKT_DATA)
+                    or (hops <= dims.max_hops and (vis & (wp.uint32(1) << wp.uint32(rx))) == wp.uint32(0))
+                )
+                if allow_relay:
```
```python
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py
@@ -199,2 +199,2 @@
                 candidate = advertised_metric + 1
-                if advertised_metric >= 127 or candidate > dims.max_hops:
+                if advertised_metric >= 127 or candidate >= 127:
```
- **Kiểm thử xác minh**: Tạo vòng lặp tạm thời `0 <-> 1` cho đích `2` ở `route_mode = 2`. Xác nhận `PKT_DATA` nhận hop ACK (`ack_eligible == 1`) và dừng bằng `stats_ttl` khi `q_upstream_ttl >= n_radio + 1` (`stats_loop == 0`), trong khi `PKT_E2E_ACK` vẫn bị chặn lặp an toàn bởi `visited`/`max_hops`.

---

### D4-07 — Gọi Lại `_frame_airtime_v67` Sau Khi Đã Đặt `ST_IDLE` Làm Hỏng SINR Của `ST_TX_ACK`
- **Mức độ**: **MEDIUM** | **Trạng thái**: `CONSENSUS_CONFIRMED` | **Đợt triển khai**: **P2**
- **Vị trí**: `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:119, 175`
- **Nguyên nhân gốc**: Dòng 78 đã tính đúng `finished_us = _frame_airtime_v67(s, dims, e, tx)` trước khi dòng 105 đặt `s.state[e, tx] = wp.int8(ST_IDLE)`. Dòng 119 (và 175) gọi lại `_frame_airtime_v67` khi state đã là `ST_IDLE`, khiến nhánh `ST_TX_ACK` bị bỏ qua và trả về 328–2216 µs thay vì 120 µs (`TX_MAC_ACK_US`), thổi phồng SINR gấp 2.7×–18.5×.
- **Bằng chứng**: `event_finish_v383.py:78, 105, 119, 175`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE** — cả hai giống hệt nhau 100%.
- **Giải pháp tối ưu đề xuất**:

```python
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py
@@ -118,2 +118,2 @@
                 if dims.route_mode == 2:
-                    sinr = _source_frame_sinr_v319(s,dims,e,tx,rx,0,_frame_airtime_v67(s,dims,e,tx),noise_w)
+                    sinr = _source_frame_sinr_v319(s, dims, e, tx, rx, 0, finished_us, noise_w)
@@ -174,2 +174,2 @@
             if dims.route_mode == 2:
-                sinr = _source_frame_sinr_v319(s,dims,e,tx,rx,0,_frame_airtime_v67(s,dims,e,tx),noise_w)
+                sinr = _source_frame_sinr_v319(s, dims, e, tx, rx, 0, finished_us, noise_w)
```
- **Kiểm thử xác minh**: Gọi trực tiếp `_finish_tx_v67` ở `route_mode == 2`, `state[0, tx] == ST_TX_ACK`, `active_slot[0, tx] == -1` với mức phơi nhiễu sao cho SINR trượt ở `120 µs` nhưng sẽ đậu giả ở `328 µs`. Xác nhận `stats_mac_ack == 0`.

---

### D4-08 — Direct PHY ACK Ngắt Listener Nhưng Bỏ Qua `source_listen_poll_due` (1 µs) & `wait_idle_channel` (20 µs)
- **Mức độ**: **MEDIUM** | **Trạng thái**: `ADJUDICATOR_CONFIRMED` | **Đợt triển khai**: **P0**
- **Vị trí**: `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:261-265, 304-319`
- **Nguyên nhân gốc**: Với DATA/HELLO ở `route_mode == 2`, `mac_v67.py:255-262` đặt `source_listen_poll_due[e, rx] = s.now[e] + 1`, để tại `t + 1` đóng băng backoff và vào chu kỳ `wait_idle_channel` 20 µs. Ngược lại, `_v316_start_source_direct_ack` cưỡng ép về `ST_IDLE` ngay tại `t_min` mà không đặt `source_listen_poll_due`, giúp listener bỏ qua hoàn toàn cơ chế thăm dò 20 µs của UavNetSim (`csma_ca.py:188-209`).
- **Bằng chứng**: `event_queue_v383.py:310-318` không ghi vào `s.source_listen_poll_due`.
- **Đối chiếu Fix A vs Fix B**: **Khác biệt kỹ thuật quan trọng — Chọn Fix B**. Fix A đóng băng ngay tại `t_min` và đặt trực tiếp `wait_idle_channel` ở `t_min + 20 µs`. Fix B (đã xác minh đối chiếu trực tiếp với `mac_v67.py:255-262`) đặt đúng `source_listen_poll_due[e, listener] = s.now[e] + 1` kèm kiểm tra `same_slot` theo `ready_mask`, thống nhất 100% ngữ nghĩa ngắt kênh giữa DATA, HELLO và Direct PHY ACK.
- **Giải pháp tối ưu đề xuất**:

```python
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py
@@ -261,5 +261,6 @@
     @wp.func
     def _v316_start_source_direct_ack(
         s: NetworkBuffersV67, dims: SimDimsV67, e: int, tx: int, ack_slot: int,
         tx_p: float, cca_th: float, noise_w: float, snr_th: float,
+        ready_mask: wp.uint32,
     ):
@@ -307,13 +308,24 @@
         for listener in range(dims.n_radio):
             if listener == tx or s.radio_alive[e, listener] == wp.uint8(0):
                 continue
+            if (ready_mask & (wp.uint32(1) << wp.uint32(listener))) != wp.uint32(0):
+                continue
             rst = int(s.state[e, listener])
             if (rst == ST_DIFS or rst == ST_BACKOFF) and _busy_v67(
                 s, dims, e, listener, tx_p, cca_th
             ) != 0:
-                if rst == ST_BACKOFF:
-                    rem = s.deadline[e, listener] - s.now[e]
-                    s.backoff_rem[e, listener] = rem if rem > 0 else 0
-                    s.frozen[e, listener] = wp.uint8(1)
-                s.state[e, listener] = wp.int8(ST_IDLE)
-                s.deadline[e, listener] = NEVER_US
+                if dims.route_mode == 2:
+                    # D4-08: Khớp mac_v67.py:255-262 & UavNetSim CsmaCa.listen():
+                    # lập lịch poll 1us -> đóng băng và vào wait_idle_channel 20us ở Barrier 2.
+                    due = s.now[e] + 1
+                    if due < s.source_listen_poll_due[e, listener]:
+                        s.source_listen_poll_due[e, listener] = due
+                else:
+                    if rst == ST_BACKOFF:
+                        rem = s.deadline[e, listener] - s.now[e]
+                        s.backoff_rem[e, listener] = rem if rem > 0 else 0
+                        s.frozen[e, listener] = wp.uint8(1)
+                    s.state[e, listener] = wp.int8(ST_IDLE)
+                    s.deadline[e, listener] = NEVER_US
```
- **Kiểm thử xác minh**: Radio 2 đang ở `ST_BACKOFF` khi radio 1 bắt đầu direct PHY ACK dài 120 µs tại `t = 1000 µs`. Xác nhận `source_listen_poll_due[0, 2] == 1001`, đóng băng tại `1001`, `wait_idle_channel` thăm dò tại `1021, 1041, ..., 1121 µs` và chỉ vào lại DIFS tại `1121 µs`.

---

### D4-09 — Rút Lại Backoff Khi Bị Ngắt DIFS & Rò Rỉ Backoff Đóng Băng Sang Khung Khác
- **Mức độ**: **MEDIUM** | **Trạng thái**: `ADJUDICATOR_CONFIRMED` | **Đợt triển khai**: **P1**
- **Vị trí**: `gpu/layout_v67.py:150`, `gpu/kernels/reset_v67.py:184`, `gpu/kernels/event_queue_v383.py:85-115, 186-225, 383`, `gpu/kernels/event_finish_v383.py:145`, `gpu/kernels/events_v67.py:78-106`
- **Nguyên nhân gốc**: (1) UavNetSim (`csma_ca.py:70-71, 148-154`) rút backoff 1 lần trước DIFS và giữ nguyên nếu bị ngắt trong DIFS; Warp trì hoãn rút `_rand_slot_v67` tới cuối DIFS nên mỗi lần ngắt DIFS lại rút mới. (2) Ở lần thử đầu (`retries == 0`), `active_slot == -1` trong suốt `ST_DIFS`/`ST_BACKOFF`, nên khi khung đầu hàng đợi hết hạn hoặc bị `PKT_E2E_ACK`/HELLO chen ngang, `frozen`/`backoff_rem` bị rò rỉ sang khung khác.
- **Bằng chứng**: `events_v67.py:103` đọc `s.frozen[e, r]` mà không xác thực định danh khung; `event_queue_v383.py:85` chỉ xóa `frozen` nếu `phys == active_slot`.
- **Đối chiếu Fix A vs Fix B**: **Khác biệt kiến trúc quan trọng — Chọn Fix B**. Fix A gán `s.active_slot[e, r] = target_slot` từ lúc vào DIFS nhưng dễ bị trùng chỉ số vật lý `phys` khi slot cũ bị đẩy ra và slot mới tái sử dụng đúng `phys`, đồng thời làm thay đổi thứ tự gọi RNG ở `route_mode == 0`. Đã kiểm tra `grep backoff_rem` trên toàn bộ `src/` và `tests/`: không nơi nào ràng buộc cứng `shape == (envs, r_n)`. Do đó phương án mở rộng `backoff_rem` thành `(2 * r_n,)` lưu `backoff_owner_pid` tại `r + dims.n_radio` của Fix B vừa không thêm `wp.array` descriptor mới, vừa chống trùng slot vật lý tuyệt đối, vừa bảo toàn nguyên vẹn thứ tự RNG của legacy `route_mode == 0`.
- **Giải pháp tối ưu đề xuất**:
  1. `gpu/layout_v67.py:150`: đổi `"backoff_rem": ((r_n,), np.int32)` thành `"backoff_rem": ((2 * r_n,), np.int32)` (`[0:R]` là `backoff_rem_us`, `[R:2R]` là `owner_pid`: `0` = none, `-1` = legacy HELLO, `>0` = packet PID).
  2. Reset cả `s.backoff_rem[e, r] = 0` và `s.backoff_rem[e, r + dims.n_radio] = 0` tại `reset_v67.py:184`, `event_finish_v383.py:145`, `event_queue_v383.py:89, 115, 383`, và `event_phases_v395.py`.
  3. Trong `event_queue_v383.py`: thêm helper `_candidate_owner_pid_v395` / `_candidate_exponent_v395` và cập nhật `_arm_idle_v67`:

```python
        if has_work != 0 and _busy_v67(s, dims, e, r, tx_p, cca_th) == 0:
            s.state[e, r] = wp.int8(ST_DIFS)
            owner_pid = _candidate_owner_pid_v395(s, dims, e, r, t)
            same_owner = (
                s.frozen[e, r] != wp.uint8(0)
                and s.backoff_rem[e, r + dims.n_radio] == owner_pid
                and owner_pid != 0
            )
            feed_delay = int(0)
            if dims.route_mode == 2 and int(s.retries[e, r]) == 0 and not same_owner:
                phase = int(s.dsdv_feed_poll_phase[e, r])
                feed_delay = (phase - (t % DSDV_FEED_POLL_US) + DSDV_FEED_POLL_US) % DSDV_FEED_POLL_US
                if feed_delay == 0:
                    feed_delay = DSDV_FEED_POLL_US
            if dims.route_mode == 2 and owner_pid != 0 and not same_owner:
                exp_v = _candidate_exponent_v395(s, dims, e, r, t)
                if s.overflow[e] != wp.uint8(0):
                    s.state[e, r] = wp.int8(ST_IDLE)
                    return
                s.backoff_rem[e, r] = _rand_slot_v67(s, dims, e, r, exp_v) * dims.slot_us
                s.backoff_rem[e, r + dims.n_radio] = owner_pid
                s.frozen[e, r] = wp.uint8(1)
            elif not same_owner:
                s.frozen[e, r] = wp.uint8(0)
                s.backoff_rem[e, r] = 0
                s.backoff_rem[e, r + dims.n_radio] = 0
            s.deadline[e, r] = t + feed_delay + dims.difs_us
```
  4. Trong `_prepare_starts_v93` (`events_v67.py:78-106`): khi `ST_DIFS` kết thúc tại `t`, tính `owner_pid`, chỉ dùng lại `s.backoff_rem[e, r]` khi `s.frozen[e, r] != 0 and s.backoff_rem[e, r + dims.n_radio] == owner_pid and owner_pid != 0`; gán `s.backoff_rem[e, r + dims.n_radio] = owner_pid`, `s.frozen[e, r] = wp.uint8(0)`, chuyển `ST_BACKOFF`.
- **Kiểm thử xác minh**: (a) Ở `route_mode == 2`, đưa radio 0 vào `ST_DIFS`, ghi lại `backoff_rem[0, 0]` và `rng[0, 0]`, ngắt DIFS bằng láng giềng phát, để kênh rảnh lại và xác nhận `rng[0, 0]` không thay đổi, `ST_BACKOFF` dùng đúng `backoff_rem` cũ và không cộng lại `feed_delay`. (b) Đóng băng backoff trên gói DATA A (`active_slot == -1`), cho A hết hạn hoặc chèn `PKT_E2E_ACK` B ưu tiên cao hơn; xác nhận B rút backoff mới.

---

### D4-10 — Hằng Số Cứng 6 UAV / 7 Radio Làm Hỏng Quy Mô Đàn Khác 6 (`n_uav != 6`)
- **Mức độ**: **MEDIUM** | **Trạng thái**: `CONSENSUS_CONFIRMED` | **Đợt triển khai**: **P3**
- **Vị trí**: `gpu/kernels/mission_v89_hello_peer.py:13-75`, `gpu/mission_v79.py:334-390`, `gpu/kernels/dest_v341.py:31-92`, `communication/neighbor_hello_v377.py:40-64`
- **Nguyên nhân gốc**: `mission_v89_hello_peer.py` viết cứng `if tx < 6:`, `for peer in range(6):`; `mission_v79.py` launch cứng `(self.envs, 7)` và `(self.envs, 6)`; `dest_v341.py` viết cứng `range(6)` và `code == 7`; `neighbor_hello_v377.py` từ chối `sender_id > 6` dù định dạng wire `!BBH` chứa được `0..255`.
- **Bằng chứng**: `runtime_v67.py:167` cho phép `1 <= num_uavs <= 30`, nhưng UAV có chỉ số `>= 6` bị gán vận tốc 0 và mất quan sát peer.
- **Đối chiếu Fix A vs Fix B**: Đồng thuận hoàn toàn về logic (dùng `wp.uint32(0)` cho bitmask `used`, giữ `for rank in range(5):` cho độ rộng cố định của `obs_schema_v2`). **Chọn Fix B**: truyền nhất quán struct `dims: SimDimsV67` thay vì số nguyên rời `n_uav: int`.
- **Giải pháp tối ưu đề xuất**:
  - `mission_v89_hello_peer.py`: thêm tham số `dims: SimDimsV67` vào `_capture_hello_offer_v89_lane`, `capture_hello_offer_v89`, `capture_hello_offer_v89_unfailed`, `observe_hello_peers_v89`; thay `tx < 6` → `tx < dims.n_uav`, `used = wp.uint32(0)`, `for peer in range(dims.n_uav):`, phép dịch bit dùng `wp.uint32(1) << wp.uint32(peer)`.
  - `mission_v79.py:334-343, 385-390`: launch với `dim=(self.envs, self.network.dims.n_radio)` và `dim=(self.envs, self.network.dims.n_uav)` kèm `self.network.dims`.
  - `dest_v341.py`: thay `range(6)` → `range(d.n_uav)`, `7` → `d.n_uav + 1`, thêm `d: SimDimsV67` vào `validate_recipient8_v341`.
  - `neighbor_hello_v377.py`: thêm tham số tùy chọn `max_radio_id: int = 255` (kiểm tra `0 <= max_radio_id <= 255`) cho cả `encode_` và `decode_`.
- **Kiểm thử xác minh**: Khởi tạo `WarpCompressedRadioNetworkV67(num_envs=2, num_uavs=4)` và `num_uavs=8`, chạy toàn bộ kernel trên và codec với `sender_id=8`. Xác nhận UAV 6, 7 có vận tốc khác 0, xuất hiện trong peer obs và không có lỗi OOB trên CPU & CUDA.

---

### D4-11 — Lệch Pha TTL Telemetry Láng Giềng Neighbor82 / V89 (TX-Start / Create-Time vs RX-End)
- **Mức độ**: **MEDIUM** | **Trạng thái**: `ADJUDICATOR_CONFIRMED` | **Đợt triển khai**: **P2**
- **Vị trí**: `gpu/kernels/routing_v312.py:222, 293`, `gpu/kernels/mac_delivery_v383.py:56, 65`, `communication/delivery.py:29`
- **Nguyên nhân gốc**: Bảng định tuyến tính `route_expiry = t_rx_end + ROUTE_TTL_US`, trong khi `hello_rx_at_us` lưu `t_tx_start` (Warp) hoặc `pkt.create_us` (CPU). Trong cửa sổ `[t_tx_start + ROUTE_TTL_US, t_rx_end + ROUTE_TTL_US)` (328 µs ở Neighbor82; nhiều ms ở CPU), tuyến vẫn sống nhưng `observe_hello_peers_v89` và `mask_recipient8_v341` báo peer đã mất.
- **Bằng chứng**: `routing_v312.py:288` dùng `s.now[e] + ROUTE_TTL_US` trong khi dòng `293` lưu `s.hello_active_at_us[e, tx]`; `delivery.py:24` dùng `self.sim_time_us` trong khi dòng `29` dùng `pkt.create_us`.
- **Đối chiếu Fix A vs Fix B**: **Khác biệt kỹ thuật quyết định — Chọn Fix B**. Fix A giữ `hello_rx_at_us = t_tx_start` và đổi `observe_hello_peers_v89` sang kiểm tra `route_expiry[e, u, peer] > now`. Tuy nhiên trong DSDV/legacy, `route_expiry` có thể được làm mới bởi **tuyến 2-hop** qua trung gian, dẫn đến lỗi **hồi sinh pose 1-hop cũ rích** trong quan sát của actor! Fix B neo `hello_rx_at_us = s.now[e]` (RX-end) tại mọi điểm giải mã HELLO — triệt tiêu hoàn toàn lệch pha trên cả Neighbor82, DSDV, Greedy và CPU mà không bao giờ hồi sinh pose 2-hop (chênh lệch chuẩn hóa tuổi pose tối đa chỉ `328 / 2_000_000 = 0.000164`).
- **Giải pháp tối ưu đề xuất**:
  1. `routing_v312.py:222` (`_v312_receive_greedy`): `s.hello_rx_at_us[e, rx, tx] = now`
  2. `routing_v312.py:293` (`_v377_receive_neighbor_only`): `s.hello_rx_at_us[e, rx, tx] = s.now[e]`
  3. `mac_delivery_v383.py:56, 65` (`_handle_hello_v67`): `s.hello_rx_at_us[e, rx, tx] = s.now[e]`
  4. `communication/delivery.py:29`: `self.hello_rx_at_us[rx, prev_hop] = int(self.sim_time_us)`
  *(Vẫn giữ kiểm tra `s.hello_active_at_us[e, tx] >= 0` trước khi sao chép tọa độ/vận tốc để không chép pose chưa khởi tạo.)*
- **Kiểm thử xác minh**: Giải mã HELLO82 từ UAV 1 sang UAV 0 (`t_tx_start = 1000`, `t_rx_end = 1328`). Kiểm tra tại `now = 2_001_200 µs`: cả `route_expiry > now` lẫn `observe_hello_peers_v89` / `_peer_allowed_v341` đều báo sống; tại `now = 2_001_328 µs`: tất cả cùng hết hạn đồng thời. Xác nhận cập nhật tuyến 2-hop trong DSDV không làm sống lại pose 1-hop đã hết hạn.

---

### D4-12 — `compute_dirty_dest_v67` Bỏ Qua `_inflight_covers_v305`, Thổi Phồng `pdr_gcs_requested` Khi `W > 1`
- **Mức độ**: **MEDIUM** | **Trạng thái**: `ADJUDICATOR_CONFIRMED` | **Đợt triển khai**: **P2**
- **Vị trí**: `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:96-112`
- **Nguyên nhân gốc**: `_compute_dirty_dest_v67_lane` đánh dấu `dirty_dest = 1` ngay khi `ledger_gen > ack_origin_gen` mà không kiểm tra `_inflight_covers_v305`. Khi `W > 1` và mọi ô bẩn đã nằm trong gói pending đang bay, resolver tăng `pdr_gcs_requested` rồi `_inject_v67_lane` lọc hết (`cnt == 0`) và không tạo gói.
- **Bằng chứng**: `inject_v67.py:97-112` không gọi `_inflight_covers_v305`, trái ngược với dòng `263, 334`.
- **Đối chiếu Fix A vs Fix B**: Đồng thuận hoàn toàn. **Chọn Fix B** vì có thêm nhánh tắt `active == 0 or ...` giúp giảm chi phí về 0 khi cửa sổ rỗng hoặc `W == 1`.
- **Giải pháp tối ưu đề xuất**:

```python
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py
@@ -96,17 +96,21 @@
         found = wp.uint8(0)
         for cid in range(dims.num_cells):
-            if int(s.ledger_gen[e, u, u, cid]) > int(s.ack_origin_gen[e, u, dst, u * dims.num_cells + cid]):
-                found = wp.uint8(1)
-                break
+            g = int(s.ledger_gen[e, u, u, cid])
+            if g > int(s.ack_origin_gen[e, u, dst, u * dims.num_cells + cid]):
+                if active == 0 or _inflight_covers_v305(s, dims, e, u, dst, u, cid, g) == 0:
+                    found = wp.uint8(1)
+                    break
         if found == wp.uint8(0) and dims.enable_data_mule != 0:
             for org in range(dims.n_uav):
                 if org == u or org == dst:
                     continue
-                base = org * dims.num_cells
+                org_base = org * dims.num_cells
                 for cid in range(dims.num_cells):
-                    if int(s.ledger_gen[e, u, org, cid]) > int(s.ack_origin_gen[e, u, dst, base + cid]):
-                        found = wp.uint8(1)
-                        break
+                    g = int(s.ledger_gen[e, u, org, cid])
+                    if g > int(s.ack_origin_gen[e, u, dst, org_base + cid]):
+                        if active == 0 or _inflight_covers_v305(s, dims, e, u, dst, org, cid, g) == 0:
+                            found = wp.uint8(1)
+                            break
                 if found != wp.uint8(0):
                     break
         s.dirty_dest[e, u, dst] = found
```
- **Kiểm thử xác minh**: Cấu hình `window_per_destination = 2`, cảm biến 1 ô, chèn 1 gói tới GCS, gọi `compute_dirty_dest_v67`. Xác nhận `dirty_dest == 0` và `pdr_gcs_requested` không tăng; cảm biến thêm ô mới và xác nhận `dirty_dest == 1` và `pdr_gcs_requested == pdr_gcs_offered`.

---

### D4-13 — CPU `delivery.py:168` Đếm Dư `stats["e2e_ack_rx"]` Trước Khi Kiểm Tra `e2e_pending`
- **Mức độ**: **MEDIUM** | **Trạng thái**: `CONSENSUS_CONFIRMED` | **Đợt triển khai**: **P3**
- **Vị trí**: `research/zhang_xue/src/zhang_xue/communication/delivery.py:166-175`
- **Nguyên nhân gốc**: Dòng 168 tăng `self.stats["e2e_ack_rx"] += 1` trước khi kiểm tra `pending` tồn tại, đúng `app_src` và chưa hết hạn, làm lệch với bản Warp V326 (`mac_delivery_v383.py:225-238`).
- **Bằng chứng**: `delivery.py:168-172` vẫn tăng bộ đếm dù lập tức `return` ở dòng 172.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE** — giống hệt nhau 100%.
- **Giải pháp tối ưu đề xuất**:

```python
--- a/research/zhang_xue/src/zhang_xue/communication/delivery.py
+++ b/research/zhang_xue/src/zhang_xue/communication/delivery.py
@@ -166,8 +166,10 @@
             elif pkt.pkt_type == PKT_E2E_ACK:
-                self.stats["e2e_ack_rx"] += 1
                 pending = self.e2e_pending.get((rx, pkt.app_seq))
-                if pending is None or pending[0] != pkt.app_src:
+                exp_us = self.e2e_pending_expires_us.get((rx, pkt.app_seq), -1)
+                if pending is None or pending[0] != pkt.app_src or exp_us <= self.sim_time_us:
                     return
+                self.stats["e2e_ack_rx"] += 1
                 pend = self.e2e_pending.pop((rx, pkt.app_seq))
                 self.e2e_pending_expires_us.pop((rx, pkt.app_seq), None)
```
- **Kiểm thử xác minh**: Gửi E2E ACK lạc (`app_seq` không tồn tại), sai `app_src` và đã hết hạn tới `SevenRadioCsmaCaNetwork._handle_rx_frame`; xác nhận `stats["e2e_ack_rx"] == 0`.

---

### D4-14 — Lỗi Phân Loại TTL-Drop, Vượt `queue_cap`, Reset Retry, Rò Rỉ `rx_locked_tx` & Coalescing Trên CPU Reference
- **Mức độ**: **MEDIUM** | **Trạng thái**: `CONSENSUS_CONFIRMED` / `ADJUDICATOR_CONFIRMED` | **Đợt triển khai**: **P3**
- **Vị trí**: `communication/common.py:299`, `communication/scheduler.py:80, 232-258`, `communication/lifecycle.py:224-236`, `communication/ledger.py:138-162`
- **Nguyên nhân gốc**: (1) `scheduler.py:232` tính gói hết TTL trong `ST_WAIT_ACK` vào `drop_retx` thay vì `drop_ttl`; (2) `scheduler.py:254-257` đẩy ngược gói vào đầu hàng đợi vượt `queue_cap` và reset `r.retx_cnt = 0`; (3) `lifecycle.py:224-236` không giải phóng `other.rx_locked_tx == radio_id` khi radio chết; (4) `ledger.py:138-162` bỏ sót `r.active_pkt` khi gom trùng lặp.
- **Bằng chứng**: Xác minh trực tiếp tại `scheduler.py:232-257`, `lifecycle.py:224-236`, `ledger.py:138-162`, và `common.py:329-335`.
- **Đối chiếu Fix A vs Fix B**: **Chọn Fix B** (đã xác minh trực tiếp `communication/common.py:329-335`!): Fix A viết sai tên thuộc tính `RadioState` (`other.rx_corrupt`, `other.rx_interf_w` không tồn tại trên dataclass — sẽ âm thầm tạo thuộc tính rác thay vì xóa `rx_corrupted` và `rx_max_interf_w`!). Fix B dùng chính xác toàn bộ tên trường thật và khớp thứ tự ưu tiên `drop_retx` khi chạm `max_retries` như Warp `events_v67.py:358`.
- **Giải pháp tối ưu đề xuất**:
  1. `communication/common.py:299`: thêm `retx_cnt: int = 0` vào `Packet`.
  2. `communication/scheduler.py:80`: đổi `r.retx_cnt = 0` thành `r.retx_cnt = r.active_pkt.retx_cnt`.
  3. `communication/scheduler.py:232-258`:
     - Khi `r.retx_cnt >= self.protocol.max_retries or expired`: nếu `expired and r.retx_cnt < self.protocol.max_retries` thì `self.stats["drop_ttl"] += 1`, ngược lại `self.stats["drop_retx"] += 1` và xóa tuyến qua `bad_nh`.
     - Khi mất tuyến (`nh < 0`): lưu `r.active_pkt.retx_cnt = r.retx_cnt`; nếu `len(r.queue) < self.queue_cap` thì `r.queue.appendleft(r.active_pkt)`, ngược lại `self.stats["drop_qfull"] += 1`.
  4. `communication/lifecycle.py:235`: thêm vòng giải phóng lock trên mọi radio còn sống:
```python
                for other in self.radios:
                    if other.rx_locked_tx == radio_id:
                        other.rx_locked_tx = -1
                        other.rx_locked_pkt = None
                        other.rx_locked_is_ack = False
                        other.rx_locked_pkt_id = -1
                        other.rx_corrupted = False
                        other.rx_sig_w = 0.0
                        other.rx_max_interf_w = 0.0
```
  5. `communication/ledger.py:138`: kiểm tra trùng `snapshot` với `r.active_pkt` (còn hạn, `PKT_DATA`, cùng `app_src`/`app_dst`) trước khi quét `r.queue`, cập nhật `e2e_pending` và trả về `r.active_pkt.pkt_id`.
- **Kiểm thử xác minh**: 4 unit test trên `SevenRadioCsmaCaNetwork`: (1) hết TTL trong `ST_WAIT_ACK` tăng `drop_ttl`; (2) mất tuyến khi hàng đợi đầy giữ `len(r.queue) == queue_cap`, tăng `drop_qfull`, còn chỗ thì giữ nguyên `retx_cnt`; (3) `set_radio_alive(tx, False)` xóa `other.rx_locked_tx == -1` và `other.rx_corrupted == False`; (4) `enqueue_app_data` trùng với `r.active_pkt` gom thành công.

---

### D4-15 — `_sum_interf_v67` Đọc Kênh Khung Chính Thay Vì Kênh Direct ACK Khi `rx_lock_direct_ack == 1`
- **Mức độ**: **LOW** | **Trạng thái**: `ADJUDICATOR_CONFIRMED` | **Đợt triển khai**: **P2**
- **Vị trí**: `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:49-66`
- **Nguyên nhân gốc**: Dòng 57 và 64 đều đọc kênh của `excl` tại `excl + 2 * dims.n_radio` ngay cả khi `rx_lock_direct_ack[e, rx] == 1` (kênh direct ACK nằm ở `excl + 3 * dims.n_radio`).
- **Bằng chứng**: `mac_v67.py:57, 64` đã rẽ nhánh loại trừ bản thân theo `rx_lock_direct_ack` nhưng quên chuyển offset kênh.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE** — giống hệt nhau 100%.
- **Giải pháp tối ưu đề xuất**:

```python
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py
@@ -49,2 +49,4 @@
         tot = float(0.0)
+        excl_ch_slot = 3 if s.rx_lock_direct_ack[e, rx] == wp.uint8(1) else 2
+        excl_ch = int(s.dsdv_purge_due[e, excl + excl_ch_slot * dims.n_radio])
         for o in range(dims.n_radio):
```
*(Thay `int(s.dsdv_purge_due[e, excl + 2*dims.n_radio])` tại dòng 57 và 64 bằng `excl_ch`.)*
- **Kiểm thử xác minh**: Gọi `_sum_interf_v67` với `source_multichannel=1`, `rx_lock_direct_ack=1`, kênh chính `excl = 1`, kênh direct ACK `excl = 6`, nguồn nhiễu trên kênh `6` và kênh `1`; xác nhận chỉ cộng nguồn trên kênh `6`.

---

### D4-16 — `_source_overlap_energy_v384` Trừ `ack_tx_w_v383` Thay Vì `ack_sidecar_w_v392` Trong Mảng Chẩn Đoán `rx_interf_energy`
- **Mức độ**: **LOW** | **Trạng thái**: `ADJUDICATOR_CONFIRMED` | **Đợt triển khai**: **P2**
- **Vị trí**: `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:130`
- **Nguyên nhân gốc**: Dòng 94 cộng `ack_sidecar_w_v392(...) * gain` vào `p_ch*`, nhưng dòng 130 lại trừ `ack_tx_w_v383(dims, tx_p) * gain`, gây sai số tự nhiễu trong mảng chẩn đoán `rx_interf_energy` khi bật V392 ACK power control (SINR thật đọc `rx_rf_exposure_v383` không bị ảnh hưởng).
- **Bằng chứng**: `source_overlap_v383.py:94` vs `130`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE** — giống hệt nhau 100%.
- **Giải pháp tối ưu đề xuất**:

```python
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
@@ -130,1 +130,1 @@
-                    interference=wp.max(0.0,aggregate-ack_tx_w_v383(dims,tx_p)*s.gain[e,target,rx])
+                    interference=wp.max(0.0,aggregate-ack_sidecar_w_v392(s,dims,e,target,k,tx_p)*s.gain[e,target,rx])
```
- **Kiểm thử xác minh**: Bật `ack_power_control_v392=1` với `direct_ack_power_v392 = 0.25 W != tx_p`, không có nguồn nhiễu khác; xác nhận `rx_interf_energy` của direct ACK bằng `0.0` (sai số `<= 1e-12`).

---

### D4-17 — Nguy Cơ OOB Modulo Có Dấu Ở Vòng PDR Legacy (`pdr_v251.py`) & Tràn Vòng Giao Muộn
- **Mức độ**: **LOW** | **Trạng thái**: `ADJUDICATOR_CONFIRMED` | **Đợt triển khai**: **P2**
- **Vị trí**: `gpu/kernels/pdr_v251.py:14-37, 72-74`, `gpu/runtime_v67.py:90, 131-132`
- **Nguyên nhân gốc**: (1) `(born / PDR_BUCKET_US) % PDR_RING_V67` dùng modulo kiểu C có dấu trong Warp, tạo chỉ số âm (OOB) nếu `born = expiry - PKT_TTL_US < 0`; (2) `runtime_v67.py` cho phép cấu hình sai `routing_profile="dsdv"` với `pdr_cohort_v308_optin=False`, làm vòng 11 bucket bị báo `pdr_invalid = 1` khi gói giao muộn vượt 11 s.
- **Bằng chứng**: `pdr_v251.py:32, 73` và `runtime_v67.py:90, 131-132`.
- **Đối chiếu Fix A vs Fix B**: **Khác biệt quan trọng — Chọn Fix B**. Fix A giữ nguyên mặc định `pdr_cohort_v308_optin=False` rồi ném `ValueError` khi `routing_profile in ("dsdv", "neighbor82")`, làm vỡ toàn bộ caller/test hiện hữu gọi `WarpCompressedRadioNetworkV67(..., routing_profile="dsdv")` không truyền cờ này! Fix B đổi mặc định thành `pdr_cohort_v308_optin: bool | None = None` (tự động `True` cho `dsdv`/`neighbor82`, chỉ ném `ValueError` khi người dùng cố tình truyền `False`) và dùng helper `_legacy_bucket_v395(born)` với modulo Euclid an toàn.
- **Giải pháp tối ưu đề xuất**:

```python
# 1. Trong research/zhang_xue/src/zhang_xue/gpu/kernels/pdr_v251.py
    @wp.func
    def _legacy_bucket_v395(born: int) -> int:
        q = born // PDR_BUCKET_US
        return ((q % PDR_RING_V67) + PDR_RING_V67) % PDR_RING_V67
```
*(Thay `(born / PDR_BUCKET_US) % PDR_RING_V67` tại dòng 32 và 73 bằng `_legacy_bucket_v395(born)`.)*
```python
# 2. Trong research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py:90, 131-132
        if pdr_cohort_v308_optin is None:
            pdr_cohort_v308_optin = routing_profile in ("dsdv", "neighbor82")
        elif type(pdr_cohort_v308_optin) is not bool:
            raise ValueError("pdr_cohort_v308_optin must be bool or None")
        elif routing_profile in ("dsdv", "neighbor82") and not pdr_cohort_v308_optin:
            raise ValueError("routing_profile='dsdv'/'neighbor82' requires pdr_cohort_v308_optin=True")
```
- **Kiểm thử xác minh**: (1) Gọi `pdr_register_admitted_v384` + `pdr_receive_v251` với `expiry = 5_000_000 < PKT_TTL_US` (`born < 0`) trên CPU & CUDA: không crash OOB và `pdr_gcs_received == 1`. (2) `WarpCompressedRadioNetworkV67(1, routing_profile="dsdv")` tự bật cohort (`== 1`), còn truyền tường minh `pdr_cohort_v308_optin=False` ném `ValueError`.

---

### D4-18 — Tăng Dư `next_pid` Khi Relay `PKT_DATA` Trong `route_mode == 2`
- **Mức độ**: **LOW** | **Trạng thái**: `ADJUDICATOR_CONFIRMED` | **Đợt triển khai**: **P2**
- **Vị trí**: `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:247-260`
- **Nguyên nhân gốc**: Dòng 249 giữ nguyên `s.q_pid[e, tx, slot]` khi relay `PKT_DATA` ở `route_mode == 2` (không tiêu thụ `s.next_pid[e]`), nhưng dòng 259 vẫn tăng `s.next_pid[e]` vô điều kiện.
- **Bằng chứng**: `event_finish_v383.py:249` vs `259`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE** — giống hệt nhau 100%.
- **Giải pháp tối ưu đề xuất**:

```python
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py
@@ -247,14 +247,16 @@
+                            preserve_pid = dims.route_mode == 2 and ptype == PKT_DATA
                             ns = _qpush_v67(
                                 s, dims, e, rx, ptype,
-                                (s.q_pid[e,tx,slot] if dims.route_mode == 2 and ptype == PKT_DATA else s.next_pid[e]),
+                                (s.q_pid[e, tx, slot] if preserve_pid else s.next_pid[e]),
                                 src, dst, seq, s.q_expiry[e, tx, slot],
                                 (vis | (wp.uint32(1) << wp.uint32(rx))) & dims.node_mask_all,
                                 hops, ent,
                             )
                             if ns >= 0:
                                 s.q_expiry[e, rx, ns + 2 * dims.q_cap] = s.q_expiry[e, tx, slot + 2 * dims.q_cap]
                                 if dims.route_mode != 0 and ptype == PKT_DATA:
                                     s.q_upstream_ttl[e, rx, ns] = s.q_upstream_ttl[e, tx, slot]
-                                s.next_pid[e] = s.next_pid[e] + 1
+                                if not preserve_pid:
+                                    s.next_pid[e] = s.next_pid[e] + 1
```
- **Kiểm thử xác minh**: Relay `PKT_DATA` qua 2 chặng ở `route_mode == 2`, xác nhận `next_pid[0]` không đổi còn `q_pid` được bảo toàn.

---

### D4-19 — Tính Dở Carry-Airtime Khi Overflow Giữa Bước & `step_v316_masked_chunk` Thiếu Ngân Sách Sự Kiện Toàn Cục
- **Mức độ**: **LOW** | **Trạng thái**: `ADJUDICATOR_CONFIRMED` | **Đợt triển khai**: **P0**
- **Vị trí**: `gpu/kernels/events_v67.py:416-438`, `gpu/kernels/events_v316_chunk.py:13-25`
- **Nguyên nhân gốc**: Khi `completed == 0`, `events_v67.py:422-437` vẫn cộng carry-airtime cắt cụt cho môi trường đã tràn ngân sách; riêng kernel thử nghiệm `step_v316_masked_chunk` (hiện chưa có caller) không nhận `clear_accumulators` và `event_budget_start`.
- **Bằng chứng**: `events_v67.py:416-438` và `events_v316_chunk.py:14-24`.
- **Đối chiếu Fix A vs Fix B**: Đồng thuận hoàn toàn. **Chọn Fix B** vì tách helper `_clear_step_accumulators_v395(s, dims, e)` dùng chung giữa `step_v67_unfailed` và `step_v316_masked_chunk` (không lặp code).
- **Giải pháp tối ưu đề xuất**:

```python
# 1. Cuối _step_v67_lane trong events_v67.py:416-438
        if completed == 0 or s.overflow[e] != wp.uint8(0):
            if s.overflow[e] == wp.uint8(0):
                s.overflow[e] = wp.uint8(1)
            s.event_count[e] = s.event_count[e] + ev
            return
```
```python
# 2. Trong events_v316_chunk.py:13-25 (thêm clear_accumulators và event_budget_start)
        if clear_accumulators != 0:
            _clear_step_accumulators_v395(s, dims, e)
        used = s.event_count[e] - event_budget_start[e]
        if used < 0 or used > max_ev:
            s.overflow[e] = wp.uint8(1)
            return
        _step_v67_lane(e, s, dims, dur_us, max_ev - used, tx_p, cca_th, noise_w, snr_th)
```
- **Kiểm thử xác minh**: Ép `max_ev = 1` khi radio 0 đang ở `ST_TX`, xác nhận `overflow[0] == 1` và không cộng thêm carry-airtime cắt cụt; chạy `step_v316_masked_chunk` qua 2 slice với cùng `event_budget_start` và xác nhận tổng `event_count - event_budget_start <= max_ev`.

---

### D4-20 — Lỗi Pop Sai Hàng Đợi, CCA Đơn Nguồn & Hằng 7-Radio Trong Module Legacy `gpu/mac_functions.py`
- **Mức độ**: **LOW** | **Trạng thái**: `ADJUDICATOR_CONFIRMED` | **Đợt triển khai**: **P3**
- **Vị trí**: `research/zhang_xue/src/zhang_xue/gpu/mac_functions.py:16-30, 131-143, 333-342`
- **Nguyên nhân gốc**: Module legacy (`compat/warp_mac.py`) kiểm tra CCA theo từng TX đơn lẻ (`sig >= cca`) thay vì tổng công suất nhiễu, `_finish` pop `q_head` thay vì `active_slot`, và viết cứng hằng `7`/`6`/`400`.
- **Bằng chứng**: `mac_functions.py:16-22, 134, 336`.
- **Đối chiếu Fix A vs Fix B**: Đồng thuận gốc. **Chọn Fix B** vì đồng thời thay hằng số cứng bằng `N_RADIO`/`N_UAV`/`CELLS` từ `.state` và đóng gói `_qpop_slot` sạch sẽ.
- **Giải pháp tối ưu đề xuất**:
  - Sửa `_busy` cộng tổng `tx_power * s.gain[e, m, r]` trên `range(N_RADIO)` rồi so với `cca`; trong `_start` (`134`) đổi `if sig >= cca:` (cho nhánh ngắt `DIFS`/`BACKOFF`) thành `if _busy(s, e, m, tx_power, cca):`.
  - Thêm `_qpop_slot(s, e, r, target_slot)` tìm đúng `active_slot`, đẩy lên `q_head` bằng `_promote_queued_slot` nếu `offset > 0` rồi gọi `_qpop`, thay cho `_qpop(s, e, rx)` tại dòng `336`.
  - Thay `7`/`6`/`400` bằng `N_RADIO`/`N_UAV`/`CELLS` và gắn ghi chú `DEPRECATED` ở đầu file.
- **Kiểm thử xác minh**: Unit test `compat/warp_mac`: (a) 2 TX yếu (`0.6 * cca` mỗi TX) làm `_busy == True` và ngắt listener trong `_start`; (b) ACK kết thúc khi `active_slot != q_head` xóa đúng `active_slot`.

---

## 3. Cổng Xác Minh Toàn Cục (Master Verification Gates)

1. **Cổng đồng nhất CPU ↔ CUDA**: Chạy toàn bộ test mới trên cả `device="cpu"` và `device="cuda"` — yêu cầu khớp tuyệt đối mọi số nguyên (`event_count`, `overflow`, `tx_airtime`, `stats_*`, `pdr_*`) và sai số `<= 1e-6` (FP32) cho `rx_rf_exposure_v383` và `obs`.
2. **Cổng bất biến hoán vị (`D4-02`)**: Hoán vị ngẫu nhiên ID UAV trong `route_mode == 2` (`dsdv` & `neighbor82`) dưới tải cao để đảm bảo không còn thiên lệch theo chỉ số radio.
3. **Cổng đối chiếu UavNetSim (`D4-04`, `D4-06`, `D4-08`, `D4-09`)**: Chạy bộ test so sánh vi phân với `third_party/UavNetSim` sau P0–P2.
4. **Cổng kiểm soát kích thước file (`<= 500` LOC)**: Chạy `wc -l` trên toàn bộ file chỉnh sửa/tạo mới trong `gpu/kernels/` và `communication/`.

---

## 4. Hướng Dẫn Quyết Định Cho 5 Mục `INTENTIONAL_DESIGN_OR_RESEARCH_TRADEOFF`

| Source ID | Vị trí | Quyết định khuyến nghị & Điều kiện đảo ngược |
|---|---|---|
| **`D4A-11`** | `event_queue_v383.py:211-224`, `event_finish_v383.py:297-311` | **Giữ nguyên (`feed_delay == 0 -> DSDV_FEED_POLL_US = 10 µs`)**. Mô phỏng chính xác `yield self.env.timeout(10)` ở đầu vòng `while True:` của `UavNetSim/entities/drone.py:328`. Lưu ý: dưới `D4-09`, phải có test khẳng định ngắt DIFS **không** cộng lại `feed_delay`. |
| **`D4A-14(3)`** | `reset_v67.py:32-36` | **Giữ nguyên (`s.now[e] > s.mission_epoch_us[e]`)**. Bắt buộc để lần reset khởi tạo tại `0 µs` không bị cộng nhầm thành 1 episode hoàn chỉnh. Không bao giờ đổi thành `>=`. |
| **`D4A-17(2)`** | `runtime_v67.py:89` | **Giữ mặc định `decouple_wait_ack=False`** để bảo toàn ABI baseline V67/V80. `route_mode == 2` dùng direct PHY ACK sidecar nên không bị chặn bởi `ST_WAIT_ACK`; chỉ bật `decouple_wait_ack=True` tường minh khi chạy thử nghiệm legacy/greedy muốn ACK không chặn. |
| **`D4B-10(1)`** | `events_v67.py:358-380, 389-411`, `mac_storage_v383.py:137-139` | **Giữ nguyên (Bất biến Z3-C04)**. Gói cạn retry (`q_upstream_ttl >= max_retx > 0`) có thể vẫn còn bản sao đã tới relay nhưng mất hop ACK; giữ `pdr_expiry_v308` hoạt động để không báo sai `pdr_invalid` khi bản sao đó tới GCS. Bản vá `D4-05` đã căn chỉnh `pending_valid` theo đúng bất biến này. |
| **`D4B-14(3)`** | `communication/scheduler.py:198-200` | **Giữ mặc định không jitter** trên `SevenRadioCsmaCaNetwork` để khớp chuẩn tham chiếu CPU V80 (`route_mode == 0, upstream_hello_jitter == False`). Chỉ thêm cờ opt-in `upstream_hello_jitter: bool = False` nếu sau này cần test đối chiếu DSDV trên CPU. |
