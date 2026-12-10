# BÁO CÁO KIỂM TOÁN ĐỘC LẬP V387 — DOMAIN Y3 (AGENT B)
**Phạm vi**: Kiểm toán độc lập phân hệ mạng V387 vs `third_party/UavNetSim/` (`UavNetSim-v1`, SHA `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`) — `inject_v67.py`, `mac_storage_v383.py`, `phy_v67.py`, `radio_energy_v383.py`, `events_v67.py`, `event_finish_v383.py`, `event_queue_v383.py`, `source_overlap_v383.py`, `mac_delivery_v383.py`, `rect_geometry_v234.py`, `mac_v67.py`, `routing_v312.py`, `runtime_v67.py`, `mission_v80.py`, `one_hop_energy_ledger_v386.py`, `one_hop_world_v365.py`.  
**Mã nguồn kiểm toán (READ-ONLY)**: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v387/V387_FULL_SOURCE_97_ISSUE_CPU_EVIDENCE_20261210/SOURCE`  
**Tính độc lập**: Kiểm toán hoàn toàn độc lập từ mã nguồn V387 và `third_party/UavNetSim/`; KHÔNG đọc `domainY3_agentA.md`.

---

## PHẦN 1: XÁC MINH CÁC BẢN VÁ V387 (`X3-C01`, `X3-C02`, `X3-C04`, `X1-C02`, `X4-C01`)

Đối chiếu `diff -rq` giữa V386 và V387 cho thấy trong toàn bộ phân hệ mạng lõi (`research/zhang_xue/src/zhang_xue/gpu/kernels/`), V387 **chỉ sửa đúng 3 file**: `mac_storage_v383.py` (`X3-C01`), `phy_v67.py` (`X3-C02`), và `inject_v67.py` (`X3-C04`). Toàn bộ các file lõi còn lại (`radio_energy_v383.py`, `events_v67.py`, `event_finish_v383.py`, `event_queue_v383.py`, `source_overlap_v383.py`, `mac_delivery_v383.py`, `mac_v67.py`, `routing_v312.py`, `reset_v67.py`, `runtime_v67.py`, `rect_geometry_v234.py`) **hoàn toàn không thay đổi** từ V386 sang V387.

| Bản vá V387 | File:Line V387 | Đánh giá độ kín | Chi tiết xác minh & Edge-case còn hở |
| :--- | :--- | :--- | :--- |
| **`X3-C01`** — Bảo vệ head khi evict `PKT_E2E_ACK` | `mac_storage_v383.py:76-102` | **`INCOMPLETE_V387_FIX`** | Đã cho phép evict tail DATA khi đang ở `ST_DIFS`/`ST_BACKOFF`/`ST_SIFS`, **nhưng bỏ sót hoàn toàn trạng thái `s.frozen[e, r] == 1` (khi đó `state == ST_IDLE`, `active_slot == -1`)** → evict nhầm gói head `p == 0` mà không xóa `frozen`/`backoff_rem`! Ngoài ra `test_v387_x3_c01_ack_no_starve.py:10-12` giả lập nhồi `PKT_DATA` vào GCS (bất khả thi trong chạy thật vì `inject_v67.py:365` chặn `u >= n_uav`); vẫn khóa theo `neighbor82_v377 != 0` thay vì `route_mode == 2`. Xem **`Y3-B-01`**. |
| **`X3-C02`** — Đối xứng kênh PHY mọi obstacle mode | `phy_v67.py:192-238` | **`FIXED_IN_V387` (Warp)** / `LOW` residual NumPy | Kernel Warp đã chuẩn hóa đầu mút theo tọa độ vật lý `(xi, yi, zi) <= (xj, yj, zj)` cho **tất cả 5 mode** (`0..4`, bao gồm `uavnetsim_a2a`) và truyền `(ax, ay, az, bx1, by1, bz1)` vào `_segment_hits_rect3d_height_v251` lẫn nhánh trụ tròn → **kín hoàn toàn trên Warp**. Còn sót nhỏ ở hàm tham chiếu `compute_channel_gain_numpy_v67` (`phy_v67.py:77-129`) chưa sắp xếp đầu mút theo tọa độ vật lý khi hoán vị chỉ số node. Xem **`Y3-B-18`**. |
| **`X3-C04`** — Data-Mule Top-K work-conserving | `inject_v67.py:485-503` (và `283-356`) | **`INCOMPLETE_V387_FIX`** | Đã vá đúng quota work-conserving (`own_eligible < k_entries - peer_quota` → nới `peer_quota`), và xác nhận `_pack_pending_entry_v276:270-274` đã có sẵn bộ lọc `ack_origin_gen` & `_inflight_covers_v305`. **Còn sót**: con trỏ xoay vòng tại dòng `294, 337, 343` vẫn dùng `int(s.now[e]) // 1000000` (giây nguyên) thay vì sequence gói tin (`s.next_seq[e]`), trái ngược trực tiếp với chính chú thích tại dòng `288`. Xem **`Y3-B-03`**. |
| **`X1-C02` & `X4-C01`** — Sổ cái năng lượng & `funded_idle_baseline_v386` | `one_hop_energy_ledger_v386.py:23-87` | **`INCOMPLETE_V387_FIX`** | Đã vá `ack_power_w <= 0` kế thừa `base_rf` và nhân `funded_fraction` vào `idle_exposure`, **nhưng** dòng `72-73` vẫn tính `non_tx_s = clamp(dt_s - tx_us * 1e-6, min=0.)` dựa trên `tx_us` cộng dồn (`main_us + ack_us`) thay vì `tx_union_s`, và tiếp tục thêm lát cắt hardcode `[:, :6]` mới tại dòng `74`. Xem **`Y3-B-02`**, **`Y3-B-13`**. |

*(Ghi nhận xác nhận đúng của V387: đối với `X3-C19` — giữ nguyên `pdr_seq_v308` khi gói DATA bị evict khỏi hàng đợi đầy — phán quyết của V387 là **đúng về mặt kế toán PDR**, vì gói DATA đã được nhận vào tầng mạng rồi bị rớt do nghẽn phải được tính là thất bại trong mẫu số PDR, không được xóa khỏi tập offered/admitted.)*

---

## PHẦN 2: DANH MỤC CHI TIẾT CÁC LỖI & SAI KHÁC TRÊN V387 (`Y3-B-01` – `Y3-B-20`)

### [Y3-B-01] Vá `X3-C01` (`mac_storage_v383.py:92-99`) bỏ sót trạng thái `frozen == 1` (`ST_IDLE`), làm evict nhầm gói head `p == 0` và rò rỉ `backoff_rem` sang gói khác
- **Severity**: `HIGH`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V387_Status**: `INCOMPLETE_V387_FIX`
- **Prior_V386_ID**: `X3-C01`
- **Bug_Class**: `CODE_BUG`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:78-102`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:247-252`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:262-267`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:312-317`
  - `tests/test_v387_x3_c01_ack_no_starve.py:10-12, 35-38`
- **Bằng chứng mã nguồn V387**:
```python
# events_v67.py:247-252 (tương tự ở mac_v67.py:262-267 và event_queue_v383.py:312-317)
if st_poll == ST_BACKOFF:
    rem = s.deadline[e,r] - t_min
    s.backoff_rem[e,r] = rem if rem > 0 else 0
    s.frozen[e,r] = wp.uint8(1)
s.state[e,r] = wp.int8(ST_IDLE)      # <-- KHI ĐÓNG BĂNG BACKOFF, STATE LÀ ST_IDLE!
s.deadline[e,r] = NEVER_US
```
```python
# mac_storage_v383.py:92-99 (Bản vá V387)
protects_head=(int(s.state[e,r])==ST_DIFS or
               int(s.state[e,r])==ST_BACKOFF or
               int(s.state[e,r])==ST_SIFS)
if (s.q_used[e, r, ph] != wp.uint8(0)
        and int(s.q_type[e, r, ph]) == PKT_DATA
        and ph != int(s.active_slot[e, r])
        and not (protects_head and p==0)):
```
- **Nguyên nhân gốc**:
  1. **Lỗ hổng `frozen == 1`**: Khi radio `r` đang ở `ST_BACKOFF` cho gói đầu hàng `p == 0` (lần phát đầu nên `active_slot == -1`) và một láng giềng phát gói DATA tới `r`, kênh trở nên bận nên `r` đóng băng backoff (`s.frozen[e, r] = 1`, `s.backoff_rem[e, r] = rem`) và **chuyển `s.state[e, r]` về `ST_IDLE`**. Ngay khi gói DATA của láng giềng kết thúc tại `r`, `_deliver_data_v67` gọi `_qpush_v67(..., PKT_E2E_ACK)`. Lúc này `s.state[e, r] == ST_IDLE` nên `protects_head == False`! Nếu `p == 0` là `PKT_DATA` duy nhất còn lại trong hàng đợi đầy (ví dụ `p=0` là DATA, `p=1..q_cap-1` là E2E ACK, hoặc `q_cap == 1`), `_qpush_v67` **evict luôn gói head `p == 0` mà không xóa `s.frozen[e, r]` và `s.backoff_rem[e, r]`**.
  2. **Test V387 đánh giá sai về GCS**: `test_v387_x3_c01_ack_no_starve.py:10-12` tự đẩy 2 gói `PKT_DATA` vào `radio=2` (GCS), trong khi ở mô phỏng thật `inject_v67.py:365` có `if u >= dims.n_uav: return` nên GCS không bao giờ có `PKT_DATA` để evict. Ngoài ra dòng `79` vẫn gate theo `dims.neighbor82_v377 != 0` thay vì `dims.route_mode == 2`.
- **Tác động & Phản ví dụ**:
  Trên đúng kịch bản `q_cap = 1` (hoặc `p=0` DATA + `p=1..q_cap-1` E2E ACK) với `state = ST_IDLE, frozen = 1, backoff_rem = 11, active_slot = -1`: `_qpush_v67(PKT_E2E_ACK)` trả về `slot >= 0`, xóa gói DATA đầu hàng và đẩy gói E2E ACK mới lên đầu hàng nhưng vẫn để `frozen = 1, backoff_rem = 11` (kế thừa bộ đếm backoff đóng băng từ gói đã bị hủy).

---

### [Y3-B-02] `radio_energy_v383.py:34-44` & `one_hop_energy_ledger_v386.py:72-73` vẫn trừ tổng cộng dồn `total_us = main_us + ack_us` vào `listen_s` / `non_tx_s` thay vì `tx_union_s`
- **Severity**: `HIGH`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V387_Status**: `OPEN_UNFIXED_FROM_V386` (và tiếp tục lặp lại trong bản vá V387 `X4-C01` tại `one_hop_energy_ledger_v386.py:72-73`)
- **Prior_V386_ID**: `X3-C03` (`V385-W4-C01`)
- **Bug_Class**: `CODE_BUG`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:25-45`
  - `scripts/gpu/one_hop_energy_ledger_v386.py:71-85`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:157-160`
  - `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:45-53`
  - Đối chiếu: `third_party/UavNetSim/phy/phy.py:10-15`, `third_party/UavNetSim/energy/energy_model.py:1-97`
- **Bằng chứng mã nguồn V387**:
```python
# radio_energy_v383.py:34-44 (V387 — không đổi so với V386)
        total_us = main_us + ack_us
        listen_s = wp.max(0.0, dt_s - float(total_us) * 1.0e-6)
        decoded_s = wp.min(listen_s, float(s.rx_decoded_airtime_us[e, u]) * 1.0e-6)
        idle_s = wp.max(0.0, listen_s - decoded_s)
        s.radio_listen_energy_j[e, u] += decoded_s * rx_w + idle_s * idle_w
```
```python
# scripts/gpu/one_hop_energy_ledger_v386.py:72-75 (V387 vừa sửa cho X4-C01)
    tx_us=wp.to_torch(n['tx_airtime']).detach().cpu()[:,:6].float()
    non_tx_s=torch.clamp(float(world.params.dt_s)-tx_us*1e-6,min=0.)
    decoded_us=wp.to_torch(n['rx_decoded_airtime_us']).detach().cpu()[:,:6].float()
    decoded_s=torch.minimum(non_tx_s,torch.clamp(decoded_us*1e-6,min=0.))
```
- **Nguyên nhân gốc**: `UavNetSim-v1` upstream không hề có mô hình `radio_listen_energy`. Khi Mode-2 cho phép Direct PHY ACK sidecar phát chồng lấn với Main TX, `tx_airtime` (tức `main_us + ack_us`) là tổng cộng dồn chứ không phải hợp khoảng thời gian (`tx_union_s`). Cả kernel `radio_energy_v383.py` lẫn hàm `funded_idle_baseline_v386` (vừa được V387 sửa cho `X4-C01`) đều trừ `tx_us` cộng dồn khỏi `dt_s`, làm trừ trùng phần chồng lấn và cắt xén `decoded_s`. Ngoài ra `steady_full_step_reserve_j` (`rotary_energy.py:45-53`) vẫn không dự trữ phần PA sidecar cộng dồn và `radio_listen_energy`.
- **Tác động & Phản ví dụ**: Nếu trong `dt_s = 1.0 s`, Main TX chạy `0.6 s` và PHY ACK sidecar chạy song song `0.5 s` (chồng lấn hoàn toàn trong `0.6 s`, thực tế radio rảnh `0.4 s` và giải mã `0.3 s` gói đến), cả `listen_s` lẫn `non_tx_s` bị kẹp về **`0.0 s`**, làm mất 100% năng lượng RX/idle và sai lệch trực tiếp khoản hoàn trừ `funded_idle_baseline_v386`.

---

### [Y3-B-03] `_pack_mule_tier_topk_v384` (`inject_v67.py:294, 337, 343`) vẫn xoay con trỏ theo giây nguyên `now // 1_000_000`, mâu thuẫn với chú thích dòng `288`
- **Severity**: `MEDIUM`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V387_Status**: `INCOMPLETE_V387_FIX`
- **Prior_V386_ID**: `X3-C04`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:286-295, 336-345`
- **Bằng chứng mã nguồn V387**:
```python
# inject_v67.py:288, 294, 337, 343
        # ties rotate source order by packet sequence to avoid fixed-ID bias.
        ...
        org=(kk+u+(int(s.now[e])//1000000)) % dims.n_uav if tier==1 else kk
        ...
        cid=(jj+(int(s.now[e])//1000000)) % dims.num_cells
```
- **Nguyên nhân gốc**: V387 chỉ vá phần phân bổ `own_eligible` work-conserving ở dòng `492-501` mà bỏ qua bộ xoay tie-breaker trong `_pack_mule_tier_topk_v384`. Thay vì dùng `int(s.next_seq[e])` như chú thích dòng `288`, code vẫn lấy `int(s.now[e]) // 1000000`.
- **Tác động & Phản ví dụ**: Mọi gói DATA được tạo trong cùng 1 giây (ví dụ gửi liên tiếp cho nhiều đích hoặc truyền burst trong 1 tick 1s) nhận cùng một offset xoay vòng, không có sự xoay vòng giữa các gói cùng giây.

---

### [Y3-B-04] Vòng lặp 1 lượt `for r in range(dims.n_radio)` tạo thiên lệch thứ tự ID radio tại các sự kiện đồng thời `t_min`
- **Severity**: `HIGH`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V387_Status**: `OPEN_UNFIXED_FROM_V386`
- **Prior_V386_ID**: `X3-C05`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:231-308`
- **Nguyên nhân gốc**: `events_v67.py` không đổi trong V387. Tại mốc `t_min`, vòng lặp `for r in range(dims.n_radio)` cập nhật `state[e, r] = ST_TX` tại chỗ (in-place) theo thứ tự tăng dần `r = 0..6` thay vì tách 2 pha (chốt tập phát đồng thời → gây collision thật như IEEE 802.11 và SimPy `UavNetSim`).
- **Tác động**: Khi UAV `0` và UAV `5` cùng hết backoff tại đúng cùng microsecond `t_min`, UAV `0` luôn phát trước và làm CCA của UAV `5` thấy kênh bận → UAV `5` đóng băng backoff thay vì xảy ra va chạm, tạo lợi thế thông lượng có hệ thống cho các UAV có ID nhỏ.

---

### [Y3-B-05] SINR mode 2 dùng `gain` tại thời điểm giải mã (decode-time), cho phép giải mã qua 98,75% thời lượng blackout khi `rx_lock == -1`
- **Severity**: `HIGH`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V387_Status**: `OPEN_UNFIXED_FROM_V386`
- **Prior_V386_ID**: `X3-C20`
- **Bug_Class**: `CODE_BUG`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:9-39, 139-154`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:163-190`
- **Nguyên nhân gốc**: `source_overlap_v383.py` và `events_v67.py` không đổi trong V387. `_source_frame_sinr_v319` đánh giá tín hiệu hữu ích bằng `s.gain[e, tx, rx]` hiện hành lúc kết thúc khung mà không tích phân trạng thái mất sóng `gain == 0` theo từng đoạn thời gian.
- **Tác động**: Một khung DATA 8,0 ms nằm trong blackout (`gain == 0`) suốt 7,9 ms đầu (98,75%) nhưng ra khỏi blackout ở 0,1 ms cuối đúng lúc giải mã vẫn được tính `gain > 0` và giải mã thành công trọn vẹn 2048 B.

---

### [Y3-B-06] `stats_retry` đếm nhầm cả lần drop cuối cùng khi hết số lần phát lại (+25% sai lệch so với `UavNetSim`)
- **Severity**: `HIGH`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V387_Status**: `OPEN_UNFIXED_FROM_V386`
- **Prior_V386_ID**: `X3-C13`
- **Bug_Class**: `CODE_BUG`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:351-355, 382-386`
  - Đối chiếu: `third_party/UavNetSim/mac/csma_ca.py:171-181`
- **Nguyên nhân gốc**: Cả 2 nhánh timeout ACK (`ST_WAIT_ACK` và `decouple_wait_ack`) đều cộng `wp.atomic_add(s.stats_retry, e, 1)` trước khi kiểm tra vượt `MAX_RETRANSMISSION_ATTEMPT` để drop gói, trái với `UavNetSim/mac/csma_ca.py:171-181`.
- **Tác động**: Với `MAX_RETRANSMISSION_ATTEMPT = 5` (4 lần phát lại thực tế trước khi hủy), V387 ghi `stats_retry = 5` (+25% sai lệch).

---

### [Y3-B-07] `WarpParallelMissionV80.__init__` vẫn ghi đè vô điều kiện `ack_tx_power_w = 0.1 W`
- **Severity**: `HIGH`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V387_Status**: `OPEN_UNFIXED_FROM_V386`
- **Prior_V386_ID**: `X3-C06`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:137` (dịch +4 dòng do thêm 2 cờ V387 ở đầu file)
- **Nguyên nhân gốc**: Dù V387 đã sửa `one_hop_energy_ledger_v386.py:26-28` để `ack_power_w <= 0` kế thừa `base_rf`, `mission_v80.py` vẫn giữ mặc định `ack_power_w_v373 = 0.1` và ghi đè vô điều kiện `self.network.dims.ack_tx_power_w = float(params.ack_power_w_v373)` mà không kiểm tra người dùng có thay đổi `tx_power_w` hay không.
- **Tác động**: Mọi thí nghiệm quét `tx_power_w != 0.1 W` (như `0.05 W` hoặc `0.5 W`) bị ép công suất ACK về `0.1 W`, gây bất đối xứng vùng phủ chiều đi/chiều về.

---

### [Y3-B-08] `_accumulate_rf_v383` và `_source_overlap_energy_v384` thiếu kiểm tra `s.radio_alive[e, other]`
- **Severity**: `MEDIUM`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V387_Status**: `OPEN_UNFIXED_FROM_V386`
- **Prior_V386_ID**: `X3-C07`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:26-38, 71-95`
- **Nguyên nhân gốc**: Không kiểm tra `s.radio_alive[e, other] != 0` trong vòng lặp tổng hợp nhiễu và công suất bận kênh; phụ thuộc ngầm vào việc `gain[e, other, rx]` đã được xóa về `0.0`.
- **Tác động**: Nếu một UAV cạn pin/tắt giữa bước mô phỏng trước lần cập nhật `compute_channel_gain_v67` kế tiếp, nó vẫn cộng nhiễu giả vào các node sống.

---

### [Y3-B-09] `_v316_start_source_direct_ack` đóng băng `ST_DIFS`/`ST_BACKOFF` ngay lập tức, bỏ qua `source_listen_poll_due` (1 µs) của `UavNetSim`
- **Severity**: `MEDIUM`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V387_Status**: `OPEN_UNFIXED_FROM_V386`
- **Prior_V386_ID**: `X3-C08`
- **Bug_Class**: `CODE_BUG`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:305-317`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:251-258`
  - Đối chiếu: `third_party/UavNetSim/mac/csma_ca.py:188-210`
- **Nguyên nhân gốc**: `mac_v67.py:251-258` tuân thủ chu kỳ polling `1 µs` (`source_listen_poll_due`) của `UavNetSim` đối với DATA/HELLO, nhưng `_v316_start_source_direct_ack` lại đóng băng các listener ngay lập tức tại cùng mốc microsecond bắt đầu PHY ACK.
- **Tác động**: Bất nhất quán cơ chế cảm nhận kênh giữa DATA/HELLO và Direct PHY ACK; sai lệch vi mô so với `UavNetSim`.

---

### [Y3-B-10] `_deliver_data_v67` chặn cập nhật `aoi_ewma` mới tươi hơn do điều kiện đơn điệu `int(np_v) > old_pos` trên Q8 EWMA
- **Severity**: `MEDIUM`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V387_Status**: `OPEN_UNFIXED_FROM_V386`
- **Prior_V386_ID**: `X3-C12`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:156-203`
- **Nguyên nhân gốc**: `mac_delivery_v383.py` không đổi trong V387. Nhánh `aoi_ewma` chỉ chấp nhận ghi đè khi `int(np_v) > old_pos` thay vì kiểm tra độ tươi bằng chứng (`gen` mới hơn).
- **Tác động**: Bằng chứng âm hoặc cập nhật tươi hơn có giá trị EWMA Q8 không lớn hơn chặt giá trị cũ bị loại bỏ âm thầm.

---

### [Y3-B-11] Mặc định `cw_inclusive_upper = 1` trong `runtime_v67.py:77` lấy mẫu backoff `[0, CW]` thay vì `[0, CW-1]` của `UavNetSim`
- **Severity**: `MEDIUM`
- **Reachability**: `ACTIVE_NEIGHBOR82` (khi khởi tạo trực tiếp `WarpCompressedRadioNetworkV67`; `mission_v79_parameters.py:100-103` ép `= 0` cho `uavnetsim_a2a`)
- **V387_Status**: `OPEN_UNFIXED_FROM_V386`
- **Prior_V386_ID**: `X3-C14`
- **Bug_Class**: `CODE_BUG`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py:77`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:48-50`
  - Đối chiếu: `third_party/UavNetSim/mac/csma_ca.py:68-70`
- **Nguyên nhân gốc**: `UavNetSim` lấy `randint(0, cw - 1) * SLOT_DURATION` (`[0, CW-1]`), trong khi `runtime_v67.py:77` vẫn để mặc định `cw_inclusive_upper: int = 1` (`[0, CW]`).
- **Tác động**: Mọi bài test/benchmark gọi trực tiếp `WarpCompressedRadioNetworkV67` mà không truyền `cw_inclusive_upper=0` bị tăng kỳ vọng backoff `+10 µs`/attempt so với `UavNetSim`.

---

### [Y3-B-12] Lệch pha `328 µs` giữa `hello_rx_at_us` và `route_expiry` tại biên TTL trong mặt nạ one-hop
- **Severity**: `MEDIUM`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V387_Status**: `OPEN_UNFIXED_FROM_V386`
- **Prior_V386_ID**: `X3-C15`
- **Bug_Class**: `CODE_BUG`
- **File:Line**:
  - `scripts/gpu/one_hop_world_v365.py:50-59`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:179`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py:288, 293`
- **Nguyên nhân gốc**: `hello_rx_at_us` lưu mốc bắt đầu phát HELLO (sớm hơn `~328 µs`), còn `route_expiry` tính theo mốc kết thúc nhận HELLO (`t_rx + ROUTE_TTL_US`), nhưng `_one_hop_allowed_v365` kiểm tra đồng thời cả hai điều kiện.
- **Tác động**: Tạo cửa sổ `328 µs` trước khi hết hạn tuyến, nơi bảng định tuyến vẫn mở nhưng mặt nạ hành động đã khóa láng giềng.

---

### [Y3-B-13] Hardcode cứng `6` UAV / `[:, :6]` tiếp tục tồn tại và lan thêm dòng mới trong `one_hop_energy_ledger_v386.py:74`
- **Severity**: `MEDIUM`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V387_Status**: `OPEN_UNFIXED_FROM_V386` + `NEW_IN_V387` (`one_hop_energy_ledger_v386.py:74`)
- **Prior_V386_ID**: `X3-C16`
- **Bug_Class**: `CODE_BUG`
- **File:Line**:
  - `scripts/gpu/one_hop_world_v365.py:71, 73`
  - `scripts/gpu/one_hop_energy_ledger_v386.py:15-27, 71-74`
- **Bằng chứng mã nguồn V387**:
```python
# scripts/gpu/one_hop_energy_ledger_v386.py:71-74 (dòng 74 mới thêm ở V387)
    listen=wp.to_torch(n['radio_listen_energy_j']).detach().cpu()[:,:6].float()
    tx_us=wp.to_torch(n['tx_airtime']).detach().cpu()[:,:6].float()
    non_tx_s=torch.clamp(float(world.params.dt_s)-tx_us*1e-6,min=0.)
    decoded_us=wp.to_torch(n['rx_decoded_airtime_us']).detach().cpu()[:,:6].float()
```
- **Nguyên nhân gốc**: Không đọc `world.params.num_uavs` / `d.n_uav` mà cắt cứng `[:, :6]` và `range(6)`.
- **Tác động**: Sai lệch hoặc bỏ sót UAV khi chạy cấu hình `num_uavs != 6`.

---

### [Y3-B-14] `busy_rf_w = max(p_ch1, p_ch6, p_ch11)` tính CCA/năng lượng thu xuyên kênh trực giao
- **Severity**: `MEDIUM`
- **Reachability**: `OPT_IN_MULTICHANNEL` (`source_multichannel=True`)
- **V387_Status**: `OPEN_UNFIXED_FROM_V386`
- **Prior_V386_ID**: `X3-C21`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:96-102`
- **Nguyên nhân gốc**: Lấy `max` công suất trên cả 3 kênh trực giao thay vì kênh đang lắng nghe của radio đích.
- **Tác động**: Radio trên kênh 1 bị báo bận CCA bởi tín hiệu phát trên kênh 6/11.

---

### [Y3-B-15] Bộ định thời `DSDV_WAITING_POLL_US = 600_000` vẫn bắn sự kiện no-op cho cả 7 radio trong Neighbor82
- **Severity**: `LOW`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V387_Status**: `OPEN_UNFIXED_FROM_V386`
- **Prior_V386_ID**: `X3-C09`
- **Bug_Class**: `CODE_BUG`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:137-139`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:212-213, 258-260`
- **Nguyên nhân gốc**: Không tắt lịch `dsdv_purge_due[e, r + n_radio]` khi `neighbor82_v377 != 0`.
- **Tác động**: Tốn 7 vòng lặp đánh thức sự kiện thừa mỗi 600 ms trong kernel Warp.

---

### [Y3-B-16] Nhánh legacy `ST_TX_ACK` gọi lại `_frame_airtime_v67` sau khi đã đặt `ST_IDLE`; `_sum_interf_v67` đọc sai kênh khi `rx_lock_direct_ack == 1`
- **Severity**: `LOW`
- **Reachability**: `LEGACY_NON_MODE2`
- **V387_Status**: `OPEN_UNFIXED_FROM_V386`
- **Prior_V386_ID**: `X3-C17`
- **Bug_Class**: `CODE_BUG`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:94-108`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:57, 64`
- **Nguyên nhân gốc**: Dòng `94` đặt `s.state[e, tx] = ST_IDLE` trước khi dòng `108` gọi `_frame_airtime_v67(s, dims, e, tx)` thay vì dùng `finished_us` (dòng `77`). `_sum_interf_v67` đọc sai kênh khi `rx_lock_direct_ack == 1`.
- **Tác động**: Trả sai airtime trên nhánh legacy `ST_TX_ACK` + `route_mode == 2`.

---

### [Y3-B-17] Hàm tham chiếu NumPy `compute_channel_gain_numpy_v67` chưa chuẩn hóa đầu mút theo tọa độ vật lý như bản Warp V387
- **Severity**: `LOW`
- **Reachability**: `TEST_AND_CPU_REFERENCE`
- **V387_Status**: `INCOMPLETE_V387_FIX` (phần sót nhỏ của `X3-C02`; bản Warp đã kín hoàn toàn trên cả 5 mode)
- **Prior_V386_ID**: `X3-C02`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:77-129`
- **Nguyên nhân gốc**: Trong V387, kernel Warp (`phy_v67.py:197-200`) sắp xếp đầu mút theo tọa độ vật lý `(xi, yi, zi) <= (xj, yj, zj)` nên bất biến khi hoán vị chỉ số node; nhưng `compute_channel_gain_numpy_v67` (`phy_v67.py:77-95`) vẫn duyệt `for j in range(i + 1, r_n)` và truyền thẳng `(p[e, i], p[e, j])` vào `segment_box_hit` / `roof_loss_rect_db`.
- **Tác động**: `gain[i, j] == gain[j, i]` vẫn giữ trong NumPy (nhờ gán cả 2 ô), nhưng khi hoán vị chỉ số `(i, j)` của 2 UAV, bản NumPy có thể lật kết quả trên tia lướt cạnh và lệch với bản Warp.

---

### [Y3-B-18] Direct PHY ACK sidecar chạy song song với `ST_TX` — Xác nhận khớp 100% `UavNetSim-v1` upstream
- **Severity**: `MEDIUM`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V387_Status**: `RESEARCH_DESIGN_CONFIRMED`
- **Prior_V386_ID**: `X3-C10` (`V385-W3-C03`)
- **Bug_Class**: `RESEARCH_DESIGN`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:305-317`
  - Đối chiếu: `third_party/UavNetSim/routing/dsdv/dsdv.py:201-207, 227-233`, `entities/drone.py:432-458`, `phy/channel.py:164-166, 182-187`
- **Nguyên nhân gốc**: Hành vi phi half-duplex này là thiết kế nguyên bản của `UavNetSim-v1` upstream; không phải lỗi code đối với mục tiêu UavNetSim parity.

---

### [Y3-B-19] Khóa cứng CPU-only và cấm `source_dynamic_phy_v330` trong `mission_v80.py`
- **Severity**: `LOW`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V387_Status**: `RESEARCH_DESIGN_CONFIRMED`
- **Prior_V386_ID**: `X3-C11`
- **Bug_Class**: `RESEARCH_DESIGN`
- **File:Line**: `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:52-106`
- **Nguyên nhân gốc**: Rào chắn an toàn có chủ đích trong pilot CPU trước khi hoàn tất kiểm chứng CUDA parity.

---

### [Y3-B-20] Vòng lặp purge DSDV vô hạn mỗi 2 giây (`routing_v312.py:120-149`) — Khớp quirk của `UavNetSim-v1` upstream
- **Severity**: `LOW`
- **Reachability**: `LEGACY_DSDV_ONLY`
- **V387_Status**: `RESEARCH_DESIGN_CONFIRMED`
- **Prior_V386_ID**: `X3-C18`
- **Bug_Class**: `RESEARCH_DESIGN`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py:120-149`
  - Đối chiếu: `third_party/UavNetSim/routing/dsdv/dsdv_routing_table.py:62-75`
- **Nguyên nhân gốc**: Kế thừa trực tiếp hành vi cập nhật `self.table[key2][3] = self.env.now` khi purge của `UavNetSim-v1`.

---

## PHẦN 3: BẢNG TỔNG HỢP PHÂN LOẠI V387 (20 MỤC)

| Mã lỗi | Mức độ | Khả năng chạm | Trạng thái V387 | Ref V386 | Phân loại | Tóm tắt ngắn |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Y3-B-01** | `HIGH` | `ACTIVE_NEIGHBOR82` | `INCOMPLETE_V387_FIX` | `X3-C01` | `CODE_BUG` | `mac_storage_v383.py:92-99` bỏ sót `frozen==1` (`ST_IDLE`) → evict nhầm head `p==0` & rò rỉ `backoff_rem`; test GCS giả lập `PKT_DATA` không tồn tại |
| **Y3-B-02** | `HIGH` | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V386` | `X3-C03` | `CODE_BUG` | `radio_energy_v383.py:34-44` & `one_hop_energy_ledger_v386.py:72-73` vẫn trừ `total_us` cộng dồn thay vì `tx_union_s` |
| **Y3-B-03** | `MEDIUM` | `ACTIVE_NEIGHBOR82` | `INCOMPLETE_V387_FIX` | `X3-C04` | `CODE_BUG` | `inject_v67.py:294,337,343` vẫn xoay tie-breaker theo `now // 1_000_000` thay vì packet sequence |
| **Y3-B-04** | `HIGH` | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V386` | `X3-C05` | `CODE_BUG` | Vòng lặp 1 lượt `for r in range(n_radio)` tạo thiên lệch thứ tự ID radio tại `t_min` |
| **Y3-B-05** | `HIGH` | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V386` | `X3-C20` | `CODE_BUG` | SINR decode-time cho phép giải mã qua 98,75% blackout khi `rx_lock == -1` |
| **Y3-B-06** | `HIGH` | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V386` | `X3-C13` | `CODE_BUG` | `stats_retry` đếm thừa lần drop cuối (+25% sai lệch so với `UavNetSim`) |
| **Y3-B-07** | `HIGH` | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V386` | `X3-C06` | `CODE_BUG` | `mission_v80.py:137` vẫn ghi đè vô điều kiện `ack_tx_power_w = 0.1 W` |
| **Y3-B-08** | `MEDIUM` | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V386` | `X3-C07` | `CODE_BUG` | `source_overlap_v383.py` thiếu kiểm tra `radio_alive[e, other]` |
| **Y3-B-09** | `MEDIUM` | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V386` | `X3-C08` | `CODE_BUG` | `_v316_start_source_direct_ack` bỏ qua `source_listen_poll_due` (1 µs) |
| **Y3-B-10** | `MEDIUM` | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V386` | `X3-C12` | `CODE_BUG` | `aoi_ewma` chặn bằng chứng mới tươi hơn do `int(np_v) > old_pos` |
| **Y3-B-11** | `MEDIUM` | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V386` | `X3-C14` | `CODE_BUG` | `runtime_v67.py:77` mặc định `cw_inclusive_upper=1` (`[0, CW]`) thay vì `[0, CW-1]` |
| **Y3-B-12** | `MEDIUM` | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V386` | `X3-C15` | `CODE_BUG` | Lệch pha `328 µs` giữa `hello_rx_at_us` và `route_expiry` trong mask one-hop |
| **Y3-B-13** | `MEDIUM` | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V386` + `NEW_IN_V387` | `X3-C16` | `CODE_BUG` | Hardcode `[:, :6]` / `range(6)` và thêm mới tại `one_hop_energy_ledger_v386.py:74` |
| **Y3-B-14** | `MEDIUM` | `OPT_IN_MULTICHANNEL` | `OPEN_UNFIXED_FROM_V386` | `X3-C21` | `CODE_BUG` | `busy_rf_w = max(p_ch1, p_ch6, p_ch11)` tính CCA xuyên kênh trực giao |
| **Y3-B-15** | `LOW` | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V386` | `X3-C09` | `CODE_BUG` | `DSDV_WAITING_POLL_US` bắn no-op mỗi 600 ms cho cả 7 radio trong Neighbor82 |
| **Y3-B-16** | `LOW` | `LEGACY_NON_MODE2` | `OPEN_UNFIXED_FROM_V386` | `X3-C17` | `CODE_BUG` | `ST_TX_ACK` gọi `_frame_airtime_v67` sau `ST_IDLE`; `_sum_interf_v67` sai kênh |
| **Y3-B-17** | `LOW` | `TEST_AND_CPU_REFERENCE` | `INCOMPLETE_V387_FIX` | `X3-C02` | `CODE_BUG` | Bản Warp `phy_v67.py` đã kín hoàn toàn 5/5 mode; còn sót nhỏ hàm NumPy không sắp xếp đầu mút vật lý |
| **Y3-B-18** | `MEDIUM` | `ACTIVE_NEIGHBOR82` | `RESEARCH_DESIGN_CONFIRMED` | `X3-C10` | `RESEARCH_DESIGN` | Direct PHY ACK sidecar khớp 100% `UavNetSim-v1` upstream |
| **Y3-B-19** | `LOW` | `ACTIVE_NEIGHBOR82` | `RESEARCH_DESIGN_CONFIRMED` | `X3-C11` | `RESEARCH_DESIGN` | Khóa cứng CPU-only & `source_dynamic_phy_v330` trong `mission_v80.py` |
| **Y3-B-20** | `LOW` | `LEGACY_DSDV_ONLY` | `RESEARCH_DESIGN_CONFIRMED` | `X3-C18` | `RESEARCH_DESIGN` | Vòng lặp purge DSDV 2s khớp quirk `UavNetSim-v1` upstream |

- **Tổng cộng**: **20 mục** (**17 `CODE_BUG`**, **3 `RESEARCH_DESIGN`**), gồm **6 `HIGH`**, **9 `MEDIUM`**, **5 `LOW`**.
- **Xác minh bản vá V387**:
  - `X3-C02` (Warp PHY reciprocity): **Kín hoàn toàn trên Warp cho cả 5/5 obstacle mode** (chỉ còn sót `LOW` trên hàm tham chiếu NumPy `Y3-B-17`).
  - `X3-C01` (E2E ACK eviction): **Chưa kín** — còn lỗ hổng `HIGH` khi `frozen == 1` (`ST_IDLE`) (`Y3-B-01`) và test GCS giả lập bất khả thi.
  - `X3-C04` (Data-Mule Top-K): **Đã kín phần quota work-conserving**, nhưng còn sót xoay vòng theo `now // 1_000_000` thay vì packet sequence (`Y3-B-03`).
  - Các lỗi lớn từ V386 như `total_us` vs `tx_union_s` (`Y3-B-02`), thiên lệch thứ tự radio-ID (`Y3-B-04`), SINR decode-time qua blackout (`Y3-B-05`), `stats_retry` +25% (`Y3-B-06`), và ghi đè `ack_tx_power_w = 0.1 W` (`Y3-B-07`) **vẫn còn nguyên chưa được vá trong V387**.
