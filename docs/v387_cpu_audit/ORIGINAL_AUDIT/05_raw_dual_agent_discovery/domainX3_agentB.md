# BÁO CÁO KIỂM TOÁN ĐỘC LẬP V386 — DOMAIN X3 (AGENT B)
**Phạm vi**: Phân hệ Mạng V386 — IEEE 802.11 CSMA/CA MAC, PHY/SINR, Power Control, Priority E2E ACK Queue, Event Queue, DSDV / Neighbor82, Data-Mule & Đối chiếu chuẩn `third_party/UavNetSim` (`UavNetSim-v1`, SHA `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`).  
**Mã nguồn kiểm toán (READ-ONLY)**: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v386/V386_FULL_SOURCE_99_ISSUE_CPU_EVIDENCE_20261210/SOURCE`  
**Tính độc lập**: Kiểm toán hoàn toàn độc lập từ mã nguồn V386 và `third_party/UavNetSim/`; KHÔNG đọc `domainX3_agentA.md`.

---

## PHẦN 1: XÁC MINH CÁC BẢN VÁ V386 & PHÁN QUYẾT DỨT KHOÁT PHẢN BIỆN `W3-C03` / `W4-C01`

### 1.1. Tổng hợp thay đổi V385 → V386 trên phân hệ mạng
Đối chiếu `diff -rq` giữa V385 và V386 cho thấy đúng **6 file trong `research/`** (`event_finish_v383.py`, `events_v67.py`, `mac_storage_v383.py`, `phy_v67.py`, `radio_energy_v383.py`, `mission_v288.py`) và **4 file trong `scripts/gpu/`** (`moving_network_endurance_v372.py`, `one_hop_episode_metrics_v383.py`, `train_one_hop_power_v365.py`, và file mới `one_hop_energy_ledger_v386.py`) được sửa đổi/bổ sung:

| Bản vá V386 | File:Line V386 | V385 Ref | Trạng thái xác minh | Nhận xét cốt lõi |
| :--- | :--- | :--- | :--- | :--- |
| Bảo vệ out-of-bounds Manhattan blackout bản NumPy | `phy_v67.py:53-56` | `V385-W3-C20` | **`FIXED_IN_V386`** | Đã thêm chặn `x < 0.0 or y < 0.0 or x >= grid_w*cell_size_m or y >= grid_w*cell_size_m`, khớp với bản Warp. |
| Tách phân loại airtime HELLO/DATA khỏi cờ power-control | `event_finish_v383.py:81-93`, `events_v67.py:151-160, 423-432` | `V385-W1-C07` | **`FIXED_IN_V386`** | Airtime HELLO và `PKT_DATA` không còn bị tính nhầm sang ACK khi tắt power-control. |
| Chuẩn hóa thứ tự đầu mút kênh PHY | `phy_v67.py:196-218` | `V385-W3-C07` | **`INCOMPLETE_V386_FIX`** | Chỉ áp dụng cho `obstacle_model_id == 3` (`rooftop_knife_edge`); **bỏ sót** `obstacle_model_id == 4` (`uavnetsim_a2a` — mode active duy nhất của Neighbor82) và các mode `0/1/2`. Xem **`X3-B-01`**. |
| Bảo vệ eviction `PKT_E2E_ACK` khi hàng đợi đầy | `mac_storage_v383.py:78-120` | `V385-W3-C01`, `V385-W3-C17` | **`INCOMPLETE_V386_FIX`** | Đã xóa `pending_valid` của gói bị đẩy, nhưng chặn cứng eviction ở `ST_DIFS`/`ST_BACKOFF`/`ST_SIFS` (trạng thái nghẽn mặc định) khiến E2E ACK vẫn bị drop dù `victim_pos > 0` ở cuối hàng đợi; GCS không có DATA để đẩy. Xem **`X3-B-03`**. |
| Sổ cái năng lượng radio & công suất lắng nghe | `radio_energy_v383.py:25-45`, `one_hop_energy_ledger_v386.py:15-65` | `V385-W4-C01` | **`OPEN_UNFIXED_FROM_V385` + `NEW_IN_V386`** | Phản biện của tác giả V386 sai với `UavNetSim`; vẫn trừ tổng cộng dồn `main_us + ack_us` vào `listen_s`; file mới `one_hop_energy_ledger_v386.py` còn hardcode `6` UAV và `0.1 W`. Xem **`X3-B-02`**, **`X3-B-14`**. |

---

### 1.2. Phán quyết dứt khoát phản biện của tác giả V386 về `W3-C03` và `W4-C01` (Đối chiếu trực tiếp `third_party/UavNetSim/`)

#### (A) Phán quyết về `W3-C03` (Direct PHY ACK sidecar phát song song với Main TX): **ỦNG HỘ PHẢN BIỆN CỦA TÁC GIẢ V386 → `RESEARCH_DESIGN`**
- **Bằng chứng trực tiếp từ `third_party/UavNetSim/`**:
  1. `third_party/UavNetSim/routing/dsdv/dsdv.py:201-207` và `227-233`: Khi nhận một `DataPacket`, hàm `packet_reception()` chỉ gọi `yield self.env.timeout(config.SIFS_DURATION)` rồi phát ngay `self.my_drone.mac_protocol.phy.unicast(ack_packet, src_drone_id)` **mà hoàn toàn không khóa (acquire) `self.buffer` hay kiểm tra trạng thái bận của `mac_send()`**.
  2. `third_party/UavNetSim/entities/drone.py:432-458`: Tiến trình `receive()` chạy song song như một tiến trình SimPy độc lập với `feed_packet()`/`mac_send()`.
  3. `third_party/UavNetSim/phy/channel.py:164-166, 182-187`: Hàm `_evaluate()` chủ động gán `gain = 1.0` khi `candidate.transmitter_id == receiver_id` (tự nhiễu full-duplex khi chính node đó đang phát).
- **Kết luận**: Chính `UavNetSim-v1` upstream thiết kế PHY ACK theo mô hình sidecar phi half-duplex. Nếu sửa Mode-2 ACK của V386 thành strict IEEE 802.11 half-duplex thì sẽ **phá vỡ sự tương đương (parity) với `UavNetSim-v1`**. Do đó, `W3-C03` **KHÔNG phải `CODE_BUG`** đối với mục tiêu UavNetSim parity, mà là **`RESEARCH_DESIGN`** (đánh đổi giữa UavNetSim-v1 fidelity và vật lý half-duplex IEEE 802.11). Cần ghi nhận rõ trong mục Limitation của bài báo. Xem **`X3-B-20`**.

#### (B) Phán quyết về `W4-C01` (`total_us` cộng dồn trong `radio_energy_v383.py` và `steady_full_step_reserve_j`): **BÁC BỎ PHẢN BIỆN CỦA TÁC GIẢ V386 → `CODE_BUG`**
- **Phản biện của tác giả V386**: Cho rằng vì `UavNetSim` cho phép PHY ACK sidecar phát song song với Main TX nên không thể hợp nhất (union) khoảng thời gian TX/ACK.
- **Bằng chứng bác bỏ trực tiếp từ `third_party/UavNetSim/`**:
  1. `third_party/UavNetSim/phy/phy.py:10-15`: `UavNetSim-v1` **chỉ trừ năng lượng phát TX** (`duration_seconds * config.TRANSMITTING_POWER`).
  2. `third_party/UavNetSim/energy/energy_model.py:1-97`: Chỉ mô hình hóa công suất bay cánh quạt (`Y. Zeng 2019`). **`UavNetSim-v1` upstream hoàn toàn KHÔNG CÓ khái niệm `radio_listen_energy` hay `RX/idle-listen energy`!**
  3. Toàn bộ mô hình `radio_listen_energy` (`listen_s`, `decoded_s`, `idle_s`) là phần mở rộng tự xây dựng của dự án (`radio_energy_v383.py:25-45`, `one_hop_energy_ledger_v386.py:62-65`).
- **Kết luận**: Ngay cả khi giữ nguyên PHY ACK sidecar của UavNetSim (tức công suất PA phát có thể cộng dồn khi 2 bộ phát giả lập chạy song song), **thời gian đồng hồ thực (wall-clock) không phát để nghe kênh (`listen_s`) bắt buộc phải là `dt_s - union(TX_intervals)`**, tuyệt đối KHÔNG được tính bằng `max(0.0, dt_s - (main_us + ack_us) * 1e-6)`. Việc trừ tổng cộng dồn `total_us = main_us + ack_us` gây ra 3 lỗi toán học nội tại:
  1. Trừ trùng khoảng thời gian giao nhau giữa Main TX và ACK sidecar, làm giảm giả tạo `listen_s` (có thể tụt về `0` dù radio rảnh).
  2. Cắt xén `decoded_s = min(listen_s, rx_decoded_airtime_us * 1e-6)` trong khi `rx_decoded_airtime_us` lại được hợp nhất theo khoảng thời gian thực!
  3. `steady_full_step_reserve_j` (`mission_v80.py:157-160`, `rotary_energy.py:45-53`) chỉ dự trữ 1 tick `rf_pa_dc_power_w(tx_power_w)` mà không tính phần năng lượng PA cộng dồn của sidecar ACK lẫn `radio_listen_energy`. Xem **`X3-B-02`**.

---

## PHẦN 2: DANH MỤC CHI TIẾT CÁC LỖI & SAI KHÁC (DOMAIN X3 — AGENT B)

### [X3-B-01] Vá đối xứng kênh PHY (`phy_v67.py`) bỏ sót hoàn toàn chế độ active `uavnetsim_a2a` (`obstacle_model_id == 4`) và các mode `0/1/2`
- **Severity**: `HIGH`
- **Reachability**: `ACTIVE_NEIGHBOR82` (`mission_v80.py:100` bắt buộc `obstacle_model == "uavnetsim_a2a"`, tức `obstacle_model_id == 4`)
- **V386_Status**: `INCOMPLETE_V386_FIX`
- **Prior_V385_ID**: `V385-W3-C07`
- **Bug_Class**: `CODE_BUG`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:196-218`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/rect_geometry_v234.py:44-75`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:100`
- **Bằng chứng mã nguồn**:
```python
# phy_v67.py:196-218
            ax,ay,az=float(xi),float(yi),float(zi)
            bx1,by1,bz1=float(xj),float(yj),float(zj)
            if obstacle_model_id == 3 and i > j:
                ax,ay,az=float(xj),float(yj),float(zj)
                bx1,by1,bz1=float(xi),float(yi),float(zi)
            ...
                if obstacle_model_id == 3:
                    if bh < 0.0:
                        roof_db = wp.max(roof_db, _roof_loss_rect_v250(...))
                    continue
                if bh < 0.0:
                    if _segment_hits_rect3d_height_v251(xi,yi,zi,xj,yj,zj,bx,by,br,-bh,_rectangle_height_v251(buildings,e*b_stride+b))!=0:
```
- **Nguyên nhân gốc**: Script kiểm chứng `docs/v386_cpu_audit/CPU_EVIDENCE/013_probe_phy_reciprocity_cpu.py` chỉ thử ngẫu nhiên không trúng tia lướt cạnh mái (grazing ray) nên tác giả kết luận sai rằng chỉ mode 3 (`rooftop_knife_edge`) bị bất đối xứng FP32. Vì vậy V386 chỉ hoán đổi đầu mút khi `obstacle_model_id == 3`, và dòng 214 vẫn truyền thẳng `(xi, yi, zi, xj, yj, zj)` vào `_segment_hits_rect3d_height_v251` — nơi phép chia slab FP32 `a = (cx - hw - x0) / dx` và `b = (height - z0) / dz` (`rect_geometry_v234.py:57-68`) không đối xứng khi đảo chiều đoạn thẳng.
- **Tác động & Phản ví dụ kiểm chứng trực tiếp trên FP32**:
  Với tòa nhà hình chữ nhật `(cx=500.0, cy=500.0, hw=20.0, hh=20.0, height=75.0)` trong bản đồ `[0, 1000]` và chế độ `uavnetsim_a2a` (`obstacle_model_id == 4`):
  - `p_i = (468.735382, 516.205750, 72.086792)`, `p_j = (491.463837, 479.375305, 77.964729)` (`dist = 43.68 m`)
  - `_segment_hits_rect3d_height_v251(p_i -> p_j)` = **`0` (LOS)** → `gain[i, j] = G0_1M / dist^2`
  - `_segment_hits_rect3d_height_v251(p_j -> p_i)` = **`1` (NLOS)** → `gain[j, i] = G0_1M / dist^3 * 0.01`
  - Hệ quả: Cùng một liên kết vật lý nhưng `gain[i, j] / gain[j, i] ≈ 4.368×` (**~36,4 dB**), phá vỡ định luật tương hỗ điện từ (channel reciprocity), khiến chiều đi nhận được HELLO/DATA nhưng chiều về mất toàn bộ PHY ACK.

---

### [X3-B-02] Trừ `total_us` cộng dồn vào `listen_s` trong `radio_energy_v383.py` và thiếu dự trữ năng lượng trong `steady_full_step_reserve_j` (Bác bỏ phản biện `W4-C01`)
- **Severity**: `HIGH`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `OPEN_UNFIXED_FROM_V385`
- **Prior_V385_ID**: `V385-W4-C01`
- **Bug_Class**: `CODE_BUG`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:25-45`
  - `scripts/gpu/one_hop_energy_ledger_v386.py:62-65`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:157-160`
  - `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:45-53`
  - Đối chiếu: `third_party/UavNetSim/phy/phy.py:10-15`, `third_party/UavNetSim/energy/energy_model.py:1-97`
- **Bằng chứng mã nguồn**:
```python
# radio_energy_v383.py:34-44 (V386)
        total_us = main_us + ack_us
        listen_s = wp.max(0.0, dt_s - float(total_us) * 1.0e-6)
        decoded_s = wp.min(listen_s, float(s.rx_decoded_airtime_us[e, u]) * 1.0e-6)
        idle_s = wp.max(0.0, listen_s - decoded_s)
        s.radio_listen_energy_j[e, u] += decoded_s * rx_w + idle_s * idle_w
```
```python
# rotary_energy.py:45-53
def steady_full_step_reserve_j(v_max_mps: float, dt_s: float, tx_power_w: float, ...):
    return dt_s * (p_blade_max + cfg.pi_w + p_parasite_max + cfg.avionics_w + rf_pa_dc_power_w(tx_power_w))
```
- **Nguyên nhân gốc**: Như đã chứng minh tại Phần 1.2(B), `third_party/UavNetSim` không có mô hình năng lượng lắng nghe/thu (`radio_listen_energy`). Trong V386, `main_us` và `ack_us` có thể chồng lấn theo thời gian thực khi sidecar ACK chạy song song với Main TX, nhưng `radio_energy_v383.py:34-35` lại cộng đại số `total_us = main_us + ack_us` rồi trừ vào `dt_s`. Đồng thời `steady_full_step_reserve_j` không cộng thêm công suất `radio_listen_energy` lẫn công suất PA cộng dồn của sidecar ACK.
- **Tác động & Phản ví dụ**:
  Giả sử trong 1 tick `dt_s = 1.0 s`, UAV phát DATA `0.6 s` và phát đồng thời PHY ACK sidecar `0.5 s` (chồng lấn hoàn toàn trong `0.6 s`, tức radio rảnh thực tế `0.4 s` và giải mã thành công `0.3 s` gói tin đến):
  - Thời gian nghe thực tế: `listen_s_true = 0.4 s`, `decoded_s_true = 0.3 s`, `idle_s_true = 0.1 s`.
  - Code V386 tính: `total_us = 1_100_000 µs` → `listen_s = max(0.0, 1.0 - 1.1) = 0.0 s` → `decoded_s = 0.0 s`, `idle_s = 0.0 s` → **mất trắng 100% năng lượng RX/idle của tick đó**, gây sai lệch trực tiếp cho `funded_idle_baseline_v386` trong `one_hop_energy_ledger_v386.py:62-65`.

---

### [X3-B-03] Vá eviction `PKT_E2E_ACK` (`mac_storage_v383.py`) chặn sai toàn bộ trạng thái `ST_DIFS`/`ST_BACKOFF`/`ST_SIFS` và bỏ sót GCS
- **Severity**: `HIGH`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `INCOMPLETE_V386_FIX`
- **Prior_V385_ID**: `V385-W3-C01`, `V385-W3-C17`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:78-120`
- **Bằng chứng mã nguồn**:
```python
# mac_storage_v383.py:78-97
        if (cnt >= dims.q_cap and ptype == PKT_E2E_ACK
                and dims.neighbor82_v377 != 0
                and int(s.state[e,r]) != ST_DIFS
                and int(s.state[e,r]) != ST_BACKOFF
                and int(s.state[e,r]) != ST_SIFS):
            ...
            for p in range(cnt-1, -1, -1):
                ph = int(s.q_order[e, r, p])
                if (s.q_used[e, r, ph] != wp.uint8(0)
                        and int(s.q_type[e, r, ph]) == PKT_DATA
                        and ph != int(s.active_slot[e, r])):
                    victim_pos = p
                    victim_phys = ph
                    break
```
- **Nguyên nhân gốc**: V386 đã khắc phục đúng việc xóa `pending_valid` cho gói DATA bị đẩy (dòng 103–114), nhưng lại thêm điều kiện cấm eviction ở `ST_DIFS`, `ST_BACKOFF`, `ST_SIFS` (dòng 80–82). Thực tế khi hàng đợi đầy (`cnt >= dims.q_cap`), radio hầu như **luôn** ở một trong các trạng thái `ST_DIFS`, `ST_BACKOFF`, `ST_SIFS` hoặc `ST_TX` để tranh chấp kênh cho gói đầu hàng (`p == 0`, tức `active_slot`). Việc đẩy một gói ở cuối hàng đợi (`victim_pos > 0`, `ph != active_slot`) hoàn toàn không ảnh hưởng đến khung MAC đang tranh chấp. Ngoài ra: (1) GCS (`r == 6`) chỉ gửi HELLO và E2E ACK, không có `PKT_DATA` trong hàng đợi nên không bao giờ tìm được `victim_pos >= 0`; (2) điều kiện vẫn gắn cứng `dims.neighbor82_v377 != 0` thay vì `dims.route_mode == 2`.
- **Tác động**: Dưới tải nghẽn thực tế (khi `q_count == q_cap` và radio đang ở `ST_BACKOFF` chờ phát gói đầu hàng), toàn bộ cơ chế ưu tiên `PKT_E2E_ACK` bị vô hiệu hóa hoàn toàn và E2E ACK bị drop như trước khi vá, làm nguồn phát phải chờ timeout 10s.

---

### [X3-B-04] Data-Mule Top-K lãng phí 75,8% dung lượng payload khi `own == 0, peer > 62` và xoay vòng theo `now // 1_000_000`
- **Severity**: `HIGH`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `OPEN_UNFIXED_FROM_V385`
- **Prior_V385_ID**: `V385-W3-C16`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:283-356, 482-489`
- **Bằng chứng mã nguồn**:
  - `inject_v67.py:283-356`: Chia cứng ngân sách payload `K_V67 = 62` thành `own_cap` và `peer_cap` (ví dụ giới hạn `peer` tối đa 15 mục ngay cả khi `own == 0`), không chuyển phần dung lượng dư của `own` sang cho `peer`.
  - `inject_v67.py:482-489`: Tính chỉ số xoay vòng (round-robin offset) bằng `s.now[e] // 1_000_000` (giây nguyên) thay vì bộ đếm gói đã tạo (`seq`).
- **Nguyên nhân gốc**: Thiếu cơ chế phân bổ lại dung lượng dư (work-conserving redistribution) giữa hai danh sách `own` và `peer`, và dùng đồng hồ giây thô làm con trỏ xoay vòng.
- **Tác động & Phản ví dụ**: Một UAV đóng vai trò relay thuần túy (`own = 0`, đang giữ `80` mục `peer` chưa giao cho GCS) chỉ đóng gói tối đa `15/62` mục mỗi gói DATA — lãng phí **47/62 slot (75,8% dung lượng payload)** dù vẫn trả đủ airtime của khung 2048 B. Nếu UAV gửi 2 gói trong cùng 1 giây, cả 2 gói có cùng `now // 1_000_000` nên chọn lặp lại cùng một tập con Top-K.

---

### [X3-B-05] Thiên lệch thứ tự chỉ số radio (`for r in range(dims.n_radio)`) tại các sự kiện đồng thời `t_min`
- **Severity**: `HIGH`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `OPEN_UNFIXED_FROM_V385`
- **Prior_V385_ID**: `V385-W3-C02`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:231-308`
- **Bằng chứng mã nguồn**:
```python
# events_v67.py:231-233 & 308
            for r in range(dims.n_radio):
                ... # Xử lý chuyển trạng thái trực tiếp trong cùng 1 lượt duyệt
```
- **Nguyên nhân gốc**: Vòng lặp xử lý sự kiện tại thời điểm `t_min` duyệt tuyến tính `r = 0, 1, ..., 6` và cập nhật trạng thái kênh (`state[e, r] = ST_TX`) ngay tại chỗ (in-place) thay vì tách 2 pha (thu thập tất cả node sẵn sàng tại `t_min` → phát đồng thời gây xung đột thật).
- **Tác động & Phản ví dụ**: Khi UAV 0 và UAV 5 cùng hết backoff tại đúng cùng một microsecond `t_min`, UAV 0 chuyển sang `ST_TX` trước trong vòng lặp; đến lượt `r = 5`, hàm CCA đọc thấy kênh đã bận do UAV 0 vừa phát nên UAV 5 tự động đóng băng backoff thay vì xảy ra va chạm (collision) như trong IEEE 802.11 và SimPy `UavNetSim`. Kết quả tạo thiên lệch có hệ thống: UAV có ID nhỏ (`0, 1`) luôn có thông lượng/PDR cao hơn UAV có ID lớn (`4, 5`) và GCS (`6`).

---

### [X3-B-06] SINR mode 2 dùng `gain` tại thời điểm giải mã (decode-time), cho phép gói vượt qua 98,75% thời lượng blackout khi `rx_lock == -1`
- **Severity**: `HIGH`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `OPEN_UNFIXED_FROM_V385`
- **Prior_V385_ID**: `V385-W3-C19`
- **Bug_Class**: `CODE_BUG`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:9-39, 139-154`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:163-190`
- **Nguyên nhân gốc**: Trong `route_mode == 2`, hàm `_source_frame_sinr_v319` tính tín hiệu mong muốn bằng `s.gain[e, tx, rx]` hiện hành tại thời điểm kết thúc gói (hoặc không tích phân trạng thái `gain == 0` theo từng đoạn thời gian khi `rx_lock == -1`), khác với việc theo dõi liên tục công suất thu theo từng khoảng chồng lấn.
- **Tác động & Phản ví dụ**: Nếu một khung DATA kéo dài `8.0 ms` trải qua ranh giới bước di chuyển (`dt_s`), và trong `7.9 ms` đầu (98,75% thời lượng gói) máy thu nằm trong vùng blackout (`gain == 0`), nhưng vừa ra khỏi blackout ở `0.1 ms` cuối đúng lúc kết thúc gói, biểu thức SINR tại thời điểm giải mã thấy `gain > 0` và giải mã thành công cả khung 2048 B.

---

### [X3-B-07] `stats_retry` đếm nhầm cả lần drop cuối cùng khi hết số lần phát lại (+25% sai lệch so với `UavNetSim`)
- **Severity**: `HIGH`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `OPEN_UNFIXED_FROM_V385`
- **Prior_V385_ID**: `V385-W3-C13`
- **Bug_Class**: `CODE_BUG`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:351-355, 382-386`
  - Đối chiếu: `third_party/UavNetSim/mac/csma_ca.py:171-181`
- **Bằng chứng mã nguồn**:
```python
# third_party/UavNetSim/mac/csma_ca.py:171-181 (Chuẩn UavNetSim)
if attempt < config.MAX_RETRANSMISSION_ATTEMPT:
    # Chỉ tăng retry khi thực sự phát lại
else:
    # Drop gói, KHÔNG tính là một lần retry
```
```python
# events_v67.py:355 và 386 (V386)
wp.atomic_add(s.stats_retry, e, 1)  # Được cộng TRƯỚC khi kiểm tra vượt ngưỡng retry để drop
```
- **Nguyên nhân gốc**: Cả nhánh hết hạn `ST_WAIT_ACK` (dòng 355) và nhánh `decouple_wait_ack` (dòng 386) đều cộng `stats_retry += 1` trước khi kiểm tra xem gói có bị hủy vì đạt `MAX_RETRANSMISSION_ATTEMPT` hay không.
- **Tác động & Phản ví dụ**: Với `MAX_RETRANSMISSION_ATTEMPT = 5` (1 lần phát đầu + 4 lần phát lại trước khi drop), một gói thất bại hoàn toàn có đúng **4 lần retry thực tế**, nhưng V386 ghi nhận **`stats_retry = 5`** (thổi phồng **+25%**).

---

### [X3-B-08] Mặc định `cw_inclusive_upper = 1` lấy mẫu backoff `[0, CW]` thay vì `[0, CW-1]` của `UavNetSim`
- **Severity**: `MEDIUM`
- **Reachability**: `ACTIVE_NEIGHBOR82` (phụ thuộc tham số khởi tạo; `runtime_v67.py:77` mặc định sai `= 1`)
- **V386_Status**: `OPEN_UNFIXED_FROM_V385`
- **Prior_V385_ID**: `V385-W3-C12`
- **Bug_Class**: `CODE_BUG`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py:77`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:48-50`
  - Đối chiếu: `third_party/UavNetSim/mac/csma_ca.py:68-70`
- **Bằng chứng mã nguồn**:
```python
# third_party/UavNetSim/mac/csma_ca.py:68-70
cw = (config.CW_MIN + 1) * (2 ** (attempt - 1)) - 1
backoff = self.rng_mac.randint(0, cw - 1) * config.SLOT_DURATION  # [0, CW-1]
```
```python
# runtime_v67.py:77 (V386)
cw_inclusive_upper: int = 1,  # Mặc định lấy [0, CW]
```
- **Nguyên nhân gốc**: `WarpCompressedRadioNetworkV67.__init__` vẫn giữ mặc định `cw_inclusive_upper = 1`, sinh số slot ngẫu nhiên trong `[0, CW]` thay vì `[0, CW - 1]` như `UavNetSim`. Mặc dù `mission_v79_parameters.py:100-103` bắt buộc `uavnetsim_a2a` dùng `cw_inclusive_upper = 0`, bất kỳ caller trực tiếp nào dùng `WarpCompressedRadioNetworkV67` (như test/benchmark độc lập) đều âm thầm bị lệch phân phối backoff.
- **Tác động**: Tăng kỳ vọng thời gian backoff thêm `+0.5 * SLOT_DURATION` (`+10 µs`) ở mỗi lần tranh chấp kênh khi dùng mặc định của `runtime_v67.py`.

---

### [X3-B-09] `_v316_start_source_direct_ack` ngắt các node đang lắng nghe ngay lập tức mà không theo chu kỳ `source_listen_poll_due` (1 µs) của `UavNetSim`
- **Severity**: `MEDIUM`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `OPEN_UNFIXED_FROM_V385`
- **Prior_V385_ID**: `V385-W3-C04`
- **Bug_Class**: `CODE_BUG`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:305-317`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:251-258`
  - Đối chiếu: `third_party/UavNetSim/mac/csma_ca.py:188-210`
- **Nguyên nhân gốc**: Trong `UavNetSim`, `listen()` kiểm tra kênh định kỳ mỗi `1 µs` và `wait_idle_channel()` mỗi `SLOT_DURATION` (`20 µs`). Trong V386, đường phát thông thường tuân theo `source_listen_poll_due` (`mac_v67.py:251-258`), nhưng `_v316_start_source_direct_ack` (`event_queue_v383.py:305-317`) lại nhảy thẳng vào đóng băng các node đang `ST_DIFS`/`ST_BACKOFF` tại chính xác microsecond bắt đầu PHY ACK mà bỏ qua `source_listen_poll_due`.
- **Tác động**: Tạo bất nhất quán nội bộ giữa phát DATA/HELLO và phát Direct PHY ACK; làm giảm nhẹ xác suất va chạm ngẫu nhiên trong cửa sổ 1 µs so với `UavNetSim`.

---

### [X3-B-10] Thiếu kiểm tra `radio_alive[e, other]` trong tính nhiễu và năng lượng bận kênh mode 2
- **Severity**: `MEDIUM`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `OPEN_UNFIXED_FROM_V385`
- **Prior_V385_ID**: `V385-W3-C06`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:26-38, 71-95`
- **Nguyên nhân gốc**: Các vòng lặp cộng công suất nhiễu từ các radio `other` trong `source_overlap_v383.py` không kiểm tra `s.radio_alive[e, other] != 0`, phụ thuộc ngầm vào bất biến rằng ma trận `gain[e, other, rx]` phải luôn được cập nhật về `0.0` ngay lập tức khi UAV hết pin/chết giữa bước.
- **Tác động**: Nếu một UAV cạn pin giữa bước mô phỏng (trước khi `compute_channel_gain_v67` chạy lại ở tick kế tiếp) hoặc khi có đường gọi cập nhật `radio_alive` độc lập, radio đã chết vẫn tiếp tục đóng góp công suất nhiễu/CCA vào các node sống.

---

### [X3-B-11] Cập nhật `aoi_ewma` chặn bằng chứng mới tươi hơn do điều kiện đơn điệu `int(np_v) > old_pos`
- **Severity**: `MEDIUM`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `OPEN_UNFIXED_FROM_V385`
- **Prior_V385_ID**: `V385-W3-C08`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:156-203`
- **Nguyên nhân gốc**: Khi hợp nhất bằng chứng Dempster-Shafer từ gói đến, nhánh cập nhật `aoi_ewma` kiểm tra `int(np_v) > old_pos` (chỉ chấp nhận nếu chỉ số vị trí/đếm tăng chặt) thay vì kiểm tra độ tươi thời gian (`timestamp` mới hơn) hoặc bằng chứng âm/mới có cùng mức đếm.
- **Tác động**: Các cập nhật quan sát tươi hơn (đặc biệt là quan sát xác nhận không có mục tiêu hoặc cập nhật lặp tại cùng ô) bị bỏ qua không cập nhật AoI, làm sai lệch bản đồ niềm tin và chỉ số độ tươi thông tin (Age of Information).

---

### [X3-B-12] `mission_v80.py` ghi đè vô điều kiện `ack_tx_power_w = 0.1 W` bất kể `tx_power_w` cấu hình
- **Severity**: `MEDIUM`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `INCOMPLETE_V386_FIX`
- **Prior_V385_ID**: `V385-W3-C18`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:133`
- **Bằng chứng mã nguồn**:
```python
# mission_v80.py:133
self.network.dims.ack_tx_power_w = float(params.ack_power_w_v373)  # mặc định 0.1 W
```
- **Nguyên nhân gốc**: Không kiểm tra xem người dùng có chủ động đặt `ack_power_w_v373` hay không; bất kỳ thí nghiệm nào thay đổi `tx_power_w` (ví dụ `0.05 W` hoặc `0.5 W` chuẩn `v6.1`) vẫn bị ép công suất phát ACK về `0.1 W`.
- **Tác động**: Tạo bất đối xứng công suất phát giữa chiều DATA/HELLO và chiều ACK trong các bài kiểm tra quét công suất (power sweep), làm sai lệch vùng phủ sóng 2 chiều và sổ cái năng lượng.

---

### [X3-B-13] Lệch pha `328 µs` giữa `hello_rx_at_us` và `route_expiry` tại biên TTL trong mặt nạ hành động one-hop
- **Severity**: `MEDIUM`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `OPEN_UNFIXED_FROM_V385`
- **Prior_V385_ID**: `V385-W3-C11`
- **Bug_Class**: `CODE_BUG`
- **File:Line**:
  - `scripts/gpu/one_hop_world_v365.py:50-59`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:179`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py:288, 293`
- **Nguyên nhân gốc**: `hello_rx_at_us` ghi nhận thời điểm phát/đóng dấu gói HELLO (trước thời lượng khung HELLO `~328 µs`), trong khi `route_expiry` được đặt bằng `t_rx + ROUTE_TTL_US` tại thời điểm giải mã xong. Trong `_one_hop_allowed_v365` (`one_hop_world_v365.py:50-59`), cả hai điều kiện `now - hello_rx_at_us < ROUTE_TTL_US` và `route_expiry > now` cùng được kiểm tra khi `enable_peer_telemetry != 0`.
- **Tác động**: Tạo cửa sổ bất nhất quán `328 µs` ngay trước khi hết hạn tuyến, nơi bảng định tuyến vẫn báo tuyến còn sống nhưng mặt nạ hành động lại khóa láng giềng sớm hơn `328 µs`.

---

### [X3-B-14] Hardcode cứng `6` UAV / `r == 6` / `0.1 W` trong mặt nạ one-hop và ngay trong module mới `one_hop_energy_ledger_v386.py`
- **Severity**: `MEDIUM`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `OPEN_UNFIXED_FROM_V385` (và **`NEW_IN_V386`** tại `one_hop_energy_ledger_v386.py`)
- **Prior_V385_ID**: `V385-W3-C14`
- **Bug_Class**: `CODE_BUG`
- **File:Line**:
  - `scripts/gpu/one_hop_world_v365.py:71, 73`
  - `scripts/gpu/one_hop_energy_ledger_v386.py:15-27, 62-63`
  - `scripts/gpu/hello_data_experiment_v338.py:69-70`
- **Bằng chứng mã nguồn**:
```python
# scripts/gpu/one_hop_world_v365.py:71-73
    for neighbor in range(6):
        out[e,u,neighbor+1]=wp.uint8(1) if _one_hop_allowed_v365(s,d,e,u,neighbor,mission_mask) else wp.uint8(0)
    out[e,u,7]=wp.uint8(1) if _one_hop_allowed_v365(s,d,e,u,d.gcs_id,mission_mask) else wp.uint8(0)
```
- **Nguyên nhân gốc**: Các vòng lặp và lát cắt mảng (`[:, :6]`, `range(6)`, `out[e, u, 7]`) không dùng `d.n_uav` / `d.gcs_id`; ngay cả file mới bổ sung trong V386 (`one_hop_energy_ledger_v386.py`) vẫn tiếp tục hardcode số UAV = `6` và công suất mặc định `0.1 W`.
- **Tác động**: Bất kỳ thí nghiệm mở rộng quy mô đàn (`num_uavs != 6`) nào sẽ âm thầm bỏ qua UAV thứ 7 trở đi hoặc ghi đè sai chỉ số GCS trong mặt nạ hành động và sổ cái năng lượng.

---

### [X3-B-15] `busy_rf_w = max(p_ch1, p_ch6, p_ch11)` tính năng lượng thu/CCA xuyên qua các kênh trực giao
- **Severity**: `MEDIUM`
- **Reachability**: `OPT_IN_MULTICHANNEL` (`source_multichannel=True`)
- **V386_Status**: `OPEN_UNFIXED_FROM_V385`
- **Prior_V385_ID**: `V385-W3-C21`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:96-102`
- **Nguyên nhân gốc**: Khi bật chế độ đa kênh (`ch1`, `ch6`, `ch11`), biến `busy_rf_w` lấy `max` công suất trên cả 3 kênh thay vì chỉ lấy công suất trên kênh mà máy thu đang lắng nghe.
- **Tác động**: Một radio đang hoạt động trên kênh 1 vẫn bị tính là kênh bận (CCA busy) bởi tín hiệu phát trên kênh 6 hoặc 11 vốn trực giao về tần số, triệt tiêu lợi ích của đa kênh.

---

### [X3-B-16] Bộ định thời `DSDV_WAITING_POLL_US = 600_000` vẫn kích hoạt no-op cho cả 7 radio trong Neighbor82
- **Severity**: `LOW`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `OPEN_UNFIXED_FROM_V385`
- **Prior_V385_ID**: `V385-W3-C10`
- **Bug_Class**: `CODE_BUG`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:137-139`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:212-213, 260`
- **Nguyên nhân gốc**: `reset_v67.py` vẫn khởi tạo lịch `dsdv_purge_due` định kỳ `600 ms` cho tất cả radio ngay cả khi `neighbor82_v377 != 0` (chế độ không dùng DSDV). Trong `events_v67.py:260`, mỗi `600 ms` bộ điều phối sự kiện phải đánh thức 7 lần chỉ để cộng lại `t_min + DSDV_WAITING_POLL_US` mà không làm gì.
- **Tác động**: Không làm sai kết quả vật lý nhưng tăng số lần lặp sự kiện thừa trong kernel Warp và kéo dài thời gian chạy mô phỏng.

---

### [X3-B-17] Khóa cứng CPU-only và cấm `source_dynamic_phy_v330` trong `mission_v80.py`
- **Severity**: `LOW`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `OPEN_UNFIXED_FROM_V385`
- **Prior_V385_ID**: `V385-W3-C09`
- **Bug_Class**: `RESEARCH_DESIGN`
- **File:Line**: `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:48-102`
- **Nguyên nhân gốc**: Đây là rào chắn có chủ đích của tác giả để chặn chạy CUDA hoặc cập nhật PHY động giữa tick trước khi hoàn tất kiểm chứng CUDA parity.
- **Tác động**: Hạn chế khả năng mở rộng huấn luyện GPU quy mô lớn, nhưng không phải lỗi logic âm thầm vì hệ thống báo lỗi rõ ràng (`ValueError`).

---

### [X3-B-18] Lỗi legacy: `ST_TX_ACK` gọi `_frame_airtime_v67` sau khi đặt `ST_IDLE`, và `_sum_interf_v67` đọc sai kênh trên `rx_lock_direct_ack == 1`
- **Severity**: `LOW`
- **Reachability**: `LEGACY_NON_MODE2` (không chạm vào nhánh active `route_mode == 2` vì mode 2 dùng sidecar ACK)
- **V386_Status**: `OPEN_UNFIXED_FROM_V385`
- **Prior_V385_ID**: `V385-W3-C22`, `V385-W3-C23`
- **Bug_Class**: `CODE_BUG`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:94-108`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:57, 64`
- **Bằng chứng mã nguồn**:
```python
# event_finish_v383.py:94-108
        s.state[e, tx] = wp.int8(ST_IDLE)
        s.deadline[e, tx] = NEVER_US
        if st == ST_TX_ACK:
            ...
                if dims.route_mode == 2:
                    sinr = _source_frame_sinr_v319(s,dims,e,tx,rx,0,_frame_airtime_v67(s,dims,e,tx),noise_w)
```
- **Nguyên nhân gốc**: Dòng 94 đã chuyển `s.state[e, tx]` về `ST_IDLE` trước khi dòng 108 gọi lại `_frame_airtime_v67(s, dims, e, tx)` (thay vì dùng biến `finished_us` đã tính sẵn ở dòng 77). Tương tự, `_sum_interf_v67` ở `mac_v67.py:57, 64` đọc sai kênh khi cờ `rx_lock_direct_ack == 1`.
- **Tác động**: Trả sai thời lượng khung khi nhánh legacy `ST_TX_ACK` kết hợp `route_mode == 2` được gọi; không ảnh hưởng trực tiếp tới Neighbor82 tiêu chuẩn nhưng là nợ kỹ thuật thực sự.

---

### [X3-B-19] Vòng lặp purge DSDV vô hạn mỗi 2 giây (`routing_v312.py:120-149`) — Xác nhận là hành vi kế thừa từ chính `UavNetSim-v1` upstream
- **Severity**: `LOW`
- **Reachability**: `LEGACY_DSDV_ONLY` (không chạy trong `neighbor82_v377=True`)
- **V386_Status**: `OPEN_UNFIXED_FROM_V385`
- **Prior_V385_ID**: `V385-W3-C15`
- **Bug_Class**: `RESEARCH_DESIGN` (UavNetSim-v1 upstream quirk)
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py:120-149`
  - Đối chiếu: `third_party/UavNetSim/routing/dsdv/dsdv_routing_table.py:62-75`
- **Bằng chứng mã nguồn**:
```python
# routing_v312.py:137-142
s.route_hop[e, r, k] = wp.int8(-1)
s.route_dist[e, r, k] = wp.int8(127)
s.route_expiry[e, r, k] = t + ROUTE_TTL_US  # Gia hạn tiếp 2s cho tuyến đã đứt
s.dsdv_last_nh[e, r, k] = wp.int8(archived)
s.route_seq[e, r, k] = s.route_seq[e, r, k] + 1
```
- **Nguyên nhân gốc**: Khi một tuyến hết hạn, `routing_v312.py` đánh dấu `route_dist = 127` nhưng lại gia hạn `route_expiry = t + ROUTE_TTL_US` và giữ nguyên `dsdv_last_nh`, khiến cứ mỗi 2 giây sau đó tuyến đã đứt lại tiếp tục kích hoạt một bản tin triggered HELLO mới. Tuy nhiên, kiểm tra trực tiếp `third_party/UavNetSim/routing/dsdv/dsdv_routing_table.py:62-75` cho thấy **chính `UavNetSim-v1` cũng cập nhật `self.table[key2][3] = self.env.now` khi purge**.
- **Tác động**: Tạo bão triggered HELLO định kỳ trong chế độ DSDV legacy; cần phân loại là `RESEARCH_DESIGN` (sao chép đúng quirk của `UavNetSim-v1`) thay vì lỗi tự sinh của V386.

---

### [X3-B-20] Direct PHY ACK sidecar chạy song song với Main TX (`W3-C03`) — Xác nhận khớp `UavNetSim-v1` upstream
- **Severity**: `MEDIUM`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `RESEARCH_DESIGN_CONFIRMED`
- **Prior_V385_ID**: `V385-W3-C03`
- **Bug_Class**: `RESEARCH_DESIGN`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:305-317`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:96-130`
  - Đối chiếu: `third_party/UavNetSim/routing/dsdv/dsdv.py:201-207, 227-233`, `entities/drone.py:432-458`, `phy/channel.py:164-166, 182-187`
- **Nguyên nhân gốc**: Như đã chứng minh tại Phần 1.2(A), `UavNetSim-v1` phát `AckPacket` từ tiến trình `receive()` sau `SIFS_DURATION` mà không khóa bộ đệm MAC của máy phát chính. V386 mô phỏng đúng cơ chế sidecar này để giữ tương đương với `UavNetSim-v1`.
- **Tác động**: Sai khác so với phần cứng thu-phát bán song công (half-duplex) IEEE 802.11 thực tế, nhưng **không phải lỗi mã nguồn** so với chuẩn tham chiếu `UavNetSim-v1`. Khuyến nghị tách bạch hoàn toàn với lỗi sổ cái năng lượng `X3-B-02` (`W4-C01`) và công bố rõ giả định kế thừa từ `UavNetSim-v1` trong bài báo.

---

## PHẦN 3: BẢNG TỔNG HỢP PHÂN LOẠI (20 MỤC)

| Mã lỗi | Mức độ | Khả năng chạm | Trạng thái V386 | Ref V385 | Phân loại | Tóm tắt ngắn |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **X3-B-01** | `HIGH` | `ACTIVE_NEIGHBOR82` | `INCOMPLETE_V386_FIX` | `W3-C07` | `CODE_BUG` | `phy_v67.py:198` chỉ chuẩn hóa mode 3; bỏ sót `uavnetsim_a2a` (mode 4) gây lệch 36,4 dB |
| **X3-B-02** | `HIGH` | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V385` | `W4-C01` | `CODE_BUG` | Bác bỏ phản biện V386: UavNetSim không có `radio_listen_energy`; trừ `total_us` cộng dồn sai `listen_s` & thiếu dự trữ pin |
| **X3-B-03** | `HIGH` | `ACTIVE_NEIGHBOR82` | `INCOMPLETE_V386_FIX` | `W3-C01/C17` | `CODE_BUG` | `mac_storage_v383.py:80-82` chặn eviction ở `ST_DIFS/BACKOFF/SIFS` làm E2E ACK vẫn bị drop khi nghẽn |
| **X3-B-04** | `HIGH` | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V385` | `W3-C16` | `CODE_BUG` | Data-Mule Top-K lãng phí 75,8% payload khi `own==0, peer>62` + xoay theo `now // 1e6` |
| **X3-B-05** | `HIGH` | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V385` | `W3-C02` | `CODE_BUG` | Vòng lặp 1 lượt `for r in range(n_radio)` tạo thiên lệch ID radio tại `t_min` |
| **X3-B-06** | `HIGH` | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V385` | `W3-C19` | `CODE_BUG` | SINR decode-time cho phép giải mã qua 98,75% blackout khi `rx_lock == -1` |
| **X3-B-07** | `HIGH` | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V385` | `W3-C13` | `CODE_BUG` | `stats_retry` cộng cả lần drop cuối cùng (+25% sai lệch so với UavNetSim) |
| **X3-B-08** | `MEDIUM` | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V385` | `W3-C12` | `CODE_BUG` | `runtime_v67.py:77` mặc định `cw_inclusive_upper=1` (`[0, CW]`) thay vì `[0, CW-1]` |
| **X3-B-09** | `MEDIUM` | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V385` | `W3-C04` | `CODE_BUG` | `_v316_start_source_direct_ack` bỏ qua `source_listen_poll_due` (1 µs) |
| **X3-B-10** | `MEDIUM` | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V385` | `W3-C06` | `CODE_BUG` | `source_overlap_v383.py` thiếu kiểm tra `radio_alive[e, other]` |
| **X3-B-11** | `MEDIUM` | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V385` | `W3-C08` | `CODE_BUG` | `aoi_ewma` chặn bằng chứng mới tươi hơn do `int(np_v) > old_pos` |
| **X3-B-12** | `MEDIUM` | `ACTIVE_NEIGHBOR82` | `INCOMPLETE_V386_FIX` | `W3-C18` | `CODE_BUG` | `mission_v80.py:133` ghi đè vô điều kiện `ack_tx_power_w = 0.1 W` |
| **X3-B-13** | `MEDIUM` | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V385` | `W3-C11` | `CODE_BUG` | Lệch pha `328 µs` giữa `hello_rx_at_us` và `route_expiry` trong mask one-hop |
| **X3-B-14** | `MEDIUM` | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V385` + `NEW_IN_V386` | `W3-C14` | `CODE_BUG` | Hardcode `6` UAV / `0.1 W` trong `one_hop_world_v365.py` và file mới `one_hop_energy_ledger_v386.py` |
| **X3-B-15** | `MEDIUM` | `OPT_IN_MULTICHANNEL` | `OPEN_UNFIXED_FROM_V385` | `W3-C21` | `CODE_BUG` | `busy_rf_w = max(p_ch1, p_ch6, p_ch11)` tính CCA xuyên kênh trực giao |
| **X3-B-16** | `LOW` | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V385` | `W3-C10` | `CODE_BUG` | `DSDV_WAITING_POLL_US` bắn no-op mỗi 600 ms cho cả 7 radio trong Neighbor82 |
| **X3-B-17** | `LOW` | `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V385` | `W3-C09` | `RESEARCH_DESIGN` | Khóa cứng CPU-only và cấm `source_dynamic_phy_v330` trong `mission_v80.py` |
| **X3-B-18** | `LOW` | `LEGACY_NON_MODE2` | `OPEN_UNFIXED_FROM_V385` | `W3-C22/C23` | `CODE_BUG` | `ST_TX_ACK` gọi `_frame_airtime_v67` sau `ST_IDLE`; `_sum_interf_v67` sai kênh |
| **X3-B-19** | `LOW` | `LEGACY_DSDV_ONLY` | `OPEN_UNFIXED_FROM_V385` | `W3-C15` | `RESEARCH_DESIGN` | Vòng lặp purge DSDV 2s khớp quirk của chính `UavNetSim-v1` upstream |
| **X3-B-20** | `MEDIUM` | `ACTIVE_NEIGHBOR82` | `RESEARCH_DESIGN_CONFIRMED` | `W3-C03` | `RESEARCH_DESIGN` | Ủng hộ phản biện V386: Direct PHY ACK sidecar khớp 100% `UavNetSim-v1` upstream |

- **Tổng cộng**: **20 mục** (`17 CODE_BUG`, `3 RESEARCH_DESIGN`), gồm **7 `HIGH`**, **9 `MEDIUM`**, **4 `LOW`**.
- **Theo trạng thái V386**: **3 `INCOMPLETE_V386_FIX`**, **16 `OPEN_UNFIXED_FROM_V385`** (trong đó 1 mục tái xuất hiện như **`NEW_IN_V386`** trong `one_hop_energy_ledger_v386.py`), **1 `RESEARCH_DESIGN_CONFIRMED`** (và **2 lỗi V385 đã được vá triệt để `FIXED_IN_V386`**: `V385-W3-C20`, `V385-W1-C07`).
