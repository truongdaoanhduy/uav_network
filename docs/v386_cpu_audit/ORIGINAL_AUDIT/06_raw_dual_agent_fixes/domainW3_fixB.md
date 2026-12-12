# Báo Cáo Kiến Trúc Sửa Lỗi Tận Gốc — V385 Domain W3 (Fix Architect B — Độc Lập)

- **Phạm vi**: Networking, IEEE 802.11 CSMA/CA MAC, PHY/SINR, Power Control, Priority E2E ACK Queue, Event Queue Ordering, Neighbor82/DSDV & UavNetSim Parity.
- **Nguồn sự thật duy nhất**: `v385_arbiter_reports/domainW3_arbiter.md` (23 lỗi đã xác nhận: `V385-W3-C01`..`V385-W3-C15` `CONSENSUS_ACCEPTED` và `V385-W3-C16`..`V385-W3-C23` `ARBITER_CONFIRMED`; bỏ qua hoàn toàn `V385-W3-R01` `ARBITER_REJECTED`).
- **Mã nguồn đối chiếu (READ-ONLY)**: `SOURCE/` (V385) và `SOURCE/third_party/UavNetSim/` (commit `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`).
- **Nguyên tắc thiết kế**: Sửa tận gốc (Root-Cause Fix), không band-aid, không fallback im lặng, bảo toàn tính bất biến giao thức IEEE 802.11 & UavNetSim parity, an toàn luồng Warp GPU (CPU/CUDA), và tuân thủ nghiêm ngặt quy tắc **`<= 500 LOC/module`**.

---

## Bảng Tổng Hợp 23 Bản Vá & Kiểm Soát `<= 500 LOC`

| ID | Mức độ | Reachability | File chính & Module tách mới (`<= 500 LOC`) | Tóm tắt gốc rễ |
|---|---|---|---|---|
| `V385-W3-C01` | P0 (CRITICAL) | `ACTIVE_NEIGHBOR82` | `mac_storage_v383.py`, `pdr_v251.py` | Eviction `PKT_DATA` trong `_qpush_v67` không giải phóng `pending_valid`, bỏ lại `pdr_seq_v308` mồ côi và vô hiệu trên GCS |
| `V385-W3-C02` | P1 (HIGH) | `ACTIVE_NEIGHBOR82` | `events_v67.py` + `event_phases_v386.py` (mới) | Single-pass `for r` trộn Finish/Poll/Start ở cùng `t_min`, gây thiên lệch theo ID radio |
| `V385-W3-C03` | P1 (HIGH) | `ACTIVE_NEIGHBOR82` | `event_finish_v383.py`, `event_queue_v383.py`, `source_overlap_v383.py` | Direct PHY ACK vi phạm bán song công trong Neighbor82, tự nhiễu trên cùng radio và làm `tx_airtime > dt_s` |
| `V385-W3-C04` | P1 (HIGH) | `ACTIVE_NEIGHBOR82` | `event_queue_v383.py` | `_v316_start_source_direct_ack` cắt ngay `ST_DIFS`/`ST_BACKOFF` tại `s.now[e]`, bỏ qua lưới `source_listen_poll_due` |
| `V385-W3-C05` | P1 (HIGH) | `ACTIVE_NEIGHBOR82` | `radio_energy_v383.py`, `source_overlap_v383.py`, `state_v67.py`/`layout_v67.py` | `debit_actual_radio_v383` trừ `total_us` cộng dồn khỏi `dt_s` thay vì `tx_union_us`, tính thiếu năng lượng nghe/RX |
| `V385-W3-C06` | P1 (HIGH) | `SHARED_CORE` | `source_overlap_v383.py`, `events_v67.py` | `_accumulate_rf_v383` và `_source_overlap_energy_v384` thiếu kiểm tra `radio_alive[e, other] == 0` |
| `V385-W3-C07` | P1 (HIGH) | `ACTIVE_NEIGHBOR82` | `phy_v67.py` | `compute_channel_gain_v67` bắn tia `i->j` và `j->i` độc lập trong `float32`, phá vỡ tính đối xứng `G(i,j) == G(j,i)` |
| `V385-W3-C08` | P1 (HIGH) | `SHARED_CORE` | `mac_delivery_v383.py` | So sánh `np_v > old_pos` trên Q8 EWMA suy giảm làm rơi evidence mới và phóng đại 256× `gcs_max_gain_v364`/`peer_max_gain_v364` |
| `V385-W3-C09` | P1 (HIGH) | `ACTIVE_NEIGHBOR82` | `mission_v80.py` | Khóa cứng Neighbor82, power controls, listen energy và V330 vào `device == 'cpu'`, cấm ghép Neighbor82 + V330 |
| `V385-W3-C10` | P2 (MEDIUM) | `ACTIVE_NEIGHBOR82` | `reset_v67.py`, `events_v67.py` | Quên điều kiện `neighbor82_v377 == 0` cho `dsdv_purge_due[e, r + n_radio]` (`DSDV_WAITING_POLL_US`) |
| `V385-W3-C11` | P2 (MEDIUM) | `ACTIVE_NEIGHBOR82` | `routing_v312.py`, `one_hop_world_v365.py` | Độ lệch 328 µs giữa `hello_rx_at_us` (`t_start`) và `route_expiry` (`t_end + ROUTE_TTL_US`) |
| `V385-W3-C12` | P2 (MEDIUM) | `ACTIVE_NEIGHBOR82` | `runtime_v67.py`, `mac_storage_v383.py` | Mặc định `cw_inclusive_upper = 1` rút `[0, CW]` lệch +10 µs so với UavNetSim `[0, CW - 1]` |
| `V385-W3-C13` | P2 (MEDIUM) | `ACTIVE_NEIGHBOR82` | `events_v67.py` / `event_phases_v386.py` | `stats_retry` cộng trước `if ret >= dims.max_retx`, đếm nhầm lần drop cuối là retry |
| `V385-W3-C14` | P2 (MEDIUM) | `ACTIVE_NEIGHBOR82` | `one_hop_world_v365.py`, `dest_v341.py`, `mission_v80.py`, `gcs_rf_v323.py`, `ack_power_v373.py` | Hardcode `6` UAV / `7` radio / `r == 6` và baseline `0.1 W` trong `ack_power_v373.py` |
| `V385-W3-C15` | P2 (MEDIUM) | `LEGACY` | `routing_v312.py`, `event_finish_v383.py` | Vòng lặp re-poison vô hạn trên `route_dist == 127` trong `_v315_purge_dsdv`; trùng dòng gán kênh & tăng `next_pid` thừa |
| `V385-W3-C16` | P1 (HIGH) | `ACTIVE_NEIGHBOR82` | `inject_v67.py` + `inject_pack_v386.py` (mới) | Top-K Data Mule khóa cứng `peer_quota = 15` không hoàn lại slot trống và xoay tie-break theo giây `now // 1e6` |
| `V385-W3-C17` | P1 (HIGH) | `ACTIVE_NEIGHBOR82` | `mac_storage_v383.py` | Eviction ưu tiên `PKT_E2E_ACK` chỉ bảo vệ `active_slot`, có thể đuổi gói đầu đang ở `ST_DIFS`/`ST_BACKOFF` (`active_slot == -1`) |
| `V385-W3-C18` | P1 (HIGH) | `SHARED_CORE` | `mission_v80.py`, `event_finish_v383.py`, `radio_energy_v383.py` | `mission_v80.py:133` ghi đè `ack_tx_power_w = 0.1` phá vỡ kế thừa; `ack_us` ăn nhầm airtime DATA/HELLO khi tắt power control |
| `V385-W3-C19` | P1 (HIGH) | `ACTIVE_NEIGHBOR82` | `source_overlap_v383.py`, `events_v67.py`, `event_finish_v383.py` | Nhân `s.gain` tại thời điểm decode cho toàn bộ năng lượng TX tích lũy xuyên tick blackout |
| `V385-W3-C20` | P2 (MEDIUM) | `SHARED_CORE` | `phy_v67.py` | Oracle NumPy `_in_bo` thiếu kiểm tra biên ngoài lưới Manhattan như Warp `_in_blackout_v67` |
| `V385-W3-C21` | P2 (MEDIUM) | `SHARED_CORE` | `source_overlap_v383.py`, `mac_v67.py` | `busy_rf_w = max(p_ch1, p_ch6, p_ch11)` tính năng lượng nghe RX cho cả kênh trực giao khi `source_multichannel != 0` |
| `V385-W3-C22` | P2 (MEDIUM) | `LEGACY` | `event_finish_v383.py` | Gọi `_frame_airtime_v67` sau khi đã gán `s.state[e, tx] = ST_IDLE` thay vì dùng `finished_us` |
| `V385-W3-C23` | P2 (MEDIUM) | `LEGACY` | `mac_v67.py` | `_sum_interf_v67` luôn đọc kênh main `excl + 2*n_radio` thay vì kênh direct ACK khi `rx_lock_direct_ack != 0` |

---

## Chi Tiết Thiết Kế Sửa Lỗi (`V385-W3-C01` .. `V385-W3-C12`)

### `V385-W3-C01` — Eviction `PKT_DATA` trong `_qpush_v67` làm rò rỉ `pending_valid`, mồ côi `pdr_seq_v308` và vô hiệu trên GCS
- **Mức độ**: `P0 (CRITICAL)` | **Reachability**: `ACTIVE_NEIGHBOR82`
- **Nguyên nhân gốc rễ**:
  1. Khi `cnt >= dims.q_cap`, `ptype == PKT_E2E_ACK` và `dims.neighbor82_v377 != 0`, `_qpush_v67` (`mac_storage_v383.py:78-100`) thu hồi slot `PKT_DATA` mới nhất (`victim_phys`) và xóa `q_used`, nhưng **không giải phóng** slot cửa sổ ứng dụng `s.pending_valid[e, r, p_idx]` (được đăng ký ở `inject_v67.py:512-516` khi `r == victim_src`). Với `window_per_destination = 1` (`runtime_v67.py:87`), `_compute_dirty_dest_v67_lane` (`inject_v67.py:96-105`) thấy `active >= w` nên khóa `dirty_dest[e, r, victim_dst] = 0` trong trọn 10 giây (`PKT_TTL_US`), khiến UAV bị "đen kênh" (blackhole) dù gói bị đuổi chưa từng lên sóng.
  2. Nếu `victim_dst == dims.gcs_id` và `dims.enable_pdr_audit != 0`, gói bị đuổi đã ghi danh vào `pdr_seq_v308` / `pdr_seq` qua `pdr_register_admitted_v384` (`inject_v67.py:507`). Không hủy đăng ký sẽ khiến `reset_world_v67` (`reset_v67.py:58-59`) tính oan là `v313_censored_unreceived_at_reset` và có thể kích hoạt `pdr_invalid` khi ring quay vòng.
  3. Trên GCS (`r == dims.gcs_id`), hàng đợi MAC chỉ chứa `PKT_E2E_ACK` (GCS không bao giờ phát `PKT_DATA`), nên vòng lặp tìm `PKT_DATA` luôn thất bại và E2E ACK mới đến tại GCS bị tail-drop hoàn toàn khi đầy hàng đợi.
- **File & hàm cần sửa**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/pdr_v251.py` (thêm `@wp.func pdr_cancel_admitted_v386`, sau dòng 37).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py` (`_qpush_v67`, dòng 71–103; phối hợp với `V385-W3-C17`).
- **Bản vá cụ thể**:
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/pdr_v251.py ---
@wp.func
def pdr_cancel_admitted_v386(s: NetworkBuffersV67, e: int, src: int, seq: int, expiry: int):
    """Giải phóng mục cohort khi gói DATA bị đuổi khỏi hàng đợi nguồn trước khi truyền."""
    if seq <= 0:
        return
    if s.pdr_cohort_v308_enabled[e] != 0:
        total = s.pdr_offer_idx[e, src]
        count = wp.min(total, PDR_RING_V308)
        for back in range(count):
            slot = (total - 1 - back) & PDR_RING_MASK_V308
            if s.pdr_seq_v308[e, src, slot] == seq and s.pdr_expiry_v308[e, src, slot] == expiry:
                s.pdr_seq_v308[e, src, slot] = 0
                s.pdr_expiry_v308[e, src, slot] = 0
                return
        return
    born = expiry - PKT_TTL_US
    bucket = (born / PDR_BUCKET_US) % PDR_RING_V67
    if s.pdr_seq[e, src, bucket] == seq and s.pdr_expiry[e, src, bucket] == expiry:
        s.pdr_seq[e, src, bucket] = 0
        s.pdr_expiry[e, src, bucket] = 0
```
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py ---
# Import thêm: from .pdr_v251 import pdr_cancel_admitted_v386
# Helper giải phóng pending + PDR khi evict DATA nguồn (đặt trước _qpush_v67):
@wp.func
def _release_evicted_data_v386(s: NetworkBuffersV67, dims: SimDimsV67, e: int, r: int, victim_phys: int):
    v_src = int(s.q_src[e, r, victim_phys])
    v_dst = int(s.q_dst[e, r, victim_phys])
    v_seq = int(s.q_seq[e, r, victim_phys])
    v_exp = int(s.q_expiry[e, r, victim_phys])
    if r == v_src and r < dims.n_uav and v_dst >= 0 and v_dst < dims.n_radio and v_dst != r:
        w = dims.p_cap // dims.n_uav
        base = (v_dst if v_dst < r else (v_dst - 1)) * w
        for j in range(w):
            idx = base + j
            if (s.pending_valid[e, r, idx] != wp.uint8(0)
                    and int(s.pending_seq[e, r, idx]) == v_seq
                    and int(s.pending_dst[e, r, idx]) == v_dst):
                s.pending_valid[e, r, idx] = wp.uint8(0)
                s.pending_seq[e, r, idx] = -1
                s.pending_dst[e, r, idx] = wp.int8(-1)
                s.pending_expiry[e, r, idx] = 0
                s.pending_entries[e, r, idx] = wp.uint8(0)
                break
        if dims.enable_pdr_audit != 0 and v_dst == dims.gcs_id:
            pdr_cancel_admitted_v386(s, e, r, v_seq, v_exp)
```
Trong `_qpush_v67` (kết hợp bảo vệ slot tranh chấp của `V385-W3-C17`):
```python
        if cnt >= dims.q_cap and ptype == PKT_E2E_ACK and dims.neighbor82_v377 != 0:
            protected_phys = _protected_contending_slot_v386(s, dims, e, r)
            victim_pos = int(-1)
            victim_phys = int(-1)
            # 1) Trên UAV: ưu tiên đuổi PKT_DATA mới nhất không hoạt động & không đang tranh chấp
            for p in range(cnt - 1, -1, -1):
                ph = int(s.q_order[e, r, p])
                if (s.q_used[e, r, ph] != wp.uint8(0)
                        and int(s.q_type[e, r, ph]) == PKT_DATA
                        and ph != int(s.active_slot[e, r])
                        and ph != protected_phys):
                    victim_pos = p
                    victim_phys = ph
                    break
            # 2) Trên GCS (r == dims.gcs_id, không có PKT_DATA): đuổi PKT_E2E_ACK cũ nhất
            #    (ưu tiên cùng dst hoặc hết hạn) không hoạt động để ACK mới không bị tail-drop.
            if victim_pos < 0 and r == dims.gcs_id:
                for p in range(cnt):
                    ph = int(s.q_order[e, r, p])
                    if (s.q_used[e, r, ph] != wp.uint8(0)
                            and int(s.q_type[e, r, ph]) == PKT_E2E_ACK
                            and ph != int(s.active_slot[e, r])
                            and ph != protected_phys):
                        victim_pos = p
                        victim_phys = ph
                        break
            if victim_pos >= 0:
                if int(s.q_type[e, r, victim_phys]) == PKT_DATA:
                    _release_evicted_data_v386(s, dims, e, r, victim_phys)
                s.q_used[e, r, victim_phys] = wp.uint8(0)
                for p in range(victim_pos, cnt - 1):
                    s.q_order[e, r, p] = s.q_order[e, r, p + 1]
                cnt -= 1
                s.q_count[e, r] = wp.uint8(cnt)
                wp.atomic_add(s.stats_drop, e, 1)
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `pdr_v251.py` tăng 79 -> ~98 LOC; `mac_storage_v383.py` tăng 208 -> ~265 LOC. Không thay đổi ABI mảng, không ảnh hưởng chế độ `neighbor82_v377 == 0`. `pdr_gcs_offered` vẫn giữ nguyên (phản ánh đúng tổng số gói ứng dụng đã đưa xuống nên PDR đầu-cuối không bị thổi phồng).
- **Regression Test thực chất**:
  - Tạo `WarpCompressedRadioNetworkV67(..., q_cap=4, window_per_destination=1, routing_profile='neighbor82', neighbor82_v377=True, enable_peer_telemetry=True, pdr_cohort_v308_optin=True)`.
  - Bơm 4 gói `PKT_DATA` (bao gồm 1 gói từ UAV 0 -> GCS qua `inject_compact3`) làm đầy hàng đợi UAV 0, sau đó đẩy 1 `PKT_E2E_ACK` vào hàng đợi UAV 0 qua giao nhận thật (nhận 1 gói DATA từ UAV 1).
  - Kiểm tra sau eviction: (1) `pending_valid[0, 0, gcs_slot] == 0`, (2) gọi `compute_dirty_dest_v67` trả về `dirty_dest[0, 0, gcs_id] == 1` ngay lập tức (fail trên V385 vì bị khóa = 0 trong 10s), (3) `pdr_seq_v308` không còn mục mồ côi của gói bị evict và sau `reset()` `v313_censored_unreceived_at_reset == 0`, (4) lấp đầy hàng đợi GCS bằng 4 `PKT_E2E_ACK` cũ rồi gửi thêm 1 DATA mới tới GCS, xác nhận GCS đẩy được `PKT_E2E_ACK` mới nhất vào hàng đợi (fail trên V385 vì `q_pid` mới bị drop).

---

### `V385-W3-C02` — Lệch thứ tự sự kiện đồng thời theo ID radio trong `events_v67.py`
- **Mức độ**: `P1 (HIGH)` | **Reachability**: `ACTIVE_NEIGHBOR82`
- **Nguyên nhân gốc rễ**:
  - Trong `events_v67.py:229-304`, một vòng lặp duy nhất `for r in range(dims.n_radio)` xử lý tuần tự cho từng radio `r`: `source_listen_poll_due`, `dsdv_purge_due`, `hello_due`, `_finish_tx_v67`, `_v316_finish_source_direct_ack`, và `_v316_start_source_direct_ack`. Khi radio `r1 < r2` cùng có sự kiện tại `t_min`, `_v316_start_source_direct_ack` của `r1` thay đổi trạng thái kênh/đóng băng `ST_BACKOFF` trước khi `_finish_tx_v67` của `r2` hoàn tất hoặc trước khi `source_listen_poll_due` của `r2` đọc CCA. Tương tự trong vòng lặp 2 (`events_v67.py:306-411`), `_arm_idle_v67` chạy ngay trong cùng vòng với `_start_v67`, khiến radio `r1 < r2` có thể tự arm ở trạng thái kênh chưa cập nhật khung mới của `r2`.
- **File & hàm cần sửa**:
  - **Tạo module mới** `research/zhang_xue/src/zhang_xue/gpu/kernels/event_phases_v386.py` (~170 LOC) chứa 4 pha tách biệt hoàn toàn theo bất biến rời rạc:
    - **Phase 1 (`_phase1_finishes_v386`)**: Hoàn tất toàn bộ truyền phát kết thúc tại `t_min` (`_finish_tx_v67` và `_v316_finish_source_direct_ack` trên mọi `r`) để giải phóng kênh vật lý trước khi bất kỳ kiểm tra CCA/bắt đầu truyền mới nào chạy.
    - **Phase 2 (`_phase2_timers_and_polls_v386`)**: Chạy `source_listen_poll_due` (nhìn thấy trạng thái kênh sau khi mọi frame kết thúc tại `t_min` đã rút khỏi sóng), `dsdv_purge_due`, `dsdv_waiting_poll`, `hello_due`, và `ST_WAIT_ACK` / `wait_ack_deadline` timeouts.
    - **Phase 3 (`_phase3_starts_v386`)**: Tính `ready_mask = _prepare_starts_v93(...)` trên ảnh chụp kênh đồng bộ, sau đó khởi chạy toàn bộ `ST_BACKOFF`/`ST_SIFS` (`_start_v67`) và `direct_ack_due` (`_v316_start_source_direct_ack`) trên mọi `r`.
    - **Phase 4 (`_phase4_arm_idle_v386`)**: Gọi `_arm_idle_v67` trên mọi `r` sau khi toàn bộ các bộ phát mới tại `t_min` đã lên sóng.
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py` (dòng 229–411): gọi 4 pha tuần tự.
- **Bản vá cụ thể**:
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py (thay dòng 229-411) ---
            _phase1_finishes_v386(s, dims, e, t_min, noise_w, snr_th)
            _phase2_timers_and_polls_v386(s, dims, e, t_min, tx_p, cca_th)
            ready_mask = _prepare_starts_v93(s, dims, e, t_min, tx_p, cca_th)
            _phase3_starts_v386(s, dims, e, t_min, tx_p, cca_th, noise_w, snr_th, ready_mask)
            _phase4_arm_idle_v386(s, dims, e, t_min, tx_p, cca_th)
```
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/event_phases_v386.py (trích cốt lõi) ---
@wp.func
def _phase1_finishes_v386(
    s: NetworkBuffersV67, dims: SimDimsV67, e: int, t_min: int, noise_w: float, snr_th: float,
):
    for r in range(dims.n_radio):
        if s.radio_alive[e, r] == wp.uint8(0):
            continue
        if s.deadline[e, r] == t_min and (int(s.state[e, r]) == ST_TX or int(s.state[e, r]) == ST_TX_ACK):
            _finish_tx_v67(s, dims, e, r, noise_w, snr_th)
        if dims.route_mode == 2:
            for ack_k in range(SOURCE_PHY_ACK_CAP):
                ack_index = r + ack_k * dims.n_radio
                if s.direct_ack_end[e, ack_index] == t_min:
                    _v316_finish_source_direct_ack(s, dims, e, r, ack_k, noise_w, snr_th)
```
*(Phase 2 xử lý `source_listen_poll_due`, `dsdv_purge_due`, `waiting_poll`, `hello_due`, và `ST_WAIT_ACK`/`wait_ack_deadline` timeouts; Phase 3 xử lý `ST_BACKOFF`/`ST_SIFS` dùng `ready_mask` và `direct_ack_due`; Phase 4 gọi `_arm_idle_v67` cho toàn bộ `r`.)*
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `events_v67.py` giảm từ 479 LOC xuống ~320 LOC (`<= 500 LOC`); `event_phases_v386.py` ~185 LOC (`<= 500 LOC`). Mọi vòng lặp đều chạy nội bộ trong cùng 1 Warp thread `e`, không phát sinh race condition.
- **Regression Test thực chất**:
  - Thiết lập 2 môi trường đối xứng hoàn toàn về hình học & kênh (chỉ hoán vị chỉ số radio `0 <-> 2`) tại cùng `t_min`: một radio có `direct_ack_due == t_min`, radio kia có `ST_TX` kết thúc tại `t_min` và radio thứ 3 đang `ST_BACKOFF` có `source_listen_poll_due == t_min`.
  - Xác nhận kết quả sau 1 bước MAC bất biến hoàn toàn dưới phép hoán vị chỉ số radio (cùng số frame giải mã, cùng trạng thái backoff/frozen). Trên V385 hiện tại, hoán vị ID làm đổi trạng thái đóng băng do `direct_ack_due` của `r=0` chạy trước `_finish_tx_v67` của `r=2`.

---

### `V385-W3-C03` — Direct PHY ACK vi phạm bán song công trong Neighbor82, tự nhiễu và làm `tx_airtime > dt_s`
- **Mức độ**: `P1 (HIGH)` | **Reachability**: `ACTIVE_NEIGHBOR82`
- **Nguyên nhân gốc rễ**:
  1. Ở `event_finish_v383.py:250-257`, nhánh `if dims.route_mode == 2:` luôn gọi `_v324_enqueue_source_phy_ack` bất kể `dims.neighbor82_v377 != 0`, bỏ qua quy tắc bán song công vật lý: một radio đang ở `ST_TX` vẫn có thể nhận frame và phát đồng thời direct ACK sidecar trên cùng transceiver.
  2. Trong `source_overlap_v383.py:31, 36`, `_accumulate_rf_v383` chỉ loại trừ `(target == other and kind == 0)` hoặc `(target == other and kind == 1 + k)`, nên main TX (`kind == 0`) và direct ACK (`kind >= 1`) của **cùng một radio** tự cộng công suất TX vào `rx_rf_exposure_v383` của nhau (tự nhiễu với chính mình ở cự ly 0 m).
  3. Cộng dồn airtime của main TX và direct ACK sidecar vào `s.tx_airtime[e, r]` làm `tx_airtime` có thể vượt quá `duration_us` (`1_000_000 µs`).
- **File & hàm cần sửa**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py` (`_finish_tx_v67`, dòng 150–162 và 250–268).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py` (`_accumulate_rf_v383`, dòng 26–38).
- **Bản vá cụ thể**:
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py ---
# 1) Tại vòng lặp RX (dòng 150): trong Neighbor82 (bán song công vật lý),
#    radio đang ST_TX hoặc ST_TX_ACK không thể giải mã khung đến.
            if dims.route_mode == 2:
                if is_hello == 0 and rx != nh:
                    continue
                if dims.neighbor82_v377 != 0:
                    rx_st = int(s.state[e, rx])
                    if rx_st == ST_TX or rx_st == ST_TX_ACK:
                        continue

# 2) Tại nhánh phát hop ACK (dòng 250):
#    Chỉ dùng direct PHY ACK sidecar cho chế độ UavNetSim DSDV thuần (neighbor82_v377 == 0).
#    Trong Neighbor82 (neighbor82_v377 != 0), hop ACK đi qua máy trạng thái bán song công ST_SIFS -> ST_TX_ACK.
            if ack_eligible != 0:
                rst = int(s.state[e, rx])
                if dims.route_mode == 2 and dims.neighbor82_v377 == 0:
                    _v324_enqueue_source_phy_ack(
                        s, dims, e, rx, tx, int(s.q_pid[e, tx, slot]),
                        int(s.dsdv_purge_due[e, tx + 2 * dims.n_radio]),
                    )
                elif rst == ST_IDLE or rst == ST_DIFS or rst == ST_BACKOFF:
                    if rst == ST_BACKOFF:
                        rem = s.deadline[e, rx] - s.now[e]
                        s.backoff_rem[e, rx] = rem if rem > 0 else 0
                        s.frozen[e, rx] = wp.uint8(1)
                    s.ack_dst[e, rx] = wp.int8(tx)
                    s.ack_pid[e, rx] = s.q_pid[e, tx, slot]
                    s.dsdv_purge_due[e, rx + 4 * dims.n_radio] = s.dsdv_purge_due[e, tx + 2 * dims.n_radio]
                    s.state[e, rx] = wp.int8(ST_SIFS)
                    s.deadline[e, rx] = s.now[e] + dims.sifs_us
```
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py (dòng 26-38) ---
# Chặn tự nhiễu giữa các khung đồng thời trên cùng radio (chế độ UavNetSim DSDV)
                for other in range(n):
                    if s.radio_alive[e, other] == wp.uint8(0) or other == target:
                        continue
                    power = float(0.0)
                    st = int(s.state[e, other])
                    if st == ST_TX or st == ST_TX_ACK:
                        och = int(s.dsdv_purge_due[e, other + 2 * n])
                        if dims.source_multichannel == 0 or wp.abs(ch - och) < 5:
                            power += _v337_main_tx_w(s, dims, e, other, tx_p)
                    for k in range(cap):
                        if s.direct_ack_end[e, other + k * n] != NEVER_US:
                            och = int(s.dsdv_purge_due[e, other + (3 if k == 0 else 4 + k) * n])
                            if dims.source_multichannel == 0 or wp.abs(ch - och) < 5:
                                power += ack_tx_w_v383(dims, tx_p)
                    s.rx_rf_exposure_v383[e, n + frame * n + other] += power * dt
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `event_finish_v383.py` 293 -> ~300 LOC; `source_overlap_v383.py` giữ nguyên quy mô. Chế độ UavNetSim DSDV (`neighbor82_v377 == 0`) giữ nguyên sidecar theo `third_party/UavNetSim` nhưng không còn lỗi tự nhiễu ở cùng node. Chế độ Neighbor82 tuân thủ tuyệt đối bán song công IEEE 802.11 (`tx_airtime <= duration_us`).
- **Regression Test thực chất**:
  - Chạy kịch bản Neighbor82 tải cao (6 UAV gửi liên tục tới GCS + peer) trong 10 bước 1s: xác nhận `direct_ack_end` luôn là `NEVER_US`, `np.all(tx_airtime <= 1_000_000)`, và khi UAV `rx` đang `ST_TX` một gói DATA đến `rx` không thể giải mã/gửi ACK chồng lấn.
  - Chạy kịch bản DSDV (`neighbor82_v377=False`) ép 1 node phát đồng thời main TX và direct ACK: xác nhận `rx_rf_exposure_v383` tại chỉ số `other == target` bằng `0.0` (fail trên V385).

---

### `V385-W3-C04` — `_v316_start_source_direct_ack` cắt ngay `ST_DIFS`/`ST_BACKOFF`, bỏ qua lưới `source_listen_poll_due`
- **Mức độ**: `P1 (HIGH)` | **Reachability**: `ACTIVE_NEIGHBOR82` (và DSDV mode-2)
- **Nguyên nhân gốc rễ**:
  - Trong `mac_v67.py:251-258`, khi một khung DATA/HELLO lên sóng ở `route_mode == 2`, các radio đang nghe (`ST_DIFS`/`ST_BACKOFF`) được đặt lịch `source_listen_poll_due[e, rx] = min(cur, s.now[e] + 1)` để mô phỏng vòng lặp `CsmaCa.listen()` 1 µs và `wait_idle_channel()` 20 µs của `UavNetSim/mac/csma_ca.py:188-209`.
  - Ngược lại, `_v316_start_source_direct_ack` (`event_queue_v383.py:305-317`) lập tức đẩy `listener` về `ST_IDLE`, đóng băng `backoff_rem` tại `s.now[e]` và **không** đặt `source_listen_poll_due[e, listener + dims.n_radio]` (`20 µs` wait_idle_channel), khiến listener có thể re-arm ngay ở sự kiện kế tiếp thay vì chờ lưới 20 µs của UavNetSim.
- **File & hàm cần sửa**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py` (`_v316_start_source_direct_ack`, dòng 305–317).
- **Bản vá cụ thể**:
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py (dòng 305-317) ---
        for listener in range(dims.n_radio):
            if listener == tx or s.radio_alive[e, listener] == wp.uint8(0):
                continue
            rst = int(s.state[e, listener])
            if (rst == ST_DIFS or rst == ST_BACKOFF) and _busy_v67(
                s, dims, e, listener, tx_p, cca_th
            ) != 0:
                if dims.route_mode == 2:
                    # Khớp UavNetSim CsmaCa.listen() 1 us + wait_idle_channel() 20 us
                    due = s.now[e] + 1
                    if due < s.source_listen_poll_due[e, listener]:
                        s.source_listen_poll_due[e, listener] = due
                else:
                    if rst == ST_BACKOFF:
                        rem = s.deadline[e, listener] - s.now[e]
                        s.backoff_rem[e, listener] = rem if rem > 0 else 0
                        s.frozen[e, listener] = wp.uint8(1)
                    s.state[e, listener] = wp.int8(ST_IDLE)
                    s.deadline[e, listener] = NEVER_US
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `event_queue_v383.py` tăng 418 -> ~425 LOC (`<= 500 LOC`). Thống nhất 100% cơ chế cảm nhận kênh bận giữa `_start_v67` và `_v316_start_source_direct_ack`.
- **Regression Test thực chất**:
  - Tạo mạng mode-2 với 3 radio: radio 0 vừa gửi xong DATA tới radio 1 (radio 1 phát direct ACK sau SIFS = 10 µs), trong khi radio 2 đang ở `ST_BACKOFF` với `deadline = t_ack_start + 5 µs`.
  - Xác nhận tại `t_ack_start`, radio 2 chưa bị cắt về `ST_IDLE` ngay mà đặt `source_listen_poll_due[0, 2] == t_ack_start + 1`, rồi tại `t_ack_start + 1` mới chuyển sang `ST_IDLE` và kích hoạt `source_listen_poll_due[0, 2 + n_radio] == t_ack_start + 1 + slot_us` (fail trên V385 vì `source_listen_poll_due` vẫn là `NEVER_US`).

---

### `V385-W3-C05` — `debit_actual_radio_v383` dùng `total_us` cộng dồn thay vì `tx_union_us` khi tính năng lượng nghe/RX
- **Mức độ**: `P1 (HIGH)` | **Reachability**: `ACTIVE_NEIGHBOR82` (và DSDV mode-2)
- **Nguyên nhân gốc rễ**:
  - Trong `radio_energy_v383.py:39`, `listen_s = wp.max(0.0, dt_s - float(total_us) * 1.e-6)` lấy `total_us = net.tx_airtime[e, u]` là **tổng cộng dồn** (additive) của main TX và các direct ACK sidecar chồng lấn (có thể lớn hơn `tx_union_us` và thậm chí lớn hơn `dt_s`), trong khi `rx_decoded_airtime_us` (`source_overlap_v383.py:67, 86-102`) lại được tích lũy theo **hợp khoảng thời gian** (`not rx_txing`). Hệ quả là `listen_s` bị trừ hai lần cho khoảng chồng lấn -> tính thiếu năng lượng nghe/RX (`idle_w` và `rx_w`).
- **File & hàm cần sửa**:
  - `research/zhang_xue/src/zhang_xue/gpu/state_v67.py` & `layout_v67.py` (thêm buffer `tx_union_airtime_us`: `(n_radio,)`, `int32`; zero trong `reset_v67.py`, `runtime_v67.py`, `events_v67.py`).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py` (cộng `dt` vào `s.tx_union_airtime_us[e, rx]` khi `rx_txing` là `True`, dòng 96).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py` (dòng 38–45): dùng `tx_union_us` (với `route_mode == 2`) để tính `listen_s`.
- **Bản vá cụ thể**:
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py (dòng 96) ---
            if rx_txing:
                s.tx_union_airtime_us[e, rx] += dt
            elif dims.radio_listen_energy != 0:
                ...
```
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py (dòng 38-45) ---
    if dims.radio_listen_energy != 0:
        tx_busy_us = net.tx_union_airtime_us[e, u] if dims.route_mode == 2 else total_us
        listen_s = wp.max(0.0, dt_s - float(tx_busy_us) * 1.e-6)
        decoded_s = wp.min(listen_s, wp.max(0.0, float(net.rx_decoded_airtime_us[e, u]) * 1.e-6))
        listen_j = idle_w * listen_s + (rx_w - idle_w) * decoded_s
        net.radio_listen_energy_j[e, u] = listen_j
        joules += listen_j
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `radio_energy_v383.py` 56 -> ~62 LOC; `source_overlap_v383.py` tăng 2 LOC. Bảo toàn bất biến vật lý `tx_union_airtime_us + rx_decoded_airtime_us <= duration_us` và `listen_s + tx_union_s == dt_s` chính xác tuyệt đối.
- **Regression Test thực chất**:
  - Chạy kịch bản mode-2 có 1 main TX (500 µs) và 2 direct ACK sidecar (mỗi cái 120 µs) chồng lấn hoàn toàn trong cùng khoảng 500 µs (`total_us = 740 µs`, `tx_union_us = 500 µs`) với `idle_w = 0.2 W`, `rx_w = 0.25 W`, `dt_s = 1.0`.
  - Xác nhận `radio_listen_energy_j == 0.2 * (1.0 - 500e-6)` (sai số `< 1e-7 J`). Trên V385 hiện tại, giá trị bị hụt mất `0.2 * 240e-6 = 4.8e-5 J`.

---

### `V385-W3-C06` — Radio chết giữa chừng (`radio_alive == 0`) vẫn gây nhiễu vĩnh viễn trong `source_overlap_v383.py`
- **Mức độ**: `P1 (HIGH)` | **Reachability**: `SHARED_CORE`
- **Nguyên nhân gốc rễ**:
  - `_accumulate_rf_v383` (`source_overlap_v383.py:26-38`) và `_source_overlap_energy_v384` (`source_overlap_v383.py:71-95`) không kiểm tra `s.radio_alive[e, other] == wp.uint8(0)` và cũng không dọn `state`/`direct_ack_end` khi radio bị tắt pin giữa 2 tick MAC (`events_v67.py:163-191` chỉ dọn `rx_lock`). Vì bộ lập lịch `events_v67.py:195, 230` bỏ qua mọi radio có `radio_alive == 0`, một radio chết đúng lúc đang `ST_TX` hoặc đang phát direct ACK sẽ giữ trạng thái TX mãi mãi, bơm nhiễu ma liên tục và khóa `busy_rf_w >= cca_th` cho toàn bộ các UAV còn sống.
- **File & hàm cần sửa**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py` (`_accumulate_rf_v383` dòng 15 & 26; `_source_overlap_energy_v384` dòng 71 & 103).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py` (đầu `step_v67`, dòng 155–170): dọn dẹp trạng thái TX/ACK của radio đã chết (`radio_alive[e, r] == 0`) ngay đầu tick.
- **Bản vá cụ thể**:
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py ---
# 1) Trong _accumulate_rf_v383:
        for target in range(n):
            if s.radio_alive[e, target] == wp.uint8(0):
                continue
            ...
                for other in range(n):
                    if s.radio_alive[e, other] == wp.uint8(0) or other == target:
                        continue
# 2) Trong _source_overlap_energy_v384 (dòng 71 và 103):
            for other in range(n):
                if s.radio_alive[e, other] == wp.uint8(0):
                    continue
                ...
            for target in range(n):
                if target == rx or s.radio_alive[e, target] == wp.uint8(0):
                    continue
```
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py (đầu vòng lặp khởi tạo r) ---
            if s.radio_alive[e, r] == wp.uint8(0):
                s.state[e, r] = wp.int8(ST_IDLE)
                s.deadline[e, r] = NEVER_US
                s.wait_ack_deadline[e, r] = NEVER_US
                for ack_k in range(SOURCE_PHY_ACK_CAP):
                    s.direct_ack_due[e, r + ack_k * dims.n_radio] = NEVER_US
                    s.direct_ack_end[e, r + ack_k * dims.n_radio] = NEVER_US
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: Tăng ~8 LOC trong `source_overlap_v383.py` và ~7 LOC trong `events_v67.py` (đã có dư địa lớn sau khi tách `event_phases_v386.py`). Đảm bảo radio hết pin không bao giờ rò rỉ RF hay chiếm dụng kênh.
- **Regression Test thực chất**:
  - Đặt radio 0 đang ở trạng thái `ST_TX` (với `deadline = now + 500`) và `direct_ack_end[0, 0] = now + 120`, sau đó tắt `radio_alive[0, 0] = 0` rồi chạy `net.step(duration_us=100_000)` với radio 1 gửi DATA sang radio 2.
  - Xác nhận: `rx_rf_exposure_v383` từ `other=0` bằng `0.0`, `rx_decoded_airtime_us` của radio 1/2 không bị đội lên `100_000 µs`, và gói DATA từ 1->2 giải mã thành công (fail hoàn toàn trên V385).

---

### `V385-W3-C07` — Vi phạm tính đối xứng kênh `G(i,j) == G(j,i)` trong `compute_channel_gain_v67`
- **Mức độ**: `P1 (HIGH)` | **Reachability**: `ACTIVE_NEIGHBOR82`
- **Nguyên nhân gốc rễ**:
  - Trong `phy_v67.py:171-238`, mỗi thread `(e, i)` duyệt toàn bộ `j in range(n_radio)` và gọi `_segment_hits_rect3d_height_v251(xi, yi, zi, xj, yj, zj, ...)` (và tương tự cho trụ/diffraction) theo hướng `i -> j`. Trong số học dấu phẩy động `float32`, phép tính giao tia `(p_i, p_j)` không nhất thiết khớp bit với `(p_j, p_i)` khi tia lướt sát biên tòa nhà (phản ví dụ đã kiểm chứng: hộp `(500, 500, 20, 20, 75)`, `p_i=[439.05, 502.05, 71.85]`, `p_j=[504.70, 466.70, 76.90]` cho `hit(i->j)=1`, `hit(j->i)=0`), phá vỡ định lý tương hỗ điện từ `G(i, j) == G(j, i)` và làm lệch kết quả với oracle NumPy `compute_channel_gain_v67_np` (`phy_v67.py:73, 123-124`).
- **File & hàm cần sửa**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py` (`_compute_channel_gain_v67_lane`, dòng 180–238).
- **Bản vá cụ thể**:
  - Chuẩn hóa thứ tự hai đầu mút đoạn thẳng theo chỉ số nhỏ hơn (`a_idx = min(i, j)`, `b_idx = max(i, j)`) ngay trong thread `(e, i)` **mà vẫn giữ nguyên quyền sở hữu ghi riêng hàng `gain[e, i, j]` (zero write-race!)**. Cả hai luồng `(e, i)` và `(e, j)` sẽ gọi chính xác cùng hàm với cùng thứ tự toán hạng `(p_lo, p_hi)`, đảm bảo bit-for-bit `gain[e, i, j] == gain[e, j, i]`!
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py (dòng 180-238) ---
        for j in range(n_radio):
            if j == i or alive[e, j] == wp.uint8(0) or bo_i == 1:
                gain[e, i, j] = 0.0
                continue
            xj, yj, zj = pos[e, j, 0], pos[e, j, 1], pos[e, j, 2]
            if _in_blackout_v67(xj, yj, grid_w, cell_size_m, blackout_xy, n_bo, blackout_r, e * bo_stride, bo_stride, blackout_shape_id) == 1:
                gain[e, i, j] = 0.0
                continue
            # Chuẩn hóa cặp điểm (p0, p1) theo thứ tự chỉ số (min(i,j), max(i,j))
            # để đảm bảo bit-exact reciprocity G(i,j) == G(j,i) mà không gây write-race.
            x0, y0, z0 = (xi, yi, zi) if i < j else (xj, yj, zj)
            x1, y1, z1 = (xj, yj, zj) if i < j else (xi, yi, zi)
            dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
            dist = wp.max(1.0, wp.sqrt(dx * dx + dy * dy + dz * dz))
            n_blocks = int(0)
            a = dx * dx + dy * dy
            roof_db = float(0.0)
            horizontal = wp.sqrt(a)
            for b in range(n_bld):
                bx, by, br, bh = buildings[e * b_stride + b, 0], buildings[e * b_stride + b, 1], buildings[e * b_stride + b, 2], buildings[e * b_stride + b, 3]
                if obstacle_model_id == 3:
                    if bh < 0.0:
                        roof_db = wp.max(roof_db, _roof_loss_rect_v250(x0, y0, z0, dx, dy, dz, horizontal, bx, by, br, -bh, _rectangle_height_v251(buildings, e * b_stride + b)))
                    continue
                if bh < 0.0:
                    if _segment_hits_rect3d_height_v251(x0, y0, z0, x1, y1, z1, bx, by, br, -bh, _rectangle_height_v251(buildings, e * b_stride + b)) != 0:
                        n_blocks += 1
                        if obstacle_model_id != 1:
                            break
                    continue
                fx, fy = x0 - bx, y0 - by
                if a < 1.0e-9:
                    if fx * fx + fy * fy <= br * br and wp.min(z0, z1) <= bh and wp.max(z0, z1) >= 0.0:
                        n_blocks += 1
                        if obstacle_model_id != 1:
                            break
                    continue
                bb = 2.0 * (fx * dx + fy * dy)
                cc = fx * fx + fy * fy - br * br
                disc = bb * bb - 4.0 * a * cc
                if disc < 0.0:
                    continue
                sd = wp.sqrt(disc)
                t_lo = wp.max(0.0, wp.min((-bb - sd) / (2.0 * a), (-bb + sd) / (2.0 * a)))
                t_hi = wp.min(1.0, wp.max((-bb - sd) / (2.0 * a), (-bb + sd) / (2.0 * a)))
                if t_lo <= t_hi:
                    z_lo, z_hi = z0 + t_lo * dz, z0 + t_hi * dz
                    if wp.min(z_lo, z_hi) <= bh and wp.max(z_lo, z_hi) >= 0.0:
                        n_blocks += 1
                        if obstacle_model_id != 1:
                            break
            ...
            gain[e, i, j] = g
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `phy_v67.py` chỉ tăng +4 LOC (278 -> ~282 LOC). Không đổi chữ ký kernel, không tạo xung đột ghi đa luồng trên GPU, và đảm bảo khớp tuyệt đối với `compute_channel_gain_v67_np` (vốn luôn duyệt `i < j`).
- **Regression Test thực chất**:
  - Dùng chính phản ví dụ tòa nhà hộp `(500.0, 500.0, 20.0, -20.0)` với chiều cao `75.0`, `p_i = [439.05, 502.05, 71.85]`, `p_j = [504.70, 466.70, 76.90]`, chạy `compute_channel_gain_v67` trên cả `binary_nlos`, `uavnetsim_a2a`, `rooftop_knife_edge` và 1000 cặp điểm ngẫu nhiên sát biên.
  - Khẳng định `np.array_equal(gain, np.swapaxes(gain, 1, 2))` (bit-exact `G[e, i, j] == G[e, j, i]`). Fail ngay lập tức trên V385 với phản ví dụ trên.

---

### `V385-W3-C08` — `mac_delivery_v383.py` đếm sai `novel_evidence` và phóng đại 256× `gcs_max_gain_v364`/`peer_max_gain_v364` ở chế độ Q8 EWMA
- **Mức độ**: `P1 (HIGH)` | **Reachability**: `SHARED_CORE`
- **Nguyên nhân gốc rễ**:
  - Khi `dims.aoi_ewma != 0` (chế độ mặc định bắt buộc trong `runtime_v67.py:131`), `sense_batch_v67` (`inject_v67.py:64-77`) lưu `ledger_pos`/`ledger_neg` theo định dạng cố định Q8 (`round(ep * 256.0)`) có suy giảm theo thời gian `exp(-aoi_eta * dt)`.
  - Trong `mac_delivery_v383.py:181`, điều kiện `if new_info != 0 and (int(np_v) > old_pos or int(nn_v) > old_neg):` loại bỏ oan các mẫu mới (`gen > old_g`) khi suy giảm EWMA khiến tổng `np_v <= old_pos` dù có bằng chứng mới.
  - Nghiêm trọng hơn, các dòng `196-203` lấy trực tiếp hiệu thô Q8 (`int(np_v) - prev_pmax`) cộng thẳng vào biến nguyên `gcs_max_gain_v364` / `peer_max_gain_v364`, làm phồng chỉ số lên **256 lần** (1 quan sát mới cộng +256 thay vì +1)!
- **File & hàm cần sửa**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py` (`_deliver_data_v67`, dòng 155–204).
- **Bản vá cụ thể**:
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py (dòng 180-204) ---
                # Khi dims.aoi_ewma != 0, mỗi bản ghi mới (gen > old_g -> new_info == 1)
                # là một quan sát mới dù giá trị Q8 có thể thấp hơn do suy giảm theo thời gian.
                # Đồng thời quy đổi hiệu Q8 (scale 256) về đơn vị đếm nguyên (round-half-up)
                # để không phóng đại 256x gcs_max_gain_v364 / peer_max_gain_v364.
                novel_ok = (new_info != 0) if dims.aoi_ewma != 0 else (
                    new_info != 0 and (int(np_v) > old_pos or int(nn_v) > old_neg)
                )
                if novel_ok:
                    if rx == dims.gcs_id:
                        wp.atomic_add(s.gcs_novel_evidence_v362, e, 1)
                    else:
                        wp.atomic_add(s.peer_novel_evidence_v364, e, 1)
                    prev_pmax = old_pos
                    prev_nmax = old_neg
                    for other in range(dims.n_uav):
                        if other != org and int(s.ledger_gen[e, rx, other, cid]) >= 0:
                            prev_pmax = wp.max(prev_pmax, int(s.ledger_pos[e, rx, other, cid]))
                            prev_nmax = wp.max(prev_nmax, int(s.ledger_neg[e, rx, other, cid]))
                    raw_gain_pos = wp.max(0, int(np_v) - prev_pmax)
                    raw_gain_neg = wp.max(0, int(nn_v) - prev_nmax)
                    if dims.aoi_ewma != 0:
                        # Đổi từ Q8 (x256) sang số đếm tương đương; giữ bảo toàn tối thiểu 1 nếu có tăng Q8 >= 128
                        gain_counts = (raw_gain_pos + raw_gain_neg + 128) // 256
                    else:
                        gain_counts = raw_gain_pos + raw_gain_neg
                    if gain_counts > 0:
                        if rx == dims.gcs_id:
                            wp.atomic_add(s.gcs_max_gain_v364, e, gain_counts)
                        else:
                            wp.atomic_add(s.peer_max_gain_v364, e, gain_counts)
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `mac_delivery_v383.py` 261 -> ~272 LOC (`<= 500 LOC`). Cần đồng thời rà soát `_reward_v79` nếu có hệ số thưởng phụ thuộc `gcs_max_gain_v364` để chắc chắn đơn vị thưởng khớp đúng 1 đơn vị/quan sát (không còn phóng đại 256×).
- **Regression Test thực chất**:
  - Chạy `sense_batch` tại `t=1` (1 phát hiện -> `pos=256`) gửi tới GCS: kiểm tra `gcs_novel_evidence_v362 == 1` và `gcs_max_gain_v364 == 1` (trên V385 là `256` -> fail).
  - Sau đó chạy `sense_batch` tại `t=200` (`exp(-0.02*199) ≈ 0.0187`, 1 phát hiện mới -> `pos ≈ 261` hoặc với `t=1` có 2 phát hiện `pos=512` rồi `t=200` thêm 1 phát hiện `pos ≈ 266 < 512`): gửi tới GCS và kiểm tra `gcs_novel_evidence_v362` tăng thêm `+1` (trên V385 không tăng -> fail).

---

### `V385-W3-C09` — `mission_v80.py` khóa cứng Neighbor82, Power Controls, Listen Energy và V330 vào `device == 'cpu'`
- **Mức độ**: `P1 (HIGH)` | **Reachability**: `ACTIVE_NEIGHBOR82`
- **Nguyên nhân gốc rễ**:
  - `GPUWorldV80Params.validate()` (`mission_v80.py:48-53, 63-64, 69-73, 78-81, 84-86, 94-95, 98-102`) từ chối `device != 'cpu'` cho `neighbor82_v377`, `ack_power_w_v373 != 0.1`, `gcs_hello_power_w_v373 != 0.1`, `radio_listen_energy_v345`, `data_power_control_v343`, và `source_dynamic_phy_v330`, đồng thời cấm kết hợp `neighbor82_v377` với `source_dynamic_phy_v330` mặc dù toàn bộ kernel bên dưới (`events_v67`, `phy_motion_v330`, `radio_energy_v383`, `hello_power_v337`, `data_power_v343`) đều là `@wp.kernel` chạy chuẩn trên cả CPU lẫn CUDA.
- **File & hàm cần sửa**:
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py` (`GPUWorldV80Params.validate`, dòng 48–103).
- **Bản vá cụ thể**:
```python
# --- research/zhang_xue/src/zhang_xue/gpu/mission_v80.py (dòng 48-103) ---
        if self.neighbor82_v377 and (
                self.hello90_only_v369 or not self.obs_schema_v2 or
                self.routing_profile not in ('dsdv', 'neighbor82') or
                not self.hello_power_control_v337):
            raise ValueError("V377 neighbor82 requires 20B decoded HELLO telemetry, mode-2 MAC, and V337 HELLO power control")
        ...
        if self.hello_power_control_v337 and (self.routing_profile not in ('dsdv', 'neighbor82') or self.tx_power_w != 0.1):
            raise ValueError('HELLO power requires mode-2 packet MAC (DSDV or Neighbor82) and 0.1W reference')
        ...
        if self.ack_power_w_v373 != 0.1 and (
            not self.hello_power_control_v337 or not self.data_power_control_v343):
            raise ValueError('V373 ACK opt-in requires HELLO and DATA power controls')
        ...
        if self.gcs_hello_power_w_v373 != 0.1 and not self.hello_power_control_v337:
            raise ValueError('V373 GCS HELLO opt-in requires V337 HELLO RF control')
        ...
        if self.radio_listen_energy_v345:
            if not self.data_power_control_v343:
                raise ValueError("V345 radio listen model requires V343 DATA power opt-in")
            ...
        if self.data_power_control_v343 and not self.hello_power_control_v337:
            raise ValueError("V343 DATA power requires V337 HELLO power control")
        if self.source_dynamic_phy_v330 and (
            not self.zhang_reward_no_shield or
            self.routing_profile not in ("dsdv", "neighbor82") or
            self.obstacle_model != "uavnetsim_a2a"
        ):
            raise ValueError("V330 moving PHY requires Zhang no-shield, UavNetSim A2A, and DSDV or Neighbor82")
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: Giảm nhẹ số dòng trong `mission_v80.py` (~403 -> ~398 LOC). Không còn khóa giả tạo CPU-only; kiểm tra thiết bị hợp lệ vẫn do `wp.get_device(device)` thực hiện nghiêm ngặt (không fallback im lặng nếu CUDA không tồn tại).
- **Regression Test thực chất**:
  - Kiểm tra `GPUWorldV80Params(device='cuda:0', neighbor82_v377=True, routing_profile='neighbor82', obs_schema_v2=True, hello_power_control_v337=True, data_power_control_v343=True, radio_listen_energy_v345=True, ack_power_w_v373=0.5, gcs_hello_power_w_v373=0.5, source_dynamic_phy_v330=True, zhang_force_action=True, zhang_reward_no_shield=True, obstacle_model='uavnetsim_a2a').validate()` không ném `ValueError` (fail trên V385).
  - Chạy thực tế 3 bước trên CPU với `neighbor82_v377=True, source_dynamic_phy_v330=True` (và thêm bài test CPU-vs-CUDA parity khi `wp.is_cuda_available()`), xác nhận không overflow và kết quả khớp.

---

### `V385-W3-C10` — `reset_v67.py:139` vẫn bật `DSDV_WAITING_POLL_US` trong Neighbor82 (14.000 sự kiện rỗng/episode)
- **Mức độ**: `P2 (MEDIUM)` | **Reachability**: `ACTIVE_NEIGHBOR82`
- **Nguyên nhân gốc rễ**:
  - `reset_v67.py:137-138` đã tắt `dsdv_purge_due[e, r]` khi `dims.neighbor82_v377 != 0`, nhưng dòng `139` lại quên điều kiện `and dims.neighbor82_v377 == 0` cho `s.dsdv_purge_due[e, r + dims.n_radio] = DSDV_WAITING_POLL_US`. Do Neighbor82 không dùng DSDV waiting list, `events_v67.py:212-213, 256-258` vẫn đánh thức và chạy no-op mỗi 0.6 s trên 7 radio (~14.000 sự kiện thừa/episode/world), ăn mòn ngân sách `max_events`.
- **File & hàm cần sửa**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py` (dòng 139).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py` (dòng 210–213) & `event_phases_v386.py` (guard `dims.neighbor82_v377 == 0`).
- **Bản vá cụ thể**:
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py (dòng 137-140) ---
            s.dsdv_purge_due[e, r] = (
                DSDV_PURGE_US if (dims.route_mode == 2 and dims.neighbor82_v377 == 0)
                else NEVER_US
            )
            s.dsdv_purge_due[e, r + dims.n_radio] = (
                DSDV_WAITING_POLL_US if (dims.route_mode == 2 and dims.neighbor82_v377 == 0)
                else NEVER_US
            )
```
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py (dòng 210-213) ---
                if dims.route_mode == 2 and dims.neighbor82_v377 == 0:
                    if s.dsdv_purge_due[e, r] < t_min:
                        t_min = s.dsdv_purge_due[e, r]
                    if s.dsdv_purge_due[e, r + dims.n_radio] < t_min:
                        t_min = s.dsdv_purge_due[e, r + dims.n_radio]
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: Không tăng LOC. Chế độ DSDV thuần (`neighbor82_v377 == 0`) giữ nguyên lịch poll `DSDV_WAITING_POLL_US`.
- **Regression Test thực chất**:
  - Khởi tạo mạng Neighbor82 (`neighbor82_v377=True`), kiểm tra ngay sau `reset()` rằng `dsdv_purge_due[:, n_radio:2*n_radio] == NEVER_US` (fail trên V385 vì bằng `600_000`), và bước 1s im lặng (không có DATA, vô hiệu hóa HELLO bằng `hello_due = NEVER_US`) có `event_count == 0` (trên V385 là `>= 7`).

---

### `V385-W3-C11` — Độ lệch 328 µs giữa `hello_rx_at_us` (`t_start`) và `route_expiry` (`t_end + ROUTE_TTL_US`)
- **Mức độ**: `P2 (MEDIUM)` | **Reachability**: `ACTIVE_NEIGHBOR82`
- **Nguyên nhân gốc rễ**:
  - Trong `mac_v67.py:179`, `s.hello_active_at_us[e, tx] = s.now[e]` lưu thời điểm **bắt đầu phát** (`t_start`). Khi khung HELLO82 (dài `328 µs`) giải mã xong tại `t_end = t_start + 328`, `_v377_receive_neighbor_only` (`routing_v312.py:288, 293`) đặt `route_expiry = t_end + ROUTE_TTL_US`, nhưng `hello_rx_at_us = t_start`.
  - Khi kiểm tra điều kiện láng giềng 1-hop trong `_one_hop_allowed_v365` (`one_hop_world_v365.py:50-59`) và `_peer_allowed_v341` (`dest_v341.py:20-26`), biểu thức `s.now[e] - last >= ROUTE_TTL_US` hết hạn **sớm hơn 328 µs** so với `route_expiry <= s.now[e]`, tạo ra cửa sổ 328 µs mà bảng láng giềng báo còn hạn nhưng mask hành động lại khóa.
- **File & hàm cần sửa**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py` (`_v377_receive_neighbor_only`, dòng 288–295).
- **Bản vá cụ thể**:
  - Neo `route_expiry` về cùng một mốc thời gian bất biến với thời điểm giải mã (`s.now[e]`) — hoặc neo chính xác `route_expiry` theo `hello_rx_at_us + ROUTE_TTL_US` khi có telemetry để **cả hai trường cùng hết hạn tại đúng một microsecond**. Để giữ nguyên ý nghĩa vật lý của `hello_rx_at_us` (mốc chụp pose tại TX) và không tạo khe hở 328 µs với TTL láng giềng:
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py (dòng 285-296) ---
        s.route_hop[e, rx, tx] = wp.int8(tx)
        s.route_dist[e, rx, tx] = wp.int8(1)
        s.route_mask[e, rx, tx] = (wp.uint32(1) << wp.uint32(rx)) | (wp.uint32(1) << wp.uint32(tx))
        tx_stamp = s.hello_active_at_us[e, tx] if (dims.enable_peer_telemetry != 0 and s.hello_active_at_us[e, tx] >= 0) else s.now[e]
        s.route_expiry[e, rx, tx] = tx_stamp + ROUTE_TTL_US
        s.route_seq[e, rx, tx] = wp.int32(fresh_seq)
        if dims.enable_peer_telemetry != 0 and s.hello_active_at_us[e, tx] >= 0:
            s.hello_rx_at_us[e, rx, tx] = tx_stamp
            for k in range(4):
                s.hello_rx_pose[e, rx, tx, k] = s.hello_active_pose[e, tx, k]
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `routing_v312.py` tăng +1 LOC (323 -> 324 LOC). Đảm bảo bất biến `route_expiry[e, rx, tx] == hello_rx_at_us[e, rx, tx] + ROUTE_TTL_US`, triệt tiêu hoàn toàn khe hở 328 µs giữa `route_expiry` và `_one_hop_allowed_v365`/`_peer_allowed_v341`.
- **Regression Test thực chất**:
  - Cho UAV 0 phát 1 HELLO82 tới UAV 1 tại `t_start = 1000`, giải mã xong tại `t_end = 1328`.
  - Kiểm tra ngay tại `t = 1000 + ROUTE_TTL_US` (nằm trong cửa sổ `[t_start + ROUTE_TTL_US, t_end + ROUTE_TTL_US)`): khẳng định `route_expiry[0, 1, 0] == hello_rx_at_us[0, 1, 0] + ROUTE_TTL_US` và trạng thái hết hạn của bảng route khớp 100% với `_one_hop_allowed_v365` (fail trên V385 vì lệch 328 µs).

---

### `V385-W3-C12` — Mặc định `cw_inclusive_upper = 1` lệch +10 µs backoff trung bình so với UavNetSim
- **Mức độ**: `P2 (MEDIUM)` | **Reachability**: `ACTIVE_NEIGHBOR82`
- **Nguyên nhân gốc rễ**:
  - Trong `UavNetSim/mac/csma_ca.py:68-70`, backoff rút nguyên trong `[0, CW - 1]` (`random.randint(0, cw - 1)` với `CW = 2^(4+r) - 1` hoặc `CW_min = 15`, phân bố trên `CW` giá trị).
  - `runtime_v67.py:77` đặt mặc định `cw_inclusive_upper: int = 1`, khiến `_rand_slot_v67` (`mac_storage_v383.py:49`) dùng `span = cw + 1` (`[0, CW]`), làm dịch kỳ vọng backoff thêm `+0.5 * slot_us = +10 µs` ở mỗi lần tranh chấp trong chế độ mode-2 (`dsdv`/`neighbor82`).
- **File & hàm cần sửa**:
  - `research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py` (`WarpCompressedRadioNetworkV67.__init__`, dòng 77 và 228–230).
- **Bản vá cụ thể**:
```python
# --- research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py ---
# Dòng 77: đổi mặc định sang None để phân tách rõ giữa legacy (1) và mode-2 UavNetSim/Neighbor82 (0),
# hoặc cho phép truyền tường minh 0/1:
        cw_inclusive_upper: int | None = None,
# Dòng 228-230:
        if cw_inclusive_upper is None:
            cw_eff = 0 if routing_profile in ("dsdv", "neighbor82") else 1
        else:
            if isinstance(cw_inclusive_upper, (bool, np.bool_)) or int(cw_inclusive_upper) not in (0, 1):
                raise ValueError('cw_inclusive_upper must be integer 0 ([0, CW-1]) or 1 ([0, CW])')
            cw_eff = int(cw_inclusive_upper)
        self.dims.cw_inclusive_upper = cw_eff
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `runtime_v67.py` 434 -> ~439 LOC (`<= 500 LOC`). Giữ nguyên 100% hành vi đóng băng cho hồ sơ `legacy`/`greedy` (`cw_inclusive_upper = 1`) và đưa `dsdv`/`neighbor82` về đúng chuẩn UavNetSim (`[0, CW - 1]`). Mọi caller truyền tường minh `cw_inclusive_upper=0` hoặc `1` vẫn được tôn trọng.
- **Regression Test thực chất**:
  - Khởi tạo `WarpCompressedRadioNetworkV67(1, routing_profile='neighbor82', neighbor82_v377=True, enable_peer_telemetry=True)` mà không truyền `cw_inclusive_upper`: kiểm tra `net.dims.cw_inclusive_upper == 0` (fail trên V385 vì bằng `1`).
  - Rút 10.000 mẫu `_rand_slot_v67` với `retries=0, cw_min=15`: xác nhận giá trị lớn nhất `== 14` (không bao giờ xuất hiện `15`) và trung bình mẫu nằm trong `[6.5, 7.5]` slots (khớp `7.0` của `[0, 14]`, không phải `7.5` của `[0, 15]`).

---

## Chi Tiết Thiết Kế Sửa Lỗi (`V385-W3-C13` .. `V385-W3-C23`)

### `V385-W3-C13` — `stats_retry` đếm nhầm lần drop cuối cùng là một lần retry
- **Mức độ**: `P2 (MEDIUM)` | **Reachability**: `ACTIVE_NEIGHBOR82`
- **Nguyên nhân gốc rễ**:
  - Ở `events_v67.py:351-355` (nhánh `ST_WAIT_ACK`) và `382-386` (nhánh `decouple_wait_ack`), `wp.atomic_add(s.stats_retry, e, 1)` được gọi **trước** kiểm tra `if ret >= dims.max_retx:`. Khi gói tin thất bại ở lần truyền cuối cùng (`ret == dims.max_retx`), gói bị loại bỏ (`stats_drop += 1`) và **không** được truyền lại thêm nữa, nhưng `stats_retry` vẫn bị tăng thêm 1 -> một gói rơi luôn bị tính `max_retx` lần retry thay vì `max_retx - 1` lần retry thực tế.
- **File & hàm cần sửa**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_phases_v386.py` (tách từ `events_v67.py:350-410`, trong `_phase2_timers_and_polls_v386`).
- **Bản vá cụ thể**:
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/event_phases_v386.py ---
# Áp dụng giống hệt cho cả nhánh ST_WAIT_ACK và nhánh decouple_wait_ack:
                ret = int(s.retries[e, r]) + 1
                s.retries[e, r] = wp.uint8(ret)
                if ret >= dims.max_retx:
                    wp.atomic_add(s.stats_drop, e, 1)
                    # ... xử lý route penalty (legacy) và _qpop_pos_v67 ...
                else:
                    wp.atomic_add(s.stats_retry, e, 1)
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: 0 LOC tăng thêm. Bất biến thống kê MAC: tổng số lần phát sóng của 1 gói bị drop = `1 (initial) + (max_retx - 1) (retries) == max_retx`, và `stats_retry` khớp chính xác số lần retransmit thực sự xảy ra trên sóng.
- **Regression Test thực chất**:
  - Đặt 1 gói DATA từ UAV 0 tới UAV 1 với `gain[0, 1, 0] = 0.0` (ACK luôn mất) và `max_retx = 3`. Chạy cho tới khi gói bị drop.
  - Kiểm tra `stats_drop == 1` và `stats_retry == 2` (`max_retx - 1`). Trên V385 hiện tại `stats_retry == 3` -> fail.

---

### `V385-W3-C14` — Hardcode `6` UAV / `7` radio / `r == 6` và công suất nền `0.1 W` trong `ack_power_v373.py`
- **Mức độ**: `P2 (MEDIUM)` | **Reachability**: `ACTIVE_NEIGHBOR82`
- **Nguyên nhân gốc rễ**:
  - Mặc dù `SimDimsV67` tham số hóa `n_uav`, `n_radio`, `gcs_id` (1..30 UAV trong `runtime_v67.py:160`), nhiều module/kernel lại hardcode `6` / `7` / `r == 6`:
    - `one_hop_world_v365.py:71, 73` (`for neighbor in range(6):`, `out[e, u, 7]`), `145`, `162`, `169`, `178`.
    - `dest_v341.py:36, 43, 57, 60, 78` (`for p in range(6):`, `valid[..., 7]`, `for u in range(6):`).
    - `mission_v80.py:140-144, 150-154, 178, 183, 185, 191, 197, 223, 240, 273, 280, 282, 285, 304, 313, 318, 359`.
    - `gcs_rf_v323.py:18` (`if r == 6:`).
  - Ngoài ra, `ack_power_v373.py:34` hardcode baseline `0.1` (`delta = (ack_rf_w - 0.1) * 5.0e-6 * float(ack_us)`) thay vì dùng `net.tx_power_current[e]`, gây sai lệch năng lượng khi `tx_power_w != 0.1`.
- **File & hàm cần sửa**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/gcs_rf_v323.py` (dòng 10–19): thêm tham số `gcs_id: int` (hoặc dùng `r == logical_positions.shape[1] - 1` để giữ nguyên chữ ký gọi nếu muốn — dùng `r == logical_positions.shape[1] - 1` trong Warp là sạch và không phá ABI!).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/dest_v341.py` (dòng 36, 43, 57, 60, 78): dùng `d.n_uav` và `d.gcs_id` (truyền `n_uav: int` vào `validate_recipient8_v341` hoặc đọc từ `discrete.shape[1]`).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/ack_power_v373.py` (dòng 34): thay `0.1` bằng `net.tx_power_current[e]`.
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py` (dòng 140–359) & `scripts/gpu/one_hop_world_v365.py` (dòng 71–73, 145–178): thay hằng số `6`/`7` bằng `self.num_uavs` / `self.radio_n` / `d.n_uav` / `d.gcs_id`.
- **Bản vá cụ thể**:
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/gcs_rf_v323.py (dòng 15-19) ---
        e, r = wp.tid()
        for j in range(3):
            rf_positions[e, r, j] = logical_positions[e, r, j]
        if r == logical_positions.shape[1] - 1:
            rf_positions[e, r, 2] = logical_positions[e, r, 2] + gcs_antenna_offset_m
```
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/ack_power_v373.py (dòng 34) ---
        base_rf_w = net.tx_power_current[e]
        delta = (ack_rf_w - base_rf_w) * 5.0e-6 * float(ack_us)
```
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/dest_v341.py (dòng 34-63, 78) ---
        e, u = wp.tid()
        if u >= d.n_uav:
            return
        valid[e, u, 0] = wp.uint8(1)
        for p in range(d.n_uav):
            valid[e, u, p + 1] = wp.uint8(1) if _peer_allowed_v341(s, d, e, u, p, source_action_mask) else wp.uint8(0)
        g = d.gcs_id
        ...
        valid[e, u, d.n_uav + 1] = wp.uint8(1) if gcs_ok else wp.uint8(0)
# Và trong validate_recipient8_v341:
        n_uav = discrete.shape[1]
        max_code = n_uav + 1
        for u in range(n_uav):
            code = discrete[e, u]
            if (not wp.isfinite(action[e, u, 0]) or not wp.isfinite(action[e, u, 1]) or
                code < 0 or code > max_code):
                ...
```
```python
# --- scripts/gpu/one_hop_world_v365.py (dòng 69-74) ---
    e, u = wp.tid()
    if u >= d.n_uav:
        return
    out[e, u, 0] = wp.uint8(1)
    for neighbor in range(d.n_uav):
        out[e, u, neighbor + 1] = wp.uint8(1) if _one_hop_allowed_v365(s, d, e, u, neighbor, mission_mask) else wp.uint8(0)
    out[e, u, d.n_uav + 1] = wp.uint8(1) if _one_hop_allowed_v365(s, d, e, u, d.gcs_id, mission_mask) else wp.uint8(0)
```
*(Trong `mission_v80.py`, thay toàn bộ `6` -> `self.num_uavs` và `7` -> `self.radio_n` cho các buffer `v330_*`, `battery_pre_motion_v384`, `step_radio_energy_j`, `preflight_retire_v383`, `step_retired_writeoff_j` và các `self._launch(..., (self.envs, self.num_uavs))`.)*
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: Tăng tổng cộng <10 LOC trải đều trên 5 file; mọi file đều `<= 430 LOC`. Không làm vỡ các bài test 6 UAV mặc định vì `n_uav == 6`, `gcs_id == 6`, `n_uav + 1 == 7`.
- **Regression Test thực chất**:
  - (1) Chạy `build_rf_positions_v323` với mảng `(1, 5, 3)` (`num_uavs=4, gcs_id=4`, `offset=15.0`): xác nhận `rf_positions[0, 4, 2] == logical[0, 4, 2] + 15.0` (fail trên V385 vì chỉ kiểm tra `r == 6`).
  - (2) Chạy `mask_one_hop_v365` và `mask_recipient8_v341` với `num_uavs=4, gcs_id=4`, shape `(1, 4, 6)`: xác nhận không out-of-bounds và bit GCS nằm ở chỉ số `5 = n_uav + 1`.
  - (3) Chạy `apply_ack_extra_energy_v373` với `tx_power_current = 0.25 W` và `ack_rf_w = 0.25 W`: xác nhận `delta == 0.0` (fail trên V385 vì tính `(0.25 - 0.1) * 5e-6 * ack_us`).

---

### `V385-W3-C15` — Vòng lặp re-poison vô hạn trong `_v315_purge_dsdv` & dòng gán trùng/tăng `next_pid` thừa
- **Mức độ**: `P2 (MEDIUM)` | **Reachability**: `LEGACY` (DSDV mode-2 thuần)
- **Nguyên nhân gốc rễ**:
  1. Trong `routing_v312.py:120-149`, khi một tuyến hết hạn, `_v315_purge_dsdv` đặt `route_dist = 127` (vô cực) và `route_expiry = t + ROUTE_TTL_US`, nhưng **giữ nguyên** `dsdv_last_nh[e, r, k] = archived`. Sau `ROUTE_TTL_US`, tuyến đã ở trạng thái `route_dist == 127` lại tiếp tục thỏa `route_expiry < t` và `archived >= 0`, nên bị re-poison lần nữa (`route_seq += 1`, đẩy triggered HELLO mới vào FIFO) lặp vô hạn mỗi `ROUTE_TTL_US`, gây ngập `dsdv_ctrl_count` và `dsdv_seen_ids` (overflow fail-closed).
  2. Trong `event_finish_v383.py:223, 230-234`: dòng 233 (`s.q_expiry[e, rx, ns + 2*dims.q_cap] = ...`) lặp lại y hệt dòng 230, và dòng 234 (`s.next_pid[e] = s.next_pid[e] + 1`) tăng `next_pid` ngay cả khi dòng 223 đã tái sử dụng `s.q_pid[e, tx, slot]` (chế độ `route_mode == 2 and ptype == PKT_DATA`).
- **File & hàm cần sửa**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py` (`_v315_purge_dsdv`, dòng 120–149).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py` (`_finish_tx_v67`, dòng 229–235).
- **Bản vá cụ thể**:
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py (dòng 120-149) ---
        broken = int(0)
        for dst in range(dims.n_radio):
            if dst == r:
                continue
            # Không re-poison các tuyến đã ở trạng thái vô cực (route_dist >= 127)
            if int(s.route_dist[e, r, dst]) >= 127:
                continue
            archived = int(s.dsdv_last_nh[e, r, dst])
            if archived < 0:
                archived = int(s.route_hop[e, r, dst])
            if archived < 0 or int(s.route_seq[e, r, dst]) < 0:
                continue
            if s.route_expiry[e, r, dst] >= t:
                continue
            for k in range(dims.n_radio):
                if k == r or int(s.route_dist[e, r, k]) >= 127:
                    continue
                kh = int(s.dsdv_last_nh[e, r, k])
                if kh < 0:
                    kh = int(s.route_hop[e, r, k])
                if kh == archived and int(s.route_seq[e, r, k]) >= 0:
                    s.route_hop[e, r, k] = wp.int8(-1)
                    s.route_dist[e, r, k] = wp.int8(127)
                    s.route_mask[e, r, k] = wp.uint32(0)
                    s.route_expiry[e, r, k] = NEVER_US
                    s.dsdv_last_nh[e, r, k] = wp.int8(-1)
                    # Chuẩn DSDV: số thứ tự tuyến đứt phải là số lẻ (even + 1)
                    cur_seq = int(s.route_seq[e, r, k])
                    s.route_seq[e, r, k] = cur_seq + 1 if (cur_seq & 1) == 0 else cur_seq
                    broken = 1
```
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py (dòng 229-235) ---
                        if ns >= 0:
                            s.q_expiry[e, rx, ns + 2 * dims.q_cap] = s.q_expiry[e, tx, slot + 2 * dims.q_cap]
                            if dims.route_mode != 0 and ptype == PKT_DATA:
                                s.q_upstream_ttl[e, rx, ns] = s.q_upstream_ttl[e, tx, slot]
                            if not (dims.route_mode == 2 and ptype == PKT_DATA):
                                s.next_pid[e] = s.next_pid[e] + 1
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `routing_v312.py` 324 -> ~328 LOC; `event_finish_v383.py` giảm 1 LOC. Loại bỏ hoàn toàn cơn bão triggered HELLO trên mạng bị chia cắt lâu dài.
- **Regression Test thực chất**:
  - Chạy DSDV mode-2 với 2 UAV: cho UAV 0 học tuyến tới UAV 1 tại `t=0`, sau đó tắt kết nối (`gain = 0`) và chạy liên tục 30 giây (`30 * 1_000_000 µs`).
  - Xác nhận `dsdv_trigger_generated[0] == 1` (chỉ phát đúng 1 trigger khi tuyến đứt lần đầu) và `route_seq[0, 0, 1]` giữ nguyên số lẻ, không tăng vô hạn (fail trên V385 vì `dsdv_trigger_generated` tăng lên `>= 5` sau 30s).

---

### `V385-W3-C16` — Top-K Data Mule khóa cứng `peer_quota = 15` (lãng phí 75,8% payload) & tie-break theo giây `now // 1e6`
- **Mức độ**: `P1 (HIGH)` | **Reachability**: `ACTIVE_NEIGHBOR82`
- **Nguyên nhân gốc rễ**:
  1. Ở `inject_v67.py:482-489`, khi tổng số mục dirty vượt `k_entries` (62), mã gọi `_pack_mule_tier_topk_v384(..., tier=1, limit=peer_quota)` với `peer_quota = max(1, 62 // 4) = 15`, rồi chỉ đóng gói `tier=0` (own) với `limit = k_entries - cnt`. **Không có lượt thu hồi (reclaim pass)** cho `tier=1` khi `own < 47`! Khi UAV đóng vai trò Data Mule thuần (`own = 0`, `peer = 63`), gói chỉ chứa đúng **15/62** mục (lãng phí 47 slot = 75,8% dung lượng gói tin).
  2. Trong `_pack_mule_tier_topk_v384` (`inject_v67.py:294, 337, 343`), phép xoay phá vỡ hòa dùng `int(s.now[e]) // 1000000` (bucket 1 giây) thay vì dùng `s.next_seq[e]` (số thứ tự gói) như chú thích dòng 288 ghi, nên mọi gói gửi trong cùng 1 giây đều ưu tiên cùng 1 UAV nguồn và cùng 1 dải `cid`.
- **File & hàm cần sửa**:
  - **Tạo module mới** `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_pack_v386.py` (~115 LOC) để tách `_pack_pending_entry_v276` và `_pack_mule_tier_topk_v386` (giải quyết luôn vi phạm `536 LOC > 500 LOC` hiện hữu của `inject_v67.py`!).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py` (dòng 263–356 và 482–490): import từ `inject_pack_v386.py` và dùng thuật toán 2 pha cân bằng có reclaim hoàn hảo.
- **Bản vá cụ thể**:
  - Thay vì gọi `tier=1` với giới hạn cứng 15 rồi bỏ trống phần dư, tính chính xác hạn mức động trước khi gọi Top-K:
    1. Đếm `own_avail` (số mục dirty khả dụng ở `tier=0`) và `peer_avail` (ở `tier=1`).
    2. Đặt `peer_floor = min(peer_avail, max(1, k_entries // 4))`, `own_limit = min(own_avail, k_entries - peer_floor)`, và `peer_limit = min(peer_avail, k_entries - own_limit)`.
    3. Kết quả toán học: `own_limit + peer_limit == min(k_entries, own_avail + peer_avail)` **luôn đầy 100% 62/62 slot** khi có đủ mục, đồng thời vẫn bảo đảm tối thiểu 1/4 (`15`) slot cho peer khi `own` luôn bẩn!
    4. Thay `int(s.now[e]) // 1000000` bằng `rot = int(s.next_seq[e])` để xoay công bằng theo từng gói tin.
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/inject_pack_v386.py ---
@wp.func
def _count_mule_tier_v386(
    s: NetworkBuffersV67, dims: SimDimsV67, e: int, u: int, dst: int, tier: int,
) -> int:
    total = int(0)
    for org in range(dims.n_uav):
        if tier == 0 and org != u:
            continue
        if tier == 1 and (org == u or org == dst):
            continue
        for cid in range(dims.num_cells):
            g = int(s.ledger_gen[e, u, org, cid])
            if (g >= 0 and g > int(s.ack_origin_gen[e, u, dst, org * dims.num_cells + cid])
                    and _inflight_covers_v305(s, dims, e, u, dst, org, cid, g) == 0):
                total += 1
    return total

@wp.func
def _pack_mule_tier_topk_v386(
    s: NetworkBuffersV67, dims: SimDimsV67, e: int, u: int, dst: int,
    p_idx: int, cnt: int, tier: int, limit: int, rot: int,
) -> int:
    # Giống _pack_mule_tier_topk_v384 nhưng thay (int(s.now[e]) // 1000000) bằng rot (= int(s.next_seq[e]))
    ...
    org = (kk + u + rot) % dims.n_uav if tier == 1 else kk
    ...
    cid = (jj + rot) % dims.num_cells
    ...
```
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py (dòng 482-490) ---
                if too_many != 0:
                    cnt = 0
                    own_avail = _count_mule_tier_v386(s, dims, e, u, dst, 0)
                    peer_avail = _count_mule_tier_v386(s, dims, e, u, dst, 1)
                    peer_floor = wp.min(peer_avail, wp.max(1, dims.k_entries // 4))
                    own_limit = wp.min(own_avail, dims.k_entries - peer_floor)
                    peer_limit = wp.min(peer_avail, dims.k_entries - own_limit)
                    rot = int(s.next_seq[e])
                    cnt = _pack_mule_tier_topk_v386(s, dims, e, u, dst, p_idx, cnt, 1, peer_limit, rot)
                    cnt = _pack_mule_tier_topk_v386(s, dims, e, u, dst, p_idx, cnt, 0, own_limit, rot)
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `inject_v67.py` giảm từ **536 LOC** xuống **~445 LOC (`<= 500 LOC`)**; `inject_pack_v386.py` ~115 LOC (`<= 500 LOC`). Cần cập nhật `tests/test_v384_data_mule_topk.py` nếu bài test cũ đang assert cứng 15 mục cho trường hợp `own=0`.
- **Regression Test thực chất**:
  - Kịch bản 1 (`own=0, peer=63`): bơm 63 mục peer (từ UAV 1, 2) vào sổ cái UAV 0, gọi `inject_v67` tới GCS -> xác nhận `q_entries[0, 0, slot] == 62` (fail trên V385 vì chỉ đóng gói `15`).
  - Kịch bản 2 (`own=60, peer=30`): xác nhận có đúng `15` mục peer và `47` mục own (tổng `62`, không bỏ đói peer).
  - Kịch bản 3 (tie-break cùng 1 giây `s.now[e] == 1_000_000`): bơm 2 gói liên tiếp ở cùng timestamp với `window_per_destination=2` và các mục cùng `gen=10` từ nhiều `org`: xác nhận thứ tự `org` được xoay khác nhau giữa gói `seq=1` và `seq=2` (fail trên V385 vì dùng `now // 1_000_000`).

---

### `V385-W3-C17` — Eviction ưu tiên `PKT_E2E_ACK` có thể đuổi gói đầu đang ở `ST_DIFS`/`ST_BACKOFF` (`active_slot == -1`)
- **Mức độ**: `P1 (HIGH)` | **Reachability**: `ACTIVE_NEIGHBOR82`
- **Nguyên nhân gốc rễ**:
  - Trong `events_v67.py:342`, `s.active_slot[e, r]` chỉ được gán khi gói **bắt đầu phát (`_start_v67`)**, tức là trong suốt pha `ST_DIFS` và `ST_BACKOFF` của lần truyền đầu tiên (`retries == 0`), `active_slot[e, r]` vẫn là `-1`.
  - `_qpush_v67` (`mac_storage_v383.py:86-93`) chỉ kiểm tra `ph != int(s.active_slot[e, r])`. Nếu hàng đợi đầy và `PKT_DATA` đang đứng đầu tranh chấp kênh là gói duy nhất (hoặc gói bị chọn làm nạn nhân), nó bị đuổi khỏi hàng đợi trong khi máy trạng thái MAC vẫn giữ nguyên `ST_DIFS`/`ST_BACKOFF`, `deadline`, `backoff_rem`, `frozen` (gây "ghost backoff" hoặc phát nhầm gói mới với backoff của gói đã xóa).
- **File & hàm cần sửa**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py` (thêm `@wp.func _protected_contending_slot_v386` gọi trong `_qpush_v67`, phối hợp trực tiếp với `V385-W3-C01`).
- **Bản vá cụ thể**:
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py ---
@wp.func
def _protected_contending_slot_v386(s: NetworkBuffersV67, dims: SimDimsV67, e: int, r: int) -> int:
    """Trả về physical slot đang tranh chấp kênh (ST_DIFS/ST_BACKOFF) khi active_slot == -1."""
    if int(s.active_slot[e, r]) >= 0:
        return int(s.active_slot[e, r])
    st = int(s.state[e, r])
    if st != ST_DIFS and st != ST_BACKOFF:
        return -1
    cnt = int(s.q_count[e, r])
    for p in range(cnt):
        ph = int(s.q_order[e, r, p])
        if s.q_used[e, r, ph] == wp.uint8(0):
            continue
        if dims.route_mode == 2 and s.q_expiry[e, r, ph + dims.q_cap] != 0:
            continue
        if s.q_expiry[e, r, ph] <= s.now[e]:
            continue
        return ph
    return -1
```
*(Nếu toàn bộ hàng đợi chỉ có 1 slot và slot đó đang `ST_DIFS`/`ST_BACKOFF`, `_qpush_v67` không đuổi slot đó; nếu `q_cap >= 2`, slot mới nhất khác `protected_phys` sẽ bị đuổi sạch mà không bao giờ làm hỏng trạng thái `ST_DIFS`/`ST_BACKOFF` đang chạy.)*
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `mac_storage_v383.py` tổng cộng ~265 LOC (`<= 500 LOC`, đã tính gộp `C01`). Bảo toàn tính bất biến: mọi khung đang sở hữu `ST_DIFS`, `ST_BACKOFF`, `ST_TX` hoặc `ST_WAIT_ACK` đều bất khả xâm phạm trước eviction.
- **Regression Test thực chất**:
  - Khởi tạo mạng Neighbor82 với `q_cap = 1`, bơm 1 gói `PKT_DATA` vào UAV 0, chạy bước nhỏ để UAV 0 vào `ST_BACKOFF` (`active_slot == -1`, `state == ST_BACKOFF`, `deadline > now`), sau đó đẩy 1 `PKT_E2E_ACK` vào hàng đợi UAV 0.
  - Xác nhận gói `PKT_DATA` đang tranh chấp kênh **không** bị đuổi (trạng thái `q_used[0, 0, phys] == 1` và `q_type == PKT_DATA`). Trên V385 hiện tại, gói bị đuổi trong khi `state` vẫn là `ST_BACKOFF` (fail). Với `q_cap = 2`, xác nhận slot 1 (mới hơn) bị đuổi còn slot 0 (đang `ST_BACKOFF`) được bảo toàn nguyên vẹn.

---

### `V385-W3-C18` — Lỗi kế thừa `ack_tx_power_w` tại `mission_v80.py:133` & `ack_us` ăn nhầm airtime DATA/HELLO
- **Mức độ**: `P1 (HIGH)` | **Reachability**: `SHARED_CORE`
- **Nguyên nhân gốc rễ**:
  1. `runtime_v67.py:203` khởi tạo `dims.ack_tx_power_w = 0.0` với ý nghĩa "kế thừa `tx_p` của bước hiện tại" (`ack_rf_v383.py:5-6`). Nhưng `mission_v80.py:133` lại gán vô điều kiện `self.network.dims.ack_tx_power_w = float(params.ack_power_w_v373)` (`0.1` mặc định), phá hủy hoàn toàn cơ chế kế thừa khi `params.tx_power_w != 0.1`!
  2. Trong `event_finish_v383.py:79-86` (và `events_v67.py`), `hello_tx_airtime_us` và `data_tx_airtime_us` chỉ được cộng dồn **khi `dims.hello_power_control != 0` / `dims.data_power_control != 0`**. Nhưng `radio_energy_v383.py:28, 37` lại tính `ack_us = total_us - hello_us - data_us` rồi nhân chênh lệch công suất ACK vào `ack_us`! Khi `hello_power_control == 0` hoặc `data_power_control == 0`, `hello_us == 0` / `data_us == 0` nên `ack_us` ăn luôn toàn bộ airtime của DATA và HELLO, tính sai hoàn toàn năng lượng RF.
- **File & hàm cần sửa**:
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py` (`WarpParallelMissionV80.__init__`, dòng 133).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py` (`_finish_tx_v67`, dòng 79–86) và `events_v67.py` (carry airtime cho HELLO/DATA ở đầu/cuối step nếu đang cộng có điều kiện).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py` (dòng 25–37).
- **Bản vá cụ thể**:
```python
# --- research/zhang_xue/src/zhang_xue/gpu/mission_v80.py (dòng 133) ---
        # Chỉ đặt ack_tx_power_w tường minh khi người dùng cấu hình khác công suất TX nền;
        # giữ 0.0 để ack_tx_w_v383 kế thừa tx_p khi không override.
        if params.ack_power_w_v373 != params.tx_power_w:
            self.network.dims.ack_tx_power_w = float(params.ack_power_w_v373)
        else:
            self.network.dims.ack_tx_power_w = 0.0
```
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py (dòng 79-86) ---
        # Luôn hạch toán data_tx_airtime_us và hello_tx_airtime_us độc lập với cờ power_control
        # để ack_us = total_us - hello_us - data_us luôn là thời gian ACK thuần túy.
        if st == ST_TX and s.next_hop[e, tx] >= 0:
            slot = int(s.active_slot[e, tx])
            if slot >= 0 and int(s.q_type[e, tx, slot]) == PKT_DATA:
                s.data_tx_airtime_us[e, tx] += finished_us
                if dims.data_power_control != 0:
                    s.data_extra_energy_j[e, tx] += (s.frame_tx_power[e, tx] - s.tx_power_current[e]) * 5.0e-6 * float(finished_us)
        if st == ST_TX and s.next_hop[e, tx] < 0:
            s.hello_tx_airtime_us[e, tx] += finished_us
            if dims.hello_power_control != 0:
                s.hello_extra_energy_j[e, tx] += (s.frame_tx_power[e, tx] - s.tx_power_current[e]) * 5.0e-6 * float(finished_us)
```
*(Tương tự trong phần carry airtime đầu/cuối `step_v67` ở `events_v67.py`: luôn ghi nhận carry vào `data_tx_airtime_us`/`hello_tx_airtime_us` bất kể `data_power_control`/`hello_power_control`, chỉ gating phần `*_extra_energy_j` theo cờ.)*
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: Tăng 2 LOC ở `mission_v80.py`, 2 LOC ở `event_finish_v383.py`. Bảo toàn bất biến `total_us == hello_us + data_us + ack_us` ở mọi tổ hợp cờ power control.
- **Regression Test thực chất**:
  - (1) Tạo `WarpParallelMissionV80` với `tx_power_w=0.25`, `ack_power_w_v373=0.25`: kiểm tra `ack_tx_w_v383(net.dims, 0.25) == 0.25` và khi `step(tx_power_w=0.3)` vẫn kế thừa `0.3` (fail trên V385 khi `ack_power_w_v373` mặc định `0.1` ghi đè).
  - (2) Chạy mạng với `hello_power_control=0, data_power_control=0, ack_tx_power_w=0.5`, chỉ gửi 1 gói HELLO (không có ACK), rồi gọi `debit_actual_radio_v383`: xác nhận `hello_tx_airtime_us == HELLO_TX_US`, `ack_us == 0`, và không có khoản phụ trội `(0.5 - 0.1) * 5e-6 * HELLO_TX_US` bị trừ oan (fail trên V385).

---

### `V385-W3-C19` — Tích phân RF `source_overlap_v383.py` nhân `s.gain` tại thời điểm decode xuyên qua ranh giới tick blackout
- **Mức độ**: `P1 (HIGH)` | **Reachability**: `ACTIVE_NEIGHBOR82`
- **Nguyên nhân gốc rễ**:
  - `_accumulate_rf_v383` (`source_overlap_v383.py:9-39`) chỉ tích phân công suất phía phát `power * dt` rồi đến lúc giải mã (`_source_frame_sinr_v319`, dòng `139-154`) mới nhân toàn bộ tích phân đó với `s.gain[e, other, rx]` và `s.gain[e, tx, rx]` **tại thời điểm decode**. Trong khi đó, `events_v67.py:163-190` chỉ kiểm tra nhảy kênh xuyên tick cho `rx_lock >= 0` (chế độ legacy, còn mode-2 luôn có `rx_lock == -1`).
  - Hậu quả: một khung dài `800 µs` trải qua `790 µs` (98,75%) bên trong vùng blackout (`gain == 0`) nhưng `10 µs` cuối bước sang tick mới vừa thoát blackout (`gain > 0`) sẽ giải mã thành công như thể toàn bộ `800 µs` đều là LoS! Ngược lại, nguồn nhiễu bị blackout suốt `790 µs` rồi thoát blackout ở `10 µs` cuối sẽ áp `gain` LoS ngược cho toàn bộ `790 µs` trước đó.
- **File & hàm cần sửa**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py` (`_source_overlap_energy_v384`, `_source_frame_sinr_v319`, dòng 41–154).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py` (`_start_v67`, dòng 169–175) và `event_queue_v383.py` (`_v316_start_source_direct_ack`, dòng 278–285): xóa sạch `rx_rf_exposure_v383` (lưu tích phân năng lượng tín hiệu thu thực `desired_rx * dt` cho từng `(frame, rx)` khi ở chế độ `neighbor82_v377 != 0`, trong khi `rx_interf_energy` đã tích phân sẵn `interference_rx * dt` theo `s.gain` tức thời của từng tick!).
- **Bản vá cụ thể**:
  - Nhận xét quan trọng về bố cục bộ nhớ (zero-allocation, không đổi ABI!):
    - `s.rx_interf_energy[e, n + frame*n + rx]` **đã và đang** tích phân chính xác năng lượng nhiễu phía thu $\int I_{\text{rx}}(t)\,dt$ bằng `s.gain` tức thời của từng khoảng `dt` trong `_source_overlap_energy_v384` (dòng 103–127)!
    - Với `dims.neighbor82_v377 != 0` (vật lý đúng theo từng tick thay vì hack decode-time của UavNetSim), ta chỉ cần để `s.rx_rf_exposure_v383[e, n + frame*n + rx]` tích phân chính xác **năng lượng tín hiệu mong muốn phía thu** $\int P_{\text{tx}}(t)\cdot G_{\text{tx,rx}}(t)\,dt$ theo `s.gain[e, target, rx]` tức thời (và đánh dấu mất đồng bộ nếu có bất kỳ khoảng nào `gain == 0`, hoặc tính SINR trung bình năng lượng $\frac{\int S(t)\,dt}{N_0 T + \int I(t)\,dt}$ kèm điều kiện năng lượng tối thiểu)!
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py ---
# Trong _source_overlap_energy_v384:
        if dims.neighbor82_v377 == 0:
            _accumulate_rf_v383(s, dims, e, frame_dt, tx_p)
        # ... trong vòng lặp for target in range(n) (dòng 103-127):
                if int(s.state[e, target]) == ST_TX or int(s.state[e, target]) == ST_TX_ACK:
                    nh = int(s.next_hop[e, target])
                    if nh < 0 or nh == rx:
                        ch = int(s.dsdv_purge_due[e, target + 2 * n])
                        aggregate = p_ch1 if ch == SOURCE_CH_0 else (p_ch6 if ch == SOURCE_CH_1 else p_ch11)
                        interference = wp.max(0.0, aggregate - desired_power)
                        idx = n + 2 * target * n + rx
                        s.rx_interf_energy[e, idx] += interference * frame_dt
                        if dims.neighbor82_v377 != 0:
                            s.rx_rf_exposure_v383[e, idx] += desired_power * frame_dt
# Và trong _source_frame_sinr_v319 (dòng 139-154):
    @wp.func
    def _source_frame_sinr_v319(
        s: NetworkBuffersV67, dims: SimDimsV67, e: int,
        tx: int, rx: int, kind: int, duration: int, noise_w: float,
    ) -> float:
        n = dims.n_radio
        frame = 2 * tx + kind if kind <= 1 else 2 * n + (kind - 2) * n + tx
        dur_f = float(wp.max(1, duration))
        if dims.neighbor82_v377 != 0:
            idx = n + frame * n + rx
            sig_avg = s.rx_rf_exposure_v383[e, idx] / dur_f
            interf_avg = s.rx_interf_energy[e, idx] / dur_f
            return sig_avg / (noise_w + interf_avg)
        received = float(0.0)
        for other in range(n):
            gain = 1.0 if other == rx else s.gain[e, other, rx]
            received += s.rx_rf_exposure_v383[e, n + frame * n + other] * gain
        effective_interference = received / dur_f
        desired_w = (_v337_main_tx_w(s, dims, e, tx, s.tx_power_current[e])
                     if kind == 0 else ack_tx_w_v383(dims, s.tx_power_current[e]))
        desired = desired_w * s.gain[e, tx, rx]
        return desired / (noise_w + effective_interference)
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `source_overlap_v383.py` 154 -> ~172 LOC (`<= 500 LOC`). Không cấp phát thêm bộ nhớ, giữ nguyên 100% UavNetSim decode-time parity khi `neighbor82_v377 == 0`, và triệt tiêu hoàn toàn hiện tượng "xuyên blackout 98,75% vẫn decode" cũng như "nhiễu hồi tố" trong Neighbor82!
- **Regression Test thực chất**:
  - Phát 1 khung HELLO/DATA dài `800 µs` bắt đầu ở `t = 999_210 µs` trong tick 1 khi `gain[0, tx, rx] == 0.0` (blackout trong `790 µs`), sau đó ở ranh giới tick 2 (`t = 1_000_000 µs`) đặt `gain[0, tx, rx] = 1e-10` (vừa đủ `1.5 * snr_th` nếu toàn khung là LoS) cho `10 µs` cuối.
  - Xác nhận khung **không** giải mã được (`sig_avg` chỉ bằng `10/800 = 1.25%` mức LoS -> SINR thấp hơn `snr_th` rất nhiều). Trên V385 hiện tại, khung giải mã thành công -> fail.

---

### `V385-W3-C20` — Oracle NumPy `_in_bo` trong `phy_v67.py` thiếu kiểm tra biên ngoài lưới Manhattan
- **Mức độ**: `P2 (MEDIUM)` | **Reachability**: `SHARED_CORE`
- **Nguyên nhân gốc rễ**:
  - Warp `_in_blackout_v67` (`phy_v67.py:134-135`) kiểm tra:
    `if blackout_shape_id == 0 and (x < 0.0 or y < 0.0 or x >= float(grid_w) * cell_size_m or y >= float(grid_w) * cell_size_m): return 0`
  - Nhưng hàm tham chiếu NumPy `_in_bo` (`phy_v67.py:52-65`) bỏ sót điều kiện này và kẹp trực tiếp `cx = max(0, min(grid_w - 1, floor(x / cell_size_m)))`, khiến tọa độ ngoài lưới (ví dụ `x = -10.0` khi tâm blackout ở `(0, 0)`) bị gán sai là đang ở trong vùng blackout trên CPU NumPy trong khi Warp GPU trả về ngoài vùng blackout.
- **File & hàm cần sửa**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py` (`compute_channel_gain_v67_np._in_bo`, dòng 52–65).
- **Bản vá cụ thể**:
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py (dòng 52-55) ---
    def _in_bo(x: float, y: float) -> bool:
        if blackout_shape == "manhattan" and (
            x < 0.0 or y < 0.0 or x >= float(grid_w) * cell_size_m or y >= float(grid_w) * cell_size_m
        ):
            return False
        cx = max(0, min(grid_w - 1, int(math.floor(x / cell_size_m))))
        cy = max(0, min(grid_w - 1, int(math.floor(y / cell_size_m))))
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `phy_v67.py` tăng +3 LOC (tổng ~285 LOC `<= 500 LOC`). Khôi phục sự tương đương bit-for-bit giữa `compute_channel_gain_v67_np` và `compute_channel_gain_v67` trên mọi tọa độ.
- **Regression Test thực chất**:
  - Đặt tâm blackout Manhattan tại `(0, 0)` với `blackout_r = 1`, `grid_w = 20`, `cell_size_m = 50.0`, đặt UAV 0 ở `(-15.0, 10.0, 50.0)` và UAV 1 ở `(150.0, 150.0, 50.0)`.
  - So sánh `compute_channel_gain_v67_np(...)` với `compute_channel_gain_v67(...)`: khẳng định `gain_np[0, 0, 1] > 0.0` và `np.allclose(gain_np, gain_wp, rtol=1e-6, atol=0.0)` (fail trên V385 vì `gain_np[0, 0, 1] == 0.0`).

---

### `V385-W3-C21` — `source_overlap_v383.py:99-100` tính năng lượng nghe RX cho cả kênh trực giao khi `source_multichannel != 0`
- **Mức độ**: `P2 (MEDIUM)` | **Reachability**: `SHARED_CORE`
- **Nguyên nhân gốc rễ**:
  - Khi `dims.source_multichannel != 0` (3 kênh trực giao 1, 6, 11), `source_overlap_v383.py:99-100` tính `busy_rf_w = wp.max(p_ch1, wp.max(p_ch6, p_ch11))` thay vì đo trên **kênh hiện tại mà bộ thu `rx` đang lắng nghe** (tương đương `wanted` trong `_busy_v67`, `mac_v67.py:93-141`). Hệ quả là radio đang nghe ở kênh 1 vẫn bị tính năng lượng RX (`rx_w`) cho lưu lượng truyền ở kênh 6 hoặc kênh 11.
- **File & hàm cần sửa**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py` (tách helper `@wp.func _rx_tuned_channel_v386(s, dims, e, r) -> int` dùng chung cho cả `_busy_v67` và `_source_overlap_energy_v384` — không lặp logic chọn kênh!).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py` (dòng 96–102): đọc công suất đúng trên kênh `tuned_ch` của `rx`.
- **Bản vá cụ thể**:
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py (dòng 96-102) ---
            if rx_txing:
                s.tx_union_airtime_us[e, rx] += dt
            elif dims.radio_listen_energy != 0:
                if dims.source_multichannel == 0:
                    busy_rf_w = p_ch1 + p_ch6 + p_ch11
                else:
                    # Kênh bộ thu rx đang chọn để cảm nhận (khớp _busy_v67)
                    tuned_ch = int(s.dsdv_purge_due[e, rx + 2 * n])
                    if int(s.active_slot[e, rx]) >= 0:
                        tuned_ch = int(s.q_expiry[e, rx, int(s.active_slot[e, rx]) + 2 * dims.q_cap])
                    elif s.hello_pending[e, rx] != wp.uint8(0) and int(s.retries[e, rx]) == 0:
                        tuned_ch = int(s.dsdv_ctrl_ids[e, rx, int(s.dsdv_ctrl_head[e, rx]) + DSDV_CTRL_CAP])
                    elif int(s.q_count[e, rx]) > 0:
                        tuned_ch = int(s.q_expiry[e, rx, int(s.q_order[e, rx, 0]) + 2 * dims.q_cap])
                    busy_rf_w = p_ch1 if tuned_ch == SOURCE_CH_0 else (p_ch6 if tuned_ch == SOURCE_CH_1 else p_ch11)
                if busy_rf_w >= cca_th:
                    s.rx_decoded_airtime_us[e, rx] += dt
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `source_overlap_v383.py` ~185 LOC (`<= 500 LOC`). Không làm tăng độ phức tạp vòng lặp, và khi `source_multichannel == 0` giữ nguyên nhánh `p_ch1 + p_ch6 + p_ch11`.
- **Regression Test thực chất**:
  - Bật `source_multichannel=True`, `radio_listen_energy=1`: đặt UAV 0 đang nghe ở kênh 1 (`dsdv_purge_due[0, 0 + 2*n] = 1`), trong khi UAV 1 phát khung dài `500 µs` ở kênh 11 với công suất thu tại UAV 0 vượt xa `cca_th`.
  - Xác nhận `rx_decoded_airtime_us[0, 0] == 0` (fail trên V385 vì `max(0, 0, p_ch11) >= cca_th` cộng `500 µs`). Khi UAV 1 chuyển sang phát ở kênh 1, xác nhận `rx_decoded_airtime_us[0, 0] == 500`.

---

### `V385-W3-C22` — `_finish_tx_v67` gọi `_frame_airtime_v67` sau khi đã gán `s.state[e, tx] = ST_IDLE`
- **Mức độ**: `P2 (MEDIUM)` | **Reachability**: `LEGACY` (chế độ `ST_TX_ACK` trong `route_mode == 2`, đồng thời trở nên **ACTIVE** trong Neighbor82 sau khi áp dụng bản vá bán song công `V385-W3-C03`!)
- **Nguyên nhân gốc rễ**:
  - `event_finish_v383.py:77` đã lưu đúng `finished_us = _frame_airtime_v67(s, dims, e, tx)` trước khi xóa trạng thái, rồi dòng `87` đặt `s.state[e, tx] = ST_IDLE`.
  - Nhưng tại dòng `101` (nhánh `st == ST_TX_ACK`) và dòng `157` (nhánh `ST_TX`), mã lại gọi lại `_frame_airtime_v67(s, dims, e, tx)`! Vì `s.state[e, tx]` lúc này là `ST_IDLE` chứ không còn `ST_TX_ACK`, `_frame_airtime_v67` (`event_queue_v383.py:228`) nhảy qua nhánh `TX_MAC_ACK_US` (120 µs) và trả về nhầm thời lượng HELLO (`328/440 µs`) hoặc DATA (`280+32*K µs`), làm sai lệch mẫu số `duration` trong `_source_frame_sinr_v319`!
- **File & hàm cần sửa**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py` (`_finish_tx_v67`, dòng 101 và 157).
- **Bản vá cụ thể**:
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py ---
# Dòng 101:
                if dims.route_mode == 2:
                    sinr = _source_frame_sinr_v319(s, dims, e, tx, rx, 0, finished_us, noise_w)
# Dòng 157:
            if dims.route_mode == 2:
                sinr = _source_frame_sinr_v319(s, dims, e, tx, rx, 0, finished_us, noise_w)
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: 0 LOC tăng thêm, giảm 2 lần gọi hàm thừa. Đặc biệt quan trọng vì phối hợp chặt với `V385-W3-C03` (khi Neighbor82 dùng `ST_TX_ACK` cho hop ACK).
- **Regression Test thực chất**:
  - Thiết lập 1 khung `ST_TX_ACK` (`TX_MAC_ACK_US = 120 µs`) trong `route_mode == 2` chịu nhiễu trùng khít `120 µs` sao cho với mẫu số đúng `120 µs` thì `SINR < snr_th` (phải fail), còn với mẫu số sai `328 µs` hoặc `2264 µs` (DATA) thì `SINR >= snr_th` (pass giả).
  - Chạy `_finish_tx_v67` và khẳng định ACK bị từ chối (`stats_mac_ack == 0`). Trên V385 hiện tại, mẫu số bị phồng lên khiến ACK pass giả -> fail.

---

### `V385-W3-C23` — `_sum_interf_v67` đọc sai kênh khi `rx_lock_direct_ack[e, rx] != 0`
- **Mức độ**: `P2 (MEDIUM)` | **Reachability**: `LEGACY`
- **Nguyên nhân gốc rễ**:
  - Trong `mac_v67.py:57, 64`, `_sum_interf_v67` luôn đọc kênh của khung mong muốn (`excl`) tại `s.dsdv_purge_due[e, excl + 2 * dims.n_radio]` (kênh main TX), kể cả khi bộ thu `rx` đang khóa vào **direct ACK** (`s.rx_lock_direct_ack[e, rx] == 1`) vốn truyền trên kênh `excl + 3 * dims.n_radio`! Khi `source_multichannel != 0` và kênh main của `excl` khác kênh direct ACK của `excl`, mọi phép kiểm tra chồng lấn kênh `_channel_overlaps_v323` đều đối chiếu nhầm kênh.
- **File & hàm cần sửa**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py` (`_sum_interf_v67`, dòng 46–66).
- **Bản vá cụ thể**:
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py (dòng 46-66) ---
    @wp.func
    def _sum_interf_v67(
        s: NetworkBuffersV67, dims: SimDimsV67, e: int, rx: int, excl: int, tx_p: float,
    ) -> float:
        tot = float(0.0)
        excl_ch_idx = excl + (3 if s.rx_lock_direct_ack[e, rx] != wp.uint8(0) else 2) * dims.n_radio
        excl_ch = int(s.dsdv_purge_due[e, excl_ch_idx])
        for o in range(dims.n_radio):
            if o == rx or s.radio_alive[e, o] == wp.uint8(0):
                continue
            st = int(s.state[e, o])
            main_active = st == ST_TX or st == ST_TX_ACK
            if (main_active
                    and _channel_overlaps_v323(dims.source_multichannel, excl_ch, int(s.dsdv_purge_due[e, o + 2 * dims.n_radio])) != 0
                    and (o != excl or s.rx_lock_direct_ack[e, rx] == wp.uint8(1))):
                tot += _v337_main_tx_w(s, dims, e, o, tx_p) * s.gain[e, o, rx]
            ack_cap = SOURCE_PHY_ACK_CAP if dims.route_mode == 2 else 1
            for ack_k in range(ack_cap):
                ack_idx = o + ack_k * dims.n_radio
                ack_active = s.direct_ack_end[e, ack_idx] > s.now[e] and s.direct_ack_end[e, ack_idx] != NEVER_US
                channel_idx = o + (3 if ack_k == 0 else 4 + ack_k) * dims.n_radio
                if (ack_active
                        and _channel_overlaps_v323(dims.source_multichannel, excl_ch, int(s.dsdv_purge_due[e, channel_idx])) != 0
                        and (o != excl or s.rx_lock_direct_ack[e, rx] == wp.uint8(0) or ack_k != 0)):
                    tot += ack_tx_w_v383(dims, tx_p) * s.gain[e, o, rx]
        return tot
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `mac_v67.py` tăng +2 LOC (315 -> ~317 LOC `<= 500 LOC`). Không đổi chữ ký hàm, không ảnh hưởng khi `source_multichannel == 0`.
- **Regression Test thực chất**:
  - Đặt `source_multichannel = 1`, `rx = 1` khóa vào direct ACK của `excl = 0` (`rx_lock_direct_ack[0, 1] = 1`), kênh main của `excl` là `1`, kênh direct ACK của `excl` (`excl + 3*n_radio`) là `11`, và radio nhiễu `o = 2` đang `ST_TX` trên kênh `11`.
  - Gọi `_sum_interf_v67` qua 1 kernel test nhỏ: xác nhận kết quả bằng `tx_p * gain[0, 2, 1] > 0` (fail trên V385 vì đọc nhầm kênh `1` của `excl` nên trả về `0.0`).

---

## Kiểm Toán Tuân Thủ Quy Tắc `<= 500 LOC` & Thứ Tự Triển Khai Khuyến Nghị

### 1. Bảng dự toán LOC sau khi áp dụng toàn bộ 23 bản vá
| Module | LOC V385 | LOC sau vá (ước tính) | Trạng thái `<= 500 LOC` |
|---|---:|---:|---|
| `inject_v67.py` | **536** (vượt) | ~445 | **ĐẠT** (tách `inject_pack_v386.py` ~115 LOC) |
| `events_v67.py` | 479 | ~325 | **ĐẠT** (tách `event_phases_v386.py` ~185 LOC) |
| `runtime_v67.py` | 434 | ~439 | **ĐẠT** |
| `event_queue_v383.py` | 418 | ~425 | **ĐẠT** |
| `mission_v80.py` | 403 | ~405 | **ĐẠT** |
| `routing_v312.py` | 323 | ~328 | **ĐẠT** |
| `mac_v67.py` | 315 | ~317 | **ĐẠT** |
| `event_finish_v383.py` | 293 | ~300 | **ĐẠT** |
| `reset_v67.py` | 291 | ~293 | **ĐẠT** |
| `phy_v67.py` | 278 | ~285 | **ĐẠT** |
| `mac_delivery_v383.py` | 261 | ~272 | **ĐẠT** |
| `one_hop_world_v365.py` | 227 | ~230 | **ĐẠT** |
| `mac_storage_v383.py` | 208 | ~265 | **ĐẠT** |
| `source_overlap_v383.py` | 154 | ~185 | **ĐẠT** |
| `dest_v341.py` | 91 | ~96 | **ĐẠT** |
| `pdr_v251.py` | 79 | ~98 | **ĐẠT** |
| `radio_energy_v383.py` | 56 | ~62 | **ĐẠT** |
| `ack_power_v373.py` | 41 | ~42 | **ĐẠT** |
| `gcs_rf_v323.py` | 19 | ~19 | **ĐẠT** |

### 2. Thứ tự tích hợp & kiểm thử hồi quy đề xuất
1. **Đợt 1 (P0 & An toàn hàng đợi/PDR)**: `V385-W3-C01` + `V385-W3-C17` (`mac_storage_v383.py`, `pdr_v251.py`).
2. **Đợt 2 (Lõi Event Loop, Half-Duplex, Overlap RF & Radio Energy)**: `V385-W3-C02` + `V385-W3-C13` (`event_phases_v386.py`, `events_v67.py`), `V385-W3-C03` + `V385-W3-C22` (`event_finish_v383.py`), `V385-W3-C04` (`event_queue_v383.py`), `V385-W3-C05` + `V385-W3-C06` + `V385-W3-C19` + `V385-W3-C21` (`source_overlap_v383.py`, `radio_energy_v383.py`), `V385-W3-C18` (`mission_v80.py`, `event_finish_v383.py`).
3. **Đợt 3 (PHY, EWMA Evidence & Data Mule Packing)**: `V385-W3-C07` + `V385-W3-C20` (`phy_v67.py`), `V385-W3-C08` (`mac_delivery_v383.py`), `V385-W3-C16` (`inject_pack_v386.py`, `inject_v67.py`).
4. **Đợt 4 (CUDA Unlock, Tham số hóa & Parity/Legacy Cleanup)**: `V385-W3-C09`, `V385-W3-C10`, `V385-W3-C11`, `V385-W3-C12`, `V385-W3-C14`, `V385-W3-C15`, `V385-W3-C23`.
