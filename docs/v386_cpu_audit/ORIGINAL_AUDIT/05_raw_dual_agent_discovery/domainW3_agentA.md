# Báo Cáo Kiểm Toán Độc Lập V385 — Domain W3 (Discovery Agent A)

**Phạm vi:** Networking Stack (IEEE 802.11 CSMA/CA MAC, PHY/SINR, Power Control, Priority E2E_ACK Queue `V3-C18`, Event Queue, Neighbor82/DSDV Routing, Packet Injection, Radio Energy) đối chiếu với `third_party/UavNetSim`.
**Mã nguồn kiểm toán (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v385/V385_FULL_SOURCE_ROOT_CAUSES_CPU_EVIDENCE_20261210/SOURCE`
**Ngày lập báo cáo:** 2026-12-10

---

## 1. Tóm Tắt Điều Hành (Executive Summary)

Kiểm toán toàn diện toàn bộ các kernel mạng cũ và mới trong `research/zhang_xue/src/zhang_xue/gpu/` (bao gồm toàn bộ 11 module `*_v383.py` mới, `mac_v67.py`, `phy_v67.py`, `events_v67.py`, `inject_v67.py`, `routing_v312.py`, `pdr_v251.py`, `reset_v67.py`, `runtime_v67.py`, `state_v67.py`, `layout_v67.py`, `mission_v80.py`, `events_v316_chunk.py`, `dest_v341.py`, `ack_power_v373.py`, `data_power_v343.py`, `hello_power_v337.py`, `radio_listen_v345.py`, `phy_motion_v330.py`, và `scripts/gpu/one_hop_world_v365.py`) so với `third_party/UavNetSim` phát hiện **17 vấn đề còn mở hoặc mới phát sinh trong V385** (`W3-A-01` đến `W3-A-17`):

| Phân loại | Số lượng | Chi tiết mã lỗi |
|---|---|---|
| **Severity P1 (High)** | **11** | `W3-A-01`, `W3-A-02`, `W3-A-03`, `W3-A-04`, `W3-A-06`, `W3-A-07`, `W3-A-08`, `W3-A-09`, `W3-A-10`, `W3-A-11`, `W3-A-17` |
| **Severity P2 (Medium)** | **6** | `W3-A-05`, `W3-A-12`, `W3-A-13`, `W3-A-14`, `W3-A-15`, `W3-A-16` |
| **Reachability `ACTIVE_NEIGHBOR82`** | **13** | `W3-A-01`, `W3-A-02`, `W3-A-05`, `W3-A-06`, `W3-A-07`, `W3-A-08`, `W3-A-09`, `W3-A-10`, `W3-A-12`, `W3-A-13`, `W3-A-14`, `W3-A-15`, `W3-A-16` |
| **Reachability `SHARED_CORE`** | **3** | `W3-A-03`, `W3-A-04`, `W3-A-11` |
| **Reachability `LEGACY`** | **1** | `W3-A-17` |
| **`OPEN_V385_PATCH_GAP`** | **2** | `W3-A-01`, `W3-A-02` (khe hở trực tiếp trong bản vá `V3-C18` tại `mac_storage_v383.py:78-100`) |
| **`OPEN_NEW_V383_BUG`** | **3** | `W3-A-03`, `W3-A-04`, `W3-A-05` (lỗi mới xuất hiện trong kiến trúc `*_v383.py` / `mission_v80.py`) |
| **`OPEN_SINCE_V382`** | **12** | `W3-A-06` .. `W3-A-17` (lỗi mạng tồn đọng từ trước V383/V385) |

---

## 2. Bảng Xác Minh Bản Vá V383 / V384 / V385 (Verification Matrix)

Các hạng mục dưới đây đã được kiểm tra trực tiếp trên mã nguồn V385 và xác nhận **ĐÃ SỬA ĐÚNG** (không báo cáo nhầm là lỗi mở):

| Hạng mục / Bản vá | Vị trí mã nguồn V385 | Trạng thái xác minh |
|---|---|---|
| `resolve_one_hop_v365` tăng `pdr_gcs_requested` khi dirty `code==7` | `scripts/gpu/one_hop_world_v365.py:93-94` | **VERIFIED_FIXED** |
| `_v324_enqueue_source_phy_ack` mở đủ `SOURCE_PHY_ACK_CAP=8` khi `route_mode==2` | `gpu/kernels/event_queue_v383.py:406` | **VERIFIED_FIXED** |
| `_busy_v67` & `_start_v67` dùng `ack_tx_w_v383(dims, tx_p)` cho PHY ACK, MAC ACK, `PKT_E2E_ACK` độc lập với `data_power_control` | `gpu/kernels/mac_v67.py:154, 224-235` | **VERIFIED_FIXED** (nhưng xem `W3-A-04` về `mission_v80.py:133`) |
| `_prepare_starts_v93` dùng `_hello_first_v383` và kiểm tra `phys == active_slot` tránh thừa hưởng `retries` CW cũ | `gpu/kernels/events_v67.py:86-90` | **VERIFIED_FIXED** |
| Neighbor82 lọc HELLO theo độ mới `seq` & snapshot `seq` trên từng gói control | `gpu/kernels/mac_delivery_v383.py:45-48`, `routing_v312.py:273-295`, `events_v67.py:326-327` | **VERIFIED_FIXED** |
| `reset_v67.py` reset `source_direct_ack_phy_ok/fail`, `source_direct_ack_last_sinr_db`, `rx_interf_energy`, `rx_rf_exposure_v383` | `gpu/kernels/reset_v67.py:67-71, 113` | **VERIFIED_FIXED** |
| Data-mule Top-K + hạn ngạch 1/4 peer (`_pack_mule_tier_topk_v384`) và chuyển `pdr_register_admitted_v384` vào nhánh `if slot >= 0:` | `gpu/kernels/inject_v67.py:482-489, 500-508` | **VERIFIED_FIXED** |
| Đồng bộ `s.tx_power_current[e] = tx_p` đầu `_step_v67_lane` | `gpu/kernels/events_v67.py:142` | **VERIFIED_FIXED** |
| Hợp nhất (union) khoảng bận CCA cho `rx_decoded_airtime_us` & tích lũy RF theo gain lúc giải mã | `gpu/kernels/source_overlap_v383.py:41-102` | **VERIFIED_FIXED** (nhưng xem `W3-A-03`, `W3-A-05`) |
| Chặn hồi sinh radio chết (`radio_alive==0`) trong `debit_actual_radio_v383` và các kernel power | `radio_energy_v383.py:19-24`, `ack_power_v373.py:23-28`, `data_power_v343.py:17-22`, `hello_power_v337.py:21-26` | **VERIFIED_FIXED** |
| `_v316_direct_ack_airtime_carry` kiểm tra `radio_alive == 0` | `gpu/kernels/event_queue_v383.py:249-250` | **VERIFIED_FIXED** |

---

## 3. Phân Tích Chuyên Sâu Bản Vá V385 `V3-C18` (Priority E2E_ACK Victim Eviction)

Bản vá V385 tại `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:78-100` bổ sung cơ chế đẩy gói `PKT_DATA` ra khỏi hàng đợi đầy để nhường chỗ cho gói `PKT_E2E_ACK` khi `dims.neighbor82_v377 != 0`:

```python
if cnt >= dims.q_cap and ptype == PKT_E2E_ACK and dims.neighbor82_v377 != 0:
    victim_pos = int(-1)
    victim_phys = int(-1)
    for p in range(cnt-1, -1, -1):
        ph = int(s.q_order[e, r, p])
        if (s.q_used[e, r, ph] != wp.uint8(0)
                and int(s.q_type[e, r, ph]) == PKT_DATA
                and ph != int(s.active_slot[e, r])):
            victim_pos = p
            victim_phys = ph
            break
    if victim_pos >= 0:
        s.q_used[e, r, victim_phys] = wp.uint8(0)
        for p in range(victim_pos, cnt-1):
            s.q_order[e, r, p] = s.q_order[e, r, p+1]
        cnt -= 1
        s.q_count[e, r] = wp.uint8(cnt)
        wp.atomic_add(s.stats_drop, e, 1)  # real DATA eviction
```

**Đánh giá từng bất biến dữ liệu (Invariants):**
1. **FIFO `q_order` & `q_used` & `q_count`:** Dồn trái `q_order[victim_pos..cnt-2]` và giảm `cnt`, đặt `q_used[victim_phys]=0` là nhất quán nội bộ cho hàng đợi vật lý.
2. **Bất biến `pending_valid` / `pending_dst` / `pending_seq` (BỊ PHÁ VỠ — xem `W3-A-01`):** `_qpush_v67` không xóa bản ghi `pending_valid[e, r, p_idx]` tương ứng với gói `PKT_DATA` bị đẩy ra (dù `q_src == r` và gói chưa từng được truyền). Với `window_per_destination=1`, điều này đóng băng đích `victim_dst` suốt `PKT_TTL_US = 10s`.
3. **Bất biến `pdr_seq_v308` / `pdr_expiry_v308` (BỊ PHÁ VỠ — xem `W3-A-01`):** Nếu `victim_dst == gcs_id`, gói `PKT_DATA` đã đăng ký vào vòng PDR (`pdr_register_admitted_v384`) nhưng bị đẩy khỏi hàng đợi trước khi truyền vẫn để lại `pdr_seq_v308 > 0`, làm sai lệch `v313_censored_unreceived_at_reset` và `active_unmatured_cohorts_in_ring`.
4. **Bất biến `ST_DIFS` / `ST_BACKOFF` khi `active_slot == -1` (BỊ PHÁ VỠ — xem `W3-A-02`):** `active_slot` chỉ được gán tại thời điểm bắt đầu phát sóng (`events_v67.py:342`). Một gói `PKT_DATA` ở lượt thử đầu (`retries == 0`) đang đếm `ST_DIFS` hoặc `ST_BACKOFF` có `active_slot == -1`, nên vẫn có thể bị `_qpush_v67` đẩy ra giữa chừng và chuyển giao trái phép phần backoff/channel còn lại sang `PKT_E2E_ACK`.
5. **Trường hợp trên GCS (`r == gcs_id`):** GCS không sinh `PKT_DATA`, nên khi hàng đợi GCS đầy toàn `PKT_E2E_ACK`, vòng lặp tìm `victim_pos` luôn trả `-1` và gói `PKT_E2E_ACK` mới vẫn bị drop (chấp nhận được vì không có `PKT_DATA` để hy sinh, nhưng cần lưu ý không thể tránh drop ACK trên GCS nếu `q_cap` đầy ACK).

---

## 4. Chi Tiết Các Phát Hiện Kiểm Toán (`W3-A-01` – `W3-A-17`)

### [W3-A-01] Bản vá `V3-C18` đẩy `PKT_DATA` khỏi hàng đợi nhưng để lại `pending_valid=1` mồ côi (blackhole đích 10 giây) và cohort ảo trong `pdr_seq_v308`

- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `OPEN_V385_PATCH_GAP`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:78-100`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:96-105, 501-516`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/pdr_v251.py:15-37`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:54-59`
  - `research/zhang_xue/src/zhang_xue/gpu/metrics_v312.py:48` & `metrics_v313.py:82-84`
- **Evidence:**
  Trong `inject_v67.py:501-516`, ngay khi `_qpush_v67` trả về `slot >= 0`, gói `PKT_DATA` được ghi vào vòng PDR (`pdr_register_admitted_v384`) nếu `dst == gcs_id`, đồng thời ghi một slot `pending_valid[e, u, free_p] = 1` với `pending_dst = dst`, `pending_seq = seq`, `pending_expiry = now + PKT_TTL_US` (`10_000_000` µs).
  Trong `inject_v67.py:96-105` (`compute_dirty_dest_v67`), bất kỳ `pending_valid == 1` nào có `pending_expiry > now` đều đếm vào `inflight`, và với `window_per_destination == 1` mặc định, `dirty_dest[e, u, d]` bị ép bằng `0`.
  Tuy nhiên, trong `mac_storage_v383.py:94-100`, khi `_qpush_v67` đẩy `victim_phys` ra để nhường chỗ cho `PKT_E2E_ACK`, mã chỉ đặt `q_used[e, r, victim_phys] = 0`, dồn `q_order`, giảm `q_count` và tăng `stats_drop` — hoàn toàn **không giải phóng `pending_valid`** khớp `(q_dst, q_seq)` khi `q_src == r` và **không đánh dấu/thu hồi mục `pdr_seq_v308`**.
- **Root Cause:** Bản vá `V3-C18` coi hàng đợi MAC là cấu trúc độc lập mà không đồng bộ với bảng theo dõi cửa sổ in-flight (`pending_*`) của tầng ứng dụng và vòng đo PDR (`pdr_seq_v308`).
- **Impact:**
  1. **Blackhole 10 giây theo đích:** UAV `r` không thể bơm bất kỳ gói `PKT_DATA` mới nào tới `victim_dst` (kể cả GCS) trong tối đa 10 giây (tương đương 10 bước RL), dù gói nạn nhân đã bị xóa khỏi hàng đợi trước khi từng phát sóng.
  2. **Sai lệch thống kê kiểm duyệt PDR (censoring):** Nếu `victim_dst == gcs_id`, `pdr_seq_v308[e, u, k] > 0` tồn tại đến hết TTL; nếu episode kết thúc trong vòng 10 giây đó, `reset_v67.py:58-59` và `metrics_v312.py:48` / `metrics_v313.py:82-84` đếm nhầm gói đã bị hủy cục bộ này vào `v313_censored_unreceived_at_reset` / `active_unmatured_cohorts_in_ring`.
- **Repro/Counterexample:**
  Cấu hình Neighbor82 (`q_cap=8`, `window_per_destination=1`, `PKT_TTL_US=10s`). Tại `t=5.0s`, UAV `r=0` đầy 8 gói `PKT_DATA` trong hàng đợi, trong đó gói mới nhất `victim_phys` là gói `(src=0, dst=6 [GCS], seq=42)` vừa bơm vào ở `t=5.0s` (đã ghi `pending_valid=1`, `pdr_seq_v308=42`). Tại `t=5.002s`, UAV `0` nhận một gói DATA từ UAV `1` và gọi `_qpush_v67(..., PKT_E2E_ACK, ...)`. `victim_phys` (`seq=42`) bị đẩy ra và `stats_drop += 1`. Ở các bước `t=6s, 7s, ..., 14s`, `compute_dirty_dest_v67` thấy `pending_valid==1` cho `dst=6` nên `dirty_dest[e, 0, 6] = 0`: UAV `0` ngừng gửi toàn bộ dữ liệu về GCS trong 10 bước liên tiếp. Nếu reset tại `t=12s`, `v313_censored_unreceived_at_reset` bị cộng oan `+1` cho `seq=42`.

---

### [W3-A-02] Bản vá `V3-C18` chỉ bảo vệ `active_slot`, cho phép đẩy gói `PKT_DATA` đang trong `ST_DIFS`/`ST_BACKOFF` (`active_slot == -1`)

- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `OPEN_V385_PATCH_GAP`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:86-93`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:342`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:93-135`
- **Evidence:**
  ```python
  # mac_storage_v383.py:86-93
  for p in range(cnt-1, -1, -1):
      ph = int(s.q_order[e, r, p])
      if (s.q_used[e, r, ph] != wp.uint8(0)
              and int(s.q_type[e, r, ph]) == PKT_DATA
              and ph != int(s.active_slot[e, r])):
          victim_pos = p
          victim_phys = ph
          break
  ```
  Trong khi đó, `s.active_slot[e, r]` chỉ được gán khi bắt đầu phát sóng (`events_v67.py:342`: `s.active_slot[e, r] = wp.int16(slot)`), và luôn bằng `-1` suốt giai đoạn `ST_DIFS` và `ST_BACKOFF` của lần truyền đầu tiên (`retries == 0`).
- **Root Cause:** Kiểm tra `ph != int(s.active_slot[e, r])` không phân biệt được giữa gói `PKT_DATA` nằm chờ phía sau với gói `PKT_DATA` ở đầu hàng đợi đang thực sự sở hữu chu kỳ CSMA (`ST_DIFS` / `ST_BACKOFF`, `tx_ch` đã chọn cho `source_multichannel`).
- **Impact:** Khi radio `r` đang đếm `ST_DIFS`/`ST_BACKOFF` cho một gói `PKT_DATA` (ví dụ hàng đợi chỉ có 1 gói `PKT_DATA` routable hoặc `q_cap=1`), việc nhận một gói DATA khác kích hoạt `_qpush_v67(PKT_E2E_ACK)` sẽ đẩy chính gói `PKT_DATA` đang đếm backoff ra ngoài mà không reset máy trạng thái MAC (`state`, `deadline`, `backoff_rem`, `frozen`). Gói `PKT_E2E_ACK` mới sẽ thừa hưởng trực tiếp thời gian backoff còn lại và kênh CCA cũ.
- **Repro/Counterexample:**
  Xét `q_cap=1` (hoặc hàng đợi có `q_cap` gói nhưng tất cả gói trước đều đang unroutable/đã có `E2E_ACK` còn 1 gói `PKT_DATA` duy nhất đang đếm `ST_BACKOFF` lần 1 với `active_slot=-1`, `deadline = t + 140µs`). Tại `t + 20µs`, radio `r` giải mã xong một gói DATA từ peer và đẩy `PKT_E2E_ACK` vào hàng đợi của mình. `_qpush_v67` thấy `ph != -1` nên xóa luôn gói `PKT_DATA` đang backoff và nạp `PKT_E2E_ACK` vào đúng slot vật lý đó; tại `t + 140µs`, `PKT_E2E_ACK` phát đi mà không chạy chu kỳ DIFS/backoff độc lập.

---

### [W3-A-03] `_accumulate_rf_v383` và `_source_overlap_energy_v384` bỏ qua kiểm tra `s.radio_alive[e, other]` (radio chết giữa frame trở thành nguồn nhiễu vĩnh viễn khi `gain != 0`)

- **Severity:** P1
- **Reachability:** `SHARED_CORE`
- **V385_Status:** `OPEN_NEW_V383_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:15-38, 71-95`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:161-166`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_motion_v330.py:66-88`
  - Đối chiếu: `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:51, 143`
- **Evidence:**
  Trong `mac_v67.py:51` (`_sum_interf_v67`) và `mac_v67.py:143` (`_busy_v67`), mọi vòng lặp quét máy phát `other` đều có chốt bảo vệ:
  ```python
  if other == rx or s.radio_alive[e, other] == wp.uint8(0):
      continue
  ```
  Ngược lại, trong kernel mới `source_overlap_v383.py:26-38` (`_accumulate_rf_v383`) và `source_overlap_v383.py:71-95` (`_source_overlap_energy_v384`), vòng lặp `for other in range(n):` **hoàn toàn không kiểm tra `s.radio_alive[e, other]`**.
  Trong khi đó, `events_v67.py:161-166` bỏ qua toàn bộ event xử lý của radio có `radio_alive == 0` — nghĩa là nếu radio `other` tắt giữa lúc `state[e, other] == ST_TX` hoặc `direct_ack_end[e, other+k*n] != NEVER_US`, các trạng thái phát sóng đó **không bao giờ được đóng lại**.
- **Root Cause:** Tác giả V383 tách phép tích lũy năng lượng RF sang `source_overlap_v383.py` nhưng quên mang theo điều kiện lọc `radio_alive[e, other] == 0`. Lưu ý: đường dẫn `mute_unfunded_v252` (`mission_energy_v252.py:20-22`) xóa `net.gain[e, u, r] = 0` nên tình cờ che khuất lỗi này trong bài toán tiêu chuẩn, nhưng bất kỳ caller nào gọi `set_radio_alive(..., 0)` trực tiếp hoặc bật `source_dynamic_phy_v330` (cache gain 100 ms / 1 m ở `phy_motion_v330.py:66-88` hoặc cập nhật gain sau đó) đều lộ lỗi ngay lập tức.
- **Impact:** Radio đã chết nhưng kẹt ở `ST_TX` hoặc `direct_ack_end != NEVER_US` tiếp tục cộng công suất phát vào `rx_rf_exposure_v383` (làm hỏng SINR các liên kết khác) và giữ `busy_rf_w >= cca_th` (thổi phồng `rx_decoded_airtime_us` và tiêu hao năng lượng nghe của toàn đội).
- **Repro/Counterexample:**
  Trên `WarpCompressedRadioNetworkV67` (mode 2), cho UAV `0` bắt đầu truyền DATA (`state[0,0] = ST_TX`), dừng giữa step và gọi `net.set_radio_alive(mask_dead_uav0)` (không xóa `gain`), rồi chạy tiếp các step sau. `_step_v67_lane` không bao giờ gọi `_finish_tx_v67(0)`, nên `state[0,0]` giữ mãi `ST_TX`; ở mọi sự kiện sau đó, `_accumulate_rf_v383` và `_source_overlap_energy_v384` liên tục cộng `main_w * dt` từ UAV `0` đã chết vào nhiễu của toàn mạng.

---

### [W3-A-04] `WarpParallelMissionV80.__init__` ghi đè vô điều kiện `dims.ack_tx_power_w = 0.1` phá vỡ thừa kế `ack_tx_w_v383` + `radio_energy_v383.py` quy nhầm airtime DATA/HELLO sang `ack_us` khi tắt power control

- **Severity:** P1
- **Reachability:** `SHARED_CORE`
- **V385_Status:** `OPEN_NEW_V383_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:133`
  - `research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py:203`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/ack_rf_v383.py:6`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:25-37`
- **Evidence:**
  Trong `ack_rf_v383.py:6`:
  ```python
  def ack_tx_w_v383(dims: SimDimsV67, tx_p: float) -> float:
      return dims.ack_tx_power_w if dims.ack_tx_power_w > 0.0 else tx_p
  ```
  Trong `runtime_v67.py:203`, `dims.ack_tx_power_w` mặc định là `0.0` để khi người dùng không bật override ACK power thì ACK tự động kế thừa `tx_p` (`params.tx_power_w`).
  Thế nhưng `mission_v80.py:133` lại viết vô điều kiện:
  ```python
  self.network.dims.ack_tx_power_w = float(params.ack_power_w_v373)  # mặc định 0.1
  ```
  Kết hợp với `radio_energy_v383.py:25-37`:
  ```python
  total_us=net.tx_airtime[e,u]
  hello_us=net.hello_tx_airtime_us[e,u]
  data_us=net.data_tx_airtime_us[e,u]
  ack_us=total_us-hello_us-data_us
  ...
  joules+=(ack_tx_w_v383(dims,net.tx_power_current[e])-net.tx_power_current[e])*5.e-6*float(ack_us)
  ```
  `hello_tx_airtime_us` chỉ được tích lũy khi `hello_power_control != 0`, và `data_tx_airtime_us` chỉ được tích lũy khi `data_power_control != 0`.
- **Root Cause:**
  1. `mission_v80.py:133` không kiểm tra điều kiện bật ACK override trước khi gán `0.1`, khiến nhánh `else tx_p` của `ack_tx_w_v383` trở thành dead code trong mọi cấu hình `WarpParallelMissionV80`.
  2. `debit_actual_radio_v383` tính `ack_us = total_us - hello_us - data_us` ngầm giả định `hello_us` và `data_us` luôn được đếm, bất kể cờ `hello_power_control` / `data_power_control` có bật hay không.
- **Impact:**
  - Nếu khởi tạo `WarpParallelMissionV80` với `tx_power_w = 0.25` (hoặc `0.5` W) và không bật `hello_power_control_v337`/`data_power_control_v343`, toàn bộ gói PHY ACK / MAC ACK / `PKT_E2E_ACK` bị âm thầm phát ở `0.1` W thay vì `tx_power_w`.
  - Đồng thời, vì `hello_us == 0` và `data_us == 0`, `ack_us` bằng toàn bộ `total_us` (gồm cả DATA và HELLO), khiến dòng 37 trừ đi `(0.1 - 0.25) * 5e-6 * total_us` — tính sai công suất PA cho cả DATA lẫn HELLO và có thể kéo `joules < 0` làm bật cờ `net.overflow[e] = 1` nếu `pa_dc_w` không khớp.
- **Repro/Counterexample:**
  Khởi tạo `GPUWorldV80Params(tx_power_w=0.25, hello_power_control_v337=False, data_power_control_v343=False, ack_power_w_v373=0.1)`. `dims.ack_tx_power_w` bị đặt thành `0.1`. Khi UAV phát 1 gói DATA (`total_us=1000`, `hello_us=0`, `data_us=0`), `ack_us` bị tính thành `1000` µs và `debit_actual_radio_v383` áp chênh lệch công suất ACK `(0.1 - 0.25)` lên toàn bộ 1000 µs của gói DATA.

---

### [W3-A-05] Xung đột giữa `total_us` cộng dồn trong `radio_energy_v383.py:39` và `rx_decoded_airtime_us` hợp nhất (union) trong `source_overlap_v383.py` khi PHY ACK chồng lấn `ST_TX`

- **Severity:** P2
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `OPEN_NEW_V383_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:38-45`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:67, 86-102`
- **Evidence:**
  Trong `source_overlap_v383.py:67, 86-102`, `rx_decoded_airtime_us` được đo theo hợp nhất thời gian không phát (`not rx_txing`), nên tổng thời gian thực sự ở trạng thái nghe/rỗi trong 1 bước là `dt_s - tx_union_s`.
  Tuy nhiên, trong `radio_energy_v383.py:39`:
  ```python
  listen_s=wp.max(0.0,dt_s-float(total_us)*1.e-6)
  decoded_s=wp.min(listen_s,wp.max(0.0,float(net.rx_decoded_airtime_us[e,u])*1.e-6))
  listen_j=idle_w*listen_s+(rx_w-idle_w)*decoded_s
  ```
  Vì mode-2 cho phép direct PHY ACK chạy song song với `ST_TX` trên cùng một radio (xem `W3-A-09`), `total_us` là **tổng cộng dồn** (`main_tx_us + direct_ack_us > tx_union_us`).
- **Root Cause:** `radio_energy_v383.py` trừ `total_us` (additive) thay vì thời lượng hợp nhất `tx_union_us` khỏi `dt_s` để tính `listen_s`.
- **Impact:** Khoảng thời gian chồng lấn giữa `ST_TX` và direct PHY ACK bị trừ hai lần khỏi `listen_s`, làm `listen_s` nhỏ hơn thời gian rỗi/nghe thực tế (và có thể cắt bớt `decoded_s` qua `wp.min(listen_s, ...)`), gây thiếu hụt nhẹ `radio_listen_energy_j` ở các bước tải cao.
- **Repro/Counterexample:**
  Trong 1 bước `dt_s = 1.0s`, UAV `u` có 500 ms `ST_TX` trùng hoàn toàn với 200 ms direct PHY ACK sidecar (`tx_union_s = 0.5s`, nhưng `total_us = 700_000`). Trong 500 ms còn lại kênh bận toàn thời gian (`rx_decoded_airtime_us = 500_000`). `radio_energy_v383.py` tính `listen_s = 1.0 - 0.7 = 0.3s` và cắt `decoded_s` từ `0.5s` xuống `0.3s`, đánh mất 200 ms năng lượng RX.

---

### [W3-A-06] `_v316_start_source_direct_ack` đóng băng/hủy ngay `ST_DIFS`/`ST_BACKOFF` của các radio đang nghe, bỏ qua cơ chế `listen()` 1 µs và `wait_idle_channel()` 20 µs của UavNetSim

- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `OPEN_SINCE_V382`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:305-317`
  - Đối chiếu: `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:251-258`
  - Đối chiếu UavNetSim: `third_party/UavNetSim/mac/csma_ca.py:188-209`
- **Evidence:**
  Trong `event_queue_v383.py:305-317`:
  ```python
  for listener in range(dims.n_radio):
      if listener == tx or s.radio_alive[e,listener] == wp.uint8(0):
          continue
      rst = int(s.state[e,listener])
      if (rst == ST_DIFS or rst == ST_BACKOFF) and _busy_v67(
          s,dims,e,listener,tx_p,cca_th
      ) != 0:
          if rst == ST_BACKOFF:
              rem = s.deadline[e,listener] - s.now[e]
              s.backoff_rem[e,listener] = rem if rem > 0 else 0
              s.frozen[e,listener] = wp.uint8(1)
          s.state[e,listener] = wp.int8(ST_IDLE)
          s.deadline[e,listener] = NEVER_US
  ```
  Trong UavNetSim (`csma_ca.py:188-209`), một node đang chạy `listen()` chỉ kiểm tra kênh mỗi `1 µs` (đã tới `deadline` ở cùng timestamp sẽ phát trước thay vì bị hủy) và khi kênh bận sẽ gọi `wait_idle_channel()` thăm dò theo lưới `SLOT_DURATION = 20 µs` (`yield self.env.timeout(config.SLOT_DURATION)`).
  Hơn nữa, `_v316_start_source_direct_ack` không đặt bất kỳ bước nhảy 20 µs nào: ngay khi direct ACK kết thúc, `_arm_idle_v67` kích hoạt lại `ST_DIFS` lập tức tại `now`, bỏ qua pha poll 20 µs.
- **Root Cause:** Mô hình hóa sự kiện tức thời trong `_v316_start_source_direct_ack` đẩy trực tiếp listener về `ST_IDLE` ở cùng timestamp `now` mà không bảo vệ trường hợp `deadline == now` và không mô phỏng pha chờ `SLOT_DURATION = 20 µs`.
- **Impact:** (1) Các radio có `ST_BACKOFF` hết hạn tại đúng thời điểm một direct PHY ACK khởi phát bị hủy phát và kẹt `backoff_rem = 0, frozen = 1`; (2) Radio bị đóng băng được re-arm sớm hơn 1–20 µs so với UavNetSim, làm sai lệch thời điểm tranh chấp kênh và xác suất va chạm.
- **Repro/Counterexample:**
  UAV `0` có `direct_ack_due == T` (10 µs sau khi giải mã DATA), đồng thời UAV `2` đang ở `ST_BACKOFF` với `deadline == T`. Vì `_step_v67_lane` chạy Loop 1 (`_v316_start_source_direct_ack`) trước Loop 2 (`ST_BACKOFF` expiry), UAV `2` bị ép về `ST_IDLE` với `backoff_rem = 0, frozen = 1` ngay tại `T` thay vì truyền đồng thời như CSMA slot-boundary.

---

### [W3-A-07] Thiên lệch theo thứ tự chỉ số radio (`for r in range(n_radio)`) trong `_step_v67_lane`

- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `OPEN_SINCE_V382`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:294-304` (Loop 1)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:306-411` (Loop 2)
- **Evidence:**
  1. **Loop 1 (`events_v67.py:294-304`):** Trong cùng một vòng `for r in range(n_radio):`, từng radio thực hiện liên tiếp `_finish_tx_v67(r)`, `_v316_finish_source_direct_ack(r)`, rồi `_v316_start_source_direct_ack(r)`. Nếu radio `r=0` có `direct_ack_due == now` và radio `r=3` có `ST_TX` hết hạn `deadline == now`, thì lúc `_v316_start_source_direct_ack(0)` chạy, radio `3` **chưa** chạy `_finish_tx_v67(3)` nên vẫn đang ở trạng thái `ST_TX` và gây nhiễu/busy giả.
  2. **Loop 2 (`events_v67.py:306-411`):** Trong cùng một vòng `for r in range(n_radio):`, khi radio `r` xử lý `ST_BACKOFF` hết hạn nó gọi `_start_v67(r)` (chuyển sang `ST_TX`), và ở cuối vòng lặp cho **chính `r` đó** gọi `_arm_idle_v67(r)`. Nếu radio `r=1` đang `ST_IDLE` (có gói sẵn) và radio `r=4` có `ST_BACKOFF` hết hạn tại đúng `now`, thì `r=1` chạy `_arm_idle_v67(1)` **trước** khi `r=4` kịp chuyển sang `ST_TX` (nên `r=1` thấy kênh rỗi và vào `ST_DIFS`), sau đó `r=4` gọi `_start_v67(4)` (đóng băng/hủy `r=1`). Ngược lại, nếu `r=4` ở `ST_IDLE` và `r=1` phát trước, `r=4` thấy kênh bận nên không bao giờ vào `ST_DIFS`.
- **Root Cause:** Không tách rõ các pha đồng thời (Phase 1: all finishes -> Phase 2: all starts -> Phase 3: all idle re-arms) trong cùng một mốc thời gian `now`.
- **Impact:** Phá vỡ tính đối xứng theo hoán vị chỉ số UAV: các UAV có chỉ số nhỏ (`r=0, 1`) và lớn (`r=5, 6`) nhận thứ tự ưu tiên MAC/PHY khác nhau khi có sự kiện đồng thời tại cùng microsecond.
- **Repro/Counterexample:**
  Hai radio `r=0` và `r=5` cách nhau 50 m; tại `t = 100_000 µs`, `r=0` có `direct_ack_due = 100_000` và `r=5` kết thúc `ST_TX` tại `deadline = 100_000`. Khi `r=0` khởi phát direct ACK trong Loop 1, `_busy_v67` thấy `state[e, 5] == ST_TX`, khác hoàn toàn với kịch bản hoán đổi chỉ số `r=0 <-> r=5`.

---

### [W3-A-08] Bộ đếm DSDV `waiting_list` 600 ms (`dsdv_purge_due[e, r + n_radio]`) vẫn được cài đặt và kích hoạt trong chế độ thuần Neighbor82

- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `OPEN_SINCE_V382`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:137-139`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:212-213, 256-258`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:119, 126`
- **Evidence:**
  ```python
  # reset_v67.py:137-139
  s.dsdv_purge_due[e, r] = (DSDV_PURGE_US if dims.route_mode == 2 and dims.neighbor82_v377 == 0
                           else NEVER_US)  # V379: no unused DSDV purge events in Neighbor82
  s.dsdv_purge_due[e, r + dims.n_radio] = DSDV_WAITING_POLL_US if dims.route_mode == 2 else NEVER_US
  ```
  Trong `event_queue_v383.py:119, 126`, cơ chế gắn cờ `waiting_list` đã bị vô hiệu hóa hoàn toàn khi `dims.neighbor82_v377 != 0`, nhưng `reset_v67.py:139` quên thêm điều kiện `and dims.neighbor82_v377 == 0`.
- **Root Cause:** Sót điều kiện `dims.neighbor82_v377 == 0` khi tắt các timer DSDV không dùng tới trong bản vá V379.
- **Impact:** Mỗi radio trong Neighbor82 vẫn tạo sự kiện `DSDV_WAITING_POLL_US = 600_000 µs` đều đặn mỗi 0.6 giây (~11.7 sự kiện/giây/world, ~14.000 sự kiện vô ích mỗi episode 1200s trên 7 radio), kích hoạt lặp đi lặp lại `_source_overlap_energy_v384`, tăng `event_count` và kéo chậm tốc độ mô phỏng CPU.
- **Repro/Counterexample:**
  Chạy `OneHopWorldV365` với `neighbor82_v377=True`, kiểm tra `net.buf.dsdv_purge_due.numpy()[0, 7:14]` sau `reset()`: tất cả 7 phần tử đều bằng `600000` thay vì `NEVER_US`, và `events_v67.py:256-258` bắn sự kiện mỗi 600 ms dù không có gói nào được đánh dấu waiting-list.

---

### [W3-A-09] Tự va chạm full-duplex: Direct PHY ACK phát song song với `ST_TX` trên cùng một radio 802.11b bán song công

- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `OPEN_SINCE_V382`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:250-257`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:261-285`
  - Đối chiếu UavNetSim: `third_party/UavNetSim/routing/dsdv/dsdv.py:201-207`
- **Evidence:**
  Trong `event_finish_v383.py:250-257`, khi `dims.route_mode == 2`, `_v324_enqueue_source_phy_ack` luôn xếp hàng direct PHY ACK sau 10 µs bất kể `s.state[e, rx]` đang là `ST_TX` hay không. Sau 10 µs, `_v316_start_source_direct_ack` kích hoạt `direct_ack_end[e, rx+k*n]` đồng thời với `ST_TX` đang diễn ra trên chính radio `rx`.
  Trong UavNetSim (`dsdv.py:201-207`), đây là một quirk của SimPy do tầng routing gọi thẳng `phy.unicast(ack)` bỏ qua `mac.channel_states[tx]`. Tuy nhiên, chế độ Neighbor82 (`neighbor82_v377=True`) là giao thức thiết kế mới của dự án (không còn bám parity 1-1 với DSDV UavNetSim), nhưng vẫn giữ nguyên hành vi full-duplex phi vật lý này.
- **Root Cause:** Kế thừa nguyên trạng cơ chế sidecar direct PHY ACK của `route_mode == 2` cho cả `neighbor82_v377 == 1`.
- **Impact:** Một radio 802.11b đơn ăng-ten có thể đồng thời phát gói DATA/HELLO và phát direct PHY ACK trên cùng một kênh: (1) tự gây nhiễu lên chính mình trong `_accumulate_rf_v383` (dòng 31 & 36: chỉ loại trừ `target==other and kind==0` hoặc `kind==1+k`, nên `kind==0` và `kind==1+k` trên cùng node vẫn cộng nhiễu cho nhau); (2) làm tổng `tx_airtime` cộng dồn vượt quá thời gian thực của bước `dt_s` (xem thêm `W3-A-05`).
- **Repro/Counterexample:**
  UAV `r` giải mã xong 1 gói DATA từ UAV `a` tại `t=1000 µs` -> đặt `direct_ack_due = 1010 µs`. Tại `t=1005 µs`, UAV `r` hết backoff và gọi `_start_v67` (`ST_TX` kéo dài đến `t=2000 µs`). Tại `t=1010 µs`, `_v316_start_source_direct_ack` vẫn phát PHY ACK trên cùng radio `r` đến `t=1314 µs`, chồng lấn 304 µs lên chính khung DATA của `r`.

---

### [W3-A-10] `GPUWorldV80Params.validate()` khóa cứng Neighbor82, DATA/ACK/GCS-HELLO Power Control và Radio Listen Energy chỉ chạy trên `device == 'cpu'`

- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `OPEN_SINCE_V382`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:48-53, 69-73, 78-81, 84-86, 94-95`
- **Evidence:**
  ```python
  # mission_v80.py:48-53
  if self.neighbor82_v377 and (
          self.hello90_only_v369 or not self.obs_schema_v2 or
          self.device!='cpu' or self.routing_profile not in ('dsdv','neighbor82') or
          not self.hello_power_control_v337 or
          self.source_dynamic_phy_v330):
      raise ValueError("V377 neighbor82 requires CPU, 20B decoded HELLO telemetry, source-compatible MAC, Zhang actor")
  ```
  Tương tự ở các dòng 71 (`ack_power_w_v373 != 0.1`), 79 (`gcs_hello_power_w_v373 != 0.1`), 85 (`radio_listen_energy_v345`), và 94 (`data_power_control_v343`): tất cả đều `raise ValueError` nếu `self.device != 'cpu'`.
- **Root Cause:** Các cờ kiểm định pilot trên CPU chưa được mở khóa và kiểm thử parity CUDA trước khi đóng gói V385.
- **Impact:** Toàn bộ ngăn xếp Neighbor82 V385 (với power control & radio listen energy) không thể chạy trên GPU CUDA mặc dù toàn bộ kernel mạng đã được viết bằng NVIDIA Warp (`@wp.kernel`), gây nghẽn cổ chai nghiêm trọng khi huấn luyện MARL quy mô lớn.
- **Repro/Counterexample:**
  Khởi tạo `GPUWorldV80Params(device='cuda:0', routing_profile='neighbor82', neighbor82_v377=True, hello_power_control_v337=True, data_power_control_v343=True).validate()` -> ném `ValueError` ngay lập tức.

---

### [W3-A-11] `_deliver_data_v67` so sánh trực tiếp `int(np_v) > old_pos` trên giá trị EWMA tỷ lệ Q8 khi `aoi_ewma == 1` và `static_raw_count == False`

- **Severity:** P1
- **Reachability:** `SHARED_CORE`
- **V385_Status:** `OPEN_SINCE_V382`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:181-203`
  - Đối chiếu: `research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py:15`
- **Evidence:**
  Trong `mac_delivery_v383.py:181-203`, khi `dims.aoi_ewma != 0` và `static_raw_count == False`, các giá trị `np_v` / `nn_v` được mã hóa theo fixed-point Q8 (nhân `256` và suy giảm theo `eta`). Tuy nhiên, logic hợp nhất max-fusion lại so sánh trực tiếp `int(np_v) > old_pos` và cộng trực tiếp `int(np_v) - old_pos` vào `gcs_max_gain_v364` / `peer_max_gain_v364` mà không quy đổi cùng thang đo.
  *(Ghi chú phạm vi: Trong `OneHopWorldV365`, `zhang_max_fusion_v364=True` ép `static_raw_count=True` và `ds_aoi_eta=0.0`, nên lỗi này không kích hoạt ở cấu hình Neighbor82 chuẩn mà ảnh hưởng các cấu hình `WarpCompressedRadioNetworkV67` / `GPUWorldV79Params` bật `aoi_ewma=1`.)*
- **Root Cause:** Tái sử dụng công thức max-fusion cho raw uint16 count trực tiếp lên biểu diễn Q8 EWMA có suy giảm theo thời gian.
- **Impact:** (1) Bỏ sót bằng chứng mới khi giá trị EWMA suy giảm có `np_v <= old_pos`; (2) Thổi phồng `gcs_max_gain_v364` và `peer_max_gain_v364` lên 256 lần so với thang đếm thô.
- **Repro/Counterexample:**
  Bật `aoi_ewma=1` (`eta > 0`), `static_raw_count=False`. Một ô cảm biến có 1 lần quan sát mới ở thời điểm sau tạo giá trị Q8 `256`, tăng `gcs_max_gain_v364` thêm `256` thay vì `1`; ngược lại nếu ô cũ từng có `old_pos = 300` và bản tin mới suy giảm còn `np_v = 280`, nhánh `int(np_v) > old_pos` bỏ qua hoàn toàn.

---

### [W3-A-12] Mặc định `cw_inclusive_upper = 1` rút backoff từ `[0, CW]` (32 slot) thay vì `[0, CW - 1]` (31 slot) của UavNetSim, kèm khác biệt chặn trần `min(1023, ...)`

- **Severity:** P2
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `OPEN_SINCE_V382`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py:77`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:47-50`
  - Đối chiếu UavNetSim: `third_party/UavNetSim/mac/csma_ca.py:70`
- **Evidence:**
  ```python
  # mac_storage_v383.py:47-50
  ret_clamped = wp.clamp(retries, 0, dims.max_retx)
  cw = wp.min(1023, ((dims.cw_min + 1) << ret_clamped) - 1)
  span = (cw + 1) if dims.cw_inclusive_upper != 0 else wp.max(1, cw)
  return int(mac_draw_v251(state) % wp.uint32(span))
  ```
  Trong UavNetSim (`csma_ca.py:70`), backoff được chọn bằng `random.randint(0, cw - 1)` (với `cw = (cw_min + 1) * 2**retries - 1` không kẹp trần `1023`, tức `CW=31` cho ra `[0..30]` = 31 giá trị, trung bình 15.0 slot). Với `cw_inclusive_upper = 1` mặc định trong Warp (`runtime_v67.py:77`), `span = cw + 1 = 32` cho ra `[0..31]` (32 giá trị, trung bình 15.5 slot — khớp chuẩn IEEE 802.11 nhưng lệch UavNetSim).
- **Root Cause:** Tham số `cw_inclusive_upper` mặc định đặt là `1` (IEEE 802.11) trong khi phần còn lại của mode-2 mô phỏng theo UavNetSim.
- **Impact:** Tăng nhẹ độ trễ backoff trung bình (+10 µs ở `retries=0`) và thay đổi phân bố va chạm khi so sánh đối chứng trực tiếp với UavNetSim.
- **Repro/Counterexample:**
  Ở `retries=0, cw_min=31`: UavNetSim rút đều trên `{0..30}` (`E[slots]=15.0`), còn V385 rút trên `{0..31}` (`E[slots]=15.5`).

---

### [W3-A-13] Lệch pha 328 µs giữa `hello_rx_at_us` (thời điểm bắt đầu phát) và `route_expiry` (thời điểm kết thúc phát + `ROUTE_TTL_US`)

- **Severity:** P2
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `OPEN_SINCE_V382`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:179`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py:288, 293`
  - `scripts/gpu/one_hop_world_v365.py:52`
- **Evidence:**
  Khi UAV `tx` bắt đầu phát gói HELLO (thời lượng `TX_HELLO_US = 328 µs` ở chế độ 20B Neighbor82), `mac_v67.py:179` ghi nhận mốc thời gian phát vào khung. Khi `rx` giải mã xong gói HELLO tại `now = t_start + 328 µs`, `routing_v312.py:288, 293` đặt `route_expiry = now + ROUTE_TTL_US`, trong khi `hello_rx_at_us` lại phản ánh mốc `t_start` (hoặc chênh `TX_HELLO_US` so với hạn tuyến).
- **Root Cause:** Không đồng nhất mốc chuẩn (`t_start` vs `t_end`) giữa bảng tuổi telemetry `hello_rx_at_us` (tầng quan sát/lập lịch `one_hop_world_v365.py:52`) và bảng định tuyến MAC `route_expiry`.
- **Impact:** Tạo ra cửa sổ lệch pha 328 µs ở rìa hết hạn `ROUTE_TTL_US`: `_one_hop_allowed_v365` coi láng giềng đã quá hạn (không cho phép chọn đích mới) trong khi tầng MAC `_select_routable_slot_v67` vẫn coi tuyến đó còn hợp lệ và tiếp tục truyền.
- **Repro/Counterexample:**
  HELLO phát lúc `t=0`, giải mã lúc `t=328 µs` -> `route_expiry = 328 + ROUTE_TTL_US`, `hello_rx_at_us = 0`. Tại `t = ROUTE_TTL_US + 100 µs`: `one_hop_world_v365.py:52` thấy `now - hello_rx_at_us > ROUTE_TTL_US` (từ chối), còn MAC thấy `now < route_expiry` (chấp nhận).

---

### [W3-A-14] `stats_retry` đếm thừa lần hết hạn retry cuối cùng (retry-exhaustion drop) như một lần truyền lại

- **Severity:** P2
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `OPEN_SINCE_V382`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:351-355, 382-386`
- **Evidence:**
  Trong cả hai nhánh timeout ACK (`events_v67.py:351-355` và `382-386`), mỗi khi hết hạn `wait_ack_deadline`, mã tăng `r_cnt = retries + 1` và gọi `wp.atomic_add(s.stats_retry, e, 1)` **trước** khi kiểm tra `if r_cnt > dims.max_retx:` để hủy gói (`stats_drop += 1`).
- **Root Cause:** Tăng bộ đếm `stats_retry` vô điều kiện ngay khi mất ACK thay vì chỉ tăng khi thực sự lên lịch một lần truyền lại mới (`r_cnt <= dims.max_retx`).
- **Impact:** Một gói bị rớt do cạn retry (với `max_retx = 7`) được ghi nhận `stats_retry = 8` (thừa `+1` cho lần drop cuối không bao giờ được truyền lại) cùng với `stats_drop = 1`, làm sai lệch chỉ số tỷ lệ truyền lại trung bình trên mỗi gói.
- **Repro/Counterexample:**
  Đặt `max_retx = 0` (không cho phép retry). Phát 1 gói DATA bị mất ACK. Gói bị drop ngay sau lần phát đầu tiên (0 lần truyền lại thực tế), nhưng `stats_retry` vẫn tăng từ `0` lên `1`.

---

### [W3-A-15] Bất đối xứng hướng trong phép dò tia (ray-tracing) `float32` ở `compute_channel_gain_v67`

- **Severity:** P2
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `OPEN_SINCE_V382`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:178-238`
  - Đối chiếu bản tham chiếu NumPy đối xứng: `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:73-124`
- **Evidence:**
  Trong `compute_channel_gain_v67` (`phy_v67.py:178-238`), mỗi liên kết có hướng `(tx, rx)` chạy thuật toán slab-intersection `float32` theo chiều `tx -> rx` độc lập với chiều `rx -> tx` (`d = p_rx - p_tx`, `inv_d = 1.0 / d`), trong khi bản tham chiếu NumPy ở `phy_v67.py:73-124` chỉ tính tam giác trên `i < j` rồi sao chép đối xứng `gain[j, i] = gain[i, j]`.
- **Root Cause:** Làm tròn `float32` khi tính `tmin`/`tmax` theo hướng `p_tx -> p_rx` khác với `p_rx -> p_tx` ở các tia đi sát mép vật cản (grazing rays).
- **Impact:** Có thể xảy ra `gain[e, i, j] != gain[e, j, i]` (một chiều LOS, chiều ngược lại NLOS chênh ~20 dB) tại biên tòa nhà, phá vỡ tính tương hỗ vật lý của kênh vô tuyến và gây liên kết một chiều giả tạo.
- **Repro/Counterexample:**
  Đặt UAV `i` và UAV `j` sao cho đoạn thẳng nối tâm đi sát cạnh hộp vật cản trong sai số ~`1e-6` m. Tính `compute_channel_gain_v67` trên cặp `(i, j)` và `(j, i)` sẽ cho kết quả `blocked` khác nhau ở các trường hợp biên `tmin <= tmax`.

---

### [W3-A-16] Hardcode cố định `6` UAV / `7` radio trong `one_hop_world_v365.py`, `dest_v341.py`, `mission_v80.py` và mức nền `0.1` W trong `ack_power_v373.py`

- **Severity:** P2
- **Reachability:** `ACTIVE_NEIGHBOR82` / `SHARED_CORE`
- **V385_Status:** `OPEN_SINCE_V382`
- **File:Line:**
  - `scripts/gpu/one_hop_world_v365.py:71, 73, 162, 169, 178`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/dest_v341.py:36, 57`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:240, 273, 280, 282, 304`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/ack_power_v373.py:34`
- **Evidence:**
  - `one_hop_world_v365.py:71,73,162,169,178`, `dest_v341.py:36,57`, và `mission_v80.py:240,273,280,282,304` ghi cứng hằng số `6` (số UAV) và `7` (tổng số radio / chỉ số GCS) thay vì dùng `dims.n_uav` / `dims.n_radio` / `self.n_uav`.
  - `ack_power_v373.py:34` ghi cứng mức công suất chuẩn `0.1` W khi tính phần năng lượng chênh lệch ACK thay vì đọc `net.tx_power_current[e]`.
- **Root Cause:** Viết nhanh theo kịch bản chuẩn 6 UAV + 1 GCS và `tx_power_w = 0.1` W mà không tham số hóa theo kích thước đàn và công suất cơ sở.
- **Impact:** Mọi thử nghiệm mở rộng quy mô đàn (`n_uav != 6`) sẽ truy cập ngoài biên mảng hoặc bỏ sót UAV/GCS; các đường dẫn gọi `ack_power_v373` với `tx_power_w != 0.1` tính sai phần delta năng lượng.
- **Repro/Counterexample:**
  Cấu hình kịch bản với `n_uav = 4` hoặc `n_uav = 8` trên `OneHopWorldV365` / `WarpParallelMissionV80`: vòng lặp cứng `range(6)` và kích thước scratch `(self.envs, 7, 7)` tại `mission_v80.py:140` sẽ đọc/ghi sai chỉ số hoặc lỗi kích thước mảng.

---

### [W3-A-17] Cụm lỗi tồn đọng ở nhánh Legacy / DSDV (`events_v316_chunk.py`, `routing_v312.py`, `event_finish_v383.py`)

- **Severity:** P1
- **Reachability:** `LEGACY`
- **V385_Status:** `OPEN_SINCE_V382`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v316_chunk.py:14-24`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py:120-149` (đối chiếu UavNetSim: `third_party/UavNetSim/routing/dsdv/dsdv_routing_table.py:62-75`)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:230, 233`
- **Evidence:**
  1. **`events_v316_chunk.py:14-24`:** Kernel `step_v316_masked_chunk` không xóa (zero-out) các bộ tích lũy airtime/energy theo bước (`tx_airtime`, `hello_tx_airtime_us`, `data_tx_airtime_us`, `hello_extra_energy_j`, `data_extra_energy_j`, `rx_decoded_airtime_us`) trước khi bước tiếp, khiến giá trị bị cộng dồn vĩnh viễn qua các chunk nếu caller không tự xóa ngoài kernel.
  2. **`routing_v312.py:120-149` (`_v315_purge_dsdv`):** Mỗi chu kỳ `ROUTE_TTL_US`, hàm quét các mục hết hạn mà không bỏ qua các mục đã bị đầu độc sẵn (`route_dist == 127`). Do đó, một tuyến đã đứt bị tăng `route_seq` lặp đi lặp lại (lẻ -> chẵn -> lẻ...), liên tục phát sinh triggered HELLO tràn ngập mạng. *(Ghi chú: `third_party/UavNetSim/routing/dsdv/dsdv_routing_table.py:62-75` cũng tồn tại đúng lỗi thiết kế này ở thượng nguồn; trong Neighbor82 lỗi này không kích hoạt vì `dsdv_purge_due[e, r] == NEVER_US`.)*
  3. **`event_finish_v383.py:230, 233`:** Gán trùng lặp hoàn toàn cùng một biểu thức hai lần liên tiếp:
     ```python
     230: s.q_expiry[e,rx,ns + 2*dims.q_cap] = s.q_expiry[e,tx,slot + 2*dims.q_cap]
     231: if dims.route_mode != 0 and ptype == PKT_DATA:
     232:     s.q_upstream_ttl[e, rx, ns] = s.q_upstream_ttl[e, tx, slot]
     233: s.q_expiry[e,rx,ns + 2*dims.q_cap] = s.q_expiry[e,tx,slot + 2*dims.q_cap]
     ```
- **Root Cause:** Mã legacy chunk không đồng bộ chữ ký reset per-step mới của V383; DSDV purge chép nguyên hành vi lỗi của UavNetSim; dòng 233 ở `event_finish_v383.py` là lỗi copy-paste thừa khi tách module V383.
- **Impact:** Sai lệch nghiêm trọng số liệu năng lượng/airtime nếu chạy qua `step_v316_masked_chunk`; bão gói control triggered HELLO trong chế độ DSDV thuần khi có nút tách đàn; thừa 1 phép ghi bộ nhớ trong `event_finish_v383.py`.
- **Repro/Counterexample:**
  Trong chế độ DSDV thuần (`neighbor82_v377=False`), cho 1 UAV bay ra khỏi tầm phủ sóng hoàn toàn. Sau mỗi `ROUTE_TTL_US`, `_v315_purge_dsdv` tiếp tục tăng `route_seq` cho mục `route_dist==127` và bắn thêm 1 đợt `dsdv_trigger_generated` vô ích.
