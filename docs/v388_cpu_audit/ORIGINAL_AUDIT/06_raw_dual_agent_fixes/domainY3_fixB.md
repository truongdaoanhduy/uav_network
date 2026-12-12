# Báo Cáo Thiết Kế Sửa Lỗi Gốc — V387 Domain Y3 (Fix Architect B)

- **Phiên bản nguồn (READ-ONLY)**: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v387/V387_FULL_SOURCE_97_ISSUE_CPU_EVIDENCE_20261210/SOURCE`
- **Tham chiếu UavNetSim**: `SOURCE/third_party/UavNetSim` (pinned SHA `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`)
- **Báo cáo Trọng tài (Nguồn sự thật duy nhất)**: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v387_arbiter_reports/domainY3_arbiter.md`
- **Phạm vi bao phủ**: 100% lỗi đã xác nhận — **21 issues** (`Y3-C01`..`Y3-C17` `CONSENSUS_ACCEPTED` + `Y3-C18`..`Y3-C21` `ARBITER_CONFIRMED`), bỏ qua hoàn toàn `Y3-R01` (`ARBITER_REJECTED`).
- **Phân loại**: **17 `CODE_BUG`** (sửa tận gốc) + **4 `RESEARCH_DESIGN`** (`Y3-C09`, `Y3-C10`, `Y3-C13`, `Y3-C17`: giữ mặc định tương thích UavNetSim/CPU parity, bổ sung cờ cấu hình opt-in có kiểm soát).
- **Tuân thủ `<= 500 LOC/file`**: Tách `inject_v67.py` (550 LOC) thành `inject_pack_v386.py` (~120 LOC) + `inject_v67.py` (~440 LOC) và tách `events_v67.py` (483 LOC) thành `event_phases_v386.py` (~185 LOC) + `events_v67.py` (~320 LOC).

---

## Bảng Tổng Hợp 21 Issue Đã Xác Nhận

| ID | Mức độ | Bug_Class | Reachability | V387_Status | File chính | Hướng xử lý |
|---|---|---|---|---|---|---|
| `Y3-C01` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V387` | `mac_storage_v383.py`, `mac_v67.py`, `events_v67.py` | Bảo vệ slot đang contend khi `frozen == 1` hoặc slot được chọn `p >= 1` |
| `Y3-C02` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | `radio_energy_v383.py`, `one_hop_energy_ledger_v386.py` | Dùng union TX airtime (`tx_union_airtime_us`) thay tổng cộng dồn `main_us + ack_us` |
| `Y3-C03` | MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V387` | `inject_v67.py` (550 LOC) | Xoay tie-break theo `next_seq[e]` + tách `inject_pack_v386.py` xuống `<= 500 LOC` |
| `Y3-C04` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | `events_v67.py` (483 LOC) | Tách 4 barrier phase (`Finish -> Poll -> Timer -> Start/Arm`) sang `event_phases_v386.py` |
| `Y3-C05` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | `event_queue_v383.py`, `mac_v67.py` | Dùng `source_listen_poll_due` (1 µs / 20 µs) thay vì đóng băng tức thời |
| `Y3-C06` | HIGH | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V387` | `source_overlap_v383.py`, `mac_v67.py` | Bỏ qua `radio_alive == 0` khi cộng RF & dọn trạng thái TX/ACK khi radio chết |
| `Y3-C07` | HIGH | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V387` | `mission_v80.py`, `ack_rf_v383.py` | Cho phép `ack_power_w_v373: Optional[float] = None` để `ack_tx_w_v383` kế thừa `tx_power_w` |
| `Y3-C08` | MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | `reset_v67.py`, `events_v67.py` | Thêm `and dims.neighbor82_v377 == 0` cho `dsdv_purge_due[e, r + dims.n_radio]` |
| `Y3-C09` | MEDIUM | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | `event_finish_v383.py`, `event_queue_v383.py` | Giữ mặc định UavNetSim; thêm cờ `neighbor82_half_duplex_ack: bool = False` |
| `Y3-C10` | MEDIUM | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | `mission_v80.py` | Giữ guard CPU parity mặc định; thêm cờ opt-in cho CUDA / dynamic PHY |
| `Y3-C11` | HIGH | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V387` | `mac_delivery_v383.py` | Chuẩn hóa Q8 -> float `[0, 1]` khi `aoi_ewma == 1` |
| `Y3-C12` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | `events_v67.py` -> `event_phases_v386.py` | Chỉ tăng `stats_retry` khi thực sự retransmit (`ret < dims.max_retx`) |
| `Y3-C13` | MEDIUM | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | `runtime_v67.py`, `mac_storage_v383.py` | Giữ `cw_inclusive_upper` là config switch tường minh & validate nhất quán |
| `Y3-C14` | MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | `one_hop_world_v365.py`, `mac_v67.py`, `routing_v312.py` | Đồng bộ mốc thời gian `t_end` (`hello_rx_at_us = s.now[e]`) cho HELLO TTL |
| `Y3-C15` | MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `NEW_IN_V387` | `one_hop_energy_ledger_v386.py`, `one_hop_world_v365.py`, `mission_v80.py`, ... | Tham số hóa `n_uav` / `gcs_idx` / `tx_power_w` thay cho `[:6]`, `range(6)`, `0.1 W` |
| `Y3-C16` | MEDIUM | `CODE_BUG` | `LEGACY` | `UNFIXED_IN_V387` | `event_finish_v383.py`, `mac_v67.py` | Sửa `ST_TX_ACK` airtime (`finished_us`), xóa `q_expiry` trùng, sửa `excl` channel |
| `Y3-C17` | LOW | `RESEARCH_DESIGN` | `LEGACY` | `UNFIXED_IN_V387` | `routing_v312.py` | Giữ mặc định UavNetSim-v1; thêm cờ `dsdv_no_infinite_repoison: bool = False` |
| `Y3-C18` | MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V387` | `mac_storage_v383.py`, `reset_v67.py`, `mac_delivery_v383.py` | Fallback eviction `PKT_E2E_ACK` trên GCS + tách local-drop khỏi `censored_unreceived` |
| `Y3-C19` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | `source_overlap_v383.py`, `events_v67.py` | Tích phân `desired_power * frame_dt` theo từng tick vào `rx_rf_exposure_v383` |
| `Y3-C20` | MEDIUM | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V387` | `source_overlap_v383.py` | Chỉ tính `busy_rf_w` trên đúng kênh của radio khi `source_multichannel != 0` |
| `Y3-C21` | LOW | `CODE_BUG` | `SHARED_CORE` | `PARTIAL_FIX_V387` | `phy_v67.py` | Sắp xếp tọa độ `(x, y, z)` trong `compute_channel_gain_numpy_v67` khớp Warp V387 |

---

## Chi Tiết Thiết Kế Sửa Lỗi Gốc (`Y3-C01` .. `Y3-C21`)

### `Y3-C01` — Head-of-Line Eviction Khi `frozen == 1` hoặc `active_slot >= 1`
- **Metadata**: `ID`: `Y3-C01` | `Severity`: `HIGH` | `Bug_Class`: `CODE_BUG` | `Reachability`: `ACTIVE_NEIGHBOR82` | `V387_Status`: `PARTIAL_FIX_V387`
- **File & Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:78-124` (`_qpush_v67`)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:93-135` (`_select_routable_slot_v67`, `_arm_idle_v67`)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:247-252` (`_v316_start_source_direct_ack`)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:312-317`
- **Root Cause**:
  Trong V387, `_qpush_v67` thay kiểm tra `ST_IDLE` toàn cục bằng `protects_head = (state in (ST_DIFS, ST_BACKOFF, ST_SIFS))` và `not (protects_head and p == 0)`. Điều này bỏ sót hai trường hợp khiến gói đang contend bị drop/evict ngầm mà không hủy trạng thái MAC:
  1. Khi radio đang ở `ST_IDLE` nhưng `s.frozen[e, r] == wp.uint8(1)` (tức đang giữ `backoff_rem[e, r] > 0` sau khi bị đóng băng bởi kênh bận hoặc chuyển sang `ST_IDLE` với `active_slot[e, r] == -1`), `protects_head` là `False`, cho phép `_qpush_v67` đẩy gói `p == 0` ra khỏi hàng đợi trong khi `backoff_rem`/`frozen` vẫn tồn tại cho gói cũ.
  2. Khi gói `p == 0` chưa định tuyến được (hoặc đang đợi neighbor), `_select_routable_slot_v67` có thể chọn một slot `p >= 1` làm `active_slot[e, r]` đang contend trong `ST_DIFS`/`ST_BACKOFF`/`ST_SIFS`, nhưng `p == 0` không phải là slot được bảo vệ — ngược lại, `active_slot[e, r]` mới là slot đang contend!
- **Root-Cause Fix**:
  1. Theo dõi chính xác `protected_slot = s.active_slot[e, r]`; nếu `protected_slot < 0` và `s.frozen[e, r] == wp.uint8(1)`, thì slot được bảo vệ là slot routable đầu tiên (tức slot mà lần arm tiếp theo sẽ chọn, hoặc `0` nếu `q_len > 0`).
  2. Trong `_qpush_v67`, không bao giờ evict `p == protected_slot` khi `(state in (ST_DIFS, ST_BACKOFF, ST_SIFS))` **hoặc** `s.frozen[e, r] == wp.uint8(1)`.
  3. Ngoài ra, nếu `p == 0` bị evict hợp lệ trong trạng thái `ST_IDLE` không `frozen` nhưng vì lý do nào đó `active_slot[e, r] >= 0`, reset `active_slot[e, r] = wp.int32(-1)` hoặc dịch chuyển chỉ số `active_slot[e, r] -= 1` khi dồn hàng đợi từ `evict_idx`.
```python
# mac_storage_v383.py — trong _qpush_v67(...)
st_r = int(s.state[e, r])
frozen_r = int(s.frozen[e, r])
act_slot = int(s.active_slot[e, r])
protects_contender = (
    st_r == ST_DIFS or st_r == ST_BACKOFF or st_r == ST_SIFS or frozen_r == 1
)
if protects_contender and act_slot < 0 and int(s.q_len[e, r]) > 0:
    act_slot = 0  # Hoặc vị trí _select_routable_slot_v67(s, dims, e, r)

# Trong vòng lặp tìm evict_idx (ưu tiên evict DATA cũ nhất trừ act_slot):
for p in range(n):
    if protects_contender and p == act_slot:
        continue
    ...
# Sau khi dịch hàng đợi từ evict_idx:
if act_slot > evict_idx:
    s.active_slot[e, r] = wp.int32(act_slot - 1)
```
- **Tuân thủ `<= 500 LOC/file`**: `mac_storage_v383.py` hiện 232 LOC, sau sửa ~245 LOC (`<= 500`).
- **Non-mocked Regression Test**:
  Khởi tạo môi trường CPU/Warp với `q_cap = 2`, đưa 2 gói DATA vào hàng đợi, kích hoạt `ST_BACKOFF` rồi đóng băng kênh (`ST_IDLE`, `frozen = 1`, `backoff_rem > 0`), bơm thêm gói DATA thứ 3 (hoặc gói `PKT_E2E_ACK` priority cao hơn). Khẳng định gói đang giữ backoff (`act_slot`) không bị evict, `backoff_rem` & `frozen` khớp đúng gói còn lại khi kênh rảnh trở lại. Kiểm thử thêm kịch bản `p == 0` unroutable, `active_slot == 1` đang `ST_BACKOFF`, bơm gói mới -> `p == 1` được bảo vệ, `p == 0` có thể bị evict và `active_slot` cập nhật từ `1` thành `0`.

---

### `Y3-C02` — Double-Subtract TX Airtime Trong Radio Energy Ledger
- **Metadata**: `ID`: `Y3-C02` | `Severity`: `HIGH` | `Bug_Class`: `CODE_BUG` | `Reachability`: `ACTIVE_NEIGHBOR82` | `V387_Status`: `UNFIXED_IN_V387`
- **File & Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:34-44`
  - `scripts/gpu/one_hop_energy_ledger_v386.py:71-75` (V387 mới cập nhật dòng 72–75)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:67, 86-102`
- **Root Cause**:
  `radio_energy_v383.py:40` và `one_hop_energy_ledger_v386.py:72-75` tính `tx_us = main_us + ack_us` rồi trừ tuyến tính `non_tx_s = clamp(dt_s - tx_us * 1e-6, min=0.)`. Khi `ST_TX` và ACK sidecar chồng lấn thời gian (ví dụ concurrent direct PHY ACK hoặc multi-radio/same-radio overlap), `main_us + ack_us` lớn hơn thời gian thực radio phát sóng, khiến `non_tx_s` bị trừ kép (kẹp về 0 sớm) và tổng `tx_us + non_tx_us` lệch khỏi `dt_us`. Điều này mâu thuẫn với `rx_decoded_airtime_us` vốn đã dùng union-interval (`not rx_txing`).
- **Root-Cause Fix**:
  1. Thêm bộ đếm `tx_union_airtime_us[e, r]` (hoặc tích lũy theo từng tick trong `source_overlap_v383.py` khi `is_tx_main or is_tx_ack` đúng như `rx_txing` dùng cho `rx_decoded_airtime_us`) với độ phân giải `wp.int64` / `wp.float64` (đơn vị µs).
  2. Trong `radio_energy_v383.py` và `one_hop_energy_ledger_v386.py`, dùng `tx_union_us = min(tx_union_airtime_us, dt_us)` để tính `non_tx_s = max(0.0, dt_s - tx_union_us * 1e-6)`. Vẫn giữ `main_tx_airtime_us` và `ack_tx_airtime_us` riêng cho phần năng lượng TX từng loại (hoặc phân tách rõ khi concurrent TX có công suất khác nhau).
```python
# one_hop_energy_ledger_v386.py:71-75
tx_union_us = torch.clamp(tx_union_airtime_us.float(), min=0.0, max=dt_us)
non_tx_s = torch.clamp(dt_s - tx_union_us * 1e-6, min=0.0)
```
- **Tuân thủ `<= 500 LOC/file`**: `radio_energy_v383.py` (61 LOC) và `one_hop_energy_ledger_v386.py` (87 LOC) đều `< 100 LOC`.
- **Non-mocked Regression Test**:
  Chạy `one_hop_world_v365` trên CPU/Warp trong kịch bản có `ST_TX` và `ACK` sidecar chồng lấn thời gian trên cùng `dt_us = 1000 µs` (ví dụ `main_us = 700 µs`, `ack_us = 400 µs`, overlap `300 µs` -> union `800 µs`). Kiểm tra `non_tx_s * 1e6 == 200 µs` thay vì `0 µs`, và kiểm tra `tx_union_us + non_tx_us == dt_us`.

---

### `Y3-C03` — Tie-Break Rotation Theo `now` Thay Vì `next_seq` + Tách `inject_v67.py` (550 LOC)
- **Metadata**: `ID`: `Y3-C03` | `Severity`: `MEDIUM` | `Bug_Class`: `CODE_BUG` | `Reachability`: `ACTIVE_NEIGHBOR82` | `V387_Status`: `PARTIAL_FIX_V387`
- **File & Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:288, 294, 337, 343, 486-504` (hiện **550 LOC**, vi phạm ngưỡng `<= 500 LOC`)
- **Root Cause**:
  V387 đã sửa work-conserving `own_eligible` quota (lines 486–504), nhưng ở lines 294 và 343 vẫn dùng `int(s.now[e]) // 1000000` (giây mô phỏng) làm chỉ số xoay tie-break khi các UAV có cùng khoảng cách / ưu tiên, trái ngược với docstring tại line 288 (`"by packet sequence"`). Khi nhiều gói đến trong cùng 1 giây, cùng một UAV luôn thắng tie-break gây mất công bằng liên tục trong suốt 1.000.000 µs. Đồng thời file `inject_v67.py` đã phình lên **550 LOC**.
- **Root-Cause Fix**:
  1. Thay `rot = int(s.now[e]) // 1000000` bằng `rot = int(s.next_seq[e])` (hoặc truyền `seq_base` trước khi cấp phát batch) để xoay vòng công bằng theo từng gói tin đúng thiết kế.
  2. **Tách module bắt buộc (`<= 500 LOC/file`)**: Tách phần helper đóng gói & chọn ứng viên (`_pack_data_frame_v67`, `_pack_e2e_ack_v67`, `_select_candidate_tiebreak_v386`, v.v., ~120 LOC) sang file mới `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_pack_v386.py`, giữ `inject_v67.py` ở mức **~440 LOC** (`<= 500 LOC`).
```python
# inject_pack_v386.py (~120 LOC)
@wp.func
def _tiebreak_rot_v386(next_seq: wp.int32, n_uav: wp.int32) -> wp.int32:
    if n_uav <= 0:
        return wp.int32(0)
    return next_seq % n_uav
```
- **Tuân thủ `<= 500 LOC/file`**: `inject_pack_v386.py` (~120 LOC) + `inject_v67.py` (~440 LOC).
- **Non-mocked Regression Test**:
  Bơm 4 gói liên tiếp trong cùng `1000 µs` (`now // 1000000 == 0`) với 2 UAV có điểm số/khoảng cách bằng nhau; kiểm tra cả 2 UAV lần lượt thắng tie-break xen kẽ theo `next_seq`, không bị starvation trong cùng 1 giây. Kiểm tra thêm `wc -l inject_v67.py inject_pack_v386.py` đều `<= 500`.

---

### `Y3-C04` — Single-Pass `for r in range(dims.n_radio)` Radio-ID Priority Bias + Tách `events_v67.py` (483 LOC)
- **Metadata**: `ID`: `Y3-C04` | `Severity`: `HIGH` | `Bug_Class`: `CODE_BUG` | `Reachability`: `ACTIVE_NEIGHBOR82` | `V387_Status`: `UNFIXED_IN_V387`
- **File & Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:231-413` (hiện **483 LOC**, gần chạm trần 500 LOC)
- **Root Cause**:
  Trong vòng lặp đơn `for r in range(dims.n_radio):` tại `events_v67.py:231-413`, mọi pha sự kiện tại cùng mốc `t_min` (`Finish`, `Poll`, `Timer`, `Start`, và `_arm_idle_v67`) được thực thi tuần tự cho radio `r = 0` trước rồi mới tới `r = 1, 2, ...`. Hậu quả là khi hai radio cùng có sự kiện tại `t_min`, `r = 0` có thể hoàn tất TX / chuyển sang `ST_IDLE` / arm gói mới và chiếm kênh (`TX`) trước khi `r = 1` kịp kiểm tra kết thúc hoặc poll kênh, tạo ra thiên vị cố định theo `radio_id`.
- **Root-Cause Fix**:
  Tách vòng lặp đơn thành **4 barrier phase rõ ràng** qua toàn bộ `dims.n_radio`:
  - **Phase 1 — Finish**: Xử lý mọi `tx_finish_due == t_min` và `ack_finish_due == t_min` (giải phóng kênh & cập nhật RF/nhận gói).
  - **Phase 2 — Poll**: Xử lý mọi `source_listen_poll_due == t_min` (kiểm tra CCA sau khi mọi Finish tại `t_min` đã xong).
  - **Phase 3 — Timer**: Xử lý mọi `dsdv_purge_due`, `hello_due`, `q_expiry` tại `t_min`.
  - **Phase 4 — Start & Arm**: Xử lý `ST_DIFS`/`ST_BACKOFF`/`ST_SIFS` chuyển sang `ST_TX` và `_arm_idle_v67` trên trạng thái kênh đã đồng bộ.
  **Tách module (`<= 500 LOC/file`)**: Đặt 4 hàm phase (`_phase_finish_v386`, `_phase_poll_v386`, `_phase_timer_v386`, `_phase_start_arm_v386`) vào file mới `research/zhang_xue/src/zhang_xue/gpu/kernels/event_phases_v386.py` (~185 LOC). Khi đó `events_v67.py` giảm từ **483 LOC xuống ~320 LOC**.
- **Tuân thủ `<= 500 LOC/file`**: `event_phases_v386.py` (~185 LOC) + `events_v67.py` (~320 LOC).
- **Non-mocked Regression Test**:
  Chạy kịch bản đối xứng giữa `radio 0` và `radio 1` tại cùng khoảng cách với GCS, đặt `tx_finish_due[0] == tx_finish_due[1] == t_min` hoặc hai radio cùng kết thúc `ST_BACKOFF` tại `t_min`, rồi hoán đổi ID `0 <-> 1`. Khẳng định kết quả thu nhận, trạng thái kênh và phân phối backoff hoàn toàn đối xứng theo hoán vị `radio_id`.

---

### `Y3-C05` — `_v316_start_source_direct_ack` Đóng Băng Tức Thời Thay Vì Poll `1 µs` / `20 µs`
- **Metadata**: `ID`: `Y3-C05` | `Severity`: `HIGH` | `Bug_Class`: `CODE_BUG` | `Reachability`: `ACTIVE_NEIGHBOR82` | `V387_Status`: `UNFIXED_IN_V387`
- **File & Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:305-317`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:251-258`
  - Tham chiếu: `third_party/UavNetSim/mac/csma_ca.py:188-209`
- **Root Cause**:
  Trong `third_party/UavNetSim/mac/csma_ca.py:188-209`, khi `wait_idle_channel` hoặc phát hiện kênh bận trong lúc `ST_DIFS`/`ST_BACKOFF`, MAC không đóng băng tức thời mà kiểm tra kênh theo chu kỳ poll (`1 µs` trong lúc backoff/listen và `20 µs` khi `wait_idle_channel`). Ngược lại, `_v316_start_source_direct_ack` (`event_queue_v383.py:305-317`) ngay tại thời điểm `s.now[e]` đã ép đóng băng/hủy `ST_DIFS`/`ST_BACKOFF` của các radio lắng nghe cùng lúc mà không đặt `source_listen_poll_due` (`+1 µs` hoặc `+20 µs`).
- **Root-Cause Fix**:
  Thay vì cưỡng bức chuyển trạng thái ngay trong `_v316_start_source_direct_ack`, đặt `source_listen_poll_due[e, other]` tối đa là `s.now[e] + 1` (khi đang `ST_DIFS`/`ST_BACKOFF`) hoặc giữ lịch poll `1 µs` / `20 µs` để Phase 2 (`_phase_poll_v386`) tự kiểm tra CCA và đóng băng backoff với `backoff_rem` chính xác theo thời điểm thực.
```python
# event_queue_v383.py — trong _v316_start_source_direct_ack
if st_o == ST_DIFS or st_o == ST_BACKOFF:
    poll_t = s.now[e] + wp.int64(1)
    if s.source_listen_poll_due[e, o] < wp.int64(0) or poll_t < s.source_listen_poll_due[e, o]:
        s.source_listen_poll_due[e, o] = poll_t
```
- **Tuân thủ `<= 500 LOC/file`**: `event_queue_v383.py` (418 LOC -> ~422 LOC) và `mac_v67.py` (315 LOC) đều `<= 500 LOC`.
- **Non-mocked Regression Test**:
  Chạy `one_hop_world_v365` so sánh dấu vết thời gian đóng băng/phát hiện kênh bận giữa GPU/Warp kernel và `UavNetSim/mac/csma_ca.py` khi một ACK sidecar bắt đầu phát giữa chừng lúc radio khác đang `ST_BACKOFF`: xác nhận `backoff_rem` được giảm đúng 1 slot / đóng băng tại `t + 1 µs` (không mất 0-µs hoặc sai lệch 1 slot).

---

### `Y3-C06` — Radio Chết (`radio_alive == 0`) Vẫn Đóng Góp RF & Không Dọn Trạng Thái TX/ACK
- **Metadata**: `ID`: `Y3-C06` | `Severity`: `HIGH` | `Bug_Class`: `CODE_BUG` | `Reachability`: `SHARED_CORE` | `V387_Status`: `UNFIXED_IN_V387`
- **File & Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:15-38, 71-95` (`_accumulate_rf_v383`, `_source_overlap_energy_v384`)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:51, 143`
- **Root Cause**:
  1. `_accumulate_rf_v383` và `_source_overlap_energy_v384` duyệt qua tất cả `other in range(dims.n_radio)` nhưng thiếu guard `if s.radio_alive[e, other] == wp.uint8(0): continue`.
  2. Khi một UAV/radio cạn pin hoặc chết (`radio_alive[e, r] = 0`) đúng lúc đang `ST_TX` hoặc `ack_active == 1`, `events_v67.py` / `radio_energy_v383.py` không dọn `state[e, r]`, `ack_active[e, r]`, `tx_finish_due[e, r]`, `ack_finish_due[e, r]`, khiến radio "ma" tiếp tục phát nhiễu RF cho các UAV còn sống.
- **Root-Cause Fix**:
  1. Bổ sung `if s.radio_alive[e, other] == wp.uint8(0): continue` ở đầu vòng lặp `other` trong `_accumulate_rf_v383` và `_source_overlap_energy_v384` (`source_overlap_v383.py`), cũng như trong `_sum_interf_v67` (`mac_v67.py`).
  2. Bổ sung helper `_clear_dead_radio_v386(s, dims, e, r)` (gọi khi đánh dấu `radio_alive == 0` hoặc đầu step trong `events_v67.py`) để đưa `state = ST_IDLE`, `ack_active = 0`, `tx_finish_due = -1`, `ack_finish_due = -1`, `frozen = 0`, `active_slot = -1`.
- **Tuân thủ `<= 500 LOC/file`**: `source_overlap_v383.py` (154 LOC -> ~162 LOC), `mac_v67.py` (315 LOC -> ~320 LOC).
- **Non-mocked Regression Test**:
  Cho UAV A bắt đầu `ST_TX`, sau đó đặt `radio_alive[0, A] = 0` giữa frame; chạy tiếp 500 µs và kiểm tra `busy_rf_w` tại UAV B ở khoảng cách gần bằng `0.0` (chỉ còn noise floor), đồng thời `state[0, A] == ST_IDLE` và `ack_active[0, A] == 0`.

---

### `Y3-C07` — `mission_v80.py:139` Ghi Đè `ack_tx_power_w = 0.1`, Vô Hiệu Hóa Kế Thừa `tx_power_w`
- **Metadata**: `ID`: `Y3-C07` | `Severity`: `HIGH` | `Bug_Class`: `CODE_BUG` | `Reachability`: `SHARED_CORE` | `V387_Status`: `UNFIXED_IN_V387`
- **File & Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:139`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/ack_rf_v383.py:6` (`ack_tx_w_v383`)
- **Root Cause**:
  `GPUWorldV80Params` đặt mặc định `ack_power_w_v373: float = 0.1`, và `mission_v80.py:139` gán vô điều kiện `self.network.dims.ack_tx_power_w = float(params.ack_power_w_v373)` (`0.1 > 0.0`). Trong `ack_rf_v383.py:6`, logic `ack_tx_w_v383` viết `return ack_w if ack_w > 0.0 else base_w`, khiến nhánh `else base_w` (kế thừa `tx_power_w`) trở thành dead code mỗi khi người dùng cấu hình `tx_power_w != 0.1` (ví dụ `0.25 W` hay `0.05 W`) mà không chỉnh `ack_power_w_v373`.
- **Root-Cause Fix**:
  1. Đổi kiểu trường cấu hình trong `GPUWorldV80Params`: `ack_power_w_v373: Optional[float] = None`.
  2. Trong `mission_v80.py:139`:
     ```python
     self.network.dims.ack_tx_power_w = (
         float(params.ack_power_w_v373)
         if params.ack_power_w_v373 is not None
         else 0.0
     )
     ```
     Khi `ack_power_w_v373 is None`, `dims.ack_tx_power_w = 0.0` giúp `ack_tx_w_v383` kế thừa đúng `base_w` (`tx_power_w`), còn khi truyền tường minh (ví dụ `0.1`), giá trị đó được áp dụng chính xác.
- **Tuân thủ `<= 500 LOC/file`**: `mission_v80.py` (409 LOC -> ~413 LOC), `ack_rf_v383.py` không cần sửa.
- **Non-mocked Regression Test**:
  Khởi tạo `GPUWorldV80` với `tx_power_w = 0.5` và `ack_power_w_v373 = None`; kiểm tra `ack_tx_w_v383(...) == 0.5`. Khởi tạo lại với `ack_power_w_v373 = 0.1`; kiểm tra `ack_tx_w_v383(...) == 0.1`.

---

### `Y3-C08` — `reset_v67.py:139` Đặt `dsdv_purge_due` Cho Slot Mở Rộng Cả Khi `neighbor82_v377 != 0`
- **Metadata**: `ID`: `Y3-C08` | `Severity`: `MEDIUM` | `Bug_Class`: `CODE_BUG` | `Reachability`: `ACTIVE_NEIGHBOR82` | `V387_Status`: `UNFIXED_IN_V387`
- **File & Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:137-139`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:212-215, 258-260`
- **Root Cause**:
  `reset_v67.py:139` khởi tạo `dsdv_purge_due[e, r + dims.n_radio] = DSDV_WAITING_POLL_US` (`600_000`) chỉ kiểm tra điều kiện DSDV nhưng **thiếu** `and dims.neighbor82_v377 == 0`. Khi chạy chế độ Neighbor82 (`neighbor82_v377 == 1`), `events_v67.py` vẫn bị đánh thức không cần thiết tại mỗi mốc `600_000 µs` bởi timer DSDV waiting-list không tồn tại, gây phân mảnh bước sự kiện và sai lệch nhịp bước `t_min`.
- **Root-Cause Fix**:
  Thêm điều kiện `and dims.neighbor82_v377 == 0` tại `reset_v67.py:139` (và đặt `dsdv_purge_due[e, r + dims.n_radio] = wp.int64(-1)` khi `neighbor82_v377 != 0`), đồng thời thêm guard tương ứng trong `events_v67.py:212-215, 258-260` (sau khi tách sang `event_phases_v386.py`).
```python
# reset_v67.py:137-139
if dims.routing_mode == ROUTE_DSDV and dims.neighbor82_v377 == 0:
    s.dsdv_purge_due[e, r] = wp.int64(DSDV_PURGE_POLL_US)
    s.dsdv_purge_due[e, r + dims.n_radio] = wp.int64(DSDV_WAITING_POLL_US)
else:
    s.dsdv_purge_due[e, r] = wp.int64(-1)
    s.dsdv_purge_due[e, r + dims.n_radio] = wp.int64(-1)
```
- **Tuân thủ `<= 500 LOC/file`**: `reset_v67.py` (291 LOC -> ~294 LOC).
- **Non-mocked Regression Test**:
  Chạy `reset` với `neighbor82_v377 = 1` và kiểm tra toàn bộ mảng `s.dsdv_purge_due` bằng `-1`; chạy step qua mốc `600_000 µs` xác nhận không phát sinh sự kiện timer DSDV nào.

---

### `Y3-C09` — Direct PHY ACK Sidecar Chạy Song Song Với `ST_TX` (`RESEARCH_DESIGN`)
- **Metadata**: `ID`: `Y3-C09` | `Severity`: `MEDIUM` | `Bug_Class`: `RESEARCH_DESIGN` | `Reachability`: `ACTIVE_NEIGHBOR82` | `V387_Status`: `UNFIXED_IN_V387`
- **File & Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:257-264`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:261-285`
  - Tham chiếu: `third_party/UavNetSim/`
- **Root Cause & Phân loại**:
  Direct PHY ACK sidecar cho phép một radio phát ACK song song trong khi chính radio đó đang `ST_TX` (hoặc ngay lập tức không qua half-duplex guard). Trọng tài xác nhận đây là hành vi tương thích có chủ đích với UavNetSim-v1 SimPy quirk (`RESEARCH_DESIGN`), nhưng cần khả năng bật chế độ half-duplex chuẩn 802.11 trong nghiên cứu ablation.
- **Root-Cause Fix (Controlled Opt-in Switch)**:
  1. **Giữ mặc định** (`neighbor82_half_duplex_ack: int = 0` trong `dims` / `False` trong `GPUWorldV80Params`) để bảo toàn 100% parity với UavNetSim-v1.
  2. Khi bật `neighbor82_half_duplex_ack == 1` trong `event_finish_v383.py` và `event_queue_v383.py`: nếu receiver đang ở `ST_TX` (`state[e, rx] == ST_TX`), không kích hoạt `ack_active` song song (trì hoãn hoặc từ chối ACK sidecar theo chuẩn half-duplex).
- **Tuân thủ `<= 500 LOC/file`**: `event_finish_v383.py` (300 LOC -> ~308 LOC), `event_queue_v383.py` (418 LOC -> ~424 LOC).
- **Non-mocked Regression Test**:
  (1) Mặc định (`False`): tái hiện đồng thời `ST_TX` + direct ACK sidecar khớp UavNetSim-v1; (2) Opt-in (`True`): khi receiver đang `ST_TX`, không cho phép `ack_active == 1` chồng lấn cùng lúc.

---

### `Y3-C10` — `GPUWorldV80Params.validate()` Khóa Cứng `device == 'cpu'` & Cấm `source_dynamic_phy_v330` (`RESEARCH_DESIGN`)
- **Metadata**: `ID`: `Y3-C10` | `Severity`: `MEDIUM` | `Bug_Class`: `RESEARCH_DESIGN` | `Reachability`: `ACTIVE_NEIGHBOR82` | `V387_Status`: `UNFIXED_IN_V387`
- **File & Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:54-108` (`GPUWorldV80Params.validate`)
- **Root Cause & Phân loại**:
  `GPUWorldV80Params.validate()` khóa Neighbor82, power controls, và radio listen energy về `device == 'cpu'` và cấm `source_dynamic_phy_v330` khi chạy Neighbor82 để bảo vệ parity CPU trong giai đoạn Pilot. Đây là `RESEARCH_DESIGN` guard, nhưng chặn đường benchmark CUDA và ablation dynamic PHY.
- **Root-Cause Fix (Controlled Opt-in Switch)**:
  Giữ nguyên CPU parity guard làm mặc định an toàn, đồng thời bổ sung 2 cờ opt-in tường minh vào `GPUWorldV80Params`:
  - `allow_cuda_experimental_v387: bool = False`
  - `allow_dynamic_phy_neighbor82_v387: bool = False`
  Chỉ nới lỏng điều kiện tương ứng trong `validate()` khi cờ opt-in được bật tường minh (kèm `warnings.warn` ghi rõ chế độ thí nghiệm).
- **Tuân thủ `<= 500 LOC/file`**: `mission_v80.py` (409 LOC -> ~420 LOC).
- **Non-mocked Regression Test**:
  Xác nhận `GPUWorldV80Params(device='cuda').validate()` vẫn raise `ValueError` ở mặc định, và pass khi đặt `allow_cuda_experimental_v387=True`; tương tự cho `source_dynamic_phy_v330=True` với `allow_dynamic_phy_neighbor82_v387=True`.

---

### `Y3-C11` — Sai Thang Đo Q8 Khi `aoi_ewma == 1, static_raw_count == False` Trong `mac_delivery_v383.py`
- **Metadata**: `ID`: `Y3-C11` | `Severity`: `HIGH` | `Bug_Class`: `CODE_BUG` | `Reachability`: `SHARED_CORE` | `V387_Status`: `UNFIXED_IN_V387`
- **File & Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:156-203`
- **Root Cause**:
  Khi `aoi_ewma == 1` và `static_raw_count == False`, bảng trạng thái lưu giá trị EWMA ở dạng fixed-point Q8 (`0..256`), nhưng `mac_delivery_v383.py:156-203` lại so sánh `int(np_v) > old_pos` (trong đó `old_pos` đã bị nhân hoặc suy giảm theo thang thực/Q8 không đồng bộ) và cộng trực tiếp delta Q8 vào `gcs_max_gain_v364` / `peer_max_gain_v364`, gây **phóng đại 256×** giá trị gain và bỏ sót các bản cập nhật mới sau khi giá trị cũ bị decay.
- **Root-Cause Fix**:
  Chuẩn hóa tường minh Q8 về float `[0.0, 1.0]` bằng `wp.float32(np_v) / 256.0` (hoặc đồng nhất Q8 trên cả hai vế so sánh khi cập nhật bảng, rồi chia `256.0` trước khi cộng vào `gcs_max_gain_v364` / `peer_max_gain_v364`).
```python
# mac_delivery_v383.py — khi aoi_ewma == 1 và static_raw_count == False
new_val = wp.float32(np_v) / 256.0
old_val = s.gcs_grid_val[e, cell_idx]  # float [0, 1]
if new_val > old_val:
    delta = new_val - old_val
    s.gcs_grid_val[e, cell_idx] = new_val
    s.gcs_max_gain_v364[e] += delta
```
- **Tuân thủ `<= 500 LOC/file`**: `mac_delivery_v383.py` (261 LOC -> ~265 LOC).
- **Non-mocked Regression Test**:
  Chạy `mac_delivery` với `aoi_ewma = 1, static_raw_count = False` trên một cell có giá trị cũ đã decay xuống `0.5` và gói mới mang Q8 `256` (`1.0`). Kiểm tra `gcs_max_gain_v364` tăng đúng `+0.5` (không phải `+128.0` hay `+256.0`) và cập nhật được ghi nhận khi `np_v` mới lớn hơn mức đã decay.

---

### `Y3-C12` — `stats_retry` Tăng Trước Khi Kiểm Tra `ret >= dims.max_retx` (+25% Overcount)
- **Metadata**: `ID`: `Y3-C12` | `Severity`: `HIGH` | `Bug_Class`: `CODE_BUG` | `Reachability`: `ACTIVE_NEIGHBOR82` | `V387_Status`: `UNFIXED_IN_V387`
- **File & Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:351-357, 382-388` (sau khi tách nằm trong `event_phases_v386.py`)
  - Tham chiếu: `third_party/UavNetSim/mac/csma_ca.py:171-181`
- **Root Cause**:
  Tại cả 2 nhánh xử lý timeout ACK / collision (`events_v67.py:351-357` và `382-388`), `stats_retry` được cộng `+1` **trước** nhánh `if ret >= dims.max_retx:`. Khi gói đạt giới hạn `MAX_RETRANSMISSION_ATTEMPT = 5` và bị hủy bỏ hoàn toàn (không phát lại nữa), `stats_retry` vẫn bị tăng thêm 1 lần thừa (+25% overcount ở `max_retx = 5`), trái ngược với `UavNetSim/mac/csma_ca.py:171-181` nơi `retry_times` chỉ tính các lần retransmit thực sự.
- **Root-Cause Fix**:
  Đẩy `s.stats_retry[e, r] += 1` vào nhánh `else:` (chỉ khi `ret < dims.max_retx` và gói thực sự được đưa lại vào hàng đợi / retransmit).
```python
# event_phases_v386.py (tách từ events_v67.py:351-357, 382-388)
ret = int(s.q_retx[e, r, slot]) + 1
if ret >= dims.max_retx:
    _drop_slot_v67(s, dims, e, r, slot)
    s.stats_drop_retx[e, r] += 1
else:
    s.q_retx[e, r, slot] = wp.uint8(ret)
    s.stats_retry[e, r] += 1
    # ... lên lịch backoff kế tiếp
```
- **Tuân thủ `<= 500 LOC/file`**: Thực hiện ngay trong `event_phases_v386.py` (~185 LOC).
- **Non-mocked Regression Test**:
  Gửi 1 gói tới đích không tồn tại/nhiễu hoàn toàn với `max_retx = 5` trên CPU/Warp; kiểm tra `stats_drop_retx == 1` và `stats_retry == 4` (tức 1 lần phát đầu + 4 lần phát lại = 5 lần TX, khớp `UavNetSim/mac/csma_ca.py`), không phải `stats_retry == 5`.

---

### `Y3-C13` — `cw_inclusive_upper = 1` Mặc Định Ở Tầng Thấp (`RESEARCH_DESIGN`)
- **Metadata**: `ID`: `Y3-C13` | `Severity`: `MEDIUM` | `Bug_Class`: `RESEARCH_DESIGN` | `Reachability`: `ACTIVE_NEIGHBOR82` | `V387_Status`: `UNFIXED_IN_V387`
- **File & Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/runtime_v67.py:77`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:47-50`
  - Tham chiếu: `third_party/UavNetSim/mac/csma_ca.py:68-70` (`randint(0, cw - 1)`), `mission_v79_parameters.py:100-103`
- **Root Cause & Phân loại**:
  `WarpCompressedRadioNetworkV67` mặc định `cw_inclusive_upper = 1` (chọn backoff trong `[0, CW]` theo IEEE 802.11 chuẩn), trong khi `UavNetSim/mac/csma_ca.py:68-70` dùng `randint(0, cw - 1)` (`cw_inclusive_upper = 0`). `mission_v79_parameters.py:100-103` đã cấu hình `0` cho `uavnetsim_a2a`. Đây là `RESEARCH_DESIGN` parameter switch.
- **Root-Cause Fix (Controlled Config Switch)**:
  Giữ `cw_inclusive_upper: int = 1` làm mặc định ở tầng thấp `WarpCompressedRadioNetworkV67` để tương thích chuẩn IEEE 802.11, nhưng:
  1. Bổ sung trường tường minh `cw_inclusive_upper: bool` vào `GPUWorldV80Params` (mặc định `False` khi chạy profile `uavnetsim_a2a` / Neighbor82 parity, hoặc `True` cho 802.11 chuẩn) và truyền thẳng xuống `dims.cw_inclusive_upper`.
  2. Ghi log/validate rõ ràng trong `GPUWorldV80Params.validate()` để không bao giờ âm thầm dùng `[0, CW]` khi đang yêu cầu UavNetSim parity.
- **Tuân thủ `<= 500 LOC/file`**: `runtime_v67.py` (434 LOC -> ~438 LOC), `mac_storage_v383.py` (232 LOC).
- **Non-mocked Regression Test**:
  Chạy 200 lần bốc thăm backoff với `CW = 1` và `cw_inclusive_upper = 0` -> 100% kết quả bằng `0`; với `cw_inclusive_upper = 1` -> xuất hiện cả `0` và `1`.

---

### `Y3-C14` — Độ Lệch Pha `328 µs` Giữa `hello_rx_at_us` (`t_start`) và `route_expiry` (`t_end + ROUTE_TTL_US`)
- **Metadata**: `ID`: `Y3-C14` | `Severity`: `MEDIUM` | `Bug_Class`: `CODE_BUG` | `Reachability`: `ACTIVE_NEIGHBOR82` | `V387_Status`: `UNFIXED_IN_V387`
- **File & Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/one_hop_world_v365.py:50-59`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:179`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py:288, 293`
- **Root Cause**:
  Trong Neighbor82/HELLO, `hello_rx_at_us` ghi nhận thời điểm bắt đầu nhận/phát (`t_start`), trong khi `route_expiry` tại `routing_v312.py:288, 293` được tính từ thời điểm hoàn tất nhận frame (`t_end + ROUTE_TTL_US`). Khoảng thời gian truyền HELLO frame (`328 µs`) tạo ra lệch pha `328 µs` giữa hai đồng hồ hết hạn lân cận.
- **Root-Cause Fix**:
  Chuẩn hóa cả `hello_rx_at_us` và `route_expiry` về cùng mốc **hoàn tất thu nhận (`t_end = s.now[e]`)** tại thời điểm decode thành công ở Phase Finish (hoặc cộng nhất quán `+ frame_airtime_us` vào `hello_rx_at_us` khi ghi nhận tại `t_start`).
- **Tuân thủ `<= 500 LOC/file`**: `one_hop_world_v365.py` (250 LOC), `mac_v67.py` (315 LOC), `routing_v312.py` (323 LOC) đều `<= 500 LOC`.
- **Non-mocked Regression Test**:
  Cho UAV A phát 1 bản tin HELLO tới UAV B trong `one_hop_world_v365`; kiểm tra `route_expiry - hello_rx_at_us == ROUTE_TTL_US` chính xác từng `1 µs` (sai số `0 µs`, không lệch `328 µs`).

---

### `Y3-C15` — Hardcode `[:6]`, `range(6)`, `r == 6`, và `0.1 W` Baseline (`NEW_IN_V387`)
- **Metadata**: `ID`: `Y3-C15` | `Severity`: `MEDIUM` | `Bug_Class`: `CODE_BUG` | `Reachability`: `ACTIVE_NEIGHBOR82` | `V387_Status`: `NEW_IN_V387`
- **File & Line**:
  - `scripts/gpu/one_hop_energy_ledger_v386.py:15-27, 71-74` (dòng 74 mới trong V387: `[:, :6]`)
  - `research/zhang_xue/src/zhang_xue/gpu/one_hop_world_v365.py:71, 73, 162, 169, 178`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:146, 246, 279, 286, 288, 310`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/dest_v341.py`, `gcs_rf_v323.py`, `ack_power_v373.py`
- **Root Cause**:
  Các script và wrapper vẫn hardcode giả định cố định 6 UAV + 1 GCS (`[:, :6]`, `range(6)`, `r == 6`) và công suất `0.1 W` ở một số chỗ tính ledger/baseline. Khi chạy bài toán với `n_uav != 6` (ví dụ 4 UAV hoặc 10 UAV) hoặc `tx_power_w != 0.1`, các lát cắt `[:6]` cắt nhầm hoặc bỏ sót UAV.
- **Root-Cause Fix**:
  1. Trong `one_hop_energy_ledger_v386.py`: nhận `n_uav: int` từ `world.n_uav` / `dims.n_uav` và `tx_power_w: float` từ `dims.tx_power_w` (thay `[:, :6]` bằng `[:, :n_uav]`).
  2. Trong `one_hop_world_v365.py`, `mission_v80.py`, `dest_v341.py`, `gcs_rf_v323.py`, `ack_power_v373.py`: thay toàn bộ `range(6)` -> `range(n_uav)` / `range(dims.n_uav)`, thay `r == 6` -> `r == dims.gcs_idx` (hoặc `dims.n_uav`), và đọc công suất từ `dims.tx_power_w`.
- **Tuân thủ `<= 500 LOC/file`**: Tất cả các file liên quan (`87`, `250`, `409`, `91`, `19`, `41` LOC) đều giữ nguyên dưới `500 LOC`.
- **Non-mocked Regression Test**:
  Chạy `one_hop_world_v365` và `one_hop_energy_ledger_v386` với cấu hình `n_uav = 4` (`n_radio = 5`) và `n_uav = 8` (`n_radio = 9`), `tx_power_w = 0.25`: khẳng định không lỗi shape, năng lượng mọi UAV `0..n_uav-1` được ghi nhận đầy đủ, và GCS tại `r == n_uav` không bị tính nhầm vào mảng UAV.

---

### `Y3-C16` — 3 Lỗi Legacy Trong `event_finish_v383.py` & `mac_v67.py`
- **Metadata**: `ID`: `Y3-C16` | `Severity`: `MEDIUM` | `Bug_Class`: `CODE_BUG` | `Reachability`: `LEGACY` | `V387_Status`: `UNFIXED_IN_V387`
- **File & Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:77, 94, 108, 237, 240`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:57, 64`
- **Root Cause**:
  1. Ở nhánh `ST_TX_ACK` (`event_finish_v383.py:77, 94, 108`), `ST_IDLE` bị reset trước khi gọi `_frame_airtime_v67`, làm mất thông tin frame để tính airtime chính xác thay vì dùng `finished_us` (tương ứng thời lượng thực đã phát).
  2. Dòng `240` trong `event_finish_v383.py` lặp lại phép gán `q_expiry` trùng với dòng `237`.
  3. Trong `mac_v67.py:57, 64` (`_sum_interf_v67`), khi `rx_lock_direct_ack == 1`, tham số kênh loại trừ `excl` truyền sai kênh của gói đang khóa thay vì kênh của ACK sidecar.
- **Root-Cause Fix**:
  1. Lưu `finished_us = s.tx_finish_due[e, r] - s.tx_start_us[e, r]` (hoặc tính trước khi reset sang `ST_IDLE`) tại `event_finish_v383.py:77, 94, 108`.
  2. Xóa dòng `q_expiry` thừa tại `event_finish_v383.py:240`.
  3. Tại `mac_v67.py:57, 64`, khi `rx_lock_direct_ack == 1`, lấy `excl = s.ack_chan[e, rx]` (kênh ACK thực tế) thay vì kênh dữ liệu chính.
- **Tuân thủ `<= 500 LOC/file`**: `event_finish_v383.py` (300 LOC -> ~299 LOC), `mac_v67.py` (315 LOC).
- **Non-mocked Regression Test**:
  Chạy chế độ `LEGACY` (`neighbor82_v377 = 0`) với gói `ST_TX_ACK` đa kênh: xác nhận `ack_tx_airtime_us` khớp độ dài `ACK_FRAME_US` (không bằng 0), và nhiễu ngoại kênh không làm giảm SINR của `rx_lock_direct_ack == 1`.

---

### `Y3-C17` — Vòng Lặp Re-Poison DSDV Vô Hạn Mỗi 2 Giây (`RESEARCH_DESIGN`)
- **Metadata**: `ID`: `Y3-C17` | `Severity`: `LOW` | `Bug_Class`: `RESEARCH_DESIGN` | `Reachability`: `LEGACY` | `V387_Status`: `UNFIXED_IN_V387`
- **File & Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py:120-149`
  - Tham chiếu: `third_party/UavNetSim/routing/dsdv/dsdv_routing_table.py:62-75`
- **Root Cause & Phân loại**:
  Khi một tuyến hết hạn và bị đánh dấu vô cực (`metric = INF`), bộ định tuyến DSDV tiếp tục tái kích hoạt purge/re-poison mỗi `2 s` vô hạn. Đối chiếu cho thấy hành vi này khớp 100% với `UavNetSim/routing/dsdv/dsdv_routing_table.py:62-75` (`RESEARCH_DESIGN`).
- **Root-Cause Fix (Controlled Opt-in Switch)**:
  **Giữ mặc định** (`dsdv_no_infinite_repoison: int = 0`) để bảo toàn parity với UavNetSim-v1; bổ sung cờ opt-in `dsdv_no_infinite_repoison: bool = False` (khi bật `= 1`, chỉ đánh dấu `INF` một lần cho tới khi nhận được route update seq mới hơn, tránh broadcast/purge lặp vô hạn).
- **Tuân thủ `<= 500 LOC/file`**: `routing_v312.py` (323 LOC -> ~328 LOC).
- **Non-mocked Regression Test**:
  Chạy DSDV qua mốc `10 s` sau khi 1 node biến mất: với `dsdv_no_infinite_repoison=False` giữ đúng số lần purge mỗi 2s như UavNetSim; với `True` chỉ purge đúng 1 lần.

---

### `Y3-C18` — GCS Eviction Khi Hàng Đợi Toàn `PKT_E2E_ACK` & Phân Tách Local Drop Khỏi `censored_unreceived`
- **Metadata**: `ID`: `Y3-C18` | `Severity`: `MEDIUM` | `Bug_Class`: `CODE_BUG` | `Reachability`: `ACTIVE_NEIGHBOR82` | `V387_Status`: `PARTIAL_FIX_V387`
- **File & Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:88-120`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:365`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:54-59`
  - Tham chiếu: `tests/test_v387_x3_c01_ack_no_starve.py:11-12, 31`
- **Root Cause**:
  V387 đã sửa ưu tiên tránh `PKT_E2E_ACK` bị starvation bởi `PKT_DATA`, nhưng còn 2 lỗ hổng:
  1. GCS (`r == dims.gcs_idx`) không bao giờ chứa `PKT_DATA` (`inject_v67.py:365` chỉ bơm `PKT_E2E_ACK` trên GCS). Khi hàng đợi GCS đầy toàn `PKT_E2E_ACK` và có thêm `PKT_E2E_ACK` mới, `_qpush_v67` không tìm được `PKT_DATA` để evict nên drop nhầm ACK mới (thay vì evict ACK cũ nhất hoặc ưu tiên cùng `dst` để thay thế ACK lỗi thời cho cùng UAV).
  2. Khi một `PKT_DATA` bị local-drop/evict trong `_qpush_v67`, cần **giữ nguyên** đóng góp của nó vào mẫu số PDR (`pdr_gcs_offered`), nhưng `reset_v67.py:54-59` hiện đếm mọi gói có `pdr_seq_v308 > 0` chưa tới đích là `v313_censored_unreceived_at_reset` — khiến gói đã bị drop cục bộ bị tính nhầm là "censored in flight" lúc reset!
- **Root-Cause Fix**:
  1. Trong `_qpush_v67` (`mac_storage_v383.py`), nếu không có `PKT_DATA` có thể evict (trường hợp GCS toàn `PKT_E2E_ACK`) và gói mới là `PKT_E2E_ACK`: tìm slot không-contend chứa `PKT_E2E_ACK` cũ nhất (ưu tiên cùng `dst` trước, nếu không có thì slot `PKT_E2E_ACK` cũ nhất không phải `protected_slot`) để evict, thay vì bỏ rơi ACK mới nhất.
  2. Thêm mảng bit/cờ `pdr_locally_dropped_v387[e, seq_slot]` (hoặc cập nhật counter `pdr_local_drop_at_qpush[e] += 1` ngay khi `_qpush_v67` / `_drop_slot_v67` hủy một `PKT_DATA` có `pdr_seq_v308 > 0` chưa nhận). Tại `reset_v67.py:54-59`, loại trừ các gói đã đánh dấu `locally_dropped` khỏi `v313_censored_unreceived_at_reset`, đồng thời **không** xóa `pdr_gcs_offered` để mẫu số PDR vẫn tuyệt đối chính xác.
- **Tuân thủ `<= 500 LOC/file`**: `mac_storage_v383.py` (~255 LOC), `reset_v67.py` (~300 LOC).
- **Non-mocked Regression Test**:
  (1) Bơm đầy hàng đợi GCS bằng `PKT_E2E_ACK` cho `dst = 0`, bơm tiếp `PKT_E2E_ACK` mới cho `dst = 0` -> ACK cũ nhất bị thay thế, ACK mới được giữ lại và `test_v387_x3_c01_ack_no_starve.py` vẫn pass 100%.
  (2) Bơm tràn hàng đợi UAV bằng `PKT_DATA` (`q_cap = 2`, bơm 3 gói) rồi gọi `reset`: xác nhận `pdr_gcs_offered == 3`, `pdr_local_drop_at_qpush == 1`, và `v313_censored_unreceived_at_reset == 2` (chỉ tính 2 gói thực sự còn trong hàng đợi lúc reset).

---

### `Y3-C19` — Nhân `s.gain` Tại Thời Điểm Decode Cho Phép Giải Mã Qua 98.75% Blackout Ticks
- **Metadata**: `ID`: `Y3-C19` | `Severity`: `HIGH` | `Bug_Class`: `CODE_BUG` | `Reachability`: `ACTIVE_NEIGHBOR82` | `V387_Status`: `UNFIXED_IN_V387`
- **File & Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:9-39, 139-154`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:163-190`
- **Root Cause**:
  Thay vì tích phân công suất tín hiệu mong muốn (`desired_power = tx_power * s.gain[e, tx, rx]`) theo từng tick `frame_dt` trong suốt quá trình truyền frame, `events_v67.py:163-190` chỉ tích lũy nhiễu và nhân `s.gain` một lần duy nhất tại thời điểm decode cuối frame. Nếu 98.75% thời gian frame nằm trong blackout (`gain == 0` hoặc rất thấp) và chỉ tick cuối cùng kênh thông suốt, bộ giải mã vẫn thu được toàn bộ frame một cách phi vật lý.
- **Root-Cause Fix**:
  Khi `dims.neighbor82_v377 != 0`, tại mỗi tick trong `source_overlap_v383.py`, tích phân trực tiếp `desired_power * frame_dt` vào `s.rx_rf_exposure_v383[e, rx]` (hoặc `rx_sig_energy_v387[e, rx]`) thay vì đợi tới lúc decode mới nhân `s.gain`. Tại thời điểm kết thúc frame (`event_finish_v383.py` / `events_v67.py`), tính `avg_sig_w = rx_sig_energy_v387[e, rx] / frame_airtime_s` để tính SINR trung bình thực tế.
```python
# source_overlap_v383.py — trong mỗi tick khi rx đang khóa thu từ tx_src
if dims.neighbor82_v377 != 0 and rx_locked == 1:
    sig_w = tx_w * s.gain[e, tx_src, rx]
    s.rx_rf_exposure_v383[e, rx] += sig_w * frame_dt_s
```
- **Tuân thủ `<= 500 LOC/file`**: `source_overlap_v383.py` (~170 LOC), `events_v67.py` (~320 LOC sau tách).
- **Non-mocked Regression Test**:
  Tạo kịch bản truyền 1 frame `1000 µs` trong đó `gain = 0.0` ở `987 µs` đầu và `gain = 1e-6` ở `13 µs` cuối: kiểm tra SINR trung bình phản ánh đúng mức suy hao ~`0.0125×` và gói **bị rớt** theo ngưỡng SINR, không giải mã được như trước.

---

### `Y3-C20` — `busy_rf_w = max(p_ch1, p_ch6, p_ch11)` Tính Chồng Kênh Trực Giao
- **Metadata**: `ID`: `Y3-C20` | `Severity`: `MEDIUM` | `Bug_Class`: `CODE_BUG` | `Reachability`: `SHARED_CORE` | `V387_Status`: `UNFIXED_IN_V387`
- **File & Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:96-102`
- **Root Cause**:
  `source_overlap_v383.py:96-102` gán `busy_rf_w = max(p_ch1, p_ch6, p_ch11)` trên mọi kênh trực giao (1, 6, 11) ngay cả khi `dims.source_multichannel != 0`. Hệ quả là một radio đang hoạt động ở kênh 1 bị tính phí RX/CCA bận bởi lưu lượng ở kênh 6 hoặc kênh 11.
- **Root-Cause Fix**:
  Khi `dims.source_multichannel != 0`, chỉ lấy `busy_rf_w` từ đúng kênh hiện tại của radio `ch_r = int(s.chan[e, r])` (`p_ch1` nếu `ch_r == 1`, `p_ch6` nếu `ch_r == 6`, `p_ch11` nếu `ch_r == 11`); chỉ giữ `max(p_ch1, p_ch6, p_ch11)` khi `dims.source_multichannel == 0` (single-channel mode).
- **Tuân thủ `<= 500 LOC/file`**: `source_overlap_v383.py` (~175 LOC).
- **Non-mocked Regression Test**:
  Bật `source_multichannel = 1`, cho cặp (A, B) phát liên tục ở kênh 6, đặt radio C ở kênh 1 trong trạng thái idle lắng nghe: kiểm tra `busy_rf_w` và năng lượng RX/CCA bị tính thêm trên radio C bằng `0` (chỉ có idle floor).

---

### `Y3-C21` — NumPy Reference `compute_channel_gain_numpy_v67` Chưa Sắp Xếp Tọa Độ Đối Xứng Như Warp V387
- **Metadata**: `ID`: `Y3-C21` | `Severity`: `LOW` | `Bug_Class`: `CODE_BUG` | `Reachability`: `SHARED_CORE` | `V387_Status`: `PARTIAL_FIX_V387`
- **File & Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:77-129` (`compute_channel_gain_numpy_v67`)
  - Đối chiếu Warp V387 đã sửa: `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:195-238`
- **Root Cause**:
  V387 đã sửa kernel Warp (`phy_v67.py:195-238`) bằng cách sắp xếp 2 đầu mút theo thứ tự từ điển tọa độ vật lý `(ax, ay, az) <= (bx1, by1, bz1)` để bảo đảm tính đối xứng `gain(i, j) == gain(j, i)` khi tính shadowing/ray-building. Tuy nhiên hàm tham chiếu NumPy `compute_channel_gain_numpy_v67` (`phy_v67.py:77-129`) chưa được cập nhật logic sắp xếp đầu mút tương ứng, gây lệch số học giữa NumPy reference và Warp kernel trên các cặp `(i, j)` có `i > j`.
- **Root-Cause Fix**:
  Áp dụng chính xác phép hoán đổi theo thứ tự từ điển `(ax, ay, az) > (bx1, by1, bz1)` vào `compute_channel_gain_numpy_v67` tại `phy_v67.py:77-129` để khớp 100% với Warp kernel (`phy_v67.py:195-238`).
```python
# phy_v67.py — trong compute_channel_gain_numpy_v67(p, ...)
ax, ay, az = float(p[e, i, 0]), float(p[e, i, 1]), float(p[e, i, 2])
bx1, by1, bz1 = float(p[e, j, 0]), float(p[e, j, 1]), float(p[e, j, 2])
if (ax > bx1) or (ax == bx1 and ay > by1) or (ax == bx1 and ay == by1 and az > bz1):
    ax, bx1 = bx1, ax
    ay, by1 = by1, ay
    az, bz1 = bz1, az
```
- **Tuân thủ `<= 500 LOC/file`**: `phy_v67.py` (290 LOC -> ~298 LOC).
- **Non-mocked Regression Test**:
  Sinh 50 cấu hình tọa độ UAV + tòa nhà ngẫu nhiên, chạy cả `compute_channel_gain_numpy_v67` và Warp kernel `phy_v67`: khẳng định `np.allclose(gain_np, gain_warp, rtol=1e-6, atol=1e-12)` và `gain_np[e, i, j] == gain_np[e, j, i]` cho mọi cặp `(i, j)`.

---

## Kiểm Toán Tuân Thủ Quy Tắc `<= 500 LOC/file`

| File | LOC V387 hiện tại | LOC dự kiến sau sửa | Trạng thái |
|---|---|---|---|
| `inject_v67.py` | **550** (vi phạm) | **~440** | Tách helper đóng gói sang `inject_pack_v386.py` (~120 LOC) |
| `inject_pack_v386.py` (mới) | — | **~120** | Đạt `<= 500 LOC` |
| `events_v67.py` | **483** (sát trần) | **~320** | Tách 4 phase barrier sang `event_phases_v386.py` (~185 LOC) |
| `event_phases_v386.py` (mới) | — | **~185** | Đạt `<= 500 LOC` |
| `runtime_v67.py` | 434 | ~438 | Đạt `<= 500 LOC` |
| `event_queue_v383.py` | 418 | ~424 | Đạt `<= 500 LOC` |
| `mission_v80.py` | 409 | ~420 | Đạt `<= 500 LOC` |
| `routing_v312.py` | 323 | ~328 | Đạt `<= 500 LOC` |
| `mac_v67.py` | 315 | ~320 | Đạt `<= 500 LOC` |
| `event_finish_v383.py` | 300 | ~308 | Đạt `<= 500 LOC` |
| `reset_v67.py` | 291 | ~300 | Đạt `<= 500 LOC` |
| `phy_v67.py` | 290 | ~298 | Đạt `<= 500 LOC` |
| `mac_delivery_v383.py` | 261 | ~265 | Đạt `<= 500 LOC` |
| `mac_storage_v383.py` | 232 | ~255 | Đạt `<= 500 LOC` |
| `source_overlap_v383.py` | 154 | ~175 | Đạt `<= 500 LOC` |
| `one_hop_energy_ledger_v386.py` | 87 | ~90 | Đạt `<= 500 LOC` |
| `radio_energy_v383.py` | 61 | ~65 | Đạt `<= 500 LOC` |
