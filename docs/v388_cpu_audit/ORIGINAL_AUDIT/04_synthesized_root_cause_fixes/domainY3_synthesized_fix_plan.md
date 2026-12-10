# Báo Cáo Tổng Hợp Giải Pháp Sửa Lỗi (Dual-Fix Synthesizer) — V387 Domain Y3

**Phạm vi:** Networking, IEEE 802.11 CSMA/CA, Event Scheduler, Collision/SINR, DSDV vs Neighbor82 & UavNetSim Parity (`c2703f24eb58cdb557a5f67ded5c7b0368a964ed`)  
**Tổng số lỗi đã xác nhận trong `domainY3_arbiter.md`:** **21 issues** (`Y3-C01` .. `Y3-C21`)  
**Loại trừ:** `Y3-R01` (`ARBITER_REJECTED` — false positive trên `step_v316_masked_chunk`)  
**Phân loại tổng quan:**
- **Nhóm `CODE_BUG` (17 issues):**
  - `ACTIVE_NEIGHBOR82` (11): `Y3-C01`, `Y3-C02`, `Y3-C03`, `Y3-C04`, `Y3-C05`, `Y3-C08`, `Y3-C12`, `Y3-C14`, `Y3-C15`, `Y3-C18`, `Y3-C19`
  - `SHARED_CORE` (5): `Y3-C06`, `Y3-C07`, `Y3-C11`, `Y3-C20`, `Y3-C21`
  - `LEGACY` (1): `Y3-C16`
- **Nhóm `RESEARCH_DESIGN` (4 issues — giữ mặc định `UavNetSim-v1`/CPU-guard, thêm cờ ablation opt-in):**
  - `ACTIVE_NEIGHBOR82` (3): `Y3-C09`, `Y3-C10`, `Y3-C13`
  - `LEGACY` (1): `Y3-C17`

---

## 1. Bảng Phân Giải Xung Đột Kiến Trúc (Fix A vs Fix B)

| Issue | Điểm khác biệt giữa Fix A và Fix B | Quyết định hợp nhất & Lý do kỹ thuật (đối chiếu V387 `SOURCE`) |
|---|---|---|
| **`Y3-C02`** | **Fix A:** Tái sử dụng `s.rx_lock_dur_us[e, r]` làm `tx_union_us` trong `route_mode == 2` (0 field ABI mới).<br>**Fix B:** Thêm field `tx_union_airtime_us` vào `state_v67.py` & `layout_v67.py`. | **Chọn Fix A (Zero-ABI).** Trong `route_mode == 2` (`neighbor82_v377 != 0`), `rx_lock_dur_us` không được dùng (chỉ dùng cho `rx_lock_direct_ack` legacy). Tái sử dụng `rx_lock_dur_us` giữ nguyên checkpoint ABI mà vẫn tách bạch `total_us` (năng lượng TX) và `tx_union_us` (năng lượng RX/Listen). |
| **`Y3-C03`** | **Fix A:** Tách 4 `@wp.func` (`_pack_w0_v67`, `_inflight_covers_v305`, `_pack_pending_entry_v276`, `_pack_mule_tier_topk_v384`) sang `inject_mule_v387.py` (~125 LOC).<br>**Fix B:** Tách sang `inject_pack_v386.py` (~120 LOC). | **Chọn Fix A (`inject_mule_v387.py`).** Kiểm tra V387 `SOURCE` cho thấy >25 file (`mission_v78/79/80.py`, `runtime_v67.py`, `tests/*`) import trực tiếp các `@wp.kernel` từ `inject_v67.py`. Tách 4 pure `@wp.func` sang `inject_mule_v387.py` giữ 100% `@wp.kernel` tại `inject_v67.py` (~430–452 LOC `<= 500`), 0 circular import. |
| **`Y3-C04`** | **Fix A:** Giữ `events_v67.py` ~472 LOC bằng cách dời timeout helper sang `event_finish_v383.py`.<br>**Fix B:** Tách 4 phase barrier thành `event_phases_v386.py` (~185 LOC), đưa `events_v67.py` xuống ~320 LOC. | **Chọn Fix B (`event_phases_v386.py`).** `events_v67.py` hiện tại đã 483 LOC (sát trần 500). Phương án Fix A (~472 LOC) quá sát ngưỡng khi thêm logic two-pass; tách 4 phase sang `event_phases_v386.py` giúp `events_v67.py` (~320 LOC) thông thoáng, giữ nguyên chữ ký `step_v67` và `step_v67_unfailed`. |
| **`Y3-C11`** | **Fix A:** Dùng dịch bit `>> 8` cho Q8 (`wp.int32`).<br>**Fix B:** Chia `256.0` (float). | **Chọn Fix A (`>> 8`).** Kiểm tra `state_v67.py:264-265` xác nhận `gcs_max_gain_v364` và `peer_max_gain_v364` đều có kiểu `wp.array(dtype=wp.int32)`. Chia `256.0` sẽ gây lỗi kiểu hoặc cụt về `0` khi `wp.atomic_add(..., wp.int32)`. |
| **`Y3-C18`** | **Fix A:** Evict `PKT_E2E_ACK` cũ cùng `dst` trên GCS + đặt `s.pdr_expiry_v308[e, r, pslot] = s.now[e]` khi evict cục bộ.<br>**Fix B:** Tương tự về GCS fallback, đề xuất cờ đếm riêng. | **Chọn Fix A.** Đặt `pdr_expiry_v308 = s.now[e]` không cần thêm mảng ABI mới, vẫn giữ `pdr_seq_v308 > 0` để bảo toàn mẫu số PDR và `pdr_register_admitted_v384`, đồng thời làm điều kiện `s.pdr_expiry_v308[e, u, k] > s.now[e]` tại `reset_v67.py:58` trả `False` (không đếm nhầm vào `v313_censored_unreceived_at_reset`). |
| **`Y3-C19`** | **Fix A:** Mở rộng shape `rx_sig_energy` trong `layout_v67.py:159` thành `(r_n + (1 + SOURCE_PHY_ACK_CAP) * r_n * r_n,)` (0 field ABI mới).<br>**Fix B:** Ý tưởng tích hợp tương tự. | **Chọn Fix A.** Mở rộng kích thước `rx_sig_energy` (đã tồn tại trong `NetworkBuffersV67` ở `state_v67.py:216`) giữ nguyên 100% số lượng descriptor trong `NetworkBuffersV67`. |

---

## 2. Phương Án Vá Tận Gốc Chi Tiết — Nhóm `CODE_BUG` (17 Issues)

### `[Y3-C01]` — Hàng Đợi `PKT_E2E_ACK` Bị Bỏ Đói Khi `ST_IDLE` Có `frozen == 1` Hoặc Contending `p >= 1`
- **Metadata:** `Severity: HIGH` | `Bug_Class: CODE_BUG` | `Reachability: ACTIVE_NEIGHBOR82` | `V387_Status: PARTIAL_FIX_V387`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:78-124`, `mac_v67.py:93-135`
- **Root Cause:** V387 đã sửa `not (protects_head and p == 0)`, nhưng (1) không bảo vệ `p == 0` khi `state == ST_IDLE` và `frozen[e, r] != 0` (đang giữ `cw_rem` sau CCA busy), và (2) bỏ sót trường hợp `p == 0` là gói không thể định tuyến (`nh < 0`) nên MAC đang tranh chấp slot `p >= 1` (`_first_routable_slot`).
- **Final Optimal Root-Cause Patch:**
  1. Xác định chính xác slot đang giữ backoff `protected_pos = -1`:
     - Nếu `st in (ST_DIFS, ST_BACKOFF, ST_SIFS)` hoặc `(st == ST_IDLE and s.frozen[e, r] != 0)`: tìm `protected_pos` là vị trí `p` đầu tiên có thể định tuyến (giống `_first_routable_slot` trong `mac_v67.py`).
  2. Khi tìm `victim_pos` trong `mac_storage_v383.py:87-101`, thay `not (protects_head and p == 0)` bằng `p != protected_pos`.
  3. Khi `victim_pos < protected_pos`, cập nhật `protected_pos` (và không dịch chuyển sai chỉ số `active_slot`).
- **LOC:** `mac_storage_v383.py` `232 -> ~246 LOC` (`<= 500`).
- **Non-Mocked Regression Test:** Tạo `net` (CPU, `q_cap=4`), đặt `state=ST_IDLE, frozen=1, cw_rem=5`, nhồi 4 `PKT_DATA` (với `p=0` không có route, `p=1` có route), đẩy 1 `PKT_E2E_ACK`: kiểm tra `p=1` được giữ nguyên, `p=3` (hoặc `p=0` nếu không bảo vệ) bị evict đúng quy tắc, `cw_rem` không bị reset.

---

### `[Y3-C02]` — `debit_actual_radio_v383` Trừ `total_us` Cộng Dồn Thay Vì `tx_union_us` Cho Năng Lượng Nghe
- **Metadata:** `Severity: HIGH` | `Bug_Class: CODE_BUG` | `Reachability: ACTIVE_NEIGHBOR82` | `V387_Status: UNFIXED_IN_V387`
- **File & Line:** `radio_energy_v383.py:38-45`, `source_overlap_v383.py:67,86-102`, `events_v67.py`, `scripts/gpu/one_hop_energy_ledger_v386.py:71-75`
- **Root Cause:** Sidecar ACK trong mode-2 có thể chồng lấn với main TX hoặc các ACK khác. `tx_airtime` (`total_us`) cộng dồn thời lượng từng khung nên có thể vượt `dt_s` (`tx_main + sum(ack_us)`), khiến `listen_s = max(0.0, dt_s - total_us * 1e-6)` bị thiếu hụt nghiêm trọng (hoặc bằng `0`), làm sai cả `radio_listen_energy_j` và `funded_idle_baseline_v386`.
- **Final Optimal Root-Cause Patch (Zero-ABI — Fix A):**
  1. Trong `reset_v67.py` (khi reset tick ở đầu `step_v67`), nếu `dims.route_mode == 2`, xóa `s.rx_lock_dur_us[e, r] = 0` (vì mode-2 không dùng `rx_lock_direct_ack`).
  2. Trong `source_overlap_v383.py:_source_overlap_energy_v384`: tại vòng lặp `rx`, nếu `dims.route_mode == 2` và `rx_txing` là `True`, cộng `s.rx_lock_dur_us[e, rx] += dt` (đây chính là **union-merged TX airtime** trên mọi main TX + mọi direct ACK sidecar của `rx`).
  3. Trong `radio_energy_v383.py:40` và `scripts/gpu/one_hop_energy_ledger_v386.py:72-73`:
     ```python
     # radio_energy_v383.py
     tx_union_us = net.rx_lock_dur_us[e, u] if dims.route_mode == 2 else total_us
     listen_s = wp.max(0.0, dt_s - float(tx_union_us) * 1.e-6)
     ```
     ```python
     # one_hop_energy_ledger_v386.py (kết hợp Y3-C15 dùng n_uav)
     uav_n = int(world.params.num_uavs)
     tx_key = "rx_lock_dur_us" if int(getattr(world.params, "route_mode", 0)) == 2 else "tx_airtime"
     tx_us = wp.to_torch(n[tx_key]).detach().cpu()[:, :uav_n].float()
     ```
- **LOC:** `radio_energy_v383.py` `61 -> ~64 LOC`, `source_overlap_v383.py` `<= 200 LOC`, `one_hop_energy_ledger_v386.py` `87 -> ~92 LOC`.
- **Non-Mocked Regression Test:** Chạy 1 tick 10 ms có 1 main TX 800 µs chồng lấn với 2 direct ACK sidecar mỗi cái 300 µs trên cùng radio `u`: kiểm tra `tx_airtime == 1400`, `rx_lock_dur_us` (union) `== 800`, `listen_s == (10000 - 800) * 1e-6`, và `funded_idle_baseline_v386` khớp từng microjoule.

---

### `[Y3-C03]` — Tie-Break `inject_v67.py` Xoay Theo `now // 1_000_000` & Vi Phạm `550 > 500 LOC`
- **Metadata:** `Severity: MEDIUM` | `Bug_Class: CODE_BUG` | `Reachability: ACTIVE_NEIGHBOR82` | `V387_Status: PARTIAL_FIX_V387`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:288,294,337,343` (550 LOC)
- **Root Cause:** V387 đã sửa work-conserving quota (`own_eligible`) và lọc `_inflight_covers_v305`, nhưng vẫn dùng `phase = int(s.now[e]) // 1000000` để xoay vòng tie-break trong `_pack_mule_tier_topk_v384`, khiến các snapshot đồng hạng bị tráo thứ tự mỗi giây vật lý thay vì chọn ổn định theo `next_seq` / `(tier, age, org, cid)`. Đồng thời file đạt **550 LOC > 500 LOC**.
- **Final Optimal Root-Cause Patch (Chốt tách module theo Fix A):**
  1. Tạo module mới `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_mule_v387.py` (~125 LOC `<= 500`), chuyển 4 `@wp.func` thuần túy sang đây:
     - `_pack_w0_v67`
     - `_inflight_covers_v305`
     - `_pack_pending_entry_v276`
     - `_pack_mule_tier_topk_v384`
  2. Trong `inject_v67.py`, import lại 4 `@wp.func` từ `.inject_mule_v387` và giữ **100% các `@wp.kernel` public** (`sense_batch_v67`, `validate_sensing_generations_v67`, `compute_dirty_dest_v67*`, `resolve_compact3_v67*`, `inject_v67*`) tại `inject_v67.py` (~430 LOC `<= 500`) để không làm gãy bất kỳ import nào trong `mission_v78/79/80.py`, `runtime_v67.py`, hay `tests/*`.
  3. Trong `_pack_mule_tier_topk_v384` (nay nằm trong `inject_mule_v387.py`): bỏ `phase = int(s.now[e]) // 1000000`, thay bằng tie-break xác định theo `(tier, gen, org, cid)` hoặc xoay công bằng theo `int(s.next_seq[e])` (chỉ tăng khi có gói mới, không nhảy theo đồng hồ `now`).
- **LOC:** `inject_v67.py` `550 -> ~430 LOC` (`<= 500`); `inject_mule_v387.py` `~125 LOC` (`<= 500`).
- **Non-Mocked Regression Test:** Gọi `inject_v67` với 2 snapshot đồng hạng tại `now = 999_999` và `now = 1_000_001` khi `next_seq` không đổi: thứ tự đóng gói phải giống hệt nhau; kiểm tra tất cả import từ `zhang_xue.gpu.kernels.inject_v67` hoạt động bình thường và cả 2 file `<= 500 LOC`.

---

### `[Y3-C04]` — Single-Pass `for r` Trong `events_v67.py` Gây Thiên Vị Radio-ID Khi Đồng Thời Điểm `t_min`
- **Metadata:** `Severity: HIGH` | `Bug_Class: CODE_BUG` | `Reachability: ACTIVE_NEIGHBOR82` | `V387_Status: UNFIXED_IN_V387`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:231-413` (483 LOC)
- **Root Cause:** Trong `_step_v67_lane`, một vòng lặp `for r in range(n)` duy nhất vừa gọi `_finish_rx_v67` vừa cập nhật `backoff`/`tx_start`/`cca` cho radio `r`. Khi 2 radio cùng có sự kiện tại `t_min`, radio có `r` nhỏ hơn thay đổi trạng thái kênh (`ST_TX`) trước khi radio `r` lớn hơn kịp xử lý pha kết thúc hoặc CCA cùng thời điểm `t_min`.
- **Final Optimal Root-Cause Patch (Chốt tách module theo Fix B):**
  1. Tạo `research/zhang_xue/src/zhang_xue/gpu/kernels/event_phases_v386.py` (~185 LOC `<= 500`) chứa 4 pha đồng bộ (barrier) tại cùng một mốc `t_min`:
     - **Phase 1 (`_phase1_finish_all_v386`):** Kết thúc toàn bộ `ST_TX`, `ST_TX_ACK`, `direct_ack_end`, `ST_SIFS`, `ST_WAIT_ACK` có hạn `== t_min` trước khi bất kỳ radio nào bắt đầu phát mới.
     - **Phase 2 (`_phase2_timers_and_backoff_v386`):** Xử lý hết hạn `ST_DIFS` -> `ST_BACKOFF`, trừ `cw_rem` cho `ST_BACKOFF` có `next_ev == t_min`, xử lý `hello_due` / `dsdv_due` / `source_listen_poll_due`.
     - **Phase 3 (`_phase3_start_tx_v386`):** Khởi chạy các radio đạt `ST_BACKOFF` (`cw_rem == 0`) sang `ST_TX` cùng lúc (cùng nhìn thấy kênh rảnh trước Phase 3).
     - **Phase 4 (`_phase4_sense_freeze_v386`):** Cập nhật đóng băng (`frozen = 1`) / mở băng cho các radio còn lại dựa trên trạng thái kênh mới sau Phase 3.
  2. `events_v67.py` gọi lần lượt 4 pha này trong `_step_v67_lane`, giảm từ `483 LOC -> ~320 LOC` (`<= 500`), giữ nguyên chữ ký `step_v67` và `step_v67_unfailed`.
- **Non-Mocked Regression Test:** Đặt 2 cặp UAV `(0->2)` và `(5->3)` cùng hết backoff tại đúng một mốc `t_min` trong tầm nghe của nhau: kiểm tra hoán vị ID `(0<->5)` cho kết quả va chạm/TX đối xứng 100%, không phụ thuộc thứ tự `r`.

---

### `[Y3-C05]` — `_v316_start_source_direct_ack` Đóng Băng Ngay Thay Vì Lập Lịch `source_listen_poll_due`
- **Metadata:** `Severity: HIGH` | `Bug_Class: CODE_BUG` | `Reachability: ACTIVE_NEIGHBOR82` | `V387_Status: UNFIXED_IN_V387`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:305-317` (418 LOC)
- **Root Cause:** Khi radio `dst` đang `ST_BACKOFF` nhận khung và phát direct PHY ACK sidecar, `_v316_start_source_direct_ack` đặt ngay `frozen[e, dst] = 1` và `next_ev[e, dst] = NEVER_US` thay vì dùng chu kỳ thăm dò `source_listen_poll_due` (`1 µs` khi đang bận / `20 µs` khi rảnh), làm sai lệch thời điểm `DIFS` / `BACKOFF` tiếp tục chạy so với `UavNetSim-v1`.
- **Final Optimal Root-Cause Patch:**
  Trong `event_queue_v383.py:305-317`: bỏ việc đóng băng cưỡng bức trực tiếp nếu `dims.source_listen_poll_v316 != 0` (hoặc đồng bộ với `_sync_listen_v67`), giữ nguyên `source_listen_poll_due = now + 1` (hoặc `20` µs theo trạng thái bận) để vòng lặp listen poll tự nhiên quyết định đóng băng/mở băng qua `_cca_busy_v67`.
- **LOC:** `event_queue_v383.py` `418 -> ~422 LOC` (`<= 500`).
- **Non-Mocked Regression Test:** Cho UAV `dst` đang `ST_BACKOFF` (`cw_rem=4`) phát direct PHY ACK 300 µs: kiểm tra `source_listen_poll_due` vẫn được lập lịch đúng `1 µs`/`20 µs` và tổng thời gian mở lại backoff khớp `UavNetSim-v1` trong sai số `<= 20 µs`.

---

### `[Y3-C06]` — `source_overlap_v383.py` Thiếu Guard `s.radio_alive[e, other] == 0` & Dọn Trạng Thái Radio Chết
- **Metadata:** `Severity: HIGH` | `Bug_Class: CODE_BUG` | `Reachability: SHARED_CORE` | `V387_Status: UNFIXED_IN_V387`
- **File & Line:** `source_overlap_v383.py:15-38,71-95` (154 LOC), `radio_energy_v383.py:59-61`
- **Root Cause:** Khi radio `other` cạn pin (`radio_alive[e, other] == 0`) trong `radio_energy_v383.py:61` hoặc crash, `_accumulate_rf_v383` và `_source_overlap_energy_v384` không kiểm tra `s.radio_alive[e, other] == wp.uint8(0)`, nên vẫn cộng công suất phát "ma" từ `state[e, other]` hoặc `direct_ack_end[e, other + k*n]` vào nhiễu và CCA-busy của các UAV còn sống.
- **Final Optimal Root-Cause Patch:**
  1. Trong `source_overlap_v383.py:_accumulate_rf_v383` (dòng 26) và `_source_overlap_energy_v384` (dòng 71): thêm ngay đầu vòng lặp `other`:
     ```python
     if s.radio_alive[e, other] == wp.uint8(0):
         continue
     ```
  2. Trong `radio_energy_v383.py:59-61` (khi `battery[e, u] <= 0.0`): đặt `net.state[e, u] = ST_IDLE`, `net.next_ev[e, u] = NEVER_US`, `net.active_slot[e, u] = -1`, và xóa `net.direct_ack_end[e, u + k*n] = NEVER_US` cho mọi `k` để trạng thái radio chết sạch hoàn toàn trước bước kế tiếp.
- **LOC:** `source_overlap_v383.py` `<= 200 LOC`, `radio_energy_v383.py` `<= 75 LOC`.
- **Non-Mocked Regression Test:** Cho UAV 0 đang `ST_TX` cạn pin về `0.0 J` (`radio_alive=0`): kiểm tra ở tick tiếp theo `rx_rf_exposure_v383` và `rx_decoded_airtime_us` tại UAV 1 do UAV 0 gây ra đều bằng `0.0` / `0`.

---

### `[Y3-C07]` — `mission_v80.py:139` Ghi Đè Cứng `dims.ack_tx_power_w = 0.1`
- **Metadata:** `Severity: HIGH` | `Bug_Class: CODE_BUG` | `Reachability: SHARED_CORE` | `V387_Status: UNFIXED_IN_V387`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:139` (409 LOC)
- **Root Cause:** `mission_v80.py:139` gán cứng `dims.ack_tx_power_w = 0.1` bất kể cấu hình `GPUWorldV80Params` hoặc kế thừa từ `tx_power_current` qua `ack_tx_w_v383`, làm vô hiệu hóa mọi cấu hình công suất ACK khác `0.1 W`.
- **Final Optimal Root-Cause Patch:**
  Trong `mission_v80.py:139`: chỉ đặt `dims.ack_tx_power_w` từ `self.params.ack_tx_power_w` nếu được cấu hình tường minh (`>= 0.0`), mặc định truyền `-1.0` (hoặc `0.0` tùy quy ước `ack_tx_w_v383`) để `ack_tx_w_v383(dims, s.tx_power_current[e])` kế thừa đúng công suất phát hiện hành khi chưa ghi đè tường minh.
- **LOC:** `mission_v80.py` `409 -> ~412 LOC` (`<= 500`).
- **Non-Mocked Regression Test:** Khởi tạo `GPUWorldV80` với `tx_power_w=0.25` (không đặt `ack_tx_power_w` cứng): kiểm tra `ack_tx_w_v383` trả về `0.25 W`; khi đặt `ack_tx_power_w=0.05`: trả về `0.05 W`.

---

### `[Y3-C08]` — `DSDV_WAITING_POLL_US = 600_000` Vẫn Được Lập Lịch Trong Neighbor82
- **Metadata:** `Severity: MEDIUM` | `Bug_Class: CODE_BUG` | `Reachability: ACTIVE_NEIGHBOR82` | `V387_Status: UNFIXED_IN_V387`
- **File & Line:** `reset_v67.py:137-139`, `events_v67.py:212-215,258-260`
- **Root Cause:** Neighbor82 (`dims.neighbor82_v377 != 0` hoặc `dims.route_mode == 2`) không dùng bảng định tuyến DSDV waiting poll, nhưng `reset_v67.py` và `events_v67.py` vẫn lập lịch `dsdv_due[e, r] = now + DSDV_WAITING_POLL_US` (`600_000 µs`), tạo sự kiện đánh thức giả trên `t_min` mỗi 0.6 s.
- **Final Optimal Root-Cause Patch:**
  1. Trong `reset_v67.py:137-139`: đặt `s.dsdv_due[e, r] = NEVER_US` khi `dims.neighbor82_v377 != 0` (hoặc `dims.route_mode == 2`).
  2. Trong `events_v67.py` (hoặc `event_phases_v386.py`): bọc điều kiện `if dims.neighbor82_v377 == 0 and dims.route_mode != 2:` quanh khối xử lý và tái lập lịch `DSDV_WAITING_POLL_US`.
- **LOC:** `reset_v67.py` `291 -> ~293 LOC`, `event_phases_v386.py` `<= 190 LOC`.
- **Non-Mocked Regression Test:** Chạy Neighbor82 trong `2.0 s` không có lưu lượng: đếm số lần `dsdv_due` kích hoạt `== 0` và `dsdv_due` luôn giữ `NEVER_US`.

---

### `[Y3-C11]` — Kiểm Tra Đơn Điệu Q8 EWMA & Phóng Đại `256×` Trong `mac_delivery_v383.py`
- **Metadata:** `Severity: HIGH` | `Bug_Class: CODE_BUG` | `Reachability: SHARED_CORE` | `V387_Status: UNFIXED_IN_V387`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:156-203` (261 LOC), `state_v67.py:264-265`
- **Root Cause:** Khi `dims.aoi_ewma != 0` (`static_raw_count == False`), `np_v` và `nn_v` được mã hóa fixed-point Q8 (`int32`, nhân `256`). Tuy nhiên `mac_delivery_v383.py:181` kiểm tra `int(np_v) > old_pos` trên đơn vị Q8 thô (nhiễu làm tròn 1/256 cũng kích hoạt `novel_evidence`) và dòng `196-203` cộng thẳng `gain_counts = gain_pos + gain_neg` (chưa dịch bit `>> 8`) vào `s.gcs_max_gain_v364` / `s.peer_max_gain_v364` (`wp.int32`), gây phóng đại `256×`.
- **Final Optimal Root-Cause Patch (Fix A — chuẩn `wp.int32`):**
  ```python
  # mac_delivery_v383.py:181-203
  is_q8 = (dims.aoi_ewma != 0)
  new_p_cnt = (int(np_v) >> 8) if is_q8 else int(np_v)
  old_p_cnt = (old_pos >> 8) if is_q8 else old_pos
  new_n_cnt = (int(nn_v) >> 8) if is_q8 else int(nn_v)
  old_n_cnt = (old_neg >> 8) if is_q8 else old_neg
  if new_info != 0 and (new_p_cnt > old_p_cnt or new_n_cnt > old_n_cnt):
      ...
      prev_pmax = old_p_cnt
      prev_nmax = old_n_cnt
      for other in range(dims.n_uav):
          if other != org and int(s.ledger_gen[e, rx, other, cid]) >= 0:
              op = int(s.ledger_pos[e, rx, other, cid])
              on = int(s.ledger_neg[e, rx, other, cid])
              prev_pmax = wp.max(prev_pmax, (op >> 8) if is_q8 else op)
              prev_nmax = wp.max(prev_nmax, (on >> 8) if is_q8 else on)
      gain_pos = wp.max(0, new_p_cnt - prev_pmax)
      gain_neg = wp.max(0, new_n_cnt - prev_n_cnt)
      gain_counts = gain_pos + gain_neg
  ```
- **LOC:** `mac_delivery_v383.py` `261 -> ~268 LOC` (`<= 500`).
- **Non-Mocked Regression Test:** Bơm 1 quan sát thật (`pos=1`, `Q8=256`) và 1 nhiễu làm tròn Q8 (`256 -> 257`) khi `aoi_ewma=1`: kiểm tra `gcs_max_gain_v364 == 1` (không phải `256`) và `257` không kích hoạt `gcs_novel_evidence_v362`.

---

### `[Y3-C12]` — `stats_retry` Tăng Trước `if ret >= dims.max_retx`
- **Metadata:** `Severity: HIGH` | `Bug_Class: CODE_BUG` | `Reachability: ACTIVE_NEIGHBOR82` | `V387_Status: UNFIXED_IN_V387`
- **File & Line:** `events_v67.py:351-357,382-388` (sau tách pha nằm trong `event_phases_v386.py` / `event_finish_v383.py`)
- **Root Cause:** Khi timeout ACK hoặc va chạm lần cuối (`ret == dims.max_retx`), kernel tăng `s.stats_retry` trước khi kiểm tra `if ret >= dims.max_retx`, khiến gói bị drop do hết lần thử lại bị đếm dư `+1` vào `stats_retry`.
- **Final Optimal Root-Cause Patch:**
  Đảo thứ tự: tăng `ret += 1`, kiểm tra `if ret >= dims.max_retx:` thì drop gói (`stats_drop += 1`, giải phóng slot) và **không** cộng `stats_retry`; chỉ `wp.atomic_add(s.stats_retry, e, 1)` ở nhánh `else` (thật sự lên lịch truyền lại).
- **LOC:** Không tăng dòng ròng (`<= 500`).
- **Non-Mocked Regression Test:** Gửi 1 gói tới đích không tồn tại với `max_retx = 3`: kiểm tra `stats_retry == 2` (hoặc đúng số lần retry thực tế `< max_retx`) và `stats_drop == 1`.

---

### `[Y3-C14]` — Lệch `328 µs` Giữa `hello_rx_at_us` Và `route_expiry`
- **Metadata:** `Severity: MEDIUM` | `Bug_Class: CODE_BUG` | `Reachability: ACTIVE_NEIGHBOR82` | `V387_Status: UNFIXED_IN_V387`
- **File & Line:** `routing_v312.py:288,293`, `scripts/gpu/one_hop_world_v365.py:50-59`, `mac_v67.py:179`
- **Root Cause:** `route_expiry` được neo theo thời điểm bắt đầu TX hoặc lệch `328 µs` (thời lượng khung HELLO) so với `hello_rx_at_us`, làm hàng xóm bị hết hạn sớm `328 µs` hoặc không khớp cửa sổ `neighbor_timeout`.
- **Final Optimal Root-Cause Patch:**
  Đồng bộ `route_expiry` và `hello_rx_at_us` cùng sử dụng thời điểm nhận hoàn tất (`rx_end_us = s.now[e]`) trong `routing_v312.py:288,293` (nếu có dùng `mac_v67.py:179` thì nhất quán chung `now`). Cập nhật kiểm tra tương ứng trong `one_hop_world_v365.py:50-59`.
- **LOC:** `routing_v312.py` `323 -> ~325 LOC` (`<= 500`).
- **Non-Mocked Regression Test:** Nhận HELLO tại `t = 100_000 µs`, kiểm tra `route_expiry - hello_rx_at_us == neighbor_timeout_us` chính xác đến từng microsecond (sai số `0 µs`).

---

### `[Y3-C15]` — Hardcode `6` / `7` / `r == 6` / `0.1 W` Trong Ledger & Scripts
- **Metadata:** `Severity: MEDIUM` | `Bug_Class: CODE_BUG` | `Reachability: ACTIVE_NEIGHBOR82` | `V387_Status: NEW_IN_V387`
- **File & Line:** `scripts/gpu/one_hop_energy_ledger_v386.py:15-27,71-74`, `scripts/gpu/one_hop_world_v365.py`, `mission_v80.py`, `dest_v341.py`, `gcs_rf_v323.py`, `ack_power_v373.py`
- **Root Cause:** Nhiều script và helper (đặc biệt dòng mới `[:, :6]` tại `one_hop_energy_ledger_v386.py:71-74`) vẫn hardcode số UAV = `6`, tổng radio = `7`, `gcs_id = 6`, hoặc `0.1 W`, sẽ sai âm thầm hoặc crash khi chạy cấu hình `n_uav != 6` (ví dụ 4, 8, 12 UAV).
- **Final Optimal Root-Cause Patch:**
  Thay toàn bộ `:6`, `range(6)`, `r == 6` trong các file trên bằng `int(world.params.num_uavs)` / `dims.n_uav` và `int(world.params.gcs_id)` / `dims.gcs_id`; thay `0.1` bằng `float(world.params.tx_power_w)` hoặc `ack_tx_w_v383`.
- **LOC:** `one_hop_energy_ledger_v386.py` `87 -> ~92 LOC`, `one_hop_world_v365.py` `250 -> ~252 LOC` (`<= 500`).
- **Non-Mocked Regression Test:** Chạy `one_hop_energy_ledger_v386` và `funded_idle_baseline_v386` trên mạng `n_uav = 4` (`gcs_id = 4`) và `n_uav = 8` (`gcs_id = 8`): khẳng định shape, tổng năng lượng và đối chiếu sổ cái khớp `0` lỗi.

---

### `[Y3-C16]` — Lỗi `ST_TX_ACK` Post-Idle `_frame_airtime_v67`, Trùng `q_expiry`, & Sai Kênh `_sum_interf_v67` Khi `rx_lock_direct_ack == 1`
- **Metadata:** `Severity: MEDIUM` | `Bug_Class: CODE_BUG` | `Reachability: LEGACY` | `V387_Status: UNFIXED_IN_V387`
- **File & Line:** `event_finish_v383.py:77,94,108,237,240`, `mac_v67.py:57,64`
- **Root Cause:** Ở nhánh legacy `rx_lock_direct_ack == 1`: (1) `ST_TX_ACK` dùng sai `_frame_airtime_v67` sau khi về idle, (2) xóa/kiểm tra trùng `q_expiry`, và (3) `_sum_interf_v67` cộng nhiễu trên kênh mặc định thay vì kênh của direct ACK đang khóa thu.
- **Final Optimal Root-Cause Patch:**
  1. Trong `event_finish_v383.py`: tính đúng airtime ACK từ `rx_lock_dur_us` / độ dài ACK cho `ST_TX_ACK`, loại bỏ gán/đọc trùng `q_expiry`.
  2. Trong `mac_v67.py:57,64`: truyền đúng kênh của direct ACK vào `_sum_interf_v67` khi `rx_lock_direct_ack == 1`.
- **LOC:** `event_finish_v383.py` `300 -> ~306 LOC`, `mac_v67.py` `315 -> ~320 LOC` (`<= 500`).
- **Non-Mocked Regression Test:** Bật `rx_lock_direct_ack = 1`, phát nhiễu ở kênh 1 trong lúc direct ACK thu ở kênh 6: `_sum_interf_v67` phải trả về `0.0`.

---

### `[Y3-C18]` — Thiếu Eviction Fallback `PKT_E2E_ACK` Trên GCS & `pdr_seq_v308` Làm Phồng `v313_censored_unreceived_at_reset`
- **Metadata:** `Severity: MEDIUM` | `Bug_Class: CODE_BUG` | `Reachability: ACTIVE_NEIGHBOR82` | `V387_Status: PARTIAL_FIX_V387`
- **File & Line:** `mac_storage_v383.py:88-120`, `reset_v67.py:54-59`
- **Root Cause:**
  1. Trên GCS (`r == dims.gcs_id`), hàng đợi chỉ chứa `PKT_E2E_ACK` (không có `PKT_DATA`), nên vòng lặp tìm `PKT_DATA` trong `mac_storage_v383.py:96` luôn trả `victim_pos = -1`, làm GCS drop `PKT_E2E_ACK` mới thay vì thay thế `PKT_E2E_ACK` cũ hơn cùng `q_dst` (bản mới mang `ack_origin_gen` lũy tiến).
  2. Khi UAV evict `PKT_DATA` cục bộ, `pdr_seq_v308 > 0` được giữ lại để không hỏng mẫu số PDR, nhưng `reset_v67.py:58` (`seq > 0 and pdr_expiry_v308 > now`) đếm nhầm các gói đã drop cục bộ vào `v313_censored_unreceived_at_reset`.
- **Final Optimal Root-Cause Patch (Fix A):**
  1. Trong `mac_storage_v383.py`: nếu `victim_pos < 0 and r == dims.gcs_id`, tìm `PKT_E2E_ACK` cũ nhất (`p = 0..cnt-1`) có `q_dst == dst` và `p != protected_pos`, `ph != active_slot` để thay thế (coalesce ACK cũ cùng đích).
  2. Khi evict `PKT_DATA` của chính `r` (`q_src == r`), tìm slot tương ứng trong `pdr_seq_v308` và đặt `s.pdr_expiry_v308[e, r, pslot] = s.now[e]`. Nhờ đó `pdr_seq_v308` vẫn `> 0` (bảo toàn mẫu số PDR), còn `reset_v67.py:58` (`pdr_expiry_v308 > s.now[e]`) tự động trả `False`.
- **LOC:** `mac_storage_v383.py` `<= 265 LOC` (`<= 500`).
- **Non-Mocked Regression Test:** (1) Đổ đầy hàng đợi GCS (`q_cap=4`) bằng `PKT_E2E_ACK` cùng `dst=0`, đẩy tiếp `PKT_E2E_ACK` mới -> `push` thành công (`>= 0`). (2) Evict 1 `PKT_DATA` trên UAV 0 rồi reset -> `v313_censored_unreceived_at_reset == 0`.

---

### `[Y3-C19]` — Decode-Time Gain Cho Phép Khung Xuyên Qua 98.75% Blackout
- **Metadata:** `Severity: HIGH` | `Bug_Class: CODE_BUG` | `Reachability: ACTIVE_NEIGHBOR82` | `V387_Status: UNFIXED_IN_V387`
- **File & Line:** `source_overlap_v383.py:9-39,139-154`, `layout_v67.py:159`, `event_queue_v383.py`, `mac_v67.py`
- **Root Cause:** `_source_frame_sinr_v319` nhân `desired_w` với `s.gain[e, tx, rx]` tại thời điểm kết thúc RX (decode time). Nếu kênh bị blackout `98.75%` thời lượng khung và thoát blackout ngay trước lúc kết thúc, khung vẫn giải mã thành công như có LoS toàn phần.
- **Final Optimal Root-Cause Patch (Zero-ABI — Fix A):**
  1. Trong `layout_v67.py:159`: mở rộng shape `"rx_sig_energy"` từ `(r_n,)` thành `(r_n + (1 + SOURCE_PHY_ACK_CAP) * r_n * r_n,)` (**0 field ABI mới** trong `NetworkBuffersV67`).
  2. Xóa `s.rx_sig_energy[e, idx] = 0.0` khi bắt đầu khung TX/ACK (`mac_v67.py` / `event_queue_v383.py`).
  3. Trong `source_overlap_v383.py:_source_overlap_energy_v384`: tích lũy `s.rx_sig_energy[e, idx] += desired_power * frame_dt` cho cả main TX và direct ACK.
  4. Trong `_source_frame_sinr_v319`: khi `dims.neighbor82_v377 != 0`, tính `desired = s.rx_sig_energy[e, idx] / float(wp.max(1, duration))` thay vì lấy `s.gain` tại thời điểm giải mã; giữ nguyên nhánh cũ khi `neighbor82_v377 == 0` để bảo toàn parity `UavNetSim-v1`.
- **LOC:** `layout_v67.py` `330 LOC`, `source_overlap_v383.py` `<= 200 LOC` (`<= 500`).
- **Non-Mocked Regression Test:** Chạy khung `800 µs` với `790 µs` blackout (`gain=0.0`) và `10 µs` LoS cuối khung trong Neighbor82: kiểm tra SINR khớp `(10/800) * tx_p * g_los / noise_w` (sai số `< 1e-3`) và khung bị rớt.

---

### `[Y3-C20]` — `busy_rf_w = max(p_ch1, p_ch6, p_ch11)` Tính Chồng Kênh Trực Giao
- **Metadata:** `Severity: MEDIUM` | `Bug_Class: CODE_BUG` | `Reachability: SHARED_CORE` | `V387_Status: UNFIXED_IN_V387`
- **File & Line:** `source_overlap_v383.py:96-102` (154 LOC)
- **Root Cause:** Khi `dims.source_multichannel != 0`, `busy_rf_w = wp.max(p_ch1, wp.max(p_ch6, p_ch11))` lấy cực đại trên cả 3 kênh trực giao (1, 6, 11), khiến radio đang nghe ở kênh 1 bị tính năng lượng RX/CCA bận bởi lưu lượng ở kênh 6 hoặc 11.
- **Final Optimal Root-Cause Patch:**
  Khi `dims.source_multichannel != 0`, xác định đúng kênh đang lắng nghe của `rx` (`ch_r`, từ `active_slot` / `q_order[0]` hoặc `s.chan`, mặc định `SOURCE_CH_0`) và chọn đúng `p_ch1`, `p_ch6`, hoặc `p_ch11` tương ứng; chỉ giữ `p_ch1 + p_ch6 + p_ch11` khi `dims.source_multichannel == 0`.
- **LOC:** `source_overlap_v383.py` `<= 200 LOC` (`<= 500`).
- **Non-Mocked Regression Test:** Bật `source_multichannel=1`, phát liên tục ở kênh 6, đặt radio 2 nghe ở kênh 1: `rx_decoded_airtime_us[0, 2] == 0`.

---

### `[Y3-C21]` — NumPy Reference `compute_channel_gain_numpy_v67` Chưa Đồng Bộ Sắp Xếp Tọa Độ Đối Xứng Với Warp V387
- **Metadata:** `Severity: LOW` | `Bug_Class: CODE_BUG` | `Reachability: SHARED_CORE` | `V387_Status: PARTIAL_FIX_V387`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:77-129` (290 LOC)
- **Root Cause:** Kernel Warp V387 (`phy_v67.py:195-238`) đã chuẩn hóa `(ax, ay, az) <= (bx1, by1, bz1)` cho cả 5 obstacle mode, nhưng hàm NumPy tham chiếu `compute_channel_gain_numpy_v67` (`phy_v67.py:77-129`) vẫn truyền `(p[e, i], p[e, j])` chưa hoán đổi.
- **Final Optimal Root-Cause Patch:**
  Trong `compute_channel_gain_numpy_v67`: chuẩn hóa cặp đầu mút `(pi, pj)` theo thứ tự từ điển `(x, y, z)` (`pi <= pj`) trước khi tính `dx, dy, dz`, `roof_loss_rect_db`, `segment_box_hit`, và trụ đứng (`fx, fy, z_lo, z_hi`) ở dòng `82-116`.
- **LOC:** `phy_v67.py` `290 -> ~296 LOC` (`<= 500`).
- **Non-Mocked Regression Test:** Chạy `compute_channel_gain_numpy_v67` trên `pos` và `pos[:, ::-1, :]` với tòa nhà hộp/trụ và kiểm tra `g1[0,0,1] == g2[0,1,0]` cũng như khớp Warp kernel (`rtol=1e-6`).

---

## 3. Nhóm `RESEARCH_DESIGN` (4 Issues — Giữ Mặc Định, Thêm Cờ Ablation Opt-In)

| ID | Severity | Reachability | File & Line | Hành vi mặc định (`UavNetSim-v1` / CPU-guard) | Cờ Ablation Opt-In đề xuất & Regression Test |
|---|---|---|---|---|---|
| **`Y3-C09`** | `MEDIUM` | `ACTIVE_NEIGHBOR82` | `event_finish_v383.py:257-264`, `event_queue_v383.py:261-285` | Sidecar direct PHY ACK chạy song song, khớp `Channel._evaluate` của `UavNetSim-v1`. | Thêm `half_duplex_ack_sidecar_v387: int = 0` trong `SimDimsV67`. Mặc định `0` (parity `UavNetSim-v1`); bật `1` để ép bán song công (chỉ nhận/phát 1 luồng tại một thời điểm). Test: so sánh ACK đồng thời với `flag=0` (thành công) vs `flag=1` (bị chặn/xung đột). |
| **`Y3-C10`** | `MEDIUM` | `ACTIVE_NEIGHBOR82` | `mission_v80.py:54-108` (`GPUWorldV80Params.validate()`) | Guard khóa Neighbor82 / power control / listen energy về CPU-only và chặn `source_dynamic_phy_v330` để bảo vệ thí nghiệm chuẩn. | Thêm các cờ opt-in `allow_gpu_neighbor82_v387: bool = False` và `allow_dynamic_phy_v387: bool = False` (mặc định `False` giữ nguyên guard). Test: `validate()` vẫn raise `ValueError` khi mặc định `False`, cho phép chạy CUDA khi `True`. |
| **`Y3-C13`** | `MEDIUM` | `ACTIVE_NEIGHBOR82` | `runtime_v67.py:77` | `cw_inclusive_upper = 1` (`[0, CW]`), khớp chuẩn legacy của dự án. | Phơi bày tường minh `cw_inclusive_upper: int = 1` trong config & validator (`0` = `[0, CW - 1]` chuẩn `UavNetSim-v1` / IEEE 802.11, `1` = `[0, CW]`). Test: kiểm tra phân bố backoff `cw_inclusive_upper=0` nằm trong `[0, CW-1]` và `=1` nằm trong `[0, CW]`. |
| **`Y3-C17`** | `LOW` | `LEGACY` | `routing_v312.py:120-149` | Vòng lặp re-poison DSDV mỗi `2 s` khi `route_dist == 127`, tái hiện `UavNetSim-v1` (`dsdv_routing_table.py:62-75`). | Thêm `dsdv_poison_once_v387: int = 0` trong `SimDimsV67`. Mặc định `0` (>= 4 trigger trong 5 TTL); bật `1` chỉ kích hoạt 1 lần. Test: đếm số trigger trên 5 TTL với `flag=0` (`>= 4`) vs `flag=1` (`== 1`). |

---

## 4. Kiểm Toán Giới Hạn `<= 500 LOC/file` & Zero-ABI Sau Hợp Nhất

| File | LOC V387 hiện tại | LOC dự kiến sau vá | Trạng thái `<= 500 LOC` | Issues áp dụng |
|---|---:|---:|:---:|---|
| `kernels/inject_v67.py` | **550** *(vi phạm)* | **~430** | **ĐẠT** (tách 4 `@wp.func` sang `inject_mule_v387.py`) | `Y3-C03` |
| `kernels/inject_mule_v387.py` *(mới)* | 0 | **~125** | **ĐẠT** | `Y3-C03` |
| `kernels/events_v67.py` | **483** *(sát trần)* | **~320** | **ĐẠT** (tách 4 phase barrier sang `event_phases_v386.py`) | `Y3-C04`, `Y3-C08` |
| `kernels/event_phases_v386.py` *(mới)* | 0 | **~185** | **ĐẠT** | `Y3-C04`, `Y3-C08`, `Y3-C12` |
| `gpu/runtime_v67.py` | 434 | ~438 | **ĐẠT** | `Y3-C13` |
| `kernels/event_queue_v383.py` | 418 | ~424 | **ĐẠT** | `Y3-C05`, `Y3-C09`, `Y3-C19` |
| `gpu/mission_v80.py` | 409 | ~416 | **ĐẠT** | `Y3-C07`, `Y3-C10`, `Y3-C15` |
| `gpu/layout_v67.py` | 330 | ~332 | **ĐẠT** (0 field ABI mới; mở rộng shape `rx_sig_energy`) | `Y3-C19` |
| `kernels/routing_v312.py` | 323 | ~328 | **ĐẠT** | `Y3-C14`, `Y3-C17` |
| `kernels/mac_v67.py` | 315 | ~322 | **ĐẠT** | `Y3-C01`, `Y3-C16`, `Y3-C19` |
| `kernels/event_finish_v383.py` | 300 | ~308 | **ĐẠT** | `Y3-C09`, `Y3-C12`, `Y3-C16` |
| `kernels/reset_v67.py` | 291 | ~296 | **ĐẠT** | `Y3-C02`, `Y3-C08`, `Y3-C18` |
| `kernels/phy_v67.py` | 290 | ~296 | **ĐẠT** | `Y3-C21` |
| `kernels/mac_delivery_v383.py` | 261 | ~268 | **ĐẠT** | `Y3-C11` |
| `scripts/gpu/one_hop_world_v365.py` | 250 | ~252 | **ĐẠT** | `Y3-C14`, `Y3-C15` |
| `kernels/mac_storage_v383.py` | 232 | ~265 | **ĐẠT** | `Y3-C01`, `Y3-C18` |
| `kernels/source_overlap_v383.py` | 154 | ~200 | **ĐẠT** | `Y3-C02`, `Y3-C06`, `Y3-C19`, `Y3-C20` |
| `scripts/gpu/one_hop_energy_ledger_v386.py` | 87 | ~92 | **ĐẠT** | `Y3-C02`, `Y3-C15` |
| `kernels/radio_energy_v383.py` | 61 | ~70 | **ĐẠT** | `Y3-C02`, `Y3-C06` |

---

## 5. Thứ Tự Triển Khai Không Xung Đột (Wave 0 → Wave 1 → Wave 2)

1. **Wave 0 — `HIGH` Active Neighbor82 Blockers (`Y3-C01`, `Y3-C02`, `Y3-C04`, `Y3-C05`, `Y3-C19`):**
   - **Bước 0.1 (`layout_v67.py`, `reset_v67.py`):** Mở rộng shape `rx_sig_energy` (`Y3-C19`) và reset `rx_lock_dur_us = 0` trong `route_mode == 2` (`Y3-C02`).
   - **Bước 0.2 (`source_overlap_v383.py`, `radio_energy_v383.py`, `mac_v67.py`):** Tích lũy `rx_sig_energy` (`Y3-C19`) + `tx_union_us` vào `rx_lock_dur_us` (`Y3-C02`) và trừ `tx_union_us` trong `debit_actual_radio_v383` (`Y3-C02`).
   - **Bước 0.3 (`mac_storage_v383.py`):** Hoàn thiện bảo vệ `protected_pos` khi `ST_IDLE + frozen == 1` và `p >= 1` (`Y3-C01`).
   - **Bước 0.4 (`event_phases_v386.py` + `events_v67.py`, `event_queue_v383.py`):** Tách 4 phase barrier đồng bộ cho `t_min` (`Y3-C04`) và giữ `source_listen_poll_due` khi phát direct PHY ACK (`Y3-C05`).
2. **Wave 1 — `HIGH` Shared Core & Metrics (`Y3-C06`, `Y3-C07`, `Y3-C11`, `Y3-C12`):**
   - **Bước 1.1 (`source_overlap_v383.py`, `radio_energy_v383.py`):** Thêm guard `radio_alive == 0` và dọn trạng thái radio chết (`Y3-C06`).
   - **Bước 1.2 (`mission_v80.py`):** Bỏ ghi đè cứng `ack_tx_power_w = 0.1` (`Y3-C07`).
   - **Bước 1.3 (`mac_delivery_v383.py`):** Chuẩn hóa Q8 `>> 8` cho `novel_evidence` và `max_gain_v364` (`Y3-C11`).
   - **Bước 1.4 (`event_phases_v386.py` / `event_finish_v383.py`):** Chỉ cộng `stats_retry` khi `ret < max_retx` (`Y3-C12`).
3. **Wave 2 — `MEDIUM`/`LOW` Code Bugs & 4 Cờ `RESEARCH_DESIGN` (`Y3-C03`, `Y3-C08`, `Y3-C14`, `Y3-C15`, `Y3-C16`, `Y3-C18`, `Y3-C20`, `Y3-C21`, + `Y3-C09/C10/C13/C17`):**
   - **Bước 2.1 (`inject_mule_v387.py` + `inject_v67.py`):** Tách 4 `@wp.func`, thay tie-break `now // 1_000_000` bằng `next_seq` (`Y3-C03`).
   - **Bước 2.2 (`mac_storage_v383.py`, `reset_v67.py`):** GCS `PKT_E2E_ACK` coalescing fallback + đặt `pdr_expiry_v308 = now` khi evict cục bộ (`Y3-C18`).
   - **Bước 2.3 (`routing_v312.py`, `one_hop_world_v365.py`, `one_hop_energy_ledger_v386.py`, `source_overlap_v383.py`, `phy_v67.py`, `event_finish_v383.py`):** Vá `Y3-C08`, `Y3-C14`, `Y3-C15`, `Y3-C16`, `Y3-C20`, `Y3-C21`.
   - **Bước 2.4 (`SimDimsV67` / `mission_v80.py` / `runtime_v67.py`):** Gắn 4 cờ opt-in `Y3-C09`, `Y3-C10`, `Y3-C13`, `Y3-C17` với giá trị mặc định giữ nguyên parity hiện hành.

---

## 6. Ma Trận Non-Mocked Regression Tests

| Nhóm Wave | Bộ Test Pytest (Warp CPU/GPU thực tế, không mock) | Điều kiện Pass |
|---|---|---|
| **Wave 0** | `test_y3_c01_frozen_idle_and_unroutable_head_ack_eviction`<br>`test_y3_c02_tx_union_listen_energy_and_ledger`<br>`test_y3_c04_equal_tmin_radio_id_permutation_symmetry`<br>`test_y3_c05_direct_ack_preserves_listen_poll`<br>`test_y3_c19_sinr_integrates_blackout_duration` | 0 ACK drop khi còn `DATA` evict được; `rx_lock_dur_us == 800` khi 2 ACK chồng lấn main TX; hoán vị ID `(0<->5)` đối xứng 100%; `source_listen_poll_due` không bị `NEVER_US`; SINR `790 µs` blackout khớp giải tích `< 1e-3`. |
| **Wave 1** | `test_y3_c06_dead_radio_zero_rf_exposure`<br>`test_y3_c07_ack_power_inherits_tx_power`<br>`test_y3_c11_q8_ewma_gain_not_256x`<br>`test_y3_c12_stats_retry_excludes_terminal_drop` | Radio hết pin góp `0.0` nhiễu; `ack_tx_w_v383 == tx_power_current`; `gcs_max_gain_v364 == 1` với `pos=1 (Q8=256)`; `stats_retry == max_retx - 1` khi drop. |
| **Wave 2** | `test_y3_c03_inject_split_loc_and_stable_tiebreak`<br>`test_y3_c08_neighbor82_no_dsdv_waiting_poll`<br>`test_y3_c14_hello_rx_expiry_zero_skew`<br>`test_y3_c15_ledger_dynamic_n_uav_4_and_8`<br>`test_y3_c16_legacy_rx_lock_ack_channel_interf`<br>`test_y3_c18_gcs_ack_coalesce_and_zero_censored_evict`<br>`test_y3_c20_multichannel_listen_isolates_ch1_ch6`<br>`test_y3_c21_numpy_warp_gain_permutation_parity`<br>`test_y3_research_design_ablation_flags` (`C09/C10/C13/C17`) | Mọi file trong repo `<= 500 LOC`; `v313_censored_unreceived_at_reset == 0` sau evict cục bộ; `n_uav = 4, 8` chạy sạch ledger; `compute_channel_gain_numpy_v67` khớp Warp `rtol=1e-6`; 4 cờ `RESEARCH_DESIGN` giữ mặc định chuẩn và đổi hành vi đúng khi bật opt-in. |
