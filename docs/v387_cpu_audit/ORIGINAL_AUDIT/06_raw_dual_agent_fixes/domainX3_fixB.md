# Báo Cáo Kiến Trúc Sửa Lỗi Tận Gốc — V386 Domain X3 (Fix Architect B — Độc Lập)

- **Vai trò:** Independent Fix Architect B (Phase 3 — V386 Domain X3: Networking, IEEE 802.11 CSMA/CA, PHY/SINR, Radio Energy, Priority Queue & `UavNetSim` Parity).
- **Nguồn sự thật duy nhất:** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v386_arbiter_reports/domainX3_arbiter.md` (**21 mục xác nhận**: `X3-C01`..`X3-C18` `CONSENSUS_ACCEPTED` và `X3-C19`..`X3-C21` `ARBITER_CONFIRMED`; bỏ qua hoàn toàn `X3-R01` `ARBITER_REJECTED`).
- **Mã nguồn đối chiếu (READ-ONLY):** `.../src_v386/V386_FULL_SOURCE_99_ISSUE_CPU_EVIDENCE_20261210/SOURCE` và `SOURCE/third_party/UavNetSim/` (commit `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`).
- **Phân tách bắt buộc:**
  - **17 `CODE_BUG`:** Vá tận gốc (Root-Cause Fix), không band-aid, không fallback im lặng, tuân thủ nghiêm ngặt **`<= 500 LOC/file`** và an toàn luồng Warp GPU (CPU/CUDA).
  - **4 `RESEARCH_DESIGN` (`X3-C10`, `X3-C11`, `X3-C14`, `X3-C18`):** Không phá vỡ baseline `UavNetSim-v1` parity; chuẩn hóa bằng **config switch / ablation flag tường minh có kiểm soát** hoặc khóa bất biến hợp đồng mô hình.

---

## Bảng Tổng Hợp Phân Loại 21 Mục (`17 CODE_BUG` / `4 RESEARCH_DESIGN`)

| ID | Mức độ | `Bug_Class` | Reachability | File chính & Module tách mới (`<= 500 LOC`) | Hướng xử lý cốt lõi |
|---|---|---|---|---|---|
| `X3-C01` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `mac_storage_v383.py` | Bỏ guard toàn cục `ST_DIFS/ST_BACKOFF/ST_SIFS`; chỉ bảo vệ slot đang tranh chấp (`_protected_contending_slot_v386`) + hỗ trợ evict trên GCS |
| `X3-C02` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `phy_v67.py` | Chuẩn hóa đầu mút `(ax,ay,az), (bx1,by1,bz1)` theo `i > j` cho **mọi** `obstacle_model_id` (0, 1, 2, 3, 4) |
| `X3-C03` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `radio_energy_v383.py`, `source_overlap_v383.py`, `rotary_energy.py` | Dùng `tx_union_airtime_us` cho `listen_s`; cộng thêm dự trữ `listen` + ACK vào `steady_full_step_reserve_j` |
| `X3-C04` | CRITICAL | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `inject_v67.py` + `inject_pack_v386.py` (mới) | Thêm lại lọc `ack_origin_gen` & `_inflight_covers_v305` trong vòng `pass_id`; reclaim slot `own` dư cho `peer`; xoay tie-break theo `next_seq` |
| `X3-C05` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `events_v67.py` + `event_phases_v386.py` (mới) | Tách vòng lặp đơn theo 4 pha hàng rào (Finish -> Timers/Polls -> Start -> Arm Idle) để loại bỏ thiên lệch ID |
| `X3-C06` | HIGH | `CODE_BUG` | `SHARED_CORE` | `mission_v80.py` | Chỉ gán `dims.ack_tx_power_w` khi `ack_power_w_v373 != tx_power_w`, giữ `0.0` để `ack_tx_w_v383` kế thừa `tx_p` |
| `X3-C07` | HIGH | `CODE_BUG` | `SHARED_CORE` | `source_overlap_v383.py`, `events_v67.py` | Bổ sung `if s.radio_alive[e, other] == 0: continue` và dọn trạng thái TX/ACK của radio chết ở đầu tick |
| `X3-C08` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `event_queue_v383.py` | Đưa `_v316_start_source_direct_ack` về lưới `source_listen_poll_due` (1 µs / 20 µs) khi `route_mode == 2` |
| `X3-C09` | MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `reset_v67.py`, `events_v67.py` | Bổ sung `and dims.neighbor82_v377 == 0` cho `dsdv_purge_due[e, r + n_radio]` (`DSDV_WAITING_POLL_US`) |
| `X3-C10` | MEDIUM | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | `event_finish_v383.py`, `runtime_v67.py` | Giữ mặc định `UavNetSim-v1` cho DSDV; thêm công tắc ablation tường minh `neighbor82_half_duplex_ack` |
| `X3-C11` | MEDIUM | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | `mission_v80.py` | Thêm công tắc opt-in có kiểm soát (ví dụ `allow_unverified_cuda_v386` / mở khóa có kiểm định parity) thay vì cấm cứng mù |
| `X3-C12` | HIGH | `CODE_BUG` | `SHARED_CORE` | `mac_delivery_v383.py` | Với `aoi_ewma != 0`: nhận mọi `new_info != 0` và quy đổi hiệu Q8 về số đếm `(raw + 128) // 256` |
| `X3-C13` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `event_phases_v386.py` (tách từ `events_v67.py`) | Chỉ tăng `stats_retry` trong nhánh `else:` (`ret < dims.max_retx`) |
| `X3-C14` | MEDIUM | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | `runtime_v67.py` | Giữ mặc định `1` ở `WarpCompressedRadioNetworkV67` cho backward-compat; đặt `0` qua `uavnetsim_a2a` / `cw_inclusive_upper=0` |
| `X3-C15` | MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `routing_v312.py` | Neo `route_expiry = tx_stamp + ROUTE_TTL_US` đồng nhất với `hello_rx_at_us` |
| `X3-C16` | MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `one_hop_energy_ledger_v386.py`, `one_hop_world_v365.py`, `dest_v341.py`, `mission_v80.py`, `ack_power_v373.py` | Tham số hóa toàn bộ theo `n_uav`, `n_radio`, `gcs_id` và `net.tx_power_current[e]` |
| `X3-C17` | MEDIUM | `CODE_BUG` | `LEGACY` | `event_finish_v383.py`, `mac_v67.py` | Dùng `finished_us` thay `_frame_airtime_v67`; xóa dòng lặp `q_expiry` & `next_pid += 1` thừa; sửa kênh `excl` trong `_sum_interf_v67` |
| `X3-C18` | LOW | `RESEARCH_DESIGN` | `LEGACY` | `routing_v312.py`, `state_v67.py` | Giữ quirk `UavNetSim-v1` mặc định; thêm cờ `dsdv_no_infinite_repoison` nếu cần ablation DSDV sạch |
| `X3-C19` | MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `pdr_v251.py`, `mac_storage_v383.py` | Gọi `pdr_cancel_admitted_v386` khi evict DATA nguồn để xóa mục `pdr_seq_v308` mồ côi |
| `X3-C20` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `source_overlap_v383.py` | Với `neighbor82_v377 != 0`, tích phân trực tiếp `desired_power * dt` theo `s.gain` tức thời từng tick |
| `X3-C21` | MEDIUM | `CODE_BUG` | `SHARED_CORE` | `source_overlap_v383.py` | Lọc `busy_rf_w` đúng trên kênh `rx` đang lắng nghe khi `source_multichannel != 0` |

---

## Phần I — Các Lỗi `CODE_BUG` & Thiết Kế `RESEARCH_DESIGN` (`X3-C01` .. `X3-C11`)

### `[X3-C01]` Guard toàn cục `ST_DIFS/ST_BACKOFF/ST_SIFS` trong `_qpush_v67` chặn oan eviction, lọt `frozen == 1` và vô hiệu trên GCS
- **Phân loại:** `CODE_BUG` | **Mức độ:** `HIGH` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `PARTIAL_FIX_V386`
- **Nguyên nhân gốc rễ:**
  - Khi hàng đợi đầy, radio hầu như luôn ở `ST_DIFS`/`ST_BACKOFF`/`ST_SIFS` để truyền gói vị trí `0`; guard toàn cục ở `mac_storage_v383.py:80-82` cấm luôn việc đuổi gói DATA mới nhất chưa đụng tới ở cuối hàng đợi (`victim_pos > 0`).
  - Ngược lại, khi radio đang đóng băng backoff (`state == ST_IDLE`, `frozen == 1`, `backoff_rem > 0`, `active_slot == -1`), guard lại mở cửa cho phép đuổi chính gói đầu hàng mà không xóa trạng thái CSMA, khiến `PKT_E2E_ACK` kế thừa trái phép `backoff_rem` cũ.
  - Vòng tìm nạn nhân (dòng 93) chỉ khớp `PKT_DATA`, nên trên GCS (`r == dims.gcs_id`, chỉ chứa `PKT_E2E_ACK`) luôn trả `victim_pos = -1`.
- **File & hàm cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py` (thêm `_protected_contending_slot_v386`, sửa `_qpush_v67` dòng 78–120; kết hợp với `X3-C19`).
- **Bản vá cụ thể:**
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py ---
    @wp.func
    def _protected_contending_slot_v386(s: NetworkBuffersV67, dims: SimDimsV67, e: int, r: int) -> int:
        """Bảo vệ đúng slot đang in-flight (active_slot >= 0) HOẶC gói đầu đang tranh chấp/đóng băng."""
        if int(s.active_slot[e, r]) >= 0:
            return int(s.active_slot[e, r])
        st = int(s.state[e, r])
        contending = (st == ST_DIFS or st == ST_BACKOFF or (s.frozen[e, r] != wp.uint8(0) and s.backoff_rem[e, r] > 0))
        if not contending:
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
Trong `_qpush_v67` (thay dòng 78–120):
```python
        if cnt >= dims.q_cap and ptype == PKT_E2E_ACK and dims.neighbor82_v377 != 0:
            protected_phys = _protected_contending_slot_v386(s, dims, e, r)
            victim_pos = int(-1)
            victim_phys = int(-1)
            # 1) Trên UAV: đuổi PKT_DATA mới nhất không active và không đang tranh chấp/đóng băng
            for p in range(cnt - 1, -1, -1):
                ph = int(s.q_order[e, r, p])
                if (s.q_used[e, r, ph] != wp.uint8(0)
                        and int(s.q_type[e, r, ph]) == PKT_DATA
                        and ph != protected_phys):
                    victim_pos = p
                    victim_phys = ph
                    break
            # 2) Trên GCS (r == dims.gcs_id): đuổi PKT_E2E_ACK cũ nhất không active/tranh chấp
            if victim_pos < 0 and r == dims.gcs_id:
                for p in range(cnt):
                    ph = int(s.q_order[e, r, p])
                    if (s.q_used[e, r, ph] != wp.uint8(0)
                            and int(s.q_type[e, r, ph]) == PKT_E2E_ACK
                            and ph != protected_phys):
                        victim_pos = p
                        victim_phys = ph
                        break
            if victim_pos >= 0:
                if int(s.q_src[e, r, victim_phys]) == r:
                    evicted_seq = int(s.q_seq[e, r, victim_phys])
                    evicted_dst = int(s.q_dst[e, r, victim_phys])
                    evicted_exp = int(s.q_expiry[e, r, victim_phys])
                    for pend in range(dims.p_cap):
                        if (s.pending_valid[e, r, pend] != wp.uint8(0)
                                and int(s.pending_seq[e, r, pend]) == evicted_seq
                                and int(s.pending_dst[e, r, pend]) == evicted_dst):
                            s.pending_valid[e, r, pend] = wp.uint8(0)
                            s.pending_seq[e, r, pend] = 0
                            s.pending_expiry[e, r, pend] = 0
                            s.pending_entries[e, r, pend] = wp.uint8(0)
                            s.pending_dst[e, r, pend] = wp.int8(-1)
                    if dims.enable_pdr_audit != 0 and evicted_dst == dims.gcs_id:
                        pdr_cancel_admitted_v386(s, e, r, evicted_seq, evicted_exp)
                s.q_used[e, r, victim_phys] = wp.uint8(0)
                for p in range(victim_pos, cnt - 1):
                    s.q_order[e, r, p] = s.q_order[e, r, p + 1]
                cnt -= 1
                s.q_count[e, r] = wp.uint8(cnt)
                wp.atomic_add(s.stats_drop, e, 1)
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** `mac_storage_v383.py` 228 -> ~265 LOC (`<= 500 LOC`). Không ảnh hưởng chế độ `neighbor82_v377 == 0`.
- **Non-Mocked Regression Test:**
  1. `q_cap = 2`, UAV 0 đang `ST_BACKOFF` với slot 0 (`active_slot == -1`), slot 1 là `PKT_DATA` mới hơn; đẩy 1 `PKT_E2E_ACK` vào UAV 0 -> xác nhận slot 1 bị đuổi, slot 0 vẫn nguyên vẹn, `PKT_E2E_ACK` vào hàng đợi thành công (fail trên V386 vì `state == ST_BACKOFF` chặn luôn eviction).
  2. `q_cap = 1`, UAV 0 ở `ST_IDLE, frozen = 1, backoff_rem = 40, active_slot = -1` -> đẩy `PKT_E2E_ACK` -> slot 0 được bảo vệ, không bị đuổi (fail trên V386).
  3. Lấp đầy hàng đợi GCS (`r == gcs_id`) bằng `q_cap` `PKT_E2E_ACK`, đặt `state == ST_IDLE`, đẩy thêm 1 `PKT_E2E_ACK` mới -> xác nhận `PKT_E2E_ACK` mới vào được hàng đợi và `PKT_E2E_ACK` cũ nhất bị đuổi (fail trên V386).

---

### `[X3-C02]` Vá đối xứng kênh `phy_v67.py` chỉ sửa `obstacle_model_id == 3`, bỏ sót `uavnetsim_a2a` (`id=4`) & `0/1/2`
- **Phân loại:** `CODE_BUG` | **Mức độ:** `HIGH` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `PARTIAL_FIX_V386`
- **Nguyên nhân gốc rễ:** `phy_v67.py:198` chỉ hoán đổi `(ax,ay,az), (bx1,by1,bz1)` khi `obstacle_model_id == 3 and i > j`, trong khi dòng `214, 219, 235` vẫn truyền thẳng `(xi,yi,zi), (xj,yj,zj)` cho `_segment_hits_rect3d_height_v251` và phép giao trụ ở các mode `0, 1, 2, 4`.
- **File & hàm cần sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py` (`_compute_channel_gain_v67_lane`, dòng 192–239).
- **Bản vá cụ thể:**
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py (dòng 196-239) ---
            # Chuẩn hóa đầu mút theo thứ tự chỉ số (min(i,j), max(i,j)) cho MỌI mô hình vật cản
            # để bảo đảm bit-exact reciprocity G(i,j) == G(j,i) mà không gây write-race.
            ax, ay, az = float(xi), float(yi), float(zi)
            bx1, by1, bz1 = float(xj), float(yj), float(zj)
            if i > j:
                ax, ay, az = float(xj), float(yj), float(zj)
                bx1, by1, bz1 = float(xi), float(yi), float(zi)
            dx, dy, dz = bx1 - ax, by1 - ay, bz1 - az
            dist = wp.max(1.0, wp.sqrt(dx * dx + dy * dy + dz * dz))
            n_blocks = int(0)
            a = dx * dx + dy * dy
            roof_db = float(0.0)
            horizontal = wp.sqrt(a)
            for b in range(n_bld):
                bx, by, br, bh = buildings[e * b_stride + b, 0], buildings[e * b_stride + b, 1], buildings[e * b_stride + b, 2], buildings[e * b_stride + b, 3]
                if obstacle_model_id == 3:
                    if bh < 0.0:
                        roof_db = wp.max(roof_db, _roof_loss_rect_v250(ax, ay, az, dx, dy, dz, horizontal, bx, by, br, -bh, _rectangle_height_v251(buildings, e * b_stride + b)))
                    continue
                if bh < 0.0:
                    if _segment_hits_rect3d_height_v251(ax, ay, az, bx1, by1, bz1, bx, by, br, -bh, _rectangle_height_v251(buildings, e * b_stride + b)) != 0:
                        n_blocks += 1
                        if obstacle_model_id != 1:
                            break
                    continue
                fx, fy = ax - bx, ay - by
                if a < 1.0e-9:
                    if fx * fx + fy * fy <= br * br and wp.min(az, bz1) <= bh and wp.max(az, bz1) >= 0.0:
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
                    z_lo, z_hi = az + t_lo * dz, az + t_hi * dz
                    if wp.min(z_lo, z_hi) <= bh and wp.max(z_lo, z_hi) >= 0.0:
                        n_blocks += 1
                        if obstacle_model_id != 1:
                            break
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** `phy_v67.py` giữ nguyên 291 LOC (`<= 500 LOC`). Không thay đổi sở hữu hàng `gain[e, i, :]` nên zero race condition.
- **Non-Mocked Regression Test:** Dùng đúng cặp phản ví dụ trong `domainX3_arbiter.md`: tòa nhà `(500, 500, 20, -20, 75)`, `p_i=(468.735382, 516.205750, 72.086792)`, `p_j=(491.463837, 479.375305, 77.964729)`, chạy `compute_channel_gain_v67` với `obstacle_model="uavnetsim_a2a"` (và `binary_nlos`, `multi_obstacle`, `rf_opaque`) -> xác nhận `gain[0, i, j] == gain[0, j, i]` bit-for-bit (fail trên V386 với độ lệch ~36.4 dB).

---

### `[X3-C03]` `radio_energy_v383.py:40` trừ `total_us` cộng dồn khỏi `dt_s` và thiếu dự trữ trong `steady_full_step_reserve_j`
- **Phân loại:** `CODE_BUG` (đã bác bỏ phản biện `W4-C01`) | **Mức độ:** `HIGH` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **Nguyên nhân gốc rễ:**
  1. `radio_energy_v383.py:40` dùng `total_us = main_us + ack_us` (cộng dồn, có thể `> dt_s` khi direct ACK sidecar chồng lấn `ST_TX`) để trừ khỏi `dt_s`, trong khi `rx_decoded_airtime_us` (`source_overlap_v383.py:67, 86-102`) đã union (`not rx_txing`).
  2. `steady_full_step_reserve_j` (`rotary_energy.py:45-53`) chưa cộng `radio_listen_energy` tối đa (`dt_s * max(idle_w, rx_w)`) và phần PA của các sidecar ACK chồng lấn, khiến preflight có thể để sót năng lượng khi radio sắp cạn pin.
- **File & hàm cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/state_v67.py` & `layout_v67.py` (thêm `tx_union_airtime_us`: `(n_radio,)`, `int32`; zero trong `reset_v67.py`, `runtime_v67.py`, `events_v67.py`).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py` (dòng 96: cộng `dt` vào `s.tx_union_airtime_us[e, rx]` khi `rx_txing` là `True`).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py` (dòng 40: dùng `tx_union_airtime_us` khi `route_mode == 2`).
  - `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py` (`steady_full_step_reserve_j`, dòng 45–53) & `mission_v80.py:157-160`.
- **Bản vá cụ thể:**
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py (dòng 96) ---
            if rx_txing:
                s.tx_union_airtime_us[e, rx] += dt
            elif dims.radio_listen_energy != 0:
                ...
```
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py (dòng 39-45) ---
    if dims.radio_listen_energy!=0:
        tx_wall_us=net.tx_union_airtime_us[e,u] if dims.route_mode==2 else total_us
        listen_s=wp.max(0.0,dt_s-float(tx_wall_us)*1.e-6)
        decoded_s=wp.min(listen_s,wp.max(0.0,float(net.rx_decoded_airtime_us[e,u])*1.e-6))
        listen_j=idle_w*listen_s+(rx_w-idle_w)*decoded_s
        joules+=listen_j
```
```python
# --- research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py (dòng 45-53) ---
def steady_full_step_reserve_j(
    v_max_mps: float, dt_s: float, tx_power_w: float,
    cfg: ZengBatteryConfig = ZengBatteryConfig(),
    listen_power_max_w: float = 0.0,
    ack_sidecar_extra_j: float = 0.0,
) -> float:
    """Upper bound for steady level flight + radio TX/sidecar + RX/idle listen."""
    v = float(v_max_mps)
    p_blade_max = cfg.p0_w * (1.0 + 3.0 * (v / cfg.u_tip_mps) ** 2)
    p_parasite_max = 0.5 * cfg.d0 * cfg.rho * cfg.s * cfg.area_m2 * v ** 3
    return (
        dt_s * (p_blade_max + cfg.pi_w + p_parasite_max + cfg.avionics_w
                + rf_pa_dc_power_w(tx_power_w) + max(0.0, float(listen_power_max_w)))
        + max(0.0, float(ack_sidecar_extra_j))
    )
```
*(Trong `mission_v80.py:157-160`, truyền `listen_power_max_w=(max(params.radio_idle_power_w_v345, params.radio_rx_power_w_v345) if params.radio_listen_energy_v345 else 0.0)` và `ack_sidecar_extra_j=(rf_pa_dc_power_w(params.ack_power_w_v373) * params.dt_s if params.routing_profile in ("dsdv", "neighbor82") else 0.0)`.)*
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** `radio_energy_v383.py` 61 -> ~62 LOC; `source_overlap_v383.py` +2 LOC; `rotary_energy.py` 106 -> ~113 LOC. Đồng thời bảo đảm `funded_idle_baseline_v386` trong `one_hop_energy_ledger_v386.py:64` dùng `tx_union_airtime_us` (nếu có) thay vì `tx_airtime` cộng dồn.
- **Non-Mocked Regression Test:**
  - Kịch bản mode-2 có `ST_TX` `600_000 µs` trùng hoàn toàn với direct ACK `500_000 µs` (`total_us = 1_100_000 µs`, `tx_union_us = 600_000 µs`), `idle_w = 0.2 W`, `rx_w = 0.25 W`, `dt_s = 1.0`.
  - Xác nhận `radio_listen_energy_j == 0.2 * 0.4 = 0.08 J` (sai số `< 1e-6`). Trên V386 hiện tại, `listen_s == 0.0` nên `radio_listen_energy_j == 0.0` (fail).

---

### `[X3-C04]` `_pack_mule_tier_topk_v384` bỏ lọc `ack_origin_gen` & `_inflight_covers_v305` trong `pass_id`, lãng phí 75.8% payload khi `own == 0`, xoay theo giây
- **Phân loại:** `CODE_BUG` | **Mức độ:** `CRITICAL` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **Nguyên nhân gốc rễ:**
  1. `inject_v67.py:344-349` không kiểm tra `g > int(s.ack_origin_gen[e, u, dst, org * dims.num_cells + cid])` và `_inflight_covers_v305(...) == 0` trước khi gọi `_pack_pending_entry_v276`, khiến mọi mục đã ACK hoặc đang in-flight có `g >= lo` làm đầy sai vòng `pass_id`.
  2. `inject_v67.py:487-489` khóa cứng `peer_quota = max(1, dims.k_entries // 4) = 15` mà không hoàn lại slot `own` chưa dùng cho `peer` (`own=0, peer=63` -> chỉ đóng 15/62 mục).
  3. `inject_v67.py:294, 337, 343` xoay tie-break bằng `int(s.now[e]) // 1000000` (cùng 1s mọi gói đều trùng thứ tự) thay vì `s.next_seq[e]`.
  4. Hiện tại `inject_v67.py` đang **536 LOC** (vượt 500 LOC).
- **File & hàm cần sửa:**
  - **Tạo module mới** `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_pack_v386.py` (~120 LOC): tách `_pack_pending_entry_v276`, `_count_mule_tier_v386`, và `_pack_mule_tier_topk_v386`.
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py`: import từ `inject_pack_v386.py`, cập nhật nhánh `too_many != 0` (dòng 482–490).
- **Bản vá cụ thể:**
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
    ...
    # Trong vòng lặp pass_id (sửa lỗi bỏ quên bộ lọc V386):
        for pass_id in range(2):
            for kk in range(dims.n_uav):
                org = (kk + u + rot) % dims.n_uav if tier == 1 else kk
                if tier == 0 and org != u:
                    continue
                if tier == 1 and (org == u or org == dst):
                    continue
                for jj in range(dims.num_cells):
                    cid = (jj + rot) % dims.num_cells
                    g = int(s.ledger_gen[e, u, org, cid])
                    if g < 0 or g <= int(s.ack_origin_gen[e, u, dst, org * dims.num_cells + cid]):
                        continue
                    if _inflight_covers_v305(s, dims, e, u, dst, org, cid, g) != 0:
                        continue
                    if pass_id == 0 and g <= lo:
                        continue
                    if pass_id == 1 and g != lo:
                        continue
                    cnt = _pack_pending_entry_v276(s, dims, e, u, dst, p_idx, org, cid, cnt)
                    if cnt >= cap:
                        break
                if cnt >= cap:
                    break
            if cnt >= cap:
                break
        return cnt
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
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** `inject_v67.py` giảm từ **536 -> ~440 LOC (`<= 500 LOC`)**; `inject_pack_v386.py` ~120 LOC (`<= 500 LOC`).
- **Non-Mocked Regression Test:**
  1. Đặt 63 mục peer đã được ACK (`ack_origin_gen = 50, ledger_gen = 50`) và 63 mục peer mới (`ack_origin_gen = -1, ledger_gen = 10`, `own = 0`), gọi `inject_v67`: xác nhận `q_entries == 62` và mọi mục đều là mục chưa ACK có `gen == 10` (fail trên V386 vì chỉ đóng 15 mục và `pass_id` chạm trần sớm).
  2. `own = 60, peer = 30`: xác nhận đóng đúng `15` peer + `47` own (`62/62`).
  3. Gửi 2 gói liên tiếp ở cùng `now = 1_000_000 µs` (`window_per_destination = 2`): xác nhận tie-break `org` xoay theo `next_seq` thay vì cố định.

---

### `[X3-C05]` Thiên lệch thứ tự chỉ số radio tại cùng mốc `t_min` trong `_step_v67_lane`
- **Phân loại:** `CODE_BUG` | **Mức độ:** `HIGH` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **Nguyên nhân gốc rễ:** `events_v67.py:231-413` thực hiện xen kẽ Finish, Poll, Timer, Start và `_arm_idle_v67` trong 2 vòng `for r in range(dims.n_radio):` thay vì tách các pha đồng bộ theo barrier tại cùng `t_min`. Hiện tại `events_v67.py` đã đạt **483 LOC** (sát ngưỡng 500 LOC).
- **File & hàm cần sửa:**
  - **Tạo module mới** `research/zhang_xue/src/zhang_xue/gpu/kernels/event_phases_v386.py` (~185 LOC): chứa 4 `@wp.func`:
    1. `_phase1_finishes_v386`: `_finish_tx_v67` + `_v316_finish_source_direct_ack` cho mọi `r`.
    2. `_phase2_timers_and_polls_v386`: `source_listen_poll_due`, `dsdv_purge_due`, `waiting_poll`, `hello_due`, và `ST_WAIT_ACK` / `wait_ack_deadline` timeouts (bao gồm bản vá `X3-C13`).
    3. `_phase3_starts_v386`: `ST_BACKOFF`/`ST_SIFS` (dùng `ready_mask`) và `direct_ack_due` (`_v316_start_source_direct_ack`).
    4. `_phase4_arm_idle_v386`: `_arm_idle_v67` cho mọi `r`.
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py` (dòng 231–413): gọi 4 pha tuần tự qua `ready_mask = _prepare_starts_v93(...)` ở giữa Phase 2 và Phase 3.
- **Bản vá cụ thể:**
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py (thay dòng 231-413) ---
            _phase1_finishes_v386(s, dims, e, t_min, noise_w, snr_th)
            _phase2_timers_and_polls_v386(s, dims, e, t_min, tx_p, cca_th)
            ready_mask = _prepare_starts_v93(s, dims, e, t_min, tx_p, cca_th)
            _phase3_starts_v386(s, dims, e, t_min, tx_p, cca_th, noise_w, snr_th, ready_mask)
            _phase4_arm_idle_v386(s, dims, e, t_min, tx_p, cca_th)
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** `events_v67.py` giảm từ **483 -> ~320 LOC (`<= 500 LOC`)**; `event_phases_v386.py` ~185 LOC (`<= 500 LOC`). An toàn tuyệt đối trong 1 thread Warp `e`.
- **Non-Mocked Regression Test:** Tạo 2 môi trường đối xứng hoàn toàn về hình học/kênh nhưng hoán vị chỉ số radio `0 <-> 2` tại cùng `t_min` (1 radio `ST_TX` kết thúc, 1 radio `direct_ack_due`, 1 radio `source_listen_poll_due`): xác nhận trạng thái sau bước MAC bất biến hoàn toàn dưới phép hoán vị chỉ số radio (fail trên V386).

---

### `[X3-C06]` `WarpParallelMissionV80.__init__` ghi đè vô điều kiện `dims.ack_tx_power_w = 0.1`
- **Phân loại:** `CODE_BUG` | **Mức độ:** `HIGH` | **Reachability:** `SHARED_CORE` | **Trạng thái V386:** `PARTIAL_FIX_V386`
- **Nguyên nhân gốc rễ:** `mission_v80.py:133` luôn gán `self.network.dims.ack_tx_power_w = float(params.ack_power_w_v373)` (`0.1` mặc định), vô hiệu hóa nhánh `else base_w` trong `ack_rf_v383.py:6` khi `params.tx_power_w != 0.1`.
- **File & hàm cần sửa:** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py` (dòng 133).
- **Bản vá cụ thể:**
```python
# --- research/zhang_xue/src/zhang_xue/gpu/mission_v80.py (dòng 133) ---
        if params.ack_power_w_v373 != params.tx_power_w:
            self.network.dims.ack_tx_power_w = float(params.ack_power_w_v373)
        else:
            self.network.dims.ack_tx_power_w = 0.0
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** `mission_v80.py` 403 -> ~405 LOC (`<= 500 LOC`). Lưu ý trong `one_hop_energy_ledger_v386.py:26` giữ nguyên `ack_power_w = float(world.params.ack_power_w_v373)` hoặc mặc định `base_rf` khi không override để ledger khớp 100%.
- **Non-Mocked Regression Test:** Khởi tạo `WarpParallelMissionV80` với `tx_power_w=0.25` (giữ `ack_power_w_v373=0.25` hoặc chưa override) -> kiểm tra `ack_tx_w_v383(world.network.dims, 0.25) == 0.25` và khi `step(tx_power_w=0.4)` vẫn kế thừa `0.4` (fail trên V386 khi `ack_power_w_v373` mặc định ép `0.1`).

---

### `[X3-C07]` `_accumulate_rf_v383` và `_source_overlap_energy_v384` thiếu kiểm tra `s.radio_alive[e, other]`
- **Phân loại:** `CODE_BUG` | **Mức độ:** `HIGH` | **Reachability:** `SHARED_CORE` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **Nguyên nhân gốc rễ:** `source_overlap_v383.py:26-38, 71-95` không kiểm tra `s.radio_alive[e, other] == wp.uint8(0)` và `events_v67.py:197, 232` bỏ qua không đóng trạng thái TX/ACK của radio chết.
- **File & hàm cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py` (dòng 15, 26, 71, 103).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py` (đầu vòng lặp khởi tạo `r`, trước dòng 165).
- **Bản vá cụ thể:**
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py ---
# Trong _accumulate_rf_v383 (dòng 15, 26):
        for target in range(n):
            if s.radio_alive[e, target] == wp.uint8(0):
                continue
            ...
                for other in range(n):
                    if s.radio_alive[e, other] == wp.uint8(0):
                        continue
# Trong _source_overlap_energy_v384 (dòng 71, 103):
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
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** `source_overlap_v383.py` +8 LOC; `events_v67.py` +7 LOC (vẫn `~327 LOC <= 500 LOC` sau khi tách `event_phases_v386.py`).
- **Non-Mocked Regression Test:** Đặt radio 0 ở `ST_TX` với `deadline = now + 500`, sau đó gán `radio_alive[0, 0] = 0` (giữ nguyên `gain > 0`), cho radio 1 gửi DATA sang radio 2 trong `100_000 µs` -> xác nhận gói 1->2 giải mã thành công và `rx_decoded_airtime_us` không bị nhiễu ma `100_000 µs` (fail trên V386).

---

### `[X3-C08]` `_v316_start_source_direct_ack` cắt ngay `ST_DIFS`/`ST_BACKOFF`, bỏ qua `source_listen_poll_due`
- **Phân loại:** `CODE_BUG` | **Mức độ:** `HIGH` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **Nguyên nhân gốc rễ:** `event_queue_v383.py:305-317` ép thẳng `ST_IDLE` + `frozen = 1` tại `s.now[e]` thay vì hẹn lưới poll `1 µs` (`source_listen_poll_due[e, listener]`) và `20 µs` (`wait_idle_channel`) như `_start_v67` (`mac_v67.py:251-258`).
- **File & hàm cần sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py` (dòng 305–317).
- **Bản vá cụ thể:**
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
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** `event_queue_v383.py` 418 -> ~425 LOC (`<= 500 LOC`). Đồng bộ 100% với `UavNetSim/mac/csma_ca.py:188-209`.
- **Non-Mocked Regression Test:** Radio 1 phát direct ACK tại `t_ack_start` trong khi radio 2 đang `ST_BACKOFF` (`deadline = t_ack_start + 5`): xác nhận tại `t_ack_start` `source_listen_poll_due[0, 2] == t_ack_start + 1`, rồi tại `t_ack_start + 1` mới chuyển `ST_IDLE` và đặt `source_listen_poll_due[0, 2 + n_radio] == t_ack_start + 1 + slot_us` (fail trên V386).

---

### `[X3-C09]` Bộ định thời `DSDV_WAITING_POLL_US = 600_000` vẫn chạy no-op trong Neighbor82
- **Phân loại:** `CODE_BUG` | **Mức độ:** `MEDIUM` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **Nguyên nhân gốc rễ:** `reset_v67.py:139` thiếu điều kiện `and dims.neighbor82_v377 == 0` cho `s.dsdv_purge_due[e, r + dims.n_radio]`.
- **File & hàm cần sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py` (dòng 139) và `events_v67.py` (dòng 212–215).
- **Bản vá cụ thể:**
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py (dòng 139) ---
            s.dsdv_purge_due[e, r + dims.n_radio] = (
                DSDV_WAITING_POLL_US if (dims.route_mode == 2 and dims.neighbor82_v377 == 0)
                else NEVER_US
            )
```
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py (dòng 212-215) ---
                if dims.route_mode == 2 and dims.neighbor82_v377 == 0:
                    if s.dsdv_purge_due[e, r] < t_min:
                        t_min = s.dsdv_purge_due[e, r]
                    if s.dsdv_purge_due[e, r + dims.n_radio] < t_min:
                        t_min = s.dsdv_purge_due[e, r + dims.n_radio]
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** 0 LOC tăng thêm. Chế độ DSDV thuần không đổi.
- **Non-Mocked Regression Test:** Khởi tạo mạng Neighbor82, tắt `hello_due = NEVER_US`, chạy 1.0 s không có DATA -> xác nhận `event_count == 0` và `dsdv_purge_due[:, n_radio:2*n_radio] == NEVER_US` (fail trên V386 vì `event_count >= 7`).

---

### `[X3-C10]` Direct PHY ACK sidecar chạy song song với `ST_TX` (giả định phi half-duplex kế thừa từ `UavNetSim-v1`)
- **Phân loại:** **`RESEARCH_DESIGN`** | **Mức độ:** `MEDIUM` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **Phân tích đối chiếu `UavNetSim-v1`:** Trong `third_party/UavNetSim/entities/drone.py:432-458` và `routing/dsdv/dsdv.py:201-207`, `packet_reception()` gọi `phy.unicast(ack)` không khóa `channel_states[tx]`, và `channel.py:164-166` giữ `gain = 1.0` cho tự nhiễu. Do đó, giữ hành vi sidecar ACK mặc định trên nhánh DSDV là **bắt buộc** để bảo toàn parity 1-1 với `UavNetSim-v1`.
- **Thiết kế Ablation/Config Switch có kiểm soát:**
  - Thêm cờ opt-in tường minh `neighbor82_half_duplex_ack: bool = False` trong `WarpCompressedRadioNetworkV67` (`runtime_v67.py`) và `SimDimsV67` (`state_v67.py`):
    - **Mặc định (`False`):** Giữ nguyên hành vi `UavNetSim-v1` parity cho cả DSDV và baseline Neighbor82 hiện hữu (đồng thời ghi rõ giả định full-duplex sidecar trong mục Limitations của bài báo).
    - **Khi bật `neighbor82_half_duplex_ack=True` (chỉ hợp lệ khi `neighbor82_v377=True`):** Trong `event_finish_v383.py:152, 257`, chặn nhận khi `state[e, rx] in (ST_TX, ST_TX_ACK)` và đẩy hop ACK qua `ST_SIFS -> ST_TX_ACK` thay vì `_v324_enqueue_source_phy_ack`.
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** Chỉ thêm ~8 LOC ở `event_finish_v383.py` và 4 LOC validate ở `runtime_v67.py`. Không làm sai lệch bất kỳ baseline `UavNetSim-v1` nào khi cờ là `False`.
- **Non-Mocked Regression Test:**
  1. Với mặc định `neighbor82_half_duplex_ack=False`, xác nhận sidecar ACK khớp 1-1 với `UavNetSim`.
  2. Với `neighbor82_half_duplex_ack=True`, xác nhận `direct_ack_end == NEVER_US`, `tx_airtime <= duration_us`, và radio đang `ST_TX` không giải mã khung đến.

---

### `[X3-C11]` `GPUWorldV80Params.validate()` khóa cứng Neighbor82, Power Control và Radio Listen Energy ở CPU-only và cấm `source_dynamic_phy_v330`
- **Phân loại:** **`RESEARCH_DESIGN`** | **Mức độ:** `MEDIUM` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **Phân tích:** Rào chắn `self.device != 'cpu'` tại `mission_v80.py:48-102` là quyết định kiểm soát phạm vi kiểm định CPU parity của tác giả V386 trước khi mở khóa huấn luyện CUDA quy mô lớn.
- **Thiết kế Ablation/Config Switch có kiểm soát:**
  - Không xóa bừa bãi kiểm tra an toàn mà đưa vào cờ tường minh `allow_cuda_experimental_v386: bool = False` (hoặc `allow_dynamic_phy_neighbor82_v386: bool = False`) trong `GPUWorldV80Params`:
    - **Mặc định (`False`):** Giữ nguyên hành vi khóa CPU-only hiện hành cho các script kiểm định parity chính thức.
    - **Khi bật `True`:** Cho phép `device='cuda:...'` cho `neighbor82_v377`, `hello_power_control_v337`, `data_power_control_v343`, `ack_power_w_v373`, `radio_listen_energy_v345`, và cho phép kết hợp `neighbor82_v377` với `source_dynamic_phy_v330` để chạy các thí nghiệm GPU/ablation có kiểm soát.
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** `mission_v80.py` +4 LOC (~407 LOC `<= 500 LOC`). Vẫn fail-closed nếu CUDA không khả dụng khi `device='cuda:0'`.
- **Non-Mocked Regression Test:** Kiểm tra `GPUWorldV80Params(device='cuda:0', neighbor82_v377=True, ...)` với `allow_cuda_experimental_v386=False` vẫn raise `ValueError`, còn với `allow_cuda_experimental_v386=True` thì `validate()` pass; chạy thực nghiệm 3 bước CPU với `neighbor82_v377=True, source_dynamic_phy_v330=True` (khi `allow_dynamic_phy_neighbor82_v386=True`) không overflow.

---

## Phần II — Các Lỗi `CODE_BUG` & Thiết Kế `RESEARCH_DESIGN` (`X3-C12` .. `X3-C21`)

### `[X3-C12]` `_deliver_data_v67` so sánh đơn điệu `int(np_v) > old_pos` trên Q8 EWMA và phóng đại 256× `max_gain`
- **Phân loại:** `CODE_BUG` | **Mức độ:** `HIGH` | **Reachability:** `SHARED_CORE` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **Nguyên nhân gốc rễ:** Khi `dims.aoi_ewma != 0`, `sense_batch_v67` lưu `ledger_pos`/`ledger_neg` dạng fixed-point UQ8.8 (`256×`) suy giảm theo `exp(-aoi_eta * dt)`. `mac_delivery_v383.py:181` vẫn kiểm tra `int(np_v) > old_pos or int(nn_v) > old_neg` (bỏ rơi bằng chứng mới bị suy giảm) và dòng `196-203` cộng thẳng hiệu Q8 thô vào `gcs_max_gain_v364`/`peer_max_gain_v364` (phóng đại 256×).
- **File & hàm cần sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py` (`_deliver_data_v67`, dòng 181–203).
- **Bản vá cụ thể:**
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py (dòng 181-203) ---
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
                    raw_pos = wp.max(0, int(np_v) - prev_pmax)
                    raw_neg = wp.max(0, int(nn_v) - prev_nmax)
                    if dims.aoi_ewma != 0:
                        gain_counts = (raw_pos + raw_neg + 128) // 256
                    else:
                        gain_counts = raw_pos + raw_neg
                    if gain_counts > 0:
                        if rx == dims.gcs_id:
                            wp.atomic_add(s.gcs_max_gain_v364, e, gain_counts)
                        else:
                            wp.atomic_add(s.peer_max_gain_v364, e, gain_counts)
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** `mac_delivery_v383.py` 261 -> ~271 LOC (`<= 500 LOC`).
- **Non-Mocked Regression Test:**
  1. `sense_batch` tại `t=1` (1 hit -> `pos=256`) gửi tới GCS: xác nhận `gcs_novel_evidence_v362 == 1` và `gcs_max_gain_v364 == 1` (fail trên V386 vì bằng `256`).
  2. `sense_batch` tại `t=1` (2 hits -> `pos=512`), sau đó `t=200` (1 hit sau suy giảm -> `pos < 512`) gửi tới GCS: xác nhận `gcs_novel_evidence_v362` tăng thêm `+1` (fail trên V386).

---

### `[X3-C13]` `stats_retry` đếm thừa lần hết hạn retry cuối cùng khi gói bị drop
- **Phân loại:** `CODE_BUG` | **Mức độ:** `HIGH` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **Nguyên nhân gốc rễ:** Trong `events_v67.py:352-356, 383-387`, `wp.atomic_add(s.stats_retry, e, 1)` chạy trước `if ret >= dims.max_retx:`, đếm luôn lần drop cuối vào `stats_retry`.
- **File & hàm cần sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/event_phases_v386.py` (tách từ `events_v67.py:352-412` ở `X3-C05`).
- **Bản vá cụ thể:**
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/event_phases_v386.py ---
                ret = int(s.retries[e, r]) + 1
                s.retries[e, r] = wp.uint8(ret)
                if ret >= dims.max_retx:
                    wp.atomic_add(s.stats_drop, e, 1)
                    # ... xử lý route penalty (legacy) và _qpop_pos_v67 ...
                else:
                    wp.atomic_add(s.stats_retry, e, 1)
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** 0 LOC tăng thêm. Khớp `UavNetSim/mac/csma_ca.py:171-181`.
- **Non-Mocked Regression Test:** Gửi 1 DATA với `gain[0, 1, 0] == 0.0` (mất ACK) và `max_retx = 4` cho tới khi drop: xác nhận `stats_drop == 1` và `stats_retry == 3` (`max_retx - 1`, fail trên V386 vì bằng `4`).

---

### `[X3-C14]` Mặc định `cw_inclusive_upper = 1` trong `runtime_v67.py:77` vs `[0, CW - 1]` của `UavNetSim`
- **Phân loại:** **`RESEARCH_DESIGN`** | **Mức độ:** `MEDIUM` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **Phân tích:** `runtime_v67.py:77` giữ mặc định IEEE 802.11 `[0, CW]` (`cw_inclusive_upper=1`) cho các bài test lõi/legacy, trong khi cấu hình `uavnetsim_a2a` ở `mission_v79_parameters.py` chủ động truyền `cw_inclusive_upper=0` để khớp `UavNetSim` `randint(0, cw - 1)` (`third_party/UavNetSim/mac/csma_ca.py:68-70`).
- **Thiết kế Config Switch có kiểm soát:**
  - Giữ mặc định `cw_inclusive_upper: int = 1` ở lớp thấp `WarpCompressedRadioNetworkV67` để không làm gãy các bài test IEEE 802.11 legacy hiện hữu.
  - Bổ sung kiểm tra nhất quán ở cấp `make_world_params` / `OneHopWorldV365` (và `GPUWorldV80Params.validate()`): khi `routing_profile in ("dsdv", "neighbor82")` với profile chuẩn `UavNetSim`, ghi nhận rõ giá trị `cw_inclusive_upper` đang dùng trong metadata/metrics và cho phép chuyển đổi tường minh `cw_inclusive_upper in (0, 1)` (không ép ngầm).
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** `runtime_v67.py` giữ nguyên 434 LOC (`<= 500 LOC`).
- **Non-Mocked Regression Test:** Kiểm tra rút 10.000 mẫu `_rand_slot_v67` với `cw_inclusive_upper=0, retries=0, cw_min=15` cho `max == 14`, mean `~7.0`; và với `cw_inclusive_upper=1` cho `max == 15`, mean `~7.5`.

---

### `[X3-C15]` Lệch pha `328 µs` giữa `hello_rx_at_us` (`t_start`) và `route_expiry` (`t_end + ROUTE_TTL_US`)
- **Phân loại:** `CODE_BUG` | **Mức độ:** `MEDIUM` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **Nguyên nhân gốc rễ:** `mac_v67.py:179` chụp `hello_active_at_us = t_start`, còn `routing_v312.py:288` đặt `route_expiry = t_end + ROUTE_TTL_US` (`t_end = t_start + 328 µs`). `_one_hop_allowed_v365` (`one_hop_world_v365.py:50-59`) kiểm tra đồng thời `now - hello_rx_at_us >= ROUTE_TTL_US` và `route_expiry <= now`, khiến mặt nạ hết hạn sớm hơn bảng định tuyến MAC đúng `328 µs`.
- **File & hàm cần sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py` (`_v377_receive_neighbor_only`, dòng 288–295).
- **Bản vá cụ thể:**
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py (dòng 288-295) ---
        tx_stamp = (
            s.hello_active_at_us[e, tx]
            if (dims.enable_peer_telemetry != 0 and s.hello_active_at_us[e, tx] >= 0)
            else s.now[e]
        )
        s.route_expiry[e, rx, tx] = tx_stamp + ROUTE_TTL_US
        s.route_seq[e, rx, tx] = wp.int32(fresh_seq)
        if dims.enable_peer_telemetry != 0 and s.hello_active_at_us[e, tx] >= 0:
            s.hello_rx_at_us[e, rx, tx] = tx_stamp
            for k in range(4):
                s.hello_rx_pose[e, rx, tx, k] = s.hello_active_pose[e, tx, k]
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** `routing_v312.py` 323 -> ~328 LOC (`<= 500 LOC`). Bảo toàn bất biến `route_expiry == hello_rx_at_us + ROUTE_TTL_US`.
- **Non-Mocked Regression Test:** Phát 1 HELLO82 tại `t_start = 1000`, giải mã xong tại `t_end = 1328`; đặt `now = 1000 + ROUTE_TTL_US` và kiểm tra `route_expiry[0, rx, tx] <= now` khớp 100% với `_one_hop_allowed_v365 == False` (fail trên V386 vì `route_expiry == 1328 + ROUTE_TTL_US > now`).

---

### `[X3-C16]` Hardcode `6` UAV / `7` radio / `0.1 W` ở các module cũ và file mới `one_hop_energy_ledger_v386.py`
- **Phân loại:** `CODE_BUG` | **Mức độ:** `MEDIUM` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `NEW_IN_V386`
- **Nguyên nhân gốc rễ:**
  - File mới `scripts/gpu/one_hop_energy_ledger_v386.py:15-27, 62-63` cắt cứng `[:, :6]`.
  - `one_hop_world_v365.py:71, 73, 145, 162, 169, 178`, `dest_v341.py:36, 43, 57, 60, 78`, `mission_v80.py:140-359`, `gcs_rf_v323.py:18` hardcode `6`/`7`/`r==6`.
  - `ack_power_v373.py:34` hardcode nền `0.1 W` thay vì `net.tx_power_current[e]`.
- **File & hàm cần sửa:**
  - `scripts/gpu/one_hop_energy_ledger_v386.py` (dòng 15–27, 62–63): dùng `n_uav = int(world.num_uavs)` và cắt `[:, :n_uav]`.
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/ack_power_v373.py` (dòng 34): thay `0.1` bằng `net.tx_power_current[e]`.
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/gcs_rf_v323.py` (dòng 18): `if r == logical_positions.shape[1] - 1:`.
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/dest_v341.py` (dòng 36, 43, 57, 60, 78): dùng `d.n_uav`, `d.gcs_id`, `discrete.shape[1]`.
  - `scripts/gpu/one_hop_world_v365.py` (dòng 71–73, 145–178) & `mission_v80.py` (dòng 140–359): dùng `d.n_uav`, `d.gcs_id`, `self.num_uavs`, `self.radio_n`.
- **Bản vá cụ thể:**
```python
# --- scripts/gpu/one_hop_energy_ledger_v386.py (dòng 14-27, 62-63) ---
    n, w = world.network.data, world.buffers
    n_uav = int(world.num_uavs)
    radio = w['step_radio_energy_j'].numpy()[:, :n_uav].astype(np.float64)
    us = n['tx_airtime'].numpy()[:, :n_uav].astype(np.float64)
    hu = n['hello_tx_airtime_us'].numpy()[:, :n_uav].astype(np.float64)
    du = n['data_tx_airtime_us'].numpy()[:, :n_uav].astype(np.float64)
    ...
    h = np.maximum(0., hu * 1e-6 * base_pa + n['hello_extra_energy_j'].numpy()[:, :n_uav])
    d = np.maximum(0., du * 1e-6 * base_pa + n['data_extra_energy_j'].numpy()[:, :n_uav])
    ...
    l = np.maximum(0., n['radio_listen_energy_j'].numpy()[:, :n_uav].astype(np.float64))
# Và trong funded_idle_baseline_v386 (dòng 62-64):
    n_uav = int(world.num_uavs)
    listen = wp.to_torch(n['radio_listen_energy_j']).detach().cpu()[:, :n_uav].float()
    tx_key = 'tx_union_airtime_us' if 'tx_union_airtime_us' in n else 'tx_airtime'
    tx_us = wp.to_torch(n[tx_key]).detach().cpu()[:, :n_uav].float()
```
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/ack_power_v373.py (dòng 34) ---
        delta = (ack_rf_w - net.tx_power_current[e]) * 5.0e-6 * float(ack_us)
```
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/gcs_rf_v323.py (dòng 18) ---
        if r == logical_positions.shape[1] - 1:
            rf_positions[e, r, 2] = logical_positions[e, r, 2] + gcs_antenna_offset_m
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** Mọi file thay đổi chỉ thêm/bớt 1–3 LOC, giữ vững `<= 500 LOC`.
- **Non-Mocked Regression Test:**
  1. Chạy `build_rf_positions_v323`, `mask_one_hop_v365`, `mask_recipient8_v341`, và `decompose_step_energy_v386` với cấu hình `num_uavs = 4` (và `8`): xác nhận không lệch shape, GCS khớp index `n_uav` / `n_uav + 1` (fail trên V386 vì cắt cứng `:6` và `r == 6`).
  2. Chạy `apply_ack_extra_energy_v373` với `tx_power_current = 0.25 W`, `ack_rf_w = 0.25 W`: xác nhận `delta == 0.0` (fail trên V386).

---

### `[X3-C17]` Lỗi nhánh Legacy: `ST_TX_ACK` gọi lại `_frame_airtime_v67`, gán lặp `q_expiry`/`next_pid` và `_sum_interf_v67` sai kênh
- **Phân loại:** `CODE_BUG` | **Mức độ:** `MEDIUM` | **Reachability:** `LEGACY` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **Nguyên nhân gốc rễ:**
  1. `event_finish_v383.py:108` (sau khi dòng `94` đã gán `s.state[e, tx] = ST_IDLE`) gọi lại `_frame_airtime_v67(s, dims, e, tx)` thay vì truyền `finished_us` đã lưu ở dòng `77` (trả sai thời lượng thay vì `TX_MAC_ACK_US = 120`).
  2. `event_finish_v383.py:237, 240` lặp trùng phép gán `s.q_expiry[e, rx, ns + 2*dims.q_cap]`, và dòng `241` tăng `s.next_pid[e]` dù dòng `230` đã tái sử dụng `s.q_pid[e, tx, slot]`.
  3. `mac_v67.py:57, 64`: `_sum_interf_v67` đọc kênh của `excl` ở `excl + 2*n_radio` ngay cả khi `s.rx_lock_direct_ack[e, rx] == 1` (vốn dùng kênh `excl + 3*n_radio`).
- **File & hàm cần sửa:** `event_finish_v383.py` (dòng 108, 237–241) và `mac_v67.py` (dòng 46–66).
- **Bản vá cụ thể:**
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py ---
# Dòng 108 (và tương tự dòng 164 cho nhánh ST_TX):
                if dims.route_mode == 2:
                    sinr = _source_frame_sinr_v319(s, dims, e, tx, rx, 0, finished_us, noise_w)
# Dòng 236-242:
                        if ns >= 0:
                            s.q_expiry[e, rx, ns + 2 * dims.q_cap] = s.q_expiry[e, tx, slot + 2 * dims.q_cap]
                            if dims.route_mode != 0 and ptype == PKT_DATA:
                                s.q_upstream_ttl[e, rx, ns] = s.q_upstream_ttl[e, tx, slot]
                            if not (dims.route_mode == 2 and ptype == PKT_DATA):
                                s.next_pid[e] = s.next_pid[e] + 1
```
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py (dòng 46-66) ---
        excl_ch_idx = excl + (3 if s.rx_lock_direct_ack[e, rx] != wp.uint8(0) else 2) * dims.n_radio
        excl_ch = int(s.dsdv_purge_due[e, excl_ch_idx])
        # Dùng excl_ch thay cho s.dsdv_purge_due[e, excl + 2*dims.n_radio] ở cả dòng 57 và 64
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** `event_finish_v383.py` giảm 1 LOC (~300 LOC); `mac_v67.py` +2 LOC (~317 LOC).
- **Non-Mocked Regression Test:**
  1. Tạo `ST_TX_ACK` (`120 µs`) trong `route_mode == 2` với nhiễu vừa đủ làm SINR `< snr_th` ở mẫu số `120 µs` nhưng `>= snr_th` ở `328 µs`: xác nhận ACK thất bại (`stats_mac_ack == 0`, fail trên V386).
  2. Gọi `_sum_interf_v67` với `source_multichannel=1`, `rx_lock_direct_ack=1`, kênh main của `excl` = 1, kênh direct ACK = 11, interferer đang `ST_TX` trên kênh 11: xác nhận trả về `> 0` (fail trên V386 vì trả `0.0`).

---

### `[X3-C18]` Vòng lặp purge DSDV vô hạn mỗi 2 giây (`routing_v312.py:120-149`) — Kế thừa quirk `UavNetSim-v1`
- **Phân loại:** **`RESEARCH_DESIGN`** | **Mức độ:** `LOW` | **Reachability:** `LEGACY` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **Phân tích đối chiếu `UavNetSim-v1`:** `routing_v312.py:120-149` tái hiện chính xác `self.table[key2][3] = self.env.now` trong `third_party/UavNetSim/routing/dsdv/dsdv_routing_table.py:62-75`. Do đó mặc định phải giữ nguyên để không làm lệch benchmark DSDV parity.
- **Thiết kế Ablation/Config Switch có kiểm soát:**
  - Thêm cờ opt-in `dsdv_no_infinite_repoison: bool = False` trong `SimDimsV67` (`state_v67.py`) / `WarpCompressedRadioNetworkV67` (`runtime_v67.py`):
    - **Mặc định (`False`):** Bảo toàn quirk `UavNetSim-v1` 1-1 trên nhánh DSDV legacy.
    - **Khi bật `True`:** Bỏ qua các mục `int(s.route_dist[e, r, dst]) >= 127` và đặt `route_expiry = NEVER_US`, `dsdv_last_nh = -1` sau khi poison một lần, loại bỏ bão triggered HELLO khi nghiên cứu mạng chia cắt dài hạn.
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** `routing_v312.py` +4 LOC (~327 LOC `<= 500 LOC`). Không ảnh hưởng Neighbor82.
- **Non-Mocked Regression Test:** Trong DSDV chia cắt 30 giây: với `dsdv_no_infinite_repoison=False` giữ nguyên khớp `UavNetSim`; với `True`, `dsdv_trigger_generated == 1`.

---

### `[X3-C19]` Bản vá `V3-C18` V386 giữ nguyên `pdr_seq_v308 > 0` cho gói DATA bị evict, thổi phồng `v313_censored_unreceived_at_reset`
- **Phân loại:** `CODE_BUG` | **Mức độ:** `MEDIUM` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `PARTIAL_FIX_V386`
- **Nguyên nhân gốc rễ:** `mac_storage_v383.py:98-120` xóa `pending_*` khi evict `PKT_DATA` nguồn nhưng không hủy mục `pdr_seq_v308[e, r, slot] > 0` mà `pdr_register_admitted_v384` đã ghi lúc `inject_v67`. Khi `reset_world_v67` (`reset_v67.py:54-59`) chạy trong vòng 10 giây, gói đã bị xóa cục bộ vẫn bị tính oan vào `v313_censored_unreceived_at_reset`.
- **File & hàm cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/pdr_v251.py` (thêm `@wp.func pdr_cancel_admitted_v386`, sau dòng 37).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py` (gọi `pdr_cancel_admitted_v386` trong khối eviction của `_qpush_v67`, đã tích hợp trong patch `X3-C01`).
- **Bản vá cụ thể:**
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/pdr_v251.py (sau dòng 37) ---
    @wp.func
    def pdr_cancel_admitted_v386(s: NetworkBuffersV67, e: int, src: int, seq: int, expiry: int):
        """Xóa mục cohort khi DATA bị đuổi cục bộ khỏi hàng đợi trước khi truyền."""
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
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** `pdr_v251.py` 79 -> ~98 LOC (`<= 500 LOC`). `pdr_gcs_offered` vẫn giữ nguyên nên PDR đầu-cuối vẫn đo đúng phần mất mát.
- **Non-Mocked Regression Test:** Với `pdr_cohort_v308_optin=True`, bơm 1 DATA từ UAV 0 -> GCS qua `inject_compact3`, ép evict gói này bằng `PKT_E2E_ACK` khi hàng đợi đầy, rồi gọi `reset()` ngay ở `t = 1s`: xác nhận `v313_censored_unreceived_at_reset == 0` (fail trên V386 vì bằng `1`).

---

### `[X3-C20]` Đánh giá SINR theo `decode-time gain` kết hợp bước nhảy 1 s cho phép giải mã xuyên Blackout/NLoS
- **Phân loại:** `CODE_BUG` | **Mức độ:** `HIGH` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **Nguyên nhân gốc rễ:** `_accumulate_rf_v383` (`source_overlap_v383.py:9-39`) tích phân `power * dt` phía phát rồi `_source_frame_sinr_v319` (`139-154`) nhân toàn bộ với `s.gain` tại thời điểm decode. Khi `neighbor82_v377 != 0`, một khung dài `800 µs` nằm `790 µs` trong blackout (`gain == 0`) nhưng `10 µs` cuối bước sang tick mới vừa thoát blackout (`gain > 0`) sẽ giải mã thành công phi vật lý.
- **File & hàm cần sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py` (`_source_overlap_energy_v384`, `_source_frame_sinr_v319`, dòng 61, 113–115, 139–154).
- **Bản vá cụ thể:**
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py ---
# Trong _source_overlap_energy_v384:
        if dims.neighbor82_v377 == 0:
            _accumulate_rf_v383(s, dims, e, frame_dt, tx_p)
        # ... trong vòng for target in range(n) (dòng 113-114):
                        idx = n + 2 * target * n + rx
                        s.rx_interf_energy[e, idx] += interference * frame_dt
                        if dims.neighbor82_v377 != 0:
                            # Tích phân công suất tín hiệu thu thực theo s.gain tức thời của từng tick
                            s.rx_rf_exposure_v383[e, idx] += desired_power * frame_dt
# Và trong _source_frame_sinr_v319 (dòng 139-154):
        dur_f = float(wp.max(1, duration))
        if dims.neighbor82_v377 != 0:
            idx = n + frame * n + rx
            sig_avg = s.rx_rf_exposure_v383[e, idx] / dur_f
            interf_avg = s.rx_interf_energy[e, idx] / dur_f
            return sig_avg / (noise_w + interf_avg)
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** `source_overlap_v383.py` 154 -> ~168 LOC (`<= 500 LOC`). Không cấp phát thêm mảng; giữ nguyên 100% hành vi `UavNetSim` khi `neighbor82_v377 == 0`.
- **Non-Mocked Regression Test:** Phát khung `800 µs` bắt đầu ở `999_210 µs` trong tick 1 với `gain == 0.0` (`790 µs` blackout), rồi sang tick 2 (`1_000_000 µs`) đổi `gain` đủ `1.5 * snr_th` cho `10 µs` cuối -> xác nhận khung **không** giải mã được (`sig_avg` chỉ đạt `1.25%`, fail trên V386).

---

### `[X3-C21]` `busy_rf_w = max(p_ch1, p_ch6, p_ch11)` tính năng lượng thu/CCA xuyên kênh trực giao khi bật `source_multichannel`
- **Phân loại:** `CODE_BUG` | **Mức độ:** `MEDIUM` | **Reachability:** `SHARED_CORE` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **Nguyên nhân gốc rễ:** `source_overlap_v383.py:99-100` lấy `wp.max(p_ch1, wp.max(p_ch6, p_ch11))` thay vì công suất trên kênh mà `rx` đang lắng nghe.
- **File & hàm cần sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py` (dòng 96–102).
- **Bản vá cụ thể:**
```python
# --- research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py (dòng 96-102) ---
            if rx_txing:
                s.tx_union_airtime_us[e, rx] += dt
            elif dims.radio_listen_energy != 0:
                if dims.source_multichannel == 0:
                    busy_rf_w = p_ch1 + p_ch6 + p_ch11
                else:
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
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** `source_overlap_v383.py` tổng ~180 LOC (`<= 500 LOC`).
- **Non-Mocked Regression Test:** Bật `source_multichannel=True, radio_listen_energy=1`, UAV 0 nghe kênh 1, UAV 1 phát `500 µs` trên kênh 11 với công suất thu `> cca_th`: xác nhận `rx_decoded_airtime_us[0, 0] == 0` (fail trên V386 vì bằng `500`).

---

## Kiểm Toán Tuân Thủ `<= 500 LOC/file` & Thứ Tự Triển Khai

| Module V386 | LOC hiện tại | LOC sau vá (ước tính) | Trạng thái `<= 500 LOC` |
|---|---:|---:|---|
| `inject_v67.py` | **536** (vượt) | ~440 | **ĐẠT** (tách `inject_pack_v386.py` ~120 LOC) |
| `events_v67.py` | 483 | ~327 | **ĐẠT** (tách `event_phases_v386.py` ~185 LOC) |
| `runtime_v67.py` | 434 | ~438 | **ĐẠT** |
| `event_queue_v383.py` | 418 | ~425 | **ĐẠT** |
| `mission_v80.py` | 403 | ~407 | **ĐẠT** |
| `routing_v312.py` | 323 | ~332 | **ĐẠT** |
| `mac_v67.py` | 315 | ~317 | **ĐẠT** |
| `event_finish_v383.py` | 300 | ~305 | **ĐẠT** |
| `phy_v67.py` | 291 | ~291 | **ĐẠT** |
| `reset_v67.py` | 291 | ~293 | **ĐẠT** |
| `mac_delivery_v383.py` | 261 | ~271 | **ĐẠT** |
| `mac_storage_v383.py` | 228 | ~265 | **ĐẠT** |
| `one_hop_world_v365.py` | 227 | ~230 | **ĐẠT** |
| `source_overlap_v383.py` | 154 | ~180 | **ĐẠT** |
| `rotary_energy.py` | 106 | ~113 | **ĐẠT** |
| `dest_v341.py` | 91 | ~96 | **ĐẠT** |
| `pdr_v251.py` | 79 | ~98 | **ĐẠT** |
| `one_hop_energy_ledger_v386.py` | 68 | ~70 | **ĐẠT** |
| `radio_energy_v383.py` | 61 | ~62 | **ĐẠT** |
| `ack_power_v373.py` | 41 | ~41 | **ĐẠT** |
| `gcs_rf_v323.py` | 19 | ~19 | **ĐẠT** |

**Thứ tự tích hợp đề xuất:** (1) `X3-C04` + `X3-C01` + `X3-C19` (Packet Packing, Priority Eviction & PDR) -> (2) `X3-C05` + `X3-C13` + `X3-C08` + `X3-C07` + `X3-C20` + `X3-C21` + `X3-C03` + `X3-C06` (Event Barrier, Overlap RF & Radio Energy) -> (3) `X3-C02` + `X3-C12` + `X3-C15` + `X3-C16` + `X3-C09` + `X3-C17` (PHY, EWMA, Tham số hóa & Legacy) -> (4) `X3-C10`, `X3-C11`, `X3-C14`, `X3-C18` (4 `RESEARCH_DESIGN` config switches).
