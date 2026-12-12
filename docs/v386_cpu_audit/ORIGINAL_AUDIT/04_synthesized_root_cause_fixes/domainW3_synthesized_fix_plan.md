# Kế Hoạch Sửa Lỗi Hợp Nhất (Dual-Fix Synthesized Remediation Plan) — V385 Domain W3 (Networking, IEEE 802.11 CSMA/CA, PHY, DSDV & UavNetSim Parity)

- **Phạm vi:** 23/23 lỗi đã xác nhận từ `domainW3_arbiter.md` (`V385-W3-C01` .. `V385-W3-C23`; loại bỏ `V385-W3-R01` `ARBITER_REJECTED`).
- **Nguồn đối chiếu:** `domainW3_arbiter.md`, `domainW3_fixA.md`, `domainW3_fixB.md`, mã nguồn V385 (`SOURCE/` — chỉ đọc) và `SOURCE/third_party/UavNetSim/` (commit `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`).
- **Nguyên tắc hợp nhất:**
  1. **Không xung đột chéo** trên các file/kernel Warp dùng chung (`mac_storage_v383.py`, `events_v67.py`, `event_finish_v383.py`, `source_overlap_v383.py`, `phy_v67.py`, `mission_v80.py`, `inject_v67.py`).
  2. **Zero-ABI-bloat:** **0 trường `wp.array` mới** thêm vào `NetworkBuffersV67` (`state_v67.py` / `layout_v67.py`), bảo toàn 100% checkpoint ABI và register budget trên CUDA Warp.
  3. **Tuân thủ tuyệt đối `<= 500 LOC/module`:** Tách `events_v67.py` (479 LOC) → `events_v67.py` (~325 LOC) + `event_phases_v386.py` (~185 LOC), và tách `inject_v67.py` (**536 LOC**, đang vượt ngưỡng) → `inject_v67.py` (~445 LOC) + `inject_pack_v386.py` (~115 LOC).
  4. **Bảo toàn song song 2 hợp đồng:** Vật lý IEEE 802.11 chuẩn xác cho **Neighbor82 (`neighbor82_v377 != 0`)** và tương đương tuyệt đối **UavNetSim-v1** cho **DSDV thuần (`route_mode == 2, neighbor82_v377 == 0`)**.

---

## 1. Bảng Tổng Hợp Phân Giải Xung Đột Fix A vs. Fix B (23/23 Lỗi)

| Mã lỗi | Mức độ / Wave | Reachability | Đồng thuận / Xung đột giữa A & B | Quyết định kiến trúc hợp nhất |
|---|---|---|---|---|
| `V385-W3-C01` | P0 CRIT / Wave 0 | `ACTIVE_NEIGHBOR82` | B dọn đầy đủ mọi trường `pending_*` & `pdr_seq_v308`; A thêm cơ chế fallback 2 tầng cho GCS (`same_dst` trước) | **Kết hợp A + B**: helper `_release_evicted_data_v386` (B) + `_pdr_remove_evicted_v386` (B) + fallback GCS 2 tầng ưu tiên cùng `dst` (A) |
| `V385-W3-C17` | P1 HIGH / Wave 0* | `ACTIVE_NEIGHBOR82` | Cùng hướng bảo vệ head slot `ST_DIFS`/`ST_BACKOFF` khi `active_slot == -1`; B tách helper sạch hơn và kiểm tra thêm `q_expiry > now` | **Chọn B** (`_protected_contending_slot_v386`) tích hợp ngay cùng `C01` trong `mac_storage_v383.py` |
| `V385-W3-C02` | P0 HIGH / Wave 0 | `ACTIVE_NEIGHBOR82` | Đồng thuận 100%: tách `event_phases_v386.py` với hàng rào 3 pha tuần tự tại `t_min` | **Hợp nhất A + B**: `event_phases_v386.py` (Phase 1 Finish → Phase 2 Timers/Polls → Phase 3 Arm Idle) |
| `V385-W3-C03` | P0 HIGH / Wave 0 | `ACTIVE_NEIGHBOR82` | **Xung đột lớn**: A giữ direct ACK sidecar và hoãn `direct_ack_due`; B định tuyến Neighbor82 hop ACK qua `ST_SIFS -> ST_TX_ACK` | **Chọn B** (đã xác minh `ST_SIFS -> ST_TX_ACK` đã có sẵn đầy đủ cho `route_mode == 2` tại `events_v67.py:348`, `mac_v67.py:237`, `event_finish_v383.py:89-128`, đảm bảo half-duplex tuyệt đối & `tx_airtime <= dt_s`) |
| `V385-W3-C22` | P2 MED / Wave 0* | `LEGACY` → `ACTIVE` | Đồng thuận 100%: truyền `finished_us` thay cho gọi lại `_frame_airtime_v67` | **Áp dụng ngay ở Wave 0** vì trở thành `ACTIVE` khi `C03` chuyển Neighbor82 sang `ST_TX_ACK` |
| `V385-W3-C04` | P1 HIGH / Wave 1 | `ACTIVE_NEIGHBOR82` | Đồng thuận 100%: lên lịch `source_listen_poll_due` thay vì đóng băng ngay lập tức | **Hợp nhất A + B** trong `_v316_start_source_direct_ack` (khớp `UavNetSim/mac/csma_ca.py:188-209`) |
| `V385-W3-C05` | P1 HIGH / Wave 1 | `ACTIVE_NEIGHBOR82` | **Xung đột ABI**: A tái dùng `s.rx_lock_dur_us[e, rx]` (0 mảng mới); B thêm `tx_union_airtime_us` vào `state_v67.py`/`layout_v67.py` | **Chọn A (Zero-ABI)**: đã grep toàn bộ `gpu/` xác nhận `rx_lock_dur_us` 100% không dùng trong `route_mode == 2` |
| `V385-W3-C06` | P1 HIGH / Wave 1 | `SHARED_CORE` | Đồng thuận 100%: kiểm tra `s.radio_alive[e, other] == 0` & dọn trạng thái radio chết ở đầu bước | **Hợp nhất A + B** trong `source_overlap_v383.py` + `events_v67.py` |
| `V385-W3-C07` | P1 HIGH / Wave 1 | `ACTIVE_NEIGHBOR82` | Đồng thuận 100%: chuẩn hóa thứ tự đầu mút `(p0, p1)` theo thứ tự từ điển trước khi ray-box | **Hợp nhất A + B** trong `phy_v67.py` (cả Warp và NumPy oracle) |
| `V385-W3-C08` | P1 HIGH / Wave 1 | `SHARED_CORE` | Đồng thuận 100%: nhận mọi `new_info != 0` khi `aoi_ewma != 0` và giải lượng tử hóa `/256` | **Hợp nhất A + B** trong `mac_delivery_v383.py` |
| `V385-W3-C09` | P1 HIGH / Wave 1 | `ACTIVE_NEIGHBOR82` | Đồng thuận 100%: gỡ khóa `device != 'cpu'` và mở khóa `source_dynamic_phy_v330` cho Neighbor82 | **Hợp nhất A + B** trong `mission_v80.py` |
| `V385-W3-C16` | P1 HIGH / Wave 1 | `ACTIVE_NEIGHBOR82` | Cùng tách module mới & xoay theo `next_seq`; B có công thức `peer_floor`/`own_limit`/`peer_limit` chặt hơn; A thêm guard `g > ack_origin_gen` trong `pass_id` | **Kết hợp A + B**: tách `inject_pack_v386.py`, công thức reclaim đối xứng (B) + guard `pass_id` (A) |
| `V385-W3-C18` | P1 HIGH / Wave 1 | `SHARED_CORE` | Cùng tách gating `*_extra_energy_j` khỏi `*_tx_airtime_us`; A phát hiện thêm `PKT_E2E_ACK` dùng `tx_power_current`; B giữ tương thích ngược `ack_power_w_v373` | **Kết hợp A + B**: `ack_power_w_v373: float \| None = None` kế thừa `tx_power_current` + luôn cộng `data_tx_airtime_us` (gồm cả `PKT_E2E_ACK`) & `hello_tx_airtime_us` |
| `V385-W3-C19` | P1 HIGH / Wave 1 | `ACTIVE_NEIGHBOR82` | **Xung đột bộ nhớ**: A mở rộng `rx_sig_energy` trong `layout_v67.py`; B tái dùng `rx_rf_exposure_v383` có sẵn (0 đổi layout) & bỏ hẳn `_accumulate_rf_v383` trong Neighbor82 | **Chọn B**: 0 đổi `layout_v67.py`, loại bỏ luôn vòng lặp $O(N^3)$ thừa trong Neighbor82, giữ nguyên 100% UavNetSim parity cho DSDV |
| `V385-W3-C10` | P2 MED / Wave 2 | `ACTIVE_NEIGHBOR82` | B thêm guard tại `events_v67.py:210` ngoài `reset_v67.py:139` | **Chọn B** (phòng vệ 2 lớp tại `reset_v67.py` và `events_v67.py`) |
| `V385-W3-C11` | P2 MED / Wave 2 | `ACTIVE_NEIGHBOR82` | **Xung đột ngữ nghĩa**: A gán `hello_rx_at_us = s.now[e]` (`t_end`); B neo `route_expiry = tx_stamp + ROUTE_TTL_US` (giữ `hello_rx_at_us = t_start`) | **Chọn B**: giữ đúng ý nghĩa vật lý của `hello_rx_at_us` (mốc chụp pose tại TX) đồng thời đạt độ lệch 0 µs giữa `route_expiry` và mask hành động |
| `V385-W3-C12` | P2 MED / Wave 2 | `ACTIVE_NEIGHBOR82` | Đồng thuận 100%: `cw_inclusive_upper: int \| None = None` → `0` cho `dsdv`/`neighbor82`, `1` cho legacy; B chặn thêm `bool` | **Chọn B** trong `runtime_v67.py` |
| `V385-W3-C13` | P2 MED / Wave 2* | `ACTIVE_NEIGHBOR82` | Đồng thuận 100%: đưa `stats_retry += 1` vào nhánh `else:` | **Hợp nhất A + B** (áp dụng ngay trong `event_phases_v386.py`) |
| `V385-W3-C14` | P2 MED / Wave 2 | `ACTIVE_NEIGHBOR82` | A thêm tham số `gcs_id` vào `gcs_rf_v323.py`; B dùng `logical_positions.shape[1] - 1` không đổi chữ ký | **Chọn B** cho `gcs_rf_v323.py` (không vỡ caller) + tham số hóa đầy đủ `dest_v341.py`, `one_hop_world_v365.py`, `ack_power_v373.py`, `mission_v80.py` |
| `V385-W3-C15` | P2 MED / Wave 2 | `LEGACY` | B thêm chuẩn số thứ tự lẻ DSDV (`cur_seq + 1 if even`) và xóa `dsdv_last_nh = -1`, `route_expiry = NEVER_US` | **Chọn B** trong `routing_v312.py` + `event_finish_v383.py` |
| `V385-W3-C20` | P2 MED / Wave 2 | `SHARED_CORE` | Đồng thuận 100%: thêm kiểm tra biên Manhattan ngoài lưới vào `_in_bo` | **Hợp nhất A + B** trong `phy_v67.py` |
| `V385-W3-C21` | P2 MED / Wave 2 | `SHARED_CORE` | B xử lý thêm nhánh `hello_pending != 0 and retries == 0` khớp tuyệt đối `_busy_v67` | **Chọn B** trong `source_overlap_v383.py` |
| `V385-W3-C23` | P2 MED / Wave 2 | `LEGACY` | Đồng thuận 100%: chọn kênh `excl + (3 if rx_lock_direct_ack else 2) * n_radio` | **Hợp nhất A + B** trong `mac_v67.py` |

*\*Ghi chú phụ thuộc: `C17` ghép với `C01` (cùng sửa `_qpush_v67`); `C22` ghép với `C03` (cùng nhánh `ST_TX_ACK`); `C13` ghép vào `event_phases_v386.py` khi tách từ `C02`.*

---

## 2. Kiểm Toán Ngân Sách `<= 500 LOC/module` & Zero-ABI

| Module | LOC V385 | LOC sau hợp nhất | Giới hạn `<= 500` | Thay đổi ABI `NetworkBuffersV67` |
|---|---:|---:|:---:|:---:|
| `gpu/kernels/inject_v67.py` | **536** (vượt) | ~445 | **ĐẠT** (tách `inject_pack_v386.py`) | 0 |
| `gpu/kernels/inject_pack_v386.py` *(mới)* | 0 | ~115 | **ĐẠT** | 0 |
| `gpu/kernels/events_v67.py` | 479 | ~325 | **ĐẠT** (tách `event_phases_v386.py`) | 0 |
| `gpu/kernels/event_phases_v386.py` *(mới)* | 0 | ~185 | **ĐẠT** | 0 |
| `gpu/runtime_v67.py` | 434 | ~440 | **ĐẠT** | 0 |
| `gpu/kernels/event_queue_v383.py` | 418 | ~428 | **ĐẠT** | 0 |
| `gpu/mission_v80.py` | 403 | ~406 | **ĐẠT** | 0 |
| `gpu/kernels/routing_v312.py` | 323 | ~328 | **ĐẠT** | 0 |
| `gpu/kernels/mac_v67.py` | 315 | ~318 | **ĐẠT** | 0 |
| `gpu/kernels/event_finish_v383.py` | 293 | ~306 | **ĐẠT** | 0 |
| `gpu/kernels/reset_v67.py` | 291 | ~293 | **ĐẠT** | 0 |
| `gpu/kernels/phy_v67.py` | 278 | ~290 | **ĐẠT** | 0 |
| `gpu/kernels/mac_delivery_v383.py` | 261 | ~274 | **ĐẠT** | 0 |
| `scripts/gpu/one_hop_world_v365.py` | 227 | ~230 | **ĐẠT** | 0 |
| `gpu/kernels/mac_storage_v383.py` | 208 | ~272 | **ĐẠT** | 0 |
| `gpu/kernels/source_overlap_v383.py` | 154 | ~188 | **ĐẠT** | 0 |
| `gpu/kernels/dest_v341.py` | 91 | ~96 | **ĐẠT** | 0 |
| `gpu/kernels/pdr_v251.py` | 79 | ~98 | **ĐẠT** | 0 |
| `gpu/kernels/radio_energy_v383.py` | 56 | ~61 | **ĐẠT** | 0 |
| `gpu/kernels/ack_power_v373.py` | 41 | ~42 | **ĐẠT** | 0 |
| `gpu/kernels/gcs_rf_v323.py` | 19 | ~19 | **ĐẠT** | 0 |

---

## 3. WAVE 0 — P0 Active Neighbor82 Blockers (`C01`, `C17`, `C02`, `C03`, `C22`)

### 3.1. `[V385-W3-C01]` + `[V385-W3-C17]` — Dọn sạch `pending_*` & `pdr_seq_v308` khi eviction `PKT_E2E_ACK`, fallback 2 tầng GCS, và bảo vệ head slot `ST_DIFS`/`ST_BACKOFF`

- **Phân giải A vs. B:**
  - Cả A và B đều phát hiện `mac_storage_v383.py:78-100` đẩy mất `PKT_DATA` mà không giải phóng `pending_valid` (gây đóng băng truyền 10 s), không xóa `pdr_seq_v308` (làm tụt oan PDR), bị rơi gói trên GCS (khi 100% hàng đợi là `PKT_E2E_ACK`), và có thể đẩy nhầm gói đầu đang `ST_DIFS`/`ST_BACKOFF` khi `active_slot == -1` (`C17`).
  - **Hợp nhất tối ưu:** Dùng helper `_protected_contending_slot_v386` (B, kiểm tra thêm `q_expiry > now`) + `_release_evicted_data_v386` (B, dọn sạch toàn bộ `pending_valid/seq/deadline/entries/origin_gen`) + `_pdr_remove_evicted_v386` (B, thu gọn danh sách `pdr_seq_v308`) + **fallback 2 tầng cho GCS của A** (ưu tiên đẩy `PKT_E2E_ACK` cũ nhất có **cùng `dst`** để gộp ACK mới nhất cho UAV đó trước khi chạm tới `dst` khác).

- **File sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/pdr_v251.py`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py`

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/pdr_v251.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/pdr_v251.py
@@ -68,3 +68,21 @@
         s.pdr_gen_count[e] = n + 1
         return 1
+
+    @wp.func
+    def _pdr_remove_evicted_v386(s: NetworkBuffersV67, dims: SimDimsV67, e: int, seq: int) -> int:
+        """Xóa gói DATA bị đẩy khỏi hàng đợi cục bộ trước khi truyền khỏi mẫu số PDR V308."""
+        if dims.enable_pdr_v251 == 0 or seq < 0:
+            return 0
+        n = int(s.pdr_gen_count[e])
+        for i in range(n):
+            if int(s.pdr_seq_v308[e, i]) == seq:
+                if s.pdr_deliv_v308[e, i] != wp.uint8(0):
+                    return 0
+                last = n - 1
+                s.pdr_seq_v308[e, i] = s.pdr_seq_v308[e, last]
+                s.pdr_tx_us_v308[e, i] = s.pdr_tx_us_v308[e, last]
+                s.pdr_deliv_v308[e, i] = s.pdr_deliv_v308[e, last]
+                s.pdr_gen_count[e] = last
+                return 1
+        return 0
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py
@@ -1,5 +1,6 @@
 from zhang_xue.gpu.state_v67 import (
     HAS_WARP, wp, NetworkBuffersV67, SimDimsV67,
-    NEVER_US, PKT_DATA, PKT_E2E_ACK,
+    NEVER_US, PKT_DATA, PKT_E2E_ACK, ST_DIFS, ST_BACKOFF,
 )
+from .pdr_v251 import _pdr_remove_evicted_v386
@@ -65,6 +66,46 @@
+    @wp.func
+    def _protected_contending_slot_v386(s: NetworkBuffersV67, dims: SimDimsV67, e: int, r: int) -> int:
+        """Bảo vệ cả active_slot lẫn head slot đang sở hữu ST_DIFS/ST_BACKOFF khi active_slot == -1."""
+        if int(s.active_slot[e, r]) >= 0:
+            return int(s.active_slot[e, r])
+        st = int(s.state[e, r])
+        if st != ST_DIFS and st != ST_BACKOFF:
+            return -1
+        cnt = int(s.q_count[e, r])
+        for p in range(cnt):
+            ph = int(s.q_order[e, r, p])
+            if s.q_used[e, r, ph] == wp.uint8(0):
+                continue
+            if dims.route_mode == 2 and s.q_expiry[e, r, ph + dims.q_cap] != 0:
+                continue
+            if s.q_expiry[e, r, ph] <= s.now[e]:
+                continue
+            return ph
+        return -1
+
+    @wp.func
+    def _release_evicted_data_v386(
+        s: NetworkBuffersV67, dims: SimDimsV67, e: int, r: int, victim_phys: int,
+    ):
+        """Giải phóng hoàn toàn pending_* và cohort PDR cho gói PKT_DATA bị đẩy tại gốc."""
+        v_src = int(s.q_src[e, r, victim_phys])
+        v_dst = int(s.q_dst[e, r, victim_phys])
+        v_seq = int(s.q_seq[e, r, victim_phys])
+        if v_src == r and r < dims.n_uav and v_dst >= 0 and v_dst < dims.n_radio:
+            for w in range(dims.window_per_destination):
+                if s.pending_valid[e, r, v_dst, w] != wp.uint8(0) and int(s.pending_seq[e, r, v_dst, w]) == v_seq:
+                    s.pending_valid[e, r, v_dst, w] = wp.uint8(0)
+                    s.pending_seq[e, r, v_dst, w] = -1
+                    s.pending_deadline[e, r, v_dst, w] = NEVER_US
+                    s.pending_entries[e, r, v_dst, w] = wp.uint8(0)
+                    p_idx = (v_dst * dims.window_per_destination + w) * dims.k_entries
+                    for j in range(dims.k_entries):
+                        s.pending_origin_gen[e, r, p_idx + j] = wp.int16(-1)
+                    break
+            _pdr_remove_evicted_v386(s, dims, e, v_seq)
+
     @wp.func
     def _qpush_v67(
         s: NetworkBuffersV67, dims: SimDimsV67, e: int, r: int,
@@ -78,24 +119,43 @@
         if cnt >= dims.q_cap and ptype == PKT_E2E_ACK and dims.neighbor82_v377 != 0:
             victim_pos = int(-1)
             victim_phys = int(-1)
+            prot_phys = _protected_contending_slot_v386(s, dims, e, r)
+            # Bước 1: Ưu tiên đẩy gói PKT_DATA mới nhất không đang tranh chấp/phát
             for p in range(cnt-1, -1, -1):
                 ph = int(s.q_order[e, r, p])
                 if (s.q_used[e, r, ph] != wp.uint8(0)
                         and int(s.q_type[e, r, ph]) == PKT_DATA
-                        and ph != int(s.active_slot[e, r])):
+                        and ph != prot_phys):
                     victim_pos = p
                     victim_phys = ph
                     break
+            # Bước 2 (GCS / hàng đợi toàn E2E_ACK): đẩy PKT_E2E_ACK cũ nhất cùng dst trước,
+            # nếu không có thì đẩy PKT_E2E_ACK cũ nhất khác dst (không chạm prot_phys).
+            if victim_pos < 0:
+                for same_dst_pass in range(2):
+                    for p in range(cnt):
+                        ph = int(s.q_order[e, r, p])
+                        if (s.q_used[e, r, ph] != wp.uint8(0)
+                                and int(s.q_type[e, r, ph]) == PKT_E2E_ACK
+                                and ph != prot_phys
+                                and (same_dst_pass == 1 or int(s.q_dst[e, r, ph]) == dst)):
+                            victim_pos = p
+                            victim_phys = ph
+                            break
+                    if victim_pos >= 0:
+                        break
             if victim_pos >= 0:
+                if int(s.q_type[e, r, victim_phys]) == PKT_DATA:
+                    _release_evicted_data_v386(s, dims, e, r, victim_phys)
                 s.q_used[e, r, victim_phys] = wp.uint8(0)
                 for p in range(victim_pos, cnt-1):
                     s.q_order[e, r, p] = s.q_order[e, r, p+1]
                 cnt -= 1
                 s.q_count[e, r] = wp.uint8(cnt)
-                wp.atomic_add(s.stats_drop, e, 1)  # real DATA eviction
+                wp.atomic_add(s.stats_drop, e, 1)
```

---

### 3.2. `[V385-W3-C02]` + `[V385-W3-C13]` — Tách `event_phases_v386.py` thành hàng rào 3 pha tuần tự tại `t_min` & sửa đếm thừa `stats_retry`

- **Phân giải A vs. B:** Cả A và B hoàn toàn đồng thuận về cấu trúc 3 pha tại cùng mốc `t_min` và tách `event_phases_v386.py` để đưa `events_v67.py` xuống `~325 LOC <= 500 LOC`.
  - **Phase 1 (`_phase1_finish_events_v386`):** Hoàn tất mọi `ST_TX`/`ST_TX_ACK` (`deadline == t_min`), mọi `direct_ack_end == t_min`, và `dsdv_purge_due` (có guard `dims.neighbor82_v377 == 0` của `C10`). Toàn bộ nút giải phóng kênh **trước** khi bất kỳ nút nào kiểm tra CCA hay bắt đầu phát.
  - **Phase 2 (`_phase2_timers_and_polls_v386`):** Chụp `st` / `ready_mask` sau Phase 1, xử lý `ST_DIFS`, `ST_BACKOFF`, `ST_SIFS`, `ST_WAIT_ACK` / `decouple_wait_ack` (đưa `wp.atomic_add(s.stats_retry, e, 1)` vào nhánh `else:` cho `C13`), `source_listen_poll_due`, `hello_due`, và `direct_ack_due`.
  - **Phase 3 (`_phase3_arm_idle_v386`):** Chỉ tái nạp `ST_IDLE -> ST_DIFS` sau khi Phase 1 & 2 đã xong hoàn toàn, loại bỏ hoàn toàn thiên vị chỉ số radio `r = 0..n_radio-1`.

- **File tạo mới & sửa:**
  - Tạo mới: `research/zhang_xue/src/zhang_xue/gpu/kernels/event_phases_v386.py` (~185 LOC)
  - Sửa: `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py` (479 → ~325 LOC)

```python
# File mới: research/zhang_xue/src/zhang_xue/gpu/kernels/event_phases_v386.py (~185 LOC)
"""Three-phase barrier dispatch at equal t_min (fixes radio-ID bias & retry stats)."""
from zhang_xue.gpu.state_v67 import (
    HAS_WARP, wp, NetworkBuffersV67, SimDimsV67,
    NEVER_US, SOURCE_PHY_ACK_CAP, ST_IDLE, ST_DIFS, ST_BACKOFF,
    ST_TX, ST_SIFS, ST_TX_ACK, ST_WAIT_ACK, TX_MAC_ACK_US,
)
from .event_finish_v383 import _finish_tx_v67
from .event_queue_v383 import (
    _v316_finish_source_direct_ack, _v316_start_source_direct_ack,
    _v316_poll_source_listen, _v315_purge_dsdv, _v315_poll_dsdv_waiting,
    _arm_if_idle_v67, _qpop_pos_v67,
)
from .mac_v67 import _busy_v67, _start_v67

if HAS_WARP:
    @wp.func
    def _phase1_finish_events_v386(
        s: NetworkBuffersV67, dims: SimDimsV67, e: int, t_min: int,
        tx_p: float, cca_th: float, noise_w: float, snr_th: float,
    ):
        """Pha 1: Kết thúc toàn bộ khung TX, direct ACK và DSDV purge tại t_min."""
        ack_cap = SOURCE_PHY_ACK_CAP if dims.route_mode == 2 else 1
        for r in range(dims.n_radio):
            if s.radio_alive[e, r] == wp.uint8(0):
                continue
            st = int(s.state[e, r])
            if s.deadline[e, r] == t_min and (st == ST_TX or st == ST_TX_ACK):
                _finish_tx_v67(s, dims, e, r, noise_w, snr_th)
            for ack_k in range(ack_cap):
                if s.direct_ack_end[e, r + ack_k * dims.n_radio] == t_min:
                    _v316_finish_source_direct_ack(s, dims, e, r, ack_k, noise_w, snr_th)
            if dims.route_mode == 2 and dims.neighbor82_v377 == 0:
                if s.dsdv_purge_due[e, r] == t_min:
                    _v315_purge_dsdv(s, dims, e, r, t_min)
                if s.dsdv_purge_due[e, r + dims.n_radio] == t_min:
                    _v315_poll_dsdv_waiting(s, dims, e, r, t_min)

    @wp.func
    def _phase2_timers_and_polls_v386(
        s: NetworkBuffersV67, dims: SimDimsV67, e: int, t_min: int,
        tx_p: float, cca_th: float, noise_w: float, snr_th: float,
    ):
        """Pha 2: Xử lý đồng hồ DIFS/BACKOFF/SIFS/WAIT_ACK, poll lắng nghe và phát mới."""
        # Tính ready_mask chung sau Pha 1 để phát đồng thời trong Pha 2 không làm thiên vị radio ID
        ready_mask = wp.uint32(0)
        for r in range(dims.n_radio):
            if s.radio_alive[e, r] == wp.uint8(0):
                continue
            st = int(s.state[e, r])
            if st == ST_SIFS and s.deadline[e, r] == t_min:
                ready_mask = ready_mask | (wp.uint32(1) << wp.uint32(r))
            elif (st == ST_DIFS or st == ST_BACKOFF) and s.deadline[e, r] == t_min:
                if _busy_v67(s, dims, e, r, tx_p, cca_th) == 0:
                    ready_mask = ready_mask | (wp.uint32(1) << wp.uint32(r))

        for r in range(dims.n_radio):
            if s.radio_alive[e, r] == wp.uint8(0):
                continue
            if dims.route_mode == 2 and s.source_listen_poll_due[e, r] == t_min:
                _v316_poll_source_listen(s, dims, e, r, tx_p, cca_th)
            if s.hello_due[e, r] == t_min:
                s.hello_pending[e, r] = wp.uint8(1)
                s.hello_due[e, r] = t_min + dims.hello_period_us
            st = int(s.state[e, r])
            if st == ST_SIFS and s.deadline[e, r] == t_min:
                _start_v67(
                    s, dims, e, r, TX_MAC_ACK_US, int(s.ack_dst[e, r]), 1,
                    int(s.ack_pid[e, r]), tx_p, cca_th, noise_w, snr_th, ready_mask,
                )
            elif (st == ST_DIFS or st == ST_BACKOFF) and s.deadline[e, r] == t_min:
                # ... giữ nguyên logic DIFS/BACKOFF -> _start_v67 từ events_v67.py:306-347 ...
                pass
            elif st == ST_WAIT_ACK and s.deadline[e, r] == t_min:
                ret = int(s.retries[e, r]) + 1
                s.retries[e, r] = wp.uint8(ret)
                if ret >= dims.max_retx:
                    wp.atomic_add(s.stats_drop, e, 1)
                    # ... xử lý route penalty (mode 0) và _qpop_pos_v67 ...
                else:
                    wp.atomic_add(s.stats_retry, e, 1)  # V385-W3-C13: chỉ đếm retry thực sự
            if dims.decouple_wait_ack != 0 and s.wait_ack_deadline[e, r] == t_min:
                ret = int(s.retries[e, r]) + 1
                s.retries[e, r] = wp.uint8(ret)
                if ret >= dims.max_retx:
                    wp.atomic_add(s.stats_drop, e, 1)
                    # ... xử lý hủy gói & clear wait_ack_* ...
                else:
                    wp.atomic_add(s.stats_retry, e, 1)  # V385-W3-C13
            # Direct ACK due (chỉ hoạt động cho DSDV thuần khi neighbor82_v377 == 0)
            ack_cap = SOURCE_PHY_ACK_CAP if dims.route_mode == 2 else 1
            for ack_k in range(ack_cap):
                if s.direct_ack_due[e, r + ack_k * dims.n_radio] == t_min:
                    _v316_start_source_direct_ack(s, dims, e, r, ack_k, tx_p, cca_th, noise_w, snr_th)

    @wp.func
    def _phase3_arm_idle_v386(s: NetworkBuffersV67, dims: SimDimsV67, e: int, tx_p: float, cca_th: float):
        """Pha 3: Tái nạp toàn bộ radio ST_IDLE sau khi Pha 1 & 2 đã đồng bộ trạng thái kênh."""
        for r in range(dims.n_radio):
            if s.radio_alive[e, r] != wp.uint8(0) and int(s.state[e, r]) == ST_IDLE:
                _arm_if_idle_v67(s, dims, e, r, tx_p, cca_th)
```

---

### 3.3. `[V385-W3-C03]` + `[V385-W3-C22]` — Khôi phục bán song công (Half-Duplex) IEEE 802.11 cho Neighbor82 qua `ST_SIFS -> ST_TX_ACK` & sửa mẫu số `finished_us`

- **Phân giải xung đột lớn A vs. B (đã kiểm chứng trên V385 `SOURCE`):**
  - Fix A đề xuất giữ kiến trúc direct PHY ACK sidecar cho Neighbor82 và chỉ hoãn `direct_ack_due`. Tuy nhiên, giữ sidecar vẫn để ngỏ khả năng 1 radio vừa `ST_TX` vừa giải mã gói đến, đồng thời duy trì đường dẫn đặc thù khác hẳn IEEE 802.11 DCF.
  - Qua kiểm tra trực tiếp `events_v67.py:348-349`, `mac_v67.py:237`, `frame_rf_v383.py:12-14`, và `event_finish_v383.py:89-128`, cơ chế bán song công chuẩn **`ST_SIFS -> ST_TX_ACK` đã được nối dây sẵn 100% cho `dims.route_mode == 2`** (chỉ bị chặn bởi `if dims.route_mode == 2:` tại dòng 250 và lỗi gọi lại `_frame_airtime_v67` tại dòng 101 của `C22`)!
  - **Quyết định chọn Fix B:**
    1. Trong `event_finish_v383.py:250`: đổi `if dims.route_mode == 2:` thành `if dims.route_mode == 2 and dims.neighbor82_v377 == 0:`. Kết quả: DSDV UavNetSim-v1 vẫn dùng sidecar đúng chuẩn gốc, còn Neighbor82 tự động đi vào nhánh `elif rst == ST_IDLE or rst == ST_DIFS or rst == ST_BACKOFF:` → `ST_SIFS` → `ST_TX_ACK` (đóng băng backoff nếu đang đếm, tuyệt đối không bao giờ phát chồng hai khung trên 1 radio, đảm bảo `tx_airtime <= dt_s`!).
    2. Trong `event_finish_v383.py` (cả nhánh `ST_TX_ACK` dòng 94 và `ST_TX` dòng 148): khi `dims.neighbor82_v377 != 0`, nếu `int(s.state[e, rx]) == ST_TX or int(s.state[e, rx]) == ST_TX_ACK` thì bỏ qua giải mã (`continue`) — thực thi bán song công tuyệt đối (radio đang phát không thể đồng thời thu).
    3. Trong `event_finish_v383.py:101, 157` (**`V385-W3-C22`**): thay `_frame_airtime_v67(s, dims, e, tx)` bằng `finished_us` đã tính trước dòng `s.state[e, tx] = ST_IDLE`, đảm bảo khung `ST_TX_ACK` chia SINR cho đúng `TX_MAC_ACK_US` thay vì thời lượng HELLO/DATA.

- **File sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py`

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py
@@ -94,11 +94,13 @@
                 if dims.route_mode == 2:
                     if rx != nh:
                         continue
+                    if dims.neighbor82_v377 != 0 and (int(s.state[e, rx]) == ST_TX or int(s.state[e, rx]) == ST_TX_ACK):
+                        continue
                 elif int(s.rx_lock[e, rx]) != tx or s.rx_lock_direct_ack[e,rx] != wp.uint8(0):
                     continue
                 sinr = s.rx_sig[e, rx] / (noise_w + s.rx_interf[e, rx])
                 if dims.route_mode == 2:
-                    sinr = _source_frame_sinr_v319(s,dims,e,tx,rx,0,_frame_airtime_v67(s,dims,e,tx),noise_w)
+                    sinr = _source_frame_sinr_v319(s,dims,e,tx,rx,0,finished_us,noise_w)
@@ -148,10 +150,12 @@
                 if dims.route_mode == 2:
                     if nh >= 0 and rx != nh:
                         continue
+                    if dims.neighbor82_v377 != 0 and (int(s.state[e, rx]) == ST_TX or int(s.state[e, rx]) == ST_TX_ACK):
+                        continue
                 elif int(s.rx_lock[e, rx]) != tx or s.rx_lock_direct_ack[e, rx] != wp.uint8(0):
                     continue
             sinr = s.rx_sig[e, rx] / (noise_w + s.rx_interf[e, rx])
             if dims.route_mode == 2:
-                sinr = _source_frame_sinr_v319(s,dims,e,tx,rx,0,_frame_airtime_v67(s,dims,e,tx),noise_w)
+                sinr = _source_frame_sinr_v319(s,dims,e,tx,rx,0,finished_us,noise_w)
@@ -247,7 +251,7 @@
             if ack_eligible != 0:
                 rst = int(s.state[e, rx])
-                if dims.route_mode == 2:
+                if dims.route_mode == 2 and dims.neighbor82_v377 == 0:
                     # Network layer ACK is transmitted directly through PHY.
                     # A source-compatible ACK is independent of the DATA MAC
                     # channel resource, including when sender is already TX.
```

*(Lưu ý kiểm chứng `mac_v67.py` cho `ST_TX_ACK`: trong `_start_v67` khi `is_ack == 1`, `s.frame_tx_power[e, tx]` phải được gán bằng `ack_tx_w_v383(dims, tx_p)` — kiểm tra và bảo đảm nhánh `is_ack == 1` ghi `s.frame_tx_power[e, tx] = ack_tx_w_v383(dims, tx_p)` để `_v337_main_tx_w` và `source_overlap_v383.py` phát ACK đúng công suất.)*

---

## 4. WAVE 1 — P1 High Active & Shared Core (`C04`, `C05`, `C06`, `C07`, `C08`, `C09`, `C16`, `C18`, `C19`)

### 4.1. `[V385-W3-C04]` — `_v316_start_source_direct_ack` phải lên lịch `source_listen_poll_due` thay vì đóng băng backoff tức thì

- **Phân giải A vs. B:** Đồng thuận 100%. Trên đường dẫn DSDV UavNetSim-v1 (`route_mode == 2, neighbor82_v377 == 0`), `_start_v67` (`mac_v67.py:251-258`) hẹn `source_listen_poll_due` sau `1 µs` / ranh giới slot thay vì đóng băng tức thì, khớp `UavNetSim/mac/csma_ca.py:188-209`. Tuy nhiên `_v316_start_source_direct_ack` (`event_queue_v383.py:305-317`) vẫn đóng băng ngay lập tức.
- **File sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:305-318`

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py
@@ -305,14 +305,14 @@
             if dims.route_mode == 2:
                 if int(s.state[e, r]) == ST_BACKOFF and s.frozen[e, r] == wp.uint8(0):
                     if _busy_v67(s, dims, e, r, tx_p, cca_th) != 0:
-                        rem = s.deadline[e, r] - s.now[e]
-                        s.backoff_rem[e, r] = rem if rem > 0 else 0
-                        s.frozen[e, r] = wp.uint8(1)
-                        s.deadline[e, r] = NEVER_US
+                        # Khớp mac_v67.py:251-258 & UavNetSim csma_ca.py:188-209:
+                        # lên lịch poll lắng nghe thay vì đóng băng tức thì tại t_start.
+                        poll_t = s.now[e] + 1
+                        if s.source_listen_poll_due[e, r] == NEVER_US or poll_t < s.source_listen_poll_due[e, r]:
+                            s.source_listen_poll_due[e, r] = poll_t
```

---

### 4.2. `[V385-W3-C05]` + `[V385-W3-C06]` + `[V385-W3-C19]` + `[V385-W3-C21]` — Tích hợp hợp nhất trên `source_overlap_v383.py`, `radio_energy_v383.py` và `events_v67.py`

Do 4 lỗi (`C05`, `C06`, `C19`, `C21`) cùng chạm trực tiếp vào `source_overlap_v383.py`, bản vá dưới đây hợp nhất **một lần duy nhất, 0 xung đột, 0 thêm `wp.array` mới**:

- **Phân giải xung đột A vs. B:**
  1. **`C05` (ABI conflict):** Grep mã nguồn V385 xác nhận `s.rx_lock_dur_us[e, rx]` **100% không được sử dụng trong `route_mode == 2`** (chỉ dùng khi `overlap_weighted_sinr_optin != 0`). Chọn **Fix A (Zero-ABI)**: tái dùng `s.rx_lock_dur_us[e, rx]` làm bộ tích lũy `tx_union_us` trong `route_mode == 2` (xóa về `0` ở đầu mỗi `step_v67`, cộng `dt` khi `rx_txing` là `True`), sau đó `debit_actual_radio_v383` dùng `tx_union_us` để tính `listen_s = max(0.0, dt_s - tx_union_us * 1e-6)` thay vì trừ `total_us` cộng dồn.
  2. **`C06` (Dead radio ghost RF):** Đồng thuận A + B — bỏ qua `s.radio_alive[e, other] == wp.uint8(0)` trong cả `_accumulate_rf_v383` lẫn `_source_overlap_energy_v384`, đồng thời dọn `state = ST_IDLE`, `deadline = NEVER_US`, `direct_ack_end = NEVER_US` cho các radio vừa chết giữa 2 bước tại đầu `_step_v67_lane` (`events_v67.py`).
  3. **`C19` (Decode-time gain xuyên blackout):** Chọn **Fix B (Zero-layout-change & nhanh hơn)** — khi `dims.neighbor82_v377 != 0`, bỏ hẳn lời gọi `_accumulate_rf_v383` (tiết kiệm cả 1 vòng $O(N^3)$), lưu tích phân năng lượng tín hiệu mong muốn tức thời $\int P_{\text{tx}}(t)G_{\text{tx,rx}}(t)\,dt$ vào chính `s.rx_rf_exposure_v383[e, idx]` (vốn đã có đúng shape và đã được xóa ở `_start_v67` / `_v316_start_source_direct_ack`), còn `s.rx_interf_energy[e, idx]` đã lưu $\int I_{\text{rx}}(t)\,dt$ theo `s.gain` tức thời. Nhánh `neighbor82_v377 == 0` giữ nguyên 100% UavNetSim decode-time parity.
  4. **`C21` (Đa kênh listen energy):** Chọn **Fix B** — xác định chính xác `tuned_ch` của `rx` (kể cả nhánh `hello_pending != 0 and retries == 0`, khớp `_busy_v67` trong `mac_v67.py`), không lấy `max(p_ch1, p_ch6, p_ch11)` xuyên kênh trực giao.

- **File sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py` (154 → ~188 LOC)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py` (56 → ~61 LOC)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py` (xóa `rx_lock_dur_us[e, r] = 0` và dọn radio chết ở đầu bước)

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
@@ -1,6 +1,6 @@
 from zhang_xue.gpu.state_v67 import (HAS_WARP, wp, NetworkBuffersV67, SimDimsV67,
-    SOURCE_PHY_ACK_CAP, NEVER_US, ST_TX, ST_TX_ACK, SOURCE_CH_0, SOURCE_CH_1, SOURCE_CH_2, UAVNETSIM_CCA_W)
+    SOURCE_PHY_ACK_CAP, DSDV_CTRL_CAP, NEVER_US, ST_TX, ST_TX_ACK, SOURCE_CH_0, SOURCE_CH_1, SOURCE_CH_2, UAVNETSIM_CCA_W)
@@ -26,6 +26,8 @@
                 for other in range(n):
+                    if s.radio_alive[e, other] == wp.uint8(0):
+                        continue  # V385-W3-C06: radio chết không phát nhiễu ma
                     power=float(0.0)
                     st=int(s.state[e,other])
@@ -60,7 +62,9 @@
         ack_cap=SOURCE_PHY_ACK_CAP if dims.route_mode == 2 else 1
-        _accumulate_rf_v383(s,dims,e,frame_dt,tx_p)
+        # V385-W3-C19: Chỉ dùng tích phân decode-time kiểu UavNetSim khi neighbor82_v377 == 0;
+        # Neighbor82 tích phân năng lượng tín hiệu tức thời trực tiếp vào rx_rf_exposure_v383.
+        if dims.neighbor82_v377 == 0:
+            _accumulate_rf_v383(s,dims,e,frame_dt,tx_p)
         for rx in range(n):
             if s.radio_alive[e,rx] == wp.uint8(0):
                 continue
@@ -71,6 +75,8 @@
             for other in range(n):
+                if s.radio_alive[e, other] == wp.uint8(0):
+                    continue  # V385-W3-C06
                 main_w=_v337_main_tx_w(s,dims,e,other,tx_p)
@@ -95,12 +101,27 @@
                         elif ch == SOURCE_CH_2:
                             p_ch11+=rx_ack
+            if rx_txing:
+                # V385-W3-C05 (Zero-ABI): Tái dùng rx_lock_dur_us (không dùng trong mode-2)
+                # để lưu hợp nhất thời gian phát thực tế tx_union_us <= dt_s.
+                s.rx_lock_dur_us[e, rx] = s.rx_lock_dur_us[e, rx] + dt
             if dims.radio_listen_energy != 0 and not rx_txing:
-                busy_rf_w = (p_ch1 + p_ch6 + p_ch11 if dims.source_multichannel == 0
-                             else wp.max(p_ch1, wp.max(p_ch6, p_ch11)))
+                if dims.source_multichannel == 0:
+                    busy_rf_w = p_ch1 + p_ch6 + p_ch11
+                else:
+                    # V385-W3-C21: Chỉ đo CCA-busy trên đúng kênh tuned_ch của rx (khớp _busy_v67)
+                    tuned_ch = int(s.dsdv_purge_due[e, rx + 2 * n])
+                    if int(s.active_slot[e, rx]) >= 0:
+                        tuned_ch = int(s.q_expiry[e, rx, int(s.active_slot[e, rx]) + 2 * dims.q_cap])
+                    elif s.hello_pending[e, rx] != wp.uint8(0) and int(s.retries[e, rx]) == 0:
+                        tuned_ch = int(s.dsdv_ctrl_ids[e, rx, int(s.dsdv_ctrl_head[e, rx]) + DSDV_CTRL_CAP])
+                    elif int(s.q_count[e, rx]) > 0:
+                        tuned_ch = int(s.q_expiry[e, rx, int(s.q_order[e, rx, 0]) + 2 * dims.q_cap])
+                    busy_rf_w = p_ch1 if tuned_ch == SOURCE_CH_0 else (p_ch6 if tuned_ch == SOURCE_CH_1 else p_ch11)
                 if busy_rf_w >= cca_th:
                     s.rx_decoded_airtime_us[e,rx] += dt
             for target in range(n):
                 if target == rx:
                     continue
+                if s.radio_alive[e, target] == wp.uint8(0):
+                    continue
                 desired_power=_v337_main_tx_w(s,dims,e,target,tx_p)*s.gain[e,target,rx]
@@ -112,6 +133,8 @@
                         idx=n+2*target*n+rx
                         s.rx_interf_energy[e,idx]+=interference*frame_dt
+                        if dims.neighbor82_v377 != 0:
+                            s.rx_rf_exposure_v383[e, idx] += desired_power * frame_dt
@@ -143,6 +166,13 @@
         n=dims.n_radio
         frame=2*tx+kind if kind<=1 else 2*n+(kind-2)*n+tx
+        dur_f = float(wp.max(1, duration))
+        if dims.neighbor82_v377 != 0:
+            # V385-W3-C19: SINR năng lượng tức thời theo từng khoảng dt, chống xuyên blackout
+            idx = n + frame * n + rx
+            sig_avg = s.rx_rf_exposure_v383[e, idx] / dur_f
+            interf_avg = s.rx_interf_energy[e, idx] / dur_f
+            return sig_avg / (noise_w + interf_avg)
         received=float(0.0)
         for other in range(n):
             gain=1.0 if other==rx else s.gain[e,other,rx]
             received+=s.rx_rf_exposure_v383[e,n+frame*n+other]*gain
-        effective_interference=received/float(wp.max(1,duration))
+        effective_interference=received/dur_f
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
@@ -38,7 +38,9 @@
     if dims.radio_listen_energy!=0:
-        listen_s=wp.max(0.0,dt_s-float(total_us)*1.e-6)
+        # V385-W3-C05: Trong mode-2 dùng thời gian phát hợp nhất (union) lưu trong rx_lock_dur_us
+        tx_occ_us = net.rx_lock_dur_us[e, u] if dims.route_mode == 2 else total_us
+        listen_s=wp.max(0.0,dt_s-float(tx_occ_us)*1.e-6)
```

*(Kèm trong đầu `_step_v67_lane` của `events_v67.py`: reset `if dims.route_mode == 2: s.rx_lock_dur_us[e, r] = 0`, và nếu `s.radio_alive[e, r] == wp.uint8(0)` thì xóa `s.state[e, r] = ST_IDLE`, `s.deadline[e, r] = NEVER_US`, cùng toàn bộ `s.direct_ack_end[e, r + k*n] = NEVER_US` để triệt tiêu radio chết ngay đầu tick.)*

---

### 4.3. `[V385-W3-C07]` + `[V385-W3-C20]` — Khôi phục đối xứng thuận nghịch `G(i, j) == G(j, i)` (float32) & sửa biên Manhattan cho NumPy oracle

- **Phân giải A vs. B:** Đồng thuận 100% trên cả `C07` và `C20`. Chuẩn hóa cặp đầu mút `(p0, p1)` theo thứ tự từ điển `(x, y, z)` trước khi gọi kiểm tra cắt hộp tòa nhà (`_ray_hits_box_v234`) để loại bỏ sai khác làm tròn `float32` giữa tia $i \to j$ và $j \to i$ (như phản ví dụ Trọng tài: box `(500,500,20,20,75)`, `p_i=[439.05,502.05,71.85]`, `p_j=[504.70,466.70,76.90]`), đồng thời bổ sung kiểm tra biên ngoài lưới `[0, grid_w * cell_size_m)` cho `_in_bo` khi `blackout_shape == "manhattan"`.
- **File sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py`

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
@@ -50,6 +50,10 @@
     def _in_bo(x: float, y: float) -> bool:
+        # V385-W3-C20: Khớp _in_blackout_v67 Warp khi tọa độ nằm ngoài lưới Manhattan
+        if blackout_shape == "manhattan" and (
+            x < 0.0 or y < 0.0 or x >= float(grid_w) * cell_size_m or y >= float(grid_w) * cell_size_m
+        ):
+            return False
         cx = max(0, min(grid_w - 1, int(math.floor(x / cell_size_m))))
         cy = max(0, min(grid_w - 1, int(math.floor(y / cell_size_m))))
@@ -174,6 +178,16 @@
         xi = pos[e, i, 0]; yi = pos[e, i, 1]; zi = pos[e, i, 2]
         xj = pos[e, j, 0]; yj = pos[e, j, 1]; zj = pos[e, j, 2]
+        # V385-W3-C07: Chuẩn hóa thứ tự đầu mút theo từ điển (x, y, z) để G(i,j) == G(j,i) tuyệt đối
+        swap_ends = (xj < xi) or (xj == xi and yj < yi) or (xj == xi and yj == yi and zj < zi)
+        ax = xj if swap_ends else xi
+        ay = yj if swap_ends else yi
+        az = zj if swap_ends else zi
+        bx = xi if swap_ends else xj
+        by = yi if swap_ends else yj
+        bz = zi if swap_ends else zj
         # Truyền (ax, ay, az, bx, by, bz) vào vòng kiểm tra tòa nhà _ray_hits_box_v234
         # và khoảng cách d = sqrt((bx-ax)^2 + (by-ay)^2 + (bz-az)^2).
```

*(Áp dụng chuẩn hóa đầu mút `(ax, ay, az, bx, by, bz)` tương tự trong `compute_channel_gain_v67_np` để NumPy oracle và Warp kernel đối xứng và khớp nhau bit-for-bit.)*

---

### 4.4. `[V385-W3-C08]` — Đếm bằng chứng tươi bị suy giảm EWMA (Q8) & giải lượng tử hóa `/256` cho `gcs_max_gain_v364` / `peer_max_gain_v364`

- **Phân giải A vs. B:** Đồng thuận 100%. Khi `dims.aoi_ewma != 0`, giá trị Q8 có thể nhỏ hơn giá trị cũ dù thế hệ `gen > old_g` mới hơn do suy giảm $e^{-\eta\Delta t}$; và hiệu Q8 phải chia `256` (làm tròn `(delta_q8 + 128) // 256`, tối thiểu 1 nếu `delta_q8 > 0`) để không thổi phồng 256×. Nhánh `aoi_ewma == 0` giữ nguyên 100%.
- **File sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:169-203`

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py
@@ -171,7 +171,10 @@
-                if new_info != 0 and (int(np_v) > old_pos or int(nn_v) > old_neg):
+                accept_novel = (new_info != 0) if dims.aoi_ewma != 0 else (
+                    new_info != 0 and (int(np_v) > old_pos or int(nn_v) > old_neg)
+                )
+                if accept_novel:
                     if rx == dims.gcs_id:
                         wp.atomic_add(s.gcs_novel_evidence_v362, e, 1)
                     else:
@@ -183,9 +186,16 @@
                             prev_pmax = wp.max(prev_pmax, int(s.ledger_pos[e, rx, other, cid]))
                             prev_nmax = wp.max(prev_nmax, int(s.ledger_neg[e, rx, other, cid]))
-                    gain_pos = wp.max(0, int(np_v) - prev_pmax)
-                    gain_neg = wp.max(0, int(nn_v) - prev_nmax)
-                    gain_counts = gain_pos + gain_neg
+                    if dims.aoi_ewma != 0:
+                        delta_q8 = wp.abs(int(np_v) - old_pos) + wp.abs(int(nn_v) - old_neg)
+                        gain_counts = (delta_q8 + 128) // 256
+                        if gain_counts == 0 and delta_q8 > 0:
+                            gain_counts = 1
+                    else:
+                        gain_pos = wp.max(0, int(np_v) - prev_pmax)
+                        gain_neg = wp.max(0, int(nn_v) - prev_nmax)
+                        gain_counts = gain_pos + gain_neg
```

---

### 4.5. `[V385-W3-C09]` + `[V385-W3-C18]` — Mở khóa CUDA & V330 cho Neighbor82, sửa kế thừa `ack_tx_power_w`, và hạch toán `data/hello_tx_airtime_us` vô điều kiện

- **Phân giải A vs. B:**
  - `C09`: Đồng thuận 100% — gỡ bỏ điều kiện chặn `self.device != 'cpu'` và `self.source_dynamic_phy_v330` trong `GPUWorldV80Params.validate()`.
  - `C18`: **Kết hợp điểm mạnh của A và B:**
    - Trong `mission_v80.py`: đổi trường `ack_power_w_v373: float | None = None` (mặc định `None` → `dims.ack_tx_power_w = 0.0` để `ack_tx_w_v383` kế thừa `tx_power_current` ngay cả khi `tx_power_w != 0.1`; nếu người dùng truyền số tường minh khác `tx_power_w` thì gán đúng giá trị đó).
    - Trong `event_finish_v383.py:79-86` và `events_v67.py:151-158, 421-428`: **luôn** cộng/trừ `data_tx_airtime_us` (cho mọi `ST_TX` unicast gồm cả `PKT_DATA` lẫn `PKT_E2E_ACK`, theo phát hiện quan trọng của A vì `PKT_E2E_ACK` phát ở `tx_power_current`, không phải `ack_tx_w_v383`!) và `hello_tx_airtime_us` (cho `ST_TX` broadcast), chỉ đặt cờ `dims.data_power_control != 0` / `dims.hello_power_control != 0` bao quanh `*_extra_energy_j`. Nhờ đó `ack_us = total_us - hello_us - data_us` luôn là airtime PHY MAC ACK thuần túy.

- **File sửa:** `mission_v80.py`, `event_finish_v383.py`, `events_v67.py`

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
@@ -47,12 +47,10 @@
         if self.neighbor82_v377 and (
                 self.hello90_only_v369 or not self.obs_schema_v2 or
-                self.device!='cpu' or self.routing_profile not in ('dsdv','neighbor82') or
-                not self.hello_power_control_v337 or
-                self.source_dynamic_phy_v330):
-            raise ValueError("V377 neighbor82 requires CPU, 20B decoded HELLO telemetry, source-compatible MAC, Zhang actor")
+                self.routing_profile not in ('dsdv','neighbor82') or
+                not self.hello_power_control_v337):
+            raise ValueError("V377 neighbor82 requires 20B decoded HELLO telemetry, source-compatible MAC, Zhang actor")
@@ -62,25 +60,21 @@
-        if self.hello_power_control_v337 and (self.routing_profile not in ('dsdv','neighbor82') or self.source_dynamic_phy_v330 or self.tx_power_w!=0.1):
-            raise ValueError('HELLO power requires mode-2 packet MAC (DSDV or Neighbor82), 0.1W reference and V330 disabled')
+        if self.hello_power_control_v337 and (self.routing_profile not in ('dsdv','neighbor82') or self.tx_power_w!=0.1):
+            raise ValueError('HELLO power requires mode-2 packet MAC (DSDV or Neighbor82) and 0.1W reference')
+        if self.ack_power_w_v373 is not None:
+            if (type(self.ack_power_w_v373) not in (float,int) or
+                not math.isfinite(self.ack_power_w_v373) or
+                not 0.025 <= self.ack_power_w_v373 <= 0.5):
+                raise ValueError('V373 ack_power_w_v373 must be in [0.025,0.5] W')
+            if self.ack_power_w_v373 != self.tx_power_w and (
+                not self.hello_power_control_v337 or not self.data_power_control_v343):
+                raise ValueError('V373 ACK opt-in requires HELLO/DATA power controls')
         # (Tương tự gỡ bỏ self.device!='cpu' và self.source_dynamic_phy_v330 ở gcs_hello_power_w_v373,
         # radio_listen_energy_v345, data_power_control_v343, và mở routing_profile in ('dsdv','neighbor82') cho V330)
@@ -131,3 +125,6 @@
-        self.network.dims.ack_tx_power_w = float(params.ack_power_w_v373)
+        self.network.dims.ack_tx_power_w = (
+            float(params.ack_power_w_v373)
+            if (params.ack_power_w_v373 is not None and params.ack_power_w_v373 != params.tx_power_w)
+            else 0.0
+        )
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py
@@ -79,10 +79,14 @@
-        if dims.data_power_control != 0 and st == ST_TX and s.next_hop[e,tx] >= 0:
+        if st == ST_TX and s.next_hop[e,tx] >= 0:
             slot=int(s.active_slot[e,tx])
-            if slot>=0 and int(s.q_type[e,tx,slot])==PKT_DATA:
+            if slot>=0 and (int(s.q_type[e,tx,slot])==PKT_DATA or int(s.q_type[e,tx,slot])==PKT_E2E_ACK):
                 s.data_tx_airtime_us[e,tx] += finished_us
-                s.data_extra_energy_j[e,tx] += (s.frame_tx_power[e,tx]-s.tx_power_current[e])*5.0e-6*float(finished_us)
-        if dims.hello_power_control != 0 and st == ST_TX and s.next_hop[e,tx] < 0:
+                if dims.data_power_control != 0 and int(s.q_type[e,tx,slot])==PKT_DATA:
+                    s.data_extra_energy_j[e,tx] += (s.frame_tx_power[e,tx]-s.tx_power_current[e])*5.0e-6*float(finished_us)
+        if st == ST_TX and s.next_hop[e,tx] < 0:
             s.hello_tx_airtime_us[e,tx] += finished_us
-            s.hello_extra_energy_j[e,tx] += (s.frame_tx_power[e,tx]-s.tx_power_current[e]) * 5.0e-6 * float(finished_us)
+            if dims.hello_power_control != 0:
+                s.hello_extra_energy_j[e,tx] += (s.frame_tx_power[e,tx]-s.tx_power_current[e]) * 5.0e-6 * float(finished_us)
```

*(Áp dụng đối xứng 100% ở hai khối carry-over `events_v67.py:151-158` và `421-428`.)*

---

### 4.6. `[V385-W3-C16]` — Tách `inject_pack_v386.py` (`<= 500 LOC`), thu hồi động slot `own` dư cho `peer` & xoay tie-break theo `next_seq`

- **Phân giải A vs. B:**
  - Cả A và B đều tách Top-K packer ra module mới để hạ `inject_v67.py` từ **536 LOC xuống ~445 LOC (`<= 500 LOC`)** và thay `now // 1_000_000` bằng `rot = int(s.next_seq[e])`.
  - **Hợp nhất A + B:** Dùng công thức hạn mức đối xứng chặt chẽ của **B** (`peer_floor = min(peer_avail, max(1, k_entries // 4))`, `own_limit = min(own_avail, k_entries - peer_floor)`, `peer_limit = min(peer_avail, k_entries - own_limit)` — chứng minh toán học `own_limit + peer_limit == min(k_entries, own_avail + peer_avail)` luôn lấp đầy 62/62 slot) **kết hợp** guard bổ sung của **A** trong vòng `pass_id` (`g > ack_origin_gen` và `_inflight_covers_v305 == 0` khi `lo == 0`).

- **File tạo mới & sửa:**
  - Tạo mới: `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_pack_v386.py` (~115 LOC)
  - Sửa: `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py` (536 → ~445 LOC)

```python
# File mới: research/zhang_xue/src/zhang_xue/gpu/kernels/inject_pack_v386.py (~115 LOC)
"""Data-mule top-k overflow packer with dynamic slot reclaim and seq-based tie rotation."""
from zhang_xue.gpu.state_v67 import HAS_WARP, wp, NetworkBuffersV67, SimDimsV67
from .inject_v67 import _inflight_covers_v305

if HAS_WARP:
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

    # _pack_pending_entry_v276 di chuyển từ inject_v67.py sang đây để giảm LOC inject_v67.py <= 445.
    # _pack_mule_tier_topk_v386(s, dims, e, u, dst, p_idx, cnt, tier, limit, rot):
    #   - Thay (int(s.now[e]) // 1000000) bằng rot = int(s.next_seq[e]) cho cả org và cid.
    #   - Trong vòng pass_id (g > lo và g == lo), luôn kiểm tra g >= 0, g > ack_origin_gen,
    #     và _inflight_covers_v305 == 0 để tránh đóng gói lại mục đã ACK khi lo == 0.
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py
@@ -482,8 +482,13 @@
                 if too_many!=0:
                     cnt=0
-                    peer_quota=wp.max(1,dims.k_entries//4)
-                    cnt=_pack_mule_tier_topk_v384(s,dims,e,u,dst,p_idx,cnt,1,peer_quota)
-                    cnt=_pack_mule_tier_topk_v384(s,dims,e,u,dst,p_idx,cnt,0,dims.k_entries-cnt)
+                    own_avail = _count_mule_tier_v386(s, dims, e, u, dst, 0)
+                    peer_avail = _count_mule_tier_v386(s, dims, e, u, dst, 1)
+                    peer_floor = wp.min(peer_avail, wp.max(1, dims.k_entries // 4))
+                    own_limit = wp.min(own_avail, dims.k_entries - peer_floor)
+                    peer_limit = wp.min(peer_avail, dims.k_entries - own_limit)
+                    rot = int(s.next_seq[e])
+                    cnt = _pack_mule_tier_topk_v386(s, dims, e, u, dst, p_idx, cnt, 1, peer_limit, rot)
+                    cnt = _pack_mule_tier_topk_v386(s, dims, e, u, dst, p_idx, cnt, 0, own_limit, rot)
```

---

## 5. WAVE 2 — P2/P3 Medium & Legacy (`C10`, `C11`, `C12`, `C14`, `C15`, `C23`)

*(Lưu ý: `C13`, `C20`, `C21`, `C22` đã được hợp nhất ở Wave 0/Wave 1 do phụ thuộc trực tiếp vào cùng hàm/kernel.)*

### 5.1. `[V385-W3-C10]` — Tắt bộ đếm `DSDV_WAITING_POLL_US` 600 ms trong Neighbor82 (phòng vệ 2 lớp)

- **Phân giải A vs. B:** Chọn **Fix B** — ngoài việc tắt `dsdv_purge_due[e, r + dims.n_radio]` tại `reset_v67.py:139`, thêm guard `if dims.route_mode == 2 and dims.neighbor82_v377 == 0:` trong vòng quét `t_min` của `events_v67.py:210-213` (và Phase 1 của `event_phases_v386.py`).

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py
@@ -137,4 +137,6 @@
             s.dsdv_purge_due[e, r] = (DSDV_PURGE_US if dims.route_mode == 2 and dims.neighbor82_v377 == 0
                                      else NEVER_US)
-            s.dsdv_purge_due[e, r + dims.n_radio] = DSDV_WAITING_POLL_US if dims.route_mode == 2 else NEVER_US
+            s.dsdv_purge_due[e, r + dims.n_radio] = (
+                DSDV_WAITING_POLL_US if dims.route_mode == 2 and dims.neighbor82_v377 == 0 else NEVER_US
+            )
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py
@@ -209,5 +209,5 @@
-                if dims.route_mode == 2:
+                if dims.route_mode == 2 and dims.neighbor82_v377 == 0:
                     if s.dsdv_purge_due[e, r] < t_min:
                         t_min = s.dsdv_purge_due[e, r]
                     if s.dsdv_purge_due[e, r + dims.n_radio] < t_min:
                         t_min = s.dsdv_purge_due[e, r + dims.n_radio]
```

---

### 5.2. `[V385-W3-C11]` — Triệt tiêu độ lệch `328 µs` giữa `hello_rx_at_us` và `route_expiry`

- **Phân giải xung đột ngữ nghĩa A vs. B:**
  - Fix A gán `hello_rx_at_us = s.now[e]` (`t_end`), làm sai lệch 328 µs ý nghĩa vật lý của `hello_rx_at_us` (mốc chụp `hello_offer_pose` tại thời điểm bắt đầu phát `t_start`, dùng cho tính tuổi pose / AoI).
  - **Chọn Fix B:** Neo `route_expiry = tx_stamp + ROUTE_TTL_US` với `tx_stamp = s.hello_active_at_us[e, tx]` khi có telemetry (giữ `hello_rx_at_us = tx_stamp`). Bảo toàn độ chính xác tuổi pose VÀ đạt bất biến tuyệt đối 0 µs: `route_expiry[e, rx, tx] == hello_rx_at_us[e, rx, tx] + ROUTE_TTL_US`, khớp 100% giữa bảng tuyến MAC và `_one_hop_allowed_v365` / `_peer_allowed_v341`.

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py
@@ -287,9 +287,12 @@
         s.route_mask[e,rx,tx] = (wp.uint32(1) << wp.uint32(rx)) | (wp.uint32(1) << wp.uint32(tx))
-        s.route_expiry[e,rx,tx] = s.now[e] + ROUTE_TTL_US
+        tx_stamp = (s.hello_active_at_us[e, tx]
+                    if (dims.enable_peer_telemetry != 0 and s.hello_active_at_us[e, tx] >= 0)
+                    else s.now[e])
+        s.route_expiry[e,rx,tx] = tx_stamp + ROUTE_TTL_US
         s.route_seq[e,rx,tx] = wp.int32(fresh_seq)
         if dims.enable_peer_telemetry != 0 and s.hello_active_at_us[e,tx]>=0:
-            s.hello_rx_at_us[e,rx,tx]=s.hello_active_at_us[e,tx]
+            s.hello_rx_at_us[e,rx,tx]=tx_stamp
             for k in range(4):
                 s.hello_rx_pose[e,rx,tx,k]=s.hello_active_pose[e,tx,k]
```

---

### 5.3. `[V385-W3-C12]` — Mặc định `cw_inclusive_upper = 0` (`[0, CW - 1]`) cho `dsdv`/`neighbor82` khớp `UavNetSim/mac/csma_ca.py:68-70`

- **Phân giải A vs. B:** Chọn **Fix B** (tương đương A nhưng bổ sung chặn `isinstance(cw_inclusive_upper, (bool, np.bool_))`).

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py
@@ -74,7 +74,7 @@
         aoi_ewma: bool = True,
         aoi_eta: float = 0.02,
         rx_lock_on_cca: bool = False,
-        cw_inclusive_upper: int = 1,
+        cw_inclusive_upper: int | None = None,
         enable_strongest_capture: bool = False,
@@ -225,4 +225,11 @@
-        self.dims.cw_inclusive_upper = int(cw_inclusive_upper)
+        if cw_inclusive_upper is None:
+            cw_eff = 0 if routing_profile in ("dsdv", "neighbor82") else 1
+        else:
+            if isinstance(cw_inclusive_upper, (bool, np.bool_)) or int(cw_inclusive_upper) not in (0, 1):
+                raise ValueError("cw_inclusive_upper must be integer 0 ([0, CW-1]) or 1 ([0, CW])")
+            cw_eff = int(cw_inclusive_upper)
+        self.dims.cw_inclusive_upper = cw_eff
```

---

### 5.4. `[V385-W3-C14]` — Loại bỏ hardcode `6` UAV / `7` radio / `r == 6` và công suất nền `0.1 W`

- **Phân giải A vs. B:** Chọn **Fix B** cho `gcs_rf_v323.py` (dùng `r == logical_positions.shape[1] - 1` không phá vỡ chữ ký gọi hiện hữu), kết hợp tham số hóa `d.n_uav`/`d.gcs_id`/`self.num_uavs`/`self.radio_n` và `net.tx_power_current[e]` trên cả 5 file.

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/gcs_rf_v323.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/gcs_rf_v323.py
@@ -15,5 +15,5 @@
         for j in range(3):
             rf_positions[e,r,j]=logical_positions[e,r,j]
-        if r == 6:
+        if r == logical_positions.shape[1] - 1:
             rf_positions[e,r,2]=logical_positions[e,r,2]+gcs_antenna_offset_m
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/ack_power_v373.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/ack_power_v373.py
@@ -31,5 +31,5 @@
         if ack_us<0:
             net.overflow[e]=wp.uint8(1)
             return
-        delta=(ack_rf_w-0.1)*5.0e-6*float(ack_us)
+        delta=(ack_rf_w-net.tx_power_current[e])*5.0e-6*float(ack_us)
```

```diff
--- a/scripts/gpu/one_hop_world_v365.py
+++ b/scripts/gpu/one_hop_world_v365.py
@@ -68,7 +68,9 @@
     e,u=wp.tid()
+    if u >= d.n_uav:
+        return
     out[e,u,0]=wp.uint8(1)
-    for neighbor in range(6):
+    for neighbor in range(d.n_uav):
         out[e,u,neighbor+1]=wp.uint8(1) if _one_hop_allowed_v365(s,d,e,u,neighbor,mission_mask) else wp.uint8(0)
-    out[e,u,7]=wp.uint8(1) if _one_hop_allowed_v365(s,d,e,u,d.gcs_id,mission_mask) else wp.uint8(0)
+    out[e,u,d.n_uav+1]=wp.uint8(1) if _one_hop_allowed_v365(s,d,e,u,d.gcs_id,mission_mask) else wp.uint8(0)
```

*(Áp dụng tương tự thay `6`/`7` bằng `d.n_uav`/`discrete.shape[1]` trong `dest_v341.py:36,43,57,60,78` và `self.num_uavs`/`self.radio_n` trong `mission_v80.py:140-359`.)*

---

### 5.5. `[V385-W3-C15]` — Sửa vòng lặp re-poison vô hạn `_v315_purge_dsdv` & xóa dòng `q_expiry` trùng / tăng dư `next_pid`

- **Phân giải A vs. B:** Chọn **Fix B** vì ngoài guard `route_dist >= 127`, còn đặt `route_expiry = NEVER_US`, `dsdv_last_nh = -1`, và đảm bảo chuẩn số thứ tự lẻ DSDV (`cur_seq + 1 if (cur_seq & 1) == 0 else cur_seq`).

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py
@@ -122,7 +122,9 @@
         for dst in range(dims.n_radio):
             if dst == r:
                 continue
+            if int(s.route_dist[e, r, dst]) >= 127:
+                continue  # V385-W3-C15: Không tái nhiễm độc tuyến đã vô cực
             archived = int(s.dsdv_last_nh[e, r, dst])
@@ -134,12 +136,16 @@
             for k in range(dims.n_radio):
-                if k == r:
+                if k == r or int(s.route_dist[e, r, k]) >= 127:
                     continue
                 kh = int(s.dsdv_last_nh[e, r, k])
                 if kh < 0:
                     kh = int(s.route_hop[e, r, k])
                 if kh == archived and int(s.route_seq[e, r, k]) >= 0:
                     s.route_hop[e, r, k] = wp.int8(-1)
                     s.route_dist[e, r, k] = wp.int8(127)
                     s.route_mask[e, r, k] = wp.uint32(0)
-                    s.route_expiry[e, r, k] = t + ROUTE_TTL_US
-                    s.route_seq[e, r, k] = s.route_seq[e, r, k] + 1
+                    s.route_expiry[e, r, k] = NEVER_US
+                    s.dsdv_last_nh[e, r, k] = wp.int8(-1)
+                    cur_seq = int(s.route_seq[e, r, k])
+                    s.route_seq[e, r, k] = cur_seq + 1 if (cur_seq & 1) == 0 else cur_seq
                     broken = 1
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py
@@ -229,6 +229,6 @@
                         if ns >= 0:
                             s.q_expiry[e,rx,ns + 2*dims.q_cap] = s.q_expiry[e,tx,slot + 2*dims.q_cap]
                             if dims.route_mode != 0 and ptype == PKT_DATA:
                                 s.q_upstream_ttl[e, rx, ns] = s.q_upstream_ttl[e, tx, slot]
-                            s.q_expiry[e,rx,ns + 2*dims.q_cap] = s.q_expiry[e,tx,slot + 2*dims.q_cap]
-                            s.next_pid[e] = s.next_pid[e] + 1
+                            if not (dims.route_mode == 2 and ptype == PKT_DATA):
+                                s.next_pid[e] = s.next_pid[e] + 1
```

---

### 5.6. `[V385-W3-C23]` — `_sum_interf_v67` đọc đúng kênh direct ACK (`excl + 3*n_radio`) khi `rx_lock_direct_ack == 1`

- **Phân giải A vs. B:** Đồng thuận 100%.

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py
@@ -47,6 +47,9 @@
     def _sum_interf_v67(
         s: NetworkBuffersV67, dims: SimDimsV67, e: int, rx: int, excl: int, tx_p: float,
     ) -> float:
         tot = float(0.0)
+        excl_ch = int(s.dsdv_purge_due[
+            e, excl + (3 if s.rx_lock_direct_ack[e, rx] != wp.uint8(0) else 2) * dims.n_radio
+        ])
@@ -54,14 +57,14 @@
-            if main_active and _channel_overlaps_v323(dims.source_multichannel,int(s.dsdv_purge_due[e,excl + 2*dims.n_radio]),int(s.dsdv_purge_due[e,o + 2*dims.n_radio])) != 0 and (o != excl or s.rx_lock_direct_ack[e, rx] == wp.uint8(1)):
+            if main_active and _channel_overlaps_v323(dims.source_multichannel,excl_ch,int(s.dsdv_purge_due[e,o + 2*dims.n_radio])) != 0 and (o != excl or s.rx_lock_direct_ack[e, rx] == wp.uint8(1)):
                 tot += _v337_main_tx_w(s, dims, e, o, tx_p) * s.gain[e, o, rx]
             ack_cap = SOURCE_PHY_ACK_CAP if dims.route_mode == 2 else 1
             for ack_k in range(ack_cap):
                 ack_idx=o+ack_k*dims.n_radio
                 ack_active=s.direct_ack_end[e,ack_idx] > s.now[e] and s.direct_ack_end[e,ack_idx] != NEVER_US
                 channel_idx=o+(3 if ack_k==0 else 4+ack_k)*dims.n_radio
-                if ack_active and _channel_overlaps_v323(dims.source_multichannel,int(s.dsdv_purge_due[e,excl+2*dims.n_radio]),int(s.dsdv_purge_due[e,channel_idx])) != 0 and (o != excl or s.rx_lock_direct_ack[e,rx] == wp.uint8(0) or ack_k != 0):
+                if ack_active and _channel_overlaps_v323(dims.source_multichannel,excl_ch,int(s.dsdv_purge_due[e,channel_idx])) != 0 and (o != excl or s.rx_lock_direct_ack[e,rx] == wp.uint8(0) or ack_k != 0):
                     tot += ack_tx_w_v383(dims,tx_p) * s.gain[e,o,rx]
```

---

## 6. Bộ Regression Test Thực Chất (`pytest` — Thực Thi Kernel Warp Thật, Không Mock Nông)

Đặt tại `tests/test_v386_domain_w3_regression.py`, chạy theo đúng 3 Wave:

### Wave 0 Gate (`C01`, `C17`, `C02`, `C13`, `C03`, `C22`)
1. `test_w0_c01_c17_e2e_ack_eviction_releases_pending_pdr_gcs_and_protects_backoff`:
   - (a) Lấp đầy hàng đợi UAV 0 bằng `PKT_DATA` (với `pending_valid=1` và đã ghi vào `pdr_seq_v308`), chèn `PKT_E2E_ACK` → xác nhận `pending_valid == 0`, `pdr_gen_count` giảm 1, UAV 0 tái bơm ngay ở bước kế tiếp (không bị khóa 10 s).
   - (b) Lấp đầy hàng đợi GCS bằng toàn `PKT_E2E_ACK` cho UAV 0 & 1, chèn `PKT_E2E_ACK` mới cho UAV 0 → xác nhận đẩy đúng `PKT_E2E_ACK` cũ nhất của UAV 0 (ưu tiên cùng `dst`) và gói mới vào hàng thành công (`res >= 0`).
   - (c) Đưa UAV 0 vào `ST_BACKOFF` với `active_slot == -1` và hàng đợi đầy chỉ có 1 `PKT_DATA` ở `p == 0`, chèn `PKT_E2E_ACK` → xác nhận head `PKT_DATA` không bị đuổi và `backoff_rem` giữ nguyên.
2. `test_w0_c02_c13_equal_tmin_order_invariant_and_exact_retry_count`:
   - Thiết lập đối xứng 2 UAV (`r=0` kết thúc TX tại `t_min`, `r=1` hết DIFS tại `t_min`) và hoán vị vai trò `(r=0 <-> r=1)` → kết quả truyền/va chạm phải **bất biến 100%** theo chỉ số radio.
   - Truyền 1 `PKT_DATA` với `gain[rx->tx] = 0` và `max_retx = 4` tới lúc drop → `stats_drop == 1` và `stats_retry == 3` (`max_retx - 1`).
3. `test_w0_c03_c22_neighbor82_half_duplex_st_tx_ack_and_304us_sinr`:
   - Trong Neighbor82, chạy tải nặng hai chiều UAV 0 ↔ GCS suốt 1 s → xác nhận `direct_ack_end == NEVER_US` luôn đúng, `tx_airtime <= 1_000_000 µs` trên mọi radio, và radio đang `ST_TX` không giải mã khung đến.
   - Gây nhiễu định chuẩn lên khung `ST_TX_ACK` (ngưỡng fail ở `TX_MAC_ACK_US`, pass giả ở thời lượng DATA) → xác nhận `_finish_tx_v67` từ chối ACK (`stats_mac_ack == 0`).

### Wave 1 Gate (`C04`, `C05`, `C06`, `C07`, `C08`, `C09`, `C16`, `C18`, `C19`)
4. `test_w1_c04_dsdv_direct_ack_schedules_listen_poll`:
   - Trong DSDV thuần, khi `direct_ack` bắt đầu lúc UAV 2 đang `ST_BACKOFF`, xác nhận `frozen[0, 2] == 0` ngay tại `t_start` và `source_listen_poll_due[0, 2] == t_start + 1`.
5. `test_w1_c05_c06_union_tx_listen_energy_and_dead_radio_zero_rf`:
   - Cho radio chết (`radio_alive = 0`) dù trước đó đang `ST_TX` → nhiễu đóng góp tại nút khác bằng `0.0` chính xác.
   - Trong DSDV có sidecar chồng lên main TX, kiểm tra `rx_lock_dur_us[e, u] == tx_union_us < total_us` và `listen_s == dt_s - tx_union_us * 1e-6`.
6. `test_w1_c07_c20_phy_reciprocity_and_manhattan_oob_parity`:
   - Dùng chính phản ví dụ Trọng tài (box `(500,500,20,20,75)`, `p_i=[439.05,502.05,71.85]`, `p_j=[504.70,466.70,76.90]`) → `gain[0, 0, 1] == gain[0, 1, 0]` tuyệt đối trên cả Warp và NumPy.
   - Đặt tọa độ `(-10.0, 15.0, 20.0)` gần ô blackout Manhattan `(0, 1)` → `compute_channel_gain_v67_np` khớp `compute_channel_gain_v67` (`gain > 0`).
7. `test_w1_c08_ewma_q8_decayed_fresh_evidence_uninflated`:
   - `aoi_ewma=True`: gửi `gen=10, pos_q8=2560` → `gcs_novel=1, gcs_max_gain=10`; sau đó gửi `gen=60, pos_q8=1536` → `gcs_novel=2`.
8. `test_w1_c09_c18_cuda_unlock_ack_inheritance_and_airtime_split`:
   - `GPUWorldV80Params(device='cuda:0', neighbor82_v377=True, source_dynamic_phy_v330=True, ...).validate()` vượt qua không lỗi; chạy parity CPU vs CUDA (nếu có GPU).
   - Với `tx_power_w=0.25, ack_power_w_v373=None, data_power_control=False, hello_power_control=False`, phát 1 DATA + 1 HELLO (không ACK) → `ack_us == 0`, năng lượng trừ đúng bằng `pa_dc_w * total_us * 1e-6`.
9. `test_w1_c16_mule_reclaim_62_of_62_and_seq_tie_rotation`:
   - `own=0, peer=63, k_entries=62` → `q_entries == 62`; `own=60, peer=30` → `15 peer + 47 own = 62`; 2 gói cùng 1 giây có `first_origin` khác nhau.
10. `test_w1_c19_neighbor82_sinr_no_blackout_tunneling`:
    - Khung `800 µs` có `790 µs` trong blackout (`gain=0`) và `10 µs` thoát blackout (`gain=g_los`) → `sig_avg == (10/800) * P * g_los`, khung không giải mã giả.

### Wave 2 Gate (`C10`, `C11`, `C12`, `C14`, `C15`, `C21`, `C23`)
11. `test_w2_c10_c11_c12_neighbor82_timers_zero_skew_and_cw_exclusive`:
    - Sau `reset()` Neighbor82: `dsdv_purge_due[:, n_radio:2*n_radio] == NEVER_US`, bước 1 s im lặng có `event_count == 0`.
    - Sau nhận HELLO82: `route_expiry - hello_rx_at_us == ROUTE_TTL_US` (0 µs lệch).
    - Mặc định `cw_inclusive_upper == 0` cho `neighbor82`/`dsdv`; 10.000 mẫu `_rand_slot_v67` nằm trọn trong `[0, cw_min - 1]`.
12. `test_w2_c14_c15_c21_c23_generalized_swarm_dsdv_purge_and_multichannel`:
    - `n_uav = 4` và `n_uav = 8`: `build_rf_positions_v323`, `mask_one_hop_v365`, `mask_recipient8_v341`, và `apply_ack_extra_energy_v373` (`tx_power_current=0.25`) chạy không out-of-bounds và `delta == 0`.
    - DSDV mode-2 chạy 30 s sau khi đứt tuyến: `dsdv_trigger_generated == 1`, `route_seq` lẻ cố định.
    - `source_multichannel=1`: radio nghe CH1 không cộng `rx_decoded_airtime_us` khi nút khác phát CH6 (`C21`), và `_sum_interf_v67` với `rx_lock_direct_ack=1` trên CH11 chỉ cộng nhiễu CH11 (`C23`).
