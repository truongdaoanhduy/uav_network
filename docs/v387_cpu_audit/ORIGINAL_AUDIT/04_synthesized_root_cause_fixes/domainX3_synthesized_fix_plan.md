# Kế Hoạch Sửa Lỗi Hợp Nhất (Dual-Fix Synthesized Remediation Plan) — V386 Domain X3 (Networking vs. UavNetSim)

- **Phạm vi:** **21 / 21 mục xác nhận** từ `domainX3_arbiter.md` (`18 CONSENSUS_ACCEPTED`: `X3-C01`..`X3-C18`; `3 ARBITER_CONFIRMED`: `X3-C19`..`X3-C21`; loại bỏ hoàn toàn `X3-R01` `ARBITER_REJECTED`).
- **Phân loại hành động:**
  - **17 `CODE_BUG`:** Vá tận gốc (root-cause fix), không band-aid, không fallback im lặng, tuân thủ nghiêm ngặt **`<= 500 LOC/file`**, an toàn luồng Warp CPU/CUDA và **0 thêm `wp.array` mới** vào `NetworkBuffersV67`.
  - **4 `RESEARCH_DESIGN`** (`X3-C10`, `X3-C11`, `X3-C14`, `X3-C18`): **Không tự ý phá vỡ baseline `UavNetSim-v1` parity**; chuẩn hóa bằng **Ablation Flag / Config Switch có kiểm soát** kèm ghi nhận rõ giả định mô hình hóa trong tài liệu/Limitations.
- **Nguồn đối chiếu (READ-ONLY):** `domainX3_arbiter.md`, `domainX3_fixA.md`, `domainX3_fixB.md`, mã nguồn V386 (`SOURCE/`) và `SOURCE/third_party/UavNetSim/` (commit `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`).

---

## 1. Bảng Phân Giải Xung Đột Fix A vs. Fix B & Phân Loại Hành Động (21/21)

| Mã lỗi | Mức độ / Wave | `Bug_Class` | Reachability | Đồng thuận / Xung đột giữa A & B | Quyết định hợp nhất tối ưu |
|---|---|---|---|---|---|
| `X3-C04` | CRIT / Wave 0 | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | Cùng tách file mới (`<= 500 LOC`), lọc `ack_origin_gen`/`_inflight_covers_v305` trong `pass_id`, reclaim `own` dư cho `peer`, xoay theo `next_seq`; B dùng công thức `peer_floor`/`own_limit`/`peer_limit` đối xứng chặt hơn | **Chọn B** (`inject_pack_v386.py` + `inject_v67.py` giảm từ 536 → ~440 LOC) |
| `X3-C01` | HIGH / Wave 0 | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | Cùng bỏ guard toàn cục & bảo vệ head slot tranh chấp (`ST_DIFS`/`ST_BACKOFF`/`frozen==1`); B thêm bảo vệ `q_expiry > now` và hỗ trợ đuổi `PKT_E2E_ACK` cũ nhất trên GCS; A đề xuất giữ ưu tiên cùng `dst` nếu muốn | **Chọn B** (`_protected_contending_slot_v386` + hỗ trợ GCS) tích hợp cùng `X3-C19` trên `mac_storage_v383.py` |
| `X3-C19` | MED / Wave 0* | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | A sửa nội tuyến trong `mac_storage_v383.py` (chỉ nhánh `pdr_cohort_v308_enabled`); B tách helper `pdr_cancel_admitted_v386` trong `pdr_v251.py` xử lý cả chế độ ring V308 lẫn bucket V67 | **Chọn B** (`pdr_cancel_admitted_v386`, không quên xóa cả `pdr_expiry_v308 = 0`) |
| `X3-C02` | HIGH / Wave 0 | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | Cùng chuẩn hóa đầu mút cho mọi `obstacle_model_id` (`0..4`); A so sánh theo tọa độ `(x,y,z)` từ điển (bất biến ngay cả khi hoán vị chỉ số `i <-> j`); B so sánh theo `i > j` | **Chọn A** (chuẩn hóa từ điển theo tọa độ cho cả Warp & NumPy oracle) |
| `X3-C03` | HIGH / Wave 0 | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | **Xung đột ABI:** A tái dùng `rx_lock_dur_us` cho `tx_union_us` ở mode-2 (**0 mảng mới**); B thêm `tx_union_airtime_us` vào `state_v67.py`/`layout_v67.py`; B bổ sung tham số rõ ràng cho `steady_full_step_reserve_j` & `funded_idle_baseline_v386` | **Kết hợp A + B**: dùng `rx_lock_dur_us` (A, Zero-ABI) + cập nhật `steady_full_step_reserve_j` & `funded_idle_baseline_v386` (B) |
| `X3-C05` | HIGH / Wave 0 | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | A dồn helper vào `event_finish_v383.py` giữ `events_v67.py ~475 LOC`; B tách sạch module mới `event_phases_v386.py` (~185 LOC) đưa `events_v67.py` xuống ~325 LOC với 4 pha rõ ràng | **Chọn B** (`event_phases_v386.py`, dư địa LOC an toàn, sạch sẽ) |
| `X3-C08` | HIGH / Wave 0 | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | Đồng thuận 100%: đặt `source_listen_poll_due` (`now + 1`) thay vì đóng băng ngay | **Hợp nhất A + B** (`event_queue_v383.py:305-317`, giữ nhánh `else` cho `route_mode != 2` của B) |
| `X3-C20` | HIGH / Wave 0 | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | **Xung đột bộ nhớ:** A mở rộng `rx_sig_energy` trong `layout_v67.py`; B tái dùng `rx_rf_exposure_v383` (0 đổi layout) và bỏ hẳn `_accumulate_rf_v383` trong Neighbor82 | **Chọn B** (0 đổi `layout_v67.py`, tiết kiệm vòng $O(N^3)$, bảo toàn UavNetSim cho `neighbor82_v377 == 0`) |
| `X3-C06` | HIGH / Wave 1 | `CODE_BUG` | `SHARED_CORE` | A đổi `ack_power_w_v373: float \| None = None` (`0.0` = kế thừa `tx_power_current`); B kiểm tra `ack_power_w_v373 != tx_power_w` (rủi ro nếu caller cố tình đặt `ack == tx` ở bước 0 rồi đổi `tx` ở bước sau) | **Chọn A** (`None` = kế thừa tự động, số thực tường minh = ghi đè cố định) |
| `X3-C07` | HIGH / Wave 1 | `CODE_BUG` | `SHARED_CORE` | Cùng thêm `radio_alive == 0` trong `source_overlap_v383.py`; B dọn luôn `state/deadline/direct_ack_end` cho radio chết ở đầu `events_v67.py` | **Chọn B** (phòng vệ kép ở cả `source_overlap_v383.py` và `events_v67.py`) |
| `X3-C12` | HIGH / Wave 1 | `CODE_BUG` | `SHARED_CORE` | Cùng mở điều kiện `new_info != 0` khi `aoi_ewma != 0`; B làm tròn `(raw_pos + raw_neg + 128) // 256` tốt hơn cắt cụt `>> 8` của A (tránh mất đơn vị lẻ Q8) | **Chọn B** (`mac_delivery_v383.py:181-203`) |
| `X3-C13` | HIGH / Wave 1* | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | Đồng thuận 100%: đưa `stats_retry += 1` vào nhánh `else:` (`ret < max_retx`) | **Hợp nhất A + B** (đặt ngay trong `event_phases_v386.py` ở Wave 0/1) |
| `X3-C21` | MED / Wave 1* | `CODE_BUG` | `SHARED_CORE` | B xử lý đầy đủ cả nhánh `hello_pending != 0 and retries == 0` và `dsdv_purge_due[rx + 2*n]` khớp 100% `_busy_v67` | **Chọn B** (tích hợp chung vào `source_overlap_v383.py` cùng `C03`/`C07`/`C20`) |
| `X3-C09` | MED / Wave 2 | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | B thêm guard `neighbor82_v377 == 0` tại `events_v67.py:212` ngoài `reset_v67.py:139` | **Chọn B** (`reset_v67.py` + `events_v67.py`) |
| `X3-C15` | MED / Wave 2 | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | A neo `hello_rx_at_us = t_end`; B neo `route_expiry = tx_stamp + ROUTE_TTL_US` giữ `hello_rx_at_us = t_start` | **Chọn B** (bảo toàn ý nghĩa mốc chụp pose TX `t_start`, đạt độ lệch 0 µs) |
| `X3-C16` | MED / Wave 2 | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | Đồng thuận tham số hóa `n_uav`, `n_radio`, `gcs_id`, `tx_power_current`; B giữ nguyên chữ ký `build_rf_positions_v323` bằng `logical_positions.shape[1] - 1` | **Hợp nhất A + B** (`one_hop_energy_ledger_v386.py`, `one_hop_world_v365.py`, `dest_v341.py`, `ack_power_v373.py`, `gcs_rf_v323.py`, `mission_v80.py`) |
| `X3-C17` | MED / Wave 2 | `CODE_BUG` | `LEGACY` | Đồng thuận 100%: dùng `finished_us`, bỏ gán lặp `q_expiry` & `next_pid += 1` thừa, sửa `locked_ch` trong `_sum_interf_v67` | **Hợp nhất A + B** (`event_finish_v383.py`, `mac_v67.py`) |
| `X3-C10` | MED / Wave 2 | **`RESEARCH_DESIGN`** | `ACTIVE_NEIGHBOR82` | Giữ mặc định sidecar ACK của `UavNetSim-v1`; thêm cờ ablation `neighbor82_half_duplex_ack: bool = False` (B hướng qua `ST_SIFS -> ST_TX_ACK` chuẩn hơn hoãn sidecar của A) | **Chọn B** (mặc định `False` bảo toàn `UavNetSim-v1`; bật `True` chạy half-duplex `ST_SIFS -> ST_TX_ACK`) |
| `X3-C11` | MED / Wave 2 | **`RESEARCH_DESIGN`** | `ACTIVE_NEIGHBOR82` | Giữ CPU parity guard mặc định (`False`); mở khóa qua config switch tường minh | **Hợp nhất A + B**: `allow_cuda_experimental_v386: bool = False` & `allow_dynamic_phy_neighbor82_v386: bool = False` |
| `X3-C14` | MED / Wave 2 | **`RESEARCH_DESIGN`** | `ACTIVE_NEIGHBOR82` | Giữ `cw_inclusive_upper: int = 1` ở `WarpCompressedRadioNetworkV67` (`0` ở preset `uavnetsim_a2a`); thêm switch tường minh ở `MissionParamsV80` | **Hợp nhất A + B** (`MissionParamsV80.cw_inclusive_upper: int = 0`, validate chặt `0`/`1`) |
| `X3-C18` | LOW / Wave 2 | **`RESEARCH_DESIGN`** | `LEGACY` | Giữ mặc định quirk `UavNetSim-v1` (0 phá DSDV parity); thêm cờ `dsdv_poison_once_v386: int = 0` khi cần ablation | **Hợp nhất A + B** (`SimDimsV67.dsdv_poison_once_v386`, mặc định `0`) |

---

## 2. Kiểm Toán Tuân Thủ `<= 500 LOC/file` & Zero-ABI

| Module | LOC V386 | LOC sau hợp nhất | Giới hạn `<= 500` | Thay đổi `NetworkBuffersV67` |
|---|---:|---:|:---:|:---:|
| `gpu/kernels/inject_v67.py` | **536** (vượt) | ~440 | **ĐẠT** (tách `inject_pack_v386.py`) | 0 |
| `gpu/kernels/inject_pack_v386.py` *(mới)* | 0 | ~120 | **ĐẠT** | 0 |
| `gpu/kernels/events_v67.py` | 483 | ~325 | **ĐẠT** (tách `event_phases_v386.py`) | 0 |
| `gpu/kernels/event_phases_v386.py` *(mới)* | 0 | ~185 | **ĐẠT** | 0 |
| `gpu/runtime_v67.py` | 434 | ~440 | **ĐẠT** | 0 |
| `gpu/kernels/event_queue_v383.py` | 418 | ~425 | **ĐẠT** | 0 |
| `gpu/mission_v80.py` | 403 | ~412 | **ĐẠT** | 0 |
| `gpu/kernels/routing_v312.py` | 323 | ~332 | **ĐẠT** | 0 |
| `gpu/kernels/mac_v67.py` | 315 | ~318 | **ĐẠT** | 0 |
| `gpu/kernels/event_finish_v383.py` | 300 | ~306 | **ĐẠT** | 0 |
| `gpu/kernels/phy_v67.py` | 291 | ~291 | **ĐẠT** | 0 |
| `gpu/kernels/reset_v67.py` | 291 | ~293 | **ĐẠT** | 0 |
| `gpu/kernels/mac_delivery_v383.py` | 261 | ~271 | **ĐẠT** | 0 |
| `gpu/kernels/mac_storage_v383.py` | 228 | ~265 | **ĐẠT** | 0 |
| `scripts/gpu/one_hop_world_v365.py` | 227 | ~230 | **ĐẠT** | 0 |
| `gpu/kernels/source_overlap_v383.py` | 154 | ~186 | **ĐẠT** | 0 |
| `mobility/rotary_energy.py` | 105 | ~113 | **ĐẠT** | 0 |
| `gpu/kernels/dest_v341.py` | 91 | ~96 | **ĐẠT** | 0 |
| `gpu/kernels/pdr_v251.py` | 79 | ~98 | **ĐẠT** | 0 |
| `scripts/gpu/one_hop_energy_ledger_v386.py` | 67 | ~72 | **ĐẠT** | 0 |
| `gpu/kernels/radio_energy_v383.py` | 61 | ~63 | **ĐẠT** | 0 |
| `gpu/kernels/ack_power_v373.py` | 41 | ~41 | **ĐẠT** | 0 |
| `gpu/kernels/gcs_rf_v323.py` | 19 | ~19 | **ĐẠT** | 0 |

---

## 3. WAVE 0 — `CODE_BUG` Active Neighbor82 Blockers (`X3-C04`, `X3-C01`, `X3-C19`, `X3-C02`, `X3-C03`, `X3-C05`, `X3-C08`, `X3-C20`)

### 3.1. `[X3-C04]` (`CRITICAL`) — Tách `inject_pack_v386.py`, bổ sung lọc `pass_id`, reclaim slot `own` dư & xoay tie-break theo `next_seq`

- **File tạo mới:** `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_pack_v386.py` (~120 LOC)
- **File sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py` (536 → ~440 LOC)

```python
# File mới: research/zhang_xue/src/zhang_xue/gpu/kernels/inject_pack_v386.py
"""Work-conserving top-k data-mule packer with exact pending filters and seq tie-break."""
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

    # Di chuyển _pack_pending_entry_v276 từ inject_v67.py sang đây để giảm LOC inject_v67.py <= 440.
    # Trong _pack_mule_tier_topk_v386(s, dims, e, u, dst, p_idx, cnt, tier, limit, rot):
    #   - Thay toàn bộ (int(s.now[e]) // 1000000) bằng rot = int(s.next_seq[e]).
    #   - Trong vòng lặp pass_id:
    #       if g < 0 or g <= int(s.ack_origin_gen[e, u, dst, org * dims.num_cells + cid]):
    #           continue
    #       if _inflight_covers_v305(s, dims, e, u, dst, org, cid, g) != 0:
    #           continue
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

### 3.2. `[X3-C01]` + `[X3-C19]` — Thay guard toàn cục bằng `_protected_contending_slot_v386`, hỗ trợ eviction trên GCS & hủy `pdr_seq_v308` mồ côi

- **File sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/pdr_v251.py` (79 → ~98 LOC) và `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py` (228 → ~265 LOC)

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/pdr_v251.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/pdr_v251.py
@@ -36,4 +36,24 @@
         s.pdr_seq[e, src, bucket] = seq
         s.pdr_expiry[e, src, bucket] = expiry
 
+    @wp.func
+    def pdr_cancel_admitted_v386(s: NetworkBuffersV67, e: int, src: int, seq: int, expiry: int):
+        """X3-C19: Xóa mục cohort khi DATA bị evict cục bộ khỏi hàng đợi nguồn."""
+        if seq <= 0:
+            return
+        if s.pdr_cohort_v308_enabled[e] != 0:
+            total = s.pdr_offer_idx[e, src]
+            count = wp.min(total, PDR_RING_V308)
+            for back in range(count):
+                slot = (total - 1 - back) & PDR_RING_MASK_V308
+                if s.pdr_seq_v308[e, src, slot] == seq and s.pdr_expiry_v308[e, src, slot] == expiry:
+                    s.pdr_seq_v308[e, src, slot] = 0
+                    s.pdr_expiry_v308[e, src, slot] = 0
+                    return
+            return
+        born = expiry - PKT_TTL_US
+        bucket = (born / PDR_BUCKET_US) % PDR_RING_V67
+        if s.pdr_seq[e, src, bucket] == seq and s.pdr_expiry[e, src, bucket] == expiry:
+            s.pdr_seq[e, src, bucket] = 0
+            s.pdr_expiry[e, src, bucket] = 0
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py
@@ -1,6 +1,7 @@
 from zhang_xue.gpu.state_v67 import (
     HAS_WARP, wp, NetworkBuffersV67, SimDimsV67,
-    NEVER_US, PKT_DATA, PKT_E2E_ACK, ST_DIFS, ST_BACKOFF, ST_SIFS,
+    NEVER_US, PKT_DATA, PKT_E2E_ACK, ST_DIFS, ST_BACKOFF,
 )
+from .pdr_v251 import pdr_cancel_admitted_v386
@@ -68,6 +69,25 @@
+    @wp.func
+    def _protected_contending_slot_v386(s: NetworkBuffersV67, dims: SimDimsV67, e: int, r: int) -> int:
+        if int(s.active_slot[e, r]) >= 0:
+            return int(s.active_slot[e, r])
+        st = int(s.state[e, r])
+        if not (st == ST_DIFS or st == ST_BACKOFF or (s.frozen[e, r] != wp.uint8(0) and s.backoff_rem[e, r] > 0)):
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
     @wp.func
     def _qpush_v67(...):
         cnt = int(s.q_count[e, r])
-        if (cnt >= dims.q_cap and ptype == PKT_E2E_ACK
-                and dims.neighbor82_v377 != 0
-                and int(s.state[e,r]) != ST_DIFS
-                and int(s.state[e,r]) != ST_BACKOFF
-                and int(s.state[e,r]) != ST_SIFS):
+        if cnt >= dims.q_cap and ptype == PKT_E2E_ACK and dims.neighbor82_v377 != 0:
+            protected_phys = _protected_contending_slot_v386(s, dims, e, r)
             victim_pos = int(-1)
             victim_phys = int(-1)
             for p in range(cnt-1, -1, -1):
                 ph = int(s.q_order[e, r, p])
                 if (s.q_used[e, r, ph] != wp.uint8(0)
                         and int(s.q_type[e, r, ph]) == PKT_DATA
-                        and ph != int(s.active_slot[e, r])):
+                        and ph != protected_phys):
                     victim_pos = p
                     victim_phys = ph
                     break
+            if victim_pos < 0 and r == dims.gcs_id:
+                for p in range(cnt):
+                    ph = int(s.q_order[e, r, p])
+                    if (s.q_used[e, r, ph] != wp.uint8(0)
+                            and int(s.q_type[e, r, ph]) == PKT_E2E_ACK
+                            and ph != protected_phys):
+                        victim_pos = p
+                        victim_phys = ph
+                        break
             if victim_pos >= 0:
                 if int(s.q_src[e,r,victim_phys]) == r:
                     evicted_seq=int(s.q_seq[e,r,victim_phys])
                     evicted_dst=int(s.q_dst[e,r,victim_phys])
+                    evicted_exp=int(s.q_expiry[e,r,victim_phys])
                     ...
+                    if dims.enable_pdr_v251 != 0 and evicted_dst == dims.gcs_id:
+                        pdr_cancel_admitted_v386(s, e, r, evicted_seq, evicted_exp)
```

---

### 3.3. `[X3-C02]` — Chuẩn hóa đầu mút đối xứng cho mọi `obstacle_model_id` (`0..4`) trong `phy_v67.py`

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
@@ -196,9 +196,9 @@
             ax,ay,az=float(xi),float(yi),float(zi)
             bx1,by1,bz1=float(xj),float(yj),float(zj)
-            if obstacle_model_id == 3 and i > j:
+            if (xj < xi) or (xj == xi and yj < yi) or (xj == xi and yj == yi and zj < zi):
                 ax,ay,az=float(xj),float(yj),float(zj)
                 bx1,by1,bz1=float(xi),float(yi),float(zi)
@@ -213,11 +213,11 @@
                 if bh < 0.0:
-                    if _segment_hits_rect3d_height_v251(xi,yi,zi,xj,yj,zj,bx,by,br,-bh,_rectangle_height_v251(buildings,e*b_stride+b))!=0:
+                    if _segment_hits_rect3d_height_v251(ax,ay,az,bx1,by1,bz1,bx,by,br,-bh,_rectangle_height_v251(buildings,e*b_stride+b))!=0:
...
-                fx, fy = xi - bx, yi - by
+                fx, fy = ax - bx, ay - by
                 if a < 1.0e-9:
-                    if fx * fx + fy * fy <= br * br and wp.min(zi, zj) <= bh and wp.max(zi, zj) >= 0.0:
+                    if fx * fx + fy * fy <= br * br and wp.min(az, bz1) <= bh and wp.max(az, bz1) >= 0.0:
...
-                    z_lo, z_hi = zi + t_lo * dz, zi + t_hi * dz
+                    z_lo, z_hi = az + t_lo * dz, az + t_hi * dz
```

---

### 3.4. `[X3-C03]` + `[X3-C07]` + `[X3-C20]` + `[X3-C21]` — Tích hợp hợp nhất Zero-ABI trên `source_overlap_v383.py`, `radio_energy_v383.py`, `rotary_energy.py` & `one_hop_energy_ledger_v386.py`

- **Quyết định Zero-ABI (`C03` + `C20`):** Tái dùng `s.rx_lock_dur_us[e, rx]` cho `tx_union_us` ở `route_mode == 2` (`C03`, 0 thêm trường trong `NetworkBuffersV67`), và tái dùng `s.rx_rf_exposure_v383[e, idx]` cho tích phân tín hiệu tức thời ở `neighbor82_v377 != 0` (`C20`, 0 đổi `layout_v67.py`). Kết hợp với `C07` (bỏ qua `radio_alive == 0` và dọn radio chết ở đầu `events_v67.py`) và `C21` (lọc `busy_rf_w` theo đúng `tuned_ch` của `rx`).

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
@@ -1,6 +1,6 @@
 from zhang_xue.gpu.state_v67 import (HAS_WARP, wp, NetworkBuffersV67, SimDimsV67,
-    SOURCE_PHY_ACK_CAP, NEVER_US, ST_TX, ST_TX_ACK, SOURCE_CH_0, SOURCE_CH_1, SOURCE_CH_2, UAVNETSIM_CCA_W)
+    SOURCE_PHY_ACK_CAP, DSDV_CTRL_CAP, NEVER_US, ST_TX, ST_TX_ACK, SOURCE_CH_0, SOURCE_CH_1, SOURCE_CH_2, UAVNETSIM_CCA_W)
@@ -15,12 +15,16 @@
         for target in range(n):
+            if s.radio_alive[e, target] == wp.uint8(0):
+                continue
...
                 for other in range(n):
+                    if s.radio_alive[e, other] == wp.uint8(0):
+                        continue  # X3-C07
@@ -61,7 +65,8 @@
-        _accumulate_rf_v383(s,dims,e,frame_dt,tx_p)
+        if dims.neighbor82_v377 == 0:  # X3-C20: UavNetSim decode-time parity chỉ dùng cho DSDV
+            _accumulate_rf_v383(s,dims,e,frame_dt,tx_p)
         for rx in range(n):
             if s.radio_alive[e,rx] == wp.uint8(0):
                 continue
@@ -71,6 +76,8 @@
             for other in range(n):
+                if s.radio_alive[e, other] == wp.uint8(0):
+                    continue  # X3-C07
@@ -95,12 +102,26 @@
                         elif ch == SOURCE_CH_2:
                             p_ch11+=rx_ack
+            if rx_txing:
+                s.rx_lock_dur_us[e, rx] = s.rx_lock_dur_us[e, rx] + dt  # X3-C03 (Zero-ABI)
             if dims.radio_listen_energy != 0 and not rx_txing:
-                busy_rf_w = (p_ch1 + p_ch6 + p_ch11 if dims.source_multichannel == 0
-                             else wp.max(p_ch1, wp.max(p_ch6, p_ch11)))
+                if dims.source_multichannel == 0:
+                    busy_rf_w = p_ch1 + p_ch6 + p_ch11
+                else:
+                    tuned_ch = int(s.dsdv_purge_due[e, rx + 2 * n])  # X3-C21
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
-                if target == rx:
+                if target == rx or s.radio_alive[e, target] == wp.uint8(0):
                     continue
@@ -112,6 +133,8 @@
                         idx=n+2*target*n+rx
                         s.rx_interf_energy[e,idx]+=interference*frame_dt
+                        if dims.neighbor82_v377 != 0:
+                            s.rx_rf_exposure_v383[e, idx] += desired_power * frame_dt
@@ -143,6 +166,12 @@
         n=dims.n_radio
         frame=2*tx+kind if kind<=1 else 2*n+(kind-2)*n+tx
+        dur_f = float(wp.max(1, duration))
+        if dims.neighbor82_v377 != 0:  # X3-C20
+            idx = n + frame * n + rx
+            return (s.rx_rf_exposure_v383[e, idx] / dur_f) / (noise_w + s.rx_interf_energy[e, idx] / dur_f)
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
@@ -38,6 +38,7 @@
     if dims.radio_listen_energy!=0:
-        listen_s=wp.max(0.0,dt_s-float(total_us)*1.e-6)
+        tx_wall_us = net.rx_lock_dur_us[e, u] if dims.route_mode == 2 else total_us
+        listen_s=wp.max(0.0,dt_s-float(tx_wall_us)*1.e-6)
```

*(Kèm trong `rotary_energy.py:45-53` thêm `listen_power_max_w: float = 0.0, ack_sidecar_extra_j: float = 0.0` cho `steady_full_step_reserve_j` và cập nhật `one_hop_energy_ledger_v386.py:63` dùng `rx_lock_dur_us` khi `route_mode == 2`.)*

---

### 3.5. `[X3-C05]` + `[X3-C13]` + `[X3-C08]` — Tách `event_phases_v386.py` 4 pha hàng rào tại `t_min` & poll lắng nghe `1 µs` cho direct ACK

- **File tạo mới:** `research/zhang_xue/src/zhang_xue/gpu/kernels/event_phases_v386.py` (~185 LOC):
  1. `_phase1_finishes_v386`: `_finish_tx_v67` + `_v316_finish_source_direct_ack`.
  2. `_phase2_timers_and_polls_v386`: `source_listen_poll_due`, `dsdv_purge_due` / `waiting_poll` (với guard `dims.neighbor82_v377 == 0` của `X3-C09`), `hello_due`, và timeout `ST_WAIT_ACK` / `wait_ack_deadline` (đưa `wp.atomic_add(s.stats_retry, e, 1)` vào nhánh `else:` cho `X3-C13`).
  3. `_phase3_starts_v386`: dùng `ready_mask = _prepare_starts_v93(...)` chạy `_start_v67` và `_v316_start_source_direct_ack`.
  4. `_phase4_arm_idle_v386`: `_arm_idle_v67` cho toàn bộ radio `ST_IDLE`.
- **File sửa:** `events_v67.py` (483 → ~325 LOC, đồng thời xóa `s.rx_lock_dur_us[e, r] = 0` và dọn radio chết ở đầu `_step_v67_lane`) và `event_queue_v383.py:305-317` (`X3-C08`):

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py
@@ -305,14 +305,21 @@
         for listener in range(dims.n_radio):
             if listener == tx or s.radio_alive[e, listener] == wp.uint8(0):
                 continue
             rst = int(s.state[e, listener])
             if (rst == ST_DIFS or rst == ST_BACKOFF) and _busy_v67(s, dims, e, listener, tx_p, cca_th) != 0:
-                if rst == ST_BACKOFF:
-                    rem = s.deadline[e, listener] - s.now[e]
-                    s.backoff_rem[e, listener] = rem if rem > 0 else 0
-                    s.frozen[e, listener] = wp.uint8(1)
-                s.state[e, listener] = wp.int8(ST_IDLE)
-                s.deadline[e, listener] = NEVER_US
+                if dims.route_mode == 2:
+                    due = s.now[e] + 1
+                    if s.source_listen_poll_due[e, listener] == NEVER_US or due < s.source_listen_poll_due[e, listener]:
+                        s.source_listen_poll_due[e, listener] = due
+                else:
+                    if rst == ST_BACKOFF:
+                        rem = s.deadline[e, listener] - s.now[e]
+                        s.backoff_rem[e, listener] = rem if rem > 0 else 0
+                        s.frozen[e, listener] = wp.uint8(1)
+                    s.state[e, listener] = wp.int8(ST_IDLE)
+                    s.deadline[e, listener] = NEVER_US
```

---

## 4. WAVE 1 — `CODE_BUG` Shared Core & Metrics (`X3-C06`, `X3-C12`; cùng `X3-C07`, `X3-C13`, `X3-C21`)

*(Lưu ý: `X3-C07` và `X3-C21` đã được tích hợp trực tiếp vào `source_overlap_v383.py` cùng Wave 0 để sửa 1 lần không xung đột; `X3-C13` nằm trong `_phase2_timers_and_polls_v386` của `event_phases_v386.py`.)*

### 4.1. `[X3-C06]` (`HIGH`, `CODE_BUG`) — Khôi phục kế thừa `ack_tx_w_v383` trong `mission_v80.py`

- **Quyết định:** Chọn **Fix A** (`ack_power_w_v373: float | None = None`), đặt `dims.ack_tx_power_w = 0.0` khi là `None` để `ack_tx_w_v383` luôn kế thừa `tx_power_current` ngay cả khi thay đổi `tx_power_w` động giữa các bước.

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
@@ -65,12 +65,12 @@
-        if (type(self.ack_power_w_v373) not in (float,int) or
-            not math.isfinite(self.ack_power_w_v373) or
-            not 0.025 <= self.ack_power_w_v373 <= 0.5):
-            raise ValueError('V373 ack_power_w_v373 must be in [0.025,0.5] W')
-        if self.ack_power_w_v373 != 0.1 and (
+        if self.ack_power_w_v373 is not None and (
+            type(self.ack_power_w_v373) not in (float,int) or
+            not math.isfinite(self.ack_power_w_v373) or
+            not 0.025 <= self.ack_power_w_v373 <= 0.5):
+            raise ValueError('V373 ack_power_w_v373 must be None or in [0.025,0.5] W')
+        if self.ack_power_w_v373 is not None and self.ack_power_w_v373 != self.tx_power_w and (
             not self.hello_power_control_v337 or
             not self.data_power_control_v343 or ...):
@@ -131,3 +131,5 @@
-        self.network.dims.ack_tx_power_w = float(params.ack_power_w_v373)
+        self.network.dims.ack_tx_power_w = (
+            0.0 if params.ack_power_w_v373 is None else float(params.ack_power_w_v373)
+        )
```

---

### 4.2. `[X3-C12]` (`HIGH`, `CODE_BUG`) — Xử lý suy giảm EWMA Q8 và giải lượng tử hóa `/256` trong `mac_delivery_v383.py`

- **Quyết định:** Chọn **Fix B** — chấp nhận mọi `new_info != 0` khi `dims.aoi_ewma != 0` (không đòi hỏi đơn điệu tăng `np_v > old_pos`) và làm tròn `(raw_pos + raw_neg + 128) // 256` (tránh sai lệch cắt cụt `>> 8`).

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py
@@ -180,5 +180,6 @@
-                if new_info != 0 and (int(np_v) > old_pos or int(nn_v) > old_neg):
+                novel_ok = (new_info != 0) if dims.aoi_ewma != 0 else (
+                    new_info != 0 and (int(np_v) > old_pos or int(nn_v) > old_neg)
+                )
+                if novel_ok:
@@ -194,5 +195,9 @@
-                    gain_pos = wp.max(0, int(np_v) - prev_pmax)
-                    gain_neg = wp.max(0, int(nn_v) - prev_nmax)
-                    gain_counts = gain_pos + gain_neg
+                    raw_pos = wp.max(0, int(np_v) - prev_pmax)
+                    raw_neg = wp.max(0, int(nn_v) - prev_nmax)
+                    if dims.aoi_ewma != 0:
+                        gain_counts = (raw_pos + raw_neg + 128) // 256
+                    else:
+                        gain_counts = raw_pos + raw_neg
```

---

## 5. WAVE 2 — `CODE_BUG` Medium/Legacy (`X3-C09`, `X3-C15`, `X3-C16`, `X3-C17`) & 4 `RESEARCH_DESIGN` Switches (`X3-C10`, `X3-C11`, `X3-C14`, `X3-C18`)

### 5.1. Nhóm `CODE_BUG` Wave 2

1. **`[X3-C09]` (`reset_v67.py:139`, `events_v67.py:214`):** Tắt `DSDV_WAITING_POLL_US = 600_000` khi `dims.neighbor82_v377 != 0`:
   - `s.dsdv_purge_due[e, r + dims.n_radio] = DSDV_WAITING_POLL_US if (dims.route_mode == 2 and dims.neighbor82_v377 == 0) else NEVER_US`.
   - Thêm `if dims.route_mode == 2 and dims.neighbor82_v377 == 0:` ở vòng quét `t_min` trong `events_v67.py`.
2. **`[X3-C15]` (`routing_v312.py:288-295`):** Chọn **Fix B** — neo `tx_stamp = s.hello_active_at_us[e, tx]` (khi `enable_peer_telemetry != 0 and >= 0`, ngược lại `s.now[e]`), đặt `s.route_expiry[e, rx, tx] = tx_stamp + ROUTE_TTL_US` và `s.hello_rx_at_us[e, rx, tx] = tx_stamp` (0 µs lệch pha, giữ nguyên mốc chụp pose TX).
3. **`[X3-C16]` (5 file + `one_hop_energy_ledger_v386.py`):**
   - `scripts/gpu/one_hop_energy_ledger_v386.py:15-27, 62-64`: thay `[:, :6]` bằng `[:, :int(world.num_uavs)]` và dùng `rx_lock_dur_us` cho `idle_exposure` khi `route_mode == 2`.
   - `ack_power_v373.py:34`: `delta = (ack_rf_w - net.tx_power_current[e]) * 5.0e-6 * float(ack_us)`.
   - `gcs_rf_v323.py:18`: `if r == logical_positions.shape[1] - 1:` (không đổi chữ ký).
   - `one_hop_world_v365.py:71,73`, `dest_v341.py:36,43,57,60,78`, `mission_v80.py:140-359`: thay `6`/`7` bằng `d.n_uav`/`d.gcs_id`/`self.num_uavs`/`self.radio_n`.
4. **`[X3-C17]` (`event_finish_v383.py:108,164,237-241`, `mac_v67.py:47-66`):**
   - Dùng `finished_us` trong `_source_frame_sinr_v319` cho cả nhánh `ST_TX_ACK` lẫn `ST_TX`.
   - Xóa dòng gán trùng `q_expiry`, chỉ tăng `next_pid` khi `not (dims.route_mode == 2 and ptype == PKT_DATA)`.
   - Trong `_sum_interf_v67`, dùng `locked_ch = int(s.dsdv_purge_due[e, excl + (3 if s.rx_lock_direct_ack[e, rx] != wp.uint8(0) else 2) * dims.n_radio])`.

### 5.2. Nhóm `RESEARCH_DESIGN` — Ablation Flags / Config Switches Có Kiểm Soát (4 mục)

Không tự ý thay đổi hành vi mặc định đang bảo toàn `UavNetSim-v1` parity; toàn bộ 4 mục được chuẩn hóa thành công tắc tường minh trong `SimDimsV67` / `MissionParamsV80` / `GPUWorldV80Params`:

| Mã | Tham số / Cờ cấu hình | Mặc định (Parity / Guard) | Khi bật Ablation (`True` / `1`) | Ghi nhận Limitations & Vị trí |
|---|---|---|---|---|
| `X3-C10` | `neighbor82_half_duplex_ack: bool = False` (`SimDimsV67`) | `False` (`0`): giữ sidecar PHY ACK của `UavNetSim-v1` | Chặn nhận khi `state in (ST_TX, ST_TX_ACK)` & định tuyến hop ACK qua `ST_SIFS -> ST_TX_ACK` (`event_finish_v383.py:152,257`) | Ghi rõ giả định full-duplex sidecar trong mục Limitations (`runtime_v67.py`, `event_finish_v383.py`) |
| `X3-C11` | `allow_cuda_experimental_v386: bool = False`, `allow_dynamic_phy_neighbor82_v386: bool = False` | `False`: giữ CPU-only parity guard | Mở khóa `device='cuda:...'` và `source_dynamic_phy_v330` cho Neighbor82 + Power/Listen (`mission_v80.py:48-102`) | Bảo toàn kỷ luật kiểm định CPU parity trước khi chạy scale CUDA (`mission_v80.py`) |
| `X3-C14` | `MissionParamsV80.cw_inclusive_upper: int = 0` (`WarpCompressedRadioNetworkV67` giữ `1`) | Base class `1` (`[0, CW]`); `uavnetsim_a2a` / `MissionParamsV80` đặt `0` (`[0, CW-1]`) | Cho phép chuyển đổi tường minh `0` vs `1` kèm validate chặt `in (0, 1)` và ghi vào metadata | Không làm gãy test IEEE 802.11 legacy (`runtime_v67.py`, `mission_v80.py`) |
| `X3-C18` | `dsdv_poison_once_v386: int = 0` (`SimDimsV67`) | `0`: giữ quirk `UavNetSim-v1` purge lặp mỗi 2 s | Bỏ qua `route_dist >= 127` và đặt `route_expiry = NEVER_US`, `dsdv_last_nh = -1` trong `_v315_purge_dsdv` | Chỉ ảnh hưởng DSDV legacy, không chạy trong Neighbor82 (`routing_v312.py:120-149`) |

---

## 6. Ma Trận Non-Mocked Regression Tests (`pytest` trên Kernel Warp Thật)

Tất cả các bài test thực thi trực tiếp kernel Warp (`compute_channel_gain_v67`, `step_v67`, `debit_actual_radio_v383`, `inject_v67`, `_deliver_data_v67`) mà **không dùng mock giả tạo**:

| Wave | Test Function (`tests/test_v386_domain_x3_regression.py`) | Mã bao phủ | Kịch bản kiểm chứng & Điều kiện Pass (Fail trên V386) |
|---|---|---|---|
| **Wave 0** | `test_w0_x3_c04_topk_filters_reclaim_62_and_seq_rotation` | `X3-C04` | `acked=63 (gen=50), pending_peer=63 (gen=10), own=0` → `q_entries == 62`, 0 ô ACK lọt vào gói; 2 gói cùng 1 s có `first_origin` xoay theo `next_seq` |
| **Wave 0** | `test_w0_x3_c01_c19_eviction_during_backoff_gcs_and_pdr_cancel` | `X3-C01`, `X3-C19` | (1) `ST_BACKOFF` (`q_cap=4`) evict tail DATA, giữ nguyên `pos=0`; (2) `frozen=1, q_cap=1` không evict `pos=0`; (3) GCS toàn `E2E_ACK` evict gói cũ nhất; (4) `reset()` trong `<10s` có `v313_censored_unreceived_at_reset == 0` |
| **Wave 0** | `test_w0_x3_c02_reciprocity_fp32_all_obstacle_modes` | `X3-C02` | Phản ví dụ box `(500,500,20,-20,75)`, `p_i=(468.735382,516.205750,72.086792)`, `p_j=(491.463837,479.375305,77.964729)` với `obstacle_model_id in (0,1,2,3,4)` → `gain[0,i,j] == gain[0,j,i]` bit-for-bit |
| **Wave 0** | `test_w0_x3_c03_union_tx_listen_energy_and_reserve` | `X3-C03` | `ST_TX=600ms` trùng `direct_ack=500ms` trong `dt_s=1.0`, `idle_w=0.2` → `rx_lock_dur_us == 600_000`, `radio_listen_energy_j == 0.08 J` (`±1e-6`); `steady_full_step_reserve_j` bao gồm cả listen + sidecar |
| **Wave 0** | `test_w0_x3_c05_c08_barrier_permutation_and_1us_poll` | `X3-C05`, `X3-C08` | Hoán vị chỉ số radio `0 <-> 2` tại cùng `t_min` cho kết quả MAC bất biến 100%; direct ACK tại `t_min` đặt `source_listen_poll_due == t_min + 1` thay vì đóng băng tức thì |
| **Wave 0** | `test_w0_x3_c20_neighbor82_sinr_no_blackout_tunneling` | `X3-C20` | Khung `800 µs` (`790 µs` `gain=0`, `10 µs` `gain=g_los`) → `sig_avg == (10/800) * P * g_los`, giải mã thất bại |
| **Wave 1** | `test_w1_x3_c06_ack_power_inherits_dynamic_tx_power` | `X3-C06` | `MissionParamsV80(tx_power_w=0.25)` (mặc định `ack_power_w_v373=None`) → `dims.ack_tx_power_w == 0.0`, `ack_tx_w_v383(dims, 0.4) == 0.4` |
| **Wave 1** | `test_w1_x3_c07_dead_radio_zero_rf_and_cca` | `X3-C07` | Radio 1 `ST_TX` rồi `radio_alive=0` (giữ `gain > 0`) → `rx_decoded_airtime_us[0,0] == 0` và `rx_interf_energy.sum() == 0.0` |
| **Wave 1** | `test_w1_x3_c12_aoi_ewma_q8_decayed_novel_and_uninflated` | `X3-C12` | `aoi_ewma=1`: `gen=1, pos_q8=512` → `gcs_novel=1, gcs_max_gain=2`; sau đó `gen=2, pos_q8=256` (suy giảm) → `gcs_novel=2` |
| **Wave 1** | `test_w1_x3_c13_stats_retry_excludes_final_drop` | `X3-C13` | `gain=0, max_retx=4` → `stats_drop == 1` và `stats_retry == 3` |
| **Wave 1** | `test_w1_x3_c21_multichannel_listen_ignores_orthogonal` | `X3-C21` | `source_multichannel=1, radio_listen_energy=1`: radio 2 nghe CH1, `0->1` phát CH11 → `rx_decoded_airtime_us[0,2] == 0` |
| **Wave 2** | `test_w2_x3_c09_c15_c16_c17_timers_ttl_swarm_and_legacy` | `C09`, `C15`, `C16`, `C17` | (1) Neighbor82 1 s im lặng → `event_count == 0`; (2) `route_expiry == hello_rx_at_us + ROUTE_TTL_US`; (3) `num_uavs=8, tx_power_w=0.25` chạy `decompose_step_energy_v386`, `mask_one_hop_v365`, `apply_ack_extra_energy_v373` không lệch shape/`delta==0`; (4) Legacy `ST_TX_ACK` chia đúng `120 µs` & `_sum_interf_v67` đọc đúng CH11 khi `rx_lock_direct_ack=1` |
| **Wave 2** | `test_w2_x3_research_design_switches` | `C10`, `C11`, `C14`, `C18` | Kiểm tra cả 2 trạng thái `False`/`0` (mặc định `UavNetSim-v1`/guard) và `True`/`1` (ablation half-duplex `ST_TX_ACK`, CUDA/V330 unlock, `CW` range `[0,14]` vs `[0,15]`, `dsdv_poison_once`) |
