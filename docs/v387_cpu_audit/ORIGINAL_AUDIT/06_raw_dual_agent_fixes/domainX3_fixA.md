# BẢN THIẾT KẾ SỬA LỖI GỐC ĐỘC LẬP — PHASE 3 FIX ARCHITECT A — V386 DOMAIN X3 (NETWORKING VS UAVNETSIM)

- **Vai trò:** Independent Fix Architect A (Phase 3 — V386 Domain X3).
- **Nguồn sự thật duy nhất (Arbiter Report):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v386_arbiter_reports/domainX3_arbiter.md`
- **Mã nguồn V386 (CHỈ ĐỌC, không sửa):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v386/V386_FULL_SOURCE_99_ISSUE_CPU_EVIDENCE_20261210/SOURCE`
- **Tham chiếu chuẩn:** `SOURCE/third_party/UavNetSim` (pinned SHA `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`) & IEEE 802.11 DCF.
- **Phạm vi xử lý:** **21 / 21 mục xác nhận** (`18 CONSENSUS_ACCEPTED` `X3-C01`..`X3-C18` + `3 ARBITER_CONFIRMED` `X3-C19`..`X3-C21`). Bỏ qua hoàn toàn `X3-R01` (`ARBITER_REJECTED`).
- **Phân tách rạch ròi:**
  - **17 `CODE_BUG`:** Thiết kế bản vá tận gốc (root-cause patch) bằng Python/Warp, không band-aid, không fallback im lặng, giữ ngân sách **`<= 500 LOC/file`** và không cấp phát động trong kernel Warp.
  - **4 `RESEARCH_DESIGN`** (`X3-C10`, `X3-C11`, `X3-C14`, `X3-C18`): **Không tự ý thay đổi mô hình mặc định**, thay vào đó đề xuất **Ablation Flag / Config Switch có kiểm soát** kèm ghi chú Limitations cho bài báo.

---

## Bảng Tổng Hợp Kế Hoạch Sửa Lỗi & Phân Loại V386 Domain X3 (21/21)

| Mã lỗi | Mức độ | Phân loại (`Bug_Class`) | Reachability | Trạng thái V386 | Hướng xử lý Kiến trúc A |
|---|---|---|---|---|---|
| `X3-C01` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V386` | Thay guard toàn radio bằng bảo vệ đúng slot đầu hàng đang tranh chấp (`ST_DIFS`/`ST_BACKOFF`/`ST_SIFS`/`frozen==1`); hỗ trợ GCS `PKT_E2E_ACK` không tự chặn chính mình |
| `X3-C02` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V386` | Chuẩn hóa đầu mút đối xứng `(ax,ay,az) <= (bx1,by1,bz1)` cho mọi `obstacle_model_id` (`0,1,2,3,4`) |
| `X3-C03` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386` | Tính `tx_union_us` thực tế trong `_source_overlap_energy_v384`, dùng `dt_s - tx_union_s` cho `listen_s`, cập nhật `steady_full_step_reserve_j` |
| `X3-C04` | CRITICAL | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386` | Tách `inject_mule_v386.py` (`<=500 LOC`); thêm filter `ack_origin_gen` + `_inflight_covers_v305` trong `pass_id`; reclaim `own` dư cho `peer`; xoay tie-break theo `next_seq` |
| `X3-C05` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386` | Tách hàng rào 4 pha đồng bộ tại `t_min` trong `_step_v67_lane` để xóa bỏ thiên lệch theo chỉ số radio |
| `X3-C06` | HIGH | `CODE_BUG` | `SHARED_CORE` | `PARTIAL_FIX_V386` | Để `ack_power_w_v373: float | None = None` (mặc định `0.0` = kế thừa `tx_power_current`) |
| `X3-C07` | HIGH | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V386` | Thêm `if s.radio_alive[e, other] == wp.uint8(0): continue` ở cả `_accumulate_rf_v383` và `_source_overlap_energy_v384` |
| `X3-C08` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386` | Hẹn `source_listen_poll_due` (`1 µs` / `slot_us`) trong `_v316_start_source_direct_ack` thay vì freeze tức thời |
| `X3-C09` | MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386` | Đặt `dsdv_purge_due[e, r + n_radio] = NEVER_US` khi `neighbor82_v377 != 0` |
| `X3-C10` | MEDIUM | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386` | Giữ mặc định `UavNetSim-v1` parity; đề xuất ablation flag `strict_half_duplex_ack_v386: bool = False` |
| `X3-C11` | MEDIUM | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386` | Giữ CPU parity guard mặc định; đề xuất config switch `allow_cuda_ablation_v386: bool = False` & `dynamic_phy_substep_v386` |
| `X3-C12` | HIGH | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V386` | Tách nhánh `aoi_ewma != 0` khỏi phép so sánh đơn điệu `old_pos`/`old_neg` và quy đổi delta Q8 về đơn vị chuẩn |
| `X3-C13` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386` | Chỉ tăng `stats_retry` khi `ret < dims.max_retx` (không cộng ở lần drop cuối) |
| `X3-C14` | MEDIUM | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386` | Giữ `cw_inclusive_upper: int = 1` ở base class (chuẩn 802.11) + `0` ở `uavnetsim_a2a`; đồng bộ tài liệu & ablation switch rõ ràng |
| `X3-C15` | MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386` | Thống nhất `hello_rx_at_us` và `route_expiry` cùng mốc `t_end` (lúc giải mã HELLO xong) |
| `X3-C16` | MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `NEW_IN_V386` | Tham số hóa `n_uav = dims.n_uav`, `n_radio = dims.n_radio`, `gcs_id = dims.gcs_id`, `net.tx_power_current[e]` |
| `X3-C17` | MEDIUM | `CODE_BUG` | `LEGACY` | `UNFIXED_IN_V386` | Dùng `finished_us` trong `event_finish_v383.py:108`, xóa gán lặp `q_expiry`, không tăng `next_pid` khi reuse `q_pid`, sửa `_sum_interf_v67` đọc kênh ACK |
| `X3-C18` | LOW | `RESEARCH_DESIGN` | `LEGACY` | `UNFIXED_IN_V386` | Giữ mặc định `UavNetSim-v1` DSDV purge quirk; đề xuất switch `dsdv_poison_once_v386: bool = False` |
| `X3-C19` | MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V386` | Xóa `pdr_seq_v308` / `pdr_expiry_v308` tương ứng của gói DATA bị evict khỏi hàng đợi |
| `X3-C20` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386` | Tích hợp `rx_sig_energy` theo từng đoạn thời gian vào mở rộng cùng layout `rx_sig_energy` và dùng tích phân cho `neighbor82_v377 != 0` |
| `X3-C21` | MEDIUM | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V386` | Lọc `busy_rf_w` theo đúng kênh lắng nghe của `rx` khi `source_multichannel != 0` |

---

## PHẦN 1: CHI TIẾT BẢN VÁ `CODE_BUG` & ĐỀ XUẤT `RESEARCH_DESIGN` (`X3-C01` .. `X3-C11`)

### `[X3-C01]` [HIGH] [`CODE_BUG`] [`ACTIVE_NEIGHBOR82`] (`PARTIAL_FIX_V386`)
**Guard toàn cục `state != ST_DIFS/ST_BACKOFF/ST_SIFS` trong `_qpush_v67` chặn oan eviction khi nghẽn, vẫn để lọt `frozen == 1` và vô tác dụng trên GCS**

- **Nguyên nhân gốc (Root Cause):**
  1. Tại `mac_storage_v383.py:78-82`, tác giả V386 thêm điều kiện toàn radio `state != ST_DIFS and state != ST_BACKOFF and state != ST_SIFS`. Dưới tải nghẽn, radio hầu như luôn ở một trong 3 trạng thái này để phục vụ gói ở `pos == 0`, khiến nhánh ưu tiên `PKT_E2E_ACK` bị vô hiệu hóa hoàn toàn dù các gói ở `pos > 0` hoàn toàn an toàn để evict.
  2. Ngược lại, khi `state == ST_IDLE` nhưng `frozen == 1` và `backoff_rem > 0` (`active_slot == -1`), gói DATA đầu hàng đang nắm giữ `backoff_rem` vẫn có thể bị đẩy đi mà không reset `frozen`/`backoff_rem`, làm `PKT_E2E_ACK` kế thừa bất hợp pháp `backoff_rem` cũ.
  3. Tại dòng `93`, điều kiện `int(s.q_type[e, r, ph]) == PKT_DATA` làm GCS (`r == dims.gcs_id`) nếu chỉ giữ E2E ACK hay cần bảo vệ slot đầu hàng cũng không xử lý đồng nhất; bản chất là chỉ được evict gói `PKT_DATA` ở vị trí mới nhất sao cho `ph != active_slot` và `ph != head_contending` (slot đầu tiên có `q_expiry[e, r, ph + dims.q_cap] == 0` khi radio đang tranh chấp kênh hoặc bị `frozen == 1`).
- **Vị trí sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:78-120` (228 LOC).
- **Bản vá cụ thể (`CODE_BUG`):**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py
@@ -75,25 +75,30 @@
         vis: wp.uint32, hops: int, ent: int,
     ) -> int:
         cnt = int(s.q_count[e, r])
-        if (cnt >= dims.q_cap and ptype == PKT_E2E_ACK
-                and dims.neighbor82_v377 != 0
-                and int(s.state[e,r]) != ST_DIFS
-                and int(s.state[e,r]) != ST_BACKOFF
-                and int(s.state[e,r]) != ST_SIFS):
+        if cnt >= dims.q_cap and ptype == PKT_E2E_ACK and dims.neighbor82_v377 != 0:
             # This is the project's application E2E ACK, not UavNetSim's
             # independent PHY hop AckPacket. With a full queue, sacrifice
             # the newest non-active DATA (never an in-flight MAC frame).
-            # An ACK cannot guarantee delivery under full active congestion,
-            # but it may not be starved behind entirely queued DATA.
+            # Bảo vệ chính xác slot đầu hàng đang giữ timer DIFS/BACKOFF/frozen
+            # thay vì cấm toàn cục cả hàng đợi.
+            st_r = int(s.state[e, r])
+            head_contending = int(-1)
+            if (int(s.active_slot[e, r]) < 0
+                    and (st_r == ST_DIFS or st_r == ST_BACKOFF or s.frozen[e, r] != wp.uint8(0))):
+                for p0 in range(cnt):
+                    ph0 = int(s.q_order[e, r, p0])
+                    if s.q_used[e, r, ph0] != wp.uint8(0) and int(s.q_expiry[e, r, ph0 + dims.q_cap]) == 0:
+                        head_contending = ph0
+                        break
             victim_pos = int(-1)
             victim_phys = int(-1)
             for p in range(cnt-1, -1, -1):
                 ph = int(s.q_order[e, r, p])
                 if (s.q_used[e, r, ph] != wp.uint8(0)
                         and int(s.q_type[e, r, ph]) == PKT_DATA
-                        and ph != int(s.active_slot[e, r])):
+                        and ph != int(s.active_slot[e, r])
+                        and ph != head_contending):
                     victim_pos = p
                     victim_phys = ph
                     break
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** `mac_storage_v383.py` 228 -> 233 LOC (`<= 500 LOC`). Không ảnh hưởng tới bất biến `active_slot`, không phá `ST_SIFS` (vì `ST_SIFS` phục vụ MAC ACK riêng qua `ack_dst`/`ack_pid`, không đụng `q_order[p > 0]`), và không để `PKT_E2E_ACK` kế thừa `backoff_rem` của gói DATA bị đẩy khi `frozen == 1`. *(Phối hợp xóa `pdr_seq_v308` của victim ở `X3-C19`.)*
- **Non-Mocked Regression Test:**
```python
def test_x3_c01_e2e_ack_evicts_tail_data_during_backoff_and_protects_frozen_head():
    net = build_neighbor82_net(device="cpu", q_cap=4)
    # 1) Hàng đợi đầy 4 DATA, radio đang ST_BACKOFF cho slot pos=0 (active_slot=-1)
    fill_queue_and_start_backoff(net, radio=0, n_data=4, backoff_rem_us=60)
    tail_pid = get_queue_pid_at(net, radio=0, pos=3)
    head_pid = get_queue_pid_at(net, radio=0, pos=0)
    ns = push_e2e_ack_on_kernel(net, radio=0, dst=6)
    assert ns >= 0
    assert get_queue_pid_at(net, radio=0, pos=0) == head_pid  # pos=0 được bảo vệ
    assert tail_pid not in get_all_queue_pids(net, radio=0)   # pos=3 bị evict đúng
    # 2) Hàng đợi đầy 1 DATA duy nhất ở pos=0 + 3 E2E_ACK, radio bị frozen=1
    setup_frozen_single_head_data_queue(net, radio=1, backoff_rem_us=40)
    assert push_e2e_ack_on_kernel(net, radio=1, dst=6) == -1  # không được cướp slot frozen
```

---

### `[X3-C02]` [HIGH] [`CODE_BUG`] [`ACTIVE_NEIGHBOR82`] (`PARTIAL_FIX_V386`)
**Vá đối xứng kênh vật lý `W3-C07` chỉ sửa `obstacle_model_id == 3`, bỏ sót mode active `uavnetsim_a2a` (`id=4`) và `0/1/2`**

- **Nguyên nhân gốc (Root Cause):**
  Tại `phy_v67.py:198-200`, V386 chỉ đảo đầu mút chuẩn `(ax,ay,az) <= (bx1,by1,bz1)` khi `obstacle_model_id == 3`. Ở các dòng `214` và `219`, nhánh `obstacle_model_id == 4` (`uavnetsim_a2a`) vẫn truyền thẳng `(xi,yi,zi,xj,yj,zj)` vào `_segment_hits_rect3d_height_v251` và phép giao trụ. Do phép chia `float32` slab `(cx ± hw - x0) / dx` không đối xứng dấu khi đảo chiều `i <-> j`, cặp tọa độ thực nghiệm `p_i=(468.735382, 516.205750, 72.086792)` và `p_j=(491.463837, 479.375305, 77.964729)` cho `G(i,j) != G(j,i)` lệch ~`36.4 dB`.
- **Vị trí sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:192-235` (291 LOC).
- **Bản vá cụ thể (`CODE_BUG`):**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
@@ -192,16 +192,16 @@
-            # Direction-sensitive FP32 slab/diffraction can give different
-            # losses for one reciprocal roof link. Canonical endpoint order
-            # is only necessary for the optional roof model (mode 3); keep
-            # all pinned UavNetSim A2A modes' arithmetic exactly unchanged.
+            # Chuẩn hóa thứ tự đầu mút (ax,ay,az)->(bx1,by1,bz1) cho TẤT CẢ các
+            # obstacle_model_id (0..4) để bảo toàn tính đối xứng vật lý G(i,j)==G(j,i)
+            # bất chấp sai số làm tròn FP32 trong slab/intersection.
             ax,ay,az=float(xi),float(yi),float(zi)
             bx1,by1,bz1=float(xj),float(yj),float(zj)
-            if obstacle_model_id == 3 and i > j:
+            if (xj < xi) or (xj == xi and yj < yi) or (xj == xi and yj == yi and zj < zi):
                 ax,ay,az=float(xj),float(yj),float(zj)
                 bx1,by1,bz1=float(xi),float(yi),float(zi)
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
                         roof_db = wp.max(roof_db, _roof_loss_rect_v250(ax,ay,az,dx,dy,dz,horizontal,bx,by,br,-bh,_rectangle_height_v251(buildings,e*b_stride+b)))
                     continue
                 if bh < 0.0:
-                    if _segment_hits_rect3d_height_v251(xi,yi,zi,xj,yj,zj,bx,by,br,-bh,_rectangle_height_v251(buildings,e*b_stride+b))!=0:
+                    if _segment_hits_rect3d_height_v251(ax,ay,az,bx1,by1,bz1,bx,by,br,-bh,_rectangle_height_v251(buildings,e*b_stride+b))!=0:
                         n_blocks += 1
                         if obstacle_model_id != 1:
                             break
                     continue
-                fx, fy = xi - bx, yi - by
+                fx, fy = ax - bx, ay - by
                 if a < 1.0e-9:
-                    if fx * fx + fy * fy <= br * br and wp.min(zi, zj) <= bh and wp.max(zi, zj) >= 0.0:
+                    if fx * fx + fy * fy <= br * br and wp.min(az, bz1) <= bh and wp.max(az, bz1) >= 0.0:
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
-                    z_lo, z_hi = zi + t_lo * dz, zi + t_hi * dz
+                    z_lo, z_hi = az + t_lo * dz, az + t_hi * dz
```
*(Áp dụng tương tự chuẩn hóa đầu mút trong `compute_channel_gain_v67_np` nếu dùng so sánh với CPU oracle.)*
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** `phy_v67.py` giữ nguyên 291 LOC (`<= 500 LOC`). Bảo đảm tuyệt đối `G(i,j) == G(j,i)` trên cả 5 mode vật cản (`0..4`), loại bỏ rớt ACK một chiều giả tạo.
- **Non-Mocked Regression Test:**
```python
def test_x3_c02_uavnetsim_a2a_reciprocity_exact_on_fp32_edge_case():
    pos = np.array([[[468.735382, 516.205750, 72.086792],
                     [491.463837, 479.375305, 77.964729]]], dtype=np.float32)
    bld = np.array([[[500.0, 500.0, -20.0, -20.0, 75.0]]], dtype=np.float32)
    g = run_warp_channel_gain(pos, bld, obstacle_model_id=4, device="cpu")
    assert g[0, 0, 1] == g[0, 1, 0]
```

---

### `[X3-C03]` [HIGH] [`CODE_BUG`] [`ACTIVE_NEIGHBOR82`] (`UNFIXED_IN_V386`)
**`radio_energy_v383.py:40` trừ `total_us` cộng dồn khỏi `dt_s` mâu thuẫn với `rx_decoded_airtime_us` hợp nhất và thiếu dự trữ trong `steady_full_step_reserve_j`**

- **Nguyên nhân gốc (Root Cause):**
  1. Theo phán quyết `W4-C01` của Trọng tài, `UavNetSim` không có `radio_listen_energy`; đây là mô hình nội bộ của dự án. Trong Mode 2, `tx_airtime` là tổng cộng dồn (`main_us + ack_us`, có thể vượt `dt_s` khi nhiều ACK chồng lên `ST_TX`), còn `rx_decoded_airtime_us` trong `source_overlap_v383.py:67, 86-102` lại là thời gian **hợp nhất (union)** khi `not rx_txing`. Việc `radio_energy_v383.py:40` lấy `dt_s - float(total_us) * 1e-6` trừ trùng phần chồng lấn và cắt mất năng lượng RX/idle hợp lệ.
  2. `rotary_energy.py:45-53` (`steady_full_step_reserve_j`) chỉ cộng `dt_s * rf_pa_dc_power_w(tx_power_w)` mà không dự trữ `max(idle_w, rx_w) * dt_s` khi bật `radio_listen_energy` hay phần công suất PA cộng thêm của ACK sidecar.
- **Vị trí sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:62-103` (154 LOC)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:38-45` (61 LOC)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:434-445` (483 LOC) & `layout_v67.py` (tận dụng `rx_lock_dur_us` khi `route_mode == 2` hoặc thêm 1 field `tx_union_airtime_us` nếu không vướng giới hạn stack; ở đây tận dụng `rx_lock_dur_us` trong `route_mode == 2` vì `overlap_weighted_sinr_optin` chỉ chạy ở mode `0/1` — **0 descriptor mới**).
  - `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:45-54` (105 LOC).
- **Bản vá cụ thể (`CODE_BUG`):**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
@@ -94,6 +94,9 @@
                         elif ch == SOURCE_CH_2:
                             p_ch11+=rx_ack
+            if rx_txing:
+                # Tích lũy thời gian phát hợp nhất (union) của chính radio rx để tính listen_s.
+                s.rx_lock_dur_us[e, rx] += dt
             if dims.radio_listen_energy != 0 and not rx_txing:
```
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
@@ -37,7 +37,10 @@
     joules+=(ack_tx_w_v383(dims,net.tx_power_current[e])-net.tx_power_current[e])*5.e-6*float(ack_us)
     listen_j=0.0
     if dims.radio_listen_energy!=0:
-        listen_s=wp.max(0.0,dt_s-float(total_us)*1.e-6)
+        tx_union_us = (net.rx_lock_dur_us[e, u] if dims.route_mode == 2 else total_us)
+        listen_s = wp.max(0.0, dt_s - float(tx_union_us) * 1.e-6)
```
*(Đồng thời reset `s.rx_lock_dur_us[e, r] = 0` ở đầu `step_v67` khi `dims.route_mode == 2`, và cập nhật `steady_full_step_reserve_j(..., radio_rx_w_v345: float = 0.0, ack_sidecar_extra_w: float = 0.0)` cộng thêm `dt_s * (max(0.0, radio_rx_w_v345) + max(0.0, ack_sidecar_extra_w))` trong `rotary_energy.py`.)*
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** Tất cả các file giữ `<= 485 LOC`. Bất biến tường thời gian `tx_union_s + listen_s == dt_s` được bảo toàn tuyệt đối; `funded_idle_baseline_v386` cần đọc `tx_union_s` thay cho `tx_airtime` ở dòng 63-64 của `one_hop_energy_ledger_v386.py`.
- **Non-Mocked Regression Test:**
```python
def test_x3_c03_overlapping_tx_and_direct_ack_uses_union_for_listen_energy():
    net = build_neighbor82_net(device="cpu", radio_listen_energy=1)
    # Radio 0 phát main DATA 600ms và 1 direct ACK sidecar trùng 500ms trong cửa sổ 1.0s
    run_overlapping_main_and_ack(net, radio=0, main_us=600_000, overlap_ack_us=500_000)
    # Union = 600ms -> listen_s phải là 0.4s (không bị cắt về 0.0s do 1.1s additive)
    listen_j = run_debit_actual_radio(net, dt_s=1.0, idle_w=0.5, rx_w=0.8)
    assert listen_j > 0.19  # >= 0.4s * 0.5W = 0.20 J
```

---

### `[X3-C04]` [CRITICAL] [`CODE_BUG`] [`ACTIVE_NEIGHBOR82`] (`UNFIXED_IN_V386`)
**`_pack_mule_tier_topk_v384` bỏ quên bộ lọc `ack_origin_gen` & `_inflight_covers_v305` trong vòng `pass_id`, lãng phí 75.8% payload khi `own == 0` và xoay vòng theo giây**

- **Nguyên nhân gốc (Root Cause):**
  1. Tại `inject_v67.py:344-349`, hai vòng `pass_id` xuất kết quả Top-K sau binary search thiếu hoàn toàn kiểm tra `g > int(s.ack_origin_gen[e, u, dst, org * dims.num_cells + cid])` và `_inflight_covers_v305(...) == 0`, làm đóng gói lại các ô đã ACK/đang bay khi `lo == 0` hoặc khi có ô cũ hơn chưa ACK có `g > lo`.
  2. Tại dòng `487-489`, `peer_quota = wp.max(1, dims.k_entries // 4)` (= 15) không hoàn trả phần slot chưa dùng của `own` sang cho `peer` (work-conserving reclaim).
  3. Các dòng `294, 337, 343` dùng `int(s.now[e]) // 1000000` (đóng băng 1 giây) thay vì `int(s.next_seq[e])`.
  4. `inject_v67.py` đang là **536 LOC** (vi phạm `<= 500 LOC`).
- **Vị trí sửa:**
  - Tách logic đóng gói mule sang file mới `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_mule_v386.py` (~108 LOC).
  - Cập nhật `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:482-489` (giảm từ 536 LOC xuống **~462 LOC** `<= 500 LOC`).
- **Bản vá cụ thể (`CODE_BUG`):**
```python
# File mới: research/zhang_xue/src/zhang_xue/gpu/kernels/inject_mule_v386.py (~108 LOC)
"""Work-conserving top-k data-mule packer with exact pending filters and seq tie-break."""
from zhang_xue.gpu.state_v67 import HAS_WARP, wp, NetworkBuffersV67, SimDimsV67
from zhang_xue.gpu.kernels.inject_v67 import _inflight_covers_v305, _pack_pending_entry_v276

if HAS_WARP:
    @wp.func
    def _count_own_pending_v386(
        s: NetworkBuffersV67, dims: SimDimsV67, e: int, u: int, dst: int,
    ) -> int:
        own_avail = int(0)
        for cid in range(dims.num_cells):
            g = int(s.ledger_gen[e, u, u, cid])
            if g < 0 or g <= int(s.ack_origin_gen[e, u, dst, u * dims.num_cells + cid]):
                continue
            if _inflight_covers_v305(s, dims, e, u, dst, u, cid, g) != 0:
                continue
            own_avail += 1
        return own_avail

    @wp.func
    def _pack_mule_tier_topk_v386(
        s: NetworkBuffersV67, dims: SimDimsV67,
        e: int, u: int, dst: int, p_idx: int,
        cnt: int, tier: int, limit: int,
    ) -> int:
        if limit <= 0:
            return cnt
        rot = int(s.next_seq[e])
        cap = cnt + limit
        over = int(0)
        for kk in range(dims.n_uav):
            org = (kk + u + rot) % dims.n_uav if tier == 1 else kk
            if tier == 0 and org != u:
                continue
            if tier == 1 and (org == u or org == dst):
                continue
            for cid in range(dims.num_cells):
                g = int(s.ledger_gen[e, u, org, cid])
                if g < 0 or g <= int(s.ack_origin_gen[e, u, dst, org * dims.num_cells + cid]):
                    continue
                if _inflight_covers_v305(s, dims, e, u, dst, org, cid, g) != 0:
                    continue
                if cnt >= cap:
                    over = 1
                    break
                cnt = _pack_pending_entry_v276(s, dims, e, u, dst, p_idx, org, cid, cnt)
            if over != 0:
                break
        if over == 0:
            return cnt
        cnt = cap - limit
        lo, hi = int(0), int(32768)
        for _ in range(16):
            if hi <= lo + 1:
                break
            mid = (lo + hi) // 2
            rank = int(0)
            for org in range(dims.n_uav):
                if tier == 0 and org != u:
                    continue
                if tier == 1 and (org == u or org == dst):
                    continue
                for cid in range(dims.num_cells):
                    g = int(s.ledger_gen[e, u, org, cid])
                    if (g >= mid and g > int(s.ack_origin_gen[e, u, dst, org * dims.num_cells + cid])
                            and _inflight_covers_v305(s, dims, e, u, dst, org, cid, g) == 0):
                        rank += 1
            if rank >= limit:
                lo = mid
            else:
                hi = mid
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
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py
@@ -482,8 +482,10 @@
                 if too_many!=0:
                     cnt=0
                     peer_quota=wp.max(1,dims.k_entries//4)
-                    cnt=_pack_mule_tier_topk_v384(s,dims,e,u,dst,p_idx,cnt,1,peer_quota)
-                    cnt=_pack_mule_tier_topk_v384(s,dims,e,u,dst,p_idx,cnt,0,dims.k_entries-cnt)
+                    own_avail=_count_own_pending_v386(s,dims,e,u,dst)
+                    peer_cap=wp.min(dims.k_entries, wp.max(peer_quota, dims.k_entries - own_avail))
+                    cnt=_pack_mule_tier_topk_v386(s,dims,e,u,dst,p_idx,cnt,1,peer_cap)
+                    cnt=_pack_mule_tier_topk_v386(s,dims,e,u,dst,p_idx,cnt,0,dims.k_entries-cnt)
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** `inject_v67.py` 536 -> ~462 LOC, `inject_mule_v386.py` ~108 LOC (đạt `<= 500 LOC`). Không bao giờ đóng gói lại ô đã ACK/in-flight và luôn lấp đầy `k_entries = 62` khi `own + peer >= 62`.
- **Non-Mocked Regression Test:**
```python
def test_x3_c04_topk_filters_acked_inflight_reclaims_peer_and_rotates_by_seq():
    net = build_neighbor82_net(device="cpu", k_entries=62)
    # 1) Có 10 ô đã ACK ở gen cao hơn ngưỡng, 70 ô chưa ACK ở gen thấp hơn
    seed_acked_high_gen_and_pending_low_gen(net, uav=0, dst=6, acked=10, pending_peer=70)
    pkt1 = run_inject_once(net, uav=0, dst=6, now_us=500_000)
    assert pkt1.entry_count == 62
    assert not any_acked_cell_in_packet(net, pkt1)
    # 2) Gói kế tiếp trong cùng 1 giây xoay thứ tự tie-break
    pkt2 = run_inject_once(net, uav=0, dst=6, now_us=500_100)
    assert pkt2.first_origin != pkt1.first_origin
```

---

### `[X3-C05]` [HIGH] [`CODE_BUG`] [`ACTIVE_NEIGHBOR82`] (`UNFIXED_IN_V386`)
**Thiên lệch thứ tự chỉ số radio (`for r in range(dims.n_radio)`) tại cùng mốc `t_min` trong `_step_v67_lane`**

- **Nguyên nhân gốc (Root Cause):**
  Tại `events_v67.py:231-413`, vòng lặp 1 chạy xen kẽ poll, `_finish_tx_v67`, `_v316_finish_source_direct_ack` và `_v316_start_source_direct_ack` theo chỉ số `r = 0..n-1`; vòng lặp 2 cũng chạy `_start_v67`, ACK timeout và `_arm_idle_v67` trong một vòng duy nhất. Nếu radio `0` kết thúc TX hay bắt đầu ACK sidecar ở `t_min`, radio `1` thấy trạng thái mới trong khi radio `0` chưa thấy tác động của radio `5`.
- **Vị trí sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:231-413` (483 LOC). (Để giữ `events_v67.py <= 500 LOC`, tách phần timeout retry helper `_handle_ack_timeout_v386` ra `event_finish_v383.py` vì dòng 353-412 bị lặp 2 lần giống hệt nhau, tiết kiệm ~45 LOC!)
- **Bản vá cụ thể (`CODE_BUG`):**
  Tách thành **4 pha hàng rào (barrier phases)** rõ ràng tại `t_min`:
  1. **Pha 1 (Finish tất cả TX & Direct ACK đến hạn):** mọi `_finish_tx_v67` và `_v316_finish_source_direct_ack` chạy xong trước khi bất kỳ node nào bắt đầu ACK/TX hay đánh giá CCA mới.
  2. **Pha 2 (Timers & Poll & Enqueue/Start Direct ACK):** chạy `source_listen_poll_due`, `dsdv_purge_due`, `hello_due`, `_v316_start_source_direct_ack` (sau khi đã gom `finish` của Pha 1).
  3. **Pha 3 (Compute `ready_mask` & Start Backoff/SIFS & ACK Timeouts):** gọi `_prepare_starts_v93` trên trạng thái kênh sau Pha 1+2, sau đó thực hiện `_start_v67` và `_handle_ack_timeout_v386`.
  4. **Pha 4 (Re-arm Idle toàn mạng):** gọi `_arm_idle_v67` cho tất cả `r` sau khi mọi node bắt đầu phát xong tại `t_min`.
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** Nhờ gộp 2 khối retry timeout trùng lặp (`353-412`) sang helper trong `event_finish_v383.py`, `events_v67.py` giữ ở mức **~475 LOC** (`<= 500 LOC`). Không còn bất kỳ thiên lệch nào theo thứ tự chỉ số radio `0..6`.
- **Non-Mocked Regression Test:**
```python
def test_x3_c05_simultaneous_t_min_events_are_permutation_invariant():
    # Chạy 2 cấu hình hoàn toàn đối xứng chỉ hoán vị chỉ số radio 0 <-> 5
    res_a = run_symmetric_collision_scenario(swap_indices=False)
    res_b = run_symmetric_collision_scenario(swap_indices=True)
    assert res_a.tx_starts_by_pos == res_b.tx_starts_by_pos
    assert res_a.rx_success_by_pos == res_b.rx_success_by_pos
```

---

### `[X3-C06]` [HIGH] [`CODE_BUG`] [`SHARED_CORE`] (`PARTIAL_FIX_V386`)
**`WarpParallelMissionV80.__init__` ghi đè vô điều kiện `dims.ack_tx_power_w = 0.1`, vô hiệu hóa thừa kế `ack_tx_w_v383` khi `tx_power_w != 0.1`**

- **Nguyên nhân gốc (Root Cause):**
  `ack_rf_v383.py:6` quy ước `dims.ack_tx_power_w <= 0.0` sẽ kế thừa `base_w` (`tx_power_current`), và `runtime_v67.py:203` khởi tạo `0.0`. Tuy nhiên `mission_v80.py:133` gán cứng `float(params.ack_power_w_v373)` với giá trị mặc định `0.1`, ép mọi cấu hình có `tx_power_w != 0.1` vẫn phát ACK ở `0.1 W`.
- **Vị trí sửa:** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py` (trường `ack_power_w_v373` trong `MissionParamsV80`, `validate()` dòng 65-73, và dòng 133).
- **Bản vá cụ thể (`CODE_BUG`):**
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
             not self.data_power_control_v343 or self.device != 'cpu' or
             self.source_dynamic_phy_v330):
             raise ValueError('V373 ACK opt-in requires CPU HELLO/DATA power controls, no moving PHY')
@@ -130,7 +130,9 @@
         if params.data_power_control_v343:
             self.network.dims.data_power_control=1
-        self.network.dims.ack_tx_power_w = float(params.ack_power_w_v373)
+        self.network.dims.ack_tx_power_w = (
+            0.0 if params.ack_power_w_v373 is None else float(params.ack_power_w_v373)
+        )
```
*(Tại `MissionParamsV80`, đổi mặc định `ack_power_w_v373: float | None = None`.)*
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** `mission_v80.py` 403 -> 405 LOC (`<= 500 LOC`). Khi `ack_power_w_v373` là `None`, ACK tự động kế thừa `tx_power_w`; khi người dùng đặt tường minh (ví dụ `0.5 W`), hành vi V373 được bảo toàn.
- **Non-Mocked Regression Test:**
```python
def test_x3_c06_ack_power_inherits_tx_power_when_unconfigured():
    env = build_mission_v80(tx_power_w=0.25)  # ack_power_w_v373 mặc định None
    assert env.network.dims.ack_tx_power_w == 0.0
    # Xác nhận ACK dùng 0.25W bằng cách kiểm tra RSSI/SINR tại biên giải mã 0.25W vs 0.1W
    assert verify_ack_decodes_at_tx_power(env, expected_ack_w=0.25)
```

---

### `[X3-C07]` [HIGH] [`CODE_BUG`] [`SHARED_CORE`] (`UNFIXED_IN_V386`)
**`_accumulate_rf_v383` và `_source_overlap_energy_v384` thiếu kiểm tra `s.radio_alive[e, other]`**

- **Nguyên nhân gốc (Root Cause):**
  Tại `source_overlap_v383.py:26-38` và `71-95`, vòng lặp `for other in range(n):` không kiểm tra `s.radio_alive[e, other] == wp.uint8(0)`, trong khi `events_v67.py:197, 232` bỏ qua radio chết mà không xóa `ST_TX`/`direct_ack_end`. Radio hết pin vẫn tiếp tục phát nhiễu và làm bận CCA các radio còn sống.
- **Vị trí sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:26-29, 71-74` (154 LOC).
- **Bản vá cụ thể (`CODE_BUG`):**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
@@ -24,6 +24,8 @@
                     continue
                 frame=2*target if kind==0 else (2*target+1 if kind==1 else 2*n+(kind-2)*n+target)
                 for other in range(n):
+                    if s.radio_alive[e, other] == wp.uint8(0):
+                        continue
                     power=float(0.0)
@@ -69,6 +71,8 @@
             p_ch6=float(0.0)
             p_ch11=float(0.0)
             for other in range(n):
+                if s.radio_alive[e, other] == wp.uint8(0):
+                    continue
                 main_w=_v337_main_tx_w(s,dims,e,other,tx_p)
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** `source_overlap_v383.py` tăng 4 dòng (`<= 500 LOC`). Nhất quán hoàn toàn với `mac_v67.py:51, 143`.
- **Non-Mocked Regression Test:**
```python
def test_x3_c07_dead_radio_never_contributes_rf_exposure_or_cca_busy():
    net = build_neighbor82_net(device="cpu", radio_listen_energy=1)
    set_tx_and_kill_radio_without_clearing_state(net, dead_radio=1)
    step_and_measure(net, rx_radio=0)
    assert int(net.data["rx_decoded_airtime_us"].numpy()[0, 0]) == 0
    assert float(net.data["rx_interf_energy"].numpy()[0].sum()) == 0.0
```

---

### `[X3-C08]` [HIGH] [`CODE_BUG`] [`ACTIVE_NEIGHBOR82`] (`UNFIXED_IN_V386`)
**`_v316_start_source_direct_ack` đóng băng/hủy ngay `ST_DIFS`/`ST_BACKOFF` của listener, bỏ qua `source_listen_poll_due` (1 µs / 20 µs)**

- **Nguyên nhân gốc (Root Cause):**
  Tại `event_queue_v383.py:305-317`, khi direct PHY ACK bắt đầu phát, code ép ngay `s.state[e, listener] = ST_IDLE`, `deadline = NEVER_US`, `frozen = 1` ngay tại `s.now[e]` thay vì hẹn `source_listen_poll_due[e, listener]` sau `1 µs` và `source_listen_poll_due[e, listener + n_radio]` sau `slot_us` (`20 µs`) như `_start_v67` (`mac_v67.py:251-258`). Điều này hủy nhầm radio hết `ST_BACKOFF` đúng mốc `t_min` và re-arm sai lệch `1–20 µs` so với `UavNetSim`.
- **Vị trí sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:305-317` (418 LOC).
- **Bản vá cụ thể (`CODE_BUG`):**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py
@@ -305,17 +305,15 @@
                 for listener in range(dims.n_radio):
                     if listener == rx or s.radio_alive[e, listener] == wp.uint8(0):
                         continue
                     lst = int(s.state[e, listener])
-                    if (lst == ST_DIFS or lst == ST_BACKOFF) and _busy_v67(s, dims, e, listener, tx_p, cca_th) != 0:
-                        if lst == ST_BACKOFF:
-                            rem = s.deadline[e, listener] - s.now[e]
-                            s.backoff_rem[e, listener] = rem if rem > 0 else 0
-                            s.frozen[e, listener] = wp.uint8(1)
-                        s.state[e, listener] = wp.int8(ST_IDLE)
-                        s.deadline[e, listener] = NEVER_US
+                    if lst == ST_DIFS or lst == ST_BACKOFF:
+                        poll_t = s.now[e] + 1
+                        cur_poll = s.source_listen_poll_due[e, listener]
+                        if cur_poll == NEVER_US or poll_t < cur_poll:
+                            s.source_listen_poll_due[e, listener] = poll_t
```
*(Việc đóng băng thực sự và đặt `source_listen_poll_due[e, listener + n_radio] = t_min + dims.slot_us` đã có sẵn và chạy chuẩn xác tại `events_v67.py:241-254`.)*
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** `event_queue_v383.py` 418 -> 416 LOC (`<= 500 LOC`). Thống nhất 100% cơ chế poll giữa main TX và direct PHY ACK.
- **Non-Mocked Regression Test:**
```python
def test_x3_c08_direct_ack_schedules_1us_listen_poll_instead_of_instant_freeze():
    net = build_neighbor82_net(device="cpu")
    # Radio 2 có ST_BACKOFF hết hạn tại t=1000us; Radio 1 bắt đầu direct ACK tại t=1000us
    setup_simultaneous_backoff_expire_and_direct_ack(net, radio_bo=2, radio_ack=1, t_us=1000)
    step_events(net, until_us=1030)
    # Pha 3 tại t=1000us cho phép radio 2 hoàn tất backoff hoặc poll sau 1us đúng chuẩn UavNetSim
    assert int(net.data["frozen"].numpy()[0, 2]) == 0 or poll_ran_at_1001us(net, 2)
```

---

### `[X3-C09]` [MEDIUM] [`CODE_BUG`] [`ACTIVE_NEIGHBOR82`] (`UNFIXED_IN_V386`)
**Bộ định thời `DSDV_WAITING_POLL_US = 600_000` vẫn kích hoạt no-op cho cả 7 radio trong Neighbor82**

- **Nguyên nhân gốc (Root Cause):** `reset_v67.py:139` thiếu `and dims.neighbor82_v377 == 0`, tạo ~14.000 sự kiện rỗng/episode/world.
- **Vị trí sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:139` (291 LOC).
- **Bản vá cụ thể (`CODE_BUG`):**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py
@@ -136,7 +136,9 @@
             s.dsdv_purge_due[e, r] = (DSDV_PURGE_US if dims.route_mode == 2 and dims.neighbor82_v377 == 0
                                      else NEVER_US)  # V379: no unused DSDV purge events in Neighbor82
-            s.dsdv_purge_due[e, r + dims.n_radio] = DSDV_WAITING_POLL_US if dims.route_mode == 2 else NEVER_US
+            s.dsdv_purge_due[e, r + dims.n_radio] = (
+                DSDV_WAITING_POLL_US if dims.route_mode == 2 and dims.neighbor82_v377 == 0 else NEVER_US
+            )
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** `reset_v67.py` 291 -> 293 LOC (`<= 500 LOC`). Giảm đáng kể số vòng lặp `ev` và áp lực `max_events`.
- **Non-Mocked Regression Test:**
```python
def test_x3_c09_neighbor82_reset_disables_dsdv_waiting_poll_timer():
    net = build_neighbor82_net(device="cpu")
    net.reset()
    n = net.dims.n_radio
    assert np.all(net.data["dsdv_purge_due"].numpy()[0, n:2*n] == NEVER_US)
```

---

### `[X3-C10]` [MEDIUM] [`RESEARCH_DESIGN`] [`ACTIVE_NEIGHBOR82`] (`UNFIXED_IN_V386`)
**Direct PHY ACK sidecar chạy song song với `ST_TX` (giả định phi half-duplex kế thừa từ `UavNetSim-v1`)**

- **Lý do là `RESEARCH_DESIGN` (Không tự ý sửa mặc định):**
  Đối chiếu trực tiếp `third_party/UavNetSim/entities/drone.py:432-458` và `routing/dsdv/dsdv.py:201-207`, `UavNetSim-v1` gọi thẳng `phy.unicast(ack_packet, src)` qua coroutine riêng mà không khóa `channel_states[tx]`. Sửa mặc định sẽ phá vỡ tương đương 1-1 với `UavNetSim-v1`.
- **Đề xuất Ablation Flag / Config Switch có kiểm soát:**
  Thêm cờ `strict_half_duplex_ack_v386: int = 0` trong `SimDimsV67` (tương ứng `MissionParamsV80.strict_half_duplex_ack_v386: bool = False`).
  - Mặc định `False` (`0`): Giữ nguyên `UavNetSim-v1` parity, ghi rõ trong mục *Limitations* của bài báo rằng Neighbor82 kế thừa mô hình sidecar ACK từ `UavNetSim-v1`.
  - Khi bật `True` (`1`) cho nghiên cứu ablation: Tại `event_queue_v383.py:276` (trong `_v316_start_source_direct_ack`), nếu `int(s.state[e, rx]) == ST_TX or int(s.state[e, rx]) == ST_TX_ACK`, bỏ qua hoặc hoãn direct ACK (không phát song song trên cùng 1 transceiver), qua đó định lượng ảnh hưởng của giả định half-duplex lên PDR/AoI.
- **Non-Mocked Verification Test:**
```python
def test_x3_c10_ablation_flag_controls_half_duplex_ack_sidecar():
    net_parity = build_neighbor82_net(device="cpu", strict_half_duplex_ack_v386=False)
    net_hd = build_neighbor82_net(device="cpu", strict_half_duplex_ack_v386=True)
    # Kích hoạt ST_TX trên radio 1 đúng lúc direct ACK sidecar của radio 1 đến hạn
    assert count_parallel_ack_during_tx(net_parity, radio=1) == 1
    assert count_parallel_ack_during_tx(net_hd, radio=1) == 0
```

---

### `[X3-C11]` [MEDIUM] [`RESEARCH_DESIGN`] [`ACTIVE_NEIGHBOR82`] (`UNFIXED_IN_V386`)
**`GPUWorldV80Params.validate()` khóa cứng Neighbor82, Power Control và Radio Listen Energy ở CPU-only và cấm `source_dynamic_phy_v330`**

- **Lý do là `RESEARCH_DESIGN`:** Đây là rào chắn kiểm định phạm vi thí nghiệm CPU parity của tác giả (nhằm đảm bảo không chạy cấu hình chưa chứng minh tương đương CUDA). Tự ý xóa bỏ các guard này sẽ làm mất kỷ luật xác minh của pipeline huấn luyện.
- **Đề xuất Ablation Flag / Config Switch có kiểm soát:**
  1. Thêm `allow_cuda_unvalidated_v386: bool = False` vào `MissionParamsV80` để mở khóa có kiểm soát việc chạy benchmark/ablation Neighbor82 + Power Control + Listen Energy trên CUDA khi cần đo tốc độ hoặc scale môi trường.
  2. Với `source_dynamic_phy_v330` trong Neighbor82: đề xuất flag `dynamic_phy_substep_v386: bool = False` (sub-step cập nhật `gain` mỗi `100 ms` hoặc `50 ms` thay vì đóng băng `1.0 s`) chỉ mở khi cần nghiên cứu độ nhạy kênh liên tục.
- **Non-Mocked Verification Test:**
```python
def test_x3_c11_cpu_guard_blocks_by_default_and_allows_explicit_ablation_flag():
    with pytest.raises(ValueError):
        MissionParamsV80(device="cuda", neighbor82_v377=True).validate()
    p = MissionParamsV80(device="cuda", neighbor82_v377=True, allow_cuda_unvalidated_v386=True)
    p.validate()  # không ném ngoại lệ khi bật cờ ablation tường minh
```

---

## PHẦN 2: CHI TIẾT BẢN VÁ `CODE_BUG` & ĐỀ XUẤT `RESEARCH_DESIGN` (`X3-C12` .. `X3-C21`)

### `[X3-C12]` [HIGH] [`CODE_BUG`] [`SHARED_CORE`] (`UNFIXED_IN_V386`)
**`_deliver_data_v67` so sánh đơn điệu `int(np_v) > old_pos` trên giá trị EWMA Q8 khi `aoi_ewma != 0`**

- **Nguyên nhân gốc (Root Cause):**
  Tại `mac_delivery_v383.py:181-203`, nhánh `aoi_ewma != 0` mã hóa giá trị thành fixed-point `UQ8.8` (nhân 256) và có thể suy giảm theo thời gian (`np_v <= old_pos`). Nhưng điều kiện cộng `novel_evidence` và `max_gain_v364` lại ép `int(np_v) > old_pos or int(nn_v) > old_neg` và cộng thẳng `int(np_v) - prev_pmax` (thổi phồng 256×).
- **Vị trí sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:181-203` (261 LOC).
- **Bản vá cụ thể (`CODE_BUG`):**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py
@@ -178,10 +178,15 @@
                 # snapshots with increased original sensor counts. Keep three
                 # metrics separate: raw packets, newly accepted DS entries,
                 # and the number of actual increments in MAX counts.
-                if new_info != 0 and (int(np_v) > old_pos or int(nn_v) > old_neg):
+                is_ewma = dims.aoi_ewma != 0
+                if new_info != 0 and (is_ewma or int(np_v) > old_pos or int(nn_v) > old_neg):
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
-                    gain_pos = wp.max(0, int(np_v) - prev_pmax)
-                    gain_neg = wp.max(0, int(nn_v) - prev_nmax)
+                    raw_gp = wp.max(0, int(np_v) - prev_pmax)
+                    raw_gn = wp.max(0, int(nn_v) - prev_nmax)
+                    gain_pos = (raw_gp >> 8) if is_ewma else raw_gp
+                    gain_neg = (raw_gn >> 8) if is_ewma else raw_gn
                     gain_counts = gain_pos + gain_neg
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** `mac_delivery_v383.py` 261 -> 266 LOC (`<= 500 LOC`). Không đổi hành vi `aoi_ewma == 0`; khi bật `aoi_ewma != 0`, bằng chứng mới bị suy giảm vẫn tính `novel_evidence` và `max_gain` không bị thổi phồng 256×.
- **Non-Mocked Regression Test:**
```python
def test_x3_c12_aoi_ewma_novel_evidence_and_q8_gain_scaling():
    net = build_shared_net(device="cpu", aoi_ewma=1)
    # 1) Nhận mẫu cũ gen=1 pos_q8=256*3, sau đó mẫu mới hơn gen=2 bị suy giảm pos_q8=256*2
    deliver_ds_entry(net, rx=6, org=0, cid=0, gen=1, pos_q8=768, neg_q8=0)
    deliver_ds_entry(net, rx=6, org=0, cid=0, gen=2, pos_q8=512, neg_q8=0)
    assert int(net.data["gcs_novel_evidence_v362"].numpy()[0]) == 2
    assert int(net.data["gcs_max_gain_v364"].numpy()[0]) == 3  # không phải 768
```

---

### `[X3-C13]` [HIGH] [`CODE_BUG`] [`ACTIVE_NEIGHBOR82`] (`UNFIXED_IN_V386`)
**`stats_retry` đếm thừa lần hết hạn retry cuối cùng khi gói bị drop**

- **Nguyên nhân gốc (Root Cause):** Tại `events_v67.py:353-356` và `384-387`, `wp.atomic_add(s.stats_retry, e, 1)` nằm trước `if ret >= dims.max_retx:`, đếm lần drop cuối như 1 lần truyền lại.
- **Vị trí sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:353-358, 384-389` (483 LOC).
- **Bản vá cụ thể (`CODE_BUG`):**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py
@@ -351,10 +351,11 @@
                 elif st == ST_WAIT_ACK and s.deadline[e, r] == t_min:
                     ret = int(s.retries[e, r]) + 1
                     s.retries[e, r] = wp.uint8(ret)
-                    wp.atomic_add(s.stats_retry, e, 1)
                     if ret >= dims.max_retx:
                         wp.atomic_add(s.stats_drop, e, 1)
+                    else:
+                        wp.atomic_add(s.stats_retry, e, 1)
```
*(Áp dụng y hệt cho nhánh `decouple_wait_ack != 0` tại dòng `384-389` — hoặc gộp vào helper `_handle_ack_timeout_v386` từ `X3-C05`.)*
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** `events_v67.py <= 485 LOC`. Với `max_retx = 4`, 1 gói truyền 1 lần đầu + 3 lần retry rồi drop sẽ ghi đúng `stats_retry == 3, stats_drop == 1`.
- **Non-Mocked Regression Test:**
```python
def test_x3_c13_max_retx_drop_counts_exact_retries_without_off_by_one():
    net = build_neighbor82_net(device="cpu", max_retx=4)
    # Gửi 1 gói DATA tới nút không phản hồi ACK
    send_single_unacked_packet(net, src=0, dst=6)
    run_until_idle(net)
    assert int(net.data["stats_drop"].numpy()[0]) == 1
    assert int(net.data["stats_retry"].numpy()[0]) == 3  # max_retx - 1
```

---

### `[X3-C14]` [MEDIUM] [`RESEARCH_DESIGN`] [`ACTIVE_NEIGHBOR82`] (`UNFIXED_IN_V386`)
**Mặc định `cw_inclusive_upper = 1` trong `runtime_v67.py:77` rút backoff `[0, CW]` thay vì `[0, CW - 1]` của `UavNetSim`**

- **Lý do là `RESEARCH_DESIGN`:**
  `runtime_v67.py:77` giữ mặc định chuẩn IEEE 802.11 `[0, CW]` ở lớp cơ sở `WarpCompressedRadioNetworkV67`, trong khi `mission_v79_parameters.py` đã cấu hình tường minh `cw_inclusive_upper = 0` cho chế độ `uavnetsim_a2a` (`randint(0, cw - 1)`). Tự ý đổi mặc định lớp cơ sở sẽ làm thay đổi kết quả của các bài test IEEE 802.11 thuần.
- **Đề xuất Ablation Flag / Config Switch có kiểm soát:**
  1. Giữ nguyên `cw_inclusive_upper: int = 1` ở `WarpCompressedRadioNetworkV67` và `0` ở preset `uavnetsim_a2a` / `neighbor82` khi cần đối chiếu `UavNetSim`.
  2. Thêm trường tường minh `cw_inclusive_upper: int = 0` vào `MissionParamsV80` (truyền thẳng vào `WarpCompressedRadioNetworkV67`) để cho phép chạy ablation giữa `[0, CW]` (IEEE 802.11) và `[0, CW-1]` (`UavNetSim-v1`) mà không phụ thuộc giá trị ngầm định.
- **Non-Mocked Verification Test:**
```python
def test_x3_c14_cw_inclusive_upper_switch_controls_backoff_range():
    draws_80211 = sample_initial_backoff_slots(cw_inclusive_upper=1, cw_min=15, n=500)
    draws_uavnetsim = sample_initial_backoff_slots(cw_inclusive_upper=0, cw_min=15, n=500)
    assert max(draws_80211) == 15
    assert max(draws_uavnetsim) == 14
```

---

### `[X3-C15]` [MEDIUM] [`CODE_BUG`] [`ACTIVE_NEIGHBOR82`] (`UNFIXED_IN_V386`)
**Lệch pha `328 µs` giữa `hello_rx_at_us` (mốc bắt đầu phát) và `route_expiry` (mốc kết thúc nhận + `ROUTE_TTL_US`)**

- **Nguyên nhân gốc (Root Cause):**
  `mac_v67.py:179` ghi nhận `hello_active_at_us[e, tx] = s.now[e]` (thời điểm bắt đầu phát `t_start`), còn `routing_v312.py:288` đặt `route_expiry = t + ROUTE_TTL_US` tại thời điểm giải mã xong `t_end = t_start + 328 µs`. Kết quả `_one_hop_allowed_v365` (`one_hop_world_v365.py:52`) loại láng giềng sớm `328 µs` so với `route_expiry`.
- **Vị trí sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py:288, 293` (323 LOC) hoặc `mac_v67.py:179`. Sửa tại `routing_v312.py:293` dùng `s.now[e]` (`t_end`) cho `hello_rx_at_us` (mốc máy thu thực sự nhận xong bản tin HELLO) là tự nhiên và đồng pha tuyệt đối với `route_expiry`.
- **Bản vá cụ thể (`CODE_BUG`):**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py
@@ -289,7 +289,7 @@
                 s.route_expiry[e, rx, tx] = t + ROUTE_TTL_US
                 if dims.enable_peer_telemetry != 0 and dims.route_mode == 2:
                     # Đồng bộ cùng mốc kết thúc nhận t với route_expiry để tránh lệch pha 328 us.
-                    s.hello_rx_at_us[e, rx, tx] = s.hello_active_at_us[e, tx]
+                    s.hello_rx_at_us[e, rx, tx] = t
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** `routing_v312.py` giữ nguyên 323 LOC (`<= 500 LOC`). Bảo đảm bất biến `s.now[e] - hello_rx_at_us < ROUTE_TTL_US` tương đương chính xác 100% với `route_expiry > s.now[e]`.
- **Non-Mocked Regression Test:**
```python
def test_x3_c15_hello_rx_at_us_matches_route_expiry_phase():
    net = build_neighbor82_net(device="cpu", enable_peer_telemetry=True)
    deliver_hello_and_advance(net, tx=1, rx=0, delta_after_rx_us=ROUTE_TTL_US - 100)
    # Còn 100us trước khi hết hạn: cả bảng tuyến và mask một chặng phải cùng True
    assert net.data["route_expiry"].numpy()[0, 0, 1] > net.data["now"].numpy()[0]
    assert eval_one_hop_mask(net, uav=0, neighbor=1) == 1
```

---

### `[X3-C16]` [MEDIUM] [`CODE_BUG`] [`ACTIVE_NEIGHBOR82`] (`NEW_IN_V386`)
**Hardcode cứng `6` UAV / `7` radio / `0.1 W` ở các module cũ và tái xuất hiện ngay trong file mới `one_hop_energy_ledger_v386.py`**

- **Nguyên nhân gốc (Root Cause):** Các kernel và script huấn luyện cắt cứng `[:, :6]`, lặp `range(6)` / `range(7)`, kiểm tra `code > 7`, và trừ hằng số `0.1` trong `ack_power_v373.py:34` thay vì đọc từ `dims.n_uav`, `dims.n_radio`, `dims.gcs_id`, `net.tx_power_current[e]`.
- **Vị trí sửa:**
  - `scripts/gpu/one_hop_energy_ledger_v386.py:13-28, 62-63` (67 LOC)
  - `scripts/gpu/one_hop_world_v365.py:71-73` (227 LOC)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/dest_v341.py:36-43, 57-60` (91 LOC)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/ack_power_v373.py:34` (41 LOC)
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:140-144, 240, 273, 280, 282, 304` (405 LOC).
- **Bản vá cụ thể (`CODE_BUG`):**
```diff
--- a/scripts/gpu/one_hop_energy_ledger_v386.py
+++ b/scripts/gpu/one_hop_energy_ledger_v386.py
@@ -12,19 +12,20 @@
 def decompose_step_energy_v386(world,battery_pre:np.ndarray,ack_power_w:float)->dict:
     n,w=world.network.data,world.buffers
-    radio=w['step_radio_energy_j'].numpy()[:,:6].astype(np.float64)
-    us=n['tx_airtime'].numpy()[:,:6].astype(np.float64)
-    hu=n['hello_tx_airtime_us'].numpy()[:,:6].astype(np.float64)
-    du=n['data_tx_airtime_us'].numpy()[:,:6].astype(np.float64)
+    nu = int(world.network.dims.n_uav)
+    radio=w['step_radio_energy_j'].numpy()[:,:nu].astype(np.float64)
+    us=n['tx_airtime'].numpy()[:,:nu].astype(np.float64)
+    hu=n['hello_tx_airtime_us'].numpy()[:,:nu].astype(np.float64)
+    du=n['data_tx_airtime_us'].numpy()[:,:nu].astype(np.float64)
...
-    h=np.maximum(0.,hu*1e-6*base_pa+n['hello_extra_energy_j'].numpy()[:,:6])
-    d=np.maximum(0.,du*1e-6*base_pa+n['data_extra_energy_j'].numpy()[:,:6])
+    h=np.maximum(0.,hu*1e-6*base_pa+n['hello_extra_energy_j'].numpy()[:,:nu])
+    d=np.maximum(0.,du*1e-6*base_pa+n['data_extra_energy_j'].numpy()[:,:nu])
     a=np.maximum(0.,ack_us*1e-6*(base_pa+5.*(ack_power_w-base_rf)))
-    l=np.maximum(0.,n['radio_listen_energy_j'].numpy()[:,:6].astype(np.float64))
+    l=np.maximum(0.,n['radio_listen_energy_j'].numpy()[:,:nu].astype(np.float64))
@@ -59,8 +60,9 @@
     if 'preflight_retire_v383' in w:
         funded &= (wp.to_torch(w['preflight_retire_v383']).detach().cpu()==0)
-    listen=wp.to_torch(n['radio_listen_energy_j']).detach().cpu()[:,:6].float()
-    tx_us=wp.to_torch(n['tx_airtime']).detach().cpu()[:,:6].float()
+    nu = int(world.network.dims.n_uav)
+    listen=wp.to_torch(n['radio_listen_energy_j']).detach().cpu()[:,:nu].float()
+    tx_us=wp.to_torch(n['tx_airtime']).detach().cpu()[:,:nu].float()
```
```diff
--- a/scripts/gpu/one_hop_world_v365.py
+++ b/scripts/gpu/one_hop_world_v365.py
@@ -69,7 +69,7 @@
     e,u=wp.tid()
     out[e,u,0]=wp.uint8(1)
-    for neighbor in range(6):
+    for neighbor in range(d.n_uav):
         out[e,u,neighbor+1]=wp.uint8(1) if _one_hop_allowed_v365(s,d,e,u,neighbor,mission_mask) else wp.uint8(0)
-    out[e,u,7]=wp.uint8(1) if _one_hop_allowed_v365(s,d,e,u,d.gcs_id,mission_mask) else wp.uint8(0)
+    out[e,u,d.n_uav+1]=wp.uint8(1) if _one_hop_allowed_v365(s,d,e,u,d.gcs_id,mission_mask) else wp.uint8(0)
```
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/ack_power_v373.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/ack_power_v373.py
@@ -31,7 +31,7 @@
             net.overflow[e]=wp.uint8(1)
             return
-        delta=(ack_rf_w-0.1)*5.0e-6*float(ack_us)
+        delta=(ack_rf_w-net.tx_power_current[e])*5.0e-6*float(ack_us)
```
*(Áp dụng tương tự thay `6` -> `d.n_uav` / `self.num_uavs`, `7` -> `d.n_radio` / `d.n_uav + 1` trong `dest_v341.py` và `mission_v80.py`.)*
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** Tất cả 5 file giữ nguyên số LOC hoặc tăng `<= 3` dòng (`<= 500 LOC`). Hỗ trợ chạy đàn `num_uavs = 4, 6, 8, 12` mà không cắt xén tensor.
- **Non-Mocked Regression Test:**
```python
def test_x3_c16_energy_ledger_and_one_hop_mask_support_num_uavs_8():
    world = build_one_hop_world(num_uavs=8, tx_power_w=0.25, device="cpu")
    res = step_random_world(world, steps=3)
    assert res["radio_per_uav"].shape == (world.envs, 8)
    assert world.buffers["one_hop_mask"].shape[-1] == 8 + 2
```

---

### `[X3-C17]` [MEDIUM] [`CODE_BUG`] [`LEGACY`] (`UNFIXED_IN_V386`)
**Lỗi nhánh Legacy: `ST_TX_ACK` gọi lại `_frame_airtime_v67` sau `ST_IDLE`, gán lặp `q_expiry`/`next_pid` và `_sum_interf_v67` sai kênh**

- **Nguyên nhân gốc (Root Cause):**
  1. `event_finish_v383.py:94` reset `state = ST_IDLE`, nhưng dòng `108` và `164` vẫn gọi `_frame_airtime_v67(s, dims, e, tx)` thay vì dùng biến `finished_us` đã tính ở dòng `77`.
  2. `event_finish_v383.py:237, 240` gán trùng lặp `q_expiry[..., ns + 2*q_cap]`; dòng `241` tăng `next_pid` ngay cả khi dòng `230` tái sử dụng `q_pid` ở `route_mode == 2 and ptype == PKT_DATA`.
  3. `mac_v67.py:57, 64` truyền `excl + 2*n_radio` (kênh main TX) thay vì kênh direct ACK (`excl + 3*n_radio`) khi `rx_lock_direct_ack == 1`.
- **Vị trí sửa:** `event_finish_v383.py:108, 164, 237-241` (300 LOC) và `mac_v67.py:47-66` (315 LOC).
- **Bản vá cụ thể (`CODE_BUG`):**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py
@@ -105,7 +105,7 @@
                 sinr = s.rx_sig[e, rx] / (noise_w + s.rx_interf[e, rx])
                 if dims.route_mode == 2:
-                    sinr = _source_frame_sinr_v319(s,dims,e,tx,rx,0,_frame_airtime_v67(s,dims,e,tx),noise_w)
+                    sinr = _source_frame_sinr_v319(s,dims,e,tx,rx,0,finished_us,noise_w)
@@ -161,7 +161,7 @@
             sinr = s.rx_sig[e, rx] / (noise_w + s.rx_interf[e, rx])
             if dims.route_mode == 2:
-                sinr = _source_frame_sinr_v319(s,dims,e,tx,rx,0,_frame_airtime_v67(s,dims,e,tx),noise_w)
+                sinr = _source_frame_sinr_v319(s,dims,e,tx,rx,0,finished_us,noise_w)
@@ -234,11 +234,10 @@
                         if ns >= 0:
                             s.q_expiry[e,rx,ns + 2*dims.q_cap] = s.q_expiry[e,tx,slot + 2*dims.q_cap]
                             if dims.route_mode != 0 and ptype == PKT_DATA:
                                 s.q_upstream_ttl[e, rx, ns] = s.q_upstream_ttl[e, tx, slot]
-                            s.q_expiry[e,rx,ns + 2*dims.q_cap] = s.q_expiry[e,tx,slot + 2*dims.q_cap]
-                            s.next_pid[e] = s.next_pid[e] + 1
+                            if not (dims.route_mode == 2 and ptype == PKT_DATA):
+                                s.next_pid[e] = s.next_pid[e] + 1
```
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py
@@ -47,6 +47,9 @@
         s: NetworkBuffersV67, dims: SimDimsV67, e: int, rx: int, excl: int, tx_p: float,
     ) -> float:
         tot = float(0.0)
+        locked_ch = int(s.dsdv_purge_due[
+            e, excl + (3 if s.rx_lock_direct_ack[e, rx] != wp.uint8(0) else 2) * dims.n_radio
+        ])
         for o in range(dims.n_radio):
             if o == rx or s.radio_alive[e, o] == wp.uint8(0):
                 continue
@@ -54,14 +57,14 @@
             main_active = st == ST_TX or st == ST_TX_ACK
-            if main_active and _channel_overlaps_v323(dims.source_multichannel,int(s.dsdv_purge_due[e,excl + 2*dims.n_radio]),int(s.dsdv_purge_due[e,o + 2*dims.n_radio])) != 0 and (o != excl or s.rx_lock_direct_ack[e, rx] == wp.uint8(1)):
+            if main_active and _channel_overlaps_v323(dims.source_multichannel,locked_ch,int(s.dsdv_purge_due[e,o + 2*dims.n_radio])) != 0 and (o != excl or s.rx_lock_direct_ack[e, rx] == wp.uint8(1)):
                 tot += _v337_main_tx_w(s, dims, e, o, tx_p) * s.gain[e, o, rx]
             ack_cap = SOURCE_PHY_ACK_CAP if dims.route_mode == 2 else 1
             for ack_k in range(ack_cap):
                 ack_idx=o+ack_k*dims.n_radio
                 ack_active=s.direct_ack_end[e,ack_idx] > s.now[e] and s.direct_ack_end[e,ack_idx] != NEVER_US
                 channel_idx=o+(3 if ack_k==0 else 4+ack_k)*dims.n_radio
-                if ack_active and _channel_overlaps_v323(dims.source_multichannel,int(s.dsdv_purge_due[e,excl+2*dims.n_radio]),int(s.dsdv_purge_due[e,channel_idx])) != 0 and (o != excl or s.rx_lock_direct_ack[e,rx] == wp.uint8(0) or ack_k != 0):
+                if ack_active and _channel_overlaps_v323(dims.source_multichannel,locked_ch,int(s.dsdv_purge_due[e,channel_idx])) != 0 and (o != excl or s.rx_lock_direct_ack[e,rx] == wp.uint8(0) or ack_k != 0):
                     tot += ack_tx_w_v383(dims,tx_p) * s.gain[e,o,rx]
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** `event_finish_v383.py` 300 -> 299 LOC; `mac_v67.py` 315 -> 318 LOC (`<= 500 LOC`).
- **Non-Mocked Regression Test:**
```python
def test_x3_c17_legacy_ack_duration_and_multichannel_direct_ack_interf():
    net = build_legacy_multichannel_net(device="cpu", source_multichannel=1)
    assert verify_st_tx_ack_uses_304us_sinr(net) is True
    assert measure_sum_interf_on_direct_ack_lock(net, excl_main_ch=1, excl_ack_ch=6, interf_ch=1) == 0.0
```

---

### `[X3-C18]` [LOW] [`RESEARCH_DESIGN`] [`LEGACY`] (`UNFIXED_IN_V386`)
**Vòng lặp purge DSDV vô hạn mỗi 2 giây (`routing_v312.py:120-149`) — Kế thừa quirk `UavNetSim-v1`**

- **Lý do là `RESEARCH_DESIGN`:** Đối chiếu `third_party/UavNetSim/routing/dsdv/dsdv_routing_table.py:62-75`, chính thượng nguồn `UavNetSim-v1` đặt `self.table[key2][3] = self.env.now` khiến tuyến `dist = 127` kích hoạt purge lặp vô hạn mỗi 2 giây. Sửa mặc định sẽ làm lệch parity với `UavNetSim-v1` ở chế độ DSDV.
- **Đề xuất Ablation Flag / Config Switch có kiểm soát:**
  Thêm cờ `dsdv_poison_once_v386: int = 0` trong `SimDimsV67`. Mặc định `0` giữ nguyên `UavNetSim-v1` parity; khi bật `1`, `_v315_purge_dsdv` bỏ qua `route_dist == 127` hoặc đặt `route_expiry = 0` để tránh bão triggered HELLO khi thử nghiệm DSDV tối ưu.
- **Non-Mocked Verification Test:**
```python
def test_x3_c18_dsdv_purge_ablation_flag():
    net_uav = build_dsdv_net(device="cpu", dsdv_poison_once_v386=0)
    net_opt = build_dsdv_net(device="cpu", dsdv_poison_once_v386=1)
    assert count_dsdv_triggers_after_5_ttls(net_uav) >= 4
    assert count_dsdv_triggers_after_5_ttls(net_opt) == 1
```

---

### `[X3-C19]` [MEDIUM] [`CODE_BUG`] [`ACTIVE_NEIGHBOR82`] (`PARTIAL_FIX_V386`)
**Bản vá `V3-C18` V386 giữ nguyên `pdr_seq_v308 > 0` cho gói DATA bị evict, làm sai lệch `v313_censored_unreceived_at_reset`**

- **Nguyên nhân gốc (Root Cause):**
  Tại `mac_storage_v383.py:98-120`, V386 xóa `pending_*` khi evict gói `PKT_DATA` của chính nguồn `q_src[e, r, victim_phys] == r`, nhưng giữ nguyên `pdr_seq_v308[e, r, k] > 0`. Khi reset trước khi hết 10 s, `reset_v67.py:58-59` đếm nhầm gói đã bị drop cục bộ này vào `v313_censored_unreceived_at_reset`.
- **Vị trí sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:103-115` (233 LOC sau `C01`).
- **Bản vá cụ thể (`CODE_BUG`):**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py
@@ -112,6 +112,15 @@
                             s.pending_expiry[e,r,pend]=0
                             s.pending_entries[e,r,pend]=wp.uint8(0)
                             s.pending_dst[e,r,pend]=wp.int8(-1)
+                    # Đánh dấu gói đã drop cục bộ trong vòng PDR để reset không đếm nhầm vào censored.
+                    if s.pdr_cohort_v308_enabled[e] != 0 and evicted_dst == dims.gcs_id:
+                        total_pdr = s.pdr_offer_idx[e, r]
+                        cnt_pdr = wp.min(total_pdr, PDR_RING_V308)
+                        ev_exp = int(s.q_expiry[e, r, victim_phys])
+                        for back in range(cnt_pdr):
+                            pslot = (total_pdr - 1 - back) & PDR_RING_MASK_V308
+                            if s.pdr_seq_v308[e, r, pslot] == evicted_seq and s.pdr_expiry_v308[e, r, pslot] == ev_exp:
+                                s.pdr_seq_v308[e, r, pslot] = 0
+                                break
```
*(Nhớ import `PDR_RING_V308, PDR_RING_MASK_V308` từ `state_v67` ở đầu `mac_storage_v383.py`.)*
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** `mac_storage_v383.py` 233 -> 243 LOC (`<= 500 LOC`). `pdr_gcs_offered` vẫn giữ nguyên (PDR vẫn giảm đúng khi mất gói), đồng thời `v313_censored_unreceived_at_reset` chỉ đếm gói thực sự đang bay khi reset.
- **Non-Mocked Regression Test:**
```python
def test_x3_c19_evicted_data_not_counted_as_censored_at_reset():
    net = build_neighbor82_net(device="cpu", q_cap=4)
    evict_local_gcs_data_via_e2e_ack(net, uav=0)
    net.reset()  # reset ngay trong vòng 1s (< 10s TTL)
    assert int(net.data["v313_censored_unreceived_at_reset"].numpy()[0]) == 0
    assert int(net.data["pdr_gcs_offered"].numpy()[0]) >= 1
```

---

### `[X3-C20]` [HIGH] [`CODE_BUG`] [`ACTIVE_NEIGHBOR82`] (`UNFIXED_IN_V386`)
**Đánh giá SINR theo `decode-time gain` kết hợp bước nhảy kênh 1 s và `rx_lock == -1` cho phép giải mã xuyên Blackout/NLoS**

- **Nguyên nhân gốc (Root Cause):**
  `_source_frame_sinr_v319` (`source_overlap_v383.py:139-154`) nhân toàn bộ tích lũy `rx_rf_exposure_v383` và `desired_w` với `s.gain` ở thời điểm kết thúc khung (tick $k+1$). Với kênh nhảy bậc 1 s (và `rx_lock == -1`), khung phát 98.75% thời lượng trong blackout (`gain = 0`) nhưng thoát blackout ở 10 µs cuối vẫn giải mã thành công 100%.
- **Vị trí sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/layout_v67.py:159` (mở rộng `rx_sig_energy` thành `(r_n + (1 + SOURCE_PHY_ACK_CAP) * r_n * r_n,)` — **0 descriptor `wp.array` mới**).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:112-128, 139-154`.
  - `mac_v67.py` & `event_queue_v383.py` (xóa `s.rx_sig_energy[e, idx] = 0.0` đồng thời với `s.rx_interf_energy[e, idx] = 0.0`).
- **Bản vá cụ thể (`CODE_BUG`):**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/layout_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/layout_v67.py
@@ -156,7 +156,7 @@
         "rx_interf_energy": ((r_n + (1+SOURCE_PHY_ACK_CAP) * r_n * r_n,), np.float32),
         "rx_rf_exposure_v383": ((r_n + (1+SOURCE_PHY_ACK_CAP) * r_n * r_n,), np.float32),
         "rx_interf_inst": ((r_n,), np.float32),
-        "rx_sig_energy": ((r_n,), np.float32),
+        "rx_sig_energy": ((r_n + (1+SOURCE_PHY_ACK_CAP) * r_n * r_n,), np.float32),
```
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
@@ -112,18 +112,21 @@
                         interference=wp.max(0.0,aggregate-desired_power)
                         idx=n+2*target*n+rx
                         s.rx_interf_energy[e,idx]+=interference*frame_dt
+                        s.rx_sig_energy[e,idx]+=desired_power*frame_dt
                 for k in range(ack_cap):
                     ack_index=target+k*n
                     if s.direct_ack_end[e,ack_index] == NEVER_US or int(s.direct_ack_dst[e,ack_index]) != rx:
                         continue
                     ch_index=target+(3 if k==0 else 4+k)*n
                     ch=int(s.dsdv_purge_due[e,ch_index])
                     aggregate=p_ch1 if ch == SOURCE_CH_0 else (p_ch6 if ch==SOURCE_CH_1 else p_ch11)
-                    interference=wp.max(0.0,aggregate-ack_tx_w_v383(dims,tx_p)*s.gain[e,target,rx])
+                    ack_desired=ack_tx_w_v383(dims,tx_p)*s.gain[e,target,rx]
+                    interference=wp.max(0.0,aggregate-ack_desired)
                     if k==0:
                         idx=n+(2*target+1)*n+rx
                     else:
                         idx=n+2*n*n+((k-1)*n+target)*n+rx
                     s.rx_interf_energy[e,idx]+=interference*frame_dt
+                    s.rx_sig_energy[e,idx]+=ack_desired*frame_dt
@@ -140,6 +143,12 @@
         s: NetworkBuffersV67, dims: SimDimsV67, e: int,
         tx: int, rx: int, kind: int, duration: int, noise_w: float,
     ) -> float:
         n=dims.n_radio
         frame=2*tx+kind if kind<=1 else 2*n+(kind-2)*n+tx
+        if dims.neighbor82_v377 != 0:
+            idx=n+frame*n+rx
+            dur=float(wp.max(1,duration))
+            return (s.rx_sig_energy[e,idx]/dur) / (noise_w + s.rx_interf_energy[e,idx]/dur)
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** `layout_v67.py` giữ nguyên 330 LOC; `source_overlap_v383.py <= 185 LOC`. Bảo toàn UavNetSim DSDV parity khi `neighbor82_v377 == 0`, đồng thời triệt tiêu giải mã xuyên blackout trong Neighbor82.
- **Non-Mocked Regression Test:**
```python
def test_x3_c20_neighbor82_sinr_cannot_tunnel_through_blackout_across_tick():
    net = build_neighbor82_net(device="cpu")
    sinr = run_frame_with_790us_blackout_and_10us_los(net)
    expected = (10.0 / 800.0) * net.tx_p * net.g_los / net.noise_w
    assert abs(sinr - expected) / max(expected, 1e-12) < 1e-3
```

---

### `[X3-C21]` [MEDIUM] [`CODE_BUG`] [`SHARED_CORE`] (`UNFIXED_IN_V386`)
**`busy_rf_w = max(p_ch1, p_ch6, p_ch11)` tính năng lượng thu/CCA xuyên kênh trực giao khi bật `source_multichannel`**

- **Nguyên nhân gốc (Root Cause):** `source_overlap_v383.py:99-100` lấy `wp.max(p_ch1, wp.max(p_ch6, p_ch11))` khi `source_multichannel != 0`, trừ năng lượng RX ngay cả khi lưu lượng nằm trên kênh trực giao mà radio `rx` không lắng nghe.
- **Vị trí sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:96-102`.
- **Bản vá cụ thể (`CODE_BUG`):**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
@@ -99,6 +99,18 @@
             if dims.radio_listen_energy != 0 and not rx_txing:
-                busy_rf_w = (p_ch1 + p_ch6 + p_ch11 if dims.source_multichannel == 0
-                             else wp.max(p_ch1, wp.max(p_ch6, p_ch11)))
+                if dims.source_multichannel == 0:
+                    busy_rf_w = p_ch1 + p_ch6 + p_ch11
+                else:
+                    rx_ch = int(SOURCE_CH_0)
+                    asl = int(s.active_slot[e, rx])
+                    if asl >= 0:
+                        rx_ch = int(s.q_expiry[e, rx, asl + 2 * dims.q_cap])
+                    elif int(s.q_count[e, rx]) > 0:
+                        rx_ch = int(s.q_expiry[e, rx, int(s.q_order[e, rx, 0]) + 2 * dims.q_cap])
+                    busy_rf_w = p_ch6 if rx_ch == SOURCE_CH_1 else (p_ch11 if rx_ch == SOURCE_CH_2 else p_ch1)
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`:** `source_overlap_v383.py` ~185 LOC (`<= 500 LOC`).
- **Non-Mocked Regression Test:**
```python
def test_x3_c21_multichannel_listen_energy_ignores_orthogonal_traffic():
    net = build_dsdv_net(device="cpu", source_multichannel=1, radio_listen_energy=1)
    set_radio_channel(net, radio=2, ch=SOURCE_CH_0)
    run_tx_on_channel(net, tx=0, rx=1, ch=SOURCE_CH_1, dur_us=800)
    assert int(net.data["rx_decoded_airtime_us"].numpy()[0, 2]) == 0
```

---

## Kiểm Soát Ngân Sách `<= 500 LOC/file` & Lộ Trình Triển Khai

| Module | LOC V386 | LOC dự kiến sau vá | Giới hạn `<= 500` | Các mục áp dụng |
|---|---:|---:|:---:|---|
| `kernels/inject_v67.py` | 536 | ~462 | ĐẠT (tách `inject_mule_v386.py`) | `X3-C04` |
| `kernels/inject_mule_v386.py` *(mới)* | 0 | ~108 | ĐẠT | `X3-C04` |
| `kernels/events_v67.py` | 483 | ~475 | ĐẠT (gộp timeout helper) | `X3-C03`, `X3-C05`, `X3-C13` |
| `kernels/event_finish_v383.py` | 300 | ~330 | ĐẠT | `X3-C05`, `X3-C13`, `X3-C17` |
| `kernels/event_queue_v383.py` | 418 | ~420 | ĐẠT | `X3-C08`, `X3-C10` (flag), `X3-C20` |
| `kernels/mac_storage_v383.py` | 228 | ~243 | ĐẠT | `X3-C01`, `X3-C19` |
| `kernels/mac_v67.py` | 315 | ~321 | ĐẠT | `X3-C17`, `X3-C20` |
| `kernels/source_overlap_v383.py` | 154 | ~185 | ĐẠT | `X3-C03`, `X3-C07`, `X3-C20`, `X3-C21` |
| `kernels/phy_v67.py` | 291 | ~291 | ĐẠT | `X3-C02` |
| `kernels/radio_energy_v383.py` | 61 | ~63 | ĐẠT | `X3-C03` |
| `kernels/mac_delivery_v383.py` | 261 | ~266 | ĐẠT | `X3-C12` |
| `kernels/routing_v312.py` | 323 | ~326 | ĐẠT | `X3-C15`, `X3-C18` (flag) |
| `kernels/reset_v67.py` | 291 | ~293 | ĐẠT | `X3-C09` |
| `kernels/dest_v341.py` | 91 | ~91 | ĐẠT | `X3-C16` |
| `kernels/ack_power_v373.py` | 41 | 41 | ĐẠT | `X3-C16` |
| `mission_v80.py` | 403 | ~410 | ĐẠT | `X3-C06`, `X3-C11` (flag), `X3-C16` |
| `mobility/rotary_energy.py` | 105 | ~112 | ĐẠT | `X3-C03` |
| `scripts/gpu/one_hop_energy_ledger_v386.py` | 67 | ~69 | ĐẠT | `X3-C03`, `X3-C16` |
| `scripts/gpu/one_hop_world_v365.py` | 227 | ~227 | ĐẠT | `X3-C16` |

- **Wave 0 (`CRITICAL` + `HIGH` Active Blockers):** `X3-C04`, `X3-C01`, `X3-C02`, `X3-C03`, `X3-C05`, `X3-C08`, `X3-C20`.
- **Wave 1 (`HIGH` Shared Core & Metrics):** `X3-C06`, `X3-C07`, `X3-C12`, `X3-C13`.
- **Wave 2 (`MEDIUM` Code Bugs + `RESEARCH_DESIGN` Ablation Switches):** `X3-C09`, `X3-C15`, `X3-C16`, `X3-C17`, `X3-C19`, `X3-C21`, cùng 4 config switches `X3-C10`, `X3-C11`, `X3-C14`, `X3-C18`.
