# BẢN THIẾT KẾ SỬA LỖI GỐC — PHASE 3 FIX ARCHITECT A (ĐỘC LẬP) — V385 DOMAIN W3 (NETWORKING, IEEE 802.11 CSMA/CA, PHY, DSDV & UAVNETSIM PARITY)

- **Vai trò:** Fix Architect A (Độc lập — Warp GPU Networking & CSMA/CA Remediation Engineer)
- **Nguồn sự thật duy nhất:** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v385_arbiter_reports/domainW3_arbiter.md`
- **Mã nguồn V385 đối chiếu (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v385/V385_FULL_SOURCE_ROOT_CAUSES_CPU_EVIDENCE_20261210/SOURCE`
- **Tham chiếu chuẩn:** Vendored `third_party/UavNetSim` (commit `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`) & IEEE 802.11-2020 DCF (CSMA/CA)
- **Phạm vi bao phủ:** **23/23 (100%)** lỗi đã xác nhận (`15 CONSENSUS_ACCEPTED`: `V385-W3-C01`..`C15` + `8 ARBITER_CONFIRMED`: `V385-W3-C16`..`C23`). Bỏ qua hoàn toàn `V385-W3-R01` (`ARBITER_REJECTED`).

---

## Nguyên Tắc Kiến Trúc & Ràng Buộc Kỹ Thuật V385

1. **Quy tắc module `<= 500 LOC`**:
   - `events_v67.py` hiện 480 LOC $\implies$ tách các hàm pha sự kiện của `C02` sang module mới `event_phases_v386.py` (~140 LOC) để `events_v67.py` giảm xuống ~360 LOC.
   - `inject_v67.py` hiện 537 LOC (đang vượt trần) $\implies$ tách `_pack_mule_tier_topk_v384` (và logic `C16`) sang `inject_mule_v386.py` (~100 LOC) để đưa `inject_v67.py` về ~450 LOC.
   - Mọi module sửa đổi khác (`mac_storage_v383.py`, `source_overlap_v383.py`, `radio_energy_v383.py`, `mac_delivery_v383.py`, `event_finish_v383.py`, `event_queue_v383.py`, `mac_v67.py`, `phy_v67.py`, `routing_v312.py`, `reset_v67.py`, `pdr_v251.py`, `runtime_v67.py`, `mission_v80.py`) đều được giữ chặt dưới 500 LOC.
2. **Bảo toàn ABI `NetworkBuffersV67` trên CUDA**: Không thêm bất kỳ `wp.array` descriptor mới nào vào struct `NetworkBuffersV67` (tái sử dụng khe `rx_lock_dur_us` cho `tx_union_us` ở `C05` và mở rộng đối xứng chiều 1D của `rx_sig_energy` ở `C19`).
3. **Không vá triệu chứng (Zero Band-Aids)**: Sửa tận gốc bất biến liên tầng (MAC queue $\leftrightarrow$ pending window $\leftrightarrow$ PDR cohort), bất biến DES (tách 4 pha sự kiện tại `t_min`), bất biến vật lý (bán song công, đối xứng kênh bit-for-bit, tích phân tín hiệu/nhiễu xuyên biên tick) và tính nhất quán với `UavNetSim-v1`.

---

## Bảng Tổng Hợp Kế Hoạch Sửa Lỗi (23/23)

| Mức độ | Danh sách mã lỗi | Số lượng |
| :--- | :--- | :---: |
| **P0 (CRITICAL)** | `V385-W3-C01` | 1 |
| **P1 (HIGH)** | `V385-W3-C02`, `C03`, `C04`, `C05`, `C06`, `C07`, `C08`, `C09`, `C16`, `C17`, `C18`, `C19` | 12 |
| **P2 (MEDIUM)** | `V385-W3-C10`, `C11`, `C12`, `C13`, `C14`, `C15`, `C20`, `C21`, `C22`, `C23` | 10 |
| **Tổng** | **`V385-W3-C01` .. `V385-W3-C23`** | **23** |

---

# PHẦN 1: CÁC LỖI ĐỒNG THUẬN (`CONSENSUS_ACCEPTED` — `V385-W3-C01` .. `V385-W3-C15`)

## [V385-W3-C01] Priority `PKT_E2E_ACK` eviction trong `_qpush_v67` làm kẹt `pending_valid=1` (deadlock 10 giây), tạo cohort PDR mồ côi và vô tác dụng trên GCS

- **Mức độ:** P0 (`CRITICAL`) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `INCOMPLETE_V385_FIX`
- **Nguyên nhân gốc rễ (Root Cause):**
  Cơ chế ưu tiên `PKT_E2E_ACK` trong `_qpush_v67` (`mac_storage_v383.py:78-100`) chỉ xóa gói `PKT_DATA` nạn nhân khỏi mảng hàng đợi MAC (`q_used`/`q_order`/`q_count`) mà phá vỡ 3 bất biến liên tầng:
  1. Không giải phóng cửa sổ in-flight `pending_valid[e, r, p_idx]` tại tầng tiêm gói (`inject_v67.py:96-105, 512-516`), khiến với `window_per_destination=1` đích bị khóa `dirty_dest=0` suốt `10 s` (blackhole 10 bước RL).
  2. Không hủy bản ghi `seq` trong vòng kiểm toán PDR (`pdr_seq_v308` / `pdr_seq`), tạo cohort mồ côi gây cộng oan vào `v313_censored_unreceived_at_reset` hoặc làm tràn `pdr_invalid`.
  3. Trên GCS (`r == dims.gcs_id`), hàng đợi chỉ chứa `PKT_E2E_ACK` (GCS không sinh `PKT_DATA`), nên vòng quét tìm nạn nhân `PKT_DATA` luôn thất bại (`victim_pos == -1`), khiến mọi `PKT_E2E_ACK` mới vẫn bị rớt khi GCS nghẽn.
- **Các file & hàm/kernel cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/pdr_v251.py:14-44` (thêm `@wp.func pdr_cancel_evicted_v386`)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:72-105` (`_qpush_v67`)

### Bản vá cụ thể (Unified Diff)

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/pdr_v251.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/pdr_v251.py
@@ -35,6 +35,28 @@
         s.pdr_seq[e, src, bucket] = seq
         s.pdr_expiry[e, src, bucket] = expiry
 
+    @wp.func
+    def pdr_cancel_evicted_v386(s: NetworkBuffersV67, e: int, src: int, seq: int, expiry: int):
+        """Gỡ bản ghi PDR cohort của gói DATA bị evict khỏi hàng đợi MAC trước khi phát.
+        Giữ nguyên pdr_gcs_offered (phản ánh mất gói thực) nhưng xóa khỏi vòng đệm live
+        để không tạo bản ghi mồ côi hay cộng oan v313_censored_unreceived_at_reset."""
+        if seq <= 0 or src < 0:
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
@@ -4,7 +4,7 @@
 from .frame_rf_v383 import _v337_main_tx_w
 from .source_overlap_v383 import _source_overlap_energy_v319, _source_frame_sinr_v319
 
-from .pdr_v251 import pdr_receive_v251, pdr_receive_source_v329
+from .pdr_v251 import pdr_receive_v251, pdr_receive_source_v329, pdr_cancel_evicted_v386
@@ -83,18 +83,55 @@
             # but it may not be starved behind entirely queued DATA.
             victim_pos = int(-1)
             victim_phys = int(-1)
+            st_r = int(s.state[e, r])
+            protect_head = (st_r == ST_DIFS or st_r == ST_BACKOFF) and int(s.active_slot[e, r]) < 0
             for p in range(cnt-1, -1, -1):
                 ph = int(s.q_order[e, r, p])
+                if protect_head and p == 0:
+                    continue
                 if (s.q_used[e, r, ph] != wp.uint8(0)
                         and int(s.q_type[e, r, ph]) == PKT_DATA
                         and ph != int(s.active_slot[e, r])):
                     victim_pos = p
                     victim_phys = ph
                     break
+            # Trên GCS (hoặc hàng đợi toàn PKT_E2E_ACK), đẩy gói E2E_ACK cũ nhất không active
+            # (ưu tiên cùng đích dst trước để bảo toàn ACK mới nhất) thay vì rớt mù quáng.
+            if victim_pos < 0:
+                for same_dst_pass in range(2):
+                    for p in range(cnt):
+                        if protect_head and p == 0:
+                            continue
+                        ph = int(s.q_order[e, r, p])
+                        if (s.q_used[e, r, ph] != wp.uint8(0)
+                                and int(s.q_type[e, r, ph]) == PKT_E2E_ACK
+                                and ph != int(s.active_slot[e, r])
+                                and (same_dst_pass == 1 or int(s.q_dst[e, r, ph]) == dst)):
+                            victim_pos = p
+                            victim_phys = ph
+                            break
+                    if victim_pos >= 0:
+                        break
             if victim_pos >= 0:
+                # Đồng bộ liên tầng: giải phóng pending_valid và gỡ PDR cohort nếu evict DATA tự sinh
+                if int(s.q_type[e, r, victim_phys]) == PKT_DATA and int(s.q_src[e, r, victim_phys]) == r and r < dims.n_uav:
+                    v_dst = int(s.q_dst[e, r, victim_phys])
+                    v_seq = int(s.q_seq[e, r, victim_phys])
+                    v_exp = int(s.q_expiry[e, r, victim_phys])
+                    w = dims.p_cap // dims.n_uav
+                    base = (v_dst if v_dst < r else (v_dst - 1)) * w
+                    for j in range(w):
+                        p_idx = base + j
+                        if (s.pending_valid[e, r, p_idx] != wp.uint8(0)
+                                and int(s.pending_seq[e, r, p_idx]) == v_seq
+                                and int(s.pending_dst[e, r, p_idx]) == v_dst):
+                            s.pending_valid[e, r, p_idx] = wp.uint8(0)
+                            s.pending_expiry[e, r, p_idx] = 0
+                            break
+                    if dims.enable_pdr_audit != 0 and v_dst == dims.gcs_id:
+                        pdr_cancel_evicted_v386(s, e, r, v_seq, v_exp)
                 s.q_used[e, r, victim_phys] = wp.uint8(0)
                 for p in range(victim_pos, cnt-1):
                     s.q_order[e, r, p] = s.q_order[e, r, p+1]
                 cnt -= 1
                 s.q_count[e, r] = wp.uint8(cnt)
-                wp.atomic_add(s.stats_drop, e, 1)  # real DATA eviction
+                wp.atomic_add(s.stats_drop, e, 1)
```

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:**
  - `pdr_v251.py` tăng từ 80 -> 102 LOC; `mac_storage_v383.py` tăng từ 209 -> 248 LOC (đều `<< 500 LOC`).
  - Không thêm mảng mới vào `NetworkBuffersV67`; giữ nguyên `pdr_gcs_offered` để phản ánh đúng mất gói E2E, nhưng loại bỏ hoàn toàn deadlock 10 s và censoring giả.
- **Thiết kế Regression Test (fail trên V385, pass sau sửa):**
```python
def test_v385_c01_priority_ack_eviction_releases_pending_pdr_and_handles_gcs():
    """(1) Lấp đầy hàng đợi q_cap=4 của UAV0 với DATA (slot cuối gửi GCS, pending_valid=1),
    sau đó đẩy PKT_E2E_ACK -> DATA bị evict phải lập tức giải phóng pending_valid=0,
    xóa seq khỏi pdr_seq_v308, và compute_dirty_dest_v67 phải trả dirty_dest=1 ở bước kế.
    (2) Lấp đầy hàng đợi GCS toàn PKT_E2E_ACK rồi đẩy PKT_E2E_ACK mới -> phải vào hàng đợi thành công."""
    net = build_neighbor82_net(q_cap=4, pdr_cohort_v308_optin=True, device="cpu")
    seq_evicted = fill_uav_queue_with_gcs_data_tail(net, uav=0)
    assert push_e2e_ack_via_delivery(net, rx=0, dst=1, seq=99) >= 0
    assert np.all(net.data["pending_valid"].numpy()[0, 0] == 0), "pending_valid bị kẹt deadlock 10s"
    assert seq_evicted not in net.data["pdr_seq_v308"].numpy()[0, 0], "PDR cohort mồ côi chưa bị gỡ"
    run_compute_dirty_dest(net)
    assert int(net.data["dirty_dest"].numpy()[0, 0, 6]) == 1
    fill_gcs_queue_with_e2e_acks(net)
    assert push_e2e_ack_via_delivery(net, rx=6, dst=0, seq=200) >= 0, "GCS không evict được E2E_ACK cũ"
```

---

## [V385-W3-C02] Vòng lặp sự kiện một lượt (`for r in range(dims.n_radio)`) tạo thiên lệch thứ tự theo chỉ số radio tại cùng mốc `t_min`

- **Mức độ:** P1 (`HIGH`) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `OPEN_UNFIXED_FROM_V382`
- **Nguyên nhân gốc rễ (Root Cause):**
  Trong `_step_v67_lane` (`events_v67.py:229-411`), hai vòng lặp `for r in range(dims.n_radio)` gộp chung các sự kiện đọc và ghi trạng thái kênh tại cùng một mốc thời gian `t_min` (listen poll, finish TX/ACK, start direct ACK, start TX, arm idle). Radio có chỉ số `r` nhỏ hơn đọc trạng thái kênh trước khi radio `r' > r` kết thúc phát sóng tại đúng `t_min`, làm phá vỡ tính đối xứng hoán vị UAV và thứ tự sự kiện DES chuẩn.
- **Các file & hàm/kernel cần sửa:**
  - Tạo mới `research/zhang_xue/src/zhang_xue/gpu/kernels/event_phases_v386.py` (~140 LOC) chứa 4 hàm pha DES rõ ràng.
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:229-411` (gọi tuần tự 4 pha, giảm tổng LOC của `events_v67.py` từ 480 xuống ~360 LOC).

### Bản vá cụ thể (Unified Diff)

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py
@@ -226,185 +226,20 @@
                 _source_overlap_energy_v384(s,dims,e,t_min,tx_p,cca_th)
             s.now[e] = t_min
             ev = ev + 1
-            for r in range(dims.n_radio):
-                ...  # 180 dòng trộn lẫn poll / finish / direct_ack / start / arm
+            # V385-W3-C02: Tách 4 pha DES tất định tại cùng mốc t_min (không thiên lệch chỉ số radio):
+            # Pha 1: Hoàn tất TẤT CẢ ST_TX, ST_TX_ACK, direct_ack_end == t_min để giải phóng kênh.
+            _phase1_finishes_v386(s, dims, e, t_min, noise_w, snr_th)
+            # Pha 2: Đánh giá TẤT CẢ listen_poll (1us/20us), DSDV purge/waiting, hello_due và wait_ack timeout.
+            _phase2_polls_and_timers_v386(s, dims, e, t_min, tx_p, cca_th)
+            # Pha 3: Khởi phát đồng thời TẤT CẢ direct_ack_due và ST_BACKOFF/ST_SIFS trên cùng snapshot ready_mask.
+            _phase3_starts_v386(s, dims, e, t_min, tx_p, cca_th, noise_w, snr_th)
+            # Pha 4: Arm các radio ST_IDLE sau khi trạng thái kênh tại t_min đã ổn định.
+            for r in range(dims.n_radio):
+                if s.radio_alive[e, r] != wp.uint8(0):
+                    _arm_idle_v67(s, dims, e, r, t_min, tx_p, cca_th)
```
*(Trong `event_phases_v386.py`: Pha 1 duyệt `for r in range(dims.n_radio)` chỉ gọi `_finish_tx_v67` và `_v316_finish_source_direct_ack`; Pha 2 duyệt `for r` xử lý `source_listen_poll_due`, `dsdv_purge_due`, `hello_due`, và `ST_WAIT_ACK`/`wait_ack_deadline` timeout; Pha 3 gọi `_prepare_starts_v93` **trước** khi bất kỳ direct ACK hay TX nào đổi state tại `t_min`, rồi khởi phát `direct_ack_due` và `ready_mask`.)*

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:**
  - `events_v67.py` giảm từ 480 -> ~360 LOC; `event_phases_v386.py` ~140 LOC (đều `<= 500 LOC`).
  - Không thay đổi cấu trúc bộ nhớ GPU; bảo đảm tính đối xứng tuyệt đối khi hoán vị chỉ số radio `r_i <-> r_j`.
- **Thiết kế Regression Test:**
```python
def test_v385_c02_tied_t_min_finish_vs_listen_poll_is_radio_id_invariant():
    """Tại t_min=500_000 us, radio A kết thúc ST_TX và radio B có source_listen_poll_due == 500_000.
    Chạy 2 trường hợp (A=4, B=1) và (A=1, B=4): cả hai phải cho kết quả Y HỆT nhau (B thấy kênh rảnh)."""
    res_1 = run_tied_finish_and_poll_scenario(tx_radio=4, poll_radio=1, t_tie_us=500_000)
    res_2 = run_tied_finish_and_poll_scenario(tx_radio=1, poll_radio=4, t_tie_us=500_000)
    assert res_1["poll_cleared"] is True and res_2["poll_cleared"] is True
    assert res_1["next_tx_start_us"] == res_2["next_tx_start_us"]
```

---

## [V385-W3-C03] Direct PHY ACK vi phạm bán song công (Half-Duplex) và tự gây nhiễu trên cùng một radio 802.11b

- **Mức độ:** P1 (`HIGH`) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `OPEN_UNFIXED_FROM_V382`
- **Nguyên nhân gốc rễ (Root Cause):**
  Chế độ `neighbor82_v377` kế thừa sidecar direct PHY ACK của `route_mode == 2` (`UavNetSim` SimPy quirk), cho phép một radio phát đồng thời `ST_TX` và `direct_ack_end` trên cùng 1 ăng-ten (`event_queue_v383.py:261-285`), đồng thời `_accumulate_rf_v383` (`source_overlap_v383.py:31, 36`) cộng ngược công suất khung chính và direct ACK của cùng 1 radio thành tự nhiễu RF và làm `tx_airtime` vượt quá `dt_s`.
- **Các file & hàm/kernel cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:261-285` (`_v316_start_source_direct_ack`)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:86-91` (`_busy_v67`)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:26-38` (`_accumulate_rf_v383`)

### Bản vá cụ thể (Unified Diff)

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py
@@ -270,6 +270,22 @@
         if dims.overlap_weighted_sinr_optin != 0:
             for rx in range(dims.n_radio):
                 if int(s.rx_lock[e, rx]) >= 0:
                     _flush_rx_interf_v307(s,e,rx,s.now[e])
         ack_index=tx+ack_slot*dims.n_radio
+        if dims.neighbor82_v377 != 0:
+            # V385-W3-C03: Ràng buộc bán song công vật lý cho Neighbor82: không phát direct ACK
+            # chồng lên ST_TX/ST_TX_ACK hoặc direct ACK khác trên cùng ăng-ten đơn kênh.
+            busy_until = int(-1)
+            if int(s.state[e, tx]) == ST_TX or int(s.state[e, tx]) == ST_TX_ACK:
+                if s.deadline[e, tx] > s.now[e]:
+                    busy_until = s.deadline[e, tx]
+            if dims.source_multichannel == 0:
+                for ok in range(SOURCE_PHY_ACK_CAP):
+                    if ok != ack_slot:
+                        oe = s.direct_ack_end[e, tx + ok * dims.n_radio]
+                        if oe != NEVER_US and oe > busy_until:
+                            busy_until = oe
+            if busy_until > s.now[e]:
+                s.direct_ack_due[e, ack_index] = busy_until + dims.sifs_us
+                return
         s.direct_ack_due[e,ack_index] = NEVER_US
         s.direct_ack_end[e,ack_index] = s.now[e]+TX_MAC_ACK_US
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py
@@ -88,6 +88,11 @@
     ) -> int:
         if int(s.state[e, r]) == ST_TX or int(s.state[e, r]) == ST_TX_ACK:
             return 1
+        if dims.neighbor82_v377 != 0:
+            for ack_slot in range(SOURCE_PHY_ACK_CAP):
+                ae = s.direct_ack_end[e, r + ack_slot * dims.n_radio]
+                if ae != NEVER_US and ae > s.now[e]:
+                    return 1
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
@@ -25,6 +25,9 @@
                 frame=2*target if kind==0 else (2*target+1 if kind==1 else 2*n+(kind-2)*n+target)
                 for other in range(n):
+                    if s.radio_alive[e, other] == wp.uint8(0):
+                        continue
+                    if dims.neighbor82_v377 != 0 and other == target:
+                        continue
                     power=float(0.0)
```

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:**
  - `event_queue_v383.py` 419 -> 435 LOC; `mac_v67.py` 316 -> 321 LOC; `source_overlap_v383.py` 155 -> 159 LOC.
  - Bảo toàn tuyệt đối parity với `UavNetSim` DSDV khi `neighbor82_v377 == 0`, đồng thời khôi phục vật lý half-duplex tuyệt đối (`tx_airtime <= dt_s`) cho `neighbor82_v377 == 1`.
- **Thiết kế Regression Test:**
```python
def test_v385_c03_neighbor82_direct_ack_enforces_half_duplex_and_zero_self_interference():
    """UAV0 đang ST_TX đến t=2000 us và nhận direct_ack_due=1010 us.
    Direct ACK phải hoãn đến 2000 + SIFS (2010 us), tổng tx_airtime không vượt dt_s
    và rx_rf_exposure_v383 không chứa thành phần tự nhiễu từ chính radio 0."""
    net = build_neighbor82_net(device="cpu")
    arm_overlapping_main_tx_and_direct_ack(net, radio=0, tx_end_us=2000, ack_due_us=1010)
    net.step(duration_us=2500, max_events=100, tx_power_w=0.1,
             cca_threshold_w=1e-12, noise_w=1e-13, snr_threshold=10.0)
    assert int(net.data["tx_airtime"].numpy()[0, 0]) <= 2500
    assert int(net.data["direct_ack_end"].numpy()[0, 0]) == NEVER_US  # đã hoàn tất sau 2010+304=2314
```

---

## [V385-W3-C04] `_v316_start_source_direct_ack` đóng băng/hủy ngay `ST_DIFS`/`ST_BACKOFF` của listener mà bỏ qua cơ chế `source_listen_poll_due` (`1 µs` / `20 µs`)

- **Mức độ:** P1 (`HIGH`) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `OPEN_UNFIXED_FROM_V382`
- **Nguyên nhân gốc rễ (Root Cause):**
  `_v316_start_source_direct_ack` (`event_queue_v383.py:305-317`) đóng băng ngay lập tức các listener đang ở `ST_DIFS`/`ST_BACKOFF` mà không đi qua máy trạng thái `source_listen_poll_due` (`1 µs` listen -> `20 µs` busy wait) như `_start_v67` (`mac_v67.py:251-258`) đã cài đặt để khớp `UavNetSim` `csma_ca.py:188-209`.
- **Các file & hàm/kernel cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:305-317`

### Bản vá cụ thể (Unified Diff)

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py
@@ -308,11 +308,17 @@
             rst = int(s.state[e,listener])
             if (rst == ST_DIFS or rst == ST_BACKOFF) and _busy_v67(
                 s,dims,e,listener,tx_p,cca_th
             ) != 0:
-                if rst == ST_BACKOFF:
-                    rem = s.deadline[e,listener] - s.now[e]
-                    s.backoff_rem[e,listener] = rem if rem > 0 else 0
-                    s.frozen[e,listener] = wp.uint8(1)
-                s.state[e,listener] = wp.int8(ST_IDLE)
-                s.deadline[e,listener] = NEVER_US
+                if dims.route_mode == 2:
+                    # Khớp _start_v67 (mac_v67.py:251-258) & UavNetSim csma_ca.py:188-209:
+                    # hẹn probe 1us; khi probe thấy bận sẽ đóng băng và đặt lịch busy-poll 20us.
+                    due = s.now[e] + 1
+                    if due < s.source_listen_poll_due[e, listener]:
+                        s.source_listen_poll_due[e, listener] = due
+                else:
+                    if rst == ST_BACKOFF:
+                        rem = s.deadline[e,listener] - s.now[e]
+                        s.backoff_rem[e,listener] = rem if rem > 0 else 0
+                        s.frozen[e,listener] = wp.uint8(1)
+                    s.state[e,listener] = wp.int8(ST_IDLE)
+                    s.deadline[e,listener] = NEVER_US
```

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:**
  - `event_queue_v383.py` 435 -> 442 LOC (`<= 500 LOC`).
  - Thống nhất hoàn toàn hành vi cảm biến kênh của DATA, HELLO và Direct PHY ACK trong `route_mode == 2`; kết hợp với `C02` (Pha 3), một nút hết backoff đúng tại `t_min` không bị direct ACK chạy trước hủy trái phép.
- **Thiết kế Regression Test:**
```python
def test_v385_c04_direct_ack_uses_1us_listen_and_20us_busy_poll():
    """UAV2 đang ST_BACKOFF (deadline=t+100 us) khi UAV0 bắt đầu Direct PHY ACK tại t=500 us.
    Tại t=500 us, source_listen_poll_due[2] phải được đặt = 501 us; sau bước tới t=502 us,
    UAV2 bị freeze và source_listen_poll_due[2 + n_radio] phải = 521 us (chu kỳ 20 us)."""
    net = build_neighbor82_net(device="cpu")
    arm_direct_ack_with_backoff_listener(net, ack_tx=0, ack_due=500, listener=2, backoff_end=600)
    net.step(duration_us=502, max_events=50, tx_power_w=0.1,
             cca_threshold_w=1e-12, noise_w=1e-13, snr_threshold=10.0)
    assert int(net.data["frozen"].numpy()[0, 2]) == 1
    assert int(net.data["source_listen_poll_due"].numpy()[0, 2 + 7]) == 521
```

---

## [V385-W3-C05] Xung đột giữa `total_us` cộng dồn trong `radio_energy_v383.py:39` và `rx_decoded_airtime_us` hợp nhất (union) làm trừ lẹm năng lượng Listen

- **Mức độ:** P1 (`HIGH`) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `BRAND_NEW_BUG`
- **Nguyên nhân gốc rễ (Root Cause):**
  Trong `source_overlap_v383.py:67, 86-102`, `rx_decoded_airtime_us` được tích lũy chỉ trên những khoảng `not rx_txing` (hợp nhất thời gian không phát = `dt_s - tx_union_s`). Tuy nhiên `debit_actual_radio_v383` (`radio_energy_v383.py:39`) lại tính `listen_s = max(0.0, dt_s - float(total_us) * 1e-6)` bằng `total_us` cộng dồn (vốn lớn hơn `tx_union_us` mỗi khi có chồng lấn TX/ACK trong DSDV mode-2), cắt lẹm cả `listen_s` lẫn `decoded_s`.
- **Các file & hàm/kernel cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:96-103`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:137-146` (zero-out đầu cửa sổ)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:38-45`

### Bản vá cụ thể (Unified Diff)
Tận dụng mảng `s.rx_lock_dur_us[e, rx]` vốn **hoàn toàn không được dùng trong `route_mode == 2`** (`rx_lock == -1`) để tích lũy chính xác `tx_union_us` (mỗi khi `rx_txing` là `True` trong `_source_overlap_energy_v384`, cộng `dt`) — **0 thay đổi ABI `NetworkBuffersV67`**!

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
@@ -95,6 +95,9 @@
                         elif ch == SOURCE_CH_2:
                             p_ch11+=rx_ack
+            if dims.route_mode == 2 and rx_txing:
+                # V385-W3-C05: Tích lũy hợp nhất thời gian phát (tx_union_us) vào rx_lock_dur_us
+                # (vốn không dùng khi route_mode==2) để ngân sách listen_s khớp chính xác với rx_decoded_airtime_us.
+                s.rx_lock_dur_us[e, rx] += dt
             if dims.radio_listen_energy != 0 and not rx_txing:
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py
@@ -143,6 +143,8 @@
             s.rx_decoded_airtime_us[e, r] = 0
+            if dims.route_mode == 2:
+                s.rx_lock_dur_us[e, r] = 0
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
@@ -36,8 +36,10 @@
         joules+=net.data_extra_energy_j[e,u]
     joules+=(ack_tx_w_v383(dims,net.tx_power_current[e])-net.tx_power_current[e])*5.e-6*float(ack_us)
     if dims.radio_listen_energy!=0:
-        listen_s=wp.max(0.0,dt_s-float(total_us)*1.e-6)
+        # V385-W3-C05: Dùng thời gian phát hợp nhất (tx_union_us) ở mode-2 thay vì total_us cộng dồn.
+        tx_wall_us = net.rx_lock_dur_us[e, u] if dims.route_mode == 2 else total_us
+        listen_s=wp.max(0.0,dt_s-float(tx_wall_us)*1.e-6)
         # In mode-2 this is union-merged CCA-busy RX exposure, not merely
         # successful PHY decode time. Keep key for checkpoint ABI.
         decoded_s=wp.min(listen_s,wp.max(0.0,float(net.rx_decoded_airtime_us[e,u])*1.e-6))
```

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:**
  - `radio_energy_v383.py` 57 -> 59 LOC; 0 thay đổi ABI struct.
  - Bất biến tường thời gian được khôi phục tuyệt đối: `tx_wall_us + rx_decoded_airtime_us <= dt_s * 1e6` trong cả DSDV chồng lấn lẫn Neighbor82 bán song công.
- **Thiết kế Regression Test:**
```python
def test_v385_c05_listen_energy_uses_union_tx_time_not_additive_total_us():
    """Trong DSDV mode-2 (dt_s=1.0 s), radio 0 có 500 ms ST_TX trùng hoàn toàn 200 ms direct ACK
    (total_us=700_000, tx_union_us=500_000) và 500 ms còn lại bận CCA (rx_decoded_airtime_us=500_000).
    Năng lượng listen phải đúng bằng rx_w * 0.5 s (không bị cắt xuống 0.3 s)."""
    net = build_dsdv_net(radio_listen_energy=True, device="cpu")
    net.data["tx_airtime"].numpy()[0, 0] = 700_000
    net.data["rx_lock_dur_us"].numpy()[0, 0] = 500_000
    net.data["rx_decoded_airtime_us"].numpy()[0, 0] = 500_000
    listen_j = run_debit_actual_radio(net, dt_s=1.0, idle_w=0.1, rx_w=0.4)[0, 0]
    assert np.isclose(listen_j, 0.4 * 0.5, atol=1e-6), f"Bị cắt lẹm listen_j: {listen_j}"
```

---

## [V385-W3-C06] `_accumulate_rf_v383` và `_source_overlap_energy_v384` bỏ qua kiểm tra `s.radio_alive[e, other]`

- **Mức độ:** P1 (`HIGH`) | **Reachability:** `SHARED_CORE` | **V385_Status:** `BRAND_NEW_BUG`
- **Nguyên nhân gốc rễ (Root Cause):**
  Khi tách logic tích lũy phơi nhiễm RF sang `source_overlap_v383.py`, vòng lặp `for other in range(n):` tại dòng 26–38 (`_accumulate_rf_v383`) và dòng 71–95 (`_source_overlap_energy_v384`) không lọc `s.radio_alive[e, other] == wp.uint8(0)` (và `target` chết ở dòng 15, 103). Radio bị tắt giữa lúc `ST_TX` không bao giờ gọi `_finish_tx_v67` do `events_v67.py:195, 230` bỏ qua radio chết, tạo nguồn phát "bóng ma" gây nhiễu vô hạn.
- **Các file & hàm/kernel cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:15-38, 71-106`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:140-165` (dọn sạch `ST_TX`/`direct_ack_end` nếu radio vừa chết đầu cửa sổ)

### Bản vá cụ thể (Unified Diff)

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
@@ -13,6 +13,8 @@
         n=dims.n_radio
         cap=SOURCE_PHY_ACK_CAP if dims.route_mode == 2 else 1
         for target in range(n):
+            if s.radio_alive[e, target] == wp.uint8(0):
+                continue
             for kind in range(1+cap):
@@ -69,6 +71,8 @@
             p_ch6=float(0.0)
             p_ch11=float(0.0)
             for other in range(n):
+                if s.radio_alive[e, other] == wp.uint8(0):
+                    continue
                 main_w=_v337_main_tx_w(s,dims,e,other,tx_p)
@@ -101,6 +105,8 @@
             for target in range(n):
-                if target == rx:
+                if target == rx or s.radio_alive[e, target] == wp.uint8(0):
                     continue
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py
@@ -145,6 +145,14 @@
             if s.radio_alive[e, r] == wp.uint8(0):
+                # Dọn sạch trạng thái phát treo khi radio tắt giữa hai cửa sổ MAC
+                s.state[e, r] = wp.int8(ST_IDLE)
+                s.deadline[e, r] = NEVER_US
+                if dims.route_mode == 2:
+                    for ack_k in range(SOURCE_PHY_ACK_CAP):
+                        s.direct_ack_due[e, r + ack_k * dims.n_radio] = NEVER_US
+                        s.direct_ack_end[e, r + ack_k * dims.n_radio] = NEVER_US
                 continue
```

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:**
  - Chỉ thêm 6 dòng lọc `radio_alive`, không ảnh hưởng radio sống; nhất quán 100% với `_sum_interf_v67` và `_busy_v67`.
- **Thiết kế Regression Test:**
```python
def test_v385_c06_dead_radio_in_st_tx_emits_zero_rf_exposure_and_zero_rx_listen():
    """Đặt UAV0 ở ST_TX rồi tắt radio_alive[0,0]=0 mà KHÔNG xóa gain.
    Chạy step -> rx_rf_exposure_v383 từ UAV0 phải bằng 0 và rx_decoded_airtime_us của UAV1 == 0."""
    net = build_neighbor82_net(radio_listen_energy=True, device="cpu")
    set_link_gain(net, tx=0, rx=1, gain=1e-5)
    net.data["state"].numpy()[0, 0] = ST_TX
    net.data["deadline"].numpy()[0, 0] = 50_000
    net.data["radio_alive"].numpy()[0, 0] = 0
    net.step(duration_us=10_000, max_events=50, tx_power_w=0.1,
             cca_threshold_w=1e-12, noise_w=1e-13, snr_threshold=10.0)
    assert int(net.data["rx_decoded_airtime_us"].numpy()[0, 1]) == 0
    assert float(net.data["rx_rf_exposure_v383"].numpy()[0].max()) == 0.0
```

---

## [V385-W3-C07] Vi phạm đối xứng kênh vật lý (Reciprocity `G(i,j) != G(j,i)`) trong phép dò tia `float32` ở `compute_channel_gain_v67`

- **Mức độ:** P1 (`HIGH`) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `OPEN_UNFIXED_FROM_V382`
- **Nguyên nhân gốc rễ (Root Cause):**
  `_compute_channel_gain_v67_lane` (`phy_v67.py:171-238`) dò tia độc lập theo chiều `i -> j` cho luồng `(e, i)` và `j -> i` cho luồng `(e, j)`. Phép cắt hộp Liang–Barsky trên `float32` (`rect_geometry_v234.py:44-75`) không đối xứng bit-for-bit khi đảo đầu mút trên các tia tiếp xúc sát mép tòa nhà (đã tái lập trực tiếp bởi Trọng tài tại `p_i=[439.05, 502.05, 71.85]`, `p_j=[504.70, 466.70, 76.90]`: `hit(i->j)=1`, `hit(j->i)=0`).
- **Các file & hàm/kernel cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:185-227` (`_compute_channel_gain_v67_lane`)

### Bản vá cụ thể (Unified Diff)

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
@@ -185,26 +185,33 @@
             if _in_blackout_v67(xj, yj, grid_w, cell_size_m, blackout_xy, n_bo, blackout_r, e * bo_stride, bo_stride, blackout_shape_id) == 1:
                 gain[e, i, j] = 0.0
                 continue
-            dx, dy, dz = xj - xi, yj - yi, zj - zi
+            # V385-W3-C07: Chuẩn hóa chiều tia min(i,j) -> max(i,j) để đảm bảo đối xứng kênh
+            # G(i,j) == G(j,i) bit-for-bit trong float32 mà vẫn giữ row-ownership race-free.
+            if i < j:
+                xa, ya, za = xi, yi, zi
+                xb, yb, zb = xj, yj, zj
+            else:
+                xa, ya, za = xj, yj, zj
+                xb, yb, zb = xi, yi, zi
+            dx, dy, dz = xb - xa, yb - ya, zb - za
             dist = wp.max(1.0, wp.sqrt(dx * dx + dy * dy + dz * dz))
             n_blocks = int(0)
             a = dx * dx + dy * dy
             roof_db = float(0.0)
             horizontal = wp.sqrt(a)
             for b in range(n_bld):
                 bx, by, br, bh = buildings[e * b_stride + b, 0], buildings[e * b_stride + b, 1], buildings[e * b_stride + b, 2], buildings[e * b_stride + b, 3]
                 if obstacle_model_id == 3:
                     if bh < 0.0:
-                        roof_db = wp.max(roof_db, _roof_loss_rect_v250(xi,yi,zi,dx,dy,dz,horizontal,bx,by,br,-bh,_rectangle_height_v251(buildings,e*b_stride+b)))
+                        roof_db = wp.max(roof_db, _roof_loss_rect_v250(xa,ya,za,dx,dy,dz,horizontal,bx,by,br,-bh,_rectangle_height_v251(buildings,e*b_stride+b)))
                     continue
                 if bh < 0.0:
-                    if _segment_hits_rect3d_height_v251(xi,yi,zi,xj,yj,zj,bx,by,br,-bh,_rectangle_height_v251(buildings,e*b_stride+b))!=0:
+                    if _segment_hits_rect3d_height_v251(xa,ya,za,xb,yb,zb,bx,by,br,-bh,_rectangle_height_v251(buildings,e*b_stride+b))!=0:
                         n_blocks += 1
                         if obstacle_model_id != 1:
                             break
                     continue
-                fx, fy = xi - bx, yi - by
+                fx, fy = xa - bx, ya - by
                 if a < 1.0e-9:
-                    if fx * fx + fy * fy <= br * br and wp.min(zi, zj) <= bh and wp.max(zi, zj) >= 0.0:
+                    if fx * fx + fy * fy <= br * br and wp.min(za, zb) <= bh and wp.max(za, zb) >= 0.0:
                         n_blocks += 1
                         if obstacle_model_id != 1:
                             break
@@ -219,7 +226,7 @@
                 t_lo = wp.max(0.0, wp.min((-bb - sd) / (2.0 * a), (-bb + sd) / (2.0 * a)))
                 t_hi = wp.min(1.0, wp.max((-bb - sd) / (2.0 * a), (-bb + sd) / (2.0 * a)))
                 if t_lo <= t_hi:
-                    z_lo, z_hi = zi + t_lo * dz, zi + t_hi * dz
+                    z_lo, z_hi = za + t_lo * dz, za + t_hi * dz
```

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:**
  - `phy_v67.py` 279 -> 286 LOC; giữ nguyên row ownership không race; khớp tuyệt đối `compute_channel_gain_v67_np`.
- **Thiết kế Regression Test:**
```python
def test_v385_c07_grazing_edge_reciprocity_bit_for_bit():
    """Dùng đúng phản ví dụ Trọng tài đã xác lập trên np.float32:
    tòa nhà (500,500,20,-20,75), p_i=[439.05,502.05,71.85], p_j=[504.70,466.70,76.90].
    Trên V385 cũ gain[0,0,1] != gain[0,1,0]; sau sửa phải bằng nhau bit-for-bit."""
    pos = np.array([[[439.05, 502.05, 71.85], [504.70, 466.70, 76.90]]], dtype=np.float32)
    blds = np.array([[500.0, 500.0, 20.0, -20.0, 75.0]], dtype=np.float32)
    g = run_warp_channel_gain(pos, blds, obstacle_model_id=4, device="cpu")
    assert g[0, 0, 1] == g[0, 1, 0], f"Bất đối xứng kênh: {g[0,0,1]} != {g[0,1,0]}"
```

---

## [V385-W3-C08] `_deliver_data_v67` dùng điều kiện đơn điệu `int(np_v) > old_pos` trên thang Q8 khi `aoi_ewma != 0` làm chặn bằng chứng tươi và thổi phồng `max_gain` 256×

- **Mức độ:** P1 (`HIGH`) | **Reachability:** `SHARED_CORE` | **V385_Status:** `OPEN_UNFIXED_FROM_V382`
- **Nguyên nhân gốc rễ (Root Cause):**
  Tại `mac_delivery_v383.py:181-203`, dù nhánh `if dims.aoi_ewma != 0:` phía trên (dòng 156–162) đã chấp nhận bản ghi tươi theo `gen > old_g` (`new_info = 1`), dòng 181 lại kiểm tra thêm `(int(np_v) > old_pos or int(nn_v) > old_neg)` (vốn chỉ đúng cho bộ đếm nguyên không suy giảm) và dòng 196–198 cộng trực tiếp chênh lệch fixed-point Q8 (`×256`) vào `gcs_max_gain_v364`/`peer_max_gain_v364`.
- **Các file & hàm/kernel cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:181-203` (`_deliver_data_v67`)

### Bản vá cụ thể (Unified Diff)

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py
@@ -178,25 +178,37 @@
-                if new_info != 0 and (int(np_v) > old_pos or int(nn_v) > old_neg):
+                # V385-W3-C08: Phân nhánh rõ Q8 EWMA (aoi_ewma != 0) và raw count (aoi_ewma == 0).
+                # Trong Q8 EWMA, quan sát mới (gen > old_g) có thể giảm giá trị do suy giảm exp(-eta*dt)
+                # nhưng vẫn là bằng chứng tươi; gain phải giải lượng tử hóa /256 để tránh thổi phồng 256x.
+                accept_novel = (new_info != 0) if dims.aoi_ewma != 0 else (
+                    new_info != 0 and (int(np_v) > old_pos or int(nn_v) > old_neg)
+                )
+                if accept_novel:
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
                     if gain_counts > 0:
                         if rx == dims.gcs_id:
                             wp.atomic_add(s.gcs_max_gain_v364, e, gain_counts)
                         else:
                             wp.atomic_add(s.peer_max_gain_v364, e, gain_counts)
```

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:**
  - `mac_delivery_v383.py` 262 -> 274 LOC (`<= 500 LOC`).
  - Nhánh `aoi_ewma == 0` (`zhang_max_fusion_v364=True`) giữ nguyên bit-for-bit; nhánh `aoi_ewma != 0` hết rớt bằng chứng tươi bị suy giảm và hết lạm phát 256×.
- **Thiết kế Regression Test:**
```python
def test_v385_c08_ewma_q8_decayed_fresh_evidence_counted_and_uninflated():
    """Với aoi_ewma=True (Q8=256):
    (1) Gói 1: gen=10, pos_q8=2560 (10.0) -> gcs_novel=1, gcs_max_gain=10 (không phải 2560).
    (2) Gói 2: gen=60, pos_q8=1536 (6.0 < 10.0 do suy giảm EWMA) -> gcs_novel phải tăng lên 2."""
    net = build_neighbor82_net(aoi_ewma=True, aoi_eta=0.02, device="cpu")
    deliver_single_cell_data_to_gcs(net, cid=0, gen=10, pos_q8=2560, neg_q8=0)
    assert int(net.data["gcs_novel_evidence_v362"].numpy()[0]) == 1
    assert int(net.data["gcs_max_gain_v364"].numpy()[0]) == 10
    deliver_single_cell_data_to_gcs(net, cid=0, gen=60, pos_q8=1536, neg_q8=0)
    assert int(net.data["gcs_novel_evidence_v362"].numpy()[0]) == 2
```

---

## [V385-W3-C09] `GPUWorldV80Params.validate()` khóa cứng Neighbor82, Power Control và Radio Listen Energy ở `device == 'cpu'` và cấm `source_dynamic_phy_v330`

- **Mức độ:** P1 (`HIGH`) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `OPEN_UNFIXED_FROM_V382`
- **Nguyên nhân gốc rễ (Root Cause):**
  Các rào chắn pilot lịch sử trong `GPUWorldV80Params.validate()` (`mission_v80.py:48-102`) vẫn từ chối `device != 'cpu'` và `source_dynamic_phy_v330=True` cho `neighbor82_v377`, `hello_power_control_v337`, `data_power_control_v343`, `ack_power_w_v373`, `gcs_hello_power_w_v373`, và `radio_listen_energy_v345`, chặn hoàn toàn việc huấn luyện GPU CUDA và mô phỏng kênh động.
- **Các file & hàm/kernel cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:48-103` (`GPUWorldV80Params.validate`)

### Bản vá cụ thể (Unified Diff)

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
@@ -47,12 +47,11 @@
         if self.neighbor82_v377 and (
                 self.hello90_only_v369 or not self.obs_schema_v2 or
-                self.device!='cpu' or self.routing_profile not in ('dsdv','neighbor82') or
-                not self.hello_power_control_v337 or
-                self.source_dynamic_phy_v330):
-            raise ValueError("V377 neighbor82 requires CPU, 20B decoded HELLO telemetry, source-compatible MAC, Zhang actor")
+                self.routing_profile not in ('dsdv','neighbor82') or
+                not self.hello_power_control_v337):
+            raise ValueError("V377 neighbor82 requires 20B decoded HELLO telemetry, source-compatible MAC, Zhang actor")
@@ -62,25 +61,22 @@
-        if self.hello_power_control_v337 and (self.routing_profile not in ('dsdv','neighbor82') or self.source_dynamic_phy_v330 or self.tx_power_w!=0.1):
-            raise ValueError('HELLO power requires mode-2 packet MAC (DSDV or Neighbor82), 0.1W reference and V330 disabled')
+        if self.hello_power_control_v337 and (self.routing_profile not in ('dsdv','neighbor82') or self.tx_power_w!=0.1):
+            raise ValueError('HELLO power requires mode-2 packet MAC (DSDV or Neighbor82) and 0.1W reference')
         if (type(self.ack_power_w_v373) not in (float,int) or
             not math.isfinite(self.ack_power_w_v373) or
             not 0.025 <= self.ack_power_w_v373 <= 0.5):
             raise ValueError('V373 ack_power_w_v373 must be in [0.025,0.5] W')
         if self.ack_power_w_v373 != 0.1 and (
             not self.hello_power_control_v337 or
-            not self.data_power_control_v343 or self.device != 'cpu' or
-            self.source_dynamic_phy_v330):
-            raise ValueError('V373 ACK opt-in requires CPU HELLO/DATA power controls, no moving PHY')
+            not self.data_power_control_v343):
+            raise ValueError('V373 ACK opt-in requires HELLO/DATA power controls')
         if (type(self.gcs_hello_power_w_v373) not in (float,int) or
             not math.isfinite(self.gcs_hello_power_w_v373) or
             not 0.025<=self.gcs_hello_power_w_v373<=0.5):
             raise ValueError('V373 GCS HELLO power must be in [0.025,0.5] W')
         if self.gcs_hello_power_w_v373!=.1 and (
-            not self.hello_power_control_v337 or self.device!='cpu' or
-            self.source_dynamic_phy_v330):
-            raise ValueError('V373 GCS HELLO opt-in requires CPU DSDV RF control')
+            not self.hello_power_control_v337):
+            raise ValueError('V373 GCS HELLO opt-in requires mode-2 RF control')
         if type(self.radio_listen_energy_v345) is not bool:
             raise ValueError("V345 radio listen switch must be boolean")
         if self.radio_listen_energy_v345:
-            if not self.data_power_control_v343 or self.device!="cpu":
-                raise ValueError("V345 radio listen model requires V343 CPU opt-in")
+            if not self.data_power_control_v343:
+                raise ValueError("V345 radio listen model requires V343 opt-in")
@@ -93,10 +89,10 @@
-        if self.data_power_control_v343 and (not self.hello_power_control_v337 or self.device!="cpu"):
-            raise ValueError("V343 DATA power CPU pilot requires V337 HELLO control (CUDA parity untested)")
+        if self.data_power_control_v343 and not self.hello_power_control_v337:
+            raise ValueError("V343 DATA power requires V337 HELLO control")
         if type(self.source_dynamic_phy_v330) is not bool:
             raise ValueError("source_dynamic_phy_v330 must be bool")
         if self.source_dynamic_phy_v330 and (
-            self.device != "cpu" or not self.zhang_reward_no_shield or
-            self.routing_profile != "dsdv" or self.obstacle_model != "uavnetsim_a2a"
+            not self.zhang_reward_no_shield or
+            self.routing_profile not in ("dsdv", "neighbor82") or self.obstacle_model != "uavnetsim_a2a"
         ):
-            raise ValueError("V330 moving PHY is CPU-only, Zhang no-shield, UavNetSim A2A and DSDV")
+            raise ValueError("V330 moving PHY requires Zhang no-shield, UavNetSim A2A and DSDV/Neighbor82")
```

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:**
  - `mission_v80.py` giữ nguyên ~400 LOC (`<= 500 LOC`).
  - Yêu cầu kiểm định kèm test parity CPU vs CUDA trên cùng seed (đã bảo đảm tính tất định nhờ `C02` + `C07`).
- **Thiết kế Regression Test:**
```python
@pytest.mark.parametrize("device", ["cpu"] + (["cuda:0"] if wp.is_cuda_available() else []))
def test_v385_c09_neighbor82_power_and_moving_phy_validate_on_cpu_and_cuda(device):
    """Kiểm tra Neighbor82 + V337/V343/V345/V373 + V330 vượt validate() và chạy 2 bước không lỗi."""
    params = GPUWorldV80Params(
        num_envs=2, device=device, routing_profile="neighbor82", neighbor82_v377=True,
        obs_schema_v2=True, hello_power_control_v337=True, data_power_control_v343=True,
        ack_power_w_v373=0.5, gcs_hello_power_w_v373=0.5, radio_listen_energy_v345=True,
        radio_idle_power_w_v345=0.1, radio_rx_power_w_v345=0.3,
        zhang_force_action=True, zhang_reward_no_shield=True,
        obstacle_model="uavnetsim_a2a", source_dynamic_phy_v330=True,
    )
    params.validate()
    world = OneHopMissionWorldV365(params)
    world.reset()
    world.step(np.zeros((2, 6, 2), np.float32), np.zeros((2, 6), np.int32))
    assert np.all(world.buffers["failed"].numpy() == 0)
```

---

## [V385-W3-C10] Bộ đếm DSDV `waiting_list` 600 ms (`dsdv_purge_due[e, r + dims.n_radio]`) vẫn được cài đặt và kích hoạt no-op trong Neighbor82

- **Mức độ:** P2 (`MEDIUM`) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `INCOMPLETE_V385_FIX`
- **Nguyên nhân gốc rễ (Root Cause):**
  `reset_v67.py:137-139` tắt `dsdv_purge_due[e, r]` khi `dims.neighbor82_v377 != 0` nhưng quên thêm điều kiện `and dims.neighbor82_v377 == 0` cho `dsdv_purge_due[e, r + dims.n_radio]` (`DSDV_WAITING_POLL_US = 600_000 µs`), phát sinh 14.000 sự kiện rỗng/episode/world và tiêu tốn ngân sách `max_events`.
- **Các file & hàm/kernel cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:139`

### Bản vá cụ thể (Unified Diff)

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py
@@ -136,5 +136,7 @@
             s.hello_pending[e, r] = wp.uint8(0)
             s.dsdv_purge_due[e, r] = (DSDV_PURGE_US if dims.route_mode == 2 and dims.neighbor82_v377 == 0
                                      else NEVER_US)  # V379: no unused DSDV purge events in Neighbor82
-            s.dsdv_purge_due[e, r + dims.n_radio] = DSDV_WAITING_POLL_US if dims.route_mode == 2 else NEVER_US
+            s.dsdv_purge_due[e, r + dims.n_radio] = (
+                DSDV_WAITING_POLL_US if dims.route_mode == 2 and dims.neighbor82_v377 == 0 else NEVER_US
+            )
```

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:** `reset_v67.py` 292 -> 294 LOC; giảm số sự kiện dư thừa trong Neighbor82, giữ nguyên DSDV thuần.
- **Thiết kế Regression Test:**
```python
def test_v385_c10_neighbor82_disables_600ms_waiting_poll_timer():
    """Sau reset Neighbor82, toàn bộ dsdv_purge_due[:, n_radio:2*n_radio] phải == NEVER_US."""
    net = build_neighbor82_net(device="cpu")
    net.reset()
    assert np.all(net.data["dsdv_purge_due"].numpy()[0, 7:14] == NEVER_US)
```

---

## [V385-W3-C11] Lệch pha `328 µs` giữa `hello_rx_at_us` (mốc bắt đầu phát) và `route_expiry` (mốc kết thúc nhận + `ROUTE_TTL_US`)

- **Mức độ:** P2 (`MEDIUM`) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `OPEN_UNFIXED_FROM_V382`
- **Nguyên nhân gốc rễ (Root Cause):**
  `_v377_receive_neighbor_only` (`routing_v312.py:288, 293`) đặt `route_expiry = s.now[e] + ROUTE_TTL_US` (`t_end + ROUTE_TTL_US`), nhưng lại chép `hello_rx_at_us = s.hello_active_at_us[e, tx]` (`t_start`), tạo cửa sổ bất nhất `328 µs` trong đó mặt nạ hành động `one_hop_world_v365.py:52` chặn láng giềng trong khi MAC vẫn coi tuyến còn sống.
- **Các file & hàm/kernel cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py:292-295` (`_v377_receive_neighbor_only`)

### Bản vá cụ thể (Unified Diff)

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py
@@ -290,6 +290,7 @@
         s.route_seq[e,rx,tx] = wp.int32(fresh_seq)
         if dims.enable_peer_telemetry != 0 and s.hello_active_at_us[e,tx]>=0:
-            s.hello_rx_at_us[e,rx,tx]=s.hello_active_at_us[e,tx]
+            # V385-W3-C11: Thống nhất mốc hoàn tất nhận s.now[e] với route_expiry (0 us lệch pha).
+            s.hello_rx_at_us[e,rx,tx]=s.now[e]
             for k in range(4):
                 s.hello_rx_pose[e,rx,tx,k]=s.hello_active_pose[e,tx,k]
```

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:** `routing_v312.py` 324 -> 325 LOC; khớp tuyệt đối điều kiện sống giữa `one_hop_world_v365.py:52` và `route_expiry`.
- **Thiết kế Regression Test:**
```python
def test_v385_c11_neighbor82_hello_rx_at_us_zero_skew_with_route_expiry():
    """Phát HELLO82 (328 us) từ UAV0 lúc t=1000 us -> UAV1 nhận xong tại t=1328 us.
    Kiểm tra route_expiry - hello_rx_at_us == ROUTE_TTL_US (0 us lệch)."""
    net = build_neighbor82_net(device="cpu")
    deliver_hello82_over_air(net, tx=0, rx=1, start_us=1000)
    rx_at = int(net.data["hello_rx_at_us"].numpy()[0, 1, 0])
    exp = int(net.data["route_expiry"].numpy()[0, 1, 0])
    assert rx_at == 1328 and exp - rx_at == ROUTE_TTL_US
```

---

## [V385-W3-C12] Mặc định `cw_inclusive_upper = 1` rút backoff trong `[0, CW]` thay vì `[0, CW - 1]` của `UavNetSim`

- **Mức độ:** P2 (`MEDIUM`) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `OPEN_UNFIXED_FROM_V382`
- **Nguyên nhân gốc rễ (Root Cause):**
  `runtime_v67.py:77` đặt cứng `cw_inclusive_upper: int = 1`, khiến `_rand_slot_v67` (`mac_storage_v383.py:48-50`) rút backoff trên `[0, CW]` (+0.5 slot/+10 µs mỗi tranh chấp) thay vì `randint(0, contention_window - 1)` của `third_party/UavNetSim/mac/csma_ca.py:68-70`.
- **Các file & hàm/kernel cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py:77, 220-235` (`WarpCompressedRadioNetworkV67.__init__`)

### Bản vá cụ thể (Unified Diff)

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
@@ -220,4 +220,9 @@
         if self.dims.route_mode == 2:
             self.dims.max_hops = 126
+        if cw_inclusive_upper is None:
+            # V385-W3-C12: Khớp UavNetSim csma_ca.py randint(0, cw-1) cho DSDV/Neighbor82;
+            # bảo toàn mặc định [0, cw] cho legacy/greedy.
+            cw_inclusive_upper = 0 if routing_profile in ("dsdv", "neighbor82") else 1
+        if int(cw_inclusive_upper) not in (0, 1):
+            raise ValueError("cw_inclusive_upper must be 0 or 1")
```

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:** `runtime_v67.py` 435 -> 440 LOC; cho phép caller vẫn truyền tường minh `cw_inclusive_upper=1` nếu cần IEEE 802.11 `[0, CW]`.
- **Thiết kế Regression Test:**
```python
def test_v385_c12_mode2_default_backoff_matches_uavnetsim_exclusive_upper():
    """Neighbor82 mặc định phải đặt cw_inclusive_upper=0; 5000 lượt rút _rand_slot_v67
    ở retries=0 phải nằm trọn trong [0, cw_min - 1] (không bao giờ đạt cw_min)."""
    net = build_neighbor82_net(device="cpu")
    assert int(net.dims.cw_inclusive_upper) == 0
    draws = sample_rand_slots(net, n=5000, retries=0)
    assert draws.min() == 0 and draws.max() == net.dims.cw_min - 1
```

---

## [V385-W3-C13] `stats_retry` đếm thừa lần hết hạn retry cuối cùng (retry-exhaustion drop) như một lần truyền lại

- **Mức độ:** P2 (`MEDIUM`) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `OPEN_UNFIXED_FROM_V382`
- **Nguyên nhân gốc rễ (Root Cause):**
  Ở cả hai nhánh hết hạn chờ ACK (`events_v67.py:351-355` và `382-386`, sau khi tách pha nằm trong `event_phases_v386.py`), `wp.atomic_add(s.stats_retry, e, 1)` được gọi **trước** `if ret >= dims.max_retx:`, làm lần timeout hủy gói cuối cùng bị cộng oan vào `stats_retry`.
- **Các file & hàm/kernel cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:351-356, 382-387` (hoặc tương ứng trong `event_phases_v386.py`)

### Bản vá cụ thể (Unified Diff)

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py
@@ -350,8 +350,9 @@
                 elif st == ST_WAIT_ACK and s.deadline[e, r] == t_min:
                     ret = int(s.retries[e, r]) + 1
                     s.retries[e, r] = wp.uint8(ret)
-                    wp.atomic_add(s.stats_retry, e, 1)
                     if ret >= dims.max_retx:
                         wp.atomic_add(s.stats_drop, e, 1)
+                    else:
+                        wp.atomic_add(s.stats_retry, e, 1)
@@ -381,8 +382,9 @@
                 if dims.decouple_wait_ack != 0 and s.wait_ack_deadline[e, r] == t_min:
                     ret = int(s.retries[e, r]) + 1
                     s.retries[e, r] = wp.uint8(ret)
-                    wp.atomic_add(s.stats_retry, e, 1)
                     if ret >= dims.max_retx:
                         wp.atomic_add(s.stats_drop, e, 1)
+                    else:
+                        wp.atomic_add(s.stats_retry, e, 1)
```

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:** +2 LOC; khớp chuẩn `dot11RetryCount` / `dot11FailedCount` của IEEE 802.11 (`max_retx=4` -> `stats_retry=3`, `stats_drop=1`).
- **Thiết kế Regression Test:**
```python
def test_v385_c13_stats_retry_excludes_final_drop_timeout():
    """Gửi 1 gói DATA đến đích mất sóng (gain=0) với max_retx=4 -> khi gói bị drop:
    stats_drop == 1 và stats_retry == 3 (không phải 4)."""
    net = build_neighbor82_net(max_retx=4, device="cpu")
    transmit_single_unacked_data_until_drop(net, uav=0, dst=6)
    assert int(net.data["stats_drop"].numpy()[0]) == 1
    assert int(net.data["stats_retry"].numpy()[0]) == 3
```

---

## [V385-W3-C14] Hardcode cố định `6` UAV / `7` radio / `r == 6` và mức công suất nền `0.1` W trong nhiều kernel mạng

- **Mức độ:** P2 (`MEDIUM`) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `OPEN_UNFIXED_FROM_V382`
- **Nguyên nhân gốc rễ (Root Cause):**
  Các kernel `gcs_rf_v323.py:18`, `dest_v341.py:36, 57`, `one_hop_world_v365.py:71, 73`, `mission_v80.py:140-144, 240, 273, 280, 282, 304` hardcode `6` UAV / `7` radio / `r == 6`, và `ack_power_v373.py:34` hardcode công suất nền `0.1 W` thay vì đọc `net.tx_power_current[e]`.
- **Các file & hàm/kernel cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/gcs_rf_v323.py:10-20`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/dest_v341.py:31-64`
  - `scripts/gpu/one_hop_world_v365.py:64-74`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/ack_power_v373.py:34`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:140-154, 240-310`

### Bản vá cụ thể (Unified Diff)

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/gcs_rf_v323.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/gcs_rf_v323.py
@@ -11,9 +11,10 @@
         logical_positions:wp.array3d(dtype=wp.float32),
         rf_positions:wp.array3d(dtype=wp.float32),
         gcs_antenna_offset_m:float,
+        gcs_id:int,
     ):
         e,r=wp.tid()
         for j in range(3):
             rf_positions[e,r,j]=logical_positions[e,r,j]
-        if r == 6:
+        if r == gcs_id:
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
@@ -68,7 +68,7 @@
     e,u=wp.tid()
     out[e,u,0]=wp.uint8(1)
-    for neighbor in range(6):
+    for neighbor in range(d.n_uav):
         out[e,u,neighbor+1]=wp.uint8(1) if _one_hop_allowed_v365(s,d,e,u,neighbor,mission_mask) else wp.uint8(0)
-    out[e,u,7]=wp.uint8(1) if _one_hop_allowed_v365(s,d,e,u,d.gcs_id,mission_mask) else wp.uint8(0)
+    out[e,u,d.n_uav+1]=wp.uint8(1) if _one_hop_allowed_v365(s,d,e,u,d.gcs_id,mission_mask) else wp.uint8(0)
```
*(Tương tự thay `6`/`7` bằng `d.n_uav`/`self.network.radio_n`/`self.network.num_uavs` trong `dest_v341.py:36,57` và `mission_v80.py:140-154,240-310`.)*

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:** 0 LOC tăng ròng; giữ nguyên hành vi 6 UAV / 7 radio và mở khóa quy mô đàn tổng quát.
- **Thiết kế Regression Test:**
```python
def test_v385_c14_parameterized_gcs_rf_and_ack_power_baseline():
    """(1) build_rf_positions_v323 với n_uav=8 (gcs_id=8) chỉ nâng z cho r=8, không đụng r=6.
    (2) apply_ack_extra_energy_v373 với tx_power_current=0.25 W và ack_rf_w=0.25 W phải trừ delta == 0.0."""
    pos = wp.zeros((1, 9, 3), dtype=wp.float32, device="cpu")
    rf = wp.zeros((1, 9, 3), dtype=wp.float32, device="cpu")
    wp.launch(build_rf_positions_v323, (1, 9), [pos, rf, 15.0, 8], device="cpu")
    assert float(rf.numpy()[0, 6, 2]) == 0.0 and float(rf.numpy()[0, 8, 2]) == 15.0
```

---

## [V385-W3-C15] Lỗi tồn đọng nhánh Legacy DSDV & refactor: vòng lặp vô hạn `_v315_purge_dsdv` và gán lặp `q_expiry` / tăng dư `next_pid`

- **Mức độ:** P2 (`MEDIUM`) | **Reachability:** `LEGACY` | **V385_Status:** `OPEN_UNFIXED_FROM_V382`
- **Nguyên nhân gốc rễ (Root Cause):**
  1. `_v315_purge_dsdv` (`routing_v312.py:120-149`) không kiểm tra `route_dist >= 127` trước khi nhiễm độc tuyến hết hạn, làm tuyến đã chết tiếp tục tăng `route_seq += 1` và bắn bão triggered HELLO vô hạn mỗi `ROUTE_TTL_US`.
  2. `event_finish_v383.py:233` lặp lại y hệt dòng 230, và dòng 234 tăng `s.next_pid[e]` kể cả khi dòng 223 đã tái sử dụng `s.q_pid[e, tx, slot]` (chế độ `route_mode == 2 and ptype == PKT_DATA`).
- **Các file & hàm/kernel cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py:120-144`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:229-235`

### Bản vá cụ thể (Unified Diff)

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py
@@ -126,7 +126,9 @@
             if archived < 0 or int(s.route_seq[e, r, dst]) < 0:
                 continue
+            if int(s.route_dist[e, r, dst]) >= 127:
+                continue  # V385-W3-C15: Đã nhiễm độc trước đó, không tái nhiễm độc vô hạn
             if s.route_expiry[e, r, dst] >= t:
                 continue
             for k in range(dims.n_radio):
                 if k == r:
                     continue
                 kh = int(s.dsdv_last_nh[e, r, k])
                 if kh < 0:
                     kh = int(s.route_hop[e, r, k])
-                if kh == archived and int(s.route_seq[e, r, k]) >= 0:
+                if kh == archived and int(s.route_seq[e, r, k]) >= 0 and int(s.route_dist[e, r, k]) < 127:
                     s.route_hop[e, r, k] = wp.int8(-1)
                     s.route_dist[e, r, k] = wp.int8(127)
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

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:** `routing_v312.py` 325 -> 327 LOC; `event_finish_v383.py` 294 -> 293 LOC.
- **Thiết kế Regression Test:**
```python
def test_v385_c15_dsdv_purge_poisons_once_only():
    """Trong DSDV thuần, sau khi tuyến hết hạn và chạy 5 chu kỳ ROUTE_TTL_US,
    dsdv_trigger_generated chỉ tăng đúng 1 lần (không tăng vô hạn)."""
    net = build_dsdv_net(device="cpu")
    expire_route_and_advance_purges(net, radio=0, dst=1, cycles=5)
    assert int(net.data["dsdv_trigger_generated"].numpy()[0]) == 1
```

---

## Phần B — Các lỗi `ARBITER_CONFIRMED` (`V385-W3-C16` .. `V385-W3-C23`)

### `V385-W3-C16` — [P1 HIGH] [ACTIVE_NEIGHBOR82] (`NEW_REGRESSION`, từ `V382-V3-C03`)
**Mule overflow `peer_quota` bỏ trống tới 47/62 slot khi `own < 47` & xoay tie-break bằng `now // 1_000_000` thay vì `next_seq`**

- **Nguyên nhân gốc rễ (Root Cause):**
  1. Tại `inject_v67.py:482-489`, khi tổng số mục `own + peer > k_entries` (`too_many != 0`), code đặt `peer_quota = wp.max(1, dims.k_entries // 4)` (`= 15` với `k_entries = 62`), đóng gói `tier = 1` (peer) tối đa 15 mục, rồi đóng gói `tier = 0` (own) tối đa `dims.k_entries - cnt`. Hoàn toàn **không có bước hoàn trả (reclaim)** nếu `own_avail < 47`: ví dụ UAV chỉ chuyển tiếp (`own = 0, peer = 63`) chỉ đóng gói `15 / 62` mục, lãng phí **75.8% tải trọng gói DATA** dù comment ngay dòng 485 viết `"A reserved slot not used by peers returns to own origin"` (nhưng chiều ngược lại — slot của `own` không dùng trả về cho `peer` — bị bỏ quên).
  2. Tại `inject_v67.py:294, 337, 343`, thứ tự xoay hòa (tie-breaking) dùng `int(s.now[e]) // 1000000` (cố định trong suốt 1 giây), mâu thuẫn với comment dòng 288 (`"ties rotate source order by packet sequence to avoid fixed-ID bias"`), khiến mọi gói trong cùng 1 giây đều ưu tiên cùng một UAV nguồn.
  3. Ngoài ra, `inject_v67.py` hiện dài **536 LOC**, đã vượt giới hạn `<= 500 LOC`.
- **File & hàm cần sửa:**
  - Tách `_pack_mule_tier_topk_v384` (dòng `282-356`) sang module mới `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_mule_v386.py` (~105 LOC).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:482-489` (giảm từ 536 LOC xuống ~462 LOC `<= 500 LOC`).
- **Bản vá cụ thể:**
```python
# File mới: research/zhang_xue/src/zhang_xue/gpu/kernels/inject_mule_v386.py (~105 LOC)
"""Data-mule top-k overflow packer with dynamic peer reclaim and seq-based tie rotation."""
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
        lo = int(0)
        hi = int(32768)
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
                    if pass_id == 0 and g <= lo:
                        continue
                    if pass_id == 1 and g != lo:
                        continue
                    if g < 0 or g <= int(s.ack_origin_gen[e, u, dst, org * dims.num_cells + cid]):
                        continue
                    if _inflight_covers_v305(s, dims, e, u, dst, org, cid, g) != 0:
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
*(Lưu ý bonus fix trong vòng `pass_id` ở trên: thêm lại kiểm tra `g <= ack_origin_gen` và `_inflight_covers_v305 == 0` để tránh đóng gói lại mục đã ACK khi `lo == 0`.)*

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py
@@ -482,10 +482,11 @@
                 if too_many!=0:
-                    # Bounded 1/4 peer quota ensures an always-dirty own map
-                    # cannot permanently starve upstream peer-origin evidence.
-                    # A reserved slot not used by peers returns to own origin.
+                    # Bounded 1/4 peer quota protects peers from own-map starvation,
+                    # while dynamically reclaiming unused own slots for peers so all
+                    # k_entries payload slots are utilized whenever own + peer >= k_entries.
                     cnt=0
                     peer_quota=wp.max(1,dims.k_entries//4)
-                    cnt=_pack_mule_tier_topk_v384(s,dims,e,u,dst,p_idx,cnt,1,peer_quota)
-                    cnt=_pack_mule_tier_topk_v384(s,dims,e,u,dst,p_idx,cnt,0,dims.k_entries-cnt)
+                    own_avail=_count_own_pending_v386(s,dims,e,u,dst)
+                    peer_cap=wp.min(dims.k_entries, wp.max(peer_quota, dims.k_entries - own_avail))
+                    cnt=_pack_mule_tier_topk_v386(s,dims,e,u,dst,p_idx,cnt,1,peer_cap)
+                    cnt=_pack_mule_tier_topk_v386(s,dims,e,u,dst,p_idx,cnt,0,dims.k_entries-cnt)
```
- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:** Tách sang `inject_mule_v386.py` (~105 LOC) đưa `inject_v67.py` từ **536 LOC xuống ~462 LOC** (`<= 500 LOC`). Không cấp phát động, độ phức tạp thêm đúng 1 vòng `O(num_cells)` nhẹ. Đảm bảo `cnt == k_entries` mọi khi `own + peer >= k_entries`.
- **Thiết kế Regression Test:**
```python
def test_v385_c16_mule_overflow_reclaims_unused_own_slots_and_rotates_by_seq():
    """Khi own=0, peer=63 (k_entries=62), gói phải đóng đủ 62 mục (không bị kẹt 15/62),
    và 2 gói liên tiếp trong cùng 1 giây phải xoay thứ tự nguồn theo next_seq."""
    net = build_neighbor82_net(device="cpu", k_entries=62)
    seed_pending_entries(net, uav=0, own_count=0, peer_count=63, same_gen=10)
    pkt1 = run_inject_once(net, uav=0, dst=6, now_us=500_000)
    assert pkt1.entry_count == 62
    pkt2 = run_inject_once(net, uav=0, dst=6, now_us=500_100)  # cùng 1 giây
    assert pkt2.first_origin != pkt1.first_origin
```

---

### `V385-W3-C17` — [P1 HIGH] [ACTIVE_NEIGHBOR82] (`INCOMPLETE_V385_FIX`, từ `V382-V3-C18`)
**Ưu tiên chèn `PKT_E2E_ACK` đẩy mất gói `PKT_DATA` đầu hàng đang trong `ST_DIFS`/`ST_BACKOFF` khi `active_slot == -1`**

- **Nguyên nhân gốc rễ (Root Cause):**
  Tại `mac_storage_v383.py:86-93`, vòng lặp tìm nạn nhân đẩy hàng cho `PKT_E2E_ACK` chỉ bảo vệ `ph != int(s.active_slot[e, r])`. Tuy nhiên, trong toàn bộ giai đoạn `ST_DIFS` và `ST_BACKOFF` của lần truyền đầu tiên (`retries == 0`), `s.active_slot[e, r]` vẫn là `-1` (`events_v67.py:342`). Nếu hàng đợi chỉ còn 1 gói `PKT_DATA` định tuyến được ở đầu hàng (`p == 0`) đang đếm DIFS/Backoff, `PKT_E2E_ACK` sẽ đẩy mất gói này nhưng không reset `state`/`deadline`/`backoff_rem`/`frozen`, khiến `PKT_E2E_ACK` "đánh cắp" phần backoff còn lại của gói DATA vừa bị xóa — vi phạm IEEE 802.11 DCF (mỗi khung mới phải bắt đầu DIFS/CW mới).
- **File & hàm cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:78-100` (phối hợp chặt với bản vá `V385-W3-C01`).
- **Bản vá cụ thể:**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py
@@ -84,12 +84,23 @@
             victim_pos = int(-1)
             victim_phys = int(-1)
+            # Bảo vệ cả active_slot lẫn gói DATA đầu tiên đang sở hữu timer DIFS/BACKOFF
+            # khi active_slot == -1 (lần truyền đầu tiên retries == 0).
+            st_r = int(s.state[e, r])
+            head_contending = int(-1)
+            if (st_r == ST_DIFS or st_r == ST_BACKOFF) and int(s.active_slot[e, r]) < 0:
+                for p0 in range(cnt):
+                    ph0 = int(s.q_order[e, r, p0])
+                    if s.q_used[e, r, ph0] != wp.uint8(0) and int(s.q_expiry[e, r, ph0 + dims.q_cap]) == 0:
+                        head_contending = ph0
+                        break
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
- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:** `mac_storage_v383.py` tăng ~11 LOC (tổng ~219 LOC `<= 500 LOC`, tính cả `C01`). Không bao giờ làm hỏng bất biến `ST_DIFS`/`ST_BACKOFF` ownership; nếu hàng đợi đầy và phần tử DATA duy nhất đang tranh chấp kênh, `PKT_E2E_ACK` bị drop minh bạch và tăng `stats_drop` thay vì đánh cắp backoff.
- **Thiết kế Regression Test:**
```python
def test_v385_c17_e2e_ack_eviction_does_not_steal_difs_backoff_head_slot():
    """Đưa radio vào ST_BACKOFF với active_slot=-1 và hàng đợi đầy (1 DATA tại pos 0,
    còn lại là E2E_ACK); chèn thêm PKT_E2E_ACK không được đẩy mất gói DATA ở pos 0."""
    net = build_neighbor82_net(device="cpu", q_cap=4)
    setup_full_queue_with_single_head_data_in_backoff(net, radio=0, backoff_rem_us=45)
    head_pid_before = get_head_pid(net, radio=0)
    res = push_e2e_ack(net, radio=0, dst=6)
    assert res == -1
    assert get_head_pid(net, radio=0) == head_pid_before
    assert int(net.data["backoff_rem"].numpy()[0, 0]) == 45
```

---

### `V385-W3-C18` — [P1 HIGH] [SHARED_CORE] (`BRAND_NEW_BUG`)
**`mission_v80.py` ghi đè `ack_tx_power_w = 0.1` phá vỡ kế thừa `tx_power_current` & `ack_us` tính sai khi tắt `data/hello_power_control`**

- **Nguyên nhân gốc rễ (Root Cause):**
  1. `runtime_v67.py:203` khởi tạo `self.dims.ack_tx_power_w = 0.0` (quy ước `<= 0` = kế thừa `tx_power_current` của bước). Nhưng `mission_v80.py:133` lại gán vô điều kiện `self.network.dims.ack_tx_power_w = float(params.ack_power_w_v373)` với giá trị mặc định `0.1 W`, khiến mọi thí nghiệm đặt `tx_power_w = 0.25 W` vẫn bị ép phát ACK ở `0.1 W`.
  2. `radio_energy_v383.py:28, 37` tính `ack_us = total_us - hello_us - data_us` rồi trừ chênh lệch năng lượng `(ack_tx_w - tx_power_current) * 5e-6 * ack_us`. Thế nhưng tại `event_finish_v383.py:79-86` và `events_v67.py:151-158, 421-428`, `data_tx_airtime_us` và `hello_tx_airtime_us` **chỉ được cộng dồn khi `data_power_control != 0` / `hello_power_control != 0`**. Khi hai cờ này bằng 0 (cấu hình mặc định), `hello_us == 0` và `data_us == 0`, nên `ack_us == total_us`, làm hệ thống áp nhầm chênh lệch công suất ACK lên toàn bộ airtime DATA và HELLO (có thể gây trừ ngược năng lượng âm hoặc kích hoạt `overflow = 1`).
- **File & hàm cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:133` (403 LOC) và dataclass `MissionParamsV80` (`ack_power_w_v373: float | None = None`).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:79-86` (293 LOC).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:151-158, 421-428` (479 LOC).
- **Bản vá cụ thể:**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
@@ -130,7 +130,9 @@
         if params.data_power_control_v343:
             self.network.dims.data_power_control=1
-        self.network.dims.ack_tx_power_w = float(params.ack_power_w_v373)
+        # Chỉ ghi đè công suất ACK khi người dùng/profile cấu hình tường minh (> 0 và khác None);
+        # mặc định giữ 0.0 để ack_tx_w_v383 kế thừa tx_power_current của bước.
+        self.network.dims.ack_tx_power_w = (
+            0.0 if params.ack_power_w_v373 is None else float(params.ack_power_w_v373)
+        )
```
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py
@@ -76,12 +76,14 @@
         finished_us=_frame_airtime_v67(s,dims,e,tx)
         s.tx_airtime[e, tx] = s.tx_airtime[e, tx] + finished_us
-        if dims.data_power_control != 0 and st == ST_TX and s.next_hop[e,tx] >= 0:
+        if st == ST_TX and s.next_hop[e,tx] >= 0:
             slot=int(s.active_slot[e,tx])
             if slot>=0 and int(s.q_type[e,tx,slot])==PKT_DATA:
                 s.data_tx_airtime_us[e,tx] += finished_us
-                s.data_extra_energy_j[e,tx] += (s.frame_tx_power[e,tx]-s.tx_power_current[e])*5.0e-6*float(finished_us)
-        if dims.hello_power_control != 0 and st == ST_TX and s.next_hop[e,tx] < 0:
+                if dims.data_power_control != 0:
+                    s.data_extra_energy_j[e,tx] += (s.frame_tx_power[e,tx]-s.tx_power_current[e])*5.0e-6*float(finished_us)
+        if st == ST_TX and s.next_hop[e,tx] < 0:
             s.hello_tx_airtime_us[e,tx] += finished_us
-            s.hello_extra_energy_j[e,tx] += (s.frame_tx_power[e,tx]-s.tx_power_current[e]) * 5.0e-6 * float(finished_us)
+            if dims.hello_power_control != 0:
+                s.hello_extra_energy_j[e,tx] += (s.frame_tx_power[e,tx]-s.tx_power_current[e]) * 5.0e-6 * float(finished_us)
```
*(Áp dụng y hệt việc tách điều kiện `data_power_control != 0` / `hello_power_control != 0` chỉ bao bọc `*_extra_energy_j` tại `events_v67.py:151-158` và `421-428` để carry-over đầu/cuối cửa sổ khớp chính xác.)*
- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:** `mission_v80.py` 403 -> 405 LOC; `event_finish_v383.py` 293 -> 295 LOC; `events_v67.py` 479 -> 483 LOC (tất cả `<= 500 LOC`). Đảm bảo bất biến `ack_us = total_us - hello_us - data_us` luôn đúng bằng airtime ACK thực tế bất kể các cờ power control bật hay tắt. (Lưu ý thêm: gói `PKT_E2E_ACK` dùng `ST_TX` với `q_type == PKT_E2E_ACK` không vào `data_tx_airtime_us`; nếu cần phân biệt rõ `PKT_E2E_ACK` với PHY MAC ACK, cộng `PKT_E2E_ACK` vào `data_tx_airtime_us` vì nó phát bằng `tx_power_current`, không phải `ack_tx_w_v383`.)
- **Thiết kế Regression Test:**
```python
def test_v385_c18_ack_energy_delta_never_applies_to_data_or_hello_airtime():
    """Với tx_power=0.25W, ack_power_w_v373=0.1W, và tắt data/hello_power_control:
    radio chỉ phát DATA (không phát ACK) phải bị trừ đúng pa_dc_w * data_us * 1e-6,
    không bị trừ ngược (0.1 - 0.25) * 5e-6 * data_us."""
    env = build_mission_env(tx_power_w=0.25, ack_power_w_v373=0.1,
                            data_power_control_v343=False, hello_power_control_v337=False)
    spent_j, data_us, total_us = run_single_data_tx_no_ack(env, radio=0)
    assert data_us == total_us and data_us > 0
    expected_j = env.pa_dc_w * data_us * 1e-6
    assert abs(spent_j - expected_j) < 1e-7
```

---

### `V385-W3-C19` — [P1 HIGH] [ACTIVE_NEIGHBOR82] (`INCOMPLETE_V385_FIX`, từ `V382-V3-C22`)
**SINR Mode-2 nhân `rx_rf_exposure_v383` & `desired_w` với `s.gain` tại thời điểm giải mã gây xuyên blackout ngược thời gian trên kênh nhảy bậc 1 s**

- **Nguyên nhân gốc rễ (Root Cause):**
  Tại `source_overlap_v383.py:139-153`, `_source_frame_sinr_v319` tính `received += rx_rf_exposure_v383 * s.gain[other, rx]` và `desired = desired_w * s.gain[tx, rx]` bằng **ma trận gain tại thời điểm kết thúc khung (tick $k+1$)**. Trên môi trường Neighbor82 có kênh nhảy bậc mỗi 1 s (và blackout Manhattan đột ngột từ `gain = 0` sang `gain > 0`), một khung phát suốt `790 / 800 µs` (98.75% thời lượng) trong vùng blackout hoàn toàn (`gain = 0`) sẽ vẫn giải mã 100% thành công nếu chỉ `10 µs` cuối bước qua biên tick $k+1$ có `gain > 0`; ngược lại, nguồn nhiễu thoát blackout ở tick $k+1$ lại áp nhiễu ngược về toàn bộ phần chồng lấn trong quá khứ.
- **File & hàm cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/layout_v67.py:159` (mở rộng đối xứng `rx_sig_energy` thành `(r_n + (1 + SOURCE_PHY_ACK_CAP) * r_n * r_n,)` — **0 descriptor `wp.array` mới**, giữ nguyên stack CUDA Warp).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:103-128, 139-154`.
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py` & `event_queue_v383.py` (xóa `s.rx_sig_energy[e, idx] = 0.0` đồng thời với `s.rx_interf_energy[e, idx] = 0.0` khi bắt đầu phát main TX / direct ACK).
- **Bản vá cụ thể:**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/layout_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/layout_v67.py
@@ -156,7 +156,7 @@
         "rx_interf_energy": ((r_n + (1+SOURCE_PHY_ACK_CAP) * r_n * r_n,), np.float32),
         "rx_rf_exposure_v383": ((r_n + (1+SOURCE_PHY_ACK_CAP) * r_n * r_n,), np.float32),
         "rx_interf_inst": ((r_n,), np.float32),
-        "rx_sig_energy": ((r_n,), np.float32),
+        "rx_sig_energy": ((r_n + (1+SOURCE_PHY_ACK_CAP) * r_n * r_n,), np.float32),
         "rx_sig": ((r_n,), np.float32),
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
         s.rx_interf_last_us[e,0]=until_us
@@ -140,6 +143,12 @@
         s: NetworkBuffersV67, dims: SimDimsV67, e: int,
         tx: int, rx: int, kind: int, duration: int, noise_w: float,
     ) -> float:
         n=dims.n_radio
         frame=2*tx+kind if kind<=1 else 2*n+(kind-2)*n+tx
+        if dims.neighbor82_v377 != 0:
+            idx=n+frame*n+rx
+            dur=float(wp.max(1,duration))
+            desired=s.rx_sig_energy[e,idx]/dur
+            effective_interference=s.rx_interf_energy[e,idx]/dur
+            return desired / (noise_w + effective_interference)
         received=float(0.0)
         for other in range(n):
```
- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:** `layout_v67.py` giữ nguyên 330 LOC; `source_overlap_v383.py` 154 -> 163 LOC (`<= 500 LOC`). Không phá vỡ UavNetSim-v1 DSDV parity khi `neighbor82_v377 == 0` (vẫn dùng công thức decode-time `rx_rf_exposure_v383` khớp `Channel._evaluate`), đồng thời triệt tiêu hoàn toàn lỗi xuyên blackout ngược thời gian trên Neighbor82.
- **Thiết kế Regression Test:**
```python
def test_v385_c19_neighbor82_sinr_integrates_blackout_across_tick_boundary():
    """Khung dài 800us có 790us trong blackout (gain=0) và 10us sau tick k+1 (gain=g_los):
    công suất tín hiệu hiệu dụng phải bằng (10/800) * tx_p * g_los, không phải 100%."""
    net = build_neighbor82_net(device="cpu")
    sinr = simulate_frame_crossing_blackout_exit(net, blackout_us=790, clear_us=10)
    expected_sinr = (10.0 / 800.0) * net.tx_p * net.g_los / net.noise_w
    assert abs(sinr - expected_sinr) / max(expected_sinr, 1e-12) < 1e-3
```

---

### `V385-W3-C20` — [P2 MEDIUM] [SHARED_CORE] (`BRAND_NEW_BUG`)
**NumPy PHY oracle `compute_channel_gain_v67_np._in_bo` thiếu kiểm tra biên Manhattan nên kẹp tọa độ ngoài lưới vào vùng blackout**

- **Nguyên nhân gốc rễ (Root Cause):**
  Kernel Warp `_in_blackout_v67` (`phy_v67.py:134-135`) trả về `0` ngay khi tọa độ `(x, y)` nằm ngoài phạm vi lưới `[0, grid_w * cell_size_m)` với `blackout_shape_id == 0` (Manhattan). Tuy nhiên, hàm NumPy tham chiếu `compute_channel_gain_v67_np._in_bo` (`phy_v67.py:52-65`) bỏ sót kiểm tra này và trực tiếp kẹp `cx, cy` về `[0, grid_w - 1]`. Nếu có vùng blackout chạm biên `(0, 1)`, một UAV ở ngoài biên `x = -10.0, y = 10.0` bị NumPy oracle báo `True` (blackout) trong khi Warp GPU báo `0` (không blackout), làm sai lệch parity test CPU/GPU.
- **File & hàm cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:52-55` (278 LOC).
- **Bản vá cụ thể:**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
@@ -50,6 +50,9 @@
     bo_arr = np.asarray(blackout_centers, dtype=np.int32)
 
     def _in_bo(x: float, y: float) -> bool:
+        if blackout_shape == "manhattan" and (
+            x < 0.0 or y < 0.0 or x >= float(grid_w) * cell_size_m or y >= float(grid_w) * cell_size_m
+        ):
+            return False
         cx = max(0, min(grid_w - 1, int(math.floor(x / cell_size_m))))
         cy = max(0, min(grid_w - 1, int(math.floor(y / cell_size_m))))
```
- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:** `phy_v67.py` 278 -> 281 LOC (`<= 500 LOC`). Không ảnh hưởng tới `circle` / `circle_m` hoặc tọa độ nằm trong lưới.
- **Thiết kế Regression Test:**
```python
def test_v385_c20_numpy_oracle_matches_warp_out_of_bounds_manhattan_blackout():
    """Tọa độ ngoài lưới x=-10.0 gần ô blackout biên (0,1): NumPy oracle và Warp kernel
    phải trả về cùng giá trị channel gain > 0."""
    pos = np.array([[[ -10.0, 15.0, 20.0], [30.0, 15.0, 20.0]]], dtype=np.float32)
    bo = np.array([[0, 1, 0]], dtype=np.int32)
    g_np = compute_channel_gain_v67_np(pos, buildings=np.zeros((0, 5), np.float32),
                                       blackout_centers=bo, blackout_shape="manhattan",
                                       grid_w=10, cell_size_m=10.0)
    g_wp = run_warp_channel_gain(pos, bo, blackout_shape="manhattan", grid_w=10, cell_size_m=10.0)
    assert np.allclose(g_np, g_wp, rtol=1e-5, atol=1e-12)
    assert g_np[0, 0, 1] > 0.0
```

---

### `V385-W3-C21` — [P2 MEDIUM] [SHARED_CORE] (`BRAND_NEW_BUG`)
**`radio_listen_energy` trên đa kênh lấy `max(p_ch1, p_ch6, p_ch11)` nên trừ năng lượng thu cho lưu lượng kênh trực giao**

- **Nguyên nhân gốc rễ (Root Cause):**
  Tại `source_overlap_v383.py:96-102`, khi `dims.source_multichannel != 0`, `busy_rf_w = wp.max(p_ch1, wp.max(p_ch6, p_ch11))`. Một radio đang nghe trên kênh CH1 sẽ vẫn bị tính `rx_decoded_airtime_us += dt` (và trừ năng lượng RX) nếu có cặp UAV khác phát mạnh trên kênh trực giao CH6 hoặc CH11, mâu thuẫn với mạch CCA đa kênh `_busy_v67` (`mac_v67.py:93-141`) vốn chỉ kiểm tra kênh mà radio `rx` đang lắng nghe.
- **File & hàm cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:96-102` (163 LOC sau `C19`).
- **Bản vá cụ thể:**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
@@ -94,10 +94,25 @@
                         elif ch == SOURCE_CH_2:
                             p_ch11+=rx_ack
             if dims.radio_listen_energy != 0 and not rx_txing:
                 # One radio, one busy-listen debit per microsecond; never add
                 # per decoded packet. Covers failed RX and overheard frames.
-                busy_rf_w = (p_ch1 + p_ch6 + p_ch11 if dims.source_multichannel == 0
-                             else wp.max(p_ch1, wp.max(p_ch6, p_ch11)))
+                if dims.source_multichannel == 0:
+                    busy_rf_w = p_ch1 + p_ch6 + p_ch11
+                else:
+                    # Khớp chính xác kênh lắng nghe của radio rx như _busy_v67:
+                    # ưu tiên kênh active_slot hoặc kênh gói đầu hàng đợi (mặc định CH1).
+                    rx_ch = int(SOURCE_CH_0)
+                    asl = int(s.active_slot[e, rx])
+                    if asl >= 0:
+                        rx_ch = int(s.q_expiry[e, rx, asl + 2 * dims.q_cap])
+                    elif int(s.q_count[e, rx]) > 0:
+                        h_sl = int(s.q_order[e, rx, 0])
+                        rx_ch = int(s.q_expiry[e, rx, h_sl + 2 * dims.q_cap])
+                    if rx_ch == SOURCE_CH_1:
+                        busy_rf_w = p_ch6
+                    elif rx_ch == SOURCE_CH_2:
+                        busy_rf_w = p_ch11
+                    else:
+                        busy_rf_w = p_ch1
                 if busy_rf_w >= cca_th:
                     s.rx_decoded_airtime_us[e,rx] += dt
```
- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:** `source_overlap_v383.py` 163 -> 178 LOC (`<= 500 LOC`). Khi `source_multichannel == 0`, hành vi giữ nguyên 100%. Khi đa kênh bật, năng lượng nghe khớp nhất quán với kênh CCA vật lý của radio.
- **Thiết kế Regression Test:**
```python
def test_v385_c21_multichannel_listen_energy_ignores_orthogonal_channel():
    """Radio 2 lắng nghe CH1, cặp 0->1 phát mạnh trên CH6: radio 2 không được cộng
    rx_decoded_airtime_us hay trừ năng lượng RX vượt mức idle."""
    net = build_dsdv_net(device="cpu", source_multichannel=1, radio_listen_energy=1)
    set_radio_queue_channel(net, radio=2, ch=SOURCE_CH_0)
    run_tx_on_channel(net, tx=0, rx=1, ch=SOURCE_CH_1, duration_us=800)
    assert int(net.data["rx_decoded_airtime_us"].numpy()[0, 2]) == 0
```

---

### `V385-W3-C22` — [P2 MEDIUM] [LEGACY] (`BRAND_NEW_BUG`)
**`event_finish_v383.py:101` gọi `_frame_airtime_v67` SAU khi đã reset `state = ST_IDLE`, làm sai thời lượng khung `ST_TX_ACK` khi tính SINR**

- **Nguyên nhân gốc rễ (Root Cause):**
  Tại `event_finish_v383.py:77`, hàm đã tính và lưu chính xác `finished_us = _frame_airtime_v67(s, dims, e, tx)` khi `s.state[e, tx]` còn giữ trạng thái thật (`ST_TX_ACK` -> `TX_MAC_ACK_US = 304 µs`). Nhưng dòng 87 reset `s.state[e, tx] = wp.int8(ST_IDLE)`, rồi dòng 101 (nhánh `ST_TX_ACK`) và dòng 157 (nhánh `ST_TX`) lại gọi lại `_frame_airtime_v67(s, dims, e, tx)`. Vì `state` đã là `ST_IDLE`, `_frame_airtime_v67` không còn nhận ra `ST_TX_ACK` mà trả về thời lượng HELLO/DATA (khác xa `304 µs`), làm sai mẫu số `duration` của `effective_interference` trong `_source_frame_sinr_v319`.
- **File & hàm cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:101, 157` (295 LOC sau `C18`).
- **Bản vá cụ thể:**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py
@@ -98,7 +98,7 @@
                 sinr = s.rx_sig[e, rx] / (noise_w + s.rx_interf[e, rx])
                 if dims.route_mode == 2:
-                    sinr = _source_frame_sinr_v319(s,dims,e,tx,rx,0,_frame_airtime_v67(s,dims,e,tx),noise_w)
+                    sinr = _source_frame_sinr_v319(s,dims,e,tx,rx,0,finished_us,noise_w)
                 elif dims.overlap_weighted_sinr_optin != 0:
@@ -154,7 +154,7 @@
             sinr = s.rx_sig[e, rx] / (noise_w + s.rx_interf[e, rx])
             if dims.route_mode == 2:
-                sinr = _source_frame_sinr_v319(s,dims,e,tx,rx,0,_frame_airtime_v67(s,dims,e,tx),noise_w)
+                sinr = _source_frame_sinr_v319(s,dims,e,tx,rx,0,finished_us,noise_w)
             elif dims.overlap_weighted_sinr_optin != 0:
```
- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:** `event_finish_v383.py` giữ nguyên 295 LOC (`<= 500 LOC`). Giảm 2 lần gọi thừa `_frame_airtime_v67` và đảm bảo `duration` truyền vào `_source_frame_sinr_v319` luôn là `finished_us` (`304 µs` cho `ST_TX_ACK`).
- **Thiết kế Regression Test:**
```python
def test_v385_c22_st_tx_ack_sinr_uses_304us_not_post_idle_duration():
    """Phát MAC ACK qua nhánh ST_TX_ACK có nhiễu chồng lấn biết trước:
    SINR giải mã phải chia rx_rf_exposure cho 304us (TX_MAC_ACK_US), không chia cho thời lượng DATA."""
    net = build_mode2_legacy_ack_net(device="cpu")
    decoded = run_st_tx_ack_with_calibrated_interference(net, dur_us=304)
    # Với mức nhiễu chọn sát ngưỡng SNR ở 304us nhưng thấp hơn ở DATA_US (~800us),
    # bản V385 lỗi sẽ giải mã nhầm (True), bản sửa phải báo nhiễu quá ngưỡng (False).
    assert decoded is False
```

---

### `V385-W3-C23` — [P2 MEDIUM] [LEGACY] (`OPEN_UNFIXED_FROM_V382`, từ `V382-V3-C19`)
**`_sum_interf_v67` luôn kiểm tra kênh main TX của `excl` thay vì kênh direct ACK khi `rx_lock_direct_ack == 1`**

- **Nguyên nhân gốc rễ (Root Cause):**
  Tại `mac_v67.py:57, 64`, khi máy thu `rx` đang khóa vào một khung direct ACK của `excl` (`s.rx_lock_direct_ack[e, rx] == wp.uint8(1)`), kênh thật của khung direct ACK đó được lưu tại `s.dsdv_purge_due[e, excl + 3 * dims.n_radio]`. Thế nhưng `_sum_interf_v67` luôn truyền `int(s.dsdv_purge_due[e, excl + 2 * dims.n_radio])` (kênh main TX của `excl`) vào `_channel_overlaps_v323`. Nếu `excl` phát main TX trên CH1 và direct ACK trên CH6 đồng thời, mọi nhiễu trên CH6 bị bỏ qua còn nhiễu không cùng kênh trên CH1 lại bị cộng nhầm.
- **File & hàm cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:46-66` (315 LOC).
- **Bản vá cụ thể:**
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
             # Original PHY frames (including multiple independent ACK sidecars)
             # contribute their own received power when their channels overlap.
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
         return tot
```
- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:** `mac_v67.py` 315 -> 318 LOC (`<= 500 LOC`). Chỉ tính `locked_ch` một lần ngoài vòng lặp, không đổi nhánh đơn kênh (`source_multichannel == 0`).
- **Thiết kế Regression Test:**
```python
def test_v385_c23_sum_interf_uses_direct_ack_channel_when_locked_on_ack():
    """rx khóa vào direct ACK của excl trên CH6 (trong khi main TX của excl ở CH1):
    nhiễu từ node 2 trên CH6 phải được cộng, còn nhiễu từ node 3 trên CH1 phải bằng 0."""
    net = build_legacy_multichannel_net(device="cpu", source_multichannel=1)
    interf_ch6 = measure_sum_interf_on_direct_ack_lock(net, excl_main_ch=SOURCE_CH_0,
                                                       excl_ack_ch=SOURCE_CH_1,
                                                       interferer_ch=SOURCE_CH_1)
    interf_ch1 = measure_sum_interf_on_direct_ack_lock(net, excl_main_ch=SOURCE_CH_0,
                                                       excl_ack_ch=SOURCE_CH_1,
                                                       interferer_ch=SOURCE_CH_0)
    assert interf_ch6 > 0.0
    assert interf_ch1 == 0.0
```

---

## Kiểm soát ngân sách `<= 500 LOC` & Thứ tự triển khai theo Wave

| Module (sau khi vá) | LOC V385 | LOC dự kiến sau vá | Giới hạn `<= 500` | Các lỗi áp dụng |
|---|---:|---:|:---:|---|
| `kernels/inject_v67.py` | 536 | ~462 | ĐẠT (tách `inject_mule_v386.py`) | C16 |
| `kernels/inject_mule_v386.py` *(mới)* | 0 | ~105 | ĐẠT | C16 |
| `kernels/events_v67.py` | 479 | ~489 | ĐẠT | C03, C06, C07, C18 |
| `kernels/event_queue_v383.py` | 418 | ~446 | ĐẠT | C04, C05, C08, C13, C19 |
| `kernels/event_finish_v383.py` | 293 | ~296 | ĐẠT | C05, C11, C15, C18, C22 |
| `kernels/mac_storage_v383.py` | 208 | ~224 | ĐẠT | C01, C17 |
| `kernels/mac_v67.py` | 315 | ~325 | ĐẠT | C07, C19, C23 |
| `kernels/source_overlap_v383.py` | 154 | ~178 | ĐẠT | C19, C21 |
| `kernels/routing_v312.py` | 324 | ~348 | ĐẠT | C02, C09, C15 |
| `kernels/phy_v67.py` | 278 | ~281 | ĐẠT | C20 |
| `kernels/radio_energy_v383.py` | 56 | 56 | ĐẠT | C18 (phối hợp) |
| `layout_v67.py` | 330 | 330 | ĐẠT (0 descriptor mới) | C19 |
| `runtime_v67.py` | 434 | ~440 | ĐẠT | C10, C12 |
| `mission_v80.py` | 403 | ~405 | ĐẠT | C18 |
| `pdr_v251.py` | 80 | ~86 | ĐẠT | C14 |

**Thứ tự triển khai khuyến nghị:**
- **Wave 0 (P0 Active Neighbor82 Blockers):** `C01`, `C02`, `C03` — khôi phục tính đúng đắn bất biến hàng đợi MAC, định tuyến Neighbor82 và sự kiện truyền.
- **Wave 1 (P1 High — Active & Shared Core):** `C04`, `C05`, `C06`, `C07`, `C08`, `C09`, `C16`, `C17`, `C18`, `C19` — vá toàn bộ các lệch chuẩn IEEE 802.11 / UavNetSim, năng lượng radio, SINR xuyên blackout, và mule overflow.
- **Wave 2 (P2/P3 Medium/Low & Legacy):** `C10`, `C11`, `C12`, `C13`, `C14`, `C15`, `C20`, `C21`, `C22`, `C23` — hoàn thiện parity đa kênh, oracle NumPy, DSDV purge, và thống kê PDR/ACK.
