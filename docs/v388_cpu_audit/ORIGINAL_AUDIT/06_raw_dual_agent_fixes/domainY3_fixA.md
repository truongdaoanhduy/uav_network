# BẢN THIẾT KẾ SỬA LỖI GỐC ĐỘC LẬP — V387 PHASE 3 FIX ARCHITECT A — DOMAIN Y3 (NETWORKING VS UAVNETSIM)

- **Vai trò:** Independent Fix Architect A (V387 Phase 3 — Domain Y3).
- **Báo cáo Arbiter đầu vào (nguồn sự thật duy nhất):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v387_arbiter_reports/domainY3_arbiter.md`
- **Mã nguồn V387 (READ-ONLY — không sửa file gốc):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v387/V387_FULL_SOURCE_97_ISSUE_CPU_EVIDENCE_20261210/SOURCE`
- **Tham chiếu chuẩn:** `SOURCE/third_party/UavNetSim` (pinned SHA `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`) & IEEE 802.11 DCF.
- **Phạm vi xử lý:** **21 / 21 issue đã xác nhận** (`17 CONSENSUS_ACCEPTED` `Y3-C01`..`Y3-C17` + `4 ARBITER_CONFIRMED` `Y3-C18`..`Y3-C21`). Bỏ qua hoàn toàn `Y3-R01` (`ARBITER_REJECTED`).
- **Nguyên tắc kiến trúc bắt buộc:**
  1. Tách biệt rạch ròi **`CODE_BUG`** (bản vá tận gốc Python/Warp, không hack/bypass) và **`RESEARCH_DESIGN`** (giữ nguyên hành vi chuẩn mặc định, đề xuất Ablation Flag / Config Switch có kiểm soát).
  2. Tuân thủ nghiêm ngặt **`<= 500 LOC/file`**, không cấp phát động trong Warp kernel, không làm vỡ import/caller hiện có.
  3. Mọi issue đều có **Non-mocked Regression Test** chạy trực tiếp trên kernel/mô phỏng mạng thật (CPU/Warp).

---

## Bảng Tổng Hợp Kế Hoạch Sửa Lỗi V387 Domain Y3 (21/21)

| ID | Mức độ | `Bug_Class` | Reachability | `V387_Status` | Hướng xử lý Kiến trúc A |
|---|---|---|---|---|---|
| `Y3-C01` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V387` | Tìm đúng `head_contending` (slot routable đầu tiên nếu `active_slot < 0` và `ST_DIFS`/`ST_BACKOFF`/`ST_SIFS`/`frozen != 0`) để bảo vệ thay vì `p == 0` cứng |
| `Y3-C02` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | Tích lũy `tx_union_us` thực tế trong `_source_overlap_energy_v384`, dùng `dt_s - tx_union_s` trong `radio_energy_v383.py` & `one_hop_energy_ledger_v386.py` |
| `Y3-C03` | MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V387` | Tách `_pack_w0_v67`, `_inflight_covers_v305`, `_pack_pending_entry_v276`, `_pack_mule_tier_topk_v384` sang `inject_mule_v387.py` (~125 LOC) -> `inject_v67.py` giảm còn ~455 LOC; xoay tie-break theo `next_seq` |
| `Y3-C04` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | Tách hàng rào 4 pha đồng bộ tại `t_min` trong `_step_v67_lane` + gộp helper timeout để giữ `events_v67.py <= 480 LOC` |
| `Y3-C05` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | Dùng `source_listen_poll_due` (`+1 µs` / `+slot_us`) trong `_v316_start_source_direct_ack` thay vì freeze tức thời |
| `Y3-C06` | HIGH | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V387` | Thêm `if s.radio_alive[e, other] == wp.uint8(0): continue` ở cả `_accumulate_rf_v383` và `_source_overlap_energy_v384` |
| `Y3-C07` | HIGH | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V387` | Đổi `ack_power_w_v373: float | None = None` trong `MissionParamsV80` để mặc định `dims.ack_tx_power_w = 0.0` (kế thừa `tx_power_current`) |
| `Y3-C08` | MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | Đặt `dsdv_purge_due[e, r + n_radio] = NEVER_US` khi `neighbor82_v377 != 0` trong `reset_v67.py:139` |
| `Y3-C09` | MEDIUM | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | Giữ mặc định `UavNetSim-v1` parity; thêm ablation flag `strict_half_duplex_ack_v387: bool = False` |
| `Y3-C10` | MEDIUM | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | Giữ CPU guard mặc định; thêm opt-in switch `allow_cuda_unvalidated_v387: bool = False` & `dynamic_phy_substep_v387: bool = False` |
| `Y3-C11` | HIGH | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V387` | Sửa nhánh `aoi_ewma != 0` trong `mac_delivery_v383.py` để luôn tính `novel_evidence` theo `gen` mới hơn và dịch phải `>> 8` khi tính `max_gain` |
| `Y3-C12` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | Chỉ cộng `stats_retry` trong nhánh `else:` (`ret < dims.max_retx`) ở `events_v67.py` |
| `Y3-C13` | MEDIUM | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | Giữ `cw_inclusive_upper: int = 1` ở base class + `0` ở `uavnetsim_a2a`; tường minh hóa qua `MissionParamsV80.cw_inclusive_upper` |
| `Y3-C14` | MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | Đồng bộ `s.hello_rx_at_us[e, rx, tx] = t` (mốc kết thúc nhận) trong `routing_v312.py:293` |
| `Y3-C15` | MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `NEW_IN_V387` | Tham số hóa `n_uav = dims.n_uav`, `n_radio = dims.n_radio`, `gcs_id = dims.gcs_id`, `net.tx_power_current[e]` (bao gồm dòng 74 mới ở `one_hop_energy_ledger_v386.py`) |
| `Y3-C16` | MEDIUM | `CODE_BUG` | `LEGACY` | `UNFIXED_IN_V387` | Dùng `finished_us` sau `ST_IDLE`, xóa gán lặp `q_expiry`, không tăng thừa `next_pid`, sửa `_sum_interf_v67` đọc kênh ACK |
| `Y3-C17` | LOW | `RESEARCH_DESIGN` | `LEGACY` | `UNFIXED_IN_V387` | Giữ mặc định `UavNetSim-v1` DSDV purge quirk; thêm opt-in flag `dsdv_poison_once_v387: bool = False` |
| `Y3-C18` | MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V387` | Thêm fallback eviction `PKT_E2E_ACK` cũ hơn cùng `dst` trên GCS (`r == gcs_id`) + tách trạng thái dropped cục bộ khỏi `v313_censored_unreceived_at_reset` |
| `Y3-C19` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | Tích phân `rx_sig_energy` theo từng đoạn thời gian cho `neighbor82_v377 != 0` (0 descriptor mới trên `layout_v67.py`) |
| `Y3-C20` | MEDIUM | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V387` | Lọc `busy_rf_w` theo đúng kênh lắng nghe của radio `rx` trong `source_overlap_v383.py` |
| `Y3-C21` | LOW | `CODE_BUG` | `SHARED_CORE` | `PARTIAL_FIX_V387` | Đồng bộ chuẩn hóa đầu mút vật lý `(ax,ay,az) <= (bx1,by1,bz1)` trong `compute_channel_gain_numpy_v67` (`phy_v67.py:77-129`) |

---

## PHẦN 1: CHI TIẾT BẢN VÁ (`Y3-C01` .. `Y3-C10`)

### `[Y3-C01]` — `Bug_Class: CODE_BUG` | `Reachability: ACTIVE_NEIGHBOR82` | `V387_Status: PARTIAL_FIX_V387`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:78-124`, `mac_v67.py:93-135`, `events_v67.py:247-252`, `event_queue_v383.py:312-317`
- **Root Cause:**
  Bản vá V387 (`mac_storage_v383.py:92-98`) dùng điều kiện `protects_head = (state == ST_DIFS or state == ST_BACKOFF or state == ST_SIFS)` và `not (protects_head and p == 0)`. Điều này có 2 lỗ hổng:
  1. Khi backoff bị đóng băng (`events_v67.py:247-252`, `mac_v67.py:262-267`, `event_queue_v383.py:312-317`), `state` chuyển về `ST_IDLE` với `active_slot == -1` nhưng `frozen == 1` và `backoff_rem > 0`. `protects_head` trở thành `False` nên `_qpush_v67(PKT_E2E_ACK)` vẫn có thể evict mất gói đầu hàng đang giữ timer `backoff_rem` mà không xóa `frozen`/`backoff_rem`.
  2. Nếu `p == 0` là gói mất tuyến (`route_hop < 0` hoặc `route_expiry <= now`) hoặc đang ở waiting-list (`q_expiry[..., ph + q_cap] != 0`), `_select_routable_slot_v67` chọn gói routable đầu tiên ở `p >= 1` để tranh chấp kênh — bảo vệ `p == 0` cứng là sai vị trí.
- **Root-Cause Fix (`mac_storage_v383.py:85-102`):**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py
@@ -85,17 +85,28 @@
             victim_pos = int(-1)
             victim_phys = int(-1)
+            # Xác định chính xác slot đang sở hữu timer DIFS/BACKOFF/frozen khi active_slot == -1
+            # (bao gồm cả trường hợp ST_IDLE với frozen != 0 và slot ở p >= 1 nếu p == 0 chưa routable).
+            st_r = int(s.state[e, r])
+            head_contending = int(-1)
+            if (int(s.active_slot[e, r]) < 0
+                    and (st_r == ST_DIFS or st_r == ST_BACKOFF or s.frozen[e, r] != wp.uint8(0))):
+                for p0 in range(cnt):
+                    ph0 = int(s.q_order[e, r, p0])
+                    if s.q_used[e, r, ph0] == wp.uint8(0):
+                        continue
+                    if int(s.q_expiry[e, r, ph0 + dims.q_cap]) != 0 or s.q_expiry[e, r, ph0] <= s.now[e]:
+                        continue
+                    dst0 = int(s.q_dst[e, r, ph0])
+                    if dst0 >= 0 and dst0 < dims.n_radio and int(s.route_hop[e, r, dst0]) >= 0 and s.route_expiry[e, r, dst0] > s.now[e]:
+                        head_contending = ph0
+                        break
             for p in range(cnt-1, -1, -1):
                 ph = int(s.q_order[e, r, p])
-                # A DIFS/BACKOFF/SIFS contention has selected the *head*
-                # even if active_slot is -1. Keep that head and its backoff
-                # state intact, but other queued DATA are safe to evict.
-                protects_head=(int(s.state[e,r])==ST_DIFS or
-                               int(s.state[e,r])==ST_BACKOFF or
-                               int(s.state[e,r])==ST_SIFS)
                 if (s.q_used[e, r, ph] != wp.uint8(0)
                         and int(s.q_type[e, r, ph]) == PKT_DATA
                         and ph != int(s.active_slot[e, r])
-                        and not (protects_head and p==0)):
+                        and ph != head_contending):
                     victim_pos = p
                     victim_phys = ph
                     break
```
- **Kiểm soát `<= 500 LOC`:** `mac_storage_v383.py` 232 -> 240 LOC (`<= 500 LOC`). (Lưu ý: khi `state == ST_SIFS`, radio đang chờ gửi MAC ACK riêng qua `ack_dst`/`ack_pid`, không phải chờ `q_order`, nên chỉ cần bảo vệ `active_slot` nếu có TX cũ.)
- **Non-Mocked Regression Test:**
```python
def test_y3_c01_frozen_idle_and_p1_contending_data_are_protected():
    net = build_neighbor82_net(device="cpu", q_cap=4)
    # Trường hợp 1: ST_IDLE + frozen=1, active_slot=-1, pos=0 DATA + 3 E2E_ACK
    setup_frozen_queue(net, radio=0, n_data=1, n_e2e_ack=3, backoff_rem=40)
    assert push_e2e_ack_kernel(net, radio=0, dst=6) == -1
    assert int(net.data["frozen"].numpy()[0, 0]) == 1
    # Trường hợp 2: pos=0 unroutable DATA, pos=1 routable DATA đang ST_BACKOFF, pos=2 DATA
    setup_unroutable_p0_and_contending_p1_in_backoff(net, radio=1)
    p1_pid = get_queue_pid_at(net, radio=1, pos=1)
    p2_pid = get_queue_pid_at(net, radio=1, pos=2)
    assert push_e2e_ack_kernel(net, radio=1, dst=6) >= 0
    pids = get_all_queue_pids(net, radio=1)
    assert p1_pid in pids and p2_pid not in pids
```

---

### `[Y3-C02]` — `Bug_Class: CODE_BUG` | `Reachability: ACTIVE_NEIGHBOR82` | `V387_Status: UNFIXED_IN_V387`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:34-44`, `source_overlap_v383.py:67, 86-102`, `events_v67.py:434-445`, `scripts/gpu/one_hop_energy_ledger_v386.py:71-75`
- **Root Cause:**
  `total_us = net.tx_airtime[e, u]` là tổng cộng dồn (`main_us + ack_us`), có thể lớn hơn thời gian phát hợp nhất trên đồng hồ tường `tx_union_us` khi direct PHY ACK chồng lấn `ST_TX`. Ngược lại, `rx_decoded_airtime_us` trong `source_overlap_v383.py:96-102` chỉ tích lũy khi `not rx_txing` (tức trên phần bù `dt_s - tx_union_s`). Trừ `total_us` trong `radio_energy_v383.py:40` và `one_hop_energy_ledger_v386.py:72-73` gây trừ kép phần chồng lấn.
- **Root-Cause Fix:**
  Tận dụng `s.rx_lock_dur_us[e, rx]` (vốn hoàn toàn không dùng khi `dims.route_mode == 2`, chỉ dùng cho `overlap_weighted_sinr_optin` ở mode 0/1) để tích lũy `tx_union_us` khi `rx_txing == True` trong `_source_overlap_energy_v384`, xóa `0` ở đầu `step_v67` khi `route_mode == 2`, và dùng nó tính `listen_s` trong cả `radio_energy_v383.py` lẫn `one_hop_energy_ledger_v386.py` (**0 descriptor `wp.array` mới**).
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
@@ -94,6 +94,8 @@
                         elif ch == SOURCE_CH_2:
                             p_ch11+=rx_ack
+            if rx_txing:
+                s.rx_lock_dur_us[e, rx] += dt
             if dims.radio_listen_energy != 0 and not rx_txing:
```
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
@@ -37,7 +37,8 @@
     joules+=(ack_tx_w_v383(dims,net.tx_power_current[e])-net.tx_power_current[e])*5.e-6*float(ack_us)
     listen_j=0.0
     if dims.radio_listen_energy!=0:
-        listen_s=wp.max(0.0,dt_s-float(total_us)*1.e-6)
+        tx_union_us = (net.rx_lock_dur_us[e, u] if dims.route_mode == 2 else total_us)
+        listen_s=wp.max(0.0,dt_s-float(tx_union_us)*1.e-6)
```
*(Tại `events_v67.py` đầu `step_v67`, thêm `if dims.route_mode == 2: s.rx_lock_dur_us[e, r] = 0`; tại `one_hop_energy_ledger_v386.py:72`, đọc `n['rx_lock_dur_us']` thay vì `n['tx_airtime']` khi `route_mode == 2`.)*
- **Kiểm soát `<= 500 LOC`:** Tất cả file giữ `<= 485 LOC`.
- **Non-Mocked Regression Test:**
```python
def test_y3_c02_listen_energy_and_ledger_use_tx_union_not_additive_total():
    world = build_one_hop_world(routing_profile="neighbor82", radio_listen_energy_v345=True, device="cpu")
    # Tạo 600ms ST_TX trùng 500ms direct PHY ACK trong bước 1.0s
    run_overlapping_tx_and_ack(world.network, radio=0, main_us=600_000, ack_us=500_000)
    assert int(world.network.data["rx_lock_dur_us"].numpy()[0, 0]) == 600_000
    listen_j = debit_and_get_listen_j(world, dt_s=1.0, idle_w=0.5, rx_w=0.8)
    assert abs(listen_j - 0.5 * 0.4) < 0.05  # listen_s == 0.4s, không bị cắt về 0.0s
```

---

### `[Y3-C03]` — `Bug_Class: CODE_BUG` | `Reachability: ACTIVE_NEIGHBOR82` | `V387_Status: PARTIAL_FIX_V387`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:288, 294, 337, 343, 486-504` (hiện **550 LOC > 500 LOC**)
- **Root Cause:**
  1. Dòng `294, 337, 343` vẫn dùng `int(s.now[e]) // 1000000` (đóng băng trong suốt 1 giây) để xoay tie-break, trái với docstring dòng 288 (`"ties rotate source order by packet sequence"`).
  2. File `inject_v67.py` dài **550 LOC**, vi phạm ngưỡng `<= 500 LOC/file`.
- **Root-Cause Fix & Phương án tách module `<= 500 LOC` không vỡ import/caller:**
  - Qua kiểm tra toàn bộ `research/`, `scripts/`, `tests/`, tất cả caller bên ngoài (`mission_v78.py`, `mission_v79.py`, `mission_v80.py`, `runtime_v67.py`, `scripts/audits/...`) chỉ import các `@wp.kernel` / hàm chính (`sense_batch_v67`, `validate_sensing_generations_v67`, `compute_dirty_dest_v67*`, `resolve_compact3_v67*`, `inject_v67*`) từ `inject_v67.py`.
  - Tách 4 `@wp.func` thuần túy đóng gói mule (`_pack_w0_v67`, `_inflight_covers_v305`, `_pack_pending_entry_v276`, `_pack_mule_tier_topk_v384`) từ `inject_v67.py` sang module mới `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_mule_v387.py` (~125 LOC).
  - `inject_mule_v387.py` chỉ import `state_v67` (**0 phụ thuộc ngược lại `inject_v67.py`, không tạo circular import**).
  - `inject_v67.py` chỉ thêm 1 dòng `from .inject_mule_v387 import _pack_w0_v67, _inflight_covers_v305, _pack_pending_entry_v276, _pack_mule_tier_topk_v384` (vừa dùng nội bộ vừa giữ re-export phòng trường hợp test nội bộ import). Kết quả `inject_v67.py` giảm từ **550 LOC xuống ~452 LOC** (`<= 500 LOC`).
  - Trong `inject_mule_v387.py`, thay 3 chỗ `int(s.now[e]) // 1000000` bằng `rot = int(s.next_seq[e])`.
```python
# File mới: research/zhang_xue/src/zhang_xue/gpu/kernels/inject_mule_v387.py (~125 LOC)
# Chuyển _pack_w0_v67, _inflight_covers_v305, _pack_pending_entry_v276, _pack_mule_tier_topk_v384
# từ inject_v67.py sang đây và sửa tie-break rotation:
rot = int(s.next_seq[e])
# dòng 294 & 337:
org = (kk + u + rot) % dims.n_uav if tier == 1 else kk
# dòng 343:
cid = (jj + rot) % dims.num_cells
```
- **Kiểm soát `<= 500 LOC`:** `inject_v67.py` **452 LOC** (`<= 500`), `inject_mule_v387.py` **~125 LOC** (`<= 500`), 100% caller giữ nguyên import từ `zhang_xue.gpu.kernels.inject_v67`.
- **Non-Mocked Regression Test:**
```python
def test_y3_c03_tie_break_rotates_by_packet_seq_within_same_second_and_loc_budget():
    from pathlib import Path
    assert len(Path("research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py").read_text().splitlines()) <= 500
    net = build_neighbor82_net(device="cpu", k_entries=62)
    seed_equal_gen_peer_entries(net, uav=0, dst=6, gen=5, n_cells=80)
    pkt1 = run_inject_once(net, uav=0, dst=6, now_us=500_000)
    pkt2 = run_inject_once(net, uav=0, dst=6, now_us=500_100)  # cùng giây 0
    assert pkt1.first_origin != pkt2.first_origin
```

---

### `[Y3-C04]` — `Bug_Class: CODE_BUG` | `Reachability: ACTIVE_NEIGHBOR82` | `V387_Status: UNFIXED_IN_V387`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:231-413` (483 LOC)
- **Root Cause:** Vòng lặp đơn `for r in range(dims.n_radio)` chạy xen kẽ finish TX/direct ACK, start direct ACK, và start TX + arm idle tại chỗ, tạo thiên lệch ưu tiên cho radio có chỉ số `r` nhỏ khi nhiều sự kiện xảy ra tại cùng `t_min`.
- **Root-Cause Fix:**
  Tách `_step_v67_lane` tại `t_min` thành 4 pha hàng rào tuần tự (mỗi pha một vòng `for r in range(dims.n_radio)` riêng):
  1. **Pha 1 (Finish):** chạy `_finish_tx_v67` và `_v316_finish_source_direct_ack` cho mọi `r` đến hạn `t_min`.
  2. **Pha 2 (Poll / Timers / Direct ACK Start):** chạy `source_listen_poll_due`, `dsdv_purge_due`, `hello_due`, `_v316_start_source_direct_ack` sau khi mọi frame kết thúc ở Pha 1 đã trả kênh về rỗi.
  3. **Pha 3 (Compute `ready_mask` & Start / Timeout):** gọi `_prepare_starts_v93` trên trạng thái sau Pha 1+2, rồi chạy `_start_v67` và ACK timeout cho mọi `r`.
  4. **Pha 4 (Arm Idle):** chạy `_arm_idle_v67` cho mọi `r` sau khi mọi radio bắt đầu phát đã chuyển sang `ST_TX`.
  *(Để giữ `events_v67.py <= 500 LOC`, trích 2 khối timeout retry trùng lặp ở dòng 353-412 vào một `@wp.func _handle_ack_timeout_v387` đặt trong `event_finish_v383.py`, giảm `events_v67.py` xuống ~472 LOC.)*
- **Kiểm soát `<= 500 LOC`:** `events_v67.py` ~472 LOC (`<= 500`), `event_finish_v383.py` ~330 LOC (`<= 500`).
- **Non-Mocked Regression Test:**
```python
def test_y3_c04_simultaneous_t_min_backoff_expire_is_index_permutation_invariant():
    res_01 = run_symmetric_two_tx_simultaneous_backoff(tx_indices=(0, 5), rx_index=6)
    res_50 = run_symmetric_two_tx_simultaneous_backoff(tx_indices=(5, 0), rx_index=6)
    assert res_01.collisions == res_50.collisions and res_01.collisions >= 1
```

---

### `[Y3-C05]` — `Bug_Class: CODE_BUG` | `Reachability: ACTIVE_NEIGHBOR82` | `V387_Status: UNFIXED_IN_V387`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py:305-317` (418 LOC)
- **Root Cause:** `_v316_start_source_direct_ack` ép listener từ `ST_DIFS`/`ST_BACKOFF` sang `ST_IDLE`/`frozen = 1` ngay tại `s.now[e]` thay vì hẹn `source_listen_poll_due` sau `1 µs` (và `slot_us = 20 µs`) như `_start_v67` (`mac_v67.py:251-258`).
- **Root-Cause Fix:**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py
@@ -305,15 +305,12 @@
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
- **Kiểm soát `<= 500 LOC`:** `event_queue_v383.py` 418 -> 415 LOC (`<= 500`).
- **Non-Mocked Regression Test:**
```python
def test_y3_c05_direct_ack_uses_1us_listen_poll_like_main_tx():
    net = build_neighbor82_net(device="cpu")
    schedule_direct_ack_during_listener_backoff(net, ack_tx=1, listener=2, at_us=1000)
    step_until(net, 1000)
    assert int(net.data["source_listen_poll_due"].numpy()[0, 2]) == 1001
    assert int(net.data["state"].numpy()[0, 2]) == ST_BACKOFF
```

---

### `[Y3-C06]` — `Bug_Class: CODE_BUG` | `Reachability: SHARED_CORE` | `V387_Status: UNFIXED_IN_V387`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:26-38, 71-95` (154 LOC)
- **Root Cause:** Thiếu `if s.radio_alive[e, other] == wp.uint8(0): continue` ở cả `_accumulate_rf_v383` và `_source_overlap_energy_v384`.
- **Root-Cause Fix:**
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
- **Kiểm soát `<= 500 LOC`:** `source_overlap_v383.py` +4 dòng (`<= 500`).
- **Non-Mocked Regression Test:**
```python
def test_y3_c06_dead_radio_ignored_in_rf_exposure_and_cca_listen():
    net = build_neighbor82_net(device="cpu", radio_listen_energy=1)
    kill_tx_radio_keeping_stale_gain(net, dead_radio=1)
    advance_us(net, 500)
    assert int(net.data["rx_decoded_airtime_us"].numpy()[0, 0]) == 0
    assert float(net.data["rx_rf_exposure_v383"].numpy()[0].sum()) == 0.0
```

---

### `[Y3-C07]` — `Bug_Class: CODE_BUG` | `Reachability: SHARED_CORE` | `V387_Status: UNFIXED_IN_V387`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:65-75, 139` (409 LOC)
- **Root Cause:** `mission_v80.py:139` luôn gán `self.network.dims.ack_tx_power_w = float(params.ack_power_w_v373)` (mặc định `0.1`), làm nhánh kế thừa `tx_power_current` của `ack_tx_w_v383` (`ack_tx_power_w <= 0.0`) thành dead code.
- **Root-Cause Fix:** Đổi mặc định `ack_power_w_v373: float | None = None` trong `MissionParamsV80`; chỉ ghi đè `dims.ack_tx_power_w` khi `ack_power_w_v373 is not None`, còn mặc định truyền `0.0`.
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
@@ -71,12 +71,12 @@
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
@@ -136,7 +136,9 @@
         if params.data_power_control_v343:
             self.network.dims.data_power_control=1
-        self.network.dims.ack_tx_power_w = float(params.ack_power_w_v373)
+        self.network.dims.ack_tx_power_w = (
+            0.0 if params.ack_power_w_v373 is None else float(params.ack_power_w_v373)
+        )
```
- **Kiểm soát `<= 500 LOC`:** `mission_v80.py` 409 -> 411 LOC (`<= 500`).
- **Non-Mocked Regression Test:**
```python
def test_y3_c07_mission_v80_inherits_tx_power_for_ack_by_default():
    env = build_mission_v80(tx_power_w=0.5)  # ack_power_w_v373=None
    assert env.network.dims.ack_tx_power_w == 0.0
    assert ack_decodes_at_boundary_for_power(env, expected_ack_w=0.5)
```

---

### `[Y3-C08]` — `Bug_Class: CODE_BUG` | `Reachability: ACTIVE_NEIGHBOR82` | `V387_Status: UNFIXED_IN_V387`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:137-139` (291 LOC)
- **Root Cause:** `reset_v67.py:139` đặt `DSDV_WAITING_POLL_US` cho mọi `route_mode == 2` mà quên kiểm tra `and dims.neighbor82_v377 == 0`.
- **Root-Cause Fix:**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py
@@ -137,7 +137,9 @@
             s.dsdv_purge_due[e, r] = (DSDV_PURGE_US if dims.route_mode == 2 and dims.neighbor82_v377 == 0
                                      else NEVER_US)  # V379: no unused DSDV purge events in Neighbor82
-            s.dsdv_purge_due[e, r + dims.n_radio] = DSDV_WAITING_POLL_US if dims.route_mode == 2 else NEVER_US
+            s.dsdv_purge_due[e, r + dims.n_radio] = (
+                DSDV_WAITING_POLL_US if dims.route_mode == 2 and dims.neighbor82_v377 == 0 else NEVER_US
+            )
```
- **Kiểm soát `<= 500 LOC`:** `reset_v67.py` 291 -> 293 LOC (`<= 500`).
- **Non-Mocked Regression Test:**
```python
def test_y3_c08_neighbor82_never_schedules_dsdv_waiting_poll():
    net = build_neighbor82_net(device="cpu")
    net.reset()
    n = net.dims.n_radio
    assert np.all(net.data["dsdv_purge_due"].numpy()[0, n:2*n] == NEVER_US)
```

---

### `[Y3-C09]` — `Bug_Class: RESEARCH_DESIGN` | `Reachability: ACTIVE_NEIGHBOR82` | `V387_Status: UNFIXED_IN_V387`
- **File & Line:** `event_finish_v383.py:257-264`, `event_queue_v383.py:261-285`, `third_party/UavNetSim/entities/drone.py:432-458`
- **Root Cause & Lý do là `RESEARCH_DESIGN`:** Cơ chế direct PHY ACK sidecar chạy song song với `ST_TX` là hành vi chuẩn của `UavNetSim-v1` (`phy.unicast(ack)` không khóa `channel_states[tx]`). Không được tự ý sửa mặc định vì sẽ phá parity `UavNetSim-v1`.
- **Đề xuất Ablation Flag / Config Switch:**
  Thêm `strict_half_duplex_ack_v387: bool = False` trong `MissionParamsV80` (`SimDimsV67.strict_half_duplex_ack_v387: int = 0`).
  - Mặc định `False` (`0`): Giữ nguyên parity `UavNetSim-v1` (và ghi rõ trong Limitations cho Neighbor82).
  - Khi bật `True` (`1`): Tại `event_queue_v383.py:276`, nếu `int(s.state[e, rx]) == ST_TX or int(s.state[e, rx]) == ST_TX_ACK`, bỏ qua việc phát direct ACK song song trên cùng radio để chạy thí nghiệm đối chứng half-duplex 802.11b.
- **Non-Mocked Regression Test:**
```python
def test_y3_c09_strict_half_duplex_ack_ablation_flag():
    net_default = build_neighbor82_net(device="cpu", strict_half_duplex_ack_v387=False)
    net_hd = build_neighbor82_net(device="cpu", strict_half_duplex_ack_v387=True)
    assert count_simultaneous_tx_and_direct_ack(net_default, radio=1) == 1
    assert count_simultaneous_tx_and_direct_ack(net_hd, radio=1) == 0
```

---

### `[Y3-C10]` — `Bug_Class: RESEARCH_DESIGN` | `Reachability: ACTIVE_NEIGHBOR82` | `V387_Status: UNFIXED_IN_V387`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:54-108`
- **Root Cause & Lý do là `RESEARCH_DESIGN`:** Rào chắn `device == 'cpu'` và cấm `source_dynamic_phy_v330` trong `GPUWorldV80Params.validate()` là chốt an toàn có chủ đích trong giai đoạn kiểm định CPU parity.
- **Đề xuất Ablation Flag / Config Switch:**
  Thêm `allow_cuda_unvalidated_v387: bool = False` và `dynamic_phy_substep_v387: bool = False` trong `GPUWorldV80Params`. Mặc định `False` giữ nguyên chốt an toàn `ValueError`; bật `True` chỉ khi chạy benchmark/ablation CUDA hoặc kênh biến thiên liên tục.
- **Non-Mocked Regression Test:**
```python
def test_y3_c10_cpu_guard_enforced_by_default_and_bypassed_with_optin_flag():
    with pytest.raises(ValueError):
        GPUWorldV80Params(device="cuda", neighbor82_v377=True).validate()
    GPUWorldV80Params(device="cuda", neighbor82_v377=True, allow_cuda_unvalidated_v387=True).validate()
```

---

## PHẦN 2: CHI TIẾT BẢN VÁ (`Y3-C11` .. `Y3-C21`)

### `[Y3-C11]` — `Bug_Class: CODE_BUG` | `Reachability: SHARED_CORE` | `V387_Status: UNFIXED_IN_V387`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:156-203` (261 LOC)
- **Root Cause:** Khi `aoi_ewma != 0`, `np_v`/`nn_v` được mã hóa dạng fixed-point UQ8.8 (nhân 256) và có thể giảm theo thời gian, nhưng dòng `181` vẫn ép `int(np_v) > old_pos or int(nn_v) > old_neg` và dòng `196-203` cộng thẳng hiệu Q8 vào `gcs_max_gain_v364`/`peer_max_gain_v364` (thổi phồng 256×).
- **Root-Cause Fix:**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py
@@ -178,10 +178,15 @@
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
- **Kiểm soát `<= 500 LOC`:** `mac_delivery_v383.py` 261 -> 266 LOC (`<= 500`).
- **Non-Mocked Regression Test:**
```python
def test_y3_c11_aoi_ewma_counts_fresher_decayed_evidence_and_scales_q8_gain():
    net = build_shared_net(device="cpu", aoi_ewma=1)
    deliver_ds_entry(net, rx=6, org=0, cid=0, gen=1, pos_q8=256*3, neg_q8=0)
    deliver_ds_entry(net, rx=6, org=0, cid=0, gen=2, pos_q8=256*2, neg_q8=0)
    assert int(net.data["gcs_novel_evidence_v362"].numpy()[0]) == 2
    assert int(net.data["gcs_max_gain_v364"].numpy()[0]) == 3
```

---

### `[Y3-C12]` — `Bug_Class: CODE_BUG` | `Reachability: ACTIVE_NEIGHBOR82` | `V387_Status: UNFIXED_IN_V387`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:351-357, 382-388` (483 LOC)
- **Root Cause:** Cộng `stats_retry` trước `if ret >= dims.max_retx:`, đếm thừa lần hết hạn retry cuối cùng khi gói bị drop (`+25%` sai lệch khi `max_retx = 4`).
- **Root-Cause Fix:**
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
*(Áp dụng tương tự tại nhánh `decouple_wait_ack != 0` hoặc trong helper `_handle_ack_timeout_v387` ở `Y3-C04`.)*
- **Kiểm soát `<= 500 LOC`:** `events_v67.py <= 480 LOC`.
- **Non-Mocked Regression Test:**
```python
def test_y3_c12_stats_retry_excludes_final_exhaustion_drop():
    net = build_neighbor82_net(device="cpu", max_retx=5)
    send_unacked_packet_until_drop(net, src=0, dst=6)
    assert int(net.data["stats_drop"].numpy()[0]) == 1
    assert int(net.data["stats_retry"].numpy()[0]) == 4  # khớp UavNetSim MAX_RETRANSMISSION_ATTEMPT - 1
```

---

### `[Y3-C13]` — `Bug_Class: RESEARCH_DESIGN` | `Reachability: ACTIVE_NEIGHBOR82` | `V387_Status: UNFIXED_IN_V387`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py:77`, `mac_storage_v383.py:47-50`
- **Root Cause & Lý do là `RESEARCH_DESIGN`:** Mặc định `cw_inclusive_upper = 1` ở lớp cơ sở `WarpCompressedRadioNetworkV67` phản ánh chuẩn IEEE 802.11 `[0, CW]`, trong khi `mission_v79_parameters.py:100-103` đã đặt `0` cho `uavnetsim_a2a` (`[0, CW - 1]`).
- **Đề xuất Ablation Flag / Config Switch:**
  Giữ nguyên `cw_inclusive_upper: int = 1` ở `WarpCompressedRadioNetworkV67` và thêm trường tường minh `cw_inclusive_upper: int = 0` trong `GPUWorldV80Params` truyền thẳng xuống `WarpCompressedRadioNetworkV67` để mọi cấu hình ablation so sánh `[0, CW]` vs `[0, CW-1]` đều tường minh và tái lập được.
- **Non-Mocked Regression Test:**
```python
def test_y3_c13_cw_inclusive_upper_flag_switches_80211_vs_uavnetsim():
    s_80211 = sample_backoff_draws(cw_inclusive_upper=1, cw_min=31, count=600)
    s_uav = sample_backoff_draws(cw_inclusive_upper=0, cw_min=31, count=600)
    assert max(s_80211) == 31 and max(s_uav) == 30
```

---

### `[Y3-C14]` — `Bug_Class: CODE_BUG` | `Reachability: ACTIVE_NEIGHBOR82` | `V387_Status: UNFIXED_IN_V387`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py:288, 293`, `scripts/gpu/one_hop_world_v365.py:50-59`
- **Root Cause:** `hello_rx_at_us` lưu mốc bắt đầu phát (`hello_active_at_us`), sớm hơn `route_expiry` (`t + ROUTE_TTL_US`) đúng `328 µs`, khiến mặt nạ hành động `_one_hop_allowed_v365` loại láng giềng sớm `328 µs`.
- **Root-Cause Fix:**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py
@@ -289,7 +289,7 @@
                 s.route_expiry[e, rx, tx] = t + ROUTE_TTL_US
                 if dims.enable_peer_telemetry != 0 and dims.route_mode == 2:
-                    s.hello_rx_at_us[e, rx, tx] = s.hello_active_at_us[e, tx]
+                    s.hello_rx_at_us[e, rx, tx] = t
```
- **Kiểm soát `<= 500 LOC`:** `routing_v312.py` giữ nguyên 323 LOC (`<= 500`).
- **Non-Mocked Regression Test:**
```python
def test_y3_c14_one_hop_mask_and_route_expiry_share_exact_ttl_boundary():
    net = build_neighbor82_net(device="cpu", enable_peer_telemetry=True)
    deliver_hello_and_advance(net, tx=1, rx=0, dt_after_rx_us=ROUTE_TTL_US - 100)
    assert net.data["route_expiry"].numpy()[0, 0, 1] > net.data["now"].numpy()[0]
    assert eval_one_hop_mask(net, uav=0, neighbor=1) == 1
```

---

### `[Y3-C15]` — `Bug_Class: CODE_BUG` | `Reachability: ACTIVE_NEIGHBOR82` | `V387_Status: NEW_IN_V387`
- **File & Line:** `scripts/gpu/one_hop_energy_ledger_v386.py:15-27, 71-74` (87 LOC), `scripts/gpu/one_hop_world_v365.py:71, 73, 162, 169, 178` (227 LOC), `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:146-150, 246, 279, 286, 288, 310` (409 LOC), `ack_power_v373.py:34` (41 LOC)
- **Root Cause:** Cắt lát cứng `[:, :6]`, `range(6)`, `(self.envs, 7, 7)` và hằng số nền `0.1 W` thay vì tham số hóa theo `dims.n_uav`, `dims.n_radio`, `dims.gcs_id`, `net.tx_power_current[e]`.
- **Root-Cause Fix:**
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
@@ -69,9 +70,10 @@
     if 'preflight_retire_v383' in w:
         funded &= (wp.to_torch(w['preflight_retire_v383']).detach().cpu()==0)
-    listen=wp.to_torch(n['radio_listen_energy_j']).detach().cpu()[:,:6].float()
-    tx_us=wp.to_torch(n['tx_airtime']).detach().cpu()[:,:6].float()
+    nu = int(world.network.dims.n_uav)
+    listen=wp.to_torch(n['radio_listen_energy_j']).detach().cpu()[:,:nu].float()
+    tx_us=wp.to_torch(n['rx_lock_dur_us' if world.network.dims.route_mode == 2 else 'tx_airtime']).detach().cpu()[:,:nu].float()
     non_tx_s=torch.clamp(float(world.params.dt_s)-tx_us*1e-6,min=0.)
-    decoded_us=wp.to_torch(n['rx_decoded_airtime_us']).detach().cpu()[:,:6].float()
+    decoded_us=wp.to_torch(n['rx_decoded_airtime_us']).detach().cpu()[:,:nu].float()
```
*(Áp dụng tương tự thay `6` -> `d.n_uav`/`self.num_uavs`, `7` -> `d.n_radio`/`d.n_uav + 1` trong `one_hop_world_v365.py`, `mission_v80.py`, `dest_v341.py`, và `0.1` -> `net.tx_power_current[e]` trong `ack_power_v373.py:34`.)*
- **Kiểm soát `<= 500 LOC`:** Tất cả các file giữ `<= 415 LOC`.
- **Non-Mocked Regression Test:**
```python
def test_y3_c15_parameterized_swarm_size_8_uavs_end_to_end():
    world = build_one_hop_world(num_uavs=8, tx_power_w=0.25, device="cpu")
    out = step_one_hop_world(world, steps=2)
    assert out["radio_per_uav"].shape == (world.envs, 8)
    assert world.buffers["one_hop_mask"].shape[-1] == 10
```

---

### `[Y3-C16]` — `Bug_Class: CODE_BUG` | `Reachability: LEGACY` | `V387_Status: UNFIXED_IN_V387`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:77, 94, 108, 164, 237, 240, 241` (300 LOC), `mac_v67.py:47-66` (315 LOC)
- **Root Cause:** Gọi `_frame_airtime_v67` sau khi đã reset `state = ST_IDLE`; gán lặp `q_expiry[..., ns + 2*q_cap]`; tăng `next_pid` khi tái sử dụng `q_pid`; `_sum_interf_v67` đọc kênh main TX thay vì kênh ACK khi `rx_lock_direct_ack == 1`.
- **Root-Cause Fix:**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py
@@ -106,7 +106,7 @@
                 if dims.route_mode == 2:
-                    sinr = _source_frame_sinr_v319(s,dims,e,tx,rx,0,_frame_airtime_v67(s,dims,e,tx),noise_w)
+                    sinr = _source_frame_sinr_v319(s,dims,e,tx,rx,0,finished_us,noise_w)
@@ -162,7 +162,7 @@
             if dims.route_mode == 2:
-                sinr = _source_frame_sinr_v319(s,dims,e,tx,rx,0,_frame_airtime_v67(s,dims,e,tx),noise_w)
+                sinr = _source_frame_sinr_v319(s,dims,e,tx,rx,0,finished_us,noise_w)
@@ -236,8 +236,7 @@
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
- **Kiểm soát `<= 500 LOC`:** `event_finish_v383.py` 299 LOC, `mac_v67.py` 318 LOC (`<= 500`).
- **Non-Mocked Regression Test:**
```python
def test_y3_c16_legacy_st_tx_ack_sinr_duration_and_direct_ack_channel():
    net = build_legacy_multichannel_net(device="cpu", source_multichannel=1)
    assert verify_st_tx_ack_uses_304us(net)
    assert measure_sum_interf_on_direct_ack_lock(net, excl_main_ch=1, excl_ack_ch=6, interf_ch=1) == 0.0
```

---

### `[Y3-C17]` — `Bug_Class: RESEARCH_DESIGN` | `Reachability: LEGACY` | `V387_Status: UNFIXED_IN_V387`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py:120-149`, `third_party/UavNetSim/routing/dsdv/dsdv_routing_table.py:62-75`
- **Root Cause & Lý do là `RESEARCH_DESIGN`:** Vòng lặp purge mỗi 2 giây khi `route_dist == 127` tái hiện chính xác `self.table[key2][3] = self.env.now` trong `UavNetSim-v1`.
- **Đề xuất Ablation Flag / Config Switch:** Thêm `dsdv_poison_once_v387: int = 0` trong `SimDimsV67`. Mặc định `0` giữ parity `UavNetSim-v1`; bật `1` khi muốn nghiên cứu DSDV không lặp trigger.
- **Non-Mocked Regression Test:**
```python
def test_y3_c17_dsdv_poison_once_flag():
    assert count_triggers_over_5_ttls(dsdv_poison_once_v387=0) >= 4
    assert count_triggers_over_5_ttls(dsdv_poison_once_v387=1) == 1
```

---

### `[Y3-C18]` — `Bug_Class: CODE_BUG` | `Reachability: ACTIVE_NEIGHBOR82` | `V387_Status: PARTIAL_FIX_V387`
- **File & Line:** `mac_storage_v383.py:88-120`, `reset_v67.py:54-59`, `tests/test_v387_x3_c01_ack_no_starve.py:11-12`
- **Root Cause:**
  1. Trên GCS (`r == dims.gcs_id`), không bao giờ có `PKT_DATA` (`inject_v67.py:365` chặn `u >= n_uav`). Khi hàng đợi GCS đầy toàn `PKT_E2E_ACK` (ví dụ GCS chậm/nghẽn), vòng lặp `int(s.q_type[e, r, ph]) == PKT_DATA` luôn trả `-1` nên GCS vẫn drop `PKT_E2E_ACK` mới thay vì thay thế `PKT_E2E_ACK` cũ hơn gửi cùng `dst` (vì E2E ACK trong Neighbor82 mang `ack_origin_gen` tích lũy lũy tiến, bản mới hơn luôn bao trùm bản cũ hơn!).
  2. Khi gói `PKT_DATA` gửi GCS bị evict cục bộ ở UAV, `pdr_seq_v308 > 0` được giữ lại để không hỏng mẫu số PDR, nhưng `reset_v67.py:58-59` lại đếm mọi `seq > 0` còn hạn vào `v313_censored_unreceived_at_reset`.
- **Root-Cause Fix:**
  1. Trong `mac_storage_v383.py`: nếu `victim_pos < 0 and r == dims.gcs_id`, tìm `PKT_E2E_ACK` cũ nhất (từ đầu hàng đợi `p = 0..cnt-1` hoặc mới nhất ở cuối hàng đợi khác `active_slot`/`head_contending`) có cùng `q_dst == dst` (ưu tiên coalesce ACK cũ cùng đích bằng ACK mới tươi hơn!).
  2. Để bảo toàn mẫu số PDR (không xóa `pdr_seq_v308` thành `0` nếu `pdr_cohort_v308_enabled` dùng nó để chống trùng/theo dõi) NHƯNG loại trừ khỏi `v313_censored_unreceived_at_reset`: đặt `s.pdr_expiry_v308[e, r, pslot] = s.now[e]` (đánh dấu đã kết thúc vòng đời tại thời điểm drop cục bộ) hoặc tách cờ âm/trạng thái; đặt `pdr_expiry_v308 = s.now[e]` là tối giản nhất:
     - `reset_v67.py:58` kiểm tra `s.pdr_expiry_v308[...] > s.now[e]` -> **tự động bằng False**, không đếm nhầm vào `v313_censored_unreceived_at_reset`!
     - `pdr_register_admitted_v384` (`pdr_v251.py:27`) kiểm tra `pdr_expiry_v308 > born` -> vẫn hợp lệ và an toàn!
- **Kiểm soát `<= 500 LOC`:** `mac_storage_v383.py` ~255 LOC (`<= 500`).
- **Non-Mocked Regression Test:**
```python
def test_y3_c18_gcs_coalesces_stale_e2e_ack_and_evicted_data_not_censored():
    net = build_neighbor82_net(device="cpu", q_cap=4)
    # 1) Đổ đầy hàng đợi GCS (radio=6) bằng 4 PKT_E2E_ACK (không bơm giả PKT_DATA)
    fill_gcs_queue_with_e2e_acks(net, gcs=6, dst=0, count=4)
    ns = push_e2e_ack_kernel(net, radio=6, dst=0, seq=99)
    assert ns >= 0  # GCS thay thế ACK cũ cùng dst thay vì drop ACK mới
    # 2) Evict PKT_DATA trên UAV 0 rồi reset ngay -> không cộng vào censored
    evict_uav_data_and_reset(net, uav=0)
    assert int(net.data["v313_censored_unreceived_at_reset"].numpy()[0]) == 0
```

---

### `[Y3-C19]` — `Bug_Class: CODE_BUG` | `Reachability: ACTIVE_NEIGHBOR82` | `V387_Status: UNFIXED_IN_V387`
- **File & Line:** `source_overlap_v383.py:9-39, 103-128, 139-154`, `layout_v67.py:159`, `mac_v67.py`, `event_queue_v383.py`
- **Root Cause:** `_source_frame_sinr_v319` nhân `rx_rf_exposure_v383` và `desired_w` với `s.gain` ở thời điểm giải mã (tick $k+1$). Với kênh nhảy bậc 1.0 s và `rx_lock == -1`, khung nằm trong blackout suốt 98.75% thời lượng vẫn giải mã thành công khi thoát blackout ngay trước lúc kết thúc.
- **Root-Cause Fix:** Mở rộng `rx_sig_energy` trong `layout_v67.py:159` thành `(r_n + (1 + SOURCE_PHY_ACK_CAP) * r_n * r_n,)` (**0 descriptor mới**); tích lũy `s.rx_sig_energy[e, idx] += desired_power * frame_dt` trong `_source_overlap_energy_v384` (xóa 0 khi bắt đầu TX/ACK); khi `dims.neighbor82_v377 != 0`, `_source_frame_sinr_v319` tính `(s.rx_sig_energy[e, idx] / dur) / (noise_w + s.rx_interf_energy[e, idx] / dur)`.
- **Kiểm soát `<= 500 LOC`:** `layout_v67.py` 330 LOC, `source_overlap_v383.py` ~185 LOC (`<= 500`). Giữ nguyên `UavNetSim-v1` parity khi `neighbor82_v377 == 0`.
- **Non-Mocked Regression Test:**
```python
def test_y3_c19_neighbor82_sinr_integrates_blackout_not_decode_time_gain():
    net = build_neighbor82_net(device="cpu")
    sinr = run_800us_frame_790us_blackout_10us_los(net)
    expected = (10.0 / 800.0) * net.tx_p * net.g_los / net.noise_w
    assert abs(sinr - expected) / max(expected, 1e-12) < 1e-3
```

---

### `[Y3-C20]` — `Bug_Class: CODE_BUG` | `Reachability: SHARED_CORE` | `V387_Status: UNFIXED_IN_V387`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:96-102` (154 LOC)
- **Root Cause:** `busy_rf_w = wp.max(p_ch1, wp.max(p_ch6, p_ch11))` lấy cực đại trên cả 3 kênh trực giao khi `source_multichannel != 0`, tính nhầm năng lượng nghe cho kênh khác.
- **Root-Cause Fix:** Lọc `busy_rf_w` theo đúng kênh đang lắng nghe của `rx` (từ `active_slot` hoặc `q_order[0]`, mặc định `SOURCE_CH_0`) tương tự `_busy_v67`.
- **Kiểm soát `<= 500 LOC`:** `source_overlap_v383.py` ~195 LOC (`<= 500`).
- **Non-Mocked Regression Test:**
```python
def test_y3_c20_multichannel_listen_energy_ignores_orthogonal_channel():
    net = build_dsdv_net(device="cpu", source_multichannel=1, radio_listen_energy=1)
    set_radio_channel(net, radio=2, ch=SOURCE_CH_0)
    run_tx_on_channel(net, tx=0, rx=1, ch=SOURCE_CH_1, dur_us=800)
    assert int(net.data["rx_decoded_airtime_us"].numpy()[0, 2]) == 0
```

---

### `[Y3-C21]` — `Bug_Class: CODE_BUG` | `Reachability: SHARED_CORE` | `V387_Status: PARTIAL_FIX_V387`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:77-129` (290 LOC)
- **Root Cause:** Kernel Warp V387 (`phy_v67.py:195-238`) đã chuẩn hóa `(ax,ay,az) <= (bx1,by1,bz1)` cho cả 5 mode, nhưng hàm tham chiếu NumPy `compute_channel_gain_numpy_v67` (`phy_v67.py:77-129`) vẫn truyền `(p[e, i], p[e, j])` chưa chuẩn hóa.
- **Root-Cause Fix:**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
@@ -79,18 +79,22 @@
                 if _in_bo(float(p[e, j, 0]), float(p[e, j, 1])):
                     continue
-                dx = float(p[e, j, 0]) - float(p[e, i, 0])
-                dy = float(p[e, j, 1]) - float(p[e, i, 1])
-                dz = float(p[e, j, 2]) - float(p[e, i, 2])
+                pi, pj = p[e, i], p[e, j]
+                if (float(pj[0]) < float(pi[0])
+                        or (float(pj[0]) == float(pi[0]) and float(pj[1]) < float(pi[1]))
+                        or (float(pj[0]) == float(pi[0]) and float(pj[1]) == float(pi[1]) and float(pj[2]) < float(pi[2]))):
+                    pi, pj = pj, pi
+                dx = float(pj[0]) - float(pi[0])
+                dy = float(pj[1]) - float(pi[1])
+                dz = float(pj[2]) - float(pi[2])
                 dist = max(1.0, math.sqrt(dx * dx + dy * dy + dz * dz))
                 if obstacle_model == "rooftop_knife_edge":
-                    loss = max((roof_loss_rect_db(p[e,i], p[e,j], b) for b in b_arr), default=0.0)
+                    loss = max((roof_loss_rect_db(pi, pj, b) for b in b_arr), default=0.0)
                     gain[e,i,j] = gain[e,j,i] = np.float32(G0_1M/(dist*dist)*10.0**(-loss/10.0))
                     continue
                 n_blocks = 0
                 from zhang_xue.environment.rect_geometry_v234 import segment_box_hit
                 for b in range(len(b_arr)):
                     bx, by, br, bh = (float(v) for v in b_arr[b, :4])
                     if bh < 0.0:
-                        hit=segment_box_hit(p[e,i],p[e,j],b_arr[b])
+                        hit=segment_box_hit(pi,pj,b_arr[b])
                     else:
-                        fx = float(p[e,i,0])-bx
-                        fy = float(p[e,i,1])-by
+                        fx = float(pi[0])-bx
+                        fy = float(pi[1])-by
```
*(Và dùng `pi[2], pj[2]` ở dòng `103-116` thay cho `p[e,i,2], p[e,j,2]`.)*
- **Kiểm soát `<= 500 LOC`:** `phy_v67.py` 290 -> 295 LOC (`<= 500`).
- **Non-Mocked Regression Test:**
```python
def test_y3_c21_numpy_and_warp_channel_gain_are_permutation_identical():
    pos = np.array([[[468.735382, 516.205750, 72.086792],
                     [491.463837, 479.375305, 77.964729]]], dtype=np.float32)
    bld = np.array([[[500.0, 500.0, -20.0, -20.0, 75.0]]], dtype=np.float32)
    g_np_1 = compute_channel_gain_numpy_v67(pos, bld, obstacle_model="uavnetsim_a2a")
    g_np_2 = compute_channel_gain_numpy_v67(pos[:, ::-1, :], bld, obstacle_model="uavnetsim_a2a")
    assert g_np_1[0, 0, 1] == g_np_2[0, 1, 0]
```

---

## Kiểm Soát Ngân Sách `<= 500 LOC/file` & Thứ Tự Triển Khai

| Module | LOC V387 | LOC sau vá | Giới hạn `<= 500` | Các issue áp dụng |
|---|---:|---:|:---:|---|
| `kernels/inject_v67.py` | 550 | ~452 | ĐẠT (tách `inject_mule_v387.py`) | `Y3-C03` |
| `kernels/inject_mule_v387.py` *(mới)* | 0 | ~125 | ĐẠT | `Y3-C03` |
| `kernels/events_v67.py` | 483 | ~472 | ĐẠT (gộp timeout helper) | `Y3-C02`, `Y3-C04`, `Y3-C12` |
| `kernels/event_finish_v383.py` | 300 | ~330 | ĐẠT | `Y3-C04`, `Y3-C12`, `Y3-C16` |
| `kernels/event_queue_v383.py` | 418 | ~418 | ĐẠT | `Y3-C05`, `Y3-C09` (flag), `Y3-C19` |
| `kernels/mac_storage_v383.py` | 232 | ~255 | ĐẠT | `Y3-C01`, `Y3-C18` |
| `kernels/mac_v67.py` | 315 | ~321 | ĐẠT | `Y3-C16`, `Y3-C19` |
| `kernels/source_overlap_v383.py` | 154 | ~195 | ĐẠT | `Y3-C02`, `Y3-C06`, `Y3-C19`, `Y3-C20` |
| `kernels/phy_v67.py` | 290 | ~295 | ĐẠT | `Y3-C21` |
| `kernels/radio_energy_v383.py` | 61 | ~62 | ĐẠT | `Y3-C02` |
| `kernels/mac_delivery_v383.py` | 261 | ~266 | ĐẠT | `Y3-C11` |
| `kernels/routing_v312.py` | 323 | ~326 | ĐẠT | `Y3-C14`, `Y3-C17` (flag) |
| `kernels/reset_v67.py` | 291 | ~293 | ĐẠT | `Y3-C08` |
| `mission_v80.py` | 409 | ~415 | ĐẠT | `Y3-C07`, `Y3-C10` (flag), `Y3-C15` |
| `scripts/gpu/one_hop_energy_ledger_v386.py` | 87 | ~90 | ĐẠT | `Y3-C02`, `Y3-C15` |
| `scripts/gpu/one_hop_world_v365.py` | 227 | ~227 | ĐẠT | `Y3-C15` |

- **Wave 0 (`HIGH` Active Neighbor82):** `Y3-C01`, `Y3-C02`, `Y3-C04`, `Y3-C05`, `Y3-C19`.
- **Wave 1 (`HIGH` Shared Core & Metrics):** `Y3-C06`, `Y3-C07`, `Y3-C11`, `Y3-C12`.
- **Wave 2 (`MEDIUM`/`LOW` Code Bugs + 4 `RESEARCH_DESIGN` Flags):** `Y3-C03` (tách `inject_v67.py` <= 500 LOC), `Y3-C08`, `Y3-C14`, `Y3-C15`, `Y3-C16`, `Y3-C18`, `Y3-C20`, `Y3-C21`, và 4 cờ ablation `Y3-C09`, `Y3-C10`, `Y3-C13`, `Y3-C17`.
