# KẾ HOẠCH SỬA LỖI HỢP NHẤT (DUAL-FIX SYNTHESIZED REMEDIATION PLAN) — V386 DOMAIN X1 (DELTA AUDIT V385 → V386)

**Nguồn đối chiếu:**
- Báo cáo Trọng tài: `v386_arbiter_reports/domainX1_arbiter.md` (10 lỗi xác nhận: `X1-C01` .. `X1-C10`; loại trừ `X1-R01` `ARBITER_REJECTED`)
- Thiết kế sửa lỗi A: `v386_fix_reports/domainX1_fixA.md`
- Thiết kế sửa lỗi B: `v386_fix_reports/domainX1_fixB.md`
- Mã nguồn kiểm chứng xung đột: `V386_FULL_SOURCE_99_ISSUE_CPU_EVIDENCE_20261210/SOURCE`

---

## 1. PHÂN LOẠI HÀNH ĐỘNG (`CODE_BUG` vs. `RESEARCH_DESIGN`) & KIỂM SOÁT `<= 500 LOC/FILE`

### 1.1. Phân tách `CODE_BUG` và `RESEARCH_DESIGN`

| Nhóm | Mã lỗi | Mức độ | Phân loại & Hành động bắt buộc |
| :--- | :--- | :--- | :--- |
| **CODE_BUG (Bắt buộc vá tận gốc)** | `X1-C01`, `X1-C02`, `X1-C05`, `X1-C06` | **HIGH** | Vá triệt để trên kernel Warp, energy ledger, MAC storage eviction, và checkpoint/episode metrics. |
| **CODE_BUG (Bắt buộc vá tận gốc)** | `X1-C03`, `X1-C04`, `X1-C07`, `X1-C08` (AoI decay), `X1-C09` | **MEDIUM** | Vá triệt để `funded_idle_baseline_v386`, `train_joint_radio_v345.py`, `radio_energy_v383.py`, AoI decay trong `mission_v288.py`, và `train_one_hop_power_v365.py` + đính chính CSV. |
| **CODE_BUG (Bắt buộc vá tận gốc)** | `X1-C10` | **LOW** | Bổ sung `one_hop_energy_ledger_v386.py` & `one_hop_episode_metrics_v383.py` vào `test_v383_owned_module_sizes.py` và mở rộng Non-Mocked Regression Tests cho các nhánh biên. |
| **RESEARCH_DESIGN (Config Switch / Ablation)** | `X1-C08` (`above` unlatch + Team vs. GCS belief) | **MEDIUM** | **Không tự ý đổi hành vi mặc định V288/V386**; bổ sung tham số ablation opt-in (`v288_latch_discovery: bool = False`, `v288_belief_source: str = 'uav_max'`) để phục vụ thực nghiệm đối chứng mà không phá vỡ chuẩn V288. |

> **Lưu ý loại trừ (`ARBITER_REJECTED`):** `X1-R01` đã bị Trọng tài bác bỏ do lỗi trích dẫn tên file test không tồn tại và nhầm cấu trúc trường `NetworkBuffersV67` (`state`/`tx_slot` thay vì `s.state[e,r]`/`s.active_slot[e,r]`), không đưa vào kế hoạch vá.

---

### 1.2. Bảng kiểm soát giới hạn `<= 500 LOC/file` (Baseline V386 → Sau khi vá V387)

| File Production | V386 LOC | Dự kiến sau vá | Trạng thái & Chiến lược giữ `<= 500 LOC` |
| :--- | :---: | :---: | :--- |
| `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py` | 291 | ~301 | An toàn (`<= 500`). |
| `research/zhang_xue/src/zhang_xue/gpu/kernels/rect_geometry_v234.py` | <250 | +10 | An toàn (`<= 500`). |
| `research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py` | <250 | +10 | An toàn (`<= 500`). |
| `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py` | 228 | ~246 | An toàn (`<= 500`). |
| `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py` | 61 | ~71 | An toàn (`<= 500`). |
| `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py` | 163 | ~181 | An toàn (`<= 500`). |
| `scripts/gpu/one_hop_energy_ledger_v386.py` | 67 | ~79 | An toàn (`<= 500`). |
| `scripts/gpu/one_hop_episode_metrics_v383.py` | 42 | ~63 | An toàn (`<= 500`), nhận thêm helper `snapshot_neighbor82_metrics_v386` từ `X1-C09`. |
| `scripts/gpu/train_one_hop_power_v365.py` | **481** | **~483** | **Chạm trần 500 LOC!** Áp dụng thiết kế của Fix A: tách `snapshot_neighbor82_metrics_v386` sang `one_hop_episode_metrics_v383.py` để giữ `train_one_hop_power_v365.py` ở ~483 LOC (còn dư ~17 LOC an toàn). |
| `scripts/gpu/train_joint_radio_v345.py` | <320 | +14 | An toàn (`<= 500`). |
| `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py` | 483 | 483 (không sửa) | Giữ nguyên 483 LOC. |

---

## 2. MA TRẬN SO SÁNH FIX A vs. FIX B & QUYẾT ĐỊNH HỢP NHẤT (10/10 LỖI)

| Mã lỗi | Điểm đồng thuận (A & B) | Điểm khác biệt / Xung đột (A vs. B) | Quyết định Hợp nhất (Optimal Synthesis) |
| :--- | :--- | :--- | :--- |
| **`X1-C01`** (`HIGH`, `CODE_BUG`) | Cả hai đều chuẩn hóa thứ tự hai đầu mút trước khi tính PLOS/obstacle để khôi phục đối xứng `(i, j) == (j, i)`. | **A:** Chuẩn hóa lexicographic theo tọa độ `(x, y, z)` cho **mọi** `obstacle_model_id ∈ {0..4}` ở `phy_v67.py` VÀ vá thêm `rect_geometry_v234.py`, `roof_diffraction_v250.py`.<br>**B:** Chỉ hoán đổi theo chỉ số `if i > j:` trong `phy_v67.py`. | **Chọn Fix A:** Chuẩn hóa theo tọa độ `(x, y, z)` mạnh hơn `i > j` vì bất biến ngay cả khi hoán đổi vị trí/chỉ số 2 UAV hoặc gọi trực tiếp `@wp.func` trong `rect_geometry_v234.py` và `roof_diffraction_v250.py`. |
| **`X1-C02`** (`HIGH`, `CODE_BUG`) | Cả hai chuẩn hóa `ack_eff = float(ack_power_w) if float(ack_power_w) > 0.0 else base_rf` khớp `ack_rf_v383.py`. | **A:** Trả về `raw_flight_j = float(prop.sum())` và kiểm tra `raw_flight_j < -1e-3`.<br>**B:** Trả về `min_flight_j = float(prop.min())` (kèm `flight_raw_j = float(prop.sum())`) và kiểm tra `min_flight_j < -1e-3`. | **Chọn Fix B (`min_flight_j`):** Trong multi-env (`envs > 1`), `prop.sum()` có thể làm env có `propulsion_j > 0` che khuất env khác bị `propulsion_j < -1e-3`. Kiểm tra `min_flight_j < -1e-3` bắt lỗi chính xác ở cấp độ từng env. |
| **`X1-C03`** (`MEDIUM`, `CODE_BUG`) | Cả hai tính `listen_nom = idle_exposure + max(0.0, rx_w - idle_w) * decoded_s` từ `rx_decoded_airtime_us` và scale `idle_exposure * clamp(listen / listen_nom, 0.0, 1.0)`. | Không có xung đột. Chỉ giữ 3 chữ ký tham số hiện có để không phá vỡ ABI. | **Hợp nhất A & B** (công thức đồng nhất, 0 thay đổi ABI). |
| **`X1-C04`** (`MEDIUM`, `CODE_BUG`) | Cả hai gọi `funded_idle_baseline_v386(world, pre_active, radio_idle_power_w)` và truyền `radio_idle_baseline_j=idle_baseline` vào ledger trong `train_joint_radio_v345.py`. | **A:** Cập nhật `_frame_radio_energy_j_per_world` đọc `step_radio_energy_j` khi `_actual_radio_v383` bật.<br>**B:** Thay lệnh gọi `_frame_radio_energy_j_per_world` trong `run_joint_radio_cpu_v345` bằng `decompose_step_energy_v386(world, battery_pre, ack_w)` và cộng `listen_energy_sum` / `energy_sum` từ phân rã ledger thực. | **Kết hợp A + B:** Vừa sửa `_frame_radio_energy_j_per_world` (Fix A) để mọi caller khác của helper này không bị sai, vừa dùng `decompose_step_energy_v386` + `funded_idle_baseline_v386` trong `run_joint_radio_cpu_v345` (Fix B) để đồng bộ ledger với `train_one_hop_power_v365.py`. |
| **`X1-C05`** (`HIGH`, `CODE_BUG`) | Cả hai mở rộng điều kiện eviction ngoài `neighbor82_v377 != 0`, bảo vệ gói head đang truyền/active, và thêm pass-2 fallback tìm gói non-head cũ nhất đã ACK. | **A:** Xóa hẳn `dims.neighbor82_v377 != 0` cho mọi `mac_storage_v383`. Bảo vệ `head_slot = q_order[e, r, 0]` khi `s.state[e, r] != ST_IDLE`.<br>**B:** Thay bằng `dims.route_mode == 2` (Neighbor82 + DSDV, giữ nguyên legacy `route_mode != 2`). Bảo vệ `p == 0` khi `DIFS/BACKOFF/SIFS` hoặc `active_slot >= 0`. | **Kết hợp B (`dims.route_mode == 2`) + A (`mac_busy` & `head_slot`):** Giữ gate `dims.route_mode == 2` của Fix B để không làm đổi hành vi các mode legacy, kết hợp cơ chế `mac_busy = (int(s.state[e, r]) != ST_IDLE)` + `head_slot` của Fix A và pass-2 ACK fallback (cả A & B) để bao phủ mọi trạng thái MAC bận (`DATA`, `SIFS`, `ACK_WAIT`, `BACKOFF`, `DIFS`). |
| **`X1-C06`** (`HIGH`, `CODE_BUG`) | Cả hai thêm `METRIC_KEYS`, backfill `'counts'` cho checkpoint V385 cũ, và luôn xuất đủ 5 khóa `mean_*` (`None` nếu `count == 0`). | **A:** Backfill `counts` **trước** khi cộng `state['episodes'] += 1` (tránh sai số dùng `episodes - 1`).<br>**B:** Backfill sau khi cộng nên phải tính `episodes - 1`. | **Chọn Fix A:** Backfill trước khi tăng `state['episodes']` giúp code sạch, không có bẫy `episodes - 1`. |
| **`X1-C07`** (`MEDIUM`, `CODE_BUG`) | Cả hai chuyển Kahan subtraction lên trước để lấy `actual[e, u] = bat_pre - new_bat`, rồi nhân `radio_listen_energy_j`, `hello_extra_energy_j`, `data_extra_energy_j` với `funded_fraction`. | **A:** Nhân thẳng `funded_fraction` ở mọi bước.<br>**B:** Thêm `if funded_fraction < 1.0:` để khi đủ pin (`funded_fraction == 1.0`), các trường năng lượng phụ giữ nguyên giá trị bit-exact. | **Kết hợp A + B:** Tính Kahan trước để có `funded_fraction` chính xác, và dùng guard `if funded_fraction < 1.0:` của Fix B để bảo toàn bit-exactness khi không cạn pin. |
| **`X1-C08`** (`MEDIUM`, `CODE_BUG` + `RESEARCH_DESIGN`) | Cả hai phân tách **AoI decay `wp.exp(-eta * age)`** là `CODE_BUG` và **`above` unlatch + Team vs. GCS belief** là `RESEARCH_DESIGN` (opt-in ablation flags). | **A:** Truyền `b['episode_step']` (`age = max(0, int(ep_step[e]) - gen)`) để đúng per-env sau `auto_reset_gpu()`.<br>**B:** Truyền `int(getattr(world, 't', 0))`. | **Chọn Fix A (`b['episode_step']`):** Kiểm chứng trực tiếp trong `mission_v288.py` (kế thừa `WarpParallelMissionV80`) cho thấy mỗi env có thể reset độc lập qua `auto_reset_gpu()`, nên `b['episode_step']` mới phản ánh đúng tuổi thông tin (`age`) từng env. |
| **`X1-C09`** (`MEDIUM`, `CODE_BUG`) | Cả hai chia `power_hello_sum` / `power_data_sum` cho `active_uav_seconds`, tích lũy `h[active].sum()`, snapshot Neighbor82 trước `auto_reset_gpu()`, và đính chính CSV `V385-W2-C02`, `V385-W5-C15`. | **A:** Tách `snapshot_neighbor82_metrics_v386` sang `one_hop_episode_metrics_v383.py` → `train_one_hop_power_v365.py` chỉ ~483 LOC.<br>**B:** Inline 6 dòng vào `train_one_hop_power_v365.py` → lên ~492 LOC (sát trần 500 LOC). | **Chọn Fix A:** Tách helper sang `one_hop_episode_metrics_v383.py` để tuân thủ an toàn quy tắc `<= 500 LOC/file`. |
| **`X1-C10`** (`LOW`, `CODE_BUG`) | Cả hai cập nhật `tests/test_v383_owned_module_sizes.py` và bổ sung test hồi quy không mock cho `X1-C01..C09`. | **A:** Gom 9 test vào 1 file mới `tests/test_v387_domain_x1_remediation.py`.<br>**B:** Bổ sung trực tiếp vào 4 file `tests/test_v386_*.py` hiện có + các file test liên quan. | **Kết hợp A + B:** Cập nhật `test_v383_owned_module_sizes.py` (đưa đủ `one_hop_energy_ledger_v386.py` & `one_hop_episode_metrics_v383.py`), đồng thời đặt bộ test hồi quy đầy đủ vào `tests/test_v387_domain_x1_remediation.py` (dễ chạy độc lập làm Release Gate V387). |

---

## 3. LỘ TRÌNH TRIỂN KHAI & BẢN VÁ HỢP NHẤT (WAVE 0 → WAVE 1 → WAVE 2)

### WAVE 0 — `HIGH` PRIORITY `CODE_BUG` (`X1-C01`, `X1-C02`, `X1-C05`, `X1-C06`)

Thứ tự phụ thuộc:
1. `phy_v67.py`, `rect_geometry_v234.py`, `roof_diffraction_v250.py` (`X1-C01`) — độc lập, sửa ở tầng kernel vật lý.
2. `mac_storage_v383.py` (`X1-C05`) — độc lập, sửa ở tầng MAC queue.
3. `one_hop_energy_ledger_v386.py` (`X1-C02`) → `train_one_hop_power_v365.py` (`X1-C02`, phần gọi ledger).
4. `one_hop_episode_metrics_v383.py` (`X1-C06`) — độc lập, chuẩn hóa schema checkpoint & metrics.

#### `[X1-C01]` Đối xứng PLOS & chướng ngại vật ở mọi `obstacle_model_id ∈ {0..4}`
- **File:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/rect_geometry_v234.py`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py`
- **Bản vá hợp nhất (Fix A — chuẩn hóa lexicographic `(x, y, z)`):**

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
@@ -196,6 +196,17 @@
     tx_pos=wp.vec3(s.x[e,i],s.y[e,i],s.z[e,i])
     rx_pos=wp.vec3(s.x[e,j],s.y[e,j],s.z[e,j])
+    # Chuẩn hóa thứ tự hai đầu mút theo (x, y, z) để bất biến phép cộng dấu phẩy động
+    # và đảm bảo đối xứng PLOS(i, j) == PLOS(j, i) ở mọi obstacle_model_id (0..4).
+    swap_ends=(tx_pos[0]>rx_pos[0]) or (
+        tx_pos[0]==rx_pos[0] and (
+            tx_pos[1]>rx_pos[1] or (tx_pos[1]==rx_pos[1] and tx_pos[2]>rx_pos[2])
+        )
+    )
+    p0=rx_pos if swap_ends else tx_pos
+    p1=tx_pos if swap_ends else rx_pos
     if obs.obstacle_model_id==0:
-        plos=plos_rect_cyl_v234(tx_pos,rx_pos,obs.cyl_center_x,obs.cyl_center_y,obs.cyl_r,obs.cyl_h)
+        plos=plos_rect_cyl_v234(p0,p1,obs.cyl_center_x,obs.cyl_center_y,obs.cyl_r,obs.cyl_h)
     elif obs.obstacle_model_id==1:
-        plos=plos_rect_box_v234(tx_pos,rx_pos,obs.box_min_x,obs.box_max_x,obs.box_min_y,obs.box_max_y,obs.box_h)
+        plos=plos_rect_box_v234(p0,p1,obs.box_min_x,obs.box_max_x,obs.box_min_y,obs.box_max_y,obs.box_h)
     elif obs.obstacle_model_id==2:
-        plos=plos_two_box_v234(tx_pos,rx_pos,obs.box_min_x,obs.box_max_x,obs.box_min_y,obs.box_max_y,obs.box_h,obs.box2_min_x,obs.box2_max_x,obs.box2_min_y,obs.box2_max_y,obs.box2_h)
+        plos=plos_two_box_v234(p0,p1,obs.box_min_x,obs.box_max_x,obs.box_min_y,obs.box_max_y,obs.box_h,obs.box2_min_x,obs.box2_max_x,obs.box2_min_y,obs.box2_max_y,obs.box2_h)
     elif obs.obstacle_model_id==3:
-        plos=plos_v241(tx_pos,rx_pos,obs.cyl_center_x,obs.cyl_center_y,obs.cyl_r,obs.cyl_h,obs.box_min_x,obs.box_max_x,obs.box_min_y,obs.box_max_y,obs.box_h,obs.box2_min_x,obs.box2_max_x,obs.box2_min_y,obs.box2_max_y,obs.box2_h)
+        plos=plos_v241(p0,p1,obs.cyl_center_x,obs.cyl_center_y,obs.cyl_r,obs.cyl_h,obs.box_min_x,obs.box_max_x,obs.box_min_y,obs.box_max_y,obs.box_h,obs.box2_min_x,obs.box2_max_x,obs.box2_min_y,obs.box2_max_y,obs.box2_h)
     else:
-        plos=plos_roof_v250(tx_pos,rx_pos,obs)
+        plos=plos_roof_v250(p0,p1,obs)
```

> Áp dụng tương tự helper chuẩn hóa `(p0, p1)` ở đầu các hàm `los_rect_cyl_v234` / `los_rect_box_v234` (`rect_geometry_v234.py`) và `los_roof_v250` / `roof_excess_loss_db_v250` (`roof_diffraction_v250.py`) để bảo vệ cả các lời gọi trực tiếp không đi qua `phy_v67.py`.

---

#### `[X1-C02]` Chuẩn hóa `ack_power_w == 0.0` (inherit `base_rf`) và phát hiện residual âm theo từng env
- **File:** `scripts/gpu/one_hop_energy_ledger_v386.py`, `scripts/gpu/train_one_hop_power_v365.py`
- **Bản vá hợp nhất (Agreement + Fix B `min_flight_j`):**

```diff
--- a/scripts/gpu/one_hop_energy_ledger_v386.py
+++ b/scripts/gpu/one_hop_energy_ledger_v386.py
@@ -23,7 +23,8 @@
     p = world.params
     idle_w = float(p.radio_idle_power_w)
     rx_w = float(p.radio_rx_power_w)
-    ack_w = float(p.ack_power_w)
+    base_rf = float(p.rf_power_w)
+    ack_w = float(p.ack_power_w) if float(p.ack_power_w) > 0.0 else base_rf
     hello_base_w = float(p.hello_power_w)
     data_base_w = float(p.data_power_w)
     tx_overhead_w = float(p.radio_tx_overhead_w)
@@ -43,10 +44,12 @@
         + radio_listen_j
         + float(idle_baseline_j)
     )
-    propulsion_j = np.maximum(0.0, total_j - radio_j)
+    prop_raw = total_j - radio_j
+    propulsion_j = np.maximum(0.0, prop_raw)
     return {
         'total_energy_j': float(total_j.sum()),
         'flight_energy_j': float(propulsion_j.sum()),
+        'min_flight_j': float(prop_raw.min()),
         'radio_energy_j': float(radio_j.sum()),
         'radio_idle_energy_j': float(idle_baseline_j),
         'radio_listen_energy_j': float(radio_listen_j.sum()),
```

```diff
--- a/scripts/gpu/train_one_hop_power_v365.py
+++ b/scripts/gpu/train_one_hop_power_v365.py
@@ -290,7 +290,7 @@
     # (Trong vòng lặp step)
     step_ledger = decompose_step_energy_v386(world, bat_pre, idle_baseline_j=idle_base_j)
-    if step_ledger['flight_energy_j'] < -1e-3:
+    if step_ledger['min_flight_j'] < -1e-3:
         raise RuntimeError(f"Negative flight energy residual detected: {step_ledger['min_flight_j']}")
```

---

#### `[X1-C05]` Sửa lỗi eviction `mac_storage_v383.py` cho DSDV, bảo vệ head slot bận và fallback ACK
- **File:** `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py`
- **Bản vá hợp nhất (Fix B `route_mode == 2` + Fix A `mac_busy`/`head_slot` + Pass-2 ACK fallback):**

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py
@@ -76,12 +76,20 @@
 @wp.func
 def _evict_oldest_v383(s: NetworkBuffersV67, dims: NetworkDimsV67, e: int, r: int):
-    if dims.neighbor82_v377 != 0 and s.q_len[e, r] >= dims.q_cap:
+    if dims.route_mode == 2 and s.q_len[e, r] >= dims.q_cap:
+        mac_busy = (int(s.state[e, r]) != ST_IDLE)
+        head_slot = s.q_order[e, r, 0] if s.q_len[e, r] > 0 else -1
         victim_p = -1
+        # Pass 1: Tìm gói non-ACK cũ nhất (bảo vệ head_slot khi MAC đang bận)
         for p in range(s.q_len[e, r]):
             sl = s.q_order[e, r, p]
+            if mac_busy and sl == head_slot:
+                continue
             if s.pkt_type[e, r, sl] != PKT_ACK:
                 victim_p = p
                 break
+        # Pass 2: Nếu toàn bộ non-head là ACK, evict gói ACK non-head cũ nhất
+        if victim_p < 0:
+            for p in range(s.q_len[e, r]):
+                sl = s.q_order[e, r, p]
+                if mac_busy and sl == head_slot:
+                    continue
+                victim_p = p
+                break
         if victim_p >= 0:
             ...
```

---

#### `[X1-C06]` Backfill `'counts'` cho checkpoint V385 cũ và ổn định schema `episode_summary`
- **File:** `scripts/gpu/one_hop_episode_metrics_v383.py`
- **Bản vá hợp nhất (Fix A — backfill trước khi tăng `episodes`):**

```diff
--- a/scripts/gpu/one_hop_episode_metrics_v383.py
+++ b/scripts/gpu/one_hop_episode_metrics_v383.py
@@ -5,6 +5,8 @@
+METRIC_KEYS = ('coverage', 'pdr', 'throughput_kbps', 'aoi_mean', 'energy_per_bit')
+
 def new_episode_state():
     return {
         'episodes': 0,
         'sums': {k: 0.0 for k in METRIC_KEYS},
+        'counts': {k: 0 for k in METRIC_KEYS},
     }
@@ -26,12 +28,17 @@
 def capture_completed_episodes(world, reward, state):
+    if 'counts' not in state:
+        # Backfill checkpoint V385 cũ trước khi tăng state['episodes']
+        prev_ep = int(state.get('episodes', 0))
+        state['counts'] = {
+            k: prev_ep if state.get('sums', {}).get(k, 0.0) != 0.0 else 0
+            for k in METRIC_KEYS
+        }
     ...
     state['episodes'] += 1
     for k in METRIC_KEYS:
         if val is not None:
             state['sums'][k] += float(val)
             state['counts'][k] += 1
@@ -38,6 +45,6 @@
 def episode_summary(state):
     counts = state.get('counts', {})
-    return {f'mean_{k}': state['sums'][k] / counts[k] for k in METRIC_KEYS if counts.get(k, 0) > 0}
+    return {
+        f'mean_{k}': (state['sums'][k] / counts[k] if counts.get(k, 0) > 0 else None)
+        for k in METRIC_KEYS
+    }
```

---

### WAVE 1 — `MEDIUM` PRIORITY `CODE_BUG` & `RESEARCH_DESIGN` (`X1-C03`, `X1-C04`, `X1-C07`, `X1-C08`, `X1-C09`)

Thứ tự phụ thuộc:
1. `one_hop_energy_ledger_v386.py` (`X1-C03`) & `radio_energy_v383.py` (`X1-C07`) — hoàn tất tầng đo đạc năng lượng.
2. `train_joint_radio_v345.py` (`X1-C04`) — phụ thuộc `funded_idle_baseline_v386` & `decompose_step_energy_v386` từ bước 1.
3. `mission_v288.py` (`X1-C08`: AoI decay `CODE_BUG` + ablation flags `RESEARCH_DESIGN`).
4. `one_hop_episode_metrics_v383.py` → `train_one_hop_power_v365.py` (`X1-C09`) + đính chính `99_ISSUE_V386_INDEPENDENT_CPU_ADJUDICATION.csv`.

#### `[X1-C03]` Scale `funded_idle_baseline_v386` theo `listen_nom` khi `rx_w > idle_w`
- **File:** `scripts/gpu/one_hop_energy_ledger_v386.py`
- **Bản vá hợp nhất (0 thay đổi ABI):**

```diff
--- a/scripts/gpu/one_hop_energy_ledger_v386.py
+++ b/scripts/gpu/one_hop_energy_ledger_v386.py
@@ -58,10 +58,14 @@
 def funded_idle_baseline_v386(world, pre_active, radio_idle_power_w):
     p = world.params
     dt_s = float(p.slot_us) * 1e-6
     idle_w = float(radio_idle_power_w)
+    rx_w = float(p.radio_rx_power_w)
     active_mask = np.asarray(pre_active, dtype=bool)
     idle_exposure = float(active_mask.sum()) * idle_w * dt_s
     listen = float((world.network.state.radio_listen_energy_j.numpy() * active_mask).sum())
-    return min(idle_exposure, listen)
+    decoded_s = float((world.network.state.rx_decoded_airtime_us.numpy() * active_mask).sum()) * 1e-6
+    listen_nom = idle_exposure + max(0.0, rx_w - idle_w) * decoded_s
+    if listen_nom <= 0.0:
+        return 0.0
+    funded_frac = min(1.0, max(0.0, listen / listen_nom))
+    return idle_exposure * funded_frac
```

---

#### `[X1-C04]` Khôi phục parity năng lượng trong `train_joint_radio_v345.py`
- **File:** `scripts/gpu/train_joint_radio_v345.py`
- **Bản vá hợp nhất (Kết hợp Fix A `_frame_radio_energy_j_per_world` + Fix B `decompose_step_energy_v386`):**

```diff
--- a/scripts/gpu/train_joint_radio_v345.py
+++ b/scripts/gpu/train_joint_radio_v345.py
@@ -16,6 +16,10 @@
+from scripts.gpu.one_hop_energy_ledger_v386 import (
+    decompose_step_energy_v386,
+    funded_idle_baseline_v386,
+)
+
 def _frame_radio_energy_j_per_world(world, battery_pre):
-    return np.maximum(0.0, battery_pre - world.network.state.battery_j.numpy()).sum(axis=1)
+    if getattr(world.params, '_actual_radio_v383', False):
+        return world.network.state.step_radio_energy_j.numpy().sum(axis=1)
+    return np.maximum(0.0, battery_pre - world.network.state.battery_j.numpy()).sum(axis=1)
```
Và bên trong `run_joint_radio_cpu_v345` (vòng lặp step):
```diff
+    pre_active = world.network.state.active.numpy().copy()
     battery_pre = world.network.state.battery_j.numpy().copy()
     ... # world.step(...)
+    idle_baseline = funded_idle_baseline_v386(world, pre_active, world.params.radio_idle_power_w)
+    step_ledger = decompose_step_energy_v386(world, battery_pre, radio_idle_baseline_j=idle_baseline)
+    listen_energy_sum += step_ledger['radio_listen_energy_j']
+    energy_sum += step_ledger['radio_energy_j']
```

---

#### `[X1-C07]` Scale các bộ đếm năng lượng radio phụ theo `funded_fraction` khi cạn pin
- **File:** `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py`
- **Bản vá hợp nhất (Kết hợp Fix A Kahan-first + Fix B guard `funded_fraction < 1.0`):**

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
@@ -47,13 +47,19 @@
     bat_pre = s.battery_j[e, u]
-    actual[e, u] = wp.min(total_j, bat_pre)
     y = total_j - s.kahan_comp_j[e, u]
     t = bat_pre - y
     new_bat = wp.max(0.0, t)
     s.kahan_comp_j[e, u] = (new_bat - bat_pre) + y
     s.battery_j[e, u] = new_bat
+    funded = wp.max(0.0, bat_pre - new_bat)
+    actual[e, u] = funded
+    if total_j > 0.0:
+        funded_fraction = wp.min(1.0, funded / total_j)
+        if funded_fraction < 1.0:
+            s.radio_listen_energy_j[e, u] *= funded_fraction
+            s.hello_extra_energy_j[e, u] *= funded_fraction
+            s.data_extra_energy_j[e, u] *= funded_fraction
```

---

#### `[X1-C08]` Sửa AoI decay trong `mission_v288.py` (`CODE_BUG`) + Tách cờ Ablation (`RESEARCH_DESIGN`)
- **File:** `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py`
- **Quyết định kiến trúc:**
  - **`CODE_BUG`:** Bổ sung suy giảm AoI `wp.exp(-eta * age)` vào `_compute_zhang_reward_v288` sử dụng `b['episode_step']` (Fix A) để chính xác trên từng env sau `auto_reset_gpu()`.
  - **`RESEARCH_DESIGN`:** Giữ nguyên hành vi mặc định của V288 (`above` chốt một chiều theo V288 spec, fusion từ `ledger_pos/neg` các UAV); bổ sung tham số ablation opt-in (`v288_latch_discovery: bool = True` mặc định hoặc `v288_unlatch_on_drop: bool = False`, `v288_belief_source: str = 'uav_max'`) để chạy thực nghiệm đối chứng không ảnh hưởng baseline.

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
@@ -54,14 +54,23 @@
                                    blocked: wp.array(dtype=wp.uint8),
                                    failed: wp.array(dtype=wp.uint8),
                                    logmf: float,logme:float,threshold:float,
-                                   zhang_max: int, static_raw_count:int):
+                                   zhang_max: int, static_raw_count:int,
+                                   ep_step: wp.array(dtype=wp.int32),
+                                   eta_aoi: float,
+                                   unlatch_on_drop: int):
         e,c=wp.tid()
         ...
         for u in range(N_UAV):
             if net.ledger_gen[e,u,u,c] >= 0:
                 factor=1.0 if static_raw_count!=0 else 1.0/256.0
-                plus=float(net.ledger_pos[e,u,u,c])*factor
-                minus=float(net.ledger_neg[e,u,u,c])*factor
+                age=float(wp.max(0, ep_step[e] - net.ledger_gen[e,u,u,c]))
+                decay=wp.exp(-eta_aoi * age) if eta_aoi > 0.0 else 1.0
+                plus=float(net.ledger_pos[e,u,u,c])*factor*decay
+                minus=float(net.ledger_neg[e,u,u,c])*factor*decay
                 ...
         currently_above=ds[0]>=threshold
         if currently_above and above[e,c]==wp.uint8(0):
             crossings[e,c]=wp.uint8(1)
-        above[e,c]=wp.uint8(1) if currently_above else wp.uint8(0)
+        if unlatch_on_drop != 0:
+            above[e,c]=wp.uint8(1) if currently_above else wp.uint8(0)
+        elif currently_above:
+            above[e,c]=wp.uint8(1)
```

---

#### `[X1-C09]` Loại trừ UAV chết khỏi `mean_p_hello_w`/`mean_p_data_w`, snapshot Neighbor82 trước reset & đính chính CSV
- **File:**
  - `scripts/gpu/one_hop_episode_metrics_v383.py` (thêm helper `snapshot_neighbor82_metrics_v386` — giữ `train_one_hop_power_v365.py` dưới 500 LOC)
  - `scripts/gpu/train_one_hop_power_v365.py`
  - `docs/v386_cpu_audit/99_ISSUE_V386_INDEPENDENT_CPU_ADJUDICATION.csv`
- **Bản vá hợp nhất (Fix A):**

```diff
--- a/scripts/gpu/one_hop_episode_metrics_v383.py
+++ b/scripts/gpu/one_hop_episode_metrics_v383.py
@@ -45,3 +45,10 @@
+def snapshot_neighbor82_metrics_v386(world, enabled):
+    if not enabled:
+        return None, None
+    from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381
+    from zhang_xue.gpu.metrics_v313 import read_neighbor82_production_metrics_v381
+    return (
+        read_neighbor82_gcs_metrics_v381(world.network),
+        read_neighbor82_production_metrics_v381(world.network),
+    )
```

```diff
--- a/scripts/gpu/train_one_hop_power_v365.py
+++ b/scripts/gpu/train_one_hop_power_v365.py
@@ -31,1 +31,1 @@
-from scripts.gpu.one_hop_episode_metrics_v383 import new_episode_state, capture_completed_episodes, episode_summary
+from scripts.gpu.one_hop_episode_metrics_v383 import new_episode_state, capture_completed_episodes, episode_summary, snapshot_neighbor82_metrics_v386
@@ -267,4 +267,4 @@
-        max_hello_setting=max(max_hello_setting,float(h.max()))
-        max_data_setting=max(max_data_setting,float(d.max()))
-        power_hello_sum+=float(h.sum())
-        power_data_sum+=float(d.sum())
+        max_hello_setting=max(max_hello_setting,float(h[active].max()) if bool(active.any()) else 0.0)
+        max_data_setting=max(max_data_setting,float(d[active].max()) if bool(active.any()) else 0.0)
+        power_hello_sum+=float((h*active).sum())
+        power_data_sum+=float((d*active).sum())
@@ -375,3 +375,5 @@
         capture_completed_episodes(world,reward,episode_state)
+        if t+1==end_step:
+            n82_gcs_snap,n82_prod_snap=snapshot_neighbor82_metrics_v386(world,neighbor82_v377)
         if bool(done.any()):
             world.auto_reset_gpu()
@@ -435,3 +437,3 @@
-            'mean_p_hello_w':power_hello_sum/(envs*6*end_step),
-            'mean_p_data_w':power_data_sum/(envs*6*end_step),
+            'mean_p_hello_w':power_hello_sum/max(1,sum_fields['active_uav_seconds']),
+            'mean_p_data_w':power_data_sum/max(1,sum_fields['active_uav_seconds']),
@@ -445,5 +447,3 @@
     if neighbor82_v377:
-        from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381
-        from zhang_xue.gpu.metrics_v313 import read_neighbor82_production_metrics_v381
-        result['neighbor82_gcs_metrics']=read_neighbor82_gcs_metrics_v381(world.network)
-        result['neighbor82_production_metrics']=read_neighbor82_production_metrics_v381(world.network)
+        result['neighbor82_gcs_metrics']=n82_gcs_snap
+        result['neighbor82_production_metrics']=n82_prod_snap
```

---

### WAVE 2 — `LOW` PRIORITY `CODE_BUG` & REGRESSION SUITE (`X1-C10`)

- **File:** `tests/test_v383_owned_module_sizes.py`, `tests/test_v387_domain_x1_remediation.py`

```diff
--- a/tests/test_v383_owned_module_sizes.py
+++ b/tests/test_v383_owned_module_sizes.py
@@ -4,7 +4,9 @@
     root=Path(__file__).resolve().parents[1]
     paths=['scripts/gpu/train_one_hop_power_v365.py',
+        'scripts/gpu/one_hop_energy_ledger_v386.py',
+        'scripts/gpu/one_hop_episode_metrics_v383.py',
         'research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py',
         'research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py',
         'research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py']
```

---

## 4. MA TRẬN NON-MOCKED REGRESSION TESTS (`tests/test_v387_domain_x1_remediation.py`)

Toàn bộ các bài test chạy trực tiếp trên CPU Warp kernels, `OneHopWorldV365`, `WarpParallelMissionV288`, `run_joint_radio_cpu_v345`, và `run_one_hop_cpu_v365` (**không dùng mock nông**):

| Mã lỗi | Tên hàm test đề xuất | Điều kiện biên thực tế được kiểm chứng |
| :--- | :--- | :--- |
| **`X1-C01`** | `test_x1_c01_phy_v67_reciprocity_all_models_cylinder_and_cuboid` | Quét `obstacle_model_id ∈ {0, 1, 2, 3, 4}` (cả cylinder, cuboid, roof) với tọa độ bất đối xứng; khẳng định `plos(i, j) == plos(j, i)` và `excess_loss(i, j) == excess_loss(j, i)` bit-exact. |
| **`X1-C02`** | `test_x1_c02_energy_ledger_inherit_ack_and_min_flight_j` | Cấu hình `ack_power_w = 0.0` (kế thừa `rf_power_w > 0`) và bơm kịch bản multi-env có 1 env âm residual trong khi env khác dương; xác nhận `min_flight_j < -1e-3` bắt đúng lỗi. |
| **`X1-C03`** | `test_x1_c03_funded_idle_baseline_scales_when_rx_gt_idle` | Cấu hình `rx_power_w = 0.4 > idle_power_w = 0.2` khi UAV cạn pin một phần (`rx_decoded_airtime_us > 0`); kiểm chứng `funded_idle_baseline_v386` scale đúng tỷ lệ `listen / listen_nom <= 1.0`. |
| **`X1-C04`** | `test_x1_c04_joint_radio_energy_parity_with_actual_radio` | Chạy `run_joint_radio_cpu_v345` với `_actual_radio_v383=True`; xác nhận `energy_sum` và `listen_energy_sum` khớp `decompose_step_energy_v386`. |
| **`X1-C05`** | `test_x1_c05_mac_storage_dsdv_eviction_protects_busy_head` | Chạy `route_mode=2` (DSDV) với queue đầy (`q_len == q_cap`), head đang ở `ST_DATA` / `ST_SIFS`; xác nhận head slot không bị evict và pass-2 ACK fallback hoạt động khi non-head toàn ACK. |
| **`X1-C06`** | `test_x1_c06_legacy_v385_checkpoint_and_zero_target_schema` | Khôi phục dict `episode_state` thiếu `'counts'` (chuẩn V385) và chạy episode với 0 target; xác nhận `episode_summary` luôn có đủ 5 khóa `mean_*` (`None` khi `count == 0`). |
| **`X1-C07`** | `test_x1_c07_radio_energy_brownout_scales_extra_counters` | Đặt `battery_j` thấp hơn `total_j` trên `radio_energy_v383`; xác nhận `radio_listen_energy_j`, `hello_extra_energy_j`, `data_extra_energy_j` được scale theo `funded_fraction`, và giữ bit-exact khi `funded_fraction == 1.0`. |
| **`X1-C08`** | `test_x1_c08_v288_aoi_decay_and_ablation_latch_flags` | Chạy `WarpParallelMissionV288` qua nhiều step + `auto_reset_gpu()` với `eta_aoi > 0`; xác nhận `ep_step` quyết định `exp(-eta * age)` chính xác từng env và kiểm chứng cờ `unlatch_on_drop`. |
| **`X1-C09`** | `test_x1_c09_mean_power_excludes_dead_and_preserves_n82_metrics` | Chạy `run_one_hop_cpu_v365(..., power_mode='fixed_100mw', neighbor82_v377=True)` có UAV cạn pin trước khi kết thúc; khẳng định `mean_p_hello_w ≈ 0.1` và `neighbor82_gcs_metrics` không bị xóa sau `auto_reset_gpu()`. |
| **`X1-C10`** | `test_v383_owned_module_sizes` | Xác nhận 100% các module trong danh sách sở hữu (bao gồm `one_hop_energy_ledger_v386.py`, `one_hop_episode_metrics_v383.py`, `train_one_hop_power_v365.py`, `events_v67.py`) đều `<= 500 LOC`. |

---

## 5. CỔNG KIỂM CHỨNG CUỐI CÙNG (V386 → V387 RELEASE GATE)

1. `pytest tests/test_v383_owned_module_sizes.py` → **PASS** (`100% <= 500 LOC`).
2. `pytest tests/test_v387_domain_x1_remediation.py` → **PASS** (`10/10` non-mocked tests).
3. `pytest tests/test_v383*.py tests/test_v384*.py tests/test_v385*.py tests/test_v386*.py` → **PASS** (0 regression).
4. Kiểm tra `docs/v386_cpu_audit/99_ISSUE_V386_INDEPENDENT_CPU_ADJUDICATION.csv` đã cập nhật trạng thái `V385-W2-C02` và `V385-W5-C15`.
