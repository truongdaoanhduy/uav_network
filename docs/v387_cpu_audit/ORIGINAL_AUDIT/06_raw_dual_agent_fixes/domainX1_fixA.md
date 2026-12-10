# BẢN THIẾT KẾ SỬA LỖI ĐỘC LẬP A (FIX ARCHITECT A) — V386 DOMAIN X1 (DELTA V385 → V386)

- **Vai trò:** Kiến trúc sư Sửa lỗi Độc lập A (Root-Cause Fix Architect A)
- **Nguồn sự thật duy nhất:** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v386_arbiter_reports/domainX1_arbiter.md`
- **Mã nguồn đối chiếu (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v386/V386_FULL_SOURCE_99_ISSUE_CPU_EVIDENCE_20261210/SOURCE`
- **Phạm vi bao phủ:** **10/10 lỗi xác nhận** (`7 CONSENSUS_ACCEPTED`: `X1-C01..C06, X1-C10` + `3 ARBITER_CONFIRMED`: `X1-C07..C09`). Bỏ qua hoàn toàn mục bác bỏ `X1-R01`.

---

## 1. PHÂN TÁCH `CODE_BUG` vs `RESEARCH_DESIGN` & KIỂM SOÁT `<= 500 LOC/FILE`

### 1.1. Phân tách rạch ròi `CODE_BUG` và `RESEARCH_DESIGN`

| Mã lỗi | Mức độ | Phân loại | Trạng thái V386 | File mục tiêu chính |
| :--- | :--- | :--- | :--- | :--- |
| `X1-C01` | HIGH | `CODE_BUG` | `PARTIAL_FIX_V386` | `phy_v67.py`, `rect_geometry_v234.py`, `roof_diffraction_v250.py` |
| `X1-C02` | HIGH | `CODE_BUG` | `NEW_IN_V386` | `one_hop_energy_ledger_v386.py`, `train_one_hop_power_v365.py` |
| `X1-C05` | HIGH | `CODE_BUG` | `PARTIAL_FIX_V386` | `mac_storage_v383.py` |
| `X1-C06` | HIGH | `CODE_BUG` | `PARTIAL_FIX_V386` | `one_hop_episode_metrics_v383.py` |
| `X1-C03` | MEDIUM | `CODE_BUG` | `PARTIAL_FIX_V386` | `one_hop_energy_ledger_v386.py` |
| `X1-C04` | MEDIUM | `CODE_BUG` | `UNFIXED_IN_V386` | `train_joint_radio_v345.py` |
| `X1-C07` | MEDIUM | `CODE_BUG` | `PARTIAL_FIX_V386` | `radio_energy_v383.py` |
| `X1-C08` | MEDIUM | `CODE_BUG` + `RESEARCH_DESIGN` | `PARTIAL_FIX_V386` | `mission_v288.py` (chia `/256` thiếu `exp(-eta*age)` là `CODE_BUG`; `r2` unlatch & team belief là `RESEARCH_DESIGN`) |
| `X1-C09` | MEDIUM | `CODE_BUG` | `UNFIXED_IN_V386` | `train_one_hop_power_v365.py`, `one_hop_episode_metrics_v383.py`, `99_ISSUE_V386_INDEPENDENT_CPU_ADJUDICATION.csv` |
| `X1-C10` | LOW | `CODE_BUG` | `NEW_IN_V386` | `tests/test_v383_owned_module_sizes.py`, `tests/test_v386_*.py`, `tests/test_v387_domain_x1_remediation.py` |

### 1.2. Giám sát giới hạn `<= 500 LOC/file`
- `events_v67.py` (`483 LOC`): Không chỉnh sửa trong đợt vá này (giữ nguyên `483/500`).
- `train_one_hop_power_v365.py` (`482 LOC` thực tế trong V386): Bổ sung logic chụp metrics trước `auto_reset_gpu()` cho `X1-C09` thông qua helper tách riêng trong `one_hop_episode_metrics_v383.py`, đồng thời xóa 2 dòng dead code của `X1-C02`, giữ file ở mức **`~480 LOC`** (`<= 500`).
- `one_hop_energy_ledger_v386.py` (`68 LOC` thực tế) → `~82 LOC` (`<= 500`), bổ sung vào `test_v383_owned_module_sizes.py`.
- `phy_v67.py` (`292 LOC`) → `~298 LOC`; `mac_storage_v383.py` (`229 LOC`) → `~242 LOC`; `mission_v288.py` (`164 LOC`) → `~176 LOC`; `radio_energy_v383.py` (`62 LOC`) → `~72 LOC`; `train_joint_radio_v345.py` (`301 LOC`) → `~312 LOC`; `one_hop_episode_metrics_v383.py` (`43 LOC`) → `~62 LOC`. Tất cả đều nằm sâu dưới ngưỡng `500 LOC`.

---

## 2. WAVE 0 — `HIGH` PRIORITY `CODE_BUG` (Sửa lỗi vật lý, hạch toán, hàng đợi & checkpoint)

### `[X1-C01]` `CODE_BUG` — Bất đối xứng FP32 trong `phy_v67.py` ở các mode `0, 1, 2, 4` và vật cản hình trụ
- **Vị trí V386:** `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:196-239`, `rect_geometry_v234.py:12-75`, `roof_diffraction_v250.py:66-90`
- **Nguyên nhân gốc (Root Cause):**
  V386 chỉ hoán đổi đầu mút khi `obstacle_model_id == 3 and i > j` ở `phy_v67.py:198-200`, còn các nhánh `0, 1, 2, 4` vẫn truyền thẳng `(xi, yi, zi) -> (xj, yj, zj)` vào `_segment_hits_rect3d_height_v251` (dòng 214) và dùng trực tiếp `xi, yi, zi` ở phép giao hình trụ `fx, fy = xi - bx, yi - by` và `z_lo, z_hi = zi + t_lo * dz, zi + t_hi * dz` (dòng 219-236). Trên số học `float32`, đảo chiều tia $(i \to j)$ thành $(j \to i)$ gây sai khác làm tròn tại biên tiếp tuyến của hình trụ và góc AABB.
- **Thiết kế sửa triệt để (Root-Cause Fix):**
  1. Chuẩn hóa thứ tự đầu mút chính tắc (Canonical Endpoint Ordering) theo thứ tự từ điển `(x, y, z)` ngay từ đầu vòng lặp `(i, j)` cho **mọi `obstacle_model_id`**, bảo đảm cả `gain[e, i, j]` và `gain[e, j, i]` thực thi cùng một chuỗi phép tính FP32 giống hệt nhau từng bit (đối xứng 0-ULP).
  2. Thay `xi, yi, zi, xj, yj, zj` ở dòng 214, 219, 221, 235 bằng `(ax, ay, az)` và `(bx1, by1, bz1)`.
  3. Chuẩn hóa tương tự ngay trong `rect_geometry_v234.py` (`_segment_hits_rect_xy_v234`, `_segment_hits_rect3d_height_v251`) và `roof_diffraction_v250.py` (`_roof_loss_rect_v250`, nhánh `|dx| < 1e-6` dùng trung điểm `x + 0.5 * dx`) để mọi caller gọi trực tiếp các `@wp.func` này cũng bất biến đối xứng.

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
@@ -192,15 +192,12 @@
-            # Direction-sensitive FP32 slab/diffraction can give different
-            # losses for one reciprocal roof link. Canonical endpoint order
-            # is only necessary for the optional roof model (mode 3); keep
-            # all pinned UavNetSim A2A modes' arithmetic exactly unchanged.
-            ax,ay,az=float(xi),float(yi),float(zi)
-            bx1,by1,bz1=float(xj),float(yj),float(zj)
-            if obstacle_model_id == 3 and i > j:
-                ax,ay,az=float(xj),float(yj),float(zj)
-                bx1,by1,bz1=float(xi),float(yi),float(zi)
+            # Canonical endpoint order across ALL obstacle modes guarantees
+            # bitwise FP32 reciprocity gain[e, i, j] == gain[e, j, i].
+            swap = (xj < xi) or (xj == xi and yj < yi) or (xj == xi and yj == yi and zj < zi)
+            ax = float(xj if swap else xi)
+            ay = float(yj if swap else yi)
+            az = float(zj if swap else zi)
+            bx1 = float(xi if swap else xj)
+            by1 = float(yi if swap else yj)
+            bz1 = float(zi if swap else zj)
             dx, dy, dz = bx1 - ax, by1 - ay, bz1 - az
             dist = wp.max(1.0, wp.sqrt(dx * dx + dy * dy + dz * dz))
             n_blocks = int(0)
@@ -211,14 +208,14 @@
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
@@ -232,7 +229,7 @@
                 t_lo = wp.max(0.0, wp.min((-bb - sd) / (2.0 * a), (-bb + sd) / (2.0 * a)))
                 t_hi = wp.min(1.0, wp.max((-bb - sd) / (2.0 * a), (-bb + sd) / (2.0 * a)))
                 if t_lo <= t_hi:
-                    z_lo, z_hi = zi + t_lo * dz, zi + t_hi * dz
+                    z_lo, z_hi = az + t_lo * dz, az + t_hi * dz
                     if wp.min(z_lo, z_hi) <= bh and wp.max(z_lo, z_hi) >= 0.0:
```

- **Non-Mocked Regression Test:**
```python
def test_v387_x1_c01_phy_bitwise_reciprocity_all_modes_and_cylinder():
    import numpy as np, warp as wp
    from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67

    p = np.array([[[277.38482666015625, 599.5075073242188, 50.0],
                   [680.5734252929688, 511.9527893066406, 50.0]]], dtype=np.float32)
    b_cyl = np.array([[500.0, 500.0, 50.0, 75.0, 75.0]], dtype=np.float32)
    b_rect = np.array([[479.0, 555.0, 25.0, -25.0, 80.0]], dtype=np.float32)
    alive = wp.array(np.ones((1, 2), np.uint8), dtype=wp.uint8, device="cpu")
    black = wp.zeros((1, 3), dtype=wp.int32, device="cpu")
    for buildings in (b_cyl, b_rect):
        for mode in (0, 1, 2, 3, 4):
            g = wp.zeros((1, 2, 2), dtype=wp.float32, device="cpu")
            wp.launch(compute_channel_gain_v67, dim=(1, 2), inputs=[
                wp.array(p, dtype=wp.float32, device="cpu"), alive,
                wp.array(buildings, dtype=wp.float32, device="cpu"), black, g,
                2, 1, 0, 0, 20, 50.0, mode, 12.0, 1, 0, 2,
            ], device="cpu")
            arr = g.numpy()[0]
            assert arr[0, 1] == arr[1, 0], f"mode={mode}: {arr[0,1]} != {arr[1,0]}"
```

---

### `[X1-C02]` `CODE_BUG` — `one_hop_energy_ledger_v386.py` crash khi `ack_power_w <= 0.0` và dead code `propulsion_j < -1e-3`
- **Vị trí V386:** `scripts/gpu/one_hop_energy_ledger_v386.py:26, 46-50`; `scripts/gpu/train_one_hop_power_v365.py:292-293`
- **Nguyên nhân gốc (Root Cause):**
  1. Theo `ack_rf_v383.py:6`, `ack_tx_power_w <= 0.0` mang nghĩa kế thừa `base_rf` (`tx_power_current`), tức phụ trội PA ACK bằng `0.0`. Nhưng `one_hop_energy_ledger_v386.py:26` lại thay trực tiếp `ack_power_w = 0.0` vào `base_pa + 5.*(ack_power_w - base_rf)`, làm `tx_nom` tụt xuống dưới `tx_funded` thực tế và kích hoạt `RuntimeError('V386 radio TX ledger does not balance')`.
  2. Dòng 50 trả về `flight_j = float(np.maximum(0., prop).sum())` (đã kẹp âm thầm mọi `prop` trong `[-2e-3, 0)`), khiến nhánh kiểm tra `if not np.isfinite(propulsion_j) or propulsion_j < -1e-3:` tại `train_one_hop_power_v365.py:292-293` trở thành dead code.
- **Thiết kế sửa triệt để (Root-Cause Fix):**
  1. Trong `one_hop_energy_ledger_v386.py:26`: chuẩn hóa `ack_eff = float(ack_power_w) if ack_power_w > 0.0 else base_rf` khớp 1-1 với `ack_tx_w_v383`.
  2. Kiểm tra `prop < -1e-3` (thống nhất ngưỡng `-1e-3` thay vì `-2e-3` để không che giấu sai lệch `[-2e-3, -1e-3)`) ngay trong `decompose_step_energy_v386`, rồi trả về `flight_j = float(prop.sum())` (không kẹp âm thầm trước khi trả về) hoặc giữ kiểm tra `np.isfinite` và bỏ nhánh dead code `propulsion_j < -1e-3` ở `train_one_hop_power_v365.py:292-293` (giúp giảm 2 LOC trong `train_one_hop_power_v365.py`).

```diff
--- a/scripts/gpu/one_hop_energy_ledger_v386.py
+++ b/scripts/gpu/one_hop_energy_ledger_v386.py
@@ -23,7 +23,8 @@
     base_rf=float(world.params.tx_power_w)
     h=np.maximum(0.,hu*1e-6*base_pa+n['hello_extra_energy_j'].numpy()[:,:6])
     d=np.maximum(0.,du*1e-6*base_pa+n['data_extra_energy_j'].numpy()[:,:6])
-    a=np.maximum(0.,ack_us*1e-6*(base_pa+5.*(ack_power_w-base_rf)))
+    ack_eff=float(ack_power_w) if float(ack_power_w)>0. else base_rf
+    a=np.maximum(0.,ack_us*1e-6*(base_pa+5.*(ack_eff-base_rf)))
     l=np.maximum(0.,n['radio_listen_energy_j'].numpy()[:,:6].astype(np.float64))
@@ -44,10 +45,10 @@
     retired=w['step_retired_writeoff_j'].numpy().astype(np.float64)
     drain=np.maximum(0.,np.asarray(battery_pre,dtype=np.float64)-post)
     prop=drain-radio-retired
-    if bool((prop<-2e-3).any()) or bool(((radio+retired-drain)>2e-3).any()):
-        raise RuntimeError(f'V386 unfunded radio/retirement debit: min_flight={prop.min()}')
+    if bool((~np.isfinite(prop)).any()) or bool((prop<-1e-3).any()) or bool(((radio+retired-drain)>1e-3).any()):
+        raise RuntimeError(f'V373/V386 negative or unfunded flight energy: min_flight={prop.min()}')
     return dict(hello_j=float(hh.sum()),data_j=float(dd.sum()),ack_j=float(aa.sum()),
-        listen_j=float(l.sum()),flight_j=float(np.maximum(0.,prop).sum()),
+        listen_j=float(l.sum()),flight_j=float(np.maximum(0.,prop).sum()),raw_flight_j=float(prop.sum()),
```

```diff
--- a/scripts/gpu/train_one_hop_power_v365.py
+++ b/scripts/gpu/train_one_hop_power_v365.py
@@ -289,9 +289,8 @@
         # V380 D1-C16 lexical Python 3.11 diagnostic remains useful after
         # the V386 funded-energy refactor: reject future nonfinite/negative
         # flight ledgers and include all MAC/mission-state diagnostics.
-        if not np.isfinite(propulsion_j) or propulsion_j < -1e-3:
-            raise RuntimeError(f'V373 negative energy: propulsion={propulsion_j}; over={n["overflow"].numpy().tolist()}; blocked={world.buffers["step_blocked"].numpy().tolist()}; failed={world.buffers["failed"].numpy().tolist()}; done={world.buffers["done"].numpy().tolist()}')
+        if not np.isfinite(ledger['raw_flight_j']) or ledger['raw_flight_j'] < -1e-3:
+            raise RuntimeError(f'V373 negative energy: propulsion={ledger["raw_flight_j"]}; over={n["overflow"].numpy().tolist()}; blocked={world.buffers["step_blocked"].numpy().tolist()}; failed={world.buffers["failed"].numpy().tolist()}; done={world.buffers["done"].numpy().tolist()}')
```

- **Non-Mocked Regression Test:**
```python
def test_v387_x1_c02_ack_power_zero_inherits_base_rf_and_balances_ledger():
    from dataclasses import replace
    import numpy as np, torch, warp as wp
    from scripts.gpu.hello_data_experiment_v338 import make_world_params
    from scripts.gpu.one_hop_world_v365 import OneHopWorldV365
    from scripts.gpu.one_hop_energy_ledger_v386 import decompose_step_energy_v386

    p = replace(make_world_params(envs=1, steps=4, seed=38702), ack_power_w_v373=0.0)
    w = OneHopWorldV365(p)
    bat_pre = w.buffers["battery"].numpy().astype(np.float64).copy()
    w.step_radio_power(
        wp.zeros((1, 6, 2), dtype=wp.float32, device="cpu"),
        wp.zeros((1, 6), dtype=wp.int32, device="cpu"),
        torch.full((1, 6), 0.1), torch.full((1, 6), 0.1),
    )
    led = decompose_step_energy_v386(w, bat_pre, ack_power_w=0.0)
    assert led["ack_j"] >= 0.0 and led["raw_flight_j"] >= -1e-3
    np.testing.assert_allclose(led["drain_j"], led["flight_j"] + led["funded_radio_j"] + led["retired_j"], atol=1e-4)
```

---

### `[X1-C05]` `CODE_BUG` — `mac_storage_v383.py:78-115` chặn eviction `PKT_E2E_ACK` quá rộng, bỏ sót DSDV và thiếu fallback tại GCS
- **Vị trí V386:** `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:78-123`
- **Nguyên nhân gốc (Root Cause):**
  1. Dòng 80–82 cấm `PKT_E2E_ACK` eviction mỗi khi radio ở trạng thái `ST_DIFS`, `ST_BACKOFF`, hoặc `ST_SIFS`. Dưới nghẽn CSMA/CA, hàng đợi đầy `PKT_DATA` đồng nghĩa radio gần như luôn ở 1 trong 3 trạng thái này, khiến `PKT_E2E_ACK` bị drop lại như cũ.
  2. Dòng 79 khóa ở `dims.neighbor82_v377 != 0`, bỏ mặc DSDV (`route_mode == 2`).
  3. Khi 100% hàng đợi là `PKT_E2E_ACK` (thường gặp tại GCS khi ACK dồn về từ nhiều UAV), không có fallback đẩy ACK cũ nhất.
- **Thiết kế sửa triệt để (Root-Cause Fix):**
  1. Bỏ điều kiện `dims.neighbor82_v377 != 0` và bỏ cấm toàn cục `ST_DIFS`/`ST_BACKOFF`/`ST_SIFS`.
  2. Định nghĩa chính xác vị trí không thể chạm: `head_slot = int(s.q_order[e, r, 0]) if cnt > 0 else -1`. Một slot `ph` được bảo vệ nếu `ph == int(s.active_slot[e, r])` **hoặc** (`ph == head_slot` và `int(s.state[e, r]) != ST_IDLE` — vì khi đang `ST_DIFS`/`ST_BACKOFF`/`ST_SIFS`/`ST_TX`, chỉ gói đầu hàng đợi `q_order[0]` đang tham gia tranh chấp/phát hiện tại, các slot `1..cnt-1` hoàn toàn an toàn để đẩy ra).
  3. Tìm nạn nhân theo 2 lượt: Lượt 1 tìm `PKT_DATA` mới nhất không bị bảo vệ (`cnt-1` về `0`); nếu `victim_pos < 0` (toàn hàng đợi không còn `PKT_DATA` nào để nhường, tức đầy `PKT_E2E_ACK`), Lượt 2 tìm `PKT_E2E_ACK` cũ nhất không bị bảo vệ (`0` đến `cnt-1`) để nhường chỗ cho `PKT_E2E_ACK` mới.

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py
@@ -75,26 +75,30 @@
         vis: wp.uint32, hops: int, ent: int,
     ) -> int:
         cnt = int(s.q_count[e, r])
-        if (cnt >= dims.q_cap and ptype == PKT_E2E_ACK
-                and dims.neighbor82_v377 != 0
-                and int(s.state[e,r]) != ST_DIFS
-                and int(s.state[e,r]) != ST_BACKOFF
-                and int(s.state[e,r]) != ST_SIFS):
+        if cnt >= dims.q_cap and ptype == PKT_E2E_ACK:
             # This is the project's application E2E ACK, not UavNetSim's
             # independent PHY hop AckPacket. With a full queue, sacrifice
             # the newest non-active DATA (never an in-flight MAC frame).
-            # An ACK cannot guarantee delivery under full active congestion,
-            # but it may not be starved behind entirely queued DATA.
+            # Protect active_slot and head-of-line q_order[0] while MAC is busy.
             victim_pos = int(-1)
             victim_phys = int(-1)
+            head_slot = int(s.q_order[e, r, 0]) if cnt > 0 else -1
+            mac_busy = int(s.state[e, r]) != ST_IDLE
             for p in range(cnt-1, -1, -1):
                 ph = int(s.q_order[e, r, p])
                 if (s.q_used[e, r, ph] != wp.uint8(0)
                         and int(s.q_type[e, r, ph]) == PKT_DATA
-                        and ph != int(s.active_slot[e, r])):
+                        and ph != int(s.active_slot[e, r])
+                        and not (mac_busy and ph == head_slot)):
                     victim_pos = p
                     victim_phys = ph
                     break
+            if victim_pos < 0:
+                for p in range(cnt):
+                    ph = int(s.q_order[e, r, p])
+                    if (s.q_used[e, r, ph] != wp.uint8(0)
+                            and ph != int(s.active_slot[e, r])
+                            and not (mac_busy and ph == head_slot)):
+                        victim_pos = p
+                        victim_phys = ph
+                        break
             if victim_pos >= 0:
```

- **Non-Mocked Regression Test:**
```python
def test_v387_x1_c05_ack_evicts_non_head_data_during_backoff_and_dsdv():
    import warp as wp
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    from zhang_xue.gpu.state_v67 import PKT_DATA, PKT_E2E_ACK, ST_BACKOFF
    from zhang_xue.gpu.kernels.mac_storage_v383 import _qpush_v67

    for n82 in (True, False):
        w = make_one_hop_world_v365(envs=1, seed=38705, hello_frame_bytes=(82 if n82 else 110), neighbor82_v377=n82)
        out = wp.zeros(2, dtype=wp.int32, device="cpu")

        @wp.kernel
        def _probe(s: w.network.state.__class__, dims: w.network.dims.__class__, res: wp.array(dtype=wp.int32)):
            for k in range(dims.q_cap):
                _qpush_v67(s, dims, 0, 0, PKT_DATA, 100 + k, 0, dims.gcs_id, k + 1, 9_000_000, wp.uint32(1), 0, 1)
            s.state[0, 0] = wp.int8(ST_BACKOFF)
            s.active_slot[0, 0] = wp.int8(s.q_order[0, 0, 0])
            res[0] = _qpush_v67(s, dims, 0, 0, PKT_E2E_ACK, 999, 0, 1, 1, 9_000_000, wp.uint32(1), 0, 0)
            res[1] = int(s.q_order[0, 0, 0])

        wp.launch(_probe, dim=1, inputs=[w.network.state, w.network.dims, out], device="cpu")
        arr = out.numpy()
        assert arr[0] >= 0, f"ACK bi tu choi khi ST_BACKOFF (neighbor82={n82})"
        assert arr[1] == 0, "Goi head-of-line q_order[0] dang backoff phai duoc bao ve"
```

---

### `[X1-C06]` `CODE_BUG` — `one_hop_episode_metrics_v383.py:29, 40` gây `KeyError: 'counts'` khi resume V385 và schema drift khi `targets == 0`
- **Vị trí V386:** `scripts/gpu/one_hop_episode_metrics_v383.py:5-42`; `scripts/gpu/train_one_hop_power_v365.py:195`
- **Nguyên nhân gốc (Root Cause):**
  1. Dòng 29 viết `state.setdefault('counts',{})[key]=state['counts'].get(key,0)+1` — Python tính biểu thức vế phải `state['counts']` **trước** khi thực thi `state.setdefault(...)`, nên checkpoint V385 không có khóa `'counts'` sẽ nổ `KeyError: 'counts'` ngay khi kết thúc episode đầu tiên. Ngoài ra, nếu chỉ khởi tạo `{}` rỗng thì các `totals` tích lũy từ `N_old` episode trước sẽ bị chia cho `1` thay vì `N_old + 1`.
  2. Dòng 40 chỉ lặp `state['totals'].items()`, nên nếu mọi episode đều có `targets == 0`, khóa `'mean_target_coverage'` biến mất khỏi dict trả về (schema drift).
- **Thiết kế sửa triệt để (Root-Cause Fix):**
  Định nghĩa `METRIC_KEYS = ('length_steps', 'return', 'gcs_true_positives', 'gcs_false_positives', 'target_coverage')`. Trước khi cập nhật episode mới, nếu `'counts' not in state`, backfill `state['counts'] = {k: int(state.get('episodes', 0)) for k in state.get('totals', {})}` để bảo toàn mẫu số lịch sử của checkpoint V385 cũ. Trong `episode_summary`, luôn xuất đủ 5 khóa `mean_{key}` (trả `None` khi chưa có mẫu hợp lệ).

```diff
--- a/scripts/gpu/one_hop_episode_metrics_v383.py
+++ b/scripts/gpu/one_hop_episode_metrics_v383.py
@@ -2,8 +2,10 @@
 from __future__ import annotations
 import numpy as np
 
+METRIC_KEYS=('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage')
+
 def new_episode_state(envs):
-    return dict(returns=[0.0]*envs,episodes=0,totals={},counts={},termination_reasons={},recent=[])
+    return dict(returns=[0.0]*envs,episodes=0,totals={},counts={},termination_reasons={},recent=[])
 
 def capture_completed_episodes(world,reward,state):
     b=world.buffers
     returns=np.asarray(state['returns'],dtype=np.float64)+reward.detach().cpu().numpy()
     done=b['done'].numpy().astype(bool)
+    if 'counts' not in state:
+        state['counts']={k:int(state.get('episodes',0)) for k in state.get('totals',{})}
+    counts=state['counts']
     for e in np.flatnonzero(done):
@@ -21,11 +23,11 @@
         record['return']=record.pop('return_')
         state['episodes']+=1
-        for key in ('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage'):
+        for key in METRIC_KEYS:
             if record[key] is not None:
                 state['totals'][key]=state['totals'].get(key,0.0)+record[key]
                 # Coverage has no sample if a world contains no targets;
                 # other metrics have one sample per completed episode.
-                state.setdefault('counts',{})[key]=state['counts'].get(key,0)+1
+                counts[key]=counts.get(key,0)+1
@@ -35,8 +37,10 @@
 
 def episode_summary(state):
     n=state['episodes']
+    counts=state.get('counts',{})
+    means={'mean_'+key:(state['totals'][key]/counts.get(key,n) if (key in state['totals'] and counts.get(key,n)) else None) for key in METRIC_KEYS}
     return dict(episodes=n,
-        **{'mean_'+key:(total/state.get('counts',{}).get(key,n) if state.get('counts',{}).get(key,n) else None) for key,total in state['totals'].items()},
+        **means,
         termination_reasons=dict(state['termination_reasons']),recent_episodes=list(state['recent']),
         scope='training rollouts; no held-out evaluation',recent_episode_limit=32)
```

- **Non-Mocked Regression Test:**
```python
def test_v387_x1_c06_resume_v385_episode_state_and_zero_target_schema():
    import torch, warp as wp
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    from scripts.gpu.one_hop_episode_metrics_v383 import capture_completed_episodes, episode_summary

    w = make_one_hop_world_v365(envs=1, hello_frame_bytes=82, neighbor82_v377=True)
    wp.to_torch(w.buffers["truth"]).zero_()
    wp.to_torch(w.buffers["gcs_tp"]).zero_()
    wp.to_torch(w.buffers["done"]).fill_(1)
    # Giả lập checkpoint V385 cũ thiếu khóa 'counts'
    legacy_v385_state = {
        "returns": [0.0], "episodes": 2,
        "totals": {"length_steps": 20.0, "return": 10.0, "gcs_true_positives": 4.0, "gcs_false_positives": 0.0},
        "termination_reasons": {"1": 2}, "recent": [],
    }
    capture_completed_episodes(w, torch.tensor([5.0]), legacy_v385_state)
    s = episode_summary(legacy_v385_state)
    assert s["episodes"] == 3
    assert s["mean_return"] == 5.0
    assert "mean_target_coverage" in s and s["mean_target_coverage"] is None
```

---

## 3. WAVE 1 — `MEDIUM` PRIORITY `CODE_BUG` & `RESEARCH_DESIGN` ABLATION FLAGS

### `[X1-C03]` `CODE_BUG` — `funded_idle_baseline_v386` miễn trừ nhầm RX phụ trội thành IDLE khi cạn pin một phần (`rx_power_w > idle_power_w`)
- **Vị trí V386:** `scripts/gpu/one_hop_energy_ledger_v386.py:56-68`
- **Nguyên nhân gốc (Root Cause):**
  Khi `0 < battery < joules`, kernel `radio_energy_v383.py:53-54` nhân toàn bộ `listen_j = idle_w * listen_s + (rx_w - idle_w) * decoded_s` với `funded_fraction = actual / joules`. Tuy nhiên `funded_idle_baseline_v386` tính `idle_exposure = idle_w * listen_s` (chưa nhân `funded_fraction`) rồi lấy `torch.minimum(listen, idle_exposure)`. Khi `rx_w > idle_w`, phần `rx_excess * funded_fraction` được cộng gộp vào `exempt`, biến chi phí RX phụ trội thành phần được miễn trừ IDLE.
- **Thiết kế sửa triệt để (Root-Cause Fix):**
  Tính toán `listen_nom = idle_exposure + (rx_w - idle_w) * decoded_s` trực tiếp từ `rx_decoded_airtime_us` và `world.params.radio_rx_power_w_v345`, suy ra đúng tỷ lệ tài trợ thực tế `funded_fraction = clamp(listen / listen_nom, max=1.0)` (khi `listen_nom > 1e-12`), rồi miễn trừ `idle_exposure * funded_fraction`.

```diff
--- a/scripts/gpu/one_hop_energy_ledger_v386.py
+++ b/scripts/gpu/one_hop_energy_ledger_v386.py
@@ -60,7 +60,12 @@
     if 'preflight_retire_v383' in w:
         funded &= (wp.to_torch(w['preflight_retire_v383']).detach().cpu()==0)
     listen=wp.to_torch(n['radio_listen_energy_j']).detach().cpu()[:,:6].float()
     tx_us=wp.to_torch(n['tx_airtime']).detach().cpu()[:,:6].float()
-    idle_exposure=float(idle_w)*torch.clamp(float(world.params.dt_s)-tx_us*1e-6,min=0.)
-    exempt=torch.where(funded,torch.minimum(listen,idle_exposure),torch.zeros_like(listen))
+    listen_s=torch.clamp(float(world.params.dt_s)-tx_us*1e-6,min=0.)
+    idle_exposure=float(idle_w)*listen_s
+    rx_w=float(getattr(world.params,'radio_rx_power_w_v345',idle_w))
+    decoded_s=torch.minimum(listen_s,torch.clamp(wp.to_torch(n['rx_decoded_airtime_us']).detach().cpu()[:,:6].float()*1e-6,min=0.))
+    listen_nom=idle_exposure+max(0.,rx_w-float(idle_w))*decoded_s
+    funded_frac=torch.where(listen_nom>1e-12,torch.clamp(listen/torch.clamp(listen_nom,min=1e-12),max=1.),torch.zeros_like(listen))
+    exempt=torch.where(funded,torch.minimum(listen,idle_exposure*funded_frac),torch.zeros_like(listen))
     failed=wp.to_torch(w['failed']).detach().cpu().bool()
     return torch.where(failed,torch.zeros_like(exempt.sum(-1)),exempt.sum(-1))
```

- **Non-Mocked Regression Test:**
```python
def test_v387_x1_c03_partial_battery_rx_excess_not_exempted_as_idle():
    from dataclasses import replace
    import torch, warp as wp
    from scripts.gpu.hello_data_experiment_v338 import make_world_params
    from scripts.gpu.one_hop_world_v365 import OneHopWorldV365
    from scripts.gpu.one_hop_energy_ledger_v386 import funded_idle_baseline_v386

    p = replace(
        make_world_params(envs=1, steps=2, seed=38703),
        energy_full_step_preflight=False,
        radio_listen_energy_v345=True,
        radio_idle_power_w_v345=0.2,
        radio_rx_power_w_v345=0.4,
    )
    w = OneHopWorldV365(p)
    n = w.network.data
    n["tx_airtime"].zero_()
    n["rx_decoded_airtime_us"].fill_(1_000_000)  # listen_nom = 0.2 + (0.4 - 0.2)*1.0 = 0.4 J
    n["radio_listen_energy_j"].fill_(0.2)        # funded_fraction = 0.2 / 0.4 = 0.5
    pre = torch.ones((1, 6), dtype=torch.bool)
    out = funded_idle_baseline_v386(w, pre, idle_w=0.2)
    # Mỗi UAV chỉ được miễn 0.2 * 0.5 = 0.1 J (0.6 J cả world), phần 0.1 J còn lại là RX phụ trội bị phạt
    torch.testing.assert_close(out, torch.tensor([0.6]), atol=1e-5, rtol=1e-5)
```

---

### `[X1-C04]` `CODE_BUG` — `train_joint_radio_v345.py` chưa dùng `step_radio_energy_j` và không miễn trừ IDLE
- **Vị trí V386:** `scripts/gpu/train_joint_radio_v345.py:58-70, 131-190`
- **Nguyên nhân gốc (Root Cause):**
  `_frame_radio_energy_j_per_world` tự tính `us * 1e-6` (hardcode `1.0 W` DC baseline thay vì `step_radio_energy_j` khi `_actual_radio_v383=True`), và `run_joint_radio_cpu_v345` gọi `_reward_from_novel_gcs_evidence_v362` với `radio_idle_baseline_j=None`, giữ nguyên hình phạt năng lượng IDLE cố định.
- **Thiết kế sửa triệt để (Root-Cause Fix):**
  1. Trong `_frame_radio_energy_j_per_world(world)`: ưu tiên đọc `world.buffers['step_radio_energy_j'][:, :6]` khi `getattr(world, '_actual_radio_v383', False)` và `'step_radio_energy_j' in world.buffers`, giữ fallback cũ cho thế giới legacy.
  2. Trong `run_joint_radio_cpu_v345`: chụp `pre_active = obs[..., 9] > .5`, gọi `funded_idle_baseline_v386(world, pre_active, radio_idle_power_w)` sau `world.step_radio_power(...)`, và truyền vào `_reward_from_novel_gcs_evidence_v362(..., radio_idle_baseline_j=idle_baseline)`.

```diff
--- a/scripts/gpu/train_joint_radio_v345.py
+++ b/scripts/gpu/train_joint_radio_v345.py
@@ -25,6 +25,7 @@
 from scripts.gpu.radio_listen_world_v345 import make_radio_energy_world_v345
 from uav_network.algorithms.baselines.hybrid_matd3_v344 import HybridMATD3V344
 from scripts.gpu.warmup_units_v380 import (resolve_learning_starts_v380, is_warmup_v380, may_update_v380)
+from scripts.gpu.one_hop_energy_ledger_v386 import funded_idle_baseline_v386
 
 
 def _normalize_prior_power_v385(power, max_power_w:float):
@@ -56,14 +57,18 @@
 
 def _frame_radio_energy_j_per_world(world):
-    n=world.network.data
-    us=wp.to_torch(n['tx_airtime'])[:,:6].to(torch.float32)
-    correction=(wp.to_torch(n['hello_extra_energy_j'])[:,:6].to(torch.float32)
-                +wp.to_torch(n['data_extra_energy_j'])[:,:6].to(torch.float32))
-    # Per-node actual transmitted microseconds; 100mW RF baseline => 1W DC.
-    # Correction is both HELLO and DATA PA deltas; no energy for untransmitted actions.
-    radio_rx_idle=wp.to_torch(n['radio_listen_energy_j'])[:,:6].to(torch.float32)
-    energy=(us*1e-6+correction+radio_rx_idle).sum(-1)
+    if getattr(world,'_actual_radio_v383',False) and 'step_radio_energy_j' in world.buffers:
+        energy=wp.to_torch(world.buffers['step_radio_energy_j'])[:,:6].to(torch.float32).sum(-1)
+    else:
+        n=world.network.data
+        us=wp.to_torch(n['tx_airtime'])[:,:6].to(torch.float32)
+        correction=(wp.to_torch(n['hello_extra_energy_j'])[:,:6].to(torch.float32)
+                    +wp.to_torch(n['data_extra_energy_j'])[:,:6].to(torch.float32))
+        # Per-node actual transmitted microseconds; 100mW RF baseline => 1W DC.
+        # Correction is both HELLO and DATA PA deltas; no energy for untransmitted actions.
+        radio_rx_idle=wp.to_torch(n['radio_listen_energy_j'])[:,:6].to(torch.float32)
+        energy=(us*1e-6+correction+radio_rx_idle).sum(-1)
     if not bool(torch.isfinite(energy).all()) or bool((energy<0).any()):
         raise RuntimeError('Invalid measured radio TX joules')
     return energy
@@ -183,8 +188,10 @@
         radio_energy=_frame_radio_energy_j_per_world(world)
         mission=wp.to_torch(world.buffers['reward']).float().clone()
+        idle_baseline=funded_idle_baseline_v386(world,obs[...,9]>.5,radio_idle_power_w)
         reward=_reward_from_novel_gcs_evidence_v362(mission,novel,peer,radio_energy,tries,
-              failed=wp.to_torch(world.buffers['failed']))
+              failed=wp.to_torch(world.buffers['failed']),
+              radio_idle_baseline_j=idle_baseline)
```

- **Non-Mocked Regression Test:**
```python
def test_v387_x1_c04_joint_radio_uses_funded_radio_energy_and_idle_exemption():
    import torch
    from scripts.gpu.radio_listen_world_v345 import make_radio_energy_world_v345
    from scripts.gpu.train_joint_radio_v345 import _frame_radio_energy_j_per_world, run_joint_radio_cpu_v345

    w = make_radio_energy_world_v345(envs=1, seed=38704, idle_power_w=0.2, rx_power_w=0.25, enabled=True)
    w.buffers["step_radio_energy_j"].fill_(0.15)
    e = _frame_radio_energy_j_per_world(w)
    torch.testing.assert_close(e, torch.tensor([0.90]))
    res = run_joint_radio_cpu_v345(envs=2, steps=3, seed=38704, batch_size=2,
                                 learning_starts=1, updates_per_step=1,
                                 radio_idle_power_w=0.2, radio_rx_power_w=0.25)
    assert res["steps"] == 3
```

---

### `[X1-C07]` `CODE_BUG` — `radio_energy_v383.py:49-60` chỉ scale `radio_listen_energy_j`, bỏ quên `hello_extra_energy_j`/`data_extra_energy_j` và bù Kahan `comp[e, u]`
- **Vị trí V386:** `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:49-61`
- **Nguyên nhân gốc (Root Cause):**
  1. Khi `0 < battery[e, u] < joules`, kernel chỉ nhân `funded_fraction` vào `radio_listen_energy_j`, để lại giá trị danh định chưa tài trợ trong `hello_extra_energy_j` và `data_extra_energy_j`.
  2. `actual[e, u] = wp.min(battery[e, u], joules)` bỏ qua phần dư bù Kahan `comp[e, u]`, trong khi `battery[e, u]` bên dưới lại cập nhật bằng `y = -joules - comp[e, u]`, `value = battery[e, u] + y`, `battery[e, u] = wp.max(0.0, value)`.
- **Thiết kế sửa triệt để (Root-Cause Fix):**
  Tính cập nhật Kahan trước (`y`, `value`), lấy lượng rút thực tế `spent = battery[e, u] - wp.max(0.0, value)` làm `actual[e, u]` (bảo đảm **chính xác từng bit `actual == battery_pre - battery_post`**), rồi scale đồng bộ cả `radio_listen_energy_j`, `hello_extra_energy_j` (khi `hello_power_control != 0`), và `data_extra_energy_j` (khi `data_power_control != 0`) theo `funded_fraction = spent / joules`.

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
@@ -46,16 +46,21 @@
     if joules<0.0:
         net.overflow[e]=wp.uint8(1)
         return
-    actual[e,u]=wp.min(battery[e,u],joules)
-    # Diagnostic listen energy is *funded* battery spend, not an unfunded
-    # request when a radio exhausts its last joules in this MAC window.
+    y=-joules-comp[e,u]
+    value=battery[e,u]+y
+    new_bat=wp.max(0.0,value)
+    spent=battery[e,u]-new_bat
+    actual[e,u]=spent
+    # Scale all diagnostic/extra radio energy components by funded_fraction
+    # so partial-battery exhaustion stays internally consistent across buffers.
+    funded_fraction=spent/joules if joules>0.0 else 0.0
     if dims.radio_listen_energy!=0:
-        funded_fraction=actual[e,u]/joules if joules>0.0 else 0.0
         net.radio_listen_energy_j[e,u]=listen_j*funded_fraction
-    y=-joules-comp[e,u]
-    value=battery[e,u]+y
-    comp[e,u]=(value-battery[e,u])-y
-    battery[e,u]=wp.max(0.0,value)
+    if funded_fraction<1.0:
+        if dims.hello_power_control!=0:
+            net.hello_extra_energy_j[e,u]*=funded_fraction
+        if dims.data_power_control!=0:
+            net.data_extra_energy_j[e,u]*=funded_fraction
+    comp[e,u]=(value-battery[e,u])-y if value>0.0 else 0.0
+    battery[e,u]=new_bat
     if battery[e,u]<=0.0:
         comp[e,u]=0.0
         net.radio_alive[e,u]=wp.uint8(0)
```

- **Non-Mocked Regression Test:**
```python
def test_v387_x1_c07_partial_exhaustion_scales_extra_energy_and_matches_kahan_drain():
    from dataclasses import replace
    import numpy as np, torch, warp as wp
    from scripts.gpu.hello_data_experiment_v338 import make_world_params
    from scripts.gpu.one_hop_world_v365 import OneHopWorldV365
    from zhang_xue.gpu.kernels.radio_energy_v383 import debit_actual_radio_v383

    p = replace(make_world_params(envs=1, steps=2, seed=38707), hello_power_control_v337=True, data_power_control_v343=True)
    w = OneHopWorldV365(p)
    n = w.network.data
    n["tx_airtime"].fill_(100_000)
    n["hello_tx_airtime_us"].fill_(50_000)
    n["data_tx_airtime_us"].fill_(50_000)
    n["hello_extra_energy_j"].fill_(0.2)
    n["data_extra_energy_j"].fill_(0.2)
    bat = np.full((1, 6), 0.1, dtype=np.float32)
    w.buffers["battery"].assign(bat)
    w.buffers["battery_comp"].assign(np.full((1, 6), 1e-4, dtype=np.float32))
    blocked = wp.zeros(1, dtype=wp.uint8, device="cpu")
    wp.launch(debit_actual_radio_v383, dim=(1, 6), inputs=[
        w.network.state, w.network.dims, w.buffers["battery"], w.buffers["battery_comp"],
        blocked, w.buffers["step_radio_energy_j"], 1.0, float(w.pa_dc_w), 0.2, 0.25,
    ], device="cpu")
    assert float(w.buffers["step_radio_energy_j"].numpy()[0, 0]) == float(bat[0, 0])
    assert float(n["hello_extra_energy_j"].numpy()[0, 0]) < 0.2
    assert float(n["data_extra_energy_j"].numpy()[0, 0]) < 0.2
```

---

### `[X1-C08]` `CODE_BUG` + `RESEARCH_DESIGN` — `mission_v288.py` thiếu suy giảm AoI `wp.exp(-eta * age)` và cần Ablation Switch cho `r2` unlatch / belief source
- **Vị trí V386:** `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:48-83, 120-132` (đối chiếu `mission_v79_kernels.py:441-444`)
- **Phân tách rõ ràng:**
  1. **`CODE_BUG` (Sửa tận gốc):** `_compute_zhang_reward_v288` đã chia `1.0 / 256.0` cho UQ8.8 khi `static_raw_count == 0`, nhưng chưa truyền `ep_step` (`t`) và `eta` (`world.params.ds_aoi_eta`) nên thiếu hoàn toàn hệ số suy giảm theo tuổi `wp.exp(-eta * age)` vốn có ở `mission_v79_kernels.py:441-444`.
     - **Bản vá:** Truyền `ep_step: wp.array(dtype=wp.int32)` và `eta: float` vào `_compute_zhang_reward_v288`, tính `age = wp.max(0.0, float(t - int(net.ledger_gen[e, u, u, c])))` và `discount = 1.0 if static_raw_count != 0 else wp.exp(-eta * age) * (1.0 / 256.0)`.
  2. **`RESEARCH_DESIGN` (Ablation Flag có kiểm soát — KHÔNG tự ý đổi mặc định):**
     - `above[e, c]` bị unlatch khi `m(F) < threshold` (có thể nhận `r2` nhiều lần khi dao động quanh ngưỡng) và hợp nhất `net.ledger_gen[e, u, u, c]` (team belief toàn đội) thay vì GCS-delivered ledger.
     - **Đề xuất:** Giữ nguyên hành vi mặc định của V288 (`v288_latch_discovery: bool = False`, `v288_team_belief: bool = True`), bổ sung 2 cờ opt-in để chạy thực nghiệm ablation có kiểm soát:
       - `latch_discovery: int` (`0` = mặc định unlatch như V288; `1` = một khi `above[e, c] == 1` trong episode thì giữ chốt cứng, không trao thưởng `r2` lặp lại cho cùng ô).
       - `use_gcs_belief: int` (`0` = team self-origin như V288; `1` = đọc `net.ledger_*[e, gcs_id, u, c]` tại GCS).

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
@@ -52,20 +52,24 @@
                                    crossings: wp.array2d(dtype=wp.uint8),
                                    blocked: wp.array(dtype=wp.uint8),
                                    failed: wp.array(dtype=wp.uint8),
+                                   ep_step: wp.array(dtype=wp.int32),
                                    logmf: float,logme:float,threshold:float,
-                                   zhang_max: int, static_raw_count:int):
+                                   zhang_max: int, static_raw_count:int,
+                                   eta: float, latch_discovery: int):
         e,c=wp.tid()
         deltas[e,c]=0.0
         crossings[e,c]=wp.uint8(0)
         if blocked[e]!=wp.uint8(0) or failed[e]!=wp.uint8(0):
             return
+        t = int(ep_step[e]) + 1
         p=float(0.0)
         n=float(0.0)
         for u in range(N_UAV):
             if net.ledger_gen[e,u,u,c] >= 0:
-                factor=1.0 if static_raw_count!=0 else 1.0/256.0
+                age = wp.max(0.0, float(t - int(net.ledger_gen[e,u,u,c])))
+                factor = 1.0 if static_raw_count!=0 else wp.exp(-eta * age) * (1.0/256.0)
                 plus=float(net.ledger_pos[e,u,u,c])*factor
                 minus=float(net.ledger_neg[e,u,u,c])*factor
@@ -78,7 +82,7 @@
         prev_u[e,c]=ds[2]
         currently_above=ds[0]>=threshold
         if currently_above and above[e,c]==wp.uint8(0):
             crossings[e,c]=wp.uint8(1)
-        above[e,c]=wp.uint8(1) if currently_above else wp.uint8(0)
+        above[e,c]=wp.uint8(1) if (currently_above or (latch_discovery!=0 and above[e,c]!=wp.uint8(0))) else wp.uint8(0)
@@ -122,9 +126,11 @@
     b=world.buffers
     world._launch(_compute_zhang_reward_v288,(world.envs,NUM_CELLS),[
         world.network.state,b['v288_prev_ignorance'],b['v288_was_above'],
         b['v288_u_delta'],b['v288_crossed'],b['post_step_blocked'],b['failed'],
+        b['episode_step'],
         float(world.logmf),float(world.logme),float(world.params.confirm_th),
-        int(world.params.zhang_max_fusion_v364),int(world.params.static_raw_count)])
+        int(world.params.zhang_max_fusion_v364),int(world.params.static_raw_count),
+        float(getattr(world.params,'ds_aoi_eta',0.0)),
+        int(getattr(world.params,'v288_latch_discovery',False))])
```

- **Non-Mocked Regression Test:**
```python
def test_v387_x1_c08_mission_v288_applies_aoi_exponential_decay_matching_v79():
    from dataclasses import replace
    import math, warp as wp
    from scripts.gpu.hello_data_experiment_v338 import make_world_params
    from zhang_xue.gpu.mission_v288 import WarpParallelMissionV288, apply_zhang_reward_v288
    from zhang_xue.gpu.kernels.mission_v79_ds import _ds_v79

    p = replace(
        make_world_params(envs=1, steps=50, seed=38708),
        zhang_reward_no_shield=True, zhang_force_action=True,
        exploration_reward_mode="ds_ignorance", w_loc_team=0.0,
        static_raw_count=False, ds_aoi_eta=0.05,
    )
    w = WarpParallelMissionV288(p)
    d = w.network.data
    lg = d["ledger_gen"].numpy(); lp = d["ledger_pos"].numpy()
    lg[0, 0, 0, 0] = 1
    lp[0, 0, 0, 0] = 256  # 1.0 trước suy giảm
    d["ledger_gen"].assign(lg); d["ledger_pos"].assign(lp)
    ep = w.buffers["episode_step"].numpy().copy()
    ep[0] = 40  # t = 41 -> age = 40 -> exp(-0.05 * 40) = exp(-2)
    w.buffers["episode_step"].assign(ep)
    w.buffers["reward"].zero_()
    apply_zhang_reward_v288(w)
    u_after = float(w.buffers["v288_prev_ignorance"].numpy()[0, 0])
    # Nếu thiếu exp(-2), p = 1.0; đúng AoI thì p = exp(-2) ~ 0.1353 -> U lớn hơn rõ rệt
    assert u_after > 0.85, f"Missing AoI decay in mission_v288: prev_ignorance={u_after}"
```

---

### `[X1-C09]` `CODE_BUG` — Chưa sửa `V385-W2-C02` (đọc `neighbor82_gcs_metrics` sau `auto_reset_gpu`) và `V385-W5-C15` (`mean_p_hello_w` cộng UAV chết)
- **Vị trí V386:** `scripts/gpu/train_one_hop_power_v365.py:263-270, 376-377, 436-437, 449`; `scripts/gpu/one_hop_episode_metrics_v383.py`; `docs/v386_cpu_audit/99_ISSUE_V386_INDEPENDENT_CPU_ADJUDICATION.csv`
- **Nguyên nhân gốc (Root Cause):**
  1. `V385-W2-C02` chưa hề được sửa: ở bước cuối `t == end_step - 1`, `world.auto_reset_gpu()` chạy tại dòng 377 trước khi dòng 449 gọi `read_neighbor82_gcs_metrics_v381(world.network)`, xóa sạch bộ đếm per-episode của mọi world vừa kết thúc.
  2. `V385-W5-C15` chưa hề được sửa: dòng 263–270 gán `P_MIN = 0.025 W` cho UAV không hoạt động rồi cộng thẳng `h.sum()`, `d.sum()` vào `power_hello_sum`, `power_data_sum`, sau đó chia cho `envs * 6 * end_step` ở dòng 436–437.
  3. Bảng CSV V386 gán nhầm `PARTIAL_CPU_FIX` cho cả hai lỗi này.
- **Thiết kế sửa triệt để (Root-Cause Fix):**
  1. **Sửa `V385-W2-C02` (giữ `train_one_hop_power_v365.py <= 500 LOC`):** Thêm helper `snapshot_neighbor82_metrics_v386(world, neighbor82_v377)` trong `one_hop_episode_metrics_v383.py` và gọi nó **ngay trước** `if bool(done.any()): world.auto_reset_gpu()` ở bước cuối `if t + 1 == end_step:` (hoặc cập nhật mỗi khi `t + 1 == end_step` trước khi reset), để dòng 449–450 dùng snapshot trước reset.
  2. **Sửa `V385-W5-C15`:** Chỉ cộng `power_hello_sum += float((h * active).sum())`, `power_data_sum += float((d * active).sum())`, và cộng mẫu số `active_uav_power_steps += int(active.sum())` (lưu vào `sum_fields['active_uav_seconds']` vốn đã đếm `int((battery_pre > 0).sum())`!). Chia `mean_p_hello_w = power_hello_sum / max(1, sum_fields['active_uav_seconds'])`.
  3. Đính chính trạng thái `V385-W2-C02` và `V385-W5-C15` trong CSV audit từ `PARTIAL_CPU_FIX` thành `UNFIXED_IN_V386` (trước vá) / `FIXED_VERIFIED_CPU` (sau vá).

```diff
--- a/scripts/gpu/one_hop_episode_metrics_v383.py
+++ b/scripts/gpu/one_hop_episode_metrics_v383.py
@@ -40,3 +40,12 @@
         **means,
         termination_reasons=dict(state['termination_reasons']),recent_episodes=list(state['recent']),
         scope='training rollouts; no held-out evaluation',recent_episode_limit=32)
+
+def snapshot_neighbor82_metrics_v386(world, neighbor82_v377: bool) -> tuple[dict | None, dict | None]:
+    if not neighbor82_v377:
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
@@ -31,3 +31,3 @@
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

- **Non-Mocked Regression Test:**
```python
def test_v387_x1_c09_mean_power_excludes_dead_uavs_and_preserves_terminal_metrics():
    from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365
    res = run_one_hop_cpu_v365(
        envs=1, steps=3, seed=38709, batch_size=2, updates_per_step=0,
        power_mode="fixed_100mw", hello_frame_bytes=82, neighbor82_v377=True,
        actor_obs_mode="compact90",
    )
    # Với mọi UAV sống dùng fixed_100mw, mean_p_hello_w phải đạt 0.1W không bị loãng
    assert abs(res["mean_p_hello_w"] - 0.1) < 1e-5
    assert res["neighbor82_gcs_metrics"] is not None
```

---

## 4. WAVE 2 — `LOW` PRIORITY `CODE_BUG` (Test Coverage & Owned Module Size Guard)

### `[X1-C10]` `CODE_BUG` — Bổ sung `one_hop_energy_ledger_v386.py` vào `test_v383_owned_module_sizes.py` và vá điểm mù 10 file `tests/test_v386_*.py`
- **Vị trí V386:** `tests/test_v383_owned_module_sizes.py:5-8` và các file `tests/test_v386_*.py`
- **Nguyên nhân gốc (Root Cause):**
  `test_v383_owned_module_sizes.py` chưa liệt kê module mới `scripts/gpu/one_hop_energy_ledger_v386.py`, đồng thời 4 test V386 chỉ kiểm tra happy-path hẹp nên để lọt `X1-C01`, `X1-C02`, `X1-C03`, `X1-C06`.
- **Thiết kế sửa triệt để (Root-Cause Fix):**
  1. Cập nhật `tests/test_v383_owned_module_sizes.py` để kiểm tra toàn bộ các module sở hữu mới và cũ đều `<= 500 LOC`.
  2. Gom toàn bộ 9 kịch bản Non-Mocked Regression Test (đã trình bày ở Wave 0 và Wave 1 trên) vào `tests/test_v387_domain_x1_remediation.py` để chạy trực tiếp trên kernel Warp, `OneHopWorldV365`, `WarpParallelMissionV288`, `run_joint_radio_cpu_v345`, và `run_one_hop_cpu_v365` mà không dùng mock nông.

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

## 5. KẾ HOẠCH THỰC THI & CỔNG KIỂM CHỨNG CUỐI

1. **Wave 0 (High Priority):** Áp dụng bản vá cho `X1-C01` (`phy_v67.py`, `rect_geometry_v234.py`, `roof_diffraction_v250.py`), `X1-C02` (`one_hop_energy_ledger_v386.py`, `train_one_hop_power_v365.py`), `X1-C05` (`mac_storage_v383.py`), `X1-C06` (`one_hop_episode_metrics_v383.py`).
2. **Wave 1 (Medium Priority + Research Design Flags):** Áp dụng bản vá cho `X1-C03`, `X1-C04`, `X1-C07`, `X1-C08` (gồm code bug AoI decay + 2 ablation flags opt-in), `X1-C09` (kèm đính chính CSV).
3. **Wave 2 (Low Priority + Regression Suite):** Cập nhật `test_v383_owned_module_sizes.py` và thêm `tests/test_v387_domain_x1_remediation.py`.
4. **Cổng kiểm chứng:** Chạy toàn bộ bộ `pytest` CPU hiện có + `test_v387_domain_x1_remediation.py` + `test_v383_owned_module_sizes.py` để xác nhận **0 regression** và **100% file `<= 500 LOC`**.
