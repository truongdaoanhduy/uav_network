# Kế Hoạch Khắc Phục Tối Ưu — Domain 1 (V394 UAV Simulation)

- **Phạm vi Domain 1**: Hình học (Geometry), Sinh cảnh (Scene Generation), Reset có chọn lọc (Selective Reset), Động học (Kinematics), An toàn / Va chạm (Safety & Collisions), và Kế toán Năng lượng (Energy Accounting).
- **Nguồn đối chiếu**:
  - Báo cáo thẩm định độc lập: `audit_out/adjudication/D1_adjudicated.md` (**22 lỗi đã xác nhận**: `12 CONSENSUS_CONFIRMED` + `10 ADJUDICATOR_CONFIRMED`; **5 quyết định thiết kế có chủ đích**: `R1-01` – `R1-05`; **0 false positive**).
  - Phương án độc lập A: `audit_out/fixes/D1_fixA.md`
  - Phương án độc lập B: `audit_out/fixes/D1_fixB.md`
- **Hệ quy chiếu chuẩn (Ground-Truth Hierarchy)**:
  1. **Zhang et al. (2024)**: Động học UAV tất định, AoI + vùng đệm hữu hạn (Padding Area), NFZ/tòa nhà, khoảng cách an toàn liên UAV ($d_{\text{safe}} = 50\text{ m}$), trọng số phạt va chạm/biên ($\omega_3 = 30, \omega_4 = 20$).
  2. **Xue et al. (2026)**: Chỉ áp dụng cơ chế vùng mất tín hiệu (signal-blocked / blackout zone).
  3. **UavNetSim-v1**: Nền tảng mạng CSMA/CA và kế toán năng lượng vô tuyến.
  4. **Tiêu chuẩn thực thi**: Song song hóa NVIDIA Warp trên cả **CPU & GPU/CUDA** (không data race, không đồng bộ host-device trong vòng lặp nóng), an toàn sai số **FP32**, giữ nguyên kỷ luật kích thước module **`<= 500` LOC**.

---

## 1. Bảng Tổng Hợp Điều Hành (Executive Summary)

### Thống kê nhanh
- **Tổng lỗi xác nhận**: **22** (`CRITICAL`: 3 | `HIGH`: 7 | `MEDIUM`: 6 | `LOW`: 6)
- **Mức độ đồng thuận Fix A vs Fix B**: **22/22** đồng thuận hoàn toàn về nguyên nhân gốc (`HIGHEST CONFIDENCE`); **11/22** giống nhau gần như từng dòng, **11/22** được hợp nhất (merge) để lấy điểm tối ưu nhất về CUDA/FP32/LOC.
- **Phân đợt triển khai**:
  - **P0 (6 lỗi — Khối Critical & Phụ thuộc cứng)**: `D1-01`, `D1-02`, `D1-03`, `D1-06`, `D1-16`, `D1-17`
  - **P1 (6 lỗi — Khối High hình học, `dt_s`, sinh cảnh & quan sát)**: `D1-04`, `D1-05`, `D1-07`, `D1-08`, `D1-09`, `D1-12`
  - **P2 (5 lỗi — Khối Medium tương thích, làm tròn góc & vệ sinh reset)**: `D1-10`, `D1-11`, `D1-13`, `D1-14`, `D1-15`
  - **P3 (5 lỗi — Khối Low cấu hình hóa, phòng thủ & CPU legacy)**: `D1-18`, `D1-19`, `D1-20`, `D1-21`, `D1-22`

| Bug ID | Severity | Reachability | Fix Agreement (A vs B) | Target File:Line | Wave |
| --- | --- | --- | --- | --- | :---: |
| `D1-01` | `CRITICAL` | `ACTIVE_V394` | **HIGHEST CONFIDENCE** (Đồng thuận 100%; lấy `safe2` hoist của B + `pos_prev_xy` của A) | `gpu/zhang_no_shield_v284.py:120-122,146-154,195-258` | **P0** |
| `D1-02` | `CRITICAL` | `ACTIVE_V394` | **HIGHEST CONFIDENCE** (Merge: helper + validation của B, `route_mode==2` + giữ exact mặc định của A, margin `*(1+1e-5)` tại runtime) | `mobility/rotary_energy.py:45-78`, `gpu/mission_v80.py:166-176`, `gpu/kernels/energy_preflight_v383.py:19-22`, `environment/transition.py:59-63` | **P0** |
| `D1-03` | `CRITICAL` | `GPU_BLOCKER` | **HIGHEST CONFIDENCE** (Merge: gỡ 6 guard `device!='cpu'` + thêm validator chuỗi `device` của B) | `gpu/mission_v80.py:59-64,80-84,89-92,95-97,105-106,109-113` | **P0** |
| `D1-04` | `HIGH` | `ACTIVE_V394` | **HIGHEST CONFIDENCE** (Giống hệt 100%: `copy=True`) | `gpu/zhang_obstacle3_v332.py:152-162` | **P1** |
| `D1-05` | `HIGH` | `ACTIVE_V394` | **HIGHEST CONFIDENCE** (Merge: zero `vel` trục chạm biên đệm của A + nhánh `if/else` gọn của B) | `gpu/mission_v80.py:22-24,50-51,345-350`, `gpu/zhang_no_shield_v284.py:37-40,84-87`, `gpu/kernels/mission_v79_reset_obs.py:301-303` | **P1** |
| `D1-06` | `HIGH` | `ACTIVE_V394` | **HIGHEST CONFIDENCE** (Merge: bỏ tham số thừa `dt_s` của A + khởi tạo `pos_prev_xy` khi reset của B) | `gpu/zhang_no_shield_v284.py:21-31,135-142,168-252`, `gpu/mission_v80.py:159-162,345-350,408-416` | **P0** |
| `D1-07` | `HIGH` | `SHARED_CORE` | **HIGHEST CONFIDENCE** (Chọn kiến trúc B: tách `safety_geom_v395.py` để giữ `<=500` LOC + scale `eta*age`) | `gpu/kernels/safety_geom_v395.py` *(mới)*, `gpu/kernels/mission_v79_kernels.py:25-196,367-455`, `gpu/kernels/mission_v80_shield.py:125-370`, `environment/transition.py:114-203` | **P1** |
| `D1-08` | `HIGH` | `SHARED_CORE` | **HIGHEST CONFIDENCE** (Merge: gán hậu điều kiện `half_len = radius` của A + sửa 4 lỗi đồng nhất CPU/GPU) | `environment/random_scene_v230.py:85-150`, `gpu/kernels/random_scene_v230.py:160-186,258-271` | **P1** |
| `D1-09` | `HIGH` | `ACTIVE_V394` / `SHARED_CORE` | **HIGHEST CONFIDENCE** (Chọn nhánh `else` dùng `_v242_geometry_seed` của B + FP64 check đồng thuận) | `gpu/kernels/random_scene_v230.py:73-125,104,148` | **P1** |
| `D1-10` | `MEDIUM` | `ACTIVE_V394` (no-Warp) | **HIGHEST CONFIDENCE** (Giống hệt 100%, cả 2 cùng phát hiện thêm file thứ 4 `ack_rf_v383.py`) | `gpu/kernels/propulsion_energy_v393.py:7-27`, `energy_preflight_v383.py:2-23`, `radio_energy_v383.py:6-70`, `ack_rf_v383.py:2-22` | **P2** |
| `D1-11` | `MEDIUM` | `SHARED_CORE` | **HIGHEST CONFIDENCE** (Giống hệt 100%) | `gpu/kernels/disk_penalty_v388.py:7-57`, `gpu/mission_v80.py:416-421` | **P2** |
| `D1-12` | `HIGH` | `SHARED_CORE` | **HIGHEST CONFIDENCE** (Giống hệt 100%) | `gpu/kernels/mission_v79_kernels.py:102-158` | **P1** |
| `D1-13` | `MEDIUM` | `SHARED_CORE` | **HIGHEST CONFIDENCE** (Merge: fast-reject AABB của A + đặt vào `safety_geom_v395.py` & `WALL_TOL_M=1e-4` FP32-safe của B) | `gpu/kernels/safety_geom_v395.py`, `gpu/kernels/mission_v80_shield_math.py:74-81`, `mobility/flight_safety_energy.py:116-140`, `environment/rect_geometry_v234.py:37-60` | **P2** |
| `D1-14` | `MEDIUM` | `SHARED_CORE` | **HIGHEST CONFIDENCE** (Chọn nhánh khoảng cách hình trụ của A khi `fourth >= 0.0` + đồng thuận `n < 1`) | `gpu/zhang_obstacle3_v332.py:51-60,111-120,145-147` | **P2** |
| `D1-15` | `MEDIUM` | `SHARED_CORE` | **HIGHEST CONFIDENCE** (Giống hệt 100%) | `gpu/kernels/reset_v67.py:20,115-136,212-217` | **P2** |
| `D1-16` | `MEDIUM` | `ACTIVE_V394` | **HIGHEST CONFIDENCE** (Giống hệt 100%; phụ thuộc cứng vào `D1-06`) | `gpu/zhang_no_shield_v284.py:49-50,97-98`, `gpu/kernels/mission_v80_shield.py:422-423`, `gpu/kernels/mission_v79_kernels.py:194-195`, `environment/transition.py:250-251` | **P0** |
| `D1-17` | `LOW` | `ACTIVE_V394` | **HIGHEST CONFIDENCE** (Giống hệt 100%) | `gpu/zhang_no_shield_v284.py:88-95` | **P0** |
| `D1-18` | `LOW` | `LEGACY_CPU` | **HIGHEST CONFIDENCE** (Giống hệt 100% + clamp `battery_j[u]=0.0` của B) | `environment/transition.py:236-251` | **P3** |
| `D1-19` | `LOW` | `SHARED_CORE` | **HIGHEST CONFIDENCE** (Merge: các hằng số tính sẵn + wrapper tương thích ngược của A + phủ cả `mission_v80_shield`/`mission_v79_kernels` của B) | `gpu/kernels/propulsion_energy_v393.py`, `gpu/zhang_no_shield_v284.py:41-47,94-95`, `gpu/kernels/mission_v80_shield.py:413-420`, `gpu/mission_v80.py:18-37,403-416` | **P3** |
| `D1-20` | `LOW` | `SHARED_CORE` | **HIGHEST CONFIDENCE** (Giống hệt 100%) | `gpu/kernels/battery_debit_v388.py:6-16` | **P3** |
| `D1-21` | `LOW` | `SHARED_CORE` | **HIGHEST CONFIDENCE** (Chọn stub `RuntimeError` của B để báo lỗi rõ ràng thay vì xóa hẳn gây `ImportError` mơ hồ) | `gpu/kernels/mission_energy_v252.py:24-33` | **P3** |
| `D1-22` | `LOW` | `LEGACY_CPU` | **HIGHEST CONFIDENCE** (Chọn `< 1.0e-12` trên GPU của B để chạm tối thiểu 1 file thay vì sửa cả CPU) | `environment/rect_geometry_v234.py:59-61`, `gpu/kernels/mission_v80_shield_math.py:43-45` | **P3** |

### Kiểm soát giới hạn kích thước module (`<= 500` LOC)
`gpu/kernels/mission_v79_kernels.py` hiện đang ở ngưỡng **498 LOC**. Nếu vá trực tiếp `D1-07`, `D1-12`, `D1-13` vào file này sẽ vượt 500 LOC. Theo kiến trúc hợp nhất (từ Fix B), tách `_safe_xy_v79`, `_pair_safe_v79`, và `_segment_hits_rounded_rect_xy_v395` sang module mới `gpu/kernels/safety_geom_v395.py` (~115 LOC) và re-export lại trong `mission_v79_kernels.py` (~420 LOC), đảm bảo **100% file sau khi sửa đều `<= 490` LOC**.

---

## 2. Hướng Dẫn Khắc Phục Chi Tiết Từng Lỗi (`D1-01` – `D1-22`)

> *Lưu ý đường dẫn gốc*: Mọi đường dẫn tương đối bên dưới nằm trong `research/zhang_xue/src/zhang_xue/`.

---

### D1-01 (`CRITICAL` | `ACTIVE_V394` | Wave **P0**) — UAV hết pin đứng yên bị bỏ qua trong phạt va chạm ở chế độ Zhang No-Shield

- **Nguyên nhân gốc (Root Cause)**: Cả `_zhang_penalty_v284` và `_extra_swept_penalty_v306` đều lọc bỏ `battery[e, j] <= 0.0` ở vòng lặp đồng đội (`j`) lẫn vòng ngoài (`i`). Khi một UAV cạn pin và dừng tại chỗ, các UAV còn sống có thể bay xuyên thẳng qua tọa độ của nó với mức phạt `0`, vi phạm Zhang et al. (2024) Eq. (21)/(31) ($d_{\text{safe}} = 50\text{ m}$) và mâu thuẫn với hợp đồng vật lý của chính repo ở `mission_v80_shield.py:260,353-367` (*"dead UAVs stay stationary obstacles"*).
- **Bằng chứng (File:Line)**:
  - `gpu/zhang_no_shield_v284.py:120-122, 146-154` (`if j==i or battery[e,j]<=0.0: continue`)
  - `gpu/zhang_no_shield_v284.py:195-197, 233-235` (`for j in range(i+1,6): if battery[e,j] <= 0.0: continue`)
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE — Đồng thuận 100%**. Cả hai đều giữ bỏ qua UAV chết ở vòng ngoài `i` của `_zhang_penalty_v284` (để UAV chết không tự cộng phạt vô hạn), bỏ lọc `battery[e,j]<=0.0` ở vòng trong `j`, và tách `_extra_swept_penalty_v306` thành 2 vòng riêng: (1) quét tòa nhà cho UAV sống, (2) quét cặp đối xứng `0 <= i < j < 6` khi ít nhất 1 UAV sống, chỉ bật bit mask cho UAV sống. **Hợp nhất**: dùng tên buffer rõ nghĩa `pos_prev_xy` (Fix A) + hoist `safe2 = safe_distance * safe_distance` ngoài vòng lặp (Fix B).
- **Giải pháp tối ưu đề xuất**:

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
@@ -144,10 +144,11 @@
                 entry+=1
                 flags=flags|2
             for j in range(6):
-                if j==i or battery[e,j]<=0.0:
+                if j == i:
                     continue
+                # Depleted UAVs remain stationary physical obstacles (Zhang Eq. 21/31).
                 dx=x-pos[e,j,0]
                 dy=y-pos[e,j,1]
                 if dx*dx+dy*dy<safe_distance*safe_distance:
                     collision+=1
@@ -192,15 +193,14 @@
         extra_pair = int(0)
         endpoint_mask = int(0)
         swept_mask = int(0)
+        # 1. Per-UAV swept building check (only active UAVs moved this tick)
         for i in range(6):
             if battery[e, i] <= 0.0:
                 continue
             x1 = pos[e, i, 0]
             y1 = pos[e, i, 1]
-            x0 = x1 - vel[e, i, 0] * dt_s
-            y0 = y1 - vel[e, i, 1] * dt_s
+            x0 = pos_prev_xy[e, i, 0]
+            y0 = pos_prev_xy[e, i, 1]
             ... # (building loop — xem D1-06 cho điều kiện <=)
             if end_inside_any == 0 and crossed_any != 0:
                 extra_building += 1
-            for j in range(i+1,6):
-                if battery[e,j] <= 0.0:
-                    continue
-                ...
+        # 2. Symmetric pairwise swept check (depleted UAVs remain stationary obstacles)
+        safe2 = safe_distance * safe_distance
+        for i in range(6):
+            alive_i = battery[e, i] > 0.0
+            for j in range(i + 1, 6):
+                alive_j = battery[e, j] > 0.0
+                if not (alive_i or alive_j):
+                    continue
+                end_dx = pos[e, i, 0] - pos[e, j, 0]
+                end_dy = pos[e, i, 1] - pos[e, j, 1]
+                if end_dx * end_dx + end_dy * end_dy < safe2:
+                    if alive_i:
+                        endpoint_mask = endpoint_mask | (1 << i)
+                    if alive_j:
+                        endpoint_mask = endpoint_mask | (1 << j)
+                    continue
+                start_dx = pos_prev_xy[e, i, 0] - pos_prev_xy[e, j, 0]
+                start_dy = pos_prev_xy[e, i, 1] - pos_prev_xy[e, j, 1]
+                mov_dx = end_dx - start_dx
+                mov_dy = end_dy - start_dy
+                denom = mov_dx * mov_dx + mov_dy * mov_dy
+                t = float(0.0)
+                if denom > 1.0e-12:
+                    t = wp.clamp(-(start_dx * mov_dx + start_dy * mov_dy) / denom, 0.0, 1.0)
+                mdx = start_dx + t * mov_dx
+                mdy = start_dy + t * mov_dy
+                if mdx * mdx + mdy * mdy < safe2:
+                    if alive_i:
+                        swept_mask = swept_mask | (1 << i)
+                    if alive_j:
+                        swept_mask = swept_mask | (1 << j)
```

- **Kiểm thử xác minh (Verification Test)**: Đặt UAV `0` cạn pin (`battery=0.0`) tại `(500, 500)`, cho UAV sống `3` bay từ `(440, 500) -> (560, 500)` (swept qua 0 m nhưng điểm cuối cách 60 m) và một ca điểm cuối cách 30 m; kiểm tra cả chiều ngược lại `(dead=5, alive=1)`. Xác nhận `zhang_violations[e, 1] == 1`, `safety_reason[e] & 4 != 0`, phạt `-omega3`, và 2 UAV cùng chết cách nhau 10 m không bị phạt (`0`), chạy trên cả CPU và CUDA.

---

### D1-02 (`CRITICAL` | `ACTIVE_V394` | Wave **P0**) — Dự trữ năng lượng Preflight ước tính thiếu, phá vỡ bất biến không cạn pin giữa bước

- **Nguyên nhân gốc (Root Cause)**: 4 khiếm khuyết cộng dồn làm UAV vượt qua preflight vẫn cạn pin giữa bước:
  1. `steady_full_step_reserve_j` và `accel_full_step_reserve_v393_j` thiếu công suất nghe/nhận vô tuyến `dt_s * max(idle_w, rx_w)` (`0.20 W / 0.25 W`).
  2. Mode-2 ACK sidecar chồng lấn (tối đa `SOURCE_PHY_ACK_CAP = 8` kênh cộng dồn thời gian phát trong `debit_actual_radio_v383`) vượt ngân sách 1×`dt_s`.
  3. CPU `transition.py:59-63` gọi cứng `steady_full_step_reserve_j(..., c.tx_power_w)` dù `enable_accel_energy=True` (thiếu `211.68 J` ở bước `20->25 m/s`) hoặc `enable_tx_power_control=True`.
  4. `commit_retirement_v383` ghi `writeoff = wp.max(0.0, battery[e, u])` rồi xóa `compensation[e, u] = 0.0`, làm thất thoát phần bù Kahan (`exact = battery - compensation`).
- **Bằng chứng (File:Line)**:
  - `mobility/rotary_energy.py:45-53, 57-78`
  - `gpu/mission_v80.py:166-176`
  - `gpu/kernels/energy_preflight_v383.py:19-22`
  - `environment/transition.py:59-63`
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE — Đồng thuận cả 4 nguyên nhân**.
  - *Khác biệt*: Fix B tách helper `_worst_case_radio_step_j` có validate đầu vào và dùng `max(params.tx_power_w, 0.5 if ...)` an toàn hơn khi `tx_power_w > 0.5`, nhưng Fix B nhân `*(1.0 + 1e-5)` ngay trong `rotary_energy.py` (có thể làm lệch các unit test cũ kiểm tra giá trị giải tích chính xác). Fix A giữ hàm `rotary_energy.py` chính xác khi kwargs mặc định, dùng đúng cờ `int(self.network.dims.route_mode) == 2` khớp với kernel MAC thay vì chuỗi `routing_profile`.
  - **Hợp nhất tối ưu**: Lấy `_worst_case_radio_step_j` + validation + `max(...)` của Fix B; giữ hàm `rotary_energy.py` trả giá trị giải tích chính xác; dùng `route_mode == 2` của Fix A; và nhân biên an toàn FP32 tương đối `*(1.0 + 1.0e-5)` ngay tại `mission_v80.py` (tỉ lệ tốt theo `dt_s` hơn hằng số cộng `+ 1e-3`).
- **Giải pháp tối ưu đề xuất**:

```diff
--- a/research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py
+++ b/research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py
@@ -42,35 +42,61 @@
     return p_blade + p_ind + p_par
 
 
+def _worst_case_radio_step_j(
+    dt_s: float,
+    tx_power_w: float,
+    *,
+    radio_listen_power_w: float = 0.0,
+    ack_sidecar_slots: int = 0,
+    ack_max_power_w: float = 0.0,
+) -> float:
+    """Upper bound on per-step radio DC energy (main TX + mode-2 ACK sidecars + listen/RX)."""
+    if not (math.isfinite(radio_listen_power_w) and radio_listen_power_w >= 0.0):
+        raise ValueError("radio_listen_power_w must be finite and >= 0")
+    if ack_sidecar_slots < 0:
+        raise ValueError("ack_sidecar_slots must be >= 0")
+    ack_w = float(ack_sidecar_slots) * rf_pa_dc_power_w(ack_max_power_w) if ack_sidecar_slots > 0 else 0.0
+    return float(dt_s) * (rf_pa_dc_power_w(tx_power_w) + ack_w + float(radio_listen_power_w))
+
+
 def steady_full_step_reserve_j(
     v_max_mps: float, dt_s: float, tx_power_w: float,
     cfg: ZengBatteryConfig = ZengBatteryConfig(),
+    *,
+    radio_listen_power_w: float = 0.0,
+    ack_sidecar_slots: int = 0,
+    ack_max_power_w: float = 0.0,
 ) -> float:
-    """Upper bound for steady level flight + at most one tick of own airtime."""
+    """Upper bound for steady level flight + worst-case per-tick radio energy."""
     v = float(v_max_mps)
     p_blade_max = cfg.p0_w * (1.0 + 3.0 * (v / cfg.u_tip_mps) ** 2)
     p_parasite_max = 0.5 * cfg.d0 * cfg.rho * cfg.s * cfg.area_m2 * v ** 3
-    return dt_s * (p_blade_max + cfg.pi_w + p_parasite_max + cfg.avionics_w + rf_pa_dc_power_w(tx_power_w))
+    flight_j = float(dt_s) * (p_blade_max + cfg.pi_w + p_parasite_max + cfg.avionics_w)
+    radio_j = _worst_case_radio_step_j(
+        dt_s, tx_power_w,
+        radio_listen_power_w=radio_listen_power_w,
+        ack_sidecar_slots=ack_sidecar_slots,
+        ack_max_power_w=ack_max_power_w,
+    )
+    return flight_j + radio_j
 
 
 def accel_full_step_reserve_v393_j(
     v_max_mps:float, a_max_mps2:float, dt_s:float, tx_power_w:float,
     cfg:ZengBatteryConfig=ZengBatteryConfig(),
+    *,
+    radio_listen_power_w: float = 0.0,
+    ack_sidecar_slots: int = 0,
+    ack_max_power_w: float = 0.0,
 )->float:
     ...
     kinetic=min(cfg.uav_mass_kg*vmax*amax*dt,
                 .5*cfg.uav_mass_kg*vmax*vmax)/(cfg.prop_efficiency*dt)
-    return dt*(blade+induced+parasite+kinetic+cfg.avionics_w
-               +rf_pa_dc_power_w(tx_power_w))
+    flight_j = dt * (blade + induced + parasite + kinetic + cfg.avionics_w)
+    radio_j = _worst_case_radio_step_j(
+        dt, tx_power_w,
+        radio_listen_power_w=radio_listen_power_w,
+        ack_sidecar_slots=ack_sidecar_slots,
+        ack_max_power_w=ack_max_power_w,
+    )
+    return flight_j + radio_j
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
@@ -165,13 +165,30 @@
         if params.energy_full_step_preflight:
-            from zhang_xue.mobility.rotary_energy import steady_full_step_reserve_j
-            reserve_power_w=0.5 if params.hello_power_control_v337 else params.tx_power_w
+            from zhang_xue.gpu.state_v67 import SOURCE_PHY_ACK_CAP
+            from zhang_xue.mobility.rotary_energy import (
+                accel_full_step_reserve_v393_j,
+                steady_full_step_reserve_j,
+            )
+            reserve_power_w = max(
+                params.tx_power_w,
+                0.5 if (params.hello_power_control_v337 or params.data_power_control_v343) else params.tx_power_w,
+            )
+            listen_max_w = (
+                max(params.radio_idle_power_w_v345, params.radio_rx_power_w_v345)
+                if params.radio_listen_energy_v345 else 0.0
+            )
+            ack_slots = SOURCE_PHY_ACK_CAP if int(self.network.dims.route_mode) == 2 else 0
+            ack_max_w = max(
+                params.ack_power_w_v373,
+                0.5 if int(getattr(self.network.dims, "ack_power_control_v392", 0)) != 0 else params.ack_power_w_v373,
+            )
             if params.accel_energy_optin_v393:
-                from zhang_xue.mobility.rotary_energy import accel_full_step_reserve_v393_j
-                self.full_step_reserve_j=accel_full_step_reserve_v393_j(
-                    params.v_max_mps,params.a_max_mps2,params.dt_s,reserve_power_w)
+                base_j = accel_full_step_reserve_v393_j(
+                    params.v_max_mps, params.a_max_mps2, params.dt_s, reserve_power_w,
+                    params.propulsion_cfg, radio_listen_power_w=listen_max_w,
+                    ack_sidecar_slots=ack_slots, ack_max_power_w=ack_max_w,
+                )
             else:
-                self.full_step_reserve_j = steady_full_step_reserve_j(
-                    params.v_max_mps, params.dt_s,reserve_power_w)
+                base_j = steady_full_step_reserve_j(
+                    params.v_max_mps, params.dt_s, reserve_power_w,
+                    params.propulsion_cfg, radio_listen_power_w=listen_max_w,
+                    ack_sidecar_slots=ack_slots, ack_max_power_w=ack_max_w,
+                )
+            self.full_step_reserve_j = float(base_j) * (1.0 + 1.0e-5)
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/energy_preflight_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/energy_preflight_v383.py
@@ -18,6 +18,7 @@
     e,u=wp.tid()
     if blocked[e]==wp.uint8(0) and retire[e,u]!=wp.uint8(0):
-        writeoff[e,u]=wp.max(0.0,battery[e,u])
+        # Kahan convention in battery_debit_v388: exact_remaining == battery - compensation.
+        writeoff[e,u]=wp.max(0.0,battery[e,u]-compensation[e,u])
         battery[e,u]=0.0
         compensation[e,u]=0.0
```

```diff
--- a/research/zhang_xue/src/zhang_xue/environment/transition.py
+++ b/research/zhang_xue/src/zhang_xue/environment/transition.py
@@ -57,8 +57,18 @@
         if c.energy_full_step_preflight:
-            from ..mobility.rotary_energy import steady_full_step_reserve_j
-            reserve_j = steady_full_step_reserve_j(c.v_max_mps, c.dt_s, c.tx_power_w, self.batt_cfg)
+            from ..mobility.rotary_energy import (
+                accel_full_step_reserve_v393_j,
+                steady_full_step_reserve_j,
+            )
+            max_tx_w = max(float(c.tx_power_w), float(c.tx_power_max_w)) if c.enable_tx_power_control else float(c.tx_power_w)
+            if c.enable_accel_energy:
+                reserve_j = accel_full_step_reserve_v393_j(
+                    c.v_max_mps, c.a_max_mps2, c.dt_s, max_tx_w, self.batt_cfg,
+                )
+            else:
+                reserve_j = steady_full_step_reserve_j(
+                    c.v_max_mps, c.dt_s, max_tx_w, self.batt_cfg,
+                )
             retire = funded & (self.battery_j < reserve_j)
             funded &= ~retire
```

- **Kiểm thử xác minh (Verification Test)**: (1) Trên Warp CPU & CUDA với `battery = full_step_reserve_j + 1e-4`, bật `radio_listen_energy_v345`, `accel_energy_optin_v393`, `neighbor82_v377`, tăng tốc cực đại `20->25 m/s` kèm TX/ACK → xác nhận `battery > 0.0` sau bước và bảo toàn tổng năng lượng `initial == end + radio + prop + writeoff`; (2) Gán `compensation = 0.125`, kích hoạt retire → xác nhận `writeoff == approx(battery_pre - 0.125)`; (3) CPU `transition.py` với `enable_accel_energy=True`, `battery = 400.0 J` → UAV nghỉ ngay ở preflight.

---

### D1-03 (`CRITICAL` | `GPU_BLOCKER` | Wave **P0**) — Chặn cứng `device != 'cpu'` làm tê liệt chạy CUDA cho các tính năng V394 đang dùng

- **Nguyên nhân gốc (Root Cause)**: `GPUWorldV80Params.validate()` chặn `self.device != 'cpu'` ở 6 cờ (`neighbor82_v377`, `ack_power_w_v373 != 0.1`, `gcs_hello_power_w_v373 != 0.1`, `radio_listen_energy_v345`, `data_power_control_v343`, `source_dynamic_phy_v330`), khiến cấu hình V394 Neighbor82 báo `ValueError` ngay khi chọn `device="cuda"` / `"cuda:0"`, dù toàn bộ kernel bên dưới là Warp thuần.
- **Bằng chứng (File:Line)**: `gpu/mission_v80.py:59-64, 80-84, 89-92, 95-97, 105-106, 109-113`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE — Đồng thuận gỡ toàn bộ 6 guard `device != 'cpu'` và giữ nguyên ràng buộc ngữ nghĩa**. Fix B bổ sung thêm kiểm tra định dạng chuỗi `device` (`"cpu"`, `"cuda"`, `"cuda:<idx>"`) để fail-closed sớm với cấu hình sai — lấy bản của Fix B.
- **Giải pháp tối ưu đề xuất**:

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
@@ -55,15 +55,18 @@
+        dev = self.device.strip()
+        if not (dev == "cpu" or dev == "cuda" or (dev.startswith("cuda:") and dev[5:].isdigit())):
+            raise ValueError(f"Unsupported Warp device {self.device!r}; expected 'cpu', 'cuda', or 'cuda:<idx>'")
         if type(self.neighbor82_v377) is not bool:
             raise ValueError("V377 neighbor82_v377 must be bool")
         if self.neighbor82_v377 and (
                 self.hello90_only_v369 or not self.obs_schema_v2 or
-                self.device!='cpu' or self.routing_profile not in ('dsdv','neighbor82') or
+                self.routing_profile not in ('dsdv','neighbor82') or
                 not self.hello_power_control_v337 or
                 self.source_dynamic_phy_v330):
-            raise ValueError("V377 neighbor82 requires CPU, 20B decoded HELLO telemetry, source-compatible MAC, Zhang actor")
+            raise ValueError("V377 neighbor82 requires 20B decoded HELLO telemetry, source-compatible MAC, Zhang actor")
@@ -78,36 +81,36 @@
         if self.ack_power_w_v373 != 0.1 and (
             not self.hello_power_control_v337 or
-            not self.data_power_control_v343 or self.device != 'cpu' or
+            not self.data_power_control_v343 or
             self.source_dynamic_phy_v330):
-            raise ValueError('V373 ACK opt-in requires CPU HELLO/DATA power controls, no moving PHY')
+            raise ValueError('V373 ACK opt-in requires HELLO/DATA power controls, no moving PHY')
 ...
         if self.gcs_hello_power_w_v373!=.1 and (
-            not self.hello_power_control_v337 or self.device!='cpu' or
+            not self.hello_power_control_v337 or
             self.source_dynamic_phy_v330):
-            raise ValueError('V373 GCS HELLO opt-in requires CPU DSDV RF control')
+            raise ValueError('V373 GCS HELLO opt-in requires DSDV/Neighbor82 RF control')
 ...
         if self.radio_listen_energy_v345:
-            if not self.data_power_control_v343 or self.device!="cpu":
-                raise ValueError("V345 radio listen model requires V343 CPU opt-in")
+            if not self.data_power_control_v343:
+                raise ValueError("V345 radio listen model requires V343 data_power_control_v343")
 ...
-        if self.data_power_control_v343 and (not self.hello_power_control_v337 or self.device!="cpu"):
-            raise ValueError("V343 DATA power CPU pilot requires V337 HELLO control (CUDA parity untested)")
+        if self.data_power_control_v343 and not self.hello_power_control_v337:
+            raise ValueError("V343 DATA power control requires V337 HELLO power control")
 ...
         if self.source_dynamic_phy_v330 and (
-            self.device != "cpu" or not self.zhang_reward_no_shield or
+            not self.zhang_reward_no_shield or
             self.routing_profile != "dsdv" or self.obstacle_model != "uavnetsim_a2a"
         ):
-            raise ValueError("V330 moving PHY is CPU-only, Zhang no-shield, UavNetSim A2A and DSDV")
+            raise ValueError("V330 moving PHY requires Zhang no-shield, UavNetSim A2A and DSDV")
```

- **Kiểm thử xác minh (Verification Test)**: Chạy bài test đối chiếu CPU vs CUDA (`@pytest.mark.skipif(not wp.is_cuda_available())`) với cấu hình `v380_neighbor82_learned_actor90.json`, `E = 16`, `T = 50` bước tất định; xác nhận sai lệch `max|diff| <= 1e-4` trên `positions`, `velocities`, `battery`, `step_radio_energy_j`, `reward`, `obs`, và `zhang_violations`.

---

### D1-04 (`HIGH` | `ACTIVE_V394` | Wave **P1**) — Lỗi ghi đè âm thầm (Zero-Copy Scratch Aliasing) trong `obstacle3_from_world_v332`

- **Nguyên nhân gốc (Root Cause)**: `wp.to_torch(cache).to(device=learner_device, dtype=torch.float32)` trả về zero-copy view tới buffer dùng lại `world._zhang_obstacle3_v332_scratch` mỗi khi `world.device == learner_device` (CPU→CPU hoặc CUDA→CUDA), khiến lần gọi sau ghi đè dữ liệu `o_t` đã lưu.
- **Bằng chứng (File:Line)**: `gpu/zhang_obstacle3_v332.py:152-162` (và các test ở `test_v332_zhang3_obstacle50_cpu.py:171,189,205,211` phải tự chèn `.clone()`).
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE — Giống hệt 100%** (`copy=True`). Không phát sinh bản sao thừa khi khác thiết bị và chỉ copy nội bộ 1 lần trên cùng thiết bị (không sync host).
- **Giải pháp tối ưu đề xuất**:

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py
@@ -159,4 +159,5 @@
         world.buffers['positions'],world.build_wp,cache,
         n,int(world.b_stride),float(p.fov_radius_m),1000.0,
     ])
-    return wp.to_torch(cache).to(device=learner_device,dtype=torch.float32)
+    # Copy out of persistent Warp scratch to prevent same-device aliasing across steps.
+    return wp.to_torch(cache).to(device=learner_device, dtype=torch.float32, copy=True)
```

- **Kiểm thử xác minh (Verification Test)**: Gọi `o0 = obstacle3_from_world_v332(world, learner_device=world.device)` (không `.clone()`), thay đổi `world.buffers['positions']`, gọi `o1 = obstacle3_from_world_v332(...)`. Xác nhận `o0.data_ptr() != o1.data_ptr()` và giá trị `o0` không đổi trên cả CPU & CUDA.

---

### D1-05 (`HIGH` | `ACTIVE_V394` | Wave **P1**) — Trôi vô hạn ngoài AoI (thiếu Padding Area Zhang) & Aliasing sai ô biên trong `_observe_map_v79`

- **Nguyên nhân gốc (Root Cause)**:
  1. `_move_nominal_force_v284` và `_move_nominal_force_accel_v393` không giới hạn tọa độ trong Padding Area hữu hạn (Zhang 2024 Sec. III-A1 Fig. 1), cho phép trôi tới `±18,000 m` và làm suy giảm độ chính xác FP32.
  2. `_observe_map_v79:301-303` kẹp `floor(pos / 50.0)` vào `[0, 19]`, gán nhầm UAV ở ngoài bản đồ (vd `x = -150 m`) vào ô biên trong bản đồ `cx = 0`.
- **Bằng chứng (File:Line)**: `gpu/zhang_no_shield_v284.py:37-40, 84-87` và `gpu/kernels/mission_v79_reset_obs.py:205-206, 301-303`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE — Đồng thuận thêm `zhang_padding_margin_m = 200.0` và trả `0.0` ngoài `[0, 1000]^2`**.
  - *Khác biệt*: Fix A đặt `vel[e, u, axis] = 0.0` khi tọa độ bị kẹp vào tường đệm ngoài cùng (nhất quán vật lý, tránh vận tốc đâm xuyên tường ở bước sau), còn Fix B không zero `vel`. Ở `_observe_map_v79`, Fix B dùng nhánh `if/else` tránh tính `floor`/`clamp` khi ngoài AoI. **Hợp nhất**: dùng clamp + zero `vel` trục chạm biên của Fix A và nhánh `if/else` của Fix B.
- **Giải pháp tối ưu đề xuất**:

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
@@ -20,6 +20,7 @@
     zhang_force_action: bool = False
     zhang_reward_no_shield: bool = False
+    zhang_padding_margin_m: float = 200.0  # Zhang (2024) Sec. III-A1 finite Padding Area
     accel_energy_optin_v393: bool = False
@@ -48,6 +49,10 @@
         if type(self.zhang_reward_no_shield) is not bool:
             raise ValueError("zhang_reward_no_shield must be bool")
+        if (type(self.zhang_padding_margin_m) not in (int, float)
+                or not math.isfinite(self.zhang_padding_margin_m)
+                or self.zhang_padding_margin_m < 0.0):
+            raise ValueError("zhang_padding_margin_m must be finite and non-negative")
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
@@ -34,10 +34,19 @@
             v_actual[e,u,1]=vy
             vel[e,u,0]=vx
             vel[e,u,1]=vy
-            pos[e,u,0]=pos[e,u,0]+vx*dt_s
-            pos[e,u,1]=pos[e,u,1]+vy*dt_s
+            lo = -padding_margin_m
+            hi = 1000.0 + padding_margin_m
+            raw_x = pos[e,u,0] + vx*dt_s
+            raw_y = pos[e,u,1] + vy*dt_s
+            nx = wp.clamp(raw_x, lo, hi)
+            ny = wp.clamp(raw_y, lo, hi)
+            pos[e,u,0] = nx
+            pos[e,u,1] = ny
+            if nx != raw_x:
+                vel[e,u,0] = 0.0
+            if ny != raw_y:
+                vel[e,u,1] = 0.0
             pos_xy[e,u,0]=nx
             pos_xy[e,u,1]=ny
```
*(Áp dụng y hệt cho `_move_nominal_force_accel_v393:84-87` và truyền `float(p.zhang_padding_margin_m)` từ `mission_v80.py:345-350`.)*

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py
@@ -300,4 +300,9 @@
-        px = int(wp.clamp(wp.floor(pos[e, u, 0] / 50.0), 0.0, 19.0)) // 2
-        py = int(wp.clamp(wp.floor(pos[e, u, 1] / 50.0), 0.0, 19.0)) // 2
-        obs[e, u, 414 + bid] = 1.0 if (px == cx and py == cy) else 0.0
+        ux = pos[e, u, 0]
+        uy = pos[e, u, 1]
+        if ux >= 0.0 and ux <= 1000.0 and uy >= 0.0 and uy <= 1000.0:
+            px = int(wp.clamp(wp.floor(ux / 50.0), 0.0, 19.0)) // 2
+            py = int(wp.clamp(wp.floor(uy / 50.0), 0.0, 19.0)) // 2
+            obs[e, u, 414 + bid] = 1.0 if (px == cx and py == cy) else 0.0
+        else:
+            obs[e, u, 414 + bid] = 0.0
```

- **Kiểm thử xác minh (Verification Test)**: Cho UAV bay liên tục sang Tây (`act=(-1, 0)`) trong 60 bước ở chế độ no-shield; xác nhận `pos[e, u, 0] == -200.0`, `vel[e, u, 0] == 0.0`, `zhang_violations[e, 2] >= 1` mỗi bước ngoài AoI, và `obs[e, u, 414:514].sum() == 0.0`.

---

### D1-06 (`HIGH` | `ACTIVE_V394` | Wave **P0**) — Lệch biên tòa nhà `<` vs `<=` & Sai số tái tạo `x0 = x1 - vel * dt_s` trong FP32

- **Nguyên nhân gốc (Root Cause)**:
  1. Kiểm tra điểm cuối ở `_zhang_penalty_v284:136` và `_extra_swept_penalty_v306:212` dùng `<` chặt, trong khi `_segment_hits_rect_xy_v234:29,39` dùng `<=` đóng, khiến UAV dừng đúng tường tòa nhà chỉ bị phạt khi bật `swept_penalty_optin=True`.
  2. `_extra_swept_penalty_v306` tính ngược `x0 = x1 - vel * dt_s` trong FP32 (lệch ULP quanh `1000 m`, và sai hoàn toàn khi `vel` bị kẹp biên đệm ở `D1-05` hoặc bị zero khi cạn pin giữa bước ở `D1-16`).
- **Bằng chứng (File:Line)**: `gpu/zhang_no_shield_v284.py:135-142, 200-201, 210-215, 241-242` và `gpu/kernels/rect_geometry_v234.py:21-41`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE — Đồng thuận thống nhất `<=` và cấp phát buffer `pos_prev_xy` `(E, 6, 2)` lưu trước khi cập nhật `pos`**. **Hợp nhất**: loại bỏ tham số `dt_s` không còn dùng trong `_extra_swept_penalty_v306` (Fix A) và đảm bảo lưu `pos_prev_xy` trước nhánh `if battery <= 0.0` (cả A & B) + zero/copy khi reset chọn lọc (Fix B).
- **Giải pháp tối ưu đề xuất**:

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
@@ -159,6 +159,7 @@
             self.buffers["battery_pre_motion_v384"]=wp.zeros((self.envs,6),dtype=wp.float32,device=self.device)
+            self.buffers["pos_prev_xy"]=wp.zeros((self.envs,6,2),dtype=wp.float32,device=self.device)
@@ -408,10 +409,10 @@
             if p.swept_penalty_optin:
                 from zhang_xue.gpu.zhang_no_shield_v284 import _extra_swept_penalty_v306
                 self._launch(_extra_swept_penalty_v306, self.envs, [
-                    w["positions"],w["velocities"],w["battery_pre_motion_v384"],
+                    w["positions"],w["pos_prev_xy"],w["battery_pre_motion_v384"],
                     self.build_wp,len(self.buildings),int(self.b_stride),
-                    float(p.uav_safe_distance_m),float(p.dt_s),
+                    float(p.uav_safe_distance_m),
                     w["reward"],w["reward_components"],w["safety_reason"],
                     w["zhang_violations"],w["step_blocked"],float(p.zhang_omega3),
                 ])
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
@@ -21,6 +21,8 @@
         for u in range(6):
             unsafe_mask[e,u]=wp.uint8(0)
+            pos_prev_xy[e,u,0]=pos[e,u,0]
+            pos_prev_xy[e,u,1]=pos[e,u,1]
             if battery[e,u]<=0.0:
@@ -135,10 +137,10 @@
                 if fourth<0.0:
-                    if wp.abs(x-bx)<halfx and wp.abs(y-by)<-fourth:
+                    if wp.abs(x-bx)<=halfx and wp.abs(y-by)<=-fourth:
                         in_building=1
                 else:
                     dx=x-bx; dy=y-by
-                    if dx*dx+dy*dy<halfx*halfx:
+                    if dx*dx+dy*dy<=halfx*halfx:
                         in_building=1
@@ -210,18 +212,18 @@
                 if fourth < 0.0:
                     hy = -fourth
-                    if wp.abs(x1-cx) < hx and wp.abs(y1-cy) < hy:
+                    if wp.abs(x1-cx) <= hx and wp.abs(y1-cy) <= hy:
                         end_inside_any = 1
                     if _segment_hits_rect_xy_v234(x0,y0,x1,y1,cx,cy,hx,hy) != 0:
                         crossed_any = 1
                 else:
                     dx1 = x1-cx; dy1 = y1-cy
-                    if dx1*dx1+dy1*dy1 < hx*hx:
+                    if dx1*dx1+dy1*dy1 <= hx*hx:
                         end_inside_any = 1
                     ...
-                    if px*px+py*py < hx*hx:
+                    if px*px+py*py <= hx*hx:
                         crossed_any = 1
```
*(Ghi `pos_prev_xy[e, u, 0..1]` tương tự ở đầu vòng `for u in range(6):` của `_move_nominal_force_accel_v393`.)*

- **Kiểm thử xác minh (Verification Test)**: Đặt UAV dừng đúng tường tòa nhà (`x1 = cx - hx, y1 = cy`) → xác nhận `_zhang_penalty_v284` tính `entry == 1` và `_extra_swept_penalty_v306` cộng `0` (không phạt kép). Kiểm tra thêm `x0 = 999.9999`, `vx = 1e-4` không lệch điểm đầu.

---

### D1-07 (`HIGH` | `SHARED_CORE` | Wave **P1**) — Hardcode `dt_s = 1.0` trong `_safe_xy_v79`, `_pair_safe_v79`, `_move_v79` & Lệch đơn vị giây vs tick trong `_reward_v79` / `transition.py`

- **Nguyên nhân gốc (Root Cause)**:
  1. `_safe_xy_v79`, `_pair_safe_v79`, `_move_v79` hardcode `dt_s = 1.0` (`nx = x + vx`, `vv - a_max`, `p_prop * 1.0`), và `_pair_safe_v79` trộn lẫn độ dời `dx` với vận tốc tương đối `dvx`.
  2. `_reward_v79:434-436,454` và CPU `transition.py:114,169-170,196` trừ số bước nguyên (`t_step`, `gcs_latest`) vào thời gian giây từ mạng (`(rx_us - epoch_us) / 1e6`), xóa sạch độ trễ xác nhận khi `dt_s = 0.5`.
- **Bằng chứng (File:Line)**: `gpu/kernels/mission_v79_kernels.py:25-89,133,181-192,434-454`, `gpu/kernels/mission_v80_shield.py:129-368`, `environment/transition.py:114,141,169-170,196`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE — Đồng thuận toàn bộ công thức vật lý**.
  - *Khác biệt*: Fix B tách `_safe_xy_v79` và `_pair_safe_v79` sang module mới `gpu/kernels/safety_geom_v395.py` (re-export từ `mission_v79_kernels.py`) để giữ `mission_v79_kernels.py` dưới 500 LOC (từ 498 → ~420 LOC), đồng thời lưu ý nhân `dt_s` cho `age` khi `eta > 0` trong `_reward_v79:402`. **Chọn kiến trúc của Fix B**.
- **Giải pháp tối ưu đề xuất**:

```python
# MỚI: research/zhang_xue/src/zhang_xue/gpu/kernels/safety_geom_v395.py (trích _pair_safe_v79)
if HAS_WARP:
    @wp.func
    def _pair_safe_v79(
        px: float, py: float, vx: float, vy: float,
        qx: float, qy: float, ux: float, uy: float,
        safe_d: float, a_max: float, dt_s: float,
    ) -> int:
        rx = px - qx; ry = py - qy
        dvx = vx - ux; dvy = vy - uy
        dx = dvx * dt_s; dy = dvy * dt_s
        denom = wp.max(1.0e-9, dx * dx + dy * dy)
        alpha = wp.clamp(-(rx * dx + ry * dy) / denom, 0.0, 1.0)
        mx = rx + alpha * dx; my = ry + alpha * dy
        if mx * mx + my * my < safe_d * safe_d:
            return 0
        end_x = rx + dx; end_y = ry + dy
        dist_end = wp.sqrt(end_x * end_x + end_y * end_y)
        if dist_end > 1.0e-6:
            v_close = wp.max(0.0, -(end_x * dvx + end_y * dvy) / dist_end)
            if dist_end - safe_d < (v_close * v_close) / wp.max(1.0e-6, 2.0 * a_max):
                return 0
        return 1
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py
@@ -131,7 +131,7 @@
-                ratio = wp.max(0.0, vv - a_max) / wp.max(1.0e-10, vv)
+                ratio = wp.max(0.0, vv - a_max * dt_s) / wp.max(1.0e-10, vv)
@@ -179,14 +179,14 @@
-            pos[e, u, 0] = pos[e, u, 0] + vx
-            pos[e, u, 1] = pos[e, u, 1] + vy
+            pos[e, u, 0] = pos[e, u, 0] + vx * dt_s
+            pos[e, u, 1] = pos[e, u, 1] + vy * dt_s
 ...
-            step_j = (p_blade + p_ind + p_par + 15.0) + pa_dc_w * air_s
+            step_j = (p_blade + p_ind + p_par + 15.0) * dt_s + pa_dc_w * air_s
@@ -432,9 +432,10 @@
+                        t_s = float(t) * dt_s
-                        rx_t = float(net.gcs_last_rx_us[e, cid] - net.mission_epoch_us[e]) / 1.0e6 if net.gcs_last_rx_us[e, cid] >= 0 else float(t)
-                        gen_t = float(net.gcs_latest[e, cid])
+                        rx_t = float(net.gcs_last_rx_us[e, cid] - net.mission_epoch_us[e]) / 1.0e6 if net.gcs_last_rx_us[e, cid] >= 0 else t_s
+                        gen_t = float(net.gcs_latest[e, cid]) * dt_s
                         delay = wp.max(0.0, rx_t - gen_t)
@@ -451,3 +452,3 @@
             last = int(net.gcs_latest[e, cid])
-            aoi += wp.max(0.0, float(t - last)) if last >= 0 else float(t)
+            aoi += wp.max(0.0, float(t - last) * dt_s) if last >= 0 else float(t) * dt_s
```

```diff
--- a/research/zhang_xue/src/zhang_xue/environment/transition.py
+++ b/research/zhang_xue/src/zhang_xue/environment/transition.py
@@ -112,7 +112,8 @@
-        t_step_s = self.t + 1
+        t_tick = self.t + 1
+        t_step_s = float(t_tick) * float(c.dt_s)
@@ -140,1 +141,1 @@
-                        dt_o = max(0.0, float(t_step_s) - float(self.net.ledger_gen_ts_s[self.gcs_id, o_idx, cid]))
+                        dt_o = max(0.0, t_step_s - float(self.net.ledger_gen_ts_s[self.gcs_id, o_idx, cid]) * float(c.dt_s))
@@ -168,2 +169,2 @@
-                        rx_t_s = ((rx_us - self.epoch_us) / 1e6) if rx_us >= 0 else float(t_step_s)
-                        lat_s = max(0.0, rx_t_s - float(self.net.gcs_latest_u_s[cid]))
+                        rx_t_s = ((rx_us - self.epoch_us) / 1e6) if rx_us >= 0 else t_step_s
+                        lat_s = max(0.0, rx_t_s - float(self.net.gcs_latest_u_s[cid]) * float(c.dt_s))
@@ -195,6 +196,6 @@
             if u_s >= 0:
-                age = max(0.0, float(t_step_s - u_s))
+                age = max(0.0, t_step_s - float(u_s) * float(c.dt_s))
             else:
-                age = float(t_step_s)
+                age = t_step_s
```
*(Truyền `dt_s` qua `_cand_feasible_v80`, `_project_uav_v80`, `_move_one_v80` trong `mission_v80_shield.py`, và giữ nguyên số nguyên `t_tick` ở `transition.py:297,302,306` cho cooldown/RNG/lưu ledger.)*

- **Kiểm thử xác minh (Verification Test)**: Chạy CPU `transition.py` với `dt_s = 0.5`: mục tiêu cảm biến tại tick 4 (`2.0 s`), nhận ở GCS tại `2.75 s` → xác nhận `lat_s == approx(0.75)` và AoI ô chưa nhận ở tick 10 là `5.0 s`. Gọi trực tiếp Warp `_safe_xy_v79`/`_pair_safe_v79` với `dt_s = 0.5` xác nhận độ dời bằng `0.5 * v`.

---

### D1-08 (`HIGH` | `SHARED_CORE` | Wave **P1**) — 4 lỗi trong bộ sinh cảnh thủ tục `scene_v240` (CPU & GPU)

- **Nguyên nhân gốc (Root Cause)**: (1) CPU `random_scene_v230.py:86-92` không gán `hx, hy` cho hình tròn (`UnboundLocalError`); (2) GPU `random_scene_v230.py:161,179,183-185` để `half_len = 0.0` cho hình tròn khiến NFZ tràn biên bản đồ và kiểm tra khoảng cách GCS sai; (3) cả CPU và GPU cộng thẳng bán kính blackout đơn vị ô (`2..4`) vào khoảng cách mét (`155.0 m`) mà không nhân `50.0`; (4) CPU unpack 3-tuple từ 2-tuple `(cx, cy)` khi `randomize_sizes=False`.
- **Bằng chứng (File:Line)**: `environment/random_scene_v230.py:85-93,135-150` và `gpu/kernels/random_scene_v230.py:160-186,258-271`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE — Đồng thuận cả 4 nhánh vá**. Dùng `if rectangular_buildings == 0: half_len = radius` sau nhánh `if/elif` (Fix A) để phòng thủ tốt hơn, đồng thời giữ nguyên thứ tự rút RNG cho cảnh V240 hình chữ nhật + `circle_m`.
- **Giải pháp tối ưu đề xuất**:

```diff
--- a/research/zhang_xue/src/zhang_xue/environment/random_scene_v230.py
+++ b/research/zhang_xue/src/zhang_xue/environment/random_scene_v230.py
@@ -85,6 +85,7 @@
         else:
             radius=float(rng.integers(30,61)) if randomize_sizes else 45.0
+            hx = hy = radius
             height=75.0 if randomize_sizes else None
@@ -115,6 +116,8 @@
             else:
+                if scene_v240 and math.hypot(x, y) < 160.0 + radius:
+                    continue
                 clearance=radius+70.0 if randomize_sizes else 115.0
@@ -134,10 +137,12 @@
             if scene_v240:
                 x_m,y_m=(cx+.5)*50.,(cy+.5)*50.
-                r_m=float(radius)
+                r_scale = 1.0 if blackout_shape == "circle_m" else 50.0
+                r_m = float(radius) * r_scale
                 if math.hypot(x_m,y_m)<150.0+r_m+5.0:
                     continue
-                if any((x_m-(ox+.5)*50.)**2 + (y_m-(oy+.5)*50.)**2 < (r_m+float(oradius))**2
-                       for ox,oy,oradius in blackouts):
+                if any((x_m-(b[0]+.5)*50.)**2 + (y_m-(b[1]+.5)*50.)**2 < (r_m+float(b[2] if len(b)>=3 else 3)*r_scale)**2
+                       for b in blackouts):
                     continue
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/random_scene_v230.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/random_scene_v230.py
@@ -167,6 +167,8 @@
             elif randomize_sizes != 0:
                 radius = float(wp.randi(rng,30,61))
+            if rectangular_buildings == 0:
+                half_len = radius
@@ -180,9 +182,14 @@
                 if scene_v240 != 0:
-                    d0x=wp.max(x-radius,0.0)
-                    d0y=wp.max(y-half_len,0.0)
-                    if d0x*d0x+d0y*d0y < 160.0*160.0:
-                        valid=0
+                    if rectangular_buildings != 0:
+                        d0x=wp.max(x-radius,0.0); d0y=wp.max(y-half_len,0.0)
+                        if d0x*d0x+d0y*d0y < 160.0*160.0:
+                            valid=0
+                    else:
+                        req_g = 160.0 + radius
+                        if x*x + y*y < req_g*req_g:
+                            valid = 0
@@ -257,16 +264,17 @@
+                        r_scale = 1.0 if blackout_shape_id == 2 else 50.0
                         if scene_v240 != 0:
                             oradius = blackouts[e*n_blackouts+j,2]
                             dx = float(cx-ox)*50.0; dy = float(cy-oy)*50.0
-                            safe_r=float(bo_radius+oradius)
+                            safe_r=float(bo_radius+oradius)*r_scale
                             if dx*dx + dy*dy < safe_r*safe_r:
                                 valid=0; break
                     if scene_v240 != 0:
                         mx = (float(cx)+0.5)*50.0; my = (float(cy)+0.5)*50.0
-                        required = float(bo_radius)+155.0
+                        required = float(bo_radius)*r_scale+155.0
                         if mx*mx+my*my < required*required:
                             valid=0
```

- **Kiểm thử xác minh (Verification Test)**: Sinh 50 cảnh CPU và 64 cảnh GPU với `scene_v240=True`, `obstacle_shape="circle"`, `blackout_shape="manhattan"`, `randomize_sizes=False`; xác nhận không crash, mọi tòa nhà tròn nằm trong `[r+10, 990-r]^2` và cách GCS `>= 160 + r`, mọi blackout cách GCS `>= 155 + r*50`.

---

### D1-09 (`HIGH` | `ACTIVE_V394` / `SHARED_CORE` | Wave **P1**) — Bộ sinh cảnh GPU bỏ qua `uav_initialization_id == 0` khi `scene_v240 != 0`, lọt guard biên `e/ep_id`, và kiểm tra khoảng cách spawn 50 m bằng FP32

- **Nguyên nhân gốc (Root Cause)**: (1) Kiểm tra khoảng cách cặp spawn `dx*dx + dy*dy <= 2500.0` (dòng 104, 148) chạy bằng FP32 (1 ULP tại `2500.0` là `2.44e-4 m^2`), cho phép cặp `< 50.0 m` lọt qua; (2) Guard `e >= 8192 or ep_id[e] < 0 or ep_id[e] >= 524287` chỉ bọc khi `uav_initialization_id == 1`, và nhánh `scene_v240 != 0` luôn ghi đè `launch_xy` ngẫu nhiên dù `uav_initialization_id == 0`.
- **Bằng chứng (File:Line)**: `gpu/kernels/random_scene_v230.py:73-125, 104, 148` và `gpu/kernels/mission_v79_reset_obs.py:94-99`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE — Đồng thuận nâng cấp FP64 ở dòng 104/148, mở rộng guard cho `scene_v240 != 0`, và thêm `and uav_initialization_id == 1`**. Chọn nhánh `else` dùng `_v242_geometry_seed` khi `scene_v240 != 0` của Fix B để đồng bộ cơ chế seed V240.
- **Giải pháp tối ưu đề xuất**:

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/random_scene_v230.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/random_scene_v230.py
@@ -70,15 +70,21 @@
-        if uav_initialization_id == 1:
-            if e >= 8192 or ep_id[e] < 0 or ep_id[e] >= 524287:
-                errors[e] = wp.uint8(4)
-                return
+        if (uav_initialization_id == 1 or scene_v240 != 0) and (e >= 8192 or ep_id[e] < 0 or ep_id[e] >= 524287):
+            errors[e] = wp.uint8(4)
+            return
+        if uav_initialization_id == 1:
             unique_world_episode = wp.uint32(ep_id[e] + 1) * wp.uint32(8192) + wp.uint32(e)
             seed_key = wp.int32(wp.uint32(seed) ^ unique_world_episode ^ wp.uint32(0x234f5))
             rng = wp.rand_init(_v242_geometry_seed(e, int(ep_id[e]), seed) if scene_v240 != 0 else _mix_seed_v103(seed_key))
         else:
-            rng = wp.rand_init(_mix_seed_v103(seed ^ (e * 2654435761) ^ ((ep_id[e] + 1) * 11939) ^ 0x234f5))
-        if scene_v240 != 0:
+            rng = wp.rand_init(
+                _v242_geometry_seed(e, int(ep_id[e]), seed)
+                if scene_v240 != 0
+                else _mix_seed_v103(seed ^ (e * 2654435761) ^ ((ep_id[e] + 1) * 11939) ^ 0x234f5)
+            )
+        if scene_v240 != 0 and uav_initialization_id == 1:
@@ -100,5 +106,5 @@
                         for j in range(u):
-                            dx=sx-launch_xy[e,j,0]; dy=sy-launch_xy[e,j,1]
-                            if dx*dx+dy*dy<=2500.0:
+                            dx = wp.float64(sx) - wp.float64(launch_xy[e, j, 0])
+                            dy = wp.float64(sy) - wp.float64(launch_xy[e, j, 1])
+                            if dx * dx + dy * dy <= wp.float64(2500.0):
                                 valid=0; break
```
*(Áp dụng nâng cấp `wp.float64` y hệt tại vòng kiểm tra cặp dòng 145–149.)*

- **Kiểm thử xác minh (Verification Test)**: Chạy `reset_random_scene_v230` trên `E = 4096` môi trường kiểm tra mọi cặp UAV thỏa `||p_i - p_j||_2 > 50.0` trong FP64; kiểm tra `scene_v240=1, uav_initialization_id=0` không có tòa nhà đè lên điểm spawn cố định, và `ep_id = 524287` trả `errors[e] == 4`.

---

### D1-10 (`MEDIUM` | `ACTIVE_V394` no-Warp | Wave **P2**) — Thiếu guard `if HAS_WARP:` trong 4 module kernel năng lượng/RF

- **Nguyên nhân gốc (Root Cause)**: `propulsion_energy_v393.py`, `energy_preflight_v383.py`, `radio_energy_v383.py` và module phụ thuộc bắc cầu `ack_rf_v383.py` dùng `@wp.func`/`@wp.kernel` ở mức top-level không có `if HAS_WARP:`, gây `AttributeError` khi import trong môi trường không cài `warp-lang`.
- **Bằng chứng (File:Line)**: `gpu/kernels/propulsion_energy_v393.py:7-9`, `energy_preflight_v383.py:2-4`, `radio_energy_v383.py:6-9`, `ack_rf_v383.py:2-22`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE — Giống hệt 100%** (cả 2 đều phát hiện thêm `ack_rf_v383.py`).
- **Giải pháp tối ưu đề xuất**:

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
@@ -5,6 +5,8 @@
-from zhang_xue.gpu.state_v67 import wp, NetworkBuffersV67, SimDimsV67
-from zhang_xue.gpu.kernels.ack_rf_v383 import ack_tx_w_v383
+from zhang_xue.gpu.state_v67 import HAS_WARP, wp, NetworkBuffersV67, SimDimsV67
 
-@wp.kernel
-def debit_actual_radio_v383(...):
+if HAS_WARP:
+    from zhang_xue.gpu.kernels.ack_rf_v383 import ack_tx_w_v383
+
+    @wp.kernel
+    def debit_actual_radio_v383(...):
```
*(Áp dụng mẫu `from zhang_xue.gpu.state_v67 import HAS_WARP, wp` + `if HAS_WARP:` y hệt cho `propulsion_energy_v393.py`, `energy_preflight_v383.py`, và `ack_rf_v383.py`.)*

- **Kiểm thử xác minh (Verification Test)**: Chạy subprocess với `sys.modules["warp"] = None`, import cả 4 module và xác nhận không phát sinh ngoại lệ.

---

### D1-11 (`MEDIUM` | `SHARED_CORE` | Wave **P2**) — Rò rỉ `per_env_penalty[e]` cũ trên môi trường bị chặn & Phạt hành động của UAV đã chết trong `disk_penalty_v388.py`

- **Nguyên nhân gốc (Root Cause)**: `_v215_post_reward_disk_excess_open` bỏ qua `blocked[e] != 0` mà không gán `per_env_penalty[e] = 0.0`, và `_apply_disk_penalty_v215` phạt hành động của UAV hết pin (`battery[e, i] <= 0.0`).
- **Bằng chứng (File:Line)**: `gpu/kernels/disk_penalty_v388.py:14-29, 46-56`, `gpu/mission_v80.py:416-421`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE — Giống hệt 100%**.
- **Giải pháp tối ưu đề xuất**:

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/disk_penalty_v388.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/disk_penalty_v388.py
@@ -7,11 +7,14 @@
     def _apply_disk_penalty_v215(e: int,
         act: wp.array3d(dtype=wp.float32),
+        battery: wp.array2d(dtype=wp.float32),
         reward: wp.array(dtype=wp.float32),
         comps: wp.array2d(dtype=wp.float32),
         per_env_penalty: wp.array(dtype=wp.float32),
         weight: float, squared: int,
     ):
         penalty=float(0.0)
         for i in range(N_UAV):
+            if battery[e, i] <= 0.0:
+                continue
             ax=wp.clamp(act[e,i,0],-1.0,1.0)
@@ -46,11 +49,14 @@
     @wp.kernel
     def _v215_post_reward_disk_excess_open(
         act: wp.array3d(dtype=wp.float32),
+        battery: wp.array2d(dtype=wp.float32),
         reward: wp.array(dtype=wp.float32),
         comps: wp.array2d(dtype=wp.float32),
         per_env_penalty: wp.array(dtype=wp.float32),
         weight: float, squared: int,
         blocked: wp.array(dtype=wp.uint8),
     ):
         e = wp.tid()
-        if blocked[e] == wp.uint8(0):
-            _apply_disk_penalty_v215(e, act, reward, comps, per_env_penalty, weight, squared)
+        if blocked[e] != wp.uint8(0):
+            per_env_penalty[e] = 0.0
+            return
+        _apply_disk_penalty_v215(e, act, battery, reward, comps, per_env_penalty, weight, squared)
```
*(Cập nhật tương tự `_v215_post_reward_disk_excess` và truyền thêm `w["battery"]` tại `gpu/mission_v80.py:418`.)*

- **Kiểm thử xác minh (Verification Test)**: Đặt `blocked[0] = 1, per_env_penalty[0] = 9.5` và `env 1` có UAV `0` chết với `act = (1, 1)` → xác nhận `per_env_penalty[0] == 0.0` và `per_env_penalty[1] == 0.0`.

---

### D1-12 (`HIGH` | `SHARED_CORE` | Wave **P1**) — `_move_v79` thiếu guard `failed[e]` đầu hàm & Điểm mù va chạm bất đối xứng với UAV chết ở Phase 2

- **Nguyên nhân gốc (Root Cause)**: `_move_v79` không thoát sớm khi `failed[e] != 0`, và ở Phase 2 bỏ qua `u` chết trước vòng `for peer in range(u + 1, N_UAV)`, bỏ lọt mọi va chạm `(u_dead < peer_alive)`.
- **Bằng chứng (File:Line)**: `gpu/kernels/mission_v79_kernels.py:104-108, 142-157`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE — Giống hệt 100%**.
- **Giải pháp tối ưu đề xuất**:

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py
@@ -102,6 +102,9 @@
         e = wp.tid()
+        if failed[e] != wp.uint8(0):
+            intervention[e] = 0.0
+            return
         interventions = float(0.0)
@@ -141,17 +144,24 @@
         for u in range(N_UAV):
             if battery[e, u] <= 0.0:
                 continue
-            if _safe_xy_v79(pos[e, u, 0], pos[e, u, 1], v_safe[e, u, 0], v_safe[e, u, 1], b, n_b, a_max, e * b_stride) == 0:
+            if _safe_xy_v79(pos[e, u, 0], pos[e, u, 1], v_safe[e, u, 0], v_safe[e, u, 1], b, n_b, a_max, e * b_stride, dt_s) == 0:
                 failed[e] = wp.uint8(1); geometry_bad = 1; unsafe_mask[e, u] = wp.uint8(1)
+        for u in range(N_UAV):
             for peer in range(u + 1, N_UAV):
+                if battery[e, u] <= 0.0 and battery[e, peer] <= 0.0:
+                    continue
+                vx_u = 0.0 if battery[e, u] <= 0.0 else v_safe[e, u, 0]
+                vy_u = 0.0 if battery[e, u] <= 0.0 else v_safe[e, u, 1]
                 ux = 0.0 if battery[e, peer] <= 0.0 else v_safe[e, peer, 0]
                 uy = 0.0 if battery[e, peer] <= 0.0 else v_safe[e, peer, 1]
-                if _pair_safe_v79(pos[e, u, 0], pos[e, u, 1], v_safe[e, u, 0], v_safe[e, u, 1],
-                                  pos[e, peer, 0], pos[e, peer, 1], ux, uy, safe_d, a_max) == 0:
+                if _pair_safe_v79(pos[e, u, 0], pos[e, u, 1], vx_u, vy_u,
+                                  pos[e, peer, 0], pos[e, peer, 1], ux, uy, safe_d, a_max, dt_s) == 0:
                     failed[e] = wp.uint8(1); pair_bad = 1
                     unsafe_mask[e, u] = wp.uint8(1); unsafe_mask[e, peer] = wp.uint8(1)
```

- **Kiểm thử xác minh (Verification Test)**: (1) Gán `failed[0] = 1`, gọi `_move_v79` xác nhận `vel/v_safe/safety_reason` giữ nguyên; (2) UAV `0` chết tại `(500, 500)`, UAV sống `3` bay từ `(520, 500)` vào `(500, 500)` → xác nhận `failed[0] == 1` và `safety_reason[0] & 2 != 0`.

---

### D1-13 (`MEDIUM` | `SHARED_CORE` | Wave **P2**) — Lệch hình học góc AABB phình vs Euclidean trong kiểm tra tòa nhà & Lệch dung sai tường CPU/GPU

- **Nguyên nhân gốc (Root Cause)**: (1) Phình AABB `(hw+2, hh+2)` tạo góc nhọn cách tường $2\sqrt{2} \approx 2.828\text{ m}$ mâu thuẫn với kiểm tra phanh Euclidean `dist_b - 2.0` ngay phía dưới; (2) CPU dùng dung sai tường `1e-6 m` trong khi GPU dùng `< 10.0 / > 990.0` (nhỏ hơn 1 ULP FP32 tại `990.0` là `6.1e-5 m`).
- **Bằng chứng (File:Line)**: `gpu/kernels/mission_v79_kernels.py:33-40,45-63`, `gpu/kernels/mission_v80_shield_math.py:74-80`, `mobility/flight_safety_energy.py:116-140`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE — Đồng thuận định lý khoảng cách đoạn thẳng tới hình chữ nhật bo góc (Minkowski sum) `O(1)` chính xác**.
  - *Khác biệt & Hợp nhất*: Lấy kiểm tra fast-reject AABB phình của Fix A (nhanh hơn trong trường hợp không va chạm), đặt trong `safety_geom_v395.py` (Fix B, giữ `<= 500` LOC), và chọn dung sai tường thống nhất `WALL_TOL_M = 1.0e-4` (`0.1 mm`, `> 1.5` ULP FP32 ở `1000 m`) của Fix B cho cả CPU và GPU để đạt parity tuyệt đối.
- **Giải pháp tối ưu đề xuất**:

```python
# Trong gpu/kernels/safety_geom_v395.py
WALL_TOL_M = 1.0e-4

if HAS_WARP:
    @wp.func
    def _segment_hits_rounded_rect_xy_v395(
        x0: float, y0: float, x1: float, y1: float,
        cx: float, cy: float, hw: float, hh: float, margin: float,
    ) -> int:
        if _segment_hits_rect_xy_v234(x0, y0, x1, y1, cx, cy, hw + margin, hh + margin) == 0:
            return 0
        if margin <= 0.0 or _segment_hits_rect_xy_v234(x0, y0, x1, y1, cx, cy, hw, hh) != 0:
            return 1
        m2 = margin * margin
        dx0 = wp.max(wp.abs(x0 - cx) - hw, 0.0); dy0 = wp.max(wp.abs(y0 - cy) - hh, 0.0)
        if dx0 * dx0 + dy0 * dy0 <= m2:
            return 1
        dx1 = wp.max(wp.abs(x1 - cx) - hw, 0.0); dy1 = wp.max(wp.abs(y1 - cy) - hh, 0.0)
        if dx1 * dx1 + dy1 * dy1 <= m2:
            return 1
        if (_segment_dist2_v79(x0, y0, x1, y1, cx - hw, cy - hh) <= m2
                or _segment_dist2_v79(x0, y0, x1, y1, cx + hw, cy - hh) <= m2
                or _segment_dist2_v79(x0, y0, x1, y1, cx - hw, cy + hh) <= m2
                or _segment_dist2_v79(x0, y0, x1, y1, cx + hw, cy + hh) <= m2):
            return 1
        return 0
```
*(Gọi `_segment_hits_rounded_rect_xy_v395` trong `_safe_xy_v79` với `margin=2.0`, trong `_geom_physical_flags_v80:78` với `margin=2.0 - 1.0e-4`, dùng `wall_tol = 1.0e-4` đồng nhất ở `_safe_xy_v79` và `mobility/flight_safety_energy.py:116-123`, và bổ sung hàm tương ứng trong `environment/rect_geometry_v234.py` cho CPU.)*

- **Kiểm thử xác minh (Verification Test)**: Đặt đoạn bay lướt qua góc tòa nhà ở khoảng cách Euclidean `2.4 m` (trong góc AABB `2.828 m`, ngoài `2.0 m`) → cả GPU và CPU đều trả an toàn (`1/True`); ở `1.9 m` cả hai trả không an toàn. Kiểm tra phanh sát tường `x = 10.0 / 990.0` đồng nhất FP32 vs FP64.

---

### D1-14 (`MEDIUM` | `SHARED_CORE` | Wave **P2**) — `zhang_obstacle3_v332.py` chặn cứng `n != 10` và đổi dấu `-buildings[idx, 3]` không kiểm tra

- **Nguyên nhân gốc (Root Cause)**: `obstacle3_from_world_v332:146` ném `ValueError` khi `n != 10` (chặn các cảnh V240 hợp lệ có 15/20 tòa nhà), và `_obstacle3_v332`/`_obstacle3_v385` tính `hy = -buildings[idx, 3]` mà không kiểm tra `fourth < 0.0`.
- **Bằng chứng (File:Line)**: `gpu/zhang_obstacle3_v332.py:54, 114, 146-147` (đối chiếu `gpu/mission_v79_parameters.py:76`).
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE — Đồng thuận nới `n != 10` thành `n < 1`**. Khi `fourth >= 0.0` (hình trụ), Fix A tính khoảng cách biên hình trụ chính xác `max(0, d - hx)` còn Fix B bỏ qua (`continue`). **Chọn Fix A** vì không làm "tàng hình" chướng ngại vật hình trụ nếu kernel bị gọi trực tiếp, trong khi hoàn toàn không ảnh hưởng cảnh chữ nhật (`R1-03`).
- **Giải pháp tối ưu đề xuất**:

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py
@@ -51,10 +51,18 @@
                 cx=buildings[idx,0]; cy=buildings[idx,1]; hx=buildings[idx,2]
-                hy=-buildings[idx,3]
-                nearest_x=wp.clamp(x,cx-hx,cx+hx); nearest_y=wp.clamp(y,cy-hy,cy+hy)
-                edx=x-nearest_x; edy=y-nearest_y; edge2=edx*edx+edy*edy
+                fourth=buildings[idx,3]
+                if fourth < 0.0:
+                    hy=-fourth
+                    nearest_x=wp.clamp(x,cx-hx,cx+hx); nearest_y=wp.clamp(y,cy-hy,cy+hy)
+                    edx=x-nearest_x; edy=y-nearest_y; edge2=edx*edx+edy*edy
+                else:
+                    cdx=x-cx; cdy=y-cy
+                    edge=wp.max(0.0, wp.sqrt(cdx*cdx+cdy*cdy) - hx)
+                    edge2=edge*edge
@@ -145,3 +153,3 @@
-    if not bool(p.rectangular_buildings) or n!=MAX_RECT_V332:
-        raise ValueError('V332 production requires exactly 10 rectangular buildings')
+    if not bool(p.rectangular_buildings) or n < 1:
+        raise ValueError('V332/V385 obstacle sensing requires >= 1 rectangular building')
```
*(Áp dụng nhánh `if fourth < 0.0:` y hệt cho `_obstacle3_v385:111-120`.)*

- **Kiểm thử xác minh (Verification Test)**: Gọi `obstacle3_from_world_v332` trên cảnh V240 có 15 và 20 tòa nhà (xác nhận shape `(E, 6, 30)`, sắp xếp đúng 10 tòa gần nhất), và gọi trực tiếp `_obstacle3_v385` với hàng hình trụ `(500, 500, 45, +75)`.

---

### D1-15 (`MEDIUM` | `SHARED_CORE` | Wave **P2**) — Rò rỉ trạng thái reset có chọn lọc trong `reset_world_v67` (`q_expiry` phân đoạn 0 & tái dùng `rng`)

- **Nguyên nhân gốc (Root Cause)**: `reset_world_v67:212-217` quên xóa `s.q_expiry[e, r, q]` (phân đoạn 0), và dòng 115–136 lưu `s.rng[e, r] = rng` trước khi gọi hàm thuần `mac_draw_v251(rng)` ở `route_mode != 2` nên không dịch chuyển trạng thái RNG.
- **Bằng chứng (File:Line)**: `gpu/kernels/reset_v67.py:20, 115-116, 133-136, 212-217`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE — Giống hệt 100%**. Giữ bit-exact cho `route_mode == 2` (`dsdv` / `neighbor82`).
- **Giải pháp tối ưu đề xuất**:

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py
@@ -19,1 +19,1 @@
-    from zhang_xue.gpu.kernels.mac_rng_v251 import mac_draw_v251, mac_reset_key_v251
+    from zhang_xue.gpu.kernels.mac_rng_v251 import mac_draw_v251, mac_next_state_v251, mac_reset_key_v251
@@ -114,2 +114,1 @@
             rng = mac_reset_key_v251(seed, e, r, s.episode[e])
-            s.rng[e, r] = rng
@@ -130,4 +129,7 @@
-            s.hello_due[e, r] = 0 if dims.route_mode == 2 else int(mac_draw_v251(rng) % wp.uint32(20000))
+            if dims.route_mode == 2:
+                s.hello_due[e, r] = 0
+            else:
+                s.hello_due[e, r] = int(mac_draw_v251(rng) % wp.uint32(20000))
+                rng = mac_next_state_v251(rng)
+            s.rng[e, r] = rng
@@ -214,2 +216,3 @@
                 s.q_arrival[e, r, q] = 0
+                s.q_expiry[e, r, q] = 0
                 s.q_expiry[e,r,q + 2*dims.q_cap] = wp.int32(1)
```

- **Kiểm thử xác minh (Verification Test)**: Ghi `999999` vào `s.q_expiry[0, :, :q_cap]`, reset chọn lọc `done=[1, 0]` → xác nhận env 0 về `0` và env 1 giữ nguyên; với `route_mode=0`, xác nhận `s.rng[0, r]` đã tiến 1 bước so với key ban đầu.

---

### D1-16 (`MEDIUM` | `ACTIVE_V394` | Wave **P0**) — Không xóa vận tốc về `0` khi cạn pin giữa bước, rò rỉ vận tốc khác 0 trong 1 bước

- **Nguyên nhân gốc (Root Cause)**: Khi trừ năng lượng đẩy làm `battery[e, u] <= 0.0`, `net.radio_alive[e, u]` về `0` nhưng `vel[e, u]` vẫn giữ vận tốc vừa bay cho tới bước kế tiếp, làm `_observe_core_v79` phát `(soc=0, own_radio=0, vel!=0)`.
- **Bằng chứng (File:Line)**: `gpu/zhang_no_shield_v284.py:49-50,97-98`, `gpu/kernels/mission_v80_shield.py:422-423`, `gpu/kernels/mission_v79_kernels.py:194-195`, `environment/transition.py:250-251`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE — Giống hệt 100%** (phụ thuộc cứng vào `D1-06` `pos_prev_xy` để không hỏng `_extra_swept_penalty_v306`).
- **Giải pháp tối ưu đề xuất**:

```diff
# GPU (zhang_no_shield_v284.py:49,97; mission_v80_shield.py:422; mission_v79_kernels.py:194)
             if battery[e, u] <= 0.0:
                 net.radio_alive[e, u] = wp.uint8(0)
+                vel[e, u, 0] = 0.0
+                vel[e, u, 1] = 0.0
```
```diff
# CPU (environment/transition.py:250-251)
                 if self.battery_j[u] <= 0.0:
                     self.net.set_radio_alive(u, False)
+                    self.velocities[u] = 0.0
```

- **Kiểm thử xác minh (Verification Test)**: Đặt `battery = 50.0 J` (`energy_full_step_preflight=False`), bước với lệnh vận tốc khác 0 → xác nhận cuối đúng bước đó `battery == 0.0`, `velocities == (0, 0)`, `obs[:, :, 2:4] == (0, 0)` và `_extra_swept_penalty_v306` vẫn phát hiện va chạm quét dọc `[pos_prev_xy, pos]`.

---

### D1-17 (`LOW` | `ACTIVE_V394` | Wave **P0**) — Mã chết tính lực đẩy bay bằng (3 lệnh `wp.sqrt` thừa) trong `_move_nominal_force_accel_v393`

- **Nguyên nhân gốc (Root Cause)**: Dòng 88–92 tính `v, x, p_blade, p_ind, p_par` (3 lần `wp.sqrt`) nhưng hoàn toàn không dùng vì dòng 94 gọi `_zeng_accel_power_w_v393`.
- **Bằng chứng (File:Line)**: `gpu/zhang_no_shield_v284.py:88-95`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE — Giống hệt 100%**.
- **Giải pháp tối ưu đề xuất**:

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
@@ -87,7 +87,2 @@
             pos_xy[e,u,1]=pos[e,u,1]
-            v=wp.sqrt(vx*vx+vy*vy)
-            x=v*v/(2.0*4.03*4.03)
-            p_blade=79.86*(1.0+3.0*v*v/14400.0)
-            p_ind=88.63*wp.sqrt(1.0/(wp.sqrt(1.0+x*x)+x))
-            p_par=0.5*0.6*1.225*0.05*0.503*v*v*v
             air_s=wp.float32(net.tx_airtime[e,u])/1.0e6
```

- **Kiểm thử xác minh (Verification Test)**: So sánh đầu ra tiêu hao pin của `_move_nominal_force_accel_v393` trước và sau khi xóa 5 dòng mã chết → giống nhau bit-exact.

---

### D1-18 (`LOW` | `LEGACY_CPU` | Wave **P3**) — CPU `transition.py` tiếp tục tính và trừ năng lượng cho UAV đã chết

- **Nguyên nhân gốc (Root Cause)**: Thiếu `continue` ở nhánh `not alive_mask[u]`, khiến `uav_step_energy_j` chạy mỗi tick cho UAV đã hết pin.
- **Bằng chứng (File:Line)**: `environment/transition.py:236-251`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE — Giống hệt 100%** (+ gán tường minh `self.battery_j[u] = 0.0` của Fix B).
- **Giải pháp tối ưu đề xuất**:

```diff
--- a/research/zhang_xue/src/zhang_xue/environment/transition.py
+++ b/research/zhang_xue/src/zhang_xue/environment/transition.py
@@ -235,10 +235,11 @@
             for u in range(self.actor_n):
-                if alive_mask[u]:
-                    self.velocities[u] = v_safe_all[u]
-                    self.positions[u, :2] = old_xy_all[u] + v_safe_all[u] * c.dt_s
-                else:
-                    self.velocities[u] = np.zeros(2, dtype=np.float64)
+                if not alive_mask[u]:
+                    self.velocities[u] = 0.0
+                    self.battery_j[u] = 0.0
+                    self.net.set_radio_alive(u, False)
+                    continue
+                self.velocities[u] = v_safe_all[u]
+                self.positions[u, :2] = old_xy_all[u] + v_safe_all[u] * c.dt_s
```

- **Kiểm thử xác minh (Verification Test)**: Monkeypatch đếm số lần gọi `uav_step_energy_j`; với 2/6 UAV chết, xác nhận hàm chỉ được gọi đúng 4 lần/bước.

---

### D1-19 (`LOW` | `SHARED_CORE` | Wave **P3**) — Hardcode hằng số Zeng (2019) và trọng số phạt Zhang (`30.0`, `20.0`) bỏ qua cấu hình ghi đè

- **Nguyên nhân gốc (Root Cause)**: Các kernel động học Warp hardcode hằng số lực đẩy Zeng và `mission_v80.py:406,415` hardcode `30.0, 20.0` thay vì đọc từ config.
- **Bằng chứng (File:Line)**: `gpu/kernels/propulsion_energy_v393.py:17-25`, `gpu/zhang_no_shield_v284.py:42-47,95`, `gpu/kernels/mission_v80_shield.py:414-420`, `gpu/mission_v80.py:406,415`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE — Đồng thuận tạo `@wp.struct` cho Zeng và thêm `zhang_omega3/zhang_omega4/propulsion_cfg` vào `GPUWorldV80Params`**. **Hợp nhất**: dùng các trường tính sẵn (`u_tip2`, `two_v02`, `k_par`, `g2`) + giữ wrapper tương thích ngược `_zeng_accel_power_w_v393` của Fix A, và áp dụng cho cả `mission_v80_shield.py` + `mission_v79_kernels.py` như Fix B (giảm lặp mã, giữ LOC thấp).
- **Giải pháp tối ưu đề xuất**:

```python
# Trong gpu/kernels/propulsion_energy_v393.py (bên trong if HAS_WARP:)
    @wp.struct
    class PropulsionConfigV395:
        p0_w: float
        pi_w: float
        u_tip2: float
        two_v02: float
        k_par: float
        avionics_w: float
        uav_mass_kg: float
        prop_efficiency: float
        g2: float

    @wp.func
    def _zeng_steady_power_cfg_v395(v: float, cfg: PropulsionConfigV395) -> float:
        x = (v * v) / cfg.two_v02
        p_blade = cfg.p0_w * (1.0 + 3.0 * v * v / cfg.u_tip2)
        p_ind = cfg.pi_w * wp.sqrt(1.0 / (wp.sqrt(1.0 + x * x) + x))
        p_par = cfg.k_par * v * v * v
        return p_blade + p_ind + p_par + cfg.avionics_w

    @wp.func
    def _zeng_accel_power_cfg_v395(
        v0x: float, v0y: float, v1x: float, v1y: float, dt_s: float, cfg: PropulsionConfigV395,
    ) -> float:
        v0 = wp.sqrt(v0x * v0x + v0y * v0y); v1 = wp.sqrt(v1x * v1x + v1y * v1y)
        avg = (v0 + v1) * 0.5; dt = wp.max(1.0e-6, dt_s)
        ax = (v1x - v0x) / dt; ay = (v1y - v0y) / dt
        kappa = wp.sqrt(1.0 + (ax * ax + ay * ay) / cfg.g2)
        x = (avg * avg) / cfg.two_v02
        p_blade = cfg.p0_w * (1.0 + 3.0 * avg * avg / cfg.u_tip2)
        p_ind = cfg.pi_w * kappa * wp.sqrt((kappa * kappa) / (wp.sqrt(kappa * kappa + x * x) + x))
        p_par = cfg.k_par * avg * avg * avg
        delta_ke = wp.max(0.0, 0.5 * cfg.uav_mass_kg * (v1 * v1 - v0 * v0))
        p_kin = delta_ke / (wp.max(1.0e-3, cfg.prop_efficiency) * dt)
        return p_blade + p_ind + p_par + p_kin + cfg.avionics_w
```
*(Thêm `zhang_omega3: float = 30.0`, `zhang_omega4: float = 20.0`, `propulsion_cfg: ZengBatteryConfig = field(default_factory=ZengBatteryConfig)` vào `GPUWorldV80Params`; khởi tạo `self._prop_wp` một lần trong `__init__`; truyền `float(p.zhang_omega3), float(p.zhang_omega4)` tại `mission_v80.py:406,415`.)*

- **Kiểm thử xác minh (Verification Test)**: Ghi đè `zhang_omega3=45.0, zhang_omega4=25.0`, `propulsion_cfg=ZengBatteryConfig(avionics_w=30.0)`; xác nhận phạt va chạm/biên bằng `-45.0`/`-25.0` và công suất treo tăng đúng `15.0 W * dt_s` trên CPU & CUDA.

---

### D1-20 (`LOW` | `SHARED_CORE` | Wave **P3**) — Không chặn `joules < 0` trong `debit_battery_v388`

- **Nguyên nhân gốc (Root Cause)**: `debit_battery_v388` không kiểm tra `joules <= 0.0`, khiến tham số âm âm thầm sạc thêm pin.
- **Bằng chứng (File:Line)**: `gpu/kernels/battery_debit_v388.py:6-16`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE — Giống hệt 100%**.
- **Giải pháp tối ưu đề xuất**:

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/battery_debit_v388.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/battery_debit_v388.py
@@ -9,6 +9,8 @@
             battery[e,u]=0.0
             comp[e,u]=0.0
             return
+        if joules <= 0.0:
+            return
         y=-joules-comp[e,u]
```

- **Kiểm thử xác minh (Verification Test)**: Gọi `debit_battery_v388` với `joules = -50.0` và `0.0`; xác nhận `battery[e, u]` và `comp[e, u]` không đổi.

---

### D1-21 (`LOW` | `SHARED_CORE` | Wave **P3**) — Bẫy nghỉ hưu sớm sau MAC trong `commit_retirement_v252` cũ

- **Nguyên nhân gốc (Root Cause)**: `commit_retirement_v252` kiểm tra lại `battery[e, u] < reserve_j` sau khi đã trừ năng lượng MAC mà không dùng snapshot trước MAC (đã bị thay bằng `commit_retirement_v383` và không còn caller nào).
- **Bằng chứng (File:Line)**: `gpu/kernels/mission_energy_v252.py:24-33`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE — Đồng thuận vô hiệu hóa hàm cũ**. Fix A xóa hẳn symbol; Fix B để lại stub ném `RuntimeError` chỉ rõ thay thế bằng `snapshot_preflight_v383 + commit_retirement_v383`. **Chọn Fix B** vì an toàn và tường minh hơn khi debug script cũ.
- **Giải pháp tối ưu đề xuất**:

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_energy_v252.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_energy_v252.py
@@ -24,10 +24,7 @@
-    @wp.kernel
-    def commit_retirement_v252(...):
-        ...
+    def commit_retirement_v252(*args, **kwargs):
+        raise RuntimeError(
+            "commit_retirement_v252 was removed due to post-MAC retirement hazard; "
+            "use snapshot_preflight_v383 + commit_retirement_v383 instead."
+        )
```

- **Kiểm thử xác minh (Verification Test)**: Gọi `commit_retirement_v252()` và xác nhận ném `RuntimeError`.

---

### D1-22 (`LOW` | `LEGACY_CPU` | Wave **P3**) — Unpack chặt 4-tuple trong `building_segment_hits` & Lệch ngưỡng `1e-12` Shirley-Chiu

- **Nguyên nhân gốc (Root Cause)**: `building_segment_hits:61` unpack cứng `cx, cy, r, h = b` (lỗi trên hình trụ 5-tuple), và Shirley-Chiu mode 3 dùng `r < 1e-12` trên CPU vs `ax == 0.0 and ay == 0.0` trên GPU.
- **Bằng chứng (File:Line)**: `environment/rect_geometry_v234.py:59-61` và `gpu/kernels/mission_v80_shield_math.py:43-45`.
- **Đối chiếu Fix A vs Fix B**: **HIGHEST CONFIDENCE**. Chọn `< 1.0e-12` của Fix B trên GPU để khớp sẵn với CPU `v215_disk_math.py:37-38` (chỉ cần sửa 1 file GPU thay vì 2).
- **Giải pháp tối ưu đề xuất**:

```diff
--- a/research/zhang_xue/src/zhang_xue/environment/rect_geometry_v234.py
+++ b/research/zhang_xue/src/zhang_xue/environment/rect_geometry_v234.py
@@ -59,3 +59,3 @@
 def building_segment_hits(p0,p1,b,margin:float=0.0) -> bool:
     if is_rectangle(b): return segment_box_hit(p0,p1,b,margin)
-    cx,cy,r,h=b
+    cx, cy, r, h = (float(z) for z in b[:4])
```
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield_math.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield_math.py
@@ -42,3 +42,3 @@
         if mode == 3:
-            if ax == 0.0 and ay == 0.0:
+            if wp.sqrt(ax * ax + ay * ay) < 1.0e-12:
                 return wp.vec2(0.0,0.0)
```

- **Kiểm thử xác minh (Verification Test)**: Truyền hình trụ 5-tuple `(500, 500, 45, 75, 0)` vào `building_segment_hits` không ném `ValueError`; kiểm tra `_decode_disk_v215(1e-15, 1e-15, 3)` và `square_to_disk([1e-15, 1e-15], mode=3)` cùng trả `(0.0, 0.0)`.

---

## 3. Hướng Dẫn Quyết Định Cho Các Mục Thiết Kế Có Chủ Đích (`R1-01` – `R1-05`)

Cả Fix A và Fix B đều **đồng thuận 100% giữ nguyên không sửa hành vi** đối với 5 mục `INTENTIONAL_DESIGN_OR_RESEARCH_TRADEOFF` sau:

| ID | Nội dung thiết kế | Quyết định & Lý do giữ nguyên |
| --- | --- | --- |
| **`R1-01`** | Cho phép treo $v_{\min} = 0$ (không kẹp $v_{\min} > 0$) & ánh xạ ô `floor(x / 50)` | **Giữ nguyên**. UAV 4 cánh (Zeng et al. 2019) có thể bay treo ở $v = 0$; `floor(x/50)` với tâm `(c+0.5)*50` chia đều `[0, 1000]^2` thành đúng 400 ô không bị lỗi nửa ô ở biên. |
| **`R1-02`** | Va chạm tòa nhà 2D XY vs Chiều cao tòa nhà 3D `75 m` cho cảm biến/RF | **Giữ nguyên**. Khớp chuẩn Zhang et al. (2024) (NFZ là vùng cấm trụ đứng 2D độc lập độ cao bay `100 m`), đồng thời giữ mô hình che khuất LOS/RF 3D. |
| **`R1-03`** | Padding `(0.0, 0.0, 0.0)` trong kernel cũ `_obstacle3_v332` | **Giữ nguyên bit-exact** cho tái lập ablation DSDV cũ; V394 Neighbor82 hiện đã dùng `_obstacle3_v385` với padding `(1.0, 1.0, 1.0)` không aliasing. Chỉ thêm guard `fourth < 0.0` (`D1-14`). |
| **`R1-04`** | Hardcode `6` UAV / `7` Radio / lưới `20x20` (`1000 m`) trong kernel Warp | **Giữ nguyên**. Unroll tĩnh giúp tối ưu thanh ghi GPU CUDA, và `mission_v79_parameters.py:196-197` + `mission_v80.py:256` đã fail-closed nếu sai kích thước. |
| **`R1-05`** | Dùng lại kênh `components[e, 4]` cho phạt mềm Zhang ở chế độ no-shield | **Giữ nguyên**. Ở no-shield, `failed[e]` không bị bật nên kênh 4 ban đầu bằng `0.0`; tái sử dụng kênh 4 giữ nguyên bất biến 8 kênh `sum(components[e]) == reward[e]` và schema log/checkpoint. |
