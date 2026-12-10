# KIẾN TRÚC SỬA LỖI TẬN GỐC V386 — DOMAIN X4 (FIX ARCHITECT A — ĐỘC LẬP)
**(Mission Dynamics, Obstacles, NFZ/No-Shield, Energy Conservation & Moving PHY)**

- **Nguồn sự thật duy nhất (Arbiter Report):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v386_arbiter_reports/domainX4_arbiter.md`
- **Mã nguồn V386 đối chiếu (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v386/V386_FULL_SOURCE_99_ISSUE_CPU_EVIDENCE_20261210/SOURCE`
- **Phạm vi bao phủ:** **21/21 mục được xác nhận** (`9 CONSENSUS_ACCEPTED`: `X4-C01`..`X4-C09` + `12 ARBITER_CONFIRMED`: `X4-C10`..`X4-C21`). Bỏ qua hoàn toàn 3 mục bác bỏ (`X4-R01`, `X4-R02`, `X4-R03`).
- **Phân tách rạch ròi:**
  - **Nhóm A — `CODE_BUG` (19 lỗi):** `X4-C01`..`X4-C04`, `X4-C06`..`X4-C20` $\rightarrow$ bản vá tận gốc bằng Python/Warp, bảo toàn năng lượng/hình học, tuân thủ nghiêm ngặt `<= 500 LOC/file`.
  - **Nhóm B — `RESEARCH_DESIGN` (2 mục):** `X4-C05`, `X4-C21` $\rightarrow$ thiết kế công tắc cấu hình / ablation có kiểm soát (không âm thầm làm sai lệch baseline bài báo gốc, nhưng cho phép kích hoạt tường minh mô hình vật lý/mạng đầy đủ).

---

## TỔNG QUAN PHÂN BỔ WAVE & QUẢN TRỊ `<= 500 LOC/FILE`

| Nhóm / Wave | Mức độ | Số mục | Danh sách ID |
|---|---|---:|---|
| **Phần I — `CODE_BUG`: Wave 1** | `HIGH` | **9** | `X4-C01`, `X4-C02`, `X4-C03`, `X4-C04`, `X4-C06`, `X4-C07`, `X4-C10`, `X4-C15`, `X4-C18` |
| **Phần I — `CODE_BUG`: Wave 2** | `MEDIUM` | **7** | `X4-C08`, `X4-C09`, `X4-C11`, `X4-C12`, `X4-C13`, `X4-C14`, `X4-C19` |
| **Phần I — `CODE_BUG`: Wave 3** | `LOW` | **3** | `X4-C16`, `X4-C17`, `X4-C20` |
| **Phần II — `RESEARCH_DESIGN`** | `CRITICAL` / `HIGH` | **2** | `X4-C21` (`CRITICAL`), `X4-C05` (`HIGH`) |

### Kiểm soát quy tắc `<= 500 LOC/file`
Hai file kernel legacy trong V386 hiện đang vượt ngưỡng 500 dòng (`mission_v80_shield.py`: 508 LOC; `mission_v79_kernels.py`: 538 LOC). Khi vá, ta tạo 1 module helper Warp chuyên biệt:
- `research/zhang_xue/src/zhang_xue/gpu/kernels/energy_kahan_v386.py` (~65 LOC): gom `@wp.func` dùng chung `_kahan_debit_battery_v386` (trả về `actual` thực trừ sau Kahan để khử lệch `comp` trong `X4-C10`, đồng thời reset `comp = 0.0` khi cạn pin cho `X4-C18`) và `_zeng_propulsion_power_gpu_v386` (Zeng 2019 Eq. 12 + tùy chọn Appendix A Eq. 69 cho `X4-C05`).
- Thay thế các khối Kahan + Zeng lặp lại trong `mission_v80_shield.py` (~488 LOC sau vá), `mission_v79_kernels.py` (~495 LOC sau vá), `zhang_no_shield_v284.py` (~240 LOC), `radio_energy_v383.py` (~68 LOC), `radio_listen_v345.py` (~35 LOC). Mọi file chỉnh sửa đều đạt **`<= 500 LOC`**.

---

## PHẦN I: CÁC LỖI MÃ NGUỒN (`CODE_BUG` — 19 LỖI)

### WAVE 1 — `HIGH` (9 LỖI)

#### [X4-C01] `funded_idle_baseline_v386` không nhân `funded_fraction` vào `idle_exposure`, miễn trừ sai 100% năng lượng RX decode gần lúc cạn pin
- **Mức độ:** `HIGH` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `NEW_IN_V386` (`W4-C10`)
- **Nguyên nhân gốc rễ:** `radio_energy_v383.py:53-54` nhân `listen_j` với `funded_fraction = actual[e,u] / joules`, nhưng `one_hop_energy_ledger_v386.py:64-65` vẫn tính `idle_exposure = idle_w * max(0, dt_s - tx_us*1e-6)` ở mức **danh định (chưa nhân `funded_fraction`)**. Khi pin còn lại nhỏ hơn tổng chi phí MAC, `min(listen, idle_exposure)` có thể trả về toàn bộ `listen`, vô tình miễn trừ luôn phần năng lượng RX decode tích cực `(rx_w - idle_w) * decoded_s * funded_fraction`.
- **File & dòng cần sửa:** `scripts/gpu/one_hop_energy_ledger_v386.py:56-68` (và phối hợp `X4-C02` dùng `tx_union_airtime_us` cho Mode-2).
- **Bản vá cụ thể:**
```diff
--- a/scripts/gpu/one_hop_energy_ledger_v386.py
+++ b/scripts/gpu/one_hop_energy_ledger_v386.py
@@ -59,10 +59,19 @@
     funded=pre_active.detach().cpu().bool()
     if 'preflight_retire_v383' in w:
         funded &= (wp.to_torch(w['preflight_retire_v383']).detach().cpu()==0)
     listen=wp.to_torch(n['radio_listen_energy_j']).detach().cpu()[:,:6].float()
-    tx_us=wp.to_torch(n['tx_airtime']).detach().cpu()[:,:6].float()
-    idle_exposure=float(idle_w)*torch.clamp(float(world.params.dt_s)-tx_us*1e-6,min=0.)
-    exempt=torch.where(funded,torch.minimum(listen,idle_exposure),torch.zeros_like(listen))
+    tx_key='tx_union_airtime_us' if int(world.network.dims.route_mode)==2 and 'tx_union_airtime_us' in n else 'tx_airtime'
+    tx_us=wp.to_torch(n[tx_key]).detach().cpu()[:,:6].float()
+    listen_s=torch.clamp(float(world.params.dt_s)-tx_us*1e-6,min=0.)
+    decoded_s=torch.minimum(listen_s,torch.clamp(wp.to_torch(n['rx_decoded_airtime_us']).detach().cpu()[:,:6].float()*1e-6,min=0.))
+    rx_w=float(getattr(world.params,'radio_rx_power_w_v345',0.0))
+    nom_listen=float(idle_w)*listen_s+max(0.,rx_w-float(idle_w))*decoded_s
+    # Tỷ lệ miễn trừ idle đúng bằng idle_nom / listen_nom của chính UAV đó
+    idle_share=torch.where(nom_listen>1e-12,(float(idle_w)*listen_s)/torch.clamp(nom_listen,min=1e-12),torch.zeros_like(listen))
+    exempt=torch.where(funded,listen*torch.clamp(idle_share,0.,1.),torch.zeros_like(listen))
     failed=wp.to_torch(w['failed']).detach().cpu().bool()
     return torch.where(failed,torch.zeros_like(exempt.sum(-1)),exempt.sum(-1))
```
- **Kiểm soát tác dụng phụ:** Không bao giờ miễn trừ vượt quá phần idle thực thụ trong `listen`; khi pin đầy (`funded_fraction = 1`), `listen * idle_share == idle_w * listen_s` khớp 100% giá trị cũ. File `one_hop_energy_ledger_v386.py` đạt `~76 LOC`.
- **Non-Mocked Regression Test:** `test_x4_c01_funded_idle_scales_with_funded_fraction`: Dựng `OneHopWorldV365` (`idle_w=0.20, rx_w=0.25, preflight=False`), đặt `battery[0, 0] = 0.15 J`, ép UAV 0 phát `tx_us=100_000` và nhận RX bận `rx_decoded_airtime_us=900_000` (`nom_listen = 0.18 + 0.045 = 0.225 J`, `nom_tx = 0.10 J`, `funded_fraction = 0.15 / 0.325`). Xác nhận `exempt[0] == listen[0] * (0.18 / 0.225)` (sai số `< 1e-6`), không cho `+0.02455 J` miễn trừ lố.

---

#### [X4-C02] Cộng dồn `total_us` (Mode-2 ACK sidecar chồng lấp) mâu thuẫn hợp khoảng RX trong `radio_energy_v383.py` & `funded_idle_baseline_v386`, và vượt trần `steady_full_step_reserve_j`
- **Mức độ:** `HIGH` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `PARTIAL_FIX_V386` (`W4-C01`)
- **Nguyên nhân gốc rễ:** `source_overlap_v383.py:67,87,96-102` tích lũy `rx_decoded_airtime_us` theo **hợp (union)** các khoảng không phát (`not rx_txing`), nhưng `radio_energy_v383.py:40` trừ `total_us` (tổng cộng dồn của khung chính + tối đa `SOURCE_PHY_ACK_CAP=8` ACK sidecar chồng lấp) khỏi `dt_s`. Khi `total_us > dt_s`, `listen_s` bị kẹp về `0.0` xóa sạch năng lượng RX/IDLE thực tế. Đồng thời `steady_full_step_reserve_j` (`rotary_energy.py:45-53`) không cộng ACK sidecar chồng lấp, `ack_power_w_v373 > tx_power_w`, hay `radio_rx_power_w_v345`.
- **File & dòng cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/state_v67.py` (thêm `tx_union_airtime_us: wp.array2d(dtype=wp.int32)`, xóa cùng `tx_airtime` trong `reset_v67.py` / `step_v67`).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:94-102`: cộng `s.tx_union_airtime_us[e, rx] += dt` khi `rx_txing`.
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:39-45`: dùng `union_us = net.tx_union_airtime_us[e, u] if dims.route_mode == 2 else total_us` để tính `listen_s = wp.max(0.0, dt_s - float(union_us) * 1.e-6)`.
  - `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:45-53` & `mission_v80.py:155-160`: bổ sung cận trên ACK sidecars + `max(rf_pa_dc_power_w(tx_power_w), radio_rx_power_w)` vào `steady_full_step_reserve_j`.
- **Bản vá cụ thể:**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
@@ -94,6 +94,8 @@
                         elif ch == SOURCE_CH_2:
                             p_ch11+=rx_ack
+            if rx_txing:
+                s.tx_union_airtime_us[e, rx] += dt
             if dims.radio_listen_energy != 0 and not rx_txing:
```
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
@@ -37,9 +37,13 @@
     joules+=(ack_tx_w_v383(dims,net.tx_power_current[e])-net.tx_power_current[e])*5.e-6*float(ack_us)
     listen_j=0.0
     if dims.radio_listen_energy!=0:
-        listen_s=wp.max(0.0,dt_s-float(total_us)*1.e-6)
+        union_us = net.tx_union_airtime_us[e, u] if dims.route_mode == 2 else total_us
+        if union_us < 0 or float(union_us) * 1.e-6 > dt_s + 1.e-5:
+            net.overflow[e] = wp.uint8(1)
+            return
+        listen_s=wp.max(0.0,dt_s-float(union_us)*1.e-6)
```
```diff
--- a/research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py
+++ b/research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py
@@ -45,10 +45,18 @@
 def steady_full_step_reserve_j(
     v_max_mps: float, dt_s: float, tx_power_w: float,
     cfg: ZengBatteryConfig = ZengBatteryConfig(),
+    *,
+    ack_power_w: float | None = None,
+    max_concurrent_ack_streams: int = 0,
+    radio_rx_power_w: float = 0.0,
 ) -> float:
     """Upper bound for steady level flight + at most one tick of own airtime."""
     v = float(v_max_mps)
     p_blade_max = cfg.p0_w * (1.0 + 3.0 * (v / cfg.u_tip_mps) ** 2)
     p_parasite_max = 0.5 * cfg.d0 * cfg.rho * cfg.s * cfg.area_m2 * v ** 3
-    return dt_s * (p_blade_max + cfg.pi_w + p_parasite_max + cfg.avionics_w + rf_pa_dc_power_w(tx_power_w))
+    p_main_rf = max(rf_pa_dc_power_w(tx_power_w), float(radio_rx_power_w))
+    p_ack_sidecars = max(0, int(max_concurrent_ack_streams)) * rf_pa_dc_power_w(tx_power_w if ack_power_w is None else ack_power_w)
+    return dt_s * (p_blade_max + cfg.pi_w + p_parasite_max + cfg.avionics_w + p_main_rf + p_ack_sidecars)
```
- **Kiểm soát tác dụng phụ:** Bảo toàn phân hoạch thời gian $T_{\text{tx,union}} + T_{\text{listen}} = \Delta t$ trong Mode-2, giữ nguyên hạch toán PA cộng dồn cho công suất phát thực tế của các khung TX/ACK đồng thời.
- **Non-Mocked Regression Test:** `test_x4_c02_mode2_union_tx_listen_partition`: Tạo world Mode-2 (`idle_w=0.2, rx_w=0.5`), thiết lập MAC có khung chính `850_000 us` + ACK sidecar chồng lấp `250_000 us` (`tx_airtime=1_100_000`, `tx_union_airtime_us=850_000`) và `rx_decoded_airtime_us=100_000`. Xác nhận `listen_s == 0.15 s`, `listen_j == 0.2*0.15 + 0.3*0.10 = 0.06 J` (V386 hiện tại cho `0.0 J`), và `steady_full_step_reserve_j(..., ack_power_w=0.5, max_concurrent_ack_streams=8) >= max_possible_step_j`.

---

#### [X4-C03] UAV đã cạn pin (`battery <= 0`) biến mất khỏi kiểm tra va chạm No-Shield, `_zhang_penalty_v284` thiếu kiểm tra `failed[e]`, và bước bay cuối miễn phí khi tắt preflight
- **Mức độ:** `HIGH` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `UNFIXED_IN_V386` (`W4-C05`)
- **Nguyên nhân gốc rễ:**
  1. `zhang_no_shield_v284.py:99,184` bỏ qua `battery[e, j] <= 0.0` ở vòng lặp trong `j`, khiến xác UAV `j` đã cạn pin trở nên tàng hình với UAV sống `i`.
  2. `zhang_no_shield_v284.py:66,141` thiếu `or failed[e] != wp.uint8(0)`.
  3. `zhang_no_shield_v284.py:34-48` tích phân trọn bước `dt_s` trước khi kiểm tra pin, tạo bước bay cuối miễn phí (`~700 J`) khi `energy_full_step_preflight=False`.
- **File & dòng cần sửa:** `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:28-50,64-106,120-202` và `mission_v80.py:383-396` (truyền `w["failed"]`).
- **Bản vá cụ thể:**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
@@ -28,29 +28,28 @@
             vx=cand[e,u,0]
             vy=cand[e,u,1]
+            p_flight=_zeng_propulsion_power_gpu_v386(vel[e,u,0],vel[e,u,1],vx,vy,dt_s,enable_accel)+15.0
+            air_s=wp.float32(net.tx_airtime[e,u])/1.0e6
+            step_j=p_flight*dt_s+pa_dc_w*air_s
+            avail_j=battery[e,u]
+            dt_eff=dt_s if avail_j>=step_j else dt_s*wp.clamp(avail_j/wp.max(1.0e-6,step_j),0.0,1.0)
             v_actual[e,u,0]=vx
             v_actual[e,u,1]=vy
-            vel[e,u,0]=vx
-            vel[e,u,1]=vy
-            pos[e,u,0]=pos[e,u,0]+vx*dt_s
-            pos[e,u,1]=pos[e,u,1]+vy*dt_s
+            pos[e,u,0]=pos[e,u,0]+vx*dt_eff
+            pos[e,u,1]=pos[e,u,1]+vy*dt_eff
+            vel[e,u,0]=vx if avail_j>=step_j else 0.0
+            vel[e,u,1]=vy if avail_j>=step_j else 0.0
             pos_xy[e,u,0]=pos[e,u,0]
             pos_xy[e,u,1]=pos[e,u,1]
-            ...
+            _kahan_debit_battery_v386(battery,battery_comp,net.radio_alive,e,u,step_j)
@@ -63,7 +62,7 @@
     ):
         e=wp.tid()
         for k in range(3):violation_counts[e,k]=0
-        if blocked[e]!=wp.uint8(0):
+        if blocked[e]!=wp.uint8(0) or failed[e]!=wp.uint8(0):
             return
@@ -96,7 +95,7 @@
             for j in range(6):
-                if j==i or battery[e,j]<=0.0:
+                if j==i:
                     continue
```
- **Kiểm soát tác dụng phụ:** Xác UAV hết pin giữ nguyên vị trí cuối (vẫn tính va chạm cho UAV sống, không tự nhận phạt ở vòng ngoài); bước cạn pin tỷ lệ chính xác theo năng lượng khả dụng (`dt_eff = dt_s * avail / step_j`).
- **Non-Mocked Regression Test:** `test_x4_c03_dead_uav_is_obstacle_and_no_free_final_flight`: (1) UAV 1 hết pin tại `(200, 200)`, UAV 0 bay qua `(200, 200)` $\rightarrow$ `violation_counts[0, 1] == 1`. (2) Đặt `failed[0] = 1` $\rightarrow$ `_zhang_penalty_v284` giữ `reward` bất biến. (3) Với `preflight=False`, `battery[0, 0] = 1.0 J`, `v = 40 m/s` $\rightarrow$ dịch chuyển thực `< 0.1 m`.

---

#### [X4-C04] `_extra_swept_penalty_v306` cộng `extra_pair += 2` (phạt kép và tăng bậc hai $k(k-1)$), trong khi mặc định `swept_penalty_optin=False` hở tunneling
- **Mức độ:** `HIGH` | **Reachability:** `SHARED_CORE` | **Trạng thái V386:** `UNFIXED_IN_V386` (`W4-C06`)
- **Nguyên nhân gốc rễ:** `_extra_swept_penalty_v306:201` đếm theo từng cặp `(i, j)` (`extra_pair += 2`) thay vì dùng bitmask khử trùng theo từng UAV (Zhang Eq. 31) và không loại trừ UAV đã bị phạt tại đầu mút ở `_zhang_penalty_v284`. Ngoài ra `mission_v80.py:23` để `swept_penalty_optin = False` mặc định dù `v_max = 40 m/s`.
- **File & dòng cần sửa:** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:23` (`swept_penalty_optin: bool = True`) và `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:120-211`.
- **Bản vá cụ thể:**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
@@ -140,9 +140,18 @@
         e = wp.tid()
-        if blocked[e] != wp.uint8(0):
+        if blocked[e] != wp.uint8(0) or failed[e] != wp.uint8(0):
             return
         extra_building = int(0)
-        extra_pair = int(0)
+        end_coll_mask = int(0)
+        swept_coll_mask = int(0)
+        for i in range(6):
+            if battery[e, i] <= 0.0:
+                continue
+            for j in range(6):
+                if j == i:
+                    continue
+                dx_e = pos[e, i, 0] - pos[e, j, 0]
+                dy_e = pos[e, i, 1] - pos[e, j, 1]
+                if dx_e * dx_e + dy_e * dy_e < safe_distance * safe_distance:
+                    end_coll_mask = end_coll_mask | (1 << i)
+                    break
@@ -183,18 +192,23 @@
             for j in range(i+1,6):
-                if battery[e,j] <= 0.0:
-                    continue
+                x0j = pos[e,j,0] - (vel[e,j,0] * dt_s if battery[e,j] > 0.0 else 0.0)
+                y0j = pos[e,j,1] - (vel[e,j,1] * dt_s if battery[e,j] > 0.0 else 0.0)
                 end_dx = x1-pos[e,j,0]
                 end_dy = y1-pos[e,j,1]
-                if end_dx*end_dx+end_dy*end_dy < safe_distance*safe_distance:
-                    continue
-                start_dx = x0-(pos[e,j,0]-vel[e,j,0]*dt_s)
-                start_dy = y0-(pos[e,j,1]-vel[e,j,1]*dt_s)
+                start_dx = x0-x0j
+                start_dy = y0-y0j
                 ...
                 if mdx*mdx+mdy*mdy < safe_distance*safe_distance:
-                    extra_pair += 2
+                    if (end_coll_mask & (1 << i)) == 0:
+                        swept_coll_mask = swept_coll_mask | (1 << i)
+                    if battery[e,j] > 0.0 and (end_coll_mask & (1 << j)) == 0:
+                        swept_coll_mask = swept_coll_mask | (1 << j)
+        extra_pair = int(0)
+        for i in range(6):
+            if (swept_coll_mask & (1 << i)) != 0:
+                extra_pair += 1
```
- **Kiểm soát tác dụng phụ:** Số UAV bị phạt va chạm luôn thuộc `[0, 6]` (tuyến tính $O(k)$), không bao giờ phạt kép khi đầu mút đã va chạm với UAV thứ ba.
- **Non-Mocked Regression Test:** `test_x4_c04_swept_3uav_crossing_linear_not_quadratic`: 3 UAV bay cắt tâm tại $t=0.5\text{ s}$ và tách nhau $> d_{\text{safe}}$ ở $t=1.0\text{ s}$: xác nhận `violation_counts[0, 1] == 3` (`-90.0`), không phải `6` (`-180.0`).

---

#### [X4-C06] `_obstacle3_v385` chỉ bật khi `neighbor82_v377=True` (bỏ quên DSDV V365), trộn khoảng cách biên với vector tâm thiếu `(hx, hy)` và hardcode `map_size=1000.0`
- **Mức độ:** `HIGH` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `UNFIXED_IN_V386` (`W4-C04`)
- **Nguyên nhân gốc rễ:** `_obstacle3_v385` xuất `(sqrt(edge2)/map_size, (x-cx)/map_size, (y-cy)/map_size)`: trộn khoảng cách cạnh với vector tâm nên không phân biệt được `(hx, hy)` và mất hướng thoát khi UAV ở bên trong (`edge2 == 0`). Đồng thời sentinel `(1, 1, 1)` gián đoạn tại rìa FoV, `map_size = 1000.0` gắn cứng, bỏ qua cao độ `z`, và dòng `157` bỏ rơi nhánh DSDV V365 (`neighbor82_v377=False`).
- **File & dòng cần sửa:** `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:82-163`.
- **Bản vá cụ thể:**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py
@@ -88,49 +88,67 @@
         stride: int,
         radius: float,
         map_size: float,
+        roof_height_m: float,
     ):
         e,u=wp.tid()
         x=positions[e,u,0]
         y=positions[e,u,1]
+        z=positions[e,u,2]
         radius2=radius*radius
+        edge_sentinel=radius/map_size
         for k in range(MAX_RECT_V332):
-            output[e,u,3*k]=1.0
-            output[e,u,3*k+1]=1.0
-            output[e,u,3*k+2]=1.0
-        last_d2=float(-1.0)
+            output[e,u,3*k]=edge_sentinel
+            output[e,u,3*k+1]=0.0
+            output[e,u,3*k+2]=0.0
+        last_sdist=float(-1.0e20)
         last_j=int(-1)
         for k in range(MAX_RECT_V332):
-            best_d2=float(1.0e20)
+            best_sdist=float(1.0e20)
             best_j=int(-1)
-            best_edge2=float(0.0)
             best_x=float(0.0)
             best_y=float(0.0)
             for j in range(count):
+                if roof_height_m > 0.0 and z >= roof_height_m:
+                    continue
                 idx=e*stride+j if stride>0 else j
                 cx=buildings[idx,0]
                 cy=buildings[idx,1]
                 hx=buildings[idx,2]
                 hy=-buildings[idx,3]
                 nearest_x=wp.clamp(x,cx-hx,cx+hx)
                 nearest_y=wp.clamp(y,cy-hy,cy+hy)
                 edx=x-nearest_x
                 edy=y-nearest_y
                 edge2=edx*edx+edy*edy
                 if edge2<=radius2:
-                    dx=x-cx
-                    dy=y-cy
-                    eligible=edge2>last_d2 or (edge2==last_d2 and j>last_j)
-                    if eligible and (edge2<best_d2 or (edge2==best_d2 and (best_j<0 or j<best_j))):
-                        best_d2=edge2
+                    if edge2 > 0.0:
+                        sdist = wp.sqrt(edge2)
+                        vx, vy = edx, edy
+                    else:
+                        pen_x = hx - wp.abs(x - cx)
+                        pen_y = hy - wp.abs(y - cy)
+                        if pen_x <= pen_y:
+                            sdist = -pen_x
+                            vx = -pen_x if x >= cx else pen_x
+                            vy = 0.0
+                        else:
+                            sdist = -pen_y
+                            vx = 0.0
+                            vy = -pen_y if y >= cy else pen_y
+                    eligible=sdist>last_sdist or (sdist==last_sdist and j>last_j)
+                    if eligible and (sdist<best_sdist or (sdist==best_sdist and (best_j<0 or j<best_j))):
+                        best_sdist=sdist
                         best_j=j
-                        best_edge2=edge2
-                        best_x=dx
-                        best_y=dy
+                        best_x=vx
+                        best_y=vy
             if best_j<0:
                 break
-            output[e,u,3*k]=wp.sqrt(best_edge2)/map_size
+            output[e,u,3*k]=best_sdist/map_size
             output[e,u,3*k+1]=best_x/map_size
             output[e,u,3*k+2]=best_y/map_size
-            last_d2=best_d2
+            last_sdist=best_sdist
             last_j=best_j
```
Và tại `obstacle3_from_world_v332:157-161`: dùng `_obstacle3_v385` cho cả DSDV V365 và Neighbor82 (chỉ fallback `_obstacle3_v332` nếu `getattr(p, 'legacy_obstacle3_v332', False)`), truyền `float(getattr(p, 'area_size_m', 1000.0))` và `float(getattr(p, 'rect_building_height_m', 0.0))`.
- **Kiểm soát tác dụng phụ:** Bảo toàn ABI `(E, 6, 30)`, liên tục ở biên FoV, có signed distance âm + vector thoát khi ở trong tòa nhà, và phân biệt được kích thước `(hx, hy)` khác nhau.
- **Non-Mocked Regression Test:** `test_x4_c06_obstacle3_boundary_vector_3d_and_dsdv`: Kiểm tra hai tòa nhà cùng tâm `(hx=40, hy=20)` vs `(hx=40, hy=70)` tại `z=50m`: quan sát khác nhau, `output[0] < 0` bên trong; ở `z=100m > 75m` không báo va chạm; `neighbor82_v377=False` cho kết quả đồng nhất.

---

#### [X4-C07] `mission_v288.py` vẫn unlatch `above[e,c]`, cho phép reward-farming `+10.0` vô hạn dưới nhiễu dù V386 đã vá `/256.0` UQ8.8
- **Mức độ:** `HIGH` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `PARTIAL_FIX_V386` (`W4-C03`)
- **Nguyên nhân gốc rễ:** `mission_v288.py:82` ghi `above[e,c] = wp.uint8(1) if currently_above else wp.uint8(0)`. Khi bằng chứng âm tính làm $m(F)$ tụt nhẹ xuống dưới `threshold` rồi tăng lại, `crossings[e, c] = 1` lặp lại vô hạn trên cùng một ô mục tiêu.
- **File & dòng cần sửa:** `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:79-82` (đồng thời gộp sửa AoI decay của `X4-C20`).
- **Bản vá cụ thể:**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
@@ -78,6 +78,6 @@
         currently_above=ds[0]>=threshold
         if currently_above and above[e,c]==wp.uint8(0):
             crossings[e,c]=wp.uint8(1)
-        above[e,c]=wp.uint8(1) if currently_above else wp.uint8(0)
+            above[e,c]=wp.uint8(1)
```
- **Kiểm soát tác dụng phụ:** Chốt `above[e, c]` đơn điệu `0 -> 1` suốt 1 episode và chỉ reset về `0` qua `_clear_zhang_reward_v288` khi sang episode mới.
- **Non-Mocked Regression Test:** `test_x4_c07_discovery_latch_fires_at_most_once_per_cell`: Mô phỏng chuỗi `ds[0] = 0.96 -> 0.82 -> 0.96` trên ô `c=0`: xác nhận `v288_discoveries` chỉ tăng đúng `1` lần (`+10.0`), không bao giờ cộng lần 2.

---

#### [X4-C10] Bất nhất quán Kahan `battery_comp` với `actual[e,u]` và phép kẹp `np.maximum(0., prop)` có thể gây crash `RuntimeError` hoặc lệch bảo toàn
- **Mức độ:** `HIGH` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `NEW_IN_V386` (`W4-C02`)
- **Nguyên nhân gốc rễ:** `radio_energy_v383.py:49` ghi `actual[e,u] = wp.min(battery[e,u], joules)` **trước** khi cộng bù `comp[e,u]` tại dòng `55-58`. Do đó `battery_pre - battery_post` lệch khỏi `actual[e,u]` đúng bằng `comp[e,u]` (lên tới `±0.0078 J` tại `220 kJ` FP32). Sau đó `one_hop_energy_ledger_v386.py:46-50` tính `prop = drain - radio - retired`, ném `RuntimeError` nếu `prop < -2e-3` hoặc âm thầm kẹp `np.maximum(0., prop)`.
- **File & dòng cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:49-61`
  - `scripts/gpu/one_hop_energy_ledger_v386.py:45-50`
- **Bản vá cụ thể:** Trong `radio_energy_v383.py`, thực hiện phép trừ Kahan **trước**, đo chính xác `bat_before = battery[e, u]`, gọi `_kahan_debit_battery_v386(...)`, và gán `actual[e, u] = bat_before - battery[e, u]` (nếu `actual == 0` khi `joules > 0` và `bat_before > 0` thì bảo đảm phần dư cộng dồn không làm `drain` lệch `actual`). Nhờ đó `drain_radio == actual[e, u]` **chính xác từng bit FP32**, triệt tiêu hoàn toàn sai số `comp[e, u]` giữa `drain` và `actual`.
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
@@ -46,16 +46,11 @@
     if joules<0.0:
         net.overflow[e]=wp.uint8(1)
         return
-    actual[e,u]=wp.min(battery[e,u],joules)
+    bat_before = battery[e, u]
+    y=-joules-comp[e,u]
+    value=bat_before+y
+    comp[e,u]=(value-bat_before)-y
+    battery[e,u]=wp.max(0.0,value)
+    if battery[e,u]<=0.0:
+        battery[e,u]=0.0
+        comp[e,u]=0.0
+        net.radio_alive[e,u]=wp.uint8(0)
+    actual[e,u] = wp.max(0.0, bat_before - battery[e,u])
     if dims.radio_listen_energy!=0:
         funded_fraction=actual[e,u]/joules if joules>0.0 else 0.0
         net.radio_listen_energy_j[e,u]=listen_j*funded_fraction
-    y=-joules-comp[e,u]
-    value=battery[e,u]+y
-    comp[e,u]=(value-battery[e,u])-y
-    battery[e,u]=wp.max(0.0,value)
-    if battery[e,u]<=0.0:
-        comp[e,u]=0.0
-        net.radio_alive[e,u]=wp.uint8(0)
```
Và tại `one_hop_energy_ledger_v386.py:46-50`: bỏ kẹp im lặng `np.maximum(0., prop)`, giữ kiểm tra chặt `prop < -1e-5` (lưu ý nếu `comp` từng âm nhẹ khiến `bat_before - battery < 0` ở sub-ULP thì `actual` đã khớp `bat_before - battery`, còn tổng `drain` luôn khớp `radio + flight + retired` tới `1e-5`).
- **Kiểm soát tác dụng phụ:** Triệt tiêu hoàn toàn độ lệch Kahan `±0.0078 J` tại `220 kJ` FP32 giữa `actual` và `drain`.
- **Non-Mocked Regression Test:** `test_x4_c10_kahan_comp_matches_actual_debit_at_220kj`: Khởi tạo `battery = 220_000.0 J`, `comp = -0.0078 J`, chạy `debit_actual_radio_v383` với `joules = 0.001 J` và không chạy đẩy: xác nhận `actual[0, 0] == battery_pre - battery_post` chính xác tuyệt đối (`< 1e-6 J`) và `decompose_step_energy_v386` cho `flight_j == 0.0` không crash.

---

#### [X4-C15] Shield V80/V96 hardcode `[10, 990]` và `dt=1.0`; `_move_v80_open` thoát sớm khi `phys_fail != 0` không hoàn năng lượng radio đã trừ
- **Mức độ:** `HIGH` | **Reachability:** `LEGACY` | **Trạng thái V386:** `UNFIXED_IN_V386` (`W4-C17`)
- **Nguyên nhân gốc rễ:** `mission_v80.py:304` gọi `debit_actual_radio_v383` trước `_move_v80_open` (`:332`). Khi `_move_v80_open` gặp `phys_fail != 0` (`mission_v80_shield.py:440-443`), kernel `return` sớm mà không hoàn lại năng lượng radio đã trừ và giữ nguyên `vel` cũ. Ngoài ra `mission_v79_kernels.py:66-76` và `mission_v96_backup.py:103,169-170` gắn cứng `[10, 990]` và `dt=1.0`.
- **File & dòng cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:302-340`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:440-443`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:62-126` & `mission_v96_backup.py:103,169-170`
- **Bản vá cụ thể:** Trong `mission_v80.py` khi `not p.zhang_reward_no_shield`, chạy `_move_v80_open` (trên `battery_pre_radio`) hoặc khi `phys_fail != 0` trong `_move_v80_open` đặt `vel = 0` và hoàn tác `battery, battery_comp, step_radio_energy_j` về `battery_pre_radio` (tính nguyên tử 1 bước). Tham số hóa `dt_s, map_size, margin` trong `_safe_xy_v79`, `_pair_safe_v79`, và `mission_v96_backup.py`.
- **Kiểm soát tác dụng phụ:** Đảm bảo world thất bại (`phys_fail != 0`) không bị hụt pin oan; giảm `mission_v80_shield.py` và `mission_v79_kernels.py` xuống `<= 500 LOC`.
- **Non-Mocked Regression Test:** `test_x4_c15_shield_phys_fail_rolls_back_radio_debit`: Dựng world shield V80, cho 2 UAV quá gần không kịp phanh (`phys_fail = 1`) sau khi có lưu lượng TX: xác nhận `failed[0] == 1`, `battery` bằng nguyên `battery_pre_step`, `step_radio_energy_j == 0.0`, và `velocities == 0.0`.

---

#### [X4-C18] Thiếu xóa `battery_comp[e, u] = 0.0` khi kẹp pin về `0.0` trong cả 3 kernel lực đẩy và `radio_listen_v345.py`
- **Mức độ:** `HIGH` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `UNFIXED_IN_V386` (`W4-C11`)
- **Nguyên nhân gốc rễ:** `zhang_no_shield_v284.py:45-50`, `mission_v80_shield.py:470-475`, `mission_v79_kernels.py:229-234`, `radio_listen_v345.py:29-34` không đặt `battery_comp[e, u] = 0.0` khi `battery[e, u] <= 0.0`.
- **File & dòng cần sửa:** Thay toàn bộ 4 khối Kahan trên bằng lời gọi `_kahan_debit_battery_v386(...)` trong `energy_kahan_v386.py`.
- **Bản vá cụ thể:**
```python
# research/zhang_xue/src/zhang_xue/gpu/kernels/energy_kahan_v386.py
@wp.func
def _kahan_debit_battery_v386(
    battery: wp.array2d(dtype=wp.float32), comp: wp.array2d(dtype=wp.float32),
    radio_alive: wp.array2d(dtype=wp.uint8), e: int, u: int, joules: float,
) -> float:
    if battery[e, u] <= 0.0:
        battery[e, u] = 0.0
        comp[e, u] = 0.0
        radio_alive[e, u] = wp.uint8(0)
        return 0.0
    bat0 = battery[e, u]
    debit = wp.max(0.0, joules)
    y = -debit - comp[e, u]
    t = bat0 + y
    comp[e, u] = (t - bat0) - y
    battery[e, u] = wp.max(0.0, t)
    if battery[e, u] <= 0.0:
        battery[e, u] = 0.0
        comp[e, u] = 0.0
        radio_alive[e, u] = wp.uint8(0)
    return wp.max(0.0, bat0 - battery[e, u])
```
- **Kiểm soát tác dụng phụ:** Rút gọn `mission_v80_shield.py` và `mission_v79_kernels.py` về `<= 500 LOC`, đảm bảo bất biến `battery == 0.0 => battery_comp == 0.0` trên toàn hệ thống.
- **Non-Mocked Regression Test:** `test_x4_c18_zero_battery_always_zeros_kahan_comp`: Chạy case `b0 = 199.44199`, `step_j = 788.49054` qua cả 4 kernel: xác nhận `battery == 0.0` và `battery_comp == 0.0` (không còn `-6.10e-5`).

---

### WAVE 2 — `MEDIUM` (7 LỖI)

#### [X4-C08] Moving PHY V330 (`_network_moving_phy_v330`) dừng ở `fraction=0.99`, tiếp tục biến đổi snapshot PHY/HELLO sau overflow giữa tick và bỏ qua `_update_phy`
- **Mức độ:** `MEDIUM` | **Reachability:** `SHARED_CORE` | **Trạng thái V386:** `UNFIXED_IN_V386` (`W4-C07`)
- **Nguyên nhân gốc rễ:** Vòng lặp `range(100)` trong `mission_v80.py:177-207` chỉ chạy `fraction = 0.00..0.99`, không cập nhật vị trí cuối bước `1.00`; không gọi `reject_mac_overflow_v248` trong mỗi slice nên `overflow` giữa tick vẫn ghi đè `s.gain` và `hello_offer_pose` ở các slice sau.
- **File & dòng cần sửa:** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:170-208`.
- **Bản vá cụ thể:** Thêm `reject_mac_overflow_v248` vào cuối mỗi slice trong vòng lặp `range(100)`, và sau vòng lặp chạy 1 lượt đồng bộ cuối bước tại `fraction = 1.0` (`predict_rf_pose_v330`, `compute_channel_gain_v67_unfailed`, `apply_source_snapshot_policy_v330`) cho các world chưa bị chặn.
- **Kiểm soát tác dụng phụ:** Không tác động đường chạy tĩnh (`source_dynamic_phy_v330=False`); giữ `mission_v80.py` `<= 435 LOC`.
- **Non-Mocked Regression Test:** `test_x4_c08_v330_reaches_fraction_1_and_halts_on_overflow`: Chạy V330 với `v = 40 m/s` kiểm tra `rf_positions == positions` (`< 1e-5 m`), và ép `max_events=5` kiểm tra trạng thái snapshot đóng băng ngay sau lát overflow.

#### [X4-C09] `roof_diffraction_v250.py` trả `0.00 dB` khi liên kết nằm trong tòa nhà và dùng khoảng cách ngang 2D thay cho 3D slant ITU-R P.526-16
- **Mức độ:** `MEDIUM` | **Reachability:** `SHARED_CORE` | **Trạng thái V386:** `PARTIAL_FIX_V386` (`W4-C08`)
- **Nguyên nhân gốc rễ:** Điều kiện `0.0 < t < 1.0` bỏ qua trường hợp `t0 <= 0 and t1 >= 1` (cả hai đầu nằm trong tòa nhà, trả `0.00 dB`), và dùng `d2d = hypot(dx, dy)` thay cho `d3d = sqrt(dx^2 + dy^2 + dz^2)` cùng `h_perp = (roof - z - t*dz) * (d2d / d3d)` theo ITU-R P.526-16 §4.1.
- **File & dòng cần sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py:23-91` và `phy_v67.py:211` (truyền `dist` 3D hoặc tính trong `_roof_loss_rect_v250`).
- **Bản vá cụ thể:**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py
@@ -12,6 +12,7 @@
 WAVELENGTH_M = 299_792_458.0 / 2.4e9
+INDOOR_BLOCKAGE_DB = 60.0
@@ -28,9 +29,11 @@
     x,y,z = map(float,p0)
     dx,dy,dz = (float(p1[i])-q for i,q in enumerate((x,y,z)))
-    dist=math.hypot(dx,dy)
-    if dist<=1e-6:
+    d2d=math.hypot(dx,dy)
+    d3d=math.sqrt(dx*dx+dy*dy+dz*dz)
+    if d3d<=1e-6:
         return 0.0
+    cos_theta=d2d/d3d
@@ -42,9 +45,12 @@
     if min(1.0,t1)-max(0.0,t0)<=1e-6:
         return 0.0
+    if t0 <= 0.0 and t1 >= 1.0:
+        return INDOOR_BLOCKAGE_DB if min(z, z + dz) < roof else 0.0
     out=0.0
     for t in (t0,t1):
         if 0.0<t<1.0:
-            d1,d2=max(0.01,dist*t),max(0.01,dist*(1.0-t))
-            v=(roof-z-t*dz)*math.sqrt(2.0*(d1+d2)/(WAVELENGTH_M*d1*d2))
+            d1,d2=max(0.01,d3d*t),max(0.01,d3d*(1.0-t))
+            v=(roof-z-t*dz)*cos_theta*math.sqrt(2.0*(d1+d2)/(WAVELENGTH_M*d1*d2))
             out=max(out,knife_edge_db(v))
     return out
```
Áp dụng tương ứng 1-1 vào `_roof_edge_v250` và `_roof_loss_rect_v250` trong Warp.
- **Non-Mocked Regression Test:** `test_x4_c09_roof_3d_slant_and_indoor_blockage`: Kiểm tra liên kết nội thất trả `60.0 dB` và liên kết nghiêng $45^\circ$ khớp công thức 3D ITU-R P.526-16 với sai số CPU/GPU `< 1e-4 dB`.

#### [X4-C11] `active_uav_seconds` đếm cả UAV đã preflight-retire; `energy_flight_j` gộp avionics 15 W và thiếu thành phần `E_sense`
- **Mức độ:** `MEDIUM` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `NEW_IN_V386` (`W4-C02`)
- **Nguyên nhân gốc rễ:** `train_one_hop_power_v365.py:307` đếm `(battery_pre > 0).sum()` thay vì loại trừ UAV bị `preflight_retire_v383 != 0`; và `zhang_no_shield_v284.py:44` gộp `15.0 * dt_s` vào phần dư `flight_j` mà không tách riêng `E_sense` (`energy_avionics_sense_j`).
- **File & dòng cần sửa:** `scripts/gpu/train_one_hop_power_v365.py:302-307`, `scripts/gpu/one_hop_energy_ledger_v386.py:49-53`.
- **Bản vá cụ thể:** Trong `train_one_hop_power_v365.py:307`: trừ `preflight_retire_v383`:
  `active_motion = (battery_pre > 0) & (world.buffers['preflight_retire_v383'].numpy() == 0)` và `sum_fields['active_uav_seconds'] += int(active_motion.sum())`.
  Trong `decompose_step_energy_v386`: tính thêm `avionics_sense_j = float((active_motion_funded_frac * 15.0 * world.params.dt_s).sum())` và trả về khóa `avionics_sense_j` + `propulsion_only_j = max(0., prop - avionics_sense_j)` (giữ nguyên `flight_j = propulsion_only_j + avionics_sense_j` để không phá ABI).
- **Non-Mocked Regression Test:** `test_x4_c11_active_seconds_excludes_preflight_retired_and_splits_avionics`: UAV 0 có `battery_pre = 100 J < reserve_j` bị retire ở preflight: xác nhận `active_uav_seconds` không đếm UAV 0 và `propulsion_only_j + avionics_sense_j == flight_j`.

#### [X4-C12] `_source_overlap_energy_v384` dùng `wp.max(p_ch1, p_ch6, p_ch11)` trên đa kênh (giả định 3 bộ thu song song)
- **Mức độ:** `MEDIUM` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `UNFIXED_IN_V386` (`W4-C12`)
- **Nguyên nhân gốc rễ:** Một bộ thu vô tuyến đơn chỉ nghe 1 kênh `rx_ch = int(s.dsdv_purge_due[e, rx + 2 * n])`; dùng `wp.max(p_ch1, wp.max(p_ch6, p_ch11))` khi `source_multichannel != 0` cộng dồn bận RX từ 2 kênh khác không điều hưởng (phóng đại tới $3\times$).
- **File & dòng cần sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:96-102` và `scripts/gpu/train_joint_radio_v345.py:273` (cập nhật chuỗi `caveat`).
- **Bản vá cụ thể:** Khi `dims.source_multichannel != 0`, chọn đúng công suất trên kênh đang nghe `rx_ch`: `busy_rf_w = p_ch1 if rx_ch == SOURCE_CH_0 else (p_ch6 if rx_ch == SOURCE_CH_1 else p_ch11)`.
- **Non-Mocked Regression Test:** `test_x4_c12_multichannel_ignores_unwatched_channels`: Nút `rx=0` ở kênh 1, phát mạnh trên kênh 6 và 11 $\rightarrow$ `rx_decoded_airtime_us[0, 0] == 0`.

#### [X4-C13] `debit_actual_radio_v383` trộn `pa_dc_w` (`params.tx_power_w`) với `net.tx_power_current[e]`; `_frame_radio_energy_j_per_world` hardcode `1.0 W` DC và thiếu ACK
- **Mức độ:** `MEDIUM` | **Reachability:** `SHARED_CORE` | **Trạng thái V386:** `UNFIXED_IN_V386` (`W4-C16`)
- **Nguyên nhân gốc rễ:** `radio_energy_v383.py:32` dùng `pa_dc_w` cache tĩnh trong khi dòng `37` dùng `net.tx_power_current[e]` động; `train_joint_radio_v345.py:66` tính `us * 1e-6` (hardcode `1.0 W`) và thiếu phần bù ACK.
- **File & dòng cần sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:32` (`live_pa_dc_w = 0.5 + wp.max(0.0, net.tx_power_current[e]) * 5.0`) và `scripts/gpu/train_joint_radio_v345.py:58-69` (đọc thẳng `world.buffers['step_radio_energy_j']` khi `world._actual_radio_v383` bật).
- **Non-Mocked Regression Test:** `test_x4_c13_dynamic_tx_power_and_v345_ack_accounting`: Đặt `net.tx_power_current[0] = 0.5`, `ack_tx_power_w = 0.1`, `pa_dc_w = 1.0`: `joules > 0`, không `overflow`; và `_frame_radio_energy_j_per_world` khớp `step_radio_energy_j.sum(-1)`.

#### [X4-C14] `_zhang_penalty_v284` và `_extra_swept_penalty_v306` hardcode biên AoI `[0, 1000]` và bỏ qua cao độ 3D `z` của tòa nhà
- **Mức độ:** `MEDIUM` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `UNFIXED_IN_V386` (`W4-C15`)
- **Nguyên nhân gốc rễ:** Gắn cứng `1000.0` và kiểm tra va chạm tòa nhà 2D bỏ qua `pos[e, i, 2] >= roof_height_m`.
- **File & dòng cần sửa:** `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:53-97,120-182`, `mission_v80.py:383-396`, `mission_v79_kernels.py:254`.
- **Bản vá cụ thể:** Truyền `map_size = float(p.area_size_m)` và `roof_height_m = float(p.rect_building_height_m)` (hoặc `0.0` nếu chế độ cột NFZ vô hạn); bỏ qua tòa nhà khi `roof_height_m > 0.0 and pos[e, i, 2] >= roof_height_m`.
- **Non-Mocked Regression Test:** `test_x4_c14_uav_above_75m_roof_not_penalized`: UAV bay qua tâm tòa nhà `75 m` ở cao độ `z = 100 m` nhận `0` phạt; ở `z = 50 m` nhận `-30.0`.

#### [X4-C19] 4 buffer mới V383/V384 không được xóa trong `_reset_with_device_mask`
- **Mức độ:** `MEDIUM` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `UNFIXED_IN_V386` (`W4-C14`)
- **Nguyên nhân gốc rễ:** `mission_v80.py:150-154` tạo `battery_pre_motion_v384`, `step_radio_energy_j`, `preflight_retire_v383`, `step_retired_writeoff_j`, nhưng `_reset_with_device_mask` ở `mission_v79.py:241-254` không xóa 4 buffer này theo `done_wp`.
- **File & dòng cần sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/diagnostic_reset_v383.py` (thêm `clear_v383_energy_buffers_v386`) và override `_reset_with_device_mask` trong `mission_v80.py`.
- **Non-Mocked Regression Test:** `test_x4_c19_selective_reset_clears_all_v383_buffers`: Ghi giá trị rác vào 4 buffer ở world 0 và 1, reset mỗi world 0 $\rightarrow$ world 0 về `0`, world 1 giữ nguyên.

---

### WAVE 3 — `LOW` / LEGACY (3 LỖI)

#### [X4-C16] Các kernel năng lượng và nghỉ hưu legacy không được đồng bộ vá pro-rata và Writeoff theo V383–V386
- **Mức độ:** `LOW` | **Reachability:** `LEGACY` | **Trạng thái V386:** `UNFIXED_IN_V386` (`W4-C18`)
- **File & dòng cần sửa:** `radio_listen_v345.py:27-34`, `mission_energy_v252.py:25-33`, `hello_power_v337.py:29-33`, `data_power_v343.py:23-27`, `ack_power_v373.py:34-38`.
- **Bản vá cụ thể:** Trong `radio_listen_v345.py`: tính `actual = _kahan_debit_battery_v386(...)` rồi đặt `net.radio_listen_energy_j[e, u] = listen_j * (actual / joules) if joules > 0.0 else 0.0`. Trong `hello_power_v337`, `data_power_v343`, `ack_power_v373`: thêm guard `if battery[e, u] <= 0.0 or net.radio_alive[e, u] == 0: comp[e, u] = 0.0; return` và chặn cộng vượt `e_max_j`. Trong `mission_energy_v252.py`: nhận thêm mảng `writeoff` tùy chọn và đồng bộ `net.radio_alive = 0`.
- **Non-Mocked Regression Test:** `test_x4_c16_legacy_radio_listen_pro_rata_and_no_resurrection`: `battery=0.05`, `listen_j=0.20` qua `apply_radio_listen_energy_v345` $\rightarrow$ `radio_listen_energy_j == 0.05`.

#### [X4-C17] `third_party/UavNetSim/energy/energy_model.py` không trừ năng lượng bay và `test()` crash `TypeError`
- **Mức độ:** `LOW` | **Reachability:** `LEGACY` | **Trạng thái V386:** `UNFIXED_IN_V386` (`W4-C19`)
- **File & dòng cần sửa:** `third_party/UavNetSim/energy/energy_model.py:52-91`.
- **Bản vá cụ thể:** Tách `power_breakdown(self, speed) -> (p, p_blade, p_induced, p_para)` (dùng nghịch đảo `1.0 / (math.hypot(1.0, x) + x)` cho `induced`), giữ `power_consumption(speed)` trả về `float`, cập nhật `test()` gọi `power_breakdown(speed)`, và trong `energy_monitor()` trừ `self.power_consumption(speed) * 0.1` khỏi `self.my_drone.residual_energy`.
- **Non-Mocked Regression Test:** `test_x4_c17_uavnetsim_energy_model_drains_simpy`: Chạy SimPy `1.0 s` ở `speed = 10 m/s`, xác nhận `residual_energy` giảm đúng `1.0 * power_consumption(10.0)` và `power_breakdown(10.0)` trả về 4 phần tử hợp lệ.

#### [X4-C20] Các lỗi nhánh Legacy còn tồn đọng: `_move_v79` thiếu `* dt_s`, `_v232_unit_counter` XOR aliasing, `mission_v288.py` thiếu AoI decay khi `ds_aoi_eta > 0`
- **Mức độ:** `LOW` | **Reachability:** `LEGACY` | **Trạng thái V386:** `UNFIXED_IN_V386` (`W4-C17` / `W4-C18`)
- **File & dòng cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:228`: nhân `* dt_s` vào `(p_blade + p_ind + p_par + 15.0) * dt_s`.
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/random_scene_v230.py:12-21`: chuyển `_v232_unit_counter` gọi thẳng `_v240_unit_counter(e, ep, drone, 0, trial, seed_value, axis)` (SplitMix64 64-bit, hết XOR aliasing).
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:56-68`: truyền thêm `ep_step` và `eta = ds_aoi_eta`; khi `static_raw_count == 0` nhân thêm `wp.exp(-eta * float(wp.max(0, int(ep_step[e]) - net.ledger_gen[e, holder, u, c])))`.
- **Non-Mocked Regression Test:** `test_x4_c20_legacy_dt_splitmix64_and_aoi_decay`: Kiểm tra `_move_v79` ở `dt_s = 0.5 s` trừ nửa năng lượng `dt_s = 1.0 s`; `(seed=0, e=1) != (seed=1, e=0)` ở `_v232_unit_counter`; và `mission_v288` suy giảm niềm tin theo `exp(-eta * age)`.

---

## PHẦN II: THIẾT KẾ NGHIÊN CỨU & CÔNG TẮC ABLATION (`RESEARCH_DESIGN` — 2 MỤC)

Hai mục này được Trọng tài phân loại là **`RESEARCH_DESIGN`** vì bắt nguồn từ giả định mô hình hóa của các bài báo tham chiếu (Zhang et al. 2024 vs. Zeng et al. 2019). Thay vì vá ép làm mất khả năng tái lập các bảng kết quả baseline cũ, ta thiết kế **công tắc cấu hình tường minh có kiểm soát** để tách bạch rạch ròi từng chế độ thực nghiệm:

### [X4-C21] Hợp nhất niềm tin toàn cục tức thời (Global Oracle Team-Belief) trong `mission_v288.py` bỏ qua mạng 802.11
- **Mức độ:** `CRITICAL` | **Bug_Class:** `RESEARCH_DESIGN` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `UNFIXED_IN_V386` (`W4-C09`)
- **Phân tích thiết kế:**
  - Chế độ hiện tại (`mission_v288.py:64-75`) đọc `net.ledger_*[e, u, u, c]` là cài đặt trung thực của Zhang et al. (2024) Eq. (16)–(17), (27)–(28) (giả định chia sẻ niềm tin tức thời không mất gói) — đóng vai trò **Oracle Upper Bound** về trinh sát.
  - Tuy nhiên, khi huấn luyện điều khiển công suất vô tuyến (`train_one_hop_power_v365.py`), nếu `mission` reward không đi qua mạng thì ngay cả đội im lặng (`GCS PDR = 0%`) vẫn nhận đủ `+10.0` thưởng khám phá.
- **Kiến trúc công tắc có kiểm soát:**
  1. Thêm trường tường minh vào `GPUWorldV80Params` (`mission_v80.py`):
     `v288_belief_source: str = "gcs_delivered"` (chấp nhận `"gcs_delivered"` hoặc `"oracle_team"`, validate chặt).
     - Trong `make_radio_energy_world_v345` / `OneHopWorldV365` (các thí nghiệm truyền thông–trinh sát liên kết): mặc định `"gcs_delivered"` (`holder = 6`, chỉ tính bằng chứng thực sự đã truyền qua CSMA/CA tới GCS).
     - Trong các thí nghiệm tái lập Zhang-2024 thuần túy (Oracle Upper Bound): đặt tường minh `v288_belief_source="oracle_team"` (`holder = u`) và ghi nhận rõ trong metadata kết quả (`"belief_reward_mode": "oracle_team_upper_bound"` vs `"gcs_delivered_networked"`).
  2. Trong `_compute_zhang_reward_v288`:
```python
holder = 6 if use_gcs_belief != 0 else u
gen = net.ledger_gen[e, holder, u, c]
```
- **Non-Mocked Regression Test:** `test_x4_c21_belief_source_switch_gcs_vs_oracle`: Với đội UAV im lặng (`discrete = 0`), chạy cùng kịch bản: `v288_belief_source="gcs_delivered"` cho `v288_cognitive_bonus == 0.0` và `v288_discovery_bonus == 0.0`; chuyển sang `"oracle_team"` cho thưởng dương tương ứng cận trên Zhang-2024.

---

### [X4-C05] Toàn bộ kernel lực đẩy GPU và `steady_full_step_reserve_j` bỏ qua công suất gia tốc/nghiêng lực đẩy Zeng (2019)
- **Mức độ:** `HIGH` | **Bug_Class:** `RESEARCH_DESIGN` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `UNFIXED_IN_V386` (`W4-C13`)
- **Phân tích thiết kế:**
  - Mô hình bay ngang ổn định Eq. (12) của Zeng (2019) (`enable_accel_energy=False`) là chuẩn mặc định của Zhang (2024) và các thí nghiệm so sánh công bằng với baseline trước V385.
  - Tuy nhiên, khi bật `v_max = 40 m/s, a_max = 8 m/s²`, bỏ qua số hạng nghiêng lực đẩy $\kappa = \sqrt{1 + (a/g)^2}$ và động năng $\Delta KE / (\eta_{\text{prop}}\Delta t)$ (Zeng 2019 Appendix A Eq. 69) đánh giá thấp tới `+94.1%` công suất tức thời.
- **Kiến trúc công tắc có kiểm soát:**
  1. Đồng bộ hóa GPU với `rotary_energy.py:56-81` thông qua `_zeng_propulsion_power_gpu_v386(vx0, vy0, vx1, vy1, dt_s, enable_accel)` trong `energy_kahan_v386.py`, điều khiển bởi cờ cấu hình `params.enable_accel_energy: bool` (đã có sẵn trên schema tham số).
  2. Cập nhật `steady_full_step_reserve_j` (`rotary_energy.py:45-53`) nhận thêm `a_max_mps2` và `enable_accel_energy`: khi `enable_accel_energy=True`, cộng thêm $P_{i}\kappa_{\max}^{3/2}$ và $\Delta KE_{\max}/(\eta_{\text{prop}}\Delta t)$ để preflight vẫn là cận trên an toàn.
  3. Giữ `enable_accel_energy: false` cho các YAML tái lập bảng baseline cũ, và cung cấp profile/YAML ablation `enable_accel_energy: true` cho thí nghiệm động học gia tốc đầy đủ (kiểm chứng CPU–GPU parity `< 1e-4 W`).
- **Non-Mocked Regression Test:** `test_x4_c05_enable_accel_energy_gpu_cpu_parity`: So sánh 1 bước tăng tốc `(32, 0) -> (40, 0) m/s` (`dt=1.0 s`): khi `enable_accel_energy=False`, GPU trừ `721.94 J`; khi `enable_accel_energy=True`, GPU trừ `1387.02 J` khớp `zeng_propulsion_power_with_accel_w([32,0],[40,0],1.0) + 15.0` trong `0.1 J` và `full_step_reserve_j >= step_j`.

---

## BỘ KIỂM THỬ HỒI QUY THỰC CHẤT (`tests/test_v386_x4_invariants.py`)
Tất cả 21 bài test nêu trên chạy trực tiếp trên `WarpParallelMissionV80`, `OneHopWorldV365`, `RadioListenWorldV345`, `roof_diffraction_v250` và `UavNetSim.EnergyModel` (không dùng `unittest.mock`), kiểm tra đồng thời các bất biến cứng sau bản vá:
1. `|drain_j - (flight_j + radio_actual_j + retired_j)| <= 1e-4 J` ở mọi trạng thái pin (`220 kJ` FP32, giữa pha MAC, và tại bước cạn pin).
2. `tx_union_airtime_us + listen_us == dt_us` trong Mode-2 dù có ACK sidecar chồng lấp; `funded_idle_baseline <= listen_j * (idle_nom / listen_nom)`.
3. `battery == 0.0 => battery_comp == 0.0` và `radio_alive == 0` trên 100% kernel lực đẩy và radio.
4. `<= 500 LOC/file` trên toàn bộ file trong `research/zhang_xue/` và `scripts/gpu/` được chỉnh sửa.
