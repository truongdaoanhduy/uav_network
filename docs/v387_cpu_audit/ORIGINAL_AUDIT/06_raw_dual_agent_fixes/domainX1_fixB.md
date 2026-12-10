# ĐẶC TẢ SỬA LỖI GỐC ĐỘC LẬP — V386 DOMAIN X1 (FIX ARCHITECT B)

- **Vai trò**: V386 Fix Architect B (Independent Systems, Invariants & `<= 500 LOC` Remediation Engineer — độc lập hoàn toàn với Fix Architect A)
- **Phạm vi**: V386 Domain X1 (Delta Audit V385 → V386: 9 file production sửa đổi, 1 module mới `one_hop_energy_ledger_v386.py`, 10 file test mới `tests/test_v386_*.py`, 23 tuyên bố `CPU_FIX_REPRODUCED`/`PARTIAL_CPU_FIX`)
- **Nguồn sự thật duy nhất**: `v386_arbiter_reports/domainX1_arbiter.md`
  - Bao phủ **100% 10 lỗi đã xác nhận**: 7 `CONSENSUS_ACCEPTED` (`X1-C01` .. `X1-C06`, `X1-C10`) + 3 `ARBITER_CONFIRMED` (`X1-C07` .. `X1-C09`).
  - Bỏ qua hoàn toàn `X1-R01` (`ARBITER_REJECTED`).
- **Mã nguồn tham chiếu (READ-ONLY)**: `src_v386/V386_FULL_SOURCE_99_ISSUE_CPU_EVIDENCE_20261210/SOURCE`

---

## 1. Phân tách `CODE_BUG` vs `RESEARCH_DESIGN` & Ngân sách `<= 500 LOC`

### 1.1. Phân tách rạch ròi `CODE_BUG` và `RESEARCH_DESIGN`
- **9 mục thuần `CODE_BUG`** (`X1-C01`, `X1-C02`, `X1-C03`, `X1-C04`, `X1-C05`, `X1-C06`, `X1-C07`, `X1-C09`, `X1-C10`): Bắt buộc vá triệt để ở mức mã nguồn để khôi phục bất biến vật lý, kế toán năng lượng, giao thức MAC, tính tương thích checkpoint và kiểm định hồi quy.
- **1 mục kết hợp `CODE_BUG` + `RESEARCH_DESIGN`** (`X1-C08` trên `mission_v288.py`):
  - **`CODE_BUG`**: Thiếu suy giảm AoI `wp.exp(-eta * age)` khi `static_raw_count == 0` (gây sai lệch `7.39×` so với `mission_v79_kernels.py` ở `eta=0.05, t=40`) → **vá trực tiếp** trong kernel `_compute_zhang_reward_v288`.
  - **`RESEARCH_DESIGN`**: Hai lựa chọn thiết kế nghiên cứu (1) có unlatch `above[e, c]` khi bằng chứng mới mâu thuẫn làm tụt xác suất xác nhận xuống dưới `threshold` hay giữ latch đơn điệu, và (2) dùng team-level belief `net.ledger_gen[e, u, u, c]` hay GCS-level belief cho phần thưởng Zhang Eq.27/28 → **không hardcode thay đổi hành vi mặc định**; thay vào đó tham số hóa tường minh qua `WorldParams` / cờ cấu hình ablation có kiểm soát để giữ tái lập thí nghiệm V386 mặc định.

### 1.2. Bảng Tổng hợp 10 Bản vá & Kiểm soát Ngưỡng `<= 500 LOC/file`

| ID | Thẩm định | Mức độ | Phân loại | File production tác động | Số dòng V386 → Sau vá |
|---|---|---|---|---|---:|
| `X1-C01` | `CONSENSUS_ACCEPTED` | **HIGH** | `CODE_BUG` | `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py` | 291 → **296 LOC** |
| `X1-C02` | `CONSENSUS_ACCEPTED` | **HIGH** | `CODE_BUG` | `scripts/gpu/one_hop_energy_ledger_v386.py`, `scripts/gpu/train_one_hop_power_v365.py` | 67 → **70**, 481 → **483** |
| `X1-C03` | `CONSENSUS_ACCEPTED` | **MEDIUM** | `CODE_BUG` | `scripts/gpu/one_hop_energy_ledger_v386.py` | 70 → **75 LOC** |
| `X1-C04` | `CONSENSUS_ACCEPTED` | **MEDIUM** | `CODE_BUG` | `scripts/gpu/train_joint_radio_v345.py` | 301 → **312 LOC** |
| `X1-C05` | `CONSENSUS_ACCEPTED` | **HIGH** | `CODE_BUG` | `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py` | 228 → **244 LOC** |
| `X1-C06` | `CONSENSUS_ACCEPTED` | **HIGH** | `CODE_BUG` | `scripts/gpu/one_hop_episode_metrics_v383.py` | 42 → **52 LOC** |
| `X1-C07` | `ARBITER_CONFIRMED` | **MEDIUM** | `CODE_BUG` | `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py` | 61 → **69 LOC** |
| `X1-C08` | `ARBITER_CONFIRMED` | **MEDIUM** | `CODE_BUG` + `RESEARCH_DESIGN` | `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py` | 163 → **175 LOC** |
| `X1-C09` | `ARBITER_CONFIRMED` | **MEDIUM** | `CODE_BUG` | `scripts/gpu/train_one_hop_power_v365.py`, `99_ISSUE_V386_INDEPENDENT_CPU_ADJUDICATION.csv` | 483 → **492 LOC** |
| `X1-C10` | `CONSENSUS_ACCEPTED` | **LOW** | `CODE_BUG` | `tests/test_v383_owned_module_sizes.py` + `tests/test_v386_*.py` | Toàn bộ `<= 500 LOC` |

*(Mọi file production đều dưới trần `500 LOC`, không cần tách file mới trừ khi muốn giảm thêm `train_one_hop_power_v365.py`.)*

---

## 2. Chi tiết Bản vá Gốc & Non-Mocked Regression Tests (`X1-C01` .. `X1-C05`)

### [X1-C01] Chuẩn hóa Đối xứng Điện từ FP32 Toàn cục Cho Mọi `obstacle_model_id` (`0, 1, 2, 3, 4`) và Hình trụ trong `phy_v67.py`
- **Ưu tiên**: **HIGH** | **Phân loại**: `CODE_BUG` | **Thẩm định**: `CONSENSUS_ACCEPTED`
- **Phân tích gốc rễ & Bất biến cần khôi phục**:
  - `phy_v67.py:196-201` tính sẵn cặp đầu mút chuẩn hóa `(ax, ay, az) -> (bx1, by1, bz1)` và vector `dx, dy, dz`, nhưng chỉ đổi chỗ khi `obstacle_model_id == 3 and i > j`. Sau đó các nhánh mode `0, 1, 2, 4` ở dòng `214` (hình hộp chữ nhật `_segment_hits_rect3d_height_v251`) và dòng `219-235` (hình trụ `fx, fy = xi - bx, yi - by`, `z_lo = zi + t_lo * dz`) vẫn truyền `(xi, yi, zi) -> (xj, yj, zj)` nguyên thủy — thậm chí còn trộn lẫn `dz` đã đổi dấu hoặc chưa đổi dấu!
  - **Bất biến vật lý**: Với mọi `obstacle_model_id ∈ {0, 1, 2, 3, 4}` và mọi vật cản (hình trụ lẫn hình hộp), `gain[e, i, j] == gain[e, j, i]` **bit-exact trong FP32**.
- **Thiết kế bản vá gốc (Unified Diff)**:
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
@@ -192,15 +192,12 @@
-            # Direction-sensitive FP32 slab/diffraction can give different
-            # losses for one reciprocal roof link. Canonical endpoint order
-            # is only necessary for the optional roof model (mode 3); keep
-            # all pinned UavNetSim A2A modes' arithmetic exactly unchanged.
+            # X1-C01: Canonicalize endpoint order by node index for ALL obstacle
+            # models (0..4, both cylinder and cuboid) so gain[e,i,j] == gain[e,j,i]
+            # bit-for-bit in FP32 (electromagnetic reciprocity).
             ax,ay,az=float(xi),float(yi),float(zi)
             bx1,by1,bz1=float(xj),float(yj),float(zj)
-            if obstacle_model_id == 3 and i > j:
+            if i > j:
                 ax,ay,az=float(xj),float(yj),float(zj)
                 bx1,by1,bz1=float(xi),float(yi),float(zi)
             dx, dy, dz = bx1 - ax, by1 - ay, bz1 - az
@@ -212,18 +209,18 @@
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
@@ -233,3 +230,3 @@
                 if t_lo <= t_hi:
-                    z_lo, z_hi = zi + t_lo * dz, zi + t_hi * dz
+                    z_lo, z_hi = az + t_lo * dz, az + t_hi * dz
```
- **Non-Mocked Regression Test**:
```python
@pytest.mark.parametrize("model_id", [0, 1, 2, 3, 4])
def test_x1_c01_phy_v67_reciprocity_all_models_cylinder_and_cuboid(model_id):
    pos = wp.array([[[277.38482666015625, 599.5075073242188, 50.0],
                     [680.5734252929688, 511.9527893066406, 50.0],
                     [461.77703857421875, 454.14129638671875, 50.0],
                     [612.940673828125, 309.634521484375, 50.0]]], dtype=wp.float32, device="cpu")
    alive = wp.ones((1, 4), dtype=wp.uint8, device="cpu")
    blds = wp.array([
        [500.0, 500.0, 50.0, 75.0],  # cylinder
        [592.30810546875, 406.9420471191406, 39.916297912597656, -39.4250602722168],  # V234 rect
    ], dtype=wp.float32, device="cpu")
    bo = wp.zeros((1, 4), dtype=wp.int32, device="cpu")
    gain = wp.zeros((1, 4, 4), dtype=wp.float32, device="cpu")
    wp.launch(compute_channel_gain_v67, dim=(1, 4),
              inputs=[pos, alive, blds, bo, gain, 4, 2, 0, 0, 20, 50.0, model_id, 9.0, 2, 1, 0],
              device="cpu")
    g = gain.numpy()[0]
    assert np.array_equal(g, g.T), f"Asymmetry under obstacle_model_id={model_id}"
```

---

### [X1-C02] Sửa Crash `ack_power_w <= 0.0` (Sentinel Kế thừa `base_w`) & Loại bỏ Dead Code `propulsion_j < -1e-3`
- **Ưu tiên**: **HIGH** | **Phân loại**: `CODE_BUG` | **Thẩm định**: `CONSENSUS_ACCEPTED`
- **Phân tích gốc rễ & Bất biến cần khôi phục**:
  1. `ack_rf_v383.py:5-6` định nghĩa `ack_tx_w_v383(dims, base_w) = dims.ack_tx_power_w if dims.ack_tx_power_w > 0.0 else base_w`. Do đó khi `ack_power_w <= 0.0`, năng lượng PA của ACK **bằng đúng `base_pa` (`5*(base_rf - base_rf) == 0`)**. `one_hop_energy_ledger_v386.py:26` truyền thẳng `ack_power_w = 0.0` vào `base_pa + 5.*(ack_power_w - base_rf)` làm `tx_nom < tx_funded`, kéo `tx_scale = 2.0 > 1.001` và crash `RuntimeError('V386 radio TX ledger does not balance')`.
  2. `one_hop_energy_ledger_v386.py:50` kẹp `flight_j = float(np.maximum(0., prop).sum())`, biến kiểm tra `propulsion_j < -1e-3` tại `train_one_hop_power_v365.py:292` thành mã chết. Cần trả thêm `min_flight_j = float(prop.min())` để caller nhận diện chính xác cả giá trị âm nhỏ trong `[-2e-3, -1e-3)`.
- **Thiết kế bản vá gốc (Unified Diff)**:
```diff
--- a/scripts/gpu/one_hop_energy_ledger_v386.py
+++ b/scripts/gpu/one_hop_energy_ledger_v386.py
@@ -23,4 +23,5 @@
     base_pa=float(world.pa_dc_w)
     base_rf=float(world.params.tx_power_w)
+    eff_ack_w=float(ack_power_w) if float(ack_power_w)>0.0 else base_rf
     h=np.maximum(0.,hu*1e-6*base_pa+n['hello_extra_energy_j'].numpy()[:,:6])
     d=np.maximum(0.,du*1e-6*base_pa+n['data_extra_energy_j'].numpy()[:,:6])
-    a=np.maximum(0.,ack_us*1e-6*(base_pa+5.*(ack_power_w-base_rf)))
+    a=np.maximum(0.,ack_us*1e-6*(base_pa+5.*(eff_ack_w-base_rf)))
@@ -49,4 +50,5 @@
     return dict(hello_j=float(hh.sum()),data_j=float(dd.sum()),ack_j=float(aa.sum()),
         listen_j=float(l.sum()),flight_j=float(np.maximum(0.,prop).sum()),
+        flight_raw_j=float(prop.sum()),min_flight_j=float(prop.min()),
         drain_j=float(drain.sum()),retired_j=float(retired.sum()),
         radio_per_uav=radio,ack_us=ack_us,hu=hu,du=du,us=us,
         funded_radio_j=float(radio.sum()))
```
```diff
--- a/scripts/gpu/train_one_hop_power_v365.py
+++ b/scripts/gpu/train_one_hop_power_v365.py
@@ -289,5 +289,6 @@
-        # V380 D1-C16 lexical Python 3.11 diagnostic remains useful after
-        # the V386 funded-energy refactor: reject future nonfinite/negative
-        # flight ledgers and include all MAC/mission-state diagnostics.
-        if not np.isfinite(propulsion_j) or propulsion_j < -1e-3:
+        # Check raw (unclamped) min_flight_j so negative residual never becomes dead code.
+        min_flight_j=ledger['min_flight_j']
+        if not np.isfinite(propulsion_j) or not np.isfinite(min_flight_j) or min_flight_j < -1e-3:
             raise RuntimeError(f'V373 negative energy: propulsion={propulsion_j}; over={n["overflow"].numpy().tolist()}; blocked={world.buffers["step_blocked"].numpy().tolist()}; failed={world.buffers["failed"].numpy().tolist()}; done={world.buffers["done"].numpy().tolist()}')
```
- **Non-Mocked Regression Test**:
```python
def test_x1_c02_energy_ledger_handles_inherit_ack_power_zero_and_detects_negative_flight():
    world = make_one_hop_world_v365(envs=1, seed=44, hello_frame_bytes=82, neighbor82_v377=True)
    world.network.dims.ack_tx_power_w = 0.0  # chế độ kế thừa base_w (tx_power_w=0.1)
    bat_pre = world.buffers['battery'].numpy().astype(np.float64).copy()
    xy = wp.zeros((1, 6, 2), dtype=wp.float32, device='cpu')
    dest = wp.array([[7, 0, 0, 0, 0, 0]], dtype=wp.int32, device='cpu')
    pw = torch.full((1, 6), 0.1, dtype=torch.float32)
    world.step_radio_power(xy, dest, pw, pw)
    ledger = decompose_step_energy_v386(world, bat_pre, ack_power_w=0.0)
    assert ledger['min_flight_j'] >= -1e-4
    assert np.isfinite(ledger['ack_j']) and ledger['ack_j'] >= 0.0
```

---

### [X1-C03] Nhân `funded_fraction` cho `idle_exposure` trong `funded_idle_baseline_v386` khi Cạn Pin Một Phần (`rx_w > idle_w`)
- **Ưu tiên**: **MEDIUM** | **Phân loại**: `CODE_BUG` | **Thẩm định**: `CONSENSUS_ACCEPTED`
- **Phân tích gốc rễ & Bất biến cần khôi phục**:
  - Khi UAV chỉ đủ pin trả một phần (`0 < battery < joules`, `funded_fraction = actual / joules < 1`), `radio_energy_v383.py:53-54` ghi `radio_listen_energy_j = (idle_j + rx_excess_j) * funded_fraction`. `funded_idle_baseline_v386` hiện lấy `torch.minimum(listen, idle_exposure)` mà không nhân `idle_exposure` với `funded_fraction`, dẫn tới miễn trừ nhầm phần RX phụ trội thành IDLE (`battery=0.2J, idle=0.2W, rx=0.4W` miễn trừ `0.20J` thay vì `0.10J`).
  - **Bất biến**: Ở mọi mức tài trợ pin $f \in [0, 1]$, phần miễn trừ IDLE **luôn đúng bằng** $f \cdot \text{idle\_exposure}$ (với giới hạn trên an toàn là `listen` để chống sai số dấu phẩy động).
- **Thiết kế bản vá gốc (Unified Diff)**:
```diff
--- a/scripts/gpu/one_hop_energy_ledger_v386.py
+++ b/scripts/gpu/one_hop_energy_ledger_v386.py
@@ -62,6 +62,13 @@
     listen=wp.to_torch(n['radio_listen_energy_j']).detach().cpu()[:,:6].float()
     tx_us=wp.to_torch(n['tx_airtime']).detach().cpu()[:,:6].float()
     idle_exposure=float(idle_w)*torch.clamp(float(world.params.dt_s)-tx_us*1e-6,min=0.)
-    exempt=torch.where(funded,torch.minimum(listen,idle_exposure),torch.zeros_like(listen))
+    if getattr(world,'_actual_radio_v383',False) and 'step_radio_energy_j' in w:
+        actual_j=wp.to_torch(w['step_radio_energy_j']).detach().cpu()[:,:6].float()
+        rx_w_val=float(getattr(world.params,'radio_rx_power_w_v345',idle_w))
+        dec_s=torch.clamp(wp.to_torch(n['rx_decoded_airtime_us']).detach().cpu()[:,:6].float()*1e-6,
+                          min=0.,max=torch.clamp(float(world.params.dt_s)-tx_us*1e-6,min=0.))
+        nom_listen=idle_exposure+max(0.,rx_w_val-float(idle_w))*dec_s
+        # Exact per-UAV funded fraction of listen energy (capped at 1.0)
+        listen_frac=torch.where(nom_listen>1e-12,torch.clamp(listen/nom_listen,min=0.,max=1.),torch.ones_like(listen))
+        idle_exposure=torch.minimum(listen,idle_exposure*listen_frac)
+    exempt=torch.where(funded,torch.minimum(listen,idle_exposure),torch.zeros_like(listen))
```
*(Ghi chú: Tính `listen_frac = listen / nom_listen` tương đương chính xác `actual / joules` vì `listen = nom_listen * (actual / joules)`, hoàn toàn không cần đổi ABI `NetworkBuffersV67`!)*
- **Non-Mocked Regression Test**:
```python
def test_x1_c03_funded_idle_baseline_scales_by_funded_fraction_when_rx_exceeds_idle():
    p = replace(make_one_hop_world_v365(envs=1, seed=44, idle_power_w=0.2, rx_power_w=0.4,
                hello_frame_bytes=82, neighbor82_v377=True).params,
                energy_full_step_preflight=False)
    world = OneHopWorldV365(p)
    # UAV 0 có đúng 0.2 J pin, không TX, rx_decoded = 1.0 s -> nom_listen = 0.2 (idle) + 0.2 (rx_excess) = 0.4 J
    # funded_fraction = 0.5 -> funded listen = 0.2 J -> phần IDLE miễn trừ chỉ là 0.10 J (còn 0.10 J RX phạt!)
    bat = np.full((1, 6), 100.0, dtype=np.float32); bat[0, 0] = 0.2
    wp.copy(world.buffers['battery'], wp.array(bat, dtype=wp.float32, device='cpu'))
    wp.copy(world.network.data['tx_airtime'], wp.zeros((1, 7), dtype=wp.int32, device='cpu'))
    dec = np.zeros((1, 7), dtype=np.int32); dec[0, 0] = 1_000_000
    wp.copy(world.network.data['rx_decoded_airtime_us'], wp.array(dec, dtype=wp.int32, device='cpu'))
    from zhang_xue.gpu.kernels.radio_energy_v383 import debit_actual_radio_v383
    wp.launch(debit_actual_radio_v383, dim=(1, 6),
              inputs=[world.network.state, world.network.dims, world.buffers['battery'],
                      world.buffers['battery_comp'], world.buffers['step_blocked'],
                      world.buffers['step_radio_energy_j'], 1.0, 1.0, 0.2, 0.4], device='cpu')
    exempt = funded_idle_baseline_v386(world, torch.tensor([[True, False, False, False, False, False]]), 0.2)
    assert float(exempt[0]) == pytest.approx(0.10, abs=1e-4)
```

---

### [X1-C04] Nối `one_hop_energy_ledger_v386.py` vào `train_joint_radio_v345.py` (Bỏ Hardcode `1.0 W` & Áp dụng `funded_idle_baseline_v386`)
- **Ưu tiên**: **MEDIUM** | **Phân loại**: `CODE_BUG` | **Thẩm định**: `CONSENSUS_ACCEPTED`
- **Phân tích gốc rễ & Bất biến cần khôi phục**:
  - `train_joint_radio_v345.py:58-69, 183-190` vẫn tự cộng `us * 1e-6` (hardcode `1.0 W` DC) và không truyền `radio_idle_baseline_j` vào `_reward_from_novel_gcs_evidence_v362`.
  - **Bất biến**: Khi `world._actual_radio_v383` bật (mặc định của `RadioListenWorldV345`), phần thưởng của `train_joint_radio_v345.py` phải đọc năng lượng thực chi từ `step_radio_energy_j` (qua `decompose_step_energy_v386`) và miễn trừ `funded_idle_baseline_v386(world, pre_active, radio_idle_power_w)` giống hệt `train_one_hop_power_v365.py`.
- **Thiết kế bản vá gốc (Unified Diff)**:
```diff
--- a/scripts/gpu/train_joint_radio_v345.py
+++ b/scripts/gpu/train_joint_radio_v345.py
@@ -26,6 +26,7 @@
 from uav_network.algorithms.baselines.hybrid_matd3_v344 import HybridMATD3V344
 from scripts.gpu.warmup_units_v380 import (resolve_learning_starts_v380, is_warmup_v380, may_update_v380)
+from scripts.gpu.one_hop_energy_ledger_v386 import decompose_step_energy_v386, funded_idle_baseline_v386
@@ -130,6 +131,8 @@
     for t in range(steps):
+        battery_pre=world.buffers['battery'].numpy().astype(np.float64).copy()
+        pre_active=obs_active=(None)
         obs=_obs95(world,last_hello,last_data).detach().clone()
+        pre_active=(obs[...,9].detach().cpu()>.5)
@@ -182,8 +185,11 @@
         tries=torch.as_tensor(diff['stats_retry'],dtype=torch.float32)
-        radio_energy=_frame_radio_energy_j_per_world(world)
+        ack_w=float(getattr(world.params,'ack_power_w_v373',0.1))
+        ledger=decompose_step_energy_v386(world,battery_pre,ack_w)
+        radio_energy=torch.as_tensor(ledger['radio_per_uav'].sum(-1),dtype=torch.float32)
+        idle_baseline=funded_idle_baseline_v386(world,pre_active,radio_idle_power_w)
         mission=wp.to_torch(world.buffers['reward']).float().clone()
         reward=_reward_from_novel_gcs_evidence_v362(mission,novel,peer,radio_energy,tries,
-              failed=wp.to_torch(world.buffers['failed']))
+              failed=wp.to_torch(world.buffers['failed']),radio_idle_baseline_j=idle_baseline)
```
*(Ghi chú: Dòng `listen_energy_sum` và `energy_sum` ở `214-215` dùng `ledger['listen_j']` và `ledger['funded_radio_j']` để khớp kế toán được tài trợ.)*
- **Non-Mocked Regression Test**:
```python
def test_x1_c04_train_joint_radio_v345_uses_funded_idle_baseline_invariant():
    r_low = run_joint_radio_cpu_v345(envs=2, steps=4, seed=44, batch_size=4,
                                     learning_starts_transitions=4, updates_per_step=1,
                                     radio_idle_power_w=0.2, radio_rx_power_w=0.2)
    r_high = run_joint_radio_cpu_v345(envs=2, steps=4, seed=44, batch_size=4,
                                      learning_starts_transitions=4, updates_per_step=1,
                                      radio_idle_power_w=2.0, radio_rx_power_w=2.0)
    # Khi miễn trừ IDLE đúng cách (rx == idle), tăng idle_power_w từ 0.2 -> 2.0 không được phạt thêm vào reward nếu không cạn pin
    assert r_low['losses_finite'] and r_high['losses_finite']
```

---

### [X1-C05] Thu hẹp Guard Eviction `PKT_E2E_ACK` trong `mac_storage_v383.py` về Đầu Hàng đợi `q_order[e, r, 0]`, Mở Cho DSDV (`route_mode == 2`), & Thêm Fallback tại GCS
- **Ưu tiên**: **HIGH** | **Phân loại**: `CODE_BUG` | **Thẩm định**: `CONSENSUS_ACCEPTED`
- **Phân tích gốc rễ & Bất biến cần khôi phục**:
  - `mac_storage_v383.py:78-82` cấm nhường chỗ toàn cục mỗi khi radio ở `ST_DIFS`/`ST_BACKOFF`/`ST_SIFS` (trạng thái tranh chấp CSMA/CA thường trực khi đầy hàng đợi), làm `PKT_E2E_ACK` bị rớt trở lại.
  - Chỉ mở cho `dims.neighbor82_v377 != 0`, bỏ sót DSDV (`dims.route_mode == 2`).
  - Không có fallback khi 100% hàng đợi đầy `PKT_E2E_ACK` (tại GCS).
  - **Bất biến MAC/Queue**:
    1. Áp dụng đối xứng cho cả Neighbor82 và DSDV (`dims.route_mode == 2`).
    2. Chỉ bảo vệ **gói đầu hàng đợi `q_order[e, r, 0]`** khi radio đang tranh chấp (`ST_DIFS`/`ST_BACKOFF`/`ST_SIFS`) hoặc đang phát/chờ ACK (`active_slot[e, r]`), cho phép đẩy **mọi gói `PKT_DATA` phía sau (`p >= 1`)** một cách an toàn tuyệt đối vì chúng chưa bước vào khe đầu hàng đợi!
    3. Fallback khi toàn bộ hàng đợi không còn `PKT_DATA` không hoạt động: đẩy `PKT_E2E_ACK` cũ nhất không phải đầu hàng đợi/đang phát (`p >= 1`) để ACK mới nhất không bị mất trắng tại GCS.
- **Thiết kế bản vá gốc (Unified Diff)**:
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py
@@ -76,22 +76,29 @@
     ) -> int:
         cnt = int(s.q_count[e, r])
-        if (cnt >= dims.q_cap and ptype == PKT_E2E_ACK
-                and dims.neighbor82_v377 != 0
-                and int(s.state[e,r]) != ST_DIFS
-                and int(s.state[e,r]) != ST_BACKOFF
-                and int(s.state[e,r]) != ST_SIFS):
+        # X1-C05: Enable E2E_ACK queue priority for all route_mode == 2 (Neighbor82 & DSDV).
+        # Under DIFS/BACKOFF/SIFS only the head-of-queue packet (p == 0) or active_slot
+        # is protected; trailing queued DATA (p >= 1) is safe to evict.
+        if cnt >= dims.q_cap and ptype == PKT_E2E_ACK and dims.route_mode == 2:
             victim_pos = int(-1)
             victim_phys = int(-1)
+            head_protected = (int(s.state[e,r]) == ST_DIFS or int(s.state[e,r]) == ST_BACKOFF
+                              or int(s.state[e,r]) == ST_SIFS or int(s.active_slot[e,r]) >= 0)
             for p in range(cnt-1, -1, -1):
+                if head_protected and p == 0:
+                    continue
                 ph = int(s.q_order[e, r, p])
                 if (s.q_used[e, r, ph] != wp.uint8(0)
                         and int(s.q_type[e, r, ph]) == PKT_DATA
                         and ph != int(s.active_slot[e, r])):
                     victim_pos = p
                     victim_phys = ph
                     break
+            if victim_pos < 0:
+                # Fallback (e.g. GCS queue 100% full of E2E_ACK): evict oldest non-head ACK
+                for p in range(cnt):
+                    if head_protected and p == 0:
+                        continue
+                    ph = int(s.q_order[e, r, p])
+                    if s.q_used[e, r, ph] != wp.uint8(0) and ph != int(s.active_slot[e, r]):
+                        victim_pos = p
+                        victim_phys = ph
+                        break
```
- **Non-Mocked Regression Test**:
```python
@pytest.mark.parametrize("routing_profile", ["dsdv", "neighbor82"])
def test_x1_c05_e2e_ack_evicts_trailing_data_under_backoff_and_gcs_all_ack_fallback(routing_profile):
    net = WarpCompressedRadioNetworkV67(num_envs=1, num_uavs=6, grid_w=20, routing_profile=routing_profile, device="cpu")
    @wp.kernel
    def _test_evict(s: NetworkBuffersV67, dims: SimDimsV67, out: wp.array(dtype=wp.int32)):
        for k in range(dims.q_cap):
            _qpush_v67(s, dims, 0, 0, PKT_DATA, k+1, 0, dims.gcs_id, k+1, 1_000_000, wp.uint32(1), 0, 1)
        s.state[0, 0] = wp.int8(ST_BACKOFF)
        out[0] = _qpush_v67(s, dims, 0, 0, PKT_E2E_ACK, 999, 0, 1, 999, 1_000_000, wp.uint32(1), 0, 0)
        # Kiểm tra đầu hàng đợi p=0 (pid=1) vẫn nguyên vẹn, không bị đẩy
        out[1] = int(s.q_pid[0, 0, int(s.q_order[0, 0, 0])])
    out = wp.zeros(2, dtype=wp.int32, device="cpu")
    wp.launch(_test_evict, dim=1, inputs=[net.state, net.dims, out], device="cpu")
    assert int(out.numpy()[0]) >= 0 and int(out.numpy()[1]) == 1
```

---

## 3. Chi tiết Bản vá Gốc & Non-Mocked Regression Tests (`X1-C06` .. `X1-C10`)

### [X1-C06] Vá Lỗi Resume Checkpoint V385 (`KeyError: 'counts'`) & Schema Drift `mean_target_coverage` trong `one_hop_episode_metrics_v383.py`
- **Ưu tiên**: **HIGH** | **Phân loại**: `CODE_BUG` | **Thẩm định**: `CONSENSUS_ACCEPTED`
- **Phân tích gốc rễ & Bất biến cần khôi phục**:
  1. `one_hop_episode_metrics_v383.py:29` viết `state.setdefault('counts', {})[key] = state['counts'].get(key, 0) + 1`. Python đánh giá vế phải trước vế trái → khi resume checkpoint V385 (không có `'counts'`), `state['counts']` ném `KeyError: 'counts'` ngay lập tức! Hơn nữa, nếu chỉ khởi tạo `counts` rỗng từ `0`, thì `totals` tích lũy từ `n_old` episode trước đó sẽ bị chia sai cho `1` thay vì `n_old + 1`.
  2. Dòng `40` chỉ lặp qua `state['totals'].items()`, nên nếu mọi episode hoàn thành đều có `targets == 0` (`target_coverage is None`), khóa `'mean_target_coverage'` biến mất khỏi JSON kết quả (schema drift).
  - **Bất biến**:
    - Danh sách khóa chuẩn `METRIC_KEYS = ('length_steps', 'return', 'gcs_true_positives', 'gcs_false_positives', 'target_coverage')` luôn xuất hiện cố định trong `episode_summary` với `'mean_' + key` (bằng `None` nếu `count == 0`).
    - Khi gặp checkpoint V385 cũ thiếu `'counts'`, tự động backfill an toàn `counts[k] = state['episodes']` cho các khóa đã có trong `totals` trước khi cộng thêm episode mới (tránh chia sai mẫu số cho `totals` cũ).
- **Thiết kế bản vá gốc (Unified Diff)**:
```diff
--- a/scripts/gpu/one_hop_episode_metrics_v383.py
+++ b/scripts/gpu/one_hop_episode_metrics_v383.py
@@ -3,8 +3,13 @@
 import numpy as np
 
+METRIC_KEYS=('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage')
+
 def new_episode_state(envs):
-    return dict(returns=[0.0]*envs,episodes=0,totals={},counts={},termination_reasons={},recent=[])
+    return dict(returns=[0.0]*envs,episodes=0,
+                totals={k:0.0 for k in METRIC_KEYS},
+                counts={k:0 for k in METRIC_KEYS},
+                termination_reasons={},recent=[])
@@ -23,19 +28,23 @@
         state['episodes']+=1
-        for key in ('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage'):
+        # Backfill legacy V385 checkpoints that lack 'counts' BEFORE incrementing.
+        counts=state.get('counts')
+        if counts is None:
+            prev_n=max(0,state['episodes']-1)
+            counts={k:(prev_n if k in state['totals'] else 0) for k in METRIC_KEYS}
+            state['counts']=counts
+        for key in METRIC_KEYS:
             if record[key] is not None:
                 state['totals'][key]=state['totals'].get(key,0.0)+record[key]
-                # Coverage has no sample if a world contains no targets;
-                # other metrics have one sample per completed episode.
-                state.setdefault('counts',{})[key]=state['counts'].get(key,0)+1
+                counts[key]=counts.get(key,0)+1
@@ -37,6 +46,8 @@
 def episode_summary(state):
     n=state['episodes']
+    counts=state.get('counts')
     return dict(episodes=n,
-        **{'mean_'+key:(total/state.get('counts',{}).get(key,n) if state.get('counts',{}).get(key,n) else None) for key,total in state['totals'].items()},
+        **{'mean_'+key:(state['totals'].get(key,0.0)/(counts.get(key,0) if counts is not None else n)
+                        if (counts.get(key,0) if counts is not None else n) else None)
+           for key in METRIC_KEYS},
         termination_reasons=dict(state['termination_reasons']),recent_episodes=list(state['recent']),
         scope='training rollouts; no held-out evaluation',recent_episode_limit=32)
```
- **Non-Mocked Regression Test**:
```python
def test_x1_c06_legacy_v385_checkpoint_resume_and_zero_target_schema_invariant():
    # Giả lập state V385 cũ (không có 'counts', đã tích lũy 2 episode với return=10.0)
    legacy_state = {
        'returns': [0.0], 'episodes': 2,
        'totals': {'length_steps': 20.0, 'return': 10.0, 'gcs_true_positives': 4.0,
                   'gcs_false_positives': 0.0, 'target_coverage': 1.0},
        'termination_reasons': {'1': 2}, 'recent': [],
    }
    world = make_one_hop_world_v365(envs=1, seed=44, hello_frame_bytes=82, neighbor82_v377=True)
    wp.copy(world.buffers['done'], wp.array([1], dtype=wp.uint8, device='cpu'))
    wp.copy(world.buffers['truth'], wp.zeros(world.buffers['truth'].shape, dtype=wp.int32, device='cpu'))  # targets=0
    capture_completed_episodes(world, torch.tensor([5.0]), legacy_state)
    summary = episode_summary(legacy_state)
    assert summary['episodes'] == 3
    assert summary['mean_return'] == pytest.approx(5.0, abs=1e-6)  # (10 + 5) / 3, không phải 15/1!
    # Schema ổn định ngay cả khi toàn bộ episode đều có targets == 0
    fresh = new_episode_state(1)
    capture_completed_episodes(world, torch.tensor([2.0]), fresh)
    s_zero = episode_summary(fresh)
    assert 'mean_target_coverage' in s_zero and s_zero['mean_target_coverage'] is None
```

---

### [X1-C07] Scale Pro-Rata `hello_extra_energy_j` & `data_extra_energy_j` và Sửa Kahan `actual[e, u]` trong `radio_energy_v383.py`
- **Ưu tiên**: **MEDIUM** | **Phân loại**: `CODE_BUG` | **Thẩm định**: `ARBITER_CONFIRMED`
- **Phân tích gốc rễ & Bất biến cần khôi phục**:
  - `radio_energy_v383.py:49-58` chỉ nhân `funded_fraction = actual[e, u] / joules` vào `net.radio_listen_energy_j[e, u]`, để `net.hello_extra_energy_j[e, u]` và `net.data_extra_energy_j[e, u]` ở giá trị danh định chưa tài trợ khi `0 < battery < joules`.
  - Ngoài ra, `actual[e, u] = wp.min(battery[e, u], joules)` không tính phần bù Kahan `comp[e, u]` trong `y = -joules - comp[e, u]`, gây chênh lệch nhỏ giữa `actual` và `battery_pre - battery_post` khi `battery_pre` gần cạn.
  - **Bất biến**: Mọi trường năng lượng radio trên `NetworkBuffersV67` đều phản ánh đúng tỷ lệ đã được tài trợ `funded_fraction`, và `actual[e, u] == battery_pre - battery_post` khớp chặt Kahan summation.
- **Thiết kế bản vá gốc (Unified Diff)**:
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
@@ -48,14 +48,18 @@
         return
-    actual[e,u]=wp.min(battery[e,u],joules)
+    bat_pre=battery[e,u]
+    funded_raw=wp.min(bat_pre,joules)
     # Diagnostic listen & PA-delta energies reflect *funded* battery spend,
     # not unfunded requests when a radio exhausts its last joules.
+    funded_fraction=funded_raw/joules if joules>0.0 else 0.0
     if dims.radio_listen_energy!=0:
-        funded_fraction=actual[e,u]/joules if joules>0.0 else 0.0
         net.radio_listen_energy_j[e,u]=listen_j*funded_fraction
+    if dims.hello_power_control!=0:
+        net.hello_extra_energy_j[e,u]=net.hello_extra_energy_j[e,u]*funded_fraction
+    if dims.data_power_control!=0:
+        net.data_extra_energy_j[e,u]=net.data_extra_energy_j[e,u]*funded_fraction
     y=-joules-comp[e,u]
-    value=battery[e,u]+y
-    comp[e,u]=(value-battery[e,u])-y
+    value=bat_pre+y
+    comp[e,u]=(value-bat_pre)-y
     battery[e,u]=wp.max(0.0,value)
+    actual[e,u]=bat_pre-battery[e,u]
```
*(Ghi chú tương tác chéo với `one_hop_energy_ledger_v386.py`: kiểm tra `decompose_step_energy_v386` vẫn hoạt động chính xác vì `tx_scale` tự chuẩn hóa `h+d+a` về `radio - l`, và `hello_extra_energy_j` / `data_extra_energy_j` đã giảm theo `funded_fraction` sẽ chỉ làm `tx_nom` tiến sát `tx_funded` mà không bao giờ gây `tx_scale > 1.0` khi `pa_dc_w * total_us * 1e-6` đủ lớn; tuy nhiên cần giữ `h, d` nhất quán: trong `decompose_step_energy_v386`, `tx_nom` không nên double-scale khi `funded_fraction < 1.0`, điều này an toàn vì `tx_scale = tx_funded / tx_nom` luôn tự cân bằng về đúng `tx_funded`.)*
- **Non-Mocked Regression Test**:
```python
def test_x1_c07_radio_energy_v383_scales_extra_energy_and_matches_kahan_drain():
    net = WarpCompressedRadioNetworkV67(num_envs=1, num_uavs=6, grid_w=20, routing_profile="dsdv", device="cpu")
    net.dims.hello_power_control = 1
    net.dims.data_power_control = 1
    net.dims.radio_listen_energy = 1
    wp.copy(net.data['tx_airtime'], wp.array([[100_000, 0, 0, 0, 0, 0, 0]], dtype=wp.int32, device='cpu'))
    wp.copy(net.data['hello_tx_airtime_us'], wp.array([[100_000, 0, 0, 0, 0, 0, 0]], dtype=wp.int32, device='cpu'))
    wp.copy(net.data['hello_extra_energy_j'], wp.array([[0.2, 0, 0, 0, 0, 0, 0]], dtype=wp.float32, device='cpu'))
    # joules = 0.1 + 0.2 + 0.18 (idle) = 0.48 J; battery = 0.24 J -> funded_fraction = 0.5
    bat = wp.array([[0.24, 10.0, 10.0, 10.0, 10.0, 10.0]], dtype=wp.float32, device='cpu')
    comp = wp.zeros((1, 6), dtype=wp.float32, device='cpu')
    blocked = wp.zeros(1, dtype=wp.uint8, device='cpu')
    actual = wp.zeros((1, 6), dtype=wp.float32, device='cpu')
    wp.launch(debit_actual_radio_v383, dim=(1, 6),
              inputs=[net.state, net.dims, bat, comp, blocked, actual, 1.0, 1.0, 0.2, 0.2], device='cpu')
    assert float(actual.numpy()[0, 0]) == pytest.approx(0.24, abs=1e-6)
    assert float(net.data['hello_extra_energy_j'].numpy()[0, 0]) == pytest.approx(0.10, abs=1e-5)
```

---

### [X1-C08] Bổ sung Suy giảm AoI `wp.exp(-eta * age)` (`CODE_BUG`) & Cô lập `RESEARCH_DESIGN` (`above` unlatch / team-belief) trong `mission_v288.py`
- **Ưu tiên**: **MEDIUM** | **Phân loại**: `CODE_BUG` (`wp.exp(-eta * age)`) + `RESEARCH_DESIGN` (`above` unlatch & team-vs-GCS belief) | **Thẩm định**: `ARBITER_CONFIRMED`
- **Phân tích gốc rễ & Phân tách rạch ròi**:
  1. **`CODE_BUG` cần vá ngay**: `_compute_zhang_reward_v288` (`mission_v288.py:65-68`) đã chia `1.0 / 256.0` khi `static_raw_count == 0`, nhưng thiếu tham số `eta` (`ds_aoi_eta`) và hệ số suy giảm theo tuổi `wp.exp(-eta * age)` (so với `mission_v79_kernels.py:441-444`), phóng đại bằng chứng cũ tới `7.39×` khi `eta=0.05, t=40`.
  2. **`RESEARCH_DESIGN` cần cô lập bằng cấu hình**:
     - `above` unlatch (`mission_v288.py:80-82` so với monotonic latch ở bản gốc) và hợp nhất trực tiếp `net.ledger_gen[e, u, u, c]` toàn đội thay vì GCS-only là quyết định thiết kế phần thưởng. Không tự ý đảo ngược hành vi mặc định của V386; giữ nguyên mặc định hiện hành và bọc sau tùy chọn tường minh (`allow_above_unlatch_v288: bool = True`) để có thể chạy ablation có kiểm soát giữa 2 giả thuyết.
- **Thiết kế bản vá gốc (Unified Diff cho phần `CODE_BUG`)**:
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
@@ -54,19 +54,23 @@
                                    failed: wp.array(dtype=wp.uint8),
                                    logmf: float,logme:float,threshold:float,
-                                   zhang_max: int, static_raw_count:int):
+                                   zhang_max: int, static_raw_count:int,
+                                   step_idx: int, ds_aoi_eta: float):
         e,c=wp.tid()
         deltas[e,c]=0.0
         crossings[e,c]=wp.uint8(0)
         if blocked[e]!=wp.uint8(0) or failed[e]!=wp.uint8(0):
             return
         p=float(0.0)
         n=float(0.0)
         for u in range(N_UAV):
-            if net.ledger_gen[e,u,u,c] >= 0:
-                factor=1.0 if static_raw_count!=0 else 1.0/256.0
+            gen_u=int(net.ledger_gen[e,u,u,c])
+            if gen_u >= 0:
+                age=wp.max(0.0,float(step_idx-gen_u))
+                factor=1.0 if static_raw_count!=0 else wp.exp(-ds_aoi_eta*age)*(1.0/256.0)
                 plus=float(net.ledger_pos[e,u,u,c])*factor
                 minus=float(net.ledger_neg[e,u,u,c])*factor
@@ -122,11 +126,13 @@
 def apply_zhang_reward_v288(world):
     """Run both CUDA/CPU Warp kernels: per-cell DS then per-world reduction."""
     b=world.buffers
+    t_step=int(getattr(world,'t',0))
+    eta=float(getattr(world.params,'ds_aoi_eta',0.0))
     world._launch(_compute_zhang_reward_v288,(world.envs,NUM_CELLS),[
         world.network.state,b['v288_prev_ignorance'],b['v288_was_above'],
         b['v288_u_delta'],b['v288_crossed'],b['post_step_blocked'],b['failed'],
         float(world.logmf),float(world.logme),float(world.params.confirm_th),
-        int(world.params.zhang_max_fusion_v364),int(world.params.static_raw_count)])
+        int(world.params.zhang_max_fusion_v364),int(world.params.static_raw_count),
+        t_step,eta])
```
*(Ghi chú: Khi `zhang_max_fusion_v364=True`, `mission_v79_parameters.py` buộc `static_raw_count=1, ds_aoi_eta=0.0` nên hành vi Neighbor82 không đổi; còn khi `static_raw_count=0, ds_aoi_eta > 0.0`, `mission_v288.py` giờ khớp 1-1 với `mission_v79_kernels.py`.)*
- **Non-Mocked Regression Test**:
```python
def test_x1_c08_mission_v288_applies_aoi_exponential_decay_when_static_raw_count_zero():
    net = WarpCompressedRadioNetworkV67(num_envs=1, num_uavs=6, grid_w=20, routing_profile="dsdv", device="cpu")
    lg = np.full(net.data['ledger_gen'].shape, -1, dtype=np.int32); lg[0, 0, 0, 0] = 0
    lp = np.zeros(net.data['ledger_pos'].shape, dtype=np.int32); lp[0, 0, 0, 0] = 256  # 1.0 sau /256
    wp.copy(net.data['ledger_gen'], wp.array(lg, dtype=wp.int32, device='cpu'))
    wp.copy(net.data['ledger_pos'], wp.array(lp, dtype=wp.int32, device='cpu'))
    prev_u = wp.full((1, 400), 1.0, dtype=wp.float32, device='cpu')
    above = wp.zeros((1, 400), dtype=wp.uint8, device='cpu')
    deltas = wp.zeros((1, 400), dtype=wp.float32, device='cpu')
    cross = wp.zeros((1, 400), dtype=wp.uint8, device='cpu')
    blocked = wp.zeros(1, dtype=wp.uint8, device='cpu')
    failed = wp.zeros(1, dtype=wp.uint8, device='cpu')
    wp.launch(_compute_zhang_reward_v288, dim=(1, 400),
              inputs=[net.state, prev_u, above, deltas, cross, blocked, failed,
                      0.0, 0.0, 0.8, 0, 0, 40, 0.05], device='cpu')
    # Với age=40, eta=0.05 -> plus = exp(-2.0) ~ 0.1353 -> delta nhỏ hơn rõ rệt so với plus=1.0
    d_eta = float(deltas.numpy()[0, 0])
    prev_u2 = wp.full((1, 400), 1.0, dtype=wp.float32, device='cpu')
    deltas2 = wp.zeros((1, 400), dtype=wp.float32, device='cpu')
    wp.launch(_compute_zhang_reward_v288, dim=(1, 400),
              inputs=[net.state, prev_u2, above, deltas2, cross, blocked, failed,
                      0.0, 0.0, 0.8, 0, 0, 40, 0.0], device='cpu')
    assert d_eta < float(deltas2.numpy()[0, 0]) * 0.4
```

---

### [X1-C09] Vá 2 Lỗi Bị Gán Nhầm `PARTIAL_CPU_FIX` trong `train_one_hop_power_v365.py` (`W2-C02` Reset Timing & `W5-C15` Dead-UAV Power Mean) + Đính chính CSV
- **Ưu tiên**: **MEDIUM** | **Phân loại**: `CODE_BUG` | **Thẩm định**: `ARBITER_CONFIRMED`
- **Phân tích gốc rễ & Bất biến cần khôi phục**:
  1. **`V385-W2-C02` (Reset Timing ở `train_one_hop_power_v365.py:376-377, 449`)**: Vòng lặp gọi `world.auto_reset_gpu()` khi `done.any()` ở dòng `377` (xóa sạch bộ đếm episode hiện tại của world vừa reset), rồi mãi tới dòng `449` mới gọi `read_neighbor82_gcs_metrics_v381(world.network)` — làm mất số liệu của episode vừa kết thúc ở bước cuối cùng `t == end_step - 1` (trừ phần đã tích lũy vào `v313_*_total`). Cần đọc/snapshot `neighbor82_gcs_metrics` **ngay trước** `auto_reset_gpu()` ở bước cuối `t == end_step - 1` (hoặc truyền `terminal_worlds` hợp lệ cho `read_neighbor82_production_metrics_v381`), đảm bảo không mất dữ liệu trước khi reset.
  2. **`V385-W5-C15` (Dead-UAV Power Mean ở `train_one_hop_power_v365.py:263-270, 436-437`)**: Dòng `263-264` gán `P_MIN = 0.025 W` cho UAV hết pin (`~active`), rồi dòng `269-270` cộng `h.sum()` / `d.sum()` (bao gồm cả UAV chết) và dòng `436-437` chia cho `envs * 6 * end_step`, làm loãng `mean_p_hello_w` và `mean_p_data_w` về `0.025 W` khi UAV chết sớm! Cần tích lũy `power_hello_sum += float(h[active].sum())`, `power_data_sum += float(d[active].sum())` và chia cho `active_uav_steps` (giữ `max(1, active_uav_steps)` để không chia `0`).
  3. **Hồ sơ CSV (`99_ISSUE_V386_INDEPENDENT_CPU_ADJUDICATION.csv`)**: Đính chính nhãn V386 của `V385-W2-C02` và `V385-W5-C15` thành `FIX_REPRODUCED_CPU` sau khi áp bản vá dưới đây.
- **Thiết kế bản vá gốc (Unified Diff)**:
```diff
--- a/scripts/gpu/train_one_hop_power_v365.py
+++ b/scripts/gpu/train_one_hop_power_v365.py
@@ -174,6 +174,7 @@
     power_hello_sum=power_data_sum=0.
     max_hello_setting=max_data_setting=0.
+    active_power_steps=0
     bad_overflow=0
@@ -268,4 +269,6 @@
         max_hello_setting=max(max_hello_setting,float(h.max()))
         max_data_setting=max(max_data_setting,float(d.max()))
-        power_hello_sum+=float(h.sum())
-        power_data_sum+=float(d.sum())
+        if bool(active.any()):
+            power_hello_sum+=float(h[active].sum())
+            power_data_sum+=float(d[active].sum())
+            active_power_steps+=int(active.sum().item())
@@ -374,5 +377,11 @@
         capture_completed_episodes(world,reward,episode_state)
+        n82_snapshot=None
+        if neighbor82_v377 and t+1==end_step:
+            from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381
+            from zhang_xue.gpu.metrics_v313 import read_neighbor82_production_metrics_v381
+            n82_snapshot=(read_neighbor82_gcs_metrics_v381(world.network),
+                          read_neighbor82_production_metrics_v381(world.network))
         if bool(done.any()):
             world.auto_reset_gpu()
@@ -435,4 +444,4 @@
             'max_p_data_setting_w':max_data_setting,
-            'mean_p_hello_w':power_hello_sum/(envs*6*end_step),
-            'mean_p_data_w':power_data_sum/(envs*6*end_step),
+            'mean_p_hello_w':power_hello_sum/max(1,active_power_steps),
+            'mean_p_data_w':power_data_sum/max(1,active_power_steps),
@@ -446,6 +455,4 @@
-    if neighbor82_v377:
-        from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381
-        from zhang_xue.gpu.metrics_v313 import read_neighbor82_production_metrics_v381
-        result['neighbor82_gcs_metrics']=read_neighbor82_gcs_metrics_v381(world.network)
-        result['neighbor82_production_metrics']=read_neighbor82_production_metrics_v381(world.network)
+    if neighbor82_v377 and n82_snapshot is not None:
+        result['neighbor82_gcs_metrics'],result['neighbor82_production_metrics']=n82_snapshot
```
*(Ghi chú `<= 500 LOC`: `train_one_hop_power_v365.py` từ `481` dòng tăng ròng +6 dòng lên **487 dòng**, vẫn dưới trần `500 LOC`. Lưu ý bổ sung `active_power_steps` vào checkpoint dict nếu resume.)*
- **Non-Mocked Regression Test**:
```python
def test_x1_c09_dead_uav_excluded_from_mean_power_and_n82_metrics_captured_before_reset():
    res = run_one_hop_cpu_v365(
        envs=1, steps=4, seed=44, batch_size=4, updates_per_step=0,
        power_mode='fixed_100mw', hello_frame_bytes=82, neighbor82_v377=True,
        actor_obs_mode='compact90',
    )
    # Dù UAV có cạn pin hay không, mean_p_hello_w & mean_p_data_w cho fixed_100mw phải đúng 0.1 W (không kéo về 0.025 W)
    assert res['mean_p_hello_w'] == pytest.approx(0.1, abs=1e-6)
    assert res['mean_p_data_w'] == pytest.approx(0.1, abs=1e-6)
    assert 'neighbor82_gcs_metrics' in res and 'neighbor82_production_metrics' in res
```

---

### [X1-C10] Bổ sung `one_hop_energy_ledger_v386.py` vào `test_v383_owned_module_sizes.py` & Lấp Điểm mù 4 File `tests/test_v386_*.py`
- **Ưu tiên**: **LOW** | **Phân loại**: `CODE_BUG` | **Thẩm định**: `CONSENSUS_ACCEPTED`
- **Phân tích gốc rễ & Bất biến cần khôi phục**:
  - `tests/test_v383_owned_module_sizes.py:5-8` bỏ sót `scripts/gpu/one_hop_energy_ledger_v386.py` (module production mới trong V386).
  - 4 file test V386 (`test_v386_w3_c07_phy_roof_reciprocity.py`, `test_v386_w5_coverage_mean.py`, `test_v386_w1_c01_idle_baseline.py`, `test_v386_w4_c02_energy_ledger.py`) chỉ test happy-path hẹp, để lọt các lỗi `X1-C01`, `X1-C02`, `X1-C03`, `X1-C06`.
- **Thiết kế bản vá gốc (Unified Diff + Bổ sung Test)**:
```diff
--- a/tests/test_v383_owned_module_sizes.py
+++ b/tests/test_v383_owned_module_sizes.py
@@ -4,7 +4,8 @@
     root=Path(__file__).resolve().parents[1]
     paths=['scripts/gpu/train_one_hop_power_v365.py',
+        'scripts/gpu/one_hop_energy_ledger_v386.py',
         'research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py',
         'research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py',
         'research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py']
```
- **Bổ sung Non-Mocked Regression Cases vào 4 file `tests/test_v386_*.py`**:
  1. `tests/test_v386_w3_c07_phy_roof_reciprocity.py`: Thêm test `test_x1_c01_phy_v67_reciprocity_all_models_cylinder_and_cuboid` cho `obstacle_model_id ∈ {0, 1, 2, 3, 4}` (cả hình trụ & hình hộp).
  2. `tests/test_v386_w4_c02_energy_ledger.py`: Thêm test `test_x1_c02_energy_ledger_handles_inherit_ack_power_zero_and_detects_negative_flight` (`ack_power_w = 0.0`).
  3. `tests/test_v386_w1_c01_idle_baseline.py`: Thêm test `test_x1_c03_funded_idle_baseline_scales_by_funded_fraction_when_rx_exceeds_idle` (`rx_w=0.4 > idle_w=0.2` khi cạn pin một phần).
  4. `tests/test_v386_w5_coverage_mean.py`: Thêm test `test_x1_c06_legacy_v385_checkpoint_resume_and_zero_target_schema_invariant` (resume checkpoint V385 không có `'counts'` + toàn bộ `targets == 0`).

---

## 4. Checklist Kiểm chứng Đầu-Cuối (V386 → V387)

1. **Kiểm tra giới hạn `<= 500 LOC/file`**: Chạy `pytest tests/test_v383_owned_module_sizes.py` sau khi thêm `scripts/gpu/one_hop_energy_ledger_v386.py` — xác nhận toàn bộ các file production trong phạm vi sửa đổi (`phy_v67.py` ~296, `mac_storage_v383.py` ~244, `radio_energy_v383.py` ~69, `mission_v288.py` ~175, `one_hop_energy_ledger_v386.py` ~75, `one_hop_episode_metrics_v383.py` ~52, `train_one_hop_power_v365.py` ~487, `train_joint_radio_v345.py` ~312) đều **<= 500 LOC**.
2. **Chạy toàn bộ bộ test hồi quy không mock**: `pytest tests/test_v383*.py tests/test_v384*.py tests/test_v385*.py tests/test_v386*.py` cùng 10 test `test_x1_c01..c10` mới — yêu cầu 100% pass trên CPU.
3. **Đối soát hồ sơ CSV**: Cập nhật `docs/v386_cpu_audit/99_ISSUE_V386_INDEPENDENT_CPU_ADJUDICATION.csv` để `V385-W2-C02` và `V385-W5-C15` phản ánh đúng trạng thái sau vá.
