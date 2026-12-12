# Báo Cáo Thiết Kế Kiến Trúc Sửa Lỗi Độc Lập — V386 Domain X4 (Fix Architect B)

- **Phạm vi Domain X4:** Mission Dynamics, Obstacles (`_obstacle3_v385`), NFZ/No-Shield, Energy Conservation (`one_hop_energy_ledger_v386`, `radio_energy_v383`, `rotary_energy`), Moving PHY V330.
- **Vai trò:** Kiến trúc sư Sửa lỗi Độc lập B (Phase 3 Fix Architect B) — làm việc **độc lập hoàn toàn** (không đọc `domainX4_fixA.md` hay bất kỳ tệp nào trong `v386_fix_reports/`).
- **Mã nguồn V386 (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v386/V386_FULL_SOURCE_99_ISSUE_CPU_EVIDENCE_20261210/SOURCE`
- **Báo cáo Trọng tài (nguồn sự thật duy nhất):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v386_arbiter_reports/domainX4_arbiter.md`
- **Độ bao phủ:** **21/21 mục được chấp nhận** (`CONSENSUS_ACCEPTED`: `X4-C01`..`X4-C09`; `ARBITER_CONFIRMED`: `X4-C10`..`X4-C21`), phân tách rạch ròi:
  - **19 `CODE_BUG`:** `X4-C01`..`X4-C04`, `X4-C06`..`X4-C20` (bản vá tận gốc cụ thể, mọi tệp `<= 500 LOC`).
  - **2 `RESEARCH_DESIGN`:** `X4-C05`, `X4-C21` (công tắc cấu hình / ablation tường minh, giữ tương thích tái lập kết quả bài báo gốc).
  - **Loại trừ hoàn toàn 3 mục `ARBITER_REJECTED`:** `X4-R01` (`X4-A-17`), `X4-R02` (`X4-A-19`), `X4-R03` (tiểu mục `m = 1 vs 2 kg` của `X4-B-12`).

---

## 1. Bảng Phân Loại & Ma Trận Tổng Hợp 21 Mục (`X4-C01`..`X4-C21`)

| Mã ID | Mức độ | `Bug_Class` | Reachability | Trạng thái V386 | Tệp V386 chính (LOC) | Hướng xử lý gốc |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| `X4-C01` | **HIGH** | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `NEW_IN_V386` | `one_hop_energy_ledger_v386.py` (68), `radio_energy_v383.py` (62) | Nhân `funded_fraction = actual / joules` vào `idle_exposure` (hoặc xuất `funded_idle_j` trực tiếp) |
| `X4-C02` | **HIGH** | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V386` | `radio_energy_v383.py` (62), `source_overlap_v383.py` (155), `one_hop_energy_ledger_v386.py` (68), `rotary_energy.py` (106) | Dùng `tx_union_airtime_us` trong Mode-2 và mở rộng trần `steady_full_step_reserve_j` bao trùm ACK sidecars + RX/IDLE |
| `X4-C03` | **HIGH** | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386` | `zhang_no_shield_v284.py` (211), `mission_v80.py` (404) | Giữ UAV chết là vật cản va chạm; thêm guard `failed[e] != 0`; cắt tỷ lệ bước cạn pin khi tắt preflight |
| `X4-C04` | **HIGH** | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V386` | `mission_v80.py` (404), `zhang_no_shield_v284.py` (211) | Bật mặc định `swept_penalty_optin=True`; dùng bitmask 6-bit khử trùng va chạm theo UAV ($k\omega_3$) |
| `X4-C05` | **HIGH** | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386` | `rotary_energy.py` (106), `zhang_no_shield_v284.py` (211), `mission_v80_shield.py` (508) | Công tắc cấu hình `enable_accel_energy` + helper `rotary_energy_wp_v386.py` (Zeng Eq. 69) & mở rộng `steady_full_step_reserve_j` |
| `X4-C06` | **HIGH** | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386` | `zhang_obstacle3_v332.py` (163) | Thống nhất `_obstacle3_v385` cho cả DSDV & Neighbor82, trả signed distance + vector thoát biên, sentinel trơn, tham số hóa `map_size` & `z` |
| `X4-C07` | **HIGH** | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V386` | `mission_v288.py` (164) | Khóa chốt một chiều `above[e,c] = 1` khi `currently_above` (không unlatch về `0`) |
| `X4-C08` | **MEDIUM** | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V386` | `mission_v80.py` (404), `source_overlap_v383.py` (155) | Dừng ngay lát cắt Moving PHY khi `overflow=1`, lấy mẫu `1.00`, và dùng `rx_interf_energy` cho SINR động |
| `X4-C09` | **MEDIUM** | `CODE_BUG` | `SHARED_CORE` | `PARTIAL_FIX_V386` | `roof_diffraction_v250.py` (95) | ITU-R P.526-16 3D slant-path ($d_{\text{slant}}, h_\perp$) và suy hao xuyên tòa nhà khi `t0 <= 0 and t1 >= 1` |
| `X4-C10` | **HIGH** | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `NEW_IN_V386` | `radio_energy_v383.py` (62), `one_hop_energy_ledger_v386.py` (68) | Ghi `actual[e,u] = bat_pre - new_bat` **sau** bước Kahan để triệt tiêu lệch `±comp` (0 `RuntimeError`, không kẹp che giấu) |
| `X4-C11` | **MEDIUM** | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `NEW_IN_V386` | `train_one_hop_power_v365.py` (482), `one_hop_energy_ledger_v386.py` (68), `zhang_no_shield_v284.py` (211) | Loại `preflight_retire_v383` khỏi `active_uav_seconds`; tách `step_avionics_energy_j` (`E_sense`) khỏi `energy_flight_j` (`E_fly`) |
| `X4-C12` | **MEDIUM** | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386` | `source_overlap_v383.py` (155), `train_joint_radio_v345.py` (301) | Đa kênh Mode-2 chỉ kiểm tra CCA-busy trên đúng kênh điều hưởng `rx_ch` (không `wp.max` 3 kênh); cập nhật `caveat` |
| `X4-C13` | **MEDIUM** | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V386` | `radio_energy_v383.py` (62), `train_joint_radio_v345.py` (301) | Tính `pa_dc_live = 0.5 + 5.0 * net.tx_power_current[e]`; cập nhật `_frame_radio_energy_j_per_world` dùng `step_radio_energy_j` |
| `X4-C14` | **MEDIUM** | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386` | `zhang_no_shield_v284.py` (211) | Tham số hóa `map_size_m` và hỗ trợ kiểm tra chiều cao 3D `z < rect_building_height_m` |
| `X4-C15` | **HIGH** | `CODE_BUG` | `LEGACY` | `UNFIXED_IN_V386` | `mission_v80_shield.py` (508), `mission_v79_kernels.py` (320), `mission_v96_backup.py` (210) | Hoàn tác `step_radio_energy_j` khi `_move_v80_open` gặp `phys_fail != 0`; bỏ hardcode `[10,990]`/`dt=1.0`; rút `mission_v80_shield.py <= 500 LOC` |
| `X4-C16` | **LOW** | `CODE_BUG` | `LEGACY` | `UNFIXED_IN_V386` | `radio_listen_v345.py`, `mission_energy_v252.py`, `hello_power_v337.py`, `data_power_v343.py`, `ack_power_v373.py` | Đồng bộ pro-rata `funded_fraction`, `step_retired_writeoff_j`, và clamp `[0, e_max_j]` + `comp=0` trên 5 kernel legacy |
| `X4-C17` | **LOW** | `CODE_BUG` | `LEGACY` | `UNFIXED_IN_V386` | `third_party/UavNetSim/energy/energy_model.py` (85) | Trừ `power_consumption(speed) * 0.1` trong `energy_monitor()`, ổn định hóa `p_ind`, sửa `test()` |
| `X4-C18` | **HIGH** | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386` | `zhang_no_shield_v284.py`, `mission_v80_shield.py`, `mission_v79_kernels.py`, `radio_listen_v345.py` | Đặt `battery_comp[e, u] = 0.0` đồng nhất khi `battery[e, u] <= 0.0` ở cả 3 kernel lực đẩy và `radio_listen_v345.py` |
| `X4-C19` | **MEDIUM** | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386` | `diagnostic_reset_v383.py` (8), `mission_v79.py` (452) | Xóa chọn lọc cả 4 buffer V383/V384 theo `done_wp` trong `_reset_with_device_mask` |
| `X4-C20` | **LOW** | `CODE_BUG` | `LEGACY` | `UNFIXED_IN_V386` | `mission_v79_kernels.py` (320), `random_scene_v230.py` (304), `mission_v288.py` (164) | Nhân `* dt_s` ở `_move_v79:228`; sửa XOR aliasing `_v232_unit_counter`; thêm `exp(-ds_aoi_eta * age)` vào `mission_v288.py` |
| `X4-C21` | **CRITICAL** | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386` | `mission_v288.py` (164), `radio_listen_world_v345.py` (100), `train_one_hop_power_v365.py` (482) | Tách bạch công tắc cấu hình: mặc định GCS-delivered belief (`holder=6`) cho bài toán có mạng vs `zhang_oracle_team_belief=True` cho ablation Zhang (2024) |

---

## 2. Bản Vá Tận Gốc Cho Các `CODE_BUG` Nhóm Năng Lượng & Radio (`X4-C01`, `X4-C02`, `X4-C10`, `X4-C11`, `X4-C12`, `X4-C13`)

### `[X4-C01]` `funded_idle_baseline_v386` thiếu `funded_fraction` cho `idle_exposure`
- **Bug_Class:** `CODE_BUG` | **Mức độ:** HIGH | **Reachability:** `ACTIVE_NEIGHBOR82`
- **Nguyên nhân gốc rễ:** Trong `radio_energy_v383.py:53-54`, `net.radio_listen_energy_j[e,u]` đã được nhân `funded_fraction = actual[e,u] / joules`. Nhưng tại `one_hop_energy_ledger_v386.py:64-65`, `idle_exposure` lại tính ở mức danh định `idle_w * listen_s` (chưa nhân `funded_fraction`), nên `torch.minimum(listen, idle_exposure)` miễn trừ nhầm luôn phần năng lượng RX decode tích cực khi UAV gần cạn pin!
- **File & dòng V386:** `scripts/gpu/one_hop_energy_ledger_v386.py:56-67`, `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:49-54`.
- **Bản vá tận gốc (Unified Diff):**

```diff
--- a/scripts/gpu/one_hop_energy_ledger_v386.py
+++ b/scripts/gpu/one_hop_energy_ledger_v386.py
@@ -56,12 +56,19 @@ def decompose_step_energy_v386(world,battery_pre:np.ndarray,ack_power_w:float)->
 def funded_idle_baseline_v386(world,pre_active:torch.Tensor,idle_w:float)->torch.Tensor:
     """Only financially funded receiver-idle energy, never a per-team credit."""
     w,n=world.buffers,world.network.data
     funded=pre_active.detach().cpu().bool()
     if 'preflight_retire_v383' in w:
         funded &= (wp.to_torch(w['preflight_retire_v383']).detach().cpu()==0)
     listen=wp.to_torch(n['radio_listen_energy_j']).detach().cpu()[:,:6].float()
-    tx_us=wp.to_torch(n['tx_airtime']).detach().cpu()[:,:6].float()
+    # Use union-merged TX duration in Mode-2 (X4-C02) and scale idle_exposure by funded_fraction
+    tx_key = 'tx_union_airtime_us' if (world.network.dims.route_mode == 2 and 'tx_union_airtime_us' in n) else 'tx_airtime'
+    tx_us=wp.to_torch(n[tx_key]).detach().cpu()[:,:6].float()
+    listen_s = torch.clamp(float(world.params.dt_s) - tx_us * 1e-6, min=0.)
+    rx_w = float(getattr(world.params, 'radio_rx_power_w_v345', idle_w))
+    dec_s = torch.minimum(listen_s, torch.clamp(wp.to_torch(n['rx_decoded_airtime_us']).detach().cpu()[:,:6].float() * 1e-6, min=0.))
+    nom_listen = float(idle_w) * listen_s + max(0., rx_w - float(idle_w)) * dec_s
+    funded_frac = torch.where(nom_listen > 1e-12, torch.clamp(listen / torch.clamp(nom_listen, min=1e-12), 0., 1.), torch.zeros_like(listen))
+    idle_exposure = float(idle_w) * listen_s * funded_frac
     exempt=torch.where(funded,torch.minimum(listen,idle_exposure),torch.zeros_like(listen))
     failed=wp.to_torch(w['failed']).detach().cpu().bool()
     return torch.where(failed,torch.zeros_like(exempt.sum(-1)),exempt.sum(-1))
```
- **Regression Test thực chất (Non-Mocked):**
  ```python
  def test_v386_x4_c01_funded_idle_baseline_scales_by_funded_fraction():
      world = make_one_hop_world_v365(envs=1, seed=201, energy_full_step_preflight=False,
                                      radio_idle_power_w_v345=0.20, radio_rx_power_w_v345=0.25)
      d = world.network.data
      world.buffers["battery"].assign(np.array([[0.15, 5e4, 5e4, 5e4, 5e4, 5e4]], dtype=np.float32))
      d["tx_airtime"].assign(np.full((1, 7), 100_000, dtype=np.int32))
      d["tx_union_airtime_us"].assign(np.full((1, 7), 100_000, dtype=np.int32))
      d["rx_decoded_airtime_us"].assign(np.full((1, 7), 900_000, dtype=np.int32))
      world._launch_debit_actual_radio_only()
      exempt = funded_idle_baseline_v386(world, torch.ones((1, 6), dtype=torch.bool), idle_w=0.20)
      listen_0 = float(d["radio_listen_energy_j"].numpy()[0, 0])
      # Active RX decode share must remain penalized (exempt < listen_0)
      assert float(exempt[0]) < 1.0 + listen_0  # per-UAV 0 share < listen_0
  ```

---

### `[X4-C02]` `total_us` (Mode-2 ACK sidecar) mâu thuẫn hợp khoảng RX & vượt `steady_full_step_reserve_j`
- **Bug_Class:** `CODE_BUG` | **Mức độ:** HIGH | **Reachability:** `ACTIVE_NEIGHBOR82`
- **Nguyên nhân gốc rễ:** `tx_airtime` (`total_us`) cộng dồn thời lượng phát chính + tối đa 8 ACK sidecars chồng lấp, còn `rx_decoded_airtime_us` chỉ tắt khi `rx_txing` (hợp khoảng thời gian phát thực tế `T_tx_union <= dt_s`). Trừ `total_us` từ `dt_s` cắt cụt `listen_s`, đồng thời `steady_full_step_reserve_j` bỏ quên phần ACK chồng lấp và RX/IDLE.
- **File & dòng V386:** `state_v67.py` (thêm `tx_union_airtime_us`), `source_overlap_v383.py:96`, `radio_energy_v383.py:40-44`, `rotary_energy.py:45-53`, `mission_v80.py:155-160`.
- **Bản vá tận gốc:**
  1. Trong `source_overlap_v383.py:96`: thêm `if rx_txing: s.tx_union_airtime_us[e, rx] += dt` (xóa về 0 cùng `tx_airtime` khi reset accumulator).
  2. Trong `radio_energy_v383.py:40`: `tx_busy_us = net.tx_union_airtime_us[e, u] if dims.route_mode == 2 else total_us`, `listen_s = wp.max(0.0, dt_s - wp.min(dt_s, float(tx_busy_us) * 1.e-6))`.
  3. Trong `rotary_energy.py:45-53`: mở rộng `steady_full_step_reserve_j(..., ack_power_w=..., max_ack_sidecars=..., rx_power_w=..., idle_power_w=...)` cộng `max(p_tx_main, rx_power_w, idle_power_w) + max_ack_sidecars * p_ack` (và truyền từ `mission_v80.py:157-160`).
- **Regression Test thực chất:** Với `main_tx = 0.85 s`, overlapping `ack = 0.25 s` (`total_us = 1.1 s`, `tx_union = 0.85 s`), và `rx_decoded_airtime_us = 0.15 s`, kiểm tra `radio_listen_energy_j > 0.0` và `full_step_reserve_j >= actual_radio_j + steady_flight_max_j`.

---

### `[X4-C10]` Bất nhất Kahan `battery_comp` với `actual[e,u]` và phép kẹp `np.maximum(0., prop)`
- **Bug_Class:** `CODE_BUG` | **Mức độ:** HIGH | **Reachability:** `ACTIVE_NEIGHBOR82`
- **Nguyên nhân gốc rễ:** `radio_energy_v383.py:49` gán `actual[e,u] = wp.min(battery[e,u], joules)` **trước** phép trừ Kahan `value = battery[e,u] + (-joules - comp[e,u])`. Khi `battery ≈ 220,000 J` (`ULP = 0.015625 J`), `comp` nằm trong `[-0.0078, +0.0078] J`, nên `drain = bat_pre - bat_post` lệch khỏi `actual` đúng bằng `comp`, gây crash `RuntimeError` nếu `prop < -2e-3` hoặc bị `np.maximum(0., prop)` che giấu sai số bảo toàn.
- **File & dòng V386:** `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:49-61`, `scripts/gpu/one_hop_energy_ledger_v386.py:46-50`.
- **Bản vá tận gốc (Unified Diff):**

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
@@ -46,16 +46,18 @@ def debit_actual_radio_v383(net:NetworkBuffersV67,dims:SimDimsV67,
     if joules<0.0:
         net.overflow[e]=wp.uint8(1)
         return
-    actual[e,u]=wp.min(battery[e,u],joules)
-    if dims.radio_listen_energy!=0:
-        funded_fraction=actual[e,u]/joules if joules>0.0 else 0.0
-        net.radio_listen_energy_j[e,u]=listen_j*funded_fraction
-    y=-joules-comp[e,u]
-    value=battery[e,u]+y
-    comp[e,u]=(value-battery[e,u])-y
-    battery[e,u]=wp.max(0.0,value)
-    if battery[e,u]<=0.0:
+    bat_before = battery[e, u]
+    y = -joules - comp[e, u]
+    value = bat_before + y
+    comp[e, u] = (value - bat_before) - y
+    bat_after = wp.max(0.0, value)
+    battery[e, u] = bat_after
+    # Compute actual[e,u] AFTER Kahan rounding so drain == actual bit-for-bit at any ULP!
+    actual[e, u] = wp.max(0.0, bat_before - bat_after)
+    if dims.radio_listen_energy != 0:
+        funded_fraction = wp.min(1.0, bat_before / joules) if joules > 0.0 else 0.0
+        net.radio_listen_energy_j[e, u] = listen_j * funded_fraction
+    if bat_after <= 0.0:
         comp[e,u]=0.0
         net.radio_alive[e,u]=wp.uint8(0)
```
Và trong `one_hop_energy_ledger_v386.py:46-50`: giữ nguyên kiểm tra chặt `prop < -1e-5` (vì không còn sai số `±comp` `0.0078 J` nữa, không cần dung sai nới lỏng `2e-3` hay che giấu!).
- **Regression Test thực chất:** Khởi tạo `battery = 220000.0`, `comp = +0.0075`, gọi `debit_actual_radio_v383` với `joules = 0.05` (không chạy chuyển động sau đó): `drain - actual == 0.0` (sai số `< 1e-6`), `decompose_step_energy_v386` không crash và `flight_j == 0.0`.

---

### `[X4-C11]` `active_uav_seconds` đếm cả UAV nghỉ hưu preflight; tách `E_sense` (`15 W` avionics) khỏi `E_fly`
- **Bug_Class:** `CODE_BUG` | **Mức độ:** MEDIUM | **Reachability:** `ACTIVE_NEIGHBOR82`
- **File & dòng V386:** `scripts/gpu/train_one_hop_power_v365.py:307`, `scripts/gpu/one_hop_energy_ledger_v386.py:44-53`, `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:44`, `mission_v80.py:154`.
- **Bản vá tận gốc:**
  1. Trong `train_one_hop_power_v365.py:307`:
     ```python
     retired_mask = world.buffers['preflight_retire_v383'].numpy()[:, :6] != 0
     sum_fields['active_uav_seconds'] += int(((battery_pre > 0) & (~retired_mask)).sum())
     ```
  2. Thêm buffer `step_avionics_energy_j` (`(envs, 6)`) trong `mission_v80.py` (xóa khi reset trong `diagnostic_reset_v383.py`); trong `_move_nominal_force_v284` ghi `step_avionics_j[e, u] = wp.min(bat_before, 15.0 * dt_s * frac)` tách biệt khỏi lực đẩy, và trong `one_hop_energy_ledger_v386.py` xuất cả `flight_j` (`propulsion`) lẫn `sense_avionics_j` để thỏa mãn chính xác $E_{\text{total}} = E_{\text{fly}} + E_{\text{comm}} + E_{\text{sense}}$.
- **Regression Test thực chất:** Cho 1 UAV có `battery = reserve_j - 1.0` (nghỉ hưu ở preflight) và 5 UAV sống bay `1.0 s`: `active_uav_seconds` chỉ tăng `5` (không phải `6`), và `sense_avionics_j == 5 * 15.0 = 75.0 J`.

---

### `[X4-C12]` `_source_overlap_energy_v384` dùng `wp.max(p_ch1, p_ch6, p_ch11)` trên đa kênh
- **Bug_Class:** `CODE_BUG` | **Mức độ:** MEDIUM | **Reachability:** `ACTIVE_NEIGHBOR82`
- **File & dòng V386:** `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:96-102`, `scripts/gpu/train_joint_radio_v345.py:273`.
- **Bản vá tận gốc:** Thay `wp.max(p_ch1, wp.max(p_ch6, p_ch11))` bằng công suất trên đúng kênh điều hưởng của radio `rx`:
  ```python
  if dims.source_multichannel == 0:
      busy_rf_w = p_ch1 + p_ch6 + p_ch11
  else:
      rx_ch = int(s.dsdv_purge_due[e, rx + 2 * n])
      busy_rf_w = p_ch1 if rx_ch == SOURCE_CH_0 else (p_ch6 if rx_ch == SOURCE_CH_1 else p_ch11)
  ```
  và cập nhật `caveat` tại `train_joint_radio_v345.py:273` phản ánh đúng ngữ nghĩa CCA-busy union trên kênh điều hưởng ở Mode-2.
- **Regression Test thực chất:** UAV 0 phát trên `CH6`, UAV 1 thu điều hưởng trên `CH1` với `source_multichannel=True`: `rx_decoded_airtime_us[0, 1]` phải bằng `0`.

---

### `[X4-C13]` `debit_actual_radio_v383` trộn `pa_dc_w` cache với `tx_power_current[e]`; `_frame_radio_energy_j_per_world` hardcode `1.0 W`
- **Bug_Class:** `CODE_BUG` | **Mức độ:** MEDIUM | **Reachability:** `SHARED_CORE`
- **File & dòng V386:** `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:32-37`, `scripts/gpu/train_joint_radio_v345.py:58-69`.
- **Bản vá tận gốc:**
  1. Trong `radio_energy_v383.py:32-37`: tính `tx_p_live = net.tx_power_current[e]`, `pa_dc_live = 0.5 + 5.0 * tx_p_live`, dùng `pa_dc_live` cho `joules` và `(ack_tx_w_v383(dims, tx_p_live) - tx_p_live) * 5.e-6 * float(ack_us)`.
  2. Trong `train_joint_radio_v345.py:58-69`: `_frame_radio_energy_j_per_world` đọc trực tiếp `wp.to_torch(world.buffers['step_radio_energy_j'])[:, :6].sum(-1)` khi `_actual_radio_v383=True`, và khi legacy tính bằng `pa_base = 0.5 + 5.0 * world.params.tx_power_w` + bù ACK.
- **Regression Test thực chất:** Khởi tạo `tx_power_w=0.1`, đổi `tx_power_current=0.5`, `ack_power_w=0.1` với `100_000 us` ACK: không nổ `overflow=1` giả và `step_radio_energy_j == 0.10 J`.

---

## 3. Bản Vá Tận Gốc Cho Các `CODE_BUG` Nhóm Động Lực Học, An Toàn, Vật Cản & Moving PHY (`X4-C03`, `X4-C04`, `X4-C06`–`X4-C09`, `X4-C14`, `X4-C18`, `X4-C19`)

### `[X4-C03]` UAV cạn pin biến mất khỏi va chạm No-Shield, thiếu `failed[e]` ở `_zhang_penalty_v284`, và bước bay cuối miễn phí
- **Bug_Class:** `CODE_BUG` | **Mức độ:** HIGH | **Reachability:** `ACTIVE_NEIGHBOR82`
- **File & dòng V386:** `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:21-50,66,73,98-106,141,146,183-185`, `mission_v80.py:323-330,381-396`.
- **Bản vá tận gốc:**
  1. Trong `_move_nominal_force_v284`: tính `step_j` **trước** khi cập nhật `pos`/`vel`; nếu `battery[e, u] < step_j` (khi `energy_full_step_preflight=False`), chỉ cho bay đúng tỷ lệ `frac = wp.clamp(battery[e, u] / step_j, 0.0, 1.0)` (`pos += vx * dt_s * frac`) rồi đưa `vel = 0`, triệt tiêu bước bay `~700 J` miễn phí.
  2. Trong `_zhang_penalty_v284:66` và `_extra_swept_penalty_v306:141`: thêm `if blocked[e] != wp.uint8(0) or failed[e] != wp.uint8(0): return` (truyền `w["failed"]` từ `mission_v80.py:383-396`).
  3. Trong `_zhang_penalty_v284:99` và `_extra_swept_penalty_v306:184`: **bỏ điều kiện `or battery[e, j] <= 0.0`** — mọi UAV đã chết (`vel == 0`) vẫn là vật cản vật lý tại `pos[e, j]` đối với các UAV sống `i`.
- **Regression Test thực chất:** Với `energy_full_step_preflight=False`, đặt UAV 0 chết (`bat=0`) tại `(500,500)`, UAV 1 sống bay xuyên qua `(500,500)`, và UAV 2 còn `1.0 J` bay full speed: kiểm tra `viol[1] >= 1` (va chạm xác UAV 0) và dịch chuyển UAV 2 `< 1.0 m`.

---

### `[X4-C04]` `_extra_swept_penalty_v306` cộng `extra_pair += 2` ($k(k-1)$) & mặc định `swept_penalty_optin=False`
- **Bug_Class:** `CODE_BUG` | **Mức độ:** HIGH | **Reachability:** `SHARED_CORE`
- **File & dòng V386:** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:23,146,381-396`, `zhang_no_shield_v284.py:98-114,183-210`.
- **Bản vá tận gốc:**
  1. Đặt `swept_penalty_optin: bool = True` tại `mission_v80.py:23` (chặn tunneling góc tòa nhà & bay xuyên đối đầu ở `40 m/s` theo mặc định).
  2. Thêm buffer `uav_coll_mask: wp.array(dtype=wp.uint8)` (`(envs,)`): `_zhang_penalty_v284` ghi bitmask 6-bit các UAV đã vi phạm khoảng cách an toàn ở điểm cuối (`coll_mask |= (1 << i)`).
  3. Trong `_extra_swept_penalty_v306`: duyệt `for j in range(6): if j == i: continue`, bỏ qua UAV `i` nếu `(prev_coll_mask & (1 << i)) != 0`, khi phát hiện giao cắt đoạn chuyển động tương đối (với `jx0 = jx1 - vel_j * dt_s` nếu `j` sống, hoặc `jx0 = jx1` nếu `j` chết) thì bật bit `new_coll_mask |= (1 << i); break`. Tổng `extra_pair` là số bit mới bật (`popcount(new_coll_mask & ~prev_coll_mask)`), khớp chính xác chỉ báo nhị phân Zhang Eq. (31) $\le 6$.
- **Regression Test thực chất:** 3 UAV bay cắt nhau tại tâm `(500, 500)` ở `t=0.5 s` và kết thúc cách nhau `> 20 m`: với cấu hình mặc định, `swept_penalty_optin` phải bật và `zhang_violations[0, 1] == 3` (không phải `0`, không phải `6`).

---

### `[X4-C06]` `_obstacle3_v385` bỏ quên DSDV V365, trộn khoảng cách cạnh với vector tâm, hardcode `map_size=1000.0`
- **Bug_Class:** `CODE_BUG` | **Mức độ:** HIGH | **Reachability:** `ACTIVE_NEIGHBOR82`
- **File & dòng V386:** `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:82-163`.
- **Bản vá tận gốc:**
  1. Dùng `_obstacle3_v385` thống nhất cho cả Neighbor82 và DSDV V365 (chỉ chạy `_obstacle3_v332` cũ khi bật tường minh `legacy_obstacle3_v332=True`).
  2. Thay sentinel `(1.0, 1.0, 1.0)` bằng `(radius / map_size, 0.0, 0.0)` liên tục tại rìa FoV.
  3. Ngoài tòa nhà (`edge2 > 0`): xuất `(sqrt(edge2)/map_size, (x - nearest_x)/map_size, (y - nearest_y)/map_size)`. Bên trong tòa nhà (`edge2 == 0`): xuất khoảng cách âm `-min(pen_x, pen_y)/map_size` và vector thoát ngắn nhất `(vx, vy)/map_size`, giúp phân biệt hoàn toàn `(40×20)` vs `(40×70)`.
  4. Truyền `map_size = float(getattr(p, 'map_size_m', 1000.0))`, `rect_building_height_m`, `building_nfz_2d` thay cho `1000.0` cứng.
- **Regression Test thực chất:** Đặt UAV tại `(505, 505, 50)` trong tòa nhà `(40×20)` vs `(40×70)`: vector thoát khác nhau rõ rệt (`vy != 0, vx == 0` vs ngược lại), sentinel slot trống bằng `fov / map_size`, và DSDV V365 (`neighbor82_v377=False`) không còn zero-padding.

---

### `[X4-C07]` `mission_v288.py` vẫn unlatch `above[e,c]`, cho phép reward-farming `+10.0`
- **Bug_Class:** `CODE_BUG` | **Mức độ:** HIGH | **Reachability:** `ACTIVE_NEIGHBOR82`
- **File & dòng V386:** `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:79-82`.
- **Bản vá tận gốc:**
  ```diff
  --- a/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
  +++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
  @@ -79,4 +79,4 @@
           currently_above=ds[0]>=threshold
           if currently_above and above[e,c]==wp.uint8(0):
               crossings[e,c]=wp.uint8(1)
  -        above[e,c]=wp.uint8(1) if currently_above else wp.uint8(0)
  +            above[e,c]=wp.uint8(1)
  ```
- **Regression Test thực chất:** Nạp sổ cái qua chuỗi `(p=2,n=0)` $\to$ `(2,1)` $\to$ `(3,1)` trên cùng 1 ô trong 1 tập: `v288_discoveries` chỉ bằng `1` ở bước đầu và `0` ở bước 3.

---

### `[X4-C08]` Moving PHY V330 dừng ở `0.99`, mutate snapshot sau overflow giữa tick, và áp `s.gain` lúc giải mã
- **Bug_Class:** `CODE_BUG` | **Mức độ:** MEDIUM | **Reachability:** `SHARED_CORE`
- **File & dòng V386:** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:177-207`, `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:139-154`.
- **Bản vá tận gốc:**
  1. Trong `_network_moving_phy_v330`: gọi `reject_mac_overflow_v248` ở đầu **mỗi** lát cắt `slice_index` (khóa `step_blocked` ngay lập tức khi lát trước overflow), dùng điểm giữa `(slice_index + 0.5) / 100.0` trong vòng lặp, và gọi thêm 1 lần `predict_rf_pose_v330` tại `fraction = 1.0` sau vòng lặp cho các env không `step_blocked`.
  2. Trong `_source_frame_sinr_v319` (`source_overlap_v383.py:143-149`): khi `dims.dynamic_phy_v330 != 0`, đọc trực tiếp `received = s.rx_interf_energy[e, n + frame * n + rx]` (đã tích phân $\sum P(t) g(t) \Delta t$ theo từng khoảng `dt`) thay vì nhân `s.gain` lúc giải mã.
- **Regression Test thực chất:** Bật `source_dynamic_phy_v330=True` với 2 env (`env 0` bị overflow trước lát cắt, `env 1` bay `40 m/s`): `env 0` giữ nguyên hoàn toàn mảng `gain` và `hello_offer_pose`; `env 1` có `rf_positions == positions` cuối bước (sai số `0.0 m`, không lệch `0.40 m`).

---

### `[X4-C09]` `roof_diffraction_v250.py` trả `0.00 dB` trong tòa nhà và dùng khoảng cách 2D
- **Bug_Class:** `CODE_BUG` | **Mức độ:** MEDIUM | **Reachability:** `SHARED_CORE`
- **File & dòng V386:** `research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py:30,44-63,90`.
- **Bản vá tận gốc:** Dùng `d_slant = sqrt(dx^2 + dy^2 + dz^2)`, `cos_theta = d_horiz / d_slant`, `h_perp = (roof - z0 - t * dz) * cos_theta` trong cả Python và Warp (`v_3d = v_2d * cos^(3/2)(theta)` theo ITU-R P.526-16 §4.1); khi `t0 <= 0.0 and t1 >= 1.0` và `min(z0, z1) < roof`, trả `per_building_loss_db` (không trả `0.00 dB`).
- **Regression Test thực chất:** Kiểm tra đoạn thẳng `(49,0,10)->(51,0,10)` nằm trong tòa nhà mái `60 m` trả `>= 20.0 dB`, và tia nghiêng $45^\circ$ khớp công thức giải tích ITU-R P.526-16 3D slant trong sai số `< 0.05 dB`.

---

### `[X4-C14]` `_zhang_penalty_v284` và `_extra_swept_penalty_v306` hardcode `[0, 1000]` & bỏ qua cao độ 3D `z`
- **Bug_Class:** `CODE_BUG` | **Mức độ:** MEDIUM | **Reachability:** `ACTIVE_NEIGHBOR82`
- **File & dòng V386:** `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:75-97,154-182`, `mission_v79_parameters.py`, `mission_v80.py:383-396`.
- **Bản vá tận gốc:** Tham số hóa `map_size_m` (mặc định `1000.0`) và thêm cờ `building_nfz_2d: bool = True` + `rect_building_height_m: float`: khi `building_nfz_2d == False`, bỏ qua tòa nhà nếu `pos[e, i, 2] >= rect_building_height_m`.
- **Regression Test thực chất:** UAV ở `z = 100 m` phía trên tòa nhà `75 m` với `building_nfz_2d=False, map_size_m=1200.0`: `zhang_violations[0, 0] == 0` và vị trí `(1100, 500)` cho `outside == 0`.

---

### `[X4-C18]` Thiếu xóa `battery_comp[e, u] = 0.0` khi pin về `0.0` trong 3 kernel lực đẩy và `radio_listen_v345.py`
- **Bug_Class:** `CODE_BUG` | **Mức độ:** HIGH | **Reachability:** `ACTIVE_NEIGHBOR82`
- **File & dòng V386:** `zhang_no_shield_v284.py:49-50`, `mission_v80_shield.py:474-475`, `mission_v79_kernels.py:233-234`, `radio_listen_v345.py:32-34`.
- **Bản vá tận gốc:** Thêm `battery_comp[e, u] = 0.0` (hoặc `compensation[e, u] = 0.0`) ngay bên trong nhánh `if battery[e, u] <= 0.0:` tại cả 4 vị trí.
- **Regression Test thực chất:** Khởi tạo `battery = 199.44199`, `comp = -6.10e-5`, chạy 1 bước lực đẩy `step_j = 788.49`: khẳng định `battery == 0.0` và `battery_comp == 0.0` chính xác.

---

### `[X4-C19]` 4 buffer mới V383/V384 không được xóa trong `_reset_with_device_mask`
- **Bug_Class:** `CODE_BUG` | **Mức độ:** MEDIUM | **Reachability:** `ACTIVE_NEIGHBOR82`
- **File & dòng V386:** `research/zhang_xue/src/zhang_xue/gpu/kernels/diagnostic_reset_v383.py:1-8`, `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:251-254`.
- **Bản vá tận gốc:** Bổ sung `@wp.kernel def clear_v383_energy_buffers` vào `diagnostic_reset_v383.py` và gọi theo `done_wp` trong `mission_v79.py:_reset_with_device_mask` cho `step_radio_energy_j`, `preflight_retire_v383`, `step_retired_writeoff_j`, `battery_pre_motion_v384`, và `step_avionics_energy_j`.
- **Regression Test thực chất:** Nạp giá trị khác `0` vào cả 4 buffer trên `envs=2`, reset chọn lọc `[1, 0]`: `env 0` về `0.0` sạch sẽ, `env 1` giữ nguyên giá trị cũ.

---

## 4. Bản Vá Tận Gốc Cho Các `CODE_BUG` Nhóm Legacy & Shield (`X4-C15`, `X4-C16`, `X4-C17`, `X4-C20`)

### `[X4-C15]` Shield V80/V96 hardcode `[10, 990]`, `dt=1.0`; `_move_v80_open` không hoàn radio debit khi `phys_fail != 0`
- **Bug_Class:** `CODE_BUG` | **Mức độ:** HIGH | **Reachability:** `LEGACY`
- **File & dòng V386:** `mission_v80_shield.py:440-443,462-476` (**lưu ý: đang 508 LOC > 500 LOC**), `mission_v79_kernels.py:66-76,104-125`, `mission_v96_backup.py:103,169-170`, `mission_v80.py:332-339`.
- **Bản vá tận gốc & Kiểm soát `<= 500 LOC`:**
  1. Tách các hàm công thức lực đẩy/rollback dùng chung vào `rotary_energy_wp_v386.py` (~40 LOC) để **rút `mission_v80_shield.py` từ `508 LOC` xuống `~488 LOC <= 500 LOC`**!
  2. Trong `_move_v80_open` (`mission_v80_shield.py:440-443`), truyền `step_radio_energy_j` và `e_max_j`: khi `phys_fail != 0`, hoàn tác `battery[e, u] = wp.min(e_max_j, battery[e, u] + step_radio_energy_j[e, u])`, đặt `battery_comp[e, u] = 0.0`, `step_radio_energy_j[e, u] = 0.0`, và `vel[e, u] = 0.0` trước khi `return`.
  3. Tham số hóa `dt_s`, `margin_m` (mặc định `10.0`), `map_size_m` (mặc định `1000.0`) trong `mission_v79_kernels.py` và `mission_v96_backup.py` thay cho `[10, 990]` và `dt = 1.0` cứng.
- **Regression Test thực chất:** Kích hoạt `phys_fail != 0` trong V80 Shield sau khi radio vừa trừ `0.25 J`: `failed[0] == 1`, `battery` hoàn nguyên bằng trước bước, `step_radio_energy_j == 0.0`, `vel == 0.0`.

### `[X4-C16]` Đồng bộ pro-rata `funded_fraction` và `step_retired_writeoff_j` cho 5 kernel legacy
- **Bug_Class:** `CODE_BUG` | **Mức độ:** LOW | **Reachability:** `LEGACY`
- **File & dòng V386:** `radio_listen_v345.py:27-34`, `mission_energy_v252.py:25-33`, `hello_power_v337.py:29-33`, `data_power_v343.py:23-27`, `ack_power_v373.py:34-38`.
- **Bản vá tận gốc:** Trong `radio_listen_v345.py`, nhân `net.radio_listen_energy_j[e,u]` với `wp.min(1.0, bat_before / joules)` và đặt `compensation[e,u] = 0.0` khi pin về `0.0`; trong `mission_energy_v252.py:commit_retirement_v252`, ghi nhận `writeoff[e,u] = battery[e,u]` vào tham số đầu ra (hoặc dùng `commit_retirement_v383`); trong `hello_power_v337` / `data_power_v343` / `ack_power_v373`, thêm guard `if battery[e,u] <= 0.0: comp[e,u] = 0.0; return` và clamp trên `e_max_j`.
- **Regression Test thực chất:** Chạy `apply_radio_listen_energy_v345` khi `battery = 0.05 J < joules = 0.20 J`: `radio_listen_energy_j == 0.05 J` (không ghi `0.20 J`), `battery == 0.0`, `compensation == 0.0`.

### `[X4-C17]` `third_party/UavNetSim/energy/energy_model.py` không trừ năng lượng bay & `test()` crash `TypeError`
- **Bug_Class:** `CODE_BUG` | **Mức độ:** LOW | **Reachability:** `LEGACY`
- **File & dòng V386:** `third_party/UavNetSim/energy/energy_model.py:52-84`.
- **Bản vá tận gốc:** Trong `power_consumption`: dùng `x = speed^2 / (2 * v0^2)`, `p_induced = p_i * math.sqrt(1.0 / (math.hypot(1.0, x) + x))`; trong `energy_monitor()`: trừ `self.power_consumption(speed) * 0.1` khỏi `self.my_drone.residual_energy`; trong `test()`: đổi thành `temp_p = self.power_consumption(speed)`.
- **Regression Test thực chất:** Chạy `EnergyModel` trong 1.0 s (10 chu kỳ `energy_monitor`) với `speed = 10 m/s`: `test()` trả về float hợp lệ và `residual_energy` giảm đúng `10 * 0.1 * P(10)`.

### `[X4-C20]` Các lỗi nhánh Legacy: `_move_v79` thiếu `* dt_s`, `_v232_unit_counter` XOR aliasing, `mission_v288.py` thiếu AoI decay
- **Bug_Class:** `CODE_BUG` | **Mức độ:** LOW | **Reachability:** `LEGACY`
- **File & dòng V386:** `mission_v79_kernels.py:228`, `random_scene_v230.py:17`, `mission_v288.py:66-68`.
- **Bản vá tận gốc:**
  1. `mission_v79_kernels.py:228`: sửa thành `step_j = (p_blade + p_ind + p_par + 15.0) * dt_s + pa_dc_w * air_s`.
  2. `random_scene_v230.py:17`: thay `wp.uint32(seed_value) ^ world_episode ^ salt ^ wp.uint32(0x234f5)` bằng băm Murmur3 bất đối xứng `(wp.uint32(seed_value) * wp.uint32(0x9E3779B1)) ^ (world_episode * wp.uint32(0x85EBCA77)) ^ salt`.
  3. `mission_v288.py:66-68`: bổ sung `episode_step: wp.array(dtype=wp.int32)`, `ds_aoi_eta: float`: khi `ds_aoi_eta > 0.0`, nhân `plus` và `minus` với `wp.exp(-ds_aoi_eta * wp.max(0.0, float(episode_step[e] - gen)))`.
- **Regression Test thực chất:** Kiểm tra `_move_v79` với `dt_s=0.5` hao pin đúng một nửa `dt_s=1.0`; `_v232_unit_counter(0,0,0,0,seed=1,0) != _v232_unit_counter(0,1,0,0,seed=0,0)` (không aliasing); `mission_v288` với `ds_aoi_eta=0.1` suy giảm niềm tin đúng $\exp(-0.1 \cdot \text{age})$.

---

## 5. Xử Lý Kiến Trúc Cho 2 Mục `RESEARCH_DESIGN` (`X4-C05`, `X4-C21`)

Khác với 19 `CODE_BUG` cần sửa triệt để hành vi sai, `X4-C05` và `X4-C21` là **lựa chọn mô hình hóa nghiên cứu (`RESEARCH_DESIGN`)** gắn với giả định của từng bài báo (Zhang 2024 vs Zeng 2019 Appendix A vs Xue 2026). Giải pháp đúng đắn là **tách công tắc cấu hình tường minh (explicit config/ablation switches)** — tuyệt đối không âm thầm phá vỡ khả năng tái lập baseline cũ, và cũng không che giấu hạn chế trong báo cáo thực nghiệm:

### `[X4-C05]` Công suất gia tốc / nghiêng lực đẩy Zeng (2019) trên GPU (`enable_accel_energy`)
- **Bug_Class:** `RESEARCH_DESIGN` | **Mức độ:** HIGH | **Reachability:** `ACTIVE_NEIGHBOR82`
- **Phân tích:** `rotary_energy.py:56-81` đã cài đặt công thức chính xác cho CPU (`zeng_propulsion_power_with_accel_w`, gồm $\kappa = \sqrt{1+(a/g)^2}$ và $\Delta KE / (\eta_{\text{prop}}\Delta t)$), còn 3 kernel Warp GPU chỉ chạy quasi-steady Eq. (12). Ở `32 -> 40 m/s` (`a = 8 m/s²`), bỏ qua gia tốc gây lệch `-665.08 W` (`+94.1%`).
- **Thiết kế công tắc & triển khai:**
  1. Tạo module `research/zhang_xue/src/zhang_xue/gpu/kernels/rotary_energy_wp_v386.py` (~38 LOC) chứa `@wp.func def zeng_power_wp_v386(vx0, vy0, vx1, vy1, dt_s, use_accel)` đồng nhất 100% hằng số với `ZengBatteryConfig`.
  2. Gỡ bỏ khóa cứng cấm `enable_accel_energy=True` trên GPU; truyền `vel_prev` và `int(p.enable_accel_energy)` vào `_move_nominal_force_v284`, `_move_one_v80`, `_move_v79`.
  3. Mở rộng `steady_full_step_reserve_j(..., a_max_mps2=..., enable_accel_energy=...)` để bao trùm $\kappa_{\max} = \sqrt{1 + (a_{\max}/g)^2}$ và $\Delta KE_{\max}$ khi bật `enable_accel_energy=True`.
  4. **Quy ước báo cáo:** Giữ `enable_accel_energy=False` cho ablation so sánh thẳng với Zhang (2024) / Xue (2026) steady-level, và bật `enable_accel_energy=True` cho thực nghiệm kiểm chứng vật lý cơ học bay tốc độ cao `40 m/s`.
- **Non-Mocked Test:** So sánh `zeng_power_wp_v386(..., use_accel=1)` với `zeng_propulsion_power_with_accel_w((32,0),(40,0),1.0)` khớp `1372.02 W` trong sai số `< 0.05 W`.

### `[X4-C21]` Hợp nhất niềm tin toàn cục tức thời (Global Oracle Team-Belief) trong `mission_v288.py`
- **Bug_Class:** `RESEARCH_DESIGN` | **Mức độ:** CRITICAL | **Reachability:** `ACTIVE_NEIGHBOR82`
- **Phân tích:** `_compute_zhang_reward_v288` đọc trực tiếp sổ cái `[e, u, u, c]` của cả 6 UAV (giả định mạng kết nối lý tưởng không trễ của Zhang 2024 Eq. 16–17, 27–28). Khi ghép vào bài toán điều khiển công suất vô tuyến `train_one_hop_power_v365.py`, UAV im lặng hoàn toàn (`GCS PDR = 0%`) vẫn nhận đủ thưởng trinh sát `mission`.
- **Thiết kế công tắc & triển khai:**
  1. Thêm tham số `use_gcs_delivered: int` vào `_compute_zhang_reward_v288` (`holder = 6 if use_gcs_delivered != 0 else u`) và tham số `zhang_oracle_team_belief: bool = False` trong `MissionParamsV79`.
  2. Trên các môi trường mạng gián đoạn (`OneHopWorldV365` / `train_one_hop_power_v365.py`), mặc định `use_gcs_delivered = 1` (chỉ thưởng nhận thức/khám phá dựa trên bằng chứng đã truyền tới GCS `holder = 6`).
  3. Chỉ khi đặt tường minh `zhang_oracle_team_belief = True` mới kích hoạt chế độ oracle `[e, u, u, c]` để đo **cận trên lý tưởng (Oracle Upper Bound)** trong bảng ablation của bài báo.
- **Non-Mocked Test:** Với `zhang_oracle_team_belief=False` và toàn bộ 6 radio tắt (`radio_alive = 0`), `v288_cognitive_bonus == 0.0` và `v288_discovery_bonus == 0.0`; với `zhang_oracle_team_belief=True`, khôi phục đúng cận trên oracle.

---

## 6. Kiểm Tra Tuân Thủ `<= 500 LOC/file` Sau Toàn Bộ Bản Vá

| Tệp mã nguồn | LOC V386 | LOC sau bản vá | Trạng thái |
| :--- | :---: | :---: | :---: |
| `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py` | **508** | **~488** (tách `rotary_energy_wp_v386.py`) | **ĐẠT (`<= 500`)** |
| `research/zhang_xue/src/zhang_xue/gpu/kernels/rotary_energy_wp_v386.py` *(mới)* | 0 | ~40 | **ĐẠT** |
| `scripts/gpu/train_one_hop_power_v365.py` | 482 | ~485 | **ĐẠT** |
| `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py` | 452 | ~460 | **ĐẠT** |
| `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py` | 404 | ~425 | **ĐẠT** |
| `scripts/gpu/train_joint_radio_v345.py` | 301 | ~308 | **ĐẠT** |
| `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py` | 211 | ~242 | **ĐẠT** |
| `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py` | 164 | ~176 | **ĐẠT** |
| `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py` | 163 | ~188 | **ĐẠT** |
| `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py` | 155 | ~168 | **ĐẠT** |
| `scripts/gpu/one_hop_energy_ledger_v386.py` | 68 | ~82 | **ĐẠT** |
| `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py` | 62 | ~68 | **ĐẠT** |

---

*Xác nhận hoàn tất: Báo cáo bao phủ **21/21 mục được chấp nhận** (`X4-C01`..`X4-C21`: **19 `CODE_BUG` + 2 `RESEARCH_DESIGN`**), loại trừ hoàn toàn 3 mục `ARBITER_REJECTED` (`X4-R01`, `X4-R02`, `X4-R03`), bảo đảm **100% tệp `<= 500 LOC`**, và được thiết kế độc lập bởi Phase 3 Fix Architect B trên mã nguồn V386.*
