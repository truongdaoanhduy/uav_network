# Báo Cáo Thiết Kế Kiến Trúc Sửa Lỗi Gốc — V385 Domain W4 (Fix Architect Agent B — Độc Lập)

- **Phạm vi Domain W4:** Mission Dynamics, Geometry, Sensing, Obstacles (`_obstacle3_v385`), NFZ/No-Shield, Rotary & Radio Energy Conservation (`energy_preflight_v383`, `radio_energy_v383`, `source_overlap_v383`), Moving PHY V330.
- **Vai trò:** Phase 3 Fix Architect Agent B — hoạt động **độc lập hoàn toàn** (không đọc `domainW4_fixA.md` hay bất kỳ tệp nào trong `v385_fix_reports/`).
- **Mã nguồn đối chiếu (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v385/V385_FULL_SOURCE_ROOT_CAUSES_CPU_EVIDENCE_20261210/SOURCE`
- **Báo cáo Trọng tài (nguồn sự thật duy nhất):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v385_arbiter_reports/domainW4_arbiter.md`
- **Độ bao phủ:** **19/19 lỗi đã xác nhận** (`CONSENSUS_ACCEPTED`: `V385-W4-C01`..`C08`; `ARBITER_CONFIRMED`: `V385-W4-C09`..`C19`). Loại trừ hoàn toàn các mục `ARBITER_REJECTED` (`W4-A-09`, `W4-A-11`, tiểu mục mass `2.0 vs 1.0` của `W4-B-12`, tiểu mục ACK của `W4-A-04`).
- **Chuẩn vật lý & kỹ thuật:** Tuân thủ nghiêm ngặt Zhang et al. (IEEE T-IV 2024, Eq. 1, 27–32), Xue et al. (Electronics 2026), Zeng et al. (IEEE TWC 2019, Eq. 12 & Appendix A Eq. 69), ITU-R P.526-16 §4.1, và **quy tắc `<= 500 LOC` trên mọi module**.

---

## 1. Ma Trận Tổng Hợp 19 Lỗi Xác Nhận V385 Domain W4

| Mã ID | Mức độ | Trạng thái & Reachability | V385_Status | Tệp V385 chính (LOC hiện tại) | Bất biến vật lý / kiến trúc cần khôi phục |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `V385-W4-C01` | **P0 (CRIT)** | `CONSENSUS` / `ACTIVE_NEIGHBOR82` | `INCOMPLETE_V385_FIX` | `radio_energy_v383.py` (57), `source_overlap_v383.py` (155), `rotary_energy.py` (106), `mission_v80.py` (404) | Phân hoạch thời gian thực $T_{\text{tx,union}} + T_{\text{listen}} = \Delta t$; cận dự trữ `steady_full_step_reserve_j` bao trùm cả ACK sidecar & RX/IDLE |
| `V385-W4-C02` | **P0 (CRIT)** | `CONSENSUS` / `ACTIVE_NEIGHBOR82` | `INCOMPLETE_V385_FIX` | `train_one_hop_power_v365.py` (501), `moving_network_endurance_v372.py` (198), `radio_energy_v383.py` (57), `zhang_no_shield_v284.py` (211) | Bảo toàn $B_{\text{pre}} - B_{\text{post}} = E_{\text{fly}} + E_{\text{sense}} + E_{\text{radio}}^{\text{actual}} + E_{\text{retire}}$; dùng `step_radio_energy_j` chống crash `propulsion_j < 0` |
| `V385-W4-C03` | **P0 (CRIT)** | `CONSENSUS` / `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V382` | `mission_v288.py` (163), `radio_listen_world_v345.py` (100) | Monotone discovery latch (`above` không gỡ chốt về 0) + giải mã UQ8.8 `/256.0` & suy giảm AoI khi `static_raw_count == 0` |
| `V385-W4-C04` | **P1 (HIGH)** | `CONSENSUS` / `ACTIVE_NEIGHBOR82` | `INCOMPLETE_V385_FIX` | `zhang_obstacle3_v332.py` (163) | Quan sát vật cản nhất quán cho cả DSDV & Neighbor82, có vector hướng biên gần nhất/signed distance, sentinel trơn tại rìa FoV, tham số hóa `map_size` & độ cao 3D |
| `V385-W4-C05` | **P1 (HIGH)** | `CONSENSUS` / `ACTIVE_NEIGHBOR82` | `INCOMPLETE_V385_FIX` | `zhang_no_shield_v284.py` (211), `mission_v80.py` (404) | UAV chết (`battery <= 0`) vẫn là vật cản va chạm vật lý; kiểm tra `failed[e] != 0` trong `_zhang_penalty_v284`; không cho bước bay miễn phí khi tắt preflight |
| `V385-W4-C06` | **P1 (HIGH)** | `CONSENSUS` / `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V382` | `mission_v80.py` (404), `zhang_no_shield_v284.py` (211) | Bật mặc định `swept_penalty_optin=True` chống xuyên góc/đối đầu ở `40 m/s`; khử trùng va chạm nhị phân theo UAV ($k\omega_3$ thay vì $k(k-1)\omega_3$) |
| `V385-W4-C07` | **P1 (HIGH)** | `CONSENSUS` / `SHARED_CORE` | `INCOMPLETE_V385_FIX` | `mission_v80.py` (404), `phy_motion_v330.py` (89), `source_overlap_v383.py` (155) | Moving PHY V330 cập nhật pose cuối bước `fraction=1.0`, khóa ngay khi `overflow` giữa 100 lát cắt, và tích phân đúng $P(t)\cdot g(t)$ theo thời gian |
| `V385-W4-C08` | **P2 (MED)** | `CONSENSUS` / `SHARED_CORE` | `OPEN_UNFIXED_FROM_V382` | `roof_diffraction_v250.py` (95) | ITU-R P.526-16 §4.1 3D slant-path ($v_{3D} = v_{2D}\cos^{3/2}\theta$); trả suy hao xuyên tòa nhà khi hai đầu mút nằm trong tòa nhà |
| `V385-W4-C09` | **P0 (CRIT)** | `ARBITER` / `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V382` | `mission_v288.py` (163), `radio_listen_world_v345.py` (100) | Loại bỏ rò rỉ oracle niềm tin toàn đội: mặc định đọc sổ cái đã truyền tới GCS (`holder = 6`), tách cờ `zhang_oracle_team_belief` |
| `V385-W4-C10` | **P1 (HIGH)** | `ARBITER` / `ACTIVE_NEIGHBOR82` | `NEW_REGRESSION` | `train_one_hop_power_v365.py` (501), `train_joint_radio_v345.py` (301) | Miễn trừ `idle_baseline` chỉ tính cho UAV thực sự hoạt động sau preflight, trừ theo từng UAV trước khi cộng tổng; không hardcode `1.0 W` TX baseline |
| `V385-W4-C11` | **P1 (HIGH)** | `ARBITER` / `ACTIVE_NEIGHBOR82` | `INCOMPLETE_V385_FIX` | `zhang_no_shield_v284.py` (211), `mission_v80_shield.py` (485), `mission_v79_kernels.py` (320), `radio_listen_v345.py` (34) | Bất biến Kahan: `battery[e,u] <= 0.0 => battery_comp[e,u] = 0.0` đồng nhất trên cả 3 kernel lực đẩy và `radio_listen_v345.py` |
| `V385-W4-C12` | **P1 (HIGH)** | `ARBITER` / `ACTIVE_NEIGHBOR82` | `NEW_REGRESSION` | `source_overlap_v383.py` (155), `train_joint_radio_v345.py` (301) | Đa kênh Mode-2 chỉ kiểm tra CCA-busy trên đúng kênh điều hưởng của radio `rx` (không `wp.max` cả 3 kênh); cập nhật metadata `caveat` |
| `V385-W4-C13` | **P1 (HIGH)** | `ARBITER` / `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V382` | `zhang_no_shield_v284.py` (211), `mission_v80_shield.py` (485), `rotary_energy.py` (106), YAML configs | Tích hợp công suất gia tốc Zeng (2019) Appendix A Eq. 69 (thrust-tilt $\kappa$ + $\Delta KE/\eta_{\text{prop}}$) trên GPU và bật/tham số hóa trong YAML |
| `V385-W4-C14` | **P2 (MED)** | `ARBITER` / `ACTIVE_NEIGHBOR82` | `NEW_REGRESSION` | `diagnostic_reset_v383.py` (8), `mission_v79.py` (452), `mission_v80.py` (404) | Xóa chọn lọc cả 4 buffer V383/V384 (`battery_pre_motion_v384`, `step_radio_energy_j`, `preflight_retire_v383`, `step_retired_writeoff_j`) trong `_reset_with_device_mask` |
| `V385-W4-C15` | **P2 (MED)** | `ARBITER` / `ACTIVE_NEIGHBOR82` | `OPEN_UNFIXED_FROM_V382` | `zhang_no_shield_v284.py` (211), `mission_v79_kernels.py` (320), `mission_v80.py` (404) | Nhất quán 3D chiều cao tòa nhà (`z < rect_building_height_m` khi `building_nfz_2d=False`) và tham số hóa biên bản đồ `map_size_m` thay cho `1000.0` |
| `V385-W4-C16` | **P3 (LOW)** | `ARBITER` / `SHARED_CORE` | `NEW_REGRESSION` | `radio_energy_v383.py` (57) | Tính `pa_dc_w` trực tiếp từ `net.tx_power_current[e]` (`0.5 + tx_p / 0.20`) thay vì cache `self.pa_dc_w` lúc khởi tạo |
| `V385-W4-C17` | **P1 (HIGH)** | `ARBITER` / `LEGACY` | `INCOMPLETE_V385_FIX` | `mission_v79_kernels.py` (320), `mission_v80_shield.py` (485), `mission_v96_backup.py` (210), `mission_v80.py` (404) | Bỏ hardcode `dt=1.0` & biên `[10, 990]`, nhân `* dt_s` tại `_move_v79:228`, và hoàn tác radio debit + đặt `vel=0` khi `_move_v80_open` gặp `phys_fail != 0` |
| `V385-W4-C18` | **P3 (LOW)** | `ARBITER` / `LEGACY` | `OPEN_UNFIXED_FROM_V382` | `hello_power_v337.py`, `data_power_v343.py`, `ack_power_v373.py`, `mission_energy_v252.py`, `radio_listen_v345.py`, `random_scene_v230.py` | Chặn cộng ngược pin & gắn cờ deprecation cho 5 kernel năng lượng legacy; thay băm XOR đối xứng trong `_v232_unit_counter` bằng SplitMix32/Murmur3 bất đối xứng |
| `V385-W4-C19` | **P3 (LOW)** | `ARBITER` / `LEGACY` | `OPEN_UNFIXED_FROM_V382` | `third_party/UavNetSim/energy/energy_model.py` (85) | Trừ `power_consumption(speed) * 0.1` khỏi `residual_energy` trong `energy_monitor()`, ổn định hóa `p_ind`, và sửa lỗi unpack 4 biến trong `test()` |

---

## 2. Thiết Kế Sửa Lỗi Gốc Chi Tiết (`V385-W4-C01` – `V385-W4-C06`)

### `V385-W4-C01`
- **Mức độ:** P0 (CRITICAL) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `INCOMPLETE_V385_FIX`
- **Nguyên nhân gốc rễ (Root Cause):**
  1. Trong Mode-2 (`source_overlap_v383.py:67,87,96-102`), một UAV có thể phát đồng thời khung chính và tối đa `SOURCE_PHY_ACK_CAP = 8` sidecar ACK chồng lấp. Bộ đếm `net.tx_airtime[e, u]` (`total_us`) cộng dồn thời lượng phát theo phép cộng đại số ($\sum_k t_{\text{tx},k}$, có thể vượt `1_000_000 us`), trong khi thời gian nghe thực tế (`rx_decoded_airtime_us`) chỉ dừng trong **hợp thời gian phát thực tế** $T_{\text{tx,union}} = |\bigcup_k I_k| \le \Delta t$.
  2. Tại `radio_energy_v383.py:39`, công thức `listen_s = wp.max(0.0, dt_s - float(total_us) * 1.e-6)` lấy $\Delta t$ trừ tổng cộng dồn `total_us` thay vì $T_{\text{tx,union}}$, khiến `listen_s` và `decoded_s` bị cắt cụt về `0.0 s` ngay khi tổng chồng lấp vượt $\Delta t$ dù radio thực tế vẫn nghe hàng trăm ms!
  3. Tại `rotary_energy.py:45-53` và `mission_v80.py:155-160`, `steady_full_step_reserve_j` chỉ dự phòng đúng `1.0 * dt_s` phát đơn công ở `tx_power_w` mà không tính tới: (a) công suất `ack_power_w_v373` lớn hơn `tx_power_w`, (b) năng lượng cộng thêm từ các sidecar ACK chồng lấp trong Mode-2, và (c) công suất RX/IDLE khi `rx_w` hoặc `idle_w` dương.
- **Các file & hàm/kernel cần sửa trong V385:**
  - `research/zhang_xue/src/zhang_xue/gpu/state_v67.py` (thêm mảng `tx_union_airtime_us: wp.array2d(dtype=wp.int32)` trong `NetworkBuffersV67` và khởi tạo/xóa trong `events_v67.py` / `network_v67.py`).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:62-103` (`_source_overlap_energy_v384`).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:38-45` (`debit_actual_radio_v383`).
  - `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:45-54` (`steady_full_step_reserve_j`).
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:155-160` (`__init__`).
- **Bản vá cụ thể (Unified Diff):**

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
@@ -94,6 +94,9 @@ if HAS_WARP:
                         elif ch == SOURCE_CH_2:
                             p_ch11+=rx_ack
+            if rx_txing:
+                # Exact union-merged TX duration for half-duplex listen partition
+                s.tx_union_airtime_us[e, rx] += dt
             if dims.radio_listen_energy != 0 and not rx_txing:
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
@@ -36,10 +36,13 @@ def debit_actual_radio_v383(net:NetworkBuffersV67,dims:SimDimsV67,
         joules+=net.data_extra_energy_j[e,u]
     joules+=(ack_tx_w_v383(dims,net.tx_power_current[e])-net.tx_power_current[e])*5.e-6*float(ack_us)
     if dims.radio_listen_energy!=0:
-        listen_s=wp.max(0.0,dt_s-float(total_us)*1.e-6)
+        # Use union-merged TX duration in Mode-2 so additive ACK sidecars never clip true listen time
+        tx_busy_us = net.tx_union_airtime_us[e, u] if dims.route_mode == 2 else total_us
+        tx_busy_s = wp.min(dt_s, wp.max(0.0, float(tx_busy_us) * 1.e-6))
+        listen_s = wp.max(0.0, dt_s - tx_busy_s)
         # In mode-2 this is union-merged CCA-busy RX exposure, not merely
         # successful PHY decode time. Keep key for checkpoint ABI.
         decoded_s=wp.min(listen_s,wp.max(0.0,float(net.rx_decoded_airtime_us[e,u])*1.e-6))
         listen_j=idle_w*listen_s+(rx_w-idle_w)*decoded_s
         net.radio_listen_energy_j[e,u]=listen_j
         joules+=listen_j
```

```diff
--- a/research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py
+++ b/research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py
@@ -45,10 +45,21 @@ def zeng_propulsion_power_w(v_mps: float, cfg: ZengBatteryConfig = ZengBatteryCo
 def steady_full_step_reserve_j(
     v_max_mps: float, dt_s: float, tx_power_w: float,
     cfg: ZengBatteryConfig = ZengBatteryConfig(),
+    *,
+    ack_power_w: float | None = None,
+    max_ack_sidecars: int = 0,
+    rx_power_w: float = 0.0,
+    idle_power_w: float = 0.0,
 ) -> float:
-    """Upper bound for steady level flight + at most one tick of own airtime."""
+    """Strict upper bound for one tick: flight + avionics + worst-case TX/ACK sidecars + RX/IDLE."""
     v = float(v_max_mps)
     p_blade_max = cfg.p0_w * (1.0 + 3.0 * (v / cfg.u_tip_mps) ** 2)
     p_parasite_max = 0.5 * cfg.d0 * cfg.rho * cfg.s * cfg.area_m2 * v ** 3
-    return dt_s * (p_blade_max + cfg.pi_w + p_parasite_max + cfg.avionics_w + rf_pa_dc_power_w(tx_power_w))
+    p_tx_main = rf_pa_dc_power_w(tx_power_w)
+    p_ack = rf_pa_dc_power_w(tx_power_w if ack_power_w is None else ack_power_w)
+    # Mode-2 additive ACK sidecars can overlap main TX; bound total radio power strictly
+    p_radio_max = max(p_tx_main, rx_power_w, idle_power_w) + max(0, int(max_ack_sidecars)) * p_ack
+    return dt_s * (p_blade_max + cfg.pi_w + p_parasite_max + cfg.avionics_w + p_radio_max)
```
Và tại `mission_v80.py:155-160`: truyền `max_tx_w = max(p.tx_power_w, 0.5 if (p.hello_power_control_v337 or p.data_power_control_v343) else 0.0)`, `ack_power_w=p.ack_power_w_v373`, `max_ack_sidecars=SOURCE_PHY_ACK_CAP if p.route_mode == 2 else 0`, `rx_power_w=p.radio_rx_power_w_v345`, `idle_power_w=p.radio_idle_power_w_v345`.

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:**
  - `radio_energy_v383.py`: 57 → 60 LOC; `source_overlap_v383.py`: 155 → 158 LOC; `rotary_energy.py`: 106 → 117 LOC; `mission_v80.py`: 404 → 412 LOC (tất cả đều `< 500 LOC`).
  - Bảo toàn hoàn toàn quy ước `clear_accumulators` trong `events_v67.py` (thêm `s.tx_union_airtime_us[e, r] = 0` tại chỗ xóa bộ tích lũy để hỗ trợ cả Moving PHY V330).
  - Trong Mode-0/1 (`route_mode != 2`), giữ nguyên `total_us` (không có sidecar chồng lấp).
- **Thiết kế Regression Test thực chất (`pytest`):**
  ```python
  def test_v385_w4_c01_mode2_union_tx_preserves_listen_and_reserve_bound():
      """Fails on V385 where additive total_us=1.1s clips listen_s=0 and reserve_j under-bounds ACK."""
      world = make_one_hop_world_v365(envs=1, seed=101, ack_power_w_v373=0.5, radio_rx_power_w_v345=0.3)
      d = world.network.data
      # Simulate 0.6s union TX + 0.5s overlapping ACK sidecars (total_us=1.1s) and 0.35s RX busy
      d["tx_airtime"].assign(np.full((1, 7), 1_100_000, dtype=np.int32))
      d["tx_union_airtime_us"].assign(np.full((1, 7), 600_000, dtype=np.int32))
      d["rx_decoded_airtime_us"].assign(np.full((1, 7), 350_000, dtype=np.int32))
      d["hello_tx_airtime_us"].assign(np.zeros((1, 7), dtype=np.int32))
      d["data_tx_airtime_us"].assign(np.full((1, 7), 600_000, dtype=np.int32))
      world._launch_debit_actual_radio_only()
      listen_j = float(d["radio_listen_energy_j"].numpy()[0, 0])
      # True listen_s = 1.0 - 0.6 = 0.4s; decoded_s = 0.35s -> listen_j > 0.09 J (V385 gives 0.0!)
      expected_listen = 0.2 * 0.4 + (0.3 - 0.2) * 0.35
      assert np.isclose(listen_j, expected_listen, atol=1e-4)
      # Preflight reserve must strictly bound worst-case step energy
      assert world.full_step_reserve_j >= (
          world.buffers["step_radio_energy_j"].numpy()[0, 0] + steady_flight_max_j(world.params)
      )
  ```

---

### `V385-W4-C02`
- **Mức độ:** P0 (CRITICAL) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `INCOMPLETE_V385_FIX`
- **Nguyên nhân gốc rễ (Root Cause):**
  1. V383 tạo `w["step_radio_energy_j"]` và tính đúng `actual[e, u] = wp.min(battery[e, u], joules)` trong `radio_energy_v383.py:49`, nhưng **không có bất kỳ script nào đọc `step_radio_energy_j`**!
  2. `train_one_hop_power_v365.py:304-307` trừ tổng danh nghĩa chưa clamp `(hello_j + data_j + other_j + listen_j)` vào `drain` đã clamp ở `0.0` $\Rightarrow$ khi `battery_pre < radio_j`, `propulsion_j < -1e-3` làm **crash toàn bộ tiến trình huấn luyện** bằng `RuntimeError("V373 negative energy")`.
  3. `moving_network_endurance_v372.py:92` tính `flight_energy += newdrain - (newhello + newdata + newother + newlisten)` mà **không trừ `step_retired_writeoff_j`** (làm `~4,350 J` pin nghỉ hưu bị ghi khống vào `flight_energy`) và cũng không dùng `step_radio_energy_j`.
  4. `zhang_no_shield_v284.py:44` gộp `15.0 W * dt_s` avionics (`E_sense`) chung vào năng lượng bay (`E_fly`) mà không ghi tách `step_avionics_energy_j`, làm mờ ranh giới $E_{\text{total}} = E_{\text{fly}} + E_{\text{comm}} + E_{\text{sense}}$.
- **Các file & hàm/kernel cần sửa trong V385:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:152-155,326-330` (thêm buffer `step_avionics_energy_j`).
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:43-50` (ghi tách `step_avionics_energy_j`).
  - **Tạo helper module gọn (`~45 LOC`):** `scripts/gpu/energy_ledger_v385.py` để giữ `train_one_hop_power_v365.py` **dưới 500 LOC** (hiện đang 501 LOC!) và dùng chung cho cả `train_one_hop_power_v365.py:281-316` lẫn `moving_network_endurance_v372.py:76-93`.
- **Bản vá cụ thể (Code Snippet / Unified Diff):**

```python
# New file: scripts/gpu/energy_ledger_v385.py (~42 LOC)
"""Exact clamped battery energy conservation ledger (E_total = E_fly + E_sense + E_comm + E_retire)."""
from __future__ import annotations
import numpy as np

def step_energy_breakdown_v385(world, battery_pre: np.ndarray, ack_power_w: float) -> dict[str, float]:
    n = world.network.data
    us = n["tx_airtime"].numpy()[:, :6].astype(np.float64)
    hu = n["hello_tx_airtime_us"].numpy()[:, :6].astype(np.float64)
    du = n["data_tx_airtime_us"].numpy()[:, :6].astype(np.float64)
    hx = n["hello_extra_energy_j"].numpy()[:, :6].astype(np.float64)
    dx = n["data_extra_energy_j"].numpy()[:, :6].astype(np.float64)
    listen = n["radio_listen_energy_j"].numpy()[:, :6].astype(np.float64)
    ack_us = us - hu - du
    if bool((ack_us < -2).any()):
        raise RuntimeError("Negative ACK/other PHY airtime in V385")
    pa_base = 0.5 + float(world.params.tx_power_w) / 0.2
    hello_nom = np.maximum(0.0, hu * 1e-6 * pa_base + hx)
    data_nom = np.maximum(0.0, du * 1e-6 * pa_base + dx)
    ack_nom = np.maximum(0.0, ack_us * 1e-6 * (0.5 + float(ack_power_w) / 0.2))
    listen_nom = np.maximum(0.0, listen)
    radio_nom = hello_nom + data_nom + ack_nom + listen_nom
    # Use exact GPU-clamped actual radio debit from debit_actual_radio_v383
    radio_act = world.buffers["step_radio_energy_j"].numpy()[:, :6].astype(np.float64)
    scale = np.where(radio_nom > 1e-12, np.minimum(1.0, radio_act / np.maximum(radio_nom, 1e-12)), 0.0)
    battery_post = world.buffers["battery"].numpy().astype(np.float64)
    drain = np.maximum(0.0, battery_pre - battery_post)
    retired = world.buffers["step_retired_writeoff_j"].numpy().astype(np.float64)
    motion_avail = drain - retired - radio_act
    if float(motion_avail.min()) < -1e-3:
        raise RuntimeError(f"V385 energy conservation violation: min_motion_j={motion_avail.min():.6f}")
    motion_avail = np.maximum(0.0, motion_avail)
    avionics = (
        np.minimum(motion_avail, world.buffers["step_avionics_energy_j"].numpy().astype(np.float64))
        if "step_avionics_energy_j" in world.buffers else np.zeros_like(motion_avail)
    )
    propulsion = np.maximum(0.0, motion_avail - avionics)
    return {
        "hello_j": float((hello_nom * scale).sum()),
        "data_j": float((data_nom * scale).sum()),
        "ack_j": float((ack_nom * scale).sum()),
        "listen_j": float((listen_nom * scale).sum()),
        "radio_actual_j": float(radio_act.sum()),
        "avionics_j": float(avionics.sum()),
        "propulsion_j": float(propulsion.sum()),
        "retired_j": float(retired.sum()),
        "drain_j": float(drain.sum()),
    }
```

```diff
--- a/scripts/gpu/train_one_hop_power_v365.py
+++ b/scripts/gpu/train_one_hop_power_v365.py
@@ -281,28 +281,12 @@
-        us=n['tx_airtime'].numpy()[:,:6].astype(np.float64)
-        ...
-        propulsion_j=drain-retired_j-(hello_j+data_j+other_j+listen_j)
-        if min(hello_j,data_j,other_j,listen_j,propulsion_j)<-1e-3:
-            raise RuntimeError(...)
+        eb = step_energy_breakdown_v385(world, battery_pre, ack_power_w)
+        hello_j, data_j, ack_j, listen_j = eb['hello_j'], eb['data_j'], eb['ack_j'], eb['listen_j']
+        other_j, propulsion_j, retired_j, drain = ack_j, eb['propulsion_j'], eb['retired_j'], eb['drain_j']
+        sum_fields['energy_sense_avionics_j'] = sum_fields.get('energy_sense_avionics_j', 0.0) + eb['avionics_j']
```
*(Thay thế tương tự 16 dòng `moving_network_endurance_v372.py:77-93` bằng `eb = step_energy_breakdown_v385(w, bpre, ack_power_w)`, cộng `retired_energy += eb["retired_j"]` và `flight_energy += eb["propulsion_j"]`.)*

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:**
  - **Cải thiện LOC:** `train_one_hop_power_v365.py` giảm từ **501 LOC → ~482 LOC** (đưa trở lại hợp lệ `<= 500 LOC`!), `moving_network_endurance_v372.py` giảm từ 198 → ~188 LOC, `energy_ledger_v385.py` mới chỉ ~42 LOC.
  - Khi pin không bị clamp (`battery_pre >= radio_nom`), `scale == 1.0` chính xác, giữ nguyên giá trị số học của các tập bình thường, đồng thời tách minh bạch `energy_sense_avionics_j` khỏi `energy_flight_j`.
- **Thiết kế Regression Test thực chất (`pytest`):**
  ```python
  def test_v385_w4_c02_clamped_radio_no_negative_propulsion_and_writeoff_excluded():
      """Fails on V385: battery=0.05 J with preflight=False crashes with RuntimeError('V373 negative energy')."""
      world = make_one_hop_world_v365(envs=1, seed=102, energy_full_step_preflight=False)
      bat = world.buffers["battery"].numpy()
      bat[0, 0] = 0.05  # Less than ~0.20 J radio listen energy
      world.buffers["battery"].assign(bat)
      bpre = bat.astype(np.float64).copy()
      world.step_radio_power(
          wp.zeros((1, 6, 2), dtype=wp.float32), wp.zeros((1, 6), dtype=wp.int32),
          torch.full((1, 6), 0.1), torch.full((1, 6), 0.1),
      )
      eb = step_energy_breakdown_v385(world, bpre, ack_power_w=0.1)
      assert eb["propulsion_j"] >= 0.0
      # Exact conservation identity: drain == propulsion + avionics + radio_actual + retired
      lhs = eb["drain_j"]
      rhs = eb["propulsion_j"] + eb["avionics_j"] + eb["radio_actual_j"] + eb["retired_j"]
      assert np.isclose(lhs, rhs, atol=1e-4)
  ```

---

### `V385-W4-C03`
- **Mức độ:** P0 (CRITICAL) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `OPEN_UNFIXED_FROM_V382`
- **Nguyên nhân gốc rễ (Root Cause):**
  1. Tại `mission_v288.py:78-81`, `above[e, c] = wp.uint8(1) if currently_above else wp.uint8(0)` gỡ chốt về `0` mỗi khi $m(T)$ rơi xuống dưới `threshold` (do 1 lần đo hụt $1 - P_d = 0.1$), cho phép 1 UAV đứng tại chỗ thu hoạch thưởng khám phá $\omega_2 = +10.0$ lặp lại vô hạn trên cùng 1 ô (vi phạm Zhang 2024 Eq. 28).
  2. Tại `mission_v288.py:66-67`, `ledger_pos` và `ledger_neg` được ép kiểu thẳng sang `float` mà **không chia `/256.0`** (giải mã UQ8.8) và **không nhân suy giảm AoI** $\exp(-\eta \cdot \text{age})$ khi `static_raw_count == 0` (trái với `_reward_v79`).
- **Các file & hàm/kernel cần sửa trong V385:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:48-82,119-131` (`_compute_zhang_reward_v288`, `apply_zhang_reward_v288`).
- **Bản vá cụ thể (Unified Diff):**

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
@@ -48,34 +48,43 @@ if HAS_WARP:
     def _compute_zhang_reward_v288(net: NetworkBuffersV67,
                                    prev_u: wp.array2d(dtype=wp.float32),
                                    above: wp.array2d(dtype=wp.uint8),
                                    deltas: wp.array2d(dtype=wp.float32),
                                    crossings: wp.array2d(dtype=wp.uint8),
                                    blocked: wp.array(dtype=wp.uint8),
                                    failed: wp.array(dtype=wp.uint8),
+                                   episode_step: wp.array(dtype=wp.int32),
                                    logmf: float,logme:float,threshold:float,
+                                   ds_aoi_eta: float, static_raw_count: int,
+                                   use_gcs_delivered: int,
                                    zhang_max: int):
         e,c=wp.tid()
         deltas[e,c]=0.0
         crossings[e,c]=wp.uint8(0)
         if blocked[e]!=wp.uint8(0) or failed[e]!=wp.uint8(0):
             return
         p=float(0.0)
         n=float(0.0)
+        cur_step = episode_step[e]
         for u in range(N_UAV):
-            if net.ledger_gen[e,u,u,c] >= 0:
-                plus=float(net.ledger_pos[e,u,u,c])
-                minus=float(net.ledger_neg[e,u,u,c])
+            holder = 6 if use_gcs_delivered != 0 else u
+            gen = net.ledger_gen[e, holder, u, c]
+            if gen >= 0:
+                plus = float(net.ledger_pos[e, holder, u, c])
+                minus = float(net.ledger_neg[e, holder, u, c])
+                if static_raw_count == 0:
+                    age = wp.max(0.0, float(cur_step - gen))
+                    decay = wp.exp(-ds_aoi_eta * age)
+                    plus = (plus / 256.0) * decay
+                    minus = (minus / 256.0) * decay
                 if zhang_max != 0:
                     p=wp.max(p,plus)
                     n=wp.max(n,minus)
                 else:
                     p+=plus
                     n+=minus
         ds=_ds_v79(p,n,logmf,logme)
         # Exact consecutive-step delta (may be negative with conflicting evidence).
         deltas[e,c]=prev_u[e,c]-ds[2]
         prev_u[e,c]=ds[2]
         currently_above=ds[0]>=threshold
+        # Monotone one-shot discovery latch (Zhang 2024 Eq. 28): never unlatch within an episode.
         if currently_above and above[e,c]==wp.uint8(0):
             crossings[e,c]=wp.uint8(1)
-        above[e,c]=wp.uint8(1) if currently_above else wp.uint8(0)
+            above[e,c]=wp.uint8(1)
```
*(Truyền thêm `b['episode_step']`, `float(world.params.ds_aoi_eta)`, `int(world.params.static_raw_count)`, `int(use_gcs_delivered)` trong `apply_zhang_reward_v288`.)*

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:**
  - `mission_v288.py`: 163 → 175 LOC (`<= 500 LOC`).
  - `_clear_zhang_reward_v288` đã xóa `above[e, c] = 0` khi reset tập mới nên mỗi tập vẫn đếm đúng tối đa 1 lần/ô.
- **Thiết kế Regression Test thực chất (`pytest`):**
  ```python
  def test_v385_w4_c03_monotone_latch_and_uq88_decoding():
      """Fails on V385: oscillation re-awards +10.0 and UQ8.8=256 saturates immediately."""
      world = make_mission_v288(envs=1, seed=103, static_raw_count=False, ds_aoi_eta=0.1)
      # 1) UQ8.8 = 256 (=1.0 obs) at gen=0, step=10 -> effective p = exp(-1) = 0.368 -> m(T) < 0.95
      set_ledger(world.network.data, e=0, holder=0, u=0, c=7, p=256, n=0, gen=0)
      world.buffers["episode_step"].assign(np.array([10], dtype=np.int32))
      apply_zhang_reward_v288(world, use_gcs_delivered=0)
      assert int(world.buffers["v288_discoveries"].numpy()[0]) == 0

      # 2) Oscillation (p=2,n=0) -> (2,1) -> (3,1) in static_raw_count=True must fire ONLY ONCE
      w2 = make_mission_v288(envs=1, seed=103, static_raw_count=True)
      set_ledger(w2.network.data, e=0, holder=0, u=0, c=7, p=2, n=0, gen=1)
      apply_zhang_reward_v288(w2, use_gcs_delivered=0)
      assert int(w2.buffers["v288_discoveries"].numpy()[0]) == 1
      set_ledger(w2.network.data, e=0, holder=0, u=0, c=7, p=2, n=1, gen=2)
      apply_zhang_reward_v288(w2, use_gcs_delivered=0)
      set_ledger(w2.network.data, e=0, holder=0, u=0, c=7, p=3, n=1, gen=3)
      apply_zhang_reward_v288(w2, use_gcs_delivered=0)
      assert int(w2.buffers["v288_discoveries"].numpy()[0]) == 0
  ```

---

### `V385-W4-C04`
- **Mức độ:** P1 (HIGH) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `INCOMPLETE_V385_FIX`
- **Nguyên nhân gốc rễ (Root Cause):**
  Tại `zhang_obstacle3_v332.py:82-162`:
  1. `_obstacle3_v385` trả về `(sqrt(edge2)/map_size, (x-cx)/map_size, (y-cy)/map_size)` — trộn khoảng cách tới **mép** với vector tới **tâm** mà không cung cấp `(hx, hy)` hay vector tới điểm biên gần nhất `(edx, edy)`, nên khi ở bên trong tòa nhà (`edge2 == 0`), Actor không thể phân biệt tòa nhà `(20×60)` với `(60×20)` để chọn hướng thoát ngắn nhất.
  2. Sentinel `(1.0, 1.0, 1.0)` tạo bước nhảy gián đoạn lớn từ `radius/map_size` (`0.05–0.10`) lên `1.0` tại rìa FoV.
  3. Gắn cứng `map_size = 1000.0` và bỏ qua kiểm tra chiều cao 3D (`z >= rect_building_height_m` khi chế độ 3D).
  4. Dòng 157 chỉ bật `_obstacle3_v385` cho `neighbor82_v377=True`, để nhánh DSDV V365 dùng `_obstacle3_v332` cũ (còn lỗi zero-padding và xếp hạng theo tâm).
- **Các file & hàm/kernel cần sửa trong V385:**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:81-163` (`_obstacle3_v385`, `obstacle3_from_world_v332`).
- **Bản vá cụ thể (Unified Diff):**

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py
@@ -81,16 +81,22 @@ if HAS_WARP:
     @wp.kernel
     def _obstacle3_v385(
         positions: wp.array3d(dtype=wp.float32),
         buildings: wp.array2d(dtype=wp.float32),
         output: wp.array3d(dtype=wp.float32),
         count: int,
         stride: int,
         radius: float,
         map_size: float,
+        rect_height_m: float,
+        nfz_2d: int,
     ):
         e,u=wp.tid()
         x=positions[e,u,0]
         y=positions[e,u,1]
+        z=positions[e,u,2]
         radius2=radius*radius
+        # Continuous out-of-FoV sentinel at radius/map_size (no 0.1->1.0 discontinuity)
+        r_norm = radius / map_size
         for k in range(MAX_RECT_V332):
-            output[e,u,3*k]=1.0
-            output[e,u,3*k+1]=1.0
-            output[e,u,3*k+2]=1.0
+            output[e,u,3*k]=r_norm
+            output[e,u,3*k+1]=0.0
+            output[e,u,3*k+2]=0.0
@@ -110,16 +116,32 @@ if HAS_WARP:
             for j in range(count):
                 idx=e*stride+j if stride>0 else j
+                if nfz_2d == 0 and z >= rect_height_m:
+                    continue
                 cx=buildings[idx,0]; cy=buildings[idx,1]
                 hx=buildings[idx,2]; hy=-buildings[idx,3]
                 nearest_x=wp.clamp(x,cx-hx,cx+hx)
                 nearest_y=wp.clamp(y,cy-hy,cy+hy)
                 edx=x-nearest_x
                 edy=y-nearest_y
                 edge2=edx*edx+edy*edy
                 if edge2<=radius2:
-                    dx=x-cx
-                    dy=y-cy
+                    # Exterior: signed_dist >= 0, (vx, vy) points away from nearest boundary point.
+                    # Interior (edge2 == 0): signed_dist < 0 = -penetration_depth, (vx, vy) = shortest exit vector!
+                    if edge2 > 0.0:
+                        sdist = wp.sqrt(edge2)
+                        vx = edx
+                        vy = edy
+                    else:
+                        pen_x = hx - wp.abs(x - cx)
+                        pen_y = hy - wp.abs(y - cy)
+                        if pen_x <= pen_y:
+                            sdist = -pen_x
+                            vx = pen_x if x >= cx else -pen_x
+                            vy = 0.0
+                        else:
+                            sdist = -pen_y
+                            vx = 0.0
+                            vy = pen_y if y >= cy else -pen_y
                     eligible=edge2>last_d2 or (edge2==last_d2 and j>last_j)
                     if eligible and (edge2<best_d2 or (edge2==best_d2 and (best_j<0 or j<best_j))):
                         best_d2=edge2; best_j=j; best_edge2=sdist; best_x=vx; best_y=vy
             if best_j<0:
                 break
-            output[e,u,3*k]=wp.sqrt(best_edge2)/map_size
+            output[e,u,3*k]=best_edge2/map_size
             output[e,u,3*k+1]=best_x/map_size
             output[e,u,3*k+2]=best_y/map_size
@@ -154,10 +176,12 @@ def obstacle3_from_world_v332(world, *, learner_device: str):
         cache=wp.empty((world.envs,6,RECT_OBS_DIM_V332),dtype=wp.float32,device=world.device)
         setattr(world,key,cache)
-    kernel = _obstacle3_v385 if getattr(p,'neighbor82_v377',False) else _obstacle3_v332
+    use_legacy = bool(getattr(p, 'legacy_obstacle3_v332', False))
+    kernel = _obstacle3_v332 if use_legacy else _obstacle3_v385
+    map_size = float(getattr(p, 'map_size_m', 1000.0))
+    args = [world.buffers['positions'], world.build_wp, cache, n, int(world.b_stride), float(p.fov_radius_m), map_size]
+    if not use_legacy:
+        args += [float(getattr(p, 'rect_building_height_m', 75.0)), int(getattr(p, 'building_nfz_2d', True))]
-    world._launch(kernel,(world.envs,6),[
-        world.buffers['positions'],world.build_wp,cache,
-        n,int(world.b_stride),float(p.fov_radius_m),1000.0,
-    ])
+    world._launch(kernel, (world.envs, 6), args)
```

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:**
  - `zhang_obstacle3_v332.py`: 163 → ~188 LOC (`<= 500 LOC`).
  - Bảo toàn ABI 30 chiều `(env, 6, 30)`, nhưng loại bỏ bước nhảy gián đoạn (tại biên FoV `edge == radius`, `output[0]` tiến liên tục tới `radius/map_size` đúng bằng sentinel), phân biệt hoàn toàn hình chữ nhật `(20×60)` vs `(60×20)` qua vector thoát ngắn nhất `(vx, vy)` và khoảng cách có dấu `sdist < 0`, đồng thời áp dụng thống nhất cho cả Neighbor82 và DSDV V365 (chỉ fallback về `_obstacle3_v332` khi người dùng đặt tường minh `legacy_obstacle3_v332=True`).
- **Thiết kế Regression Test thực chất (`pytest`):**
  ```python
  def test_v385_w4_c04_obstacle3_signed_exit_vector_and_continuous_sentinel():
      """Fails on V385: (20x60) vs (60x20) produce identical obs inside, and DSDV uses _v332."""
      b1 = np.array([[500.0, 500.0, 20.0, -60.0]], dtype=np.float32)  # narrow in X
      b2 = np.array([[500.0, 500.0, 60.0, -20.0]], dtype=np.float32)  # narrow in Y
      obs1 = run_obstacle3_v385(uav_xyz=(505.0, 505.0, 50.0), buildings=b1, fov=100.0)
      obs2 = run_obstacle3_v385(uav_xyz=(505.0, 505.0, 50.0), buildings=b2, fov=100.0)
      # Both have negative signed distance, but exit vectors point along +X vs +Y respectively
      assert obs1[0] < 0.0 and obs2[0] < 0.0
      assert abs(obs1[1]) > 0.0 and obs1[2] == 0.0   # exit X
      assert obs2[1] == 0.0 and abs(obs2[2]) > 0.0   # exit Y
      # Unused slot sentinel equals radius/map_size continuously (0.10), not 1.0
      assert np.allclose(obs1[3:6], [0.1, 0.0, 0.0], atol=1e-5)
  ```

---

### `V385-W4-C05`
- **Mức độ:** P1 (HIGH) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `INCOMPLETE_V385_FIX`
- **Nguyên nhân gốc rễ (Root Cause):**
  1. Tại `zhang_no_shield_v284.py:98-99` và `:184`, vòng lặp kiểm tra va chạm giữa UAV `i` và UAV `j` bỏ qua `if j == i or battery[e, j] <= 0.0: continue`. Do đó ngay sau khi UAV `j` cạn pin (`battery == 0.0`), mọi UAV sống `i` có thể bay xuyên qua xác UAV `j` (`dist = 0 m`) mà nhận `0` phạt!
  2. Tại `zhang_no_shield_v284.py:66` (và `:141`), `_zhang_penalty_v284` không kiểm tra `failed[e] != 0` (khác `_move_nominal_force_v284:16` và `mission_v288.py:60`), khiến thế giới đã `failed` vẫn bị cộng phạt Zhang vào `reward`.
  3. Khi `energy_full_step_preflight=False`, `_move_nominal_force_v284:34-48` vẫn cho UAV chỉ còn `1 J` di chuyển trọn 1 bước tốn `~700 J` rồi clamp `battery = 0.0` (nhận `~699 J` năng lượng đẩy miễn phí).
- **Các file & hàm/kernel cần sửa trong V385:**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:21-50,64-114,140-210`.
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:383-396` (truyền thêm `w["failed"]`).
- **Bản vá cụ thể (Unified Diff):**

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
@@ -28,22 +28,31 @@ if HAS_WARP:
             vx=cand[e,u,0]
             vy=cand[e,u,1]
+            # Compute required step energy BEFORE committing displacement so a 1 J UAV
+            # cannot get a free ~700 J full-speed step when preflight is disabled.
+            step_j = _step_motion_energy_v385(vel[e,u,0], vel[e,u,1], vx, vy, dt_s, use_accel, pa_dc_w, net.tx_airtime[e,u])
+            frac = 1.0
+            if battery[e, u] < step_j and step_j > 1.0e-9:
+                # Physically proportional mid-step cutoff (or full halt if below hover/avionics)
+                frac = wp.clamp(battery[e, u] / step_j, 0.0, 1.0)
             v_actual[e,u,0]=vx*frac
             v_actual[e,u,1]=vy*frac
-            vel[e,u,0]=vx
-            vel[e,u,1]=vy
-            pos[e,u,0]=pos[e,u,0]+vx*dt_s
-            pos[e,u,1]=pos[e,u,1]+vy*dt_s
+            vel[e,u,0]=vx*frac if frac >= 1.0 else 0.0
+            vel[e,u,1]=vy*frac if frac >= 1.0 else 0.0
+            pos[e,u,0]=pos[e,u,0]+vx*dt_s*frac
+            pos[e,u,1]=pos[e,u,1]+vy*dt_s*frac
@@ -62,10 +71,11 @@ if HAS_WARP:
-        blocked:wp.array(dtype=wp.uint8),omega3:float,omega4:float,
+        blocked:wp.array(dtype=wp.uint8),failed:wp.array(dtype=wp.uint8),
+        omega3:float,omega4:float,
     ):
         e=wp.tid()
         for k in range(3):violation_counts[e,k]=0
-        if blocked[e]!=wp.uint8(0):
+        if blocked[e]!=wp.uint8(0) or failed[e]!=wp.uint8(0):
             return
@@ -98,8 +108,9 @@ if HAS_WARP:
             for j in range(6):
-                if j==i or battery[e,j]<=0.0:
+                # Dead UAVs remain physical obstacles in 3D space (do NOT skip j with battery<=0)
+                if j==i:
                     continue
```

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:**
  - `zhang_no_shield_v284.py`: 211 → ~230 LOC (`<= 500 LOC`).
  - Khi `energy_full_step_preflight=True`, mọi UAV sống đều có `battery >= step_j` nên `frac == 1.0` chính xác, không đổi quỹ đạo. Khi `preflight=False`, UAV cạn pin giữa bước chỉ bay đúng tỷ lệ năng lượng còn lại `frac = battery / step_j` rồi dừng về `vel = 0`, triệt tiêu hoàn toàn năng lượng miễn phí.
  - 2 UAV đã chết đứng gần nhau đều bị `if battery[e, i] <= 0.0: continue` bỏ qua ở vòng ngoài, nên không bị phạt lặp lại ở các tick sau.
- **Thiết kế Regression Test thực chất (`pytest`):**
  ```python
  def test_v385_w4_c05_dead_uav_is_obstacle_and_no_free_final_step():
      """Fails on V385: dead UAV j is skipped in collision check and 1 J UAV flies 40 m."""
      world = make_one_hop_world_v365(envs=1, seed=105, energy_full_step_preflight=False)
      pos = world.buffers["positions"].numpy()
      bat = world.buffers["battery"].numpy()
      pos[0, 0, :2] = [500.0, 500.0]; bat[0, 0] = 0.0     # Dead UAV 0
      pos[0, 1, :2] = [495.0, 500.0]; bat[0, 1] = 50000.0 # Live UAV 1 collides with UAV 0
      pos[0, 2, :2] = [200.0, 200.0]; bat[0, 2] = 1.0     # 1 J UAV 2 tries full speed
      world.buffers["positions"].assign(pos)
      world.buffers["battery"].assign(bat)
      act = np.zeros((1, 6, 2), dtype=np.float32)
      act[0, 1, 0] = 0.5; act[0, 2, 0] = 1.0
      world.step(wp.array(act, dtype=wp.float32), wp.zeros((1, 6), dtype=wp.int32))
      viol = world.buffers["zhang_violations"].numpy()[0]
      assert viol[1] >= 1, "Live UAV 1 passed through dead UAV 0 without collision penalty!"
      disp_2 = np.hypot(*(world.buffers["positions"].numpy()[0, 2, :2] - [200.0, 200.0]))
      assert disp_2 < 1.0, f"1 J UAV received free propulsion step: disp={disp_2:.2f} m"
  ```

---

### `V385-W4-C06`
- **Mức độ:** P1 (HIGH) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `OPEN_UNFIXED_FROM_V382`
- **Nguyên nhân gốc rễ (Root Cause):**
  1. `mission_v80.py:23` để mặc định `swept_penalty_optin: bool = False`, cho phép UAV tốc độ `40 m/s` cắt góc tòa nhà hoặc hai UAV bay xuyên đầu nhau (`d_min = 0 m`) mà thoát 100% phạt.
  2. Khi bật `swept_penalty_optin=True`, `_extra_swept_penalty_v306` (`zhang_no_shield_v284.py:183-201`) vẫn cộng `extra_pair += 2` cho mỗi cặp `(i, j)` thay vì dùng chỉ thị nhị phân theo từng UAV (Zhang Eq. 31), và không kiểm tra xem UAV `i` hay `j` đã bị phạt va chạm ở điểm cuối với một UAV thứ ba `m` hay chưa $\Rightarrow$ tạo phạt kép và tăng bậc hai $k(k-1)\omega_3$.
- **Các file & hàm/kernel cần sửa trong V385:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:23,146,383-396` (đặt `swept_penalty_optin: bool = True`, thêm buffer `uav_coll_mask: wp.array(dtype=wp.uint8)`).
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:71-114,140-210`.
- **Bản vá cụ thể (Unified Diff):**

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
@@ -20,7 +20,7 @@
-    swept_penalty_optin: bool = False
+    swept_penalty_optin: bool = True
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
@@ -100,9 +100,12 @@ if HAS_WARP:
+                if dx*dx+dy*dy<safe_distance*safe_distance:
+                    coll_mask = coll_mask | (1 << i)
+                    collision+=1
+                    flags=flags|4
+                    break  # Eq.(31) is one binary indicator per UAV
+        uav_coll_mask[e] = wp.uint8(coll_mask)
@@ -141,10 +144,12 @@ if HAS_WARP:
-        if blocked[e] != wp.uint8(0):
+        if blocked[e] != wp.uint8(0) or failed[e] != wp.uint8(0):
             return
         extra_building = int(0)
         extra_pair = int(0)
+        prev_coll_mask = int(uav_coll_mask[e])
+        new_coll_mask = prev_coll_mask
@@ -183,18 +188,24 @@ if HAS_WARP:
-            for j in range(i+1,6):
-                if battery[e,j] <= 0.0:
-                    continue
+            for j in range(6):
+                if j == i:
+                    continue
+                # Dead UAV j has vel=0; its swept segment is its stationary position
+                jx1 = pos[e, j, 0]; jy1 = pos[e, j, 1]
+                jx0 = jx1 - (vel[e, j, 0] * dt_s if battery[e, j] > 0.0 else 0.0)
+                jy0 = jy1 - (vel[e, j, 1] * dt_s if battery[e, j] > 0.0 else 0.0)
+                end_dx = x1 - jx1; end_dy = y1 - jy1
                 if end_dx*end_dx+end_dy*end_dy < safe_distance*safe_distance:
                     continue
-                start_dx = x0-(pos[e,j,0]-vel[e,j,0]*dt_s)
-                start_dy = y0-(pos[e,j,1]-vel[e,j,1]*dt_s)
+                start_dx = x0 - jx0; start_dy = y0 - jy0
                 mov_dx = end_dx-start_dx; mov_dy = end_dy-start_dy
                 denom = mov_dx*mov_dx+mov_dy*mov_dy
                 t = wp.clamp(-(start_dx*mov_dx+start_dy*mov_dy)/denom, 0.0, 1.0) if denom > 1.0e-12 else 0.0
                 mdx = start_dx+t*mov_dx; mdy = start_dy+t*mov_dy
                 if mdx*mdx+mdy*mdy < safe_distance*safe_distance:
-                    extra_pair += 2
+                    new_coll_mask = new_coll_mask | (1 << i)
+                    break
+        added_mask = new_coll_mask & (~prev_coll_mask)
+        for i in range(6):
+            if (added_mask & (1 << i)) != 0:
+                extra_pair += 1
+        uav_coll_mask[e] = wp.uint8(new_coll_mask)
```

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:**
  - `zhang_no_shield_v284.py`: ~235 LOC (`<= 500 LOC`).
  - Bảo đảm bất biến Zhang Eq. (31): tổng `violation_counts[e, 1]` (endpoint + swept) không bao giờ vượt quá `6`, không phạt kép UAV đã vi phạm ở endpoint, và không bỏ sót va chạm giữa bước với UAV chết.
- **Thiết kế Regression Test thực chất (`pytest`):**
  ```python
  def test_v385_w4_c06_swept_default_on_and_linear_per_uav_cap():
      """Fails on V385: default swept_penalty_optin=False misses head-on, and 3-UAV crossing gives 6."""
      world = make_one_hop_world_v365(envs=1, seed=106)
      assert world.params.swept_penalty_optin is True
      # 3 UAVs crossing through (500, 500) simultaneously at t=0.5s, ending > 20 m apart
      pos = world.buffers["positions"].numpy()
      vel = world.buffers["velocities"].numpy()
      angles = [0.0, 2*np.pi/3, 4*np.pi/3]
      for u, a in enumerate(angles):
          vx, vy = 30.0 * np.cos(a), 30.0 * np.sin(a)
          pos[0, u, :2] = [500.0 + 0.5*vx, 500.0 + 0.5*vy]
          vel[0, u, :2] = [vx, vy]
      world.buffers["positions"].assign(pos); world.buffers["velocities"].assign(vel)
      world.buffers["battery_pre_motion_v384"].assign(np.full((1, 6), 50000.0, dtype=np.float32))
      world._run_zhang_penalties_only()
      assert int(world.buffers["zhang_violations"].numpy()[0, 1]) == 3  # NOT 6, NOT 0
  ```

---

## 3. Thiết Kế Sửa Lỗi Gốc Chi Tiết (`V385-W4-C07` – `V385-W4-C13`)

### `V385-W4-C07`
- **Mức độ:** P1 (HIGH) | **Reachability:** `SHARED_CORE` | **V385_Status:** `INCOMPLETE_V385_FIX`
- **Nguyên nhân gốc rễ (Root Cause):**
  1. Trong `_network_moving_phy_v330` (`mission_v80.py:177-207`), vòng lặp `range(100)` chỉ chạy `fraction = 0.00..0.99`, chưa bao giờ cập nhật pose cuối bước `fraction = 1.00`, đồng thời dòng `341-342` lại bỏ qua `self._update_phy(w["post_step_blocked"])` $\Rightarrow$ ở `v = 40 m/s`, vị trí RF cuối bước bị lệch `0.40 m` so với vị trí vật lý đã cam kết.
  2. Khi `n.step()` đặt `n.data["overflow"][e] = 1` ở lát cắt `k`, `w["step_blocked"]` chưa được cập nhật cho đến dòng `299` sau khi kết thúc cả 100 lát $\Rightarrow$ các lát `k+1..99` vẫn gọi `predict_rf_pose_v330`, `apply_source_snapshot_policy_v330`, và `capture_predicted_hello_v330`, làm bẩn `s.gain`, `_v330_last_*`, và `hello_offer_pose` dù world đã overflow!
  3. Tại `source_overlap_v383.py:38,146-148`, `_accumulate_rf_v383` chỉ cộng `power * dt` mà không nhân `s.gain[e, other, rx]` tại thời điểm phơi nhiễm; sau đó `_source_frame_sinr_v319:147-148` lại nhân toàn bộ tích phân phơi nhiễm với `s.gain` tại thời điểm giải mã (sai vật lý trong Moving PHY khi kênh biến thiên trong lúc truyền khung).
- **Các file & hàm/kernel cần sửa trong V385:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:162-208,341-345` (`_network_moving_phy_v330`, `step`).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:9-39,139-154` (`_accumulate_rf_v383`, `_source_frame_sinr_v319`).
- **Bản vá cụ thể (Unified Diff):**

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
@@ -174,6 +174,7 @@
         # Preserve cumulative event_count (used by stats); the snapshot is
         # only the budget origin for THIS one-second moving-PHY mission step.
         wp.copy(self._v330_events_start, n.data['event_count'])
+        from zhang_xue.gpu.kernels.mission_v93_validation import reject_mac_overflow_v248
         for slice_index in range(100):
+            # Freeze PHY/HELLO mutations immediately for any world that overflowed in an earlier slice
+            self._launch(reject_mac_overflow_v248, self.envs, [
+                n.data["overflow"], w["step_blocked"], w["failed"], w["safety_reason"],
+            ])
             self._launch(predict_rf_pose_v330, (self.envs, 7), [
                 w["positions"], w["candidates"], w["battery"], w["step_blocked"],
                 w["rf_positions"], n.state,
-                float(slice_index / 100.0), float(p.dt_s), float(p.gcs_rf_antenna_height_m),
+                float((slice_index + 0.5) / 100.0), float(p.dt_s), float(p.gcs_rf_antenna_height_m),
             ])
             ...
             n.step(
                 duration_us=10_000, max_events=p.max_events,
                 tx_power_w=p.tx_power_w, cca_threshold_w=self.cca_w,
                 noise_w=p.noise_power_w, snr_threshold=self.snr_lin,
                 check_host_guards=False, failed=w["step_blocked"],
                 clear_accumulators=(slice_index == 0),
                 event_budget_baseline=self._v330_events_start,
             )
+        # Finalize RF pose at exact end-of-step (fraction=1.0) for non-blocked worlds
+        self._launch(reject_mac_overflow_v248, self.envs, [
+            n.data["overflow"], w["step_blocked"], w["failed"], w["safety_reason"],
+        ])
+        self._launch(predict_rf_pose_v330, (self.envs, 7), [
+            w["positions"], w["candidates"], w["battery"], w["step_blocked"],
+            w["rf_positions"], n.state,
+            1.0, float(p.dt_s), float(p.gcs_rf_antenna_height_m),
+        ])
```

Và trong `source_overlap_v383.py:139-154` (khi `source_dynamic_phy_v330` bật, dùng tích phân `s.rx_interf_energy` vốn đã nhân `gain(t)` theo từng khoảng `dt` tại dòng `73-74,114,127`!):
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
@@ -143,10 +143,16 @@ if HAS_WARP:
         n=dims.n_radio
         frame=2*tx+kind if kind<=1 else 2*n+(kind-2)*n+tx
-        received=float(0.0)
-        for other in range(n):
-            gain=1.0 if other==rx else s.gain[e,other,rx]
-            received+=s.rx_rf_exposure_v383[e,n+frame*n+other]*gain
+        if dims.dynamic_phy_v330 != 0:
+            # Under moving PHY, channel gain varies mid-frame: use true time-integrated
+            # received interference integral sum(P_other(t) * gain(other, rx, t) * dt)
+            idx = n + frame * n + rx
+            received = s.rx_interf_energy[e, idx]
+        else:
+            received=float(0.0)
+            for other in range(n):
+                gain=1.0 if other==rx else s.gain[e,other,rx]
+                received+=s.rx_rf_exposure_v383[e,n+frame*n+other]*gain
```

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:**
  - `mission_v80.py`: +10 LOC (~422 LOC); `source_overlap_v383.py`: +6 LOC (~164 LOC) — đều `< 500 LOC`.
  - Khi `source_dynamic_phy_v330=False` (chế độ tĩnh chuẩn), `_source_frame_sinr_v319` giữ nguyên 100% tương đương bit-level với `UavNetSim` `Channel._evaluate`. Khi `source_dynamic_phy_v330=True`, `rx_interf_energy` (đã tích phân sẵn `P(t) * gain(t) * dt` ở dòng `114,127`) được dùng trực tiếp mà không tốn thêm bộ nhớ GPU!
  - Dùng điểm giữa lát `(slice_index + 0.5) / 100.0` (midpoint rule bậc 2) trong vòng lặp và kết thúc bằng `1.0` ở cuối bước giúp `rf_positions` khớp chính xác vị trí vật lý cuối bước.
- **Thiết kế Regression Test thực chất (`pytest`):**
  ```python
  def test_v385_w4_c07_v330_end_pose_exact_and_overflow_freezes_immediately():
      """Fails on V385: rf_positions lags by 0.40 m at 40 m/s and overflowed worlds mutate gain."""
      world = make_mission_v80(envs=2, seed=107, source_dynamic_phy_v330=True, zhang_reward_no_shield=True)
      # Force overflow on env 0 before moving PHY slices; env 1 runs normally at 40 m/s
      ov = world.network.data["overflow"].numpy(); ov[0] = 1; world.network.data["overflow"].assign(ov)
      gain_before = world.network.data["gain"].numpy()[0].copy()
      act = np.zeros((2, 6, 2), dtype=np.float32); act[1, 0, 0] = 1.0
      world.step(wp.array(act, dtype=wp.float32), wp.zeros((2, 6), dtype=wp.int32))
      # Env 0 gain must remain untouched after overflow
      assert np.array_equal(world.network.data["gain"].numpy()[0], gain_before)
      # Env 1 rf_positions must match final committed positions (0.0 m lag, not 0.40 m)
      rf_p = world.buffers["rf_positions"].numpy()[1, 0, :2]
      phys_p = world.buffers["positions"].numpy()[1, 0, :2]
      assert np.allclose(rf_p, phys_p, atol=1e-4)
  ```

---

### `V385-W4-C08`
- **Mức độ:** P2 (MEDIUM) | **Reachability:** `SHARED_CORE` | **V385_Status:** `OPEN_UNFIXED_FROM_V382`
- **Nguyên nhân gốc rễ (Root Cause):**
  Tại `roof_diffraction_v250.py:30,44-49,54-63,90`:
  1. Điều kiện `if 0.0 < t < 1.0:` (Python) và `if t <= 0.0 or t >= 1.0: return 0.0` (Warp) bỏ qua cả hai mặt cắt `t0, t1` khi hai đầu mút TX–RX nằm hoàn toàn bên trong hình chiếu 2D của tòa nhà (`t0 <= 0.0` và `t1 >= 1.0`), trả về `0.0 dB` (tương đương LOS tự do!).
  2. Tham số Fresnel $\nu$ dùng khoảng cách ngang 2D `dist = hypot(dx, dy)` thay vì khoảng cách đường nghiêng 3D $d_{\text{slant}} = \sqrt{dx^2 + dy^2 + dz^2}$ theo ITU-R P.526-16 §4.1 ($h_\perp = h_{\text{vert}}\cos\theta$, $d_{1s} = t\cdot d_{\text{slant}}$, $d_{2s} = (1-t)\cdot d_{\text{slant}} \implies \nu_{3D} = \nu_{2D}\cos^{3/2}\theta$). Ở góc ngẩng $45^\circ$ (hoặc $60^\circ$), sai số lên tới $+4.53\text{ dB}$ (hoặc $+9.05\text{ dB}$).
- **Các file & hàm/kernel cần sửa trong V385:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py:23-95` (cả bản tham chiếu Python và `@wp.func` Warp).
- **Bản vá cụ thể (Unified Diff):**

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py
@@ -27,24 +27,31 @@ def roof_diffraction_loss_db_py(x0, y0, z0, x1, y1, z1, buildings, per_building_
     dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
-    dist = math.hypot(dx, dy)
+    d_horiz = math.hypot(dx, dy)
+    d_slant = math.sqrt(dx * dx + dy * dy + dz * dz)
+    if d_slant < 1e-6:
+        return 0.0
+    cos_theta = d_horiz / d_slant
     ...
     # Inside building loop after slab intersection [t0, t1]:
+    if t0 <= 0.0 and t1 >= 1.0:
+        if min(z0, z1) < roof:
+            total_db += per_building_loss_db
+        continue
     for t in (t0, t1):
         if 0.0 < t < 1.0:
-            d1, d2 = max(0.01, dist * t), max(0.01, dist * (1.0 - t))
-            v = (roof - z0 - t * dz) * math.sqrt(2.0 * (d1 + d2) / (WAVELENGTH_M * d1 * d2))
+            d1, d2 = max(0.01, d_slant * t), max(0.01, d_slant * (1.0 - t))
+            h_perp = (roof - z0 - t * dz) * cos_theta
+            v = h_perp * math.sqrt(2.0 * (d1 + d2) / (WAVELENGTH_M * d1 * d2))
```
*(Áp dụng công thức `d_slant`, `cos_theta = d_horiz / d_slant`, `h_perp`, và nhánh `t0 <= 0.0 and t1 >= 1.0` đồng nhất cho hàm `@wp.func` tại dòng `54-90`.)*

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:**
  - `roof_diffraction_v250.py`: ~95 → ~110 LOC (`<= 500 LOC`).
  - Bảo toàn khớp 100% giữa bản CPU Python và GPU Warp; khi `dz == 0` ($\theta = 0^\circ$), `cos_theta = 1.0` và `d_slant = d_horiz`, kết quả giống hệt công thức ngang cũ. Không chia cho `0` khi `d_horiz == 0, dz != 0`.
- **Thiết kế Regression Test thực chất (`pytest`):**
  ```python
  def test_v385_w4_c08_roof_diffraction_3d_slant_and_indoor_penalty():
      """Fails on V385: indoor link returns 0.0 dB and 45-deg slant link has +4.53 dB error."""
      b = [(50.0, 0.0, 5.0, -5.0, 60.0)]  # rect centered at (50,0), roof=60m
      # 1) Indoor link below roof must NOT return 0.0 dB
      loss_in = roof_diffraction_loss_db_py(49.0, 0.0, 10.0, 51.0, 0.0, 10.0, b, per_building_loss_db=20.0)
      assert loss_in >= 20.0
      # 2) 45-deg slant link matches ITU-R P.526-16 3D slant formula within 0.05 dB
      loss_45 = roof_diffraction_loss_db_py(0.0, 0.0, 0.0, 100.0, 0.0, 100.0, b, per_building_loss_db=20.0)
      d_s = math.hypot(100.0, 100.0)
      t = 0.45  # first roof edge at x=45 m
      h_perp = (60.0 - 45.0) * (100.0 / d_s)
      v_3d = h_perp * math.sqrt(2.0 / WAVELENGTH_M * (1.0 / (t * d_s) + 1.0 / ((1.0 - t) * d_s)))
      exp_db = 6.9 + 20.0 * math.log10(math.sqrt((v_3d - 0.1) ** 2 + 1.0) + v_3d - 0.1)
      assert abs(loss_45 - exp_db) < 0.05
  ```

---

### `V385-W4-C09`
- **Mức độ:** P0 (CRITICAL) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `OPEN_UNFIXED_FROM_V382`
- **Nguyên nhân gốc rễ (Root Cause):**
  - `radio_listen_world_v345.py:72,79` gọi `apply_zhang_reward_v288(self)` trực tiếp trong môi trường mạng không dây `OneHopWorldV365` / `RadioListenWorldV345`.
  - `_compute_zhang_reward_v288` (`mission_v288.py:64-74`) hợp nhất tức thì sổ cái cục bộ `net.ledger_pos[e, u, u, c]` của cả 6 UAV mà không đi qua mạng CSMA/CA hay GCS (`holder = 6`). Kết quả: ngay cả khi toàn đội UAV chọn im lặng 100% (`GCS PDR = 0%`), đội vẫn nhận trọn 100% thưởng nhận thức (`omega1`) và thưởng khám phá (`omega2 = 10.0`), triệt tiêu bài toán tối ưu liên kết truyền thông–trinh sát.
- **Các file & hàm/kernel cần sửa trong V385:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:48-75,119-131` (tham số `use_gcs_delivered: int`, đã đồng nhất trong bản vá `V385-W4-C03`).
  - `scripts/gpu/radio_listen_world_v345.py:67-82` (`step`).
- **Bản vá cụ thể (Unified Diff):**

```diff
--- a/scripts/gpu/radio_listen_world_v345.py
+++ b/scripts/gpu/radio_listen_world_v345.py
@@ -68,12 +68,14 @@
-        apply_zhang_reward_v288(self)
+        # Enforce network-delivered GCS belief (holder=6) by default on radio worlds.
+        # Instantaneous team-belief oracle requires explicit opt-in ablation flag.
+        use_gcs = 0 if getattr(self.params, "zhang_oracle_team_belief", False) else 1
+        apply_zhang_reward_v288(self, use_gcs_delivered=use_gcs)
```

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:**
  - `radio_listen_world_v345.py`: ~100 → 103 LOC (`<= 500 LOC`).
  - Các bài ablation muốn tái hiện giả định chia sẻ tức thời của Zhang (2024) chỉ cần đặt tường minh `zhang_oracle_team_belief=True`; còn toàn bộ thí nghiệm mạng `OneHopWorldV365` / `RadioListenWorldV345` mặc định không còn rò rỉ oracle.
- **Thiết kế Regression Test thực chất (`pytest`):**
  ```python
  def test_v385_w4_c09_silent_team_gets_zero_v288_reward_without_gcs_delivery():
      """Fails on V385: completely silent UAVs still harvest +24.0 cognitive/discovery reward."""
      world = make_one_hop_world_v365(envs=1, seed=109)
      # Mute all radios (SILENT policy -> 0 packets delivered to GCS node 6)
      world.network.data["radio_alive"].assign(np.zeros((1, 7), dtype=np.uint8))
      world.step_radio_power(
          wp.zeros((1, 6, 2), dtype=wp.float32), wp.zeros((1, 6), dtype=wp.int32),
          torch.full((1, 6), 0.025), torch.full((1, 6), 0.025),
      )
      assert float(world.buffers["v288_cognitive_bonus"].numpy()[0]) == 0.0
      assert float(world.buffers["v288_discovery_bonus"].numpy()[0]) == 0.0
  ```

---

### `V385-W4-C10`
- **Mức độ:** P1 (HIGH) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `NEW_REGRESSION`
- **Nguyên nhân gốc rễ (Root Cause):**
  1. Tại `train_one_hop_power_v365.py:260,356`, `active = obs[..., 9].detach().cpu() > 0.5` được chụp **trước** `world.step_radio_power(...)`. Khi `energy_full_step_preflight=True`, một UAV có `0 < battery < full_step_reserve_j` bị tắt radio trước MAC và nghỉ hưu (`preflight_retire_v383 == 1`), tiêu thụ đúng `0.0 J` radio. Tuy nhiên `idle_baseline` vẫn cộng `idle_power_w * dt_s` cho UAV nghỉ hưu đó vào tổng thế giới!
  2. Tại `train_joint_radio_v345.py:85`, `avoidable_energy = torch.clamp(radio_energy - idle, min=0.)` thực hiện phép trừ ở **cấp thế giới** (`sum` trước khi `clamp`) thay vì **theo từng UAV**, nên khoản `0.2 J` miễn trừ ảo của UAV nghỉ hưu trực tiếp xóa tới `+2.0` điểm phạt năng lượng TX/RX của đồng đội đang sống.
  3. Tại `train_joint_radio_v345.py:66`, `_frame_radio_energy_j_per_world` gắn cứng hệ số `1.0 W` baseline (`us * 1e-6`) — chỉ đúng khi `tx_power_w == 0.1 W`, sai khi `tx_power_w != 0.1 W` (và chưa dùng trực tiếp `world.buffers["step_radio_energy_j"]`).
- **Các file & hàm/kernel cần sửa trong V385:**
  - `scripts/gpu/train_joint_radio_v345.py:58-90` (`_frame_radio_energy_j_per_world`, `_reward_from_novel_gcs_evidence_v362`).
  - `scripts/gpu/train_one_hop_power_v365.py:345-361` (dùng per-UAV `step_radio_energy_j` và mặt nạ `post_preflight_active`).
- **Bản vá cụ thể (Unified Diff):**

```diff
--- a/scripts/gpu/train_joint_radio_v345.py
+++ b/scripts/gpu/train_joint_radio_v345.py
@@ -58,15 +58,16 @@
-def _frame_radio_energy_j_per_world(world):
-    n=world.network.data
-    us=wp.to_torch(n['tx_airtime'])[:,:6].to(torch.float32)
-    correction=(wp.to_torch(n['hello_extra_energy_j'])[:,:6].to(torch.float32)
-                +wp.to_torch(n['data_extra_energy_j'])[:,:6].to(torch.float32))
-    radio_rx_idle=wp.to_torch(n['radio_listen_energy_j'])[:,:6].to(torch.float32)
-    energy=(us*1e-6+correction+radio_rx_idle).sum(-1)
+def _frame_radio_energy_j_per_uav(world):
+    """Return exact GPU-measured actual radio joules (envs, 6) for any tx_power_w/ack_power_w."""
+    if getattr(world, "_actual_radio_v383", False) and "step_radio_energy_j" in world.buffers:
+        e_uav = wp.to_torch(world.buffers["step_radio_energy_j"])[:, :6].to(torch.float32)
+    else:
+        n = world.network.data
+        pa_base = 0.5 + float(world.params.tx_power_w) / 0.2
+        us = wp.to_torch(n["tx_airtime"])[:, :6].to(torch.float32)
+        corr = (wp.to_torch(n["hello_extra_energy_j"])[:, :6].to(torch.float32)
+                + wp.to_torch(n["data_extra_energy_j"])[:, :6].to(torch.float32))
+        rx_idle = wp.to_torch(n["radio_listen_energy_j"])[:, :6].to(torch.float32)
+        e_uav = us * 1e-6 * pa_base + corr + rx_idle
+    if not bool(torch.isfinite(e_uav).all()) or bool((e_uav < -1e-6).any()):
+        raise RuntimeError("Invalid measured radio TX joules")
+    return torch.clamp(e_uav, min=0.0)
+
+def _frame_radio_energy_j_per_world(world):
+    return _frame_radio_energy_j_per_uav(world).sum(-1)
```

Và trong `_reward_from_novel_gcs_evidence_v362` (`train_joint_radio_v345.py:72-90`): hỗ trợ `radio_energy` và `radio_idle_baseline_j` dạng 2D `(envs, 6)` để tính `avoidable_energy = torch.clamp(radio_energy - idle, min=0.).sum(-1)` (vẫn tương thích 1D `(envs,)` cho caller cũ).
Trong `train_one_hop_power_v365.py:345-361`:
```diff
--- a/scripts/gpu/train_one_hop_power_v365.py
+++ b/scripts/gpu/train_one_hop_power_v365.py
@@ -345,17 +345,12 @@
-        joules=_frame_radio_energy_j_per_world(world)
-        if ack_power_w!=.1:
-            ...
-            joules=joules+extra_j
+        # Actual GPU-measured per-UAV radio joules already include exact HELLO/DATA/ACK PA + RX/IDLE
+        joules_uav = _frame_radio_energy_j_per_uav(world)
+        retired_mask = wp.to_torch(world.buffers['preflight_retire_v383'])[:, :6].detach().cpu() != 0
+        radio_active = active & (~retired_mask)
+        idle_uav = radio_active.to(torch.float32) * float(idle_power_w * world.params.dt_s)
+        sum_fields['radio_idle_baseline_exempt_j'] += float(idle_uav.sum())
         reward=_reward_from_novel_gcs_evidence_v362(mission,
             torch.as_tensor(delta['gcs_max_gain_v364'],dtype=torch.float32),
-            torch.as_tensor(delta['peer_max_gain_v364'],dtype=torch.float32),joules,tries,
-            failed=wp.to_torch(world.buffers['failed']),radio_idle_baseline_j=idle_baseline)
+            torch.as_tensor(delta['peer_max_gain_v364'],dtype=torch.float32),joules_uav,tries,
+            failed=wp.to_torch(world.buffers['failed']),radio_idle_baseline_j=idle_uav)
```

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:**
  - `train_one_hop_power_v365.py` tiếp tục rút gọn thêm `-5 LOC` (xuống `~477 LOC <= 500 LOC`). `train_joint_radio_v345.py`: `301 → ~312 LOC`.
  - Xóa bỏ đồng thời: (1) thưởng ảo `+2.0` khi UAV nghỉ hưu ở preflight, (2) bù chéo giữa UAV này với UAV kia, và (3) lỗi hardcode `1.0 W` khi `tx_power_w != 0.1 W`.
- **Thiết kế Regression Test thực chất (`pytest`):**
  ```python
  def test_v385_w4_c10_preflight_retired_uav_gets_zero_idle_exemption():
      """Fails on V385: retired UAV's 0.2 J idle baseline offsets live peer's TX penalty (+2.0)."""
      world = make_one_hop_world_v365(envs=1, seed=110, energy_full_step_preflight=True)
      bat = world.buffers["battery"].numpy()
      bat[0, 0] = world.full_step_reserve_j - 10.0  # Will retire in preflight (0.0 J radio)
      world.buffers["battery"].assign(bat)
      active_pre = torch.ones((1, 6), dtype=torch.bool)
      world.step_radio_power(
          wp.zeros((1, 6, 2), dtype=wp.float32), wp.zeros((1, 6), dtype=wp.int32),
          torch.full((1, 6), 0.5), torch.full((1, 6), 0.5),
      )
      retired = wp.to_torch(world.buffers["preflight_retire_v383"])[:, :6].cpu() != 0
      assert bool(retired[0, 0]) is True
      idle_uav = (active_pre & (~retired)).to(torch.float32) * float(world.params.radio_idle_power_w_v345)
      assert float(idle_uav[0, 0]) == 0.0
      # Cross-UAV leakage test: UAV 0 has 0.0 J, UAV 1 has 0.5 J -> avoidable must be 0.5 - 0.2 = 0.3, NOT 0.1
      r_uav = torch.tensor([[0.0, 0.5, 0.2, 0.2, 0.2, 0.2]])
      avoid = torch.clamp(r_uav - idle_uav, min=0.0).sum(-1)
      assert torch.isclose(avoid[0], torch.tensor(0.3), atol=1e-5)
  ```

---

### `V385-W4-C11`
- **Mức độ:** P1 (HIGH) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `INCOMPLETE_V385_FIX`
- **Nguyên nhân gốc rễ (Root Cause):**
  Các kernel radio V383 (`radio_energy_v383.py:55`, `hello_power_v337.py:35`, `data_power_v343.py:29`, `ack_power_v373.py:40`) đã xóa `comp[e, u] = 0.0` khi `battery[e, u] <= 0.0`, nhưng cả 3 kernel lực đẩy (`zhang_no_shield_v284.py:49-50`, `mission_v80_shield.py:474-475`, `mission_v79_kernels.py:233-234`) và `radio_listen_v345.py:32-34` vẫn **quên đặt `battery_comp[e, u] = 0.0`**, để lại dư Kahan FP32 âm/dương sau phép cắt cụt phi tuyến `wp.max(0.0, t_k)`.
- **Các file & hàm/kernel cần sửa trong V385:**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:49-50` (`_move_nominal_force_v284`).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:474-475` (`_move_one_v80`).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:233-234` (`_move_v79`).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_listen_v345.py:32-34` (`apply_radio_listen_energy_v345`).
- **Bản vá cụ thể (Unified Diff):**

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
@@ -47,4 +47,5 @@ if HAS_WARP:
             battery_comp[e,u]=(t_k-battery[e,u])-y_k
             battery[e,u]=wp.max(0.0,t_k)
             if battery[e,u]<=0.0:
+                battery_comp[e,u]=0.0
                 net.radio_alive[e,u]=wp.uint8(0)
```
*(Thêm chính xác 1 dòng `battery_comp[e, u] = 0.0` / `compensation[e, u] = 0.0` bên trong nhánh `if battery[e, u] <= 0.0:` tại `mission_v80_shield.py:475`, `mission_v79_kernels.py:234`, và `radio_listen_v345.py:33`.)*

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:**
  - Mỗi tệp chỉ tăng `+1 LOC` (`mission_v80_shield.py`: 485 → 486 LOC, đều `< 500 LOC`).
  - Khôi phục bất biến Kahan toàn cục: `battery[e, u] == 0.0 ==> battery_comp[e, u] == 0.0` trên 100% kernel trong codebase.
- **Thiết kế Regression Test thực chất (`pytest`):**
  ```python
  def test_v385_w4_c11_kahan_comp_zeroed_on_propulsion_depletion():
      """Fails on V385: battery_comp retains nonzero FP32 residue when propulsion depletes battery."""
      world = make_one_hop_world_v365(envs=1, seed=111, energy_full_step_preflight=False)
      world.buffers["battery"].assign(np.array([[50.0, 50000.0, 50000.0, 50000.0, 50000.0, 50000.0]], dtype=np.float32))
      world.buffers["battery_comp"].assign(np.array([[-1.23e-4, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32))
      world.step(wp.zeros((1, 6, 2), dtype=wp.float32), wp.zeros((1, 6), dtype=wp.int32))
      assert float(world.buffers["battery"].numpy()[0, 0]) == 0.0
      assert float(world.buffers["battery_comp"].numpy()[0, 0]) == 0.0
  ```

---

### `V385-W4-C12`
- **Mức độ:** P1 (HIGH) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `NEW_REGRESSION`
- **Nguyên nhân gốc rễ (Root Cause):**
  1. Tại `source_overlap_v383.py:99-100`:
     ```python
     busy_rf_w = (p_ch1 + p_ch6 + p_ch11 if dims.source_multichannel == 0
                  else wp.max(p_ch1, wp.max(p_ch6, p_ch11)))
     ```
     Khi `dims.source_multichannel != 0`, mỗi UAV chỉ có **1 bộ thu phát đơn** điều hưởng trên kênh hoạt động hiện tại của chính nó (`rx_ch = int(s.dsdv_purge_due[e, rx + 2 * n])` — kênh 1, 6, hoặc 11). Việc lấy `wp.max(p_ch1, p_ch6, p_ch11)` ngầm giả định UAV có 3 bộ thu song song trên cả 3 kênh trực giao, phóng đại thời gian RX-busy lên tới $3\times$!
  2. Tại `train_joint_radio_v345.py:273`, chuỗi metadata `caveat` vẫn mô tả ngữ nghĩa cũ (*"RX time counts only successfully decoded PHY frames; failed receives/CCA are charged idle"*), mâu thuẫn với ngữ nghĩa CCA-busy union của V384/V385.
- **Các file & hàm/kernel cần sửa trong V385:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:96-103` (`_source_overlap_energy_v384`).
  - `scripts/gpu/train_joint_radio_v345.py:273` (cập nhật chuỗi `caveat`).
- **Bản vá cụ thể (Unified Diff):**

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
@@ -96,10 +96,14 @@ if HAS_WARP:
             if dims.radio_listen_energy != 0 and not rx_txing:
                 # One radio, one busy-listen debit per microsecond; never add
                 # per decoded packet. Covers failed RX and overheard frames.
-                busy_rf_w = (p_ch1 + p_ch6 + p_ch11 if dims.source_multichannel == 0
-                             else wp.max(p_ch1, wp.max(p_ch6, p_ch11)))
+                if dims.source_multichannel == 0:
+                    busy_rf_w = p_ch1 + p_ch6 + p_ch11
+                else:
+                    # Single-transceiver UAV senses CCA ONLY on its currently tuned channel
+                    rx_ch = int(s.dsdv_purge_due[e, rx + 2 * n])
+                    busy_rf_w = p_ch1 if rx_ch == SOURCE_CH_0 else (p_ch6 if rx_ch == SOURCE_CH_1 else p_ch11)
                 if busy_rf_w >= cca_th:
                     s.rx_decoded_airtime_us[e,rx] += dt
```

```diff
--- a/scripts/gpu/train_joint_radio_v345.py
+++ b/scripts/gpu/train_joint_radio_v345.py
@@ -270,7 +270,7 @@
-        'caveat': 'RX time counts only successfully decoded PHY frames; failed receives/CCA are charged idle...',
+        'caveat': 'Mode-2 RX time counts union-merged CCA-busy exposure on the tuned channel (including collided/overheard frames); Mode-0/1 counts decoded RX frames.',
```

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:**
  - `source_overlap_v383.py`: +4 LOC (~168 LOC `<= 500 LOC`).
  - Khi `source_multichannel == 0` (đơn kênh), hành vi giữ nguyên 100%. Khi bật đa kênh, mỗi UAV chỉ chịu chi phí RX-busy cho lưu lượng trên đúng kênh mình điều hưởng.
- **Thiết kế Regression Test thực chất (`pytest`):**
  ```python
  def test_v385_w4_c12_multichannel_rx_busy_respects_tuned_channel():
      """Fails on V385: UAV tuned to ch1 gets billed RX-busy for traffic purely on ch6/ch11."""
      world = make_one_hop_world_v365(envs=1, seed=112, source_multichannel=True)
      d = world.network.data
      # Set UAV 0 transmitting on ch6, UAV 1 listening on ch1 (orthogonal channel)
      ch = d["dsdv_purge_due"].numpy()
      n = world.network.dims.n_radio
      ch[0, 0 + 2 * n] = SOURCE_CH_1  # TX on ch6
      ch[0, 1 + 2 * n] = SOURCE_CH_0  # RX tuned to ch1
      d["dsdv_purge_due"].assign(ch)
      run_overlap_step_with_tx(world, tx_node=0, dur_us=5000)
      assert int(d["rx_decoded_airtime_us"].numpy()[0, 1]) == 0
  ```

---

### `V385-W4-C13`
- **Mức độ:** P1 (HIGH) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `OPEN_UNFIXED_FROM_V382`
- **Nguyên nhân gốc rễ (Root Cause):**
  - `_move_nominal_force_v284` (`zhang_no_shield_v284.py:38-44`) và `_move_one_v80` (`mission_v80_shield.py:462-469`) chỉ tính công suất bay ngang ổn định Zeng (2019) Eq. (12), bỏ qua số hạng nghiêng lực đẩy $\kappa = \sqrt{1 + (\|a\|/g)^2}$ và biến thiên động năng $\Delta KE / (\eta_{\text{prop}}\Delta t)$ đã được cài đặt chuẩn xác trên CPU tại `rotary_energy.py:56-81` (Zeng 2019 Appendix A Eq. 69).
  - Toàn bộ YAML sản xuất (`production_uavnetsim_a2a_dsdv_v336_alt100_autofov.yaml:51`) đều để `enable_accel_energy: false`, làm đánh giá thấp tới `+94.1%` (`706.94 W` vs `1372.02 W`) khi tăng tốc `32 -> 40 m/s`!
- **Các file & hàm/kernel cần sửa trong V385:**
  - **Tạo helper Warp dùng chung (`~38 LOC`):** `research/zhang_xue/src/zhang_xue/gpu/kernels/rotary_energy_wp_v385.py` chứa `@wp.func def zeng_power_wp_v385(vx0, vy0, vx1, vy1, dt_s, use_accel)` đồng bộ 100% hằng số với `ZengBatteryConfig` trong `rotary_energy.py` (giúp cả `zhang_no_shield_v284.py` và `mission_v80_shield.py` không phình LOC vượt 500!).
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:28-44` & `mission_v80_shield.py:462-469` (gọi `zeng_power_wp_v385` với `vel_prev` trước khi ghi đè `vel`).
  - `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:45-54` (`steady_full_step_reserve_j` cộng thêm biên gia tốc tối đa khi `enable_accel_energy=True`).
  - `research/zhang_xue/configs/production_uavnetsim_a2a_dsdv_v336_alt100_autofov.yaml:51` (bật `enable_accel_energy: true` cho cấu hình vật lý tốc độ cao `40 m/s`).
- **Bản vá cụ thể (Code Snippet):**

```python
# New file: research/zhang_xue/src/zhang_xue/gpu/kernels/rotary_energy_wp_v385.py (~35 LOC)
"""GPU Warp mirror of rotary_energy.py (Zeng 2019 Eq. 12 & Appendix A Eq. 69)."""
from zhang_xue.gpu.state_v67 import HAS_WARP, wp
from zhang_xue.mobility.rotary_energy import ZengBatteryConfig

_CFG = ZengBatteryConfig()
_P0 = float(_CFG.p0_w); _PI = float(_CFG.pi_w)
_UTIP2 = float(_CFG.u_tip_mps ** 2); _TWO_V02 = float(2.0 * _CFG.v0_mps ** 2)
_PAR_K = float(0.5 * _CFG.d0 * _CFG.rho * _CFG.s * _CFG.area_m2)
_MASS = float(_CFG.uav_mass_kg); _ETA = float(_CFG.prop_efficiency); _G = float(_CFG.gravity_mps2)

if HAS_WARP:
    @wp.func
    def zeng_power_wp_v385(
        vx0: float, vy0: float, vx1: float, vy1: float, dt_s: float, use_accel: int
    ) -> float:
        if use_accel == 0:
            v = wp.sqrt(vx1 * vx1 + vy1 * vy1)
            x = (v * v) / _TWO_V02
            return (_P0 * (1.0 + 3.0 * v * v / _UTIP2)
                    + _PI * wp.sqrt(1.0 / (wp.sqrt(1.0 + x * x) + x))
                    + _PAR_K * v * v * v)
        dt = wp.max(1.0e-6, dt_s)
        v0 = wp.sqrt(vx0 * vx0 + vy0 * vy0)
        v1 = wp.sqrt(vx1 * vx1 + vy1 * vy1)
        v_avg = 0.5 * (v0 + v1)
        ax = (vx1 - vx0) / dt; ay = (vy1 - vy0) / dt
        a_norm = wp.sqrt(ax * ax + ay * ay)
        kappa = wp.sqrt(1.0 + (a_norm / _G) * (a_norm / _G))
        x = (v_avg * v_avg) / _TWO_V02
        ind_inner = (kappa * kappa) / (wp.sqrt(kappa * kappa + x * x) + x)
        p_blade = _P0 * (1.0 + 3.0 * v_avg * v_avg / _UTIP2)
        p_ind = _PI * kappa * wp.sqrt(ind_inner)
        p_par = _PAR_K * v_avg * v_avg * v_avg
        dke = wp.max(0.0, 0.5 * _MASS * (v1 * v1 - v0 * v0))
        return p_blade + p_ind + p_par + dke / (_ETA * dt)
```

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:**
  - `rotary_energy_wp_v385.py`: 35 LOC. `zhang_no_shield_v284.py` và `mission_v80_shield.py` thực tế **giảm 4 LOC** nhờ thay 5 dòng công thức lặp bằng 1 lời gọi `zeng_power_wp_v385(...)` (`mission_v80_shield.py`: `486 → 482 LOC <= 500 LOC`).
  - Khi `enable_accel_energy=False`, kết quả khớp bit-level với Zeng steady-state cũ; khi `enable_accel_energy=True`, khớp `rotary_energy.zeng_propulsion_power_with_accel_w` tới `< 1e-2 W`.
- **Thiết kế Regression Test thực chất (`pytest`):**
  ```python
  def test_v385_w4_c13_gpu_accel_propulsion_matches_cpu_zeng_eq69():
      """Fails on V385: GPU ignores acceleration power (706.94 W vs 1372.02 W at 32->40 m/s)."""
      from zhang_xue.mobility.rotary_energy import zeng_propulsion_power_with_accel_w
      p_cpu = zeng_propulsion_power_with_accel_w((32.0, 0.0), (40.0, 0.0), dt_s=1.0)
      p_gpu = eval_zeng_power_wp_v385(32.0, 0.0, 40.0, 0.0, dt_s=1.0, use_accel=1)
      assert np.isclose(p_gpu, p_cpu, rtol=1e-4, atol=1e-2)
      assert np.isclose(p_gpu, 1372.02, atol=0.5)
  ```

---

## 4. Thiết Kế Sửa Lỗi Gốc Chi Tiết (`V385-W4-C14` – `V385-W4-C19`)

### `V385-W4-C14`
- **Mức độ:** P2 (MEDIUM) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `NEW_REGRESSION`
- **Nguyên nhân gốc rễ (Root Cause):**
  `mission_v80.py:150-154` khởi tạo 4 buffer mới trên thiết bị (`battery_pre_motion_v384`, `step_radio_energy_j`, `preflight_retire_v383`, `step_retired_writeoff_j`, cộng thêm `step_avionics_energy_j` và `uav_coll_mask` từ các bản vá trên), nhưng `mission_v79.py:251-253` (`_reset_with_device_mask`) chỉ xóa `zhang_violations` qua `clear_violations_v383` mà bỏ quên toàn bộ 4 buffer này. Khi một world reset chọn lọc và bước đầu gặp `step_blocked == 1`, số liệu `step_retired_writeoff_j` hay `step_radio_energy_j` của tập cũ sẽ bị đọc nhầm sang tập mới!
- **Các file & hàm/kernel cần sửa trong V385:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/diagnostic_reset_v383.py:1-8` (thêm kernel `clear_v383_energy_buffers`).
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:251-255` (`_reset_with_device_mask`).
- **Bản vá cụ thể (Unified Diff):**

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/diagnostic_reset_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/diagnostic_reset_v383.py
@@ -6,3 +6,20 @@ from zhang_xue.gpu.state_v67 import wp
 def clear_violations_v383(mask:wp.array(dtype=wp.uint8),counts:wp.array2d(dtype=wp.int32)):
     e,k=wp.tid()
     if mask[e]!=wp.uint8(0):counts[e,k]=0
+
+@wp.kernel
+def clear_v383_energy_buffers(
+    mask: wp.array(dtype=wp.uint8),
+    step_radio: wp.array2d(dtype=wp.float32),
+    preflight_retire: wp.array2d(dtype=wp.uint8),
+    retired_writeoff: wp.array2d(dtype=wp.float32),
+    bat_pre_motion: wp.array2d(dtype=wp.float32),
+    has_pre_motion: int,
+):
+    e, u = wp.tid()
+    if mask[e] != wp.uint8(0):
+        step_radio[e, u] = 0.0
+        preflight_retire[e, u] = wp.uint8(0)
+        retired_writeoff[e, u] = 0.0
+        if has_pre_motion != 0:
+            bat_pre_motion[e, u] = 0.0
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v79.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v79.py
@@ -251,6 +251,14 @@
         if "zhang_violations" in w:
             from zhang_xue.gpu.kernels.diagnostic_reset_v383 import clear_violations_v383
             self._launch(clear_violations_v383,(self.envs,3),[done_wp,w["zhang_violations"]])
+        if "step_radio_energy_j" in w:
+            from zhang_xue.gpu.kernels.diagnostic_reset_v383 import clear_v383_energy_buffers
+            has_pm = 1 if "battery_pre_motion_v384" in w else 0
+            pm_buf = w["battery_pre_motion_v384"] if has_pm else w["step_radio_energy_j"]
+            self._launch(clear_v383_energy_buffers, (self.envs, 6), [
+                done_wp, w["step_radio_energy_j"], w["preflight_retire_v383"],
+                w["step_retired_writeoff_j"], pm_buf, has_pm,
+            ])
```

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:**
  - `diagnostic_reset_v383.py`: 8 → 25 LOC; `mission_v79.py`: 452 → 460 LOC (`<= 500 LOC`).
  - Reset chọn lọc 100% theo `done_wp` — không bao giờ chạm vào các env đang chạy song song có `done_wp[e] == 0`.
- **Thiết kế Regression Test thực chất (`pytest`):**
  ```python
  def test_v385_w4_c14_selective_reset_clears_all_v383_v384_buffers():
      """Fails on V385: all 4 V383/V384 buffers keep stale episode values after selective reset."""
      world = make_one_hop_world_v365(envs=2, seed=114)
      for key, val in [
          ("step_radio_energy_j", 1.25), ("step_retired_writeoff_j", 720.0),
          ("battery_pre_motion_v384", 5000.0),
      ]:
          world.buffers[key].assign(np.full((2, 6), val, dtype=np.float32))
      world.buffers["preflight_retire_v383"].assign(np.ones((2, 6), dtype=np.uint8))

      world._reset_with_device_mask(wp.array(np.array([1, 0], dtype=np.uint8), device=world.device))
      for key in ("step_radio_energy_j", "step_retired_writeoff_j", "battery_pre_motion_v384", "preflight_retire_v383"):
          arr = world.buffers[key].numpy()
          assert np.all(arr[0] == 0), f"{key} leaked across reset on env 0"
          assert np.all(arr[1] != 0), f"{key} was erroneously wiped on unreset env 1"
  ```

---

### `V385-W4-C15`
- **Mức độ:** P2 (MEDIUM) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `OPEN_UNFIXED_FROM_V382`
- **Nguyên nhân gốc rễ (Root Cause):**
  - `_zhang_penalty_v284` (`zhang_no_shield_v284.py:77,87-94`) và `_extra_swept_penalty_v306` kiểm tra va chạm tòa nhà hoàn toàn bằng phép chiếu 2D `(x, y)` (tòa nhà cao vô hạn theo trục $z$), không đối chiếu cao độ UAV `pos[e, i, 2]` (ví dụ `100 m` trong cấu hình `alt100`) với chiều cao mái tòa nhà `rect_building_height_m` (`75 m`).
  - Cả `_zhang_penalty_v284:77` và `_sense_visible_v79/v249` (`mission_v79_kernels.py:254`) đều gắn cứng biên AoI `[0.0, 1000.0]` thay vì tham số `map_size_m`.
- **Các file & hàm/kernel cần sửa trong V385:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py` (thêm `map_size_m: float = 1000.0`, `building_nfz_2d: bool = True` để tách minh bạch chế độ NFZ hình trụ 2D của Zhang 2024 vs va chạm vật lý 3D).
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:77-94,154-182` & `mission_v79_kernels.py:254` (dùng `map_size_m`, `rect_building_height_m`, `building_nfz_2d`).
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:350-358,383-396`.
- **Bản vá cụ thể (Unified Diff):**

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
@@ -75,18 +75,21 @@ if HAS_WARP:
             x=pos[e,i,0]
             y=pos[e,i,1]
-            if x<0.0 or x>1000.0 or y<0.0 or y>1000.0:
+            z=pos[e,i,2]
+            if x<0.0 or x>map_size_m or y<0.0 or y>map_size_m:
                 outside+=1
                 flags=flags|1
             in_building=int(0)
             for k in range(n_buildings):
                 idx=e*b_stride+k if b_stride>0 else k
+                if building_nfz_2d == 0 and z >= rect_building_height_m:
+                    continue
                 bx=buildings[idx,0]
                 by=buildings[idx,1]
                 halfx=buildings[idx,2]
                 fourth=buildings[idx,3]
```
*(Áp dụng tương tự trong `_extra_swept_penalty_v306` và thay `1000.0` bằng `map_size_m` tại `mission_v79_kernels.py:254`.)*

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:**
  - `zhang_no_shield_v284.py`: +4 LOC (~239 LOC `<= 500 LOC`).
  - Mặc định `map_size_m = 1000.0` và `building_nfz_2d = True` bảo toàn 100% tương thích ngược với Zhang (2024) 2D NFZ, đồng thời khi đặt `building_nfz_2d = False` ở các kịch bản `alt100` (`z = 100 m > roof = 75 m`), va chạm 3D nhất quán hoàn toàn với kênh PHY 3D và `_obstacle3_v385`.
- **Thiết kế Regression Test thực chất (`pytest`):**
  ```python
  def test_v385_w4_c15_3d_building_clearance_and_parametric_map_size():
      """Fails on V385: z=100m over 75m building is always penalized and map_size is hardcoded 1000."""
      w3d = make_one_hop_world_v365(envs=1, seed=115, building_nfz_2d=False, rect_building_height_m=75.0, map_size_m=1200.0)
      b = w3d.build_wp.numpy()[0]  # first rectangular building center
      pos = w3d.buffers["positions"].numpy()
      pos[0, 0] = [b[0], b[1], 100.0]     # 25 m above 75 m roof -> 0 building violation in 3D mode
      pos[0, 1] = [1100.0, 500.0, 100.0]  # inside 1200 m map -> 0 outside violation
      w3d.buffers["positions"].assign(pos)
      w3d.buffers["battery_pre_motion_v384"].assign(np.full((1, 6), 50000.0, dtype=np.float32))
      w3d._run_zhang_penalties_only()
      viol = w3d.buffers["zhang_violations"].numpy()[0]
      assert viol[0] == 0 and viol[2] == 0
  ```

---

### `V385-W4-C16`
- **Mức độ:** P3 (LOW) | **Reachability:** `SHARED_CORE` | **V385_Status:** `NEW_REGRESSION`
- **Nguyên nhân gốc rễ (Root Cause):**
  Tại `radio_energy_v383.py:32,37`, kernel dùng `pa_dc_w` được cache tĩnh một lần trong `mission_v79.__init__:138` (`0.5 + params.tx_power_w / 0.20`), nhưng dòng `37` lại tính hiệu chỉnh ACK theo `net.tx_power_current[e]` động! Nếu `tx_power_current[e]` khác với `params.tx_power_w` lúc khởi tạo (ví dụ `pa_dc_w = 1.0 W` tại `0.1 W`, nhưng chạy ở `tx_power_current = 0.5 W` với `ack = 0.1 W`), mỗi giây ACK bị tính `1.0 + (0.1 - 0.5)*5 = -1.0 J < 0`, kích hoạt `net.overflow[e] = 1` giả!
- **Các file & hàm/kernel cần sửa trong V385:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:32-38` (`debit_actual_radio_v383`).
- **Bản vá cụ thể (Unified Diff):**

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
@@ -29,10 +29,12 @@ def debit_actual_radio_v383(net:NetworkBuffersV67,dims:SimDimsV67,
     if total_us<0 or hello_us<0 or data_us<0 or ack_us<0:
         net.overflow[e]=wp.uint8(1)
         return
-    joules=pa_dc_w*float(total_us)*1.e-6
+    # Derive PA DC power directly from live net.tx_power_current[e] so baseline and
+    # HELLO/DATA/ACK deltas share the exact same reference power even if tx_power_w changes.
+    tx_p_live = net.tx_power_current[e]
+    pa_dc_live = 0.5 + tx_p_live * 5.0
+    joules = pa_dc_live * float(total_us) * 1.e-6
     if dims.hello_power_control!=0:
         joules+=net.hello_extra_energy_j[e,u]
     if dims.data_power_control!=0:
         joules+=net.data_extra_energy_j[e,u]
-    joules+=(ack_tx_w_v383(dims,net.tx_power_current[e])-net.tx_power_current[e])*5.e-6*float(ack_us)
+    joules+=(ack_tx_w_v383(dims, tx_p_live) - tx_p_live) * 5.e-6 * float(ack_us)
```

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:**
  - `radio_energy_v383.py`: +2 LOC (~62 LOC `<= 500 LOC`). Giữ nguyên tham số `pa_dc_w` trong chữ ký hàm để không phá vỡ ABI gọi kernel hiện có.
- **Thiết kế Regression Test thực chất (`pytest`):**
  ```python
  def test_v385_w4_c16_dynamic_tx_power_current_no_false_negative_ack_overflow():
      """Fails on V385: pa_dc_w=1.0 (0.1W) with live tx_power_current=0.5W produces -1.0 J -> overflow."""
      world = make_one_hop_world_v365(envs=1, seed=116, tx_power_w=0.1, ack_power_w_v373=0.1)
      d = world.network.data
      d["tx_power_current"].assign(np.array([0.5], dtype=np.float32))
      d["tx_airtime"].assign(np.full((1, 7), 100_000, dtype=np.int32))
      d["hello_tx_airtime_us"].assign(np.zeros((1, 7), dtype=np.int32))
      d["data_tx_airtime_us"].assign(np.zeros((1, 7), dtype=np.int32))
      world._launch_debit_actual_radio_only()
      assert int(d["overflow"].numpy()[0]) == 0
      # 0.1 s of 0.1 W ACK => 0.1 s * (0.5 + 0.1*5.0) W = 0.1 J
      assert np.isclose(float(world.buffers["step_radio_energy_j"].numpy()[0, 0]), 0.1, atol=1e-4)
  ```

---

### `V385-W4-C17`
- **Mức độ:** P1 (HIGH) | **Reachability:** `LEGACY` | **V385_Status:** `INCOMPLETE_V385_FIX`
- **Nguyên nhân gốc rễ (Root Cause):**
  1. `mission_v79_kernels.py:66-77,119-125,228` gắn cứng `dt = 1.0` (`nx = x + vx`), biên `[10.0, 990.0]`, và dòng `228` tính `step_j = (p_blade + p_ind + p_par + 15.0) + pa_dc_w * air_s` thiếu `* dt_s` (làm sai năng lượng $2\times$ khi `dt_s = 0.5 s`).
  2. `mission_v96_backup.py:103,169-170` gắn cứng biên `[10.001, 989.999]` / `[10.01, 989.99]` thay vì `map_size_m` và `margin_m`.
  3. Trong nhánh V80 Shield (`mission_v80.py:304-339`, `mission_v80_shield.py:440-443`), từ V383 `debit_actual_radio_v383` chạy **trước** `_move_v80_open`. Khi `_move_v80_open` gặp `phys_fail != 0`, nó chỉ đặt `failed[e] = 1; intervention[e] = 0.0; return` mà **không hoàn tác năng lượng radio vừa trừ** (`battery` bị hụt dù bước vật lý bị hủy) và **không đặt `vel = 0`**!
- **Các file & hàm/kernel cần sửa trong V385:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:62-126,220-235` (truyền `dt_s`, `map_size_m`, `margin_m`, và nhân `* dt_s` tại dòng 228).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v96_backup.py:103,169-170` (tham số hóa `lo = margin_m + 1e-3`, `hi = map_size_m - margin_m - 1e-3`).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:438-448` (`_move_v80_open`: nhận `step_radio_energy_j`, khi `phys_fail != 0` hoàn tác `battery[e, u] += step_radio_energy_j[e, u]`, đặt `step_radio_energy_j[e, u] = 0.0` và `vel[e, u, 0..1] = 0.0`).
- **Bản vá cụ thể (Unified Diff):**

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py
@@ -225,8 +225,9 @@ if HAS_WARP:
             air_s = wp.float32(net.tx_airtime[e, u]) / 1.0e6
-            step_j = (p_blade + p_ind + p_par + 15.0) + pa_dc_w * air_s
+            step_j = (p_blade + p_ind + p_par + 15.0) * dt_s + pa_dc_w * air_s
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py
@@ -438,6 +438,14 @@ if HAS_WARP:
         if phys_fail != 0:
             failed[e] = wp.uint8(1)
             intervention[e] = 0.0
+            # Rollback pre-motion radio debit and halt velocity on rejected physics step
+            for u in range(6):
+                if step_radio_energy_j[e, u] > 0.0:
+                    battery[e, u] = wp.min(e_max_j, battery[e, u] + step_radio_energy_j[e, u])
+                    battery_comp[e, u] = 0.0
+                    step_radio_energy_j[e, u] = 0.0
+                vel[e, u, 0] = 0.0; vel[e, u, 1] = 0.0
+                v_actual[e, u, 0] = 0.0; v_actual[e, u, 1] = 0.0
             return
```

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:**
  - `mission_v80_shield.py`: `482 + 8 = 490 LOC` (vẫn `<= 500 LOC`!). `mission_v79_kernels.py`: ~326 LOC. `mission_v96_backup.py`: ~212 LOC.
  - Khi `phys_fail == 0` (bước hợp lệ), hoàn toàn không có overhead; khi `phys_fail != 0`, trạng thái pin và vận tốc được khôi phục nguyên tử sạch sẽ.
- **Thiết kế Regression Test thực chất (`pytest`):**
  ```python
  def test_v385_w4_c17_v79_dt_energy_and_v80_phys_fail_radio_rollback():
      """Fails on V385: V79 charges 2x energy at dt=0.5s; V80 phys_fail leaks radio debit."""
      w79 = make_mission_v79(envs=1, seed=117, dt_s=0.5)
      b0 = float(w79.buffers["battery"].numpy()[0, 0])
      w79.step(wp.zeros((1, 6, 2), dtype=wp.float32), wp.zeros((1, 6), dtype=wp.int32))
      drain79 = b0 - float(w79.buffers["battery"].numpy()[0, 0])
      assert 80.0 < drain79 < 110.0, f"V79 ignored dt_s=0.5: drain={drain79}"

      w80 = make_mission_v80(envs=1, seed=117, zhang_reward_no_shield=False, strict_braking_terminate=True)
      # Place UAV 0 already violating safe distance inside building to force phys_fail != 0
      b_pre = w80.buffers["battery"].numpy().copy()
      force_v80_phys_fail(w80)
      assert int(w80.buffers["failed"].numpy()[0]) == 1
      assert np.allclose(w80.buffers["battery"].numpy(), b_pre, atol=1e-4)
      assert np.all(w80.buffers["velocities"].numpy() == 0.0)
  ```

---

### `V385-W4-C18`
- **Mức độ:** P3 (LOW) | **Reachability:** `LEGACY` | **V385_Status:** `OPEN_UNFIXED_FROM_V382`
- **Nguyên nhân gốc rễ (Root Cause):**
  1. 5 kernel năng lượng legacy (`hello_power_v337.py:29-33`, `data_power_v343.py:23-27`, `ack_power_v373.py:34-38`, `mission_energy_v252.py:25-33`, `radio_listen_v345.py:21-34`) vẫn giữ nguyên trong mã nguồn mà không chặn gọi độc lập với `delta < 0` (có thể cộng ngược pin vượt `e_max_j`) hoặc không có `warnings.warn(..., DeprecationWarning)`.
  2. Tại `random_scene_v230.py:17`, `_v232_unit_counter` vẫn dùng phép XOR giao hoán `key = wp.uint32(seed_value) ^ world_episode ^ ...`, khiến `(seed=0, ep=1)` và `(seed=1, ep=0)` sinh cùng bản đồ (trái với `_v240_unit_counter:24-35` đã sửa).
- **Các file & hàm/kernel cần sửa trong V385:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/hello_power_v337.py`, `data_power_v343.py`, `ack_power_v373.py`, `mission_energy_v252.py`, `radio_listen_v345.py`: thêm guard `if battery[e, u] <= 0.0: comp[e, u] = 0.0; return`, clamp `wp.min(e_max_j, ...)` (hoặc `delta = wp.max(0.0, delta)` khi không có baseline kèm theo), và docstring `DEPRECATED — use debit_actual_radio_v383 / commit_retirement_v383`.
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/random_scene_v230.py:15-21` (`_v232_unit_counter`).
- **Bản vá cụ thể (Unified Diff):**

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/random_scene_v230.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/random_scene_v230.py
@@ -14,7 +14,10 @@ if HAS_WARP:
     @wp.func
     def _v232_unit_counter(seed_value: int, world_episode: wp.uint32, salt: wp.uint32) -> wp.uint32:
-        key = wp.uint32(seed_value) ^ world_episode ^ salt
+        # Asymmetric Murmur3-style avalanche mix eliminates (seed ^ world_episode) aliasing
+        h = (wp.uint32(seed_value) * wp.uint32(0x9E3779B1)) ^ (world_episode * wp.uint32(0x85EBCA77)) ^ salt
+        h = (h ^ (h >> wp.uint32(16))) * wp.uint32(0x7FEB352D)
+        h = (h ^ (h >> wp.uint32(15))) * wp.uint32(0x846CA68B)
+        return h ^ (h >> wp.uint32(16))
```

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:**
  - Tất cả 6 tệp đều `< 120 LOC`. Không ảnh hưởng bất kỳ đường chạy sản xuất V385 (`scene_v240=True`, `_actual_radio_v383=True`), nhưng loại bỏ hoàn toàn bẫy hồi quy trên các bài ablation/unit test legacy.
- **Thiết kế Regression Test thực chất (`pytest`):**
  ```python
  def test_v385_w4_c18_v232_counter_no_xor_aliasing_and_legacy_kernels_safe():
      """Fails on V385: _v232_unit_counter(0, 1) == _v232_unit_counter(1, 0)."""
      k01 = eval_v232_unit_counter(seed_value=0, world_episode=1, salt=17)
      k10 = eval_v232_unit_counter(seed_value=1, world_episode=0, salt=17)
      assert k01 != k10
  ```

---

### `V385-W4-C19`
- **Mức độ:** P3 (LOW) | **Reachability:** `LEGACY` | **V385_Status:** `OPEN_UNFIXED_FROM_V382`
- **Nguyên nhân gốc rễ (Root Cause):**
  Tại `third_party/UavNetSim/energy/energy_model.py:52-83`:
  1. `energy_monitor()` (`:62-75`) chỉ chờ `1e5` µs (`0.1 s`) rồi kiểm tra `residual_energy <= ENERGY_THRESHOLD`, **không bao giờ gọi `power_consumption(speed)` hay trừ năng lượng bay** khỏi `residual_energy`.
  2. `power_consumption(speed)` (`:60`) trả về 1 `float`, nhưng `test()` (`:82`) giải nén 4 biến `temp_p, temp_blade, temp_induced, temp_para = self.power_consumption(speed)` $\Rightarrow$ luôn crash `TypeError`.
  3. Công thức `p_ind` ở dòng `52-58` trừ hai số lớn gần nhau (`sqrt(1 + x^2) - x`) gây mất ổn định số ở tốc độ cao.
- **Các file & hàm/kernel cần sửa trong V385:**
  - `third_party/UavNetSim/energy/energy_model.py:52-84` (`power_consumption`, `energy_monitor`, `test`).
- **Bản vá cụ thể (Unified Diff):**

```diff
--- a/third_party/UavNetSim/energy/energy_model.py
+++ b/third_party/UavNetSim/energy/energy_model.py
@@ -52,29 +52,29 @@ class EnergyModel:
     def power_consumption(self, speed):
-        p_induced = self.p_i * math.sqrt(math.sqrt(1 + (speed ** 4) / (4 * (self.v0 ** 4))) - (speed ** 2) / (2 * (self.v0 ** 2)))
+        x = (speed * speed) / (2.0 * self.v0 * self.v0)
+        p_induced = self.p_i * math.sqrt(1.0 / (math.hypot(1.0, x) + x))
         p_blade = self.p_0 * (1 + 3 * (speed ** 2) / (self.u_tip ** 2))
         p_para = 0.5 * self.d0 * self.rho * self.s * self.a * (speed ** 3)
         return p_blade + p_induced + p_para
 
     def energy_monitor(self):
         while True:
             yield self.env.timeout(1e5)  # 0.1 s
             speed = np.linalg.norm(self.my_drone.velocity)
+            consumed_j = self.power_consumption(speed) * 0.1
+            self.my_drone.residual_energy = max(0.0, self.my_drone.residual_energy - consumed_j)
             if self.my_drone.residual_energy <= config.ENERGY_THRESHOLD:
                 self.my_drone.sleep = True
 
     def test(self):
         speed = 10.0
-        temp_p, temp_blade, temp_induced, temp_para = self.power_consumption(speed)
+        temp_p = self.power_consumption(speed)
         return temp_p
```

- **Kiểm soát tác dụng phụ & quy tắc `<= 500 LOC`:**
  - `energy_model.py`: ~85 LOC (`<= 500 LOC`). Không chạm lõi GPU `zhang_xue`, nhưng sửa dứt điểm bộ tham chiếu CPU `UavNetSim`.
- **Thiết kế Regression Test thực chất (`pytest`):**
  ```python
  def test_v385_w4_c19_uavnetsim_energy_monitor_depletes_and_test_no_typeerror():
      """Fails on V385: residual_energy never decreases and test() raises TypeError."""
      em = build_uavnetsim_energy_model(initial_energy_j=10000.0, velocity=(10.0, 0.0, 0.0))
      assert em.test() > 0.0
      em.env.run(until=1_000_000)  # 1.0 s = 10 monitor steps
      assert em.my_drone.residual_energy < 10000.0 - 50.0
  ```

---

## 5. Lộ Trình Tích Hợp & Kiểm Soát Giới Hạn `<= 500 LOC`

### Thứ tự triển khai theo 4 đợt (không xung đột ABI)
1. **Đợt 1 (P0/P1 Bảo toàn năng lượng & Radio):** `C01` (`tx_union_airtime_us` + `steady_full_step_reserve_j`), `C16` (`pa_dc_live`), `C12` (kênh điều hưởng RX-busy), `C11` (xóa `battery_comp`), `C02` (`energy_ledger_v385.py` + `step_radio_energy_j` + `step_avionics_energy_j`), `C10` (per-UAV `idle_baseline` sau preflight), `C14` (`clear_v383_energy_buffers`).
2. **Đợt 2 (P0/P1 Reward & No-Shield Safety):** `C03` + `C09` (monotone latch + UQ8.8 + GCS-delivered belief), `C05` + `C06` + `C15` (xác UAV chết là vật cản, kiểm tra `failed`, cắt bước cạn pin theo tỷ lệ, `swept_penalty_optin=True` + khử trùng bitmask theo UAV, 3D building clearance + `map_size_m`).
3. **Đợt 3 (P1/P2 Moving PHY, Obstacles & Accel):** `C07` (V330 end-pose `1.0` + overflow freeze giữa lát + `rx_interf_energy` cho SINR động), `C04` (`_obstacle3_v385` có signed distance + vector thoát ngắn nhất + sentinel liên tục cho cả DSDV & Neighbor82), `C13` (`rotary_energy_wp_v385.py` + YAML), `C08` (ITU-R P.526-16 3D slant-path).
4. **Đợt 4 (Legacy Hardening):** `C17` (V79 `dt_s` + V80 `phys_fail` radio rollback + V96 bounds), `C18` (deprecation + Murmur3 `_v232_unit_counter`), `C19` (`UavNetSim/energy_model.py`).

### Bảng kiểm tra tuân thủ `<= 500 LOC` sau toàn bộ bản vá

| Tệp mã nguồn | LOC V385 hiện tại | Dự kiến sau bản vá | Trạng thái `<= 500 LOC` |
| :--- | :---: | :---: | :---: |
| `scripts/gpu/train_one_hop_power_v365.py` | 501 | **~477** (tách `energy_ledger_v385.py`) | **ĐẠT (`<= 500`)** |
| `scripts/gpu/energy_ledger_v385.py` *(mới)* | 0 | ~42 | **ĐẠT** |
| `research/zhang_xue/src/zhang_xue/gpu/kernels/rotary_energy_wp_v385.py` *(mới)* | 0 | ~35 | **ĐẠT** |
| `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py` | 485 | ~490 | **ĐẠT** |
| `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py` | 452 | ~460 | **ĐẠT** |
| `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py` | 404 | ~425 | **ĐẠT** |
| `scripts/gpu/train_joint_radio_v345.py` | 301 | ~312 | **ĐẠT** |
| `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py` | 211 | ~239 | **ĐẠT** |
| `scripts/gpu/moving_network_endurance_v372.py` | 198 | ~188 | **ĐẠT** |
| `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py` | 163 | ~188 | **ĐẠT** |
| `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py` | 163 | ~175 | **ĐẠT** |
| `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py` | 155 | ~168 | **ĐẠT** |
| `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py` | 57 | ~62 | **ĐẠT** |
| `research/zhang_xue/src/zhang_xue/gpu/kernels/diagnostic_reset_v383.py` | 8 | ~25 | **ĐẠT** |

---

*Xác nhận hoàn tất: Báo cáo bao phủ **19/19 lỗi xác nhận** (`V385-W4-C01` đến `V385-W4-C19`), bỏ qua hoàn toàn các phát hiện `ARBITER_REJECTED`, tuân thủ chặt quy tắc `<= 500 LOC`, chuẩn vật lý Zhang (2024) / Xue (2026) / Zeng (2019) / ITU-R P.526-16, và được thiết kế độc lập 100% bởi Phase 3 Fix Architect Agent B.*
