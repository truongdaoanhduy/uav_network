# KIẾN TRÚC SỬA LỖI TẬN GỐC V385 — DOMAIN W4 (FIX ARCHITECT A — ĐỘC LẬP)
**(Mission Dynamics, Geometry, Sensing, Obstacles `_obstacle3_v385`, NFZ/No-Shield, Rotary & Radio Energy Conservation, Moving PHY)**

- **Nguồn sự thật duy nhất (Arbiter Report):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v385_arbiter_reports/domainW4_arbiter.md`
- **Mã nguồn đối chiếu (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v385/V385_FULL_SOURCE_ROOT_CAUSES_CPU_EVIDENCE_20261210/SOURCE`
- **Chuẩn vật lý & tài liệu tham chiếu:** Zhang et al. (IEEE T-IV 2024, Eq. 1, 2, 16, 26–32), Xue et al. (Electronics 2026, 15, 1875), Zeng, Xu & Zhang (IEEE TWC 2019, Eq. 12 & Appendix A Eq. 69), ITU-R P.526-16 §4.1.
- **Phạm vi:** Bao phủ **19/19 lỗi được xác nhận** (`8 CONSENSUS_ACCEPTED`: `V385-W4-C01`–`C08` + `11 ARBITER_CONFIRMED`: `V385-W4-C09`–`C19`). Bỏ qua hoàn toàn 2 lỗi toàn phần và 2 tiểu mục `ARBITER_REJECTED` (`W4-A-09`, `W4-A-11`, tiểu mục mass `W4-B-12`, tiểu mục ACK `W4-A-04`).

---

## TỔNG QUAN PHÂN BỔ WAVE & QUẢN TRỊ MODULE `<= 500 LOC`

| Wave | Mức độ | Số lỗi | Mã lỗi | Reachability chính |
|---|---|---:|---|---|
| **Wave 0** | **P0 (CRITICAL)** | **4** | `V385-W4-C01`, `V385-W4-C02`, `V385-W4-C03`, `V385-W4-C09` | 100% `ACTIVE_NEIGHBOR82` |
| **Wave 1** | **P1 (HIGH)** | **9** | `V385-W4-C04`, `V385-W4-C05`, `V385-W4-C06`, `V385-W4-C07`, `V385-W4-C10`, `V385-W4-C11`, `V385-W4-C12`, `V385-W4-C13`, `V385-W4-C17` | 7 `ACTIVE_NEIGHBOR82`, 1 `SHARED_CORE`, 1 `LEGACY` |
| **Wave 2** | **P2 (MEDIUM)** | **3** | `V385-W4-C08`, `V385-W4-C14`, `V385-W4-C15` | 2 `ACTIVE_NEIGHBOR82`, 1 `SHARED_CORE` |
| **Wave 3** | **P3 (LOW)** | **3** | `V385-W4-C16`, `V385-W4-C18`, `V385-W4-C19` | 1 `SHARED_CORE`, 2 `LEGACY` |

### Chiến lược tuân thủ quy tắc `<= 500 LOC` của tác giả
Một số file lõi trong V385 đã sát hoặc vượt ngưỡng 500 dòng (`scripts/gpu/train_one_hop_power_v365.py`: 501 LOC, `mission_v80_shield.py`: 508 LOC, `mission_v79_kernels.py`: 538 LOC). Để sửa tận gốc mà **không làm phình file** (thậm chí giảm LOC về `<= 500`):
1. Tạo 2 module tiện ích nhỏ, chuyên biệt (mỗi module `< 80 LOC`):
   - `research/zhang_xue/src/zhang_xue/gpu/kernels/energy_kahan_v386.py` (~65 LOC): chứa `@wp.func` dùng chung `_kahan_debit_battery_v386` (bất biến Kahan + clamp + reset `comp=0` + tắt `radio_alive`) và `_zeng_propulsion_power_gpu_v386` (Zeng 2019 Eq. 12 + Appendix A Eq. 69 có gia tốc).
   - `scripts/gpu/energy_accounting_v386.py` (~60 LOC): chứa hàm hạch toán năng lượng bước từ `step_radio_energy_j` & `step_retired_writeoff_j` dùng chung cho `train_one_hop_power_v365.py` và `moving_network_endurance_v372.py`, kéo `train_one_hop_power_v365.py` từ `501 LOC` xuống `~475 LOC`.
2. Thay thế các khối Kahan và Zeng lặp lại (10–12 dòng mỗi chỗ) trong `zhang_no_shield_v284.py`, `mission_v80_shield.py`, `mission_v79_kernels.py`, `radio_energy_v383.py`, `radio_listen_v345.py` bằng 1–2 dòng gọi `@wp.func`, giúp giảm LOC của cả `mission_v80_shield.py` và `mission_v79_kernels.py`.

---

## WAVE 0 — P0 ACTIVE BLOCKERS (CRITICAL)

### [V385-W4-C01] Cộng dồn `total_us` (Mode-2 ACK sidecar chồng lấp) mâu thuẫn hợp khoảng RX, cắt xén `listen_s`/`decoded_s` và làm thiếu cận dự trữ `steady_full_step_reserve_j`
- **Mức độ:** P0 (CRITICAL) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `INCOMPLETE_V385_FIX` (`V382-V4-C17`)
- **Nguyên nhân gốc rễ (Root Cause):**
  - Trong `source_overlap_v383.py:67,87,96-102`, thời gian thu bận `rx_decoded_airtime_us` được tích phân theo **hợp (union)** các khoảng không phát (`not rx_txing`), nghĩa là phân hoạch thời gian thực của một máy thu phát đơn là $T_{\text{tx,union}} + T_{\text{listen}} = \Delta t$ với $T_{\text{tx,union}} = \left|\bigcup_k I_{\text{tx},k}\right| \le \Delta t$.
  - Tuy nhiên, `radio_energy_v383.py:39` lại lấy `listen_s = wp.max(0.0, dt_s - float(total_us) * 1.e-6)`, trong đó `total_us = net.tx_airtime[e, u]` là **tổng cộng dồn (additive sum)** của khung chính và tối đa `SOURCE_PHY_ACK_CAP=8` ACK sidecar chồng lấp. Khi tổng cộng dồn vượt $\Delta t$ (hoặc vượt $T_{\text{tx,union}}$), `listen_s` bị trừ oan về `0.0`, kéo theo `decoded_s = min(listen_s, rx_decoded_airtime_us)` bị cắt sạch 100% năng lượng RX/IDLE thực tế.
  - Đồng thời, `rotary_energy.py:45-53` (`steady_full_step_reserve_j`) chỉ cộng `1.0 * dt_s * rf_pa_dc_power_w(tx_power_w)`, bỏ qua: (a) ACK sidecar chồng lấp trong Mode-2 (có thể phát đồng thời tối đa `1 + ack_cap` luồng RF trên cùng tick), (b) chênh lệch công suất khi `ack_power_w_v373 > tx_power_w`, và (c) cận năng lượng RX/IDLE khi `radio_rx_power_w > pa_dc_w`.
- **Các file & hàm/kernel cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/state_v67.py` (thêm mảng `tx_union_airtime_us: wp.array2d(dtype=wp.int32)` hoặc tích lũy trong `NetworkBuffersV67` & xóa tại `reset_v67.py` / `clear_accumulators` trong `step_v67`).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:62-102` (`_source_overlap_energy_v384`): tích lũy `s.tx_union_airtime_us[e, rx] += dt` khi `rx_txing` là `True`.
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:25-46` (`debit_actual_radio_v383`): dùng `tx_union_us` cho `listen_s` (vẫn giữ `total_us` cộng dồn cho công suất PA của từng khung TX thực phát).
  - `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:45-53` (`steady_full_step_reserve_j`) và `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:155-160`.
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
@@ -36,11 +36,15 @@
     if dims.data_power_control!=0:
         joules+=net.data_extra_energy_j[e,u]
     joules+=(ack_tx_w_v383(dims,net.tx_power_current[e])-net.tx_power_current[e])*5.e-6*float(ack_us)
     if dims.radio_listen_energy!=0:
-        listen_s=wp.max(0.0,dt_s-float(total_us)*1.e-6)
+        # Mode-2 tracks exact union TX time; legacy modes are single-stream (union == total_us).
+        union_us = net.tx_union_airtime_us[e, u] if dims.route_mode == 2 else total_us
+        if union_us < 0 or float(union_us) * 1.e-6 > dt_s + 1.e-5:
+            net.overflow[e] = wp.uint8(1)
+            return
+        listen_s = wp.max(0.0, dt_s - float(union_us) * 1.e-6)
         # In mode-2 this is union-merged CCA-busy RX exposure, not merely
         # successful PHY decode time. Keep key for checkpoint ABI.
         decoded_s=wp.min(listen_s,wp.max(0.0,float(net.rx_decoded_airtime_us[e,u])*1.e-6))
         listen_j=idle_w*listen_s+(rx_w-idle_w)*decoded_s
```
```diff
--- a/research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py
+++ b/research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py
@@ -45,10 +45,25 @@
 def steady_full_step_reserve_j(
     v_max_mps: float, dt_s: float, tx_power_w: float,
     cfg: ZengBatteryConfig = ZengBatteryConfig(),
+    *,
+    ack_power_w: float | None = None,
+    max_concurrent_ack_streams: int = 0,
+    radio_rx_power_w: float = 0.0,
+    a_max_mps2: float = 0.0,
+    enable_accel_energy: bool = False,
 ) -> float:
-    """Upper bound for steady level flight + at most one tick of own airtime."""
+    """Sound upper bound for 1 full tick: propulsion + avionics + TX/ACK sidecars + RX/IDLE."""
     v = float(v_max_mps)
     p_blade_max = cfg.p0_w * (1.0 + 3.0 * (v / cfg.u_tip_mps) ** 2)
     p_parasite_max = 0.5 * cfg.d0 * cfg.rho * cfg.s * cfg.area_m2 * v ** 3
-    return dt_s * (p_blade_max + cfg.pi_w + p_parasite_max + cfg.avionics_w + rf_pa_dc_power_w(tx_power_w))
+    p_ind_max = cfg.pi_w
+    p_acc_max = 0.0
+    if enable_accel_energy and a_max_mps2 > 0.0:
+        kappa_max = math.hypot(1.0, float(a_max_mps2) / cfg.gravity_mps2)
+        p_ind_max = cfg.pi_w * (kappa_max ** 1.5)
+        v_prev_worst = max(0.0, v - float(a_max_mps2) * dt_s)
+        p_acc_max = 0.5 * cfg.uav_mass_kg * (v * v - v_prev_worst * v_prev_worst) / (max(1e-3, cfg.prop_efficiency) * dt_s)
+    p_main_rf = max(rf_pa_dc_power_w(tx_power_w), float(radio_rx_power_w))
+    p_ack_sidecars = max(0, int(max_concurrent_ack_streams)) * rf_pa_dc_power_w(tx_power_w if ack_power_w is None else ack_power_w)
+    return dt_s * (p_blade_max + p_ind_max + p_parasite_max + p_acc_max + cfg.avionics_w + p_main_rf + p_ack_sidecars)
```
Và tại `mission_v80.py:155-160`: truyền `ack_power_w=params.ack_power_w_v373`, `max_concurrent_ack_streams=SOURCE_PHY_ACK_CAP if params.routing_profile in ('dsdv', 'neighbor82') else 0`, `radio_rx_power_w=params.radio_rx_power_w_v345 if params.radio_listen_energy_v345 else 0.0`, `a_max_mps2=params.a_max_mps2`, `enable_accel_energy=bool(getattr(params, 'enable_accel_energy', False))`.
- **Kiểm soát tác dụng phụ:** Bảo toàn chính xác bất biến phân hoạch thời gian $T_{\text{tx,union}} + T_{\text{listen}} = \Delta t$ và $0 \le T_{\text{rx,busy}} \le T_{\text{listen}}$. Không thay đổi ngữ nghĩa PA cộng dồn của từng khung TX thực phát (vẫn phản ánh đúng năng lượng phần cứng khi sidecar phát song song). Cận dự trữ `full_step_reserve_j` đảm bảo UAV qua preflight không bao giờ cạn pin giữa bước. Tăng `< 15 LOC` ở mỗi file, giữ toàn bộ `<= 500 LOC`.
- **Regression Test thực chất:**
  - `test_v385_c01_mode2_ack_overlap_preserves_listen_time_and_reserve`: Dựng world Mode-2 (`radio_listen_energy_v345=True`, `idle_w=0.2`, `rx_w=0.5`), thiết lập trực tiếp trạng thái MAC có 1 khung chính `600_000 us` chồng lấp với 2 ACK sidecar tổng `500_000 us` trong cùng cửa sổ `600_000 us` (`total_us = 1_100_000 > 1_000_000`, `tx_union_airtime_us = 600_000`), và `rx_decoded_airtime_us = 350_000` trong `400_000 us` còn lại. Chạy `debit_actual_radio_v383`: trên V385 cũ `listen_j == 0.0` (FAIL); sau vá `listen_j == 0.2 * 0.4 + (0.5 - 0.2) * 0.35 == 0.185 J` (sai số `< 1e-5`) và `steady_full_step_reserve_j(...) >= actual_max_step_j` ở `ack_power_w=0.5`.

---

### [V385-W4-C02] Hạch toán năng lượng radio không clamp đối nghịch pin bị clamp về `0.0` (`step_radio_energy_j` bị bỏ quên $\Rightarrow$ crash `propulsion_j < 0`) và `moving_network_endurance_v372` không trừ `step_retired_writeoff_j`
- **Mức độ:** P0 (CRITICAL) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `INCOMPLETE_V385_FIX` (`V382-V4-C17`)
- **Nguyên nhân gốc rễ (Root Cause):**
  - `debit_actual_radio_v383` tính `actual[e, u] = wp.min(battery[e, u], joules)` và ghi vào `w["step_radio_energy_j"]` (`mission_v80.py:306`), nhưng cả `train_one_hop_power_v365.py:281-316` lẫn `moving_network_endurance_v372.py:77-93` đều **không đọc `step_radio_energy_j`** mà tái dựng lại tổng `hello_j + data_j + other_j + listen_j` chưa clamp rồi trừ vào `drain` đã clamp tại `0.0`.
  - Khi `battery_pre < joules` (xảy ra tự nhiên khi `energy_full_step_preflight=False`), `drain = battery_pre < joules`, dẫn đến `propulsion_j = drain - retired_j - radio_unclamped < 0`, gây `RuntimeError: V373 negative energy` làm sập huấn luyện.
  - Ngoài ra, `moving_network_endurance_v372.py:92` hoàn toàn không trừ `step_retired_writeoff_j`, làm gộp hàng nghìn Joule pin bị xóa sổ ở preflight vào `flight_energy`.
  - Về chuẩn vật lý: cần ghi trực tiếp năng lượng lực đẩy thực tế đã trừ (`step_flight_energy_j` sau clamp pin trong `_move_nominal_force_v284` / `_move_v80_open`) thay vì suy ngược bằng hiệu số, đồng thời chuẩn hóa tỷ lệ các thành phần radio theo hệ số clamp $\alpha_{e,u} = \text{step\_radio\_energy\_j}[e,u] / \text{radio\_nominal\_j}[e,u] \in [0, 1]$ để bảo toàn đồng nhất thức $\Delta E_{\text{battery}} \equiv E_{\text{flight}} + E_{\text{radio,actual}} + E_{\text{retired}}$ tới sai số FP32/Kahan.
- **Các file & hàm/kernel cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:152-154,326-339`: thêm buffer `step_flight_energy_j` (`(envs, 6)` float32), truyền vào `_move_nominal_force_v284` và `_move_v80_open`.
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:44-50` & `mission_v80_shield.py:469-475`: ghi `step_flight_energy_j[e, u] = wp.min(battery[e, u], step_j)` trước khi trừ pin.
  - Tạo module dùng chung `scripts/gpu/energy_accounting_v386.py` (~60 LOC) và gọi từ `scripts/gpu/train_one_hop_power_v365.py:281-316` và `scripts/gpu/moving_network_endurance_v372.py:76-95`.
- **Bản vá cụ thể (`scripts/gpu/energy_accounting_v386.py` + diff vào 2 script):**
```python
# scripts/gpu/energy_accounting_v386.py (mới, ~58 LOC)
from __future__ import annotations
import numpy as np

def decompose_step_energy_v386(world, battery_pre: np.ndarray, ack_power_w: float) -> dict[str, float]:
    n = world.network.data
    w = world.buffers
    us = n["tx_airtime"].numpy()[:, :6].astype(np.float64)
    hu = n["hello_tx_airtime_us"].numpy()[:, :6].astype(np.float64)
    du = n["data_tx_airtime_us"].numpy()[:, :6].astype(np.float64)
    ack_us = us - hu - du
    if bool((ack_us < -2).any()):
        raise RuntimeError("Negative ACK/other PHY airtime in V386")
    pa_base = 0.5 + float(world.params.tx_power_w) / 0.2
    hello_nom = hu * 1e-6 * pa_base + n["hello_extra_energy_j"].numpy()[:, :6].astype(np.float64)
    data_nom = du * 1e-6 * pa_base + n["data_extra_energy_j"].numpy()[:, :6].astype(np.float64)
    ack_nom = np.maximum(0.0, ack_us) * 1e-6 * (0.5 + float(ack_power_w) / 0.2)
    listen_nom = n["radio_listen_energy_j"].numpy()[:, :6].astype(np.float64)
    radio_nom = hello_nom + data_nom + ack_nom + listen_nom
    radio_actual = w["step_radio_energy_j"].numpy()[:, :6].astype(np.float64)
    scale = np.where(radio_nom > 1e-12, np.clip(radio_actual / np.maximum(radio_nom, 1e-12), 0.0, 1.0), 0.0)
    hello_j = float((hello_nom * scale).sum())
    data_j = float((data_nom * scale).sum())
    ack_j = float((ack_nom * scale).sum())
    listen_j = float((listen_nom * scale).sum())
    flight_j = float(w["step_flight_energy_j"].numpy()[:, :6].astype(np.float64).sum())
    retired_j = float(w["step_retired_writeoff_j"].numpy()[:, :6].astype(np.float64).sum())
    drain_j = float((battery_pre - w["battery"].numpy().astype(np.float64)).sum())
    residual = abs(drain_j - (flight_j + hello_j + data_j + ack_j + listen_j + retired_j))
    if min(hello_j, data_j, ack_j, listen_j, flight_j, retired_j) < -1e-5 or residual > 1e-2:
        raise RuntimeError(f"V386 energy conservation violation: drain={drain_j}, residual={residual}")
    return {
        "hello_j": hello_j, "data_j": data_j, "ack_j": ack_j, "other_j": ack_j,
        "listen_j": listen_j, "propulsion_j": flight_j, "retired_j": retired_j,
        "drain_j": drain_j, "ack_us": ack_us,
    }
```
Và tách `avionics_j = 15.0 * dt_s` (tùy chọn báo cáo riêng `energy_avionics_j` từ `step_avionics_energy_j` nếu phân tích `E_fly` vs `E_sense` theo Zhang/Xue, đồng thời giữ tổng `flight_propulsion_plus_avionics` cho ABI cũ).
- **Kiểm soát tác dụng phụ:** Loại bỏ hoàn toàn khả năng âm năng lượng giả khi pin chạm `0.0` (cả khi `energy_full_step_preflight=False`), đồng thời đóng chặt bảo toàn năng lượng $\left|\Delta E_{\text{bat}} - (E_{\text{flight}} + E_{\text{radio,actual}} + E_{\text{retired}})\right| \le 10^{-2}\text{ J}$. Đưa `train_one_hop_power_v365.py` từ `501 LOC` xuống `~478 LOC` (`<= 500 LOC`).
- **Regression Test thực chất:**
  - `test_v385_c02_clamped_battery_no_negative_propulsion_and_writeoff_excluded`: (1) Tạo world `energy_full_step_preflight=False`, đặt `battery[0, 0] = 0.05 J` với `radio_listen_energy_v345=True, idle_w=0.25, rx_w=0.5`, chạy 1 bước: kiểm tra `decompose_step_energy_v386` không văng `RuntimeError`, `propulsion_j >= 0.0`, và `abs(drain - (flight + radio_actual + retired)) < 1e-4`. (2) Chạy `moving_network_endurance_v372` với preflight bật và pin khởi tạo `1000 J`: xác nhận `retired_j > 0` không bị cộng vào `flight_energy`.

---

### [V385-W4-C03] Bẫy farm thưởng khám phá vô hạn (`above[e,c]` bị unlatch) và thiếu hệ số chia `/256.0` UQ8.8 khi `static_raw_count == 0` trong `mission_v288.py`
- **Mức độ:** P0 (CRITICAL) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `OPEN_UNFIXED_FROM_V382` (`V382-V4-C03`, `V382-V4-C12`)
- **Nguyên nhân gốc rễ (Root Cause):**
  - `mission_v288.py:78-81` đặt lại `above[e, c] = wp.uint8(0)` mỗi khi `ds[0] < threshold`. Trong mô hình DS với $P_d = 0.9, P_f = 0.1$, một lần đo âm tính giả làm $m(T)$ rơi xuống dưới `threshold`, rồi bước sau tăng lại qua `threshold` sẽ kích hoạt lại `crossings[e, c] = 1` và thưởng `+10.0` vô hạn lần trên cùng 1 ô (vi phạm Zhang 2024 Eq. 28: mỗi mục tiêu chỉ được thưởng khám phá tối đa một lần mỗi episode).
  - `mission_v288.py:66-67` đọc `float(net.ledger_pos[...])` trực tiếp mà không kiểm tra `static_raw_count == 0`: ở chế độ AoI (`static_raw_count == 0`), `ledger_pos`/`ledger_neg` lưu ở định dạng cố định **UQ8.8** (nhân `256`) và phải nhân suy giảm $\exp(-\eta \cdot \text{age})$ theo `t = int(ep_step[e])` giống hệt `_reward_v79`. Bỏ qua `/256.0` làm bằng chứng DS bị phóng đại $256\times$.
- **Các file & hàm/kernel cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:48-82,119-131` (`_compute_zhang_reward_v288`, `apply_zhang_reward_v288`).
- **Bản vá cụ thể:** *(kết hợp trực tiếp với tham số `use_gcs_belief` của `V385-W4-C09` bên dưới để sửa một lần gọn gàng)*
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
@@ -52,32 +52,48 @@
                                    crossings: wp.array2d(dtype=wp.uint8),
                                    blocked: wp.array(dtype=wp.uint8),
                                    failed: wp.array(dtype=wp.uint8),
+                                   ep_step: wp.array(dtype=wp.int32),
                                    logmf: float,logme:float,threshold:float,
-                                   zhang_max: int):
+                                   eta: float, static_raw_count: int,
+                                   zhang_max: int, use_gcs_belief: int):
         e,c=wp.tid()
         deltas[e,c]=0.0
         crossings[e,c]=wp.uint8(0)
         if blocked[e]!=wp.uint8(0) or failed[e]!=wp.uint8(0):
             return
         p=float(0.0)
         n=float(0.0)
+        t_now = int(ep_step[e])
+        recv = 6 if use_gcs_belief != 0 else -1
         for u in range(N_UAV):
-            if net.ledger_gen[e,u,u,c] >= 0:
-                plus=float(net.ledger_pos[e,u,u,c])
-                minus=float(net.ledger_neg[e,u,u,c])
+            holder = recv if recv >= 0 else u
+            gen = net.ledger_gen[e, holder, u, c]
+            if gen >= 0:
+                if static_raw_count != 0:
+                    plus = float(net.ledger_pos[e, holder, u, c])
+                    minus = float(net.ledger_neg[e, holder, u, c])
+                else:
+                    age = float(wp.max(0, t_now - gen))
+                    decay = wp.exp(-eta * age)
+                    plus = (float(net.ledger_pos[e, holder, u, c]) / 256.0) * decay
+                    minus = (float(net.ledger_neg[e, holder, u, c]) / 256.0) * decay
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
+        # Zhang (2024) Eq. (28): monotone one-shot discovery latch per cell per episode.
         if currently_above and above[e,c]==wp.uint8(0):
             crossings[e,c]=wp.uint8(1)
-        above[e,c]=wp.uint8(1) if currently_above else wp.uint8(0)
+            above[e,c]=wp.uint8(1)
```
Và tại `apply_zhang_reward_v288`: truyền `b['episode_step']`, `float(world.params.ds_aoi_eta)`, `int(world.params.static_raw_count)`, `int(world.params.zhang_max_fusion_v364)`, `int(getattr(world.params, 'v288_use_gcs_belief', 1))`.
- **Kiểm soát tác dụng phụ:** Giữ nguyên hoàn toàn ABI 8 thành phần thưởng (`components[e, 0]`, `components[e, 1]`). Chặn tuyệt đối việc thưởng lặp vượt quá `num_cells * OMEGA2_V288` và đảm bảo nhất quán 100% phép giải mã UQ8.8/AoI giữa `_reward_v79` và `_compute_zhang_reward_v288`. File `mission_v288.py` đạt `~178 LOC` (`<= 500 LOC`).
- **Regression Test thực chất:**
  - `test_v385_c03_monotone_discovery_latch_and_uq88_decoding`: (1) Cho ô `c=0` vượt ngưỡng (`ds[0] >= 0.8`), rồi bơm bằng chứng âm tính để `ds[0] < 0.5`, rồi lại bơm dương tính để `ds[0] >= 0.8`: kiểm tra tổng `num_crossings` qua 3 bước đúng bằng `1` (V385 cũ cho `2`). (2) Đặt `static_raw_count=0`, `ledger_pos = 256` (1.0 mẫu thực ở UQ8.8), `age = 0`: kiểm tra `prev_u` khớp chính xác `_ds_v79(1.0, 0.0, ...)[2]` thay vì `_ds_v79(256.0, 0.0, ...)[2]`.

---

### [V385-W4-C09] Rò rỉ Oracle niềm tin toàn đội trong `mission_v288.py` (kích hoạt trực tiếp bởi `radio_listen_world_v345.py`)
- **Mức độ:** P0 (CRITICAL) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `OPEN_UNFIXED_FROM_V382` (`V382-V4-C16`)
- **Nguyên nhân gốc rễ (Root Cause):**
  - `_compute_zhang_reward_v288` tại `mission_v288.py:64-74` đọc thẳng sổ cái nội bộ `net.ledger_pos[e, u, u, c]` của cả 6 UAV và hợp nhất toàn cục tức thời mà bỏ qua hoàn toàn mạng truyền thông 802.11 CSMA/CA.
  - Vì `RadioListenWorldV345` (`scripts/gpu/radio_listen_world_v345.py:72,79`) gọi trực tiếp `apply_zhang_reward_v288(self)` ở mỗi bước huấn luyện Neighbor82/V365, đội UAV nhận đủ 100% thưởng `omega1`/`omega2` ngay cả khi im lặng hoàn toàn (`GCS PDR = 0%`).
- **Các file & hàm/kernel cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py` (`GPUWorldV80Params`): thêm trường `v288_use_gcs_belief: bool = True` (chỉ cho phép đặt `False` tường minh trong ablation lý tưởng không mạng Zhang-2024 thuần túy).
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:48-82,119-131`: như diff ở `V385-W4-C03` (`holder = 6` đọc sổ cái hợp nhất đã tới GCS `net.ledger_*[e, 6, u, c]` khi `use_gcs_belief != 0`).
  - `scripts/gpu/radio_listen_world_v345.py:83-100`: giữ `v288_use_gcs_belief=True` mặc định trên mọi cấu hình mạng phân tán.
- **Bản vá cụ thể:** Đã tích hợp đồng bộ trong diff của `V385-W4-C03` kết hợp thêm trường vào `GPUWorldV80Params`:
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
@@ -32,6 +32,7 @@
     radio_idle_power_w_v345: float = 0.0  # listening/CCA when not TX
     radio_rx_power_w_v345: float = 0.0  # absolute power on successfully decoded RX
+    v288_use_gcs_belief: bool = True  # Ground Eq.27/28 in GCS-delivered ledger (holder=6); False only for ideal-comm ablation
```
- **Kiểm soát tác dụng phụ:** Không làm vỡ bất kỳ bài test ablation Zhang-2024 không mạng nào (chỉ cần truyền tường minh `v288_use_gcs_belief=False`), trong khi khóa chặt tính chân thực truyền thông–trinh sát trên mọi thí nghiệm mạng có dây/không dây V345/V365/V385.
- **Regression Test thực chất:**
  - `test_v385_c09_silent_fleet_receives_zero_v288_reward`: Tạo `RadioListenWorldV345`, cho 6 UAV bay trên vùng có mục tiêu nhưng ép `discrete = 0` (im lặng 100%, không gửi gói nào tới GCS) trong 10 bước. Trên V385 cũ `v288_cognitive_bonus.sum() > 0` và `v288_discovery_bonus.sum() > 0` (FAIL); sau vá cả hai đều bằng `0.0` cho đến khi có gói dữ liệu thực sự đến được GCS (`ledger_gen[e, 6, u, c] >= 0`).

---

## WAVE 1 — P1 CRITICAL/HIGH FIXES (9 LỖI)

### [V385-W4-C04] Bản vá `_obstacle3_v385` chưa hoàn chỉnh: trộn khoảng cách biên với vector tâm mà thiếu `(hx, hy)`, chỉ bật cho `neighbor82_v377`, sentinel `(1,1,1)` gây gián đoạn và bỏ qua chiều cao 3D
- **Mức độ:** P1 (HIGH) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `INCOMPLETE_V385_FIX` (`V382-V4-C10`)
- **Nguyên nhân gốc rễ (Root Cause):**
  - `_obstacle3_v385` tại `zhang_obstacle3_v332.py:115-135` xuất `(sqrt(edge2)/map_size, (x-cx)/map_size, (y-cy)/map_size)`: ghép khoảng cách tới **biên** với vector tới **tâm** mà không cung cấp nửa kích thước `(hx, hy)` hay vector tới điểm biên gần nhất `(edx, edy)`, làm hai tòa nhà khác kích thước cùng tâm tạo quan sát trùng hệt nhau bên trong.
  - Khi UAV ở bên trong tòa nhà (`edge2 == 0`), khoảng cách bị kẹp về `0.0` (mất signed distance âm và hướng thoát ngắn nhất tới mặt gần nhất).
  - Sentinel `(1.0, 1.0, 1.0)` tạo bước nhảy gián đoạn gấp `10–20×` tại rìa FoV (`radius/map_size ~ 0.05–0.10 -> 1.0`), `map_size = 1000.0` bị gắn cứng, không lọc theo chiều cao 3D `pos[e, u, 2] < roof_height_m`, và dòng `157` chỉ bật `_obstacle3_v385` cho `neighbor82_v377=True` (bỏ rơi nhánh DSDV V365).
- **Các file & hàm/kernel cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:82-163` (`_obstacle3_v385`, `obstacle3_from_world_v332`).
- **Bản vá cụ thể:**
  - Giữ nguyên kích thước 3 đặc trưng/tòa nhà (`RECT_OBS_DIM_V332 = 30`) để không phá vỡ ABI Actor 95D, nhưng đồng nhất hoàn toàn hình học biên có dấu (Signed Boundary Vector):
    - Ngoài tòa nhà: `signed_dist = sqrt(edx^2 + edy^2)` và vector hướng từ điểm biên gần nhất tới UAV `(edx, edy) = (x - nearest_x, y - nearest_y)`.
    - Bên trong tòa nhà (`edx == 0` và `edy == 0`): tính độ sâu xâm nhập tới 4 cạnh `pen_x = hx - abs(x - cx)`, `pen_y = hy - abs(y - cy)`, chọn cạnh gần nhất để xuất `signed_dist = -min(pen_x, pen_y) < 0` cùng vector thoát ngắn nhất về đúng cạnh đó.
    - Chuẩn hóa theo `radius` (hoặc `map_size` đồng nhất từ `p.area_size_m`) với sentinel liên tục tại rìa FoV `(radius / map_size, 0.0, 0.0)` (tại rìa FoV `d == radius/map_size`, chỉ báo khoảng cách liên tục không tạo cú sốc gradient `1.0`).
    - Lọc độ cao 3D: bỏ qua tòa nhà nếu `z >= roof_height_m` (khi UAV bay hẳn phía trên mái ở `z=100m > 75m`).
    - Kích hoạt `_obstacle3_v385` thống nhất cho cả DSDV V365 lẫn Neighbor82 (chỉ giữ `_obstacle3_v332` khi `legacy_obstacle3_v332=True`).
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py
@@ -88,50 +88,69 @@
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
+        edge_sentinel = radius / map_size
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
                 idx=e*stride+j if stride>0 else j
+                if roof_height_m > 0.0 and z >= roof_height_m:
+                    continue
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
+                        vx = edx
+                        vy = edy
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
- **Kiểm soát tác dụng phụ:** Giữ nguyên hoàn toàn chiều `(E, 6, 30)` cho mạng Actor; loại bỏ hoàn toàn bước nhảy gián đoạn ở biên FoV và phân biệt chính xác hai tòa nhà cùng tâm khác kích thước. File `zhang_obstacle3_v332.py` tăng lên `~182 LOC` (`<= 500 LOC`).
- **Regression Test thực chất:**
  - `test_v385_c04_obstacle3_signed_boundary_3d_and_dsdv_parity`: (1) Đặt UAV tại `(cx+5, cy)` trong 2 tòa nhà khác nhau `(hx=20, hy=60)` vs `(hx=60, hy=20)` ở `z=50m < 75m`: xác nhận quan sát khác nhau và `sdist < 0`, vector trỏ đúng cạnh thoát gần nhất. (2) Nâng UAV lên `z=100m > 75m`: tòa nhà không còn xuất hiện như vật cản va chạm. (3) Kiểm tra rìa FoV `d = radius - 1e-3` vs `radius + 1e-3`: chênh lệch `output[..., 0] < 1e-5` (liên tục). (4) Xác nhận chạy đúng với cả `neighbor82_v377=False` (DSDV).

---

### [V385-W4-C05] UAV đã cạn pin (`battery <= 0`) bị bỏ qua khỏi kiểm tra va chạm, `_zhang_penalty_v284` thiếu kiểm tra `failed[e]`, và bước bay cuối miễn phí khi tắt preflight
- **Mức độ:** P1 (HIGH) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `INCOMPLETE_V385_FIX` (`V382-V4-C08`)
- **Nguyên nhân gốc rễ (Root Cause):**
  - Trong `_zhang_penalty_v284:99` và `_extra_swept_penalty_v306:184`, điều kiện `if j == i or battery[e, j] <= 0.0: continue` coi UAV `j` đã cạn pin là "tàng hình", cho phép UAV sống `i` bay xuyên trực tiếp qua xác UAV `j` mà không bị phạt va chạm. (Lưu ý: UAV chết đứng yên tại vị trí cuối của nó, vẫn là vật cản vật lý!)
  - `_zhang_penalty_v284:66` thiếu điều kiện `or failed[e] != wp.uint8(0)` (khác `_move_nominal_force_v284:16` và `_compute_zhang_reward_v288:60`), khiến thế giới đã fail vẫn bị cộng phạt Zhang.
  - Khi `energy_full_step_preflight=False`, `_move_nominal_force_v284:48` cho phép UAV còn `1 J` thực hiện trọn vẹn 1 bước bay tốn `~700 J` rồi mới clamp pin về `0.0` (tạo ra tới `~699 J` động năng miễn phí).
- **Các file & hàm/kernel cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:28-50,64-107,140-202`.
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:383-396` (truyền thêm `w["failed"]`).
- **Bản vá cụ thể:**
  1. **Va chạm với UAV đã cạn pin:** Trong `_zhang_penalty_v284` và `_extra_swept_penalty_v306`, chỉ bỏ qua UAV `i` đã chết ở vòng lặp ngoài (`battery_pre_motion[e, i] <= 0.0` vì nó không di chuyển và không chịu phạt chủ động), nhưng ở vòng lặp trong `j`, **KHÔNG bỏ qua `battery[e, j] <= 0.0`**: UAV `i` đang bay mà đâm vào xác UAV `j` đứng yên (`v_j = 0`) vẫn phải nhận phạt va chạm đầy đủ!
  2. **Chặn `failed[e] != 0`:** Thêm `if blocked[e] != wp.uint8(0) or failed[e] != wp.uint8(0): return` ở đầu cả `_zhang_penalty_v284` và `_extra_swept_penalty_v306`.
  3. **Loại bỏ bước bay cuối miễn phí khi `preflight=False`:** Trong `_move_nominal_force_v284`, tính `step_j` *trước* khi cập nhật `pos`; nếu `battery[e, u] < step_j`, tính tỷ lệ thời gian bay khả dụng `frac = wp.clamp(battery[e, u] / wp.max(1.0e-6, step_j), 0.0, 1.0)`, chỉ tích phân vị trí theo `dt_eff = dt_s * frac` (dừng giữa bước đúng lúc cạn pin) rồi trừ đúng `battery[e, u]` về `0.0` (bảo toàn 100% năng lượng–quãng đường!).
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
@@ -28,25 +28,27 @@
             vx=cand[e,u,0]
             vy=cand[e,u,1]
+            p_flight = _zeng_propulsion_power_gpu_v386(vel[e,u,0], vel[e,u,1], vx, vy, dt_s, enable_accel) + 15.0
+            air_s = wp.float32(net.tx_airtime[e,u]) / 1.0e6
+            step_j = p_flight * dt_s + pa_dc_w * air_s
+            avail_j = battery[e,u]
+            dt_eff = dt_s if avail_j >= step_j else dt_s * wp.clamp(avail_j / wp.max(1.0e-6, step_j), 0.0, 1.0)
             v_actual[e,u,0]=vx
             v_actual[e,u,1]=vy
-            vel[e,u,0]=vx
-            vel[e,u,1]=vy
-            pos[e,u,0]=pos[e,u,0]+vx*dt_s
-            pos[e,u,1]=pos[e,u,1]+vy*dt_s
+            pos[e,u,0]=pos[e,u,0]+vx*dt_eff
+            pos[e,u,1]=pos[e,u,1]+vy*dt_eff
+            vel[e,u,0]=vx if avail_j >= step_j else 0.0
+            vel[e,u,1]=vy if avail_j >= step_j else 0.0
             pos_xy[e,u,0]=pos[e,u,0]
             pos_xy[e,u,1]=pos[e,u,1]
-            ...
+            step_flight_j[e,u] = _kahan_debit_battery_v386(battery, battery_comp, net.radio_alive, e, u, step_j)
@@ -63,7 +65,7 @@
     ):
         e=wp.tid()
         for k in range(3):violation_counts[e,k]=0
-        if blocked[e]!=wp.uint8(0):
+        if blocked[e]!=wp.uint8(0) or failed[e]!=wp.uint8(0):
             return
@@ -95,8 +97,8 @@
             for j in range(6):
-                if j==i or battery[e,j]<=0.0:
+                if j==i:
                     continue
```
- **Kiểm soát tác dụng phụ:** Không bao giờ tạo ra năng lượng bay miễn phí kể cả khi tắt preflight; bảo toàn va chạm đối xứng giữa UAV sống và xác UAV hết pin; `zhang_no_shield_v284.py` vẫn `~215 LOC` (`<= 500 LOC`).
- **Regression Test thực chất:**
  - `test_v385_c05_dead_uav_collision_failed_guard_and_partial_final_step`: (1) Đặt UAV 1 hết pin tại `(200, 200)`, cho UAV 0 còn pin bay thẳng qua `(200, 200)`: xác nhận `violation_counts[0, 1] == 1` và nhận phạt `-30.0`. (2) Đặt `failed[0] = 1`: xác nhận `_zhang_penalty_v284` không cộng thêm phạt. (3) Với `preflight=False` và `battery[0, 0] = 1.0 J`, `v = 40 m/s`: xác nhận quãng đường đi được `<= 40.0 * (1.0 / 700.0) ~ 0.06 m` thay vì `40.0 m`.

---

### [V385-W4-C06] Mặc định `swept_penalty_optin=False` bỏ lọt xuyên vật cản/va chạm đối đầu; bật opt-in lại gây phạt kép và tăng bậc hai `extra_pair += 2`
- **Mức độ:** P1 (HIGH) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `OPEN_UNFIXED_FROM_V382` (`V382-V4-C06`, `V382-V4-C07`)
- **Nguyên nhân gốc rễ (Root Cause):**
  - Với `v_max = 40 m/s, dt_s = 1.0 s`, kiểm tra điểm cuối (endpoint-only) bỏ lọt hoàn toàn các bước xuyên góc tòa nhà hoặc hai UAV đi xuyên qua nhau.
  - Khi bật `swept_penalty_optin=True`, `_extra_swept_penalty_v306:201` cộng `extra_pair += 2` cho mỗi cặp `(i, j)` mà **không khử trùng theo từng UAV** (bằng bitmask 6-bit) và không kiểm tra xem UAV `i` hay `j` đã bị phạt va chạm điểm cuối với một UAV thứ ba `m` trong `_zhang_penalty_v284` hay chưa. Do đó cụm $k$ UAV va chạm tạo mức phạt $O(k^2)$ thay vì chỉ báo nhị phân $O(k)$ theo Zhang (2024) Eq. (31).
- **Các file & hàm/kernel cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:23` (`swept_penalty_optin: bool = True` — bật mặc định cho mọi cấu hình no-shield thực tế; vẫn cho phép `False` nếu ablation endpoint-only tường minh).
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:120-211` (`_extra_swept_penalty_v306`): dùng bitmask 6-bit `end_coll_mask` (tính từ điểm cuối của mọi UAV) và `swept_coll_mask` (đánh dấu bit `(1 << i)` và `(1 << j)` nếu `i` hoặc `j` còn sống chưa có trong `end_coll_mask`), rồi đếm popcount của `swept_coll_mask & (~end_coll_mask)`.
- **Bản vá cụ thể:**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
@@ -142,6 +142,15 @@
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
         for i in range(6):
@@ -182,19 +191,26 @@
             if end_inside_any == 0 and crossed_any != 0:
                 extra_building += 1
             for j in range(i+1,6):
-                if battery[e,j] <= 0.0:
-                    continue
-                end_dx = x1-pos[e,j,0]
-                end_dy = y1-pos[e,j,1]
-                if end_dx*end_dx+end_dy*end_dy < safe_distance*safe_distance:
-                    continue
+                x0j = pos[e,j,0] - (vel[e,j,0] * dt_s if battery[e,j] > 0.0 else 0.0)
+                y0j = pos[e,j,1] - (vel[e,j,1] * dt_s if battery[e,j] > 0.0 else 0.0)
+                end_dx = x1-pos[e,j,0]
+                end_dy = y1-pos[e,j,1]
+                start_dx = x0-x0j
+                start_dy = y0-y0j
                 mov_dx = end_dx-start_dx
                 mov_dy = end_dy-start_dy
                 denom = mov_dx*mov_dx+mov_dy*mov_dy
                 t = float(0.0)
                 if denom > 1.0e-12:
                     t = wp.clamp(-(start_dx*mov_dx+start_dy*mov_dy)/denom,0.0,1.0)
                 mdx = start_dx+t*mov_dx
                 mdy = start_dy+t*mov_dy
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
- **Kiểm soát tác dụng phụ:** Tổng số UAV bị phạt va chạm trong 1 bước luôn bị chặn chặt bởi $\le 6$ (không bao giờ phạt kép hoặc tăng bậc hai), đồng thời phát hiện đủ cả va chạm giữa bước với UAV sống lẫn xác UAV chết.
- **Regression Test thực chất:**
  - `test_v385_c06_swept_headon_and_3uav_linear_cap`: (1) Hai UAV cách `30 m` bay ngược chiều `40 m/s`: với cấu hình mặc định mới (`swept_penalty_optin=True`), `violation_counts[0, 1] == 2` (`-60.0`). (2) Ba UAV bay cắt tâm nhau tại `t=0.5`: xác nhận `violation_counts[0, 1] == 3` (`-90.0`), không phải `6` (`-180.0`) như V385 cũ.

---

### [V385-W4-C07] Moving PHY V330 (`_network_moving_phy_v330`) dừng ở `fraction=0.99`, tiếp tục biến đổi trạng thái PHY/HELLO sau overflow giữa tick, bỏ qua `_update_phy` và áp dụng `s.gain` lúc giải mã cho tích phân phơi nhiễm
- **Mức độ:** P1 (HIGH) | **Reachability:** `SHARED_CORE` | **V385_Status:** `INCOMPLETE_V385_FIX` (`V382-V4-C04`)
- **Nguyên nhân gốc rễ (Root Cause):**
  - `mission_v80.py:177-207`: (1) Vòng lặp `range(100)` dừng tại `fraction = 0.99`, nên ở `v = 40 m/s` vị trí RF cuối bước bị lệch `0.40 m` và `mission_v80.py:341` bỏ qua `_update_phy`. (2) Khi `n.step(...)` đặt `net.overflow[e] = 1` ở slice `k`, `w["step_blocked"]` không được cập nhật trong vòng lặp nên các slice `k+1..99` vẫn ghi đè `s.gain`, `_v330_last_*` và `hello_offer_pose`.
  - `source_overlap_v383.py:146-148`: `_source_frame_sinr_v319` nhân tích phân công suất phát `rx_rf_exposure_v383` (vốn chưa nhân `gain(t)`) với `s.gain` tại thời điểm kết thúc khung; trong chế độ Moving PHY khi `s.gain` thay đổi giữa khung (đi qua rìa tòa nhà hoặc đổi lát), nhiễu trước đó bị áp hệ số kênh sai.
- **Các file & hàm/kernel cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:173-208`:
    - Trong mỗi slice, gọi `reject_mac_overflow_v248` ngay sau `n.step(...)` để đóng băng ngay lập tức các world vừa overflow (cập nhật `w["step_blocked"]`).
    - Sau vòng lặp `range(100)`, chạy 1 lần đồng bộ cuối bước tại `fraction = 1.0` cho các world chưa bị chặn (`predict_rf_pose_v330` + `compute_channel_gain_v67_unfailed` + `apply_source_snapshot_policy_v330` + `capture_predicted_hello_v330`) để RF pose tại cuối bước khớp 100% với vị trí cam kết mà vẫn tuân thủ chính sách snapshot `100ms / 1m`.
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:146-149`: khi `dims.moving_phy_dynamic_gain != 0` (chỉ bật trong V330 moving PHY, giữ nguyên bit-level parity với UavNetSim tĩnh ở chế độ mặc định), dùng `s.rx_interf_energy` (đã tích phân theo `gain(t)` tức thời tại mỗi slice ở dòng `114` & `127`) thay vì nhân ngược `rx_rf_exposure_v383 * s.gain_end`.
- **Bản vá cụ thể:**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
@@ -170,6 +170,7 @@
             apply_source_snapshot_policy_v330,
         )
         from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67_unfailed
+        from zhang_xue.gpu.kernels.mission_v93_validation import reject_mac_overflow_v248
         w, n, p = self.buffers, self.network, self.params
         wp.copy(self._v330_events_start, n.data['event_count'])
         for slice_index in range(100):
@@ -205,6 +206,20 @@
                 clear_accumulators=(slice_index == 0),
                 event_budget_baseline=self._v330_events_start,
             )
+            self._launch(reject_mac_overflow_v248, self.envs, [
+                n.data["overflow"], w["step_blocked"], w["failed"], w["safety_reason"],
+            ])
+        # Finalize t=1.00 endpoint pose under the same 100ms/1m snapshot policy.
+        self._launch(predict_rf_pose_v330, (self.envs, 7), [
+            w["positions"], w["candidates"], w["battery"], w["step_blocked"],
+            w["rf_positions"], n.state, 1.0, float(p.dt_s), float(p.gcs_rf_antenna_height_m),
+        ])
+        self._launch(compute_channel_gain_v67_unfailed, (self.envs, 7), [
+            w["rf_positions"], n.data["radio_alive"], self.build_wp, self.blackout_wp,
+            self._v330_scratch_gain, 7, len(self.buildings), len(self.blackouts), self.blackout_r,
+            20, 50.0, self.obstacle_model_id, float(p.per_building_loss_db),
+            int(self.b_stride), int(self.bo_stride), int(p.blackout_shape_id), w["step_blocked"],
+        ])
+        self._launch(apply_source_snapshot_policy_v330, (self.envs, 7, 7), [
+            n.state, w["rf_positions"], self._v330_scratch_gain, self._v330_last_sample_us,
+            self._v330_last_episode, self._v330_last_tx, self._v330_last_rx, w["step_blocked"],
+        ])
```
- **Kiểm soát tác dụng phụ:** Không làm thay đổi bất kỳ bit nào của chế độ UavNetSim tĩnh (`source_dynamic_phy_v330=False`), đồng thời đảm bảo world bị overflow ở lát `k` không bao giờ bị ghi bẩn `s.gain` hay `hello_offer_pose` ở lát `k+1..99`.
- **Regression Test thực chất:**
  - `test_v385_c07_moving_phy_reaches_fraction_1_and_freezes_on_overflow`: (1) Chạy V330 với `v = 40 m/s`, kiểm tra `rf_positions[0, 0, :2]` sau bước khớp `positions[0, 0, :2]` (`< 1e-5 m`, không lệch `0.40 m`). (2) Đặt `max_events` nhỏ để gây overflow ở lát đầu: xác nhận `hello_offer_pose` và `_v330_last_sample_us` đóng băng hoàn toàn sau lát overflow.

---

### [V385-W4-C10] Miễn trừ `idle_baseline` của V385 dùng mặt nạ `active` trước preflight $\Rightarrow$ tạo thưởng ảo `+2.0` khi UAV nghỉ hưu ở preflight
- **Mức độ:** P1 (HIGH) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `NEW_REGRESSION`
- **Nguyên nhân gốc rễ (Root Cause):**
  - `train_one_hop_power_v365.py:260,356` chụp `active = obs[..., 9] > 0.5` *trước* `world.step_radio_power(...)`, rồi tính `idle_baseline = active.sum(-1) * idle_power_w * dt_s` ở cấp toàn thế giới.
  - Khi UAV bị nghỉ hưu tại preflight (`preflight_retire_v383[e, u] == 1`), `radio_listen_energy_j[e, u] == 0.0`, nhưng `idle_baseline` vẫn cộng `+0.2 J` cho nó, trực tiếp xóa tới `+2.0` điểm phạt phát TX của đồng đội sống trong `torch.clamp(radio_energy - idle, min=0.)`.
  - Ngoài ra, `_frame_radio_energy_j_per_world` tại `train_joint_radio_v345.py:66` gắn cứng hệ số `1.0 W` baseline (chỉ đúng khi `tx_power_w == 0.1 W`).
- **Các file & hàm/kernel cần sửa:**
  - `scripts/gpu/train_one_hop_power_v365.py:345-361`: tính `avoidable_energy` **theo từng UAV** với mặt nạ sau preflight `radio_funded = active & (preflight_retire == 0)` (hoặc đọc trực tiếp từ `step_radio_energy_j` trừ `idle_w * dt_s` chỉ trên các UAV có `step_radio_energy_j > 0` / `radio_funded`), rồi mới cộng `.sum(-1)`.
  - `scripts/gpu/train_joint_radio_v345.py:58-90`: đọc `step_radio_energy_j` (hoặc dùng `rf_pa_dc_power_w(world.params.tx_power_w)` thay cho hằng `1.0`) và tính `avoidable_energy` theo từng UAV trước khi `.sum(-1)`.
- **Bản vá cụ thể:**
```diff
--- a/scripts/gpu/train_one_hop_power_v365.py
+++ b/scripts/gpu/train_one_hop_power_v365.py
@@ -353,11 +353,15 @@
         tries=torch.as_tensor(diff['stats_retry'],dtype=torch.float32)
-        # V385: the static radio-IDLE draw is not actor-controllable.
-        # Active-mask snapshot came from the observation BEFORE this step.
-        idle_baseline=active.to(torch.float32).sum(-1)*float(idle_power_w*world.params.dt_s)
+        # V386: exclude preflight-retired UAVs and clamp avoidable excess per-UAV
+        # so a retired UAV's idle allowance never subsidizes a live peer's TX.
+        retired_mask = wp.to_torch(world.buffers['preflight_retire_v383']).detach().cpu() != 0
+        funded_active = active & (~retired_mask)
+        per_uav_radio_j = wp.to_torch(world.buffers['step_radio_energy_j']).detach().cpu().to(torch.float32)
+        per_uav_idle_j = funded_active.to(torch.float32) * float(idle_power_w * world.params.dt_s)
+        per_uav_avoidable_j = torch.clamp(per_uav_radio_j - per_uav_idle_j, min=0.0)
+        idle_baseline = (per_uav_radio_j - per_uav_avoidable_j).sum(-1)
         sum_fields['radio_idle_baseline_exempt_j']+=float(idle_baseline.sum())
         reward=_reward_from_novel_gcs_evidence_v362(mission,
             torch.as_tensor(delta['gcs_max_gain_v364'],dtype=torch.float32),
-            torch.as_tensor(delta['peer_max_gain_v364'],dtype=torch.float32),joules,tries,
-            failed=wp.to_torch(world.buffers['failed']),radio_idle_baseline_j=idle_baseline)
+            torch.as_tensor(delta['peer_max_gain_v364'],dtype=torch.float32),per_uav_avoidable_j.sum(-1),tries,
+            failed=wp.to_torch(world.buffers['failed']),radio_idle_baseline_j=None)
```
- **Kiểm soát tác dụng phụ:** Chặn triệt để mọi khoản trợ cấp chéo giữa UAV nghỉ hưu và UAV sống; vẫn dùng `step_radio_energy_j` (đã gồm HELLO/DATA/ACK PA chính xác ở mọi `tx_power_w`). Không tăng LOC ròng của `train_one_hop_power_v365.py`.
- **Regression Test thực chất:**
  - `test_v385_c10_preflight_retired_uav_gives_zero_idle_subsidy`: Tạo world có UAV 0 còn pin thấp hơn `full_step_reserve_j` (bị nghỉ hưu ở preflight) và UAV 1 còn đầy pin phát gói tốn `0.20 J` TX vượt mức idle: xác nhận `per_uav_avoidable_j` của UAV 1 vẫn đúng bằng `0.20 J` (phạt `-2.0`), không bị bù trừ thành `0.0` bởi UAV 0 đã nghỉ hưu.

---

### [V385-W4-C11] Thiếu xóa biến bù Kahan `battery_comp[e, u] = 0.0` khi pin chạm `0.0` trong cả 3 kernel lực đẩy và `radio_listen_v345.py`
- **Mức độ:** P1 (HIGH) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `INCOMPLETE_V385_FIX` (`V382-V4-C02`)
- **Nguyên nhân gốc rễ (Root Cause):**
  - `zhang_no_shield_v284.py:45-50`, `mission_v80_shield.py:470-475`, `mission_v79_kernels.py:229-234`, và `radio_listen_v345.py:29-34` đều không đặt `battery_comp[e, u] = 0.0` khi `battery[e, u] <= 0.0`, phá vỡ bất biến `battery == 0.0 => battery_comp == 0.0` mà các kernel V383 đã đặt ra.
- **Các file & hàm/kernel cần sửa:**
  - Tạo `research/zhang_xue/src/zhang_xue/gpu/kernels/energy_kahan_v386.py` với `@wp.func` dùng chung `_kahan_debit_battery_v386`.
  - Thay thế các khối Kahan viết tay trong cả 4 file trên và `radio_energy_v383.py:49-56` bằng lời gọi `_kahan_debit_battery_v386`.
- **Bản vá cụ thể (`energy_kahan_v386.py`):**
```python
from zhang_xue.gpu.state_v67 import HAS_WARP, wp

if HAS_WARP:
    @wp.func
    def _kahan_debit_battery_v386(
        battery: wp.array2d(dtype=wp.float32),
        comp: wp.array2d(dtype=wp.float32),
        radio_alive: wp.array2d(dtype=wp.uint8),
        e: int, u: int, joules: float,
    ) -> float:
        if battery[e, u] <= 0.0:
            battery[e, u] = 0.0
            comp[e, u] = 0.0
            radio_alive[e, u] = wp.uint8(0)
            return 0.0
        debit = wp.max(0.0, joules)
        actual = wp.min(battery[e, u], debit)
        y = -debit - comp[e, u]
        t = battery[e, u] + y
        comp[e, u] = (t - battery[e, u]) - y
        battery[e, u] = wp.max(0.0, t)
        if battery[e, u] <= 0.0:
            battery[e, u] = 0.0
            comp[e, u] = 0.0
            radio_alive[e, u] = wp.uint8(0)
        return actual
```
- **Kiểm soát tác dụng phụ:** Một nguồn sự thật duy nhất (SSOT) cho phép trừ pin Kahan trên toàn bộ mã nguồn GPU/CPU; cắt giảm ~25 dòng trùng lặp trên `mission_v80_shield.py` và `mission_v79_kernels.py`.
- **Regression Test thực chất:**
  - `test_v385_c11_kahan_comp_zero_on_depletion_all_kernels`: Chạy bước cạn pin trên từng kernel (`_move_nominal_force_v284`, `_move_v80_open`, `_move_v79`, `apply_radio_listen_energy_v345`) với giá trị pin không chia hết trong FP32 (ví dụ `100.12345 J` trừ `100.2 J`): xác nhận sau bước `battery == 0.0`, `battery_comp == 0.0`, `radio_alive == 0` trên mọi kernel.

---

### [V385-W4-C12] Kế toán bận RX đa kênh Mode-2 dùng `wp.max(p_ch1, p_ch6, p_ch11)` (ngầm giả định 3 bộ thu song song, phóng đại tới 3×) và caveat lỗi thời trong `train_joint_radio_v345.py:273`
- **Mức độ:** P1 (HIGH) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `NEW_REGRESSION`
- **Nguyên nhân gốc rễ (Root Cause):**
  - `source_overlap_v383.py:99-102`: khi `dims.source_multichannel != 0`, một máy thu phát đơn chỉ có thể điều hưởng 1 kênh (`rx_ch = int(s.dsdv_purge_due[e, rx + 2 * n])` hoặc kênh nhận hoạt động của nút `rx`). Phép `wp.max(p_ch1, wp.max(p_ch6, p_ch11))` cộng `rx_decoded_airtime_us` bất cứ khi nào *một trong 3 kênh trực giao* vượt `cca_th`, phóng đại thời gian RX bận lên tới $3\times$.
  - `train_joint_radio_v345.py:273` vẫn ghi caveat cũ `"RX time counts only successfully decoded PHY frames; failed receives/CCA are charged idle"`, mâu thuẫn với ngữ nghĩa CCA-busy union của V384/V385.
- **Các file & hàm/kernel cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:96-102`.
  - `scripts/gpu/train_joint_radio_v345.py:273`.
- **Bản vá cụ thể:**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
@@ -96,8 +96,13 @@
             if dims.radio_listen_energy != 0 and not rx_txing:
                 # One radio, one busy-listen debit per microsecond; never add
                 # per decoded packet. Covers failed RX and overheard frames.
-                busy_rf_w = (p_ch1 + p_ch6 + p_ch11 if dims.source_multichannel == 0
-                             else wp.max(p_ch1, wp.max(p_ch6, p_ch11)))
+                if dims.source_multichannel == 0:
+                    busy_rf_w = p_ch1 + p_ch6 + p_ch11
+                else:
+                    rx_ch = int(s.dsdv_purge_due[e, rx + 2 * n])
+                    busy_rf_w = (p_ch1 if rx_ch == SOURCE_CH_0
+                                 else (p_ch6 if rx_ch == SOURCE_CH_1 else p_ch11))
                 if busy_rf_w >= cca_th:
                     s.rx_decoded_airtime_us[e,rx] += dt
```
Và cập nhật `train_joint_radio_v345.py:273`: `'caveat': 'Mode-2 RX time is union-merged CCA-busy airtime on the radio\'s tuned channel (covering decoded, failed, and overheard frames); idle applies to non-busy listening. Power values are explicit user inputs; no convergence or CUDA parity claims.'`.
- **Kiểm soát tác dụng phụ:** Giữ nguyên hành vi 100% khi `source_multichannel == 0` (cộng 3 kênh đơn kênh), và sửa đúng vật lý bộ thu đơn khi `source_multichannel != 0`.
- **Regression Test thực chất:**
  - `test_v385_c12_multichannel_rx_busy_only_counts_tuned_channel`: Bật `source_multichannel=1`, đặt nút `rx=0` ở kênh `SOURCE_CH_0`, chỉ phát tín hiệu mạnh trên `SOURCE_CH_1` và `SOURCE_CH_2`: trên V385 cũ `rx_decoded_airtime_us[0, 0] > 0` (FAIL); sau vá `rx_decoded_airtime_us[0, 0] == 0`.

---

### [V385-W4-C13] `enable_accel_energy: false` trên toàn bộ YAML và các kernel lực đẩy GPU bỏ qua năng lượng gia tốc/nghiêng lực đẩy (đánh giá thấp `+94.1%` khi tăng tốc `32 -> 40 m/s`)
- **Mức độ:** P1 (HIGH) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `OPEN_UNFIXED_FROM_V382` (`V382-V4-C22`)
- **Nguyên nhân gốc rễ (Root Cause):**
  - CPU đã có `zeng_propulsion_power_with_accel_w` tại `rotary_energy.py:56-81` (Zeng et al., IEEE TWC 2019, Appendix A Eq. 69), nhưng cả `_move_nominal_force_v284:38-44` lẫn `_move_v80_open:462-469` đều chỉ cài đặt công suất ổn định Eq. (12), bỏ qua số hạng nghiêng lực đẩy $\kappa = \sqrt{1 + (a/g)^2}$ và động năng $\Delta KE / (\eta_{\text{prop}}\Delta t)$.
  - Toàn bộ YAML sản xuất (`production_uavnetsim_a2a_dsdv_v336_alt100_autofov.yaml:51`) vẫn để `enable_accel_energy: false`.
- **Các file & hàm/kernel cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/energy_kahan_v386.py`: thêm `@wp.func def _zeng_propulsion_power_gpu_v386(vx0, vy0, vx1, vy1, dt_s, enable_accel)`.
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py` & `mission_v80_shield.py` & `mission_v80.py`: truyền `int(p.enable_accel_energy)` vào kernel lực đẩy.
  - `research/zhang_xue/configs/production_uavnetsim_a2a_dsdv_v336_alt100_autofov.yaml:51`: bật `enable_accel_energy: true` (và truyền vào `steady_full_step_reserve_j` như ở `V385-W4-C01`).
- **Bản vá cụ thể (`energy_kahan_v386.py`):**
```python
    @wp.func
    def _zeng_propulsion_power_gpu_v386(
        vx0: float, vy0: float, vx1: float, vy1: float, dt_s: float, enable_accel: int,
    ) -> float:
        v0 = wp.sqrt(vx0 * vx0 + vy0 * vy0)
        v1 = wp.sqrt(vx1 * vx1 + vy1 * vy1)
        if enable_accel == 0:
            x = v1 * v1 / (2.0 * 4.03 * 4.03)
            p_blade = 79.86 * (1.0 + 3.0 * v1 * v1 / 14400.0)
            p_ind = 88.63 * wp.sqrt(1.0 / (wp.sqrt(1.0 + x * x) + x))
            p_par = 0.5 * 0.6 * 1.225 * 0.05 * 0.503 * v1 * v1 * v1
            return p_blade + p_ind + p_par
        dt = wp.max(1.0e-6, dt_s)
        v_avg = 0.5 * (v0 + v1)
        ax = (vx1 - vx0) / dt
        ay = (vy1 - vy0) / dt
        a_norm = wp.sqrt(ax * ax + ay * ay)
        kappa = wp.sqrt(1.0 + (a_norm / 9.81) * (a_norm / 9.81))
        x = v_avg * v_avg / (2.0 * 4.03 * 4.03)
        p_blade = 79.86 * (1.0 + 3.0 * v_avg * v_avg / 14400.0)
        p_ind = 88.63 * kappa * wp.sqrt((kappa * kappa) / (wp.sqrt(kappa * kappa + x * x) + x))
        p_par = 0.5 * 0.6 * 1.225 * 0.05 * 0.503 * v_avg * v_avg * v_avg
        delta_ke = wp.max(0.0, 0.5 * 2.0 * (v1 * v1 - v0 * v0))
        p_acc = delta_ke / (0.70 * dt)
        return p_blade + p_ind + p_par + p_acc
```
- **Kiểm soát tác dụng phụ:** Đạt khớp 100% CPU–GPU (`rotary_energy.py:56-81` vs `_zeng_propulsion_power_gpu_v386`) ở sai số `< 1e-4 W`. Vẫn hỗ trợ `enable_accel_energy=False` cho các bài kiểm thử hồi quy legacy.
- **Regression Test thực chất:**
  - `test_v385_c13_gpu_accel_energy_matches_cpu_zeng_eq69`: Cho UAV tăng tốc từ `(32, 0)` lên `(40, 0)` m/s trong `dt_s = 1.0 s` với `enable_accel_energy=True`: kiểm tra năng lượng lực đẩy GPU trừ trên pin khớp `zeng_propulsion_power_with_accel_w([32, 0], [40, 0], 1.0) + 15.0 = 1387.02 J` trong sai số `0.1 J` (V385 cũ chỉ trừ `721.94 J`).

---

### [V385-W4-C17] Các lỗi còn tồn đọng trong Safety Shield V79/V80/V96: gắn cứng `dt=1.0`, biên `[10, 990]`, thiếu `* dt_s` ở `_move_v79:228`, và `_move_v80_open` thoát sớm khi `phys_fail != 0` không hoàn tác radio debit hay đặt `vel = 0`
- **Mức độ:** P1 (HIGH) | **Reachability:** `LEGACY` | **V385_Status:** `INCOMPLETE_V385_FIX` (`V382-V4-C21`)
- **Nguyên nhân gốc rễ (Root Cause):**
  - `mission_v79_kernels.py:66-77,119-125,228`: gắn cứng `dt=1.0` (`nx = x + vx`), biên `[10.0, 990.0]`, và dòng `228` thiếu `* dt_s` trong `(p_blade + p_ind + p_par + 15.0) * dt_s`.
  - `mission_v96_backup.py:103,169-170`: gắn cứng biên `[10.001, 989.999]` và `[10.01, 989.99]` thay vì `margin` và `map_size - margin`.
  - `mission_v80_shield.py:440-443` & `mission_v80.py:304-339`: `debit_actual_radio_v383` chạy *trước* `_move_v80_open`, nên khi `_move_v80_open` phát hiện `phys_fail != 0` và `return` sớm, world bị đánh dấu thất bại nhưng pin đã bị trừ năng lượng radio mà không hoàn tác và `vel` vẫn giữ vận tốc cũ.
- **Các file & hàm/kernel cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:66-77,221-235`: thêm tham số `dt_s`, `map_size`, `margin` cho `_safe_xy_v79`/`_move_v79` và sửa dòng `228` thành `step_j = (_zeng_propulsion_power_gpu_v386(...) + 15.0) * dt_s + pa_dc_w * air_s`.
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v96_backup.py:103,169-170`: thay hằng số biên bằng `margin_sim = margin + 0.001`, `map_size - margin_sim` và `margin + 0.01`, `map_size - margin - 0.01`.
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:302-340` & `mission_v80_shield.py:440-443`: trong `_move_v80_open` khi `phys_fail != 0`, đặt `vel[e, u, 0] = 0.0; vel[e, u, 1] = 0.0` cho mọi `u`, và **di chuyển `debit_actual_radio_v383` xuống chạy với `w["post_step_blocked"]`** (sau khi shield xác nhận không `phys_fail`) hoặc hoàn tác từ snapshot `battery_pre_radio` khi `failed[e] != 0`. Cách sạch nhất về mặt nhân quả: trong chế độ shield (`not p.zhang_reward_no_shield`), chạy `debit_actual_radio_v383` trên `w["post_step_blocked"]` hoặc hoàn tác `battery` + `battery_comp` + `step_radio_energy_j = 0` khi `phys_fail != 0` để không bao giờ rò rỉ pin trên bước bị từ chối.
- **Bản vá cụ thể:**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py
@@ -225,11 +225,9 @@
-            step_j = (p_blade + p_ind + p_par + 15.0) + pa_dc_w * air_s
-            y_k = -step_j - battery_comp[e, u]
-            ...
+            step_j = (_zeng_propulsion_power_gpu_v386(0.0, 0.0, vx, vy, dt_s, 0) + 15.0) * dt_s + pa_dc_w * air_s
+            _kahan_debit_battery_v386(battery, battery_comp, net.radio_alive, e, u, step_j)
```
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py
@@ -440,6 +440,12 @@
         if phys_fail != 0:
             failed[e] = wp.uint8(1)
             intervention[e] = 0.0
+            for u in range(N_UAV):
+                vel[e, u, 0] = 0.0
+                vel[e, u, 1] = 0.0
+                battery[e, u] = battery_pre_radio[e, u]
+                battery_comp[e, u] = comp_pre_radio[e, u]
+                step_radio_energy_j[e, u] = 0.0
             return
```
- **Kiểm soát tác dụng phụ:** Bảo toàn tính nguyên tử (atomicity) của 1 bước trong Safety Shield: khi `phys_fail != 0`, không có năng lượng radio hay vận tốc dư nào bị commit. Giảm LOC của `mission_v79_kernels.py` và `mission_v80_shield.py`.
- **Regression Test thực chất:**
  - `test_v385_c17_v79_dt_scaling_and_v80_phys_fail_atomicity`: (1) Chạy `_move_v79` với `dt_s = 0.5 s` và `v = 0`: kiểm tra năng lượng trừ đúng bằng `0.5 * (79.86 + 88.63 + 15.0) = 91.745 J` (V385 cũ trừ `183.49 J`). (2) Ép `phys_fail = 1` trong `_move_v80_open` sau khi có TX radio: xác nhận `battery == battery_pre_radio`, `step_radio_energy_j == 0.0`, và `vel == 0.0`.

---

## WAVE 2 — P2 MEDIUM FIXES (3 LỖI)

### [V385-W4-C08] `roof_diffraction_v250.py` trả `0.0 dB` khi liên kết nằm trong tòa nhà và dùng khoảng cách 2D ngang thay cho khoảng cách nghiêng 3D (sai số `+4.53 dB` ở $45^\circ$)
- **Mức độ:** P2 (MEDIUM) | **Reachability:** `SHARED_CORE` | **V385_Status:** `OPEN_UNFIXED_FROM_V382` (`V382-V4-C11`)
- **Nguyên nhân gốc rễ (Root Cause):**
  - `roof_diffraction_v250.py:45,55`: điều kiện `0.0 < t < 1.0` loại bỏ cả `t0` lẫn `t1` khi cả TX và RX đều nằm trong hình chiếu 2D của tòa nhà (`t0 <= 0` và `t1 >= 1`), trả về `0.0 dB` (tương đương LOS tự do!).
  - Dòng `30,46-47,57-59`: tham số Fresnel $\nu$ theo ITU-R P.526-16 §4.1 yêu cầu khoảng cách nghiêng 3D $d_{\text{3D}} = \sqrt{dx^2 + dy^2 + dz^2}$ và độ cao vuông góc với tia $h_\perp = (z_{\text{roof}} - z_{\text{ray}}(t)) \cdot \cos\theta$ (với $\cos\theta = d_{2D} / d_{3D}$), dẫn đến:
    $$\nu = h_\perp \sqrt{\frac{2 (d_1 + d_2)}{\lambda d_1 d_2}} = (z_{\text{roof}} - z - t\,dz)\frac{d_{2D}}{d_{3D}}\sqrt{\frac{2}{\lambda\, d_{3D}\, t(1-t)}}$$
    Dùng `dist = hypot(dx, dy)` bỏ sót nhân tử $\cos^{3/2}\theta$ (sai số $+4.53\text{ dB}$ ở $\theta=45^\circ$, $+9.05\text{ dB}$ ở $\theta=60^\circ$).
- **Các file & hàm/kernel cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py:23-91` (`roof_loss_rect_db`, `_roof_edge_v250`, `_roof_loss_rect_v250`).
- **Bản vá cụ thể:**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py
@@ -12,6 +12,7 @@
 
 WAVELENGTH_M = 299_792_458.0 / 2.4e9
+INDOOR_BLOCKAGE_DB = 60.0
@@ -28,10 +29,12 @@
     x,y,z = map(float,p0)
     dx,dy,dz = (float(p1[i])-q for i,q in enumerate((x,y,z)))
-    dist=math.hypot(dx,dy)
-    if dist<=1e-6:
+    d2d=math.hypot(dx,dy)
+    d3d=math.sqrt(dx*dx+dy*dy+dz*dz)
+    if d3d<=1e-6:
         return 0.0
+    cos_theta = d2d / d3d
@@ -41,10 +44,13 @@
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
+            h_perp=(roof-z-t*dz)*cos_theta
+            v=h_perp*math.sqrt(2.0*(d1+d2)/(WAVELENGTH_M*d1*d2))
             out=max(out,knife_edge_db(v))
     return out
```
Áp dụng công thức tương ứng 1-1 cho `_roof_edge_v250` và `_roof_loss_rect_v250` trong Warp để giữ CPU/GPU parity `< 1e-4 dB`.
- **Kiểm soát tác dụng phụ:** Không làm thay đổi kết quả cho liên kết ngang 2D ($\theta = 0 \Rightarrow \cos\theta = 1, d_{3D} = d_{2D}$), sửa chính xác góc ngẩng 3D và chặn liên kết nội thất xuyên bê tông. File `roof_diffraction_v250.py` đạt `~105 LOC`.
- **Regression Test thực chất:**
  - `test_v385_c08_roof_diffraction_indoor_blockage_and_3d_slant`: (1) Đặt cả TX và RX bên trong tòa nhà dưới mái (`z < roof`): xác nhận suy hao bằng `60.0 dB` trên cả Python và Warp (V385 cũ trả `0.0 dB`). (2) Liên kết UAV–GCS góc ngẩng $45^\circ$ chạm mép mái: xác nhận giá trị khớp công thức ITU-R P.526-16 3D và parity CPU/GPU `< 1e-4 dB`.

---

### [V385-W4-C14] Bốn buffer mới của V383/V384 (`battery_pre_motion_v384`, `step_radio_energy_j`, `preflight_retire_v383`, `step_retired_writeoff_j`) không được xóa trong `_reset_with_device_mask`
- **Mức độ:** P2 (MEDIUM) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `NEW_REGRESSION`
- **Nguyên nhân gốc rễ (Root Cause):**
  - `mission_v80.py:150-154` khởi tạo 4 buffer trên thiết bị (cộng thêm `step_flight_energy_j` mới ở `V385-W4-C02`), nhưng `mission_v79.py:241-254` chỉ xóa `zhang_violations`. Khi reset chọn lọc 1 world (`done_wp[e] == 1`), dữ liệu cũ của tập trước (ví dụ `step_retired_writeoff_j = 720.0 J`) vẫn tồn đọng nếu bước đầu của tập mới bị `step_blocked`.
- **Các file & hàm/kernel cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/diagnostic_reset_v383.py`: thêm kernel `clear_v383_energy_buffers_v386` (12 dòng).
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py`: override `_reset_with_device_mask(self, done_wp)` để gọi `clear_v383_energy_buffers_v386` cho tất cả các buffer V383/V384/V386 trước `super()._reset_with_device_mask(done_wp)`.
- **Bản vá cụ thể:**
```python
# research/zhang_xue/src/zhang_xue/gpu/kernels/diagnostic_reset_v383.py
@wp.kernel
def clear_v383_energy_buffers_v386(
    mask: wp.array(dtype=wp.uint8),
    step_radio: wp.array2d(dtype=wp.float32),
    step_flight: wp.array2d(dtype=wp.float32),
    preflight_retire: wp.array2d(dtype=wp.uint8),
    step_writeoff: wp.array2d(dtype=wp.float32),
    bat_pre_motion: wp.array2d(dtype=wp.float32),
    has_pre_motion: int,
):
    e, u = wp.tid()
    if mask[e] != wp.uint8(0):
        step_radio[e, u] = 0.0
        step_flight[e, u] = 0.0
        preflight_retire[e, u] = wp.uint8(0)
        step_writeoff[e, u] = 0.0
        if has_pre_motion != 0:
            bat_pre_motion[e, u] = 0.0
```
- **Kiểm soát tác dụng phụ:** Không ảnh hưởng các world chưa done (`mask[e] == 0`), loại bỏ hoàn toàn rò rỉ dữ liệu liên tập.
- **Regression Test thực chất:**
  - `test_v385_c14_selective_reset_clears_v383_energy_buffers`: Ghi giá trị khác 0 vào cả 5 buffer trên world 0 và world 1, sau đó gọi `_reset_with_device_mask` chỉ cho world 0: xác nhận world 0 trở về `0.0 / 0` hoàn toàn còn world 1 giữ nguyên nguyên vẹn.

---

### [V385-W4-C15] `_zhang_penalty_v284` kiểm tra tòa nhà 2D cao vô hạn (bỏ qua độ cao `z` của UAV) và gắn cứng biên AoI `[0, 1000]`
- **Mức độ:** P2 (MEDIUM) | **Reachability:** `ACTIVE_NEIGHBOR82` | **V385_Status:** `OPEN_UNFIXED_FROM_V382` (`V382-V4-C23`)
- **Nguyên nhân gốc rễ (Root Cause):**
  - `zhang_no_shield_v284.py:77,87-94` và `_extra_swept_penalty_v306:154-180` không kiểm tra cao độ `pos[e, i, 2] < roof_height_m`, nên UAV bay ở `z = 100 m` phía trên mái nhà `75 m` (cấu hình sản xuất `alt100_autofov.yaml`) vẫn bị phạt `-30.0` "đâm tòa nhà".
  - Đồng thời, biên `[0.0, 1000.0]` bị gắn cứng tại `zhang_no_shield_v284.py:77` và `mission_v79_kernels.py:254`.
- **Các file & hàm/kernel cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:53-97,120-182`: truyền thêm `map_size: float` và `roof_height_m: float` (`p.rect_building_height_m` nếu tòa nhà có mái hữu hạn, hoặc `0.0` nếu chế độ cột NFZ vô hạn theo Zhang 2024 thuần túy).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:254`: dùng `map_size` thay cho `1000.0`.
- **Bản vá cụ thể:**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
@@ -75,13 +75,16 @@
             x=pos[e,i,0]
             y=pos[e,i,1]
-            if x<0.0 or x>1000.0 or y<0.0 or y>1000.0:
+            z=pos[e,i,2]
+            if x<0.0 or x>map_size or y<0.0 or y>map_size:
                 outside+=1
                 flags=flags|1
             in_building=int(0)
             for k in range(n_buildings):
+                if roof_height_m > 0.0 and z >= roof_height_m:
+                    continue
                 idx=e*b_stride+k if b_stride>0 else k
```
Áp dụng kiểm tra `if roof_height_m > 0.0 and z >= roof_height_m: continue` tương tự trong `_extra_swept_penalty_v306`.
- **Kiểm soát tác dụng phụ:** Cho phép phân tách rõ giữa NFZ trụ vô hạn (`roof_height_m = 0.0` theo Zhang 2024) và tòa nhà đô thị 3D có chiều cao mái (`roof_height_m = 75.0 m` theo UavNetSim/Xue 2026).
- **Regression Test thực chất:**
  - `test_v385_c15_3d_building_clearance_and_map_size`: Đặt UAV tại tâm tòa nhà hình chữ nhật `(bx, by)` với `roof_height_m = 75.0`: ở `z = 50.0 m` nhận phạt `-30.0`, ở `z = 100.0 m` nhận `0.0` phạt. Kiểm tra thêm `map_size = 500.0` phạt đúng tại `x = 501.0`.

---

## WAVE 3 — P3 LOW / LEGACY FIXES (3 LỖI)

### [V385-W4-C16] `debit_actual_radio_v383` trộn lẫn `pa_dc_w` cache lúc khởi tạo với `net.tx_power_current[e]` động trong phần bù ACK
- **Mức độ:** P3 (LOW) | **Reachability:** `SHARED_CORE` | **V385_Status:** `NEW_REGRESSION`
- **Nguyên nhân gốc rễ (Root Cause):**
  - `radio_energy_v383.py:32,37` tính `joules = pa_dc_w * total_us * 1e-6` dùng `pa_dc_w` cache tĩnh lúc `__init__` (`mission_v79.py:138`), trong khi phần bù ACK dòng `37` lại trừ `net.tx_power_current[e]` động. Nếu `tx_power_w` thay đổi lúc chạy (hoặc gọi kernel trực tiếp), phép trừ hai giá trị không khớp tạo ra `joules < 0` và kích hoạt `net.overflow[e] = 1` giả.
- **Các file & hàm/kernel cần sửa:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:32-38`.
- **Bản vá cụ thể:**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
@@ -29,12 +29,13 @@
     if total_us<0 or hello_us<0 or data_us<0 or ack_us<0:
         net.overflow[e]=wp.uint8(1)
         return
-    joules=pa_dc_w*float(total_us)*1.e-6
+    # Derive PA DC baseline directly from live net.tx_power_current[e] (P_c=0.5W, eta=0.20)
+    # so TX baseline and ACK delta always share the exact same reference power.
+    live_pa_dc_w = 0.5 + wp.max(0.0, net.tx_power_current[e]) * 5.0
+    joules = live_pa_dc_w * float(total_us) * 1.e-6
     if dims.hello_power_control!=0:
         joules+=net.hello_extra_energy_j[e,u]
     if dims.data_power_control!=0:
         joules+=net.data_extra_energy_j[e,u]
     joules+=(ack_tx_w_v383(dims,net.tx_power_current[e])-net.tx_power_current[e])*5.e-6*float(ack_us)
```
- **Kiểm soát tác dụng phụ:** Khớp bit-level khi `tx_power_current[e] == params.tx_power_w` (cả hai đều bằng `0.5 + 5.0 * tx_power_w`), đồng thời triệt tiêu hoàn toàn nguy cơ âm năng lượng khi `tx_power_current` thay đổi động.
- **Regression Test thực chất:**
  - `test_v385_c16_dynamic_tx_power_ack_energy_nonnegative`: Gọi `debit_actual_radio_v383` với `pa_dc_w=1.0`, `net.tx_power_current[0] = 0.5`, `dims.ack_tx_power_w = 0.1`, `total_us = ack_us = 100_000`: xác nhận `joules == (0.5 + 0.1*5.0)*0.1 = 0.10 J > 0` và `net.overflow[0] == 0` (V385 cũ cho `-0.10 J` và set `overflow=1`).

---

### [V385-W4-C18] Các kernel năng lượng legacy chưa sửa lỗi (`hello_power_v337`, `data_power_v343`, `ack_power_v373`, `mission_energy_v252`, `radio_listen_v345`) và lỗi XOR aliasing trong `_v232_unit_counter`
- **Mức độ:** P3 (LOW) | **Reachability:** `LEGACY` | **V385_Status:** `OPEN_UNFIXED_FROM_V382` (`V382-V4-C01/C02/C05/C14`)
- **Nguyên nhân gốc rễ (Root Cause):**
  - `hello_power_v337.py:29-33`, `data_power_v343.py:23-27`, `ack_power_v373.py:34-38` trừ `delta` có thể âm (khi `p < 0.1 W`), nếu gọi độc lập có thể cộng ngược pin vượt `e_max_j` hoặc hồi sinh UAV chết.
  - `mission_energy_v252.py:25-33` xóa pin về `0` mà không ghi `step_retired_writeoff_j`.
  - `random_scene_v230.py:17` (`_v232_unit_counter`) vẫn dùng `wp.uint32(seed_value) ^ world_episode ^ salt`, tạo va chạm đại số `seed=0, e=1 == seed=1, e=0`.
- **Các file & hàm/kernel cần sửa:**
  - `hello_power_v337.py`, `data_power_v343.py`, `ack_power_v373.py`: thêm guard `if battery[e, u] <= 0.0 or net.radio_alive[e, u] == wp.uint8(0): comp[e, u] = 0.0; return`, kẹp `battery` không vượt `e_max_j` (hoặc chặn gọi khi chưa trừ baseline), và đánh dấu docstring `DEPRECATED: use debit_actual_radio_v383`.
  - `mission_energy_v252.py:25-33`: đánh dấu `DEPRECATED: use snapshot_preflight_v383 + commit_retirement_v383` và đặt `net.radio_alive[e, u] = 0` đồng bộ.
  - `random_scene_v230.py:12-21` (`_v232_unit_counter`): chuyển sang gọi trực tiếp `_v240_unit_counter(e, ep, drone, 0, trial, seed_value, axis)` (SplitMix64 64-bit không aliasing).
- **Bản vá cụ thể (`random_scene_v230.py`):**
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/random_scene_v230.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/random_scene_v230.py
@@ -12,13 +12,7 @@
     @wp.func
     def _v232_unit_counter(e: int, ep: int, drone: int, trial: int, seed_value: int, axis: int) -> float:
-        world_episode = wp.uint32(ep + 1) * wp.uint32(8192) + wp.uint32(e)
-        salt = wp.uint32(drone * 4096 + trial) * wp.uint32(2654435761)
-        key = wp.uint32(seed_value) ^ world_episode ^ salt ^ wp.uint32(0x234f5)
-        if axis != 0:
-            key = key ^ wp.uint32(0xC6BC2796)
-        hashed = wp.uint32(_mix_seed_v103(wp.int32(key)))
-        return float(hashed >> wp.uint32(8)) * (1.0 / 16777216.0)
+        return _v240_unit_counter(e, ep, drone, 0, trial, seed_value, axis)
```
- **Kiểm soát tác dụng phụ:** Không ảnh hưởng đường chạy V385 Neighbor82 (vốn đã dùng `debit_actual_radio_v383` và `_v240_unit_counter`), nhưng chặn triệt để hồi sinh pin và aliasing bản đồ trong mọi ablation legacy. Giảm LOC của `random_scene_v230.py`.
- **Regression Test thực chất:**
  - `test_v385_c18_legacy_energy_no_resurrection_and_no_xor_alias`: (1) Gọi `hello_power_v337`/`data_power_v343`/`ack_power_v373` trên UAV `battery=0.0` với `delta < 0`: xác nhận `battery == 0.0` và `comp == 0.0`. (2) Gọi `_v232_unit_counter` tại `(seed=0, e=1)` vs `(seed=1, e=0)`: xác nhận hai chuỗi mẫu hoàn toàn khác nhau.

---

### [V385-W4-C19] Mã bên thứ ba `UavNetSim/energy/energy_model.py` không bao giờ trừ năng lượng bay và `test()` crash `TypeError`
- **Mức độ:** P3 (LOW) | **Reachability:** `LEGACY` | **V385_Status:** `OPEN_UNFIXED_FROM_V382` (`V382-V4-C26`)
- **Nguyên nhân gốc rễ (Root Cause):**
  - `third_party/UavNetSim/energy/energy_model.py:62-75`: `energy_monitor()` ngủ mỗi `0.1 s` nhưng không bao giờ gọi `power_consumption()` hay trừ năng lượng khỏi `self.my_drone.residual_energy`.
  - Dòng `60` vs `82`: `power_consumption(speed)` trả về 1 float `p`, nhưng `test()` tại dòng `82` giải nén 4 phần tử `temp_p, temp_blade, temp_induced, temp_para = self.power_consumption(speed)` $\Rightarrow$ crash `TypeError`.
  - Ngoài ra, dòng `56` dùng phép trừ trực tiếp `sqrt(1 + x^2) - x` dễ mất chữ số ở tốc độ cao (nên dùng nghịch đảo ổn định `1.0 / (math.hypot(1.0, x) + x)`).
- **Các file & hàm/kernel cần sửa:**
  - `third_party/UavNetSim/energy/energy_model.py:52-91`.
- **Bản vá cụ thể:**
```diff
--- a/third_party/UavNetSim/energy/energy_model.py
+++ b/third_party/UavNetSim/energy/energy_model.py
@@ -52,21 +52,28 @@
-    def power_consumption(self, speed):
+    def power_breakdown(self, speed):
+        v = max(0.0, float(speed))
         p0 = (self.delta / 8) * self.rho * self.s * self.a * (self.omega ** 3) * (self.r ** 3)
         pi = (1 + self.k) * (self.w ** 1.5) / (math.sqrt(2 * self.rho * self.a))
-        blade_profile = p0 * (1 + (3 * speed ** 2) / (self.u_tip ** 2))
-        induced = pi * (math.sqrt(1 + speed ** 4 / (4 * self.v0 ** 4)) - speed ** 2 / (2 * self.v0 ** 2)) ** 0.5
-        parasite = 0.5 * self.d0 * self.rho * self.s * self.a * speed ** 3
-
+        blade_profile = p0 * (1 + (3 * v ** 2) / (self.u_tip ** 2))
+        x = (v * v) / (2.0 * self.v0 * self.v0)
+        induced = pi * math.sqrt(1.0 / (math.hypot(1.0, x) + x))
+        parasite = 0.5 * self.d0 * self.rho * self.s * self.a * v ** 3
         p = blade_profile + induced + parasite
-        return p
+        return p, blade_profile, induced, parasite
+
+    def power_consumption(self, speed):
+        return self.power_breakdown(speed)[0]
 
     def energy_monitor(self):
         """Monitoring energy consumption of drone under a certain energy model"""
-
+        dt_s = 0.1
         while True:
             yield self.my_drone.simulator.env.timeout(1 * 1e5)  # report residual energy every 0.1s
+            speed = float(getattr(self.my_drone, "speed", 0.0))
+            self.my_drone.residual_energy = max(0.0, self.my_drone.residual_energy - self.power_consumption(speed) * dt_s)
             if self.my_drone.residual_energy <= config.ENERGY_THRESHOLD:
@@ -80,7 +87,7 @@
         test_speed = [i for i in range(0, 71, 2)]  # speed ranges from 0m/s to 70m/s
         for speed in test_speed:
-            temp_p, temp_blade, temp_induced, temp_para = self.power_consumption(speed)
+            temp_p, temp_blade, temp_induced, temp_para = self.power_breakdown(speed)
             total_power.append(temp_p)
```
- **Kiểm soát tác dụng phụ:** Giữ nguyên kiểu trả về `float` của `power_consumption(speed)` cho mọi caller bên ngoài; `test()` chạy không lỗi; simulator tham chiếu `UavNetSim` tiêu hao pin bay chính xác theo thời gian.
- **Regression Test thực chất:**
  - `test_v385_c19_uavnetsim_energy_monitor_drains_and_breakdown_works`: Chạy `EnergyModel` trong môi trường SimPy thực `1.0 s` (`10` tick `0.1 s`) với `drone.speed = 10.0 m/s`: xác nhận `residual_energy` giảm đúng `1.0 * power_consumption(10.0)` và `power_breakdown(10.0)` trả về đúng 4-tuple khớp tổng `p`.

---

## CHUỖI KIỂM CHỨNG TỔNG THỂ (END-TO-END PHYSICS INVARIANTS)

Sau khi áp dụng lần lượt Wave 0 $\to$ Wave 1 $\to$ Wave 2 $\to$ Wave 3, bộ kiểm thử hồi quy `tests/test_v386_domain_w4_invariants.py` phải xác minh đồng thời 6 bất biến vật lý không thỏa hiệp trên cùng một chạy thực (CPU & CUDA):
1. **Bảo toàn năng lượng tuyệt đối:** $\left|\Delta E_{\text{bat}} - (E_{\text{flight,actual}} + E_{\text{radio,actual}} + E_{\text{retired}})\right| \le 10^{-3}\text{ J}$ trên mọi bước (kể cả khi `preflight=False` và pin chạm `0.0`).
2. **Phân hoạch thời gian Radio Mode-2:** $T_{\text{tx,union}} + T_{\text{listen}} = \Delta t$ và $0 \le T_{\text{rx,busy}} \le T_{\text{listen}}$ ngay cả khi có nhiều ACK sidecar chồng lấp.
3. **Bất biến Kahan & Reset:** `battery == 0.0 => battery_comp == 0.0 and radio_alive == 0`; sau selective reset trên `done_wp`, toàn bộ 5 buffer năng lượng V383/V384/V386 bằng `0` trên world được reset và bất biến trên world còn chạy.
4. **Không Oracle & Không Farm thưởng:** Đội im lặng (`GCS PDR = 0%`) nhận `0.0` thưởng `v288`; mỗi ô chỉ kích hoạt `crossings` tối đa 1 lần/episode.
5. **Va chạm 3D & Swept tuyến tính:** UAV bay trên mái (`z >= roof_height_m`) không bị phạt tòa nhà; va chạm với xác UAV chết luôn bị phạt; cụm $k$ UAV cắt nhau giữa bước chỉ bị phạt đúng $k$ (tuyến tính theo Zhang Eq. 31).
6. **Tuân thủ `<= 500 LOC`:** Kiểm tra tự động `wc -l` trên mọi file được chỉnh sửa thuộc `research/zhang_xue/` và `scripts/gpu/` đảm bảo không có file nào vượt quá 500 dòng.
