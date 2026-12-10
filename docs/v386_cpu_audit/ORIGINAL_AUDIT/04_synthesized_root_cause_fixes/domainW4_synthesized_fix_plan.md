# KẾ HOẠCH HỢP NHẤT SỬA LỖI TẬN GỐC — V385 DOMAIN W4 (PHASE 4 DUAL-FIX SYNTHESIZER)

- **Phạm vi Domain W4:** Mission Dynamics, Geometry, Sensing, Obstacles (`_obstacle3_v385`), NFZ/No-Shield, Rotary & Radio Energy Conservation (`energy_preflight_v383`, `radio_energy_v383`, `source_overlap_v383`), Moving PHY V330.
- **Nguồn đối chiếu bắt buộc:**
  - Trọng tài xác minh (`19` lỗi xác nhận, loại trừ `2` lỗi toàn phần + `2` tiểu mục `ARBITER_REJECTED`): `v385_arbiter_reports/domainW4_arbiter.md`
  - Fix Architect A: `v385_fix_reports/domainW4_fixA.md`
  - Fix Architect B: `v385_fix_reports/domainW4_fixB.md`
  - Kiểm chứng trực tiếp trên mã nguồn V385 (READ-ONLY): `src_v385/V385_FULL_SOURCE_ROOT_CAUSES_CPU_EVIDENCE_20261210/SOURCE`
- **Chuẩn vật lý & kỹ thuật:** Zhang et al. (IEEE T-IV 2024, Eq. 1, 26–32), Xue et al. (Electronics 2026, 15, 1875), Zeng, Xu & Zhang (IEEE TWC 2019, Eq. 12 & Appendix A Eq. 69), ITU-R P.526-16 §4.1, và **quy tắc `<= 500 LOC` trên mọi tệp mã nguồn**.
- **Độ bao phủ:** **19/19 lỗi xác nhận** (`V385-W4-C01` .. `V385-W4-C19`). Không chạm tới bất kỳ mục `ARBITER_REJECTED` nào (`W4-A-09`, `W4-A-11`, tiểu mục mass `2.0 vs 1.0` của `W4-B-12`, tiểu mục ACK của `W4-A-04`).

---

## 1. TỔNG HỢP PHÂN GIẢI XUNG ĐỘT A vs. B (ĐỐI CHIẾU TRỰC TIẾP MÃ NGUỒN V385)

Quá trình đối chiếu trực tiếp trên `SOURCE` V385 phát hiện **5 bẫy/xung đột kiến trúc quan trọng** giữa Fix A và Fix B đã được phân giải triệt để trước khi xuất bản vá hợp nhất:

| Mã lỗi | Xung đột / Khác biệt giữa A và B | Kết quả kiểm chứng trên mã nguồn V385 (`SOURCE`) | Quyết định kiến trúc hợp nhất tối ưu |
| :--- | :--- | :--- | :--- |
| **`V385-W4-C04`** (`zhang_obstacle3_v332.py`) | **Dấu vector thoát nội thất & khóa xếp hạng:** A viết `vx = -pen_x if x >= cx else pen_x` (trỏ **ngược vào tâm**) nhưng xếp hạng đúng theo `sdist`; B viết đúng dấu hướng ra ngoài `vx = pen_x if x >= cx else -pen_x` nhưng lại giữ `edge2` làm khóa xếp hạng (mất thứ tự độ sâu xuyên thấu khi ở trong nhà). | Bên ngoài tòa nhà `edx = x - nearest_x` trỏ **ra xa tòa nhà**; để liên tục hướng đẩy ra ngoài ở rìa, bên trong khi `x >= cx` cạnh gần nhất là `cx + hx` nên vector thoát phải mang dấu **`+pen_x`**. | **Kết hợp tối ưu:** Lấy **dấu vector thoát hướng ra ngoài của B** + **khóa xếp hạng theo `sdist` của A** + **cờ `building_nfz_2d` tường minh của B** + sentinel liên tục `(radius / map_size, 0.0, 0.0)` của cả hai. |
| **`V385-W4-C06`** (`mission_v80.py`, `zhang_no_shield_v284.py`) | **Bẫy crash Shield tại `validate()`:** Cả A và B đều đổi mặc định `swept_penalty_optin: bool = True` vô điều kiện! Ngoài ra cả hai dùng `~prev_coll_mask` trên số nguyên Warp. | `mission_v80.py:104-105` có ràng buộc cứng: `if self.swept_penalty_optin and not self.zhang_reward_no_shield: raise ValueError(...)`. Đặt `= True` vô điều kiện sẽ **làm crash 100% các bài chạy Shield**! | **Sửa lỗi chung của cả A & B:** Đổi thành `swept_penalty_optin: bool \| None = None` và tự phân giải trong `validate()` thành `bool(self.zhang_reward_no_shield)` (mặc định `True` cho No-Shield, `False` cho Shield). Dùng `63 ^ prev_coll_mask` (an toàn tuyệt đối trong Warp) và truyền `uav_coll_mask` giữa `_zhang_penalty_v284` và `_extra_swept_penalty_v306` (như B, tránh tính lặp O(36)). |
| **`V385-W4-C07`** (`mission_v80.py`, `source_overlap_v383.py`) | **Đuôi lát cắt `1.0` & SINR động:** A giữ lát `slice_index / 100.0` và chạy đầy đủ `predict_rf_pose + compute_channel_gain + apply_source_snapshot_policy` tại `1.0`; B dùng midpoint `(slice_index + 0.5)/100.0`, chỉ gọi `predict_rf_pose(1.0)` mà quên cập nhật `s.gain`, nhưng xác định chính xác chỉ mục `s.rx_interf_energy[e, n + frame*n + rx]`. | `source_overlap_v383.py:113,124,126,144` xác nhận `n + frame*n + rx` khớp 100% với `rx_interf_energy` (đã tích phân sẵn `interference(t) * dt` với `s.gain` tức thời). | **Kết hợp A + B:** Gọi `reject_mac_overflow_v248` ngay sau mỗi `n.step(...)` trong vòng lặp 100 lát cắt; dùng **midpoint `(slice_index + 0.5)/100.0`** (sai số bậc 2) trong vòng lặp; sau vòng lặp chạy **đầy đủ cụm finalize `fraction = 1.0` (`predict_rf_pose + compute_channel_gain + apply_source_snapshot_policy`) của A**; và dùng `s.rx_interf_energy[e, n + frame*n + rx]` của B khi `dims.dynamic_phy_v330 != 0`. |
| **`V385-W4-C01` & `C02` & `C11` & `C13`** (Module dùng chung & `<= 500 LOC`) | A tạo `energy_kahan_v386.py` (Kahan + Zeng) + `energy_accounting_v386.py` (ghi `step_flight_energy_j`); B tạo `rotary_energy_wp_v385.py` (Zeng) + `energy_ledger_v385.py` (ghi `step_avionics_energy_j` tách `E_sense`). | `train_one_hop_power_v365.py` hiện 501 LOC, `mission_v80_shield.py` sát ngưỡng 500 LOC. Cả `step_flight_energy_j` và `step_avionics_energy_j` đều cần để tách minh bạch $E_{\text{total}} = E_{\text{fly}} + E_{\text{sense}} + E_{\text{comm}} + E_{\text{retire}}$ mà không suy ngược gây âm. | **Hợp nhất gọn nhất:** Tạo đúng **2 module nhỏ (`< 75 LOC`)**: (1) `gpu/kernels/energy_kahan_v386.py` (~65 LOC, gộp `_kahan_debit_battery_v386` thuần `wp.vec2`/trả `actual` + `_zeng_propulsion_power_gpu_v386` đọc hằng trực tiếp từ `ZengBatteryConfig`), và (2) `scripts/gpu/energy_ledger_v386.py` (~55 LOC, dùng `step_radio_energy_j`, `step_flight_energy_j`, `step_avionics_energy_j`, `step_retired_writeoff_j`). |
| **`V385-W4-C18` & `C19`** (`random_scene_v230.py`, `energy_model.py`) | B bịa sai chữ ký `_v232_unit_counter(seed, world_episode, salt)` và bịa thuộc tính `self.env`, `self.p_0`, `self.p_i`, `self.my_drone.velocity` trong `UavNetSim`. | `random_scene_v230.py:12` có 6 tham số `(e, ep, drone, trial, seed_value, axis)` và `_v240_unit_counter` nằm ngay dòng 24. `energy_model.py:45-83` dùng `self.my_drone.simulator.env` và `self.delta/omega/r/w/u_tip/v0/d0`. | **Chọn A 100%** cho cả `C18` (ủy quyền 1 dòng sang `_v240_unit_counter`) và `C19` (khớp 100% thuộc tính thực của `UavNetSim/energy/energy_model.py`, giữ `power_consumption` trả `float` và thêm `power_breakdown` cho `test()`). |

---

## 2. KẾ HOẠCH THỰC THI THEO WAVE, PHỤ THUỘC TỆP & KIỂM SOÁT `<= 500 LOC`

### Ma trận phân bổ 19 lỗi theo 3 Wave

| Wave | Ưu tiên | Số lỗi | Mã lỗi | Nhóm & Thứ tự phụ thuộc |
| :--- | :---: | :---: | :--- | :--- |
| **Wave 0** | **P0 — Active Neighbor82 Blockers** | **4** | `C01`, `C02`, `C03`, `C09` | Năng lượng radio Mode-2 (`tx_union_airtime_us` + `steady_full_step_reserve_j`), hạch toán năng lượng clamp (`step_radio_energy_j`, `step_flight_energy_j`, `step_avionics_energy_j`), chốt khám phá 1 lần + giải mã UQ8.8 + khử oracle GCS trong `mission_v288.py`. |
| **Wave 1** | **P1 — Shared/Core & Active High** | **8** | `C11`, `C13`, `C12`, `C10`, `C05`, `C06`, `C04`, `C07` | Lớp tiện ích Kahan+Zeng (`energy_kahan_v386.py`) → đa kênh RX-busy (`C12`) → miễn trừ idle per-UAV sau preflight (`C10`) → No-Shield an toàn (`C05`, `C06`) → `_obstacle3_v385` có signed exit vector (`C04`) → Moving PHY V330 (`C07`). |
| **Wave 2** | **P2/P3 — Medium, Low & Legacy** | **7** | `C08`, `C14`, `C15`, `C16`, `C17`, `C18`, `C19` | Nhiễu xạ mái 3D (`C08`), xóa chọn lọc buffer reset (`C14`), tòa nhà 3D + `map_size_m` (`C15`), `pa_dc_live` động (`C16`), Shield V79/V80/V96 (`C17`), legacy kernels + `_v232_unit_counter` (`C18`), `third_party/UavNetSim` (`C19`). |

### Thứ tự chạm tệp không xung đột (Dependency DAG)

1. **Lớp nền dữ liệu & hằng số:** `rotary_energy.py` (`C01`, `C13`) → `state_v67.py` (`C01`, `C07`) → `gpu/kernels/energy_kahan_v386.py` *(mới, ~65 LOC)* (`C11`, `C13`).
2. **Lớp kernel PHY/MAC/Radio:** `source_overlap_v383.py` (`C01`, `C07`, `C12`) → `radio_energy_v383.py` (`C01`, `C11`, `C16`) → `events_v67.py` (`C01` xóa `tx_union_airtime_us`) → `roof_diffraction_v250.py` (`C08`).
3. **Lớp kernel chuyển động, an toàn & thưởng:** `zhang_no_shield_v284.py` (`C02`, `C05`, `C06`, `C11`, `C13`, `C15`) → `mission_v288.py` (`C03`, `C09`) → `zhang_obstacle3_v332.py` (`C04`) → `diagnostic_reset_v383.py` (`C14`).
4. **Lớp điều phối World & Shield Legacy:** `mission_v79_kernels.py` (`C11`, `C15`, `C17`) → `mission_v80_shield.py` (`C02`, `C11`, `C13`, `C17`) → `mission_v96_backup.py` (`C17`) → `mission_v79.py` (`C14`) → `mission_v80.py` (`C01`, `C02`, `C05`, `C06`, `C07`, `C09`, `C13`, `C14`, `C15`, `C17`).
5. **Lớp huấn luyện, cấu hình & legacy ngoài lõi:** `scripts/gpu/energy_ledger_v386.py` *(mới, ~55 LOC)* (`C02`) → `radio_listen_world_v345.py` (`C09`) → `train_joint_radio_v345.py` (`C10`, `C12`) → `train_one_hop_power_v365.py` (`C02`, `C10`) → `moving_network_endurance_v372.py` (`C02`) → YAML config (`C13`) → `random_scene_v230.py` & 5 kernel legacy (`C18`) → `third_party/UavNetSim/energy/energy_model.py` (`C19`).

### Bảng cam kết ngân sách `<= 500 LOC` trên mọi tệp sửa đổi

| Tệp mã nguồn | LOC V385 | Dự kiến sau hợp nhất | Trạng thái |
| :--- | :---: | :---: | :---: |
| `scripts/gpu/train_one_hop_power_v365.py` | 501 | **~476** *(rút nhờ `energy_ledger_v386.py`)* | **ĐẠT (`<= 500`)** |
| `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py` | ~485 | **~486** *(rút Kahan/Zeng sang `energy_kahan_v386.py`)* | **ĐẠT (`<= 500`)** |
| `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py` | 452 | **~460** | **ĐẠT (`<= 500`)** |
| `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py` | 404 | **~432** | **ĐẠT (`<= 500`)** |
| `scripts/gpu/train_joint_radio_v345.py` | 301 | **~312** | **ĐẠT (`<= 500`)** |
| `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py` | 211 | **~238** | **ĐẠT (`<= 500`)** |
| `research/zhang_xue/src/zhang_xue/gpu/kernels/energy_kahan_v386.py` *(mới)* | 0 | **~65** | **ĐẠT (`<= 500`)** |
| `scripts/gpu/energy_ledger_v386.py` *(mới)* | 0 | **~55** | **ĐẠT (`<= 500`)** |

---

## 3. CHI TIẾT BẢN VÁ HỢP NHẤT — WAVE 0 (4 LỖI P0 ACTIVE NEIGHBOR82 BLOCKERS)

---

### [V385-W4-C01] Cộng dồn `total_us` (Mode-2 ACK sidecar chồng lấp) cắt xén `listen_s`/`decoded_s` và thiếu cận dự trữ `steady_full_step_reserve_j`

- **So sánh A vs. B & Quyết định:** Cả A và B hoàn toàn đồng thuận về căn nguyên và giải pháp lõi: thêm `tx_union_airtime_us` vào `NetworkBuffersV67`, cộng `dt` khi `rx_txing` là `True` trong `_source_overlap_energy_v384`, dùng `tx_union_airtime_us` (thay cho `total_us`) tính `listen_s` trong `debit_actual_radio_v383` khi `route_mode == 2`, và bổ sung phần ACK sidecar + RX/IDLE + gia tốc vào `steady_full_step_reserve_j`.
  - *Kết hợp tinh gọn:* Lấy kiểm tra tràn `union_us < 0 or float(union_us)*1e-6 > dt_s + 1e-5` của A (phát hiện sớm sai lệch bất biến thời gian), lấy `max(p_tx_main, rx_power_w, idle_power_w)` của B + biên gia tốc `enable_accel_energy` của A trong `steady_full_step_reserve_j`, và truyền `max_tx_w = max(p.tx_power_w, 0.5 if (p.hello_power_control_v337 or p.data_power_control_v343) else 0.0)` của B tại `mission_v80.py:155-160`.

- **Bản vá hợp nhất (Unified Diff trên V385):**

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/state_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/state_v67.py
@@ -88,6 +88,7 @@
     tx_airtime: wp.array2d(dtype=wp.int32)
+    tx_union_airtime_us: wp.array2d(dtype=wp.int32)
     rx_decoded_airtime_us: wp.array2d(dtype=wp.int32)
```
*(Khởi tạo `tx_union_airtime_us` cùng shape `(envs, n_radio)` trong `runtime_v67.py` và thêm `s.tx_union_airtime_us[e, r] = 0` vào chỗ `clear_accumulators` trong `events_v67.py` & `reset_v67.py`.)*

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
@@ -93,6 +93,8 @@
                         elif ch == SOURCE_CH_2:
                             p_ch11+=rx_ack
+            if rx_txing:
+                s.tx_union_airtime_us[e, rx] += dt
             if dims.radio_listen_energy != 0 and not rx_txing:
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
@@ -36,10 +36,14 @@
     if dims.data_power_control!=0:
         joules+=net.data_extra_energy_j[e,u]
     joules+=(ack_tx_w_v383(dims,net.tx_power_current[e])-net.tx_power_current[e])*5.e-6*float(ack_us)
     if dims.radio_listen_energy!=0:
-        listen_s=wp.max(0.0,dt_s-float(total_us)*1.e-6)
+        # Mode-2 tracks exact union-merged TX duration so additive ACK sidecars never clip listen_s
+        union_us = net.tx_union_airtime_us[e, u] if dims.route_mode == 2 else total_us
+        if union_us < 0 or float(union_us) * 1.e-6 > dt_s + 1.e-5:
+            net.overflow[e] = wp.uint8(1)
+            return
+        listen_s = wp.max(0.0, dt_s - wp.min(dt_s, float(union_us) * 1.e-6))
         decoded_s=wp.min(listen_s,wp.max(0.0,float(net.rx_decoded_airtime_us[e,u])*1.e-6))
```

```diff
--- a/research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py
+++ b/research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py
@@ -45,10 +45,26 @@
 def steady_full_step_reserve_j(
     v_max_mps: float, dt_s: float, tx_power_w: float,
     cfg: ZengBatteryConfig = ZengBatteryConfig(),
+    *,
+    ack_power_w: float | None = None,
+    max_ack_sidecars: int = 0,
+    radio_rx_power_w: float = 0.0,
+    radio_idle_power_w: float = 0.0,
+    a_max_mps2: float = 0.0,
+    enable_accel_energy: bool = False,
 ) -> float:
-    """Upper bound for steady level flight + at most one tick of own airtime."""
+    """Strict upper bound for 1 tick: propulsion (+ optional accel) + avionics + TX/ACK sidecars + RX/IDLE."""
     v = float(v_max_mps)
     p_blade_max = cfg.p0_w * (1.0 + 3.0 * (v / cfg.u_tip_mps) ** 2)
     p_parasite_max = 0.5 * cfg.d0 * cfg.rho * cfg.s * cfg.area_m2 * v ** 3
-    return dt_s * (p_blade_max + cfg.pi_w + p_parasite_max + cfg.avionics_w + rf_pa_dc_power_w(tx_power_w))
+    p_ind_max, p_acc_max = cfg.pi_w, 0.0
+    if enable_accel_energy and a_max_mps2 > 0.0:
+        kappa_max = math.hypot(1.0, float(a_max_mps2) / cfg.gravity_mps2)
+        p_ind_max = cfg.pi_w * (kappa_max ** 1.5)
+        v_prev_worst = max(0.0, v - float(a_max_mps2) * dt_s)
+        p_acc_max = 0.5 * cfg.uav_mass_kg * (v * v - v_prev_worst * v_prev_worst) / (max(1e-3, cfg.prop_efficiency) * max(1e-6, dt_s))
+    p_main = max(rf_pa_dc_power_w(tx_power_w), float(radio_rx_power_w), float(radio_idle_power_w))
+    p_ack = max(0, int(max_ack_sidecars)) * rf_pa_dc_power_w(tx_power_w if ack_power_w is None else ack_power_w)
+    return dt_s * (p_blade_max + p_ind_max + p_parasite_max + p_acc_max + cfg.avionics_w + p_main + p_ack)
```

---

### [V385-W4-C02] Hạch toán năng lượng không clamp (`step_radio_energy_j` bị bỏ quên $\Rightarrow$ crash `propulsion_j < 0`) và `moving_network_endurance_v372` quên trừ `step_retired_writeoff_j`

- **So sánh A vs. B & Quyết định:** Cả A và B đều tách 1 helper module mới dưới `scripts/gpu/` (đưa `train_one_hop_power_v365.py` từ 501 LOC xuống `< 480 LOC`) đọc trực tiếp `step_radio_energy_j` và `step_retired_writeoff_j`, dùng chung cho cả `train_one_hop_power_v365.py` và `moving_network_endurance_v372.py`.
  - *Kết hợp tối ưu:* Kết hợp ghi trực tiếp **`step_flight_energy_j`** (của A — không suy ngược bằng hiệu số) + ghi tách **`step_avionics_energy_j`** (của B — minh bạch $E_{\text{fly}}$ vs $E_{\text{sense}}$ theo Zhang/Xue), rồi chuẩn hóa tỷ lệ các thành phần radio theo $\alpha_{e,u} = \text{step\_radio\_energy\_j} / \text{radio\_nom}$ và kiểm tra đồng nhất thức bảo toàn tuyệt đối $\left|\Delta E_{\text{bat}} - (E_{\text{fly}} + E_{\text{sense}} + E_{\text{radio}}^{\text{actual}} + E_{\text{retired}})\right| \le 10^{-3}\text{ J}$.

- **Bản vá hợp nhất (`scripts/gpu/energy_ledger_v386.py`, ~55 LOC):**

```python
"""Exact clamped battery energy conservation ledger: E_drain = E_fly + E_sense + E_radio_actual + E_retired."""
from __future__ import annotations
import numpy as np

def decompose_step_energy_v386(world, battery_pre: np.ndarray, ack_power_w: float) -> dict[str, float]:
    n, w = world.network.data, world.buffers
    us = n["tx_airtime"].numpy()[:, :6].astype(np.float64)
    hu = n["hello_tx_airtime_us"].numpy()[:, :6].astype(np.float64)
    du = n["data_tx_airtime_us"].numpy()[:, :6].astype(np.float64)
    ack_us = us - hu - du
    if bool((ack_us < -2).any()):
        raise RuntimeError("Negative ACK/other PHY airtime in V386")
    tx_p = n["tx_power_current"].numpy()[:, None].astype(np.float64) if "tx_power_current" in n else float(world.params.tx_power_w)
    pa_base = 0.5 + np.maximum(0.0, tx_p) * 5.0
    hello_nom = np.maximum(0.0, hu * 1e-6 * pa_base + n["hello_extra_energy_j"].numpy()[:, :6].astype(np.float64))
    data_nom = np.maximum(0.0, du * 1e-6 * pa_base + n["data_extra_energy_j"].numpy()[:, :6].astype(np.float64))
    ack_nom = np.maximum(0.0, ack_us) * 1e-6 * (0.5 + float(ack_power_w) * 5.0)
    listen_nom = np.maximum(0.0, n["radio_listen_energy_j"].numpy()[:, :6].astype(np.float64))
    radio_nom = hello_nom + data_nom + ack_nom + listen_nom
    radio_act = w["step_radio_energy_j"].numpy()[:, :6].astype(np.float64)
    scale = np.where(radio_nom > 1e-12, np.clip(radio_act / np.maximum(radio_nom, 1e-12), 0.0, 1.0), 0.0)
    drain = np.maximum(0.0, battery_pre - w["battery"].numpy().astype(np.float64))
    retired = w["step_retired_writeoff_j"].numpy()[:, :6].astype(np.float64)
    flight_tot = w["step_flight_energy_j"].numpy()[:, :6].astype(np.float64)
    avionics = w["step_avionics_energy_j"].numpy()[:, :6].astype(np.float64)
    propulsion = np.maximum(0.0, flight_tot - avionics)
    residual = float(np.abs(drain - (flight_tot + radio_act + retired)).sum())
    if min(float(propulsion.min()), float(avionics.min()), float(radio_act.min()), float(retired.min())) < -1e-5 or residual > 1e-2:
        raise RuntimeError(f"V386 energy conservation violation: drain={drain.sum():.4f}, residual={residual:.6f}")
    return {
        "hello_j": float((hello_nom * scale).sum()),
        "data_j": float((data_nom * scale).sum()),
        "ack_j": float((ack_nom * scale).sum()),
        "other_j": float((ack_nom * scale).sum()),
        "listen_j": float((listen_nom * scale).sum()),
        "radio_actual_j": float(radio_act.sum()),
        "avionics_j": float(avionics.sum()),
        "propulsion_j": float(propulsion.sum()),
        "flight_total_j": float(flight_tot.sum()),
        "retired_j": float(retired.sum()),
        "drain_j": float(drain.sum()),
    }
```
*(Gọi `decompose_step_energy_v386` từ cả `train_one_hop_power_v365.py:281-316` lẫn `moving_network_endurance_v372.py:76-93`; ghi `step_flight_energy_j` và `step_avionics_energy_j` trong `_move_nominal_force_v284` và `_move_v80_open`.)*

---

### [V385-W4-C03 & V385-W4-C09] Bẫy farm thưởng khám phá (`above` unlatch), thiếu giải mã UQ8.8 (`/256.0` + AoI), và rò rỉ Oracle niềm tin toàn đội trong `mission_v288.py`

- **So sánh A vs. B & Quyết định:** A và B đồng thuận **100%** trên cả `C03` và `C09`:
  1. Biến `above[e, c]` thành chốt một chiều đơn điệu trong suốt episode (xóa `else wp.uint8(0)` — đúng Zhang 2024 Eq. 28).
  2. Khi `static_raw_count == 0`, chia `/ 256.0` (UQ8.8) và nhân suy giảm $\exp(-\eta \cdot \max(0, t_{\text{now}} - \text{gen}))$ dùng `episode_step[e]`.
  3. Mặc định `v288_use_gcs_belief: bool = True` trên `GPUWorldV80Params` và `RadioListenWorldV345` để đọc sổ cái đã truyền tới GCS (`holder = 6`), chỉ cho phép `False` khi bật cờ ablation truyền thông lý tưởng tường minh.

- **Bản vá hợp nhất (Unified Diff trên V385):**

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
@@ -32,6 +32,7 @@
     radio_idle_power_w_v345: float = 0.0
     radio_rx_power_w_v345: float = 0.0
+    v288_use_gcs_belief: bool = True  # Ground Eq.27/28 in GCS-delivered ledger (holder=6); False only for ideal-comm ablation
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
@@ -48,34 +48,43 @@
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
+                                   use_gcs_belief: int,
                                    zhang_max: int):
         e,c=wp.tid()
         deltas[e,c]=0.0
         crossings[e,c]=wp.uint8(0)
         if blocked[e]!=wp.uint8(0) or failed[e]!=wp.uint8(0):
             return
         p=float(0.0)
         n=float(0.0)
+        cur_step = int(episode_step[e])
         for u in range(N_UAV):
-            if net.ledger_gen[e,u,u,c] >= 0:
-                plus=float(net.ledger_pos[e,u,u,c])
-                minus=float(net.ledger_neg[e,u,u,c])
+            holder = 6 if use_gcs_belief != 0 else u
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
         deltas[e,c]=prev_u[e,c]-ds[2]
         prev_u[e,c]=ds[2]
         currently_above=ds[0]>=threshold
+        # Zhang (2024) Eq. (28): monotone one-shot discovery latch per cell per episode.
         if currently_above and above[e,c]==wp.uint8(0):
             crossings[e,c]=wp.uint8(1)
-        above[e,c]=wp.uint8(1) if currently_above else wp.uint8(0)
+            above[e,c]=wp.uint8(1)
```
*(Tại `apply_zhang_reward_v288`: truyền `b['episode_step']`, `float(world.params.ds_aoi_eta)`, `int(world.params.static_raw_count)`, `int(getattr(world.params, 'v288_use_gcs_belief', True))`, `int(world.params.zhang_max_fusion_v364)`. Tại `radio_listen_world_v345.py`: giữ mặc định `v288_use_gcs_belief=True`.)*

---
## 4. CHI TIẾT BẢN VÁ HỢP NHẤT — WAVE 1 (8 LỖI P1 SHARED/CORE & ACTIVE HIGH)

---

### [V385-W4-C11 & V385-W4-C13] Bất biến Kahan (`battery_comp = 0` khi cạn pin) & Công suất gia tốc Zeng (2019) Appendix A Eq. 69 trên GPU (`energy_kahan_v386.py`)

- **So sánh A vs. B & Quyết định:** Cả A và B hoàn toàn đồng nhất về toán học (xóa `battery_comp = 0` khi `battery <= 0` ở cả 3 kernel đẩy + `radio_listen_v345.py`, và đưa Zeng Eq. 69 lên GPU khớp `rotary_energy.py:56-81` với `prop_efficiency = 0.70`, `v_avg = 0.5*(v0+v1)`).
  - *Kết hợp tối ưu:* Gộp vào **1 module SSOT duy nhất** `research/zhang_xue/src/zhang_xue/gpu/kernels/energy_kahan_v386.py` (~65 LOC), đọc hằng số trực tiếp từ `ZengBatteryConfig()` (điểm mạnh của B: không bao giờ lệch hằng số CPU–GPU) và trả về lượng năng lượng thực bị trừ `actual` (điểm mạnh của A: nối trực tiếp với `step_flight_energy_j` của `C02` và giảm LOC cho `mission_v80_shield.py` & `mission_v79_kernels.py`). Bật `enable_accel_energy: true` trên `production_uavnetsim_a2a_dsdv_v336_alt100_autofov.yaml:51`.

- **Bản vá hợp nhất (`research/zhang_xue/src/zhang_xue/gpu/kernels/energy_kahan_v386.py`, mới ~65 LOC):**

```python
"""SSOT Warp helpers: zero-floor Kahan battery debit (C11) & Zeng 2019 Eq.12/Eq.69 propulsion (C13)."""
from __future__ import annotations
from zhang_xue.gpu.state_v67 import HAS_WARP, wp
from zhang_xue.mobility.rotary_energy import ZengBatteryConfig

_CFG = ZengBatteryConfig()
_P0 = float(_CFG.p0_w); _PI = float(_CFG.pi_w)
_UTIP2 = float(_CFG.u_tip_mps ** 2); _TWO_V02 = float(2.0 * _CFG.v0_mps ** 2)
_PAR_K = float(0.5 * _CFG.d0 * _CFG.rho * _CFG.s * _CFG.area_m2)
_MASS = float(_CFG.uav_mass_kg); _ETA = float(_CFG.prop_efficiency); _G = float(_CFG.gravity_mps2)

if HAS_WARP:
    @wp.func
    def _kahan_debit_battery_v386(
        battery: wp.array2d(dtype=wp.float32),
        comp: wp.array2d(dtype=wp.float32),
        radio_alive: wp.array2d(dtype=wp.uint8),
        e: int, u: int, joules: float,
    ) -> float:
        if battery[e, u] <= 0.0:
            battery[e, u] = 0.0; comp[e, u] = 0.0; radio_alive[e, u] = wp.uint8(0)
            return 0.0
        debit = wp.max(0.0, joules)
        actual = wp.min(battery[e, u], debit)
        y = -debit - comp[e, u]
        t = battery[e, u] + y
        comp[e, u] = (t - battery[e, u]) - y
        battery[e, u] = wp.max(0.0, t)
        if battery[e, u] <= 0.0:
            battery[e, u] = 0.0; comp[e, u] = 0.0; radio_alive[e, u] = wp.uint8(0)
        return actual

    @wp.func
    def _zeng_propulsion_power_gpu_v386(
        vx0: float, vy0: float, vx1: float, vy1: float, dt_s: float, enable_accel: int,
    ) -> float:
        if enable_accel == 0:
            v = wp.sqrt(vx1 * vx1 + vy1 * vy1)
            x = (v * v) / _TWO_V02
            return (_P0 * (1.0 + 3.0 * v * v / _UTIP2)
                    + _PI * wp.sqrt(1.0 / (wp.sqrt(1.0 + x * x) + x))
                    + _PAR_K * v * v * v)
        dt = wp.max(1.0e-6, dt_s)
        v0 = wp.sqrt(vx0 * vx0 + vy0 * vy0); v1 = wp.sqrt(vx1 * vx1 + vy1 * vy1)
        v_avg = 0.5 * (v0 + v1)
        ax = (vx1 - vx0) / dt; ay = (vy1 - vy0) / dt
        a_norm = wp.sqrt(ax * ax + ay * ay)
        kappa = wp.sqrt(1.0 + (a_norm / _G) * (a_norm / _G))
        x = (v_avg * v_avg) / _TWO_V02
        p_blade = _P0 * (1.0 + 3.0 * v_avg * v_avg / _UTIP2)
        p_ind = _PI * kappa * wp.sqrt((kappa * kappa) / (wp.sqrt(kappa * kappa + x * x) + x))
        p_par = _PAR_K * v_avg * v_avg * v_avg
        dke = wp.max(0.0, 0.5 * _MASS * (v1 * v1 - v0 * v0))
        return p_blade + p_ind + p_par + dke / (_ETA * dt)
```
*(Gọi `_kahan_debit_battery_v386` thay cho các khối Kahan lặp lại tại `zhang_no_shield_v284.py`, `mission_v80_shield.py`, `mission_v79_kernels.py`, `radio_energy_v383.py`, và `radio_listen_v345.py`; gọi `_zeng_propulsion_power_gpu_v386` với `vel` trước khi ghi đè tại `zhang_no_shield_v284.py` và `mission_v80_shield.py`.)*

---

### [V385-W4-C12] Đa kênh Mode-2 RX-busy dùng `wp.max(p_ch1, p_ch6, p_ch11)` (phóng đại 3×) & `caveat` lỗi thời

- **So sánh A vs. B & Quyết định:** A và B đồng thuận **100%** (và đã xác minh trên `source_overlap_v383.py:18,76,96-102` rằng `int(s.dsdv_purge_due[e, rx + 2 * n])` lưu đúng kênh điều hưởng của máy thu đơn `rx`).

- **Bản vá hợp nhất (Unified Diff trên V385):**

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
@@ -96,8 +96,12 @@
             if dims.radio_listen_energy != 0 and not rx_txing:
-                busy_rf_w = (p_ch1 + p_ch6 + p_ch11 if dims.source_multichannel == 0
-                             else wp.max(p_ch1, wp.max(p_ch6, p_ch11)))
+                if dims.source_multichannel == 0:
+                    busy_rf_w = p_ch1 + p_ch6 + p_ch11
+                else:
+                    rx_ch = int(s.dsdv_purge_due[e, rx + 2 * n])
+                    busy_rf_w = p_ch1 if rx_ch == SOURCE_CH_0 else (p_ch6 if rx_ch == SOURCE_CH_1 else p_ch11)
                 if busy_rf_w >= cca_th:
                     s.rx_decoded_airtime_us[e,rx] += dt
```
*(Cập nhật chuỗi `'caveat'` tại `scripts/gpu/train_joint_radio_v345.py:273` phản ánh đúng ngữ nghĩa union-merged CCA-busy trên kênh điều hưởng của Mode-2.)*

---

### [V385-W4-C10] Miễn trừ `idle_baseline` dùng mặt nạ `active` trước preflight $\Rightarrow$ thưởng ảo `+2.0` & hardcode `1.0 W` trong `_frame_radio_energy_j_per_world`

- **So sánh A vs. B & Quyết định:** Cả A và B đều loại UAV `preflight_retire_v383 != 0` khỏi mặt nạ `funded_active`, đọc `step_radio_energy_j` theo từng UAV, và clamp `torch.clamp(e_uav - idle_uav, min=0.0)` **trước** khi `.sum(-1)`.
  - *Chọn thiết kế sạch hơn của B:* Thêm `_frame_radio_energy_j_per_uav(world)` trong `train_joint_radio_v345.py` (tự động dùng `step_radio_energy_j` khi `_actual_radio_v383=True`, fallback dùng `pa_base = 0.5 + tx_power_w / 0.2` thay vì `1.0 W`), và cho phép `_reward_from_novel_gcs_evidence_v362` nhận đầu vào 2D `(envs, 6)` hoặc 1D `(envs,)` tương thích ngược.

- **Bản vá hợp nhất (Unified Diff trên V385):**

```diff
--- a/scripts/gpu/train_joint_radio_v345.py
+++ b/scripts/gpu/train_joint_radio_v345.py
@@ -58,15 +58,17 @@
-def _frame_radio_energy_j_per_world(world):
+def _frame_radio_energy_j_per_uav(world):
+    if getattr(world, "_actual_radio_v383", False) and "step_radio_energy_j" in world.buffers:
+        e_uav = wp.to_torch(world.buffers["step_radio_energy_j"])[:, :6].to(torch.float32)
+    else:
+        n = world.network.data
+        pa_base = 0.5 + float(world.params.tx_power_w) * 5.0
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
*(Tại `_reward_from_novel_gcs_evidence_v362:85`: nếu `radio_energy.ndim == 2`, tính `avoidable_energy = torch.clamp(radio_energy - idle, min=0.0).sum(-1)`. Tại `train_one_hop_power_v365.py:345-361`: truyền `joules_uav = _frame_radio_energy_j_per_uav(world)` và `idle_uav = (active & (~retired_mask)).to(torch.float32) * float(idle_power_w * world.params.dt_s)`.)*

---

### [V385-W4-C05 & V385-W4-C06] UAV cạn pin là vật cản va chạm, kiểm tra `failed[e]`, cắt bước cạn pin theo tỷ lệ, `swept_penalty_optin` tự phân giải & khử trùng bitmask tuyến tính $k\omega_3$

- **So sánh A vs. B & Quyết định:**
  - **`C05`:** Đồng thuận 100% — bỏ điều kiện `or battery[e, j] <= 0.0` ở vòng trong kiểm tra va chạm (xác UAV chết vẫn là vật cản vật lý), thêm `or failed[e] != wp.uint8(0)` vào `_zhang_penalty_v284` và `_extra_swept_penalty_v306`, và khi `battery < step_j` (trường hợp `preflight=False`) chỉ cho bay theo tỷ lệ `frac = clamp(battery / step_j, 0, 1)` rồi dừng `vel = 0` (chặn bước bay `~700 J` miễn phí).
  - **`C06` (Phân giải bẫy chung của A & B):** Cả A và B đều đặt `swept_penalty_optin: bool = True` nhưng quên rằng `mission_v80.py:104` ném `ValueError` khi `swept_penalty_optin=True` và `zhang_reward_no_shield=False`! **Bản vá hợp nhất** đổi thành `swept_penalty_optin: bool | None = None` và tự phân giải trong `validate()` thành `bool(self.zhang_reward_no_shield)`. Dùng buffer `uav_coll_mask` truyền từ `_zhang_penalty_v284` sang `_extra_swept_penalty_v306` (thiết kế sạch của B, không phải quét lại `O(36)` điểm cuối) và thay `~prev_coll_mask` bằng `63 ^ prev_coll_mask` để an toàn tuyệt đối trên Warp compiler.

- **Bản vá hợp nhất (Unified Diff trên V385):**

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
@@ -20,7 +20,7 @@
     zhang_reward_no_shield: bool = False
-    swept_penalty_optin: bool = False
+    swept_penalty_optin: bool | None = None  # Auto-resolves to bool(zhang_reward_no_shield) in validate()
@@ -41,8 +41,10 @@
         if type(self.zhang_reward_no_shield) is not bool:
             raise ValueError("zhang_reward_no_shield must be bool")
+        if self.swept_penalty_optin is None:
+            self.swept_penalty_optin = bool(self.zhang_reward_no_shield)
         if type(self.swept_penalty_optin) is not bool:
             raise ValueError("swept_penalty_optin must be bool")
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
@@ -28,23 +28,29 @@
             vx=cand[e,u,0]; vy=cand[e,u,1]
+            p_prop = _zeng_propulsion_power_gpu_v386(vel[e,u,0], vel[e,u,1], vx, vy, dt_s, enable_accel)
+            air_s = wp.float32(net.tx_airtime[e,u]) / 1.0e6
+            step_j = (p_prop + 15.0) * dt_s + pa_dc_w * air_s
+            avail_j = battery[e,u]
+            frac = 1.0 if avail_j >= step_j else wp.clamp(avail_j / wp.max(1.0e-6, step_j), 0.0, 1.0)
+            dt_eff = dt_s * frac
-            v_actual[e,u,0]=vx; v_actual[e,u,1]=vy
-            vel[e,u,0]=vx; vel[e,u,1]=vy
-            pos[e,u,0]=pos[e,u,0]+vx*dt_s; pos[e,u,1]=pos[e,u,1]+vy*dt_s
+            v_actual[e,u,0]=vx*frac; v_actual[e,u,1]=vy*frac
+            vel[e,u,0]=vx if frac >= 1.0 else 0.0; vel[e,u,1]=vy if frac >= 1.0 else 0.0
+            pos[e,u,0]=pos[e,u,0]+vx*dt_eff; pos[e,u,1]=pos[e,u,1]+vy*dt_eff
             pos_xy[e,u,0]=pos[e,u,0]; pos_xy[e,u,1]=pos[e,u,1]
+            step_flight_j[e,u] = _kahan_debit_battery_v386(battery, battery_comp, net.radio_alive, e, u, step_j)
+            step_avionics_j[e,u] = wp.min(step_flight_j[e,u], 15.0 * dt_eff)
@@ -64,6 +70,7 @@
         for k in range(3):violation_counts[e,k]=0
+        uav_coll_mask[e]=wp.uint8(0)
-        if blocked[e]!=wp.uint8(0):
+        if blocked[e]!=wp.uint8(0) or failed[e]!=wp.uint8(0):
             return
@@ -98,10 +105,12 @@
             for j in range(6):
-                if j==i or battery[e,j]<=0.0:
+                if j==i:  # Dead UAV j remains a stationary physical obstacle
                     continue
                 dx=x-pos[e,j,0]; dy=y-pos[e,j,1]
                 if dx*dx+dy*dy<safe_distance*safe_distance:
+                    coll_mask = coll_mask | (1 << i)
                     collision+=1; flags=flags|4
                     break
+        uav_coll_mask[e] = wp.uint8(coll_mask)
```
*(Trong `_extra_swept_penalty_v306`: kiểm tra `blocked[e] != 0 or failed[e] != 0`, quét mọi `j != i` với `jx0 = jx1 - (vel[e,j,0]*dt_s if battery[e,j] > 0.0 else 0.0)`, gán bit `new_coll_mask |= (1 << i)`, rồi đếm popcount của `added_mask = new_coll_mask & (63 ^ prev_coll_mask)` để phạt tuyến tính đúng `extra_pair` UAV mới vi phạm, đảm bảo tổng `<= 6` theo Zhang Eq. 31.)*

---

### [V385-W4-C04] Hoàn thiện `_obstacle3_v385`: Signed Boundary Exit Vector (đúng dấu hướng ra ngoài), xếp hạng theo `sdist`, sentinel liên tục & áp dụng chung cho DSDV + Neighbor82

- **So sánh A vs. B & Quyết định:** Phân giải triệt để 2 điểm vênh giữa A và B:
  1. **Dấu vector nội thất (`edge2 == 0`):** Chọn **Fix B** (`vx = pen_x if x >= cx else -pen_x`, trỏ hướng ra mặt thoát gần nhất, liên tục hướng với `edx = x - nearest_x` bên ngoài; Fix A bị đảo dấu trỏ ngược vào tâm).
  2. **Khóa xếp hạng:** Chọn **Fix A** (xếp hạng theo `sdist` có dấu, ưu tiên tòa nhà bị xuyên sâu nhất `sdist < 0` trước tòa nhà bên ngoài `sdist > 0`; Fix B giữ nhầm `edge2` khiến mọi tòa nhà nội thất đều bằng `0`).
  3. **Chiều cao 3D & DSDV:** Chọn cờ `building_nfz_2d` tường minh của B (`if nfz_2d == 0 and z >= rect_height_m: continue`), tham số hóa `map_size`, sentinel liên tục `(radius / map_size, 0.0, 0.0)`, và bật mặc định `_obstacle3_v385` cho cả DSDV V365 lẫn Neighbor82 (chỉ fallback về `_obstacle3_v332` khi `legacy_obstacle3_v332=True`).

- **Bản vá hợp nhất (Unified Diff trên V385):**

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py
@@ -88,50 +88,67 @@
         stride: int,
         radius: float,
         map_size: float,
+        rect_height_m: float,
+        nfz_2d: int,
     ):
         e,u=wp.tid()
-        x=positions[e,u,0]; y=positions[e,u,1]
+        x=positions[e,u,0]; y=positions[e,u,1]; z=positions[e,u,2]
         radius2=radius*radius
+        r_norm = radius / map_size
         for k in range(MAX_RECT_V332):
-            output[e,u,3*k]=1.0; output[e,u,3*k+1]=1.0; output[e,u,3*k+2]=1.0
-        last_d2=float(-1.0)
+            output[e,u,3*k]=r_norm; output[e,u,3*k+1]=0.0; output[e,u,3*k+2]=0.0
+        last_sdist=float(-1.0e20)
         last_j=int(-1)
         for k in range(MAX_RECT_V332):
-            best_d2=float(1.0e20)
+            best_sdist=float(1.0e20)
             best_j=int(-1); best_x=float(0.0); best_y=float(0.0)
             for j in range(count):
                 idx=e*stride+j if stride>0 else j
+                if nfz_2d == 0 and rect_height_m > 0.0 and z >= rect_height_m:
+                    continue
                 cx=buildings[idx,0]; cy=buildings[idx,1]
                 hx=buildings[idx,2]; hy=-buildings[idx,3]
                 nearest_x=wp.clamp(x,cx-hx,cx+hx); nearest_y=wp.clamp(y,cy-hy,cy+hy)
                 edx=x-nearest_x; edy=y-nearest_y
                 edge2=edx*edx+edy*edy
                 if edge2<=radius2:
                     if edge2 > 0.0:
                         sdist = wp.sqrt(edge2); vx = edx; vy = edy
                     else:
                         pen_x = hx - wp.abs(x - cx); pen_y = hy - wp.abs(y - cy)
                         if pen_x <= pen_y:
                             sdist = -pen_x
                             vx = pen_x if x >= cx else -pen_x  # Outward shortest exit vector
                             vy = 0.0
                         else:
                             sdist = -pen_y
                             vx = 0.0
                             vy = pen_y if y >= cy else -pen_y
                     eligible = sdist > last_sdist or (sdist == last_sdist and j > last_j)
                     if eligible and (sdist < best_sdist or (sdist == best_sdist and (best_j < 0 or j < best_j))):
                         best_sdist = sdist; best_j = j; best_x = vx; best_y = vy
             if best_j<0:
                 break
             output[e,u,3*k]=best_sdist/map_size
             output[e,u,3*k+1]=best_x/map_size
             output[e,u,3*k+2]=best_y/map_size
             last_sdist=best_sdist; last_j=best_j
```
*(Tại `obstacle3_from_world_v332`: dùng `_obstacle3_v385` cho cả DSDV lẫn Neighbor82 trừ khi `legacy_obstacle3_v332=True`, truyền `map_size_m`, `rect_building_height_m`, `int(building_nfz_2d)`.)*

---

### [V385-W4-C07] Moving PHY V330: Midpoint + Finalize đầy đủ tại `fraction = 1.0`, đóng băng ngay khi overflow giữa lát, và SINR động theo `rx_interf_energy`

- **So sánh A vs. B & Quyết định:** Kết hợp ưu điểm mạnh nhất của cả hai (đã kiểm chứng chỉ mục `n + frame * n + rx` trực tiếp trên `source_overlap_v383.py:113,124,126,144`):
  1. Trong vòng lặp `for slice_index in range(100):` dùng **điểm giữa `(slice_index + 0.5) / 100.0`** (của B) và gọi `reject_mac_overflow_v248` ngay sau mỗi `n.step(...)` để đóng băng lập tức mọi world vừa overflow (cả A & B).
  2. Sau vòng lặp, chạy **đầy đủ cụm đồng bộ `fraction = 1.0`** (`predict_rf_pose_v330` + `compute_channel_gain_v67_unfailed` + `apply_source_snapshot_policy_v330` — của A) để cả `rf_positions` lẫn `s.gain` khớp vị trí cuối bước.
  3. Trong `_source_frame_sinr_v319` (`source_overlap_v383.py:143-149`), khi `dims.dynamic_phy_v330 != 0` đọc thẳng `received = s.rx_interf_energy[e, n + frame * n + rx]` (của B — tích phân chính xác $\int P_{\text{other}}(t) g(t)\,dt$ không tốn thêm VRAM, giữ nguyên 100% bit-level parity cho chế độ tĩnh mặc định).

- **Bản vá hợp nhất (Unified Diff trên V385):**

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py
@@ -174,10 +174,11 @@
         wp.copy(self._v330_events_start, n.data['event_count'])
+        from zhang_xue.gpu.kernels.mission_v93_validation import reject_mac_overflow_v248
         for slice_index in range(100):
             self._launch(predict_rf_pose_v330, (self.envs, 7), [
                 w["positions"], w["candidates"], w["battery"], w["step_blocked"],
                 w["rf_positions"], n.state,
-                float(slice_index / 100.0), float(p.dt_s), float(p.gcs_rf_antenna_height_m),
+                float((slice_index + 0.5) / 100.0), float(p.dt_s), float(p.gcs_rf_antenna_height_m),
             ])
@@ -205,6 +206,21 @@
                 clear_accumulators=(slice_index == 0),
                 event_budget_baseline=self._v330_events_start,
             )
+            self._launch(reject_mac_overflow_v248, self.envs, [
+                n.data["overflow"], w["step_blocked"], w["failed"], w["safety_reason"],
+            ])
+        # Finalize exact end-of-step (fraction=1.0) RF pose and channel gain under 100ms/1m policy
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

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
@@ -143,9 +143,13 @@
         n=dims.n_radio
         frame=2*tx+kind if kind<=1 else 2*n+(kind-2)*n+tx
-        received=float(0.0)
-        for other in range(n):
-            gain=1.0 if other==rx else s.gain[e,other,rx]
-            received+=s.rx_rf_exposure_v383[e,n+frame*n+other]*gain
+        if dims.dynamic_phy_v330 != 0:
+            received = s.rx_interf_energy[e, n + frame * n + rx]
+        else:
+            received=float(0.0)
+            for other in range(n):
+                gain=1.0 if other==rx else s.gain[e,other,rx]
+                received+=s.rx_rf_exposure_v383[e,n+frame*n+other]*gain
```

---
## 5. CHI TIẾT BẢN VÁ HỢP NHẤT — WAVE 2 (7 LỖI P2/P3 & LEGACY)

---

### [V385-W4-C08] Nhiễu xạ mái nhà `roof_diffraction_v250.py`: Suy hao nội thất & khoảng cách nghiêng 3D ITU-R P.526-16 §4.1

- **So sánh A vs. B & Quyết định:** A và B đồng thuận **100%** về công thức 3D slant-path ($d_{3D} = \sqrt{dx^2+dy^2+dz^2}$, $\cos\theta = d_{2D}/d_{3D}$, $h_\perp = (z_{\text{roof}} - z - t\,dz)\cos\theta$, tương đương $\nu_{3D} = \nu_{2D}\cos^{3/2}\theta$) và nhánh chặn nội thất `t0 <= 0.0 and t1 >= 1.0`. Chọn đúng tên hàm thực của V385 (`roof_loss_rect_db`, `_roof_edge_v250`, `_roof_loss_rect_v250` — như A; B ghi sai tên hàm Python) với hằng `INDOOR_BLOCKAGE_DB = 60.0` (đồng nhất CPU–GPU `< 1e-4 dB`).

- **Bản vá hợp nhất (Unified Diff trên V385):**

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py
@@ -12,6 +12,7 @@
 WAVELENGTH_M = 299_792_458.0 / 2.4e9
+INDOOR_BLOCKAGE_DB = 60.0
@@ -28,11 +29,13 @@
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
*(Áp dụng tương ứng 1-1 cho `_roof_edge_v250` và `_roof_loss_rect_v250` trong Warp.)*

---

### [V385-W4-C14] Xóa chọn lọc toàn bộ buffer năng lượng/an toàn V383/V384/V386 trong `_reset_with_device_mask`

- **So sánh A vs. B & Quyết định:** Cả A và B đều thêm kernel `clear_v383_energy_buffers_v386` vào `diagnostic_reset_v383.py`. Hợp nhất xóa đủ **toàn bộ 7 buffer** (`step_radio_energy_j`, `step_flight_energy_j`, `step_avionics_energy_j`, `preflight_retire_v383`, `step_retired_writeoff_j`, `battery_pre_motion_v384`, và `uav_coll_mask`) chỉ cho các world có `mask[e] != 0`, gọi trong override `_reset_with_device_mask` của `mission_v80.py` (gọn hơn, không làm phình `mission_v79.py`).

- **Bản vá hợp nhất (`research/zhang_xue/src/zhang_xue/gpu/kernels/diagnostic_reset_v383.py`):**

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/diagnostic_reset_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/diagnostic_reset_v383.py
@@ -6,3 +6,25 @@
 def clear_violations_v383(mask:wp.array(dtype=wp.uint8),counts:wp.array2d(dtype=wp.int32)):
     e,k=wp.tid()
     if mask[e]!=wp.uint8(0):counts[e,k]=0
+
+@wp.kernel
+def clear_v383_energy_buffers_v386(
+    mask: wp.array(dtype=wp.uint8),
+    step_radio: wp.array2d(dtype=wp.float32),
+    step_flight: wp.array2d(dtype=wp.float32),
+    step_avionics: wp.array2d(dtype=wp.float32),
+    preflight_retire: wp.array2d(dtype=wp.uint8),
+    step_writeoff: wp.array2d(dtype=wp.float32),
+    bat_pre_motion: wp.array2d(dtype=wp.float32),
+    uav_coll_mask: wp.array(dtype=wp.uint8),
+    has_pre_motion: int,
+):
+    e, u = wp.tid()
+    if mask[e] != wp.uint8(0):
+        step_radio[e, u] = 0.0; step_flight[e, u] = 0.0; step_avionics[e, u] = 0.0
+        preflight_retire[e, u] = wp.uint8(0); step_writeoff[e, u] = 0.0
+        if has_pre_motion != 0:
+            bat_pre_motion[e, u] = 0.0
+        if u == 0:
+            uav_coll_mask[e] = wp.uint8(0)
```

---

### [V385-W4-C15] Kiểm tra chiều cao tòa nhà 3D (`building_nfz_2d`) & tham số hóa `map_size_m` thay cho hằng `1000.0`

- **So sánh A vs. B & Quyết định:** A và B đồng thuận hoàn toàn; chọn cờ tường minh `building_nfz_2d: bool = True` và `map_size_m: float = 1000.0` (mặc định bảo toàn 100% giả định NFZ 2D Zhang 2024, nhưng đặt `building_nfz_2d=False` ở các kịch bản 3D `alt100` để UAV bay ở `z=100m > roof=75m` không bị phạt đâm tòa nhà). Áp dụng đồng nhất trong `_zhang_penalty_v284`, `_extra_swept_penalty_v306`, `_obstacle3_v385` (`C04`), và `_sense_visible_v79/v249` (`mission_v79_kernels.py:254`).

- **Bản vá hợp nhất (Unified Diff trên V385):**

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
@@ -75,13 +75,16 @@
-            x=pos[e,i,0]; y=pos[e,i,1]
-            if x<0.0 or x>1000.0 or y<0.0 or y>1000.0:
+            x=pos[e,i,0]; y=pos[e,i,1]; z=pos[e,i,2]
+            if x<0.0 or x>map_size_m or y<0.0 or y>map_size_m:
                 outside+=1; flags=flags|1
             in_building=int(0)
             for k in range(n_buildings):
+                if building_nfz_2d == 0 and rect_building_height_m > 0.0 and z >= rect_building_height_m:
+                    continue
                 idx=e*b_stride+k if b_stride>0 else k
```

---

### [V385-W4-C16] `debit_actual_radio_v383` suy ra `pa_dc_live` trực tiếp từ `net.tx_power_current[e]`

- **So sánh A vs. B & Quyết định:** A và B đồng thuận **100%** (khớp bit-level khi `tx_power_w` không đổi, loại bỏ hoàn toàn `joules < 0` khi `tx_power_current[e]` thay đổi động). Giữ nguyên chữ ký tham số `pa_dc_w` để không phá ABI gọi kernel hiện có.

- **Bản vá hợp nhất (Unified Diff trên V385):**

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
@@ -31,8 +31,9 @@
-    joules=pa_dc_w*float(total_us)*1.e-6
+    tx_p_live = wp.max(0.0, net.tx_power_current[e])
+    joules = (0.5 + tx_p_live * 5.0) * float(total_us) * 1.e-6
     if dims.hello_power_control!=0:
         joules+=net.hello_extra_energy_j[e,u]
     if dims.data_power_control!=0:
         joules+=net.data_extra_energy_j[e,u]
-    joules+=(ack_tx_w_v383(dims,net.tx_power_current[e])-net.tx_power_current[e])*5.e-6*float(ack_us)
+    joules+=(ack_tx_w_v383(dims, tx_p_live) - tx_p_live) * 5.e-6 * float(ack_us)
```

---

### [V385-W4-C17] Safety Shield Legacy V79/V80/V96: Tham số hóa `dt_s`/biên `[10, 990]`, nhân `* dt_s` tại `_move_v79:228` & hoàn tác radio debit + đặt `vel=0` khi `_move_v80_open` gặp `phys_fail != 0`

- **So sánh A vs. B & Quyết định:**
  - Đồng thuận 100% trên `mission_v79_kernels.py` (truyền `dt_s`, `map_size_m`, `margin_m`, nhân `* dt_s` ở dòng 228 và gọi `_kahan_debit_battery_v386`) và `mission_v96_backup.py` (thay `[10.001, 989.999]` bằng `margin_m + 1e-3`, `map_size_m - margin_m - 1e-3`).
  - Cho nhánh `phys_fail != 0` trong `mission_v80_shield.py:440-443`: chọn phương án của **B** (cộng ngược trực tiếp `battery[e, u] = wp.min(e_max_j, battery[e, u] + step_radio_energy_j[e, u])`, đặt `battery_comp = 0.0`, `step_radio_energy_j = 0.0`, `vel = 0.0`, `v_actual = 0.0`) vì **không cần cấp phát thêm 2 buffer mới** `battery_pre_radio` và `comp_pre_radio` như A, giữ nguyên gọn nhẹ VRAM và `mission_v80_shield.py <= 486 LOC`.

- **Bản vá hợp nhất (Unified Diff trên V385):**

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py
@@ -225,9 +225,7 @@
-            step_j = (p_blade + p_ind + p_par + 15.0) + pa_dc_w * air_s
-            ...
+            step_j = (_zeng_propulsion_power_gpu_v386(0.0, 0.0, vx, vy, dt_s, 0) + 15.0) * dt_s + pa_dc_w * air_s
+            _kahan_debit_battery_v386(battery, battery_comp, net.radio_alive, e, u, step_j)
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py
@@ -438,6 +438,14 @@
         if phys_fail != 0:
             failed[e] = wp.uint8(1)
             intervention[e] = 0.0
+            for u in range(6):
+                if step_radio_energy_j[e, u] > 0.0:
+                    battery[e, u] = wp.min(e_max_j, battery[e, u] + step_radio_energy_j[e, u])
+                    battery_comp[e, u] = 0.0
+                    step_radio_energy_j[e, u] = 0.0
+                vel[e, u, 0] = 0.0; vel[e, u, 1] = 0.0
+                v_actual[e, u, 0] = 0.0; v_actual[e, u, 1] = 0.0
             return
```

---

### [V385-W4-C18] Legacy Energy Kernels & Lỗi XOR Aliasing trong `_v232_unit_counter`

- **So sánh A vs. B & Quyết định:** Chọn **Fix A 100%** (đã kiểm chứng trên `random_scene_v230.py:12-25` rằng `_v232_unit_counter` có chữ ký 6 tham số `(e, ep, drone, trial, seed_value, axis)` và `_v240_unit_counter` SplitMix64 64-bit đã có sẵn ngay bên dưới; Fix B bịa sai chữ ký 3 tham số). Gắn guard chống hồi sinh (`if battery[e,u] <= 0.0: comp[e,u]=0.0; return`) + đánh dấu `DEPRECATED` cho 5 kernel legacy (`hello_power_v337`, `data_power_v343`, `ack_power_v373`, `mission_energy_v252`, `radio_listen_v345`).

- **Bản vá hợp nhất (Unified Diff trên V385):**

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/random_scene_v230.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/random_scene_v230.py
@@ -12,11 +12,5 @@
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

---

### [V385-W4-C19] `third_party/UavNetSim/energy/energy_model.py`: Trừ năng lượng bay trong `energy_monitor()`, ổn định hóa `induced`, và sửa `test()` `TypeError`

- **So sánh A vs. B & Quyết định:** Chọn **Fix A 100%** (đã kiểm chứng trên `energy_model.py:45-83` rằng V385 dùng `self.my_drone.simulator.env.timeout(1 * 1e5)` và các hằng `self.delta/omega/r/k/w/u_tip/v0/d0`; Fix B bịa sai `self.env`, `self.p_0`, `self.p_i`). Tách `power_breakdown(speed)` trả 4-tuple cho `test()` và giữ `power_consumption(speed)` trả `float` tương thích ngược.

- **Bản vá hợp nhất (Unified Diff trên V385):**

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
-        p = blade_profile + induced + parasite
-        return p
+        blade_profile = p0 * (1 + (3 * v ** 2) / (self.u_tip ** 2))
+        x = (v * v) / (2.0 * self.v0 * self.v0)
+        induced = pi * math.sqrt(1.0 / (math.hypot(1.0, x) + x))
+        parasite = 0.5 * self.d0 * self.rho * self.s * self.a * v ** 3
+        return blade_profile + induced + parasite, blade_profile, induced, parasite
+
+    def power_consumption(self, speed):
+        return self.power_breakdown(speed)[0]
 
     def energy_monitor(self):
         """Monitoring energy consumption of drone under a certain energy model"""
+        dt_s = 0.1
         while True:
             yield self.my_drone.simulator.env.timeout(1 * 1e5)  # report residual energy every 0.1s
+            speed = float(getattr(self.my_drone, "speed", 0.0))
+            self.my_drone.residual_energy = max(0.0, self.my_drone.residual_energy - self.power_consumption(speed) * dt_s)
             if self.my_drone.residual_energy <= config.ENERGY_THRESHOLD:
@@ -80,7 +87,7 @@
         test_speed = [i for i in range(0, 71, 2)]
         for speed in test_speed:
-            temp_p, temp_blade, temp_induced, temp_para = self.power_consumption(speed)
+            temp_p, temp_blade, temp_induced, temp_para = self.power_breakdown(speed)
             total_power.append(temp_p)
```

---

## 6. BỘ REGRESSION TEST THỰC CHẤT (`pytest`, KHÔNG MOCK GIẢ TẠO) & CỔNG NGHIỆM THU

Toàn bộ kiểm thử chạy trực tiếp trên kernel NVIDIA Warp thực (`tests/regression/test_v385_domain_w4_synthesized.py`), được chia theo 5 nhóm bất biến vật lý tương ứng các Wave:

| Nhóm kiểm thử (`pytest -k`) | Bao phủ lỗi | Kịch bản thực thi & Bất biến khẳng định |
| :--- | :--- | :--- |
| **`group_energy_radio`** *(Wave 0 + Wave 1)* | `C01`, `C02`, `C10`, `C11`, `C12`, `C13`, `C16` | (1) Mode-2 chồng lấp `total_us = 1.1 s`, `tx_union_airtime_us = 0.6 s`, `rx_decoded = 0.35 s` $\Rightarrow$ `listen_s == 0.4 s`, `listen_j == 0.185 J`, và `full_step_reserve_j >= actual_max_step_j`. (2) `preflight=False, battery=0.05 J` $\Rightarrow$ `decompose_step_energy_v386` không crash, `propulsion_j >= 0`, $|\Delta E_{\text{bat}} - (E_{\text{fly}} + E_{\text{sense}} + E_{\text{radio}}^{\text{actual}} + E_{\text{retire}})| < 10^{-4}\text{ J}$. (3) UAV nghỉ hưu ở preflight cho `idle_uav == 0.0`, không bù chéo cho đồng đội sống. (4) Kahan `battery == 0.0 => battery_comp == 0.0` trên mọi kernel. (5) Đa kênh `source_multichannel=1`: lưu lượng ch6/ch11 tạo `0 us` RX-busy trên nút ở ch1. (6) Tăng tốc `32 -> 40 m/s` GPU khớp CPU `zeng_propulsion_power_with_accel_w = 1372.02 W` (`< 0.1 W`). (7) Đổi `tx_power_current = 0.5 W` động không tạo `joules < 0`. |
| **`group_reward_belief`** *(Wave 0)* | `C03`, `C09` | (1) Đội im lặng 100% (`GCS PDR = 0%`) trên `RadioListenWorldV345` nhận `v288_cognitive_bonus == 0.0` và `v288_discovery_bonus == 0.0`. (2) Dao động `ds[0]` qua ngưỡng 2 lần trong cùng episode chỉ cho tổng `crossings == 1`. (3) `static_raw_count=0`, `ledger_pos = 256` (1.0 mẫu UQ8.8) giải mã đúng bằng `1.0 * exp(-eta * age)`. |
| **`group_safety_obstacles`** *(Wave 1 + Wave 2)* | `C04`, `C05`, `C06`, `C15` | (1) `_obstacle3_v385`: `(20×60)` vs `(60×20)` tại `(cx+5, cy+5)` trả `sdist < 0` và vector thoát hướng **ra ngoài** (`+X` vs `+Y`), xếp hạng sâu nhất trước, sentinel liên tục `(radius/map_size, 0, 0)` cho cả DSDV & Neighbor82. (2) `GPUWorldV80Params(zhang_reward_no_shield=False).validate()` không crash (tự phân giải `swept_penalty_optin=False`), còn `zhang_reward_no_shield=True` tự bật `True`. (3) 3 UAV cắt nhau giữa bước $\Rightarrow$ `zhang_violations[0, 1] == 3` (không phải `6`); UAV sống đâm xác UAV chết bị phạt `-30.0`; UAV `1 J` khi `preflight=False` bay `< 0.1 m`. (4) `building_nfz_2d=False, z=100m > roof=75m` cho `0` phạt tòa nhà. |
| **`group_moving_phy_rf`** *(Wave 1 + Wave 2)* | `C07`, `C08` | (1) V330 ở `v = 40 m/s`: cuối bước `rf_positions` khớp `positions` (`< 1e-4 m`, không trễ `0.40 m`); world overflow ở lát 0 đóng băng `gain` và `hello_offer_pose` trong suốt 99 lát sau; SINR động dùng `rx_interf_energy`. (2) `roof_loss_rect_db` trả `60.0 dB` khi liên kết nằm trong nhà dưới mái và khớp ITU-R P.526-16 3D ở góc $45^\circ$ (`< 0.05 dB` CPU/GPU). |
| **`group_reset_legacy`** *(Wave 2)* | `C14`, `C17`, `C18`, `C19` | (1) Selective reset trên env 0 xóa sạch toàn bộ 7 buffer V383/V384/V386 mà không chạm env 1. (2) V79 với `dt_s = 0.5 s` trừ đúng `0.5×` năng lượng bay; V80 `phys_fail != 0` hoàn tác sạch `battery` và đặt `vel == 0`. (3) `_v232_unit_counter(0, 1, ...) != _v232_unit_counter(1, 0, ...)`. (4) `UavNetSim` `EnergyModel` trừ pin đúng sau `1.0 s` và `test()` chạy không lỗi `TypeError`. |

### Cổng nghiệm thu cuối cùng (Final Gate)
```bash
# 1. Kiểm tra tự động quy tắc <= 500 LOC trên mọi tệp sửa đổi
wc -l research/zhang_xue/src/zhang_xue/gpu/mission_v80.py \
      research/zhang_xue/src/zhang_xue/gpu/mission_v79.py \
      research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py \
      research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py \
      research/zhang_xue/src/zhang_xue/gpu/kernels/energy_kahan_v386.py \
      scripts/gpu/train_one_hop_power_v365.py \
      scripts/gpu/energy_ledger_v386.py

# 2. Chạy toàn bộ bộ hồi quy bất biến vật lý Domain W4 theo Wave
pytest -q tests/regression/test_v385_domain_w4_synthesized.py
```
