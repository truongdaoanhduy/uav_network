# KẾ HOẠCH TỔNG HỢP SỬA LỖI V386 DOMAIN X4 (DUAL-FIX SYNTHESIZER)
**Phạm vi:** Mission Dynamics, Obstacles, NFZ/No-Shield, Energy Conservation & Moving PHY  
**Nguồn đối chiếu:** `domainX4_arbiter.md`, `domainX4_fixA.md`, `domainX4_fixB.md`  
**Tổng số mục hợp nhất:** **21/21 mục được Trọng tài chấp thuận** (`X4-C01`..`X4-C21`), gồm **19 `CODE_BUG`** + **2 `RESEARCH_DESIGN`**.  
**Mục bị loại (`ARBITER_REJECTED`):** `X4-R01` (`X4-A-17`), `X4-R02` (`X4-A-19`), `X4-R03` (`m=1 vs 2 kg` trong `X4-B-12`) — **không triển khai**.

---

## 1. TỔNG QUAN XUNG ĐỘT & QUYẾT ĐỊNH KIẾN TRÚC (FIX A vs FIX B)

| Mã | Mức độ | Bug_Class | Bất đồng / Bẫy giữa Fix A & Fix B | Quyết định hợp nhất tối ưu |
| :--- | :--- | :--- | :--- | :--- |
| **X4-C01** | `HIGH` | `CODE_BUG` | Cả hai chia tỷ lệ `idle_exposure` theo `funded_fraction` tại `one_hop_energy_ledger_v386.py:56-67`. Fix A tính `idle_share = (idle_w * listen_s) / max(nom_listen, 1e-12)` gọn hơn 1 bước chia. | Dùng công thức Fix A (`idle_share` + `funded_fraction = actual / denom`), áp dụng nhất quán cho cả Mode-1 và Mode-2 (dùng `tx_union_airtime_us`). |
| **X4-C02** | `HIGH` | `CODE_BUG` | Cả hai thêm `tx_union_airtime_us` vào `state_v67.py` + `source_overlap_v383.py` và mở rộng `steady_full_step_reserve_j` trong `rotary_energy.py`. Fix A có thêm kiểm tra tràn `union_us < 0 or float(union_us)*1e-6 > dt_s + 1e-5`. | Hợp nhất: `tx_union_airtime_us` + kiểm tra tràn của A + `steady_full_step_reserve_j` bao phủ ACK sidecar đồng thời, `ack_power_w`, và `max(p_tx_main, rx_power_w, idle_power_w)`. |
| **X4-C03** | `HIGH` | `CODE_BUG` | Đồng thuận 100%: giữ UAV chết trong va chạm, thêm `or failed[e] != 0`, và tính `dt_eff = dt_s * clamp(avail_j / step_j, 0, 1)` khi `preflight=False`. | Triển khai đồng nhất trong `mission_v80_shield.py` và `energy_kahan_v386.py` (để giữ `<= 500 LOC`). |
| **X4-C04** | `HIGH` | `CODE_BUG` | **Bẫy chung ở cả A & B:** Cả hai đặt `swept_penalty_optin: bool = True` trực tiếp trong `mission_v80.py:23`, gây crash `GPUWorldV80Params.validate()` khi `zhang_reward_no_shield=False` (chạy Shield)! Ngoài ra A tính lại O(36) trong `_extra_swept_penalty_v306`, còn B dùng buffer `uav_coll_mask` nhưng cần tránh toán tử `~` trên `uint8` trong Warp. | Đặt `swept_penalty_optin: bool \| None = None` và tự động phân giải thành `bool(self.zhang_reward_no_shield)` trong `validate()`. Kết hợp buffer `uav_coll_mask` của B với phép XOR an toàn trong Warp `63 ^ prev_coll_mask`. |
| **X4-C05** | `HIGH` | `RESEARCH_DESIGN` | Cả hai đồng thuận dùng `enable_accel_energy: bool = False` làm mặc định và thêm `_zeng_propulsion_power_gpu_v386` + cận trên `steady_full_step_reserve_j`. | Hợp nhất chuẩn: GPU kernel `_zeng_propulsion_power_gpu_v386` trong `energy_kahan_v386.py`, `steady_full_step_reserve_j` cộng $P_i\kappa_{\max}^{3/2} + \Delta KE_{\max}/(\eta_{\text{prop}}\Delta t)$ khi bật cờ. |
| **X4-C06** | `HIGH` | `CODE_BUG` | **Xung đột dấu vector thoát ở Fix A:** Fix A viết `-pen_x if x >= cx else pen_x` (hướng vào tâm tòa nhà!), trong khi Fix B viết `pen_x if x >= cx else -pen_x` (hướng ra ngoài, khớp `edx = x - nearest_x`). | Chọn công thức **hướng ra ngoài của Fix B**, kết hợp xếp hạng theo `sdist`, feature chuẩn hóa liên tục `(radius/map_size, 0, 0)`, và tham số hóa `map_size`, `rect_building_height_m`, `building_nfz_2d`. |
| **X4-C07** | `HIGH` | `CODE_BUG` | Đồng thuận 100%: gán `above[e, c] = wp.uint8(1)` chỉ nằm trong nhánh `if currently_above and above[e, c] == 0:`. | Áp dụng trực tiếp tại `mission_v288.py`. |
| **X4-C08** | `MEDIUM` | `CODE_BUG` | Fix A đồng bộ đầy đủ cuối bước `fraction = 1.0` (`predict_rf_pose_v330` + `compute_channel_gain_v67_unfailed` + `apply_source_snapshot_policy_v330`); Fix B dùng midpoint `(slice_index + 0.5)/100.0`, `reject_mac_overflow_v248` theo slice, và cộng `rx_interf_energy` khi `dynamic_phy_v330 != 0`. | Kết hợp cả hai: midpoint `(slice_index + 0.5)/100.0` + `reject_mac_overflow_v248` + `rx_interf_energy` trong mỗi slice (B), và đồng bộ pose/gain/snapshot cuối bước `fraction = 1.0` (A). |
| **X4-C09** | `MEDIUM` | `CODE_BUG` | Đồng thuận 100% theo ITU-R P.526-16 §4.1 3D slant (`d3d`, `cos_theta = d2d / d3d`, `h_perp = (roof - z - t*dz) * cos_theta`) và suy hao xuyên nhà `60.0 dB` khi `t0 <= 0 and t1 >= 1 and min(z0, z1) < roof`. | Áp dụng trực tiếp tại `roof_diffraction_v250.py`. |
| **X4-C10** | `HIGH` | `CODE_BUG` | Đồng thuận 100%: tính Kahan trước rồi mới tính `actual = wp.max(0.0, bat_before - bat_after)`, bỏ `np.maximum(0., prop)` che giấu lỗi trong `one_hop_energy_ledger_v386.py`. | Áp dụng trực tiếp tại `radio_energy_v383.py` và `one_hop_energy_ledger_v386.py`. |
| **X4-C11** | `MEDIUM` | `CODE_BUG` | Cả hai loại `preflight_retire_v383 != 0` khỏi `active_uav_seconds`. Fix B thêm buffer GPU `step_avionics_energy_j` `(envs, 6)` tính đúng phần `dt_eff` khi `X4-C03` cắt bước, giữ nguyên ABI `energy_flight_j`. | Dùng thiết kế buffer `step_avionics_energy_j` của B + loại `preflight_retire_v383 != 0` khỏi `active_uav_seconds`. |
| **X4-C12** | `MEDIUM` | `CODE_BUG` | Đồng thuận 100%: dùng `rx_ch = int(s.dsdv_purge_due[e, rx + 2 * n])` thay cho `ch_i` và cập nhật caveat. | Áp dụng trực tiếp tại `source_overlap_v383.py`. |
| **X4-C13** | `MEDIUM` | `CODE_BUG` | Đồng thuận 100%: dùng `pa_dc_live = 0.5 + 5.0 * net.tx_power_current[e]` và đọc `step_radio_energy_j` trong `_frame_radio_energy_j_per_world`. | Áp dụng tại `radio_energy_v383.py` và `train_joint_radio_v345.py`. |
| **X4-C14** | `MEDIUM` | `CODE_BUG` | Đồng thuận 100%: tham số hóa `map_size_m`, `building_nfz_2d`, `rect_building_height_m` trong `zhang_no_shield_v284.py`. | Áp dụng trực tiếp và đồng bộ chữ ký với `zhang_obstacle3_v332.py` (`X4-C06`). |
| **X4-C15** | `HIGH` | `CODE_BUG` | Fix A thêm 2 buffer sao lưu `step_radio_energy_j`; Fix B rollback `step_radio_energy_j` tại chỗ trong `_move_v80_open` khi `phys_fail != 0` và tách helper sang `energy_kahan_v386.py` để giữ `<= 500 LOC`. | Chọn rollback tại chỗ của B (không tốn thêm VRAM) + tách `energy_kahan_v386.py`. |
| **X4-C16** | `LOW` | `CODE_BUG` | Đồng thuận 100%: áp dụng pro-rata + `battery_comp = 0` trên 5 kernel legacy. | Tái sử dụng `_kahan_debit_battery_v386` từ `energy_kahan_v386.py` để giữ `mission_v79_kernels.py <= 500 LOC`. |
| **X4-C17** | `LOW` | `CODE_BUG` | Đồng thuận 100%: sửa `UavNetSim/energy/energy_model.py` (`power_breakdown` + `energy_monitor`). | Áp dụng trực tiếp. |
| **X4-C18** | `HIGH` | `CODE_BUG` | Đồng thuận 100%: đặt `battery_comp[e, u] = 0.0` khi pin cạn `<= 0.0`. | Tích hợp vào `_kahan_debit_battery_v386` dùng chung cho mọi kernel. |
| **X4-C19** | `MEDIUM` | `CODE_BUG` | Đồng thuận 100%: xóa sạch toàn bộ buffer V383/V384/V386 trong `_reset_with_device_mask`. | Áp dụng đầy đủ danh sách buffer (bao gồm `tx_union_airtime_us`, `step_avionics_energy_j`, `uav_coll_mask`). |
| **X4-C20** | `LOW` | `CODE_BUG` | **Xung đột chữ ký ở Fix B:** Fix B viết `_v232_unit_counter` 3 tham số làm gãy caller 6 tham số; Fix A giữ nguyên chữ ký 6 tham số ủy quyền cho `_v240_unit_counter`. | Dùng ủy quyền 6 tham số của Fix A + nhân `* dt_s` tại `_move_v79:228` + AoI decay tại `mission_v288.py`. |
| **X4-C21** | `CRITICAL` | `RESEARCH_DESIGN` | Cả hai đồng thuận mặc định dùng GCS-delivered belief (`holder = 6`) cho bài toán mạng–trinh sát liên kết, và cung cấp công tắc cấu hình tường minh để bật Oracle Team Belief (`holder = u`) khi tái lập Zhang (2024). | Thêm `v288_use_gcs_belief: bool = True` (hoặc `v288_belief_source: str = "gcs_delivered"`) vào `GPUWorldV80Params`, mặc định `True` trên `OneHopWorldV365` / `RadioListenWorldV345`, có thể chuyển sang Oracle khi ablation. |

---

## 2. NGÂN SÁCH DÒNG LỆNH (`<= 500 LOC/FILE`)

Hai file trong V386 hiện đang vượt ngưỡng `500 LOC`: `mission_v80_shield.py` (**508 LOC**) và `mission_v79_kernels.py` (**538 LOC**). Kế hoạch hợp nhất tạo mới 1 module dùng chung `energy_kahan_v386.py` (~65 LOC) chứa:
- `_kahan_debit_battery_v386` (Kahan subtraction + `battery_comp = 0` tại `<= 0` + pro-rata `dt_eff`),
- `_zeng_propulsion_power_gpu_v386` (Zeng 2019 Eq. 12 + tùy chọn gia tốc Appendix A Eq. 69).

| File | LOC V386 | Thay đổi chính | LOC dự kiến sau vá | Trạng thái |
| :--- | :---: | :--- | :---: | :---: |
| `energy_kahan_v386.py` (mới) | 0 | Helper Warp dùng chung (`C03, C05, C16, C18`) | ~68 | `<= 500` |
| `mission_v80_shield.py` | 508 | Rút gọn logic Kahan/Zeng sang `energy_kahan_v386.py`, thêm `C03, C04, C11, C15, C18` | ~485 | `<= 500` |
| `mission_v79_kernels.py` | 538 | Rút gọn 5 kernel legacy sang `_kahan_debit_battery_v386`, sửa `C16, C18, C20` | ~492 | `<= 500` |
| `mission_v80.py` | < 450 | Thêm `swept_penalty_optin: bool \| None`, `step_avionics_energy_j`, `uav_coll_mask`, `v288_use_gcs_belief`, `C19` | ~470 | `<= 500` |
| `radio_energy_v383.py` | < 350 | Sửa `C02, C10, C13, C18` | ~365 | `<= 500` |
| `source_overlap_v383.py` | < 300 | Sửa `C02` (`tx_union_airtime_us`), `C12` (`rx_ch`) | ~315 | `<= 500` |
| `one_hop_energy_ledger_v386.py` | 67 | Sửa `C01` (`funded_fraction`), `C10` (bỏ mask `np.maximum`) | ~82 | `<= 500` |
| `zhang_obstacle3_v332.py` | < 350 | Sửa `C06` (outward vector, continuous features, `sdist`, `map_size`, `z`) | ~365 | `<= 500` |
| `zhang_no_shield_v284.py` | < 350 | Sửa `C14` (`map_size_m`, `building_nfz_2d`, `rect_building_height_m`) | ~365 | `<= 500` |

---

## 3. LỘ TRÌNH TRIỂN KHAI THEO WAVE

### WAVE 0 — Nền tảng Bảo toàn Năng lượng, State Buffers & Module Helper (`P0`)
*Thứ tự phụ thuộc: `state_v67.py` → `energy_kahan_v386.py` → `rotary_energy.py` → `source_overlap_v383.py` → `radio_energy_v383.py` → `one_hop_energy_ledger_v386.py`.*

#### 1. `state_v67.py` — Bổ sung Buffer Trạng thái (`X4-C02`, `X4-C04`, `X4-C11`)
```python
# Trong WorldStateV67.__init__ / allocate:
tx_union_airtime_us = wp.zeros((envs, n_uav), dtype=wp.int32, device=device)
step_avionics_energy_j = wp.zeros((envs, n_uav), dtype=wp.float32, device=device)
uav_coll_mask = wp.zeros((envs, n_uav), dtype=wp.uint8, device=device)
```

#### 2. `energy_kahan_v386.py` (File mới, ~68 LOC) — Helper Kahan & Zeng Dùng chung (`X4-C03`, `X4-C05`, `X4-C16`, `X4-C18`)
```python
import warp as wp

@wp.func
def _kahan_debit_battery_v386(
    bat: wp.float32,
    comp: wp.float32,
    debit_j: wp.float32,
) -> wp.vec2:
    """Trừ pin chuẩn Kahan; trả về (new_bat, new_comp). Đặt comp=0 khi pin <= 0."""
    y = debit_j - comp
    t = bat - y
    new_comp = (t - bat) + y
    if t <= wp.float32(0.0):
        return wp.vec2(wp.float32(0.0), wp.float32(0.0))
    return wp.vec2(t, new_comp)

@wp.func
def _zeng_propulsion_power_gpu_v386(
    vx0: wp.float32, vy0: wp.float32,
    vx1: wp.float32, vy1: wp.float32,
    dt_s: wp.float32,
    enable_accel: wp.int32,
) -> wp.float32:
    """Zeng (2019) Eq. (12) + tùy chọn gia tốc/nghiêng lực đẩy Appendix A Eq. (69)."""
    v_sq = vx1 * vx1 + vy1 * vy1
    v = wp.sqrt(v_sq)
    # Hằng số chuẩn Zeng (2019) cho rotary-wing (P0=79.86, Pi=88.63, U_tip=120, v0=4.03, d0=0.6, s=0.05, rho=1.225, A=0.503)
    p0 = wp.float32(79.85625)
    pi = wp.float32(88.6279)
    u_tip_sq = wp.float32(14400.0)
    v0_sq = wp.float32(16.2409)
    half_d0_rho_s_A = wp.float32(0.009242625)

    p_blade = p0 * (wp.float32(1.0) + wp.float32(3.0) * v_sq / u_tip_sq)
    v_norm_sq = v_sq / (wp.float32(2.0) * v0_sq)
    p_induced = pi * wp.sqrt(wp.max(wp.float32(0.0), wp.sqrt(wp.float32(1.0) + v_norm_sq * v_norm_sq) - v_norm_sq))
    p_parasite = half_d0_rho_s_A * v * v_sq

    if enable_accel != 0 and dt_s > wp.float32(1e-6):
        ax = (vx1 - vx0) / dt_s
        ay = (vy1 - vy0) / dt_s
        a_sq = ax * ax + ay * ay
        g = wp.float32(9.80665)
        kappa = wp.sqrt(wp.float32(1.0) + a_sq / (g * g))
        p_induced = p_induced * wp.pow(kappa, wp.float32(1.5))
        v0_sq_prev = vx0 * vx0 + vy0 * vy0
        delta_ke = wp.float32(0.5) * wp.float32(2.0) * (v_sq - v0_sq_prev)  # m = 2.0 kg
        p_ke = delta_ke / (wp.float32(0.85) * dt_s)
        return wp.max(wp.float32(0.0), p_blade + p_induced + p_parasite + p_ke)

    return p_blade + p_induced + p_parasite
```

#### 3. `rotary_energy.py` — Cận trên `steady_full_step_reserve_j` (`X4-C02`, `X4-C05`)
```python
def steady_full_step_reserve_j(
    dt_s: float,
    v_max_mps: float,
    p_tx_main_w: float,
    rx_power_w: float,
    idle_power_w: float,
    avionics_w: float = 15.0,
    ack_power_w: float = 0.0,
    ack_max_airtime_s: float = 0.0,
    a_max_mps2: float = 0.0,
    enable_accel_energy: bool = False,
) -> float:
    p_prop = zeng_propulsion_power_w(v_max_mps)
    if enable_accel_energy and a_max_mps2 > 0.0:
        kappa_max = math.sqrt(1.0 + (a_max_mps2 / 9.80665) ** 2)
        p_prop_hover_i = 88.6279 * (kappa_max ** 1.5 - 1.0)
        delta_ke_max = 0.5 * 2.0 * (v_max_mps ** 2) / (0.85 * max(dt_s, 1e-6))
        p_prop += p_prop_hover_i + delta_ke_max
    p_radio_main = max(p_tx_main_w, rx_power_w, idle_power_w)
    return (p_prop + avionics_w + p_radio_main) * dt_s + ack_power_w * ack_max_airtime_s
```

#### 4. `source_overlap_v383.py` — Union Airtime Mode-2 & Kênh RX Đa kênh (`X4-C02`, `X4-C12`)
- **`X4-C02`:** Trong vòng lặp quét các slice TX/ACK chồng lấp trên `rx`, cộng dồn `s.tx_union_airtime_us[e, rx] += dt` khi `rx_txing` (union của TX chính và ACK sidecar, không cộng trùng).
- **`X4-C12`:** Thay `rx_ch = ch_i` bằng `rx_ch = int(s.dsdv_purge_due[e, rx + 2 * n])` khi kiểm tra bận kênh tại bộ thu `rx` trong chế độ đa kênh, và cập nhật docstring/caveat tương ứng.

#### 5. `radio_energy_v383.py` — Thứ tự Kahan, Union Airtime & Live PA DC (`X4-C02`, `X4-C10`, `X4-C13`, `X4-C18`)
```python
# Trong kernel trừ năng lượng radio (Mode-1 & Mode-2):
# 1. X4-C02: Mode-2 dùng tx_union_airtime_us + kiểm tra tràn
union_us = s.tx_union_airtime_us[e, u]
if union_us < 0 or wp.float32(union_us) * wp.float32(1e-6) > dt_s + wp.float32(1e-5):
    union_us = wp.clamp(union_us, 0, int(dt_s * 1e6))
tx_s = wp.float32(union_us) * wp.float32(1e-6)
listen_s = wp.max(wp.float32(0.0), dt_s - tx_s)

# 2. X4-C13: PA DC live theo công suất phát hiện tại
pa_dc_live = wp.float32(0.5) + wp.float32(5.0) * net.tx_power_current[e]
debit_j = pa_dc_live * tx_s + ack_w * ack_s + rx_w * rx_s + idle_w * listen_s

# 3. X4-C10 & X4-C18: Tính Kahan trước, chốt actual sau, xóa comp khi pin <= 0
bat_before = s.battery_j[e, u]
res = _kahan_debit_battery_v386(bat_before, s.battery_comp[e, u], debit_j)
s.battery_j[e, u] = res[0]
s.battery_comp[e, u] = res[1]
actual_j = wp.max(wp.float32(0.0), bat_before - res[0])
s.step_radio_energy_j[e, u] = actual_j
if res[0] <= wp.float32(0.0):
    s.radio_alive[e, u] = wp.uint8(0)
```

#### 6. `one_hop_energy_ledger_v386.py` — Funded Idle Baseline & Bỏ Che Giấu Âm (`X4-C01`, `X4-C10`)
```python
# X4-C01: Chia tỷ lệ idle_exposure theo funded_fraction
nom_listen = max(float(nominal_listen_j[e, u]), 1e-12)
idle_share = (idle_w * listen_s) / nom_listen
funded_fraction = min(1.0, max(0.0, actual_radio_j / max(nominal_total_j, 1e-12)))
funded_idle_baseline_j = funded_fraction * idle_share * nominal_listen_j[e, u]

# X4-C10: Bỏ np.maximum(0.0, prop) che giấu lỗi bảo toàn năng lượng
propulsion_j = flight_j - avionics_j  # Nếu âm -> test bảo toàn phải bắt lỗi ngay lập tức
```

---

### WAVE 1 — Mission Loop, No-Shield, Hình học Vật cản/NFZ & Moving PHY (`P0/P1`)
*Thứ tự phụ thuộc: `mission_v80.py` → `mission_v80_shield.py` → `zhang_obstacle3_v332.py` & `zhang_no_shield_v284.py` → `mission_v288.py` → `roof_diffraction_v250.py` → `train_joint_radio_v345.py`.*

#### 7. `mission_v80.py` — Tham số, Validate An toàn, Reset & Moving PHY (`X4-C04`, `X4-C05`, `X4-C08`, `X4-C11`, `X4-C19`, `X4-C21`)
1. **`X4-C04` (Fix bẫy `validate()` ở cả A & B):**
   ```python
   swept_penalty_optin: bool | None = None
   # Trong GPUWorldV80Params.validate():
   if self.swept_penalty_optin is None:
       self.swept_penalty_optin = bool(self.zhang_reward_no_shield)
   if self.swept_penalty_optin and not self.zhang_reward_no_shield:
       raise ValueError("swept_penalty_optin=True requires zhang_reward_no_shield=True")
   ```
2. **`X4-C21` (`RESEARCH_DESIGN`):** Thêm `v288_use_gcs_belief: bool = True` vào `GPUWorldV80Params`; mặc định `True` trên `OneHopWorldV365` và `RadioListenWorldV345` (chỉ trả thưởng khi gói tin tới GCS `holder = 6`), cho phép đặt `False` khi chạy ablation tái lập Oracle Team Belief của Zhang (2024).
3. **`X4-C05` (`RESEARCH_DESIGN`):** Truyền `int(self.params.enable_accel_energy)` vào kernel lực đẩy và truyền `a_max_mps2`, `enable_accel_energy` vào `steady_full_step_reserve_j`.
4. **`X4-C08` (Moving PHY V330):** Trong vòng lặp 100 slice của `dynamic_phy_v330`:
   - Tại mỗi slice `slice_index`: cập nhật pose tại midpoint `fraction = (slice_index + 0.5) / 100.0`, gọi `reject_mac_overflow_v248` nếu tràn buffer, và tích lũy `rx_interf_energy[e, n + frame * n + rx]`.
   - Cuối bước (`fraction = 1.0`): gọi đầy đủ `predict_rf_pose_v330`, `compute_channel_gain_v67_unfailed`, và `apply_source_snapshot_policy_v330`.
5. **`X4-C11` & `X4-C19`:** Loại `preflight_retire_v383 != 0` khỏi `active_uav_seconds`; xóa sạch `tx_union_airtime_us`, `step_avionics_energy_j`, `uav_coll_mask`, `step_radio_energy_j`, `preflight_retire_v383` trong `_reset_with_device_mask`.

#### 8. `mission_v80_shield.py` — Dead UAV, Partial Step, Swept Pair, Avionics & Rollback (`X4-C03`, `X4-C04`, `X4-C11`, `X4-C15`, `X4-C18`)
1. **`X4-C03` & `X4-C11` & `X4-C18` (trong `_move_nominal_force_v284`):**
   - Bỏ điều kiện loại UAV chết khỏi va chạm; thêm kiểm tra `or failed[e] != 0`.
   - Khi `preflight == 0` và pin còn `avail_j < step_j`: tính `dt_eff = dt_s * wp.clamp(avail_j / wp.max(step_j, wp.float32(1e-12)), wp.float32(0.0), wp.float32(1.0))`, di chuyển theo `dt_eff`, ghi `step_avionics_energy_j[e, u] = avionics_w * dt_eff`, và gọi `_kahan_debit_battery_v386`.
2. **`X4-C04` (Swept `extra_pair` không trùng lặp):**
   - Trong `_zhang_penalty_v284`: ghi bitmask các cặp va chạm tức thời vào `uav_coll_mask[e, u]`.
   - Trong `_extra_swept_penalty_v306`: dùng `prev_mask = s.uav_coll_mask[e, u]` và `avail_mask = wp.uint8(63) ^ prev_mask` (tránh toán tử `~` trên `uint8` trong Warp) để chỉ phạt các cặp mới phát sinh trong bước quét.
3. **`X4-C15` (Rollback `step_radio_energy_j` tại chỗ khi `phys_fail != 0`):**
   - Trong `_move_v80_open`: nếu `phys_fail[e] != 0`, đặt `step_radio_energy_j[e, u] = wp.float32(0.0)` tại chỗ trước khi hoàn pin, không cấp phát thêm buffer phụ.

#### 9. `zhang_obstacle3_v332.py` & `zhang_no_shield_v284.py` — Hình học 3D & Vector Thoát (`X4-C06`, `X4-C14`)
- **`X4-C06` (`zhang_obstacle3_v332.py`):**
  - Hợp nhất logic `_obstacle3_v385` cho cả DSDV và Neighbor82.
  - Khi UAV nằm trong hình hộp tòa nhà (`nearest_x == x and nearest_y == y` và `z < rect_building_height_m`): dùng vector thoát **hướng ra ngoài (Fix B)**:
    ```python
    pen_x = wp.min(x - bx0, bx1 - x)
    pen_y = wp.min(y - by0, by1 - y)
    if pen_x <= pen_y:
        edx = pen_x if x >= cx else -pen_x
        edy = wp.float32(0.0)
    else:
        edx = wp.float32(0.0)
        edy = pen_y if y >= cy else -pen_y
    ```
  - Feature chuẩn hóa liên tục `(radius / map_size, 0.0, 0.0)` thay cho `(1, 1, 1)`; xếp hạng theo `sdist`; hỗ trợ `building_nfz_2d` và `rect_building_height_m`.
- **`X4-C14` (`zhang_no_shield_v284.py`):** Tham số hóa `map_size_m`, `building_nfz_2d`, `rect_building_height_m` đồng bộ với `zhang_obstacle3_v332.py`.

#### 10. `mission_v288.py`, `roof_diffraction_v250.py` & `train_joint_radio_v345.py` (`X4-C07`, `X4-C09`, `X4-C13`, `X4-C20`, `X4-C21`)
- **`X4-C07` (`mission_v288.py`):** Chỉ gán `above[e, c] = wp.uint8(1)` bên trong `if currently_above and above[e, c] == 0:`.
- **`X4-C20` (`mission_v288.py`):** Bổ sung AoI decay theo `dt_s` cho các ô không được quan sát.
- **`X4-C21` (`mission_v288.py`):** Trong `_compute_zhang_reward_v288`, chọn `holder = 6 if use_gcs_belief != 0 else u` khi đọc `net.ledger_gen[e, holder, u, c]`.
- **`X4-C09` (`roof_diffraction_v250.py`):** Dùng khoảng cách nghiêng 3D `d3d`, hệ số chiếu vuông góc `cos_theta = d2d / wp.max(d3d, 1e-6)`, `h_perp = (roof - z - t * dz) * cos_theta`, và áp dụng suy hao xuyên nhà `60.0 dB` khi `t0 <= 0.0 and t1 >= 1.0 and wp.min(z0, z1) < roof`.
- **`X4-C13` (`train_joint_radio_v345.py`):** Đọc trực tiếp `step_radio_energy_j` trong `_frame_radio_energy_j_per_world`.

---

### WAVE 2 — Các Kernel Legacy & UavNetSim CPU (`P2/P3`)
*Thứ tự phụ thuộc: `mission_v79_kernels.py` → `UavNetSim/energy/energy_model.py`.*

#### 11. `mission_v79_kernels.py` — Legacy Pro-rata, Unit Counter & `_move_v79` (`X4-C16`, `X4-C18`, `X4-C20`)
- **`X4-C16` & `X4-C18`:** Thay 5 khối trừ pin legacy bằng `_kahan_debit_battery_v386` kết hợp pro-rata `dt_eff` khi pin không đủ (giữ tổng số dòng `<= 492 LOC`).
- **`X4-C20`:**
  - Tại `_move_v79:228`: nhân `debit_j = power_w * dt_s` (trước đây thiếu `* dt_s`).
  - Giữ nguyên chữ ký 6 tham số của `_v232_unit_counter` (Fix A) và ủy quyền trực tiếp sang `_v240_unit_counter` để không làm gãy caller hiện hữu.

#### 12. `UavNetSim/energy/energy_model.py` — CPU EnergyModel (`X4-C17`)
- Đồng bộ cập nhật `power_breakdown` và `energy_monitor` theo đúng công suất tức thời và bước thời gian thực tế của `EnergyModel`.

---

## 4. MA TRẬN NON-MOCKED REGRESSION TESTS

Tất cả 21 bài test chạy trực tiếp trên `WarpParallelMissionV80`, `OneHopWorldV365`, `RadioListenWorldV345`, `roof_diffraction_v250`, và `UavNetSim.EnergyModel` (**không dùng `unittest.mock`**):

| Mã | Tên Test | Bất biến vật lý / Hành vi kiểm chứng |
| :--- | :--- | :--- |
| **X4-C01** | `test_x4_c01_funded_idle_baseline` | `funded_idle_baseline_j <= listen_j * (idle_nom / listen_nom)` và khớp tuyệt đối khi pin đủ. |
| **X4-C02** | `test_x4_c02_mode2_union_airtime_and_reserve` | `tx_union_airtime_us + listen_us == dt_us` khi có ACK sidecar chồng lấp; `steady_full_step_reserve_j >= actual_step_j`. |
| **X4-C03** | `test_x4_c03_partial_step_and_dead_uav_collision` | UAV cạn pin giữa bước chỉ bay theo `dt_eff`, vẫn tham gia va chạm, `failed[e] != 0` dừng toàn đội. |
| **X4-C04** | `test_x4_c04_swept_optin_validate_and_no_double_penalty` | `swept_penalty_optin=None` tự phân giải không crash khi `zhang_reward_no_shield=False`; cặp va chạm tức thời không bị phạt kép ở `_extra_swept_penalty_v306`. |
| **X4-C05** | `test_x4_c05_enable_accel_energy_gpu_cpu_parity` | Tăng tốc `(32,0)->(40,0) m/s`: `False` trừ `721.94 J`, `True` trừ `1387.02 J` khớp CPU trong `0.1 J`. |
| **X4-C06** | `test_x4_c06_obstacle3_outward_vector_and_continuous` | UAV bên trong tòa nhà nhận vector thoát hướng ra ngoài (`dot(grad, to_center) < 0`); feature bán kính liên tục khác `(1,1,1)`. |
| **X4-C07** | `test_x4_c07_v288_unlatch_above_threshold` | `above[e, c]` hạ về `0` khi mật độ rơi xuống dưới ngưỡng và kích hoạt lại thưởng khi vượt ngưỡng lần 2. |
| **X4-C08** | `test_x4_c08_moving_phy_v330_slice_and_end_sync` | Midpoint `(s+0.5)/100.0`, `rx_interf_energy` khác 0 khi `dynamic_phy_v330=1`, pose/gain cuối bước khớp `fraction=1.0`. |
| **X4-C09** | `test_x4_c09_roof_diffraction_3d_slant_and_indoor` | Suy hao nhiễu xạ khớp ITU-R P.526-16 3D slant; tia xuyên hoàn toàn trong nhà cộng `60.0 dB`. |
| **X4-C10** | `test_x4_c10_energy_conservation_no_masking` | `|drain_j - (flight_j + radio_actual_j + retired_j)| <= 1e-4 J` ở pin `220 kJ` và bước cạn pin; không che `propulsion_j < 0`. |
| **X4-C11** | `test_x4_c11_step_avionics_and_active_seconds` | `step_avionics_energy_j == avionics_w * dt_eff`; `preflight_retire_v383 != 0` không cộng vào `active_uav_seconds`. |
| **X4-C12** | `test_x4_c12_multichannel_rx_busy_channel` | Kênh bận tại `rx` đọc đúng `dsdv_purge_due[e, rx + 2*n]` thay vì `ch_i`. |
| **X4-C13** | `test_x4_c13_pa_dc_live_and_frame_radio_energy` | `pa_dc_live` tỷ lệ theo `tx_power_current[e]`; `_frame_radio_energy_j_per_world` khớp `step_radio_energy_j`. |
| **X4-C14** | `test_x4_c14_no_shield_map_size_and_nfz_params` | Thay đổi `map_size_m`, `rect_building_height_m`, `building_nfz_2d` phản ánh đúng vào khoảng cách & phạt NFZ. |
| **X4-C15** | `test_x4_c15_phys_fail_rollback_step_radio_energy` | Khi `phys_fail != 0`, `step_radio_energy_j` được rollback về `0.0` và pin khôi phục nguyên vẹn. |
| **X4-C16** | `test_x4_c16_legacy_v79_prorata_step` | 5 kernel legacy trên `mission_v79_kernels.py` thực hiện đúng pro-rata `dt_eff` khi pin thấp. |
| **X4-C17** | `test_x4_c17_uavnetsim_cpu_energy_model_breakdown` | `UavNetSim.EnergyModel` cập nhật nhất quán `power_breakdown` và `energy_monitor`. |
| **X4-C18** | `test_x4_c18_battery_comp_zero_at_depletion` | `battery == 0.0 => battery_comp == 0.0` và `radio_alive == 0` trên 100% kernel lực đẩy và radio. |
| **X4-C19** | `test_x4_c19_reset_clears_all_v386_buffers` | Sau `_reset_with_device_mask`, mọi buffer V383/V384/V386 của env reset bằng `0`. |
| **X4-C20** | `test_x4_c20_v79_dt_s_and_v232_6arg_and_aoi_decay` | `_move_v79:228` nhân đúng `dt_s`; `_v232_unit_counter` nhận đủ 6 arg; AoI tăng/suy giảm đúng theo `dt_s`. |
| **X4-C21** | `test_x4_c21_belief_source_switch_gcs_vs_oracle` | Đội im lặng (`discrete=0`): `v288_use_gcs_belief=True` cho thưởng `0.0`; `False` (Oracle) cho thưởng dương Zhang-2024. |
