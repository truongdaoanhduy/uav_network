# KẾ HOẠCH TỔNG HỢP SỬA LỖI V387 — DOMAIN Y4 (DUAL-FIX SYNTHESIZER)
**(Mission Dynamics, Obstacles, NFZ/No-Shield, Energy Conservation & Moving PHY)**

- **Nguồn sự thật duy nhất (Arbiter Report):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v387_arbiter_reports/domainY4_arbiter.md`
- **Đối chiếu thiết kế:** `domainY4_fixA.md` (Fix Architect A) & `domainY4_fixB.md` (Fix Architect B)
- **Mã nguồn kiểm chứng V387 (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v387/V387_FULL_SOURCE_97_ISSUE_CPU_EVIDENCE_20261210/SOURCE`
- **Tổng số mục hợp nhất:** **21/21 mục được Arbiter chấp thuận** (`Y4-C01`..`Y4-C21`), phân tách thành:
  - **Nhóm `CODE_BUG` (19 lỗi):** `Y4-C01`..`Y4-C04`, `Y4-C06`..`Y4-C20` (trong đó 15 lỗi thuộc `ACTIVE_NEIGHBOR82`/`SHARED_CORE` và 4 lỗi thuộc `LEGACY`).
  - **Nhóm `RESEARCH_DESIGN` (2 mục):** `Y4-C05` (`HIGH`), `Y4-C21` (`CRITICAL`) — đóng gói thành cờ ablation opt-in tường minh.
- **Mục bị bác bỏ (`ARBITER_REJECTED`):** `Y4-R01` (`Y4-A-17`), `Y4-R02` (`Y4-A-18`), `Y4-R03` (tiểu mục `uav_mass_kg=2.0 vs 1.0` trong `Y4-B-13`) — **loại bỏ hoàn toàn**.

---

## 1. BẢNG ĐỐI CHIẾU FIX A vs FIX B & PHÂN GIẢI XUNG ĐỘT

| ID | Mức độ | Bug_Class | Reachability | So sánh Fix A vs Fix B & Quyết định hợp nhất tối ưu |
| :--- | :--- | :--- | :--- | :--- |
| **Y4-C01** | `HIGH` | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | **Đồng thuận cao.** Cả A & B đều đưa logic lọc sau preflight (`~retired_mask`), nhân `dt_s` cho `active_uav_seconds`, và tách `avionics_sense_j` khỏi `prop` vào `one_hop_energy_ledger_v386.py` để giữ `train_one_hop_power_v365.py <= 500 LOC`. **Chọn cấu trúc hàm `post_preflight_active_mask` của B** kết hợp đầy đủ field trả về (`propulsion_only_j`, `avionics_sense_j`, `active_uav_seconds`, giữ nguyên `flight_j` cho ABI cũ). |
| **Y4-C02** | `HIGH` | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | **Đồng thuận kiến trúc.** Cả hai thêm `tx_union_airtime_us` vào `NetworkBuffersV67` (`state_v67.py`), tích lũy trong `source_overlap_v383.py`, và dùng cho `listen_s` / `non_tx_s` ở Mode-2. Với `steady_full_step_reserve_j` (`rotary_energy.py`), **hợp nhất công thức A + B**: bao phủ `max(rf_pa_dc_power_w(tx_power_w), radio_rx_power_w)` + `ack_cap * rf_pa_dc_power_w(eff_ack_w)`. |
| **Y4-C03** | `HIGH` | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | **Đồng thuận 100%.** Truyền `failed` vào `_zhang_penalty_v284` và `_extra_swept_penalty_v306`; giữ UAV `j` đã cạn pin (`battery[e, j] <= 0.0`) làm vật cản tĩnh khi `i` còn sống; cắt bước di chuyển theo tỷ lệ `alpha = clamp(avail_j / step_j, 0, 1)` khi `preflight=False`. |
| **Y4-C04** | `HIGH` | `CODE_BUG` | `SHARED_CORE` | **Khác biệt chi tiết:** A dùng `end_coll_mask` + `swept_coll_mask` và `popcount`; B dùng bitmask `swept_pair_mask` trực tiếp không cần `popcount` (tương thích Warp mọi phiên bản). **Chọn bitmask của B** kết hợp `swept_penalty_optin: bool \| None = None` tự phân giải thành `bool(self.zhang_reward_no_shield)` trong `GPUWorldV80Params.validate()` (bật mặc định khi chạy No-Shield, không ảnh hưởng Shield). |
| **Y4-C05** | `HIGH` | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | **Khác biệt tổ chức module:** A gộp vào `energy_kahan_v387.py`; B tạo `rotary_energy_wp_v387.py` (~45 LOC). **Chọn gộp vào `energy_kahan_v387.py` (~68 LOC)** để giảm số file mới, đồng bộ với `Y4-C18` và đưa cả `mission_v80_shield.py` lẫn `mission_v79_kernels.py` xuống `<= 500 LOC`. Giữ `enable_accel_energy: bool = False` mặc định và cập nhật `steady_full_step_reserve_j`. |
| **Y4-C06** | `HIGH` | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | **Đồng thuận logic, khác cấu trúc file:** Cả hai tính `sdist` âm bên trong hộp chữ nhật, vector thoát tới cạnh gần nhất (xét `(hx, hy)`), bỏ qua khi `roof_height_m > 0 and z >= roof_height_m`, truyền `area_size_m` thay `1000.0`, và bật cho cả DSDV V365 lẫn Neighbor82. **Sửa trực tiếp trong `zhang_obstacle3_v332.py`** (163 -> ~185 LOC `<= 500`) thay vì tạo thêm file mới, giữ sentinel liên tục `(radius/map_size, 0.0, 0.0)` của A. |
| **Y4-C07** | `MEDIUM` | `CODE_BUG` | `SHARED_CORE` | **Bổ sung lẫn nhau:** B đề xuất `reject_mac_overflow_v248` trong mỗi slice và midpoint `(slice_index + 0.5) / 100.0`; A nhấn mạnh pha đồng bộ `fraction = 1.0` + `_update_phy(w["post_step_blocked"])` ở cuối bước. **Hợp nhất cả hai** trong `mission_v80.py`. |
| **Y4-C08** | `MEDIUM` | `CODE_BUG` | `SHARED_CORE` | **Xung đột nhỏ ở mức suy hao nội khối & `cos_theta`:** B đặt `30.0 dB` và quên nhân `cos_theta = d2d / d3d` vào `h_perp`; **A chuẩn xác hơn theo ITU-R P.526-16 §4.1** (`h_perp = (roof - z - t*dz) * (d2d / d3d)` và `INDOOR_BLOCKAGE_DB = 60.0`). **Chọn công thức ITU-R P.526-16 của A.** |
| **Y4-C09** | `MEDIUM` | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | **Đồng thuận 100%.** Thêm `blocked` (`post_step_blocked`) và `failed` vào `update_gcs_info_v387` (`gcs_information_gain_v387.py`), đặt `delta[e, c] = 0.0` và `return` sớm nếu `!= 0`. |
| **Y4-C10** | `HIGH` | `CODE_BUG` | `LEGACY` | **Đồng thuận 100%.** Chuyển `train_joint_radio_v345.py` sang dùng `decompose_step_energy_v386`, `funded_idle_baseline_v386`, `post_preflight_active_mask`, mẫu số `active_uav_seconds`, và cập nhật `caveat`. |
| **Y4-C11** | `HIGH` | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | **Đồng thuận 100%.** Trong `radio_energy_v383.py`, chạy Kahan **trước** rồi gán `actual = wp.max(0.0, bat_before - battery_post)`. Trong `one_hop_energy_ledger_v386.py`, kiểm tra `prop.min() < -1e-4` và trả về `min_propulsion_per_uav_j`; assert `unattributed_radio_j <= 1e-4` ở `train_one_hop_power_v365.py` và `moving_network_endurance_v372.py`. |
| **Y4-C12** | `MEDIUM` | `CODE_BUG` | `SHARED_CORE` | **Đồng thuận 100%.** Thêm `pa_static_w = 0.5` và `pa_slope = 5.0` vào `SimDimsV67`, thay toàn bộ `5.0e-6` trong `radio_energy_v383.py`, `event_finish_v383.py`, `events_v67.py`, `ack_power_v373.py` bằng `dims.pa_slope * 1.e-6`, và dùng `pa_dc_live = dims.pa_static_w + dims.pa_slope * net.tx_power_current[e]`. |
| **Y4-C13** | `MEDIUM` | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | **Đồng thuận 100%.** Tham số hóa `map_size_m` thay `1000.0` và kiểm tra `z >= rect_building_height_m` trong `_zhang_penalty_v284` & `_extra_swept_penalty_v306` (`zhang_no_shield_v284.py`). |
| **Y4-C14** | `MEDIUM` | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | **Đồng thuận 100%.** Khi `dims.source_multichannel != 0` trong `source_overlap_v383.py`, đọc `rx_ch = int(s.dsdv_purge_due[e, rx + 2 * n])` và chỉ lấy công suất của kênh đang nghe. |
| **Y4-C15** | `MEDIUM` | `CODE_BUG` | `LEGACY` | **Đồng thuận 100%.** Tách helper sang `energy_kahan_v387.py` để đưa `mission_v80_shield.py` từ `507` xuống `~480 LOC`; rollback `battery`, `battery_comp`, `step_radio_energy_j` và đặt `vel = 0` khi `phys_fail != 0` trong `_move_v80_open`; tham số hóa `map_size`, `margin`, `dt_s` ở `_safe_xy_v79` / `_pair_safe_v79`. |
| **Y4-C16** | `LOW` | `CODE_BUG` | `LEGACY` | **Đồng thuận 100%.** Dùng `_kahan_debit_battery_v387` cho `radio_listen_v345.py` (tỷ lệ `listen_j * (actual / joules)`), đồng bộ `dims.pa_slope` + xóa `comp=0` trên `hello_power_v337.py`, `data_power_v343.py`, `ack_power_v373.py`, `mission_energy_v252.py`. |
| **Y4-C17** | `LOW` | `CODE_BUG` | `LEGACY` | **Đồng thuận 100%.** Sửa `third_party/UavNetSim/energy/energy_model.py`: tách `power_breakdown(speed)`, sửa `energy_monitor()`, dùng công thức ổn định số và hằng số khớp `ZengBatteryConfig`. |
| **Y4-C18** | `HIGH` | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | **Đồng thuận 100%.** Gọi `_kahan_debit_battery_v387` tại cả 3 kernel đẩy (`zhang_no_shield_v284.py`, `mission_v80_shield.py`, `mission_v79_kernels.py`) và `radio_listen_v345.py` để tự động đặt `battery_comp[e, u] = 0.0` khi pin `<= 0.0`. |
| **Y4-C19** | `MEDIUM` | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | **Đồng thuận 100%.** Xóa theo `done_wp` toàn bộ buffer V383/V384 (`battery_pre_motion_v384`, `step_radio_energy_j`, `preflight_retire_v383`, `step_retired_writeoff_j`, `radio_listen_energy_j`, `tx_union_airtime_us`) trong `_reset_with_device_mask`. |
| **Y4-C20** | `HIGH` | `CODE_BUG` | `SHARED_CORE` | **Đồng thuận 100%.** Đặt mặc định `zhang_once_per_cell_v387 = True` trong `one_hop_world_v365.py:212`; thêm AoI decay `wp.exp(-eta * age)` vào `mission_v288.py`; nhân `* dt_s` tại `_move_v79` (`mission_v79_kernels.py:228`); chuyển `_v232_unit_counter` (6 arg) gọi `_v240_unit_counter` trong `random_scene_v230.py`. |
| **Y4-C21** | `CRITICAL` | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | **Đồng thuận kiến trúc.** Thêm cờ `zhang_oracle_team_belief: bool = False` vào `GPUWorldV80Params` (mặc định `False` => đọc sổ cái đã truyền tới GCS `holder = 6`; đặt `True` chỉ khi chạy ablation Oracle Zhang 2024 `holder = u`, kèm ghi nhận metadata). |

---

## 2. QUẢN TRỊ GIỚI HẠN `<= 500 LOC/FILE` TRÊN MÃ NGUỒN V387

Đo trực tiếp trên `SOURCE` V387 cho thấy 2 file đang vượt trần (`mission_v80_shield.py`: **507 LOC**, `mission_v79_kernels.py`: **537 LOC**) và 2 file sát trần (`train_one_hop_power_v365.py`: **494 LOC**, `events_v67.py`: **483 LOC**). Kế hoạch hợp nhất giải quyết triệt để như sau:

| File | LOC V387 | Thay đổi trong bản vá hợp nhất | LOC dự kiến | Trạng thái |
| :--- | :---: | :--- | :---: | :---: |
| `kernels/energy_kahan_v387.py` *(mới)* | 0 | Gom `_kahan_debit_battery_v387` (`C18`) + `_zeng_propulsion_power_gpu_v387` (`C05`) | ~68 | `<= 500` |
| `kernels/mission_v80_shield.py` | **507** | Thay khối Kahan/Zeng bằng `energy_kahan_v387.py`, sửa `C15, C18` | **~480** | `<= 500` |
| `kernels/mission_v79_kernels.py` | **537** | Thay các khối Kahan/Zeng lặp lại bằng `energy_kahan_v387.py`, sửa `C15, C16, C18, C20` | **~492** | `<= 500` |
| `scripts/gpu/train_one_hop_power_v365.py` | **494** | Chuyển logic `post_preflight_active_mask` & check `unattributed` sang `one_hop_energy_ledger_v386.py` | **~490** | `<= 500` |
| `scripts/gpu/one_hop_energy_ledger_v386.py` | 87 | Thêm `post_preflight_active_mask`, tách `avionics_sense_j`, check `prop.min()` (`C01, C02, C11`) | ~116 | `<= 500` |
| `kernels/events_v67.py` | **483** | Chỉ thay 4 hằng số `5.0e-6` bằng `dims.pa_slope * 1.e-6` (`C12`) | **483** | `<= 500` |
| `gpu/mission_v80.py` | 409 | Thêm `zhang_oracle_team_belief`, `swept_penalty_optin` auto-resolve, Moving PHY V330 (`C04, C07, C21`) | ~428 | `<= 500` |
| `gpu/mission_v79.py` | 453 | Truyền `pa_static_w`, `pa_slope` vào `SimDimsV67`, gọi `clear_v383` trong reset (`C12, C19`) | ~465 | `<= 500` |
| `gpu/zhang_no_shield_v284.py` | 210 | Sửa `C03, C04, C13, C18` | ~232 | `<= 500` |
| `gpu/zhang_obstacle3_v332.py` | 162 | Sửa trực tiếp `_obstacle3_v385` và mở cho cả DSDV V365 (`C06`) | ~185 | `<= 500` |

---

## 3. LỘ TRÌNH THỰC THI KHÔNG XUNG ĐỘT (WAVE 0 → WAVE 1 → WAVE 2 → RESEARCH_DESIGN)

### WAVE 0 — Nền tảng Bảo toàn Năng lượng, State & Helper Dùng chung (`CODE_BUG`, `P0`)
*Thứ tự áp dụng: `state_v67.py` → `energy_kahan_v387.py` → `rotary_energy.py` → `source_overlap_v383.py` → `radio_energy_v383.py` → `one_hop_energy_ledger_v386.py`.*

#### Bước 0.1: `research/zhang_xue/src/zhang_xue/gpu/state_v67.py` (`Y4-C02`, `Y4-C12`)
- Thêm `pa_static_w: float = 0.5` và `pa_slope: float = 5.0` vào `SimDimsV67`.
- Thêm `tx_union_airtime_us: wp.array2d(dtype=wp.int32)` vào `NetworkBuffersV67`.

#### Bước 0.2: `research/zhang_xue/src/zhang_xue/gpu/kernels/energy_kahan_v387.py` *(File mới, ~68 LOC)* (`Y4-C05`, `Y4-C18`)
```python
import warp as wp

@wp.func
def _kahan_debit_battery_v387(bat: float, comp: float, debit_j: float) -> wp.vec2:
    """Trừ pin chuẩn Kahan; trả về (new_bat, new_comp). Đặt comp=0 khi pin <= 0."""
    y = -debit_j - comp
    value = bat + y
    new_comp = (value - bat) - y
    if value <= 0.0:
        return wp.vec2(0.0, 0.0)
    return wp.vec2(value, new_comp)

@wp.func
def _zeng_propulsion_power_gpu_v387(
    vx0: float, vy0: float, vx1: float, vy1: float, dt_s: float, enable_accel: int
) -> float:
    """Zeng (2019) Eq. (12) + tùy chọn gia tốc/nghiêng lực đẩy Appendix A Eq. (69)."""
    v_sq = vx1 * vx1 + vy1 * vy1
    v = wp.sqrt(v_sq)
    p0 = 79.85625
    pi = 88.6279
    x = v_sq / (2.0 * 16.2409)
    p_blade = p0 * (1.0 + 3.0 * v_sq / 14400.0)
    p_ind = pi * wp.sqrt(1.0 / (wp.sqrt(1.0 + x * x) + x))
    p_par = 0.01848525 * v * v_sq
    if enable_accel != 0 and dt_s > 1.0e-6:
        ax = (vx1 - vx0) / dt_s
        ay = (vy1 - vy0) / dt_s
        kappa = wp.sqrt(1.0 + (ax * ax + ay * ay) / (9.80665 * 9.80665))
        p_ind = p_ind * wp.pow(kappa, 1.5)
        v0_sq = vx0 * vx0 + vy0 * vy0
        p_ke = 0.5 * 2.0 * (v_sq - v0_sq) / (0.85 * dt_s)
        return wp.max(0.0, p_blade + p_ind + p_par + p_ke)
    return p_blade + p_ind + p_par
```

#### Bước 0.3: `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py` (`Y4-C02`, `Y4-C05`)
```python
def steady_full_step_reserve_j(
    v_max_mps: float, dt_s: float, tx_power_w: float,
    cfg: ZengBatteryConfig = ZengBatteryConfig(),
    ack_power_w: float = 0.0, ack_cap: int = 2, rx_power_w: float = 0.25,
    a_max_mps2: float = 0.0, enable_accel_energy: bool = False,
) -> float:
    v = float(v_max_mps)
    p_blade = cfg.p0_w * (1.0 + 3.0 * (v / cfg.u_tip_mps) ** 2)
    p_par = 0.5 * cfg.d0 * cfg.rho * cfg.s * cfg.area_m2 * (v ** 3)
    p_ind = cfg.pi_w
    if enable_accel_energy and a_max_mps2 > 0.0:
        kappa_max = math.sqrt(1.0 + (a_max_mps2 / 9.80665) ** 2)
        p_ind = cfg.pi_w * (kappa_max ** 1.5)
        p_par += 0.5 * 2.0 * (v ** 2) / (0.85 * max(dt_s, 1e-6))
    eff_ack_w = float(ack_power_w) if float(ack_power_w) > 0.0 else float(tx_power_w)
    worst_radio_w = (
        max(rf_pa_dc_power_w(tx_power_w), float(rx_power_w))
        + float(max(0, ack_cap)) * rf_pa_dc_power_w(eff_ack_w)
    )
    return float(dt_s) * (p_blade + p_ind + p_par + cfg.avionics_w + worst_radio_w)
```

#### Bước 0.4: `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py` (`Y4-C02`, `Y4-C14`)
- **`Y4-C02`:** Khi `rx_txing` là `True` trong vòng lặp slice chồng lấp, cộng dồn `s.tx_union_airtime_us[e, rx] += dt`.
- **`Y4-C14`:** Thay nhánh `wp.max` khi `dims.source_multichannel != 0`:
```python
if dims.source_multichannel == 0:
    busy_rf_w = p_ch1 + p_ch6 + p_ch11
else:
    rx_ch = int(s.dsdv_purge_due[e, rx + 2 * n])
    busy_rf_w = p_ch1 if rx_ch == SOURCE_CH_0 else (p_ch6 if rx_ch == SOURCE_CH_1 else p_ch11)
```

#### Bước 0.5: `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py`, `event_finish_v383.py`, `events_v67.py`, `ack_power_v373.py` (`Y4-C02`, `Y4-C11`, `Y4-C12`)
- Thay toàn bộ hằng `5.0e-6` bằng `dims.pa_slope * 1.e-6`.
- Trong `radio_energy_v383.py`:
  1. Mode-2 dùng `tx_union_s = wp.min(dt_s, wp.max(0.0, float(net.tx_union_airtime_us[e, u]) * 1.e-6))` để tính `listen_s = wp.max(0.0, dt_s - tx_union_s)`.
  2. Dùng `pa_dc_live = dims.pa_static_w + dims.pa_slope * net.tx_power_current[e]` cho TX chính.
  3. Gọi `_kahan_debit_battery_v387(bat_before, comp[e, u], joules)` **trước**, sau đó mới gán `actual[e, u] = wp.max(0.0, bat_before - battery[e, u])` và tính `funded_fraction`.

#### Bước 0.6: `scripts/gpu/one_hop_energy_ledger_v386.py` + `train_one_hop_power_v365.py` + `moving_network_endurance_v372.py` (`Y4-C01`, `Y4-C02`, `Y4-C11`)
- Trong `one_hop_energy_ledger_v386.py`:
  - Thêm `post_preflight_active_mask(world, battery_pre)` loại `preflight_retire_v383 != 0`.
  - Ở `funded_idle_baseline_v386`: đọc `tx_union_airtime_us` khi `route_mode == 2`.
  - Siết ngưỡng kiểm tra `if bool((prop < -1e-4).any()): raise RuntimeError(...)`, tách `avionics_sense_j` (`15.0 + sensor_power_w`) và `pure_flight_j`, trả thêm `min_propulsion_per_uav_j` và `active_uav_seconds = float(active_post.sum()) * float(world.params.dt_s)`.
- Trong `train_one_hop_power_v365.py`: chuyển `powered_sample_v387` xuống sau preflight dùng `active_post_t`, ghi nhận `energy_propulsion_only_j`, `energy_avionics_sense_j`, `active_uav_seconds`, và assert `ledger['unattributed_radio_j'] <= 1e-4` (tương tự ở `moving_network_endurance_v372.py`).

---

### WAVE 1 — Mission Loop, No-Shield, Hình học Vật cản/NFZ, Moving PHY & GCS Info (`CODE_BUG`, `P0/P1`)
*Thứ tự áp dụng: `mission_v79.py` & `mission_v80.py` → `mission_v80_shield.py` → `zhang_no_shield_v284.py` → `zhang_obstacle3_v332.py` → `mission_v288.py` → `roof_diffraction_v250.py` → `gcs_information_gain_v387.py` → `one_hop_world_v365.py`.*

#### Bước 1.1: `mission_v79.py` & `mission_v80.py` (`Y4-C04`, `Y4-C07`, `Y4-C12`, `Y4-C19`)
1. **`mission_v79.py`:** Truyền `pa_static_w`, `pa_slope` vào `SimDimsV67`. Trong `_reset_with_device_mask`, xóa có chọn lọc theo `done_wp` toàn bộ buffer V383/V384 (`step_radio_energy_j`, `step_retired_writeoff_j`, `battery_pre_motion_v384`, `preflight_retire_v383`, `radio_listen_energy_j`, `tx_union_airtime_us`).
2. **`mission_v80.py` (`Y4-C04`):** Đặt `swept_penalty_optin: bool | None = None` và tự phân giải `if self.swept_penalty_optin is None: self.swept_penalty_optin = bool(self.zhang_reward_no_shield)` trong `validate()`.
3. **`mission_v80.py` (`Y4-C07` Moving PHY V330):** Trong `_network_moving_phy_v330`:
   - Mỗi slice `range(100)`: gọi `reject_mac_overflow_v248` ngay sau `n.step(...)`, và truyền `float((slice_index + 0.5) / 100.0)` vào `predict_rf_pose_v330`.
   - Sau vòng lặp (`fraction = 1.0`): đồng bộ vị trí cuối bước và gọi `self._update_phy(w["post_step_blocked"])`.

#### Bước 1.2: `mission_v80_shield.py` (`Y4-C15`, `Y4-C18` — giảm xuống `~480 LOC`)
- Thay toàn bộ khối Kahan và công suất đẩy lặp lại bằng `_kahan_debit_battery_v387` và `_zeng_propulsion_power_gpu_v387`.
- Trong `_move_v80_open`: khi `phys_fail != 0`, đặt `vel = 0`, hoàn tác `battery`, `battery_comp`, và `step_radio_energy_j = 0.0` trước khi trả về.

#### Bước 1.3: `zhang_no_shield_v284.py` (`Y4-C03`, `Y4-C04`, `Y4-C13`, `Y4-C18`)
1. **`Y4-C03`:** Thêm `failed: wp.array(dtype=wp.uint8)` vào `_zhang_penalty_v284` và `_extra_swept_penalty_v306` (`if blocked[e] != 0 or failed[e] != 0: return`); bỏ `or battery[e, j] <= 0.0` ở vòng trong `j` để UAV cạn pin trở thành vật cản tĩnh; trong `_move_nominal_force_v284`, khi `step_j > battery[e, u] > 0.0`, nhân quãng đường với `alpha = wp.clamp(battery[e, u] / step_j, 0.0, 1.0)`.
2. **`Y4-C04`:** Trong `_extra_swept_penalty_v306`, thay `extra_pair += 2` bằng bitmask 6-bit `swept_pair_mask` loại trừ các UAV đã vi phạm tại đầu mút để mỗi UAV chỉ bị phạt tối đa 1 lần mỗi bước.
3. **`Y4-C13`:** Tham số hóa `map_size_m` thay `1000.0` và bỏ qua va chạm tòa nhà khi `b_h > 0.0 and z_u >= b_h`.
4. **`Y4-C18`:** Gọi `_kahan_debit_battery_v387` trong `_move_nominal_force_v284`.

#### Bước 1.4: `zhang_obstacle3_v332.py` (`Y4-C06`)
- Trong `obstacle3_from_world_v332`: dùng `_obstacle3_v385` cho **cả** `neighbor82_v377=False` (DSDV V365) và `neighbor82_v377=True`; truyền `float(p.area_size_m)` và `float(p.rect_building_height_m)`.
- Trong `_obstacle3_v385`: khởi tạo sentinel liên tục `(radius / map_size, 0.0, 0.0)`; bỏ qua tòa nhà nếu `roof_height_m > 0.0 and z >= roof_height_m`; tính `sdist` có dấu (âm bên trong tòa nhà theo cạnh gần nhất `(hx, hy)` và trả vector thoát hướng ra ngoài thay cho vector tâm).

#### Bước 1.5: `roof_diffraction_v250.py` (`Y4-C08`)
- Tính `dist_3d = sqrt(dx*dx + dy*dy + dz*dz)` và `cos_theta = d2d / max(dist_3d, 1e-6)`.
- Nếu `t0 <= 0.0 and t1 >= 1.0 and min(z, z + dz) < roof`: trả `INDOOR_BLOCKAGE_DB = 60.0`.
- Trên cả Python và Warp (`_roof_edge_v250`, `_roof_loss_rect_v250`): dùng `d1 = dist_3d * t`, `d2 = dist_3d * (1.0 - t)` và `h_perp = (roof - z - t * dz) * cos_theta`.

#### Bước 1.6: `gcs_information_gain_v387.py` (`Y4-C09`)
- Truyền `b['post_step_blocked']` và `b['failed']` vào `update_gcs_info_v387`; đặt `delta[e, c] = 0.0` và `return` sớm khi `blocked[e] != 0 or failed[e] != 0`.

#### Bước 1.7: `one_hop_world_v365.py` & `mission_v288.py` (`Y4-C20`)
- Đặt mặc định `zhang_once_per_cell_v387 = True` trong `one_hop_world_v365.py:212`.
- Trong `mission_v288.py`: nhân `wp.exp(-eta * float(wp.max(0, int(ep_step[e]) - gen)))` khi `static_raw_count == 0 and ds_aoi_eta > 0.0`.

---

### WAVE 2 — Các Script & Kernel Legacy (`CODE_BUG`, `P2/P3`)
*Thứ tự áp dụng: `mission_v79_kernels.py` → `random_scene_v230.py` → `train_joint_radio_v345.py` → legacy radio kernels → `UavNetSim/energy/energy_model.py`.*

1. **`mission_v79_kernels.py` (`Y4-C15, Y4-C16, Y4-C18, Y4-C20`):**
   - Dùng `_kahan_debit_battery_v387` cho các kernel đẩy & legacy (rút gọn tổng file xuống `~492 LOC <= 500`).
   - Nhân `* dt_s` tại `_move_v79:228`; tham số hóa `dt_s, map_size, margin` ở `_safe_xy_v79` và `_pair_safe_v79`.
2. **`random_scene_v230.py` (`Y4-C20`):** Giữ chữ ký 6 tham số của `_v232_unit_counter` và ủy quyền trực tiếp sang `_v240_unit_counter`.
3. **`train_joint_radio_v345.py` (`Y4-C10`):** Thay `_frame_radio_energy_j_per_world` bằng `decompose_step_energy_v386`, truyền `radio_idle_baseline_j = funded_idle_baseline_v386(...)`, chia công suất theo `active_uav_seconds`, và sửa `caveat`.
4. **`radio_listen_v345.py`, `mission_energy_v252.py`, `hello_power_v337.py`, `data_power_v343.py`, `ack_power_v373.py` (`Y4-C16, Y4-C18`):** Dùng `_kahan_debit_battery_v387` và `dims.pa_slope * 1.e-6`.
5. **`third_party/UavNetSim/energy/energy_model.py` (`Y4-C17`):** Tách `power_breakdown(speed)`, sửa `energy_monitor()`, dùng công thức `induced` ổn định số và đồng bộ hằng số `ZengBatteryConfig`.

---

### NHÓM `RESEARCH_DESIGN` — CỜ ABLATION OPT-IN (`Y4-C05`, `Y4-C21`)

1. **`[Y4-C21]` (`CRITICAL`) — `zhang_oracle_team_belief: bool = False` (`mission_v80.py`, `mission_v288.py`):**
   - **Mặc định (`False`):** `mission_v288.py` đọc sổ cái đã truyền thành công tới GCS (`net.ledger_gen[e, 6, u, c]`, `holder = 6`), đảm bảo phần thưởng trinh sát gắn chặt với hiệu năng mạng 802.11 trên `OneHopWorldV365` / Neighbor82.
   - **Opt-in (`True`):** Khi chạy ablation tái lập cận trên lý tưởng của Zhang (2024), đặt `zhang_oracle_team_belief=True` (`holder = u`) và gắn nhãn metadata `"belief_reward_mode": "oracle_team_upper_bound"`.
2. **`[Y4-C05]` (`HIGH`) — `enable_accel_energy: bool = False` (`energy_kahan_v387.py`, `rotary_energy.py`, `mission_v79.py`, `mission_v80.py`):**
   - **Mặc định (`False`):** Dùng Zeng (2019) Eq. (12) bay ngang ổn định để giữ công bằng với baseline trước đó.
   - **Opt-in (`True`):** Kích hoạt số hạng nghiêng lực đẩy $\kappa = \sqrt{1 + (\|\mathbf{a}\|/g)^2}$ và động năng $\Delta KE / (\eta_{\text{prop}}\Delta t)$ đồng nhất trên GPU (`_zeng_propulsion_power_gpu_v387`) và `steady_full_step_reserve_j`.

---

## 4. DANH SÁCH NON-MOCKED REGRESSION TESTS (`tests/test_v387_domain_y4_invariants.py`)

Toàn bộ 21 bài test chạy trực tiếp trên `WarpParallelMissionV80`, `OneHopWorldV365`, `roof_diffraction_v250`, `gcs_information_gain_v387`, và `UavNetSim.EnergyModel` (**không dùng `unittest.mock`**):

| ID | Tên Test | Điều kiện & Khẳng định kiểm chứng |
| :--- | :--- | :--- |
| **Y4-C01** | `test_y4_c01_active_uav_seconds_and_avionics_split` | `dt_s=0.5`, 1 UAV bị preflight retire: `active_uav_seconds == 2.5`, `powered_sample_v387` loại UAV retire, `pure_flight_j + avionics_sense_j == flight_j`. |
| **Y4-C02** | `test_y4_c02_mode2_union_tx_and_reserve_bound` | `main_tx=850_000 us` + ACK sidecar chồng lấp `250_000 us` (`tx_union_airtime_us=850_000`): `listen_s == 0.15 s` và `steady_full_step_reserve_j >= actual_step_j`. |
| **Y4-C03** | `test_y4_c03_dead_uav_collision_failed_and_alpha_step` | UAV `j` hết pin vẫn gây phạt va chạm cho `i`; `failed[e]=1` dừng phạt; `preflight=False` chỉ dịch chuyển `alpha * v * dt_s`. |
| **Y4-C04** | `test_y4_c04_swept_linear_bitmask_and_optin_resolve` | 3 UAV cắt nhau tại tâm (`t=0.5 s`): `extra_pair == 3` (không phải `6`); `swept_penalty_optin=None` tự phân giải theo `zhang_reward_no_shield`. |
| **Y4-C05** | `test_y4_c05_accel_energy_optin_cpu_gpu_parity` | Tăng tốc `(32,0)->(40,0) m/s`: `False` trừ `721.94 J`, `True` trừ `1387.02 J` khớp CPU `< 0.1 J` và `<= reserve_j`. |
| **Y4-C06** | `test_y4_c06_obstacle3_3d_outward_and_dsdv` | Hộp dẹt `(hx=100, hy=10)`: điểm bên trong `(500, 505)` thoát theo `+y`, `sdist < 0`; `z=100 > 75 m` bỏ qua; `neighbor82_v377=False` chạy cùng logic. |
| **Y4-C07** | `test_y4_c07_v330_midpoint_overflow_freeze_and_sync` | Tràn ở slice giữa tick đóng băng `step_blocked` ngay lập tức; `rf_positions` cuối bước khớp `positions` (`< 1e-5`). |
| **Y4-C08** | `test_y4_c08_roof_diffraction_3d_slant_and_indoor` | Liên kết nội khối dưới mái trả `60.0 dB`; góc nâng `45°`/`60°` khớp ITU-R P.526-16 3D (`< 1e-4 dB`). |
| **Y4-C09** | `test_y4_c09_gcs_info_gain_skips_failed_and_blocked` | `failed[0]=1`: `gcs_information_gain_v387[0] == 0.0` và `gcs_min_u_v387[0]` giữ nguyên `1.0`. |
| **Y4-C10** | `test_y4_c10_joint_radio_v345_ledger_and_denominator` | `train_joint_radio_v345` khớp `step_radio_energy_j`, trừ `idle_baseline`, và chia công suất theo `active_uav_seconds`. |
| **Y4-C11** | `test_y4_c11_kahan_actual_and_per_uav_prop_check` | Tại `220_000 J` FP32: `actual == bat_before - bat_after` (`< 1e-6`); `prop = -5e-4` trên 1 UAV ném `RuntimeError`; assert `unattributed_radio_j <= 1e-4`. |
| **Y4-C12** | `test_y4_c12_pa_slope_dims_and_live_tx_power` | Đặt `pa_slope = 4.0`: GPU `step_radio_energy_j` khớp `decompose_step_energy_v386` sai số `< 1e-5 J`. |
| **Y4-C13** | `test_y4_c13_no_shield_3d_roof_and_map_size` | UAV bay tại `z=100 m` qua mái `75 m` nhận `0` phạt; `map_size_m=1500.0` tại `x=1200.0` nhận `0` phạt. |
| **Y4-C14** | `test_y4_c14_multichannel_rx_single_tuned_channel` | `source_multichannel=1`, `rx` nghe kênh `0`, phát trên kênh `1, 2` -> `rx_decoded_airtime_us == 0`. |
| **Y4-C15** | `test_y4_c15_shield_phys_fail_rollback_and_bounds` | Ép `phys_fail=1` sau TX: `battery == battery_pre`, `step_radio_energy_j == 0.0`, `vel == 0.0`; biên `map_size_m=1500` không kẹt ở `990`. |
| **Y4-C16** | `test_y4_c16_legacy_radio_listen_pro_rata` | `battery=0.05 J, listen_j=0.20 J` qua `apply_radio_listen_energy_v345` -> `radio_listen_energy_j == 0.05`. |
| **Y4-C17** | `test_y4_c17_uavnetsim_energy_model_parity` | `UavNetSim.EnergyModel` khớp `uav_step_energy_j` sai số `< 1e-6 J` và `power_breakdown()` không lỗi. |
| **Y4-C18** | `test_y4_c18_kahan_comp_zero_at_depletion` | Pin cạn về `0.0` trên cả 3 kernel đẩy và `radio_listen_v345.py` -> `battery_comp == 0.0` và `radio_alive == 0`. |
| **Y4-C19** | `test_y4_c19_selective_reset_clears_v383_v384_buffers` | Reset `done_wp=[1, 0]` xóa sạch 6 buffer năng lượng của env `0`, giữ nguyên env `1`. |
| **Y4-C20** | `test_y4_c20_dsdv_once_per_cell_aoi_dt_and_counter` | `make_one_hop_world_v365(neighbor82_v377=False)` có `zhang_once_per_cell_v387=True`; AoI decay khớp `exp(-eta * age)`; `_move_v79` nhân `dt_s`; `_v232_unit_counter` không XOR aliasing. |
| **Y4-C21** | `test_y4_c21_belief_source_gcs_vs_oracle_switch` | Đội im lặng (`discrete=0`): `zhang_oracle_team_belief=False` cho thưởng `0.0`; `True` cho thưởng dương Zhang-2024. |
