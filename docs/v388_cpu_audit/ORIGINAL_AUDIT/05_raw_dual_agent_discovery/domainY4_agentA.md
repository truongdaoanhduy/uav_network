# Báo Cáo Kiểm Toán Độc Lập V387 — Domain Y4 (Phase 1 Discovery Agent A)

- **Phạm vi kiểm toán:** Động lực học bay (Mission Dynamics), Vật cản (`_obstacle3_v385`), NFZ / No-Shield, Bảo toàn năng lượng Rotary + Radio (`one_hop_energy_ledger_v386.py`, `radio_energy_v383.py`, `energy_preflight_v383.py`, `rotary_energy.py`), Cảm biến 3D và Moving PHY (`V330`).
- **Mã nguồn kiểm toán (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v387/V387_FULL_SOURCE_97_ISSUE_CPU_EVIDENCE_20261210/SOURCE`
- **Tài liệu chuẩn đối chiếu:** Zhang et al. (2024, IEEE T-IV), Xue et al. (2026, *Electronics* 15:1875), Zeng et al. (2019, IEEE TWC).

## 1. Xác Minh Các Bản Vá V386 → V387 Thuộc Domain Y4

So sánh trực tiếp (`diff -rq` và `diff -u`) giữa V386 và V387 xác nhận các mục sau **ĐÃ ĐƯỢC VÁ ĐÚNG** trong V387:
1. **`funded_idle_baseline_v386` (`scripts/gpu/one_hop_energy_ledger_v386.py:73-85`) — `FIXED_IN_V387` (Prior `X4-A-01`):** Đã tính `requested_listen = idle_exposure + (rx_w - idle_w) * decoded_s`, `funded_fraction = clamp(listen / max(requested_listen, 1e-12), 0, 1)` và `exempt = min(listen, idle_exposure * funded_fraction)`. Kiểm chứng số tại `battery=0.15 J, joules=0.275 J`: `exempt = 0.098182 J == true_funded_idle` (`err = 0.00e+00`), đóng hoàn toàn lỗi miễn trừ lố 100% năng lượng RX decode.
2. **`ack_power_w <= 0` kế thừa công suất nền (`one_hop_energy_ledger_v386.py:28`) — `FIXED_IN_V387`:** `ack_rf = float(ack_power_w) if float(ack_power_w) > 0. else base_rf` đã khớp với `ack_tx_w_v383`.
3. **Chống reward-farming khám phá trong `mission_v288.py:84-88` — `FIXED_FOR_NEIGHBOR82_IN_V387` (Prior `X4-A-10`):** Bổ sung `zhang_once_per_cell_v387` (bật `True` cho Neighbor82 tại `train_one_hop_power_v365.py:142`) để chốt `above[e,c] = 1` vĩnh viễn trong episode, đồng thời giữ nguyên Zhang Eq. (28) khi `False`.
4. **Tính thuận nghịch FP32 tia–vật cản (`phy_v67.py:195-235`) — `FIXED_IN_V387`:** Sắp xếp đầu mút vật lý `(ax, ay, az) <= (bx1, by1, bz1)` cho **mọi** `obstacle_model_id` (kể cả UavNetSim A2A).

## 2. Bảng Tổng Hợp Phát Hiện Còn Mở & Mới Phát Sinh Trên V387 (18 Mục: 16 `CODE_BUG`, 2 `RESEARCH_DESIGN`)

| Mã lỗi | Mức độ | Reachability | V387_Status | Prior_V386_ID | Bug_Class | Tóm tắt ngắn |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Y4-A-01` | HIGH | `ACTIVE_NEIGHBOR82` | `NEW_V387` / `PARTIALLY_FIXED` | `X4-A-02` | `CODE_BUG` | `radio_energy_v383.py` vẫn lệch Kahan `comp` vs `actual`; `flight_j` có dấu (ngưỡng `-2e-3`/UAV) mâu thuẫn ngưỡng crash `-1e-3` ở `train_one_hop_power_v365.py:296`; `unattributed_radio_j` bị bỏ qua ở cả 2 caller |
| `Y4-A-02` | MEDIUM | `ACTIVE_NEIGHBOR82` | `NEW_V387` / `PARTIALLY_FIXED` | `X4-A-12` | `CODE_BUG` | `mission_v79.py:139` tách `self.pa_slope` cho ledger nhưng 4 kernel Warp vẫn hardcode `5.0e-6`; `debit_actual_radio_v383` trộn `pa_dc_w` với `tx_power_current`; `_frame_radio_energy_j_per_world` hardcode 1 W DC và thiếu ACK |
| `Y4-A-03` | MEDIUM | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | `X4-A-03` | `CODE_BUG` | Cả `active_uav_seconds` lẫn `powered_sample_v387` đều đếm cả UAV bị preflight-retire; `energy_flight_j` gộp avionics 15 W và thiếu `E_sense` |
| `Y4-A-04` | HIGH | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | `X4-A-04` | `CODE_BUG` | Sidecar ACK chồng lấp TX chính cộng dồn `total_us > dt_s`, phá vỡ bán song công và vượt trần `steady_full_step_reserve_j` |
| `Y4-A-05` | HIGH | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | `X4-A-05` | `CODE_BUG` | `battery_pre_motion_v384` bỏ qua UAV cạn pin làm vật cản, cho bay miễn phí bước cuối khi tắt preflight, và `_zhang_penalty_v284` thiếu kiểm tra `failed[e]` |
| `Y4-A-06` | HIGH | `SHARED_CORE` | `UNFIXED_IN_V387` | `X4-A-06` | `CODE_BUG` | `_extra_swept_penalty_v306` cộng `extra_pair += 2` vi phạm chỉ báo nhị phân mỗi UAV của Zhang Eq. (31) và đếm trùng với vi phạm đầu mút |
| `Y4-A-07` | HIGH | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | `X4-A-07` | `CODE_BUG` | Kernel động cơ Warp và `steady_full_step_reserve_j` bỏ qua công suất gia tốc Zeng 2019 (`-665.08 W` / `+94.1%` tại `32→40 m/s, a=8`) |
| `Y4-A-08` | MEDIUM | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | `X4-A-08` | `CODE_BUG` | `_obstacle3_v385` trộn khoảng cách biên với vector tâm không có `(hx, hy)` và hardcode `map_size=1000.0` |
| `Y4-A-09` | MEDIUM | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | `X4-A-09` | `CODE_BUG` | `_zhang_penalty_v284` / `_extra_swept_penalty_v306` hardcode AoI `[0, 1000]` và bỏ qua cao độ 3D `z` so với chiều cao tòa nhà `bh` |
| `Y4-A-10` | MEDIUM | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | `X4-A-11` | `CODE_BUG` | `_source_overlap_energy_v384` dùng `wp.max(p_ch1, p_ch6, p_ch11)` trên đa kênh thay vì kênh bộ thu đang nghe |
| `Y4-A-11` | MEDIUM | `SHARED_CORE` | `UNFIXED_IN_V387` | `X4-A-13` | `CODE_BUG` | Moving PHY V330 trễ pha `0.00..0.99`, `rf_positions` kẹt tại `t+0.99s`, bỏ qua `_update_phy` và áp gain decode-time lên nhiễu tích lũy |
| `Y4-A-12` | MEDIUM | `SHARED_CORE` | `UNFIXED_IN_V387` | `X4-A-14` | `CODE_BUG` | `roof_diffraction_v250.py` trả `0.00 dB` cho liên kết chôn hoàn toàn trong tòa nhà và sai lệch `+4.53 dB` ở góc nghiêng A2G 45° |
| `Y4-A-13` | MEDIUM | `SHARED_CORE` | `UNFIXED_IN_V387` | `X4-A-15` | `CODE_BUG` | Shield V80/V96 hardcode `[10, 990]` và `dt=1.0`; `_move_v80_open` thoát sớm khi `phys_fail != 0` không hoàn lại năng lượng radio đã trừ |
| `Y4-A-14` | LOW | `ACTIVE_NEIGHBOR82` | `NEW_V387` | — | `CODE_BUG` | `update_gcs_info_v387` không kiểm tra `failed[e]`/`post_step_blocked[e]`, làm đột biến `gcs_min_u_v387` và cộng dồn `gcs_info_gain_v387` trên thế giới thất bại |
| `Y4-A-15` | LOW | `LEGACY` | `UNFIXED_IN_V387` | `X4-A-16` | `CODE_BUG` | Kernel radio/nghỉ hưu legacy (`radio_listen_v345.py`, `mission_energy_v252.py`, `*power_v3*.py`) chưa đồng bộ pro-rata và quên reset `compensation` |
| `Y4-A-16` | LOW | `LEGACY` | `UNFIXED_IN_V387` | `X4-A-18` | `CODE_BUG` | `third_party/UavNetSim/energy/energy_model.py` không trừ năng lượng bay, hover power gấp `8.14×` Zeng 2019, `test()` crash |
| `Y4-A-17` | LOW | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | `X4-A-17` | `RESEARCH_DESIGN` | Che khuất cảm biến 3D chỉ bắn 1 tia tới tâm ô `(cx, cy, 0)` trên ô `50m × 50m` (shadow aliasing nhị phân) |
| `Y4-A-18` | INFO | `ACTIVE_NEIGHBOR82` | `VERIFIED_DESIGN` | `X4-A-19` | `RESEARCH_DESIGN` | Xác nhận đúng thiết kế bài báo: Euler bán ẩn `pos += v_new * dt` khớp Zhang Eq. (1); `zhang_once_per_cell_v387` tách rạch ròi Neighbor82 vs Zhang Eq. (28) |

---

## 3. Chi Tiết Các Phát Hiện Trên V387

### [Y4-A-01] `radio_energy_v383.py` vẫn lệch Kahan `comp[e,u]` vs `actual[e,u]`; `flight_j` có dấu tạo mâu thuẫn ngưỡng crash `-2e-3` vs `-1e-3`; `unattributed_radio_j` bị bỏ qua
- **Severity:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `NEW_V387` / `PARTIALLY_FIXED`
- **Prior_V386_ID:** `X4-A-02`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `scripts/gpu/one_hop_energy_ledger_v386.py:49-62`
  - `scripts/gpu/train_one_hop_power_v365.py:286-309`
  - `scripts/gpu/moving_network_endurance_v372.py:78-87`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:49-61`
- **Evidence:**
  ```python
  # scripts/gpu/one_hop_energy_ledger_v386.py:55-62
  prop=drain-radio-retired
  if bool((prop<-2e-3).any()) or bool(((radio+retired-drain)>2e-3).any()):
      raise RuntimeError(f'V386 unfunded radio/retirement debit: min_flight={prop.min()}')
  return dict(hello_j=float(hh.sum()),data_j=float(dd.sum()),ack_j=float(aa.sum()),
      listen_j=float(l.sum()),flight_j=float(prop.sum()),
      drain_j=float(drain.sum()),retired_j=float(retired.sum()),
      ...,unattributed_radio_j=float(unattributed.sum()))

  # scripts/gpu/train_one_hop_power_v365.py:296-297
  if not np.isfinite(propulsion_j) or propulsion_j < -1e-3:
      raise RuntimeError(f'V373 negative energy: propulsion={propulsion_j}; ...')
  ```
- **Root Cause:**
  1. **Mâu thuẫn ngưỡng mới phát sinh do `flight_j` có dấu:** V387 bỏ phép kẹp `np.maximum(0., prop)` ở dòng 59 để giữ đẳng thức đại số `prop.sum()`. Tuy nhiên `one_hop_energy_ledger_v386.py:56` cho phép từng UAV có `prop >= -2e-3` (tổng trên `6 × envs` UAV có thể âm tới `-0.012 × envs J`), trong khi `train_one_hop_power_v365.py:296` vẫn giữ ngưỡng crash cứng `propulsion_j < -1e-3` trên **tổng**. Bất kỳ bước nào có `prop ∈ (-2e-3, -1e-3)` (dù chỉ 1 UAV do làm tròn FP32/Kahan) sẽ lọt qua ledger nhưng lập tức crash trainer!
  2. **`radio_energy_v383.py` không đổi trong V387:** `actual[e,u] = wp.min(battery[e,u], joules)` vẫn không phản ánh phần bù Kahan `y = -joules - comp[e,u]` (tối đa `±0.0078125 J` ở mức `220 kJ`). Khi `comp < 0` và không có bước trừ propulsion sau đó, `prop = drain - actual` có thể đạt `-0.007 J < -2e-3` và crash.
  3. **`unattributed_radio_j` bị bỏ rơi:** `decompose_step_energy_v386` trả về `unattributed_radio_j` (dòng 62) cho trường hợp `tx_nom <= 1e-10` nhưng `0 < tx_funded <= 1e-4`, song cả `train_one_hop_power_v365.py` lẫn `moving_network_endurance_v372.py` đều không đọc hay cộng trường này vào tổng thành phần.
- **Repro/Proof:** Với `prop_per_uav = [[-0.0015, 0, 0, 0, 0, 0]]`: `decompose_step_energy_v386` thông qua kiểm tra (`-0.0015 >= -2e-3`) và trả về `flight_j = -0.0015`, ngay lập tức kích hoạt `RuntimeError('V373 negative energy')` tại `train_one_hop_power_v365.py:296`.

---

### [Y4-A-02] `mission_v79.py` tách `self.pa_slope` cho ledger nhưng 4 kernel Warp vẫn hardcode `5.0e-6`; `debit_actual_radio_v383` trộn `pa_dc_w` với `tx_power_current`; `_frame_radio_energy_j_per_world` hardcode 1 W DC
- **Severity:** `MEDIUM`
- **Reachability:** `ACTIVE_NEIGHBOR82` (Warp PA slope & `debit_actual_radio_v383`) / `LEGACY` (`train_joint_radio_v345.py`)
- **V387_Status:** `NEW_V387` / `PARTIALLY_FIXED`
- **Prior_V386_ID:** `X4-A-12`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:138-140`
  - `scripts/gpu/one_hop_energy_ledger_v386.py:29-30`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:32-37`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:89, 93`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:156, 160, 428, 432`
  - `scripts/gpu/train_joint_radio_v345.py:58-69`
- **Evidence:**
  ```python
  # mission_v79.py:138-140 & one_hop_energy_ledger_v386.py:29-30
  self.pa_slope = 1.0 / 0.20  # DC W per RF W; shared with energy ledgers
  slope=float(world.pa_slope)

  # radio_energy_v383.py:37 (vẫn hardcode 5.e-6 và trộn tx_power_current)
  joules+=(ack_tx_w_v383(dims,net.tx_power_current[e])-net.tx_power_current[e])*5.e-6*float(ack_us)
  ```
- **Root Cause:** V387 tách `self.pa_slope` khỏi hardcode `5.0` ở `one_hop_energy_ledger_v386.py:29`, nhưng lại **không** truyền `pa_slope` xuống các kernel Warp (`radio_energy_v383.py`, `event_finish_v383.py`, `events_v67.py`, `ack_power_v373.py`), tất cả vẫn hardcode `5.0e-6`. Ngoài ra `debit_actual_radio_v383` vẫn trộn `pa_dc_w` (`params.tx_power_w`) với `net.tx_power_current[e]`, và `_frame_radio_energy_j_per_world` trong `train_joint_radio_v345.py:66` vẫn hardcode `1.0 W` DC (`us*1e-6`) và bỏ qua `ack_power_w_v373`.
- **Impact:** Nếu `world.pa_slope` được thay đổi theo phần cứng PA khác (`eta_pa != 0.20`), ledger và kernel Warp lập tức lệch pha và crash kiểm tra cân bằng `tx_scale`; `train_joint_radio_v345.py` tính sai năng lượng ACK khi `ack_power_w != 0.1 W`.

---

### [Y4-A-03] Cả `active_uav_seconds` lẫn `powered_sample_v387` đều đếm cả UAV bị preflight-retire; `energy_flight_j` gộp avionics 15 W và thiếu `E_sense`
- **Severity:** `MEDIUM`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `UNFIXED_IN_V387`
- **Prior_V386_ID:** `X4-A-03`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `scripts/gpu/train_one_hop_power_v365.py:264-275, 306-312`
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:44`
- **Evidence:**
  ```python
  # scripts/gpu/train_one_hop_power_v365.py:264-274, 311
  active=obs[...,9].detach().cpu()>.5
  ...
  sh,sd,na,mh,md=powered_sample_v387(h,d,active)
  power_hello_sum+=sh;power_data_sum+=sd
  sum_fields['power_active_samples']+=na
  ...
  sum_fields['active_uav_seconds']+=int((battery_pre>0).sum())
  ```
- **Root Cause:** Một UAV có `0 < battery_pre < full_step_reserve_j` vẫn có `obs[..., 9] > 0.5` (`active == True`) trước khi `step_radio_power` chạy, nhưng ngay đầu bước đó nó bị `mute_unfunded_v252` tắt radio và `commit_retirement_v383` xóa pin về `0` (không truyền, không bay). Việc dùng `active` trước preflight cho `powered_sample_v387` và `(battery_pre > 0).sum()` cho `active_uav_seconds` đều tính gộp UAV nghỉ hưu vào mẫu số hoạt động. Đồng thời, phương trình $E_{\text{total}} = E_{\text{fly}} + E_{\text{comm}} + E_{\text{sense}}$ vẫn thiếu thành phần `E_sense` tường minh và `energy_flight_j` gộp cả 15 W avionics.
- **Impact:** Sai lệch `mean_p_hello_w`, `mean_p_data_w`, `active_uav_seconds` ở bước nghỉ hưu của mỗi UAV; không tách được năng lượng cảm biến.

---

### [Y4-A-04] Sidecar ACK chồng lấp TX chính cộng dồn tuyến tính `total_us`, phá vỡ giới hạn bán song công (`tx_airtime > dt_s`) và vượt trần `steady_full_step_reserve_j`
- **Severity:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `UNFIXED_IN_V387`
- **Prior_V386_ID:** `X4-A-04`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:3-4, 25-45`
  - `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:45-53`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:161-166`
- **Evidence:** `radio_energy_v383.py` và `rotary_energy.py` không thay đổi giữa V386 và V387. Airtime sidecar ACK vẫn cộng dồn tuyến tính vào `total_us = net.tx_airtime[e,u]`, có thể vượt `1_000_000 us` (`dt_s = 1.0 s`), tính tiền PA DC hai lần cho khoảng chồng lấp, trừ lố `listen_s`, và vượt trần dự phòng radio `dt_s * rf_pa_dc_power_w(0.5) = 3.0 J` của `steady_full_step_reserve_j`.

---

### [Y4-A-05] `battery_pre_motion_v384` bỏ qua UAV cạn pin như vật cản vật lý, cho bước bay cuối miễn phí khi tắt preflight, và `_zhang_penalty_v284` thiếu kiểm tra `failed[e]`
- **Severity:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `UNFIXED_IN_V387`
- **Prior_V386_ID:** `X4-A-05`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:21-50, 66, 73, 98-106, 141, 146, 183-185`
  - `scripts/gpu/moving_network_endurance_v372.py:39-40`
- **Evidence:** `zhang_no_shield_v284.py` không đổi trong V387: (1) dòng 99 và 184 bỏ qua `j` nếu `battery[e,j] <= 0.0`, trái với hợp đồng UAV cạn pin là vật cản tĩnh ở `flight_safety_energy.py:375-376`; (2) khi `energy_full_step_preflight=False`, UAV còn `0.001 J` vẫn bay đủ 1 s (`~170–700 J`) miễn phí; (3) `_zhang_penalty_v284` chỉ kiểm tra `blocked[e]`, thiếu `failed[e]`.

---

### [Y4-A-06] `_extra_swept_penalty_v306` cộng `extra_pair += 2` vi phạm chỉ báo nhị phân mỗi UAV của Zhang Eq. (31) và đếm trùng với vi phạm đầu mút
- **Severity:** `HIGH`
- **Reachability:** `SHARED_CORE`
- **V387_Status:** `UNFIXED_IN_V387`
- **Prior_V386_ID:** `X4-A-06`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:183-210`
- **Evidence:** Dòng 201 cộng `extra_pair += 2` cho mỗi cặp `(i, j)` cắt nhau mà không theo dõi bitmask từng UAV, khiến 3 UAV giao nhau tại giữa bước bị tính `extra_pair = 6` (`-180` điểm) thay vì tối đa `3` (`-90` điểm), đồng thời phạt trùng nếu UAV đã vi phạm đầu mút với một UAV thứ ba trong `_zhang_penalty_v284`.

---

### [Y4-A-07] Các kernel động cơ Warp và `steady_full_step_reserve_j` bỏ qua công suất gia tốc Zeng 2019 (`-665.08 W` / `+94.1%` tại `32→40 m/s, a=8`)
- **Severity:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `UNFIXED_IN_V387`
- **Prior_V386_ID:** `X4-A-07`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:38-44`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:462-469`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:221-228`
  - `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:45-81`
- **Evidence:** Cả 3 kernel Warp và `steady_full_step_reserve_j` chỉ dùng `P(v_new)` bay đều, bỏ qua hệ số nghiêng lực đẩy $\kappa = \sqrt{1+(\|a\|/g)^2}$ và động năng $\Delta KE/(\eta_{\text{prop}}\Delta t)$ đã có trong `zeng_propulsion_power_with_accel_w` (`706.94 W` vs `1372.02 W` tại `32→40 m/s, a=8 m/s^2`, thiếu `665.08 W` / `+94.1%`).

---

### [Y4-A-08] `_obstacle3_v385` trộn khoảng cách biên với vector tâm không có `(hx, hy)` và hardcode `map_size=1000.0`
- **Severity:** `MEDIUM`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `UNFIXED_IN_V387`
- **Prior_V386_ID:** `X4-A-08`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:82-136, 158-161`
- **Evidence:** Không đổi trong V387: xuất `(sqrt(best_edge2)/1000, (x-cx)/1000, (y-cy)/1000)` không kèm `(hx, hy)` nên không khôi phục được hướng tường gần nhất; dòng 160 hardcode `1000.0` thay vì `p.map_size_m`.

---

### [Y4-A-09] `_zhang_penalty_v284` và `_extra_swept_penalty_v306` hardcode biên AoI `[0, 1000]` và bỏ qua cao độ 3D `z` của tòa nhà
- **Severity:** `MEDIUM`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `UNFIXED_IN_V387`
- **Prior_V386_ID:** `X4-A-09`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:75-97, 154-182`
- **Evidence:** Dòng 77 hardcode `[0.0, 1000.0]`; dòng 87–94 và 160–180 kiểm tra va chạm tòa nhà thuần 2D, phạt `-30` ngay cả khi UAV bay ở `z = 100 m` phía trên mái nhà cao `30 m`.

---

### [Y4-A-10] `_source_overlap_energy_v384` dùng `wp.max(p_ch1, p_ch6, p_ch11)` trên chế độ đa kênh thay vì kênh bộ thu đang nghe
- **Severity:** `MEDIUM`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `UNFIXED_IN_V387`
- **Prior_V386_ID:** `X4-A-11`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:96-102`
- **Evidence:** Không đổi trong V387: lấy `wp.max(p_ch1, wp.max(p_ch6, p_ch11))` khi `source_multichannel != 0`, khiến tín hiệu trên kênh trực giao kích hoạt sai trạng thái bận RX/CCA và trừ năng lượng `rx_w`.

---

### [Y4-A-11] Moving PHY V330 trễ pha `0.00..0.99`, `rf_positions` kẹt tại `t+0.99s`, bỏ qua `_update_phy` và áp gain decode-time lên nhiễu tích lũy
- **Severity:** `MEDIUM`
- **Reachability:** `SHARED_CORE`
- **V387_Status:** `UNFIXED_IN_V387`
- **Prior_V386_ID:** `X4-A-13`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:183-213, 347-351`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_motion_v330.py:13-32`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:48, 103-115`
- **Evidence:** Không đổi trong V387: vòng lặp `range(100)` lấy mẫu tại `slice_index / 100.0` (`0.00..0.99`), sau bước bỏ qua `_update_phy` làm `rf_positions` lệch `0.40 m` ở `40 m/s`, và giải mã SINR áp gain tại thời điểm kết thúc lên nhiễu tích lũy.

---

### [Y4-A-12] `roof_diffraction_v250.py` trả `0.00 dB` cho liên kết chôn trong tòa nhà và sai lệch `+4.53 dB` ở góc nghiêng A2G 45°
- **Severity:** `MEDIUM`
- **Reachability:** `SHARED_CORE`
- **V387_Status:** `UNFIXED_IN_V387`
- **Prior_V386_ID:** `X4-A-14`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py:30, 41-49, 54-63, 88-90`
- **Evidence:** Không đổi trong V387: liên kết có cả 2 đầu mút nằm trong tòa nhà (`t0 <= 0`, `t1 >= 1`) bị `if 0.0 < t < 1.0:` bỏ qua trả về `0.00 dB`; dùng khoảng cách ngang `hypot(dx, dy)` thay vì khoảng cách nghiêng 3D gây sai lệch `+4.53 dB` ở góc 45° (`30.91 dB` vs `26.38 dB`).

---

### [Y4-A-13] Shield V80/V96 hardcode `[10, 990]` và `dt=1.0`; `_move_v80_open` thoát sớm khi `phys_fail != 0` không hoàn năng lượng radio đã trừ
- **Severity:** `MEDIUM`
- **Reachability:** `SHARED_CORE`
- **V387_Status:** `UNFIXED_IN_V387`
- **Prior_V386_ID:** `X4-A-15`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:62-76, 104-120`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v96_backup.py:103`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:440-443`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:308-345`
- **Evidence:** Không đổi trong V387: `debit_actual_radio_v383` trừ pin trước khi `_move_v80_open` chạy; nếu `phys_fail != 0` và rollback chuyển động, năng lượng radio đã trừ không được hoàn lại; biên `[10, 990]` và `dt=1.0` bị hardcode.

---

### [Y4-A-14] `update_gcs_info_v387` không kiểm tra `failed[e]`/`post_step_blocked[e]`, làm đột biến `gcs_min_u_v387` và cộng dồn `gcs_info_gain_v387` trên thế giới thất bại
- **Severity:** `LOW`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `NEW_V387`
- **Prior_V386_ID:** —
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `scripts/gpu/gcs_information_gain_v387.py:25-49`
  - `scripts/gpu/train_one_hop_power_v365.py:345-352`
- **Evidence:**
  ```python
  # scripts/gpu/gcs_information_gain_v387.py:26-48
  @wp.kernel
  def update_gcs_info_v387(s:NetworkBuffersV67,d:SimDimsV67,
           minimum:wp.array2d(dtype=wp.float32), delta:wp.array2d(dtype=wp.float32), ...):
      e,c=wp.tid()
      ... # Không kiểm tra failed[e] hoặc post_step_blocked[e]
      was=minimum[e,c]
      now=wp.min(was,u)
      delta[e,c]=wp.max(0.0,was-now)
      minimum[e,c]=now
  ```
- **Root Cause:** Khác với `_compute_zhang_reward_v288:60` (có `if blocked[e] != 0 or failed[e] != 0: return`), `update_gcs_info_v387` chạy vô điều kiện trên mọi world `e`. Dù `_reward_from_novel_gcs_evidence_v362` xóa phần shaping trên thế giới `failed`, dòng 350 của `train_one_hop_power_v365.py` vẫn cộng `sum_fields['gcs_info_gain_v387'] += float(novel.sum())` (làm sai lệch `gcs_information_bonus` báo cáo ở dòng 451) và làm thay đổi trạng thái `gcs_min_u_v387`.

---

### [Y4-A-15] Các kernel năng lượng/nghỉ hưu legacy chưa được đồng bộ vá theo V383–V387
- **Severity:** `LOW`
- **Reachability:** `LEGACY`
- **V387_Status:** `UNFIXED_IN_V387`
- **Prior_V386_ID:** `X4-A-16`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_listen_v345.py:27-34`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_energy_v252.py:25-33`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/hello_power_v337.py`, `data_power_v343.py`, `ack_power_v373.py`
- **Evidence:** Không đổi trong V387: `radio_listen_v345.py` ghi `radio_listen_energy_j` danh định không pro-rata và không reset `compensation[e,u]` về `0.0` khi pin cạn; `mission_energy_v252.py` không ghi `step_retired_writeoff_j`.

---

### [Y4-A-16] `third_party/UavNetSim/energy/energy_model.py` không trừ năng lượng bay, hover power gấp `8.14×` Zeng 2019, `test()` crash
- **Severity:** `LOW`
- **Reachability:** `LEGACY`
- **V387_Status:** `UNFIXED_IN_V387`
- **Prior_V386_ID:** `X4-A-18`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `third_party/UavNetSim/energy/energy_model.py`
- **Evidence:** `diff -rq` giữa V386 và V387 trong `third_party/` hoàn toàn trống; toàn bộ lỗi đối chứng năng lượng bên thứ ba giữ nguyên.

---

### [Y4-A-17] Che khuất cảm biến 3D chỉ bắn 1 tia tới tâm ô `(cx, cy, 0)` trên ô `50m × 50m`
- **Severity:** `LOW`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `UNFIXED_IN_V387`
- **Prior_V386_ID:** `X4-A-17`
- **Bug_Class:** `RESEARCH_DESIGN`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:238-295`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/sensing_v267.py:10-23`
- **Evidence:** Lấy mẫu tia đơn tới tâm ô tạo hiệu ứng che khuất nhị phân toàn phần/không trên diện tích `2500 m^2`.

---

### [Y4-A-18] Xác minh thiết kế đúng bài báo: Euler bán ẩn (Zhang Eq. 1) & tách cờ `zhang_once_per_cell_v387` (Zhang Eq. 28 vs Neighbor82)
- **Severity:** `INFO`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `VERIFIED_DESIGN`
- **Prior_V386_ID:** `X4-A-19` & `X4-A-10`
- **Bug_Class:** `RESEARCH_DESIGN`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:34-35`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:84-88`
- **Evidence:** (1) `pos += v_new * dt_s` khớp nguyên bản Zhang et al. (2024) Eq. (1); (2) V387 đã tách `zhang_once_per_cell_v387=True` cho Neighbor82 và `False` cho baseline Zhang Eq. (28) gốc.
