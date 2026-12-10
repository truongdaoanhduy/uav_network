# Báo Cáo Kiểm Toán Độc Lập V386 — Domain X4 (Phase 1 Discovery Agent A)

- **Phạm vi kiểm toán:** Động lực học nhiệm vụ (Mission Dynamics), Cảm biến & Hình học 3D, Vật cản (`_obstacle3_v385`), NFZ / No-Shield, Bảo toàn năng lượng Rotary + Radio (`one_hop_energy_ledger_v386.py`, `radio_energy_v383.py`, `energy_preflight_v383.py`), và Moving PHY (`V330`).
- **Mã nguồn kiểm toán (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v386/V386_FULL_SOURCE_99_ISSUE_CPU_EVIDENCE_20261210/SOURCE`
- **Tài liệu chuẩn đối chiếu:**
  - Zhang et al. (2024), *Enhancing Multi-UAV Reconnaissance and Search Through Double-Critic DDPG With Belief Probability Maps*, IEEE T-IV, Vol. 9, No. 2, pp. 3827–3842.
  - Xue et al. (2026), *Electronics* 2026, 15, 1875.
- **Phân loại bắt buộc:** Tách bạch rõ `CODE_BUG` (lỗi lập trình/toán học/bảo toàn/API) và `RESEARCH_DESIGN` (lựa chọn mô hình hóa theo bài báo hoặc đơn giản hóa có chủ đích).

## Tóm Tắt Thay Đổi V385 → V386 Thuộc Domain X4

So sánh trực tiếp (`diff -rq`) giữa V385 và V386 cho thấy V386 chỉ sửa 10 file trong toàn bộ `research/zhang_xue/src/zhang_xue` và `scripts/gpu`, trong đó các sửa đổi liên quan trực tiếp đến Domain X4 gồm:
1. **`scripts/gpu/one_hop_energy_ledger_v386.py` (MỚI)** + tích hợp vào `train_one_hop_power_v365.py` và `moving_network_endurance_v372.py`: tái cấu trúc bảng cân đối năng lượng theo tỷ lệ tài trợ thực (`tx_scale`, `funded_idle_baseline_v386`).
2. **`research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py`**: bổ sung pro-rata cho `radio_listen_energy_j = listen_j * (actual / joules)` khi pin cạn trong cửa sổ MAC.
3. **`research/zhang_xue/src/zhang_xue/gpu/mission_v288.py`**: đã vá lỗi `CODE_BUG` thiếu hệ số `/256.0` UQ8.8 khi `static_raw_count == 0` (`W4-A-03` một phần).
4. **`research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py`**: đã vá tính thuận nghịch đầu cuối cho mô hình nhiễu xạ mái nhà (`obstacle_model_id == 3`) và đồng bộ biên Manhattan cho `_in_bo` Python.
5. **`research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py` & `events_v67.py`**: tách phân loại airtime HELLO/DATA khỏi cờ học công suất và loại E2E ACK khỏi `data_tx_airtime_us`.

## Bảng Tổng Hợp Phát Hiện (19 Mục: 15 `CODE_BUG`, 4 `RESEARCH_DESIGN`)

| Mã lỗi | Mức độ | Reachability | V386_Status | Prior_V385_ID | Bug_Class | Tóm tắt ngắn |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `X4-A-01` | HIGH | `ACTIVE_NEIGHBOR82` | `NEW_V386` | `W4-A-04` (phát sinh mới sau vá) | `CODE_BUG` | `funded_idle_baseline_v386` không nhân `funded_fraction` vào `idle_exposure`, miễn trừ sai 100% năng lượng RX decode gần cạn pin |
| `X4-A-02` | HIGH | `ACTIVE_NEIGHBOR82` | `NEW_V386` | `W4-A-02` (phát sinh mới sau vá) | `CODE_BUG` | Bất nhất quán Kahan `comp[e,u]` với `actual[e,u]` và phép kẹp `np.maximum(0., prop)` làm sai bảo toàn hoặc crash `RuntimeError` |
| `X4-A-03` | MEDIUM | `ACTIVE_NEIGHBOR82` | `NEW_V386` | `W4-A-02` / `W4-A-04` | `CODE_BUG` | `active_uav_seconds` đếm cả UAV preflight-retire; `energy_flight_j` gộp avionics 15 W và thiếu hoàn toàn `E_sense` |
| `X4-A-04` | HIGH | `ACTIVE_NEIGHBOR82` | `UNFIXED_FROM_V385` | `W4-A-01` | `CODE_BUG` | Sidecar ACK chồng lấp TX chính cộng dồn `total_us > dt_s`, phá vỡ bán song công và vượt trần `steady_full_step_reserve_j` |
| `X4-A-05` | HIGH | `ACTIVE_NEIGHBOR82` | `UNFIXED_FROM_V385` | `W4-A-07` | `CODE_BUG` | `battery_pre_motion_v384` bỏ qua UAV cạn pin làm vật cản, cho bay miễn phí bước cuối khi tắt preflight, và `_zhang_penalty_v284` thiếu kiểm tra `failed[e]` |
| `X4-A-06` | HIGH | `SHARED_CORE` | `UNFIXED_FROM_V385` | `W4-A-08` | `CODE_BUG` | `_extra_swept_penalty_v306` cộng `extra_pair += 2` vi phạm chỉ báo nhị phân mỗi UAV của Zhang Eq. (31) và đếm trùng với vi phạm đầu mút |
| `X4-A-07` | HIGH | `ACTIVE_NEIGHBOR82` | `UNFIXED_FROM_V385` | `W4-A-10` | `CODE_BUG` | Kernel động cơ Warp và `steady_full_step_reserve_j` bỏ qua công suất gia tốc Zeng 2019 (`-665.08 W` / `+94.1%` tại `32→40 m/s, a=8`) |
| `X4-A-08` | MEDIUM | `ACTIVE_NEIGHBOR82` | `UNFIXED_FROM_V385` | `W4-A-05` | `CODE_BUG` | `_obstacle3_v385` trộn khoảng cách biên với vector tâm không có `(hx, hy)` và hardcode `map_size=1000.0` (ý tưởng sentinel khớp Zhang Eq. 26) |
| `X4-A-09` | MEDIUM | `ACTIVE_NEIGHBOR82` | `UNFIXED_FROM_V385` | `W4-A-12` | `CODE_BUG` | `_zhang_penalty_v284` / `_extra_swept_penalty_v306` hardcode AoI `[0, 1000]` và bỏ qua cao độ 3D `z` so với chiều cao tòa nhà `bh` |
| `X4-A-10` | MEDIUM | `ACTIVE_NEIGHBOR82` | `PARTIALLY_FIXED_IN_V386` | `W4-A-03` | `RESEARCH_DESIGN` | `mission_v288.py` đã vá `/256.0` UQ8.8, nhưng `above[e,c]` vẫn unlatched (khớp chữ nghĩa Zhang Eq. 28, trái Xue Eq. 12, dễ reward-farming) |
| `X4-A-11` | MEDIUM | `ACTIVE_NEIGHBOR82` | `UNFIXED_FROM_V385` | `W4-A-06` | `CODE_BUG` | `_source_overlap_energy_v384` lấy `wp.max(p_ch1, p_ch6, p_ch11)` trên đa kênh thay vì kênh bộ thu đang nghe |
| `X4-A-12` | MEDIUM | `ACTIVE_NEIGHBOR82` | `UNFIXED_FROM_V385` | `W4-A-14` | `CODE_BUG` | `debit_actual_radio_v383` trộn `pa_dc_w` (`params.tx_power_w`) với `net.tx_power_current[e]`; `_frame_radio_energy_j_per_world` hardcode 1 W DC và thiếu ACK |
| `X4-A-13` | MEDIUM | `SHARED_CORE` | `UNFIXED_FROM_V385` | `W4-A-13` | `CODE_BUG` | Moving PHY V330 trễ pha `0.00..0.99`, `rf_positions` kẹt tại `t+0.99s`, bỏ qua `_update_phy` và áp gain decode-time lên nhiễu tích lũy |
| `X4-A-14` | MEDIUM | `SHARED_CORE` | `PARTIALLY_FIXED_IN_V386` | `W4-A-15` | `CODE_BUG` | V386 đã vá tính thuận nghịch ở `phy_v67.py`, nhưng `roof_diffraction_v250.py` vẫn trả `0.00 dB` cho liên kết chôn và sai lệch `+4.53 dB` ở góc nghiêng 45° |
| `X4-A-15` | MEDIUM | `SHARED_CORE` | `UNFIXED_FROM_V385` | `W4-A-16` | `CODE_BUG` | Shield V80/V96 hardcode `[10, 990]` và `dt=1.0`; `_move_v80_open` thoát sớm khi `phys_fail != 0` không hoàn năng lượng radio đã trừ |
| `X4-A-16` | LOW | `LEGACY` | `UNFIXED_FROM_V385` | `W4-A-17` | `CODE_BUG` | Kernel radio/nghỉ hưu legacy (`radio_listen_v345.py`, `mission_energy_v252.py`, `*power_v3*.py`) chưa vá pro-rata và không reset `compensation` khi cạn pin |
| `X4-A-17` | LOW | `ACTIVE_NEIGHBOR82` | `UNFIXED_FROM_V385` | `W4-A-11` | `RESEARCH_DESIGN` | Che khuất cảm biến 3D chỉ bắn 1 tia tới tâm ô `(cx, cy, 0)` trên ô `50m × 50m` (shadow aliasing nhị phân) |
| `X4-A-18` | LOW | `LEGACY` | `UNFIXED_FROM_V385` | `W4-A-18` | `CODE_BUG` | `third_party/UavNetSim/energy/energy_model.py` không trừ năng lượng bay, hover power gấp `8.14×` Zeng 2019, `test()` crash |
| `X4-A-19` | INFO | `ACTIVE_NEIGHBOR82` | `RECLASSIFIED_FROM_V385` | `W4-A-09` | `RESEARCH_DESIGN` | Euler bán ẩn `pos += v_new * dt` khớp chính xác Zhang et al. (2024) Eq. (1) (tái phân loại từ lỗi V385 thành thiết kế đúng bài báo) |

---

## Chi Tiết Các Phát Hiện

### [X4-A-01] `funded_idle_baseline_v386` không nhân `funded_fraction` vào `idle_exposure`, miễn trừ sai 100% năng lượng RX decode gần lúc cạn pin
- **Severity:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `NEW_V386`
- **Prior_V385_ID:** `W4-A-04` (phát sinh kẽ hở mới trong hàm vá V386)
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `scripts/gpu/one_hop_energy_ledger_v386.py:56-67`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:49-54`
  - `scripts/gpu/train_one_hop_power_v365.py:337-342`
- **Evidence:**
  ```python
  # scripts/gpu/one_hop_energy_ledger_v386.py:62-65
  listen=wp.to_torch(n['radio_listen_energy_j']).detach().cpu()[:,:6].float()
  tx_us=wp.to_torch(n['tx_airtime']).detach().cpu()[:,:6].float()
  idle_exposure=float(idle_w)*torch.clamp(float(world.params.dt_s)-tx_us*1e-6,min=0.)
  exempt=torch.where(funded,torch.minimum(listen,idle_exposure),torch.zeros_like(listen))
  ```
- **Root Cause:** Trong `radio_energy_v383.py:52-54`, khi UAV cạn pin giữa cửa sổ MAC (`actual < joules`), `radio_listen_energy_j` được nhân theo tỷ lệ tài trợ thực `funded_fraction = actual / joules`, tức là `listen = (idle_j + rx_extra_j) * funded_fraction`. Tuy nhiên, `funded_idle_baseline_v386` lại tính `idle_exposure = idle_w * max(0, dt_s - tx_us * 1e-6)` ở mức **danh định chưa nhân `funded_fraction`**, rồi lấy `min(listen, idle_exposure)`. Bất cứ khi nào `funded_fraction < idle_j / listen_j`, ta có `listen < idle_exposure` nên `exempt = listen`, làm miễn trừ toàn bộ cả phần năng lượng thu tích cực `(rx_w - idle_w) * decoded_s * funded_fraction`.
- **Impact:** Sai lệch tín hiệu thưởng RL (`-10.0 * avoidable_energy` trong `_reward_from_novel_gcs_evidence_v362`) khi UAV cạn pin trong cửa sổ MAC (đặc biệt khi `energy_full_step_preflight=False` hoặc khi `tx_airtime` vượt dự phòng); phần thưởng được thổi phồng vì năng lượng RX bận bị coi là nền idle bất khả kháng.
- **Repro/Proof:** Với `dt_s=1.0`, `idle_w=0.20 W`, `rx_w=0.25 W`, `tx_us=100_000` (`0.1 s`), `decoded_s=0.9 s`, `tx_j=0.05 J`, `battery=0.15 J`:
  - `listen_j = 0.20*0.9 + 0.05*0.9 = 0.225 J`, `joules = 0.275 J`, `actual = 0.15 J`, `funded_fraction = 0.54545`.
  - `funded_listen = 0.12273 J = 0.09818 J (idle thực) + 0.02455 J (RX decode thực)`.
  - `idle_exposure = 0.18000 J` → `exempt_v386 = min(0.12273, 0.18000) = 0.12273 J`.
  - Miễn trừ lố **`0.02455 J`** (100% năng lượng RX decode được tài trợ), làm phồng thưởng RL thêm **`+0.24545`** cho mỗi UAV.

---

### [X4-A-02] Bất nhất quán Kahan `battery_comp` với `actual[e,u]` và phép kẹp `np.maximum(0., prop)` phá vỡ bảo toàn năng lượng hoặc gây crash `RuntimeError`
- **Severity:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `NEW_V386`
- **Prior_V385_ID:** `W4-A-02` (phát sinh kẽ hở mới trong bảng cân đối V386)
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:49-61`
  - `scripts/gpu/one_hop_energy_ledger_v386.py:43-53`
- **Evidence:**
  ```python
  # radio_energy_v383.py:49-58
  actual[e,u]=wp.min(battery[e,u],joules)
  ...
  y=-joules-comp[e,u]
  value=battery[e,u]+y
  comp[e,u]=(value-battery[e,u])-y
  battery[e,u]=wp.max(0.0,value)

  # one_hop_energy_ledger_v386.py:45-50
  drain=np.maximum(0.,np.asarray(battery_pre,dtype=np.float64)-post)
  prop=drain-radio-retired
  if bool((prop<-2e-3).any()) or bool(((radio+retired-drain)>2e-3).any()):
      raise RuntimeError(f'V386 unfunded radio/retirement debit: min_flight={prop.min()}')
  return dict(..., flight_j=float(np.maximum(0.,prop).sum()), drain_j=float(drain.sum()), retired_j=float(retired.sum()), ...)
  ```
- **Root Cause:**
  1. `actual[e,u]` được gán `min(battery[e,u], joules)` mà **không** phản ánh thay đổi thực tế của `battery[e,u]` sau bước bù Kahan `y = -joules - comp[e,u]`. Tại mức pin `220,000 J` trong FP32, `ULP(220000) = 0.015625 J`, nên phần dư bù `comp[e,u]` có thể nằm trong `[-0.0078125, +0.0078125] J`.
  2. Nếu `comp[e,u] < 0` (ví dụ `-0.007 J`) và không có bước trừ propulsion sau đó (ví dụ `_move_v80_open` gặp `phys_fail != 0` trả về sớm, hoặc chỉ trừ radio rồi dừng), mức sụt pin thực `drain = battery_pre - battery_post = joules + comp < joules = actual`, dẫn tới `prop = drain - radio = -0.007 J < -2e-3` và **crash `RuntimeError('V386 unfunded radio/retirement debit')`**.
  3. Khi `prop ∈ [-2e-3, 0)` (không vượt ngưỡng crash), dòng 50 dùng `np.maximum(0., prop)` để kẹp âm về `0.0`, khiến tổng thành phần `hello_j + data_j + ack_j + listen_j + flight_j + retired_j > drain_j`, âm thầm phá vỡ định luật bảo toàn năng lượng tới `2e-3 J`/UAV/bước (tới `12 J` sau 1000 bước × 6 UAV).
- **Impact:** Bảng cân đối `one_hop_energy_ledger_v386.py` không bảo toàn tuyệt đối ở mọi trường hợp biên và có thể ném lỗi runtime không mong muốn do phần dư Kahan FP32.
- **Repro/Proof:** Chạy kiểm chứng FP32 với `bat_pre = np.float32(0.20)`, `comp_pre = np.float32(-0.007)`, `joules = np.float32(0.20)` (không propulsion):
  - `actual = 0.200000 J`, `y = -0.193000 J`, `bat_post = 0.007000 J`, `drain = 0.193000 J`.
  - `prop = drain - actual = -0.007000 J < -2e-3` → kích hoạt `RuntimeError('V386 unfunded radio/retirement debit')`.
  - Ở mức `220,000 J` (`ULP = 0.015625 J`), `actual = 0.200000 J` trong khi `drain_after_radio = 0.203125 J` (lệch `+0.003125 J` mỗi bước chỉ riêng sai số làm tròn/Kahan).

---

### [X4-A-03] `active_uav_seconds` đếm cả UAV đã bị preflight-retire; `energy_flight_j` gộp avionics 15 W và thiếu hoàn toàn `E_sense`
- **Severity:** `MEDIUM`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `NEW_V386`
- **Prior_V385_ID:** `W4-A-02` / `W4-A-04`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `scripts/gpu/train_one_hop_power_v365.py:282-307`
  - `scripts/gpu/one_hop_energy_ledger_v386.py:44-53`
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:44`
- **Evidence:**
  ```python
  # scripts/gpu/train_one_hop_power_v365.py:302-307
  sum_fields['energy_flight_j']+=propulsion_j
  sum_fields['energy_total_battery_drain_j']+=drain
  sum_fields['energy_retired_reserve_j']+=retired_j
  sum_fields['energy_total_consumed_j']+=drain-retired_j
  sum_fields['total_uav_distance_m']+=distance
  sum_fields['active_uav_seconds']+=int((battery_pre>0).sum())
  ```
- **Root Cause:**
  1. Khi `energy_full_step_preflight=True`, một UAV có `0 < battery_pre < full_step_reserve_j` bị đánh dấu `preflight_retire_v383 = 1`, bị tắt radio trước MAC (`mute_unfunded_v252`), bị xóa sổ pin về `0` (`commit_retirement_v383`), và không hề di chuyển hay cảm biến trong bước đó. Tuy nhiên dòng 307 vẫn dùng `(battery_pre > 0).sum()` thay vì `((battery_pre > 0) & (preflight_retire_v383 == 0)).sum()`, làm sai mẫu số thống kê công suất/tốc độ trung bình trên mỗi UAV-giây hoạt động.
  2. Phương trình bảo toàn năng lượng đầy đủ $E_{\text{total}} = E_{\text{fly}} + E_{\text{comm}} + E_{\text{sense}}$ không tồn tại tường minh: công suất cảm biến `E_sense` không được mô hình hóa riêng (hoặc bị ngầm gộp vào hằng số `15.0 W` avionics trong `step_j = (p_blade + p_ind + p_par + 15.0)*dt_s` ngay cả khi cảm biến không hoạt động/bị che khuất), và `energy_flight_j` trong `train_one_hop_power_v365.py` là số dư `drain - radio - retired` nên gộp cả động cơ đẩy lẫn avionics 15 W (trong khi `moving_network_endurance_v372.py:121` đặt tên trung thực hơn là `flight_propulsion_plus_avionics`).
- **Impact:** Sai lệch chỉ số `active_uav_seconds` ở bước nghỉ hưu của mỗi UAV (tối đa `+6` giây ảo mỗi episode), và thiếu tách bạch thành phần `E_sense` trong báo cáo năng lượng.
- **Repro/Proof:** Với `battery_pre = [100.0, 220000.0, ...]`, `full_step_reserve_j = 267.09 J`: UAV 0 bị `preflight_retire_v383 = 1`, `retired_j = 100.0 J`, `flight_j = 0 J`, `radio = 0 J`, `distance = 0 m`, nhưng `int((battery_pre > 0).sum())` vẫn cộng `+1` vào `active_uav_seconds`.

---

### [X4-A-04] Sidecar ACK chồng lấp TX chính cộng dồn tuyến tính `total_us`, phá vỡ giới hạn bán song công (`tx_airtime > dt_s`) và vượt trần `steady_full_step_reserve_j`
- **Severity:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `UNFIXED_FROM_V385`
- **Prior_V385_ID:** `W4-A-01`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:3-4, 25-45`
  - `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:45-53`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:155-160`
- **Evidence:**
  ```python
  # radio_energy_v383.py:3-4, 25-40
  # Mode-2 source ACK sidecars may overlap a main TX, as in pinned UavNetSim.
  # Their airtime is additive; this kernel does not impose a new duplex model.
  total_us=net.tx_airtime[e,u]
  ...
  joules=pa_dc_w*float(total_us)*1.e-6
  ...
  listen_s=wp.max(0.0,dt_s-float(total_us)*1.e-6)
  ```
- **Root Cause:** Ở chế độ Mode-2 (DSDV/Neighbor82), bộ thu/phát vẫn cộng dồn tuyến tính airtime của sidecar PHY ACK vào `tx_airtime[e,u]` ngay cả khi nó chồng lấp thời gian với khung TX chính. Điều này vi phạm bảo toàn thời gian của một bộ thu phát bán song công: (i) khoảng thời gian chồng lấp bị tính tiền PA DC hai lần, (ii) `listen_s` bị trừ lố, và (iii) khi tổng `total_us > 1_000_000 us` (`> dt_s`), năng lượng TX thực tế vượt quá cận trên dự phòng 1 giây `dt_s * rf_pa_dc_power_w(0.5)` của `steady_full_step_reserve_j`.
- **Impact:** Một UAV vượt qua kiểm tra `energy_full_step_preflight` vẫn có thể cạn pin đột ngột giữa cửa sổ MAC nếu tổng airtime TX + sidecar ACK vượt `1.0 s`, làm sai lệch cả năng lượng tiêu thụ lẫn điều kiện bất biến preflight.
- **Repro/Proof:** Nếu trong 1 bước `dt_s = 1.0 s`, UAV có `main_tx = 0.85 s` và 8 khe sidecar ACK cộng dồn chồng lấp `0.25 s`, ta có `total_us = 1_100_000 us` (`1.1 s > 1.0 s`), `E_tx = 3.0 * 1.1 = 3.30 J > 3.00 J` (vượt trần dự phòng radio `3.00 J` trong `steady_full_step_reserve_j`), đồng thời `listen_s` bị ép về `0.0 s` dù thực tế thời gian rảnh là `0.15 s`.

---

### [X4-A-05] `battery_pre_motion_v384` bỏ qua UAV cạn pin như vật cản vật lý, cho phép bước bay cuối miễn phí khi tắt preflight, và `_zhang_penalty_v284` thiếu kiểm tra `failed[e]`
- **Severity:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `UNFIXED_FROM_V385`
- **Prior_V385_ID:** `W4-A-07`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:21-50, 66, 73, 98-106, 141, 146, 183-185`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:323-330, 381-396`
  - `scripts/gpu/moving_network_endurance_v372.py:39-40`
- **Evidence:**
  ```python
  # zhang_no_shield_v284.py:66-74, 98-100
  if blocked[e]!=wp.uint8(0):
      return
  ...
  for i in range(6):
      if battery[e,i]<=0.0:
          continue
      ...
      for j in range(6):
          if j==i or battery[e,j]<=0.0:
              continue
  ```
- **Root Cause:**
  1. **UAV cạn pin biến mất khỏi kiểm tra va chạm:** Dòng 99 (`_zhang_penalty_v284`) và dòng 184 (`_extra_swept_penalty_v306`) bỏ qua hoàn toàn cặp `(i, j)` nếu `battery[e, j] <= 0.0`, trái ngược trực tiếp với hợp đồng vật lý trong `flight_safety_energy.py:375-376` (*"deliberately includes stationary depleted UAVs as obstacles; those nodes cannot simply disappear from collision checks"*) và `_move_v80_open:405` (chỉ bỏ qua khi cả hai cùng cạn pin).
  2. **Bước bay cuối miễn phí khi `energy_full_step_preflight=False`:** Trong `moving_network_endurance_v372.py:40` (và mọi cấu hình tắt preflight), `_move_nominal_force_v284:21-48` chỉ kiểm tra `battery[e,u] <= 0.0` trước khi bay. Một UAV chỉ còn `0.001 J` vẫn bay đủ 1 bước `dt = 1 s` (tốn `~170–700 J`) và pin chỉ bị kẹp về `0.0`, tạo ra `> 170,000×` năng lượng miễn phí.
  3. **Thiếu kiểm tra `failed[e]` trong `_zhang_penalty_v284` và `_extra_swept_penalty_v306`:** Cả hai kernel chỉ kiểm tra `blocked[e] != 0` mà không kiểm tra `failed[e] != 0` (khác với `_move_nominal_force_v284:16` và `_compute_zhang_reward_v288:60`), khiến một thế giới bị đánh dấu `failed[e] = 1` trong bước hiện tại vẫn bị cộng phạt Zhang vào `reward[e]` và ghi đè `safety_reason[e]`.
- **Impact:** Policy RL có thể bay xuyên qua UAV cạn pin mà không chịu phạt `-30`; thí nghiệm độ bền `moving_network_endurance_v372.py` nhận thêm 1 bước bay miễn phí cho mỗi UAV khi cạn pin.
- **Repro/Proof:** Cho UAV 0 có `battery = 0.0` đứng tại `(500, 500)`, UAV 1 có `battery = 1000.0` bay thẳng tới `(500, 500)`: dòng 99 bỏ qua `j = 0`, kết quả `collision = 0`, `zhang_r = 0.0` dù khoảng cách là `0.0 m < 50.0 m`.

---

### [X4-A-06] `_extra_swept_penalty_v306` cộng `extra_pair += 2` vi phạm chỉ báo nhị phân mỗi UAV của Zhang Eq. (31) và đếm trùng với vi phạm đầu mút
- **Severity:** `HIGH`
- **Reachability:** `SHARED_CORE`
- **V386_Status:** `UNFIXED_FROM_V385`
- **Prior_V385_ID:** `W4-A-08`
- **Bug_Class:** `CODE_BUG` (đối với `_extra_swept_penalty_v306`); lưu ý hành vi endpoint-only của `_zhang_penalty_v284` là `RESEARCH_DESIGN` theo đúng công thức Zhang Eq. (29–31)
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:183-210`
- **Evidence:**
  ```python
  # zhang_no_shield_v284.py:183-201
  for j in range(i+1,6):
      if battery[e,j] <= 0.0:
          continue
      end_dx = x1-pos[e,j,0]
      end_dy = y1-pos[e,j,1]
      if end_dx*end_dx+end_dy*end_dy < safe_distance*safe_distance:
          continue
      ...
      if mdx*mdx+mdy*mdy < safe_distance*safe_distance:
          extra_pair += 2
  ```
- **Root Cause:**
  1. Theo Zhang et al. (2024) Eq. (31), $r_{\text{collision}}$ là tổng các chỉ báo nhị phân **trên từng UAV** (tối đa `6` cho 6 UAV, như `_zhang_penalty_v284:106` đã có `break`). Ngược lại, `_extra_swept_penalty_v306:201` cộng `extra_pair += 2` cho **mỗi cặp `(i, j)`** cắt nhau giữa bước mà không theo dõi bitmask UAV nào đã vi phạm.
  2. Hậu quả: (a) Nếu UAV 0 cắt ngang cả UAV 1 và UAV 2 trong cùng 1 bước, UAV 0 bị tính 2 lần (tổng `extra_pair = 4` thay vì `3`, phạt `-120` thay vì `-90`); (b) Nếu UAV 0 **đã** vi phạm đầu mút với UAV 2 trong `_zhang_penalty_v284` (đã bị phạt `-30`), rồi đồng thời cắt ngang UAV 1 giữa bước, `_extra_swept_penalty_v306` chỉ kiểm tra đầu mút của cặp `(0, 1)` chứ không kiểm tra xem UAV 0 đã vi phạm với UAV 2 chưa, nên vẫn cộng `extra_pair += 2`, phạt UAV 0 hai lần — vi phạm trực tiếp docstring ở dòng 136–137 (*"never double-counted when the original endpoint is already violating the same constraint"*).
- **Impact:** Hình phạt va chạm trong chế độ `swept_penalty_optin=True` bị phồng lên tới `2 * C(6,2) = 30` (`-900` điểm/bước) thay vì tối đa `6` (`-180` điểm/bước) theo Zhang Eq. (31).
- **Repro/Proof:** Cho 3 UAV (`0, 1, 2`) cùng cắt ngang tâm `(500, 500)` tại `t = 0.5` và tách xa `> 50 m` tại `t = 1.0`: cả 3 cặp `(0,1), (0,2), (1,2)` đều đạt `mdx^2+mdy^2 < 50^2` → `extra_pair = 2 + 2 + 2 = 6` (`-180` điểm) cho chỉ **3 UAV** (đáng lẽ tối đa `3`, phạt `-90`).

---

### [X4-A-07] Các kernel động cơ Warp và `steady_full_step_reserve_j` bỏ qua công suất gia tốc Zeng 2019 (`-665.08 W` / `+94.1%` tại `32→40 m/s, a=8`)
- **Severity:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `UNFIXED_FROM_V385`
- **Prior_V385_ID:** `W4-A-10`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:38-44`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:462-469`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:221-228`
  - `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:45-81`
- **Evidence:**
  ```python
  # zhang_no_shield_v284.py:38-44 (tương tự mission_v80_shield.py:462-469)
  v=wp.sqrt(vx*vx+vy*vy)
  x=v*v/(2.0*4.03*4.03)
  p_blade=79.86*(1.0+3.0*v*v/14400.0)
  p_ind=88.63*wp.sqrt(1.0/(wp.sqrt(1.0+x*x)+x))
  p_par=0.5*0.6*1.225*0.05*0.503*v*v*v
  step_j=(p_blade+p_ind+p_par+15.0)*dt_s+pa_dc_w*air_s
  ```
- **Root Cause:** Mô-đun CPU `rotary_energy.py:56-81` (`zeng_propulsion_power_with_accel_w`, V122 C83) đã cài đặt đầy đủ công thức Zeng et al. (IEEE TWC 2019, Appendix A Eq. 69) gồm hệ số nghiêng lực đẩy $\kappa = \sqrt{1 + (\|a\|/g)^2}$ cho công suất cảm ứng và công suất biến thiên động năng $P_{\text{acc}} = \max(0, \frac{1}{2} m (v_{\text{new}}^2 - v_{\text{prev}}^2)) / (\eta_{\text{prop}} \Delta t)$. Tuy nhiên, toàn bộ 3 kernel Warp (`_move_nominal_force_v284`, `_move_v80_open`, `_move_v79`) chỉ tính công suất bay bằng ổn định `P(v_new)` mà không truyền `v_prev`, bỏ qua hoàn toàn $\kappa$ và $P_{\text{acc}}$. Tương tự, `steady_full_step_reserve_j` (`rotary_energy.py:45-53`) cũng chỉ lấy cận trên bay đều.
- **Impact:** Đánh giá thấp nghiêm trọng chi phí năng lượng của các thao tác tăng tốc/đổi hướng đột ngột; phá vỡ tính nhất quán CPU–GPU giữa `rotary_energy.py` và runtime Warp.
- **Repro/Proof:** Thực thi trực tiếp `rotary_energy.py` trong V386 với `v_prev = [32.0, 0.0]`, `v_new = [40.0, 0.0]`, `dt_s = 1.0` (`a = 8.0 m/s^2`):
  - `zeng_propulsion_power_w(40.0) = 706.94 W` (giá trị Warp trừ).
  - `zeng_propulsion_power_with_accel_w([32, 0], [40, 0], 1.0) = 1372.02 W`.
  - Sai số thiếu hụt: **`665.08 W`** (**`+94.1%`** so với mô hình bay đều).

---

### [X4-A-08] `_obstacle3_v385` trộn khoảng cách biên với vector tâm không có `(hx, hy)` và hardcode `map_size=1000.0`
- **Severity:** `MEDIUM`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `UNFIXED_FROM_V385`
- **Prior_V385_ID:** `W4-A-05`
- **Bug_Class:** `CODE_BUG` (trộn biên/tâm mất thông tin kích thước & hardcode `1000.0`); lưu ý việc dùng giá trị sentinel cố định cho vật cản ngoài FOV khớp với Zhang et al. (2024) Eq. (26) (`RESEARCH_DESIGN`)
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:82-136, 158-161`
- **Evidence:**
  ```python
  # zhang_obstacle3_v332.py:132-134, 158-161
  output[e,u,3*k]=wp.sqrt(best_edge2)/map_size
  output[e,u,3*k+1]=best_x/map_size
  output[e,u,3*k+2]=best_y/map_size
  ...
  world._launch(kernel,(world.envs,6),[
      world.buffers['positions'],world.build_wp,cache,
      n,int(world.b_stride),float(p.fov_radius_m),1000.0,
  ])
  ```
- **Root Cause:**
  1. Mỗi khe vật cản xuất bộ 3 `(edge_dist / map_size, (x - cx) / map_size, (y - cy) / map_size)`. Do thiếu nửa kích thước `(hx, hy)` và không trả vector tới điểm biên gần nhất `(x - nearest_x, y - nearest_y)`, bộ quan sát không thể phân biệt hướng tới tường gần nhất hay góc tòa nhà, gây mâu thuẫn hình học khi khoảng cách bằng `0` (trên biên) nhưng `(dx, dy)` vẫn lớn.
  2. Dòng 160 hardcode hằng số `1000.0` thay vì đọc `float(p.map_size_m)` (hoặc `grid_w * cell_size_m`), sai chuẩn hóa nếu kích thước bản đồ khác `1000 m`.
  3. (Ghi chú thiết kế) Giá trị sentinel `(1.0, 1.0, 1.0)` tạo bước nhảy gián đoạn lớn tại ranh giới FOV (`~0.1 → 1.0`) nhưng về bản chất phù hợp với Zhang Eq. (26) (gán hằng số cực đại $R$ cho NFZ chưa phát hiện).
- **Impact:** Actor mất thông tin hướng pháp tuyến bề mặt vật cản hình chữ nhật; cấu hình bản đồ không phải `1000 m` bị lệch thang đo quan sát.
- **Repro/Proof:** Với tòa nhà tâm `(500, 500)`, `hx = 60 m`, `hy = 20 m`, UAV tại `(565, 500)`: `edge_dist = 5 m` (`0.005`), nhưng vector trả về là `(65, 0) / 1000 = (0.065, 0)`. Với tòa nhà khác `hx = 5 m, hy = 5 m` có tâm `(500, 500)` và UAV tại `(565, 500)` thì `edge_dist = 60 m` (`0.060`), vector vẫn là `(0.065, 0)` — cùng vector tâm nhưng biên lệch `12×`.

---

### [X4-A-09] `_zhang_penalty_v284` và `_extra_swept_penalty_v306` hardcode biên AoI `[0, 1000]` và bỏ qua cao độ 3D `z` của tòa nhà
- **Severity:** `MEDIUM`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `UNFIXED_FROM_V385`
- **Prior_V385_ID:** `W4-A-12`
- **Bug_Class:** `CODE_BUG` (hardcode `[0, 1000]` và bất nhất quán 3D với PHY/sensing; lưu ý nếu coi tòa nhà là NFZ 2D vô hạn độ cao theo Zhang 2024 thì là `RESEARCH_DESIGN` nhưng phải nhất quán với `alt100`)
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:75-97, 154-182`
- **Evidence:**
  ```python
  # zhang_no_shield_v284.py:77, 87-89
  if x<0.0 or x>1000.0 or y<0.0 or y>1000.0:
      outside+=1
      flags=flags|1
  ...
  if fourth<0.0:
      if wp.abs(x-bx)<halfx and wp.abs(y-by)<-fourth:
          in_building=1
  ```
- **Root Cause:**
  1. Dòng 77 hardcode `[0.0, 1000.0]` thay vì tham số kích thước bản đồ `map_size_m`.
  2. Dòng 87–94 và 160–180 chỉ kiểm tra hình chiếu 2D `(x, y)` mà hoàn toàn không so sánh `pos[e, i, 2]` với chiều cao tòa nhà `bh` (trong khi `phy_v67.py` và `sensing` dùng mô hình 3D với `z = 100 m` ở cấu hình sản xuất `alt100_autofov.yaml`, cao hơn hầu hết mái nhà đô thị).
- **Impact:** Nếu thay đổi `map_size_m`, biên phạt Eq. (32) sai hoàn toàn; trong kịch bản bay ở `z = 100 m`, UAV bay phía trên mái tòa nhà cao `30 m` vẫn bị phạt `-30` như đâm tòa nhà.
- **Repro/Proof:** Tại `pos = (bx, by, 100.0)` với tòa nhà cao `30.0 m`: `wp.abs(x-bx) == 0 < halfx` → `in_building = 1`, `zhang_r = -30.0`, dù khoảng cách đứng tới mái là `+70.0 m`.

---

### [X4-A-10] `mission_v288.py` đã vá `/256.0` UQ8.8 trong V386, nhưng `above[e,c]` vẫn không chốt (unlatched), cho phép reward-farming dưới nhiễu
- **Severity:** `MEDIUM`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `PARTIALLY_FIXED_IN_V386` (V386 đã vá `CODE_BUG` thiếu `/256.0` ở dòng 66–68)
- **Prior_V385_ID:** `W4-A-03`
- **Bug_Class:** `RESEARCH_DESIGN` (khớp sát nghĩa đen công thức Zhang Eq. 28 nhưng trái cơ chế xóa mục tiêu Xue Eq. 12 và mở lỗ hổng khai thác phần thưởng)
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:66-82`
- **Evidence:**
  ```python
  # mission_v288.py:66-68 (ĐÃ VÁ TRONG V386)
  factor=1.0 if static_raw_count!=0 else 1.0/256.0
  plus=float(net.ledger_pos[e,u,u,c])*factor
  minus=float(net.ledger_neg[e,u,u,c])*factor
  ...
  # mission_v288.py:79-82 (CHƯA CHỐT / UNLATCHED)
  currently_above=ds[0]>=threshold
  if currently_above and above[e,c]==wp.uint8(0):
      crossings[e,c]=wp.uint8(1)
  above[e,c]=wp.uint8(1) if currently_above else wp.uint8(0)
  ```
- **Root Cause:** V386 đã khắc phục chính xác lỗi `CODE_BUG` nhân sai `256×` khi `static_raw_count == 0`. Tuy nhiên dòng 82 vẫn đặt lại `above[e,c] = 0` mỗi khi `ds[0] < threshold`. Đối chiếu bài báo: Zhang et al. (2024) Eq. (28) viết đúng điều kiện vượt ngưỡng $\mathbb{1}[m^t_{x,y}(F) \ge \tau \text{ and } m^{t-1}_{x,y}(F) < \tau]$ không chốt, nhưng Xue et al. (2026) Eq. (12) bắt buộc xóa mục tiêu sau khi xác nhận để cấm nhận thưởng trùng lặp. Khi kết hợp suy giảm AoI (`ds_aoi_eta > 0`) hoặc quan sát nhiễu (`pd < 1, pf > 0`), `m(F)` có thể dao động qua ngưỡng `0.95` nhiều lần trên cùng 1 ô.
- **Impact:** Một UAV lượn quanh cùng một ô mục tiêu có thể kích hoạt thưởng khám phá `+10.0` (`OMEGA2_V288`) nhiều lần không giới hạn, làm méo mục tiêu học RL.
- **Repro/Proof:** Nếu tại ô `c`, `ds[0]` dao động `0.96 → 0.94 (do AoI decay hoặc miss) → 0.96`, dòng 80–82 cộng `+10.0` mỗi chu kỳ dao động thay vì tối đa 1 lần mỗi mục tiêu.

---

### [X4-A-11] `_source_overlap_energy_v384` dùng `wp.max(p_ch1, p_ch6, p_ch11)` trên chế độ đa kênh thay vì theo kênh bộ thu đang nghe
- **Severity:** `MEDIUM`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `UNFIXED_FROM_V385`
- **Prior_V385_ID:** `W4-A-06`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:96-102`
- **Evidence:**
  ```python
  # source_overlap_v383.py:96-102
  if dims.radio_listen_energy != 0 and not rx_txing:
      busy_rf_w = (p_ch1 + p_ch6 + p_ch11 if dims.source_multichannel == 0
                   else wp.max(p_ch1, wp.max(p_ch6, p_ch11)))
      if busy_rf_w >= cca_th:
          s.rx_decoded_airtime_us[e,rx] += dt
  ```
- **Root Cause:** Khi `dims.source_multichannel != 0` (3 kênh trực giao CH1/CH6/CH11), một bộ thu đơn radio chỉ có thể lắng nghe một kênh tại một thời điểm, nhưng code lại lấy `max(p_ch1, p_ch6, p_ch11)` trên cả 3 kênh. Do đó, ngay cả khi kênh bộ thu đang nghe hoàn toàn rảnh, tín hiệu mạnh trên 2 kênh trực giao còn lại vẫn kích hoạt `busy_rf_w >= cca_th` và tính tiền `rx_w` thay vì `idle_w`.
- **Impact:** Phồng thời gian `rx_decoded_airtime_us` và tiêu hao năng lượng RX trong cấu hình đa kênh.
- **Repro/Proof:** Bộ thu `rx` đang nghe CH1 (`p_ch1 = 0`), có phiên truyền trên CH6 (`p_ch6 = 1e-8 W >= cca_th`): `busy_rf_w = max(0, 1e-8, 0) = 1e-8 >= cca_th` → `rx_decoded_airtime_us[e, rx]` vẫn bị cộng thêm `dt` và bị tính công suất `rx_w` dù CH1 hoàn toàn yên tĩnh.

---

### [X4-A-12] `debit_actual_radio_v383` trộn `pa_dc_w` (`params.tx_power_w`) với `net.tx_power_current[e]`; `_frame_radio_energy_j_per_world` hardcode `1.0 W` DC và bỏ qua `ack_power_w_v373`
- **Severity:** `MEDIUM`
- **Reachability:** `ACTIVE_NEIGHBOR82` (phần `debit_actual_radio_v383`) / `LEGACY` (phần `_frame_radio_energy_j_per_world`)
- **V386_Status:** `UNFIXED_FROM_V385`
- **Prior_V385_ID:** `W4-A-14` & `W4-A-04`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:32-37`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:138`
  - `scripts/gpu/train_joint_radio_v345.py:58-69`
  - `scripts/gpu/train_one_hop_power_v365.py:24` (import thừa chưa dùng)
- **Evidence:**
  ```python
  # radio_energy_v383.py:32-37
  joules=pa_dc_w*float(total_us)*1.e-6
  ...
  joules+=(ack_tx_w_v383(dims,net.tx_power_current[e])-net.tx_power_current[e])*5.e-6*float(ack_us)

  # scripts/gpu/train_joint_radio_v345.py:66
  energy=(us*1e-6+correction+radio_rx_idle).sum(-1)
  ```
- **Root Cause:**
  1. `debit_actual_radio_v383` tính nền TX từ `pa_dc_w = 0.5 + params.tx_power_w / 0.20` (hằng số lúc khởi tạo `mission_v79.py:138`), nhưng lại tính phần hiệu chỉnh ACK từ `net.tx_power_current[e]` (giá trị truyền vào `n.step(tx_power_w=...)`). Nếu hai giá trị này lệch nhau (ví dụ `tx_power_w` thay đổi giữa chừng), công thức năng lượng ACK bị sai lệch `(params.tx_power_w - net.tx_power_current[e]) * 5.0 * ack_us * 1e-6`.
  2. Trong `train_joint_radio_v345.py:66`, hàm `_frame_radio_energy_j_per_world` vẫn hardcode `1.0 W` DC (`us * 1e-6`) và bỏ hoàn toàn phần hiệu chỉnh `ack_power_w_v373` (dù `train_one_hop_power_v365.py` đã chuyển sang `decompose_step_energy_v386` ở V386, hàm cũ vẫn còn sống trong `train_joint_radio_v345.py`).
- **Impact:** Mất nhất quán tham chiếu công suất PA khi `tx_power_w != 0.1 W`, và sai số trực tiếp khi chạy runner `train_joint_radio_v345.py` với `ack_power_w != 0.1 W`.
- **Repro/Proof:** Nếu `params.tx_power_w = 0.1 W` (`pa_dc_w = 1.0 W`), `net.tx_power_current[e] = 0.2 W`, `ack_tx_power_w = 0.2 W`, `ack_us = 100_000`: phần hiệu chỉnh ACK bằng `(0.2 - 0.2) * 5e-6 * 1e5 = 0`, nên tổng phí ACK chỉ tính `1.0 W` thay vì `0.5 + 0.2/0.2 = 1.5 W` (thiếu `33.3%`).

---

### [X4-A-13] Moving PHY V330 trễ pha `0.00..0.99`, `rf_positions` kẹt ở `t+0.99s`, bỏ qua `_update_phy` sau bước và áp gain decode-time lên nhiễu tích lũy
- **Severity:** `MEDIUM`
- **Reachability:** `SHARED_CORE` (khi bật `source_dynamic_phy_v330=True` / `UAV_V330_DYNAMIC_PHY_CPU=1`)
- **V386_Status:** `UNFIXED_FROM_V385`
- **Prior_V385_ID:** `W4-A-13`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:177-207, 341-345`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_motion_v330.py:13-32`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:48, 103-115`
- **Evidence:**
  ```python
  # mission_v80.py:177-182
  for slice_index in range(100):
      self._launch(predict_rf_pose_v330, (self.envs, 7), [
          ..., float(slice_index / 100.0), float(p.dt_s), ...
      ])
  # mission_v80.py:341-342
  if not p.source_dynamic_phy_v330:
      self._update_phy(w["post_step_blocked"])
  ```
- **Root Cause:**
  1. Vòng lặp 100 lát cắt `10 ms` lấy mẫu tại `fraction = slice_index / 100.0` (`0.00, 0.01, ..., 0.99`) — tức là đánh giá kênh tại **đầu** mỗi cửa sổ `10 ms` (trễ pha `5 ms` trung bình, không bao giờ lấy mẫu tại `t = 1.00 s`).
  2. Sau khi `_move_nominal_force_v284` cập nhật `positions` sang `t + 1.0 s`, dòng 341 cố tình bỏ qua `_update_phy`, khiến `w["rf_positions"]` bị kẹt vĩnh viễn ở `t + 0.99 s` cho đến bước sau.
  3. Theo `source_overlap_v383.py:48`, khi kênh thay đổi giữa chừng trong lúc khung đang truyền (do `apply_source_snapshot_policy_v330` cập nhật gain theo ngưỡng `100 ms / 1 m`), SINR giải mã lại dùng gain tại thời điểm kết thúc thay vì tích phân công suất tín hiệu mong muốn theo từng lát cắt.
- **Impact:** Sai lệch vị trí RF lên tới `0.40 m` ở `v = 40 m/s` và sai lệch SINR khi UAV đi qua ranh giới che khuất tòa nhà giữa khung truyền.
- **Repro/Proof:** Với `v = 40 m/s`, `dt = 1.0 s`: tại `slice_index = 99`, `rf_positions = pos + 0.99 * 40 = pos + 39.6 m`; sau `_move_nominal_force_v284`, `positions = pos + 40.0 m`, còn `rf_positions` vẫn là `pos + 39.6 m` (lệch `0.4 m`).

---

### [X4-A-14] `roof_diffraction_v250.py` trả `0.00 dB` cho liên kết chôn trong tòa nhà và dùng khoảng cách ngang gây sai lệch `+4.53 dB` ở góc nghiêng 45°
- **Severity:** `MEDIUM`
- **Reachability:** `SHARED_CORE` (khi dùng `obstacle_model_id == 3`)
- **V386_Status:** `PARTIALLY_FIXED_IN_V386` (V386 đã vá tính thuận nghịch đầu cuối ở `phy_v67.py:196-200`, nhưng 2 lỗi cốt lõi trong `roof_diffraction_v250.py` vẫn còn nguyên)
- **Prior_V385_ID:** `W4-A-15`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py:30, 41-49, 54-63, 88-90`
- **Evidence:**
  ```python
  # roof_diffraction_v250.py:30, 44-49
  dist=math.hypot(dx,dy)
  ...
  for t in (t0,t1):
      if 0.0<t<1.0:
          d1,d2=max(0.01,dist*t),max(0.01,dist*(1.0-t))
          v=(roof-z-t*dz)*math.sqrt(2.0*(d1+d2)/(WAVELENGTH_M*d1*d2))
          out=max(out,knife_edge_db(v))
  ```
- **Root Cause:**
  1. **Liên kết chôn hoàn toàn trả `0.00 dB`:** Khi cả hai đầu mút `p0, p1` nằm bên trong hình chiếu XY của tòa nhà và thấp hơn mái (`z < roof`), khoảng cắt slab cho `t0 <= 0.0` và `t1 >= 1.0`. Điều kiện `if 0.0 < t < 1.0:` (và `if t <= 0.0 or t >= 1.0: return 0.0` trong Warp) bỏ qua cả `t0` lẫn `t1`, trả về suy hao **`0.00 dB`** (truyền thông suốt xuyên bê tông!).
  2. **Dùng khoảng cách chiếu ngang `hypot(dx, dy)` và chiều cao đứng `roof - z - t*dz` thay vì hình học nghiêng 3D:** Với đường truyền A2G nghiêng góc $\theta$, ITU-R P.526-16 đòi hỏi khoảng cách nghiêng $d_1, d_2$ dọc tia LOS và khoảng vượt vuông góc $h_\perp = h \cos\theta$. Dùng $d_{\text{horiz}}$ và $h$ làm phồng tham số Fresnel $v$ lên hệ số $(\cos\theta)^{-3/2}$.
- **Impact:** Liên kết trong nhà/chôn dưới mái không bị suy hao; liên kết A2G góc cao bị thổi phồng suy hao nhiễu xạ nhiều dB.
- **Repro/Proof:** Thực thi trực tiếp `roof_loss_rect_db` trong V386 với tòa nhà `(100, 100, 50, -50, 40)`:
  - Liên kết chôn `(80, 100, 10) → (120, 100, 10)`: `roof_loss_rect_db = 0.00 dB`.
  - Liên kết nghiêng 45° `(0, 100, 100) → (100, 100, 0)` qua mái cao `60 m` tại `x = 50`: code trả **`30.91 dB`** so với giá trị 3D chuẩn **`26.38 dB`** (sai lệch **`+4.53 dB`**).

---

### [X4-A-15] Shield V80/V96 hardcode `[10, 990]` và `dt=1.0`; `_move_v80_open` thoát sớm khi `phys_fail != 0` không hoàn năng lượng radio đã trừ
- **Severity:** `MEDIUM`
- **Reachability:** `SHARED_CORE` (khi dùng chế độ có Safety Shield `zhang_reward_no_shield=False`)
- **V386_Status:** `UNFIXED_FROM_V385`
- **Prior_V385_ID:** `W4-A-16`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:62-76, 104-120`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v96_backup.py:103`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:440-443`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:302-339`
- **Evidence:**
  ```python
  # mission_v79_kernels.py:70-76
  if nx - wp.max(0.0, -vx) * v_norm * inv2a < 10.0: return 0
  if nx + wp.max(0.0, vx) * v_norm * inv2a > 990.0: return 0

  # mission_v80_shield.py:440-443
  if phys_fail != 0:
      failed[e] = wp.uint8(1)
      intervention[e] = 0.0
      return
  ```
- **Root Cause:**
  1. `_safe_xy_v79`, `_pair_safe_v79`, và `_rollout_safe_v96` hardcode biên bản đồ `[10.0, 990.0]` (`[10.001, 989.999]`) và `dt = 1.0`.
  2. Trong `mission_v80.py:304`, `debit_actual_radio_v383` trừ pin radio **trước** khi `_move_v80_open` chạy. Nếu `_move_v80_open` gặp `phys_fail != 0` và `return` ở dòng 443 để rollback chuyển động, năng lượng radio đã trừ không được hoàn lại — tạo ra trạng thái thế giới bị hủy bước (`failed = 1`, không di chuyển, không cảm biến) nhưng pin vẫn bị giảm và `step_radio_energy_j > 0`.
- **Impact:** Mất bảo toàn trạng thái rollback khi shield thất bại; vi phạm khả năng mở rộng kích thước bản đồ.
- **Repro/Proof:** Bất kỳ bước nào trong `WarpParallelMissionV80` với `_actual_radio_v383=True`, `zhang_reward_no_shield=False`, và `phys_fail=1` đều có `battery_post = battery_pre - step_radio_energy_j < battery_pre` trong khi bước bị đánh dấu là bị từ chối/rollback (`failed=1`).

---

### [X4-A-16] Các kernel năng lượng và nghỉ hưu legacy không được đồng bộ vá theo V383–V386
- **Severity:** `LOW`
- **Reachability:** `LEGACY` (chỉ chạy khi `_actual_radio_v383=False` hoặc gọi trực tiếp kernel cũ)
- **V386_Status:** `UNFIXED_FROM_V385`
- **Prior_V385_ID:** `W4-A-17`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_listen_v345.py:27-34`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_energy_v252.py:25-33`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/hello_power_v337.py`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/data_power_v343.py`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/ack_power_v373.py`
- **Evidence:**
  ```python
  # radio_listen_v345.py:28-34
  net.radio_listen_energy_j[e,u]=joules
  y=-joules-compensation[e,u]
  value=battery[e,u]+y
  compensation[e,u]=(value-battery[e,u])-y
  battery[e,u]=wp.max(0.0,value)
  if battery[e,u]<=0.0:
      net.radio_alive[e,u]=wp.uint8(0)
  ```
- **Root Cause:** `radio_listen_v345.py` ghi `radio_listen_energy_j = joules` (danh định, không nhân `funded_fraction` khi cạn pin) và quên đặt `compensation[e,u] = 0.0` khi `battery[e,u] <= 0.0`. `commit_retirement_v252` không ghi lại `step_retired_writeoff_j`. Các kernel cộng/trừ từng phần `hello_power_v337`, `data_power_v343`, `ack_power_v373` vẫn tồn tại trong codebase mà không có cơ chế kiểm soát âm/tài trợ của V383–V386.
- **Impact:** Bất kỳ thử nghiệm hồi quy hoặc script cũ nào gọi trực tiếp các kernel này sẽ tái diễn lỗi vượt mức pin và sai lệch Kahan.
- **Repro/Proof:** Gọi `apply_radio_listen_energy_v345` với `battery = 0.05 J`, `joules = 0.25 J`: `radio_listen_energy_j` ghi nhận `0.25 J` (gấp `5×` năng lượng thực có) và `compensation[e,u]` vẫn giữ giá trị khác 0 sau khi pin chạm `0.0`.

---

### [X4-A-17] Che khuất cảm biến 3D chỉ bắn 1 tia tới tâm ô `(cx, cy, 0)` trên ô `50m × 50m`
- **Severity:** `LOW`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `UNFIXED_FROM_V385`
- **Prior_V385_ID:** `W4-A-11`
- **Bug_Class:** `RESEARCH_DESIGN`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:238-295`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/sensing_v267.py:10-23`
- **Evidence:** Trong `_sense_visible_lane_v249`, khả năng quan sát của một ô lưới `50m × 50m` được quyết định bằng một phép kiểm tra cắt đoạn thẳng 3D duy nhất từ vị trí UAV tới tâm ô `(cx, cy, 0.0)`.
- **Root Cause:** Xấp xỉ lấy mẫu điểm đơn (single-ray center sampling) để tiết kiệm chi phí GPU thay vì tính phần trăm diện tích ô bị che khuất (fractional occlusion).
- **Impact:** Gây hiện tượng nhị phân toàn phần/không (shadow aliasing): chỉ cần góc tòa nhà chắn tia tới tâm ô thì toàn bộ diện tích `2500 m^2` của ô bị coi là mù hoàn toàn, và ngược lại.
- **Repro/Proof:** Ô `[500, 550] × [500, 550]` có tâm `(525, 525, 0)`. Nếu một tòa nhà chắn tia tới `(525, 525, 0)` nhưng `90%` diện tích ô vẫn thấy rõ từ trên cao, cảm biến vẫn bỏ qua toàn bộ ô đó.

---

### [X4-A-18] `third_party/UavNetSim/energy/energy_model.py` không trừ năng lượng bay, hover power gấp `8.14×` Zeng 2019, `test()` crash
- **Severity:** `LOW`
- **Reachability:** `LEGACY`
- **V386_Status:** `UNFIXED_FROM_V385`
- **Prior_V385_ID:** `W4-A-18`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `third_party/UavNetSim/energy/energy_model.py`
- **Evidence:** Bản gốc `UavNetSim` trong `third_party/` không đổi từ V382–V386: không có vòng lặp trừ năng lượng bay vào pin, công suất treo (`hover power`) tính ra lớn gấp `8.14×` so với mô hình Zeng 2019 (`168.49 W`), và hàm `test()` bị lỗi runtime khi chạy trực tiếp.
- **Root Cause:** Mã nguồn bên thứ ba chưa được sửa (và không nằm trong đường chạy chính của Neighbor82 Warp).
- **Impact:** Không ảnh hưởng trực tiếp đến Neighbor82 Warp, nhưng sẽ gây sai lệch nghiêm trọng nếu dùng làm đối chứng năng lượng SimPy/UavNetSim.
- **Repro/Proof:** Không có thay đổi nào trong `third_party/` giữa V385 và V386 (`diff -rq` trống hoàn toàn).

---

### [X4-A-19] Tích phân Euler bán ẩn `pos += v_new * dt` khớp chính xác Zhang et al. (2024) Eq. (1)
- **Severity:** `INFO`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `RECLASSIFIED_FROM_V385`
- **Prior_V385_ID:** `W4-A-09`
- **Bug_Class:** `RESEARCH_DESIGN` (Đúng thiết kế bài báo — KHÔNG phải `CODE_BUG`)
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:34-35`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:458-459`
- **Evidence:**
  ```python
  # zhang_no_shield_v284.py:34-35
  pos[e,u,0]=pos[e,u,0]+vx*dt_s
  pos[e,u,1]=pos[e,u,1]+vy*dt_s
  ```
- **Root Cause & Paper Verification:** Đối chiếu trực tiếp trang 3830 (PDF trang 4) của Zhang et al. (2024), phương trình (1) định nghĩa tường minh:
  $$v_{i,t+1} = \frac{\text{clip}(\|v_{i,t} + \frac{F_{i,t}}{m}\Delta t\|, v_{\min}, v_{\max})}{\|v_{i,t} + \frac{F_{i,t}}{m}\Delta t\|}\left(v_{i,t} + \frac{F_{i,t}}{m}\Delta t\right), \quad u_{i,t+1} = u_{i,t} + v_{i,t+1}\Delta t$$
  Bản thân bài báo gốc sử dụng tích phân Euler bán ẩn (bỏ số hạng $-\frac{1}{2}a\Delta t^2$). Do đó việc cài đặt `pos += v_new * dt_s` là trung thành tuyệt đối với Zhang Eq. (1) và được tái phân loại chính thức từ lỗi V385 (`W4-A-09`) sang `RESEARCH_DESIGN`.
- **Impact:** Không có lỗi lập trình so với đặc tả Zhang (2024); chỉ cần lưu ý khi so sánh với động lực học liên tục bậc hai trong vật lý cổ điển.
