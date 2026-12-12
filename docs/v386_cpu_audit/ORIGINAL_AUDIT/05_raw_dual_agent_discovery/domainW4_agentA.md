# BÁO CÁO KIỂM TOÁN ĐỘC LẬP V385 — DOMAIN W4 (DISCOVERY AGENT A)

**Phạm vi:** Mission Dynamics, Geometry, Sensing, Obstacles (`_obstacle3_v385`), NFZ/No-Shield, Rotary & Radio Energy Conservation (`E_total = E_fly + E_comm + E_sense`, `energy_preflight_v383.py`, `radio_energy_v383.py`, RX Union `V384`), và Moving PHY (`V330`).  
**Mã nguồn kiểm toán (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v385/V385_FULL_SOURCE_ROOT_CAUSES_CPU_EVIDENCE_20261210/SOURCE`  
**Cấu hình thực thi chính (Neighbor82):** `OneHopWorldV365` (`scripts/gpu/one_hop_world_v365.py`) -> `RadioListenWorldV345` -> `DataPowerWorldV343` -> `HelloRecipientWorldV341` -> `HelloPowerWorldV337` -> `WarpParallelMissionV80` -> `WarpParallelMissionV79`, kết hợp `research/zhang_xue/configs/production_uavnetsim_a2a_dsdv_v336_alt100_autofov.yaml` và `scripts/gpu/train_one_hop_power_v365.py`.

---

## Tóm tắt điều hành & Xác minh các bản vá V383–V385

### 1. Các lỗi cũ ĐÃ ĐƯỢC VÁ THÀNH CÔNG trong V383–V385
- **Preflight retirement tách 2 pha (`energy_preflight_v383.py`):** `snapshot_preflight_v383` quyết định `preflight_retire_v383` một lần từ pin trước MAC; `commit_retirement_v383` chỉ ghi xóa đúng các UAV đã đánh dấu, không còn bị radio drain làm rơi xuống dưới `reserve_j` giữa bước.
- **Gom trừ năng lượng radio vào 1 kernel (`radio_energy_v383.py:debit_actual_radio_v383`):** Loại bỏ lỗi âm năng lượng đơn lẻ (`delta < 0` ở HELLO/DATA/ACK) gây cộng ngược pin vượt `e_max_j`, có guard `joules < 0.0 -> net.overflow[e] = 1` kèm `reject_mac_overflow_v248` ngay sau đó (`mission_v80.py:309-311`).
- **Moving PHY accumulator reset & budget (`events_v67.py:458-479`):** Đã thêm `clear_accumulators=(slice_index == 0)` và `event_budget_baseline=self._v330_events_start`, chấm dứt lỗi mất 99% airtime/năng lượng trên 100 lát `10 ms`.
- **Collision Eq. (31) per-UAV binary (`zhang_no_shield_v284.py:65,106`) & reset `zhang_violations` (`diagnostic_reset_v383.py`, `mission_v79.py:252-253`):** Đã thêm `break` sau va chạm đầu tiên của mỗi UAV (khớp binary indicator Eq. 31) và xóa `zhang_violations` khi reset hoặc mỗi bước.
- **No-shield final-step sensing/penalty (`mission_v80.py:150,324,352,384,391`):** Đã thêm `battery_pre_motion_v384` giúp bước cạn pin cuối cùng không bị mất sensing hoặc miễn phạt.
- **Giới hạn 4 bước của `_vc_max_disc_v96` (`mission_v96_backup.py:61-63`):** Đã thay bằng nghiệm giải tích `n = ceil((sqrt(1 + 8*y) - 1)/2)`, bỏ trần `n=4`.
- **Không double-count RX trong mode-2 (`event_finish_v383.py:119,171`, `event_queue_v383.py:369`):** Các cộng dồn decoded-RX cũ đều đã chặn bằng `dims.route_mode != 2`.

### 2. Tổng hợp các lỗi PHÁT HIỆN MỚI và CÒN MỞ trong V385 (**18 lỗi**)

| Mức độ | `ACTIVE_NEIGHBOR82` | `SHARED_CORE` | `LEGACY` | Tổng |
|---|---:|---:|---:|---:|
| **P0** | 4 (`W4-A-01`..`04`) | 0 | 0 | **4** |
| **P1** | 7 (`W4-A-05`..`11`) | 3 (`W4-A-13`..`15`) | 1 (`W4-A-16`) | **11** |
| **P2** | 1 (`W4-A-12`) | 0 | 2 (`W4-A-17`..`18`) | **3** |
| **Tổng** | **12** | **3** | **3** | **18** |

---

## Chi tiết các lỗi phát hiện

### [W4-A-01] Sidecar ACK overlap (additive `total_us`) bất nhất với RX union (`V384`), cắt bớt `listen_s` và phá vỡ chặn trên `full_step_reserve_j`
- **Severity:** P0
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `NEW_V383_V385`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:3-4,25-45`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:67,87,96-102`
  - `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:45-53`
  - `scripts/gpu/radio_listen_world_v345.py:36-39`
- **Evidence:**
  - `radio_energy_v383.py:3-4`: `"Mode-2 source ACK sidecars may overlap a main TX, as in pinned UavNetSim. Their airtime is additive; this kernel does not impose a new duplex model."`
  - `radio_energy_v383.py:39,42`:
    ```python
    listen_s=wp.max(0.0,dt_s-float(total_us)*1.e-6)
    decoded_s=wp.min(listen_s,wp.max(0.0,float(net.rx_decoded_airtime_us[e,u])*1.e-6))
    listen_j=idle_w*listen_s+(rx_w-idle_w)*decoded_s
    ```
  - `source_overlap_v383.py:67,87,96-102`: `rx_decoded_airtime_us` chỉ cộng `dt` khi `not rx_txing` (tức **union** thực của main TX và sidecar ACK).
  - `rotary_energy.py:53` & `radio_listen_world_v345.py:38-39`: `steady_full_step_reserve_j` chỉ dự phòng đúng `dt_s * max(rf_pa_dc_power_w(0.5), rx_w)` = `3.0 J` cho `1.0 s` phát/thu bổ sung nhau.
- **Root Cause:** `total_us = main_tx_us + ack_us` là tổng **cộng dồn (additive)** cho phép chồng lấn giữa main TX và tối đa `SOURCE_PHY_ACK_CAP = 8` sidecar ACK, trong khi `rx_decoded_airtime_us` đo theo **hợp (union)** và `listen_s = max(0, dt_s - total_us * 1e-6)` lại giả định TX không chồng lấn.
- **Impact:**
  1. Phá vỡ bảo toàn thời gian và năng lượng: mỗi khoảng chồng lấn $\Delta_{\text{ov}}$ giữa main TX và sidecar ACK bị trừ kép khỏi `listen_s`, làm thiếu $\text{idle\_w}\cdot\Delta_{\text{ov}}$ (hoặc cắt cụt `decoded_s` hợp lệ nếu `rx_decoded_airtime_us > listen_s`).
  2. Phá vỡ chặn trên `full_step_reserve_j`: khi `total_us > 1_000_000 µs` ở `0.5 W`, năng lượng TX vượt `3.0 J`, khiến UAV đã qua preflight vẫn có thể tiêu thụ vượt ngân sách dự phòng.
- **Repro/Proof:**
  - Chạy trực tiếp trên `rotary_energy.py` của V385: `steady_full_step_reserve_j(40.0, 1.0, 0.5) = 804.6380 J` (trong đó phần radio tối đa `P_tx_dc(0.5 W) = 3.0000 J`).
  - Trường hợp 1 (chồng lấn vượt 1 s): `0.90 s` main TX (`0.5 W`) + `0.15 s` sidecar ACK chồng lên main TX (`0.5 W`), `0.10 s` còn lại RX bận (`0.25 W`). Kernel tính `total_us = 1,050,000 µs` $\Rightarrow$ `tx_j = 3.1500 J > 3.0000 J` (vượt reserve) và `listen_s = max(0, 1.0 - 1.05) = 0.0000 s` $\Rightarrow$ **bỏ sót `0.0250 J`** năng lượng RX thực tế.
  - Trường hợp 2 (chồng lấn dưới 1 s): `0.50 s` main TX + `0.10 s` sidecar ACK chồng hoàn toàn lên main TX. Thời gian rảnh/nghe thực là `0.50 s`, nhưng `listen_s = 1.0 - 0.60 = 0.40 s` $\Rightarrow$ thiếu **`0.0200 J`** (idle `0.20 W`) hoặc **`0.0250 J`** (RX `0.25 W`).

---

### [W4-A-02] `train_one_hop_power_v365.py` bỏ qua `step_radio_energy_j` (actual clamped debit) gây âm `propulsion_j` / crash và phá vỡ phân rã `E_total = E_fly + E_comm + E_sense`
- **Severity:** P0
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `NEW_V383_V385`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:152,304-308`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:44,49-53`
  - `scripts/gpu/train_one_hop_power_v365.py:281-316`
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:44`
- **Evidence:**
  - `mission_v80.py:152,306` cấp phát và ghi `w["step_radio_energy_j"] = wp.min(battery[e,u], joules)` (năng lượng radio thực sự trừ được từ pin), nhưng **không một file nào trong toàn bộ `scripts/gpu/` đọc buffer này**.
  - `train_one_hop_power_v365.py:287-307`: tự cộng lại `hello_j + data_j + other_j + listen_j` từ `tx_airtime` và `radio_listen_energy_j` (chưa clamp theo `battery[e,u]`) rồi lấy phần dư:
    ```python
    propulsion_j=drain-retired_j-(hello_j+data_j+other_j+listen_j)
    if min(hello_j,data_j,other_j,listen_j,propulsion_j)<-1e-3:
        raise RuntimeError(f"V373 negative energy: ...")
    ```
  - `zhang_no_shield_v284.py:44`: `step_j = (p_blade + p_ind + p_par + 15.0) * dt_s + pa_dc_w * air_s`. Toàn bộ `15.0 W` avionics bị gộp vào `energy_flight_j` (`propulsion_j`), và không hề có thành phần `E_sense` riêng.
- **Root Cause:**
  1. `debit_actual_radio_v383` ghi `net.radio_listen_energy_j[e,u] = listen_j` (giá trị yêu cầu, chưa clamp) trong khi `battery` bị clamp về `0.0`. `train_one_hop_power_v365.py` không dùng `step_radio_energy_j` mà lấy `drain - retired_j - radio_requested`.
  2. Mô hình năng lượng không tách `E_sense` (cảm biến/camera/gimbal) khỏi `E_fly`, mà cộng gộp hằng số `15.0 W` vào `energy_flight_j`.
- **Impact:**
  - Khi `energy_full_step_preflight=False` (hoặc khi `joules` vượt phần pin còn lại do `W4-A-01`), `drain < hello_j + data_j + other_j + listen_j` $\Rightarrow$ `propulsion_j < -1e-3` làm **crash ngay training loop** với `RuntimeError("V373 negative energy")`.
  - Bảng kế toán `E_total = E_fly + E_comm + E_sense` không còn đúng nghĩa vật lý: `E_sense = 0` (vắng mặt hoàn toàn) và `E_fly` bị cộng dồn thêm `15.0 J/s` avionics cho mỗi UAV đang sống.
- **Repro/Proof:**
  - Với `battery_pre = 0.1000 J`, `tx_us = 5000 µs` ở `0.5 W` (`0.015 J`), `rx_us = 200_000 µs`, `idle_w = 0.20 W`, `rx_w = 0.25 W`:
    - `listen_j = 0.20 * 0.995 + 0.05 * 0.20 = 0.2090 J`
    - `radio_req = 0.015 + 0.2090 = 0.2240 J`, `actual_debit = min(0.10, 0.2240) = 0.1000 J`, `drain = 0.1000 J`.
    - `train_one_hop_power_v365.py:305` tính `propulsion_j = 0.1000 - 0.0 - 0.2240 = -0.12400 J < -1e-3` $\Rightarrow$ **CRASH**.

---

### [W4-A-03] `mission_v288.py` không latch `above[e,c]` (bơm thưởng `+10.0` vô hạn) và bỏ quên chia `/256.0` khi `static_raw_count == 0`
- **Severity:** P0
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `STILL_OPEN_V385`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:64-81`
  - `scripts/gpu/radio_listen_world_v345.py:72,79`
- **Evidence:**
  ```python
  plus=float(net.ledger_pos[e,u,u,c])
  minus=float(net.ledger_neg[e,u,u,c])
  ...
  ds=_ds_v79(p,n,logmf,logme)
  ...
  currently_above=ds[0]>=threshold
  if currently_above and above[e,c]==wp.uint8(0):
      crossings[e,c]=wp.uint8(1)
  above[e,c]=wp.uint8(1) if currently_above else wp.uint8(0)
  ```
- **Root Cause:**
  1. Dòng 81 gán lại `above[e,c] = 0` mỗi khi `ds[0]` rớt xuống dưới `confirm_th = 0.95` (thay vì latch một lần mỗi cell/episode như Zhang Eq. 28).
  2. Dòng 66–67 đọc thẳng `ledger_pos` / `ledger_neg` mà không nhận tham số `static_raw_count` và `eta` để chia `/256.0` (định dạng UQ8.8 khi `static_raw_count == 0`).
- **Impact:** Trong `OneHopWorldV365` (kế thừa `RadioListenWorldV345`, gọi `apply_zhang_reward_v288` mỗi bước), agent có thể lơ lửng trên một mục tiêu thật (`pd=0.9`, `pf=0.1`, `mf=me=0.8`) để `m(F)` dao động qua lại ngưỡng `0.95`, nhận thưởng `+10.0` (`OMEGA2_V288`) lặp lại vô hạn trên cùng một cell, làm méo hoàn toàn mục tiêu học tập.
- **Repro/Proof:**
  - Kiểm chứng trực tiếp công thức `_ds_v79` với `ds_mf = ds_me = 0.8`, `confirm_th = 0.95`:
    - `(p=2, n=0)` $\rightarrow$ `m(F) = 0.960000 >= 0.95` $\Rightarrow$ **`+10.0`** (`above = 1`)
    - `(p=2, n=1)` (1 lần miss `1-pd = 0.1`) $\rightarrow$ `m(F) = 0.827586 < 0.95` $\Rightarrow$ **`above = 0` (unlatch!)**
    - `(p=3, n=1)` $\rightarrow$ `m(F) = 0.961240 >= 0.95` $\Rightarrow$ **`+10.0` lần 2**
    - `(p=3, n=2)` $\rightarrow$ `m(F) = 0.832215 < 0.95` $\Rightarrow$ **`above = 0`**
    - `(p=4, n=2)` $\rightarrow$ `m(F) = 0.961479 >= 0.95` $\Rightarrow$ **`+10.0` lần 3** (lặp vô hạn).
  - Nếu `static_raw_count == 0`: 1 quan sát UQ8.8 `(p=256, n=0)` cho `m(F) = 1.000000` ngay ở lần nhìn đầu tiên.

---

### [W4-A-04] `train_one_hop_power_v365.py` tính `idle_baseline` từ `active` TRƯỚC preflight gây bơm thưởng ảo khi UAV retire; `_frame_radio_energy_j_per_world` bỏ sót `ack_power_w_v373` và hardcode `1.0 W`
- **Severity:** P0
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `NEW_V385`
- **File:Line:**
  - `scripts/gpu/train_one_hop_power_v365.py:260,345-361`
  - `scripts/gpu/train_joint_radio_v345.py:58-90`
- **Evidence:**
  - `train_one_hop_power_v365.py:260`: `active = obs[..., 9].detach().cpu() > .5` (lấy trước `world.step_radio_power`).
  - `train_one_hop_power_v365.py:356`: `idle_baseline = active.to(torch.float32).sum(-1) * float(idle_power_w * world.params.dt_s)`.
  - `train_joint_radio_v345.py:66`: `energy = (us * 1e-6 + correction + radio_rx_idle).sum(-1)` — thiếu hoàn toàn `(ack_power_w - 0.1)/0.2 * ack_us * 1e-6` và hardcode baseline `1.0 W`.
- **Root Cause:** Khi UAV `u` ở trạng thái `0 < battery_pre < full_step_reserve_j`, `obs[...,9]` vẫn bằng `1.0` (`active = True`). Trong `step_radio_power`, `mute_unfunded_v252` tắt `radio_alive = 0` nên UAV `u` tiêu thụ `0.0 J` radio. Tuy nhiên dòng 356 vẫn cộng `idle_power_w * dt_s` vào `idle_baseline` cấp world (cộng gộp cho cả 6 UAV), làm giảm oan `avoidable_energy = clamp(radio_energy - idle_baseline, 0)` của các UAV còn sống khác trong đội.
- **Impact:** Mỗi UAV retire ở preflight tạo ra một khoản giảm phạt ảo tương đương `+10.0 * idle_power_w * dt_s` trong reward (tạo động cơ sai lệch về cuối pin). Ngoài ra mọi caller dùng `_frame_radio_energy_j_per_world` trực tiếp (như `train_joint_radio_v345.py`) vẫn bỏ sót toàn bộ ACK extra energy.
- **Repro/Proof:**
  - 1 UAV retire tại preflight + 5 UAV còn sống, `idle_power_w = 0.20 W`, `dt_s = 1.0 s`.
  - 5 UAV còn sống tiêu thụ tổng `radio_energy = 5 * 0.20 + 0.25 (TX/RX) = 1.25 J`.
  - Đúng: `idle_baseline_true = 5 * 0.20 = 1.00 J` $\Rightarrow$ `avoidable = 0.25 J` $\Rightarrow$ phạt `-10 * 0.25 = -2.50`.
  - Code V385: `active.sum() = 6` $\Rightarrow$ `idle_baseline = 1.20 J` $\Rightarrow$ `avoidable = max(0, 1.25 - 1.20) = 0.05 J` $\Rightarrow$ phạt `-0.50` $\Rightarrow$ **bơm thưởng ảo `+2.00` điểm** (bằng đúng 1 lần giao GCS novel evidence!).

---

### [W4-A-05] `_obstacle3_v385` trộn khoảng cách cạnh gần nhất với vector tâm (mất kích thước & dấu âm), nhảy vọt tại sentinel `(1,1,1)`, hardcode `map_size=1000.0` và bỏ qua độ cao 3D
- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `NEW_V385`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:82-162`
- **Evidence:**
  ```python
  output[e,u,3*k]=1.0; output[e,u,3*k+1]=1.0; output[e,u,3*k+2]=1.0  # lines 98-100
  ...
  eligible=edge2>last_d2 or (edge2==last_d2 and j>last_j)            # line 123
  ...
  output[e,u,3*k]=wp.sqrt(best_edge2)/map_size                       # line 132 (edge dist)
  output[e,u,3*k+1]=best_x/map_size                                  # line 133 (x - cx: center!)
  output[e,u,3*k+2]=best_y/map_size                                  # line 134 (y - cy: center!)
  ...
  world._launch(kernel,(world.envs,6),[ ..., float(p.fov_radius_m), 1000.0 ])  # line 160
  ```
- **Root Cause:**
  1. Feature 0 đo tới **cạnh gần nhất** (`sqrt(best_edge2)`), nhưng Feature 1–2 đo tới **tâm** (`x-cx, y-cy`) mà không cung cấp `(hx, hy)` và không mang dấu âm (signed distance) khi UAV đã lọt vào bên trong hình chữ nhật (`edge2 == 0`).
  2. Sentinel `(1.0, 1.0, 1.0)` tuy tách biệt khỏi miền `[-0.25, 0.25]` nhưng tạo bước nhảy gián đoạn lớn (`0.10 -> 1.0`) ngay khi vật cản ra/vào biên FoV `100 m`, gây gradient sốc cho MLP Actor/Critic.
  3. Khi nhiều tòa nhà có cùng `edge2` (ví dụ cùng `0.0` hoặc đối xứng), dòng 123–124 phá hòa bằng chỉ số mảng `j` thay vì khoảng cách tâm `d2` (mất tính bất biến theo thứ tự danh sách tòa nhà).
  4. Dòng 160 hardcode `1000.0` thay vì `p.map_size_m`, và kernel không đọc `positions[e,u,2]` hay chiều cao mái tòa nhà (`buildings[idx, 4]` / `75.0 m`).
- **Impact:** Agent không thể suy ra biên thực tế hay hướng thoát ngắn nhất khi bay sát/trong tòa nhà hình chữ nhật có kích thước ngẫu nhiên (`randomize_sizes: true` trong YAML V336); các kịch bản có `uav_alt_m > rect_building_height_m` hoặc `map_size_m != 1000.0` nhận quan sát sai hoàn toàn.
- **Repro/Proof:**
  - Tòa nhà A `[450, 550] x [450, 550]` (`cx=500, cy=500, hx=50, hy=50`), UAV ở `(450, 500)` (chạm mép ngoài) vs `(480, 500)` (sâu `30 m` bên trong): cả hai cho `output[3*k] = 0.000`, chỉ khác `dx/1000` (`-0.05` vs `-0.02`) mà mạng không biết `hx = 50 m` hay `hx = 20 m`.
  - Khi UAV ở `(399.9, 500)` (`edge = 50.1 m`), nếu `fov = 50 m`: bộ ba nhảy từ `(0.050, -0.100, 0.000)` lên `(1.000, 1.000, 1.000)` ($\Delta L_2 = 1.756$).

---

### [W4-A-06] RX Union Energy (`_source_overlap_energy_v384`) giả định 3 máy thu song song khi `source_multichannel != 0` và mâu thuẫn với metadata báo cáo
- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `NEW_V384_V385`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:96-102`
  - `scripts/gpu/train_joint_radio_v345.py:273`
- **Evidence:**
  ```python
  if dims.radio_listen_energy != 0 and not rx_txing:
      busy_rf_w = (p_ch1 + p_ch6 + p_ch11 if dims.source_multichannel == 0
                   else wp.max(p_ch1, wp.max(p_ch6, p_ch11)))
      if busy_rf_w >= cca_th:
          s.rx_decoded_airtime_us[e,rx] += dt
  ```
  - `train_joint_radio_v345.py:273`: `'caveat': 'RX time counts only successfully decoded PHY frames; failed receives/CCA are charged idle.'`
- **Root Cause:**
  1. Khi bật `source_multichannel`, một transceiver đơn chỉ nghe trên 1 kênh hiện hành, nhưng `wp.max(p_ch1, p_ch6, p_ch11)` kích hoạt trạng thái RX bận nếu **bất kỳ** kênh nào trong 3 kênh 1/6/11 vượt `cca_th`, phóng đại năng lượng RX lên tới `3x` trên kênh không nghe.
  2. Báo cáo JSON của `train_joint_radio_v345.py` vẫn giữ nguyên mô tả semantics V345 cũ, trái ngược hoàn toàn với semantics RX union V384 (vốn tính cả failed RX và overheard frames).
- **Impact:** Sai lệch kế toán năng lượng RX trong mọi ablation đa kênh (`source_multichannel=True`) và sai lệch tuyên bố khoa học trong artifact JSON của `train_joint_radio_v345.py`.
- **Repro/Proof:** Trong cấu hình 3 kênh (`ch1, ch6, ch11`), UAV `rx` nghe kênh 1 (rảnh, `p_ch1 = 0`), trong khi cặp khác truyền trên kênh 6 (`p_ch6 >= cca_th`) trong `0.4 s`. `wp.max(0, p_ch6, 0) >= cca_th` $\Rightarrow$ `rx` vẫn bị tính `0.4 s * (rx_w - idle_w)` năng lượng RX dù kênh 1 hoàn toàn yên tĩnh.

---

### [W4-A-07] Bản vá `battery_pre_motion_v384` vẫn bỏ qua UAV hết pin như vật cản tĩnh ở bước sau, cho phép bay miễn phí bước cuối khi tắt preflight, và không chặn `failed[e]` trong `_zhang_penalty_v284`
- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `PARTIALLY_FIXED_V384`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:324,352,369,383-396`
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:48,73,99,146,184`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:516-520`
- **Evidence:**
  - `zhang_no_shield_v284.py:99` & `184`: `if j == i or battery[e, j] <= 0.0: continue`.
  - `zhang_no_shield_v284.py:48`: `battery[e, u] = wp.max(0.0, t_k)` sau khi đã cập nhật toàn bộ `pos += v * dt_s`.
  - `mission_v79_kernels.py:516-520` ghi đè `reward[e] = -fail_pen` khi `failed[e] != 0`, nhưng `mission_v80.py:383-387` gọi `_zhang_penalty_v284` ngay sau đó mà chỉ kiểm tra `blocked[e]`, không kiểm tra `failed[e]` (khác với `mission_v288.py:60`).
- **Root Cause:** V384 chỉ snapshot `battery_pre_motion_v384` để sửa bước cuối của chính UAV sắp hết pin, nhưng vẫn giữ điều kiện `battery[e, j] <= 0.0: continue` cho đối thủ va chạm `j`, trái ngược với `flight_safety_energy.py:375` và `mission_v80_shield.py:405` (coi UAV hết pin là vật cản tĩnh không biến mất).
- **Impact:**
  1. Ở bước `t+1` sau khi UAV `j` cạn pin, UAV `i` còn sống có thể bay xuyên qua tọa độ UAV `j` (`d = 0 m < 50 m`) mà nhận phạt `collision = 0`.
  2. Khi `energy_full_step_preflight=False`, UAV chỉ còn `1.0 J` vẫn bay đủ `40 m` tốn `721.94 J` (bảo toàn năng lượng sai lệch `720.94 J`).
  3. Khi `failed[e] != 0` nhưng `step_blocked[e] == 0`, `_zhang_penalty_v284` cộng thêm phạt lên trên `-fail_pen`, phá vỡ bất biến "chỉ trả `-fail_pen`" của `_reward_v79:516-520`.
- **Repro/Proof:** UAV `0` cạn pin tại `(500, 500)` ở bước `t`. Bước `t+1`, `battery_pre_motion_v384[e, 0] == 0.0`. UAV `1` bay tới `(500, 500)` (`d = 0.0 m < 50.0 m`): dòng 99 bỏ qua `j = 0` $\Rightarrow$ `collision = 0`, `zhang_r = 0.0` (đúng phải `-30.0`).

---

### [W4-A-08] `_zhang_penalty_v284` chỉ kiểm tra điểm cuối (bỏ sót xuyên góc tòa nhà và va chạm giữa bước); `_extra_swept_penalty_v306` cộng `+2`/cặp gây double-counting so với Eq. (31)
- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `STILL_OPEN_V385`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:72-106,183-201`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:23,388`
- **Evidence:**
  - `mission_v80.py:23`: `swept_penalty_optin: bool = False` (tắt mặc định trong Neighbor82).
  - `zhang_no_shield_v284.py:183-201`: khi bật opt-in, mỗi cặp `(i, j)` vi phạm giữa bước cộng `extra_pair += 2` mà không kiểm tra xem `i` hoặc `j` đã bị tính va chạm ở endpoint với UAV thứ ba `k` hay chưa, cũng không dùng binary indicator mỗi UAV.
- **Root Cause:** Ở `v_max = 40 m/s, dt = 1 s`, bước dịch chuyển `40 m` dài gần bằng `uav_safe_distance_m = 50 m` và rộng bằng nửa cạnh tòa nhà. Chỉ kiểm tra điểm cuối bỏ sót hoàn toàn quỹ đạo cắt góc và cắt chéo đối đầu.
- **Impact:** Agent có thể xuyên góc tòa nhà hoặc lướt cắt mặt UAV khác ở tốc độ tương đối `80 m/s` mà không bị phạt; ngược lại nếu bật `swept_penalty_optin=True`, một UAV cắt ngang 3 cặp sẽ bị phạt nhiều lần (lệch với định nghĩa binary per-UAV đã vá ở `_zhang_penalty_v284:106`).
- **Repro/Proof:**
  - Xuyên góc tòa nhà `[450, 550]^2`: `(449, 475) -> (475, 449)` có độ dài `36.77 m <= 40 m`, trung điểm `(462, 462)` lọt sâu `12.0 m` vào trong tòa nhà, nhưng `entry = 0`.
  - Va chạm đối đầu: `p1 = (40, 30.1), v1 = (-40, 0)` và `p2 = (0, 0), v2 = (+40, 0)` cho `d(0) = 50.06 m`, `d(1) = 50.06 m`, nhưng tại `t = 0.5 s`: `d(0.5) = 30.10 m < 50 m` $\Rightarrow$ `collision = 0`.

---

### [W4-A-09] Động học bán ẩn `p_{t+1} = p_t + v_{t+1} * dt` sai lệch với Zhang (2024) Eq. (1) tới `4.0 m`/bước ở `a_max = 8 m/s²`
- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `STILL_OPEN_V385`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:96-112`
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:34-35`
- **Evidence:**
  - `mission_v80_shield.py:105-106`: `vx = vel[e,u,0] + ax * force_scale * a_max * dt_s`.
  - `zhang_no_shield_v284.py:34-35`: `pos[e,u,0] = pos[e,u,0] + vx * dt_s`.
- **Root Cause:** Dùng tích phân semi-implicit Euler (`p + v_{t+1} * dt`) thay vì động học gia tốc đều $p_{t+1} = p_t + v_t \Delta t + \frac{1}{2} a \Delta t^2$ theo Zhang (2024) Eq. (1).
- **Impact:** Sai số vị trí hệ thống $\frac{1}{2} a \Delta t^2$ ở mỗi bước tăng/giảm tốc, làm dịch chuyển vị trí cảm biến, kiểm tra va chạm và khoảng cách truyền sóng PHY.
- **Repro/Proof:** Với `v_0 = (0, 0)`, `a = (8, 0) m/s²`, `dt = 1.0 s`: động học đều cho `p_1 = (4.0, 0.0) m`, trong khi code dịch chuyển tới `p_1 = (8.0, 0.0) m` (sai lệch `+4.0 m`, bằng `+100%` quãng đường bước đầu).

---

### [W4-A-10] Năng lượng động cơ trong Warp kernels bỏ qua hoàn toàn gia tốc (`zeng_propulsion_power_with_accel_w` không bao giờ được gọi)
- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `STILL_OPEN_V385`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:38-44`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:462-469`
  - `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:56-81`
  - `research/zhang_xue/configs/production_uavnetsim_a2a_dsdv_v336_alt100_autofov.yaml:51`
- **Evidence:**
  - `zhang_no_shield_v284.py:38-44` chỉ tính Zeng steady-level `p_blade + p_ind + p_par` từ `v_new`, bỏ qua hoàn toàn thrust-tilt $\kappa = \sqrt{1 + (a/g)^2}$ và động năng $\Delta KE / (\eta_{\text{prop}} \Delta t)$ đã được cài sẵn trong `rotary_energy.py:56-81`.
  - YAML dòng 51 đặt `enable_accel_energy: false` và không có nhánh nào trong Warp kernels hỗ trợ bật cờ này.
- **Root Cause:** Bỏ qua số hạng gia tốc khi chuyển mô hình Zeng sang Warp kernel để giữ đơn giản và khớp `steady_full_step_reserve_j`.
- **Impact:** Đánh giá thấp công suất đẩy tới gần `2x` khi UAV tăng tốc mạnh ở `a_max = 8 m/s²`, `v_max = 40 m/s`, làm sai lệch thời lượng bay thực tế (endurance) và khiến `steady_full_step_reserve_j = 804.64 J` không còn là chặn trên vật lý thực.
- **Repro/Proof:** Chạy trực tiếp `rotary_energy.py` của V385 cho chuyển động `v: 32 -> 40 m/s` (`a = 8 m/s²`, `dt = 1 s`, `m = 2.0 kg`, `eta_prop = 0.70`):
  - `zeng_propulsion_power_w(40.0) = 706.94 W`
  - `zeng_propulsion_power_with_accel_w([32,0], [40,0], 1.0) = 1372.02 W`
  - Sai lệch bỏ sót: **`+665.08 W` (`+94.1%`)**.

---

### [W4-A-11] Cảm biến 3D chỉ kiểm tra 1 tia tới tâm ô `(cell_x, cell_y, 0.0)`, gây sai số che khuất nhị phân trên ô `50m x 50m`
- **Severity:** P1
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `STILL_OPEN_V385`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:273-300`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/sensing_v267.py:10-23`
- **Evidence:**
  - Dòng 273–274: `cell_x = (float(ix) + 0.5) * 50.0; cell_y = (float(iy) + 0.5) * 50.0`.
  - Dòng 289: `_segment_hits_rect3d_height_v251(x, y, z, cell_x, cell_y, 0.0, ...)`.
- **Root Cause:** Một ô lưới `50 m x 50 m` (`2500 m²`) chỉ được kiểm tra tầm nhìn bằng đúng 1 tia hình học tới tâm ô ở `z = 0.0`, thay vì lấy mẫu đa điểm hoặc tỉ lệ diện tích nhìn thấy.
- **Impact:** Nếu bóng tòa nhà cao `110 m` che `90%` ô nhưng chừa đúng tâm `(cell_x, cell_y)`, ô vẫn được gán đủ xác suất phát hiện `pd = 0.90`; ngược lại nếu mép mái che lệch qua tâm `0.1 m`, toàn bộ `2500 m²` bị coi là mù hoàn toàn (`0%`).
- **Repro/Proof:** Tòa nhà cao `110 m` tại `[450, 550]^2`, UAV ở `(400, 500, 100)`. Bất kỳ ô nào có tâm nằm sau bóng đổ `x = 450` bị mất hoàn toàn dù phần lớn diện tích ô nằm ngoài bóng, trong khi ô có tâm ngay trước ranh bóng nhận `pd = 0.90` toàn phần.

---

### [W4-A-12] `_zhang_penalty_v284` kiểm tra tòa nhà 2D thuần túy (bỏ qua độ cao `z`) và hardcode biên bản đồ `[0, 1000]`
- **Severity:** P2
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `STILL_OPEN_V385`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:77,87-94`
- **Evidence:**
  - Dòng 77: `if x < 0.0 or x > 1000.0 or y < 0.0 or y > 1000.0:` (hardcode `1000.0`, không truyền `map_size_m`).
  - Dòng 87–89: `if fourth < 0.0: if wp.abs(x-bx)<halfx and wp.abs(y-by)<-fourth: in_building=1` (không đọc `pos[e,i,2]` hay `_rectangle_height_v251`).
- **Root Cause:** Coi tòa nhà như cột cao vô hạn (NFZ 2D) trong hàm phạt va chạm, dù phần cảm biến và PHY đều có chiều cao tòa nhà (`75 m` hoặc `110 m`).
- **Impact:** Ở V336/Neighbor82 hiện hành (`uav_alt_m = 100 m < rect_building_height_m = 110 m`) chưa sai dấu, nhưng bất kỳ cấu hình bay cao hơn mái tòa nhà (ví dụ `120 m` trên mái `75 m` hoặc `110 m`) hoặc đổi kích thước bản đồ sẽ bị phạt va chạm giả `-30` / phạt ngoài biên `-20`.
- **Repro/Proof:** Với `uav_alt_m = 120.0 m`, `rect_building_height_m = 75.0 m`, UAV bay qua `(bx, by, 120.0)` cao hơn mái `45 m` nhưng dòng 88 vẫn gán `in_building = 1` và phạt `-30.0`.

---

### [W4-A-13] Moving PHY V330 vẫn lệch pha `0.00..0.99`, kẹt `rf_positions` tại `t+0.99 s` cuối bước và áp dụng gain tại thời điểm decode cho toàn bộ nhiễu tích lũy
- **Severity:** P1
- **Reachability:** `SHARED_CORE`
- **V385_Status:** `PARTIALLY_FIXED_V383`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:177-207,341-345`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_motion_v330.py:13-31,56-89`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:146-148`
- **Evidence:**
  - `mission_v80.py:177,181`: `for slice_index in range(100): ... float(slice_index / 100.0)` (tức `0.00` đến `0.99`, không bao giờ tính ở `1.00`), và dòng 341 bỏ qua `self._update_phy` sau khi cập nhật vị trí.
  - `source_overlap_v383.py:146-148`: `_source_frame_sinr_v319` nhân `s.rx_rf_exposure_v383[e, n+frame*n+other] * gain` bằng `s.gain` tại thời điểm kết thúc frame (`decode`), dù `apply_source_snapshot_policy_v330` cập nhật `s.gain` mỗi khi UAV di chuyển `>= 1.0 m` (`25 ms` ở `40 m/s`).
- **Root Cause:** Mặc dù V383 đã vá lỗi mất 99% airtime (`clear_accumulators`) và vượt event budget, mô hình Moving PHY vẫn dừng nội suy ở `0.99 s` và dùng tích phân không lưu gain theo từng lát cho nhiễu đồng kênh.
- **Impact:** Cuối bước `t`, `rf_positions` bị tụt lại `0.01 s` (`0.4 m` ở `40 m/s`) so với `positions`. Trong các khung dài (`> 10 ms`) hoặc chuyển tiếp LoS/NLoS ngang góc tòa nhà ở vận tốc tương đối `80 m/s`, nhiễu phát ra khi còn NLoS lại bị nhân với gain LoS tại lúc decode (hoặc ngược lại), làm sai SINR hàng chục dB.
- **Repro/Proof:** Ở `v = 40 m/s`, `slice_index = 99` đặt `rf_positions` tại `x_0 + 39.6 m`, trong khi `_move_nominal_force_v284` đặt `positions` tại `x_0 + 40.0 m`; sai số vị trí `0.40 m` kéo dài sang đầu bước kế tiếp. Với khung bị nhiễu kéo dài `25 ms`, nếu UAV nhiễu ra khỏi bóng tòa nhà ở `t = 24 ms` (gain tăng `+20 dB`), toàn bộ `24 ms` năng lượng nhiễu trước đó bị nhân với gain mới cao hơn `+20 dB`.

---

### [W4-A-14] `debit_actual_radio_v383` trộn `pa_dc_w` khởi tạo từ `params.tx_power_w` với `net.tx_power_current[e]` trong công thức ACK delta
- **Severity:** P1
- **Reachability:** `SHARED_CORE`
- **V385_Status:** `NEW_V383_V385`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:32-37`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:138`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:304-308`
- **Evidence:**
  ```python
  joules=pa_dc_w*float(total_us)*1.e-6
  ...
  joules+=(ack_tx_w_v383(dims,net.tx_power_current[e])-net.tx_power_current[e])*5.e-6*float(ack_us)
  ```
- **Root Cause:** `pa_dc_w` là hằng số cố định tính một lần lúc `__init__` (`0.5 + params.tx_power_w / 0.20`), trong khi các delta (`hello_extra_energy_j`, `data_extra_energy_j`, và dòng 37 cho ACK) lại trừ đi `net.tx_power_current[e]` (giá trị truyền vào `n.step(tx_power_w=...)`).
- **Impact:** Nếu `params.tx_power_w != net.tx_power_current[e]` (ví dụ ablation thay đổi công suất nền động trên runtime), năng lượng cơ sở và năng lượng hiệu chỉnh không triệt tiêu nhau, tạo sai số tuyến tính `5 * (params.tx_power_w - net.tx_power_current[e]) * total_us * 1e-6`.
- **Repro/Proof:** Giả sử `params.tx_power_w = 0.1 W` (`pa_dc_w = 1.0 W`), `net.tx_power_current = 0.2 W`, `ack_tx_power_w = 0.2 W`, `ack_us = 100_000 µs`: dòng 32 tính `0.10 J`, dòng 37 cộng `0.0 J` $\Rightarrow$ tổng `0.10 J`, trong khi công suất DC thực ở `0.2 W` là `0.5 + 0.2/0.2 = 1.5 W` $\Rightarrow$ `0.15 J` (thiếu `33.3%`).

---

### [W4-A-15] `roof_diffraction_v250.py` trả về `0.00 dB` cho liên kết nằm trong tòa nhà và sai lệch `+4.53 dB` trên đường xiên 45° A2G
- **Severity:** P1
- **Reachability:** `SHARED_CORE`
- **V385_Status:** `STILL_OPEN_V385`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py:44-49,54-63,90`
- **Evidence:**
  ```python
  for t in (t0,t1):
      if 0.0<t<1.0:
          d1,d2=max(0.01,dist*t),max(0.01,dist*(1.0-t))
          v=(roof-z-t*dz)*math.sqrt(2.0*(d1+d2)/(WAVELENGTH_M*d1*d2))
  ```
- **Root Cause:**
  1. Điều kiện `0.0 < t < 1.0` loại bỏ cả hai giao điểm `t0 <= 0` và `t1 >= 1` khi toàn bộ đoạn TX–RX nằm bên trong hình chiếu mặt bằng tòa nhà, khiến hàm trả về `0.00 dB` (như LoS hoàn hảo!).
  2. Dùng khoảng cách ngang 2D `dist = hypot(dx, dy)` và độ cao thẳng đứng `roof - z - t*dz` thay vì khoảng cách xiên 3D và khoảng cách vuông góc $h_\perp$ theo ITU-R P.526-16 §4.1.
- **Impact:** Mọi cấu hình `obstacle_model: rooftop_knife_edge` cho suy hao `0 dB` với UAV/GCS nằm trong tòa nhà và phóng đại suy hao đường xiên A2G thêm `~4.5 dB` ở góc nâng 45°.
- **Repro/Proof:** Chạy trực tiếp `roof_loss_rect_db` của V385 với tòa nhà `b = (500, 500, 50, -50, 110)`:
  - Liên kết chôn trong tòa nhà `(480, 500, 50) -> (520, 500, 50)`: `roof_loss_rect_db = 0.00 dB`.
  - Liên kết A2G xiên 45° `(400, 500, 0) -> (600, 500, 200)`: `roof_loss_rect_db = 44.77 dB` so với công thức 3D chuẩn `40.24 dB` (sai lệch **`+4.53 dB`**).

---

### [W4-A-16] Safety Shield V80/V96 hardcode `dt=1.0` và biên `[10, 990]`; `_move_v80_open` không hoàn lại radio energy khi `phys_fail != 0`
- **Severity:** P1
- **Reachability:** `LEGACY`
- **V385_Status:** `PARTIALLY_FIXED_V383`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:66-77,119-125`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:440-443`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v96_backup.py:103,169-170`
- **Evidence:**
  - `_safe_xy_v79:66-76` và `_pair_safe_v79:119-120` không nhận `dt_s` hay `map_size_m` (hardcode `nx = x + vx`, `10.0`, `990.0`).
  - `_move_v80_open:440-443`: khi `phys_fail != 0`, return sớm không trừ propulsion và không reset `vel` về `0` (khác `_move_v79:201-205`), trong khi `debit_actual_radio_v383` (`mission_v80.py:304`) đã trừ pin radio trước đó.
- **Root Cause:** Các hàm phụ trợ hình học cũ giữ chữ ký `dt = 1.0`, `map_size = 1000.0`; và khi tách `debit_actual_radio_v383` ra trước motion trong V383, trạng thái rollback của shield không còn đồng nhất với nhánh trừ pin.
- **Impact:** Shield không thể mở rộng cho `dt_s != 1.0` hay `map_size_m != 1000.0`, và các bước `phys_fail` ở nhánh có shield tạo ra transition đã trừ pin radio nhưng chưa trừ/cập nhật động học.
- **Repro/Proof:** Kiểm tra tĩnh trực tiếp tại `mission_v79_kernels.py:66-76` và `mission_v80.py:304,332`: nếu `phys_fail = 1` ở bước `t`, `battery` đã giảm một lượng `step_radio_energy_j > 0`, trong khi `positions` không đổi và `velocities` giữ nguyên giá trị bước `t-1`.

---

### [W4-A-17] Các kernel năng lượng radio và retirement legacy (`radio_listen_v345.py`, `hello/data/ack_power`, `mission_energy_v252.py`) còn tồn tại với lỗi cũ
- **Severity:** P2
- **Reachability:** `LEGACY`
- **V385_Status:** `STILL_OPEN_V385`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_listen_v345.py:21-34`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/hello_power_v337.py:29-33`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/data_power_v343.py:23-27`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/ack_power_v373.py:34-38`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_energy_v252.py:25-33`
- **Evidence:**
  - `radio_listen_v345.py:21` chỉ kiểm tra `net.radio_alive[e,u] == 0`, không kiểm tra `battery[e,u] <= 0.0` và không đặt `compensation[e,u] = 0.0` khi pin về `0`.
  - `hello_power_v337.py:29-33`, `data_power_v343.py:23-27`, `ack_power_v373.py:34-38`: không chặn `battery > e_max_j` khi `delta < 0`, và `ack_power_v373.py:34` hardcode baseline `0.1 W`.
  - `commit_retirement_v252` vẫn so sánh `battery[e,u] < reserve_j` sau khi radio đã trừ pin.
- **Root Cause:** V383 thay thế các kernel này bằng `debit_actual_radio_v383` và `commit_retirement_v383` trong `mission_v80.py`, nhưng vẫn giữ nguyên các file/kernel cũ không vá để tương thích test cũ.
- **Impact:** Không kích hoạt trong `OneHopWorldV365` V385, nhưng bất kỳ script kiểm thử hoặc nhánh mở rộng nào gọi trực tiếp 5 kernel trên sẽ tái kích hoạt toàn bộ các lỗi P0/P1 cũ.
- **Repro/Proof:** Với `P_hello = 0.025 W` (`delta = -0.00075 J`), gọi trực tiếp `apply_hello_extra_energy_v337` khi `battery = e_max_j` làm `battery = e_max_j + 0.00075 J > e_max_j`.

---

### [W4-A-18] `third_party/UavNetSim/energy/energy_model.py` không trừ năng lượng bay, crash trong `test()`, và công suất hover gấp `8.14x`
- **Severity:** P2
- **Reachability:** `LEGACY`
- **V385_Status:** `STILL_OPEN_V385`
- **File:Line:**
  - `third_party/UavNetSim/energy/energy_model.py:52-60,62-75,82`
- **Evidence:**
  - `energy_monitor()` (dòng 62–75) chỉ đọc `self.my_drone.residual_energy` mỗi `0.1 s` mà không bao giờ trừ `power_consumption(speed) * 0.1`.
  - `test()` (dòng 82): `temp_p, temp_blade, temp_induced, temp_para = self.power_consumption(speed)` trong khi `power_consumption()` (dòng 60) chỉ `return p` (1 float duy nhất) $\Rightarrow$ `TypeError: cannot unpack non-iterable float object`.
  - Tham số trong `third_party/UavNetSim/utils/config.py` cho công suất hover `1371.32 W` so với Zeng (2019) trong `rotary_energy.py` (`168.49 W`, lệch `8.14x`).
- **Root Cause:** Mã nguồn `third_party/UavNetSim` được giữ nguyên đóng băng từ upstream.
- **Impact:** Chỉ ảnh hưởng đường chạy SimPy legacy, không ảnh hưởng Warp runtime V385.
- **Repro/Proof:** Gọi `EnergyModel.test()` ném ngay `TypeError` tại dòng 82; `power_consumption(0.0)` của UavNetSim cho `1371.32 W` so với `zeng_propulsion_power_w(0.0) = 168.49 W` (`1371.32 / 168.49 = 8.14x`).
