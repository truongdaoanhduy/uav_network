# Báo Cáo Kiểm Toán Độc Lập V385 — Domain W4 (Discovery Agent B)

- **Phạm vi Domain W4**: Mission Dynamics, Geometry, Sensing, Obstacles (`_obstacle3_v385`), NFZ / No-Shield, Rotary & Radio Energy Conservation (bao gồm Kahan compensation và bộ đôi V383/V384), và Moving PHY (`_network_moving_phy_v330`).
- **Nguồn kiểm toán (READ-ONLY)**: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v385/V385_FULL_SOURCE_ROOT_CAUSES_CPU_EVIDENCE_20261210/SOURCE`
- **Bài báo tham chiếu**:
  - Xue et al. (2026), *Electronics* 15(9):1875 (`electronics-15-01875.pdf`)
  - Zhang et al. (2024), *Enhancing Multi-UAV Reconnaissance and Search Through Double Critic DDPG With Belief Probability Maps* (`Enhancing_Multi-UAV_Reconnaissance_and_Search_Through_Double_Critic_DDPG_With_Belief_Probability_Maps.pdf`)
- **Tính độc lập**: Kiểm toán hoàn toàn độc lập, không đọc `domainW4_agentA.md` hay bất kỳ tệp nào trong `v385_audit_reports/`.

---

## 1. Xác Minh Khả Năng Tiếp Cận (Active-Path Reachability) & Ma Trận Bản Vá V383–V385

### 1.1 Đường Chạy Sản Xuất (Active Path V365 / V385)
Từ `scripts/gpu/train_one_hop_power_v365.py` → `scripts/gpu/one_hop_world_v365.py` → `scripts/gpu/radio_listen_world_v345.py` → `WarpParallelMissionV80.step()` (`research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:259-404`):
- **Cấu hình chính**: `zhang_reward_no_shield=True`, `energy_full_step_preflight=True` (trên `RadioListenWorldV345`/`OneHopWorldV365`, ngược lại `False` trên `moving_network_endurance_v372.py`), `hello_power_control_v337=True`, `data_power_control_v343=True`, `radio_listen_energy_v345=True` → `self._actual_radio_v383 = True` (`mission_v80.py:151`), `swept_penalty_optin=False` (mặc định `mission_v80.py:23`), `source_dynamic_phy_v330=False` (bật `True` trong `moving_network_endurance_v372.py`).
- **Thứ tự thực thi trong 1 tick (`dt_s = 1.0 s`)**:
  1. `snapshot_preflight_v383` + `mute_unfunded_v252` (`mission_v80.py:270-279`).
  2. `compute_dirty_dest_v67_unfailed` → `_resolve_application_destination` → `inject_v67_unfailed` → `_capture_hello_offers` (`mission_v80.py:280-283`).
  3. Chạy MAC/PHY: `_network_moving_phy_v330()` (nếu `source_dynamic_phy_v330=True`) hoặc `n.step(1_000_000)` (`mission_v80.py:284-296`), tiếp theo `reject_mac_overflow_v248` (`mission_v80.py:299-301`).
  4. Nếu `self._actual_radio_v383`: `debit_actual_radio_v383` → `reject_mac_overflow_v248` (`mission_v80.py:302-311`).
  5. Nếu `energy_full_step_preflight`: `commit_retirement_v383` (`mission_v80.py:312-316`).
  6. Snapshot `battery_pre_motion_v384` → `_move_nominal_force_v284` (truyền `pa_dc_w = 0.0` khi `_actual_radio_v383=True`) (`mission_v80.py:323-330`).
  7. `post_step_mask_v246` → `_update_phy` (trừ khi `source_dynamic_phy_v330=True`) → Sensing (`_sense_visible_*`, dùng `battery_pre_motion_v384`) → Team belief & reward (`_compute_zhang_reward_v288` + `_reduce_zhang_reward_v288`) → Safety penalties (`_zhang_penalty_v284`, và `_extra_swept_penalty_v306` nếu opt-in) (`mission_v80.py:340-396`).

### 1.2 Ma Trận Xác Minh Bản Vá V383–V385

| Hạng mục kiểm tra | Trạng thái V385 | Bằng chứng mã nguồn V385 |
|---|---|---|
| **Hồi sinh / loại biên pin truy hồi sau MAC (Preflight Retirement)** | **ĐÃ ĐÓNG KÍN (FIXED)** | `energy_preflight_v383.py:5-22`, `mission_v80.py:273-276, 312-316`: `snapshot_preflight_v383` chốt `preflight_retire_v383` trước MAC; `commit_retirement_v383` ghi phần dự trữ bị xóa vào `step_retired_writeoff_j` và đặt `battery=0, compensation=0`. `train_one_hop_power_v365.py:304-305` đã trừ `retired_j` khỏi `propulsion_j`. |
| **Trừ năng lượng radio âm / ghi đè tràn bộ đệm** | **ĐÃ ĐÓNG KÍN (FIXED)** | `radio_energy_v383.py:10-56`, `mission_v80.py:302-311`: Gộp toàn bộ TX + HELLO/DATA/ACK extra + RX/IDLE listen vào 1 lần trừ duy nhất; kiểm tra `total_us/hello_us/data_us/ack_us < 0` và `joules < 0.0` → đặt `net.overflow[e]=1`; đặt `comp[e,u]=0.0` khi cạn pin; gọi `reject_mac_overflow_v248` ngay sau đó. |
| **Phantom Direct-ACK Airtime Carry khi radio đã chết** | **ĐÃ ĐÓNG KÍN (FIXED)** | `event_queue_v383.py:249-250`: `_v316_direct_ack_airtime_carry` đã thêm chặn `if s.radio_alive[e,r] == wp.uint8(0): return 0`. |
| **Thoát phạt NFZ / mất sensing ở bước cuối hết pin** | **ĐÃ ĐÓNG KÍN (FIXED)** | `mission_v80.py:150, 324, 352, 384, 391`: Dùng `battery_pre_motion_v384` (chụp sau RF, trước propulsion) cho sensing, `_zhang_penalty_v284`, và `_extra_swept_penalty_v306`. |
| **Sensing ngoài biên bản đồ `[0, 1000]`** | **ĐÃ ĐÓNG KÍN (FIXED)** | `mission_v79_kernels.py:254-255`: `_sense_visible_lane_v249` kiểm tra `if x < 0.0 or x > 1000.0 or y < 0.0 or y > 1000.0: return`. |
| **Đếm va chạm nhị phân per-UAV trong `_zhang_penalty_v284`** | **ĐÃ ĐÓNG KÍN (FIXED)** | `zhang_no_shield_v284.py:98-106`: Đã thêm `break` sau va chạm đầu tiên của mỗi UAV `i`, khớp Zhang 2024 Eq. (31) (`collision <= 6`). |
| **Mất 99/100 lát cắt năng lượng Moving PHY & bội chi `max_events`** | **ĐÃ ĐÓNG KÍN (FIXED)** | `mission_v80.py:176, 205-206`, `runtime_v67.py:395-413`, `events_v67.py:463-479`: `clear_accumulators=(slice_index == 0)` và `event_budget_baseline=self._v330_events_start`. |
| **Năng lượng RX CCA-busy trong Mode-2 (overhearing / failed decode)** | **ĐÃ ĐÓNG KÍN (FIXED)** | `source_overlap_v383.py:96-102`: `_source_overlap_energy_v384` tính hợp các khoảng `busy_rf_w >= cca_th` khi `not rx_txing`. |
| **Chân trời phanh hoàn toàn của Safety Shield** | **ĐÃ ĐÓNG KÍN (FIXED)** | `mission_v80_shield.py:357-359`, `flight_safety_energy.py:287`: `n_brk = max(3, ceil(v_max / (a_max * dt_s)))` (5 bước cho `v_max=40, a_max=8`). |
| **Chặn rò rỉ Manhattan Blackout ngoài biên** | **ĐÃ ĐÓNG KÍN (FIXED)** | `phy_v67.py:134-135`: Trả về `0` khi tọa độ ngoài `[0, 1000]` với `blackout_shape_id == 0`. |
| **Reset có chọn lọc `zhang_violations`** | **ĐÃ ĐÓNG KÍN (FIXED)** | `diagnostic_reset_v383.py:5-7`, `mission_v79.py:251-253`: `clear_violations_v383` đã xóa `zhang_violations` theo mask reset. |
| **Hạch toán bảo toàn năng lượng (Radio clamp vs Drain)** | **CHƯA KÍN (PARTIAL / NEW)** | Xem **`W4-B-03`** và **`W4-B-08`**. |
| **Kahan `battery_comp` zombie khi cạn pin ở Propulsion** | **CHƯA KÍN (PARTIAL)** | Xem **`W4-B-04`**. |
| **Va chạm với UAV chết & Swept tunneling** | **CHƯA KÍN (OPEN / PARTIAL)** | Xem **`W4-B-05`** và **`W4-B-06`**. |
| **Quan sát vật cản `_obstacle3_v385`** | **CHƯA KÍN (PARTIAL)** | Xem **`W4-B-07`**. |
| **Reset các buffer mới V383/V384 & Moving PHY post-overflow** | **MỚI / CHƯA KÍN (NEW / PARTIAL)** | Xem **`W4-B-09`** và **`W4-B-10`**. |
| **Oracle belief leak, Discovery farming, Roof diffraction, Legacy branches** | **CHƯA SỬA (OPEN)** | Xem **`W4-B-01`**, **`W4-B-02`**, **`W4-B-11`**, **`W4-B-12`**. |

---

## 2. Chi Tiết Các Lỗi & Khe Hở Phát Hiện Trong V385 (Domain W4)

### [W4-B-01] Rò Rỉ Niềm Tin Toàn Cục (Global Oracle Team-Belief Leak) Trong Reward Của `mission_v288.py`
- **Severity**: `P0`
- **Reachability**: `ACTIVE` (chạy mặc định trong `RadioListenWorldV345` / `OneHopWorldV365` / `train_one_hop_power_v365.py`, qua `radio_listen_world_v345.py:72, 79` → `mission_v80.py:372-378`)
- **V385_Status**: `OPEN`
- **File:Line**: `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:64-74`
- **Evidence**:
```python
        for u in range(N_UAV):
            if net.ledger_gen[e,u,u,c] >= 0:
                plus=float(net.ledger_pos[e,u,u,c])
                minus=float(net.ledger_neg[e,u,u,c])
                if zhang_max != 0:
                    p=wp.max(p,plus)
                    n=wp.max(n,minus)
                else:
                    p+=plus
                    n+=minus
        ds=_ds_v79(p,n,logmf,logme)
```
- **Root Cause**: `_compute_zhang_reward_v288` đọc trực tiếp sổ cái tự thân `net.ledger_pos[e, u, u, c]` / `net.ledger_neg[e, u, u, c]` của cả 6 UAV và hợp nhất tức thời (độ trễ bằng 0, không phụ thuộc kênh vô tuyến, không cần gói tin DATA/DSDV tới GCS hay giữa các UAV). Trong khi đó, các phần thưởng nhận thức (Eq. 27) và phát hiện mục tiêu (Eq. 28) được tính từ `ds` toàn cục này.
- **Impact**: Vi phạm nghiêm trọng giả thiết truyền thông đa bước có mất gói của hệ thống liên hợp Zhang–Xue: ngay cả khi toàn bộ mạng 802.11 mất kết nối 100% (`tx_power=0`, blackout toàn bản đồ, `delivery_ratio=0`), đội UAV vẫn nhận đủ 100% `cognitive` và `discovery` reward như có đường truyền thần giao cách cảm (oracle). Điều này làm vô hiệu hóa tín hiệu học điều khiển công suất phát / định tuyến đối với phần thưởng nhiệm vụ.
- **Repro/Proof**: Đặt 2 UAV ở hai góc đối diện bản đồ ngoài tầm phủ sóng (`dist > 900 m`, không có gói tin nào giao thành công). UAV 0 và UAV 1 lần lượt quan sát ô mục tiêu $c$ tại hai thời điểm khác nhau (hoặc cùng quan sát 1 lần mỗi UAV với `pd=0.8`). Ngay lập tức `p = 2` (khi `zhang_max=0`) → $m(F) = 1 - \frac{0.2^2}{0.8^2 + 0.2^2} \approx 0.941$ (hoặc với `ds_mf=0.8, ds_me=0.8`: $m(F) = 0.9600 \ge 0.95$) và hệ thống cộng ngay `+10.0` discovery reward mặc dù không hề có trao đổi bản tin nào qua PHY/MAC.

---

### [W4-B-02] Lỗ Hổng "Cày" Phần Thưởng Phát Hiện Mục Tiêu (Discovery Reward Farming) Do Không Chốt Latch
- **Severity**: `P1`
- **Reachability**: `ACTIVE` (chạy mặc định trong `OneHopWorldV365` / `train_one_hop_power_v365.py`)
- **V385_Status**: `OPEN`
- **File:Line**: `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:78-81`
- **Evidence**:
```python
        currently_above=ds[0]>=threshold
        if currently_above and above[e,c]==wp.uint8(0):
            crossings[e,c]=wp.uint8(1)
        above[e,c]=wp.uint8(1) if currently_above else wp.uint8(0)
```
- **Root Cause**: Mảng trạng thái `above[e, c]` bị xóa về `0` bất cứ khi nào bằng chứng âm tính (false negative với xác suất $1 - P_d$) kéo $m(F) = \text{ds}[0]$ xuống dưới ngưỡng `threshold = 0.95`. Sau đó, khi một quan sát dương tính mới đưa $m(F)$ vượt lại `0.95`, `crossings[e, c]` lại bật `1` và cộng thêm phần thưởng phát hiện `omega2` (`+10.0`) lặp lại vô hạn trên cùng một ô mục tiêu duy nhất.
- **Impact**: Phá vỡ tính đơn điệu của phần thưởng phát hiện mục tiêu (Zhang 2024 Eq. 28, trong đó mỗi mục tiêu chỉ nên thưởng phát hiện 1 lần). Chính sách RL có thể lảng vảng quanh một mục tiêu đã tìm thấy để khai thác chuỗi false-negative/true-positive và thu lợi nhuận không giới hạn.
- **Repro/Proof** (kiểm chứng số với `ds_mf = 0.8`, `ds_me = 0.8`, `threshold = 0.95`, hàm `_ds_v79`):
  - Bước 1: $(p=2, n=0) \Rightarrow m(F) = 0.9600 \ge 0.95 \Rightarrow \text{crossing}=1$ (`+10`), `above=1`.
  - Bước 2 (1 false negative): $(p=2, n=1) \Rightarrow m(F) = 0.8276 < 0.95 \Rightarrow \text{above}=0$.
  - Bước 3 (1 true positive): $(p=3, n=1) \Rightarrow m(F) = 0.9612 \ge 0.95 \Rightarrow \text{crossing}=1$ (`+10` lần 2!), `above=1`.
  - Bước 4 (1 false negative): $(p=3, n=2) \Rightarrow m(F) = 0.8322 < 0.95 \Rightarrow \text{above}=0$.
  - Bước 5 (1 true positive): $(p=4, n=2) \Rightarrow m(F) = 0.9615 \ge 0.95 \Rightarrow \text{crossing}=1$ (`+10` lần 3!).

---

### [W4-B-03] Hạch Toán Năng Lượng Radio Không Kẹp (Unclamped) vs Tiêu Hao Pin Bị Kẹp (Clamped) Gây `propulsion_j < 0` / Crash & Thiếu Hụt Dự Trữ Mode-2
- **Severity**: `P1`
- **Reachability**: `ACTIVE` (xảy ra trực tiếp trên `moving_network_endurance_v372.py` nơi `energy_full_step_preflight=False`, và có thể kích hoạt trên `train_one_hop_power_v365.py` khi tổng năng lượng radio mode-2 vượt biên dự trữ)
- **V385_Status**: `PARTIAL` / `NEW` (Bản vá V383 tạo `step_radio_energy_j` nhưng toàn bộ caller bỏ quên không đọc)
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:43-49`
  - `scripts/gpu/train_one_hop_power_v365.py:286-307`
  - `scripts/gpu/moving_network_endurance_v372.py:82-93`
  - `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:45-53`
- **Evidence**:
  Trong `radio_energy_v383.py:43-49`:
```python
        listen_j=idle_w*listen_s+(rx_w-idle_w)*decoded_s
        net.radio_listen_energy_j[e,u]=listen_j
        joules+=listen_j
...
    actual[e,u]=wp.min(battery[e,u],joules)
```
  Trong `train_one_hop_power_v365.py:304-307`:
```python
        retired_j=float(world.buffers['step_retired_writeoff_j'].numpy().astype(np.float64).sum())
        propulsion_j=drain-retired_j-(hello_j+data_j+other_j+listen_j)
        if min(hello_j,data_j,other_j,listen_j,propulsion_j)<-1e-3:
            raise RuntimeError(f"V373 negative energy: ...")
```
  Và trong `moving_network_endurance_v372.py:89-93`:
```python
        newdrain=float((bpre-w.buffers['battery'].numpy()).sum())
        ...
        flight_energy+=newdrain-(newhello+newdata+newother+newlisten)
```
- **Root Cause**:
  1. `debit_actual_radio_v383` tính `actual[e, u] = min(battery[e, u], joules)` vào `step_radio_energy_j`, nhưng vẫn ghi `listen_j` **chưa kẹp** vào `net.radio_listen_energy_j[e, u]` và giữ nguyên các bộ đếm `tx_airtime` / `hello_extra_energy_j` / `data_extra_energy_j` chưa kẹp. Toàn bộ script huấn luyện (`train_one_hop_power_v365.py`) và đo độ bền (`moving_network_endurance_v372.py`) **không hề đọc `step_radio_energy_j`** mà lấy `drain - (hello_j + data_j + other_j + listen_j)`. Khi pin cạn ngay trong bước trừ radio (`battery_pre < joules`), `drain = battery_pre < joules`, dẫn tới `propulsion_j = battery_pre - joules < 0`.
  2. Ngoài ra, `moving_network_endurance_v372.py:92` cũng không trừ `step_retired_writeoff_j` nếu bật `energy_full_step_preflight`.
  3. Hơn nữa, ngay cả khi bật `energy_full_step_preflight=True`, cận trên dự trữ `steady_full_step_reserve_j` (`rotary_energy.py:45-53`) chỉ cộng tối đa `pa_dc_w * dt_s` (tức `3.0 J` ở `tx_power=0.5 W`, giả định bán song công TX + RX $\le \Delta t$), trái ngược với kiến trúc Mode-2 trong `radio_energy_v383.py:3-4` vốn cho phép `1 + SOURCE_PHY_ACK_CAP = 9` luồng TX/ACK xếp chồng cộng dồn.
- **Impact**:
  - Trên `moving_network_endurance_v372.py` (không dùng preflight): tích lũy âm thầm `flight_energy` âm ở bước cuối trước khi chết pin, phá vỡ phương trình bảo toàn năng lượng.
  - Trên `train_one_hop_power_v365.py`: ném `RuntimeError("V373 negative energy")` làm sập tiến trình huấn luyện bất cứ khi nào một UAV cạn pin ở pha radio.
- **Repro/Proof**:
  - *Trường hợp 1 (Endurance / no preflight)*: Một UAV còn `b_pre = 0.05 J`, không phát nhưng nghe IDLE 1 giây (`idle_w = 0.25 W` → `listen_j = 0.25 J`). `debit_actual_radio_v383` ghi `actual = 0.05 J`, `net.radio_listen_energy_j = 0.25 J`, `battery_post = 0.0 J`. Kết quả `drain = 0.05 J` → `propulsion_j = 0.05 - 0.25 = -0.20 J < -1e-3` → ghi âm vào `flight_energy` ở `moving_network_endurance_v372.py:92` và crash `RuntimeError` ở `train_one_hop_power_v365.py:306`.
  - *Trường hợp 2 (Reserve bound vs Mode-2)*: Ở chế độ hover (`v_max = 0`), `steady_full_step_reserve_j(0, 1.0, 0.5) = 183.49 + 3.0 = 186.49 J` (chỉ dư đúng `3.0 J` cho radio). Nếu trong Mode-2 có 2 luồng `0.5 W` xếp chồng (`total_us = 2_000_000 µs`), năng lượng radio là `6.0 J > 3.0 J`, vượt cận dự trữ.

---

### [W4-B-04] Thiếu Xóa `battery_comp[e, u] = 0.0` Khi Kẹp Pin Về 0 Trong Cả 3 Kernel Động Lực Học & `radio_listen_v345.py`
- **Severity**: `P1`
- **Reachability**: `ACTIVE` (`_move_nominal_force_v284` chạy mỗi bước trên V365)
- **V385_Status**: `PARTIAL` (V383 chỉ vá ở `debit_actual_radio_v383` và `commit_retirement_v383`, bỏ sót toàn bộ kernel propulsion và `radio_listen_v345.py`)
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:45-50` (**ACTIVE**)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:470-475`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:229-234`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_listen_v345.py:21-34`
- **Evidence**:
  Trong `zhang_no_shield_v284.py:45-50`:
```python
            y_k=-step_j-battery_comp[e,u]
            t_k=battery[e,u]+y_k
            battery_comp[e,u]=(t_k-battery[e,u])-y_k
            battery[e,u]=wp.max(0.0,t_k)
            if battery[e,u]<=0.0:
                net.radio_alive[e,u]=wp.uint8(0)
```
  (Không có dòng `battery_comp[e,u] = 0.0` khi `battery[e,u] <= 0.0`.)
- **Root Cause**: Phép cộng Kahan tính phần bù làm tròn `battery_comp = (t_k - battery) - y_k` cho giá trị âm `t_k < 0`, sau đó kẹp `battery` về `0.0` nhưng giữ nguyên `battery_comp` khác `0` (có thể âm).
- **Impact**:
  - Phá vỡ bất biến trạng thái chết `(battery == 0.0 ⇒ battery_comp == 0.0)` ngay sau bước `step()` (ảnh hưởng checkpoint và các phép kiểm tra trạng thái sau step). Trên V365 (`_actual_radio_v383=True`), `debit_actual_radio_v383` chỉ dọn `comp[e, u] = 0.0` ở **tick kế tiếp**.
  - Trên các world không dùng `_actual_radio_v383` (hoặc gọi trực tiếp `apply_radio_listen_energy_v345`), `battery_comp < 0` tồn tại vĩnh viễn; nếu một kernel khác thực hiện trừ `0 J` theo Kahan trên UAV đã chết (`y = -0 - comp > 0`), `t = 0 + y > 0` sẽ **hồi sinh pin zombie dương**.
- **Repro/Proof** (chứng minh chính xác bằng IEEE-754 `float32`):
  - Khởi tạo `b0 = np.float32(199.44199)`, `comp = np.float32(0.0)`, `step_j = np.float32(788.49054)`.
  - `y_k = -step_j - comp = float32(-788.49054)`.
  - `t_k = b0 + y_k = float32(-589.0486)`.
  - `battery_comp = (t_k - b0) - y_k = float32(-6.1035156e-05) < 0.0`, trong khi `battery = max(0.0, t_k) = float32(0.0)`.
  - Ngay sau bước này, `battery == 0.0` nhưng `battery_comp == -6.1035156e-05`.

---

### [W4-B-05] UAV Đã Cạn Pin "Tàng Hình" Trước Kiểm Tra Va Chạm Trong Chế Độ No-Shield
- **Severity**: `P1`
- **Reachability**: `ACTIVE` (`_zhang_penalty_v284` chạy mặc định trên V365; `_extra_swept_penalty_v306` chạy khi opt-in)
- **V385_Status**: `OPEN`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:98-100`
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:183-185`
- **Evidence**:
```python
            for j in range(6):
                if j==i or battery[e,j]<=0.0:
                    continue
```
  và ở `_extra_swept_penalty_v306:183-185`:
```python
            for j in range(i+1,6):
                if battery[e,j] <= 0.0:
                    continue
```
- **Root Cause**: Cả hai kernel phạt va chạm trong chế độ no-shield đều bỏ qua mọi UAV `j` có `battery[e, j] <= 0.0` khỏi danh sách vật cản va chạm với UAV `i` đang hoạt động. Điều này mâu thuẫn trực tiếp với vật lý ở chế độ Shield (`flight_safety_energy.py:375-376` và `mission_v80_shield.py:402-406`), nơi UAV cạn pin vẫn đứng yên ở cao độ nhiệm vụ `z = 100 m` và bắt buộc phải được né tránh như một chướng ngại vật vật lý.
- **Impact**: Trong quá trình huấn luyện RL trên V365 (no-shield), ngay khi một UAV hết pin (hoặc bị `commit_retirement_v383` loại biên về `0 J`), các UAV còn lại có thể bay xuyên thẳng qua tọa độ của nó ở cùng cao độ `100 m` với mức phạt bằng `0`, tạo ra sự sai lệch an toàn nghiêm trọng khi đánh giá trên mô hình có bảo vệ vật lý.
- **Repro/Proof**: UAV 0 hết pin và dừng tại `(500, 500, 100)` (`battery_pre_motion_v384[e, 0] == 0.0`). Ở tick sau, UAV 1 bay thẳng đến `(500, 500, 100)` (`dist = 0 m < 50 m`). Vòng lặp `for j in range(6)` bỏ qua `j = 0` do `battery[e, 0] <= 0.0` → `collision = 0`, `zhang_r = 0.0`.

---

### [W4-B-06] Lỗi Xuyên Góc Vật Cản / Cắt Đầu Đối Đầu Không Bị Phạt Mặc Định (`swept_penalty_optin=False`) & Lỗi Phạt Kép / Bậc Hai $k(k-1)$ Khi Bật `_extra_swept_penalty_v306`
- **Severity**: `P1`
- **Reachability**: `ACTIVE` (mặc định `swept_penalty_optin=False` tại `mission_v80.py:23`) & `OPT-IN` (`_extra_swept_penalty_v306` tại `mission_v80.py:389-396`)
- **V385_Status**: `PARTIAL` (V383/V384 đã sửa `_zhang_penalty_v284` bằng `break`, nhưng bỏ sót hoàn toàn `_extra_swept_penalty_v306` và vẫn giữ `swept_penalty_optin=False` mặc định)
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:23, 389-396`
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:183-209`
- **Evidence**:
```python
            for j in range(i+1,6):
                ...
                if mdx*mdx+mdy*mdy < safe_distance*safe_distance:
                    extra_pair += 2
...
        if extra_pair != 0:
            violation_counts[e,1] = violation_counts[e,1]+extra_pair
        if extra_building != 0 or extra_pair != 0:
            ...
            dr = -omega3*float(extra_building+extra_pair)
```
- **Root Cause**:
  1. **Mặc định (`swept_penalty_optin=False`)**: `_zhang_penalty_v284` chỉ kiểm tra vị trí cuối bước `t = 1`. Với `v_max = 40 m/s`, `dt_s = 1.0 s`, vận tốc tương đối tối đa của 2 UAV là `80 m/s > safe_distance (50 m)`, cho phép hai UAV bay xuyên đầu nhau hoặc cắt ngang góc tòa nhà mà không hề bị phạt.
  2. **Khi bật `swept_penalty_optin=True`**: Trong khi `_zhang_penalty_v284` đã được vá để dùng chỉ báo nhị phân per-UAV (`collision <= 6`, khớp Zhang Eq. 31), `_extra_swept_penalty_v306` vẫn cộng `extra_pair += 2` cho **mọi cặp $(i, j)$** cắt nhau:
     - Nếu $k$ UAV cắt nhau giữa bước (nhưng điểm cuối tách ra $\ge 50\text{ m}$), `extra_pair = k(k-1)` (tối đa `30` cho 6 UAV, phạt `-900` thay vì tối đa `6` / `-180`).
     - Không kiểm tra xem UAV `i` hay `j` đã bị tính va chạm điểm cuối với một UAV thứ ba `k` trong `_zhang_penalty_v284` hay chưa → một UAV có thể bị phạt **2 lần** (`-60` hoặc nhiều hơn) trong cùng một tick.
- **Impact**: Bật `swept_penalty_optin=False` gây tunneling vật lý; bật `swept_penalty_optin=True` lại phá vỡ thang phạt Eq. (31) của Zhang 2024 và làm sai lệch `violation_counts[e, 1]`.
- **Repro/Proof**:
  - *Tunneling (mặc định)*: UAV 0 từ `(470, 500)` bay với `v = (+40, 0)` đến `(510, 500)`; UAV 1 từ `(530, 500)` bay với `v = (-40, 0)` đến `(490, 500)`? (Ở cuối bước `dist = 20 < 50`, nhưng nếu xuất phát `(460, 500)` và `(540, 500)` → cuối bước `(500, 500)`? Đổi sang `(470, 500) -> (510, 500)` và `(530, 500) -> (490, 500)` là `20 m`; lấy `(455, 500) -> (495, 500)` và `(545, 500) -> (505, 500)` là `10 m`; lấy `(465, 500) -> (505, 500)` vs `(535, 500) -> (495, 500)` là `10 m`; lấy **`(470, 500) -> (510, 500)` không, lấy vận tốc `40 m/s` đi qua nhau**: UAV 0 `(470, 500) -> (510, 500)` và UAV 1 `(530, 500) -> (490, 500)` gặp nhau lúc `t = 0.75` ở `(500, 500)`, và với xuất phát `(480, 500)` + `v=(+40,0)` → `(520, 500)`, UAV 1 `(505, 500)` + `v=(-40,0)` → `(465, 500)`: tại `t = 0` cách `25 m`, tại `t = 0.3125 s` va chạm `0 m`, tại `t = 1.0 s` cách **`55 m > 50 m`** → `_zhang_penalty_v284` phạt **`0`**!).
  - *Double/Quadratic penalty (`swept_penalty_optin=True`)*: Nếu cả 6 UAV hội tụ qua tâm `(500, 500)` lúc `t = 0.5 s` rồi tỏa ra cách nhau `> 50 m` lúc `t = 1.0 s`, `_extra_swept_penalty_v306` cộng `extra_pair = 2 * C(6, 2) = 30` (phạt `-900` thay vì `-180`).

---

### [W4-B-07] Kernel Vật Cản Mới `_obstacle3_v385` Bị Gated Sau Cờ `neighbor82_v377` (Không Chạy Trên DSDV V365) & Vẫn Thiếu `(hx, hy)` / 3D Occlusion
- **Severity**: `P1`
- **Reachability**: `ACTIVE` (`obstacle3_from_world_v332` được gọi cho quan sát vật cản của các agent RL)
- **V385_Status**: `PARTIAL` (V385 viết `_obstacle3_v385` nhưng không bật cho đường chạy chính DSDV và vẫn giữ nguyên khuyết tật hình học của bộ ba 3-chiều)
- **File:Line**: `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:82-136, 157`
- **Evidence**:
```python
    kernel = _obstacle3_v385 if getattr(p,'neighbor82_v377',False) else _obstacle3_v332
```
  Và trong `_obstacle3_v385:132-134`:
```python
            output[e,u,3*k]=wp.sqrt(best_edge2)/map_size
            output[e,u,3*k+1]=best_x/map_size
            output[e,u,3*k+2]=best_y/map_size
```
- **Root Cause**:
  1. **Gating lỗi**: Dòng 157 chỉ chọn `_obstacle3_v385` khi `p.neighbor82_v377 == True`. Toàn bộ đường chạy DSDV một chặng V365 (`hello_frame_bytes=90` hoặc `110`, không bật `neighbor82_v377`) vẫn tiếp tục thực thi kernel cũ `_obstacle3_v332` với lỗi đệm `(0, 0, 0)` (trùng với tọa độ vật cản nằm ngay tại UAV) và sắp xếp theo khoảng cách tâm thay vì khoảng cách mép.
  2. **Bất khả phân biệt hình học (Aliasing) ngay cả trong `_obstacle3_v385`**: Mỗi tòa nhà chữ nhật có 4 bậc tự do `(cx, cy, hx, hy)` nhưng `_obstacle3_v385` chỉ xuất 3 số `(edge_dist/1000, (x-cx)/1000, (y-cy)/1000)`, hoàn toàn bỏ qua bán kích thước `(hx, hy)` dưới chế độ `randomize_sizes=True`.
  3. **Thiếu che khuất 3D (3D Occlusion)**: Ở cao độ `uav_alt_m = 100 m < rect_building_height_m = 110 m`, tòa nhà phía trước không che khuất tòa nhà phía sau trong vòng tròn FoV.
- **Impact**: Chính sách RL không thể xác định chiều rộng/chiều dài thực của tòa nhà chữ nhật để lập kế hoạch né tránh tối ưu (đặc biệt khi `randomize_sizes=True`), còn các cấu hình DSDV V365 vẫn chịu toàn bộ lỗi padding `(0,0,0)` của `_obstacle3_v332`.
- **Repro/Proof**: Đặt UAV tại `(500, 500)` với `fov_radius_m = 100 m`:
  - Tòa nhà A: `cx=600, cy=500, hx=40, hy=20` → `nearest=(560, 500)`, `edge_dist=60 m`, `dx=-100`, `dy=0` → bộ ba xuất ra `(0.06, -0.10, 0.00)`.
  - Tòa nhà B: `cx=600, cy=500, hx=40, hy=70` (rộng gấp **3.5 lần** theo trục $y$) → `nearest=(560, 500)`, `edge_dist=60 m`, `dx=-100`, `dy=0` → bộ ba xuất ra **giống hệt nhau `(0.06, -0.10, 0.00)`**.

---

### [W4-B-08] Công Thức `listen_s = max(0, dt_s - total_us * 1e-6)` Trong `radio_energy_v383.py` Mâu Thuẫn Với Mode-2 TX/ACK Cộng Dồn
- **Severity**: `P1`
- **Reachability**: `ACTIVE` (chạy mỗi bước trên V365 khi `radio_listen_energy_v345=True` và Mode-2 source ACK hoạt động)
- **V385_Status**: `PARTIAL` (Mâu thuẫn nội tại ngay trong kernel mới `radio_energy_v383.py`)
- **File:Line**: `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:3-4, 25, 38-45`
- **Evidence**:
```python
"""...
Mode-2 source ACK sidecars may overlap a main TX, as in pinned UavNetSim.
Their airtime is additive; this kernel does not impose a new duplex model.
"""
...
    total_us=net.tx_airtime[e,u]
...
    if dims.radio_listen_energy!=0:
        listen_s=wp.max(0.0,dt_s-float(total_us)*1.e-6)
        decoded_s=wp.min(listen_s,wp.max(0.0,float(net.rx_decoded_airtime_us[e,u])*1.e-6))
        listen_j=idle_w*listen_s+(rx_w-idle_w)*decoded_s
```
- **Root Cause**: `total_us` là **tổng cộng dồn (additive sum)** của thời gian phát chính (DATA/HELLO) cộng thêm tất cả các luồng ACK phụ (sidecar) có thể phát **đồng thời/chồng lấn** với phát chính. Tuy nhiên, dòng 39 lại trừ trực tiếp `float(total_us) * 1e-6` khỏi `dt_s` như thể mọi luồng phát đều rời nhau về thời gian (half-duplex non-overlapping).
- **Impact**:
  - Trừ thiếu thời gian nghe `listen_s` (đúng ra phải trừ **hợp các khoảng thời gian TX** $\cup I_{\text{TX}}$, chứ không phải tổng $\sum |I_{\text{TX}}|$).
  - Kéo theo việc kẹp oan `decoded_s = min(listen_s, rx_decoded_airtime_us * 1e-6)`, làm mất năng lượng RX/IDLE thực tế trong bước. Trường hợp cực đoan khi `total_us >= 1_000_000 µs` do nhiều luồng ACK chồng lấn, `listen_s` bị ép về `0.0` (0 J tiền nghe) dù radio thực tế vẫn rảnh/thu phần lớn thời gian trong tick 1 giây.
- **Repro/Proof**: Trong 1 tick `dt_s = 1.0 s`, UAV phát 1 khung DATA dài `200 ms` đồng thời có 4 luồng ACK sidecar chồng lấn hoàn toàn trong cùng khoảng `200 ms` đó (tổng `total_us = 1_000_000 µs`, nhưng hợp khoảng TX thực tế chỉ là `0.2 s`, còn `0.8 s` rảnh/thu với `rx_decoded = 0.5 s`). Kernel tính `listen_s = max(0, 1.0 - 1.0) = 0.0 s`, `decoded_s = 0.0 s`, `listen_j = 0.0 J` — mất trắng toàn bộ `0.8 s` năng lượng IDLE/RX.

---

### [W4-B-09] 4 Buffer Mới Của V383/V384 Không Được Xóa Khi Reset Có Chọn Lọc (`reset(done)` / `auto_reset_gpu`)
- **Severity**: `P2`
- **Reachability**: `ACTIVE` (xảy ra trên mọi episode reset có chọn lọc trong `WarpParallelMissionV80`)
- **V385_Status**: `NEW` (Phát sinh từ bản vá V383/V384 trong `mission_v80.py`)
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:150-154`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:242-254`
- **Evidence**:
  `WarpParallelMissionV80.__init__` cấp phát 4 buffer mới (`mission_v80.py:150-154`):
```python
            self.buffers["battery_pre_motion_v384"]=wp.zeros((self.envs,6),dtype=wp.float32,device=self.device)
        ...
        self.buffers["step_radio_energy_j"]=wp.zeros((self.envs,6),dtype=wp.float32,device=self.device)
        self.buffers["preflight_retire_v383"]=wp.zeros((self.envs,6),dtype=wp.uint8,device=self.device)
        self.buffers["step_retired_writeoff_j"]=wp.zeros((self.envs,6),dtype=wp.float32,device=self.device)
```
  Trong khi `WarpParallelMissionV80` không ghi đè `_reset_with_device_mask`, còn `WarpParallelMissionV79._reset_with_device_mask` (`mission_v79.py:242-254`) chỉ gọi `clear_violations_v383` cho `zhang_violations` mà không xóa 4 buffer trên.
- **Root Cause**: Thiếu bước zero-fill theo `reset_mask` cho 4 buffer trạng thái/chẩn đoán mới tạo ở lớp con `WarpParallelMissionV80`.
- **Impact**: Sau `reset(mask)` hoặc `auto_reset_gpu()`, nếu caller đọc `step_retired_writeoff_j`, `step_radio_energy_j`, `preflight_retire_v383`, hoặc `battery_pre_motion_v384` trước bước `step()` tiếp theo — hoặc ở một bước bị `step_blocked` (như hành động không hợp lệ khiến kernel ghi bị return sớm) — các giá trị tồn dư từ episode cũ sẽ bị rò rỉ sang episode mới (ví dụ `retired_j > 0` từ episode trước bị trừ vào `propulsion_j` của episode mới).
- **Repro/Proof**: Env `e` kết thúc episode 1 với `step_retired_writeoff_j[e, 0] = 150.0 J`. Gọi `world.reset(mask)` với `mask[e] = 1`. Kiểm tra ngay `world.buffers["step_retired_writeoff_j"].numpy()[e, 0]` vẫn là `150.0` (không về `0.0`). Nếu bước đầu của episode 2 bị chặn hành động (`step_blocked[e] = 1`), `snapshot_preflight_v383` vẫn chạy (vì nó zero `writeoff[e,u]` trước nhánh `if blocked`), nhưng `battery_pre_motion_v384` giữ nguyên giá trị cũ vì `wp.copy` chạy vô điều kiện còn các kernel khác không reset nó.

---

### [W4-B-10] Moving PHY 10 ms (`_network_moving_phy_v330`) Vẫn Đột Biến Trạng Thái PHY/HELLO Sau Khi Tràn Bộ Đệm Giữa Tick & Bỏ Qua Điểm Cuối `fraction = 1.0`
- **Severity**: `P2`
- **Reachability**: `INACTIVE / OPT-IN` (`source_dynamic_phy_v330=True`, chạy trong `moving_network_endurance_v372.py`)
- **V385_Status**: `PARTIAL` (V383 đã sửa mất 99 lát cắt năng lượng và `event_budget_baseline`, nhưng chưa khóa mạch cắt sau overflow giữa tick)
- **File:Line**: `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:177-207, 341-342`
- **Evidence**:
```python
        for slice_index in range(100):
            self._launch(predict_rf_pose_v330, ..., float(slice_index / 100.0), ...)
            self._launch(compute_channel_gain_v67_unfailed, ..., w["step_blocked"])
            self._launch(apply_source_snapshot_policy_v330, ..., w["step_blocked"])
            if p.obs_schema_v2:
                self._launch(capture_predicted_hello_v330, ..., w["step_blocked"])
            n.step(..., failed=w["step_blocked"], clear_accumulators=(slice_index == 0), ...)
```
- **Root Cause**:
  1. Nếu lát cắt `k` (ví dụ `k = 10`) kích hoạt tràn hàng đợi `n.data["overflow"][e] = 1`, `reject_mac_overflow_v248` chỉ được gọi **sau khi** vòng lặp 100 lát cắt kết thúc (`mission_v80.py:299`). Do đó ở các lát cắt `k+1..99`, `w["step_blocked"][e]` vẫn bằng `0`, khiến `apply_source_snapshot_policy_v330` và `capture_predicted_hello_v330` tiếp tục ghi đè `n.state.gain`, `_v330_last_sample_us`, `_v330_last_tx/rx`, và `hello_offer_pose` trên một bước đã overflow không hợp lệ.
  2. Vòng lặp nội suy chạy `slice_index = 0..99` (`fraction = 0.00..0.99`), trong khi `mission_v80.py:341-342` bỏ qua `_update_phy` sau khi di chuyển, nên kênh tại vị trí cuối bước (`fraction = 1.00`) không bao giờ được đồng bộ vào `n.state.gain` trừ khi lát cắt `0` của tick kế tiếp kích hoạt ngưỡng `100 ms / 1 m`.
- **Impact**: Làm bẩn bộ nhớ đệm snapshot PHY (`_v330_last_*`) và `hello_offer_pose` khi gặp MAC overflow giữa tick; gây trễ 1 lát cắt ở ranh giới bước nếu UAV dừng lại ở cuối bước (sai lệch nhỏ dưới `1 m`).
- **Repro/Proof**: Đặt `max_events` nhỏ sao cho `n.step` tràn ở `slice_index = 5`. Các lát cắt `6..99` vẫn gọi `apply_source_snapshot_policy_v330` với `w["step_blocked"][e] == 0` và cập nhật `_v330_last_sample_us[e]` tiến tới `990_000 µs` bất chấp `n.data["overflow"][e] == 1`.

---

### [W4-B-11] Lỗi Hình Học Nhiễu Xạ Mái Nhà 2D Thay Vì 3D Slant Trong `roof_diffraction_v250.py` (+4.53 dB đến +9.05 dB) & Bypass 0 dB Bên Trong Tòa Nhà
- **Severity**: `P1`
- **Reachability**: `INACTIVE / OPT-IN` (`obstacle_model_id == 2`, chế độ nhiễu xạ ITU-R P.526-16)
- **V385_Status**: `OPEN`
- **File:Line**: `research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py:30, 45-48, 55-59`
- **Evidence**:
```python
    dist = wp.sqrt(dx * dx + dy * dy)   # 2D horizontal distance only
...
            if t0 > 0.0 and t0 < 1.0:
                h0 = roof - (z0 + t0 * dz)
                d1 = t0 * dist
                d2 = (1.0 - t0) * dist
```
  (Và tương tự cho `t1`; khi cả TX và RX đều nằm bên trong hình chiếu 2D của tòa nhà thì `t0 <= 0.0` và `t1 >= 1.0` nên cả hai nhánh `if` đều bị bỏ qua.)
- **Root Cause**:
  1. Theo chuẩn ITU-R P.526-16 cho cạnh dao (knife-edge), tham số Fresnel $\nu = h_{\perp}\sqrt{\frac{2(d_1 + d_2)}{\lambda d_1 d_2}}$ yêu cầu khoảng cách nghiêng 3D ($d_{1,\text{3D}} = d_1 / \cos\theta$, $d_{2,\text{3D}} = d_2 / \cos\theta$) và chiều cao vuông góc với tia LOS ($h_{\perp} = h_z \cos\theta$). Code lại dùng khoảng cách ngang 2D `dist` và chiều cao đứng `h_z`, làm phóng đại tham số $\nu$ lên hệ số $(\cos\theta)^{-3/2}$.
  2. Nếu cả hai nút TX và RX cùng nằm trong biên 2D của một tòa nhà (`t0 <= 0, t1 >= 1`), hàm không cắt biên nào và trả về suy hao **`0.0 dB`** (LOS hoàn hảo xuyên bê tông).
- **Impact**: Đánh giá quá cao suy hao nhiễu xạ trên các tuyến nghiêng A2G (UAV `z = 100 m` ↔ GCS `z = 2 m` ở khoảng cách gần), đồng thời bỏ sót hoàn toàn suy hao xuyên vật cản khi 2 nút ở trong cùng tòa nhà.
- **Repro/Proof** (kiểm chứng số tại `f = 2.4 GHz`, $\lambda = 0.125\text{ m}$, $h_z = 10\text{ m}$, $d_{1,\text{2D}} = d_{2,\text{2D}} = 50\text{ m}$):
  - Ở góc nâng $\theta = 45^\circ$: $\nu_{\text{2D}} = 2.5298 \Rightarrow J = 21.00\text{ dB}$; trong khi $\nu_{\text{3D}} = \nu_{\text{2D}} (\cos 45^\circ)^{3/2} = 1.5036 \Rightarrow J = 16.47\text{ dB}$ → **sai số `+4.53 dB`**.
  - Ở góc nâng $\theta = 60^\circ$: $\nu_{\text{3D}} = \nu_{\text{2D}} (0.5)^{3/2} = 0.8944 \Rightarrow J = 11.95\text{ dB}$ → **sai số `+9.05 dB`**.

---

### [W4-B-12] Các Khiếm Khuyết Tồn Đọng Ở Các Nhánh Legacy (`random_scene_v230.py`, `mission_v288.py`, `mission_v79_kernels.py`, `rotary_energy.py`)
- **Severity**: `P2`
- **Reachability**: `INACTIVE / LEGACY` (chỉ kích hoạt khi tắt `scene_v240`, tắt `static_raw_count`, gọi `_move_v79`, hoặc đối chiếu khối lượng UAV giữa `rotary_energy.py` và `mission_v80_shield.py`)
- **V385_Status**: `OPEN`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/random_scene_v230.py:17`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:66-67`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:228`
  - `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:28` vs `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:97`
- **Evidence**:
  1. `random_scene_v230.py:17`: `_v232_unit_counter` sử dụng phép XOR hai bộ đếm gần nhau gây va chạm (aliasing) khi `scene_v240=False`.
  2. `mission_v288.py:66-67`: Đọc trực tiếp `float(net.ledger_pos[e,u,u,c])` không chia `/ 256.0` và không áp suy giảm `exp(-eta * age)` khi `static_raw_count=False`.
  3. `mission_v79_kernels.py:228`: `_move_v79` tính năng lượng bay thiếu nhân `* dt_s` (đúng khi `dt_s = 1.0`, sai tuyến tính nếu `dt_s != 1.0`).
  4. `rotary_energy.py:28` khai báo mặc định `uav_mass_kg = 2.0` (theo Zeng et al. 2019), trong khi `mission_v80_shield.py:97` dùng `m = 1.0 kg` theo Zhang 2024 Eq. (1) cho động lực học tăng tốc/phanh.
- **Root Cause**: Các hằng số và nhánh code cũ chưa được đồng bộ hoặc loại bỏ sau các đợt nâng cấp V240–V385.
- **Impact**: Không ảnh hưởng trực tiếp tới đường chạy mặc định V365 (`scene_v240=True`, `static_raw_count=True`, `dt_s=1.0`), nhưng dễ gây sai lệch âm thầm nếu dùng lại trong thí nghiệm ablation hoặc thay đổi `dt_s`.
- **Repro/Proof**: Gọi `_compute_zhang_reward_v288` với `static_raw_count=False` (khi đó `ledger_pos` lưu dạng fixed-point nhân `256`): chỉ cần 1 quan sát duy nhất đã làm `p = 256.0` → $m(F) \to 1.0$ ngay lập tức ở bước đầu tiên.

---

## 3. Bảng Tổng Hợp Kết Quả Kiểm Toán V385 — Domain W4 (Agent B)

| Mã lỗi | Mức độ | Reachability | V385_Status | Tóm tắt ngắn gọn |
|---|---|---|---|---|
| `W4-B-01` | **P0** | ACTIVE | OPEN | Global oracle team-belief leak trong `mission_v288.py:64-74` (hợp nhất tức thời 6 UAV không qua mạng) |
| `W4-B-02` | **P1** | ACTIVE | OPEN | Discovery reward farming trong `mission_v288.py:78-81` (`above` bị reset khi $m(F) < 0.95$) |
| `W4-B-03` | **P1** | ACTIVE | PARTIAL/NEW | Unclamped radio energy vs clamped battery drain gây `propulsion_j < 0` / crash; `reserve_j` thiếu biên cho Mode-2 ACK overlap |
| `W4-B-04` | **P1** | ACTIVE | PARTIAL | Thiếu `battery_comp[e,u] = 0.0` khi kẹp pin về 0 ở cả 3 kernel propulsion (`zhang_no_shield_v284.py:45-50`, ...) & `radio_listen_v345.py` |
| `W4-B-05` | **P1** | ACTIVE | OPEN | UAV hết pin bị bỏ qua khỏi kiểm tra va chạm trong `_zhang_penalty_v284:99` & `_extra_swept_penalty_v306:184` |
| `W4-B-06` | **P1** | ACTIVE / OPT-IN | PARTIAL | Swept tunneling không bị phạt mặc định (`swept_penalty_optin=False`); bật opt-in lại bị phạt kép / bậc hai $k(k-1)$ |
| `W4-B-07` | **P1** | ACTIVE | PARTIAL | `_obstacle3_v385` chỉ chạy khi `neighbor82_v377=True` (DSDV V365 vẫn chạy `_obstacle3_v332`); vẫn thiếu `(hx, hy)` và 3D occlusion |
| `W4-B-08` | **P1** | ACTIVE | PARTIAL | `radio_energy_v383.py:39` trừ `total_us` cộng dồn khỏi `dt_s`, mâu thuẫn với Mode-2 overlapping ACK và cắt oan `listen_s`/`decoded_s` |
| `W4-B-09` | **P2** | ACTIVE | NEW | 4 buffer mới V383/V384 trong `mission_v80.py:150-154` không được xóa trong `_reset_with_device_mask` |
| `W4-B-10` | **P2** | INACTIVE/OPT-IN | PARTIAL | `_network_moving_phy_v330` vẫn ghi đè snapshot PHY/HELLO sau overflow giữa tick & không lấy mẫu `fraction=1.0` |
| `W4-B-11` | **P1** | INACTIVE/OPT-IN | OPEN | `roof_diffraction_v250.py` dùng 2D thay vì 3D slant (+4.53 dB tại $45^\circ$, +9.05 dB tại $60^\circ$) và 0 dB khi 2 nút trong cùng tòa nhà |
| `W4-B-12` | **P2** | INACTIVE/LEGACY | OPEN | Khiếm khuyết nhánh legacy (`random_scene_v230.py`, `static_raw_count=False`, `_move_v79` thiếu `* dt_s`, lệch khối lượng 2 kg vs 1 kg) |

- **Tổng số lỗi phát hiện**: **12 lỗi** (`P0`: **1**, `P1`: **8**, `P2`: **3**), trong đó **9 lỗi ACTIVE** trên đường chạy sản xuất/endurance và **3 lỗi INACTIVE/OPT-IN/LEGACY**.
- **Số lỗi V382 đã được bản vá V383–V385 đóng kín hoàn toàn**: **11 hạng mục** (xem Mục 1.2).
