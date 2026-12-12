# Báo Cáo Kiểm Toán Độc Lập V386 — Domain X4 (Phase 1 Discovery Agent B)

- **Phạm vi Domain X4**: Mission Dynamics, Obstacles (`_obstacle3_v385`), NFZ / No-Shield, Safety Shield & Backup (`mission_v96_backup`), Rotary & Radio Energy Conservation (bao gồm sổ cái V386 `one_hop_energy_ledger_v386.py`, `radio_energy_v383.py`, Kahan compensation `battery_comp`, năng lượng gia tốc), và Moving PHY (`_network_moving_phy_v330`).
- **Nguồn kiểm toán V386 (CHỈ ĐỌC)**: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v386/V386_FULL_SOURCE_99_ISSUE_CPU_EVIDENCE_20261210/SOURCE`
- **Bài báo tham chiếu**:
  - Xue et al. (2026), *Electronics* 15(9):1875 (`electronics-15-01875.pdf`)
  - Zhang et al. (2024), *IEEE TIV* 9(2):3827–3842 (`Enhancing_Multi-UAV_Reconnaissance_and_Search_Through_Double_Critic_DDPG_With_Belief_Probability_Maps.pdf`)
- **Tính độc lập**: Kiểm toán hoàn toàn độc lập, tuyệt đối không đọc `domainX4_agentA.md` hay bất kỳ tệp nào trong `v386_audit_reports/`.

---

## 1. Xác Minh Các Bản Vá V386 So Với V385 (Domain X4)

Qua đối chiếu trực tiếp toàn bộ mã nguồn V386 với V385, các thay đổi thực tế của V386 thuộc/liên quan Domain X4 gồm 6 tệp: `scripts/gpu/one_hop_energy_ledger_v386.py` (mới), `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py`, `scripts/gpu/train_one_hop_power_v365.py`, `scripts/gpu/moving_network_endurance_v372.py`, `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py`, `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py` (và `scripts/gpu/one_hop_episode_metrics_v383.py`). Toàn bộ các tệp lõi còn lại (`mission_v80.py`, `mission_v79*.py`, `mission_v80_shield.py`, `mission_v96_backup.py`, `zhang_no_shield_v284.py`, `zhang_obstacle3_v332.py`, `energy_preflight_v383.py`, `roof_diffraction_v250.py`, `radio_listen_v345.py`, `rotary_energy.py`, `flight_safety_energy.py`, `phy_motion_v330.py`, `ack/data/hello_power_*.py`) **giữ nguyên từng byte so với V385**.

| Hạng mục V385 / V386 | Trạng thái trên V386 | Bằng chứng xác minh trực tiếp trên mã nguồn V386 |
|---|---|---|
| **Hạch toán radio bị kẹp pin (`W4-B-03` phần chính)** | **ĐÃ ĐÓNG KÍN (FIXED)** | `radio_energy_v383.py:52-54` chia tỷ lệ `net.radio_listen_energy_j[e,u] = listen_j * (actual/joules)`; `one_hop_energy_ledger_v386.py:13-53` đọc `step_radio_energy_j` per-UAV, phân bổ pro-rata cho TX (`hh, dd, aa`), trừ `radio + retired` khỏi `drain` để tính `prop`, và được gọi thống nhất ở cả `train_one_hop_power_v365.py:282` lẫn `moving_network_endurance_v372.py:78, 86, 126`. Không còn lỗi âm `propulsion_j` khi pin cạn trong pha MAC. |
| **Scale `1/256.0` khi `static_raw_count=False` (`W4-B-12` phần 1)** | **ĐÃ ĐÓNG KÍN (FIXED)** | `mission_v288.py:56, 66-68, 127`: Đã truyền `static_raw_count` vào `_compute_zhang_reward_v288` và nhân `factor = 1.0 if static_raw_count != 0 else 1.0/256.0`. |
| **Đối xứng FP32 nhiễu xạ mái nhà & parity Manhattan blackout** | **ĐÃ ĐÓNG KÍN (FIXED)** | `phy_v67.py:55-56` chặn ngoài biên Manhattan trên NumPy; `phy_v67.py:196-211` chuẩn hóa thứ tự đầu mút `if obstacle_model_id == 3 and i > j: swap` để đảm bảo reciprocity `gain[i,j] == gain[j,i]` (nhưng bản thân công thức 2D trong `roof_diffraction_v250.py` vẫn sai — xem `X4-B-09`). |
| **Mẫu số `mean_target_coverage` khi 0 mục tiêu** | **ĐÃ ĐÓNG KÍN (FIXED)** | `one_hop_episode_metrics_v383.py:24-40` theo dõi `state['counts'][key]` riêng cho từng chỉ số không `None`. |
| **Miễn trừ `funded_idle_baseline_v386` + Mode-2 `total_us` & `reserve_j`** | **CHƯA KÍN (PARTIAL)** | Xem **`X4-B-04`**. |
| **Kahan `battery_comp`, va chạm UAV chết, swept penalty, `_obstacle3_v385`, reset 4 buffer V383/V384, Moving PHY post-overflow, roof 2D, discovery farming** | **CHƯA SỬA (OPEN)** | Xem **`X4-B-01`–`X4-B-03`**, **`X4-B-05`–`X4-B-10`**. |
| **Ranh giới thiết kế nghiên cứu (`RESEARCH_DESIGN`)** | **PHÂN LOẠI RÕ** | Xem **`X4-B-11`** (Global Oracle Team-Belief theo Zhang 2024 Eq. 16–17) và **`X4-B-12`** (Bỏ qua năng lượng gia tốc trên GPU so với `rotary_energy.py`). |

---

## 2. Chi Tiết Các Phát Hiện Trên V386 (Domain X4)

### [X4-B-01] Thiếu Xóa `battery_comp[e, u] = 0.0` Khi Kẹp Pin Về 0 Trong Cả 3 Kernel Propulsion & `radio_listen_v345.py`
- **Severity**: `P1`
- **Reachability**: `ACTIVE` (`_move_nominal_force_v284` chạy ở mọi bước của `OneHopWorldV365` / `train_one_hop_power_v365.py` / `moving_network_endurance_v372.py`)
- **V386_Status**: `OPEN`
- **Prior_V385_ID**: `W4-B-04`
- **Bug_Class**: `CODE_BUG`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:45-50` (**ACTIVE**)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:470-475`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:229-234`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_listen_v345.py:29-34`
- **Code trích dẫn (`zhang_no_shield_v284.py:45-50`)**:
```python
            y_k=-step_j-battery_comp[e,u]
            t_k=battery[e,u]+y_k
            battery_comp[e,u]=(t_k-battery[e,u])-y_k
            battery[e,u]=wp.max(0.0,t_k)
            if battery[e,u]<=0.0:
                net.radio_alive[e,u]=wp.uint8(0)
```
- **Nguyên nhân gốc**: Khi `t_k < 0.0`, cả 3 kernel propulsion và `apply_radio_listen_energy_v345` kẹp `battery[e, u] = 0.0` nhưng không đặt lại `battery_comp[e, u] = 0.0` (trái ngược với `radio_energy_v383.py:59-60` và `energy_preflight_v383.py:21-22`).
- **Bằng chứng & Tác động**:
  - Phản ví dụ IEEE-754 `float32`: với `b0 = float32(199.44199)`, `comp = float32(0.0)`, `step_j = float32(788.49054)`, ta có `t_k = float32(-589.0486)`, `battery = 0.0`, nhưng `battery_comp = (t_k - b0) - y_k = float32(-6.1035156e-05) < 0.0`.
  - Bất biến trạng thái chết `(battery == 0.0 ⇒ battery_comp == 0.0)` bị vi phạm ngay sau `step()` (lọt vào checkpoint và chẩn đoán cuối bước); trên đường chạy `_actual_radio_v383=True`, `debit_actual_radio_v383` chỉ xóa nó ở **tick kế tiếp**, còn trên nhánh legacy (`_actual_radio_v383=False` hoặc gọi `apply_radio_listen_energy_v345`), phần bù âm tồn tại vĩnh viễn và có thể gây hồi sinh pin dương nếu có phép trừ Kahan `0 J` tiếp theo.

---

### [X4-B-02] UAV Đã Cạn Pin Biến Mất Khỏi Kiểm Tra Va Chạm Trong Chế Độ No-Shield
- **Severity**: `P1`
- **Reachability**: `ACTIVE` (`_zhang_penalty_v284` chạy mặc định trên V365; `_extra_swept_penalty_v306` chạy khi opt-in)
- **V386_Status**: `OPEN`
- **Prior_V385_ID**: `W4-B-05`
- **Bug_Class**: `CODE_BUG`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:98-100`
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:183-185`
- **Code trích dẫn (`zhang_no_shield_v284.py:98-106`)**:
```python
            for j in range(6):
                if j==i or battery[e,j]<=0.0:
                    continue
                dx=x-pos[e,j,0]
                dy=y-pos[e,j,1]
                if dx*dx+dy*dy<safe_distance*safe_distance:
                    collision+=1
                    flags=flags|4
                    break  # Eq.(31) is one binary indicator per UAV
```
- **Nguyên nhân gốc**: Cả `_zhang_penalty_v284` và `_extra_swept_penalty_v306` bỏ qua mọi UAV `j` có `battery[e, j] <= 0.0` (tức `battery_pre_motion_v384[e, j] <= 0.0`) khỏi danh sách va chạm. Điều này trái ngược trực tiếp với định nghĩa vật lý của chính codebase tại `flight_safety_energy.py:375-376` (*"It deliberately includes stationary depleted UAVs as obstacles; those nodes cannot simply disappear from collision checks"*) và `mission_v80_shield.py:402-406`.
- **Bằng chứng & Tác động**: Khi UAV 0 cạn pin (hoặc bị `commit_retirement_v383` loại biên về `0 J`) tại `(500, 500, 100)`, UAV 1 vẫn ở cao độ `100 m` có thể bay xuyên thẳng qua `(500, 500, 100)` (`dist = 0 m < 50 m`) với `collision = 0` và phạt `0.0`. Chính sách học được dưới No-Shield sẽ vi phạm an toàn khi kiểm định bằng `trajectory_safety_violations` hoặc triển khai với Safety Shield.

---

### [X4-B-03] Lỗi Phạt Kép & Tăng Bậc Hai $k(k-1)$ Trong `_extra_swept_penalty_v306` (và Khe Hở Tunneling Khi `swept_penalty_optin=False`)
- **Severity**: `P1`
- **Reachability**: `ACTIVE` (`swept_penalty_optin=False` mặc định tại `mission_v80.py:23`) & `OPT-IN` (`_extra_swept_penalty_v306` tại `mission_v80.py:389-396`)
- **V386_Status**: `OPEN`
- **Prior_V385_ID**: `W4-B-06`
- **Bug_Class**: `CODE_BUG` (đối với lỗi phạt kép / $k(k-1)$ trong `_extra_swept_penalty_v306`; riêng việc mặc định `swept_penalty_optin=False` phản ánh đánh đổi `RESEARCH_DESIGN` theo đúng Eq. 31 kiểm tra điểm cuối của Zhang 2024 nhưng mở khe tunneling vật lý ở `v_max = 40 m/s`)
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:23, 389-396`
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:183-210`
- **Code trích dẫn (`zhang_no_shield_v284.py:183-209`)**:
```python
            for j in range(i+1,6):
                if battery[e,j] <= 0.0:
                    continue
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
- **Nguyên nhân gốc**: Trong khi `_zhang_penalty_v284:106` đã được sửa bằng `break` để mỗi UAV chỉ bị tính tối đa 1 chỉ báo va chạm nhị phân (`collision <= 6` theo Zhang 2024 Eq. 31), `_extra_swept_penalty_v306` vẫn cộng `extra_pair += 2` cho **mọi cặp $(i, j)$** cắt nhau giữa bước mà không khử trùng lặp per-UAV và không kiểm tra xem UAV `i` hay `j` đã bị phạt va chạm điểm cuối trong `_zhang_penalty_v284` hay chưa.
- **Bằng chứng & Tác động**:
  - *Bậc hai khi bật `swept_penalty_optin=True`*: Nếu 6 UAV bay chéo qua tâm `(500, 500)` lúc `t = 0.5 s` rồi tách nhau `> 50 m` lúc `t = 1.0 s`, `extra_pair = 2 * C(6, 2) = 30` (phạt `-900` thay vì tối đa `-180`). Nếu UAV 0 đã va chạm điểm cuối với UAV 2 (`-30`) và cắt đầu UAV 1 giữa bước, UAV 0 bị phạt chồng thêm `-30` (tổng `-60` cho 1 UAV trong 1 tick).
  - *Tunneling khi tắt (`swept_penalty_optin=False`, mặc định V365)*: UAV 0 từ `(480, 500)` với `v=(+40,0)` → `(520, 500)` và UAV 1 từ `(505, 500)` với `v=(-40,0)` → `(465, 500)` đâm trực diện `0 m` tại `t = 0.3125 s`, nhưng cuối bước cách `55 m > 50 m` → phạt `0`.

---

### [X4-B-04] Mâu Thuẫn Mode-2 Cộng Dồn `total_us` Trong `listen_s` (`radio_energy_v383.py` & `funded_idle_baseline_v386`) + Thiếu Biên `steady_full_step_reserve_j`
- **Severity**: `P1`
- **Reachability**: `ACTIVE` (chạy mỗi bước trên V365 khi `radio_listen_energy_v345=True` và `energy_full_step_preflight=True`)
- **V386_Status**: `PARTIAL` (V386 đã đóng kín lỗ hổng âm `propulsion_j` bằng `one_hop_energy_ledger_v386.py`, nhưng giữ nguyên công thức `dt_s - total_us*1e-6` và sao chép sang hàm mới `funded_idle_baseline_v386`)
- **Prior_V385_ID**: `W4-B-08` (và phần biên dự trữ của `W4-B-03`)
- **Bug_Class**: `CODE_BUG`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:3-4, 40-44`
  - `scripts/gpu/one_hop_energy_ledger_v386.py:63-65`
  - `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:45-53`
- **Code trích dẫn**:
  `radio_energy_v383.py:40-44`:
```python
        listen_s=wp.max(0.0,dt_s-float(total_us)*1.e-6)
        decoded_s=wp.min(listen_s,wp.max(0.0,float(net.rx_decoded_airtime_us[e,u])*1.e-6))
        listen_j=idle_w*listen_s+(rx_w-idle_w)*decoded_s
```
  `one_hop_energy_ledger_v386.py:63-65`:
```python
    tx_us=wp.to_torch(n['tx_airtime']).detach().cpu()[:,:6].float()
    idle_exposure=float(idle_w)*torch.clamp(float(world.params.dt_s)-tx_us*1e-6,min=0.)
    exempt=torch.where(funded,torch.minimum(listen,idle_exposure),torch.zeros_like(listen))
```
- **Nguyên nhân gốc**:
  1. Trong Mode-2 (`radio_energy_v383.py:3-4`), các luồng ACK sidecar chồng lấn thời gian với phát chính nên `total_us` (`tx_airtime`) là **tổng cộng dồn** (có thể vượt `dt_s`), không phải hợp khoảng TX $\cup I_{\text{TX}}$. Việc lấy `dt_s - total_us * 1e-6` ở cả `radio_energy_v383.py:40` và `funded_idle_baseline_v386:64` trừ lặp thời gian chồng lấn, làm thiếu `listen_s`, kẹp oan `decoded_s`, và thu hẹp oan `idle_exposure`.
  2. Ngoài ra, trong `funded_idle_baseline_v386:65`, khi một UAV cạn pin ngay trong pha MAC (`battery_pre < joules`), `listen` đã được chia tỷ lệ theo `funded_fraction`, nhưng `idle_exposure` lại không nhân `funded_fraction` mà chỉ lấy `min(listen, idle_exposure)`. Ví dụ: `idle_w=0.2 W, rx_w=0.4 W, rx_decoded=0.5 s` → `listen_nom = 0.30 J` (`0.20 J` idle + `0.10 J` active RX); với `battery_pre = 0.25 J` (`funded_fraction = 5/6`), `listen_funded = 0.25 J`, hàm mới miễn trừ `0.20 J` thay vì phần idle thực trả `0.20 * 5/6 = 0.1667 J` (lệch `+0.0333 J` vào tín hiệu reward).
  3. Cận trên `steady_full_step_reserve_j` (`rotary_energy.py:45-53`) chỉ dự trữ tối đa `1 * pa_dc_w * dt_s` (`3.0 J` ở `0.5 W`, giả định bán song công TX $\le \Delta t$), không đủ phủ trường hợp Mode-2 có nhiều luồng TX/ACK xếp chồng (ở hover `v_max=0`, `reserve=186.49 J` vs `hover+avionics=183.49 J`, chỉ dư `3.0 J`, bị vượt ngay khi có 2 luồng `0.5 W` xếp chồng `6.0 J`).
- **Bằng chứng & Tác động**: Với 1 khung DATA `200 ms` chồng lấn cùng 4 ACK sidecar `200 ms` trong tick `1.0 s` (`total_us = 1_000_000 µs`, hợp TX thực tế chỉ `0.2 s`, còn `0.8 s` nghe/thu), `listen_s` bị ép về `0.0 s` và `listen_j = 0.0 J` — mất trắng toàn bộ năng lượng RX/IDLE trong `0.8 s` đó.

---

### [X4-B-05] Lỗ Hổng "Cày" Phần Thưởng Phát Hiện Mục Tiêu (Discovery Reward Farming) Do Không Chốt Latch
- **Severity**: `P1`
- **Reachability**: `ACTIVE` (chạy mặc định trong `OneHopWorldV365` / `train_one_hop_power_v365.py`)
- **V386_Status**: `OPEN`
- **Prior_V385_ID**: `W4-B-02`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:79-82`
- **Code trích dẫn**:
```python
        currently_above=ds[0]>=threshold
        if currently_above and above[e,c]==wp.uint8(0):
            crossings[e,c]=wp.uint8(1)
        above[e,c]=wp.uint8(1) if currently_above else wp.uint8(0)
```
- **Nguyên nhân gốc**: `above[e, c]` bị xóa về `0` mỗi khi một quan sát âm tính (false negative với xác suất $1 - P_d$) kéo $m(F) = \text{ds}[0]$ xuống dưới ngưỡng `threshold = 0.95`. Lần quan sát dương tính kế tiếp kéo $m(F)$ vượt lại `0.95` sẽ kích hoạt lại `crossings[e, c] = 1` và cộng thêm `+10.0` (`omega2`) vô hạn lần trên cùng một mục tiêu.
- **Bằng chứng & Tác động**: Với `ds_mf = 0.8`, `ds_me = 0.8`, `tau = 0.95`: $(p=2,n=0)\Rightarrow m(F)=0.9600$ (`+10`); $(2,1)\Rightarrow 0.8276$ (`above=0`); $(3,1)\Rightarrow 0.9612$ (`+10` lần 2); $(3,2)\Rightarrow 0.8322$ (`above=0`); $(4,2)\Rightarrow 0.9615$ (`+10` lần 3). Khác với Xue 2026 Eq. (12) (loại bỏ mục tiêu sau khi xác nhận), lỗi không chốt latch này cho phép tác nhân RL đứng quanh 1 mục tiêu đã phát hiện để khai thác phần thưởng lặp.

---

### [X4-B-06] `_obstacle3_v385` Chỉ Bật Khi `neighbor82_v377=True` (Bỏ Quên DSDV V365) & Vẫn Thiếu `(hx, hy)` / 3D Occlusion
- **Severity**: `P1`
- **Reachability**: `ACTIVE` (`obstacle3_from_world_v332` tạo tensor quan sát vật cản 30 chiều cho RL)
- **V386_Status**: `OPEN`
- **Prior_V385_ID**: `W4-B-07`
- **Bug_Class**: `CODE_BUG` (gating bỏ quên DSDV V365 & aliasing khi `randomize_sizes=True`; riêng số chiều quan sát 30-dim là kế thừa từ `RESEARCH_DESIGN` Zhang Eq. 26 cho NFZ hình tròn)
- **File:Line**: `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:82-136, 157`
- **Code trích dẫn**:
```python
    kernel = _obstacle3_v385 if getattr(p,'neighbor82_v377',False) else _obstacle3_v332
```
  và `_obstacle3_v385:132-134`:
```python
            output[e,u,3*k]=wp.sqrt(best_edge2)/map_size
            output[e,u,3*k+1]=best_x/map_size
            output[e,u,3*k+2]=best_y/map_size
```
- **Nguyên nhân gốc**:
  1. Dòng 157 chỉ kích hoạt `_obstacle3_v385` (đệm `(1,1,1)` và sắp xếp theo khoảng cách mép) khi `neighbor82_v377=True`. Mọi cấu hình DSDV V365 (`hello_frame_bytes=90` hoặc `110`) vẫn chạy `_obstacle3_v332` cũ bị lỗi đệm `(0,0,0)` trùng tọa độ vật cản tại UAV và sắp xếp theo tâm.
  2. Ngay cả khi bật `_obstacle3_v385`, hình chữ nhật cần 4 tham số `(cx, cy, hx, hy)` nhưng kernel chỉ xuất 3 số `(edge_dist, x-cx, y-cy)/1000`, bỏ hoàn toàn `(hx, hy)` khi `randomize_sizes=True`, và không kiểm tra che khuất 3D ở `uav_alt_m=100 m < rect_building_height_m=110 m`.
- **Bằng chứng & Tác động**: Tại UAV `(500, 500)`, Tòa nhà A `(cx=600, cy=500, hx=40, hy=20)` và Tòa nhà B `(cx=600, cy=500, hx=40, hy=70)` (rộng gấp 3.5 lần) đều cho ra bộ ba giống hệt nhau `(0.06, -0.10, 0.00)` trong `_obstacle3_v385`.

---

### [X4-B-07] 4 Buffer Mới V383/V384 Không Được Xóa Trong `_reset_with_device_mask`
- **Severity**: `P2`
- **Reachability**: `ACTIVE` (mọi lần `reset(done)` / `auto_reset_gpu()` trên `WarpParallelMissionV80`)
- **V386_Status**: `OPEN`
- **Prior_V385_ID**: `W4-B-09`
- **Bug_Class**: `CODE_BUG`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:150-154`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:242-254`
- **Code trích dẫn (`mission_v80.py:150-154`)**:
```python
            self.buffers["battery_pre_motion_v384"]=wp.zeros((self.envs,6),dtype=wp.float32,device=self.device)
        self._actual_radio_v383=bool(...)
        self.buffers["step_radio_energy_j"]=wp.zeros((self.envs,6),dtype=wp.float32,device=self.device)
        self.buffers["preflight_retire_v383"]=wp.zeros((self.envs,6),dtype=wp.uint8,device=self.device)
        self.buffers["step_retired_writeoff_j"]=wp.zeros((self.envs,6),dtype=wp.float32,device=self.device)
```
- **Nguyên nhân gốc**: `WarpParallelMissionV80` cấp phát 4 buffer trên nhưng không ghi đè `_reset_with_device_mask`; lớp cha `WarpParallelMissionV79._reset_with_device_mask` (`mission_v79.py:242-254`) chỉ xóa `zhang_violations` qua `clear_violations_v383` mà bỏ sót hoàn toàn 4 buffer này.
- **Bằng chứng & Tác động**: Ngay sau khi `world.reset(mask)` reset môi trường `e`, `step_retired_writeoff_j[e]`, `step_radio_energy_j[e]`, `preflight_retire_v383[e]`, và `battery_pre_motion_v384[e]` vẫn mang giá trị tồn dư từ episode trước. Nếu bất kỳ hàm thống kê/ledger nào (kể cả `funded_idle_baseline_v386` đọc `preflight_retire_v383`) hoặc bước đầu bị `step_blocked` đọc các buffer này trước khi một `step()` không bị chặn ghi đè, dữ liệu episode cũ sẽ rò sang episode mới.

---

### [X4-B-08] Moving PHY 10 ms (`_network_moving_phy_v330`) Vẫn Đột Biến Trạng Thái Sau Overflow Giữa Tick & Bỏ Qua `fraction = 1.0`
- **Severity**: `P2`
- **Reachability**: `INACTIVE / OPT-IN` (`source_dynamic_phy_v330=True`, chạy trong `moving_network_endurance_v372.py`)
- **V386_Status**: `OPEN`
- **Prior_V385_ID**: `W4-B-10`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:177-207, 341-342`
- **Code trích dẫn**:
```python
        for slice_index in range(100):
            self._launch(predict_rf_pose_v330, ..., float(slice_index / 100.0), ...)
            ...
            self._launch(apply_source_snapshot_policy_v330, ..., w["step_blocked"])
            if p.obs_schema_v2:
                self._launch(capture_predicted_hello_v330, ..., w["step_blocked"])
            n.step(..., failed=w["step_blocked"], clear_accumulators=(slice_index == 0), ...)
```
- **Nguyên nhân gốc**: `reject_mac_overflow_v248` chỉ chạy sau khi kết thúc cả 100 lát cắt (`mission_v80.py:299`). Nếu lát cắt `k` gây `n.data["overflow"][e] = 1`, `w["step_blocked"][e]` vẫn bằng `0` ở các lát cắt `k+1..99`, khiến `apply_source_snapshot_policy_v330` và `capture_predicted_hello_v330` tiếp tục ghi đè `n.state.gain`, `_v330_last_sample_us`, `_v330_last_tx/rx`, và `hello_offer_pose`. Ngoài ra, `fraction = 0.00..0.99` không lấy mẫu vị trí cuối bước `1.00` trong khi `_update_phy` bị bỏ qua (`mission_v80.py:341-342`).
- **Bằng chứng & Tác động**: Làm bẩn bộ nhớ đệm snapshot PHY và `hello_offer_pose` khi xảy ra overflow giữa tick; gây trễ cập nhật kênh 1 lát cắt (tối đa `0.4 m` ở `40 m/s`) tại ranh giới tick.

---

### [X4-B-09] `roof_diffraction_v250.py` Dùng Khoảng Cách Ngang 2D Thay Vì 3D Slant ITU-R P.526-16 (+4.53 dB đến +9.05 dB) & Bypass 0 dB Trong Tòa Nhà
- **Severity**: `P1`
- **Reachability**: `INACTIVE / OPT-IN` (`obstacle_model_id == 3` trong `phy_v67.py:209-211`)
- **V386_Status**: `OPEN` (V386 chỉ thêm canonical swap ở `phy_v67.py:196-211` để sửa tính đối xứng FP32, không sửa công thức 2D trong `roof_diffraction_v250.py`)
- **Prior_V385_ID**: `W4-B-11`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py:30, 45-48, 55-59`
- **Code trích dẫn**:
```python
    dist=math.hypot(dx,dy)
...
        if 0.0<t<1.0:
            d1,d2=max(0.01,dist*t),max(0.01,dist*(1.0-t))
            v=(roof-z-t*dz)*math.sqrt(2.0*(d1+d2)/(WAVELENGTH_M*d1*d2))
```
- **Nguyên nhân gốc**: Công thức cạnh dao ITU-R P.526-16 yêu cầu khoảng cách nghiêng 3D $d_{1,\text{3D}} = d_1/\cos\theta$, $d_{2,\text{3D}} = d_2/\cos\theta$ và chiều cao vuông góc tia LOS $h_\perp = h_z\cos\theta$. Dùng `dist` 2D và `h_z` thẳng đứng làm phóng đại $\nu$ lên hệ số $(\cos\theta)^{-3/2}$. Đồng thời, khi cả TX và RX nằm trong hình chiếu 2D của cùng tòa nhà (`t0 <= 0` và `t1 >= 1`), hàm bỏ qua cả hai nhánh và trả về **`0.0 dB`**.
- **Bằng chứng & Tác động**: Tại `f = 2.4 GHz` ($\lambda = 0.125\text{ m}$), $h_z = 10\text{ m}$, $d_{1,\text{2D}} = d_{2,\text{2D}} = 50\text{ m}$: góc nâng $45^\circ$ cho sai số **`+4.53 dB`** ($21.00$ vs $16.47\text{ dB}$); góc nâng $60^\circ$ cho sai số **`+9.05 dB`** ($21.00$ vs $11.95\text{ dB}$).

---

### [X4-B-10] Các Lỗi Nhánh Legacy Còn Tồn Đọng (`_move_v79` Thiếu `* dt_s`, `_v232_unit_counter` XOR Aliasing, Thiếu AoI Decay Trong `mission_v288.py`)
- **Severity**: `P2`
- **Reachability**: `INACTIVE / LEGACY` (chỉ kích hoạt khi gọi `_move_v79` với `dt_s != 1.0`, tắt `scene_v240`, hoặc bật `ds_aoi_eta > 0` trong `mission_v288.py`)
- **V386_Status**: `OPEN` (V386 đã vá `static_raw_count=False` trong `mission_v288.py:66-68`, nhưng 3 điểm này vẫn mở)
- **Prior_V385_ID**: `W4-B-12` (phần còn lại)
- **Bug_Class**: `CODE_BUG`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:228`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/random_scene_v230.py:17`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:66-68`
- **Code trích dẫn (`mission_v79_kernels.py:228`)**:
```python
            step_j = (p_blade + p_ind + p_par + 15.0) + pa_dc_w * air_s
```
- **Nguyên nhân gốc & Bằng chứng**:
  1. `_move_v79` bỏ quên nhân `* dt_s` vào công suất bay (so với `zhang_no_shield_v284.py:44` và `mission_v80_shield.py:469`), gây sai lệch tuyến tính 100% nếu thay đổi bước thời gian `dt_s != 1.0`.
  2. `_v232_unit_counter` (`random_scene_v230.py:17`) XOR trực tiếp `seed_value ^ world_episode ^ salt ^ 0x234f5` khiến các bộ `(ep, e, drone, trial)` khác nhau dễ trùng khóa khi `scene_v240=False`.
  3. `mission_v288.py:66-68` đọc `ledger_pos/neg` sau khi chia `256.0` nhưng không áp suy giảm theo tuổi tin `exp(-eta * age)` nếu cấu hình chạy kết hợp `ds_aoi_eta > 0` theo Xue 2026 Eq. (9).

---

### [X4-B-11] Hợp Nhất Niềm Tin Toàn Cục Tức Thời (Global Oracle Team-Belief) Trong `mission_v288.py`
- **Severity**: `P0` *(theo tiêu chuẩn hệ thống truyền thông phi tập trung Xue/V365)* / `INFO` *(theo giả thiết mạng kết nối hoàn hảo Zhang 2024 Eq. 16–17)*
- **Reachability**: `ACTIVE` (chạy mặc định trong `RadioListenWorldV345` / `OneHopWorldV365` / `train_one_hop_power_v365.py`)
- **V386_Status**: `OPEN`
- **Prior_V385_ID**: `W4-B-01`
- **Bug_Class**: `RESEARCH_DESIGN`
- **File:Line**: `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:64-75`
- **Code trích dẫn**:
```python
        for u in range(N_UAV):
            if net.ledger_gen[e,u,u,c] >= 0:
                factor=1.0 if static_raw_count!=0 else 1.0/256.0
                plus=float(net.ledger_pos[e,u,u,c])*factor
                minus=float(net.ledger_neg[e,u,u,c])*factor
                if zhang_max != 0:
                    p=wp.max(p,plus)
                    n=wp.max(n,minus)
                else:
                    p+=plus
                    n+=minus
        ds=_ds_v79(p,n,logmf,logme)
```
- **Phân tích `RESEARCH_DESIGN` vs `CODE_BUG`**:
  - Mã nguồn cài đặt **chủ đích** công thức Zhang 2024 Eq. (16)–(17), (27)–(28) (nơi tác giả giả định mạng kết nối đầy đủ tức thời giữa mọi UAV, xem Zhang 2024 Mục II.A & III.A.4).
  - Tuy nhiên, khi ghép vào môi trường điều khiển công suất vô tuyến V365 (`train_one_hop_power_v365.py:333-342`), thành phần `mission` reward lấy trực tiếp từ sổ cái oracle này không hề chịu suy hao kênh hay mất gói 802.11 (ngay cả khi `tx_power = 0`, 100% mất gói, đội UAV vẫn hưởng trọn `cognitive` + `discovery` reward). Phần tín hiệu liên kết với mạng chỉ đến từ hạng tử bổ sung `gcs_max_gain_v364`. Đây là **lựa chọn thiết kế nghiên cứu (`RESEARCH_DESIGN`)** cần được công bố minh bạch trong bài báo (rằng `mission` reward là cận trên oracle của nhiệm vụ trinh sát còn `gcs_max_gain` đo thông tin truyền về GCS), tránh nhầm lẫn rằng toàn bộ reward nhiệm vụ đã đi qua PHY/MAC.

---

### [X4-B-12] Toàn Bộ Kernel Động Lực Học GPU Bỏ Qua Năng Lượng Gia Tốc (Thrust-Tilt & Động Năng) & Sai Lệch Khối Lượng `2.0 kg` vs `1.0 kg`
- **Severity**: `P2`
- **Reachability**: `ACTIVE` (mọi bước di chuyển trên V365 dùng `_move_nominal_force_v284`)
- **V386_Status**: `OPEN`
- **Prior_V385_ID**: `NEW` (mở rộng từ đối chiếu khối lượng trong `W4-B-12`)
- **Bug_Class**: `RESEARCH_DESIGN`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:38-44` (**ACTIVE**)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:97, 462-469`
  - `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:28, 56-82`
- **Code trích dẫn (`zhang_no_shield_v284.py:38-44`)**:
```python
            v=wp.sqrt(vx*vx+vy*vy)
            x=v*v/(2.0*4.03*4.03)
            p_blade=79.86*(1.0+3.0*v*v/14400.0)
            p_ind=88.63*wp.sqrt(1.0/(wp.sqrt(1.0+x*x)+x))
            p_par=0.5*0.6*1.225*0.05*0.503*v*v*v
            air_s=wp.float32(net.tx_airtime[e,u])/1.0e6
            step_j=(p_blade+p_ind+p_par+15.0)*dt_s+pa_dc_w*air_s
```
- **Phân tích `RESEARCH_DESIGN` & Bằng chứng số**:
  - Mô-đun CPU `rotary_energy.py:56-82` (`zeng_propulsion_power_with_accel_w`) đã cài đặt đầy đủ công suất cảm ứng nghiêng lực đẩy (Zeng et al. 2019, Appendix A Eq. 69, $\kappa = \sqrt{1+(a/g)^2}$) và công suất thay đổi động năng $\Delta \text{KE}/(\eta_{\text{prop}}\Delta t)$ với `uav_mass_kg = 2.0 kg`, `prop_efficiency = 0.70`.
  - Ngược lại, **tất cả** kernel GPU (`_move_nominal_force_v284`, `_move_v80_open`, `_move_v79`) và `steady_full_step_reserve_j` chỉ dùng mô hình bay bằng ổn định (Zeng Eq. 12, `zeng_propulsion_power_w`), bỏ qua hoàn toàn năng lượng gia tốc. Đồng thời động lực học `mission_v80_shield.py:97` dùng `m = 1.0 kg` theo Zhang 2024 Eq. (1) thay vì `2.0 kg` trong `rotary_energy.py:28`.
  - **Độ lớn sai khác** (tính trực tiếp bằng `rotary_energy.py` trên V386, `dt_s = 1.0 s`, `a = 8 m/s²`):
    - Tăng tốc `0 → 8 m/s`: bay bằng `129.01 W` vs có gia tốc `279.95 W` (**chênh `+150.95 W`**, gấp 2.17×).
    - Tăng tốc `32 → 40 m/s`: bay bằng `706.94 W` vs có gia tốc `1372.02 W` (**chênh `+665.08 W`**, gần gấp 2×).
  - Đây là đơn giản hóa mô hình (`RESEARCH_DESIGN`, bám sát Zeng 2019 Eq. 12 ở trạng thái quasi-steady), nhưng cần ghi nhận rõ vì chính sách RL đổi vận tốc liên tục (`a_max = 8 m/s²`) sẽ tiêu hao pin thấp hơn đáng kể so với mô hình vật lý có gia tốc.

---

## 3. Bảng Tổng Hợp Kết Quả Kiểm Toán V386 — Domain X4 (Agent B)

| Mã lỗi | Severity | Reachability | V386_Status | Prior_V385_ID | Bug_Class | Tóm tắt ngắn gọn |
|---|---|---|---|---|---|---|
| `X4-B-01` | **P1** | ACTIVE | OPEN | `W4-B-04` | `CODE_BUG` | Thiếu `battery_comp[e,u]=0.0` khi kẹp pin về 0 ở cả 3 kernel propulsion & `radio_listen_v345.py` |
| `X4-B-02` | **P1** | ACTIVE | OPEN | `W4-B-05` | `CODE_BUG` | UAV cạn pin bị bỏ qua khỏi kiểm tra va chạm No-Shield (`zhang_no_shield_v284.py:99, 184`) |
| `X4-B-03` | **P1** | ACTIVE/OPT-IN | OPEN | `W4-B-06` | `CODE_BUG` | `_extra_swept_penalty_v306` phạt kép & tăng bậc hai $k(k-1)$; mặc định `swept_penalty_optin=False` hở tunneling |
| `X4-B-04` | **P1** | ACTIVE | PARTIAL | `W4-B-08` / `W4-B-03` | `CODE_BUG` | `dt_s - total_us*1e-6` trong `radio_energy_v383.py:40` & `funded_idle_baseline_v386:64` mâu thuẫn Mode-2; `reserve_j` thiếu biên overlap |
| `X4-B-05` | **P1** | ACTIVE | OPEN | `W4-B-02` | `CODE_BUG` | Discovery reward farming trong `mission_v288.py:79-82` (`above` không chốt latch) |
| `X4-B-06` | **P1** | ACTIVE | OPEN | `W4-B-07` | `CODE_BUG` | `_obstacle3_v385` chỉ chạy khi `neighbor82_v377=True` (bỏ quên DSDV V365); vẫn thiếu `(hx, hy)` & 3D occlusion |
| `X4-B-07` | **P2** | ACTIVE | OPEN | `W4-B-09` | `CODE_BUG` | 4 buffer V383/V384 (`mission_v80.py:150-154`) không được reset trong `_reset_with_device_mask` |
| `X4-B-08` | **P2** | INACTIVE/OPT-IN | OPEN | `W4-B-10` | `CODE_BUG` | Moving PHY V330 vẫn đột biến snapshot PHY/HELLO sau overflow giữa tick & bỏ qua `fraction=1.0` |
| `X4-B-09` | **P1** | INACTIVE/OPT-IN | OPEN | `W4-B-11` | `CODE_BUG` | `roof_diffraction_v250.py` dùng 2D thay vì 3D slant (+4.53 dB tại $45^\circ$, +9.05 dB tại $60^\circ$) & 0 dB trong tòa nhà |
| `X4-B-10` | **P2** | INACTIVE/LEGACY | OPEN | `W4-B-12` | `CODE_BUG` | Nhánh legacy: `_move_v79` thiếu `* dt_s`, `_v232_unit_counter` XOR alias, `mission_v288` thiếu AoI decay khi `eta>0` |
| `X4-B-11` | **P0/INFO** | ACTIVE | OPEN | `W4-B-01` | `RESEARCH_DESIGN` | Global oracle team-belief fusion trong `mission_v288.py:64-75` (đúng Zhang Eq. 16–17 nhưng không qua mạng 802.11) |
| `X4-B-12` | **P2** | ACTIVE | OPEN | `NEW` | `RESEARCH_DESIGN` | Kernel GPU bỏ qua năng lượng gia tốc (`+150.95 W` ở `0→8 m/s`, `+665.08 W` ở `32→40 m/s`) & lệch `m=2 kg` vs `1 kg` |

- **Tổng số phát hiện**: **12 mục** (`X4-B-01` → `X4-B-12`), gồm **10 `CODE_BUG`** (`P1`: **7**, `P2`: **3**; trong đó **7 ACTIVE**, **3 INACTIVE/OPT-IN/LEGACY**) và **2 `RESEARCH_DESIGN`** (`X4-B-11`, `X4-B-12`, đều **ACTIVE**).
- **Xác nhận đóng kín trong V386**: Lỗi âm `propulsion_j` / unclamped radio accounting (`W4-B-03` phần chính), lỗi scale `1/256` trong `mission_v288.py`, đối xứng FP32 nhiễu xạ trong `phy_v67.py`, parity Manhattan blackout NumPy, và mẫu số `mean_target_coverage` đều đã được đóng kín và kiểm chứng trên mã nguồn V386.
