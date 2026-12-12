# Báo Cáo Kiểm Toán Độc Lập V387 — Domain Y4 (Phase 1 Discovery Agent B)

- **Phạm vi Domain Y4**: Mission Dynamics, Obstacles (`_obstacle3_v385`), NFZ / No-Shield, Safety Shield & Backup, Bảo toàn Năng lượng (`one_hop_energy_ledger_v386.py`, `radio_energy_v383.py`, Kahan `battery_comp`, `active_uav_seconds`, `train_joint_radio_v345.py`, `moving_network_endurance_v372.py`, `rotary_energy.py`), và Moving PHY (`_network_moving_phy_v330`).
- **Mã nguồn V387 (READ-ONLY)**: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v387/V387_FULL_SOURCE_97_ISSUE_CPU_EVIDENCE_20261210/SOURCE`
- **Tính độc lập**: Kiểm toán hoàn toàn độc lập, tuyệt đối không đọc `domainY4_agentA.md` hay bất kỳ tệp nào trong `v387_audit_reports/`.

---

## 1. Xác Minh Các Bản Vá V387 So Với V386 (Domain Y4)

Đối chiếu trực tiếp toàn bộ cây mã nguồn V387 với V386 cho thấy các thay đổi của V387 thuộc/liên quan Domain Y4 tập trung tại: `scripts/gpu/one_hop_energy_ledger_v386.py`, `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py`, `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py`, `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py`, `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py`, `scripts/gpu/one_hop_world_v365.py`, `scripts/gpu/train_one_hop_power_v365.py`, và 2 tệp mới `scripts/gpu/gcs_information_gain_v387.py`, `scripts/gpu/one_hop_metrics_v387.py`. Các tệp `zhang_no_shield_v284.py`, `zhang_obstacle3_v332.py`, `energy_preflight_v383.py`, `radio_energy_v383.py`, `radio_listen_v345.py`, `roof_diffraction_v250.py`, `rotary_energy.py`, `moving_network_endurance_v372.py`, `train_joint_radio_v345.py`, `mission_v79_kernels.py`, `mission_v80_shield.py` **giữ nguyên từng byte so với V386**.

| Hạng mục kiểm tra V386 → V387 | Trạng thái trên V387 | Bằng chứng trực tiếp trên mã nguồn V387 |
|---|---|---|
| **Chia tỷ lệ `funded_fraction` trong `funded_idle_baseline_v386`** | **ĐÃ ĐÓNG KÍN (FIXED)** | `one_hop_energy_ledger_v386.py:73-85`: Tính `requested_listen = idle_exposure + (rx_w - idle_w)*decoded_s`, `funded_fraction = clamp(listen / requested_listen, 0, 1)` và miễn trừ `min(listen, idle_exposure * funded_fraction)`. |
| **Cộng `pa_slope`, `ack_power_w <= 0`, bắt `unattributed_radio_j`, bỏ kẹp im `flight_j`** | **ĐÃ ĐÓNG KÍN (FIXED)** | `mission_v79.py:138-140`, `one_hop_energy_ledger_v386.py:26-30, 47-51, 59`: Dùng `world.pa_slope`, kế thừa `base_rf` khi `ack_power_w <= 0`, báo lỗi nếu `unattributed > 1e-4`, và trả `float(prop.sum())` không kẹp `np.maximum(0., prop)`. |
| **Chốt latch Discovery Reward cho Neighbor82 (`zhang_once_per_cell_v387`)** | **VÁ MỘT PHẦN (PARTIAL)** | `mission_v288.py:56, 82-88`, `train_one_hop_power_v365.py:142`: Đã chốt `above[e,c] = 1` một lần/episode khi `neighbor82_v377=True`, **nhưng vẫn tắt mặc định** cho DSDV V365 (`neighbor82_v377=False`) và `train_joint_radio_v345.py` (xem `Y4-B-12`). |
| **Đối xứng FP32 cho mọi chế độ vật cản PHY (`0, 1, 2, 3`)** | **ĐÃ ĐÓNG KÍN (FIXED)** | `phy_v67.py:197-235`: Sắp xếp đầu mút vật lý `(x, y, z)` cho tất cả chế độ vật cản (tuy nhiên công thức nhiễu xạ 2D trong `roof_diffraction_v250.py` vẫn sai — xem `Y4-B-11`). |
| **`active_uav_seconds`, `train_joint_radio_v345.py`, `gcs_information_gain_v387.py`** | **PHÁT HIỆN MỚI (NEW)** | Xem **`Y4-B-01`**, **`Y4-B-02`**, **`Y4-B-03`**. |
| **Kahan `battery_comp`, va chạm UAV cạn pin, swept penalty, Mode-2 `total_us`/`reserve_j`, `_obstacle3_v385`, reset 4 buffer V383/V384, Moving PHY post-overflow, roof 2D** | **VẪN MỞ (OPEN)** | Xem **`Y4-B-04`** → **`Y4-B-11`**. |

---

## 2. Chi Tiết Các Phát Hiện Trên V387 (Domain Y4)

### [Y4-B-01] `active_uav_seconds` (và `powered_sample_v387`) Đếm Khống UAV Đã Bị Preflight-Retire & Bỏ Quên Nhân `dt_s`
- **Severity**: `P1`
- **Reachability**: `ACTIVE` (chạy mặc định trong `train_one_hop_power_v365.py`, nơi `energy_full_step_preflight=True`)
- **V387_Status**: `NEW`
- **Prior_V386_ID**: `NEW`
- **Bug_Class**: `CODE_BUG`
- **File:Line**:
  - `scripts/gpu/train_one_hop_power_v365.py:270-272, 311`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:276-285, 318-322`
- **Code trích dẫn (`train_one_hop_power_v365.py:270-272, 311`)**:
```python
        sh,sd,na,mh,md=powered_sample_v387(h,d,active)
        power_hello_sum+=sh;power_data_sum+=sd
        sum_fields['power_active_samples']+=na
...
        sum_fields['active_uav_seconds']+=int((battery_pre>0).sum())
```
- **Nguyên nhân gốc**:
  1. Trên `OneHopWorldV365` (`energy_full_step_preflight=True`), một UAV có `0 < battery_pre < full_step_reserve_j` (ví dụ `150 J < 804.64 J`) bị `snapshot_preflight_v383` đánh dấu `preflight_retire_v383[e, u] = 1`, bị `mute_unfunded_v252` tắt radio **trước MAC**, và bị `commit_retirement_v383` xóa pin về `0` **trước propulsion** — tức hoàn toàn **không phát sóng, không bay, không cảm biến** trong suốt tick đó.
  2. Tuy nhiên, `train_one_hop_power_v365.py:311` đếm `(battery_pre > 0).sum()` (không loại trừ `preflight_retire_v383 != 0`) và không nhân với `float(world.params.dt_s)`. Tương tự, dòng 270 truyền mặt nạ `active` trước bước (bao gồm cả UAV bị preflight-retire) vào `powered_sample_v387`, làm nhiễu mẫu số `power_active_samples` và `mean_p_hello_w`/`mean_p_data_w` bằng lệnh công suất không bao giờ được phát.
- **Bằng chứng & Tác động**: Mỗi episode có 6 UAV lần lượt cạn pin dưới ngưỡng `804.64 J` sẽ bị đếm khống tối đa **`+6` `active_uav_seconds`** (và `+6` mẫu công suất ma trong `power_active_samples`), làm sai lệch toàn bộ chỉ số hiệu suất theo thời gian hoạt động (như `J/active_uav_second`, `m/active_uav_second`) trong `compare_rf_six_arm_v372.py:19`.

---

### [Y4-B-02] `train_joint_radio_v345.py` Bỏ Qua Hoàn Toàn `one_hop_energy_ledger_v386.py`, Trộn TX Chưa Kẹp Với RX Đã Kẹp & Phạt Trực Tiếp IDLE Không Miễn Trừ
- **Severity**: `P1`
- **Reachability**: `ACTIVE` (trên đường chạy pilot `scripts/gpu/train_joint_radio_v345.py`)
- **V387_Status**: `OPEN` / `NEW` (V386–V387 chỉ vá `train_one_hop_power_v365.py` và `moving_network_endurance_v372.py`, bỏ quên hoàn toàn `train_joint_radio_v345.py`)
- **Prior_V386_ID**: `NEW`
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `scripts/gpu/train_joint_radio_v345.py:58-69, 183-190, 212-215, 261-264`
- **Code trích dẫn (`train_joint_radio_v345.py:58-69, 183-190, 261-262`)**:
```python
def _frame_radio_energy_j_per_world(world):
    n=world.network.data
    us=wp.to_torch(n['tx_airtime'])[:,:6].to(torch.float32)
    correction=(wp.to_torch(n['hello_extra_energy_j'])[:,:6].to(torch.float32)
                +wp.to_torch(n['data_extra_energy_j'])[:,:6].to(torch.float32))
    radio_rx_idle=wp.to_torch(n['radio_listen_energy_j'])[:,:6].to(torch.float32)
    energy=(us*1e-6+correction+radio_rx_idle).sum(-1)
...
        radio_energy=_frame_radio_energy_j_per_world(world)
        reward=_reward_from_novel_gcs_evidence_v362(mission,novel,peer,radio_energy,tries,
              failed=wp.to_torch(world.buffers['failed']))
...
        'mean_hello_power_w':hello_power_sum/(envs*6*steps),
        'mean_data_power_w':data_power_sum/(envs*6*steps),
```
- **Nguyên nhân gốc**:
  1. `_frame_radio_energy_j_per_world` không đọc `step_radio_energy_j` mà cộng trực tiếp TX **chưa kẹp** (`us*1e-6 + hello_extra + data_extra`, đồng thời hardcode `pa_dc_w = 1.0 W` và bỏ qua `ack_power_w`) với `radio_listen_energy_j` **đã kẹp pro-rata** (từ V386 `radio_energy_v383.py:54`). Khi pin cạn trong pha MAC, `energy` vượt quá năng lượng pin thực trừ, tạo joule ảo trong cả `total_uav_radio_energy_j` lẫn reward `-10 * radio_energy`.
  2. Dòng 189–190 không truyền `radio_idle_baseline_j` (mặc định `None`), nên phạt `-10 * idle_w * 6` mỗi bước sống của UAV — khuyến khích UAV chết sớm để thoát phạt IDLE (chính lỗi mà `train_one_hop_power_v365.py` đã sửa bằng `funded_idle_baseline_v386`).
  3. Dòng 212–213, 261–262 cộng dồn `p_hello`/`p_data` của cả UAV đã cạn pin và chia cho `envs * 6 * steps` (chưa dùng `powered_sample_v387` / `mean_active_power_v387`), và docstring dòng 273 (*"RX time counts only successfully decoded PHY frames; failed receives/CCA are charged idle"*) đã lỗi thời so với Mode-2 CCA-busy RX ở `source_overlap_v383.py:96-102`.
- **Bằng chứng & Tác động**: Với UAV còn `0.05 J`, `tx_airtime = 400_000 µs` (`0.40 J`), `listen_nom = 0.17 J`: `radio_energy_v383.py` chỉ trừ `0.05 J` và ghi `radio_listen_energy_j = 0.0149 J`, nhưng `_frame_radio_energy_j_per_world` báo `0.40 + 0.0149 = 0.4149 J` (gấp **8.3 lần** năng lượng thực trả) và phạt `-4.15` điểm reward.

---

### [Y4-B-03] Kernel Mới `update_gcs_info_v387` Không Kiểm Tra `post_step_blocked` / `failed`, Vẫn Đột Biến `gcs_min_u_v387` Khi Bước Bị Chặn
- **Severity**: `P2`
- **Reachability**: `ACTIVE` (trên đường chạy Neighbor82 V387 khi `network_information_gain_reward_v387=True`)
- **V387_Status**: `NEW` (phát sinh từ tệp mới `scripts/gpu/gcs_information_gain_v387.py`)
- **Prior_V386_ID**: `NEW`
- **Bug_Class**: `CODE_BUG`
- **File:Line**:
  - `scripts/gpu/gcs_information_gain_v387.py:26-49, 51-61`
  - `scripts/gpu/train_one_hop_power_v365.py:345-351`
- **Code trích dẫn (`gcs_information_gain_v387.py:26-49`)**:
```python
@wp.kernel
def update_gcs_info_v387(s:NetworkBuffersV67,d:SimDimsV67,
         minimum:wp.array2d(dtype=wp.float32),
         delta:wp.array2d(dtype=wp.float32),
         logmf:float,logme:float,raw_count:int,zhang_max:int):
    e,c=wp.tid()
    ...
    u=_ds_v79(p,n,logmf,logme)[2]
    was=minimum[e,c]
    now=wp.min(was,u)
    delta[e,c]=wp.max(0.0,was-now)
    minimum[e,c]=now
```
- **Nguyên nhân gốc**: Trái ngược với `_compute_zhang_reward_v288` (`mission_v288.py:60-61`), `update_gcs_info_v387` không nhận mặt nạ `post_step_blocked` hay `failed`. Nếu bất kỳ caller nào gọi `gcs_information_gain_v387(world)` trên một env đã `failed[e] != 0` hoặc `post_step_blocked[e] != 0`, kernel vẫn tính `delta[e, c] > 0`, ghi đè `minimum[e, c]`, và `train_one_hop_power_v365.py:350` vẫn cộng `float(novel.sum())` vào `sum_fields['gcs_info_gain_v387']` dù `_reward_from_novel_gcs_evidence_v362` xóa shaping theo `failed`.
- **Bằng chứng & Tác động**: Nếu env `e` bị `failed` sau bước có gói tin GCS hợp lệ hoặc sau thao tác debug/test, `gcs_info_gain_v387` và `gcs_information_bonus` bị cộng điểm trên env lỗi và trạng thái `gcs_min_u_v387` bị tiêu thụ mất.

---

### [Y4-B-04] Thiếu Xóa `battery_comp[e, u] = 0.0` Khi Kẹp Pin Về 0 Trong Cả 3 Kernel Propulsion & `radio_listen_v345.py`
- **Severity**: `P1`
- **Reachability**: `ACTIVE` (`_move_nominal_force_v284` chạy mỗi bước trên V365/V387)
- **V387_Status**: `OPEN`
- **Prior_V386_ID**: `X4-B-01` (V385: `W4-B-04`)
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
- **Nguyên nhân gốc & Bằng chứng**: Khi `t_k < 0.0`, pin được kẹp về `0.0` nhưng `battery_comp[e, u]` không được xóa về `0.0`. Với `b0 = float32(199.44199)`, `step_j = float32(788.49054)`, `battery_comp = float32(-6.1035156e-05) < 0` ngay sau bước cạn pin — vi phạm bất biến `(battery == 0 ⇒ battery_comp == 0)` trong checkpoint/trạng thái sau step và có thể hồi sinh pin dương ở nhánh `_actual_radio_v383=False` hoặc `radio_listen_v345.py`.

---

### [Y4-B-05] UAV Đã Cạn Pin Biến Mất Khỏi Kiểm Tra Va Chạm Trong Chế Độ No-Shield
- **Severity**: `P1`
- **Reachability**: `ACTIVE` (`_zhang_penalty_v284` chạy mặc định trên V365/V387)
- **V387_Status**: `OPEN`
- **Prior_V386_ID**: `X4-B-02` (V385: `W4-B-05`)
- **Bug_Class**: `CODE_BUG`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:98-100`
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:183-185`
- **Code trích dẫn**:
```python
            for j in range(6):
                if j==i or battery[e,j]<=0.0:
                    continue
```
- **Nguyên nhân gốc & Bằng chứng**: Bỏ qua mọi UAV `j` có `battery[e, j] <= 0.0` khỏi danh sách vật cản va chạm, mâu thuẫn trực tiếp với `flight_safety_energy.py:375-376` và `mission_v80_shield.py:402-406`. UAV còn sống có thể bay xuyên thẳng qua tọa độ UAV đã cạn pin/bị preflight-retire ở cùng cao độ `100 m` với mức phạt bằng `0`.

---

### [Y4-B-06] `_extra_swept_penalty_v306` Phạt Kép & Tăng Bậc Hai $k(k-1)$ (và Khe Tunneling Khi `swept_penalty_optin=False`)
- **Severity**: `P1`
- **Reachability**: `ACTIVE` (`swept_penalty_optin=False` mặc định tại `mission_v80.py:23`) & `OPT-IN` (`_extra_swept_penalty_v306` tại `mission_v80.py:395-402`)
- **V387_Status**: `OPEN`
- **Prior_V386_ID**: `X4-B-03` (V385: `W4-B-06`)
- **Bug_Class**: `CODE_BUG` (đối với lỗi phạt kép / $k(k-1)$ trong `_extra_swept_penalty_v306`)
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:23, 395-402`
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:183-210`
- **Code trích dẫn (`zhang_no_shield_v284.py:183-209`)**:
```python
            for j in range(i+1,6):
                ...
                if mdx*mdx+mdy*mdy < safe_distance*safe_distance:
                    extra_pair += 2
```
- **Nguyên nhân gốc & Bằng chứng**: `_extra_swept_penalty_v306` cộng `extra_pair += 2` cho mọi cặp $(i, j)$ mà không khử trùng lặp per-UAV như `_zhang_penalty_v284:106` (tối đa `extra_pair = 30`, phạt `-900` thay vì `-180`, và có thể phạt kép `-60` lên 1 UAV đã va chạm điểm cuối). Ngược lại, khi để mặc định `swept_penalty_optin=False`, 2 UAV bay ngược chiều `40 m/s` từ `(480,500)` và `(505,500)` đâm xuyên nhau tại `t=0.3125 s` nhưng cách nhau `55 m > 50 m` cuối bước và chịu phạt `0`.

---

### [Y4-B-07] Mâu Thuẫn Mode-2 Cộng Dồn `total_us` Trong `listen_s` (`radio_energy_v383.py:40` & `funded_idle_baseline_v386:73`) + Thiếu Biên `steady_full_step_reserve_j`
- **Severity**: `P1`
- **Reachability**: `ACTIVE` (chạy mỗi bước trên V365/V387 với Mode-2 ACK sidecars)
- **V387_Status**: `PARTIAL` (V387 đã sửa pro-rata `funded_fraction` trong `funded_idle_baseline_v386:78-85`, nhưng giữ nguyên công thức trừ `total_us` cộng dồn khỏi `dt_s` và giữ nguyên cận dự trữ bán song công)
- **Prior_V386_ID**: `X4-B-04` (V385: `W4-B-08` & phần dự trữ `W4-B-03`)
- **Bug_Class**: `CODE_BUG`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:3-4, 40-44`
  - `scripts/gpu/one_hop_energy_ledger_v386.py:73-76`
  - `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:45-53`
- **Code trích dẫn (`one_hop_energy_ledger_v386.py:72-75`)**:
```python
    tx_us=wp.to_torch(n['tx_airtime']).detach().cpu()[:,:6].float()
    non_tx_s=torch.clamp(float(world.params.dt_s)-tx_us*1e-6,min=0.)
    decoded_us=wp.to_torch(n['rx_decoded_airtime_us']).detach().cpu()[:,:6].float()
    decoded_s=torch.minimum(non_tx_s,torch.clamp(decoded_us*1e-6,min=0.))
```
- **Nguyên nhân gốc & Bằng chứng**: Trong Mode-2, `total_us` là tổng cộng dồn các luồng TX chính + ACK sidecar chồng lấn (không phải hợp khoảng TX $\cup I_{\text{TX}}$). Lấy `dt_s - total_us * 1e-6` trừ lặp thời gian chồng lấn: với 1 DATA `200 ms` + 4 ACK sidecar chồng lấn `200 ms` (`total_us = 1_000_000 µs`, hợp TX thực chỉ `0.2 s`), `listen_s` và `non_tx_s` bị ép về `0.0 s`, làm mất toàn bộ `0.8 s` năng lượng nghe/thu và miễn trừ IDLE. Đồng thời `steady_full_step_reserve_j` (`rotary_energy.py:45-53`) chỉ dự trữ `1 * pa_dc_w * dt_s` (`3.0 J` ở `0.5 W`), bị vượt khi 2 luồng `0.5 W` xếp chồng (`6.0 J > 3.0 J` tại hover `v_max=0`).

---

### [Y4-B-08] `_obstacle3_v385` Chỉ Bật Khi `neighbor82_v377=True` (Bỏ Quên DSDV V365) & Vẫn Thiếu `(hx, hy)` / 3D Occlusion
- **Severity**: `P1`
- **Reachability**: `ACTIVE`
- **V387_Status**: `OPEN`
- **Prior_V386_ID**: `X4-B-06` (V385: `W4-B-07`)
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:82-136, 157`
- **Code trích dẫn**:
```python
    kernel = _obstacle3_v385 if getattr(p,'neighbor82_v377',False) else _obstacle3_v332
```
- **Nguyên nhân gốc & Bằng chứng**: Mọi cấu hình DSDV V365 (`hello_frame_bytes=90/110`) vẫn chạy `_obstacle3_v332` cũ bị lỗi đệm `(0,0,0)` trùng vật cản tại UAV và sắp xếp theo tâm. Ngay cả trong `_obstacle3_v385`, chỉ xuất 3 số `(edge_dist, x-cx, y-cy)/1000` (thiếu `(hx, hy)` khi `randomize_sizes=True` và thiếu 3D occlusion ở `z=100 m < 110 m`): tại UAV `(500,500)`, Tòa nhà A `(600,500,hx=40,hy=20)` và Tòa nhà B `(600,500,hx=40,hy=70)` (rộng gấp 3.5×) đều xuất ra `(0.06, -0.10, 0.00)`.

---

### [Y4-B-09] 4 Buffer V383/V384 Trong `mission_v80.py:156-160` Vẫn Không Được Xóa Trong `_reset_with_device_mask`
- **Severity**: `P2`
- **Reachability**: `ACTIVE` (mọi lần `reset(done)` / `auto_reset_gpu()` trên `WarpParallelMissionV80` / `OneHopWorldV365`)
- **V387_Status**: `OPEN` (V387 chỉ thêm reset cho `gcs_min_u_v387` / `gcs_info_delta_v387` ở `one_hop_world_v365.py:150-155`, vẫn bỏ sót 4 buffer này)
- **Prior_V386_ID**: `X4-B-07` (V385: `W4-B-09`)
- **Bug_Class**: `CODE_BUG`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:156-160`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:243-256`
  - `scripts/gpu/one_hop_world_v365.py:150-155`
- **Code trích dẫn (`mission_v80.py:156-160`)**:
```python
            self.buffers["battery_pre_motion_v384"]=wp.zeros((self.envs,6),dtype=wp.float32,device=self.device)
        self._actual_radio_v383=bool(...)
        self.buffers["step_radio_energy_j"]=wp.zeros((self.envs,6),dtype=wp.float32,device=self.device)
        self.buffers["preflight_retire_v383"]=wp.zeros((self.envs,6),dtype=wp.uint8,device=self.device)
        self.buffers["step_retired_writeoff_j"]=wp.zeros((self.envs,6),dtype=wp.float32,device=self.device)
```
- **Nguyên nhân gốc & Bằng chứng**: `WarpParallelMissionV80` không ghi đè `_reset_with_device_mask`, nên sau `reset(mask)` hoặc `auto_reset_gpu()`, cả 4 buffer giữ nguyên giá trị từ episode trước cho đến khi một bước không bị `step_blocked` ghi đè.

---

### [Y4-B-10] Moving PHY 10 ms (`_network_moving_phy_v330`) Vẫn Đột Biến Trạng Thái Sau Overflow Giữa Tick & Bỏ Qua `fraction = 1.0`
- **Severity**: `P2`
- **Reachability**: `INACTIVE / OPT-IN` (`source_dynamic_phy_v330=True`, dùng trong `moving_network_endurance_v372.py`)
- **V387_Status**: `OPEN`
- **Prior_V386_ID**: `X4-B-08` (V385: `W4-B-10`)
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:183-213, 347-348`
- **Code trích dẫn (`mission_v80.py:183-213`)**:
```python
        for slice_index in range(100):
            self._launch(predict_rf_pose_v330, ..., float(slice_index / 100.0), ...)
            ...
            self._launch(apply_source_snapshot_policy_v330, ..., w["step_blocked"])
            if p.obs_schema_v2:
                self._launch(capture_predicted_hello_v330, ..., w["step_blocked"])
            n.step(..., failed=w["step_blocked"], clear_accumulators=(slice_index == 0), ...)
```
- **Nguyên nhân gốc & Bằng chứng**: `reject_mac_overflow_v248` chỉ chạy ở dòng `305` sau khi kết thúc cả 100 lát cắt. Nếu lát cắt `k` gây `overflow[e] = 1`, các lát cắt `k+1..99` vẫn gọi `apply_source_snapshot_policy_v330` và `capture_predicted_hello_v330` với `step_blocked[e] == 0`, làm bẩn `n.state.gain`, `_v330_last_*`, và `hello_offer_pose`. Ngoài ra `slice_index = 0..99` không lấy mẫu `fraction = 1.0` trong khi `_update_phy` bị bỏ qua.

---

### [Y4-B-11] `roof_diffraction_v250.py` Dùng Khoảng Cách Ngang 2D Thay Vì 3D Slant ITU-R P.526-16 (+4.53 dB đến +9.05 dB) & Bypass 0 dB Trong Tòa Nhà
- **Severity**: `P1`
- **Reachability**: `INACTIVE / OPT-IN` (`obstacle_model_id == 3` tại `phy_v67.py:209-211`)
- **V387_Status**: `OPEN` (V387 mở rộng đối xứng FP32 ở `phy_v67.py:197-235` cho mọi mode, nhưng không sửa công thức 2D trong `roof_diffraction_v250.py`)
- **Prior_V386_ID**: `X4-B-09` (V385: `W4-B-11`)
- **Bug_Class**: `CODE_BUG`
- **File:Line**: `research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py:30, 45-48, 55-59`
- **Code trích dẫn**:
```python
    dist=math.hypot(dx,dy)
...
            d1,d2=max(0.01,dist*t),max(0.01,dist*(1.0-t))
            v=(roof-z-t*dz)*math.sqrt(2.0*(d1+d2)/(WAVELENGTH_M*d1*d2))
```
- **Nguyên nhân gốc & Bằng chứng**: Phóng đại tham số Fresnel $\nu$ lên hệ số $(\cos\theta)^{-3/2}$ (`+4.53 dB` tại góc nâng $45^\circ$, `+9.05 dB` tại $60^\circ$ với `f = 2.4 GHz`, $h_z = 10\text{ m}$, $d_{1,\text{2D}}=d_{2,\text{2D}}=50\text{ m}$), và trả về `0.0 dB` khi cả TX và RX đều nằm trong cùng tòa nhà (`t0 <= 0, t1 >= 1`).

---

### [Y4-B-12] Discovery Reward Farming Vẫn Mở Trên DSDV V365 / `train_joint_radio_v345.py` + Các Lỗi Nhánh Legacy
- **Severity**: `P1` (DSDV V365 & `train_joint_radio_v345.py`) / `P2` (legacy)
- **Reachability**: `ACTIVE` (trên DSDV V365 & `train_joint_radio_v345.py`) & `INACTIVE / LEGACY`
- **V387_Status**: `PARTIAL` (V387 chỉ đóng Discovery Farming khi `neighbor82_v377=True`)
- **Prior_V386_ID**: `X4-B-05` & `X4-B-10`
- **Bug_Class**: `CODE_BUG`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:79-88`
  - `scripts/gpu/one_hop_world_v365.py:209-212`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:228`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/random_scene_v230.py:17`
- **Code trích dẫn (`mission_v288.py:79-88`)**:
```python
        currently_above=ds[0]>=threshold
        if currently_above and above[e,c]==wp.uint8(0):
            crossings[e,c]=wp.uint8(1)
        if once_per_cell != 0:
            if currently_above:
                above[e,c]=wp.uint8(1)
        else:
            above[e,c]=wp.uint8(1) if currently_above else wp.uint8(0)
```
- **Nguyên nhân gốc & Bằng chứng**:
  1. Trên DSDV V365 (`neighbor82_v377=False`) và `train_joint_radio_v345.py`, `zhang_once_per_cell_v387=False`, nên chuỗi $(2,0)\to(2,1)\to(3,1)\to(3,2)\to(4,2)$ vẫn cộng `+10` lặp lại vô hạn trên cùng một mục tiêu.
  2. `_move_v79` (`mission_v79_kernels.py:228`) vẫn thiếu `* dt_s`; `_v232_unit_counter` (`random_scene_v230.py:17`) vẫn dùng XOR aliasing khi `scene_v240=False`; `mission_v288.py:66-68` không áp `exp(-eta * age)` khi `ds_aoi_eta > 0`.

---

### [Y4-B-13] Các Giới Hạn Thiết Kế Nghiên Cứu (`RESEARCH_DESIGN`): Global Oracle Team-Belief Trong `mission_v288.py` & Bỏ Qua Năng Lượng Gia Tốc Trên GPU
- **Severity**: `INFO / P0-Design` (Oracle) & `INFO / P2-Design` (Gia tốc)
- **Reachability**: `ACTIVE` (trên toàn bộ đường chạy V365/V387)
- **V387_Status**: `OPEN`
- **Prior_V386_ID**: `X4-B-11` & `X4-B-12`
- **Bug_Class**: `RESEARCH_DESIGN`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:64-75`
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:38-44`
  - `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:28, 56-82`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:97, 462-469`
- **Phân tích & Bằng chứng**:
  1. **Oracle Team-Belief (`mission_v288.py:64-75`)**: Dù V387 thêm `gcs_information_gain_v387` cho nhánh `novel` (Neighbor82), thành phần `mission` reward (`r1 + r2`, `omega1 = 30`, `omega2 = 10`) vẫn hợp nhất tức thời sổ cái tự thân 6 UAV không qua mạng 802.11 (theo giả thiết mạng kết nối hoàn hảo Zhang 2024 Eq. 16–17). Cần ghi rõ trong bài báo rằng `mission` là cận trên oracle của trinh sát còn `gcs_info_gain_v387` mới là tín hiệu đi qua kênh vô tuyến.
  2. **Bỏ qua năng lượng gia tốc trên GPU (`zhang_no_shield_v284.py:38-44` vs `rotary_energy.py:56-82`)**: Toàn bộ kernel GPU dùng Zeng Eq. (12) bay bằng ổn định (không có nghiêng lực đẩy $\kappa = \sqrt{1+(a/g)^2}$ và động năng $\Delta\text{KE}/(\eta_{\text{prop}}\Delta t)$), lệch **`+150.95 W`** khi tăng tốc `0→8 m/s` (`129.01 W` vs `279.95 W`) và **`+665.08 W`** khi `32→40 m/s` (`706.94 W` vs `1372.02 W`), kèm sai lệch khối lượng `uav_mass_kg = 2.0 kg` (`rotary_energy.py:28`) vs `m = 1.0 kg` (`mission_v80_shield.py:97`).

---

## 3. Bảng Tổng Hợp Kết Quả Kiểm Toán V387 — Domain Y4 (Agent B)

| Mã lỗi | Severity | Reachability | V387_Status | Prior_V386_ID | Bug_Class | Tóm tắt ngắn gọn |
|---|---|---|---|---|---|---|
| `Y4-B-01` | **P1** | ACTIVE | NEW | NEW | `CODE_BUG` | `active_uav_seconds` (`train_one_hop_power_v365.py:311`) & `powered_sample_v387:270` đếm khống UAV preflight-retired & thiếu `* dt_s` |
| `Y4-B-02` | **P1** | ACTIVE (V345) | NEW/OPEN | NEW | `CODE_BUG` | `train_joint_radio_v345.py:58-69, 189, 261` bỏ qua ledger V386, trộn TX chưa kẹp với RX đã kẹp, phạt trực tiếp IDLE & chia power cho UAV chết |
| `Y4-B-03` | **P2** | ACTIVE (N82) | NEW | NEW | `CODE_BUG` | `update_gcs_info_v387` (`gcs_information_gain_v387.py:26-49`) không kiểm tra `post_step_blocked`/`failed`, vẫn đột biến `gcs_min_u_v387` |
| `Y4-B-04` | **P1** | ACTIVE | OPEN | `X4-B-01` | `CODE_BUG` | Thiếu `battery_comp[e,u]=0.0` khi kẹp pin về 0 ở 3 kernel propulsion & `radio_listen_v345.py` |
| `Y4-B-05` | **P1** | ACTIVE | OPEN | `X4-B-02` | `CODE_BUG` | UAV cạn pin biến mất khỏi kiểm tra va chạm No-Shield (`zhang_no_shield_v284.py:99, 184`) |
| `Y4-B-06` | **P1** | ACTIVE/OPT-IN | OPEN | `X4-B-03` | `CODE_BUG` | `_extra_swept_penalty_v306` phạt kép & bậc hai $k(k-1)$; mặc định `swept_penalty_optin=False` hở tunneling |
| `Y4-B-07` | **P1** | ACTIVE | PARTIAL | `X4-B-04` | `CODE_BUG` | `dt_s - total_us*1e-6` trong `radio_energy_v383.py:40` & `funded_idle_baseline_v386:73` mâu thuẫn Mode-2; `reserve_j` thiếu biên overlap |
| `Y4-B-08` | **P1** | ACTIVE | OPEN | `X4-B-06` | `CODE_BUG` | `_obstacle3_v385` chỉ chạy khi `neighbor82_v377=True` (bỏ quên DSDV V365); vẫn thiếu `(hx, hy)` & 3D occlusion |
| `Y4-B-09` | **P2** | ACTIVE | OPEN | `X4-B-07` | `CODE_BUG` | 4 buffer V383/V384 (`mission_v80.py:156-160`) không được reset trong `_reset_with_device_mask` |
| `Y4-B-10` | **P2** | INACTIVE/OPT-IN | OPEN | `X4-B-08` | `CODE_BUG` | Moving PHY V330 vẫn đột biến snapshot PHY/HELLO sau overflow giữa tick & bỏ qua `fraction=1.0` |
| `Y4-B-11` | **P1** | INACTIVE/OPT-IN | OPEN | `X4-B-09` | `CODE_BUG` | `roof_diffraction_v250.py` dùng 2D thay vì 3D slant (+4.53 dB tại $45^\circ$, +9.05 dB tại $60^\circ$) & 0 dB trong tòa nhà |
| `Y4-B-12` | **P1/P2** | ACTIVE (DSDV) / LEGACY | PARTIAL | `X4-B-05, X4-B-10` | `CODE_BUG` | Discovery farming vẫn mở trên DSDV V365 & V345 (`once_per_cell=False`); legacy `_move_v79` thiếu `* dt_s`, `_v232` XOR alias |
| `Y4-B-13` | **INFO** | ACTIVE | OPEN | `X4-B-11, X4-B-12` | `RESEARCH_DESIGN` | Global oracle team-belief trong `mission_v288.py:64-75` & bỏ qua năng lượng gia tốc GPU (`+150.95 W` / `+665.08 W`) |

- **Tổng số phát hiện**: **13 mục** (`Y4-B-01` → `Y4-B-13`), gồm **12 `CODE_BUG`** (`P1`: **9**, `P2`: **3**; trong đó **3 lỗi MỚI phát hiện trên V387**: `Y4-B-01`, `Y4-B-02`, `Y4-B-03`, và **10 lỗi ACTIVE**) và **1 mục tổng hợp 2 điểm `RESEARCH_DESIGN`** (`Y4-B-13`).
