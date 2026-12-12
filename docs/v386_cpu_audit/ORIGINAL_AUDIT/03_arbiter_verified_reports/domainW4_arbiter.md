# BÁO CÁO TRỌNG TÀI ĐỘC LẬP V385 — DOMAIN W4
**(Mission Dynamics, Geometry, Sensing, Obstacles `_obstacle3_v385`, NFZ/No-Shield, Rotary & Radio Energy Conservation, Moving PHY)**

- **Phiên bản mã nguồn kiểm chứng (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v385/V385_FULL_SOURCE_ROOT_CAUSES_CPU_EVIDENCE_20261210/SOURCE`
- **Tài liệu tham chiếu:** `Enhancing_Multi-UAV_Reconnaissance_and_Search_Through_Double_Critic_DDPG_With_Belief_Probability_Maps.pdf` (Zhang et al., IEEE T-IV 2024) và `electronics-15-01875.pdf` (Xue et al., Electronics 2026, 15, 1875)
- **Nguồn đối chiếu:** `domainW4_agentA.md` (18 phát hiện: `W4-A-01`..`W4-A-18`) và `domainW4_agentB.md` (12 phát hiện: `W4-B-01`..`W4-B-12`)
- **Giao thức:** 2-Agent Consensus + 3rd-Agent Independent Code Verification trên toàn bộ mã nguồn V385

---

## BẢNG TỔNG HỢP KẾT QUẢ TRỌNG TÀI

| Hạng mục | Số lượng | Ghi chú |
|---|---:|---|
| Tổng số phát hiện từ Agent A | 18 | `W4-A-01` .. `W4-A-18` |
| Tổng số phát hiện từ Agent B | 12 | `W4-B-01` .. `W4-B-12` |
| **CONSENSUS_ACCEPTED** (Cả A & B, đã xác minh code V385) | **8** | `V385-W4-C01` .. `V385-W4-C08` |
| **ARBITER_CONFIRMED** (Đơn lẻ A hoặc B, đã xác minh code V385) | **11** | `V385-W4-C09` .. `V385-W4-C19` |
| **Tổng số lỗi duy nhất được xác nhận** | **19** | `V385-W4-C01` .. `V385-W4-C19` |
| **ARBITER_REJECTED (False Positive)** | **2** (+ 2 tiểu mục) | Toàn phần: `W4-A-09`, `W4-A-11`; Tiểu mục: `W4-B-12` (mass `2.0` vs `1.0`), `W4-A-04` (ACK trong `train_one_hop_power_v365`) |

### Phân bố 19 lỗi được xác nhận theo Mức độ, Reachability và V385_Status

| Mức độ (Severity) | Số lượng | Mã ID |
|---|---:|---|
| **CRITICAL** | 4 | `V385-W4-C01`, `V385-W4-C02`, `V385-W4-C03`, `V385-W4-C09` |
| **HIGH** | 9 | `V385-W4-C04`, `V385-W4-C05`, `V385-W4-C06`, `V385-W4-C07`, `V385-W4-C10`, `V385-W4-C11`, `V385-W4-C12`, `V385-W4-C13`, `V385-W4-C17` |
| **MEDIUM** | 3 | `V385-W4-C08`, `V385-W4-C14`, `V385-W4-C15` |
| **LOW** | 3 | `V385-W4-C16`, `V385-W4-C18`, `V385-W4-C19` |

| Reachability | Số lượng | Mã ID |
|---|---:|---|
| **ACTIVE_NEIGHBOR82** | 13 | `C01`, `C02`, `C03`, `C04`, `C05`, `C06`, `C09`, `C10`, `C11`, `C12`, `C13`, `C14`, `C15` |
| **SHARED_CORE** | 3 | `C07`, `C08`, `C16` |
| **LEGACY** | 3 | `C17`, `C18`, `C19` |

| V385_Status | Số lượng | Mã ID |
|---|---:|---|
| **NEW_REGRESSION** | 4 | `C10`, `C12`, `C14`, `C16` |
| **INCOMPLETE_V385_FIX** | 7 | `C01`, `C02`, `C04`, `C05`, `C07`, `C11`, `C17` |
| **OPEN_UNFIXED_FROM_V382** | 8 | `C03`, `C06`, `C08`, `C09`, `C13`, `C15`, `C18`, `C19` |
| **BRAND_NEW_BUG** | 0 | — |

### Ghi nhận các bản vá V383–V385 đã được Trọng tài xác minh đóng thành công
Trọng tài đã trực tiếp mở mã nguồn V385 xác nhận 11 điểm đã được vá đúng trong V383–V385: (1) Preflight hai pha `snapshot_preflight_v383` + `commit_retirement_v383` ghi `step_retired_writeoff_j` (`energy_preflight_v383.py:5-22`), (2) Hợp nhất trừ năng lượng radio `debit_actual_radio_v383` có kiểm tra `joules < 0.0 -> net.overflow[e] = 1` kết hợp `reject_mac_overflow_v248` (`mission_v80.py:304-311`), (3) Chặn phantom direct-ACK trên radio đã tắt (`event_queue_v383.py:249-250`), (4) Snapshot `battery_pre_motion_v384` cho bước cạn pin cuối cùng (`mission_v80.py:150,324,352,384,391`), (5) Chặn cảm biến ngoài biên AoI (`mission_v79_kernels.py:254-255`), (6) Đếm va chạm nhị phân theo từng UAV trong `_zhang_penalty_v284` nhờ `break` (`zhang_no_shield_v284.py:98-106`), (7) Xóa bộ tích lũy và neo ngân sách sự kiện Moving PHY V330 (`mission_v80.py:176,205-206`), (8) Hợp nhất khoảng bận CCA cho RX Mode-2 (`source_overlap_v383.py:96-102`), (9) Công thức giải tích tầm phanh không cắt 4 bước (`mission_v96_backup.py:61-63`), (10) Kiểm tra biên blackout Manhattan (`phy_v67.py:134-135`), (11) Xóa chọn lọc `zhang_violations` khi reset (`diagnostic_reset_v383.py:5-7`, `mission_v79.py:251-253`).

---

## PHẦN 1: CÁC LỖI ĐỒNG THUẬN (`CONSENSUS_ACCEPTED`)

### [V385-W4-C01] Cộng dồn `total_us` (Mode-2 ACK sidecar chồng lấp) mâu thuẫn hợp khoảng RX, cắt xén `listen_s`/`decoded_s` và làm thiếu cận dự trữ `steady_full_step_reserve_j`
- **Mức độ:** CRITICAL
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W4-A-01`, `W4-B-08`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** INCOMPLETE_V385_FIX
- **Prior_V382_ID:** V382-V4-C17
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:3-4,25-45`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:67,87,96-102`
  - `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:45-53`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:155-160`
- **Bằng chứng code trong V385:**
  - `radio_energy_v383.py:3-4,38-45`:
    ```python
    # Mode-2 source ACK sidecars may overlap a main TX, as in pinned UavNetSim.
    # Their airtime is additive; this kernel does not impose a new duplex model.
    listen_s = wp.max(0.0, dt_s - float(total_us) * 1.e-6)
    decoded_s = wp.min(listen_s, wp.max(0.0, float(net.rx_decoded_airtime_us[e, u]) * 1.e-6))
    listen_j = idle_w * listen_s + (rx_w - idle_w) * decoded_s
    ```
  - `source_overlap_v383.py:67,87,96-102`: tích lũy `rx_decoded_airtime_us` theo thời gian thực hợp nhất (`not rx_txing`), nghĩa là chỉ tắt RX trong hợp (union) các khoảng phát thực tế `T_tx_union <= dt_s`.
  - `rotary_energy.py:45-53`:
    ```python
    return dt_s * (p_blade_max + cfg.pi_w + p_parasite_max + cfg.avionics_w + rf_pa_dc_power_w(tx_power_w))
    ```
- **Nguyên nhân gốc (Root Cause):** `tx_airtime` (`total_us`) cộng dồn thời lượng phát chính + tối đa 8 ACK sidecar chồng lấp (additive sum $\sum t_{\text{tx},k}$), trong khi `rx_decoded_airtime_us` và thời gian nghe thực tế được định nghĩa theo hợp thời gian thực $T_{\text{tx,union}} = |\bigcup_k I_k|$. Việc trừ `total_us` từ `dt_s` vi phạm bảo toàn phân hoạch thời gian $T_{\text{tx,union}} + T_{\text{listen}} = \Delta t$. Đồng thời, `steady_full_step_reserve_j` chỉ dự phòng tối đa `1.0 * dt_s` phát đơn công ở `tx_power_w` mà không tính phần ACK chồng lấp, chênh lệch `ack_power_w_v373 > tx_power_w`, hay năng lượng RX/IDLE.
- **Tác động định lượng / Phản ví dụ:** Nếu trong 1 tick ($\Delta t = 1\text{ s}$) một UAV phát khung chính $0.6\text{ s}$ đồng thời phát các sidecar ACK chồng lấp tổng cộng $0.5\text{ s}$ (hợp thời gian phát thực tế vẫn là $0.6\text{ s}$, còn $0.4\text{ s}$ nghe/nhận thực tế với `rx_decoded_airtime_us = 350_000 us`), thì `total_us = 1_100_000 us` $\Rightarrow$ `listen_s = max(0, 1.0 - 1.1) = 0.0 s` và `decoded_s = 0.0 s`, xóa sạch 100% năng lượng RX/IDLE thực tế. Mặt khác, ở `ack_power_w = 0.5 W` (`3.0 W` DC) với 2 sidecar chồng lấp, tổng năng lượng radio có thể vượt cận `steady_full_step_reserve_j`, làm UAV vẫn vượt qua preflight rồi bị cạn pin giữa bước.

---

### [V385-W4-C02] Hạch toán năng lượng radio không clamp đối nghịch pin bị clamp về `0.0` (`step_radio_energy_j` bị bỏ quên $\Rightarrow$ crash `propulsion_j < 0`) và `moving_network_endurance_v372` không trừ `step_retired_writeoff_j`
- **Mức độ:** CRITICAL
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W4-A-02`, `W4-B-03`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** INCOMPLETE_V385_FIX
- **Prior_V382_ID:** V382-V4-C17
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:152,304-308`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:44,49-53`
  - `scripts/gpu/train_one_hop_power_v365.py:281-316`
  - `scripts/gpu/moving_network_endurance_v372.py:82-93`
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:44`
- **Bằng chứng code trong V385:**
  - `radio_energy_v383.py:44,49`: `net.radio_listen_energy_j[e, u] = listen_j` (chưa clamp), còn `actual[e, u] = wp.min(battery[e, u], joules)` được ghi vào `w["step_radio_energy_j"]` tại `mission_v80.py:306` nhưng **không có bất kỳ file nào trong `research/` hay `scripts/` đọc `step_radio_energy_j`**.
  - `train_one_hop_power_v365.py:304-307`:
    ```python
    retired_j = float(world.buffers['step_retired_writeoff_j'].numpy().astype(np.float64).sum())
    propulsion_j = drain - retired_j - (hello_j + data_j + other_j + listen_j)
    if min(hello_j, data_j, other_j, listen_j, propulsion_j) < -1e-3:
        raise RuntimeError(f"V373 negative energy: ...")
    ```
  - `moving_network_endurance_v372.py:92`:
    ```python
    flight_energy += newdrain - (newhello + newdata + newother + newlisten)
    ```
    hoàn toàn không trừ `step_retired_writeoff_j`.
  - Ngoài ra, `zhang_no_shield_v284.py:44` gộp `15.0 W` avionics vào `E_fly` mà không tách riêng `E_sense`.
- **Nguyên nhân gốc (Root Cause):** V383 tạo buffer `step_radio_energy_j` để lưu năng lượng radio thực bị trừ sau clamp pin, nhưng cả hai script huấn luyện/đánh giá vẫn tái dựng `hello_j + data_j + other_j + listen_j` từ `tx_airtime` và `radio_listen_energy_j` chưa clamp rồi trừ vào `drain` đã clamp tại `0.0`. Riêng `moving_network_endurance_v372.py` còn bỏ sót hoàn toàn `step_retired_writeoff_j` mới của V383.
- **Tác động định lượng / Phản ví dụ:** Khi `energy_full_step_preflight=False` (hoặc khi năng lượng vượt cận dự trữ ở `V385-W4-C01`), một UAV còn `battery_pre = 0.05 J` nhưng tiêu thụ radio `joules = 0.25 J` sẽ có `drain = 0.05 J`, khiến `propulsion_j = 0.05 - 0.25 = -0.20 J < -1e-3` và **crash toàn bộ tiến trình huấn luyện** bằng `RuntimeError` tại dòng 307. Trong `moving_network_endurance_v372.py`, khi 6 UAV nghỉ hưu ở preflight với mức dự trữ $\sim 725\text{ J/UAV}$, khoảng $\sim 4{,}350\text{ J}$ pin bị xóa sổ bị hạch toán sai thành `flight_energy`.

---

### [V385-W4-C03] Bẫy farm thưởng khám phá vô hạn (`above[e,c]` bị unlatch) và thiếu hệ số chia `/256.0` UQ8.8 khi `static_raw_count == 0` trong `mission_v288.py`
- **Mức độ:** CRITICAL
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W4-A-03`, `W4-B-02`, tiểu mục UQ8.8 của `W4-B-12`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V4-C03, V382-V4-C12
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:64-81`
  - `scripts/gpu/radio_listen_world_v345.py:72,79`
- **Bằng chứng code trong V385:**
  ```python
  # mission_v288.py:64-81
  for u in range(N_UAV):
      if net.ledger_gen[e,u,u,c] >= 0:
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
- **Nguyên nhân gốc (Root Cause):** (1) Dòng 81 gán lại `above[e,c] = 0` mỗi khi xác suất tin tưởng $m(T) = \text{ds}[0]$ rớt xuống dưới ngưỡng `threshold` (ví dụ do 1 lần đo âm tính giả $1 - P_d = 0.1$ hoặc xung đột DS), biến cờ chốt một lần (one-shot discovery latch theo Zhang 2024 Eq. 28) thành bộ kích hoạt cạnh lên lặp vô hạn. (2) Dòng 66–67 ép kiểu trực tiếp `ledger_pos`/`ledger_neg` sang `float` mà không chia `/256.0` và không áp dụng suy giảm AoI khi `static_raw_count == 0` (trái ngược `_reward_v79`).
- **Tác động định lượng / Phản ví dụ:** Một UAV lơ lửng trên 1 ô mục tiêu có thể liên tục dao động qua ngưỡng xác nhận (ví dụ khi $P_d=0.9, P_f=0.1$) và thu hoạch `+10.0` điểm thưởng khám phá nhiều lần trên cùng một mục tiêu duy nhất, bóp méo hoàn toàn chính sách MARL. Khi `static_raw_count == 0`, bằng chứng DS bị phóng đại $256\times$, khiến ngay lần quan sát đầu tiên đã bão hòa niềm tin $m(T) \to 1$.

---

### [V385-W4-C04] Bản vá `_obstacle3_v385` chưa hoàn chỉnh: trộn khoảng cách biên với vector tâm mà thiếu `(hx, hy)`, chỉ bật cho `neighbor82_v377`, sentinel `(1,1,1)` gây gián đoạn và bỏ qua chiều cao 3D
- **Mức độ:** HIGH
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W4-A-05`, `W4-B-07`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** INCOMPLETE_V385_FIX
- **Prior_V382_ID:** V382-V4-C10
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:82-162`
- **Bằng chứng code trong V385:**
  ```python
  # zhang_obstacle3_v332.py:98-100, 115-134, 157-161
  output[e,u,3*k]=1.0; output[e,u,3*k+1]=1.0; output[e,u,3*k+2]=1.0
  ...
  nearest_x=wp.clamp(x,cx-hx,cx+hx); nearest_y=wp.clamp(y,cy-hy,cy+hy)
  edge2=(x-nearest_x)**2 + (y-nearest_y)**2
  if edge2<=radius2:
      dx=x-cx; dy=y-cy
  ...
  output[e,u,3*k]=wp.sqrt(best_edge2)/map_size
  output[e,u,3*k+1]=best_x/map_size
  output[e,u,3*k+2]=best_y/map_size
  ...
  kernel = _obstacle3_v385 if getattr(p,'neighbor82_v377',False) else _obstacle3_v332
  world._launch(kernel,(world.envs,6),[ ..., 1000.0 ])
  ```
- **Nguyên nhân gốc (Root Cause):** `_obstacle3_v385` đã sửa được lọc theo cạnh (`edge2 <= radius2`) và bỏ zero-padding, nhưng: (1) xuất khoảng cách tới cạnh (`sqrt(edge2)/1000`) ghép với vector tới **tâm** `(x-cx, y-cy)/1000` mà không cung cấp `(hx, hy)` hay hướng tới điểm biên gần nhất `(edx, edy)`, khiến actor không thể suy ra hình học hay hướng thoát khi đang ở trong tòa nhà (`edge2 == 0` ở mọi điểm nội thất, không có signed distance âm); (2) sentinel `(1, 1, 1)` tạo bước nhảy gián đoạn lớn từ `radius/1000` (0.05–0.10) lên `1.0` tại rìa FoV; (3) gắn cứng `map_size = 1000.0` và bỏ qua độ cao 3D; (4) dòng 157 chỉ kích hoạt `_obstacle3_v385` khi `neighbor82_v377=True`, để nhánh DSDV V365 tiếp tục dùng `_obstacle3_v332` cũ (vẫn bị lỗi zero-padding aliasing và lọc theo tâm).
- **Tác động định lượng / Phản ví dụ:** Hai tòa nhà có cùng tâm `(cx, cy)` nhưng kích thước khác nhau `(hx=20, hy=60)` vs `(hx=60, hy=20)` cho ra bộ 3 quan sát giống hệt nhau tại mọi điểm bên trong vùng giao nhau (`(0.0, dx/1000, dy/1000)`), khiến mạng Actor mù hướng thoát ngắn nhất. Trên nhánh DSDV V365 (`neighbor82_v377=False`), lỗi zero-padding và cắt bỏ tòa nhà dài khi tâm nằm ngoài `fov_radius_m` vẫn tồn tại nguyên vẹn.

---

### [V385-W4-C05] UAV đã cạn pin (`battery <= 0`) bị bỏ qua khỏi kiểm tra va chạm, `_zhang_penalty_v284` thiếu kiểm tra `failed[e]`, và bước bay cuối miễn phí khi tắt preflight
- **Mức độ:** HIGH
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W4-A-07`, `W4-B-05`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** INCOMPLETE_V385_FIX
- **Prior_V382_ID:** V382-V4-C08
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:48,66,73,98-106,146,184`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:383-387`
- **Bằng chứng code trong V385:**
  ```python
  # zhang_no_shield_v284.py:66, 98-100, 184
  if blocked[e]!=wp.uint8(0):
      return  # Không kiểm tra failed[e] != 0
  ...
  for j in range(6):
      if j==i or battery[e,j]<=0.0:
          continue
  ```
- **Nguyên nhân gốc (Root Cause):** V384 chỉ sửa bước cuối cùng bằng `battery_pre_motion_v384`, nhưng ở mọi tick sau đó khi UAV `j` đã có `battery[e, j] == 0.0`, cả `_zhang_penalty_v284:99` và `_extra_swept_penalty_v306:184` đều bỏ qua UAV `j` như thể nó biến mất khỏi không gian 3D. Ngoài ra, `_zhang_penalty_v284:66` không kiểm tra `failed[e] != 0` (khác `_move_nominal_force_v284:16` và `mission_v288.py:60`), và khi `energy_full_step_preflight=False`, dòng 48 (`wp.max(0.0, t_k)`) vẫn cho UAV chỉ còn `1 J` thực hiện trọn vẹn 1 bước bay tốn `~700 J`.
- **Tác động định lượng / Phản ví dụ:** UAV `i` còn pin có thể bay xuyên trực tiếp qua vị trí xác UAV `j` đã cạn pin (`dist = 0.0 m < safe_distance`) mà nhận `0` phạt va chạm (`-30.0` bị bỏ sót). Nếu `energy_full_step_preflight=False`, mỗi UAV có thể nhận tối đa `~700 J` năng lượng đẩy "miễn phí" ở tick cạn pin cuối cùng.

---

### [V385-W4-C06] Mặc định `swept_penalty_optin=False` bỏ lọt xuyên vật cản/va chạm đối đầu; bật opt-in lại gây phạt kép và tăng bậc hai `extra_pair += 2`
- **Mức độ:** HIGH
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W4-A-08`, `W4-B-06`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V4-C06, V382-V4-C07
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:23,388-396`
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:183-210`
- **Bằng chứng code trong V385:**
  ```python
  # mission_v80.py:23
  swept_penalty_optin: bool = False
  # zhang_no_shield_v284.py:183-201
  for j in range(i+1,6):
      if battery[e,j] <= 0.0: continue
      ...
      if mdx*mdx+mdy*mdy < safe_distance*safe_distance:
          extra_pair += 2
  ```
- **Nguyên nhân gốc (Root Cause):** (1) Với `v_max = 40 m/s` và `dt_s = 1.0 s`, mỗi bước UAV di chuyển tới `40 m`, nên kiểm tra điểm cuối (endpoint-only) mặc định bỏ lọt hoàn toàn các quỹ đạo cắt góc tòa nhà hoặc hai UAV bay xuyên đối đầu qua nhau. (2) Khi bật `swept_penalty_optin=True`, trong khi `_zhang_penalty_v284:106` đã thêm `break` để khớp chỉ báo nhị phân theo từng UAV (Zhang Eq. 31), thì `_extra_swept_penalty_v306:201` vẫn cộng `extra_pair += 2` cho mỗi cặp `(i, j)` mà không khử trùng theo UAV (và không kiểm tra xem UAV `i` hay `j` đã bị phạt va chạm điểm cuối với UAV thứ ba `m` hay chưa).
- **Tác động định lượng / Phản ví dụ:** Khi tắt opt-in, hai UAV cách nhau `30 m` bay ngược chiều với vận tốc `40 m/s` sẽ đi xuyên tâm nhau (`d_min = 0 m`) và kết thúc cách nhau `50 m > safe_distance`, nhận `0` phạt. Khi bật opt-in, một cụm 3 UAV bay cắt nhau tại giữa bước tạo 3 cặp `(0,1), (0,2), (1,2)` $\Rightarrow$ `extra_pair = 6` (phạt `-180.0`) thay vì tối đa 3 UAV (`-90.0`), tăng bậc hai $k(k-1)$ thay vì tuyến tính $k$.

---

### [V385-W4-C07] Moving PHY V330 (`_network_moving_phy_v330`) dừng ở `fraction=0.99`, tiếp tục biến đổi trạng thái PHY/HELLO sau overflow giữa tick, bỏ qua `_update_phy` và áp dụng `s.gain` lúc giải mã cho tích phân phơi nhiễm
- **Mức độ:** HIGH
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W4-A-13`, `W4-B-10`)
- **Reachability:** SHARED_CORE
- **V385_Status:** INCOMPLETE_V385_FIX
- **Prior_V382_ID:** V382-V4-C04
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:176-207,341-345`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_motion_v330.py:13-31,56-89`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:146-148`
- **Bằng chứng code trong V385:**
  - `mission_v80.py:177-182,341-342`:
    ```python
    for slice_index in range(100):
        self._launch(predict_rf_pose_v330, ..., float(slice_index / 100.0), ...)
        ...
        n.step(duration_us=10_000, ..., failed=w["step_blocked"], ...)
    ...
    if not p.source_dynamic_phy_v330:
        self._update_phy(w["post_step_blocked"])
    ```
  - `source_overlap_v383.py:146-148`:
    ```python
    for other in range(n):
        gain=1.0 if other==rx else s.gain[e,other,rx]
        received+=s.rx_rf_exposure_v383[e,n+frame*n+other]*gain
    ```
- **Nguyên nhân gốc (Root Cause):** V383 đã sửa `clear_accumulators=(slice_index == 0)` và `event_budget_baseline`, nhưng: (1) vòng lặp `range(100)` chỉ chạy `fraction = 0.00..0.99`, không bao giờ cập nhật vị trí cuối bước `1.00`, đồng thời dòng 341 bỏ qua `self._update_phy`; (2) khi `n.step()` đặt `net.overflow[e] = 1` ở lát `k`, `w["step_blocked"]` chưa được cập nhật cho đến tận dòng 299 sau khi hết vòng lặp, nên các lát `k+1..99` vẫn gọi `predict_rf_pose_v330`, `apply_source_snapshot_policy_v330` và `capture_predicted_hello_v330`, làm bẩn `s.gain`, `_v330_last_*` và `hello_offer_pose`; (3) `_source_frame_sinr_v319:146-148` nhân toàn bộ tích phân phơi nhiễm `rx_rf_exposure_v383` với hệ số suy hao `s.gain` tại thời điểm kết thúc khung thay vì tích phân theo `gain(t)` biến thiên.
- **Tác động định lượng / Phản ví dụ:** Ở `v = 40 m/s`, vị trí RF cuối bước bị lệch `0.40 m` so với vị trí vật lý đã cam kết. Khi xảy ra MAC overflow tại lát `k=20`, 80 lát còn lại vẫn ghi đè `s.gain` và `hello_offer_pose` dù thế giới đã ở trạng thái lỗi.

---

### [V385-W4-C08] `roof_diffraction_v250.py` trả `0.0 dB` khi liên kết nằm trong tòa nhà và dùng khoảng cách 2D ngang thay cho khoảng cách nghiêng 3D (sai số `+4.53 dB` ở $45^\circ$)
- **Mức độ:** MEDIUM
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W4-A-15`, `W4-B-11`)
- **Reachability:** SHARED_CORE
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V4-C11
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py:30,44-49,54-63,90`
- **Bằng chứng code trong V385:**
  ```python
  # roof_diffraction_v250.py:30, 44-48 (Python) và 55-59 (Warp)
  dist=math.hypot(dx,dy)
  ...
  for t in (t0,t1):
      if 0.0<t<1.0:
          d1,d2=max(0.01,dist*t),max(0.01,dist*(1.0-t))
          v=(roof-z-t*dz)*math.sqrt(2.0*(d1+d2)/(WAVELENGTH_M*d1*d2))
  ```
- **Nguyên nhân gốc (Root Cause):** (1) Điều kiện `0.0 < t < 1.0` (và `if t <= 0.0 or t >= 1.0: return 0.0` ở dòng 55) loại bỏ cả hai đầu mút `t0, t1` khi đoạn thẳng nối TX–RX nằm hoàn toàn bên trong hình chiếu 2D của tòa nhà (`t0 <= 0` và `t1 >= 1`), trả về suy hao nhiễu xạ `0.0 dB` (tương đương LOS tự do!). (2) Công thức tham số Fresnel $\nu$ dùng `dist = hypot(dx, dy)` thay cho khoảng cách nghiêng 3D $\sqrt{dx^2+dy^2+dz^2}$, làm lệch hệ số $\nu$ theo tỷ lệ $\sqrt{\sec\theta}$.
- **Tác động định lượng / Phản ví dụ:** Trong chế độ không shield, UAV bay vào trong tòa nhà nhận `0.0 dB` suy hao mái thay vì bị chắn hoàn toàn. Với liên kết UAV–GCS ở góc ngẩng $\theta = 45^\circ$ (hoặc $60^\circ$), sai số ITU-R P.526 knife-edge đạt $+4.53\text{ dB}$ (hoặc $+9.05\text{ dB}$).

---

## PHẦN 2: CÁC LỖI ĐƠN LẺ ĐƯỢC TRỌNG TÀI XÁC MINH ĐỘC LẬP (`ARBITER_CONFIRMED`)

### [V385-W4-C09] Rò rỉ Oracle niềm tin toàn đội trong `mission_v288.py` (kích hoạt trực tiếp bởi `radio_listen_world_v345.py`)
- **Mức độ:** CRITICAL
- **Trạng thái xác minh:** ARBITER_CONFIRMED (`W4-B-01`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V4-C16
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:64-74`
  - `scripts/gpu/radio_listen_world_v345.py:72,79`
- **Bằng chứng code trong V385:**
  ```python
  # mission_v288.py:64-74
  for u in range(N_UAV):
      if net.ledger_gen[e,u,u,c] >= 0:
          plus=float(net.ledger_pos[e,u,u,c])
          minus=float(net.ledger_neg[e,u,u,c])
          if zhang_max != 0:
              p=wp.max(p,plus); n=wp.max(n,minus)
          else:
              p+=plus; n+=minus
  ds=_ds_v79(p,n,logmf,logme)
  ```
- **Nguyên nhân gốc (Root Cause):** Hàm thưởng nhận thức và khám phá `_compute_zhang_reward_v288` đọc trực tiếp sổ cái cục bộ riêng của cả 6 UAV (`net.ledger_pos[e,u,u,c]`) để hợp nhất toàn cục tức thời mà không đi qua mạng không dây CSMA/CA, không chịu trễ truyền thông, mất gói hay vùng tối RF, và không kiểm tra trạng thái hợp nhất tại GCS (`u=6`).
- **Tác động định lượng / Phản ví dụ:** Ngay cả khi toàn bộ đội UAV tắt phát (`destination = 0` / im lặng 100%, `GCS PDR = 0%`), đội vẫn nhận đủ 100% thưởng nhận thức (`omega1`) và thưởng khám phá (`omega2 = 10.0`) cho mọi mục tiêu được bất kỳ UAV nào nhìn thấy cục bộ — phá vỡ bài toán tối ưu liên kết truyền thông–trinh sát.

---

### [V385-W4-C10] Miễn trừ `idle_baseline` của V385 dùng mặt nạ `active` trước preflight $\Rightarrow$ tạo thưởng ảo `+2.0` khi UAV nghỉ hưu ở preflight
- **Mức độ:** HIGH
- **Trạng thái xác minh:** ARBITER_CONFIRMED (`W4-A-04` — phần chính về `idle_baseline`; phần phụ về ACK trong `train_one_hop_power_v365` bị bác bỏ ở Mục Bác bỏ)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** NEW_REGRESSION
- **Prior_V382_ID:** NONE
- **Vị trí (File:Line trong V385):**
  - `scripts/gpu/train_one_hop_power_v365.py:260,354-361`
  - `scripts/gpu/train_joint_radio_v345.py:66,77-86`
- **Bằng chứng code trong V385:**
  ```python
  # train_one_hop_power_v365.py:260, 356-361
  active = obs[..., 9].detach().cpu() > .5  # chụp TRƯỚC world.step_radio_power(...)
  ...
  idle_baseline = active.to(torch.float32).sum(-1) * float(idle_power_w * world.params.dt_s)
  ...
  reward = _reward_from_novel_gcs_evidence_v362(..., joules, tries, ..., radio_idle_baseline_j=idle_baseline)
  # train_joint_radio_v345.py:85-86
  avoidable_energy = torch.clamp(radio_energy - idle, min=0.)
  shaping = 2.*novel_entries + .2*peer_novel_entries - 10.*avoidable_energy - .02*tries
  ```
- **Nguyên nhân gốc (Root Cause):** `active` được lấy từ quan sát trước bước (`obs[..., 9] > 0.5`). Khi `energy_full_step_preflight=True`, một UAV có `0 < battery < full_step_reserve_j` bị tắt radio trước MAC (`mute_unfunded_v252`) và nghỉ hưu (`commit_retirement_v383`), nên năng lượng radio thực tế của nó trong bước đó bằng `0.0 J`. Tuy nhiên `idle_baseline` vẫn cộng thêm `idle_power_w * dt_s` cho UAV đã nghỉ hưu đó vào tổng toàn thế giới (`sum(-1)`). Vì phép trừ `radio_energy - idle` thực hiện ở cấp thế giới thay vì theo từng UAV, khoản `idle` ảo này trực tiếp bù trừ vào năng lượng phát TX/RX của các UAV còn sống khác. (Ngoài ra, `_frame_radio_energy_j_per_world:66` gắn cứng hệ số `1.0 W` baseline cho `tx_airtime`, chỉ đúng khi `tx_power_w == 0.1 W`.)
- **Tác động định lượng / Phản ví dụ:** Với `idle_power_w = 0.2 W`, `dt_s = 1.0 s`, mỗi UAV nghỉ hưu tại preflight tạo ra `0.2 J` miễn trừ ảo, xóa bỏ tới `10.0 * 0.2 = +2.0` điểm phạt năng lượng phát của đồng đội trong cùng tick (tương đương thưởng của 1 mục tiêu/bằng chứng GCS mới).

---

### [V385-W4-C11] Thiếu xóa biến bù Kahan `battery_comp[e, u] = 0.0` khi pin chạm `0.0` trong cả 3 kernel lực đẩy và `radio_listen_v345.py`
- **Mức độ:** HIGH
- **Trạng thái xác minh:** ARBITER_CONFIRMED (`W4-B-04`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** INCOMPLETE_V385_FIX
- **Prior_V382_ID:** V382-V4-C02
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:45-50`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:470-475`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:229-234`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_listen_v345.py:29-34`
- **Bằng chứng code trong V385:**
  ```python
  # zhang_no_shield_v284.py:45-50 (tương tự ở mission_v80_shield.py:470-475 và mission_v79_kernels.py:229-234)
  y_k = -step_j - battery_comp[e, u]
  t_k = battery[e, u] + y_k
  battery_comp[e, u] = (t_k - battery[e, u]) - y_k
  battery[e, u] = wp.max(0.0, t_k)
  if battery[e, u] <= 0.0:
      net.radio_alive[e, u] = wp.uint8(0)  # THIẾU: battery_comp[e, u] = 0.0
  ```
- **Nguyên nhân gốc (Root Cause):** Các kernel radio mới (`radio_energy_v383.py:55`, `hello_power_v337.py:35`, `data_power_v343.py:29`, `ack_power_v373.py:40`) đều đặt `comp[e, u] = 0.0` khi `battery[e, u] <= 0.0`, nhưng cả 3 kernel lực đẩy và `radio_listen_v345.py:33-34` bị bỏ sót, để lại sai số làm tròn Kahan cũ trong `battery_comp[e, u]` sau khi `battery` đã bị cắt cụt phi tuyến về `0.0`.
- **Tác động định lượng / Phản ví dụ:** Trạng thái bộ tích lũy Kahan bị mất nhất quán ngay sau bước cạn pin; mọi phép nạp/cập nhật hoặc kiểm tra bất biến `battery == 0 => battery_comp == 0` trên trạng thái UAV chết sẽ thất bại.

---

### [V385-W4-C12] Kế toán bận RX đa kênh Mode-2 dùng `wp.max(p_ch1, p_ch6, p_ch11)` (ngầm giả định 3 bộ thu song song, phóng đại tới 3×) và caveat lỗi thời trong `train_joint_radio_v345.py:273`
- **Mức độ:** HIGH
- **Trạng thái xác minh:** ARBITER_CONFIRMED (`W4-A-06`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** NEW_REGRESSION
- **Prior_V382_ID:** NONE
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:96-102`
  - `scripts/gpu/train_joint_radio_v345.py:273`
- **Bằng chứng code trong V385:**
  ```python
  # source_overlap_v383.py:96-102
  if dims.radio_listen_energy != 0 and not rx_txing:
      busy_rf_w = (p_ch1 + p_ch6 + p_ch11 if dims.source_multichannel == 0
                   else wp.max(p_ch1, wp.max(p_ch6, p_ch11)))
      if busy_rf_w >= cca_th:
          s.rx_decoded_airtime_us[e, rx] += dt
  ```
  - `train_joint_radio_v345.py:273`: vẫn ghi `'caveat': 'RX time counts only successfully decoded PHY frames; failed receives/CCA are charged idle...'`.
- **Nguyên nhân gốc (Root Cause):** Khi bật đa kênh (`source_multichannel != 0`), một UAV có 1 bộ thu phát đơn chỉ có thể lắng nghe kênh nó đang điều hưởng (hoặc kênh nhận tương ứng), không thể đồng thời kích hoạt CCA-busy trên cả 3 kênh trực giao 1, 6, 11. Phép `wp.max(p_ch1, wp.max(p_ch6, p_ch11))` tính bận RX hễ *bất kỳ* kênh nào trong 3 kênh vượt `cca_th`. Ngoài ra, chuỗi metadata `caveat` trong `train_joint_radio_v345.py:273` chưa được cập nhật sau thay đổi ngữ nghĩa V384.
- **Tác động định lượng / Phản ví dụ:** Trong kịch bản đa kênh với lưu lượng phân bổ đều trên 3 kênh 1, 6, 11, mỗi UAV bị tính năng lượng RX-busy cho lưu lượng trên cả 2 kênh mà nó không hề điều hưởng, làm tăng giả tạo thời gian `rx_decoded_airtime_us` lên tối đa $3\times$.

---

### [V385-W4-C13] `enable_accel_energy: false` trên toàn bộ YAML và các kernel lực đẩy GPU bỏ qua năng lượng gia tốc/nghiêng lực đẩy (đánh giá thấp `+94.1%` khi tăng tốc `32 -> 40 m/s`)
- **Mức độ:** HIGH
- **Trạng thái xác minh:** ARBITER_CONFIRMED (`W4-A-10`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V4-C22
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:38-44`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:462-469`
  - `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:56-81`
  - `research/zhang_xue/configs/production_uavnetsim_a2a_dsdv_v336_alt100_autofov.yaml:51`
- **Bằng chứng code trong V385:**
  - Cả `_move_nominal_force_v284:38-44` và `_move_one_v80:462-469` đều chỉ tính công suất bay ngang ổn định Zeng (2019) Eq. (12) theo `v = hypot(vx, vy)`, hoàn toàn không có số hạng nghiêng lực đẩy $\kappa = \sqrt{1 + (a/g)^2}$ và biến thiên động năng $\Delta KE / (\eta_{\text{prop}}\Delta t)$ đã được cài đặt sẵn trên CPU tại `rotary_energy.py:56-81`. Mọi file cấu hình YAML sản xuất đều để `enable_accel_energy: false`.
- **Nguyên nhân gốc (Root Cause):** Các kernel GPU chưa tích hợp `zeng_propulsion_power_with_accel_w`, và kịch bản chuẩn để `enable_accel_energy: false` dù tốc độ cực đại đã nâng lên `40 m/s` với gia tốc `a_max = 8 m/s²`.
- **Tác động định lượng / Phản ví dụ:** Tại bước tăng tốc `32 -> 40 m/s` (`a = 8 m/s²`, `dt = 1 s`, `m = 2.0 kg`, `eta_prop = 0.70`), công suất ổn định trong kernel GPU chỉ là `706.94 W`, trong khi công suất có gia tốc (`zeng_propulsion_power_with_accel_w`) đạt `1372.02 W` — đánh giá thấp tới **+94.1%** năng lượng đẩy thực tế, cho phép chính sách RL tăng/giảm tốc liên tục gần như miễn phí.

---

### [V385-W4-C14] Bốn buffer mới của V383/V384 (`battery_pre_motion_v384`, `step_radio_energy_j`, `preflight_retire_v383`, `step_retired_writeoff_j`) không được xóa trong `_reset_with_device_mask`
- **Mức độ:** MEDIUM
- **Trạng thái xác minh:** ARBITER_CONFIRMED (`W4-B-09`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** NEW_REGRESSION
- **Prior_V382_ID:** NONE
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:150-154`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:241-254`
- **Bằng chứng code trong V385:**
  - `mission_v80.py:150-154` khởi tạo 4 buffer mới trên thiết bị: `battery_pre_motion_v384`, `step_radio_energy_j`, `preflight_retire_v383`, `step_retired_writeoff_j`.
  - `mission_v79.py:251-253` chỉ gọi `clear_violations_v383` cho `zhang_violations`, không xóa bất kỳ buffer nào trong 4 buffer trên khi reset chọn lọc.
- **Nguyên nhân gốc (Root Cause):** Khi bổ sung cơ chế preflight hai pha (V383) và snapshot cuối bước (V384) trong `mission_v80.py`, lập trình viên quên bổ sung thao tác xóa chọn lọc theo `done_wp` vào `_reset_with_device_mask`.
- **Tác động định lượng / Phản ví dụ:** Sau khi 1 world reset chọn lọc, các giá trị cũ từ tập trước (ví dụ `step_retired_writeoff_j = 720.0 J` hoặc `preflight_retire_v383 = 1`) vẫn tồn tại trong buffer cho tới khi bước tiếp theo ghi đè; nếu bước đầu của tập mới bị chặn sớm (`step_blocked == 1`, ví dụ do đầu vào không hợp lệ), các bộ giám sát đọc `step_retired_writeoff_j` hoặc `step_radio_energy_j` sẽ ghi nhận nhầm dữ liệu từ tập cũ.

---

### [V385-W4-C15] `_zhang_penalty_v284` kiểm tra tòa nhà 2D cao vô hạn (bỏ qua độ cao `z` của UAV) và gắn cứng biên AoI `[0, 1000]`
- **Mức độ:** MEDIUM
- **Trạng thái xác minh:** ARBITER_CONFIRMED (`W4-A-12`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V4-C23
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:77,87-94`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:254`
- **Bằng chứng code trong V385:**
  ```python
  # zhang_no_shield_v284.py:77, 87-94
  if x<0.0 or x>1000.0 or y<0.0 or y>1000.0:
      outside+=1; flags=flags|1
  ...
  if fourth<0.0:
      if wp.abs(x-bx)<halfx and wp.abs(y-by)<-fourth:
          in_building=1
  ```
- **Nguyên nhân gốc (Root Cause):** Kiểm tra va chạm tòa nhà hoàn toàn là phép chiếu 2D `(x, y)`, không so sánh cao độ bay `pos[e, i, 2]` với chiều cao mái tòa nhà (`rect_building_height_m`, mặc định `75 m`). Đồng thời kích thước bản đồ `[0.0, 1000.0]` bị gắn cứng ở cả phạt ngoài biên lẫn chặn cảm biến.
- **Tác động định lượng / Phản ví dụ:** Trong cấu hình sản xuất `production_uavnetsim_a2a_dsdv_v336_alt100_autofov.yaml`, UAV bay ở cao độ `z = 100 m` (cao hơn mái nhà `75 m` tới `25 m`), nhưng vẫn bị phạt `-30.0` là "đâm vào tòa nhà" mỗi khi bay qua phía trên mái nhà.

---

### [V385-W4-C16] `debit_actual_radio_v383` trộn lẫn `pa_dc_w` cache lúc khởi tạo với `net.tx_power_current[e]` động trong phần bù ACK
- **Mức độ:** LOW
- **Trạng thái xác minh:** ARBITER_CONFIRMED (`W4-A-14`)
- **Reachability:** SHARED_CORE
- **V385_Status:** NEW_REGRESSION
- **Prior_V382_ID:** NONE
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:32-37`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:138`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:306`
- **Bằng chứng code trong V385:**
  ```python
  # radio_energy_v383.py:32, 37
  joules = pa_dc_w * float(total_us) * 1.e-6
  ...
  joules += (ack_tx_w_v383(dims, net.tx_power_current[e]) - net.tx_power_current[e]) * 5.e-6 * float(ack_us)
  ```
- **Nguyên nhân gốc (Root Cause):** `self.pa_dc_w = 0.5 + params.tx_power_w / 0.20` được tính một lần duy nhất trong `mission_v79.__init__:138`, còn `net.tx_power_current[e]` được nạp động mỗi lần gọi `n.step(tx_power_w=...)`. Trong luồng sản xuất chuẩn (khi `params.tx_power_w` không đổi sau khởi tạo), hai đại lượng trùng khớp nhau (`pa_dc_w == 0.5 + tx_power_current / 0.20`); tuy nhiên nếu `params.tx_power_w` bị thay đổi lúc chạy hoặc kernel được gọi trực tiếp với `pa_dc_w` không khớp `tx_power_current[e]`, phép bù ACK sẽ tính sai hoặc gây `joules < 0`.
- **Tác động định lượng / Phản ví dụ:** Nếu world khởi tạo ở `tx_power_w = 0.1 W` (`pa_dc_w = 1.0 W`) rồi đổi sang `tx_power_w = 0.5 W` với `ack_tx_power_w = 0.1 W`, thì mỗi giây ACK bị tính `1.0 + (0.1 - 0.5)*5 = -1.0 J < 0`, kích hoạt `net.overflow[e] = 1` giả.

---

### [V385-W4-C17] Các lỗi còn tồn đọng trong Safety Shield V79/V80/V96: gắn cứng `dt=1.0`, biên `[10, 990]`, thiếu `* dt_s` ở `_move_v79:228`, và `_move_v80_open` thoát sớm khi `phys_fail != 0` không hoàn tác radio debit hay đặt `vel = 0`
- **Mức độ:** HIGH
- **Trạng thái xác minh:** ARBITER_CONFIRMED (`W4-A-16`, tiểu mục `_move_v79:228` của `W4-B-12`)
- **Reachability:** LEGACY
- **V385_Status:** INCOMPLETE_V385_FIX
- **Prior_V382_ID:** V382-V4-C21
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:66-77,119-125,228`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:440-443`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v96_backup.py:103,169-170`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:304-339`
- **Bằng chứng code trong V385:**
  - `mission_v79_kernels.py:66-77`: `nx = x + vx` (gắn cứng `dt=1.0`), biên `[10.0, 990.0]`; dòng `228`: `step_j = (p_blade + p_ind + p_par + 15.0) + pa_dc_w * air_s` (thiếu `* dt_s`).
  - `mission_v80_shield.py:440-443`:
    ```python
    if phys_fail != 0:
        failed[e] = wp.uint8(1)
        intervention[e] = 0.0
        return
    ```
  - `mission_v96_backup.py:103,169-170`: gắn cứng biên `[10.001, 989.999]` / `[10.01, 989.99]`.
- **Nguyên nhân gốc (Root Cause):** Các kernel shield legacy V79/V80/V96 vẫn gắn cứng tham số hình học và bước thời gian. Nghiêm trọng hơn ở V80: từ V383, `debit_actual_radio_v383` chạy *trước* `_move_v80_open` (`mission_v80.py:304` vs `:332`), nên khi `_move_v80_open` gặp `phys_fail != 0` và `return` sớm tại dòng 443, pin đã bị trừ năng lượng radio mà không hoàn tác, còn `vel` giữ nguyên vận tốc cũ.
- **Tác động định lượng / Phản ví dụ:** Với `dt_s = 0.5 s` trong nhánh V79, năng lượng lực đẩy bị tính gấp đôi ($2\times$). Trong nhánh V80 shield, khi xảy ra `phys_fail`, world bị hủy chuyển động nhưng pin vẫn hụt năng lượng radio.

---

### [V385-W4-C18] Các kernel năng lượng legacy chưa sửa lỗi (`hello_power_v337`, `data_power_v343`, `ack_power_v373`, `mission_energy_v252`, `radio_listen_v345`) và lỗi XOR aliasing trong `_v232_unit_counter`
- **Mức độ:** LOW
- **Trạng thái xác minh:** ARBITER_CONFIRMED (`W4-A-17`, tiểu mục `random_scene_v230:17` của `W4-B-12`)
- **Reachability:** LEGACY
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V4-C01, V382-V4-C02, V382-V4-C05, V382-V4-C14
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/hello_power_v337.py:29-33`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/data_power_v343.py:23-27`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/ack_power_v373.py:34-38`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_energy_v252.py:25-33`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_listen_v345.py:21-34`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/random_scene_v230.py:17`
- **Bằng chứng code trong V385:**
  - `hello_power_v337.py:29-33`, `data_power_v343.py:23-27`, `ack_power_v373.py:34-38` vẫn giữ phép trừ `delta` âm có thể cộng ngược pin nếu gọi độc lập; `mission_energy_v252.py:25-33` xóa pin không ghi writeoff; `random_scene_v230.py:17` vẫn có `key = wp.uint32(seed_value) ^ world_episode ^ ...` (chỉ được sửa trong `_v240_unit_counter:24-35`).
- **Nguyên nhân gốc (Root Cause):** Các kernel thay thế V383 được viết ở file mới nhưng các kernel cũ vẫn giữ nguyên trong mã nguồn để tương thích kiểm thử cũ mà không đánh dấu deprecated hay chặn gọi sai ngữ cảnh.
- **Tác động định lượng / Phản ví dụ:** Không ảnh hưởng đường chạy V385 Neighbor82 mặc định, nhưng bất kỳ bài kiểm thử hoặc ablation legacy nào gọi lại các kernel này sẽ tái diễn đầy đủ các lỗi bảo toàn năng lượng và trùng lặp bản đồ ngẫu nhiên của V382.

---

### [V385-W4-C19] Mã bên thứ ba `UavNetSim/energy/energy_model.py` không bao giờ trừ năng lượng bay và `test()` crash `TypeError`
- **Mức độ:** LOW
- **Trạng thái xác minh:** ARBITER_CONFIRMED (`W4-A-18`)
- **Reachability:** LEGACY
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V4-C26
- **Vị trí (File:Line trong V385):**
  - `third_party/UavNetSim/energy/energy_model.py:52-60,62-75,82`
- **Bằng chứng code trong V385:**
  - Dòng `62-75`: `energy_monitor()` chỉ ngủ `0.1 s` rồi kiểm tra `self.my_drone.residual_energy <= config.ENERGY_THRESHOLD`, hoàn toàn không gọi `power_consumption()` hay trừ năng lượng bay khỏi `residual_energy`.
  - Dòng `60` vs `82`: `power_consumption(speed)` trả về 1 số thực `p`, nhưng `test()` tại dòng 82 giải nén 4 giá trị `temp_p, temp_blade, temp_induced, temp_para = self.power_consumption(speed)` $\Rightarrow$ chắc chắn văng `TypeError: cannot unpack non-iterable float object`.
- **Nguyên nhân gốc (Root Cause):** Khiếm khuyết gốc từ thư viện `UavNetSim` được đóng gói nguyên trạng trong `third_party/`.
- **Tác động định lượng / Phản ví dụ:** Không ảnh hưởng lõi GPU Warp `zhang_xue`, nhưng nếu chạy kiểm chứng năng lượng bay trực tiếp trên simulator tham chiếu `UavNetSim`, drone sẽ không bao giờ hao pin do chuyển động.

---

## CÁC PHÁT HIỆN BỊ BÁC BỎ (ARBITER_REJECTED)

1. **`W4-A-09` — Bác bỏ (`ARBITER_REJECTED — False Positive`):** *Agent A cho rằng phép tích phân Euler bán ẩn `p_{t+1} = p_t + v_{t+1} * dt` tại `mission_v80_shield.py:96-112` và `zhang_no_shield_v284.py:34-35` là lỗi P1 lệch tới `4.0 m`/bước so với động học gia tốc đều `p_t + v_t*dt + 0.5*a*dt^2`.*
   - **Bằng chứng bác bỏ trực tiếp từ Zhang et al. (IEEE T-IV 2024, trang 4, Eq. 1):** Bài báo gốc định nghĩa chính xác mô hình động học rời rạc của UAV $i$ là:
     $$v_{i,t+1} = \frac{\text{clip}(\|v_{i,t} + \frac{F_{i,t}}{m}\Delta t\|, v_{\min}, v_{\max})}{\|v_{i,t} + \frac{F_{i,t}}{m}\Delta t\|}\left(v_{i,t} + \frac{F_{i,t}}{m}\Delta t\right), \qquad u_{i,t+1} = u_{i,t} + v_{i,t+1}\Delta t$$
     Do đó, `pos = pos + v_new * dt_s` là **cài đặt khớp 100% với Eq. (1) của Zhang (2024)**; đổi sang `v_t*dt + 0.5*a*dt^2` trái lại sẽ làm sai lệch mô hình toán học của bài báo gốc.

2. **`W4-A-11` — Bác bỏ (`ARBITER_REJECTED — False Positive / Lựa chọn mô hình hóa rời rạc`):** *Agent A gán nhãn P1 cho việc cảm biến 3D (`mission_v79_kernels.py:273-300`, `sensing_v267.py:10-23`) chỉ bắn 1 tia tới tâm ô `(cell_x, cell_y, 0.0)`.*
   - **Bằng chứng bác bỏ:** Bản đồ trinh sát là lưới rời rạc $20\times 20$ ô ($50\text{ m}\times 50\text{ m}$), trong đó trạng thái mỗi ô được đại diện bởi tâm ô (khớp Zhang 2024 Eq. 2 — vốn thậm chí không mô hình hóa che khuất tòa nhà 3D). Kiểm tra tia LOS 3D tới tâm ô là xấp xỉ rời rạc hóa tiêu chuẩn của mô hình lưới, không phải lỗi lập trình hay vi phạm bài báo.

3. **Tiểu mục của `W4-B-12` (`uav_mass_kg = 2.0` tại `rotary_energy.py:28` mâu thuẫn `m = 1.0` tại `mission_v80_shield.py:97`) — Bác bỏ (`ARBITER_REJECTED — False Positive`):**
   - **Bằng chứng bác bỏ từ code V385:** Tại `mission_v80_shield.py:99-106`, `Fmax = m * a_max`, nên gia tốc cập nhật là `vx = vel[e,u,0] + ax * force_scale * a_max * dt_s` — khối lượng $m$ bị triệt tiêu hoàn toàn trong tỷ số $F/m = a_{\max}\cdot\text{action}$, do đó động học bất biến theo $m$. Giá trị `uav_mass_kg = 2.0` trong `rotary_energy.py:28` là khối lượng quadrotor của mô hình Zeng (2019) ($W = mg \approx 20\text{ N}$), không gây mâu thuẫn vật lý nào. *(Ba tiểu mục còn lại của `W4-B-12` đã được xác nhận và hợp nhất vào `V385-W4-C03`, `V385-W4-C17`, `V385-W4-C18`.)*

4. **Tiểu mục phụ của `W4-A-04` (`_frame_radio_energy_j_per_world` bỏ sót `ack_power_w_v373` trong hàm thưởng huấn luyện) — Bác bỏ một phần cho `train_one_hop_power_v365.py`:**
   - **Bằng chứng bác bỏ từ code V385:** `scripts/gpu/train_one_hop_power_v365.py:345-352` đã chủ động cộng bù `extra_j = torch.as_tensor((ack_us*1.e-6*((ack_power_w-.1)/.2)).sum(axis=1), ...)` vào `joules` ngay sau khi gọi `_frame_radio_energy_j_per_world(world)`. *(Phát hiện chính của `W4-A-04` về `idle_baseline` dùng mặt nạ `active` trước preflight vẫn được xác nhận là `V385-W4-C10`.)*
