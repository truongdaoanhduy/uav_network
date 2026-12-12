# BÁO CÁO TRỌNG TÀI ĐỘC LẬP V386 — DOMAIN X4
**(Mission Dynamics, Obstacles, NFZ/No-Shield, Energy Conservation & Moving PHY)**

- **Mã nguồn kiểm chứng V386 (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v386/V386_FULL_SOURCE_99_ISSUE_CPU_EVIDENCE_20261210/SOURCE`
- **Báo cáo đầu vào:** `domainX4_agentA.md` (19 mục: `X4-A-01`..`X4-A-19`) và `domainX4_agentB.md` (12 mục: `X4-B-01`..`X4-B-12`)
- **Giao thức:** 2-Agent Consensus + 3rd-Agent Independent Code Verification trên mã nguồn V386

---

## BẢNG TỔNG HỢP KẾT QUẢ TRỌNG TÀI V386 — DOMAIN X4

| Hạng mục | Số lượng | Chi tiết |
|---|---:|---|
| Tổng phát hiện từ Agent A | 19 | `X4-A-01` .. `X4-A-19` |
| Tổng phát hiện từ Agent B | 12 | `X4-B-01` .. `X4-B-12` |
| **CONSENSUS_ACCEPTED** | **9** | `X4-C01` .. `X4-C09` |
| **ARBITER_CONFIRMED** | **12** | `X4-C10` .. `X4-C21` |
| **Tổng số lỗi được chấp nhận** | **21** | `X4-C01` .. `X4-C21` |
| **ARBITER_REJECTED (False Positive / Non-Bug)** | **2** (+ 1 tiểu mục) | `X4-R01` (`X4-A-17`), `X4-R02` (`X4-A-19`), `X4-R03` (tiểu mục `m=1 vs 2 kg` của `X4-B-12`) |

### Phân bố 21 mục được chấp nhận (`X4-C01`..`X4-C21`)

| Tiêu chí | Phân loại | Số lượng | Danh sách ID |
|---|---|---:|---|
| **Mức độ nghiêm trọng** | `CRITICAL` | 1 | `X4-C21` |
| | `HIGH` | 10 | `X4-C01`, `X4-C02`, `X4-C03`, `X4-C04`, `X4-C05`, `X4-C06`, `X4-C07`, `X4-C10`, `X4-C15`, `X4-C18` |
| | `MEDIUM` | 7 | `X4-C08`, `X4-C09`, `X4-C11`, `X4-C12`, `X4-C13`, `X4-C14`, `X4-C19` |
| | `LOW` | 3 | `X4-C16`, `X4-C17`, `X4-C20` |
| **Bug_Class** | `CODE_BUG` | 19 | `X4-C01`..`X4-C04`, `X4-C06`..`X4-C20` |
| | `RESEARCH_DESIGN` | 2 | `X4-C05`, `X4-C21` |
| **Reachability** | `ACTIVE_NEIGHBOR82` | 13 | `X4-C01`, `X4-C02`, `X4-C03`, `X4-C05`, `X4-C06`, `X4-C07`, `X4-C10`, `X4-C11`, `X4-C12`, `X4-C14`, `X4-C18`, `X4-C19`, `X4-C21` |
| | `SHARED_CORE` | 4 | `X4-C04`, `X4-C08`, `X4-C09`, `X4-C13` |
| | `LEGACY` | 4 | `X4-C15`, `X4-C16`, `X4-C17`, `X4-C20` |
| **Trạng thái V386** | `NEW_IN_V386` | 3 | `X4-C01`, `X4-C10`, `X4-C11` |
| | `PARTIAL_FIX_V386` | 3 | `X4-C02`, `X4-C07`, `X4-C09` |
| | `UNFIXED_IN_V386` | 15 | `X4-C03`..`X4-C06`, `X4-C08`, `X4-C12`..`X4-C21` |

### Ghi nhận các bản vá V386 đã được Trọng tài xác minh đóng kín
1. **`one_hop_energy_ledger_v386.py` + `radio_energy_v383.py:52-54`:** Đã sửa lỗi `propulsion_j < 0` khi pin cạn giữa pha MAC (`W4-C02` phần cũ) bằng cách đọc `step_radio_energy_j` và chia tỷ lệ `radio_listen_energy_j = listen_j * (actual / joules)`, đồng thời tích hợp vào cả `train_one_hop_power_v365.py:282` và `moving_network_endurance_v372.py:78,86` (đã trừ `retired_j`).
2. **`mission_v288.py:56,66-68`:** Đã vá lỗi thiếu hệ số `/256.0` UQ8.8 khi `static_raw_count == 0`.
3. **`phy_v67.py:55-56,196-200`:** Đã vá tính thuận nghịch FP32 cho mô hình nhiễu xạ mái nhà (`obstacle_model_id == 3` canonical swap `i > j`) và đồng bộ biên Manhattan `_in_bo` trên NumPy.

---

## PHẦN 1: CÁC LỖI ĐỒNG THUẬN (`CONSENSUS_ACCEPTED`)

### [X4-C01] `funded_idle_baseline_v386` không nhân `funded_fraction` vào `idle_exposure`, miễn trừ sai 100% năng lượng RX decode gần lúc cạn pin
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** NEW_IN_V386
- **Mã V385 tương ứng:** W4-C10
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `scripts/gpu/one_hop_energy_ledger_v386.py:56-67`, `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:49-54`, `scripts/gpu/train_one_hop_power_v365.py:337-342`
- **Bằng chứng mã nguồn V386:** Trong `one_hop_energy_ledger_v386.py:62-65`: `listen=wp.to_torch(n['radio_listen_energy_j']).detach().cpu()[:,:6].float()`, `idle_exposure=float(idle_w)*torch.clamp(float(world.params.dt_s)-tx_us*1e-6,min=0.)`, `exempt=torch.where(funded,torch.minimum(listen,idle_exposure),torch.zeros_like(listen))`. Trong khi đó `radio_energy_v383.py:53-54` đã nhân `listen` với `funded_fraction = actual[e,u]/joules`.
- **Nguyên nhân gốc (Root Cause):** `listen` đã được chia tỷ lệ theo `funded_fraction` khi UAV cạn pin giữa pha MAC, nhưng `idle_exposure` vẫn tính ở mức danh định chưa nhân `funded_fraction`. Khi `funded_fraction < idle_j / listen_j`, phép `torch.minimum(listen, idle_exposure)` trả về toàn bộ `listen`, miễn trừ luôn cả phần năng lượng RX decode tích cực `(rx_w - idle_w) * decoded_s * funded_fraction`.
- **Tác động:** Làm phồng phần thưởng RL (`-10.0 * avoidable_energy` trong `_reward_from_novel_gcs_evidence_v362`) ở bước UAV cạn pin trong MAC (ví dụ `dt=1.0, idle_w=0.20, rx_w=0.25, tx_us=100_000, bat=0.15` miễn trừ lố `0.02455 J`, tương đương `+0.24545` điểm thưởng ảo).

### [X4-C02] Cộng dồn `total_us` (Mode-2 ACK sidecar chồng lấp) mâu thuẫn hợp khoảng RX trong `radio_energy_v383.py` & `funded_idle_baseline_v386`, và vượt trần `steady_full_step_reserve_j`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** PARTIAL_FIX_V386
- **Mã V385 tương ứng:** W4-C01
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:3-4,25-45`, `scripts/gpu/one_hop_energy_ledger_v386.py:63-65`, `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:45-53`
- **Bằng chứng mã nguồn V386:** `radio_energy_v383.py:40-44` tính `listen_s=wp.max(0.0,dt_s-float(total_us)*1.e-6)` và `decoded_s=wp.min(listen_s,...)`; `one_hop_energy_ledger_v386.py:64` sao chép công thức `dt_s - tx_us*1e-6`. Trong khi đó `rotary_energy.py:45-53` (`steady_full_step_reserve_j`) chỉ dự phòng tối đa `1.0 * dt_s * rf_pa_dc_power_w(tx_power_w)` mà không tính ACK sidecar chồng lấp hay `ack_power_w_v373 > tx_power_w`.
- **Nguyên nhân gốc (Root Cause):** Ở Mode-2, `tx_airtime` (`total_us`) cộng dồn tuyến tính thời lượng phát chính + các ACK sidecar chồng lấp (có thể vượt `dt_s`), vi phạm bảo toàn phân hoạch thời gian của bộ thu phát bán song công và không khớp thời gian hợp nhất `rx_decoded_airtime_us`.
- **Tác động:** Với `main_tx = 0.85 s` + ACK sidecar chồng lấp `0.25 s` (`total_us = 1.1 s > 1.0 s`), `listen_s` và `idle_exposure` bị ép về `0.0 s` dù thực tế vẫn còn `0.15 s` nghe, đồng thời tổng năng lượng radio vượt trần dự phòng `steady_full_step_reserve_j` (`3.30 J > 3.00 J`).

### [X4-C03] UAV đã cạn pin (`battery <= 0`) biến mất khỏi kiểm tra va chạm No-Shield, `_zhang_penalty_v284` thiếu kiểm tra `failed[e]`, và bước bay cuối miễn phí khi tắt preflight
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W4-C05
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:21-50,66,73,98-106,141,146,183-185`, `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:323-330,381-396`
- **Bằng chứng mã nguồn V386:** `zhang_no_shield_v284.py:99` và `184` viết `if j==i or battery[e,j]<=0.0: continue`. Dòng `66` và `141` chỉ kiểm tra `if blocked[e]!=wp.uint8(0): return` mà không kiểm tra `failed[e] != 0`. Dòng `48` kẹp `battery[e,u]=wp.max(0.0,t_k)` khi `energy_full_step_preflight=False`.
- **Nguyên nhân gốc (Root Cause):** Cả `_zhang_penalty_v284` và `_extra_swept_penalty_v306` loại bỏ UAV `j` đã cạn pin khỏi danh sách vật cản (trái ngược `flight_safety_energy.py:375-376`), đồng thời thiếu guard `failed[e] != 0` và cho phép bay trọn bước `dt_s` dù pin chỉ còn `0.001 J` khi tắt preflight.
- **Tác động:** UAV còn pin có thể bay xuyên trực tiếp qua UAV đã cạn pin (`dist = 0 m < safe_distance`) mà nhận `0` phạt va chạm (`-30.0` bị bỏ sót); kịch bản `moving_network_endurance_v372.py` nhận thêm 1 bước bay gần như miễn phí (`~700 J`) cho mỗi UAV khi cạn pin.

### [X4-C04] `_extra_swept_penalty_v306` cộng `extra_pair += 2` (phạt kép và tăng bậc hai $k(k-1)$), trong khi mặc định `swept_penalty_optin=False` hở tunneling
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W4-C06
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:23,388-396`, `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:183-210`
- **Bằng chứng mã nguồn V386:** `mission_v80.py:23` đặt `swept_penalty_optin: bool = False`. Trong `zhang_no_shield_v284.py:183-201`, vòng lặp cặp `(i, j)` cộng `extra_pair += 2` mỗi khi đoạn chuyển động tương đối cắt qua bán kính `safe_distance`, không có bitmask khử trùng theo từng UAV và không kiểm tra UAV `i` hay `j` đã bị phạt đầu mút ở `_zhang_penalty_v284` hay chưa.
- **Nguyên nhân gốc (Root Cause):** Trong khi `_zhang_penalty_v284:106` đã thêm `break` để khớp chỉ báo nhị phân theo từng UAV (Zhang Eq. 31), `_extra_swept_penalty_v306:201` vẫn đếm theo từng cặp giao cắt.
- **Tác động:** Khi tắt opt-in, hai UAV bay ngược chiều `40 m/s` đi xuyên tâm nhau giữa bước nhận `0` phạt. Khi bật opt-in, 3 UAV cắt nhau tại giữa bước bị phạt `extra_pair = 6` (`-180.0`) thay vì tối đa `3` (`-90.0`), và tối đa `30` (`-900.0`) cho 6 UAV.

### [X4-C05] Toàn bộ kernel lực đẩy GPU và `steady_full_step_reserve_j` bỏ qua công suất gia tốc/nghiêng lực đẩy Zeng (2019)
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** RESEARCH_DESIGN
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W4-C13
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:38-44`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:462-469`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:221-228`, `research/zhang_xue/src/zhang_xue/mobility/rotary_energy.py:45-82`
- **Bằng chứng mã nguồn V386:** Cả 3 kernel Warp chỉ tính `p_blade + p_ind + p_par + 15.0` theo vận tốc tức thời `v = wp.sqrt(vx*vx + vy*vy)` (Zeng 2019 Eq. 12 bay ngang ổn định), không dùng `zeng_propulsion_power_with_accel_w` (`rotary_energy.py:56-81`) có hệ số nghiêng lực đẩy $\kappa = \sqrt{1 + (a/g)^2}$ và biến thiên động năng $\Delta KE / (\eta_{\text{prop}} \Delta t)$.
- **Nguyên nhân gốc (Root Cause):** Thiết kế mô hình GPU cố định ở chế độ quasi-steady (`enable_accel_energy: false` trên toàn bộ YAML) và không truyền `v_prev` vào các kernel lực đẩy Warp.
- **Tác động:** Đánh giá thấp chi phí năng lượng khi tăng tốc mạnh (tính từ `rotary_energy.py`: tại `32 → 40 m/s`, `a = 8 m/s²`, công suất ổn định `706.94 W` vs có gia tốc `1372.02 W`, chênh `665.08 W` / `+94.1%`).

### [X4-C06] `_obstacle3_v385` chỉ bật khi `neighbor82_v377=True` (bỏ quên DSDV V365), trộn khoảng cách biên với vector tâm thiếu `(hx, hy)` và hardcode `map_size=1000.0`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W4-C04
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:82-136,157-161`
- **Bằng chứng mã nguồn V386:** Dòng `157`: `kernel = _obstacle3_v385 if getattr(p,'neighbor82_v377',False) else _obstacle3_v332`. Trong `_obstacle3_v385:132-134`, output ghi `(sqrt(best_edge2)/map_size, (x-cx)/map_size, (y-cy)/map_size)` và dòng `160` truyền cứng `1000.0`.
- **Nguyên nhân gốc (Root Cause):** (1) Nhánh DSDV V365 (`neighbor82_v377=False`) vẫn chạy `_obstacle3_v332` cũ bị lỗi zero-padding và lọc theo tâm; (2) `_obstacle3_v385` ghép khoảng cách tới cạnh với vector tới tâm mà không có `(hx, hy)` hay vector tới điểm biên gần nhất, gây mất thông tin hình học khi kích thước tòa nhà thay đổi; (3) gắn cứng `map_size = 1000.0` và bỏ qua độ cao 3D.
- **Tác động:** Hai tòa nhà cùng tâm nhưng `(hx=40, hy=20)` vs `(hx=40, hy=70)` tạo ra vector quan sát giống hệt nhau tại mọi điểm bên ngoài/bên trong trùng nhau, khiến Actor mù kích thước và hướng thoát ngắn nhất.

### [X4-C07] `mission_v288.py` vẫn unlatch `above[e,c]`, cho phép reward-farming `+10.0` vô hạn dưới nhiễu dù V386 đã vá `/256.0` UQ8.8
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** PARTIAL_FIX_V386
- **Mã V385 tương ứng:** W4-C03
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:66-82`
- **Bằng chứng mã nguồn V386:** V386 đã thêm `factor=1.0 if static_raw_count!=0 else 1.0/256.0` ở dòng `66-68`, nhưng dòng `79-82` vẫn giữ: `currently_above=ds[0]>=threshold; if currently_above and above[e,c]==wp.uint8(0): crossings[e,c]=wp.uint8(1); above[e,c]=wp.uint8(1) if currently_above else wp.uint8(0)`.
- **Nguyên nhân gốc (Root Cause):** Việc reset `above[e,c] = 0` mỗi khi niềm tin $m(F) = \text{ds}[0]$ rớt xuống dưới `threshold` (do false negative $1 - P_d$) biến chốt phát hiện một lần thành bộ kích hoạt cạnh lên lặp lại vô hạn.
- **Tác động:** Một UAV lượn quanh cùng một ô mục tiêu đã phát hiện có thể kích hoạt thưởng `+10.0` (`OMEGA2_V288`) nhiều lần liên tiếp khi $m(F)$ dao động qua `0.95` (ví dụ `0.9600 -> 0.8276 -> 0.9612`).

### [X4-C08] Moving PHY V330 (`_network_moving_phy_v330`) dừng ở `fraction=0.99`, tiếp tục biến đổi snapshot PHY/HELLO sau overflow giữa tick và bỏ qua `_update_phy`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W4-C07
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:177-207,341-345`, `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_motion_v330.py:13-32`, `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:48,146-148`
- **Bằng chứng mã nguồn V386:** Vòng lặp `for slice_index in range(100)` chạy `fraction = 0.00..0.99`, gọi `apply_source_snapshot_policy_v330` và `capture_predicted_hello_v330` với `w["step_blocked"]` chỉ được cập nhật sau vòng lặp tại `mission_v80.py:299`, đồng thời dòng `341-342` bỏ qua `self._update_phy`.
- **Nguyên nhân gốc (Root Cause):** (1) Không lấy mẫu tại `fraction = 1.00`; (2) khi `n.step()` đặt `overflow = 1` ở lát cắt `k`, các lát `k+1..99` vẫn ghi đè `s.gain`, `_v330_last_*` và `hello_offer_pose`; (3) `_source_frame_sinr_v319:146-148` áp `s.gain` lúc giải mã cho toàn bộ phơi nhiễm tích lũy.
- **Tác động:** Vị trí RF lệch tới `0.40 m` ở `40 m/s` tại ranh giới tick và làm bẩn bộ đệm snapshot PHY/HELLO khi có overflow giữa tick.

### [X4-C09] `roof_diffraction_v250.py` trả `0.00 dB` khi liên kết nằm trong tòa nhà và dùng khoảng cách ngang 2D thay cho 3D slant ITU-R P.526-16
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V386:** PARTIAL_FIX_V386
- **Mã V385 tương ứng:** W4-C08
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py:30,44-49,54-63,90`
- **Bằng chứng mã nguồn V386:** V386 đã vá đối xứng đầu mút ở `phy_v67.py:198-200`, nhưng `roof_diffraction_v250.py:30` vẫn dùng `dist=math.hypot(dx,dy)`, dòng `45` và `55` vẫn lọc `0.0 < t < 1.0`.
- **Nguyên nhân gốc (Root Cause):** (1) Khi cả hai đầu mút nằm trong hình chiếu 2D của tòa nhà (`t0 <= 0` và `t1 >= 1`), điều kiện `0.0 < t < 1.0` bỏ qua cả hai mép mái và trả về `0.00 dB`; (2) dùng khoảng cách ngang 2D thay cho khoảng cách nghiêng 3D và độ cao vuông góc tia LOS.
- **Tác động:** Liên kết chôn bên trong tòa nhà có suy hao nhiễu xạ `0.00 dB`; liên kết nghiêng $45^\circ$ và $60^\circ$ bị sai lệch lần lượt `+4.53 dB` và `+9.05 dB`.

---

## PHẦN 2: CÁC LỖI ĐƠN LẺ ĐƯỢC TRỌNG TÀI XÁC MINH ĐỘC LẬP (`ARBITER_CONFIRMED`)

### [X4-C10] Bất nhất quán Kahan `battery_comp` với `actual[e,u]` và phép kẹp `np.maximum(0., prop)` có thể gây crash `RuntimeError` hoặc lệch bảo toàn
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** NEW_IN_V386
- **Mã V385 tương ứng:** W4-C02
- **Nguồn phát hiện:** Agent A
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:49-58`, `scripts/gpu/one_hop_energy_ledger_v386.py:45-50`
- **Bằng chứng mã nguồn V386:** `radio_energy_v383.py:49` gán `actual[e,u]=wp.min(battery[e,u],joules)` *trước* bước trừ Kahan `y=-joules-comp[e,u]` ở dòng `55`. Sau đó `one_hop_energy_ledger_v386.py:46-50` tính `prop=drain-radio-retired`, ném `RuntimeError` nếu `prop < -2e-3` và kẹp `np.maximum(0., prop)` nếu `prop ∈ [-2e-3, 0)`.
- **Nguyên nhân gốc (Root Cause):** Tại mức pin `220,000 J` FP32 (`ULP = 0.015625 J`), phần bù `comp[e,u]` nằm trong `[-0.0078, +0.0078] J`, khiến `drain = battery_pre - battery_post` lệch khỏi `actual` đúng bằng `comp[e,u]`.
- **Tác động:** Nếu không có bước đẩy sau đó (hoặc đẩy nhỏ hơn `|comp|`), `prop < -2e-3` sẽ làm crash toàn bộ tiến trình; ngược lại `np.maximum(0., prop)` âm thầm phá vỡ bảo toàn năng lượng tới `2e-3 J`/UAV/bước.

### [X4-C11] `active_uav_seconds` đếm cả UAV đã preflight-retire; `energy_flight_j` gộp avionics 15 W và thiếu thành phần `E_sense`
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** NEW_IN_V386
- **Mã V385 tương ứng:** W4-C02
- **Nguồn phát hiện:** Agent A
- **Vị trí (File:Line trong V386):** `scripts/gpu/train_one_hop_power_v365.py:302-307`, `scripts/gpu/one_hop_energy_ledger_v386.py:44-53`, `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:44`
- **Bằng chứng mã nguồn V386:** `train_one_hop_power_v365.py:307` tính `sum_fields['active_uav_seconds']+=int((battery_pre>0).sum())` thay vì loại trừ `preflight_retire_v383 != 0`; `zhang_no_shield_v284.py:44` gộp hằng số `15.0 W` avionics vào `step_j` mà không tách riêng `E_sense`.
- **Nguyên nhân gốc (Root Cause):** Thống kê thời gian hoạt động chỉ kiểm tra pin trước bước mà bỏ qua cờ nghỉ hưu preflight, đồng thời sổ cái gộp chung phần dư `drain - radio - retired` thành `energy_flight_j`.
- **Tác động:** Sai lệch mẫu số `active_uav_seconds` tại tick nghỉ hưu của mỗi UAV (tối đa `+6` UAV-giây/tập) và không tách bạch được công suất cảm biến `E_sense` trong phương trình bảo toàn năng lượng.

### [X4-C12] `_source_overlap_energy_v384` dùng `wp.max(p_ch1, p_ch6, p_ch11)` trên đa kênh (giả định 3 bộ thu song song)
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W4-C12
- **Nguồn phát hiện:** Agent A
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:96-102`, `scripts/gpu/train_joint_radio_v345.py:273`
- **Bằng chứng mã nguồn V386:** Dòng `99-100`: `busy_rf_w = (p_ch1 + p_ch6 + p_ch11 if dims.source_multichannel == 0 else wp.max(p_ch1, wp.max(p_ch6, p_ch11)))`.
- **Nguyên nhân gốc (Root Cause):** Một UAV chỉ có 1 bộ thu vô tuyến nên chỉ có thể nghe 1 kênh tại một thời điểm, nhưng phép `wp.max` trên cả 3 kênh trực giao CH1/CH6/CH11 khiến lưu lượng trên 2 kênh khác vẫn kích hoạt `rx_decoded_airtime_us` cho bộ thu.
- **Tác động:** Phóng đại thời gian RX-busy tối đa lên $3\times$ trong cấu hình đa kênh; chuỗi `caveat` tại `train_joint_radio_v345.py:273` cũng đã lỗi thời so với ngữ nghĩa V384.

### [X4-C13] `debit_actual_radio_v383` trộn `pa_dc_w` (`params.tx_power_w`) với `net.tx_power_current[e]`; `_frame_radio_energy_j_per_world` hardcode `1.0 W` DC và thiếu ACK
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W4-C16
- **Nguồn phát hiện:** Agent A
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:32-37`, `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:138`, `scripts/gpu/train_joint_radio_v345.py:58-69`
- **Bằng chứng mã nguồn V386:** `radio_energy_v383.py:32` dùng `pa_dc_w` (cache lúc khởi tạo từ `params.tx_power_w`) trong khi dòng `37` dùng `net.tx_power_current[e]` (cập nhật động mỗi `n.step`). Ngoài ra `train_joint_radio_v345.py:66` vẫn giữ `(us*1e-6+correction+radio_rx_idle).sum(-1)` với nền `1.0 W` cố định và không cộng phần hiệu chỉnh ACK.
- **Nguyên nhân gốc (Root Cause):** Mất nhất quán nguồn tham chiếu công suất TX nền giữa biến cache khởi tạo và trạng thái mạng động, và chưa cập nhật `_frame_radio_energy_j_per_world` trong `train_joint_radio_v345.py`.
- **Tác động:** Gây sai số năng lượng ACK (thậm chí âm gây `overflow` giả) nếu `tx_power_w` thay đổi sau khởi tạo, và sai số trực tiếp khi chạy `train_joint_radio_v345.py` với `ack_power_w != 0.1 W`.

### [X4-C14] `_zhang_penalty_v284` và `_extra_swept_penalty_v306` hardcode biên AoI `[0, 1000]` và bỏ qua cao độ 3D `z` của tòa nhà
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W4-C15
- **Nguồn phát hiện:** Agent A
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:75-97,154-182`
- **Bằng chứng mã nguồn V386:** Dòng `77`: `if x<0.0 or x>1000.0 or y<0.0 or y>1000.0:`; dòng `87-94` và `160-180` chỉ kiểm tra `(x, y)` mà không so sánh `pos[e, i, 2]` với chiều cao mái tòa nhà.
- **Nguyên nhân gốc (Root Cause):** Gắn cứng kích thước bản đồ `1000 m` và chiếu kiểm tra tòa nhà xuống 2D (vô hạn độ cao) bất chấp kịch bản 3D bay cao `z = 100 m`.
- **Tác động:** UAV bay ở cao độ `100 m` phía trên mái nhà cao `75 m` vẫn bị phạt `-30.0` là đâm vào tòa nhà.

### [X4-C15] Shield V80/V96 hardcode `[10, 990]` và `dt=1.0`; `_move_v80_open` thoát sớm khi `phys_fail != 0` không hoàn năng lượng radio đã trừ
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** LEGACY
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W4-C17
- **Nguồn phát hiện:** Agent A
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:66-76,104-125`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v96_backup.py:103,169-170`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:440-443`, `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:302-339`
- **Bằng chứng mã nguồn V386:** `mission_v80.py:304` chạy `debit_actual_radio_v383` trước `_move_v80_open` (`:332`). Khi `_move_v80_open` gặp `phys_fail != 0` tại dòng `440-443`, kernel `return` sớm mà không hoàn lại năng lượng radio đã trừ khỏi `battery`.
- **Nguyên nhân gốc (Root Cause):** Thứ tự trừ radio trước shield làm hỏng tính nguyên tử của rollback khi shield thất bại, kết hợp hardcode `[10, 990]` và `dt = 1.0` trong các hàm shield cũ.
- **Tác động:** Thế giới bị hủy bước (`failed = 1`, không di chuyển) nhưng pin vẫn bị trừ hụt năng lượng radio.

### [X4-C16] Các kernel năng lượng và nghỉ hưu legacy không được đồng bộ vá pro-rata và Writeoff theo V383–V386
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** LOW
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** LEGACY
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W4-C18
- **Nguồn phát hiện:** Agent A
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_listen_v345.py:27-34`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_energy_v252.py:25-33`, `research/zhang_xue/src/zhang_xue/gpu/kernels/hello_power_v337.py:29-33`, `research/zhang_xue/src/zhang_xue/gpu/kernels/data_power_v343.py:23-27`, `research/zhang_xue/src/zhang_xue/gpu/kernels/ack_power_v373.py:34-38`
- **Bằng chứng mã nguồn V386:** `radio_listen_v345.py:28` ghi `net.radio_listen_energy_j[e,u] = joules` (danh định, chưa nhân `funded_fraction`), và `mission_energy_v252.py:25-33` xóa pin không ghi `step_retired_writeoff_j`.
- **Nguyên nhân gốc (Root Cause):** Các kernel thay thế V383/V386 được viết ở tệp mới nhưng bộ kernel legacy vẫn giữ nguyên không đồng bộ.
- **Tác động:** Gây sai lệch bảo toàn năng lượng nếu bất kỳ cấu hình/kiểm thử legacy nào gọi trực tiếp các kernel này.

### [X4-C17] `third_party/UavNetSim/energy/energy_model.py` không trừ năng lượng bay và `test()` crash `TypeError`
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** LOW
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** LEGACY
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W4-C19
- **Nguồn phát hiện:** Agent A
- **Vị trí (File:Line trong V386):** `third_party/UavNetSim/energy/energy_model.py:52-60,62-75,82`
- **Bằng chứng mã nguồn V386:** `energy_monitor()` (`:62-75`) chỉ chờ và kiểm tra ngưỡng mà không gọi `power_consumption()` để trừ `residual_energy`; `test()` (`:82`) giải nén 4 giá trị từ `power_consumption()` vốn chỉ trả về 1 float.
- **Nguyên nhân gốc (Root Cause):** Khiếm khuyết nguyên bản trong mã nguồn bên thứ ba `UavNetSim`.
- **Tác động:** Không ảnh hưởng lõi Warp `zhang_xue`, nhưng làm `energy_model.py` không thể dùng để đối chứng năng lượng bay trên CPU.

### [X4-C18] Thiếu xóa `battery_comp[e, u] = 0.0` khi kẹp pin về `0.0` trong cả 3 kernel lực đẩy và `radio_listen_v345.py`
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W4-C11
- **Nguồn phát hiện:** Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:45-50`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:470-475`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:229-234`, `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_listen_v345.py:29-34`
- **Bằng chứng mã nguồn V386:** Khi `battery[e,u] = wp.max(0.0, t_k)` chạm `0.0`, cả 4 nơi chỉ đặt `net.radio_alive[e,u] = wp.uint8(0)` mà không đặt `battery_comp[e,u] = 0.0` (trái ngược `radio_energy_v383.py:59-60`).
- **Nguyên nhân gốc (Root Cause):** Sót cập nhật trạng thái bộ tích lũy Kahan ở các kernel lực đẩy và listen cũ khi V383 bổ sung `comp = 0.0` cho `radio_energy_v383.py`.
- **Tác động:** Vi phạm bất biến `battery == 0.0 => battery_comp == 0.0` ngay sau `step()` (ví dụ FP32 `b0=199.44199, step_j=788.49054 => battery_comp = -6.10e-5`), có thể làm sai số hoặc hồi sinh pin dương ở nhánh legacy.

### [X4-C19] 4 buffer mới V383/V384 không được xóa trong `_reset_with_device_mask`
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W4-C14
- **Nguồn phát hiện:** Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:150-154`, `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:241-254`
- **Bằng chứng mã nguồn V386:** `mission_v80.py:150-154` tạo `battery_pre_motion_v384`, `step_radio_energy_j`, `preflight_retire_v383`, `step_retired_writeoff_j`, nhưng `mission_v79.py:241-254` chỉ xóa `zhang_violations` qua `clear_violations_v383`.
- **Nguyên nhân gốc (Root Cause):** Quên bổ sung bước xóa chọn lọc theo `done_wp` cho 4 buffer mới của V383/V384 khi reset từng world.
- **Tác động:** Dữ liệu tồn dư từ tập trước (như `preflight_retire_v383 = 1` hoặc `step_retired_writeoff_j > 0`) còn sót lại sau `reset()`, có thể rò sang tập mới nếu bước đầu bị `step_blocked`.

### [X4-C20] Các lỗi nhánh Legacy còn tồn đọng: `_move_v79` thiếu `* dt_s`, `_v232_unit_counter` XOR aliasing, `mission_v288.py` thiếu AoI decay khi `ds_aoi_eta > 0`
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** LOW
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** LEGACY
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W4-C17 / W4-C18
- **Nguồn phát hiện:** Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:228`, `research/zhang_xue/src/zhang_xue/gpu/kernels/random_scene_v230.py:17`, `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:66-68`
- **Bằng chứng mã nguồn V386:** `mission_v79_kernels.py:228` viết `step_j = (p_blade + p_ind + p_par + 15.0) + pa_dc_w * air_s` (thiếu `* dt_s`); `random_scene_v230.py:17` dùng `wp.uint32(seed_value) ^ world_episode ^ salt ^ wp.uint32(0x234f5)`; `mission_v288.py:66-68` không nhân `exp(-eta * age)` khi `ds_aoi_eta > 0`.
- **Nguyên nhân gốc (Root Cause):** Các nhánh legacy không được cập nhật đồng bộ với các nhánh hiện đại (`_move_v80_open`, `_v240_unit_counter`, `_reward_v79`).
- **Tác động:** Sai `100%` năng lượng bay nếu chạy `_move_v79` với `dt_s != 1.0`; trùng lặp bản đồ ngẫu nhiên nếu tắt `scene_v240`; và không suy giảm niềm tin theo tuổi tin nếu bật `ds_aoi_eta > 0` cùng `mission_v288`.

### [X4-C21] Hợp nhất niềm tin toàn cục tức thời (Global Oracle Team-Belief) trong `mission_v288.py` bỏ qua mạng 802.11
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** CRITICAL
- **Phân loại (Bug_Class):** RESEARCH_DESIGN
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W4-C09
- **Nguồn phát hiện:** Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:64-75`, `scripts/gpu/train_one_hop_power_v365.py:333-342`
- **Bằng chứng mã nguồn V386:** `_compute_zhang_reward_v288` đọc trực tiếp sổ cái cục bộ của cả 6 UAV (`net.ledger_pos[e,u,u,c]`, `net.ledger_neg[e,u,u,c]`) để hợp nhất toàn cục tức thời không qua truyền thông 802.11 hay GCS (`u = 6`).
- **Nguyên nhân gốc (Root Cause):** Cài đặt chủ đích theo Zhang et al. (2024) Eq. (16)–(17), (27)–(28) vốn giả định mạng kết nối hoàn hảo tức thời, sau đó ghép làm thành phần `mission` reward trong bài toán điều khiển công suất vô tuyến V365 (chỉ có hạng tử `gcs_max_gain_v364` phụ thuộc mạng).
- **Tác động:** Ngay cả khi toàn bộ đội UAV tắt phát (`destination = 0`, `GCS PDR = 0%`), đội vẫn nhận đủ 100% thưởng nhận thức và thưởng khám phá `+10.0`, cần phải công bố rõ trong bài báo là cận trên oracle của nhiệm vụ trinh sát.

---

## DANH SÁCH BÁC BỎ (ARBITER_REJECTED / FALSE POSITIVES)

### [X4-R01] Cảm biến 3D chỉ bắn 1 tia tới tâm ô `(cx, cy, 0)` trên ô `50m × 50m` (`X4-A-17`)
- **Trạng thái thẩm định:** ARBITER_REJECTED
- **Lý do bác bỏ & Bằng chứng:** Tại `mission_v79_kernels.py:273-299`, bản đồ trinh sát là lưới rời rạc $20\times 20$ ô ($50\text{ m}\times 50\text{ m}$), mỗi ô được đại diện bằng tâm ô khớp với mô hình rời rạc hóa trong Zhang et al. (2024) Eq. (2). Kiểm tra tia LOS 3D tới tâm ô là thiết kế mô hình rời rạc chuẩn (`RESEARCH_DESIGN`), không phải lỗi lập trình.

### [X4-R02] Tích phân Euler bán ẩn `pos += v_new * dt` (`X4-A-19`)
- **Trạng thái thẩm định:** ARBITER_REJECTED
- **Lý do bác bỏ & Bằng chứng:** Zhang et al. (2024) Eq. (1) định nghĩa tường minh $u_{i,t+1} = u_{i,t} + v_{i,t+1}\Delta t$. Do đó `pos += vx * dt_s` tại `zhang_no_shield_v284.py:34-35` và `mission_v80_shield.py:458-459` khớp 100% với đặc tả toán học của bài báo gốc (chính Agent A cũng đã tự tái phân loại thành `INFO / RESEARCH_DESIGN`).

### [X4-R03] Tiểu mục sai lệch khối lượng `uav_mass_kg = 2.0` vs `m = 1.0` (thuộc `X4-B-12`)
- **Trạng thái thẩm định:** ARBITER_REJECTED
- **Lý do bác bỏ & Bằng chứng:** Tại `mission_v80_shield.py:99-106`, lực cực đại được đặt `Fmax = m * a_max`, nên gia tốc cập nhật là `vx = vel + ax * force_scale * a_max * dt_s` — khối lượng $m$ triệt tiêu hoàn toàn và động học bất biến theo $m$. Giá trị `uav_mass_kg = 2.0` trong `rotary_energy.py:28` là tham số trọng lượng $W = mg$ của mô hình đẩy Zeng (2019), không có mâu thuẫn vật lý nào.
