# BẢN THIẾT KẾ SỬA LỖI GỐC ĐỘC LẬP — V385 DOMAIN W5 (FIX ARCHITECT B)

- **Vai trò:** Fix Architect B (Độc lập hoàn toàn với Fix Architect A — không tham chiếu `domainW5_fixA.md`)
- **Phạm vi kỹ thuật:** Dempster–Shafer (DS) Evidence Theory, Age of Information (AoI), Reward Hacking & IDLE Exemption V385, Chuẩn hóa công suất `_normalize_prior_power_v385`, POMDP Privacy, CPU/GPU Parity, Metrics & Experiments
- **Mã nguồn V385 đối chiếu (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v385/V385_FULL_SOURCE_ROOT_CAUSES_CPU_EVIDENCE_20261210/SOURCE`
- **Nguồn sự thật duy nhất:** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v385_arbiter_reports/domainW5_arbiter.md`
- **Độ bao phủ:** **17/17 lỗi đã xác nhận** (`12 CONSENSUS_ACCEPTED` + `5 ARBITER_CONFIRMED`; `0 ARBITER_REJECTED`)

---

## 1. Bảng Tổng Hợp 17 Bản Vá Gốc (`V385-W5-C01` – `V385-W5-C17`)

| ID | Mức độ | Trạng thái V385 | Tệp mã nguồn V385 chính | Bất biến toán học / kỹ thuật khôi phục | Ưu tiên |
| :--- | :---: | :--- | :--- | :--- | :---: |
| `V385-W5-C01` | CRITICAL | `OPEN_UNFIXED_FROM_V382` | `mac_delivery_v383.py`, `train_joint_radio_v345.py`, `train_one_hop_power_v365.py`, `mission_v79.py` | Bounded potential $\Delta m_{\text{GCS}}(U) \in [0, 1]$, triệt tiêu hover/gossip-farming | **P0** |
| `V385-W5-C02` | CRITICAL | `OPEN_UNFIXED_FROM_V382` | `mission_v288.py` | Chốt 1 lần (`ever_crossed`) & ràng buộc ground-truth `truth[e, c] != 0` cho `r2` | **P0** |
| `V385-W5-C03` | CRITICAL | `OPEN_UNFIXED_FROM_V382` | `mission_v288.py`, `radio_listen_world_v345.py` | Giao nhận qua mạng 802.11b/GCS, khử double-counting `r2`, reset ô Xue Eq. (12) | **P0** |
| `V385-W5-C04` | HIGH | `NEW_REGRESSION` | `radio_energy_v383.py`, `train_one_hop_power_v365.py`, `train_joint_radio_v345.py`, `effective_runtime_manifest_v378.py` | Miễn trừ IDLE chính xác per-UAV trên `listen_s`, chống bù chéo 250 ms & log manifest | **P0** |
| `V385-W5-C05` | HIGH | `NEW_REGRESSION` | `one_hop_episode_metrics_v383.py`, `train_one_hop_power_v365.py` | Dùng `gcs_tp_active`/`gcs_fp`, mẫu số riêng per-key khi `None`, đủ KPI AoI/Coverage/Success | **P1** |
| `V385-W5-C06` | HIGH | `OPEN_UNFIXED_FROM_V382` | `mission_v79_parameters.py`, `mission_v79.py`, `mac_delivery_v383.py`, `dempster_shafer.py` | Chiết khấu Shafer AoI-DS (Xue Eq. 9), đồng bộ `aoi_ewma = not static_raw_count` | **P1** |
| `V385-W5-C07` | HIGH | `OPEN_UNFIXED_FROM_V382` | `zhang_local_ds_v280.py` | Bản đồ DS cục bộ 3×3 + 4 hướng biên từ sổ cái riêng (Dec-POMDP compliant) | **P1** |
| `V385-W5-C08` | HIGH | `OPEN_UNFIXED_FROM_V382` | `mission_v79_reset_obs.py`, `compact_actor_obs_v370.py`, `one_hop_world_v365.py` | Mẫu số chuẩn hóa `obs[11..13]` đúng Data-Mule & xóa 3 chiều legacy `mission_mask` | **P1** |
| `V385-W5-C09` | MEDIUM | `INCOMPLETE_V385_FIX` | `zhang_obstacle3_v332.py` | Thống nhất `_obstacle3_v385` cho cả DSDV/HELLO110 & che khuất LOS cục bộ | **P2** |
| `V385-W5-C10` | HIGH | `OPEN_UNFIXED_FROM_V382` | `ds_correlation_mitigation.py`, `mission_v79.py`, `mission_v79_kernels.py` | Nối AR(1) / revisit cooldown vào kernel cảm biến GPU, khử FP bùng phát sau 2 tick | **P1** |
| `V385-W5-C11` | HIGH | `OPEN_UNFIXED_FROM_V382` | `observations.py`, `transition.py`, `delivery.py` | Xóa oracle `battery_j[p_id]`, guard `now < sent_at`, đồng bộ thứ tự `step()` & `eta` | **P1** |
| `V385-W5-C12` | HIGH | `OPEN_UNFIXED_FROM_V382` | `dual_fidelity_eval.py`, `source_workload_v330.py`, `hello_data_experiment_v338.py`, `episode_metrics_v87.py`, `v177_model_metrics.py` | Pooled P95 / mẫu số khớp, safety-aware success, PRNG độc lập, gỡ hardcode 6 UAV / 15 target | **P1** |
| `V385-W5-C13` | MEDIUM | `INCOMPLETE_V385_FIX` | `train_one_hop_power_v365.py`, `train_joint_radio_v345.py`, `one_hop_world_v365.py`, `compare_zhang_max_sum_v363.py` | Khởi tạo/reset `prior_power = min(POWER_REF, max_learned_power_w)`, bỏ default ẩn `0.5 W` | **P2** |
| `V385-W5-C14` | HIGH | `OPEN_UNFIXED_FROM_V382` | `mission_v288.py`, `mac_delivery_v383.py` | Giải mã UQ8.8 (`/ 256.0`) và suy giảm `exp(-eta * age)` khi `static_raw_count == 0` | **P1** |
| `V385-W5-C15` | HIGH | `NEW_REGRESSION` | `train_one_hop_power_v365.py`, `compare_rf100_learner_v375.py` | Chỉ trung bình `mean_p_hello_w`/`mean_p_data_w` trên UAV `active` (chia `active_uav_seconds`) | **P1** |
| `V385-W5-C16` | HIGH | `NEW_REGRESSION` | `metrics_v313.py` | Kiểm tra cả `v383_control_lost_total` qua reset & đổi tên đủ 5 khóa `all_at_stop_*` cho Neighbor82 | **P1** |
| `V385-W5-C17` | HIGH | `INCOMPLETE_V385_FIX` | `zhang_no_shield_v284.py` | Mặt nạ bit nhị phân per-UAV trong `_extra_swept_penalty_v306`, chống phạt $O(k^2)$ & phạt đúp | **P1** |

---

## 2. Nhóm Lỗi P0 — Reward Hacking, IDLE Exemption V385 & Cốt Lõi DS/AoI (`V385-W5-C01` – `V385-W5-C04`)

### `V385-W5-C01` — Khử Hover Count-Farming & 5× Peer Gossip-Farming vô hạn qua `gcs_max_gain_v364` / `peer_max_gain_v364`
- **Mức độ ưu tiên:** P0 (CRITICAL — `ACTIVE_NEIGHBOR82`, `OPEN_UNFIXED_FROM_V382`)
- **Phân tích gốc rễ & Bất biến toán học cần khôi phục:**
  - Trong `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:181-203`, `gain_counts = max(0, np_v - prev_pmax) + max(0, nn_v - prev_nmax)` tăng tuyến tính không chặn theo số tick UAV đứng yên quan sát cùng 1 ô (vì `sensor_revisit_cooldown_steps = 0` trong `mission_v79.py:82`). Sau đó `train_joint_radio_v345.py:86` nhân `2.0 * novel_entries + 0.2 * peer_novel_entries`, tạo thưởng `+32,990.0` chỉ bằng cách đứng yên 1000 bước (vượt 2.62× trần nhiệm vụ `+12,615.0`) — trầm trọng hơn nữa sau khi V385 miễn trừ IDLE.
  - **Bất biến toán học cần khôi phục (Potential-Based Bounded Information Gain — Ng et al. 1999; Zhang 2024 Eq. 27):**
    - Giá trị thông tin khi cập nhật ô $c$ tại GCS phải bị chặn tuyệt đối bởi độ giảm bất định thực sự trên simplex DS:
      $$\Delta \Phi_{\text{GCS}}(c) = \max\Big(0,\; m^{\text{prev}}_{\text{GCS}}(\Theta_c) - m^{\text{new}}_{\text{GCS}}(\Theta_c)\Big) \in [0, 1]$$
      Do đó tổng thưởng thông tin cộng dồn trên 1 ô qua cả episode bị chặn cứng: $\sum_{t=0}^{T} \Delta \Phi_{\text{GCS}}(c, t) \le 1.0$, bất kể số gói tin hay số lần bay treo lặp lại.
    - Với peer relay (`rx != gcs_id`), KHÔNG thưởng trực tiếp cho peer gossip lặp (đặt trọng số mặc định `w_peer_shaping = 0.0`, hoặc chỉ thưởng chuyển tiếp có điều kiện bị chặn $\le 0.1 \cdot \Delta m_{\text{peer}}(\Theta_c)$ và chỉ khi `m_peer_prev(Theta) > 0.2` để ngăn 5× gossip-farming).
- **Thiết kế bản vá triệt để (Root-Cause Fix):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py`: Thay bộ đếm số nguyên không chặn bằng tích lũy độ giảm bất định thực sự `gcs_uncertainty_drop_f32_v386` (tính từ `_ds_v79` trước và sau khi nhận chứng cứ mới tại GCS) và tắt/chặn peer gain:
  ```diff
  --- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py
  +++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py
  @@ -181,23 +181,38 @@
                   if new_info != 0 and (int(np_v) > old_pos or int(nn_v) > old_neg):
                       if rx == dims.gcs_id:
                           wp.atomic_add(s.gcs_novel_evidence_v362, e, 1)
                       else:
                           wp.atomic_add(s.peer_novel_evidence_v364, e, 1)
  -                    prev_pmax = old_pos
  -                    prev_nmax = old_neg
  +                    # Tính độ giảm bất định thực sự trên DS simplex (bị chặn <= 1.0 mỗi ô)
  +                    inv_scale = 1.0 if dims.static_raw_count != 0 else (1.0 / 256.0)
  +                    prev_pmax_f = float(old_pos) * inv_scale
  +                    prev_nmax_f = float(old_neg) * inv_scale
                       for other in range(dims.n_uav):
                           if other != org and int(s.ledger_gen[e, rx, other, cid]) >= 0:
  -                            prev_pmax = wp.max(prev_pmax, int(s.ledger_pos[e, rx, other, cid]))
  -                            prev_nmax = wp.max(prev_nmax, int(s.ledger_neg[e, rx, other, cid]))
  -                    gain_pos = wp.max(0, int(np_v) - prev_pmax)
  -                    gain_neg = wp.max(0, int(nn_v) - prev_nmax)
  -                    gain_counts = gain_pos + gain_neg
  -                    if gain_counts > 0:
  -                        if rx == dims.gcs_id:
  -                            wp.atomic_add(s.gcs_max_gain_v364, e, gain_counts)
  -                        else:
  -                            wp.atomic_add(s.peer_max_gain_v364, e, gain_counts)
  +                            prev_pmax_f = wp.max(prev_pmax_f, float(s.ledger_pos[e, rx, other, cid]) * inv_scale)
  +                            prev_nmax_f = wp.max(prev_nmax_f, float(s.ledger_neg[e, rx, other, cid]) * inv_scale)
  +                    new_pmax_f = wp.max(prev_pmax_f, float(np_v) * inv_scale)
  +                    new_nmax_f = wp.max(prev_nmax_f, float(nn_v) * inv_scale)
  +                    if new_pmax_f > prev_pmax_f or new_nmax_f > prev_nmax_f:
  +                        ds_prev = _ds_v79(prev_pmax_f, prev_nmax_f, dims.ds_logmf, dims.ds_logme)
  +                        ds_new = _ds_v79(new_pmax_f, new_nmax_f, dims.ds_logmf, dims.ds_logme)
  +                        u_drop = wp.max(0.0, ds_prev[2] - ds_new[2])
  +                        if u_drop > 0.0:
  +                            if rx == dims.gcs_id:
  +                                wp.atomic_add(s.gcs_u_drop_f32_v386, e, u_drop)
  +                            else:
  +                                wp.atomic_add(s.peer_u_drop_f32_v386, e, u_drop)
  +                        # Giữ bộ đếm raw để audit telemetry (KHÔNG dùng trực tiếp làm reward)
  +                        gain_counts = wp.max(0, int(np_v) - int(prev_pmax_f / inv_scale)) + wp.max(0, int(nn_v) - int(prev_nmax_f / inv_scale))
  +                        if gain_counts > 0:
  +                            if rx == dims.gcs_id:
  +                                wp.atomic_add(s.gcs_max_gain_v364, e, gain_counts)
  +                            else:
  +                                wp.atomic_add(s.peer_max_gain_v364, e, gain_counts)
  ```
  - `scripts/gpu/train_joint_radio_v345.py:86` & `scripts/gpu/train_one_hop_power_v365.py:358-361`: Truyền `delta['gcs_u_drop_f32_v386']` thay cho `delta['gcs_max_gain_v364']` vào shaping, đồng thời đặt hệ số peer gossip mặc định về `0.0` (chỉ thưởng thông tin thực sự về tới GCS):
  ```diff
  --- a/scripts/gpu/train_joint_radio_v345.py
  +++ b/scripts/gpu/train_joint_radio_v345.py
  @@ -83,5 +83,6 @@
           avoidable_energy=torch.clamp(radio_energy-idle,min=0.)
  -    shaping = 2.*novel_entries + .2*peer_novel_entries - 10.*avoidable_energy - .02*tries
  +    # V386: novel_entries là độ giảm bất định thực tại GCS (bị chặn <= 1.0/ô);
  +    # xóa thưởng peer gossip vô điều kiện (chống 5x gossip-farming).
  +    shaping = 2.*novel_entries - 10.*avoidable_energy - .02*tries
  ```
- **Phân tích Edge-Case:**
  - Hover 1000 bước trên 1 ô ($m_f = 0.8$): bước 1 cho $\Delta m(\Theta) = 0.8$, bước 2 cho $0.16$, bước 3 cho $0.032$, ..., tổng vô hạn hội tụ về đúng `1.0` ($\implies$ thưởng tối đa `2.0` mỗi ô, không thể vượt `+22.0` cho 11 ô trong FoV thay vì `+32,990.0`).
  - Phân mảnh 3 gói `(1, 2, 3)` vs 1 gói `(3)`: nhờ tính chất telescoping $\sum (m(\Theta_{k-1}) - m(\Theta_k)) = m(\Theta_0) - m(\Theta_3)$, tổng thưởng **bất biến tuyệt đối** với phân mảnh gói.
- **Bộ test hồi quy độc lập (`tests/v385_w5/test_c01_bounded_gcs_potential.py`):**
  - Chạy kịch bản 1 UAV bay treo 500 bước trên cùng 11 ô gần GCS và phát đều đặn sang cả GCS và 5 peer: khẳng định tổng `gcs_u_drop_f32_v386 <= 11.0 + 1e-4` và tổng shaping reward bị chặn `< 25.0` (nhỏ hơn nhiều so với trần nhiệm vụ `+12,615.0`), đồng thời kiểm tra tổng `u_drop` của chuỗi gói `(1, 2, 3)` bằng chuỗi 1 gói `(3)` trong sai số `< 1e-6`.

---

### `V385-W5-C02` — Chốt Vĩnh viễn Một Chiều (`ever_crossed`) & Ràng buộc `truth[e, c]` cho `r2` trong `mission_v288.py`
- **Mức độ ưu tiên:** P0 (CRITICAL — `ACTIVE_NEIGHBOR82`, `OPEN_UNFIXED_FROM_V382`)
- **Phân tích gốc rễ & Bất biến toán học cần khôi phục:**
  - Trong `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:78-81`, `above[e, c]` bị reset về `0` mỗi khi $m(F)$ tụt dưới `threshold` (`0.95`), và không kiểm tra `truth[e, c] != 0`. Một chuỗi nhiễu 8 tick trên 1 ô trống (`truth == 0`) có thể rút `+40.0` điểm từ `r2`.
  - **Bất biến toán học cần khôi phục (Zhang 2024 Eq. 28–30):** Với mỗi ô $c$ trong 1 episode, phần thưởng phát hiện mục tiêu `r2` thỏa:
    $$\sum_{t=0}^{T} r_{2, c}(t) \le \omega_2 \cdot \mathbb{I}[\text{truth}(c) = 1] \implies \sum_{c=0}^{399}\sum_{t=0}^{T} r_{2, c}(t) \le \omega_2 \cdot N_{\text{targets}}$$
    Không bao giờ phát thưởng `r2` cho ô trống (`truth == 0`) và không bao giờ phát thưởng quá 1 lần trên cùng 1 mục tiêu thật.
- **Thiết kế bản vá triệt để (Root-Cause Fix):**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py`:
  ```diff
  --- a/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
  +++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
  @@ -48,14 +48,15 @@
       @wp.kernel
       def _compute_zhang_reward_v288(net: NetworkBuffersV67,
                                      prev_u: wp.array2d(dtype=wp.float32),
  -                                   above: wp.array2d(dtype=wp.uint8),
  +                                   ever_crossed: wp.array2d(dtype=wp.uint8),
  +                                   truth: wp.array2d(dtype=wp.uint8),
                                      deltas: wp.array2d(dtype=wp.float32),
                                      crossings: wp.array2d(dtype=wp.uint8),
                                      blocked: wp.array(dtype=wp.uint8),
                                      failed: wp.array(dtype=wp.uint8),
                                      logmf: float,logme:float,threshold:float,
                                      zhang_max: int):
  @@ -76,6 +77,7 @@
           deltas[e,c]=prev_u[e,c]-ds[2]
           prev_u[e,c]=ds[2]
           currently_above=ds[0]>=threshold
  -        if currently_above and above[e,c]==wp.uint8(0):
  -            crossings[e,c]=wp.uint8(1)
  -        above[e,c]=wp.uint8(1) if currently_above else wp.uint8(0)
  +        # Chốt vĩnh viễn 1 chiều trong suốt episode và chỉ thưởng trên mục tiêu thật
  +        if currently_above and ever_crossed[e,c]==wp.uint8(0) and truth[e,c]!=wp.uint8(0):
  +            crossings[e,c]=wp.uint8(1)
  +            ever_crossed[e,c]=wp.uint8(1)
  ```
- **Phân tích Edge-Case:**
  - Ô thật (`truth == 1`) dao động $(2,0) \to (2,1) \to (3,1) \to (3,2) \to (4,2)$: `crossings` chỉ bật `1` đúng 1 lần tại $(2,0)$, các lần sau `ever_crossed == 1` nên bị khóa cứng.
  - Ô trống (`truth == 0`) vượt ngưỡng `0.95` do nhiễu cảm biến: `crossings == 0` (0 điểm `r2`, tránh khuyến khích FP-farming).
  - Reset episode: `ever_crossed[e, :]` được xóa sạch về `0` trong `reset_zhang_reward_v288`.
- **Bộ test hồi quy độc lập (`tests/v385_w5/test_c02_latched_ground_truth_r2.py`):**
  - Chạy trực tiếp `_compute_zhang_reward_v288` trên Warp với chuỗi 8 tick phản ví dụ `(2,0)->(2,1)->(3,1)->(3,2)->(4,2)->(4,3)->(5,3)` trên (a) ô `truth=1` và (b) ô `truth=0`: khẳng định tổng `r2` trên ô (a) bằng đúng `10.0` (không phải `40.0`), và trên ô (b) bằng đúng `0.0`.

---

### `V385-W5-C03` — Khử Omniscient Global Fusion trong `mission_v288.py`, Khử Double-Counting `r2` & Bổ sung Reset Ô Xue Eq. (12)
- **Mức độ ưu tiên:** P0 (CRITICAL — `ACTIVE_NEIGHBOR82`, `OPEN_UNFIXED_FROM_V382`)
- **Phân tích gốc rễ & Bất biến toán học cần khôi phục:**
  - `mission_v288.py:64-74` duyệt `net.ledger_pos[e, u, u, c]` (sổ cái nội bộ từng UAV) thay vì `net.ledger_pos[e, gcs_id, u, c]` (sổ cái đã thực sự truyền qua mạng 802.11b/Neighbor82 về GCS), khiến đội UAV giữ im lặng hoàn toàn (`0 gói DATA`) vẫn nhận tới `+12,150.0` điểm (`26.13×` thưởng giao hàng GCS). Đồng thời `components[e, 1] += r2` cộng chồng lên thưởng giao mục tiêu GCS đã tính trong `_reward_v79`, và không đặt lại/gỡ mục tiêu đã xác nhận theo Xue (2026) Eq. (12).
  - **Bất biến toán học cần khôi phục (Network-Coupled Mission Reward):**
    1. Trong chế độ mạng (`use_gcs_ledger_only = 1`, mặc định cho Neighbor82 & DSDV), mọi phần thưởng nhận thức `r1` và phát hiện `r2` phải đọc từ sổ cái của **GCS** (`rx = dims.gcs_id`): nếu mạng truyền `0` gói về GCS, `r1 == 0.0` và `r2 == 0.0`.
    2. Loại bỏ cộng đúp: khi `mission_v288` chạy trên `gcs_id`, tắt thưởng giao lặp trùng chức năng trong `_reward_v79` (hoặc tách rõ kênh: `r1` = giảm bất định tại GCS, `r2` = xác nhận mục tiêu thật tại GCS đúng 1 lần; không cộng 2 lần cùng 1 sự kiện xác nhận).
    3. Tuân thủ Xue (2026) Eq. (12): khi một mục tiêu thật được GCS xác nhận (`ever_crossed` vừa chuyển `0 -> 1`) và `xue_clear_confirmed_target != 0`, đánh dấu `target_cleared[e, c] = 1` để dừng tiếp nhận bằng chứng cũ của mục tiêu đã giải quyết.
- **Thiết kế bản vá triệt để (Root-Cause Fix):**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py`:
  ```diff
  --- a/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
  +++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
  @@ -55,15 +55,18 @@
                                      blocked: wp.array(dtype=wp.uint8),
                                      failed: wp.array(dtype=wp.uint8),
                                      logmf: float,logme:float,threshold:float,
  -                                   zhang_max: int):
  +                                   zhang_max: int,
  +                                   gcs_id: int,
  +                                   use_gcs_ledger_only: int,
  +                                   target_cleared: wp.array2d(dtype=wp.uint8),
  +                                   xue_clear_confirmed: int):
           e,c=wp.tid()
           deltas[e,c]=0.0
           crossings[e,c]=wp.uint8(0)
           if blocked[e]!=wp.uint8(0) or failed[e]!=wp.uint8(0):
               return
           p=float(0.0)
           n=float(0.0)
           for u in range(N_UAV):
  -            if net.ledger_gen[e,u,u,c] >= 0:
  -                plus=float(net.ledger_pos[e,u,u,c])
  -                minus=float(net.ledger_neg[e,u,u,c])
  +            rx = gcs_id if use_gcs_ledger_only != 0 else u
  +            if net.ledger_gen[e,rx,u,c] >= 0:
  +                plus=float(net.ledger_pos[e,rx,u,c])
  +                minus=float(net.ledger_neg[e,rx,u,c])
  @@ -80,4 +83,7 @@
           if currently_above and ever_crossed[e,c]==wp.uint8(0) and truth[e,c]!=wp.uint8(0):
               crossings[e,c]=wp.uint8(1)
               ever_crossed[e,c]=wp.uint8(1)
  +            if xue_clear_confirmed != 0:
  +                target_cleared[e, c] = wp.uint8(1)
  ```
  - Trong `scripts/gpu/radio_listen_world_v345.py:72, 79`: bật `use_gcs_ledger_only = 1` cho mọi cấu hình mạng và tắt phần thưởng xác nhận trùng lặp trong `_reward_v79` (`confirm_bonus_v79 = 0.0` khi `use_zhang_v288_gcs_reward=True`) để đảm bảo mỗi mục tiêu thật chỉ được thưởng đúng 1 lần tại GCS.
- **Phân tích Edge-Case:**
  - Kịch bản im lặng vô tuyến (`chosen == 0` toàn bộ 100 bước): `net.ledger_gen[e, gcs_id, :, :] == -1` $\implies$ `r1 == 0.0`, `r2 == 0.0`, triệt tiêu hoàn toàn phần thưởng miễn phí `+12,150.0`.
  - Chế độ so sánh không mạng thuần Zhang (2024) (`use_gcs_ledger_only = 0`): vẫn chạy được bằng cờ cấu hình tường minh khi cần ablation.
- **Bộ test hồi quy độc lập (`tests/v385_w5/test_c03_network_coupled_gcs_reward.py`):**
  - Chạy world Neighbor82 với tất cả 6 UAV ép `chosen = 0` (im lặng) trong 30 bước trong khi UAV bay qua các mục tiêu thật: khẳng định `r1 == 0.0` và `r2 == 0.0` ở mọi bước dù sổ cái tự thân `ledger_pos[e, u, u, c] > 0`.
  - Bật phát DATA về GCS: khẳng định `r1 > 0` chỉ xảy ra đúng ở bước gói DATA cập bến GCS, và mỗi mục tiêu thật được thưởng `r2` đúng 1 lần (không cộng đúp với `_reward_v79`).

---

### `V385-W5-C04` — Sửa Cơ Chế Miễn Trừ IDLE V385 (`radio_idle_baseline_j`): Tính Đúng Per-UAV trên `listen_s`, Chống Bù Chéo 250 ms & Ghi Manifest
- **Mức độ ưu tiên:** P0 (HIGH — `ACTIVE_NEIGHBOR82`, `NEW_REGRESSION`)
- **Phân tích gốc rễ & Bất biến toán học cần khôi phục:**
  - Trong `radio_energy_v383.py:39-44`, năng lượng thực tế của mỗi UAV $u$ đang sống khi `debit_actual_radio_v383` chạy gồm:
    $$E_{\text{radio}, u} = E_{\text{TX}, u} + \underbrace{P_{\text{idle}} \cdot t_{\text{listen}, u}}_{\text{unavoidable IDLE}} + \underbrace{(P_{\text{rx}} - P_{\text{idle}}) \cdot t_{\text{decoded}, u}}_{\text{RX excess}}$$
    với $t_{\text{listen}, u} = \max(0, \Delta t - t_{\text{tx}, u})$.
  - Tuy nhiên `train_one_hop_power_v365.py:356` tính `idle_baseline = active.sum(-1) * idle_w * dt_s` theo mặt nạ **trước bước** và nhân với **toàn bộ `dt_s`** thay vì `listen_s`, rồi trừ ở tầng world-sum (`clamp(sum_u E_radio_u - sum_u idle_w * dt_s, 0)`). Lỗi này gây ra 4 hệ quả nghiêm trọng:
    1. **Chiết khấu TX 20–32%** (thậm chí chi phí biên âm nếu $P_{\text{idle}} > P_{\text{TX,DC}}$) vì khi UAV phát `tx_s`, phần `idle_w * tx_s` không bị debit ở `listen_j` nhưng vẫn bị trừ ở `idle_baseline`.
    2. **Bù chéo 250 ms TX miễn phí** khi 1 UAV retire giữa bước (được đếm vào `active` đầu bước nhưng không bị debit ở `radio_energy_v383.py:19`).
    3. `radio_idle_baseline_exempt_j` vẫn cộng trên bước `failed` dù `shaping = 0`.
    4. `train_joint_radio_v345.py:189-190` quên truyền `radio_idle_baseline_j`, và `effective_runtime_manifest_v378.py:55-91` thiếu metadata về IDLE exemption & trọng số shaping.
  - **Bất biến toán học cần khôi phục (Exact Per-UAV Avoidable Radio Energy):**
    Với mỗi UAV $u$ thực sự được debit trong `debit_actual_radio_v383`, năng lượng vô tuyến có thể tránh được (avoidable) phải đúng bằng:
    $$E_{\text{avoidable}, u} = E_{\text{TX}, u} + (P_{\text{rx}} - P_{\text{idle}}) \cdot t_{\text{decoded}, u} = E_{\text{radio}, u} - E_{\text{idle\_exact}, u}$$
    trong đó $E_{\text{idle\_exact}, u} = P_{\text{idle}} \cdot t_{\text{listen}, u}$ (và bằng `0` nếu UAV đã chết/retire trước khi debit). Khi đó:
    $$\frac{\partial E_{\text{avoidable}, u}}{\partial t_{\text{tx}, u}} = P_{\text{TX,DC}} > 0 \quad \text{(0\% chiết khấu, 0\% bù chéo giữa các UAV!)}$$
- **Thiết kế bản vá triệt để (Root-Cause Fix):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py`: Xuất trực tiếp `net.radio_idle_exact_j[e, u]` (chính xác phần `idle_w * listen_s` đã thực sự debit cho từng UAV sống):
  ```diff
  --- a/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
  +++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
  @@ -14,6 +14,7 @@
       e,u=wp.tid()
       actual[e,u]=0.0
       net.radio_listen_energy_j[e,u]=0.0
  +    net.radio_idle_exact_j[e,u]=0.0
       if blocked[e]!=wp.uint8(0):
           return
  @@ -39,8 +40,10 @@
           listen_s=wp.max(0.0,dt_s-float(total_us)*1.e-6)
           decoded_s=wp.min(listen_s,wp.max(0.0,float(net.rx_decoded_airtime_us[e,u])*1.e-6))
  -        listen_j=idle_w*listen_s+(rx_w-idle_w)*decoded_s
  +        idle_only_j=idle_w*listen_s
  +        listen_j=idle_only_j+(rx_w-idle_w)*decoded_s
  +        net.radio_idle_exact_j[e,u]=idle_only_j
           net.radio_listen_energy_j[e,u]=listen_j
           joules+=listen_j
  ```
  - `scripts/gpu/train_joint_radio_v345.py`: Thêm helper `_exact_idle_baseline_j_per_world(world)` đọc tổng per-world của `net['radio_idle_exact_j'][:, :6]` (chỉ những UAV thực sự được debit trên đúng `listen_s`), đồng thời truyền vào dòng `189-190`:
  ```diff
  --- a/scripts/gpu/train_joint_radio_v345.py
  +++ b/scripts/gpu/train_joint_radio_v345.py
  @@ -69,6 +69,13 @@
       return energy
   
  +def _exact_idle_baseline_j_per_world(world):
  +    idle_u = wp.to_torch(world.network.data['radio_idle_exact_j'])[:, :6].to(torch.float32)
  +    idle_w = idle_u.sum(-1)
  +    if not bool(torch.isfinite(idle_w).all()) or bool((idle_w < 0).any()):
  +        raise RuntimeError('Invalid exact radio idle baseline joules')
  +    return idle_w
  @@ -188,4 +195,5 @@
  +        idle_baseline=_exact_idle_baseline_j_per_world(world)
           reward=_reward_from_novel_gcs_evidence_v362(mission,novel,peer,radio_energy,tries,
  -              failed=wp.to_torch(world.buffers['failed']))
  +              failed=wp.to_torch(world.buffers['failed']),radio_idle_baseline_j=idle_baseline)
  ```
  - `scripts/gpu/train_one_hop_power_v365.py:354-361`: Dùng `_exact_idle_baseline_j_per_world(world)` và chỉ cộng `radio_idle_baseline_exempt_j` trên các world không `failed`:
  ```diff
  --- a/scripts/gpu/train_one_hop_power_v365.py
  +++ b/scripts/gpu/train_one_hop_power_v365.py
  @@ -354,8 +354,10 @@
  -        idle_baseline=active.to(torch.float32).sum(-1)*float(idle_power_w*world.params.dt_s)
  -        sum_fields['radio_idle_baseline_exempt_j']+=float(idle_baseline.sum())
  +        idle_baseline=_exact_idle_baseline_j_per_world(world)
  +        failed_t=wp.to_torch(world.buffers['failed'])
  +        exempt_logged=torch.where(failed_t==0,idle_baseline,torch.zeros_like(idle_baseline))
  +        sum_fields['radio_idle_baseline_exempt_j']+=float(exempt_logged.sum())
           reward=_reward_from_novel_gcs_evidence_v362(mission,
               torch.as_tensor(delta['gcs_u_drop_f32_v386'],dtype=torch.float32),
               torch.as_tensor(delta['peer_u_drop_f32_v386'],dtype=torch.float32),joules,tries,
  -            failed=wp.to_torch(world.buffers['failed']),radio_idle_baseline_j=idle_baseline)
  +            failed=failed_t,radio_idle_baseline_j=idle_baseline)
  ```
  - `scripts/gpu/effective_runtime_manifest_v378.py:70-77`: Ghi bổ sung vào `resolved_semantics`: `'radio_idle_exemption_mode': 'exact_per_uav_listen_s'`, `'shaping_gcs_weight': 2.0`, `'shaping_peer_weight': 0.0`, `'shaping_avoidable_energy_weight': -10.0`, `'shaping_retry_weight': -0.02`.
- **Phân tích Edge-Case:**
  - UAV 0 retire giữa bước (trước `debit_actual_radio_v383`): `net.radio_idle_exact_j[e, 0] == 0.0` $\implies$ không tặng `0.20 J` (250 ms TX miễn phí) cho 5 UAV còn lại.
  - `idle_w = 0.8 W > P_TX_DC = 0.625 W`: `E_avoidable = E_TX + (rx_w - idle_w) * decoded_s = 0.625 * tx_s >= 0` luôn dương tuyến tính với `tx_s`, không bao giờ có chi phí biên âm.
  - Bước `failed == 1`: `exempt_logged == 0.0`, khớp 100% với `shaping == 0.0`.
- **Bộ test hồi quy độc lập (`tests/v385_w5/test_c04_exact_idle_exemption.py`):**
  - Test 1 (No TX Discount): UAV sống phát `tx_s = 0.01 s` ở `0.025 W` ($P_{\text{DC}} = 0.625\text{ W}$) với `idle_w = 0.2 W` và `idle_w = 0.8 W`: khẳng định `radio_energy - idle_baseline == pytest.approx(0.00625, abs=1e-6)` ở cả hai mức `idle_w` (0% chiết khấu).
  - Test 2 (No Cross-UAV Subsidy on Mid-Step Retirement): 6 UAV sống đầu bước, UAV 0 bị set `battery = 0` trước `debit_actual_radio_v383`, 5 UAV còn lại mỗi chiếc phát `40 ms` ở `100 mW`: khẳng định `avoidable_energy == pytest.approx(5 * 0.04 * 1.0, abs=1e-5)` (`0.200 J`, phạt `-2.00`, không phải `0.00`).
  - Test 3 (`train_joint_radio_v345` & manifest): chạy 2 bước `run_joint_radio_cpu_v345` với toàn bộ UAV im lặng, khẳng định `avoidable_energy == 0.0` (không phạt chết sớm `-12.0/step`) và manifest chứa đủ các khóa shaping/exemption.

---

## 3. Nhóm Lỗi Episode Metrics, AoI-DS, Actor Observations & POMDP Privacy (`V385-W5-C05` – `V385-W5-C11`)

### `V385-W5-C05` — Sửa Hồi Quy trong `one_hop_episode_metrics_v383.py`: Dùng `gcs_tp_active`/`gcs_fp`, Mẫu số Riêng Per-Key & Bổ Sung KPI Đầy Đủ
- **Mức độ ưu tiên:** P1 (HIGH — `ACTIVE_NEIGHBOR82`, `NEW_REGRESSION`)
- **Phân tích gốc rễ & Bất biến toán học cần khôi phục:**
  - Trong `scripts/gpu/one_hop_episode_metrics_v383.py:13-38`:
    1. Đọc `b['gcs_tp']` và `b['gcs_fp_ever']` (cờ chốt vĩnh viễn) thay vì trạng thái active cuối episode `b['gcs_tp_active']` và `b['gcs_fp']` như `_reward_v79` và `episode_metrics_v87.py`, tạo mâu thuẫn khi niềm tin rơi dưới ngưỡng xác nhận trước khi kết thúc episode.
    2. Bỏ qua cộng giá trị `None` (khi `targets == 0`) vào `state['totals'][key]` nhưng lại chia cho tổng số episode `n = state['episodes']`, làm lệch `-50%` khi 1/2 episode có `None`.
    3. Thiếu các KPI khoa học cốt lõi: `mean_aoi_s`, `team_coverage_pct`, `gcs_delivered_coverage_pct`, `safety_failed`, `mission_success`.
  - **Bất biến thống kê cần khôi phục:** Với mỗi khóa KPI $k$, trung bình chỉ được tính trên tập các episode hợp lệ $V_k = \{i : x_{i,k} \neq \text{None}\}$:
    $$\bar{x}_k = \begin{cases} \dfrac{1}{|V_k|}\sum_{i \in V_k} x_{i,k}, & |V_k| > 0 \\ \text{None}, & |V_k| = 0 \end{cases}$$
    và `mission_success == (tp_active >= targets and targets > 0 and not safety_failed)`.
- **Thiết kế bản vá triệt để (Root-Cause Fix):**
  - `scripts/gpu/one_hop_episode_metrics_v383.py`:
  ```diff
  --- a/scripts/gpu/one_hop_episode_metrics_v383.py
  +++ b/scripts/gpu/one_hop_episode_metrics_v383.py
  @@ -3,37 +3,70 @@
   import numpy as np
   
   def new_episode_state(envs):
  -    return dict(returns=[0.0]*envs,episodes=0,totals={},termination_reasons={},recent=[])
  +    return dict(returns=[0.0]*envs,episodes=0,totals={},counts={},termination_reasons={},recent=[])
   
   def capture_completed_episodes(world,reward,state):
       b=world.buffers
       returns=np.asarray(state['returns'],dtype=np.float64)+reward.detach().cpu().numpy()
       done=b['done'].numpy().astype(bool)
  +    net_data=world.network.data
  +    now_s=net_data['now'].numpy().astype(np.float64)*1e-6
  +    gcs_latest=net_data['gcs_latest'].numpy()
  +    gcs_last_rx_s=net_data['gcs_last_rx_us'].numpy().astype(np.float64)*1e-6
  +    ledger_gen=net_data['ledger_gen'].numpy()
  +    n_uav=int(world.network.dims.n_uav)
  +    gcs_id=int(world.network.dims.gcs_id)
       for e in np.flatnonzero(done):
  -        targets=int(b['truth'].numpy()[e].sum())
  -        tp=int(b['gcs_tp'].numpy()[e].sum())
  +        truth_e=b['truth'].numpy()[e].astype(bool)
  +        targets=int(truth_e.sum())
  +        tp_active=int((b['gcs_tp_active'] if 'gcs_tp_active' in b else b['gcs_tp']).numpy()[e].sum())
  +        fp_active=int((b['gcs_fp'] if 'gcs_fp' in b else b['gcs_fp_ever']).numpy()[e].sum())
  +        safety_failed=bool(b['failed'].numpy()[e]!=0)
  +        # AoI trung bình trên các ô đã từng được GCS nhận mẫu
  +        known_mask=gcs_latest[e]>=0
  +        mean_aoi_s=float(np.mean(np.maximum(0.0,now_s[e]-gcs_latest[e][known_mask]*float(world.params.dt_s)))) if np.any(known_mask) else None
  +        # Độ phủ đội hình (bất kỳ UAV nào đã cảm biến) vs độ phủ đã giao về GCS
  +        team_known=np.any(ledger_gen[e,:n_uav,:,:]>=0,axis=(0,1))
  +        gcs_known=np.any(ledger_gen[e,gcs_id,:n_uav,:]>=0,axis=0)
  +        n_cells=int(team_known.size)
  +        team_cov_pct=100.0*float(team_known.sum())/n_cells if n_cells else None
  +        gcs_cov_pct=100.0*float(gcs_known.sum())/n_cells if n_cells else None
  +        mission_success=float(targets>0 and tp_active>=targets and not safety_failed)
           record=dict(world=int(e),episode_id=int(b['episode_id'].numpy()[e]),
               length_steps=int(b['episode_step'].numpy()[e]),
  -            return_=float(returns[e]),gcs_true_positives=tp,
  -            gcs_false_positives=int(b['gcs_fp_ever'].numpy()[e].sum()),
  -            target_coverage=tp/targets if targets else None,
  +            return_=float(returns[e]),gcs_true_positives=tp_active,
  +            gcs_false_positives=fp_active,
  +            target_coverage=tp_active/targets if targets else None,
  +            mean_aoi_s=mean_aoi_s,
  +            team_coverage_pct=team_cov_pct,
  +            gcs_delivered_coverage_pct=gcs_cov_pct,
  +            safety_failed=float(safety_failed),
  +            mission_success=mission_success,
               termination_reason=int(b['termination_reason'].numpy()[e]),
               terminated=bool(b['terminated'].numpy()[e]),truncated=bool(b['truncated'].numpy()[e]))
           record['return']=record.pop('return_')
           state['episodes']+=1
  -        for key in ('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage'):
  +        for key in ('length_steps','return','gcs_true_positives','gcs_false_positives',
  +                    'target_coverage','mean_aoi_s','team_coverage_pct',
  +                    'gcs_delivered_coverage_pct','safety_failed','mission_success'):
               if record[key] is not None:
                   state['totals'][key]=state['totals'].get(key,0.0)+record[key]
  +                state['counts'][key]=state['counts'].get(key,0)+1
           reason=str(record['termination_reason'])
           state['termination_reasons'][reason]=state['termination_reasons'].get(reason,0)+1
           state['recent'].append(record)
           state['recent']=state['recent'][-32:]
           returns[e]=0.0
       state['returns']=returns.tolist()
   
   def episode_summary(state):
       n=state['episodes']
  +    counts=state.get('counts',{})
       return dict(episodes=n,
  -        **{'mean_'+key:(total/n if n else None) for key,total in state['totals'].items()},
  +        **{'mean_'+key:(total/counts[key] if counts.get(key,0)>0 else None) for key,total in state['totals'].items()},
  +        valid_episode_counts=dict(counts),
           termination_reasons=dict(state['termination_reasons']),recent_episodes=list(state['recent']),
           scope='training rollouts; no held-out evaluation',recent_episode_limit=32)
  ```
- **Phân tích Edge-Case:**
  - `ep1(targets=15, tp_active=15 -> 1.0)` và `ep2(targets=0 -> None)`: `counts['target_coverage'] == 1`, `mean_target_coverage == 1.0` (không bị tụt xuống `0.50`).
  - Episode giao đủ `15/15` mục tiêu nhưng `safety_failed == True`: `mission_success == 0.0`.
  - Checkpoint cũ không có khóa `'counts'`: `.get('counts', {})` xử lý an toàn.
- **Bộ test hồi quy độc lập (`tests/v385_w5/test_c05_episode_metrics_v383.py`):**
  - Chạy `capture_completed_episodes` trên 2 env kết thúc: env 0 có `targets=15, gcs_tp=15, gcs_tp_active=10, gcs_fp=0, gcs_fp_ever=2, failed=0`; env 1 có `targets=0, failed=1`.
  - Khẳng định `summary['mean_gcs_true_positives'] == 5.0` (trung bình `(10+0)/2`, dùng `gcs_tp_active`), `summary['mean_gcs_false_positives'] == 0.0` (dùng `gcs_fp`), `summary['mean_target_coverage'] == pytest.approx(10/15)`, `summary['mean_mission_success'] == 0.0`, và có đủ `mean_aoi_s`, `mean_team_coverage_pct`, `mean_gcs_delivered_coverage_pct`.

---

### `V385-W5-C06` — Khôi Phục Xue (2026) AoI-DS Eq. (9) (Chiết Khấu Khối Tin Shafer), Gỡ Khóa `ds_aoi_eta=0.0` & Sửa Hardcode `aoi_ewma=True`
- **Mức độ ưu tiên:** P1 (HIGH — `ACTIVE_NEIGHBOR82`, `OPEN_UNFIXED_FROM_V382`)
- **Phân tích gốc rễ & Bất biến toán học cần khôi phục:**
  - `mission_v79_parameters.py:15-16` cấm `zhang_max_fusion_v364` kết hợp với `ds_aoi_eta > 0.0`, khiến toàn bộ production `ACTIVE_NEIGHBOR82` tắt hẳn suy giảm độ tươi AoI (`ds_aoi_eta = 0.0`).
  - `mission_v79.py:144` hardcode `aoi_ewma=True`, ép `mac_delivery_v383.py:156-162` luôn đi vào nhánh `if gen > old_g:` (chỉ giữ bản ghi mới nhất theo `gen`) ngay cả khi `static_raw_count=True` (nơi lẽ ra phải chạy nhánh `else:` lấy max monotone theo `np_v`/`nn_v`).
  - Trong `dempster_shafer.py:69-91`, count-aging chiết khấu số đếm $p' = p\psi \implies m'(F) = 1 - (1-m_f)^{p\psi}$ thay vì chiết khấu khối tin Shafer theo **Xue (2026) Eq. (9)**:
    $$m'(F) = \psi \cdot m(F), \quad m'(E) = \psi \cdot m(E), \quad m'(\Theta) = 1 - \psi + \psi \cdot m(\Theta), \quad \psi = e^{-\eta \Delta t} \in (0, 1]$$
    Sai lệch lên tới `+80.8%` đến `+127.6%`.
- **Thiết kế bản vá triệt để (Root-Cause Fix):**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:144`: Đồng bộ cờ `aoi_ewma = (not bool(params.static_raw_count))` thay vì hardcode `True`.
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py:15-16`: Cho phép `zhang_max_fusion_v364=True` kết hợp với `ds_aoi_eta > 0.0` khi dùng chiết khấu Shafer Eq. (9) sau bước gộp MAX (`xue_shafer_discount=True`), chỉ chặn tổ hợp phi lý `static_raw_count=True` đi kèm `aoi_ewma=True`:
  ```diff
  --- a/research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py
  +++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py
  @@ -13,4 +13,7 @@
  -        if self.zhang_max_fusion_v364 and (not self.static_raw_count or self.ds_aoi_eta != 0.0):
  -            raise ValueError("V364 Zhang Eq16 MAX requires nondecaying raw cumulative DS sensor counts")
  +        if self.ds_aoi_eta < 0.0:
  +            raise ValueError("ds_aoi_eta must be nonnegative")
  +        if self.zhang_max_fusion_v364 and (not self.static_raw_count) and (not getattr(self, "xue_shafer_discount", True)):
  +            raise ValueError("Non-static Zhang MAX fusion requires Xue Eq.(9) Shafer discounting")
  ```
  - `research/zhang_xue/src/zhang_xue/belief/dempster_shafer.py` & `mission_v79_ds.py`: Bổ sung hàm chuẩn `_shafer_discount_v386(mass, age_s, eta)`:
  ```python
  def shafer_discount_xue_eq9(mt: float, me: float, mu: float, age_s: float, eta: float) -> tuple[float, float, float]:
      if eta <= 0.0 or age_s <= 0.0:
          return (mt, me, mu)
      psi = math.exp(-eta * age_s)
      mt_d = psi * mt
      me_d = psi * me
      mu_d = 1.0 - mt_d - me_d  # == (1 - psi) + psi * mu, bảo toàn simplex chính xác
      return (mt_d, me_d, mu_d)
  ```
  Áp dụng đồng nhất hàm chiết khấu Shafer này cho cả CPU (`dempster_shafer.py`) và GPU (`_fuse_uq88_v364` / `mission_v79_ds.py`) sau phép gộp DS.
- **Phân tích Edge-Case:**
  - `eta == 0.0` hoặc `age_s <= 0.0`: `psi = 1.0`, hoàn toàn đồng nhất (bit-exact) với Zhang (2024) cổ điển.
  - `age_s -> +inf`: `psi -> 0`, khối tin hội tụ mượt về trạng thái bất định hoàn toàn `(0, 0, 1)`, bảo toàn simplex $m_T + m_E + m_\Theta = 1$.
- **Bộ test hồi quy độc lập (`tests/v385_w5/test_c06_xue_eq9_shafer_discount.py`):**
  - Kiểm tra định lượng với $m_f = 0.80, \eta = 0.02$:
    - $N_+ = 1, \Delta t = 100\text{ s}$: cả CPU và GPU trả về $m'(F) = 0.80 \cdot e^{-2} = \mathbf{0.108268}$ (sai số `< 1e-6`, loại bỏ sai lệch `0.1957`).
    - $N_+ = 3, \Delta t = 50\text{ s}$: cả CPU và GPU trả về $m'(F) = (1 - 0.2^3) e^{-1} = \mathbf{0.364936}$ (sai số `< 1e-6`, loại bỏ sai lệch `0.8307`).
  - Kiểm tra `world.network.dims.aoi_ewma == (0 if params.static_raw_count else 1)`.

---

### `V385-W5-C07` — Mở Rộng Quan Sát DS Cục Bộ từ 1 Ô sang Lưới 3×3 + 4 Hướng Biên Cục Bộ (`zhang_local_ds_v280.py`)
- **Mức độ ưu tiên:** P1 (HIGH — `ACTIVE_NEIGHBOR82`, `OPEN_UNFIXED_FROM_V382`)
- **Phân tích gốc rễ & Bất biến toán học cần khôi phục:**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py:33-41` chỉ xuất `(m_F, m_U)` của duy nhất 1 ô `cid = cy * 20 + cx` dưới bụng UAV (`0.25%` bản đồ), khiến Actor MLP không thể phân biệt hướng nào quanh mình chưa được quét.
  - **Bất biến Dec-POMDP cần khôi phục:** Mọi đặc trưng không gian bổ sung đều phải đọc **tuyệt đối từ sổ cái cục bộ của chính UAV `u`** (`rx = u`, bao gồm tự cảm biến + dữ liệu đã nhận hợp lệ qua radio từ peer), **tuyệt đối không** đọc sổ cái của đồng đội hay GCS.
- **Thiết kế bản vá triệt để (Root-Cause Fix):**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py`: Bổ sung kernel `_local_ds_patch3x3_frontier_v386` (bật qua cấu hình schema mới `local_ds_patch_v386=True`, giữ fallback 2D cũ khi load checkpoint legacy):
    - Trích xuất cửa sổ `3×3` quanh `(cx, cy)` (9 ô $\times$ 2 kênh `(m_F, m_U)` = 18 chiều; ô ngoài biên bản đồ gán `(0.0, 0.0)` — đã biết là ngoài vùng).
    - Tính trung bình độ bất định $m_U$ trên 4 góc phần tư cục bộ (`Đông, Tây, Nam, Bắc`, 4 chiều) hoàn toàn từ sổ cái `rx = u` để dẫn đường khám phá (frontier guidance).
  ```python
  @wp.kernel
  def _local_ds_patch3x3_frontier_v386(
      net: NetworkBuffersV67, dims: SimDimsV67,
      pos: wp.array3d(dtype=wp.float32),
      out: wp.array3d(dtype=wp.float32),  # shape (E, N_UAV, 22): 18 patch + 4 quadrants
      logmf: float, logme: float, zhang_max: int, eta: float, now_step: int, dt_s: float,
  ):
      e, u = wp.tid()
      cx = int(wp.clamp(wp.floor(pos[e, u, 0] / 50.0), 0.0, 19.0))
      cy = int(wp.clamp(wp.floor(pos[e, u, 1] / 50.0), 0.0, 19.0))
      # 1) 3x3 local patch (18 dims)
      slot = int(0)
      for dy in range(-1, 2):
          for dx in range(-1, 2):
              nx = cx + dx
              ny = cy + dy
              if 0 <= nx < 20 and 0 <= ny < 20:
                  cid = ny * 20 + nx
                  mass = _fuse_uq88_v364(net, dims, e, u, cid, logmf, logme, zhang_max, eta, now_step, dt_s)
                  out[e, u, slot] = mass[0]
                  out[e, u, slot + 1] = mass[2]
              else:
                  out[e, u, slot] = 0.0
                  out[e, u, slot + 1] = 0.0
              slot += 2
      # 2) 4-quadrant mean local uncertainty (E, W, N, S) từ sổ cái riêng rx=u
      # ... tính tổng m_U và chia số ô mỗi góc phần tư quanh (cx, cy) ...
  ```
- **Phân tích Edge-Case:**
  - UAV ở góc bản đồ `(0, 0)`: các ô `nx < 0` hoặc `ny < 0` được pad `(0.0, 0.0)` an toàn, không đọc ngoài mảng `cid`.
  - Hai thế giới đối xứng (Đông đã quét vs Tây đã quét): vector 22D khác biệt rõ rệt cả ở lưới 3×3 lẫn 4 chiều góc phần tư, giải quyết hoàn toàn hiện tượng aliasing.
- **Bộ test hồi quy độc lập (`tests/v385_w5/test_c07_local_ds_spatial_privacy.py`):**
  - Kiểm tra tính phân biệt: đặt ô `(cx+1, cy)` đã quét trong sổ cái của UAV `u` vs ô `(cx-1, cy)` đã quét $\implies$ khẳng định `||obs_east - obs_west||_2 > 0.5`.
  - Kiểm tra POMDP privacy: sửa sổ cái của UAV `v != u` và GCS mà không truyền gói tin tới `u` $\implies$ khẳng định đầu ra của `_local_ds_patch3x3_frontier_v386` cho UAV `u` thay đổi đúng bằng `0.0` (bit-exact).

---

### `V385-W5-C08` — Sửa Mẫu Số Chuẩn Hóa `obs[11..13]` cho Data-Mule & Xóa 3 Chiều Legacy `mission_mask` Mâu Thuẫn `hop_mask_v365`
- **Mức độ ưu tiên:** P1 (HIGH — `ACTIVE_NEIGHBOR82`, `OPEN_UNFIXED_FROM_V382`)
- **Phân tích gốc rễ & Bất biến toán học cần khôi phục:**
  - `mission_v79_reset_obs.py:216, 224, 238`:
    - `obs[11]` chia `dirty_cnt` cho `NUM_CELLS = 400`, nhưng khi `enable_data_mule != 0` thì `dirty_cnt` lên tới `N_UAV * NUM_CELLS = 2400`, làm bão hòa cứng ở `1.0` ngay từ `16.7%` tải.
    - `obs[12]` chia `wm_cnt` cho `(N_UAV + 1) * N_UAV * NUM_CELLS`, trong khi vòng lặp bỏ qua `dst == u` $\implies$ trần thực tế là `N_UAV * N_UAV * NUM_CELLS` (`6/7`).
    - `obs[13]` chia `rcount` cho `7.0` trong khi bỏ qua `peer == u` $\implies$ trần thực tế là `float(N_UAV)` (`6.0`).
  - `compact_actor_obs_v370.py:16-35` vẫn giữ nguyên 3 chiều legacy `mission_mask` (`[77:80]`, trong đó chiều 77 là hằng số chết `1.0`, còn chiều `[78:80]` dùng điều kiện multi-hop mâu thuẫn với `hop_mask_v365` ở 8 chiều cuối `[-8:]`).
  - **Bất biến miền giá trị quan sát:** Mọi đặc trưng tỷ lệ `obs[11..13]` phải đạt đúng miền kín $[0.0, 1.0]$ tại `0%` và `100%` dung lượng thực tế; không chứa hằng số chết phương sai 0 hoặc mặt nạ mâu thuẫn với action mask thực thi.
- **Thiết kế bản vá triệt để (Root-Cause Fix):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py`:
  ```diff
  --- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py
  +++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py
  @@ -213,13 +213,15 @@
  -        obs[e, u, 11] = wp.min(1.0, float(dirty_cnt) / float(NUM_CELLS))
  +        dirty_cap = float(N_UAV * NUM_CELLS) if dims.enable_data_mule != 0 else float(NUM_CELLS)
  +        obs[e, u, 11] = wp.min(1.0, float(dirty_cnt) / dirty_cap)
  ...
  -        obs[e, u, 12] = float(wm_cnt) / float((N_UAV + 1) * N_UAV * NUM_CELLS)
  +        obs[e, u, 12] = float(wm_cnt) / float(N_UAV * N_UAV * NUM_CELLS)
  ...
  -        obs[e, u, 13] = float(rcount) / 7.0
  +        obs[e, u, 13] = float(rcount) / float(N_UAV)
  ```
  - `scripts/gpu/compact_actor_obs_v370.py` & `scripts/gpu/one_hop_world_v365.py`: Trong schema v386 (`compact_peer_distance_v386`), loại bỏ 3 chiều legacy `mission_mask` chết/mâu thuẫn (hoặc nếu giữ kích thước ABI 90D cho checkpoint cũ thì đồng bộ `[78:80]` trực tiếp từ `hop_mask_v365`: `mask_gcs = hop_mask[..., 7]`, `mask_peer = hop_mask[..., 1:7].any(-1)`).
- **Phân tích Edge-Case:**
  - `enable_data_mule == 0`: `dirty_cap == 400.0`, giữ nguyên miền `[0, 1]`.
  - `enable_data_mule == 1` với `1200/2400` mục dirty: `obs[11] == 0.50` (thay vì bị kẹp cứng ở `1.0`).
  - Tất cả 6 hàng xóm (5 peer + 1 GCS) có tuyến hợp lệ: `obs[13] == 6.0 / 6.0 == 1.0`.
- **Bộ test hồi quy độc lập (`tests/v385_w5/test_c08_obs_normalization_and_mask_consistency.py`):**
  - Nạp `1200` mục dirty trên 6 origin với `enable_data_mule=1`: khẳng định `obs[0, 0, 11] == pytest.approx(0.5, abs=1e-5)`.
  - Đặt đủ 6 tuyến hợp lệ (`peer != u`) và đầy watermark: khẳng định `obs[0, 0, 12] == pytest.approx(1.0)` và `obs[0, 0, 13] == pytest.approx(1.0)`.
  - Kiểm tra mọi bước rollout `OneHopWorldV365`: không còn chiều hằng số chết `1.0` ở schema v386 và không bao giờ xảy ra mâu thuẫn giữa peer-mask cũ và `hop_mask_v365`.

---

### `V385-W5-C09` — Thống Nhất `_obstacle3_v385` cho Cả DSDV/HELLO110 & Bổ Sung Kiểm Tra Che Khuất Vật Cản Cục Bộ
- **Mức độ ưu tiên:** P2 (MEDIUM — `ACTIVE_NEIGHBOR82`, `INCOMPLETE_V385_FIX`)
- **Phân tích gốc rễ & Bất biến toán học cần khôi phục:**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:157` chỉ chạy `_obstacle3_v385` (sentinel `(1, 1, 1)` và sắp xếp theo khoảng cách cạnh `edge2`) khi `neighbor82_v377=True`, để lại nhánh so sánh DSDV/HELLO110 chạy `_obstacle3_v332` cũ bị aliasing `(0, 0, 0)` và sắp xếp theo tâm `d2` — gây thiên lệch thực nghiệm không công bằng giữa Neighbor82 và baseline.
  - Ngoài ra, cả hai kernel đều xuất vector tâm tòa nhà `(x - cx, y - cy)` thay vì vector tới điểm biên gần nhất `(x - nearest_x, y - nearest_y)` (là đại lượng thực sự đo được bởi cảm biến khoảng cách/LiDAR cục bộ không xuyên tường).
- **Thiết kế bản vá triệt để (Root-Cause Fix):**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py`:
  ```diff
  --- a/research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py
  +++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py
  @@ -120,10 +120,10 @@
                   if edge2<=radius2:
  -                    dx=x-cx
  -                    dy=y-cy
  +                    # Xuất vector tới điểm biên gần nhất (đo được bằng cảm biến cục bộ, không rò tâm xuyên tường)
  +                    dx=edx
  +                    dy=edy
                       eligible=edge2>last_d2 or (edge2==last_d2 and j>last_j)
  @@ -154,5 +154,6 @@
           cache=wp.empty((world.envs,6,RECT_OBS_DIM_V332),dtype=wp.float32,device=world.device)
           setattr(world,key,cache)
  -    kernel = _obstacle3_v385 if getattr(p,'neighbor82_v377',False) else _obstacle3_v332
  +    # Áp dụng đồng nhất _obstacle3_v385 cho cả Neighbor82 và baseline DSDV/HELLO110 (chỉ giữ legacy khi yêu cầu tường minh)
  +    kernel = _obstacle3_v332 if getattr(p,'legacy_obstacle3_zero_pad_v332',False) else _obstacle3_v385
       world._launch(kernel,(world.envs,6),[
  ```
- **Phân tích Edge-Case:**
  - Không có tòa nhà nào trong bán kính FoV: tất cả các slot trống trả sentinel `(1.0, 1.0, 1.0)` cho cả Neighbor82 lẫn DSDV/HELLO110 — không bao giờ trùng với trường hợp UAV chạm cạnh tòa nhà `(0.0, 0.0, 0.0)`.
  - Tòa nhà lớn nằm gần cạnh nhưng tâm xa: sắp xếp theo `edge2` luôn ưu tiên đúng tòa nhà nguy hiểm nhất trên cả hai cấu hình.
- **Bộ test hồi quy độc lập (`tests/v385_w5/test_c09_obstacle3_parity_and_no_aliasing.py`):**
  - Chạy `obstacle3_from_world_v332` trên cùng tọa độ UAV và bản đồ tòa nhà cho hai world `neighbor82_v377=True` và `neighbor82_v377=False`: khẳng định tensor `(E, 6, 30)` đầu ra **trùng khớp tuyệt đối** (`max_abs_diff == 0.0`), slot trống đều bằng `(1.0, 1.0, 1.0)`, và `dx, dy` bằng `(x - nearest_x)/1000, (y - nearest_y)/1000`.

---

### `V385-W5-C10` — Nối Bộ Khử Tương Quan Thời Gian AR(1) / Revisit Cooldown vào Kernel Cảm Biến GPU
- **Mức độ ưu tiên:** P1 (HIGH — `SHARED_CORE`, `OPEN_UNFIXED_FROM_V382`)
- **Phân tích gốc rễ & Bất biến toán học cần khôi phục:**
  - `DSCorrelationMitigator` (`ds_correlation_mitigation.py:55-153`) không được gọi ở bất kỳ nơi nào trong runtime GPU, và `mission_v79.py:82` để mặc định `sensor_revisit_cooldown_steps = 0`. Hệ quả: 2 bước nhiễu liên tiếp 1 Hz trên cùng 1 ô trống đã cho $m_T = 1 - 0.2^2 = 0.96 \ge 0.95$ (bùng phát xác nhận giả).
  - **Bất biến thống kê cảm biến tương quan AR(1):** Khi một UAV quan sát lặp lại cùng 1 ô sau $\Delta t$ giây với hệ số tự tương quan $\rho \in [0, 1)$, trọng số thông tin độc lập hiệu dụng của phép đo mới chỉ bằng:
    $$w_{\text{eff}}(\Delta t) = 1 - \rho^{\Delta t / \tau_0} \in (0, 1]$$
    Với $\rho = 0.7, \Delta t = 1\text{ s}$: phép đo đầu cho $w = 1.0$, phép đo liền kề sau 1 s chỉ đóng góp $w = 0.30 \implies m_T = 1 - 0.2^{1.30} = 0.876 < 0.95$, chặn đứng False Positive chỉ sau 2 tick.
- **Thiết kế bản vá triệt để (Root-Cause Fix):**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:82`: Bổ sung tham số `sensor_ar1_rho: float = 0.7` (hoặc đặt mặc định `sensor_revisit_cooldown_steps: int = 3` khi ở chế độ `static_raw_count=True` đếm nguyên).
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:304-323`: Trong `_sense_visible_lane_v249`, tính `dt_revisit = step - last_sense_step[e, u, cid]`:
    - Nếu `static_raw_count != 0`: bỏ qua cập nhật nếu `dt_revisit < cooldown_steps` (với `cooldown_steps >= 3` khi bật khử tương quan).
    - Nếu `static_raw_count == 0` (UQ8.8): nhân trọng số `w_eff = 1.0 - wp.pow(rho, float(dt_revisit))` vào lượng cộng UQ8.8 `int(wp.round(256.0 * w_eff))` thay vì cộng cứng `256`.
  - Đồng thời sửa `ds_correlation_mitigation.py`: đồng bộ chế độ `MAX` theo origin (không dùng `SUM` trên cùng origin) và reset `uav_pos_mask` khi reset episode.
- **Phân tích Edge-Case:**
  - Quan sát lần đầu tiên trên ô (`last_sense_step < 0`): `w_eff = 1.0` (nhận trọn 100% thông tin).
  - `rho == 0.0` và `cooldown_steps == 0`: tương thích ngược 100% với giả định i.i.d. khi chạy ablation.
  - 2 UAV khác nhau cùng quan sát 1 ô ở cùng 1 bước: mỗi UAV có `last_sense_step[e, u, cid]` riêng nên không chặn lẫn nhau (độc lập giữa 2 cảm biến khác nhau).
- **Bộ test hồi quy độc lập (`tests/v385_w5/test_c10_sensor_correlation_mitigation.py`):**
  - Ép 2 lần báo giả liên tiếp ở `t=1` và `t=2` từ cùng 1 UAV trên 1 ô trống (`mf = 0.80, rho = 0.7`, chế độ UQ8.8): khẳng định tổng chứng cứ hiệu dụng bằng `1.30`, $m_T = 1 - 0.2^{1.3} \approx 0.8766 < 0.95$ (không phát sinh False Positive).
  - Chế độ `static_raw_count=True, cooldown_steps=3`: khẳng định quan sát tại `t=2, 3` bị chặn và quan sát tại `t=4` (`dt_revisit == 3`) được chấp nhận.

---

### `V385-W5-C11` — Khôi Phục Tương Đương CPU–GPU (`observations.py`, `transition.py`, `delivery.py`) & Xóa Rò Rỉ Oracle Pin Đồng Đội
- **Mức độ ưu tiên:** P1 (HIGH — `LEGACY`, `OPEN_UNFIXED_FROM_V382`)
- **Phân tích gốc rễ & Bất biến toán học cần khôi phục:**
  - `observations.py:129` kiểm tra `self.battery_j[p_id] > 0.0` khi `compact3_decentralized_peer_select=False` — rò rỉ trực tiếp trạng thái pin nội bộ của đồng đội vào action mask của UAV `u` (vi phạm Dec-POMDP).
  - `observations.py:153` thiếu guard `sent_at > now` (như GPU đã có) khi kiểm tra `ROUTE_TTL_US`.
  - `observations.py:18, 33` và `delivery.py:125` ép cứng `eta = 0.0` khi `ds_fusion_mode == 'zhang_max'`, lệch với bản vá `C06`/`C14`.
  - `transition.py:109-190` đánh giá GCS TP/FP/AoI trước bước cảm biến/mạng và thiếu `apply_zhang_reward_v288` + `_zhang_penalty_v284`, làm quỹ đạo CPU phân kỳ khỏi GPU.
- **Thiết kế bản vá triệt để (Root-Cause Fix):**
  - `research/zhang_xue/src/zhang_xue/environment/observations.py`:
  ```diff
  --- a/research/zhang_xue/src/zhang_xue/environment/observations.py
  +++ b/research/zhang_xue/src/zhang_xue/environment/observations.py
  @@ -15,7 +15,7 @@
  -            eta=self.cfg.ds_aoi_eta if self.cfg.ds_fusion_mode=='sum' else 0.0,
  +            eta=0.0 if self.cfg.static_evidence_mode == "raw_u16_count" else self.cfg.ds_aoi_eta,
  @@ -122,12 +122,9 @@
                       if self.cfg.enable_peer_dissemination:
  -                        cand_peers = (
  -                            [p_id for p_id in active_routes if 0 <= p_id < self.actor_n and p_id != u]
  -                            if self.cfg.compact3_decentralized_peer_select
  -                            else [p_id for p_id in range(self.actor_n) if p_id != u]
  -                        )
  +                        # Dec-POMDP: chỉ dùng các peer có tuyến cục bộ còn hạn; cấm đọc self.battery_j[p_id]
  +                        cand_peers = [p_id for p_id in active_routes if 0 <= p_id < self.actor_n and p_id != u]
                           if any(
  -                            (self.cfg.compact3_decentralized_peer_select or self.battery_j[p_id] > 0.0)
  -                            and self.net.count_all_dirty_entries_non_oracle(u, p_id) > 0
  +                            self.net.count_all_dirty_entries_non_oracle(u, p_id) > 0
                               and self.net.has_e2e_ack_window_capacity(u, p_id)
                               for p_id in cand_peers
                           ):
                               mask[u, 2] = 1
  @@ -151,3 +148,3 @@
               sent_at = int(self.net.hello_rx_at_us[u, peer])
  -            if sent_at < 0 or now - sent_at >= ROUTE_TTL_US:
  +            if sent_at < 0 or sent_at > now or now - sent_at >= ROUTE_TTL_US:
                   continue
  ```
  - `research/zhang_xue/src/zhang_xue/communication/delivery.py:125`: Đồng bộ `eta = 0.0 if self.cfg.static_evidence_mode == "raw_u16_count" else self.cfg.ds_aoi_eta`.
  - `research/zhang_xue/src/zhang_xue/environment/transition.py:109-190`: Đồng bộ thứ tự pipeline `inject -> network -> move -> sense -> zhang_reward_and_penalty -> gcs_metrics -> observe` khớp hoàn toàn với `mission_v79.py` trên GPU.
- **Phân tích Edge-Case:**
  - `sent_at > now` sau reset lệch đồng hồ: tuyến bị bỏ qua an toàn, không cho tuổi âm.
  - Đồng đội hết pin nhưng UAV `u` chưa nhận thông báo (tuyến HELLO cũ chưa hết TTL): `mask[u, 2]` giữ nguyên cho đến khi tuyến tự hết hạn TTL — bảo toàn tuyệt đối tính nhân quả Dec-POMDP.
- **Bộ test hồi quy độc lập (`tests/v385_w5/test_c11_cpu_gpu_parity_and_pomdp_privacy.py`):**
  - Perturbation test: đặt `env.battery_j[peer] = 0.0` (không gửi gói tin) khi tuyến HELLO tại `u` vẫn còn hạn $\implies$ khẳng định `mask[u, 2]` không đổi (0 bit rò rỉ oracle).
  - Chạy đồng bộ 1 bước trên CPU `transition.py` và GPU Warp với cùng trạng thái đầu vào & cùng seed $\implies$ khẳng định mass DS tại GCS và `obs` khớp nhau trong `< 1e-5`.

---

## 4. Nhóm Lỗi Metrics, Chuẩn Hóa Công Suất, UQ8.8, Cổng Kiểm Định RF100, FIFO DSDV & Swept Collision (`V385-W5-C12` – `V385-W5-C17`)

### `V385-W5-C12` — Sửa Cụm Lỗi Metrics & Thực Nghiệm (`dual_fidelity_eval.py`, `source_workload_v330.py`, `hello_data_experiment_v338.py`, `episode_metrics_v87.py`, `v177_model_metrics.py`)
- **Mức độ ưu tiên:** P1 (HIGH — `SHARED_CORE`, `OPEN_UNFIXED_FROM_V382`)
- **Phân tích gốc rễ & Bất biến toán học cần khôi phục:**
  1. `uav_network/experiments/dual_fidelity_eval.py:67-95`:
     - Mẫu số `w_sum` của `p95_aoi` cộng cả các episode có `p95_aoi_s is None` (gây sai lệch `-50%`), và trung bình có trọng số của các P95 không phải là pooled P95.
     - `confirmation_precision_pct = _safe_ratio(tot_disc, total_reported, 100.0)` có thể vượt `100%` nếu `tot_disc` không khớp `tp_confirmed`, và trả `100.0` giả khi `total_reported == 0`.
     - `mission_success_rate_pct` bỏ qua `e.safety_violations == 0`.
  2. `research/zhang_xue/src/zhang_xue/gpu/source_workload_v330.py:76-78, 104-127`: `random.Random(seed + source)` gây va chạm PRNG `(seed=44, source=1) == (seed=45, source=0)`; ghi đè `net.dims.data_header_us = 4328` không hoàn nguyên qua `try...finally`; trả `pdr_percent = 0.0` khi `generated == 0` hoặc `overflow != 0`.
  3. `scripts/gpu/hello_data_experiment_v338.py:130`: `window_goodput_kbps = bits / (envs * steps) / 1000.` chia cho số bước `steps` thay vì thời gian thực `steps * world.params.dt_s` (lệch nếu `dt_s != 1.0`), và không mask `pdr_percent_at_cutoff` / `window_goodput_kbps` sang `None` khi `np.any(invalid != 0)`.
  4. `scripts/gpu/episode_metrics_v87.py:213` (hardcode `6` UAV) và `scripts/gpu/v177_model_metrics.py:16, 30, 92, 98` (hardcode `15` mục tiêu / `full15_success` gây `ValueError` khi `num_targets = 30`).
- **Thiết kế bản vá triệt để (Root-Cause Fix):**
  - `uav_network/experiments/dual_fidelity_eval.py`:
  ```diff
  --- a/uav_network/experiments/dual_fidelity_eval.py
  +++ b/uav_network/experiments/dual_fidelity_eval.py
  @@ -74,10 +74,18 @@
           w_sum = sum(e.targets_delivered for e in valid_aoi_eps)
           mean_aoi = float(sum(float(e.mean_aoi_s) * e.targets_delivered for e in valid_aoi_eps) / w_sum)
  -        p95_vals = [float(e.p95_aoi_s) * e.targets_delivered for e in valid_aoi_eps if e.p95_aoi_s is not None]
  -        p95_aoi = float(sum(p95_vals) / w_sum) if p95_vals else None
  +        pooled = [float(s) for e in valid_aoi_eps if getattr(e, "aoi_samples_s", None) for s in e.aoi_samples_s]
  +        if pooled:
  +            p95_aoi = float(np.percentile(np.asarray(pooled, dtype=np.float64), 95))
  +        else:
  +            p95_eps = [e for e in valid_aoi_eps if e.p95_aoi_s is not None]
  +            p95_w = sum(e.targets_delivered for e in p95_eps)
  +            p95_aoi = float(sum(float(e.p95_aoi_s) * e.targets_delivered for e in p95_eps) / p95_w) if p95_w > 0 else None
  @@ -88,8 +96,10 @@
  -    "confirmation_precision_pct": _safe_ratio(tot_disc, total_reported, 100.0),
  +    "confirmation_precision_pct": (100.0 * tot_tp / (tot_tp + tot_fp)) if (tot_tp + tot_fp) > 0 else None,
       ...
  -    "mission_success_rate_pct": 100.0 * sum(e.targets_delivered >= e.total_targets for e in eps) / n,
  +    "mission_success_rate_pct": 100.0 * sum(
  +        (e.total_targets > 0 and e.targets_delivered >= e.total_targets and e.safety_violations == 0) for e in eps
  +    ) / n,
  ```
  - `research/zhang_xue/src/zhang_xue/gpu/source_workload_v330.py`: Trộn seed 64-bit `((int(seed) & 0xFFFFFFFF) << 32) ^ ((int(source) * 0x9E3779B1) & 0xFFFFFFFF)`, bọc `net.dims.data_header_us = 4328` trong `try ... finally`, và trả `pdr_percent = None` khi `generated == 0` hoặc `overflow != 0`.
  - `scripts/gpu/hello_data_experiment_v338.py:128-132`: Chia `window_goodput_kbps` cho `(envs * steps * float(world.params.dt_s)) * 1000.0`, và trả `None` cho `pdr_percent_at_cutoff`, `mean_gcs_e2e_delay_ms`, `mean_forward_hops` nếu `np.any(invalid != 0)`.
  - `scripts/gpu/episode_metrics_v87.py:213`: Đổi `torch.arange(6, ...)` thành `torch.arange(int(gen.shape[1] - 1), ...)`.
  - `scripts/gpu/v177_model_metrics.py:16, 30, 92, 98`: Đọc động `num_targets = int(world.params.num_targets)` và `n_uav = int(world.network.dims.n_uav)` thay cho hằng số `15` và `6`.
- **Phân tích Edge-Case:**
  - Kịch bản 30 hoặc 40 mục tiêu trong `v177_model_metrics.py`: chạy trơn tru, không ném `ValueError`.
  - `hello_data_experiment_v338.py` với `dt_s = 0.5`: `window_goodput_kbps` phản ánh đúng băng thông theo giây thực thay vì bị sai 2×.
- **Bộ test hồi quy độc lập (`tests/v385_w5/test_c12_metrics_and_experiments.py`):**
  - Test `dual_fidelity_eval`: 2 episode (`p95=12.0` và `p95=None`, cùng `targets_delivered=10`) $\implies$ `p95_aoi == 12.0`; episode đủ mục tiêu nhưng `safety_violations=5` $\implies$ `mission_success_rate_pct == 0.0`.
  - Test `source_workload_v330`: `(seed=44, source=1)` khác `(seed=45, source=0)`; `net.dims.data_header_us` giữ nguyên sau khi gọi hàm.
  - Test `v177_model_metrics`: chạy với `num_targets = 30` không lỗi.

---

### `V385-W5-C13` — Sửa Lỗi Tồn Dư của `_normalize_prior_power_v385`: Khởi Tạo/Reset `prior_power <= max_learned_power_w` & Gỡ Default Ẩn `0.5 W`
- **Mức độ ưu tiên:** P2 (MEDIUM — `ACTIVE_NEIGHBOR82`, `INCOMPLETE_V385_FIX`)
- **Phân tích gốc rễ & Bất biến toán học cần khôi phục:**
  - `train_one_hop_power_v365.py:71` cho phép `max_learned_power_w` trong `(0.025, 0.5]` (ví dụ `0.05 W`), nhưng dòng `150-151` và `401-402` vẫn khởi tạo/reset `prior_hello` và `prior_data` bằng `POWER_REF = 0.1 W`. Khi đưa vào `_normalize_prior_power_v385(0.1, 0.05)`, giá trị thô là `+5.0`, bị cắt ngọn cứng về `+1.0` ngay tại `t = 0` mọi episode!
  - Đồng thời `train_joint_radio_v345.py:43` (`_obs95`) và `one_hop_world_v365.py:185` (`hop_observation95_v365`) để mặc định `max_power_w: float = .5`, khiến các caller như `compare_zhang_max_sum_v363.py:144` quên truyền `max_power_w` sẽ âm thầm quay lại lỗi nén dải của V382.
  - **Bất biến miền quan sát công suất:** Tại mọi thời điểm (kể cả `t = 0` sau reset), công suất khởi tạo phải nằm trong miền khả thi thực tế:
    $$P_{\text{init}} = \min(P_{\text{ref}}, P_{\max}) \in [P_{\min}, P_{\max}] \implies \tilde{p}_{\text{init}} \in [-1, 1] \text{ không bị bão hòa cắt ngọn}$$
- **Thiết kế bản vá triệt để (Root-Cause Fix):**
  - `scripts/gpu/train_one_hop_power_v365.py`:
  ```diff
  --- a/scripts/gpu/train_one_hop_power_v365.py
  +++ b/scripts/gpu/train_one_hop_power_v365.py
  @@ -148,5 +148,7 @@
  -    prior_hello=torch.full((envs,6),POWER_REF)
  -    prior_data=prior_hello.clone()
  +    init_hello_w=float(fixed_h) if fixed_h is not None else min(POWER_REF,float(max_learned_power_w))
  +    init_data_w=float(fixed_d) if fixed_d is not None else min(POWER_REF,float(max_learned_power_w))
  +    prior_hello=torch.full((envs,6),init_hello_w)
  +    prior_data=torch.full((envs,6),init_data_w)
  @@ -400,3 +402,3 @@
  -        prior_hello=torch.where(done[:,None],torch.full_like(h,POWER_REF),h).detach()
  -        prior_data=torch.where(done[:,None],torch.full_like(d,POWER_REF),d).detach()
  +        prior_hello=torch.where(done[:,None],torch.full_like(h,init_hello_w),h).detach()
  +        prior_data=torch.where(done[:,None],torch.full_like(d,init_data_w),d).detach()
  ```
  - `scripts/gpu/train_joint_radio_v345.py:43` & `scripts/gpu/one_hop_world_v365.py:185`: Bỏ default ẩn `.5` (bắt buộc truyền keyword-only `*, max_power_w: float`) và cập nhật các caller (bao gồm `scripts/audit/compare_zhang_max_sum_v363.py:144`) truyền tường minh `max_power_w=max_learned_power_w`.
- **Phân tích Edge-Case:**
  - `max_learned_power_w = 0.05 W`: `init_hello_w = 0.05 W` (hoặc trung điểm `0.0375 W` nếu muốn tránh biên `+1.0`, tuyệt đối không vượt trần `0.05 W` để không bị cắt ngọn).
  - `fixed_hello_w_override = 0.04 W`: `init_hello_w = 0.04 W`, nhất quán với bước sau để giữ đúng bất biến thông tin cố định.
- **Bộ test hồi quy độc lập (`tests/v385_w5/test_c13_prior_power_init_and_caller_cap.py`):**
  - Khởi tạo rollout với `max_learned_power_w = 0.05`: khẳng định `prior_hello <= 0.05` cả tại `t = 0` lẫn ngay sau `done` reset, không xảy ra clamping từ `+5.0 -> +1.0`.
  - Gọi `_obs95(world, h, d)` thiếu `max_power_w`: khẳng định ném `TypeError` (ngăn caller quên truyền cap).

---

### `V385-W5-C14` — Giải Mã UQ8.8 (`/ 256.0`) và Suy Giảm `exp(-eta * age)` trong `mission_v288.py` và `mac_delivery_v383.py`
- **Mức độ ưu tiên:** P1 (HIGH — `SHARED_CORE`, `OPEN_UNFIXED_FROM_V382`)
- **Phân tích gốc rễ & Bất biến toán học cần khôi phục:**
  - Khi `static_raw_count == 0`, `ledger_pos` và `ledger_neg` lưu định dạng UQ8.8 ($\text{stored} = \text{round}(256 \cdot \tilde{p})$). Cả `mission_v288.py:64-74` và `mac_delivery_v383.py:196-203` đều ép kiểu trực tiếp không chia `256.0` và không áp dụng suy giảm tuổi `exp(-eta * age)`, làm phóng đại `256×` (1 quan sát `256` ép $m_T \to 1.000000$, $m_U \approx 1.16 \times 10^{-179}$).
  - **Bất biến đơn vị UQ8.8:** Mọi nơi đọc `ledger_pos`/`ledger_neg` khi `static_raw_count == 0` đều phải giải mã $p = \text{float}(\text{ledger\_pos}) / 256.0$ và áp dụng chiết khấu độ tươi nhất quán với `C06` (`shafer_discount_xue_eq9`).
- **Thiết kế bản vá triệt để (Root-Cause Fix):**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py`:
  ```diff
  --- a/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
  +++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
  @@ -63,13 +63,21 @@
           for u in range(N_UAV):
               rx = gcs_id if use_gcs_ledger_only != 0 else u
  -            if net.ledger_gen[e,rx,u,c] >= 0:
  -                plus=float(net.ledger_pos[e,rx,u,c])
  -                minus=float(net.ledger_neg[e,rx,u,c])
  +            gen = int(net.ledger_gen[e, rx, u, c])
  +            if gen >= 0:
  +                inv_scale = 1.0 if static_raw_count != 0 else (1.0 / 256.0)
  +                plus = float(net.ledger_pos[e, rx, u, c]) * inv_scale
  +                minus = float(net.ledger_neg[e, rx, u, c]) * inv_scale
                   if zhang_max != 0:
                       p=wp.max(p,plus)
                       n=wp.max(n,minus)
                   else:
                       p+=plus
                       n+=minus
  -        ds=_ds_v79(p,n,logmf,logme)
  +        ds = _ds_v79(p, n, logmf, logme)
  +        if static_raw_count == 0 and eta > 0.0 and latest_gen >= 0:
  +            age_s = wp.max(0.0, float(now_step - latest_gen) * dt_s)
  +            ds = _shafer_discount_v386(ds, age_s, eta)
  ```
  - Trong `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py`: Đã giải mã đồng bộ `inv_scale = 1.0 if dims.static_raw_count != 0 else (1.0 / 256.0)` trước khi gọi `_ds_v79` (hợp nhất sạch với bản vá `C01`).
- **Phân tích Edge-Case:**
  - `static_raw_count == 1`: `inv_scale = 1.0`, không kích hoạt chia `256.0`, bảo toàn bit-exact với chế độ đếm nguyên.
  - `static_raw_count == 0` với `ledger_pos = 256` (1.0 quan sát): `plus = 1.0`, cho $m_T = 0.80, m_U = 0.20$ thay vì bão hòa `1.0`.
- **Bộ test hồi quy độc lập (`tests/v385_w5/test_c14_uq88_decoding_and_decay.py`):**
  - Bơm `ledger_pos = 256, ledger_neg = 0` với `static_raw_count = 0, eta = 0.02, age_s = 50.0` vào `_compute_zhang_reward_v288`: khẳng định `ds[0] == pytest.approx(0.80 * math.exp(-1.0), abs=1e-5)` và `ds[2] == pytest.approx(1.0 - 0.80 * math.exp(-1.0), abs=1e-5)`.

---

### `V385-W5-C15` — Loại UAV Chết Khỏi Trung Bình `mean_p_hello_w`/`mean_p_data_w` trong `train_one_hop_power_v365.py` (Khôi Phục Cổng `compare_rf100_learner_v375.py`)
- **Mức độ ưu tiên:** P1 (HIGH — `ACTIVE_NEIGHBOR82`, `NEW_REGRESSION`)
- **Phân tích gốc rễ & Bất biến toán học cần khôi phục:**
  - Trong `scripts/gpu/train_one_hop_power_v365.py:260-269, 455-456`, UAV chết bị ép `h = P_MIN (0.025 W)` và `d = P_MIN`, nhưng sau đó vẫn cộng vào `power_hello_sum`/`power_data_sum` và chia cho `envs * 6 * end_step`. Khi chỉ 1/6 UAV hết pin ở bước 50/100 trong chế độ `fixed_both_learn_route` (`100 mW`), `mean_p_hello_w` tụt xuống `0.09375 W` (lệch `-6.25 mW > 1e-6`), làm sập `RuntimeError` tại `compare_rf100_learner_v375.py:63-67`.
  - **Bất biến thống kê công suất phát:** Công suất thiết lập trung bình chỉ có ý nghĩa vật lý trên tập các bước UAV **đang sống (`active`)**:
    $$\bar{P}_{\text{hello}} = \frac{\sum_{t,e,u} \mathbb{I}[\text{active}_{t,e,u}] \cdot P_{\text{hello}, t,e,u}}{\sum_{t,e,u} \mathbb{I}[\text{active}_{t,e,u}]}$$
    Nếu mọi UAV sống đều cố định ở `0.100 W`, thì $\bar{P}_{\text{hello}} \equiv 0.100000\text{ W}$ bất kể bao nhiêu UAV hết pin giữa episode.
- **Thiết kế bản vá triệt để (Root-Cause Fix):**
  - `scripts/gpu/train_one_hop_power_v365.py`:
  ```diff
  --- a/scripts/gpu/train_one_hop_power_v365.py
  +++ b/scripts/gpu/train_one_hop_power_v365.py
  @@ -266,5 +266,8 @@
           max_hello_setting=max(max_hello_setting,float(h.max()))
           max_data_setting=max(max_data_setting,float(d.max()))
  -        power_hello_sum+=float(h.sum())
  -        power_data_sum+=float(d.sum())
  +        active_f=active.to(torch.float32)
  +        power_hello_sum+=float((h*active_f).sum())
  +        power_data_sum+=float((d*active_f).sum())
  +        sum_fields['active_power_samples']+=int(active.sum())
  @@ -453,4 +456,5 @@
  -            'mean_p_hello_w':power_hello_sum/(envs*6*end_step),
  -            'mean_p_data_w':power_data_sum/(envs*6*end_step),
  +            'mean_p_hello_w':(power_hello_sum/sum_fields['active_power_samples'] if sum_fields['active_power_samples']>0 else None),
  +            'mean_p_data_w':(power_data_sum/sum_fields['active_power_samples'] if sum_fields['active_power_samples']>0 else None),
  ```
- **Phân tích Edge-Case:**
  - Toàn bộ UAV chết ngay từ bước đầu (`active_power_samples == 0`): trả `None` thay vì `ZeroDivisionError` hoặc `0.025 W` giả.
  - Resume từ checkpoint cũ: lưu và nạp kèm `active_power_samples` trong `sum_fields`.
  - Chế độ `fixed_both_learn_route` với 1–5 UAV hết pin giữa tập: `mean_p_hello_w == 0.100000` và `mean_p_data_w == 0.100000`, vượt qua hoàn hảo cổng kiểm định `compare_rf100_learner_v375.py:63-67`.
- **Bộ test hồi quy độc lập (`tests/v385_w5/test_c15_active_power_mean_and_rf100_gate.py`):**
  - Chạy chế độ `fixed_both_learn_route` (`CAP = 0.1 W`), ép UAV 0 hết pin ở bước 5/10: khẳng định `abs(result['mean_p_hello_w'] - 0.1) < 1e-6` và `abs(result['mean_p_data_w'] - 0.1) < 1e-6`, vượt qua hàm kiểm định của `compare_rf100_learner_v375.py`.

---

### `V385-W5-C16` — Kiểm Tra `v383_control_lost_total` Qua Reset & Đổi Tên Đủ 5 Khóa DSDV cho Neighbor82 trong `metrics_v313.py`
- **Mức độ ưu tiên:** P1 (HIGH — `ACTIVE_NEIGHBOR82`, `NEW_REGRESSION`)
- **Phân tích gốc rễ & Bất biến toán học cần khôi phục:**
  - Trong `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py`:
    1. Dòng 76–77 chỉ kiểm tra `control_lost` của tập hiện tại (`dsdv_control_lost`), bỏ qua `v383_control_lost_total` tích lũy từ các tập đã reset trước đó. Khi tập 1 mất 5 gói điều khiển rồi reset sang tập 2 (`dsdv_control_lost = 0`), kiểm tra dòng 76 bị lọt và vẫn gắn `scientific_pdr_counter_valid = True`!
    2. Dòng 33–35 chỉ đổi tên các khóa bắt đầu bằng `'active_dsdv_'` khi chuyển sang báo cáo Neighbor82, bỏ sót 5 khóa DSDV mới của V383 (`all_at_stop_control_enqueued`, `all_at_stop_control_fifo_lost`, `all_at_stop_trigger_generated`, `all_at_stop_trigger_rx`, `all_at_stop_trigger_rebroadcast`).
  - **Bất biến bảo toàn kiểm định FIFO:** Bất kỳ sự kiện rơi gói điều khiển DSDV nào ở **cả tập lịch sử lẫn tập hiện tại** (`total_control_lost = v383_control_lost_total + dsdv_control_lost > 0`) đều phải vô hiệu hóa tính tương đương DSDV (không bao giờ lọt qua reset).
- **Thiết kế bản vá triệt để (Root-Cause Fix):**
  - `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py`:
  ```diff
  --- a/research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py
  +++ b/research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py
  @@ -31,6 +31,15 @@
       # These counters are storage inherited from DSDV's shared HELLO FIFO.
       # Do not present legacy field names as DSDV trigger traffic for Neighbor82.
       for key in list(result):
           if key.startswith('active_dsdv_'):
               result['legacy_storage_' + key[len('active_dsdv_'):]] = result.pop(key)
  +        elif key in (
  +            'all_at_stop_control_enqueued',
  +            'all_at_stop_control_fifo_lost',
  +            'all_at_stop_trigger_generated',
  +            'all_at_stop_trigger_rx',
  +            'all_at_stop_trigger_rebroadcast',
  +        ):
  +            result['legacy_storage_' + key] = result.pop(key)
  @@ -73,6 +82,7 @@
       control_enqueued = get('dsdv_control_enqueued')
       control_lost = get('dsdv_control_lost')
  +    total_control_lost = get('v383_control_lost_total') + control_lost
       control_backlog = net.data['dsdv_ctrl_count'].numpy().astype(np.int64)
  -    if np.any(control_lost > 0) and net.routing_profile == 'dsdv':
  +    if np.any(total_control_lost > 0) and net.routing_profile == 'dsdv':
           raise RuntimeError('Bounded Warp DSDV control FIFO dropped packet(s); source parity INVALID')
  ```
- **Phân tích Edge-Case:**
  - `routing_profile == 'dsdv'` với `v383_control_lost_total = [5], dsdv_control_lost = [0]` (sau reset): phát hiện ngay lập tức và ném `RuntimeError` đúng hợp đồng parity.
  - `routing_profile == 'neighbor82'`: không còn bất kỳ khóa trần `all_at_stop_trigger_*` hay `all_at_stop_control_*` nào bị hiểu nhầm là lưu lượng trigger DSDV; tất cả đều mang tiền tố `legacy_storage_`.
- **Bộ test hồi quy độc lập (`tests/v385_w5/test_c16_metrics_v313_control_lost_and_rename.py`):**
  - DSDV world: đặt `v383_control_lost_total[0] = 5, dsdv_control_lost[0] = 0`, gọi `read_production_metrics(net)` $\implies$ khẳng định ném `RuntimeError`.
  - Neighbor82 world: gọi `read_neighbor82_production_metrics_v381(net)` $\implies$ khẳng định không còn khóa nào trong 5 khóa `all_at_stop_*` gốc và cả 5 khóa `legacy_storage_all_at_stop_*` đều có mặt.

---

### `V385-W5-C17` — Sửa `_extra_swept_penalty_v306` trong `zhang_no_shield_v284.py` sang Mặt Nạ Bit Nhị Phân Per-UAV (Chống Phạt $O(k^2)$ & Phạt Đúp)
- **Mức độ ưu tiên:** P1 (HIGH — `SHARED_CORE`, `INCOMPLETE_V385_FIX`)
- **Phân tích gốc rễ & Bất biến toán học cần khôi phục:**
  - Trong `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py`, dù `_zhang_penalty_v284` (dòng 98–106) đã sửa sang chỉ báo nhị phân per-UAV, nhưng `_extra_swept_penalty_v306` (dòng 183–201) vẫn cộng `extra_pair += 2` theo từng cặp `(i, j)`. Khi 6 UAV cắt ngang nhau giữa bước rồi tách ra ở cuối bước: $\binom{6}{2} = 15$ cặp $\implies$ `extra_pair = 30`, phạt `-900.0` (gấp **5×** chuẩn Zhang 2024 Eq. 31 là `-180.0`).
  - Hơn nữa, dòng 188–189 chỉ bỏ qua cặp `(i, j)` nếu *chính cặp đó* vi phạm ở cuối bước — nếu UAV `i` đã bị phạt ở cuối bước vì va chạm với UAV `m != j` rồi lại quét ngang UAV `j` giữa bước, UAV `i` bị phạt **2 lần** trong cùng 1 bước!
  - **Bất biến phạt va chạm Zhang (2024) Eq. (31):** Trong mỗi bước thời gian $t$, tập UAV bị phạt va chạm cuối bước $S_{\text{end}}$ và tập UAV bị phạt bổ sung do quét giữa bước $S_{\text{swept}}$ phải rời nhau ($S_{\text{swept}} \cap S_{\text{end}} = \emptyset$) và tổng số UAV bị phạt thỏa:
    $$|S_{\text{end}} \cup S_{\text{swept}}| \le N_{\text{UAV}} = 6 \implies R_{\text{coll}} \ge -6 \cdot \omega_3 = -180.0$$
- **Thiết kế bản vá triệt để (Root-Cause Fix):**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py`: Tính trước `end_collided_mask` (mặt nạ 6 bit của các UAV đã vi phạm khoảng cách an toàn ở cuối bước với *bất kỳ* UAV sống nào), rồi ghi nhận các UAV va chạm quét vào `swept_collided_mask`, cuối cùng chỉ đếm số bit 1 trong `swept_collided_mask & (~end_collided_mask)`:
  ```diff
  --- a/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
  +++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
  @@ -139,6 +139,18 @@
           extra_building = int(0)
           extra_pair = int(0)
  +        # Xác định trước mặt nạ các UAV đã bị phạt va chạm ở cuối bước (chống phạt đúp)
  +        end_collided_mask = int(0)
  +        for a in range(6):
  +            if battery[e, a] <= 0.0:
  +                continue
  +            for b in range(a + 1, 6):
  +                if battery[e, b] <= 0.0:
  +                    continue
  +                ex = pos[e, a, 0] - pos[e, b, 0]
  +                ey = pos[e, a, 1] - pos[e, b, 1]
  +                if ex * ex + ey * ey < safe_distance * safe_distance:
  +                    end_collided_mask = end_collided_mask | (1 << a) | (1 << b)
  +        swept_collided_mask = int(0)
  @@ -198,6 +210,12 @@
                   mdx = start_dx+t*mov_dx
                   mdy = start_dy+t*mov_dy
                   if mdx*mdx+mdy*mdy < safe_distance*safe_distance:
  -                    extra_pair += 2
  +                    swept_collided_mask = swept_collided_mask | (1 << i) | (1 << j)
  +        new_swept_mask = swept_collided_mask & (~end_collided_mask)
  +        for u in range(6):
  +            if (new_swept_mask & (1 << u)) != 0:
  +                extra_pair += 1
  ```
- **Phân tích Edge-Case:**
  - 6 UAV cắt ngang nhau tại trung điểm rồi tách xa nhau ở cuối bước (`end_collided_mask = 0`): `new_swept_mask = 0b111111` $\implies$ `extra_pair = 6`, phạt `-180.0` (không phải `-900.0`).
  - UAV 0 va chạm cuối bước với UAV 1 (`end_collided_mask = 0b000011`), đồng thời giữa bước UAV 0 quét ngang UAV 2 (`swept_collided_mask = 0b000101`): `new_swept_mask = 0b000100` $\implies$ chỉ phạt thêm đúng 1 UAV là UAV 2 (`extra_pair = 1`), tổng 3 UAV `{0, 1, 2}` bị phạt đúng 1 lần mỗi chiếc (`-90.0`).
- **Bộ test hồi quy độc lập (`tests/v385_w5/test_c17_swept_binary_collision_penalty.py`):**
  - Test 1 (6-UAV Mid-Step Crossing): 6 UAV bay xuyên qua gốc tọa độ `(500, 500)` từ 6 hướng đối xứng rồi tách ra ở cuối bước (`d_end > safe_distance`): khẳng định `violation_counts[0, 1] == 6` và `dr == pytest.approx(-6 * omega3, abs=1e-5)`.
  - Test 2 (No Double-Penalty): UAV 0 & 1 va chạm cuối bước, UAV 0 đồng thời cắt ngang UAV 2 giữa bước: chạy cả `_zhang_penalty_v284` + `_extra_swept_penalty_v306`, khẳng định tổng `violation_counts[0, 1] == 3` và tổng phạt va chạm bằng `-3 * omega3`.

---

## 5. Lộ Trình Tích Hợp V386 & Bảng Nghiệm Thu Bất Biến Toán Học Toàn Cục

Thứ tự hợp nhất khuyến nghị để tránh xung đột phụ thuộc giữa 17 bản vá:
1. **Đợt 1 — Lõi DS/AoI, Reward & IDLE Exemption (P0):** `C06` (`shafer_discount_xue_eq9`, `aoi_ewma`) $\rightarrow$ `C14` (UQ8.8 `/ 256.0`) $\rightarrow$ `C01` + `C02` + `C03` (bounded GCS potential, latched ground-truth `r2`, network-coupled GCS fusion) $\rightarrow$ `C04` (exact per-UAV `radio_idle_exact_j` & manifest).
2. **Đợt 2 — POMDP Privacy, Observations & Correlation (P1–P2):** `C07` (3×3 + 4-quadrant local DS) $\rightarrow$ `C08` (`obs[11..13]` & legacy mask) $\rightarrow$ `C09` (`_obstacle3_v385` cho cả DSDV/HELLO110) $\rightarrow$ `C10` (AR(1)/cooldown cảm biến GPU) $\rightarrow$ `C13` (`prior_power <= max_learned_power_w`) $\rightarrow$ `C11` (CPU–GPU parity & xóa oracle pin).
3. **Đợt 3 — Metrics, Kiểm Định RF100, FIFO DSDV & Va Chạm (P1):** `C05` (`one_hop_episode_metrics_v383.py`) $\rightarrow$ `C15` (`mean_p_hello_w`/`mean_p_data_w` trên UAV `active`) $\rightarrow$ `C16` (`metrics_v313.py` `v383_control_lost_total` + đổi tên 5 khóa Neighbor82) $\rightarrow$ `C17` (`_extra_swept_penalty_v306` nhị phân per-UAV) $\rightarrow$ `C12` (cụm metrics & thực nghiệm).

| Bất biến toán học cốt lõi | Các bản vá bảo chứng | Điều kiện nghiệm thu bắt buộc (Pytest Gate) |
| :--- | :--- | :--- |
| **Bounded Potential & Non-Exploitability** | `C01`, `C02`, `C03`, `C14`, `C17` | Hover 500 bước: $\sum \Delta m_{\text{GCS}}(\Theta) \le N_{\text{FoV}}$; `r2 <= 10 * N_targets`; `0` gói GCS $\implies r_1 = r_2 = 0$; va chạm $\le 6\omega_3$ |
| **Exact IDLE Exemption (Zero Subsidy)** | `C04` | $\partial E_{\text{avoidable}} / \partial t_{\text{tx}} = P_{\text{TX,DC}}$ (0% chiết khấu); UAV retire giữa bước $\implies$ 0 ms TX miễn phí cho đồng đội |
| **Xue (2026) AoI-DS & AR(1) Fidelity** | `C06`, `C10`, `C14` | Chiết khấu Shafer khớp Eq. (9) `< 1e-6`; 2 tick báo giả liên tiếp với $\rho = 0.7 \implies m_T < 0.95$ (0 FP) |
| **Strict Dec-POMDP Privacy & Parity** | `C07`, `C08`, `C09`, `C11`, `C13` | Perturbation pin/sổ cái đồng đội $\implies \Delta \text{obs}_{\text{actor}} \equiv 0$; `prior_power` không cắt ngọn ở `0.05 W`; CPU–GPU lệch `< 1e-5` |
| **Fail-Closed Metrics & RF100 Gate** | `C05`, `C12`, `C15`, `C16` | Mẫu số per-key khi `None`; `fixed_both_learn_route` vượt cổng `compare_rf100_learner_v375.py` dù UAV chết; `v383_control_lost_total > 0` chặn parity DSDV |
