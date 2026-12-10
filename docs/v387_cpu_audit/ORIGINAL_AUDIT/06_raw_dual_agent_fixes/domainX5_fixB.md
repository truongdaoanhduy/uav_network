# BẢN THIẾT KẾ SỬA LỖI GỐC ĐỘC LẬP — V386 DOMAIN X5 (FIX ARCHITECT B)

- **Vai trò:** Fix Architect B (Độc lập hoàn toàn với Fix Architect A — không đọc `domainX5_fixA.md`)
- **Phạm vi:** Dempster–Shafer (DS) Evidence Theory, Age of Information (AoI), Reward Hacking & Miễn trừ IDLE V386 (`funded_idle_baseline_v386`), Chuẩn hóa công suất `_normalize_prior_power_v385`, POMDP Privacy, CPU/GPU Parity, Metrics & Experiments
- **Mã nguồn V386 đối chiếu (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v386/V386_FULL_SOURCE_99_ISSUE_CPU_EVIDENCE_20261210/SOURCE`
- **Nguồn sự thật duy nhất:** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v386_arbiter_reports/domainX5_arbiter.md`
- **Độ bao phủ:** **18/18 lỗi đã xác nhận** (`17 CONSENSUS_ACCEPTED` + `1 ARBITER_CONFIRMED`; `0 ARBITER_REJECTED`)
- **Ràng buộc kỹ thuật:** Phân tách rạch ròi **`CODE_BUG`** (bản vá tận gốc `<= 500 LOC/file`) và **`RESEARCH_DESIGN`** (công tắc config/ablation có kiểm soát); mọi kiểm thử hồi quy đều là **Non-Mocked Regression Tests** chạy trực tiếp trên Warp/CPU runtime thật.

---

## 1. Bảng Tổng Hợp Phân Loại (`CODE_BUG` vs `RESEARCH_DESIGN`) — 18 Mục (`X5-C01` – `X5-C18`)

| ID | Mức độ | Phân loại chính | Trạng thái V386 | Tệp mã nguồn V386 chính | Bản chất xử lý (Root-Cause Fix / Config Switch) |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `X5-C01` | CRITICAL | `CODE_BUG` | `UNFIXED_IN_V386` | `mac_delivery_v383.py`, `train_one_hop_power_v365.py`, `train_joint_radio_v345.py` | Thay `gain_counts` không chặn bằng thế năng giảm bất định thực $\Delta m_{\text{GCS}}(\Theta) \in [0, 1]$ & bỏ thưởng peer gossip |
| `X5-C02` | CRITICAL | `CODE_BUG` *(+ `RESEARCH_DESIGN` `truth`)* | `PARTIAL_FIX_V386` | `mission_v288.py` | Chốt 1 chiều `ever_crossed` (xóa unlatch), giữ công tắc `require_truth_for_r2` cho ablation Zhang vs Xue |
| `X5-C03` | HIGH | `RESEARCH_DESIGN` *(+ `CODE_BUG` `components[e,1]`)* | `UNFIXED_IN_V386` | `mission_v288.py`, `radio_listen_world_v345.py` | Tách cột `components[e, 1]` khỏi `r2` (`CODE_BUG`); thêm switch `reward_gcs_ledger_only` + reset Xue Eq. (12) |
| `X5-C04` | MEDIUM | `CODE_BUG` | `PARTIAL_FIX_V386` | `radio_energy_v383.py`, `one_hop_energy_ledger_v386.py`, `train_joint_radio_v345.py`, `effective_runtime_manifest_v378.py` | Xuất `radio_idle_exact_j = (idle_w * listen_s) * funded_fraction`, nối `train_joint_radio_v345.py` & ghi manifest |
| `X5-C05` | HIGH | `CODE_BUG` | `PARTIAL_FIX_V386` | `mission_v288.py`, `mac_delivery_v383.py` | Bổ sung `wp.exp(-eta * age)` vào `mission_v288.py` và chia `/ 256.0` UQ8.8 trong `mac_delivery_v383.py` |
| `X5-C06` | HIGH | `CODE_BUG` | `PARTIAL_FIX_V386` | `one_hop_episode_metrics_v383.py` | Đọc `gcs_tp_active`/`gcs_fp`, tách `mission_return` vs `shaped_return`, bổ sung `mean_aoi_s`, `mission_success` |
| `X5-C07` | HIGH | `CODE_BUG` | `UNFIXED_IN_V386` | `train_one_hop_power_v365.py`, `compare_rf100_learner_v375.py` | Trung bình `mean_p_hello_w`/`mean_p_data_w` chỉ trên UAV `active`; sửa `active_uav_seconds *= dt_s` |
| `X5-C08` | HIGH | `RESEARCH_DESIGN` *(+ `CODE_BUG` `aoi_ewma`)* | `UNFIXED_IN_V386` | `mission_v79_parameters.py`, `mission_v79.py`, `mac_delivery_v383.py`, `mission_v79_kernels.py` | Đồng bộ `aoi_ewma = not static_raw_count` (`CODE_BUG`); thêm config `xue_aoi_shafer_discount` theo Eq. (9) |
| `X5-C09` | HIGH | `CODE_BUG` | `UNFIXED_IN_V386` | `mission_v79_reset_obs.py`, `compact_actor_obs_v370.py`, `network_peer_observation_v339.py`, `local_power_obs_v376.py` | Sửa mẫu số `obs[11]` (`2400` khi Data-Mule), `obs[12..13]` (`N_UAV=6`), bỏ/đồng bộ 3 chiều legacy `mission_mask` |
| `X5-C10` | MEDIUM | `RESEARCH_DESIGN` | `UNFIXED_IN_V386` | `zhang_local_ds_v280.py` | Thêm công tắc `local_ds_mode="patch3x3_frontier"` (22D từ sổ cái riêng) song song `"center_cell"` (2D legacy) |
| `X5-C11` | HIGH | `CODE_BUG` | `UNFIXED_IN_V386` | `metrics_v313.py` | Cộng `v383_control_lost_total + dsdv_control_lost` qua reset & đổi tên đủ 5 khóa `all_at_stop_*` cho Neighbor82 |
| `X5-C12` | HIGH | `CODE_BUG` | `UNFIXED_IN_V386` | `ds_correlation_mitigation.py`, `mission_v79.py`, `mission_v79_kernels.py` | Nối AR(1) / revisit cooldown vào `_sense_visible_lane_v249` trên GPU + sửa `SUM->MAX` & reset mask |
| `X5-C13` | HIGH | `CODE_BUG` | `UNFIXED_IN_V386` | `zhang_no_shield_v284.py` | Mặt nạ bit 6-UAV `swept_collided_mask & (~end_collided_mask)` trong `_extra_swept_penalty_v306` |
| `X5-C14` | HIGH | `CODE_BUG` | `UNFIXED_IN_V386` | `dual_fidelity_eval.py`, `source_workload_v330.py`, `hello_data_experiment_v338.py`, `v177_model_metrics.py` | Sửa `p95_aoi` denominator & safety success, PRNG seed mix & `try..finally`, `dt_s` goodput & PA, gỡ hardcode 6/15 |
| `X5-C15` | HIGH | `CODE_BUG` | `UNFIXED_IN_V386` | `observations.py`, `transition.py`, `delivery.py` | Xóa oracle `battery_j[p_id]`, thêm `sent_at > now` & E2E ACK window, đồng bộ `eta` và thứ tự `step()` |
| `X5-C16` | MEDIUM | `CODE_BUG` | `PARTIAL_FIX_V386` | `train_one_hop_power_v365.py`, `train_joint_radio_v345.py`, `one_hop_world_v365.py` | Khởi tạo/reset `prior_power = min(POWER_REF, max_w)`, tách `max_hello_power_w`/`max_data_power_w` bỏ default `.5` |
| `X5-C17` | MEDIUM | `CODE_BUG` | `PARTIAL_FIX_V386` | `zhang_obstacle3_v332.py` | Áp `_obstacle3_v385` cho cả DSDV/HELLO110 & xuất vector điểm biên gần nhất `(edx, edy)` thay vì tâm `(cx, cy)` |
| `X5-C18` | HIGH | `CODE_BUG` | `UNFIXED_IN_V386` | `train_one_hop_power_v365.py`, `metrics_v312.py` | Chụp snapshot `neighbor82_gcs_metrics` trước `world.auto_reset_gpu()` khi bước cuối vừa reset |

---

## 2. Nhóm Lỗi P0 — Chống Reward Hacking & Miễn Trừ IDLE Chính Xác (`X5-C01` – `X5-C05`)

### `X5-C01` [`CODE_BUG` — CRITICAL] — Hover Count-Farming & 5× Peer Gossip-Farming vô hạn qua `gcs_max_gain_v364`/`peer_max_gain_v364`
- **Phân tích gốc rễ & Bất biến toán học cần khôi phục:**
  - Trên nhánh `ACTIVE_NEIGHBOR82` (`static_raw_count=True`, `sensor_revisit_cooldown_steps=0`), mỗi tick 1 Hz đứng yên, UAV cộng tuyến tính `+1` vào bộ đếm thô của 11–12 ô trong FoV 100 m. `mac_delivery_v383.py:196-203` tính `gain_counts = max(0, np_v - prev_pmax) + max(0, nn_v - prev_nmax)` không bị chặn, rồi `train_one_hop_power_v365.py:339-342` (và `train_joint_radio_v345.py:86`) thưởng `+2.0 * delta_gcs + 0.2 * delta_peer`. Kết quả: 1 UAV hover + gossip kiếm `+33.0` đến `+36.0/step` (`+32,400`–`+33,000`/episode) dù $m(U) \to 0$.
  - **Bất biến Potential-Based Bounded Gain (Zhang 2024 Eq. 27 / Xue 2026 Eq. 14):** Phần thưởng phụ trợ cho ô $c$ tại GCS phải bằng độ giảm bất định thực sự trên DS simplex:
    $$\Delta \Phi_{\text{GCS}}(c) = \max\Big(0,\; m_{\text{GCS}}^{\text{prev}}(\Theta_c) - m_{\text{GCS}}^{\text{new}}(\Theta_c)\Big) \implies \sum_{t=0}^T \Delta \Phi_{\text{GCS}}(c, t) \le 1.0$$
    Xóa bỏ phần thưởng peer gossip (`w_peer = 0.0`) để triệt tiêu 5× gossip-farming.
- **Bản vá tận gốc (`CODE_BUG`, `< 50 LOC/file`):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py`:
  ```diff
  --- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py
  +++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py
  @@ -186,18 +186,28 @@
  -                    prev_pmax = old_pos
  -                    prev_nmax = old_neg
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
  +                            prev_pmax_f = wp.max(prev_pmax_f, float(s.ledger_pos[e, rx, other, cid]) * inv_scale)
  +                            prev_nmax_f = wp.max(prev_nmax_f, float(s.ledger_neg[e, rx, other, cid]) * inv_scale)
  +                    new_pmax_f = wp.max(prev_pmax_f, float(np_v) * inv_scale)
  +                    new_nmax_f = wp.max(prev_nmax_f, float(nn_v) * inv_scale)
  +                    if new_pmax_f > prev_pmax_f or new_nmax_f > prev_nmax_f:
  +                        ds_prev = _ds_v79(prev_pmax_f, prev_nmax_f, dims.ds_logmf, dims.ds_logme)
  +                        ds_new = _ds_v79(new_pmax_f, new_nmax_f, dims.ds_logmf, dims.ds_logme)
  +                        u_drop = wp.max(0.0, ds_prev[2] - ds_new[2])
                           if rx == dims.gcs_id:
  -                            wp.atomic_add(s.gcs_max_gain_v364, e, gain_counts)
  +                            wp.atomic_add(s.gcs_u_drop_f32_v386, e, u_drop)
                           else:
  -                            wp.atomic_add(s.peer_max_gain_v364, e, gain_counts)
  +                            wp.atomic_add(s.peer_u_drop_f32_v386, e, u_drop)
  ```
  *(Giữ nguyên bộ đếm `gcs_max_gain_v364`/`peer_max_gain_v364` cho telemetry sau khi chia UQ8.8 ở `X5-C05`, nhưng không đưa trực tiếp vào hàm thưởng).*
  - `scripts/gpu/train_one_hop_power_v365.py:339-342` & `scripts/gpu/train_joint_radio_v345.py:86`: Truyền `delta['gcs_u_drop_f32_v386']` cho `novel_entries` và xóa hạng tử `+ .2 * peer_novel_entries` trong `shaping` (`shaping = 2.0 * novel_entries - 10.0 * avoidable_energy - 0.02 * tries`).
- **Edge-Case:** Phân mảnh 3 gói `(1, 2, 3)` vs 1 gói `(3)` cho cùng tổng $\Delta m(\Theta)$ chính xác đến `< 1e-6`. Hover 1000 bước trên 11 ô cho tổng `gcs_u_drop_f32_v386 <= 11.0`.
- **Non-Mocked Regression Test (`tests/v386_x5/test_x5_c01_bounded_potential.py`):** Khởi tạo `OneHopWorldV365(envs=1, neighbor82_v377=True)`, ép 1 UAV đứng yên gần GCS và phát liên tục 50 bước sang GCS + 5 peer: khẳng định `sum(gcs_u_drop_f32_v386) <= 12.0` và tổng `shaping` bị chặn `< 25.0` (loại bỏ `+32,400`).

---

### `X5-C02` [`CODE_BUG` + `RESEARCH_DESIGN` — CRITICAL] — Discovery Oscillation Farming do `v288_was_above` unlatch trong `mission_v288.py`
- **Phân tích gốc rễ & Phân tách rạch ròi:**
  - **`CODE_BUG`:** `mission_v288.py:80-82` gán `above[e, c] = 0` mỗi khi $m(F) < \tau$, cho phép 1 ô dao động quanh ngưỡng `0.95` kích hoạt `+10.0` lặp vô hạn (`+40.0` trong 7 bước; trung bình `1.221` lần/ô, tối đa `6` lần/100 s).
  - **`RESEARCH_DESIGN`:** Tham số cấu hình `r2_require_truth_v386: bool` cho phép chọn giữa Zhang (2024) Eq. (28) thuần (`False`, không nhân `truth`) và cấu hình production an toàn (`True`, chỉ thưởng mục tiêu thật `truth[e, c] != 0`).
- **Bản vá tận gốc (`CODE_BUG` + Config Switch, `< 20 LOC`):**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py`:
  ```diff
  --- a/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
  +++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
  @@ -79,4 +79,6 @@
           currently_above=ds[0]>=threshold
  -        if currently_above and above[e,c]==wp.uint8(0):
  -            crossings[e,c]=wp.uint8(1)
  -        above[e,c]=wp.uint8(1) if currently_above else wp.uint8(0)
  +        # CODE_BUG fix: chốt vĩnh viễn 1 chiều trong episode (không bao giờ unlatch)
  +        truth_ok = (truth[e,c] != wp.uint8(0)) if require_truth != 0 else True
  +        if currently_above and above[e,c]==wp.uint8(0) and truth_ok:
  +            crossings[e,c]=wp.uint8(1)
  +            above[e,c]=wp.uint8(1)
  ```
- **Edge-Case:** Chuỗi dao động $(2,0)\to(2,1)\to(3,1)\to(3,2)\to(4,2)\to(5,3)$ trên 1 ô chỉ kích hoạt `crossings == 1` đúng 1 lần tại $(2,0)$. Reset tập xóa sạch `v288_was_above`.
- **Non-Mocked Regression Test (`tests/v386_x5/test_x5_c02_latched_r2.py`):** Chạy trực tiếp `_compute_zhang_reward_v288` trên Warp với chuỗi 7 bước dao động nêu trên: khẳng định tổng `v288_discovery_bonus` bằng đúng `10.0` (với `require_truth=0`) và `0.0` trên ô trống `truth=0` (với `require_truth=1`).

---

### `X5-C03` [`RESEARCH_DESIGN` + `CODE_BUG` — HIGH] — `mission_v288.py` dùng sổ cái toàn tri không qua 802.11b, làm hỏng `components[e,1]` và thiếu reset Xue Eq. (12)
- **Phân tích gốc rễ & Phân tách rạch ròi:**
  - **`CODE_BUG` (`mission_v288.py:117`):** `components[e, 1] += r2` trộn lẫn cột GCS delivery (`components[:, 1]` của `_reward_v79`) với team crossing `r2` của V288. Cần tách riêng `components[e, 6] += r2` (hoặc cột chuyên biệt chưa sử dụng trong 8-component ABI) để bảo toàn bất biến tổng `components.sum(-1) == reward` mà không làm đục telemetry GCS.
  - **`RESEARCH_DESIGN` (`mission_v288.py:64-65` & Xue Eq. 12):** Bổ sung 2 công tắc cấu hình tường minh trong `MissionV79Params`:
    1. `v288_gcs_ledger_only: bool = True` (mặc định cho mạng 802.11b/Neighbor82: đọc `net.ledger_pos[e, gcs_id, u, c]` thay vì `ledger[e, u, u, c]`, bắt buộc gói phải qua mạng vô tuyến mới có `r1, r2`; đặt `False` khi chạy ablation Zhang 2024 không mạng).
    2. `xue_clear_confirmed_target: bool = True`: khi ô mục tiêu đã xác nhận lần đầu (`above[e, c]` chuyển `0 -> 1`), đặt `target_cleared[e, c] = 1` theo Xue (2026) Eq. (12) để tránh xác nhận lặp.
- **Bản vá tận gốc (`< 30 LOC`):**
  ```diff
  --- a/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
  +++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
  @@ -64,7 +64,8 @@
           for u in range(N_UAV):
  -            if net.ledger_gen[e,u,u,c] >= 0:
  +            rx = gcs_id if gcs_ledger_only != 0 else u
  +            if net.ledger_gen[e,rx,u,c] >= 0:
                   factor=1.0 if static_raw_count!=0 else 1.0/256.0
  -                plus=float(net.ledger_pos[e,u,u,c])*factor
  -                minus=float(net.ledger_neg[e,u,u,c])*factor
  +                plus=float(net.ledger_pos[e,rx,u,c])*factor
  +                minus=float(net.ledger_neg[e,rx,u,c])*factor
  @@ -114,4 +115,4 @@
           components[e,0]+=r1
  -        components[e,1]+=r2
  +        components[e,6]+=r2  # Không trộn r2 (V288) vào cột GCS delivery components[e,1]
  ```
- **Edge-Case:** Kịch bản im lặng vô tuyến (`chosen = 0`) với `v288_gcs_ledger_only=True`: `r1 == 0.0`, `r2 == 0.0`, `components[e, 1]` giữ nguyên sạch chỉ chứa GCS delivery.
- **Non-Mocked Regression Test (`tests/v386_x5/test_x5_c03_gcs_coupled_and_components.py`):** Chạy `OneHopWorldV365` 20 bước với `chosen = 0`: khẳng định `v288_cognitive_bonus == 0.0`, `v288_discovery_bonus == 0.0`, và `reward_components.sum(-1) == reward`.

---

### `X5-C04` [`CODE_BUG` — MEDIUM] — Tồn dư `funded_idle_baseline_v386`: over-exempt RX trên bước cạn pin, bỏ sót `train_joint_radio_v345.py` & thiếu manifest
- **Phân tích gốc rễ:**
  - Trong `radio_energy_v383.py:53-54`, khi UAV cạn pin giữa bước (`0 < funded_fraction < 1`), `radio_listen_energy_j` được nhân `funded_fraction`. Nhưng `one_hop_energy_ledger_v386.py:64-65` tính `idle_exposure = idle_w * (dt_s - tx_s)` không nhân `funded_fraction`, nên `min(listen, idle_exposure)` hấp thụ luôn phần năng lượng giải mã RX `(rx_w - idle_w) * decoded_s * funded_fraction` (`+11.5%` over-exempt). Ngoài ra `train_joint_radio_v345.py:189-190` chưa truyền `radio_idle_baseline_j`, và `effective_runtime_manifest_v378.py:55-91` thiếu metadata `funded_idle_baseline_v386`.
- **Bản vá tận gốc (`CODE_BUG`, `< 35 LOC/file`):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py`:
  ```diff
  --- a/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
  +++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
  @@ -15,6 +15,7 @@
       actual[e,u]=0.0
       net.radio_listen_energy_j[e,u]=0.0
  +    net.radio_idle_exact_j[e,u]=0.0
  @@ -39,12 +40,14 @@
       listen_j=0.0
  +    idle_only_j=0.0
       if dims.radio_listen_energy!=0:
           listen_s=wp.max(0.0,dt_s-float(total_us)*1.e-6)
           decoded_s=wp.min(listen_s,wp.max(0.0,float(net.rx_decoded_airtime_us[e,u])*1.e-6))
  -        listen_j=idle_w*listen_s+(rx_w-idle_w)*decoded_s
  +        idle_only_j=idle_w*listen_s
  +        listen_j=idle_only_j+(rx_w-idle_w)*decoded_s
           joules+=listen_j
  @@ -52,3 +55,4 @@
       if dims.radio_listen_energy!=0:
           funded_fraction=actual[e,u]/joules if joules>0.0 else 0.0
           net.radio_listen_energy_j[e,u]=listen_j*funded_fraction
  +        net.radio_idle_exact_j[e,u]=idle_only_j*funded_fraction
  ```
  - `scripts/gpu/one_hop_energy_ledger_v386.py:62-65`: Đọc trực tiếp `idle_exact = wp.to_torch(n['radio_idle_exact_j']).detach().cpu()[:, :6].float()` nhân mask `funded`, loại bỏ hoàn toàn sai số `min(listen, idle_exposure)`.
  - `scripts/gpu/train_joint_radio_v345.py:189-190`: Truyền `radio_idle_baseline_j=funded_idle_baseline_v386(world, active, radio_idle_power_w)`.
  - `scripts/gpu/effective_runtime_manifest_v378.py:70-77`: Thêm `'radio_idle_exemption': 'funded_idle_exact_v386'` và `'shaping_weights': {'gcs': 2.0, 'peer': 0.0, 'avoidable_j': -10.0, 'retry': -0.02}`.
- **Edge-Case:** `battery_pre = 0.05 J, dt = 0.25 s, idle_w = 0.2 W, rx_w = 0.25 W, decoded_s = 0.25 s` (`listen_j = 0.0625 J, funded_fraction = 0.80`): `radio_idle_exact_j = 0.05 * 0.80 = 0.0400 J`, phần RX decode `0.0125 * 0.80 = 0.0100 J` vẫn được hạch toán đúng là `avoidable_energy` (0% over-exempt).
- **Non-Mocked Regression Test (`tests/v386_x5/test_x5_c04_funded_idle_exact.py`):** Chạy `debit_actual_radio_v383` + `funded_idle_baseline_v386` với `battery_pre = 0.05 J, decoded_s = 0.25 s, dt_s = 0.25 s`: khẳng định `exempt == pytest.approx(0.0400, abs=1e-6)` (không phải `0.0500` hay `0.04494`).

---

### `X5-C05` [`CODE_BUG` — HIGH] — Bản vá UQ8.8 `/256.0` trong `mission_v288.py` thiếu `wp.exp(-eta * age)` & `mac_delivery_v383.py` phóng đại `256×`
- **Phân tích gốc rễ:** `mission_v288.py:66-68` đã thêm `factor = 1.0/256.0` nhưng không nhân `wp.exp(-eta * age_s)` khi `static_raw_count == 0`, gây sai lệch `+0.6069` ở `age=100 s, eta=0.02`. Đồng thời `mac_delivery_v383.py:196-203` vẫn chưa chia `256.0` (đã sửa đồng thời trong `X5-C01`).
- **Bản vá tận gốc (`CODE_BUG`, `< 20 LOC`):**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py`:
  ```diff
  --- a/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
  +++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
  @@ -55,16 +55,21 @@
                                      logmf: float,logme:float,threshold:float,
  -                                   zhang_max: int, static_raw_count:int):
  +                                   zhang_max: int, static_raw_count:int,
  +                                   eta: float, now_step: int, dt_s: float):
           ...
           for u in range(N_UAV):
               rx = gcs_id if gcs_ledger_only != 0 else u
  -            if net.ledger_gen[e,rx,u,c] >= 0:
  -                factor=1.0 if static_raw_count!=0 else 1.0/256.0
  +            gen = int(net.ledger_gen[e, rx, u, c])
  +            if gen >= 0:
  +                if static_raw_count != 0:
  +                    factor = 1.0
  +                else:
  +                    age_s = wp.max(0.0, float(now_step - gen) * dt_s)
  +                    factor = wp.exp(-eta * age_s) / 256.0
                   plus=float(net.ledger_pos[e,rx,u,c])*factor
                   minus=float(net.ledger_neg[e,rx,u,c])*factor
  ```
- **Edge-Case:** `static_raw_count == 1`: `factor = 1.0`, hành vi giống hệt V386 cũ. `gen > now_step`: `wp.max(0.0, ...)` chặn `exp(+x) > 1`.
- **Non-Mocked Regression Test (`tests/v386_x5/test_x5_c05_uq88_decay.py`):** Chạy `_compute_zhang_reward_v288` với `ledger_pos = 512`, `static_raw_count = 0`, `eta = 0.02`, `age_s = 100.0`: khẳng định $m(F) = 1 - 0.2^{2 e^{-2}} \approx \mathbf{0.3531}$ trong sai số `< 1e-5` (loại bỏ `0.9600`).

---

## 3. Nhóm Lỗi Episode Metrics, Cổng RF100, AoI-DS, Actor Obs & DSDV FIFO (`X5-C06` – `X5-C11`)

### `X5-C06` [`CODE_BUG` — HIGH] — `one_hop_episode_metrics_v383.py` dùng `gcs_tp`/`gcs_fp_ever` và trộn `mission_return` với shaped `return`
- **Phân tích gốc rễ:**
  - `scripts/gpu/one_hop_episode_metrics_v383.py:14, 18` đọc `b['gcs_tp']` và `b['gcs_fp_ever']` (ever-latched) thay vì trạng thái active cuối tập `b['gcs_tp_active']` và `b['gcs_fp']`.
  - Dòng 15–22 chỉ lưu `return` đã cộng shaping (có thể bị farm), không lưu `mission_return`, `mean_aoi_s`, `team_coverage_pct`, `mission_success`.
- **Bản vá tận gốc (`CODE_BUG`, `< 45 LOC`):**
  - `scripts/gpu/one_hop_episode_metrics_v383.py`:
  ```diff
  --- a/scripts/gpu/one_hop_episode_metrics_v383.py
  +++ b/scripts/gpu/one_hop_episode_metrics_v383.py
  @@ -3,30 +3,50 @@
   import numpy as np
   
   def new_episode_state(envs):
  -    return dict(returns=[0.0]*envs,episodes=0,totals={},counts={},termination_reasons={},recent=[])
  +    return dict(returns=[0.0]*envs,mission_returns=[0.0]*envs,episodes=0,totals={},counts={},termination_reasons={},recent=[])
   
  -def capture_completed_episodes(world,reward,state):
  +def capture_completed_episodes(world,reward,state,mission_reward=None):
       b=world.buffers
       returns=np.asarray(state['returns'],dtype=np.float64)+reward.detach().cpu().numpy()
  +    m_step=np.zeros_like(returns) if mission_reward is None else mission_reward.detach().cpu().numpy()
  +    m_returns=np.asarray(state.get('mission_returns',[0.0]*len(returns)),dtype=np.float64)+m_step
       done=b['done'].numpy().astype(bool)
  +    net=world.network.data
  +    now_s=net['now'].numpy().astype(np.float64)*1e-6
  +    gcs_latest=net['gcs_latest'].numpy()
  +    ledger_gen=net['ledger_gen'].numpy()
  +    n_uav,gcs_id=int(world.network.dims.n_uav),int(world.network.dims.gcs_id)
       for e in np.flatnonzero(done):
           targets=int(b['truth'].numpy()[e].sum())
  -        tp=int(b['gcs_tp'].numpy()[e].sum())
  +        tp=int((b['gcs_tp_active'] if 'gcs_tp_active' in b else b['gcs_tp']).numpy()[e].sum())
  +        fp=int((b['gcs_fp'] if 'gcs_fp' in b else b['gcs_fp_ever']).numpy()[e].sum())
  +        safety_failed=bool(b['failed'].numpy()[e]!=0)
  +        known=gcs_latest[e]>=0
  +        mean_aoi=float(np.mean(np.maximum(0.0,now_s[e]-gcs_latest[e][known]*float(world.params.dt_s)))) if np.any(known) else None
  +        team_cov=100.0*float(np.any(ledger_gen[e,:n_uav,:,:]>=0,axis=(0,1)).mean())
  +        mission_ok=float(targets>0 and tp>=targets and not safety_failed)
           record=dict(world=int(e),episode_id=int(b['episode_id'].numpy()[e]),
               length_steps=int(b['episode_step'].numpy()[e]),
  -            return_=float(returns[e]),gcs_true_positives=tp,
  -            gcs_false_positives=int(b['gcs_fp_ever'].numpy()[e].sum()),
  +            return_=float(returns[e]),mission_return=float(m_returns[e]),
  +            gcs_true_positives=tp,gcs_false_positives=fp,
               target_coverage=tp/targets if targets else None,
  +            mean_aoi_s=mean_aoi,team_coverage_pct=team_cov,
  +            safety_failed=float(safety_failed),mission_success=mission_ok,
               termination_reason=int(b['termination_reason'].numpy()[e]),
               terminated=bool(b['terminated'].numpy()[e]),truncated=bool(b['truncated'].numpy()[e]))
           record['return']=record.pop('return_')
           state['episodes']+=1
  -        for key in ('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage'):
  +        for key in ('length_steps','return','mission_return','gcs_true_positives','gcs_false_positives',
  +                    'target_coverage','mean_aoi_s','team_coverage_pct','safety_failed','mission_success'):
               if record[key] is not None:
                   state['totals'][key]=state['totals'].get(key,0.0)+record[key]
                   state.setdefault('counts',{})[key]=state['counts'].get(key,0)+1
           ...
           returns[e]=0.0
  +        m_returns[e]=0.0
       state['returns']=returns.tolist()
  +    state['mission_returns']=m_returns.tolist()
  ```
  - Cập nhật `train_one_hop_power_v365.py:375`: `capture_completed_episodes(world, reward, episode_state, mission_reward=mission)`.
- **Edge-Case:** Checkpoint cũ thiếu `mission_returns`: `.get('mission_returns', ...)` xử lý an toàn. `targets == 0`: `target_coverage = None` và `counts['target_coverage']` không tăng.
- **Non-Mocked Regression Test (`tests/v386_x5/test_x5_c06_episode_metrics.py`):** Tạo 2 env hoàn thành trong `OneHopWorldV365` với `gcs_tp=15, gcs_tp_active=9, gcs_fp=1, gcs_fp_ever=4`: khẳng định `mean_gcs_true_positives == 9.0` (chỉ env hoàn thành), `mean_gcs_false_positives == 1.0`, `mean_mission_return != mean_return` khi có shaping, và `mean_aoi_s` hữu hạn.

---

### `X5-C07` [`CODE_BUG` — HIGH] — `mean_p_hello_w`/`mean_p_data_w` ép UAV chết về `P_MIN` làm sập `compare_rf100_learner_v375.py`, và `active_uav_seconds` thiếu `* dt_s`
- **Phân tích gốc rễ:**
  - `scripts/gpu/train_one_hop_power_v365.py:263-270, 436-437`: cộng cả `P_MIN = 0.025 W` của UAV đã chết (`active == False`) vào `power_hello_sum`/`power_data_sum` và chia cho `envs * 6 * end_step`. Chỉ cần 1 UAV hết pin giữa tập ở `fixed_hello_learn_data` (`CAP = 0.1 W`), `mean_p_hello_w = 0.09375 W` khiến `compare_rf100_learner_v375.py:63-66` crash `RuntimeError`.
  - Dòng 307: `sum_fields['active_uav_seconds'] += int((battery_pre > 0).sum())` thiếu nhân `float(world.params.dt_s)` (sai khi `dt_s != 1.0`).
- **Bản vá tận gốc (`CODE_BUG`, `< 15 LOC`):**
  - `scripts/gpu/train_one_hop_power_v365.py`:
  ```diff
  --- a/scripts/gpu/train_one_hop_power_v365.py
  +++ b/scripts/gpu/train_one_hop_power_v365.py
  @@ -267,4 +267,6 @@
  -        power_hello_sum+=float(h.sum())
  -        power_data_sum+=float(d.sum())
  +        active_f=active.to(torch.float32)
  +        power_hello_sum+=float((h*active_f).sum())
  +        power_data_sum+=float((d*active_f).sum())
  +        sum_fields['active_power_samples']+=int(active.sum())
  @@ -306,2 +308,2 @@
  -        sum_fields['active_uav_seconds']+=int((battery_pre>0).sum())
  +        sum_fields['active_uav_seconds']+=float((battery_pre>0).sum())*float(world.params.dt_s)
  @@ -435,3 +437,4 @@
  -            'mean_p_hello_w':power_hello_sum/(envs*6*end_step),
  -            'mean_p_data_w':power_data_sum/(envs*6*end_step),
  +            'mean_p_hello_w':(power_hello_sum/sum_fields['active_power_samples'] if sum_fields['active_power_samples']>0 else None),
  +            'mean_p_data_w':(power_data_sum/sum_fields['active_power_samples'] if sum_fields['active_power_samples']>0 else None),
  ```
- **Edge-Case:** Toàn bộ UAV chết ngay từ đầu (`active_power_samples == 0`): trả `None` thay vì `ZeroDivisionError`. Chế độ `fixed_both_learn_route`: luôn giữ chính xác `0.100000 W` dù 5/6 UAV chết giữa tập.
- **Non-Mocked Regression Test (`tests/v386_x5/test_x5_c07_active_power_and_rf100.py`):** Chạy `train_one_hop_power_v365` chế độ `fixed_both_learn_route` với 1 UAV cạn pin ở bước 3/6: khẳng định `abs(r['mean_p_hello_w'] - 0.1) < 1e-6`, `abs(r['mean_p_data_w'] - 0.1) < 1e-6`, vượt qua assertion của `compare_rf100_learner_v375.py`.

---

### `X5-C08` [`RESEARCH_DESIGN` + `CODE_BUG` — HIGH] — Production Neighbor82 tắt AoI-DS (`ds_aoi_eta=0.0`), `mission_v79.py:144` hardcode `aoi_ewma=True`, và count-aging lệch Xue Eq. (9)
- **Phân tích gốc rễ & Phân tách rạch ròi:**
  - **`CODE_BUG` (`mission_v79.py:144` & `dempster_shafer.py`):** `mission_v79.py:144` hardcode `aoi_ewma=True`, ép `mac_delivery_v383.py:156-162` chạy nhánh `gen > old_g` thay vì nhánh `else:` lấy `max(np_v, nn_v)` ngay cả khi `static_raw_count=True`. Đồng thời công thức count-aging $p' = p \cdot \psi$ trong `mission_v79_kernels.py:328-330` sai lệch tới `+127.6%` – `+390.4%` so với chiết khấu khối tin Shafer $\psi \cdot m(F)$ của Xue (2026) Eq. (9).
  - **`RESEARCH_DESIGN` (`mission_v79_parameters.py:15-16`):** Quy định hiện tại chặn `zhang_max_fusion_v364=True` đi cùng `ds_aoi_eta > 0.0`. Cần chuyển thành công tắc ablation có kiểm soát `xue_shafer_discount_v386: bool = True` cho phép chạy cả: (a) Zhang 2024 thuần (`ds_aoi_eta=0.0, static_raw_count=True`) và (b) Xue 2026 AoI-DS (`ds_aoi_eta > 0.0, xue_shafer_discount_v386=True`).
- **Bản vá tận gốc (`< 35 LOC/file`):**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:144`: Sửa `aoi_ewma = int(not bool(params.static_raw_count))` thay vì hardcode `True`.
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py:15-16`: Cho phép `zhang_max_fusion_v364=True` khi `ds_aoi_eta > 0.0` nếu `xue_shafer_discount_v386=True`.
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_ds.py`: Bổ sung `@wp.func def _shafer_discount_v386(ds: wp.vec3, age_s: float, eta: float) -> wp.vec3` thực hiện đúng Xue Eq. (9): `psi = wp.exp(-eta * wp.max(0.0, age_s))`, trả `wp.vec3(psi * ds[0], psi * ds[1], 1.0 - psi * (ds[0] + ds[1]))`, và gọi sau `_ds_v79` ở `_fuse_uq88_v364` / `_reward_v79` khi `xue_shafer_discount_v386 != 0`.
- **Edge-Case:** `eta == 0.0` hoặc `age_s <= 0.0`: `psi = 1.0`, bảo toàn simplex chính xác. `age_s = 50 s, eta = 0.02, N_+=3, mf=0.80`: cho `0.364936` khớp giải tích Xue Eq. (9) (không phải `0.8307`).
- **Non-Mocked Regression Test (`tests/v386_x5/test_x5_c08_xue_eq9_and_aoi_ewma.py`):** Kiểm tra `world.network.dims.aoi_ewma == 0` khi `static_raw_count=True`; kiểm tra kernel `_shafer_discount_v386(_ds_v79(3, 0, ...), 50.0, 0.02)[0] == pytest.approx(0.364936, abs=1e-6)`.

---

### `X5-C09` [`CODE_BUG` — HIGH] — Bão hòa `obs[11]` tại 16.7% Data-Mule, sai mẫu số `obs[12..13]` (`6/7`) & 3 chiều legacy `mask[e,u,0..2]` mâu thuẫn `hop_mask_v365`
- **Phân tích gốc rễ:**
  - `mission_v79_reset_obs.py:216, 224, 238`: `obs[11]` chia cho `NUM_CELLS=400` thay vì `N_UAV * NUM_CELLS = 2400` khi `enable_data_mule != 0`; `obs[12]` chia `(N_UAV+1)*N_UAV*NUM_CELLS` thay vì `N_UAV*N_UAV*NUM_CELLS`; `obs[13]` chia `7.0` thay vì `float(N_UAV)`.
  - `compact_actor_obs_v370.py:20` giữ lại 3 chiều legacy `mission_mask` (`[77:80]`, chiều 77 là hằng số chết `1.0`, chiều `[78:80]` dùng multi-hop mâu thuẫn với `hop_mask_v365` 1-hop ở `[-8:]`).
- **Bản vá tận gốc (`CODE_BUG`, `< 25 LOC/file`):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py`:
  ```diff
  --- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py
  +++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py
  @@ -216,1 +216,2 @@
  -        obs[e, u, 11] = wp.min(1.0, float(dirty_cnt) / float(NUM_CELLS))
  +        dirty_cap = float(N_UAV * NUM_CELLS) if dims.enable_data_mule != 0 else float(NUM_CELLS)
  +        obs[e, u, 11] = wp.min(1.0, float(dirty_cnt) / dirty_cap)
  @@ -224,1 +224,1 @@
  -        obs[e, u, 12] = float(wm_cnt) / float((N_UAV + 1) * N_UAV * NUM_CELLS)
  +        obs[e, u, 12] = float(wm_cnt) / float(N_UAV * N_UAV * NUM_CELLS)
  @@ -238,1 +238,1 @@
  -        obs[e, u, 13] = float(rcount) / 7.0
  +        obs[e, u, 13] = float(rcount) / float(N_UAV)
  ```
  - `scripts/gpu/compact_actor_obs_v370.py` & `scripts/gpu/one_hop_world_v365.py`: Trong `hop_observation95_v365`, đồng bộ trực tiếp `obs[..., 85] = 1.0` (silent luôn hợp lệ), `obs[..., 86] = hop_mask[..., 1:7].any(-1)` (peer 1-hop), `obs[..., 87] = hop_mask[..., 7]` (GCS 1-hop), và loại bỏ 3 chiều legacy chết ở phiên bản ABI mới `compact_clean_v386` (trong `local_power_obs_v376.py` cũng prune sạch nếu dùng `compact_clean_v386`).
- **Edge-Case:** `enable_data_mule=1` với `1200/2400` ô dirty $\implies$ `obs[11] == 0.50` (không bão hòa `1.0`). Khi tất cả 6 hàng xóm tắt, `obs[..., 86:88] == 0.0` khớp hoàn toàn `hop_mask[..., 1:8]`.
- **Non-Mocked Regression Test (`tests/v386_x5/test_x5_c09_obs_norm_and_mask_sync.py`):** Chạy `OneHopWorldV365` ở `enable_data_mule=1` với `1200` dirty entries: khẳng định `obs[0, 0, 11] == pytest.approx(0.5)` và kiểm tra qua 20 bước không bao giờ xảy ra `obs[..., 86] != hop_mask[..., 1:7].any(-1)`.

---

### `X5-C10` [`RESEARCH_DESIGN` — MEDIUM] — Actor 88D/89D/90D chỉ quan sát duy nhất 1 ô DS 50 m (`obs[14:16]`), mù với 10/11 FoV 100 m
- **Phân tích gốc rễ (`RESEARCH_DESIGN`):** `zhang_local_ds_v280.py:33-41` rút gọn bản đồ niềm tin không gian xuống 1 ô `cid = cy * 20 + cx` (2 chiều `m_F, m_U`), khiến Actor MLP không có gradient hướng tới vùng chưa quét trong FoV 100 m.
- **Thiết kế công tắc config có kiểm soát (`< 45 LOC`):**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py`: Giữ mặc định legacy `"center_cell"` (2D) cho tương thích checkpoint cũ, và bổ sung chế độ cấu hình `local_ds_mode="patch3x3_frontier"` (22D: 9 ô xung quanh $\times 2$ kênh `(m_F, m_U)` + 4 trung bình bất định $m_U$ theo 4 hướng Đ/T/N/B). Toàn bộ chỉ đọc từ sổ cái riêng `rx = u` (`net.ledger_*[e, u, :, cid]`) — bảo toàn tuyệt đối Dec-POMDP.
- **Edge-Case:** Ô nằm ngoài biên bản đồ `[0, 19]` được pad `(0.0, 0.0)` an toàn. Sửa sổ cái của đồng đội `v != u` không làm thay đổi 1 bit nào của UAV `u`.
- **Non-Mocked Regression Test (`tests/v386_x5/test_x5_c10_local_ds_frontier.py`):** Chạy kernel `_local_ds_patch3x3_frontier_v386` với ô `(cx+1, cy)` đã quét vs `(cx-1, cy)` đã quét: khẳng định `||out_east - out_west||_2 > 0.5` và bất biến `100%` khi thay đổi sổ cái của peer `v != u`.

---

### `X5-C11` [`CODE_BUG` — HIGH] — `metrics_v313.py` tắt kiểm tra `dsdv_control_lost > 0` trên Neighbor82, bỏ qua `v383_control_lost_total` & sót đổi tên 5 khóa `all_at_stop_*`
- **Phân tích gốc rễ:**
  - `metrics_v313.py:76`: Chỉ kiểm tra `control_lost` của tập hiện tại, bỏ qua `v383_control_lost_total` từ các tập đã reset trước đó, và không báo cờ mất gói điều khiển cho Neighbor82.
  - `metrics_v313.py:33-35`: Chỉ đổi tên khóa bắt đầu bằng `active_dsdv_`, bỏ sót 5 khóa `all_at_stop_control_*` / `all_at_stop_trigger_*` mới ở dòng `120-124`.
- **Bản vá tận gốc (`CODE_BUG`, `< 20 LOC`):**
  - `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py`:
  ```diff
  --- a/research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py
  +++ b/research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py
  @@ -32,4 +32,12 @@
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
  @@ -73,5 +81,7 @@
       control_enqueued = get('dsdv_control_enqueued')
       control_lost = get('dsdv_control_lost')
  +    total_control_lost = get('v383_control_lost_total') + control_lost
       control_backlog = net.data['dsdv_ctrl_count'].numpy().astype(np.int64)
  -    if np.any(control_lost > 0) and net.routing_profile == 'dsdv':
  +    if np.any(total_control_lost > 0) and net.routing_profile == 'dsdv':
           raise RuntimeError('Bounded Warp DSDV control FIFO dropped packet(s); source parity INVALID')
  ```
  *(Đồng thời thêm trường `'control_fifo_valid': bool(not np.any(total_control_lost > 0))` vào dict trả về cho cả DSDV và Neighbor82).*
- **Edge-Case:** Sau reset 1 tập DSDV bị mất 5 gói (`v383_control_lost_total = [5], dsdv_control_lost = [0]`): dòng 85 ném ngay `RuntimeError` thay vì lọt qua `scientific_pdr_counter_valid = True`.
- **Non-Mocked Regression Test (`tests/v386_x5/test_x5_c11_metrics_v313_fifo.py`):** Trên mạng DSDV thật, gán `v383_control_lost_total[0] = 5` và gọi `read_production_metrics(net)` $\implies$ khẳng định `pytest.raises(RuntimeError)`; trên Neighbor82, kiểm tra `read_neighbor82_production_metrics_v381(net)` không còn khóa trần `all_at_stop_trigger_*` nào.

---

## 4. Nhóm Lỗi Tương Quan Cảm Biến, Va Chạm Swept, Metrics Thực Nghiệm, CPU/GPU Parity & Snapshot (`X5-C12` – `X5-C18`)

### `X5-C12` [`CODE_BUG` — HIGH] — `ds_correlation_mitigation.py` tách rời khỏi Warp runtime & `sensor_revisit_cooldown_steps = 0` gây bùng phát False Positive
- **Phân tích gốc rễ:**
  - `DSCorrelationMitigator` (`ds_correlation_mitigation.py:55-153`) không được nối vào bất kỳ kernel GPU hay môi trường CPU nào; `mission_v79.py:82` để `sensor_revisit_cooldown_steps = 0`. Hai lần báo giả 1 Hz liên tiếp trên 1 ô trống ($m_f = 0.80$) cho $m_T = 1 - 0.2^2 = 0.9600 \ge 0.95$, trực tiếp nuôi sống `X5-C01` và `X5-C02`.
  - Ngoài ra, `ds_correlation_mitigation.py` cộng dồn (`SUM`) thay vì `MAX` theo origin và chưa reset `uav_pos_mask` khi reset tập.
- **Bản vá tận gốc (`CODE_BUG`, `< 45 LOC/file`):**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:82`: Thêm trường cấu hình `sensor_ar1_rho: float = 0.7` (cho phép đặt `0.0` khi chạy ablation i.i.d.) và `sensor_revisit_cooldown_steps: int = 3` cho chế độ `static_raw_count=True`.
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:304-323`: Trong `_sense_visible_lane_v249`, lưu `last_sense_step[e, u, cid]` và tính `dt_rev = step - last_sense_step[e, u, cid]`:
    - Nếu `static_raw_count != 0` và `cooldown_steps > 0` và `last_sense_step >= 0` và `dt_rev < cooldown_steps`: bỏ qua cập nhật lặp.
    - Nếu `static_raw_count == 0`: tính trọng số AR(1) `w_eff = 1.0 if last_sense_step < 0 else (1.0 - wp.pow(ar1_rho, float(dt_rev)))` và cộng `int(wp.round(256.0 * w_eff))` thay vì `256`.
  - `research/zhang_xue/src/zhang_xue/belief/ds_correlation_mitigation.py`: Sửa tổng hợp liên UAV từ `SUM` sang `MAX` theo từng `(origin, cell)` và thêm `self.uav_pos_mask.fill(False)` trong `reset()`.
- **Edge-Case:** Quan sát lần đầu (`last_sense_step == -1`): `w_eff = 1.0`. Hai UAV khác nhau cùng quét 1 ô tại cùng 1 bước: mỗi UAV có `last_sense_step[e, u, cid]` riêng nên không chặn lẫn nhau.
- **Non-Mocked Regression Test (`tests/v386_x5/test_x5_c12_ar1_cooldown_gpu.py`):** Chạy `_sense_visible_lane_v249` trên Warp tại `t=1` và `t=2` trên cùng 1 ô trống với `mf=0.80, sensor_ar1_rho=0.7` (chế độ UQ8.8): khẳng định tổng chứng cứ bằng `1.30`, $m_T = 1 - 0.2^{1.30} \approx 0.8766 < 0.95$ (0 False Positive).

---

### `X5-C13` [`CODE_BUG` — HIGH] — `_extra_swept_penalty_v306` trong `zhang_no_shield_v284.py` vẫn phạt $O(k^2)$ (`extra_pair += 2`) & phạt đúp cùng UAV
- **Phân tích gốc rễ:** `_zhang_penalty_v284` đã chuyển sang chỉ báo nhị phân per-UAV, nhưng `_extra_swept_penalty_v306` (`zhang_no_shield_v284.py:183-210`) vẫn cộng `extra_pair += 2` theo cặp `(i, j)` và không loại trừ UAV đã va chạm ở cuối bước với UAV thứ ba. Khi 6 UAV cắt ngang nhau giữa bước, phạt lên tới `-900.0` (gấp 5× chuẩn Zhang Eq. 31 `-180.0`).
- **Bản vá tận gốc (`CODE_BUG`, `< 25 LOC`):**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py`:
  ```diff
  --- a/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
  +++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
  @@ -139,6 +139,17 @@
           extra_building = int(0)
           extra_pair = int(0)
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
  +        swept_mask = int(0)
  @@ -199,4 +210,8 @@
                   if mdx*mdx+mdy*mdy < safe_distance*safe_distance:
  -                    extra_pair += 2
  +                    swept_mask = swept_mask | (1 << i) | (1 << j)
  +        new_swept = swept_mask & (~end_collided_mask)
  +        for u in range(6):
  +            if (new_swept & (1 << u)) != 0:
  +                extra_pair += 1
  ```
- **Edge-Case:** 6 UAV cắt nhau tại trung điểm rồi tách xa nhau ở cuối bước: `extra_pair == 6`, phạt `-180.0`. UAV 0 va chạm UAV 1 ở cuối bước và cắt ngang UAV 2 giữa bước: tổng số UAV bị phạt qua 2 kernel là đúng `3` (`-90.0`).
- **Non-Mocked Regression Test (`tests/v386_x5/test_x5_c13_swept_binary_penalty.py`):** Chạy `_zhang_penalty_v284` + `_extra_swept_penalty_v306` trên Warp cho 2 kịch bản (a) 6 UAV cắt ngang giữa bước và (b) va chạm cuối + quét giữa bước: khẳng định `violation_counts[0, 1] == 6` ở (a) và `== 3` ở (b).

---

### `X5-C14` [`CODE_BUG` — HIGH] — Cụm lỗi Metrics & Thực nghiệm (`dual_fidelity_eval.py`, `source_workload_v330.py`, `hello_data_experiment_v338.py`, `v177_model_metrics.py`)
- **Phân tích gốc rễ:**
  1. `dual_fidelity_eval.py:41, 75-78, 90, 94`: `p95_aoi` chia tổng cho `w_sum` gồm cả tập `p95_aoi_s is None` (lệch `-50%`); `mission_success_rate_pct` bỏ qua `safety_violations == 0`; `confirmation_precision_pct` dùng `tot_disc` thay vì `tot_disc` khớp TP; `censored_mean_aoi_s = 120.0` hardcode thời lượng horizon.
  2. `source_workload_v330.py:77, 81, 104, 125`: `seed + source` trùng RNG giữa `(44, 1)` và `(45, 0)`; `max(1, round(...))` làm lệch phân phối; ghi đè `net.dims.data_header_us=4328` không hoàn nguyên qua `try...finally`; trả `0.0` khi `generated == 0` hoặc `overflow != 0`.
  3. `hello_data_experiment_v338.py:74-75, 130`: hardcode `1 W` DC cho DATA/ACK (sai khi `ack_power_w != 0.1` hoặc `tx_power != 0.1`) và chia goodput cho `envs * steps` thay vì `envs * steps * dt_s`.
  4. `v177_model_metrics.py:16, 30, 92, 98`: hardcode `6` UAV và `15` mục tiêu (`full15_success`, crash `ValueError` khi `num_targets = 30`).
- **Bản vá tận gốc (`CODE_BUG`, `<= 40 LOC/file`):**
  - `uav_network/experiments/dual_fidelity_eval.py`: Tính `p95_w = sum(e.targets_delivered for e in valid_aoi_eps if e.p95_aoi_s is not None)` riêng cho mẫu số `p95_aoi`; bắt buộc `e.safety_violations == 0 and e.total_targets > 0` trong `mission_success_rate_pct`; dùng `Optional[float] = None` cho `censored_mean_aoi_s` khi không cung cấp horizon.
  - `research/zhang_xue/src/zhang_xue/gpu/source_workload_v330.py`: Trộn seed 64-bit `((int(seed) & 0xFFFFFFFF) << 32) ^ ((int(source) * 0x9E3779B1) & 0xFFFFFFFF)`; bọc `net.dims.data_header_us = 4328` trong `try ... finally`; trả `pdr_percent = None` nếu `generated == 0` hoặc `overflow != 0`.
  - `scripts/gpu/hello_data_experiment_v338.py`: Dùng `float(world.params.dt_s)` cho `window_goodput_kbps`, cộng PA correction cho DATA/ACK theo công thức `pa_dc_w + 5.0 * (p - base_rf)`, và trả `None` cho `pdr_percent_at_cutoff` nếu `np.any(invalid != 0)`.
  - `scripts/gpu/v177_model_metrics.py`: Thay `6` và `15` bằng `int(world.network.dims.n_uav)` và `int(world.params.num_targets)`.
- **Edge-Case:** `num_targets = 30` trong `v177_model_metrics.py`: chạy sạch không `ValueError`. `dt_s = 0.5` trong `hello_data_experiment_v338.py`: goodput phản ánh đúng kbps thực.
- **Non-Mocked Regression Test (`tests/v386_x5/test_x5_c14_metrics_and_workload.py`):** Kiểm tra `aggregate_kpis` với 1/2 episode `p95_aoi_s=None` + `safety_violations=1`; kiểm tra `build_source_tape(44, 1) != build_source_tape(45, 0)` và `net.dims.data_header_us` được khôi phục sau `run_source_tape_cpu`.

---

### `X5-C15` [`CODE_BUG` — HIGH] — Phân kỳ CPU vs GPU (`observations.py`, `transition.py`, `delivery.py`) & rò rỉ POMDP oracle `self.battery_j[p_id] > 0.0`
- **Phân tích gốc rễ:** `observations.py:129` kiểm tra `self.battery_j[p_id] > 0.0` (rò rỉ pin đồng đội toàn cục); `observations.py:153` thiếu guard `sent_at > now`; `observations.py:18, 33` và `delivery.py:125` ép `eta = 0.0` cho `zhang_max`; `transition.py:109-190` đảo thứ tự bước và thiếu `apply_zhang_reward_v288` + `_zhang_penalty_v284`.
- **Bản vá tận gốc (`CODE_BUG`, `< 45 LOC/file`):**
  - `research/zhang_xue/src/zhang_xue/environment/observations.py`:
  ```diff
  --- a/research/zhang_xue/src/zhang_xue/environment/observations.py
  +++ b/research/zhang_xue/src/zhang_xue/environment/observations.py
  @@ -16,2 +16,2 @@
  -            eta=self.cfg.ds_aoi_eta if self.cfg.ds_fusion_mode=='sum' else 0.0,
  +            eta=0.0 if self.cfg.static_evidence_mode == "raw_u16_count" else self.cfg.ds_aoi_eta,
  @@ -123,11 +123,8 @@
                       if self.cfg.enable_peer_dissemination:
  -                        cand_peers = (
  -                            [p_id for p_id in active_routes if 0 <= p_id < self.actor_n and p_id != u]
  -                            if self.cfg.compact3_decentralized_peer_select
  -                            else [p_id for p_id in range(self.actor_n) if p_id != u]
  -                        )
  +                        cand_peers = [p_id for p_id in active_routes if 0 <= p_id < self.actor_n and p_id != u]
                           if any(
  -                            (self.cfg.compact3_decentralized_peer_select or self.battery_j[p_id] > 0.0)
  -                            and self.net.count_all_dirty_entries_non_oracle(u, p_id) > 0
  +                            self.net.count_all_dirty_entries_non_oracle(u, p_id) > 0
  +                            and self.net.has_e2e_ack_window_capacity(u, p_id)
                               for p_id in cand_peers
                           ):
                               mask[u, 2] = 1
  @@ -152,2 +149,2 @@
  -            if sent_at < 0 or now - sent_at >= ROUTE_TTL_US:
  +            if sent_at < 0 or sent_at > now or now - sent_at >= ROUTE_TTL_US:
                   continue
  ```
  - `research/zhang_xue/src/zhang_xue/communication/delivery.py:125`: Đồng bộ `eta = 0.0 if self.cfg.static_evidence_mode == "raw_u16_count" else self.cfg.ds_aoi_eta`.
  - `research/zhang_xue/src/zhang_xue/environment/transition.py`: Đồng bộ thứ tự `step()` thành `inject -> network -> move -> sense -> zhang_reward_and_penalty -> gcs_metrics -> observe`.
- **Edge-Case:** `battery_j[peer] = 0.0` khi tuyến HELLO tại `u` còn hạn: `mask[u, 2]` không đổi (0 bit rò rỉ oracle).
- **Non-Mocked Regression Test (`tests/v386_x5/test_x5_c15_cpu_gpu_parity_and_privacy.py`):** Chạy perturbation test `battery_j[peer] = 0.0` trên môi trường CPU thật và đối chiếu 1 bước với GPU Warp cùng seed $\implies$ khẳng định `mask[u, 2]` bất biến và `max|m_cpu - m_gpu| < 1e-5`.

---

### `X5-C16` [`CODE_BUG` — MEDIUM] — Tồn dư `_normalize_prior_power_v385`: khởi tạo/reset `POWER_REF=0.1 W` bị cắt ngọn & default `0.5 W` ở `_obs95`
- **Phân tích gốc rễ:** `train_one_hop_power_v365.py:151-152, 382-383` khởi tạo/reset `prior_hello`/`prior_data` bằng `POWER_REF = 0.1 W` ngay cả khi `max_learned_power_w < 0.1 W` (ví dụ `0.05 W`), khiến bước đầu tiên bị clamp `+5.0 -> +1.0`. Ngoài ra `train_joint_radio_v345.py:43` (`_obs95`) và `one_hop_world_v365.py:185` vẫn giữ default `max_power_w: float = .5`.
- **Bản vá tận gốc (`CODE_BUG`, `< 20 LOC/file`):**
  - `scripts/gpu/train_one_hop_power_v365.py`: Đặt `init_hello_w = float(fixed_h) if fixed_h is not None else min(POWER_REF, float(max_learned_power_w))` và `init_data_w = float(fixed_d) if fixed_d is not None else min(POWER_REF, float(max_learned_power_w))`, dùng `init_hello_w`/`init_data_w` cho cả khởi tạo lẫn reset tại dòng `382-383`.
  - `scripts/gpu/train_joint_radio_v345.py:43` & `scripts/gpu/one_hop_world_v365.py:185`: Bỏ default `.5`, bắt buộc truyền tường minh `*, max_power_w: float` (và tùy chọn `max_data_power_w: float | None = None`), cập nhật mọi caller truyền đúng trần công suất thực tế.
- **Edge-Case:** `max_learned_power_w = 0.05 W`: `init_hello_w = 0.05 W`, nằm trong `[P_MIN, max_learned_power_w]` không bị cắt ngọn.
- **Non-Mocked Regression Test (`tests/v386_x5/test_x5_c16_prior_power_init.py`):** Chạy `train_one_hop_power_v365` với `max_learned_power_w = 0.05`: khẳng định `prior_hello <= 0.05` ở cả `t = 0` và sau `done` reset; gọi `_obs95(world, h, d)` thiếu `max_power_w` ném `TypeError`.

---

### `X5-C17` [`CODE_BUG` — MEDIUM] — `_obstacle3_v385` chỉ áp dụng cho `neighbor82_v377=True`, giữ aliasing `(0,0,0)` ở DSDV/HELLO110 & rò rỉ tâm `(cx, cy)`
- **Phân tích gốc rễ:** `zhang_obstacle3_v332.py:157` chọn `_obstacle3_v385` khi `neighbor82_v377=True` và `_obstacle3_v332` (zero-padding `(0, 0, 0)`) khi `False`; đồng thời dòng `121-122` xuất vector tâm `(x - cx, y - cy)` thay vì vector điểm biên gần nhất `(edx, edy)`.
- **Bản vá tận gốc (`CODE_BUG`, `< 10 LOC`):**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py`:
  ```diff
  --- a/research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py
  +++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py
  @@ -120,3 +120,3 @@
                   if edge2<=radius2:
  -                    dx=x-cx
  -                    dy=y-cy
  +                    dx=edx
  +                    dy=edy
  @@ -156,2 +156,2 @@
  -    kernel = _obstacle3_v385 if getattr(p,'neighbor82_v377',False) else _obstacle3_v332
  +    kernel = _obstacle3_v332 if getattr(p,'legacy_obstacle3_zero_pad_v332',False) else _obstacle3_v385
  ```
- **Edge-Case:** Không có tòa nhà trong FoV: cả Neighbor82 và DSDV/HELLO110 đều trả `(1.0, 1.0, 1.0)`, không aliasing với `(0.0, 0.0, 0.0)`.
- **Non-Mocked Regression Test (`tests/v386_x5/test_x5_c17_obstacle3_parity.py`):** Chạy `obstacle3_from_world_v332` cho hai world `neighbor82_v377=True` và `False` trên cùng vị trí UAV: khẳng định `torch.equal(obs_n82, obs_dsdv)` và vector `(dx, dy)` khớp `(x - nearest_x)/1000`.

---

### `X5-C18` [`CODE_BUG` — HIGH] — `read_neighbor82_gcs_metrics_v381` đọc sau `world.auto_reset_gpu()` làm mất sạch bộ đếm của world kết thúc ở bước cuối
- **Phân tích gốc rễ:**
  - `train_one_hop_power_v365.py:376-377` gọi `world.auto_reset_gpu()` ngay khi `done.any()`, xóa sạch các mảng per-episode (`pdr_gcs_offered`, `pdr_gcs_received`, `stats_gcs_delivery_delay_us_v312`, `stats_control_generated_v312`) trên các world vừa xong. Nếu `done` kích hoạt ở bước cuối `t = end_step - 1` (ví dụ `steps = 900`), lời gọi `read_neighbor82_gcs_metrics_v381(world.network)` ở dòng `449` đọc toàn số `0` và `pdr_percent_at_cutoff = None`.
- **Bản vá tận gốc (`CODE_BUG`, `< 25 LOC`):**
  - `scripts/gpu/train_one_hop_power_v365.py`: Chụp snapshot `last_gcs_metrics_snapshot = read_neighbor82_gcs_metrics_v381(world.network)` tại bước cuối **trước** `world.auto_reset_gpu()` (hoặc chỉ cho các world vừa reset ở bước cuối, hợp nhất vào `final_gcs_metrics` cho các world không reset từ snapshot post-step bình thường):
  ```diff
  --- a/scripts/gpu/train_one_hop_power_v365.py
  +++ b/scripts/gpu/train_one_hop_power_v365.py
  @@ -374,5 +374,10 @@
           capture_completed_episodes(world,reward,episode_state,mission_reward=mission)
  +        final_step_gcs_snapshot=None
  +        if neighbor82_v377 and (t+1==end_step):
  +            from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381
  +            final_step_gcs_snapshot=read_neighbor82_gcs_metrics_v381(world.network)
           if bool(done.any()):
               world.auto_reset_gpu()
  @@ -446,4 +451,4 @@
       if neighbor82_v377:
           from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381
           from zhang_xue.gpu.metrics_v313 import read_neighbor82_production_metrics_v381
  -        result['neighbor82_gcs_metrics']=read_neighbor82_gcs_metrics_v381(world.network)
  +        result['neighbor82_gcs_metrics']=(final_step_gcs_snapshot if final_step_gcs_snapshot is not None else read_neighbor82_gcs_metrics_v381(world.network))
           result['neighbor82_production_metrics']=read_neighbor82_production_metrics_v381(world.network)
  ```
- **Edge-Case:** Batch có env 0 kết thúc ở bước cuối `t = end_step - 1` còn env 1 chưa kết thúc: snapshot chụp trước `auto_reset_gpu()` bảo toàn chính xác 100% số liệu của **cả** env 0 (trước khi bị reset) và env 1 (trạng thái cuối bước).
- **Non-Mocked Regression Test (`tests/v386_x5/test_x5_c18_gcs_metrics_before_reset.py`):** Chạy `train_one_hop_power_v365` với `neighbor82_v377=True` và `steps` đúng bằng `horizon` để ép `done.all()` tại `t = end_step - 1`: khẳng định `result['neighbor82_gcs_metrics']['rows'][0]['generated_to_gcs'] > 0` và `hello_generated > 0` (không bị xóa về `0`).

---

## 5. Lộ Trình Áp Dụng & Đảm Bảo Giới Hạn Tệp (`<= 500 LOC/file`)

- **Kiểm soát quy mô thay đổi:** Mọi bản vá `CODE_BUG` ở trên đều là sửa đổi phẫu thuật cục bộ (`10–45 LOC/file`), đảm bảo tuyệt đối `<= 500 LOC/file` trên toàn bộ mã nguồn V386.
- **Thứ tự hợp nhất khuyến nghị:**
  1. **Đợt 1 (P0 Reward & IDLE):** `X5-C05` $\rightarrow$ `X5-C01` $\rightarrow$ `X5-C02` $\rightarrow$ `X5-C03` $\rightarrow$ `X5-C04`.
  2. **Đợt 2 (P1–P2 DS/AoI, Obs & Privacy):** `X5-C08` $\rightarrow$ `X5-C12` $\rightarrow$ `X5-C09` $\rightarrow$ `X5-C10` $\rightarrow$ `X5-C16` $\rightarrow$ `X5-C17` $\rightarrow$ `X5-C15`.
  3. **Đợt 3 (P1 Metrics, RF100 Gate & Swept Collision):** `X5-C06` $\rightarrow$ `X5-C07` $\rightarrow$ `X5-C11` $\rightarrow$ `X5-C13` $\rightarrow$ `X5-C14` $\rightarrow$ `X5-C18`.
