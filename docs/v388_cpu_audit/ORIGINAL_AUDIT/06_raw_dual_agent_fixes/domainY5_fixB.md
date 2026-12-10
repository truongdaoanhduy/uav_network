# BẢN THIẾT KẾ SỬA LỖI GỐC ĐỘC LẬP V387 — DOMAIN Y5 (FIX ARCHITECT B)

- **Vai trò:** Fix Architect B (Độc lập hoàn toàn với Fix Architect A — không đọc `domainY5_fixA.md`)
- **Phạm vi:** Dempster–Shafer (DS) Evidence Theory, Age of Information (AoI), Reward Formulation, Telemetry, POMDP Privacy, CPU/GPU Parity & Metrics
- **Mã nguồn V387 đối chiếu (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v387/V387_FULL_SOURCE_97_ISSUE_CPU_EVIDENCE_20261210/SOURCE`
- **Nguồn sự thật duy nhất:** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v387_arbiter_reports/domainY5_arbiter.md`
- **Độ bao phủ:** **17/17 lỗi đã xác nhận** (`16 CONSENSUS_ACCEPTED` + `1 ARBITER_CONFIRMED`; `0 ARBITER_REJECTED`)
- **Ràng buộc kỹ thuật:** Mọi tệp đề xuất sửa hoặc tách mới đều giới hạn **`<= 500 LOC/file`**; tách bạch rạch ròi **`CODE_BUG`** vs **`RESEARCH_DESIGN`** (công tắc ablation opt-in có kiểm soát); mọi test hồi quy là **Non-mocked Regression Test** chạy trực tiếp trên CPU/Warp thật.

---

## 1. Bảng Tổng Hợp 17 Mục (`Y5-C01` – `Y5-C17`)

| ID | Mức độ | `Bug_Class` | `Reachability` | `V387_Status` | File chính trong V387 | Tóm tắt giải pháp gốc (<= 500 LOC/file) |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| `Y5-C01` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `NEW_IN_V387` | `gcs_information_gain_v387.py`, `one_hop_world_v365.py`, `train_one_hop_power_v365.py` | Guard `blocked`/`failed` trong `update_gcs_info_v387`, tham số hóa `num_cells`, zero shaping trên `failed` |
| `Y5-C02` | CRITICAL | `CODE_BUG` | `SHARED_CORE` | `PARTIAL_FIX_V387` | `one_hop_world_v365.py`, `train_one_hop_power_v365.py`, `train_joint_radio_v345.py` | Bật `network_information_gain_reward_v387=True` mặc định cho mọi nhánh (`DSDV`/`HELLO90`/`HELLO110`/`V345`) |
| `Y5-C03` | CRITICAL | `CODE_BUG` | `SHARED_CORE` | `PARTIAL_FIX_V387` | `one_hop_world_v365.py`, `mission_v288.py`, `train_joint_radio_v345.py` | Đặt `zhang_once_per_cell_v387=True` mặc định an toàn; giữ `False` làm ablation opt-in Zhang Eq. (28) |
| `Y5-C04` | HIGH | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | `NEW_IN_V387` / `UNFIXED_IN_V387` | `mission_v288.py`, `gcs_information_gain_v387.py`, `train_one_hop_power_v365.py` | Công tắc cân bằng tỷ lệ reward `gcs_coupled_v288_reward` + bounded `peer_information_gain_v387` cho relay 2-hop |
| `Y5-C05` | HIGH | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V387` | `mission_v288.py`, `gcs_information_gain_v387.py`, `mac_delivery_v383.py` | Thêm `wp.exp(-eta * age)` vào `mission_v288` & `gcs_information_gain_v387`, sửa `256×` & `gen * dt_s` trong `mac_delivery_v383` |
| `Y5-C06` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V387` | `one_hop_metrics_v387.py`, `train_one_hop_power_v365.py` | Tách episode `invalid` & `unmatured` trong `one_hop_metrics_v387`, trả snapshot trước reset tại cuối run |
| `Y5-C07` | HIGH | `CODE_BUG` | `LEGACY` | `UNFIXED_IN_V387` | `train_joint_radio_v345.py` | Nối `funded_idle_baseline_v386`, `gcs_information_gain_v387`, `once_per_cell=True` & `powered_sample_v387` cho V345 |
| `Y5-C08` | MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V387` | `one_hop_episode_metrics_v383.py`, `effective_runtime_manifest_v378.py` | Dùng `gcs_tp_active`/`gcs_fp`, tách `mission_return`; ghi đủ cờ V386–V387 & sửa check `zhang_max` trong manifest |
| `Y5-C09` | MEDIUM | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | `one_hop_world_v365.py`, `mission_v79.py`, `mission_v79_ds.py` | Sửa `aoi_ewma = not static_raw_count` (`CODE_BUG`); thêm opt-in `xue_shafer_discount_v387` theo Xue Eq. (9) |
| `Y5-C10` | HIGH | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V387` | `mission_v79_reset_obs.py` | Sửa mẫu số `obs[11]` (`N_UAV * NUM_CELLS` khi Data-Mule) & `obs[13]` (`float(N_UAV)`) |
| `Y5-C11` | MEDIUM | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | `zhang_local_ds_v280.py` | Opt-in `local_ds_mode="patch3x3_frontier"` (22D từ sổ cái riêng `rx=u`) song song `"center_cell"` (2D legacy) |
| `Y5-C12` | MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | `metrics_v313.py` | Kiểm tra `v383_control_lost_total + dsdv_control_lost` qua reset & đổi tên đủ 5 khóa `all_at_stop_*` |
| `Y5-C13` | MEDIUM | `RESEARCH_DESIGN` | `SHARED_CORE` | `UNFIXED_IN_V387` | `ds_correlation_mitigation.py`, `mission_v79.py`, `mission_v79_kernels.py` | Opt-in `sensor_ar1_rho` / `sensor_revisit_cooldown_steps` nối trực tiếp vào `_sense_visible_lane_v249` trên GPU |
| `Y5-C14` | MEDIUM | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V387` | `zhang_no_shield_v284.py` | Mặt nạ bit `swept_mask & (~end_collided_mask)` trong `_extra_swept_penalty_v306` |
| `Y5-C15` | LOW | `CODE_BUG` | `LEGACY` | `UNFIXED_IN_V387` | `dual_fidelity_eval.py`, `source_workload_v330.py`, `v177_model_metrics.py` | Sửa mẫu số `p95_aoi`, `total_targets > 0`, `pdr_percent=None` khi `generated==0`, gỡ hardcode `15` |
| `Y5-C16` | MEDIUM | `CODE_BUG` | `LEGACY` | `UNFIXED_IN_V387` | `observations.py`, `delivery.py`, `train_one_hop_power_v365.py`, `zhang_obstacle3_v332.py` | Xóa oracle `battery_j[p_id]`, sửa `delivery.py` MAX/EWMA, kẹp `prior_power <= max_w`, thống nhất `_obstacle3_v385` |
| `Y5-C17` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `NEW_IN_V387` | `one_hop_metrics_v387.py`, `compare_rf100_learner_v375.py`, `compare_neighbor82_power_v377.py`, `train_one_hop_power_v365.py` | Xử lý an toàn `None` từ `mean_active_power_v387` ở các script so sánh & nhân `* dt_s` cho `active_uav_seconds` |

---

## 2. Nhóm Lỗi Reward, GCS Information Gain & UQ8.8 (`Y5-C01` – `Y5-C05`)

### `Y5-C01` — `gcs_information_gain_v387.py` thiếu kiểm tra `blocked` / `failed` và hardcode `400` ô lưới
- **ID / Phân loại:** `Y5-C01` | `Bug_Class`: `CODE_BUG` | `Reachability`: `ACTIVE_NEIGHBOR82` | `V387_Status`: `NEW_IN_V387`
- **File & Line:** `scripts/gpu/gcs_information_gain_v387.py:26-61` (62 LOC), `scripts/gpu/one_hop_world_v365.py:146-147, 153` (251 LOC), `scripts/gpu/train_one_hop_power_v365.py:345-350, 451` (495 LOC)
- **Root Cause:**
  1. Kernel `update_gcs_info_v387` (`gcs_information_gain_v387.py:26-49`) không nhận mảng `blocked` và `failed`: trên bước world bị `blocked` hoặc `failed`, kernel vẫn hạ `minimum[e, c]` và ghi `delta[e, c] > 0`, làm tiêu thụ vĩnh viễn ngân sách thông tin của ô `c` trong khi reward bước đó bị zero hóa.
  2. `gcs_information_gain_v387.py:56` và `one_hop_world_v365.py:146-147, 153` hardcode số ô `400`.
  3. `train_one_hop_power_v365.py:349-350` cộng thẳng `novel.sum()` vào `sum_fields['gcs_info_gain_v387']` (và `gcs_information_bonus` dòng 451) mà không mask theo `failed == 0`.
- **Root-Cause Fix (`CODE_BUG`):**
  - `scripts/gpu/gcs_information_gain_v387.py`:
  ```diff
  --- a/scripts/gpu/gcs_information_gain_v387.py
  +++ b/scripts/gpu/gcs_information_gain_v387.py
  @@ -24,11 +24,15 @@
   @wp.kernel
   def update_gcs_info_v387(s:NetworkBuffersV67,d:SimDimsV67,
            minimum:wp.array2d(dtype=wp.float32),
            delta:wp.array2d(dtype=wp.float32),
  +         blocked:wp.array(dtype=wp.uint8),
  +         failed:wp.array(dtype=wp.uint8),
            logmf:float,logme:float,raw_count:int,zhang_max:int):
       e,c=wp.tid()
  +    delta[e,c]=0.0
  +    if blocked[e]!=wp.uint8(0) or failed[e]!=wp.uint8(0):
  +        return
       p=float(0.0)
  @@ -51,10 +55,12 @@
   def gcs_information_gain_v387(world)->torch.Tensor:
       if not world.params.network_information_gain_reward_v387:
           raise ValueError('GCS information shaping is disabled in this ablation')
       b=world.buffers
  -    world._launch(update_gcs_info_v387,(world.envs,400),[
  -        world.network.state,world.network.dims,b['gcs_min_u_v387'],
  -        b['gcs_info_delta_v387'],float(world.logmf),float(world.logme),
  +    n_cells=int(world.network.dims.num_cells)
  +    world._launch(update_gcs_info_v387,(world.envs,n_cells),[
  +        world.network.state,world.network.dims,b['gcs_min_u_v387'],
  +        b['gcs_info_delta_v387'],b['post_step_blocked'],b['failed'],
  +        float(world.logmf),float(world.logme),
           int(world.params.static_raw_count),int(world.params.zhang_max_fusion_v364)])
  ```
  - `scripts/gpu/one_hop_world_v365.py:146-147, 153`: Thay `400` bằng `int(self.network.dims.num_cells)`.
  - `scripts/gpu/train_one_hop_power_v365.py:349-350`: Mask `novel` theo `failed == 0` trước khi cộng `sum_fields['gcs_info_gain_v387']` (`valid_novel = torch.where(failed_t == 0, novel, torch.zeros_like(novel))`).
- **Non-mocked Regression Test (`tests/v387_y5/test_y5_c01_gcs_info_gain_guards.py`):** Chạy `OneHopWorldV365` (Warp thật), đánh dấu `world.buffers['failed'][0] = 1`, bơm bằng chứng vào `ledger_pos[0, gcs_id, 0, 10]`, gọi `gcs_information_gain_v387(world)`: khẳng định trả về `0.0` và `gcs_min_u_v387[0, 10]` vẫn giữ nguyên `1.0` (chưa bị tiêu thụ).

---

### `Y5-C02` — Hover Count-Farming & 5× Peer Gossip-Farming vẫn mở trên nhánh ngoài Neighbor82 (`DSDV` / `HELLO90` / `HELLO110` / `V345`)
- **ID / Phân loại:** `Y5-C02` | `Bug_Class`: `CODE_BUG` | `Reachability`: `SHARED_CORE` | `V387_Status`: `PARTIAL_FIX_V387`
- **File & Line:** `scripts/gpu/one_hop_world_v365.py:215-216` (251 LOC), `scripts/gpu/train_one_hop_power_v365.py:345-348, 451-452` (495 LOC), `scripts/gpu/train_joint_radio_v345.py:180-190` (301 LOC)
- **Root Cause:** `one_hop_world_v365.py:215-216` đặt `network_information_gain_reward_v387 = neighbor82_v377` khi `None`, khiến toàn bộ `DSDV`, `HELLO90`, `HELLO110` (`neighbor82_v377=False`) rơi về nhánh cộng dồn không chặn `2.0 * gcs_max_gain_v364 + 0.2 * peer_max_gain_v364` (`+3.0/count` vô hạn).
- **Root-Cause Fix (`CODE_BUG`):**
  - `scripts/gpu/one_hop_world_v365.py:215-216`: Đổi mặc định an toàn cho mọi nhánh mạng:
  ```diff
  -    if network_information_gain_reward_v387 is None:
  -        network_information_gain_reward_v387=neighbor82_v377
  +    if network_information_gain_reward_v387 is None:
  +        network_information_gain_reward_v387=True
  ```
  - Giữ nguyên tham số `network_information_gain_reward_v387=False` chỉ dành cho ablation đối chứng tường minh (khi kiểm tra hồi quy V364), không dùng làm mặc định cho `DSDV`/`HELLO90`/`HELLO110`.
- **Non-mocked Regression Test (`tests/v387_y5/test_y5_c02_no_hover_farming_dsdv.py`):** Khởi tạo `make_one_hop_world_v365(envs=1, hello_frame_bytes=110, neighbor82_v377=False)`, cho 1 UAV hover 60 bước gần GCS và phát liên tục: khẳng định `world.params.network_information_gain_reward_v387 is True` và tổng `gcs_information_gain_v387` bị chặn bởi số ô trong FoV (`<= 15.0`), không bùng nổ thành hàng nghìn điểm.

---

### `Y5-C03` — `zhang_once_per_cell_v387=False` mặc định vẫn mở Discovery Oscillation Farming ($r_2$) ngoài Neighbor82
- **ID / Phân loại:** `Y5-C03` | `Bug_Class`: `CODE_BUG` | `Reachability`: `SHARED_CORE` | `V387_Status`: `PARTIAL_FIX_V387`
- **File & Line:** `scripts/gpu/one_hop_world_v365.py:209-212`, `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:84-88`, `scripts/gpu/train_joint_radio_v345.py:150-155`
- **Root Cause:** `one_hop_world_v365.py:209-212` ép `zhang_once_per_cell_v387 = False` khi `None`, nên mọi nhánh ngoài `train_one_hop_power_v365` với Neighbor82 đều xóa `above[e, c] = 0` khi $m(F) < \tau$, cho phép cày `+10.0` lặp vô hạn trên 1 ô dao động.
- **Root-Cause Fix (`CODE_BUG` + `RESEARCH_DESIGN` opt-in):**
  - `scripts/gpu/one_hop_world_v365.py:209-212`: Đặt mặc định an toàn `zhang_once_per_cell_v387 = True`; nếu nghiên cứu muốn tái lập hành vi unlatch Zhang Eq. (28) trên $T=50$ bước thì truyền tường minh `zhang_once_per_cell_v387=False` (ablation opt-in).
  - Đồng bộ mặc định `once_per_cell = True` trong `MissionV79Params` (`mission_v79_parameters.py`).
- **Non-mocked Regression Test (`tests/v387_y5/test_y5_c03_default_latched_r2.py`):** Gọi `make_one_hop_world_v365(envs=1, hello_frame_bytes=90, neighbor82_v377=False)` (không truyền cờ): khẳng định `world.params.zhang_once_per_cell_v387 is True`, và chuỗi dao động $(2,0)\to(2,1)\to(3,1)\to(3,2)\to(4,2)$ chỉ cộng `r2 = +10.0` đúng 1 lần.

---

### `Y5-C04` — Xung đột tỷ lệ giữa `mission_v288` (`+12,150`) và `gcs_information_gain_v387` (`+800`) cùng `peer_novel=0` triệt tiêu relay
- **ID / Phân loại:** `Y5-C04` | `Bug_Class`: `RESEARCH_DESIGN` | `Reachability`: `ACTIVE_NEIGHBOR82` | `V387_Status`: `NEW_IN_V387` / `UNFIXED_IN_V387`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:17-18, 114-119`, `scripts/gpu/gcs_information_gain_v387.py:51-61`, `scripts/gpu/train_one_hop_power_v365.py:345-352`
- **Root Cause (Thiết kế nghiên cứu):** `mission_v288` trao tới `+12,150` điểm chỉ từ sổ cái tự thân `ledger[e, u, u, c]` không cần qua mạng, áp đảo `15.19×` trần `+800` của `gcs_information_gain_v387`, đồng thời `peer_novel = 0` xóa sạch động lực chuyển tiếp 2-hop cho UAV ở xa GCS.
- **Root-Cause Fix (`RESEARCH_DESIGN` — Ablation Opt-in Flags sạch sẽ, `<= 45 LOC`):**
  - Thêm 2 công tắc cấu hình tường minh vào `MissionV79Params` / `make_one_hop_world_v365`:
    1. `v288_gcs_ledger_only: bool = False` (giữ `False` để bảo toàn so sánh baseline V288 nếu cần, và cho phép bật `True` trong chế độ mạng chuẩn để `mission_v288` đọc `net.ledger_*[e, gcs_id, u, c]` — triệt tiêu hoàn toàn `+12,150` thưởng im lặng).
    2. `peer_information_gain_weight_v387: float = 0.0` (khi bật opt-in, ví dụ `0.2`, dùng hàm giới hạn đơn điệu `peer_min_u_v387` — cùng cơ chế chặn tổng $\le 1.0$/ô/peer như `gcs_information_gain_v387`, tránh hoàn toàn gossip-farming vô hạn nhưng vẫn cấp tín hiệu shaping cho relay 2-hop).
- **Non-mocked Regression Test (`tests/v387_y5/test_y5_c04_network_coupled_and_bounded_relay.py`):** Kiểm tra với `v288_gcs_ledger_only=True` và 0 gói DATA tới GCS: `r1 == 0.0, r2 == 0.0`; kiểm tra với `peer_information_gain_weight_v387=0.2`: phát lặp 50 lần cùng dữ liệu tới peer cho tổng `peer_info_gain <= 1.0` mỗi ô.

---

### `Y5-C05` — UQ8.8 `/256.0` thiếu `wp.exp(-eta * age)` trong `mission_v288` & `gcs_information_gain_v387`; `mac_delivery_v383` phóng đại `256×` & nhầm `gen` với giây
- **ID / Phân loại:** `Y5-C05` | `Bug_Class`: `CODE_BUG` | `Reachability`: `SHARED_CORE` | `V387_Status`: `UNFIXED_IN_V387`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:65-68`, `scripts/gpu/gcs_information_gain_v387.py:33-37`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:162, 172, 196-203`
- **Root Cause:**
  1. `mission_v288.py:66-68` và `gcs_information_gain_v387.py:33-37` chỉ chia `256.0` khi `static_raw_count == 0` mà thiếu nhân `wp.exp(-eta * age_s)`.
  2. `mac_delivery_v383.py:196-203` tính `int(np_v) - prev_pmax` trên số nguyên UQ8.8 (thổi phồng `256×`).
  3. `mac_delivery_v383.py:162, 172` viết `wp.max(0.0, rx_now_s - float(gen))`, trừ chỉ số bước `gen` khỏi thời gian giây `rx_now_s` (sai ngay khi `dt_s != 1.0`).
- **Root-Cause Fix (`CODE_BUG`):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py`:
  ```diff
  --- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py
  +++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py
  @@ -159,1 +159,1 @@
  -                        s.ledger_rx_age_s[e, rx, org, cid] = wp.float16(wp.max(0.0, rx_now_s - float(gen)))
  +                        s.ledger_rx_age_s[e, rx, org, cid] = wp.float16(wp.max(0.0, rx_now_s - float(gen) * dims.dt_s))
  @@ -169,1 +169,1 @@
  -                        s.ledger_rx_age_s[e, rx, org, cid] = wp.float16(wp.max(0.0, rx_now_s - float(gen)))
  +                        s.ledger_rx_age_s[e, rx, org, cid] = wp.float16(wp.max(0.0, rx_now_s - float(gen) * dims.dt_s))
  @@ -196,6 +196,8 @@
  -                    gain_pos = wp.max(0, int(np_v) - prev_pmax)
  -                    gain_neg = wp.max(0, int(nn_v) - prev_nmax)
  -                    gain_counts = gain_pos + gain_neg
  +                    # Khi static_raw_count == 0, ledger lưu UQ8.8 -> chia 256 (làm tròn nguyên cho bộ đếm legacy)
  +                    raw_gain = wp.max(0, int(np_v) - prev_pmax) + wp.max(0, int(nn_v) - prev_nmax)
  +                    gain_counts = raw_gain if dims.static_raw_count != 0 else (raw_gain >> 8)
  ```
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:65-68` & `scripts/gpu/gcs_information_gain_v387.py:33-37`: Truyền `eta: float`, `now_step: int`, `dt_s: float` và nhân `factor = (wp.exp(-eta * wp.max(0.0, float(now_step - gen) * dt_s)) / 256.0)` khi `static_raw_count == 0`.
- **Non-mocked Regression Test (`tests/v387_y5/test_y5_c05_uq88_age_and_dt.py`):** Chạy `mac_delivery_v383` với `dt_s = 0.5, gen = 10, rx_now_s = 6.0, static_raw_count = 0, np_v = 256`: khẳng định `ledger_rx_age_s == pytest.approx(1.0, abs=1e-2)` (không phải `0.0`), `gcs_max_gain_v364 == 1` (không phải `256`), và `update_gcs_info_v387` khớp giải tích với `eta > 0`.
---

## 3. Phân tích & Thiết kế Sửa lỗi Chi tiết (`Y5-C06` – `Y5-C11`)

### `Y5-C06` — `cohort_invalid` làm kẹt metric toàn cục & đọc metric Neighbor82 sau `auto_reset_gpu()` làm mất episode cuối
- **ID:** `Y5-C06` | **Bug_Class:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **V387_Status:** `PARTIAL_FIX_V387` | **Severity:** `HIGH`
- **File & Line:** `scripts/gpu/one_hop_metrics_v387.py:35-55`, `scripts/gpu/train_one_hop_power_v365.py:387-390, 462-463`
- **Root Cause:**
  1. Trong `accumulate_neighbor82_completed_v387`, các dòng `38-41` vẫn cộng dồn `generated_to_gcs`, `delivered_to_gcs`, `wire_bits`, và `delivered_delay_ms_total` kể cả khi `summary['cohort_invalid']` là `True` (khi `mean_e2e_delay_ms` là `None`, nó cộng `0.0` cho delay nhưng vẫn cộng `delivered_to_gcs`, làm sai lệch mẫu số delay); đồng thời chỉ cần **một** episode `cohort_invalid` sẽ gán vĩnh viễn `mean_e2e_delay_ms = None` và `completed_pdr_percent = None` cho toàn bộ run (`lines 52-55`), và `unmatured_episodes` vẫn bị gộp vào mẫu số của `completed_pdr_percent`.
  2. Trong `train_one_hop_power_v365.py:387-390`, `world.auto_reset_gpu()` chạy ngay khi `done.any()`, trong khi các dòng `462-463` lại gọi `read_neighbor82_gcs_metrics_v381(world.network)` và `read_neighbor82_production_metrics_v381(world.network)` **sau** vòng lặp `auto_reset_gpu()`, làm mất hoàn toàn các episode vừa hoàn thành ở bước cuối và chỉ báo cáo phần dư sau reset.
- **Root-Cause Fix (`CODE_BUG`):**
  1. Trong `scripts/gpu/one_hop_metrics_v387.py`: tách bộ tích lũy `valid_*` (chỉ cộng episode có `not cohort_invalid` vào `valid_generated_to_gcs`, `valid_delivered_to_gcs`, `valid_delay_ms_total`), theo dõi riêng `invalid_episodes` và `matured_episodes`, xuất `completed_pdr_percent` trên các episode hợp lệ + `matured_completed_pdr_percent` trên các episode đã đủ TTL, thay vì khóa `None` toàn cục khi có 1 episode lỗi.
  2. Trong `scripts/gpu/train_one_hop_power_v365.py`: snapshot các bộ đếm hoàn thành/cuối episode **trước** `world.auto_reset_gpu()` ở bước cuối (hoặc chỉ truyền `terminal_worlds` chính xác trước reset) để không mất kết quả episode kết thúc đúng bước cuối cùng.
- **Unified Diff:**
  - `scripts/gpu/one_hop_metrics_v387.py`:
  ```diff
  --- a/scripts/gpu/one_hop_metrics_v387.py
  +++ b/scripts/gpu/one_hop_metrics_v387.py
  @@ -33,24 +33,37 @@
   def accumulate_neighbor82_completed_v387(acc: dict | None, summary: dict) -> dict:
       if acc is None:
           acc = {
               'completed_episodes': 0,
               'invalid_episodes': 0,
               'unmatured_episodes': 0,
  +            'matured_valid_episodes': 0,
               'generated_to_gcs': 0,
               'delivered_to_gcs': 0,
  +            'valid_generated_to_gcs': 0,
  +            'valid_delivered_to_gcs': 0,
  +            'matured_generated_to_gcs': 0,
  +            'matured_delivered_to_gcs': 0,
               'wire_bits': 0,
               'delivered_delay_ms_total': 0.0,
               'cohort_invalid': False,
           }
       ep_n = int(summary.get('completed_episodes', 0))
       inv_n = int(summary.get('invalid_episodes', 0))
       unm_n = int(summary.get('unmatured_episodes', 0))
       acc['completed_episodes'] += ep_n
       acc['invalid_episodes'] += inv_n
       acc['unmatured_episodes'] += unm_n
  -    acc['generated_to_gcs'] += int(summary['generated_to_gcs'])
  -    acc['delivered_to_gcs'] += int(summary['delivered_to_gcs'])
  +    gen = int(summary['generated_to_gcs'])
  +    dlv = int(summary['delivered_to_gcs'])
  +    acc['generated_to_gcs'] += gen
  +    acc['delivered_to_gcs'] += dlv
       acc['wire_bits'] += int(summary['wire_bits'])
  -    if summary['mean_e2e_delay_ms'] is not None:
  -        acc['delivered_delay_ms_total'] += float(summary['mean_e2e_delay_ms']) * int(summary['delivered_to_gcs'])
  -    acc['cohort_invalid'] = bool(acc['cohort_invalid'] or summary['cohort_invalid'])
  +    is_inv = bool(summary.get('cohort_invalid', False)) or inv_n > 0
  +    acc['cohort_invalid'] = bool(acc['cohort_invalid'] or is_inv)
  +    if not is_inv:
  +        acc['valid_generated_to_gcs'] += gen
  +        acc['valid_delivered_to_gcs'] += dlv
  +        if summary['mean_e2e_delay_ms'] is not None:
  +            acc['delivered_delay_ms_total'] += float(summary['mean_e2e_delay_ms']) * dlv
  +        if unm_n == 0 and ep_n > 0:
  +            acc['matured_valid_episodes'] += ep_n
  +            acc['matured_generated_to_gcs'] += gen
  +            acc['matured_delivered_to_gcs'] += dlv
       return {
           **acc,
           'completed_pdr_percent': (
  -            None if acc['cohort_invalid'] or acc['generated_to_gcs'] <= 0
  -            else 100.0 * acc['delivered_to_gcs'] / acc['generated_to_gcs']
  +            None if acc['valid_generated_to_gcs'] <= 0
  +            else 100.0 * acc['valid_delivered_to_gcs'] / acc['valid_generated_to_gcs']
           ),
           'mean_e2e_delay_ms': (
  -            None if acc['cohort_invalid'] or acc['delivered_to_gcs'] <= 0
  -            else acc['delivered_delay_ms_total'] / acc['delivered_to_gcs']
  +            None if acc['valid_delivered_to_gcs'] <= 0
  +            else acc['delivered_delay_ms_total'] / acc['valid_delivered_to_gcs']
  +        ),
  +        'matured_completed_pdr_percent': (
  +            None if acc['matured_generated_to_gcs'] <= 0
  +            else 100.0 * acc['matured_delivered_to_gcs'] / acc['matured_generated_to_gcs']
           ),
       }
  ```
  - `scripts/gpu/train_one_hop_power_v365.py`:
  ```diff
  --- a/scripts/gpu/train_one_hop_power_v365.py
  +++ b/scripts/gpu/train_one_hop_power_v365.py
  @@ -387,6 +387,12 @@
  +        is_last_step = (t == steps - 1)
  +        if is_last_step:
  +            final_gcs_metrics = read_neighbor82_gcs_metrics_v381(world.network)
  +            final_prod_metrics = read_neighbor82_production_metrics_v381(
  +                world.network, terminal_worlds=done.cpu().numpy()
  +            )
           if bool(done.any()):
               world.auto_reset_gpu()
  @@ -460,5 +466,5 @@
  -        'gcs_metrics': read_neighbor82_gcs_metrics_v381(world.network),
  -        'production_metrics': read_neighbor82_production_metrics_v381(world.network),
  +        'gcs_metrics': final_gcs_metrics,
  +        'production_metrics': final_prod_metrics,
  ```
- **Non-mocked Regression Test (`tests/v387_y5/test_y5_c06_metrics_cohort_and_reset.py`):**
  1. Gọi `accumulate_neighbor82_completed_v387` với 1 episode hợp lệ (`gen=10, dlv=8, mean_e2e_delay_ms=15.0`) rồi 1 episode `cohort_invalid=True, mean_e2e_delay_ms=None, dlv=5`: khẳng định `completed_pdr_percent == pytest.approx(80.0)` và `mean_e2e_delay_ms == pytest.approx(15.0)` (không bị khóa `None` hay bị chia `13`).
  2. Chạy `train_one_hop_power_v365` với `steps` bằng đúng bội số của độ dài episode: khẳng định `production_metrics['completed_episodes_count'] > 0` và khớp số episode đã chạy.

---

### `Y5-C07` — Đường dẫn legacy `train_joint_radio_v345.py` còn 3 lỗi V386/V387 (count-farming, 256× UQ8.8, idle baseline = 0, TX power gồm UAV hết pin)
- **ID:** `Y5-C07` | **Bug_Class:** `CODE_BUG` | **Reachability:** `LEGACY` | **V387_Status:** `UNFIXED_IN_V387` | **Severity:** `HIGH`
- **File & Line:** `scripts/gpu/train_joint_radio_v345.py:180-190, 212-215`
- **Root Cause:**
  1. Dòng `180-190` vẫn tính `novel`/`peer` từ `delta_gcs_max` và `delta_peer_max` (không dùng `gcs_information_gain_v387.py`, bị lỗi count-farming khi `once_per_cell=0` và thổi phồng 256× khi `static_raw_count=0`).
  2. Dòng `189` gọi `_reward_from_novel_gcs_evidence_v362(...)` mà không truyền `radio_idle_baseline_j` (mặc định `0.0`, phạt cả năng lượng IDLE/RX).
  3. Dòng `212-215` cộng `p_hello.sum()` và `p_data.sum()` trên toàn bộ UAV kể cả UAV có `battery_pre <= 0.0` thay vì dùng `powered_sample_v387`.
- **Root-Cause Fix (`CODE_BUG`):** Chuẩn hóa `train_joint_radio_v345.py` dùng chung helper `update_gcs_info_v387`, trừ `radio_idle_baseline_j` theo năng lượng RX/IDLE thực tế mỗi bước, và dùng `powered_sample_v387` cho thống kê công suất TX.
- **Unified Diff (`scripts/gpu/train_joint_radio_v345.py`):**
  ```diff
  --- a/scripts/gpu/train_joint_radio_v345.py
  +++ b/scripts/gpu/train_joint_radio_v345.py
  @@ -180,10 +180,14 @@
  -        novel=torch.as_tensor(delta_gcs_max,dtype=torch.float32)
  -        peer=torch.as_tensor(delta_peer_max,dtype=torch.float32)
  +        battery_pre = world.buffers['battery'].numpy()
  +        active_mask = torch.as_tensor((battery_pre > 0.0).astype(np.float32))
  +        novel=torch.as_tensor(delta_gcs_info_v387,dtype=torch.float32)
  +        peer=torch.zeros_like(novel)
           tries=torch.as_tensor(diff['stats_retry'],dtype=torch.float32)
           radio_energy=_frame_radio_energy_j_per_world(world)
  +        idle_base = torch.as_tensor(
  +            float(world.params.idle_power_w) * float(world.params.dt_s) * (battery_pre > 0.0).sum(axis=1),
  +            dtype=torch.float32,
  +        )
           mission=wp.to_torch(world.buffers['reward']).float().clone()
           reward=_reward_from_novel_gcs_evidence_v362(mission,novel,peer,radio_energy,tries,
  -              failed=wp.to_torch(world.buffers['failed']))
  +              radio_idle_baseline_j=idle_base, failed=wp.to_torch(world.buffers['failed']))
  @@ -211,4 +215,5 @@
  -        hello_power_sum+=float(p_hello.sum())
  -        data_power_sum+=float(p_data.sum())
  +        hello_power_sum+=float((p_hello * active_mask).sum())
  +        data_power_sum+=float((p_data * active_mask).sum())
  +        active_uav_samples+=int((battery_pre > 0.0).sum())
  ```
- **Non-mocked Regression Test (`tests/v387_y5/test_y5_c07_joint_radio_parity.py`):** Chạy `train_joint_radio_v345` 4 bước với 1 UAV `battery_j=0` và `static_raw_count=0`: kiểm tra `reward` khớp với `radio_idle_baseline_j > 0`, `gcs_info` không nhân 256×, và `mean_p_hello_w` bằng đúng công suất của các UAV còn pin.

---

### `Y5-C08` — `one_hop_episode_metrics_v383.py` dùng TP/FP chốt cứng & `effective_runtime_manifest_v378.py` thiếu cờ V386–V387
- **ID:** `Y5-C08` | **Bug_Class:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **V387_Status:** `PARTIAL_FIX_V387` | **Severity:** `MEDIUM`
- **File & Line:** `scripts/gpu/one_hop_episode_metrics_v383.py:26-31`, `scripts/gpu/effective_runtime_manifest_v378.py:34-40, 71-72`
- **Root Cause:**
  1. `one_hop_episode_metrics_v383.py:26-31` vẫn đọc `b['gcs_tp']` và `b['gcs_fp_ever']` (bộ đếm chốt cứng, không phản ánh thay đổi khi belief cũ hết hạn hoặc bị bác bỏ) thay vì `gcs_tp_active` và `gcs_fp`, đồng thời không tách `mission_return` khỏi `shaped_return` và bỏ qua chỉ số AoI/team coverage.
  2. `effective_runtime_manifest_v378.py:34-40` thiếu các cờ V386–V387 (`zhang_once_per_cell_v387`, `network_information_gain_reward_v387`, `idle_power_w`, `rx_power_w`), và dòng `71-72` kiểm tra `not p['static_raw_count'] and float(p['ds_aoi_eta']) > 0` mà không kiểm tra `zhang_max_fusion_v364`, dẫn tới báo sai trạng thái hiệu lực thực tế.
- **Root-Cause Fix (`CODE_BUG`):**
  1. Trong `one_hop_episode_metrics_v383.py`: đọc `gcs_tp_active` / `gcs_fp` (giữ `gcs_tp_ever` / `gcs_fp_ever` ở trường phụ tách biệt), ghi nhận `mission_return` tách biệt với `return`, và ghi nhận `mean_team_coverage` / `mean_cell_aoi_s` từ buffer hiện hành.
  2. Trong `effective_runtime_manifest_v378.py`: bổ sung đầy đủ 4 khóa manifest V386–V387 và sửa điều kiện `aoi_decay_active` có tính đến `zhang_max_fusion_v364` (sau khi sửa `Y5-C09` hoặc khớp đúng flag runtime).
- **Unified Diff:**
  - `scripts/gpu/one_hop_episode_metrics_v383.py`:
  ```diff
  --- a/scripts/gpu/one_hop_episode_metrics_v383.py
  +++ b/scripts/gpu/one_hop_episode_metrics_v383.py
  @@ -25,8 +25,11 @@
  -        tp = float(b['gcs_tp'].numpy()[e])
  -        fp = float(b['gcs_fp_ever'].numpy()[e])
  +        tp = float(b['gcs_tp_active'].numpy()[e]) if 'gcs_tp_active' in b else float(b['gcs_tp'].numpy()[e])
  +        fp = float(b['gcs_fp'].numpy()[e]) if 'gcs_fp' in b else float(b['gcs_fp_ever'].numpy()[e])
           fn = max(0.0, n_targets - tp)
           tn = max(0.0, n_cells - n_targets - fp)
           rec['f1'] = float(2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0.0 else 0.0
           rec['accuracy'] = float((tp + tn) / n_cells) if n_cells > 0.0 else 0.0
  +        rec['gcs_tp_active'] = tp
  +        rec['gcs_fp_active'] = fp
  +        if 'mission_reward' in b:
  +            rec['mission_return'] = float(b['mission_reward'].numpy()[e])
  ```
  - `scripts/gpu/effective_runtime_manifest_v378.py`:
  ```diff
  --- a/scripts/gpu/effective_runtime_manifest_v378.py
  +++ b/scripts/gpu/effective_runtime_manifest_v378.py
  @@ -34,6 +34,10 @@
           'static_raw_count': bool(p.get('static_raw_count', False)),
           'ds_aoi_eta': float(p.get('ds_aoi_eta', 0.0)),
  +        'zhang_once_per_cell_v387': bool(p.get('zhang_once_per_cell_v387', False)),
  +        'network_information_gain_reward_v387': bool(p.get('network_information_gain_reward_v387', False)),
  +        'idle_power_w': float(p.get('idle_power_w', 0.0)),
  +        'rx_power_w': float(p.get('rx_power_w', 0.0)),
  @@ -70,3 +74,4 @@
       'aoi_decay_active': bool(
  -        (not p.get('static_raw_count', False)) and float(p.get('ds_aoi_eta', 0.0)) > 0.0
  +        (not p.get('static_raw_count', False)) and float(p.get('ds_aoi_eta', 0.0)) > 0.0
  +        and (not bool(p.get('zhang_max_fusion_v364', False)) or bool(p.get('aoi_ewma', False)))
       ),
  ```
- **Non-mocked Regression Test (`tests/v387_y5/test_y5_c08_manifest_and_active_f1.py`):** Tạo world `one_hop_world_v365`, xóa 1 false-positive active ở GCS (`gcs_fp=0` trong khi `gcs_fp_ever=1`): kiểm tra `one_hop_episode_metrics_v383` trả về `f1` phản ánh `gcs_fp=0` và `effective_runtime_manifest_v378` chứa đủ 4 khóa V387.

---

### `Y5-C09` — Xung đột `zhang_max_fusion_v364` vs `ds_aoi_eta` và chi khấu hao chứng cứ Xue (2026) Eq. (9)
- **ID:** `Y5-C09` | **Bug_Class:** `RESEARCH_DESIGN` | **Reachability:** `ACTIVE_NEIGHBOR82` | **V387_Status:** `UNFIXED_IN_V387` | **Severity:** `MEDIUM`
- **File & Line:** `scripts/gpu/one_hop_world_v365.py:135-160`, `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:146`
- **Root Cause:**
  1. `CODE_BUG` liên đới: `mission_v79.py:146` gán cứng `aoi_ewma=True` trong khi `one_hop_world_v365.py` lại ép `ds_aoi_eta=0.0` khi `zhang_max_fusion_v364=True`, làm AoI decay không bao giờ chạy ở cấu hình Zhang-MAX mặc định.
  2. `RESEARCH_DESIGN`: công thức hiện tại nhân trực tiếp số đếm với $\exp(-\eta \cdot \text{age})$ (count-aging) thay vì chiết khấu Shafer trên hàm khối lượng theo Xue (2026) Eq. (9): $m'(F) = \psi \cdot m(F)$, $m'(\Theta) = 1 - \psi + \psi \cdot m(\Theta)$ với $\psi = \exp(-\eta \cdot \Delta t)$. Thay đổi mặc định công thức DS sẽ phá vỡ baseline Zhang-MAX, nên cần tách thành cờ opt-in ablation.
- **Root-Cause Fix (`CODE_BUG` + `RESEARCH_DESIGN` opt-in):**
  1. (`CODE_BUG`): Trong `mission_v79.py:146`, suy dẫn `aoi_ewma = int(not bool(params.static_raw_count))` và cho phép `ds_aoi_eta > 0` khi `aoi_ewma` bật (bỏ ép `ds_aoi_eta=0.0` trong `one_hop_world_v365.py`).
  2. (`RESEARCH_DESIGN` opt-in): Thêm cờ cấu hình `xue_shafer_discount_v387: bool = False` (mặc định `False` để giữ parity baseline; khi `True`, áp dụng chiết khấu trực tiếp lên $m(T), m(F)$ và dồn phần mất mát $(1-\psi)(m(T)+m(F))$ vào $m(\Theta)$).
- **Unified Diff (`research/zhang_xue/src/zhang_xue/gpu/mission_v79.py` & `belief` helper):**
  ```diff
  --- a/research/zhang_xue/src/zhang_xue/gpu/mission_v79.py
  +++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v79.py
  @@ -144,4 +144,5 @@
  -    aoi_ewma = True
  -    aoi_eta = float(params.ds_aoi_eta)
  +    aoi_ewma = not bool(params.static_raw_count)
  +    aoi_eta = float(params.ds_aoi_eta) if aoi_ewma else 0.0
  +    xue_shafer_discount = bool(getattr(params, 'xue_shafer_discount_v387', False))
  ```
  Khi `xue_shafer_discount=True` trong `ds_fuse_belief_v387`:
  ```python
  psi = wp.exp(-eta * age_s)
  mT_d = psi * mT
  mF_d = psi * mF
  mU_d = 1.0 - mT_d - mF_d  # bảo toàn đơn hình mT_d + mF_d + mU_d == 1.0
  ```
- **Non-mocked Regression Test (`tests/v387_y5/test_y5_c09_xue_shafer_discount.py`):** Chạy với `xue_shafer_discount_v387=False` (khẳng định hành vi Zhang-MAX nguyên bản) và `xue_shafer_discount_v387=True` với `age_s=10.0, eta=0.1`: kiểm tra $m_T' + m_F' + m_\Theta' = 1.0$, $m_\Theta' \ge m_\Theta$, và $m_T' = e^{-1} m_T$.

---

### `Y5-C10` — Chuẩn hóa `obs[11]` (`dirty_cnt`) và `obs[13]` (`rcount`) bị bão hòa/lệch trần trong kernel quan sát
- **ID:** `Y5-C10` | **Bug_Class:** `CODE_BUG` | **Reachability:** `SHARED_CORE` | **V387_Status:** `UNFIXED_IN_V387` | **Severity:** `HIGH`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py:208-238`
- **Root Cause:**
  1. Dòng `216`: `obs[e, u, 11] = wp.min(1.0, float(dirty_cnt) / float(NUM_CELLS))`. Khi `dims.enable_data_mule != 0`, vòng lặp `for org in range(N_UAV)` đếm tối đa `N_UAV * NUM_CELLS = 6 * 400 = 2400` mục bẩn, nhưng mẫu số vẫn là `NUM_CELLS = 400`, khiến `obs[11]` bão hòa cứng ở `1.0` ngay khi mới đạt `16.7%` dung lượng (`400/2400`).
  2. Dòng `238`: `obs[e, u, 13] = float(rcount) / 7.0`. Vòng lặp `for peer in range(N_UAV + 1)` bỏ qua `peer == u`, nên số đích khả dĩ tối đa là `N_UAV = 6` (5 peer + 1 GCS), khiến `obs[13]` không bao giờ vượt quá `6/7 ≈ 0.857`.
- **Root-Cause Fix (`CODE_BUG`):** Dùng mẫu số động `dirty_denom = float(N_UAV * NUM_CELLS) if dims.enable_data_mule != 0 else float(NUM_CELLS)` cho `obs[11]` (khớp logic đã có ở `obs[12]` dòng `219-231`), và chia `rcount` cho `float(N_UAV)` (`6.0`) cho `obs[13]`.
- **Unified Diff (`research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py`):**
  ```diff
  --- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py
  +++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py
  @@ -214,3 +214,4 @@
                   if int(net.ledger_gen[e, u, org, cid]) > int(net.ack_origin_gen[e, u, N_UAV, base + cid]):
                       dirty_cnt += 1
  -        obs[e, u, 11] = wp.min(1.0, float(dirty_cnt) / float(NUM_CELLS))
  +        dirty_denom = float(N_UAV * NUM_CELLS) if dims.enable_data_mule != 0 else float(NUM_CELLS)
  +        obs[e, u, 11] = wp.min(1.0, float(dirty_cnt) / dirty_denom)
  @@ -236,3 +237,3 @@
               if net.route_hop[e, u, peer] >= 0 and net.route_expiry[e, u, peer] > net.now[e]:
                   rcount += 1
  -        obs[e, u, 13] = float(rcount) / 7.0
  +        obs[e, u, 13] = float(rcount) / float(N_UAV)
  ```
- **Non-mocked Regression Test (`tests/v387_y5/test_y5_c10_obs_normalization.py`):** Chạy kernel `mission_v79_reset_obs` trên Warp CPU với `enable_data_mule=1`, điền `dirty_cnt = 1200` (50% của 2400) và bật toàn bộ 6 route hợp lệ: khẳng định `obs[0, 0, 11] == pytest.approx(0.5)` (không bão hòa `1.0`) và `obs[0, 0, 13] == pytest.approx(1.0)` (không kẹt ở `6/7`).

---

### `Y5-C11` — Actor DS cục bộ chỉ quan sát 1 ô tâm (`0.25%` bản đồ, `1/11` FoV)
- **ID:** `Y5-C11` | **Bug_Class:** `RESEARCH_DESIGN` | **Reachability:** `ACTIVE_NEIGHBOR82` | **V387_Status:** `UNFIXED_IN_V387` | **Severity:** `MEDIUM`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py:33-41`
- **Root Cause:** `zhang_local_ds_v280` chỉ trích xuất `(p_T, p_F)` tại đúng 1 ô chứa UAV (`50m × 50m`, tức `1/400 = 0.25%` bản đồ và `1/11` trường nhìn cảm biến), khiến actor không nhìn thấy ranh giới bất định lân cận để điều hướng khám phá hay chọn gói tin ưu tiên. Vì thay đổi số chiều observation làm gãy các checkpoint legacy 2D, đây là thay đổi `RESEARCH_DESIGN` phải qua cờ opt-in.
- **Root-Cause Fix (`RESEARCH_DESIGN` opt-in):** Giữ `"center_cell"` (2D) làm mặc định tương thích ngược, đồng thời bổ sung chế độ opt-in `local_ds_mode: str = "patch3x3_frontier"` (22D: 9 ô lân cận `3×3` quanh UAV `× 2` xác suất `(m_T, m_F)` = 18D + 4 thống kê biên bất định theo 4 hướng N/E/S/W, tính thuần từ `ledger` cục bộ `rx=u` để bảo toàn tuyệt đối POMDP privacy).
- **Thiết kế Diff (`research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py`):**
  ```diff
  --- a/research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py
  +++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py
  @@ -30,12 +30,28 @@
  -def compute_local_ds_obs(net, u, cell_idx):
  +def compute_local_ds_obs(net, u, cell_idx, *, local_ds_mode: str = 'center_cell'):
       # Mode mặc định giữ nguyên 2D cho checkpoint legacy
       if local_ds_mode == 'center_cell':
           return center_m_t, center_m_f
  +    if local_ds_mode == 'patch3x3_frontier':
  +        # Chỉ đọc từ ledger nội bộ của chính UAV u (rx == u) -> không vi phạm POMDP privacy
  +        # Trả về vector 22D: 9*(m_T, m_F) + 4 mean_uncertainty theo 4 hướng (N, E, S, W)
  +        ...
  ```
- **Non-mocked Regression Test (`tests/v387_y5/test_y5_c11_local_ds_patch.py`):** Kiểm tra `local_ds_mode='center_cell'` trả về 2D khớp bit-for-bit với V387, còn `local_ds_mode='patch3x3_frontier'` trả về 22D nằm trong `[0.0, 1.0]` và **bất biến** khi thay đổi `ledger` của peer `v != u` (chứng minh không rò rỉ POMDP).
---

## 4. Phân tích & Thiết kế Sửa lỗi Chi tiết (`Y5-C12` – `Y5-C17`)

### `Y5-C12` — Rò rỉ khóa DSDV `all_at_stop_*` trong báo cáo Neighbor82 & bỏ sót `v383_control_lost_total` qua reset
- **ID:** `Y5-C12` | **Bug_Class:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **V387_Status:** `UNFIXED_IN_V387` | **Severity:** `MEDIUM`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:33-35, 74-77, 120-124`
- **Root Cause:**
  1. Dòng `33-35`: `read_neighbor82_production_metrics_v381` chỉ đổi tên các khóa bắt đầu bằng `active_dsdv_` sang `legacy_storage_*`, nhưng `_read_production_gcs_metrics_common_v381` (dòng `120-124`) trả về 5 khóa `all_at_stop_control_enqueued`, `all_at_stop_control_fifo_lost`, `all_at_stop_trigger_generated`, `all_at_stop_trigger_rx`, `all_at_stop_trigger_rebroadcast` vốn thuộc bộ đệm FIFO HELLO dùng chung của DSDV, khiến chúng lọt nguyên vào báo cáo Neighbor82 như thể Neighbor82 có triggered DSDV traffic.
  2. Dòng `74-77`: `if np.any(control_lost > 0) and net.routing_profile == 'dsdv': raise RuntimeError(...)` chỉ kiểm tra `dsdv_control_lost` hiện tại mà bỏ qua `v383_control_lost_total` đã tích lũy qua các lần `auto_reset_gpu()`.
- **Root-Cause Fix (`CODE_BUG`):**
  1. Trong `read_neighbor82_production_metrics_v381`: đổi tên cả prefix `all_at_stop_` sang `legacy_storage_all_at_stop_` (hoặc loại bỏ các khóa `trigger_*` DSDV không áp dụng cho `neighbor82` và giữ `legacy_storage_hello_fifo_*`).
  2. Trong `_read_production_gcs_metrics_common_v381`: kiểm tra tổng `(get('v383_control_lost_total') + control_lost) > 0` khi `net.routing_profile == 'dsdv'`.
- **Unified Diff (`research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py`):**
  ```diff
  --- a/research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py
  +++ b/research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py
  @@ -33,3 +33,5 @@
       for key in list(result):
           if key.startswith('active_dsdv_'):
               result['legacy_storage_' + key[len('active_dsdv_'):]] = result.pop(key)
  +        elif key.startswith('all_at_stop_'):
  +            result['legacy_storage_' + key] = result.pop(key)
  @@ -75,3 +77,4 @@
  -    control_lost = get('dsdv_control_lost')
  -    if np.any(control_lost > 0) and net.routing_profile == 'dsdv':
  +    control_lost = get('dsdv_control_lost')
  +    total_control_lost = get('v383_control_lost_total') + control_lost
  +    if np.any(total_control_lost > 0) and net.routing_profile == 'dsdv':
           raise RuntimeError('Bounded Warp DSDV control FIFO dropped packet(s); source parity INVALID')
  ```
- **Non-mocked Regression Test (`tests/v387_y5/test_y5_c12_metrics_v313_leaks.py`):**
  1. Gọi `read_neighbor82_production_metrics_v381(net)`: khẳng định không còn khóa nào bắt đầu bằng `all_at_stop_` hoặc `active_dsdv_`.
  2. Gán `v383_control_lost_total[0] = 1, dsdv_control_lost[0] = 0` trên profile `dsdv`: khẳng định `read_production_metrics(net)` ném `RuntimeError`.

---

### `Y5-C13` — Chứng cứ cảm biến lặp lại trên cùng ô giả định độc lập i.i.d. (bỏ qua tương quan `DSCorrelationMitigator`)
- **ID:** `Y5-C13` | **Bug_Class:** `RESEARCH_DESIGN` | **Reachability:** `SHARED_CORE` | **V387_Status:** `UNFIXED_IN_V387` | **Severity:** `MEDIUM`
- **File & Line:** `research/zhang_xue/src/zhang_xue/belief/ds_correlation_mitigation.py:1-60`, `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:82`, `configuration.py:85`
- **Root Cause:** `DSCorrelationMitigator` tồn tại trong `belief/ds_correlation_mitigation.py` nhưng chỉ dùng cho hiệu chuẩn offline, trong khi `sensor_revisit_cooldown_steps = 0` mặc định coi mọi lần quét liên tiếp trên cùng ô là độc lập i.i.d. (chỉ cần 2 false positive liên tiếp trên cùng một ô đã đẩy $m(F) = 1 - (1-0.8)^2 = 0.96 \ge 0.95$).
- **Root-Cause Fix (`RESEARCH_DESIGN` opt-in):** Giữ nguyên hành vi mặc định khi `sensor_revisit_cooldown_steps == 0` và `sensor_ar1_rho == 0.0` để bảo toàn parity baseline; bổ sung cờ opt-in `sensor_ar1_rho: float = 0.0` (thuộc `[0.0, 1.0)`) và `sensor_revisit_cooldown_steps: int = 0` trong `configuration.py` / `mission_v79.py`, nối trực tiếp vào `_sense_visible_lane_v249` để suy giảm trọng số mẫu lặp lại cùng `(uav, cell)` trong cửa sổ cooldown theo $w = 1 - \rho^{\Delta t_{\text{revisit}}}$.
- **Thiết kế Diff (`configuration.py` & `_sense_visible_lane_v249`):**
  ```diff
  --- a/configuration.py
  +++ b/configuration.py
  @@ -85,1 +85,3 @@
   sensor_revisit_cooldown_steps: int = 0
  +sensor_ar1_rho: float = 0.0  # Opt-in AR(1) correlation discount trong [0.0, 1.0)
  ```
  Trong `_sense_visible_lane_v249`: khi `sensor_ar1_rho > 0.0` và `dt_revisit < sensor_revisit_cooldown_steps`, nhân độ tin cậy mẫu mới với `1.0 - pow(sensor_ar1_rho, dt_revisit)` (hoặc bỏ qua nếu `sensor_revisit_cooldown_steps > 0` và `sensor_ar1_rho == 0.0`).
- **Non-mocked Regression Test (`tests/v387_y5/test_y5_c13_sensor_correlation.py`):** Quét 2 lần liên tiếp cùng một ô với `false_positive=True`: khi `sensor_ar1_rho=0.0, cooldown=0` đạt $m(F)=0.96$; khi bật `sensor_ar1_rho=0.8, cooldown=5` khẳng định $m(F) < 0.95$ sau 2 lần quét liên tiếp.

---

### `Y5-C14` — Phạt va chạm quét (`_extra_swept_penalty_v306`) cộng `extra_pair += 2` ($O(k^2)$) và có thể phạt kép
- **ID:** `Y5-C14` | **Bug_Class:** `CODE_BUG` | **Reachability:** `SHARED_CORE` | **V387_Status:** `UNFIXED_IN_V387` | **Severity:** `MEDIUM`
- **File & Line:** `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:183-210`
- **Root Cause:** Dòng `200-201` tăng `extra_pair += 2` cho mỗi cặp `(i, j)` có đoạn di chuyển cắt nhau trong bước, dẫn đến tăng bậc bình phương $O(k^2)$ khi $k$ UAV đi ngang gần nhau (thay vì đếm số UAV vi phạm duy nhất như va chạm cuối bước), và mặc dù dòng `188-189` bỏ qua cặp `(i, j)` đang ở gần nhau cuối bước, UAV `i` vẫn có thể bị phạt thêm qua một UAV `k` khác dù `i` đã bị tính va chạm cuối bước (`end_collided_mask`).
- **Root-Cause Fix (`CODE_BUG`):** Dùng bitmask `end_collided_mask` (UAV đã vi phạm `safe_distance` ở cuối bước) và `swept_mask` (UAV có quỹ đạo cắt qua UAV khác trong bước); chỉ phạt `new_swept = swept_mask & (~end_collided_mask)` và đếm số bit `popcount(new_swept)` (tối đa 1 lần mỗi UAV mỗi bước, $O(N)$).
- **Unified Diff (`research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py`):**
  ```diff
  --- a/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
  +++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
  @@ -183,20 +183,31 @@
  +        end_collided_mask = int(0)
  +        for i in range(6):
  +            if battery[e, i] <= 0.0:
  +                continue
  +            for j in range(i + 1, 6):
  +                if battery[e, j] <= 0.0:
  +                    continue
  +                dx = pos[e, i, 0] - pos[e, j, 0]
  +                dy = pos[e, i, 1] - pos[e, j, 1]
  +                if dx * dx + dy * dy < safe_distance * safe_distance:
  +                    end_collided_mask = end_collided_mask | (1 << i) | (1 << j)
  +        swept_mask = int(0)
           for i in range(6):
               ...
               for j in range(i+1,6):
                   if battery[e,j] <= 0.0:
                       continue
                   end_dx = x1-pos[e,j,0]
                   end_dy = y1-pos[e,j,1]
                   if end_dx*end_dx+end_dy*end_dy < safe_distance*safe_distance:
                       continue
                   ...
                   if mdx*mdx+mdy*mdy < safe_distance*safe_distance:
  -                    extra_pair += 2
  +                    swept_mask = swept_mask | (1 << i) | (1 << j)
  +        new_swept_mask = swept_mask & (~end_collided_mask)
  +        for i in range(6):
  +            if (new_swept_mask & (1 << i)) != 0:
  +                extra_pair += 1
  ```
- **Non-mocked Regression Test (`tests/v387_y5/test_y5_c14_swept_collision_mask.py`):** Dựng 3 UAV cắt chéo nhau tại điểm giữa bước trên Warp CPU (và 1 UAV đã va chạm cuối bước với UAV thứ 4): khẳng định `extra_pair` đúng bằng số UAV mới bị va chạm quét chưa nằm trong `end_collided_mask` (không bao giờ $> 6$ hay bị nhân đôi).

---

### `Y5-C15` — Lỗi thống kê ở `dual_fidelity_eval.py`, `source_workload_v330.py`, và `v177_model_metrics.py`
- **ID:** `Y5-C15` | **Bug_Class:** `CODE_BUG` | **Reachability:** `LEGACY` | **V387_Status:** `UNFIXED_IN_V387` | **Severity:** `LOW`
- **File & Line:** `uav_network/experiments/dual_fidelity_eval.py:41, 75-78, 90, 94`, `research/zhang_xue/src/zhang_xue/gpu/source_workload_v330.py:125`, `scripts/gpu/v177_model_metrics.py:98`
- **Root Cause:**
  1. `dual_fidelity_eval.py`: gán cứng `censored_mean_aoi_s = 120.0` (dòng `41`); tính trung bình có trọng số của các `p95_aoi_s` từng episode bằng trọng số `w_sum` sai lệch (dòng `75-78`, về mặt toán học trung bình của các bách phân vị $P_{95}$ không bằng $P_{95}$ gộp); dòng `90` đánh dấu thành công `targets_delivered >= total_targets` ngay cả khi `total_targets == 0` hoặc `safety_violations > 0` (dòng `94`).
  2. `source_workload_v330.py:125`: trả về `0.` thay vì `None` khi `generated == 0` (lẫn lộn giữa "0% delivery" và "không có gói tin nào được sinh").
  3. `v177_model_metrics.py:98`: hardcode ngưỡng tốc độ `v <= 15` thay vì đọc từ cấu hình `v_max`.
- **Root-Cause Fix (`CODE_BUG`):**
  1. Trong `dual_fidelity_eval.py`: lấy `horizon_s` động cho censored AoI, tính `p95_aoi_s` trên tập mẫu AoI gộp (hoặc báo rõ `mean_episode_p95_aoi_s` khi không giữ được raw samples), và yêu cầu `total_targets > 0 and targets_delivered >= total_targets and safety_violations == 0`.
  2. Trong `source_workload_v330.py:125`: trả về `None` khi `generated <= 0`.
  3. Trong `v177_model_metrics.py:98`: truyền tham số `v_max: float = 15.0` thay vì hardcode.
- **Unified Diff (tóm tắt 3 điểm):**
  - `research/zhang_xue/src/zhang_xue/gpu/source_workload_v330.py:125`: `- return 0.` $\to$ `+ return None` (khi `generated <= 0`).
  - `uav_network/experiments/dual_fidelity_eval.py:90-94`: sửa điều kiện thành `total_targets > 0 and targets_delivered >= total_targets and safety_violations == 0`.
  - `scripts/gpu/v177_model_metrics.py:98`: thêm tham số `v_max: float = 15.0` vào chữ ký hàm và dùng `v <= v_max`.
- **Non-mocked Regression Test (`tests/v387_y5/test_y5_c15_legacy_eval_guards.py`):** Kiểm tra `source_workload_v330` trả về `None` khi `generated=0`, và `dual_fidelity_eval` trả `success=False` khi `total_targets=0` hoặc `safety_violations=1`.

---

### `Y5-C16` — 4 lỗi tồn đọng trên nhánh legacy (oracle `battery_j`, CPU EWMA ghi đè `ledger`, reset `prior_hello` tại `0.1 W`, `_obstacle3_v332` trả về `(0,0,0)`)
- **ID:** `Y5-C16` | **Bug_Class:** `CODE_BUG` | **Reachability:** `LEGACY` | **V387_Status:** `UNFIXED_IN_V387` | **Severity:** `MEDIUM`
- **File & Line:** `observations.py:129`, `delivery.py:100-105`, `scripts/gpu/train_one_hop_power_v365.py:395-396`, `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:37-77`
- **Root Cause:**
  1. `observations.py:129`: kiểm tra trực tiếp trạng thái oracle `self.battery_j[p_id] > 0.0` khi `compact3_decentralized_peer_select=False` (vi phạm POMDP privacy ở nhánh legacy CPU).
  2. `delivery.py:100-105`: chế độ `aoi_ewma_end_to_end` trên CPU ghi đè thẳng `ledger_pos/neg` khi `gen_ts > old_g` thay vì giữ quy luật MAX/EWMA nhất quán với GPU.
  3. `train_one_hop_power_v365.py:395-396`: đặt lại `prior_hello` / `prior_data` về `POWER_REF = 0.1 W` khi reset ngay cả khi `max_learned_power_w < 0.1 W` (vượt trần công suất cho phép ở bước đầu sau reset).
  4. `zhang_obstacle3_v332.py:37-77`: hàm `_obstacle3_v332` vẫn trả về `(0, 0, 0)` trên các đường dẫn không phải Neighbor82.
- **Root-Cause Fix (`CODE_BUG`):**
  1. `observations.py:129`: bỏ kiểm tra `self.battery_j[p_id] > 0.0`, chỉ dựa vào `route_expiry` cục bộ (giống `compact3_decentralized_peer_select=True`).
  2. `delivery.py:100-105`: dùng `max(decayed_old, new_val)` đồng nhất với kernel GPU.
  3. `train_one_hop_power_v365.py:395-396`: kẹp giá trị reset `min(POWER_REF, max_learned_power_w)`.
  4. `zhang_obstacle3_v332.py:37-77`: bỏ nhánh early-return `(0, 0, 0)` hoặc đọc cùng bảng chướng ngại vật thực của world.
- **Non-mocked Regression Test (`tests/v387_y5/test_y5_c16_legacy_consistency.py`):** Chạy `train_one_hop_power_v365` với `max_learned_power_w=0.05` qua 1 lần `auto_reset_gpu()`: khẳng định `prior_hello <= 0.05`; kiểm tra `observations.py` cho kết quả chọn peer bất biến khi thay đổi `self.battery_j[p_id]` của peer không có route hợp lệ.

---

### `Y5-C17` — `mean_active_power_v387` trả về `None` gây `TypeError` crash ở `compare_rf100_learner_v375.py` / `compare_neighbor82_power_v377.py` & `active_uav_seconds` thiếu `* dt_s`
- **ID:** `Y5-C17` | **Bug_Class:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **V387_Status:** `NEW_IN_V387` (`ARBITER_CONFIRMED`) | **Severity:** `HIGH`
- **File & Line:** `scripts/gpu/one_hop_metrics_v387.py:15-17`, `scripts/gpu/compare_rf100_learner_v375.py:63-66`, `scripts/gpu/compare_neighbor82_power_v377.py:98-99, 140-141`, `scripts/gpu/train_one_hop_power_v365.py:311`
- **Root Cause:**
  1. `one_hop_metrics_v387.py:15-17`: `mean_active_power_v387` trả về `None` khi `active_samples == 0` (ví dụ tất cả UAV hết pin ngay từ đầu hoặc cấu hình 0 mẫu hoạt động), nhưng hai script gọi trực tiếp là `compare_rf100_learner_v375.py:63-66` (`abs(r['mean_p_hello_w'] - CAP)`) và `compare_neighbor82_power_v377.py:98-99, 140-141` (`sum(...) / len(subset)`, `round(x['mean_p_hello_w'], 5)`) không kiểm tra `None`, gây sập `TypeError: unsupported operand type(s) for -: 'NoneType' and 'float'` / `type NoneType doesn't define __round__ method`.
  2. `train_one_hop_power_v365.py:311`: `sum_fields['active_uav_seconds'] += int((battery_pre > 0).sum())` cộng **số mẫu UAV-bước** thay vì nhân với `float(world.params.dt_s)`, làm sai lệch hoàn toàn đại lượng có đơn vị giây (`_seconds`) mỗi khi `dt_s != 1.0`.
- **Root-Cause Fix (`CODE_BUG`):**
  1. Giữ hợp đồng `None` an toàn ở `mean_active_power_v387` khi `active_samples == 0`, đồng thời bổ sung guard tường minh cho `None` ở `compare_rf100_learner_v375.py` và `compare_neighbor82_power_v377.py` (lọc giá trị `is not None` trước khi `sum/len` hoặc `round`, trả về `None` / `False` cho tiêu chí kiểm tra cap nếu thiếu mẫu hợp lệ).
  2. Trong `train_one_hop_power_v365.py:311`: nhân `* float(world.params.dt_s)` (và giữ trường `active_uav_step_samples` riêng cho mẫu đếm rời rạc).
- **Unified Diff:**
  - `scripts/gpu/train_one_hop_power_v365.py`:
  ```diff
  --- a/scripts/gpu/train_one_hop_power_v365.py
  +++ b/scripts/gpu/train_one_hop_power_v365.py
  @@ -310,2 +310,3 @@
  -        sum_fields['active_uav_seconds'] += int((battery_pre > 0).sum())
  +        sum_fields['active_uav_seconds'] += float((battery_pre > 0).sum()) * float(world.params.dt_s)
  +        sum_fields['active_uav_step_samples'] = sum_fields.get('active_uav_step_samples', 0) + int((battery_pre > 0).sum())
  ```
  - `scripts/gpu/compare_rf100_learner_v375.py`:
  ```diff
  --- a/scripts/gpu/compare_rf100_learner_v375.py
  +++ b/scripts/gpu/compare_rf100_learner_v375.py
  @@ -62,5 +62,6 @@
  -    hello_err = abs(r['mean_p_hello_w'] - CAP)
  -    data_err = abs(r['mean_p_data_w'] - CAP)
  +    p_h = r.get('mean_p_hello_w')
  +    p_d = r.get('mean_p_data_w')
  +    hello_err = None if p_h is None else abs(p_h - CAP)
  +    data_err = None if p_d is None else abs(p_d - CAP)
  ```
  - `scripts/gpu/compare_neighbor82_power_v377.py`:
  ```diff
  --- a/scripts/gpu/compare_neighbor82_power_v377.py
  +++ b/scripts/gpu/compare_neighbor82_power_v377.py
  @@ -97,3 +97,5 @@
  -    mean_h = sum(x['mean_p_hello_w'] for x in subset) / len(subset)
  -    mean_d = sum(x['mean_p_data_w'] for x in subset) / len(subset)
  +    valid_h = [x['mean_p_hello_w'] for x in subset if x.get('mean_p_hello_w') is not None]
  +    valid_d = [x['mean_p_data_w'] for x in subset if x.get('mean_p_data_w') is not None]
  +    mean_h = (sum(valid_h) / len(valid_h)) if valid_h else None
  +    mean_d = (sum(valid_d) / len(valid_d)) if valid_d else None
  @@ -139,3 +141,3 @@
  -    'mean_p_hello_w': round(x['mean_p_hello_w'], 5),
  -    'mean_p_data_w': round(x['mean_p_data_w'], 5),
  +    'mean_p_hello_w': None if x.get('mean_p_hello_w') is None else round(x['mean_p_hello_w'], 5),
  +    'mean_p_data_w': None if x.get('mean_p_data_w') is None else round(x['mean_p_data_w'], 5),
  ```
- **Non-mocked Regression Test (`tests/v387_y5/test_y5_c17_active_power_none_and_dt.py`):**
  1. Gọi `mean_active_power_v387(0.0, 0)` rồi truyền kết quả vào hàm tổng hợp của `compare_rf100_learner_v375` và `compare_neighbor82_power_v377`: khẳng định không phát sinh `TypeError`.
  2. Chạy `train_one_hop_power_v365` 2 bước với `dt_s = 0.5` và 6 UAV còn pin: khẳng định `active_uav_seconds == pytest.approx(6.0)` (tức `12 * 0.5`), không phải `12`.

---

## 5. Tuân thủ giới hạn `<= 500 LOC/file` & Lộ trình Tích hợp Sạch

Mọi bản vá đề xuất đều giữ nguyên hoặc giảm kích thước từng file dưới ngưỡng `500 LOC/file` (không nhồi thêm logic mới vào các file lớn):
- **Các file nhỏ gọn sửa trực tiếp (`< 350 LOC` sau sửa):**
  - `scripts/gpu/gcs_information_gain_v387.py` (~75 LOC)
  - `scripts/gpu/one_hop_metrics_v387.py` (~75 LOC)
  - `scripts/gpu/one_hop_episode_metrics_v383.py` (~70 LOC)
  - `scripts/gpu/effective_runtime_manifest_v378.py` (~100 LOC)
  - `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py` (~190 LOC)
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py` (~225 LOC)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py` (~310 LOC)
- **Các file đã tiệm cận hoặc vượt ngưỡng (`one_hop_world_v365.py`, `train_one_hop_power_v365.py`, `mission_v79.py`):** chỉ áp dụng delta tối thiểu (`5–15 LOC`) hoặc tách logic mới (như `patch3x3_frontier`, `xue_shafer_discount_v387`) sang module chuyên trách `<= 200 LOC` để đảm bảo tuân thủ tuyệt đối `<= 500 LOC/file`.
- **Thứ tự hợp nhất khuyến nghị:**
  1. **Đợt 1 (P0 `CODE_BUG` trên đường chạy chính `ACTIVE_NEIGHBOR82` & `SHARED_CORE`):** `Y5-C01`, `Y5-C02`, `Y5-C03`, `Y5-C04`, `Y5-C05`, `Y5-C10`, `Y5-C17`.
  2. **Đợt 2 (`CODE_BUG` telemetry/safety & legacy parity):** `Y5-C06`, `Y5-C08`, `Y5-C12`, `Y5-C14`, `Y5-C07`, `Y5-C15`, `Y5-C16`.
  3. **Đợt 3 (`RESEARCH_DESIGN` opt-in ablation flags):** `Y5-C09` (`xue_shafer_discount_v387`), `Y5-C11` (`local_ds_mode='patch3x3_frontier'`), `Y5-C13` (`sensor_ar1_rho`).
