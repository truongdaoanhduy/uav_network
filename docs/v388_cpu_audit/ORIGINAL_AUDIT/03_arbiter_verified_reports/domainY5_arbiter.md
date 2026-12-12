# BÁO CÁO TRỌNG TÀI ĐỘC LẬP V387 — DOMAIN Y5
**(Dempster-Shafer Evidence Theory, AoI, Reward Formulation, Telemetry, CPU/GPU Parity & Metrics)**

- **Mã nguồn kiểm chứng V387 (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v387/V387_FULL_SOURCE_97_ISSUE_CPU_EVIDENCE_20261210/SOURCE`
- **Bài báo tham chiếu:** `electronics-15-01875.pdf` (Xue et al. 2026) & `Enhancing_Multi-UAV_Reconnaissance_and_Search_Through_Double_Critic_DDPG_With_Belief_Probability_Maps.pdf` (Zhang et al. 2024)
- **Báo cáo đầu vào:** `domainY5_agentA.md` (16 mục: `Y5-A-01`..`Y5-A-16`) và `domainY5_agentB.md` (19 mục: `Y5-B-01`..`Y5-B-19`)
- **Giao thức:** 2-Agent Consensus + 3rd-Agent Independent Code Verification trên mã nguồn V387

---

## BẢNG TỔNG HỢP KẾT QUẢ TRỌNG TÀI V387 — DOMAIN Y5

| Hạng mục | Số lượng | Chi tiết |
|---|---:|---|
| Tổng phát hiện từ Agent A | 16 | `Y5-A-01` .. `Y5-A-16` |
| Tổng phát hiện từ Agent B | 19 | `Y5-B-01` .. `Y5-B-19` |
| **CONSENSUS_ACCEPTED** | **16** | `Y5-C01` .. `Y5-C16` |
| **ARBITER_CONFIRMED** | **1** | `Y5-C17` (`Y5-B-03`) |
| **Tổng số lỗi được chấp nhận** | **17** | `Y5-C01` .. `Y5-C17` |
| **ARBITER_REJECTED (False Positive / Non-Bug)** | **0** | Không có mục nào bị bác bỏ (cả 16 mục A và 19 mục B đều có bằng chứng mã nguồn V387 thực tế) |

### Phân bố 17 mục được chấp nhận (`Y5-C01`..`Y5-C17`)

| Tiêu chí | Phân loại | Số lượng | Danh sách ID |
|---|---|---:|---|
| **Mức độ nghiêm trọng** | `CRITICAL` | 2 | `Y5-C02`, `Y5-C03` |
| | `HIGH` | 7 | `Y5-C01`, `Y5-C04`, `Y5-C05`, `Y5-C06`, `Y5-C07`, `Y5-C10`, `Y5-C17` |
| | `MEDIUM` | 7 | `Y5-C08`, `Y5-C09`, `Y5-C11`, `Y5-C12`, `Y5-C13`, `Y5-C14`, `Y5-C16` |
| | `LOW` | 1 | `Y5-C15` |
| **Bug_Class** | `CODE_BUG` | 13 | `Y5-C01`, `Y5-C02`, `Y5-C03`, `Y5-C05`, `Y5-C06`, `Y5-C07`, `Y5-C08`, `Y5-C10`, `Y5-C12`, `Y5-C14`, `Y5-C15`, `Y5-C16`, `Y5-C17` |
| | `RESEARCH_DESIGN` | 4 | `Y5-C04`, `Y5-C09`, `Y5-C11`, `Y5-C13` |
| **Reachability** | `ACTIVE_NEIGHBOR82` | 8 | `Y5-C01`, `Y5-C04`, `Y5-C06`, `Y5-C08`, `Y5-C09`, `Y5-C11`, `Y5-C12`, `Y5-C17` |
| | `SHARED_CORE` | 6 | `Y5-C02`, `Y5-C03`, `Y5-C05`, `Y5-C10`, `Y5-C13`, `Y5-C14` |
| | `LEGACY` | 3 | `Y5-C07`, `Y5-C15`, `Y5-C16` |
| **Trạng thái V387** | `NEW_IN_V387` | 3 | `Y5-C01`, `Y5-C04`, `Y5-C17` |
| | `PARTIAL_FIX_V387` | 4 | `Y5-C02`, `Y5-C03`, `Y5-C06`, `Y5-C08` |
| | `UNFIXED_IN_V387` | 10 | `Y5-C05`, `Y5-C07`, `Y5-C09`, `Y5-C10`, `Y5-C11`, `Y5-C12`, `Y5-C13`, `Y5-C14`, `Y5-C15`, `Y5-C16` |

### Ghi nhận các bản vá V387 đã được Trọng tài xác minh đóng kín
1. **`funded_idle_baseline_v386` (`scripts/gpu/one_hop_energy_ledger_v386.py:73-85`):** Đã sửa lỗ hổng `X5-C04` bằng cách tính `funded_fraction = torch.clamp(listen / torch.clamp(requested_listen, min=1e-12), 0., 1.)` và nhân `idle_exposure * funded_fraction` trước khi tính `exempt`.
2. **Tách `components[e, 0]` trong `mission_v288.py` (`research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:124`):** Đã sửa lỗi `X5-C03` bằng `components[e, 0] += r1 + r2` thay vì ghi đè `components[e, 1]`.
3. **Đóng Hover Count-Farming & Peer Gossip-Farming trên nhánh `neighbor82_v377=True` (`scripts/gpu/train_one_hop_power_v365.py:345-350`, `scripts/gpu/gcs_information_gain_v387.py:45-48`):** Thay `gcs_max_gain_v364` bằng `gcs_information_gain_v387` (chỉ thưởng phần giảm tối thiểu `minimum[e, c]` đơn điệu) và ép `peer_novel = 0` (tuy vẫn còn mở trên các nhánh không phải Neighbor82, xem `Y5-C02`).
4. **Đóng Discovery Oscillation Farming trên nhánh `neighbor82_v377=True` (`scripts/gpu/one_hop_world_v365.py:209-216`, `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:84-88`):** Khi `zhang_once_per_cell_v387=True`, `above[e, c]` được chốt `1` vĩnh viễn theo episode (tuy mặc định vẫn là `False`, xem `Y5-C03`).
5. **Chống pha loãng `mean_p_hello_w` / `mean_p_data_w` bởi UAV chết (`scripts/gpu/one_hop_metrics_v387.py:6-17`, `scripts/gpu/train_one_hop_power_v365.py:270-272, 449-450`):** Dùng `powered_sample_v387` đếm theo `active_samples` thay vì chia cho `steps * envs * 6` (tuy sinh ra bug `None` ở `Y5-C17`).
6. **Ghi nhận `accumulate_neighbor82_completed_v387` trước `auto_reset_gpu()` (`scripts/gpu/train_one_hop_power_v365.py:387-390`):** Đã hook trước khi reset (tuy vẫn còn lỗi nội tại ở `Y5-C06`).

---

## PHẦN 1: CÁC LỖI ĐỒNG THUẬN (`CONSENSUS_ACCEPTED`)

### [Y5-C01] `gcs_information_gain_v387.py` thiếu kiểm tra `blocked` / `failed` và hardcode `400` ô lưới
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** NEW_IN_V387
- **Mã V386 tương ứng:** Mới trong V387
- **Nguồn phát hiện:** Agent A + Agent B (`Y5-A-01` + `Y5-B-01`)
- **Vị trí (File:Line trong V387):** `scripts/gpu/gcs_information_gain_v387.py:26-61`, `scripts/gpu/one_hop_world_v365.py:146-147, 153`, `scripts/gpu/train_one_hop_power_v365.py:345-350, 451`
- **Bằng chứng mã nguồn V387:**
  - `gcs_information_gain_v387.py:26-49`: kernel `update_gcs_info_v387` không nhận và không kiểm tra `blocked[e]` hay `failed[e]`, vẫn cập nhật `minimum[e, c] = wp.min(was, u)` và `delta[e, c] = wp.max(0.0, was - now)`.
  - `gcs_information_gain_v387.py:56` và `one_hop_world_v365.py:146-147, 153`: hardcode số ô `400` (`(world.envs, 400)`).
  - `train_one_hop_power_v365.py:349-350, 451`: cộng thẳng `novel.sum()` vào `sum_fields['gcs_info_gain_v387']` và `gcs_information_bonus` mà không loại trừ world `failed`.
- **Nguyên nhân gốc (Root Cause):** Kernel mới V387 bỏ qua mặt nạ trạng thái thất bại/bị chặn của world và giả định cố định kích thước lưới `20×20 = 400`.
- **Tác động:** Nếu một bước bị đánh dấu `failed` hoặc `blocked`, `gcs_min_u_v387` bị tiêu thụ vĩnh viễn và `gcs_info_gain_v387` / `gcs_information_bonus` ghi nhận giá trị rác từ bước lỗi dù reward cuối cùng bị zero hóa. Đồng thời không tổng quát hóa được nếu kích thước bản đồ thay đổi.

### [Y5-C02] Hover Count-Farming & 5× Peer Gossip-Farming vẫn MỞ hoàn toàn trên các nhánh không phải Neighbor82 (`DSDV` / `HELLO90` / `HELLO110` / `V345`)
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** CRITICAL
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V387:** PARTIAL_FIX_V387
- **Mã V386 tương ứng:** `X5-C01`
- **Nguồn phát hiện:** Agent A + Agent B (`Y5-A-02` + `Y5-B-04`)
- **Vị trí (File:Line trong V387):** `scripts/gpu/one_hop_world_v365.py:215-216`, `scripts/gpu/train_one_hop_power_v365.py:345-348, 451-452`, `scripts/gpu/train_joint_radio_v345.py:180-190`
- **Bằng chứng mã nguồn V387:**
  - `one_hop_world_v365.py:215-216`: `if network_information_gain_reward_v387 is None: network_information_gain_reward_v387 = neighbor82_v377` -> mọi cấu hình `DSDV`, `HELLO90`, `HELLO110` (`neighbor82_v377=False`) đều tắt `gcs_information_gain_v387`.
  - `train_one_hop_power_v365.py:345-348`: khi cờ này `False`, `novel = torch.as_tensor(delta['gcs_max_gain_v364'], dtype=torch.float32)` và `peer_novel = torch.as_tensor(delta['peer_max_gain_v364'], dtype=torch.float32)` -> thưởng `2.0 * gcs_max_gain_v364 + 0.2 * peer_max_gain_v364`.
- **Nguyên nhân gốc (Root Cause):** Bản vá `gcs_information_gain_v387` chỉ được bật mặc định khi `neighbor82_v377=True`; các nhánh `DSDV`, `HELLO90`, `HELLO110`, `compare_rf100_learner_v375`, và `train_joint_radio_v345` vẫn dùng bộ đếm `max_gain_v364` cộng dồn không giới hạn trên.
- **Tác động:** Trên tất cả các baseline/ablation ngoài Neighbor82, UAV có thể đứng yên tại chỗ (hover) và phát lại quan sát cũ hoặc gossip qua 5 peer để in thưởng `+3.0` mỗi count (`2.0` GCS + `5 × 0.2` peer) vô hạn định.

### [Y5-C03] `zhang_once_per_cell_v387=False` mặc định vẫn mở lỗ hổng Discovery Oscillation Farming ($r_2$) trên mọi nhánh ngoài Neighbor82
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** CRITICAL
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V387:** PARTIAL_FIX_V387
- **Mã V386 tương ứng:** `X5-C02`
- **Nguồn phát hiện:** Agent A + Agent B (`Y5-A-04` phần 2 + `Y5-B-05`)
- **Vị trí (File:Line trong V387):** `scripts/gpu/one_hop_world_v365.py:209-212`, `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:84-88`, `scripts/gpu/train_joint_radio_v345.py:150-155`
- **Bằng chứng mã nguồn V387:**
  - `one_hop_world_v365.py:209-212`: `if zhang_once_per_cell_v387 is None: zhang_once_per_cell_v387 = False`.
  - `mission_v288.py:84-88`: khi `once_per_cell == 0`, `above[e, c] = wp.uint8(1) if currently_above else wp.uint8(0)` — cờ `above` bị xóa mỗi khi `m(F) < threshold`.
- **Nguyên nhân gốc (Root Cause):** Cờ `zhang_once_per_cell_v387` chỉ được bật bởi trainer Neighbor82 (`train_one_hop_power_v365.py:142`) chứ không bật mặc định trong factory hoặc `mission_v79_parameters.py` / `train_joint_radio_v345.py`.
- **Tác động:** Bất kỳ nhánh nào không bật cờ thủ công (DSDV, HELLO90/110, `V345`, hoặc test trực tiếp `make_one_hop_world_v365`) đều cho phép tác nhân dao động qua ngưỡng $\tau$ để nhận lặp lại $r_2 = \omega_2 = +10.0$ mỗi lần vượt lên.

### [Y5-C04] Xung đột tỷ lệ giữa `mission_v288` (`+12,150`) và `gcs_information_gain_v387` (`+800`, tỷ lệ `15.19×`) cùng với `peer_novel=0` triệt tiêu động lực relay
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** RESEARCH_DESIGN
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** NEW_IN_V387 / UNFIXED_IN_V387
- **Mã V386 tương ứng:** `X5-C01` / `X5-C03`
- **Nguồn phát hiện:** Agent A + Agent B (`Y5-A-03` + `Y5-B-06`)
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:17-18, 114-119`, `scripts/gpu/gcs_information_gain_v387.py:51-61`, `scripts/gpu/train_one_hop_power_v365.py:345-352, 451-452`
- **Bằng chứng mã nguồn V387:**
  - `mission_v288.py:17-18`: `OMEGA1_V288 = 30.0`, `OMEGA2_V288 = 10.0` -> trần thưởng cục bộ là `400 * 30.0 + 15 * 10.0 = +12,150` (trên bản đồ 15 mục tiêu) *mà không cần gửi gói tin tới GCS*.
  - `train_one_hop_power_v365.py:347, 451`: `gcs_information_gain_v387` có trần `2.0 * 400 = +800` (tỷ lệ `15.19×`), trong khi `peer_novel = torch.zeros_like(novel)` xóa sạch mọi shaping cho relay 2-hop.
- **Nguyên nhân gốc (Root Cause):** Giữ nguyên trọng số Zhang cục bộ ($\omega_1=30, \omega_2=10$) làm reward chính quá lớn so với reward truyền thông về GCS (`2.0 * ΔU_gcs`), đồng thời tắt hoàn toàn `peer_novel` thay vì thay bằng bounded peer ΔU hoặc credit assignment qua mạng.
- **Tác động:** Tác nhân tối ưu hóa việc quét cục bộ (đạt ~`94%` tổng reward tối đa) và có thể ngừng phát DATA hoặc chọn IDLE để né chi phí năng lượng TX/ACK mà vẫn đạt return rất cao; đồng thời UAV ở xa không nhận được shaping khi gửi dữ liệu qua peer trung gian.

### [Y5-C05] Định dạng UQ8.8 `/256.0` thiếu `wp.exp(-eta * age)` trong `mission_v288` & `gcs_information_gain_v387`; `mac_delivery_v383` thổi phồng `256×` bộ đếm `max_gain` và nhầm đơn vị `gen` với giây
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** `X5-C06` / `X5-C07`
- **Nguồn phát hiện:** Agent A + Agent B (`Y5-A-04` phần 1 + `Y5-A-05` + `Y5-B-07`)
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:65-68`, `scripts/gpu/gcs_information_gain_v387.py:33-37`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:162, 172, 196-203`
- **Bằng chứng mã nguồn V387:**
  - `mission_v288.py:66-68` & `gcs_information_gain_v387.py:33-37`: `factor = 1.0 if raw_count != 0 else 1.0 / 256.0` chỉ chia `256.0` nhưng không nhân `wp.exp(-eta * age)` khi `static_raw_count == 0`.
  - `mac_delivery_v383.py:196-203`: `gain_pos = wp.max(0, int(np_v) - prev_pmax)` tính hiệu trực tiếp trên số nguyên UQ8.8 mà không chia `256.0`, thổi phồng `gcs_max_gain_v364` và `peer_max_gain_v364` lên **256×**.
  - `mac_delivery_v383.py:162, 172`: `wp.max(0.0, rx_now_s - float(gen))` trừ trực tiếp chỉ số bước `gen` khỏi thời gian giây `rx_now_s`.
- **Nguyên nhân gốc (Root Cause):** Chuyển đổi sang UQ8.8 fixed-point không đồng bộ giữa kernel cảm biến, kernel MAC delivery và hai kernel reward (`mission_v288`, `gcs_information_gain_v387`); đồng thời ngầm giả định `dt_s == 1.0`.
- **Tác động:** Reward/chỉ số `gcs_max_count_gain` bị phóng đại `256×` trên mọi đường dẫn không phải Neighbor82 khi `static_raw_count=0`, thông tin cũ không bị suy giảm AoI trong tính `u`, và tính `ledger_rx_age_s` sai lệch ngay khi `dt_s != 1.0`.

### [Y5-C06] `one_hop_metrics_v387.py` cộng dồn cả episode `cohort_invalid`, khóa vĩnh viễn `completed_pdr_percent`/`mean_e2e_delay_ms`, và `train_one_hop_power_v365.py:462` vẫn đọc state sau `auto_reset_gpu()`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** PARTIAL_FIX_V387
- **Mã V386 tương ứng:** `X5-C15`
- **Nguồn phát hiện:** Agent A + Agent B (`Y5-A-06` + `Y5-B-02`)
- **Vị trí (File:Line trong V387):** `scripts/gpu/one_hop_metrics_v387.py:35-55`, `scripts/gpu/train_one_hop_power_v365.py:387-390, 462-463`
- **Bằng chứng mã nguồn V387:**
  - `one_hop_metrics_v387.py:42-54`: vòng lặp vẫn cộng `delivered_to_gcs`, `generated_to_gcs`, `wire_bits`, `delivered_delay_ms_total` cho cả những episode có `cohort_invalid=True` (khi `cohort_invalid=True`, `x['mean_e2e_delay_ms']` là `None` nên dòng `:49` cộng `0.0` trong khi vẫn cộng `delivered_to_gcs`). Chỉ 1 episode `cohort_invalid` làm `r['invalid_episodes'] > 0`, khiến `mean_e2e_delay_ms` và `completed_pdr_percent` trả `None` vĩnh viễn cho toàn bộ lần chạy. Đồng thời `completed_pdr_percent` gộp cả `unmatured_episodes` vào mẫu số mà không tách PDR đã trưởng thành.
  - `train_one_hop_power_v365.py:462-463`: `result['neighbor82_gcs_metrics']` và `result['neighbor82_production_metrics']` vẫn gọi `read_neighbor82_*_v381(world.network)` sau `world.auto_reset_gpu()` (dòng `:390`).
- **Nguyên nhân gốc (Root Cause):** Bộ tích lũy `accumulate_neighbor82_completed_v387` không tách riêng episode hợp lệ/không hợp lệ và trưởng thành/chưa trưởng thành, còn `train_one_hop_power_v365.py` chưa thay thế 2 trường summary cuối run bằng dữ liệu đã tích lũy trước reset.
- **Tác động:** Tổng đếm gói/delay có thể lệch khi có cohort không hợp lệ, `completed_pdr_percent` bị thiên lệch giảm ở episode cắt ngắn (`unmatured`), và `neighbor82_gcs_metrics` / `neighbor82_production_metrics` trong JSON kết quả chỉ phản ánh phần dư sau lần reset cuối cùng.

### [Y5-C07] `train_joint_radio_v345.py` chưa được vá theo V386–V387 (thiếu `radio_idle_baseline_j`, dính count-farming, oscillation farming, pha loãng công suất)
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** LEGACY
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** `X5-C04` / `X5-C12`
- **Nguồn phát hiện:** Agent A + Agent B (`Y5-A-07` + `Y5-B-14`)
- **Vị trí (File:Line trong V387):** `scripts/gpu/train_joint_radio_v345.py:180-190, 212-215`
- **Bằng chứng mã nguồn V387:**
  - `train_joint_radio_v345.py:189-190`: `_reward_from_novel_gcs_evidence_v362(mission, novel, peer, radio_energy, tries, failed=...)` không truyền `radio_idle_baseline_j` (mặc định `0.0`).
  - `train_joint_radio_v345.py:180-181`: dùng trực tiếp `delta_gcs_max`, `delta_peer_max` (dính count-farming + 256× UQ8.8) và chạy `WarpParallelMissionV288` với `once_per_cell=0`.
- **Nguyên nhân gốc (Root Cause):** Các bản vá V386–V387 chỉ cập nhật cho `train_one_hop_power_v365.py`, bỏ sót hoàn toàn script huấn luyện `train_joint_radio_v345.py`.
- **Tác động:** Mọi thí nghiệm chạy qua `train_joint_radio_v345.py` vẫn chịu phạt IDLE vô ích (thúc đẩy UAV tự sát hoặc im lặng), dính đầy đủ các lỗ hổng reward hacking, và báo cáo sai công suất trung bình khi có UAV chết.

### [Y5-C08] `one_hop_episode_metrics_v383.py` dùng `gcs_tp`/`gcs_fp_ever` chốt cứng và `effective_runtime_manifest_v378.py` thiếu kiểm toán cờ V386/V387
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** PARTIAL_FIX_V387
- **Mã V386 tương ứng:** `X5-C14`
- **Nguồn phát hiện:** Agent A + Agent B (`Y5-A-08` + `Y5-B-09`)
- **Vị trí (File:Line trong V387):** `scripts/gpu/one_hop_episode_metrics_v383.py:26-31`, `scripts/gpu/effective_runtime_manifest_v378.py:34-40, 71-72`
- **Bằng chứng mã nguồn V387:**
  - `one_hop_episode_metrics_v383.py:26-30`: đọc `b['gcs_tp']` và `b['gcs_fp_ever']` (latched) thay vì `gcs_tp_active` / `gcs_fp`, và không tách `mission_return` khỏi shaping/năng lượng hay log AoI/coverage bản đồ.
  - `effective_runtime_manifest_v378.py:34-40, 71-72`: không ghi nhận/đối chiếu các cờ V386–V387 (`zhang_once_per_cell_v387`, `network_information_gain_reward_v387`, `idle_power_w`, `rx_power_w`), và dòng `:71-72` kiểm tra `ds_aoi_eta > 0` mà không kiểm tra `zhang_max_fusion_v364`.
- **Nguyên nhân gốc (Root Cause):** Các module telemetry V378/V383 không được cập nhật đồng bộ khi thêm các cơ chế reward và cờ cấu hình mới ở V386–V387.
- **Tác động:** Báo cáo episode không phản ánh được sự đảo ngược niềm tin (FP được đính chính về sau vẫn bị tính là FP vĩnh viễn), không tách bạch được đóng góp từng thành phần reward, và manifest cấu hình thiếu thông tin tái lập.

### [Y5-C09] Production Neighbor82 ép `ds_aoi_eta=0.0`, `mission_v79.py:146` hardcode `aoi_ewma=True`, và count-aging lệch khỏi Xue et al. (2026) Eq. (9)
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** RESEARCH_DESIGN
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** `X5-C08`
- **Nguồn phát hiện:** Agent A + Agent B (`Y5-A-09` + `Y5-B-08`)
- **Vị trí (File:Line trong V387):** `scripts/gpu/one_hop_world_v365.py` (ép `ds_aoi_eta=0.0` khi `zhang_max_fusion_v364=True`), `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:146`
- **Bằng chứng mã nguồn V387:**
  - `mission_v79.py:146`: `aoi_ewma=True, aoi_eta=params.ds_aoi_eta` được truyền cứng.
  - `one_hop_world_v365.py`: khi `zhang_max_fusion_v364=True`, tham số `ds_aoi_eta` bị ép về `0.0`, triệt tiêu suy giảm AoI theo thời gian; khi bật `ds_aoi_eta > 0`, cơ chế count-aging nhân $\exp(-\eta \cdot \text{age})$ lên số đếm thay vì suy giảm trực tiếp lên khối lượng niềm tin (belief mass) như Eq. (9) của Xue et al. (2026).
- **Nguyên nhân gốc (Root Cause):** Lựa chọn thiết kế hợp nhất MAX theo nguồn gốc của Zhang (2024) xung đột với cơ chế làm cũ theo AoI của Xue (2026), dẫn đến việc tắt hẳn `ds_aoi_eta` trong production Neighbor82.
- **Tác động:** Thông tin mục tiêu/môi trường cũ tại GCS không bao giờ bị làm mờ theo tuổi dữ liệu (AoI) trong cấu hình Neighbor82 chính thức.

### [Y5-C10] Lỗi chuẩn hóa quan sát `mission_v79_reset_obs.py`: `obs[11]` bão hòa ở `16.7%`, `obs[13]` chia cho `7.0` (`max=6/7`)
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** `X5-C09`
- **Nguồn phát hiện:** Agent A + Agent B (`Y5-A-10` + `Y5-B-11`)
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py:208-238`
- **Bằng chứng mã nguồn V387:**
  - `mission_v79_reset_obs.py:216`: `obs[e, u, 11] = wp.min(1.0, float(dirty_cnt) / float(NUM_CELLS))` — khi `dims.enable_data_mule != 0`, vòng lặp dòng `:209-215` đếm qua cả `N_UAV=6` nguồn (`2400` ô), nên `obs[11]` bão hòa tại `1.0` ngay khi `400/2400 = 16.7%` mục bẩn.
  - `mission_v79_reset_obs.py:232-238`: vòng lặp `:233-237` bỏ qua `peer == u` (tối đa `6` route hợp lệ), nhưng dòng `:238` chia `float(rcount) / 7.0`, khiến giá trị tối đa chỉ đạt `6/7 ≈ 0.857`.
- **Nguyên nhân gốc (Root Cause):** Mẫu số của `obs[11]` không nhân `N_UAV` khi `enable_data_mule != 0`, và mẫu số của `obs[13]` dùng `N_UAV + 1 = 7` thay vì `N_UAV = 6`.
- **Tác động:** Actor bị mất độ phân giải phân biệt mức độ đầy hàng đợi đồng bộ (`obs[11]`) khi bật data mule và nhận tín hiệu chuẩn hóa sai tỷ lệ ở `obs[13]`.

### [Y5-C11] Actor 88D/89D/90D chỉ quan sát 1 ô DS `50 m × 50 m` (`0.25%` bản đồ, `1/11` FoV)
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** RESEARCH_DESIGN
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** `X5-C10`
- **Nguồn phát hiện:** Agent A + Agent B (`Y5-A-11` + `Y5-B-19`)
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py:33-41`
- **Bằng chứng mã nguồn V387:**
  - `zhang_local_ds_v280.py:33-41`: chỉ lấy `cid = cy * 20 + cx` của duy nhất ô chứa tâm UAV và xuất `out[e, u, 0] = mass[0]` (`F`), `out[e, u, 1] = mass[2]` (`U`).
- **Nguyên nhân gốc (Root Cause):** Rút gọn bản đồ niềm tin không gian cục bộ (Zhang 2024 Eq. 26) xuống còn 2 vô hướng của đúng 1 ô dưới chân UAV để giữ kích thước vector quan sát nhỏ.
- **Tác động:** Actor không có thông tin gradient không gian về `10/11` ô còn lại trong FoV `R=100 m`, làm giảm khả năng dẫn đường chủ động tới các ô còn độ bất định cao hoặc có dấu hiệu mục tiêu.

### [Y5-C12] `metrics_v313.py` bỏ qua `control_lost > 0` trên Neighbor82, bỏ qua `v383_control_lost_total` qua các lần reset, và rò rỉ 5 khóa `all_at_stop_*` DSDV
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** `X5-C15`
- **Nguồn phát hiện:** Agent A + Agent B (`Y5-A-12` + `Y5-B-10`)
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:33-35, 74-77, 120-124`
- **Bằng chứng mã nguồn V387:**
  - `metrics_v313.py:76-77`: `if np.any(control_lost > 0) and net.routing_profile == 'dsdv': raise RuntimeError(...)` — không kiểm tra `neighbor82` và không kiểm tra `v383_control_lost_total` (tổng mất gói điều khiển tích lũy qua các lần reset).
  - `metrics_v313.py:33-35` vs `:120-124`: chỉ đổi tên các khóa `active_dsdv_*` sang `legacy_storage_*`, để lọt 5 khóa `all_at_stop_control_enqueued`, `all_at_stop_control_fifo_lost`, `all_at_stop_trigger_generated`, `all_at_stop_trigger_rx`, `all_at_stop_trigger_rebroadcast` mang ngữ nghĩa DSDV vào báo cáo Neighbor82.
- **Nguyên nhân gốc (Root Cause):** Kiểm tra tràn FIFO điều khiển chỉ áp dụng cho nhánh `dsdv` ở tick hiện tại và hàm đổi tên khóa ở `read_neighbor82_production_metrics_v381` chỉ lọc tiền tố `active_dsdv_`.
- **Tác động:** Mất gói HELLO ở các episode trước hoặc trên Neighbor82 không bị phát hiện/chặn, đồng thời schema JSON của Neighbor82 bị lẫn các trường thống kê DSDV gây hiểu nhầm.

### [Y5-C13] `ds_correlation_mitigation.py` tách rời khỏi Warp runtime; `sensor_revisit_cooldown_steps=0` mặc định gây nổ xác nhận giả ($m(F)=0.9600 \ge 0.95$ sau 2 hit)
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** RESEARCH_DESIGN
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** `X5-C11`
- **Nguồn phát hiện:** Agent A + Agent B (`Y5-A-13` + `Y5-B-12`)
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/belief/ds_correlation_mitigation.py:1-60`, `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:82`, `research/zhang_xue/src/zhang_xue/environment/configuration.py:85`
- **Bằng chứng mã nguồn V387:**
  - Kết quả grep trên toàn repo xác nhận `ds_correlation_mitigation.py` chỉ được import trong `scripts/maintenance/v122_scientific_calibration_suite.py`, không kết nối vào runtime Warp GPU hay CPU env chính.
  - `mission_v79.py:82` và `configuration.py:85`: `sensor_revisit_cooldown_steps: int = 0` mặc định.
- **Nguyên nhân gốc (Root Cause):** Mô-đun giảm thiểu tương quan thời gian AR(1)/cooldown chỉ dừng ở mức script hiệu chuẩn ngoại tuyến, trong khi runtime mặc định giả định các lần quét liên tiếp độc lập có điều kiện.
- **Tác động:** Chỉ cần 2 lần báo động giả (false positive) liên tiếp trên cùng 1 ô (ví dụ khi UAV bay chậm/hover), phép hợp nhất Dempster-Shafer đẩy $m(F)$ lên $0.9600 \ge 0.95$, gây xác nhận mục tiêu giả.

### [Y5-C14] `_extra_swept_penalty_v306` phạt va chạm quét $O(k^2)$ (`extra_pair += 2`) bất đối xứng với va chạm điểm cuối
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** `X5-C13`
- **Nguồn phát hiện:** Agent A + Agent B (`Y5-A-14` + `Y5-B-13`)
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:183-210`
- **Bằng chứng mã nguồn V387:**
  - `zhang_no_shield_v284.py:183-201`: trong vòng lặp cặp duy nhất `for j in range(i+1, 6)`, khi hai UAV cắt đường nhau mà khoảng cách cuối bước `>= safe_distance`, dòng `:201` thực hiện `extra_pair += 2`, tạo mức phạt tỷ lệ với số cặp $O(k^2)$ thay vì số UAV vi phạm $O(k)$ như nhánh kiểm tra điểm cuối.
- **Nguyên nhân gốc (Root Cause):** Tác giả nhân `2` cho mỗi cặp `(i, j)` để cộng cho cả hai UAV nhưng áp dụng trực tiếp vào biến đếm vi phạm theo thế giới (`violation_counts[e, 1]`), dẫn đến tăng bậc hai theo số UAV tham gia va chạm.
- **Tác động:** Phạt an toàn bị thổi phồng bất đối xứng khi có nhiều cặp UAV cắt quỹ đạo trong cùng bước, làm sai lệch tương quan phạt giữa va chạm điểm cuối và va chạm quét.

### [Y5-C15] Sai lệch công thức KPI phụ trợ trong `dual_fidelity_eval.py`, `source_workload_v330.py` và `v177_model_metrics.py`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** LOW
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** LEGACY
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** `X5-C16`
- **Nguồn phát hiện:** Agent A + Agent B (`Y5-A-15` + `Y5-B-15`)
- **Vị trí (File:Line trong V387):** `uav_network/experiments/dual_fidelity_eval.py:41, 75-78, 90, 94`, `research/zhang_xue/src/zhang_xue/gpu/source_workload_v330.py:125`, `scripts/gpu/v177_model_metrics.py:98`
- **Bằng chứng mã nguồn V387:**
  - `dual_fidelity_eval.py:77-78`: tính `p95_aoi` bằng trung bình trọng số các `p95_aoi_s` cấp episode (sai về mặt thống kê đối với phân vị) khi thiếu `aoi_samples_s`; dòng `:41` mặc định `censored_mean_aoi_s: float = 120.0`; dòng `:94` tính `e.targets_delivered >= e.total_targets` (thành công giả nếu `total_targets == 0`).
  - `source_workload_v330.py:125`: trả `0.` thay vì `None` khi `generated == 0`.
  - `v177_model_metrics.py:98`: hardcode `v <= 15` cho `local_targets_found`.
- **Nguyên nhân gốc (Root Cause):** Các script đánh giá phụ trợ cũ không xử lý chặt chẽ trường hợp biên (0 mục tiêu, 0 gói sinh ra, phân vị gộp) và hardcode số mục tiêu 15.
- **Tác động:** Chỉ ảnh hưởng đến các tiện ích đánh giá/thống kê phụ trợ cũ, không tác động tới vòng lặp huấn luyện Neighbor82 V387 chính.

### [Y5-C16] Lỗi tương đương CPU/GPU & legacy: oracle pin `observations.py:129`, CPU `delivery.py:100-105`, reset `prior_hello/data=0.1 W`, và `_obstacle3_v332` trả `(0,0,0)`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** LEGACY
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** `X5-C16` (phần mở rộng)
- **Nguồn phát hiện:** Agent A + Agent B (`Y5-A-16` + `Y5-B-16` + `Y5-B-17` + `Y5-B-18`)
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/environment/observations.py:129`, `research/zhang_xue/src/zhang_xue/communication/delivery.py:100-105`, `scripts/gpu/train_one_hop_power_v365.py:395-396`, `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:37-77`
- **Bằng chứng mã nguồn V387:**
  - `observations.py:129`: nhánh `compact_3` khi `compact3_decentralized_peer_select=False` kiểm tra oracle `self.battery_j[p_id] > 0.0` cho UAV khác.
  - `delivery.py:100-105`: nhánh CPU `aoi_ewma_end_to_end` ghi đè trực tiếp `ledger_pos/neg` khi `gen_ts > old_g` thay vì hợp nhất MAX/EWMA.
  - `train_one_hop_power_v365.py:395-396`: đặt lại `prior_hello` và `prior_data` về `POWER_REF` (`0.1 W`) sau reset, có thể vượt trần nếu `max_learned_power_w < 0.1 W`.
  - `zhang_obstacle3_v332.py:37-77`: `_obstacle3_v332` vẫn trả `(0, 0, 0)` trên các đường dẫn không phải Neighbor82 (trong khi Neighbor82 đã dùng `_obstacle3_v385`).
- **Nguyên nhân gốc (Root Cause):** Các nhánh CPU và các đường dẫn không phải Neighbor82 chưa được đồng bộ hóa hoàn toàn với các bản vá POMDP/V385/V387.
- **Tác động:** Gây sai lệch CPU/GPU parity trên các kịch bản cũ và làm sai giá trị quan sát `prior_hello`/`prior_data` ở bước đầu tiên nếu thí nghiệm đặt trần công suất dưới `100 mW`.

---

## PHẦN 2: CÁC LỖI DO TRỌNG TÀI XÁC MINH ĐỘC LẬP (`ARBITER_CONFIRMED`)

### [Y5-C17] `mean_active_power_v387` trả về `None` khi `active_samples == 0` gây crash `TypeError` ở downstream, và `active_uav_seconds` thiếu `* dt_s`
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** NEW_IN_V387
- **Mã V386 tương ứng:** Mới trong V387
- **Nguồn phát hiện:** Agent B (`Y5-B-03`)
- **Vị trí (File:Line trong V387):** `scripts/gpu/one_hop_metrics_v387.py:15-17`, `scripts/gpu/train_one_hop_power_v365.py:311, 449-450`, `scripts/gpu/compare_rf100_learner_v375.py:63-66`, `scripts/gpu/compare_neighbor82_power_v377.py:98-99, 140-141`
- **Bằng chứng mã nguồn V387:**
  - `one_hop_metrics_v387.py:17`: `return float(total / active_samples) if active_samples else None` — trả về `None` khi không có UAV nào còn sống/hoạt động.
  - `compare_rf100_learner_v375.py:63-66`: thực hiện trực tiếp `abs(r['mean_p_hello_w'] - CAP)` và `abs(r['mean_p_data_w'] - CAP)` mà không kiểm tra `None` -> phát sinh `TypeError: unsupported operand type(s) for -: 'NoneType' and 'float'`.
  - `compare_neighbor82_power_v377.py:98-99, 140-141`: thực hiện `sum(x['mean_p_hello_w'] for x in subset) / len(subset)` và `round(x['mean_p_hello_w'], 5)` không kiểm tra `None`.
  - `train_one_hop_power_v365.py:311`: `sum_fields['active_uav_seconds'] += int((battery_pre > 0).sum())` thiếu nhân `* float(world.params.dt_s)`.
- **Nguyên nhân gốc (Root Cause):** V387 đổi kiểu trả về của `mean_p_hello_w` / `mean_p_data_w` thành `float | None` nhưng không cập nhật các script so sánh/kiểm định downstream để xử lý `None`; đồng thời tích lũy `active_uav_seconds` theo số bước đếm thay vì nhân bước thời gian `dt_s`.
- **Tác động:** Mọi lần chạy benchmark/pilot có trường hợp tất cả UAV cạn pin (hoặc khi `dt_s != 1.0` đối với `active_uav_seconds`) sẽ làm script đánh giá bị sập `TypeError` hoặc sai đơn vị giây.

---

## DANH SÁCH BÁC BỎ (ARBITER_REJECTED / FALSE POSITIVES)

Không có mục nào bị bác bỏ (`0` false positives). Tất cả 16 phát hiện của Agent A (`Y5-A-01`..`Y5-A-16`) và 19 phát hiện của Agent B (`Y5-B-01`..`Y5-B-19`) đều đã được Trọng tài đối chiếu trực tiếp trên mã nguồn V387 và xác nhận tồn tại thực tế (gộp thành 16 lỗi đồng thuận `Y5-C01`..`Y5-C16` và 1 lỗi xác minh đơn lẻ `Y5-C17`), đồng thời cả hai Agent đều đã loại trừ chính xác 6 hạng mục đã được V387 vá kín ở phần mở đầu.
