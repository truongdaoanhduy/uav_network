# BÁO CÁO TRỌNG TÀI ĐỘC LẬP (3RD-AGENT ARBITER) — V386 DOMAIN X2

**Phân hệ:** Active Neighbor82 Pipeline, World Wrappers, Hybrid MATD3/MASAC, Replay Buffers, Masked Adam, Precision/Optimization & Checkpointing  
**Nguồn mã nguồn V386 (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v386/V386_FULL_SOURCE_99_ISSUE_CPU_EVIDENCE_20261210/SOURCE`  
**Báo cáo đầu vào:** `domainX2_agentA.md` (20 mục: `X2-A-01`..`X2-A-20`) và `domainX2_agentB.md` (17 mục: `X2-B-01`..`X2-B-17`).  
**Xác minh SHA-256 V385 → V386:** Trong 26 tệp liên quan Domain X2, chỉ **1 tệp mới** (`scripts/gpu/one_hop_energy_ledger_v386.py`) và **2 tệp sửa đổi** (`scripts/gpu/train_one_hop_power_v365.py`, `scripts/gpu/one_hop_episode_metrics_v383.py`); **23 tệp còn lại giữ nguyên từng byte** so với V385.

## BẢNG TỔNG HỢP KẾT QUẢ TRỌNG TÀI

| Hạng mục | Số lượng | Chi tiết |
| :--- | :---: | :--- |
| Tổng phát hiện Agent A | **20** | `X2-A-01` .. `X2-A-20` |
| Tổng phát hiện Agent B | **17** | `X2-B-01` .. `X2-B-17` |
| Đồng thuận 2 Agent (`CONSENSUS_ACCEPTED`) | **11** | `X2-C01`, `X2-C02`, `X2-C06`, `X2-C07`, `X2-C08`, `X2-C09`, `X2-C10`, `X2-C15`, `X2-C16`, `X2-C25`, `X2-C26` |
| Đơn lẻ được Trọng tài xác nhận (`ARBITER_CONFIRMED`) | **16** | `X2-C03`..`X2-C05`, `X2-C11`..`X2-C14`, `X2-C17`..`X2-C24`, `X2-C27` |
| **Tổng vấn đề duy nhất được chấp nhận** | **27** | **24 `CODE_BUG` \| 3 `RESEARCH_DESIGN`** |
| Phân bổ Mức độ nghiêm trọng | **27** | **1 CRITICAL \| 11 HIGH \| 10 MEDIUM \| 5 LOW** |
| Phân bổ Khả năng chạm tới (`Reachability`) | **27** | **14 `ACTIVE_NEIGHBOR82` \| 10 `SHARED_CORE` \| 3 `LEGACY`** |
| Phân bổ Trạng thái V386 | **27** | **2 `NEW_IN_V386` \| 1 `REGRESSION_V386` \| 2 `PARTIAL_FIX_V386` \| 22 `UNFIXED_IN_V386`** |
| Bác bỏ (`ARBITER_REJECTED` — Partial FP) | **3** | `X2-R01` (`W2/X2` `neighbor82_production_metrics`), `X2-R02` (`precision.py` `applied += 1`), `X2-R03` (`canonical_continuous.py` alive mask) |

---

## PHẦN 1: DANH SÁCH VẤN ĐỀ ĐƯỢC CHẤP NHẬN (`X2-C01` .. `X2-C27`)

### [X2-C01] `decompose_step_energy_v386` kẹp `prop` sớm làm vô hiệu kiểm tra `propulsion_j < -1e-3`, phá vỡ bảo toàn năng lượng và làm rớt `tx_funded` khi `tx_nom == 0`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** NEW_IN_V386
- **Mã V385 tương ứng:** NEW
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `scripts/gpu/one_hop_energy_ledger_v386.py:37-53`, `scripts/gpu/train_one_hop_power_v365.py:282-305`
- **Bằng chứng mã nguồn V386:** `one_hop_energy_ledger_v386.py:37-50` tính `tx_scale = np.divide(tx_funded, np.maximum(tx_nom, 1e-30), out=np.zeros_like(tx_nom), where=tx_nom>0)`, kiểm tra `prop < -2e-3` rồi trả về `flight_j=float(np.maximum(0., prop).sum())`; ngay sau đó `train_one_hop_power_v365.py:292` kiểm tra `if not np.isfinite(propulsion_j) or propulsion_j < -1e-3:` và dòng `305` cộng `sum_fields['energy_total_consumed_j'] += drain - retired_j`.
- **Nguyên nhân gốc (Root Cause):** (1) Kẹp từng UAV bằng `np.maximum(0., prop)` trước khi cộng tổng đảm bảo `propulsion_j >= 0.0` luôn đúng, khiến điều kiện kiểm tra `propulsion_j < -1e-3` ở dòng 292 thành dead code và tạo sai lệch tích lũy giữa `energy_flight_j + funded_radio_j` so với `energy_total_consumed_j = drain - retired_j` khi `prop_i ∈ [-2e-3, 0)`. (2) Khi `tx_nom == 0` nhưng `tx_funded ∈ (0, 1e-4]`, `tx_scale` bị gán `0` làm toàn bộ phần `tx_funded` biến mất khỏi `hello_j + data_j + ack_j`.
- **Tác động:** Với 6 UAV có `prop_i = -1.5e-3 J` (qua ngưỡng `-2e-3`), tổng sai số `-9.0 mJ/step/world` (gấp `9×` ngưỡng `-1e-3`) không bị bắt lỗi và gây sai lệch `+9.0 J` sau 1000 bước trong đồng nhất thức bảo toàn năng lượng sổ cái.

### [X2-C02] Hardcode hệ số PA `5.` (`η_PA = 20%`) cho ACK trong `one_hop_energy_ledger_v386.py` và giữ import chết trong `train_one_hop_power_v365.py`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** NEW_IN_V386
- **Mã V385 tương ứng:** NEW
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `scripts/gpu/one_hop_energy_ledger_v386.py:22-26`, `scripts/gpu/train_one_hop_power_v365.py:24`
- **Bằng chứng mã nguồn V386:** `one_hop_energy_ledger_v386.py:26` viết `a=np.maximum(0.,ack_us*1e-6*(base_pa+5.*(ack_power_w-base_rf)))`; `train_one_hop_power_v365.py:24` nhập `_frame_radio_energy_j_per_world` và `_sample` từ `train_joint_radio_v345.py` nhưng không còn gọi trong file.
- **Nguyên nhân gốc (Root Cause):** Gán cứng hằng số `5.` (`1 / 0.2`) thay vì đọc tham số hiệu suất PA từ `world.params` tạo liên kết ngầm dễ vỡ nếu mô hình PA thay đổi; hai import cũ không được dọn sạch sau khi refactor sang `one_hop_energy_ledger_v386.py`.
- **Tác động:** Bất kỳ thí nghiệm nào thay đổi hiệu suất PA khác `20%` sẽ làm `ack_j` lệch với năng lượng pin thực tế, gây sai tỷ trọng `hh/dd/aa` hoặc kích hoạt ngoại lệ `V386 radio TX ledger does not balance`.

### [X2-C03] Lỗi thứ tự đánh giá RHS-trước-LHS ở `state.setdefault('counts', {})[key] = state['counts'].get(key, 0) + 1` gây crash `KeyError: 'counts'` trên `episode_state` legacy
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** REGRESSION_V386
- **Mã V385 tương ứng:** W2-C01
- **Nguồn phát hiện:** Agent B
- **Vị trí (File:Line trong V386):** `scripts/gpu/one_hop_episode_metrics_v383.py:6, 26-29, 40`
- **Bằng chứng mã nguồn V386:** Dòng 29 viết `state.setdefault('counts',{})[key]=state['counts'].get(key,0)+1` và dòng 40 viết `state.get('counts',{}).get(key,n)`.
- **Nguyên nhân gốc (Root Cause):** Trong Python, vế phải (`state['counts'].get(key, 0) + 1`) được đánh giá **trước** vế trái (`state.setdefault('counts', {})[key]`). Do đó nhánh phòng vệ tương thích ngược cho `episode_state` thiếu khóa `'counts'` sẽ lập tức ném `KeyError: 'counts'`. Hơn nữa, nếu một migration pre-seed `state['counts'] = {}` khi `episodes = N > 0` và `totals` đã có sẵn dữ liệu, `counts[key]` sẽ bắt đầu từ `1` thay vì `N + 1`.
- **Tác động:** Crash ngay khi resume/tương tác với `episode_state` không có khóa `'counts'`, hoặc thổi phồng giá trị trung bình lên `(N + 1)×` (ví dụ `11×` khi `N = 10`) nếu pre-seed `counts = {}`.

### [X2-C04] `one_hop_episode_metrics_v383.py` vẫn gây trôi lược đồ JSON (`mean_target_coverage` biến mất khi mọi episode có `targets == 0`)
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** PARTIAL_FIX_V386
- **Mã V385 tương ứng:** W2-C01
- **Nguồn phát hiện:** Agent A
- **Vị trí (File:Line trong V386):** `scripts/gpu/one_hop_episode_metrics_v383.py:24-29, 37-42`
- **Bằng chứng mã nguồn V386:** Dòng 25 chỉ thêm vào `state['totals']` khi `if record[key] is not None:`, còn `episode_summary()` ở dòng 40 chỉ duyệt `for key, total in state['totals'].items()`.
- **Nguyên nhân gốc (Root Cause):** V386 đã sửa mẫu số bằng `counts[key]` cho trường hợp hỗn hợp, nhưng không duyệt qua danh sách 5 khóa chuẩn cố định. Khi mọi episode có `targets == 0`, `'target_coverage'` không bao giờ được ghi vào `state['totals']`.
- **Tác động:** Khóa `'mean_target_coverage'` biến mất hoàn toàn khỏi JSON đầu ra thay vì có giá trị `None`, gây lỗi `KeyError` ở các script tổng hợp kết quả hạ nguồn.

### [X2-C05] `funded_idle_baseline_v386` trừ `tx_us` phạt toàn bộ công suất TX DC thay vì chi phí biên (và schema cho phép `idle_power_w <= 10 W > P_TX_DC`)
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** RESEARCH_DESIGN
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** PARTIAL_FIX_V386
- **Mã V385 tương ứng:** W2-C03
- **Nguồn phát hiện:** Agent A
- **Vị trí (File:Line trong V386):** `scripts/gpu/one_hop_energy_ledger_v386.py:56-67`, `scripts/gpu/v380_neighbor82_schema.py:93`
- **Bằng chứng mã nguồn V386:** `one_hop_energy_ledger_v386.py:64-65` tính `idle_exposure=float(idle_w)*torch.clamp(float(world.params.dt_s)-tx_us*1e-6,min=0.)` và `exempt=torch.where(funded,torch.minimum(listen,idle_exposure),torch.zeros_like(listen))`; `v380_neighbor82_schema.py:93` cho phép `('idle_power_w', 0, 10)` không ràng buộc với `pa_dc_w`.
- **Nguyên nhân gốc (Root Cause):** V386 đã vá thành công lỗi bù chéo giữa các UAV (`cross-agent masking`). Tuy nhiên việc trừ `tx_us` trong `idle_exposure` khiến phần phạt `radio - exempt` bằng toàn bộ công suất phát `P_TX_DC * t_tx` thay vì chi phí biên `(P_TX_DC - idle_w) * t_tx` so với trạng thái đứng im nghe idle — đây là lựa chọn mô hình hóa hàm thưởng (`RESEARCH_DESIGN`). Đồng thời, biên schema `idle_power_w <= 10 W` cho phép cấu hình `idle_w > P_TX_DC` làm đảo dấu chi phí biên.
- **Tác động:** Với `dt = 1.0 s`, `t_tx = 0.05 s`, `P_TX_DC = 0.50 W`, `idle_w = 0.05 W`, mức phạt nặng hơn chi phí biên `+11.1%` (`0.025 J` vs `0.0225 J`); nếu cấu hình `idle_w = 1.0 W > P_TX_DC`, hàm thưởng phạt dương dù phát sóng thực tế tiết kiệm pin hơn nghe idle.

### [X2-C06] `read_neighbor82_gcs_metrics_v381` đọc sau `world.auto_reset_gpu()` làm mất sạch bộ đếm per-episode cuối kỳ
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W2-C02
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `scripts/gpu/train_one_hop_power_v365.py:376-381, 446-450`, `research/zhang_xue/src/zhang_xue/gpu/metrics_v312.py:22-73`
- **Bằng chứng mã nguồn V386:** `train_one_hop_power_v365.py:376-377` gọi `world.auto_reset_gpu()` ngay trong vòng lặp khi `done.any()`, rồi đến dòng `449` (sau khi kết thúc vòng `for`) mới gọi `read_neighbor82_gcs_metrics_v381(world.network)`, vốn chỉ đọc thanh ghi per-episode (`pdr_gcs_offered`, `pdr_gcs_received`, `stats_gcs_delivery_delay_us_v312`) trong `metrics_v312.py:35-48`.
- **Nguyên nhân gốc (Root Cause):** Các bộ đếm per-episode của world vừa terminal ở bước cuối `end_step - 1` đã bị `world.auto_reset_gpu()` xóa về `0` trước khi `read_neighbor82_gcs_metrics_v381` kịp đọc. *(Lưu ý: `neighbor82_production_metrics` ở dòng 450 đọc bộ đếm tích lũy `v313_*` nên không bị xóa — xem `X2-R01`.)*
- **Tác động:** Khi bài chạy dừng đúng bội số độ dài episode, `result['neighbor82_gcs_metrics']['rows']` báo `generated_to_gcs = 0`, `delivered_to_gcs = 0`, `pdr_percent_at_cutoff = None`, làm mất toàn bộ số liệu kiểm toán GCS per-world.

### [X2-C07] Pha loãng `mean_p_hello_w`/`mean_p_data_w` bởi UAV chết, quên nhân `dt_s` trong `active_uav_seconds`, và trễ 1 bước `prior_hello`/`prior_data`/`next_obs`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W2-C04
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `scripts/gpu/train_one_hop_power_v365.py:261-270, 307-308, 382-383, 436-437`
- **Bằng chứng mã nguồn V386:** Dòng `263-270` gán `P_MIN = 0.025 W` cho UAV chết rồi cộng toàn bộ vào `power_hello_sum`/`power_data_sum` và chia cho `envs * 6 * end_step` (dòng `436-437`); dòng `307` viết `sum_fields['active_uav_seconds'] += int((battery_pre > 0).sum())` không nhân `world.params.dt_s`; dòng `308` và `382-383` dùng `h, d` (tính theo `active` đầu bước) cho `next_obs` và `prior_hello`/`prior_data`.
- **Nguyên nhân gốc (Root Cause):** (1) Không lọc theo mask `active` khi tính trung bình công suất; (2) hardcode ngầm `dt_s == 1.0` cho `active_uav_seconds`; (3) không cập nhật `h, d` về `P_MIN` theo `battery_post > 0` khi UAV chết giữa bước `t`.
- **Tác động:** `mean_p_hello_w`/`mean_p_data_w` bị kéo giảm `-25%` đến `-62.5%` khi 2–5/6 UAV chết; `active_uav_seconds` sai đúng hệ số `1 / dt_s` khi `dt_s != 1.0`; `next_obs` chứa trạng thái `alive=0` nhưng `prior_power` vẫn giữ công suất phát bước trước.

### [X2-C08] `_normalize_prior_power_v385` lệch miền chuẩn hóa obs/action và reset `POWER_REF = 0.1 W` gây bão hòa aliasing `+1.0` khi `max_learned_power_w < 0.1 W`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W2-C10
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `scripts/gpu/train_joint_radio_v345.py:30-45`, `scripts/gpu/train_one_hop_power_v365.py:38, 72, 151-152, 204, 382-383`
- **Bằng chứng mã nguồn V386:** `train_one_hop_power_v365.py:72` cho phép `max_learned_power_w ∈ (0.025, 0.5]`, nhưng dòng `38, 151-152, 382-383` luôn đặt `prior_hello = prior_data = POWER_REF = 0.1` khi khởi tạo/reset. Trong `train_joint_radio_v345.py:38-40`, `_normalize_prior_power_v385` chuẩn hóa theo `[0.025, max_learned_power_w]` và `clamp(-1., 1.)`, trong khi `executed[..., 2:4]` lưu trong replay vẫn chuẩn hóa theo `[0.025, 0.5]`.
- **Nguyên nhân gốc (Root Cause):** Không đồng bộ miền chuẩn hóa giữa observation (`max_learned_power_w`) và action thực thi (`0.5 W`), đồng thời không kẹp `POWER_REF` theo `min(POWER_REF, max_learned_power_w)`.
- **Tác động:** Khi `max_learned_power_w = 0.05 W` hoặc `0.075 W`, giá trị khởi tạo/reset `0.1 W` bị kẹp thành `+1.0` (trùng hoàn toàn với mức công suất trần), đồng thời cùng một mức công suất thực tế có hai tọa độ chuẩn hóa khác nhau giữa observation và critic input.

### [X2-C09] Warmup chiếu hình vuông lên đĩa đơn vị dồn `21.46%` mẫu lên biên `||xy|| == 1` (kèm gọi thừa `model.act()` và dead code gán `0.0`)
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** RESEARCH_DESIGN
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W2-C11
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `scripts/gpu/train_one_hop_power_v365.py:218-246`, `uav_network/algorithms/baselines/hybrid_matd3_v344.py:110-120, 228-231`
- **Bằng chứng mã nguồn V386:** Dòng `218` luôn gọi `model.act(obs, epsilon=1. if in_warmup else epsilon)` rồi dòng `224-230` vứt bỏ `act` để thay bằng `torch.rand(...)*2-1` chiếu qua `_project_executed_xy`; dòng `231, 237, 241` nhân `0.` cho UAV chết rồi dòng `246` ghi đè lại bằng `_mask_inactive_cont` (`-1.0`).
- **Nguyên nhân gốc (Root Cause):** Lấy mẫu đều trên hình vuông `[-1, 1]^2` rồi chiếu lên đĩa đơn vị nén 4 góc hình vuông (diện tích `4 - π`) lên đúng đường tròn biên `||xy|| = 1`. Phần gọi thừa `model.act()` và gán `0.0` trước dòng 246 là chi phí dư/dead code kỹ thuật nhỏ đi kèm.
- **Tác động:** Chính xác `1 - π/4 ≈ 21.46%` mẫu di chuyển warmup tập trung ở tốc độ tối đa trên biên đĩa; mỗi bước warmup chạy thêm 1 lượt forward mạng actor không cần thiết và tiêu thụ trạng thái RNG.

### [X2-C10] Lỗi khôi phục checkpoint `one_hop_checkpoint_v383.py`: `set_rng_state_all()` crash khi khác số GPU, `uint32` NumPy không an toàn, thiếu `isfinite` và thiếu `random.seed(seed)`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W2-C05
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `scripts/gpu/one_hop_checkpoint_v383.py:21-24, 37-42, 47-58, 66-87`, `scripts/gpu/train_one_hop_power_v365.py:132-133, 187-198`
- **Bằng chứng mã nguồn V386:** `one_hop_checkpoint_v383.py:23` gọi `torch.from_numpy(value.copy())` trên `np.random.get_state()` (`uint32`); dòng `58, 86` dùng `get_rng_state_all()`/`set_rng_state_all()`; dòng `71` kiểm tra cứng `arrays.keys() != saved['world'].keys()`; không có kiểm tra `torch.isfinite` trên weights; `train_one_hop_power_v365.py:132` chỉ gọi `torch.manual_seed(seed); np.random.seed(seed)` mà thiếu `random.seed(seed)`.
- **Nguyên nhân gốc (Root Cause):** Lưu trạng thái toàn bộ thiết bị CUDA thay vì thiết bị hiện tại, không kiểm tra hữu hạn trước khi ghi đè checkpoint, phụ thuộc vào hỗ trợ `uint32` của PyTorch và cấu trúc khóa Warp nhạy cảm với cấp phát lười.
- **Tác động:** Crash ngay lập tức khi resume checkpoint giữa máy 2×GPU và 1×GPU (hoặc PyTorch không hỗ trợ `uint32`), mất khả năng tái lập Python `random` từ đầu run, và có nguy cơ ghi đè checkpoint tốt bằng trọng số `NaN`/`Inf`.

### [X2-C11] `one_hop_cli_v383.py` cấm `--replay-capacity` đi kèm `--config` và `train_one_hop_power_v365.py` cấp phát trước ~2.31 GB trước khi kiểm tra `start_step >= end_step`
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W2-C12
- **Nguồn phát hiện:** Agent A
- **Vị trí (File:Line trong V386):** `scripts/gpu/one_hop_cli_v383.py:125-144`, `scripts/gpu/train_one_hop_power_v365.py:54, 153, 199-200`
- **Bằng chứng mã nguồn V386:** `one_hop_cli_v383.py:129` khai báo `operational={'help','config','output','learner_device','checkpoint_path','resume','checkpoint_interval','stop_after_steps'}` (thiếu `'replay_capacity'`); `train_one_hop_power_v365.py:153` cấp phát `JointTensorReplayV383(replay_capacity, actor_obs_dim)` trước khi kiểm tra `if start_step >= end_step:` ở dòng `200`.
- **Nguyên nhân gốc (Root Cause):** Không xếp `replay_capacity` vào cờ vận hành bộ nhớ và đặt bước cấp phát RAM lớn trước kiểm tra tính hợp lệ của `start_step`/`end_step`.
- **Tác động:** Không thể giảm dung lượng replay qua CLI khi chạy `--config` trên máy ít RAM, và vẫn cấp phát hàng GB bộ nhớ ngay cả khi lệnh resume bị từ chối ngay sau đó.

### [X2-C12] `HybridMATD3V344` không điều chuẩn discrete logits (triệt tiêu gradient Gumbel-Softmax) và vẫn Polyak-update target + báo `actor_loss=0.0` khi `optimized_actors == 0`
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W2-C19
- **Nguồn phát hiện:** Agent B
- **Vị trí (File:Line trong V386):** `uav_network/algorithms/baselines/hybrid_matd3_v344.py:280-335`
- **Bằng chứng mã nguồn V386:** Dòng `298` chỉ tính `reg` trên `raw[:, :self.actor_policy_cont_dim]` (bỏ qua phần discrete logits ở `raw[:, self.actor_policy_cont_dim:]`); khi `optimized_actors == 0`, dòng `312` đặt `result['actor_loss'] = 0.0` (thay vì `None`) và dòng `330-334` vẫn chạy `q.lerp_(p, self.tau)` cho `target_actors`.
- **Nguyên nhân gốc (Root Cause):** Thiếu hạng tử điều chuẩn cho discrete logits và thiếu điều kiện `if optimized_actors > 0:` bọc quanh báo cáo `actor_loss` và cập nhật `target_actors`.
- **Tác động:** Logits rời rạc dễ phình to làm bão hòa softmax và triệt tiêu đạo hàm ST-Gumbel-Softmax (đóng băng sớm chính sách định tuyến); trong batch không có UAV sống, mạng target vẫn bị kéo trôi và log sai `actor_loss = 0.0`.

### [X2-C13] `HybridMATD3V344` dùng 6 cặp centralized critics dư thừa cho cùng scalar team reward và giữ cố định `epsilon=0.3` không suy giảm
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** RESEARCH_DESIGN
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W2-C19
- **Nguồn phát hiện:** Agent B
- **Vị trí (File:Line trong V386):** `uav_network/algorithms/baselines/hybrid_matd3_v344.py:45-64, 150`, `scripts/gpu/train_one_hop_power_v365.py:46, 218`
- **Bằng chứng mã nguồn V386:** `HybridMATD3V344` khởi tạo `critic1`/`critic2` gồm 6 mạng độc lập nhận cùng joint `(o, a)` và cùng scalar team reward `r`; `train_one_hop_power_v365.py:46, 218` truyền cố định `epsilon=0.3` suốt toàn bộ bước huấn luyện sau warmup.
- **Nguyên nhân gốc (Root Cause):** Lựa chọn kiến trúc bảo toàn thiết kế MATD3 tổng quát (mỗi agent 1 cặp critic) và khám phá `epsilon`-greedy cố định thay vì dùng chung 1 cặp centralized critic cho bài toán team-reward và lịch giảm `epsilon` (annealing).
- **Tác động:** Tốn `6×` chi phí tính toán/bộ nhớ cho critic và duy trì 30% hành động định tuyến ngẫu nhiên ở cuối pha huấn luyện, làm chậm hội tụ (cần nghiên cứu viên quyết định giữ để công bằng với baseline hay chạy ablation).

### [X2-C14] Lệch biên TTL `328–350 µs` giữa `hello_rx_at_us` và `route_expiry` trong `one_hop_world_v365.py`
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W2-C20
- **Nguồn phát hiện:** Agent B
- **Vị trí (File:Line trong V386):** `scripts/gpu/one_hop_world_v365.py:50-59`
- **Bằng chứng mã nguồn V386:** `_one_hop_allowed_v365` kiểm tra tính hợp lệ tuyến bằng `hello_rx_at_us` (mốc bắt đầu truyền TX của gói HELLO) thay vì đồng bộ với `route_expiry` (mốc kết thúc TX + TTL) trong lõi mô phỏng mạng Warp.
- **Nguyên nhân gốc (Root Cause):** Hai thành phần dùng hai mốc thời gian lệch nhau đúng bằng airtime của gói HELLO (`328–350 µs` với khung 82B/110B).
- **Tác động:** Trong cửa sổ `~0.35 ms` quanh biên TTL, action mask trong wrapper và bảng định tuyến trong Warp bất đồng trạng thái hợp lệ của láng giềng.

### [X2-C15] `MASAC` không mask UAV chết trong `_sample()`, `actor_loss`, `hd`/`td` và không kẹp biên `log_alpha_continuous`/`log_alpha_discrete`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** CRITICAL
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W2-C06
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `uav_network/algorithms/masac/learner.py:54-55, 91-109, 281-298, 378-396, 411-434`
- **Bằng chứng mã nguồn V386:** `log_alpha_continuous` và `log_alpha_discrete` (dòng `54-55`) không có `clamp_` sau bước optimizer; `_sample()` (`91-109`) không mask `probs`/`logs` theo `obs[:, 9] > 0.5`; `update_actor()` (`378-434`) tính trung bình `loss`, `entropies_c`, `entropies_d`, `targets_c`, `targets_d` trên toàn bộ `B` hàng kể cả UAV đã chết.
- **Nguyên nhân gốc (Root Cause):** Thiếu `active_mask` trong luồng lấy mẫu/tính entropy/tính loss và thiếu giới hạn biên cho `log_alpha` như đã áp dụng trong `VanillaMASAC`.
- **Tác động:** UAV chết bơm nhiễu entropy `0` làm lệch (thậm chí đảo dấu) gradient `alpha_d` khi `mask_aware=False` và làm nhiễu gradient `shared_actor`; đồng thời `exp(log_alpha)` có nguy cơ tràn `Inf`/`NaN` dưới FP16/FP32.

### [X2-C16] `RolloutBatchNorm1d` cập nhật EMA nhiều lần (`2×–7×`) mỗi bước `update_actor` và Polyak `lerp_` lên `running_mean`/`running_var` gây trễ EMA 2 tầng (`15.86×`)
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W2-C07
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `uav_network/algorithms/matd3/learner.py:337-350, 428-448`, `uav_network/algorithms/core/models.py:14-27`
- **Bằng chứng mã nguồn V386:** `models.py:22-27` chỉ đóng băng BN khi `not torch.is_grad_enabled()`; `matd3/learner.py:337-350` gọi lặp `actor(obs)`, `output_regularization(obs)` và `pre_tanh_penalty(obs)` trong khi grad đang bật (cập nhật BN `2×–3×`, hoặc `7×` với shared actor); dòng `438, 448` chạy `target_buffer.lerp_(source_buffer, self.config.matd3.tau)` trên `running_mean`/`running_var`.
- **Nguyên nhân gốc (Root Cause):** Không tách một lần forward duy nhất cho encoder trong `update_actor` và áp dụng Polyak EMA chồng lên thống kê EMA vốn có của BatchNorm.
- **Tác động:** Momentum BN hiệu dụng nhảy từ `0.1` lên `0.190–0.271` (hoặc cao hơn với shared actor), và `running_var` của mạng target bị trễ `~15.86×` ở bước 200 khi bật `batch_norm`, gây lệch phân phối bootstrap Q-target.

### [X2-C17] Rò rỉ gradient UAV chết trong `MATD3` và `canonical_continuous()` vẫn ánh xạ kênh công suất RF về `0.0` (`262.5 mW`)
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W2-C21
- **Nguồn phát hiện:** Agent B
- **Vị trí (File:Line trong V386):** `uav_network/algorithms/matd3/learner.py:109-143, 155-201, 373-378`, `uav_network/algorithms/core/action_utils.py:20-26`
- **Bằng chứng mã nguồn V386:** `action_utils.py:25-26` nhân `continuous[..., -1:] * (active * (destination != 0) * learn_power)[..., None]`, ép kênh công suất RF về `0.0`; `matd3/learner.py:373-378` lấy `.mean()` trực tiếp trên `q1`, `reg`, `pre_tanh_pen` mà không mask theo trạng thái sống.
- **Nguyên nhân gốc (Root Cause):** Trong miền chuẩn hóa `[-1, 1] -> [0.025, 0.5] W`, nhân với `0` tạo ra điểm giữa `0.2625 W` (`262.5 mW`) thay vì công suất tối thiểu `-1.0` (`25 mW`), đồng thời `MATD3` cốt lõi chưa loại mẫu UAV chết khỏi `actor_loss`.
- **Tác động:** Mọi đường chạy dùng `MATD3` lõi với `continuous_dim >= 3` mã hóa sai công suất UAV chết/im lặng (`+237.5 mW`) và để UAV chết sinh gradient giả lên trọng số actor.

### [X2-C18] `MaskedAdamV383` lập chỉ mục `self.masks` theo `id(p)`, không xóa mask sau `step()`, và không lưu mask trong `state_dict()`
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W2-C13
- **Nguồn phát hiện:** Agent A
- **Vị trí (File:Line trong V386):** `uav_network/algorithms/core/masked_adam_v383.py:10-49`
- **Bằng chứng mã nguồn V386:** Dòng `12-29` lưu `self.masks = {id(p): ...}`, đọc `self.masks.get(id(p), torch.ones_like(p, dtype=torch.bool))` trong `step()`, không xóa `self.masks` sau `step()` và không tuần tự hóa trong `state_dict()`.
- **Nguyên nhân gốc (Root Cause):** Thiết kế mask theo địa chỉ bộ nhớ `id(p)` dạng trạng thái lưu trữ ẩn (stateful side-effect) thay vì truyền trực tiếp vào `step(masks=...)`.
- **Tác động:** Nếu caller quên gọi `set_masks()` ở một nhánh hoặc sau khi resume/di chuyển tensor, mask cũ sẽ dính sang bước sau (đóng băng nhầm agent sống) hoặc rơi về toàn `True` (phá vỡ đóng băng).

### [X2-C19] FP16 AMP overflow skip không báo hiệu lại learner → vẫn tăng `updates`/`actor_updates`, chạy `update_targets()` & `alpha_step`, báo sai `critic_gradient_clipped=1.0`
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W2-C22
- **Nguồn phát hiện:** Agent B
- **Vị trí (File:Line trong V386):** `uav_network/algorithms/core/precision.py:138-160`, `uav_network/algorithms/matd3/learner.py:280-296, 408, 452-457`, `uav_network/algorithms/masac/learner.py:317-330, 418-434, 457-461`
- **Bằng chứng mã nguồn V386:** `precision.py:138-160` chỉ trả về danh sách `norms` (chứa `inf`/`nan` khi skip) mà không trả cờ `applied: bool`; `MATD3`/`MASAC` tiếp tục tăng `updates`/`actor_updates`, gọi `update_targets()`, chạy `alpha_step` và đánh giá `float(critic_grad > grad_clip_norm)` thành `1.0` (vì `inf > 10.0`).
- **Nguyên nhân gốc (Root Cause):** Thiếu hợp đồng trả về trạng thái `stepped/applied` giữa `PrecisionController` và các learner.
- **Tác động:** Khi xảy ra FP16 gradient overflow, nhịp `policy_delay` bị lệch, target network trôi không có bước học online tương ứng, `alpha` cập nhật lệch pha và telemetry ghi nhận sai `critic_gradient_clipped = 1.0`.

### [X2-C20] `precision.py` giảm `state["scale"]` trong nhánh `norm_reduction_overflow` không có sàn dương, có thể underflow về `0.0`
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** LOW
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W2-C14
- **Nguồn phát hiện:** Agent A
- **Vị trí (File:Line trong V386):** `uav_network/algorithms/core/precision.py:55, 151-159`
- **Bằng chứng mã nguồn V386:** Dòng `156` viết `state["scale"] = before * state["backoff_factor"]` không có chặn dưới, trong khi dòng `55` kiểm tra `if scale <= 0: raise ValueError(...)`. *(Lưu ý: khẳng định phụ của Agent A về `count["applied"] += 1` vô điều kiện bị bác bỏ tại `X2-R02`.)*
- **Nguyên nhân gốc (Root Cause):** Nhân lặp với `backoff_factor = 0.5` khi tràn liên tiếp mà không có sàn dương (ví dụ `max(1.0, ...)`).
- **Tác động:** Nếu `scale` underflow về `0.0`, điều kiện `0.0 >= 0.0` kẹt vĩnh viễn ở nhánh overflow, triệt tiêu toàn bộ gradient và làm hỏng kiểm tra hợp lệ checkpoint scaler.

### [X2-C21] `HybridReplayBuffer.sample()` gọi `rows.pin_memory()` mỗi bước khi mặc định `UAV_HYBRID_PINNED_STAGING=0`
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** LOW
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W2-C15
- **Nguồn phát hiện:** Agent A
- **Vị trí (File:Line trong V386):** `uav_network/algorithms/core/hybrid_replay.py:137-144, 167-177`, `uav_network/algorithms/core/one_hop_replay_v383.py:43`
- **Bằng chứng mã nguồn V386:** `hybrid_replay.py:137-138` mặc định `UAV_HYBRID_PINNED_STAGING="0"`, đẩy luồng thực thi vào nhánh `else` ở dòng `177`: `rows = rows.pin_memory().to(self.hot_device, non_blocking=True)` trên mỗi field của mỗi minibatch; đồng thời dòng `144` dùng `torch.randint` (có hoàn lại) khác với `rng.choice(..., replace=False)` trong `one_hop_replay_v383.py:43`.
- **Nguyên nhân gốc (Root Cause):** Cấp phát/giải phóng page-locked host memory (`cudaHostAlloc`/`cudaFreeHost`) liên tục trong hot loop thay vì tái sử dụng buffer staging cố định.
- **Tác động:** Gây nghẽn đồng bộ hóa CUDA driver và phân mảnh bộ nhớ host trên các bài chạy GPU dài hạn.

### [X2-C22] `MATD3._relaxed_destination` nhầm underflow `probs == 0` với mask cấm (và `target_actions()` dùng Gumbel ngẫu nhiên `tau=1.0`)
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W2-C16
- **Nguồn phát hiện:** Agent A
- **Vị trí (File:Line trong V386):** `uav_network/algorithms/matd3/learner.py:100-107, 160, 169`
- **Bằng chứng mã nguồn V386:** `_relaxed_destination` dùng `probs == 0` để gán `-1e9` thay vì truyền `mask` boolean tường minh; `target_actions()` ở dòng `160, 169` gọi `_relaxed_destination(..., tau=1.0)` với nhiễu Gumbel ngẫu nhiên.
- **Nguyên nhân gốc (Root Cause):** Dưới FP16 (hoặc logit chênh lệch lớn), `exp(delta_logit)` của hành động hợp lệ có thể underflow về `0.0` và bị nhận nhầm là hành động bất hợp lệ; đồng thời dùng Gumbel ngẫu nhiên cho target discrete action làm tăng phương sai Bellman target (khía cạnh chọn target stochastic thuộc `RESEARCH_DESIGN` phụ trợ).
- **Tác động:** Triệt tiêu vĩnh viễn xác suất hồi phục của hành động hợp lệ bị underflow và bơm nhiễu phương sai cao vào ước lượng Q-target.

### [X2-C23] `configuration/schema.py` cho phép `masac.actor_batch_norm=True` đi qua `validate()` im lặng dù `HybridActor` không hỗ trợ `batch_norm`
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** LOW
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W2-C17
- **Nguồn phát hiện:** Agent A
- **Vị trí (File:Line trong V386):** `uav_network/algorithms/configuration/schema.py:12, 130, 140-141`, `uav_network/algorithms/core/models.py:64-74`
- **Bằng chứng mã nguồn V386:** `schema.py:140-141` chỉ cấm `masac.critic_batch_norm=True`, bỏ qua `masac.actor_batch_norm=True`; trong khi `models.py:65-70` (`HybridActor.__init__`) không có tham số `batch_norm`.
- **Nguyên nhân gốc (Root Cause):** Thiếu ràng buộc kiểm tra tương ứng cho `masac.actor_batch_norm` trong `LearnerConfig.validate()`.
- **Tác động:** Các bài chạy ablation bật `masac.actor_batch_norm=True` chạy im lặng như `False` (silent no-op), gây sai lệch kết luận thực nghiệm.

### [X2-C24] `HybridReplayBuffer.state_dict(copy=False)` trả về live-view aliasing khi đầy và `checkpoints.py` không lưu/khôi phục trạng thái RNG
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** LOW
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W2-C23
- **Nguồn phát hiện:** Agent B
- **Vị trí (File:Line trong V386):** `uav_network/algorithms/core/hybrid_replay.py:207-221`, `uav_network/algorithms/core/checkpoints.py:21-78`
- **Bằng chứng mã nguồn V386:** `hybrid_replay.py:214` trả về trực tiếp `populated` khi `not copy and size == len(value)`; `checkpoints.py:28-48, 54-78` không lưu/khôi phục `torch`, `cuda`, `numpy`, `python` RNG.
- **Nguyên nhân gốc (Root Cause):** Tránh sao chép bộ nhớ khi `copy=False` tạo rủi ro aliasing nếu caller tiếp tục `add()` trước khi serialize; `save_policy`/`load_policy` chỉ lưu weights/optimizer/precision.
- **Tác động:** Snapshot replay trong RAM bị ghi đè mất đồng bộ với con trỏ `index`/`size` nếu ghi tiếp vào buffer; resume qua `checkpoints.py` không tái lập bit-exact chuỗi khám phá.

### [X2-C25] Bộ baseline `VanillaMATD3` / `VanillaMASAC` / `GPUHybridReplayBuffer` còn nguyên các lỗi chưa vá (thiếu mask UAV chết, thiếu chiếu đĩa XY, `Adam` thường làm trôi `log_alpha_d`, FP16 obs/state)
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** LEGACY
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W2-C08
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `uav_network/algorithms/baselines/vanilla.py:94-103, 123-131, 174-189, 297-354`, `uav_network/algorithms/baselines/vanilla_masac.py:46-78, 128, 137-198`
- **Bằng chứng mã nguồn V386:** `vanilla.py:298-354` và `vanilla_masac.py:131-198` hoàn toàn thiếu mask `alive = (obs[..., 9] > 0.5)`, thiếu chiếu đĩa đơn vị XY, thiếu `error_if_nonfinite=True`; `vanilla_masac.py:128` dùng `torch.optim.Adam` làm trôi `log_alpha_d` khi `multi_opt == 0`; `vanilla.py:94-97` lưu `obs`/`state` bằng `float16`. *(Lưu ý: `canonical_continuous.py` đã có alive mask và `MaskedAdamV383` — xem `X2-R03`; riêng việc thay thế đồng thời `N` actor trong `VanillaMATD3` có phần `RESEARCH_DESIGN`.)*
- **Nguyên nhân gốc (Root Cause):** Các bản vá V383–V386 không được đồng bộ xuống hai file baseline `vanilla.py` và `vanilla_masac.py`.
- **Tác động:** Mọi thí nghiệm đối chứng chạy lại `VanillaMATD3`/`VanillaMASAC` sẽ chịu sai lệch hệ thống (UAV chết bơm nhiễu loss, vận tốc chéo vượt `sqrt(2)*v_max`, trôi `alpha_d` và lượng tử hóa FP16).

### [X2-C26] `train_joint_radio_v345.py` chưa đồng bộ các bản vá V383–V386 (warmup RF `262.5 mW`, thiếu `radio_idle_baseline_j`, khóa `steps <= 1000`, replay list 4096)
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** LEGACY
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W2-C09
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `scripts/gpu/train_joint_radio_v345.py:105, 138-144, 156, 189-197, 261-262`
- **Bằng chứng mã nguồn V386:** Dòng `105` khóa `steps <= 1000`; dòng `138-144` nhân `cont *= (obs[..., 9:10] > .5)` biến kênh RF UAV chết thành `0.0` (`262.5 mW`); dòng `156` không truyền `radio_idle_baseline_j`; dòng `189-197` dùng Python list giới hạn `4096`; dòng `261-262` pha loãng công suất trung bình bởi UAV chết.
- **Nguyên nhân gốc (Root Cause):** Script runner V345 giữ nguyên SHA-256 từ V385 và không nhận các bản vá của nhánh V365/V383/V386.
- **Tác động:** Bất kỳ bài chạy đối chứng nào qua `train_joint_radio_v345.py` đều bị sai định nghĩa hàm thưởng năng lượng và sai công suất warmup của UAV chết.

### [X2-C27] `train_localobs_v376.py` giữ giới hạn `steps <= 1000`, `learning_starts` kiểu legacy và thiếu chuyển tiếp checkpoint/resume/`replay_capacity`
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** LOW
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** LEGACY
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W2-C18
- **Nguồn phát hiện:** Agent A
- **Vị trí (File:Line trong V386):** `scripts/gpu/train_localobs_v376.py:20-26, 58-62, 65-73`
- **Bằng chứng mã nguồn V386:** Dòng `20-26` khóa `steps <= 1000`; dòng `58-73` chỉ nhận `learning_starts` theo bước vector cũ và không chuyển tiếp `replay_capacity`, `checkpoint_path`, `resume_path`, `stop_after_steps`.
- **Nguyên nhân gốc (Root Cause):** Chưa cập nhật giao diện wrapper sau khi mở rộng tham số V383/V385 ở `train_one_hop_power_v365.py`.
- **Tác động:** Không thể chạy huấn luyện dài hạn (>1000 bước) hoặc sử dụng checkpoint/resume qua entrypoint `train_localobs_v376.py`.

---

## DANH SÁCH BÁC BỎ (ARBITER_REJECTED / FALSE POSITIVES)

### [X2-R01] Bác bỏ một phần khẳng định `neighbor82_production_metrics` bị xóa sạch bởi `world.auto_reset_gpu()`
- **Nguồn phát hiện:** Agent A (`X2-A-05`) + Agent B (`X2-B-06`)
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:50-60, 97-105, 125-144`; `scripts/gpu/train_one_hop_power_v365.py:450`
- **Bằng chứng bác bỏ trên mã nguồn V386:** Xác minh SHA-256 và đọc trực tiếp `metrics_v313.py:50-60, 97-105, 125-144` cho thấy `read_neighbor82_production_metrics_v381` đọc các bộ đếm tích lũy xuyên episode (`v313_gcs_offered_total`, `v313_gcs_received_total`, `v313_gcs_delays_total_us`, `v313_completed_episodes`, v.v.) đã được `reset_v67` cộng dồn **trước khi** xóa thanh ghi per-episode. Do đó các chỉ số `completed_*` và `all_at_stop_*` trong `result['neighbor82_production_metrics']` **không bị xóa** bởi `world.auto_reset_gpu()` (chỉ `active_episode_*` về `0` cho các world vừa reset). Chỉ có `result['neighbor82_gcs_metrics']` (`metrics_v312.py`) mới thực sự bị mất dữ liệu per-episode — đã được xác nhận tại `X2-C06`.

### [X2-R02] Bác bỏ một phần khẳng định `precision.py` tăng `count["applied"] += 1` vô điều kiện kể cả khi bước cập nhật bị skip
- **Nguồn phát hiện:** Agent A (`X2-A-15`)
- **Vị trí (File:Line trong V386):** `uav_network/algorithms/core/precision.py:112-121, 139-145`
- **Bằng chứng bác bỏ trên mã nguồn V386:** Tại nhánh non-FP16 (`L112-121`), `step_actor_optimizers`/`step_optimizer` không có cơ chế skip bước (khi `check_finite=True`, gradient không hữu hạn sẽ ném `FloatingPointError` ngay lập tức, không đi tới dòng `120`). Tại nhánh FP16 (`L139-145`), dòng `139` kiểm tra `if torch.isfinite(torch.stack(norms)).all():` trước khi gọi `scaler.step(optimizer)` và tăng `count["applied"] += 1`, nên mọi trường hợp overflow đều rẽ sang `else:` (`count["skipped"] += 1` ở dòng `159`). Phần lỗi thực sự còn lại (thiếu sàn dương cho `state["scale"]` ở dòng `156`) đã được xác nhận tại `X2-C20`.

### [X2-R03] Bác bỏ một phần khẳng định `canonical_continuous.py` thiếu mask loại trừ UAV chết khỏi tổn thất actor/critic
- **Nguồn phát hiện:** Agent A (`X2-A-14`)
- **Vị trí (File:Line trong V386):** `uav_network/algorithms/baselines/canonical_continuous.py:219-220, 247-255, 312, 403-405, 428-440, 451-455`
- **Bằng chứng bác bỏ trên mã nguồn V386:** Đọc trực tiếp `canonical_continuous.py` cho thấy cả `CanonicalContinuousMATD3` (`L219-220, 247-255`) và `CanonicalContinuousMASAC` (`L403-405, 428-440, 451-455`) đều đã kiểm tra `alive = (obs[:, i, 9] > 0.5)`, bỏ qua actor khi `not bool(alive.any())`, nhân `alive` vào `loss_a` và `alpha_loss`, đồng thời dùng `MaskedAdamV383` cho `self.alpha_opt` (`L312, 452`). Lỗi thiếu mask UAV chết chỉ tồn tại trong `vanilla.py` và `vanilla_masac.py` — đã được xác nhận tại `X2-C25`.
