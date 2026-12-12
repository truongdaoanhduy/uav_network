# BÁO CÁO TRỌNG TÀI ĐỘC LẬP (3RD-AGENT ARBITER) — V387 DOMAIN Y2

**Phân hệ:** Active Neighbor82 Pipeline, World Wrappers, Hybrid MATD3/MASAC, Replay Buffers, Masked Adam, Precision/Optimization & Checkpointing  
**Nguồn mã nguồn V387 (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v387/V387_FULL_SOURCE_97_ISSUE_CPU_EVIDENCE_20261210/SOURCE`  
**Báo cáo đầu vào:** `domainY2_agentA.md` (22 mục: `Y2-A-01`..`Y2-A-22`) và `domainY2_agentB.md` (17 mục: `Y2-B-01`..`Y2-B-17`).  
**Xác minh SHA-256 V386 → V387:** Trong 26 tệp mục tiêu Domain Y2 (cùng 2 tệp mới `one_hop_metrics_v387.py`, `gcs_information_gain_v387.py`), có **5 tệp sửa đổi** (`masac/learner.py`, `train_one_hop_power_v365.py`, `one_hop_world_v365.py`, `one_hop_episode_metrics_v383.py`, `one_hop_energy_ledger_v386.py`), **2 tệp mới**, và **21 tệp giữ nguyên từng byte** so với V386.

## BẢNG TỔNG HỢP KẾT QUẢ TRỌNG TÀI

| Hạng mục | Số lượng | Chi tiết |
| :--- | :---: | :--- |
| Tổng phát hiện Agent A | **22** | `Y2-A-01` .. `Y2-A-22` |
| Tổng phát hiện Agent B | **17** | `Y2-B-01` .. `Y2-B-17` |
| Đồng thuận 2 Agent (`CONSENSUS_ACCEPTED`) | **12** | `Y2-C01`..`Y2-C03`, `Y2-C07`..`Y2-C11`, `Y2-C14`..`Y2-C15`, `Y2-C24`..`Y2-C25` |
| Đơn lẻ được Trọng tài xác nhận (`ARBITER_CONFIRMED`) | **14** | `Y2-C04`..`Y2-C06`, `Y2-C12`..`Y2-C13`, `Y2-C16`..`Y2-C23`, `Y2-C26` |
| **Tổng vấn đề duy nhất được chấp nhận** | **26** | **23 `CODE_BUG` \| 3 `RESEARCH_DESIGN`** |
| Phân bổ Mức độ nghiêm trọng | **26** | **1 CRITICAL \| 11 HIGH \| 10 MEDIUM \| 4 LOW** |
| Phân bổ Khả năng chạm tới (`Reachability`) | **26** | **14 `ACTIVE_NEIGHBOR82` \| 10 `SHARED_CORE` \| 2 `LEGACY`** |
| Phân bổ Trạng thái V387 | **26** | **3 `REGRESSION_V387` \| 4 `PARTIAL_FIX_V387` \| 19 `UNFIXED_IN_V387`** |
| Bác bỏ (`ARBITER_REJECTED` — Partial FP) | **3** | `Y2-R01` (`neighbor82_production_metrics`), `Y2-R02` (`precision.py` `applied += 1`), `Y2-R03` (`canonical_continuous.py` alive mask) |

---

## PHẦN 1: DANH SÁCH VẤN ĐỀ ĐƯỢC CHẤP NHẬN (`Y2-C01` .. `Y2-C26`)

### [Y2-C01] Hồi quy CRITICAL trong `masac/learner.py`: `entropies_c` chia cho `count` (số UAV sống) nhưng `targets_c` vẫn gọi `.mean()` (chia cho `batch_size`), đẩy `log_alpha_continuous` lên trần `+5.0`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** CRITICAL
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V387:** REGRESSION_V387
- **Mã V386 tương ứng:** X2-C15
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `uav_network/algorithms/masac/learner.py:392-403, 453-459`
- **Bằng chứng mã nguồn V387:** Dòng `397-398` tính `entropies_c.append(-(logp.detach()*active).sum()/count)`, `entropies_d.append(-((probs.detach()*log_probs.detach()).sum(-1)*active).sum()/count)` và dòng `406` chia `target_d` cho `count`, nhưng dòng `401-403` viết `target_c=(... * active)` rồi gọi `targets_c.append(target_c.mean())`.
- **Nguyên nhân gốc (Root Cause):** Bản vá V387 đã chuyển mẫu số của `entropies_c`, `entropies_d` và `target_d` sang `count = active.sum().clamp_min(1.0)` nhưng bỏ sót dòng `403`, khiến `targets_c` vẫn chia cho toàn bộ `batch_size` `B` (bao gồm các mẫu UAV đã chết có `target_c == 0`).
- **Tác động:** Vì `target_continuous_entropy < 0` (ví dụ `-4.0`), khi tỷ lệ sống `p_alive = count / B < 1`, `tc = p_alive * H_target` bị co về `0`. Ngay cả khi chính sách đạt đúng entropy mục tiêu (`hc = H_target`), độ lệch `hc - tc = (1 - p_alive) * H_target < 0` liên tục kéo `log_alpha_continuous` kịch trần `+5.0` (`alpha_c ≈ 148.41`), phá hỏng cân bằng khám phá/khai thác của nhánh liên tục.

### [Y2-C02] Bản vá `masac/learner.py` còn hở: `share_actor_parameters=True` chia đều `actor_losses` cho cả tác tử chết toàn batch, `update_critic` không mask `expected_q`, và `_sample()` chưa mask `probs`/`logs`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V387:** PARTIAL_FIX_V387
- **Mã V386 tương ứng:** X2-C15
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `uav_network/algorithms/masac/learner.py:91-109, 286-290, 414-421`
- **Bằng chứng mã nguồn V387:** Dòng `414-416`: `if self.share_actor_parameters: step_losses = [torch.stack(actor_losses).mean()]` (trong khi nhánh `else` dòng `419` lọc `eligible`); dòng `286`: `expected_q = (probs * q).sum(-1).mean(-1)` không nhân `next_alive` (chỉ nhân `next_alive` vào `entropy_bonus` dòng `288`); dòng `91-109`: `_sample()` không mask `probs`/`logs` cho UAV chết.
- **Nguyên nhân gốc (Root Cause):** Chỉ lọc danh sách `eligible` cho nhánh `share_actor_parameters=False` và chỉ mask `next_alive` ở một nửa biểu thức Bellman target (`entropy_bonus`).
- **Tác động:** Với `share_actor_parameters=True`, nếu `k` tác tử chết toàn batch thì `actor_losses[i] == 0.0` làm giảm tốc độ học hiệu dụng xuống `(N - k) / N`; trong `update_critic`, `expected_q` vẫn lấy kỳ vọng trên xác suất hành động của các UAV đã chết ở `next_observation`.

### [Y2-C03] Hồi quy `one_hop_episode_metrics_v383.py:42`: fallback `counts.get(key, int(state['episodes']) - 1) + 1` làm sai lệch mẫu số `mean_target_coverage` lên tới `10×`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** REGRESSION_V387
- **Mã V386 tương ứng:** X2-C03, X2-C04
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `scripts/gpu/one_hop_episode_metrics_v383.py:35-42`
- **Bằng chứng mã nguồn V387:** Dòng `35` tăng `state['episodes'] += 1` trước vòng `for`, sau đó dòng `41-42` viết `counts = state.setdefault('counts', {})` và `counts[key] = counts.get(key, int(state['episodes']) - 1) + 1`.
- **Nguyên nhân gốc (Root Cause):** Mặc dù dòng `14-21` đã nâng cấp state legacy trước vòng lặp, dòng `42` vẫn giữ giá trị mặc định `int(state['episodes']) - 1` thay vì `0`. Trên lần chạy mới, nếu `k` episode đầu có `targets == 0` (`target_coverage is None`), khóa `'target_coverage'` chưa có trong `counts`; đến episode `k + 1` có target, `counts['target_coverage']` nhảy thẳng lên `k + 1` thay vì `1`.
- **Tác động:** Nếu 9 episode đầu có `targets == 0` và episode thứ 10 đạt `target_coverage = 1.0`, `mean_target_coverage` báo `0.10` thay vì `1.00` (sai lệch `10×`).

### [Y2-C04] Hồi quy `one_hop_energy_ledger_v386.py`: bỏ kẹp `flight_j = float(prop.sum())` gây crash `RuntimeError: V373 negative energy` khi sai số làm tròn nhỏ tích lũy vượt `-1e-3 J`
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** REGRESSION_V387
- **Mã V386 tương ứng:** X2-C01
- **Nguồn phát hiện:** Agent A
- **Vị trí (File:Line trong V387):** `scripts/gpu/one_hop_energy_ledger_v386.py:55-59`, `scripts/gpu/train_one_hop_power_v365.py:296-297`
- **Bằng chứng mã nguồn V387:** `one_hop_energy_ledger_v386.py:55-59` kiểm tra `(prop < -2e-3).any()` theo từng UAV rồi trả về `flight_j = float(prop.sum())` không kẹp; ngay sau đó `train_one_hop_power_v365.py:296` kiểm tra `if not np.isfinite(propulsion_j) or propulsion_j < -1e-3: raise RuntimeError(...)`.
- **Nguyên nhân gốc (Root Cause):** V387 bỏ `np.maximum(0., prop)` để bảo toàn tổng, nhưng ngưỡng dung sai ở `L56` (`-2e-3` per-UAV) lỏng hơn ngưỡng kiểm tra tổng toàn bộ `envs × 6` UAV ở `L296` (`-1e-3`).
- **Tác động:** Trong 1 world gồm 6 UAV, chỉ cần mỗi UAV có sai số làm tròn hợp lệ `prop = -3e-4 J` (nhỏ hơn `-2e-3` tới `6.6×`), tổng `flight_j = -1.8e-3 J < -1e-3 J` sẽ ném `RuntimeError: V373 negative energy` và làm sập quá trình huấn luyện.

### [Y2-C05] `unattributed_radio_j` được tính trong `one_hop_energy_ledger_v386.py` nhưng bị bỏ qua hoàn toàn trong `train_one_hop_power_v365.py`
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** PARTIAL_FIX_V387
- **Mã V386 tương ứng:** X2-C01
- **Nguồn phát hiện:** Agent A
- **Vị trí (File:Line trong V387):** `scripts/gpu/one_hop_energy_ledger_v386.py:49-51, 62`, `scripts/gpu/train_one_hop_power_v365.py:286-311`
- **Bằng chứng mã nguồn V387:** `one_hop_energy_ledger_v386.py:49, 62` tính `unattributed = np.where(tx_nom <= 1e-10, tx_funded, 0.)` và trả về `unattributed_radio_j = float(unattributed.sum())`, nhưng `train_one_hop_power_v365.py:286-311` không đọc hay cộng dồn trường này vào `sum_fields`.
- **Nguyên nhân gốc (Root Cause):** Tách thêm trường chẩn đoán `unattributed_radio_j` ở tầng ledger nhưng quên nối vào bộ đếm tổng hợp `sum_fields` ở runner.
- **Tác động:** Mọi khoản `unattributed_radio_j ∈ (0, 1e-4] J/UAV` bị thất thoát khỏi báo cáo phân rã (`energy_hello_tx_j + energy_data_tx_j + energy_ack_tx_j + energy_rx_idle_j != funded_radio_j`).

### [Y2-C06] `result['neighbor82_gcs_metrics']` cuối run vẫn bị reset về 0 sau `world.auto_reset_gpu()`, và 1 episode lỗi trong `one_hop_metrics_v387.py` xóa trắng PDR/delay toàn đợt chạy
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** PARTIAL_FIX_V387
- **Mã V386 tương ứng:** X2-C06
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `scripts/gpu/train_one_hop_power_v365.py:386-391, 459-463`, `scripts/gpu/one_hop_metrics_v387.py:47-54`
- **Bằng chứng mã nguồn V387:** `train_one_hop_power_v365.py:387-389` đã tích lũy `neighbor82_completed_gcs_v387` trước `auto_reset_gpu()`, nhưng dòng `462` vẫn gán `result['neighbor82_gcs_metrics'] = read_neighbor82_gcs_metrics_v381(world.network)` sau reset; đồng thời `one_hop_metrics_v387.py:52, 54` đặt `mean_e2e_delay_ms` và `completed_pdr_percent` về `None` nếu `r['invalid_episodes'] > 0`. *(Lưu ý: phần `neighbor82_production_metrics` bị bác bỏ tại `Y2-R01`.)*
- **Nguyên nhân gốc (Root Cause):** Chỉ bổ sung trường mới `neighbor82_completed_gcs_v387` mà không khắc phục snapshot `neighbor82_gcs_metrics` gốc khi kết thúc ở bước terminal, và đánh đồng toàn bộ các tập hợp lệ với 1 tập có `cohort_invalid`.
- **Tác động:** `result['neighbor82_gcs_metrics']` vẫn về `0` khi tập cuối kết thúc ở `end_step - 1`, và chỉ 1 episode lỗi `cohort_invalid` làm mất trắng số liệu `mean_e2e_delay_ms`/`completed_pdr_percent` của toàn bộ các episode hợp lệ khác.

### [Y2-C07] `funded_idle_baseline_v386` vẫn phạt toàn bộ năng lượng TX DC thay vì chi phí biên (và schema cho phép `idle_power_w <= 10 W > P_TX_DC`)
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** RESEARCH_DESIGN
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** PARTIAL_FIX_V387
- **Mã V386 tương ứng:** X2-C05
- **Nguồn phát hiện:** Agent A
- **Vị trí (File:Line trong V387):** `scripts/gpu/one_hop_energy_ledger_v386.py:71-86`, `scripts/gpu/v380_neighbor82_schema.py:93`
- **Bằng chứng mã nguồn V387:** `one_hop_energy_ledger_v386.py:73, 76, 84` tính `non_tx_s = clamp(dt_s - tx_us * 1e-6, min=0.)` và `idle_exposure = idle_w * non_tx_s`; `v380_neighbor82_schema.py:93` vẫn cho phép `idle_power_w ∈ [0, 10]`.
- **Nguyên nhân gốc (Root Cause):** V387 đã bổ sung tỷ lệ `funded_fraction` để không hoàn lại phần phụ trội `(RX - IDLE)`, nhưng `idle_exposure` vẫn trừ `tx_us`, tức lựa chọn mô hình hóa phạt toàn bộ `P_TX_DC * t_tx` thay vì phần vượt biên `(P_TX_DC - idle_w) * t_tx` (kèm biên schema cho phép đảo dấu khi `idle_w > P_TX_DC`).
- **Tác động:** Phạt nặng hơn chi phí biên `+11.1%` ở cấu hình thường và đảo dấu `+200%` nếu cấu hình `idle_power_w > P_TX_DC`.

### [Y2-C08] `_normalize_prior_power_v385` lệch hệ tọa độ obs/action và reset `POWER_REF = 0.1 W` gây bão hòa aliasing `+1.0` khi `max_learned_power_w < 0.1 W`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X2-C08
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `scripts/gpu/train_joint_radio_v345.py:30-45`, `scripts/gpu/train_one_hop_power_v365.py:38, 72, 154-155, 395-396`
- **Bằng chứng mã nguồn V387:** Không thay đổi từ V386: `POWER_REF = .1` dùng để khởi tạo/reset `prior_hello`/`prior_data` bất kể `max_learned_power_w < 0.1 W`, và observation chuẩn hóa trên `[0.025, max_learned_power_w]` trong khi `executed[..., 2:4]` dùng `[0.025, 0.5]`.
- **Nguyên nhân gốc (Root Cause):** Không kẹp `POWER_REF` theo `min(POWER_REF, max_learned_power_w)` và không đồng bộ miền chuẩn hóa obs/action.
- **Tác động:** Khi `max_learned_power_w = 0.05 W` hoặc `0.075 W`, giá trị khởi tạo/reset bị kẹp thành `+1.0` (trùng mức trần `max_learned_power_w`).

### [Y2-C09] Warmup chiếu hình vuông lên đĩa đơn vị dồn `21.46%` mẫu lên biên `||xy|| == 1` (kèm gọi thừa `model.act()` và dead code gán `0.0`)
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** RESEARCH_DESIGN
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X2-C09
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `scripts/gpu/train_one_hop_power_v365.py:221-250`, `uav_network/algorithms/baselines/hybrid_matd3_v344.py:110-120, 228-231`
- **Bằng chứng mã nguồn V387:** Dòng `221` vẫn gọi `model.act(...)` trước khi ghi đè trong warmup (`223-233`), chiếu hình vuông `[-1, 1]^2` lên đĩa đơn vị, và dòng `234, 240, 244` gán `0.0` cho UAV chết trước khi dòng `250` ghi đè thành `-1.0`.
- **Nguyên nhân gốc (Root Cause):** Chiếu mẫu hình vuông lên đĩa đơn vị nén 4 góc hình vuông lên biên đường tròn (`1 - π/4 ≈ 21.46%`), kèm forward dư thừa của `model.act()`.
- **Tác động:** `21.46%` mẫu di chuyển warmup dồn ở biên tốc độ tối đa và tiêu tốn thêm forward/RNG không cần thiết trong pha warmup.

### [Y2-C10] Lỗi khôi phục checkpoint `one_hop_checkpoint_v383.py`: `set_rng_state_all()` crash khi khác số GPU, `uint32` NumPy không an toàn, thiếu `isfinite` và thiếu `random.seed(seed)`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X2-C10
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `scripts/gpu/one_hop_checkpoint_v383.py:21-24, 37-42, 47-58, 66-87`, `scripts/gpu/train_one_hop_power_v365.py:134-135, 190-200`
- **Bằng chứng mã nguồn V387:** Tệp `one_hop_checkpoint_v383.py` giữ nguyên SHA-256 từ V386 (`torch.from_numpy` trên `uint32`, `set_rng_state_all`, khóa `arrays.keys() != saved['world'].keys()`, thiếu `isfinite`); `train_one_hop_power_v365.py:134` vẫn thiếu `random.seed(seed)`.
- **Nguyên nhân gốc (Root Cause):** Không sửa bất kỳ lỗi nào của `one_hop_checkpoint_v383.py` trong V387.
- **Tác động:** Crash khi resume khác số lượng GPU hoặc khi NumPy trả về `uint32`, mất khả năng tái lập `random` đầu run, và rủi ro lưu trọng số `NaN`/`Inf`.

### [Y2-C11] `active_uav_seconds` trong `train_one_hop_power_v365.py:311` vẫn cộng số bước nguyên mà bỏ qua `world.params.dt_s`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X2-C07
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `scripts/gpu/train_one_hop_power_v365.py:311`
- **Bằng chứng mã nguồn V387:** Dòng `311`: `sum_fields['active_uav_seconds'] += int((battery_pre > 0).sum())`.
- **Nguyên nhân gốc (Root Cause):** Dù V387 đã tách `mean_p_hello_w`/`mean_p_data_w` sang `one_hop_metrics_v387.py`, dòng `311` vẫn quên nhân với `float(world.params.dt_s)`.
- **Tác động:** Sai đơn vị vật lý đúng hệ số `1 / dt_s` bất cứ khi nào `dt_s != 1.0 s`.

### [Y2-C12] `one_hop_cli_v383.py` cấm `--replay-capacity` đi kèm `--config` và `train_one_hop_power_v365.py` cấp phát trước ~2.31 GB trước khi kiểm tra `start_step >= end_step`
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X2-C11
- **Nguồn phát hiện:** Agent A
- **Vị trí (File:Line trong V387):** `scripts/gpu/one_hop_cli_v383.py:125-144`, `scripts/gpu/train_one_hop_power_v365.py:54, 156, 202-203`
- **Bằng chứng mã nguồn V387:** `one_hop_cli_v383.py` giữ nguyên SHA-256 (tập `operational` thiếu `'replay_capacity'`); `train_one_hop_power_v365.py:156` vẫn cấp phát `JointTensorReplayV383` trước kiểm tra `start_step >= end_step` ở dòng `203`.
- **Nguyên nhân gốc (Root Cause):** Chưa đưa `replay_capacity` vào `operational` và chưa đảo thứ tự cấp phát sau kiểm tra resume.
- **Tác động:** Gây OOM không cần thiết trên cấu hình pilot/resume khi chạy trên máy RAM thấp.

### [Y2-C13] Import chết (`_frame_radio_energy_j_per_world`, `_sample`) tồn đọng trong `train_one_hop_power_v365.py:24`
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** LOW
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X2-C02
- **Nguồn phát hiện:** Agent A
- **Vị trí (File:Line trong V387):** `scripts/gpu/train_one_hop_power_v365.py:24`
- **Bằng chứng mã nguồn V387:** Dòng `24`: `from scripts.gpu.train_joint_radio_v345 import _frame_radio_energy_j_per_world,_reward_from_novel_gcs_evidence_v362,_sample` — `_frame_radio_energy_j_per_world` và `_sample` không được sử dụng trong file.
- **Nguyên nhân gốc (Root Cause):** Chưa dọn sạch import legacy sau khi tách sổ cái năng lượng sang `one_hop_energy_ledger_v386.py`.
- **Tác động:** Tạo phụ thuộc ẩn không cần thiết vào module legacy `train_joint_radio_v345.py`.

### [Y2-C14] `HybridMATD3V344` không điều chuẩn discrete logits (triệt tiêu gradient Gumbel-Softmax) và vẫn Polyak-update target + báo `actor_loss=0.0` khi `optimized_actors == 0`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X2-C12
- **Nguồn phát hiện:** Agent B
- **Vị trí (File:Line trong V387):** `uav_network/algorithms/baselines/hybrid_matd3_v344.py:280-335`
- **Bằng chứng mã nguồn V387:** Tệp giữ nguyên SHA-256 từ V386: dòng `298` chỉ regularize continuous heads, dòng `312` đặt `actor_loss = 0.0` và dòng `330-334` vẫn chạy `lerp_` khi `optimized_actors == 0`.
- **Nguyên nhân gốc (Root Cause):** Chưa bổ sung logit regularization cho nhánh rời rạc và chưa bỏ qua Polyak update khi `optimized_actors == 0`.
- **Tác động:** Chính sách định tuyến dễ bão hòa gradient ST-Gumbel-Softmax sớm; mạng target trôi giả trong batch toàn UAV chết.

### [Y2-C15] `HybridMATD3V344` dùng 6 cặp centralized critics dư thừa cho cùng scalar team reward và giữ cố định `epsilon=0.3` không suy giảm
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** RESEARCH_DESIGN
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X2-C13
- **Nguồn phát hiện:** Agent B
- **Vị trí (File:Line trong V387):** `uav_network/algorithms/baselines/hybrid_matd3_v344.py:45-64, 150`, `scripts/gpu/train_one_hop_power_v365.py:46, 221`
- **Bằng chứng mã nguồn V387:** `HybridMATD3V344` giữ nguyên SHA-256 với 6 cặp twin critic và `train_one_hop_power_v365.py:46, 221` vẫn truyền cố định `epsilon=0.3`.
- **Nguyên nhân gốc (Root Cause):** Lựa chọn thiết kế thuật toán giữ 6 critic độc lập và khám phá `epsilon` hằng số.
- **Tác động:** Tốn `6×` chi phí tính toán/bộ nhớ cho critic và duy trì 30% nhiễu định tuyến cuối pha huấn luyện.

### [Y2-C16] Lệch biên TTL `328–350 µs` giữa `hello_rx_at_us` và `route_expiry` trong `one_hop_world_v365.py`
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X2-C14
- **Nguồn phát hiện:** Agent B
- **Vị trí (File:Line trong V387):** `scripts/gpu/one_hop_world_v365.py:50-59`
- **Bằng chứng mã nguồn V387:** Dòng `50-59` vẫn so sánh `s.now[e] - int(s.hello_rx_at_us[e, u, neighbor]) >= ROUTE_TTL_US` trong khi `route_expiry` tính theo mốc kết thúc TX + TTL (chỉ thêm bộ đệm `gcs_min_u_v387`/`gcs_info_delta_v387` ở cuối file).
- **Nguyên nhân gốc (Root Cause):** Hai mốc thời gian lệch nhau đúng airtime gói HELLO (`328–350 µs`).
- **Tác động:** Action mask trong wrapper và bảng định tuyến trong Warp bất đồng trong cửa sổ `~0.35 ms` quanh biên TTL.

### [Y2-C17] `RolloutBatchNorm1d` cập nhật EMA nhiều lần (`2×–7×`) mỗi bước `update_actor` và Polyak `lerp_` lên `running_mean`/`running_var` gây trễ EMA 2 tầng (`15.86×`)
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X2-C16
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `uav_network/algorithms/matd3/learner.py:337-350, 428-448`, `uav_network/algorithms/core/models.py:14-27`
- **Bằng chứng mã nguồn V387:** Cả hai tệp giữ nguyên SHA-256 từ V386.
- **Nguyên nhân gốc (Root Cause):** Chưa tách forward encoder khi bật `batch_norm` và vẫn `lerp_` trực tiếp lên `running_mean`/`running_var`.
- **Tác động:** Momentum BN hiệu dụng tăng `2×–7×` và `running_var` target bị trễ `15.86×` ở bước 200.

### [Y2-C18] Rò rỉ gradient UAV chết trong `MATD3` và `canonical_continuous()` vẫn ánh xạ kênh công suất RF về `0.0` (`262.5 mW`)
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X2-C17
- **Nguồn phát hiện:** Agent B
- **Vị trí (File:Line trong V387):** `uav_network/algorithms/matd3/learner.py:109-143, 155-201, 373-378`, `uav_network/algorithms/core/action_utils.py:20-26`
- **Bằng chứng mã nguồn V387:** Cả hai tệp giữ nguyên SHA-256 từ V386.
- **Nguyên nhân gốc (Root Cause):** `canonical_continuous()` nhân `continuous[..., -1:]` với `0` (tạo `0.2625 W` thay vì `-1.0 = 0.025 W`) và `MATD3` lõi không mask `actor_loss` theo `active`.
- **Tác động:** Sai mã hóa công suất UAV chết/im lặng (`+237.5 mW`) và rò rỉ gradient từ UAV chết vào actor.

### [Y2-C19] `MaskedAdamV383` lập chỉ mục `self.masks` theo `id(p)`, không xóa mask sau `step()`, và không lưu mask trong `state_dict()`
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X2-C18
- **Nguồn phát hiện:** Agent A
- **Vị trí (File:Line trong V387):** `uav_network/algorithms/core/masked_adam_v383.py:10-49`
- **Bằng chứng mã nguồn V387:** Tệp giữ nguyên SHA-256 từ V386.
- **Nguyên nhân gốc (Root Cause):** Lưu mask theo `id(p)` và không dọn/tuần tự hóa trong `state_dict()`.
- **Tác động:** Dễ dính mask cũ sang bước sau hoặc rơi về mask toàn `True` sau resume/chuyển thiết bị.

### [Y2-C20] FP16 AMP overflow skip không báo hiệu lại learner → vẫn tăng `updates`/`actor_updates`, chạy `update_targets()` & `alpha_step`, báo sai `critic_gradient_clipped=1.0`
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X2-C19
- **Nguồn phát hiện:** Agent B
- **Vị trí (File:Line trong V387):** `uav_network/algorithms/core/precision.py:138-160`, `uav_network/algorithms/matd3/learner.py:280-296, 408, 452-457`, `uav_network/algorithms/masac/learner.py:323-336, 455-460, 483-487`
- **Bằng chứng mã nguồn V387:** `precision.py` và `matd3/learner.py` giữ nguyên SHA-256 từ V386; `masac/learner.py` trong V387 vẫn không kiểm tra cờ `applied`/`stepped` ở dòng `324, 460, 486`.
- **Nguyên nhân gốc (Root Cause):** `PrecisionController.step()` không trả trạng thái `stepped` khi bỏ qua bước tối ưu do FP16 overflow.
- **Tác động:** Lệch nhịp `policy_delay`, target network trôi giả, `alpha` cập nhật lệch pha và log sai `critic_gradient_clipped = 1.0`.

### [Y2-C21] `precision.py` giảm `state["scale"]` trong nhánh `norm_reduction_overflow` không có sàn dương, có thể underflow về `0.0`
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** LOW
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X2-C20
- **Nguồn phát hiện:** Agent A
- **Vị trí (File:Line trong V387):** `uav_network/algorithms/core/precision.py:55, 151-159`
- **Bằng chứng mã nguồn V387:** Tệp giữ nguyên SHA-256 từ V386. *(Khẳng định phụ `applied += 1` vô điều kiện bị bác bỏ tại `Y2-R02`.)*
- **Nguyên nhân gốc (Root Cause):** Thiếu sàn dương khi nhân lặp `before * backoff_factor`.
- **Tác động:** Scale có thể underflow về `0.0`, triệt tiêu gradient và làm hỏng kiểm tra `validate_precision_state()`.

### [Y2-C22] `HybridReplayBuffer.sample()` gọi `rows.pin_memory()` mỗi bước khi mặc định `UAV_HYBRID_PINNED_STAGING=0`
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** LOW
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X2-C21
- **Nguồn phát hiện:** Agent A
- **Vị trí (File:Line trong V387):** `uav_network/algorithms/core/hybrid_replay.py:137-144, 167-177`, `uav_network/algorithms/core/one_hop_replay_v383.py:43`
- **Bằng chứng mã nguồn V387:** Cả hai tệp giữ nguyên SHA-256 từ V386.
- **Nguyên nhân gốc (Root Cause):** Cấp phát `pin_memory()` mới mỗi minibatch khi `UAV_HYBRID_PINNED_STAGING=0` và lấy mẫu có hoàn lại (`torch.randint`).
- **Tác động:** Nghẽn đồng bộ hóa host memory trên CUDA driver.

### [Y2-C23] `MATD3._relaxed_destination` nhầm underflow `probs == 0` với mask cấm (và `target_actions()` dùng Gumbel ngẫu nhiên `tau=1.0`)
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X2-C22
- **Nguồn phát hiện:** Agent A
- **Vị trí (File:Line trong V387):** `uav_network/algorithms/matd3/learner.py:100-107, 160, 169`
- **Bằng chứng mã nguồn V387:** Tệp giữ nguyên SHA-256 từ V386.
- **Nguyên nhân gốc (Root Cause):** Dùng `probs == 0` thay cho boolean `mask` tường minh và dùng Gumbel ngẫu nhiên trong `target_actions()`.
- **Tác động:** Hành động hợp lệ bị underflow FP16 bị gán `-1e9` vĩnh viễn và tăng phương sai Q-target.

### [Y2-C24] `configuration/schema.py` cho phép `masac.actor_batch_norm=True` đi qua `validate()` im lặng và `HybridReplayBuffer.state_dict(copy=False)` live-view aliasing / `checkpoints.py` thiếu RNG
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** LOW
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X2-C23, X2-C24
- **Nguồn phát hiện:** Agent A (`Y2-A-19`) + Agent B (`Y2-B-15`)
- **Vị trí (File:Line trong V387):** `uav_network/algorithms/configuration/schema.py:12, 130, 140-141`, `uav_network/algorithms/core/hybrid_replay.py:207-221`, `uav_network/algorithms/core/checkpoints.py:21-78`
- **Bằng chứng mã nguồn V387:** Các tệp giữ nguyên SHA-256 từ V386.
- **Nguyên nhân gốc (Root Cause):** `schema.py` chưa chặn `masac.actor_batch_norm=True` (silent no-op trên `HybridActor`); `hybrid_replay.py` trả về live view khi đầy; `checkpoints.py` chưa lưu trạng thái RNG.
- **Tác động:** Ablation `actor_batch_norm` trên MASAC bị vô hiệu im lặng; rủi ro ghi đè snapshot replay trong RAM và resume không tái lập RNG.

### [Y2-C25] Bộ baseline `VanillaMATD3` / `VanillaMASAC` / `GPUHybridReplayBuffer` còn nguyên các lỗi chưa vá (thiếu mask UAV chết, thiếu chiếu đĩa XY, `Adam` thường làm trôi `log_alpha_d`, FP16 obs/state)
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** LEGACY
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X2-C25
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V387):** `uav_network/algorithms/baselines/vanilla.py:94-103, 123-131, 174-189, 297-354`, `uav_network/algorithms/baselines/vanilla_masac.py:46-78, 128, 137-198`
- **Bằng chứng mã nguồn V387:** Cả hai tệp giữ nguyên SHA-256 từ V386. *(Khẳng định phụ trên `canonical_continuous.py` bị bác bỏ tại `Y2-R03`.)*
- **Nguyên nhân gốc (Root Cause):** Các bản vá V383–V387 chưa được áp dụng xuống nhánh `vanilla.py` và `vanilla_masac.py`.
- **Tác động:** Các thí nghiệm đối chứng dùng `VanillaMATD3`/`VanillaMASAC` bị sai lệch hệ thống do UAV chết, trôi `alpha_d` và lượng tử hóa FP16.

### [Y2-C26] Runner legacy `train_joint_radio_v345.py` và `train_localobs_v376.py` chưa đồng bộ các bản vá V383–V387
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** LEGACY
- **Trạng thái V387:** UNFIXED_IN_V387
- **Mã V386 tương ứng:** X2-C26, X2-C27
- **Nguồn phát hiện:** Agent A (`Y2-A-20`, `Y2-A-22`) + Agent B (`Y2-B-17`)
- **Vị trí (File:Line trong V387):** `scripts/gpu/train_joint_radio_v345.py:105, 138-144, 156, 189-197, 261-262`, `scripts/gpu/train_localobs_v376.py:20-26, 58-73`
- **Bằng chứng mã nguồn V387:** Cả hai tệp giữ nguyên SHA-256 từ V386.
- **Nguyên nhân gốc (Root Cause):** Chưa cập nhật hai script legacy V345/V376 theo các sửa đổi của nhánh V365.
- **Tác động:** Chạy đối chứng qua các entrypoint này vẫn gặp lỗi warmup RF `262.5 mW`, thiếu `radio_idle_baseline_j`, khóa `steps <= 1000` và thiếu checkpoint/resume.

---

## DANH SÁCH BÁC BỎ (ARBITER_REJECTED / FALSE POSITIVES)

### [Y2-R01] Bác bỏ một phần khẳng định `neighbor82_production_metrics` bị xóa trắng bởi `world.auto_reset_gpu()`
- **Nguồn phát hiện:** Agent A (`Y2-A-06`) + Agent B (`Y2-B-06`)
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:50-60, 97-105, 125-144`; `scripts/gpu/train_one_hop_power_v365.py:463`
- **Bằng chứng bác bỏ trên mã nguồn V387:** `metrics_v313.py` giữ nguyên SHA-256 từ V386; `read_neighbor82_production_metrics_v381` đọc các bộ đếm tích lũy xuyên episode (`v313_gcs_offered_total`, `v313_gcs_received_total`, `v313_completed_episodes`, v.v.) đã được `reset_v67` cộng dồn **trước khi** reset thanh ghi per-episode. Do đó các chỉ số `completed_*` và `all_at_stop_*` không bị xóa bởi `world.auto_reset_gpu()`. Chỉ có snapshot `result['neighbor82_gcs_metrics']` (dòng `462`) và lỗi gán `None` toàn đợt chạy khi 1 tập `cohort_invalid` (`one_hop_metrics_v387.py:52, 54`) là tồn tại thật — đã ghi nhận tại `Y2-C06`.

### [Y2-R02] Bác bỏ một phần khẳng định `precision.py` tăng `count["applied"] += 1` vô điều kiện kể cả khi bước tối ưu bị skip
- **Nguồn phát hiện:** Agent A (`Y2-A-13`)
- **Vị trí (File:Line trong V387):** `uav_network/algorithms/core/precision.py:112-121, 139-145`
- **Bằng chứng bác bỏ trên mã nguồn V387:** `precision.py` giữ nguyên SHA-256 từ V386: nhánh non-FP16 (`L112-121`) không có cơ chế skip bước, còn nhánh FP16 (`L139-145`) đã kiểm tra `if torch.isfinite(torch.stack(norms)).all():` trước khi gọi `scaler.step()` và tăng `count["applied"] += 1`. Phần lỗi thực sự (thiếu sàn dương cho `state["scale"]` ở `L156`) đã được ghi nhận tại `Y2-C21`.

### [Y2-R03] Bác bỏ một phần khẳng định `canonical_continuous.py` thiếu mask loại trừ UAV chết khỏi tổn thất actor/critic
- **Nguồn phát hiện:** Agent A (`Y2-A-12`)
- **Vị trí (File:Line trong V387):** `uav_network/algorithms/baselines/canonical_continuous.py:219-220, 247-255, 312, 403-405, 428-440, 451-455`
- **Bằng chứng bác bỏ trên mã nguồn V387:** `canonical_continuous.py` giữ nguyên SHA-256 từ V386 và đã triển khai đầy đủ `alive = (obs[:, i, 9] > 0.5)` trong `act_batch`/`update` của cả `CanonicalContinuousMATD3` lẫn `CanonicalContinuousMASAC`, đồng thời dùng `MaskedAdamV383` cho `alpha_opt`. Lỗi thiếu mask UAV chết chỉ nằm ở `vanilla.py` và `vanilla_masac.py` — đã ghi nhận tại `Y2-C25`.
