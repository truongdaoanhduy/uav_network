# NHẬT KÝ CÁC PHÁT HIỆN BỊ TRỌNG TÀI BÁC BỎ (FALSE POSITIVES) — V385

Tài liệu này tổng hợp đầy đủ mọi phát hiện bị Trọng tài độc lập (3rd-Agent Arbiter) bác bỏ toàn phần hoặc một phần trên 5 miền kiểm toán V385 (`W1`–`W5`), kèm bằng chứng mã nguồn V385 và bài báo gốc.

## Miền W1

## CÁC PHÁT HIỆN BỊ BÁC BỎ (`ARBITER_REJECTED`)

### [V385-W1-R01] Bác bỏ nhánh con trong `W1-B-07` (Agent B): cáo buộc `v380_neighbor82_schema.py` chấp nhận `learning_starts_transitions > envs * steps` cho tới lúc chạy trainer
- **Trạng thái thẩm định:** `ARBITER_REJECTED (False Positive)` *(chỉ bác bỏ nhánh con này; phần `legacy_ls >= steps` và thiếu kiểm tra `batch_size > envs * steps` của `W1-B-07` vẫn đúng và đã được xác nhận trong `V385-W1-C14`)*
- **ID nguồn:** Agent B (`W1-B-07`)
- **Bằng chứng bác bỏ trực tiếp từ mã nguồn V385 (`scripts/gpu/v380_neighbor82_schema.py:58-60`):**
```python
58:     if (raw['updates_per_step'] > 0 and
59:             raw['learning_starts_transitions'] > raw['envs']*raw['steps']):
60:         raise ValueError('V380 warmup exceeds available transitions')
```
- **Lý do bác bỏ:** `parse_v380_neighbor82_pilot_config` **đã chặn** `learning_starts_transitions > raw['envs'] * raw['steps']` ngay tại bước parse JSON ở dòng 58–60.

## Miền W2

## CÁC PHÁT HIỆN BỊ BÁC BỎ (ARBITER_REJECTED)

Không có phát hiện nào bị bác bỏ hoàn toàn (0 Full False Positive). Tuy nhiên, Trọng tài ghi nhận **2 khẳng định phụ bị bác bỏ một phần (Partial False Positive)** sau khi kiểm chứng trực tiếp mã nguồn V385:

1. **Bác bỏ một phần từ `W2-A-02` (Agent A) — Khẳng định `neighbor82_production_metrics` bị xóa sạch bởi `world.auto_reset_gpu()`:**
   - **Phán quyết:** `ARBITER_REJECTED (Partial False Positive)`
   - **Bằng chứng phản bác trong V385:** Kiểm tra trực tiếp `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:50-60, 97-105, 125-144` cho thấy `read_neighbor82_production_metrics_v381` đọc các bộ đếm tích lũy xuyên episode (`v313_gcs_offered_total`, `v313_gcs_received_total`, `v313_gcs_delays_total_us`, `v313_completed_episodes`, v.v.) đã được `reset_v67` cộng dồn **trước khi** reset thanh ghi per-episode. Do đó, các trường `completed_*` và `all_at_stop_*` trong `summary['neighbor82_production_metrics']` **không bị xóa** bởi `world.auto_reset_gpu()` (chỉ có các trường `active_episode_*` về `0` cho những world vừa reset). Chỉ có `summary['neighbor82_gcs_metrics']` (`metrics_v312.py`) mới thực sự bị mất dữ liệu per-episode như Agent B (`W2-B-02`) đã phân tích chính xác và đã được ghi nhận tại `V385-W2-C02`.

2. **Bác bỏ một phần từ `W2-A-13` (Agent A) — Khẳng định `precision.py` tăng `count["applied"] += 1` vô điều kiện kể cả khi `scaler.step()` bỏ qua bước cập nhật:**
   - **Phán quyết:** `ARBITER_REJECTED (Partial False Positive)`
   - **Bằng chứng phản bác trong V385:** Kiểm tra trực tiếp `uav_network/algorithms/core/precision.py:139-145` cho thấy trước khi gọi `scaler.step()` và tăng `count["applied"] += 1`, code đã kiểm tra `if torch.isfinite(torch.stack(norms)).all():` trên toàn bộ gradient đã `unscale_()`. Do đó mọi gradient chứa `NaN`/`Inf` đều rẽ sang nhánh `else:` (`count["skipped"] += 1`) thay vì rơi vào `count["applied"] += 1`. Phần lỗi thực sự còn lại của `W2-A-13` (nhánh `norm_reduction_overflow` ở L156 không có sàn dương cho `state["scale"]`) đã được xác nhận riêng tại `V385-W2-C14`.

## Miền W3

## CÁC PHÁT HIỆN BỊ BÁC BỎ (ARBITER_REJECTED)

### [V385-W3-R01] Bác bỏ cáo buộc `step_v316_masked_chunk` thiếu bước zero-out các bộ tích lũy airtime/energy (Agent A: `W3-A-17` #1)
- **Nguồn phát hiện:** Chỉ Agent A (`W3-A-17` #1 — `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v316_chunk.py:14-24`).
- **Kết luận trọng tài:** **`ARBITER_REJECTED (False Positive)`**
- **Bằng chứng bác bỏ từ mã nguồn V385:**
  1. **Đúng hợp đồng thiết kế của `step_v67`:** Kiểm tra trực tiếp `events_v67.py:433-446` (`step_v67`) và `events_v316_chunk.py:14-24` (`step_v316_masked_chunk`): cả hai kernel đều chỉ gọi trực tiếp `_step_v67_lane(e, s, dims, dur_us, max_ev, tx_p, cca_th, noise_w, snr_th)` và **đều dựa vào hợp đồng xóa bộ đệm từ phía host caller** (`runtime_v67.py`) trước mỗi bước mô phỏng. Việc `step_v316_masked_chunk` không tự zero-out bên trong kernel là hành vi nhất quán 100% với `step_v67`, không phải lỗi thiếu sót.
  2. **Không có caller sản xuất nào:** Kết quả `grep -rn "step_v316_masked_chunk"` trên toàn bộ mã nguồn V385 xác nhận **0 production callers**; hàm này chỉ được gọi duy nhất tại bài test tương đương `tests/test_v316_chunk_equivalence.py:29`.

## Miền W4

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

## Miền W5

## CÁC PHÁT HIỆN BỊ BÁC BỎ (ARBITER_REJECTED)

- **Tổng số phát hiện bị bác bỏ (`ARBITER_REJECTED (False Positive)`):** **0**  
  *(Toàn bộ 14 lỗi của Agent A và 17 lỗi của Agent B đều đã được Arbiter đối chiếu trực tiếp trên mã nguồn V385 và xác nhận là lỗi có thật; không có báo động giả.)*

### Lưu ý đối soát chéo giữa hai Agent (không làm sai lệch kết luận lỗi):
1. **Agent A đánh dấu nhầm 3 mục `FIX_REPRODUCED_CPU` là "đã sửa sạch"** trong bảng tổng hợp đầu báo cáo (`V382-V5-C15`, `V382-V5-C17`, `V382-V5-C18`) do chưa kiểm tra phần còn sót của bản vá V383 (`v383_control_lost_total` + 5 khóa `all_at_stop_*` trong `metrics_v313.py`, `_extra_swept_penalty_v306` trong `zhang_no_shield_v284.py`, và mẫu số `mean_p_hello_w`/`mean_p_data_w` trong `train_one_hop_power_v365.py`). Cả 3 điểm sót này đã được Agent B phát hiện và Arbiter xác minh độc lập thành `V385-W5-C15`, `V385-W5-C16`, `V385-W5-C17`.
2. **Agent B đánh dấu nhầm `V382-V5-C06` là đã đóng hoàn toàn** ở Mục 3, bỏ sót lỗi cắt ngọn `POWER_REF = 0.1 W` khi `max_learned_power_w < 0.1 W` và mặc định `0.5 W` ở các caller khác — đã được Agent A phát hiện và Arbiter xác minh thành `V385-W5-C13`.

