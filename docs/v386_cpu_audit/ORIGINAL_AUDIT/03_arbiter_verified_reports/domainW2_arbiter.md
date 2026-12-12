# BÁO CÁO TRỌNG TÀI ĐỘC LẬP (3RD-AGENT ARBITER) — V385 DOMAIN W2

**Phạm vi kiểm toán:** Active Neighbor82 Pipeline (`train_one_hop_power_v365.py`, `one_hop_world_v365.py`, `one_hop_episode_metrics_v383.py`, `one_hop_checkpoint_v383.py`, `one_hop_cli_v383.py`), MARL Core (`hybrid_matd3_v344.py`, `matd3/learner.py`, `masac/learner.py`, `models.py`, `action_utils.py`, `precision.py`, `schema.py`), Replay & Optimizer (`one_hop_replay_v383.py`, `hybrid_replay.py`, `masked_adam_v383.py`), Checkpointing (`checkpoints.py`), và Legacy/Baselines (`vanilla.py`, `vanilla_masac.py`, `train_joint_radio_v345.py`, `train_localobs_v376.py`).
**Nguồn đối chiếu (READ-ONLY):** `V385_FULL_SOURCE_ROOT_CAUSES_CPU_EVIDENCE_20261210/SOURCE`
**Báo cáo đầu vào:** `domainW2_agentA.md` (18 phát hiện) và `domainW2_agentB.md` (13 phát hiện).

---

## BẢNG TỔNG HỢP KẾT QUẢ TRỌNG TÀI

| Hạng mục | Số lượng | Chi tiết |
| :--- | :---: | :--- |
| Tổng phát hiện của Discovery Agent A | **18** | `W2-A-01` .. `W2-A-18` |
| Tổng phát hiện của Discovery Agent B | **13** | `W2-B-01` .. `W2-B-13` |
| Đồng thuận 2 Agent (`CONSENSUS_ACCEPTED`) | **9** | `V385-W2-C01` .. `V385-W2-C09` |
| Đơn lẻ được Trọng tài xác nhận (`ARBITER_CONFIRMED`) | **14** | `V385-W2-C10` .. `V385-W2-C23` (9 từ A, 5 từ B) |
| **Tổng lỗi duy nhất được xác nhận (Final Confirmed)** | **23** | **0 CRITICAL \| 11 HIGH \| 7 MEDIUM \| 5 LOW** |
| Bác bỏ hoàn toàn (`ARBITER_REJECTED` — Full FP) | **0** | Không có phát hiện nào sai hoàn toàn |
| Bác bỏ một phần (`ARBITER_REJECTED` — Partial FP) | **2** | Khẳng định phụ trong `W2-A-02` và `W2-A-13` |

### Phân bổ theo Mức độ, Reachability và Trạng thái V385

| Canonical ID | Nguồn A / B | Mức độ | Xác minh | Reachability | V385_Status | Prior_V382_ID |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `V385-W2-C01` | `W2-A-01` ↔ `W2-B-05` | HIGH | CONSENSUS_ACCEPTED | ACTIVE_NEIGHBOR82 | NEW_REGRESSION | NONE |
| `V385-W2-C02` | `W2-A-02`* ↔ `W2-B-02` | HIGH | CONSENSUS_ACCEPTED | ACTIVE_NEIGHBOR82 | BRAND_NEW_BUG | NONE |
| `V385-W2-C03` | `W2-A-03` ↔ `W2-B-03` | HIGH | CONSENSUS_ACCEPTED | ACTIVE_NEIGHBOR82 | INCOMPLETE_V385_FIX | V382-V2-C15 |
| `V385-W2-C04` | `W2-A-08` ↔ `W2-B-01`, `W2-B-05` | HIGH | CONSENSUS_ACCEPTED | ACTIVE_NEIGHBOR82 | INCOMPLETE_V385_FIX | V382-V2-C02, V382-V2-C05 |
| `V385-W2-C05` | `W2-A-06` ↔ `W2-B-06` | HIGH | CONSENSUS_ACCEPTED | ACTIVE_NEIGHBOR82 | BRAND_NEW_BUG | NONE |
| `V385-W2-C06` | `W2-A-09` ↔ `W2-B-08` | HIGH | CONSENSUS_ACCEPTED | SHARED_CORE | INCOMPLETE_V385_FIX | V382-V2-C08 |
| `V385-W2-C07` | `W2-A-10` ↔ `W2-B-09` | HIGH | CONSENSUS_ACCEPTED | SHARED_CORE | NEW_REGRESSION | NONE |
| `V385-W2-C08` | `W2-A-11`, `W2-A-12` ↔ `W2-B-12` | MEDIUM | CONSENSUS_ACCEPTED | LEGACY | OPEN_UNFIXED_FROM_V382 | V382-V2-C03, V382-V2-C09, V382-V2-C11 |
| `V385-W2-C09` | `W2-A-17` ↔ `W2-B-13` | MEDIUM | CONSENSUS_ACCEPTED | LEGACY | OPEN_UNFIXED_FROM_V382 | V382-V2-C02, V382-V2-C05, V382-V2-C15 |
| `V385-W2-C10` | `W2-A-04` | HIGH | ARBITER_CONFIRMED | ACTIVE_NEIGHBOR82 | NEW_REGRESSION | NONE |
| `V385-W2-C11` | `W2-A-05` | MEDIUM | ARBITER_CONFIRMED | ACTIVE_NEIGHBOR82 | OPEN_UNFIXED_FROM_V382 | V382-V2-C10 |
| `V385-W2-C12` | `W2-A-07` | MEDIUM | ARBITER_CONFIRMED | ACTIVE_NEIGHBOR82 | NEW_REGRESSION | NONE |
| `V385-W2-C13` | `W2-A-11` | MEDIUM | ARBITER_CONFIRMED | SHARED_CORE | BRAND_NEW_BUG | NONE |
| `V385-W2-C14` | `W2-A-13`* | LOW | ARBITER_CONFIRMED | SHARED_CORE | OPEN_UNFIXED_FROM_V382 | V382-V2-C14 |
| `V385-W2-C15` | `W2-A-14` | LOW | ARBITER_CONFIRMED | SHARED_CORE | OPEN_UNFIXED_FROM_V382 | NONE |
| `V385-W2-C16` | `W2-A-15` | MEDIUM | ARBITER_CONFIRMED | SHARED_CORE | INCOMPLETE_V385_FIX | V382-V2-C06 |
| `V385-W2-C17` | `W2-A-16` | LOW | ARBITER_CONFIRMED | SHARED_CORE | INCOMPLETE_V385_FIX | NONE |
| `V385-W2-C18` | `W2-A-18` | LOW | ARBITER_CONFIRMED | LEGACY | OPEN_UNFIXED_FROM_V382 | NONE |
| `V385-W2-C19` | `W2-B-04` | HIGH | ARBITER_CONFIRMED | ACTIVE_NEIGHBOR82 | INCOMPLETE_V385_FIX | V382-V2-C04 |
| `V385-W2-C20` | `W2-B-07` | MEDIUM | ARBITER_CONFIRMED | ACTIVE_NEIGHBOR82 | OPEN_UNFIXED_FROM_V382 | V382-V2-C16 |
| `V385-W2-C21` | `W2-B-09` | HIGH | ARBITER_CONFIRMED | SHARED_CORE | OPEN_UNFIXED_FROM_V382 | V382-V2-C01, V382-V2-C07 |
| `V385-W2-C22` | `W2-B-10` | HIGH | ARBITER_CONFIRMED | SHARED_CORE | BRAND_NEW_BUG | NONE |
| `V385-W2-C23` | `W2-B-11` | LOW | ARBITER_CONFIRMED | SHARED_CORE | BRAND_NEW_BUG | NONE |

*\*Ghi chú: `W2-A-02` và `W2-A-13` có một khẳng định phụ bị bác bỏ — xem chi tiết tại mục `## CÁC PHÁT HIỆN BỊ BÁC BỎ (ARBITER_REJECTED)`.*

---

## PHẦN 1: CÁC LỖI ĐỒNG THUẬN 2 AGENT (`CONSENSUS_ACCEPTED`)

### [V385-W2-C01] `mean_target_coverage` chia sai mẫu số `n = state['episodes']` khi có episode `targets == 0` và gây trôi lược đồ (schema drift)
- **Mức độ:** HIGH
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W2-A-01` ↔ `W2-B-05`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** NEW_REGRESSION
- **Prior_V382_ID:** NONE
- **Vị trí (File:Line trong V385):** `scripts/gpu/one_hop_episode_metrics_v383.py:19, 23-26, 34-39`

**Bằng chứng code trong V385:**
```python
# scripts/gpu/one_hop_episode_metrics_v383.py:19-39
cov = float(covered / targets) if targets else None
...
state['episodes'] += 1
state['return_sum'] += ret
state['length_sum'] += length
if cov is not None:
    state['coverage_sum'] += cov
...
def summarize_episode_metrics(state):
    n = int(state['episodes'])
    if n <= 0:
        return {'completed_episodes': 0}
    return {
        'completed_episodes': n,
        'mean_episode_return': float(state['return_sum'] / n),
        'mean_episode_length': float(state['length_sum'] / n),
        'mean_target_coverage': float(state['coverage_sum'] / n),
    }
```

**Nguyên nhân gốc:**
`one_hop_episode_metrics_v383.py` chỉ cộng dồn `state['coverage_sum']` khi `cov is not None` (tức `targets > 0`), nhưng không lưu biến đếm riêng `coverage_episodes` mà lại chia trực tiếp cho tổng số episode `n = state['episodes']`. Khi mọi episode có `targets == 0`, hàm vẫn trả về `'mean_target_coverage': 0.0` (thay vì `None`), tạo sai lệch ngữ nghĩa và schema drift giữa chế độ có mục tiêu và không có mục tiêu.

**Tác động định lượng / phản ví dụ:**
Nếu có 10 episode hoàn thành trong đó 6 episode có `targets > 0` đạt coverage `1.0` và 4 episode có `targets == 0` (`cov = None`), `mean_target_coverage` báo `6.0 / 10 = 0.60` thay vì `1.00` (sai lệch `-40%`). Với kịch bản không có target (`targets == 0` ở mọi episode), báo cáo ghi `mean_target_coverage = 0.0` thay vì `None`, dễ bị hiểu nhầm là policy thất bại hoàn toàn trong việc phủ mục tiêu.

---

### [V385-W2-C02] `read_neighbor82_gcs_metrics_v381` đọc sau `world.auto_reset_gpu()` làm mất sạch bộ đếm per-episode của các world vừa terminal
- **Mức độ:** HIGH
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W2-A-02` ↔ `W2-B-02`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** BRAND_NEW_BUG
- **Prior_V382_ID:** NONE
- **Vị trí (File:Line trong V385):** `scripts/gpu/train_one_hop_power_v365.py:395-400, 465-469`; `research/zhang_xue/src/zhang_xue/gpu/metrics_v312.py:22-73`

**Bằng chứng code trong V385:**
```python
# scripts/gpu/train_one_hop_power_v365.py:395-400
reset = torch.as_tensor(world.auto_reset_gpu(), device=dev, dtype=torch.bool)
...
# scripts/gpu/train_one_hop_power_v365.py:465-469
summary['neighbor82_gcs_metrics'] = read_neighbor82_gcs_metrics_v381(world.network)
summary['neighbor82_production_metrics'] = read_neighbor82_production_metrics_v381(world.network)
```
Trong `metrics_v312.py:35-48`, `_read_gcs_packet_metrics_common_v381` chỉ đọc trực tiếp các thanh ghi per-episode (`pdr_gcs_offered`, `pdr_gcs_received`, `stats_gcs_delivery_delay_us_v312`, `stats_gcs_delivery_bits_v312`, `stats_gcs_hops_v312`, `stats_control_generated_v312`).

**Nguyên nhân gốc:**
Ở bước cuối cùng của vòng huấn luyện (`step = end_step - 1`), `world.auto_reset_gpu()` chạy ngay trước khi vòng lặp kết thúc, xóa toàn bộ bộ đếm per-episode về `0` cho mọi world vừa đạt trạng thái terminal (`done=True`). Sau đó ở dòng 465, `read_neighbor82_gcs_metrics_v381(world.network)` mới được gọi để tổng hợp `summary['neighbor82_gcs_metrics']`. *(Lưu ý: `read_neighbor82_production_metrics_v381` ở dòng 466 đọc các thanh ghi tích lũy `v313_*` từ `reset_v67` nên các chỉ số `completed_*` của nó không bị xóa — xem mục Bác bỏ một phần cho `W2-A-02`.)*

**Tác động định lượng / phản ví dụ:**
Trong mọi bài chạy dừng đúng bội số của `max_steps` (ví dụ `steps=300` với `max_steps=300`, hoặc mọi world đều terminal đồng thời ở bước cuối), `auto_reset_gpu()` xóa sạch toàn bộ world về `t=0`. Kết quả là `summary['neighbor82_gcs_metrics']['rows']` báo `generated_to_gcs = 0`, `delivered_to_gcs = 0`, `pdr_percent_at_cutoff = None`, `mean_e2e_delay_ms = None`, làm vô hiệu hoàn toàn bảng kiểm toán GCS per-world ở cuối run.

---

### [V385-W2-C03] Trừ `idle_baseline` theo tổng cả đội bằng mask `active` đầu bước tạo thưởng ảo khi UAV chết giữa bước và miễn phí TX khi `idle_power_w > 0.625 W`
- **Mức độ:** HIGH
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W2-A-03` ↔ `W2-B-03`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** INCOMPLETE_V385_FIX
- **Prior_V382_ID:** V382-V2-C15
- **Vị trí (File:Line trong V385):** `scripts/gpu/train_one_hop_power_v365.py:260, 354-361`; `scripts/gpu/train_joint_radio_v345.py:66, 72-90`

**Bằng chứng code trong V385:**
```python
# scripts/gpu/train_one_hop_power_v365.py:260, 354-361
active = obs[..., 9] > 0.5
...
radio_idle_baseline_j = (
    active.to(torch.float32).sum(-1) * float(idle_power_w * world.params.dt_s)
    if idle_power_w > 0.0
    else None
)
reward = joint_radio_reward(
    ..., radio_energy_j=radio_e, radio_idle_baseline_j=radio_idle_baseline_j
)
```
```python
# scripts/gpu/train_joint_radio_v345.py:79-82
if radio_idle_baseline_j is not None:
    radio_energy_j = (radio_energy_j - radio_idle_baseline_j).clamp(min=0.0)
```

**Nguyên nhân gốc:**
1. `radio_idle_baseline_j` dùng mask `active` đo ở **đầu bước** (`obs[..., 9] > 0.5`), rồi cộng gộp toàn đội (`sum(-1)`) trước khi trừ khỏi tổng năng lượng radio toàn đội `radio_energy_j`. Nếu một UAV chết giữa bước (do hết pin hoặc va chạm), năng lượng nghe nền (`radio_listen`) thực tế của nó bằng `0` (hoặc nhỏ hơn `idle_power_w * dt_s`), nhưng `idle_baseline` vẫn trừ trọn `idle_power_w * dt_s` vào tổng đội. Phần dư này bù trừ trực tiếp vào chi phí phát TX/RX của các UAV còn sống khác.
2. Khi cấu hình `idle_power_w` lớn hơn công suất RX/listen nền thực tế (ví dụ `idle_power_w > 0.625 W`), phần dư `idle_baseline` cho phép UAV phát TX miễn phí vì `(radio_energy_j - radio_idle_baseline_j).clamp(min=0.0)` cắt toàn bộ phần vượt về `0`.

**Tác động định lượng / phản ví dụ:**
Với `idle_power_w = 1.0 W`, `dt_s = 0.2 s` (`0.2 J/UAV/bước`) và trọng số phạt năng lượng `radio_weight = 10.0`: khi 1 UAV chết ngay đầu bước, đội được hưởng khoản bù trừ dư `0.2 J`, tương đương thưởng ảo lên tới `+2.0` điểm reward trong bước đó để che khuất năng lượng phát TX của các UAV đồng đội.

---

### [V385-W2-C04] Pha loãng `mean_p_hello_w`/`mean_p_data_w` bởi UAV chết, quên nhân `dt_s` trong `active_uav_seconds`, và trễ 1 bước `prior_hello`/`prior_data`
- **Mức độ:** HIGH
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W2-A-08` ↔ `W2-B-01`, `W2-B-05`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** INCOMPLETE_V385_FIX
- **Prior_V382_ID:** V382-V2-C02, V382-V2-C05
- **Vị trí (File:Line trong V385):** `scripts/gpu/train_one_hop_power_v365.py:260-269, 318-319, 401-402, 455-456`

**Bằng chứng code trong V385:**
```python
# scripts/gpu/train_one_hop_power_v365.py:260-269, 318-319
active = obs[..., 9] > 0.5
p_hello = torch.where(active, p_hello, torch.full_like(p_hello, POWER_MIN))
p_data = torch.where(active, p_data, torch.full_like(p_data, POWER_MIN))
...
p_hello_sum += float(p_hello.mean().item())
p_data_sum += float(p_data.mean().item())
active_uav_seconds += float(active.to(torch.float32).sum().item())
...
# Dòng 401-402 (cập nhật prior cho bước kế tiếp bằng `active` tiền bước):
prior_hello = torch.where(reset[:, None], torch.full_like(prior_hello, POWER_REF), p_hello)
prior_data = torch.where(reset[:, None], torch.full_like(prior_data, POWER_REF), p_data)
```

**Nguyên nhân gốc:**
Ba lỗi gắn liền nhau trong cùng vòng lặp thu thập của `train_one_hop_power_v365.py`:
1. `p_hello.mean()` và `p_data.mean()` tính trung bình trên toàn bộ `W × N` UAV (bao gồm cả UAV đã chết bị ép về `POWER_MIN = 0.025 W`), thay vì chỉ chia trên số UAV sống `active.sum()`.
2. `active_uav_seconds` cộng dồn `active.sum()` (đơn vị UAV-steps) mà **quên nhân `world.params.dt_s`**, khiến biến mang tên `*_seconds` bị sai đơn vị vật lý.
3. Khi UAV chết **trong** bước `t` (tức `obs[..., 9] > 0.5` nhưng `next_obs[..., 9] <= 0.5`), `p_hello`/`p_data` vẫn giữ giá trị phát ở bước `t` và được gán thẳng vào `prior_hello`/`prior_data` cho bước `t+1` (trễ 1 bước so với trạng thái chết mới).

**Tác động định lượng / phản ví dụ:**
- Nếu 3/6 UAV chết và 3 UAV sống phát ở `0.10 W`, `mean_p_hello_w` báo `(3×0.10 + 3×0.025)/6 = 0.0625 W` (thấp hơn thực tế `-37.5%`).
- Với `dt_s = 0.2 s` (hoặc `0.1 s`), `active_uav_seconds` bị phóng đại đúng **`5×`** (hoặc **`10×`**), làm sai toàn bộ các chỉ số năng lượng chuẩn hóa theo UAV-giây.

---

### [V385-W2-C05] Chuỗi lỗi độ bền & tính tái lập trong `one_hop_checkpoint_v383.py` (crash đa GPU, thiếu `isfinite`, thiếu `random.seed`, kiểm tra khóa Warp mong manh)
- **Mức độ:** HIGH
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W2-A-06` ↔ `W2-B-06`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** BRAND_NEW_BUG
- **Prior_V382_ID:** NONE
- **Vị trí (File:Line trong V385):** `scripts/gpu/one_hop_checkpoint_v383.py:21-24, 37-42, 47-58, 66-87`; `scripts/gpu/train_one_hop_power_v365.py:131-132, 186-197`

**Bằng chứng code trong V385:**
```python
# scripts/gpu/one_hop_checkpoint_v383.py:21-24, 37-42, 47-58, 70-87
def _rng_state():
    return {
        'py': random.getstate(),
        'np': np.random.get_state(),
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
...
if saved['rng']['cuda'] is not None and torch.cuda.is_available():
    torch.cuda.set_rng_state_all(saved['rng']['cuda'])
...
# Lưu numpy MT19937 qua torch.from_numpy(uint32) và lưu thẳng model.state_dict() không check isfinite
# Kiểm tra khóa Warp cứng:
if arrays.keys() != saved['world'].keys():
    raise ValueError('World checkpoint keys mismatch')
```
Và trong `train_one_hop_power_v365.py:131-132`: chỉ gọi `torch.manual_seed(seed)` và `np.random.seed(seed)` (không gọi `random.seed(seed)`).

**Nguyên nhân gốc:**
1. Lưu/khôi phục `torch.cuda.get_rng_state_all()` buộc số lượng GPU lúc resume phải khớp tuyệt đối với lúc save; chỉ cần train trên máy 2×T4 (Kaggle) rồi resume trên máy 1 GPU sẽ ném `RuntimeError` trong `set_rng_state_all`.
2. Không kiểm tra `torch.isfinite(v).all()` cho trọng số model trước khi ghi đè checkpoint (khác với `checkpoints.py:22-24`), có nguy cơ ghi đè checkpoint tốt bằng weights `NaN`/`Inf`.
3. `train_one_hop_power_v365.py` không khởi tạo `random.seed(seed)` ban đầu dù checkpoint có lưu/khôi phục `py` RNG, làm mất tính tái lập đầu run nếu bất kỳ thành phần Python nào dùng `random`.
4. Kiểm tra bằng `arrays.keys() != saved['world'].keys()` rất dễ gãy nếu bất kỳ mảng Warp nào được cấp phát lười (lazy allocation) ở bước sau so với thời điểm khởi tạo world mới.

**Tác động định lượng / phản ví dụ:**
Resume một checkpoint lưu từ môi trường 2 GPU trên môi trường 1 GPU (hoặc CPU→GPU) làm crash ngay lập tức với `IndexError` / `RuntimeError` ở `torch.cuda.set_rng_state_all()`. Nếu training gặp `NaN` ở bước cuối trước khi lưu, checkpoint bị nhiễm `NaN` sẽ ghi đè thành công mà không báo lỗi.

---

### [V385-W2-C06] `MASAC` không mask UAV chết trong `_sample()` / `update_actor()` và để `log_alpha` không kẹp biên
- **Mức độ:** HIGH
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W2-A-09` ↔ `W2-B-08`)
- **Reachability:** SHARED_CORE
- **V385_Status:** INCOMPLETE_V385_FIX
- **Prior_V382_ID:** V382-V2-C08
- **Vị trí (File:Line trong V385):** `uav_network/algorithms/masac/learner.py:54-55, 91-109, 281-298, 378-396, 411-434`

**Bằng chứng code trong V385:**
```python
# uav_network/algorithms/masac/learner.py:54-55 (không clamp log_alpha sau step)
self.log_alpha_continuous = nn.Parameter(torch.full((n,), math.log(a.initial_alpha), device=self.device))
self.log_alpha_discrete = nn.Parameter(torch.full((n,), math.log(a.initial_alpha), device=self.device))

# Dòng 91-109 (_sample không mask probs/logs cho UAV chết obs[:, 9] <= 0.5)
# Dòng 378-396 (update_actor):
loss = (alpha_c * log_c - alpha_d * hd - q_min).mean()
```
Khi `mask_aware=False` (hoặc tại các hàng UAV chết), `hd` và `td` vẫn được tính trung bình trên toàn bộ batch `B` thay vì chỉ trên các mẫu UAV đang sống (`obs[:, i, 9] > 0.5`).

**Nguyên nhân gốc:**
1. `_sample()` trả về `probs`, `log_probs`, `log_c` cho cả các UAV đã chết (`obs[:, 9] <= 0.5`) mà không nhân mask sống, khiến giá trị entropy và log-prob của UAV chết lọt vào mục tiêu Bellman (`update_critic`) và hàm mất mát actor (`update_actor`).
2. `update_actor()` và bước cập nhật `alpha_d` trung bình hóa trên toàn bộ `B` hàng kể cả UAV chết; khi tỷ lệ UAV chết cao và `mask_aware=False`, mẫu chết có entropy `0` kéo gradient của `log_alpha_discrete` lệch hướng (thậm chí đảo dấu).
3. `log_alpha_continuous` và `log_alpha_discrete` hoàn toàn không được kẹp biên (`clamp_`) như `VanillaMASAC` (`LOG_ALPHA_MIN`/`LOG_ALPHA_MAX`), dễ gây tràn số `exp()` trong FP16/FP32.

**Tác động định lượng / phản ví dụ:**
Nếu 50% mẫu trong batch là UAV chết (chỉ có 1 hành động `SILENT`, entropy `hd = 0`) trong khi `td > 0` (`mask_aware=False`), hiệu `(td - hd)` luôn dương trên 50% mẫu chết, tạo lực đẩy giả liên tục tăng `alpha_d` ngay cả khi các UAV sống đã có entropy cao hơn mục tiêu; nếu `log_alpha > 11.1` dưới FP16 AMP, `exp(log_alpha)` lập tức tràn thành `Inf`.

---

### [V385-W2-C07] `RolloutBatchNorm1d` cập nhật thống kê BN nhiều lần mỗi bước `update_actor` và Polyak `lerp_` gây trễ EMA bậc hai
- **Mức độ:** HIGH
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W2-A-10` ↔ `W2-B-09`)
- **Reachability:** SHARED_CORE
- **V385_Status:** NEW_REGRESSION
- **Prior_V382_ID:** NONE
- **Vị trí (File:Line trong V385):** `uav_network/algorithms/matd3/learner.py:337-350, 420-450`; `uav_network/algorithms/core/models.py:14-27`

**Bằng chứng code trong V385:**
```python
# uav_network/algorithms/core/models.py:22-27
def forward(self, input):
    if self.track_running_stats and not torch.is_grad_enabled():
        return F.batch_norm(input, self.running_mean, self.running_var,
                            self.weight, self.bias, training=False, ...)
    return super().forward(input)
```
```python
# uav_network/algorithms/matd3/learner.py:337-350 (vòng lặp qua N agents khi grad đang bật)
# Mỗi lần gọi actor(obs), actor.output_regularization(obs), actor.pre_tanh_penalty(obs)
# đều đi qua encoder có RolloutBatchNorm1d khi torch.is_grad_enabled() == True!
# Và dòng 437-448 (update_targets):
# Polyak lerp_ trên cả running_mean và running_var của target actor/critic BN!
```

**Nguyên nhân gốc:**
1. `RolloutBatchNorm1d` chỉ đóng băng cập nhật `running_mean`/`running_var` khi `not torch.is_grad_enabled()`. Trong `update_actor()`, cùng một actor đi qua `forward()` để tính hành động, rồi lại đi qua `encoder` trong `output_regularization()` và/hoặc `pre_tanh_penalty()` trong cùng một bước cập nhật — mỗi lần đều đang bật grad, làm mutating BN stats `2×–3×` lần (và lên tới `7×–8×` lần nếu `share_actor_parameters=True` lặp qua `N=6` UAV + regularization!).
2. Trong `update_targets()` (`L437-448`), `target_actor` / `target_critic` cập nhật `running_mean` và `running_var` bằng Polyak `lerp_(..., tau)` (với `tau = 0.005`), xếp chồng một lớp EMA thứ hai lên trên EMA vốn có của BN (`momentum = 0.1`).

**Tác động định lượng / phản ví dụ:**
Với `tau = 0.005` và `bn_momentum = 0.1`, sau 200 bước cập nhật, `running_var` của mạng target bị trễ theo EMA bậc hai tới **`15.86×`** so với phân phối batch hiện tại, gây lệch chuẩn hóa nghiêm trọng giữa `actor` và `target_actor` khi bootstrap Q-value trong MATD3 bật `batch_norm`.

---

### [V385-W2-C08] Bộ baseline `VanillaMATD3` / `VanillaMASAC` / `GPUHybridReplayBuffer` chưa đồng bộ các bản vá V383/V385
- **Mức độ:** MEDIUM
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W2-A-11`, `W2-A-12` ↔ `W2-B-12`)
- **Reachability:** LEGACY
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V2-C03, V382-V2-C09, V382-V2-C11
- **Vị trí (File:Line trong V385):** `uav_network/algorithms/baselines/vanilla.py:94-103, 123-131, 174-189, 297-354`; `uav_network/algorithms/baselines/vanilla_masac.py:46-78, 128, 137-198`

**Bằng chứng code trong V385:**
- `vanilla.py:341-343` & `vanilla_masac.py:164-168`: thay thế hành động của **toàn bộ `N` UAV cùng lúc** trong `actor_loss` (`q1_only(state, pred_cont, pred_disc)`) thay vì counterfactual per-agent (thay thế từng agent `i` và giữ hành động replay của các agent `j != i`).
- `vanilla.py:298-354` & `vanilla_masac.py:131-198`: không có bất kỳ mask `alive = (obs[..., 9] > 0.5)` nào trong `act()`, `critic_loss`, `actor_loss`, hay `alpha_loss`; không chiếu vector vận tốc XY lên đĩa đơn vị; `clip_grad_norm_` không truyền `error_if_nonfinite=True`.
- `vanilla_masac.py:128, 182-188`: dùng `torch.optim.Adam([self.log_alpha_c, self.log_alpha_d], ...)` thay vì `MaskedAdamV383`, nên khi `multi_opt.sum() == 0`, `log_alpha_d.grad == 0` nhưng momentum `m_t` của Adam vẫn tiếp tục làm trôi `log_alpha_d`.
- `vanilla.py:94-97, 124-131`: `GPUHybridReplayBuffer` ép `obs`/`next_obs`/`state`/`next_state` xuống `torch.float16` (làm giảm độ chính xác vị trí/tọa độ/pin).

**Nguyên nhân gốc:**
Các bản sửa lỗi V383/V385 (`MaskedAdamV383`, alive-masking, counterfactual update, FP32 replay, XY disk projection) chỉ được áp dụng cho `HybridMATD3V344` và một phần cho `CanonicalContinuous*`, bỏ quên toàn bộ nhánh `vanilla.py` và `vanilla_masac.py`.

**Tác động định lượng / phản ví dụ:**
So sánh đối chứng (ablation/baseline) giữa `HybridMATD3V344` và `VanillaMATD3`/`VanillaMASAC` sẽ bị sai lệch hệ thống do `Vanilla*` vẫn dính đồng thời lỗi credit assignment (`N`-agent replacement), trôi `alpha_d` khi không có nút đa lựa chọn, và lượng tử hóa FP16 observation.

---

### [V385-W2-C09] Pipeline `train_joint_radio_v345.py` chưa nhận các bản vá V383/V385 (warmup RF=0.0, thiếu `radio_idle_baseline_j`, khóa `steps <= 1000`, replay list 4096)
- **Mức độ:** MEDIUM
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W2-A-17` ↔ `W2-B-13`)
- **Reachability:** LEGACY
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V2-C02, V382-V2-C05, V382-V2-C15
- **Vị trí (File:Line trong V385):** `scripts/gpu/train_joint_radio_v345.py:105, 138-144, 156, 189-197, 261-262`

**Bằng chứng code trong V385:**
- `L105`: giữ cứng giới hạn `steps <= 1000`.
- `L138-144`: giai đoạn warmup dùng `cont *= (obs[..., 9:10] > 0.5)`, ép đầu công suất RF của UAV chết về `0.0` (tương ứng `262.5 mW` thay vì `-1.0 = 25 mW`).
- `L156`: gọi `joint_radio_reward(...)` không truyền `radio_idle_baseline_j`.
- `L189-197`: lưu replay trong Python `list` giới hạn cứng `4096` phần tử (thay vì `OneHopReplayV383`).
- `L261-262`: tính trung bình công suất bị pha loãng bởi UAV chết.

**Nguyên nhân gốc:**
Toàn bộ các bản vá V383/V385 chỉ được tích hợp vào `train_one_hop_power_v365.py`, bỏ lại `train_joint_radio_v345.py` ở trạng thái V382 cũ.

**Tác động định lượng / phản ví dụ:**
Bất kỳ thử nghiệm nào chạy qua `train_joint_radio_v345.py` sẽ lặp lại đầy đủ các lỗi đã biết từ V382: UAV chết ghi nhận `262.5 mW` trong warmup, tràn bộ nhớ/quên dữ liệu sớm sau 4096 bước, và sai hàm reward năng lượng.

---

## PHẦN 2: CÁC LỖI ĐƠN LẺ ĐƯỢC TRỌNG TÀI XÁC NHẬN ĐỘC LẬP (`ARBITER_CONFIRMED`)

### [V385-W2-C10] Lệch miền chuẩn hóa công suất `_normalize_prior_power_v385` giữa observation (`max_learned_power_w`) và critic action (`0.5 W`), kèm bão hòa `POWER_REF`
- **Mức độ:** HIGH
- **Trạng thái xác minh:** ARBITER_CONFIRMED (`W2-A-04`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** NEW_REGRESSION
- **Prior_V382_ID:** NONE
- **Vị trí (File:Line trong V385):** `scripts/gpu/train_joint_radio_v345.py:30-40`; `scripts/gpu/train_one_hop_power_v365.py:71, 150, 203, 319, 401-402`; `uav_network/algorithms/baselines/hybrid_matd3_v344.py:57, 122-128`

**Bằng chứng code trong V385:**
```python
# scripts/gpu/train_joint_radio_v345.py:30-40
def _normalize_prior_power_v385(power_w, max_power_w):
    span = max(float(max_power_w) - POWER_MIN, 1e-6)
    return (2.0 * (power_w - POWER_MIN) / span - 1.0).clamp(-1.0, 1.0)
```
Trong `train_one_hop_power_v365.py`, observation dùng `_normalize_prior_power_v385(prior_hello, max_learned_power_w)` (miền `[0.025, max_learned_power_w]`), đồng thời lúc reset gán `prior_hello = prior_data = POWER_REF = 0.1 W`. Trong khi đó, `hybrid_matd3_v344.py:57, 122-128` vẫn ánh xạ hành động công suất thực thi (lưu vào replay và đưa vào critic) trên miền `[0.025, 0.5]`.

**Nguyên nhân gốc:**
Bản vá V385 thay đổi công thức chuẩn hóa `prior_hello`/`prior_data` trong observation theo `max_learned_power_w`, nhưng không đồng bộ lại miền ánh xạ action trong `HybridMATD3V344` cũng như hằng số reset `POWER_REF = 0.1 W`.

**Tác động định lượng / phản ví dụ:**
Khi `max_learned_power_w = 0.10 W`: hành động phát ở `0.10 W` có tọa độ action trong critic là `2*(0.10 - 0.025)/(0.5 - 0.025) - 1 = -0.684`, nhưng ở bước kế tiếp lại xuất hiện trong observation với giá trị `+1.000`. Nếu `max_learned_power_w < 0.10 W` (ví dụ `0.08 W`), ngay cả trạng thái reset `POWER_REF = 0.10 W` cũng bị kẹp bão hòa thành `+1.0`, phá vỡ tính nhất quán giữa biểu diễn trạng thái và hành động.

---

### [V385-W2-C11] Chiếu hình vuông lên đĩa đơn vị gây dồn `21.46%` mẫu warmup lên biên, lệch co hướng tâm khi target smoothing và lãng phí `model.act()`
- **Mức độ:** MEDIUM
- **Trạng thái xác minh:** ARBITER_CONFIRMED (`W2-A-05`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V2-C10
- **Vị trí (File:Line trong V385):** `scripts/gpu/train_one_hop_power_v365.py:217-230`; `uav_network/algorithms/baselines/hybrid_matd3_v344.py:110-120, 157-159, 228-231`

**Bằng chứng code trong V385:**
- `train_one_hop_power_v365.py:217-230`: luôn gọi `model.act(...)` kể cả trong pha warmup (sau đó mới ghi đè bằng hành động ngẫu nhiên), và sinh vận tốc XY đều trên hình vuông `[-1, 1]^2` rồi chiếu bán kính xuống đĩa đơn vị `r <= 1`.
- `hybrid_matd3_v344.py:228-231`: trong target policy smoothing, nhiễu Gaussian được cộng vào vector trên đĩa rồi chiếu lại vào đĩa `r <= 1`, tạo thiên lệch hướng tâm (inward radial bias) ở gần biên `r = 1`.

**Nguyên nhân gốc:**
Chiếu `v / max(1, ||v||)` từ hình vuông `[-1, 1]^2` lên hình tròn đơn vị nén toàn bộ 4 góc hình vuông (diện tích `4 - pi`) lên đúng đường tròn biên `r = 1`. Đồng thời `model.act()` chạy dư thừa ở mọi bước warmup dù kết quả bị vứt bỏ.

**Tác động định lượng / phản ví dụ:**
Tỷ lệ mẫu warmup bị dồn cứng lên biên tốc độ cực đại `||v|| = 1` là `(4 - pi) / 4 = 21.46%`, thay vì phân bố đều trên đĩa (`sqrt(u), theta`). Ngoài ra, mỗi bước warmup chạy thêm một lượt forward mạng actor không cần thiết.

---

### [V385-W2-C12] `--replay-capacity` bị loại khỏi danh sách cờ `operational` nên bị từ chối khi dùng `--config`, buộc cấp phát `500,000` transitions trước kiểm tra `start_step >= end_step`
- **Mức độ:** MEDIUM
- **Trạng thái xác minh:** ARBITER_CONFIRMED (`W2-A-07`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** NEW_REGRESSION
- **Prior_V382_ID:** NONE
- **Vị trí (File:Line trong V385):** `scripts/gpu/one_hop_cli_v383.py:129-144`; `scripts/gpu/train_one_hop_power_v365.py:53, 152, 198-199`

**Bằng chứng code trong V385:**
- `one_hop_cli_v383.py:129-144`: tập `operational` cho phép ghi đè cùng `--config` không chứa `'replay_capacity'`, nên truyền `--config ... --replay-capacity 4096` sẽ bị CLI từ chối bằng `ValueError`.
- `train_one_hop_power_v365.py:53, 152, 198-199`: `replay = OneHopReplayV383(capacity=replay_capacity, ...)` (mặc định `500,000`) được cấp phát **trước** kiểm tra `if start_step >= end_step:`.

**Nguyên nhân gốc:**
Phân loại sai `--replay-capacity` là cờ siêu tham số học thay vì cờ vận hành/bộ nhớ (hoặc không có trong schema config pilot), cộng với thứ tự khởi tạo cấp phát buffer trước khi kiểm tra xem run đã hoàn tất hay chưa.

**Tác động định lượng / phản ví dụ:**
Ngay cả một cấu hình pilot chỉ chạy 16 bước (hoặc resume một checkpoint đã chạy đủ `start_step == end_step`) vẫn buộc phải cấp phát trước toàn bộ `500,000` transitions (~`2.31 GB` bộ nhớ), dễ gây OOM không đáng có trên máy CPU/GPU bộ nhớ thấp.

---

### [V385-W2-C13] `MaskedAdamV383` lập chỉ mục mask theo `id(p)`, không xóa mask sau `step()`, và không lưu mask trong `state_dict()`
- **Mức độ:** MEDIUM
- **Trạng thái xác minh:** ARBITER_CONFIRMED (`W2-A-11`)
- **Reachability:** SHARED_CORE
- **V385_Status:** BRAND_NEW_BUG
- **Prior_V382_ID:** NONE
- **Vị trí (File:Line trong V385):** `uav_network/algorithms/core/masked_adam_v383.py:10-49`

**Bằng chứng code trong V385:**
```python
# uav_network/algorithms/core/masked_adam_v383.py:10-49
def set_masks(self, masks):
    self.masks = {id(p): m for p, m in zip(params, masks)}
...
# Trong step(): đọc self.masks.get(id(p)) nhưng không bao giờ clear self.masks sau khi xong step()
# Không override state_dict() / load_state_dict()
```

**Nguyên nhân gốc:**
Thiết kế lưu trạng thái mask ở dạng side-effect dictionary `self.masks` theo địa chỉ bộ nhớ `id(p)` thay vì truyền trực tiếp vào `step(masks=...)` hoặc tự xóa sau mỗi lần cập nhật.

**Tác động định lượng / phản ví dụ:**
Nếu bất kỳ caller nào gọi `optimizer.step()` ở một nhánh code mà quên gọi `set_masks(...)` trước đó, mask cũ từ bước `t-1` (ví dụ mask đóng băng một số agent đã chết ở batch trước) sẽ âm thầm áp dụng nhầm sang batch `t`, đóng băng oan các agent đang sống mà không có cảnh báo nào.

---

### [V385-W2-C14] `precision.py` giảm `state["scale"]` trong nhánh `norm_reduction_overflow` không có sàn dương, có thể underflow về `0.0`
- **Mức độ:** LOW
- **Trạng thái xác minh:** ARBITER_CONFIRMED (`W2-A-13` — phần sàn dương; xem phần bác bỏ `applied += 1` ở Mục Bác bỏ)
- **Reachability:** SHARED_CORE
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V2-C14
- **Vị trí (File:Line trong V385):** `uav_network/algorithms/core/precision.py:55, 152-159`

**Bằng chứng code trong V385:**
```python
# uav_network/algorithms/core/precision.py:55, 152-159
if scale <= 0:
    raise ValueError(...)
...
# Nhánh norm_reduction_overflow:
state["scale"] = before * state["backoff_factor"]
```

**Nguyên nhân gốc:**
Khi `norm_reduction_overflow` xảy ra liên tiếp, `state["scale"]` liên tục bị nhân với `backoff_factor` (`0.5`) mà không có chặn dưới (như `max(min_scale, ...)` hoặc `1.0`). Sau nhiều lần tràn liên tiếp trong FP32/FP64, `state["scale"]` underflow về đúng `0.0`.

**Tác động định lượng / phản ví dụ:**
Một khi `state["scale"]` chạm `0.0`, lần lưu/khôi phục hoặc kiểm tra `validate_precision_state()` tiếp theo sẽ lập tức ném `ValueError` (vì vi phạm điều kiện `scale <= 0` ở L55), đồng thời mọi loss nhân với `scale = 0.0` sẽ làm mất toàn bộ gradient trước khi crash.

---

### [V385-W2-C15] `HybridReplayBuffer.sample()` gọi `rows.pin_memory()` mỗi bước khi mặc định `UAV_HYBRID_PINNED_STAGING=0` và lệch ngữ nghĩa lấy mẫu có hoàn lại
- **Mức độ:** LOW
- **Trạng thái xác minh:** ARBITER_CONFIRMED (`W2-A-14`)
- **Reachability:** SHARED_CORE
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** NONE
- **Vị trí (File:Line trong V385):** `uav_network/algorithms/core/hybrid_replay.py:137-144, 167-177`; `uav_network/algorithms/core/one_hop_replay_v383.py:43`

**Bằng chứng code trong V385:**
```python
# uav_network/algorithms/core/hybrid_replay.py:137-144, 176-177
pinned_staging = (self.hot_device.type == "cuda" and
    os.environ.get("UAV_HYBRID_PINNED_STAGING", "0").strip().lower() in {"1", "true", "yes"})
...
indices = torch.randint(self.size, (batch_size,), generator=self.rng)
...
else:
    rows = rows.pin_memory().to(self.hot_device, non_blocking=True)
```
Trong khi đó, `one_hop_replay_v383.py:43` lấy mẫu **không hoàn lại** bằng `rng.choice(self.size, size=batch_size, replace=False)`.

**Nguyên nhân gốc:**
1. Mặc định `UAV_HYBRID_PINNED_STAGING="0"` khiến nhánh `else` ở L177 chạy trên mọi batch CUDA: mỗi field lại gọi `rows.pin_memory()`, kích hoạt `cudaHostAlloc` / `cudaFreeHost` lặp đi lặp lại trong hot loop (vốn là lời gọi đồng bộ hóa đắt đỏ của CUDA driver).
2. `HybridReplayBuffer` dùng `torch.randint` (có hoàn lại, cho phép trùng mẫu trong cùng minibatch), trong khi `OneHopReplayV383` dùng `replace=False`.

**Tác động định lượng / phản ví dụ:**
Với 8–10 trường tensor mỗi batch và hàng chục nghìn bước cập nhật, gọi `rows.pin_memory()` mỗi bước gây phân mảnh và nghẽn đồng bộ hóa host-memory đáng kể trên GPU, đi ngược lại mục tiêu tối ưu băng thông của chế độ hybrid.

---

### [V385-W2-C16] `MATD3._relaxed_destination` vẫn mask nhầm hành động hợp lệ khi `probs == 0` do underflow, và `target_actions()` vẫn dùng Gumbel ngẫu nhiên `tau=1.0`
- **Mức độ:** MEDIUM
- **Trạng thái xác minh:** ARBITER_CONFIRMED (`W2-A-15`)
- **Reachability:** SHARED_CORE
- **V385_Status:** INCOMPLETE_V385_FIX
- **Prior_V382_ID:** V382-V2-C06
- **Vị trí (File:Line trong V385):** `uav_network/algorithms/matd3/learner.py:100-107, 160, 169`

**Bằng chứng code trong V385:**
```python
# uav_network/algorithms/matd3/learner.py:100-107
def _relaxed_destination(self, probs, tau):
    # Đã sửa sang hard=True và FP32 clamp_min(1e-12), nhưng vẫn dùng:
    logits = torch.where(probs == 0, torch.full_like(probs, -1e9), probs.float().clamp_min(1e-12).log())
    return F.gumbel_softmax(logits, tau=tau, hard=True)
```
Và tại `L160, 169`: `target_actions()` tiếp tục gọi `_relaxed_destination(..., tau=1.0)` với nhiễu Gumbel ngẫu nhiên trong tính toán `target_q`.

**Nguyên nhân gốc:**
1. Dùng `probs == 0` làm dấu hiệu nhận biết hành động bị mask (thay vì truyền `mask` boolean tường minh) là không an toàn số học: khi actor có một hành động hợp lệ với `delta_logit <= -18` dưới FP16 (hoặc rất âm dưới FP32), `softmax` làm tròn `probs` về `0.0` và nhánh `probs == 0` gán cứng `-1e9`, vĩnh viễn cấm hành động hợp lệ đó.
2. Trong TD3/MATD3, target discrete action dùng Gumbel-Softmax `tau=1.0` bơm phương sai nhiễu rời rạc lớn vào mục tiêu Bellman thay vì deterministic argmax có kiểm soát.

**Tác động định lượng / phản ví dụ:**
Nếu một nút đích hợp lệ có logit nhỏ hơn nút tốt nhất `18.5` dưới FP16, `exp(-18.5)` underflow thành `0.0`, khiến `_relaxed_destination` gán `-1e9` và triệt tiêu hoàn toàn xác suất khám phá/hồi phục của hành động hợp lệ đó.

---

### [V385-W2-C17] `schema.py` chặn `masac.critic_batch_norm=True` nhưng âm thầm cho phép `masac.actor_batch_norm=True` dù `HybridActor` không hỗ trợ
- **Mức độ:** LOW
- **Trạng thái xác minh:** ARBITER_CONFIRMED (`W2-A-16`)
- **Reachability:** SHARED_CORE
- **V385_Status:** INCOMPLETE_V385_FIX
- **Prior_V382_ID:** NONE
- **Vị trí (File:Line trong V385):** `uav_network/algorithms/configuration/schema.py:140-141`; `uav_network/algorithms/masac/learner.py:48-49`; `uav_network/algorithms/core/models.py:64-74`

**Bằng chứng code trong V385:**
- `schema.py:140-141`: `validate()` chỉ kiểm tra và ném lỗi khi `self.masac.critic_batch_norm` là `True`, bỏ qua `self.masac.actor_batch_norm`.
- `models.py:65-70`: `HybridActor.__init__(..., layer_norm=False, activation="relu")` hoàn toàn không nhận tham số `batch_norm`.
- `masac/learner.py:48-49`: khởi tạo `HybridActor` không truyền `batch_norm`, nên cờ `masac.actor_batch_norm=True` bị phớt lờ hoàn toàn (silent no-op).

**Nguyên nhân gốc:**
Cập nhật ràng buộc kiểm tra trong `LearnerConfig.validate()` mới chỉ xử lý `critic_batch_norm` mà quên khóa `actor_batch_norm` tương ứng.

**Tác động định lượng / phản ví dụ:**
Thử nghiệm ablation bật `masac.actor_batch_norm=True` sẽ chạy thành công nhưng thực chất kiến trúc mạng y hệt `actor_batch_norm=False`, tạo kết quả thực nghiệm đánh lừa (silent no-op).

---

### [V385-W2-C18] Wrapper `train_localobs_v376.py` vẫn bị khóa `steps <= 1000` và không chuyển tiếp `replay_capacity`, checkpoint hay resume
- **Mức độ:** LOW
- **Trạng thái xác minh:** ARBITER_CONFIRMED (`W2-A-18`)
- **Reachability:** LEGACY
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** NONE
- **Vị trí (File:Line trong V385):** `scripts/gpu/train_localobs_v376.py:20-26, 58-62, 65-73`

**Bằng chứng code trong V385:**
- `L20-26`: vẫn giữ kiểm tra `steps <= 1000`.
- `L58-62, 65-73`: giữ tham số `learning_starts` cũ và không chuyển tiếp `replay_capacity`, `checkpoint_every`, `checkpoint_path`, `resume_from` xuống hàm huấn luyện bên dưới.

**Nguyên nhân gốc:**
Script wrapper `train_localobs_v376.py` chưa được cập nhật chữ ký hàm (signature) sau khi các tính năng V383/V385 được thêm vào `train_one_hop_power_v365.py`.

**Tác động định lượng / phản ví dụ:**
Không thể chạy huấn luyện dài hạn (>1000 bước) hoặc lưu/resume checkpoint thông qua entrypoint `train_localobs_v376.py`.

---

### [V385-W2-C19] Các khiếm khuyết còn tồn đọng trong `HybridMATD3V344` (thiếu regularization cho discrete logits, Polyak update target actor khi `optimized_actors == 0`, siêu tham số cứng, 6 critic dư thừa)
- **Mức độ:** HIGH
- **Trạng thái xác minh:** ARBITER_CONFIRMED (`W2-B-04`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** INCOMPLETE_V385_FIX
- **Prior_V382_ID:** V382-V2-C04
- **Vị trí (File:Line trong V385):** `uav_network/algorithms/baselines/hybrid_matd3_v344.py:83, 88-89, 150, 298-300, 312, 330-334`; `scripts/gpu/train_one_hop_power_v365.py:217`

**Bằng chứng code trong V385:**
- `L298-300`: hạng tử phạt `reg` chỉ tính trên đầu ra liên tục (`pre_tanh`), hoàn toàn không điều chuẩn `discrete_logits`, khiến logits định tuyến dễ phình to và bão hòa gradient Gumbel-Softmax.
- `L312, 330-334`: khi mọi UAV đều chết trong batch (`optimized_actors == 0`), `actor_loss` bị gán `0.0` (thay vì `None`), và vòng Polyak update ở L330-334 vẫn chạy `target_actors.lerp_(actors, tau)`.
- `L83, 88-89, 150` & `train_one_hop_power_v365.py:217`: cố định `epsilon=0.3` không suy giảm (decay), và cứng `noise_std=0.1`, `lr=3e-4`, `gumbel_tau=1.0`.
- Khởi tạo `N=6` cặp twin critic độc lập dù cả 6 UAV học chung một hàm reward vô hướng duy nhất của cả đội `r`.

**Nguyên nhân gốc:**
Bản sửa V385 mới chỉ khắc phục một phần lỗi trong `HybridMATD3V344` (như alive-masking và `P_MIN`), nhưng để lại lỗi bão hòa discrete logits, logic rẽ nhánh khi `optimized_actors == 0`, và cấu trúc siêu tham số/critic cứng.

**Tác động định lượng / phản ví dụ:**
1. Khi `discrete_logits` phình to (ví dụ `|logit| > 20`), đạo hàm softmax trong ST-Gumbel-Softmax suy giảm về `0`, làm đóng băng chính sách định tuyến sớm.
2. Cố định `epsilon = 0.3` xuyên suốt quá trình huấn luyện khiến 30% quyết định định tuyến luôn là ngẫu nhiên ngay cả ở giai đoạn hội tụ cuối, gây nhiễu nặng lên phân phối replay và làm giảm trần hiệu năng.
3. 6 twin critic học cùng một scalar `r` tốn `6×` chi phí tính toán và bộ nhớ cho critic mà không tăng thông tin tín hiệu.

---

### [V385-W2-C20] Lệch biên TTL (`328–350 us`) trong `_one_hop_allowed_v365` giữa `hello_rx_at_us` và `route_expiry`
- **Mức độ:** MEDIUM
- **Trạng thái xác minh:** ARBITER_CONFIRMED (`W2-B-07`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V2-C16
- **Vị trí (File:Line trong V385):** `scripts/gpu/one_hop_world_v365.py:50-59`

**Bằng chứng code trong V385:**
```python
# scripts/gpu/one_hop_world_v365.py:50-59
# So sánh hello_rx_at_us (mốc bắt đầu truyền TX của gói HELLO) với ngưỡng TTL
# trong khi bảng định tuyến thực tế trong Warp kernel đặt route_expiry dựa trên mốc kết thúc TX + TTL.
```

**Nguyên nhân gốc:**
Wrapper `_one_hop_allowed_v365` xây dựng mask hành động hợp lệ bằng mốc `hello_rx_at_us` (thời điểm bắt đầu TX), lệch một khoảng bằng thời lượng khung truyền (airtime ~`328–350 us` của gói HELLO) so với `route_expiry` trong lõi mô phỏng mạng.

**Tác động định lượng / phản ví dụ:**
Trong cửa sổ biên `328–350 us` quanh thời điểm hết hạn TTL, action mask trong wrapper và tính hợp lệ thực tế của tuyến trong bộ mô phỏng Warp bất đồng với nhau (wrapper có thể đóng sớm hoặc mở lệch một tuyến ngay sát biên TTL).

---

### [V385-W2-C21] Rò rỉ gradient UAV chết trong `MATD3` và `canonical_continuous()` vẫn gán `0.0` (`262.5 mW`) cho đầu công suất RF
- **Mức độ:** HIGH
- **Trạng thái xác minh:** ARBITER_CONFIRMED (`W2-B-09` — phần 2 & 3)
- **Reachability:** SHARED_CORE
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V2-C01, V382-V2-C07
- **Vị trí (File:Line trong V385):** `uav_network/algorithms/matd3/learner.py:109-143, 155-201, 373-378`; `uav_network/algorithms/core/action_utils.py:20-26`

**Bằng chứng code trong V385:**
```python
# uav_network/algorithms/core/action_utils.py:20-26
def canonical_continuous(continuous, observation, destination, *, learn_power=True):
    active = (observation[..., 9] > .5).to(continuous.dtype)
    if continuous.shape[-1] == 2:
        return continuous * active[..., None]
    return torch.cat((continuous[..., :-1] * active[..., None],
                      continuous[..., -1:] * (active * (destination != 0) * learn_power)[..., None]), -1)
```
Và trong `uav_network/algorithms/matd3/learner.py:109-143, 155-201, 373-378`:
- Khi tính `actor_loss`, các thành phần `-q1`, `reg`, `pre_tanh_pen` đều lấy `.mean()` trực tiếp trên toàn batch `B` mà không nhân mask sống `active`.
- Hành động rời rạc `discrete` của UAV chết không bị ép về `0` (`SILENT`) trong luồng hành động chuẩn hóa.

**Nguyên nhân gốc:**
1. `canonical_continuous()` nhân đầu công suất RF (`continuous[..., -1:]`) với `0` khi UAV chết hoặc `destination == 0` (`SILENT`), nhưng trong miền công suất `[-1, 1] -> [0.025, 0.5] W`, giá trị `0.0` là **điểm giữa `0.2625 W`**, không phải công suất tối thiểu `-1.0` (`0.025 W`).
2. `MATD3` cốt lõi chưa áp dụng mask UAV sống cho `actor_loss` và regularization như đã làm cho `HybridMATD3V344`.

**Tác động định lượng / phản ví dụ:**
Trong mọi bài chạy dùng `MATD3` cốt lõi với `continuous_dim >= 3`, UAV chết hoặc im lặng bị mã hóa thành hành động công suất `0.0` (`262.5 mW`, sai lệch `+237.5 mW` so với `P_MIN`), đồng thời gradient từ các mẫu UAV chết vẫn cập nhật trực tiếp vào trọng số actor qua `q1`, `reg` và `pre_tanh_pen`.

---

### [V385-W2-C22] FP16 AMP bỏ qua bước optimizer không thông báo lại caller → vẫn tăng `updates`, vẫn Polyak-update target, vẫn chạy `alpha_step` và log sai `critic_gradient_clipped = 1.0`
- **Mức độ:** HIGH
- **Trạng thái xác minh:** ARBITER_CONFIRMED (`W2-B-10`)
- **Reachability:** SHARED_CORE
- **V385_Status:** BRAND_NEW_BUG
- **Prior_V382_ID:** NONE
- **Vị trí (File:Line trong V385):** `uav_network/algorithms/core/precision.py:138-160`; `uav_network/algorithms/matd3/learner.py:284, 295, 408, 452-456`; `uav_network/algorithms/masac/learner.py:318, 329, 432-434, 460`

**Bằng chứng code trong V385:**
- `precision.py:138-160`: khi phát hiện gradient không hữu hạn, `precision.step()` tăng `count["skipped"] += 1`, giảm `scale` nhưng trả về `grad_norm` (`inf`/`nan`) mà không trả cờ `applied: bool`.
- `matd3/learner.py:284, 295, 408, 452-456` và `masac/learner.py:318, 329, 432-434, 460`:
  - Không kiểm tra bước optimizer có thực sự được áp dụng hay bị skip.
  - Vẫn tăng `self.updates` / `self.actor_updates`.
  - Vẫn gọi `self.update_targets()` (kéo target về gần mạng online dù mạng online không hề cập nhật ở bước đó).
  - Trong `MASAC`, vẫn chạy tiếp `alpha_step` ngay cả khi critic/actor bị skip vì overflow.
  - Biểu thức log `float(critic_grad > self.grad_clip_norm)` đánh giá `float(inf > 10.0)` thành `1.0`, ghi nhận giả rằng gradient đã được cắt và áp dụng (`critic_gradient_clipped = 1.0`).

**Nguyên nhân gốc:**
Thiếu giá trị trả về (hoặc trạng thái kiểm tra) phân biệt giữa bước `applied` và bước `skipped` tại giao diện giữa `PrecisionController` và `MATD3`/`MASAC`.

**Tác động định lượng / phản ví dụ:**
Trong một chuỗi bước có FP16 gradient overflow liên tiếp, `updates` và `actor_updates` vẫn nhảy nhịp (làm lệch lịch `policy_delay`), mạng target bị kéo trôi không tương xứng với số bước học thực tế, `alpha` trong `MASAC` cập nhật lệch pha, và bảng telemetry báo sai `critic_gradient_clipped = 1.0` cho các bước thực chất bị hủy bỏ hoàn toàn.

---

### [V385-W2-C23] `HybridReplayBuffer.state_dict(copy=False)` trả về view bộ nhớ sống khi đầy và `checkpoints.py` không lưu/khôi phục RNG
- **Mức độ:** LOW
- **Trạng thái xác minh:** ARBITER_CONFIRMED (`W2-B-11`)
- **Reachability:** SHARED_CORE
- **V385_Status:** BRAND_NEW_BUG
- **Prior_V382_ID:** NONE
- **Vị trí (File:Line trong V385):** `uav_network/algorithms/core/hybrid_replay.py:207-221`; `uav_network/algorithms/core/checkpoints.py:21-78`

**Bằng chứng code trong V385:**
```python
# uav_network/algorithms/core/hybrid_replay.py:207-214
def state_dict(self, *, copy=False):
    ...
    def compact(value, size):
        populated = value[:size]
        if copy:
            return populated.detach().cpu().clone()
        return populated if size == len(value) else populated.clone()
```
Và `uav_network/algorithms/core/checkpoints.py:28-48, 54-78`: `save_policy` chỉ lưu `model`, `updates`, `actor_updates`, `learner_training_state` (optimizers + precision), hoàn toàn không lưu hay khôi phục trạng thái RNG (`torch`, `cuda`, `numpy`, `random`).

**Nguyên nhân gốc:**
1. Khi `copy=False` (mặc định) và buffer đã đầy (`size == len(value)`), `compact()` trả về trực tiếp tensor gốc (`populated`) mà không sao chép. Bất kỳ lệnh `add()` nào chạy sau đó (ví dụ trong async checkpointing hoặc giữ snapshot trong RAM) sẽ âm thầm ghi đè dữ liệu bên trong `state_dict` đã trích xuất.
2. `save_policy`/`load_policy` không lưu trạng thái RNG toàn cục nên việc resume từ checkpoint lõi không tái lập được chuỗi khám phá/lấy mẫu chính xác.

**Tác động định lượng / phản ví dụ:**
Nếu caller lưu `snap = replay.state_dict()` rồi tiếp tục gọi `replay.add(...)` trước khi serialize `snap` xuống đĩa, nội dung `snap["cpu_data"]`/`snap["hot_data"]` bị ghi đè mất đồng bộ với `snap["index"]`/`snap["size"]` tại thời điểm chụp.

---

## CÁC PHÁT HIỆN BỊ BÁC BỎ (ARBITER_REJECTED)

Không có phát hiện nào bị bác bỏ hoàn toàn (0 Full False Positive). Tuy nhiên, Trọng tài ghi nhận **2 khẳng định phụ bị bác bỏ một phần (Partial False Positive)** sau khi kiểm chứng trực tiếp mã nguồn V385:

1. **Bác bỏ một phần từ `W2-A-02` (Agent A) — Khẳng định `neighbor82_production_metrics` bị xóa sạch bởi `world.auto_reset_gpu()`:**
   - **Phán quyết:** `ARBITER_REJECTED (Partial False Positive)`
   - **Bằng chứng phản bác trong V385:** Kiểm tra trực tiếp `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:50-60, 97-105, 125-144` cho thấy `read_neighbor82_production_metrics_v381` đọc các bộ đếm tích lũy xuyên episode (`v313_gcs_offered_total`, `v313_gcs_received_total`, `v313_gcs_delays_total_us`, `v313_completed_episodes`, v.v.) đã được `reset_v67` cộng dồn **trước khi** reset thanh ghi per-episode. Do đó, các trường `completed_*` và `all_at_stop_*` trong `summary['neighbor82_production_metrics']` **không bị xóa** bởi `world.auto_reset_gpu()` (chỉ có các trường `active_episode_*` về `0` cho những world vừa reset). Chỉ có `summary['neighbor82_gcs_metrics']` (`metrics_v312.py`) mới thực sự bị mất dữ liệu per-episode như Agent B (`W2-B-02`) đã phân tích chính xác và đã được ghi nhận tại `V385-W2-C02`.

2. **Bác bỏ một phần từ `W2-A-13` (Agent A) — Khẳng định `precision.py` tăng `count["applied"] += 1` vô điều kiện kể cả khi `scaler.step()` bỏ qua bước cập nhật:**
   - **Phán quyết:** `ARBITER_REJECTED (Partial False Positive)`
   - **Bằng chứng phản bác trong V385:** Kiểm tra trực tiếp `uav_network/algorithms/core/precision.py:139-145` cho thấy trước khi gọi `scaler.step()` và tăng `count["applied"] += 1`, code đã kiểm tra `if torch.isfinite(torch.stack(norms)).all():` trên toàn bộ gradient đã `unscale_()`. Do đó mọi gradient chứa `NaN`/`Inf` đều rẽ sang nhánh `else:` (`count["skipped"] += 1`) thay vì rơi vào `count["applied"] += 1`. Phần lỗi thực sự còn lại của `W2-A-13` (nhánh `norm_reduction_overflow` ở L156 không có sàn dương cho `state["scale"]`) đã được xác nhận riêng tại `V385-W2-C14`.
