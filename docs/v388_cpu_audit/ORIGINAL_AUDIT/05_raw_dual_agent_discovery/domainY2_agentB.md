# BÁO CÁO KIỂM TOÁN ĐỘC LẬP — V387 DOMAIN Y2 (AGENT B)
**Phân hệ**: Active Neighbor82 Pipeline, World Wrappers, Hybrid MATD3/MASAC, Replay Buffers, Masked Adam, Precision/Optimization & Checkpointing  
**Vai trò**: Phase 1 Discovery Agent B (Độc lập hoàn toàn với Agent A; không đọc bất kỳ tệp nào trong `v387_audit_reports/`)  
**Nguồn kiểm toán (READ-ONLY)**: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v387/V387_FULL_SOURCE_97_ISSUE_CPU_EVIDENCE_20261210/SOURCE`  
**Ngày kiểm toán**: 2026-12-10

---

## 1. Tóm tắt Diff V386 → V387 trên Domain Y2

Kiểm tra SHA-256 trên toàn bộ cây `scripts/gpu/` và `uav_network/algorithms/` giữa V386 và V387 cho thấy:
- **2 tệp MỚI**:
  - `scripts/gpu/gcs_information_gain_v387.py` (61 dòng) — thưởng định hình giảm độ bất định DS tại GCS (`gcs_min_u_v387`, tối đa 400 đơn vị/tập).
  - `scripts/gpu/one_hop_metrics_v387.py` (55 dòng) — tính công suất trung bình chỉ trên UAV sống (`powered_sample_v387`, `mean_active_power_v387`) và tích lũy `neighbor82_completed_gcs_v387` trước `auto_reset_gpu()`.
- **5 tệp SỬA ĐỔI**:
  - `uav_network/algorithms/masac/learner.py` — thêm clamp `log_alpha` vào `[-10.0, 5.0]`, mask `next_alive` cho `entropy_bonus`, bỏ qua batch toàn UAV chết, mask `policy_term`/`entropies_c`/`entropies_d`/`target_d`, và bỏ qua bước Adam cho agent chết hẳn khi `share_actor_parameters=False`.
  - `scripts/gpu/one_hop_energy_ledger_v386.py` — đọc `world.pa_slope`, xử lý `ack_power_w <= 0`, bỏ clamp sớm `np.maximum(0., prop)` ở `flight_j`, và chuẩn hóa tỷ lệ cấp vốn cho `funded_idle_baseline_v386`.
  - `scripts/gpu/one_hop_episode_metrics_v383.py` — thêm nhánh nâng cấp trạng thái V385 thiếu `'counts'` và sửa phép gán dòng 41–42.
  - `scripts/gpu/one_hop_world_v365.py` — bổ sung bộ đệm `gcs_min_u_v387`/`gcs_info_delta_v387` và cờ `zhang_once_per_cell_v387`/`network_information_gain_reward_v387`.
  - `scripts/gpu/train_one_hop_power_v365.py` — tích hợp `gcs_information_gain_v387`, `powered_sample_v387`, `mean_active_power_v387`, và `accumulate_neighbor82_completed_v387`.
- **Các tệp lõi còn lại giữ nguyên SHA-256 từ V386**: `matd3/learner.py`, `models.py`, `precision.py`, `optimization.py`, `checkpoints.py`, `hybrid_replay.py`, `action_utils.py`, `canonical_continuous.py`, `masked_adam_v383.py`, `one_hop_replay_v383.py`, `hybrid_matd3_v344.py`, `one_hop_checkpoint_v383.py`, `train_joint_radio_v345.py`, `vanilla.py`, `vanilla_masac.py`.

### Các lỗi V386 đã được xác nhận vá (toàn phần hoặc một phần) trong V387
| Mã V386 | Nội dung | Trạng thái xác minh trên V387 |
|---|---|---|
| `X2-B-02` | `decompose_step_energy_v386` clamp `prop` sớm làm chết kiểm tra `< -1e-3`; hardcode `5.` cho ACK PA | **FIXED**: `one_hop_energy_ledger_v386.py:28-30, 59` đọc `world.pa_slope`, xử lý `ack_power_w <= 0`, trả về `flight_j = float(prop.sum())` không clamp. |
| `X2-B-05` (phần 1) | Nhiễm UAV chết vào `mean_p_hello_w`/`mean_p_data_w` | **FIXED**: `one_hop_metrics_v387.py:6-17` & `train_one_hop_power_v365.py:270-274, 449-450` chỉ cộng/chia trên `active` (phần 2 lệch 1 bước `prior_hello`/`prior_data` vẫn mở: `Y2-B-05`). |
| `X2-B-06` (phần 1) | `neighbor82_gcs_metrics` bị xóa bởi `auto_reset_gpu()` | **PARTIAL FIX**: `neighbor82_completed_gcs_v387` (`train_one_hop_power_v365.py:387-389`) đã lưu trước reset, nhưng `neighbor82_production_metrics` vẫn bị xóa trắng (`Y2-B-06`). |
| `X2-B-12` | `MASAC` thiếu clamp `log_alpha` và thiếu mask UAV chết | **PARTIAL FIX (phát sinh regression mới)**: đã clamp `[-10.0, 5.0]` và mask `entropy_bonus`/`policy_term`/`entropies_c`/`entropies_d`/`target_d`, nhưng **quên đổi mẫu số `targets_c.mean()`** (`Y2-B-01`) và làm loãng gradient shared actor (`Y2-B-03`). |
| `X2-B-01` | Crash `KeyError: 'counts'` trên `episode_state` legacy | **PARTIAL FIX (phát sinh regression mới)**: hết crash `KeyError`, nhưng fallback `counts.get(key, int(state['episodes']) - 1)` làm sai mẫu số `target_coverage` khi các tập đầu có `targets == 0` (`Y2-B-02`). |

---

## 2. Bảng tổng hợp 17 phát hiện trên V387 (`Y2-B-01` → `Y2-B-17`)

| ID | Bug_Class | Severity | Reachability | V387_Status | Prior_V386_ID | Tóm tắt ngắn |
|---|---|---|---|---|---|---|
| `Y2-B-01` | `CODE_BUG` | `CRITICAL` | `SHARED_CORE` | `NEW_IN_V387` | Regression của `X2-B-12` | `masac/learner.py:397, 401-403`: `entropies_c` chia cho `count` (số UAV sống), nhưng `targets_c` vẫn gọi `.mean()` (chia cho `batch_size` `B`), làm `hc - tc < 0` khi có UAV chết và đẩy `log_alpha_continuous` lên trần `+5.0` (`α ≈ 148.4`). |
| `Y2-B-02` | `CODE_BUG` | `HIGH` | `ACTIVE_NEIGHBOR82` | `NEW_IN_V387` | Regression của `X2-B-01` | `one_hop_episode_metrics_v383.py:41-42`: `counts.get(key, int(state['episodes']) - 1) + 1` khiến `mean_target_coverage` bị đánh giá thấp nghiêm trọng (`-50%` trở lên) nếu các tập đầu của lần chạy mới có `targets == 0`. |
| `Y2-B-03` | `CODE_BUG` | `MEDIUM` | `SHARED_CORE` | `NEW_IN_V387` | Liên quan `X2-B-12` | `masac/learner.py:414-416`: khi `share_actor_parameters=True`, `torch.stack(actor_losses).mean()` vẫn chia cho cả 6 UAV kể cả agent chết hoàn toàn trong batch (`loss == 0.0`), làm loãng gradient actor chung theo tỷ lệ `len(eligible) / num_uavs`. |
| `Y2-B-04` | `CODE_BUG` | `LOW` | `ACTIVE_NEIGHBOR82` | `OPEN_FROM_V386` | `X2-B-03` | `_normalize_prior_power_v385` aliasing im lặng (`POWER_REF = 0.1 W` bị clamp về `+1.0`, trùng `max_learned_power_w`) khi `max_learned_power_w < 0.1 W` tại `t=0` và sau `auto_reset`. |
| `Y2-B-05` | `CODE_BUG` | `MEDIUM` | `ACTIVE_NEIGHBOR82` | `OPEN_FROM_V386` | `X2-B-05` (phần 2) | `train_one_hop_power_v365.py:312, 395-396`: UAV chết giữa bước vẫn mang công suất cũ `h`/`d` vào `next_obs` và `prior_hello`/`prior_data` ở bước sau (lệch 1 bước giữa `alive=0` và `prior_power`). |
| `Y2-B-06` | `CODE_BUG` | `HIGH` | `ACTIVE_NEIGHBOR82` | `OPEN_FROM_V386` | `X2-B-06` (phần 2) | `train_one_hop_power_v365.py:390, 462-463`: `result['neighbor82_production_metrics']` không có bộ tích lũy trước reset nên vẫn bị `world.auto_reset_gpu()` xóa trắng (còn `result['neighbor82_gcs_metrics']` chỉ phản ánh phần dư sau reset cuối). |
| `Y2-B-07` | `CODE_BUG` | `HIGH` | `ACTIVE_NEIGHBOR82` | `OPEN_FROM_V386` | `X2-B-07` | `hybrid_matd3_v344.py`: logits rời rạc không chuẩn hóa (triệt tiêu gradient Gumbel-Softmax); target Polyak vẫn chạy khi `optimized_actors == 0` gây trôi target và báo sai `actor_loss=0.0`. |
| `Y2-B-08` | `RESEARCH_DESIGN` | `MEDIUM` | `ACTIVE_NEIGHBOR82` | `OPEN_FROM_V386` | `X2-B-04` | `train_one_hop_power_v365.py:218-250`: warmup chiếu hình vuông `[-1,1]^2` lên đĩa đơn vị dồn `1 - π/4 ≈ 21.46%` mẫu XY lên biên tốc độ tối đa; kèm gọi thừa `model.act()` và gán `0.0` bị dòng 250 ghi đè `-1.0`. |
| `Y2-B-09` | `RESEARCH_DESIGN` | `MEDIUM` | `ACTIVE_NEIGHBOR82` | `OPEN_FROM_V386` | `X2-B-08` | `hybrid_matd3_v344.py`: 6 centralized critics dư thừa học cùng một scalar team return (tốn 6× tính toán) và `epsilon=0.3` cố định không suy giảm. |
| `Y2-B-10` | `CODE_BUG` | `MEDIUM` | `ACTIVE_NEIGHBOR82` | `OPEN_FROM_V386` | `X2-B-09` | `train_one_hop_power_v365.py:311`: `active_uav_seconds += int((battery_pre > 0).sum())` vẫn hardcode `dt_s == 1.0`. |
| `Y2-B-11` | `CODE_BUG` | `MEDIUM` | `ACTIVE_NEIGHBOR82` | `OPEN_FROM_V386` | `X2-B-10` | `one_hop_checkpoint_v383.py:58, 86` & `train_one_hop_power_v365.py:134`: `set_rng_state_all` crash khi resume khác số GPU, thiếu `random.seed(seed)` lúc khởi tạo, `world_arrays` mong manh với scratch array lười. |
| `Y2-B-12` | `CODE_BUG` | `MEDIUM` | `ACTIVE_NEIGHBOR82` | `OPEN_FROM_V386` | `X2-B-11` | `one_hop_world_v365.py:50-59`: lệch TTL `328–350 µs` giữa `hello_rx_at_us` và `route_expiry`. |
| `Y2-B-13` | `CODE_BUG` | `HIGH` | `SHARED_CORE` | `OPEN_FROM_V386` | `X2-B-13` | `RolloutBatchNorm1d` cập nhật EMA 2×–3× mỗi batch (`0.1 → 0.190/0.271`), rò rỉ gradient UAV chết trong `MATD3`, `canonical_continuous` ánh xạ RF `0.0 → 262.5 mW`. |
| `Y2-B-14` | `CODE_BUG` | `HIGH` | `SHARED_CORE` | `OPEN_FROM_V386` | `X2-B-14` | `precision.py:138-160`, `matd3/learner.py`, `masac/learner.py`: AMP FP16 overflow skip không báo hiệu nên vẫn tăng `updates`/`actor_updates`, chạy `update_targets()` & `alpha_step`, báo sai `critic_gradient_clipped=1.0`. |
| `Y2-B-15` | `CODE_BUG` | `MEDIUM` | `SHARED_CORE` | `OPEN_FROM_V386` | `X2-B-15` | `hybrid_replay.py:207-221` & `checkpoints.py:21-78`: `state_dict(copy=False)` trả về live-view aliasing khi buffer đầy; `checkpoints.py` không lưu/khôi phục RNG state. |
| `Y2-B-16` | `CODE_BUG` | `CRITICAL` | `LEGACY` | `OPEN_FROM_V386` | `X2-B-16` | 6 lỗi nghiêm trọng chưa sửa trong `VanillaMATD3` (`vanilla.py`) và `VanillaMASAC` (`vanilla_masac.py`). |
| `Y2-B-17` | `CODE_BUG` | `HIGH` | `LEGACY` | `OPEN_FROM_V386` | `X2-B-17` | `train_joint_radio_v345.py`: vẫn giữ `262.5 mW` dead-UAV warmup và không miễn trừ phạt tĩnh IDLE. |

**Thống kê nhanh**: Tổng **17 phát hiện** = **15 `CODE_BUG`** + **2 `RESEARCH_DESIGN`** | Theo Reachability: **10 `ACTIVE_NEIGHBOR82`**, **5 `SHARED_CORE`**, **2 `LEGACY`** | Theo Severity: **2 `CRITICAL`**, **6 `HIGH`**, **8 `MEDIUM`**, **1 `LOW`**.

---

## 3. Chi tiết các phát hiện MỚI & Trọng điểm trên V387

### [Y2-B-01] `MASAC`: Lệch mẫu số giữa `entropies_c` (`/ count`) và `targets_c` (`.mean()`) làm bùng nổ `alpha_continuous` lên trần `e^5 ≈ 148.4` khi có UAV chết
- **Bug_Class**: `CODE_BUG`
- **Severity**: `CRITICAL`
- **Reachability**: `SHARED_CORE`
- **V387_Status**: `NEW_IN_V387` (regression trực tiếp trong bản vá V387 của `masac/learner.py`)
- **Prior_V386_ID**: Regression của `X2-B-12`
- **File:Line**: `uav_network/algorithms/masac/learner.py:392-406, 453-459`
- **Bằng chứng code**:
```python
# uav_network/algorithms/masac/learner.py:392-406
active=active_mask[:,i].to(logp.dtype)
count=active.sum().clamp_min(1.0)
policy_term=alpha_c[i]*logp+(probs*(alpha_d[i]*log_probs-q)).sum(-1)
loss=(policy_term*active).sum()/count
actor_losses.append(loss)
entropies_c.append(-(logp.detach()*active).sum()/count)
entropies_d.append(-((probs.detach()*log_probs.detach()).sum(-1)*active).sum()/count)
controls = (self.continuous_dim - probs[:, 0].detach() if self.learn_power
            else self.continuous_dim - int(self.continuous_dim > self.config.motion_dim))
target_c=(a.target_continuous_entropy / self.continuous_dim * controls * active
          if self.learn_power else a.target_continuous_entropy * active)
targets_c.append(target_c.mean())   # <--- BUG: vẫn chia cho batch_size B thay vì count!
if a.mask_aware_discrete_entropy_target:
    choices = valid_destinations(obs, self.destinations).sum(-1).float()
    target_d = (target_discrete_ratio * choices.log()*active).sum()/count
```
- **Nguyên nhân gốc**: Trong bản vá V387, tác giả đã đổi đúng `entropies_c`, `entropies_d`, và `target_d` sang trung bình trên mẫu UAV còn sống (`(... * active).sum() / count`), nhưng **bỏ sót dòng 403**, giữ nguyên `targets_c.append(target_c.mean())` (chia cho toàn bộ kích thước batch `B`). Vì `target_c` đã nhân `active`, gọi `.mean()` làm co `tc` theo đúng tỷ lệ sống $f = N_{\text{alive}} / B < 1$:
  $$tc_{\text{buggy}} = f \cdot H_{\text{target}}, \quad hc = H_{\text{alive}}.$$
  Do $H_{\text{target}} < 0$ (ví dụ `-4.0` cho 4 chiều hành động liên tục), khi $f < 1$ thì $tc_{\text{buggy}} > H_{\text{target}}$ (ít âm hơn). Ngay cả khi chính sách đang đạt chính xác entropy mục tiêu ($hc = H_{\text{target}} = -4.0$), hiệu $hc - tc_{\text{buggy}} = (1 - f) H_{\text{target}} < 0$. Với `alpha_loss = temperature_c * (hc - tc)` (dòng 453), đạo hàm $\partial \mathcal{L}_\alpha / \partial \log \alpha_c < 0$, nên Adam liên tục **đẩy `log_alpha_continuous` lên tới kịch trần `+5.0` ($\alpha_c = e^5 \approx 148.41$)**, phá hỏng hoàn toàn cân bằng khai thác/khám phá của nhánh liên tục.
- **Bằng chứng/Phản ví dụ (Python verified, `B=256`, `H_target = -4.0`, chính sách đang đúng mục tiêu `hc = -4.0`)**:
  - `alive_frac = 0.75`: `hc = -4.00`, `tc_buggy = -3.00` (đúng: `-4.00`), `hc - tc_buggy = -1.00 < 0` → đẩy `log_alpha_continuous -> +5.0`.
  - `alive_frac = 0.50`: `hc = -4.00`, `tc_buggy = -2.00`, `hc - tc_buggy = -2.00 < 0` → đẩy `log_alpha_continuous -> +5.0`.
  - `alive_frac = 0.25`: `hc = -4.00`, `tc_buggy = -1.00`, `hc - tc_buggy = -3.00 < 0` → đẩy `log_alpha_continuous -> +5.0`.
- **Cách sửa**: Đổi dòng 403 thành `targets_c.append(target_c.sum() / count)`.

---

### [Y2-B-02] `one_hop_episode_metrics_v383.py:42`: Fallback `int(state['episodes']) - 1` làm sai mẫu số `mean_target_coverage` khi các tập đầu có `targets == 0`
- **Bug_Class**: `CODE_BUG`
- **Severity**: `HIGH`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V387_Status**: `NEW_IN_V387` (regression khi vá `X2-B-01`)
- **Prior_V386_ID**: Regression của `X2-B-01`
- **File:Line**: `scripts/gpu/one_hop_episode_metrics_v383.py:35-42`
- **Bằng chứng code**:
```python
# scripts/gpu/one_hop_episode_metrics_v383.py:35-42
state['episodes']+=1
for key in ('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage'):
    if record[key] is not None:
        state['totals'][key]=state['totals'].get(key,0.0)+record[key]
        counts=state.setdefault('counts',{})
        counts[key]=counts.get(key,int(state['episodes'])-1)+1
```
- **Nguyên nhân gốc**: Mặc dù dòng 14–21 ở đầu hàm đã xử lý việc nâng cấp `state` legacy thiếu `'counts'`, dòng 42 vẫn đặt giá trị mặc định cho `counts.get(key, ...)` là `int(state['episodes']) - 1` thay vì `0`. Trên một lần chạy V387 hoàn toàn mới (`counts = {}`), nếu `k >= 1` tập đầu tiên không có mục tiêu (`targets == 0` → `record['target_coverage'] is None`), khóa `'target_coverage'` không được tạo trong `counts`. Tới tập `k + 1` (tập đầu tiên có mục tiêu), `counts.get('target_coverage', (k + 1) - 1)` trả về **`k`**, khiến `counts['target_coverage']` nhảy lên **`k + 1`** thay vì **`1`**, cộng khống toàn bộ `k` tập rỗng vào mẫu số — phá hỏng chính mục tiêu sửa mẫu số của `counts`.
- **Bằng chứng/Phản ví dụ (Python verified)**:
  - Chuỗi 4 tập `ep_coverages = [None, None, 0.80, 0.90]`: `totals['target_coverage'] = 1.70`, nhưng `counts['target_coverage'] = 4` (thay vì `2`), làm `mean_target_coverage = 0.4250` thay vì `0.8500` (**sai lệch `-50.0%`**).
- **Cách sửa**: Vì dòng 14–21 đã đảm bảo `'counts'` được khởi tạo cho mọi `state` legacy, dòng 42 chỉ cần viết `counts[key] = counts.get(key, 0) + 1`.

---

### [Y2-B-03] `MASAC`: Khi `share_actor_parameters=True`, agent chết hoàn toàn trong batch làm loãng gradient shared actor
- **Bug_Class**: `CODE_BUG`
- **Severity**: `MEDIUM`
- **Reachability**: `SHARED_CORE`
- **V387_Status**: `NEW_IN_V387` (bản vá V387 chỉ lọc `eligible` cho nhánh `share_actor_parameters=False`)
- **Prior_V386_ID**: Liên quan `X2-B-12`
- **File:Line**: `uav_network/algorithms/masac/learner.py:414-421`
- **Bằng chứng code**:
```python
# uav_network/algorithms/masac/learner.py:414-421
if self.share_actor_parameters:
    step_losses = [torch.stack(actor_losses).mean()]
    parameter_groups = [self.actors[0].parameters()]
else:
    # Keep independent Adam moments frozen for fully dead agents.
    eligible=[i for i in range(self.num_uavs) if bool(active_mask[:,i].any())]
    step_losses=[actor_losses[i] for i in eligible]
    parameter_groups=[self.actors[i].parameters() for i in eligible]
```
- **Nguyên nhân gốc**: Khi một agent `i` không còn mẫu sống nào trong batch (`active_mask[:, i].any() == False`), `actor_losses[i] == 0.0` (vì nhân `active`). Nhánh `share_actor_parameters=False` lọc danh sách `eligible` rất tốt, nhưng nhánh `share_actor_parameters=True` lại lấy `.mean()` trên toàn bộ `num_uavs` (6), làm tỷ lệ gradient của shared actor bị co xuống `len(eligible) / 6` (ví dụ chỉ còn 2/6 agent có mẫu sống trong batch cuối tập thì gradient bị giảm 3× so với mức chuẩn).
- **Cách sửa**: Tính `eligible = [i for i in range(self.num_uavs) if bool(active_mask[:, i].any())]` trước câu lệnh `if`, và ở nhánh `share_actor_parameters=True` dùng `step_losses = [torch.stack([actor_losses[i] for i in eligible]).mean()]`.

---

## 4. Chi tiết các phát hiện CÒN MỞ từ V386 trên V387 (`Y2-B-04` → `Y2-B-17`)

### [Y2-B-04] `_normalize_prior_power_v385` aliasing im lặng khi `max_learned_power_w < 0.1 W`
- **Bug_Class**: `CODE_BUG` | **Severity**: `LOW` | **Reachability**: `ACTIVE_NEIGHBOR82` | **V387_Status**: `OPEN_FROM_V386` | **Prior_V386_ID**: `X2-B-03`
- **File:Line**: `scripts/gpu/train_joint_radio_v345.py:30-40`; `scripts/gpu/train_one_hop_power_v365.py:153-154, 395-396`
- **Tóm tắt**: Khi đặt `max_learned_power_w < 0.1 W` (ví dụ `0.05 W`), `prior_hello`/`prior_data` tại `t=0` và sau `auto_reset` vẫn khởi tạo bằng `POWER_REF = 0.1 W`, bị `_normalize_prior_power_v385` âm thầm clamp từ `+5.0` về `+1.0` (trùng với `max_learned_power_w`).

### [Y2-B-05] Độ trễ 1 bước của `prior_hello`/`prior_data`/`next_obs` khi UAV chết giữa bước
- **Bug_Class**: `CODE_BUG` | **Severity**: `MEDIUM` | **Reachability**: `ACTIVE_NEIGHBOR82` | **V387_Status**: `OPEN_FROM_V386` | **Prior_V386_ID**: `X2-B-05` (phần 2)
- **File:Line**: `scripts/gpu/train_one_hop_power_v365.py:264-267, 312, 395-396`
- **Tóm tắt**: V387 đã sửa xong phần thống kê `mean_p_hello_w`/`mean_p_data_w` qua `powered_sample_v387`, nhưng khi UAV chết giữa bước `t` (`active=True` đầu bước, `battery_post==0` cuối bước), `h`/`d` vẫn giữ công suất phát cũ khi đưa vào `next_obs` (dòng 312) và `prior_hello`/`prior_data` (dòng 395–396), gây lệch 1 bước giữa đặc trưng `alive=0` và `prior_power`.

### [Y2-B-06] `neighbor82_production_metrics` (và `neighbor82_gcs_metrics` gốc) vẫn bị xóa trắng bởi `world.auto_reset_gpu()`
- **Bug_Class**: `CODE_BUG` | **Severity**: `HIGH` | **Reachability**: `ACTIVE_NEIGHBOR82` | **V387_Status**: `OPEN_FROM_V386` | **Prior_V386_ID**: `X2-B-06` (phần 2)
- **File:Line**: `scripts/gpu/train_one_hop_power_v365.py:387-390, 459-463`
- **Bằng chứng code**:
```python
# scripts/gpu/train_one_hop_power_v365.py:387-390
if bool(done.any()):
    if neighbor82_v377:
        sum_fields['neighbor82_completed_gcs_v387']=accumulate_neighbor82_completed_v387(
            world.network,done,sum_fields['neighbor82_completed_gcs_v387'])
    world.auto_reset_gpu()
...
# scripts/gpu/train_one_hop_power_v365.py:459-463 (cuối hàm)
if neighbor82_v377:
    from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381
    from zhang_xue.gpu.metrics_v313 import read_neighbor82_production_metrics_v381
    result['neighbor82_gcs_metrics']=read_neighbor82_gcs_metrics_v381(world.network)
    result['neighbor82_production_metrics']=read_neighbor82_production_metrics_v381(world.network)
```
- **Tóm tắt**: V387 mới bổ sung bộ tích lũy trước reset cho `neighbor82_completed_gcs_v387`, còn `read_neighbor82_production_metrics_v381` hoàn toàn chưa có bộ tích lũy trước `auto_reset_gpu()` nên vẫn mất sạch số liệu mọi tập đã hoàn thành (và về `0` nếu tập cuối kết thúc đúng bước `end_step - 1`).

### [Y2-B-07] `HybridMATD3V344`: Logits rời rạc không chuẩn hóa và target Polyak trôi khi `optimized_actors == 0`
- **Bug_Class**: `CODE_BUG` | **Severity**: `HIGH` | **Reachability**: `ACTIVE_NEIGHBOR82` | **V387_Status**: `OPEN_FROM_V386` | **Prior_V386_ID**: `X2-B-07`
- **File:Line**: `uav_network/algorithms/baselines/hybrid_matd3_v344.py:83, 88-89, 150, 222-237, 261-335`
- **Tóm tắt**: Không thay đổi ở V387. Logits rời rạc không chuẩn hóa dễ bão hòa triệt tiêu gradient Gumbel-Softmax; khi `optimized_actors == 0` vẫn chạy Polyak update làm trôi target và báo sai `actor_loss=0.0`.

### [Y2-B-08] Warmup chiếu hình vuông lên đĩa đơn vị dồn `21.46%` mẫu lên biên `||xy|| == 1` (kèm dead code masking)
- **Bug_Class**: `RESEARCH_DESIGN` (+ `CODE_BUG` nhẹ dead code) | **Severity**: `MEDIUM` | **Reachability**: `ACTIVE_NEIGHBOR82` | **V387_Status**: `OPEN_FROM_V386` | **Prior_V386_ID**: `X2-B-04`
- **File:Line**: `scripts/gpu/train_one_hop_power_v365.py:221-250`
- **Tóm tắt**: Không thay đổi ở V387. Chiếu `[-1,1]^2` lên đĩa đơn vị dồn `1 - π/4 ≈ 21.46%` mẫu lên biên tốc độ tối đa; dòng 221 gọi thừa `model.act` trước khi ghi đè liên tục và dòng 234/240/244 gán `0.0` cho UAV chết trước khi dòng 250 ghi đè thành `-1.0`.

### [Y2-B-09] `HybridMATD3V344`: 6 centralized critics dư thừa cùng mục tiêu và `epsilon=0.3` cố định
- **Bug_Class**: `RESEARCH_DESIGN` | **Severity**: `MEDIUM` | **Reachability**: `ACTIVE_NEIGHBOR82` | **V387_Status**: `OPEN_FROM_V386` | **Prior_V386_ID**: `X2-B-08`
- **File:Line**: `uav_network/algorithms/baselines/hybrid_matd3_v344.py:45-64, 150`; `scripts/gpu/train_one_hop_power_v365.py:221`
- **Tóm tắt**: Không thay đổi ở V387. 6 cặp centralized critics độc lập cùng hồi quy một scalar team return (tốn 6× chi phí) và `epsilon=0.3` không suy giảm.

### [Y2-B-10] `active_uav_seconds` hardcode `dt_s == 1.0`
- **Bug_Class**: `CODE_BUG` | **Severity**: `MEDIUM` | **Reachability**: `ACTIVE_NEIGHBOR82` | **V387_Status**: `OPEN_FROM_V386` | **Prior_V386_ID**: `X2-B-09`
- **File:Line**: `scripts/gpu/train_one_hop_power_v365.py:311`
- **Tóm tắt**: Không thay đổi ở V387: `sum_fields['active_uav_seconds'] += int((battery_pre > 0).sum())` thiếu nhân `float(world.params.dt_s)`.

### [Y2-B-11] Resume checkpoint CPU/CUDA: `set_rng_state_all` crash khác số GPU, thiếu `random.seed(seed)`, `world_arrays` mong manh
- **Bug_Class**: `CODE_BUG` | **Severity**: `MEDIUM` | **Reachability**: `ACTIVE_NEIGHBOR82` | **V387_Status**: `OPEN_FROM_V386` | **Prior_V386_ID**: `X2-B-10`
- **File:Line**: `scripts/gpu/one_hop_checkpoint_v383.py:37-42, 57-58, 70-71, 85-86`; `scripts/gpu/train_one_hop_power_v365.py:134-135, 190-200`
- **Tóm tắt**: Không thay đổi ở V387. Lưu/khôi phục `get_rng_state_all`/`set_rng_state_all` sẽ crash nếu resume khác số lượng GPU; không gọi `random.seed(seed)` lúc khởi tạo.

### [Y2-B-12] Lệch TTL `328–350 µs` giữa `hello_rx_at_us` và `route_expiry`
- **Bug_Class**: `CODE_BUG` | **Severity**: `MEDIUM` | **Reachability**: `ACTIVE_NEIGHBOR82` | **V387_Status**: `OPEN_FROM_V386` | **Prior_V386_ID**: `X2-B-11`
- **File:Line**: `scripts/gpu/one_hop_world_v365.py:50-59`
- **Tóm tắt**: Không thay đổi ở V387.

### [Y2-B-13] `RolloutBatchNorm1d` cập nhật EMA `2×–3×`, rò rỉ gradient UAV chết trong `MATD3`, và `canonical_continuous` ánh xạ RF `0.0 → 262.5 mW`
- **Bug_Class**: `CODE_BUG` | **Severity**: `HIGH` | **Reachability**: `SHARED_CORE` | **V387_Status**: `OPEN_FROM_V386` | **Prior_V386_ID**: `X2-B-13`
- **File:Line**: `uav_network/algorithms/matd3/learner.py:109-201, 298-378`; `uav_network/algorithms/core/models.py:14-27`; `uav_network/algorithms/core/action_utils.py:6-33`
- **Tóm tắt**: Không thay đổi ở V387 (`matd3/learner.py`, `models.py`, `action_utils.py` giữ nguyên SHA-256).

### [Y2-B-14] AMP FP16 overflow skip không trả về cờ `stepped` cho `MATD3`/`MASAC`
- **Bug_Class**: `CODE_BUG` | **Severity**: `HIGH` | **Reachability**: `SHARED_CORE` | **V387_Status**: `OPEN_FROM_V386` | **Prior_V386_ID**: `X2-B-14`
- **File:Line**: `uav_network/algorithms/core/precision.py:138-160`; `uav_network/algorithms/matd3/learner.py:280-296, 408, 452-457`; `uav_network/algorithms/masac/learner.py:323-336, 455-460, 483-487`
- **Tóm tắt**: Không thay đổi ở V387. Khi FP16 overflow làm `GradScaler` bỏ qua `optimizer.step()`, learner vẫn tăng `updates`/`actor_updates`, chạy `update_targets()` & `alpha_step`, và báo sai `critic_gradient_clipped = 1.0`.

### [Y2-B-15] `GPUHybridReplayBuffer.state_dict(copy=False)` live-view aliasing và `checkpoints.py` bỏ qua RNG state
- **Bug_Class**: `CODE_BUG` | **Severity**: `MEDIUM` | **Reachability**: `SHARED_CORE` | **V387_Status**: `OPEN_FROM_V386` | **Prior_V386_ID**: `X2-B-15`
- **File:Line**: `uav_network/algorithms/core/hybrid_replay.py:207-221`; `uav_network/algorithms/core/checkpoints.py:21-78`
- **Tóm tắt**: Không thay đổi ở V387.

### [Y2-B-16] 6 lỗi nghiêm trọng chưa sửa trong `VanillaMATD3` và `VanillaMASAC` (`LEGACY`)
- **Bug_Class**: `CODE_BUG` | **Severity**: `CRITICAL` | **Reachability**: `LEGACY` | **V387_Status**: `OPEN_FROM_V386` | **Prior_V386_ID**: `X2-B-16`
- **File:Line**: `uav_network/algorithms/baselines/vanilla.py:94-103, 174-189, 298-354`; `uav_network/algorithms/baselines/vanilla_masac.py:46-78, 130-198`
- **Tóm tắt**: Không thay đổi ở V387.

### [Y2-B-17] `train_joint_radio_v345.py` vẫn có `262.5 mW` dead-UAV warmup và thiếu miễn trừ phạt tĩnh IDLE (`LEGACY`)
- **Bug_Class**: `CODE_BUG` | **Severity**: `HIGH` | **Reachability**: `LEGACY` | **V387_Status**: `OPEN_FROM_V386` | **Prior_V386_ID**: `X2-B-17`
- **File:Line**: `scripts/gpu/train_joint_radio_v345.py:138-144, 156, 189-196, 212-213, 261-262`
- **Tóm tắt**: Không thay đổi ở V387.

---

## 5. Khuyến nghị vá nhanh cho V388 (Ưu tiên cao nhất)
1. **`uav_network/algorithms/masac/learner.py:403`** (`Y2-B-01`, CRITICAL): Đổi `targets_c.append(target_c.mean())` → `targets_c.append(target_c.sum() / count)` và lọc `eligible` ở nhánh `share_actor_parameters=True` (`Y2-B-03`).
2. **`scripts/gpu/one_hop_episode_metrics_v383.py:42`** (`Y2-B-02`, HIGH): Đổi `counts[key] = counts.get(key, int(state['episodes']) - 1) + 1` → `counts[key] = counts.get(key, 0) + 1`.
3. **`scripts/gpu/train_one_hop_power_v365.py`** (`Y2-B-05`, `Y2-B-06`, `Y2-B-10`): Tích lũy `neighbor82_production_metrics` trước `auto_reset_gpu()`, mask `prior_hello`/`prior_data` theo `battery_post > 0`, và nhân `float(world.params.dt_s)` cho `active_uav_seconds`.
4. **Lõi dùng chung (`Y2-B-13`, `Y2-B-14`)**: Trả về cờ `stepped` từ `precision.py` khi FP16 overflow skip và sửa `RolloutBatchNorm1d` EMA / `MATD3` dead-UAV gradient leak.
