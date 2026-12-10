# BÁO CÁO KIỂM TOÁN ĐỘC LẬP V385 — DOMAIN W2 (DISCOVERY AGENT B)

- **Vai trò:** Discovery Agent B (Độc lập với Agent A — Kiểm toán lý thuyết RL, luồng gradient, bất biến dữ liệu active-path, replay, Masked Adam, AMP & checkpointing).
- **Mã nguồn kiểm toán (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v385/V385_FULL_SOURCE_ROOT_CAUSES_CPU_EVIDENCE_20261210/SOURCE`
- **Phạm vi:** Pipeline Neighbor82 đang chạy (`train_one_hop_power_v365.py`, `one_hop_world_v365.py`, các module `one_hop_*_v383.py`, `v380_neighbor82_schema.py`, `local_power_obs_v376.py`, `compact_actor_obs_v370.py`, `warmup_units_v380.py`, `train_joint_radio_v345.py`) và lõi MARL (`hybrid_matd3_v344.py`, `one_hop_replay_v383.py`, `masked_adam_v383.py`, `matd3/learner.py`, `masac/learner.py`, `models.py`, `precision.py`, `optimization.py`, `checkpoints.py`, `hybrid_replay.py`, `action_utils.py`, `schema.py`, `vanilla.py`, `vanilla_masac.py`).

## Tóm tắt tổng quan

Tổng số lỗi thực sự còn tồn tại hoặc phát sinh mới trên mã nguồn **V385**: **13 lỗi** (`W2-B-01` → `W2-B-13`).

| Phân loại `Reachability` | CRITICAL | HIGH | MEDIUM | Tổng |
| :--- | :---: | :---: | :---: | :---: |
| `ACTIVE_NEIGHBOR82` | 0 | 4 | 3 | **7** |
| `SHARED_CORE` | 1 | 2 | 1 | **4** |
| `LEGACY` | 1 | 1 | 0 | **2** |
| **Tổng cộng** | **2** | **7** | **4** | **13** |

### Các lỗi V382 đã được xác minh là ĐÃ SỬA ĐÚNG trong V385 (không tính vào danh sách lỗi mở)
1. **`optimization.py:26-28`** (`V382-V1-C05`): `gradient_norm_and_clip` nay trả sớm `torch.zeros((), device=parameters[0].device if parameters else "cpu")` trước nhánh `UAV_FAST_GRAD_CLIP`, không còn trả tensor CPU cho actor rỗng gradient trên CUDA.
2. **`matd3/learner.py:429-450`** (`V382-V2-C24`): `MATD3.update_targets` đã đồng bộ buffer `BatchNorm` bằng `target_buffer.lerp_(source_buffer, tau)` cho buffer float và `copy_` cho `num_batches_tracked` (integer).
3. **`hybrid_matd3_v344.py:139-144, 270-272, 286-300`**: Đã thêm `_mask_inactive_cont` (gán công suất chuẩn hóa `-1.0` cho UAV chết thay vì `0.0`), che mặt nạ `active_weight` trong `policy_q`/`reg`, và bỏ qua `actor_opt[i].step()` khi toàn bộ batch của UAV `i` đều đã cạn pin.
4. **`masked_adam_v383.py` + `masac/learner.py:62, 418`**: Đã thay thế cơ chế rollback `torch.where` gây hỏng moment Adam bằng `MaskedAdamV383` có đồng hồ `step` độc lập theo từng tọa độ.
5. **`train_one_hop_power_v365.py:354-361` + `train_joint_radio_v345.py:72-86`**: Đã miễn trừ phần năng lượng `IDLE` tĩnh không điều khiển được trong phần thưởng cho các UAV sống xuyên suốt bước (tuy nhiên vẫn còn lỗ hổng biên khi UAV chết giữa bước — xem `W2-B-03`).

---

## PHẦN I — CÁC LỖI TRÊN ĐƯỜNG CHẠY CHÍNH (`ACTIVE_NEIGHBOR82`)

### [W2-B-01] Ô nhiễm UAV đã cạn pin vào thống kê `mean_p_hello_w`, `mean_p_data_w` và trễ 1 bước ở `prior_hello`/`prior_data`
- **Severity:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `OPEN (V382-V1-C08 chưa đóng triệt để trên nhánh thống kê/observation)`
- **File:Line:** `scripts/gpu/train_one_hop_power_v365.py:260-269, 319, 401-402, 455-456`
- **Bằng chứng code:**
```python
# train_one_hop_power_v365.py:260-269
active=obs[...,9].detach().cpu()>.5
# Inactive radio settings use normalized -1 (P_MIN), for every cap/mode.
h=torch.where(active,h,torch.full_like(h,P_MIN))
d=torch.where(active,d,torch.full_like(d,P_MIN))
...
power_hello_sum+=float(h.sum())
power_data_sum+=float(d.sum())

# train_one_hop_power_v365.py:319 & 401-402
next_obs=hop_observation95_v365(world,h,d,max_power_w=max_learned_power_w).detach().clone()
...
prior_hello=torch.where(done[:,None],torch.full_like(h,POWER_REF),h).detach()
prior_data=torch.where(done[:,None],torch.full_like(d,POWER_REF),d).detach()

# train_one_hop_power_v365.py:455-456
'mean_p_hello_w':power_hello_sum/(envs*6*end_step),
'mean_p_data_w':power_data_sum/(envs*6*end_step),
```
- **Nguyên nhân gốc:** V383/V385 đã sửa giá trị hành động replay cho UAV chết từ `0.0` (`262.5 mW`) về `-1.0` (`P_MIN = 0.025 W`), nhưng `power_hello_sum` và `power_data_sum` vẫn cộng dồn `P_MIN = 0.025 W` cho mọi UAV chết rồi chia cho tổng `envs * 6 * end_step` thay vì chỉ tính trung bình trên số lượt UAV đang hoạt động (`active.sum()`). Đồng thời, khi một UAV chết *trong* bước `t` (`active` trước bước là `True`, sau bước `battery == 0`), `h` và `d` của nó vẫn mang công suất lúc còn sống (ví dụ `0.100 W`) đi vào `next_obs` của bước `t` và `obs` đầu bước `t+1`, chỉ đến bước `t+1` mới nhảy về `0.025 W`.
- **Phản ví dụ / Chứng minh định lượng (Python/NumPy):**
  Giả sử các UAV sống phát ở `0.100 W`, và $k \in \{0, 2, 3, 5\}$ trên 6 UAV đã hết pin (`h = d = 0.025 W`):
  - `dead=2/6`: trung bình thực của UAV sống = `0.1000 W`, báo cáo = `0.0750 W` (sai lệch **`-25.0%`**).
  - `dead=3/6`: báo cáo = `0.0625 W` (sai lệch **`-37.5%`**).
  - `dead=5/6`: báo cáo = `0.0375 W` (sai lệch **`-62.5%`**).
  Điều này làm sai lệch trực tiếp mọi bảng so sánh công suất RF giữa các arm (`learned_both` vs `fixed_100mw`) khi tốc độ cạn pin khác nhau.

---

### [W2-B-02] `neighbor82_gcs_metrics` bị `world.auto_reset_gpu()` xóa sạch sau khi kết thúc episode, mâu thuẫn với `neighbor82_production_metrics`
- **Severity:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `NEW_IN_V385 / OPEN`
- **File:Line:** `scripts/gpu/train_one_hop_power_v365.py:394-400, 465-469`; `research/zhang_xue/src/zhang_xue/gpu/metrics_v312.py:22-51`
- **Bằng chứng code:**
```python
# train_one_hop_power_v365.py:394-400
capture_completed_episodes(world,reward,episode_state)
if bool(done.any()):
    world.auto_reset_gpu()
    ...
# train_one_hop_power_v365.py:465-469 (sau khi kết thúc vòng lặp)
if neighbor82_v377:
    from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381
    from zhang_xue.gpu.metrics_v313 import read_neighbor82_production_metrics_v381
    result['neighbor82_gcs_metrics']=read_neighbor82_gcs_metrics_v381(world.network)
    result['neighbor82_production_metrics']=read_neighbor82_production_metrics_v381(world.network)
```
Trong khi `metrics_v312.py:35-43` đọc các bộ đếm **theo từng episode** (`pdr_gcs_offered`, `pdr_gcs_received`, `stats_gcs_delivery_delay_us_v312`, `stats_gcs_delivery_bits_v312`, `stats_gcs_hops_v312`, `now - mission_epoch_us`), vốn bị `world.auto_reset_gpu()` đặt về `0` mỗi khi `done[e]` xảy ra. Ngược lại, `metrics_v313.py:50-53` đọc các bộ đếm cộng dồn xuyên episode (`v313_gcs_offered_total`, `v313_gcs_received_total`).
- **Nguyên nhân gốc:** `read_neighbor82_gcs_metrics_v381(world.network)` chỉ được gọi một lần ở cuối hàm `run_one_hop_cpu_v365` sau khi các episode hoàn thành đã bị `auto_reset_gpu()` xóa sạch bộ đếm mạng.
- **Phản ví dụ / Tác động:** Khi chạy huấn luyện dài (ví dụ `steps = 600` với `episode_len = 300`, tức `done` kích hoạt đúng tại bước `299` và `599`), tại `t = 599` `world.auto_reset_gpu()` xóa sạch toàn bộ `pdr_gcs_offered`/`pdr_gcs_received`. Sau vòng lặp, `result['neighbor82_gcs_metrics']` báo **`0` gói offered / `0` gói received / `PDR = 0.0`**, trong khi `result['gcs_packets']` và `result['neighbor82_production_metrics']` có hàng trăm gói!

---

### [W2-B-03] `radio_idle_baseline_j` dùng mặt nạ `active` trước bước tạo trợ cấp phần thưởng giả (tới `+2.0`/UAV chết) khi UAV cạn pin giữa bước
- **Severity:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `NEW_IN_V385 / OPEN (phát sinh từ bản vá V385 của V382-V2-C15)`
- **File:Line:** `scripts/gpu/train_one_hop_power_v365.py:260, 354-361`; `scripts/gpu/train_joint_radio_v345.py:72-90`; `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_listen_v345.py:20-21`
- **Bằng chứng code:**
```python
# train_one_hop_power_v365.py:354-361
# Active-mask snapshot came from the observation BEFORE this step.
idle_baseline=active.to(torch.float32).sum(-1)*float(idle_power_w*world.params.dt_s)
sum_fields['radio_idle_baseline_exempt_j']+=float(idle_baseline.sum())
reward=_reward_from_novel_gcs_evidence_v362(..., joules, tries, ..., radio_idle_baseline_j=idle_baseline)

# radio_listen_v345.py:20-21 (chạy SAU khi trừ năng lượng bay/TX trong step)
net.radio_listen_energy_j[e,u]=0.0
if net.radio_alive[e,u]==wp.uint8(0):return
```
- **Nguyên nhân gốc:** Trong một bước mô phỏng, nếu UAV `u` còn pin ở đầu bước (`active[e, u] == True`), nhưng cạn pin trong pha trừ năng lượng bay/TX (`battery[e, u] <= 0.0` → `net.radio_alive[e, u] = 0`) trước khi kernel `apply_radio_listen_energy_v345` chạy, thì `radio_listen_energy_j[e, u]` được gán bằng `0.0 J`. Tuy nhiên `train_one_hop_power_v365.py:356` lại dùng mặt nạ `active` **trước bước** để tính `idle_baseline`, vẫn cộng `idle_power_w * dt_s = 0.2 J` cho UAV vừa chết đó. Khi hàm thưởng tính `avoidable_energy = clamp(radio_energy - idle_baseline, min=0.0)` ở cấp **toàn world**, lượng `0.2 J` ảo này triệt tiêu trực tiếp chi phí TX/RX thực tế của 5 UAV còn sống!
- **Phản ví dụ / Chứng minh định lượng (Python/NumPy):**
  Giả sử `idle_power_w = 0.2 W`, `dt_s = 1.0 s`. Trên bước `t`, 5 UAV sống mỗi chiếc tiêu thụ `0.04 J` TX + `0.192 J` IDLE = `0.232 J` (tổng năng lượng tránh được thực = `5 × 0.032 = 0.160 J`), còn UAV thứ 6 chết do bay (`radio_listen_energy_j = 0.0 J`, `tx = 0.0 J`):
  - `radio_energy_world = 1.160 J`.
  - `idle_baseline` (lỗi, dùng pre-step `active = 6`) = `1.200 J` → `avoidable_bug = max(0, 1.160 - 1.200) = 0.000 J`.
  - `idle_baseline` (đúng, chỉ tính 5 UAV có `radio_listen_energy_j` được sạc) = `1.000 J` → `avoidable_true = 0.160 J`.
  - Sai số phần thưởng: `-10.0 * 0.000 - (-10.0 * 0.160) =` **`+1.600` (tối đa `+2.000` mỗi UAV chết)**. Điều này vẫn để lại tín hiệu thưởng dương giả đúng tại bước UAV chết.

---

### [W2-B-04] `HybridMATD3V344`: Thiếu regularization cho logit rời rạc (bão hòa Gumbel-Softmax), target Polyak trôi khi tất cả UAV chết, `epsilon` không suy giảm & 6× critic trùng lặp
- **Severity:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `OPEN (V382-V2-C04)`
- **File:Line:** `uav_network/algorithms/baselines/hybrid_matd3_v344.py:83, 88-89, 150, 222-237, 261-335`; `scripts/gpu/train_one_hop_power_v365.py:217`
- **Bằng chứng code:**
```python
# hybrid_matd3_v344.py:298-300
reg=(raw[:,:self.actor_policy_cont_dim].square().mean(dim=-1)*active_weight).sum()/active_weight.sum().clamp_min(1.)
policy_q=(q(qinput).flatten()*active_weight).sum()/active_weight.sum().clamp_min(1.)
loss=-policy_q+.001*reg

# hybrid_matd3_v344.py:312 & 330-334
result['actor_loss']=actor_loss_sum/max(1,optimized_actors)
...
for src,dst in ((self.actors,self.target_actors), ...):
    for p,q in zip(src.parameters(),dst.parameters()):
        q.lerp_(p,self.tau)
```
- **Nguyên nhân gốc & phân tích toán học:**
  1. **Không regularize logit rời rạc (`raw[:, actor_policy_cont_dim:]`):** `reg` ở dòng 298 chỉ phạt nhánh liên tục. Trong Straight-Through Gumbel-Softmax (`tau = 1.0` cố định), nếu chênh lệch logit $\Delta z$ tăng lên do Adam không bị chặn, đạo hàm softmax $\frac{\partial p}{\partial z} = p(1 - p)$ triệt tiêu nhanh về `0`, làm đóng băng vĩnh viễn nhánh chọn next-hop (chứng minh số: $\Delta z = 10 \implies p(1-p) = 4.54\times 10^{-5}$; $\Delta z = 20 \implies 2.06\times 10^{-9}$; $\Delta z = 40 \implies 0.0$ trong FP32/FP64).
  2. **Trôi target & báo sai `actor_loss` khi `optimized_actors == 0`:** Nếu mọi mẫu trong minibatch đều có toàn bộ 6 UAV hết pin, vòng lặp `for i in range(N)` bỏ qua cả 6 actor (`optimized_actors == 0`), nhưng dòng 312 vẫn gán `result['actor_loss'] = 0.0` (thay vì `None`), và dòng 330-334 vẫn thực thi `target_actors.lerp_(actors, tau)` dù không có bước cập nhật actor nào diễn ra.
  3. **Thiếu lịch suy giảm khám phá (`epsilon` cố định = `0.3`):** `train_one_hop_power_v365.py:217` gọi `model.act(obs, epsilon=1. if in_warmup else epsilon)` suốt quá trình huấn luyện không có decay, và `noise_std=0.1`, `lr=3e-4`, `gumbel_tau=1.0` đều hardcode trong `HybridMATD3V344`.
  4. **6× Twin Critic tập trung trùng lặp mục tiêu:** Dòng 88-89 tạo 12 mạng MLP độc lập (`critic1[0..5]`, `critic2[0..5]`), nhưng dòng 245 huấn luyện cả 6 cặp trên **cùng một phần thưởng đội vô hướng `r`**, làm tăng 6× chi phí tính toán và gây lệch ước lượng $Q_i(s, \mathbf{a})$ giữa các UAV cho cùng một hàm giá trị đội.

---

### [W2-B-05] `active_uav_seconds` hardcode `dt_s == 1.0` và `episode_summary` tính sai `mean_target_coverage` khi có episode `targets == 0`
- **Severity:** `MEDIUM`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `OPEN (V382-V2-C05 + lỗi mới trong one_hop_episode_metrics_v383.py)`
- **File:Line:** `scripts/gpu/train_one_hop_power_v365.py:318`; `scripts/gpu/one_hop_episode_metrics_v383.py:19, 24-26, 34-39`
- **Bằng chứng code:**
```python
# train_one_hop_power_v365.py:318
sum_fields['active_uav_seconds']+=int((battery_pre>0).sum())

# one_hop_episode_metrics_v383.py:19, 24-26, 35-37
target_coverage=tp/targets if targets else None,
...
for key in ('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage'):
    if record[key] is not None:
        state['totals'][key]=state['totals'].get(key,0.0)+record[key]
...
n=state['episodes']
return dict(episodes=n,
    **{'mean_'+key:(total/n if n else None) for key,total in state['totals'].items()}, ...)
```
- **Nguyên nhân gốc:**
  1. Dòng 318 cộng số UAV đang sống theo bước mà bỏ quên hệ số `* float(world.params.dt_s)` (trong khi dòng 356 ngay phía dưới có dùng `world.params.dt_s`). Nếu `dt_s = 0.5`, `active_uav_seconds` bị phóng đại đúng **2×**.
  2. Trong `one_hop_episode_metrics_v383.py`, khi một episode không có mục tiêu (`targets == 0`), `record['target_coverage']` là `None` nên không cộng vào `state['totals']['target_coverage']`, nhưng `episode_summary` lại chia `total` cho `n = state['episodes']` (tổng mọi episode) thay vì số episode có `target_coverage is not None`.
- **Phản ví dụ (Python/NumPy):** 4 episode có coverage lần lượt `[0.8, 0.9, 1.0, None]`: trung bình thực = `0.9000`, nhưng `episode_summary` trả về `2.7 / 4 = 0.6750` (sai lệch **`-25.0%`**).

---

### [W2-B-06] Rủi ro tái lập checkpoint/resume trong `one_hop_checkpoint_v383.py` (`cuda_rng` crash khi đổi số GPU, thiếu `random.seed(seed)`, khóa `world_arrays` phụ thuộc cấp phát trễ)
- **Severity:** `MEDIUM`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `NEW_IN_V385 / OPEN`
- **File:Line:** `scripts/gpu/one_hop_checkpoint_v383.py:37-42, 57-58, 70-71, 85-86`; `scripts/gpu/train_one_hop_power_v365.py:131-132, 186-197`
- **Bằng chứng code:**
```python
# train_one_hop_power_v365.py:131-132
torch.manual_seed(seed);np.random.seed(seed)
rng=np.random.default_rng(seed)

# one_hop_checkpoint_v383.py:57-58, 70-71, 85-86
'numpy_rng':pack(np.random.get_state()),'python_rng':random.getstate(),
'cuda_rng':torch.cuda.get_rng_state_all() if model.device.type=='cuda' else []
...
if arrays.keys()!=saved['world'].keys():raise ValueError('Checkpoint Warp array layout mismatch')
...
if saved['cuda_rng']:torch.cuda.set_rng_state_all(saved['cuda_rng'])
```
- **Nguyên nhân gốc:**
  1. **Crash resume khi đổi số lượng GPU:** `save_one_hop_checkpoint` lưu `torch.cuda.get_rng_state_all()` (danh sách có độ dài = tổng số GPU vật lý, ví dụ 2 trên Kaggle 2×T4), nhưng `training_contract` chỉ ghi `learner_device='cuda:0'`. Khi resume trên máy 1 GPU, `torch.cuda.set_rng_state_all(saved['cuda_rng'])` ném `IndexError` / `RuntimeError` do lệch độ dài danh sách thiết bị (đáng lẽ chỉ lưu/khôi phục `torch.cuda.get_rng_state(model.device)`).
  2. **Thiếu `random.seed(seed)` lúc khởi tạo:** `train_one_hop_power_v365.py:131` seed `torch` và `numpy` nhưng không gọi `random.seed(seed)`, dù checkpoint lại lưu/khôi phục `random.getstate()`.
  3. **Kiểm tra `arrays.keys() != saved['world'].keys()` dễ vỡ:** `train_one_hop_power_v365.py:188` phải gọi giả `hop_observation95_v365(...)` để ép cấp phát mảng lazy `_v347_sender_id_peer_scratch` trước khi so khóa với checkpoint. Bất kỳ mảng `wp.array` nào được cấp phát trễ trong `step_radio_power` (hoặc plugin/ablation mới) sẽ làm vỡ resume bằng `ValueError('Checkpoint Warp array layout mismatch')`.

---

### [W2-B-07] Lệch biên TTL `328–350 us` giữa `hello_rx_at_us` (TX start) và `route_expiry` (TX end + TTL) trong action mask Neighbor82
- **Severity:** `MEDIUM`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `OPEN (V382-V3-C25)`
- **File:Line:** `scripts/gpu/one_hop_world_v365.py:50-59`
- **Bằng chứng code:**
```python
# one_hop_world_v365.py:50-59
if d.enable_peer_telemetry != 0:
    last=int(s.hello_rx_at_us[e,u,neighbor])
    if last<0 or s.now[e]<last or s.now[e]-last>=ROUTE_TTL_US:
        return False
if int(s.route_hop[e,u,neighbor])!=neighbor:
    return False
if int(s.route_dist[e,u,neighbor])!=1:
    return False
if s.route_expiry[e,u,neighbor]<=s.now[e]:
    return False
```
- **Nguyên nhân gốc:** `_one_hop_allowed_v365` kiểm tra đồng thời hai mốc thời gian không đồng nhất: `hello_rx_at_us` lưu thời điểm bắt đầu phát HELLO (`TX start`), trong khi `route_expiry = rx_end + ROUTE_TTL_US` tính từ thời điểm kết thúc nhận (`TX end`). Trong cửa sổ `~328–350 us` sát hạn TTL, tuyến vẫn còn hạn trong bảng định tuyến (`route_expiry > now`) nhưng bị action mask loại bỏ sớm do `now - hello_rx_at_us >= ROUTE_TTL_US`, gây bất nhất giữa bảng neighbor vật lý và action mask của actor.

---

## PHẦN II — CÁC LỖI LÕI MARL DÙNG CHUNG (`SHARED_CORE`)

### [W2-B-08] `MASAC` vẫn không chặn (`clamp`) `log_alpha` (nguy cơ tràn `inf`/`NaN`) và `_sample()` không che mặt nạ `probs`/`logs` cho UAV chết
- **Severity:** `CRITICAL`
- **Reachability:** `SHARED_CORE`
- **V385_Status:** `OPEN (V382-V2-C08 mới sửa phần MaskedAdamV383; còn 2 lỗi nghiêm trọng)`
- **File:Line:** `uav_network/algorithms/masac/learner.py:54-55, 91-109, 268, 281-298, 378-396, 411-434`
- **Bằng chứng code:**
```python
# masac/learner.py:91-109
continuous, parts, probs, logs = actor.sample(actor_observation, deterministic, mask, return_parts=True)
logs = logs.masked_fill(probs == 0, 0)
active = (observation[:, 9] > .5).to(continuous.dtype)
continuous = continuous * active[:, None]
...
conditional_logp = (...) * active
return continuous, conditional_logp, probs, logs  # <-- probs & logs KHÔNG được che bởi active!

# masac/learner.py:378-396 & 423-434
loss = (alpha_c[i] * logp + (probs * (alpha_d[i] * log_probs - q)).sum(-1)).mean()
...
alpha_loss = (temperature_c * (hc - tc) * available_c + temperature_d * (hd - td) * available_d).sum()
alpha_grad = alpha_step(alpha_loss, self.alpha_optimizer,
               [self.log_alpha_continuous, self.log_alpha_discrete], a.grad_clip_norm, collect_metrics)
# <-- KHÔNG có clamp_(LOG_ALPHA_MIN, LOG_ALPHA_MAX) sau alpha_step!
```
- **Nguyên nhân gốc:**
  1. **Không chặn `log_alpha_continuous` và `log_alpha_discrete`:** Trái với `VanillaMASAC` (`vanilla_masac.py:190-191` chặn `[-10.0, 2.0]`), `MASAC` không hề chặn `log_alpha`. Khi chính sách suy biến cục bộ ($H < H_{\text{target}}$) — đặc biệt với `temperature_loss == "alpha"` nơi gradient tỷ lệ thuận với $\exp(\log\alpha)$ — `log_alpha` tăng không giới hạn cho tới khi `exp(log_alpha)` tràn thành `inf`, tạo ra `0 * inf = NaN` trong `alpha_d * (probs * log_probs)`.
  2. **Rò rỉ gradient & entropy từ UAV đã chết (`active == 0`):** Trong `_sample()`, `continuous` và `conditional_logp` được nhân với `active`, nhưng `probs` và `logs` hoàn toàn **không bị ép về SILENT `[1, 0, ..., 0]` và `0.0`**! Hệ quả:
     - Trong `update_actor` (dòng 378), UAV chết vẫn góp phần tử `(probs * (alpha_d * log_probs - q)).sum(-1)` vào `loss`, đẩy gradient sai vào đầu ra rời rạc của actor.
     - Trong `update_critic` (dòng 281, 295), UAV chết vẫn cộng `probs * log_probs` vào `entropy_bonus` của mục tiêu Bellman mềm.
     - Khi `mask_aware_discrete_entropy_target=False` (dòng 394-395), `target_d = ratio * log(K)` vẫn dương trên cả những hàng UAV chết (có `H_d = 0`), ép `alpha_d` tăng vô hạn.
- **Phản ví dụ / Chứng minh định lượng (Python/NumPy):**
  Với `initial_alpha = 0.2` (`log_alpha = -1.6094`), `lr = 3e-4`, khi chính sách rơi vào trạng thái đơn điệu ($H_{\text{cur}} = 0 < H_{\text{tgt}} = 1.5$), mỗi bước Adam tăng `log_alpha` xấp xỉ `+lr`:
  - Dưới FP16 AMP: `exp(log_alpha)` tràn `65504` (`inf`) tại `log_alpha = 11.09` sau **~42.332 bước cập nhật**.
  - Dưới FP32: tràn `inf` tại `log_alpha = 88.72` sau **~301.108 bước cập nhật**.

---

### [W2-B-09] `MATD3`: Rò rỉ gradient UAV chết, `RolloutBatchNorm1d` cập nhật thống kê BN 2×–3× trên cùng 1 batch, và `canonical_continuous` vẫn đặt RF power chết về `0.0` (`262.5 mW`)
- **Severity:** `HIGH`
- **Reachability:** `SHARED_CORE`
- **V385_Status:** `OPEN (V382-V1-C08 + lỗi mới phát hiện ở RolloutBatchNorm1d)`
- **File:Line:** `uav_network/algorithms/matd3/learner.py:109-143, 155-201, 298-378`; `uav_network/algorithms/core/models.py:14-27`; `uav_network/algorithms/core/action_utils.py:6-33`
- **Bằng chứng code:**
```python
# action_utils.py:20-26
def canonical_continuous(continuous, observation, destination, *, learn_power=True):
    active = (observation[..., 9] > .5).to(continuous.dtype)
    if continuous.shape[-1] == 2:
        return continuous * active[..., None]
    return torch.cat((continuous[..., :-1] * active[..., None],
                      continuous[..., -1:] * (active * (destination != 0) * learn_power)[..., None]), -1)

# matd3/learner.py:337-350 (chạy trong grad_enabled=True)
regularization = (self._actor_output_regularization(data["observation"]) if a.actor_output_regularization > 0 else None)
pre_tanh_pen = ([self._actor_at(i).pre_tanh_penalty(...) ...] if a.pre_tanh_reg > 0 else None)
candidate_actions = self._actor_actions(data["observation"], relaxed_discrete=True)
```
- **Nguyên nhân gốc:**
  1. **`RolloutBatchNorm1d` bị đột biến 2×–3× trên cùng 1 batch:** `RolloutBatchNorm1d.forward` (`models.py:23`) chỉ đóng băng thống kê BN khi `not torch.is_grad_enabled()`. Trong `MATD3.update_actor` (`grad_enabled=True`), khi bật `actor_batch_norm=True` cùng `actor_output_regularization > 0` và/hoặc `pre_tanh_reg > 0`, `actor.encoder(obs)` bị gọi lặp lại **2 lần hoặc 3 lần liên tiếp** trên cùng một minibatch! Mỗi lần gọi đều cập nhật `running_mean`/`running_var` và tăng `num_batches_tracked`, làm sai lệch momentum hiệu dụng của BN từ `0.100` lên **`0.190` (2×)** hoặc **`0.271` (3×)** (`1 - (1 - 0.1)^3`).
  2. **Rò rỉ gradient UAV chết trong `MATD3`:** Khác với `HybridMATD3V344`, `MATD3.update_actor` không nhân `q1`, `regularization`, `pre_tanh_pen` với mặt nạ `active`, và `_actor_action`/`_actor_actions`/`act_batch`/`target_actions` không ép `discrete` về SILENT khi `obs[..., 9] <= 0.5` (`valid_destinations` chỉ gán `mask[..., 0] = True`, không xóa các bit `1..K-1`).
  3. **`canonical_continuous` vẫn đặt RF power về `0.0` (`262.5 mW`):** Khi `active == 0` hoặc `destination == 0` (SILENT) trên ABI 3D/4D có RF head, `action_utils.py:26` và `32` nhân tọa độ RF với `0` → giá trị chuẩn hóa `0.0`, tương ứng **`262.5 mW`** (sai lệch `+237.5 mW` so với `P_MIN = 25.0 mW` tại `-1.0`).

---

### [W2-B-10] `MixedPrecision` (FP16 AMP): Bỏ qua bước optimizer do tràn gradient (`skipped += 1`) nhưng vẫn tăng đồng hồ `updates`/`actor_updates`, chạy `update_targets()` và báo sai `critic_gradient_clipped = 1.0`
- **Severity:** `HIGH`
- **Reachability:** `SHARED_CORE`
- **V385_Status:** `NEW_IN_V385 / OPEN`
- **File:Line:** `uav_network/algorithms/core/precision.py:138-160`; `uav_network/algorithms/matd3/learner.py:280-296, 408, 452-457`; `uav_network/algorithms/masac/learner.py:317-330, 418-434, 457-461`
- **Bằng chứng code:**
```python
# precision.py:139-160
if torch.isfinite(torch.stack(norms)).all():
    ...
    count["applied"] += 1
else:
    ...
    count["skipped"] += 1
return norms  # trả về norms chứa inf/nan, KHÔNG báo hiệu bước bị skip cho caller!

# matd3/learner.py:284, 295, 408, 452-456
self.updates += 1
"critic_gradient_clipped": (critic_grad > a.grad_clip_norm).float() * (a.grad_clip_mode != "none")
...
self.actor_updates += 1
...
if self.updates % self.config.matd3.policy_delay == 0:
    result.update(self.update_actor(batch, collect_metrics))
    self.update_targets()
```
- **Nguyên nhân gốc:** Khi `amp_mode="fp16"` gặp tràn gradient, `MixedPrecision._step` bỏ qua hoàn toàn `optimizer.step()` và giảm `GradScaler` scale, nhưng trả về `norms` (chứa `inf`/`nan`) mà không thông báo cho `MATD3`/`MASAC` biết bước cập nhật đã bị hủy. Hệ quả:
  1. `self.updates` và `self.actor_updates` vẫn tăng như thể bước đã thực thi (làm lệch nhịp `policy_delay` trong `MATD3` và đẩy sớm lịch `discrete_entropy_target_ratio()` trong `MASAC`).
  2. `self.update_targets()` vẫn thực thi Polyak `lerp_` về phía trọng số cũ chưa cập nhật.
  3. Trong `MASAC.update_actor`, dù `actor` bị skip do overflow, `alpha_step` (dòng 432) vẫn chạy tiếp với `scaler["alpha"]` trên chính batch đó.
  4. Biểu thức `(critic_grad > a.grad_clip_norm)` cho `inf > 10.0 == True`, ghi nhận sai **`critic_gradient_clipped = 1.0`** thay vì `0.0` (step skipped).

---

### [W2-B-11] `HybridMeasuredReplay.state_dict(copy=False)` trả về view bộ nhớ sống gây aliasing ngầm và `checkpoints.py` không lưu trạng thái RNG
- **Severity:** `MEDIUM`
- **Reachability:** `SHARED_CORE`
- **V385_Status:** `NEW_IN_V385 / OPEN`
- **File:Line:** `uav_network/algorithms/core/hybrid_replay.py:207-221`; `uav_network/algorithms/core/checkpoints.py:21-78`
- **Bằng chứng code:**
```python
# hybrid_replay.py:207-214
def state_dict(self, *, copy=False):
    ...
    def compact(value, size):
        populated = value[:size]
        if copy:
            return populated.detach().cpu().clone()
        return populated if size == len(value) else populated.clone()
```
- **Nguyên nhân gốc:**
  1. Khi `copy=False` (giá trị mặc định) và buffer đã đầy (`size == len(value)`), `compact()` trả về **trực tiếp tensor nội bộ `self.cpu_data[name]` / `self.hot_data[name]` không sao chép**. Nếu tiến trình ghi checkpoint bất đồng bộ hoặc lưu bản chụp trong bộ nhớ rồi tiếp tục gọi `add_batch()`, dữ liệu trong `state_dict` bị ghi đè ngầm theo thời gian thực (data race / corrupted snapshot).
  2. `save_policy` / `load_policy` (`checkpoints.py:28-47, 54-78`) chỉ lưu trọng số, optimizer, precision và bộ đếm `updates`/`actor_updates`, hoàn toàn **không lưu trạng thái RNG** (`torch`, `cuda`, `numpy`, `python`), khiến việc resume `MATD3`/`MASAC` từ `save_policy` không thể tái lập chuỗi khám phá/Gumbel/reparameterization.

---

## PHẦN III — CÁC LỖI NHÁNH LEGACY (`LEGACY`)

### [W2-B-12] `VanillaMATD3`, `VanillaMASAC` & `GPUHybridReplayBuffer` còn nguyên loạt lỗi lý thuyết MARL và số học nghiêm trọng
- **Severity:** `CRITICAL`
- **Reachability:** `LEGACY`
- **V385_Status:** `OPEN (V382-V2-C11 chưa sửa trong V385)`
- **File:Line:** `uav_network/algorithms/baselines/vanilla.py:94-103, 174-189, 298-354`; `uav_network/algorithms/baselines/vanilla_masac.py:46-78, 130-198`
- **Bằng chứng code & 6 lỗi gốc còn mở:**
  1. **Đường tắt joint-team actor gradient thay vì CTDE counterfactual (`vanilla.py:341-343`, `vanilla_masac.py:164-168`):** Truyền đồng thời hành động đang có gradient của cả $N$ agent vào `critic(state, pred_cont, pred_disc)` thay vì giữ $N-1$ đồng đội cố định theo replay/detached khi cập nhật agent $i$, vi phạm định lý CTDE MADDPG/MATD3.
  2. **Không che mặt nạ UAV chết (`vanilla.py:298-350`, `vanilla_masac.py:46-78, 130-185`):** Không kiểm tra `obs[..., 9] > 0.5`; UAV chết vẫn nhận nhiễu khám phá, nhận gradient actor và đóng góp vào `_joint_entropy_term_v382` cùng `alpha_c_loss`/`alpha_d_loss`.
  3. **Trôi `log_alpha_d` khi `multi_opt.sum() == 0` (`vanilla_masac.py:128, 182-188`):** Dùng `torch.optim.Adam` thường thay vì `MaskedAdamV383`; khi batch không có trạng thái đa lựa chọn (`valid_counts > 1` toàn False), `log_alpha_d.grad == 0` nhưng `alpha_opt.step()` vẫn cập nhật `log_alpha_d` qua moment cũ.
  4. **Không chiếu hành động XY lên đĩa đơn vị (`vanilla.py:248, 303, 323`; `vanilla_masac.py:67`):** Actor/critic dùng hình vuông $[-1, 1]^2$ trong khi môi trường Warp chiếu về $\|\mathbf{a}\|_2 \le 1$. Tại góc `(1.0, 1.0)`, critic thấy norm `1.4142` còn Warp thực thi `(0.7071, 0.7071)` — sai lệch L2 **`0.4142` (`41.4%`)**.
  5. **Không kiểm tra non-finite loss/gradient (`vanilla.py:334, 347`, `vanilla_masac.py:159, 173`):** Gọi `clip_grad_norm_` với mặc định `error_if_nonfinite=False`; một gradient `NaN` sẽ phá hỏng toàn bộ trọng số trong im lặng.
  6. **`GPUHybridReplayBuffer` dùng FP16 cho `obs`/`state` và thiếu checkpointing (`vanilla.py:94-97, 177`):** Lưu `obs`/`next_obs`/`state`/`next_state` bằng `float16` (mất chính xác/underflow với tọa độ nhỏ và xác suất DS), lấy mẫu bằng CUDA RNG toàn cục (không có `Generator` riêng) và không có `state_dict()`/`load_state_dict()`.

---

### [W2-B-13] `train_joint_radio_v345.py` chưa nhận các bản vá V383–V385: UAV chết warmup vẫn thành `262.5 mW` và không miễn trừ `radio_idle_baseline_j`
- **Severity:** `HIGH`
- **Reachability:** `LEGACY`
- **V385_Status:** `OPEN (V382-V1-C08 & V382-V2-C15 chỉ vá ở train_one_hop_power_v365.py)`
- **File:Line:** `scripts/gpu/train_joint_radio_v345.py:138-144, 156, 189-196, 212-213, 261-262`
- **Bằng chứng code:**
```python
# train_joint_radio_v345.py:138-144
if in_warmup:
    cont=model._project_executed_xy(torch.rand_like(cont)*2-1)
    cont*= (obs[...,9:10]>.5)  # <-- gán cont[...,2:4] = 0.0 cho UAV chết!
...
p_hello=(.025+(.5-.025)*(cont[...,2]+1.)/2.).contiguous()  # 0.0 -> 0.2625 W (262.5 mW)!
p_data=(.025+(.5-.025)*(cont[...,3]+1.)/2.).contiguous()

# train_joint_radio_v345.py:189-190
reward=_reward_from_novel_gcs_evidence_v362(mission,novel,peer,radio_energy,tries,
      failed=wp.to_torch(world.buffers['failed']))  # <-- thiếu radio_idle_baseline_j!
```
- **Nguyên nhân gốc:** Trong khi `train_one_hop_power_v365.py` đã được vá bằng `model._mask_inactive_cont` và truyền `radio_idle_baseline_j`, runner `train_joint_radio_v345.py` vẫn giữ nguyên `cont *= (obs[..., 9:10] > .5)` (biến UAV chết thành **`262.5 mW`** thay vì `25.0 mW` trong cả `p_hello`/`p_data`, replay, `next_obs` và `mean_hello_power_w`) và gọi `_reward_from_novel_gcs_evidence_v362` không có `radio_idle_baseline_j` (giữ nguyên phạt `-10.0 * idle_energy` khuyến khích UAV cạn pin sớm).
