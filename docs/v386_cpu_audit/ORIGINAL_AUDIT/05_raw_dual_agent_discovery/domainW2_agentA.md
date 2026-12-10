# Báo cáo Kiểm toán Độc lập V385 — Domain W2 (Discovery Agent A)

- **Phạm vi**: Active Neighbor82 Pipeline (`scripts/gpu/train_one_hop_power_v365.py`, `one_hop_world_v365.py`, `one_hop_action_units_v383.py`, `one_hop_checkpoint_v383.py`, `one_hop_cli_v383.py`, `one_hop_episode_metrics_v383.py`, `v380_neighbor82_schema.py`, `train_joint_radio_v345.py`, `train_localobs_v376.py`), MARL Core & Baselines (`uav_network/algorithms/baselines/hybrid_matd3_v344.py`, `canonical_continuous.py`, `vanilla.py`, `vanilla_masac.py`, `uav_network/algorithms/core/one_hop_replay_v383.py`, `masked_adam_v383.py`, `hybrid_replay.py`, `checkpoints.py`, `models.py`, `optimization.py`, `precision.py`, `action_utils.py`, `configuration/schema.py`, `matd3/learner.py`, `masac/learner.py`).
- **Mã nguồn kiểm toán (READ-ONLY)**: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v385/V385_FULL_SOURCE_ROOT_CAUSES_CPU_EVIDENCE_20261210/SOURCE`
- **Tổng số lỗi phát hiện**: **18 lỗi** (`1 P0`, `11 P1`, `6 P2`) — gồm **7 lỗi mới phát sinh trong V383/V385 (`NEW_IN_V385`)** và **11 lỗi còn tồn đọng (`STILL_OPEN_IN_V385`)**.

---

## Tóm tắt Phân loại

| Nhóm Reachability | Tổng | P0 | P1 | P2 | NEW_IN_V385 | STILL_OPEN_IN_V385 |
|---|---:|---:|---:|---:|---:|---:|
| `ACTIVE_NEIGHBOR82` | 8 | 0 | 6 | 2 | 6 | 2 |
| `SHARED_CORE` | 8 | 1 | 5 | 2 | 1 | 7 |
| `LEGACY` | 2 | 0 | 0 | 2 | 0 | 2 |
| **Tổng cộng** | **18** | **1** | **11** | **6** | **7** | **11** |

---

## Phần 1: Active Neighbor82 Pipeline & Các Mô-đun V383/V385

### [W2-A-01] `mean_target_coverage` chia cho tổng số episode `n` thay vì số episode có mục tiêu (`targets > 0`) và gây schema drift
- **Severity**: `P1`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `NEW_IN_V385`
- **File:Line**: `scripts/gpu/one_hop_episode_metrics_v383.py:19, 23-26, 35-37`
- **Bằng chứng code**:
```python
# scripts/gpu/one_hop_episode_metrics_v383.py:19-26
target_coverage=tp/targets if targets else None,
...
state['episodes']+=1
for key in ('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage'):
    if record[key] is not None:
        state['totals'][key]=state['totals'].get(key,0.0)+record[key]

# scripts/gpu/one_hop_episode_metrics_v383.py:35-37
n=state['episodes']
return dict(episodes=n,
    **{'mean_'+key:(total/n if n else None) for key,total in state['totals'].items()},
```
- **Nguyên nhân gốc**: Khi một episode kết thúc với `targets == 0`, `record['target_coverage']` được gán `None` và bị bỏ qua không cộng vào `state['totals']['target_coverage']`, nhưng bộ đếm `state['episodes']` vẫn tăng `+1`. Tại `episode_summary`, mọi trường trong `state['totals']` đều dùng chung mẫu số `n = state['episodes']` thay vì đếm riêng số episode hợp lệ (`valid_counts[key]`). Ngoài ra, nếu mọi episode hoàn thành đều có `targets == 0`, khóa `'target_coverage'` không bao giờ được chèn vào `state['totals']`, làm mất khóa `'mean_target_coverage'` khỏi JSON đầu ra.
- **Phản ví dụ định lượng**: Xét 2 episode hoàn thành: Episode 1 có `targets=4, tp=4` (`target_coverage=1.0`), Episode 2 có `targets=0, tp=0` (`target_coverage=None`). Công thức thực tế trả về `mean_target_coverage = 1.0 / 2 = 0.5000` thay vì giá trị đúng `1.0000` (**sai số tương đối `-50.0%`**).

---

### [W2-A-02] `neighbor82_gcs_metrics` và `neighbor82_production_metrics` bị đọc sau `world.auto_reset_gpu()` ở bước cuối `end_step - 1`
- **Severity**: `P1`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `NEW_IN_V385`
- **File:Line**: `scripts/gpu/train_one_hop_power_v365.py:395-400, 465-469`
- **Bằng chứng code**:
```python
# scripts/gpu/train_one_hop_power_v365.py:395-400
if bool(done.any()):
    world.auto_reset_gpu()
    counters=_counters(world)
    peer_counter=world.network.data['stats_peer'].numpy().astype(np.int64).copy()
    previous={key:world.network.data[key].numpy().astype(np.int64).copy()
              for key in previous}
...
# scripts/gpu/train_one_hop_power_v365.py:465-469
if neighbor82_v377:
    from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381
    from zhang_xue.gpu.metrics_v313 import read_neighbor82_production_metrics_v381
    result['neighbor82_gcs_metrics']=read_neighbor82_gcs_metrics_v381(world.network)
    result['neighbor82_production_metrics']=read_neighbor82_production_metrics_v381(world.network)
```
- **Nguyên nhân gốc**: Trong V385, `train_one_hop_power_v365.py` đã bỏ trần `steps <= 1000` để huấn luyện dài nhiều episode. Tuy nhiên `read_neighbor82_gcs_metrics_v381(world.network)` và `read_neighbor82_production_metrics_v381(world.network)` chỉ đọc trực tiếp buffer hiện hành của `world.network` sau khi vòng lặp kết thúc — tức **sau** khi `world.auto_reset_gpu()` (dòng 396) đã xóa sạch bộ đếm của mọi world kết thúc ở bước cuối `t = end_step - 1` (và mọi episode trước đó cũng đã bị xóa khi reset).
- **Phản ví dụ định lượng**: Nếu mỗi episode kéo dài `L = 600` bước và chạy `steps = 600` (hoặc bội số `1200`, `6000`), tại `t = 599` tất cả `envs` đều `done == True`. Dòng 396 gọi `world.auto_reset_gpu()` xóa sạch toàn bộ bộ đếm mạng của episode vừa kết thúc, khiến dòng 468–469 đọc ra số liệu của trạng thái vừa reset (chỉ có 600 ms warmup HELLO, 0 gói DATA/GCS), làm sai lệch hoàn toàn báo cáo PDR/production cuối run.

---

### [W2-A-03] `radio_idle_baseline_j` cộng gộp toàn đội trước khi `clamp(min=0)` gây che lấp năng lượng TX/RX khi UAV chết giữa bước và phạt `0` khi `idle_power_w > P_TX_DC`
- **Severity**: `P1`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `NEW_IN_V385`
- **File:Line**: `scripts/gpu/train_one_hop_power_v365.py:356-361`; `scripts/gpu/train_joint_radio_v345.py:58-66, 72-86`; `scripts/gpu/v380_neighbor82_schema.py:93`
- **Bằng chứng code**:
```python
# scripts/gpu/train_one_hop_power_v365.py:356
idle_baseline=active.to(torch.float32).sum(-1)*float(idle_power_w*world.params.dt_s)

# scripts/gpu/train_joint_radio_v345.py:66, 85-86
energy=(us*1e-6+correction+radio_rx_idle).sum(-1)
...
avoidable_energy=torch.clamp(radio_energy-idle,min=0.)
shaping = 2.*novel_entries + .2*peer_novel_entries - 10.*avoidable_energy - .02*tries
```
- **Nguyên nhân gốc**: `idle_baseline` tính theo snapshot `active` **trước bước** (`obs[..., 9] > 0.5`) và cộng tổng trên cả 6 UAV rồi mới trừ khỏi tổng `radio_energy` của cả 6 UAV trước khi `clamp(min=0)`. Cách tính ở mức tổng đội này có hai lỗ hổng:
  1. **Che lấp năng lượng chéo giữa các UAV (Cross-agent masking)**: Nếu UAV `0` còn pin đầu bước (`active=True`, đóng góp `idle_power_w * dt_s = 0.2 J` vào `idle_baseline`) nhưng cạn pin sớm trong bước (năng lượng radio thực tế tiêu thụ `= 0 J` hoặc `< 0.2 J`), phần `0.2 J` dư ra sẽ triệt tiêu trực tiếp năng lượng TX/RX thực tế của 5 UAV còn lại.
  2. **Không ràng buộc `idle_power_w` so với công suất DC khi phát**: `v380_neighbor82_schema.py:93` cho phép `idle_power_w` trong `[0, 10] W`, trong khi công suất DC phát ở `P_RF = 0.025 W` là `P_TX_DC = 0.5 + 0.025/0.2 = 0.625 W`. Khi `idle_power_w > 0.625 W`, việc phát gói tin tiêu thụ **ít** năng lượng hơn đứng idle, dẫn đến `radio_energy < idle_baseline` và `avoidable_energy = 0` (phát sóng hoàn toàn miễn phí trong reward).
- **Phản ví dụ định lượng**:
  - *Chế độ 1*: Với `idle_power_w = 0.2 W, dt_s = 1.0 s`, cả 6 UAV đều `active` đầu bước → `idle_baseline = 1.200 J`. UAV 0 chết sớm (`0.000 J`), 5 UAV còn lại mỗi chiếc tiêu thụ `0.200 J` idle + `0.040 J` TX phụ trội (`0.240 J/UAV`) → `radio_energy = 1.200 J`. Kết quả: `avoidable_buggy = max(0, 1.200 - 1.200) = 0.000 J` (phạt `0.00`), trong khi giá trị đúng theo từng UAV là `avoidable_true = 5 * 0.040 = 0.200 J` (**bỏ sót mức phạt `-2.00` điểm reward**).
  - *Chế độ 2*: Với `idle_power_w = 1.0 W` (hợp lệ theo schema), `P_RF = 0.025 W` (`P_TX_DC = 0.625 W`), phát `100 ms`: `e_uav = 0.1 * 0.625 + 0.9 * 1.0 = 0.9625 J < 1.0000 J` → `clamp(e - idle, 0) = 0.0000 J`.

---

### [W2-A-04] `_normalize_prior_power_v385` tạo ra lệch hệ tọa độ giữa Observation và Executed Action / Critic, đồng thời bão hòa cứng về `+1.0` khi `max_learned_power_w < POWER_REF`
- **Severity**: `P1`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `NEW_IN_V385`
- **File:Line**: `scripts/gpu/train_joint_radio_v345.py:30-40`; `scripts/gpu/train_one_hop_power_v365.py:71, 150, 188, 203, 319, 401-402`; `uav_network/algorithms/baselines/hybrid_matd3_v344.py:57, 122-128`
- **Bằng chứng code**:
```python
# scripts/gpu/train_joint_radio_v345.py:38-40
if max_power_w == .025:
    return torch.zeros_like(power)
return torch.clamp(2.*(power-.025)/(max_power_w-.025)-1.,-1.,1.)

# uav_network/algorithms/baselines/hybrid_matd3_v344.py:57, 127
self._learned_power_scale=(self.learned_power_max_w-.025)/(.5-.025)
radios=-1.+(policy_cont[...,2:]+1.)*self._learned_power_scale

# scripts/gpu/train_one_hop_power_v365.py:150, 401-402
prior_hello=torch.full((envs,6),POWER_REF)   # POWER_REF = 0.1 W
prior_hello=torch.where(done[:,None],torch.full_like(h,POWER_REF),h).detach()
```
- **Nguyên nhân gốc**: Trong V385, `_normalize_prior_power_v385` chuẩn hóa `prior_hello`/`prior_data` trong observation về `[-1, +1]` theo dải `[0.025, max_learned_power_w]`, trong khi `HybridMATD3V344._policy_to_executed_cont` vẫn nén action lưu trong replay/critic về dải `[0.025, 0.5]` (`[-1.0, -0.684211]` khi `max_learned_power_w = 0.1 W`). Hai lỗi trực tiếp phát sinh:
  1. Critic nhận cùng một công suất vật lý ở hai tọa độ số học lệch hẳn nhau giữa `obs` (`prior_power`) và `action` (`executed_power`), làm mất tính nhất quán đơn vị giữa trạng thái quá khứ và hành động hiện tại.
  2. Dòng 71 cho phép `0.025 < max_learned_power_w <= 0.5` (ví dụ `0.05 W`), nhưng dòng 150 và 401–402 luôn khởi tạo `prior_hello = prior_data = POWER_REF = 0.1 W` khi reset. Khi `max_learned_power_w < 0.1`, giá trị reset `0.1 W` bị `torch.clamp(..., -1, 1)` cắt cứng thành `+1.0`, không thể phân biệt với mức công suất tối đa `max_learned_power_w`.
- **Phản ví dụ định lượng**:
  - Tại `max_learned_power_w = 0.1 W`:
    - `P = 0.0625 W`: `obs_coord = 0.000000` vs `critic_action_coord = -0.842105` (lệch `+0.842105`).
    - `P = 0.1000 W`: `obs_coord = +1.000000` vs `critic_action_coord = -0.684211` (lệch `+1.684211`).
  - Tại `max_learned_power_w = 0.05 W`: `obs_coord(0.10, 0.05) = +1.000000 == obs_coord(0.05, 0.05)` (mất hoàn toàn phân biệt ở bước reset).

---

### [W2-A-05] Lấy mẫu warmup vuông chiếu lên đĩa gây dồn xác suất `21.46%` lên biên `||xy||=1`, và nhiễu target smoothing bị lệch hướng xuyên tâm vào tâm
- **Severity**: `P1`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `STILL_OPEN_IN_V385`
- **File:Line**: `scripts/gpu/train_one_hop_power_v365.py:217-230`; `uav_network/algorithms/baselines/hybrid_matd3_v344.py:110-120, 157-159, 228-231`
- **Bằng chứng code**:
```python
# scripts/gpu/train_one_hop_power_v365.py:224-227
policy_random=torch.rand(
    (*act.shape[:2],model.actor_policy_cont_dim),device=act.device,
    dtype=act.dtype)*2-1
act=model._policy_to_executed_cont(policy_random)

# uav_network/algorithms/baselines/hybrid_matd3_v344.py:118-120, 228-230
xy=xy/torch.linalg.vector_norm(xy,dim=-1,keepdim=True).clamp_min(1.)
...
noise=(torch.randn_like(policy_cont)*self.target_noise).clamp(-self.target_noise_clip,self.target_noise_clip)
c=self._policy_to_executed_cont((policy_cont+noise).clamp(-1.,1.))
```
- **Nguyên nhân gốc**:
  1. Trong warmup, tọa độ `(ax, ay)` được lấy mẫu đều trên hình vuông `[-1, 1]^2` rồi chiếu xuyên tâm `xy / max(1, ||xy||)` lên đĩa đơn vị. Toàn bộ diện tích 4 góc vuông nằm ngoài hình tròn (`4 - pi`) bị ép thẳng lên đường tròn biên `||xy|| = 1`, tạo khối xác suất Dirac ở 4 góc `±45°`. Đồng thời dòng 217 vẫn gọi `model.act(obs, epsilon=1.)` để rồi dòng 227 ghi đè toàn bộ nhánh `continuous`, tiêu tốn RNG vô ích.
  2. Trong `_target_actions()` (dòng 228–230) và `act()` (dòng 158–159), nhiễu Gauss đối xứng được cộng vào `policy_cont` trước khi `.clamp(-1, 1)` và chiếu lên đĩa đơn vị. Với các hành động gần biên `||mu|| = 1`, nhiễu hướng ra ngoài bị cắt cụt còn nhiễu hướng vào tâm giữ nguyên, làm kỳ vọng hành động target bị kéo lùi về tâm (`E[proj(mu + eps)] < mu`).
- **Phản ví dụ định lượng** (200,000 mẫu Monte Carlo, seed=44):
  - Tỷ lệ mẫu warmup bị dồn lên đường tròn biên `||xy|| = 1`: thực nghiệm **`21.50%`**, lý thuyết chính xác `1 - pi/4 = 21.46%` (phân bố đều trên đĩa phải là `0%`).
  - Tại `mu = (1.0, 0.0)` với `target_noise = 0.2, clip = 0.5`: `E[proj_x] = 0.9109` (**độ lệch `-0.0891`**) và `E[||proj||] = 0.9311`.

---

### [W2-A-06] `one_hop_checkpoint_v383.py` dùng `torch.from_numpy(uint32)` cho MT19937, gọi `set_rng_state_all()` dễ crash khi khác số GPU, và không kiểm tra `isfinite` khi save/load
- **Severity**: `P1`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `NEW_IN_V385`
- **File:Line**: `scripts/gpu/one_hop_checkpoint_v383.py:21-24, 47-58, 66-87`
- **Bằng chứng code**:
```python
# scripts/gpu/one_hop_checkpoint_v383.py:21-24
def pack(value):
    if isinstance(value,np.ndarray):
        return {'__numpy_array__':torch.from_numpy(value.copy())}

# scripts/gpu/one_hop_checkpoint_v383.py:56-58, 84-86
'numpy_rng':pack(np.random.get_state()),'python_rng':random.getstate(),
'cuda_rng':torch.cuda.get_rng_state_all() if model.device.type=='cuda' else []}
...
np.random.set_state(unpack(saved['numpy_rng']));random.setstate(saved['python_rng'])
if saved['cuda_rng']:torch.cuda.set_rng_state_all(saved['cuda_rng'])
```
- **Nguyên nhân gốc**:
  1. **Crash khi đổi số lượng GPU giữa máy lưu và máy resume**: Dòng 58 lưu trạng thái RNG của *tất cả* GPU trên hệ thống (`get_rng_state_all()`), không phải chỉ `model.device`. Khi lưu trên máy 2×T4 (`len(cuda_rng) == 2`) rồi resume trên máy 1 GPU với cùng `learner_device='cuda:0'`, kiểm tra `contract` ở dòng 68 vượt qua bình thường, nhưng dòng 86 `torch.cuda.set_rng_state_all(saved['cuda_rng'])` ném lỗi `IndexError`/`RuntimeError` vì chỉ có 1 thiết bị CUDA.
  2. **Rủi ro tương thích `uint32` trong `numpy_rng`**: `np.random.get_state()[1]` là mảng `np.ndarray` có `dtype=uint32` dài 624 phần tử. `pack()` truyền trực tiếp vào `torch.from_numpy(...)`, sẽ ném `TypeError: can't convert np.ndarray of type numpy.uint32` trên PyTorch `< 2.3` và phụ thuộc kiểu `torch.uint32` thử nghiệm trên PyTorch mới hơn (cách chuẩn là ép `view(np.int32)` hoặc `int64` rồi khôi phục).
  3. **Thiếu kiểm tra tính hữu hạn**: Khác với `uav_network/algorithms/core/checkpoints.py:22-24`, `save_one_hop_checkpoint` và `restore_one_hop_checkpoint` không kiểm tra `torch.isfinite` cho trọng số `model` cũng như các mảng Warp của `world`, cho phép lưu/nạp âm thầm checkpoint chứa `NaN`/`Inf`.
- **Phản ví dụ định lượng**:
  - `np.random.get_state()[1].dtype == np.dtype('uint32')`, shape `(624,)`.
  - Lưu checkpoint trên Kaggle 2×T4 (`device_count() == 2` → `len(saved['cuda_rng']) == 2`) và resume trên Vast.ai 1×RTX (`device_count() == 1`, `learner_device='cuda:0'`): `saved['contract'] == contract` là `True`, sau đó `set_rng_state_all` truy cập GPU index `1` → crash ngay tại dòng 86.

---

### [W2-A-07] `--replay-capacity` bị từ chối khi đi kèm `--config`, buộc các profile JSON Neighbor82 mặc định cấp phát `500,000` transitions (`2.31 GB` RAM) ngay cả cho pilot 16 bước và trước khi kiểm tra `start_step >= end_step`
- **Severity**: `P2`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `NEW_IN_V385`
- **File:Line**: `scripts/gpu/one_hop_cli_v383.py:129-144`; `scripts/gpu/train_one_hop_power_v365.py:53, 152, 198-199`; `configs/v380_neighbor82_*.json`
- **Bằng chứng code**:
```python
# scripts/gpu/one_hop_cli_v383.py:129-143
operational={'help','config','output','learner_device','checkpoint_path','resume','checkpoint_interval','stop_after_steps'}
scientific_flags={opt for action in p._actions if action.dest not in operational for opt in action.option_strings}
...
if conflicts:
    p.error('scientific CLI flags cannot be combined with --config: ...')

# scripts/gpu/train_one_hop_power_v365.py:53, 152, 198-199
replay_capacity:int=500_000,
...
replay=JointTensorReplayV383(replay_capacity,actor_obs_dim)
...
if start_step>=end_step:raise ValueError('Resume must request steps beyond the saved checkpoint')
```
- **Nguyên nhân gốc**: `one_hop_cli_v383.py:129` không đưa `'replay_capacity'` vào tập `operational`, nên chạy `--config configs/v380_neighbor82_learned_actor90.json --replay-capacity 1000` bị CLI từ chối. Trong khi đó, cả 3 file `configs/v380_neighbor82_*.json` (mỗi file chỉ chạy `envs=2, steps=8` = 16 transitions) đều không khai báo `replay_capacity`, khiến `run_one_hop_cpu_v365` tự động rơi về mặc định `500_000` và cấp phát trước toàn bộ `JointTensorReplayV383` tại dòng 152 (ngay cả khi `resume` bị từ chối ở dòng 199).
- **Phản ví dụ định lượng**: Với `capacity = 500_000, obs_dim = 90`:
  $$\text{allocated\_bytes} = 500{,}000 \times (2 \times 6 \times 90 + 6 \times 4 + 6 \times 8 + 1 + 1) \times 4 = 2{,}308{,}000{,}000\text{ bytes} \approx 2.308\text{ GB } (2.149\text{ GiB})$$
  chỉ để lưu **16 transitions** (`73.9 KB` dữ liệu thực tế — lãng phí bộ nhớ gấp **31,250×**).

---

### [W2-A-08] `mean_p_hello_w`/`mean_p_data_w` bị pha loãng bởi UAV đã chết (`P_MIN=0.025 W`) và `active_uav_seconds` bỏ qua `world.params.dt_s`
- **Severity**: `P2`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `STILL_OPEN_IN_V385`
- **File:Line**: `scripts/gpu/train_one_hop_power_v365.py:262-269, 318, 455-456`
- **Bằng chứng code**:
```python
# scripts/gpu/train_one_hop_power_v365.py:262-269, 318, 455-456
h=torch.where(active,h,torch.full_like(h,P_MIN))
d=torch.where(active,d,torch.full_like(d,P_MIN))
...
power_hello_sum+=float(h.sum())
power_data_sum+=float(d.sum())
...
sum_fields['active_uav_seconds']+=int((battery_pre>0).sum())
...
'mean_p_hello_w':power_hello_sum/(envs*6*end_step),
'mean_p_data_w':power_data_sum/(envs*6*end_step),
```
- **Nguyên nhân gốc**: Khi UAV đã chết (`active == False`), công suất bị ép về `P_MIN = 0.025 W` rồi vẫn được cộng vào `power_hello_sum`/`power_data_sum` và chia cho tổng `envs * 6 * end_step` thay vì chỉ tính trên UAV còn sống (`active.sum()`). Ngoài ra dòng 318 cộng số lượng UAV sống mà không nhân `world.params.dt_s`, sai đơn vị giây nếu `dt_s != 1.0`.
- **Phản ví dụ định lượng**: Trong một bước có 3 UAV còn sống phát `0.100 W` và 3 UAV đã chết (ép về `0.025 W`): `mean_p_hello_w` báo cáo **`0.062500 W`** thay vì công suất phát thực tế của các UAV hoạt động là **`0.100000 W`** (**sai số `-37.5%`**).

---

## Phần 2: MARL Core, Replay, Optimization & Baselines (`SHARED_CORE`)

### [W2-A-09] `MASAC` không mask UAV đã chết (`obs[:, 9] == 0`) trong nhánh rời rạc, actor loss, và entropy mục tiêu `hd`/`td` → làm loãng/đảo dấu gradient `alpha_d` và tiếp tục cập nhật actor cho UAV chết
- **Severity**: `P0`
- **Reachability**: `SHARED_CORE`
- **V385_Status**: `STILL_OPEN_IN_V385`
- **File:Line**: `uav_network/algorithms/masac/learner.py:91-109, 378-396, 412-430`
- **Bằng chứng code**:
```python
# uav_network/algorithms/masac/learner.py:97-109
logs = logs.masked_fill(probs == 0, 0)
active = (observation[:, 9] > .5).to(continuous.dtype)
continuous = continuous * active[:, None]
...
return continuous, conditional_logp, probs, logs  # probs/logs KHÔNG mask theo active!

# uav_network/algorithms/masac/learner.py:378-396, 412-430
loss = (alpha_c[i] * logp + (probs * (alpha_d[i] * log_probs - q)).sum(-1)).mean()
...
entropies_d.append(-(probs.detach() * log_probs.detach()).sum(-1).mean())
...
available_d = ((valid_destinations(data["observation"], self.destinations).sum(-1)>1)
               & (data["observation"][:,:,9]>.5)).any(0)
self.alpha_optimizer.set_masks([available_c,available_d])
alpha_loss = (temperature_c * (hc - tc) * available_c + temperature_d * (hd - td) * available_d).sum()
```
- **Nguyên nhân gốc**: Dù V385 đã thêm `MaskedAdamV383` cho `alpha_optimizer`, logic tính loss của `MASAC` vẫn bỏ sót `active` ở 3 chỗ chí mạng:
  1. `_sample()` chỉ nhân `active` vào `continuous` và `conditional_logp`, không mask `probs`/`logs` của UAV chết về SILENT.
  2. `update_actor()` (dòng 378) tính `loss` trung bình trên toàn bộ `B` dòng gồm cả UAV chết — truyền gradient từ trạng thái chết vào `actor.destination`/`encoder`, và không bỏ qua `actor_optimizers[i].step()` khi toàn bộ batch của agent `i` đều chết (trái với `HybridMATD3V344` và `CanonicalContinuousMASAC`).
  3. `hd` và `td` (dòng 381, 389–395) lấy `.mean()` trên toàn bộ `B` dòng (gồm cả dòng chết và dòng chỉ có 1 lựa chọn `valid_destinations == 1`), trong khi `available_d` chỉ yêu cầu `.any(0)`. Khi `mask_aware_discrete_entropy_target=False`, các dòng chết (có `H_d = 0`) vẫn gánh `target_d = ratio * log(K) > 0`, làm **đảo dấu** gradient của `log_alpha_discrete`.
- **Phản ví dụ định lượng** (`B = 64`, 16 dòng sống có 4 route hợp lệ `H = ln 4 = 1.3863`, 48 dòng chết chỉ còn 1 route `H = 0`):
  - Khi `mask_aware=True`: `(H - H_tgt)` thực trên dòng sống là **`+0.1386`**, nhưng `MASAC` tính ra **`+0.0347`** (**suy giảm gradient 4.0×**).
  - Khi `mask_aware=False` (`K = 7`, `target_d = 0.9 * ln 7 = 1.7513`): `H - H_tgt = -1.4047` (**đảo dấu âm** dù các UAV sống đang có entropy vượt mục tiêu, ép `alpha_d` tăng vọt không kiểm soát).

---

### [W2-A-10] Lỗi `BatchNorm` + BN Polyak `lerp_` trong `MATD3`: `actor.encoder` bị cập nhật BN tới 7 lần/bước khi `share_actor_parameters=True`, và EMA bậc 2 gây lệch `running_var` tới `15.86×` giữa online và target critic
- **Severity**: `P1`
- **Reachability**: `SHARED_CORE`
- **V385_Status**: `NEW_IN_V385`
- **File:Line**: `uav_network/algorithms/matd3/learner.py:337-350, 420-450`; `uav_network/algorithms/core/models.py:14-27`
- **Bằng chứng code**:
```python
# uav_network/algorithms/matd3/learner.py:337-350
regularization = (self._actor_output_regularization(data["observation"])
                  if a.actor_output_regularization > 0 else None)
pre_tanh_pen = ([self._actor_at(i).pre_tanh_penalty(self._actor_input(data["observation"][:, i], i)).mean()
                 for i in range(self.num_uavs)] if a.pre_tanh_reg > 0 else None)
...
if self.share_actor_parameters:
    candidate_actions = self._actor_actions(data["observation"], relaxed_discrete=True)

# uav_network/algorithms/matd3/learner.py:429-450
if target_buffer.dtype.is_floating_point:
    target_buffer.lerp_(source_buffer, self.config.matd3.tau)
else:
    target_buffer.copy_(source_buffer)
```
- **Nguyên nhân gốc**:
  1. **Đa cập nhật thống kê BN lệch theo agent trong `update_actor()`**: Khi `actor_batch_norm=True`, `self.actors` ở chế độ `.train()` và `torch.is_grad_enabled() == True`, nên mọi lần gọi `actor.encoder(...)` đều đột biến `running_mean`, `running_var`, `num_batches_tracked`. Với `actor_output_regularization > 0` và `pre_tanh_reg > 0`, `encoder` bị gọi **3 lần** trên cùng batch. Nghiêm trọng hơn, khi `share_actor_parameters=True` và `pre_tanh_reg > 0`, dòng 339 lặp `for i in range(6)` gọi cùng `self.actors[0]` **6 lần liên tiếp** theo từng agent rồi gọi lần thứ **7** ở dòng 345 — khiến `num_batches_tracked` tăng `+7` mỗi bước và `running_mean`/`running_var` bị thiên lệch nặng về agent cuối (`i=5`).
  2. **Độ trễ EMA bậc 2 & sai lệch phương sai khi `lerp_` buffer BN**: `source_critic` cập nhật `running_var` (khởi tạo `1.0`) bằng EMA `momentum = 0.1` ở *mỗi* bước critic, nhưng `update_targets()` áp dụng thêm một lớp EMA thứ hai `lerp_(..., tau=0.005)` chỉ mỗi `policy_delay = 2` bước (và nội suy tuyến tính độc lập `mean` và `var` vốn không phải phương sai của hỗn hợp). Kết quả là `target_critics` chuẩn hóa activation bằng phương sai bị phồng lớn hàng trăm bước đầu.
- **Phản ví dụ định lượng**:
  - Vòng lặp 6 agent của shared actor BN (`m = 0.1`): trọng số đóng góp vào `running_mean` của agent 0 là `0.1 * 0.9^5 = 0.05905` so với agent 5 là `0.10000` (**lệch `1.694×`**), `num_batches_tracked` tăng **`+7`/step** (hoặc `+8`/step nếu bật cả `actor_output_regularization`).
  - Với phương sai activation thực `true_var = 0.04`, khởi tạo `1.0`, `m = 0.1`, `tau = 0.005`, `policy_delay = 2`: sau **200 bước critic**, `source_var = 0.040000` nhưng `target_var = 0.634271` (**sai lệch gấp `15.86×`**!).

---

### [W2-A-11] `MaskedAdamV383` không xóa `self.masks` sau `step()` / không lưu vào `state_dict()`, và `VanillaMASAC` vẫn dùng `torch.optim.Adam` thường gây trôi `log_alpha_d` khi `grad == 0`
- **Severity**: `P1`
- **Reachability**: `SHARED_CORE`
- **V385_Status**: `STILL_OPEN_IN_V385`
- **File:Line**: `uav_network/algorithms/core/masked_adam_v383.py:10-49`; `uav_network/algorithms/baselines/vanilla_masac.py:128, 182-188`
- **Bằng chứng code**:
```python
# uav_network/algorithms/core/masked_adam_v383.py:14-30
def set_masks(self,masks):
    ...
    self.masks={id(p):torch.as_tensor(m,dtype=torch.bool,device=p.device) for p,m in zip(params,masks)}
...
mask=self.masks.get(id(p),torch.ones_like(p,dtype=torch.bool))  # không reset sau step()

# uav_network/algorithms/baselines/vanilla_masac.py:128, 182-188
self.alpha_opt = torch.optim.Adam([self.log_alpha_c, self.log_alpha_d], lr=lr, fused=use_fused)
...
multi_opt = (valid_counts > 1.0).float()
alpha_d_loss = -(self.log_alpha_d * (target_h_d - ent_d.detach()) * multi_opt).sum() / multi_opt.sum().clamp_min(1.0)
alpha_loss = alpha_c_loss + alpha_d_loss
self.alpha_opt.step()
```
- **Nguyên nhân gốc**:
  1. Trong `MaskedAdamV383`, `self.masks` được lưu bằng khóa `id(p)` và không bị xóa sau `step()`, cũng không nằm trong `state_dict()`. Nếu bất kỳ caller nào gọi `step()` mà không gọi lại `set_masks()`, mask cũ từ batch trước sẽ âm thầm bị tái sử dụng (ngược lại sau `load_state_dict`, `self.masks` trống và mặc định mở toàn bộ). Ngoài ra `MaskedAdamV383` không hỗ trợ `fused` hay `weight_decay`.
  2. `VanillaMASAC` không chuyển sang `MaskedAdamV383` như `MASAC` và `CanonicalContinuousMASAC`. Khi một batch không có trạng thái đa lựa chọn (`multi_opt.sum() == 0`), `alpha_d_loss == 0` (`grad == 0`), nhưng `torch.optim.Adam.step()` vẫn cập nhật `log_alpha_d` nhờ momentum cũ `exp_avg` và tăng đồng hồ `step`.
- **Phản ví dụ định lượng**: Mô phỏng Adam (`lr=3e-4, betas=(0.9, 0.999)`) cho `log_alpha_d` khởi tạo `ln(0.2) = -1.609438`: sau 10 bước có `grad = 0.5` (`theta = -1.612438`), tiếp theo 20 bước bị mask hoàn toàn (`grad = 0.0`): `log_alpha_d` vẫn tiếp tục trôi xuống **`-1.614894`** (**trôi thêm `-0.002456`** dù không có tín hiệu gradient).

---

### [W2-A-12] `VanillaMATD3`/`VanillaMASAC` hoàn toàn không mask UAV chết, dùng joint-team policy gradient, và cùng `CanonicalContinuous*` bỏ qua chiếu đĩa lực XY `||xy|| <= 1`
- **Severity**: `P1`
- **Reachability**: `SHARED_CORE`
- **V385_Status**: `STILL_OPEN_IN_V385`
- **File:Line**: `uav_network/algorithms/baselines/vanilla.py:297-350`; `uav_network/algorithms/baselines/vanilla_masac.py:46-77, 130-189`; `uav_network/algorithms/baselines/canonical_continuous.py:189-193, 220, 253, 366, 378, 404, 437`
- **Bằng chứng code**:
```python
# uav_network/algorithms/baselines/vanilla.py:341-343
pred_cont, pred_logits = self.actor(obs)
pred_disc = masked_st_gumbel_softmax(pred_logits, mask, tau=self.gumbel_tau, add_gumbel_noise=True)
actor_loss_t = -self.critic.q1_only(state, pred_cont, pred_disc).mean()

# uav_network/algorithms/baselines/canonical_continuous.py:189-193
acts = [torch.tanh(self.actors[i](obs[:, i])) for i in range(self.num_uavs)]
cont = torch.stack(acts, dim=1)
if not deterministic:
    cont = (cont + torch.randn_like(cont) * self.exploration_noise_std).clamp(-1.0, 1.0)
cont = (cont * active).contiguous()
```
- **Nguyên nhân gốc**:
  1. `VanillaMATD3` và `VanillaMASAC` không kiểm tra `obs[..., 9] > 0.5` ở cả `act()` lẫn `update()` — UAV hết pin vẫn sinh hành động liên tục khác 0, vẫn chọn điểm đến khác SILENT nếu mask còn bit, và đóng góp gradient/entropy rác vào actor & alpha.
  2. `VanillaMATD3.update()` (dòng 341–343) thay hành động của *toàn bộ `N` agent cùng lúc* vào `q1_only` (joint-team policy gradient) thay vì thay từng agent `i` trong khi cố định replay action của các đồng đội như MATD3 chuẩn (Ackermann 2019).
  3. Cả `VanillaMATD3`, `VanillaMASAC`, `CanonicalContinuousMATD3` và `CanonicalContinuousMASAC` đều xuất lực XY trên hình vuông `[-1, 1]^2` từ `tanh` mà không chiếu đĩa đơn vị `xy / max(1, ||xy||)`, lệch với lực thực thi thực tế trong môi trường Warp (đã được chiếu đĩa trong `HybridMATD3V344._project_executed_xy`).
- **Phản ví dụ định lượng**: Với đầu ra `tanh` ở góc `(0.9, 0.9)` (`||xy|| = 1.2728`), Warp thực thi lực đã chiếu `(0.7071, 0.7071)` (`||xy|| = 1.0`), nhưng critic của `CanonicalContinuous*` và `Vanilla*` lại nhận tọa độ `(0.9, 0.9)` — sai lệch độ lớn **`+27.3%`** giữa hành động critic đánh giá và hành động môi trường thực thi.

---

### [W2-A-13] `MixedPrecision._step` (FP16) tăng `count["applied"]` vô điều kiện sau `scaler.step()` và có thể gây `scale == 0.0` làm hỏng checkpoint khi backoff nhiều lần
- **Severity**: `P1`
- **Reachability**: `SHARED_CORE`
- **V385_Status**: `STILL_OPEN_IN_V385`
- **File:Line**: `uav_network/algorithms/core/precision.py:55, 139-159`
- **Bằng chứng code**:
```python
# uav_network/algorithms/core/precision.py:139-159
if torch.isfinite(torch.stack(norms)).all():
    norms = [gradient_norm_and_clip(values, grad_clip, grad_clip_mode, error_if_nonfinite=False)
             for values in parameters]
    for optimizer in optimizers:
        scaler.step(optimizer)
    scaler.update()
    count["applied"] += 1
else:
    before = scaler.get_scale()
    scaler.update()
    if scaler.get_scale() >= before:
        state = scaler.state_dict()
        state["scale"] = before * state["backoff_factor"]
        state["_growth_tracker"] = 0
        scaler.load_state_dict(state)
    count["skipped"] += 1
```
- **Nguyên nhân gốc**:
  1. Ở nhánh `if` (dòng 139–145), `count["applied"] += 1` luôn được cộng bất kể `scaler.step(optimizer)` có thực sự bỏ qua bước cập nhật vì `found_inf` ở nội bộ `GradScaler` hay không (nên kiểm tra `scaler.get_scale() < before` sau `scaler.update()`).
  2. Ở nhánh `else` (dòng 156), nếu `norm_reduction_overflow` xảy ra lặp lại, `state["scale"] = before * backoff_factor` không có sàn dương (`min_scale`); khi `scale` underflow về `0.0` (hoặc nhỏ hơn ngưỡng dương), `validate_precision_state` tại dòng 55 (`scaler["scale"] <= 0`) sẽ từ chối nạp lại checkpoint đã lưu.
- **Phản ví dụ định lượng**: Với `backoff_factor = 0.5`, nếu `scale` bắt đầu từ `2^-1070` và gặp thêm 5 lần overflow chuẩn L2, `before * 0.5` underflow về `0.0`, khiến `load_policy()` thất bại với `ValueError("Precision checkpoint scaler values are invalid")`.

---

### [W2-A-14] `HybridMeasuredReplay.sample()` cấp phát `pin_memory()` tạm ở mỗi bước khi cờ `UAV_HYBRID_PINNED_STAGING` tắt (mặc định) và dùng lấy mẫu có hoàn lại (`randint`) không nhất quán với `JointTensorReplayV383`
- **Severity**: `P1`
- **Reachability**: `SHARED_CORE`
- **V385_Status**: `STILL_OPEN_IN_V385`
- **File:Line**: `uav_network/algorithms/core/hybrid_replay.py:137-144, 176-180`; đối chiếu `uav_network/algorithms/core/one_hop_replay_v383.py:43`
- **Bằng chứng code**:
```python
# uav_network/algorithms/core/hybrid_replay.py:144, 176-180
indices = torch.randint(self.size, (batch_size,), generator=self.rng)
...
else:
    rows = rows.pin_memory().to(self.hot_device, non_blocking=True)
```
- **Nguyên nhân gốc**:
  1. Khi `UAV_HYBRID_PINNED_STAGING` không bật (mặc định `"0"`), mỗi lần gọi `sample()` trên CUDA gọi `rows.pin_memory()` cho cả 8 tensor trường dữ liệu — tạo `8 × updates_per_step` lần cấp phát/giải phóng trang nhớ pinned (`cudaHostAlloc`/`cudaFreeHost`) mỗi bước, làm đồng bộ hóa CUDA driver và nghẽn thông lượng nghiêm trọng trên GPU.
  2. `HybridMeasuredReplay.sample()` dùng `torch.randint(self.size, (batch_size,))` (lấy mẫu **có hoàn lại** — with replacement), trong khi `JointTensorReplayV383.sample()` dùng `rng.choice(self.size, size=batch_size, replace=False)` (**không hoàn lại**). Khi `size == batch_size` ở đầu huấn luyện, `randint` chứa trung bình `1 - (1 - 1/B)^B ≈ 36.8%` mẫu bị bỏ sót và trùng lặp ngay trong một minibatch.
- **Phản ví dụ định lượng**: Tại `size = batch_size = 256`, `torch.randint(256, (256,))` chỉ phủ trung bình `256 * (1 - (255/256)^256) ≈ 162.0` transition duy nhất (**`36.7%` batch bị trùng lặp**), làm tăng phương sai ước lượng gradient đầu huấn luyện.

---

### [W2-A-15] `MATD3._relaxed_destination(probs)` nhầm xác suất underflow về `0.0` (đặc biệt ở AMP FP16) thành hành động bị mask cấm (`-1e9`), và `target_actions()` dùng Gumbel ngẫu nhiên cho target rời rạc
- **Severity**: `P2`
- **Reachability**: `SHARED_CORE`
- **V385_Status**: `STILL_OPEN_IN_V385`
- **File:Line**: `uav_network/algorithms/matd3/learner.py:100-107, 160, 169`; `uav_network/algorithms/core/models.py:139`
- **Bằng chứng code**:
```python
# uav_network/algorithms/matd3/learner.py:100-107, 160
@staticmethod
def _relaxed_destination(probs):
    logits = probs.float().clamp_min(1.0e-12).log()
    logits = logits.masked_fill(probs == 0, -1.0e9)
    return F.gumbel_softmax(logits, tau=1.0, hard=True, dim=-1)
...
discrete = self._relaxed_destination(probs)   # trong target_actions()!
```
- **Nguyên nhân gốc**:
  1. `DeterministicActor.forward()` trả về `probs = log_softmax(...).exp()`, sau đó `_relaxed_destination` lại lấy `.log()` và dùng điều kiện `probs == 0` để suy luận mask cấm. Khi một hành động *hợp lệ* có chênh lệch logit lớn khiến `exp(log_p)` underflow về đúng `0.0` (chỉ cần `delta_logit <= -18` trong FP16 AMP hoặc `<= -104` trong FP32), `probs == 0` bị nhận nhầm là hành động bị cấm và gán cứng `-1.0e9`, cắt đứt hoàn toàn gradient hồi phục.
  2. `MATD3.target_actions()` (dòng 160, 169) gọi `_relaxed_destination(probs)` có nhiễu Gumbel ngẫu nhiên `tau=1.0` khi tính Bellman target, đưa phương sai ngẫu nhiên lớn vào mục tiêu critic (trái với `HybridMATD3V344._target_actions()` và `VanillaMATD3` vốn dùng `argmax` tất định cho nhánh rời rạc).
- **Phản ví dụ định lượng**: Với `delta_logit = -18.0` trong FP16 (`np.exp(np.float16(-18.0)) == 0.0`), hành động hợp lệ có `probs == 0.0` bị dòng 106 gán `-1.0e9` thay vì giữ nguyên logit `-18.0`.

---

### [W2-A-16] `LearnerConfig.validate()` cho phép `masac.actor_batch_norm = True` đi qua im lặng dù `MASAC` và `HybridActor` hoàn toàn không hỗ trợ `batch_norm`
- **Severity**: `P2`
- **Reachability**: `SHARED_CORE`
- **V385_Status**: `STILL_OPEN_IN_V385`
- **File:Line**: `uav_network/algorithms/configuration/schema.py:140-141`; `uav_network/algorithms/masac/learner.py:48-49`; `uav_network/algorithms/core/models.py:64-70`
- **Bằng chứng code**:
```python
# uav_network/algorithms/configuration/schema.py:140-141
if self.masac.critic_batch_norm:
    raise ValueError("MASAC critic_batch_norm is unsupported: ...")
# Thiếu kiểm tra self.masac.actor_batch_norm!

# uav_network/algorithms/masac/learner.py:48-49
self.actors = nn.ModuleList(HybridActor(actor_input_dim, k, a.hidden_sizes, config.continuous_dim,
                                       layer_norm=a.actor_layer_norm, activation=a.activation) for _ in range(actor_count))
```
- **Nguyên nhân gốc**: `LearnerConfig.validate()` cấm rõ ràng `masac.critic_batch_norm`, nhưng bỏ quên `masac.actor_batch_norm`. Trong khi đó `HybridActor.__init__` không hề có tham số `batch_norm`, và `MASAC.__init__` bỏ qua hoàn toàn `a.actor_batch_norm`. Mọi cấu hình thực nghiệm bật `masac.actor_batch_norm = True` sẽ chạy im lặng không có BatchNorm (silent no-op), gây sai lệch kết luận ablation.
- **Phản ví dụ định lượng**: Thực thi trực tiếp trong Python trên mã nguồn V385: `cfg = LearnerConfig(); cfg.masac.actor_batch_norm = True; cfg.validate()` hoàn thành không báo lỗi, nhưng `HybridActor` không khởi tạo bất kỳ lớp `BatchNorm1d` nào.

---

## Phần 3: Các Runner Cũ Còn Tồn Đọng (`LEGACY`)

### [W2-A-17] `train_joint_radio_v345.py` chưa áp dụng `radio_idle_baseline_j`, vẫn giới hạn `steps <= 1000`, replay list cứng `4096` và pha loãng công suất bởi UAV chết
- **Severity**: `P2`
- **Reachability**: `LEGACY`
- **V385_Status**: `STILL_OPEN_IN_V385`
- **File:Line**: `scripts/gpu/train_joint_radio_v345.py:105, 110, 189-190, 197, 261-262`
- **Bằng chứng code**:
```python
# scripts/gpu/train_joint_radio_v345.py:105, 189-190, 197, 261-262
if envs<1 or steps<1 or steps>1000 or batch_size<1 or updates_per_step<0:
...
reward=_reward_from_novel_gcs_evidence_v362(mission,novel,peer,radio_energy,tries,
      failed=wp.to_torch(world.buffers['failed']))  # thiếu radio_idle_baseline_j!
...
if len(replay)>4096:replay=replay[-4096:]
...
'mean_hello_power_w':hello_power_sum/(envs*6*steps),
```
- **Nguyên nhân gốc**: Runner `train_joint_radio_v345.py` chưa được đồng bộ với các sửa lỗi V385 ở `train_one_hop_power_v365.py`: không truyền `radio_idle_baseline_j` (vẫn phạt toàn bộ năng lượng idle không kiểm soát được, tạo động cơ chết sớm), giữ replay list Python bị cắt đuôi cứng ở 4096 và trần `steps <= 1000`, đồng thời tính `mean_hello_power_w`/`mean_data_power_w` gộp cả UAV đã chết.
- **Phản ví dụ định lượng**: Với `idle_power_w = 0.2 W, dt_s = 1.0 s`, 6 UAV sống bị phạt cố định `-10 * (6 * 0.2) = -12.0` điểm reward mỗi bước ngay cả khi hoàn toàn im lặng (`tx = 0`), khác hoàn toàn với `0.0` ở `train_one_hop_power_v365.py`.

---

### [W2-A-18] `train_localobs_v376.py` bị kẹt ở trần `steps <= 1000` và đơn vị `learning_starts` cũ, không hỗ trợ `learning_starts_transitions` hay checkpoint/resume
- **Severity**: `P2`
- **Reachability**: `LEGACY`
- **V385_Status**: `STILL_OPEN_IN_V385`
- **File:Line**: `scripts/gpu/train_localobs_v376.py:20-26, 58-62, 65-73`
- **Bằng chứng code**:
```python
# scripts/gpu/train_localobs_v376.py:58-62
if (not 1<=data['envs']<=1024 or not 2<=data['steps']<=1000
    or not 1<=data['batch_size'] or not 0<=data['learning_starts']<data['steps']
    or not 1<=data['updates_per_step']<=100
    or not 4096<=data['max_events_per_step']<=32768):
    raise ValueError('V376 bounded training configuration invalid')
```
- **Nguyên nhân gốc**: Dù `train_localobs_v376.py` đã hỗ trợ schema `V380_LOCAL_RADIO_MODE_NEIGHBOR82_100MW_V1` và gọi trực tiếp `run_one_hop_cpu_v365`, bộ kiểm tra schema của nó vẫn khóa cứng `steps <= 1000`, chỉ chấp nhận `learning_starts` (đơn vị vector-step cũ), và không chuyển tiếp `learning_starts_transitions`, `replay_capacity`, `checkpoint_path`, `resume_path`, `epsilon`, `idle_power_w`, `rx_power_w`.
- **Phản ví dụ định lượng**: Bất kỳ file cấu hình `V380_LOCAL_RADIO_MODE_NEIGHBOR82_100MW_V1` nào yêu cầu `steps = 2000` hoặc khai báo `replay_capacity` đều bị `parse_v376_localobs_config()` từ chối bằng `ValueError` dù `run_one_hop_cpu_v365` phía dưới đã hỗ trợ đầy đủ.
