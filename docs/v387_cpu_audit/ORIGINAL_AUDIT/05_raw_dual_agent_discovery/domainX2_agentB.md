# BÁO CÁO KIỂM TOÁN ĐỘC LẬP — V386 DOMAIN X2 (AGENT B)
**Phân hệ**: Active Neighbor82 Pipeline, World Wrappers, Hybrid MATD3/MASAC, Replay Buffers, Masked Adam, Precision/Optimization & Checkpointing  
**Vai trò**: Phase 1 Discovery Agent B (Độc lập hoàn toàn với Agent A; không đọc bất kỳ tệp nào trong `v386_audit_reports/`)  
**Nguồn kiểm toán (READ-ONLY)**: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v386/V386_FULL_SOURCE_99_ISSUE_CPU_EVIDENCE_20261210/SOURCE`  
**Ngày kiểm toán**: 2026-12-10

---

## 1. Tóm tắt Diff V385 → V386 trên Domain X2 (23 tệp)

Kiểm tra SHA-256 trên toàn bộ 23 tệp thuộc phạm vi Domain X2 giữa V385 và V386 cho thấy:
- **1 tệp MỚI**: `scripts/gpu/one_hop_energy_ledger_v386.py` (67 dòng) — tách sổ kế toán năng lượng radio được cấp vốn (`decompose_step_energy_v386`) và miễn trừ nền IDLE theo UAV (`funded_idle_baseline_v386`).
- **2 tệp SỬA ĐỔI**:
  - `scripts/gpu/train_one_hop_power_v365.py` (501 → 481 dòng) — tích hợp `decompose_step_energy_v386` và `funded_idle_baseline_v386`.
  - `scripts/gpu/one_hop_episode_metrics_v383.py` (40 → 42 dòng) — thêm từ điển `counts={}` theo từng chỉ số để sửa mẫu số `mean_target_coverage`.
- **20 tệp GIỮ NGUYÊN (SHA-256 giống hệt V385)**: `one_hop_checkpoint_v383.py`, `one_hop_cli_v383.py`, `one_hop_action_units_v383.py`, `one_hop_world_v365.py`, `train_joint_radio_v345.py`, `v380_neighbor82_schema.py`, `hybrid_matd3_v344.py`, `masked_adam_v383.py`, `one_hop_replay_v383.py`, `matd3/learner.py`, `masac/learner.py`, `models.py`, `precision.py`, `optimization.py`, `checkpoints.py`, `hybrid_replay.py`, `action_utils.py`, `schema.py`, `vanilla.py`, `vanilla_masac.py`.

### Các lỗi V385 đã được xác nhận vá thành công trong V386
| Mã V385 | Nội dung | Bằng chứng xác nhận trên V386 |
|---|---|---|
| `W2-B-03` | Trợ cấp ảo `idle_baseline` cho UAV chết giữa bước hoặc đã retire preflight | **FIXED**: `one_hop_energy_ledger_v386.py:56-67` (`funded_idle_baseline_v386`) kiểm tra `preflight_retire_v383 == 0`, giới hạn từng UAV bằng `torch.minimum(listen, idle_exposure)`, và đưa về `0` khi `failed`. |
| `W2-B-05` (phần 2) | Mẫu số `mean_target_coverage` chia cho tổng `episodes` kể cả tập không có target (`targets == 0`) | **FIXED** (nhưng phát sinh regression tương thích `X2-B-01`): `one_hop_episode_metrics_v383.py:6, 29, 40` bổ sung `counts[key]`. |

---

## 2. Bảng tổng hợp 17 phát hiện trên V386 (`X2-B-01` → `X2-B-17`)

| ID | Bug_Class | Severity | Reachability | V386_Status | Prior_V385_ID | Tóm tắt ngắn |
|---|---|---|---|---|---|---|
| `X2-B-01` | `CODE_BUG` | `HIGH` | `ACTIVE_NEIGHBOR82` | `NEW_IN_V386` | `None` (regression của `W2-B-05`) | Lỗi thứ tự đánh giá Python RHS-trước-LHS ở `state.setdefault('counts', {})[key] = state['counts'].get(key, 0) + 1` gây crash `KeyError: 'counts'` trên `episode_state` legacy (và thổi phồng `(N+1)×` nếu pre-seed `counts={}`). |
| `X2-B-02` | `CODE_BUG` | `MEDIUM` | `ACTIVE_NEIGHBOR82` | `NEW_IN_V386` | `None` | `decompose_step_energy_v386` clamp `np.maximum(0., prop)` trước khi trả về khiến kiểm tra `propulsion_j < -1e-3` ở `train_one_hop_power_v365.py:292` thành dead code, che giấu sai số bảo toàn năng lượng tới `12 mJ/step/world`; hardcode `5.` (`η_PA=20%`) cho ACK. |
| `X2-B-03` | `CODE_BUG` | `LOW` | `ACTIVE_NEIGHBOR82` | `OPEN_FROM_V385` | `None` (mới định danh ở V386) | `_normalize_prior_power_v385` gây aliasing im lặng (`POWER_REF=0.1 W` bị clamp về `+1.0`, trùng với `max_learned_power_w`) khi `max_learned_power_w < 0.1 W` tại `t=0` và sau `auto_reset`. |
| `X2-B-04` | `RESEARCH_DESIGN` | `MEDIUM` | `ACTIVE_NEIGHBOR82` | `OPEN_FROM_V385` | `None` (mới định danh ở V386) | Warmup chiếu hình vuông `[-1,1]^2` lên đĩa đơn vị gom `1 - π/4 ≈ 21.46%` mẫu XY lên biên `||xy||==1`; đồng thời gọi thừa `model.act()` và gán `0.0` cho UAV chết trước khi bị dòng 246 ghi đè `-1.0`. |
| `X2-B-05` | `CODE_BUG` | `HIGH` | `ACTIVE_NEIGHBOR82` | `OPEN_FROM_V385` | `W2-B-01` | Nhiễm UAV chết vào `mean_p_hello_w`/`mean_p_data_w` (`-25%` đến `-62.5%`) và lệch 1 bước `prior_hello`/`prior_data`/`next_obs` cho UAV chết giữa bước. |
| `X2-B-06` | `CODE_BUG` | `HIGH` | `ACTIVE_NEIGHBOR82` | `OPEN_FROM_V385` | `W2-B-02` | `world.auto_reset_gpu()` xóa sạch `neighbor82_gcs_metrics` và `neighbor82_production_metrics` trước khi đọc ở cuối hàm. |
| `X2-B-07` | `CODE_BUG` | `HIGH` | `ACTIVE_NEIGHBOR82` | `OPEN_FROM_V385` | `W2-B-04` (phần bug) | Logits rời rạc không chuẩn hóa (triệt tiêu gradient Gumbel-Softmax); target Polyak vẫn chạy khi `optimized_actors == 0` gây trôi target và báo sai `actor_loss=0.0`. |
| `X2-B-08` | `RESEARCH_DESIGN` | `MEDIUM` | `ACTIVE_NEIGHBOR82` | `OPEN_FROM_V385` | `W2-B-04` (phần thiết kế) | 6 centralized critics dư thừa cùng chung hàm mục tiêu/đầu vào (tốn 6× tính toán) và `epsilon=0.3` cố định không giảm dần. |
| `X2-B-09` | `CODE_BUG` | `MEDIUM` | `ACTIVE_NEIGHBOR82` | `OPEN_FROM_V385` | `W2-B-05` (phần 1) | `active_uav_seconds += int((battery_pre > 0).sum())` hardcode `dt_s == 1.0`. |
| `X2-B-10` | `CODE_BUG` | `MEDIUM` | `ACTIVE_NEIGHBOR82` | `OPEN_FROM_V385` | `W2-B-06` | `set_rng_state_all` crash khi resume khác số GPU, thiếu `random.seed(seed)` lúc khởi tạo, `world_arrays` mong manh với scratch array lười. |
| `X2-B-11` | `CODE_BUG` | `MEDIUM` | `ACTIVE_NEIGHBOR82` | `OPEN_FROM_V385` | `W2-B-07` | Lệch TTL `328–350 µs` giữa `hello_rx_at_us` và `route_expiry` trong `one_hop_world_v365.py`. |
| `X2-B-12` | `CODE_BUG` | `CRITICAL` | `SHARED_CORE` | `OPEN_FROM_V385` | `W2-B-08` | `MASAC`: `log_alpha` không clamp (rủi ro `inf`/`NaN`) VÀ `probs`/`logs` của UAV chết không được mask trong `_sample()`. |
| `X2-B-13` | `CODE_BUG` | `HIGH` | `SHARED_CORE` | `OPEN_FROM_V385` | `W2-B-09` | `RolloutBatchNorm1d` cập nhật EMA 2×–3× mỗi batch (`0.1 → 0.190/0.271`), rò rỉ gradient UAV chết trong `MATD3`, `canonical_continuous` ánh xạ RF `0.0 → 262.5 mW`. |
| `X2-B-14` | `CODE_BUG` | `HIGH` | `SHARED_CORE` | `OPEN_FROM_V385` | `W2-B-10` | AMP FP16 overflow skip không báo hiệu cho learner nên vẫn tăng `updates`/`actor_updates`, chạy `update_targets()` & `alpha_step`, báo sai `critic_gradient_clipped=1.0`. |
| `X2-B-15` | `CODE_BUG` | `MEDIUM` | `SHARED_CORE` | `OPEN_FROM_V385` | `W2-B-11` | `GPUHybridReplayBuffer.state_dict(copy=False)` trả về live-view aliasing khi đầy và `checkpoints.py` bỏ qua RNG state. |
| `X2-B-16` | `CODE_BUG` | `CRITICAL` | `LEGACY` | `OPEN_FROM_V385` | `W2-B-12` | 6 lỗi nghiêm trọng chưa sửa trong `VanillaMATD3` (`vanilla.py`) và `VanillaMASAC` (`vanilla_masac.py`). |
| `X2-B-17` | `CODE_BUG` | `HIGH` | `LEGACY` | `OPEN_FROM_V385` | `W2-B-13` | `train_joint_radio_v345.py` vẫn có `262.5 mW` dead-UAV warmup và không miễn trừ phạt tĩnh IDLE. |

**Thống kê nhanh**: Tổng **17 phát hiện** = **15 `CODE_BUG`** + **2 `RESEARCH_DESIGN`** | Theo Reachability: **11 `ACTIVE_NEIGHBOR82`**, **4 `SHARED_CORE`**, **2 `LEGACY`** | Theo Severity: **2 `CRITICAL`**, **7 `HIGH`**, **7 `MEDIUM`**, **1 `LOW`**.

---

## 3. Chi tiết từng phát hiện

### [X2-B-01] Lỗi thứ tự đánh giá Python trên `counts` trong `capture_completed_episodes` gây `KeyError` (và thổi phồng `(N+1)×` nếu pre-seed rỗng)
- **Bug_Class**: `CODE_BUG`
- **Severity**: `HIGH`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `NEW_IN_V386` (regression khi vá `W2-B-05`)
- **Prior_V385_ID**: `None` (liên quan bản vá `W2-B-05`)
- **File:Line**: `scripts/gpu/one_hop_episode_metrics_v383.py:6, 29, 40`
- **Bằng chứng code**:
```python
# scripts/gpu/one_hop_episode_metrics_v383.py:6
def new_episode_state(envs):
    return dict(returns=[0.0]*envs,episodes=0,totals={},counts={},termination_reasons={},recent=[])

# scripts/gpu/one_hop_episode_metrics_v383.py:26-29
state['totals'][key]=state['totals'].get(key,0.0)+record[key]
state.setdefault('counts',{})[key]=state['counts'].get(key,0)+1

# scripts/gpu/one_hop_episode_metrics_v383.py:40
**{'mean_'+key:(total/state.get('counts',{}).get(key,n) if state.get('counts',{}).get(key,n) else None) for key,total in state['totals'].items()},
```
- **Nguyên nhân gốc**: Tác giả cố ý viết phòng vệ tương thích ngược cho `episode_state` thiếu khóa `'counts'` (từ V383–V385 hoặc caller tùy biến) bằng `state.setdefault('counts', {})` ở dòng 29 và `state.get('counts', {}).get(key, n)` ở dòng 40. Tuy nhiên trong Python, **vế phải (RHS) của phép gán được đánh giá trước vế trái (LHS)**. Khi `state` chưa có khóa `'counts'`, biểu thức `state['counts'].get(key, 0) + 1` chạy trước `state.setdefault('counts', {})` và lập tức ném `KeyError: 'counts'`. Hơn nữa, ngay cả khi một bước migration khởi tạo `state['counts'] = {}` cho một trạng thái đã có `episodes = N > 0` và `totals` tích lũy sẵn, `counts[key]` sẽ bắt đầu từ `1` ở tập kế tiếp thay vì `N + 1`, khiến `episode_summary` chia tổng `N + 1` tập cho `1` (thổi phồng `(N + 1)×`).
- **Bằng chứng/Phản ví dụ (Python verified)**:
  - Trường hợp A (`episode_state` V385 không có `'counts'`): gọi dòng 29 ném `KeyError: 'counts'` ngay tập hoàn thành đầu tiên.
  - Trường hợp B (`episodes=10`, `totals={'length_steps': 5000.0}`, `counts={}`): sau thêm 1 tập 500 bước, `episode_summary` báo `mean_length_steps = 5500.0` thay vì `500.0` (sai lệch `11×`).

---

### [X2-B-02] `decompose_step_energy_v386` clamp `prop` sớm làm vô hiệu hóa kiểm tra năng lượng âm tại dòng 292 và phá vỡ bảo toàn năng lượng; hardcode hệ số PA ACK
- **Bug_Class**: `CODE_BUG`
- **Severity**: `MEDIUM`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `NEW_IN_V386`
- **Prior_V385_ID**: `None`
- **File:Line**: `scripts/gpu/one_hop_energy_ledger_v386.py:26, 46-50`; `scripts/gpu/train_one_hop_power_v365.py:282-293`
- **Bằng chứng code**:
```python
# scripts/gpu/one_hop_energy_ledger_v386.py:26
a=np.maximum(0.,ack_us*1e-6*(base_pa+5.*(ack_power_w-base_rf)))

# scripts/gpu/one_hop_energy_ledger_v386.py:46-50
prop=drain-radio-retired
if bool((prop<-2e-3).any()) or bool(((radio+retired-drain)>2e-3).any()):
    raise RuntimeError(f'V386 unfunded radio/retirement debit: min_flight={prop.min()}')
return dict(hello_j=float(hh.sum()),data_j=float(dd.sum()),ack_j=float(aa.sum()),
    listen_j=float(l.sum()),flight_j=float(np.maximum(0.,prop).sum()), ...)

# scripts/gpu/train_one_hop_power_v365.py:283-293
hello_j,data_j,ack_j,listen_j,propulsion_j=(
    ledger['hello_j'],ledger['data_j'],ledger['ack_j'],
    ledger['listen_j'],ledger['flight_j'])
...
if not np.isfinite(propulsion_j) or propulsion_j < -1e-3:
    raise RuntimeError(f'V373 negative energy: propulsion={propulsion_j}; ...')
```
- **Nguyên nhân gốc**:
  1. `decompose_step_energy_v386` chỉ chặn khi có UAV có `prop < -2e-3`, sau đó lại clamp `np.maximum(0., prop)` trước khi cộng vào `flight_j`. Do đó `propulsion_j >= 0.0` luôn đúng, khiến điều kiện `propulsion_j < -1e-3` ở `train_one_hop_power_v365.py:292` trở thành **dead code**. Nếu 6 UAV cùng có sai số âm `prop_i = -1.5e-3 J` (dưới ngưỡng `-2e-3`), tổng sai số là `-9.0e-3 J/step` (vượt xa `-1e-3` tới `9×`) nhưng không hề báo lỗi, đồng thời làm lệch đẳng thức bảo toàn `hello_j + data_j + ack_j + listen_j + flight_j == drain_j - retired_j` thêm `+9.0 mJ/step/world`.
  2. Dòng 26 hardcode hằng số `5.` (`1 / 0.2`, tức giả định hiệu suất PA cố định `20%`) để tính phần tăng công suất PA cho ACK thay vì đọc tham số hiệu suất PA từ `world`/`params`.
- **Bằng chứng/Phản ví dụ (Python verified)**:
  - Với `prop = [-1.5e-3] * 6`: `prop.min() = -1.5e-3 >= -2e-3` (lọt qua dòng 47), `sum(prop) = -0.009000 J` (đáng ra phải kích hoạt lỗi `< -1e-3`), nhưng `flight_j = float(np.maximum(0., prop).sum()) = 0.000000 J`, bỏ qua hoàn toàn kiểm tra ở dòng 292 và tạo chênh lệch `9.0 mJ/step` giữa tổng thành phần và `drain_j - retired_j`.

---

### [X2-B-03] `_normalize_prior_power_v385` gây aliasing im lặng khi `max_learned_power_w < POWER_REF (0.1 W)`
- **Bug_Class**: `CODE_BUG`
- **Severity**: `LOW`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `OPEN_FROM_V385`
- **Prior_V385_ID**: `None` (mới định danh ở V386)
- **File:Line**: `scripts/gpu/train_joint_radio_v345.py:30-40`; `scripts/gpu/train_one_hop_power_v365.py:151-152, 204, 382-383`
- **Bằng chứng code**:
```python
# scripts/gpu/train_joint_radio_v345.py:38-40
if max_power_w == .025:
    return torch.zeros_like(power)
return torch.clamp(2.*(power-.025)/(max_power_w-.025)-1.,-1.,1.)

# scripts/gpu/train_one_hop_power_v365.py:151-152 & 382-383
prior_hello=torch.full((envs,6),POWER_REF) # POWER_REF = 0.1 W
prior_data=prior_hello.clone()
...
prior_hello=torch.where(done[:,None],torch.full_like(h,POWER_REF),h).detach()
prior_data=torch.where(done[:,None],torch.full_like(d,POWER_REF),d).detach()
```
- **Nguyên nhân gốc**: Khi thí nghiệm đặt trần công suất học `max_learned_power_w < 0.1 W` (hợp lệ theo kiểm tra `0.025 <= max_power_w <= 0.5` tại dòng 34, ví dụ `0.05 W` hoặc `0.075 W`), `prior_hello` và `prior_data` lúc khởi tạo (`t=0`) và ngay sau mỗi `auto_reset` vẫn được điền `POWER_REF = 0.1 W` thay vì `min(POWER_REF, max_learned_power_w)`. Hàm `_normalize_prior_power_v385` không báo lỗi mà âm thầm clamp giá trị vượt trần về `+1.0`, đánh đồng `0.1 W` với `max_learned_power_w`.
- **Bằng chứng/Phản ví dụ (Python verified)**:
  - `max_power_w = 0.05 W`: `POWER_REF = 0.1 W` cho giá trị thô `+5.000` → clamp về `+1.000` (trùng hoàn toàn với `0.05 W`).
  - `max_power_w = 0.075 W`: `POWER_REF = 0.1 W` cho giá trị thô `+2.000` → clamp về `+1.000` (trùng hoàn toàn với `0.075 W`).

---

### [X2-B-04] Warmup chiếu hình vuông lên đĩa đơn vị gây dồn `21.46%` mẫu lên biên tốc độ tối đa (kèm dead code masking)
- **Bug_Class**: `RESEARCH_DESIGN` (phân phối khám phá) + `CODE_BUG` nhẹ (gọi thừa `model.act` & gán `0.0` bị ghi đè)
- **Severity**: `MEDIUM`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `OPEN_FROM_V385`
- **Prior_V385_ID**: `None` (mới định danh ở V386)
- **File:Line**: `scripts/gpu/train_one_hop_power_v365.py:218-246`
- **Bằng chứng code**:
```python
# scripts/gpu/train_one_hop_power_v365.py:218-231, 246
action=model.act(obs,epsilon=1. if in_warmup else epsilon)
act=action['continuous'].detach().clone()
if in_warmup:
    if float(max_learned_power_w)<P_MAX:
        policy_random=torch.rand(
            (*act.shape[:2],model.actor_policy_cont_dim),device=act.device,
            dtype=act.dtype)*2-1
        act=model._policy_to_executed_cont(policy_random)
    else:
        act=model._project_executed_xy(torch.rand_like(act)*2-1)
    act*=(obs[...,9:10].to(act.device)>.5)
...
act=model._mask_inactive_cont(act,obs[...,9].to(act.device)>.5)
```
- **Nguyên nhân gốc**:
  1. (`RESEARCH_DESIGN`) Lấy mẫu đều trên hình vuông `[-1, 1]^2` rồi chiếu bán kính `xy / max(||xy||, 1)` làm toàn bộ phần 4 góc ngoài hình tròn bị nén lên đúng đường tròn biên `||xy|| == 1` (tập trung dọc 4 cung chéo `±45°, ±135°`), khiến chính xác `1 - π/4 ≈ 21.46%` hành động di chuyển trong warmup là bay hết tốc lực ở biên thay vì phân bố đều trên đĩa (để đều trên đĩa cần `r = sqrt(U), θ ~ U[0, 2π)`).
  2. (`CODE_BUG` nhẹ) Trong warmup, dòng 218 vẫn chạy forward toàn bộ actor liên tục (tiêu thụ RNG và tính toán), sau đó dòng 224–230 ghi đè hoàn toàn `act`. Tiếp đó dòng 231, 237, 241 đặt kênh RF của UAV chết về `0.0` (`262.5 mW`), rồi dòng 246 lập tức ghi đè lại bằng `-1.0` (`25 mW`) — là mã chết gây nhiễu khi đọc/bảo trì.
- **Bằng chứng/Phản ví dụ (Python verified)**:
  - Mô phỏng Monte Carlo `N = 200,000` mẫu `Uniform([-1,1]^2)`: tỷ lệ rơi lên biên `||xy|| == 1` là `0.214735`, khớp lý thuyết `1 - π/4 = 0.214602` (`21.46%`).

---

### [X2-B-05] Nhiễm UAV chết vào `mean_p_hello_w`/`mean_p_data_w` và lệch 1 bước trên `prior_hello`/`prior_data`/`next_obs`
- **Bug_Class**: `CODE_BUG`
- **Severity**: `HIGH`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `OPEN_FROM_V385`
- **Prior_V385_ID**: `W2-B-01`
- **File:Line**: `scripts/gpu/train_one_hop_power_v365.py:261-270, 308, 382-383, 436-437`
- **Bằng chứng code**:
```python
# scripts/gpu/train_one_hop_power_v365.py:261-270
active=obs[...,9].detach().cpu()>.5
h=torch.where(active,h,torch.full_like(h,P_MIN))
d=torch.where(active,d,torch.full_like(d,P_MIN))
...
power_hello_sum+=float(h.sum())
power_data_sum+=float(d.sum())

# scripts/gpu/train_one_hop_power_v365.py:308 & 382-383
next_obs=hop_observation95_v365(world,h,d,max_power_w=max_learned_power_w).detach().clone()
...
prior_hello=torch.where(done[:,None],torch.full_like(h,POWER_REF),h).detach()
prior_data=torch.where(done[:,None],torch.full_like(d,POWER_REF),d).detach()

# scripts/gpu/train_one_hop_power_v365.py:436-437
'mean_p_hello_w':power_hello_sum/(envs*6*end_step),
'mean_p_data_w':power_data_sum/(envs*6*end_step),
```
- **Nguyên nhân gốc**:
  1. `power_hello_sum` và `power_data_sum` cộng cả UAV đã chết (được gán `P_MIN = 0.025 W`) rồi chia cho `envs * 6 * end_step` thay vì chỉ cộng và chia theo số UAV đang sống (`active.sum()`).
  2. Nếu UAV chết giữa bước `t` (tức `active == True` đầu bước nhưng `battery_post == 0` cuối bước), `h` và `d` vẫn giữ công suất phát của bước `t` khi truyền vào `next_obs` (dòng 308) và lưu sang `prior_hello`/`prior_data` (dòng 382–383), tạo độ trễ 1 bước không nhất quán giữa trạng thái `alive=0` và đặc trưng `prior_power` trong observation.
- **Bằng chứng/Phản ví dụ (Python verified)**:
  - Khi các UAV sống đều phát `0.100 W`: nếu chết 2/6 UAV, `mean_p_hello_w` báo `0.0750 W` (`-25.00%`); chết 4/6 UAV báo `0.0500 W` (`-50.00%`); chết 5/6 UAV báo `0.0375 W` (`-62.50%`).

---

### [X2-B-06] `world.auto_reset_gpu()` xóa sạch `neighbor82_gcs_metrics` và `neighbor82_production_metrics` trước khi xuất báo cáo
- **Bug_Class**: `CODE_BUG`
- **Severity**: `HIGH`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `OPEN_FROM_V385`
- **Prior_V385_ID**: `W2-B-02`
- **File:Line**: `scripts/gpu/train_one_hop_power_v365.py:376-381, 446-450`; `research/zhang_xue/src/zhang_xue/gpu/metrics_v312.py:22-51`
- **Bằng chứng code**:
```python
# scripts/gpu/train_one_hop_power_v365.py:376-377
if bool(done.any()):
    world.auto_reset_gpu()

# scripts/gpu/train_one_hop_power_v365.py:446-450 (sau khi kết thúc vòng for)
if neighbor82_v377:
    from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381
    from zhang_xue.gpu.metrics_v313 import read_neighbor82_production_metrics_v381
    result['neighbor82_gcs_metrics']=read_neighbor82_gcs_metrics_v381(world.network)
    result['neighbor82_production_metrics']=read_neighbor82_production_metrics_v381(world.network)
```
- **Nguyên nhân gốc**: Trong vòng lặp huấn luyện, mỗi khi có world kết thúc tập (`done.any()`), `world.auto_reset_gpu()` đặt lại toàn bộ bộ đếm mạng của world đó về `0`. Tuy nhiên `read_neighbor82_gcs_metrics_v381` và `read_neighbor82_production_metrics_v381` chỉ được gọi **một lần duy nhất sau khi vòng lặp kết thúc**. Kết quả là mọi số liệu của các tập đã hoàn thành bị mất hoàn toàn; đặc biệt nếu tập cuối kết thúc đúng bước `end_step - 1`, toàn bộ hai khối chỉ số này về `0`.
- **Tác động**: Báo cáo cuối cùng về hiệu năng truyền thông Neighbor82 GCS/production bị hụt toàn bộ các tập đã reset hoặc bằng `0` tuyệt đối.

---

### [X2-B-07] `HybridMATD3V344`: Logits rời rạc không chuẩn hóa (triệt tiêu gradient Gumbel-Softmax) và target Polyak vẫn trôi khi `optimized_actors == 0`
- **Bug_Class**: `CODE_BUG`
- **Severity**: `HIGH`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `OPEN_FROM_V385`
- **Prior_V385_ID**: `W2-B-04` (phần lỗi mã)
- **File:Line**: `uav_network/algorithms/baselines/hybrid_matd3_v344.py:83, 88-89, 150, 222-237, 261-335`
- **Nguyên nhân gốc**:
  1. Nhánh rời rạc của `HybridMATD3V344` không có chuẩn hóa/regularization (logit penalty hoặc clamping) trước `F.gumbel_softmax(..., hard=True)`: khi biên độ logits tăng lớn, xác suất softmax bão hòa về `{0, 1}`, làm đạo hàm Gumbel-Softmax triệt tiêu (`~0`) và khóa cứng quyết định chọn đích định tuyến.
  2. Trong `update()`, khi toàn bộ UAV trong batch đều không có mẫu hợp lệ (`optimized_actors == 0`), vòng lặp vẫn thực thi Polyak update cho mạng target và trả về `actor_loss = 0.0` giả thay vì bỏ qua cập nhật target và gắn cờ không có bước cập nhật actor.
- **Tác động**: Chính sách định tuyến rời rạc dễ kẹt sớm vào cực tiểu cục bộ; target networks bị trôi khỏi online networks trong các batch toàn UAV chết hoặc biên độ cập nhật bằng 0.

---

### [X2-B-08] `HybridMATD3V344`: 6 centralized critics dư thừa cùng mục tiêu và `epsilon=0.3` cố định không suy giảm
- **Bug_Class**: `RESEARCH_DESIGN`
- **Severity**: `MEDIUM`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `OPEN_FROM_V385`
- **Prior_V385_ID**: `W2-B-04` (phần thiết kế)
- **File:Line**: `uav_network/algorithms/baselines/hybrid_matd3_v344.py:45-64, 150`; `scripts/gpu/train_one_hop_power_v365.py:218`
- **Nguyên nhân gốc**:
  1. `HybridMATD3V344` khởi tạo 6 cặp centralized critics độc lập (`critic1[0..5]`, `critic2[0..5]`) dù toàn đội dùng **cùng một scalar team reward** và **cùng một joint observation + joint action** đầu vào. Về mặt toán học MARL hợp tác (team reward), 6 cặp critic này học cùng một hàm `Q(s, a)`, làm tăng `6×` chi phí tính toán và bộ nhớ mà không mang lại lợi thế biểu diễn.
  2. `epsilon` (mặc định `0.3`) được giữ cố định suốt toàn bộ quá trình huấn luyện sau warmup (không có lịch giảm dần), duy trì 30% nhiễu khám phá ngay cả ở giai đoạn hội tụ cuối.
- **Phân loại**: Đây là lựa chọn `RESEARCH_DESIGN` (không vi phạm bất biến lập trình) nhưng ảnh hưởng trực tiếp tới tốc độ hội tụ và hiệu suất tính toán trên CPU/GPU.

---

### [X2-B-09] `active_uav_seconds` hardcode `dt_s == 1.0`
- **Bug_Class**: `CODE_BUG`
- **Severity**: `MEDIUM`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `OPEN_FROM_V385`
- **Prior_V385_ID**: `W2-B-05` (phần 1)
- **File:Line**: `scripts/gpu/train_one_hop_power_v365.py:307`
- **Bằng chứng code**:
```python
# scripts/gpu/train_one_hop_power_v365.py:307
sum_fields['active_uav_seconds']+=int((battery_pre>0).sum())
```
- **Nguyên nhân gốc**: Không nhân với `float(world.params.dt_s)` (dù `one_hop_energy_ledger_v386.py:64` đã đọc đúng `float(world.params.dt_s)`). Khi chạy bất kỳ cấu hình nào có `dt_s != 1.0` (ví dụ `dt_s = 0.5 s` hoặc `2.0 s`), chỉ số `active_uav_seconds` sai lệch đúng hệ số `1 / dt_s`.

---

### [X2-B-10] Lỗi resume checkpoint CPU/CUDA (`set_rng_state_all` crash khác số GPU, thiếu `random.seed`, `world_arrays` mong manh)
- **Bug_Class**: `CODE_BUG`
- **Severity**: `MEDIUM`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `OPEN_FROM_V385`
- **Prior_V385_ID**: `W2-B-06`
- **File:Line**: `scripts/gpu/one_hop_checkpoint_v383.py:37-42, 57-58, 70-71, 85-86`; `scripts/gpu/train_one_hop_power_v365.py:132-133, 187-198`
- **Bằng chứng code**:
```python
# scripts/gpu/train_one_hop_power_v365.py:132-133
torch.manual_seed(seed);np.random.seed(seed)
rng=np.random.default_rng(seed)  # thiếu random.seed(seed)!

# scripts/gpu/one_hop_checkpoint_v383.py:58 & 86
'cuda_rng':torch.cuda.get_rng_state_all() if model.device.type=='cuda' else []
...
if saved['cuda_rng']:torch.cuda.set_rng_state_all(saved['cuda_rng'])
```
- **Nguyên nhân gốc**:
  1. `save_one_hop_checkpoint` lưu toàn bộ `cuda_rng` của tất cả GPU trên máy lưu (`get_rng_state_all`), và `restore_one_hop_checkpoint` gọi `set_rng_state_all`. Nếu lưu trên máy 2 GPU (ví dụ Kaggle 2×T4) rồi resume trên máy 1 GPU (hoặc ngược lại), PyTorch lập tức ném `IndexError`/`RuntimeError` dù learner chỉ chạy trên `cuda:0`.
  2. `train_one_hop_power_v365.py:132` không gọi `random.seed(seed)` lúc khởi tạo (trong khi checkpoint lại lưu/khôi phục `random.getstate()`), làm mất khả năng tái lập giữa lần chạy mới với bất kỳ mã nào dùng module `random`.
  3. `world_arrays(world)` (dòng 37–42) so khớp tuyệt đối tập khóa `arrays.keys() != saved['world'].keys()` (dòng 71), phụ thuộc vào việc dòng 189 gọi trước `hop_observation95_v365` để sinh scratch array lười; nếu bất kỳ scratch array lười nào khác chỉ sinh sau bước `step_radio_power` đầu tiên, lần resume từ bước `t >= 1` sẽ thất bại do lệch khóa.

---

### [X2-B-11] Lệch TTL `328–350 µs` giữa `hello_rx_at_us` và `route_expiry` trong `one_hop_world_v365.py`
- **Bug_Class**: `CODE_BUG`
- **Severity**: `MEDIUM`
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V386_Status**: `OPEN_FROM_V385`
- **Prior_V385_ID**: `W2-B-07`
- **File:Line**: `scripts/gpu/one_hop_world_v365.py:50-59`
- **Nguyên nhân gốc**: Thời điểm nhận gói HELLO (`hello_rx_at_us`) và mốc hết hạn tuyến (`route_expiry`) sử dụng hai mốc thời gian lệch nhau đúng thời lượng truyền gói HELLO trên không (`328–350 µs` tùy kích thước khung 82B/110B), khiến láng giềng có thể hết hạn sớm hoặc muộn hơn một khoảng `~0.35 ms` ở biên cửa sổ TTL.

---

### [X2-B-12] `MASAC`: `log_alpha` không clamp (rủi ro `inf`/`NaN`) VÀ `probs`/`logs` của UAV chết không được mask trong `_sample()`
- **Bug_Class**: `CODE_BUG`
- **Severity**: `CRITICAL`
- **Reachability**: `SHARED_CORE`
- **V386_Status**: `OPEN_FROM_V385`
- **Prior_V385_ID**: `W2-B-08`
- **File:Line**: `uav_network/algorithms/masac/learner.py:54-55, 91-109, 268, 281-298, 378-396, 411-434`
- **Nguyên nhân gốc**:
  1. Tham số nhiệt độ tự động `log_alpha` được cập nhật trực tiếp qua Adam mà không có giới hạn `clamp_` (ví dụ `[-20, 5]`). Khi entropy ước lượng vượt hoặc tụt sâu dưới target entropy trong nhiều bước liên tiếp, `exp(log_alpha)` dễ bùng nổ lên `inf`/`NaN` hoặc sụp về `0.0`, phá hỏng hoàn toàn mục tiêu Bellman và actor loss.
  2. Trong `_sample()`, xác suất rời rạc `probs` và `log_probs` (`logs`) của các UAV đã chết không được mask về `0` trước khi tính kỳ vọng entropy và cập nhật `alpha_loss`, làm UAV chết bơm nhiễu entropy giả vào cả tổn thất nhiệt độ `alpha` lẫn mục tiêu soft-Q.

---

### [X2-B-13] `RolloutBatchNorm1d` cập nhật EMA `2×–3×` mỗi batch, rò rỉ gradient UAV chết trong `MATD3`, và `canonical_continuous` ánh xạ RF `0.0 → 262.5 mW`
- **Bug_Class**: `CODE_BUG`
- **Severity**: `HIGH`
- **Reachability**: `SHARED_CORE`
- **V386_Status**: `OPEN_FROM_V385`
- **Prior_V385_ID**: `W2-B-09`
- **File:Line**: `uav_network/algorithms/matd3/learner.py:109-201, 298-378`; `uav_network/algorithms/models.py:14-27`; `uav_network/algorithms/action_utils.py:6-33`
- **Nguyên nhân gốc**:
  1. `RolloutBatchNorm1d` cập nhật `running_mean`/`running_var` trên mỗi lần forward ở chế độ `train()`. Trong một bước cập nhật `MATD3`, cùng một mạng (hoặc cùng batch) được gọi forward 2–3 lần, làm momentum hiệu dụng tăng từ `m = 0.1` lên `1 - (1 - 0.1)^2 = 0.1900` (2×) hoặc `1 - (1 - 0.1)^3 = 0.2710` (3×), làm thống kê BN dao động mạnh và lệch giữa train/eval.
  2. `MATD3` không chặn hoàn toàn đường truyền gradient qua hành động của UAV chết trong bước tính actor loss.
  3. `canonical_continuous` trong `action_utils.py` đặt giá trị mặc định/mask của UAV chết ở kênh công suất RF về `0.0` (tương ứng điểm giữa `(0.025 + 0.5)/2 = 0.2625 W = 262.5 mW`) thay vì `-1.0` (`25 mW`).

---

### [X2-B-14] AMP FP16 overflow skip không báo hiệu cho learner: vẫn tăng `updates`, chạy `update_targets()` & `alpha_step`, báo sai `critic_gradient_clipped=1.0`
- **Bug_Class**: `CODE_BUG`
- **Severity**: `HIGH`
- **Reachability**: `SHARED_CORE`
- **V386_Status**: `OPEN_FROM_V385`
- **Prior_V385_ID**: `W2-B-10`
- **File:Line**: `uav_network/algorithms/precision.py:138-160`; `uav_network/algorithms/matd3/learner.py:280-296, 408, 452-457`; `uav_network/algorithms/masac/learner.py:317-330, 418-434, 457-461`
- **Nguyên nhân gốc**: Khi bật AMP FP16 và gặp gradient overflow (`inf`/`NaN`), `GradScaler` bỏ qua `optimizer.step()` và giảm scale, nhưng helper trong `precision.py` không trả về cờ `stepped: bool` rõ ràng cho `MATD3`/`MASAC`. Do đó learner vẫn: (a) tăng `updates` và `actor_updates` (làm lệch chu kỳ `policy_delay`), (b) gọi `update_targets()` dù online weights không hề thay đổi, (c) cập nhật `alpha` trong `MASAC`, và (d) ghi nhận `critic_gradient_clipped = 1.0` giả dù không có bước tối ưu nào được thực hiện.

---

### [X2-B-15] `GPUHybridReplayBuffer.state_dict(copy=False)` live-view aliasing và `checkpoints.py` bỏ qua RNG state
- **Bug_Class**: `CODE_BUG`
- **Severity**: `MEDIUM`
- **Reachability**: `SHARED_CORE`
- **V386_Status**: `OPEN_FROM_V385`
- **Prior_V385_ID**: `W2-B-11`
- **File:Line**: `uav_network/algorithms/hybrid_replay.py:207-221`; `uav_network/algorithms/checkpoints.py:21-78`
- **Nguyên nhân gốc**:
  1. Khi buffer đã đầy, `state_dict(copy=False)` trả về tham chiếu trực tiếp (live view) tới tensor nội bộ thay vì bản sao độc lập; mọi `add_batch` sau thời điểm chụp ảnh sẽ âm thầm ghi đè lên snapshot trong bộ nhớ.
  2. `checkpoints.py` dùng chung không lưu và không khôi phục trạng thái RNG (`torch`, `cuda`, `numpy`, `python`), phá vỡ khả năng tái lập bit-exact sau resume ở các pipeline dùng `checkpoints.py`.

---

### [X2-B-16] 6 lỗi nghiêm trọng chưa sửa trong `VanillaMATD3` và `VanillaMASAC` (`LEGACY`)
- **Bug_Class**: `CODE_BUG`
- **Severity**: `CRITICAL`
- **Reachability**: `LEGACY`
- **V386_Status**: `OPEN_FROM_V385`
- **Prior_V385_ID**: `W2-B-12`
- **File:Line**: `uav_network/algorithms/baselines/vanilla.py:94-103, 174-189, 298-354`; `uav_network/algorithms/baselines/vanilla_masac.py:46-78, 130-198`
- **Nguyên nhân gốc**: Cả hai tệp baseline cổ điển giữ nguyên SHA-256 từ V385 với toàn bộ 6 lỗi nghiêm trọng chưa được sửa (sai lệch xử lý mask/dead-UAV, sai chuẩn hóa/gán nhánh hành động liên tục–rời rạc, thiếu ổn định nhiệt độ `alpha` và lỗi đồng bộ cập nhật target/buffer). Không ảnh hưởng trực tiếp tới đường chạy `train_one_hop_power_v365.py`, nhưng sẽ cho kết quả sai lệch nghiêm trọng nếu chạy lại baseline `VanillaMATD3`/`VanillaMASAC` để so sánh bài báo.

---

### [X2-B-17] `train_joint_radio_v345.py` vẫn giữ `262.5 mW` dead-UAV warmup và thiếu miễn trừ phạt tĩnh IDLE (`LEGACY`)
- **Bug_Class**: `CODE_BUG`
- **Severity**: `HIGH`
- **Reachability**: `LEGACY`
- **V386_Status**: `OPEN_FROM_V385`
- **Prior_V385_ID**: `W2-B-13`
- **File:Line**: `scripts/gpu/train_joint_radio_v345.py:138-144, 156, 189-196, 212-213, 261-262`
- **Nguyên nhân gốc**: Runner V345 không nhận bản vá `funded_idle_baseline_v386` và vẫn đặt hành động liên tục của UAV chết về `0.0` (`262.5 mW`) trong warmup cũng như phạt toàn bộ năng lượng nghe nền tĩnh (IDLE) vào hàm thưởng, tạo chênh lệch định nghĩa thưởng và công suất UAV chết so với đường chạy Neighbor82 V386.

---

## 4. Khuyến nghị ưu tiên xử lý cho V387 (Domain X2)
1. **Khẩn cấp trên `ACTIVE_NEIGHBOR82`**:
   - Sửa `one_hop_episode_metrics_v383.py:29` thành:
     ```python
     counts = state.setdefault('counts', {})
     counts[key] = counts.get(key, state['episodes'] - 1 if key in state['totals'] else 0) + 1
     ```
     (tránh cả `KeyError: 'counts'` lẫn lỗi thổi phồng `(N+1)×`).
   - Lưu/tích lũy `neighbor82_gcs_metrics` và `neighbor82_production_metrics` **trước** `world.auto_reset_gpu()` (`X2-B-06`).
   - Lọc `active` khi tính `mean_p_hello_w`/`mean_p_data_w` và cập nhật `prior_hello`/`prior_data` theo `battery_post > 0` (`X2-B-05`).
   - Kiểm tra `prop.sum() < -1e-3` trước khi clamp trong `decompose_step_energy_v386` (`X2-B-02`) và nhân `dt_s` cho `active_uav_seconds` (`X2-B-09`).
   - Bổ sung logit regularization & bỏ qua Polyak update khi `optimized_actors == 0` trong `HybridMATD3V344` (`X2-B-07`).
2. **Khẩn cấp trên `SHARED_CORE`** (trước khi chạy lại `MASAC`/`MATD3` FP16):
   - Clamp `log_alpha` và mask `probs`/`logs` UAV chết trong `MASAC` (`X2-B-12`).
   - Trả về cờ `stepped` từ `precision.py` khi AMP FP16 skip (`X2-B-14`) và sửa `RolloutBatchNorm1d` EMA / `canonical_continuous` (`X2-B-13`).
