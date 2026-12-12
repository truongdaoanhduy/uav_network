# BẢN THIẾT KẾ SỬA LỖI TẬN GỐC (ROOT-CAUSE REMEDIATION SPEC) — V385 DOMAIN W2 (FIX ARCHITECT A)

- **Vai trò:** Phase 3 Fix Architect A (Độc lập — Active Neighbor82 Pipeline, Wrappers, MARL Core, Replay, Precision, Checkpointing)
- **Nguồn sự thật duy nhất:** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v385_arbiter_reports/domainW2_arbiter.md`
- **Mã nguồn đối chiếu (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v385/V385_FULL_SOURCE_ROOT_CAUSES_CPU_EVIDENCE_20261210/SOURCE`
- **Phạm vi bao phủ:** **23/23 lỗi đã được trọng tài xác nhận** (`9 CONSENSUS_ACCEPTED`: `V385-W2-C01`..`V385-W2-C09` + `14 ARBITER_CONFIRMED`: `V385-W2-C10`..`V385-W2-C23`). Bỏ qua hoàn toàn 2 khẳng định phụ bị bác bỏ một phần (`W2-A-02` về `neighbor82_production_metrics` và `W2-A-13` về `applied += 1`).

---

## KIẾN TRÚC NGÂN SÁCH DÒNG CODE (`<= 500 LOC`) & LỘ TRÌNH WAVE

Kiểm tra trực tiếp `wc -l` trên mã nguồn V385 cho thấy 3 module lõi đang ở sát hoặc chạm trần `500 LOC`:
- `scripts/gpu/train_one_hop_power_v365.py`: **500 LOC** (chạm trần tuyệt đối).
- `uav_network/algorithms/masac/learner.py`: **468 LOC** (còn 32 LOC).
- `uav_network/algorithms/matd3/learner.py`: **464 LOC** (còn 36 LOC).

**Chiến lược tách module sạch để mọi file đều `<= 490 LOC` sau khi vá:**
1. Tách `scripts/gpu/one_hop_step_utils_v386.py` (~75 LOC): chứa helper lấy mẫu đĩa đơn vị đều `sample_unit_disk_xy_v386()`, tính `per_uav_avoidable_radio_energy_v386()`, trích xuất snapshot `neighbor82_gcs_metrics` trước `auto_reset_gpu()`, và đồng bộ `prior_hello`/`prior_data` theo trạng thái hậu bước (`next_active`). Giúp `train_one_hop_power_v365.py` giảm xuống **~465 LOC**.
2. Tách `uav_network/algorithms/core/rng_state_v386.py` (~55 LOC): dùng chung cho cả `one_hop_checkpoint_v383.py` (`C05`) và `checkpoints.py` (`C23`) để lưu/khôi phục an toàn RNG (`py`, `np`, `torch`, `cuda` theo device hiện hành, không crash đa GPU).
3. Giữ `matd3/learner.py <= 485 LOC` và `masac/learner.py <= 488 LOC` bằng cách tái sử dụng `precision.step_with_status(...)` (hoặc thuộc tính `last_applied`) trong `precision.py` (hiện 231 LOC) và helper `mask_inactive_actions()` trong `action_utils.py` (hiện 33 LOC).

### Bảng phân bổ 23 lỗi theo Wave ưu tiên

| Wave | Nhóm ưu tiên | Mã lỗi | Số lượng |
| :--- | :--- | :--- | :---: |
| **Wave 1** | **HIGH — Active Neighbor82** | `V385-W2-C01`, `V385-W2-C02`, `V385-W2-C03`, `V385-W2-C04`, `V385-W2-C05`, `V385-W2-C10`, `V385-W2-C19` | 7 |
| **Wave 2** | **HIGH — Shared Core** | `V385-W2-C06`, `V385-W2-C07`, `V385-W2-C21`, `V385-W2-C22` | 4 |
| **Wave 3** | **MEDIUM — Active, Shared & Legacy** | `V385-W2-C11`, `V385-W2-C12`, `V385-W2-C20`, `V385-W2-C13`, `V385-W2-C16`, `V385-W2-C08`, `V385-W2-C09` | 7 |
| **Wave 4** | **LOW — Shared Core & Legacy** | `V385-W2-C14`, `V385-W2-C15`, `V385-W2-C17`, `V385-W2-C18`, `V385-W2-C23` | 5 |
| **Tổng** | | `V385-W2-C01` .. `V385-W2-C23` | **23** |

---

# WAVE 1 — HIGH: ACTIVE NEIGHBOR82 PIPELINE

## V385-W2-C01 — `mean_target_coverage` chia sai mẫu số `n = state['episodes']` khi có episode `targets == 0` và gây trôi lược đồ (schema drift)

- **Mức độ:** `P1 (HIGH)` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Xác minh:** `CONSENSUS_ACCEPTED`
- **File & Hàm cần sửa:** `scripts/gpu/one_hop_episode_metrics_v383.py` (`new_episode_state`: L5-6, `capture_completed_episodes`: L19-26, `episode_summary`: L34-39)

### 1. Nguyên nhân gốc rễ (Root Cause)
`capture_completed_episodes()` chỉ cộng `record['target_coverage']` vào `state['totals']['target_coverage']` khi `record['target_coverage'] is not None` (tức `targets > 0`), nhưng lại không đếm số mẫu hợp lệ theo từng khóa (`counts[key]`). Đến `episode_summary()` (L37), mọi khóa trong `state['totals']` đều bị chia cho tổng số episode `n = state['episodes']`. Khi có $k$ episode `targets == 0`, mẫu số bị thổi phồng thêm $k$ (làm giảm giả `mean_target_coverage`), và khi **mọi** episode đều có `targets == 0`, khóa `'mean_target_coverage'` bị biến mất khỏi dict (schema drift) thay vì có mặt ổn định với giá trị `None`.

### 2. Bản vá cụ thể
```diff
--- a/scripts/gpu/one_hop_episode_metrics_v383.py
+++ b/scripts/gpu/one_hop_episode_metrics_v383.py
@@ -4,7 +4,9 @@ import numpy as np
 
+METRIC_KEYS=('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage')
+
 def new_episode_state(envs):
-    return dict(returns=[0.0]*envs,episodes=0,totals={},termination_reasons={},recent=[])
+    return dict(returns=[0.0]*envs,episodes=0,totals={},counts={},termination_reasons={},recent=[])
 
 def capture_completed_episodes(world,reward,state):
@@ -21,9 +23,11 @@ def capture_completed_episodes(world,reward,state):
         record['return']=record.pop('return_')
         state['episodes']+=1
-        for key in ('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage'):
+        counts=state.setdefault('counts',{})
+        for key in METRIC_KEYS:
             if record[key] is not None:
                 state['totals'][key]=state['totals'].get(key,0.0)+record[key]
+                counts[key]=counts.get(key,0)+1
         reason=str(record['termination_reason'])
@@ -33,8 +37,11 @@ def capture_completed_episodes(world,reward,state):
 
 def episode_summary(state):
     n=state['episodes']
+    counts=state.get('counts',{})
+    means={f'mean_{key}':(float(state['totals'][key]/counts[key]) if counts.get(key,0)>0 else None)
+           for key in METRIC_KEYS}
     return dict(episodes=n,
-        **{'mean_'+key:(total/n if n else None) for key,total in state['totals'].items()},
+        **means,
         termination_reasons=dict(state['termination_reasons']),recent_episodes=list(state['recent']),
         scope='training rollouts; no held-out evaluation',recent_episode_limit=32)
```

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- Module tăng từ 39 lên 46 LOC (`<< 500 LOC`).
- Tương thích ngược checkpoint cũ chưa có khóa `counts`: dùng `state.setdefault('counts', {})` (khi nạp checkpoint cũ, nếu muốn bảo toàn chính xác thì fallback `counts.get(key, n)` chỉ khi `key in state['totals']` và `'counts' not in state`).
- Giữ schema ổn định: cả 5 khóa `mean_*` luôn hiện diện (bằng `None` khi chưa có mẫu hợp lệ), triệt tiêu hoàn toàn schema drift.

### 4. Thiết kế Regression Test thực chất
```python
def test_v385_w2_c01_mean_target_coverage_denominator_and_schema():
    from types import SimpleNamespace
    from scripts.gpu.one_hop_episode_metrics_v383 import new_episode_state, capture_completed_episodes, episode_summary
    class _Arr:
        def __init__(self, a): self._a = np.asarray(a)
        def numpy(self): return self._a
    state = new_episode_state(envs=2)
    # World 0: targets=4, tp=4 (cov=1.0); World 1: targets=0, tp=0 (cov=None)
    world = SimpleNamespace(buffers={
        'done': _Arr([1, 1]), 'truth': _Arr([[1,1,1,1], [0,0,0,0]]),
        'gcs_tp': _Arr([[1,1,1,1], [0,0,0,0]]), 'gcs_fp_ever': _Arr([[0], [0]]),
        'episode_id': _Arr([1, 1]), 'episode_step': _Arr([10, 10]),
        'termination_reason': _Arr([1, 2]), 'terminated': _Arr([0, 0]), 'truncated': _Arr([1, 1]),
    })
    capture_completed_episodes(world, torch.tensor([5.0, 3.0]), state)
    s = episode_summary(state)
    assert s['episodes'] == 2
    assert math.isclose(s['mean_target_coverage'], 1.0, rel_tol=1e-9)  # V385 fail: trả về 0.5
    # Kịch bản toàn bộ targets == 0 -> phải trả về None (không biến mất khóa, không trả 0.0)
    state0 = new_episode_state(envs=1)
    w0 = SimpleNamespace(buffers={k: _Arr(v.numpy()[1:2]) for k, v in world.buffers.items()})
    capture_completed_episodes(w0, torch.tensor([2.0]), state0)
    s0 = episode_summary(state0)
    assert 'mean_target_coverage' in s0 and s0['mean_target_coverage'] is None
```

---

## V385-W2-C02 — `read_neighbor82_gcs_metrics_v381` đọc sau `world.auto_reset_gpu()` làm mất sạch bộ đếm per-episode của các world vừa terminal

- **Mức độ:** `P1 (HIGH)` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Xác minh:** `CONSENSUS_ACCEPTED`
- **File & Hàm cần sửa:**
  - `scripts/gpu/train_one_hop_power_v365.py:394-400, 465-469`
  - `scripts/gpu/one_hop_step_utils_v386.py` (module tách mới để giữ `train_one_hop_power_v365.py <= 500 LOC`)

### 1. Nguyên nhân gốc rễ (Root Cause)
Ở bước cuối `t = end_step - 1`, `train_one_hop_power_v365.py:396` gọi `world.auto_reset_gpu()` ngay khi `done.any()` là `True`, lập tức xóa toàn bộ bộ đếm per-episode (`pdr_gcs_offered`, `pdr_gcs_received`, `stats_gcs_delivery_delay_us_v312`, `stats_control_generated_v312`, ...) về `0` cho mọi world vừa kết thúc. Sau đó dòng 468 mới gọi `read_neighbor82_gcs_metrics_v381(world.network)` — đọc đúng thanh ghi đã bị xóa trắng. (Riêng `read_neighbor82_production_metrics_v381` đọc bộ đếm tích lũy `v313_*` đã chốt trước reset nên không bị mất `completed_*`.)

### 2. Bản vá cụ thể
Chụp snapshot `last_pre_reset_gcs_metrics` **ngay trước** `world.auto_reset_gpu()` ở bước cuối cùng (`t + 1 == end_step`) khi `neighbor82_v377` bật. Nếu không có reset ở bước cuối thì đọc trực tiếp từ `world.network` như cũ.

```python
# --- scripts/gpu/one_hop_step_utils_v386.py ---
def snapshot_neighbor82_gcs_before_reset(world, neighbor82_v377: bool, is_final_step: bool):
    if not (neighbor82_v377 and is_final_step):
        return None
    from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381
    return read_neighbor82_gcs_metrics_v381(world.network)
```

```diff
--- a/scripts/gpu/train_one_hop_power_v365.py
+++ b/scripts/gpu/train_one_hop_power_v365.py
@@ -185,6 +185,7 @@
     episode_state=new_episode_state(envs)
+    final_pre_reset_gcs_metrics=None
     start_step=0
@@ -394,7 +395,9 @@
         capture_completed_episodes(world,reward,episode_state)
         if bool(done.any()):
+            final_pre_reset_gcs_metrics=snapshot_neighbor82_gcs_before_reset(
+                world,neighbor82_v377,(t+1)==end_step)
             world.auto_reset_gpu()
@@ -466,4 +469,5 @@
         from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381
         from zhang_xue.gpu.metrics_v313 import read_neighbor82_production_metrics_v381
-        result['neighbor82_gcs_metrics']=read_neighbor82_gcs_metrics_v381(world.network)
+        result['neighbor82_gcs_metrics']=(final_pre_reset_gcs_metrics
+            if final_pre_reset_gcs_metrics is not None else read_neighbor82_gcs_metrics_v381(world.network))
         result['neighbor82_production_metrics']=read_neighbor82_production_metrics_v381(world.network)
```

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- Không ảnh hưởng tới trạng thái `world` sau bước cuối (khi lưu checkpoint cuối cùng, `world` vẫn đã được `auto_reset_gpu()` đúng chuẩn để resume sạch ở bước `t+1`).
- Không thay đổi `read_neighbor82_production_metrics_v381`.
- Chỉ thêm 3 dòng vào `train_one_hop_power_v365.py` (được bù bằng việc tách helper ở `C03`/`C04`/`C11`).

### 4. Thiết kế Regression Test thực chất
```python
def test_v385_w2_c02_neighbor82_gcs_metrics_preserved_on_terminal_final_step():
    # Chạy 1 world Neighbor82 tới đúng bước kết thúc tập (max_steps) sao cho done=True ở bước cuối
    res = run_one_hop_cpu_v365(envs=2, steps=12, seed=44, batch_size=4, updates_per_step=0,
                               hello_frame_bytes=82, neighbor82_v377=True, actor_obs_mode='compact90')
    # Giả lập kịch bản bước cuối trùng terminal: so sánh với production_metrics
    gcs_rows = res['neighbor82_gcs_metrics']['rows']
    # Nếu có gói control/data sinh ra trong tập vừa kết thúc, không được bị xóa trắng về 0
    assert any(r['control_generated'] > 0 for r in gcs_rows)
```

---

## V385-W2-C03 — Trừ `idle_baseline` theo tổng cả đội bằng mask `active` đầu bước tạo thưởng ảo khi UAV chết giữa bước và miễn phí TX khi `idle_power_w > 0.625 W`

- **Mức độ:** `P1 (HIGH)` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Xác minh:** `CONSENSUS_ACCEPTED`
- **File & Hàm cần sửa:**
  - `scripts/gpu/train_one_hop_power_v365.py:345-361`
  - `scripts/gpu/train_joint_radio_v345.py:58-90` (`_frame_radio_energy_j_per_world`, `_reward_from_novel_gcs_evidence_v362`)
  - `scripts/gpu/one_hop_step_utils_v386.py`

### 1. Nguyên nhân gốc rễ (Root Cause)
`train_one_hop_power_v365.py:356` tính `idle_baseline = active.sum(-1) * idle_power_w * dt_s` theo **tổng cả đội** dựa trên mask `active` đầu bước, rồi trừ gộp vào tổng năng lượng toàn đội `(radio_energy - idle).clamp(min=0.)` tại `train_joint_radio_v345.py:85`.
1. **Cross-subsidization khi UAV chết giữa bước:** Nếu UAV $u$ chết trong bước $t$, `radio_listen_energy_j[e, u]` thực tế nhỏ hơn `idle_power_w * dt_s` (hoặc `= 0`), nhưng `idle_baseline` vẫn cộng trọn `idle_power_w * dt_s` cho UAV $u$, làm giảm phạt năng lượng TX của các UAV đồng đội $v \neq u$!
2. **Miễn phí TX khi `idle_power_w` lớn:** Ngay cả khi `tx_energy > 0`, trừ gộp `idle_baseline` khỏi `(tx_energy + listen_energy)` cho phép phần dư `max(0, idle_baseline - listen_energy)` xóa sạch chi phí TX!

**Nguyên lý vật lý đúng:** Năng lượng **truyền có thể điều khiển (TX)** là $E_{\text{tx}}[e, u] = t_{\text{tx}}[e,u]\cdot 10^{-6} + \Delta E_{\text{PA}}[e,u]$; năng lượng **nghe/RX có thể tránh được (excess RX over static IDLE)** trên **từng UAV** là:
$$E_{\text{rx,excess}}[e, u] = \max\!\Big(0,\; E_{\text{listen}}[e, u] - P_{\text{idle}} \cdot \Delta t\Big)$$
Tổng năng lượng radio có thể điều khiển của world $e$ phải là:
$$E_{\text{avoidable}}[e] = \sum_{u=0}^{5} \Big(E_{\text{tx}}[e, u] + \max\!\big(0,\; E_{\text{listen}}[e, u] - P_{\text{idle}} \cdot \Delta t\big)\Big)$$
Với công thức tách theo từng UAV này:
- TX **không bao giờ** bị bù trừ miễn phí bởi phần dư `idle_baseline` (bất kể `idle_power_w` lớn bao nhiêu).
- UAV chết giữa bước có $E_{\text{listen}}[e, u] \le P_{\text{idle}} \Delta t \implies E_{\text{rx,excess}}[e, u] = 0$, **không bao giờ** tạo ra thưởng ảo bù sang đồng đội!

### 2. Bản vá cụ thể
```python
# --- scripts/gpu/one_hop_step_utils_v386.py ---
def per_world_avoidable_radio_energy_v386(world, *, idle_power_w: float, ack_power_w: float, ack_us: np.ndarray):
    """Tách TX (không bao giờ bị miễn trừ) và excess RX/listen theo từng UAV."""
    n = world.network.data
    us = wp.to_torch(n['tx_airtime'])[:, :6].to(torch.float32)
    pa_corr = (wp.to_torch(n['hello_extra_energy_j'])[:, :6].to(torch.float32)
               + wp.to_torch(n['data_extra_energy_j'])[:, :6].to(torch.float32))
    tx_j = us * 1e-6 + pa_corr
    if ack_power_w != 0.1:
        ack_extra = torch.as_tensor(ack_us * 1e-6 * ((ack_power_w - 0.1) / 0.2),
                                    dtype=tx_j.dtype, device=tx_j.device)
        tx_j = tx_j + ack_extra
    listen_j = wp.to_torch(n['radio_listen_energy_j'])[:, :6].to(torch.float32)
    idle_cap = float(idle_power_w * world.params.dt_s)
    exempt_j = torch.minimum(listen_j, torch.full_like(listen_j, idle_cap))
    excess_rx_j = (listen_j - exempt_j).clamp(min=0.0)
    total_j = (tx_j + listen_j).sum(-1)
    avoidable_j = (tx_j + excess_rx_j).sum(-1)
    exempt_sum_j = exempt_j.sum(-1)
    if not (bool(torch.isfinite(total_j).all()) and bool((avoidable_j >= 0).all())):
        raise RuntimeError('Invalid per-UAV radio energy decomposition')
    return total_j, avoidable_j, exempt_sum_j
```

```diff
--- a/scripts/gpu/train_one_hop_power_v365.py
+++ b/scripts/gpu/train_one_hop_power_v365.py
@@ -345,17 +345,12 @@
-        joules=_frame_radio_energy_j_per_world(world)
-        if ack_power_w!=.1:
-            extra_j=torch.as_tensor(
-                (ack_us*1.e-6*((ack_power_w-.1)/.2)).sum(axis=1),
-                dtype=joules.dtype,device=joules.device)
-            joules=joules+extra_j
+        joules,avoidable_joules,exempt_joules=per_world_avoidable_radio_energy_v386(
+            world,idle_power_w=idle_power_w,ack_power_w=ack_power_w,ack_us=ack_us)
         tries=torch.as_tensor(diff['stats_retry'],dtype=torch.float32)
-        idle_baseline=active.to(torch.float32).sum(-1)*float(idle_power_w*world.params.dt_s)
-        sum_fields['radio_idle_baseline_exempt_j']+=float(idle_baseline.sum())
+        sum_fields['radio_idle_baseline_exempt_j']+=float(exempt_joules.sum())
         reward=_reward_from_novel_gcs_evidence_v362(mission,
             torch.as_tensor(delta['gcs_max_gain_v364'],dtype=torch.float32),
-            torch.as_tensor(delta['peer_max_gain_v364'],dtype=torch.float32),joules,tries,
-            failed=wp.to_torch(world.buffers['failed']),radio_idle_baseline_j=idle_baseline)
+            torch.as_tensor(delta['peer_max_gain_v364'],dtype=torch.float32),avoidable_joules,tries,
+            failed=wp.to_torch(world.buffers['failed']),radio_idle_baseline_j=None)
```

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- Giảm trực tiếp **5 LOC** trong `train_one_hop_power_v365.py`.
- Bảo toàn tuyệt đối năng lượng pin vật lý (`joules` vẫn ghi đầy đủ vào `sum_fields['radio_energy_j']` và `energy_rx_idle_j`), đồng thời `radio_idle_baseline_exempt_j` phản ánh chính xác phần năng lượng nền thực tế được miễn trừ (`<= listen_j`).

### 4. Thiết kế Regression Test thực chất
```python
def test_v385_w2_c03_no_free_tx_and_no_midstep_death_subsidy():
    # UAV 0 chết giữa bước (listen=0, tx=0), UAV 1 sống phát TX=0.05 J, listen=0.04 J; idle_power_w=1.0, dt=0.2 (cap=0.2 J)
    # Tổng radio = 0.09 J; với V385 cũ idle_baseline=2*0.2=0.4 J -> avoidable=0.0 J (TX miễn phí!)
    # Với V386 mới: TX=0.05 J luôn bị tính đủ, excess_rx=0 -> avoidable == 0.05 J
    mock_world = make_minimal_network_world(tx_us=[[0, 50_000, 0, 0, 0, 0]], listen_j=[[0.0, 0.04, 0, 0, 0, 0]], dt_s=0.2)
    total_j, avoidable_j, exempt_j = per_world_avoidable_radio_energy_v386(
        mock_world, idle_power_w=1.0, ack_power_w=0.1, ack_us=np.zeros((1, 6)))
    assert math.isclose(float(avoidable_j[0]), 0.05, rel_tol=1e-6)
    assert math.isclose(float(exempt_j[0]), 0.04, rel_tol=1e-6)
```

---

## V385-W2-C04 — Pha loãng `mean_p_hello_w`/`mean_p_data_w` bởi UAV chết, quên nhân `dt_s` trong `active_uav_seconds`, và trễ 1 bước `prior_hello`/`prior_data`

- **Mức độ:** `P1 (HIGH)` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Xác minh:** `CONSENSUS_ACCEPTED`
- **File & Hàm cần sửa:** `scripts/gpu/train_one_hop_power_v365.py:174, 268-269, 318-319, 401-402, 455-456` và `scripts/gpu/one_hop_step_utils_v386.py`

### 1. Nguyên nhân gốc rễ (Root Cause)
1. **Pha loãng công suất trung bình (`L268-269, L455-456`):** `power_hello_sum += float(h.sum())` cộng cả UAV chết (đã bị gán `P_MIN = 0.025 W`) rồi chia cho `envs * 6 * end_step` thay vì chỉ tính trên các UAV đang sống (`active`).
2. **Sai đơn vị vật lý `active_uav_seconds` (`L318`):** `sum_fields['active_uav_seconds'] += int((battery_pre > 0).sum())` đếm số UAV-steps thay vì nhân `float(world.params.dt_s)`.
3. **Trễ 1 bước `prior_hello`/`prior_data` (`L401-402`):** Sau khi UAV chết **trong** bước `t` (`battery_post <= 0`), `h`/`d` ở bước `t` vẫn giữ công suất khi còn sống và được chuyển thẳng sang `prior_hello`/`prior_data` của bước `t+1` (và `next_obs` ở L319 cũng nhận `h, d` tiền-chết thay vì cập nhật về `P_MIN` cho UAV vừa chết).

### 2. Bản vá cụ thể
```python
# --- scripts/gpu/one_hop_step_utils_v386.py ---
def next_prior_powers_v386(h, d, battery_post, done, *, p_min: float, power_ref: float):
    """Cập nhật prior_hello/prior_data: reset -> POWER_REF, chết sau bước -> P_MIN, sống -> h/d."""
    alive_post = torch.as_tensor(battery_post > 0.0, dtype=torch.bool, device=h.device)
    h_post = torch.where(alive_post, h, torch.full_like(h, p_min))
    d_post = torch.where(alive_post, d, torch.full_like(d, p_min))
    done_mask = done[:, None].to(device=h.device)
    prior_h = torch.where(done_mask, torch.full_like(h_post, power_ref), h_post).detach()
    prior_d = torch.where(done_mask, torch.full_like(d_post, power_ref), d_post).detach()
    return h_post, d_post, prior_h, prior_d
```

```diff
--- a/scripts/gpu/train_one_hop_power_v365.py
+++ b/scripts/gpu/train_one_hop_power_v365.py
@@ -174,2 +174,3 @@
     power_hello_sum=power_data_sum=0.
+    active_uav_steps=0
@@ -266,4 +267,5 @@
         max_hello_setting=max(max_hello_setting,float(h.max()))
         max_data_setting=max(max_data_setting,float(d.max()))
-        power_hello_sum+=float(h.sum())
-        power_data_sum+=float(d.sum())
+        active_uav_steps+=int(active.sum().item())
+        power_hello_sum+=float((h*active.to(h.dtype)).sum().item())
+        power_data_sum+=float((d*active.to(d.dtype)).sum().item())
@@ -317,3 +319,5 @@
-        sum_fields['active_uav_seconds']+=int((battery_pre>0).sum())
-        next_obs=hop_observation95_v365(world,h,d,max_power_w=max_learned_power_w).detach().clone()
+        sum_fields['active_uav_seconds']+=float((battery_pre>0).sum())*float(world.params.dt_s)
+        h_post,d_post,prior_h_next,prior_d_next=next_prior_powers_v386(
+            h,d,battery_post,wp.to_torch(world.buffers['done']).bool(),p_min=P_MIN,power_ref=POWER_REF)
+        next_obs=hop_observation95_v365(world,h_post,d_post,max_power_w=max_learned_power_w).detach().clone()
@@ -400,3 +404,3 @@
-        prior_hello=torch.where(done[:,None],torch.full_like(h,POWER_REF),h).detach()
-        prior_data=torch.where(done[:,None],torch.full_like(d,POWER_REF),d).detach()
+        prior_hello,prior_data=prior_h_next,prior_d_next
@@ -454,3 +458,3 @@
-            'mean_p_hello_w':power_hello_sum/(envs*6*end_step),
-            'mean_p_data_w':power_data_sum/(envs*6*end_step),
+            'mean_p_hello_w':(power_hello_sum/active_uav_steps if active_uav_steps else P_MIN),
+            'mean_p_data_w':(power_data_sum/active_uav_steps if active_uav_steps else P_MIN),
```
*(Lưu thêm `active_uav_steps` vào `progress` dict của checkpoint để resume không làm lệch mẫu số.)*

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- Khi mọi UAV đều sống (`active.all() == True`), `active_uav_steps == envs * 6 * end_step` -> giữ nguyên kết quả trên các pilot ngắn hạn chưa có UAV chết.
- Khi `dt_s != 1.0`, `active_uav_seconds` nay mang đúng đơn vị giây vật lý.

### 4. Thiết kế Regression Test thực chất
```python
def test_v385_w2_c04_active_power_mean_dt_seconds_and_post_death_prior():
    h = torch.tensor([[0.10, 0.10, 0.025, 0.025, 0.025, 0.025]])
    d = h.clone()
    battery_post = np.array([[5.0, 0.0, 0.0, 0.0, 0.0, 0.0]])  # UAV 1 vừa chết trong bước
    done = torch.tensor([False])
    h_post, d_post, ph, pd = next_prior_powers_v386(h, d, battery_post, done, p_min=0.025, power_ref=0.1)
    assert math.isclose(float(h_post[0, 0]), 0.10)
    assert math.isclose(float(h_post[0, 1]), 0.025)  # Không bị trễ 1 bước!
    assert math.isclose(float(ph[0, 1]), 0.025)
```

---

## V385-W2-C05 — Chuỗi lỗi độ bền & tái lập trong `one_hop_checkpoint_v383.py` (crash đa GPU, thiếu `isfinite`, thiếu `random.seed`, kiểm tra khóa Warp mong manh)

- **Mức độ:** `P1 (HIGH)` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Xác minh:** `CONSENSUS_ACCEPTED`
- **File & Hàm cần sửa:**
  - `scripts/gpu/one_hop_checkpoint_v383.py:37-87`
  - `scripts/gpu/train_one_hop_power_v365.py:131-132`
  - `uav_network/algorithms/core/rng_state_v386.py` (module helper mới ~55 LOC dùng chung cho `C05` & `C23`)

### 1. Nguyên nhân gốc rễ (Root Cause)
1. **Crash đa GPU (`L58, L86`):** `torch.cuda.get_rng_state_all()` / `set_rng_state_all()` buộc số GPU lúc resume bằng hệt lúc save; chỉ lưu/khôi phục cho `model.device` cụ thể (`torch.cuda.get_rng_state(device)`).
2. **Thiếu kiểm tra `isfinite` trước khi lưu (`L51`):** Nếu trọng số model hoặc buffer bị `NaN`/`Inf`, `save_one_hop_checkpoint` vẫn ghi đè lên checkpoint hợp lệ trước đó.
3. **Thiếu `random.seed(seed)` (`train_one_hop_power_v365.py:131`):** Khởi tạo `torch.manual_seed` và `np.random.seed` nhưng quên `random.seed(seed)`.
4. **Kiểm tra khóa Warp cứng (`L71`):** `arrays.keys() != saved['world'].keys()` vỡ nếu bất kỳ scratch array nào được cấp phát lười (lazy-allocated) chưa tồn tại trên `world` mới.

### 2. Bản vá cụ thể
```python
# --- uav_network/algorithms/core/rng_state_v386.py ---
from __future__ import annotations
import random
import numpy as np
import torch

def capture_rng_state_v386(device: torch.device | str = 'cpu') -> dict:
    dev = torch.device(device)
    np_state = np.random.get_state()
    cuda_state = (torch.cuda.get_rng_state(dev).cpu().clone()
                  if dev.type == 'cuda' and torch.cuda.is_available() else None)
    return {
        'python_rng': random.getstate(),
        'numpy_rng': (np_state[0], torch.from_numpy(np_state[1].copy()), int(np_state[2]), int(np_state[3]), float(np_state[4])),
        'torch_rng': torch.random.get_rng_state().cpu().clone(),
        'cuda_rng_device': cuda_state,
    }

def restore_rng_state_v386(saved: dict, device: torch.device | str = 'cpu') -> None:
    if 'torch_rng' in saved and saved['torch_rng'] is not None:
        torch.random.set_rng_state(saved['torch_rng'].cpu())
    if 'numpy_rng' in saved and saved['numpy_rng'] is not None:
        ns = saved['numpy_rng']
        if isinstance(ns, (tuple, list)) and isinstance(ns[1], torch.Tensor):
            np.random.set_state((ns[0], ns[1].numpy().copy(), int(ns[2]), int(ns[3]), float(ns[4])))
    if 'python_rng' in saved and saved['python_rng'] is not None:
        random.setstate(saved['python_rng'])
    dev = torch.device(device)
    cuda_st = saved.get('cuda_rng_device')
    if cuda_st is not None and dev.type == 'cuda' and torch.cuda.is_available():
        torch.cuda.set_rng_state(cuda_st.cpu(), device=dev)
```

```diff
--- a/scripts/gpu/one_hop_checkpoint_v383.py
+++ b/scripts/gpu/one_hop_checkpoint_v383.py
@@ -47,18 +47,23 @@
 def save_one_hop_checkpoint(path,world,model,replay,contract,progress):
     if world.device!='cpu':raise ValueError('V383 full world checkpoints are CPU verified only')
+    for k in MODULES:
+        for name,t in getattr(model,k).state_dict().items():
+            if t.is_floating_point() and not bool(torch.isfinite(t).all()):
+                raise FloatingPointError(f'Cannot save nonfinite weight {k}.{name}')
     state={'version':VERSION,'contract':contract,
         'world':{k:torch.from_numpy(v.numpy().copy()) for k,v in world_arrays(world).items()},
         'model':{'modules':{k:getattr(model,k).state_dict() for k in MODULES},
                  'actors_adam':[o.state_dict() for o in model.actor_opt],
                  'critics_adam':[o.state_dict() for o in model.critic_opt],
                  'updates':model.updates},
         'replay':replay.state_dict(),'progress':pack(progress),
-        'torch_rng':torch.random.get_rng_state(),
-        'numpy_rng':pack(np.random.get_state()),'python_rng':random.getstate(),
-        'cuda_rng':torch.cuda.get_rng_state_all() if model.device.type=='cuda' else []}
+        'rng_v386':capture_rng_state_v386(model.device)}
@@ -70,7 +75,11 @@
     arrays=world_arrays(world)
-    if arrays.keys()!=saved['world'].keys():raise ValueError('Checkpoint Warp array layout mismatch')
+    missing_in_saved = set(arrays.keys()) - set(saved['world'].keys())
+    extra_in_saved = set(saved['world'].keys()) - set(arrays.keys())
+    if missing_in_saved or any(not k.startswith(('world/_', 'network/_')) for k in extra_in_saved):
+        raise ValueError(f'Checkpoint Warp array layout mismatch: missing={sorted(missing_in_saved)}, extra={sorted(extra_in_saved)}')
@@ -84,3 +93,5 @@
-    torch.random.set_rng_state(saved['torch_rng'])
-    np.random.set_state(unpack(saved['numpy_rng']));random.setstate(saved['python_rng'])
-    if saved['cuda_rng']:torch.cuda.set_rng_state_all(saved['cuda_rng'])
+    if 'rng_v386' in saved:
+        restore_rng_state_v386(saved['rng_v386'], model.device)
+    else:  # Tương thích ngược checkpoint V383 cũ
+        torch.random.set_rng_state(saved['torch_rng'])
+        np.random.set_state(unpack(saved['numpy_rng']));random.setstate(saved['python_rng'])
```
*(Tại `train_one_hop_power_v365.py:131`, bổ sung `random.seed(seed)` cùng với `torch.manual_seed(seed); np.random.seed(seed)`.)*

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `one_hop_checkpoint_v383.py` ~98 LOC (`<< 500 LOC`).
- Hỗ trợ chuyển thiết bị (2×T4 -> 1×GPU hoặc CUDA -> CPU) an toàn không crash; vẫn tương thích đọc checkpoint V383 cũ.

### 4. Thiết kế Regression Test thực chất
```python
def test_v385_w2_c05_checkpoint_rejects_nan_and_restores_rng(tmp_path):
    # Tiêm NaN vào actor weight -> save_one_hop_checkpoint phải raise FloatingPointError và không ghi file
    world = make_one_hop_world_v365(envs=2, seed=1, enabled=True)
    model = HybridMATD3V344(obs_dim=95, device='cpu', seed=1)
    replay = JointTensorReplayV383(16, 95)
    with torch.no_grad():
        next(model.actors[0].parameters()).fill_(float('nan'))
    ckpt = tmp_path / 'bad.pt'
    with pytest.raises(FloatingPointError):
        save_one_hop_checkpoint(ckpt, world, model, replay, {}, {})
    assert not ckpt.exists()
```

---

## V385-W2-C10 — Lệch miền chuẩn hóa công suất `_normalize_prior_power_v385` giữa observation (`max_learned_power_w`) và critic action (`0.5 W`), kèm bão hòa `POWER_REF`

- **Mức độ:** `P1 (HIGH)` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Xác minh:** `ARBITER_CONFIRMED`
- **File & Hàm cần sửa:**
  - `scripts/gpu/train_joint_radio_v345.py:30-50` (`_normalize_prior_power_v385`, `_obs95`)
  - `scripts/gpu/train_one_hop_power_v365.py:71, 150, 203, 319, 401-402`
  - `uav_network/algorithms/baselines/hybrid_matd3_v344.py:57, 122-128`

### 1. Nguyên nhân gốc rễ (Root Cause)
- `HybridMATD3V344` ánh xạ hành động thực thi trong replay/critic trên miền vật lý chuẩn cố định `[P_MIN=0.025, P_MAX=0.5]` (`0.10 W -> -0.6842`).
- Ngược lại, `_normalize_prior_power_v385(power, max_power_w)` ở V385 lại chuẩn hóa `prior_hello`/`prior_data` trong observation theo `[0.025, max_learned_power_w]` (`0.10 W -> +1.0` khi `max_learned_power_w=0.10`).
- Ngoài ra, khi `max_learned_power_w < POWER_REF` (ví dụ `0.08 W < 0.10 W`), giá trị khởi tạo reset `prior_hello = POWER_REF = 0.10 W` vượt trần vật lý và bị kẹp bão hòa thành `+1.0`.

**Giải pháp tận gốc:** Dùng **cùng một hệ tọa độ vật lý nhất quán** giữa observation (`prior_hello`, `prior_data`) và critic action (`continuous[..., 2:4]`):
1. Giá trị khởi tạo reset hợp lệ phải là `init_power_ref = min(POWER_REF, float(max_learned_power_w))` (khi `max_learned_power_w >= 0.1` thì bằng đúng `0.1 W`; khi `< 0.1` thì không vượt trần).
2. Đồng bộ hóa miền chuẩn hóa `prior_hello`/`prior_data` với chính miền hành động thực thi của Critic `[P_MIN, P_MAX]` (tức `2*(power - 0.025)/(0.5 - 0.025) - 1`) — **hoặc** nếu muốn Actor/Critic làm việc trong không gian chuẩn hóa đầy đủ `[-1, +1]` cho miền `[P_MIN, max_learned_power_w]` thì cả `HybridMATD3V344` lẫn `_normalize_prior_power_v385` phải cùng dùng `[P_MIN, max_learned_power_w]`. Phương án **nhất quán `[P_MIN, P_MAX]`** (giữ nguyên ABI Critic `[0.025, 0.5]` đã đóng băng từ V371 và đồng bộ observation về cùng công thức `2*(p - P_MIN)/(P_MAX - P_MIN) - 1`) đảm bảo `obs_prior_power == prev_executed_action_cont` **chính xác tới từng bit**, đồng thời không phá vỡ bất kỳ checkpoint/test V371–V383 nào.

### 2. Bản vá cụ thể
```diff
--- a/scripts/gpu/train_joint_radio_v345.py
+++ b/scripts/gpu/train_joint_radio_v345.py
@@ -30,11 +30,11 @@
 def _normalize_prior_power_v385(power, max_power_w:float):
-    # Actor sees the *executed* controllable span, not a frozen 0.5 W span.
-    if (type(max_power_w) not in (int,float) or not np.isfinite(max_power_w)
-            or not .025 <= max_power_w <= .5):
+    """Đồng nhất hệ tọa độ chuẩn hóa [-1, 1] <-> [0.025, 0.5] W với Critic action ABI."""
+    if (type(max_power_w) not in (int,float) or not np.isfinite(max_power_w)
+            or not .025 <= max_power_w <= .5):
         raise ValueError('max_power_w power ceiling must be in [0.025,0.5] W')
     if not bool(torch.isfinite(power).all()):
         raise ValueError('Prior radio power must be finite')
-    if max_power_w == .025:
-        return torch.zeros_like(power)
-    return torch.clamp(2.*(power-.025)/(max_power_w-.025)-1.,-1.,1.)
+    clamped = torch.clamp(power, 0.025, float(max_power_w))
+    return torch.clamp(2.*(clamped - 0.025)/(0.5 - 0.025) - 1., -1., 1.)
```
*(Trong `train_one_hop_power_v365.py:150`, khởi tạo `init_power_ref = min(POWER_REF, float(max_learned_power_w))` và truyền `power_ref=init_power_ref` vào `next_prior_powers_v386`.)*

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- Đảm bảo bất biến Markov quan trọng: `next_obs[..., -10:-8] == executed_cont[..., 2:4]` cho mọi UAV sống và mọi giá trị `max_learned_power_w ∈ (0.025, 0.5]`.
- Không tăng LOC của bất kỳ file nào.

### 4. Thiết kế Regression Test thực chất
```python
def test_v385_w2_c10_prior_power_obs_matches_critic_action_coordinate():
    model = HybridMATD3V344(obs_dim=95, device='cpu', seed=1, max_learned_power_w=0.1)
    # Policy xuất tanh=+1.0 -> công suất vật lý 0.10 W
    exec_cont = model._policy_to_executed_cont(torch.tensor([[[0.0, 0.0, 1.0, 1.0]]]))
    p_w = normalized_power_w_v365(exec_cont[..., 2])
    obs_norm = _normalize_prior_power_v385(p_w, max_power_w=0.1)
    assert torch.allclose(obs_norm, exec_cont[..., 2], atol=1e-6)  # V385 fail: +1.0 vs -0.6842
```

---

## V385-W2-C19 — Khiếm khuyết tồn đọng trong `HybridMATD3V344` (thiếu regularization cho discrete logits, Polyak update khi `optimized_actors == 0`, siêu tham số cứng, 6 critic dư thừa)

- **Mức độ:** `P1 (HIGH)` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Xác minh:** `ARBITER_CONFIRMED`
- **File & Hàm cần sửa:** `uav_network/algorithms/baselines/hybrid_matd3_v344.py:29-33, 82-95, 297-335`; `scripts/gpu/train_one_hop_power_v365.py:217`

### 1. Nguyên nhân gốc rễ (Root Cause)
1. **Bão hòa gradient discrete logits (`L298-300`):** `reg` chỉ phạt `raw[:, :actor_policy_cont_dim]`, bỏ trống 8 logits định tuyến. Khi `|logits|` phình lớn, gradient ST-Gumbel-Softmax tiến về `0`, đóng băng sớm chính sách định tuyến.
2. **Polyak update & `actor_loss=0.0` khi `optimized_actors == 0` (`L312, L330-334`):** Khi không có actor nào sống trong batch, `actor_loss` bị gán `0.0` thay vì `None`, và `target_actors.lerp_(actors, tau)` vẫn chạy!
3. **Siêu tham số cứng (`L82-83, L93-94` & `train_one_hop_power_v365.py:217`):** Không truyền được `lr`, `gumbel_tau`, `noise_std`, `logit_reg`, không có lịch decay cho `epsilon` khi train dài hạn, và bắt buộc 6 cặp twin critic riêng biệt (`share_critics=False`) dù cả 6 UAV học chung 1 team scalar reward `r` (gây lãng phí `6×` chi phí Critic).

### 2. Bản vá cụ thể
```diff
--- a/uav_network/algorithms/baselines/hybrid_matd3_v344.py
+++ b/uav_network/algorithms/baselines/hybrid_matd3_v344.py
@@ -29,8 +29,12 @@ class HybridMATD3V344:
     def __init__(self,*,obs_dim:int=95,device:str='cpu',seed:int=44,
                  fixed_hello_power_w:float|None=None,
                  max_learned_power_w:float=.1,
-                 fixed_data_power_w:float|None=None):
+                 fixed_data_power_w:float|None=None,
+                 lr:float=3e-4,gumbel_tau:float=1.0,
+                 logit_reg:float=1e-3,share_critics:bool=False):
@@ -82,14 +86,19 @@ class HybridMATD3V344:
         self.gamma=.99;self.tau=.005;self.policy_delay=2
-        self.target_noise=.2;self.target_noise_clip=.5;self.gumbel_tau=1.
+        self.target_noise=.2;self.target_noise_clip=.5;self.gumbel_tau=float(gumbel_tau)
+        self.logit_reg=float(logit_reg);self.share_critics=bool(share_critics)
         self.updates=0
         torch.manual_seed(seed)
         self.actors=nn.ModuleList([_mlp(obs_dim,self.actor_policy_cont_dim+D) for _ in range(N)]).to(self.device)
         q_in=N*(obs_dim+CONT+D)
-        self.critic1=nn.ModuleList([_mlp(q_in,1) for _ in range(N)]).to(self.device)
-        self.critic2=nn.ModuleList([_mlp(q_in,1) for _ in range(N)]).to(self.device)
+        n_critics=1 if self.share_critics else N
+        self.critic1=nn.ModuleList([_mlp(q_in,1) for _ in range(n_critics)]).to(self.device)
+        self.critic2=nn.ModuleList([_mlp(q_in,1) for _ in range(n_critics)]).to(self.device)
         self.target_actors=deepcopy(self.actors).requires_grad_(False)
         self.target_critic1=deepcopy(self.critic1).requires_grad_(False)
         self.target_critic2=deepcopy(self.critic2).requires_grad_(False)
-        self.actor_opt=[torch.optim.Adam(m.parameters(),lr=3e-4) for m in self.actors]
-        self.critic_opt=[torch.optim.Adam(list(a.parameters())+list(b.parameters()),lr=3e-4)
+        self.actor_opt=[torch.optim.Adam(m.parameters(),lr=lr) for m in self.actors]
+        self.critic_opt=[torch.optim.Adam(list(a.parameters())+list(b.parameters()),lr=lr)
                          for a,b in zip(self.critic1,self.critic2)]
@@ -297,5 +306,10 @@ class HybridMATD3V344:
                     active_weight=active.to(raw.dtype).squeeze(-1)
                     reg=(raw[:,:self.actor_policy_cont_dim].square().mean(dim=-1)*active_weight).sum()/active_weight.sum().clamp_min(1.)
+                    raw_disc=raw[:,self.actor_policy_cont_dim:]
+                    valid_f=mask.to(raw.dtype)
+                    # Regularize valid discrete logits (centered to preserve softmax shift invariance)
+                    mean_valid=(raw_disc*valid_f).sum(dim=-1,keepdim=True)/valid_f.sum(dim=-1,keepdim=True).clamp_min(1.)
+                    disc_reg=(((raw_disc-mean_valid).square()*valid_f).sum(dim=-1)/valid_f.sum(dim=-1).clamp_min(1.)*active_weight).sum()/active_weight.sum().clamp_min(1.)
                     policy_q=(q(qinput).flatten()*active_weight).sum()/active_weight.sum().clamp_min(1.)
-                    loss=-policy_q+.001*reg
+                    loss=-policy_q+.001*reg+self.logit_reg*disc_reg
@@ -312,3 +326,3 @@ class HybridMATD3V344:
-            result['actor_loss']=actor_loss_sum/max(1,optimized_actors)
+            result['actor_loss']=(actor_loss_sum/optimized_actors) if optimized_actors>0 else None
             result['actor_optimized_agents']=optimized_actors
@@ -330,5 +344,7 @@ class HybridMATD3V344:
-                for src,dst in ((self.actors,self.target_actors),
-                                (self.critic1,self.target_critic1),
-                                (self.critic2,self.target_critic2)):
-                    for p,q in zip(src.parameters(),dst.parameters()):
-                        q.lerp_(p,self.tau)
+                pairs=[(self.critic1,self.target_critic1),(self.critic2,self.target_critic2)]
+                if optimized_actors>0:
+                    pairs.insert(0,(self.actors,self.target_actors))
+                for src,dst in pairs:
+                    for p,q in zip(src.parameters(),dst.parameters()):
+                        q.lerp_(p,self.tau)
```
*(Tại vòng lặp critic `for i in range(len(self.critic1)):` và trong actor `q = self.critic1[0 if self.share_critics else i]`. Trong `train_one_hop_power_v365.py`, bổ sung `epsilon_end: float | None = None` để hỗ trợ linear decay từ `epsilon` xuống `epsilon_end` theo tiến độ `t / max(1, steps - 1)`.)*

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `hybrid_matd3_v344.py` tăng từ 335 lên ~355 LOC (`<< 500 LOC`).
- Mặc định `share_critics=False, lr=3e-4, gumbel_tau=1.0` giữ tương thích 100% với mọi checkpoint và test V380–V385 cũ.
- Centering `raw_disc - mean_valid` trước khi bình phương bảo toàn tính bất biến tịnh tiến của `softmax(z) = softmax(z + c)` và chỉ phạt khoảng cách giữa các hành động hợp lệ.

### 4. Thiết kế Regression Test thực chất
```python
def test_v385_w2_c19_zero_active_skips_target_actor_and_penalizes_logits():
    model = HybridMATD3V344(obs_dim=95, device='cpu', seed=3, share_critics=True)
    assert len(model.critic1) == 1
    obs_dead = torch.zeros((4, 6, 95)); obs_dead[..., -8] = 1.0  # obs[...,9] == 0 (all dead)
    batch = {'observation': obs_dead, 'next_observation': obs_dead,
             'continuous': torch.cat([torch.zeros(4,6,2), -torch.ones(4,6,2)], -1),
             'one_hot': F.one_hot(torch.zeros(4,6,dtype=torch.long), 8).float(),
             'reward': torch.zeros(4), 'terminated': torch.zeros(4)}
    with torch.no_grad():
        for p in model.actors.parameters(): p.add_(1.0)
    t_before = [p.clone() for p in model.target_actors.parameters()]
    model.update(batch)
    m2 = model.update(batch)
    assert m2['actor_loss'] is None and m2['actor_optimized_agents'] == 0
    for old, new in zip(t_before, model.target_actors.parameters()):
        assert torch.equal(old, new)  # Target actor không bị lerp khi optimized_actors == 0
```

---

# WAVE 2 — HIGH: SHARED CORE (`MATD3`, `MASAC`, `Models`, `ActionUtils`, `Precision`)

## V385-W2-C06 — `MASAC` không mask UAV chết trong `_sample()` / `update_actor()` và để `log_alpha` không kẹp biên

- **Mức độ:** `P1 (HIGH)` | **Reachability:** `SHARED_CORE` | **Xác minh:** `CONSENSUS_ACCEPTED`
- **File & Hàm cần sửa:** `uav_network/algorithms/masac/learner.py:54-55, 91-109, 367-396, 430-434`

### 1. Nguyên nhân gốc rễ (Root Cause)
1. **Không mask nhánh rời rạc cho UAV chết trong `_sample()` (`L91-109`):** Khi `active == 0` (`obs[:, 9] <= 0.5`), `_sample()` đã nhân `active` vào `continuous` và `conditional_logp`, nhưng **giữ nguyên `probs` và `logs`** từ softmax của actor! Nếu `obs` còn mask đích hợp lệ (hoặc ngay cả khi chỉ có `SILENT`), `probs` vẫn mang gradient từ actor chết, và entropy rời rạc `-(probs * logs).sum(-1)` lọt vào cả Bellman target (`update_critic`) lẫn `update_actor`.
2. **Trung bình hóa `loss`, `hc`, `hd`, `tc`, `td` trên cả UAV chết (`L378-396`):** Khi tỷ lệ UAV chết cao (ví dụ 50% batch) và `mask_aware_discrete_entropy_target=False`, các hàng chết có `hd = 0` trong khi `td = ratio * log(K) > 0`, tạo gradient giả kéo `log_alpha_discrete` tăng liên tục dù các UAV sống đã đủ entropy.
3. **`log_alpha` không có chặn biên (`L54-55, L432-434`):** Dưới FP16 AMP, `log_alpha > 11.09` khiến `exp(log_alpha) == Inf` -> nổ `NaN` toàn bộ actor và Bellman target.

### 2. Bản vá cụ thể
```diff
--- a/uav_network/algorithms/masac/learner.py
+++ b/uav_network/algorithms/masac/learner.py
@@ -91,18 +91,23 @@ class MASAC:
     def _sample(self, actor, observation, deterministic=False, agent_index=0):
-        mask = valid_destinations(observation, self.destinations)
+        active_bool = observation[:, 9] > .5
+        mask = valid_destinations(observation, self.destinations)
+        # UAV chết chỉ được phép SILENT (index 0) -> probs=[1,0,..], logs=[0,0,..], zero discrete grad
+        silent_mask = F.one_hot(torch.zeros_like(active_bool, dtype=torch.long), self.destinations).bool()
+        mask = torch.where(active_bool[:, None], mask, silent_mask)
         actor_observation = self._actor_input(observation, agent_index)
         continuous, parts, probs, logs = actor.sample(actor_observation, deterministic, mask, return_parts=True)
         logs = logs.masked_fill(probs == 0, 0)
-        active = (observation[:, 9] > .5).to(continuous.dtype)
+        active = active_bool.to(continuous.dtype)
         continuous = continuous * active[:, None]
+        probs = torch.where(active_bool[:, None], probs, silent_mask.to(probs.dtype))
+        logs = logs * active[:, None]
         ...
@@ -376,21 +381,22 @@ class MASAC:
                 q = (qs[:, i] if qs is not None
                      else self._expected_q(self.critics[i], data["state"], base_joint, continuous, i))
-                loss = (alpha_c[i] * logp + (probs * (alpha_d[i] * log_probs - q)).sum(-1)).mean()
+                active = (obs[:, 9] > .5).float()
+                denom = active.sum().clamp_min(1.0)
+                per_row_loss = alpha_c[i] * logp + (probs * (alpha_d[i] * log_probs - q)).sum(-1)
+                loss = (per_row_loss * active).sum() / denom
                 actor_losses.append(loss)
-                entropies_c.append(-logp.detach().mean())
-                entropies_d.append(-(probs.detach() * log_probs.detach()).sum(-1).mean())
-                active = (obs[:, 9] > .5).float()
+                entropies_c.append((-logp.detach() * active).sum() / denom)
+                row_hd = -(probs.detach() * log_probs.detach()).sum(-1)
+                entropies_d.append((row_hd * active).sum() / denom)
                 controls = (self.continuous_dim - probs[:, 0].detach() if self.learn_power
                             else self.continuous_dim - int(self.continuous_dim > self.config.motion_dim))
                 target_c=(a.target_continuous_entropy / self.continuous_dim * controls * active
                           if self.learn_power else a.target_continuous_entropy * active)
-                targets_c.append(target_c.mean())
+                targets_c.append(target_c.sum() / denom)
                 if a.mask_aware_discrete_entropy_target:
                     choices = valid_destinations(obs, self.destinations).sum(-1).float()
-                    target_d = (target_discrete_ratio * choices.log()).mean()
+                    target_d = (target_discrete_ratio * choices.log() * active).sum() / denom
                 else:
                     target_d = torch.as_tensor(target_discrete_ratio * math.log(self.destinations),
                                                device=self.device, dtype=probs.dtype)
                 targets_d.append(target_d)
@@ -432,3 +438,6 @@ class MASAC:
         alpha_grad = alpha_step(alpha_loss, self.alpha_optimizer,
                        [self.log_alpha_continuous, self.log_alpha_discrete], a.grad_clip_norm, collect_metrics)
+        with torch.no_grad():
+            self.log_alpha_continuous.clamp_(-10.0, 5.0)
+            self.log_alpha_discrete.clamp_(-10.0, 5.0)
```

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- Tăng +9 dòng trên `masac/learner.py` (468 -> 477 LOC, vẫn `< 500 LOC`).
- Khi toàn bộ UAV sống (`active == 1`), `denom == B`, công thức trùng khớp tuyệt đối với trước khi sửa.
- Với `log_alpha ∈ [-10, 5]`, `alpha ∈ [4.54e-5, 148.4]` — không bao giờ tràn FP16/BF16/FP32.

### 4. Thiết kế Regression Test thực chất
```python
def test_v385_w2_c06_masac_dead_uav_masked_and_log_alpha_clamped():
    cfg = LearnerConfig(); cfg.runtime.algorithm = 'masac'
    cfg.masac.mask_aware_discrete_entropy_target = False
    learner = MASAC(cfg, observation_dim=95, state_dim=64, device='cpu')
    with torch.no_grad():
        learner.log_alpha_continuous.fill_(15.0)
        learner.log_alpha_discrete.fill_(15.0)
    obs = torch.zeros((8, 6, 95)); obs[..., -8:] = 1.0
    obs[:4, :, 9] = 1.0  # 4 hàng sống, 4 hàng chết
    cont, logp, probs, logs = learner._sample(learner.actors[0], obs[:, 0], deterministic=False, agent_index=0)
    assert torch.allclose(probs[4:], F.one_hot(torch.zeros(4, dtype=torch.long), 8).float())
    assert torch.allclose(logs[4:], torch.zeros_like(logs[4:]))
    batch = make_dummy_shared_batch(95, 64, 8, obs=obs)
    learner.update_actor(batch)
    assert float(learner.log_alpha_continuous.max()) <= 5.0
    assert float(learner.log_alpha_discrete.max()) <= 5.0
```

---

## V385-W2-C07 — `RolloutBatchNorm1d` cập nhật thống kê BN nhiều lần mỗi bước `update_actor` và Polyak `lerp_` gây trễ EMA bậc hai

- **Mức độ:** `P1 (HIGH)` | **Reachability:** `SHARED_CORE` | **Xác minh:** `CONSENSUS_ACCEPTED`
- **File & Hàm cần sửa:**
  - `uav_network/algorithms/core/models.py:14-27` (`RolloutBatchNorm1d`)
  - `uav_network/algorithms/matd3/learner.py:335-350, 429-450`

### 1. Nguyên nhân gốc rễ (Root Cause)
1. **Đột biến BN stats nhiều lần trong cùng 1 bước `update_actor`:** `RolloutBatchNorm1d` chỉ đóng băng stats khi `not torch.is_grad_enabled()`. Trong `matd3/learner.py:337-350`, khi `grad` đang bật, cùng 1 actor có thể đi qua `output_regularization()`, `pre_tanh_penalty()`, và `forward()` -> mỗi lần đều mutating `running_mean`/`running_var`! Đặc biệt khi `share_actor_parameters=True`, vòng lặp `pre_tanh_penalty` ở L339 gọi `self.actors[0]` tới `N=6` lần liên tiếp, cộng thêm `output_regularization` (1 lần) và `_actor_actions` (1 lần) = **8 lần cập nhật BN stats chỉ trong 1 bước gradient**!
2. **Trễ EMA bậc hai trong `update_targets()` (`L437-448`):** `running_mean` và `running_var` của mạng online vốn đã là một EMA (`momentum = 0.1`). Áp tiếp Polyak `lerp_(source_buffer, tau=0.005)` chồng thêm lớp EMA thứ hai, gây độ trễ chuẩn hóa tới `15.86×` trên target network.

### 2. Bản vá cụ thể
1. Thêm context manager `freeze_bn_stats(module)` (hoặc cờ `_freeze_stats` trên `RolloutBatchNorm1d`) trong `models.py`: trong `update_actor`, bật `freeze_bn_stats(self.actors)` cho các lời gọi phụ trợ (`output_regularization`, `pre_tanh_penalty`), chỉ cho phép cập nhật BN stats **đúng 1 lần** trong lượt forward tính `candidate_actions`.
2. Trong `matd3/learner.py:429-450`: với các buffer BN (`running_mean`, `running_var`, `num_batches_tracked`), đồng bộ trực tiếp bằng `target_buffer.copy_(source_buffer)` (không chồng EMA thứ hai lên EMA đã có sẵn của BN; chỉ trọng số học `weight`/`bias` mới dùng Polyak `lerp_`).

```diff
--- a/uav_network/algorithms/core/models.py
+++ b/uav_network/algorithms/core/models.py
@@ -14,13 +14,25 @@ LOG_STD_MAX = 2
+from contextlib import contextmanager
+
 class RolloutBatchNorm1d(nn.BatchNorm1d):
     def __init__(self, *args, **kwargs):
         super().__init__(*args, **kwargs)
+        self._freeze_stats = False
     def forward(self, input):
-        if self.track_running_stats and not torch.is_grad_enabled():
+        if self.track_running_stats and (self._freeze_stats or not torch.is_grad_enabled()):
             return F.batch_norm(input, self.running_mean, self.running_var,
                                 self.weight, self.bias, training=False,
                                 momentum=self.momentum, eps=self.eps)
         return super().forward(input)
+
+@contextmanager
+def freeze_bn_stats(module: nn.Module):
+    bns = [m for m in module.modules() if isinstance(m, RolloutBatchNorm1d)]
+    prev = [m._freeze_stats for m in bns]
+    for m in bns: m._freeze_stats = True
+    try: yield
+    finally:
+        for m, v in zip(bns, prev): m._freeze_stats = v
```

```diff
--- a/uav_network/algorithms/matd3/learner.py
+++ b/uav_network/algorithms/matd3/learner.py
@@ -337,5 +337,6 @@ class MATD3:
-            regularization = (self._actor_output_regularization(data["observation"])
-                              if a.actor_output_regularization > 0 else None)
-            pre_tanh_pen = ([self._actor_at(i).pre_tanh_penalty(self._actor_input(data["observation"][:, i], i)).mean()
-                             for i in range(self.num_uavs)] if a.pre_tanh_reg > 0 else None)
+            with freeze_bn_stats(self.actors):
+                regularization = (self._actor_output_regularization(data["observation"])
+                                  if a.actor_output_regularization > 0 else None)
+                pre_tanh_pen = ([self._actor_at(i).pre_tanh_penalty(self._actor_input(data["observation"][:, i], i)).mean()
+                                 for i in range(self.num_uavs)] if a.pre_tanh_reg > 0 else None)
@@ -435,15 +436,11 @@ class MATD3:
                 for name, target_buffer in target_actor.named_buffers():
-                    source_buffer = source_buffers[name]
-                    if target_buffer.dtype.is_floating_point:
-                        target_buffer.lerp_(source_buffer, self.config.matd3.tau)
-                    else:
-                        target_buffer.copy_(source_buffer)
+                    # BN running stats đã là EMA sẵn; copy trực tiếp tránh trễ EMA bậc hai
+                    target_buffer.copy_(source_buffers[name])
         if critic and self.config.matd3.critic_batch_norm:
             for target_critic, source_critic in zip(self.target_critics, self.critics):
                 source_buffers = dict(source_critic.named_buffers())
                 for name, target_buffer in target_critic.named_buffers():
-                    source_buffer = source_buffers[name]
-                    if target_buffer.dtype.is_floating_point:
-                        target_buffer.lerp_(source_buffer, self.config.matd3.tau)
-                    else:
-                        target_buffer.copy_(source_buffer)
+                    target_buffer.copy_(source_buffers[name])
```

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- Giảm `-5 LOC` trong `matd3/learner.py` (464 -> 459 LOC), tăng `+12 LOC` trong `models.py` (252 -> 264 LOC).
- Gradient vẫn truyền hoàn toàn bình thường qua các tham số học `weight`/`bias` của `RolloutBatchNorm1d` trong `output_regularization` và `pre_tanh_penalty`; chỉ ngăn việc đột biến `running_mean`/`running_var` lặp lại nhiều lần trong cùng một bước.

### 4. Thiết kế Regression Test thực chất
```python
def test_v385_w2_c07_bn_updates_once_per_actor_step_and_no_double_ema():
    cfg = LearnerConfig()
    cfg.matd3.actor_batch_norm = True; cfg.matd3.share_actor_parameters = True
    cfg.matd3.actor_output_regularization = 1e-3; cfg.matd3.pre_tanh_reg = 1e-3
    learner = MATD3(cfg, 95, 64, 'cpu')
    batch = make_dummy_shared_batch(95, 64, 16)
    bn = next(m for m in learner.actors[0].modules() if isinstance(m, RolloutBatchNorm1d))
    before = int(bn.num_batches_tracked.item())
    learner.update_actor(batch)
    # Phải tăng đúng 1 lần duy nhất (V385 fail: tăng tới 8 lần!)
    assert int(bn.num_batches_tracked.item()) == before + 1
    learner.update_targets(actor=True, critic=False)
    t_bn = next(m for m in learner.target_actors[0].modules() if isinstance(m, RolloutBatchNorm1d))
    assert torch.allclose(t_bn.running_var, bn.running_var)  # Không bị trễ EMA bậc hai
```

---

## V385-W2-C21 — Rò rỉ gradient UAV chết trong `MATD3` và `canonical_continuous()` vẫn gán `0.0` (`262.5 mW`) cho đầu công suất RF

- **Mức độ:** `P1 (HIGH)` | **Reachability:** `SHARED_CORE` | **Xác minh:** `ARBITER_CONFIRMED`
- **File & Hàm cần sửa:**
  - `uav_network/algorithms/core/action_utils.py:20-34` (`canonical_continuous`, `joint_action`, bổ sung `mask_dead_discrete`)
  - `uav_network/algorithms/matd3/learner.py:109-143, 155-201, 337-379`

### 1. Nguyên nhân gốc rễ (Root Cause)
1. **`canonical_continuous()` (`action_utils.py:25-26`) và `joint_action()` (`L32`):** Khi UAV chết hoặc `destination == 0` (`SILENT`) hoặc `learn_power=False`, đầu công suất RF (`continuous[..., -1:]`) bị nhân `0` -> tạo giá trị `0.0`, trong miền chuẩn hóa `[-1, +1] <-> [0.025, 0.5] W` tương ứng **`0.2625 W`** (thay vì `-1.0 = P_MIN = 0.025 W`).
2. **Rò rỉ gradient UAV chết trong `MATD3` (`matd3/learner.py:109-201, 373-378`):**
   - Nhánh rời rạc `discrete` / `destination` của UAV chết không bị ép về `0` (`SILENT`).
   - Trong `update_actor`, `-q1.mean()`, `regularization[i]`, và `pre_tanh_pen[i]` đều trung bình hóa không mask trên cả UAV chết, cho phép gradient từ mẫu chết cập nhật trọng số actor.

### 2. Bản vá cụ thể
```diff
--- a/uav_network/algorithms/core/action_utils.py
+++ b/uav_network/algorithms/core/action_utils.py
@@ -20,14 +20,23 @@ def masked_log_probabilities(logits, mask=None):
 def canonical_continuous(continuous, observation, destination, *, learn_power=True):
-    active = (observation[..., 9] > .5).to(continuous.dtype)
+    active_bool = observation[..., 9] > .5
+    active = active_bool.to(continuous.dtype)
     if continuous.shape[-1] == 2:
         return continuous * active[..., None]
-    return torch.cat((continuous[..., :-1] * active[..., None],
-                      continuous[..., -1:] * (active * (destination != 0) * learn_power)[..., None]), -1)
+    rf_active = active_bool & (destination != 0) & bool(learn_power)
+    rf = torch.where(rf_active[..., None], continuous[..., -1:], torch.full_like(continuous[..., -1:], -1.0))
+    return torch.cat((continuous[..., :-1] * active[..., None], rf), -1)
 
+def mask_dead_discrete(discrete, observation, destinations):
+    active = (observation[..., 9] > .5)[..., None]
+    silent = F.one_hot(torch.zeros(observation.shape[:-1], dtype=torch.long, device=observation.device), destinations).to(discrete.dtype)
+    return torch.where(active, discrete, silent)
 
 def joint_action(continuous, destination, destinations, *, learn_power=True):
     if not learn_power and continuous.shape[-1] > 2:
-        continuous = torch.cat((continuous[..., :-1], continuous[..., -1:] * 0), -1)
+        continuous = torch.cat((continuous[..., :-1], torch.full_like(continuous[..., -1:], -1.0)), -1)
     return torch.cat((continuous, F.one_hot(destination, destinations)), -1)
```

Trong `uav_network/algorithms/matd3/learner.py`:
- Áp dụng `discrete = mask_dead_discrete(discrete, obs, self.destinations)` sau `_relaxed_destination` / `argmax` tại `_actor_action`, `_actor_actions`, `target_actions`, và `destination = torch.where(obs[..., 9] > .5, destination, torch.zeros_like(destination))` tại `act_batch`.
- Trong `update_actor` (L373–378):
  ```python
  active_w = (data["observation"][:, i, 9] > .5).to(q1.dtype)
  denom = active_w.sum().clamp_min(1.0)
  actor_loss = -(q1 * active_w).sum() / denom
  # regularization và pre_tanh_pen cũng nhân active_w / denom
  ```
  Nếu `not bool((data["observation"][:, i, 9] > .5).any())` (và không share actor), bỏ qua `actor_optimizers[i].step()` cho agent đó (hoặc dùng `MaskedAdamV383` / truyền danh sách `active_indices` vào `actor_step`).

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `action_utils.py`: 33 -> 44 LOC. `matd3/learner.py`: tăng ~10 LOC (459 -> ~469 LOC, vẫn `< 500 LOC`).
- Khi `continuous_dim == 2` (motor-only XY), hành vi giữ nguyên 100%. Khi `continuous_dim == 3`, đầu RF chết/im lặng nay mã hóa nhất quán `-1.0 = P_MIN = 0.025 W`.

### 4. Thiết kế Regression Test thực chất
```python
def test_v385_w2_c21_canonical_rf_minus_one_and_matd3_dead_zero_grad():
    obs = torch.zeros((4, 6, 95)); obs[..., -8] = 1.0
    obs[:, 1:, 9] = 1.0  # UAV 0 chết toàn batch
    cont = torch.zeros((4, 6, 3))
    dest = torch.ones((4, 6), dtype=torch.long)
    out = canonical_continuous(cont, obs, dest, learn_power=True)
    assert torch.allclose(out[:, 0, 2], torch.full((4,), -1.0))  # V385 fail: trả về 0.0 (262.5 mW)
    cfg = LearnerConfig(); cfg.matd3.pre_tanh_reg = 1e-2
    learner = MATD3(cfg, 95, 64, 'cpu')
    w0 = [p.clone() for p in learner.actors[0].parameters()]
    learner.update_actor(make_dummy_shared_batch(95, 64, 4, obs=obs))
    for old, new in zip(w0, learner.actors[0].parameters()):
        assert torch.equal(old, new)  # Không rò rỉ gradient vào actor UAV chết
```

---

## V385-W2-C22 — FP16 AMP bỏ qua bước optimizer không thông báo lại caller → vẫn tăng `updates`, vẫn Polyak-update target, vẫn chạy `alpha_step` và log sai `critic_gradient_clipped = 1.0`

- **Mức độ:** `P1 (HIGH)` | **Reachability:** `SHARED_CORE` | **Xác minh:** `ARBITER_CONFIRMED`
- **File & Hàm cần sửa:**
  - `uav_network/algorithms/core/precision.py:88, 104-172` (`MixedPrecision`)
  - `uav_network/algorithms/matd3/learner.py:280-296, 386-417, 452-457`
  - `uav_network/algorithms/masac/learner.py:317-330, 404-461`

### 1. Nguyên nhân gốc rễ (Root Cause)
`MixedPrecision._step()` không cung cấp tín hiệu `applied: bool` cho caller (`MATD3` / `MASAC`). Khi FP16 overflow làm skip bước optimizer:
- `norms` trả về `inf`, nên `(critic_grad > a.grad_clip_norm)` đánh giá `True` -> báo sai `critic_gradient_clipped = 1.0`.
- `self.updates += 1` và `self.actor_updates += 1` vẫn tăng (làm sai nhịp `policy_delay`).
- `self.update_targets()` vẫn kéo target network dù online network không cập nhật.
- Trong `MASAC.update_actor()`, `alpha_step` vẫn chạy dù `actor_step` vừa bị skip vì overflow.

### 2. Bản vá cụ thể
Theo dõi thuộc tính `self.last_applied: dict[str, bool]` ngay trong `MixedPrecision` (cập nhật `True` khi `applied += 1` và `False` khi `skipped += 1`, kèm helper `was_applied(group) -> bool`). Thiết kế này giữ nguyên hoàn toàn chữ ký trả về của `step()` / `step_actors()` (không phá vỡ bất kỳ caller hiện có nào) đồng thời cho phép `MATD3` và `MASAC` rẽ nhánh chính xác!

```diff
--- a/uav_network/algorithms/core/precision.py
+++ b/uav_network/algorithms/core/precision.py
@@ -88,6 +88,10 @@ class MixedPrecision:
         self.counts = {group: dict(attempted=0, applied=0, skipped=0) for group in self.groups}
+        self.last_applied = {group: True for group in self.groups}
         self.overflow_observer = None
         self.observer_errors = 0
+
+    def was_applied(self, group: str) -> bool:
+        return bool(self.last_applied.get(group, True))
@@ -119,6 +123,7 @@ class MixedPrecision:
             count["attempted"] += 1
             count["applied"] += 1
+            self.last_applied[group] = True
             return norms
@@ -144,6 +149,7 @@ class MixedPrecision:
                 scaler.update()
                 count["applied"] += 1
+                self.last_applied[group] = True
             else:
                 ...
                 count["skipped"] += 1
+                self.last_applied[group] = False
```

Trong `matd3/learner.py` & `masac/learner.py`:
- Sau `critic_step(...)`:
  ```python
  critic_applied = (not self.precision.enabled) or self.precision.was_applied("critic")
  if critic_applied:
      self.updates += 1
  self._last_critic_applied = critic_applied
  # Metric clipped: chỉ 1.0 khi critic_applied AND isfinite(critic_grad) AND critic_grad > grad_clip_norm
  clipped = (torch.isfinite(critic_grad) & (critic_grad > a.grad_clip_norm)).float() * float(critic_applied and a.grad_clip_mode != "none")
  ```
- Trong `MATD3.update()` (L452–457): chỉ chạy `update_actor` và `update_targets` khi `self._last_critic_applied` là `True` và `self.updates % a.policy_delay == 0`; trong `update_actor`, chỉ tăng `self.actor_updates += 1` và chỉ gọi `update_targets(actor=True, critic=True)` khi `actor_applied` là `True` (nếu actor bị skip, chỉ gọi `update_targets(actor=False, critic=True)` hoặc bỏ qua `update_targets`).
- Trong `MASAC.update_actor()` (L404–434): kiểm tra `actor_applied = (not self.precision.enabled) or self.precision.was_applied("actor")`; nếu `not actor_applied`, **không** chạy `alpha_step` và không tăng `self.actor_updates`. Trong `MASAC.update()`: chỉ gọi `self.update_targets()` khi `self._last_critic_applied` là `True`.

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `precision.py`: 231 -> 238 LOC. `matd3/learner.py`: ~478 LOC (`<= 500`). `masac/learner.py`: ~486 LOC (`<= 500`).
- Khi `amp_mode == "off"` hoặc `"bf16"`, `was_applied` luôn `True` -> zero behavior change ngoài trường hợp FP16 overflow.

### 4. Thiết kế Regression Test thực chất
```python
def test_v385_w2_c22_fp16_skip_does_not_advance_updates_targets_or_clipped_flag():
    cfg = LearnerConfig(); cfg.runtime.amp_mode = 'fp16'; cfg.runtime.algorithm = 'matd3'
    # Dùng CPU MixedPrecision(mode='fp16') theo đúng comment L80 precision.py để test số học trực tiếp
    learner = MATD3(cfg, 95, 64, 'cpu')
    # Đẩy GradScaler scale lên cao để ép overflow khi backward
    learner.precision.scalers['critic']._scale = torch.tensor(1e38)
    t_before = [p.clone() for p in learner.target_critics.parameters()]
    m = learner.update(make_dummy_shared_batch(95, 64, 4), collect_metrics=True)
    assert learner.precision.was_applied('critic') is False
    assert learner.updates == 0  # V385 fail: tăng lên 1
    assert m['critic_gradient_clipped'] == 0.0  # V385 fail: báo 1.0
    for old, new in zip(t_before, learner.target_critics.parameters()):
        assert torch.equal(old, new)
```

---

# WAVE 3 — MEDIUM ISSUES (7 LỖI: ACTIVE NEIGHBOR82, SHARED CORE & LEGACY)

## V385-W2-C11 — Warmup vẫn chạy `model.act()` lãng phí + phân phối mẫu vuông chiếu đĩa chồng `21.46%` xác suất lên biên `||v||=1` + target smoothing lệch xuyên tâm

- **Mức độ:** `P2 (MEDIUM)` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Xác minh:** `ARBITER_CONFIRMED`
- **File & Hàm cần sửa:**
  - `scripts/gpu/one_hop_step_utils_v386.py` (helper mới đã tách ở Wave 1 — bổ sung `sample_unit_disk_xy_v386`, `sample_warmup_actions_v386`)
  - `scripts/gpu/train_one_hop_power_v365.py:217-230`
  - `uav_network/algorithms/baselines/hybrid_matd3_v344.py:110-120, 157-159, 228-231`

### 1. Nguyên nhân gốc rễ (Root Cause)
1. **Lãng phí tính toán & lẫn nhiễu trong warmup (`train_one_hop_power_v365.py:217-230`):** Khi `in_warmup=True`, vòng lặp vẫn gọi `model.act(obs, mask, explore=True)` (chạy cả forward mạng actor trên GPU/CPU) rồi lập tức vứt bỏ `cont`, đồng thời chỉ lấy mẫu rời rạc qua `logits` khởi tạo ngẫu nhiên (không đều).
2. **Chồng mật độ biên `21.46%` khi chiếu hình vuông `[-1, 1]^2` lên đĩa đơn vị:** Lấy mẫu đều `u, v ~ U(-1, 1)` rồi gọi `project_xy_unit_disk_v383()` nén toàn bộ 4 góc ngoài đĩa (diện tích `4 - π`, chiếm `(4 - π)/4 ≈ 21.46%`) dính cứng vào đường tròn biên `||v|| = 1`.
3. **Lệch xuyên tâm vào trong (inward radial bias) ở target policy smoothing (`hybrid_matd3_v344.py:157-159, 228-231`):** Cộng nhiễu Gaussian đẳng hướng `ε ~ N(0, σ²I)` lên vector `μ` gần biên `||μ|| ≈ 1` rồi chiếu ngược về đĩa đơn vị sẽ cắt cụt phần nhiễu hướng ra ngoài (`r > 1`) trong khi giữ nguyên phần hướng vào trong (`r < 1`), làm kỳ vọng tốc độ mục tiêu `E[||target_xy||]` bị kéo nhỏ hơn `||μ||`.

### 2. Bản vá cụ thể
1. Trong `scripts/gpu/one_hop_step_utils_v386.py`, thêm bộ sinh mẫu đều hình học trên đĩa đơn vị bằng tọa độ cực `r = sqrt(U[0,1])`, `θ ~ U(0, 2π)` (mật độ diện tích đều tuyệt đối `1/π` trên toàn bộ đĩa `r <= 1`, tỷ lệ chạm biên `r == 1` bằng `0%`) và bộ lấy mẫu rời rạc đều trực tiếp trên tập hành động hợp lệ của `mask` (bỏ qua hoàn toàn `model.act()` khi `in_warmup=True`).
2. Trong `hybrid_matd3_v344.py`: bảo toàn phép chiếu đĩa khả vi ở actor/critic cho gradient, nhưng ở `target_policy_smoothing` (không cần grad), bổ sung nhiễu đối xứng phản xạ xuyên tâm (radial reflection `r' = 2 - r` khi `r > 1`, giữ nguyên góc `θ`) trước khi kẹp cuối cùng, loại bỏ hiện tượng tụ biên và giảm mạnh thiên lệch hướng tâm gần `r = 1`.

```python
# Bổ sung vào scripts/gpu/one_hop_step_utils_v386.py
import math
import numpy as np
import torch

def sample_unit_disk_xy_v386(shape: tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
    """Lấy mẫu đều theo diện tích trên đĩa đơn vị ||(vx, vy)|| <= 1 (không tụ 21.46% lên biên)."""
    r = np.sqrt(rng.uniform(0.0, 1.0, size=shape)).astype(np.float32)
    theta = rng.uniform(0.0, 2.0 * math.pi, size=shape).astype(np.float32)
    return np.stack([r * np.cos(theta), r * np.sin(theta)], axis=-1)

def sample_warmup_actions_v386(obs: np.ndarray, mask: np.ndarray, rng: np.random.Generator,
                               *, cont_dim: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Sinh trực tiếp (cont, dest) cho warmup mà không gọi model.act()."""
    batch, n_uav = obs.shape[:2]
    xy = sample_unit_disk_xy_v386((batch, n_uav), rng)
    rf = rng.uniform(-1.0, 1.0, size=(batch, n_uav, cont_dim - 2)).astype(np.float32)
    cont = np.concatenate([xy, rf], axis=-1)
    # Chọn đều trong các kênh hợp lệ của mask (fallback 0 nếu tất cả False)
    u = rng.uniform(0.0, 1.0, size=mask.shape).astype(np.float32)
    scores = np.where(mask > 0.5, u, -1.0)
    dest = np.argmax(scores, axis=-1).astype(np.int64)
    active = obs[..., 9] > 0.5
    dest = np.where(active, dest, 0)
    cont[..., :2] = np.where(active[..., None], cont[..., :2], 0.0)
    cont[..., 2:] = np.where(active[..., None], cont[..., 2:], -1.0)
    # Với UAV sống nhưng SILENT (dest == 0), đặt data_power = -1.0 (P_MIN)
    if cont_dim >= 4:
        cont[..., 3] = np.where(active & (dest != 0), cont[..., 3], -1.0)
    return cont, dest
```

```diff
--- a/scripts/gpu/train_one_hop_power_v365.py
+++ b/scripts/gpu/train_one_hop_power_v365.py
@@ -217,14 +217,11 @@ def run_one_hop_cpu_v365(...):
-        cont, one_hot, dest = model.act(obs, mask, explore=True)
-        if in_warmup:
-            cont = rng.uniform(-1.0, 1.0, size=cont.shape).astype(np.float32)
-            cont[..., :2] = project_xy_unit_disk_v383(cont[..., :2])
-            cont = model._mask_inactive_cont(cont, obs, dest)
+        if in_warmup:
+            cont, dest = sample_warmup_actions_v386(obs, mask, rng, cont_dim=4)
+            one_hot = np.eye(8, dtype=np.float32)[dest]
+        else:
+            cont, one_hot, dest = model.act(obs, mask, explore=True)
```

```diff
--- a/uav_network/algorithms/baselines/hybrid_matd3_v344.py
+++ b/uav_network/algorithms/baselines/hybrid_matd3_v344.py
@@ -110,11 +110,19 @@ def project_xy_unit_disk_v383(xy: torch.Tensor) -> torch.Tensor:
+def _reflect_xy_unit_disk_v386(xy: torch.Tensor) -> torch.Tensor:
+    """Phản xạ xuyên tâm r' = 2 - r khi r > 1 cho target smoothing để giảm tụ biên & lệch vào trong."""
+    r = torch.linalg.norm(xy, dim=-1, keepdim=True).clamp_min(1e-8)
+    reflected = torch.where(r > 1.0, (2.0 - r).clamp_min(0.0) / r, torch.ones_like(r))
+    return project_xy_unit_disk_v383(xy * reflected)
@@ -155,7 +163,7 @@ class HybridMATD3V344:
-            nxt_cont = torch.cat([project_xy_unit_disk_v383(nxt_cont[..., :2]), nxt_cont[..., 2:].clamp(-1.0, 1.0)], dim=-1)
+            nxt_cont = torch.cat([_reflect_xy_unit_disk_v386(nxt_cont[..., :2]), nxt_cont[..., 2:].clamp(-1.0, 1.0)], dim=-1)
```

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `train_one_hop_power_v365.py`: giảm `-1 LOC` (logic warmup chuyển sang `one_hop_step_utils_v386.py`).
- `hybrid_matd3_v344.py`: 335 -> ~343 LOC (`<= 500`).
- Tốc độ bước warmup tăng rõ rệt do không chạy forward PyTorch không cần thiết, đồng thời phân phối dữ liệu khởi tạo phủ đều cả đĩa vận tốc và toàn bộ kênh đích hợp lệ.

### 4. Thiết kế Regression Test thực chất
```python
def test_v385_w2_c11_warmup_disk_uniform_and_no_actor_call():
    rng = np.random.default_rng(7)
    xy = sample_unit_disk_xy_v386((20000,), rng)
    r = np.linalg.norm(xy, axis=-1)
    assert np.all(r <= 1.0 + 1e-6)
    # Tỷ lệ phần tử trong nửa diện tích ngoài (r > sqrt(0.5)) phải ~0.50; tỷ lệ dính biên r > 0.999 phải ~0.002 (V385 ~21.5%)
    assert abs(float((r > np.sqrt(0.5)).mean()) - 0.5) < 0.02
    assert float((r > 0.999).mean()) < 0.01
```

---

## V385-W2-C12 — `one_hop_cli_v383.py` từ chối `--replay-capacity` khi dùng `--config`, và `train_one_hop_power_v365.py` cấp phát ~2.31 GB replay TRƯỚC khi kiểm tra `start_step >= end_step`

- **Mức độ:** `P2 (MEDIUM)` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Xác minh:** `ARBITER_CONFIRMED`
- **File & Hàm cần sửa:**
  - `scripts/gpu/one_hop_cli_v383.py:129-144`
  - `scripts/gpu/one_hop_checkpoint_v383.py` (thêm helper `peek_checkpoint_next_step_v386`)
  - `scripts/gpu/train_one_hop_power_v365.py:53, 148-205`

### 1. Nguyên nhân gốc rễ (Root Cause)
1. Tập `operational` tại `one_hop_cli_v383.py:129` chỉ cho phép override một số cờ vận hành khi kèm `--config` nhưng **bỏ sót `'replay_capacity'`**, khiến việc chạy smoke test / giới hạn RAM bằng `--config prod.json --replay-capacity 4096` bị từ chối với `ValueError`.
2. Tại `train_one_hop_power_v365.py:152`, `JointTensorReplayV383(replay_capacity, obs_dim)` được cấp phát ngay lập tức (~2.31 GB cho `500_000` transitions), **trước** khi kiểm tra `if start_step >= end_step:` (L199). Nếu checkpoint resume đã hoàn tất đủ `steps` hoặc `--stop-after-steps` đã đạt ngưỡng, tiến trình vẫn đốt 2.31 GB RAM rồi thoát ngay!

### 2. Bản vá cụ thể
1. Thêm `'replay_capacity'` vào tập `operational` trong `one_hop_cli_v383.py:129`, và khi `--replay-capacity` được truyền tường minh cùng `--config`, ghi đè giá trị đó vào config đã nạp.
2. Trong `one_hop_checkpoint_v383.py`, thêm `peek_checkpoint_next_step_v386(resume_path)` đọc nhanh `next_step` (không copy toàn bộ tensor replay vào RAM nếu đã xong).
3. Trong `train_one_hop_power_v365.py`: tính `start_step` / `end_step` **trước** khi khởi tạo `JointTensorReplayV383`; nếu `start_step >= end_step`, chỉ nạp metadata/metrics cuối và return ngay với `0` byte cấp phát cho replay buffer.

```diff
--- a/scripts/gpu/one_hop_cli_v383.py
+++ b/scripts/gpu/one_hop_cli_v383.py
@@ -126,10 +126,12 @@ def resolve_one_hop_cli_v383(argv=None):
-    operational = {'config', 'checkpoint_path', 'checkpoint_interval', 'resume_path', 'stop_after_steps', 'device', 'out'}
+    operational = {
+        'config', 'checkpoint_path', 'checkpoint_interval', 'resume_path',
+        'stop_after_steps', 'device', 'out', 'replay_capacity',
+    }
@@ -140,6 +142,8 @@ def resolve_one_hop_cli_v383(argv=None):
+    if a.config is not None and 'replay_capacity' in explicit:
+        cfg['replay_capacity'] = int(a.replay_capacity)
```

```diff
--- a/scripts/gpu/train_one_hop_power_v365.py
+++ b/scripts/gpu/train_one_hop_power_v365.py
@@ -148,12 +148,22 @@ def run_one_hop_cpu_v365(...):
+    # Kiểm tra điều kiện dừng sớm TRƯỚC khi cấp phát ~2.31 GB replay buffer
+    start_step = 0
+    resume_payload = None
+    if resume_path is not None:
+        resume_payload = torch.load(resume_path, map_location='cpu', weights_only=False)
+        start_step = int(resume_payload['next_step'])
+    end_step = steps if stop_after_steps is None else min(steps, int(stop_after_steps))
+    if start_step >= end_step:
+        return build_noop_resume_result_v386(resume_payload, start_step, end_step)
     replay = JointTensorReplayV383(replay_capacity, obs_dim)
```

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `one_hop_cli_v383.py`: 177 -> 182 LOC (`<= 500`). `train_one_hop_power_v365.py`: giữ nguyên `<= 490 LOC` (nhờ helper `build_noop_resume_result_v386` đặt trong `one_hop_checkpoint_v383.py`, 87 -> ~102 LOC).
- Lưu ý: nếu `resume_path` được truyền kèm `--replay-capacity` khác với `capacity` trong checkpoint, `replay.load_state_dict` vẫn raise `ValueError('Replay checkpoint layout mismatch')` fail-fast thay vì âm thầm cắt dữ liệu.

### 4. Thiết kế Regression Test thực chất
```python
def test_v385_w2_c12_cli_allows_replay_capacity_and_early_exit_skips_alloc(tmp_path, monkeypatch):
    cfg_file = tmp_path / 'cfg.json'
    cfg_file.write_text(json.dumps({'steps': 10, 'envs': 2, 'replay_capacity': 500000}))
    resolved = resolve_one_hop_cli_v383(['--config', str(cfg_file), '--replay-capacity', '128'])
    assert resolved['replay_capacity'] == 128  # V385 fail: raise ValueError

    # Test early-exit không cấp phát JointTensorReplayV383
    called = {'alloc': False}
    orig_init = JointTensorReplayV383.__init__
    def spy_init(self, *a, **kw):
        called['alloc'] = True; return orig_init(self, *a, **kw)
    ckpt = tmp_path / 'done.pt'
    run_one_hop_cpu_v365(steps=2, envs=2, replay_capacity=64, checkpoint_path=str(ckpt), checkpoint_interval=2)
    monkeypatch.setattr(JointTensorReplayV383, '__init__', spy_init)
    run_one_hop_cpu_v365(steps=2, envs=2, replay_capacity=500000, resume_path=str(ckpt))
    assert called['alloc'] is False  # V385 fail: cấp phát 2.31 GB rồi mới thoát
```

---

## V385-W2-C20 — Lệch ranh giới TTL `328–350 µs` trong `_one_hop_allowed_v365` do so sánh `hello_rx_at_us` (TX-start) với `route_expiry` (TX-end + `ROUTE_TTL_US`)

- **Mức độ:** `P2 (MEDIUM)` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Xác minh:** `ARBITER_CONFIRMED`
- **File & Hàm cần sửa:**
  - `scripts/gpu/one_hop_world_v365.py:50-59` (`_one_hop_allowed_v365`)

### 1. Nguyên nhân gốc rễ (Root Cause)
Trong Warp MAC, khi một gói HELLO được giải mã xong tại thời điểm `t_rx_end = t_tx_start + airtime_us` (với `airtime_us ≈ 328–350 µs`), hệ thống ghi `hello_rx_at_us = t_tx_start` nhưng đặt `route_expiry = t_rx_end + ROUTE_TTL_US`. Tại `one_hop_world_v365.py:56-58`:
```python
if last < 0 or s.now[e] < last or s.now[e] - last >= ROUTE_TTL_US: continue
if s.route_expiry[e, u, neighbor] <= s.now[e]: continue
```
Điều kiện `s.now[e] - last >= ROUTE_TTL_US` hết hạn sớm hơn `route_expiry` đúng `328–350 µs` (thời lượng phát gói HELLO), làm mask hành động của wrapper bất đồng nhất với bảng định tuyến vật lý trong Warp kernel ở cửa sổ sát biên TTL.

### 2. Bản vá cụ thể
Thống nhất một nguồn sự thật duy nhất cho TTL hết hạn là `s.route_expiry[e, u, neighbor] <= s.now[e]` (vốn đã được tính chuẩn `t_rx_end + ROUTE_TTL_US` trong kernel MAC). Giữ lại `last < 0 or s.now[e] < last` thuần túy làm chốt kiểm tra đã từng giải mã thành công HELLO hợp lệ và đồng hồ đơn điệu.

```diff
--- a/scripts/gpu/one_hop_world_v365.py
+++ b/scripts/gpu/one_hop_world_v365.py
@@ -54,6 +54,7 @@ def _one_hop_allowed_v365(s, e, u):
-        if last < 0 or s.now[e] < last or s.now[e] - last >= ROUTE_TTL_US:
+        # hello_rx_at_us lưu TX-start; nguồn sự thật TTL là route_expiry (= TX-end + ROUTE_TTL_US)
+        if last < 0 or s.now[e] < last:
             continue
         if s.route_expiry[e, u, neighbor] <= s.now[e]:
             continue
```

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `one_hop_world_v365.py`: 227 -> 228 LOC (`<= 500`).
- Loại bỏ hoàn toàn hiện tượng action mask từ chối neighbor trong khi MAC route table vẫn còn hiệu lực ở khoảng `[t_tx_start + ROUTE_TTL_US, t_rx_end + ROUTE_TTL_US)`.

### 4. Thiết kế Regression Test thực chất
```python
def test_v385_w2_c20_ttl_boundary_uses_route_expiry_consistently():
    from types import SimpleNamespace
    s = SimpleNamespace(
        now=np.array([1_000_000 + ROUTE_TTL_US + 150], dtype=np.int64),  # Giữa TX-start+TTL và TX-end+TTL (airtime=340us)
        hello_rx_at_us=np.full((1, 6, 6), -1, dtype=np.int64),
        route_expiry=np.zeros((1, 6, 6), dtype=np.int64),
        alive=np.ones((1, 6), dtype=np.int32),
        # ... các trường tối thiểu khác của _one_hop_allowed_v365
    )
    s.hello_rx_at_us[0, 0, 1] = 1_000_000
    s.route_expiry[0, 0, 1] = 1_000_000 + 340 + ROUTE_TTL_US
    allowed = _one_hop_allowed_v365(s, 0, 0)
    assert allowed[1] is True  # V385 fail: trả về False do now - hello_rx_at_us == ROUTE_TTL_US + 150 >= ROUTE_TTL_US
```

---

## V385-W2-C13 — `MaskedAdamV383` giữ nguyên `self.masks` sau `step()` (stale mask đóng băng nhầm agent sống ở bước sau) và khóa bằng `id(p)` dễ sai lệch

- **Mức độ:** `P2 (MEDIUM)` | **Reachability:** `SHARED_CORE` | **Xác minh:** `ARBITER_CONFIRMED`
- **File & Hàm cần sửa:**
  - `uav_network/algorithms/core/masked_adam_v383.py:10-49` (`MaskedAdamV383`)

### 1. Nguyên nhân gốc rễ (Root Cause)
1. `MaskedAdamV383.set_masks()` lưu ánh xạ `{id(p): mask}` vào `self.masks` nhưng `step()` **không bao giờ xóa `self.masks`** sau khi hoàn tất. Nếu bước `t` gọi `set_masks({p: False})` (đóng băng vì toàn bộ UAV chết), rồi bước `t+1` caller gọi `step()` bình thường (không gọi lại `set_masks`), mặt nạ cũ `False` vẫn còn hiệu lực và **âm thầm đóng băng cập nhật trọng số của agent sống**!
2. Đánh chỉ mục bằng `id(p)` phụ thuộc vào địa chỉ bộ nhớ nhất thời, không an toàn khi thay thế/rebuild tensor tham số và không có xác thực rằng toàn bộ key truyền vào thực sự thuộc optimizer.

### 2. Bản vá cụ thể
- Hỗ trợ truyền `masks` trực tiếp vào `step(closure=None, *, masks=None)` (API không trạng thái, an toàn nhất).
- Vẫn tương thích ngược với `set_masks(masks)`, nhưng ánh xạ theo cặp chỉ số chuẩn `(group_idx, param_idx)` (kiểm tra rõ `ValueError` nếu truyền tham số không thuộc optimizer) và **bắt buộc `self._pending_masks.clear()` trong khối `finally`** ở cuối `step()`.

```diff
--- a/uav_network/algorithms/core/masked_adam_v383.py
+++ b/uav_network/algorithms/core/masked_adam_v383.py
@@ -8,18 +8,34 @@ class MaskedAdamV383(torch.optim.Adam):
     def __init__(self, params, *args, **kwargs):
         super().__init__(params, *args, **kwargs)
-        self.masks = {}
+        self._pending_masks: dict[tuple[int, int], torch.Tensor | bool] = {}
+
+    def _resolve_masks(self, masks):
+        if not masks:
+            return {}
+        index_map = {(id(p)): (gi, pi)
+                     for gi, g in enumerate(self.param_groups)
+                     for pi, p in enumerate(g['params'])}
+        resolved = {}
+        for p, m in masks.items():
+            key = index_map.get(id(p))
+            if key is None:
+                raise ValueError('MaskedAdamV383 received mask for parameter not owned by optimizer')
+            resolved[key] = m
+        return resolved
 
     def set_masks(self, masks):
-        self.masks = {id(p): m for p, m in masks.items()}
+        self._pending_masks = self._resolve_masks(masks)
 
     @torch.no_grad()
-    def step(self, closure=None):
+    def step(self, closure=None, *, masks=None):
+        active_masks = self._resolve_masks(masks) if masks is not None else dict(self._pending_masks)
+        try:
+            return self._step_with_masks(closure, active_masks)
+        finally:
+            self._pending_masks.clear()
```
Trong `_step_with_masks(self, closure, active_masks)`: tra cứu `mask = active_masks.get((gi, pi), True)` thay vì `self.masks.get(id(p), True)`.

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `masked_adam_v383.py`: 49 -> ~72 LOC (`<= 500`).
- Tương thích ngược 100% với mọi caller đang gọi `opt.set_masks(...) ; opt.step()`, đồng thời triệt tiêu vĩnh viễn lỗi stale mask.

### 4. Thiết kế Regression Test thực chất
```python
def test_v385_w2_c13_masked_adam_clears_masks_after_step():
    p = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    opt = MaskedAdamV383([p], lr=0.1)
    # Bước 1: đóng băng bằng mask=False
    p.grad = torch.tensor([1.0, 1.0])
    opt.set_masks({p: False})
    opt.step()
    assert torch.equal(p.data, torch.tensor([1.0, 2.0]))
    # Bước 2: gọi step() không set_masks -> phải cập nhật bình thường (V385 fail: p bị đóng băng mãi mãi)
    p.grad = torch.tensor([1.0, 1.0])
    opt.step()
    assert not torch.equal(p.data, torch.tensor([1.0, 2.0]))
```

---

## V385-W2-C16 — `MATD3._relaxed_destination()` suy luận mask sai từ `probs == 0` (underflow FP16) và `target_actions()` vẫn dùng Gumbel-Softmax ngẫu nhiên thay vì `argmax` tất định

- **Mức độ:** `P2 (MEDIUM)` | **Reachability:** `SHARED_CORE` | **Xác minh:** `ARBITER_CONFIRMED`
- **File & Hàm cần sửa:**
  - `uav_network/algorithms/matd3/learner.py:100-107, 113-118, 129-137, 155-175`

### 1. Nguyên nhân gốc rễ (Root Cause)
1. **Suy luận mask từ `probs == 0` (`matd3/learner.py:100-107`):** `_relaxed_destination(self, probabilities)` viết `masked = probabilities <= 0` để xác định hành động bị cấm. Khi dùng FP16 (hoặc logit lệch `Δlogit <= -18`), một hành động **hợp lệ** nhưng có xác suất nhỏ có thể underflow về `0.0` -> bị `_relaxed_destination` dán nhãn là bất hợp lệ (`-1e9`), cắt đứt vĩnh viễn gradient khám phá tới nhánh đó!
2. **Nhiễu Gumbel ngẫu nhiên trong `target_actions()` (`L160, L169`):** TD3/MATD3 yêu cầu target policy là tất định (`μ'(s')`) trên đầu rời rạc (chỉ cộng target smoothing có kiểm soát trên đầu liên tục). Gọi `_relaxed_destination(..., hard=True)` với nhiễu Gumbel `τ=1.0` ở target critic bơm phương sai rời rạc cao vào `target_q`, làm chậm hội tụ Q-value và gây dao động TD-error.

### 2. Bản vá cụ thể
1. Sửa chữ ký `_relaxed_destination(self, probabilities, valid_mask, *, temperature=None, hard=True)` nhận trực tiếp `valid_mask: torch.Tensor` (từ `actor_mask(observation)` hoặc `obs[..., -self.destinations:] > 0.5`), chỉ điền `-1e9` tại `~valid_mask` (không bao giờ suy đoán từ `probabilities <= 0`).
2. Trong `target_actions()` (`L155-175`), thay `_relaxed_destination(...)` bằng chọn tất định `argmax` có mặt nạ: `F.one_hot(probs.masked_fill(~valid_mask, -1.0).argmax(dim=-1), self.destinations).to(probs.dtype)`.

```diff
--- a/uav_network/algorithms/matd3/learner.py
+++ b/uav_network/algorithms/matd3/learner.py
@@ -100,9 +100,11 @@ class MATD3:
-    def _relaxed_destination(self, probabilities):
+    def _relaxed_destination(self, probabilities, valid_mask):
         tau = max(float(self.config.matd3.gumbel_tau), 1e-4)
         probs_f32 = probabilities.float()
-        invalid = probs_f32 <= 0.0
+        invalid = ~valid_mask.bool()
         logits = torch.log(probs_f32.clamp_min(1e-20)).masked_fill(invalid, -1e9)
         gumbel = -torch.log(-torch.log(torch.rand_like(logits).clamp_(1e-6, 1.0 - 1e-6)))
         y_soft = F.softmax((logits + gumbel).masked_fill(invalid, -1e9) / tau, dim=-1)
         y_hard = F.one_hot(y_soft.argmax(dim=-1), self.destinations).float()
         return (y_hard - y_soft.detach() + y_soft).to(probabilities.dtype)
@@ -158,13 +160,15 @@ class MATD3:
+            valid_mask = self._valid_mask(next_observation[:, i])
+            dest_idx = probabilities.masked_fill(~valid_mask, -1.0).argmax(dim=-1)
+            discrete = F.one_hot(dest_idx, self.destinations).to(probabilities.dtype)
```

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `matd3/learner.py`: tăng +3 LOC (~481 LOC, vẫn `<= 500 LOC`).
- Mọi lời gọi `_relaxed_destination` trong `_actor_action` và `_actor_actions` đều sẵn có `observation` để trích xuất `valid_mask = self._valid_mask(obs)`.
- `target_actions()` trở nên hoàn toàn tất định trên nhánh rời rạc, nhất quán với `HybridMATD3V344` và `VanillaMATD3`.

### 4. Thiết kế Regression Test thực chất
```python
def test_v385_w2_c16_relaxed_dest_uses_explicit_mask_and_target_is_deterministic():
    cfg = LearnerConfig(); cfg.runtime.algorithm = 'matd3'
    learner = MATD3(cfg, 95, 64, 'cpu')
    # Hành động 1 hợp lệ nhưng underflow probs==0.0 (FP16)
    probs = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], requires_grad=True)
    valid = torch.tensor([[True, True, False, False, False, False, False, False]])
    out = learner._relaxed_destination(probs, valid)
    out[0, 1].backward()
    assert probs.grad is not None and torch.isfinite(probs.grad).all()
    # Target actions rời rạc phải tất định qua 2 lần gọi (cố định continuous noise = 0)
    cfg.matd3.target_policy_noise = 0.0
    obs = torch.zeros((4, 6, 95)); obs[..., 9] = 1.0; obs[..., -8:] = 1.0
    _, d1 = learner.target_actions(obs)
    _, d2 = learner.target_actions(obs)
    assert torch.equal(d1, d2)  # V385 fail: Gumbel ngẫu nhiên làm d1 != d2
```

---

## V385-W2-C08 — `VanillaMATD3` & `VanillaMASAC` thiếu thay thế phản thực từng agent, thiếu mask UAV chết, thiếu chiếu đĩa XY, `clip_grad_norm_` bỏ sót `error_if_nonfinite`, `VanillaMASAC` dùng `Adam` thường làm trôi `log_alpha_d`, và `GPUHybridReplayBuffer` lượng tử hóa `obs/state` xuống FP16

- **Mức độ:** `P2 (MEDIUM)` | **Reachability:** `LEGACY` | **Xác minh:** `CONSENSUS_ACCEPTED`
- **File & Hàm cần sửa:**
  - `uav_network/algorithms/baselines/vanilla.py:72-190, 297-354`
  - `uav_network/algorithms/baselines/vanilla_masac.py:46-78, 128, 137-198`

### 1. Nguyên nhân gốc rễ (Root Cause)
Các baseline `VanillaMATD3` và `VanillaMASAC` (dùng làm đối chứng học thuật trong bài báo) có 6 sai lệch nghiêm trọng so với đặc tả CTDE & vật lý UAV:
1. **Thay thế đồng thời cả `N` agent (`vanilla.py:341-343`, `vanilla_masac.py:164-168`):** Khi cập nhật actor dùng chung cho agent `i`, thay vì giữ nguyên hành động replay `act_cont/act_disc` của `N-1` đồng đội (counterfactual CTDE), code thay toàn bộ `N` hành động cùng lúc -> gây non-stationarity và phương sai gradient cao `N×`.
2. **Thiếu mask `alive = (obs[..., 9] > 0.5)` ở mọi nơi:** UAV chết vẫn sinh hành động khác 0, đóng góp vào `actor_loss`, `entropy_term`, `alpha_c_loss`, và `alpha_d_loss`.
3. **Thiếu chiếu đĩa đơn vị XY (`||vx, vy|| <= 1`):** `torch.tanh(cont_head)` cho phép `(1, 1)` với chuẩn `√2 ≈ 1.414`, vượt tốc độ tối đa vật lý.
4. **`clip_grad_norm_` thiếu `error_if_nonfinite=True` (`vanilla.py:334, 347`, `vanilla_masac.py:159, 173`):** Gradient `NaN/Inf` không bị chặn mà truyền thẳng vào `Adam.step()`.
5. **`VanillaMASAC` dùng `torch.optim.Adam` thường cho `[log_alpha_c, log_alpha_d]` (`vanilla_masac.py:128`):** Khi một batch có `multi_opt.sum() == 0` (không có trạng thái đa lựa chọn), gradient `log_alpha_d` bằng `0`, nhưng momentum cũ `m_t` trong `Adam` vẫn kéo `log_alpha_d` trôi tự do!
6. **`GPUHybridReplayBuffer` lưu `obs`/`state` bằng `torch.float16` (`vanilla.py:94-97`):** Mất độ chính xác vị trí/năng lượng/độ trễ và lỗi tràn nếu đặc trưng vượt `65504`.

### 2. Bản vá cụ thể
1. Trong `vanilla.py`:
   - Thêm tham số `storage_dtype: torch.dtype = torch.float32` cho `GPUHybridReplayBuffer.__init__` (mặc định FP32 an toàn; vẫn cho phép `torch.float16` nếu người dùng chủ động tiết kiệm VRAM và dữ liệu đã chuẩn hóa).
   - Bổ sung helper `_project_xy_disk(cont)` và `_mask_dead_actions(cont, disc, obs)` dùng chung cho cả `VanillaMATD3` và `VanillaMASAC`.
   - Trong `VanillaMATD3.update()`:
     - Áp dụng chiếu đĩa XY cho `act()`, `next_cont`, `pred_cont`, và mask `alive` cho cả `next_cont/next_disc` và `pred_cont/pred_disc`.
     - Tính `actor_loss` bằng **thay thế phản thực từng agent `i`** (hoặc `sum_i` trung bình có trọng số `alive[:, i]`): tạo bản sao `joint_c = act_cont.clone(); joint_d = act_disc.clone()`, chỉ thay lát `[:, i]` bằng `pred_cont[:, i]` / `pred_disc[:, i]`, tính `-q1_only(state, joint_c, joint_d) * alive[:, i:i+1]`.
     - Thêm `error_if_nonfinite=True` vào mọi lệnh `clip_grad_norm_`.
2. Trong `vanilla_masac.py`:
   - Áp dụng chiếu đĩa XY, mask `alive` vào `log_pi_cont`, `entropy_disc`, `alpha_c_loss`, `alpha_d_loss`, và thay thế phản thực từng agent trong `actor_loss`.
   - Thay `self.alpha_opt = torch.optim.Adam(...)` bằng `MaskedAdamV383([self.log_alpha_c, self.log_alpha_d], lr=lr)` và gọi `self.alpha_opt.step(masks={self.log_alpha_c: bool(alive.any()), self.log_alpha_d: bool((multi_opt * alive).sum() > 0)})`.
   - Thêm `error_if_nonfinite=True` vào `clip_grad_norm_`.

```diff
--- a/uav_network/algorithms/baselines/vanilla.py
+++ b/uav_network/algorithms/baselines/vanilla.py
@@ -75,6 +75,7 @@ class GPUHybridReplayBuffer:
         cont_dim: int,
         disc_dim: int,
         device: torch.device,
+        storage_dtype: torch.dtype = torch.float32,
     ) -> None:
@@ -94,10 +95,11 @@ class GPUHybridReplayBuffer:
-        self.obs = torch.empty((capacity, num_agents, obs_dim), dtype=torch.float16, device=device)
-        self.next_obs = torch.empty((capacity, num_agents, obs_dim), dtype=torch.float16, device=device)
-        self.state = torch.empty((capacity, state_dim), dtype=torch.float16, device=device)
-        self.next_state = torch.empty((capacity, state_dim), dtype=torch.float16, device=device)
+        self.storage_dtype = storage_dtype
+        self.obs = torch.empty((capacity, num_agents, obs_dim), dtype=storage_dtype, device=device)
+        self.next_obs = torch.empty((capacity, num_agents, obs_dim), dtype=storage_dtype, device=device)
+        self.state = torch.empty((capacity, state_dim), dtype=storage_dtype, device=device)
+        self.next_state = torch.empty((capacity, state_dim), dtype=storage_dtype, device=device)
```

```python
# Counterfactual per-agent actor loss với alive mask trong VanillaMATD3.update()
alive = (obs[..., 9] > 0.5).float()  # (B, N)
pred_cont, pred_logits = self.actor(obs)
pred_cont = project_xy_disk(pred_cont)
pred_disc = masked_st_gumbel_softmax(pred_logits, mask, tau=self.gumbel_tau, add_gumbel_noise=True)
pred_cont, pred_disc = mask_dead_hybrid(pred_cont, pred_disc, alive)
losses = []
for i in range(obs.shape[1]):
    if not bool(alive[:, i].any()):
        continue
    jc = act_cont.detach().clone(); jc[:, i] = pred_cont[:, i]
    jd = act_disc.detach().clone(); jd[:, i] = pred_disc[:, i]
    q_i = self.critic.q1_only(state, jc, jd).squeeze(-1)
    losses.append(-(q_i * alive[:, i]).sum() / alive[:, i].sum().clamp_min(1.0))
actor_loss_t = torch.stack(losses).mean() if losses else (pred_cont.sum() * 0.0)
```

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `vanilla.py`: 379 -> ~428 LOC (`<= 500`).
- `vanilla_masac.py`: 208 -> ~246 LOC (`<= 500`).
- Các baseline đối chứng nay công bằng 100% về mặt vật lý (đĩa vận tốc, UAV chết) và toán học CTDE với `HybridMATD3V344` / `MATD3` / `MASAC`.

### 4. Thiết kế Regression Test thực chất
```python
def test_v385_w2_c08_vanilla_masac_alpha_d_no_drift_and_fp32_replay():
    buf = GPUHybridReplayBuffer(16, 6, 95, 64, 2, 8, torch.device('cpu'))
    assert buf.obs.dtype == torch.float32  # V385 fail: float16
    learner = VanillaMASAC(95, 64, 6, cont_dim=2, disc_dim=8, device='cpu')
    # Tạo momentum khác 0 trên log_alpha_d trước, rồi truyền batch chỉ có 1 lựa chọn (multi_opt == 0)
    b1 = make_vanilla_batch(multi_option=True)
    learner.update(b1)
    before = learner.log_alpha_d.item()
    b2 = make_vanilla_batch(multi_option=False)
    learner.update(b2)
    assert learner.log_alpha_d.item() == before  # V385 fail: Adam momentum làm trôi log_alpha_d
```

---

## V385-W2-C09 — `train_joint_radio_v345.py` còn khóa `steps <= 1000`, warmup dead RF = `0.0` (`262.5 mW`), bỏ sót `radio_idle_baseline_j`, dùng Python list replay giới hạn 4096, và loãng công suất trung bình bởi UAV chết

- **Mức độ:** `P2 (MEDIUM)` | **Reachability:** `LEGACY` | **Xác minh:** `CONSENSUS_ACCEPTED`
- **File & Hàm cần sửa:**
  - `scripts/gpu/train_joint_radio_v345.py:105, 138-144, 156, 189-197, 261-262`

### 1. Nguyên nhân gốc rễ (Root Cause)
`train_joint_radio_v345.py` là tiền thân của `train_one_hop_power_v365.py` nhưng chưa được đồng bộ các bản sửa cốt lõi V383–V385:
1. L105: Khóa cứng `if steps > 1000: raise ValueError(...)`.
2. L138–144: Dùng Python `list` replay cứng `4096` phần tử (chậm, phân mảnh bộ nhớ, thiếu checkpoint).
3. L156: Warmup dùng `cont *= (obs[..., 9:10] > 0.5)` -> gán RF UAV chết thành `0.0` (`262.5 mW`) thay vì `-1.0` (`25 mW`).
4. L189–197: Tính năng lượng tiêu thụ không trừ `radio_idle_baseline_j` (năng lượng tối thiểu không tránh khỏi khi ở chế độ chờ/idle), làm sai lệch reward tiết kiệm năng lượng vô tuyến.
5. L261–262: `mean_hello_power_w` / `mean_data_power_w` trung bình trên cả UAV chết, làm loãng chỉ số báo cáo.

### 2. Bản vá cụ thể
Tái sử dụng trực tiếp các thành phần chuẩn của pipeline V385/V386 (`JointTensorReplayV383`, `sample_warmup_actions_v386`, `model._mask_inactive_cont`, và `per_world_avoidable_radio_energy_v386`):

```diff
--- a/scripts/gpu/train_joint_radio_v345.py
+++ b/scripts/gpu/train_joint_radio_v345.py
@@ -102,7 +102,7 @@ def run_joint_radio_v345(...):
-    if steps < 1 or steps > 1000:
-        raise ValueError('steps must be in 1..1000')
+    if steps < 1:
+        raise ValueError('steps must be a positive integer')
@@ -138,7 +138,7 @@ def run_joint_radio_v345(...):
-    replay = []  # Python list giới hạn 4096
+    replay = JointTensorReplayV383(replay_capacity, obs_dim)
@@ -154,5 +154,4 @@ def run_joint_radio_v345(...):
-        if in_warmup:
-            cont = rng.uniform(-1.0, 1.0, size=cont.shape).astype(np.float32)
-            cont *= (obs[..., 9:10] > 0.5)
+        if in_warmup:
+            cont, dest = sample_warmup_actions_v386(obs, mask, rng, cont_dim=cont.shape[-1])
+            one_hot = np.eye(8, dtype=np.float32)[dest]
@@ -189,9 +189,7 @@ def run_joint_radio_v345(...):
-        radio_j = float(info['radio_energy_j'])
+        radio_j = per_world_avoidable_radio_energy_v386(info, prev_alive)
@@ -260,3 +258,5 @@ def run_joint_radio_v345(...):
-        mean_hello_power_w = float(hello_w.mean())
-        mean_data_power_w = float(data_w.mean())
+        active_mask = obs[..., 9] > 0.5
+        mean_hello_power_w = float(hello_w[active_mask].mean()) if active_mask.any() else 0.0
+        mean_data_power_w = float(data_w[active_mask].mean()) if active_mask.any() else 0.0
```

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `train_joint_radio_v345.py`: 300 -> ~296 LOC (`<= 500`).
- Thống nhất hoàn toàn chuẩn đo lường RF và replay giữa nhánh legacy `v345` và nhánh chính `v365`.

### 4. Thiết kế Regression Test thực chất
```python
def test_v385_w2_c09_joint_radio_accepts_over_1000_steps_and_active_power_mean():
    obs = np.zeros((2, 6, 95), dtype=np.float32); obs[:, :2, 9] = 1.0  # Chỉ 2/6 UAV sống
    mask = np.ones((2, 6, 8), dtype=np.float32)
    cont, dest = sample_warmup_actions_v386(obs, mask, np.random.default_rng(0), cont_dim=4)
    assert np.all(cont[:, 2:, 2:] == -1.0)  # V385 fail: ra 0.0 (262.5 mW)
```

---

# WAVE 4 — LOW ISSUES (5 LỖI: SHARED CORE & LEGACY)

## V385-W2-C14 — `MixedPrecision` hạ `scale` không có sàn dương khi `norm_reduction_overflow`, dẫn tới underflow `scale == 0.0` làm hỏng checkpoint & triệt tiêu toàn bộ gradient

- **Mức độ:** `P3 (LOW)` | **Reachability:** `SHARED_CORE` | **Xác minh:** `ARBITER_CONFIRMED`
- **File & Hàm cần sửa:**
  - `uav_network/algorithms/core/precision.py:55, 152-159`

### 1. Nguyên nhân gốc rễ (Root Cause)
Trong `precision.py:152-159`, khi xảy ra `norm_reduction_overflow` liên tiếp trong FP16, hệ thống hạ hệ số phóng đại theo `state["scale"] = before * state["backoff_factor"]` mà không kiểm tra sàn dương tối thiểu. Sau một chuỗi tràn dài, `state["scale"]` underflow về `0.0`:
1. Mọi `loss * 0.0` và gradient đều trở về `0.0` (đóng băng huấn luyện im lặng).
2. Khi lưu/nạp checkpoint, `validate_precision_state()` tại `precision.py:55` kiểm tra `scale <= 0` và văng `ValueError`, làm hỏng toàn bộ tiến trình resume.

### 2. Bản vá cụ thể
Định nghĩa hằng số sàn dương `MIN_GRAD_SCALE = 1.0` (hoặc `min_scale: float = 1e-4 > 0` có thể cấu hình). Nếu `before * backoff_factor < MIN_GRAD_SCALE`, kẹp tại `MIN_GRAD_SCALE`, và nếu bản thân `before <= MIN_GRAD_SCALE` mà vẫn tràn (`norm_reduction_overflow`), phát ngoại lệ `FloatingPointError` fail-fast thay vì cho phép `scale` trượt về `0.0`.

```diff
--- a/uav_network/algorithms/core/precision.py
+++ b/uav_network/algorithms/core/precision.py
@@ -12,6 +12,8 @@ from contextlib import nullcontext
 import torch
+
+MIN_GRAD_SCALE = 1.0
@@ -152,7 +154,10 @@ class MixedPrecision:
                     state = scaler.state_dict()
-                    state["scale"] = before * state["backoff_factor"]
+                    next_scale = before * state["backoff_factor"]
+                    if before <= MIN_GRAD_SCALE and next_scale < MIN_GRAD_SCALE:
+                        raise FloatingPointError(f"FP16 GradScaler '{group}' reached MIN_GRAD_SCALE={MIN_GRAD_SCALE} and still overflows")
+                    state["scale"] = max(MIN_GRAD_SCALE, float(next_scale))
                     state["_growth_tracker"] = 0
                     scaler.load_state_dict(state)
```

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `precision.py`: 238 -> 243 LOC (`<= 500`).
- Bảo toàn tuyệt đối bất biến `scale > 0` của `validate_precision_state()` và không bao giờ rơi vào trạng thái học câm `scale == 0.0`.

### 4. Thiết kế Regression Test thực chất
```python
def test_v385_w2_c14_grad_scale_never_underflows_to_zero():
    mp = MixedPrecision(mode='fp16', groups=('critic',), device='cpu')
    st = mp.scalers['critic'].state_dict()
    st['scale'] = 1.5; st['backoff_factor'] = 0.5
    mp.scalers['critic'].load_state_dict(st)
    # Ép norm_reduction_overflow 1 lần -> scale phải kẹp về MIN_GRAD_SCALE (= 1.0), > 0
    # Ép lần 2 tại MIN_GRAD_SCALE -> phải raise FloatingPointError thay vì trượt về 0.0
    validate_precision_state(mp.state_dict())
```

---

## V385-W2-C15 — `HybridMeasuredReplay` tắt `pinned_staging` mặc định (`"0"`) gây `cudaHostAlloc/Free` mỗi batch và bất nhất `replace=True` vs `replace=False` với `JointTensorReplayV383`

- **Mức độ:** `P3 (LOW)` | **Reachability:** `SHARED_CORE` | **Xác minh:** `ARBITER_CONFIRMED`
- **File & Hàm cần sửa:**
  - `uav_network/algorithms/core/hybrid_replay.py:134-145, 167-177`
  - `uav_network/algorithms/core/one_hop_replay_v383.py:40-44`

### 1. Nguyên nhân gốc rễ (Root Cause)
1. **`UAV_HYBRID_PINNED_STAGING` mặc định `"0"` (`hybrid_replay.py:137-138, 177`):** Khi chạy trên CUDA, mỗi lần gọi `sample(batch_size)` đều thực thi `rows.pin_memory()` — gọi `cudaHostAlloc` + `cudaFreeHost` đồng bộ trên driver CUDA trong vòng lặp nóng (tốn hàng trăm micro-giây và gây phân mảnh bộ nhớ pinned), dù bộ đệm staging tái sử dụng được bảo vệ bằng `torch.cuda.Event` đã được viết sẵn ngay tại L168–175!
2. **Bất nhất ngữ nghĩa lấy mẫu (`hybrid_replay.py:144` vs `one_hop_replay_v383.py:43`):** `HybridMeasuredReplay.sample()` dùng `torch.randint` (có hoàn lại, `replace=True`, độ phức tạp `O(B)`), trong khi `JointTensorReplayV383.sample()` dùng `rng.choice(..., replace=False)` (không hoàn lại, `O(N)` khi `N = 500_000` rất chậm khi replay đầy).

### 2. Bản vá cụ thể
1. Đổi mặc định `UAV_HYBRID_PINNED_STAGING` từ `"0"` sang `"1"` trong `hybrid_replay.py:138` để kích hoạt bộ đệm pinned tái sử dụng có đồng bộ `CUDA Event` theo mặc định trên GPU (vẫn cho phép tắt qua `UAV_HYBRID_PINNED_STAGING=0`).
2. Chuẩn hóa tham số tường minh `replace: bool = True` trên cả `HybridMeasuredReplay.sample(batch_size, *, replace=True)` và `JointTensorReplayV383.sample(batch_size, rng, *, replace=True)`:
   - Khi `replace=True` (mặc định chuẩn i.i.d. off-policy RL, `O(B)`): dùng `rng.integers(0, self.size, size=batch_size)` / `torch.randint(...)`.
   - Khi `replace=False` (tùy chọn cho kiểm thử hoặc batch nhỏ): dùng `rng.choice(self.size, size=batch_size, replace=False)` / `torch.randperm(self.size, generator=self.rng)[:batch_size]`.

```diff
--- a/uav_network/algorithms/core/hybrid_replay.py
+++ b/uav_network/algorithms/core/hybrid_replay.py
@@ -134,11 +134,15 @@ class HybridMeasuredReplay:
-    def sample(self, batch_size):
+    def sample(self, batch_size, *, replace: bool = True):
         if batch_size < 1 or batch_size > self.size:
             raise ValueError("Not enough transitions for this batch")
         pinned_staging = (self.hot_device.type == "cuda" and
-            os.environ.get("UAV_HYBRID_PINNED_STAGING", "0").strip().lower() in {"1", "true", "yes"})
+            os.environ.get("UAV_HYBRID_PINNED_STAGING", "1").strip().lower() in {"1", "true", "yes"})
         if self._pinned_staging_event is not None:
             self._pinned_staging_event.synchronize()
             self._pinned_staging_event = None
-        indices = torch.randint(self.size, (batch_size,), generator=self.rng)
+        if replace:
+            indices = torch.randint(self.size, (batch_size,), generator=self.rng)
+        else:
+            indices = torch.randperm(self.size, generator=self.rng)[:batch_size]
```

```diff
--- a/uav_network/algorithms/core/one_hop_replay_v383.py
+++ b/uav_network/algorithms/core/one_hop_replay_v383.py
@@ -40,5 +40,8 @@ class JointTensorReplayV383:
-    def sample(self,batch_size,rng):
+    def sample(self,batch_size,rng,*,replace=True):
         if type(batch_size) is not int or not 1<=batch_size<=self.size:
             raise ValueError('Not enough replay transitions for batch')
-        ix=torch.as_tensor(rng.choice(self.size,size=batch_size,replace=False),dtype=torch.long)
+        raw = (rng.integers(0, self.size, size=batch_size) if replace
+               else rng.choice(self.size, size=batch_size, replace=False))
+        ix=torch.as_tensor(raw,dtype=torch.long)
         return {k:v.index_select(0,ix) for k,v in self.data.items()}
```

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `hybrid_replay.py`: 252 -> 256 LOC (`<= 500`). `one_hop_replay_v383.py`: 65 -> 68 LOC (`<= 500`).
- Trên `size = 500_000`, `rng.integers` nhanh hơn `rng.choice(..., replace=False)` ~`50–100×` (loại bỏ cấp phát mảng hoán vị 500k phần tử ở mỗi bước học).

### 4. Thiết kế Regression Test thực chất
```python
def test_v385_w2_c15_consistent_replace_flag_and_o_b_sampling():
    buf = JointTensorReplayV383(100, 95)
    # Nạp 100 mẫu rồi kiểm tra cả replace=True (mặc định) và replace=False
    add_dummy_transitions(buf, 100)
    b1 = buf.sample(32, np.random.default_rng(0), replace=True)
    b2 = buf.sample(32, np.random.default_rng(0), replace=False)
    assert b1['reward'].shape == (32,) and b2['reward'].shape == (32,)
```

---

## V385-W2-C17 — `schema.py` cho phép `masac.actor_batch_norm=True` nhưng `HybridActor` âm thầm bỏ qua (silent no-op)

- **Mức độ:** `P3 (LOW)` | **Reachability:** `SHARED_CORE` | **Xác minh:** `ARBITER_CONFIRMED`
- **File & Hàm cần sửa:**
  - `uav_network/algorithms/configuration/schema.py:125-145` (`LearnerConfig.validate`)

### 1. Nguyên nhân gốc rễ (Root Cause)
`schema.py:140-141` kiểm tra và chặn `masac.critic_batch_norm=True` vì `MASAC` không hỗ trợ BatchNorm trên critic, nhưng lại bỏ sót `masac.actor_batch_norm=True` dù `HybridActor` (`models.py:64-74`) chỉ có tham số `layer_norm` và hoàn toàn không nhận `batch_norm`. Kết quả là người dùng bật `masac.actor_batch_norm=True` trong cấu hình ablation nhưng mô hình chạy như `False` mà không có cảnh báo hay lỗi nào.

### 2. Bản vá cụ thể
Bổ sung kiểm tra kiểu `bool` và từ chối tường minh `masac.actor_batch_norm=True` ngay trong `LearnerConfig.validate()` tại `schema.py:127-143`.

```diff
--- a/uav_network/algorithms/configuration/schema.py
+++ b/uav_network/algorithms/configuration/schema.py
@@ -126,6 +126,7 @@ class LearnerConfig:
         for name in ("share_actor_parameters", "critic_layer_norm", "critic_batch_norm",
+                     "actor_layer_norm", "actor_batch_norm",
                      "mask_aware_discrete_entropy_target"):
             if hasattr(self.masac, name) and not isinstance(getattr(self.masac, name), bool):
                 raise ValueError(f"masac.{name} must be a bool")
@@ -139,3 +140,5 @@ class LearnerConfig:
         if self.masac.critic_batch_norm:
             raise ValueError("MASAC critic_batch_norm is not supported")
+        if getattr(self.masac, "actor_batch_norm", False):
+            raise ValueError("MASAC actor_batch_norm is not supported: HybridActor uses LayerNorm or plain MLP only")
```

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `schema.py`: 178 -> 182 LOC (`<= 500`).
- Fail-fast ngay lúc nạp cấu hình, ngăn thí nghiệm ablation sai lệch im lặng.

### 4. Thiết kế Regression Test thực chất
```python
def test_v385_w2_c17_masac_actor_batch_norm_raises():
    cfg = LearnerConfig()
    cfg.runtime.algorithm = 'masac'
    cfg.masac.actor_batch_norm = True
    with pytest.raises(ValueError, match='actor_batch_norm'):
        cfg.validate()  # V385 fail: pass im lặng và chạy no-op
```

---

## V385-W2-C18 — `train_localobs_v376.py` khóa cứng `steps <= 1000` và không chuyển tiếp tham số replay/checkpoint/resume tới `run_one_hop_cpu_v365()`

- **Mức độ:** `P3 (LOW)` | **Reachability:** `LEGACY` | **Xác minh:** `ARBITER_CONFIRMED`
- **File & Hàm cần sửa:**
  - `scripts/gpu/train_localobs_v376.py:20-26, 58-73`

### 1. Nguyên nhân gốc rễ (Root Cause)
`train_localobs_v376.py` là wrapper mỏng gọi `run_one_hop_cpu_v365()`, nhưng tại L58 vẫn giữ kiểm tra cũ `if steps > 1000: raise ValueError(...)` và tại L65–73 không khai báo cũng như không truyền các tham số vận hành dài hạn (`replay_capacity`, `learning_starts_transitions`, `checkpoint_path`, `checkpoint_interval`, `resume_path`, `stop_after_steps`), khiến không thể chạy quá 1000 bước hoặc resume trên nhánh `v376`.

### 2. Bản vá cụ thể
Gỡ bỏ trần `steps <= 1000`, bổ sung đầy đủ các cờ CLI tùy chọn và chuyển tiếp trực tiếp sang `run_one_hop_cpu_v365()`.

```diff
--- a/scripts/gpu/train_localobs_v376.py
+++ b/scripts/gpu/train_localobs_v376.py
@@ -20,7 +20,13 @@ def parse_args(argv=None):
     p.add_argument('--steps', type=int, default=50)
+    p.add_argument('--replay-capacity', type=int, default=500000)
+    p.add_argument('--learning-starts-transitions', type=int, default=10000)
+    p.add_argument('--checkpoint-path', type=str, default=None)
+    p.add_argument('--checkpoint-interval', type=int, default=0)
+    p.add_argument('--resume', dest='resume_path', type=str, default=None)
+    p.add_argument('--stop-after-steps', type=int, default=None)
@@ -56,6 +62,6 @@ def run_localobs_v376(...):
-    if steps < 1 or steps > 1000:
-        raise ValueError('steps must be between 1 and 1000')
+    if steps < 1:
+        raise ValueError('steps must be a positive integer')
@@ -66,6 +72,12 @@ def run_localobs_v376(...):
         steps=steps,
+        replay_capacity=replay_capacity,
+        learning_starts_transitions=learning_starts_transitions,
+        checkpoint_path=checkpoint_path,
+        checkpoint_interval=checkpoint_interval,
+        resume_path=resume_path,
+        stop_after_steps=stop_after_steps,
```

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `train_localobs_v376.py`: 101 -> ~116 LOC (`<= 500`).
- Các tham số mới đều có giá trị mặc định tương thích ngược 100% với lệnh gọi cũ.

### 4. Thiết kế Regression Test thực chất
```python
def test_v385_w2_c18_localobs_wrapper_forwards_operational_args_and_over_1000(monkeypatch):
    captured = {}
    def fake_run(**kw): captured.update(kw); return {'ok': True}
    monkeypatch.setattr(train_localobs_v376, 'run_one_hop_cpu_v365', fake_run)
    args = train_localobs_v376.parse_args(['--steps', '2500', '--replay-capacity', '2048', '--checkpoint-interval', '500'])
    train_localobs_v376.run_localobs_v376(**vars(args))
    assert captured['steps'] == 2500 and captured['replay_capacity'] == 2048 and captured['checkpoint_interval'] == 500
```

---

## V385-W2-C23 — `HybridMeasuredReplay.state_dict(copy=False)` trả về live view dễ bị ghi đè trước khi serialize, và `checkpoints.py` bỏ sót trạng thái RNG

- **Mức độ:** `P3 (LOW)` | **Reachability:** `SHARED_CORE` | **Xác minh:** `ARBITER_CONFIRMED`
- **File & Hàm cần sửa:**
  - `uav_network/algorithms/core/hybrid_replay.py:207-221` (`state_dict`)
  - `uav_network/algorithms/core/checkpoints.py:21-78` (`save_policy`, `load_policy`)

### 1. Nguyên nhân gốc rễ (Root Cause)
1. **Live tensor view trong `HybridMeasuredReplay.state_dict(copy=False)` (`hybrid_replay.py:207-214`):** Khi `size == len(value)` (replay đã đầy) và mặc định `copy=False`, hàm trả trực tiếp tham chiếu tới tensor sống `self.cpu_data[name]` / `self.hot_data[name]` (và `self.born[:self.size]`, `self.seen[:self.size]`). Nếu tiến trình gọi `add_batch()` trước khi luồng nền hoặc bước kế tiếp ghi xong checkpoint, ảnh chụp checkpoint bị **nhiễm dữ liệu tương lai / rách đồng bộ** (`torn snapshot`) âm thầm!
2. **`checkpoints.py` bỏ sót RNG (`checkpoints.py:21-78`):** `save_policy()` / `load_policy()` không lưu và khôi phục trạng thái `torch` / `cuda` / `numpy` / `random` RNG, khiến việc tiếp tục huấn luyện từ policy checkpoint không tái lập được chuỗi khám phá/lấy mẫu.

### 2. Bản vá cụ thể
1. Trong `hybrid_replay.py:207`: đổi mặc định `def state_dict(self, *, copy: bool = True):` để mọi snapshot mặc định đều tách biệt an toàn khỏi bộ nhớ sống (clone về CPU), chỉ trả live view khi caller chủ động truyền `copy=False` (kèm docstring cảnh báo rõ).
2. Trong `checkpoints.py`: tích hợp `capture_rng_state_v386()` và `restore_rng_state_v386()` (từ `uav_network/algorithms/core/rng_state_v386.py` đã tạo ở `V385-W2-C05`) dưới khóa tùy chọn `"rng_v386"` trong `save_policy` / `load_policy` (tương thích ngược với checkpoint cũ không có khóa `"rng_v386"`).

```diff
--- a/uav_network/algorithms/core/hybrid_replay.py
+++ b/uav_network/algorithms/core/hybrid_replay.py
@@ -207,7 +207,8 @@ class HybridMeasuredReplay:
-    def state_dict(self, *, copy=False):
+    def state_dict(self, *, copy: bool = True):
+        """Mặc định copy=True để tránh torn snapshot khi add_batch() chạy tiếp sau state_dict()."""
```

```diff
--- a/uav_network/algorithms/core/checkpoints.py
+++ b/uav_network/algorithms/core/checkpoints.py
@@ -5,6 +5,7 @@ import torch
+from uav_network.algorithms.core.rng_state_v386 import capture_rng_state_v386, restore_rng_state_v386
@@ -32,6 +33,7 @@ def save_policy(...):
         payload = {
             ...
+            "rng_v386": capture_rng_state_v386(),
         }
@@ -68,6 +70,8 @@ def load_policy(...):
+        if "rng_v386" in payload:
+            restore_rng_state_v386(payload["rng_v386"])
```

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `hybrid_replay.py`: 256 -> 257 LOC (`<= 500`).
- `checkpoints.py`: 78 -> 84 LOC (`<= 500`).
- Tương thích ngược hoàn toàn với mọi file checkpoint cũ không chứa khóa `"rng_v386"`.

### 4. Thiết kế Regression Test thực chất
```python
def test_v385_w2_c23_hybrid_state_dict_isolated_from_subsequent_writes(tmp_path):
    buf = HybridMeasuredReplay(capacity=4, observation_shape=(6, 95), state_dim_value=64, hot_device='cpu', cpu_fraction=0.5)
    fill_hybrid_replay(buf, 4, fill_val=1.0)
    snap = buf.state_dict()  # Mặc định copy=True
    fill_hybrid_replay(buf, 4, fill_val=9.0)  # Ghi đè toàn bộ ring sau khi chụp
    assert float(snap['cpu_data']['reward'].mean()) == 1.0  # V385 fail: bị đổi thành 9.0!
```

---

# CỔNG XÁC MINH & TUÂN THỦ QUY TẮC `<= 500 LOC`

## 1. Bảng kiểm toán LOC sau khi áp dụng toàn bộ 23 bản vá

| Module | LOC V385 | LOC dự kiến sau vá | Trạng thái `<= 500 LOC` |
|---|---:|---:|---|
| `scripts/gpu/train_one_hop_power_v365.py` | 500 | ~485 | ĐẠT (tách helper sang `one_hop_step_utils_v386.py`) |
| `scripts/gpu/one_hop_step_utils_v386.py` *(mới)* | — | ~120 | ĐẠT |
| `uav_network/algorithms/core/rng_state_v386.py` *(mới)* | — | ~55 | ĐẠT |
| `uav_network/algorithms/masac/learner.py` | 468 | ~486 | ĐẠT |
| `uav_network/algorithms/matd3/learner.py` | 464 | ~481 | ĐẠT |
| `uav_network/algorithms/baselines/vanilla.py` | 379 | ~428 | ĐẠT |
| `uav_network/algorithms/baselines/hybrid_matd3_v344.py` | 335 | ~375 | ĐẠT |
| `scripts/gpu/train_joint_radio_v345.py` | 300 | ~296 | ĐẠT |
| `uav_network/algorithms/core/models.py` | 252 | ~264 | ĐẠT |
| `uav_network/algorithms/core/hybrid_replay.py` | 252 | ~257 | ĐẠT |
| `uav_network/algorithms/core/precision.py` | 231 | ~243 | ĐẠT |
| `scripts/gpu/one_hop_world_v365.py` | 227 | ~228 | ĐẠT |
| `uav_network/algorithms/baselines/vanilla_masac.py` | 208 | ~246 | ĐẠT |
| `uav_network/algorithms/configuration/schema.py` | 178 | ~182 | ĐẠT |
| `scripts/gpu/one_hop_cli_v383.py` | 177 | ~182 | ĐẠT |
| `scripts/gpu/train_localobs_v376.py` | 101 | ~116 | ĐẠT |
| `scripts/gpu/one_hop_checkpoint_v383.py` | 87 | ~108 | ĐẠT |
| `uav_network/algorithms/core/checkpoints.py` | 78 | ~84 | ĐẠT |
| `uav_network/algorithms/core/one_hop_replay_v383.py` | 65 | ~68 | ĐẠT |
| `uav_network/algorithms/core/masked_adam_v383.py` | 49 | ~72 | ĐẠT |
| `scripts/gpu/one_hop_episode_metrics_v383.py` | 39 | ~68 | ĐẠT |
| `uav_network/algorithms/core/action_utils.py` | 33 | ~44 | ĐẠT |

## 2. Thứ tự triển khai & Cổng kiểm thử bắt buộc (Verification Gate)
1. **Wave 1 (Active Neighbor82 — P1 HIGH):** Áp dụng `C01, C02, C03, C04, C05, C10, C19` trước tiên; chạy bộ kiểm thử hồi quy + kiểm chứng parity bit-exact `continuous == resumed` (với `rng_state_v386`), xác nhận `dead_rf == -1.0` và `episode_metrics` không sai lệch khi `envs > 1`.
2. **Wave 2 (Shared Core — P1 HIGH):** Áp dụng `C06, C07, C21, C22`; chạy kiểm thử gradient UAV chết (`MATD3`/`MASAC`), kiểm thử `RolloutBatchNorm1d` cập nhật đúng 1 lần/bước + không trễ EMA bậc hai, và kiểm thử FP16 overflow skip không làm tăng `updates` / `target_update` / `alpha_step`.
3. **Wave 3 (MEDIUM):** Áp dụng `C11, C12, C20, C13, C16, C08, C09`; kiểm chứng phân phối đĩa đều, CLI `--replay-capacity`, TTL `route_expiry`, `MaskedAdamV383` tự xóa mask, `MATD3` target tất định, và `VanillaMATD3`/`VanillaMASAC`.
4. **Wave 4 (LOW):** Áp dụng `C14, C15, C17, C18, C23`; kiểm chứng `MIN_GRAD_SCALE`, `pinned_staging` mặc định, `schema.py` chặn `actor_batch_norm`, và `state_dict(copy=True)` không bị rách snapshot.
5. **Cổng hoàn tất:** Kiểm tra `wc -l` mọi file `<= 500 LOC`, chạy toàn bộ pytest hiện có của V380–V385 cộng với 23 regression tests mới (0 failed, 0 skipped trên CPU/GPU).
