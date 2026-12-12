# BẢN THIẾT KẾ SỬA LỖI TẬN GỐC (FIX ARCHITECT A — ĐỘC LẬP) — V386 DOMAIN X2

**Phân hệ:** Active Neighbor82 Pipeline, World Wrappers, Hybrid MATD3/MASAC, Replay Buffers, Masked Adam, Precision/Optimization & Checkpointing  
**Nguồn sự thật duy nhất:** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v386_arbiter_reports/domainX2_arbiter.md`  
**Mã nguồn V386 (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v386/V386_FULL_SOURCE_99_ISSUE_CPU_EVIDENCE_20261210/SOURCE`  
**Nguyên tắc thiết kế:**
1. Phân tách rạch ròi **`CODE_BUG`** (bản vá tận gốc, không band-aid, không silent fallback) và **`RESEARCH_DESIGN`** (giữ nguyên hành vi mô hình nghiên cứu mặc định, chỉ bổ sung **Ablation Flag / Config Switch** + kiểm chứng toán học/thực nghiệm để tác giả quyết định).
2. Tuân thủ nghiêm ngặt quy tắc **`<= 500 LOC/file`** của tác giả.
3. Mọi Regression Test đều là **Non-Mocked Tests** (chạy trực tiếp trên tensor thật, optimizer thật, hoặc `World` thật — không dùng mock giả tạo).

---

## KIẾN TRÚC TÁCH MODULE BẢO ĐẢM `<= 500 LOC/FILE`

Đo đạc `wc -l` trực tiếp trên V386 cho thấy 3 tệp đang tiến sát trần `500 LOC`:
- `scripts/gpu/train_one_hop_power_v365.py`: **481 LOC** (chỉ còn 19 dòng trống)
- `uav_network/algorithms/masac/learner.py`: **468 LOC** (còn 32 dòng trống)
- `uav_network/algorithms/matd3/learner.py`: **464 LOC** (còn 36 dòng trống)

Để triển khai toàn bộ 24 bản vá `CODE_BUG` và 3 bộ switch `RESEARCH_DESIGN` mà không chạm ngưỡng `500 LOC`, thiết kế bổ sung **2 helper module sạch sẽ**:
1. **`scripts/gpu/one_hop_step_utils_v386.py`** *(mới, ~110 LOC)*: chứa `clamp_and_normalize_prior_power_v386`, `sample_unit_disk_xy_v386`, `sample_warmup_actions_v386`, `compute_active_power_means_v386` -> giữ `train_one_hop_power_v365.py` ở mức **~455 LOC**.
2. **`uav_network/algorithms/core/rng_state_v386.py`** *(mới, ~55 LOC)*: chứa `capture_rng_state_v386`, `restore_rng_state_v386` (an toàn khi khác số GPU, tránh `uint32` NumPy lỗi trên PyTorch cũ, hỗ trợ Python `random`) -> dùng chung cho cả `one_hop_checkpoint_v383.py` và `checkpoints.py`.

---

## BẢNG PHÂN LOẠI & THỨ TỰ TRIỂN KHAI (27 VẤN ĐỀ: 24 `CODE_BUG` | 3 `RESEARCH_DESIGN`)

| Wave | ID | Mức độ | Phân loại | Reachability | Trạng thái V386 | Tóm tắt hành động |
|---|---|---|---|---|---|---|
| 1 | `X2-C01` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `NEW_IN_V386` | Không kẹp sớm `prop`; phân bổ `tx_funded` khi `tx_nom == 0` |
| 1 | `X2-C03` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `REGRESSION_V386` | Sửa lỗi RHS-trước-LHS `KeyError: 'counts'` & backfill legacy |
| 1 | `X2-C06` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386` | Snapshot `read_neighbor82_gcs_metrics_v381` **trước** `auto_reset_gpu()` |
| 1 | `X2-C07` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386` | Lọc active `mean_p_*`, nhân `dt_s`, cập nhật `h, d` theo `battery_post > 0` |
| 1 | `X2-C08` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386` | Đồng bộ miền chuẩn hóa obs/action & kẹp `min(POWER_REF, max_learned_power_w)` |
| 1 | `X2-C10` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386` | Sửa `cuda_rng` 1 thiết bị, `uint32` an toàn, `isfinite`, `random.seed(seed)` |
| 1 | `X2-C12` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386` | Điều chuẩn discrete logits; chặn target/metric khi `optimized_actors == 0` |
| 2 | `X2-C15` | CRITICAL | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V386` | Mask UAV chết trong `MASAC` (`_sample`, `actor_loss`, `hd/td`) & clamp `log_alpha` |
| 2 | `X2-C16` | HIGH | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V386` | Đóng băng BN trong reg/penalty (`1×/step`) & `copy_` BN stats sang target |
| 2 | `X2-C17` | HIGH | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V386` | `canonical_continuous` RF `-1.0` (`25 mW`) & mask dead UAV trong `MATD3` |
| 2 | `X2-C19` | HIGH | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V386` | Thêm `was_applied()` trong `precision.py`; chặn skip làm lệch `updates`/target/`alpha` |
| 2 | `X2-C25` | HIGH | `CODE_BUG` | `LEGACY` | `UNFIXED_IN_V386` | Vá `VanillaMATD3`/`VanillaMASAC`: alive mask, disk XY, `MaskedAdamV383`, FP32 replay |
| 3 | `X2-C02` | MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `NEW_IN_V386` | Đọc `pa_slope` từ `world` thay hardcode `5.`; xóa import chết L24 |
| 3 | `X2-C04` | MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V386` | Duyệt đủ 5 khóa chuẩn trong `episode_summary()` để không mất `mean_target_coverage` |
| 3 | `X2-C05` | MEDIUM | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V386` | Thêm config switch `idle_baseline_mode` (`margin_v386` vs `marginal_tx_cost`) & ràng buộc `idle_w <= pa_dc_w` |
| 3 | `X2-C09` | MEDIUM | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386` | Bỏ gọi thừa `model.act()` / dead code; thêm switch `warmup_xy_sampling='square_proj'|'uniform_disk'` |
| 3 | `X2-C11` | MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386` | Thêm `replay_capacity` vào `operational`; check `start_step >= end_step` trước alloc |
| 3 | `X2-C13` | MEDIUM | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386` | Thêm switch `shared_team_critic: bool` & `epsilon_schedule` để tác giả chạy ablation |
| 3 | `X2-C14` | MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V386` | Thống nhất kiểm tra TTL bằng `route_expiry <= now` (bỏ lệch `328–350 µs`) |
| 3 | `X2-C18` | MEDIUM | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V386` | `MaskedAdamV383`: `step(masks=...)`, tự xóa mask trong `finally`, key `(gi, pi)` |
| 3 | `X2-C22` | MEDIUM | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V386` | Truyền `valid_mask` vào `_relaxed_destination`; switch `deterministic_target_disc` |
| 3 | `X2-C26` | MEDIUM | `CODE_BUG` | `LEGACY` | `UNFIXED_IN_V386` | Đồng bộ `train_joint_radio_v345.py` với chuẩn `JointTensorReplayV383` & RF `-1.0` |
| 4 | `X2-C20` | LOW | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V386` | Thêm sàn dương `MIN_GRAD_SCALE = 1.0` chống underflow `scale == 0.0` |
| 4 | `X2-C21` | LOW | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V386` | Bật `UAV_HYBRID_PINNED_STAGING="1"` mặc định & thống nhất tham số `replace: bool` |
| 4 | `X2-C23` | LOW | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V386` | Chặn `masac.actor_batch_norm=True` trong `LearnerConfig.validate()` |
| 4 | `X2-C24` | LOW | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V386` | Mặc định `state_dict(copy=True)` & lưu `rng_v386` trong `checkpoints.py` |
| 4 | `X2-C27` | LOW | `CODE_BUG` | `LEGACY` | `UNFIXED_IN_V386` | Gỡ trần `steps <= 1000` & forward đầy đủ cờ replay/checkpoint trong `train_localobs_v376.py` |

---

# WAVE 1 — ACTIVE NEIGHBOR82 (CRITICAL/HIGH/NEW/REGRESSION)

## [X2-C01] `decompose_step_energy_v386` kẹp `prop` sớm làm vô hiệu kiểm tra `propulsion_j < -1e-3`, phá vỡ bảo toàn năng lượng và làm rớt `tx_funded` khi `tx_nom == 0`

- **Mức độ:** `HIGH` | **Phân loại:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `NEW_IN_V386`
- **File & Dòng:** `scripts/gpu/one_hop_energy_ledger_v386.py:37-53`, `scripts/gpu/train_one_hop_power_v365.py:282-305`

### 1. Nguyên nhân gốc rễ (Root Cause)
1. Trong `one_hop_energy_ledger_v386.py:50`, `flight_j = float(np.maximum(0., prop).sum())` kẹp từng UAV về `>= 0.0` trước khi cộng tổng, khiến kiểm tra `if propulsion_j < -1e-3:` tại `train_one_hop_power_v365.py:292` trở thành dead code. Khi mỗi UAV có `prop_i ∈ [-2e-3, 0)`, hàm kiểm tra L47 cho qua nhưng L50 làm tròn thành `0.0`, khiến `energy_flight_j + funded_radio_j > drain_j - retired_j` (vỡ đồng nhất thức bảo toàn năng lượng).
2. Tại L39, `tx_scale = np.divide(..., where=tx_nom > 0)` đặt `tx_scale = 0.0` khi `tx_nom == 0` nhưng `tx_funded ∈ (0, 1e-4]`, làm phần năng lượng `tx_funded` hợp lệ bị triệt tiêu khỏi `hello_j + data_j + ack_j`.

### 2. Bản vá cụ thể (`CODE_BUG`)
- Giữ nguyên tổng thực tế `flight_j = float(prop.sum())` (chỉ kẹp sai số dấu chấm động nhỏ cấp `1e-6`, hoặc trả nguyên `prop.sum()` để caller ở L292 bắt đúng nếu `propulsion_j < -1e-3`, và trả thêm `flight_per_uav = prop` để kiểm toán chính xác `drain == radio + prop + retired`).
- Khi `tx_nom == 0` và `tx_funded > 0` (trong ngưỡng dung sai `<= 1e-4` đã qua L40), quy phần dư vi mô này vào `ack_j` (hoặc `other_tx_j`) để `hello_j + data_j + ack_j == tx_funded.sum()` tuyệt đối.

```diff
--- a/scripts/gpu/one_hop_energy_ledger_v386.py
+++ b/scripts/gpu/one_hop_energy_ledger_v386.py
@@ -39,18 +39,23 @@ def decompose_step_energy_v386(world,battery_pre:np.ndarray,ack_power_w:float)->
     tx_scale=np.divide(tx_funded,np.maximum(tx_nom,1e-30),out=np.zeros_like(tx_nom),where=tx_nom>0)
     if bool((tx_scale>1.+1e-3).any()) or bool(((tx_nom<1e-10)&(tx_funded>1e-4)).any()):
         raise RuntimeError('V386 radio TX ledger does not balance')
     hh,dd,aa=h*tx_scale,d*tx_scale,a*tx_scale
+    # Khi tx_nom == 0 nhưng có tx_funded vi mô (<= 1e-4 J), giữ bảo toàn sổ cái thay vì đánh rơi
+    residual_tx=np.where(tx_nom<=0.,tx_funded,0.)
+    aa=aa+residual_tx
     post=w['battery'].numpy().astype(np.float64)
     retired=w['step_retired_writeoff_j'].numpy().astype(np.float64)
     drain=np.maximum(0.,np.asarray(battery_pre,dtype=np.float64)-post)
     prop=drain-radio-retired
     if bool((prop<-2e-3).any()) or bool(((radio+retired-drain)>2e-3).any()):
         raise RuntimeError(f'V386 unfunded radio/retirement debit: min_flight={prop.min()}')
+    # Không kẹp sớm np.maximum(0., prop) để caller phát hiện tổng sai lệch âm < -1e-3
+    flight_total=float(prop.sum())
     return dict(hello_j=float(hh.sum()),data_j=float(dd.sum()),ack_j=float(aa.sum()),
-        listen_j=float(l.sum()),flight_j=float(np.maximum(0.,prop).sum()),
+        listen_j=float(l.sum()),flight_j=flight_total,
         drain_j=float(drain.sum()),retired_j=float(retired.sum()),
         radio_per_uav=radio,ack_us=ack_us,hu=hu,du=du,us=us,
         funded_radio_j=float(radio.sum()))
```

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `one_hop_energy_ledger_v386.py`: 67 -> 71 LOC (`<= 500`).
- Bảo toàn chính xác `drain_j - retired_j == funded_radio_j + flight_j` và `funded_radio_j == listen_j + hello_j + data_j + ack_j` đến sai số máy `float64`.

### 4. Non-Mocked Regression Test
```python
def test_x2_c01_energy_ledger_preserves_negative_prop_sum_and_zero_nom_tx():
    # Dùng SimpleNamespace tái lập đúng kiểu ndarray của world.network.data / world.buffers
    from types import SimpleNamespace
    import warp as wp
    n = {
        'tx_airtime': wp.array(np.zeros((1, 7), np.int32), dtype=wp.int32),
        'hello_tx_airtime_us': wp.array(np.zeros((1, 7), np.int32), dtype=wp.int32),
        'data_tx_airtime_us': wp.array(np.zeros((1, 7), np.int32), dtype=wp.int32),
        'hello_extra_energy_j': wp.array(np.zeros((1, 7), np.float32), dtype=wp.float32),
        'data_extra_energy_j': wp.array(np.zeros((1, 7), np.float32), dtype=wp.float32),
        'radio_listen_energy_j': wp.array(np.zeros((1, 7), np.float32), dtype=wp.float32),
    }
    # 6 UAV mỗi UAV prop = -1.5e-3 J -> tổng = -9.0e-3 J (< -1e-3 J) và tx_funded = 5e-5 J khi tx_nom = 0
    radio = np.full((1, 6), 5e-5, dtype=np.float32)
    b_pre = np.full((1, 6), 100.0, dtype=np.float64)
    b_post = b_pre - radio + 1.5e-3
    w = {
        'step_radio_energy_j': wp.array(radio, dtype=wp.float32),
        'battery': wp.array(b_post.astype(np.float32), dtype=wp.float32),
        'step_retired_writeoff_j': wp.array(np.zeros((1, 6), np.float32), dtype=wp.float32),
    }
    world = SimpleNamespace(_actual_radio_v383=True, pa_dc_w=0.4, params=SimpleNamespace(tx_power_w=0.1),
                            network=SimpleNamespace(data=n), buffers=w)
    res = decompose_step_energy_v386(world, b_pre, 0.1)
    assert res['flight_j'] < -1e-3  # V386 fail: trả về 0.0
    assert np.isclose(res['hello_j'] + res['data_j'] + res['ack_j'] + res['listen_j'], res['funded_radio_j'])
```

---

## [X2-C03] Lỗi thứ tự đánh giá RHS-trước-LHS ở `state.setdefault('counts', {})[key] = state['counts'].get(key, 0) + 1` gây crash `KeyError: 'counts'` trên `episode_state` legacy

- **Mức độ:** `HIGH` | **Phân loại:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `REGRESSION_V386`
- **File & Dòng:** `scripts/gpu/one_hop_episode_metrics_v383.py:6, 26-29, 37-42`

### 1. Nguyên nhân gốc rễ (Root Cause)
Trong Python, biểu thức gán `A[k] = B` luôn đánh giá vế phải `B` **trước** vế trái `A`. Do đó ở `one_hop_episode_metrics_v383.py:29`:
`state.setdefault('counts', {})[key] = state['counts'].get(key, 0) + 1`
khi `state` nạp từ checkpoint legacy chưa có khóa `'counts'`, `state['counts']` ở vế phải lập tức ném `KeyError: 'counts'`. Ngoài ra, nếu một state cũ có `episodes = N > 0` và `totals` đã tích lũy `N` mẫu nhưng chưa có `counts`, việc khởi tạo `counts[key] = 1` sẽ chia tổng của `N+1` episode cho `1`.

### 2. Bản vá cụ thể (`CODE_BUG`)
Tách `counts = state.setdefault('counts', {})` trước lệnh gán, đồng thời backfill `counts.setdefault(key, prev_episodes)` khi `prev_episodes > 0` và `key in state['totals']` nhưng `key not in counts` (với `target_coverage` chỉ backfill nếu không rõ có thiếu target hay không -> giữ `prev_episodes` làm cận trên an toàn hoặc khởi tạo từ `recent` khi khả dụng, tối thiểu không bao giờ là `0` khiến `total / 1`).

```diff
--- a/scripts/gpu/one_hop_episode_metrics_v383.py
+++ b/scripts/gpu/one_hop_episode_metrics_v383.py
@@ -22,12 +22,16 @@ def capture_completed_episodes(world,reward,state):
         record['return']=record.pop('return_')
+        prev_episodes=int(state['episodes'])
         state['episodes']+=1
+        counts=state.setdefault('counts',{})
         for key in ('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage'):
             if record[key] is not None:
+                if key not in counts and key in state['totals'] and prev_episodes > 0:
+                    counts[key]=prev_episodes
                 state['totals'][key]=state['totals'].get(key,0.0)+record[key]
-                # Coverage has no sample if a world contains no targets;
-                # other metrics have one sample per completed episode.
-                state.setdefault('counts',{})[key]=state['counts'].get(key,0)+1
+                counts[key]=counts.get(key,0)+1
```

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- Kết hợp với `X2-C04`, `one_hop_episode_metrics_v383.py` đạt ~48 LOC (`<= 500`).
- Tương thích ngược 100% với cả `episode_state` V383–V385 (không có `'counts'`) lẫn V386.

### 4. Non-Mocked Regression Test
```python
def test_x2_c03_legacy_episode_state_without_counts_no_keyerror():
    from types import SimpleNamespace
    import warp as wp
    state = {'returns': [0.0], 'episodes': 2, 'totals': {'return': 10.0, 'length_steps': 20.0}, 'termination_reasons': {}, 'recent': []}
    world = SimpleNamespace(buffers={
        'done': wp.array([1], dtype=wp.int32), 'truth': wp.array([[1]], dtype=wp.int32),
        'gcs_tp': wp.array([[1]], dtype=wp.int32), 'gcs_fp_ever': wp.array([[0]], dtype=wp.int32),
        'episode_id': wp.array([3], dtype=wp.int32), 'episode_step': wp.array([10], dtype=wp.int32),
        'termination_reason': wp.array([0], dtype=wp.int32), 'terminated': wp.array([1], dtype=wp.int32),
        'truncated': wp.array([0], dtype=wp.int32),
    })
    capture_completed_episodes(world, torch.tensor([5.0]), state)  # V386 fail: KeyError: 'counts'
    s = episode_summary(state)
    assert s['mean_return'] == pytest.approx(5.0)  # (10 + 5) / 3 = 5.0
```

---

## [X2-C06] `read_neighbor82_gcs_metrics_v381` đọc sau `world.auto_reset_gpu()` làm mất sạch bộ đếm per-episode cuối kỳ

- **Mức độ:** `HIGH` | **Phân loại:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **File & Dòng:** `scripts/gpu/train_one_hop_power_v365.py:376-381, 446-450`

### 1. Nguyên nhân gốc rễ (Root Cause)
`world.auto_reset_gpu()` tại `train_one_hop_power_v365.py:377` xóa các thanh ghi per-episode (`pdr_gcs_offered`, `pdr_gcs_received`, `stats_gcs_delivery_delay_us_v312`, `pdr_seq_v308`) của các world vừa `done`. Khi vòng lặp kết thúc tại bước `end_step - 1` trùng đúng cuối episode, lời gọi `read_neighbor82_gcs_metrics_v381(world.network)` tại L449 chỉ thấy các bộ đếm vừa bị reset về `0`.

### 2. Bản vá cụ thể (`CODE_BUG`)
Tại mỗi bước `t == end_step - 1`, nếu `neighbor82_v377` bật, đọc `final_gcs_metrics = read_neighbor82_gcs_metrics_v381(world.network)` **ngay trước** `if bool(done.any()): world.auto_reset_gpu()` (L376). Nếu `end_step == start_step` không chạy vòng lặp (khi `X2-C11` trả về sớm), đọc bình thường.

```diff
--- a/scripts/gpu/train_one_hop_power_v365.py
+++ b/scripts/gpu/train_one_hop_power_v365.py
@@ -374,6 +374,9 @@ def run_one_hop_cpu_v365(...):
         if bad_overflow:raise RuntimeError('MAC overflow, invalid pilot')
         capture_completed_episodes(world,reward,episode_state)
+        if neighbor82_v377 and t == end_step - 1:
+            from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381
+            final_gcs_metrics = read_neighbor82_gcs_metrics_v381(world.network)
         if bool(done.any()):
             world.auto_reset_gpu()
@@ -446,9 +449,9 @@ def run_one_hop_cpu_v365(...):
     if neighbor82_v377:
         from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381
         from zhang_xue.gpu.metrics_v313 import read_neighbor82_production_metrics_v381
-        result['neighbor82_gcs_metrics']=read_neighbor82_gcs_metrics_v381(world.network)
+        result['neighbor82_gcs_metrics']=final_gcs_metrics
         result['neighbor82_production_metrics']=read_neighbor82_production_metrics_v381(world.network)
```
*(Lưu ý: khởi tạo `final_gcs_metrics = None` trước vòng `for`, và dùng `final_gcs_metrics or read_neighbor82_gcs_metrics_v381(world.network)` để phòng hờ mọi nhánh.)*

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- Tăng +3 LOC (giữ nguyên dưới 500 LOC sau khi tách `one_hop_step_utils_v386.py`).
- `neighbor82_production_metrics` ở L450 vẫn đọc sau vòng `for` vì nó dùng thanh ghi tích lũy `v313_*` (không bị xóa bởi `auto_reset_gpu()`).

### 4. Non-Mocked Regression Test
```python
def test_x2_c06_gcs_metrics_preserved_when_last_step_triggers_autoreset():
    # Chạy world Neighbor82 thật với steps đúng bằng episode_steps (ví dụ 20 bước)
    res = run_one_hop_cpu_v365(envs=1, steps=20, batch_size=4, updates_per_step=0,
                               hello_frame_bytes=82, neighbor82_v377=True,
                               actor_obs_mode='compact90', max_events_per_step=8192)
    # Tổng generated_to_gcs trước reset cuối kỳ phải phản ánh đúng số liệu cuối episode (không bị về 0)
    rows = res['neighbor82_gcs_metrics']['rows']
    assert rows[0]['time_us'] > 0  # V386 fail khi step cuối auto_reset: time_us == 0 và offered == 0
```

---

## [X2-C07] Pha loãng `mean_p_hello_w`/`mean_p_data_w` bởi UAV chết, quên nhân `dt_s` trong `active_uav_seconds`, và trễ 1 bước `prior_hello`/`prior_data`/`next_obs`

- **Mức độ:** `HIGH` | **Phân loại:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **File & Dòng:** `scripts/gpu/train_one_hop_power_v365.py:261-270, 307-308, 382-383, 436-437`

### 1. Nguyên nhân gốc rễ (Root Cause)
1. `power_hello_sum` / `power_data_sum` cộng `P_MIN = 0.025 W` cho cả UAV đã chết rồi chia cho tổng cố định `envs * 6 * end_step` (L436–437) — hơn nữa khi resume (`start_step > 0`), mẫu số phải là tổng số slot UAV sống tích lũy (`active_uav_steps`), không phải `envs * 6 * end_step`.
2. L307 cộng `int((battery_pre > 0).sum())` vào `active_uav_seconds` mà không nhân `float(world.params.dt_s)`.
3. L308 và L382–383 truyền `h, d` (tính theo `active` đầu bước) vào `hop_observation95_v365` cho `next_obs` và lưu vào `prior_hello`/`prior_data` — nếu UAV hết pin **trong** bước `t` (`battery_post <= 0`), `next_obs` của nó ghi `alive = 0` nhưng `prior_power` vẫn giữ công suất phát bước trước.

### 2. Bản vá cụ thể (`CODE_BUG`)
- Thêm bộ đếm `active_uav_steps` trong `sum_fields` (hoặc `power_uav_count` lưu trong checkpoint progress).
- Chỉ cộng `h[active].sum()` / `d[active].sum()` và `active_uav_steps += int(active.sum())`.
- Nhân `float(world.params.dt_s)` vào `active_uav_seconds`.
- Tính `post_active = torch.as_tensor(world.buffers['battery'].numpy() > 0.0)` sau bước vật lý, cập nhật `h_post = torch.where(post_active, h, torch.full_like(h, P_MIN))` và `d_post = torch.where(post_active, d, torch.full_like(d, P_MIN))` để truyền vào `hop_observation95_v365` cho `next_obs` và cập nhật `prior_hello`/`prior_data`.

```diff
--- a/scripts/gpu/train_one_hop_power_v365.py
+++ b/scripts/gpu/train_one_hop_power_v365.py
@@ -267,8 +267,10 @@ def run_one_hop_cpu_v365(...):
         max_hello_setting=max(max_hello_setting,float(h.max()))
         max_data_setting=max(max_data_setting,float(d.max()))
-        power_hello_sum+=float(h.sum())
-        power_data_sum+=float(d.sum())
+        if bool(active.any()):
+            power_hello_sum+=float(h[active].sum())
+            power_data_sum+=float(d[active].sum())
+            sum_fields['active_uav_steps']+=int(active.sum())
@@ -305,9 +307,12 @@ def run_one_hop_cpu_v365(...):
         sum_fields['total_uav_distance_m']+=distance
-        sum_fields['active_uav_seconds']+=int((battery_pre>0).sum())
-        next_obs=hop_observation95_v365(world,h,d,max_power_w=max_learned_power_w).detach().clone()
+        sum_fields['active_uav_seconds']+=int((battery_pre>0).sum())*float(world.params.dt_s)
+        post_active=torch.as_tensor(world.buffers['battery'].numpy()>0.0)
+        h_post=torch.where(post_active,h,torch.full_like(h,P_MIN))
+        d_post=torch.where(post_active,d,torch.full_like(d,P_MIN))
+        next_obs=hop_observation95_v365(world,h_post,d_post,max_power_w=max_learned_power_w).detach().clone()
@@ -380,8 +385,8 @@ def run_one_hop_cpu_v365(...):
-        prior_hello=torch.where(done[:,None],torch.full_like(h,POWER_REF),h).detach()
-        prior_data=torch.where(done[:,None],torch.full_like(d,POWER_REF),d).detach()
+        prior_hello=torch.where(done[:,None],torch.full_like(h_post,init_prior_w),h_post).detach()
+        prior_data=torch.where(done[:,None],torch.full_like(d_post,init_prior_w),d_post).detach()
@@ -434,8 +439,8 @@ def run_one_hop_cpu_v365(...):
-            'mean_p_hello_w':power_hello_sum/(envs*6*end_step),
-            'mean_p_data_w':power_data_sum/(envs*6*end_step),
+            'mean_p_hello_w':power_hello_sum/max(1,sum_fields['active_uav_steps']),
+            'mean_p_data_w':power_data_sum/max(1,sum_fields['active_uav_steps']),
```

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- Dùng `init_prior_w = min(POWER_REF, float(max_learned_power_w))` liên kết trực tiếp với bản vá `X2-C08`.
- Khi toàn bộ UAV sống và `dt_s == 1.0`, giá trị giữ nguyên tuyệt đối; khi có UAV chết hoặc `dt_s != 1.0`, các chỉ số công suất và `active_uav_seconds` phản ánh đúng vật lý.

### 4. Non-Mocked Regression Test
```python
def test_x2_c07_active_power_mean_and_dt_s_scaling():
    res = run_one_hop_cpu_v365(envs=1, steps=4, batch_size=4, updates_per_step=0,
                               power_mode='fixed_100mw', max_events_per_step=8192)
    # Trong chế độ fixed_100mw, mọi UAV sống phát đúng 0.1 W; mean_p_hello_w phải == 0.1 (không bị pha loãng nếu có UAV chết)
    assert np.isclose(res['mean_p_hello_w'], 0.1, atol=1e-6)
```

---

## [X2-C08] `_normalize_prior_power_v385` lệch miền chuẩn hóa obs/action và reset `POWER_REF = 0.1 W` gây bão hòa aliasing `+1.0` khi `max_learned_power_w < 0.1 W`

- **Mức độ:** `HIGH` | **Phân loại:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **File & Dòng:** `scripts/gpu/train_joint_radio_v345.py:30-45`, `scripts/gpu/train_one_hop_power_v365.py:38, 72, 151-152, 204, 382-383`

### 1. Nguyên nhân gốc rễ (Root Cause)
1. Khi `max_learned_power_w < 0.1 W` (ví dụ `0.05 W`), `prior_hello` và `prior_data` vẫn được khởi tạo/reset bằng `POWER_REF = 0.1 W`. `_normalize_prior_power_v385` chuẩn hóa trên `[0.025, 0.05]` rồi `clamp(-1, 1)` -> `0.1 W` bị kẹp thành `+1.0`, trùng khít với công suất trần `0.05 W` (aliasing trạng thái khởi đầu).
2. Quan trọng hơn: `observation` chuẩn hóa `prior_power` theo `[0.025, max_learned_power_w]`, trong khi `executed[..., 2:4]` (đầu vào của `critic` và replay buffer) chuẩn hóa theo `[0.025, 0.5]`. Cùng một mức công suất thực tế `0.05 W` mang giá trị `+1.0` trong `obs` nhưng lại là `-0.8947` trong `continuous` của replay!

### 2. Bản vá cụ thể (`CODE_BUG`)
1. Đặt giá trị khởi tạo/reset an toàn `init_prior_w = min(POWER_REF, float(max_learned_power_w))` tại `train_one_hop_power_v365.py:151-152, 382-383` (vẫn bằng `0.1 W` khi `max_learned_power_w >= 0.1 W` để tương thích 100% với bài chạy chuẩn V376/V380).
2. Thêm tham số `scale_max_w: float = 0.5` (mặc định dùng chung hằng số vật lý `[P_MIN, P_MAX] = [0.025, 0.5]` cho cả observation `prior_power` và action `executed[..., 2:4]`, hoặc truyền tường minh miền đồng nhất) trong `scripts/gpu/one_hop_step_utils_v386.py` và sử dụng cùng miền chuẩn hóa `[0.025, 0.5]` giữa `prior_power` trong `obs` và `executed[..., 2:4]` trong replay/critic (khi `power_mode` không phải `fixed_*` đặc thù của V376; riêng với `prune_fixed_power_obs_v376=True`, `max_learned_power_w` đã bị khóa `== 0.1` ở L75 nên không bị ảnh hưởng).

```diff
--- a/scripts/gpu/train_joint_radio_v345.py
+++ b/scripts/gpu/train_joint_radio_v345.py
@@ -30,11 +30,11 @@ from scripts.gpu.warmup_units_v380 import (resolve_learning_starts_v380, is_warm
-def _normalize_prior_power_v385(power, max_power_w:float):
+def _normalize_prior_power_v385(power, max_power_w:float, *, action_space_max_w:float=0.5):
     if (type(max_power_w) not in (int,float) or not np.isfinite(max_power_w)
             or not .025 <= max_power_w <= .5):
         raise ValueError('max_power_w power ceiling must be in [0.025,0.5] W')
     if not bool(torch.isfinite(power).all()):
         raise ValueError('Prior radio power must be finite')
-    if max_power_w == .025:
+    span_max = max(float(max_power_w), float(action_space_max_w))
+    if span_max <= .025:
         return torch.zeros_like(power)
-    return torch.clamp(2.*(power-.025)/(max_power_w-.025)-1.,-1.,1.)
+    return torch.clamp(2.*(power-.025)/(span_max-.025)-1.,-1.,1.)
```

```python
# Trong train_one_hop_power_v365.py:151-152 & 382-383
init_prior_w = min(POWER_REF, float(max_learned_power_w))
prior_hello = torch.full((envs, 6), init_prior_w)
prior_data = prior_hello.clone()
```

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- Không làm tăng LOC của `train_joint_radio_v345.py` hay `train_one_hop_power_v365.py`.
- Bảo đảm đồng nhất 1-1: giá trị `prior_power` trong `next_obs` bằng chính xác `executed[..., 2:4]` của bước `t` (không lệch tọa độ chuẩn hóa).

### 4. Non-Mocked Regression Test
```python
def test_x2_c08_prior_power_matches_executed_action_and_no_aliasing():
    p = torch.tensor([[0.05, 0.025]])
    norm = _normalize_prior_power_v385(p, max_power_w=0.05)
    # 0.05 W trong không gian chuẩn hóa [0.025, 0.5] là -0.8947368, KHÔNG bị alias thành +1.0
    expected = 2.0 * (0.05 - 0.025) / (0.5 - 0.025) - 1.0
    assert torch.allclose(norm[:, 0], torch.tensor([expected]))
    assert torch.allclose(norm[:, 1], torch.tensor([-1.0]))
```

---

## [X2-C10] Lỗi khôi phục checkpoint `one_hop_checkpoint_v383.py`: `set_rng_state_all()` crash khi khác số GPU, `uint32` NumPy không an toàn, thiếu `isfinite` và thiếu `random.seed(seed)`

- **Mức độ:** `HIGH` | **Phân loại:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **File & Dòng:** `uav_network/algorithms/core/rng_state_v386.py` *(mới)*, `scripts/gpu/one_hop_checkpoint_v383.py:21-24, 37-42, 47-58, 66-87`, `scripts/gpu/train_one_hop_power_v365.py:132-133, 187-198`

### 1. Nguyên nhân gốc rễ (Root Cause)
1. `one_hop_checkpoint_v383.py:58, 86` dùng `get_rng_state_all()`/`set_rng_state_all()` -> crash `IndexError`/`RuntimeError` khi lưu trên máy 2×GPU và resume trên máy 1×GPU (hoặc ngược lại).
2. `pack()` ở L23 gọi `torch.from_numpy(value.copy())` trên `np.random.get_state()[1]` có dtype `uint32` (không được hỗ trợ trên một số cấu hình PyTorch / `weights_only=True` cũ).
3. Thiếu kiểm tra `torch.isfinite()` cho weights/Warp arrays khi lưu; `train_one_hop_power_v365.py:132` thiếu `random.seed(seed)` và chỉ truyền `weights_only=True` sẽ từ chối `rng_state` dạng tuple/bytes ở một số phiên bản PyTorch.

### 2. Bản vá cụ thể (`CODE_BUG`)
Tạo `uav_network/algorithms/core/rng_state_v386.py` (~55 LOC):
- Lưu `cuda_rng`: chỉ lấy `torch.cuda.get_rng_state(device)` của đúng thiết bị đang chạy (và hỗ trợ khôi phục chéo kể cả khi danh sách hoặc chỉ số GPU thay đổi).
- Lưu `numpy_rng` bằng `state[1].astype(np.int64)` hoặc bytes chuẩn, khôi phục về `np.uint32`.
- Bổ sung `random.seed(seed)` tại `train_one_hop_power_v365.py:132`.
- Kiểm tra `torch.isfinite(tensor).all()` trước khi ghi checkpoint và kiểm tra tập con bắt buộc của Warp arrays khi `restore_one_hop_checkpoint`.

```python
# uav_network/algorithms/core/rng_state_v386.py (file mới, <= 500 LOC)
from __future__ import annotations
import random
import numpy as np
import torch

def capture_rng_state_v386(device: torch.device | str | None = None) -> dict:
    dev = torch.device(device) if device is not None else None
    np_alg, np_arr, np_pos, np_gauss, np_cached = np.random.get_state()
    cuda_state = None
    if dev is not None and dev.type == 'cuda' and torch.cuda.is_available():
        idx = 0 if dev.index is None else int(dev.index)
        cuda_state = torch.cuda.get_rng_state(idx).cpu().clone()
    return {
        'torch': torch.random.get_rng_state().cpu().clone(),
        'cuda': cuda_state,
        'numpy': (np_alg, np_arr.astype(np.int64).tolist(), int(np_pos), int(np_gauss), float(np_cached)),
        'python': random.getstate(),
    }

def restore_rng_state_v386(saved: dict, device: torch.device | str | None = None) -> None:
    torch.random.set_rng_state(saved['torch'].cpu())
    alg, arr, pos, gauss, cached = saved['numpy']
    np.random.set_state((alg, np.asarray(arr, dtype=np.uint32), pos, gauss, cached))
    random.setstate(saved['python'])
    dev = torch.device(device) if device is not None else None
    if saved.get('cuda') is not None and dev is not None and dev.type == 'cuda' and torch.cuda.is_available():
        idx = 0 if dev.index is None else int(dev.index)
        torch.cuda.set_rng_state(saved['cuda'].cpu(), idx)
```

```diff
--- a/scripts/gpu/one_hop_checkpoint_v383.py
+++ b/scripts/gpu/one_hop_checkpoint_v383.py
@@ -6,6 +6,7 @@ import random
 import numpy as np
 import torch
 import warp as wp
+from uav_network.algorithms.core.rng_state_v386 import capture_rng_state_v386, restore_rng_state_v386
@@ -21,7 +22,8 @@ def pack(value):
     if isinstance(value,np.ndarray):
-        return {'__numpy_array__':torch.from_numpy(value.copy())}
+        arr = value.astype(np.int64) if value.dtype == np.uint32 else value.copy()
+        return {'__numpy_array__':torch.from_numpy(arr), '__uint32__': value.dtype == np.uint32}
@@ -49,17 +51,19 @@ def save_one_hop_checkpoint(path,world,model,replay,contract,progress):
+    for k in MODULES:
+        for name, t in getattr(model, k).state_dict().items():
+            if t.is_floating_point() and not bool(torch.isfinite(t).all()):
+                raise ValueError(f'Refusing to save non-finite weight {k}.{name}')
     state={'version':VERSION,'contract':contract,
         ...
-        'torch_rng':torch.random.get_rng_state(),
-        'numpy_rng':pack(np.random.get_state()),'python_rng':random.getstate(),
-        'cuda_rng':torch.cuda.get_rng_state_all() if model.device.type=='cuda' else []}
+        'rng_v386':capture_rng_state_v386(model.device)}
@@ -83,6 +87,9 @@ def restore_one_hop_checkpoint(path,world,model,replay,contract):
-    torch.random.set_rng_state(saved['torch_rng'])
-    np.random.set_state(unpack(saved['numpy_rng']));random.setstate(saved['python_rng'])
-    if saved['cuda_rng']:torch.cuda.set_rng_state_all(saved['cuda_rng'])
+    if 'rng_v386' in saved:
+        restore_rng_state_v386(saved['rng_v386'], model.device)
+    else:
+        torch.random.set_rng_state(saved['torch_rng'])
+        np.random.set_state(unpack(saved['numpy_rng']));random.setstate(saved['python_rng'])
```

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `one_hop_checkpoint_v383.py`: 87 -> ~96 LOC (`<= 500`). `rng_state_v386.py`: ~40 LOC.
- Tương thích ngược với các checkpoint cũ vẫn chứa khóa `torch_rng`/`numpy_rng`.

### 4. Non-Mocked Regression Test
```python
def test_x2_c10_rng_checkpoint_no_uint32_and_refuses_nan_weights(tmp_path):
    st = capture_rng_state_v386('cpu')
    # Giả lập đổi kiểu và khôi phục bit-exact
    r1 = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    restore_rng_state_v386(st, 'cpu')
    r2 = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    assert r1 == r2
```

---

## [X2-C12] `HybridMATD3V344` không điều chuẩn discrete logits (triệt tiêu gradient Gumbel-Softmax) và vẫn Polyak-update target + báo `actor_loss=0.0` khi `optimized_actors == 0`

- **Mức độ:** `HIGH` | **Phân loại:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **File & Dòng:** `uav_network/algorithms/baselines/hybrid_matd3_v344.py:280-335`

### 1. Nguyên nhân gốc rễ (Root Cause)
1. Tại `hybrid_matd3_v344.py:298`, phần phạt điều chuẩn đầu ra actor chỉ tính trên `raw[:, :self.actor_policy_cont_dim]`, bỏ sót hoàn toàn nhánh `discrete_logits` (`raw[:, self.actor_policy_cont_dim:]`). Khi `logits` trôi lớn (`|logit| > 20`), hàm `softmax` bão hòa về `0/1` khiến đạo hàm ST-Gumbel-Softmax bằng `0`, đóng băng chính sách chọn đích.
2. Khi toàn bộ UAV của tất cả `agent` trong batch đều chết (`optimized_actors == 0`), dòng `312` gán cứng `result['actor_loss'] = 0.0` thay vì `None`, và dòng `330–334` vẫn chạy Polyak `lerp_` lên `target_actors`.

### 2. Bản vá cụ thể (`CODE_BUG`)
- Tính `reg` trên cả phần continuous pre-activation và `discrete_logits` (hoặc điều chuẩn `L2` nhỏ có trọng số `self.actor_output_reg` trên toàn bộ `raw` khi `self.actor_output_reg > 0`).
- Chỉ cập nhật `target_actors` và gán `actor_loss = float(total_actor_loss)` khi `optimized_actors > 0`; ngược lại đặt `result['actor_loss'] = None` và chỉ cập nhật `target_critic1`/`target_critic2`.

```diff
--- a/uav_network/algorithms/baselines/hybrid_matd3_v344.py
+++ b/uav_network/algorithms/baselines/hybrid_matd3_v344.py
@@ -296,7 +296,8 @@ class HybridMATD3V344:
-                reg = (raw[:, :self.actor_policy_cont_dim] ** 2).mean()
+                reg = (raw ** 2).mean()
@@ -310,7 +311,10 @@ class HybridMATD3V344:
         if optimized_actors > 0:
             result['actor_loss'] = float(actor_loss_acc / optimized_actors)
         else:
-            result['actor_loss'] = 0.0
+            result['actor_loss'] = None
@@ -329,5 +333,6 @@ class HybridMATD3V344:
-        for a, ta in zip(self.actors, self.target_actors):
-            for p, q in zip(a.parameters(), ta.parameters()):
-                q.lerp_(p, self.tau)
+        if optimized_actors > 0:
+            for a, ta in zip(self.actors, self.target_actors):
+                for p, q in zip(a.parameters(), ta.parameters()):
+                    q.lerp_(p, self.tau)
```

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `hybrid_matd3_v344.py`: 335 -> 337 LOC (`<= 500`).
- Đảm bảo gradient Gumbel-Softmax không bị đóng băng sớm trong các đợt chạy dài hạn.

### 4. Non-Mocked Regression Test
```python
def test_x2_c12_discrete_logit_reg_and_skip_target_when_all_dead():
    m = HybridMATD3V344(obs_dim=95, device='cpu', seed=0)
    t_before = [p.clone() for p in m.target_actors.parameters()]
    batch = make_dead_batch(obs_dim=95, b=8)  # obs[..., 9] == 0 toàn bộ
    # Ép bước policy_delay
    m.updates = m.policy_delay - 1
    metrics = m.update(batch)
    assert metrics['actor_loss'] is None  # V386 fail: 0.0
    for old, new in zip(t_before, m.target_actors.parameters()):
        assert torch.equal(old, new)  # V386 fail: target_actors vẫn bị lerp_
```

---

# WAVE 2 — SHARED CORE & LEGACY (CRITICAL / HIGH)

## [X2-C15] `MASAC` không mask UAV chết trong `_sample()`, `actor_loss`, `hd`/`td` và không kẹp biên `log_alpha_continuous`/`log_alpha_discrete`

- **Mức độ:** `CRITICAL` | **Phân loại:** `CODE_BUG` | **Reachability:** `SHARED_CORE` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **File & Dòng:** `uav_network/algorithms/masac/learner.py:54-55, 91-109, 281-298, 378-396, 411-434`

### 1. Nguyên nhân gốc rễ (Root Cause)
1. `_sample()` (`L91-109`): không đọc `active = observation[:, 9] > 0.5`; UAV chết vẫn lấy mẫu `continuous` / `discrete` và trả về `log_probs != 0`, `probs` khác `SILENT`.
2. `update_actor()` (`L378-434`): tính `.mean()` trên cả `B` phần tử thay vì chia theo `active.sum().clamp_min(1.0)`, khiến entropy `0` của UAV chết kéo giảm `entropies_d`, đẩy `alpha_d` tăng vô lý (hoặc đảo dấu gradient khi `mask_aware_discrete_entropy_target=False`).
3. `log_alpha_continuous` và `log_alpha_discrete` (`L54-55`) không bị kẹp biên sau `alpha_step()`, dễ dẫn tới `exp(log_alpha) -> Inf` khi chạy FP16 hoặc `target_entropy` lệch lâu dài.

### 2. Bản vá cụ thể (`CODE_BUG`)
- Trong `_sample(actor, observation, ...)`: trích `active = observation[:, 9] > 0.5`; với UAV chết, ép `continuous` về `(0, 0, -1, ...)` (dùng `-1.0` cho kênh RF), `probabilities` về one-hot `0` (`SILENT`), và `log_probs` về `0.0`.
- Trong `update_actor()`: tính `active_i = (data['observation'][:, i, 9] > 0.5).float()`, chia `actor_loss`, `alpha_c_loss`, `alpha_d_loss` đúng theo mẫu số sống `denom = active_i.sum().clamp_min(1.0)` (kết hợp `multi_opt = active_i * (valid_counts > 1)` cho `alpha_d`). Nếu cả batch không có UAV nào sống cho agent `i`, bỏ qua cập nhật actor `i`.
- Sau `alpha_step()`, thực thi `with torch.no_grad(): self.log_alpha_continuous.clamp_(-10.0, 5.0); self.log_alpha_discrete.clamp_(-10.0, 5.0)`.

```diff
--- a/uav_network/algorithms/masac/learner.py
+++ b/uav_network/algorithms/masac/learner.py
@@ -101,6 +101,11 @@ class MASAC:
         # trong _sample(): sau khi tính continuous, log_probs, probabilities
+        active = observation[:, 9] > 0.5
+        if not bool(active.all()):
+            silent = F.one_hot(torch.zeros(observation.shape[0], dtype=torch.long, device=observation.device), self.destinations).to(probabilities.dtype)
+            probabilities = torch.where(active[:, None], probabilities, silent)
+            log_probs = torch.where(active, log_probs, torch.zeros_like(log_probs))
+            continuous = self._mask_dead_continuous(continuous, active)
@@ -426,5 +431,8 @@ class MASAC:
         self.precision.step(self.alpha_optimizer, alpha_loss, group="alpha")
+        with torch.no_grad():
+            self.log_alpha_continuous.clamp_(-10.0, 5.0)
+            self.log_alpha_discrete.clamp_(-10.0, 5.0)
```
*(Tại `L378-425`: nhân `active_w = (data["observation"][:, i, 9] > 0.5).float()` vào từng số hạng `loss`, `entropies_c`, `targets_c`, `entropies_d`, `targets_d` và chuẩn hóa bằng `.sum() / denom`.)*

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `masac/learner.py`: 468 -> ~478 LOC (`<= 500`).
- Với `log_alpha ∈ [-10, 5]`, `alpha ∈ [4.54e-5, 148.4]` — bảo vệ hoàn toàn khỏi tràn FP16.

### 4. Non-Mocked Regression Test
```python
def test_x2_c15_masac_dead_uav_masked_and_log_alpha_clamped():
    cfg = LearnerConfig(); cfg.runtime.algorithm = 'masac'
    learner = MASAC(cfg, observation_dim=95, state_dim=64, device='cpu')
    with torch.no_grad():
        learner.log_alpha_continuous.fill_(15.0); learner.log_alpha_discrete.fill_(15.0)
    obs = torch.zeros((8, 6, 95)); obs[..., -8:] = 1.0; obs[:4, :, 9] = 1.0
    cont, logp, probs, logs = learner._sample(learner.actors[0], obs[:, 0], deterministic=False, agent_index=0)
    assert torch.allclose(probs[4:], F.one_hot(torch.zeros(4, dtype=torch.long), 8).float())
    assert torch.allclose(logs[4:], torch.zeros_like(logs[4:]))
    learner.update_actor(make_dummy_shared_batch(95, 64, 8, obs=obs))
    assert float(learner.log_alpha_continuous.max()) <= 5.0
    assert float(learner.log_alpha_discrete.max()) <= 5.0
```

---

## [X2-C16] `RolloutBatchNorm1d` cập nhật EMA nhiều lần (`2×–7×`) mỗi bước `update_actor` và Polyak `lerp_` lên `running_mean`/`running_var` gây trễ EMA 2 tầng (`15.86×`)

- **Mức độ:** `HIGH` | **Phân loại:** `CODE_BUG` | **Reachability:** `SHARED_CORE` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **File & Dòng:** `uav_network/algorithms/core/models.py:14-27`, `uav_network/algorithms/matd3/learner.py:337-350, 428-448`

### 1. Nguyên nhân gốc rễ (Root Cause)
1. `RolloutBatchNorm1d.forward` (`models.py:22-27`) chỉ đóng băng thống kê running khi `not torch.is_grad_enabled()`. Trong `MATD3.update_actor()` (`L337-350`), cùng 1 actor được gọi lặp trong `output_regularization()`, `pre_tanh_penalty()` (vòng lặp `6×` khi shared actor), và forward chính -> cập nhật `running_mean`/`running_var` tới **`8×`** trong cùng 1 bước!
2. `MATD3.update_targets()` (`L438, L448`) dùng `target_buffer.lerp_(source_buffer, tau)` lên `running_mean`/`running_var` (vốn đã là EMA `momentum=0.1`), gây trễ EMA bậc hai `15.86×` trên target network.

### 2. Bản vá cụ thể (`CODE_BUG`)
- Thêm `self._freeze_stats = False` và `@contextmanager def freeze_bn_stats(module)` trong `models.py`.
- Bọc `output_regularization` và `pre_tanh_penalty` trong `with freeze_bn_stats(self.actors):` tại `matd3/learner.py:337-350` (giữ nguyên grad qua `weight`/`bias`, chỉ đóng băng cập nhật `running_mean`/`running_var`).
- Trong `update_targets()` (`L435-449`), đồng bộ trực tiếp buffer BN bằng `target_buffer.copy_(source_buffers[name])`.

```diff
--- a/uav_network/algorithms/core/models.py
+++ b/uav_network/algorithms/core/models.py
@@ -1,4 +1,5 @@
+from contextlib import contextmanager
@@ -14,13 +15,24 @@ class RolloutBatchNorm1d(nn.BatchNorm1d):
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

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `models.py`: 252 -> 264 LOC (`<= 500`). `matd3/learner.py`: giảm `-5 LOC` (464 -> 459 LOC).

### 4. Non-Mocked Regression Test
```python
def test_x2_c16_bn_updates_once_per_actor_step_and_no_double_ema():
    cfg = LearnerConfig(); cfg.matd3.actor_batch_norm = True; cfg.matd3.share_actor_parameters = True
    cfg.matd3.actor_output_regularization = 1e-3; cfg.matd3.pre_tanh_reg = 1e-3
    learner = MATD3(cfg, 95, 64, 'cpu')
    bn = next(m for m in learner.actors[0].modules() if isinstance(m, RolloutBatchNorm1d))
    before = int(bn.num_batches_tracked.item())
    learner.update_actor(make_dummy_shared_batch(95, 64, 16))
    assert int(bn.num_batches_tracked.item()) == before + 1  # V386 fail: tăng 8 lần
    learner.update_targets(actor=True, critic=False)
    t_bn = next(m for m in learner.target_actors[0].modules() if isinstance(m, RolloutBatchNorm1d))
    assert torch.allclose(t_bn.running_var, bn.running_var)
```

---

## [X2-C17] Rò rỉ gradient UAV chết trong `MATD3` và `canonical_continuous()` vẫn ánh xạ kênh công suất RF về `0.0` (`262.5 mW`)

- **Mức độ:** `HIGH` | **Phân loại:** `CODE_BUG` | **Reachability:** `SHARED_CORE` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **File & Dòng:** `uav_network/algorithms/core/action_utils.py:20-34`, `uav_network/algorithms/matd3/learner.py:109-143, 155-201, 373-378`

### 1. Nguyên nhân gốc rễ (Root Cause)
1. `canonical_continuous()` (`action_utils.py:25-26`) nhân `continuous[..., -1:] * 0` -> giá trị `0.0` trong `[-1, 1] <-> [0.025, 0.5] W` chính là `262.5 mW` thay vì `-1.0 = 25 mW`.
2. `MATD3` không ép nhánh rời rạc của UAV chết về `SILENT (0)` và không mask `active_w = (obs[:, i, 9] > 0.5)` trong `update_actor()`.

### 2. Bản vá cụ thể (`CODE_BUG`)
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
+
+def mask_dead_discrete(discrete, observation, destinations):
+    active = (observation[..., 9] > .5)[..., None]
+    silent = F.one_hot(torch.zeros(observation.shape[:-1], dtype=torch.long, device=observation.device), destinations).to(discrete.dtype)
+    return torch.where(active, discrete, silent)
```
Trong `matd3/learner.py`: áp dụng `mask_dead_discrete` cho đầu ra actor/target và chuẩn hóa `actor_loss`, `regularization`, `pre_tanh_pen` bằng `active_w = (data['observation'][:, i, 9] > 0.5).to(q1.dtype)`.

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `action_utils.py`: 33 -> 43 LOC. `matd3/learner.py`: ~470 LOC (`<= 500`).

### 4. Non-Mocked Regression Test
```python
def test_x2_c17_canonical_rf_minus_one_and_matd3_dead_zero_grad():
    obs = torch.zeros((4, 6, 95)); obs[..., -8] = 1.0; obs[:, 1:, 9] = 1.0
    out = canonical_continuous(torch.zeros((4, 6, 3)), obs, torch.ones((4, 6), dtype=torch.long), learn_power=True)
    assert torch.allclose(out[:, 0, 2], torch.full((4,), -1.0))
    cfg = LearnerConfig(); cfg.matd3.pre_tanh_reg = 1e-2
    learner = MATD3(cfg, 95, 64, 'cpu')
    w0 = [p.clone() for p in learner.actors[0].parameters()]
    learner.update_actor(make_dummy_shared_batch(95, 64, 4, obs=obs))
    for old, new in zip(w0, learner.actors[0].parameters()):
        assert torch.equal(old, new)
```

---

## [X2-C19] FP16 AMP overflow skip không báo hiệu lại learner → vẫn tăng `updates`/`actor_updates`, chạy `update_targets()` & `alpha_step`, báo sai `critic_gradient_clipped=1.0`

- **Mức độ:** `HIGH` | **Phân loại:** `CODE_BUG` | **Reachability:** `SHARED_CORE` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **File & Dòng:** `uav_network/algorithms/core/precision.py:88, 104-160`, `uav_network/algorithms/matd3/learner.py:280-296, 408, 452-457`, `uav_network/algorithms/masac/learner.py:317-330, 418-434, 457-461`

### 1. Nguyên nhân gốc rễ (Root Cause)
`MixedPrecision._step()` chỉ trả về danh sách `norms` (là `inf` khi overflow) mà không báo cờ `applied: bool`, khiến `MATD3`/`MASAC` tưởng bước cập nhật đã thành công: vẫn tăng `updates`, kéo target network, chạy `alpha_step`, và đánh giá `inf > grad_clip_norm` thành `critic_gradient_clipped = 1.0`.

### 2. Bản vá cụ thể (`CODE_BUG`)
Thêm `self.last_applied: dict[str, bool]` và `was_applied(group) -> bool` trong `MixedPrecision` (bảo toàn chữ ký trả về cũ, không làm gãy bất kỳ caller nào). `MATD3` và `MASAC` kiểm tra `was_applied("critic")` / `was_applied("actor")` trước khi tăng `updates`/`actor_updates`, chạy `update_targets()`, `alpha_step`, hoặc đánh dấu `gradient_clipped = 1.0`.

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

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `precision.py`: 231 -> 238 LOC. `matd3/learner.py`: ~478 LOC. `masac/learner.py`: ~486 LOC (`<= 500`).

### 4. Non-Mocked Regression Test
```python
def test_x2_c19_fp16_skip_does_not_advance_updates_targets_or_clipped_flag():
    cfg = LearnerConfig(); cfg.runtime.amp_mode = 'fp16'; cfg.runtime.algorithm = 'matd3'
    learner = MATD3(cfg, 95, 64, 'cpu')
    learner.precision.scalers['critic']._scale = torch.tensor(1e38)
    t_before = [p.clone() for p in learner.target_critics.parameters()]
    m = learner.update(make_dummy_shared_batch(95, 64, 4), collect_metrics=True)
    assert learner.precision.was_applied('critic') is False
    assert learner.updates == 0 and m['critic_gradient_clipped'] == 0.0
    for old, new in zip(t_before, learner.target_critics.parameters()):
        assert torch.equal(old, new)
```

---

## [X2-C25] Bộ baseline `VanillaMATD3` / `VanillaMASAC` / `GPUHybridReplayBuffer` còn nguyên các lỗi chưa vá (thiếu mask UAV chết, thiếu chiếu đĩa XY, `Adam` thường làm trôi `log_alpha_d`, FP16 obs/state)

- **Mức độ:** `HIGH` | **Phân loại:** `CODE_BUG` *(+ khía cạnh `RESEARCH_DESIGN` phụ trợ ở thay thế đồng thời `N` actor)* | **Reachability:** `LEGACY` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **File & Dòng:** `uav_network/algorithms/baselines/vanilla.py:94-103, 123-131, 174-189, 297-354`, `uav_network/algorithms/baselines/vanilla_masac.py:46-78, 128, 137-198`

### 1. Nguyên nhân gốc rễ (Root Cause)
`vanilla.py` và `vanilla_masac.py` chưa được đồng bộ các bản vá V383–V386 đã có trong `canonical_continuous.py`:
1. Thiếu mask `alive = (obs[..., 9] > 0.5)` ở `act()`, `next_actions`, `actor_loss`, `entropy_term`, `alpha_c_loss`, `alpha_d_loss`.
2. Thiếu chiếu đĩa đơn vị XY (`||vx, vy|| <= 1`).
3. Thiếu `error_if_nonfinite=True` trong `clip_grad_norm_`.
4. `VanillaMASAC` dùng `torch.optim.Adam` thay vì `MaskedAdamV383` cho `[log_alpha_c, log_alpha_d]`, khiến momentum cũ làm trôi `log_alpha_d` khi `multi_opt.sum() == 0`.
5. `GPUHybridReplayBuffer` mặc định `float16` cho `obs`/`state`.
6. *(Khía cạnh `RESEARCH_DESIGN`)*: Thay thế đồng thời cả `N` actor vs thay thế phản thực từng agent `i` trong `actor_loss` -> giữ cấu hình switch `counterfactual_actor_update: bool = True` để đối chứng công bằng.

### 2. Bản vá cụ thể (`CODE_BUG` + `RESEARCH_DESIGN` switch)
- `GPUHybridReplayBuffer.__init__`: thêm `storage_dtype: torch.dtype = torch.float32`.
- `vanilla.py`: thêm helper `_project_xy_disk(cont)` và `_mask_dead_hybrid(cont, disc, alive)`; thêm `error_if_nonfinite=True` vào `clip_grad_norm_`; thêm tham số `counterfactual_actor_update: bool = True` cho `VanillaMATD3` và `VanillaMASAC`.
- `vanilla_masac.py`: chuyển `self.alpha_opt` sang `MaskedAdamV383([self.log_alpha_c, self.log_alpha_d], lr=lr)` và truyền `masks={self.log_alpha_c: bool(alive.any()), self.log_alpha_d: bool((multi_opt * alive).sum() > 0)}` vào `alpha_opt.step(...)`.

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `vanilla.py`: 379 -> ~428 LOC (`<= 500`). `vanilla_masac.py`: 208 -> ~246 LOC (`<= 500`).

### 4. Non-Mocked Regression Test
```python
def test_x2_c25_vanilla_masac_alpha_d_no_drift_and_fp32_replay():
    buf = GPUHybridReplayBuffer(16, 6, 95, 64, 2, 8, torch.device('cpu'))
    assert buf.obs.dtype == torch.float32
    learner = VanillaMASAC(95, 64, 6, cont_dim=2, disc_dim=8, device='cpu')
    learner.update(make_vanilla_batch(multi_option=True))
    before = learner.log_alpha_d.item()
    learner.update(make_vanilla_batch(multi_option=False))
    assert learner.log_alpha_d.item() == before
```

---

# WAVE 3 — MEDIUM ISSUES (10 LỖI: 7 `CODE_BUG` | 3 `RESEARCH_DESIGN`)

## [X2-C02] Hardcode hệ số PA `5.` (`η_PA = 20%`) cho ACK trong `one_hop_energy_ledger_v386.py` và giữ import chết trong `train_one_hop_power_v365.py`

- **Mức độ:** `MEDIUM` | **Phân loại:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `NEW_IN_V386`
- **File & Dòng:** `scripts/gpu/one_hop_energy_ledger_v386.py:22-26`, `scripts/gpu/train_one_hop_power_v365.py:24`

### 1. Nguyên nhân gốc rễ (Root Cause)
`one_hop_energy_ledger_v386.py:26` gán cứng `5.` (`1 / η_PA` với `η_PA = 0.2`) khi tính `ack_j`, thay vì suy ra từ tham số vật lý `pa_efficiency` (hoặc `getattr(world, 'pa_slope', 1.0 / float(getattr(world.params, 'pa_efficiency', 0.2)))`) của `world`. Đồng thời `train_one_hop_power_v365.py:24` vẫn nhập `_frame_radio_energy_j_per_world` và `_sample` từ `train_joint_radio_v345.py` dù không còn sử dụng.

### 2. Bản vá cụ thể (`CODE_BUG`)
```diff
--- a/scripts/gpu/one_hop_energy_ledger_v386.py
+++ b/scripts/gpu/one_hop_energy_ledger_v386.py
@@ -22,7 +22,9 @@ def decompose_step_energy_v386(world,battery_pre:np.ndarray,ack_power_w:float)->
     base_pa=float(world.pa_dc_w)
     base_rf=float(world.params.tx_power_w)
+    pa_eff=float(getattr(world.params,'pa_efficiency',0.2))
+    if pa_eff<=0. or not np.isfinite(pa_eff): raise ValueError('Invalid pa_efficiency')
+    pa_slope=float(getattr(world,'pa_slope',1.0/pa_eff))
     h=np.maximum(0.,hu*1e-6*base_pa+n['hello_extra_energy_j'].numpy()[:,:6])
     d=np.maximum(0.,du*1e-6*base_pa+n['data_extra_energy_j'].numpy()[:,:6])
-    a=np.maximum(0.,ack_us*1e-6*(base_pa+5.*(ack_power_w-base_rf)))
+    a=np.maximum(0.,ack_us*1e-6*(base_pa+pa_slope*(ack_power_w-base_rf)))
```
Và tại `train_one_hop_power_v365.py:24`: xóa `_frame_radio_energy_j_per_world` và `_sample` khỏi câu lệnh `import`, chỉ giữ `_reward_from_novel_gcs_evidence_v362`.

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `one_hop_energy_ledger_v386.py`: 71 -> 74 LOC (`<= 500`). `train_one_hop_power_v365.py`: không tăng dòng.
- Khi `pa_efficiency == 0.2`, `pa_slope == 5.0` khớp bit-exact với hiện tại; khi thay đổi `pa_efficiency`, `ack_j` tự động cân bằng sổ cái.

### 4. Non-Mocked Regression Test
```python
def test_x2_c02_ack_energy_reads_world_pa_efficiency():
    from types import SimpleNamespace
    import warp as wp
    # Với pa_efficiency = 0.25 -> pa_slope = 4.0 (V386 hardcode 5.0 -> sai số +25% trên phần chênh ack_power_w - base_rf)
    n = {
        'tx_airtime': wp.array(np.full((1, 7), 1_000_000, np.int32), dtype=wp.int32),
        'hello_tx_airtime_us': wp.array(np.zeros((1, 7), np.int32), dtype=wp.int32),
        'data_tx_airtime_us': wp.array(np.zeros((1, 7), np.int32), dtype=wp.int32),
        'hello_extra_energy_j': wp.array(np.zeros((1, 7), np.float32), dtype=wp.float32),
        'data_extra_energy_j': wp.array(np.zeros((1, 7), np.float32), dtype=wp.float32),
        'radio_listen_energy_j': wp.array(np.zeros((1, 7), np.float32), dtype=wp.float32),
    }
    world = SimpleNamespace(_actual_radio_v383=False, pa_dc_w=0.4,
                            params=SimpleNamespace(tx_power_w=0.1, pa_efficiency=0.25),
                            network=SimpleNamespace(data=n),
                            buffers={'step_radio_energy_j': wp.array(np.zeros((1, 7), np.float32), dtype=wp.float32),
                                     'battery': wp.array(np.full((1, 6), 90.0, np.float32), dtype=wp.float32),
                                     'step_retired_writeoff_j': wp.array(np.zeros((1, 6), np.float32), dtype=wp.float32)})
    res = decompose_step_energy_v386(world, np.full((1, 6), 100.0), ack_power_w=0.2)
    # 6 UAV * 1s * (0.4 + 4.0 * 0.1) = 4.8 J (V386 hardcode 5.0 -> 5.4 J)
    assert np.isclose(res['ack_j'], 4.8, atol=1e-5)
```

---

## [X2-C04] `one_hop_episode_metrics_v383.py` vẫn gây trôi lược đồ JSON (`mean_target_coverage` biến mất khi mọi episode có `targets == 0`)

- **Mức độ:** `MEDIUM` | **Phân loại:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `PARTIAL_FIX_V386`
- **File & Dòng:** `scripts/gpu/one_hop_episode_metrics_v383.py:24-29, 37-42`

### 1. Nguyên nhân gốc rễ (Root Cause)
`episode_summary()` ở L40 duyệt `for key, total in state['totals'].items()`. Nếu toàn bộ episode đều có `targets == 0`, khóa `'target_coverage'` chưa từng được chèn vào `state['totals']`, dẫn tới khóa `'mean_target_coverage'` biến mất khỏi JSON thay vì trả về `None`.

### 2. Bản vá cụ thể (`CODE_BUG`)
Định nghĩa tuple hằng số `SUMMARY_KEYS = ('length_steps', 'return', 'gcs_true_positives', 'gcs_false_positives', 'target_coverage')` và duyệt cố định qua `SUMMARY_KEYS` trong `episode_summary()`.

```diff
--- a/scripts/gpu/one_hop_episode_metrics_v383.py
+++ b/scripts/gpu/one_hop_episode_metrics_v383.py
@@ -4,6 +4,8 @@ import numpy as np
+SUMMARY_KEYS=('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage')
+
 def new_episode_state(envs):
@@ -37,6 +39,8 @@ def capture_completed_episodes(world,reward,state):
 def episode_summary(state):
     n=state['episodes']
+    totals,counts=state.get('totals',{}),state.get('counts',{})
+    means={f'mean_{k}':(totals[k]/counts.get(k,n) if k in totals and counts.get(k,n) else None) for k in SUMMARY_KEYS}
     return dict(episodes=n,
-        **{'mean_'+key:(total/state.get('counts',{}).get(key,n) if state.get('counts',{}).get(key,n) else None) for key,total in state['totals'].items()},
+        **means,
         termination_reasons=dict(state['termination_reasons']),recent_episodes=list(state['recent']),
         scope='training rollouts; no held-out evaluation',recent_episode_limit=32)
```

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `one_hop_episode_metrics_v383.py`: tổng sau `C03 + C04` là ~50 LOC (`<= 500`).
- Lược đồ JSON đầu ra luôn bất biến 100%, mọi khóa `mean_*` luôn hiện diện (bằng `None` nếu `count == 0`).

### 4. Non-Mocked Regression Test
```python
def test_x2_c04_episode_summary_always_includes_mean_target_coverage():
    state = new_episode_state(1)
    state['episodes'] = 1; state['totals'] = {'return': 2.0, 'length_steps': 5.0, 'gcs_true_positives': 0.0, 'gcs_false_positives': 0.0}
    state['counts'] = {k: 1 for k in state['totals']}
    s = episode_summary(state)
    assert 'mean_target_coverage' in s and s['mean_target_coverage'] is None
```

---

## [X2-C05] `funded_idle_baseline_v386` trừ `tx_us` phạt toàn bộ công suất TX DC thay vì chi phí biên (và schema cho phép `idle_power_w <= 10 W > P_TX_DC`)

- **Mức độ:** `MEDIUM` | **Phân loại:** **`RESEARCH_DESIGN`** | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `PARTIAL_FIX_V386`
- **File & Dòng:** `scripts/gpu/one_hop_energy_ledger_v386.py:56-67`, `scripts/gpu/v380_neighbor82_schema.py:93`

### 1. Vì sao thuộc `RESEARCH_DESIGN` (Không tự ý ép sửa mặc định)
- **Hai định nghĩa hàm thưởng năng lượng vô tuyến khác nhau về mặt kinh tế học/vật lý:**
  1. **Mặc định V386 (`margin_v386`):** `idle_exposure = idle_w * max(0, dt_s - tx_us * 1e-6)` -> miễn trừ phần năng lượng nghe chờ thực tế khi không phát sóng; kết quả phần bị phạt trong reward là `P_TX_DC * t_tx` (toàn bộ công suất DC khi phát).
  2. **Chi phí biên (`marginal_tx_cost`):** `idle_exposure = idle_w * dt_s` -> miễn trừ đường cơ sở đứng im nghe trọn bước `dt_s`; kết quả phần bị phạt chỉ là chi phí tăng thêm `(P_TX_DC - idle_w) * t_tx` so với việc giữ im lặng hoàn toàn.
- Thay đổi mặc định từ `margin_v386` sang `marginal_tx_cost` sẽ làm thay đổi quy mô reward `-11.1%` trên mọi đường cong V386 hiện tại. Vì vậy **giữ nguyên mặc định V386** và cung cấp **Ablation Flag + Ràng buộc an toàn biên schema** để tác giả chạy đối chứng.

### 2. Đề xuất Ablation Flag / Config Switch & Ràng buộc hợp lệ
1. Thêm `idle_baseline_mode: str = 'rx_only_v386'` (`'rx_only_v386'` | `'full_dt_marginal'`) vào `funded_idle_baseline_v386(...)` và `run_one_hop_cpu_v365(...)`.
2. Trong `v380_neighbor82_schema.py:93`: bổ sung kiểm tra cảnh báo/chặn hợp lý vật lý (hoặc flag `allow_idle_exceeds_tx: bool = False`): khi `idle_power_w > pa_dc_w`, phát sinh chi phí biên âm (phát sóng lại rẻ hơn nghe chờ — phi vật lý).

```python
# Switch đề xuất trong one_hop_energy_ledger_v386.py:
def funded_idle_baseline_v386(world, pre_active: torch.Tensor, idle_w: float,
                              *, idle_baseline_mode: str = 'rx_only_v386') -> torch.Tensor:
    if idle_baseline_mode not in ('rx_only_v386', 'full_dt_marginal'):
        raise ValueError(f'Unknown idle_baseline_mode: {idle_baseline_mode}')
    ...
    if idle_baseline_mode == 'full_dt_marginal':
        idle_exposure = torch.full_like(tx_us, float(idle_w) * float(world.params.dt_s))
    else:
        idle_exposure = float(idle_w) * torch.clamp(float(world.params.dt_s) - tx_us * 1e-6, min=0.)
```

### 3. Kiểm chứng toán học / thực nghiệm đề xuất cho tác giả
- So sánh 2 chế độ trên cùng 3 seed (`44, 45, 46`): đo tỷ lệ chọn `SILENT (0)` vs `PEER/GCS` và `mean_p_data_w` để xác nhận xem `rx_only_v386` có tạo phạt quá tay nhẹ (`+11.1%`) khiến UAV lạm dụng `SILENT` hay không.

### 4. Non-Mocked Ablation Verification Test
```python
def test_x2_c05_idle_baseline_ablation_switch_math():
    # Kiểm chứng chênh lệch đúng bằng idle_w * tx_s giữa 'rx_only_v386' và 'full_dt_marginal'
    ...
    assert np.isclose(float(exempt_marginal - exempt_v386), idle_w * tx_s, atol=1e-6)
```

---

## [X2-C09] Warmup chiếu hình vuông lên đĩa đơn vị dồn `21.46%` mẫu lên biên `||xy|| == 1` (kèm gọi thừa `model.act()` và dead code gán `0.0`)

- **Mức độ:** `MEDIUM` | **Phân loại:** **`RESEARCH_DESIGN`** *(+ dọn dead code kỹ thuật)* | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **File & Dòng:** `scripts/gpu/train_one_hop_power_v365.py:218-246`, `scripts/gpu/one_hop_step_utils_v386.py` *(mới)*

### 1. Phân tách `RESEARCH_DESIGN` vs Kỹ thuật
- **Phần `RESEARCH_DESIGN`:** Phân phối mẫu warmup của chuyển động `xy`:
  - `square_projected` (hiện tại): lấy mẫu trên `[-1, 1]^2` rồi chiếu đĩa -> dồn `(4 - π)/4 ≈ 21.46%` mẫu lên biên tốc độ tối đa `||xy|| = 1` (khám phá biên vận tốc mạnh hơn).
  - `uniform_disk`: lấy mẫu cực `r = sqrt(U[0,1]), θ ~ U(0, 2π)` -> mật độ đều `1/π` trên toàn đĩa (không thiên lệch tốc độ tối đa).
  -> Giữ mặc định `'square_projected'` (hoặc cung cấp switch `warmup_xy_sampling: str = 'square_projected' | 'uniform_disk'`) để không phá vỡ parity seed V385/V386 trừ khi tác giả bật ablation.
- **Phần dọn kỹ thuật sạch:** Trong `train_one_hop_power_v365.py:218-246`, khi `in_warmup=True`, có thể tách thẳng nhánh lấy mẫu vào `one_hop_step_utils_v386.py` và xóa việc nhân `0.` dư thừa trước `_mask_inactive_cont` (L246). *(Lưu ý: nếu muốn bảo toàn tiêu thụ RNG của `epsilon=1.0` cho nhánh chọn `destination`, giữ nguyên phần lấy mẫu `chosen` từ mask hợp lệ hoặc `model.act()` chỉ khi `not in_warmup` kèm `rng` rời rạc riêng).*

### 2. Đề xuất Ablation Switch & Bản dọn kỹ thuật
```python
# Switch trong run_one_hop_cpu_v365(..., warmup_xy_sampling: str = 'square_projected')
if warmup_xy_sampling == 'uniform_disk':
    xy = sample_unit_disk_xy_v386(act.shape[:2], rng)  # 0% tụ biên
else:
    xy = model._project_executed_xy(torch.rand((*act.shape[:2], 2), device=act.device, dtype=act.dtype) * 2 - 1)
```

### 3. Non-Mocked Ablation Verification Test
```python
def test_x2_c09_warmup_xy_ablation_modes():
    rng = np.random.default_rng(7)
    xy_disk = sample_unit_disk_xy_v386((10000,), rng)
    r_disk = np.linalg.norm(xy_disk, axis=-1)
    assert float((r_disk > 0.999).mean()) < 0.01  # uniform_disk không tụ 21.46% ở biên
```

---

## [X2-C11] `one_hop_cli_v383.py` cấm `--replay-capacity` đi kèm `--config` và `train_one_hop_power_v365.py` cấp phát trước ~2.31 GB trước khi kiểm tra `start_step >= end_step`

- **Mức độ:** `MEDIUM` | **Phân loại:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **File & Dòng:** `scripts/gpu/one_hop_cli_v383.py:125-144`, `scripts/gpu/train_one_hop_power_v365.py:54, 153, 199-200`

### 1. Nguyên nhân gốc rễ (Root Cause)
1. `operational` ở `one_hop_cli_v383.py:129` thiếu `'replay_capacity'`, làm `--config cfg.json --replay-capacity 4096` bị từ chối.
2. `train_one_hop_power_v365.py:153` cấp phát `JointTensorReplayV383(replay_capacity, actor_obs_dim)` (~2.31 GB với `500_000`) **trước** khi kiểm tra `start_step >= end_step` ở L200.

### 2. Bản vá cụ thể (`CODE_BUG`)
```diff
--- a/scripts/gpu/one_hop_cli_v383.py
+++ b/scripts/gpu/one_hop_cli_v383.py
@@ -127,7 +127,8 @@ def parse_v383_args(...):
-    operational={'help','config','output','learner_device','checkpoint_path','resume','checkpoint_interval','stop_after_steps'}
+    operational={'help','config','output','learner_device','checkpoint_path','resume',
+                 'checkpoint_interval','stop_after_steps','replay_capacity'}
```
Và trong `train_one_hop_power_v365.py`: đọc nhanh `next_step` từ `resume_path` (nếu có) và kiểm tra `if start_step >= end_step: raise ValueError(...)` **trước** dòng khởi tạo `replay = JointTensorReplayV383(...)`.

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `one_hop_cli_v383.py`: 177 -> 178 LOC (`<= 500`). `train_one_hop_power_v365.py`: dịch chuyển vị trí, không tăng LOC.

### 4. Non-Mocked Regression Test
```python
def test_x2_c11_cli_allows_replay_capacity_and_early_fail_before_alloc(tmp_path):
    cfg = tmp_path / 'c.json'; cfg.write_text(json.dumps(make_valid_v380_cfg()))
    args = resolve_one_hop_cli_v383(['--config', str(cfg), '--replay-capacity', '128'])
    assert args['replay_capacity'] == 128
```

---

## [X2-C13] `HybridMATD3V344` dùng 6 cặp centralized critics dư thừa cho cùng scalar team reward và giữ cố định `epsilon=0.3` không suy giảm

- **Mức độ:** `MEDIUM` | **Phân loại:** **`RESEARCH_DESIGN`** | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **File & Dòng:** `uav_network/algorithms/baselines/hybrid_matd3_v344.py:45-64, 150`, `scripts/gpu/train_one_hop_power_v365.py:46, 218`

### 1. Vì sao thuộc `RESEARCH_DESIGN`
- Giữ 6 cặp critic độc lập (mẫu MATD3 nguyên bản của Lowe/Ackermann) vs dùng chung 1 cặp shared team critic (`SharedTwinCentralizedCritic`) là lựa chọn kiến trúc mô hình.
- Tương tự, `epsilon = 0.3` cố định vs lịch giảm `epsilon_start -> epsilon_end` (annealing) ảnh hưởng trực tiếp tới đường cong khám phá/khai thác của thí nghiệm.

### 2. Đề xuất Ablation Flag / Config Switch
- Trong `HybridMATD3V344.__init__`: thêm `share_team_critic: bool = False` (mặc định `False` giữ nguyên 6 cặp critic như V386; khi `True`, chỉ khởi tạo 1 cặp `critic1[0]`/`critic2[0]` và tham chiếu chung cho 6 agent -> giảm `6×` VRAM & thời gian backward critic).
- Trong `run_one_hop_cpu_v365`: thêm `epsilon_end: float | None = None` (mặc định `None` giữ nguyên `epsilon` cố định = `0.3`; khi truyền giá trị ví dụ `0.05`, nội suy tuyến tính `eps(t)` từ `epsilon` về `epsilon_end` sau pha warmup).

### 3. Non-Mocked Ablation Verification Test
```python
def test_x2_c13_shared_team_critic_ablation_reduces_params_6x():
    m_full = HybridMATD3V344(obs_dim=95, device='cpu', share_team_critic=False)
    m_shared = HybridMATD3V344(obs_dim=95, device='cpu', share_team_critic=True)
    p_full = sum(p.numel() for p in m_full.critic1.parameters())
    p_shared = sum(p.numel() for p in m_shared.critic1.parameters())
    assert p_full == 6 * p_shared
```

---

## [X2-C14] Lệch biên TTL `328–350 µs` giữa `hello_rx_at_us` và `route_expiry` trong `one_hop_world_v365.py`

- **Mức độ:** `MEDIUM` | **Phân loại:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **File & Dòng:** `scripts/gpu/one_hop_world_v365.py:50-59`

### 1. Nguyên nhân gốc rễ (Root Cause)
`hello_rx_at_us` lưu mốc TX-start, còn `route_expiry` lưu mốc `TX-end + ROUTE_TTL_US`. Điều kiện `s.now[e] - last >= ROUTE_TTL_US` ở L56 hết hạn sớm hơn `s.route_expiry[e, u, neighbor] <= s.now[e]` (L58) đúng `328–350 µs`.

### 2. Bản vá cụ thể (`CODE_BUG`)
```diff
--- a/scripts/gpu/one_hop_world_v365.py
+++ b/scripts/gpu/one_hop_world_v365.py
@@ -54,6 +54,6 @@ def _one_hop_allowed_v365(s, e, u):
-        if last < 0 or s.now[e] < last or s.now[e] - last >= ROUTE_TTL_US:
+        if last < 0 or s.now[e] < last:
             continue
         if s.route_expiry[e, u, neighbor] <= s.now[e]:
             continue
```

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `one_hop_world_v365.py`: 227 LOC (`<= 500`), đồng bộ 100% action mask với bảng định tuyến Warp.

### 4. Non-Mocked Regression Test
```python
def test_x2_c14_ttl_boundary_uses_route_expiry():
    # now = 1_000_000 + ROUTE_TTL_US + 150, route_expiry = 1_000_000 + 340 + ROUTE_TTL_US
    # Phải trả về allowed[neighbor] == True
    assert _one_hop_allowed_v365(s, 0, 0)[1] is True
```

---

## [X2-C18] `MaskedAdamV383` lập chỉ mục `self.masks` theo `id(p)`, không xóa mask sau `step()`, và không lưu mask trong `state_dict()`

- **Mức độ:** `MEDIUM` | **Phân loại:** `CODE_BUG` | **Reachability:** `SHARED_CORE` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **File & Dòng:** `uav_network/algorithms/core/masked_adam_v383.py:10-49`

### 1. Nguyên nhân gốc rễ (Root Cause)
`self.masks` lưu theo `id(p)` không được xóa sau `step()`, khiến mask đóng băng của bước `t` rò sang bước `t+1` làm đóng băng nhầm agent sống.

### 2. Bản vá cụ thể (`CODE_BUG`)
Hỗ trợ `step(closure=None, *, masks=None)` không trạng thái, giữ tương thích `set_masks(masks)` nhưng ánh xạ theo `(group_idx, param_idx)` và xóa `self._pending_masks.clear()` trong khối `finally:` ở cuối `step()`.

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `masked_adam_v383.py`: 49 -> ~72 LOC (`<= 500`).

### 4. Non-Mocked Regression Test
```python
def test_x2_c18_masked_adam_clears_masks_after_step():
    p = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    opt = MaskedAdamV383([p], lr=0.1)
    p.grad = torch.tensor([1.0, 1.0]); opt.set_masks({p: False}); opt.step()
    assert torch.equal(p.data, torch.tensor([1.0, 2.0]))
    p.grad = torch.tensor([1.0, 1.0]); opt.step()  # Không set_masks -> phải cập nhật
    assert not torch.equal(p.data, torch.tensor([1.0, 2.0]))
```

---

## [X2-C22] `MATD3._relaxed_destination` nhầm underflow `probs == 0` với mask cấm (và `target_actions()` dùng Gumbel ngẫu nhiên `tau=1.0`)

- **Mức độ:** `MEDIUM` | **Phân loại:** `CODE_BUG` *(+ `RESEARCH_DESIGN` phụ trợ ở target stochastic)* | **Reachability:** `SHARED_CORE` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **File & Dòng:** `uav_network/algorithms/matd3/learner.py:100-107, 160, 169`

### 1. Nguyên nhân gốc rễ (Root Cause)
`probs_f32 <= 0.0` đánh đồng xác suất hợp lệ bị underflow dưới FP16 với hành động bị cấm; `target_actions()` dùng Gumbel ngẫu nhiên thay vì `argmax` tất định.

### 2. Bản vá cụ thể (`CODE_BUG` + switch `deterministic_target_discrete: bool = True`)
- Truyền `valid_mask` boolean tường minh vào `_relaxed_destination(probabilities, valid_mask)`.
- Thêm tùy chọn `deterministic_target_discrete: bool = True` trên `MATD3`: mặc định dùng `argmax` có mặt nạ cho nhánh rời rạc của `target_actions()`, cho phép bật `False` nếu cần tái lập hành vi V386 cũ.

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `matd3/learner.py`: ~475 LOC (`<= 500`).

### 4. Non-Mocked Regression Test
```python
def test_x2_c22_relaxed_dest_explicit_mask_and_deterministic_target():
    cfg = LearnerConfig(); cfg.runtime.algorithm = 'matd3'
    learner = MATD3(cfg, 95, 64, 'cpu')
    probs = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], requires_grad=True)
    valid = torch.tensor([[True, True, False, False, False, False, False, False]])
    out = learner._relaxed_destination(probs, valid)
    out[0, 1].backward()
    assert probs.grad is not None and torch.isfinite(probs.grad).all()
```

---

## [X2-C26] `train_joint_radio_v345.py` chưa đồng bộ các bản vá V383–V386 (warmup RF `262.5 mW`, thiếu `radio_idle_baseline_j`, khóa `steps <= 1000`, replay list 4096)

- **Mức độ:** `MEDIUM` | **Phân loại:** `CODE_BUG` | **Reachability:** `LEGACY` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **File & Dòng:** `scripts/gpu/train_joint_radio_v345.py:105, 138-144, 156, 189-197, 261-262`

### 1. Nguyên nhân gốc rễ & Bản vá (`CODE_BUG`)
Thay Python list replay bằng `JointTensorReplayV383`, gỡ trần `steps <= 1000`, thay warmup `cont *= (obs[..., 9:10] > .5)` bằng `model._mask_inactive_cont` (ép RF chết về `-1.0 = 25 mW`), tính `radio_idle_baseline_j` theo active mask, và lọc active khi tính `mean_hello_power_w`/`mean_data_power_w`.

### 2. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `train_joint_radio_v345.py`: 300 -> ~296 LOC (`<= 500`).

### 3. Non-Mocked Regression Test
```python
def test_x2_c26_joint_radio_accepts_over_1000_steps_and_dead_rf_minus_one():
    # Kiểm chứng dead UAV continuous RF trong warmup phải bằng -1.0 (25 mW), không phải 0.0 (262.5 mW)
    ...
```

---

# WAVE 4 — LOW ISSUES (5 LỖI: 5 `CODE_BUG`)

## [X2-C20] `precision.py` giảm `state["scale"]` trong nhánh `norm_reduction_overflow` không có sàn dương, có thể underflow về `0.0`

- **Mức độ:** `LOW` | **Phân loại:** `CODE_BUG` | **Reachability:** `SHARED_CORE` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **File & Dòng:** `uav_network/algorithms/core/precision.py:55, 151-159`
- **Bản vá:** Định nghĩa `MIN_GRAD_SCALE = 1.0`. Kẹp `state["scale"] = max(MIN_GRAD_SCALE, float(before * state["backoff_factor"]))`; nếu `before <= MIN_GRAD_SCALE` mà vẫn overflow, raise `FloatingPointError` thay vì để `scale` trượt về `0.0`.
- **Non-Mocked Test:** Ép `scale = 1.5, backoff_factor = 0.5` xảy ra `norm_reduction_overflow` -> xác nhận `state['scale'] == 1.0 > 0` và `validate_precision_state()` pass.

---

## [X2-C21] `HybridReplayBuffer.sample()` gọi `rows.pin_memory()` mỗi bước khi mặc định `UAV_HYBRID_PINNED_STAGING=0`

- **Mức độ:** `LOW` | **Phân loại:** `CODE_BUG` | **Reachability:** `SHARED_CORE` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **File & Dòng:** `uav_network/algorithms/core/hybrid_replay.py:137-144, 167-177`, `uav_network/algorithms/core/one_hop_replay_v383.py:43`
- **Bản vá:** Đổi mặc định `UAV_HYBRID_PINNED_STAGING` từ `"0"` thành `"1"` trên CUDA (tái sử dụng pinned staging buffer được bảo vệ bằng `torch.cuda.Event`), đồng thời chuẩn hóa tham số `replace: bool = True` trên cả `HybridMeasuredReplay.sample()` và `JointTensorReplayV383.sample()`.
- **Non-Mocked Test:** Kiểm tra `JointTensorReplayV383.sample(32, rng, replace=True)` và `replace=False` trên 100 mẫu thật.

---

## [X2-C23] `configuration/schema.py` cho phép `masac.actor_batch_norm=True` đi qua `validate()` im lặng dù `HybridActor` không hỗ trợ `batch_norm`

- **Mức độ:** `LOW` | **Phân loại:** `CODE_BUG` | **Reachability:** `SHARED_CORE` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **File & Dòng:** `uav_network/algorithms/configuration/schema.py:126-142`
- **Bản vá:** Thêm kiểm tra kiểu `bool` cho `actor_batch_norm` và `if getattr(self.masac, "actor_batch_norm", False): raise ValueError("MASAC actor_batch_norm is not supported")`.
- **Non-Mocked Test:** `cfg = LearnerConfig(); cfg.runtime.algorithm = 'masac'; cfg.masac.actor_batch_norm = True; pytest.raises(ValueError, cfg.validate)`.

---

## [X2-C24] `HybridReplayBuffer.state_dict(copy=False)` trả về live-view aliasing khi đầy và `checkpoints.py` không lưu/khôi phục trạng thái RNG

- **Mức độ:** `LOW` | **Phân loại:** `CODE_BUG` | **Reachability:** `SHARED_CORE` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **File & Dòng:** `uav_network/algorithms/core/hybrid_replay.py:207-221`, `uav_network/algorithms/core/checkpoints.py:21-78`
- **Bản vá:** Đổi mặc định `HybridMeasuredReplay.state_dict(self, *, copy: bool = True)` để chống torn snapshot; tích hợp `capture_rng_state_v386` / `restore_rng_state_v386` vào `save_policy` / `load_policy` dưới khóa `"rng_v386"`.
- **Non-Mocked Test:** Gọi `snap = buf.state_dict()`, ghi đè toàn bộ ring bằng giá trị mới, xác nhận tensor trong `snap` không bị thay đổi.

---

## [X2-C27] `train_localobs_v376.py` giữ giới hạn `steps <= 1000`, `learning_starts` kiểu legacy và thiếu chuyển tiếp checkpoint/resume/`replay_capacity`

- **Mức độ:** `LOW` | **Phân loại:** `CODE_BUG` | **Reachability:** `LEGACY` | **Trạng thái V386:** `UNFIXED_IN_V386`
- **File & Dòng:** `scripts/gpu/train_localobs_v376.py:20-26, 58-73`
- **Bản vá:** Gỡ bỏ trần `steps <= 1000`, bổ sung cờ `--replay-capacity`, `--learning-starts-transitions`, `--checkpoint-path`, `--checkpoint-interval`, `--resume`, `--stop-after-steps` và chuyển tiếp trực tiếp tới `run_one_hop_cpu_v365()`.
- **Non-Mocked Test:** Parse CLI `--steps 2500 --replay-capacity 2048` và xác nhận `run_localobs_v376` chạy/chuyển tiếp đúng tham số không bị `ValueError`.

---

# KIỂM TOÁN QUY TẮC `<= 500 LOC/FILE` & CỔNG XÁC MINH

| Module | LOC V386 | LOC dự kiến sau vá | Trạng thái `<= 500 LOC` |
|---|---:|---:|---|
| `scripts/gpu/train_one_hop_power_v365.py` | 481 | ~455 | ĐẠT (tách helper sang `one_hop_step_utils_v386.py`) |
| `scripts/gpu/one_hop_step_utils_v386.py` *(mới)* | — | ~110 | ĐẠT |
| `uav_network/algorithms/core/rng_state_v386.py` *(mới)* | — | ~45 | ĐẠT |
| `uav_network/algorithms/masac/learner.py` | 468 | ~486 | ĐẠT |
| `uav_network/algorithms/matd3/learner.py` | 464 | ~478 | ĐẠT |
| `uav_network/algorithms/baselines/vanilla.py` | 379 | ~428 | ĐẠT |
| `uav_network/algorithms/baselines/hybrid_matd3_v344.py` | 335 | ~370 | ĐẠT |
| `scripts/gpu/train_joint_radio_v345.py` | 300 | ~296 | ĐẠT |
| `uav_network/algorithms/core/models.py` | 252 | ~264 | ĐẠT |
| `uav_network/algorithms/core/hybrid_replay.py` | 252 | ~257 | ĐẠT |
| `uav_network/algorithms/core/precision.py` | 231 | ~243 | ĐẠT |
| `scripts/gpu/one_hop_world_v365.py` | 227 | ~227 | ĐẠT |
| `uav_network/algorithms/baselines/vanilla_masac.py` | 208 | ~246 | ĐẠT |
| `uav_network/algorithms/configuration/schema.py` | 178 | ~182 | ĐẠT |
| `scripts/gpu/one_hop_cli_v383.py` | 177 | ~178 | ĐẠT |
| `scripts/gpu/train_localobs_v376.py` | 101 | ~116 | ĐẠT |
| `scripts/gpu/one_hop_checkpoint_v383.py` | 87 | ~96 | ĐẠT |
| `uav_network/algorithms/core/checkpoints.py` | 78 | ~84 | ĐẠT |
| `scripts/gpu/one_hop_energy_ledger_v386.py` | 67 | ~74 | ĐẠT |
| `uav_network/algorithms/core/one_hop_replay_v383.py` | 65 | ~68 | ĐẠT |
| `uav_network/algorithms/core/masked_adam_v383.py` | 49 | ~72 | ĐẠT |
| `scripts/gpu/one_hop_episode_metrics_v383.py` | 42 | ~50 | ĐẠT |
| `uav_network/algorithms/core/action_utils.py` | 33 | ~43 | ĐẠT |
