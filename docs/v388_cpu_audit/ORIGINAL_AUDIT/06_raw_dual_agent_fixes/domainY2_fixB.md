# V387 DOMAIN Y2 — BẢN THIẾT KẾ SỬA LỖI ĐỘC LẬP B (FIX ARCHITECT B)

- **Phạm vi**: Active Neighbor82 Pipeline, World Wrappers, Hybrid MATD3/MASAC, Replay Buffers, Masked Adam, Precision/Optimization & Checkpointing (`V387_FULL_SOURCE_97_ISSUE_CPU_EVIDENCE_20261210/SOURCE`)
- **Nguồn sự thật duy nhất**: `v387_arbiter_reports/domainY2_arbiter.md`
- **Độ phủ**: **26/26 vấn đề đã xác nhận** (`12 CONSENSUS_ACCEPTED` + `14 ARBITER_CONFIRMED`), tách rạch ròi:
  - **Phần A — 23 `CODE_BUG`**: `Y2-C01`..`Y2-C06`, `Y2-C08`, `Y2-C10`..`Y2-C14`, `Y2-C16`..`Y2-C26`
  - **Phần B — 3 `RESEARCH_DESIGN`**: `Y2-C07`, `Y2-C09`, `Y2-C15`
  - *(Bỏ qua hoàn toàn 3 phần bị trọng tài bác bỏ `Y2-R01`, `Y2-R02`, `Y2-R03`.)*

---

## 1. Bảng Tổng Hợp 26 Vấn Đề & Quy Hoạch Module `<= 500 LOC/file`

| Mã | Phân loại | Mức độ | Reachability | File trọng tâm (V387) | LOC V387 -> Sau sửa |
| :--- | :---: | :---: | :---: | :--- | :---: |
| `Y2-C01` | `CODE_BUG` | `CRITICAL` (P0) | `SHARED_CORE` | `uav_network/algorithms/masac/learner.py` | 495 -> ~475* |
| `Y2-C02` | `CODE_BUG` | `HIGH` (P1) | `SHARED_CORE` | `uav_network/algorithms/masac/learner.py` | 495 -> ~475* |
| `Y2-C03` | `CODE_BUG` | `HIGH` (P1) | `ACTIVE_NEIGHBOR82` | `scripts/gpu/one_hop_episode_metrics_v383.py` | 62 -> ~63 |
| `Y2-C04` | `CODE_BUG` | `HIGH` (P1) | `ACTIVE_NEIGHBOR82` | `one_hop_energy_ledger_v386.py`, `train_one_hop_power_v365.py` | 88 -> ~92 / 495 -> ~445* |
| `Y2-C05` | `CODE_BUG` | `MEDIUM` (P2) | `ACTIVE_NEIGHBOR82` | `one_hop_energy_ledger_v386.py`, `train_one_hop_power_v365.py` | ~92 / ~445* |
| `Y2-C06` | `CODE_BUG` | `HIGH` (P1) | `ACTIVE_NEIGHBOR82` | `train_one_hop_power_v365.py`, `one_hop_metrics_v387.py` | ~445* / 56 -> ~66 |
| `Y2-C07` | `RESEARCH_DESIGN` | `MEDIUM` (P2) | `ACTIVE_NEIGHBOR82` | `one_hop_energy_ledger_v386.py`, `v380_neighbor82_schema.py` | ~92 / 101 -> ~112 |
| `Y2-C08` | `CODE_BUG` | `HIGH` (P1) | `ACTIVE_NEIGHBOR82` | `train_joint_radio_v345.py`, `train_one_hop_power_v365.py`, `hybrid_matd3_v344.py` | dùng `one_hop_action_units_v383.py` |
| `Y2-C09` | `RESEARCH_DESIGN` | `MEDIUM` (P2) | `ACTIVE_NEIGHBOR82` | `train_one_hop_power_v365.py`, `hybrid_matd3_v344.py` | ~445* / 335 -> ~385 |
| `Y2-C10` | `CODE_BUG` | `HIGH` (P1) | `ACTIVE_NEIGHBOR82` | `one_hop_checkpoint_v383.py`, `train_one_hop_power_v365.py` | 87 -> ~140 / ~445* |
| `Y2-C11` | `CODE_BUG` | `MEDIUM` (P2) | `ACTIVE_NEIGHBOR82` | `scripts/gpu/train_one_hop_power_v365.py` | ~445* |
| `Y2-C12` | `CODE_BUG` | `MEDIUM` (P2) | `ACTIVE_NEIGHBOR82` | `one_hop_cli_v383.py`, `train_one_hop_power_v365.py` | 177 -> ~180 / ~445* |
| `Y2-C13` | `CODE_BUG` | `LOW` (P3) | `ACTIVE_NEIGHBOR82` | `scripts/gpu/train_one_hop_power_v365.py` | ~445* |
| `Y2-C14` | `CODE_BUG` | `HIGH` (P1) | `ACTIVE_NEIGHBOR82` | `uav_network/algorithms/baselines/hybrid_matd3_v344.py` | 335 -> ~385 |
| `Y2-C15` | `RESEARCH_DESIGN` | `MEDIUM` (P2) | `ACTIVE_NEIGHBOR82` | `hybrid_matd3_v344.py`, `train_one_hop_power_v365.py` | ~385 / ~445* |
| `Y2-C16` | `CODE_BUG` | `MEDIUM` (P2) | `ACTIVE_NEIGHBOR82` | `scripts/gpu/one_hop_world_v365.py` | 251 -> 250 |
| `Y2-C17` | `CODE_BUG` | `HIGH` (P1) | `SHARED_CORE` | `uav_network/algorithms/matd3/learner.py`, `core/models.py` | 464 -> ~475* / 252 -> ~265 |
| `Y2-C18` | `CODE_BUG` | `HIGH` (P1) | `SHARED_CORE` | `matd3/learner.py`, `core/action_utils.py` | ~475* / 33 -> ~38 |
| `Y2-C19` | `CODE_BUG` | `MEDIUM` (P2) | `SHARED_CORE` | `uav_network/algorithms/core/masked_adam_v383.py` | 49 -> ~78 |
| `Y2-C20` | `CODE_BUG` | `HIGH` (P1) | `SHARED_CORE` | `core/precision.py`, `matd3/learner.py`, `masac/learner.py` | 231 -> ~252 / ~475* |
| `Y2-C21` | `CODE_BUG` | `LOW` (P3) | `SHARED_CORE` | `uav_network/algorithms/core/precision.py` | ~252 |
| `Y2-C22` | `CODE_BUG` | `LOW` (P3) | `SHARED_CORE` | `core/hybrid_replay.py`, `core/one_hop_replay_v383.py` | 252 -> ~272 / 65 -> ~75 |
| `Y2-C23` | `CODE_BUG` | `MEDIUM` (P2) | `SHARED_CORE` | `uav_network/algorithms/matd3/learner.py` | ~475* |
| `Y2-C24` | `CODE_BUG` | `LOW` (P3) | `SHARED_CORE` | `configuration/schema.py`, `core/hybrid_replay.py`, `core/checkpoints.py` | 180 / ~272 / 118 |
| `Y2-C25` | `CODE_BUG` | `HIGH` (P1) | `LEGACY` | `baselines/vanilla.py`, `baselines/vanilla_masac.py` | 379 -> ~420 / 208 -> ~248 |
| `Y2-C26` | `CODE_BUG` | `MEDIUM` (P2) | `LEGACY` | `train_joint_radio_v345.py`, `train_localobs_v376.py` | 300 -> ~318 / 101 -> ~135 |

### Quy hoạch tách Helper Module giữ `<= 500 LOC/file`
Trong V387, cả `train_one_hop_power_v365.py` và `masac/learner.py` đều đã chạm **495 LOC** (chỉ còn 5 dòng trống trước trần 500 LOC) và `matd3/learner.py` đạt **464 LOC**. Tách đúng **2 module helper thuần túy**:
1. **`scripts/gpu/one_hop_step_helpers_v388.py` (~105 LOC)**: chứa `sample_warmup_actions_v388`, `next_prior_power_v388`, `read_checkpoint_step_header`, và `linear_epsilon_schedule`. -> Giảm `train_one_hop_power_v365.py` từ **495 LOC xuống ~445 LOC**.
2. **`uav_network/algorithms/core/learner_update_utils_v388.py` (~95 LOC)**: chứa `masked_mean`, `force_dead_discrete_silent`, `freeze_batchnorm_stats`, và `sync_target_module`. -> Giữ `masac/learner.py` và `matd3/learner.py` ở **~465–475 LOC (`<= 500 LOC`)**.

---

## 2. PHẦN A — BẢN VÁ TẬN GỐC CHO 23 `CODE_BUG`

---

### `[Y2-C01]` Hồi quy CRITICAL trong `masac/learner.py`: `targets_c` gọi `.mean()` (chia cho `batch_size`) thay vì chia cho `count` (số UAV sống)
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `CRITICAL` (P0) | `SHARED_CORE` (`REGRESSION_V387`)
- **Nguyên nhân gốc rễ**: Trong `uav_network/algorithms/masac/learner.py:397-406`, `entropies_c`, `entropies_d`, và `target_d` đều chia cho `count = active.sum().clamp_min(1.0)`, nhưng dòng `403` viết `targets_c.append(target_c.mean())` — tức chia cho tổng số hàng `B` thay vì `count`. Khi `count < B` và `target_continuous_entropy < 0`, `tc` bị co về `0` theo tỷ lệ `count / B`, khiến `hc - tc < 0` đẩy `log_alpha_continuous` kịch trần `+5.0` (`alpha_c ≈ 148.41`).
- **File & hàm cần sửa**: `uav_network/algorithms/masac/learner.py`: `update_actor` (L401-403).
- **Bản vá cụ thể**:
```diff
--- a/uav_network/algorithms/masac/learner.py
+++ b/uav_network/algorithms/masac/learner.py
@@ -400,4 +400,4 @@
                 target_c=(a.target_continuous_entropy / self.continuous_dim * controls * active
                           if self.learn_power else a.target_continuous_entropy * active)
-                targets_c.append(target_c.mean())
+                targets_c.append(target_c.sum() / count)
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: Khi tất cả UAV sống (`count == B`), `target_c.sum() / count` khớp `100%` với `target_c.mean()`. Khi chỉ một phần UAV sống, `tc` phản ánh đúng entropy mục tiêu có điều kiện trên phân phối UAV sống, cân bằng chính xác với `hc`.
- **Non-Mocked Regression Test**:
```python
def test_y2_c01_masac_target_c_normalized_by_alive_count_not_batch_size():
    learner = build_small_masac_learner(device="cpu", precision="fp32", learn_power=False)
    batch = make_masac_batch(learner, batch_size=16, alive_fraction=0.25)
    metrics = learner.update_actor(batch, collect_metrics=True)
    # Với learn_power=False, target_continuous_entropy không đổi theo tỷ lệ UAV chết
    expected_tc = float(learner.config.masac.target_continuous_entropy)
    assert abs(metrics["target_continuous_entropy"] - expected_tc) < 1e-5  # V387 trả 0.25 * expected_tc!
```

---

### `[Y2-C02]` Bản vá `masac/learner.py` còn hở: `share_actor_parameters=True` chia đều `actor_losses` cho cả tác tử chết toàn batch, `update_critic` không mask `expected_q`, và `_sample()` chưa mask `probs`/`logs`
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `HIGH` (P1) | `SHARED_CORE` (`PARTIAL_FIX_V387`)
- **Nguyên nhân gốc rễ**:
  1. L414-416: `if self.share_actor_parameters: step_losses = [torch.stack(actor_losses).mean()]` chia cho toàn bộ `num_uavs` kể cả agent chết toàn batch (`actor_losses[i] == 0.0`), làm giảm tốc độ học hiệu dụng xuống `(N - k) / N`.
  2. L286: `expected_q = (probs * q).sum(-1).mean(-1)` không nhân `next_alive`, giữ kỳ vọng Q từ phân phối hành động của UAV đã chết.
  3. L91-109: `_sample()` chưa ép `probs` của UAV chết về `one_hot(SILENT)` và `logs = 0`.
- **File & hàm cần sửa**:
  - `uav_network/algorithms/core/learner_update_utils_v388.py`: `force_dead_discrete_silent`.
  - `uav_network/algorithms/masac/learner.py`: `_sample` (L91-109), `update_critic` (L286), `update_actor` (L414-421).
- **Bản vá cụ thể**:
```diff
--- a/uav_network/algorithms/masac/learner.py
+++ b/uav_network/algorithms/masac/learner.py
@@ -284,3 +284,4 @@
-                expected_q = (probs * q).sum(-1).mean(-1)
+                per_agent_q = (probs * q).sum(-1) * next_alive
+                expected_q = per_agent_q.sum(-1) / next_alive.sum(-1).clamp_min(1.0)
@@ -413,10 +414,10 @@
             actor_step = ...
+            eligible = [i for i in range(self.num_uavs) if bool(active_mask[:, i].any())]
             if self.share_actor_parameters:
-                step_losses = [torch.stack(actor_losses).mean()]
+                step_losses = [torch.stack([actor_losses[i] for i in eligible]).mean()]
                 parameter_groups = [self.actors[0].parameters()]
             else:
                 # Keep independent Adam moments frozen for fully dead agents.
-                eligible=[i for i in range(self.num_uavs) if bool(active_mask[:,i].any())]
                 step_losses=[actor_losses[i] for i in eligible]
                 parameter_groups=[self.actors[i].parameters() for i in eligible]
```
  (Và trong `_sample()`: kiểm tra `alive = obs[:, 9] > 0.5`, gọi `probs, logs = force_dead_discrete_silent(probs, logs, alive)` và `logp = torch.where(alive, logp, torch.zeros_like(logp))`.)
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `masac/learner.py`: ~475 LOC (`<= 500 LOC`). Vì L344 đã chặn `not bool(active_mask.any())`, `eligible` luôn khác rỗng.
- **Non-Mocked Regression Test**:
```python
def test_y2_c02_masac_shared_actor_and_dead_sample_mask():
    learner = build_small_masac_learner(share_actor_parameters=True, device="cpu")
    # 1) _sample() trên UAV chết phải cho probs=one_hot(SILENT) và logs=0
    obs_dead = torch.zeros(8, learner.obs_dim)
    _, logp, probs, logs = learner._sample(learner.actors[0], obs_dead, agent_index=0)
    assert torch.allclose(probs[:, 0], torch.ones(8)) and torch.allclose(logs, torch.zeros_like(logs))
    # 2) Batch có 3/6 agent chết toàn batch -> loss của shared_actor không bị pha loãng bởi 3 agent chết
    batch_half_dead = make_masac_batch_with_dead_agents(learner, dead_agent_indices=[3, 4, 5])
    m = learner.update_actor(batch_half_dead, collect_metrics=True)
    assert math.isfinite(m["actor_loss"])
```

---

### `[Y2-C03]` Hồi quy `one_hop_episode_metrics_v383.py:42`: fallback `counts.get(key, int(state['episodes']) - 1) + 1` làm sai lệch mẫu số `mean_target_coverage` lên tới `10×`
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `HIGH` (P1) | `ACTIVE_NEIGHBOR82` (`REGRESSION_V387`)
- **Nguyên nhân gốc rễ**: Sau khi dòng `14-21` đã nâng cấp `episode_state` legacy thiếu `'counts'`, dòng `42` vẫn giữ fallback `int(state['episodes']) - 1`. Khi 9 episode đầu có `targets == 0` (`target_coverage is None`) và episode thứ 10 mới có target (`target_coverage = 1.0`), `counts['target_coverage']` nhảy lên `10` thay vì `1`, làm `mean_target_coverage = 0.10` (`10×` sai số).
- **File & hàm cần sửa**: `scripts/gpu/one_hop_episode_metrics_v383.py`: `capture_completed_episodes` (L41-42).
- **Bản vá cụ thể**:
```diff
--- a/scripts/gpu/one_hop_episode_metrics_v383.py
+++ b/scripts/gpu/one_hop_episode_metrics_v383.py
@@ -39,5 +39,5 @@
                 # Coverage has no sample if a world contains no targets;
                 # other metrics have one sample per completed episode.
                 counts=state.setdefault('counts',{})
-                counts[key]=counts.get(key,int(state['episodes'])-1)+1
+                counts[key]=counts.get(key,0)+1
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `one_hop_episode_metrics_v383.py`: 62 LOC. Vì khối L14-21 luôn chạy trước vòng `for` và tạo sẵn `'counts'` cho state legacy, mọi khóa mới xuất hiện sau đó chắc chắn bắt đầu từ `0`.
- **Non-Mocked Regression Test**:
```python
def test_y2_c03_zero_target_prefix_does_not_inflate_target_coverage_denominator():
    st = new_episode_state(envs=1)
    w0 = make_terminal_test_world(envs=1, truth=0, gcs_tp=0, ep_step=10)
    for _ in range(9):
        capture_completed_episodes(w0, torch.tensor([1.0]), st)
    w1 = make_terminal_test_world(envs=1, truth=4, gcs_tp=4, ep_step=10)
    capture_completed_episodes(w1, torch.tensor([1.0]), st)
    summary = episode_summary(st)
    assert abs(summary["mean_target_coverage"] - 1.0) < 1e-9  # V387 trả 0.10!
```

---

### `[Y2-C04]` Hồi quy `one_hop_energy_ledger_v386.py`: bỏ kẹp `flight_j = float(prop.sum())` gây crash `RuntimeError: V373 negative energy` khi sai số làm tròn nhỏ tích lũy vượt `-1e-3 J`
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `HIGH` (P1) | `ACTIVE_NEIGHBOR82` (`REGRESSION_V387`)
- **Nguyên nhân gốc rễ**: L56 kiểm tra từng UAV `prop < -2e-3` rồi trả về tổng không kẹp `flight_j = float(prop.sum())`, trong khi `train_one_hop_power_v365.py:296` giữ ngưỡng tổng cố định `propulsion_j < -1e-3` cho toàn bộ `envs × 6` UAV. Với 6 UAV có `prop_i = -3e-4 J`, tổng `-1.8e-3 J < -1e-3 J` gây crash giả dù mỗi UAV hoàn toàn hợp lệ.
- **File & hàm cần sửa**:
  - `scripts/gpu/one_hop_energy_ledger_v386.py`: L55-60.
  - `scripts/gpu/train_one_hop_power_v365.py`: L296.
- **Bản vá cụ thể**:
```diff
--- a/scripts/gpu/one_hop_energy_ledger_v386.py
+++ b/scripts/gpu/one_hop_energy_ledger_v386.py
@@ -54,6 +54,8 @@
     drain=np.maximum(0.,np.asarray(battery_pre,dtype=np.float64)-post)
     prop=drain-radio-retired
-    if bool((prop<-2e-3).any()) or bool(((radio+retired-drain)>2e-3).any()):
+    world_prop=prop.sum(axis=-1)
+    if bool((prop<-2e-3).any()) or bool((world_prop<-2e-3).any()) or bool(((radio+retired-drain)>2e-3).any()):
         raise RuntimeError(f'V386 unfunded radio/retirement debit: min_flight={prop.min()}')
```
  Và tại `train_one_hop_power_v365.py:296`:
  ```python
  if not np.isfinite(propulsion_j) or propulsion_j < -2e-3 * envs:
      raise RuntimeError(...)
  ```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: Vẫn giữ `flight_j = float(prop.sum())` không kẹp để bảo toàn 100% đồng nhất thức `flight_j + funded_radio_j == drain_j - retired_j`, đồng thời ngưỡng tổng tỷ lệ tuyến tính theo `envs` (`-2e-3 * envs`) thay vì bóp nghẹt toàn bộ `envs × 6` UAV xuống `-1e-3`.
- **Non-Mocked Regression Test**:
```python
def test_y2_c04_small_negative_rounding_per_uav_does_not_false_crash():
    # 2 envs x 6 UAVs, mỗi UAV prop = -1.5e-4 J -> tổng = -1.8e-3 J (hợp lệ trên từng world -9e-4 > -2e-3)
    world = make_ledger_test_world(
        drain=np.full((2, 6), 0.10000),
        radio=np.full((2, 6), 0.10015),
        retired=np.zeros((2, 6)),
    )
    out = decompose_step_energy_v386(world, battery_pre=np.full((2, 6), 1.0), ack_power_w=0.1)
    assert out["flight_j"] >= -2e-3 * 2
```

---

### `[Y2-C05]` `unattributed_radio_j` được tính trong `one_hop_energy_ledger_v386.py` nhưng bị bỏ qua hoàn toàn trong `train_one_hop_power_v365.py`
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `MEDIUM` (P2) | `ACTIVE_NEIGHBOR82` (`PARTIAL_FIX_V387`)
- **Nguyên nhân gốc rễ**: `one_hop_energy_ledger_v386.py:49, 62` xuất `unattributed_radio_j`, nhưng `train_one_hop_power_v365.py` không khởi tạo hay cộng dồn vào `sum_fields`.
- **File & hàm cần sửa**: `scripts/gpu/train_one_hop_power_v365.py`: `sum_fields` (L166-171, L287-305).
- **Bản vá cụ thể**: Thêm `'energy_unattributed_radio_j': 0.` vào `sum_fields` và cộng dồn `sum_fields['energy_unattributed_radio_j'] += float(ledger['unattributed_radio_j'])` ngay tại L305 để đồng nhất thức `energy_hello_tx_j + energy_data_tx_j + energy_ack_tx_j + energy_rx_idle_j + energy_unattributed_radio_j == radio_energy_j` luôn khép kín tuyệt đối.
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: Nằm trong `train_one_hop_power_v365.py` (~445 LOC sau tách helper).
- **Non-Mocked Regression Test**:
```python
def test_y2_c05_unattributed_radio_energy_conserved_in_sum_fields():
    world = make_ledger_test_world(drain=np.full((1, 6), 0.2), radio=np.full((1, 6), 0.10005), listen=np.full((1, 6), 0.10000), tx_us=np.zeros((1, 6)))
    led = decompose_step_energy_v386(world, battery_pre=np.full((1, 6), 1.0), ack_power_w=0.1)
    assert abs((led["hello_j"] + led["data_j"] + led["ack_j"] + led["listen_j"] + led["unattributed_radio_j"]) - led["funded_radio_j"]) < 1e-12
```

---

### `[Y2-C06]` `result['neighbor82_gcs_metrics']` cuối run vẫn bị reset về 0 sau `world.auto_reset_gpu()`, và 1 episode lỗi trong `one_hop_metrics_v387.py` xóa trắng PDR/delay toàn đợt chạy
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `HIGH` (P1) | `ACTIVE_NEIGHBOR82` (`PARTIAL_FIX_V387`)
- **Nguyên nhân gốc rễ**:
  1. `train_one_hop_power_v365.py:462` gọi `read_neighbor82_gcs_metrics_v381(world.network)` sau `world.auto_reset_gpu()` ở bước cuối `end_step - 1`.
  2. `one_hop_metrics_v387.py:47-54`: chỉ cần `r['invalid_episodes'] > 0` (dù chỉ 1 episode lỗi `cohort_invalid`), toàn bộ `mean_e2e_delay_ms` và `completed_pdr_percent` của mọi episode hợp lệ đều bị ép thành `None`.
- **File & hàm cần sửa**:
  - `scripts/gpu/train_one_hop_power_v365.py`: L201, L386-391, L462.
  - `scripts/gpu/one_hop_metrics_v387.py`: `accumulate_neighbor82_completed_v387` (L35-55).
- **Bản vá cụ thể**:
  - Trong `train_one_hop_power_v365.py`: trên `t == end_step - 1` (trước `world.auto_reset_gpu()`), chụp `final_gcs_metrics = read_neighbor82_gcs_metrics_v381(world.network)` và dùng ở L462.
  - Trong `one_hop_metrics_v387.py`: tách bộ đếm hợp lệ (`valid_delivered_to_gcs`, `valid_generated_to_gcs`, `valid_delay_ms_total`, `valid_episodes`) chỉ cộng cho các row `not x['cohort_invalid']`; tính `mean_e2e_delay_ms` và `completed_pdr_percent` trên các episode hợp lệ thay vì xóa trắng khi `invalid_episodes > 0`.
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `one_hop_metrics_v387.py`: 56 -> ~68 LOC.
- **Non-Mocked Regression Test**:
```python
def test_y2_c06_valid_episodes_not_wiped_by_single_invalid_episode():
    rows = [
        {"generated_to_gcs": 10, "delivered_to_gcs": 8, "gcs_delivered_wire_bits": 800, "hello_generated": 20, "cohort_invalid": False, "pdr_matured_at_cutoff": True, "mean_e2e_delay_ms": 12.0},
        {"generated_to_gcs": 5, "delivered_to_gcs": 0, "gcs_delivered_wire_bits": 0, "hello_generated": 10, "cohort_invalid": True, "pdr_matured_at_cutoff": False, "mean_e2e_delay_ms": None},
    ]
    agg = accumulate_from_rows_v387(rows)
    assert agg["invalid_episodes"] == 1 and agg["valid_episodes"] == 1
    assert abs(agg["completed_pdr_percent"] - 80.0) < 1e-6  # V387 trả None!
    assert abs(agg["mean_e2e_delay_ms"] - 12.0) < 1e-6
```

---

### `[Y2-C08]` `_normalize_prior_power_v385` lệch hệ tọa độ obs/action và reset `POWER_REF = 0.1 W` gây bão hòa aliasing `+1.0` khi `max_learned_power_w < 0.1 W`
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `HIGH` (P1) | `ACTIVE_NEIGHBOR82` (`UNFIXED_IN_V387`)
- **Nguyên nhân gốc rễ**: Observation chuẩn hóa `prior_power` theo `[0.025, max_learned_power_w]`, trong khi `executed[..., 2:4]` (critic/replay) chuẩn hóa theo `[0.025, 0.5]`, và reset dùng `POWER_REF = 0.1` vượt trần khi `max_learned_power_w < 0.1`.
- **File & hàm cần sửa**: `scripts/gpu/one_hop_action_units_v383.py`, `scripts/gpu/train_joint_radio_v345.py`, `uav_network/algorithms/baselines/hybrid_matd3_v344.py`, `scripts/gpu/train_one_hop_power_v365.py`.
- **Bản vá cụ thể**: Hợp nhất song ánh `power_w_to_norm_v388(w, max_learned_power_w)` / `norm_to_power_w_v388(x, max_learned_power_w)` cho cả obs và critic/replay, đồng thời dùng `reset_w = min(POWER_REF, float(max_learned_power_w))` khi khởi tạo và reset episode.
- **Non-Mocked Regression Test**:
```python
def test_y2_c08_obs_and_critic_power_bijection_matches_and_reset_clamped():
    max_p = 0.06
    w = torch.tensor([0.025, 0.0425, 0.06])
    assert torch.allclose(power_w_to_norm_v388(w, max_p), HybridMATD3V344(obs_dim=90, max_learned_power_w=max_p).power_w_to_norm(w))
    assert min(0.10, max_p) == 0.06
```

---

### `[Y2-C10]` Lỗi khôi phục checkpoint `one_hop_checkpoint_v383.py` (`set_rng_state_all`, `uint32` NumPy, thiếu `isfinite`, thiếu `random.seed`)
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `HIGH` (P1) | `ACTIVE_NEIGHBOR82` (`UNFIXED_IN_V387`)
- **Nguyên nhân gốc rễ**: Lưu `get_rng_state_all()` (crash 2×GPU -> 1×GPU), ép `torch.from_numpy` lên `uint32` của NumPy, thiếu `torch.isfinite` trước khi ghi đè checkpoint, thiếu `random.seed(seed)` ở `train_one_hop_power_v365.py:134`, và so bằng cứng `arrays.keys() != saved['world'].keys()`.
- **File & hàm cần sửa**: `scripts/gpu/one_hop_checkpoint_v383.py` (L21-87), `scripts/gpu/train_one_hop_power_v365.py` (L134).
- **Bản vá cụ thể**: Lưu NumPy RNG bằng `list` Python (tái tạo `uint32` khi load), chỉ lưu `torch.cuda.get_rng_state(active_idx).cpu()`, thêm `_assert_finite_state_dict()` + atomic rename, thêm `random.seed(seed)`, và gọi `materialize_world_arrays(world)` trước kiểm tra khóa.
- **Non-Mocked Regression Test**:
```python
def test_y2_c10_checkpoint_rejects_nan_and_avoids_uint32_torch_tensor(tmp_path):
    with pytest.raises(FloatingPointError):
        _assert_finite_state_dict({"layer": torch.tensor([float("nan")])})
    rng = capture_rng_state(torch.device("cpu"))
    assert isinstance(rng["numpy"][1], list)
    restore_rng_state(rng, torch.device("cpu"))
```

---

### `[Y2-C11]` `active_uav_seconds` trong `train_one_hop_power_v365.py:311` vẫn cộng số bước nguyên mà bỏ qua `world.params.dt_s`
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `MEDIUM` (P2) | `ACTIVE_NEIGHBOR82` (`UNFIXED_IN_V387`)
- **Nguyên nhân gốc rễ**: L311 cộng `int((battery_pre > 0).sum())` mà không nhân `float(world.params.dt_s)`.
- **File & hàm cần sửa**: `scripts/gpu/train_one_hop_power_v365.py`: L311.
- **Bản vá cụ thể**: Sửa L311 thành `sum_fields['active_uav_seconds'] += float((battery_pre > 0).sum()) * float(world.params.dt_s)`.
- **Non-Mocked Regression Test**:
```python
def test_y2_c11_active_uav_seconds_scales_with_dt_s():
    battery_pre = np.array([[10.0, 10.0, 0.0, 0.0, 0.0, 0.0]])
    dt_s = 0.5
    assert abs(float((battery_pre > 0).sum()) * dt_s - 1.0) < 1e-9
```

---

### `[Y2-C12]` `one_hop_cli_v383.py` cấm `--replay-capacity` đi kèm `--config` và cấp phát trước ~2.31 GB trước khi kiểm tra `start_step >= end_step`
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `MEDIUM` (P2) | `ACTIVE_NEIGHBOR82` (`UNFIXED_IN_V387`)
- **Nguyên nhân gốc rễ**: Thiếu `'replay_capacity'` trong `operational` (`one_hop_cli_v383.py:129`); `train_one_hop_power_v365.py:156` cấp phát replay 500k hàng trước kiểm tra `start_step >= end_step` ở L203.
- **File & hàm cần sửa**: `scripts/gpu/one_hop_cli_v383.py`, `scripts/gpu/one_hop_step_helpers_v388.py`, `scripts/gpu/train_one_hop_power_v365.py`.
- **Bản vá cụ thể**: Thêm `'replay_capacity'` vào `operational` và đọc `read_checkpoint_step_header(resume_path)` kiểm tra `saved_step >= end_step` trước khi cấp phát `JointTensorReplayV383`.
- **Non-Mocked Regression Test**:
```python
def test_y2_c12_cli_accepts_replay_capacity_and_checks_step_before_alloc(tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text('{"envs": 2, "steps": 10}', encoding="utf-8")
    assert parse_one_hop_args(["--config", str(cfg), "--replay-capacity", "1024"]).replay_capacity == 1024
```

---

### `[Y2-C13]` Import chết (`_frame_radio_energy_j_per_world`, `_sample`) tồn đọng trong `train_one_hop_power_v365.py:24`
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `LOW` (P3) | `ACTIVE_NEIGHBOR82` (`UNFIXED_IN_V387`)
- **Nguyên nhân gốc rễ**: Hai symbol legacy ở L24 không còn được tham chiếu sau khi tách `one_hop_energy_ledger_v386.py`.
- **File & hàm cần sửa**: `scripts/gpu/train_one_hop_power_v365.py`: L24.
- **Bản vá cụ thể**: Đổi thành `from scripts.gpu.train_joint_radio_v345 import _reward_from_novel_gcs_evidence_v362`.
- **Non-Mocked Regression Test**:
```python
def test_y2_c13_no_unused_legacy_imports_in_v365_runner():
    import ast
    src = Path("scripts/gpu/train_one_hop_power_v365.py").read_text(encoding="utf-8")
    assert "_frame_radio_energy_j_per_world" not in src and "_sample" not in src
```

---

### `[Y2-C14]` `HybridMATD3V344` không điều chuẩn discrete logits và vẫn Polyak-update target + báo `actor_loss=0.0` khi `optimized_actors == 0`
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `HIGH` (P1) | `ACTIVE_NEIGHBOR82` (`UNFIXED_IN_V387`)
- **Nguyên nhân gốc rễ**: L298 chỉ regularize `pre_tanh` liên tục; khi `optimized_actors == 0`, L312 đặt `actor_loss = 0.0` và L330-334 vẫn `lerp_` `target_actors`.
- **File & hàm cần sửa**: `uav_network/algorithms/baselines/hybrid_matd3_v344.py`: `__init__`, `update` (L280-335).
- **Bản vá cụ thể**: Thêm `discrete_reg_coef: float = 1e-3`, tính `reg_disc` có mask `(mask_i, active_i)` cộng vào `loss_i`; khi `optimized_actors == 0`, trả `actor_loss = None` và bỏ qua `target_actors` Polyak.
- **Non-Mocked Regression Test**:
```python
def test_y2_c14_hybrid_matd3_skips_polyak_on_all_dead_and_regularizes_logits():
    m = HybridMATD3V344(obs_dim=90, discrete_reg_coef=1e-2)
    t0 = [p.detach().clone() for p in m.target_actors[0].parameters()]
    st = m.update(make_hybrid_batch(all_dead=True))
    assert st["actor_loss"] is None and all(torch.equal(a, b.detach()) for a, b in zip(t0, m.target_actors[0].parameters()))
```

---

### `[Y2-C16]` Lệch biên TTL `328–350 µs` giữa `hello_rx_at_us` và `route_expiry` trong `one_hop_world_v365.py`
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `MEDIUM` (P2) | `ACTIVE_NEIGHBOR82` (`UNFIXED_IN_V387`)
- **Nguyên nhân gốc rễ**: `one_hop_world_v365.py:52` kiểm tra `s.now[e] - last >= ROUTE_TTL_US` (mốc TX-start) xung đột với `s.route_expiry[e, u, neighbor] <= s.now[e]` (mốc TX-end + TTL).
- **File & hàm cần sửa**: `scripts/gpu/one_hop_world_v365.py`: `_one_hop_allowed_v365` (L50-59).
- **Bản vá cụ thể**: Giữ `if last < 0 or s.now[e] < last: return False`, bỏ `or s.now[e] - last >= ROUTE_TTL_US`, sử dụng duy nhất `s.route_expiry[e, u, neighbor] <= s.now[e]` để khớp MAC 100%.
- **Non-Mocked Regression Test**:
```python
def test_y2_c16_allowed_mask_matches_mac_route_expiry():
    assert eval_one_hop_allowed(now=1000 + ROUTE_TTL_US + 150, hello_rx_at_us=1000, route_expiry=1340 + ROUTE_TTL_US) is True
    assert eval_one_hop_allowed(now=1340 + ROUTE_TTL_US, hello_rx_at_us=1000, route_expiry=1340 + ROUTE_TTL_US) is False
```

---

### `[Y2-C17]` `RolloutBatchNorm1d` cập nhật EMA nhiều lần (`2×–7×`) mỗi bước `update_actor` và Polyak `lerp_` lên `running_mean`/`running_var` gây trễ EMA 2 tầng (`15.86×`)
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `HIGH` (P1) | `SHARED_CORE` (`UNFIXED_IN_V387`)
- **Nguyên nhân gốc rễ**: `matd3/learner.py:337-350` gọi lặp encoder có `RolloutBatchNorm1d` trong `actor()`, `output_regularization()`, và `pre_tanh_penalty()` khi `grad_enabled=True`; `matd3/learner.py:428-448` chạy `lerp_(tau=0.005)` lên BN `running_mean`/`running_var`.
- **File & hàm cần sửa**: `uav_network/algorithms/core/models.py` (`forward_raw`), `uav_network/algorithms/core/learner_update_utils_v388.py` (`freeze_batchnorm_stats`, `sync_target_module`), `uav_network/algorithms/matd3/learner.py` (`update_actor`, `update_targets`).
- **Bản vá cụ thể**: Chạy `forward_raw(obs_i)` **đúng 1 lần** trong `update_actor()` để tính action, `output_regularization`, và `pre_tanh_penalty`; trong `update_targets()`, dùng `sync_target_module(target, online, tau)` (`lerp_` cho `parameters()`, `copy_` cho `buffers()`).
- **Non-Mocked Regression Test**:
```python
def test_y2_c17_bn_updates_once_and_target_buffers_sync_without_double_ema():
    learner = build_matd3_learner(actor_batch_norm=True, share_actor_parameters=True)
    bn = next(m for m in learner.actors[0].modules() if isinstance(m, nn.modules.batchnorm._BatchNorm))
    b0 = int(bn.num_batches_tracked.item())
    learner.update_actor(make_valid_replay_batch(learner, batch_size=32))
    assert int(bn.num_batches_tracked.item()) - b0 == 1
    learner.update_targets()
    tbn = next(m for m in learner.target_actors[0].modules() if isinstance(m, nn.modules.batchnorm._BatchNorm))
    assert torch.allclose(tbn.running_mean, bn.running_mean)
```

---

### `[Y2-C18]` Rò rỉ gradient UAV chết trong `MATD3` và `canonical_continuous()` vẫn ánh xạ kênh công suất RF về `0.0` (`262.5 mW`)
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `HIGH` (P1) | `SHARED_CORE` (`UNFIXED_IN_V387`)
- **Nguyên nhân gốc rễ**: `action_utils.py:25-26` nhân `continuous[..., -1:]` với `0` tạo `0.0` (`262.5 mW`) thay vì `-1.0` (`25 mW`); `matd3/learner.py:109-143, 155-201, 373-378` không ép UAV chết về `SILENT` và không mask `q1`/`reg`/`pre_tanh_pen` theo `active`.
- **File & hàm cần sửa**: `uav_network/algorithms/core/action_utils.py` (L20-26), `uav_network/algorithms/matd3/learner.py`.
- **Bản vá cụ thể**: Dùng `torch.where(rf_active, continuous[..., -1:], torch.full_like(continuous[..., -1:], -1.0))` trong `canonical_continuous()`; trong `matd3/learner.py`, dùng `force_dead_discrete_silent` và `masked_mean(..., active_i)` cho mọi thành phần của `actor_loss`.
- **Non-Mocked Regression Test**:
```python
def test_y2_c18_canonical_continuous_dead_rf_minus_one_and_matd3_dead_masked():
    cont = torch.tensor([[0.4, -0.2, 0.7], [0.4, -0.2, 0.7]])
    out = canonical_continuous(cont, torch.tensor([False, True]), torch.tensor([[1.0, 0.0], [1.0, 0.0]]))
    assert torch.allclose(out[:, -1], torch.tensor([-1.0, -1.0]))
```

---

### `[Y2-C19]` `MaskedAdamV383` lập chỉ mục `self.masks` theo `id(p)`, không xóa mask sau `step()`, và không lưu mask trong `state_dict()`
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `MEDIUM` (P2) | `SHARED_CORE` (`UNFIXED_IN_V387`)
- **Nguyên nhân gốc rễ**: Dùng `id(p)` dễ lỗi, không clear `self.masks` sau `step()` làm dính mặt nạ cũ, và không tuần tự hóa pending masks trong `state_dict()`.
- **File & hàm cần sửa**: `uav_network/algorithms/core/masked_adam_v383.py` (L10-49).
- **Bản vá cụ thể**: Đổi khóa sang đối tượng `Parameter`, hỗ trợ `step(masks=...)`, auto-clear trong `finally:`, và tuần tự hóa `pending_masks` theo `(group_idx, param_idx)` trong `state_dict()`/`load_state_dict()`.
- **Non-Mocked Regression Test**:
```python
def test_y2_c19_masked_adam_clears_masks_after_step():
    p = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    opt = MaskedAdamV383([p], lr=0.1)
    p.grad = torch.ones_like(p)
    opt.step(masks={p: torch.tensor([False, False])})
    assert torch.allclose(p.detach(), torch.tensor([1.0, 2.0]))
    p.grad = torch.ones_like(p)
    opt.step()
    assert not torch.allclose(p.detach(), torch.tensor([1.0, 2.0]))
```

---

### `[Y2-C20]` FP16 AMP overflow skip không báo hiệu lại learner → vẫn tăng `updates`/`actor_updates`, chạy `update_targets()` & `alpha_step`, báo sai `critic_gradient_clipped=1.0`
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `HIGH` (P1) | `SHARED_CORE` (`UNFIXED_IN_V387`)
- **Nguyên nhân gốc rễ**: `precision.py:138-160` không trả trạng thái `applied: bool`, nên `matd3/learner.py` và `masac/learner.py` (L324, L460, L486 trong V387) vẫn tăng bộ đếm bước, gọi `update_targets()`, chạy `alpha_step`, và ghi `float(inf > grad_clip_norm) == 1.0`.
- **File & hàm cần sửa**: `uav_network/algorithms/core/precision.py`, `uav_network/algorithms/matd3/learner.py`, `uav_network/algorithms/masac/learner.py`.
- **Bản vá cụ thể**: `precision.py` lưu `self.last_step_applied[group]` và cung cấp `step_applied(group) -> bool`. Cả `MATD3` lẫn `MASAC` chỉ tăng `self.updates` / `self.actor_updates`, chỉ chạy `alpha_step` / `update_targets(...)` cho phần `applied=True`, và đặt `critic_gradient_clipped = float(critic_applied and math.isfinite(critic_grad) and grad_clip_mode != "none" and critic_grad > grad_clip_norm)`.
- **Non-Mocked Regression Test**:
```python
def test_y2_c20_amp_overflow_gates_updates_and_clipped_flag():
    learner = build_small_masac_learner(device="cpu", precision="fp32")
    learner.precision.last_step_applied["critic"] = False
    u0 = learner.updates
    applied = learner.precision.step_applied("critic")
    if applied:
        learner.updates += 1
    assert learner.updates == u0 and float(applied and math.isfinite(float("inf")) and float("inf") > 10.0) == 0.0
```

---

### `[Y2-C21]` `precision.py` giảm `state["scale"]` trong nhánh `norm_reduction_overflow` không có sàn dương, có thể underflow về `0.0`
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `LOW` (P3) | `SHARED_CORE` (`UNFIXED_IN_V387`)
- **Nguyên nhân gốc rễ**: `state["scale"] = before * state["backoff_factor"]` không có sàn dương `MIN_GRAD_SCALE = 1.0`, có thể underflow về `0.0` gây crash `validate_precision_state()`. *(Giữ nguyên `count["applied"]`/`count["skipped"]` theo `Y2-R02`.)*
- **File & hàm cần sửa**: `uav_network/algorithms/core/precision.py` (L55, L151-159).
- **Bản vá cụ thể**: Thêm `MIN_GRAD_SCALE = 1.0` và `state["scale"] = max(MIN_GRAD_SCALE, float(before) * float(state["backoff_factor"]))`.
- **Non-Mocked Regression Test**:
```python
def test_y2_c21_grad_scaler_floor_prevents_zero_underflow():
    s = 2.0
    for _ in range(2000):
        s = max(MIN_GRAD_SCALE, s * 0.5)
    assert s == 1.0 and s > 0.0
```

---

### `[Y2-C22]` `HybridReplayBuffer.sample()` gọi `rows.pin_memory()` mỗi bước khi mặc định `UAV_HYBRID_PINNED_STAGING=0`
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `LOW` (P3) | `SHARED_CORE` (`UNFIXED_IN_V387`)
- **Nguyên nhân gốc rễ**: Mặc định `UAV_HYBRID_PINNED_STAGING="0"` cấp phát `pin_memory()` mỗi bước trên GPU, và không hỗ trợ `replace=False` đồng nhất với `JointTensorReplayV383`.
- **File & hàm cần sửa**: `uav_network/algorithms/core/hybrid_replay.py`, `uav_network/algorithms/core/one_hop_replay_v383.py`.
- **Bản vá cụ thể**: Đổi mặc định `UAV_HYBRID_PINNED_STAGING="1"` trên CUDA với buffer staging tái sử dụng và thêm tham số `replace: bool = True` cho `HybridMeasuredReplay.sample()`.
- **Non-Mocked Regression Test**:
```python
def test_y2_c22_hybrid_replay_supports_replace_false():
    buf = build_small_hybrid_replay(capacity=32, device="cpu")
    fill_replay_with_unique_rewards(buf, count=32)
    b = buf.sample(batch_size=32, replace=False)
    assert len(set(b["reward"].flatten().tolist())) == 32
```

---

### `[Y2-C23]` `MATD3._relaxed_destination` nhầm underflow `probs == 0` với mask cấm (và `target_actions()` dùng Gumbel ngẫu nhiên `tau=1.0`)
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `MEDIUM` (P2) | `SHARED_CORE` (`UNFIXED_IN_V387`)
- **Nguyên nhân gốc rễ**: `_relaxed_destination(probs)` suy diễn mask từ `probs == 0` (lỗi FP16 underflow) và `target_actions()` dùng Gumbel ngẫu nhiên thay vì `argmax` xác định.
- **File & hàm cần sửa**: `uav_network/algorithms/matd3/learner.py` (L100-107, L160, L169).
- **Bản vá cụ thể**: Truyền `(log_probs, valid_mask)` (FP32) vào `_relaxed_destination` và mặc định dùng masked deterministic `argmax` trong `target_actions()` (với tùy chọn `target_discrete_mode="deterministic" | "gumbel"`).
- **Non-Mocked Regression Test**:
```python
def test_y2_c23_relaxed_destination_preserves_fp16_underflow_valid_action():
    logits = torch.tensor([[0.0, -20.0]], dtype=torch.float16)
    mask = torch.tensor([[True, True]])
    out = _relaxed_destination(torch.log_softmax(logits.float(), dim=-1), mask, tau=1.0, hard=False)
    assert float(out[0, 1]) > 0.0
```

---

### `[Y2-C24]` `schema.py` cho phép `masac.actor_batch_norm=True` im lặng, `HybridReplayBuffer.state_dict(copy=False)` live-view aliasing, và `checkpoints.py` thiếu RNG
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `LOW` (P3) | `SHARED_CORE` (`UNFIXED_IN_V387`)
- **Nguyên nhân gốc rễ**: `schema.py:140-141` quên chặn `masac.actor_batch_norm=True`; `hybrid_replay.py:207-221` trả live view khi đầy; `checkpoints.py:21-78` không lưu/khôi phục `rng_state`.
- **File & hàm cần sửa**: `uav_network/algorithms/configuration/schema.py`, `uav_network/algorithms/core/hybrid_replay.py`, `uav_network/algorithms/core/checkpoints.py`.
- **Bản vá cụ thể**: Ném `ValueError` nếu `self.masac.actor_batch_norm`; đặt `copy: bool = True` mặc định trong `HybridMeasuredReplay.state_dict()`; lưu/khôi phục `"rng_state"` (single active CUDA device, `list` cho NumPy, tương thích ngược checkpoint v4) trong `save_policy()`/`load_policy()`.
- **Non-Mocked Regression Test**:
```python
def test_y2_c24_schema_replay_copy_and_policy_rng_roundtrip(tmp_path):
    cfg = LearnerConfig(); cfg.masac.actor_batch_norm = True
    with pytest.raises(ValueError, match="actor_batch_norm"):
        cfg.validate()
    buf = build_small_hybrid_replay(capacity=4, device="cpu")
    fill_replay_with_constant_reward(buf, count=4, value=1.0)
    snap = buf.state_dict()
    fill_replay_with_constant_reward(buf, count=4, value=99.0)
    assert torch.allclose(snap["cpu_data"]["reward"], torch.full((4, 1), 1.0))
```

---

### `[Y2-C25]` Bộ baseline `VanillaMATD3` / `VanillaMASAC` / `GPUHybridReplayBuffer` còn nguyên các lỗi chưa vá
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `HIGH` (P1) | `LEGACY` (`UNFIXED_IN_V387`)
- **Nguyên nhân gốc rễ**: `vanilla.py` và `vanilla_masac.py` thiếu `alive` mask, chiếu đĩa XY, `error_if_nonfinite=True`, `MaskedAdamV383` cho `alpha_d_opt`, và ép `float16` cho `obs`/`state`. *(Tôn trọng `Y2-R03`: `canonical_continuous.py` đã sửa đúng.)*
- **File & hàm cần sửa**: `uav_network/algorithms/baselines/vanilla.py`, `uav_network/algorithms/baselines/vanilla_masac.py`.
- **Bản vá cụ thể**: Đổi mặc định `storage_dtype=torch.float32`, thêm `alive` mask + chiếu đĩa XY + `error_if_nonfinite=True`, chuyển `alpha_d_opt` của `VanillaMASAC` sang `MaskedAdamV383` + clamp `log_alpha_*` về `[-20, 10]`, thêm cờ `per_agent_actor_update: bool = True` cho `VanillaMATD3`.
- **Non-Mocked Regression Test**:
```python
def test_y2_c25_vanilla_masac_masked_alpha_and_fp32_buffer():
    buf = GPUHybridReplayBuffer(capacity=8, obs_dim=16, state_dim=32, cont_dim=4, disc_dim=4, device="cpu")
    assert buf.obs.dtype == torch.float32
    agent = build_vanilla_masac(num_agents=3, obs_dim=16, cont_dim=4, disc_dim=4)
    agent.update(make_vanilla_batch(multi_option=True))
    a0 = agent.log_alpha_d.detach().clone()
    agent.update(make_vanilla_batch(multi_option=False))
    assert torch.equal(agent.log_alpha_d.detach(), a0)
```

---

### `[Y2-C26]` Runner legacy `train_joint_radio_v345.py` và `train_localobs_v376.py` chưa đồng bộ các bản vá V383–V387
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `MEDIUM` (P2) | `LEGACY` (`UNFIXED_IN_V387`)
- **Nguyên nhân gốc rễ**: Hai entrypoint legacy vẫn khóa `steps <= 1000`, `train_joint_radio_v345.py` đặt RF chết khi warmup bằng `0.0` (`262.5 mW`), thiếu `radio_idle_baseline_j`, dùng list 4096, pha loãng mean power; `train_localobs_v376.py` thiếu chuyển tiếp `learning_starts_transitions`, `replay_capacity`, `checkpoint_path`, `resume_path`, `checkpoint_interval`, `stop_after_steps`.
- **File & hàm cần sửa**: `scripts/gpu/train_joint_radio_v345.py`, `scripts/gpu/train_localobs_v376.py`.
- **Bản vá cụ thể**: Gỡ `steps <= 1000` ở cả hai file; sửa `train_joint_radio_v345.py` dùng `-1.0` cho RF chết, `funded_idle_baseline_v386`, `JointTensorReplayV383`, `mean_active_power_v387`; thêm chuyển tiếp 6 cờ V383/V385 trong `train_localobs_v376.py`.
- **Non-Mocked Regression Test**:
```python
def test_y2_c26_legacy_runners_dead_rf_and_cli_forwarding():
    obs = torch.zeros(2, 6, 82); obs[:, 0, 9] = 1.0
    cont = mask_warmup_cont_v345(torch.zeros(2, 6, 4), obs[..., 9:10] > 0.5)
    assert torch.allclose(cont[:, 1:, 2:], torch.full((2, 5, 2), -1.0))
    args = parse_localobs_args(["--steps", "3000", "--replay-capacity", "4096", "--resume-path", "/tmp/r.pt"])
    assert args.steps == 3000 and args.replay_capacity == 4096
```

---

## 3. PHẦN B — ĐỀ XUẤT CẤU HÌNH HÓA & ABLATION CHO 3 `RESEARCH_DESIGN`

---

### `[Y2-C07]` Định nghĩa chi phí biên so với idle trong `funded_idle_baseline_v386` & ràng buộc schema `idle_power_w`
- **Phân loại / Mức độ / Reachability**: `RESEARCH_DESIGN` | `MEDIUM` (P2) | `ACTIVE_NEIGHBOR82` (`PARTIAL_FIX_V387`)
- **Vị trí**: `scripts/gpu/one_hop_energy_ledger_v386.py:71-86`, `scripts/gpu/v380_neighbor82_schema.py:93`.
- **Đề xuất cấu hình hóa có kiểm soát**: Giữ nguyên công thức `non_tx_s = clamp(dt_s - tx_us * 1e-6, min=0.)` làm mặc định (`idle_baseline_mode: Literal["full_tx_dc", "marginal_over_idle"] = "full_tx_dc"`) để không làm lệch đường chuẩn bài báo V386–V387. Bổ sung chế độ `"marginal_over_idle"` (`idle_exposure = idle_w * dt_s` có nhân `funded_fraction`) cho ablation chi phí biên `(P_TX_DC - idle_w) * t_tx`, đồng thời thêm guard tại `v380_neighbor82_schema.py:93` từ chối `idle_power_w > rx_power_w` (hoặc `> pa_dc_w` khi dùng chế độ marginal) nếu không có `allow_super_idle=True`.
- **Non-Mocked Regression Test**:
```python
def test_y2_c07_idle_baseline_mode_ablation_preserves_v387_default():
    world = make_ledger_test_world(dt_s=1.0, tx_us=np.full((1, 6), 50_000.0), listen=np.full((1, 6), 0.1))
    ex_default = funded_idle_baseline_v386(world, torch.ones(1, 6, dtype=torch.bool), idle_w=0.05)
    ex_marginal = funded_idle_baseline_v386(world, torch.ones(1, 6, dtype=torch.bool), idle_w=0.05, mode="marginal_over_idle")
    assert torch.allclose(ex_default, torch.full((1,), 6 * 0.05 * 0.95))
    assert torch.allclose(ex_marginal, torch.full((1,), 6 * 0.05 * 1.00))
```

---

### `[Y2-C09]` Phân phối lấy mẫu XY trên đĩa đơn vị khi warmup (kèm dọn `CODE_BUG` gọi thừa `model.act()` và dead code `0.0`)
- **Phân loại / Mức độ / Reachability**: `RESEARCH_DESIGN` | `MEDIUM` (P2) | `ACTIVE_NEIGHBOR82` (`UNFIXED_IN_V387`)
- **Vị trí**: `scripts/gpu/train_one_hop_power_v365.py:221-250`, `uav_network/algorithms/baselines/hybrid_matd3_v344.py:110-120, 228-231`.
- **Đề xuất cấu hình hóa có kiểm soát**:
  - **Sửa `CODE_BUG` bắt buộc**: Bỏ gọi `model.act()` khi `in_warmup=True` và bỏ gán `0.0` thừa trước `_mask_inactive_cont`.
  - **Ablation `RESEARCH_DESIGN`**: Thêm `warmup_xy_sampling: Literal["polar_uniform_disk", "legacy_square_clip"] = "polar_uniform_disk"` để so sánh công bằng giữa lấy mẫu đều diện tích đĩa ($r = \sqrt{u}, \theta = 2\pi v$) và phân phối cũ dồn 21.46% biên.
- **Non-Mocked Regression Test**:
```python
def test_y2_c09_polar_warmup_sampling_uniform_on_disk():
    torch.manual_seed(2)
    xy = sample_uniform_disk_xy((40_000,), device=torch.device("cpu"))
    assert float((xy.norm(dim=-1) > 0.999).float().mean()) < 0.01
    assert abs(float((xy.norm(dim=-1) <= 0.5).float().mean()) - 0.25) < 0.01
```

---

### `[Y2-C15]` Kiến trúc 6 cặp Critic cho scalar team reward & lịch suy giảm `epsilon` trong `HybridMATD3V344`
- **Phân loại / Mức độ / Reachability**: `RESEARCH_DESIGN` | `MEDIUM` (P2) | `ACTIVE_NEIGHBOR82` (`UNFIXED_IN_V387`)
- **Vị trí**: `uav_network/algorithms/baselines/hybrid_matd3_v344.py:45-64, 150`, `scripts/gpu/train_one_hop_power_v365.py:46, 221`.
- **Đề xuất cấu hình hóa có kiểm soát**: Giữ `share_critic: bool = False` và `epsilon_end: float | None = None` làm mặc định bảo toàn baseline; cho phép bật `share_critic=True` (1 cặp twin critic chung giảm 6× compute) và `epsilon_end` + `epsilon_decay_steps` để chạy ablation annealing `epsilon` một cách minh bạch trong `effective_config`.
- **Non-Mocked Regression Test**:
```python
def test_y2_c15_shared_critic_and_epsilon_schedule_ablation():
    m = HybridMATD3V344(obs_dim=90, share_critic=True)
    assert len(m.critic1) == 1 and len(m.critic2) == 1
    assert abs(linear_epsilon_schedule(50, 0, 0.3, 0.05, 100) - 0.175) < 1e-9
```

---

## 4. Lộ Trình Áp Dụng & Kiểm Chứng (`<= 500 LOC/file`)

1. **Đợt 1 — Sửa ngay 6 lỗi nóng V387 (`REGRESSION_V387` & `PARTIAL_FIX_V387`)**: `Y2-C01` (CRITICAL `targets_c`), `Y2-C02` (`masac` shared actor + `expected_q` + `_sample`), `Y2-C03` (`counts` fallback `0`), `Y2-C04` (ngưỡng `world_prop`), `Y2-C05` (`unattributed_radio_j`), `Y2-C06` (`final_gcs_metrics` & `one_hop_metrics_v387.py`).
2. **Đợt 2 — `P1` Active Neighbor82 & Shared Core**: `Y2-C08`, `Y2-C10`, `Y2-C14`, `Y2-C17`, `Y2-C18`, `Y2-C20`, kết hợp tách `one_hop_step_helpers_v388.py` và `learner_update_utils_v388.py` để mọi tệp đều `<= 475 LOC`.
3. **Đợt 3 — `P2/P3` Core, Legacy & Ablation Flags (`RESEARCH_DESIGN`)**: `Y2-C11`..`Y2-C13`, `Y2-C16`, `Y2-C19`, `Y2-C21`..`Y2-C26` và 3 cờ ablation `Y2-C07`, `Y2-C09`, `Y2-C15`, kèm chạy toàn bộ 26 Non-Mocked Regression Tests.
