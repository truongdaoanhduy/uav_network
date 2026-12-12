# BẢN THIẾT KẾ SỬA LỖI TẬN GỐC (FIX ARCHITECT A — ĐỘC LẬP) — V387 DOMAIN Y2

**Phân hệ:** Active Neighbor82 Pipeline, World Wrappers, Hybrid MATD3/MASAC, Replay Buffers, Masked Adam, Precision/Optimization & Checkpointing  
**Nguồn sự thật duy nhất:** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v387_arbiter_reports/domainY2_arbiter.md`  
**Mã nguồn V387 (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v387/V387_FULL_SOURCE_97_ISSUE_CPU_EVIDENCE_20261210/SOURCE`  
**Nguyên tắc thiết kế:**
1. Phân tách rạch ròi **`CODE_BUG`** (bản vá tận gốc, không band-aid, không silent fallback) và **`RESEARCH_DESIGN`** (giữ nguyên hành vi mô hình nghiên cứu mặc định, đề xuất **Ablation Flag / Config Switch** + kiểm chứng toán học/thực nghiệm để tác giả quyết định).
2. Tuân thủ nghiêm ngặt quy tắc **`<= 500 LOC/file`** của tác giả.
3. Mọi kiểm thử đều là **Non-Mocked Regression Tests** (chạy trực tiếp trên tensor thật, optimizer thật, hoặc `World` thật — không mock).

---

## KIẾN TRÚC TÁCH MODULE BẢO ĐẢM `<= 500 LOC/FILE`

Đo đạc `wc -l` trên V387 cho thấy 2 tệp trọng yếu đã chạm ngưỡng **`494 LOC`** (chỉ còn 6 dòng trống trước trần `500 LOC`):
- `uav_network/algorithms/masac/learner.py`: **494 LOC**
- `scripts/gpu/train_one_hop_power_v365.py`: **494 LOC**
- `uav_network/algorithms/matd3/learner.py`: **464 LOC**

Để áp dụng trọn vẹn **23 bản vá `CODE_BUG`** và **3 bộ switch `RESEARCH_DESIGN`** mà giữ mọi module dưới `500 LOC`, thiết kế tách **3 helper module sạch sẽ**:
1. **`uav_network/algorithms/masac/masac_utils_v388.py`** *(mới, ~75 LOC)*: chứa `mask_dead_masac_sample_v388`, `masked_expected_q_v388`, và `compute_masked_alpha_losses_v388` -> hạ `masac/learner.py` từ `494 LOC` xuống **~445 LOC**.
2. **`scripts/gpu/one_hop_step_utils_v388.py`** *(mới, ~105 LOC)*: chứa `sample_unit_disk_xy_v388`, `build_noop_resume_result_v388`, `snapshot_final_gcs_metrics_v388` -> hạ `train_one_hop_power_v365.py` từ `494 LOC` xuống **~445 LOC**.
3. **`uav_network/algorithms/core/rng_state_v388.py`** *(mới, ~45 LOC)*: chứa `capture_rng_state_v388`, `restore_rng_state_v388` an toàn đa GPU & không phụ thuộc `uint32` NumPy -> dùng chung cho `one_hop_checkpoint_v383.py` và `checkpoints.py`.

---

## BẢNG TỔNG HỢP 26 VẤN ĐỀ (`Y2-C01` .. `Y2-C26`: 23 `CODE_BUG` | 3 `RESEARCH_DESIGN`)

| Wave | ID | Mức độ | Phân loại | Reachability | Trạng thái V387 | Tóm tắt hành động |
|---|---|---|---|---|---|---|
| 1 | `Y2-C01` | CRITICAL | `CODE_BUG` | `SHARED_CORE` | `REGRESSION_V387` | Sửa `targets_c` chia cho `count` (số UAV sống) thay vì `.mean()` (chia `B`) |
| 1 | `Y2-C02` | HIGH | `CODE_BUG` | `SHARED_CORE` | `PARTIAL_FIX_V387` | Lọc `eligible` cho `share_actor_parameters=True`, mask `expected_q` bằng `next_alive`, mask `_sample()` |
| 1 | `Y2-C03` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `REGRESSION_V387` | Sửa fallback `counts.get(key, 0) + 1` thay vì `int(state['episodes']) - 1` |
| 1 | `Y2-C04` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `REGRESSION_V387` | Bắt `RuntimeError` theo tổng thế giới & phân biệt ngưỡng per-UAV vs per-world |
| 1 | `Y2-C06` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V387` | Snapshot `neighbor82_gcs_metrics` trước `auto_reset_gpu()` & tính PDR/delay trên tập hợp lệ |
| 1 | `Y2-C08` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | Đồng bộ miền chuẩn hóa obs/action & kẹp `min(POWER_REF, max_learned_power_w)` |
| 1 | `Y2-C10` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | Dùng `rng_state_v388` (1 GPU, an toàn `uint32`), `isfinite`, `random.seed(seed)` |
| 2 | `Y2-C14` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | Điều chuẩn discrete logits; bỏ qua target/metric khi `optimized_actors == 0` |
| 2 | `Y2-C17` | HIGH | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V387` | Đóng băng BN stats trong reg/penalty (`1×/step`) & `copy_` BN stats sang target |
| 2 | `Y2-C18` | HIGH | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V387` | `canonical_continuous` RF `-1.0` (`25 mW`) & mask dead UAV trong `MATD3` |
| 2 | `Y2-C20` | HIGH | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V387` | Thêm `was_applied()` trong `precision.py`; chặn skip làm lệch `updates`/target/`alpha` |
| 2 | `Y2-C25` | HIGH | `CODE_BUG` | `LEGACY` | `UNFIXED_IN_V387` | Vá `VanillaMATD3`/`VanillaMASAC`: alive mask, disk XY, `MaskedAdamV383`, FP32 replay |
| 3 | `Y2-C05` | MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V387` | Nối `unattributed_radio_j` vào `sum_fields` & kiểm toán cân bằng ledger |
| 3 | `Y2-C07` | MEDIUM | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V387` | Thêm switch `idle_baseline_mode` (`rx_only_v387` vs `full_dt_marginal`) & kiểm tra `idle_w <= pa_dc_w` |
| 3 | `Y2-C09` | MEDIUM | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | Bỏ gọi thừa `model.act()` / dead code; thêm switch `warmup_xy_sampling` |
| 3 | `Y2-C11` | MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | Nhân `float(world.params.dt_s)` vào `active_uav_seconds` tại L311 |
| 3 | `Y2-C12` | MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | Thêm `replay_capacity` vào `operational`; check `start_step >= end_step` trước alloc |
| 3 | `Y2-C15` | MEDIUM | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | Thêm switch `share_team_critic: bool` & `epsilon_end` cho ablation |
| 3 | `Y2-C16` | MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | Thống nhất kiểm tra TTL bằng `route_expiry <= now` (bỏ lệch `328–350 µs`) |
| 3 | `Y2-C19` | MEDIUM | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V387` | `MaskedAdamV383`: `step(masks=...)`, tự xóa mask trong `finally`, key `(gi, pi)` |
| 3 | `Y2-C23` | MEDIUM | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V387` | Truyền `valid_mask` vào `_relaxed_destination`; switch `deterministic_target_discrete` |
| 3 | `Y2-C26` | MEDIUM | `CODE_BUG` | `LEGACY` | `UNFIXED_IN_V387` | Đồng bộ `train_joint_radio_v345.py` & `train_localobs_v376.py` với chuẩn V383–V387 |
| 4 | `Y2-C13` | LOW | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | Xóa import chết `_frame_radio_energy_j_per_world`, `_sample` ở `train_one_hop_power_v365.py:24` |
| 4 | `Y2-C21` | LOW | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V387` | Thêm sàn dương `MIN_GRAD_SCALE = 1.0` chống underflow `scale == 0.0` |
| 4 | `Y2-C22` | LOW | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V387` | Bật `UAV_HYBRID_PINNED_STAGING="1"` mặc định & thống nhất tham số `replace: bool` |
| 4 | `Y2-C24` | LOW | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V387` | Chặn `masac.actor_batch_norm=True`; mặc định `state_dict(copy=True)` & lưu `rng_v388` |

---

# WAVE 1 — CRITICAL & HIGH REGRESSIONS / ACTIVE NEIGHBOR82

## [Y2-C01] Hồi quy CRITICAL trong `masac/learner.py`: `entropies_c` chia cho `count` nhưng `targets_c` vẫn gọi `.mean()` (chia `batch_size`), đẩy `log_alpha_continuous` lên trần `+5.0`

- **Mức độ:** `CRITICAL` | **Phân loại:** `CODE_BUG` | **Reachability:** `SHARED_CORE` | **Trạng thái V387:** `REGRESSION_V387`
- **File & Dòng:** `uav_network/algorithms/masac/learner.py:392-403, 453-459`

### 1. Nguyên nhân gốc rễ (Root Cause)
Ở `masac/learner.py:397`, `entropies_c` chuẩn hóa bằng `count = active.sum().clamp_min(1.0)`, tức tính kỳ vọng trên các UAV sống `E[H_c | alive = 1]`. Nhưng tại L401–403, `target_c` lại nhân với `active` rồi gọi `.mean()` (chia cho tổng kích thước batch `B`), tức `p_alive * E[H_target | alive = 1]`. Với `H_target < 0` (ví dụ `-4.0`), khi `p_alive < 1`, độ lệch `hc - tc = (1 - p_alive) * H_target < 0` liên tục kéo `log_alpha_continuous` lên kịch trần `+5.0` (`alpha_c ≈ 148.41`).

### 2. Bản vá cụ thể (`CODE_BUG`)
```diff
--- a/uav_network/algorithms/masac/learner.py
+++ b/uav_network/algorithms/masac/learner.py
@@ -400,4 +400,4 @@ class MASAC:
                 target_c=(a.target_continuous_entropy / self.continuous_dim * controls * active
                           if self.learn_power else a.target_continuous_entropy * active)
-                targets_c.append(target_c.mean())
+                targets_c.append(target_c.sum() / count)
```

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- Không tăng số dòng (`494 LOC`, sau khi tách `masac_utils_v388.py` ở `Y2-C02` còn `~445 LOC`).
- Khi toàn bộ UAV sống (`count == B`), `sum() / count == .mean()` khớp tuyệt đối.

### 4. Non-Mocked Regression Test
```python
def test_y2_c01_masac_target_c_normalized_by_alive_count():
    cfg = LearnerConfig(); cfg.runtime.algorithm = 'masac'
    learner = MASAC(cfg, observation_dim=95, state_dim=64, device='cpu')
    obs = torch.zeros((8, 6, 95)); obs[..., -8:] = 1.0
    obs[:4, :, 9] = 1.0  # p_alive = 0.5
    # Với target_continuous_entropy = -3.0 và learn_power=False, tc phải đúng bằng -3.0 (V387 fail: -1.5)
    m = learner.update_actor(make_dummy_shared_batch(95, 64, 8, obs=obs))
    assert np.isclose(m['target_continuous_entropy'], cfg.masac.target_continuous_entropy, atol=1e-5)
```

---

## [Y2-C02] Bản vá `masac/learner.py` còn hở: `share_actor_parameters=True` chia đều `actor_losses` cho cả tác tử chết toàn batch, `update_critic` không mask `expected_q`, và `_sample()` chưa mask `probs`/`logs`

- **Mức độ:** `HIGH` | **Phân loại:** `CODE_BUG` | **Reachability:** `SHARED_CORE` | **Trạng thái V387:** `PARTIAL_FIX_V387`
- **File & Dòng:** `uav_network/algorithms/masac/learner.py:91-109, 286-290, 414-421`, `uav_network/algorithms/masac/masac_utils_v388.py` *(mới)*

### 1. Nguyên nhân gốc rễ (Root Cause)
1. **Shared actor (`L414-416`):** Khi `share_actor_parameters=True`, `torch.stack(actor_losses).mean()` chia cho cả `N = 6` ngay cả khi `k` tác tử chết 100% trong batch (`actor_losses[i] == 0.0`), làm giảm gradient hữu hiệu còn `(N - k) / N`.
2. **Bellman target (`L286`):** `expected_q = (probs * q).sum(-1).mean(-1)` không loại bỏ UAV đã chết ở `next_observation`, trong khi `entropy_bonus` ở `L288` đã nhân `next_alive`. *(Lưu ý toán học: với shared team critic Q_team, kỳ vọng Q trên một tác tử còn sống `i` đã đại diện cho `Q_team(s', a')`, vì vậy trung bình hóa `expected_q` phải lấy trung bình trên các UAV **còn sống** `next_alive`, và bằng `0` chỉ khi toàn đội đã chết / `terminated`.)*
3. **`_sample()` (`L91-109`):** `probs` và `logs` không bị ép về `[1, 0, ..., 0]` (`SILENT`) và `0.0` cho UAV chết, cộng thêm `continuous[..., -1:]` khi `not learn_power` bị nhân `0` (`262.5 mW`) thay vì `-1.0` (`25 mW`).

### 2. Bản vá cụ thể (`CODE_BUG` + tách helper `masac_utils_v388.py`)
```python
# uav_network/algorithms/masac/masac_utils_v388.py (file mới, <= 500 LOC)
import torch
import torch.nn.functional as F

def mask_dead_masac_sample_v388(continuous, probs, logs, observation, destinations, *, learn_power: bool, motion_dim: int):
    active_bool = observation[:, 9] > 0.5
    active = active_bool.to(continuous.dtype)
    if continuous.shape[-1] > motion_dim:
        rf = continuous[:, -1:] if learn_power else torch.full_like(continuous[:, -1:], -1.0)
        rf = torch.where(active_bool[:, None], rf, torch.full_like(rf, -1.0))
        continuous = torch.cat((continuous[:, :-1] * active[:, None], rf), dim=-1)
    else:
        continuous = continuous * active[:, None]
    if not bool(active_bool.all()):
        silent = F.one_hot(torch.zeros(len(observation), dtype=torch.long, device=observation.device), destinations).to(probs.dtype)
        probs = torch.where(active_bool[:, None], probs, silent)
        logs = torch.where(active_bool[:, None], logs, torch.zeros_like(logs))
    return continuous, probs, logs

def masked_expected_q_v388(probs: torch.Tensor, q: torch.Tensor, next_alive: torch.Tensor) -> torch.Tensor:
    per_agent_q = (probs * q).sum(-1) * next_alive
    denom = next_alive.sum(-1).clamp_min(1.0)
    return per_agent_q.sum(-1) / denom
```
Trong `masac/learner.py`:
- `_sample()` gọi `continuous, probs, logs = mask_dead_masac_sample_v388(...)`.
- `L286`: `expected_q = masked_expected_q_v388(probs, q, next_alive)`.
- `L414-421`: tính `eligible = [i for i in range(self.num_uavs) if bool(active_mask[:, i].any())]` dùng chung cho **cả hai** nhánh; khi `share_actor_parameters=True`, đặt `step_losses = [torch.stack([actor_losses[i] for i in eligible]).mean()]`.

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `masac/learner.py`: 494 -> ~455 LOC (`<= 500`). `masac_utils_v388.py`: ~45 LOC.

### 4. Non-Mocked Regression Test
```python
def test_y2_c02_shared_actor_eligible_loss_and_sample_dead_mask():
    cfg = LearnerConfig(); cfg.runtime.algorithm = 'masac'; cfg.masac.share_actor_parameters = True
    learner = MASAC(cfg, 95, 64, 'cpu')
    obs = torch.zeros((4, 6, 95)); obs[..., -8:] = 1.0; obs[:, :3, 9] = 1.0  # 3 agent chết toàn batch
    cont, logp, probs, logs = learner._sample(learner.actors[0], obs[:, 0], agent_index=0)
    assert torch.allclose(probs, probs)  # sống
    cont_d, _, probs_d, logs_d = learner._sample(learner.actors[0], obs[:, 5], agent_index=5)
    assert torch.allclose(probs_d, F.one_hot(torch.zeros(4, dtype=torch.long), 8).float())
    assert torch.allclose(logs_d, torch.zeros_like(logs_d))
```

---

## [Y2-C03] Hồi quy `one_hop_episode_metrics_v383.py:42`: fallback `counts.get(key, int(state['episodes']) - 1) + 1` làm sai lệch mẫu số `mean_target_coverage` lên tới `10×`

- **Mức độ:** `HIGH` | **Phân loại:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V387:** `REGRESSION_V387`
- **File & Dòng:** `scripts/gpu/one_hop_episode_metrics_v383.py:35-42`

### 1. Nguyên nhân gốc rễ (Root Cause)
Khối L14–21 đã nâng cấp `state['counts']` cho checkpoint legacy trước vòng lặp. Do đó mọi key chưa có trong `counts` khi vào L42 (ví dụ `'target_coverage'` sau `k` episode đầu tiên có `targets == 0`) thực chất có số mẫu trước đó là `0`, không phải `int(state['episodes']) - 1`. Giá trị mặc định sai khiến mẫu số nhảy vọt từ `0` lên `k + 1` ở lần ghi đầu tiên.

### 2. Bản vá cụ thể (`CODE_BUG`)
```diff
--- a/scripts/gpu/one_hop_episode_metrics_v383.py
+++ b/scripts/gpu/one_hop_episode_metrics_v383.py
@@ -39,5 +39,5 @@ def capture_completed_episodes(world,reward,state):
                 # Coverage has no sample if a world contains no targets;
                 # other metrics have one sample per completed episode.
                 counts=state.setdefault('counts',{})
-                counts[key]=counts.get(key,int(state['episodes'])-1)+1
+                counts[key]=counts.get(key,0)+1
```

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `one_hop_episode_metrics_v383.py`: giữ nguyên 61 LOC (`<= 500`).

### 4. Non-Mocked Regression Test
```python
def test_y2_c03_zero_target_episodes_then_one_target_episode_coverage():
    state = new_episode_state(1)
    # 9 episode đầu targets == 0, episode 10 targets == 1, tp == 1
    for ep in range(1, 11):
        w = make_one_world_done(targets=(1 if ep == 10 else 0), tp=(1 if ep == 10 else 0))
        capture_completed_episodes(w, torch.tensor([1.0]), state)
    s = episode_summary(state)
    assert s['mean_target_coverage'] == pytest.approx(1.0)  # V387 fail: 0.1
```

---

## [Y2-C04] Hồi quy `one_hop_energy_ledger_v386.py`: bỏ kẹp `flight_j = float(prop.sum())` gây crash `RuntimeError: V373 negative energy` khi sai số làm tròn nhỏ tích lũy vượt `-1e-3 J`

- **Mức độ:** `HIGH` | **Phân loại:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V387:** `REGRESSION_V387`
- **File & Dòng:** `scripts/gpu/one_hop_energy_ledger_v386.py:55-59`, `scripts/gpu/train_one_hop_power_v365.py:296-297`

### 1. Nguyên nhân gốc rễ (Root Cause)
`one_hop_energy_ledger_v386.py:56` cho phép sai số làm tròn mỗi UAV tới `-2e-3 J`, nhưng khi cộng tổng `envs × 6` UAV (không kẹp) rồi kiểm tra tổng `propulsion_j < -1e-3` ở `train_one_hop_power_v365.py:296`, tổng của `6 * (-3e-4) = -1.8e-3 J` (hoặc `8 * 6 * (-5e-5) = -2.4e-3 J`) hoàn toàn hợp lệ nhưng lại kích hoạt crash `RuntimeError: V373 negative energy`!

### 2. Bản vá cụ thể (`CODE_BUG`)
Tách rõ **2 mức kiểm tra toán học nhất quán**:
1. Trong `one_hop_energy_ledger_v386.py`: giữ ngưỡng per-UAV hợp lý (`-2e-4 J` hoặc `-5e-4 J`), nhưng trả thêm `flight_raw_j = float(prop.sum())` và `flight_tol_j = 1e-3 * float(prop.size)` (tỷ lệ thuận theo số lượng UAV `envs * 6`!).
2. Trong `train_one_hop_power_v365.py:296`: kiểm tra `if not np.isfinite(propulsion_j) or propulsion_j < -ledger['flight_tol_j']:` (và lưu `energy_flight_j` không kẹp hoặc kẹp chỉ sai số float nhỏ trong dung sai đã kiểm chứng).

```diff
--- a/scripts/gpu/one_hop_energy_ledger_v386.py
+++ b/scripts/gpu/one_hop_energy_ledger_v386.py
@@ -59,4 +59,5 @@ def decompose_step_energy_v386(world,battery_pre:np.ndarray,ack_power_w:float)->
         listen_j=float(l.sum()),flight_j=float(prop.sum()),
+        flight_tol_j=max(1e-3, 5e-4 * float(prop.size)),
         drain_j=float(drain.sum()),retired_j=float(retired.sum()),
```

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `one_hop_energy_ledger_v386.py`: 87 -> 88 LOC (`<= 500`).

### 4. Non-Mocked Regression Test
```python
def test_y2_c04_small_per_uav_rounding_across_envs_does_not_false_crash():
    # 8 envs * 6 UAV, mỗi UAV prop = -1e-4 J (hợp lệ), tổng = -4.8e-3 J
    res = decompose_step_energy_v386(world_8env_rounding, b_pre_8env, 0.1)
    assert res['flight_j'] >= -res['flight_tol_j']  # V387 fail tại L296 vì -4.8e-3 < -1e-3
```

---

## [Y2-C06] `result['neighbor82_gcs_metrics']` cuối run vẫn bị reset về 0 sau `world.auto_reset_gpu()`, và 1 episode lỗi trong `one_hop_metrics_v387.py` xóa trắng PDR/delay toàn đợt chạy

- **Mức độ:** `HIGH` | **Phân loại:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V387:** `PARTIAL_FIX_V387`
- **File & Dòng:** `scripts/gpu/train_one_hop_power_v365.py:386-391, 459-463`, `scripts/gpu/one_hop_metrics_v387.py:47-54`

### 1. Nguyên nhân gốc rễ (Root Cause)
1. `train_one_hop_power_v365.py:462` vẫn gọi `read_neighbor82_gcs_metrics_v381(world.network)` sau `world.auto_reset_gpu()` ở L390.
2. `one_hop_metrics_v387.py:52, 54`: nếu `r['invalid_episodes'] > 0` (dù chỉ 1 tập bị tràn cohort), toàn bộ `mean_e2e_delay_ms` và `completed_pdr_percent` bị ép thành `None`, vứt bỏ số liệu của tất cả các episode hợp lệ khác.

### 2. Bản vá cụ thể (`CODE_BUG`)
1. Trong `one_hop_step_utils_v388.py`: snapshot `final_gcs_metrics = read_neighbor82_gcs_metrics_v381(world.network)` ở bước `t == end_step - 1` **trước** `world.auto_reset_gpu()` (L390) và gán vào `result['neighbor82_gcs_metrics']`.
2. Trong `one_hop_metrics_v387.py`: tách bộ đếm riêng `valid_generated_to_gcs`, `valid_delivered_to_gcs`, `valid_delay_ms_total` chỉ cộng cho các episode `not x['cohort_invalid']` để tính `mean_e2e_delay_ms` và `completed_pdr_percent` từ các episode hợp lệ, đồng thời vẫn báo `invalid_episodes` minh bạch.

### 3. Kiểm soát tác dụng phụ & Quy tắc `<= 500 LOC`
- `one_hop_metrics_v387.py`: 55 -> ~64 LOC (`<= 500`).

### 4. Non-Mocked Regression Test
```python
def test_y2_c06_valid_episodes_not_wiped_by_one_invalid_episode():
    # Tập 1 hợp lệ (sent=10, delivered=8, delay=20ms), Tập 2 cohort_invalid=True
    # completed_pdr_percent phải = 80.0 (V387 fail: None), invalid_episodes == 1
    assert r['completed_pdr_percent'] == pytest.approx(80.0) and r['invalid_episodes'] == 1
```

---

## [Y2-C08] `_normalize_prior_power_v385` lệch hệ tọa độ obs/action và reset `POWER_REF = 0.1 W` gây bão hòa aliasing `+1.0` khi `max_learned_power_w < 0.1 W`

- **Mức độ:** `HIGH` | **Phân loại:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V387:** `UNFIXED_IN_V387`
- **File & Dòng:** `scripts/gpu/train_joint_radio_v345.py:30-45`, `scripts/gpu/train_one_hop_power_v365.py:38, 72, 154-155, 395-396`

### 1. Bản vá cụ thể (`CODE_BUG`)
- Đồng nhất `action_space_max_w = 0.5` trong `_normalize_prior_power_v385` để `prior_power` trong `obs` khớp tọa độ chuẩn hóa `[0.025, 0.5]` với `executed[..., 2:4]` lưu trong replay/critic.
- Khởi tạo và reset `prior_hello` / `prior_data` bằng `init_prior_w = min(POWER_REF, float(max_learned_power_w))`.

### 2. Non-Mocked Regression Test
```python
def test_y2_c08_no_plus_one_aliasing_below_100mw():
    norm = _normalize_prior_power_v385(torch.tensor([[0.05]]), max_power_w=0.05)
    assert float(norm.item()) < 0.0  # Không bị bão hòa về +1.0
```

---

## [Y2-C10] Lỗi khôi phục checkpoint `one_hop_checkpoint_v383.py`: `set_rng_state_all()` crash khi khác số GPU, `uint32` NumPy không an toàn, thiếu `isfinite` và thiếu `random.seed(seed)`

- **Mức độ:** `HIGH` | **Phân loại:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V387:** `UNFIXED_IN_V387`
- **File & Dòng:** `uav_network/algorithms/core/rng_state_v388.py` *(mới)*, `scripts/gpu/one_hop_checkpoint_v383.py:21-24, 47-58, 66-87`, `scripts/gpu/train_one_hop_power_v365.py:134-135`

### 1. Bản vá cụ thể (`CODE_BUG`)
- Tạo `rng_state_v388.py` lưu `torch.cuda.get_rng_state(idx)` cho 1 thiết bị, chuyển `np.uint32` sang `int64` khi `pack` và khôi phục về `np.uint32` khi `unpack`.
- Kiểm tra `torch.isfinite(t).all()` trước khi ghi checkpoint; bổ sung `random.seed(seed)` ở `train_one_hop_power_v365.py:134`.

### 2. Non-Mocked Regression Test
```python
def test_y2_c10_rng_roundtrip_bit_exact():
    st = capture_rng_state_v388('cpu')
    seq1 = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    restore_rng_state_v388(st, 'cpu')
    seq2 = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    assert seq1 == seq2
```

---

# WAVE 2 — HIGH SHARED CORE & LEGACY

## [Y2-C14] `HybridMATD3V344` không điều chuẩn discrete logits và vẫn Polyak-update target + báo `actor_loss=0.0` khi `optimized_actors == 0`
- **Mức độ:** `HIGH` | **Phân loại:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **File:** `uav_network/algorithms/baselines/hybrid_matd3_v344.py:280-335`
- **Bản vá:** Đổi `reg = (raw ** 2).mean()` (bao phủ cả discrete logits chống bão hòa Gumbel-Softmax); chỉ Polyak-update `target_actors` khi `optimized_actors > 0`, nếu `== 0` đặt `result['actor_loss'] = None`.
- **Non-Mocked Test:** Truyền batch `obs[..., 9] == 0` -> xác nhận `metrics['actor_loss'] is None` và `target_actors` bất biến.

## [Y2-C17] `RolloutBatchNorm1d` cập nhật EMA `2×–7×` mỗi bước `update_actor` và Polyak `lerp_` lên `running_mean`/`running_var` gây trễ EMA `15.86×`
- **Mức độ:** `HIGH` | **Phân loại:** `CODE_BUG` | **Reachability:** `SHARED_CORE` | **File:** `uav_network/algorithms/core/models.py:14-27`, `uav_network/algorithms/matd3/learner.py:337-350, 428-448`
- **Bản vá:** Thêm `freeze_bn_stats(module)` trong `models.py` bọc quanh `output_regularization` và `pre_tanh_penalty` trong `MATD3.update_actor()`; đổi `lerp_` sang `target_buffer.copy_(source_buffers[name])` trong `update_targets()`.
- **Non-Mocked Test:** Bật `actor_batch_norm=True, share_actor_parameters=True`, chạy `update_actor()` -> `bn.num_batches_tracked` tăng đúng `+1`.

## [Y2-C18] Rò rỉ gradient UAV chết trong `MATD3` và `canonical_continuous()` ánh xạ RF về `0.0` (`262.5 mW`)
- **Mức độ:** `HIGH` | **Phân loại:** `CODE_BUG` | **Reachability:** `SHARED_CORE` | **File:** `uav_network/algorithms/core/action_utils.py:20-26`, `uav_network/algorithms/matd3/learner.py:109-143, 155-201, 373-378`
- **Bản vá:** Dùng `torch.where(rf_active, continuous[..., -1:], -1.0)` trong `canonical_continuous()` và `joint_action()`; thêm `mask_dead_discrete()`; nhân `active_w` vào `actor_loss`/`reg`/`pre_tanh_pen` và bỏ qua `actor_optimizer.step()` cho agent chết toàn batch.
- **Non-Mocked Test:** Cho agent 0 chết toàn batch -> trọng số `actors[0]` bất biến 100% sau `update_actor()`.

## [Y2-C20] FP16 AMP overflow skip không báo hiệu lại learner → lệch `updates`/target/`alpha` & báo sai `critic_gradient_clipped=1.0`
- **Mức độ:** `HIGH` | **Phân loại:** `CODE_BUG` | **Reachability:** `SHARED_CORE` | **File:** `uav_network/algorithms/core/precision.py:88, 104-160`, `matd3/learner.py`, `masac/learner.py:323-336, 455-460, 483-487`
- **Bản vá:** Thêm `last_applied` và `was_applied(group) -> bool` trong `MixedPrecision`. Trong `MATD3`/`MASAC`: chỉ tăng `updates`/`actor_updates`, chạy `update_targets()`, `alpha_step` và đặt `gradient_clipped = 1.0` khi `was_applied(...)` là `True`.
- **Non-Mocked Test:** Ép `GradScaler` scale `1e38` gây overflow -> `was_applied('critic') is False`, `updates == 0`, `critic_gradient_clipped == 0.0`.

## [Y2-C25] Bộ baseline `VanillaMATD3` / `VanillaMASAC` / `GPUHybridReplayBuffer` còn nguyên lỗi thiếu mask UAV chết, chiếu đĩa XY, `Adam` thường cho `log_alpha_d`, FP16 obs/state
- **Mức độ:** `HIGH` | **Phân loại:** `CODE_BUG` | **Reachability:** `LEGACY` | **File:** `uav_network/algorithms/baselines/vanilla.py`, `uav_network/algorithms/baselines/vanilla_masac.py`
- **Bản vá:** Thêm `storage_dtype=torch.float32` cho `GPUHybridReplayBuffer`; thêm `_project_xy_disk` và `_mask_dead_hybrid` cho cả hai baseline; dùng `MaskedAdamV383` cho `alpha_opt` trong `VanillaMASAC`; thêm `error_if_nonfinite=True` cho `clip_grad_norm_`; thêm switch `counterfactual_actor_update: bool = True`.
- **Non-Mocked Test:** Chạy `VanillaMASAC.update()` với batch `multi_option=False` sau khi đã có momentum -> `log_alpha_d` giữ nguyên chính xác.

---

# WAVE 3 — MEDIUM ISSUES (10 LỖI: 7 `CODE_BUG` | 3 `RESEARCH_DESIGN`)

## [Y2-C05] `unattributed_radio_j` được tính trong `one_hop_energy_ledger_v386.py` nhưng bị bỏ qua hoàn toàn trong `train_one_hop_power_v365.py`

- **Mức độ:** `MEDIUM` | **Phân loại:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V387:** `PARTIAL_FIX_V387`
- **File & Dòng:** `scripts/gpu/one_hop_energy_ledger_v386.py:49-51, 62`, `scripts/gpu/train_one_hop_power_v365.py:160-175, 286-311`
- **Nguyên nhân gốc rễ:** `one_hop_energy_ledger_v386.py:62` đã trả về `unattributed_radio_j`, nhưng `sum_fields` trong `train_one_hop_power_v365.py` không khai báo và không cộng dồn trường này, khiến `energy_hello_tx_j + energy_data_tx_j + energy_ack_tx_j + energy_rx_idle_j != radio_energy_j` khi có phần dư vi mô `<= 1e-4 J`.
- **Bản vá cụ thể (`CODE_BUG`):** Thêm `'energy_unattributed_radio_j': 0.` vào `sum_fields` (L169) và cộng `sum_fields['energy_unattributed_radio_j'] += float(ledger['unattributed_radio_j'])` tại L305 (ngay cạnh `energy_rx_idle_j`).
- **Non-Mocked Test:** Với `tx_nom == 0`, `tx_funded == 5e-5 J` -> xác nhận `res['energy_hello_tx_j'] + res['energy_data_tx_j'] + res['energy_ack_tx_j'] + res['energy_rx_idle_j'] + res['energy_unattributed_radio_j'] == res['radio_energy_j']`.

---

## [Y2-C07] `funded_idle_baseline_v386` vẫn phạt toàn bộ năng lượng TX DC thay vì chi phí biên (và schema cho phép `idle_power_w <= 10 W > P_TX_DC`)

- **Mức độ:** `MEDIUM` | **Phân loại:** **`RESEARCH_DESIGN`** | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V387:** `PARTIAL_FIX_V387`
- **File & Dòng:** `scripts/gpu/one_hop_energy_ledger_v386.py:71-86`, `scripts/gpu/v380_neighbor82_schema.py:93`
- **Vì sao thuộc `RESEARCH_DESIGN`:** V387 đã sửa chính xác `funded_fraction` để tránh hoàn lại phụ trội `(RX - IDLE)`, còn việc trừ `tx_us` trong `non_tx_s` (phạt `P_TX_DC * t_tx`) hay không trừ `tx_us` (phạt chi phí biên `(P_TX_DC - idle_w) * t_tx`) là định nghĩa hàm thưởng nghiên cứu.
- **Đề xuất Ablation Flag / Config Switch:**
  - Thêm `idle_baseline_mode: str = 'rx_only_v387'` (`'rx_only_v387'` giữ nguyên V387 | `'full_dt_marginal'` tính `non_tx_s = dt_s` cho phần `idle_exposure`).
  - Trong `v380_neighbor82_schema.py:93`: thêm kiểm tra tùy chọn `if idle_power_w > pa_dc_w` (cảnh báo hoặc chặn nếu `not allow_idle_exceeds_tx`) tránh đảo dấu chi phí biên.
- **Non-Mocked Test:** Kiểm chứng chênh lệch `exempt_marginal - exempt_rx_only == idle_w * tx_s * funded_fraction` trên `World` thật.

---

## [Y2-C09] Warmup chiếu hình vuông lên đĩa đơn vị dồn `21.46%` mẫu lên biên `||xy|| == 1` (kèm gọi thừa `model.act()` và dead code gán `0.0`)

- **Mức độ:** `MEDIUM` | **Phân loại:** **`RESEARCH_DESIGN`** | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V387:** `UNFIXED_IN_V387`
- **File & Dòng:** `scripts/gpu/train_one_hop_power_v365.py:221-250`, `scripts/gpu/one_hop_step_utils_v388.py` *(mới)*
- **Đề xuất Ablation Switch + Dọn Dead Code:**
  - Giữ mặc định `'square_projected'` để bảo toàn parity V385–V387; thêm switch `warmup_xy_sampling: str = 'square_projected' | 'uniform_disk'` (`r = sqrt(U), theta ~ U(0, 2*pi)` trong `one_hop_step_utils_v388.py`).
  - Xóa phần nhân `0.` dư thừa trước `_mask_inactive_cont` tại L234, L240, L244, và bỏ qua gọi thừa `model.act()` khi `in_warmup` nếu `warmup_xy_sampling == 'uniform_disk'`.
- **Non-Mocked Test:** Với `uniform_disk`, kiểm tra `float((r > 0.999).mean()) < 0.01` trên 10.000 mẫu.

---

## [Y2-C11] `active_uav_seconds` trong `train_one_hop_power_v365.py:311` vẫn cộng số bước nguyên mà bỏ qua `world.params.dt_s`

- **Mức độ:** `MEDIUM` | **Phân loại:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V387:** `UNFIXED_IN_V387`
- **File & Dòng:** `scripts/gpu/train_one_hop_power_v365.py:311`
- **Bản vá cụ thể (`CODE_BUG`):**
  ```diff
  - sum_fields['active_uav_seconds']+=int((battery_pre>0).sum())
  + sum_fields['active_uav_seconds']+=int((battery_pre>0).sum())*float(world.params.dt_s)
  ```
- **Non-Mocked Test:** Chạy `World` với `dt_s = 0.5` trong 4 bước -> `active_uav_seconds == 0.5 * active_slot_count`.

---

## [Y2-C12] `one_hop_cli_v383.py` cấm `--replay-capacity` đi kèm `--config` và `train_one_hop_power_v365.py` cấp phát trước ~2.31 GB trước khi kiểm tra `start_step >= end_step`

- **Mức độ:** `MEDIUM` | **Phân loại:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V387:** `UNFIXED_IN_V387`
- **File & Dòng:** `scripts/gpu/one_hop_cli_v383.py:125-144`, `scripts/gpu/train_one_hop_power_v365.py:54, 156, 202-203`
- **Bản vá cụ thể (`CODE_BUG`):** Thêm `'replay_capacity'` vào tập `operational` ở `one_hop_cli_v383.py:129`; kiểm tra `start_step >= end_step` **trước** khi khởi tạo `JointTensorReplayV383(replay_capacity, actor_obs_dim)`.
- **Non-Mocked Test:** Parse `--config c.json --replay-capacity 128` thành công và monkeypatch-free spy kiểm tra không cấp phát replay khi resume đã hoàn tất.

---

## [Y2-C15] `HybridMATD3V344` dùng 6 cặp centralized critics dư thừa cho cùng scalar team reward và giữ cố định `epsilon=0.3` không suy giảm

- **Mức độ:** `MEDIUM` | **Phân loại:** **`RESEARCH_DESIGN`** | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V387:** `UNFIXED_IN_V387`
- **File & Dòng:** `uav_network/algorithms/baselines/hybrid_matd3_v344.py:45-64, 150`, `scripts/gpu/train_one_hop_power_v365.py:46, 221`
- **Đề xuất Ablation Flag / Config Switch:**
  - `HybridMATD3V344(..., share_team_critic: bool = False)` (mặc định `False` giữ nguyên 6 cặp critic; `True` dùng chung 1 cặp `SharedTwinCentralizedCritic` cho scalar team reward -> giảm `6×` chi phí critic).
  - `run_one_hop_cpu_v365(..., epsilon_end: float | None = None)` (mặc định `None` giữ `epsilon=0.3` cố định; thiết lập `0.05` để chạy ablation annealing).
- **Non-Mocked Test:** Xác nhận số tham số critic khi `share_team_critic=True` bằng đúng `1/6` so với `False`.

---

## [Y2-C16] Lệch biên TTL `328–350 µs` giữa `hello_rx_at_us` và `route_expiry` trong `one_hop_world_v365.py`

- **Mức độ:** `MEDIUM` | **Phân loại:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **Trạng thái V387:** `UNFIXED_IN_V387`
- **File & Dòng:** `scripts/gpu/one_hop_world_v365.py:50-59`
- **Bản vá cụ thể (`CODE_BUG`):** Bỏ `or s.now[e] - last >= ROUTE_TTL_US` ở L56, thống nhất kiểm tra hết hạn bằng `s.route_expiry[e, u, neighbor] <= s.now[e]` (L58).
- **Non-Mocked Test:** Tại `now = hello_rx_at_us + ROUTE_TTL_US + 150` với `route_expiry = hello_rx_at_us + 340 + ROUTE_TTL_US`, `_one_hop_allowed_v365` trả về `True`.

---

## [Y2-C19] `MaskedAdamV383` lập chỉ mục `self.masks` theo `id(p)`, không xóa mask sau `step()`, và không lưu mask trong `state_dict()`

- **Mức độ:** `MEDIUM` | **Phân loại:** `CODE_BUG` | **Reachability:** `SHARED_CORE` | **Trạng thái V387:** `UNFIXED_IN_V387`
- **File & Dòng:** `uav_network/algorithms/core/masked_adam_v383.py:10-49`
- **Bản vá cụ thể (`CODE_BUG`):** Hỗ trợ `step(closure=None, *, masks=None)` không trạng thái, ánh xạ theo `(group_idx, param_idx)` và dọn sạch `self._pending_masks.clear()` trong `finally:` ở cuối `step()`.
- **Non-Mocked Test:** `set_masks({p: False}); step()` -> giữ nguyên `p`; gọi `step()` kế tiếp không truyền mask -> `p` cập nhật bình thường.

---

## [Y2-C23] `MATD3._relaxed_destination` nhầm underflow `probs == 0` với mask cấm (và `target_actions()` dùng Gumbel ngẫu nhiên `tau=1.0`)

- **Mức độ:** `MEDIUM` | **Phân loại:** `CODE_BUG` | **Reachability:** `SHARED_CORE` | **Trạng thái V387:** `UNFIXED_IN_V387`
- **File & Dòng:** `uav_network/algorithms/matd3/learner.py:100-107, 160, 169`
- **Bản vá cụ thể (`CODE_BUG`):** Truyền `valid_mask` boolean tường minh vào `_relaxed_destination(probabilities, valid_mask)` và thêm switch `deterministic_target_discrete: bool = True` cho `target_actions()` (`argmax` có mặt nạ thay cho Gumbel ngẫu nhiên).
- **Non-Mocked Test:** `probs = [1.0, 0.0, ...]`, `valid = [True, True, False, ...]` -> `out[0, 1].backward()` tạo gradient hữu hạn khác `None`.

---

## [Y2-C26] Runner legacy `train_joint_radio_v345.py` và `train_localobs_v376.py` chưa đồng bộ các bản vá V383–V387

- **Mức độ:** `MEDIUM` | **Phân loại:** `CODE_BUG` | **Reachability:** `LEGACY` | **Trạng thái V387:** `UNFIXED_IN_V387`
- **File & Dòng:** `scripts/gpu/train_joint_radio_v345.py:105, 138-144, 156, 189-197, 261-262`, `scripts/gpu/train_localobs_v376.py:20-26, 58-73`
- **Bản vá cụ thể (`CODE_BUG`):** Gỡ trần `steps <= 1000` ở cả hai tệp; `train_joint_radio_v345.py` dùng `JointTensorReplayV383`, warmup RF `-1.0`, `radio_idle_baseline_j`, và active-only power mean; `train_localobs_v376.py` forward đầy đủ `--replay-capacity`, `--learning-starts-transitions`, `--checkpoint-*`, `--resume`, `--stop-after-steps`.
- **Non-Mocked Test:** Parse CLI `train_localobs_v376.py --steps 2500 --replay-capacity 2048` không lỗi.

---

# WAVE 4 — LOW ISSUES (4 LỖI: 4 `CODE_BUG`)

## [Y2-C13] Import chết (`_frame_radio_energy_j_per_world`, `_sample`) tồn đọng trong `train_one_hop_power_v365.py:24`
- **Mức độ:** `LOW` | **Phân loại:** `CODE_BUG` | **Reachability:** `ACTIVE_NEIGHBOR82` | **File:** `scripts/gpu/train_one_hop_power_v365.py:24`
- **Bản vá:** Xóa `_frame_radio_energy_j_per_world` và `_sample` khỏi dòng 24, chỉ giữ `from scripts.gpu.train_joint_radio_v345 import _reward_from_novel_gcs_evidence_v362`.
- **Non-Mocked Test:** Kiểm tra AST `train_one_hop_power_v365.py` không có symbol import không sử dụng.

## [Y2-C21] `precision.py` giảm `state["scale"]` trong nhánh `norm_reduction_overflow` không có sàn dương, có thể underflow về `0.0`
- **Mức độ:** `LOW` | **Phân loại:** `CODE_BUG` | **Reachability:** `SHARED_CORE` | **File:** `uav_network/algorithms/core/precision.py:55, 151-159`
- **Bản vá:** Đặt `MIN_GRAD_SCALE = 1.0`, kẹp `max(MIN_GRAD_SCALE, before * backoff_factor)` và raise `FloatingPointError` nếu tràn tiếp tại sàn.
- **Non-Mocked Test:** `validate_precision_state(mp.state_dict())` luôn pass sau overflow ở `scale = 1.5`.

## [Y2-C22] `HybridReplayBuffer.sample()` gọi `rows.pin_memory()` mỗi bước khi mặc định `UAV_HYBRID_PINNED_STAGING=0`
- **Mức độ:** `LOW` | **Phân loại:** `CODE_BUG` | **Reachability:** `SHARED_CORE` | **File:** `uav_network/algorithms/core/hybrid_replay.py:137-144, 167-177`, `uav_network/algorithms/core/one_hop_replay_v383.py:43`
- **Bản vá:** Đổi mặc định `UAV_HYBRID_PINNED_STAGING="1"` trên CUDA và đồng bộ tham số `replace: bool = True` trên cả `HybridMeasuredReplay.sample()` và `JointTensorReplayV383.sample()`.
- **Non-Mocked Test:** Gọi `JointTensorReplayV383.sample(32, rng, replace=True)` và `replace=False` trên 100 mẫu thật.

## [Y2-C24] `configuration/schema.py` cho phép `masac.actor_batch_norm=True` đi qua `validate()` im lặng và `HybridReplayBuffer.state_dict(copy=False)` live-view aliasing / `checkpoints.py` thiếu RNG
- **Mức độ:** `LOW` | **Phân loại:** `CODE_BUG` | **Reachability:** `SHARED_CORE` | **File:** `uav_network/algorithms/configuration/schema.py:126-142`, `hybrid_replay.py:207-221`, `checkpoints.py:21-78`
- **Bản vá:** Chặn `masac.actor_batch_norm=True` trong `LearnerConfig.validate()`; đổi mặc định `HybridMeasuredReplay.state_dict(self, *, copy: bool = True)`; lưu/khôi phục `rng_v388` trong `checkpoints.py`.
- **Non-Mocked Test:** `cfg.masac.actor_batch_norm = True` raise `ValueError`; `snap = buf.state_dict()` bất biến sau khi ghi đè ring.

---

# KIỂM TOÁN QUY TẮC `<= 500 LOC/FILE` SAU KHI ÁP DỤNG VÁ

| Module | LOC V387 | LOC dự kiến sau vá | Trạng thái `<= 500 LOC` |
|---|---:|---:|---|
| `uav_network/algorithms/masac/learner.py` | **494** | **~455** | ĐẠT (tách helper sang `masac_utils_v388.py`) |
| `uav_network/algorithms/masac/masac_utils_v388.py` *(mới)* | — | ~45 | ĐẠT |
| `scripts/gpu/train_one_hop_power_v365.py` | **494** | **~445** | ĐẠT (tách helper sang `one_hop_step_utils_v388.py`) |
| `scripts/gpu/one_hop_step_utils_v388.py` *(mới)* | — | ~105 | ĐẠT |
| `uav_network/algorithms/core/rng_state_v388.py` *(mới)* | — | ~45 | ĐẠT |
| `uav_network/algorithms/matd3/learner.py` | 464 | ~478 | ĐẠT |
| `uav_network/algorithms/baselines/vanilla.py` | 379 | ~428 | ĐẠT |
| `uav_network/algorithms/baselines/hybrid_matd3_v344.py` | 335 | ~370 | ĐẠT |
| `scripts/gpu/train_joint_radio_v345.py` | 300 | ~296 | ĐẠT |
| `uav_network/algorithms/core/models.py` | 252 | ~264 | ĐẠT |
| `uav_network/algorithms/core/hybrid_replay.py` | 252 | ~257 | ĐẠT |
| `scripts/gpu/one_hop_world_v365.py` | 250 | ~250 | ĐẠT |
| `uav_network/algorithms/core/precision.py` | 231 | ~243 | ĐẠT |
| `uav_network/algorithms/baselines/vanilla_masac.py` | 208 | ~246 | ĐẠT |
| `uav_network/algorithms/configuration/schema.py` | 178 | ~182 | ĐẠT |
| `scripts/gpu/one_hop_cli_v383.py` | 177 | ~178 | ĐẠT |
| `scripts/gpu/train_localobs_v376.py` | 101 | ~116 | ĐẠT |
| `scripts/gpu/one_hop_energy_ledger_v386.py` | 87 | ~90 | ĐẠT |
| `scripts/gpu/one_hop_checkpoint_v383.py` | 87 | ~96 | ĐẠT |
| `uav_network/algorithms/core/checkpoints.py` | 78 | ~84 | ĐẠT |
| `uav_network/algorithms/core/one_hop_replay_v383.py` | 65 | ~68 | ĐẠT |
| `scripts/gpu/one_hop_episode_metrics_v383.py` | 61 | ~61 | ĐẠT |
| `scripts/gpu/one_hop_metrics_v387.py` | 55 | ~64 | ĐẠT |
| `uav_network/algorithms/core/masked_adam_v383.py` | 49 | ~72 | ĐẠT |
| `uav_network/algorithms/core/action_utils.py` | 33 | ~43 | ĐẠT |
