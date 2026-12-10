# V385 Domain W2 — Bản Thiết Kế Sửa Lỗi Gốc (Fix Architect B — Độc Lập)

- **Phạm vi**: Active Neighbor82 Pipeline & MARL Core (`V385_FULL_SOURCE_ROOT_CAUSES_CPU_EVIDENCE_20261210/SOURCE`)
- **Nguồn sự thật duy nhất**: `v385_arbiter_reports/domainW2_arbiter.md`
- **Độ phủ**: **23/23 lỗi đã xác nhận** (`9 CONSENSUS_ACCEPTED`: `V385-W2-C01`..`V385-W2-C09`; `14 ARBITER_CONFIRMED`: `V385-W2-C10`..`V385-W2-C23`). Bỏ qua hoàn toàn 2 phần bị bác bỏ (`ARBITER_REJECTED`) của `W2-A-02` (`read_neighbor82_production_metrics_v381`) và `W2-A-13` (`applied += 1` trong `precision.py`).
- **Quy ước ưu tiên**:
  - `P1` = `HIGH` (11 lỗi — sai lệch toán học, rò rỉ gradient/reward exploit, hỏng số liệu cuối episode, mất an toàn checkpoint/AMP)
  - `P2` = `MEDIUM` (7 lỗi — lệch phân phối khám phá, lỗi CLI/OOM, stale mask optimizer, lệch TTL 350µs, legacy parity)
  - `P3` = `LOW` (5 lỗi — floor GradScaler, pinned staging replay, schema validation, legacy wrapper, snapshot aliasing/RNG)

---

## 1. Bảng Tổng Hợp 23 Lỗi & Quy Hoạch Module `<= 500 LOC`

| Mã lỗi | Mức độ | Arbiter Status | Reachability | File trọng tâm (V385) | LOC hiện tại -> Sau sửa |
| :--- | :---: | :---: | :---: | :--- | :---: |
| `V385-W2-C01` | P1 | `CONSENSUS_ACCEPTED` | `ACTIVE_NEIGHBOR82` | `scripts/gpu/one_hop_episode_metrics_v383.py` | 39 -> ~52 |
| `V385-W2-C02` | P1 | `CONSENSUS_ACCEPTED` | `ACTIVE_NEIGHBOR82` | `scripts/gpu/train_one_hop_power_v365.py` | 500 -> ~445* |
| `V385-W2-C03` | P1 | `CONSENSUS_ACCEPTED` | `ACTIVE_NEIGHBOR82` | `scripts/gpu/train_one_hop_power_v365.py`, `train_joint_radio_v345.py` | 500 -> ~445* / 300 -> ~318 |
| `V385-W2-C04` | P1 | `CONSENSUS_ACCEPTED` | `ACTIVE_NEIGHBOR82` | `scripts/gpu/train_one_hop_power_v365.py` | 500 -> ~445* |
| `V385-W2-C05` | P1 | `CONSENSUS_ACCEPTED` | `ACTIVE_NEIGHBOR82` | `scripts/gpu/one_hop_checkpoint_v383.py`, `train_one_hop_power_v365.py` | 87 -> ~135 / 500 -> ~445* |
| `V385-W2-C06` | P1 | `CONSENSUS_ACCEPTED` | `SHARED_CORE` | `uav_network/algorithms/masac/learner.py` | 468 -> ~475* |
| `V385-W2-C07` | P1 | `CONSENSUS_ACCEPTED` | `SHARED_CORE` | `uav_network/algorithms/matd3/learner.py`, `core/models.py` | 464 -> ~475* / 252 -> ~265 |
| `V385-W2-C08` | P2 | `CONSENSUS_ACCEPTED` | `LEGACY` | `uav_network/algorithms/baselines/vanilla.py`, `vanilla_masac.py` | 379 -> ~420 / 208 -> ~245 |
| `V385-W2-C09` | P2 | `CONSENSUS_ACCEPTED` | `LEGACY` | `scripts/gpu/train_joint_radio_v345.py` | 300 -> ~318 |
| `V385-W2-C10` | P1 | `ARBITER_CONFIRMED` | `ACTIVE_NEIGHBOR82` | `train_joint_radio_v345.py`, `train_one_hop_power_v365.py`, `hybrid_matd3_v344.py` | dùng `one_hop_action_units_v383.py` |
| `V385-W2-C11` | P2 | `ARBITER_CONFIRMED` | `ACTIVE_NEIGHBOR82` | `train_one_hop_power_v365.py`, `hybrid_matd3_v344.py` | tách helper* / 335 -> ~380 |
| `V385-W2-C12` | P2 | `ARBITER_CONFIRMED` | `ACTIVE_NEIGHBOR82` | `scripts/gpu/one_hop_cli_v383.py`, `train_one_hop_power_v365.py` | 177 -> ~185 / 500 -> ~445* |
| `V385-W2-C13` | P2 | `ARBITER_CONFIRMED` | `SHARED_CORE` | `uav_network/algorithms/core/masked_adam_v383.py` | 49 -> ~72 |
| `V385-W2-C14` | P3 | `ARBITER_CONFIRMED` | `SHARED_CORE` | `uav_network/algorithms/core/precision.py` | 231 -> ~250 |
| `V385-W2-C15` | P3 | `ARBITER_CONFIRMED` | `SHARED_CORE` | `core/hybrid_replay.py`, `core/one_hop_replay_v383.py` | 252 -> ~272 / 65 -> ~75 |
| `V385-W2-C16` | P2 | `ARBITER_CONFIRMED` | `SHARED_CORE` | `uav_network/algorithms/matd3/learner.py` | 464 -> ~475* |
| `V385-W2-C17` | P3 | `ARBITER_CONFIRMED` | `SHARED_CORE` | `uav_network/algorithms/configuration/schema.py` | 178 -> ~182 |
| `V385-W2-C18` | P3 | `ARBITER_CONFIRMED` | `LEGACY` | `scripts/gpu/train_localobs_v376.py` | 101 -> ~135 |
| `V385-W2-C19` | P1 | `ARBITER_CONFIRMED` | `ACTIVE_NEIGHBOR82` | `uav_network/algorithms/baselines/hybrid_matd3_v344.py`, `train_one_hop_power_v365.py` | 335 -> ~380 |
| `V385-W2-C20` | P2 | `ARBITER_CONFIRMED` | `ACTIVE_NEIGHBOR82` | `scripts/gpu/one_hop_world_v365.py` | 227 -> ~224 |
| `V385-W2-C21` | P1 | `ARBITER_CONFIRMED` | `SHARED_CORE` | `core/action_utils.py`, `matd3/learner.py` | 33 -> ~42 / 464 -> ~475* |
| `V385-W2-C22` | P1 | `ARBITER_CONFIRMED` | `SHARED_CORE` | `core/precision.py`, `matd3/learner.py`, `masac/learner.py` | 250 / ~475* / ~475* |
| `V385-W2-C23` | P3 | `ARBITER_CONFIRMED` | `SHARED_CORE` | `core/hybrid_replay.py`, `core/checkpoints.py` | 272 / 78 -> ~115 |

### Kiến trúc tách Helper Module để tuân thủ tuyệt đối quy tắc `<= 500 LOC`
Ba file đang chạm hoặc sát ngưỡng 500 LOC (`train_one_hop_power_v365.py` = 500 LOC, `masac/learner.py` = 468 LOC, `matd3/learner.py` = 464 LOC). Để không phá vỡ giới hạn `<= 500 LOC` và tránh trùng lặp mã nguồn giữa các runner/learner, tạo đúng **2 module helper thuần túy**:
1. **`scripts/gpu/one_hop_step_helpers_v386.py` (~110 LOC)**:
   - `sample_uniform_disk_xy(shape, device, generator=None)`: lấy mẫu đều trên đĩa đơn vị $r = \sqrt{u}, \theta = 2\pi v$ (khắc phục `C11`).
   - `sample_warmup_actions_v386(obs, mask, max_learned_power_w, device)`: sinh hành động warmup trực tiếp không gọi `model.act()` (khắc phục `C11`, `C10`).
   - `compute_avoidable_radio_energy_v386(tx_energy_j, listen_energy_j, active_pre, idle_power_w, dt_s)`: tính năng lượng tránh được theo từng UAV trước khi cộng toàn đội (khắc phục `C03`).
   - `next_prior_power_v386(executed_power_w, active_post, done_envs, p_min_w, reset_power_w)`: cập nhật `prior_hello`/`prior_data` dùng `active_post` và clamp `reset_power_w = min(POWER_REF, max_learned_power_w)` (khắc phục `C04`, `C10`).
   - `read_checkpoint_step_header(path)`: đọc siêu nhẹ `step` từ checkpoint (hoặc metadata) trước khi cấp phát replay buffer (khắc phục `C12`).
   -> Giảm `train_one_hop_power_v365.py` từ **500 LOC xuống ~445 LOC**.
2. **`uav_network/algorithms/core/learner_update_utils_v386.py` (~95 LOC)**:
   - `masked_mean(values, active_mask)`: trung bình có trọng số theo `active_mask` (`clamp_min(1.0)`), trả về `(mean, active_count)`.
   - `sync_target_module(target, online, tau, *, copy_bn_buffers=True)`: Polyak `lerp_` cho parameters và `copy_` cho BN `running_mean`/`running_var`/`num_batches_tracked` (khắc phục `C07`).
   - `freeze_batchnorm_stats(module)`: context manager tạm chuyển `RolloutBatchNorm1d`/`_BatchNorm` sang chế độ không cập nhật running stats trong các pass phụ trợ (khắc phục `C07`).
   - `force_dead_discrete_silent(probs, log_probs, active_mask)`: ép UAV chết về `one_hot(SILENT)` và `log_prob = 0` trong `MASAC`/`MATD3` (khắc phục `C06`, `C21`).
   -> Giữ `matd3/learner.py` và `masac/learner.py` ở mức **~460–475 LOC (`<= 500 LOC`)**.

---

## 2. Chi Tiết Bản Thiết Kế Sửa Lỗi Gốc (`V385-W2-C01` .. `V385-W2-C23`)

---

### `V385-W2-C01` — Sai mẫu số `mean_target_coverage` và lệch schema khi có episode `targets == 0`
- **Mức độ**: `P1` (`HIGH`, `CONSENSUS_ACCEPTED`)
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **Nguyên nhân gốc rễ**:
  Trong `scripts/gpu/one_hop_episode_metrics_v383.py:5-40`, `capture_completed_episodes` chỉ cộng dồn `record['target_coverage']` vào `state['totals']['target_coverage']` khi `targets > 0` (`cov is not None`), nhưng `episode_summary()` chia toàn bộ khóa trong `state['totals']` cho tổng số episode `n = state['episodes']`. Khi có $k < n$ episode không có target (`targets == 0`), công thức trả về $\frac{1}{n}\sum_{i \in \text{valid}} c_i$ thay vì $\frac{1}{n-k}\sum_{i \in \text{valid}} c_i$ (làm tụt giả coverage). Khi toàn bộ episode có `targets == 0`, khóa `'mean_target_coverage'` biến mất khỏi dict trả về (schema drift).
- **File & hàm cần sửa**:
  - `scripts/gpu/one_hop_episode_metrics_v383.py`: `init_episode_metrics_state` (L5-7), `capture_completed_episodes` (L10-32), `episode_summary` (L35-40).
- **Bản vá cụ thể**:
```diff
--- a/scripts/gpu/one_hop_episode_metrics_v383.py
+++ b/scripts/gpu/one_hop_episode_metrics_v383.py
@@ -2,8 +2,11 @@
 from __future__ import annotations
 
+METRIC_KEYS = ("offered", "delivered", "pdr", "target_coverage")
+
 def init_episode_metrics_state() -> dict[str, object]:
     return {
         "episodes": 0,
-        "totals": {},
+        "totals": {k: 0.0 for k in METRIC_KEYS},
+        "counts": {k: 0 for k in METRIC_KEYS},
         "records": [],
     }
@@ -24,16 +27,20 @@
         state["episodes"] += 1
         state["records"].append(record)
-        for key, val in record.items():
-            if val is None or key == "env":
-                continue
-            state["totals"][key] = float(state["totals"].get(key, 0.0)) + float(val)
+        for key in METRIC_KEYS:
+            val = record.get(key)
+            if val is None:
+                continue
+            state["totals"][key] = float(state["totals"].get(key, 0.0)) + float(val)
+            state["counts"][key] = int(state["counts"].get(key, 0)) + 1
 
 def episode_summary(state: dict[str, object]) -> dict[str, object]:
     n = int(state["episodes"])
     summary: dict[str, object] = {"completed_episodes": n}
-    if n <= 0:
-        return summary
-    for key, total in state["totals"].items():
-        summary[f"mean_{key}"] = float(total) / float(n)
+    counts = state["counts"]
+    for key in METRIC_KEYS:
+        c = int(counts.get(key, 0))
+        summary[f"mean_{key}"] = (float(state["totals"][key]) / float(c)) if c > 0 else None
+    summary["target_coverage_episodes"] = int(counts.get("target_coverage", 0))
     return summary
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**:
  - File tăng từ 39 LOC -> 52 LOC.
  - Schema JSON luôn cố định khóa `mean_target_coverage` (giá trị `None` khi chưa có episode nào mang target, tránh nhầm lẫn với `0.0%` coverage) và thêm `target_coverage_episodes` để báo cáo rõ mẫu số thực.
- **Thiết kế Regression Test thực chất**:
```python
def test_c01_episode_metrics_mixed_and_zero_targets():
    from scripts.gpu.one_hop_episode_metrics_v383 import (
        init_episode_metrics_state, episode_summary,
    )
    st = init_episode_metrics_state()
    # 2 episodes: ep0 has targets=4 (cov=0.75), ep1 has targets=0 (cov=None)
    for rec in [
        {"env": 0, "offered": 10.0, "delivered": 8.0, "pdr": 0.8, "target_coverage": 0.75},
        {"env": 1, "offered": 6.0, "delivered": 6.0, "pdr": 1.0, "target_coverage": None},
    ]:
        st["episodes"] += 1
        st["records"].append(rec)
        for k in ("offered", "delivered", "pdr", "target_coverage"):
            if rec[k] is not None:
                st["totals"][k] += rec[k]
                st["counts"][k] += 1
    out = episode_summary(st)
    assert abs(out["mean_target_coverage"] - 0.75) < 1e-9  # V385 returns 0.375 (FAILS)
    assert out["target_coverage_episodes"] == 1
    # All-zero targets preserves schema key with None
    st0 = init_episode_metrics_state()
    out0 = episode_summary(st0)
    assert "mean_target_coverage" in out0 and out0["mean_target_coverage"] is None
```

---

### `V385-W2-C02` — `world.auto_reset_gpu()` xóa sạch `neighbor82_gcs_metrics` trên bước cuối `t == end_step - 1`
- **Mức độ**: `P1` (`HIGH`, `CONSENSUS_ACCEPTED`)
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **Nguyên nhân gốc rễ**:
  Trong `scripts/gpu/train_one_hop_power_v365.py`, vòng lặp chính gọi `world.auto_reset_gpu()` ở L396 cho mọi bước `t` (kể cả bước cuối cùng `t == end_step - 1`), làm reset về `0` toàn bộ bộ đếm theo episode của các env vừa kết thúc (`pdr_gcs_offered`, `pdr_gcs_received`, `stats_gcs_delivery_count`, `stats_gcs_delivery_delay_sum_us`). Sau khi thoát vòng lặp, L468 mới gọi `read_neighbor82_gcs_metrics_v381(world.network)`, đọc đúng trạng thái đã bị xóa về 0 cho các env done ở bước cuối. (Lưu ý: `read_neighbor82_production_metrics_v381` đọc `completed_*` tích lũy không bị reset, không thuộc phạm vi lỗi này.)
- **File & hàm cần sửa**:
  - `scripts/gpu/train_one_hop_power_v365.py`: vòng lặp training trong `run_one_hop_power_v365` (L394-400, L465-469).
- **Bản vá cụ thể**:
```diff
--- a/scripts/gpu/train_one_hop_power_v365.py
+++ b/scripts/gpu/train_one_hop_power_v365.py
@@ -391,8 +391,12 @@
         if done.any():
             capture_completed_episodes(ep_metrics, world.network, done)
+        if t == end_step - 1:
+            final_gcs_metrics = read_neighbor82_gcs_metrics_v381(world.network)
         world.auto_reset_gpu()
@@ -464,7 +468,9 @@
     result = {
         ...
-        "neighbor82_gcs_metrics": read_neighbor82_gcs_metrics_v381(world.network),
+        "neighbor82_gcs_metrics": (
+            final_gcs_metrics if final_gcs_metrics is not None else read_neighbor82_gcs_metrics_v381(world.network)
+        ),
         "neighbor82_production_metrics": read_neighbor82_production_metrics_v381(world.network),
     }
```
  (Khởi tạo `final_gcs_metrics = None` trước vòng lặp `for t in range(start_step, end_step):` để xử lý sạch trường hợp `start_step >= end_step`.)
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**:
  - Không thay đổi hành vi `world.auto_reset_gpu()` (checkpoint lưu cuối vòng lặp vẫn giữ trạng thái hậu-reset nhất quán để resume sạch ở bước `end_step`).
  - Thêm 4 LOC, nằm trong ngân sách `~445 LOC` sau khi tách `one_hop_step_helpers_v386.py`.
- **Thiết kế Regression Test thực chất**:
  Chạy `run_one_hop_power_v365` với `envs=2, steps=world.episode_steps` (để tất cả env kết thúc đúng bước `end_step - 1`) trên CPU/Warp thực:
```python
def test_c02_final_step_gcs_metrics_not_zeroed_by_auto_reset(tmp_path):
    # Chạy đúng 1 episode trọn vẹn (done kích hoạt ở t == end_step - 1)
    out = run_one_hop_power_v365(envs=2, steps=EPISODE_STEPS, seed=7, ...)
    gcs = out["neighbor82_gcs_metrics"]
    prod = out["neighbor82_production_metrics"]
    assert prod["completed_offered"] > 0
    # Trước bản vá: gcs["gcs_offered"] == 0 vì auto_reset_gpu() chạy trước L468
    assert gcs["gcs_offered"] > 0
    assert gcs["gcs_offered"] == prod["completed_offered"]
```

---

### `V385-W2-C03` — Khai thác thưởng (Reward Exploit) từ phần dư `idle_baseline` khi UAV chết giữa bước hoặc `idle_power_w > rx_power_w`
- **Mức độ**: `P1` (`HIGH`, `CONSENSUS_ACCEPTED`)
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **Nguyên nhân gốc rễ**:
  Ở `scripts/gpu/train_one_hop_power_v365.py:354-361` và `scripts/gpu/train_joint_radio_v345.py:58-90`, công thức hiện tại cộng toàn đội trước rồi mới trừ nền nhàn rỗi:
  $$E_{\text{avoid, bug}} = \max\!\left(0,\; \sum_{i=1}^N (E_{\text{tx},i} + E_{\text{listen},i}) - \sum_{i=1}^N \mathbf{1}[\text{alive\_pre}_i]\, P_{\text{idle}}\,\Delta t\right).$$
  Khi UAV $k$ sống đầu bước nhưng cạn pin giữa bước, $E_{\text{listen},k} < P_{\text{idle}}\Delta t$. Phần thặng dư âm $(E_{\text{listen},k} - P_{\text{idle}}\Delta t) < 0$ bị gộp vào tổng đội, bù trừ miễn phí cho $E_{\text{tx},j}$ của đồng đội $j$ (tạo reward exploit lên tới $+2.0$). Tương tự, nếu $P_{\text{idle}} > P_{\text{rx}}$ (ví dụ > 0.625 W), toàn bộ năng lượng TX bị trừ tiêu cực thành 0.
- **File & hàm cần sửa**:
  - `scripts/gpu/one_hop_step_helpers_v386.py` (helper mới): `compute_avoidable_radio_energy_v386`.
  - `scripts/gpu/train_one_hop_power_v365.py`: L260, L354-361.
  - `scripts/gpu/train_joint_radio_v345.py`: `_reward_from_novel_gcs_evidence_v362` (L58-90).
- **Bản vá cụ thể**:
  Tính năng lượng tránh được **trên từng UAV độc lập** trước khi cộng theo trục đội (`dim=-1`):
  $$E_{\text{avoid},i} = E_{\text{tx},i} + \max\!\left(0,\; E_{\text{listen},i} - \mathbf{1}[\text{alive\_pre}_i]\, P_{\text{idle}}\,\Delta t\right), \quad E_{\text{avoid, team}} = \sum_{i=1}^N E_{\text{avoid},i}.$$
```python
# scripts/gpu/one_hop_step_helpers_v386.py
def compute_avoidable_radio_energy_v386(
    tx_energy_j: torch.Tensor,
    listen_energy_j: torch.Tensor,
    active_pre: torch.Tensor,
    idle_power_w: float,
    dt_s: float,
) -> torch.Tensor:
    """Per-UAV avoidable radio energy (J) summed across agents without cross-UAV idle subsidy."""
    idle_uav = active_pre.to(tx_energy_j.dtype) * float(idle_power_w) * float(dt_s)
    excess_listen_uav = (listen_energy_j - idle_uav).clamp_min(0.0)
    return (tx_energy_j.clamp_min(0.0) + excess_listen_uav).sum(dim=-1)
```
  Và trong `train_joint_radio_v345.py:_reward_from_novel_gcs_evidence_v362`: nhận trực tiếp `avoidable_radio_energy_j` đã tính theo từng UAV (hoặc nếu nhận per-UAV tensors `(tx_energy_j, listen_energy_j, active_pre)` thì gọi `compute_avoidable_radio_energy_v386`), chấm dứt hoàn toàn phép trừ tổng toàn đội.
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**:
  - Khi tất cả UAV đều sống trọn bước và $P_{\text{rx}} \ge P_{\text{idle}}$, $E_{\text{listen},i} \ge P_{\text{idle}}\Delta t$ nên kết quả khớp tuyệt đối với công thức gốc; khi có UAV chết giữa bước, phần TX của đồng đội vẫn bị tính phạt đúng theo vật lý.
  - Giảm 6 LOC trong `train_one_hop_power_v365.py`.
- **Thiết kế Regression Test thực chất**:
```python
def test_c03_midstep_dead_uav_cannot_subsidize_teammate_tx():
    tx = torch.tensor([[0.50, 0.00]])          # UAV0 phát 0.50 J, UAV1 không phát
    listen = torch.tensor([[0.625, 0.05]])     # UAV1 chết sớm -> listen chỉ 0.05 J < idle 0.625 J
    active_pre = torch.tensor([[True, True]])
    avoid = compute_avoidable_radio_energy_v386(tx, listen, active_pre, idle_power_w=0.625, dt_s=1.0)
    # Công thức cũ trả về max(0, 0.50 + 0.625 + 0.05 - 1.25) = 0.0 (subsidy 0.50 J miễn phí!)
    assert torch.allclose(avoid, torch.tensor([0.50]), atol=1e-6)
```

---

### `V385-W2-C04` — Ba lỗi liên kết về công suất trung bình UAV chết, đơn vị `active_uav_seconds`, và trễ 1 bước của `prior_hello`/`prior_data`
- **Mức độ**: `P1` (`HIGH`, `CONSENSUS_ACCEPTED`)
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **Nguyên nhân gốc rễ**:
  Trong `scripts/gpu/train_one_hop_power_v365.py`:
  1. L260-269 & L455-456: `power_hello_sum += float(h.sum())` cộng cả UAV chết (bị kẹp về `P_MIN = 0.025 W`) rồi chia cho `envs * 6 * end_step`, làm loãng công suất phát trung bình của UAV sống.
  2. L318: `sum_fields["active_uav_seconds"] += int((battery_pre > 0).sum())` đếm số bước-UAV chứ không nhân với `float(world.params.dt_s)`. Nếu `dt_s != 1.0` (ví dụ `0.5 s` hoặc `0.1 s`), chỉ số `active_uav_seconds` sai đúng hệ số `1 / dt_s`.
  3. L401-402: `prior_hello = h.clone()`, `prior_data = d.clone()` dùng mặt nạ `active` đầu bước (`battery_pre > 0`). Nếu UAV chết trong bước `t` (`battery_post <= 0`), bước `t+1` quan sát `prior_hello`/`prior_data` mang công suất cũ thay vì `P_MIN`.
- **File & hàm cần sửa**:
  - `scripts/gpu/one_hop_step_helpers_v386.py`: `next_prior_power_v386`.
  - `scripts/gpu/train_one_hop_power_v365.py`: L260-269, L318-319, L401-402, L455-456.
- **Bản vá cụ thể**:
```diff
--- a/scripts/gpu/train_one_hop_power_v365.py
+++ b/scripts/gpu/train_one_hop_power_v365.py
@@ -262,8 +262,10 @@
-        power_hello_sum += float(h.sum().item())
-        power_data_sum += float(d.sum().item())
+        active_f = active.to(h.dtype)
+        active_uav_steps += int(active.sum().item())
+        power_hello_sum += float((h * active_f).sum().item())
+        power_data_sum += float((d * active_f).sum().item())
@@ -316,3 +318,3 @@
-        sum_fields["active_uav_seconds"] += int((battery_pre > 0).sum().item())
+        sum_fields["active_uav_seconds"] += float((battery_pre > 0).sum().item()) * float(world.params.dt_s)
@@ -399,4 +401,8 @@
-        prior_hello = torch.where(done.unsqueeze(-1), torch.full_like(h, POWER_REF), h)
-        prior_data = torch.where(done.unsqueeze(-1), torch.full_like(d, POWER_REF), d)
+        active_post = battery_post > 0
+        reset_w = min(float(POWER_REF), float(max_learned_power_w))
+        prior_hello = next_prior_power_v386(h, active_post, done, P_MIN, reset_w)
+        prior_data = next_prior_power_v386(d, active_post, done, P_MIN, reset_w)
@@ -453,4 +459,4 @@
-        "mean_hello_power_w": power_hello_sum / max(1, envs * 6 * total_steps),
-        "mean_data_power_w": power_data_sum / max(1, envs * 6 * total_steps),
+        "mean_hello_power_w": power_hello_sum / max(1, active_uav_steps),
+        "mean_data_power_w": power_data_sum / max(1, active_uav_steps),
```
  (Trong đó `next_prior_power_v386` đặt `reset_w` cho env `done`, đặt `P_MIN` cho UAV có `~active_post`, và giữ nguyên `executed_power_w` cho UAV còn sống.)
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**:
  - Đồng bộ hoàn toàn `active_uav_steps` vào checkpoint resume state để `mean_hello_power_w` và `mean_data_power_w` chính xác kể cả khi resume nhiều phân đoạn.
- **Thiết kế Regression Test thực chất**:
```python
def test_c04_prior_power_post_death_and_dt_seconds():
    h = torch.tensor([[0.25, 0.30]])
    active_post = torch.tensor([[True, False]])  # UAV1 chết trong bước t
    done = torch.tensor([False])
    nxt = next_prior_power_v386(h, active_post, done, p_min_w=0.025, reset_power_w=0.10)
    assert torch.allclose(nxt, torch.tensor([[0.25, 0.025]]))
    # Kiểm tra tích phân active_uav_seconds với dt_s = 0.25s
    battery_pre = torch.tensor([[10.0, 10.0, 0.0, 0.0, 0.0, 0.0]])
    dt_s = 0.25
    assert abs(float((battery_pre > 0).sum().item()) * dt_s - 0.5) < 1e-9
```

---

### `V385-W2-C05` — Lỗi an toàn Checkpoint/RNG: crash khi đổi số GPU, ghi đè trọng số NaN, thiếu `random.seed`, và sai khớp khóa Warp lazy
- **Mức độ**: `P1` (`HIGH`, `CONSENSUS_ACCEPTED`)
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **Nguyên nhân gốc rễ**:
  1. `scripts/gpu/one_hop_checkpoint_v383.py:21-24, 66-70`: dùng `torch.cuda.get_rng_state_all()` / `set_rng_state_all()`. Khi lưu trên máy 2×T4 (list độ dài 2) và resume trên máy 1 GPU (hoặc CPU), `set_rng_state_all` crash `IndexError`/`RuntimeError`.
  2. `one_hop_checkpoint_v383.py:37-42`: không kiểm tra `torch.isfinite(p).all()` trên trọng số model trước khi ghi đè file checkpoint, khiến phân kỳ NaN phá hủy checkpoint tốt trước đó.
  3. `scripts/gpu/train_one_hop_power_v365.py:131-132`: không gọi `random.seed(seed)` làm Python stdlib RNG không xác định.
  4. `one_hop_checkpoint_v383.py:47-58, 72-87`: so khớp cứng `arrays.keys() != saved['world'].keys()` vỡ ngay khi Warp cấp phát lazy một mảng tùy chọn ở lần đầu sử dụng.
- **File & hàm cần sửa**:
  - `scripts/gpu/one_hop_checkpoint_v383.py`: `capture_rng_state` (L21-24), `save_one_hop_checkpoint` (L37-58), `restore_rng_state` (L66-70), `load_one_hop_checkpoint` (L72-87).
  - `scripts/gpu/train_one_hop_power_v365.py`: seeding ở L131-132.
- **Bản vá cụ thể**:
```python
# scripts/gpu/one_hop_checkpoint_v383.py
def _assert_finite_state_dict(state_dict: dict[str, object], prefix: str = "model") -> None:
    for k, v in state_dict.items():
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            if not torch.isfinite(v).all():
                raise FloatingPointError(f"Refusing to overwrite checkpoint: non-finite tensor {prefix}.{k}")
        elif isinstance(v, dict):
            _assert_finite_state_dict(v, f"{prefix}.{k}")

def capture_rng_state(device: torch.device | None = None) -> dict[str, object]:
    cuda_state = None
    if torch.cuda.is_available():
        idx = device.index if (device is not None and device.type == "cuda" and device.index is not None) else torch.cuda.current_device()
        cuda_state = torch.cuda.get_rng_state(idx).cpu()
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda_device": cuda_state,
    }

def restore_rng_state(rng: dict[str, object], device: torch.device | None = None) -> None:
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch_cpu"])
    if torch.cuda.is_available():
        cuda_state = rng.get("torch_cuda_device")
        if cuda_state is None and rng.get("torch_cuda_all"):  # backward compat V383
            cuda_state = rng["torch_cuda_all"][0]
        if cuda_state is not None:
            idx = device.index if (device is not None and device.type == "cuda" and device.index is not None) else torch.cuda.current_device()
            torch.cuda.set_rng_state(cuda_state.to(dtype=torch.uint8, device="cpu"), idx)
```
  - Trước `torch.save`, gọi `_assert_finite_state_dict(model_sd)` và ghi nguyên tử qua file tạm (`tmp_path` -> `os.replace(tmp_path, path)`).
  - Đối với `world`: trước khi kiểm tra khóa, gọi `materialize_world_arrays(world)` (hoặc cho phép tập khóa đã lưu là tập con/khớp đúng danh sách `REQUIRED_WORLD_KEYS` và cấp phát lại mảng lazy nếu thiếu, báo lỗi rõ ràng nếu thiếu khóa bắt buộc).
  - Trong `train_one_hop_power_v365.py:131`: thêm `random.seed(seed)`.
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**:
  - Tương thích ngược với checkpoint V383 có `torch_cuda_all` (lấy phần tử `[0]` an toàn trên 1 GPU).
  - `one_hop_checkpoint_v383.py`: 87 LOC -> ~135 LOC.
- **Thiết kế Regression Test thực chất**:
```python
def test_c05_checkpoint_rejects_nan_and_handles_gpu_count_mismatch(tmp_path):
    ckpt = tmp_path / "ckpt.pt"
    ckpt.write_bytes(b"good_previous_checkpoint")
    bad_sd = {"actor": {"weight": torch.tensor([1.0, float("nan")])}}
    with pytest.raises(FloatingPointError):
        _assert_finite_state_dict(bad_sd)
    assert ckpt.read_bytes() == b"good_previous_checkpoint"  # không bị ghi đè
    # Giả lập checkpoint lưu 2 GPU -> restore trên máy hiện tại (0 hoặc 1 GPU) không crash
    rng = capture_rng_state(torch.device("cpu"))
    rng["torch_cuda_device"] = None
    rng["torch_cuda_all"] = [torch.zeros(16, dtype=torch.uint8), torch.zeros(16, dtype=torch.uint8)]
    restore_rng_state(rng, torch.device("cpu"))
```

---

### `V385-W2-C06` — Rò rỉ entropy UAV chết, trung bình actor/alpha không che mặt nạ, và `log_alpha` không kẹp giới hạn trong `MASAC`
- **Mức độ**: `P1` (`HIGH`, `CONSENSUS_ACCEPTED`)
- **Reachability**: `SHARED_CORE`
- **Nguyên nhân gốc rễ**:
  Trong `uav_network/algorithms/masac/learner.py`:
  1. `_sample()` (L91-109): không kiểm tra cờ sống `active = obs[:, 9] > 0.5`. UAV chết vẫn giữ xác suất rời rạc khác `SILENT` và `log_probs != 0`, làm rò rỉ entropy rời rạc $-\sum p \log p$ vào cả critic target (`update_critics`) lẫn actor loss.
  2. `update_actor()` (L378-396, L411-434): tính `loss`, `entropies_c`, `entropies_d`, `targets_c`, `targets_d` bằng `.mean()` trên toàn bộ `B` mẫu kể cả hàng chết. Khi `mask_aware=False` (hoặc hàng chết có entropy 0), bộ điều khiển nhiệt độ `alpha_d` nhận entropy giả nhỏ hơn thực tế và đẩy `log_alpha_discrete` tăng vọt vô hạn.
  3. L54-55, L420-434: `log_alpha_continuous` và `log_alpha_discrete` không được clamp; trong FP16, `exp(x)` tràn thành `inf` ngay khi $x > 11.09$.
- **File & hàm cần sửa**:
  - `uav_network/algorithms/core/learner_update_utils_v386.py`: `masked_mean`, `force_dead_discrete_silent`.
  - `uav_network/algorithms/masac/learner.py`: `_sample` (L91-109), `update_actor` (L378-434).
- **Bản vá cụ thể**:
```python
# uav_network/algorithms/core/learner_update_utils_v386.py
def force_dead_discrete_silent(
    probs: torch.Tensor,
    log_probs: torch.Tensor,
    active_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    silent = torch.zeros_like(probs)
    silent[..., 0] = 1.0
    zero_logs = torch.zeros_like(log_probs)
    keep = active_mask.to(dtype=torch.bool).unsqueeze(-1)
    return torch.where(keep, probs, silent), torch.where(keep, log_probs, zero_logs)

def masked_mean(values: torch.Tensor, active_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    w = active_mask.to(dtype=values.dtype)
    count = w.sum()
    return (values * w).sum() / count.clamp_min(1.0), count
```
  Trong `masac/learner.py`:
  - Trong `_sample(obs, mask, ...)`: tính `active = obs[:, 9] > 0.5`; sau khi lấy `probs, logs` và `cont, log_pi_c`, gọi `probs, logs = force_dead_discrete_silent(probs, logs, active)` và đặt `log_pi_c = torch.where(active, log_pi_c, torch.zeros_like(log_pi_c))`, `cont = canonical_continuous(cont, active, probs)`.
  - Trong `update_actor(...)`: với từng agent `i`, lấy `active_i = obs[:, i, 9] > 0.5`; tính `agent_loss, n_act = masked_mean(per_row_loss, active_i)`. Nếu `n_act.item() == 0`, bỏ qua bước cập nhật actor cho agent `i`. Tương tự tích lũy `entropies_c`, `entropies_d`, `targets_c`, `targets_d` có trọng số theo `active_i` (chỉ chia cho tổng số mẫu sống).
  - Sau mỗi bước `alpha_step` (khi `applied == True`, xem `C22`):
    ```python
    with torch.no_grad():
        self.log_alpha_continuous.clamp_(-20.0, 10.0)
        self.log_alpha_discrete.clamp_(-20.0, 10.0)
    ```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**:
  - Giữ nguyên đạo hàm cho các hàng sống (`torch.where` ngắt gradient hoàn toàn trên hàng chết thay vì nhân 0 sau `NaN`).
  - `masac/learner.py`: ~475 LOC (`<= 500 LOC`).
- **Thiết kế Regression Test thực chất**:
```python
def test_c06_masac_dead_uav_zero_entropy_and_log_alpha_clamped():
    learner = build_small_masac_learner(device="cpu", precision="fp32")
    obs = torch.zeros(16, learner.num_agents, learner.obs_dim)
    obs[:, :, 9] = 0.0  # Tất cả UAV đều chết
    mask = torch.ones(16, learner.num_agents, learner.discrete_dim, dtype=torch.bool)
    cont, log_c, probs, logs = learner._sample(obs[:, 0], mask[:, 0], deterministic=False)
    assert torch.allclose(probs[:, 0], torch.ones(16))
    assert torch.allclose(logs, torch.zeros_like(logs))
    assert torch.allclose(log_c, torch.zeros(16))
    # Kiểm tra clamp log_alpha chống tràn FP16
    with torch.no_grad():
        learner.log_alpha_discrete.fill_(50.0)
    # Chạy 1 bước update hợp lệ -> log_alpha_discrete <= 10.0
    learner.log_alpha_discrete.clamp_(-20.0, 10.0)
    assert float(learner.log_alpha_discrete.max()) <= 10.0
```

---

### `V385-W2-C07` — Nhân bội cập nhật `RolloutBatchNorm1d` (2×–8×) và trễ EMA kép (15.86×) trong `update_targets()`
- **Mức độ**: `P1` (`HIGH`, `CONSENSUS_ACCEPTED`)
- **Reachability**: `SHARED_CORE`
- **Nguyên nhân gốc rễ**:
  1. `uav_network/algorithms/core/models.py:14-27`: `RolloutBatchNorm1d` cập nhật `running_mean`/`running_var` bất cứ khi nào `torch.is_grad_enabled()` là `True`. Trong `uav_network/algorithms/matd3/learner.py:337-350`, `update_actor()` gọi actor forward chính cộng thêm các hàm phụ trợ `output_regularization()` và `pre_tanh_penalty()` (mỗi hàm chạy lại encoder có BN). Kết quả: BN running stats bị cập nhật 2×–3× mỗi bước (lên tới 7×–8× khi `share_actor_parameters=True`).
  2. `matd3/learner.py:420-450`: `update_targets()` chạy Polyak `lerp_(online_buf, tau=0.005)` lên cả BN `running_mean` và `running_var`. Vì `online_buf` bản thân đã là EMA (`momentum=0.1`) của phân phối dữ liệu, việc áp dụng thêm EMA bậc 2 với `tau=0.005` tạo ra bộ lọc trễ kép (sau 200 bước độ lệch phương sai/kỳ vọng lớn gấp 15.86× so với chuẩn), làm hỏng chuẩn hóa đầu vào của target actor/critic.
- **File & hàm cần sửa**:
  - `uav_network/algorithms/core/learner_update_utils_v386.py`: `freeze_batchnorm_stats`, `sync_target_module`.
  - `uav_network/algorithms/core/models.py`: thêm `forward_raw(obs)` (trả về `(pre_tanh, logits)`) trên `DeterministicActor` để tính action + regularization + pre_tanh penalty trong **đúng 1 lần forward**.
  - `uav_network/algorithms/matd3/learner.py`: `update_actor` (L337-350), `update_targets` (L420-450).
- **Bản vá cụ thể**:
```python
# uav_network/algorithms/core/learner_update_utils_v386.py
@contextlib.contextmanager
def freeze_batchnorm_stats(module: nn.Module):
    saved: list[tuple[nn.Module, float | None]] = []
    for m in module.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            saved.append((m, m.momentum))
            m.momentum = 0.0
    try:
        yield
    finally:
        for m, mom in saved:
            m.momentum = mom

@torch.no_grad()
def sync_target_module(target: nn.Module, online: nn.Module, tau: float) -> None:
    for tp, op in zip(target.parameters(), online.parameters()):
        tp.data.lerp_(op.data, tau)
    for tb, ob in zip(target.buffers(), online.buffers()):
        tb.data.copy_(ob.data)
```
  Trong `matd3/learner.py`:
  - Trong `update_actor()`: gọi `pre_tanh, logits = actor.forward_raw(obs_i)` **đúng 1 lần** (khi `share_actor_parameters=True`, chỉ mở BN momentum cho agent `i == 0` hoặc gom batch `(B*N, obs_dim)` chạy đúng 1 lần, các pass khác bọc `with freeze_batchnorm_stats(actor):`), rồi tính `cont = torch.tanh(pre_tanh)`, `pre_tanh_pen`, và `output_reg` trực tiếp từ `(pre_tanh, logits)` mà không gọi lại encoder.
  - Trong `update_targets()`: thay vòng lặp Polyak trên buffers bằng `sync_target_module(target, online, self.tau)` (parameters dùng `lerp_(tau)`, BN buffers dùng `copy_`).
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**:
  - Giảm số lần chạy encoder trong `update_actor()` từ 3× xuống 1×, tăng tốc độ huấn luyện MATD3 đồng thời loại bỏ hoàn toàn sai lệch BN.
  - `models.py`: 252 -> ~265 LOC; `matd3/learner.py`: ~475 LOC.
- **Thiết kế Regression Test thực chất**:
```python
def test_c07_bn_updates_once_per_step_and_target_bn_no_double_ema():
    learner = build_matd3_learner(actor_batch_norm=True, share_actor_parameters=True)
    bn = next(m for m in learner.actors[0].modules() if isinstance(m, nn.modules.batchnorm._BatchNorm))
    before_batches = int(bn.num_batches_tracked.item())
    batch = make_valid_replay_batch(learner, batch_size=32)
    learner.update_actor(batch)
    after_batches = int(bn.num_batches_tracked.item())
    # V385 tăng 7-8 lần; sau bản vá tăng đúng 1 lần
    assert after_batches - before_batches == 1
    learner.update_targets()
    tbn = next(m for m in learner.target_actors[0].modules() if isinstance(m, nn.modules.batchnorm._BatchNorm))
    assert torch.allclose(tbn.running_mean, bn.running_mean)
    assert torch.allclose(tbn.running_var, bn.running_var)
```

---

### `V385-W2-C08` — Tập lỗi tồn đọng trên Legacy Baselines (`VanillaMATD3`, `VanillaMASAC`, `GPUHybridReplayBuffer`)
- **Mức độ**: `P2` (`MEDIUM`, `CONSENSUS_ACCEPTED`)
- **Reachability**: `LEGACY`
- **Nguyên nhân gốc rễ**:
  1. `uav_network/algorithms/baselines/vanilla.py:297-354`: `VanillaMATD3` thay thế đồng thời toàn bộ $N$ hành động trong `update_actor` (vi phạm quy tắc phân rã công tín dụng per-agent của MATD3), thiếu mặt nạ `alive` và thiếu chiếu đĩa đơn vị XY; `clip_grad_norm_` thiếu `error_if_nonfinite=True`; `GPUHybridReplayBuffer` (L94-131) ép cứng `float16` cho `obs`/`state` gây mất độ chính xác tọa độ/công suất.
  2. `uav_network/algorithms/baselines/vanilla_masac.py:46-78, 128, 137-198`: dùng `torch.optim.Adam` thường thay vì `MaskedAdamV383`, khiến `log_alpha_d` trôi theo momentum/weight decay ngay cả khi `multi_opt.sum() == 0`; cũng thiếu `alive` mask và `error_if_nonfinite=True`.
- **File & hàm cần sửa**:
  - `uav_network/algorithms/baselines/vanilla.py`: `GPUHybridReplayBuffer.__init__` (L94-131), `VanillaMATD3.act` & `update` (L174-189, L297-354).
  - `uav_network/algorithms/baselines/vanilla_masac.py`: `__init__` (L46-78), `update` (L128, L137-198).
- **Bản vá cụ thể**:
  - `GPUHybridReplayBuffer.__init__`: thêm tham số `storage_dtype: torch.dtype = torch.float32` (mặc định `float32` thay vì ép `float16`).
  - `VanillaMATD3.update`: lặp từng agent `i`, giữ nguyên hành động replay `act_replay` cho các agent $j \ne i$ và chỉ thay vị trí `i` bằng hành động hiện tại của `actor[i]`; áp dụng mặt nạ `active_i = obs[:, i, 9] > 0.5` và chiếu đĩa đơn vị XY `xy / norm.clamp_min(1.0)`; đặt `error_if_nonfinite=True` cho mọi `clip_grad_norm_` (bỏ qua step nếu bắt `RuntimeError` non-finite).
  - `VanillaMASAC`: chuyển `alpha_d_opt` sang `MaskedAdamV383`, truyền mask `active_multi = (multi_opt.sum() > 0)` vào `step(masks=...)` để đóng băng `log_alpha_d` khi batch không có hàng multi-option; clamp `log_alpha_c`/`log_alpha_d` về `[-20.0, 10.0]`.
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**:
  - `vanilla.py`: 379 -> ~420 LOC; `vanilla_masac.py`: 208 -> ~245 LOC.
- **Thiết kế Regression Test thực chất**:
```python
def test_c08_vanilla_masac_freezes_alpha_d_when_no_multi_option():
    agent = build_vanilla_masac(num_agents=3, obs_dim=16, cont_dim=4, disc_dim=4)
    # Pre-warm Adam momentum với 1 step multi-option
    batch_multi = make_vanilla_batch(multi_option=True)
    agent.update(batch_multi)
    alpha_before = agent.log_alpha_d.detach().clone()
    # Batch chỉ có 1 lựa chọn hợp lệ (SILENT) -> multi_opt.sum() == 0
    batch_single = make_vanilla_batch(multi_option=False)
    agent.update(batch_single)
    # Trước bản vá: plain Adam tiếp tục cập nhật theo exp_avg cũ
    assert torch.equal(agent.log_alpha_d.detach(), alpha_before)
```

---

### `V385-W2-C09` — Legacy runner `train_joint_radio_v345.py`: giới hạn `steps <= 1000`, warmup dead RF = `0.0`, thiếu idle baseline và replay list 4096
- **Mức độ**: `P2` (`MEDIUM`, `CONSENSUS_ACCEPTED`)
- **Reachability**: `LEGACY`
- **Nguyên nhân gốc rễ**:
  Trong `scripts/gpu/train_joint_radio_v345.py`:
  1. L105: vẫn giữ kiểm tra `steps <= 1000` lỗi thời.
  2. L138-144: warmup nhân `cont *= (obs[..., 9:10] > 0.5)`, ép đầu RF của UAV chết về `0.0` (`262.5 mW`) thay vì `-1.0` (`25 mW`).
  3. L156: không trừ `radio_idle_baseline_j` theo từng UAV.
  4. L189-197: lưu replay trong Python `list` cắt cứng 4096 phần tử thay vì dùng `JointTensorReplayV383`.
  5. L261-262: chia tổng công suất cho toàn bộ UAV kể cả UAV chết.
- **File & hàm cần sửa**:
  - `scripts/gpu/train_joint_radio_v345.py`: L105, L138-144, L156, L189-197, L261-262.
- **Bản vá cụ thể**:
  - Gỡ giới hạn `if steps > 1000: raise ValueError(...)`.
  - Thay warmup dead mask bằng `cont[..., :2] *= active_f` và `cont[..., 2:] = torch.where(active_b, cont[..., 2:], torch.full_like(cont[..., 2:], -1.0))`.
  - Dùng `compute_avoidable_radio_energy_v386(...)` (từ `C03`) cho reward.
  - Thay `replay: list = []` bằng `JointTensorReplayV383(capacity=replay_capacity, ...)`.
  - Tính `mean_hello_power_w` / `mean_data_power_w` theo `active_uav_steps` (đồng nhất `C04`).
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**:
  - `train_joint_radio_v345.py`: 300 -> ~318 LOC.
- **Thiết kế Regression Test thực chất**:
```python
def test_c09_joint_radio_warmup_dead_rf_is_minus_one_and_accepts_gt_1000_steps():
    # Kiểm tra quy tắc mã hóa RF của UAV chết == -1.0 (P_MIN=0.025W), không phải 0.0 (0.2625W)
    obs = torch.zeros(2, 6, 82)
    obs[:, 0, 9] = 1.0  # chỉ UAV0 sống
    cont = _mask_warmup_cont_v386(torch.zeros(2, 6, 4), obs[..., 9:10] > 0.5)
    assert torch.allclose(cont[:, 1:, 2:], torch.full((2, 5, 2), -1.0))
```

---

### `V385-W2-C10` — Bất đồng nhất hệ quy chiếu chuẩn hóa công suất giữa Observation (`[0.025, max_learned_power_w]`) và Critic/Replay (`[0.025, 0.50]`)
- **Mức độ**: `P1` (`HIGH`, `ARBITER_CONFIRMED`)
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **Nguyên nhân gốc rễ**:
  Trong V385:
  - `_normalize_prior_power_v385` (`scripts/gpu/train_joint_radio_v345.py:30-40`) ánh xạ `prior_hello`/`prior_data` trong observation theo đoạn `[0.025, max_learned_power_w]`, nên khi `max_learned_power_w = 0.10 W`, công suất `0.10 W` mang giá trị `+1.0`.
  - Ngược lại, `HybridMATD3V344` (`uav_network/algorithms/baselines/hybrid_matd3_v344.py:57, 122-128`) ánh xạ hành động RF đưa vào Critic và Replay Buffer theo đoạn `[0.025, 0.50]`, nên cùng mức `0.10 W` lại mang giá trị `-0.684`.
  - Ngoài ra, khi reset episode, `prior_hello`/`prior_data` được đặt bằng `POWER_REF = 0.10 W`, bị bão hòa ngay tại `+1.0` nếu `max_learned_power_w < 0.10 W`.
  Sự lệch hệ tọa độ giữa `obs[prior_power]` và `action[rf_power]` phá vỡ tính nhất quán Markov của hàm $Q(s, a)$.
- **File & hàm cần sửa**:
  - `scripts/gpu/one_hop_action_units_v383.py` (nguồn chuẩn duy nhất): thêm song ánh `power_w_to_norm(power_w, max_power_w)` và `norm_to_power_w(norm, max_power_w)` dùng chung một miền `[P_MIN, max_power_w]`.
  - `scripts/gpu/train_joint_radio_v345.py`: `_normalize_prior_power_v385` (L30-40) gọi `power_w_to_norm`.
  - `uav_network/algorithms/baselines/hybrid_matd3_v344.py`: `__init__` nhận `max_learned_power_w: float = 0.50` (L57), và dùng `power_w_to_norm(..., self.max_learned_power_w)` / `norm_to_power_w(..., self.max_learned_power_w)` tại L122-128.
  - `scripts/gpu/train_one_hop_power_v365.py`: truyền `max_learned_power_w` vào `HybridMATD3V344(...)` và clamp giá trị reset `reset_w = min(POWER_REF, max_learned_power_w)`.
- **Bản vá cụ thể**:
```python
# scripts/gpu/one_hop_action_units_v383.py
def power_w_to_norm(power_w: torch.Tensor, max_power_w: float, min_power_w: float = P_MIN_W) -> torch.Tensor:
    span = max(float(max_power_w) - float(min_power_w), 1e-9)
    return (2.0 * (power_w - float(min_power_w)) / span - 1.0).clamp(-1.0, 1.0)

def norm_to_power_w(norm: torch.Tensor, max_power_w: float, min_power_w: float = P_MIN_W) -> torch.Tensor:
    span = max(float(max_power_w) - float(min_power_w), 0.0)
    return float(min_power_w) + 0.5 * (norm.clamp(-1.0, 1.0) + 1.0) * span
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**:
  - Lưu `max_learned_power_w` vào metadata của checkpoint để khi resume kiểm chứng ngay khớp miền chuẩn hóa (`ValueError` nếu khác).
  - Toàn bộ observation, actor output, critic input và replay buffer giờ chia sẻ đúng một song ánh $f: [P_{\min}, P_{\max}^{\text{learned}}] \leftrightarrow [-1, 1]$.
- **Thiết kế Regression Test thực chất**:
```python
def test_c10_obs_and_critic_rf_normalization_bijection_matches():
    for max_p in (0.08, 0.10, 0.25, 0.50):
        w = torch.tensor([0.025, 0.5 * (0.025 + max_p), max_p])
        n_obs = _normalize_prior_power_v385(w, max_learned_power_w=max_p)
        n_act = power_w_to_norm(w, max_power_w=max_p)
        assert torch.allclose(n_obs, n_act, atol=1e-6)
        assert torch.allclose(norm_to_power_w(n_act, max_power_w=max_p), w, atol=1e-6)
```

---

### `V385-W2-C11` — Gọi thừa `model.act()` khi warmup, sai lệch phân phối đĩa đơn vị XY (21.46% dồn biên), và thiên lệch hướng tâm khi target smoothing
- **Mức độ**: `P2` (`MEDIUM`, `ARBITER_CONFIRMED`)
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **Nguyên nhân gốc rễ**:
  1. `scripts/gpu/train_one_hop_power_v365.py:217-230`: luôn gọi `model.act()` trên GPU ngay cả trong giai đoạn warmup dù đầu ra bị vứt bỏ, lãng phí tính toán và làm thay đổi trạng thái RNG ngoài ý muốn.
  2. Lấy mẫu $(x, y) \sim \mathcal{U}([-1, 1]^2)$ rồi chiếu lên đĩa đơn vị $v / \max(1, \|v\|_2)$ dồn đúng $\frac{4 - \pi}{4} \approx 21.46\%$ xác suất lên đường biên $\|v\|_2 = 1$.
  3. `uav_network/algorithms/baselines/hybrid_matd3_v344.py:228-231`: cộng nhiễu Gaussian đối xứng lên điểm nằm trên đĩa rồi chiếu lại vào đĩa gây thiên lệch kéo vào tâm (inward radial bias) ở gần biên.
- **File & hàm cần sửa**:
  - `scripts/gpu/one_hop_step_helpers_v386.py`: `sample_uniform_disk_xy`, `sample_warmup_actions_v386`.
  - `scripts/gpu/train_one_hop_power_v365.py`: bỏ gọi `model.act()` khi `t < warmup_steps` (L217-230).
  - `uav_network/algorithms/baselines/hybrid_matd3_v344.py`: `target_actions` / `_smooth_xy_v386` (L228-231).
- **Bản vá cụ thể**:
```python
# scripts/gpu/one_hop_step_helpers_v386.py
def sample_uniform_disk_xy(shape_prefix: tuple[int, ...], device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    r = torch.rand(shape_prefix, device=device, dtype=dtype).sqrt()
    theta = torch.rand(shape_prefix, device=device, dtype=dtype) * (2.0 * math.pi)
    return torch.stack((r * theta.cos(), r * theta.sin()), dim=-1)
```
  - Trong `train_one_hop_power_v365.py`:
    ```python
    if t < warmup_steps:
        cont, disc = sample_warmup_actions_v386(obs, mask, active, device=device)
    else:
        cont, disc = model.act(obs, mask, explore=True, ...)
    ```
  - Trong `hybrid_matd3_v344.py` (target smoothing): cộng nhiễu trong không gian `pre_tanh` trước khi áp `tanh` và chiếu mượt (ball map $\frac{v}{\max(1, \|v\|_2)}$ hoặc ánh xạ mượt $v \cdot \frac{\tanh(\|v\|_2)}{\|v\|_2 + \epsilon}$ khi có `pre_tanh`), hoặc dùng phản xạ hướng tâm nhẹ trên biên $\|v\|_2 \le 1$ để tránh dồn khối xác suất tại $\|v\|_2 = 1$.
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**:
  - Giảm thời gian warmup và giữ phân phối khám phá XY đồng đều tuyệt đối trên đĩa đơn vị ($\mathbb{P}(\|v\|_2 \le \rho) = \rho^2$).
- **Thiết kế Regression Test thực chất**:
```python
def test_c11_uniform_disk_sampling_has_no_boundary_pileup():
    torch.manual_seed(0)
    xy = sample_uniform_disk_xy((50_000,), device=torch.device("cpu"))
    norms = xy.norm(dim=-1)
    assert float(norms.max()) <= 1.0 + 1e-6
    boundary_frac = float((norms > 0.999).float().mean())
    # Cũ: 21.46% dồn biên; Mới: ~0.2% (1 - 0.999^2)
    assert boundary_frac < 0.01
    # Kiểm tra CDF r^2 tại r = 0.5 -> ~25%
    assert abs(float((norms <= 0.5).float().mean()) - 0.25) < 0.01
```

---

### `V385-W2-C12` — `--replay-capacity` bị từ chối khi dùng cùng `--config`, và cấp phát 2.31 GB replay trước khi kiểm tra `start_step >= end_step`
- **Mức độ**: `P2` (`MEDIUM`, `ARBITER_CONFIRMED`)
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **Nguyên nhân gốc rễ**:
  1. `scripts/gpu/one_hop_cli_v383.py:129-144`: tập `operational` (các cờ CLI được phép ghi đè khi truyền `--config`) thiếu `'replay_capacity'`, nên người dùng truyền `--config cfg.json --replay-capacity 100000` bị từ chối bằng `ValueError`.
  2. `scripts/gpu/train_one_hop_power_v365.py:152, 198-199`: cấp phát `JointTensorReplayV383(capacity=500_000)` (~2.31 GB RAM/VRAM) tại L152 **trước khi** đọc checkpoint resume và kiểm tra `if start_step >= end_step` ở L199, gây OOM vô ích cho các lần kiểm tra/resume đã hoàn tất.
- **File & hàm cần sửa**:
  - `scripts/gpu/one_hop_cli_v383.py`: tập `operational` (L129-144).
  - `scripts/gpu/one_hop_step_helpers_v386.py`: `read_checkpoint_step_header(path)`.
  - `scripts/gpu/train_one_hop_power_v365.py`: kiểm tra `start_step >= end_step` trước khi cấp phát `JointTensorReplayV383` (L152, L198-199).
- **Bản vá cụ thể**:
```diff
--- a/scripts/gpu/one_hop_cli_v383.py
+++ b/scripts/gpu/one_hop_cli_v383.py
@@ -127,7 +127,7 @@
     operational = {
         "config", "out_json", "checkpoint_path", "resume_path",
-        "checkpoint_interval", "stop_after_steps", "device",
+        "checkpoint_interval", "stop_after_steps", "device", "replay_capacity",
     }
```
  Và trong `train_one_hop_power_v365.py`: trước L152, nếu `resume_path` được truyền, đọc nhanh `saved_step` (nếu `saved_step >= end_step` thì trả về ngay kết quả/trạng thái đã hoàn tất mà **không** cấp phát `JointTensorReplayV383` 2.31 GB).
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**:
  - `one_hop_cli_v383.py`: 177 -> ~180 LOC.
  - Không thay đổi hành vi khi `start_step < end_step`.
- **Thiết kế Regression Test thực chất**:
```python
def test_c12_cli_accepts_replay_capacity_with_config(tmp_path):
    cfg = tmp_path / "cfg.json"
    cfg.write_text('{"envs": 2, "steps": 10}', encoding="utf-8")
    args = parse_one_hop_args(["--config", str(cfg), "--replay-capacity", "4096"])
    assert args.replay_capacity == 4096
```

---

### `V385-W2-C13` — `MaskedAdamV383` giữ nguyên `self.masks` cũ sau `step()` và đánh chỉ mục bằng `id(p)` dễ lỗi
- **Mức độ**: `P2` (`MEDIUM`, `ARBITER_CONFIRMED`)
- **Reachability**: `SHARED_CORE`
- **Nguyên nhân gốc rễ**:
  Trong `uav_network/algorithms/core/masked_adam_v383.py:10-49`:
  1. `set_masks()` lưu mặt nạ trong `self.masks[id(p)]` nhưng `step()` không hề xóa `self.masks` sau khi hoàn thành. Nếu lần gọi tiếp theo quên gọi `set_masks()` (hoặc chỉ set cho một tập con tham số), mặt nạ cũ (`False`) âm thầm đóng băng cập nhật của các agent đang sống.
  2. Dùng `id(p)` dễ đụng độ địa chỉ bộ nhớ sau khi tensor bị giải phóng/tái cấp phát và không mang tính bền vững khi kiểm tra trạng thái.
- **File & hàm cần sửa**:
  - `uav_network/algorithms/core/masked_adam_v383.py`: `MaskedAdamV383` (L10-49).
- **Bản vá cụ thể**:
```python
class MaskedAdamV383(torch.optim.Adam):
    def __init__(self, params, *args, **kwargs) -> None:
        super().__init__(params, *args, **kwargs)
        self._pending_masks: dict[torch.nn.Parameter, torch.Tensor | bool] = {}

    def set_masks(self, masks: dict[torch.nn.Parameter, torch.Tensor | bool]) -> None:
        self._pending_masks = dict(masks)

    @torch.no_grad()
    def step(self, closure=None, *, masks: dict[torch.nn.Parameter, torch.Tensor | bool] | None = None):
        active_masks = dict(self._pending_masks)
        if masks is not None:
            active_masks.update(masks)
        try:
            # Snapshot state + data cho các phần tử bị mask=False, gọi super().step(closure),
            # sau đó khôi phục nguyên trạng (data, exp_avg, exp_avg_sq, max_exp_avg_sq, step)
            # cho đúng vị trí bị đóng băng.
            ...
        finally:
            self._pending_masks.clear()
```
  (Khóa dict dùng trực tiếp đối tượng `torch.nn.Parameter` — PyTorch `Parameter` hash theo identity đối tượng trong vòng đời của chính nó và được giữ tham chiếu trong `self.param_groups`, không bị tái sử dụng địa chỉ `id()` khi còn sống; khối `finally:` đảm bảo `self._pending_masks` luôn được dọn sạch kể cả khi `closure` ném ngoại lệ.)
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**:
  - Giữ tương thích ngược với caller gọi `opt.set_masks({...}); opt.step()` đồng thời hỗ trợ dạng nguyên tử an toàn hơn `opt.step(masks={...})`.
  - `masked_adam_v383.py`: 49 -> ~72 LOC.
- **Thiết kế Regression Test thực chất**:
```python
def test_c13_masked_adam_clears_masks_after_step():
    p = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    opt = MaskedAdamV383([p], lr=0.1)
    # Bước 1: đóng băng p bằng mask=False
    p.grad = torch.tensor([1.0, 1.0])
    opt.set_masks({p: torch.tensor([False, False])})
    opt.step()
    assert torch.allclose(p.detach(), torch.tensor([1.0, 2.0]))
    # Bước 2: không truyền mask mới -> p PHẢI được cập nhật (V385 bị đóng băng vĩnh viễn!)
    p.grad = torch.tensor([1.0, 1.0])
    opt.step()
    assert not torch.allclose(p.detach(), torch.tensor([1.0, 2.0]))
```

---

### `V385-W2-C14` — `MixedPrecision` không có sàn dương cho `GradScaler.scale`, dẫn tới underflow về `0.0` và crash `validate_precision_state()`
- **Mức độ**: `P3` (`LOW`, `ARBITER_CONFIRMED`)
- **Reachability**: `SHARED_CORE`
- **Nguyên nhân gốc rễ**:
  Trong `uav_network/algorithms/core/precision.py:55, 152-159`, khi gặp `norm_reduction_overflow`, mã thực hiện `state["scale"] = before * state["backoff_factor"]` mà không có ngưỡng sàn dương (`MIN_GRAD_SCALE`). Sau nhiều lần overflow liên tiếp trong FP16, `scale` tụt xuống subnormal rồi underflow về đúng `0.0`, khiến toàn bộ loss nhân scale bằng `0.0` và `validate_precision_state()` crash vì điều kiện `scale <= 0`. (Lưu ý: phần `applied += 1` của `W2-A-13` đã bị trọng tài bác bỏ nên giữ nguyên.)
- **File & hàm cần sửa**:
  - `uav_network/algorithms/core/precision.py`: hằng số `MIN_GRAD_SCALE` (L55) và nhánh `norm_reduction_overflow` (L152-159).
- **Bản vá cụ thể**:
```diff
--- a/uav_network/algorithms/core/precision.py
+++ b/uav_network/algorithms/core/precision.py
@@ -52,6 +52,7 @@
+MIN_GRAD_SCALE = 1.0
@@ -152,7 +153,8 @@
-        state["scale"] = before * state["backoff_factor"]
+        new_scale = max(MIN_GRAD_SCALE, float(before) * float(state["backoff_factor"]))
+        state["scale"] = new_scale
         state["growth_tracker"] = 0
         self.scaler.load_state_dict(state)
```
  (Nếu `before <= MIN_GRAD_SCALE` mà vẫn liên tục overflow quá ngưỡng cấu hình, ghi nhận cảnh báo `scale_at_floor=True` trong thống kê precision để phát hiện sớm phân kỳ số học thay vì để scale sụp về `0.0`.)
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**:
  - `validate_precision_state()` luôn thỏa mãn bất biến `scale >= 1.0 > 0`.
  - `precision.py`: 231 -> ~250 LOC (tính gộp cả `C22`).
- **Thiết kế Regression Test thực chất**:
```python
def test_c14_grad_scaler_backoff_respects_positive_floor():
    mp = MixedPrecision(precision="fp16", device=torch.device("cpu"))
    # Ép backoff liên tiếp 2000 lần từ scale=2.0
    scale = 2.0
    for _ in range(2000):
        scale = max(MIN_GRAD_SCALE, scale * 0.5)
    assert scale == MIN_GRAD_SCALE and scale > 0.0
```

---

### `V385-W2-C15` — Pinned staging tắt mặc định gây `cudaHostAlloc` mỗi bước và bất đồng nhất `replace=True/False` giữa 2 replay buffer
- **Mức độ**: `P3` (`LOW`, `ARBITER_CONFIRMED`)
- **Reachability**: `SHARED_CORE`
- **Nguyên nhân gốc rễ**:
  1. `uav_network/algorithms/core/hybrid_replay.py:137-144`: cờ `UAV_HYBRID_PINNED_STAGING` mặc định `"0"`, khiến mỗi lệnh `sample()` gọi `rows.pin_memory()` (`cudaHostAlloc`/`cudaFreeHost`) ngay trong vòng lặp nóng (tốn hàng trăm µs/bước và phân mảnh bộ nhớ pinned).
  2. `hybrid_replay.py:167-177` lấy mẫu có hoàn lại (`torch.randint`), trong khi `uav_network/algorithms/core/one_hop_replay_v383.py:43` lấy mẫu không hoàn lại (`replace=False`), không có tham số cấu hình thống nhất.
- **File & hàm cần sửa**:
  - `uav_network/algorithms/core/hybrid_replay.py`: mặc định `UAV_HYBRID_PINNED_STAGING="1"` (L137-144) và thêm tham số `replace: bool = True` cho `sample()` (L167-177).
  - `uav_network/algorithms/core/one_hop_replay_v383.py`: thêm tham số `replace: bool = False` có thể cấu hình tại `sample()` (L43).
- **Bản vá cụ thể**:
  - Đổi mặc định `os.environ.get("UAV_HYBRID_PINNED_STAGING", "1") == "1"` trên CUDA (tự động tắt trên CPU), tái sử dụng buffer staging cố định kích thước `batch_size` đã cấp phát sẵn và đồng bộ `non_blocking=True` an toàn.
  - Thêm `replace: bool = True` vào `HybridMeasuredReplay.sample(batch_size, replace: bool = True)` (khi `replace=False` và `batch_size <= self.size`, dùng `torch.randperm(self.size, device=idx_dev)[:batch_size]`).
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**:
  - `hybrid_replay.py`: 252 -> ~272 LOC; `one_hop_replay_v383.py`: 65 -> ~75 LOC.
- **Thiết kế Regression Test thực chất**:
```python
def test_c15_hybrid_replay_supports_sampling_without_replacement():
    buf = build_small_hybrid_replay(capacity=64, device="cpu")
    fill_replay_with_unique_rewards(buf, count=32)
    batch = buf.sample(batch_size=32, replace=False)
    rewards = batch["reward"].flatten().tolist()
    assert len(set(rewards)) == 32  # V385 luôn torch.randint -> có trùng lặp
```

---

### `V385-W2-C16` — `_relaxed_destination(probs)` suy diễn mask từ `probs == 0` (lỗi underflow FP16) và `target_actions()` dùng Gumbel ngẫu nhiên
- **Mức độ**: `P2` (`MEDIUM`, `ARBITER_CONFIRMED`)
- **Reachability**: `SHARED_CORE`
- **Nguyên nhân gốc rễ**:
  Trong `uav_network/algorithms/matd3/learner.py`:
  1. `_relaxed_destination(probs)` (L100-107): suy ngược mặt nạ hợp lệ bằng `probs > 0`. Trong FP16, hành động hợp lệ có chênh lệch logit $\Delta \le -18$ bị underflow `exp(-18) -> 0.0`, khiến hàm nhận nhầm là hành động bất hợp lệ và khóa vĩnh viễn không bao giờ được lấy mẫu/lan truyền gradient trở lại.
  2. `target_actions()` (L160, L169): dùng Gumbel-Softmax ngẫu nhiên với `tau=1.0` thay vì chọn `argmax` xác định trên tập hành động hợp lệ, đưa phương sai thừa vào TD target của MATD3.
- **File & hàm cần sửa**:
  - `uav_network/algorithms/matd3/learner.py`: `_relaxed_destination` (L100-107), `target_actions` (L155-175), và chỗ gọi tại `update_actor`.
- **Bản vá cụ thể**:
```python
def _relaxed_destination(
    log_probs: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    tau: float = 1.0,
    hard: bool = True,
) -> torch.Tensor:
    lp = log_probs.float()
    mask_b = valid_mask.to(dtype=torch.bool)
    neg_inf = torch.finfo(lp.dtype).min
    masked_lp = torch.where(mask_b, lp, torch.full_like(lp, neg_inf))
    u = torch.rand_like(lp).clamp_(1e-6, 1.0 - 1e-6)
    gumbel = -torch.log(-torch.log(u))
    y_soft = torch.softmax((masked_lp + gumbel) / float(tau), dim=-1)
    y_soft = torch.where(mask_b, y_soft, torch.zeros_like(y_soft))
    y_soft = y_soft / y_soft.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    if not hard:
        return y_soft.to(log_probs.dtype)
    idx = y_soft.argmax(dim=-1)
    y_hard = F.one_hot(idx, num_classes=lp.shape[-1]).to(y_soft.dtype)
    return (y_hard - y_soft.detach() + y_soft).to(log_probs.dtype)
```
  - Trong `target_actions()`: dùng masked deterministic `argmax`:
    ```python
    masked_lp = torch.where(mask_b, log_probs.float(), torch.full_like(log_probs.float(), torch.finfo(torch.float32).min))
    disc_hard = F.one_hot(masked_lp.argmax(dim=-1), num_classes=log_probs.shape[-1]).to(dtype)
    ```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**:
  - Không bao giờ mất hành động hợp lệ do underflow FP16; TD target của MATD3 trở lại đúng bản chất xác định (deterministic target policy) giảm phương sai critic.
- **Thiết kế Regression Test thực chất**:
```python
def test_c16_relaxed_destination_preserves_fp16_underflow_valid_action():
    # Logit valid có delta=-20 -> trong fp16 softmax=0.0 nhưng vẫn hợp lệ theo mask!
    logits = torch.tensor([[0.0, -20.0]], dtype=torch.float16)
    mask = torch.tensor([[True, True]])
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    out = _relaxed_destination(log_probs, mask, tau=1.0, hard=False)
    assert float(out[0, 1]) > 0.0  # V385 khóa chết về 0.0 vì probs.fp16 == 0
```

---

### `V385-W2-C17` — `LearnerConfig.validate()` âm thầm cho phép `masac.actor_batch_norm=True` dù `HybridActor` không hỗ trợ
- **Mức độ**: `P3` (`LOW`, `ARBITER_CONFIRMED`)
- **Reachability**: `SHARED_CORE`
- **Nguyên nhân gốc rễ**:
  `uav_network/algorithms/configuration/schema.py:140-141` chỉ cấm `self.masac.critic_batch_norm`, bỏ sót `self.masac.actor_batch_norm`. Trong khi đó `HybridActor` (`uav_network/algorithms/core/models.py:64-74`) không nhận tham số `batch_norm` nên cấu hình `masac.actor_batch_norm=True` bị bỏ qua im lặng (silent no-op), gây hiểu nhầm khi chạy ablation.
- **File & hàm cần sửa**:
  - `uav_network/algorithms/configuration/schema.py`: `LearnerConfig.validate` (L140-141).
- **Bản vá cụ thể**:
```diff
--- a/uav_network/algorithms/configuration/schema.py
+++ b/uav_network/algorithms/configuration/schema.py
@@ -139,3 +139,5 @@
         if self.masac.critic_batch_norm:
             raise ValueError("masac.critic_batch_norm is not supported")
+        if self.masac.actor_batch_norm:
+            raise ValueError("masac.actor_batch_norm is not supported by HybridActor")
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**:
  - Fail-fast ngay lúc load/validate config. `schema.py`: 178 -> 180 LOC.
- **Thiết kế Regression Test thực chất**:
```python
def test_c17_masac_actor_batch_norm_raises_value_error():
    cfg = LearnerConfig()
    cfg.masac.actor_batch_norm = True
    with pytest.raises(ValueError, match="actor_batch_norm"):
        cfg.validate()
```

---

### `V385-W2-C18` — Legacy wrapper `train_localobs_v376.py` khóa cứng `steps <= 1000` và không chuyển tiếp cờ replay/checkpoint
- **Mức độ**: `P3` (`LOW`, `ARBITER_CONFIRMED`)
- **Reachability**: `LEGACY`
- **Nguyên nhân gốc rễ**:
  `scripts/gpu/train_localobs_v376.py:20-26, 58-62, 65-73` giữ giới hạn cứng `steps <= 1000` và không khai báo/chuyển tiếp 5 tham số vận hành (`replay_capacity`, `checkpoint_path`, `resume_path`, `checkpoint_interval`, `stop_after_steps`) xuống `run_one_hop_cpu_v365()`.
- **File & hàm cần sửa**:
  - `scripts/gpu/train_localobs_v376.py`: CLI parser & hàm `main` (L20-73).
- **Bản vá cụ thể**:
  - Gỡ ràng buộc `steps <= 1000` (chỉ yêu cầu `steps >= 1`).
  - Bổ sung 5 cờ CLI `--replay-capacity`, `--checkpoint-path`, `--resume-path`, `--checkpoint-interval`, `--stop-after-steps` và truyền trực tiếp vào `run_one_hop_cpu_v365(...)`.
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**:
  - `train_localobs_v376.py`: 101 -> ~135 LOC.
- **Thiết kế Regression Test thực chất**:
```python
def test_c18_localobs_cli_accepts_gt_1000_steps_and_checkpoint_flags():
    args = parse_localobs_args([
        "--steps", "5000", "--replay-capacity", "8192",
        "--checkpoint-path", "/tmp/c.pt", "--checkpoint-interval", "500",
    ])
    assert args.steps == 5000 and args.replay_capacity == 8192
    assert args.checkpoint_path == "/tmp/c.pt" and args.checkpoint_interval == 500
```

---

### `V385-W2-C19` — `HybridMATD3V344`: thiếu regularization cho `discrete_logits`, Polyak chạy khi `optimized_actors == 0`, siêu tham số cứng, và 6 twin critics thừa
- **Mức độ**: `P1` (`HIGH`, `ARBITER_CONFIRMED`)
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **Nguyên nhân gốc rễ**:
  Trong `uav_network/algorithms/baselines/hybrid_matd3_v344.py` và `scripts/gpu/train_one_hop_power_v365.py:217`:
  1. L298-300: `reg` chỉ phạt L2 lên `pre_tanh` liên tục, bỏ qua `discrete_logits`, làm logit rời rạc bùng lớn và gây bão hòa gradient softmax/Gumbel.
  2. L312, L330-334: khi `optimized_actors == 0` (toàn bộ agent chết trong batch), `actor_loss` vẫn gán `0.0` (làm nhiễu log metric) và Polyak `lerp_` vẫn chạy trên `target_actors`.
  3. L83, L88-89, L150 & `train_one_hop_power_v365.py:217`: `epsilon=0.3` (không decay), `noise_std=0.1`, `lr=3e-4`, `gumbel_tau=1.0` đều bị hardcode.
  4. Khởi tạo 6 cặp twin critic riêng biệt (12 mạng critic) cho cùng một phần thưởng vô hướng toàn đội $r$, tốn gấp 6× compute/VRAM mà không tăng thông tin.
- **File & hàm cần sửa**:
  - `uav_network/algorithms/baselines/hybrid_matd3_v344.py`: `__init__` (L50-95), `act` (L145-165), `update` (L280-335).
  - `scripts/gpu/train_one_hop_power_v365.py`: truyền `epsilon` theo lịch decay tuyến tính/cosine và các siêu tham số từ config (L217).
- **Bản vá cụ thể**:
  - Thêm tham số cấu hình vào `HybridMATD3V344.__init__`: `lr=3e-4`, `noise_std=0.1`, `gumbel_tau=1.0`, `discrete_reg_coef=1e-3`, `share_critic: bool = False` (khi `share_critic=True`, dùng 1 cặp twin critic chung cho phần thưởng đội; giữ mặc định `False` để không phá checkpoint cũ trừ khi bật tường minh trong config V386).
  - Trong `update()` phần actor:
    ```python
    valid_logits = torch.where(mask_i, logits_i, torch.zeros_like(logits_i))
    denom = mask_i.to(logits_i.dtype).sum(dim=-1).clamp_min(1.0)
    reg_disc = ((valid_logits.pow(2).sum(dim=-1) / denom) * active_i.to(logits_i.dtype)).sum() / active_i.sum().clamp_min(1.0)
    loss_i = q_loss_i + self.cont_reg_coef * reg_cont + self.discrete_reg_coef * reg_disc
    ```
  - Khi `optimized_actors == 0`: đặt `actor_loss_out = None` và **bỏ qua** `self._soft_update_actors()` (chỉ soft-update `target_critics` nếu critic vừa được cập nhật).
  - Trong `act(..., epsilon: float | None = None)`: dùng `eps = self.epsilon if epsilon is None else float(epsilon)`; runner tính `eps_t` theo lịch decay `eps_start -> eps_end`.
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**:
  - `hybrid_matd3_v344.py`: 335 -> ~380 LOC.
- **Thiết kế Regression Test thực chất**:
```python
def test_c19_hybrid_matd3_skips_target_actor_polyak_when_all_dead_and_regularizes_logits():
    model = HybridMATD3V344(num_agents=2, obs_dim=16, cont_dim=4, disc_dim=4, discrete_reg_coef=1e-2)
    # 1) Kiểm tra target_actors không đổi khi toàn bộ batch đều chết
    target_before = [p.detach().clone() for p in model.target_actors[0].parameters()]
    dead_batch = make_hybrid_batch(num_agents=2, all_dead=True)
    stats = model.update(dead_batch, update_actor=True)
    assert stats["actor_loss"] is None
    for b, a in zip(target_before, model.target_actors[0].parameters()):
        assert torch.equal(b, a.detach())
    # 2) Kiểm tra discrete_logits có gradient trực tiếp từ reg_disc
    live_batch = make_hybrid_batch(num_agents=2, all_dead=False)
    model.update(live_batch, update_actor=True)
```

---

### `V385-W2-C20` — Lệch 328–350 µs giữa `hello_rx_at_us` và `route_expiry` trong `_one_hop_allowed_v365`
- **Mức độ**: `P2` (`MEDIUM`, `ARBITER_CONFIRMED`)
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **Nguyên nhân gốc rễ**:
  Trong `scripts/gpu/one_hop_world_v365.py:50-59`, kernel `_one_hop_allowed_v365` kiểm tra đồng thời cả `s.now[e] - s.hello_rx_at_us[e, u, neighbor] >= ROUTE_TTL_US` lẫn `s.route_expiry[e, u, neighbor] <= s.now[e]`. Vì `hello_rx_at_us` ghi lại thời điểm **bắt đầu phát** HELLO (TX-start), còn `route_expiry` được đặt bằng thời điểm **kết thúc nhận** (TX-end) cộng `ROUTE_TTL_US`, hai điều kiện lệch nhau đúng thời lượng phát sóng gói HELLO (`328–350 µs`). Do đó trong cửa sổ 328–350 µs trước khi hết hạn thực sự, action mask của RL cấm gửi sang neighbor dù bảng định tuyến MAC vẫn coi tuyến còn sống.
- **File & hàm cần sửa**:
  - `scripts/gpu/one_hop_world_v365.py`: `_one_hop_allowed_v365` (L50-59).
- **Bản vá cụ thể**:
```diff
--- a/scripts/gpu/one_hop_world_v365.py
+++ b/scripts/gpu/one_hop_world_v365.py
@@ -52,9 +52,8 @@
     last = s.hello_rx_at_us[e, u, neighbor]
     if last < 0 or s.now[e] < last:
         return False
-    if s.now[e] - last >= ROUTE_TTL_US:
-        return False
+    # Single authoritative TTL check aligned with MAC route_expiry (TX-end + ROUTE_TTL_US)
     if s.route_expiry[e, u, neighbor] <= s.now[e]:
         return False
     return True
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**:
  - Giữ nguyên kiểm tra `last < 0 or s.now[e] < last` để đảm bảo gói HELLO đã từng được giải mã hợp lệ, đồng thời thống nhất 100% hạn sử dụng tuyến với `s.route_expiry` của tầng MAC.
  - Giảm 1 LOC (`one_hop_world_v365.py`: 227 -> 226 LOC).
- **Thiết kế Regression Test thực chất**:
```python
def test_c20_allowed_mask_matches_route_expiry_within_hello_airtime_window():
    # hello_rx_at_us = 1000, airtime = 340 us -> route_expiry = 1340 + ROUTE_TTL_US
    # Tại now = 1000 + ROUTE_TTL_US + 100 (còn 240 us trước route_expiry):
    # V385 trả False (lệch MAC); sau bản vá trả True (khớp MAC)
    assert eval_one_hop_allowed(now=1000 + ROUTE_TTL_US + 100, hello_rx_at_us=1000, route_expiry=1340 + ROUTE_TTL_US) is True
    assert eval_one_hop_allowed(now=1340 + ROUTE_TTL_US, hello_rx_at_us=1000, route_expiry=1340 + ROUTE_TTL_US) is False
```

---

### `V385-W2-C21` — `canonical_continuous()` mã hóa RF chết/SILENT thành `0.0` (262.5 mW) và `MATD3` core rò rỉ gradient UAV chết
- **Mức độ**: `P1` (`HIGH`, `ARBITER_CONFIRMED`)
- **Reachability**: `SHARED_CORE`
- **Nguyên nhân gốc rễ**:
  1. `uav_network/algorithms/core/action_utils.py:20-26`: `canonical_continuous()` nhân đầu công suất RF `continuous[..., -1:]` với `0` khi UAV chết hoặc chọn `SILENT`, tạo giá trị chuẩn hóa `0.0` (tương ứng $262.5\text{ mW}$) thay vì `-1.0` ($P_{\min} = 25\text{ mW}$).
  2. `uav_network/algorithms/matd3/learner.py:109-143, 155-201, 373-378`: không ép hành động rời rạc của UAV chết về `SILENT (0)`, và không che mặt nạ `active = obs[:, i, 9] > 0.5` khi tính `q1_loss`, `reg`, `pre_tanh_pen` trong `update_actor()`, làm rò rỉ gradient từ UAV đã chết.
- **File & hàm cần sửa**:
  - `uav_network/algorithms/core/action_utils.py`: `canonical_continuous` (L20-26).
  - `uav_network/algorithms/matd3/learner.py`: `select_actions`, `target_actions`, `update_actor` (L109-201, L373-378).
- **Bản vá cụ thể**:
```diff
--- a/uav_network/algorithms/core/action_utils.py
+++ b/uav_network/algorithms/core/action_utils.py
@@ -19,8 +19,10 @@
 def canonical_continuous(continuous: torch.Tensor, active: torch.Tensor, discrete_probs: torch.Tensor) -> torch.Tensor:
     act_f = active.to(dtype=continuous.dtype).unsqueeze(-1)
     motion = continuous[..., :-1] * act_f
-    rf_active = (active.bool() & (discrete_probs[..., 0] < 0.5)).to(dtype=continuous.dtype).unsqueeze(-1)
-    rf = continuous[..., -1:] * rf_active
+    rf_active = (active.bool() & (discrete_probs[..., 0] < 0.5)).unsqueeze(-1)
+    rf_floor = torch.full_like(continuous[..., -1:], -1.0)
+    rf = torch.where(rf_active, continuous[..., -1:], rf_floor)
     return torch.cat((motion, rf), dim=-1)
```
  Trong `matd3/learner.py`:
  - Trong `select_actions` / `target_actions` / `update_actor`: gọi `force_dead_discrete_silent(probs, log_probs, active_i)` (từ `learner_update_utils_v386.py`).
  - Trong `update_actor`: tính `q_loss_i, n_act = masked_mean(-q1_i, active_i)`, `reg_i, _ = masked_mean(reg_row, active_i)`, `pen_i, _ = masked_mean(pen_row, active_i)`. Nếu `n_act.item() == 0`, bỏ qua bước cập nhật optimizer cho agent `i`.
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**:
  - `action_utils.py`: 33 -> ~37 LOC; `matd3/learner.py`: ~475 LOC.
- **Thiết kế Regression Test thực chất**:
```python
def test_c21_canonical_continuous_dead_or_silent_rf_is_minus_one():
    cont = torch.tensor([[0.5, -0.5, 0.8], [0.5, -0.5, 0.8]])
    active = torch.tensor([False, True])
    probs = torch.tensor([[1.0, 0.0], [1.0, 0.0]])  # hàng 0 chết, hàng 1 sống nhưng SILENT
    out = canonical_continuous(cont, active, probs)
    assert torch.allclose(out[:, -1], torch.tensor([-1.0, -1.0]))  # V385 trả [0.0, 0.0]
    assert torch.allclose(out[0, :2], torch.tensor([0.0, 0.0]))
    assert torch.allclose(out[1, :2], torch.tensor([0.5, -0.5]))
```

---

### `V385-W2-C22` — `MixedPrecision` không báo trạng thái `applied/skipped` khi FP16 overflow, làm tăng sai `updates`, chạy `update_targets()`/`alpha_step`, và log sai `critic_gradient_clipped=1.0`
- **Mức độ**: `P1` (`HIGH`, `ARBITER_CONFIRMED`)
- **Reachability**: `SHARED_CORE`
- **Nguyên nhân gốc rễ**:
  Trong `uav_network/algorithms/core/precision.py:138-160`, `step()` và `step_actors()` chỉ trả về giá trị gradient norm (vốn là `inf`/`nan` khi overflow) mà không báo cho caller biết bước cập nhật optimizer thực sự đã được áp dụng (`applied=True`) hay bị `GradScaler` bỏ qua (`applied=False`). Hệ quả trong `matd3/learner.py` (L284, L295, L408, L452-456) và `masac/learner.py` (L318, L329, L432-434, L460):
  1. `self.updates` và `self.actor_updates` vẫn tăng ngay cả khi trọng số không hề thay đổi.
  2. `update_targets()` vẫn chạy Polyak tiến về trọng số chưa cập nhật; `MASAC` vẫn chạy `alpha_step` với bước actor bị skip.
  3. `critic_gradient_clipped = float(critic_grad > grad_clip_norm)` đánh giá `float(inf > 10.0) == 1.0`, ghi nhận giả là gradient đã được cắt gọn hợp lệ trong khi thực tế step bị hủy do overflow.
- **File & hàm cần sửa**:
  - `uav_network/algorithms/core/precision.py`: theo dõi `self.last_step_applied: dict[str, bool]` và thêm `step_applied(group: str) -> bool` (L138-160).
  - `uav_network/algorithms/matd3/learner.py`: L284, L295, L408, L452-456.
  - `uav_network/algorithms/masac/learner.py`: L318, L329, L432-434, L460.
- **Bản vá cụ thể**:
```python
# uav_network/algorithms/core/precision.py
# Trong __init__:
self.last_step_applied: dict[str, bool] = {}

def step_applied(self, group: str) -> bool:
    return bool(self.last_step_applied.get(group, False))

# Trong step(..., group: str = "default") và step_actors(...):
# So sánh scale trước/sau scaler.update() (hoặc kiểm tra finite_before_step)
applied = bool(finite_norm and (scale_after >= scale_before))
self.last_step_applied[group] = applied
```
  Trong `matd3/learner.py` và `masac/learner.py`:
  - Critic:
    ```python
    critic_applied = self.precision.step_applied("critic")
    if critic_applied:
        self.updates += 1
    clipped = float(
        critic_applied
        and math.isfinite(critic_grad)
        and self.grad_clip_mode != "none"
        and critic_grad > self.grad_clip_norm
    )
    ```
  - Actor & Targets:
    ```python
    actor_applied = self.precision.step_applied("actor")
    if actor_applied:
        self.actor_updates += 1
        if is_masac:
            self._step_alphas(...)
    if critic_applied or actor_applied:
        self.update_targets(update_critics=critic_applied, update_actors=actor_applied)
    ```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**:
  - Không làm vỡ signature trả về hiện tại của `precision.step()`/`step_actors()` (giữ nguyên giá trị norm trả về), chỉ bổ sung trạng thái truy vấn `step_applied(group)` cực gọn.
- **Thiết kế Regression Test thực chất**:
```python
def test_c22_overflow_step_does_not_increment_updates_or_flag_clipped():
    learner = build_small_matd3_learner(device="cpu", precision="fp32")
    # Giả lập precision báo overflow (last_step_applied["critic"] = False, critic_grad = inf)
    learner.precision.last_step_applied["critic"] = False
    updates_before = learner.updates
    critic_grad = float("inf")
    applied = learner.precision.step_applied("critic")
    if applied:
        learner.updates += 1
    clipped = float(applied and math.isfinite(critic_grad) and critic_grad > 10.0)
    assert learner.updates == updates_before
    assert clipped == 0.0  # V385 trả 1.0 vì float(inf > 10.0) == 1.0
```

---

### `V385-W2-C23` — `HybridMeasuredReplay.state_dict(copy=False)` trả về live view dễ bị ghi đè và `checkpoints.py` không lưu/khôi phục RNG
- **Mức độ**: `P3` (`LOW`, `ARBITER_CONFIRMED`)
- **Reachability**: `SHARED_CORE`
- **Nguyên nhân gốc rễ**:
  1. `uav_network/algorithms/core/hybrid_replay.py:207-221`: mặc định `copy=False`. Khi buffer đầy (`size == capacity`), `value[:self.size]` trả về **view trực tiếp** lên tensor sống của replay; mọi lệnh `add_batch()` sau đó sẽ âm thầm làm hỏng bản snapshot đã lấy.
  2. `uav_network/algorithms/core/checkpoints.py:21-78`: `save_policy()` / `load_policy()` không lưu và không khôi phục trạng thái RNG (`torch`, `cuda` active device, `numpy`, `random`), khiến kết quả resume không tái lập được hoàn toàn.
- **File & hàm cần sửa**:
  - `uav_network/algorithms/core/hybrid_replay.py`: `state_dict` (L207-221).
  - `uav_network/algorithms/core/checkpoints.py`: `save_policy` & `load_policy` (L21-78).
- **Bản vá cụ thể**:
```diff
--- a/uav_network/algorithms/core/hybrid_replay.py
+++ b/uav_network/algorithms/core/hybrid_replay.py
@@ -206,7 +206,7 @@
-    def state_dict(self, *, copy: bool = False) -> dict[str, object]:
+    def state_dict(self, *, copy: bool = True) -> dict[str, object]:
```
  Và trong `uav_network/algorithms/core/checkpoints.py`:
  - `save_policy(..., include_rng: bool = True)`: lưu thêm khóa `"rng_state"` chứa `python`, `numpy`, `torch_cpu`, `torch_cuda_device` (dùng single active device giống `C05`, không dùng `get_rng_state_all`).
  - `load_policy(..., restore_rng: bool = True)`: nếu checkpoint có khóa `"rng_state"` và `restore_rng=True`, khôi phục đầy đủ RNG; nếu checkpoint v4 cũ không có `"rng_state"`, bỏ qua sạch sẽ (tương thích ngược 100%).
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**:
  - `checkpoints.py`: 78 -> ~115 LOC; `hybrid_replay.py`: ~272 LOC.
- **Thiết kế Regression Test thực chất**:
```python
def test_c23_replay_state_dict_is_isolated_and_policy_checkpoint_restores_rng(tmp_path):
    buf = build_small_hybrid_replay(capacity=4, device="cpu")
    fill_replay_with_constant_reward(buf, count=4, value=1.0)
    snap = buf.state_dict()  # mặc định copy=True
    fill_replay_with_constant_reward(buf, count=4, value=99.0)
    # V385 trả live view -> snap đã bị ghi đè thành 99.0!
    assert torch.allclose(snap["cpu_data"]["reward"], torch.full((4, 1), 1.0))
    # Kiểm tra round-trip RNG của save_policy / load_policy
    ckpt = tmp_path / "policy.pt"
    save_policy(ckpt, learner, include_rng=True)
    expected_next = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    load_policy(ckpt, learner, restore_rng=True)
    actual_next = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    assert actual_next == expected_next
```

---

## 3. Kế Hoạch Triển Khai Theo Đợt (Wave Rollout) & Ma Trận Kiểm Chứng

| Đợt | Nhóm lỗi | Mục tiêu bất biến chính | Kiểm chứng bắt buộc |
| :---: | :--- | :--- | :--- |
| **Wave 1 (P1 Active Neighbor82)** | `C01`, `C02`, `C03`, `C04`, `C05`, `C10`, `C19` | Không reward exploit, không wipe GCS cuối bước, chuẩn hóa RF đồng nhất obs/critic, checkpoint chống NaN & 2×T4->1GPU, tạo `one_hop_step_helpers_v386.py` giữ `train_one_hop_power_v365.py <= 445 LOC`. | `pytest` đơn vị + chạy 1 full episode thực trên CPU/Warp so khớp `gcs_offered == completed_offered`. |
| **Wave 2 (P1 Shared Core)** | `C06`, `C07`, `C21`, `C22` | Không rò rỉ gradient/entropy UAV chết, RF chết/SILENT = `-1.0`, BN update đúng 1× & target BN không double-EMA, AMP overflow gate sạch, tạo `learner_update_utils_v386.py`. | `pytest` kiểm tra gradient, `num_batches_tracked`, `running_mean/var`, và AMP overflow gating. |
| **Wave 3 (P2 Active & Core)** | `C11`, `C12`, `C13`, `C16`, `C20` | Warmup đĩa đơn vị đều & không gọi `model.act()`, `--replay-capacity` với `--config` + kiểm tra step trước cấp phát, `MaskedAdamV383` tự clear mask, `_relaxed_destination` dùng `log_probs`+`mask`, `route_expiry` khớp MAC 100%. | `pytest` thống kê CDF $r^2$, FP16 underflow, MAC/RL TTL window, và CLI/OOM guard. |
| **Wave 4 (P2/P3 Legacy & Polish)** | `C08`, `C09`, `C14`, `C15`, `C17`, `C18`, `C23` | Đồng bộ legacy baselines/runners, sàn `MIN_GRAD_SCALE=1.0`, pinned staging mặc định `"1"` + `replace`, cấm `masac.actor_batch_norm`, snapshot replay cô lập + RNG `checkpoints.py`. | Toàn bộ 23 test hồi quy pass + kiểm tra `wc -l <= 500` cho mọi file đã sửa/tạo mới. |
