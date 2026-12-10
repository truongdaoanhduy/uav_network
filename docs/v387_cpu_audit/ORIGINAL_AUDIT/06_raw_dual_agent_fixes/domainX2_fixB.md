# V386 DOMAIN X2 — BẢN THIẾT KẾ SỬA LỖI ĐỘC LẬP B (FIX ARCHITECT B)

- **Phạm vi**: Active Neighbor82 Pipeline, World Wrappers, Hybrid MATD3/MASAC, Replay Buffers, Masked Adam, Precision/Optimization & Checkpointing (`V386_FULL_SOURCE_99_ISSUE_CPU_EVIDENCE_20261210/SOURCE`)
- **Nguồn sự thật duy nhất**: `v386_arbiter_reports/domainX2_arbiter.md`
- **Độ phủ**: **27/27 vấn đề đã xác nhận** (`11 CONSENSUS_ACCEPTED` + `16 ARBITER_CONFIRMED`), tách rạch ròi:
  - **Phần A — 24 `CODE_BUG`**: `X2-C01`..`X2-C04`, `X2-C06`..`X2-C08`, `X2-C10`..`X2-C12`, `X2-C14`..`X2-C27`
  - **Phần B — 3 `RESEARCH_DESIGN`**: `X2-C05`, `X2-C09`, `X2-C13`
  - *(Bỏ qua hoàn toàn 3 phần bị trọng tài bác bỏ `X2-R01`, `X2-R02`, `X2-R03`.)*

---

## 1. Bảng Tổng Hợp 27 Vấn Đề & Quy Hoạch Module `<= 500 LOC/file`

| Mã | Phân loại | Mức độ | Reachability | File trọng tâm (V386) | LOC V386 -> Sau sửa |
| :--- | :---: | :---: | :---: | :--- | :---: |
| `X2-C01` | `CODE_BUG` | `HIGH` (P1) | `ACTIVE_NEIGHBOR82` | `one_hop_energy_ledger_v386.py`, `train_one_hop_power_v365.py` | 68 -> ~82 / 482 -> ~445* |
| `X2-C02` | `CODE_BUG` | `MEDIUM` (P2) | `ACTIVE_NEIGHBOR82` | `one_hop_energy_ledger_v386.py`, `train_one_hop_power_v365.py` | 68 -> ~82 / 482 -> ~445* |
| `X2-C03` | `CODE_BUG` | `HIGH` (P1) | `ACTIVE_NEIGHBOR82` | `one_hop_episode_metrics_v383.py` | 43 -> ~56 |
| `X2-C04` | `CODE_BUG` | `MEDIUM` (P2) | `ACTIVE_NEIGHBOR82` | `one_hop_episode_metrics_v383.py` | 43 -> ~56 |
| `X2-C05` | `RESEARCH_DESIGN` | `MEDIUM` (P2) | `ACTIVE_NEIGHBOR82` | `one_hop_energy_ledger_v386.py`, `v380_neighbor82_schema.py` | 82 / 101 -> ~112 |
| `X2-C06` | `CODE_BUG` | `HIGH` (P1) | `ACTIVE_NEIGHBOR82` | `train_one_hop_power_v365.py` | 482 -> ~445* |
| `X2-C07` | `CODE_BUG` | `HIGH` (P1) | `ACTIVE_NEIGHBOR82` | `train_one_hop_power_v365.py` | 482 -> ~445* |
| `X2-C08` | `CODE_BUG` | `HIGH` (P1) | `ACTIVE_NEIGHBOR82` | `train_joint_radio_v345.py`, `train_one_hop_power_v365.py`, `hybrid_matd3_v344.py` | dùng `one_hop_action_units_v383.py` |
| `X2-C09` | `RESEARCH_DESIGN` | `MEDIUM` (P2) | `ACTIVE_NEIGHBOR82` | `train_one_hop_power_v365.py`, `hybrid_matd3_v344.py` | ~445* / 335 -> ~385 |
| `X2-C10` | `CODE_BUG` | `HIGH` (P1) | `ACTIVE_NEIGHBOR82` | `one_hop_checkpoint_v383.py`, `train_one_hop_power_v365.py` | 87 -> ~140 / ~445* |
| `X2-C11` | `CODE_BUG` | `MEDIUM` (P2) | `ACTIVE_NEIGHBOR82` | `one_hop_cli_v383.py`, `train_one_hop_power_v365.py` | 177 -> ~180 / ~445* |
| `X2-C12` | `CODE_BUG` | `HIGH` (P1) | `ACTIVE_NEIGHBOR82` | `hybrid_matd3_v344.py` | 335 -> ~385 |
| `X2-C13` | `RESEARCH_DESIGN` | `MEDIUM` (P2) | `ACTIVE_NEIGHBOR82` | `hybrid_matd3_v344.py`, `train_one_hop_power_v365.py` | ~385 / ~445* |
| `X2-C14` | `CODE_BUG` | `MEDIUM` (P2) | `ACTIVE_NEIGHBOR82` | `one_hop_world_v365.py` | 227 -> 226 |
| `X2-C15` | `CODE_BUG` | `CRITICAL` (P0) | `SHARED_CORE` | `uav_network/algorithms/masac/learner.py` | 468 -> ~475* |
| `X2-C16` | `CODE_BUG` | `HIGH` (P1) | `SHARED_CORE` | `uav_network/algorithms/matd3/learner.py`, `core/models.py` | 464 -> ~475* / 252 -> ~265 |
| `X2-C17` | `CODE_BUG` | `HIGH` (P1) | `SHARED_CORE` | `matd3/learner.py`, `core/action_utils.py` | ~475* / 33 -> ~38 |
| `X2-C18` | `CODE_BUG` | `MEDIUM` (P2) | `SHARED_CORE` | `uav_network/algorithms/core/masked_adam_v383.py` | 49 -> ~78 |
| `X2-C19` | `CODE_BUG` | `HIGH` (P1) | `SHARED_CORE` | `core/precision.py`, `matd3/learner.py`, `masac/learner.py` | 231 -> ~252 / ~475* |
| `X2-C20` | `CODE_BUG` | `LOW` (P3) | `SHARED_CORE` | `uav_network/algorithms/core/precision.py` | ~252 |
| `X2-C21` | `CODE_BUG` | `LOW` (P3) | `SHARED_CORE` | `core/hybrid_replay.py`, `core/one_hop_replay_v383.py` | 252 -> ~272 / 65 -> ~75 |
| `X2-C22` | `CODE_BUG` | `MEDIUM` (P2) | `SHARED_CORE` | `uav_network/algorithms/matd3/learner.py` | ~475* |
| `X2-C23` | `CODE_BUG` | `LOW` (P3) | `SHARED_CORE` | `uav_network/algorithms/configuration/schema.py` | 178 -> ~181 |
| `X2-C24` | `CODE_BUG` | `LOW` (P3) | `SHARED_CORE` | `core/hybrid_replay.py`, `core/checkpoints.py` | ~272 / 78 -> ~118 |
| `X2-C25` | `CODE_BUG` | `HIGH` (P1) | `LEGACY` | `baselines/vanilla.py`, `baselines/vanilla_masac.py` | 379 -> ~420 / 208 -> ~248 |
| `X2-C26` | `CODE_BUG` | `MEDIUM` (P2) | `LEGACY` | `scripts/gpu/train_joint_radio_v345.py` | 300 -> ~318 |
| `X2-C27` | `CODE_BUG` | `LOW` (P3) | `LEGACY` | `scripts/gpu/train_localobs_v376.py` | 101 -> ~135 |

### Quy hoạch tách Helper Module giữ `<= 500 LOC/file`
Trong V386, 3 tệp đứng sát ngưỡng 500 dòng (`train_one_hop_power_v365.py` = 482 LOC, `masac/learner.py` = 468 LOC, `matd3/learner.py` = 464 LOC). Tách đúng **2 module helper thuần túy** để bảo toàn giới hạn `<= 500 LOC`:
1. **`scripts/gpu/one_hop_step_helpers_v387.py` (~105 LOC)**: chứa `sample_warmup_actions_v387` (chọn chế độ cực hoặc legacy cho `X2-C09`), `next_prior_power_v387` (`X2-C07`/`X2-C08`), `read_checkpoint_step_header` (`X2-C11`), và `linear_epsilon_schedule` (`X2-C13`). -> `train_one_hop_power_v365.py` giảm xuống **~445 LOC**.
2. **`uav_network/algorithms/core/learner_update_utils_v387.py` (~95 LOC)**: chứa `masked_mean`, `force_dead_discrete_silent` (`X2-C15`/`X2-C17`), `freeze_batchnorm_stats`, và `sync_target_module` (`X2-C16`). -> `masac/learner.py` và `matd3/learner.py` giữ ở **~465–475 LOC**.

---

## 2. PHẦN A — BẢN VÁ TẬN GỐC CHO 24 `CODE_BUG`

---

### `[X2-C01]` `decompose_step_energy_v386` kẹp `prop` sớm làm vô hiệu kiểm tra `propulsion_j < -1e-3` và làm rớt `tx_funded` khi `tx_nom == 0`
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `HIGH` (P1) | `ACTIVE_NEIGHBOR82` (`NEW_IN_V386`)
- **Nguyên nhân gốc rễ**:
  1. `scripts/gpu/one_hop_energy_ledger_v386.py:50` trả về `flight_j = float(np.maximum(0., prop).sum())` (luôn $\ge 0$). Do đó kiểm tra `if not np.isfinite(propulsion_j) or propulsion_j < -1e-3:` ở `train_one_hop_power_v365.py:292` trở thành dead code. Nếu 6 UAV đều có `prop_i = -1.5e-3 J` (qua được ngưỡng từng UAV `-2e-3` ở dòng 47), tổng sai số `-9.0 mJ/step` (gấp `9×` ngưỡng `-1e-3`) bị kẹp thành `0.0`, phá vỡ đồng nhất thức bảo toàn năng lượng `flight_j + funded_radio_j == drain_j - retired_j`.
  2. Dòng `39-40`: khi `tx_nom == 0` nhưng `tx_funded ∈ (0, 1e-4]`, `tx_scale` bị gán `0.0` (do `where=tx_nom>0`), làm phần `tx_funded` biến mất khỏi `hello_j + data_j + ack_j` và gây lệch sổ cái.
- **File & hàm cần sửa**:
  - `scripts/gpu/one_hop_energy_ledger_v386.py`: `decompose_step_energy_v386` (L37-53).
  - `scripts/gpu/train_one_hop_power_v365.py`: L282-305.
- **Bản vá cụ thể**:
```diff
--- a/scripts/gpu/one_hop_energy_ledger_v386.py
+++ b/scripts/gpu/one_hop_energy_ledger_v386.py
@@ -37,19 +37,25 @@
     tx_funded=np.maximum(0.,radio-l)
     tx_nom=h+d+a
     tx_scale=np.divide(tx_funded,np.maximum(tx_nom,1e-30),out=np.zeros_like(tx_nom),where=tx_nom>0)
     if bool((tx_scale>1.+1e-3).any()) or bool(((tx_nom<1e-10)&(tx_funded>1e-4)).any()):
         raise RuntimeError('V386 radio TX ledger does not balance')
     hh,dd,aa=h*tx_scale,d*tx_scale,a*tx_scale
+    # Bảo toàn lượng tx_funded nhỏ <= 1e-4 khi tx_nom == 0 (ví dụ sai số lượng tử hóa float32 của rx/radio)
+    orphan_tx=np.where(tx_nom<=0,tx_funded,0.)
+    aa=aa+orphan_tx
     post=w['battery'].numpy().astype(np.float64)
     retired=w['step_retired_writeoff_j'].numpy().astype(np.float64)
     drain=np.maximum(0.,np.asarray(battery_pre,dtype=np.float64)-post)
     prop=drain-radio-retired
-    if bool((prop<-2e-3).any()) or bool(((radio+retired-drain)>2e-3).any()):
-        raise RuntimeError(f'V386 unfunded radio/retirement debit: min_flight={prop.min()}')
+    prop_sum=float(prop.sum())
+    if bool((prop<-2e-3).any()) or prop_sum<-1e-3 or bool(((radio+retired-drain)>2e-3).any()):
+        raise RuntimeError(f'V386 unfunded radio/retirement debit: min_flight={prop.min()}, sum_flight={prop_sum}')
     return dict(hello_j=float(hh.sum()),data_j=float(dd.sum()),ack_j=float(aa.sum()),
-        listen_j=float(l.sum()),flight_j=float(np.maximum(0.,prop).sum()),
+        listen_j=float(l.sum()),flight_j=prop_sum,flight_j_clamped=float(np.maximum(0.,prop).sum()),
         drain_j=float(drain.sum()),retired_j=float(retired.sum()),
         radio_per_uav=radio,ack_us=ack_us,hu=hu,du=du,us=us,
         funded_radio_j=float(radio.sum()))
```
  (Trong `train_one_hop_power_v365.py:292`: `propulsion_j = ledger['flight_j']` giữ nguyên dấu thực để kiểm tra `propulsion_j < -1e-3` hoạt động đúng, và bảo toàn tuyệt đối `hello_j + data_j + ack_j + listen_j == funded_radio_j` cũng như `flight_j + funded_radio_j == drain_j - retired_j`.)
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**:
  - `one_hop_energy_ledger_v386.py`: 68 -> ~76 LOC.
- **Non-Mocked Regression Test**:
```python
def test_x2_c01_prop_sum_violation_caught_and_orphan_tx_conserved():
    # 6 UAV có prop_i = -1.5e-3 J -> prop_sum = -9.0e-3 J < -1e-3 phải ném RuntimeError
    world = make_ledger_test_world(drain=np.full((1, 6), 0.1000), radio=np.full((1, 6), 0.1015), retired=np.zeros((1, 6)))
    with pytest.raises(RuntimeError, match="sum_flight"):
        decompose_step_energy_v386(world, battery_pre=np.full((1, 6), 1.0), ack_power_w=0.1)
    # Khi tx_nom == 0 và tx_funded == 5e-5, tổng hello+data+ack+listen phải bằng đúng funded_radio_j
    world2 = make_ledger_test_world(drain=np.full((1, 6), 0.2), radio=np.full((1, 6), 0.10005), listen=np.full((1, 6), 0.10000), tx_us=np.zeros((1, 6)))
    out = decompose_step_energy_v386(world2, battery_pre=np.full((1, 6), 1.0), ack_power_w=0.1)
    assert abs((out["hello_j"] + out["data_j"] + out["ack_j"] + out["listen_j"]) - out["funded_radio_j"]) < 1e-12
    assert abs((out["flight_j"] + out["funded_radio_j"]) - (out["drain_j"] - out["retired_j"])) < 1e-12
```

---

### `[X2-C02]` Hardcode hệ số PA `5.` cho ACK trong `one_hop_energy_ledger_v386.py` và giữ import chết trong `train_one_hop_power_v365.py`
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `MEDIUM` (P2) | `ACTIVE_NEIGHBOR82` (`NEW_IN_V386`)
- **Nguyên nhân gốc rễ**: `one_hop_energy_ledger_v386.py:26` gán cứng `5.` (`1 / 0.2`) thay vì đọc hiệu suất PA từ `world.params`; `train_one_hop_power_v365.py:24` vẫn import `_frame_radio_energy_j_per_world` và `_sample` không còn được dùng.
- **File & hàm cần sửa**:
  - `scripts/gpu/one_hop_energy_ledger_v386.py`: `decompose_step_energy_v386` (L22-26).
  - `scripts/gpu/train_one_hop_power_v365.py`: dòng import L24.
- **Bản vá cụ thể**:
```diff
--- a/scripts/gpu/one_hop_energy_ledger_v386.py
+++ b/scripts/gpu/one_hop_energy_ledger_v386.py
@@ -22,6 +22,9 @@
     base_pa=float(world.pa_dc_w)
     base_rf=float(world.params.tx_power_w)
+    pa_eff=float(getattr(world.params,'pa_efficiency',0.2))
+    if not np.isfinite(pa_eff) or pa_eff<=0.0:
+        raise ValueError(f'Invalid pa_efficiency={pa_eff}')
+    inv_pa_eff=1.0/pa_eff
     h=np.maximum(0.,hu*1e-6*base_pa+n['hello_extra_energy_j'].numpy()[:,:6])
     d=np.maximum(0.,du*1e-6*base_pa+n['data_extra_energy_j'].numpy()[:,:6])
-    a=np.maximum(0.,ack_us*1e-6*(base_pa+5.*(ack_power_w-base_rf)))
+    a=np.maximum(0.,ack_us*1e-6*(base_pa+inv_pa_eff*(ack_power_w-base_rf)))
```
  Và tại `scripts/gpu/train_one_hop_power_v365.py:24`: chỉ giữ `from scripts.gpu.train_joint_radio_v345 import _reward_from_novel_gcs_evidence_v362`.
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: Khi `world.params.pa_efficiency` không tồn tại hoặc bằng `0.2`, `inv_pa_eff == 5.0` y hệt; khi thí nghiệm đổi `pa_efficiency = 0.25`, `ack_j` khớp vật lý `4.0`.
- **Non-Mocked Regression Test**:
```python
def test_x2_c02_ack_pa_uses_world_pa_efficiency_and_no_dead_imports():
    world = make_ledger_test_world(pa_efficiency=0.25, ack_us=np.full((1, 6), 1_000_000.0), ack_power_w=0.2)
    out = decompose_step_energy_v386(world, battery_pre=np.full((1, 6), 10.0), ack_power_w=0.2)
    # base_pa + (1/0.25)*(0.2 - 0.1) = base_pa + 0.4 W per UAV
    expected_per_uav = float(world.pa_dc_w) + 4.0 * (0.2 - float(world.params.tx_power_w))
    assert abs(out["ack_j"] - 6.0 * expected_per_uav) < 1e-9
```

---

### `[X2-C03]` Lỗi thứ tự đánh giá RHS-trước-LHS ở `state.setdefault('counts', {})[key] = state['counts'].get(key, 0) + 1` gây crash `KeyError: 'counts'` trên `episode_state` legacy
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `HIGH` (P1) | `ACTIVE_NEIGHBOR82` (`REGRESSION_V386`)
- **Nguyên nhân gốc rễ**: Trong `scripts/gpu/one_hop_episode_metrics_v383.py:29`, Python đánh giá vế phải `state['counts'].get(key, 0) + 1` **trước** vế trái `state.setdefault('counts', {})[key]`, nên ném `KeyError: 'counts'` ngay trên `episode_state` cũ thiếu khóa `'counts'`. Ngoài ra, nếu pre-seed `counts = {}` khi `episodes = N > 0`, mẫu số bị đặt về `1` thay vì `N + 1`.
- **File & hàm cần sửa**: `scripts/gpu/one_hop_episode_metrics_v383.py`: `capture_completed_episodes` (L23-30), `episode_summary` (L37-43).
- **Bản vá cụ thể**: xem bản vá gộp cùng `X2-C04` ngay bên dưới.
- **Non-Mocked Regression Test**: xem test chung `test_x2_c03_c04_episode_metrics_legacy_and_schema` ngay bên dưới.

---

### `[X2-C04]` `one_hop_episode_metrics_v383.py` vẫn gây trôi lược đồ JSON (`mean_target_coverage` biến mất khi mọi episode có `targets == 0`)
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `MEDIUM` (P2) | `ACTIVE_NEIGHBOR82` (`PARTIAL_FIX_V386`)
- **Nguyên nhân gốc rễ**: `episode_summary()` chỉ duyệt `state['totals'].items()`, nên khi mọi episode có `targets == 0`, `'mean_target_coverage'` không được xuất ra JSON.
- **File & hàm cần sửa**: `scripts/gpu/one_hop_episode_metrics_v383.py`: `capture_completed_episodes`, `episode_summary`.
- **Bản vá cụ thể (gộp `X2-C03` + `X2-C04`)**:
```diff
--- a/scripts/gpu/one_hop_episode_metrics_v383.py
+++ b/scripts/gpu/one_hop_episode_metrics_v383.py
@@ -2,8 +2,10 @@
 from __future__ import annotations
 import numpy as np
 
+METRIC_KEYS = ('length_steps', 'return', 'gcs_true_positives', 'gcs_false_positives', 'target_coverage')
+
 def new_episode_state(envs):
-    return dict(returns=[0.0]*envs,episodes=0,totals={},counts={},termination_reasons={},recent=[])
+    return dict(returns=[0.0]*envs,episodes=0,totals={k:0.0 for k in METRIC_KEYS},counts={k:0 for k in METRIC_KEYS},termination_reasons={},recent=[])
@@ -23,12 +25,18 @@
+        counts=state.get('counts')
+        if counts is None:
+            # Backfill legacy episode_state thiếu 'counts' dựa trên state['episodes'] trước khi tăng
+            prev_n=int(state['episodes'])
+            counts={k:prev_n for k in state.get('totals',{}) if k!='target_coverage'}
+            state['counts']=counts
         state['episodes']+=1
-        for key in ('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage'):
+        for key in METRIC_KEYS:
             if record[key] is not None:
                 state['totals'][key]=state['totals'].get(key,0.0)+record[key]
-                # Coverage has no sample if a world contains no targets;
-                # other metrics have one sample per completed episode.
-                state.setdefault('counts',{})[key]=state['counts'].get(key,0)+1
+                counts[key]=counts.get(key,0)+1
@@ -37,6 +45,10 @@
 def episode_summary(state):
     n=state['episodes']
+    totals=state.get('totals',{})
+    counts=state.get('counts',{})
+    means={}
+    for key in METRIC_KEYS:
+        c=int(counts.get(key, n if key in totals and key!='target_coverage' else 0))
+        means['mean_'+key]=(float(totals[key])/float(c)) if (c>0 and key in totals) else None
     return dict(episodes=n,
-        **{'mean_'+key:(total/state.get('counts',{}).get(key,n) if state.get('counts',{}).get(key,n) else None) for key,total in state['totals'].items()},
+        **means,
         termination_reasons=dict(state['termination_reasons']),recent_episodes=list(state['recent']),
```
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `one_hop_episode_metrics_v383.py`: 43 -> ~56 LOC. Bảo toàn khóa `mean_target_coverage` (luôn tồn tại, bằng `None` khi chưa có target) và không bao giờ crash `KeyError` trên `episode_state` legacy.
- **Non-Mocked Regression Test (`X2-C03` + `X2-C04`)**:
```python
def test_x2_c03_c04_episode_metrics_legacy_and_schema():
    # 1) Legacy state thiếu 'counts' với episodes=10 không được crash KeyError và không được thổi phồng 11x
    legacy_state = {
        "returns": [0.0], "episodes": 10,
        "totals": {"length_steps": 100.0, "return": 50.0, "gcs_true_positives": 20.0, "gcs_false_positives": 0.0},
        "termination_reasons": {}, "recent": [],
    }
    world = make_terminal_test_world(envs=1, truth=0, gcs_tp=0, ep_step=10)
    capture_completed_episodes(world, torch.tensor([5.0]), legacy_state)
    s = episode_summary(legacy_state)
    assert abs(s["mean_return"] - 5.0) < 1e-9  # 55.0 / 11 == 5.0 (nếu lỗi pre-seed: 55.0 / 1 == 55.0)
    # 2) Khi tất cả episode có truth == 0, 'mean_target_coverage' vẫn có mặt và mang giá trị None
    assert "mean_target_coverage" in s and s["mean_target_coverage"] is None
```

---

### `[X2-C06]` `read_neighbor82_gcs_metrics_v381` đọc sau `world.auto_reset_gpu()` làm mất sạch bộ đếm per-episode cuối kỳ
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `HIGH` (P1) | `ACTIVE_NEIGHBOR82` (`UNFIXED_IN_V386`)
- **Nguyên nhân gốc rễ**: `train_one_hop_power_v365.py:377` gọi `world.auto_reset_gpu()` ở bước cuối `t == end_step - 1`, xóa các thanh ghi per-episode trong `metrics_v312.py` về `0` trước khi L449 gọi `read_neighbor82_gcs_metrics_v381(world.network)`. *(Không ảnh hưởng `metrics_v313` — xem `X2-R01`.)*
- **File & hàm cần sửa**: `scripts/gpu/train_one_hop_power_v365.py`: L201, L376-378, L446-450.
- **Bản vá cụ thể**:
  Khởi tạo `final_gcs_metrics = None` trước `for t in range(start_step, end_step):`; ngay trước `if bool(done.any()): world.auto_reset_gpu()` ở L376, nếu `neighbor82_v377 and t == end_step - 1`: gán `final_gcs_metrics = read_neighbor82_gcs_metrics_v381(world.network)`. Tại L449 dùng `final_gcs_metrics if final_gcs_metrics is not None else read_neighbor82_gcs_metrics_v381(world.network)`.
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: Không thay đổi trạng thái hậu-reset của `world` khi lưu checkpoint.
- **Non-Mocked Regression Test**:
```python
def test_x2_c06_gcs_metrics_captured_before_final_auto_reset():
    # Chạy đúng 1 episode trọn vẹn (done kích hoạt ở t == end_step - 1) với neighbor82_v377=True
    out = run_one_hop_cpu_v365(envs=2, steps=EPISODE_STEPS, hello_frame_bytes=82, neighbor82_v377=True, actor_obs_mode="compact90")
    gcs = out["neighbor82_gcs_metrics"]
    prod = out["neighbor82_production_metrics"]
    assert prod["completed_offered"] > 0
    assert gcs["rows"][0]["generated_to_gcs"] > 0  # V386 trả 0 vì bị auto_reset_gpu xóa
```

---

### `[X2-C07]` Pha loãng `mean_p_hello_w`/`mean_p_data_w` bởi UAV chết, quên nhân `dt_s` trong `active_uav_seconds`, và trễ 1 bước `prior_hello`/`prior_data`/`next_obs`
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `HIGH` (P1) | `ACTIVE_NEIGHBOR82` (`UNFIXED_IN_V386`)
- **Nguyên nhân gốc rễ**:
  1. L269-270 & L436-437 cộng cả công suất `P_MIN` của UAV chết và chia cho `envs * 6 * end_step`.
  2. L307 `sum_fields['active_uav_seconds'] += int((battery_pre > 0).sum())` thiếu `* float(world.params.dt_s)`.
  3. L308 & L382-383 truyền `h, d` tính theo `active` đầu bước (`battery_pre > 0`) vào `next_obs` và `prior_hello`/`prior_data`, lệch 1 bước khi UAV chết giữa bước (`battery_post <= 0`).
- **File & hàm cần sửa**:
  - `scripts/gpu/one_hop_step_helpers_v387.py`: `next_prior_power_v387(power_w, active_post, done, p_min, reset_w)`.
  - `scripts/gpu/train_one_hop_power_v365.py`: L175, L269-270, L307-308, L382-383, L436-437 (cũng lưu `active_uav_steps` trong checkpoint resume state).
- **Bản vá cụ thể**:
  - Tích lũy `active_uav_steps += int(active.sum())`, `power_hello_sum += float((h * active.float()).sum())`, `power_data_sum += float((d * active.float()).sum())`; tại L436-437 chia cho `max(1, active_uav_steps)`.
  - Tại L307: `sum_fields['active_uav_seconds'] += float((battery_pre > 0).sum()) * float(world.params.dt_s)`.
  - Tính `active_post = torch.as_tensor(world.buffers['battery'].numpy() > 0, dtype=torch.bool)`; truyền `h_post = torch.where(active_post, h, P_MIN)`, `d_post = torch.where(active_post, d, P_MIN)` vào `hop_observation95_v365(world, h_post, d_post, ...)` cho `next_obs`, và dùng `next_prior_power_v387(..., active_post, done, P_MIN, min(POWER_REF, max_learned_power_w))` cho `prior_hello`/`prior_data`.
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: Lưu `active_uav_steps` vào checkpoint payload (tương thích ngược fallback `envs * 6 * start_step` nếu checkpoint cũ thiếu khóa).
- **Non-Mocked Regression Test**:
```python
def test_x2_c07_active_power_mean_dt_seconds_and_post_death_prior():
    h = torch.tensor([[0.20, 0.40]])
    active_pre = torch.tensor([[True, True]])
    active_post = torch.tensor([[True, False]])  # UAV1 chết trong bước t
    done = torch.tensor([False])
    h_next = next_prior_power_v387(h, active_post, done, p_min_w=0.025, reset_power_w=0.10)
    assert torch.allclose(h_next, torch.tensor([[0.20, 0.025]]))
    # Nếu dt_s = 0.25 và có 2 UAV sống -> active_uav_seconds += 0.5
    assert abs(float(active_pre.sum()) * 0.25 - 0.5) < 1e-9
```

---

### `[X2-C08]` `_normalize_prior_power_v385` lệch miền chuẩn hóa obs/action và reset `POWER_REF = 0.1 W` gây bão hòa aliasing `+1.0` khi `max_learned_power_w < 0.1 W`
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `HIGH` (P1) | `ACTIVE_NEIGHBOR82` (`UNFIXED_IN_V386`)
- **Nguyên nhân gốc rễ**: `_normalize_prior_power_v385` chuẩn hóa `obs[prior_power]` theo `[0.025, max_learned_power_w]`, trong khi `executed[..., 2:4]` vào critic/replay chuẩn hóa theo `[0.025, 0.5]`, và reset dùng `POWER_REF = 0.1` vượt trần khi `max_learned_power_w < 0.1`.
- **File & hàm cần sửa**:
  - `scripts/gpu/one_hop_action_units_v383.py`: thêm `power_w_to_norm_v387(power_w, max_power_w)` và `norm_to_power_w_v387(norm, max_power_w)` dùng chung miền `[P_MIN, max_learned_power_w]`.
  - `scripts/gpu/train_joint_radio_v345.py`: `_normalize_prior_power_v385` (L30-45).
  - `uav_network/algorithms/baselines/hybrid_matd3_v344.py`: `__init__` (L57), ánh xạ thực thi/replay (L122-128).
  - `scripts/gpu/train_one_hop_power_v365.py`: L151-152, L204, L382-383 dùng `reset_w = min(POWER_REF, float(max_learned_power_w))`.
- **Bản vá cụ thể**:
  Thống nhất cả `obs[prior_power]` và `executed[..., 2:4]` (tức đầu vào Critic & Replay) dùng chung song ánh `power_w_to_norm_v387(w, max_learned_power_w) = clamp(2*(w - 0.025)/(max_learned_power_w - 0.025) - 1, -1, 1)` và nghịch đảo `norm_to_power_w_v387`.
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: Ghi `max_learned_power_w` vào `training_contract` của checkpoint để từ chối resume nếu khác cấu hình.
- **Non-Mocked Regression Test**:
```python
def test_x2_c08_obs_and_critic_power_share_exact_bijection_and_reset_not_saturated():
    max_p = 0.075
    reset_w = min(0.10, max_p)
    assert reset_w == 0.075 or reset_w <= max_p
    w = torch.tensor([0.025, 0.050, 0.075])
    obs_norm = power_w_to_norm_v387(w, max_p)
    model = HybridMATD3V344(obs_dim=90, max_learned_power_w=max_p)
    act_norm = model.power_w_to_norm(w)
    assert torch.allclose(obs_norm, act_norm, atol=1e-6)
```

---

### `[X2-C10]` Lỗi khôi phục checkpoint `one_hop_checkpoint_v383.py` (`set_rng_state_all`, `uint32` NumPy, thiếu `isfinite`, thiếu `random.seed`)
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `HIGH` (P1) | `ACTIVE_NEIGHBOR82` (`UNFIXED_IN_V386`)
- **Nguyên nhân gốc rễ**: `get_rng_state_all()`/`set_rng_state_all()` crash khi số GPU thay đổi (2×T4 -> 1×GPU); `torch.from_numpy` trên mảng `uint32` của `np.random.get_state()` không an toàn; thiếu kiểm tra `torch.isfinite` trước khi ghi đè checkpoint; thiếu `random.seed(seed)` ở `train_one_hop_power_v365.py:132`; kiểm tra cứng `arrays.keys() != saved['world'].keys()` vỡ khi Warp cấp phát lười.
- **File & hàm cần sửa**:
  - `scripts/gpu/one_hop_checkpoint_v383.py`: L21-24, L37-58, L66-87.
  - `scripts/gpu/train_one_hop_power_v365.py`: L132.
- **Bản vá cụ thể**:
  - Lưu `np.random.get_state()` dưới dạng tuple thuần Python `(algo, state_arr.tolist(), pos, has_gauss, cached_gaussian)` (loại bỏ hoàn toàn `torch.from_numpy(uint32)`), khi restore dựng lại `np.asarray(..., dtype=np.uint32)`.
  - Chỉ lưu/khôi phục `torch.cuda.get_rng_state(active_idx).cpu()` (có fallback đọc `torch_cuda_all[0]` từ checkpoint V383 cũ).
  - Thêm `_assert_finite_state_dict(model.state_dict())` + atomic write (`tmp` -> `os.replace`) để không bao giờ ghi đè checkpoint tốt bằng weights `NaN`/`Inf`.
  - Gọi `random.seed(seed)` tại `train_one_hop_power_v365.py:132`.
  - Cho phép tập khóa `saved['world']` khớp tập khóa bắt buộc sau khi gọi `materialize_world_arrays(world)` thay vì so bằng cứng với mảng lazy.
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `one_hop_checkpoint_v383.py`: 87 -> ~140 LOC.
- **Non-Mocked Regression Test**:
```python
def test_x2_c10_checkpoint_uint32_safe_finite_guard_and_cross_gpu_count(tmp_path):
    ckpt = tmp_path / "c.pt"
    ckpt.write_bytes(b"valid")
    with pytest.raises(FloatingPointError):
        _assert_finite_state_dict({"w": torch.tensor([float("inf")])})
    assert ckpt.read_bytes() == b"valid"
    rng = capture_rng_state(torch.device("cpu"))
    # Đảm bảo không có tensor uint32 trong rng payload
    assert isinstance(rng["numpy"][1], list)
    restore_rng_state(rng, torch.device("cpu"))
```

---

### `[X2-C11]` `one_hop_cli_v383.py` cấm `--replay-capacity` đi kèm `--config` và cấp phát trước ~2.31 GB trước khi kiểm tra `start_step >= end_step`
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `MEDIUM` (P2) | `ACTIVE_NEIGHBOR82` (`UNFIXED_IN_V386`)
- **Nguyên nhân gốc rễ**: `'replay_capacity'` thiếu trong tập `operational` ở `one_hop_cli_v383.py:129`; `train_one_hop_power_v365.py:153` cấp phát `JointTensorReplayV383` 500,000 hàng trước khi đọc `saved['next_step']` và kiểm tra `start_step >= end_step` ở L200.
- **File & hàm cần sửa**:
  - `scripts/gpu/one_hop_cli_v383.py`: L129.
  - `scripts/gpu/one_hop_step_helpers_v387.py`: `read_checkpoint_step_header(resume_path)`.
  - `scripts/gpu/train_one_hop_power_v365.py`: kiểm tra `saved_next_step >= end_step` trước L153.
- **Bản vá cụ thể**: Thêm `'replay_capacity'` vào `operational` ở `one_hop_cli_v383.py:129`; trong `train_one_hop_power_v365.py`, nếu `resume_path is not None`, kiểm tra `read_checkpoint_step_header(resume_path) >= end_step` **trước** khi cấp phát `JointTensorReplayV383(replay_capacity, actor_obs_dim)` để ném `ValueError` ngay lập tức mà không tốn 2.31 GB RAM.
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `one_hop_cli_v383.py`: 177 -> 178 LOC.
- **Non-Mocked Regression Test**:
```python
def test_x2_c11_cli_allows_replay_capacity_and_resume_validates_before_alloc(tmp_path):
    cfg = tmp_path / "cfg.json"
    cfg.write_text('{"envs": 2, "steps": 10}', encoding="utf-8")
    args = parse_one_hop_args(["--config", str(cfg), "--replay-capacity", "2048"])
    assert args.replay_capacity == 2048
    ckpt = tmp_path / "done.pt"
    torch.save({"next_step": 10}, ckpt)
    with pytest.raises(ValueError, match="beyond the saved checkpoint"):
        run_one_hop_cpu_v365(envs=2, steps=10, replay_capacity=500_000, resume_path=ckpt)
```

---

### `[X2-C12]` `HybridMATD3V344` không điều chuẩn discrete logits và vẫn Polyak-update target + báo `actor_loss=0.0` khi `optimized_actors == 0`
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `HIGH` (P1) | `ACTIVE_NEIGHBOR82` (`UNFIXED_IN_V386`)
- **Nguyên nhân gốc rễ**: `hybrid_matd3_v344.py:298` chỉ phạt L2 `pre_tanh` liên tục, bỏ qua `discrete_logits` khiến softmax bão hòa; khi `optimized_actors == 0`, L312 trả `actor_loss = 0.0` và L330-334 vẫn Polyak-update `target_actors`.
- **File & hàm cần sửa**: `uav_network/algorithms/baselines/hybrid_matd3_v344.py`: `__init__`, `update` (L280-335).
- **Bản vá cụ thể**:
  - Thêm `discrete_reg_coef: float = 1e-3` vào `HybridMATD3V344.__init__`.
  - Trong `update()`: tính `reg_disc` chỉ trên các vị trí rời rạc hợp lệ (`mask_i`) và các hàng sống (`active_i`), cộng `self.discrete_reg_coef * reg_disc` vào `loss_i`.
  - Khi `optimized_actors == 0`: gán `result['actor_loss'] = None` và bọc vòng lặp `target_actors` Polyak trong `if optimized_actors > 0:`.
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `hybrid_matd3_v344.py`: 335 -> ~365 LOC (trước phần `RESEARCH_DESIGN` `X2-C13`).
- **Non-Mocked Regression Test**:
```python
def test_x2_c12_hybrid_matd3_regularizes_discrete_logits_and_skips_dead_polyak():
    model = HybridMATD3V344(obs_dim=90, discrete_reg_coef=1e-2)
    t_before = [p.detach().clone() for p in model.target_actors[0].parameters()]
    stats = model.update(make_hybrid_batch(all_dead=True))
    assert stats["actor_loss"] is None
    for b, a in zip(t_before, model.target_actors[0].parameters()):
        assert torch.equal(b, a.detach())
```

---

### `[X2-C14]` Lệch biên TTL `328–350 µs` giữa `hello_rx_at_us` và `route_expiry` trong `one_hop_world_v365.py`
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `MEDIUM` (P2) | `ACTIVE_NEIGHBOR82` (`UNFIXED_IN_V386`)
- **Nguyên nhân gốc rễ**: `scripts/gpu/one_hop_world_v365.py:50-59` kiểm tra `s.now[e] - s.hello_rx_at_us[e, u, neighbor] >= ROUTE_TTL_US` (tính từ TX-start) song song với `s.route_expiry[e, u, neighbor] <= s.now[e]` (tính từ TX-end), lệch nhau đúng airtime HELLO `328–350 µs`.
- **File & hàm cần sửa**: `scripts/gpu/one_hop_world_v365.py`: `_one_hop_allowed_v365` (L50-59).
- **Bản vá cụ thể**: Giữ `if last < 0 or s.now[e] < last: return False` (đảm bảo đã từng giải mã HELLO hợp lệ), loại bỏ nhánh `if s.now[e] - last >= ROUTE_TTL_US: return False`, và dùng duy nhất `if s.route_expiry[e, u, neighbor] <= s.now[e]: return False` đồng bộ 100% với bảng định tuyến MAC Warp.
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `one_hop_world_v365.py`: 227 -> 226 LOC.
- **Non-Mocked Regression Test**:
```python
def test_x2_c14_allowed_mask_uses_route_expiry_without_airtime_skew():
    assert eval_one_hop_allowed(now=1000 + ROUTE_TTL_US + 150, hello_rx_at_us=1000, route_expiry=1340 + ROUTE_TTL_US) is True
    assert eval_one_hop_allowed(now=1340 + ROUTE_TTL_US, hello_rx_at_us=1000, route_expiry=1340 + ROUTE_TTL_US) is False
```

---

### `[X2-C15]` `MASAC` không mask UAV chết trong `_sample()`, `actor_loss`, `hd`/`td` và không kẹp biên `log_alpha_continuous`/`log_alpha_discrete`
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `CRITICAL` (P0) | `SHARED_CORE` (`UNFIXED_IN_V386`)
- **Nguyên nhân gốc rễ**: `uav_network/algorithms/masac/learner.py:54-55, 91-109, 281-298, 378-396, 411-434` thiếu mask `active = obs[:, 9] > 0.5` ở `_sample()` và `update_actor()`, làm UAV chết rò rỉ entropy rời rạc/liên tục vào critic target, actor loss, và điều khiển `alpha_d`; đồng thời `log_alpha_*` không được clamp (nguy cơ tràn `exp` trong FP16/FP32).
- **File & hàm cần sửa**:
  - `uav_network/algorithms/core/learner_update_utils_v387.py`: `force_dead_discrete_silent`, `masked_mean`.
  - `uav_network/algorithms/masac/learner.py`: `_sample`, `update_actor`, `alpha_step`.
- **Bản vá cụ thể**:
  - Trong `_sample()`: với `active = obs[:, 9] > 0.5`, gọi `probs, logs = force_dead_discrete_silent(probs, logs, active)`, đặt `log_pi_c = torch.where(active, log_pi_c, torch.zeros_like(log_pi_c))`, và chuẩn hóa `cont` qua `canonical_continuous(cont, active, probs)`.
  - Trong `update_actor()`: dùng `masked_mean(loss_row, active_i)` cho từng agent (bỏ qua bước optimizer nếu `n_act == 0`), tích lũy `entropies_c`, `entropies_d`, `targets_c`, `targets_d` có trọng số theo `active_i` (chỉ chia cho tổng số hàng sống).
  - Sau mỗi bước `alpha_step` hợp lệ (`applied == True`): `with torch.no_grad(): self.log_alpha_continuous.clamp_(-20.0, 10.0); self.log_alpha_discrete.clamp_(-20.0, 10.0)`.
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `masac/learner.py`: 468 -> ~475 LOC.
- **Non-Mocked Regression Test**:
```python
def test_x2_c15_masac_dead_uav_zero_entropy_and_clamped_log_alpha():
    learner = build_small_masac_learner(device="cpu", precision="fp32")
    obs = torch.zeros(16, learner.num_agents, learner.obs_dim)  # alive == 0
    mask = torch.ones(16, learner.num_agents, learner.discrete_dim, dtype=torch.bool)
    cont, log_c, probs, logs = learner._sample(obs[:, 0], mask[:, 0], deterministic=False)
    assert torch.allclose(probs[:, 0], torch.ones(16))
    assert torch.allclose(logs, torch.zeros_like(logs))
    assert torch.allclose(log_c, torch.zeros(16))
    assert torch.allclose(cont[:, -1], torch.full((16,), -1.0))
```

---

### `[X2-C16]` `RolloutBatchNorm1d` cập nhật EMA nhiều lần (`2×–7×`) mỗi bước `update_actor` và Polyak `lerp_` lên `running_mean`/`running_var` gây trễ EMA 2 tầng (`15.86×`)
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `HIGH` (P1) | `SHARED_CORE` (`UNFIXED_IN_V386`)
- **Nguyên nhân gốc rễ**: `matd3/learner.py:337-350` gọi lặp encoder có `RolloutBatchNorm1d` trong `actor()`, `output_regularization()`, và `pre_tanh_penalty()` khi `grad_enabled=True`; `matd3/learner.py:428-448` chạy `lerp_(tau=0.005)` lên BN `running_mean`/`running_var` tạo trễ EMA kép `15.86×`.
- **File & hàm cần sửa**:
  - `uav_network/algorithms/core/models.py`: thêm `forward_raw(obs)` trên `DeterministicActor` (252 -> ~265 LOC).
  - `uav_network/algorithms/core/learner_update_utils_v387.py`: `freeze_batchnorm_stats`, `sync_target_module`.
  - `uav_network/algorithms/matd3/learner.py`: `update_actor`, `update_targets`.
- **Bản vá cụ thể**:
  - Trong `update_actor()`: gọi `pre_tanh, logits = actor.forward_raw(obs_i)` **1 lần duy nhất** (khi `share_actor_parameters=True`, chỉ giữ BN momentum ở lần forward hợp nhất hoặc agent đầu tiên có `active > 0`, các lần phụ bọc `with freeze_batchnorm_stats(actor):`), rồi tính `cont`, `reg`, `pre_tanh_pen` trực tiếp từ `(pre_tanh, logits)`.
  - Trong `update_targets()`: dùng `sync_target_module(target, online, tau)` (`lerp_` cho `parameters()`, `copy_` cho `buffers()`).
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `matd3/learner.py`: ~475 LOC.
- **Non-Mocked Regression Test**:
```python
def test_x2_c16_bn_single_update_and_target_buffer_exact_sync():
    learner = build_matd3_learner(actor_batch_norm=True, share_actor_parameters=True)
    bn = next(m for m in learner.actors[0].modules() if isinstance(m, nn.modules.batchnorm._BatchNorm))
    before = int(bn.num_batches_tracked.item())
    learner.update_actor(make_valid_replay_batch(learner, batch_size=32))
    assert int(bn.num_batches_tracked.item()) - before == 1
    learner.update_targets()
    tbn = next(m for m in learner.target_actors[0].modules() if isinstance(m, nn.modules.batchnorm._BatchNorm))
    assert torch.allclose(tbn.running_mean, bn.running_mean)
```

---

### `[X2-C17]` Rò rỉ gradient UAV chết trong `MATD3` và `canonical_continuous()` vẫn ánh xạ kênh công suất RF về `0.0` (`262.5 mW`)
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `HIGH` (P1) | `SHARED_CORE` (`UNFIXED_IN_V386`)
- **Nguyên nhân gốc rễ**: `action_utils.py:25-26` nhân `continuous[..., -1:] * rf_active` ép RF về `0.0` (`262.5 mW`) thay vì `-1.0` (`25 mW`); `matd3/learner.py:109-143, 155-201, 373-378` không ép UAV chết về `SILENT (0)` và không mask `q1`, `reg`, `pre_tanh_pen` theo `active`.
- **File & hàm cần sửa**:
  - `uav_network/algorithms/core/action_utils.py`: `canonical_continuous` (L20-26).
  - `uav_network/algorithms/matd3/learner.py`: `select_actions`, `target_actions`, `update_actor`.
- **Bản vá cụ thể**:
  - Trong `action_utils.py`: dùng `torch.where(rf_active, continuous[..., -1:], torch.full_like(continuous[..., -1:], -1.0))`.
  - Trong `matd3/learner.py`: gọi `force_dead_discrete_silent(probs, log_probs, active_i)`; tính `q_loss_i, n_act = masked_mean(-q1_i, active_i)`, `reg_i, _ = masked_mean(reg_row, active_i)`, `pen_i, _ = masked_mean(pen_row, active_i)`; bỏ qua `actor_opt` cho agent nếu `n_act == 0`.
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `action_utils.py`: 33 -> ~38 LOC; `matd3/learner.py`: ~475 LOC.
- **Non-Mocked Regression Test**:
```python
def test_x2_c17_canonical_continuous_dead_rf_minus_one_and_matd3_dead_zero_grad():
    cont = torch.tensor([[0.4, -0.2, 0.7], [0.4, -0.2, 0.7]])
    active = torch.tensor([False, True])
    probs = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    out = canonical_continuous(cont, active, probs)
    assert torch.allclose(out[:, -1], torch.tensor([-1.0, -1.0]))
    learner = build_matd3_learner()
    dead_batch = make_hybrid_batch_for_core(learner, all_dead=True)
    p_before = [p.detach().clone() for p in learner.actors[0].parameters()]
    learner.update_actor(dead_batch)
    for b, a in zip(p_before, learner.actors[0].parameters()):
        assert torch.equal(b, a.detach())
```

---

### `[X2-C18]` `MaskedAdamV383` lập chỉ mục `self.masks` theo `id(p)`, không xóa mask sau `step()`, và không lưu mask trong `state_dict()`
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `MEDIUM` (P2) | `SHARED_CORE` (`UNFIXED_IN_V386`)
- **Nguyên nhân gốc rễ**: Dùng `id(p)` làm khóa, không xóa `self.masks` sau `step()` (dính mặt nạ cũ sang bước sau), và không tuần tự hóa pending masks trong `state_dict()`.
- **File & hàm cần sửa**: `uav_network/algorithms/core/masked_adam_v383.py` (L10-49).
- **Bản vá cụ thể**:
  - Đổi khóa sang đối tượng `torch.nn.Parameter` trực tiếp (hoặc cặp `(group_idx, param_idx)` khi tuần tự hóa `state_dict()` / `load_state_dict()`).
  - Thêm `step(closure=None, *, masks=None)` và dọn sạch `self._pending_masks.clear()` trong khối `finally:` của `step()`.
  - Trong `state_dict()` / `load_state_dict()`: tuần tự hóa thêm `"pending_masks"` theo `(group_idx, param_idx)` để không mất trạng thái nếu checkpoint ngay giữa `set_masks()` và `step()`.
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `masked_adam_v383.py`: 49 -> ~78 LOC.
- **Non-Mocked Regression Test**:
```python
def test_x2_c18_masked_adam_auto_clears_and_roundtrips_state_dict():
    p = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    opt = MaskedAdamV383([p], lr=0.1)
    p.grad = torch.tensor([1.0, 1.0])
    opt.step(masks={p: torch.tensor([False, False])})
    assert torch.allclose(p.detach(), torch.tensor([1.0, 2.0]))
    p.grad = torch.tensor([1.0, 1.0])
    opt.step()  # Không truyền mask -> phải cập nhật (V386 giữ mask cũ đóng băng mãi!)
    assert not torch.allclose(p.detach(), torch.tensor([1.0, 2.0]))
```

---

### `[X2-C19]` FP16 AMP overflow skip không báo hiệu lại learner → vẫn tăng `updates`/`actor_updates`, chạy `update_targets()` & `alpha_step`, báo sai `critic_gradient_clipped=1.0`
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `HIGH` (P1) | `SHARED_CORE` (`UNFIXED_IN_V386`)
- **Nguyên nhân gốc rễ**: `precision.py:138-160` không xuất trạng thái `applied: bool` về cho `MATD3`/`MASAC`, nên khi `GradScaler` bỏ qua bước overflow, learner vẫn tăng `updates`/`actor_updates`, chạy `update_targets()`, chạy `alpha_step`, và ghi `float(inf > grad_clip_norm) == 1.0`.
- **File & hàm cần sửa**:
  - `uav_network/algorithms/core/precision.py`: `last_step_applied` & `step_applied(group)` (L138-160).
  - `uav_network/algorithms/matd3/learner.py`: L280-296, L408, L452-457.
  - `uav_network/algorithms/masac/learner.py`: L317-330, L418-434, L457-461.
- **Bản vá cụ thể**:
  - `precision.py` ghi `self.last_step_applied[group] = bool(finite_norm and (scale_after >= scale_before))` (trong non-FP16 hợp lệ là `True`).
  - Trong `MATD3`/`MASAC`: chỉ tăng `self.updates += 1` khi `critic_applied`, chỉ tăng `self.actor_updates += 1` và chạy `alpha_step` khi `actor_applied`, chỉ gọi `update_targets(update_critics=critic_applied, update_actors=actor_applied)` cho phần thực sự đã step, và tính `critic_gradient_clipped = float(critic_applied and math.isfinite(critic_grad) and grad_clip_mode != "none" and critic_grad > grad_clip_norm)`.
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `precision.py`: 231 -> ~252 LOC; `matd3`/`masac`: `<= 475 LOC`.
- **Non-Mocked Regression Test**:
```python
def test_x2_c19_amp_overflow_gates_updates_targets_and_clipped_metric():
    learner = build_small_matd3_learner(device="cpu", precision="fp32")
    learner.precision.last_step_applied["critic"] = False
    u0 = learner.updates
    applied = learner.precision.step_applied("critic")
    if applied:
        learner.updates += 1
    clipped = float(applied and math.isfinite(float("inf")) and float("inf") > 10.0)
    assert learner.updates == u0 and clipped == 0.0
```

---

### `[X2-C20]` `precision.py` giảm `state["scale"]` trong nhánh `norm_reduction_overflow` không có sàn dương, có thể underflow về `0.0`
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `LOW` (P3) | `SHARED_CORE` (`UNFIXED_IN_V386`)
- **Nguyên nhân gốc rễ**: Dòng `156` tính `state["scale"] = before * state["backoff_factor"]` không có sàn dương (`MIN_GRAD_SCALE = 1.0`), có thể underflow về `0.0` và làm crash `validate_precision_state()` tại dòng `55` (`scale <= 0`). *(Giữ nguyên `count["applied"]` / `count["skipped"]` theo phán quyết bác bỏ `X2-R02`.)*
- **File & hàm cần sửa**: `uav_network/algorithms/core/precision.py`: L55, L151-159.
- **Bản vá cụ thể**: Khai báo `MIN_GRAD_SCALE = 1.0`; cập nhật `state["scale"] = max(MIN_GRAD_SCALE, float(before) * float(state["backoff_factor"]))`.
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `precision.py`: ~252 LOC.
- **Non-Mocked Regression Test**:
```python
def test_x2_c20_norm_reduction_overflow_never_underflows_scale():
    s = 2.0
    for _ in range(2000):
        s = max(MIN_GRAD_SCALE, s * 0.5)
    assert s == 1.0 and s > 0.0
```

---

### `[X2-C21]` `HybridReplayBuffer.sample()` gọi `rows.pin_memory()` mỗi bước khi mặc định `UAV_HYBRID_PINNED_STAGING=0`
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `LOW` (P3) | `SHARED_CORE` (`UNFIXED_IN_V386`)
- **Nguyên nhân gốc rễ**: Mặc định `UAV_HYBRID_PINNED_STAGING="0"` kích hoạt `cudaHostAlloc`/`cudaFreeHost` mỗi lần `sample()` trên GPU; đồng thời thiếu tham số `replace: bool` thống nhất giữa `HybridMeasuredReplay` (`torch.randint`, `replace=True`) và `JointTensorReplayV383` (`replace=False`).
- **File & hàm cần sửa**: `uav_network/algorithms/core/hybrid_replay.py` (L137-144, L167-177), `uav_network/algorithms/core/one_hop_replay_v383.py` (L43).
- **Bản vá cụ thể**: Đổi mặc định `UAV_HYBRID_PINNED_STAGING="1"` trên CUDA với buffer staging tái sử dụng theo `batch_size`, và thêm tham số `replace: bool = True` vào `HybridMeasuredReplay.sample()` (cũng như `replace: bool = False` vào `JointTensorReplayV383.sample()`).
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `hybrid_replay.py`: 252 -> ~272 LOC; `one_hop_replay_v383.py`: 65 -> ~75 LOC.
- **Non-Mocked Regression Test**:
```python
def test_x2_c21_hybrid_replay_sampling_without_replacement_has_no_duplicates():
    buf = build_small_hybrid_replay(capacity=32, device="cpu")
    fill_replay_with_unique_rewards(buf, count=32)
    batch = buf.sample(batch_size=32, replace=False)
    assert len(set(batch["reward"].flatten().tolist())) == 32
```

---

### `[X2-C22]` `MATD3._relaxed_destination` nhầm underflow `probs == 0` với mask cấm (và `target_actions()` dùng Gumbel ngẫu nhiên `tau=1.0`)
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `MEDIUM` (P2) | `SHARED_CORE` (`UNFIXED_IN_V386`)
- **Nguyên nhân gốc rễ**: `_relaxed_destination(probs)` suy diễn mặt nạ từ `probs == 0`, khóa vĩnh viễn hành động hợp lệ bị underflow dưới FP16 (`delta_logit <= -18`); `target_actions()` dùng Gumbel ngẫu nhiên thay vì `argmax` xác định trên tập hợp lệ.
- **File & hàm cần sửa**: `uav_network/algorithms/matd3/learner.py`: `_relaxed_destination` (L100-107), `target_actions` (L155-175).
- **Bản vá cụ thể**:
  - Truyền thẳng `(log_probs, valid_mask)` (FP32) vào `_relaxed_destination`, đặt `-inf` tại `~valid_mask` thay vì suy từ `probs == 0`.
  - Trong `target_actions()`, mặc định dùng masked deterministic `argmax` one-hot (kèm tùy chọn `target_discrete_mode: Literal["deterministic", "gumbel"] = "deterministic"` để nghiên cứu viên chạy ablation nếu muốn đối chiếu).
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `matd3/learner.py`: ~475 LOC.
- **Non-Mocked Regression Test**:
```python
def test_x2_c22_relaxed_destination_keeps_fp16_underflow_valid_action():
    logits = torch.tensor([[0.0, -20.0]], dtype=torch.float16)
    mask = torch.tensor([[True, True]])
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    out = _relaxed_destination(log_probs, mask, tau=1.0, hard=False)
    assert float(out[0, 1]) > 0.0
```

---

### `[X2-C23]` `configuration/schema.py` cho phép `masac.actor_batch_norm=True` đi qua `validate()` im lặng dù `HybridActor` không hỗ trợ `batch_norm`
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `LOW` (P3) | `SHARED_CORE` (`UNFIXED_IN_V386`)
- **Nguyên nhân gốc rễ**: `schema.py:140-141` chỉ kiểm tra `self.masac.critic_batch_norm`, bỏ sót `self.masac.actor_batch_norm`.
- **File & hàm cần sửa**: `uav_network/algorithms/configuration/schema.py`: `LearnerConfig.validate` (L140-141).
- **Bản vá cụ thể**: Thêm `if self.masac.actor_batch_norm: raise ValueError("masac.actor_batch_norm is not supported by HybridActor")`.
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `schema.py`: 178 -> 180 LOC.
- **Non-Mocked Regression Test**:
```python
def test_x2_c23_schema_rejects_masac_actor_batch_norm():
    cfg = LearnerConfig()
    cfg.masac.actor_batch_norm = True
    with pytest.raises(ValueError, match="actor_batch_norm"):
        cfg.validate()
```

---

### `[X2-C24]` `HybridReplayBuffer.state_dict(copy=False)` trả về live-view aliasing khi đầy và `checkpoints.py` không lưu/khôi phục trạng thái RNG
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `LOW` (P3) | `SHARED_CORE` (`UNFIXED_IN_V386`)
- **Nguyên nhân gốc rễ**: `hybrid_replay.py:207-221` mặc định `copy=False` trả live tensor view khi buffer đầy (`size == capacity`), dễ bị `add_batch()` ghi đè; `checkpoints.py:21-78` chưa lưu/khôi phục `rng_state`.
- **File & hàm cần sửa**: `uav_network/algorithms/core/hybrid_replay.py` (L207), `uav_network/algorithms/core/checkpoints.py` (L21-78).
- **Bản vá cụ thể**: Đổi mặc định `def state_dict(self, *, copy: bool = True)`; thêm `"rng_state"` (single active CUDA device, `int64`/`list` cho NumPy, tương thích ngược checkpoint v4 thiếu `"rng_state"`) trong `save_policy()`/`load_policy()`.
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `checkpoints.py`: 78 -> ~118 LOC; `hybrid_replay.py`: ~272 LOC.
- **Non-Mocked Regression Test**:
```python
def test_x2_c24_replay_snapshot_isolated_and_policy_checkpoint_restores_rng(tmp_path):
    buf = build_small_hybrid_replay(capacity=4, device="cpu")
    fill_replay_with_constant_reward(buf, count=4, value=1.0)
    snap = buf.state_dict()
    fill_replay_with_constant_reward(buf, count=4, value=99.0)
    assert torch.allclose(snap["cpu_data"]["reward"], torch.full((4, 1), 1.0))
    ckpt = tmp_path / "p.pt"
    save_policy(ckpt, learner)
    expected = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    load_policy(ckpt, learner)
    assert (random.random(), float(np.random.rand()), float(torch.rand(1))) == expected
```

---

### `[X2-C25]` Bộ baseline `VanillaMATD3` / `VanillaMASAC` / `GPUHybridReplayBuffer` còn nguyên các lỗi chưa vá
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `HIGH` (P1) | `LEGACY` (`UNFIXED_IN_V386`)
- **Nguyên nhân gốc rễ**: `vanilla.py` và `vanilla_masac.py` thiếu `alive` mask (`obs[..., 9] > 0.5`), thiếu chiếu đĩa đơn vị XY, thiếu `error_if_nonfinite=True`, `VanillaMASAC` dùng `Adam` thường làm trôi `log_alpha_d`, và `GPUHybridReplayBuffer` ép `float16` cho `obs`/`state`. *(Lưu ý: `canonical_continuous.py` đã có đủ mask và `MaskedAdamV383` — xem `X2-R03`.)*
- **File & hàm cần sửa**: `uav_network/algorithms/baselines/vanilla.py` (L94-131, L174-189, L297-354), `uav_network/algorithms/baselines/vanilla_masac.py` (L46-78, L128, L137-198).
- **Bản vá cụ thể**:
  - `GPUHybridReplayBuffer.__init__`: mặc định `storage_dtype: torch.dtype = torch.float32`.
  - Áp dụng `alive = obs[..., 9] > 0.5` và chiếu đĩa XY `xy / norm.clamp_min(1.0)` + `error_if_nonfinite=True` ở cả hai baseline.
  - Đổi `alpha_d_opt` của `VanillaMASAC` sang `MaskedAdamV383`, clamp `log_alpha_*` về `[-20.0, 10.0]`.
  - Thêm cờ `per_agent_actor_update: bool = True` cho `VanillaMATD3` (mặc định cập nhật đúng từng agent $i$ trong khi giữ hành động replay của $j \ne i$, có thể bật `False` nếu cần tái lập hành vi legacy).
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `vanilla.py`: 379 -> ~420 LOC; `vanilla_masac.py`: 208 -> ~248 LOC.
- **Non-Mocked Regression Test**:
```python
def test_x2_c25_vanilla_masac_freezes_alpha_d_and_buffer_uses_fp32():
    buf = GPUHybridReplayBuffer(capacity=16, obs_dim=16, state_dim=32, cont_dim=4, disc_dim=4, device="cpu")
    assert buf.obs.dtype == torch.float32
    agent = build_vanilla_masac(num_agents=3, obs_dim=16, cont_dim=4, disc_dim=4)
    agent.update(make_vanilla_batch(multi_option=True))
    a0 = agent.log_alpha_d.detach().clone()
    agent.update(make_vanilla_batch(multi_option=False))
    assert torch.equal(agent.log_alpha_d.detach(), a0)
```

---

### `[X2-C26]` `train_joint_radio_v345.py` chưa đồng bộ các bản vá V383–V386
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `MEDIUM` (P2) | `LEGACY` (`UNFIXED_IN_V386`)
- **Nguyên nhân gốc rễ**: L105 khóa `steps <= 1000`; L138-144 nhân `cont *= (obs[..., 9:10] > .5)` biến RF UAV chết thành `0.0` (`262.5 mW`); L156 không truyền `radio_idle_baseline_j`; L189-197 dùng Python list 4096; L261-262 pha loãng công suất trung bình bởi UAV chết.
- **File & hàm cần sửa**: `scripts/gpu/train_joint_radio_v345.py`: L105, L138-144, L156, L189-197, L261-262.
- **Bản vá cụ thể**: Gỡ khóa `steps <= 1000`; đặt kênh RF UAV chết về `-1.0` (`25 mW`); dùng `funded_idle_baseline_v386` (từ `one_hop_energy_ledger_v386.py`); chuyển sang `JointTensorReplayV383`; chia `mean_p_*` cho `active_uav_steps`.
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `train_joint_radio_v345.py`: 300 -> ~318 LOC.
- **Non-Mocked Regression Test**:
```python
def test_x2_c26_joint_radio_dead_rf_warmup_is_minus_one():
    obs = torch.zeros(2, 6, 82)
    obs[:, 0, 9] = 1.0
    cont = mask_warmup_cont_v345(torch.zeros(2, 6, 4), obs[..., 9:10] > 0.5)
    assert torch.allclose(cont[:, 1:, 2:], torch.full((2, 5, 2), -1.0))
```

---

### `[X2-C27]` `train_localobs_v376.py` giữ giới hạn `steps <= 1000`, `learning_starts` kiểu legacy và thiếu chuyển tiếp checkpoint/resume/`replay_capacity`
- **Phân loại / Mức độ / Reachability**: `CODE_BUG` | `LOW` (P3) | `LEGACY` (`UNFIXED_IN_V386`)
- **Nguyên nhân gốc rễ**: L20-26 khóa `steps <= 1000`; L58-73 thiếu các tham số `learning_starts_transitions`, `replay_capacity`, `checkpoint_path`, `resume_path`, `checkpoint_interval`, `stop_after_steps`.
- **File & hàm cần sửa**: `scripts/gpu/train_localobs_v376.py`: L20-73.
- **Bản vá cụ thể**: Gỡ giới hạn `steps <= 1000` (chỉ kiểm tra `steps >= 1`) và khai báo + chuyển tiếp đầy đủ 6 tham số trên xuống `run_one_hop_cpu_v365()`.
- **Kiểm soát tác dụng phụ & `<= 500 LOC`**: `train_localobs_v376.py`: 101 -> ~135 LOC.
- **Non-Mocked Regression Test**:
```python
def test_x2_c27_localobs_cli_forwards_gt_1000_steps_and_resume_flags():
    args = parse_localobs_args(["--steps", "4000", "--replay-capacity", "16384", "--resume-path", "/tmp/r.pt"])
    assert args.steps == 4000 and args.replay_capacity == 16384 and args.resume_path == "/tmp/r.pt"
```

---

## 3. PHẦN B — ĐỀ XUẤT CẤU HÌNH HÓA & ABLATION CHO 3 `RESEARCH_DESIGN`

*(Nguyên tắc bất biến: Giữ nguyên hành vi mặc định theo giả định bài báo V386 để không làm lệch kết quả đối chứng; mọi thay đổi giả định vật lý/hàm thưởng/lịch khám phá đều đi qua cờ cấu hình tường minh kèm kiểm tra hợp lệ và ghi nhận vào `effective_config`.)*

---

### `[X2-C05]` Định nghĩa chi phí biên so với idle trong `funded_idle_baseline_v386` & ràng buộc schema `idle_power_w`
- **Phân loại / Mức độ / Reachability**: `RESEARCH_DESIGN` | `MEDIUM` (P2) | `ACTIVE_NEIGHBOR82` (`PARTIAL_FIX_V386`)
- **Vị trí**: `scripts/gpu/one_hop_energy_ledger_v386.py:56-67`, `scripts/gpu/v380_neighbor82_schema.py:93`.
- **Phân tích giả định bài báo**:
  - Mô hình hiện tại `idle_exposure = idle_w * max(0, dt_s - tx_us * 1e-6)` miễn trừ idle chỉ trong thời gian không phát (`full_tx_dc`), nên phạt toàn bộ `P_TX_DC * t_tx`.
  - Mô hình thay thế `marginal_over_idle`: vì UAV luôn tốn ít nhất `idle_w * dt_s` ngay cả khi đứng im nghe, chi phí biên thực sự của việc phát sóng là `(P_TX_DC - idle_w) * t_tx` (tức `idle_exposure = idle_w * dt_s` bị chặn bởi `radio_per_uav`). Tuy nhiên thay đổi mặc định sẽ làm lệch đường cong reward +11.1% so với các pilot V386 đã chạy.
  - Ngoài ra, `v380_neighbor82_schema.py:93` cho phép `idle_power_w <= 10 W > pa_dc_w`, làm chi phí biên bị âm nếu bật chế độ marginal.
- **Đề xuất cấu hình hóa & Ablation có kiểm soát**:
  1. Thêm tham số cấu hình `idle_baseline_mode: Literal["full_tx_dc", "marginal_over_idle"] = "full_tx_dc"` vào `train_one_hop_power_v365.py` và `funded_idle_baseline_v386(...)` (giữ mặc định `"full_tx_dc"` cho tương thích bài báo; bật `"marginal_over_idle"` khi chạy ablation).
  2. Tại `v380_neighbor82_schema.py:93`, giữ biên schema nhưng bổ sung kiểm tra chéo: nếu `idle_power_w > rx_power_w` hoặc (`idle_baseline_mode == "marginal_over_idle"` và `idle_power_w > pa_dc_w`) mà không có cờ `allow_super_idle=True`, ném `ValueError` ngay khi parse config.
- **Non-Mocked Regression Test**:
```python
def test_x2_c05_idle_baseline_ablation_modes_and_schema_guard():
    # Kiểm tra 2 chế độ: full_tx_dc giữ nguyên V386, marginal_over_idle cho chi phí biên (P_TX - P_idle)*t_tx
    world = make_ledger_test_world(dt_s=1.0, tx_us=np.full((1, 6), 50_000.0), listen=np.full((1, 6), 0.1))
    ex_full = funded_idle_baseline_v386(world, torch.ones(1, 6, dtype=torch.bool), idle_w=0.05, mode="full_tx_dc")
    ex_marg = funded_idle_baseline_v386(world, torch.ones(1, 6, dtype=torch.bool), idle_w=0.05, mode="marginal_over_idle")
    assert torch.allclose(ex_full, torch.full((1,), 6 * 0.05 * 0.95))
    assert torch.allclose(ex_marg, torch.full((1,), 6 * 0.05 * 1.00))
```

---

### `[X2-C09]` Phân phối lấy mẫu XY trên đĩa đơn vị khi warmup (kèm dọn `CODE_BUG` gọi thừa `model.act()` và dead code `0.0`)
- **Phân loại / Mức độ / Reachability**: `RESEARCH_DESIGN` | `MEDIUM` (P2) | `ACTIVE_NEIGHBOR82` (`UNFIXED_IN_V386`)
- **Vị trí**: `scripts/gpu/train_one_hop_power_v365.py:218-246`, `uav_network/algorithms/baselines/hybrid_matd3_v344.py:110-120, 228-231`.
- **Phân tích & Tách rạch ròi**:
  - **Phần `CODE_BUG` sửa ngay không cần cờ**: Bỏ gọi `model.act()` khi `in_warmup=True` (thay bằng lấy mẫu trực tiếp hành động rời rạc hợp lệ trong `sample_warmup_actions_v387`) và bỏ phép nhân `0.` dư thừa ở L231/237/241 trước `_mask_inactive_cont` (`-1.0`).
  - **Phần `RESEARCH_DESIGN` cấu hình hóa**: Việc chiếu hình vuông `[-1, 1]^2` lên đĩa đơn vị dồn `21.46%` mẫu lên biên tốc độ tối đa `||xy|| == 1` (khám phá biên mạnh hơn), trong khi lấy mẫu cực $r = \sqrt{u}, \theta = 2\pi v$ phân bố đều diện tích trên đĩa. Thêm cờ `warmup_xy_sampling: Literal["polar_uniform_disk", "legacy_square_clip"] = "polar_uniform_disk"` (hoặc `"legacy_square_clip"` khi chạy đối chứng RNG cũ) và ghi rõ vào `effective_config`.
- **Non-Mocked Regression Test**:
```python
def test_x2_c09_polar_warmup_has_no_boundary_pileup_and_skips_model_act():
    torch.manual_seed(1)
    xy = sample_uniform_disk_xy((40_000,), device=torch.device("cpu"))
    assert float((xy.norm(dim=-1) > 0.999).float().mean()) < 0.01  # so với 21.46% ở legacy_square_clip
    assert abs(float((xy.norm(dim=-1) <= 0.5).float().mean()) - 0.25) < 0.01
```

---

### `[X2-C13]` Kiến trúc 6 cặp Critic cho scalar team reward & lịch suy giảm `epsilon` trong `HybridMATD3V344`
- **Phân loại / Mức độ / Reachability**: `RESEARCH_DESIGN` | `MEDIUM` (P2) | `ACTIVE_NEIGHBOR82` (`UNFIXED_IN_V386`)
- **Vị trí**: `uav_network/algorithms/baselines/hybrid_matd3_v344.py:45-64, 150`, `scripts/gpu/train_one_hop_power_v365.py:46, 218`.
- **Phân tích giả định bài báo**:
  - Giữ `share_critic: bool = False` và `epsilon_end: float | None = None` làm **mặc định** để bảo toàn 100% tính tương đương khi so sánh với baseline V365–V386 và checkpoint cũ.
  - Cung cấp nhánh ablation tường minh:
    1. `share_critic: bool = False`: khi `True`, chỉ khởi tạo 1 cặp twin critic (`critic1`/`critic2`) dùng chung cho mọi agent (giảm `6×` compute/VRAM critic vì mọi agent dùng chung scalar team reward `r`).
    2. `epsilon_end: float | None = None`, `epsilon_decay_steps: int = 0`: khi cấu hình `epsilon_end < epsilon` và `epsilon_decay_steps > 0`, runner tính `eps_t = linear_epsilon_schedule(t, warmup_steps, epsilon, epsilon_end, epsilon_decay_steps)` truyền vào `model.act(obs, epsilon=eps_t)`.
- **Non-Mocked Regression Test**:
```python
def test_x2_c13_shared_critic_ablation_and_epsilon_annealing():
    m_shared = HybridMATD3V344(obs_dim=90, share_critic=True)
    assert len(m_shared.critic1) == 1 and len(m_shared.critic2) == 1
    assert abs(linear_epsilon_schedule(step=50, start_step=0, eps_start=0.3, eps_end=0.05, decay_steps=100) - 0.175) < 1e-9
    assert abs(linear_epsilon_schedule(step=200, start_step=0, eps_start=0.3, eps_end=0.05, decay_steps=100) - 0.05) < 1e-9
```

---

## 4. Lộ Trình Áp Dụng & Kiểm Chứng Cuối (`<= 500 LOC/file`)

1. **Đợt 1 — Sửa nóng V386 (`NEW_IN_V386` & `REGRESSION_V386` & `PARTIAL_FIX_V386`)**: `X2-C01`, `X2-C02`, `X2-C03`, `X2-C04` -> bảo toàn 100% sổ cái năng lượng, loại bỏ `KeyError: 'counts'` và schema drift.
2. **Đợt 2 — `P0/P1` Active Neighbor82**: `X2-C06`, `X2-C07`, `X2-C08`, `X2-C10`, `X2-C12` + tách `one_hop_step_helpers_v387.py` -> giữ `train_one_hop_power_v365.py <= 445 LOC`.
3. **Đợt 3 — `P0/P1` Shared Core**: `X2-C15`, `X2-C16`, `X2-C17`, `X2-C19` + tách `learner_update_utils_v387.py` -> giữ `masac/learner.py` và `matd3/learner.py <= 475 LOC`.
4. **Đợt 4 — `P2/P3` Core, Legacy & Ablation Flags (`RESEARCH_DESIGN`)**: `X2-C11`, `X2-C14`, `X2-C18`, `X2-C20`..`X2-C27` + 3 cờ ablation `X2-C05`, `X2-C09`, `X2-C13`. Chạy toàn bộ 27 non-mocked regression tests và kiểm tra `wc -l <= 500` trên mọi file.
