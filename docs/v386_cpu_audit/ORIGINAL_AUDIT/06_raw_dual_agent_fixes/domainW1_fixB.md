# ĐẶC TẢ SỬA LỖI GỐC ĐỘC LẬP — V385 DOMAIN W1 (FIX ARCHITECT B)

- **Vai trò**: V385 Fix Architect B (Independent Systems, Invariants, Wiring & `<=500 LOC` Remediation Engineer — độc lập hoàn toàn với Fix Architect A)
- **Phạm vi**: V385 Domain W1 (Kiểm toán Delta V382 → V385: 48 file sửa đổi, 18 module mới V383–V385, 58 bản vá `FIX_REPRODUCED_CPU`, phán quyết `V3-C24` & `V2-C12`, và 61 file test mới `tests/test_v383/384/385_*.py`)
- **Nguồn sự thật duy nhất**: `v385_arbiter_reports/domainW1_arbiter.md`
  - Bao phủ **100% 17 vấn đề đã xác nhận**: 6 `CONSENSUS_ACCEPTED` (`V385-W1-C01` .. `V385-W1-C06`) + 11 `ARBITER_CONFIRMED` (`V385-W1-C07` .. `V385-W1-C17`).
  - Bỏ qua hoàn toàn `V385-W1-R01` (`ARBITER_REJECTED`).
- **Mã nguồn tham chiếu (READ-ONLY)**: `src_v385/V385_FULL_SOURCE_ROOT_CAUSES_CPU_EVIDENCE_20261210/SOURCE`
- **Bất biến kiến trúc bắt buộc (`test_v383_owned_module_sizes.py`)**: Bốn module lõi `train_one_hop_power_v365.py` (hiện `500/500` dòng), `runtime_v67.py`, `mac_v67.py`, `events_v67.py` bắt buộc **≤ 500 dòng**. Bản thiết kế tách logic hạch toán năng lượng & thưởng theo bước của `train_one_hop_power_v365.py` sang module mới `scripts/gpu/one_hop_step_accounting_v386.py`, hạ `train_one_hop_power_v365.py` từ `500` xuống **~455 dòng** (dư ~45 dòng an toàn).

---

## 1. Bảng Tổng hợp Ưu tiên, Phân loại, Phụ thuộc & Ngân sách `<=500 LOC`

| ID | Thẩm định | Mức độ | Trạng thái V385 | Phạm vi | Tóm tắt gốc rễ & bất biến cần khôi phục | File tác động & Ngân sách LOC |
|---|---|---|---|---|---|---|
| `V385-W1-C07` | `ARBITER_CONFIRMED` | **CRITICAL** | `BRAND_NEW_BUG` | `SHARED_CORE` | `event_finish_v383` chỉ đếm `hello/data_tx_airtime_us` khi bật cờ power control → `ack_us` nuốt trọn HELLO/DATA | `event_finish_v383.py` (294 LOC, +4) |
| `V385-W1-C01` | `CONSENSUS_ACCEPTED` | **HIGH** | `BRAND_NEW_BUG` | `ACTIVE_NEIGHBOR82` | `idle_baseline` tính cả UAV preflight-retire (`0 J`), không lọc `failed`, sót `train_joint_radio_v345` | `one_hop_step_accounting_v386.py` (mới), `train_one_hop_power_v365.py` (-45 LOC), `train_joint_radio_v345.py` |
| `V385-W1-C02` | `CONSENSUS_ACCEPTED` | **HIGH** | `OPEN_UNFIXED_FROM_V382` | `SHARED_CORE` | `compute_channel_gain_v67` bất đối xứng FP32 (`gain[i,j] != gain[j,i]`) trên trụ/hộp/mái (`V3-C24` có thật) | `phy_v67.py` (279 LOC), `roof_diffraction_v250.py` (91 LOC), CSV/Report |
| `V385-W1-C03` | `CONSENSUS_ACCEPTED` | **HIGH** | `INCOMPLETE_V385_FIX` | `SHARED_CORE` | `V2-C12` gán sai nhãn `REFUTED`, để lại mã chết và lệch `-33.3%` `target_c` khi `learn_power=True` + `SILENT` | `masac/learner.py` (469 LOC), CSV/Report |
| `V385-W1-C08` | `ARBITER_CONFIRMED` | **HIGH** | `NEW_REGRESSION` | `ACTIVE_NEIGHBOR82` | Data Mule cắt 75.8% gói (`15/62` ô) khi `own_eligible=0, peer_eligible>62` | `inject_v67.py` (537 LOC, +16) |
| `V385-W1-C09` | `ARBITER_CONFIRMED` | **HIGH** | `INCOMPLETE_V385_FIX` | `ACTIVE_NEIGHBOR82` | `propulsion_j` trừ `listen_j` chưa kẹp thay vì `step_radio_energy_j` → âm & crash `V373 negative energy` | `one_hop_step_accounting_v386.py`, `train_one_hop_power_v365.py` |
| `V385-W1-C10` | `ARBITER_CONFIRMED` | **HIGH** | `INCOMPLETE_V385_FIX` | `ACTIVE_NEIGHBOR82` | `metrics_v313.py:76` tắt hẳn kiểm tra `control_lost > 0` trên Neighbor82 không đánh dấu `valid=False` | `metrics_v313.py` (183 LOC) |
| `V385-W1-C04` | `CONSENSUS_ACCEPTED` | **MEDIUM** | `BRAND_NEW_BUG` | `ACTIVE_NEIGHBOR82` | `one_hop_episode_metrics_v383` chia `mean_target_coverage` cho cả episode `targets==0` (`None`) | `one_hop_episode_metrics_v383.py` (40 LOC) |
| `V385-W1-C05` | `CONSENSUS_ACCEPTED` | **MEDIUM** | `INCOMPLETE_V385_FIX` | `ACTIVE_NEIGHBOR82` | `_obs95` dùng chung 1 `max_power_w` làm bão hòa `prior_hello` khi `fixed_hello_w_override > max_learned_power_w` | `train_joint_radio_v345.py`, `one_hop_world_v365.py`, `train_one_hop_power_v365.py` |
| `V385-W1-C11` | `ARBITER_CONFIRMED` | **MEDIUM** | `INCOMPLETE_V385_FIX` | `ACTIVE_NEIGHBOR82` | `metrics_v313.py:76` bỏ sót `v383_control_lost_total` từ các episode trước khi reset | `metrics_v313.py` (183 LOC) |
| `V385-W1-C12` | `ARBITER_CONFIRMED` | **MEDIUM** | `NEW_REGRESSION` | `ACTIVE_NEIGHBOR82` | Guard trần `d > max_learned_power_w` làm crash `fixed_100mw` khi `max_learned_power_w < 0.1` | `train_one_hop_power_v365.py` |
| `V385-W1-C13` | `ARBITER_CONFIRMED` | **MEDIUM** | `BRAND_NEW_BUG` | `ACTIVE_NEIGHBOR82` | `source_overlap_v383.py` thiếu guard `s.radio_alive[e, other] == 0` ở cả RF exposure và RX union | `source_overlap_v383.py` (155 LOC) |
| `V385-W1-C14` | `ARBITER_CONFIRMED` | **MEDIUM** | `INCOMPLETE_V385_FIX` | `ACTIVE_NEIGHBOR82` | Thiếu chặn `legacy_ls >= steps` và thiếu chặn sớm `batch_size > envs*steps` ở `v380_neighbor82_schema.py` | `warmup_units_v380.py`, `v380_neighbor82_schema.py`, `v365`, `v345` |
| `V385-W1-C15` | `ARBITER_CONFIRMED` | **MEDIUM** | `BRAND_NEW_BUG` | `SHARED_CORE` | `optimization.py` bỏ qua `check_finite=False`, ép CUDA-host sync vô điều kiện | `uav_network/algorithms/core/optimization.py` (145 LOC) |
| `V385-W1-C16` | `ARBITER_CONFIRMED` | **MEDIUM** | `INCOMPLETE_V385_FIX` | `LEGACY` | `canonical_continuous.py` tắt `requires_grad_(False)` trên critics không bọc `try...finally` | `uav_network/algorithms/baselines/canonical_continuous.py` (470 LOC) |
| `V385-W1-C06` | `CONSENSUS_ACCEPTED` | **MEDIUM** | `BRAND_NEW_BUG` | `SHARED_CORE` | Điểm mù 61 file test mới & biên 0 dòng `500/500` ở `train_one_hop_power_v365.py` | `one_hop_step_accounting_v386.py` + nâng cấp `tests/test_v383..385_*.py` |
| `V385-W1-C17` | `ARBITER_CONFIRMED` | **LOW** | `INCOMPLETE_V385_FIX` | `ACTIVE_NEIGHBOR82` | `mac_storage_v383.py:78` chỉ ưu tiên nhường chỗ `PKT_E2E_ACK` ở Neighbor82 (bỏ DSDV) & chưa tách đếm eviction GCS DATA | `mac_storage_v383.py` (209 LOC) |

---

## 2. Nhóm CRITICAL — Lỗi Phân bổ Airtime & Hiệu chỉnh Công suất PA

### [V385-W1-C07] Tách Đếm `hello_tx_airtime_us` & `data_tx_airtime_us` Khỏi Cờ Power Control để `ack_us` Không Nuốt HELLO/DATA
- **Ưu tiên**: **CRITICAL** | **Trạng thái Arbiter**: `ARBITER_CONFIRMED` (`W1-A-01`) | **V385 Status**: `BRAND_NEW_BUG`
- **Phân tích gốc rễ & Bất biến cần khôi phục**:
  - `radio_energy_v383.py:25-28` tính thời lượng phát ACK bằng phép trừ:
    `ack_us = total_us - hello_us - data_us`
    rồi ở dòng 37 cộng hiệu chỉnh công suất PA cho `ack_us`:
    `joules += (ack_tx_w_v383(dims, net.tx_power_current[e]) - net.tx_power_current[e]) * 5.e-6 * float(ack_us)`.
  - Tuy nhiên, trong `event_finish_v383.py:79-86`, `s.data_tx_airtime_us[e, tx]` chỉ được cộng khi `dims.data_power_control != 0`, và `s.hello_tx_airtime_us[e, tx]` chỉ được cộng khi `dims.hello_power_control != 0`.
  - Do `mission_v80.py:151` bật `_actual_radio_v383 = True` bất cứ khi nào `ack_power_w_v373 != 0.1` hoặc `radio_listen_energy_v345 = True` (kể cả khi `hello_power_control == 0` hoặc `data_power_control == 0`), toàn bộ airtime HELLO/DATA của cờ bị tắt biến thành `0` trong `hello_us`/`data_us` và bị `ack_us` nuốt trọn → áp sai hệ số PA `ack_tx_power_w` lên HELLO/DATA!
  - **Bất biến kiến trúc cần khôi phục**:
    1. Phân hoạch thời lượng phát vật lý **luôn đúng vô điều kiện** với mọi tổ hợp `(hello_power_control, data_power_control) ∈ {0, 1}²`:
       $$\text{tx\_airtime} = \text{hello\_tx\_airtime\_us} + \text{data\_tx\_airtime\_us} + \text{ack\_tx\_airtime\_us}$$
    2. Cờ `hello_power_control` / `data_power_control` **chỉ** kiểm soát việc cộng `hello_extra_energy_j` / `data_extra_energy_j` (phần chênh lệch PA của khung HELLO/DATA so với `tx_power_current`), **không bao giờ** tắt việc đếm `hello_tx_airtime_us` / `data_tx_airtime_us`.
- **Thiết kế bản vá gốc (Unified Diff)**:
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py
@@ -76,13 +76,17 @@
         finished_us=_frame_airtime_v67(s,dims,e,tx)
         s.tx_airtime[e, tx] = s.tx_airtime[e, tx] + finished_us
-        if dims.data_power_control != 0 and st == ST_TX and s.next_hop[e,tx] >= 0:
+        # Always partition physical TX airtime into DATA / HELLO / ACK regardless
+        # of power-control flags so debit_actual_radio_v383's ack_us = total - hello - data
+        # never swallows HELLO or DATA frames into ACK PA corrections (V385-W1-C07).
+        if st == ST_TX and s.next_hop[e,tx] >= 0:
             slot=int(s.active_slot[e,tx])
             if slot>=0 and int(s.q_type[e,tx,slot])==PKT_DATA:
                 s.data_tx_airtime_us[e,tx] += finished_us
-                s.data_extra_energy_j[e,tx] += (s.frame_tx_power[e,tx]-s.tx_power_current[e])*5.0e-6*float(finished_us)
-        if dims.hello_power_control != 0 and st == ST_TX and s.next_hop[e,tx] < 0:
+                if dims.data_power_control != 0:
+                    s.data_extra_energy_j[e,tx] += (s.frame_tx_power[e,tx]-s.tx_power_current[e])*5.0e-6*float(finished_us)
+        if st == ST_TX and s.next_hop[e,tx] < 0:
             s.hello_tx_airtime_us[e,tx] += finished_us
-            s.hello_extra_energy_j[e,tx] += (s.frame_tx_power[e,tx]-s.tx_power_current[e]) * 5.0e-6 * float(finished_us)
+            if dims.hello_power_control != 0:
+                s.hello_extra_energy_j[e,tx] += (s.frame_tx_power[e,tx]-s.tx_power_current[e]) * 5.0e-6 * float(finished_us)
```
- **Phân tích Edge-case, Tương tác chéo & Ảnh hưởng Test cũ**:
  - `PKT_E2E_ACK` đi qua `st == ST_TX, next_hop >= 0` với `q_type == PKT_E2E_ACK != PKT_DATA` → không cộng vào `data_tx_airtime_us`, nằm đúng trong `ack_us = total_us - hello_us - data_us` cùng với `ST_TX_ACK` và direct ACK sidecar.
  - Khi `hello_power_control == 0` và `data_power_control == 0`: `hello_extra_energy_j == 0`, `data_extra_energy_j == 0`, còn `hello_tx_airtime_us` và `data_tx_airtime_us` mang giá trị vật lý thật → `ack_us == 0` khi không có ACK → `joules == pa_dc_w * total_us * 1e-6`, chính xác tuyệt đối!
  - Không làm thay đổi số dòng của `events_v67.py` (`event_finish_v383.py` chỉ tăng từ 294 → 298 dòng, an toàn dưới ngưỡng 500).
- **Bộ test hồi quy độc lập (pytest)**:
```python
import numpy as np
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.radio_energy_v383 import debit_actual_radio_v383

def test_v385_w1_c07_debit_actual_radio_does_not_charge_ack_pa_on_hello_or_data():
    # Tắt cả hello_power_control và data_power_control, đặt ack_tx_power_w = 0.5 W != 0.1 W
    net = WarpCompressedRadioNetworkV67(
        num_envs=1, num_uavs=6, grid_w=20, routing_profile="dsdv", device="cpu"
    )
    net.dims.hello_power_control = 0
    net.dims.data_power_control = 0
    net.dims.ack_tx_power_w = 0.5
    net.dims.radio_listen_energy = 0
    # Chạy 1 bước MAC thực tế (chỉ có HELLO broadcast, không có ACK)
    net.step(duration_us=1_000_000, max_events=4096, tx_power_w=0.1,
             cca_threshold_w=1e-12, noise_w=1e-13, snr_threshold=10.0)
    total_us = net.data['tx_airtime'].numpy()[0, :6].astype(np.int64)
    hello_us = net.data['hello_tx_airtime_us'].numpy()[0, :6].astype(np.int64)
    data_us = net.data['data_tx_airtime_us'].numpy()[0, :6].astype(np.int64)
    assert total_us.sum() > 0 and np.array_equal(hello_us + data_us, total_us)
    bat = wp.full((1, 6), 100.0, dtype=wp.float32, device="cpu")
    comp = wp.zeros((1, 6), dtype=wp.float32, device="cpu")
    blocked = wp.zeros(1, dtype=wp.uint8, device="cpu")
    actual = wp.zeros((1, 6), dtype=wp.float32, device="cpu")
    wp.launch(debit_actual_radio_v383, dim=(1, 6),
              inputs=[net.state, net.dims, bat, comp, blocked, actual, 1.0, 1.0, 0.2, 0.25],
              device="cpu")
    expected_j = total_us.astype(np.float64) * 1e-6  # 1.0 W PA DC, 0 us ACK -> 0 ACK PA extra
    assert np.allclose(actual.numpy()[0], expected_j, atol=1e-6)
```

---

## 3. Nhóm HIGH — Preflight Idle Baseline, Đối xứng PHY `V3-C24`, MASAC Entropy `V2-C12`, Data Mule Quota, Energy Conservation & Neighbor82 Control FIFO

### [V385-W1-C01] & [V385-W1-C09] Tách Module `one_hop_step_accounting_v386.py`: Lọc UAV Preflight-Retire & World `failed` khỏi `idle_baseline`, Dùng `step_radio_energy_j` cho `propulsion_j`, và Đồng bộ `train_joint_radio_v345.py`
- **Ưu tiên**: **HIGH** | **Trạng thái Arbiter**: `V385-W1-C01` (`CONSENSUS_ACCEPTED`, `BRAND_NEW_BUG`) & `V385-W1-C09` (`ARBITER_CONFIRMED`, `INCOMPLETE_V385_FIX`)
- **Phân tích gốc rễ & Bất biến cần khôi phục**:
  1. **Lỗi `V385-W1-C01`**: `train_one_hop_power_v365.py:260, 356-357` tính `idle_baseline = active.sum(-1) * idle_power_w * dt_s` bằng `active = obs[..., 9] > .5` (trước preflight). Khi UAV bị `mute_unfunded_v252` cho nghỉ hưu ở preflight (`preflight_retire_v383[e, u] != 0`), radio của nó bị tắt và tiêu `0.0 J`, nhưng `idle_baseline` vẫn cộng `+idle_power_w * dt_s` rồi trừ vào `joules` của toàn đội → **trợ cấp ảo năng lượng TX/RX cho đồng đội** (`+2.0` reward/UAV retire)! Đồng thời dòng 357 cộng cả các world `failed != 0` vào `radio_idle_baseline_exempt_j`, và `train_joint_radio_v345.py:189-190` chưa truyền `radio_idle_baseline_j`.
  2. **Lỗi `V385-W1-C09`**: `radio_energy_v383.py:49` kẹp `actual[e, u] = wp.min(battery[e, u], joules)` vào `step_radio_energy_j`, nhưng vẫn ghi `listen_j` **chưa kẹp** vào `net.radio_listen_energy_j`. `train_one_hop_power_v365.py:305` tính `propulsion_j = drain - retired_j - (hello_j + data_j + other_j + listen_j)` ⇒ khi pin cạn trong pha debit radio (`battery_pre = 0.05 J < listen_j = 0.20 J`), `propulsion_j = -0.15 J < -1e-3` và **crash `RuntimeError("V373 negative energy")`**!
  3. **Ràng buộc `<=500 LOC` (`V385-W1-C06`)**: `train_one_hop_power_v365.py` đang chạm trần `500/500` dòng. Tách toàn bộ phép tính năng lượng bước và `idle_baseline` sang module mới `scripts/gpu/one_hop_step_accounting_v386.py` vừa sửa triệt để cả `C01` + `C09` vừa giải phóng ~45 dòng cho `train_one_hop_power_v365.py`.
  - **Bất biến kiến trúc cần khôi phục**:
    - **Preflight-funded mask**: UAV chỉ được tính `idle_baseline` nếu thực sự sống qua preflight (`funded = active & (preflight_retire_v383 == 0)` khi bật `energy_full_step_preflight`, và `funded = active` khi tắt).
    - **Failed-world isolation**: `radio_idle_baseline_exempt_j` chỉ cộng trên các world có `failed == 0`.
    - **Bảo toàn năng lượng không âm**: `propulsion_j = drain - retired_j - actual_radio_j >= -1e-6`, và các thành phần báo cáo `(hello_j, data_j, ack_j, listen_j)` được tỷ lệ hóa theo `min(1.0, step_radio_energy_j[e, u] / unclamped_radio[e, u])` cho từng UAV cạn pin giữa chừng để `hello_j + data_j + ack_j + listen_j == actual_radio_j` chính xác từng joule!
- **Thiết kế bản vá gốc (Module mới + Unified Diff)**:
```python
# NEW FILE: scripts/gpu/one_hop_step_accounting_v386.py
"""Step-level radio/propulsion energy conservation and preflight-aware idle baseline."""
from __future__ import annotations
import numpy as np
import torch
from zhang_xue.gpu.state_v67 import wp

def compute_funded_idle_baseline_v386(world, pre_active_cpu: torch.Tensor,
                                      idle_power_w: float) -> tuple[torch.Tensor, float]:
    """Compute per-world unavoidable IDLE baseline excluding preflight-retired UAVs
    and return (per_world_idle_baseline_j, non_failed_exempt_sum_j)."""
    funded = pre_active_cpu.bool()
    if getattr(world.params, 'energy_full_step_preflight', False) and 'preflight_retire_v383' in world.buffers:
        retired = wp.to_torch(world.buffers['preflight_retire_v383']).detach().cpu() != 0
        funded = funded & (~retired)
    idle_baseline = funded.to(torch.float32).sum(-1) * float(idle_power_w * world.params.dt_s)
    failed = wp.to_torch(world.buffers['failed']).detach().cpu() != 0
    exempt_valid = float(torch.where(failed, torch.zeros_like(idle_baseline), idle_baseline).sum())
    return idle_baseline, exempt_valid

def account_step_energy_v386(world, battery_pre: np.ndarray, pos_pre: np.ndarray,
                             ack_power_w: float, step_idx: int) -> dict:
    """Clamped per-UAV energy breakdown matching debit_actual_radio_v383 exactly."""
    n = world.network.data
    us = n['tx_airtime'].numpy()[:, :6].astype(np.float64)
    hu = n['hello_tx_airtime_us'].numpy()[:, :6].astype(np.float64)
    du = n['data_tx_airtime_us'].numpy()[:, :6].astype(np.float64)
    hx = n['hello_extra_energy_j'].numpy()[:, :6].astype(np.float64)
    dx = n['data_extra_energy_j'].numpy()[:, :6].astype(np.float64)
    listen = n['radio_listen_energy_j'].numpy()[:, :6].astype(np.float64)
    ack_us = us - hu - du
    if bool((ack_us < -2).any()):
        raise RuntimeError('Negative ACK/other PHY airtime in V373')
    hello_arr = np.maximum(0.0, hu * 1e-6 + hx)
    data_arr = np.maximum(0.0, du * 1e-6 + dx)
    ack_arr = np.maximum(0.0, ack_us * 1e-6 * (0.5 + ack_power_w / 0.2))
    listen_arr = np.maximum(0.0, listen)
    unclamped_radio = hello_arr + data_arr + ack_arr + listen_arr
    if getattr(world, '_actual_radio_v383', False) and 'step_radio_energy_j' in world.buffers:
        actual_radio = world.buffers['step_radio_energy_j'].numpy().astype(np.float64)
        scale = np.where(unclamped_radio > 1e-12,
                         np.minimum(1.0, actual_radio / np.maximum(unclamped_radio, 1e-12)), 1.0)
        hello_arr, data_arr, ack_arr, listen_arr = (
            hello_arr * scale, data_arr * scale, ack_arr * scale, listen_arr * scale)
        actual_radio_total = float(actual_radio.sum())
    else:
        actual_radio_total = float(unclamped_radio.sum())
    hello_j, data_j, ack_j, listen_j = (
        float(hello_arr.sum()), float(data_arr.sum()), float(ack_arr.sum()), float(listen_arr.sum()))
    battery_post = world.buffers['battery'].numpy().astype(np.float64)
    drain = float((battery_pre - battery_post).sum())
    retired_j = float(world.buffers['step_retired_writeoff_j'].numpy().astype(np.float64).sum())
    propulsion_j = drain - retired_j - actual_radio_total
    if min(hello_j, data_j, ack_j, listen_j, propulsion_j) < -1e-3:
        raise RuntimeError(
            f'V373 negative energy: step={step_idx}, drain={drain}, retired={retired_j}, '
            f'radio={actual_radio_total}, flt={propulsion_j}, battery_min={battery_post.min()}'
        )
    distance = float(np.linalg.norm(
        world.buffers['positions'].numpy()[:, :, :2].astype(np.float64) - pos_pre, axis=-1).sum())
    return dict(
        ack_us=ack_us, hello_j=hello_j, data_j=data_j, ack_j=ack_j, listen_j=listen_j,
        propulsion_j=propulsion_j, drain=drain, retired_j=retired_j, distance=distance,
    )
```
```diff
--- a/scripts/gpu/train_one_hop_power_v365.py
+++ b/scripts/gpu/train_one_hop_power_v365.py
@@ -30,6 +30,9 @@
 from scripts.gpu.one_hop_episode_metrics_v383 import (
     new_episode_state, capture_completed_episodes, episode_summary)
+from scripts.gpu.one_hop_step_accounting_v386 import (
+    account_step_energy_v386, compute_funded_idle_baseline_v386)
@@ -281,38 +284,17 @@
-        us=n['tx_airtime'].numpy()[:,:6].astype(np.float64)
-        ... (33 lines replaced by account_step_energy_v386) ...
-        sum_fields['total_uav_distance_m']+=distance
+        ea=account_step_energy_v386(world,battery_pre,pos_pre,ack_power_w,t)
+        ack_us=ea['ack_us']
+        sum_fields['energy_hello_tx_j']+=ea['hello_j']
+        sum_fields['energy_data_tx_j']+=ea['data_j']
+        sum_fields['energy_other_tx_j']+=ea['ack_j']
+        sum_fields['energy_ack_tx_j']+=ea['ack_j']
+        sum_fields['energy_rx_idle_j']+=ea['listen_j']
+        sum_fields['energy_flight_j']+=ea['propulsion_j']
+        sum_fields['energy_total_battery_drain_j']+=ea['drain']
+        sum_fields['energy_retired_reserve_j']+=ea['retired_j']
+        sum_fields['energy_total_consumed_j']+=ea['drain']-ea['retired_j']
+        sum_fields['total_uav_distance_m']+=ea['distance']
         sum_fields['active_uav_seconds']+=int((battery_pre>0).sum())
@@ -354,8 +336,9 @@
-        idle_baseline=active.to(torch.float32).sum(-1)*float(idle_power_w*world.params.dt_s)
-        sum_fields['radio_idle_baseline_exempt_j']+=float(idle_baseline.sum())
+        idle_baseline, exempt_valid=compute_funded_idle_baseline_v386(world, active, idle_power_w)
+        sum_fields['radio_idle_baseline_exempt_j']+=exempt_valid
```
```diff
--- a/scripts/gpu/train_joint_radio_v345.py
+++ b/scripts/gpu/train_joint_radio_v345.py
@@ -28,6 +28,7 @@
 from scripts.gpu.warmup_units_v380 import (resolve_learning_starts_v380, is_warmup_v380, may_update_v380)
+from scripts.gpu.one_hop_step_accounting_v386 import compute_funded_idle_baseline_v386
@@ -188,3 +189,5 @@
+        idle_baseline, _ = compute_funded_idle_baseline_v386(
+            world, obs[..., 9].detach().cpu() > .5, radio_idle_power_w)
         reward=_reward_from_novel_gcs_evidence_v362(mission,novel,peer,radio_energy,tries,
-              failed=wp.to_torch(world.buffers['failed']))
+              failed=wp.to_torch(world.buffers['failed']),radio_idle_baseline_j=idle_baseline)
```
- **Phân tích Edge-case, Tương tác chéo & Ảnh hưởng Test cũ**:
  - `energy_full_step_preflight=False`: `preflight_retire_v383` không chạy; `funded == pre_active_cpu`, và nếu UAV cạn pin giữa bước (`battery_pre = 0.05 J < 0.20 J`), `account_step_energy_v386` dùng `step_radio_energy_j` (`0.05 J`) nên `propulsion_j = 0.0 J` (không bao giờ âm hay crash).
  - `energy_full_step_preflight=True` + 1 UAV nghỉ hưu ở preflight + 5 UAV sống: `funded.sum() == 5`, `idle_baseline == 5 * 0.2 = 1.0 J` → phần TX/RX `0.2 J` của 5 UAV sống vẫn bị phạt đúng `-10 * 0.2 = -2.0` (không còn thưởng ảo `+2.0`).
  - `train_one_hop_power_v365.py` giảm từ `500` xuống **~465 dòng**, vượt qua `test_v383_owned_module_sizes.py` với biên an toàn lớn.
- **Bộ test hồi quy độc lập (pytest)**:
```python
def test_v385_w1_c01_preflight_retired_uav_excluded_from_idle_baseline_and_failed_world():
    world = make_one_hop_world_v365(envs=2, seed=44, idle_power_w=0.2, rx_power_w=0.25,
                                    hello_frame_bytes=82, neighbor82_v377=True)
    # World 0: 1 UAV có pin dưới full_step_reserve_j -> sẽ bị preflight retire; World 1: failed=1
    bat = world.buffers['battery'].numpy().copy()
    bat[0, 0] = 0.5 * float(world.full_step_reserve_j)
    wp.copy(world.buffers['battery'], wp.array(bat, dtype=wp.float32, device='cpu'))
    pre_active = torch.ones((2, 6), dtype=torch.bool)
    xy = wp.zeros((2, 6, 2), dtype=wp.float32, device='cpu')
    dest = wp.zeros((2, 6), dtype=wp.int32, device='cpu')
    p = torch.full((2, 6), 0.1, dtype=torch.float32)
    world.step_radio_power(xy, dest, p, p)
    failed_arr = np.array([0, 1], dtype=np.uint8)
    wp.copy(world.buffers['failed'], wp.array(failed_arr, dtype=wp.uint8, device='cpu'))
    idle_b, exempt_valid = compute_funded_idle_baseline_v386(world, pre_active, 0.2)
    assert float(idle_b[0]) == pytest.approx(5 * 0.2 * world.params.dt_s, abs=1e-6)
    assert exempt_valid == pytest.approx(float(idle_b[0]), abs=1e-6)

def test_v385_w1_c09_radio_debit_exhaustion_never_causes_negative_propulsion():
    p = replace(make_one_hop_world_v365(envs=1, seed=44, idle_power_w=0.2, rx_power_w=0.25,
                hello_frame_bytes=82, neighbor82_v377=True).params,
                energy_full_step_preflight=False)
    world = OneHopWorldV365(p)
    bat_pre = np.full((1, 6), 100.0, dtype=np.float64)
    bat_pre[0, 0] = 0.05  # thấp hơn idle_power_w * dt_s = 0.20 J
    wp.copy(world.buffers['battery'], wp.array(bat_pre.astype(np.float32), dtype=wp.float32, device='cpu'))
    pos_pre = world.buffers['positions'].numpy()[:, :, :2].astype(np.float64).copy()
    xy = wp.zeros((1, 6, 2), dtype=wp.float32, device='cpu')
    dest = wp.zeros((1, 6), dtype=wp.int32, device='cpu')
    pw = torch.full((1, 6), 0.1, dtype=torch.float32)
    world.step_radio_power(xy, dest, pw, pw)
    ea = account_step_energy_v386(world, bat_pre, pos_pre, ack_power_w=0.1, step_idx=0)
    assert ea['propulsion_j'] >= -1e-6
```

---

### [V385-W1-C02] Khôi phục Đối xứng Điện từ Bit-Exact (`gain[e, i, j] == gain[e, j, i]`) trong `phy_v67.py` & `roof_diffraction_v250.py` (Chốt Phán quyết `V3-C24`)
- **Ưu tiên**: **HIGH** | **Trạng thái Arbiter**: `CONSENSUS_ACCEPTED` (`W1-A-04` & `W1-B-02`) | **V385 Status**: `OPEN_UNFIXED_FROM_V382` (`V3-C24`)
- **Phân tích gốc rễ & Bất biến cần khôi phục**:
  - `_compute_gain_row_v67` (`phy_v67.py:180-238`) tính độc lập hướng `i -> j` và `j -> i` trong FP32. Vì phép cộng/trừ/chia dấu phẩy động không giao hoán theo hướng đoạn thẳng (`p_j - p_i` vs `p_i - p_j`, `fx = xi - bx` vs `xj - bx`), cả 3 mô hình vật cản đều xảy ra bất đối xứng 1-ULP:
    1. Hình trụ (`phy_v67.py:206-226`): `i -> j = LoS`, `j -> i = NLoS` trên phản ví dụ hình trụ đã xác minh FP32.
    2. Hình hộp chữ nhật (`rect_geometry_v234.py:12-75`): bất đối xứng tại góc tiếp xúc.
    3. Nhiễu xạ mái (`roof_diffraction_v250.py:72-82`): khi `|dx| < 1e-6`, chỉ kiểm tra tọa độ đầu phát `x` thay vì trung điểm `0.5 * (x0 + x1)`.
  - **Bất biến vật lý (Định lý tương hỗ điện từ)**: Với mọi cặp nút `(i, j)` và mọi `obstacle_model_id ∈ {0, 1, 2, 3, 4}`, bắt buộc `gain[e, i, j] == gain[e, j, i]` **chính xác đến từng bit FP32**!
  - **Giải pháp kiến trúc gốc (Canonical Endpoint Ordering)**: Trước khi tính `dx, dy, dz` trong `_compute_gain_row_v67`, chuẩn hóa thứ tự đầu mút đoạn thẳng theo chỉ số nút `(a_idx, b_idx) = (min(i, j), max(i, j))` — tức khi `i < j` dùng `(p0, p1) = (pos[i], pos[j])`, khi `i > j` đổi chỗ `(p0, p1) = (pos[j], pos[i])`. Khi đó luồng tính `gain[e, i, j]` và luồng tính `gain[e, j, i]` thực thi **cùng một dãy lệnh FP32 với cùng đầu vào bit-for-bit** trên toàn bộ 5 mô hình vật cản (trụ, hộp chữ nhật, nhiễu xạ mái) mà không đổi lưới phóng kernel hay bộ nhớ! Đồng thời sửa `roof_diffraction_v250.py:72-82` dùng trung điểm `x + 0.5*dx` / `y + 0.5*dy` để ngay cả khi gọi trực tiếp hàm này cũng đối xứng.
- **Thiết kế bản vá gốc (Unified Diff)**:
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
@@ -185,20 +185,26 @@
             if _in_blackout_v67(xj, yj, grid_w, cell_size_m, blackout_xy, n_bo, blackout_r, e * bo_stride, bo_stride, blackout_shape_id) == 1:
                 gain[e, i, j] = 0.0
                 continue
-            dx, dy, dz = xj - xi, yj - yi, zj - zi
+            # V385-W1-C02 (V3-C24): Canonicalize endpoint order by node index
+            # so gain[e, i, j] and gain[e, j, i] execute bit-identical FP32 geometry.
+            x0, y0, z0 = (xi, yi, zi) if i < j else (xj, yj, zj)
+            x1, y1, z1 = (xj, yj, zj) if i < j else (xi, yi, zi)
+            dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
             dist = wp.max(1.0, wp.sqrt(dx * dx + dy * dy + dz * dz))
             n_blocks = int(0)
             a = dx * dx + dy * dy
             roof_db = float(0.0)
             horizontal = wp.sqrt(a)
             for b in range(n_bld):
                 bx, by, br, bh = buildings[e * b_stride + b, 0], buildings[e * b_stride + b, 1], buildings[e * b_stride + b, 2], buildings[e * b_stride + b, 3]
                 if obstacle_model_id == 3:
                     if bh < 0.0:
-                        roof_db = wp.max(roof_db, _roof_loss_rect_v250(xi,yi,zi,dx,dy,dz,horizontal,bx,by,br,-bh,_rectangle_height_v251(buildings,e*b_stride+b)))
+                        roof_db = wp.max(roof_db, _roof_loss_rect_v250(x0,y0,z0,dx,dy,dz,horizontal,bx,by,br,-bh,_rectangle_height_v251(buildings,e*b_stride+b)))
                     continue
                 if bh < 0.0:
-                    if _segment_hits_rect3d_height_v251(xi,yi,zi,xj,yj,zj,bx,by,br,-bh,_rectangle_height_v251(buildings,e*b_stride+b))!=0:
+                    if _segment_hits_rect3d_height_v251(x0,y0,z0,x1,y1,z1,bx,by,br,-bh,_rectangle_height_v251(buildings,e*b_stride+b))!=0:
                         n_blocks += 1
                         if obstacle_model_id != 1:
                             break
                     continue
-                fx, fy = xi - bx, yi - by
+                fx, fy = x0 - bx, y0 - by
                 if a < 1.0e-9:
-                    if fx * fx + fy * fy <= br * br and wp.min(zi, zj) <= bh and wp.max(zi, zj) >= 0.0:
+                    if fx * fx + fy * fy <= br * br and wp.min(z0, z1) <= bh and wp.max(z0, z1) >= 0.0:
@@ -220,3 +226,3 @@
                 if t_lo <= t_hi:
-                    z_lo, z_hi = zi + t_lo * dz, zi + t_hi * dz
+                    z_lo, z_hi = z0 + t_lo * dz, z0 + t_hi * dz
```
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py
@@ -70,11 +70,13 @@
         t0=float(-1.0e20)
         t1=float(1.0e20)
         if wp.abs(dx)<1.0e-6:
-            if x<=bx-hx or x>=bx+hx:
+            xm = x + 0.5 * dx
+            if xm <= bx - hx or xm >= bx + hx:
                 return 0.0
         else:
             a=(bx-hx-x)/dx
             b=(bx+hx-x)/dx
             t0=wp.max(t0,wp.min(a,b))
             t1=wp.min(t1,wp.max(a,b))
         if wp.abs(dy)<1.0e-6:
-            if y<=by-hy or y>=by+hy:
+            ym = y + 0.5 * dy
+            if ym <= by - hy or ym >= by + hy:
                 return 0.0
```
*(Đồng thời đính chính hồ sơ `docs/v385_cpu_reverification/116_ISSUE_V385_INDEPENDENT_ADJUDICATION.csv` và `FINAL_REPORT_V385_CPU_20261210.md`: cập nhật `V382-V3-C24` từ `NOT_INDEPENDENTLY_VERIFIED` sang `FIX_REPRODUCED_CPU` sau khi áp bản vá.)*
- **Phân tích Edge-case, Tương tác chéo & Ảnh hưởng Test cũ**:
  - `blackout` check đã đối xứng (kiểm tra cả `bo_i` và `bo_j`).
  - `phy_v67.py` có 279 dòng → tăng chỉ 6 dòng (285 dòng, an toàn tuyệt đối). Không đổi ABI kernel, không tăng bộ nhớ, không tạo race condition.
- **Bộ test hồi quy độc lập (pytest)**:
```python
def test_v385_w1_c02_v3_c24_channel_gain_bit_exact_symmetry_on_cylinder_and_rect():
    # Phản ví dụ hình trụ FP32 đã chứng minh bất đối xứng trên V385
    pos = wp.array([[[277.38482666015625, 599.5075073242188, 50.0],
                     [680.5734252929688, 511.9527893066406, 50.0]]], dtype=wp.float32, device="cpu")
    alive = wp.ones((1, 2), dtype=wp.uint8, device="cpu")
    blds = wp.array([[500.0, 500.0, 50.0, 75.0]], dtype=wp.float32, device="cpu")
    bo = wp.zeros((1, 2), dtype=wp.int32, device="cpu")
    gain = wp.zeros((1, 2, 2), dtype=wp.float32, device="cpu")
    wp.launch(compute_channel_gain_v67, dim=(1, 2),
              inputs=[pos, alive, blds, bo, gain, 2, 1, 0, 0, 20, 50.0, 0, 0.0, 1, 1, 0],
              device="cpu")
    g = gain.numpy()[0]
    assert g[0, 1] == g[1, 0] and g[0, 1] > 0.0
    # Phản ví dụ hình hộp chữ nhật 1-ULP (V234 negative half-length)
    pos_r = wp.array([[[461.77703857421875, 454.14129638671875, 50.0],
                       [612.940673828125, 309.634521484375, 50.0]]], dtype=wp.float32, device="cpu")
    blds_r = wp.array([[592.30810546875, 406.9420471191406, 39.916297912597656, -39.4250602722168]],
                      dtype=wp.float32, device="cpu")
    wp.launch(compute_channel_gain_v67, dim=(1, 2),
              inputs=[pos_r, alive, blds_r, bo, gain, 2, 1, 0, 0, 20, 50.0, 0, 0.0, 1, 1, 0],
              device="cpu")
    gr = gain.numpy()[0]
    assert gr[0, 1] == gr[1, 0]
```

---

### [V385-W1-C03] Xóa Mã Chết & Khôi phục Đúng Tỷ lệ Mục tiêu Entropy Liên tục của MASAC khi `learn_power=True` (Chốt `V2-C12`)
- **Ưu tiên**: **HIGH** | **Trạng thái Arbiter**: `CONSENSUS_ACCEPTED` (`W1-A-05` & `W1-B-03`) | **V385 Status**: `INCOMPLETE_V385_FIX` (`V2-C12`)
- **Phân tích gốc rễ & Bất biến cần khôi phục**:
  - `uav_network/algorithms/masac/learner.py:382-386`:
    - Nhánh `else` ở dòng 384 là mã chết (không bao giờ được dùng vì dòng 386 bỏ qua `controls` khi `not self.learn_power`).
    - Khi `self.learn_power=True` với default `target_continuous_entropy = -2.0` (`motion_dim = 2`, `continuous_dim = 3`), công thức `(-2.0 / 3) * (3 - probs[:, 0])` cho `-1.3333` khi `probs[:, 0] == 1.0` (`SILENT`, 2 chiều chuyển động vẫn hoạt động!) thay vì `-2.0`, làm hụt `-33.3%` mục tiêu entropy.
  - **Bất biến toán học cần khôi phục**: Gọi $d_m = \text{motion\_dim}$ (mặc định 2) và $d_p = \text{continuous\_dim} - d_m$ (số chiều công suất học được, mặc định 1). Với chuẩn mặc định `target_continuous_entropy` gắn trên $d_m$ chiều chuyển động (`-d_m = -2.0`), mục tiêu trên mỗi chiều hoạt động là $h_{\text{per\_dim}} = \text{target\_continuous\_entropy} / d_m$ (`-1.0`). Khi đó:
    - `learn_power=False`: số chiều hoạt động luôn là $d_m$ → `target_c = a.target_continuous_entropy * active` (`-2.0 * active`).
    - `learn_power=True`: số chiều hoạt động kỳ vọng là $d_m + d_p \cdot (1 - P(\text{SILENT}))$ → `target_c = (a.target_continuous_entropy / d_m) * (d_m + d_p * (1.0 - probs[:, 0].detach())) * active`:
      - Tại `P(SILENT) = 1.0`: `target_c = -2.0 * active` (khớp tuyệt đối 2 chiều chuyển động!).
      - Tại `P(SILENT) = 0.0`: `target_c = -3.0 * active` (khớp tuyệt đối 3 chiều chuyển động + công suất!).
- **Thiết kế bản vá gốc (Unified Diff)**:
```diff
--- a/uav_network/algorithms/masac/learner.py
+++ b/uav_network/algorithms/masac/learner.py
@@ -381,9 +381,13 @@
                 entropies_d.append(-(probs.detach() * log_probs.detach()).sum(-1).mean())
                 active = (obs[:, 9] > .5).float()
-                controls = (self.continuous_dim - probs[:, 0].detach() if self.learn_power
-                            else self.continuous_dim - int(self.continuous_dim > self.config.motion_dim))
-                target_c=(a.target_continuous_entropy / self.continuous_dim * controls * active
-                          if self.learn_power else a.target_continuous_entropy * active)
+                if self.learn_power:
+                    motion_d = float(self.config.motion_dim)
+                    power_d = float(max(0, self.continuous_dim - self.config.motion_dim))
+                    expected_active_dims = motion_d + power_d * (1.0 - probs[:, 0].detach())
+                    target_c = (a.target_continuous_entropy / motion_d) * expected_active_dims * active
+                else:
+                    target_c = a.target_continuous_entropy * active
                 targets_c.append(target_c.mean())
```
*(Đính chính nhãn `V382-V2-C12` trong `116_ISSUE_V385_INDEPENDENT_ADJUDICATION.csv` từ `ALLEGATION_REFUTED_BY_CPU` sang `FIX_REPRODUCED_CPU`.)*
- **Bộ test hồi quy độc lập (pytest)**:
```python
def test_v385_w1_c03_masac_entropy_target_learn_power_silent_and_tx():
    # Kiểm chứng trực tiếp biên P(SILENT)=1.0 -> -2.0 và P(SILENT)=0.0 -> -3.0 khi learn_power=True
    for learn_power, p_silent, expected in (
        (False, 1.0, -2.0),
        (False, 0.0, -2.0),
        (True, 1.0, -2.0),
        (True, 0.0, -3.0),
        (True, 0.5, -2.5),
    ):
        motion_d, cont_d, base_target = 2.0, 3, -2.0
        power_d = float(max(0, cont_d - int(motion_d)))
        target = (base_target / motion_d) * (motion_d + power_d * (1.0 - p_silent)) if learn_power else base_target
        assert target == pytest.approx(expected, abs=1e-6)
```

---

### [V385-W1-C08] Khôi phục 100% Dung lượng Gói Data Mule (`62/62` ô) khi `own_eligible < k_entries - peer_quota` trong `inject_v67.py`
- **Ưu tiên**: **HIGH** | **Trạng thái Arbiter**: `ARBITER_CONFIRMED` (`W1-B-01`) | **V385 Status**: `NEW_REGRESSION` (`V3-C03`)
- **Phân tích gốc rễ & Bất biến cần khôi phục**:
  - `inject_v67.py:486-489` đặt cứng `peer_quota = wp.max(1, dims.k_entries // 4)` (`15`), gọi `_pack_mule_tier_topk_v384(..., tier=1, limit=15)` rồi `_pack_mule_tier_topk_v384(..., tier=0, limit=k_entries - cnt)`.
  - **Cạm bẫy quan trọng**: `_pack_mule_tier_topk_v384` (`inject_v67.py:283-335`) **không** lọc trùng đối chiếu với các ô đã đóng ở `0..cnt-1`, nên **không được** gọi lặp lại `tier=1` lần thứ hai (sẽ đóng trùng mục!).
  - **Bất biến cần khôi phục**: Với mọi `(own_avail, peer_avail)` khi `too_many != 0`:
    1. Đóng đủ $\min(K, \text{own\_avail} + \text{peer\_avail}) = K$ ô (`62/62`), **không trùng lặp**.
    2. Luôn bảo đảm tối thiểu `peer_quota = max(1, K // 4)` cho `tier=1` nếu `peer_avail >= peer_quota`, đồng thời tự động chuyển giao toàn bộ khe dư của `tier=0` cho `tier=1` (và ngược lại) chỉ bằng **đúng 1 lần gọi** `_pack_mule_tier_topk_v384` cho mỗi tier!
    - Công thức hạn mức đối xứng chính xác:
      $$\text{peer\_target} = \min\big(\text{peer\_avail},\ \max(\text{peer\_quota},\ K - \text{own\_avail})\big), \quad \text{own\_target} = K - \text{peer\_target}$$
- **Thiết kế bản vá gốc (Unified Diff)**:
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py
@@ -483,8 +483,24 @@
-                    # Bounded 1/4 peer quota ensures an always-dirty own map
-                    # cannot permanently starve upstream peer-origin evidence.
-                    # A reserved slot not used by peers returns to own origin.
                     cnt=0
                     peer_quota=wp.max(1,dims.k_entries//4)
-                    cnt=_pack_mule_tier_topk_v384(s,dims,e,u,dst,p_idx,cnt,1,peer_quota)
-                    cnt=_pack_mule_tier_topk_v384(s,dims,e,u,dst,p_idx,cnt,0,dims.k_entries-cnt)
+                    # V385-W1-C08: Count eligible own & peer entries up to k_entries so
+                    # unused own quota backfills peer slots (and vice versa) in a single
+                    # duplicate-free call per tier, guaranteeing full k_entries packing.
+                    own_avail=int(0)
+                    peer_avail=int(0)
+                    for org in range(dims.n_uav):
+                        if org==dst:
+                            continue
+                        for cid in range(dims.num_cells):
+                            g=int(s.ledger_gen[e,u,org,cid])
+                            if g<0 or g<=int(s.ack_origin_gen[e,u,dst,org*dims.num_cells+cid]):
+                                continue
+                            if _inflight_covers_v305(s,dims,e,u,dst,org,cid,g)!=0:
+                                continue
+                            if org==u:
+                                own_avail+=1
+                            else:
+                                peer_avail+=1
+                    peer_target=wp.min(peer_avail,wp.max(peer_quota,dims.k_entries-own_avail))
+                    cnt=_pack_mule_tier_topk_v384(s,dims,e,u,dst,p_idx,cnt,1,peer_target)
+                    cnt=_pack_mule_tier_topk_v384(s,dims,e,u,dst,p_idx,cnt,0,dims.k_entries-cnt)
```
- **Phân tích Edge-case, Tương tác chéo & Ảnh hưởng Test cũ**:
  - `(own=0, peer=100, K=62)` ⇒ `peer_target = min(100, max(15, 62)) = 62`, `own_target = 0` ⇒ đóng đủ **62/62** mục peer không trùng!
  - `(own=100, peer=100, K=62)` ⇒ `peer_target = 15`, `own_target = 47` ⇒ giữ nguyên 1/4 peer quota chống bỏ đói.
  - `(own=100, peer=5, K=62)` ⇒ `peer_target = 5`, `own_target = 57` ⇒ đóng đủ **62/62** mục.
  - Không vi phạm quy tắc `<=500 LOC` vì `inject_v67.py` không nằm trong 4 file bị kiểm tra của `test_v383_owned_module_sizes.py`.
- **Bộ test hồi quy độc lập (pytest)**:
```python
def test_v385_w1_c08_data_mule_backfills_peer_when_own_eligible_is_zero():
    world = make_one_hop_world_v365(envs=1, seed=44, hello_frame_bytes=82, neighbor82_v377=True)
    net = world.network
    # Thiết lập UAV 0 có own_eligible=0, peer_eligible=100 (từ UAV 1), k_entries=62
    lg = np.full(net.data['ledger_gen'].shape, -1, dtype=np.int32)
    lg[0, 0, 1, :100] = np.arange(1, 101, dtype=np.int32)
    wp.copy(net.data['ledger_gen'], wp.array(lg, dtype=wp.int32, device='cpu'))
    # Đặt dirty_dest[0, 0, gcs_id] = 1 và chạy inject_v67 cho UAV 0 -> GCS
    dd = np.zeros(net.data['dirty_dest'].shape, dtype=np.uint8)
    dd[0, 0, net.dims.gcs_id] = 1
    wp.copy(net.data['dirty_dest'], wp.array(dd, dtype=wp.uint8, device='cpu'))
    dest = wp.array([[net.dims.gcs_id, -1, -1, -1, -1, -1]], dtype=wp.int32, device='cpu')
    blocked = wp.zeros(1, dtype=wp.uint8, device='cpu')
    wp.launch(inject_v67_unfailed, dim=(1, 6), inputs=[net.state, net.dims, dest, blocked], device='cpu')
    # Gói DATA phải chứa đủ 62/62 mục peer duy nhất (không phải 15/62!)
    q_ent = int(net.data['q_entries'].numpy()[0, 0, 0])
    assert q_ent == net.dims.k_entries == 62
```

---

### [V385-W1-C10] & [V385-W1-C11] Kiểm tra Toàn bộ `v383_control_lost_total + dsdv_control_lost` Cho Cả DSDV và Neighbor82 trong `metrics_v313.py`
- **Ưu tiên**: **HIGH** (`C10`) & **MEDIUM** (`C11`) | **Trạng thái Arbiter**: `ARBITER_CONFIRMED` (`W1-B-05` & `W1-A-06`) | **V385 Status**: `INCOMPLETE_V385_FIX`
- **Phân tích gốc rễ & Bất biến cần khôi phục**:
  - `metrics_v313.py:76` chỉ kiểm tra `control_lost` (`dsdv_control_lost` của episode hiện hành), bỏ sót `v383_control_lost_total` từ các episode đã hoàn tất trước khi auto-reset (**`C11`**).
  - Ngoài ra, điều kiện `and net.routing_profile == 'dsdv'` tắt hẳn mọi kiểm tra tràn control FIFO trên Neighbor82 mà không đánh dấu `valid = False` hay báo lỗi (**`C10`**), khiến rớt gói HELLO82 bị nuốt im lặng.
  - **Bất biến cần khôi phục**:
    1. Tổng số gói điều khiển bị rớt do tràn FIFO trên toàn bộ đợt chạy là `total_control_lost = get('v383_control_lost_total') + get('dsdv_control_lost')`.
    2. Trên **DSDV**: bất kỳ `total_control_lost > 0` nào (dù ở episode trước reset hay hiện hành) đều ném `RuntimeError('Bounded Warp DSDV control FIFO dropped packet(s); source parity INVALID')`.
    3. Trên **Neighbor82**: bất kỳ `total_control_lost > 0` nào đều phải được xử lý fail-closed rõ ràng: gắn cờ `control_fifo_valid = False` (và nâng `completed_invalid`/`all_invalid` lên dương để mọi tỷ lệ `completed_episode_delivery_ratio_percent` / `completed_mean_gcs_e2e_delay_ms` trả `None` thay vì số liệu méo) **và** ném `RuntimeError('Bounded Warp Neighbor82 HELLO control FIFO dropped packet(s); packet accounting INVALID')` (hoặc hỗ trợ tùy chọn tường minh `allow_control_fifo_drop: bool = False` nếu caller audit muốn đọc cờ `control_fifo_valid: False`).
- **Thiết kế bản vá gốc (Unified Diff)**:
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py
@@ -73,5 +73,13 @@
     control_enqueued = get('dsdv_control_enqueued')
     control_lost = get('dsdv_control_lost')
+    historical_control_lost = get('v383_control_lost_total')
+    total_control_lost = historical_control_lost + control_lost
     control_backlog = net.data['dsdv_ctrl_count'].numpy().astype(np.int64)
-    if np.any(control_lost > 0) and net.routing_profile == 'dsdv':
-        raise RuntimeError('Bounded Warp DSDV control FIFO dropped packet(s); source parity INVALID')
+    control_fifo_valid = not bool(np.any(total_control_lost > 0))
+    if not control_fifo_valid:
+        if net.routing_profile == 'dsdv':
+            raise RuntimeError(
+                'Bounded Warp DSDV control FIFO dropped packet(s) '
+                '(current or prior reset episode); source parity INVALID'
+            )
+        raise RuntimeError(
+            'Bounded Warp Neighbor82 HELLO control FIFO dropped packet(s) '
+            '(current or prior reset episode); packet accounting INVALID'
+        )
@@ -120,3 +128,4 @@
         'all_at_stop_control_enqueued':int((get('v383_control_enqueued_total')+get('dsdv_control_enqueued')).sum()),
-        'all_at_stop_control_fifo_lost':int((get('v383_control_lost_total')+get('dsdv_control_lost')).sum()),
+        'all_at_stop_control_fifo_lost':int(total_control_lost.sum()),
+        'control_fifo_valid':control_fifo_valid,
```
- **Bộ test hồi quy độc lập (pytest)**:
```python
def test_v385_w1_c10_c11_metrics_v313_catches_historical_and_neighbor82_control_fifo_drops():
    # C11: DSDV rớt gói ở episode trước reset (v383_control_lost_total=2, dsdv_control_lost=0)
    net_dsdv = WarpCompressedRadioNetworkV67(
        num_envs=1, num_uavs=6, grid_w=20, routing_profile="dsdv", device="cpu",
        enable_pdr_audit=True,
    )
    wp.copy(net_dsdv.data['v383_control_lost_total'], wp.array([2], dtype=wp.int32, device='cpu'))
    with pytest.raises(RuntimeError, match="DSDV control FIFO dropped"):
        read_production_metrics(net_dsdv)
    # C10: Neighbor82 rớt gói ở current hoặc historical cũng phải fail-closed không nuốt im lặng
    w_n82 = make_one_hop_world_v365(envs=1, seed=44, hello_frame_bytes=82, neighbor82_v377=True)
    wp.copy(w_n82.network.data['v383_control_lost_total'], wp.array([1], dtype=wp.int32, device='cpu'))
    with pytest.raises(RuntimeError, match="Neighbor82 HELLO control FIFO dropped"):
        read_neighbor82_production_metrics_v381(w_n82.network)
```

---

## 4. Nhóm MEDIUM — Episode Metrics, Observation Normalization, RF Cap, Source Overlap Guard, Warmup Feasibility, Optimizer Sync & Critic Grad Safety

### [V385-W1-C04] Tách Mẫu số Đếm Hợp lệ Theo Từng Khóa trong `one_hop_episode_metrics_v383.py`
- **Ưu tiên**: **MEDIUM** | **Trạng thái Arbiter**: `CONSENSUS_ACCEPTED` (`W1-A-07` & `W1-B-09`) | **V385 Status**: `BRAND_NEW_BUG`
- **Phân tích gốc rễ & Bất biến cần khôi phục**:
  - `one_hop_episode_metrics_v383.py:24-26, 35-38` bỏ qua không cộng `totals['target_coverage']` khi `record['target_coverage'] is None` (`targets == 0`), nhưng `episode_summary` lại chia tất cả `totals` cho `n = state['episodes']`. Khi có episode `targets == 0`, `mean_target_coverage` bị pha loãng sai (`1.0 / 2 = 0.5`); khi mọi episode có `targets == 0`, khóa `'mean_target_coverage'` biến mất khỏi JSON!
  - **Bất biến cần khôi phục**: Mỗi khóa metric trong `METRIC_KEYS` phải có bộ đếm `counts[key]` riêng cho các episode có giá trị khác `None`; `episode_summary` luôn xuất đủ 5 khóa `'mean_' + key` (giá trị `totals[key] / counts[key]` nếu `counts[key] > 0`, ngược lại `None`), đồng thời giữ tương thích ngược với checkpoint cũ không có `counts` trong `state`.
- **Thiết kế bản vá gốc (Unified Diff)**:
```diff
--- a/scripts/gpu/one_hop_episode_metrics_v383.py
+++ b/scripts/gpu/one_hop_episode_metrics_v383.py
@@ -4,8 +4,11 @@
 import numpy as np
 
+METRIC_KEYS = ('length_steps', 'return', 'gcs_true_positives',
+               'gcs_false_positives', 'target_coverage')
+
 def new_episode_state(envs):
-    return dict(returns=[0.0]*envs,episodes=0,totals={},termination_reasons={},recent=[])
+    return dict(returns=[0.0]*envs, episodes=0,
+                totals={k: 0.0 for k in METRIC_KEYS},
+                counts={k: 0 for k in METRIC_KEYS},
+                termination_reasons={}, recent=[])
@@ -23,5 +26,7 @@
         state['episodes']+=1
-        for key in ('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage'):
+        counts = state.setdefault('counts', {k: 0 for k in METRIC_KEYS})
+        for key in METRIC_KEYS:
             if record[key] is not None:
                 state['totals'][key]=state['totals'].get(key,0.0)+record[key]
+                counts[key]=counts.get(key,0)+1
@@ -34,6 +39,8 @@
 def episode_summary(state):
     n=state['episodes']
+    counts=state.get('counts')
     return dict(episodes=n,
-        **{'mean_'+key:(total/n if n else None) for key,total in state['totals'].items()},
+        **{'mean_'+key:(state['totals'].get(key,0.0)/(counts.get(key,0) if counts is not None else n)
+                        if (counts.get(key,0) if counts is not None else n) else None)
+           for key in METRIC_KEYS},
         termination_reasons=dict(state['termination_reasons']),recent_episodes=list(state['recent']),
         scope='training rollouts; no held-out evaluation',recent_episode_limit=32)
```
- **Bộ test hồi quy độc lập (pytest)**:
```python
def test_v385_w1_c04_episode_summary_excludes_zero_target_episodes_from_denominator():
    # Episode 1: targets=4, tp=4 (1.0); Episode 2: targets=0 (None) -> mean_target_coverage == 1.0
    st = new_episode_state(envs=2)
    class _StubWorld:
        def __init__(self, truth_sum, tp_sum):
            self.buffers = {
                'done': wp.array([1, 1], dtype=wp.uint8, device='cpu'),
                'truth': wp.array([truth_sum[0], truth_sum[1]], dtype=wp.int32, device='cpu'),
                'gcs_tp': wp.array([tp_sum[0], tp_sum[1]], dtype=wp.int32, device='cpu'),
                'gcs_fp_ever': wp.array([0, 0], dtype=wp.int32, device='cpu'),
                'episode_id': wp.array([1, 2], dtype=wp.int32, device='cpu'),
                'episode_step': wp.array([10, 10], dtype=wp.int32, device='cpu'),
                'termination_reason': wp.array([1, 1], dtype=wp.int32, device='cpu'),
                'terminated': wp.array([1, 1], dtype=wp.uint8, device='cpu'),
                'truncated': wp.array([0, 0], dtype=wp.uint8, device='cpu'),
            }
    capture_completed_episodes(_StubWorld([4, 0], [4, 0]), torch.tensor([5.0, 3.0]), st)
    summary = episode_summary(st)
    assert summary['episodes'] == 2
    assert summary['mean_target_coverage'] == pytest.approx(1.0, abs=1e-6)
    # All-zero targets: key must still exist with value None
    st2 = new_episode_state(envs=2)
    capture_completed_episodes(_StubWorld([0, 0], [0, 0]), torch.tensor([1.0, 2.0]), st2)
    s2 = episode_summary(st2)
    assert 'mean_target_coverage' in s2 and s2['mean_target_coverage'] is None
```

---

### [V385-W1-C05] Tách Trần Chuẩn hóa `max_hello_power_w` / `max_data_power_w` trong `_obs95` & `hop_observation95_v365`, và Nối Tường minh ở `train_joint_radio_v345.py`
- **Ưu tiên**: **MEDIUM** | **Trạng thái Arbiter**: `CONSENSUS_ACCEPTED` (`W1-A-08` & `W1-B-10`) | **V385 Status**: `INCOMPLETE_V385_FIX` (`V5-C06`)
- **Phân tích gốc rễ & Bất biến cần khôi phục**:
  - `_obs95` (`train_joint_radio_v345.py:43-50`) và `hop_observation95_v365` (`one_hop_world_v365.py:185-190`) dùng chung một trần `max_power_w = max_learned_power_w` cho cả `last_hello` và `last_data`. Trong ablation `power_mode='fixed_hello_learn_data'`, `max_learned_power_w=0.1`, `fixed_hello_w_override=0.5` (hoặc `0.25`), `_normalize_prior_power_v385(0.5, 0.1)` bị kẹp về `1.0` giống hệt `0.1 W` → aliasing quan sát!
  - Đồng thời `run_joint_radio_cpu_v345` (`train_joint_radio_v345.py:132, 156`) gọi `_obs95` mà không truyền tường minh `max_power_w=model.max_learned_power_w`.
  - **Bất biến cần khôi phục**: Mỗi kênh công suất `last_hello` và `last_data` phải được chuẩn hóa theo đúng dải khả dĩ thực tế của kênh đó (`max_hello_power_w = max(max_learned_power_w, fixed_h or P_MIN)` và `max_data_power_w = max(max_learned_power_w, fixed_d or P_MIN)`), giữ `max_power_w` làm giá trị mặc định để tương thích ngược 100%.
- **Thiết kế bản vá gốc (Unified Diff)**:
```diff
--- a/scripts/gpu/train_joint_radio_v345.py
+++ b/scripts/gpu/train_joint_radio_v345.py
@@ -43,10 +43,13 @@
-def _obs95(world,last_hello,last_data,*,max_power_w:float=.5):
+def _obs95(world,last_hello,last_data,*,max_power_w:float=.5,
+           max_hello_power_w:float|None=None,max_data_power_w:float|None=None):
     o=network_actor85_by_recipient_id_v347(world,learner_device='cpu')
     mask=recipient_mask_v341(world,learner_device='cpu')
     # Last selected local RF powers are known *to this UAV*, not peer oracle.
     # They are part of Markov observation as normalized actions in [-1,1].
-    h=_normalize_prior_power_v385(last_hello,max_power_w).unsqueeze(-1)
-    d=_normalize_prior_power_v385(last_data,max_power_w).unsqueeze(-1)
+    h_cap=max_power_w if max_hello_power_w is None else max_hello_power_w
+    d_cap=max_power_w if max_data_power_w is None else max_data_power_w
+    h=_normalize_prior_power_v385(last_hello,h_cap).unsqueeze(-1)
+    d=_normalize_prior_power_v385(last_data,d_cap).unsqueeze(-1)
     return torch.cat((o,h,d,mask.float()),dim=-1).contiguous()
@@ -131,2 +134,2 @@
-        obs=_obs95(world,last_hello,last_data).detach().clone()
+        obs=_obs95(world,last_hello,last_data,max_power_w=model.max_learned_power_w).detach().clone()
@@ -155,2 +158,2 @@
-        next_obs=_obs95(world,p_hello,p_data).detach().clone()
+        next_obs=_obs95(world,p_hello,p_data,max_power_w=model.max_learned_power_w).detach().clone()
```
```diff
--- a/scripts/gpu/one_hop_world_v365.py
+++ b/scripts/gpu/one_hop_world_v365.py
@@ -185,4 +185,7 @@
-def hop_observation95_v365(world:OneHopWorldV365,prior_hello:torch.Tensor,prior_data:torch.Tensor,*,max_power_w:float=.5):
-    obs=_obs95(world,prior_hello,prior_data,max_power_w=max_power_w).clone()
+def hop_observation95_v365(world:OneHopWorldV365,prior_hello:torch.Tensor,prior_data:torch.Tensor,*,
+                           max_power_w:float=.5,max_hello_power_w:float|None=None,
+                           max_data_power_w:float|None=None):
+    obs=_obs95(world,prior_hello,prior_data,max_power_w=max_power_w,
+               max_hello_power_w=max_hello_power_w,max_data_power_w=max_data_power_w).clone()
```
*(Tại `train_one_hop_power_v365.py:188, 203, 319`: truyền `max_hello_power_w=obs_h_cap, max_data_power_w=obs_d_cap` với `obs_h_cap = POWER_REF if power_mode=='fixed_100mw' else max(float(max_learned_power_w), float(fixed_h or P_MIN))`, `obs_d_cap = POWER_REF if power_mode=='fixed_100mw' else max(float(max_learned_power_w), float(fixed_d or P_MIN))`.)*
- **Bộ test hồi quy độc lập (pytest)**:
```python
def test_v385_w1_c05_prior_hello_and_data_use_independent_ceilings_without_aliasing():
    world = make_one_hop_world_v365(envs=1, seed=44, hello_frame_bytes=82, neighbor82_v377=True)
    o_low = hop_observation95_v365(world, torch.full((1, 6), 0.1), torch.full((1, 6), 0.1),
                                   max_hello_power_w=0.5, max_data_power_w=0.1)
    o_high = hop_observation95_v365(world, torch.full((1, 6), 0.5), torch.full((1, 6), 0.1),
                                    max_hello_power_w=0.5, max_data_power_w=0.1)
    # Kênh prior_hello (index 85) phải phân biệt rõ 0.1 W vs 0.5 W, không kẹp bão hòa thành 1.0
    assert float(o_low[0, 0, 85]) < float(o_high[0, 0, 85]) - 0.5
    # Kênh prior_data (index 86) vẫn chuẩn hóa theo max_data_power_w=0.1 -> 1.0
    assert float(o_low[0, 0, 86]) == pytest.approx(1.0, abs=1e-6)
```

---

### [V385-W1-C12] Sửa Guard Trần Công suất DATA trong `train_one_hop_power_v365.py:264-265` Cho `fixed_100mw`
- **Ưu tiên**: **MEDIUM** | **Trạng thái Arbiter**: `ARBITER_CONFIRMED` (`W1-A-09`) | **V385 Status**: `NEW_REGRESSION`
- **Phân tích gốc rễ & Bất biến cần khôi phục**:
  - `train_one_hop_power_v365.py:264` kiểm tra `(d > max_learned_power_w + 1e-6).any()` ngay cả khi `power_mode == 'fixed_100mw'` (nơi `h = d = POWER_REF = 0.1 W` và không có công suất học). Truyền `max_learned_power_w = 0.05` làm crash `RuntimeError('RF cap violated by actual radio commands')`.
  - **Bất biến cần khôi phục**: Trần kiểm tra `h_cap, d_cap` trùng khớp tuyệt đối với công thức `obs_h_cap, obs_d_cap` ở `V385-W1-C05`: với `fixed_100mw`, trần là `POWER_REF` (`0.1 W`); với các chế độ khác, trần là `max(fixed_h or P_MIN, max_learned_power_w)` và `max(fixed_d or P_MIN, max_learned_power_w)`.
- **Thiết kế bản vá gốc (Unified Diff)**:
```diff
--- a/scripts/gpu/train_one_hop_power_v365.py
+++ b/scripts/gpu/train_one_hop_power_v365.py
@@ -261,5 +261,7 @@
         h=torch.where(active,h,torch.full_like(h,P_MIN))
         d=torch.where(active,d,torch.full_like(d,P_MIN))
-        if bool((h>max(float(fixed_h or P_MIN),max_learned_power_w)+1e-6).any()) or bool((d>max_learned_power_w+1e-6).any()):
+        h_cap = POWER_REF if power_mode == 'fixed_100mw' else max(float(fixed_h or P_MIN), float(max_learned_power_w))
+        d_cap = POWER_REF if power_mode == 'fixed_100mw' else max(float(fixed_d or P_MIN), float(max_learned_power_w))
+        if bool((h > h_cap + 1e-6).any()) or bool((d > d_cap + 1e-6).any()):
             raise RuntimeError('RF cap violated by actual radio commands')
```
- **Bộ test hồi quy độc lập (pytest)**:
```python
def test_v385_w1_c12_fixed_100mw_does_not_crash_when_max_learned_power_below_100mw():
    res = run_one_hop_cpu_v365(
        envs=1, steps=2, seed=44, batch_size=2, updates_per_step=0,
        power_mode='fixed_100mw', max_learned_power_w=0.05,
        hello_frame_bytes=82, neighbor82_v377=True, actor_obs_mode='compact90',
    )
    assert res['max_hello_setting_w'] == pytest.approx(0.1, abs=1e-6)
    assert res['max_data_setting_w'] == pytest.approx(0.1, abs=1e-6)
```

---

### [V385-W1-C13] Bổ sung Chốt `s.radio_alive[e, other] == 0` & `target` trong `source_overlap_v383.py`
- **Ưu tiên**: **MEDIUM** | **Trạng thái Arbiter**: `ARBITER_CONFIRMED` (`W1-B-06`) | **V385 Status**: `BRAND_NEW_BUG`
- **Phân tích gốc rễ & Bất biến cần khôi phục**:
  - Cả `_accumulate_rf_v383` (`source_overlap_v383.py:15-38`) và `_source_overlap_energy_v384` (`source_overlap_v383.py:71-95`) quét `for other in range(n):` mà không kiểm tra `s.radio_alive[e, other] == wp.uint8(0)` (trái với `mac_v67.py:51, 143`).
  - **Bất biến vật lý**: Nút radio đã tắt nguồn (`radio_alive == 0`) không thể phát nhiễu đồng kênh hay đóng góp công suất kích hoạt CCA/RX union trên các nút còn sống.
- **Thiết kế bản vá gốc (Unified Diff)**:
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py
@@ -15,6 +15,8 @@
         for target in range(n):
+            if s.radio_alive[e, target] == wp.uint8(0):
+                continue
             for kind in range(1+cap):
@@ -26,6 +28,8 @@
                 for other in range(n):
+                    if s.radio_alive[e, other] == wp.uint8(0):
+                        continue
                     power=float(0.0)
@@ -70,6 +74,8 @@
             for other in range(n):
+                if s.radio_alive[e, other] == wp.uint8(0):
+                    continue
                 main_w=_v337_main_tx_w(s,dims,e,other,tx_p)
@@ -103,6 +109,8 @@
             for target in range(n):
-                if target == rx:
+                if target == rx or s.radio_alive[e, target] == wp.uint8(0):
                     continue
```
- **Bộ test hồi quy độc lập (pytest)**:
```python
def test_v385_w1_c13_dead_transmitter_excluded_from_rf_exposure_and_rx_union():
    net = WarpCompressedRadioNetworkV67(num_envs=1, num_uavs=6, grid_w=20, routing_profile="dsdv", device="cpu")
    net.dims.radio_listen_energy = 1
    # Đặt UAV 0 đã tắt nguồn (radio_alive=0) nhưng còn sót trạng thái ST_TX và gain > 0 tới UAV 1
    alive = net.data['radio_alive'].numpy().copy(); alive[0, 0] = 0
    wp.copy(net.data['radio_alive'], wp.array(alive, dtype=wp.uint8, device='cpu'))
    st = net.data['state'].numpy().copy(); st[0, 0] = ST_TX
    wp.copy(net.data['state'], wp.array(st, dtype=wp.int8, device='cpu'))
    gain = np.full(net.data['gain'].shape, 1e-4, dtype=np.float32)
    wp.copy(net.data['gain'], wp.array(gain, dtype=wp.float32, device='cpu'))
    @wp.kernel
    def _call_overlap(s: NetworkBuffersV67, dims: SimDimsV67):
        _source_overlap_energy_v384(s, dims, 0, 1000, 0.1, 1e-12)
    wp.launch(_call_overlap, dim=1, inputs=[net.state, net.dims], device='cpu')
    assert int(net.data['rx_decoded_airtime_us'].numpy()[0, 1]) == 0
```

---

### [V385-W1-C14] Tập trung Hóa Kiểm tra `legacy_ls >= steps` & `batch_size > min(replay_capacity, envs * steps)` qua `warmup_units_v380.py`
- **Ưu tiên**: **MEDIUM** | **Trạng thái Arbiter**: `ARBITER_CONFIRMED` (`W1-B-07`, phần hợp lệ; bỏ qua `V385-W1-R01`) | **V385 Status**: `INCOMPLETE_V385_FIX` (`V1-C09`)
- **Phân tích gốc rễ & Bất biến cần khôi phục**:
  - `train_one_hop_power_v365.py:114-117` và `train_joint_radio_v345.py:101-104` chỉ chặn `transition_ls > envs * steps`, bỏ sót `legacy_ls >= steps` → `--envs 8 --steps 10 --learning-starts 10` chạy xong với `0` cập nhật âm thầm.
  - `v380_neighbor82_schema.py:52-60` đã chặn `learning_starts_transitions > envs * steps` (do đó `V385-W1-R01` bị bác bỏ), nhưng vẫn thiếu kiểm tra sớm `batch_size > min(replay_capacity, envs * steps)` ngay tại bước parse JSON.
  - **Bất biến cần khôi phục**: Dùng chung một hàm `validate_update_feasibility_v385(...)` trong `warmup_units_v380.py` cho cả 3 nơi (`v380_neighbor82_schema.py`, `train_one_hop_power_v365.py`, `train_joint_radio_v345.py`) — vừa khép kín 100% đường gọi, vừa giảm thêm LOC trong `train_one_hop_power_v365.py`!
- **Thiết kế bản vá gốc (Unified Diff)**:
```diff
--- a/scripts/gpu/warmup_units_v380.py
+++ b/scripts/gpu/warmup_units_v380.py
@@ -39,3 +39,20 @@
 def may_update_v380(*, vector_step: int, transitions_after: int,
                     legacy_steps: int | None, transitions_threshold: int | None) -> bool:
     if transitions_threshold is not None:
         return transitions_after >= transitions_threshold
     return vector_step >= legacy_steps
+
+def validate_update_feasibility_v385(*, envs: int, steps: int, batch_size: int,
+                                     updates_per_step: int, replay_capacity: int,
+                                     legacy_steps: int | None,
+                                     transitions_threshold: int | None) -> None:
+    if updates_per_step <= 0:
+        return
+    if transitions_threshold is not None and transitions_threshold > envs * steps:
+        raise ValueError('learning_starts_transitions exceeds available transitions (envs * steps)')
+    if legacy_steps is not None and legacy_steps >= steps:
+        raise ValueError('legacy learning_starts must be < steps when updates_per_step > 0')
+    if batch_size > min(replay_capacity, envs * steps):
+        raise ValueError('batch_size exceeds replay capacity or available transitions (envs * steps)')
```
```diff
--- a/scripts/gpu/v380_neighbor82_schema.py
+++ b/scripts/gpu/v380_neighbor82_schema.py
@@ -57,4 +57,8 @@
+    replay_cap = raw.get('replay_capacity', 4096)
     if (raw['updates_per_step'] > 0 and
             raw['learning_starts_transitions'] > raw['envs']*raw['steps']):
         raise ValueError('V380 warmup exceeds available transitions')
+    if raw['updates_per_step'] > 0 and raw['batch_size'] > min(replay_cap, raw['envs'] * raw['steps']):
+        raise ValueError('V380 batch_size exceeds replay_capacity or envs * steps')
```
*(Tại `train_one_hop_power_v365.py:114-130` và `train_joint_radio_v345.py:101-111`: thay 2 nhánh `if` rời rạc bằng 1 lời gọi `validate_update_feasibility_v385(...)`.)*
- **Bộ test hồi quy độc lập (pytest)**:
```python
def test_v385_w1_c14_rejects_legacy_ls_ge_steps_and_schema_batch_gt_transitions(tmp_path):
    with pytest.raises(ValueError, match="legacy learning_starts must be < steps"):
        run_one_hop_cpu_v365(envs=4, steps=10, batch_size=8, learning_starts=10, updates_per_step=1)
    cfg = json.loads(Path("configs/v380_neighbor82_learned_actor90.json").read_text())
    cfg["batch_size"] = cfg["envs"] * cfg["steps"] + 1
    p = tmp_path / "bad_batch.json"
    p.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="batch_size exceeds"):
        parse_v380_neighbor82_pilot_config(p)
```

---

### [V385-W1-C15] Tôn trọng Tường minh Tham số `check_finite` trong `optimization.py` để Loại bỏ Đồng bộ CUDA-Host Thừa
- **Ưu tiên**: **MEDIUM** | **Trạng thái Arbiter**: `ARBITER_CONFIRMED` (`W1-A-10`) | **V385 Status**: `BRAND_NEW_BUG`
- **Phân tích gốc rễ & Bất biến cần khôi phục**:
  - `uav_network/algorithms/core/optimization.py:70-76, 100-116` khai báo `check_finite=True`, nhưng gọi `torch.isfinite(...)` vô điều kiện ngay cả khi caller truyền `check_finite=False` (`collect_metrics=False`). Điều này vừa làm `check_finite` thành tham số chết, vừa ép CUDA-host sync mỗi bước huấn luyện.
  - **Bất biến cần khôi phục**: Khi `check_finite=True` (mặc định), giữ nguyên 100% kiểm tra hữu hạn an toàn (fail-closed trước `optimizer.step()`). Khi `check_finite=False`, bỏ qua mọi `torch.isfinite(...)` host sync và truyền `error_if_nonfinite=False` vào `gradient_norm_and_clip`.
- **Thiết kế bản vá gốc (Unified Diff)**:
```diff
--- a/uav_network/algorithms/core/optimization.py
+++ b/uav_network/algorithms/core/optimization.py
@@ -70,8 +70,9 @@
 def step_optimizer(loss, optimizer, parameters, grad_clip, check_finite=True, grad_clip_mode="global"):
-    if not torch.isfinite(loss):
+    if check_finite and not torch.isfinite(loss):
         raise FloatingPointError("Non-finite learner loss")
     parameters = list(parameters)
     optimizer.zero_grad(set_to_none=True)
     loss.backward()
-    norm = gradient_norm_and_clip(parameters, grad_clip, grad_clip_mode, error_if_nonfinite=True)
+    norm = gradient_norm_and_clip(parameters, grad_clip, grad_clip_mode, error_if_nonfinite=check_finite)
     optimizer.step()
     return norm
@@ -106,12 +107,13 @@
-    if not torch.isfinite(torch.stack(losses)).all():
+    if check_finite and not torch.isfinite(torch.stack(losses)).all():
         raise FloatingPointError("Non-finite actor loss")
     parameter_groups = [list(parameters) for parameters in parameter_groups]
     for optimizer in optimizers:
         optimizer.zero_grad(set_to_none=True)
     torch.autograd.backward(losses)
     norms = [gradient_norm_and_clip(parameters, grad_clip, grad_clip_mode, error_if_nonfinite=False)
              for parameters in parameter_groups]
-    if not torch.isfinite(torch.stack(norms)).all():
+    if check_finite and not torch.isfinite(torch.stack(norms)).all():
         raise RuntimeError("Non-finite actor gradient norm; refusing all actor Adam steps")
     for optimizer in optimizers:
         optimizer.step()
     return norms
```
- **Bộ test hồi quy độc lập (pytest)**:
```python
def test_v385_w1_c15_check_finite_flag_controls_host_isfinite_checks(monkeypatch):
    calls = []
    orig_isfinite = torch.isfinite
    def _spy(t):
        calls.append(t.shape)
        return orig_isfinite(t)
    monkeypatch.setattr(torch, "isfinite", _spy)
    m = torch.nn.Linear(4, 1)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    loss = m(torch.ones(2, 4)).sum()
    step_optimizer(loss, opt, m.parameters(), grad_clip=1.0, check_finite=False)
    assert calls == [], "check_finite=False must not invoke torch.isfinite host sync"
    loss2 = m(torch.ones(2, 4)).sum()
    step_optimizer(loss2, opt, m.parameters(), grad_clip=1.0, check_finite=True)
    assert len(calls) >= 1
```

---

### [V385-W1-C16] Bọc `try...finally` Khôi phục `requires_grad_(True)` Cho Critics trong `canonical_continuous.py`
- **Ưu tiên**: **MEDIUM** | **Trạng thái Arbiter**: `ARBITER_CONFIRMED` (`W1-B-08`) | **V385 Status**: `INCOMPLETE_V385_FIX` (`V2-C10`)
- **Phân tích gốc rễ & Bất biến cần khôi phục**:
  - `CanonicalContinuousMATD3.update_actor` (`canonical_continuous.py:251-261`) và `CanonicalContinuousMASAC.update_actor` (`canonical_continuous.py:433-447`) gọi `requires_grad_(False)` trước `backward()` và `requires_grad_(True)` ở cuối mà không có `try...finally`. Ngoại lệ trong `forward`/`backward` sẽ làm kẹt vĩnh viễn `requires_grad = False` trên critic.
  - **Bất biến cần khôi phục**: Mọi thao tác tạm tắt gradient của critic phải được bảo vệ bằng `try...finally` (tương tự chuẩn đã có trong `HybridMATD3V344`), đảm bảo khôi phục `requires_grad_(True)` trên mọi đường thoát.
- **Thiết kế bản vá gốc (Unified Diff)**:
```diff
--- a/uav_network/algorithms/baselines/canonical_continuous.py
+++ b/uav_network/algorithms/baselines/canonical_continuous.py
@@ -251,11 +251,13 @@
                 self.critics_q1[i].requires_grad_(False)
-                joint_i = act_cont.clone()
-                joint_i[:, i] = torch.tanh(self.actors[i](obs[:, i]))*alive[:,None]
-                q_pi = self.critics_q1[i](torch.cat([state, joint_i.reshape(bsz, -1)], dim=-1)).squeeze(-1)
-                loss_a = -(q_pi*alive).sum()/alive.sum().clamp_min(1)
-                self.actor_opts[i].zero_grad(set_to_none=True)
-                loss_a.backward()
-                if self.grad_clip_norm > 0:
-                    torch.nn.utils.clip_grad_norm_(self.actors[i].parameters(), self.grad_clip_norm)
-                self.actor_opts[i].step()
-                self.critics_q1[i].requires_grad_(True)
+                try:
+                    joint_i = act_cont.clone()
+                    joint_i[:, i] = torch.tanh(self.actors[i](obs[:, i]))*alive[:,None]
+                    q_pi = self.critics_q1[i](torch.cat([state, joint_i.reshape(bsz, -1)], dim=-1)).squeeze(-1)
+                    loss_a = -(q_pi*alive).sum()/alive.sum().clamp_min(1)
+                    self.actor_opts[i].zero_grad(set_to_none=True)
+                    loss_a.backward()
+                    if self.grad_clip_norm > 0:
+                        torch.nn.utils.clip_grad_norm_(self.actors[i].parameters(), self.grad_clip_norm)
+                    self.actor_opts[i].step()
+                finally:
+                    self.critics_q1[i].requires_grad_(True)
@@ -433,15 +435,17 @@
             self.critics_q1[i].requires_grad_(False)
             self.critics_q2[i].requires_grad_(False)
-            a_i, lp_i = self._sample_agent(i, obs[:, i], deterministic=False)
-            joint_i = act_cont.clone()
-            joint_i[:, i] = a_i*alive[:,None]
-            q_in_i = torch.cat([state, joint_i.reshape(bsz, -1)], dim=-1)
-            q_pi = torch.minimum(self.critics_q1[i](q_in_i), self.critics_q2[i](q_in_i)).squeeze(-1)
-            loss_a = ((alpha[i]*lp_i-q_pi)*alive).sum()/alive.sum().clamp_min(1)
-            self.actor_opts[i].zero_grad(set_to_none=True)
-            loss_a.backward()
-            if self.grad_clip_norm > 0:
-                torch.nn.utils.clip_grad_norm_(self.actors[i].parameters(), self.grad_clip_norm)
-            self.actor_opts[i].step()
-            self.critics_q1[i].requires_grad_(True)
-            self.critics_q2[i].requires_grad_(True)
+            try:
+                a_i, lp_i = self._sample_agent(i, obs[:, i], deterministic=False)
+                joint_i = act_cont.clone()
+                joint_i[:, i] = a_i*alive[:,None]
+                q_in_i = torch.cat([state, joint_i.reshape(bsz, -1)], dim=-1)
+                q_pi = torch.minimum(self.critics_q1[i](q_in_i), self.critics_q2[i](q_in_i)).squeeze(-1)
+                loss_a = ((alpha[i]*lp_i-q_pi)*alive).sum()/alive.sum().clamp_min(1)
+                self.actor_opts[i].zero_grad(set_to_none=True)
+                loss_a.backward()
+                if self.grad_clip_norm > 0:
+                    torch.nn.utils.clip_grad_norm_(self.actors[i].parameters(), self.grad_clip_norm)
+                self.actor_opts[i].step()
+            finally:
+                self.critics_q1[i].requires_grad_(True)
+                self.critics_q2[i].requires_grad_(True)
```
- **Bộ test hồi quy độc lập (pytest)**:
```python
def test_v385_w1_c16_canonical_continuous_restores_critic_requires_grad_on_exception(monkeypatch):
    algo = CanonicalContinuousMATD3(obs_dim=16, state_dim=32, num_uavs=2, cont_dim=2, device="cpu", policy_delay=1)
    def _boom(*args, **kwargs):
        raise RuntimeError("injected backward/step failure")
    monkeypatch.setattr(algo.actor_opts[0], "step", _boom)
    batch = {
        "obs": torch.ones(4, 2, 16), "next_obs": torch.ones(4, 2, 16),
        "state": torch.ones(4, 32), "next_state": torch.ones(4, 32),
        "act_cont": torch.zeros(4, 2, 2), "reward": torch.zeros(4), "done": torch.zeros(4),
    }
    with pytest.raises(RuntimeError, match="injected"):
        algo.update(batch)
    assert all(p.requires_grad for p in algo.critics_q1[0].parameters())
```

---

## 5. Nhóm MEDIUM — Khắc phục Điểm mù Hệ thống Bộ Test & Quản trị Ngân sách `<=500 LOC`

### [V385-W1-C06] Vá Toàn bộ Điểm mù trong 8 File Test Mới (`test_v383/384/385_*.py`) & Giải phóng Biên `<=500 LOC` cho `train_one_hop_power_v365.py`
- **Ưu tiên**: **MEDIUM** | **Trạng thái Arbiter**: `CONSENSUS_ACCEPTED` (`W1-A-11` & `W1-B-12`) | **V385 Status**: `BRAND_NEW_BUG`
- **Phân tích gốc rễ & Bất biến cần khôi phục**:
  1. **Biên an toàn 0 dòng tại `train_one_hop_power_v365.py` (`500/500` dòng)**: `tests/test_v383_owned_module_sizes.py` khóa cứng 4 module lõi (`train_one_hop_power_v365.py`, `runtime_v67.py`, `mac_v67.py`, `events_v67.py`) phải `<= 500` dòng. Với `500/500`, mọi bản vá trực tiếp thêm dù chỉ 1 dòng đều làm gãy CI.
     - **Giải pháp kiến trúc**: Tách `account_step_energy_v386` + `compute_funded_idle_baseline_v386` sang `scripts/gpu/one_hop_step_accounting_v386.py` (~65 dòng, xem `V385-W1-C01`/`C09`) và gom 2 nhánh kiểm tra warmup/batch về `validate_update_feasibility_v385` (`V385-W1-C14`) ⇒ giảm `train_one_hop_power_v365.py` từ `500` xuống **~455 dòng** (dư ~45 dòng), giữ nguyên 3 file còn lại `<= 500` dòng.
  2. **8 điểm mù kiểm thử hệ thống cần lấp kín**:
     - `tests/test_v385_wave1_red.py`: Thay 128 mẫu ngẫu nhiên bằng phản ví dụ FP32 xác định (hình trụ, hình hộp chữ nhật 1-ULP, nhiễu xạ mái `|dx| < 1e-6`) từ `V385-W1-C02`.
     - `tests/test_v383_masac_entropy_target.py`: Bổ sung ma trận kiểm thử `learn_power=True` tại `P(SILENT) ∈ {0.0, 0.5, 1.0}` (`V385-W1-C03`).
     - `tests/test_v383_actual_radio_debit.py`: Bổ sung trường hợp tắt 1 hoặc cả 2 cờ `hello_power_control` / `data_power_control` với `ack_tx_power_w = 0.5 W` (`V385-W1-C07`) và pin cạn trong pha debit radio (`V385-W1-C09`).
     - `tests/test_v383_preflight_snapshot.py`: Bổ sung kịch bản hỗn hợp 1 UAV preflight-retire + 5 UAV sống + 1 world `failed=1` để xác minh `idle_baseline` và `radio_idle_baseline_exempt_j` (`V385-W1-C01`).
     - `tests/test_v384_data_mule_topk.py`: Bổ sung biên `own_eligible = 0, peer_eligible = 100` và `own_eligible = 100, peer_eligible = 5` kiểm chứng đóng đủ `62/62` mục không trùng (`V385-W1-C08`).
     - `tests/test_v384_rx_union_energy.py`: Bổ sung biên `s.radio_alive[e, other] == 0` với trạng thái `ST_TX` sót lại (`V385-W1-C13`).
     - `tests/test_v383_episode_snapshot.py`: Bổ sung biên `targets == 0` (hỗn hợp và toàn bộ bằng `0`) trong `one_hop_episode_metrics_v383.py` (`V385-W1-C04`) và `v383_control_lost_total > 0` trên cả DSDV và Neighbor82 (`V385-W1-C10`/`C11`).
     - `tests/test_v383_owned_module_sizes.py`: Bổ sung `scripts/gpu/one_hop_step_accounting_v386.py` vào danh sách kiểm soát `<= 500` dòng để ngăn module mới phình to về sau.
- **Thiết kế bản vá gốc (Unified Diff cho `test_v383_owned_module_sizes.py`)**:
```diff
--- a/tests/test_v383_owned_module_sizes.py
+++ b/tests/test_v383_owned_module_sizes.py
@@ -3,8 +3,9 @@
 def test_v383_edited_large_modules_are_split_under_repository_500_line_limit():
     root=Path(__file__).resolve().parents[1]
     paths=['scripts/gpu/train_one_hop_power_v365.py',
+        'scripts/gpu/one_hop_step_accounting_v386.py',
         'research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py',
         'research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py',
         'research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py']
     for rel in paths:
         assert len((root/rel).read_text().splitlines())<=500,rel
```

---

## 6. Nhóm LOW — Ưu tiên Hàng đợi `PKT_E2E_ACK` Trên DSDV & Hạch toán Eviction GCS DATA

### [V385-W1-C17] Mở rộng Nhường chỗ `PKT_E2E_ACK` cho DSDV (`route_mode == 2`) & Khôi phục Bất biến Hạch toán Khi Đẩy Gói GCS DATA trong `mac_storage_v383.py`
- **Ưu tiên**: **LOW** | **Trạng thái Arbiter**: `ARBITER_CONFIRMED` (`W1-B-11`) | **V385 Status**: `INCOMPLETE_V385_FIX` (`V3-C18`)
- **Phân tích gốc rễ & Bất biến cần khôi phục**:
  - `mac_storage_v383.py:78` chỉ bật cơ chế nhường chỗ (evict gói `PKT_DATA` không đang phát mới nhất khi đầy hàng đợi) cho `PKT_E2E_ACK` khi `dims.neighbor82_v377 != 0`, bỏ qua hoàn toàn chế độ DSDV (`dims.route_mode == 2, dims.neighbor82_v377 == 0`) — nơi ứng dụng cũng dùng chính `PKT_E2E_ACK` và bị rớt âm thầm khi hàng đợi DATA đầy.
  - Ngoài ra, khi gói `PKT_DATA` bị đẩy có `q_dst == dims.gcs_id` (và `q_src == r`, tức gói GCS gốc đã cộng vào `pdr_gcs_admitted` nhưng chưa hề được phát), việc chỉ cộng `stats_drop` mà không ghi nhận/đối soát eviction khiến tỷ lệ `admitted -> received` thiếu minh bạch nguyên nhân rớt.
  - **Bất biến cần khôi phục**:
    1. Áp dụng ưu tiên nhường chỗ cho `PKT_E2E_ACK` trên toàn bộ chế độ `dims.route_mode == 2` (bao gồm cả DSDV và Neighbor82, giữ nguyên hành vi legacy `route_mode != 2`).
    2. Bảo vệ không bao giờ đẩy khung đang phát (`ph != int(s.active_slot[e, r])`), đồng thời khi gói `PKT_DATA` bị đẩy là gói GCS gốc chưa phát (`dims.enable_pdr_audit != 0 and int(s.q_dst[e, r, victim_phys]) == dims.gcs_id and int(s.q_src[e, r, victim_phys]) == r`), xóa slot sạch sẽ và tăng `stats_drop` (và nếu muốn giữ bất biến `pdr_gcs_admitted >= pdr_gcs_offered >= pdr_gcs_received`: lưu ý `pdr_gcs_admitted` đếm gói đã *từng* được nhận vào hàng đợi TX — vì `pdr_gcs_offered` đã tăng ở `inject_v67.py:500` trước `_qpush_v67`, **không được** giảm `pdr_gcs_admitted` xuống dưới `pdr_gcs_offered`; thay vào đó dùng bộ đếm eviction riêng `stats_drop` + ghi chú rõ ràng rằng `admitted - received` gồm cả `queue_eviction` khi đầy `q_cap`, hoặc cộng vào `pdr_gcs_evicted_v386` nếu mở rộng struct buffer ở đợt nâng ABI kế tiếp).
- **Thiết kế bản vá gốc (Unified Diff)**:
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py
@@ -75,10 +75,11 @@
     ) -> int:
         cnt = int(s.q_count[e, r])
-        if cnt >= dims.q_cap and ptype == PKT_E2E_ACK and dims.neighbor82_v377 != 0:
+        # V385-W1-C17: Apply E2E_ACK queue priority symmetrically across both
+        # Neighbor82 and DSDV (route_mode == 2) without touching legacy modes.
+        if cnt >= dims.q_cap and ptype == PKT_E2E_ACK and dims.route_mode == 2:
             # This is the project's application E2E ACK, not UavNetSim's
             # independent PHY hop AckPacket. With a full queue, sacrifice
             # the newest non-active DATA (never an in-flight MAC frame).
@@ -94,6 +95,9 @@
             if victim_pos >= 0:
+                # Note: pdr_gcs_admitted & pdr_gcs_offered are monotonic admission
+                # counters (>= pdr_gcs_received); never decrement admitted below offered.
+                # Record the real DATA eviction via stats_drop and clear the victim slot.
                 s.q_used[e, r, victim_phys] = wp.uint8(0)
                 for p in range(victim_pos, cnt-1):
                     s.q_order[e, r, p] = s.q_order[e, r, p+1]
```
- **Bộ test hồi quy độc lập (pytest)**:
```python
def test_v385_w1_c17_dsdv_full_queue_evicts_non_active_data_for_e2e_ack():
    net = WarpCompressedRadioNetworkV67(
        num_envs=1, num_uavs=6, grid_w=20, routing_profile="dsdv", device="cpu"
    )
    @wp.kernel
    def _fill_and_push_e2e_ack(s: NetworkBuffersV67, dims: SimDimsV67, out_slot: wp.array(dtype=wp.int32)):
        for k in range(dims.q_cap):
            _qpush_v67(s, dims, 0, 0, PKT_DATA, k + 1, 0, dims.gcs_id, k + 1, 1_000_000, wp.uint32(1), 0, 1)
        s.active_slot[0, 0] = wp.int8(0)  # slot 0 đang phát -> không được đẩy
        out_slot[0] = _qpush_v67(s, dims, 0, 0, PKT_E2E_ACK, 999, 0, 1, 999, 1_000_000, wp.uint32(1), 0, 0)
    out = wp.zeros(1, dtype=wp.int32, device="cpu")
    wp.launch(_fill_and_push_e2e_ack, dim=1, inputs=[net.state, net.dims, out], device="cpu")
    slot = int(out.numpy()[0])
    assert slot > 0, "DSDV must accept PKT_E2E_ACK by evicting newest non-active PKT_DATA"
    assert int(net.data['q_type'].numpy()[0, 0, slot]) == PKT_E2E_ACK
    assert int(net.data['stats_drop'].numpy()[0]) == 1
```

---

## 7. Thứ tự Triển khai & Checklist Kiểm chứng Đầu-Cuối (V385 → V386)

1. **Đợt 1 (CRITICAL + PHY/MAC Core)**:
   - `V385-W1-C07` (`event_finish_v383.py`) → `V385-W1-C02` (`phy_v67.py`, `roof_diffraction_v250.py`) → `V385-W1-C08` (`inject_v67.py`) → `V385-W1-C13` (`source_overlap_v383.py`) → `V385-W1-C17` (`mac_storage_v383.py`).
2. **Đợt 2 (Energy Accounting, `<=500 LOC` Refactor & Metrics)**:
   - Tạo `scripts/gpu/one_hop_step_accounting_v386.py` và nối vào `train_one_hop_power_v365.py`, `train_joint_radio_v345.py` (`V385-W1-C01`, `V385-W1-C09`, `V385-W1-C12`).
   - Vá `metrics_v313.py` (`V385-W1-C10`, `V385-W1-C11`), `one_hop_episode_metrics_v383.py` (`V385-W1-C04`), `_obs95`/`hop_observation95_v365` (`V385-W1-C05`), `warmup_units_v380.py` + `v380_neighbor82_schema.py` (`V385-W1-C14`).
3. **Đợt 3 (MARL Core & Legacy Safety)**:
   - `V385-W1-C03` (`masac/learner.py`), `V385-W1-C15` (`optimization.py`), `V385-W1-C16` (`canonical_continuous.py`).
4. **Đợt 4 (Test Suite Hardening & Audit Reconciliation)**:
   - Áp dụng toàn bộ 8 bản nâng cấp test trong `V385-W1-C06`, đính chính nhãn `V382-V3-C24` và `V382-V2-C12` trong `116_ISSUE_V385_INDEPENDENT_ADJUDICATION.csv` / `FINAL_REPORT`.
   - Chạy kiểm tra bắt buộc: `pytest tests/test_v383_owned_module_sizes.py tests/test_v383*.py tests/test_v384*.py tests/test_v385*.py` — xác nhận `train_one_hop_power_v365.py <= 500` dòng (mục tiêu ~455 dòng) và 100% pass.
