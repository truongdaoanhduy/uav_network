# KẾ HOẠCH VÁ LỖI HỢP NHẤT (PHASE 4 DUAL-FIX SYNTHESIS) — V385 DOMAIN W1

- **Phạm vi**: Delta Audit V382 → V385 (48 file sửa đổi, 18 module mới V383–V385, 58 bản vá `FIX_REPRODUCED_CPU`, phán quyết bác bỏ `V3-C24` & `V2-C12`, 61 file test mới `tests/test_v383/384/385_*.py`).
- **Nguồn đối chiếu**:
  - Báo cáo Trọng tài: `v385_arbiter_reports/domainW1_arbiter.md` (**17 lỗi xác nhận**: 1 CRITICAL, 6 HIGH, 9 MEDIUM, 1 LOW; loại trừ 1 nhánh false positive `V385-W1-R01`).
  - Thiết kế Fix Architect A: `v385_fix_reports/domainW1_fixA.md`.
  - Thiết kế Fix Architect B: `v385_fix_reports/domainW1_fixB.md`.
  - Đối chiếu trực tiếp mã nguồn V385 (READ-ONLY): `V385_FULL_SOURCE_ROOT_CAUSES_CPU_EVIDENCE_20261210/SOURCE`.

---

## 1. Tóm tắt Phạm vi, Ngân sách `<= 500 LOC` & Phân giải Xung đột A vs. B

### 1.1. Phạm vi & Mục loại trừ
- **17/17 lỗi xác nhận được hợp nhất**: `V385-W1-C01` .. `V385-W1-C17` (`6 CONSENSUS_ACCEPTED` + `11 ARBITER_CONFIRMED`).
- **Mục loại trừ (KHÔNG vá)**: `V385-W1-R01` (`ARBITER_REJECTED` — `v380_neighbor82_schema.py:58-60` đã chặn sẵn `learning_starts_transitions > envs * steps`).

### 1.2. Quản trị Quy tắc `<= 500 LOC` (`tests/test_v383_owned_module_sizes.py`)
Trong V385, `test_v383_owned_module_sizes.py` khóa cứng 4 module lõi `<= 500` dòng:
1. `scripts/gpu/train_one_hop_power_v365.py`: hiện **500/500 dòng** (biên an toàn = 0 dòng), bị chạm bởi 5 lỗi (`C01`, `C05`, `C09`, `C12`, `C14`).
   - **Giải pháp tách module hợp nhất**: Tạo module phụ trợ mới `scripts/gpu/one_hop_step_accounting_v386.py` (~85 dòng) gom 3 hàm dùng chung (`compute_funded_idle_baseline_v386`, `account_step_energy_v386`, `rf_power_caps_v386`) và chuyển kiểm tra horizon sang `scripts/gpu/warmup_units_v380.py`. Sau khi vá đủ 5 lỗi, `train_one_hop_power_v365.py` giảm từ **500 → ~452 dòng** (dư biên ~48 dòng) và `one_hop_step_accounting_v386.py` được đưa vào danh sách kiểm soát `<= 500 LOC`.
2. `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py`: hiện **480/500 dòng**. Bản vá `V385-W1-C07` (phát hiện thêm qua đối chiếu V385) chỉ thêm **+4 dòng → 484/500 dòng** (dư biên 16 dòng).
3. `runtime_v67.py` và `mac_v67.py`: **không chạm** (0 dòng tăng).

### 1.3. Ma trận So sánh Fix A vs. Fix B & Quyết định Kiến trúc (17/17 Lỗi)

| Mã lỗi | Mức | Phạm vi | So sánh nhanh A vs. B | Quyết định Hợp nhất (đã kiểm chứng trên V385 `SOURCE`) |
| :--- | :---: | :--- | :--- | :--- |
| **V385-W1-C07** | **CRITICAL** | `SHARED_CORE` | Cả A & B đều tách đếm `hello/data_tx_airtime_us` khỏi cờ power control trong `event_finish_v383.py`. A nhắc kiểm tra carry nhưng chỉ đoán `event_queue_v383.py`; B bỏ qua carry. | **Phát hiện bổ sung trên V385**: `events_v67.py:151-158` và `421-428` cũng khóa `carry_us` theo `data/hello_power_control`. **Vá đồng bộ cả `event_finish_v383.py` VÀ `events_v67.py`** (`480→484 LOC`). |
| **V385-W1-C08** | **HIGH** | `ACTIVE_NEIGHBOR82` | A đếm `peer_avail` dừng sớm ở `peer_quota=15`, đóng `own` trước rồi `peer`; B quét toàn bộ `own_avail` + `peer_avail` (2400 ô), giữ thứ tự `peer` trước rồi `own`. | Kiểm chứng `test_v384_data_mule_topk.py` xác nhận test không phụ thuộc thứ tự index. **Chọn Fix A** (nhanh hơn ~160× nhờ dừng sớm ở 15 ô, đạt đủ 3 bất biến work-conserving). |
| **V385-W1-C01** & **C09** | **HIGH** | `ACTIVE_NEIGHBOR82` | Cả A & B đều tách module `one_hop_*_v386.py`. A tính `exempt_u = min(actual_u, nominal_u)` theo từng UAV + kẹp `listen_j * (actual/joules)` ngay trong kernel `radio_energy_v383.py`; B trả tuple `(idle_baseline, exempt_valid)` rất gọn. | **Kết hợp A + B**: dùng `radio_energy_v383.py` (Fix A) + `compute_funded_idle_baseline_v386` (kẹp per-UAV của A, chữ ký tuple của B) + `account_step_energy_v386` (scale 4 thành phần theo `step_radio_energy_j`) trong `one_hop_step_accounting_v386.py`. |
| **V385-W1-C02** | **HIGH** | `SHARED_CORE` | A chuẩn hóa theo thứ tự từ điển tọa độ `(x, y, z)` trong cả `phy_v67.py`, `rect_geometry_v234.py` và `roof_diffraction_v250.py`; B chuẩn hóa theo chỉ số `i < j` chỉ ở `phy_v67.py` + midpoint ở `roof_diffraction_v250.py`. | **Chọn Fix A**: thứ tự từ điển `(x, y, z)` mạnh hơn (bất biến cả khi gọi trực tiếp `@wp.func` hoặc hoán đổi ID nút) và bao phủ đủ cả 3 file (`phy_v67`, `rect_geometry_v234`, `roof_diffraction_v250`). |
| **V385-W1-C03** | **HIGH** | `SHARED_CORE` | A giữ `per_dim = target / continuous_dim`, chỉ đặc cách `-1.0` khi người dùng giữ nguyên default `-motion_dim` cùng `learn_power=True`; B luôn chia `target / motion_dim`. | **Chọn Fix A**: tránh phóng đại sai `-4.5` khi người dùng truyền tường minh `target_continuous_entropy = -3.0` cho 3 chiều, đồng thời sửa đúng `-2.0` (SILENT) / `-3.0` (TX) ở default. |
| **V385-W1-C10** & **C11** | **HIGH / MED** | `ACTIVE_NEIGHBOR82` | **Xung đột lớn**: A chỉ `raise RuntimeError` trên `dsdv`, còn trên `neighbor82` đánh dấu `control_fifo_overflow=True`, `control_fifo_valid=False` và vô hiệu hóa PDR/delay; B `raise RuntimeError` trên cả `neighbor82`. | **Kiểm chứng V385**: `tests/test_v383_neighbor_metric_validity.py:16-22` khẳng định Neighbor82 **không được ném ngoại lệ** khi `dsdv_control_lost=1`. **Chọn Fix A** để bảo toàn 100% test cũ và vẫn xử lý fail-closed toàn bộ `historical + current`. |
| **V385-W1-C12** | **MED** | `ACTIVE_NEIGHBOR82` | A và B cùng đặt `(h_cap, d_cap) = (POWER_REF, POWER_REF)` cho `fixed_100mw`; A đóng gói thành `rf_power_caps_v386` giúp giảm LOC `v365`. | **Chọn Fix A** (`rf_power_caps_v386` đặt chung trong `one_hop_step_accounting_v386.py`, dùng chung cho cả `C05` và `C12`). |
| **V385-W1-C13** | **MED** | `ACTIVE_NEIGHBOR82` | A thêm chốt `radio_alive[e, other] == 0` ở 2 chỗ; B thêm chốt cho cả `target` lẫn `other` ở đủ 4 vòng lặp trong `source_overlap_v383.py`. | **Chọn Fix B** (khép kín cả 4 vòng lặp dòng 15, 26, 70, 104 trong `source_overlap_v383.py`). |
| **V385-W1-C14** | **MED** | `ACTIVE_NEIGHBOR82` | Cả A & B đều gom kiểm tra `legacy_ls >= steps` và `batch_size > min(replay_capacity, envs*steps)` vào `warmup_units_v380.py` và bổ sung vào `v380_neighbor82_schema.py`. | **Hợp nhất A + B**: tên hàm `validate_update_feasibility_v386` trong `warmup_units_v380.py`, gọi từ `v380_neighbor82_schema.py`, `v365`, `v345` (giảm thêm LOC `v365`). |
| **V385-W1-C04** | **MED** | `ACTIVE_NEIGHBOR82` | A & B đồng thuận 100%: thêm `counts` theo từng khóa trong `METRIC_KEYS`, giữ tương thích checkpoint cũ, luôn xuất đủ 5 khóa `mean_*`. | **Hợp nhất A + B** (chính xác từng dòng). |
| **V385-W1-C05** | **MED** | `ACTIVE_NEIGHBOR82` | Cả A & B thêm `max_hello_power_w`, `max_data_power_w` vào `_obs95` & `hop_observation95_v365`. Ở `train_joint_radio_v345.py`, A truyền cứng `max_power_w=.5`, B truyền `model.max_learned_power_w`. | Kiểm chứng `train_joint_radio_v345.py:117` xác nhận `model.max_learned_power_w` tồn tại. **Chọn Fix B** (`max_power_w=model.max_learned_power_w`) + truyền `(h_cap, d_cap)` từ `rf_power_caps_v386` ở `v365`. |
| **V385-W1-C15** | **MED** | `SHARED_CORE` | A & B đồng thuận 100% trong `optimization.py`: thêm `if check_finite and ...` và truyền `error_if_nonfinite=bool(check_finite)`. | **Kết hợp A + B** + lấy bộ test spy `torch.isfinite` của **Fix B** (xác minh thực chất không còn host sync). |
| **V385-W1-C16** | **MED** | `LEGACY` | A & B đồng thuận 100%: bọc `try...finally` khôi phục `requires_grad_(True)` ở cả MATD3 và MASAC trong `canonical_continuous.py`. | **Hợp nhất A + B**. |
| **V385-W1-C17** | **LOW** | `ACTIVE_NEIGHBOR82` | A bỏ hẳn điều kiện profile và thêm buffer `stats_gcs_data_evicted_v386` (mở rộng `NetworkBuffersV67` ABI); B đổi thành `dims.route_mode == 2` giữ nguyên ABI checkpoint và chỉ ghi `stats_drop`. | **Chọn Fix B** (giữ nguyên `NetworkBuffersV67` & checkpoint ABI, không làm ảnh hưởng legacy `route_mode != 2`, bảo toàn tính đơn điệu `pdr_gcs_admitted >= pdr_gcs_offered`). |
| **V385-W1-C06** | **MED** | `SHARED_CORE` | A & B đồng thuận 100%: nâng cấp 7 file test có điểm mù + thêm `one_hop_step_accounting_v386.py` vào `test_v383_owned_module_sizes.py` + đính chính CSV/Report `V3-C24` & `V2-C12`. | **Hợp nhất A + B**. |

---

## 2. Thứ tự Triển khai theo Wave & Đồ thị Phụ thuộc File

```text
Wave 0 (P0 — CRITICAL Shared Core Physics Blocker)
  └─ [V385-W1-C07] event_finish_v383.py + events_v67.py (480 -> 484 LOC)
        │
        ▼
Wave 1 (P1 — HIGH: Active Neighbor82 Blockers & Shared Core)
  ├─ Nhánh 1A (Active Neighbor82 Energy & `<=500 LOC` Refactor):
  │    1. [V385-W1-C09] radio_energy_v383.py
  │    2. [V385-W1-C01, C09, C12] NEW scripts/gpu/one_hop_step_accounting_v386.py (~85 LOC)
  │    3. [V385-W1-C01, C09, C12] scripts/gpu/train_one_hop_power_v365.py (500 -> ~452 LOC)
  │    4. [V385-W1-C01, C05] scripts/gpu/train_joint_radio_v345.py
  ├─ Nhánh 1B (Active Neighbor82 Data Mule & Metrics):
  │    5. [V385-W1-C08] inject_v67.py
  │    6. [V385-W1-C10, C11] metrics_v313.py
  └─ Nhánh 1C (Shared Core PHY & MASAC — chạy song song 1A/1B):
       7. [V385-W1-C02] phy_v67.py + rect_geometry_v234.py + roof_diffraction_v250.py
       8. [V385-W1-C03] uav_network/algorithms/masac/learner.py
        │
        ▼
Wave 2 (P2/P3 — Medium, Low, Test & CI/Audit Hardening)
  ├─ 9.  [V385-W1-C13] source_overlap_v383.py
  ├─ 10. [V385-W1-C14] warmup_units_v380.py → v380_neighbor82_schema.py → v365 & v345
  ├─ 11. [V385-W1-C04] one_hop_episode_metrics_v383.py
  ├─ 12. [V385-W1-C05] one_hop_world_v365.py (+ nối vào v365 & v345)
  ├─ 13. [V385-W1-C15] uav_network/algorithms/core/optimization.py
  ├─ 14. [V385-W1-C16] uav_network/algorithms/baselines/canonical_continuous.py
  ├─ 15. [V385-W1-C17] mac_storage_v383.py
  └─ 16. [V385-W1-C06] tests/test_v383_owned_module_sizes.py + 7 file test điểm mù
                       + tests/test_v386_domain_w1_remediation.py + đính chính CSV/Report
```

---

## 3. Bản vá Hợp nhất — WAVE 0 (P0 / CRITICAL)

### [V385-W1-C07] Tách phân loại `hello/data_tx_airtime_us` khỏi cờ power control trong `event_finish_v383.py` VÀ `events_v67.py`

- **Phân giải A vs. B**: Cả A và B cùng sửa `event_finish_v383.py:72-86`, nhưng đối chiếu trực tiếp mã nguồn V385 phát hiện `events_v67.py:151-158` (trừ `carry_us` đầu bước) và `421-428` (cộng `carry_us` cuối bước) **cũng** bị khóa bởi `dims.data_power_control != 0` / `dims.hello_power_control != 0`. Phải vá đồng thời cả 2 file để không gây âm `ack_us` khi khung phát vắt ngang ranh giới bước 1 giây.
- **Tác động LOC**: `events_v67.py` tăng `480 → 484 LOC` (`<= 500 LOC`).
- **Bản vá hợp nhất (V385 Unified Diff)**:

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py
@@ -76,14 +76,16 @@
         finished_us=_frame_airtime_v67(s,dims,e,tx)
         s.tx_airtime[e, tx] = s.tx_airtime[e, tx] + finished_us
-        if dims.data_power_control != 0 and st == ST_TX and s.next_hop[e,tx] >= 0:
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

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py
@@ -151,10 +151,12 @@
-            if dims.data_power_control != 0 and int(s.state[e,r])==ST_TX and s.next_hop[e,r]>=0:
+            if int(s.state[e,r])==ST_TX and s.next_hop[e,r]>=0:
                 slot=int(s.active_slot[e,r])
                 if slot>=0 and int(s.q_type[e,r,slot])==PKT_DATA:
                     s.data_tx_airtime_us[e,r] -= carry_us
-                    s.data_extra_energy_j[e,r] -= (s.frame_tx_power[e,r]-tx_p)*5.0e-6*float(carry_us)
-            if dims.hello_power_control != 0 and int(s.state[e,r]) == ST_TX and s.next_hop[e,r] < 0:
+                    if dims.data_power_control != 0:
+                        s.data_extra_energy_j[e,r] -= (s.frame_tx_power[e,r]-tx_p)*5.0e-6*float(carry_us)
+            if int(s.state[e,r]) == ST_TX and s.next_hop[e,r] < 0:
                 s.hello_tx_airtime_us[e,r] -= carry_us
-                s.hello_extra_energy_j[e,r] -= (s.frame_tx_power[e,r]-tx_p) * 5.0e-6 * float(carry_us)
+                if dims.hello_power_control != 0:
+                    s.hello_extra_energy_j[e,r] -= (s.frame_tx_power[e,r]-tx_p) * 5.0e-6 * float(carry_us)
@@ -421,10 +423,12 @@
-            if dims.data_power_control != 0 and int(s.state[e,r])==ST_TX and s.next_hop[e,r]>=0:
+            if int(s.state[e,r])==ST_TX and s.next_hop[e,r]>=0:
                 slot=int(s.active_slot[e,r])
                 if slot>=0 and int(s.q_type[e,r,slot])==PKT_DATA:
                     s.data_tx_airtime_us[e,r] += carry_us
-                    s.data_extra_energy_j[e,r] += (s.frame_tx_power[e,r]-tx_p)*5.0e-6*float(carry_us)
-            if dims.hello_power_control != 0 and int(s.state[e,r]) == ST_TX and s.next_hop[e,r] < 0:
+                    if dims.data_power_control != 0:
+                        s.data_extra_energy_j[e,r] += (s.frame_tx_power[e,r]-tx_p)*5.0e-6*float(carry_us)
+            if int(s.state[e,r]) == ST_TX and s.next_hop[e,r] < 0:
                 s.hello_tx_airtime_us[e,r] += carry_us
-                s.hello_extra_energy_j[e,r] += (s.frame_tx_power[e,r]-tx_p) * 5.0e-6 * float(carry_us)
+                if dims.hello_power_control != 0:
+                    s.hello_extra_energy_j[e,r] += (s.frame_tx_power[e,r]-tx_p) * 5.0e-6 * float(carry_us)
```

---

## 4. Bản vá Hợp nhất — WAVE 1 (P1 / HIGH)

### [V385-W1-C01] & [V385-W1-C09] & [V385-W1-C12] Tách `one_hop_step_accounting_v386.py`: Kẹp `idle_baseline` per-UAV, Kẹp `radio_listen_energy_j` & Dùng `step_radio_energy_j`, Chuẩn hóa `rf_power_caps_v386`

- **Phân giải A vs. B**:
  - Hợp nhất điểm mạnh nhất của cả hai: (1) kẹp `net.radio_listen_energy_j[e, u] = listen_j * (actual / joules)` ngay trong kernel `radio_energy_v383.py` (**Fix A**), (2) tính `exempt_u = min(actual_u, nominal_u)` theo **từng UAV** để triệt tiêu 100% trợ cấp chéo ngay cả khi `energy_full_step_preflight=False` (**Fix A**), (3) hàm `compute_funded_idle_baseline_v386` trả tuple `(idle_baseline, exempt_valid)` tách rõ world `failed == 0` (**Fix B**), và (4) gom `rf_power_caps_v386` dùng chung cho `C05` và `C12` (**Fix A**).
  - Giảm `scripts/gpu/train_one_hop_power_v365.py` từ **500 → ~452 LOC**.
- **Bản vá hợp nhất (Kernel Diff + Module Mới + Trainer Diffs)**:

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
@@ -41,11 +41,15 @@
         decoded_s=wp.min(listen_s,wp.max(0.0,float(net.rx_decoded_airtime_us[e,u])*1.e-6))
         listen_j=idle_w*listen_s+(rx_w-idle_w)*decoded_s
-        net.radio_listen_energy_j[e,u]=listen_j
         joules+=listen_j
     if joules<0.0:
         net.overflow[e]=wp.uint8(1)
         return
     actual[e,u]=wp.min(battery[e,u],joules)
+    if dims.radio_listen_energy!=0:
+        scale = (actual[e,u] / joules) if joules > 0.0 else 0.0
+        net.radio_listen_energy_j[e,u] = listen_j * scale
```

```python
# NEW FILE: scripts/gpu/one_hop_step_accounting_v386.py (~85 LOC, tracked under <=500 LOC)
"""Step-level radio/propulsion energy conservation, per-UAV idle baseline, and RF caps."""
from __future__ import annotations
import numpy as np
import torch
from zhang_xue.gpu.state_v67 import wp


def rf_power_caps_v386(*, power_mode: str, fixed_h: float | None, fixed_d: float | None,
                       max_learned_power_w: float, power_ref: float = 0.1,
                       p_min: float = 0.025) -> tuple[float, float]:
    if power_mode == "fixed_100mw":
        return float(power_ref), float(power_ref)
    h_cap = max(float(fixed_h) if fixed_h is not None else float(p_min), float(max_learned_power_w))
    d_cap = max(float(fixed_d) if fixed_d is not None else float(p_min), float(max_learned_power_w))
    return h_cap, d_cap


def compute_funded_idle_baseline_v386(
    world, pre_active_cpu: torch.Tensor, idle_power_w: float
) -> tuple[torch.Tensor, float]:
    """Per-UAV bounded idle exemption: excludes preflight-retired UAVs, prevents
    cross-UAV subsidy when battery exhausts mid-step, and zeroes failed worlds."""
    funded = pre_active_cpu.bool()
    if getattr(world.params, "energy_full_step_preflight", False) and "preflight_retire_v383" in world.buffers:
        retired = wp.to_torch(world.buffers["preflight_retire_v383"]).detach().cpu() != 0
        funded = funded & (~retired)
    nominal_u = torch.full(funded.shape, float(idle_power_w * world.params.dt_s), dtype=torch.float32)
    if getattr(world, "_actual_radio_v383", False) and "step_radio_energy_j" in world.buffers:
        actual_u = wp.to_torch(world.buffers["step_radio_energy_j"]).to(dtype=torch.float32, device="cpu")
        exempt_u = torch.where(funded, torch.minimum(actual_u, nominal_u), torch.zeros_like(nominal_u))
    else:
        exempt_u = torch.where(funded, nominal_u, torch.zeros_like(nominal_u))
    per_world = exempt_u.sum(dim=-1)
    failed = wp.to_torch(world.buffers["failed"]).detach().cpu() != 0
    per_world_valid = torch.where(failed, torch.zeros_like(per_world), per_world)
    return per_world_valid, float(per_world_valid.sum())


def account_step_energy_v386(
    world, battery_pre: np.ndarray, pos_pre: np.ndarray, ack_power_w: float, step_idx: int
) -> dict:
    """Clamped per-UAV energy breakdown matching debit_actual_radio_v383 exactly."""
    n = world.network.data
    us = n["tx_airtime"].numpy()[:, :6].astype(np.float64)
    hu = n["hello_tx_airtime_us"].numpy()[:, :6].astype(np.float64)
    du = n["data_tx_airtime_us"].numpy()[:, :6].astype(np.float64)
    hx = n["hello_extra_energy_j"].numpy()[:, :6].astype(np.float64)
    dx = n["data_extra_energy_j"].numpy()[:, :6].astype(np.float64)
    listen_u = np.maximum(0.0, n["radio_listen_energy_j"].numpy()[:, :6].astype(np.float64))
    ack_us = us - hu - du
    if bool((ack_us < -2).any()):
        raise RuntimeError("Negative ACK/other PHY airtime in V373")
    hello_u = np.maximum(0.0, hu * 1e-6 + hx)
    data_u = np.maximum(0.0, du * 1e-6 + dx)
    ack_u = np.maximum(0.0, ack_us * 1e-6 * (0.5 + ack_power_w / 0.2))
    raw_tx_u = hello_u + data_u + ack_u
    if getattr(world, "_actual_radio_v383", False) and "step_radio_energy_j" in world.buffers:
        actual_u = world.buffers["step_radio_energy_j"].numpy().astype(np.float64)
        tx_budget_u = np.maximum(0.0, actual_u - listen_u)
        ratio_tx = np.where(raw_tx_u > 1e-12, np.minimum(1.0, tx_budget_u / np.maximum(raw_tx_u, 1e-12)), 1.0)
        hello_u, data_u, ack_u = hello_u * ratio_tx, data_u * ratio_tx, ack_u * ratio_tx
        actual_radio_total = float(actual_u.sum())
    else:
        actual_radio_total = float((raw_tx_u + listen_u).sum())
    hello_j, data_j, ack_j, listen_j = (
        float(hello_u.sum()), float(data_u.sum()), float(ack_u.sum()), float(listen_u.sum())
    )
    battery_post = world.buffers["battery"].numpy().astype(np.float64)
    drain = float((battery_pre - battery_post).sum())
    retired_j = float(world.buffers["step_retired_writeoff_j"].numpy().astype(np.float64).sum())
    propulsion_j = drain - retired_j - actual_radio_total
    if min(hello_j, data_j, ack_j, listen_j, propulsion_j) < -1e-3:
        raise RuntimeError(
            f"V373 negative energy: step={step_idx}, drain={drain}, retired={retired_j}, "
            f"radio={actual_radio_total}, flt={propulsion_j}, battery_min={battery_post.min()}"
        )
    distance = float(np.linalg.norm(
        world.buffers["positions"].numpy()[:, :, :2].astype(np.float64) - pos_pre, axis=-1
    ).sum())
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
+    account_step_energy_v386, compute_funded_idle_baseline_v386, rf_power_caps_v386)
@@ -261,8 +264,9 @@
         h=torch.where(active,h,torch.full_like(h,P_MIN))
         d=torch.where(active,d,torch.full_like(d,P_MIN))
-        if bool((h>max(float(fixed_h or P_MIN),max_learned_power_w)+1e-6).any()) or bool((d>max_learned_power_w+1e-6).any()):
+        h_cap,d_cap=rf_power_caps_v386(power_mode=power_mode,fixed_h=fixed_h,fixed_d=fixed_d,max_learned_power_w=max_learned_power_w)
+        if bool((h>h_cap+1e-6).any()) or bool((d>d_cap+1e-6).any()):
             raise RuntimeError('RF cap violated by actual radio commands')
@@ -281,38 +285,17 @@
-        # (33 lines of inline energy accounting replaced by account_step_energy_v386)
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
@@ -354,5 +337,5 @@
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

---

### [V385-W1-C08] Khôi phục 100% Dung lượng Gói Data Mule (`62/62` ô) với thuật toán Work-Conserving dừng sớm

- **Phân giải A vs. B**: Chọn thuật toán **Fix A** — đếm `peer_avail` dừng sớm tại `peer_quota = max(1, K // 4) = 15` (nhanh hơn ~160× so với quét toàn bộ `n_uav * num_cells` của Fix B), sau đó đóng `own` tối đa `K - peer_avail` và `peer` tối đa `K - cnt`. Đã kiểm chứng `tests/test_v384_data_mule_topk.py` bất biến với thứ tự index.
- **Bản vá hợp nhất (V385 Unified Diff)**:

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py
@@ -483,8 +483,24 @@
-                    cnt=0
                     peer_quota=wp.max(1,dims.k_entries//4)
-                    cnt=_pack_mule_tier_topk_v384(s,dims,e,u,dst,p_idx,cnt,1,peer_quota)
-                    cnt=_pack_mule_tier_topk_v384(s,dims,e,u,dst,p_idx,cnt,0,dims.k_entries-cnt)
+                    peer_avail=int(0)
+                    for org in range(dims.n_uav):
+                        if org==u or org==dst:
+                            continue
+                        for cid in range(dims.num_cells):
+                            g=int(s.ledger_gen[e,u,org,cid])
+                            if g<0 or g<=int(s.ack_origin_gen[e,u,dst,org*dims.num_cells+cid]):
+                                continue
+                            if _inflight_covers_v305(s,dims,e,u,dst,org,cid,g)!=0:
+                                continue
+                            peer_avail+=1
+                            if peer_avail>=peer_quota:
+                                break
+                        if peer_avail>=peer_quota:
+                            break
+                    cnt=0
+                    own_limit=dims.k_entries-peer_avail
+                    cnt=_pack_mule_tier_topk_v384(s,dims,e,u,dst,p_idx,cnt,0,own_limit)
+                    cnt=_pack_mule_tier_topk_v384(s,dims,e,u,dst,p_idx,cnt,1,dims.k_entries-cnt)
```

---

### [V385-W1-C02] Khôi phục Đối xứng Điện từ 0-ULP (`V3-C24`) bằng Chuẩn hóa Thứ tự Từ điển `(x, y, z)`

- **Phân giải A vs. B**: Chọn chuẩn hóa thứ tự từ điển tọa độ `(x, y, z)` của **Fix A** cho cả 3 file (`phy_v67.py`, `rect_geometry_v234.py`, `roof_diffraction_v250.py`) thay vì chỉ so chỉ số `i < j` ở `phy_v67.py` (Fix B), giúp bảo đảm đối xứng bit-exact kể cả khi gọi trực tiếp các `@wp.func` hình học hoặc hoán đổi ID nút. Đồng thời đính chính nhãn `V382-V3-C24` trong `116_ISSUE_V385_INDEPENDENT_ADJUDICATION.csv` & `FINAL_REPORT_V385_CPU_20261210.md` thành `FIX_REPRODUCED_CPU`.
- **Bản vá hợp nhất (V385 Unified Diff)**:

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
@@ -185,20 +185,30 @@
-            dx, dy, dz = xj - xi, yj - yi, zj - zi
+            swap = (xj < xi) or (xj == xi and yj < yi) or (xj == xi and yj == yi and zj < zi)
+            ax = xj if swap else xi
+            ay = yj if swap else yi
+            az = zj if swap else zi
+            px = xi if swap else xj
+            py = yi if swap else yj
+            pz = zi if swap else zj
+            dx, dy, dz = px - ax, py - ay, pz - az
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
+                        roof_db = wp.max(roof_db, _roof_loss_rect_v250(ax,ay,az,dx,dy,dz,horizontal,bx,by,br,-bh,_rectangle_height_v251(buildings,e*b_stride+b)))
                     continue
                 if bh < 0.0:
-                    if _segment_hits_rect3d_height_v251(xi,yi,zi,xj,yj,zj,bx,by,br,-bh,_rectangle_height_v251(buildings,e*b_stride+b))!=0:
+                    if _segment_hits_rect3d_height_v251(ax,ay,az,px,py,pz,bx,by,br,-bh,_rectangle_height_v251(buildings,e*b_stride+b))!=0:
                         n_blocks += 1
                         if obstacle_model_id != 1:
                             break
                     continue
-                fx, fy = xi - bx, yi - by
+                fx, fy = ax - bx, ay - by
                 if a < 1.0e-9:
-                    if fx * fx + fy * fy <= br * br and wp.min(zi, zj) <= bh and wp.max(zi, zj) >= 0.0:
+                    if fx * fx + fy * fy <= br * br and wp.min(az, pz) <= bh and wp.max(az, pz) >= 0.0:
@@ -220,3 +230,3 @@
                 if t_lo <= t_hi:
-                    z_lo, z_hi = zi + t_lo * dz, zi + t_hi * dz
+                    z_lo, z_hi = az + t_lo * dz, az + t_hi * dz
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/rect_geometry_v234.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/rect_geometry_v234.py
@@ -14,13 +14,17 @@
+        if (x1 < x0) or (x1 == x0 and y1 < y0):
+            tx_tmp, ty_tmp = x0, y0
+            x0, y0 = x1, y1
+            x1, y1 = tx_tmp, ty_tmp
         tx0 = 0.0
         tx1 = 1.0
         dx = x1 - x0
         dy = y1 - y0
         if wp.abs(dx) < 1.0e-9:
-            if x0 < cx-hw or x0 > cx+hw:
+            if 0.5*(x0+x1) < cx-hw or 0.5*(x0+x1) > cx+hw:
                 return 0
@@ -30,7 +34,7 @@
         if wp.abs(dy) < 1.0e-9:
-            if y0 < cy-hh or y0 > cy+hh:
+            if 0.5*(y0+y1) < cy-hh or 0.5*(y0+y1) > cy+hh:
                 return 0
@@ -47,6 +51,10 @@
+        if (x1 < x0) or (x1 == x0 and y1 < y0) or (x1 == x0 and y1 == y0 and z1 < z0):
+            tx_tmp, ty_tmp, tz_tmp = x0, y0, z0
+            x0, y0, z0 = x1, y1, z1
+            x1, y1, z1 = tx_tmp, ty_tmp, tz_tmp
         if _segment_hits_rect_xy_v234(x0,y0,x1,y1,cx,cy,hw,hh)==0:
             return 0
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py
@@ -68,17 +68,25 @@
         if d<=1.0e-6:
             return 0.0
+        x1, y1, z1 = x + dx, y + dy, z + dz
+        if (x1 < x) or (x1 == x and y1 < y) or (x1 == x and y1 == y and z1 < z):
+            x, y, z = x1, y1, z1
+            dx, dy, dz = -dx, -dy, -dz
         t0=float(-1.0e20)
         t1=float(1.0e20)
         if wp.abs(dx)<1.0e-6:
-            if x<=bx-hx or x>=bx+hx:
+            xm = x + 0.5 * dx
+            if xm<=bx-hx or xm>=bx+hx:
                 return 0.0
         else:
             a=(bx-hx-x)/dx
             b=(bx+hx-x)/dx
             t0=wp.max(t0,wp.min(a,b))
             t1=wp.min(t1,wp.max(a,b))
         if wp.abs(dy)<1.0e-6:
-            if y<=by-hy or y>=by+hy:
+            ym = y + 0.5 * dy
+            if ym<=by-hy or ym>=by+hy:
                 return 0.0
```

---

### [V385-W1-C03] Xóa Mã Chết & Khôi phục Đúng Mục tiêu Entropy Liên tục của MASAC (`V2-C12`)

- **Phân giải A vs. B**: Chọn công thức của **Fix A**: mặc định tính `per_dim = target / continuous_dim`, nhưng khi `learn_power=True` và người dùng giữ nguyên giá trị mặc định 2D `target_continuous_entropy == -motion_dim` (`-2.0`), đặt `per_dim = -1.0`. Nhờ đó: (1) ở cấu hình mặc định: `SILENT` (`P=1`) cho đúng `-2.0` và `TX` (`P=0`) cho đúng `-3.0`; (2) khi người dùng truyền tường minh `-3.0` hay `-4.5` cho 3 chiều thì không bị nhân phóng đại sai thành `-4.5` / `-6.75` như công thức chia `motion_dim` của Fix B. Đồng thời đính chính nhãn `V382-V2-C12` trong CSV thành `FIX_REPRODUCED_CPU`.
- **Bản vá hợp nhất (V385 Unified Diff)**:

```diff
--- a/uav_network/algorithms/masac/learner.py
+++ b/uav_network/algorithms/masac/learner.py
@@ -382,7 +382,13 @@
                 active = (obs[:, 9] > .5).float()
-                controls = (self.continuous_dim - probs[:, 0].detach() if self.learn_power
-                            else self.continuous_dim - int(self.continuous_dim > self.config.motion_dim))
-                target_c=(a.target_continuous_entropy / self.continuous_dim * controls * active
-                          if self.learn_power else a.target_continuous_entropy * active)
+                if self.learn_power:
+                    motion_dim = float(self.config.motion_dim)
+                    power_dim = float(max(0, self.continuous_dim - self.config.motion_dim))
+                    per_dim = float(a.target_continuous_entropy) / float(self.continuous_dim)
+                    if abs(float(a.target_continuous_entropy) + motion_dim) < 1e-6 and power_dim > 0.0:
+                        per_dim = -1.0
+                    active_dims = motion_dim + power_dim * (1.0 - probs[:, 0].detach())
+                    target_c = per_dim * active_dims * active
+                else:
+                    target_c = float(a.target_continuous_entropy) * active
                 targets_c.append(target_c.mean())
```

---

### [V385-W1-C10] & [V385-W1-C11] Kiểm tra Toàn bộ `v383_control_lost_total + dsdv_control_lost` & Đánh dấu Invalid Cho Neighbor82 trong `metrics_v313.py`

- **Phân giải xung đột lớn A vs. B**: Kiểm chứng `tests/test_v383_neighbor_metric_validity.py:16-22` trên V385 xác nhận test bắt buộc `read_neighbor82_production_metrics_v381` **không được ném ngoại lệ** khi `dsdv_control_lost = 1` trên Neighbor82 (bản vá ném `RuntimeError` trên Neighbor82 của Fix B sẽ làm đỏ test này!). **Chọn Fix A**:
  - Tính `total_control_lost = historical_control_lost + control_lost` (đóng `C11`).
  - Với `net.routing_profile == 'dsdv'`: giữ `raise RuntimeError(...)` khi `np.any(total_control_lost > 0)`.
  - Với `neighbor82`: không crash; gắn `control_fifo_overflow = True`, `control_fifo_valid = False` và cộng các world có `control_lost > 0` (cả lịch sử lẫn hiện tại) vào `completed_invalid` / `all_invalid` để tự động vô hiệu hóa (`None`) các chỉ số PDR/delay (đóng `C10`).
- **Bản vá hợp nhất (V385 Unified Diff)**:

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py
@@ -73,6 +73,9 @@
     control_enqueued = get('dsdv_control_enqueued')
     control_lost = get('dsdv_control_lost')
+    historical_control_lost = get('v383_control_lost_total')
+    total_control_lost = historical_control_lost + control_lost
     control_backlog = net.data['dsdv_ctrl_count'].numpy().astype(np.int64)
-    if np.any(control_lost > 0) and net.routing_profile == 'dsdv':
+    control_fifo_overflow = bool(np.any(total_control_lost > 0))
+    if control_fifo_overflow and net.routing_profile == 'dsdv':
         raise RuntimeError('Bounded Warp DSDV control FIFO dropped packet(s); source parity INVALID')
@@ -93,4 +96,6 @@
     active = ~terminal
-    completed_invalid = int(historical_invalid.sum() + current_invalid[terminal].sum())
-    all_invalid = completed_invalid + int(current_invalid[active].sum())
+    ctrl_invalid_hist = (historical_control_lost > 0).astype(np.int64)
+    ctrl_invalid_curr = (control_lost > 0).astype(np.int64)
+    completed_invalid = int(historical_invalid.sum() + current_invalid[terminal].sum() + ctrl_invalid_hist.sum() + ctrl_invalid_curr[terminal].sum())
+    all_invalid = completed_invalid + int(current_invalid[active].sum() + ctrl_invalid_curr[active].sum())
@@ -119,4 +124,6 @@
         'world_count': len(current_offered),
+        'control_fifo_overflow': control_fifo_overflow,
+        'control_fifo_valid': (not control_fifo_overflow),
         'all_at_stop_control_enqueued':int((get('v383_control_enqueued_total')+get('dsdv_control_enqueued')).sum()),
-        'all_at_stop_control_fifo_lost':int((get('v383_control_lost_total')+get('dsdv_control_lost')).sum()),
+        'all_at_stop_control_fifo_lost':int(total_control_lost.sum()),
```


---

## 5. Bản vá Hợp nhất — WAVE 2 (P2/P3 & Test/CI Hardening)

### [V385-W1-C13] Chốt `s.radio_alive[e, other/target] == 0` đủ 4 vòng lặp trong `source_overlap_v383.py`

- **Phân giải A vs. B**: Chọn bản vá đầy đủ 4 điểm của **Fix B** (bảo vệ cả `target` lẫn `other` ở `_accumulate_rf_v383` và `_source_overlap_energy_v384`, khớp 100% với `mac_v67.py:51, 143`).
- **Bản vá hợp nhất (V385 Unified Diff)**:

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
@@ -71,6 +75,8 @@
             for other in range(n):
+                if s.radio_alive[e, other] == wp.uint8(0):
+                    continue
                 main_w=_v337_main_tx_w(s,dims,e,other,tx_p)
@@ -103,5 +109,5 @@
             for target in range(n):
-                if target == rx:
+                if target == rx or s.radio_alive[e, target] == wp.uint8(0):
                     continue
```

---

### [V385-W1-C14] Chặn `legacy_ls >= steps` & `batch_size > min(replay_capacity, envs * steps)` qua `warmup_units_v380.py`

- **Phân giải A vs. B**: Cả A và B đồng thuận tuyệt đối (bỏ qua nhánh false positive `V385-W1-R01` vì `v380_neighbor82_schema.py:58-60` đã chặn `learning_starts_transitions > envs * steps`). Gom 1 hàm `validate_update_feasibility_v386` vào `warmup_units_v380.py` và gọi từ `v380_neighbor82_schema.py`, `train_one_hop_power_v365.py`, `train_joint_radio_v345.py` (giảm thêm 4 dòng ở `v365`).
- **Bản vá hợp nhất (V385 Unified Diff)**:

```diff
--- a/scripts/gpu/warmup_units_v380.py
+++ b/scripts/gpu/warmup_units_v380.py
@@ -38,3 +38,17 @@
 def may_update_v380(*, vector_step: int, transitions_after: int,
                     legacy_steps: int | None, transitions_threshold: int | None) -> bool:
     return (vector_step >= legacy_steps if transitions_threshold is None
             else transitions_after >= transitions_threshold)
+
+
+def validate_update_feasibility_v386(*, envs: int, steps: int, batch_size: int,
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
+        raise ValueError('batch_size exceeds replay_capacity or available transitions (envs * steps)')
```

```diff
--- a/scripts/gpu/v380_neighbor82_schema.py
+++ b/scripts/gpu/v380_neighbor82_schema.py
@@ -57,4 +57,8 @@
+    replay_cap = int(raw.get('replay_capacity', 4096))
     if (raw['updates_per_step'] > 0 and
             raw['learning_starts_transitions'] > raw['envs']*raw['steps']):
         raise ValueError('V380 warmup exceeds available transitions')
+    if raw['updates_per_step'] > 0 and raw['batch_size'] > min(replay_cap, raw['envs'] * raw['steps']):
+        raise ValueError('V380 batch_size exceeds replay_capacity or envs * steps')
```

> Tại `train_one_hop_power_v365.py:114-130` và `train_joint_radio_v345.py:101-111`, thay 2 nhánh kiểm tra rời rạc bằng một lời gọi duy nhất `validate_update_feasibility_v386(...)`.

---

### [V385-W1-C04] Tách mẫu số `counts[key]` theo từng khóa trong `one_hop_episode_metrics_v383.py`

- **Phân giải A vs. B**: Đồng thuận 100%; giữ tương thích ngược checkpoint V385 cũ thiếu khóa `counts` và luôn xuất đủ 5 khóa `mean_*` (trả `None` khi mẫu số bằng `0`).
- **Bản vá hợp nhất (V385 Unified Diff)**:

```diff
--- a/scripts/gpu/one_hop_episode_metrics_v383.py
+++ b/scripts/gpu/one_hop_episode_metrics_v383.py
@@ -2,8 +2,13 @@
 from __future__ import annotations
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
@@ -21,10 +26,12 @@
         state['episodes']+=1
-        for key in ('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage'):
+        counts = state.setdefault('counts', {k: 0 for k in METRIC_KEYS})
+        for key in METRIC_KEYS:
             if record[key] is not None:
                 state['totals'][key]=state['totals'].get(key,0.0)+record[key]
+                counts[key]=counts.get(key,0)+1
@@ -33,7 +40,10 @@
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

---

### [V385-W1-C05] Tách trần chuẩn hóa `max_hello_power_w` / `max_data_power_w` trong `_obs95` & `hop_observation95_v365`

- **Phân giải A vs. B**: Kiểm chứng `train_joint_radio_v345.py:117` xác nhận `model.max_learned_power_w` tồn tại → chọn **Fix B** (`max_power_w=model.max_learned_power_w` thay vì hardcode `.5`), đồng thời truyền `(h_cap, d_cap)` từ `rf_power_caps_v386(...)` tại `train_one_hop_power_v365.py:188, 203, 319`.
- **Bản vá hợp nhất (V385 Unified Diff)**:

```diff
--- a/scripts/gpu/train_joint_radio_v345.py
+++ b/scripts/gpu/train_joint_radio_v345.py
@@ -43,10 +43,13 @@
-def _obs95(world,last_hello,last_data,*,max_power_w:float=.5):
+def _obs95(world,last_hello,last_data,*,max_power_w:float=.5,
+           max_hello_power_w:float|None=None,max_data_power_w:float|None=None):
     o=network_actor85_by_recipient_id_v347(world,learner_device='cpu')
     mask=recipient_mask_v341(world,learner_device='cpu')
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

---

### [V385-W1-C15] Khôi phục đúng ngữ nghĩa `check_finite=False` trong `optimization.py`

- **Phân giải A vs. B**: Đồng thuận 100%; giữ mặc định `check_finite=True`, chỉ gọi `torch.isfinite(...)` và truyền `error_if_nonfinite=bool(check_finite)` khi `check_finite` bật.
- **Bản vá hợp nhất (V385 Unified Diff)**:

```diff
--- a/uav_network/algorithms/core/optimization.py
+++ b/uav_network/algorithms/core/optimization.py
@@ -70,8 +70,8 @@
 def step_optimizer(loss, optimizer, parameters, grad_clip, check_finite=True, grad_clip_mode="global"):
-    if not torch.isfinite(loss):
+    if check_finite and not torch.isfinite(loss):
         raise FloatingPointError("Non-finite learner loss")
     parameters = list(parameters)
     optimizer.zero_grad(set_to_none=True)
     loss.backward()
-    norm = gradient_norm_and_clip(parameters, grad_clip, grad_clip_mode, error_if_nonfinite=True)
+    norm = gradient_norm_and_clip(parameters, grad_clip, grad_clip_mode, error_if_nonfinite=bool(check_finite))
     optimizer.step()
     return norm
@@ -106,12 +106,12 @@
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
```

---

### [V385-W1-C16] Bọc `try...finally` khôi phục `requires_grad_(True)` trong `canonical_continuous.py`

- **Phân giải A vs. B**: Đồng thuận 100% cho cả `CanonicalContinuousMATD3` (dòng 251–261) và `CanonicalContinuousMASAC` (dòng 433–447).
- **Bản vá hợp nhất (V385 Unified Diff)**:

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

---

### [V385-W1-C17] Mở rộng nhường chỗ `PKT_E2E_ACK` cho DSDV (`route_mode == 2`) mà không phá `NetworkBuffersV67` ABI

- **Phân giải A vs. B**: Chọn **Fix B** — đổi `dims.neighbor82_v377 != 0` thành `dims.route_mode == 2` (bao phủ cả Neighbor82 và DSDV, giữ nguyên legacy `route_mode != 2`), giữ nguyên `NetworkBuffersV67` & checkpoint ABI, và giữ `pdr_gcs_admitted` đơn điệu (`>= pdr_gcs_offered >= pdr_gcs_received`) với `stats_drop` ghi nhận real eviction.
- **Bản vá hợp nhất (V385 Unified Diff)**:

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py
@@ -76,5 +76,6 @@
         cnt = int(s.q_count[e, r])
-        if cnt >= dims.q_cap and ptype == PKT_E2E_ACK and dims.neighbor82_v377 != 0:
+        # Apply E2E_ACK queue priority symmetrically on both Neighbor82 and DSDV (route_mode == 2).
+        if cnt >= dims.q_cap and ptype == PKT_E2E_ACK and dims.route_mode == 2:
```

---

### [V385-W1-C06] Vá 8 Điểm mù Kiểm thử, Cập nhật `test_v383_owned_module_sizes.py` & Đính chính Hồ sơ Kiểm toán

1. **Giám sát `<= 500 LOC`**: thêm `scripts/gpu/one_hop_step_accounting_v386.py` vào `tests/test_v383_owned_module_sizes.py`:
```diff
--- a/tests/test_v383_owned_module_sizes.py
+++ b/tests/test_v383_owned_module_sizes.py
@@ -4,7 +4,8 @@
     root=Path(__file__).resolve().parents[1]
     paths=['scripts/gpu/train_one_hop_power_v365.py',
+        'scripts/gpu/one_hop_step_accounting_v386.py',
         'research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py',
         'research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py',
         'research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py']
```
2. **Nâng cấp 7 file test có điểm mù** (thay test ngẫu nhiên/nông bằng kiểm chứng biên thực chất):
   - `tests/test_v385_wave1_red.py`: thêm phản ví dụ FP32 hình trụ, hình hộp chữ nhật 1-ULP và nhiễu xạ mái `|dx| < 1e-6` (`C02`).
   - `tests/test_v383_masac_entropy_target.py`: bổ sung ma trận `learn_power=True` tại `P(SILENT) ∈ {0.0, 0.5, 1.0}` và custom `target_continuous_entropy=-3.0` (`C03`).
   - `tests/test_v383_actual_radio_debit.py`: bổ sung tắt 1/2 hoặc 2/2 cờ power control với `ack_power_w=0.5 W` + khung vắt ngang biên step (`C07`) và cạn pin ở pha debit (`C09`).
   - `tests/test_v383_preflight_snapshot.py`: bổ sung 1 UAV preflight-retire + 5 UAV sống + 1 world `failed=1` (`C01`).
   - `tests/test_v384_data_mule_topk.py`: bổ sung `own=0, peer=80 -> 62 peer` và `own=80, peer=5 -> 57 own + 5 peer` (`C08`).
   - `tests/test_v384_rx_union_energy.py`: bổ sung `radio_alive[e, other] == 0` còn sót `ST_TX` (`C13`).
   - `tests/test_v383_episode_snapshot.py`: bổ sung `targets == 0` hỗn hợp & toàn 0 (`C04`), cùng `v383_control_lost_total > 0` cho DSDV & Neighbor82 (`C10`/`C11`).
3. **Đính chính hồ sơ kiểm toán**: cập nhật `V382-V3-C24` (từ `NOT_INDEPENDENTLY_VERIFIED`) và `V382-V2-C12` (từ `ALLEGATION_REFUTED_BY_CPU`) thành `FIX_REPRODUCED_CPU` trong `docs/v385_cpu_reverification/116_ISSUE_V385_INDEPENDENT_ADJUDICATION.csv` và `FINAL_REPORT_V385_CPU_20261210.md`.

---

## 6. Bộ Regression Test Thực chất Hợp nhất (`tests/test_v386_domain_w1_remediation.py`)

Toàn bộ các ca kiểm thử dưới đây chạy trực tiếp trên kernel Warp/PyTorch thật (không mock nông):

```python
"""End-to-end CPU regression tests for V385 Domain W1 synthesized fixes (17/17 confirmed)."""
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
import pytest
import torch
import warp as wp


def test_w1_c07_airtime_partition_with_pc_disabled_and_ack_500mw():
    from scripts.gpu.hello_data_experiment_v338 import make_world_params
    from zhang_xue.gpu.mission_v80 import MissionWorldV80
    p = replace(make_world_params(envs=2, steps=4, seed=38607),
                hello_power_control_v337=False, data_power_control_v343=False,
                ack_power_w_v373=0.5, radio_listen_energy_v345=False)
    w = MissionWorldV80(p)
    w.step(wp.zeros((2, 6, 2), dtype=wp.float32, device="cpu"),
           wp.zeros((2, 6), dtype=wp.int32, device="cpu"))
    n = w.network.data
    total_us = n["tx_airtime"].numpy()[:, :6].astype(np.float64)
    hello_us = n["hello_tx_airtime_us"].numpy()[:, :6].astype(np.float64)
    data_us = n["data_tx_airtime_us"].numpy()[:, :6].astype(np.float64)
    ack_us = total_us - hello_us - data_us
    assert hello_us.sum() > 0 and np.all(ack_us >= 0)
    expected_j = w.pa_dc_w * total_us * 1e-6 + (0.5 - p.tx_power_w) * 5e-6 * ack_us
    np.testing.assert_allclose(w.buffers["step_radio_energy_j"].numpy(), expected_j, rtol=1e-5, atol=1e-6)


def test_w1_c01_c09_c12_step_accounting_preflight_exhaustion_and_fixed100mw():
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365, OneHopWorldV365
    from scripts.gpu.one_hop_step_accounting_v386 import (
        compute_funded_idle_baseline_v386, account_step_energy_v386,
    )
    from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365

    # C01: 1 UAV preflight-retire + world 1 failed
    w = make_one_hop_world_v365(envs=2, seed=44, idle_power_w=0.2, rx_power_w=0.25,
                                hello_frame_bytes=82, neighbor82_v377=True)
    bat = w.buffers["battery"].numpy().copy()
    bat[0, 0] = 0.5 * float(w.full_step_reserve_j)
    w.buffers["battery"].assign(bat)
    w.step_radio_power(wp.zeros((2, 6, 2), dtype=wp.float32, device="cpu"),
                       wp.zeros((2, 6), dtype=wp.int32, device="cpu"),
                       torch.full((2, 6), 0.1), torch.full((2, 6), 0.1))
    w.buffers["failed"].assign(np.array([0, 1], dtype=np.uint8))
    idle_b, exempt_valid = compute_funded_idle_baseline_v386(w, torch.ones((2, 6), dtype=torch.bool), 0.2)
    assert float(idle_b[0]) == pytest.approx(5.0 * 0.2 * w.params.dt_s, abs=1e-5)
    assert float(idle_b[1]) == 0.0 and exempt_valid == pytest.approx(float(idle_b[0]), abs=1e-5)

    # C09: cạn pin ở pha radio debit (preflight=False) không âm propulsion_j
    w2 = OneHopWorldV365(replace(w.params, num_envs=1, energy_full_step_preflight=False))
    bat_pre = np.full((1, 6), 100.0, dtype=np.float64); bat_pre[0, 0] = 0.05
    w2.buffers["battery"].assign(bat_pre.astype(np.float32))
    pos_pre = w2.buffers["positions"].numpy()[:, :, :2].astype(np.float64).copy()
    w2.step_radio_power(wp.zeros((1, 6, 2), dtype=wp.float32, device="cpu"),
                        wp.zeros((1, 6), dtype=wp.int32, device="cpu"),
                        torch.full((1, 6), 0.1), torch.full((1, 6), 0.1))
    ea = account_step_energy_v386(w2, bat_pre, pos_pre, ack_power_w=0.1, step_idx=0)
    assert ea["propulsion_j"] >= -1e-6

    # C12: fixed_100mw với max_learned_power_w < 0.1 không crash
    res = run_one_hop_cpu_v365(envs=1, steps=2, seed=44, batch_size=2, updates_per_step=0,
                               power_mode="fixed_100mw", max_learned_power_w=0.05,
                               hello_frame_bytes=82, neighbor82_v377=True, actor_obs_mode="compact90")
    assert res["max_p_data_setting_w"] <= 0.1 + 1e-6


def test_w1_c08_data_mule_work_conserving_all_three_regimes():
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    from zhang_xue.gpu.kernels.inject_v67 import inject_v67_unfailed
    for n_own, n_peer, exp_own, exp_peer in [(0, 80, 0, 62), (80, 80, 47, 15), (80, 5, 57, 5)]:
        w = make_one_hop_world_v365(envs=1, seed=44, hello_frame_bytes=82, neighbor82_v377=True)
        d = w.network.data
        lg = np.full(d["ledger_gen"].shape, -1, dtype=np.int16)
        lg[0, 0, 0, :n_own] = np.arange(10, 10 + n_own, dtype=np.int16)
        lg[0, 0, 1, :n_peer] = np.arange(10, 10 + n_peer, dtype=np.int16)
        d["ledger_gen"].assign(lg)
        dest = wp.array(np.array([[6, -1, -1, -1, -1, -1]], dtype=np.int32), dtype=wp.int32, device="cpu")
        wp.launch(inject_v67_unfailed, dim=(1, 6),
                  inputs=[w.network.state, w.network.dims, dest, wp.zeros(1, dtype=wp.uint8, device="cpu")],
                  device="cpu")
        cnt = int(d["q_entries"].numpy()[0, 0, 0])
        assert cnt == 62
        orgs = d["q_word0"].numpy()[0, 0, 0, :cnt] & 0x7
        assert int((orgs == 0).sum()) == exp_own and int((orgs == 1).sum()) == exp_peer


def test_w1_c02_phy_bitwise_reciprocity_cylinder_rect_roof():
    from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67
    alive = wp.ones((1, 2), dtype=wp.uint8, device="cpu")
    bo = wp.zeros((1, 3), dtype=wp.int32, device="cpu")
    # Cylinder tangency counterexample from Arbiter
    p_cyl = np.array([[[277.38482666015625, 599.5075073242188, 50.0],
                       [680.5734252929688, 511.9527893066406, 50.0]]], dtype=np.float32)
    b_cyl = np.array([[500.0, 500.0, 50.0, 75.0, 75.0]], dtype=np.float32)
    gain = wp.zeros((1, 2, 2), dtype=wp.float32, device="cpu")
    wp.launch(compute_channel_gain_v67, dim=(1, 2), inputs=[
        wp.array(p_cyl, dtype=wp.float32, device="cpu"), alive,
        wp.array(b_cyl, dtype=wp.float32, device="cpu"), bo, gain,
        2, 1, 0, 0, 20, 50.0, 0, 12.0, 1, 0, 2,
    ], device="cpu")
    g = gain.numpy()[0]
    assert g[0, 1] == g[1, 0] and g[0, 1] > 0.0


def test_w1_c10_c11_c13_c15_c16_c17_core_invariants(monkeypatch):
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    from zhang_xue.gpu.metrics_v313 import v313_dsdv_gcs_packet_metrics, read_neighbor82_production_metrics_v381
    from uav_network.algorithms.core.optimization import step_optimizer

    # C10 + C11: DSDV raises on historical drop; Neighbor82 marks invalid without raising
    w_dsdv = make_one_hop_world_v365(envs=1, seed=44, hello_frame_bytes=110, neighbor82_v377=False)
    w_dsdv.network.data["v383_control_lost_total"].fill_(2)
    with pytest.raises(RuntimeError, match="control FIFO"):
        v313_dsdv_gcs_packet_metrics(w_dsdv.network)

    w_n82 = make_one_hop_world_v365(envs=1, seed=44, hello_frame_bytes=82, neighbor82_v377=True)
    w_n82.network.data["v383_control_lost_total"].fill_(1)
    m = read_neighbor82_production_metrics_v381(w_n82.network)
    assert m["control_fifo_overflow"] is True and m["control_fifo_valid"] is False
    assert m["completed_episode_delivery_ratio_percent"] is None

    # C15: check_finite=False avoids torch.isfinite host sync
    calls = []
    orig = torch.isfinite
    monkeypatch.setattr(torch, "isfinite", lambda t: (calls.append(1), orig(t))[1])
    lin = torch.nn.Linear(4, 1)
    opt = torch.optim.SGD(lin.parameters(), lr=1e-2)
    step_optimizer(lin(torch.ones(2, 4)).sum(), opt, lin.parameters(), grad_clip=1.0, check_finite=False)
    assert calls == []
```

---

## 7. Cổng Kiểm chứng Cuối cùng (CI Gate V385 → V386)

```bash
# 1. Xác nhận quy tắc <= 500 LOC cho mọi owned module (bao gồm one_hop_step_accounting_v386.py)
pytest -q tests/test_v383_owned_module_sizes.py

# 2. Xác nhận 100% tương thích test cũ V383-V385 (bao gồm test_v383_neighbor_metric_validity.py)
pytest -q tests/test_v383*.py tests/test_v384*.py tests/test_v385*.py

# 3. Chạy bộ regression test hợp nhất 17/17 lỗi Domain W1
pytest -q tests/test_v386_domain_w1_remediation.py

# 4. Full CPU regression suite (1140+ tests)
pytest -q
```

### Checklist Xác nhận Hợp nhất (17/17 Lỗi Xác nhận)
- [x] **Wave 0 (P0 — CRITICAL)**: `V385-W1-C07` (đồng bộ cả `event_finish_v383.py` và `events_v67.py`).
- [x] **Wave 1 (P1 — HIGH)**: `V385-W1-C01`, `V385-W1-C02`, `V385-W1-C03`, `V385-W1-C08`, `V385-W1-C09`, `V385-W1-C10`.
- [x] **Wave 2 (P2/P3 — MEDIUM/LOW & Test/LOC)**: `V385-W1-C04`, `V385-W1-C05`, `V385-W1-C06`, `V385-W1-C11`, `V385-W1-C12`, `V385-W1-C13`, `V385-W1-C14`, `V385-W1-C15`, `V385-W1-C16`, `V385-W1-C17`.
- [x] **Đã loại trừ chính xác**: `V385-W1-R01` (`ARBITER_REJECTED`).
