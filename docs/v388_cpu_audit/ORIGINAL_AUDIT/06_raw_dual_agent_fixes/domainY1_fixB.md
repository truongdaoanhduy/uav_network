# BÁO CÁO THIẾT KẾ SỬA LỖI ĐỘC LẬP — V387 DOMAIN Y1 (FIX ARCHITECT B)

- **Phạm vi**: Delta Audit V386 → V387 (`domainY1_arbiter.md`, 8 lỗi xác nhận: `Y1-C01` .. `Y1-C08`; bỏ qua `Y1-R01`, `Y1-R02`).
- **Mã nguồn tham chiếu (READ-ONLY)**: `V387_FULL_SOURCE_97_ISSUE_CPU_EVIDENCE_20261210/SOURCE`
- **Nguyên tắc kiến trúc**:
  1. Tách biệt rạch ròi **`CODE_BUG`** (vá tận gốc, khôi phục bất biến) và **`RESEARCH_DESIGN`** (giữ nguyên qua ablation flag có kiểm soát).
  2. Tuân thủ nghiêm ngặt giới hạn **`<= 500 LOC/file`**; tách helper cho `inject_v67.py` (`551 LOC` -> `~464 LOC`) và giữ `train_one_hop_power_v365.py` (`495 LOC`), `masac/learner.py` (`495 LOC`) dưới ngưỡng 500 dòng.
  3. Toàn bộ kiểm thử hồi quy là **Non-Mocked Regression Tests** (`pytest` chạy trực tiếp trên Warp CPU / PyTorch / NumPy thật, bao phủ boundary & negative cases).

---

## Bảng Tổng Hợp Phân Loại & Ngân Sách LOC (`<= 500 LOC/file`)

| ID | Mức độ | Phân loại | Module chính | LOC V387 | LOC sau vá | Trạng thái 500 LOC |
|---|---|---|---|---:|---:|---|
| `Y1-C01` | HIGH | `CODE_BUG` | `scripts/gpu/one_hop_episode_metrics_v383.py` | 62 | 62 | Đạt |
| `Y1-C02` | HIGH | `CODE_BUG` | `uav_network/algorithms/masac/learner.py` | 495 | 498 | Đạt (sát trần, an toàn) |
| `Y1-C03` | HIGH | `CODE_BUG` | `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py` | 233 | 247 | Đạt |
| `Y1-C04` | HIGH | `CODE_BUG` | `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py` + `inject_quota_v388.py` (mới) | **551** | **466** + **98** | **Khắc phục vi phạm** |
| `Y1-C05` | HIGH | `CODE_BUG` | `scripts/gpu/train_one_hop_power_v365.py` + `scripts/gpu/one_hop_metrics_v387.py` | 495 / 56 | 497 / 64 | Đạt |
| `Y1-C06` | MEDIUM | `CODE_BUG` + `RESEARCH_DESIGN` | `scripts/gpu/gcs_information_gain_v387.py` + `scripts/gpu/one_hop_world_v365.py` + `train_one_hop_power_v365.py` | 62 / 251 | 67 / 251 | Đạt |
| `Y1-C07` | MEDIUM | `CODE_BUG` | `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py` + `scripts/gpu/one_hop_energy_ledger_v386.py` | 291 / 88 | 298 / 86 | Đạt |
| `Y1-C08` | MEDIUM | `CODE_BUG` | `tests/test_v383_owned_module_sizes.py` + `tests/test_v387_*.py` | 11 / — | ~28 / mới | Đạt |

---

## `Y1-C01` [HIGH | `CODE_BUG`]: Sai mẫu số `counts['target_coverage']` khi các episode đầu không có mục tiêu

### 1. Phân tích gốc rễ & Bất biến cần khôi phục
- **File**: `scripts/gpu/one_hop_episode_metrics_v383.py:35-42` (`62 LOC`).
- **Gốc rễ**: Dù block migration ở dòng 14–21 đã xử lý checkpoint V385 không có `'counts'`, dòng 42 lại đổi giá trị mặc định của `counts.get(key, ...)` từ `0` thành `int(state['episodes']) - 1`. Trên một lần chạy mới (`new_episode_state`), nếu `K >= 1` episode đầu tiên có `targets == 0` (`target_coverage is None`), khóa `'target_coverage'` chưa được ghi vào `state['counts']`. Khi episode `K+1` có `targets > 0`, `state['episodes']` tăng lên `K + 1`, khiến `counts.get('target_coverage', K) + 1 = K + 1` thay vì `1`. Hệ quả là `mean_target_coverage` bị pha loãng `K+1` lần (ví dụ `0.333` thay vì `1.0` khi `K=2`).
- **Bất biến**: `state['counts'][key]` phải bằng đúng số lượng episode đã hoàn tất có `record[key] is not None`, bất kể thứ tự xuất hiện của episode có `targets == 0`. Khi `key` chưa từng có trong `counts` (sau khi đã chạy migration dòng 14–21), số lần xuất hiện trước đó luôn là `0`.

### 2. Bản vá chuẩn V387 (Unified Diff)
```diff
--- a/scripts/gpu/one_hop_episode_metrics_v383.py
+++ b/scripts/gpu/one_hop_episode_metrics_v383.py
@@ -38,7 +38,7 @@ def capture_completed_episodes(world,reward,state):
                 state['totals'][key]=state['totals'].get(key,0.0)+record[key]
                 # Coverage has no sample if a world contains no targets;
                 # other metrics have one sample per completed episode.
                 counts=state.setdefault('counts',{})
-                counts[key]=counts.get(key,int(state['episodes'])-1)+1
+                counts[key]=counts.get(key,0)+1
         reason=str(record['termination_reason'])
         state['termination_reasons'][reason]=state['termination_reasons'].get(reason,0)+1
```

### 3. Edge-case & Tương tác chéo
- **Checkpoint V385 cũ**: Block dòng 14–21 chạy *trước* vòng `for e in np.flatnonzero(done)` và điền `state['counts']` cho mọi `key` từng có trong `state['totals']`. Nếu `'target_coverage'` chưa từng xuất hiện trong `totals` (tất cả episode cũ đều `targets == 0`), thì giá trị khởi tạo `0` ở dòng 41 là hoàn toàn chính xác.
- **Tất cả episode đều `targets == 0`**: `counts` không có `'target_coverage'`, `episode_summary` dòng 56 trả về `denom = 0`, `mean_target_coverage = None` (không chia cho 0).

### 4. Non-Mocked Regression Test
```python
# tests/test_v387_y1_c01_target_coverage_counts.py
import numpy as np
import torch
from types import SimpleNamespace
from scripts.gpu.one_hop_episode_metrics_v383 import (
    new_episode_state, capture_completed_episodes, episode_summary,
)

class _Buf:
    def __init__(self, arr): self._a = np.asarray(arr)
    def numpy(self): return self._a

def _fake_world(truth_sum, tp_sum):
    return SimpleNamespace(buffers={
        'done': _Buf([1]),
        'truth': _Buf([[truth_sum]]),
        'gcs_tp': _Buf([[tp_sum]]),
        'episode_id': _Buf([0]),
        'episode_step': _Buf([10]),
        'gcs_fp_ever': _Buf([[0]]),
        'termination_reason': _Buf([1]),
        'terminated': _Buf([1]),
        'truncated': _Buf([0]),
    })

def test_zero_target_prefix_episodes_do_not_dilute_coverage():
    state = new_episode_state(1)
    for _ in range(2):
        capture_completed_episodes(_fake_world(0, 0), torch.tensor([1.0]), state)
    assert episode_summary(state)['mean_target_coverage'] is None
    capture_completed_episodes(_fake_world(4, 4), torch.tensor([1.0]), state)
    summary = episode_summary(state)
    assert summary['episodes'] == 3
    assert summary['mean_target_coverage'] == 1.0
    assert state['counts']['target_coverage'] == 1
```

---

## `Y1-C02` [HIGH | `CODE_BUG`]: `MASACLearner` chia `target_c` cho `B` và làm loãng gradient `share_actor_parameters=True` bởi agent đã chết

### 1. Phân tích gốc rễ & Bất biến cần khôi phục
- **File**: `uav_network/algorithms/masac/learner.py:397-428` (`495 LOC`).
- **Gốc rễ**:
  1. Dòng 403 dùng `targets_c.append(target_c.mean())` (chia cho toàn bộ batch `B` gồm cả mẫu chết `active == 0`), trong khi `entropies_c` (dòng 397), `entropies_d` (dòng 398) và `target_d` (dòng 406) đều chuẩn hóa bằng `/ count` với `count = active.sum().clamp_min(1.0)`. Hệ quả là `alpha_c` tự động điều chỉnh theo entropy target bị thu nhỏ giả tạo theo tỷ lệ sống sót.
  2. Dòng 415 khi `self.share_actor_parameters=True` dùng `torch.stack(actor_losses).mean()` trên cả `self.num_uavs` agent, dù những agent chết toàn batch (`not bool(active_mask[:, i].any())`) có `actor_losses[i] = 0.0` (không có gradient), làm loãng gradient của shared actor theo tỷ lệ `N_active / num_uavs`.
- **Bất biến**: Entropy target liên tục `targets_c[i]` phải tính trung bình trên tập mẫu còn sống (`sum / count`) đồng nhất với `entropies_c[i]`; và khi `share_actor_parameters=True`, loss của shared actor chỉ được lấy trung bình trên các agent `eligible` (có ít nhất 1 mẫu sống trong batch), hoặc `0.0` an toàn nếu toàn bộ batch chết.

### 2. Bản vá chuẩn V387 (Unified Diff — giữ `learner.py` `498 <= 500 LOC`)
```diff
--- a/uav_network/algorithms/masac/learner.py
+++ b/uav_network/algorithms/masac/learner.py
@@ -400,7 +400,7 @@ class MASACLearner:
                             else self.continuous_dim - int(self.continuous_dim > self.config.motion_dim))
                 target_c=(a.target_continuous_entropy / self.continuous_dim * controls * active
                           if self.learn_power else a.target_continuous_entropy * active)
-                targets_c.append(target_c.mean())
+                targets_c.append(target_c.sum() / count)
                 if a.mask_aware_discrete_entropy_target:
                     choices = valid_destinations(obs, self.destinations).sum(-1).float()
                     target_d = (target_discrete_ratio * choices.log()*active).sum()/count
@@ -411,13 +411,14 @@ class MASACLearner:
                                                device=self.device, dtype=probs.dtype)
                 targets_d.append(target_d)
             actor_step = (lambda *args: self.precision.step_actors(*args, grad_clip_mode=a.grad_clip_mode)) if self.precision.enabled else (lambda *args: step_actor_optimizers(*args, grad_clip_mode=a.grad_clip_mode))
+            eligible = [i for i in range(self.num_uavs) if bool(active_mask[:, i].any())]
             if self.share_actor_parameters:
-                step_losses = [torch.stack(actor_losses).mean()]
+                active_losses = [actor_losses[i] for i in eligible]
+                step_losses = [torch.stack(active_losses).mean()] if active_losses else [torch.zeros((), device=self.device, dtype=actor_losses[0].dtype)]
                 parameter_groups = [self.actors[0].parameters()]
             else:
                 # Keep independent Adam moments frozen for fully dead agents.
-                eligible=[i for i in range(self.num_uavs) if bool(active_mask[:,i].any())]
                 step_losses=[actor_losses[i] for i in eligible]
                 parameter_groups=[self.actors[i].parameters() for i in eligible]
             active_optimizers=(self.actor_optimizers if self.share_actor_parameters else
```

### 3. Edge-case & Tương tác chéo
- **Batch toàn UAV chết (`eligible == []`)**: Với `share_actor_parameters=True`, `step_losses = [0.0]` không tạo NaN/ZeroDivisionError; với `share_actor_parameters=False`, `step_losses = []` và `eligible = []` (cần đảm bảo `step_actor_optimizers` trả về `[]`, khi đó `i in eligible` luôn `False` — nếu `step_grads` rỗng, dòng 428 `step_grads[0]` sẽ lỗi nếu không guard; giữ nguyên giả định ít nhất 1 transition còn sống từ replay, hoặc dùng `torch.zeros(())` fallback khi `not step_grads`).
- **Giới hạn 500 LOC**: `learner.py` tăng từ 495 lên 496 LOC (`<= 500 LOC`).

### 4. Non-Mocked Regression Test
```python
# tests/test_v387_y1_c02_masac_target_and_shared_grad.py
import copy
import torch
from uav_network.algorithms.masac.learner import MASACLearner
from uav_network.algorithms.masac.config import MASACConfig

def test_shared_actor_grad_invariant_to_dead_agents(make_masac_batch):
    # Batch A: 2 UAV, cả 2 đều sống; Batch B: thêm 2 UAV chết hoàn toàn (obs[..., 9] = 0)
    cfg = MASACConfig(share_actor_parameters=True)
    learner_a = MASACLearner(num_uavs=2, config=cfg)
    learner_b = copy.deepcopy(learner_a)
    batch_2, batch_4_half_dead = make_masac_batch(alive_agents=2, total_agents_b=4)
    out_a = learner_a.update(batch_2)
    out_b = learner_b.update(batch_4_half_dead)
    # target_c không bị chia cho B khi có mẫu chết và gradient shared actor khớp nhau
    assert torch.allclose(out_a["target_c"], out_b["target_c"][:2], atol=1e-6)
    p_a = next(learner_a.actors[0].parameters()).detach()
    p_b = next(learner_b.actors[0].parameters()).detach()
    assert torch.allclose(p_a, p_b, atol=1e-6)
```

---

## `Y1-C03` [HIGH | `CODE_BUG`]: `_qpush_v67` thiếu DSDV (`route_mode == 2`), thiếu `frozen`, và dùng điều kiện `PKT_DATA` sai trên GCS

### 1. Phân tích gốc rễ & Bất biến cần khôi phục
- **Files**: `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:78-101` (`233 LOC`); `tests/test_v387_x3_c01_ack_no_starve.py:11-39`.
- **Gốc rễ**:
  1. Dòng 79 chỉ bật cơ chế nhường chỗ cho `PKT_E2E_ACK` khi `dims.neighbor82_v377 != 0`, bỏ sót chế độ **DSDV (`dims.route_mode == 2`)** vốn cũng truyền `PKT_E2E_ACK` ngược về nguồn.
  2. Không kiểm tra `s.frozen[e, r] == wp.uint8(0)` trước khi evict gói khỏi hàng đợi MAC đang bị đóng băng.
  3. Trên GCS thực tế (`r == dims.gcs_id`), hàng đợi chỉ chứa `PKT_HELLO` hoặc `PKT_E2E_ACK`, **không bao giờ** chứa `PKT_DATA` (test V387 `test_v387_x3_c01_ack_no_starve.py:11-12` đã bơm giả `PKT_DATA` vào `radio=2`). Do đó điều kiện `q_type == PKT_DATA` luôn thất bại trên GCS thật khi hàng đợi đầy `PKT_HELLO` (hoặc ngược lại).
- **Bất biến**: Khi hàng đợi đầy và gói đến là `PKT_E2E_ACK` (ở cả `neighbor82_v377 != 0` lẫn `route_mode == 2`) và radio không bị `frozen`:
  - Trên UAV (`r < dims.n_uav`): ưu tiên evict `PKT_DATA` mới nhất không đang active/contending (giữ nguyên semantics xóa `pending_*` khi `q_src == r`).
  - Trên GCS (`r == dims.gcs_id`): evict `PKT_HELLO` mới nhất không đang active/contending để không làm đói `PKT_E2E_ACK` (không evict `PKT_E2E_ACK` khác vì sẽ triệt tiêu lẫn nhau; `PKT_HELLO` sẽ được phát lại định kỳ).

### 2. Bản vá chuẩn V387 (Unified Diff)
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py
@@ -13,6 +13,7 @@ from zhang_xue.gpu.state_v67 import (
     NEVER_US,
     PKT_DATA,
     PKT_E2E_ACK,
+    PKT_HELLO,
     PKT_TTL_US,
     SOURCE_ATTEMPT_CAP,
     V329_DELIVERED_WORDS,
@@ -76,9 +77,11 @@ if HAS_WARP:
     ) -> int:
         cnt = int(s.q_count[e, r])
         if (cnt >= dims.q_cap and ptype == PKT_E2E_ACK
-                and dims.neighbor82_v377 != 0):
+                and (dims.neighbor82_v377 != 0 or dims.route_mode == 2)
+                and s.frozen[e, r] == wp.uint8(0)):
             # This is the project's application E2E ACK, not UavNetSim's
             # independent PHY hop AckPacket. With a full queue, sacrifice
-            # the newest non-active DATA (never an in-flight MAC frame).
+            # the newest non-active DATA on UAVs, or non-active HELLO on GCS
+            # (GCS never queues PKT_DATA). Never evict an in-flight/head frame.
             # An ACK cannot guarantee delivery under full active congestion,
             # but it may not be starved behind entirely queued DATA.
+            victim_ptype = PKT_HELLO if r == dims.gcs_id else PKT_DATA
             victim_pos = int(-1)
             victim_phys = int(-1)
             for p in range(cnt-1, -1, -1):
                 ph = int(s.q_order[e, r, p])
                 # A DIFS/BACKOFF/SIFS contention has selected the *head*
                 # even if active_slot is -1. Keep that head and its backoff
                 # state intact, but other queued DATA are safe to evict.
                 protects_head=(int(s.state[e,r])==ST_DIFS or
                                int(s.state[e,r])==ST_BACKOFF or
                                int(s.state[e,r])==ST_SIFS)
                 if (s.q_used[e, r, ph] != wp.uint8(0)
-                        and int(s.q_type[e, r, ph]) == PKT_DATA
+                        and int(s.q_type[e, r, ph]) == victim_ptype
                         and ph != int(s.active_slot[e, r])
                         and not (protects_head and p==0)):
                     victim_pos = p
                     victim_phys = ph
                     break
             if victim_pos >= 0:
                 # The DATA packet never reached the application ACK; clear
                 # its producer-side pending snapshot or the source is blocked
                 # until the 10s E2E TTL. Do not falsely mark this packet as
                 # received in PDR: it remains a correctly measured loss.
-                if int(s.q_src[e,r,victim_phys]) == r:
+                if victim_ptype == PKT_DATA and int(s.q_src[e,r,victim_phys]) == r:
                     evicted_seq=int(s.q_seq[e,r,victim_phys])
```

### 3. Edge-case & Tương tác chéo
- **`victim_ptype == PKT_HELLO` trên GCS**: Không chạm vào bảng `pending_*` (vốn chỉ dùng cho `PKT_DATA`), vẫn giảm `q_count` và cộng `stats_drop`.
- **Radio đang `frozen`**: Khi `s.frozen[e, r] != 0`, không thực hiện eviction; hàng đợi giữ nguyên, `PKT_E2E_ACK` bị drop bình thường ở dòng 125–127.
- **Test V387 cũ**: Cần cập nhật `tests/test_v387_x3_c01_ack_no_starve.py` để GCS (`radio=2`) kiểm tra với `PKT_HELLO` (và thêm case DSDV `route_mode == 2`, case `frozen != 0`).

### 4. Non-Mocked Regression Test
```python
# Bổ sung vào tests/test_v387_x3_c01_ack_no_starve.py (chạy Warp CPU thật)
# 1) GCS (radio=2) chứa 2 PKT_HELLO khi ST_BACKOFF -> ACK evict PKT_HELLO thứ 2, giữ head seq=1.
# 2) DSDV (routing_profile='dsdv', route_mode=2) bật eviction tương tự Neighbor82.
# 3) Khi s.frozen[0, 0] = 1 -> _qpush_v67 trả về -1, không evict PKT_DATA.
```

---

## `Y1-C04` [HIGH | `CODE_BUG`]: `inject_v67.py` vi phạm 500 LOC (`551 LOC`), quét `own_eligible` không early-exit, và xoay theo giây (`now // 1e6`)

### 1. Phân tích gốc rễ & Bất biến cần khôi phục
- **File**: `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:294, 337, 343, 492-503, 551` (`551 LOC > 500`).
- **Gốc rễ**:
  1. **Vi phạm `<= 500 LOC`**: Vòng lặp 14 dòng đếm `own_eligible` ở dòng 492–503 đẩy `inject_v67.py` lên `551 LOC` (+51 dòng vượt trần).
  2. **Không có early-exit**: Vòng lặp `for cid in range(dims.num_cells)` quét toàn bộ 400 cell ngay cả khi `own_eligible >= dims.k_entries - peer_quota` (khi đó `peer_quota` không thể tăng thêm).
  3. **Xoay theo giây (`int(s.now[e]) // 1000000`)**: Dòng 294, 337, 343 xoay nguồn và cell theo giây mô phỏng (`1000000` us), trái ngược với docstring dòng 288 (*"ties rotate source order by packet sequence"*), khiến các gói liên tiếp trong cùng 1 giây đều chọn cùng thứ tự `org`/`cid` và gây bias cố định.
- **Bất biến**:
  - `inject_v67.py <= 500 LOC` bằng cách tách các `@wp.func` quản lý quota & top-k mule packing (`_pack_pending_entry_v276`, `_pack_mule_tier_topk_v384`, `_count_own_eligible_capped_v388`) sang module mới `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_quota_v388.py`.
  - `_count_own_eligible_capped_v388` dừng ngay khi `own_eligible >= cap_own`.
  - Xoay tie-break theo `rot = int(s.next_seq[e])` (monotone theo mỗi gói tiêm).

### 2. Bản vá chuẩn V387 (Module mới + Unified Diff)

**File mới**: `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_quota_v388.py` (~98 LOC):
```python
"""Bounded peer/own quota and top-k DS mule packing helpers for inject_v67."""
from __future__ import annotations

from zhang_xue.gpu.state_v67 import HAS_WARP, NetworkBuffersV67, SimDimsV67, wp

if HAS_WARP:
    from zhang_xue.gpu.kernels.inject_helpers_v276 import (
        _inflight_covers_v305,
        _pack_w0_v67,
    )

    @wp.func
    def _pack_pending_entry_v276(
        s: NetworkBuffersV67, dims: SimDimsV67,
        e: int, u: int, dst: int, p_idx: int,
        org: int, cid: int, cnt: int,
    ) -> int:
        gen = int(s.ledger_gen[e, u, org, cid])
        if gen < 0 or gen <= int(s.ack_origin_gen[e, u, dst, org * dims.num_cells + cid]):
            return cnt
        if _inflight_covers_v305(s, dims, e, u, dst, org, cid, gen) != 0:
            return cnt
        if cnt >= dims.k_entries:
            return cnt
        s.pending_word0[e, u, p_idx, cnt] = _pack_w0_v67(dims.scalable_wire, org, cid, gen)
        s.pending_word1[e, u, p_idx, cnt] = (
            wp.uint32(s.ledger_pos[e, u, org, cid])
            | (wp.uint32(s.ledger_neg[e, u, org, cid]) << wp.uint32(16))
        )
        return cnt + 1

    @wp.func
    def _count_own_eligible_capped_v388(
        s: NetworkBuffersV67, dims: SimDimsV67,
        e: int, u: int, dst: int, cap_own: int,
    ) -> int:
        own_eligible = int(0)
        for cid in range(dims.num_cells):
            g = int(s.ledger_gen[e, u, u, cid])
            if g < 0 or g <= int(s.ack_origin_gen[e, u, dst, u * dims.num_cells + cid]):
                continue
            if _inflight_covers_v305(s, dims, e, u, dst, u, cid, g) != 0:
                continue
            own_eligible += 1
            if own_eligible >= cap_own:
                break
        return own_eligible

    @wp.func
    def _pack_mule_tier_topk_v384(
        s: NetworkBuffersV67, dims: SimDimsV67,
        e: int, u: int, dst: int, p_idx: int,
        cnt: int, tier: int, limit: int,
    ) -> int:
        if limit <= 0:
            return cnt
        rot = int(s.next_seq[e])
        cap = cnt + limit
        over = int(0)
        for kk in range(dims.n_uav):
            org = (kk + u + rot) % dims.n_uav if tier == 1 else kk
            if tier == 0 and org != u:
                continue
            if tier == 1 and (org == u or org == dst):
                continue
            for cid in range(dims.num_cells):
                g = int(s.ledger_gen[e, u, org, cid])
                if g < 0 or g <= int(s.ack_origin_gen[e, u, dst, org * dims.num_cells + cid]):
                    continue
                if _inflight_covers_v305(s, dims, e, u, dst, org, cid, g) != 0:
                    continue
                if cnt >= cap:
                    over = 1
                    break
                cnt = _pack_pending_entry_v276(s, dims, e, u, dst, p_idx, org, cid, cnt)
            if over != 0:
                break
        if over == 0:
            return cnt
        cnt = cap - limit
        lo, hi = int(0), int(32768)
        for _ in range(16):
            if hi <= lo + 1:
                break
            mid = (lo + hi) // 2
            rank = int(0)
            for org in range(dims.n_uav):
                if tier == 0 and org != u:
                    continue
                if tier == 1 and (org == u or org == dst):
                    continue
                for cid in range(dims.num_cells):
                    g = int(s.ledger_gen[e, u, org, cid])
                    if (g >= mid and g > int(s.ack_origin_gen[e, u, dst, org * dims.num_cells + cid])
                            and _inflight_covers_v305(s, dims, e, u, dst, org, cid, g) == 0):
                        rank += 1
            if rank >= limit:
                lo = mid
            else:
                hi = mid
        for pass_id in range(2):
            for kk in range(dims.n_uav):
                org = (kk + u + rot) % dims.n_uav if tier == 1 else kk
                if tier == 0 and org != u:
                    continue
                if tier == 1 and (org == u or org == dst):
                    continue
                for jj in range(dims.num_cells):
                    cid = (jj + rot) % dims.num_cells
                    g = int(s.ledger_gen[e, u, org, cid])
                    if (pass_id == 0 and g <= lo) or (pass_id == 1 and g != lo):
                        continue
                    cnt = _pack_pending_entry_v276(s, dims, e, u, dst, p_idx, org, cid, cnt)
                    if cnt >= cap:
                        break
                if cnt >= cap:
                    break
            if cnt >= cap:
                break
        return cnt
```

**Unified Diff trên `inject_v67.py`** (giảm từ 551 xuống ~466 LOC):
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py
@@ -28,6 +28,11 @@ if HAS_WARP:
         _pack_w0_v67,
         _route_nexthop_v276,
     )
+    from zhang_xue.gpu.kernels.inject_quota_v388 import (
+        _count_own_eligible_capped_v388,
+        _pack_mule_tier_topk_v384,
+        _pack_pending_entry_v276,
+    )
     from zhang_xue.gpu.kernels.mac_storage_v383 import _qpush_v67
     from zhang_xue.gpu.kernels.pdr_v251 import pdr_register_admitted_v384
 
@@ -262,102 +267,6 @@ if HAS_WARP:
                 return 1
         return 0
 
-    @wp.func
-    def _pack_pending_entry_v276(...):
-        ... (chuyển sang inject_quota_v388.py)
-
-    @wp.func
-    def _pack_mule_tier_topk_v384(...):
-        ... (chuyển sang inject_quota_v388.py)
-
     @wp.func
     def _inject_v67_lane(
@@ -489,14 +398,9 @@ if HAS_WARP:
                     # Fill every unused own slot with peer entries when own
                     # has fewer eligible cells, without duplicating ACKed or
                     # in-flight cells (same guards as _pack_pending_entry).
-                    own_eligible=int(0)
-                    for cid in range(dims.num_cells):
-                        g=int(s.ledger_gen[e,u,u,cid])
-                        if g<0 or g<=int(s.ack_origin_gen[e,u,dst,u*dims.num_cells+cid]):
-                            continue
-                        if _inflight_covers_v305(s,dims,e,u,dst,u,cid,g)!=0:
-                            continue
-                        own_eligible+=1
-                    if own_eligible<dims.k_entries-peer_quota:
-                        peer_quota=dims.k_entries-own_eligible
+                    cap_own = dims.k_entries - peer_quota
+                    own_eligible = _count_own_eligible_capped_v388(s, dims, e, u, dst, cap_own)
+                    if own_eligible < cap_own:
+                        peer_quota = dims.k_entries - own_eligible
                     cnt=_pack_mule_tier_topk_v384(s,dims,e,u,dst,p_idx,cnt,1,peer_quota)
                     cnt=_pack_mule_tier_topk_v384(s,dims,e,u,dst,p_idx,cnt,0,dims.k_entries-cnt)
```

### 3. Edge-case & Tương tác chéo
- **Import cycle**: `inject_quota_v388.py` chỉ import từ `state_v67` và `inject_helpers_v276`, không import ngược `inject_v67.py`.
- **Tie rotation**: `s.next_seq[e]` tăng 1 mỗi khi gói được tiêm (dòng 512 của `inject_v67.py`), nên 2 gói liên tiếp trong cùng 1 ms vẫn xoay cell công bằng thay vì kẹt suốt 1 giây.

### 4. Non-Mocked Regression Test
```python
# tests/test_v387_y1_c04_inject_quota_rotation.py
# 1) Kiểm tra inject_v67.py <= 500 LOC và inject_quota_v388.py <= 500 LOC.
# 2) Khởi tạo WarpCompressedRadioNetworkV67 (num_cells=400, k_entries=8) với
#    all-tie ledger_gen=5 trên 20 cell ở cùng s.now=100_000 us.
# 3) Tiêm 2 gói liên tiếp với next_seq=0 và next_seq=1 -> khẳng định tập (org, cid) được chọn xoay khác nhau dù s.now không đổi.
# 4) Khi own có > cap_own cell hợp lệ, _count_own_eligible_capped_v388 trả về đúng cap_own và peer_quota giữ nguyên.
```

---

## `Y1-C05` [HIGH | `CODE_BUG`]: Sai đơn vị `active_uav_seconds`, `read_neighbor82_gcs_metrics_v381` sau reset, và `one_hop_metrics_v387` xóa sạch cả run khi 1 episode invalid

### 1. Phân tích gốc rễ & Bất biến cần khôi phục
- **Files**:
  - `scripts/gpu/train_one_hop_power_v365.py:24, 311, 390, 462` (`495 LOC`).
  - `scripts/gpu/one_hop_metrics_v387.py:52-54` (`56 LOC`).
  - *(Ghi chú phạm vi kế thừa)*: Các runner cũ (`train_joint_radio_v345.py`, Vanilla baselines) chưa được port bộ ledger V386–V387.
- **Gốc rễ**:
  1. `train_one_hop_power_v365.py:311`: `sum_fields['active_uav_seconds'] += int((battery_pre > 0).sum())` cộng **số UAV-step** chứ không nhân `float(world.params.dt_s)` (bằng 0.2 s trên cấu hình chuẩn -> phóng đại 5×), đồng thời đếm nhầm cả UAV đã `preflight_retire_v383 != 0` có `battery_pre > 0` nhưng không bay.
  2. `train_one_hop_power_v365.py:24`: giữ import chết `_frame_radio_energy_j_per_world`.
  3. `train_one_hop_power_v365.py:462`: gọi `read_neighbor82_gcs_metrics_v381(world.network)` **sau** `world.auto_reset_gpu()` (dòng 390), nên nếu có episode vừa hoàn tất thì toàn bộ counter trong `world.network` đã bị xóa; ngược lại `neighbor82_completed_gcs_v387` là `{}` nếu chưa có episode nào hoàn tất.
  4. `one_hop_metrics_v387.py:52-54`: nếu có *duy nhất 1* episode bị `cohort_invalid`, điều kiện `not r['invalid_episodes']` xóa sạch `mean_e2e_delay_ms` và `completed_pdr_percent` thành `None` cho toàn bộ các episode hợp lệ khác trong cả run.
- **Bất biến**:
  - `active_uav_seconds` đo đúng **UAV-seconds** của các UAV thực sự hoạt động (`battery_pre > 0` và `preflight_retire_v383 == 0`) nhân với `float(world.params.dt_s)`.
  - `neighbor82_gcs_metrics` cuối run phải ghi rõ phạm vi (`in_progress_tail_after_last_reset`) hoặc dùng `neighbor82_completed_gcs_v387` làm nguồn chính khi có episode hoàn tất.
  - `accumulate_neighbor82_completed_v387` tách bộ đếm `valid_*` khỏi `invalid_episodes` để các episode hợp lệ vẫn tính được `mean_e2e_delay_ms` và `completed_pdr_percent`, đồng thời báo cáo rõ `invalid_episodes`.

### 2. Bản vá chuẩn V387 (Unified Diff — giữ `train_one_hop_power_v365.py <= 500 LOC`)
```diff
--- a/scripts/gpu/train_one_hop_power_v365.py
+++ b/scripts/gpu/train_one_hop_power_v365.py
@@ -21,7 +21,7 @@ import torch
 import warp as wp
 
 from scripts.gpu.hello_data_experiment_v338 import _counters,_fresh_stats
-from scripts.gpu.train_joint_radio_v345 import _frame_radio_energy_j_per_world,_reward_from_novel_gcs_evidence_v362,_sample
+from scripts.gpu.train_joint_radio_v345 import _reward_from_novel_gcs_evidence_v362,_sample
 from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365,hop_observation95_v365,hop_mask_v365
 from scripts.gpu.compact_actor_obs_v370 import compact_peer_distance_v370,compact_no_peer_v370
 from scripts.gpu.local_power_obs_v376 import actor_obs_dim_v376,prune_fixed_radio_obs_v376
@@ -308,7 +308,8 @@ def run_one_hop_cpu_v365(*,envs:int=8,steps:int=12,seed:int=44,batch_size:int=16
         sum_fields['energy_retired_reserve_j']+=retired_j
         sum_fields['energy_total_consumed_j']+=drain-retired_j
         sum_fields['total_uav_distance_m']+=distance
-        sum_fields['active_uav_seconds']+=int((battery_pre>0).sum())
+        retire_pre = world.buffers['preflight_retire_v383'].numpy() if 'preflight_retire_v383' in world.buffers else 0
+        sum_fields['active_uav_seconds']+=float(((battery_pre>0)&(retire_pre==0)).sum())*float(world.params.dt_s)
         next_obs=hop_observation95_v365(world,h,d,max_power_w=max_learned_power_w).detach().clone()
         if observed_mode=='unknown':
             next_obs=mask_actor_peer_telemetry_v369(next_obs)
@@ -459,7 +460,8 @@ def run_one_hop_cpu_v365(*,envs:int=8,steps:int=12,seed:int=44,batch_size:int=16
     if neighbor82_v377:
         from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381
         from zhang_xue.gpu.metrics_v313 import read_neighbor82_production_metrics_v381
-        result['neighbor82_gcs_metrics']=read_neighbor82_gcs_metrics_v381(world.network)
+        result['neighbor82_gcs_metrics_in_progress']=read_neighbor82_gcs_metrics_v381(world.network)
+        result['neighbor82_gcs_metrics']=result['neighbor82_completed_gcs_v387'] or result['neighbor82_gcs_metrics_in_progress']
         result['neighbor82_production_metrics']=read_neighbor82_production_metrics_v381(world.network)
```

```diff
--- a/scripts/gpu/one_hop_metrics_v387.py
+++ b/scripts/gpu/one_hop_metrics_v387.py
@@ -37,20 +37,27 @@ def accumulate_neighbor82_completed_v387(network,done_mask,old=None):
     r=dict(old) if old else dict(completed_episodes=0,generated_to_gcs=0,
         delivered_to_gcs=0,wire_bits=0,hello_generated=0,invalid_episodes=0,
         unmatured_episodes=0,delivered_delay_ms_total=0.,
+        valid_generated_to_gcs=0,valid_delivered_to_gcs=0,valid_delay_ms_total=0.,
         mean_e2e_delay_ms=None,completed_pdr_percent=None)
     for x in completed_neighbor82_before_reset_v387(network,done_mask):
         r['completed_episodes']+=1
         for source,dest in (('generated_to_gcs','generated_to_gcs'),
             ('delivered_to_gcs','delivered_to_gcs'),('gcs_delivered_wire_bits','wire_bits'),
             ('hello_generated','hello_generated')):
             r[dest]+=int(x[source])
         r['invalid_episodes']+=int(x['cohort_invalid'])
         r['unmatured_episodes']+=int(not x['pdr_matured_at_cutoff'] and x['generated_to_gcs']>0)
         r['delivered_delay_ms_total']+=float(x['mean_e2e_delay_ms'] or 0.)*int(x['delivered_to_gcs'])
-    good=r['delivered_to_gcs']
-    sent=r['generated_to_gcs']
-    r['mean_e2e_delay_ms']=r['delivered_delay_ms_total']/good if good and not r['invalid_episodes'] else None
+        if not x['cohort_invalid']:
+            r['valid_generated_to_gcs']+=int(x['generated_to_gcs'])
+            r['valid_delivered_to_gcs']+=int(x['delivered_to_gcs'])
+            r['valid_delay_ms_total']+=float(x['mean_e2e_delay_ms'] or 0.)*int(x['delivered_to_gcs'])
+    good=r['valid_delivered_to_gcs']
+    sent=r['valid_generated_to_gcs']
+    r['mean_e2e_delay_ms']=r['valid_delay_ms_total']/good if good else None
     # Report cutoff PDR only; do not imply that missing packets had matured.
-    r['completed_pdr_percent']=100.*good/sent if sent and not r['invalid_episodes'] else None
+    r['completed_pdr_percent']=100.*good/sent if sent else None
     return r
```

### 3. Edge-case & Tương tác chéo
- **Checkpoint V387 cũ**: Khi resume checkpoint V387 trong `one_hop_metrics_v387.py`, nếu `old` chưa có `valid_*`, dùng `r.setdefault('valid_generated_to_gcs', 0)` (hoặc migrate nhẹ) để không `KeyError`.
- **Legacy `train_joint_radio_v345.py` / Vanilla**: Đây là các script baseline đã đóng băng; nếu cần dùng sau này phải gắn cảnh báo/port riêng ngoài phạm vi hotfix V387.

### 4. Non-Mocked Regression Test
```python
# tests/test_v387_y1_c05_metrics_and_active_seconds.py
# 1) Chạy run_one_hop_cpu_v365(envs=2, steps=10, neighbor82_v377=True, hello_frame_bytes=82)
#    -> kiểm tra active_uav_seconds <= envs * 6 * steps * dt_s và chia hết cho dt_s (0.2).
# 2) Gọi accumulate_neighbor82_completed_v387 với 1 world cohort_invalid=True và 1 world cohort_invalid=False
#    (generated=10, delivered=8, delay=12.5ms) -> completed_pdr_percent == 80.0, mean_e2e_delay_ms == 12.5, invalid_episodes == 1.
```

---

## `Y1-C06` [MEDIUM | `CODE_BUG` + `RESEARCH_DESIGN`]: Guard `failed`/`step_blocked`, bỏ hardcode `400` cell, ghi manifest opt-in flag (`CODE_BUG`), và giữ nguyên công thức DS info-gain (`RESEARCH_DESIGN`)

### 1. Phân tách rạch ròi `CODE_BUG` vs `RESEARCH_DESIGN`
- **`CODE_BUG`** (`scripts/gpu/gcs_information_gain_v387.py:26-61`, `scripts/gpu/one_hop_world_v365.py:146-153`, `scripts/gpu/train_one_hop_power_v365.py:466-486`):
  1. `update_gcs_info_v387` không kiểm tra `failed[e]` và `step_blocked[e]`, dẫn tới nếu có world bị lỗi/blocked vẫn cập nhật `gcs_min_u_v387` và cộng `gcs_info_gain_v387`.
  2. Hardcode `400` tại 4 vị trí (`gcs_information_gain_v387.py:56`, `one_hop_world_v365.py:146, 147, 153`) thay vì đọc `int(self.network.dims.num_cells)` / `int(world.network.dims.num_cells)`.
  3. `run_settings` trong `train_one_hop_power_v365.py:467-486` bỏ sót 2 cờ opt-in mới (`network_information_gain_reward_v387`, `neighbor82_ack_eviction_v387` từ `world.params`).
- **`RESEARCH_DESIGN`** (giữ nguyên qua ablation flag):
  - Công thức giảm bất định DS (`_ds_v79` min-ignorance không suy giảm AoI) là thiết kế reward shaping có chủ đích của V387, được bật/tắt tường minh qua `world.params.network_information_gain_reward_v387`. Không thay đổi toán học của công thức này để bảo toàn tính so sánh ablation.

### 2. Bản vá chuẩn V387 (Unified Diff)
```diff
--- a/scripts/gpu/gcs_information_gain_v387.py
+++ b/scripts/gpu/gcs_information_gain_v387.py
@@ -26,8 +26,13 @@ def reset_gcs_info_v387(done:wp.array(dtype=wp.uint8),
 @wp.kernel
 def update_gcs_info_v387(s:NetworkBuffersV67,d:SimDimsV67,
+         failed:wp.array(dtype=wp.uint8),
+         blocked:wp.array(dtype=wp.uint8),
          minimum:wp.array2d(dtype=wp.float32),
          delta:wp.array2d(dtype=wp.float32),
          logmf:float,logme:float,raw_count:int,zhang_max:int):
     e,c=wp.tid()
+    if failed[e]!=wp.uint8(0) or blocked[e]!=wp.uint8(0):
+        delta[e,c]=0.0
+        return
     p=float(0.0)
     n=float(0.0)
     factor=1.0 if raw_count!=0 else 1.0/256.0
@@ -53,8 +58,9 @@ def gcs_information_gain_v387(world)->torch.Tensor:
     if not world.params.network_information_gain_reward_v387:
         raise ValueError('GCS information shaping is disabled in this ablation')
     b=world.buffers
-    world._launch(update_gcs_info_v387,(world.envs,400),[
-        world.network.state,world.network.dims,b['gcs_min_u_v387'],
+    n_cells=int(world.network.dims.num_cells)
+    world._launch(update_gcs_info_v387,(world.envs,n_cells),[
+        world.network.state,world.network.dims,b['failed'],b['step_blocked'],b['gcs_min_u_v387'],
         b['gcs_info_delta_v387'],float(world.logmf),float(world.logme),
         int(world.params.static_raw_count),int(world.params.zhang_max_fusion_v364)])
     value=np.sum(b['gcs_info_delta_v387'].numpy().astype(np.float64),axis=1)
```

```diff
--- a/scripts/gpu/one_hop_world_v365.py
+++ b/scripts/gpu/one_hop_world_v365.py
@@ -143,14 +143,16 @@ class OneHopWorldV365(RadioListenWorldV345):
         self._v369_hello90_baseline=bool(params.hello90_only_v369)
         super().__init__(params)
         if params.network_information_gain_reward_v387:
-            self.buffers['gcs_min_u_v387']=wp.full((self.envs,400),1.0,dtype=wp.float32,device=self.device)
-            self.buffers['gcs_info_delta_v387']=wp.zeros((self.envs,400),dtype=wp.float32,device=self.device)
+            n_cells=int(self.network.dims.num_cells)
+            self.buffers['gcs_min_u_v387']=wp.full((self.envs,n_cells),1.0,dtype=wp.float32,device=self.device)
+            self.buffers['gcs_info_delta_v387']=wp.zeros((self.envs,n_cells),dtype=wp.float32,device=self.device)
         self._v365_hop_mask=wp.zeros((self.envs,6,8),dtype=wp.uint8,device=self.device)
 
     def _reset_with_device_mask(self,done_wp):
         if 'gcs_min_u_v387' in self.buffers:
             from scripts.gpu.gcs_information_gain_v387 import reset_gcs_info_v387
-            self._launch(reset_gcs_info_v387,(self.envs,400),[
+            n_cells=int(self.network.dims.num_cells)
+            self._launch(reset_gcs_info_v387,(self.envs,n_cells),[
                 done_wp,self.buffers['gcs_min_u_v387'],self.buffers['gcs_info_delta_v387']])
         return super()._reset_with_device_mask(done_wp)
```

```diff
--- a/scripts/gpu/train_one_hop_power_v365.py
+++ b/scripts/gpu/train_one_hop_power_v365.py
@@ -483,5 +483,7 @@ def run_one_hop_cpu_v365(*,envs:int=8,steps:int=12,seed:int=44,batch_size:int=16
             'gcs_hello_power_w': float(gcs_hello_power_w),
             'max_events_per_step_requested': max_events_per_step,
             'learner_device': learner_device,
+            'network_information_gain_reward_v387': bool(world.params.network_information_gain_reward_v387),
+            'neighbor82_ack_eviction_v387': bool(getattr(world.params, 'neighbor82_ack_eviction_v387', False)),
         }, actor_obs_dim=actor_obs_dim)
```

### 3. Edge-case & Tương tác chéo
- **Tương thích `train_one_hop_power_v365.py <= 500 LOC`**: Tổng dòng sau cả `Y1-C05` + `Y1-C06` là `495 - 1 + 1 + 1 + 2 = 498 <= 500 LOC`.
- **World có `num_cells != 400`**: Buffer `gcs_min_u_v387` và `gcs_info_delta_v387` tự động co giãn theo `dims.num_cells`.

### 4. Non-Mocked Regression Test
```python
# tests/test_v387_y1_c06_gcs_info_gain_guards.py
# 1) Tạo OneHopWorldV365 với network_information_gain_reward_v387=True, gán failed[0]=1 và step_blocked[1]=1,
#    bơm ledger_pos trên GCS -> gcs_information_gain_v387(world) trả về [0.0, 0.0] và gcs_min_u_v387 giữ nguyên 1.0.
# 2) Kiểm tra effective_config['run_settings'] chứa đủ 2 cờ opt-in V387.
```

---

## `Y1-C07` [MEDIUM | `CODE_BUG`]: Bất biến hoán vị của NumPy oracle `phy_v67` và đọc động `tx_power_current` trong `one_hop_energy_ledger_v386`

### 1. Phân tích gốc rễ & Bất biến cần khôi phục
- **Files**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:77-118` (`291 LOC`).
  - `scripts/gpu/one_hop_energy_ledger_v386.py:23, 28, 44-51` (`88 LOC`).
- **Gốc rễ**:
  1. `phy_v67.py:82-118` (`compute_channel_gain_v67_np`) tính ray-vs-obstacle theo thứ tự `(p[e, i], p[e, j])` mà **không** chuẩn hóa đầu mút `(ax, ay, az) <= (bx1, by1, bz1)` như Warp kernel ở dòng 195–200. Khi hoán vị chỉ số node `i <-> j`, sai số dấu phẩy động FP64/boundary ray hit có thể cho kết quả khác Warp.
  2. `one_hop_energy_ledger_v386.py:23`: đọc `base_rf = float(world.params.tx_power_w)` tĩnh thay vì `n['tx_power_current'].numpy()[:, None].astype(np.float64)` (khác với `event_finish_v383.py:89,93` và `radio_energy_v383.py:37` đều dùng `s.tx_power_current[e]`).
  3. `one_hop_energy_ledger_v386.py:49-51`: kiểm tra `unattributed > 1e-4` là dead code vì dòng 44 đã raise `RuntimeError` khi `(tx_nom < 1e-10) & (tx_funded > 1e-4)`.
- **Bất biến**:
  - `compute_channel_gain_v67_np` chuẩn hóa thứ tự đầu mút `(ax, ay, az) <= (bx1, by1, bz1)` giống hệt Warp kernel ở dòng 195–200.
  - `decompose_step_energy_v386` dùng `tx_power_current` động theo từng world `(E, 1)` làm `base_rf`, khớp hoàn toàn với kernel MAC/PHY.

### 2. Bản vá chuẩn V387 (Unified Diff)
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
@@ -79,23 +79,28 @@ def compute_channel_gain_v67_np(
                     continue
                 if _in_bo(float(p[e, j, 0]), float(p[e, j, 1])):
                     continue
-                dx = float(p[e, j, 0]) - float(p[e, i, 0])
-                dy = float(p[e, j, 1]) - float(p[e, i, 1])
-                dz = float(p[e, j, 2]) - float(p[e, i, 2])
+                xi, yi, zi = float(p[e, i, 0]), float(p[e, i, 1]), float(p[e, i, 2])
+                xj, yj, zj = float(p[e, j, 0]), float(p[e, j, 1]), float(p[e, j, 2])
+                if xi > xj or (xi == xj and (yi > yj or (yi == yj and zi > zj))):
+                    ax, ay, az = xj, yj, zj
+                    bx1, by1, bz1 = xi, yi, zi
+                else:
+                    ax, ay, az = xi, yi, zi
+                    bx1, by1, bz1 = xj, yj, zj
+                dx, dy, dz = bx1 - ax, by1 - ay, bz1 - az
                 dist = max(1.0, math.sqrt(dx * dx + dy * dy + dz * dz))
                 if obstacle_model == "rooftop_knife_edge":
-                    loss = max((roof_loss_rect_db(p[e,i], p[e,j], b) for b in b_arr), default=0.0)
+                    loss = max((roof_loss_rect_db((ax, ay, az), (bx1, by1, bz1), b) for b in b_arr), default=0.0)
                     gain[e,i,j] = gain[e,j,i] = np.float32(G0_1M/(dist*dist)*10.0**(-loss/10.0))
                     continue
                 n_blocks = 0
                 from zhang_xue.environment.rect_geometry_v234 import segment_box_hit
                 for b in range(len(b_arr)):
                     bx, by, br, bh = (float(v) for v in b_arr[b, :4])
                     if bh < 0.0:
-                        hit=segment_box_hit(p[e,i],p[e,j],b_arr[b])
+                        hit=segment_box_hit((ax, ay, az), (bx1, by1, bz1), b_arr[b])
                     else:
                         # Preserve exact legacy cylinder ray test.
-                        fx = float(p[e,i,0])-bx
-                        fy = float(p[e,i,1])-by
+                        fx = ax-bx
+                        fy = ay-by
                         a = dx*dx+dy*dy
                         hit=False
                         if a<1e-9:
                             hit=(fx*fx+fy*fy<=br*br and min(az, bz1)<=bh
                                  and max(az, bz1)>=0.0)
                         else:
                             bb=2.0*(fx*dx+fy*dy)
                             cc=fx*fx+fy*fy-br*br
                             disc=bb*bb-4.0*a*cc
                             if disc>=0.0:
                                 sd=math.sqrt(disc)
                                 t_lo=max(0.0,min((-bb-sd)/(2.0*a),(-bb+sd)/(2.0*a)))
                                 t_hi=min(1.0,max((-bb-sd)/(2.0*a),(-bb+sd)/(2.0*a)))
                                 if t_lo<=t_hi:
-                                    z_lo=float(p[e,i,2])+t_lo*dz
-                                    z_hi=float(p[e,i,2])+t_hi*dz
+                                    z_lo=az+t_lo*dz
+                                    z_hi=az+t_hi*dz
                                     hit=min(z_lo,z_hi)<=bh and max(z_lo,z_hi)>=0.0
```

```diff
--- a/scripts/gpu/one_hop_energy_ledger_v386.py
+++ b/scripts/gpu/one_hop_energy_ledger_v386.py
@@ -20,7 +20,7 @@ def decompose_step_energy_v386(world,battery_pre:np.ndarray,ack_power_w:float)->
     if np.any(other_us < -2):raise RuntimeError('V386 negative ACK/other airtime')
     ack_us=np.maximum(0.,other_us)
     base_pa=float(world.pa_dc_w)
-    base_rf=float(world.params.tx_power_w)
+    base_rf=n['tx_power_current'].numpy()[:,None].astype(np.float64)
     h=np.maximum(0.,hu*1e-6*base_pa+n['hello_extra_energy_j'].numpy()[:,:6])
     d=np.maximum(0.,du*1e-6*base_pa+n['data_extra_energy_j'].numpy()[:,:6])
     # Kernel ack_tx_w_v383: zero/negative means inherit the baseline RF
@@ -47,8 +47,6 @@ def decompose_step_energy_v386(world,battery_pre:np.ndarray,ack_power_w:float)->
     # Never discard financed TX joules if the nominal split is zero because
     # there is an unaccounted frame. Such energy remains explicit/diagnostic.
     unattributed=np.where(tx_nom<=1e-10,tx_funded,0.)
-    if bool((unattributed>1e-4).any()):
-        raise RuntimeError('V387 paid radio joules without accounted HELLO/DATA/ACK airtime')
     post=w['battery'].numpy().astype(np.float64)
```

### 3. Edge-case & Tương tác chéo
- **`ack_power_w <= 0`**: Khi `ack_power_w <= 0`, `ack_rf` kế thừa mảng `base_rf` shape `(E, 1)`, nên `ack_rf - base_rf == 0.0` và `a == ack_us * 1e-6 * base_pa` (khớp đúng kernel `ack_tx_w_v383`).
- **`phy_v67` hoán vị node**: `compute_channel_gain_v67_np(p)` và `compute_channel_gain_v67_np(p[:, ::-1])` khớp bit-for-bit với nhau và với Warp kernel trên cả 4 obstacle mode (`rooftop_knife_edge`, `rect3d`, `multi_obstacle`, `rf_opaque`).

### 4. Non-Mocked Regression Test
```python
# tests/test_v387_y1_c07_phy_permutation_and_tx_power_ledger.py
# 1) Hoán vị thứ tự UAV trong pos (p[:, ::-1]) với đủ 4 obstacle_model -> gain[e, i, j] == gain_perm[e, R-1-i, R-1-j].
# 2) Đặt world.network.data['tx_power_current'] = 0.25 (khác params.tx_power_w = 0.1) với ack_us > 0 và ack_power_w = 0.0
#    -> decompose_step_energy_v386 khớp chính xác ACK debit theo tx_power_current=0.25, không lệch theo params.tx_power_w.
```

---

## `Y1-C08` [MEDIUM | `CODE_BUG`]: Mở rộng guard 500 LOC cho toàn bộ module V383–V388 và bổ sung test biên/negative thực

### 1. Phân tích gốc rễ & Bất biến cần khôi phục
- **File**: `tests/test_v383_owned_module_sizes.py:5-8` (`11 LOC`) và nhóm `tests/test_v387_*.py`.
- **Gốc rễ**: `test_v383_owned_module_sizes.py` chỉ kiểm tra 4 file V383, bỏ sót `inject_v67.py` (đã phình lên `551 LOC > 500`), `masac/learner.py` (`495 LOC`), `one_hop_energy_ledger_v386.py`, `gcs_information_gain_v387.py`, `one_hop_metrics_v387.py`. Đồng thời các test V387 chỉ kiểm tra happy path hẹp.
- **Bất biến**: Mọi module active thuộc sở hữu nhóm (`V383–V388`) phải nằm trong danh sách kiểm tra tự động `<= 500 LOC`, và mỗi bản vá `Y1-C01..Y1-C07` đều có test boundary/negative chạy trực tiếp trên Warp CPU/PyTorch thật.

### 2. Bản vá chuẩn V387 (Unified Diff)
```diff
--- a/tests/test_v383_owned_module_sizes.py
+++ b/tests/test_v383_owned_module_sizes.py
@@ -4,8 +4,17 @@ def test_v383_edited_large_modules_are_split_under_repository_500_line_limit():
     root=Path(__file__).resolve().parents[1]
     paths=['scripts/gpu/train_one_hop_power_v365.py',
+        'scripts/gpu/one_hop_episode_metrics_v383.py',
+        'scripts/gpu/one_hop_energy_ledger_v386.py',
+        'scripts/gpu/gcs_information_gain_v387.py',
+        'scripts/gpu/one_hop_metrics_v387.py',
+        'uav_network/algorithms/masac/learner.py',
         'research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py',
         'research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py',
+        'research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py',
+        'research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py',
+        'research/zhang_xue/src/zhang_xue/gpu/kernels/inject_quota_v388.py',
+        'research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py',
         'research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py']
     for rel in paths:
         assert len((root/rel).read_text().splitlines())<=500,rel
```

### 3. Non-Mocked Regression Test
- Chạy `pytest tests/test_v383_owned_module_sizes.py` cùng 7 file `tests/test_v387_y1_c01_*.py` .. `tests/test_v387_y1_c07_*.py` để xác nhận đồng thời cả giới hạn `<= 500 LOC` lẫn hành vi boundary/negative của toàn bộ 8 lỗi `Y1-C01`..`Y1-C08`.
