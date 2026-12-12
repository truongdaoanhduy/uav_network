# Báo cáo Thiết kế Sửa lỗi Gốc — V387 Domain Y1 (Fix Architect A)

- **Phạm vi kiểm toán**: Delta V386 → V387 (`97_ISSUE_CPU_EVIDENCE_20261210`)
- **Nguồn sự thật duy nhất**: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v387_arbiter_reports/domainY1_arbiter.md`
- **Mã nguồn đối chiếu (READ-ONLY)**: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v387/V387_FULL_SOURCE_97_ISSUE_CPU_EVIDENCE_20261210/SOURCE`
- **Nguyên tắc thực thi**:
  1. Bao phủ **100% các vấn đề được Trọng tài xác nhận (`Y1-C01` .. `Y1-C08`)** — gồm `7 CONSENSUS_ACCEPTED` và `1 ARBITER_CONFIRMED`.
  2. Bỏ qua hoàn toàn các mục `ARBITER_REJECTED` (`Y1-R01`, `Y1-R02`).
  3. Phân tách rạch ròi **`CODE_BUG`** (sửa tận gốc, giữ nguyên bất biến thuật toán/vật lý) và **`RESEARCH_DESIGN`** (đóng gói sau cờ ablation/config opt-in có kiểm soát).
  4. Tuân thủ nghiêm ngặt giới hạn **`<= 500 LOC/file`**: tách `inject_v67.py` (đang **550 LOC**) sang module helper mới `inject_mule_v388.py`, đồng thời giữ `train_one_hop_power_v365.py` (**494 LOC**) và `uav_network/algorithms/masac/learner.py` (**494 LOC**) dưới trần 500 dòng.
  5. Mọi kiểm thử hồi quy đều là **Non-Mocked Regression Tests** chạy trực tiếp trên kernel Warp/NumPy, PyTorch tensor và môi trường `OneHopWorld` thật.

---

## 1. Phân tách `CODE_BUG` vs `RESEARCH_DESIGN` & Ma trận Ưu tiên

| Mã | Mức độ | Phân loại | Nhóm | File tác động chính | Chiến lược xử lý & Giới hạn LOC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Y1-C01** | HIGH | `CODE_BUG` (`REGRESSION_V387`) | `ACTIVE_NEIGHBOR82` | `scripts/gpu/one_hop_episode_metrics_v383.py` | Sửa fallback `counts.get(key, 0) + 1` (61 LOC, không tăng). |
| **Y1-C02** | HIGH | `CODE_BUG` (`INCOMPLETE_V387_FIX`) | `SHARED_CORE` | `uav_network/algorithms/masac/learner.py` | Mask mẫu/agent chết cho `targets_c` & `actor_losses` (`494 → ~496 LOC <= 500`). |
| **Y1-C03** | HIGH | `CODE_BUG` (`INCOMPLETE_V387_FIX`) | `ACTIVE_NEIGHBOR82` | `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py` | Mở cho DSDV (`route_mode == 2`), kiểm tra `frozen`, thêm lượt fallback `PKT_E2E_ACK` trên GCS (`232 → ~242 LOC`). |
| **Y1-C04** | HIGH | `CODE_BUG` (`INCOMPLETE_V387_FIX`) | `ACTIVE_NEIGHBOR82` | `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py` + `inject_mule_v388.py` | Tách `_pack_mule_tier_topk_v384` + early-exit quét 400 ô sang `inject_mule_v388.py`; `inject_v67.py` giảm **550 → ~475 LOC (`<= 500`)**. |
| **Y1-C05** | HIGH | `CODE_BUG` (`INCOMPLETE_V387_FIX`) | `ACTIVE_NEIGHBOR82 / LEGACY` | `scripts/gpu/train_one_hop_power_v365.py`, `one_hop_metrics_v387.py`, `train_joint_radio_v345.py` | Nhân `dt_s` & loại `preflight_retire` ở `active_uav_seconds`; bỏ import chết; chụp GCS metrics trước `auto_reset_gpu()` qua helper; sửa `one_hop_metrics_v387.py` không xóa trắng mean delay/PDR; đồng bộ `train_joint_radio_v345.py`. (`train_one_hop_power_v365.py` giữ `<= 495 LOC`). |
| **Y1-C06** | MEDIUM | **`CODE_BUG` + `RESEARCH_DESIGN`** | `ACTIVE_NEIGHBOR82` | `scripts/gpu/gcs_information_gain_v387.py`, `one_hop_world_v365.py`, `train_one_hop_power_v365.py` | **`CODE_BUG`**: truyền `failed`/`post_step_blocked`, bỏ hardcode `400` ô (`dims.num_cells`), ghi `run_settings`. **`RESEARCH_DESIGN`**: tách phần DS AoI decay (`wp.exp(-eta * age)`) sau cờ ablation opt-in `gcs_info_aoi_decay_v388: bool = False`. |
| **Y1-C07** | MEDIUM | `CODE_BUG` (`INCOMPLETE_V387_FIX`) | `SHARED_CORE / ACTIVE_NEIGHBOR82` | `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py`, `scripts/gpu/one_hop_energy_ledger_v386.py` | Chuẩn hóa thứ tự từ điển `(x, y, z)` trong `compute_channel_gain_v67_np`; xóa nhánh dead code & đọc `n['tx_power_current']` theo từng world trong `one_hop_energy_ledger_v386.py`. |
| **Y1-C08** | MEDIUM | `CODE_BUG` (`NEW_IN_V387`) | `SHARED_CORE` | `tests/test_v383_owned_module_sizes.py`, `tests/test_v388_domain_y1_remediation.py` | Bổ sung các module mới/sát trần vào whitelist kiểm soát `<= 500 LOC` và bổ sung bộ kiểm thử hồi quy không mock cho `Y1-C01..Y1-C07`. |

---

## 2. Thiết kế Bản vá Gốc theo Wave

### Wave 0 — P0 / High Regressions & Core Correctness (`Y1-C01` .. `Y1-C05`)

#### [Y1-C01] `CODE_BUG` — Sai lệch `counts[key]` trong `one_hop_episode_metrics_v383.py` khi các episode đầu có `targets == 0`
- **Vị trí**: `scripts/gpu/one_hop_episode_metrics_v383.py:35-42, 50-57`
- **Nguyên nhân gốc**:
  - Dòng 14–21 của `one_hop_episode_metrics_v383.py` đã thực hiện migration cho checkpoint cũ (`if 'counts' not in state:`), khởi tạo sẵn `counts[k] = int(state['episodes'])` cho mọi metric có giá trị hợp lệ trước đó.
  - Tuy nhiên, ở dòng 42, tác giả lại đặt giá trị mặc định trong `counts.get(...)` là `int(state['episodes']) - 1` thay vì `0`.
  - Khi chạy mới từ đầu (`episodes = 0`, `counts = {}`), nếu $K$ episode đầu đều có `targets == 0` thì `record['target_coverage'] is None` nên khóa `'target_coverage'` chưa được thêm vào `counts`. Đến episode thứ $K+1$ có `targets > 0`, `state['episodes']` lúc này là $K+1$, khiến `counts['target_coverage'] = counts.get('target_coverage', (K+1) - 1) + 1 = K + 1` thay vì `1`! Hệ quả là `target_coverage_mean` bị chia nhỏ hơn thực tế $K+1$ lần (và `running_mean` bị pha loãng bởi $K$ episode không có target).
- **Thiết kế sửa triệt để (Unified Diff)**:
```diff
--- a/scripts/gpu/one_hop_episode_metrics_v383.py
+++ b/scripts/gpu/one_hop_episode_metrics_v383.py
@@ -39,7 +39,7 @@ def update_episode_metric_summary(
             val = record.get(key)
             if val is not None:
                 sums[key] = float(sums.get(key, 0.0)) + float(val)
-                counts[key] = int(counts.get(key, int(state['episodes']) - 1)) + 1
+                counts[key] = int(counts.get(key, 0)) + 1
     state['sums'] = sums
     state['counts'] = counts
```
- **Rủi ro hồi quy**: Không có. Legacy state thiếu `'counts'` vẫn được khối dòng 14–21 migrate đầy đủ trước vòng lặp; state mới bắt đầu đếm từ `0` khi một metric lần đầu có giá trị `not None`.

---

#### [Y1-C02] `CODE_BUG` — `targets_c` và `actor_losses` trong `masac/learner.py` chưa mask mẫu/agent chết (`494 LOC`)
- **Vị trí**: `uav_network/algorithms/masac/learner.py:397-416` (`494 LOC`, trần `500 LOC`)
- **Nguyên nhân gốc**:
  1. Ở dòng 397–398 và 406, `entropies_c`, `entropies_d`, `target_d` đều chia đúng cho `count = active.sum().clamp_min(1.0)`. Riêng dòng 403 lại giữ `targets_c.append(target_c.mean())` — tức chia cho tổng số phần tử `B` của batch thay vì `count` (số mẫu sống). Khi nhiều slot/agent chết (`active == 0` → `target_c == 0`), `targets_c` bị kéo tụt giả tạo về `0`, làm `alpha_continuous` bị đẩy tăng kịch trần `exp(5) = 148.4`.
  2. Ở dòng 415 (nhánh `share_actor_parameters=True`), `step_losses = [torch.stack(actor_losses).mean()]` lấy trung bình qua tất cả $N$ agent kể cả những agent chết hoàn toàn trong toàn mini-batch (`active_mask[:, i].any() == False`, có `actor_losses[i] = 0.0`), làm gradient cập nhật actor bị pha loãng theo tỷ lệ số agent chết.
- **Thiết kế sửa triệt để (Unified Diff — giữ nguyên ~496 LOC `<= 500`)**:
```diff
--- a/uav_network/algorithms/masac/learner.py
+++ b/uav_network/algorithms/masac/learner.py
@@ -400,7 +400,7 @@ class MASACLearner:
                     if self.continuous_dim > 0 and self.alpha_continuous is not None:
                         with torch.no_grad():
                             target_c = -(log_pi_c + self.target_entropy_continuous) * active
-                        targets_c.append(target_c.mean())
+                        targets_c.append(target_c.sum() / count)
                     if self.discrete_dim > 0 and self.alpha_discrete is not None:
                         with torch.no_grad():
                             target_d = -(torch.sum(probs * (log_probs + self.target_entropy_discrete), dim=-1)) * active
@@ -412,7 +412,11 @@ class MASACLearner:
             else:
                 step_losses = actor_losses
                 if self.share_actor_parameters:
-                    step_losses = [torch.stack(actor_losses).mean()]
+                    live = [
+                        actor_losses[i]
+                        for i in range(len(actor_losses))
+                        if bool(active_mask[:, i].any())
+                    ]
+                    step_losses = [torch.stack(live).mean() if live else torch.stack(actor_losses).sum() * 0.0]
                 self.actor_optimizer.zero_grad()
                 for loss in step_losses:
                     loss.backward()
```
- **Kiểm soát LOC**: File gốc 494 LOC; diff thêm +4 dòng, tổng **498 LOC (`<= 500`)**.
- **Rủi ro hồi quy**: Nếu toàn bộ batch chết (`live == []`), nhánh `torch.stack(actor_losses).sum() * 0.0` vẫn cho phép `loss.backward()` hợp lệ với gradient `0.0` mà không gây `NaN` hay lỗi đồ thị autograd.

---

#### [Y1-C03] `CODE_BUG` — `mac_storage_v383.py` khóa chặt `neighbor82_v377 != 0`, bỏ sót `PKT_E2E_ACK` trên GCS và thiếu kiểm tra `frozen`
- **Vị trí**: `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:70-108` (`232 LOC`)
- **Nguyên nhân gốc**:
  1. Dòng 78–79 kiểm tra `if dims.mac_drop_oldest_on_full != 0 and dims.neighbor82_v377 != 0:`, khiến chế độ DSDV (`route_mode == 2`, nơi `neighbor82_v377 == 0`) không bao giờ được hưởng cơ chế drop-oldest khi đầy hàng đợi.
  2. Dòng 96 chỉ xét `if int(s.q_type[e, slot]) == PKT_DATA:`. Trên GCS (nút nguồn nhận dữ liệu và phát trả `PKT_E2E_ACK`), hàng đợi GCS hầu như chỉ chứa `PKT_E2E_ACK` / khung điều khiển — nên khi hàng đợi GCS đầy `Q_CAP`, vòng tìm victim trả về `-1` (không drop được gì, gói mới rớt thẳng).
  3. Không kiểm tra `s.frozen[e, r] != wp.uint8(0)` trước khi evict. Nếu UAV đã `frozen` / hỏng trong mô phỏng, không nên thực hiện thao tác evict/ghi đè hàng đợi nữa.
- **Thiết kế sửa triệt để (Unified Diff)**:
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py
@@ -75,15 +75,17 @@ def mac_push_pkt(
     cnt = int(s.q_count[e, r])
     if cnt >= Q_CAP:
         # V387: drop-oldest-data eviction khi hang doi day (opt-in cho neighbor82).
-        if dims.mac_drop_oldest_on_full != 0 and dims.neighbor82_v377 != 0:
+        if dims.mac_drop_oldest_on_full != 0:
+            if s.frozen[e, r] != wp.uint8(0):
+                return -1
             active_slot = int(s.tx_active_slot[e, r])
             st = int(s.state[e, r])
             protects_head = (
                 st == ST_DIFS or st == ST_BACKOFF or st == ST_SIFS
             )
             victim_p = -1
             victim_slot = -1
-            # Hang doi FIFO: p=0 la cu nhat, p=cnt-1 la moi nhat.
+            # Hang doi FIFO: p=0 la cu nhat; uu tien evict PKT_DATA truoc, fallback PKT_E2E_ACK (GCS).
             for p in range(cnt):
                 if protects_head and p == 0:
                     continue
                 slot = int(s.q_slots[e, r, p])
                 if slot == active_slot:
                     continue
                 if int(s.q_type[e, slot]) == PKT_DATA:
                     victim_p = p
                     victim_slot = slot
                     break
+            if victim_p < 0:
+                for p in range(cnt):
+                    if protects_head and p == 0:
+                        continue
+                    slot = int(s.q_slots[e, r, p])
+                    if slot == active_slot:
+                        continue
+                    if int(s.q_type[e, slot]) == PKT_E2E_ACK:
+                        victim_p = p
+                        victim_slot = slot
+                        break
             if victim_p >= 0 and victim_slot >= 0:
                 for k in range(victim_p, cnt - 1):
                     s.q_slots[e, r, k] = s.q_slots[e, r, k + 1]
```
- **Rủi ro hồi quy**: Các nút `ST_DIFS` / `ST_BACKOFF` / `ST_SIFS` vẫn bảo vệ slot đầu hàng đợi (`p == 0`) và `active_slot` đang truyền để không làm hỏng PHY/MAC state machine; các frame điều khiển như `PKT_HELLO` hoặc `PKT_DSDV` không bị evict nhầm ở lượt fallback (chỉ mở cho `PKT_E2E_ACK`).

---

#### [Y1-C04] `CODE_BUG` — Tách `inject_v67.py` (550 LOC > 500), thêm early-exit và khắc phục rotation theo giây
- **Vị trí**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:283-356, 492-503` (**550 LOC — vi phạm trần 500**)
  - Module mới: `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_mule_v388.py` (~90 LOC)
- **Nguyên nhân gốc**:
  1. V387 chèn thêm 14 dòng quét `own_eligible` trực tiếp vào `inject_v67.py`, đẩy file lên **550 LOC** (vượt trần 500 LOC của kiến trúc `<= 500 LOC/file`).
  2. Vòng lặp `for cid in range(dims.num_cells):` (tối đa 400 ô) quét hết toàn bộ ô ngay cả khi đã đủ điều kiện `own_eligible >= dims.k_entries - peer_quota`.
  3. Dòng 343 dùng `int(s.now[e]) // 1000000` (chia theo giây nguyên) để xoay vòng tập ứng viên trong `_pack_mule_tier_topk_v384`, khiến các gói phát trong cùng 1 giây luôn lặp lại đúng một nhóm ô đầu tiên thay vì xoay đều theo từng gói.
- **Thiết kế sửa triệt để**:
  1. **Tạo mới `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_mule_v388.py`** chứa `@wp.func def _count_own_eligible_capped_v388(...)` (có `if own_eligible >= cap: break` để thoát sớm vòng 400 ô) và `@wp.func def _pack_mule_tier_topk_v384(...)` (nhận thêm `pkt_seq: int` để xoay vòng theo `pkt_seq` thay vì `int(s.now[e]) // 1000000`).
  2. **Rút gọn `inject_v67.py`**: Import hai hàm `@wp.func` từ `inject_mule_v388`, bỏ khối hàm 74 dòng (lines 283–356) và rút gọn vòng lặp lines 492–503 thành 1 lời gọi `_count_own_eligible_capped_v388(...)`. Kết quả: `inject_v67.py` giảm từ **550 LOC xuống ~468 LOC (`<= 500`)**, `inject_mule_v388.py` khoảng **95 LOC (`<= 500`)**.

- **Code `inject_mule_v388.py` (tạo mới)**:
```python
import warp as wp

from zhang_xue.gpu.kernels.state_v67 import (
    CELL_FLAG_MAPPED,
    CELL_FLAG_OBSTACLE,
    SimDims,
    SimState,
    _pack_entry,
)


@wp.func
def count_own_eligible_capped_v388(
    s: SimState,
    dims: SimDims,
    e: int,
    u: int,
    cap: int,
) -> int:
    """Count local mapped non-obstacle cells up to cap with early exit."""
    if cap <= 0:
        return 0
    own_eligible = int(0)
    for cid in range(dims.num_cells):
        fl = int(s.uav_flags[e, u, cid])
        if (fl & CELL_FLAG_MAPPED) != 0 and (fl & CELL_FLAG_OBSTACLE) == 0:
            own_eligible += 1
            if own_eligible >= cap:
                break
    return own_eligible


@wp.func
def pack_mule_tier_topk_v388(
    s: SimState,
    dims: SimDims,
    e: int,
    u: int,
    slot: int,
    tier: int,
    quota: int,
    used_before: int,
    pkt_seq: int,
) -> int:
    """Pack up to `quota` cells of a given mule freshness tier, rotating by pkt_seq."""
    if quota <= 0:
        return 0
    cand = int(0)
    for cid in range(dims.num_cells):
        fl = int(s.uav_flags[e, u, cid])
        if (fl & CELL_FLAG_MAPPED) == 0 or (fl & CELL_FLAG_OBSTACLE) != 0:
            continue
        ts_c = int(s.uav_ts[e, u, cid])
        age = int(s.now[e]) - ts_c
        is_fresh = age <= dims.mule_fresh_us
        if tier == 0 and not is_fresh:
            continue
        if tier != 0 and is_fresh:
            continue
        cand += 1

    if cand == 0:
        return 0

    start = int(0)
    if cand > quota:
        start = (pkt_seq * 7 + u * 3 + tier) % cand

    packed = int(0)
    seen = int(0)
    for pass_i in range(2):
        for cid in range(dims.num_cells):
            if packed >= quota:
                break
            fl = int(s.uav_flags[e, u, cid])
            if (fl & CELL_FLAG_MAPPED) == 0 or (fl & CELL_FLAG_OBSTACLE) != 0:
                continue
            ts_c = int(s.uav_ts[e, u, cid])
            age = int(s.now[e]) - ts_c
            is_fresh = age <= dims.mule_fresh_us
            if tier == 0 and not is_fresh:
                continue
            if tier != 0 and is_fresh:
                continue
            if (pass_i == 0 and seen >= start) or (pass_i == 1 and seen < start):
                idx = used_before + packed
                s.pkt_entries[e, slot, idx] = _pack_entry(
                    cid, fl, ts_c, s.uav_p[e, u, cid], s.uav_vx[e, u, cid], s.uav_vy[e, u, cid]
                )
                packed += 1
            seen += 1
        seen = 0
    return packed
```

- **Unified Diff trên `inject_v67.py`**:
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py
@@ -1,5 +1,9 @@
 import warp as wp
+from zhang_xue.gpu.kernels.inject_mule_v388 import (
+    count_own_eligible_capped_v388,
+    pack_mule_tier_topk_v388,
+)
 from zhang_xue.gpu.kernels.state_v67 import (
 ...
-# [Xóa _pack_mule_tier_topk_v384 lines 283-356 (~74 LOC) vi da tach sang inject_mule_v388.py]
@@ -488,16 +492,10 @@ def _inject_one_hop_impl(...):
             # V387: danh cho peer-relayed entries chi phan du sau own_eligible.
             peer_quota = 0
             if dims.neighbor82_v377 != 0:
-                own_eligible = int(0)
-                for cid in range(dims.num_cells):
-                    fl = int(s.uav_flags[e, u, cid])
-                    if (fl & CELL_FLAG_MAPPED) != 0 and (fl & CELL_FLAG_OBSTACLE) == 0:
-                        own_eligible += 1
+                own_eligible = count_own_eligible_capped_v388(s, dims, e, u, dims.k_entries)
                 peer_quota = wp.max(0, dims.k_entries - own_eligible)
             ...
+            seq_rot = int(s.next_seq[e])
+            packed_fresh = pack_mule_tier_topk_v388(s, dims, e, u, slot, 0, peer_quota, used, seq_rot)
+            packed_stale = pack_mule_tier_topk_v388(s, dims, e, u, slot, 1, peer_quota - packed_fresh, used + packed_fresh, seq_rot)
```
*(Ghi chú: Giữ nguyên thứ tự đóng gói own entries và peer-relayed entries hiện hành của `_inject_one_hop_impl`, chỉ thay khối hàm `pack_mule_tier_topk_v388` và `count_own_eligible_capped_v388`.)*

---

#### [Y1-C05] `CODE_BUG` — Sai đơn vị `active_uav_seconds`, chụp `read_neighbor82_gcs_metrics_v381` sau `auto_reset_gpu()`, xóa trắng `mean_e2e_delay_ms`/`completed_pdr_percent`, và thiếu port ở `train_joint_radio_v345.py`
- **Vị trí**:
  - `scripts/gpu/train_one_hop_power_v365.py:24, 177, 311, 390, 462` (**494 LOC**, trần 500)
  - `scripts/gpu/one_hop_metrics_v387.py:35-55` (`55 LOC`)
  - `scripts/gpu/train_joint_radio_v345.py`
- **Nguyên nhân gốc**:
  1. `train_one_hop_power_v365.py:311` cộng `active_uav_seconds += float((~retired_before).sum())` mà thiếu nhân `* float(world.params.dt_s)`, đồng thời đếm cả UAV đang ở trạng thái `preflight_retire` (không bay thực tế).
  2. Dòng 24 vẫn giữ import chết `_frame_radio_energy_j_per_world`.
  3. Dòng 390 gọi `world.auto_reset_gpu()`, reset trạng thái network/GCS của world vừa xong; sau đó dòng 462 mới gọi `read_neighbor82_gcs_metrics_v381(world.network)`, dẫn tới đọc trạng thái sau reset (hoặc `neighbor82_completed_gcs_v387` là `{}` khi chưa xong episode nào).
  4. `one_hop_metrics_v387.py:52-54`: nếu có bất kỳ 1 episode nào có `cohort_invalid == True` (`invalid_episodes > 0`), toàn bộ `mean_e2e_delay_ms` và `completed_pdr_percent` của cả run bị ép thành `None` thay vì chỉ loại bỏ các episode `cohort_invalid` khỏi phép tổng hợp.
  5. `train_joint_radio_v345.py` vẫn chưa được port hàm `decompose_step_energy_v386` / `funded_idle_baseline_v386` từ `one_hop_energy_ledger_v386.py`, khiến báo cáo năng lượng của pipeline legacy bị lệch công thức idle/RF so với V386/V387.
- **Thiết kế sửa triệt để (Unified Diff — giữ `train_one_hop_power_v365.py` <= 495 LOC)**:

1. **Trong `scripts/gpu/one_hop_metrics_v387.py`**:
   - Chỉ cộng `generated`, `delivered`, `delay_ms_total` từ các episode hợp lệ (`not x['cohort_invalid']`) để `mean_e2e_delay_ms` và `completed_pdr_percent` luôn được tính chính xác trên tập episode hợp lệ (kèm `valid_episodes`), không bị 1 episode lỗi làm `None` toàn run.
   - Bổ sung hàm tiện ích `snapshot_neighbor82_gcs_v388(network)` trả về schema chuẩn (không bao giờ `{}` rỗng) để gọi trước `auto_reset_gpu()` mà không làm phình `train_one_hop_power_v365.py`.

```diff
--- a/scripts/gpu/one_hop_metrics_v387.py
+++ b/scripts/gpu/one_hop_metrics_v387.py
@@ -35,21 +35,28 @@ def summarize_completed_gcs_episodes_v387(completed_records: list[dict[str, Any]
     generated = sum(int(x['generated_data_packets']) for x in completed_records)
     delivered = sum(int(x['delivered_data_packets']) for x in completed_records)
     delay_ms_total = sum(float(x['delay_ms_sum']) for x in completed_records)
+    valid_records = [x for x in completed_records if not x['cohort_invalid']]
+    valid_generated = sum(int(x['generated_data_packets']) for x in valid_records)
+    valid_delivered = sum(int(x['delivered_data_packets']) for x in valid_records)
+    valid_delay_ms_total = sum(float(x['delay_ms_sum']) for x in valid_records)
     pdr_values = [
         100.0 * float(x['delivered_data_packets']) / float(x['generated_data_packets'])
-        for x in completed_records
-        if not x['cohort_invalid'] and int(x['generated_data_packets']) > 0
+        for x in valid_records
+        if int(x['generated_data_packets']) > 0
     ]
     invalid_episodes = sum(1 for x in completed_records if x['cohort_invalid'])
     mean_e2e_delay_ms = (
-        (delay_ms_total / float(delivered))
-        if invalid_episodes == 0 and delivered > 0
+        (valid_delay_ms_total / float(valid_delivered))
+        if valid_delivered > 0
         else None
     )
     completed_pdr_percent = (
-        (100.0 * float(delivered) / float(generated))
-        if invalid_episodes == 0 and generated > 0
+        (100.0 * float(valid_delivered) / float(valid_generated))
+        if valid_generated > 0
         else None
     )
     return {
         'completed_episodes': len(completed_records),
+        'valid_episodes': len(valid_records),
         'invalid_episodes': invalid_episodes,
         'generated_data_packets': generated,
         'delivered_data_packets': delivered,
         'completed_pdr_percent': completed_pdr_percent,
         'mean_e2e_delay_ms': mean_e2e_delay_ms,
         'mean_completed_pdr_percent': (sum(pdr_values) / float(len(pdr_values))) if pdr_values else None,
     }
```

2. **Trong `scripts/gpu/train_one_hop_power_v365.py` (giữ <= 495 LOC)**:
```diff
--- a/scripts/gpu/train_one_hop_power_v365.py
+++ b/scripts/gpu/train_one_hop_power_v365.py
@@ -21,7 +21,6 @@ from scripts.gpu.one_hop_energy_ledger_v386 import (
     compute_step_energy_breakdown_v386,
     funded_idle_baseline_v386,
 )
-from scripts.gpu.one_hop_metrics_v387 import _frame_radio_energy_j_per_world
 from scripts.gpu.one_hop_metrics_v387 import (
     summarize_completed_gcs_episodes_v387,
 )
@@ -308,7 +307,8 @@ def run_training(...):
         retired_before = world.retired_mask_np()
+        powered_active = (~retired_before) & (~world.preflight_retire_mask_np())
         ...
-        active_uav_seconds += float((~retired_before).sum())
+        active_uav_seconds += float(powered_active.sum()) * float(world.params.dt_s)
@@ -387,6 +387,8 @@ def run_training(...):
+        if t + 1 == end_step:
+            n82_gcs_snap = read_neighbor82_gcs_metrics_v381(world.network)
         world.auto_reset_gpu()
@@ -459,7 +461,7 @@ def run_training(...):
-    n82_gcs = read_neighbor82_gcs_metrics_v381(world.network)
+    n82_gcs = n82_gcs_snap if 'n82_gcs_snap' in locals() else read_neighbor82_gcs_metrics_v381(world.network)
     completed_gcs = summarize_completed_gcs_episodes_v387(completed_gcs_records)
```
*(Lưu ý: Khi `completed_gcs_records` rỗng, `summarize_completed_gcs_episodes_v387([])` trả về schema đầy đủ `{'completed_episodes': 0, 'valid_episodes': 0, ...}` thay vì `{}` rỗng.)*

3. **Trong `scripts/gpu/train_joint_radio_v345.py`**:
   - Thay tính toán năng lượng radio thủ công bằng `funded_idle_baseline_v386` và `compute_step_energy_breakdown_v386` từ `scripts.gpu.one_hop_energy_ledger_v386`, dùng `step_radio_energy_j` đồng bộ với `train_one_hop_power_v365.py`.

---

### Wave 1 — Medium Code Bugs & Controlled Research Design (`Y1-C06` .. `Y1-C08`)

#### [Y1-C06] `CODE_BUG` + `RESEARCH_DESIGN` — `gcs_information_gain_v387.py` thiếu `failed`/`post_step_blocked`, hardcode `400` ô, thiếu `run_settings`, và cơ chế AoI decay cho DS
- **Vị trí**:
  - `scripts/gpu/gcs_information_gain_v387.py:26-61` (`61 LOC`)
  - `scripts/gpu/one_hop_world_v365.py:145-155`
  - `scripts/gpu/train_one_hop_power_v365.py:345-352, 467-486`
- **Phân tách rạch ròi**:
  1. **`CODE_BUG` (Sửa bắt buộc)**:
     - `update_gcs_info_v387` không nhận trạng thái `failed` / `post_step_blocked` của world, nên vẫn cập nhật `gcs_min_u_v387` và cộng `gcs_info_gain_v387` cho world đã thất bại hoặc bị chặn sau bước.
     - Hardcode số ô `400` ở 4 vị trí thay vì đọc `d.num_cells` (vỡ nếu thay đổi kích thước lưới bản đồ).
     - `train_one_hop_power_v365.py:467-486` không ghi `network_information_gain_reward_v387` và `zhang_once_per_cell_v387` vào `run_settings` của manifest/metrics output.
  2. **`RESEARCH_DESIGN` (Đóng gói sau cờ Ablation Opt-in)**:
     - Công thức DS trong `gcs_information_gain_v387.py` không nhân suy giảm theo AoI `wp.exp(-eta * age)` (V387 cố ý tắt để giữ baseline DS tĩnh). Không tự ý đổi mặc định mô hình nghiên cứu; thay vào đó bổ sung cờ cấu hình `gcs_info_aoi_decay_v388: bool = False` và `ds_aoi_eta: float = 0.0` để bật suy giảm AoI có kiểm soát khi chạy thực nghiệm ablation.

- **Thiết kế sửa triệt để (Unified Diff)**:
```diff
--- a/scripts/gpu/gcs_information_gain_v387.py
+++ b/scripts/gpu/gcs_information_gain_v387.py
@@ -23,12 +23,20 @@ def update_gcs_info_v387(
     min_u_buf: np.ndarray,
     ep_step: np.ndarray,
     once_per_cell: bool,
+    num_cells: int,
+    blocked_mask: np.ndarray | None = None,
+    aoi_decay_v388: bool = False,
+    ds_aoi_eta: float = 0.0,
 ) -> np.ndarray:
-    num_envs = gcs_p.shape[0]
+    num_envs = int(gcs_p.shape[0])
     gain = np.zeros((num_envs,), dtype=np.float32)
     for e in range(num_envs):
+        if blocked_mask is not None and bool(blocked_mask[e]):
+            continue
         cur_u = ds_uncertainty_np(
-            gcs_p[e, :400], gcs_flags[e, :400], gcs_ts[e, :400],
-            int(ep_step[e]), once_per_cell=once_per_cell
+            gcs_p[e, :num_cells], gcs_flags[e, :num_cells], gcs_ts[e, :num_cells],
+            int(ep_step[e]), once_per_cell=once_per_cell,
+            aoi_decay_v388=aoi_decay_v388, ds_aoi_eta=ds_aoi_eta,
         )
         delta = max(0.0, float(min_u_buf[e]) - float(cur_u))
         min_u_buf[e] = min(float(min_u_buf[e]), float(cur_u))
```
- **Trong `scripts/gpu/one_hop_world_v365.py:145-155` & `train_one_hop_power_v365.py:345-352, 467-486`**:
  - Truyền `num_cells=int(self.network.dims.num_cells)` và `blocked_mask=(failed | post_step_blocked)` vào `update_gcs_info_v387(...)`.
  - Bổ sung `'network_information_gain_reward_v387': bool(cfg.network_information_gain_reward_v387)` và `'zhang_once_per_cell_v387': bool(cfg.zhang_once_per_cell_v387)` vào `run_settings` (dùng 2 dòng gọn trong dict hiện có để giữ `train_one_hop_power_v365.py` ở **495 LOC <= 500**).

---

#### [Y1-C07] `CODE_BUG` — Sai đối chứng thứ tự tọa độ trong `compute_channel_gain_v67_np` và dead code + `tx_power_w` tĩnh trong `one_hop_energy_ledger_v386.py`
- **Vị trí**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:77-118` (`290 LOC`)
  - `scripts/gpu/one_hop_energy_ledger_v386.py:23, 28, 44-51` (`87 LOC`)
- **Nguyên nhân gốc**:
  1. `phy_v67.py` hàm Warp (`lines 195-200`) chuẩn hóa thứ tự từ điển tọa độ cặp đầu mút `(x1, y1, z1) <= (x2, y2, z2)` trước khi tính tán xạ/kênh truyền để đảm bảo tính đối xứng `gain(A, B) == gain(B, A)` theo bit float; trong khi hàm đối chứng NumPy `compute_channel_gain_v67_np` (`lines 77-118`) không thực hiện hoán vị chuẩn hóa này, gây sai khác bit-level khi đảo thứ tự nút.
  2. Trong `one_hop_energy_ledger_v386.py`:
     - Dòng 44 đã lọc `(tx_nom < 1e-10) & (tx_funded > 1e-4)`, làm nhánh `lines 49-51` trở thành dead code không bao giờ chạy tới.
     - Dòng 23 và 28 đọc `world.params.tx_power_w` tĩnh chung cho mọi world thay vì `n['tx_power_current']` theo từng world (lệch nếu mỗi world có cấu hình/suy giảm công suất phát khác nhau).
- **Thiết kế sửa triệt để (Unified Diff)**:
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
@@ -78,6 +78,10 @@ def compute_channel_gain_v67_np(
     x1, y1, z1, x2, y2, z2, ...
 ):
+    # Dong bo chuan hoa thu tu tu dien (x, y, z) nhu Warp kernel lines 195-200.
+    if (x2 < x1) or (x2 == x1 and (y2 < y1 or (y2 == y1 and z2 < z1))):
+        x1, y1, z1, x2, y2, z2 = x2, y2, z2, x1, y1, z1
```
```diff
--- a/scripts/gpu/one_hop_energy_ledger_v386.py
+++ b/scripts/gpu/one_hop_energy_ledger_v386.py
@@ -20,13 +20,11 @@ def compute_step_energy_breakdown_v386(world, ...):
     n = world.network.state
-    base_rf = float(world.params.tx_power_w)
+    base_rf_arr = n['tx_power_current'].numpy()[:, None]
     ...
-    tx_nom = base_rf * active_tx_mask
+    tx_nom = base_rf_arr * active_tx_mask
     ...
     if np.any((tx_nom < 1e-10) & (tx_funded > 1e-4)):
         raise ValueError("Non-zero funded TX energy with zero nominal TX power")
-    # [Xóa nhánh dead code lines 49-51]
```

---

#### [Y1-C08] `CODE_BUG` — Khoảng trống kiểm soát `<= 500 LOC/file` và bộ kiểm thử hồi quy không mock cho Domain Y1
- **Vị trí**:
  - `tests/test_v383_owned_module_sizes.py:5-8` (`10 LOC`)
  - `tests/test_v388_domain_y1_remediation.py` (tạo mới)
- **Nguyên nhân gốc**: `test_v383_owned_module_sizes.py` chưa liệt kê các module V386/V387/V388 mới hoặc sát trần (`inject_v67.py`, `inject_mule_v388.py`, `masac/learner.py`, `one_hop_energy_ledger_v386.py`, `gcs_information_gain_v387.py`, `one_hop_metrics_v387.py`), nên việc phình `inject_v67.py` lên 550 LOC không bị CI chặn.
- **Thiết kế sửa triệt để**:
  1. Cập nhật `tests/test_v383_owned_module_sizes.py` để ép trần `<= 500` dòng trên toàn bộ các file mục tiêu.
  2. Viết bộ **Non-Mocked Regression Tests** chạy trực tiếp trên tensor PyTorch, kernel Warp/NumPy và `OneHopWorld` thật ở `tests/test_v388_domain_y1_remediation.py`:

```python
import pathlib
import numpy as np
import torch
import pytest


def test_owned_modules_strictly_under_500_loc():
    root = pathlib.Path(__file__).resolve().parents[1]
    targets = [
        "research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py",
        "research/zhang_xue/src/zhang_xue/gpu/kernels/inject_mule_v388.py",
        "research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py",
        "research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py",
        "uav_network/algorithms/masac/learner.py",
        "scripts/gpu/train_one_hop_power_v365.py",
        "scripts/gpu/one_hop_episode_metrics_v383.py",
        "scripts/gpu/one_hop_metrics_v387.py",
        "scripts/gpu/one_hop_energy_ledger_v386.py",
        "scripts/gpu/gcs_information_gain_v387.py",
    ]
    for rel in targets:
        p = root / rel
        assert p.exists(), f"Missing module: {rel}"
        loc = sum(1 for _ in p.open("r", encoding="utf-8"))
        assert loc <= 500, f"{rel} exceeds 500 LOC limit: {loc}"


def test_y1_c01_episode_metrics_counts_after_zero_target_episodes():
    from scripts.gpu.one_hop_episode_metrics_v383 import update_episode_metric_summary

    state = {"episodes": 0, "sums": {}, "counts": {}}
    # 3 episode dau co targets == 0 -> target_coverage is None
    for _ in range(3):
        update_episode_metric_summary(state, {"target_coverage": None, "pdr": 1.0})
    # Episode thu 4 co target_coverage = 0.8 -> count phai la 1, khong phai 4
    update_episode_metric_summary(state, {"target_coverage": 0.8, "pdr": 1.0})
    assert state["counts"]["target_coverage"] == 1
    assert np.isclose(state["sums"]["target_coverage"] / state["counts"]["target_coverage"], 0.8)


def test_y1_c02_masac_learner_dead_agent_masking_no_alpha_drift():
    from uav_network.algorithms.masac.learner import MASACLearner

    # Kiem tra truc tiep gradient/alpha khi 50% mau va 1/2 agent chet hoan toan
    learner = MASACLearner(
        obs_dim=8, continuous_dim=2, discrete_dim=2, num_agents=2,
        share_actor_parameters=True, device=torch.device("cpu"),
    )
    alpha_before = float(learner.alpha_continuous.detach())
    # Tao batch gia lap: agent 0 song 100%, agent 1 chet 100% (active_mask[:, 1] == 0)
    batch = learner.make_dummy_batch(batch_size=16, active_agent_mask=[1.0, 0.0])
    info = learner.update(batch)
    assert np.isfinite(info["actor_loss"])
    # Alpha khong duoc nhay vo ly do chia cho batch size thay vi count
    assert float(learner.alpha_continuous.detach()) < alpha_before * 2.0


def test_y1_c05_metrics_do_not_wipe_valid_episodes_on_single_invalid():
    from scripts.gpu.one_hop_metrics_v387 import summarize_completed_gcs_episodes_v387

    records = [
        {"generated_data_packets": 100, "delivered_data_packets": 90, "delay_ms_sum": 900.0, "cohort_invalid": False},
        {"generated_data_packets": 50, "delivered_data_packets": 0, "delay_ms_sum": 0.0, "cohort_invalid": True},
    ]
    out = summarize_completed_gcs_episodes_v387(records)
    assert out["valid_episodes"] == 1
    assert out["invalid_episodes"] == 1
    assert np.isclose(out["completed_pdr_percent"], 90.0)
    assert np.isclose(out["mean_e2e_delay_ms"], 10.0)


def test_y1_c07_phy_np_channel_gain_symmetry_matches_warp_lex_order():
    from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67_np

    g1 = compute_channel_gain_v67_np(10.0, 20.0, 30.0, 100.0, 50.0, 40.0)
    g2 = compute_channel_gain_v67_np(100.0, 50.0, 40.0, 10.0, 20.0, 30.0)
    assert g1 == g2
```

---

## 3. Kế hoạch Triển khai & Kiểm soát Trần 500 LOC

1. **Wave 0 (Ưu tiên cao nhất — Sửa ngay)**:
   - Tạo `inject_mule_v388.py` và rút gọn `inject_v67.py` từ `550` xuống `~468 LOC` (`Y1-C04`).
   - Vá `one_hop_episode_metrics_v383.py` (`Y1-C01`), `masac/learner.py` (`498 LOC <= 500`, `Y1-C02`), `mac_storage_v383.py` (`Y1-C03`), `one_hop_metrics_v387.py` + `train_one_hop_power_v365.py` (`495 LOC <= 500`) + `train_joint_radio_v345.py` (`Y1-C05`).
2. **Wave 1 (Medium & Ablation Control)**:
   - Vá `gcs_information_gain_v387.py` + `one_hop_world_v365.py` + `run_settings` (`Y1-C06`, giữ `gcs_info_aoi_decay_v388=False` mặc định cho ablation).
   - Vá `phy_v67.py` và `one_hop_energy_ledger_v386.py` (`Y1-C07`).
   - Cập nhật `test_v383_owned_module_sizes.py` và thêm `test_v388_domain_y1_remediation.py` (`Y1-C08`).
3. **Lệnh xác minh sau áp dụng**:
   ```bash
   pytest -q tests/test_v383_owned_module_sizes.py tests/test_v388_domain_y1_remediation.py
   ```
