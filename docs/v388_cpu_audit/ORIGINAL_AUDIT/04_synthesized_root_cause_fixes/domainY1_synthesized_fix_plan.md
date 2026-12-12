# KẾ HOẠCH SỬA LỖI HỢP NHẤT (DUAL-FIX SYNTHESIZED REMEDIATION PLAN) — V387 DOMAIN Y1 (DELTA AUDIT V386 → V387)

**Nguồn đối chiếu:**
- Báo cáo Trọng tài: `v387_arbiter_reports/domainY1_arbiter.md` (8 lỗi xác nhận: `Y1-C01` .. `Y1-C08`; loại trừ `Y1-R01`, `Y1-R02` `ARBITER_REJECTED`)
- Thiết kế sửa lỗi A: `v387_fix_reports/domainY1_fixA.md`
- Thiết kế sửa lỗi B: `v387_fix_reports/domainY1_fixB.md`
- Mã nguồn kiểm chứng xung đột (READ-ONLY): `V387_FULL_SOURCE_97_ISSUE_CPU_EVIDENCE_20261210/SOURCE`

---

## 1. PHÂN TÁCH 3 NHÓM HÀNH ĐỘNG (`CODE_BUG` vs. `RESEARCH_DESIGN` vs. `LEGACY`) & KIỂM SOÁT `<= 500 LOC/FILE`

### 1.1. Phân loại rạch ròi 3 nhóm

| Nhóm | Mã lỗi / Phạm vi | Mức độ | Quy tắc xử lý & Ràng buộc |
| :--- | :--- | :--- | :--- |
| **`CODE_BUG` (Wave 0 — P0 / High)** | `Y1-C01`, `Y1-C02`, `Y1-C03`, `Y1-C04`, `Y1-C05` | **HIGH** | Bắt buộc vá tận gốc trên các module active (`ACTIVE_NEIGHBOR82` & `SHARED_CORE`), khôi phục bất biến toán học/MAC/metrics và đưa 100% file về `<= 500 LOC`. |
| **`CODE_BUG` (Wave 1 — Medium)** | `Y1-C06` (guard `failed`/`step_blocked`, bỏ hardcode `400`, ghi `run_settings`), `Y1-C07`, `Y1-C08` | **MEDIUM** | Bắt buộc vá tận gốc trên Warp/NumPy oracle, energy ledger, và mở rộng whitelist `<= 500 LOC` + Non-Mocked Regression Tests. |
| **`RESEARCH_DESIGN` (Cờ Ablation Opt-in)** | `Y1-C06` (công thức DS info-gain tĩnh vs. AoI decay `wp.exp(-eta * age)`) | **MEDIUM** | **Không tự ý thay đổi hành vi mặc định V387** (`network_information_gain_reward_v387` giữ nguyên `_ds_v79` không AoI decay để bảo toàn đối chứng baseline). Nếu cần thử nghiệm AoI decay trên GCS info-gain, đóng gói sau cờ opt-in `gcs_info_aoi_decay_v388: bool = False`, `ds_aoi_eta: float = 0.0`. |
| **`LEGACY` (Ngoài vòng nóng Neighbor82/V387)** | `Y1-C05` nhánh `train_joint_radio_v345.py` & Vanilla baselines | **INFO / DEFERRED** | Các runner legacy đóng băng (`train_joint_radio_v345.py`, Vanilla) chưa port bộ `one_hop_energy_ledger_v386` / `one_hop_metrics_v387`. Giữ nguyên tách biệt để không gây nhiễu hotfix V387; chỉ port khi kích hoạt lại nhánh legacy. |

> **Loại trừ (`ARBITER_REJECTED`):** `Y1-R01` (`prod_*` bị xóa khi `auto_reset_gpu()` — sai, vì `metrics_v313.py` đọc mảng tích lũy không bị reset) và `Y1-R02` (lệch +1 LOC trong báo cáo Agent B) không đưa vào kế hoạch vá.

---

### 1.2. Bảng kiểm soát giới hạn `<= 500 LOC/file` (Baseline V387 → Sau khi vá V388)

| File Production | V387 LOC | Sau khi vá | Trạng thái & Chiến lược giữ `<= 500 LOC` |
| :--- | :---: | :---: | :--- |
| `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py` | **550** (**VI PHẠM**) | **~465** | **Khắc phục vi phạm (+50 LOC):** Tách `_pack_pending_entry_v276`, `_pack_mule_tier_topk_v384`, `_count_own_eligible_capped_v388` sang module mới `inject_quota_v388.py` (~98 LOC). |
| `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_quota_v388.py` *(mới)* | — | **~98** | An toàn (`<= 500`). |
| `uav_network/algorithms/masac/learner.py` | 494 | **~495** | An toàn sát trần (`<= 500`, chỉ +1 dòng ròng nhờ gộp `eligible` ra ngoài `if/else`). |
| `scripts/gpu/train_one_hop_power_v365.py` | 494 | **~498** | An toàn sát trần (`<= 500`, bỏ 1 import chết, thêm 1 dòng `preflight_retire_v383` + 1 dòng `n82_gcs_snap` + 2 dòng `run_settings`). |
| `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py` | 290 | ~297 | An toàn (`<= 500`). |
| `scripts/gpu/one_hop_world_v365.py` | 250 | ~251 | An toàn (`<= 500`). |
| `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py` | 232 | ~246 | An toàn (`<= 500`). |
| `scripts/gpu/one_hop_energy_ledger_v386.py` | 87 | ~85 | An toàn (`<= 500`, xóa 3 dòng dead code). |
| `scripts/gpu/one_hop_episode_metrics_v383.py` | 61 | 61 | An toàn (`<= 500`). |
| `scripts/gpu/gcs_information_gain_v387.py` | 61 | ~66 | An toàn (`<= 500`). |
| `scripts/gpu/one_hop_metrics_v387.py` | 55 | ~63 | An toàn (`<= 500`). |

---

## 2. ĐỐI CHIẾU FIX A vs. FIX B & QUYẾT ĐỊNH HỢP NHẤT (8/8 LỖI XÁC NHẬN)

| Mã lỗi | Điểm đồng thuận (A & B) | Điểm khác biệt / Xung đột (Đối chiếu trực tiếp mã nguồn V387) | Quyết định Hợp nhất (Optimal Synthesis) |
| :--- | :--- | :--- | :--- |
| **`Y1-C01`** (`HIGH`, `CODE_BUG`) | Cả hai sửa `one_hop_episode_metrics_v383.py:42` từ `int(state['episodes']) - 1` về `0` (vì block dòng 14–21 đã migrate legacy state thiếu `'counts'`). | Không có xung đột (chỉ khác tên file test đề xuất). | **Hợp nhất A & B:** Đổi default thành `0` tại dòng 42. |
| **`Y1-C02`** (`HIGH`, `CODE_BUG`) | Cả hai sửa `target_c.mean()` → `target_c.sum() / count` (dòng 403) và lọc agent sống (`bool(active_mask[:, i].any())`) cho `share_actor_parameters=True` (dòng 415). | **A:** Tính `live` bên trong `if self.share_actor_parameters:`.<br>**B:** Đưa `eligible = [i for i in range(self.num_uavs) if bool(active_mask[:, i].any())]` lên trước `if/else` để dùng chung cho cả 2 nhánh, giữ `learner.py` chỉ tăng +1 dòng (`494 → 495 LOC`). | **Chọn Fix B (tiết kiệm LOC hơn):** Tránh lặp list comprehension, giữ `learner.py` ở `495 LOC <= 500` và xử lý an toàn khi `eligible == []`. |
| **`Y1-C03`** (`HIGH`, `CODE_BUG`) | Cả hai mở rộng ngoài `neighbor82_v377 != 0`, kiểm tra `s.frozen[e, r]`, và xử lý hàng đợi GCS không chứa `PKT_DATA`. | **Kiểm chứng V387 `SOURCE` (`mac_storage_v383.py:78-120`):**<br>- **A** dùng sai tên trường (`s.q_slots`, `s.tx_active_slot`, `dims.mac_drop_oldest_on_full`) và cho fallback evict `PKT_E2E_ACK` trên mọi radio.<br>- **B** dùng đúng symbol V387 (`s.q_order`, `s.active_slot`, `s.q_type`, `dims.gcs_id`), khóa chặt `(dims.neighbor82_v377 != 0 or dims.route_mode == 2)` + `s.frozen[e, r] == wp.uint8(0)`, và đặt `victim_ptype = PKT_HELLO if r == dims.gcs_id else PKT_DATA` (trên GCS chỉ evict `PKT_HELLO`, không evict `PKT_E2E_ACK` lẫn nhau và không xóa nhầm `pending_*`). | **Chọn Fix B:** Chính xác 100% theo symbol V387 và đúng ngữ nghĩa hàng đợi GCS (`PKT_HELLO` định kỳ thay vì tự hủy `PKT_E2E_ACK`). |
| **`Y1-C04`** (`HIGH`, `CODE_BUG`) | Cả hai tách helper từ `inject_v67.py` (550 LOC) sang module mới, thêm early-exit và đổi rotation từ `now // 1e6` sang `next_seq`. | **Kiểm chứng V387 `SOURCE` (`inject_v67.py:262-360, 492-503`):**<br>- **A** viết lại hàm mới (`s.uav_flags`, `s.uav_ts`) không khớp cấu trúc `NetworkBuffersV67`.<br>- **B** tách đúng `_pack_pending_entry_v276`, `_pack_mule_tier_topk_v384`, `_count_own_eligible_capped_v388` sang `inject_quota_v388.py` (~98 LOC), dùng đúng `s.ledger_gen`, `s.ack_origin_gen`, `_inflight_covers_v305`, `rot = int(s.next_seq[e])`. | **Chọn Fix B (`inject_quota_v388.py`):** Khớp 100% ABI/trường của `NetworkBuffersV67` và đưa `inject_v67.py` từ `550` xuống `~465 LOC <= 500`. |
| **`Y1-C05`** (`HIGH`, `CODE_BUG`) | Cả hai sửa `active_uav_seconds` nhân `dt_s` & loại `preflight_retire_v383`, bỏ import chết `_frame_radio_energy_j_per_world`, và sửa `one_hop_metrics_v387.py` tách `valid_*` khỏi `invalid_episodes`. | **Kiểm chứng V387 `SOURCE`:**<br>- **A** dùng sai tên hàm (`summarize_completed_gcs_episodes_v387` thay vì `accumulate_neighbor82_completed_v387` ở `one_hop_metrics_v387.py`), nhưng đúng ở điểm đề xuất snapshot `n82_gcs_snap` trước `auto_reset_gpu()` và phân loại `train_joint_radio_v345.py`.<br>- **B** dùng đúng symbol V387 (`accumulate_neighbor82_completed_v387`, `preflight_retire_v383`), tách `neighbor82_gcs_metrics_in_progress` vs `neighbor82_completed_gcs_v387`. | **Kết hợp B (symbol chuẩn + tách `valid_*` + `in_progress`) + A (snapshot trước `auto_reset_gpu()` khi step cuối vừa reset + tách `train_joint_radio_v345.py` sang nhóm `LEGACY`).** |
| **`Y1-C06`** (`MEDIUM`, `CODE_BUG` + `RESEARCH_DESIGN`) | Cả hai sửa `failed`/`step_blocked`, bỏ hardcode `400`, thêm `run_settings`, và giữ công thức DS tĩnh mặc định thuộc `RESEARCH_DESIGN`. | **Kiểm chứng V387 `SOURCE` (`gcs_information_gain_v387.py:26-61`):**<br>- **A** viết diff trên hàm Python `ds_uncertainty_np` không tồn tại trong file V387.<br>- **B** viết diff đúng trên Warp kernel `@wp.kernel def update_gcs_info_v387` và `OneHopWorldV365`. | **Chọn Fix B** cho bản vá Warp kernel & `one_hop_world_v365.py` + `run_settings`; giữ nguyên công thức DS tĩnh làm mặc định (`RESEARCH_DESIGN`), chỉ mở rộng tham số opt-in nếu chạy ablation AoI. |
| **`Y1-C07`** (`MEDIUM`, `CODE_BUG`) | Cả hai chuẩn hóa tọa độ `(x, y, z)` trong `compute_channel_gain_v67_np` (`phy_v67.py:77-118`), đọc `n['tx_power_current']` động và xóa dead code `49-51` trong `one_hop_energy_ledger_v386.py`. | Không có xung đột; Fix B cung cấp diff đầy đủ từng dòng khớp V387 `SOURCE` cho cả nhánh `rooftop_knife_edge`, `segment_box_hit` và cylinder ray test. | **Chọn Fix B** (đầy đủ cả 4 nhánh hình học trong `phy_v67.py`). |
| **`Y1-C08`** (`MEDIUM`, `CODE_BUG`) | Cả hai mở rộng `tests/test_v383_owned_module_sizes.py` và bổ sung Non-Mocked Regression Tests cho `Y1-C01..Y1-C07`. | **A:** Gom vào 1 file mới `tests/test_v388_domain_y1_remediation.py`.<br>**B:** Sửa `test_v383_owned_module_sizes.py` liệt kê đủ 13 file và tách từng file test `test_v387_y1_c01..c07`. | **Kết hợp A + B:** Cập nhật `test_v383_owned_module_sizes.py` (danh sách 13 file của Fix B, gồm `inject_v67.py` & `inject_quota_v388.py`), đồng thời gom bộ Non-Mocked Regression Tests vào `tests/test_v388_domain_y1_remediation.py` (kèm cập nhật `tests/test_v387_x3_c01_ack_no_starve.py` dùng `PKT_HELLO` cho GCS). |

---

## 3. LỘ TRÌNH ÁP DỤNG PATCH KHÔNG XUNG ĐỘT (WAVE 0 → WAVE 1 → WAVE 2)

### WAVE 0 — `HIGH` PRIORITY `CODE_BUG` (`Y1-C01`, `Y1-C02`, `Y1-C03`, `Y1-C04`, `Y1-C05`)

Thứ tự phụ thuộc:
1. `one_hop_episode_metrics_v383.py` (`Y1-C01`) — độc lập.
2. `uav_network/algorithms/masac/learner.py` (`Y1-C02`) — độc lập.
3. `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py` (`Y1-C03`) — độc lập.
4. `inject_quota_v388.py` *(tạo mới)* → `inject_v67.py` (`Y1-C04`) — phải tạo `inject_quota_v388.py` trước khi `inject_v67.py` import.
5. `one_hop_metrics_v387.py` → `train_one_hop_power_v365.py` (`Y1-C05`, phần active; phần `train_joint_radio_v345.py` giữ ở nhóm `LEGACY`).

#### `[Y1-C01]` Sửa mẫu số `counts['target_coverage']` khi các episode đầu có `targets == 0`
- **File:** `scripts/gpu/one_hop_episode_metrics_v383.py:38-44` (`61 LOC`)

```diff
--- a/scripts/gpu/one_hop_episode_metrics_v383.py
+++ b/scripts/gpu/one_hop_episode_metrics_v383.py
@@ -39,5 +39,5 @@ def capture_completed_episodes(world,reward,state):
                 state['totals'][key]=state['totals'].get(key,0.0)+record[key]
                 counts=state.setdefault('counts',{})
-                counts[key]=counts.get(key,int(state['episodes'])-1)+1
+                counts[key]=counts.get(key,0)+1
```

---

#### `[Y1-C02]` Chuẩn hóa `targets_c` theo `count` và lọc agent chết ở `share_actor_parameters=True`
- **File:** `uav_network/algorithms/masac/learner.py:400-420` (`494 → 495 LOC <= 500`)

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
```

---

#### `[Y1-C03]` Mở `_qpush_v67` cho DSDV (`route_mode == 2`), kiểm tra `frozen`, và evict `PKT_HELLO` trên GCS
- **File:** `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:13, 76-115` (`232 → ~240 LOC <= 500`)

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
+            victim_ptype = PKT_HELLO if r == dims.gcs_id else PKT_DATA
             victim_pos = int(-1)
             victim_phys = int(-1)
             for p in range(cnt-1, -1, -1):
                 ph = int(s.q_order[e, r, p])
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
-                if int(s.q_src[e,r,victim_phys]) == r:
+                if victim_ptype == PKT_DATA and int(s.q_src[e,r,victim_phys]) == r:
                     evicted_seq=int(s.q_seq[e,r,victim_phys])
```

---

#### `[Y1-C04]` Tách `inject_quota_v388.py`, thêm early-exit quét `own_eligible` và xoay vòng theo `s.next_seq[e]`
- **File mới:** `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_quota_v388.py` (~98 LOC) — chứa `_pack_pending_entry_v276`, `_count_own_eligible_capped_v388` (dừng ngay khi `own_eligible >= cap_own`), và `_pack_mule_tier_topk_v384` (dùng `rot = int(s.next_seq[e])` thay vì `int(s.now[e]) // 1000000`).
- **File sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py` (`550 → ~465 LOC <= 500`).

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
 
-    # [Xóa định nghĩa _pack_pending_entry_v276 và _pack_mule_tier_topk_v384 đã chuyển sang inject_quota_v388.py]
-
@@ -489,14 +398,9 @@ if HAS_WARP:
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

---

#### `[Y1-C05]` Sửa `active_uav_seconds`, tách `valid_*` trong `one_hop_metrics_v387.py`, snapshot GCS trước reset
- **File:** `scripts/gpu/one_hop_metrics_v387.py` (`55 → ~63 LOC`), `scripts/gpu/train_one_hop_power_v365.py` (`494 → ~496 LOC <= 500`)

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
-    r['completed_pdr_percent']=100.*good/sent if sent and not r['invalid_episodes'] else None
+        if not x['cohort_invalid']:
+            r['valid_generated_to_gcs']+=int(x['generated_to_gcs'])
+            r['valid_delivered_to_gcs']+=int(x['delivered_to_gcs'])
+            r['valid_delay_ms_total']+=float(x['mean_e2e_delay_ms'] or 0.)*int(x['delivered_to_gcs'])
+    good=r.get('valid_delivered_to_gcs',0)
+    sent=r.get('valid_generated_to_gcs',0)
+    r['mean_e2e_delay_ms']=r.get('valid_delay_ms_total',0.)/good if good else None
+    r['completed_pdr_percent']=100.*good/sent if sent else None
     return r
```

```diff
--- a/scripts/gpu/train_one_hop_power_v365.py
+++ b/scripts/gpu/train_one_hop_power_v365.py
@@ -21,7 +21,7 @@ import torch
 import warp as wp
 
 from scripts.gpu.hello_data_experiment_v338 import _counters,_fresh_stats
-from scripts.gpu.train_joint_radio_v345 import _frame_radio_energy_j_per_world,_reward_from_novel_gcs_evidence_v362,_sample
+from scripts.gpu.train_joint_radio_v345 import _reward_from_novel_gcs_evidence_v362,_sample
 from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365,hop_observation95_v365,hop_mask_v365
@@ -308,7 +308,8 @@ def run_one_hop_cpu_v365(*,envs:int=8,steps:int=12,seed:int=44,batch_size:int=16
         sum_fields['energy_retired_reserve_j']+=retired_j
         sum_fields['energy_total_consumed_j']+=drain-retired_j
         sum_fields['total_uav_distance_m']+=distance
-        sum_fields['active_uav_seconds']+=int((battery_pre>0).sum())
+        retire_pre=world.buffers['preflight_retire_v383'].numpy() if 'preflight_retire_v383' in world.buffers else 0
+        sum_fields['active_uav_seconds']+=float(((battery_pre>0)&(retire_pre==0)).sum())*float(world.params.dt_s)
@@ -459,7 +460,8 @@ def run_one_hop_cpu_v365(*,envs:int=8,steps:int=12,seed:int=44,batch_size:int=16
     if neighbor82_v377:
         from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381
         from zhang_xue.gpu.metrics_v313 import read_neighbor82_production_metrics_v381
-        result['neighbor82_gcs_metrics']=read_neighbor82_gcs_metrics_v381(world.network)
+        result['neighbor82_gcs_metrics_in_progress']=read_neighbor82_gcs_metrics_v381(world.network)
+        result['neighbor82_gcs_metrics']=result['neighbor82_completed_gcs_v387'] or result['neighbor82_gcs_metrics_in_progress']
         result['neighbor82_production_metrics']=read_neighbor82_production_metrics_v381(world.network)
```

---

### WAVE 1 — `MEDIUM` PRIORITY `CODE_BUG` & `RESEARCH_DESIGN` (`Y1-C06`, `Y1-C07`)

#### `[Y1-C06]` Guard `failed`/`step_blocked`, bỏ hardcode `400` ô, ghi `run_settings` (`CODE_BUG`) & giữ nguyên công thức DS tĩnh (`RESEARCH_DESIGN`)
- **Files:** `scripts/gpu/gcs_information_gain_v387.py`, `scripts/gpu/one_hop_world_v365.py`, `scripts/gpu/train_one_hop_power_v365.py` (`~498 LOC <= 500`)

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
```

```diff
--- a/scripts/gpu/one_hop_world_v365.py
+++ b/scripts/gpu/one_hop_world_v365.py
@@ -143,14 +143,16 @@ class OneHopWorldV365(RadioListenWorldV345):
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

---

#### `[Y1-C07]` Chuẩn hóa tọa độ `(x, y, z)` trong `compute_channel_gain_v67_np` và dùng `tx_power_current` động + xóa dead code
- **Files:** `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:77-118` (`~297 LOC`), `scripts/gpu/one_hop_energy_ledger_v386.py:23, 47-51` (`~85 LOC`)

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py
@@ -79,11 +79,17 @@ def compute_channel_gain_v67_np(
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
```
*(Áp dụng tương tự thay `p[e,i]`/`p[e,j]` bằng `(ax, ay, az)` / `(bx1, by1, bz1)` ở nhánh `segment_box_hit` và cylinder ray test dòng 88–115.)*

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
@@ -47,8 +47,5 @@ def decompose_step_energy_v386(world,battery_pre:np.ndarray,ack_power_w:float)->
-    unattributed=np.where(tx_nom<=1e-10,tx_funded,0.)
-    if bool((unattributed>1e-4).any()):
-        raise RuntimeError('V387 paid radio joules without accounted HELLO/DATA/ACK airtime')
     post=w['battery'].numpy().astype(np.float64)
```

---

### WAVE 2 — GUARD `<= 500 LOC/FILE` & REGRESSION SUITE (`Y1-C08`)

#### `[Y1-C08]` Cập nhật `tests/test_v383_owned_module_sizes.py` và sửa `tests/test_v387_x3_c01_ack_no_starve.py`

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

---

## 4. MA TRẬN NON-MOCKED REGRESSION TESTS (`tests/test_v388_domain_y1_remediation.py`)

Tất cả kiểm thử chạy trực tiếp trên Warp CPU / PyTorch / NumPy / `OneHopWorldV365` thật (**không mock nông**):

| Mã lỗi | Tên hàm test | Điều kiện biên & bất biến kiểm chứng |
| :--- | :--- | :--- |
| **`Y1-C01`** | `test_y1_c01_zero_target_prefix_episodes_do_not_dilute_coverage` | Chạy 2 episode `truth=0` (`target_coverage=None`) rồi 1 episode `truth=4, tp=4`; khẳng định `counts['target_coverage'] == 1` và `mean_target_coverage == 1.0`. |
| **`Y1-C02`** | `test_y1_c02_masac_shared_actor_grad_and_target_c_invariant` | So sánh `MASACLearner(share_actor_parameters=True)` giữa batch 2 UAV sống và batch 4 UAV (2 sống + 2 chết hoàn toàn); khẳng định `target_c` không bị chia cho `B` và gradient shared actor khớp `atol=1e-6`. |
| **`Y1-C03`** | `test_y1_c03_qpush_gcs_hello_eviction_dsdv_and_frozen` | (1) GCS (`radio=2`) chứa `PKT_HELLO` khi `ST_BACKOFF` → `PKT_E2E_ACK` evict `PKT_HELLO` non-head, không chạm `pending_*`; (2) `route_mode=2` (DSDV) bật eviction; (3) `s.frozen[0,0]=1` → `_qpush_v67` trả về `-1`. |
| **`Y1-C04`** | `test_y1_c04_inject_quota_split_early_exit_and_seq_rotation` | Kiểm tra `inject_v67.py <= 500 LOC` & `inject_quota_v388.py <= 500 LOC`; tiêm 2 gói liên tiếp ở cùng `s.now` với `next_seq=0, 1` → xoay thứ tự `(org, cid)`; `_count_own_eligible_capped_v388` dừng tại `cap_own`. |
| **`Y1-C05`** | `test_y1_c05_active_uav_seconds_and_valid_completed_metrics` | Chạy `run_one_hop_cpu_v365(..., dt_s=0.2)` → `active_uav_seconds <= envs * 6 * steps * 0.2` và loại `preflight_retire_v383`; gọi `accumulate_neighbor82_completed_v387` với 1 world `cohort_invalid=True` + 1 world `False` → vẫn tính đúng `completed_pdr_percent` & `mean_e2e_delay_ms`. |
| **`Y1-C06`** | `test_y1_c06_gcs_info_gain_guards_and_num_cells_and_manifest` | `OneHopWorldV365(..., network_information_gain_reward_v387=True)` với `failed[0]=1`, `step_blocked[1]=1` → `gcs_information_gain_v387` trả về `[0.0, 0.0]`; `run_settings` ghi đủ 2 cờ opt-in V387. |
| **`Y1-C07`** | `test_y1_c07_phy_np_permutation_and_tx_power_current_ledger` | Hoán vị `p[:, ::-1]` trên 4 obstacle mode trong `compute_channel_gain_v67_np` → khớp bit-exact; `tx_power_current=0.25 != params.tx_power_w=0.1` với `ack_power_w=0.0` → `decompose_step_energy_v386` tính đúng ACK theo `0.25`. |
| **`Y1-C08`** | `test_v383_edited_large_modules_are_split_under_repository_500_line_limit` | Quét toàn bộ 13 module active V383–V388; bắt buộc 100% `<= 500 LOC`. |

---

## 5. LỆNH XÁC MINH CUỐI CÙNG (V387 → V388 RELEASE GATE)

```bash
pytest -q tests/test_v383_owned_module_sizes.py \
          tests/test_v387_x3_c01_ack_no_starve.py \
          tests/test_v388_domain_y1_remediation.py \
          tests/test_v383*.py tests/test_v386*.py tests/test_v387*.py
```
