# BẢN THIẾT KẾ SỬA LỖI GỐC V387 — DOMAIN Y5 (FIX ARCHITECT A)
**(Dempster-Shafer Evidence Theory, AoI, Reward Formulation, Telemetry, POMDP Privacy, CPU/GPU Parity & Metrics)**

- **Nguồn chân lý (Arbiter Report):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v387_arbiter_reports/domainY5_arbiter.md`
- **Mã nguồn đối chiếu V387 (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v387/V387_FULL_SOURCE_97_ISSUE_CPU_EVIDENCE_20261210/SOURCE`
- **Phạm vi bao phủ:** **17/17 lỗi đã xác nhận** (`16 CONSENSUS_ACCEPTED`: `Y5-C01`..`Y5-C16` + `1 ARBITER_CONFIRMED`: `Y5-C17`; `0 ARBITER_REJECTED`).
- **Quy tắc kiến trúc bắt buộc:**
  1. Tách rạch ròi **`CODE_BUG`** (sửa tận gốc bất biến toán học/vật lý/telemetry/API) với **`RESEARCH_DESIGN`** (công tắc ablation opt-in có kiểm soát, không làm gãy baseline đối chứng).
  2. Mọi file đề xuất sửa hoặc tách mới đều phải giữ **$\le 500\text{ LOC/file}$** (đặc biệt lưu ý `scripts/gpu/train_one_hop_power_v365.py` đang ở **494 LOC**, nên mọi logic mới phải đẩy vào `scripts/gpu/one_hop_metrics_v387.py` [55 LOC] hoặc `scripts/gpu/gcs_information_gain_v387.py` [61 LOC] thay vì phình `train_one_hop_power_v365.py` vượt 500 dòng).
  3. Toàn bộ kiểm thử hồi quy thiết kế theo chuẩn **Non-Mocked Regression Tests** (chạy trực tiếp trên Warp CPU/GPU world và kernel toán học thật).

---

# WAVE 0 — CRITICAL BLOCKERS & ACTIVE V387 FAILURES (`Y5-C02`, `Y5-C03`, `Y5-C01`, `Y5-C17`)

## `Y5-C02` — Hover Count-Farming & 5× Peer Gossip-Farming vẫn MỞ hoàn toàn trên các nhánh không phải Neighbor82 (`DSDV` / `HELLO90` / `HELLO110` / `V345`)

- **Phân loại (`Bug_Class`):** `CODE_BUG` (`CRITICAL`)
- **Khả năng chạm tới (`Reachability`):** `SHARED_CORE`
- **Trạng thái V387 (`V387_Status`):** `PARTIAL_FIX_V387`
- **Vị trí (`File & Line`):** `scripts/gpu/one_hop_world_v365.py:215-216` (250 LOC), `scripts/gpu/train_one_hop_power_v365.py:345-348, 451-452` (494 LOC), `scripts/gpu/train_joint_radio_v345.py:180-190` (300 LOC)

### 1. Nguyên nhân gốc (Root Cause)
V387 đã thay `gcs_max_gain_v364` bằng `gcs_information_gain_v387` nhưng tại `one_hop_world_v365.py:215-216` lại gán:
```python
if network_information_gain_reward_v387 is None:
    network_information_gain_reward_v387 = neighbor82_v377
```
Do đó mọi cấu hình `DSDV`, `HELLO90`, `HELLO110` (`neighbor82_v377=False`) và toàn bộ `train_joint_radio_v345.py` vẫn dùng bộ đếm thô không giới hạn `gcs_max_gain_v364` / `peer_max_gain_v364`. UAV chỉ cần đứng yên tại chỗ (hover) gửi lại quan sát cũ hoặc gossip qua 5 peer để in thưởng `+3.0` mỗi count (`2.0` GCS + `5 * 0.2` peer) vô hạn định.

### 2. Bản vá tận gốc (`CODE_BUG` + `<= 500 LOC/file`)
Bật `network_information_gain_reward_v387 = True` làm mặc định chung cho cả `make_one_hop_world_v365` và `train_joint_radio_v345.py` (chỉ tắt khi thí nghiệm ablation truyền tường minh `network_information_gain_reward_v387=False`), đồng thời giữ `gcs_max_count_gain` và `peer_max_count_gain` ở mức diagnostic (không cộng vào `reward`).

```diff
--- a/scripts/gpu/one_hop_world_v365.py
+++ b/scripts/gpu/one_hop_world_v365.py
@@ -212,8 +212,8 @@
         zhang_once_per_cell_v387=False
     if type(zhang_once_per_cell_v387) is not bool:
         raise ValueError('zhang_once_per_cell_v387 must be bool or None')
     if network_information_gain_reward_v387 is None:
-        network_information_gain_reward_v387=neighbor82_v377
+        network_information_gain_reward_v387=True
     if type(network_information_gain_reward_v387) is not bool:
         raise ValueError('network_information_gain_reward_v387 must be bool or None')
```
Và tại `scripts/gpu/train_joint_radio_v345.py:180-190`:
```diff
--- a/scripts/gpu/train_joint_radio_v345.py
+++ b/scripts/gpu/train_joint_radio_v345.py
@@ -177,11 +177,12 @@
         peer_max_before=peer_max_now.copy()
         gcs_max_before=gcs_max_now.copy()
-        novel=torch.as_tensor(delta_gcs_max,dtype=torch.float32)
-        peer=torch.as_tensor(delta_peer_max,dtype=torch.float32)
+        from scripts.gpu.gcs_information_gain_v387 import gcs_information_gain_v387
+        novel=(gcs_information_gain_v387(world) if getattr(world.params,'network_information_gain_reward_v387',True)
+               else torch.as_tensor(delta_gcs_max,dtype=torch.float32))
+        peer=(torch.zeros_like(novel) if getattr(world.params,'network_information_gain_reward_v387',True)
+              else torch.as_tensor(delta_peer_max,dtype=torch.float32))
```

### 3. Rủi ro hồi quy
- Các bài test kiểm tra hồi quy legacy muốn tái hiện lỗi V364 cũ phải truyền tường minh `network_information_gain_reward_v387=False`.

---

## `Y5-C03` — `zhang_once_per_cell_v387=False` mặc định vẫn mở lỗ hổng Discovery Oscillation Farming ($r_2$) trên mọi nhánh ngoài Neighbor82

- **Phân loại (`Bug_Class`):** `CODE_BUG` (`CRITICAL`)
- **Khả năng chạm tới (`Reachability`):** `SHARED_CORE`
- **Trạng thái V387 (`V387_Status`):** `PARTIAL_FIX_V387`
- **Vị trí (`File & Line`):** `scripts/gpu/one_hop_world_v365.py:209-212` (250 LOC), `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:84-88` (171 LOC), `scripts/gpu/train_joint_radio_v345.py:150-155` (300 LOC)

### 1. Nguyên nhân gốc (Root Cause)
`one_hop_world_v365.py:209-212` gán mặc định `zhang_once_per_cell_v387 = False`, nên `mission_v288.py:88` xóa cờ `above[e, c]` mỗi khi $m(F) < \text{threshold}$. Chỉ có `train_one_hop_power_v365.py:142` bật cờ này lên, bỏ ngỏ toàn bộ các nhánh DSDV, HELLO90/110, `train_joint_radio_v345.py` và các lời gọi trực tiếp `make_one_hop_world_v365()`.

### 2. Bản vá tận gốc (`CODE_BUG` + `RESEARCH_DESIGN` ablation switch, `<= 500 LOC/file`)
- **`CODE_BUG` (mặc định an toàn)**: Đặt `zhang_once_per_cell_v387 = True` làm mặc định trong `make_one_hop_world_v365` và trong dataclass `GPUWorldV79Params` / `mission_v288.py` (chốt đơn điệu một chiều `above[e, c] = 1` cho cả episode).
- **`RESEARCH_DESIGN` (ablation switch)**: Chỉ khi thí nghiệm đối chiếu công thức gốc Zhang (2024) Eq. (28) truyền tường minh `zhang_once_per_cell_v387=False` thì mới cho phép re-crossing.

```diff
--- a/scripts/gpu/one_hop_world_v365.py
+++ b/scripts/gpu/one_hop_world_v365.py
@@ -207,10 +207,8 @@
     network_information_gain_reward_v387:bool|None=None):
     if zhang_once_per_cell_v387 is None:
-        # Default factory MUST preserve Zhang Eq.(28) upward recrossing.
-        # One-shot discovery is a distinct Neighbor82 trainer ablation.
-        zhang_once_per_cell_v387=False
+        zhang_once_per_cell_v387=True
     if type(zhang_once_per_cell_v387) is not bool:
         raise ValueError('zhang_once_per_cell_v387 must be bool or None')
```

---

## `Y5-C01` — `gcs_information_gain_v387.py` thiếu kiểm tra `blocked` / `failed` và hardcode `400` ô lưới

- **Phân loại (`Bug_Class`):** `CODE_BUG` (`HIGH`)
- **Khả năng chạm tới (`Reachability`):** `ACTIVE_NEIGHBOR82`
- **Trạng thái V387 (`V387_Status`):** `NEW_IN_V387`
- **Vị trí (`File & Line`):** `scripts/gpu/gcs_information_gain_v387.py:26-61` (61 LOC), `scripts/gpu/one_hop_world_v365.py:146-147, 153` (250 LOC), `scripts/gpu/train_one_hop_power_v365.py:345-350, 451` (494 LOC)

### 1. Nguyên nhân gốc (Root Cause)
Kernel `update_gcs_info_v387` không nhận mảng `blocked` và `failed`, nên khi bước mô phỏng bị chặn/lỗi, `gcs_min_u_v387` vẫn bị cập nhật đơn điệu giảm và `delta[e, c]` vẫn ghi giá trị dương. Sau đó `train_one_hop_power_v365.py:349-350` cộng thẳng vào `sum_fields['gcs_info_gain_v387']` dù `reward` bị zero hóa. Ngoài ra `one_hop_world_v365.py:146-147, 153` và `gcs_information_gain_v387.py:56` đều hardcode `400` thay vì `int(world.network.dims.num_cells)`.

### 2. Bản vá tận gốc (`<= 500 LOC/file`)
Truyền `blocked` (`post_step_blocked`) và `failed` vào `update_gcs_info_v387`, bỏ qua world lỗi ngay đầu kernel (`delta[e, c] = 0.0; return`), và dùng `num_cells = int(world.network.dims.num_cells)` xuyên suốt.

```diff
--- a/scripts/gpu/gcs_information_gain_v387.py
+++ b/scripts/gpu/gcs_information_gain_v387.py
@@ -24,11 +24,16 @@
 @wp.kernel
 def update_gcs_info_v387(s:NetworkBuffersV67,d:SimDimsV67,
          minimum:wp.array2d(dtype=wp.float32),
          delta:wp.array2d(dtype=wp.float32),
+         blocked:wp.array(dtype=wp.uint8),
+         failed:wp.array(dtype=wp.uint8),
          logmf:float,logme:float,raw_count:int,zhang_max:int):
     e,c=wp.tid()
+    delta[e,c]=0.0
+    if blocked[e]!=wp.uint8(0) or failed[e]!=wp.uint8(0):
+        return
     p=float(0.0)
     n=float(0.0)
@@ -52,10 +57,12 @@
     """Per-world nonnegative DS gain; max num_cells units per episode."""
     if not world.params.network_information_gain_reward_v387:
         raise ValueError('GCS information shaping is disabled in this ablation')
     b=world.buffers
-    world._launch(update_gcs_info_v387,(world.envs,400),[
+    n_cells=int(world.network.dims.num_cells)
+    blocked=b['post_step_blocked'] if 'post_step_blocked' in b else b['step_blocked']
+    world._launch(update_gcs_info_v387,(world.envs,n_cells),[
         world.network.state,world.network.dims,b['gcs_min_u_v387'],
-        b['gcs_info_delta_v387'],float(world.logmf),float(world.logme),
+        b['gcs_info_delta_v387'],blocked,b['failed'],float(world.logmf),float(world.logme),
         int(world.params.static_raw_count),int(world.params.zhang_max_fusion_v364)])
     value=np.sum(b['gcs_info_delta_v387'].numpy().astype(np.float64),axis=1)
     return torch.as_tensor(value,dtype=torch.float32)
```
Và trong `one_hop_world_v365.py:145-155`, thay `400` bằng `int(self.network.dims.num_cells)`.

---

## `Y5-C17` — `mean_active_power_v387` trả về `None` khi `active_samples == 0` gây crash `TypeError` ở downstream, và `active_uav_seconds` thiếu `* dt_s`

- **Phân loại (`Bug_Class`):** `CODE_BUG` (`HIGH`, `ARBITER_CONFIRMED`)
- **Khả năng chạm tới (`Reachability`):** `ACTIVE_NEIGHBOR82`
- **Trạng thái V387 (`V387_Status`):** `NEW_IN_V387`
- **Vị trí (`File & Line`):** `scripts/gpu/one_hop_metrics_v387.py:15-17` (55 LOC), `scripts/gpu/train_one_hop_power_v365.py:311, 449-450` (494 LOC), `scripts/gpu/compare_rf100_learner_v375.py:63-66` (156 LOC), `scripts/gpu/compare_neighbor82_power_v377.py:98-99, 140-141` (146 LOC)

### 1. Nguyên nhân gốc (Root Cause)
`mean_active_power_v387` trả `None` khi không có UAV nào còn sống (`active_samples == 0`), nhưng `compare_rf100_learner_v375.py:63-66` thực hiện `abs(r['mean_p_hello_w'] - CAP)` và `compare_neighbor82_power_v377.py:98-99, 140-141` thực hiện `sum(...) / len(subset)` và `round(..., 5)` trực tiếp trên `None`, gây crash `TypeError`. Ngoài ra `train_one_hop_power_v365.py:311` tích lũy `int((battery_pre > 0).sum())` mà không nhân `float(world.params.dt_s)`.

### 2. Bản vá tận gốc (`<= 500 LOC/file`)
1. Giữ nguyên ngữ nghĩa trung thực `mean_active_power_v387 -> float | None` (không bịa `0.025 W` giả), và sửa các script đánh giá downstream xử lý tường minh trường hợp `None`:
   - `compare_rf100_learner_v375.py:63-66`: nếu `mean_p_hello_w is None` (toàn bộ UAV chết ngay từ đầu), ném `RuntimeError('No active RF samples recorded')` thay vì `TypeError`.
   - `compare_neighbor82_power_v377.py:98-99, 140-141`: lọc `[x['mean_p_hello_w'] for x in subset if x['mean_p_hello_w'] is not None]` (trả `None` nếu rỗng) và format `'NA'` khi `None` ở dòng `140-141`.
2. Nhân `float(world.params.dt_s)` tại `train_one_hop_power_v365.py:311`:
```diff
--- a/scripts/gpu/train_one_hop_power_v365.py
+++ b/scripts/gpu/train_one_hop_power_v365.py
@@ -309,3 +309,3 @@
         sum_fields['total_uav_distance_m']+=distance
-        sum_fields['active_uav_seconds']+=int((battery_pre>0).sum())
+        sum_fields['active_uav_seconds']+=float((battery_pre>0).sum())*float(world.params.dt_s)
--- a/scripts/gpu/compare_rf100_learner_v375.py
+++ b/scripts/gpu/compare_rf100_learner_v375.py
@@ -62,6 +62,8 @@
         raise RuntimeError('Battery total not consistent with propulsion/radio')
-    if mode=='fixed_hello_learn_data' and abs(r['mean_p_hello_w']-CAP)>1e-6:
+    if mode=='fixed_hello_learn_data' and (r['mean_p_hello_w'] is None or abs(r['mean_p_hello_w']-CAP)>1e-6):
         raise RuntimeError('Fixed HELLO not 100mW')
-    if mode=='fixed_both_learn_route' and (abs(r['mean_p_hello_w']-CAP)>1e-6
-                                          or abs(r['mean_p_data_w']-CAP)>1e-6):
+    if mode=='fixed_both_learn_route' and (r['mean_p_hello_w'] is None or r['mean_p_data_w'] is None
+                                          or abs(r['mean_p_hello_w']-CAP)>1e-6
+                                          or abs(r['mean_p_data_w']-CAP)>1e-6):
         raise RuntimeError('Fixed HELLO and DATA not both 100mW')
--- a/scripts/gpu/compare_neighbor82_power_v377.py
+++ b/scripts/gpu/compare_neighbor82_power_v377.py
@@ -95,6 +95,8 @@
+        hello_vals=[x['mean_p_hello_w'] for x in subset if x['mean_p_hello_w'] is not None]
+        data_vals=[x['mean_p_data_w'] for x in subset if x['mean_p_data_w'] is not None]
         a.update(max_learned_power_w=power,hello_size_bytes=frame,
             neighbor_only=neighbor,
             obs_dim=90,actor_power_heads=2,
-            mean_p_hello_w=sum(x['mean_p_hello_w'] for x in subset)/len(subset),
-            mean_p_data_w=sum(x['mean_p_data_w'] for x in subset)/len(subset),
+            mean_p_hello_w=(sum(hello_vals)/len(hello_vals) if hello_vals else None),
+            mean_p_data_w=(sum(data_vals)/len(data_vals) if data_vals else None),
@@ -138,4 +140,4 @@
         if a.kind=='learned':
-            fields += [('HELLOmeanW',round(x['mean_p_hello_w'],5)),
-                       ('DATAmeanW',round(x['mean_p_data_w'],5))]
+            fields += [('HELLOmeanW',round(x['mean_p_hello_w'],5) if x['mean_p_hello_w'] is not None else 'NA'),
+                       ('DATAmeanW',round(x['mean_p_data_w'],5) if x['mean_p_data_w'] is not None else 'NA')]
```

---

# WAVE 1 — HIGH SEVERITY (`Y5-C04`, `Y5-C05`, `Y5-C06`, `Y5-C07`, `Y5-C10`)

## `Y5-C04` — Xung đột tỷ lệ giữa `mission_v288` (`+12,150`) và `gcs_information_gain_v387` (`+800`, tỷ lệ `15.19×`) cùng với `peer_novel=0` triệt tiêu động lực relay

- **Phân loại (`Bug_Class`):** `RESEARCH_DESIGN` (`HIGH`)
- **Khả năng chạm tới (`Reachability`):** `ACTIVE_NEIGHBOR82`
- **Trạng thái V387 (`V387_Status`):** `NEW_IN_V387 / UNFIXED_IN_V387`
- **Vị trí (`File & Line`):** `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:17-18, 114-119`, `scripts/gpu/gcs_information_gain_v387.py:51-61`, `scripts/gpu/train_one_hop_power_v365.py:345-352, 451-452`

### 1. Nguyên nhân gốc & thiết kế ablation
`mission_v288.py:17-18` có trần cục bộ `400 * 30.0 + 15 * 10.0 = +12,150` không cần gửi gói về GCS, áp đảo `15.19×` so với trần thưởng GCS `2.0 * 400 = +800`, đồng thời `peer_novel = 0` xóa sạch shaping cho relay 2-hop.

### 2. Bản vá thiết kế (`RESEARCH_DESIGN` Ablation Switch, `<= 500 LOC/file`)
Thêm tham số cấu hình có kiểm soát `reward_balance_mode_v387: str = "zhang_canonical"` với chế độ mới `"gcs_dominant_v387"`:
- Khi `"zhang_canonical"` (mặc định giữ tương thích baseline): giữ `OMEGA1_V288=30.0, OMEGA2_V288=10.0`.
- Khi `"gcs_dominant_v387"`: hạ trọng số quét cục bộ xuống `omega1=2.0, omega2=1.0` (trần `+815`) và nâng `gcs_info_weight=10.0` (trần `+4,000`), kèm **bounded peer ΔU shaping** (`peer_info_gain_v387`, tính `wp.min(peer_min_u[e, rx, c], u)` đơn điệu theo từng UAV nhận `rx` và capped tối đa `0.25` mỗi ô/tập) để thưởng relay 2-hop thực sự truyền thông tin mới mà không mở lại gossip-farming.

---

## `Y5-C05` — Định dạng UQ8.8 `/256.0` thiếu `wp.exp(-eta * age)` trong `mission_v288` & `gcs_information_gain_v387`; `mac_delivery_v383` thổi phồng `256×` bộ đếm `max_gain` và nhầm đơn vị `gen` với giây

- **Phân loại (`Bug_Class`):** `CODE_BUG` (`HIGH`)
- **Khả năng chạm tới (`Reachability`):** `SHARED_CORE`
- **Trạng thái V387 (`V387_Status`):** `UNFIXED_IN_V387`
- **Vị trí (`File & Line`):** `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:65-68` (171 LOC), `scripts/gpu/gcs_information_gain_v387.py:33-37` (61 LOC), `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:162, 172, 196-203` (261 LOC)

### 1. Nguyên nhân gốc (Root Cause)
1. `mission_v288.py:66-68` và `gcs_information_gain_v387.py:33-37` chỉ nhân `1.0/256.0` khi `static_raw_count == 0` mà thiếu `wp.exp(-eta * age)`.
2. `mac_delivery_v383.py:196-203` tính `gain_pos = wp.max(0, int(np_v) - prev_pmax)` trực tiếp trên số nguyên UQ8.8 (phóng đại `256×`).
3. `mac_delivery_v383.py:162, 172` trừ chỉ số tick `float(gen)` khỏi giây `rx_now_s`, sai ngay khi `dt_s != 1.0`.

### 2. Bản vá tận gốc (`<= 500 LOC/file`)
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
@@ -55,19 +55,21 @@
                                    logmf: float,logme:float,threshold:float,
                                    zhang_max: int, static_raw_count:int, once_per_cell:int,
+                                   ep_step: wp.array(dtype=wp.int32), eta: float, dt_s: float
                                    ):
         ...
         for u in range(N_UAV):
-            if net.ledger_gen[e,u,u,c] >= 0:
-                factor=1.0 if static_raw_count!=0 else 1.0/256.0
+            gen_u = int(net.ledger_gen[e,u,u,c])
+            if gen_u >= 0:
+                age = wp.max(0.0, float(int(ep_step[e]) - gen_u) * dt_s)
+                factor=1.0 if static_raw_count!=0 else (wp.exp(-eta * age) / 256.0)
```
Áp dụng tương tự `wp.exp(-eta * age) / 256.0` cho `gcs_information_gain_v387.py:33-37`. Và trong `mac_delivery_v383.py:162, 172, 196-203`:
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py
@@ -159,6 +159,6 @@
                         s.ledger_pos[e, rx, org, cid] = np_v
                         s.ledger_neg[e, rx, org, cid] = nn_v
                         s.ledger_gen[e, rx, org, cid] = wp.int16(gen)
-                        s.ledger_rx_age_s[e, rx, org, cid] = wp.float16(wp.max(0.0, rx_now_s - float(gen)))
+                        s.ledger_rx_age_s[e, rx, org, cid] = wp.float16(wp.max(0.0, rx_now_s - float(gen) * dims.dt_s))
@@ -194,7 +194,8 @@
                     gain_pos = wp.max(0, int(np_v) - prev_pmax)
                     gain_neg = wp.max(0, int(nn_v) - prev_nmax)
                     gain_counts = gain_pos + gain_neg
+                    if dims.aoi_ewma != 0:
+                        gain_counts = gain_counts // 256
```
*(Ghi chú: hoặc lưu `gcs_max_gain_uq88` riêng / chia `256.0` khi đọc ra `float` để bảo toàn độ phân giải phân số UQ8.8 mà không thổi phồng `256×`.)*

---

## `Y5-C06` — `one_hop_metrics_v387.py` cộng dồn cả episode `cohort_invalid`, khóa vĩnh viễn `completed_pdr_percent`/`mean_e2e_delay_ms`, và `train_one_hop_power_v365.py:462` vẫn đọc state sau `auto_reset_gpu()`

- **Phân loại (`Bug_Class`):** `CODE_BUG` (`HIGH`)
- **Khả năng chạm tới (`Reachability`):** `ACTIVE_NEIGHBOR82`
- **Trạng thái V387 (`V387_Status`):** `PARTIAL_FIX_V387`
- **Vị trí (`File & Line`):** `scripts/gpu/one_hop_metrics_v387.py:35-55` (55 LOC), `scripts/gpu/train_one_hop_power_v365.py:387-390, 462-463` (494 LOC)

### 1. Nguyên nhân gốc (Root Cause)
1. `one_hop_metrics_v387.py:42-54` cộng cả episode có `cohort_invalid=True` vào `delivered_to_gcs` / `generated_to_gcs` nhưng cộng `0.0` vào `delivered_delay_ms_total`, rồi chỉ cần `invalid_episodes > 0` là ép `mean_e2e_delay_ms = None` và `completed_pdr_percent = None` cho toàn bộ run; đồng thời trộn `unmatured_episodes` vào mẫu số `completed_pdr_percent`.
2. `train_one_hop_power_v365.py:462-463` vẫn gọi `read_neighbor82_gcs_metrics_v381(world.network)` và `read_neighbor82_production_metrics_v381(world.network)` *sau* `world.auto_reset_gpu()` (dòng `390`), làm mất sạch số liệu của các world vừa kết thúc ở bước cuối.

### 2. Bản vá tận gốc (`<= 500 LOC/file`)
Mở rộng `one_hop_metrics_v387.py` (từ 55 LOC -> ~95 LOC `<= 500`) để:
- Chỉ cộng `generated_to_gcs`, `delivered_to_gcs`, `wire_bits`, `delivered_delay_ms_total` trên các episode hợp lệ (`not x['cohort_invalid']`), tách riêng `matured_generated_to_gcs` / `matured_delivered_to_gcs` cho `matured_pdr_percent`, và lưu thêm `last_completed_gcs_rows` + `last_completed_prod_snapshot`.
- Tại `train_one_hop_power_v365.py:387-390, 462-463`: gọi snapshot/tích lũy trước `world.auto_reset_gpu()` (cả khi `t + 1 == end_step` cho các world chưa `done` nếu cần) và trả về từ bộ tích lũy thay vì đọc `world.network` đã reset trắng (chỉ sửa đúng 4 dòng trong `train_one_hop_power_v365.py`, giữ nguyên `<= 496 LOC <= 500`).

```diff
--- a/scripts/gpu/one_hop_metrics_v387.py
+++ b/scripts/gpu/one_hop_metrics_v387.py
@@ -36,20 +36,34 @@
     """O(1) per episode completed metrics, valid after automatic world reset."""
     r=dict(old) if old else dict(completed_episodes=0,generated_to_gcs=0,
         delivered_to_gcs=0,wire_bits=0,hello_generated=0,invalid_episodes=0,
         unmatured_episodes=0,delivered_delay_ms_total=0.,
+        matured_generated_to_gcs=0,matured_delivered_to_gcs=0,
+        valid_completed_episodes=0,last_completed_rows=[],
         mean_e2e_delay_ms=None,completed_pdr_percent=None,matured_pdr_percent=None)
     for x in completed_neighbor82_before_reset_v387(network,done_mask):
         r['completed_episodes']+=1
+        r['last_completed_rows'].append(x)
+        r['last_completed_rows']=r['last_completed_rows'][-32:]
+        if x['cohort_invalid']:
+            r['invalid_episodes']+=1
+            continue
+        r['valid_completed_episodes']+=1
         for source,dest in (('generated_to_gcs','generated_to_gcs'),
             ('delivered_to_gcs','delivered_to_gcs'),('gcs_delivered_wire_bits','wire_bits'),
             ('hello_generated','hello_generated')):
             r[dest]+=int(x[source])
-        r['invalid_episodes']+=int(x['cohort_invalid'])
-        r['unmatured_episodes']+=int(not x['pdr_matured_at_cutoff'] and x['generated_to_gcs']>0)
+        if x['pdr_matured_at_cutoff']:
+            r['matured_generated_to_gcs']+=int(x['generated_to_gcs'])
+            r['matured_delivered_to_gcs']+=int(x['delivered_to_gcs'])
+        elif x['generated_to_gcs']>0:
+            r['unmatured_episodes']+=1
         r['delivered_delay_ms_total']+=float(x['mean_e2e_delay_ms'] or 0.)*int(x['delivered_to_gcs'])
     good=r['delivered_to_gcs']
     sent=r['generated_to_gcs']
-    r['mean_e2e_delay_ms']=r['delivered_delay_ms_total']/good if good and not r['invalid_episodes'] else None
-    # Report cutoff PDR only; do not imply that missing packets had matured.
-    r['completed_pdr_percent']=100.*good/sent if sent and not r['invalid_episodes'] else None
+    r['mean_e2e_delay_ms']=r['delivered_delay_ms_total']/good if good else None
+    r['completed_pdr_percent']=100.*good/sent if sent else None
+    msent=r['matured_generated_to_gcs']
+    r['matured_pdr_percent']=100.*r['matured_delivered_to_gcs']/msent if msent else None
     return r
```

---

## `Y5-C07` — `train_joint_radio_v345.py` chưa được vá theo V386–V387 (thiếu `radio_idle_baseline_j`, dính count-farming, oscillation farming, pha loãng công suất)

- **Phân loại (`Bug_Class`):** `CODE_BUG` (`HIGH`)
- **Khả năng chạm tới (`Reachability`):** `LEGACY`
- **Trạng thái V387 (`V387_Status`):** `UNFIXED_IN_V387`
- **Vị trí (`File & Line`):** `scripts/gpu/train_joint_radio_v345.py:180-190, 212-215` (300 LOC -> ~320 LOC `<= 500`)

### 1. Nguyên nhân gốc (Root Cause)
`train_joint_radio_v345.py` bị bỏ sót khi V386–V387 vá `train_one_hop_power_v365.py`: không truyền `radio_idle_baseline_j` vào `_reward_from_novel_gcs_evidence_v362`, dùng `delta_gcs_max`/`delta_peer_max` (dính count-farming + 256×), chạy `WarpParallelMissionV288` với `once_per_cell=0`, và chia công suất trung bình cho tổng số bước thay vì `powered_sample_v387`.

### 2. Bản vá tận gốc (`<= 500 LOC/file`)
Đồng bộ `train_joint_radio_v345.py` dùng `funded_idle_baseline_v386`, `gcs_information_gain_v387` (đã vá ở `Y5-C02`), `zhang_once_per_cell_v387=True`, và `powered_sample_v387` / `mean_active_power_v387` từ `one_hop_metrics_v387.py`.

```diff
--- a/scripts/gpu/train_joint_radio_v345.py
+++ b/scripts/gpu/train_joint_radio_v345.py
@@ -186,5 +186,8 @@
+        from scripts.gpu.one_hop_energy_ledger_v386 import funded_idle_baseline_v386
+        active=obs[...,9].detach().cpu()>.5
+        idle_base=funded_idle_baseline_v386(world,active,float(getattr(world.params,'idle_power_w',0.2)))
         reward=_reward_from_novel_gcs_evidence_v362(mission,novel,peer,radio_energy,tries,
-              failed=wp.to_torch(world.buffers['failed']))
+              failed=wp.to_torch(world.buffers['failed']),radio_idle_baseline_j=idle_base)
@@ -211,3 +214,6 @@
-        hello_power_sum+=float(p_hello.sum())
-        data_power_sum+=float(p_data.sum())
+        from scripts.gpu.one_hop_metrics_v387 import powered_sample_v387
+        sh,sd,na,_,_=powered_sample_v387(p_hello,p_data,active)
+        hello_power_sum+=sh;data_power_sum+=sd;active_samples+=na
```

---

## `Y5-C10` — Lỗi chuẩn hóa quan sát `mission_v79_reset_obs.py`: `obs[11]` bão hòa ở `16.7%`, `obs[13]` chia cho `7.0` (`max=6/7`)

- **Phân loại (`Bug_Class`):** `CODE_BUG` (`HIGH`)
- **Khả năng chạm tới (`Reachability`):** `SHARED_CORE`
- **Trạng thái V387 (`V387_Status`):** `UNFIXED_IN_V387`
- **Vị trí (`File & Line`):** `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py:208-238` (303 LOC -> ~306 LOC `<= 500`)

### 1. Nguyên nhân gốc & bản vá tận gốc (`<= 500 LOC/file`)
Khi `dims.enable_data_mule != 0`, `dirty_cnt` đếm trên `N_UAV * NUM_CELLS = 2400` ô nhưng chia `NUM_CELLS = 400`, làm bão hòa cứng `1.0` ở `16.7%`. Ở dòng `238`, `rcount` bỏ qua `peer == u` (tối đa `N_UAV = 6`) nhưng chia `7.0` (chặn ở `6/7 = 0.857`).

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py
@@ -213,7 +213,8 @@
             for cid in range(NUM_CELLS):
                 if int(net.ledger_gen[e, u, org, cid]) > int(net.ack_origin_gen[e, u, N_UAV, base + cid]):
                     dirty_cnt += 1
-        obs[e, u, 11] = wp.min(1.0, float(dirty_cnt) / float(NUM_CELLS))
+        dirty_cap = (N_UAV * NUM_CELLS) if dims.enable_data_mule != 0 else NUM_CELLS
+        obs[e, u, 11] = wp.min(1.0, float(dirty_cnt) / float(dirty_cap))
@@ -235,5 +236,5 @@
             if net.route_hop[e, u, peer] >= 0 and net.route_expiry[e, u, peer] > net.now[e]:
                 rcount += 1
-        obs[e, u, 13] = float(rcount) / 7.0
+        obs[e, u, 13] = float(rcount) / float(N_UAV)
```


---

# WAVE 2 — MEDIUM & LOW SEVERITY (`Y5-C08`, `Y5-C09`, `Y5-C11`, `Y5-C12`, `Y5-C13`, `Y5-C14`, `Y5-C16`, `Y5-C15`)

## `Y5-C08` — `one_hop_episode_metrics_v383.py` dùng `gcs_tp`/`gcs_fp_ever` chốt cứng và `effective_runtime_manifest_v378.py` thiếu kiểm toán cờ V386/V387

- **Phân loại (`Bug_Class`):** `CODE_BUG` (`MEDIUM`)
- **Khả năng chạm tới (`Reachability`):** `ACTIVE_NEIGHBOR82`
- **Trạng thái V387 (`V387_Status`):** `PARTIAL_FIX_V387`
- **Vị trí (`File & Line`):** `scripts/gpu/one_hop_episode_metrics_v383.py:26-31` (61 LOC), `scripts/gpu/effective_runtime_manifest_v378.py:34-40, 71-72` (91 LOC)

### 1. Nguyên nhân gốc & bản vá tận gốc (`<= 500 LOC/file`)
1. `one_hop_episode_metrics_v383.py:26-30` đọc `b['gcs_tp']` và `b['gcs_fp_ever']` (ever-latched) thay vì `gcs_tp_active` / `gcs_fp`, và không tách `mission_return` khỏi shaping/năng lượng.
2. `effective_runtime_manifest_v378.py:34-40, 71-72` không ghi nhận các cờ V386–V387 (`zhang_once_per_cell_v387`, `network_information_gain_reward_v387`, `idle_power_w`, `rx_power_w`, `funded_idle_baseline_v386`), và dòng `71-72` kiểm tra `ds_aoi_eta > 0` mà không kiểm tra `zhang_max_fusion_v364`.

```diff
--- a/scripts/gpu/one_hop_episode_metrics_v383.py
+++ b/scripts/gpu/one_hop_episode_metrics_v383.py
@@ -24,13 +24,18 @@
     for e in np.flatnonzero(done):
         targets=int(b['truth'].numpy()[e].sum())
-        tp=int(b['gcs_tp'].numpy()[e].sum())
+        tp=int((b['gcs_tp_active'] if 'gcs_tp_active' in b else b['gcs_tp']).numpy()[e].sum())
+        fp=int((b['gcs_fp'] if 'gcs_fp' in b else b['gcs_fp_ever']).numpy()[e].sum())
+        comp=b['reward_components'].numpy()[e]
         record=dict(world=int(e),episode_id=int(b['episode_id'].numpy()[e]),
             length_steps=int(b['episode_step'].numpy()[e]),
             return_=float(returns[e]),gcs_true_positives=tp,
-            gcs_false_positives=int(b['gcs_fp_ever'].numpy()[e].sum()),
+            mission_return=float(comp[0]+comp[2]+comp[3]+comp[4]+comp[5]),
+            gcs_false_positives=fp,
+            gcs_fp_ever=int(b['gcs_fp_ever'].numpy()[e].sum()),
             target_coverage=tp/targets if targets else None,
             termination_reason=int(b['termination_reason'].numpy()[e]),
             terminated=bool(b['terminated'].numpy()[e]),truncated=bool(b['truncated'].numpy()[e]))
--- a/scripts/gpu/effective_runtime_manifest_v378.py
+++ b/scripts/gpu/effective_runtime_manifest_v378.py
@@ -69,7 +69,11 @@
             'ds_fusion': ('max_by_origin_counts' if p['zhang_max_fusion_v364']
                           else 'sum_by_origin_counts'),
             'xue_style_aoi_decay_in_ds': bool(
-                not p['static_raw_count'] and float(p['ds_aoi_eta']) > 0),
+                float(p['ds_aoi_eta']) > 0 and (not p['static_raw_count'] or bool(p.get('allow_zhang_max_with_aoi', False)))),
+            'zhang_once_per_cell_v387': bool(p.get('zhang_once_per_cell_v387', False)),
+            'network_information_gain_reward_v387': bool(p.get('network_information_gain_reward_v387', False)),
+            'funded_idle_baseline_v386': bool(run_settings.get('funded_idle_baseline_v386', True)),
+            'idle_power_w': float(run_settings.get('idle_power_w', 0.2)),
+            'rx_power_w': float(run_settings.get('rx_power_w', 0.25)),
```

---

## `Y5-C09` — Production Neighbor82 ép `ds_aoi_eta=0.0`, `mission_v79.py:146` hardcode `aoi_ewma=True`, và count-aging lệch khỏi Xue et al. (2026) Eq. (9)

- **Phân loại (`Bug_Class`):** `RESEARCH_DESIGN` (`MEDIUM`) + `CODE_BUG` (`aoi_ewma=True` hardcode & Xue Eq. 9 mass discount)
- **Khả năng chạm tới (`Reachability`):** `ACTIVE_NEIGHBOR82`
- **Trạng thái V387 (`V387_Status`):** `UNFIXED_IN_V387`
- **Vị trí (`File & Line`):** `scripts/gpu/one_hop_world_v365.py`, `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:146`, `research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py:15-16`

### 1. Nguyên nhân gốc & bản vá (`RESEARCH_DESIGN` Ablation Switch + `CODE_BUG`, `<= 500 LOC/file`)
- **`CODE_BUG`**: `mission_v79.py:146` truyền cứng `aoi_ewma=True`, ép `mac_delivery_v383.py` vào nhánh `gen > old_g` ngay cả khi `static_raw_count=True`; sửa thành `aoi_ewma=not bool(params.static_raw_count)`.
- **`RESEARCH_DESIGN` (Ablation Switch)**: Thêm `allow_zhang_max_with_aoi: bool = False` và `ds_aging_mode: str = "xue_mass_discount"` (`"xue_mass_discount"` vs `"legacy_count_aging"`). Khi bật `allow_zhang_max_with_aoi=True`, hàm `_fuse_uq88_v364` giữ `static_raw_count=True` cho đếm tích lũy nhưng chiết khấu trực tiếp **khối tin Shafer** theo Xue (2026) Eq. (9): $m'(F) = e^{-\eta \Delta t} \cdot m_0(F)$, $m'(\Theta) = 1 - m'(T) - m'(F)$ thay vì suy giảm số đếm.

---

## `Y5-C11` — Actor 88D/89D/90D chỉ quan sát 1 ô DS `50 m × 50 m` (`0.25%` bản đồ, `1/11` FoV)

- **Phân loại (`Bug_Class`):** `RESEARCH_DESIGN` (`MEDIUM`)
- **Khả năng chạm tới (`Reachability`):** `ACTIVE_NEIGHBOR82`
- **Trạng thái V387 (`V387_Status`):** `UNFIXED_IN_V387`
- **Vị trí (`File & Line`):** `research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py:33-41` (70 LOC -> ~125 LOC `<= 500`)

### 1. Nguyên nhân gốc & bản vá thiết kế (`RESEARCH_DESIGN` Ablation Switch)
Giữ chế độ mặc định `local_ds_obs_mode = "single_cell_zhang_2d"` (2D) cho tương thích ABI 88D/89D/90D, đồng thời cung cấp công tắc ablation `local_ds_obs_mode = "patch3x3_compass_22d"` gồm lưới `3×3` quanh tâm UAV (`18D`: `[m_T, m_U]` mỗi ô, ngoài biên gán `[0.0, 1.0]`) và `4D` la bàn trung bình $m(U)$ theo 4 hướng trong bán kính FoV `100 m`.

---

## `Y5-C12` — `metrics_v313.py` bỏ qua `control_lost > 0` trên Neighbor82, bỏ qua `v383_control_lost_total` qua các lần reset, và rò rỉ 5 khóa `all_at_stop_*` DSDV

- **Phân loại (`Bug_Class`):** `CODE_BUG` (`MEDIUM`)
- **Khả năng chạm tới (`Reachability`):** `ACTIVE_NEIGHBOR82`
- **Trạng thái V387 (`V387_Status`):** `UNFIXED_IN_V387`
- **Vị trí (`File & Line`):** `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:33-35, 74-77, 120-124` (182 LOC -> ~192 LOC `<= 500`)

### 1. Bản vá tận gốc (`<= 500 LOC/file`)
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py
@@ -33,3 +33,7 @@
     for key in list(result):
         if key.startswith('active_dsdv_'):
             result['legacy_storage_' + key[len('active_dsdv_'):]] = result.pop(key)
+        elif key.startswith('all_at_stop_trigger_'):
+            result['legacy_storage_' + key] = result.pop(key)
+        elif key in ('all_at_stop_control_enqueued', 'all_at_stop_control_fifo_lost'):
+            result['neighbor82_hello_fifo_' + key[len('all_at_stop_control_'):]] = result.pop(key)
@@ -74,4 +78,5 @@
     control_lost = get('dsdv_control_lost')
+    total_control_lost = get('v383_control_lost_total') + control_lost
     control_backlog = net.data['dsdv_ctrl_count'].numpy().astype(np.int64)
-    if np.any(control_lost > 0) and net.routing_profile == 'dsdv':
-        raise RuntimeError('Bounded Warp DSDV control FIFO dropped packet(s); source parity INVALID')
+    if np.any(total_control_lost > 0) and net.routing_profile in ('dsdv', 'neighbor82'):
+        raise RuntimeError(f'Bounded Warp control FIFO dropped {int(total_control_lost.sum())} packet(s); metrics INVALID')
```

---

## `Y5-C13` — `ds_correlation_mitigation.py` tách rời khỏi Warp runtime; `sensor_revisit_cooldown_steps=0` mặc định gây nổ xác nhận giả ($m(F)=0.9600 \ge 0.95$ sau 2 hit)

- **Phân loại (`Bug_Class`):** `RESEARCH_DESIGN` (`MEDIUM`)
- **Khả năng chạm tới (`Reachability`):** `SHARED_CORE`
- **Trạng thái V387 (`V387_Status`):** `UNFIXED_IN_V387`
- **Vị trí (`File & Line`):** `research/zhang_xue/src/zhang_xue/belief/ds_correlation_mitigation.py:1-60`, `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:82`, `research/zhang_xue/src/zhang_xue/environment/configuration.py:85`

### 1. Bản vá thiết kế (`RESEARCH_DESIGN` Opt-in + Runtime Integration, `<= 500 LOC/file`)
Tích hợp trọng số suy giảm tương quan thời gian AR(1) $w = \frac{1-\rho^{\Delta t}}{1+\rho^{\Delta t}}$ (`ds_temporal_rho_hat: float = 0.0` mặc định để giữ nguyên baseline i.i.d., bật `0.7` cùng `sensor_revisit_cooldown_steps: int = 5` trong cấu hình chuẩn hóa/ablation Neighbor82) trực tiếp vào `_sense_visible_lane_v249` khi cộng `p` / `n`.

---

## `Y5-C14` — `_extra_swept_penalty_v306` phạt va chạm quét $O(k^2)$ (`extra_pair += 2`) bất đối xứng với va chạm điểm cuối

- **Phân loại (`Bug_Class`):** `CODE_BUG` (`MEDIUM`)
- **Khả năng chạm tới (`Reachability`):** `SHARED_CORE`
- **Trạng thái V387 (`V387_Status`):** `UNFIXED_IN_V387`
- **Vị trí (`File & Line`):** `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:183-210` (210 LOC -> ~224 LOC `<= 500`)

### 1. Bản vá tận gốc (`<= 500 LOC/file`)
Thay `extra_pair += 2` bằng bitmask 6-UAV `swept_pair_mask` và loại trừ `end_pair_mask` (các UAV đã va chạm điểm cuối) để mỗi UAV vi phạm chỉ bị phạt tối đa 1 lần ($O(k)$, trần $6 \times \omega_3 = 180.0$).

---

## `Y5-C16` — Lỗi tương đương CPU/GPU & legacy: oracle pin `observations.py:129`, CPU `delivery.py:100-105`, reset `prior_hello/data=0.1 W`, và `_obstacle3_v332` trả `(0,0,0)`

- **Phân loại (`Bug_Class`):** `CODE_BUG` (`MEDIUM`)
- **Khả năng chạm tới (`Reachability`):** `LEGACY`
- **Trạng thái V387 (`V387_Status`):** `UNFIXED_IN_V387`
- **Vị trí (`File & Line`):** `research/zhang_xue/src/zhang_xue/environment/observations.py:129`, `research/zhang_xue/src/zhang_xue/communication/delivery.py:100-105`, `scripts/gpu/train_one_hop_power_v365.py:395-396`, `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:37-77, 157`

### 1. Bản vá tận gốc (`<= 500 LOC/file`)
1. `observations.py:129`: Xóa nhánh đọc oracle `self.battery_j[p_id] > 0.0`, chỉ dựa vào hạn tuyến HELLO cục bộ.
2. `delivery.py:100-105`: Đồng bộ với `mac_delivery_v383.py` — khi `not aoi_ewma_end_to_end` (tức `static_raw_count=True`), hợp nhất `max(ledger_pos, n_p)` / `max(ledger_neg, n_n)` thay vì ghi đè đơn thuần theo `gen_ts > old_g`.
3. `train_one_hop_power_v365.py:395-396`: Thay `POWER_REF` bằng `init_hello_w = min(POWER_REF, float(max_learned_power_w))` và `init_data_w = min(POWER_REF, float(max_learned_power_w))` khi reset `prior_hello` / `prior_data`.
4. `zhang_obstacle3_v332.py:157`: Dùng thống nhất `_obstacle3_v385` (padding `(1,1,1)` và vector bề mặt `(edx, edy)`) cho cả Neighbor82 và DSDV/HELLO110.

---

## `Y5-C15` — Sai lệch công thức KPI phụ trợ trong `dual_fidelity_eval.py`, `source_workload_v330.py` và `v177_model_metrics.py`

- **Phân loại (`Bug_Class`):** `CODE_BUG` (`LOW`)
- **Khả năng chạm tới (`Reachability`):** `LEGACY`
- **Trạng thái V387 (`V387_Status`):** `UNFIXED_IN_V387`
- **Vị trí (`File & Line`):** `uav_network/experiments/dual_fidelity_eval.py:41, 75-78, 90, 94`, `research/zhang_xue/src/zhang_xue/gpu/source_workload_v330.py:125`, `scripts/gpu/v177_model_metrics.py:98`

### 1. Bản vá tận gốc (`<= 500 LOC/file`)
1. `dual_fidelity_eval.py`: Chuẩn hóa trọng số `p95_aoi` trên đúng tập các episode có `p95_aoi_s is not None` (hoặc tính phân vị gộp khi có `aoi_samples_s`); lấy `horizon_s` từ episode thay vì hardcode `120.0`; và yêu cầu `e.total_targets > 0 and e.targets_delivered >= e.total_targets and safety_ok` cho `mission_success`.
2. `source_workload_v330.py:125`: Trả `None` (thay vì `0.`) khi `generated == 0`.
3. `v177_model_metrics.py:98`: Tham số hóa `num_targets: int = 15` thay vì hardcode `v <= 15`.

---

# BỘ KIỂM THỬ HỒI QUY KHÔNG MOCK (NON-MOCKED REGRESSION TESTS)

Đặt tại `tests/regression/test_domain_y5_v387.py` (`<= 280 LOC`), chạy trực tiếp trên Warp CPU/GPU world thật (không mock):

1. **`test_y5_c01_c02_c03_c05_reward_anti_farming_and_failed_guard`**:
   - Khởi tạo cả `make_one_hop_world_v365(neighbor82_v377=False)` (DSDV/HELLO110) và `neighbor82_v377=True`: xác nhận `network_information_gain_reward_v387` và `zhang_once_per_cell_v387` đều mặc định `True`.
   - Bắn lặp 10 bước trên cùng 1 ô (kể cả khi `m(F)` dao động qua ngưỡng): xác nhận `r2` chỉ cộng tối đa 1 lần/ô và `gcs_information_gain_v387` có tổng tích lũy $\le 400.0$.
   - Gắn `failed[0] = 1` ở bước $t$: xác nhận `gcs_min_u_v387` không bị giảm và `gcs_info_delta_v387[0, :] == 0.0`.
   - Kiểm tra với `static_raw_count=0, eta=0.02, dt_s=0.5`: `mission_v288` và `gcs_information_gain_v387` khớp chính xác `wp.exp(-eta * age) / 256.0` và `mac_delivery_v383` không phóng đại `256×`.
2. **`test_y5_c06_c08_c12_c17_metrics_and_no_none_crash`**:
   - Chạy `train_one_hop_power_v365` kết thúc đúng ở `steps = horizon` với `dt_s = 0.5` và 1 episode có `cohort_invalid=True` + 1 episode hợp lệ: xác nhận `neighbor82_completed_gcs_v387['completed_pdr_percent']` không bị khóa `None` bởi episode invalid, `active_uav_seconds` nhân đúng `0.5`, và `compare_neighbor82_power_v377` / `compare_rf100_learner_v375` xử lý an toàn trường hợp `mean_p_hello_w is None` không bị `TypeError`.
   - Xác nhận `read_neighbor82_production_metrics_v381` ném `RuntimeError` nếu `v383_control_lost_total > 0` và không chứa khóa `all_at_stop_trigger_*`.
3. **`test_y5_c10_c14_c16_obs_safety_and_cpu_gpu_parity`**:
   - Bơm 400 ô bẩn khi `enable_data_mule=1`: xác nhận `obs[11] == 400 / 2400` (`0.1667`, không bão hòa `1.0`) và `obs[13] == 1.0` khi đủ 6 peer.
   - Cho 6 UAV cắt đường nhau giữa bước: xác nhận phạt swept bị chặn ở `-180.0` (không phải `-900.0`).
   - Cho UAV đồng đội hết pin trên CPU env: xác nhận `observations.py` không rò rỉ `battery_j[p_id]` trước khi HELLO route hết hạn, và `prior_hello` reset không vượt `max_learned_power_w = 0.05`.

---

# BẢNG KIỂM TRA ĐỘ PHỦ 17/17 LỖI XÁC MINH (`Y5-C01` – `Y5-C17`)

| ID | Mức độ | `Bug_Class` | `Reachability` | `V387_Status` | Wave | Tệp đích chính (`<= 500 LOC/file`) | Trạng thái |
| :--- | :---: | :--- | :--- | :--- | :---: | :--- | :---: |
| `Y5-C01` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `NEW_IN_V387` | Wave 0 | `gcs_information_gain_v387.py`, `one_hop_world_v365.py` | Đã thiết kế |
| `Y5-C02` | CRITICAL | `CODE_BUG` | `SHARED_CORE` | `PARTIAL_FIX_V387` | Wave 0 | `one_hop_world_v365.py`, `train_joint_radio_v345.py` | Đã thiết kế |
| `Y5-C03` | CRITICAL | `CODE_BUG` | `SHARED_CORE` | `PARTIAL_FIX_V387` | Wave 0 | `one_hop_world_v365.py`, `mission_v288.py` | Đã thiết kế |
| `Y5-C04` | HIGH | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | `NEW_IN_V387` | Wave 1 | `mission_v288.py`, `gcs_information_gain_v387.py` | Đã thiết kế |
| `Y5-C05` | HIGH | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V387` | Wave 1 | `mission_v288.py`, `gcs_information_gain_v387.py`, `mac_delivery_v383.py` | Đã thiết kế |
| `Y5-C06` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V387` | Wave 1 | `one_hop_metrics_v387.py`, `train_one_hop_power_v365.py` | Đã thiết kế |
| `Y5-C07` | HIGH | `CODE_BUG` | `LEGACY` | `UNFIXED_IN_V387` | Wave 1 | `train_joint_radio_v345.py` | Đã thiết kế |
| `Y5-C08` | MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V387` | Wave 2 | `one_hop_episode_metrics_v383.py`, `effective_runtime_manifest_v378.py` | Đã thiết kế |
| `Y5-C09` | MEDIUM | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | Wave 2 | `mission_v79.py`, `mission_v79_parameters.py`, `one_hop_world_v365.py` | Đã thiết kế |
| `Y5-C10` | HIGH | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V387` | Wave 1 | `mission_v79_reset_obs.py` | Đã thiết kế |
| `Y5-C11` | MEDIUM | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | Wave 2 | `zhang_local_ds_v280.py` | Đã thiết kế |
| `Y5-C12` | MEDIUM | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | Wave 2 | `metrics_v313.py` | Đã thiết kế |
| `Y5-C13` | MEDIUM | `RESEARCH_DESIGN` | `SHARED_CORE` | `UNFIXED_IN_V387` | Wave 2 | `mission_v79.py`, `ds_correlation_mitigation.py` | Đã thiết kế |
| `Y5-C14` | MEDIUM | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V387` | Wave 2 | `zhang_no_shield_v284.py` | Đã thiết kế |
| `Y5-C15` | LOW | `CODE_BUG` | `LEGACY` | `UNFIXED_IN_V387` | Wave 2 | `dual_fidelity_eval.py`, `source_workload_v330.py`, `v177_model_metrics.py` | Đã thiết kế |
| `Y5-C16` | MEDIUM | `CODE_BUG` | `LEGACY` | `UNFIXED_IN_V387` | Wave 2 | `observations.py`, `delivery.py`, `train_one_hop_power_v365.py`, `zhang_obstacle3_v332.py` | Đã thiết kế |
| `Y5-C17` | HIGH | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `NEW_IN_V387` | Wave 0 | `one_hop_metrics_v387.py`, `train_one_hop_power_v365.py`, `compare_rf100_learner_v375.py`, `compare_neighbor82_power_v377.py` | Đã thiết kế |
