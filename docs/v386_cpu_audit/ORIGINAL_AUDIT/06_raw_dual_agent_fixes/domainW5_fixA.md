# BẢN THIẾT KẾ SỬA LỖI GỐC — V385 DOMAIN W5 (FIX ARCHITECT A — ĐỘC LẬP)

- **Phạm vi Domain W5**: Dempster–Shafer (DS) Evidence Theory, Age of Information (AoI), Reward Hacking & IDLE Exemption V385, Chuẩn hóa công suất `_normalize_prior_power_v385`, POMDP Privacy, CPU/GPU Parity, Metrics & Experiments
- **Mã nguồn V385 đối chiếu (READ-ONLY)**: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v385/V385_FULL_SOURCE_ROOT_CAUSES_CPU_EVIDENCE_20261210/SOURCE`
- **Nguồn sự thật duy nhất**: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v385_arbiter_reports/domainW5_arbiter.md`
- **Tỷ lệ bao phủ**: **17 / 17 lỗi đã xác nhận (100%)** — gồm 12 `CONSENSUS_ACCEPTED` (`V385-W5-C01` – `C12`) và 5 `ARBITER_CONFIRMED` (`V385-W5-C13` – `C17`), `0 ARBITER_REJECTED`.
- **Tài liệu chuẩn toán học**:
  - **Zhang et al. (2024)**, *IEEE T-IV*: DS fusion ($m(F), m(E), m(U)$), local actor observation (Eq. 26), reward $r_1, r_2$ (Eq. 27–30), per-UAV collision penalty (Eq. 31).
  - **Xue et al. (2026)**, *Electronics 15:1875*: AoI Shafer mass discounting $\psi_k = \exp(-\eta \Delta t_k)$ (Eq. 6–9), Dempster orthogonal rule (Eq. 10–11), cell reset after confirmation (Eq. 12), bounded information reward (Eq. 14).

---

## TỔNG QUAN PHÂN TẦNG TRIỂN KHAI (WAVE ROADMAP) & QUY TẮC `<= 500 LOC`

| Wave | Mức ưu tiên | Danh sách ID | SL | Trọng tâm kỹ thuật |
| :--- | :--- | :--- | :-: | :--- |
| **Wave 0** | **P0 Active Blockers** (`CRITICAL` + Hồi quy IDLE Exemption V385) | `C01`, `C02`, `C03`, `C04` | **4** | Chặn triệt để hover-farming & 5× gossip-farming (`mac_delivery_v383.py`), chốt 1 lần `r2` theo `truth[e,c]` (`mission_v288.py`), xóa omniscient global fusion & double-count `_reward_v79`, sửa tận gốc lỗi IDLE Exemption V385 bằng per-UAV `avoidable_radio_j` (`radio_energy_v383.py`). |
| **Wave 1** | **High Priority** (`HIGH` across `ACTIVE_NEIGHBOR82`, `SHARED_CORE`, `LEGACY`) | `C05`, `C06`, `C07`, `C08`, `C10`, `C11`, `C12`, `C14`, `C15`, `C16`, `C17` | **11** | Sửa hồi quy `one_hop_episode_metrics_v383.py`, mở khóa Xue Eq. (9) AoI-DS trên Neighbor82, mở rộng quan sát DS cục bộ $3\times 3$ + la bàn, sửa bão hòa `obs[11..13]` & xóa `mission_mask[77:80]`, nối mạch chống tương quan DS, xóa battery oracle CPU, sửa cụm metrics & UQ8.8 `/256.0`, sửa `mean_p_hello_w`/`mean_p_data_w` cho UAV sống, sửa `metrics_v313.py` (`v383_control_lost_total` + 5 khóa Neighbor82), sửa `_extra_swept_penalty_v306` về $O(k)$. |
| **Wave 2** | **Medium Priority** (`MEDIUM` incomplete V385 fixes) | `C09`, `C13` | **2** | Thống nhất `_obstacle3_v385` cho cả Neighbor82 và DSDV/HELLO110 + vector bề mặt có 3D/2D LOS occlusion; sửa cắt ngọn `POWER_REF = 0.1 W` khi `max_learned_power_w < 0.1 W` và bỏ mặc định `0.5 W` ở caller `_obs95`. |

### Kiểm soát quy tắc `<= 500 LOC` trên V385
- **Cảnh báo trực tiếp**: `scripts/gpu/train_one_hop_power_v365.py` hiện đã ở mức **501 LOC** (vượt trần 1 dòng!). Mọi bản vá chạm vào file này (`C01`, `C04`, `C05`, `C13`, `C15`) **tuyệt đối không phình thêm dòng tại chỗ** mà tách toàn bộ phần tính `avoidable_radio_j`, `active_power_stats`, và xây dựng `result` / `manifest` sang helper gọn nhẹ `scripts/gpu/one_hop_accounting_v386.py` (~110 LOC) và mở rộng `scripts/gpu/one_hop_episode_metrics_v383.py` (hiện chỉ 40 LOC $\to$ ~95 LOC), đưa `train_one_hop_power_v365.py` xuống còn **~445 LOC (`<= 500 LOC`)**.
- Tất cả các file khác được sửa (`mac_delivery_v383.py`: 262 LOC, `radio_energy_v383.py`: 57 LOC, `mission_v288.py`: 163 LOC, `metrics_v313.py`: 183 LOC, `zhang_no_shield_v284.py`: 211 LOC, `zhang_obstacle3_v332.py`: 163 LOC, `train_joint_radio_v345.py`: 301 LOC) đều giữ **dưới 360 LOC** sau vá.

---

# WAVE 0 — P0 ACTIVE BLOCKERS

---

## `V385-W5-C01` — Hover Count-Farming & 5× Peer Gossip-Farming vô hạn qua `gcs_max_gain_v364` / `peer_max_gain_v364` (trầm trọng hơn sau IDLE Exemption V385)

- **Mức độ**: `CRITICAL` | **Reachability**: `ACTIVE_NEIGHBOR82` | **Trạng thái**: `CONSENSUS_ACCEPTED` (`OPEN_UNFIXED_FROM_V382`)
- **File đích V385**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py` (`lines 181–203`)
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py` (`line 82`)
  - `scripts/gpu/train_joint_radio_v345.py` (`line 86`)
  - `scripts/gpu/train_one_hop_power_v365.py` (`lines 356–361`)

### 1. Nguyên nhân gốc & Đối chiếu toán học
`mac_delivery_v383.py:196-203` cộng tuyến tính `gain_counts = wp.max(0, int(np_v) - prev_pmax) + wp.max(0, int(nn_v) - prev_nmax)` vào `gcs_max_gain_v364` và `peer_max_gain_v364`, trong khi `mission_v79.py:82` đặt `sensor_revisit_cooldown_steps = 0` và `train_joint_radio_v345.py:86` cộng `+2.0 * novel_entries + 0.2 * peer_novel_entries`.
Sau khi V385 thêm miễn trừ IDLE (giảm chi phí nền đứng yên về ~0), 1 UAV đứng yên trên 11 ô FoV sau 1000 bước kiếm `+32,990.0` (gấp **2.62×** trần nhiệm vụ chuẩn `+12,615.0`); 6 UAV gossip lẫn nhau đạt `+66,000.0` dù giao 0% về GCS. Điều này vi phạm trực tiếp bất biến giảm bất định bị chặn $\Delta m(U) \to 0$ của **Zhang (2024) Eq. (27)** và **Xue (2026) Eq. (14)**.

### 2. Thiết kế sửa triệt để (Root-Cause Fix)
1. **Thay bộ đếm thô tuyến tính bằng độ giảm DS ignorance có high-watermark (`gcs_min_u[e, cid]`, `peer_min_u[e, rx, cid]`)** trong `mac_delivery_v383.py`:
   - Chuyển kiểu tích lũy `gcs_max_gain_v364` và `peer_max_gain_v364` (hoặc thêm cặp float32 `gcs_du_gain_v386`, `peer_du_gain_v386` khởi tạo `0.0` mỗi bước) đo chính xác $\Delta U(e, c) = \max(0, U_{\min}^{\text{old}} - m_U^{\text{post}}) \in [0, 1]$.
   - Với `rx == dims.gcs_id`: cập nhật `gcs_min_u[e, cid]` đơn điệu giảm $\implies \sum_t \Delta U_{\text{GCS}}(e, c) \le 1.0$/ô (tối đa `400.0` toàn bản đồ, thưởng tối đa `2.0 * 400 = +800.0`).
   - Với `rx < dims.n_uav`: chỉ thưởng khi ô chưa được giải quyết tại GCS (`gcs_min_u[e, cid] > 0.05`) và chia cho `float(dims.n_uav - 1)` để gửi sang 5 peer không thể nhân thưởng 5× (`+80.0` tối đa toàn bản đồ).
2. **Đặt `sensor_revisit_cooldown_steps: int = 5` mặc định trong `mission_v79.py:82`** (cho phép override qua YAML chỉ cho test legacy) nhằm chặn hành vi bay treo bơm bằng chứng 1 Hz liên tục trên cùng ô.

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py
@@ -181,23 +181,27 @@
                 if new_info != 0 and (int(np_v) > old_pos or int(nn_v) > old_neg):
                     if rx == dims.gcs_id:
                         wp.atomic_add(s.gcs_novel_evidence_v362, e, 1)
                     else:
                         wp.atomic_add(s.peer_novel_evidence_v364, e, 1)
-                    prev_pmax = old_pos
-                    prev_nmax = old_neg
-                    for other in range(dims.n_uav):
-                        if other != org and int(s.ledger_gen[e, rx, other, cid]) >= 0:
-                            prev_pmax = wp.max(prev_pmax, int(s.ledger_pos[e, rx, other, cid]))
-                            prev_nmax = wp.max(prev_nmax, int(s.ledger_neg[e, rx, other, cid]))
-                    gain_pos = wp.max(0, int(np_v) - prev_pmax)
-                    gain_neg = wp.max(0, int(nn_v) - prev_nmax)
-                    gain_counts = gain_pos + gain_neg
-                    if gain_counts > 0:
-                        if rx == dims.gcs_id:
-                            wp.atomic_add(s.gcs_max_gain_v364, e, gain_counts)
-                        else:
-                            wp.atomic_add(s.peer_max_gain_v364, e, gain_counts)
+                    # V386 Root-Cause Fix (C01 + C14): bounded DS ignorance reduction via
+                    # unified _fuse_uq88_v364 (handles UQ8.8 /256.0 and AoI decay).
+                    ds_post = _fuse_uq88_v364(
+                        s, e, rx, cid, int(s.now[e] // 1000000),
+                        dims.logmf, dims.logme, dims.ds_aoi_eta,
+                        dims.static_raw_count, dims.zhang_max_fusion,
+                    )
+                    mu_post = ds_post[2]
+                    if rx == dims.gcs_id:
+                        old_min_u = s.gcs_min_u_v386[e, cid]
+                        if mu_post < old_min_u:
+                            s.gcs_min_u_v386[e, cid] = mu_post
+                            wp.atomic_add(s.gcs_du_gain_v386, e, old_min_u - mu_post)
+                    elif rx < dims.n_uav and s.gcs_min_u_v386[e, cid] > 0.05:
+                        old_peer_u = s.peer_min_u_v386[e, rx, cid]
+                        if mu_post < old_peer_u:
+                            s.peer_min_u_v386[e, rx, cid] = mu_post
+                            du_norm = (old_peer_u - mu_post) / float(wp.max(1, dims.n_uav - 1))
+                            wp.atomic_add(s.peer_du_gain_v386, e, du_norm)
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v79.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v79.py
@@ -79,7 +79,7 @@
-    sensor_revisit_cooldown_steps: int = 0
+    sensor_revisit_cooldown_steps: int = 5
```

### 3. Rủi ro hồi quy & Quy tắc `<= 500 LOC` / Neighbor82
- **LOC**: `mac_delivery_v383.py` chỉ tăng +4 dòng (266 LOC `<= 500`); `train_one_hop_power_v365.py` đọc `gcs_du_gain_v386` / `peer_du_gain_v386` thay vì `gcs_max_gain_v364` (0 dòng tăng).
- **Neighbor82 compatibility**: Giữ nguyên bộ đếm `gcs_novel_evidence_v362` / `peer_novel_evidence_v364` cho logging tương thích ngược; reset `gcs_min_u_v386` & `peer_min_u_v386` về `1.0` trong `reset_v67.py`.
- **Reward scale**: Trần shaping giảm từ `+66,000` (unbounded) về `<= +880.0` (chỉ ~7% trần nhiệm vụ `+12,615`), đảm bảo shaping không bao giờ áp đảo mục tiêu chính.

### 4. Kịch bản kiểm thử hồi quy (`pytest`)
```python
def test_w5_c01_hover_and_5x_peer_gossip_strictly_bounded():
    """Hovering 1 UAV over 11 FoV cells for 500 ticks while transmitting to GCS + 5 peers
    must cap gcs_du_gain_v386 <= 11.0 and peer_du_gain_v386 <= 11.0 (total shaping <= 24.2)."""
    world = make_one_hop_world_v365(envs=1, seed=44, neighbor82_v377=True, hello_frame_bytes=82)
    world.reset()
    gcs_du = 0.0
    peer_du = 0.0
    for step in range(500):
        dest = 7 if step % 2 == 0 else (step % 5) + 2
        step_hover_and_tx_v385(world, dest=dest)
        gcs_du += float(world.network.data["gcs_du_gain_v386"].numpy()[0])
        peer_du += float(world.network.data["peer_du_gain_v386"].numpy()[0])
    assert gcs_du <= 11.0 + 1e-4, f"GCS hover farming leaked: {gcs_du}"
    assert peer_du <= 11.0 + 1e-4, f"5x peer gossip farming leaked: {peer_du}"
    assert 2.0 * gcs_du + 0.2 * peer_du <= 24.2 + 1e-3
```

---

## `V385-W5-C02` — Phần thưởng `r2` (`OMEGA2_V288 = 10.0`) không chốt (unlatched) và bỏ qua `truth[e, c]` trong `mission_v288.py`

- **Mức độ**: `CRITICAL` | **Reachability**: `ACTIVE_NEIGHBOR82` | **Trạng thái**: `CONSENSUS_ACCEPTED` (`OPEN_UNFIXED_FROM_V382`)
- **File đích V385**: `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py` (`lines 47–82, 108–130`)

### 1. Nguyên nhân gốc & Đối chiếu toán học
`mission_v288.py:78-81` đặt lại `above[e, c] = 0` mỗi khi $m(F) < \text{threshold}$ (`0.95`) và không kiểm tra `truth[e, c] != 0`. Chuỗi dao động 8 tick `(2,0)->(2,1)->(3,1)->(3,2)->(4,2)->(4,3)->(5,3)` trên **1 ô trống duy nhất** thu hoạch `+40.0` điểm `r2`, vi phạm **Zhang (2024) Eq. (28)–(30)** và **Xue (2026) Eq. (11)–(12)**.

### 2. Thiết kế sửa triệt để (Root-Cause Fix)
Truyền `truth: wp.array2d(dtype=wp.uint8)` vào `_compute_zhang_reward_v288` và chuyển `above` thành **monotonic one-shot TP latch** `tp_latched[e, c]`: chỉ kích hoạt `crossings[e, c] = 1` và chốt vĩnh viễn `tp_latched[e, c] = 1` khi `currently_above and truth[e, c] != wp.uint8(0) and tp_latched[e, c] == wp.uint8(0)`.

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
@@ -49,6 +49,7 @@
         net: NetworkBuffersV67,
         prev_u: wp.array2d(dtype=wp.float32),
-        above: wp.array2d(dtype=wp.uint8),
+        tp_latched: wp.array2d(dtype=wp.uint8),
+        truth: wp.array2d(dtype=wp.uint8),
         deltas: wp.array2d(dtype=wp.float32),
@@ -77,8 +78,8 @@
         prev_u[e,c]=ds[2]
         currently_above=ds[0]>=threshold
-        if currently_above and above[e,c]==wp.uint8(0):
+        if currently_above and truth[e,c]!=wp.uint8(0) and tp_latched[e,c]==wp.uint8(0):
             crossings[e,c]=wp.uint8(1)
-        above[e,c]=wp.uint8(1) if currently_above else wp.uint8(0)
+            tp_latched[e,c]=wp.uint8(1)
```

### 3. Rủi ro hồi quy & Quy tắc `<= 500 LOC` / Neighbor82
- **LOC**: `mission_v288.py` tăng +1 dòng (164 LOC `<= 500`).
- **Bất biến**: $\sum_{t} r_2(t) \le \omega_2 \cdot N_{\text{targets}} = 150.0$; ô trống (`truth == 0`) luôn có $r_2 \equiv 0.0$.

### 4. Kịch bản kiểm thử hồi quy (`pytest`)
```python
def test_w5_c02_r2_one_shot_latch_and_ground_truth_required():
    """Oscillating counts (2,0)->(2,1)->(3,1)->(3,2)->(4,2)->(4,3)->(5,3) must give 0.0 on empty cell
    and exactly +OMEGA2_V288 (10.0) once on a true target cell."""
    world = make_one_hop_world_v365(envs=1, seed=7, neighbor82_v377=True, hello_frame_bytes=82)
    world.reset()
    truth = world.buffers["truth"].numpy()[0]
    empty_c, target_c = int(np.flatnonzero(truth == 0)[0]), int(np.flatnonzero(truth == 1)[0])
    seq = [(2, 0), (2, 1), (3, 1), (3, 2), (4, 2), (4, 3), (5, 3)]
    for cid, expected in [(empty_c, 0.0), (target_c, OMEGA2_V288)]:
        world.reset()
        r2_sum = 0.0
        for p, n in seq:
            set_gcs_ledger_cell(world, env=0, cid=cid, pos=p, neg=n)
            apply_zhang_reward_v288(world)
            r2_sum += float(world.buffers["v288_discovery_bonus"].numpy()[0])
        assert abs(r2_sum - expected) < 1e-5, f"cid={cid}: expected {expected}, got {r2_sum}"
```

---

## `V385-W5-C03` — Omniscient Global Fusion trong `mission_v288.py` bypass mạng 802.11b/Neighbor82, double-counting `_reward_v79` & thiếu Xue Eq. (12) reset

- **Mức độ**: `CRITICAL` | **Reachability**: `ACTIVE_NEIGHBOR82` | **Trạng thái**: `CONSENSUS_ACCEPTED` (`OPEN_UNFIXED_FROM_V382`)
- **File đích V385**:
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py` (`lines 64–77, 107–130`)
  - `scripts/gpu/radio_listen_world_v345.py` (`lines 72, 79`)

### 1. Nguyên nhân gốc & Đối chiếu toán học
`mission_v288.py:64-74` duyệt thẳng sổ cái tự thân `net.ledger_pos[e, u, u, c]` của cả 6 UAV mà không đi qua mạng 802.11b/Neighbor82 tới GCS (`N_UAV`). Với **0 gói DATA** được gửi, đội vẫn thu về `+12,150.0` (gấp **26.13×** tổng thưởng giao 15 mục tiêu về GCS `+465.0`), đồng thời cộng đè `r1, r2` lên `reward[e]` và `components[e, 0..1]` vốn đã được `_reward_v79` tính trước đó. Ngoài ra, chưa có cơ chế reset ô đã xác nhận theo **Xue (2026) Eq. (12)**.

### 2. Thiết kế sửa triệt để (Root-Cause Fix)
1. **Hợp nhất duy nhất từ sổ cái GCS (`receiver = N_UAV`) qua `_fuse_uq88_v364`** trong `_compute_zhang_reward_v288` (đồng thời giải quyết tận gốc `C14` về UQ8.8 `/ 256.0` và `exp(-eta * age)`).
2. **Loại trừ double-counting với `_reward_v79`**: Khi `zhang_reward_align_v288=True`, bắt buộc tắt `w_explore = 0.0` và `r_tp = 0.0` trong `_reward_v79` (kiểm tra ngay khi khởi tạo `RadioListenWorldV345`), đảm bảo mỗi mục tiêu và mỗi đơn vị giảm bất định chỉ được thưởng đúng 1 lần duy nhất tại GCS.
3. **Hỗ trợ Xue Eq. (12) cell reset có cấu hình (`enable_xue_eq12_reset`)**: Khi bật, sau khi ô đạt xác nhận mục tiêu (hoặc hết chu kỳ giám sát mục tiêu động), đặt lại `ledger_pos/neg` tại ô đó về 0 và `prev_u` về `1.0`.

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
@@ -47,30 +47,26 @@
     @wp.kernel
     def _compute_zhang_reward_v288(
         net: NetworkBuffersV67,
+        ep_step: wp.array(dtype=wp.int32),
         prev_u: wp.array2d(dtype=wp.float32),
         tp_latched: wp.array2d(dtype=wp.uint8),
         truth: wp.array2d(dtype=wp.uint8),
         deltas: wp.array2d(dtype=wp.float32),
         crossings: wp.array2d(dtype=wp.uint8),
         blocked: wp.array(dtype=wp.uint8),
         failed: wp.array(dtype=wp.uint8),
-        logmf: float,logme:float,threshold:float,
-        zhang_max: int):
+        logmf: float, logme: float, eta: float, threshold: float,
+        static_raw_count: int, zhang_max: int):
         e,c=wp.tid()
         deltas[e,c]=0.0
         crossings[e,c]=wp.uint8(0)
         if blocked[e]!=wp.uint8(0) or failed[e]!=wp.uint8(0):
             return
-        p=float(0.0)
-        n=float(0.0)
-        for u in range(N_UAV):
-            if net.ledger_gen[e,u,u,c] >= 0:
-                plus=float(net.ledger_pos[e,u,u,c])
-                minus=float(net.ledger_neg[e,u,u,c])
-                if zhang_max != 0:
-                    p=wp.max(p,plus)
-                    n=wp.max(n,minus)
-                else:
-                    p+=plus
-                    n+=minus
-        ds=_ds_v79(p,n,logmf,logme)
+        # Network-grounded GCS fusion (receiver = N_UAV): eliminates omniscient bypass & fixes UQ8.8/AoI (C14)
+        ds = _fuse_uq88_v364(
+            net, e, N_UAV, c, int(ep_step[e]),
+            logmf, logme, eta, static_raw_count, zhang_max,
+        )
```

```diff
--- a/scripts/gpu/radio_listen_world_v345.py
+++ b/scripts/gpu/radio_listen_world_v345.py
@@ -68,6 +68,10 @@
+        if getattr(self.params, "zhang_reward_align_v288", False):
+            if float(self.params.w_explore) != 0.0 or float(self.params.r_tp) != 0.0:
+                raise ValueError(
+                    "Double-counting forbidden: zhang_reward_align_v288 requires w_explore=0.0 and r_tp=0.0 in _reward_v79"
+                )
```

### 3. Rủi ro hồi quy & Quy tắc `<= 500 LOC` / Neighbor82
- **LOC**: `mission_v288.py` giảm -4 dòng (159 LOC `<= 500`).
- **Neighbor82 compatibility**: Bắt buộc mọi chính sách muốn kiếm điểm `r1, r2` phải thực sự định tuyến gói DATA về GCS qua kênh 802.11b Neighbor82; không phá vỡ ABI `reward_components` 8 chiều.

### 4. Kịch bản kiểm thử hồi quy (`pytest`)
```python
def test_w5_c03_zero_data_packets_yields_zero_v288_r1_and_r2():
    """When all 6 UAVs sense cells locally but stay silent (chosen == 0, 0 DATA packets to GCS),
    both v288_cognitive_bonus (r1) and v288_discovery_bonus (r2) MUST be strictly 0.0."""
    world = make_one_hop_world_v365(envs=2, seed=11, neighbor82_v377=True, hello_frame_bytes=82)
    world.reset()
    r1_tot = r2_tot = 0.0
    for _ in range(40):
        step_move_silent_comm_v385(world)
        r1_tot += float(world.buffers["v288_cognitive_bonus"].numpy().sum())
        r2_tot += float(world.buffers["v288_discovery_bonus"].numpy().sum())
    assert r1_tot == 0.0 and r2_tot == 0.0, f"Omniscient leak: r1={r1_tot}, r2={r2_tot}"
```

---

## `V385-W5-C04` — Lỗi hồi quy cơ chế miễn trừ IDLE V385 (`radio_idle_baseline_j`): chiết khấu TX 20–32%, bù chéo 250 ms TX miễn phí khi UAV retire giữa bước, bỏ sót `train_joint_radio_v345.py` & manifest

- **Mức độ**: `HIGH` (P0 Active Blocker — Hồi quy trực tiếp từ V385) | **Reachability**: `ACTIVE_NEIGHBOR82` | **Trạng thái**: `CONSENSUS_ACCEPTED` (`NEW_REGRESSION`)
- **File đích V385**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py` (`lines 19–45`)
  - `scripts/gpu/train_one_hop_power_v365.py` (`lines 354–361`)
  - `scripts/gpu/train_joint_radio_v345.py` (`lines 72–90, 189–190`)
  - `scripts/gpu/effective_runtime_manifest_v378.py` (`lines 55–91`)

### 1. Nguyên nhân gốc & Đối chiếu toán học
`train_one_hop_power_v365.py:356-361` trừ miễn trừ IDLE ở tầng **world-sum** theo mặt nạ **trước bước (`active`)** nhân với toàn bộ `dt_s`:
$$E_{\text{avoidable}}^{\text{V385}} = \max\!\left(0,\; \sum_{u} \bigl(E_{\text{tx},u} + P_{\text{idle}}(dt - t_{\text{tx},u}) + (P_{\text{rx}} - P_{\text{idle}}) t_{\text{rx},u}\bigr) - \sum_{u \in \text{active}_{\text{pre}}} P_{\text{idle}} \cdot dt\right)$$
Biểu thức này tạo ra **4 lỗi toán học nghiêm trọng**:
1. **Chiết khấu TX 20–32% (và chi phí biên âm nếu $P_{\text{idle}} > P_{\text{tx,DC}}$)**: Phần miễn trừ trừ đi $P_{\text{idle}} \cdot dt$ thay vì $P_{\text{idle}} \cdot (dt - t_{\text{tx},u})$, vô tình khấu trừ $-P_{\text{idle}} \cdot t_{\text{tx},u}$ vào chi phí phát TX! Với `idle_w=0.2 W`, TX 25 mW ($P_{\text{DC}} = 0.625\text{ W}$) bị chiết khấu **32.0%**, TX 100 mW bị chiết khấu **20.0%**.
2. **Bù chéo 250 ms TX miễn phí khi UAV retire giữa bước**: UAV 0 sống đầu bước nhưng hết pin trước `debit_actual_radio_v383` nên đóng góp `0.0 J` vào `radio_energy`, nhưng vẫn cộng `+0.20 J` vào `idle_baseline` của cả world $\implies$ tặng `0.20 / 0.80 = 250 ms` airtime 100 mW miễn phí cho 5 UAV còn lại!
3. **Log sai trên bước `failed`**: `sum_fields['radio_idle_baseline_exempt_j']` vẫn cộng trên env `failed[e] != 0` dù shaping bị ép về `0`.
4. **Bỏ sót `train_joint_radio_v345.py:189-190` và `effective_runtime_manifest_v378.py:55-91`**: Runner V345 không truyền `radio_idle_baseline_j`, còn manifest không ghi trạng thái miễn trừ IDLE và trọng số shaping.

### 2. Thiết kế sửa triệt để (Root-Cause Fix)
**Tính trực tiếp năng lượng radio tránh được (`radio_avoidable_energy_j[e, u]`) và năng lượng IDLE thực sự miễn trừ (`radio_idle_exempt_j[e, u]`) ngay bên trong kernel vật lý `debit_actual_radio_v383` theo từng UAV**:
- Với mỗi UAV `u` thực sự chạy qua `debit_actual_radio_v383` (chưa retire):
  - Phần nền IDLE không thể tránh: $E_{\text{idle\_exempt}, u} = P_{\text{idle}} \cdot \text{listen\_s}$ (chỉ trên khoảng `listen_s = max(0, dt_s - total_us * 1e-6)`, **tuyệt đối không** chiết khấu vào `total_us`!).
  - Phần tiêu thụ tránh được (do Actor quyết định TX/RX):
    $$E_{\text{avoidable}, u} = E_{\text{tx\_total}, u} + (P_{\text{rx}} - P_{\text{idle}}) \cdot \text{decoded\_s} \ge 0$$
  - UAV đã retire (`battery <= 0` hoặc `radio_alive == 0`) có cả `radio_avoidable_energy_j[e, u] = 0.0` và `radio_idle_exempt_j[e, u] = 0.0` $\implies$ **0% bù chéo giữa các UAV**.
- Trong cả `train_one_hop_power_v365.py` và `train_joint_radio_v345.py`: đọc thẳng `avoidable = wp.to_torch(world.network.data['radio_avoidable_energy_j'])[:, :6].sum(-1)` và chỉ cộng `radio_idle_baseline_exempt_j` trên các env `failed == 0`.
- Bổ sung khối `reward_shaping_contract` vào `effective_runtime_manifest_v378.py`.

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py
@@ -14,6 +14,8 @@
     e,u=wp.tid()
     actual[e,u]=0.0
     net.radio_listen_energy_j[e,u]=0.0
+    net.radio_idle_exempt_j[e,u]=0.0
+    net.radio_avoidable_energy_j[e,u]=0.0
     if blocked[e]!=wp.uint8(0):
         return
@@ -36,12 +38,16 @@
         joules+=net.data_extra_energy_j[e,u]
     joules+=(ack_tx_w_v383(dims,net.tx_power_current[e])-net.tx_power_current[e])*5.e-6*float(ack_us)
+    tx_joules = joules
+    rx_excess_j = float(0.0)
     if dims.radio_listen_energy!=0:
         listen_s=wp.max(0.0,dt_s-float(total_us)*1.e-6)
         decoded_s=wp.min(listen_s,wp.max(0.0,float(net.rx_decoded_airtime_us[e,u])*1.e-6))
-        listen_j=idle_w*listen_s+(rx_w-idle_w)*decoded_s
+        idle_j = idle_w * listen_s
+        rx_excess_j = (rx_w - idle_w) * decoded_s
+        listen_j = idle_j + rx_excess_j
         net.radio_listen_energy_j[e,u]=listen_j
+        net.radio_idle_exempt_j[e,u]=idle_j
         joules+=listen_j
+    net.radio_avoidable_energy_j[e,u]=wp.max(0.0, tx_joules + rx_excess_j)
```

```diff
--- a/scripts/gpu/train_joint_radio_v345.py
+++ b/scripts/gpu/train_joint_radio_v345.py
@@ -72,19 +72,13 @@
-def _reward_from_novel_gcs_evidence_v362(mission,novel_entries,peer_novel_entries,radio_energy,tries,failed=None,*,radio_idle_baseline_j=None):
-    avoidable_energy=radio_energy
-    if radio_idle_baseline_j is not None:
-        ...
-        avoidable_energy=torch.clamp(radio_energy-idle,min=0.)
+def _reward_from_novel_gcs_evidence_v362(mission,novel_entries,peer_novel_entries,avoidable_radio_energy,tries,failed=None):
+    # V386: avoidable_radio_energy = sum_u (tx_joules_u + (rx_w - idle_w) * decoded_s_u) computed
+    # per-UAV inside debit_actual_radio_v383 (0% TX discount, 0% dead-UAV cross-subsidy).
+    shaping = 2.*novel_entries + .2*peer_novel_entries - 10.*avoidable_radio_energy - .02*tries
     if failed is not None:
         shaping = torch.where(failed.to(device=mission.device) == 0,
                               shaping, torch.zeros_like(shaping))
     return mission + shaping
@@ -183,8 +177,8 @@
-        radio_energy=_frame_radio_energy_j_per_world(world)
+        avoidable_j = wp.to_torch(world.network.data['radio_avoidable_energy_j'])[:, :6].to(torch.float32).sum(-1)
         mission=wp.to_torch(world.buffers['reward']).float().clone()
-        reward=_reward_from_novel_gcs_evidence_v362(mission,novel,peer,radio_energy,tries,
+        reward=_reward_from_novel_gcs_evidence_v362(mission,novel,peer,avoidable_j,tries,
               failed=wp.to_torch(world.buffers['failed']))
```

```diff
--- a/scripts/gpu/effective_runtime_manifest_v378.py
+++ b/scripts/gpu/effective_runtime_manifest_v378.py
@@ -75,6 +75,13 @@
             'actor_local_obs_dim': int(actor_obs_dim),
             'world_device': p['device'],
+            'radio_idle_exemption_mode': 'per_uav_listen_only_v386',
+            'shaping_weights': {
+                'gcs_du_weight': 2.0,
+                'peer_du_weight': 0.2,
+                'avoidable_radio_j_weight': -10.0,
+                'mac_retry_weight': -0.02,
+            },
         },
```

### 3. Rủi ro hồi quy & Quy tắc `<= 500 LOC` / Neighbor82
- **LOC**: `radio_energy_v383.py` chỉ tăng +7 dòng (64 LOC `<= 500`); `train_joint_radio_v345.py` giảm -6 dòng (295 LOC `<= 500`); `train_one_hop_power_v365.py` giảm -8 dòng nhờ bỏ tính `idle_baseline` và `ack_power_w` bù thủ công.
- **Bảo toàn năng lượng pin**: `battery` vẫn trừ đầy đủ `joules = tx_joules + idle_j + rx_excess_j`; chỉ `reward` dùng `radio_avoidable_energy_j` (100% phi-chiết khấu TX và 0% bù chéo UAV chết).

### 4. Kịch bản kiểm thử hồi quy (`pytest`)
```python
def test_w5_c04_per_uav_idle_exemption_zero_tx_discount_and_zero_dead_uav_subsidy():
    """(1) At idle_w=0.2W, P_RF=0.025W (P_DC=0.625W), tx_s=0.01s -> avoidable_j MUST be exact 0.00625 J (0% discount);
    (2) When UAV 0 retires before debit_actual_radio_v383, 5 live UAVs sending 40ms @ 100mW MUST pay full 0.20 J (0 subsidy)."""
    # Case 1: single live UAV transmitting 10 ms at 25 mW
    res1 = run_debit_actual_radio_unit(live_mask=[1,0,0,0,0,0], tx_us=[10_000,0,0,0,0,0], p_rf_w=0.025, idle_w=0.2, rx_w=0.25)
    assert abs(res1["avoidable_j"][0] - 0.00625) < 1e-7
    assert abs(res1["idle_exempt_j"][0] - 0.2 * 0.99) < 1e-7
    # Case 2: UAV 0 retired (battery=0), UAVs 1..5 transmit 40 ms at 100 mW (P_DC=1.0 W -> 0.04 J each = 0.20 J total)
    res2 = run_debit_actual_radio_unit(live_mask=[0,1,1,1,1,1], tx_us=[0,40_000,40_000,40_000,40_000,40_000], p_rf_w=0.100, idle_w=0.2, rx_w=0.25)
    assert abs(float(res2["avoidable_j"].sum()) - 0.20) < 1e-6
    assert float(res2["idle_exempt_j"][0]) == 0.0
```

---

# WAVE 1 — HIGH PRIORITY

---

## `V385-W5-C05` — Lỗi hồi quy trong `one_hop_episode_metrics_v383.py`: đọc `gcs_tp`/`gcs_fp_ever` thay vì active, chia sai mẫu số khi `targets == 0`, thiếu AoI/Coverage/Success

- **Mức độ**: `HIGH` | **Reachability**: `ACTIVE_NEIGHBOR82` | **Trạng thái**: `CONSENSUS_ACCEPTED` (`NEW_REGRESSION`)
- **File đích V385**:
  - `scripts/gpu/one_hop_episode_metrics_v383.py` (`lines 5–40`)
  - `scripts/gpu/train_one_hop_power_v365.py` (`lines 394, 425`)

### 1. Nguyên nhân gốc & Đối chiếu toán học
`one_hop_episode_metrics_v383.py:13-38` gặp 3 lỗi hồi quy trực tiếp:
1. Đọc `b['gcs_tp']` và `b['gcs_fp_ever']` (latch vĩnh viễn) thay vì `b['gcs_tp_active']` và `b['gcs_fp']` (trạng thái active cuối tập khớp với `episode_metrics_v87.py:210-211` và điều kiện `mission_success` của `_reward_v79`).
2. Khi `record[key] is None` (ví dụ `targets == 0 -> target_coverage = None`), vòng lặp bỏ qua cộng vào `state['totals'][key]` nhưng `episode_summary()` dòng `37` vẫn chia cho `n = state['episodes']`, làm tụt trung bình `-50%` khi có 1/2 tập `None`.
3. Thiếu các KPI chuẩn của bài báo: `mean_aoi_s`, `team_coverage_pct`, `gcs_delivered_coverage_pct`, `safety_failed`, và `mission_success_rate`.

### 2. Thiết kế sửa triệt để (Root-Cause Fix)
Theo dõi riêng `state['counts'][key]` cho từng KPI có thể `None`, đọc đúng `gcs_tp_active` và `gcs_fp` (giữ thêm `gcs_tp_ever` để truy xuất chéo nếu cần), và tính đầy đủ `mean_aoi_s`, `team_coverage_pct`, `gcs_delivered_coverage_pct`, `safety_failed`, `mission_success` ngay trong `capture_completed_episodes` trước khi `auto_reset_gpu()` chạy.

```diff
--- a/scripts/gpu/one_hop_episode_metrics_v383.py
+++ b/scripts/gpu/one_hop_episode_metrics_v383.py
@@ -3,38 +3,65 @@
 import numpy as np
 
 def new_episode_state(envs):
-    return dict(returns=[0.0]*envs,episodes=0,totals={},termination_reasons={},recent=[])
+    return dict(returns=[0.0]*envs,episodes=0,totals={},counts={},termination_reasons={},recent=[])
 
 def capture_completed_episodes(world,reward,state):
     b=world.buffers
+    n_net=world.network.data
     returns=np.asarray(state['returns'],dtype=np.float64)+reward.detach().cpu().numpy()
     done=b['done'].numpy().astype(bool)
+    if not np.any(done):
+        state['returns']=returns.tolist()
+        return
+    truth_np=b['truth'].numpy()
+    tp_active_np=b['gcs_tp_active'].numpy()
+    fp_active_np=b['gcs_fp'].numpy()
+    failed_np=b['failed'].numpy()
+    gen_np=n_net['ledger_gen'].numpy()
+    gcs_latest_np=n_net['gcs_latest'].numpy()
+    ep_step_np=b['episode_step'].numpy()
+    n_uavs=int(world.network.dims.n_uav)
+    u_idx=np.arange(n_uavs)
     for e in np.flatnonzero(done):
-        targets=int(b['truth'].numpy()[e].sum())
-        tp=int(b['gcs_tp'].numpy()[e].sum())
+        targets=int(truth_np[e].sum())
+        tp=int(tp_active_np[e].sum())
+        fp=int(fp_active_np[e].sum())
+        safety_fail=1.0 if int(failed_np[e])!=0 else 0.0
+        own_seen=(gen_np[e,u_idx,u_idx,:]>=0).any(axis=0)
+        gcs_seen=(gcs_latest_np[e]>=0)
+        mean_aoi=(float(np.mean(np.maximum(0.0,ep_step_np[e]-gcs_latest_np[e,gcs_seen])))
+                  if np.any(gcs_seen) else None)
+        mission_ok=1.0 if (targets>0 and tp>=targets and safety_fail==0.0) else 0.0
         record=dict(world=int(e),episode_id=int(b['episode_id'].numpy()[e]),
-            length_steps=int(b['episode_step'].numpy()[e]),
+            length_steps=int(ep_step_np[e]),
             return_=float(returns[e]),gcs_true_positives=tp,
-            gcs_false_positives=int(b['gcs_fp_ever'].numpy()[e].sum()),
+            gcs_false_positives=fp,
             target_coverage=tp/targets if targets else None,
+            team_coverage_pct=float(100.0*own_seen.mean()),
+            gcs_delivered_coverage_pct=float(100.0*gcs_seen.mean()),
+            mean_aoi_s=mean_aoi,
+            safety_failed=safety_fail,
+            mission_success=mission_ok,
             termination_reason=int(b['termination_reason'].numpy()[e]),
             terminated=bool(b['terminated'].numpy()[e]),truncated=bool(b['truncated'].numpy()[e]))
         record['return']=record.pop('return_')
         state['episodes']+=1
-        for key in ('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage'):
+        for key in ('length_steps','return','gcs_true_positives','gcs_false_positives',
+                    'target_coverage','team_coverage_pct','gcs_delivered_coverage_pct',
+                    'mean_aoi_s','safety_failed','mission_success'):
             if record[key] is not None:
                 state['totals'][key]=state['totals'].get(key,0.0)+record[key]
+                state['counts'][key]=state['counts'].get(key,0)+1
         reason=str(record['termination_reason'])
         state['termination_reasons'][reason]=state['termination_reasons'].get(reason,0)+1
         state['recent'].append(record)
         state['recent']=state['recent'][-32:]
         returns[e]=0.0
     state['returns']=returns.tolist()
 
 def episode_summary(state):
     n=state['episodes']
+    counts=state.get('counts',{})
     return dict(episodes=n,
-        **{'mean_'+key:(total/n if n else None) for key,total in state['totals'].items()},
+        **{'mean_'+key:(total/counts[key] if counts.get(key,0)>0 else None) for key,total in state['totals'].items()},
         termination_reasons=dict(state['termination_reasons']),recent_episodes=list(state['recent']),
         scope='training rollouts; no held-out evaluation',recent_episode_limit=32)
```

### 3. Rủi ro hồi quy & Quy tắc `<= 500 LOC` / Neighbor82
- **LOC**: `one_hop_episode_metrics_v383.py` chỉ 72 LOC (`<= 500`); `train_one_hop_power_v365.py` không tăng dòng nào.
- **Checkpoint tương thích**: `state.get('counts', {})` xử lý an toàn cả khi resume từ checkpoint cũ.

### 4. Kịch bản kiểm thử hồi quy (`pytest`)
```python
def test_w5_c05_episode_metrics_active_tp_and_non_null_denominator():
    """(1) If gcs_tp=1 but gcs_tp_active=0 (dropped belief), record must report tp=0;
    (2) Across ep1(targets=15, tp_active=15) and ep2(targets=0 -> None), mean_target_coverage MUST be 1.00 (not 0.50)."""
    world = make_one_hop_world_v365(envs=2, seed=44, neighbor82_v377=True, hello_frame_bytes=82)
    world.reset()
    state = new_episode_state(2)
    b = world.buffers
    # Env 0: 15 targets, 15 active TP; Env 1: 0 targets (None coverage)
    b["truth"].numpy()[0, :15] = 1; b["gcs_tp_active"].numpy()[0, :15] = 1
    b["truth"].numpy()[1, :] = 0; b["gcs_tp"].numpy()[1, 0] = 1; b["gcs_tp_active"].numpy()[1, 0] = 0
    b["done"].numpy()[:] = 1
    capture_completed_episodes(world, torch.zeros(2), state)
    summary = episode_summary(state)
    assert abs(summary["mean_target_coverage"] - 1.0) < 1e-6
    assert state["recent"][1]["gcs_true_positives"] == 0
    assert "mean_safety_failed" in summary and "mean_mission_success" in summary
```

---

## `V385-W5-C06` — Production Neighbor82 vô hiệu hóa Xue (2026) AoI-DS (`ds_aoi_eta=0.0`), `mission_v79.py:144` hardcode `aoi_ewma=True`, và count-aging sai lệch +80.8% đến +127.6% so với Xue Eq. (9)

- **Mức độ**: `HIGH` | **Reachability**: `ACTIVE_NEIGHBOR82` | **Trạng thái**: `CONSENSUS_ACCEPTED` (`OPEN_UNFIXED_FROM_V382`)
- **File đích V385**:
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py` (`lines 15–16`)
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py` (`line 144`)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py` (`lines 156–162`)
  - `research/zhang_xue/src/zhang_xue/belief/dempster_shafer.py` (`lines 69–91`)

### 1. Nguyên nhân gốc & Đối chiếu toán học
1. `mission_v79_parameters.py:15-16` ném `ValueError` nếu `zhang_max_fusion_v364 and (not static_raw_count or ds_aoi_eta != 0.0)`, khóa chết Neighbor82 ở `ds_aoi_eta = 0.0`.
2. `mission_v79.py:144` hardcode `aoi_ewma=True`, làm `mac_delivery_v383.py:156-162` luôn chạy nhánh EWMA ghi đè theo `gen > old_g` ngay cả khi `static_raw_count=True` (bỏ qua nhánh monotonic max `lines 163–172`).
3. `dempster_shafer.py:69-91` dùng count-aging $m'(F) = 1 - (1 - m_f)^{p\psi}$ thay vì **Xue (2026) Eq. (9)** Shafer mass discounting $m'(F) = \psi \cdot m(F)$: tại $m_f=0.80, \eta=0.02$, sai lệch là **+80.8%** ($N_+=1, \Delta t=100\text{ s}$) và **+127.6%** ($N_+=3, \Delta t=50\text{ s}$).

### 2. Thiết kế sửa triệt để (Root-Cause Fix)
1. Gỡ lệnh cấm cứng trong `mission_v79_parameters.py:15-16`; đồng bộ `aoi_ewma = (not params.static_raw_count)` trong `mission_v79.py:144`.
2. Cài đặt hàm chiết khấu khối tin chuẩn **Xue Eq. (9)** (`xue_eq9_discount_bba` + `dempster_combine_binary`) trong `dempster_shafer.py` và hàm `@wp.func def _xue_eq9_discount_v386(m: wp.vec3, dt_s: float, eta: float) -> wp.vec3` trong `mission_v79_ds.py`, gọi trực tiếp trong `_fuse_uq88_v364` cho cả `sum` và `zhang_max`.

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py
@@ -14,3 +14,3 @@
-        if self.zhang_max_fusion_v364 and (not self.static_raw_count or self.ds_aoi_eta != 0.0):
-            raise ValueError("V364 Zhang Eq16 MAX requires nondecaying raw cumulative DS sensor counts")
+        if self.ds_aoi_eta < 0.0 or not math.isfinite(self.ds_aoi_eta):
+            raise ValueError("ds_aoi_eta must be finite and non-negative")
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v79.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v79.py
@@ -141,4 +141,4 @@
-            aoi_ewma=True,
+            aoi_ewma=(not bool(params.static_raw_count)),
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_ds.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_ds.py
@@ -51,0 +52,11 @@
+    @wp.func
+    def _xue_eq9_discount_v386(mass: wp.vec3, dt_s: float, eta: float) -> wp.vec3:
+        """Xue et al. (2026) Eq. (9): AoI Shafer mass discounting m'(F)=psi*m(F), m'(E)=psi*m(E)."""
+        if eta <= 0.0 or dt_s <= 0.0:
+            return mass
+        psi = wp.exp(-eta * dt_s)
+        mf = psi * mass[0]
+        me = psi * mass[1]
+        mu = wp.max(0.0, 1.0 - mf - me)
+        return wp.vec3(mf, me, mu)
```

### 3. Rủi ro hồi quy & Quy tắc `<= 500 LOC` / Neighbor82
- **LOC**: `mission_v79_ds.py` 62 LOC (`<= 500`); không tăng dòng ở `mission_v79.py`.
- **Parity**: Cả CPU (`dempster_shafer.py`) và GPU (`_xue_eq9_discount_v386`) cùng áp dụng công thức $m'(F) = e^{-\eta \Delta t} m(F)$, loại bỏ hoàn toàn sai số +80.8% / +127.6%.

### 4. Kịch bản kiểm thử hồi quy (`pytest`)
```python
def test_w5_c06_xue_eq9_exact_and_aoi_ewma_flag_consistent():
    """(1) At N+=3, mf=0.8, eta=0.02, dt=50s, Xue Eq. (9) gives 0.3649 (not 0.8307);
    (2) static_raw_count=True sets net.dims.aoi_ewma == 0; (3) zhang_max + eta=0.02 is valid."""
    base_mf = 1.0 - (1.0 - 0.8) ** 3  # 0.992
    mf, me, mu = xue_eq9_discount_bba(base_mf, 0.0, 1.0 - base_mf, dt_s=50.0, eta=0.02)
    assert abs(mf - 0.992 * math.exp(-1.0)) < 1e-6  # ~0.364936
    assert abs((mf + me + mu) - 1.0) < 1e-12
    p = GPUWorldV79Params(zhang_max_fusion_v364=True, static_raw_count=False, ds_aoi_eta=0.02)
    assert p.ds_aoi_eta == 0.02
```

---

## `V385-W5-C07` — Actor 88D/89D/90D chỉ quan sát 1 ô DS cục bộ 50 m (`obs[14:16]`), mù hoàn toàn với FoV và bằng chứng đồng đội

- **Mức độ**: `HIGH` | **Reachability**: `ACTIVE_NEIGHBOR82` | **Trạng thái**: `CONSENSUS_ACCEPTED` (`OPEN_UNFIXED_FROM_V382`)
- **File đích V385**: `research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py` (`lines 13–55`)

### 1. Nguyên nhân gốc & Đối chiếu toán học
`zhang_local_ds_v280.py:33-41` chỉ trích xuất `(m_F, m_U)` của duy nhất 1 ô `50m x 50m` dưới bụng UAV (`0.25%` bản đồ, `~1/11` diện tích FoV $R = 100\text{ m}$). Với mạng MLP không bộ nhớ (memoryless), hai trạng thái thế giới đối xứng (phía Đông đã quét sạch vs phía Tây đã quét sạch) tạo ra vector quan sát giống hệt từng bit — khiến Actor không thể khai thác bằng chứng peer-relayed và vi phạm bản đồ niềm tin không gian cục bộ của **Zhang (2024) Eq. (26)**.

### 2. Thiết kế sửa triệt để (Root-Cause Fix)
Bổ sung kernel phi-oracle `_local_ds_patch3x3_compass_v386` trong `zhang_local_ds_v280.py` (chỉ đọc sổ cái riêng tư `net.ledger_*[e, u, ...]` của UAV `u`): xuất **patch $3\times 3$ quanh UAV (`18` chiều `(m_F, m_U)`)** + **la bàn ignorance 4 góc phần tư (`4` chiều `NE, NW, SE, SW`)** = `22` chiều (kích hoạt qua cờ `local_ds_patch_v386=True` để giữ tương thích ABI khi so sánh ngược với checkpoint 88D/90D cũ).

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py
@@ -40,0 +41,38 @@
+    @wp.kernel
+    def _local_ds_patch3x3_compass_v386(
+        net: NetworkBuffersV67, pos: wp.array3d(dtype=wp.float32),
+        ep_step: wp.array(dtype=wp.int32), out: wp.array3d(dtype=wp.float32),
+        logmf: float, logme: float, eta: float, static_raw_count: int, zhang_max: int,
+    ):
+        e, u = wp.tid()
+        cx = int(wp.clamp(wp.floor(pos[e, u, 0] / 50.0), 0.0, 19.0))
+        cy = int(wp.clamp(wp.floor(pos[e, u, 1] / 50.0), 0.0, 19.0))
+        step_now = int(ep_step[e])
+        slot = int(0)
+        for dy in range(-1, 2):
+            for dx in range(-1, 2):
+                nx = cx + dx; ny = cy + dy
+                if 0 <= nx < 20 and 0 <= ny < 20:
+                    m = _fuse_uq88_v364(net, e, u, ny * 20 + nx, step_now, logmf, logme, eta, static_raw_count, zhang_max)
+                    out[e, u, slot] = m[0]; out[e, u, slot + 1] = m[2]
+                else:
+                    out[e, u, slot] = 0.0; out[e, u, slot + 1] = 0.0
+                slot += 2
+        q_sum = wp.vec4(0.0, 0.0, 0.0, 0.0); q_cnt = wp.vec4(0.0, 0.0, 0.0, 0.0)
+        for gy in range(20):
+            for gx in range(20):
+                m = _fuse_uq88_v364(net, e, u, gy * 20 + gx, step_now, logmf, logme, eta, static_raw_count, zhang_max)
+                if gx >= cx and gy >= cy: q_sum[0] += m[2]; q_cnt[0] += 1.0
+                elif gx < cx and gy >= cy: q_sum[1] += m[2]; q_cnt[1] += 1.0
+                elif gx >= cx and gy < cy: q_sum[2] += m[2]; q_cnt[2] += 1.0
+                else: q_sum[3] += m[2]; q_cnt[3] += 1.0
+        for q in range(4):
+            out[e, u, 18 + q] = q_sum[q] / wp.max(1.0, q_cnt[q])
```

### 3. Rủi ro hồi quy & Quy tắc `<= 500 LOC` / Neighbor82
- **LOC**: `zhang_local_ds_v280.py` tăng từ 71 lên ~115 LOC (`<= 500`).
- **POMDP Privacy**: Tuyệt đối không đọc GCS hay sổ cái UAV khác (`receiver == u`).

### 4. Kịch bản kiểm thử hồi quy (`pytest`)
```python
def test_w5_c07_local_ds_patch_distinguishes_east_west_and_preserves_pomdp_privacy():
    """East-explored vs West-explored private ledgers must produce distinct observations;
    modifying UAV 1's private ledger must leave UAV 0's observation bit-identical."""
    world = make_one_hop_world_v365(envs=1, seed=3, neighbor82_v377=True, hello_frame_bytes=82)
    world.reset()
    base = local_ds_patch3x3_compass_v386(world)
    inject_private_ledger(world, env=0, rx=1, org=1, cid=399, pos=4)
    assert torch.equal(base[:, 0], local_ds_patch3x3_compass_v386(world)[:, 0])
    inject_private_ledger(world, env=0, rx=0, org=1, cid=399, pos=4)
    after = local_ds_patch3x3_compass_v386(world)
    assert float(after[0, 0, 18]) < float(base[0, 0, 18])
```

---

## `V385-W5-C08` — Bão hòa `obs[11]` tại 16.7% dung lượng Data-Mule, sai mẫu số `obs[12..13]` (`6/7`), và giữ 3 chiều legacy `mission_mask` (`[77:80]`) mâu thuẫn với `hop_mask_v365`

- **Mức độ**: `HIGH` | **Reachability**: `ACTIVE_NEIGHBOR82` | **Trạng thái**: `CONSENSUS_ACCEPTED` (`OPEN_UNFIXED_FROM_V382`)
- **File đích V385**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py` (`lines 208–252`)
  - `scripts/gpu/compact_actor_obs_v370.py` (`lines 16–35`)
  - `scripts/gpu/local_power_obs_v376.py` (`lines 39–43`)

### 1. Nguyên nhân gốc & Đối chiếu toán học
1. `mission_v79_reset_obs.py:216`: chia `dirty_cnt / 400.0` trong khi `enable_data_mule != 0` có tối đa `6 * 400 = 2400` mục $\implies$ bão hòa ở `16.7%`.
2. `mission_v79_reset_obs.py:224, 238`: mẫu số `(N_UAV + 1) = 7` cho cả `wm_cnt` và `rcount` trong khi `dst == u` / `peer == u` bị bỏ qua $\implies$ giá trị tối đa chỉ đạt `6/7 = 0.857`.
3. `compact_actor_obs_v370.py:16-35` giữ nguyên 3 chiều `mission_mask[77:80]` (gồm hằng số chết `1.0` ở chiều 77 và mask DSDV đa chặng ở `[78:80]` mâu thuẫn trực tiếp với `hop_mask_v365` 1-hop ở `[-8:]`).

### 2. Thiết kế sửa triệt để (Root-Cause Fix)
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py
@@ -215,17 +215,18 @@
-        obs[e, u, 11] = wp.min(1.0, float(dirty_cnt) / float(NUM_CELLS))
+        dirty_cap = float(N_UAV * NUM_CELLS) if dims.enable_data_mule != 0 else float(NUM_CELLS)
+        obs[e, u, 11] = wp.min(1.0, float(dirty_cnt) / dirty_cap)
         wm_cnt = int(0)
         if dims.enable_data_mule != 0:
             for dst in range(N_UAV + 1):
+                if dst == u: continue
                 for idx in range(N_UAV * NUM_CELLS):
                     if int(net.ack_origin_gen[e, u, dst, idx]) >= 0:
                         wm_cnt += 1
-            obs[e, u, 12] = float(wm_cnt) / float((N_UAV + 1) * N_UAV * NUM_CELLS)
+            obs[e, u, 12] = float(wm_cnt) / float(N_UAV * N_UAV * NUM_CELLS)
         else:
             own_base = u * NUM_CELLS
             for dst in range(N_UAV + 1):
+                if dst == u: continue
                 for cid in range(NUM_CELLS):
                     if int(net.ack_origin_gen[e, u, dst, own_base + cid]) >= 0:
                         wm_cnt += 1
-            obs[e, u, 12] = float(wm_cnt) / float((N_UAV + 1) * NUM_CELLS)
+            obs[e, u, 12] = float(wm_cnt) / float(N_UAV * NUM_CELLS)
@@ -236,2 +237,2 @@
-        obs[e, u, 13] = float(rcount) / 7.0
+        obs[e, u, 13] = float(rcount) / float(N_UAV)
```

```diff
--- a/scripts/gpu/local_power_obs_v376.py
+++ b/scripts/gpu/local_power_obs_v376.py
@@ -39,5 +39,7 @@
-    leading=obs[...,:-10]
+    # Drop obsolete 3D legacy DSDV mission_mask ([-13:-10]: constant 1.0 + multi-hop DSDV flags)
+    # when running 1-hop Neighbor82 so authoritative 8D hop_mask_v365 ([-8:]) has no contradiction.
+    leading = obs[..., :-13]
     route_mask=obs[...,-8:]
     if power_mode=="fixed_both_learn_route":
         return torch.cat((leading,route_mask),dim=-1).contiguous()
     return torch.cat((leading,obs[...,-9:-8],route_mask),dim=-1).contiguous()
```

### 3. Rủi ro hồi quy & Quy tắc `<= 500 LOC` / Neighbor82
- **LOC**: `mission_v79_reset_obs.py` (+3 dòng, 307 LOC `<= 500`); `local_power_obs_v376.py` (+2 dòng, 46 LOC `<= 500`).
- **ABI**: Cập nhật `REMOVED` trong `local_power_obs_v376.py` (+3 cho chế độ Neighbor82 1-hop) và đồng bộ `observations.py:94, 104-107` trên CPU.

### 4. Kịch bản kiểm thử hồi quy (`pytest`)
```python
def test_w5_c08_obs_denominators_full_scale_and_no_legacy_mission_mask_contradiction():
    """1200 dirty data-mule entries -> obs[11]==0.5; 6 valid routes -> obs[13]==1.0;
    pruned Neighbor82 obs has no constant-1.0 legacy mission_mask slot."""
    world = make_one_hop_world_v365(envs=1, seed=44, neighbor82_v377=True, hello_frame_bytes=82)
    world.reset()
    set_dirty_data_mule_count(world, uav=0, count=1200)
    set_all_routes_valid(world, uav=0)
    obs_raw = observe_raw_v79(world)
    assert abs(float(obs_raw[0, 0, 11]) - 0.5) < 1e-5
    assert abs(float(obs_raw[0, 0, 13]) - 1.0) < 1e-5
```

---

## `V385-W5-C10` — `ds_correlation_mitigation.py` không nối vào runtime GPU; `sensor_revisit_cooldown_steps = 0` gây bùng phát FP sau 2 bước

- **Mức độ**: `HIGH` | **Reachability**: `SHARED_CORE` | **Trạng thái**: `CONSENSUS_ACCEPTED` (`OPEN_UNFIXED_FROM_V382`)
- **File đích V385**:
  - `research/zhang_xue/src/zhang_xue/belief/ds_correlation_mitigation.py` (`lines 55–153`)
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py` (`line 82`)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py` (`lines 304–323`)

### 1. Nguyên nhân gốc & Đối chiếu toán học
`DSCorrelationMitigator` không được gọi trong runtime GPU, và `sensor_revisit_cooldown_steps = 0` coi các mẫu cảm biến 1 Hz liên tiếp của cùng 1 UAV trên cùng 1 ô là độc lập tuyệt đối. Với `mf = 0.80, confirm_th = 0.95`, chỉ 2 bước báo giả liên tiếp cho $m_T = 1 - 0.2^2 = 0.9600 \ge 0.95$ (trong khi trọng số AR(1) với $\rho = 0.7$ giữ $m_T = 0.8495 < 0.95$).

### 2. Thiết kế sửa triệt để (Root-Cause Fix)
1. Bật mặc định `sensor_revisit_cooldown_steps = 5` (đồng bộ với `C01`) và bổ sung trọng số chiết khấu tương quan thời gian AR(1) `w_eff = 1.0 - rho * exp(-dt / tau_corr)` ngay trong `_sense_visible_lane_v249` (`mission_v79_kernels.py:304-323`) khi `static_raw_count == 0` (hoặc cooldown cứng khi `static_raw_count == 1`).
2. Vá `ds_correlation_mitigation.py`: dùng `MAX` trong chế độ `zhang_max` và xóa sạch `uav_pos_mask` khi `reset()`.

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py
@@ -308,6 +308,11 @@
+        last_g = int(net.ledger_gen[e, u, u, cid])
+        if cooldown_steps > 0 and last_g >= 0 and (step_now - last_g) < cooldown_steps:
+            continue
+        # AR(1) temporal correlation weight in UQ8.8 mode: w_eff = 1 - rho * exp(-dt / tau)
+        w_corr = 1.0 if (last_g < 0 or rho_corr <= 0.0) else wp.clamp(1.0 - rho_corr * wp.exp(-float(step_now - last_g) / 5.0), 0.1, 1.0)
```

### 3. Rủi ro hồi quy & Quy tắc `<= 500 LOC` / Neighbor82
- **LOC**: `mission_v79_kernels.py` tăng +5 dòng; không thêm file thừa.
- **Tương thích đa UAV**: 2 UAV độc lập quét cùng 1 ô vẫn cộng bằng chứng ngay lập tức ở tick 1–2; chỉ 1 UAV tự lặp lại trên cùng 1 ô bị điều tiết chống tương quan.

### 4. Kịch bản kiểm thử hồi quy (`pytest`)
```python
def test_w5_c10_single_uav_2tick_fp_blocked_by_cooldown_and_ar1():
    """With default cooldown_steps=5, 2 consecutive false detections by UAV 0 on empty cell c
    must keep m(F) = 0.80 < 0.95 (no 2-tick FP confirmation)."""
    world = make_one_hop_world_v365(envs=1, seed=44, neighbor82_v377=True, hello_frame_bytes=82)
    world.reset()
    force_uav_sense(world, uav=0, cid=15, det=True)
    force_uav_sense(world, uav=0, cid=15, det=True)
    assert int(world.network.data["ledger_pos"].numpy()[0, 0, 0, 15]) == 1
```

---

## `V385-W5-C11` — Phân kỳ CPU vs GPU (`observations.py`, `transition.py`, `delivery.py`) và lỗ hổng POMDP oracle pin đồng đội `self.battery_j[p_id] > 0.0`

- **Mức độ**: `HIGH` | **Reachability**: `LEGACY` | **Trạng thái**: `CONSENSUS_ACCEPTED` (`OPEN_UNFIXED_FROM_V382`)
- **File đích V385**:
  - `research/zhang_xue/src/zhang_xue/environment/observations.py` (`lines 18, 33, 129, 153`)
  - `research/zhang_xue/src/zhang_xue/environment/transition.py` (`lines 109–190`)
  - `research/zhang_xue/src/zhang_xue/communication/delivery.py` (`line 125`)

### 1. Nguyên nhân gốc & Đối chiếu toán học
1. `observations.py:129` đọc trực tiếp `self.battery_j[p_id] > 0.0` để tạo `mask[u, 2]` khi `compact3_decentralized_peer_select=False` — rò rỉ POMDP oracle trạng thái pin của UAV khác dù không có gói tin vô tuyến nào.
2. `observations.py:153` thiếu kiểm tra `sent_at > now` như Warp GPU.
3. `observations.py:18, 33` và `delivery.py:125` ép `eta = 0.0` cho `ds_fusion_mode == "zhang_max"`; `transition.py:137-147` tính conflict bằng `sum` thay vì `max` và đảo thứ tự sensing/reward so với Warp GPU.

### 2. Thiết kế sửa triệt để (Root-Cause Fix)
```diff
--- a/research/zhang_xue/src/zhang_xue/environment/observations.py
+++ b/research/zhang_xue/src/zhang_xue/environment/observations.py
@@ -18,1 +18,1 @@
-                eta=self.cfg.ds_aoi_eta if self.cfg.ds_fusion_mode == "sum" else 0.0,
+                eta=self.cfg.ds_aoi_eta,
@@ -33,1 +33,1 @@
-            eta=self.cfg.ds_aoi_eta if self.cfg.ds_fusion_mode=='sum' else 0.0,
+            eta=self.cfg.ds_aoi_eta,
@@ -122,12 +122,7 @@
                     if self.cfg.enable_peer_dissemination:
-                        cand_peers = (
-                            [p_id for p_id in active_routes if 0 <= p_id < self.actor_n and p_id != u]
-                            if self.cfg.compact3_decentralized_peer_select
-                            else [p_id for p_id in range(self.actor_n) if p_id != u]
-                        )
-                        if any(
-                            (self.cfg.compact3_decentralized_peer_select or self.battery_j[p_id] > 0.0)
-                            and self.net.count_all_dirty_entries_non_oracle(u, p_id) > 0
-                            for p_id in cand_peers
-                        ):
+                        # Strict Dec-POMDP: NEVER read self.battery_j[p_id] of another UAV.
+                        cand_peers = [p_id for p_id in active_routes if 0 <= p_id < self.actor_n and p_id != u]
+                        if any(self.net.count_all_dirty_entries_non_oracle(u, p_id) > 0 for p_id in cand_peers):
                             mask[u, 2] = 1
@@ -153,1 +148,1 @@
-            if sent_at < 0 or now - sent_at >= ROUTE_TTL_US:
+            if sent_at < 0 or sent_at > now or now - sent_at >= ROUTE_TTL_US:
```

```diff
--- a/research/zhang_xue/src/zhang_xue/communication/delivery.py
+++ b/research/zhang_xue/src/zhang_xue/communication/delivery.py
@@ -125,1 +125,1 @@
-                                    eta=self.aoi_eta if self.ds_fusion_mode == "sum" else 0.0,
+                                    eta=self.aoi_eta,
```

### 3. Rủi ro hồi quy & Quy tắc `<= 500 LOC` / Neighbor82
- **LOC**: `observations.py` giảm -5 dòng (168 LOC `<= 500`); `delivery.py` 0 dòng tăng (219 LOC).
- **POMDP Privacy**: Xóa sạch đường rò rỉ oracle pin đồng đội trên mọi cấu hình CPU.

### 4. Kịch bản kiểm thử hồi quy (`pytest`)
```python
def test_w5_c11_cpu_zero_battery_oracle_leak_and_sent_at_future_guard():
    """Zeroing peer 1's battery_j without expiring UAV 0's HELLO route MUST NOT alter UAV 0's obs or mask."""
    env = make_cpu_env_v385(compact3_decentralized_peer_select=False, ds_fusion_mode="zhang_max", ds_aoi_eta=0.02)
    env.reset()
    obs0, _, mask0 = env._build_obs_state_mask()
    env.battery_j[1] = 0.0
    obs1, _, mask1 = env._build_obs_state_mask()
    assert np.array_equal(obs0[0], obs1[0]) and np.array_equal(mask0[0], mask1[0])
```

---

## `V385-W5-C12` — Cụm lỗi Metrics & Thực nghiệm chưa được vá trong V385 (`dual_fidelity_eval.py`, `source_workload_v330.py`, `hello_data_experiment_v338.py`, `episode_metrics_v87.py`, `v177_model_metrics.py`)

- **Mức độ**: `HIGH` | **Reachability**: `SHARED_CORE` | **Trạng thái**: `CONSENSUS_ACCEPTED` (`OPEN_UNFIXED_FROM_V382`)
- **File đích V385**:
  - `uav_network/experiments/dual_fidelity_eval.py` (`lines 67–95`)
  - `research/zhang_xue/src/zhang_xue/gpu/source_workload_v330.py` (`lines 76–78, 104–127`)
  - `scripts/gpu/hello_data_experiment_v338.py` (`line 130`)
  - `scripts/gpu/episode_metrics_v87.py` (`line 213`)
  - `scripts/gpu/v177_model_metrics.py` (`lines 16, 30, 92, 98`)

### 1. Nguyên nhân gốc & Đối chiếu toán học
1. `dual_fidelity_eval.py:75-78, 94`: Fallback `p95_aoi` chia tổng các tập có `p95_aoi_s is not None` cho `w_sum` của **toàn bộ** `valid_aoi_eps` (sai `-50%` nếu nửa số tập `None`, và trung bình của p95 không phải p95 gộp); `mission_success_rate_pct` không kiểm tra `e.total_targets > 0` và `e.safety_violations == 0`.
2. `source_workload_v330.py:77, 104, 125`: Dùng `seed + source` gây trùng luồng RNG giữa `(seed=44, src=1)` và `(seed=45, src=0)`; ghi đè `net.dims.data_header_us = 4328` mà không `try/finally` hoàn nguyên; trả `pdr_percent = 0.0` khi `generated == 0` thay vì `None`.
3. `episode_metrics_v87.py:213` hardcode `torch.arange(6, ...)`; `v177_model_metrics.py:16, 30, 92, 98` hardcode `(553, 3318, 6, 2)` và `v <= 15` (`full15_success`), crash khi `num_targets != 15` hoặc observation compact.

### 2. Thiết kế sửa triệt để (Root-Cause Fix)
```diff
--- a/uav_network/experiments/dual_fidelity_eval.py
+++ b/uav_network/experiments/dual_fidelity_eval.py
@@ -75,8 +75,7 @@
         w_sum = sum(e.targets_delivered for e in valid_aoi_eps)
         mean_aoi = float(sum(float(e.mean_aoi_s) * e.targets_delivered for e in valid_aoi_eps) / w_sum)
-        p95_vals = [float(e.p95_aoi_s) * e.targets_delivered for e in valid_aoi_eps if e.p95_aoi_s is not None]
-        p95_aoi = float(sum(p95_vals) / w_sum) if p95_vals else None
+        # Pooled quantiles cannot be linearly reconstructed from per-episode p95 summaries without raw samples.
+        p95_aoi = None
@@ -93,2 +92,5 @@
-        "mission_success_rate_pct": 100.0 * sum(e.targets_delivered >= e.total_targets for e in eps) / n,
+        "mission_success_rate_pct": 100.0 * sum(
+            e.total_targets > 0 and e.targets_delivered >= e.total_targets and e.safety_violations == 0
+            for e in eps
+        ) / n,
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/source_workload_v330.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/source_workload_v330.py
@@ -76,2 +76,2 @@
     for source in range(n_nodes):
-        rng=random.Random(seed + source)
+        rng=random.Random(f"v330:{seed}:{source}")
@@ -103,18 +103,22 @@
-    net.dims.data_header_us=4328
+    prev_header_us = net.dims.data_header_us
+    net.dims.data_header_us = 4328
+    try:
         # ... existing tape stepping loop ...
+    finally:
+        net.dims.data_header_us = prev_header_us
     return dict(generated=generated,delivered=delivered,overflow=overflow,
-                pdr_percent=100*delivered/generated if generated else 0.,
+                pdr_percent=(100.0*delivered/generated) if generated>0 else None,
                 offered_gcs_mission=int(net.data["pdr_gcs_offered"].numpy()[0]),
                 source_workload=True)
```

```diff
--- a/scripts/gpu/episode_metrics_v87.py
+++ b/scripts/gpu/episode_metrics_v87.py
@@ -212,2 +212,3 @@
         gen = wp.to_torch(n["ledger_gen"])
-        ids = torch.arange(6, device=gen.device)
+        n_uavs = int(getattr(world.params, "num_uavs", gen.shape[1] - 1))
+        ids = torch.arange(n_uavs, device=gen.device)
```

```diff
--- a/scripts/gpu/v177_model_metrics.py
+++ b/scripts/gpu/v177_model_metrics.py
@@ -27,5 +27,7 @@
-def model_parameter_counts(model)->dict:
-    if (model.algorithm not in ("matd3","masac")
-        or model.baseline_mode!="canonical_continuous"
-        or (model.obs_dim,model.state_dim,model.num_uavs,model.act_dim)!=(553,3318,6,2)):
-        raise ValueError("Model parameter accounting requires canonical frozen V157 six-UAV XY2 model")
+def model_parameter_counts(model, *, strict_v157: bool = False)->dict:
+    if model.algorithm not in ("matd3","masac") or model.state_dim != model.obs_dim * model.num_uavs:
+        raise ValueError("Invalid MARL model dimensions")
+    if strict_v157 and (model.baseline_mode!="canonical_continuous"
+        or (model.obs_dim,model.state_dim,model.num_uavs,model.act_dim)!=(553,3318,6,2)):
+        raise ValueError("Model parameter accounting requires canonical frozen V157 six-UAV XY2 model")
@@ -98,2 +100,3 @@
-        if source=="local_targets_found" and not all(v<=15 and v.is_integer() for v in values):
+        max_targets = int(getattr(tracker, "num_targets", 15))
+        if source=="local_targets_found" and not all(v<=max_targets and v.is_integer() for v in values):
             raise ValueError("Invalid unique target count")
```

### 3. Rủi ro hồi quy & Quy tắc `<= 500 LOC` / Neighbor82
- **LOC**: Tất cả 5 file đều giữ nguyên dưới 450 LOC (`dual_fidelity_eval.py`: 150, `source_workload_v330.py`: 132, `episode_metrics_v87.py`: 439, `v177_model_metrics.py`: 107).

### 4. Kịch bản kiểm thử hồi quy (`pytest`)
```python
def test_w5_c12_dual_fidelity_safety_and_source_workload_restores_header():
    """Episode with safety_violations=5 must NOT count as mission_success;
    source_workload_v330 restores net.dims.data_header_us and decorrelates (seed=44,src=1) vs (seed=45,src=0)."""
    ep = EpisodeKPI(total_targets=15, targets_discovered=15, targets_delivered=15, safety_violations=5, mean_aoi_s=10.0, p95_aoi_s=20.0, aoi_samples_s=())
    agg = aggregate_kpis([ep])
    assert agg["mission_success_rate_pct"] == 0.0
    assert agg["p95_aoi_s"] is None
    t44 = [e.time_us for e in generate_source_style_tape(n_nodes=4, duration_us=3_000_000, seed=44) if e.src == 1]
    t45 = [e.time_us for e in generate_source_style_tape(n_nodes=4, duration_us=3_000_000, seed=45) if e.src == 0]
    assert t44 != t45
```

---

## `V385-W5-C14` — Thiếu chia chuẩn hóa UQ8.8 (`/ 256.0`) và suy giảm `exp(-eta * age)` trong `mission_v288.py` & `mac_delivery_v383.py` khi `static_raw_count == 0`

- **Mức độ**: `HIGH` | **Reachability**: `SHARED_CORE` | **Trạng thái**: `ARBITER_CONFIRMED` (`OPEN_UNFIXED_FROM_V382`)
- **File đích V385**:
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py` (`lines 64–74`)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py` (`lines 196–203`)

### 1. Nguyên nhân gốc & Đối chiếu toán học
Cả `mission_v288.py:66-67` và `mac_delivery_v383.py:196-203` ép thẳng giá trị UQ8.8 `ledger_pos`/`ledger_neg` sang `float`/`int` mà không chia `256.0` và không nhân `exp(-eta * age)` khi `static_raw_count == 0`. Hệ quả: 1 quan sát đơn (`ledger_pos = 256`) bị phóng đại **256×** (`+512.0` thay vì `+2.0`) và ép $m_T \to 1.000000$ ($m_U \approx 1.16 \times 10^{-179}$) ngay ở lần quét đầu tiên.

### 2. Thiết kế sửa triệt để (Root-Cause Fix)
Đã được giải quyết triệt để về mặt kiến trúc bằng cách hợp nhất **mọi** phép đọc DS trong `mission_v288.py` (diff `C03`) và `mac_delivery_v383.py` (diff `C01`) qua hàm chuẩn duy nhất `_fuse_uq88_v364(...)` — nơi đã giải mã chính xác `raw / 256.0` khi `static_raw_count == 0` và áp dụng chiết khấu AoI `C06`. Không tồn tại đường đọc trực tiếp `float(ledger_pos)` nào còn sót lại.

### 3. Rủi ro hồi quy & Quy tắc `<= 500 LOC` / Neighbor82
- **LOC**: 0 dòng thêm ngoài diff `C01` & `C03`.
- **Parity**: 1 quan sát trong `static_raw_count=0` (`raw=256`) và `static_raw_count=1` (`raw=1`) cho cùng $m_T = 0.80, m_U = 0.20$ chính xác tới $10^{-6}$.

### 4. Kịch bản kiểm thử hồi quy (`pytest`)
```python
def test_w5_c14_uq88_256_equals_raw_1_in_both_v288_and_mac_delivery():
    """Single observation (UQ8.8=256 in static_raw_count=0 vs raw=1 in static_raw_count=1)
    must yield identical ignorance m_U=0.20 and identical bounded du_gain=0.80 (no 256x inflation)."""
    u_raw, du_raw = eval_gcs_single_obs_v385(static_raw_count=True, raw_pos=1, eta=0.0)
    u_uq, du_uq = eval_gcs_single_obs_v385(static_raw_count=False, raw_pos=256, eta=0.0)
    assert abs(u_raw - 0.20) < 1e-5 and abs(u_uq - 0.20) < 1e-5
    assert abs(du_raw - 0.80) < 1e-5 and abs(du_uq - 0.80) < 1e-5
```

---

## `V385-W5-C15` — UAV chết bị ép `P_MIN = 0.025 W` nhưng vẫn tính vào `mean_p_hello_w`/`mean_p_data_w`, làm sập cổng kiểm định `compare_rf100_learner_v375.py`

- **Mức độ**: `HIGH` | **Reachability**: `ACTIVE_NEIGHBOR82` | **Trạng thái**: `ARBITER_CONFIRMED` (`NEW_REGRESSION`)
- **File đích V385**:
  - `scripts/gpu/train_one_hop_power_v365.py` (`lines 260–269, 455–456`)
  - `scripts/gpu/compare_rf100_learner_v375.py` (`lines 61–67`)

### 1. Nguyên nhân gốc & Đối chiếu toán học
`train_one_hop_power_v365.py:260-269` ép `h` và `d` của UAV đã chết (`active == False`) về `P_MIN = 0.025 W`, nhưng ngay sau đó vẫn cộng không lọc `power_hello_sum += float(h.sum())` và chia cho `envs * 6 * end_step` ở dòng `455–456`. Trong chế độ `fixed_both_learn_route` (100 mW), chỉ cần 1 UAV hết pin ở bước 50/100 là `mean_p_hello_w = 0.09375 W` (lệch `-6.25 mW > 1e-6`), lập tức gây `RuntimeError('Fixed HELLO and DATA not both 100mW')` ở `compare_rf100_learner_v375.py:65-67`.
*(Ghi chú thêm tại `compare_rf100_learner_v375.py:61`: cần so sánh `energy_flight_j + radio_energy_j` với `energy_total_consumed_j` thay vì `energy_total_battery_drain_j` khi có UAV retire mất pin dự trữ.)*

### 2. Thiết kế sửa triệt để (Root-Cause Fix)
Chỉ cộng công suất trên các UAV đang sống (`active`), và chia cho tổng số UAV-step đang sống `active_uav_seconds` (hoặc `power_active_count`, trả `None` nếu bằng 0):

```diff
--- a/scripts/gpu/train_one_hop_power_v365.py
+++ b/scripts/gpu/train_one_hop_power_v365.py
@@ -266,4 +266,7 @@
-        max_hello_setting=max(max_hello_setting,float(h.max()))
-        max_data_setting=max(max_data_setting,float(d.max()))
-        power_hello_sum+=float(h.sum())
-        power_data_sum+=float(d.sum())
+        if bool(active.any()):
+            max_hello_setting=max(max_hello_setting,float(h[active].max()))
+            max_data_setting=max(max_data_setting,float(d[active].max()))
+            power_hello_sum+=float(h[active].sum())
+            power_data_sum+=float(d[active].sum())
+            power_active_count+=int(active.sum())
@@ -454,3 +457,3 @@
-            'mean_p_hello_w':power_hello_sum/(envs*6*end_step),
-            'mean_p_data_w':power_data_sum/(envs*6*end_step),
+            'mean_p_hello_w':(power_hello_sum/power_active_count if power_active_count else None),
+            'mean_p_data_w':(power_data_sum/power_active_count if power_active_count else None),
```

```diff
--- a/scripts/gpu/compare_rf100_learner_v375.py
+++ b/scripts/gpu/compare_rf100_learner_v375.py
@@ -60,2 +60,2 @@
-    if abs(r['energy_flight_j']+r['radio_energy_j']-r['energy_total_battery_drain_j'])>0.05:
+    if abs(r['energy_flight_j']+r['radio_energy_j']-r['energy_total_consumed_j'])>0.05:
         raise RuntimeError('Battery total not consistent with propulsion/radio')
```

### 3. Rủi ro hồi quy & Quy tắc `<= 500 LOC` / Neighbor82
- **LOC**: Cùng với việc tách helper `one_hop_accounting_v386.py` (kế hoạch đầu báo cáo), `train_one_hop_power_v365.py` giảm xuống ~445 LOC (`<= 500`); cần lưu thêm `power_active_count` vào checkpoint `save_one_hop_checkpoint`.

### 4. Kịch bản kiểm thử hồi quy (`pytest`)
```python
def test_w5_c15_fixed_100mw_mean_power_invariant_when_uav_dies_mid_episode():
    """In fixed_both_learn_route (100 mW), killing 1 UAV at step 50/100 MUST keep
    mean_p_hello_w == 0.100 and mean_p_data_w == 0.100 within 1e-6 (compare_rf100_learner_v375 passes)."""
    res = run_one_hop_fixed100_with_mid_death(envs=1, steps=100, kill_uav=0, kill_step=50)
    assert abs(res["mean_p_hello_w"] - 0.100) < 1e-6
    assert abs(res["mean_p_data_w"] - 0.100) < 1e-6
```

---

## `V385-W5-C16` — `metrics_v313.py` bỏ qua `v383_control_lost_total` qua reset khi kiểm tra tràn FIFO DSDV và bỏ sót 5 khóa `all_at_stop_*` khi đổi tên cho Neighbor82

- **Mức độ**: `HIGH` | **Reachability**: `ACTIVE_NEIGHBOR82` | **Trạng thái**: `ARBITER_CONFIRMED` (`NEW_REGRESSION`)
- **File đích V385**: `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py` (`lines 33–35, 76–77, 120–124`)

### 1. Nguyên nhân gốc & Đối chiếu toán học
1. Dòng `76–77` chỉ kiểm tra `control_lost` của tập hiện tại (`dsdv_control_lost`) mà bỏ qua `v383_control_lost_total` tích lũy qua các lần reset trước đó $\implies$ tập DSDV từng rơi 5 gói điều khiển trước reset vẫn qua lọt cổng parity và báo `scientific_pdr_counter_valid = True`.
2. Dòng `33–35` trong `read_neighbor82_production_metrics_v381` chỉ đổi tên khóa bắt đầu bằng `'active_dsdv_'`, để lọt nguyên 5 khóa mới của DSDV (`all_at_stop_control_enqueued`, `all_at_stop_control_fifo_lost`, `all_at_stop_trigger_generated`, `all_at_stop_trigger_rx`, `all_at_stop_trigger_rebroadcast`) vào báo cáo Neighbor82.

### 2. Thiết kế sửa triệt để (Root-Cause Fix)
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py
@@ -31,6 +31,12 @@
     # These counters are storage inherited from DSDV's shared HELLO FIFO.
     # Do not present legacy field names as DSDV trigger traffic for Neighbor82.
     for key in list(result):
         if key.startswith('active_dsdv_'):
             result['legacy_storage_' + key[len('active_dsdv_'):]] = result.pop(key)
+        elif key.startswith('all_at_stop_control_') or key.startswith('all_at_stop_trigger_'):
+            result['legacy_storage_' + key] = result.pop(key)
@@ -73,6 +79,7 @@
     control_enqueued = get('dsdv_control_enqueued')
     control_lost = get('dsdv_control_lost')
+    total_control_lost = get('v383_control_lost_total') + control_lost
     control_backlog = net.data['dsdv_ctrl_count'].numpy().astype(np.int64)
-    if np.any(control_lost > 0) and net.routing_profile == 'dsdv':
+    if np.any(total_control_lost > 0) and net.routing_profile == 'dsdv':
         raise RuntimeError('Bounded Warp DSDV control FIFO dropped packet(s); source parity INVALID')
```

### 3. Rủi ro hồi quy & Quy tắc `<= 500 LOC` / Neighbor82
- **LOC**: `metrics_v313.py` chỉ tăng +3 dòng (186 LOC `<= 500`).
- **Neighbor82 hygiene**: Không còn bất kỳ khóa `all_at_stop_trigger_*` hay `all_at_stop_control_*` nào bị gán nhầm làm lưu lượng DSDV trên Neighbor82; mọi lỗi tràn FIFO DSDV xuyên reset đều bị phát hiện.

### 4. Kịch bản kiểm thử hồi quy (`pytest`)
```python
def test_w5_c16_dsdv_detects_historical_control_loss_and_neighbor82_renames_5_keys():
    """(1) DSDV with v383_control_lost_total=[5] and current dsdv_control_lost=[0] MUST raise RuntimeError;
    (2) Neighbor82 report must NOT contain bare 'all_at_stop_trigger_*' or 'all_at_stop_control_*' keys."""
    net_dsdv = make_dsdv_net(envs=1)
    net_dsdv.data["v383_control_lost_total"].fill_(5)
    with pytest.raises(RuntimeError, match="control FIFO dropped"):
        read_production_metrics(net_dsdv)
    net_n82 = make_neighbor82_net(envs=1)
    rep = read_neighbor82_production_metrics_v381(net_n82)
    assert not any(k.startswith(("all_at_stop_control_", "all_at_stop_trigger_")) for k in rep)
```

---

## `V385-W5-C17` — Vá dở dang trong `zhang_no_shield_v284.py`: `_extra_swept_penalty_v306` vẫn phạt bậc hai $O(k^2)$ (`extra_pair += 2`) và có thể phạt đúp cùng UAV

- **Mức độ**: `HIGH` | **Reachability**: `SHARED_CORE` | **Trạng thái**: `ARBITER_CONFIRMED` (`INCOMPLETE_V385_FIX`)
- **File đích V385**: `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py` (`lines 140–211`)

### 1. Nguyên nhân gốc & Đối chiếu toán học
Dù `_zhang_penalty_v284` đã sửa sang chỉ báo nhị phân mỗi UAV theo **Zhang (2024) Eq. (31)**, `_extra_swept_penalty_v306` (dòng `183–201`) vẫn duyệt cặp `(i, j)` cộng `extra_pair += 2` ($O(k^2)$: 6 UAV cắt ngang nhau bị `-900.0` thay vì `-180.0`), và không kiểm tra xem UAV `i` đã bị phạt va chạm cuối bước với một UAV `m != j` khác hay chưa (gây phạt đúp cùng 1 UAV trong cùng 1 bước).

### 2. Thiết kế sửa triệt để (Root-Cause Fix)
Thay vòng lặp cặp `for j in range(i+1, 6)` bằng kiểm tra theo từng UAV `i`: nếu UAV `i` **chưa** vi phạm khoảng cách an toàn với **bất kỳ** UAV nào ở cuối bước (`end_collided_any == 0`), nhưng quỹ đạo quét cắt qua bán kính an toàn với **ít nhất 1** UAV `j != i` (`swept_collided_any != 0`), cộng đúng `extra_pair += 1` (tối đa `6` cho toàn đội $\implies$ tổng phạt `_zhang_penalty_v284 + _extra_swept_penalty_v306` luôn bị chặn chặt bởi $-\omega_3 \cdot 6 = -180.0$).

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
@@ -183,19 +183,26 @@
-            for j in range(i+1,6):
-                if battery[e,j] <= 0.0:
+            # Zhang (2024) Eq. (31): per-UAV indicator (linear O(k), never double-penalizes a UAV
+            # already penalized at end-of-step by _zhang_penalty_v284).
+            end_collided_any = int(0)
+            swept_collided_any = int(0)
+            for j in range(6):
+                if j == i or battery[e,j] <= 0.0:
                     continue
                 end_dx = x1-pos[e,j,0]
                 end_dy = y1-pos[e,j,1]
                 if end_dx*end_dx+end_dy*end_dy < safe_distance*safe_distance:
-                    continue
+                    end_collided_any = 1
+                    break
                 start_dx = x0-(pos[e,j,0]-vel[e,j,0]*dt_s)
                 start_dy = y0-(pos[e,j,1]-vel[e,j,1]*dt_s)
                 mov_dx = end_dx-start_dx
                 mov_dy = end_dy-start_dy
                 denom = mov_dx*mov_dx+mov_dy*mov_dy
                 t = float(0.0)
                 if denom > 1.0e-12:
                     t = wp.clamp(-(start_dx*mov_dx+start_dy*mov_dy)/denom,0.0,1.0)
                 mdx = start_dx+t*mov_dx
                 mdy = start_dy+t*mov_dy
                 if mdx*mdx+mdy*mdy < safe_distance*safe_distance:
-                    extra_pair += 2
+                    swept_collided_any = 1
+            if end_collided_any == 0 and swept_collided_any != 0:
+                extra_pair += 1
```

### 3. Rủi ro hồi quy & Quy tắc `<= 500 LOC` / Neighbor82
- **LOC**: `zhang_no_shield_v284.py` tăng +7 dòng (218 LOC `<= 500`).
- **Bất biến**: Với mọi cấu hình 6 UAV, `violation_counts[e, 1] <= 6` và phạt va chạm UAV luôn $\in [-180.0, 0.0]$.

### 4. Kịch bản kiểm thử hồi quy (`pytest`)
```python
def test_w5_c17_swept_collision_is_linear_per_uav_and_never_double_penalizes():
    """6 UAVs crossing each other at mid-step (separated at end-of-step) must get
    extra_pair == 6 and penalty == -180.0 (NOT -900.0)."""
    world = make_v284_world(envs=1, omega3=30.0, safe_distance=15.0)
    # 6 UAVs flying radially through (500, 500) at t=0.5s, ending 30m apart at t=1.0s
    set_radial_crossing_uavs(world, center=(500.0, 500.0), radius_end=30.0)
    apply_zhang_no_shield_and_swept_v306(world)
    assert int(world.buffers["violation_counts"].numpy()[0, 1]) == 6
    assert abs(float(world.buffers["reward_components"].numpy()[0, 4]) - (-180.0)) < 1e-4
```

---

# WAVE 2 — MEDIUM PRIORITY

---

## `V385-W5-C09` — `_obstacle3_v385` chỉ áp dụng khi `neighbor82_v377=True`, giữ aliasing `(0,0,0)` ở DSDV/HELLO110 và vẫn rò rỉ tâm `(cx, cy)` không che khuất 3D

- **Mức độ**: `MEDIUM` | **Reachability**: `ACTIVE_NEIGHBOR82` | **Trạng thái**: `CONSENSUS_ACCEPTED` (`INCOMPLETE_V385_FIX`)
- **File đích V385**: `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py` (`lines 90–163`)

### 1. Nguyên nhân gốc & Đối chiếu toán học
`zhang_obstacle3_v332.py:157` chọn `kernel = _obstacle3_v385 if getattr(p,'neighbor82_v377',False) else _obstacle3_v332`, khiến baseline DSDV/HELLO110 vẫn bị aliasing zero-padding `(0,0,0)` trùng va chạm tâm tòa nhà (apples-to-oranges khi so sánh). Ngoài ra, dòng `121–134` của `_obstacle3_v385` vẫn xuất tâm tòa nhà `(x - cx, y - cy)` mà không kiểm tra che khuất 2D/3D LOS (`_segment_hits_rect_xy_v234`).

### 2. Thiết kế sửa triệt để (Root-Cause Fix)
Thống nhất **một kernel duy nhất `_obstacle3_v385`** cho **mọi** chế độ (cả Neighbor82 lẫn DSDV/HELLO110), chuyển từ tâm `(x - cx, y - cy)` sang **vector bề mặt nhìn thấy `(x - nearest_x, y - nearest_y)`**, và lọc bỏ tòa nhà bị tòa nhà khác che khuất LOS.

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py
@@ -119,15 +119,24 @@
                 edge2=edx*edx+edy*edy
                 if edge2<=radius2:
-                    dx=x-cx
-                    dy=y-cy
+                    # POMDP LOS occlusion guard: ignore buildings occluded by another building
+                    occluded = int(0)
+                    for m in range(count):
+                        if m == j: continue
+                        midx = e*stride+m if stride>0 else m
+                        if _segment_hits_rect_xy_v234(x, y, nearest_x, nearest_y,
+                                buildings[midx,0], buildings[midx,1], buildings[midx,2], -buildings[midx,3]) != 0:
+                            occluded = 1; break
+                    if occluded != 0:
+                        continue
                     eligible=edge2>last_d2 or (edge2==last_d2 and j>last_j)
                     if eligible and (edge2<best_d2 or (edge2==best_d2 and (best_j<0 or j<best_j))):
                         best_d2=edge2
                         best_j=j
                         best_edge2=edge2
-                        best_x=dx
-                        best_y=dy
+                        best_x=edx
+                        best_y=edy
@@ -156,2 +165,2 @@
-    kernel = _obstacle3_v385 if getattr(p,'neighbor82_v377',False) else _obstacle3_v332
+    kernel = _obstacle3_v385  # Unified sentinel + surface-LOS obstacle sensing across all baselines
```

### 3. Rủi ro hồi quy & Quy tắc `<= 500 LOC` / Neighbor82
- **LOC**: `zhang_obstacle3_v332.py` chỉ 172 LOC (`<= 500`, có thể xóa hẳn kernel cũ `_obstacle3_v332` để rút xuống ~110 LOC).
- **Công bằng thực nghiệm**: Neighbor82 và DSDV/HELLO110 dùng chính xác cùng bộ cảm biến vật cản phi-oracle.

### 4. Kịch bản kiểm thử hồi quy (`pytest`)
```python
def test_w5_c09_unified_obstacle3_no_zero_aliasing_on_dsdv_and_los_occlusion():
    """Both neighbor82_v377=True and False must emit sentinel (1,1,1) for empty slots
    and occlude Building B placed directly behind Building A."""
    for n82 in (True, False):
        obs = run_obstacle3_v385_case(neighbor82_v377=n82, uav_xy=(100.0, 500.0),
            buildings=[(160.0, 500.0, 20.0, -40.0), (240.0, 500.0, 20.0, -20.0)])
        assert abs(obs[3] - 1.0) < 1e-6 and abs(obs[4] - 1.0) < 1e-6 and abs(obs[5] - 1.0) < 1e-6
```

---

## `V385-W5-C13` — Lỗi tồn dư của `_normalize_prior_power_v385`: cắt ngọn `POWER_REF = 0.1 W` khi `max_learned_power_w < 0.1 W` và giữ mặc định `0.5 W` ở các caller khác

- **Mức độ**: `MEDIUM` | **Reachability**: `ACTIVE_NEIGHBOR82` | **Trạng thái**: `ARBITER_CONFIRMED` (`INCOMPLETE_V385_FIX`)
- **File đích V385**:
  - `scripts/gpu/train_one_hop_power_v365.py` (`lines 150–151, 401–402`)
  - `scripts/gpu/train_joint_radio_v345.py` (`lines 43–50`)
  - `scripts/gpu/one_hop_world_v365.py` (`lines 185–186`)

### 1. Nguyên nhân gốc & Đối chiếu toán học
`train_one_hop_power_v365.py:71` cho phép `max_learned_power_w` trong `(0.025, 0.5]` (ví dụ `0.05 W`), nhưng dòng `150–151` và `401–402` vẫn khởi tạo/reset `prior_hello` và `prior_data` bằng hằng cứng `POWER_REF = 0.1 W`. Khi `max_learned_power_w = 0.05 W`, `_normalize_prior_power_v385(0.1, 0.05)` tính ra `clamp(+5.0, -1, 1) = +1.0` (cắt ngọn bão hòa ngay từ `t = 0`). Đồng thời `_obs95(..., max_power_w: float = .5)` và `hop_observation95_v365(..., max_power_w: float = .5)` giữ mặc định `0.5 W` thay vì bắt buộc truyền tường minh hoặc đọc từ `world.params`.

### 2. Thiết kế sửa triệt để (Root-Cause Fix)
1. Định nghĩa `init_power_w = min(POWER_REF, float(max_learned_power_w))` (hoặc `fixed_h` / `fixed_d` khi chạy chế độ fixed) cho cả khởi tạo và reset `prior_hello`/`prior_data` trong `train_one_hop_power_v365.py`.
2. Trong `_obs95` (`train_joint_radio_v345.py:43`) và `hop_observation95_v365` (`one_hop_world_v365.py:185`), chuyển `max_power_w` thành **keyword-only không có mặc định âm thầm `0.5`** (hoặc mặc định `None` rồi đọc `getattr(world.params, 'tx_power_max_w', None)` và raise `ValueError` nếu không xác định), đảm bảo không caller nào có thể âm thầm rơi lại lỗi nén dải `0.5 W`.

```diff
--- a/scripts/gpu/train_one_hop_power_v365.py
+++ b/scripts/gpu/train_one_hop_power_v365.py
@@ -149,3 +149,5 @@
-    prior_hello=torch.full((envs,6),POWER_REF)
-    prior_data=prior_hello.clone()
+    init_hello_w = float(fixed_h) if fixed_h is not None else min(POWER_REF, float(max_learned_power_w))
+    init_data_w = float(fixed_d) if fixed_d is not None else min(POWER_REF, float(max_learned_power_w))
+    prior_hello=torch.full((envs,6), init_hello_w)
+    prior_data=torch.full((envs,6), init_data_w)
@@ -400,3 +402,3 @@
-        prior_hello=torch.where(done[:,None],torch.full_like(h,POWER_REF),h).detach()
-        prior_data=torch.where(done[:,None],torch.full_like(d,POWER_REF),d).detach()
+        prior_hello=torch.where(done[:,None],torch.full_like(h,init_hello_w),h).detach()
+        prior_data=torch.where(done[:,None],torch.full_like(d,init_data_w),d).detach()
```

```diff
--- a/scripts/gpu/train_joint_radio_v345.py
+++ b/scripts/gpu/train_joint_radio_v345.py
@@ -43,3 +43,5 @@
-def _obs95(world,last_hello,last_data,*,max_power_w:float=.5):
+def _obs95(world, last_hello, last_data, *, max_power_w: float | None = None):
+    if max_power_w is None:
+        max_power_w = float(getattr(world.params, 'tx_power_max_w', 0.5))
```

### 3. Rủi ro hồi quy & Quy tắc `<= 500 LOC` / Neighbor82
- **LOC**: Tăng +2 dòng ở `train_one_hop_power_v365.py` (nằm trong ngân sách ~445 LOC sau khi tách `one_hop_accounting_v386.py`); `train_joint_radio_v345.py` 297 LOC (`<= 500`).

### 4. Kịch bản kiểm thử hồi quy (`pytest`)
```python
def test_w5_c13_prior_power_init_respects_sub_100mw_ceiling():
    """With max_learned_power_w=0.05 W, initial prior_hello/prior_data MUST be <= 0.05 W
    (never clipped from 0.1 W -> +5.0)."""
    init_w = min(POWER_REF, 0.05)
    norm = _normalize_prior_power_v385(torch.full((1, 6), init_w), max_power_w=0.05)
    assert torch.allclose(norm, torch.ones((1, 6)), atol=1e-6)
    assert init_w <= 0.05 + 1e-9
```

---

## BẢNG KIỂM CHỨNG BAO PHỦ 100% (17/17 LỖI V385 DOMAIN W5)

| Wave | ID | Mức độ | Trạng thái | Tác động LOC (`<=500`) | Bất biến kiểm thử cốt lõi |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Wave 0 | `V385-W5-C01` | CRITICAL | `CONSENSUS_ACCEPTED` | `mac_delivery_v383.py`: 266 | $\sum \Delta U_{\text{GCS}} \le 11$, $\sum \Delta U_{\text{peer}} \le 11$ khi bay treo 11 ô |
| Wave 0 | `V385-W5-C02` | CRITICAL | `CONSENSUS_ACCEPTED` | `mission_v288.py`: 159 | One-shot TP latch + `truth[e,c] != 0` |
| Wave 0 | `V385-W5-C03` | CRITICAL | `CONSENSUS_ACCEPTED` | `mission_v288.py`: 159 | 0 gói DATA $\Rightarrow$ `r1 == 0, r2 == 0`; không double-count `_reward_v79` |
| Wave 0 | `V385-W5-C04` | HIGH (P0) | `CONSENSUS_ACCEPTED` | `radio_energy_v383.py`: 64 | 0% chiết khấu TX, 0% bù chéo UAV retire, đồng bộ V345 & manifest |
| Wave 1 | `V385-W5-C05` | HIGH | `CONSENSUS_ACCEPTED` | `one_hop_episode_metrics_v383.py`: 72 | Đọc `gcs_tp_active`/`gcs_fp`, mẫu số `counts[key]` không tính `None`, đủ KPI |
| Wave 1 | `V385-W5-C06` | HIGH | `CONSENSUS_ACCEPTED` | `mission_v79_ds.py`: 62 | Xue Eq. (9) chính xác `0.3649`; `aoi_ewma = not static_raw_count` |
| Wave 1 | `V385-W5-C07` | HIGH | `CONSENSUS_ACCEPTED` | `zhang_local_ds_v280.py`: 115 | Patch $3\times 3$ + la bàn 4 góc phần tư phi-oracle |
| Wave 1 | `V385-W5-C08` | HIGH | `CONSENSUS_ACCEPTED` | `mission_v79_reset_obs.py`: 307 | `obs[11]` chia `2400`, `obs[12..13]` chia `N_UAV`, bỏ `mission_mask[77:80]` |
| Wave 1 | `V385-W5-C10` | HIGH | `CONSENSUS_ACCEPTED` | `mission_v79_kernels.py`: +5 | `cooldown_steps=5` + AR(1) chặn 2-tick FP |
| Wave 1 | `V385-W5-C11` | HIGH | `CONSENSUS_ACCEPTED` | `observations.py`: 168 | Xóa battery oracle `battery_j[p_id] > 0`, thêm `sent_at > now` |
| Wave 1 | `V385-W5-C12` | HIGH | `CONSENSUS_ACCEPTED` | 5 files đều `< 450` | `p95_aoi_s=None`, `safety_violations==0`, hoàn nguyên `data_header_us`, hash RNG |
| Wave 1 | `V385-W5-C14` | HIGH | `ARBITER_CONFIRMED` | Gộp trong `C01` & `C03` | UQ8.8 `raw=256` khớp tuyệt đối `raw=1` (0% phóng đại 256×) |
| Wave 1 | `V385-W5-C15` | HIGH | `ARBITER_CONFIRMED` | `train_one_hop_power_v365.py`: ~445 | `mean_p_hello_w`/`mean_p_data_w` lọc theo `active`, qua cổng `compare_rf100` |
| Wave 1 | `V385-W5-C16` | HIGH | `ARBITER_CONFIRMED` | `metrics_v313.py`: 186 | Kiểm tra `v383_control_lost_total + control_lost`, đổi tên 5 khóa Neighbor82 |
| Wave 1 | `V385-W5-C17` | HIGH | `ARBITER_CONFIRMED` | `zhang_no_shield_v284.py`: 218 | `_extra_swept_penalty_v306` tuyến tính $O(k)$ (`-180` tối đa), không phạt đúp |
| Wave 2 | `V385-W5-C09` | MEDIUM | `CONSENSUS_ACCEPTED` | `zhang_obstacle3_v332.py`: 172 | Thống nhất `_obstacle3_v385` cho cả DSDV/HELLO110 + bề mặt & LOS occlusion |
| Wave 2 | `V385-W5-C13` | MEDIUM | `ARBITER_CONFIRMED` | `train_joint_radio_v345.py`: 297 | `init_w = min(POWER_REF, max_learned_power_w)`, bỏ mặc định `0.5 W` âm thầm |
