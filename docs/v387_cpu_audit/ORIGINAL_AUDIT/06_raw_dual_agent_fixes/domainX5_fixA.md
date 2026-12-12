# BẢN THIẾT KẾ SỬA LỖI GỐC — V386 DOMAIN X5 (FIX ARCHITECT A — ĐỘC LẬP)

- **Phạm vi Domain X5**: Dempster–Shafer (DS) Evidence Theory, Age of Information (AoI), Reward Hacking & Miễn trừ IDLE V386 (`funded_idle_baseline_v386`), Chuẩn hóa công suất `_normalize_prior_power_v385`, POMDP Privacy, CPU/GPU Parity, Metrics & Experiments
- **Mã nguồn V386 đối chiếu (READ-ONLY)**: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v386/V386_FULL_SOURCE_99_ISSUE_CPU_EVIDENCE_20261210/SOURCE`
- **Nguồn sự thật duy nhất**: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/v386_arbiter_reports/domainX5_arbiter.md`
- **Tỷ lệ bao phủ**: **18 / 18 lỗi đã xác nhận (100%)** — gồm 17 `CONSENSUS_ACCEPTED` (`X5-C01`–`X5-C17`) và 1 `ARBITER_CONFIRMED` (`X5-C18`), `0 ARBITER_REJECTED`.
- **Tài liệu chuẩn toán học**:
  - **Zhang et al. (2024)**, *IEEE T-IV*: DS fusion ($m(F), m(E), m(U)$), local actor observation (Eq. 26), reward $r_1, r_2$ (Eq. 27–30), per-UAV collision penalty (Eq. 31).
  - **Xue et al. (2026)**, *Electronics 15:1875*: AoI Shafer mass discounting $\psi_k = \exp(-\eta \Delta t_k)$ (Eq. 6–9), Dempster orthogonal rule (Eq. 10–11), cell reset after confirmation (Eq. 12), bounded information reward (Eq. 14).

---

## 1. PHÂN TÁCH `CODE_BUG` VS `RESEARCH_DESIGN` & KẾ HOẠCH WAVE (`<= 500 LOC/FILE`)

### Phân tách trách nhiệm kiến trúc
1. **`CODE_BUG` (15 lỗi thuần + 2 phần code trong lỗi kép `X5-C02`, `X5-C03`)**: Sai sót logic lập trình, toán học, tràn bộ đếm, rò rỉ oracle, sai mẫu số, hoặc sai thứ tự reset — **bắt buộc vá triệt để tận gốc bằng code cố định**, không đẩy sang config.
2. **`RESEARCH_DESIGN` (1 lỗi thuần `X5-C10` + phần thiết kế trong `X5-C02`, `X5-C03`, `X5-C08`)**: Các lựa chọn công thức thực nghiệm giữa Zhang (2024) và Xue (2026) (chốt `truth` vs không `truth` ở `r2`; team global reward vs network-grounded GCS reward; bật/tắt Xue AoI-DS trên `zhang_max`; observation 1 ô vs local $3\times 3$ patch + la bàn) — **cài đặt dưới dạng ablation/config switch tường minh có kiểm soát** (được ghi vào `effective_runtime_manifest_v378.py` và kiểm tra tính nhất quán ở `GPUWorldV80Params`).

| Wave | Mức ưu tiên | Danh sách ID | Phân loại chính | Ngân sách LOC (`<= 500 LOC/file`) |
| :--- | :--- | :--- | :--- | :--- |
| **Wave 0** | **P0 Active Blockers** (`CRITICAL` + Active `HIGH` chặn hội tụ / telemetry cốt lõi) | `X5-C01`, `X5-C02`, `X5-C03`, `X5-C04`, `X5-C05`, `X5-C18` | `CODE_BUG` + `RESEARCH_DESIGN` | `mac_delivery_v383.py` (`<=275`), `mission_v288.py` (`<=170`), `one_hop_energy_ledger_v386.py` (`<=80`), `train_one_hop_power_v365.py` (`482 -> ~475`) |
| **Wave 1** | **High Priority** (`HIGH` Metrics, AoI-DS, Observation, Correlation, Collision, CPU Parity) | `X5-C06`, `X5-C07`, `X5-C08`, `X5-C09`, `X5-C11`, `X5-C12`, `X5-C13`, `X5-C14`, `X5-C15` | `CODE_BUG` + `RESEARCH_DESIGN` | `one_hop_episode_metrics_v383.py` (`<=90`), `metrics_v313.py` (`<=190`), `zhang_no_shield_v284.py` (`<=220`), `mission_v79_reset_obs.py` (`<=315`) |
| **Wave 2** | **Medium Priority** (`MEDIUM` Ablation & Incomplete V385/V386 Fixes) | `X5-C10`, `X5-C16`, `X5-C17` | `RESEARCH_DESIGN` + `CODE_BUG` | `zhang_local_ds_v280.py` (`<=120`), `zhang_obstacle3_v332.py` (`<=175`), `train_joint_radio_v345.py` (`<=305`) |

---

# WAVE 0 — P0 ACTIVE BLOCKERS

---

## `X5-C01` — Hover Count-Farming & 5× Peer Gossip-Farming vô hạn qua `gcs_max_gain_v364`/`peer_max_gain_v364`

- **Phân loại**: `CODE_BUG` | **Mức độ**: `CRITICAL` | **Reachability**: `ACTIVE_NEIGHBOR82` | **Trạng thái V386**: `UNFIXED_IN_V386`
- **File đích V386**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py` (`lines 181–203`)
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py` (`line 82`)
  - `scripts/gpu/train_one_hop_power_v365.py` (`lines 333–342`)
  - `scripts/gpu/train_joint_radio_v345.py` (`line 86`)

### 1. Nguyên nhân gốc (`CODE_BUG`)
Phản biện `W5-C01` bị bác bỏ vì chỉ chặn phát lại gói cũ, không chặn việc 1 UAV đứng yên sinh mẫu cảm biến mới ở `1 Hz` (`static_raw_count=True`, `cooldown=0`, FoV 100 m phủ 11–12 ô). Sau 10 bước, bất định $m(U) = 0.2^{10} = 1.02 \times 10^{-7} \approx 0$, nhưng `mac_delivery_v383.py:196-203` vẫn cộng tuyến tính `gain_counts` vào `gcs_max_gain_v364` (`+2.0/count`) và `peer_max_gain_v364` (`+0.2/count × 5 peer`). Kết hợp với `funded_idle_baseline_v386` miễn phạt IDLE, 1 UAV đứng yên kiếm `+32,400`–`+33,000`/episode (6 UAV đạt `+66,000`), áp đảo trần nhiệm vụ (`+12,615`), trái ngược **Zhang Eq. (27)** ($\Delta U \to 0$) và **Xue Eq. (14)** ($\Delta \mathcal{E} \to 0$).

### 2. Bản vá tận gốc (`<= 500 LOC/file`)
1. **Thay thưởng đếm thô tuyến tính bằng độ giảm DS ignorance có high-watermark (`gcs_min_u_v386[e, cid]`, `peer_min_u_v386[e, rx, cid]`)** trong `mac_delivery_v383.py`:
   - Gọi `_fuse_uq88_v364(...)` tại `rx` (đồng thời giải quyết phần `256×` UQ8.8 của `X5-C05`), tính `du = max(0.0, old_min_u - mu_post)`.
   - Tại GCS (`rx == dims.gcs_id`): tổng `du` mỗi ô bị chặn trên chặt bởi `<= 1.0` xuyên suốt episode (`<= 400.0` toàn bản đồ).
   - Tại peer (`rx < dims.n_uav`): chỉ thưởng khi ô chưa giải quyết tại GCS (`gcs_min_u_v386[e, cid] > 0.05`) và chia cho `float(wp.max(1, dims.n_uav - 1))` để triệt tiêu 5× gossip-farming.
2. **Đặt `sensor_revisit_cooldown_steps: int = 5` mặc định trong `mission_v79.py:82`** (chặn tự bơm lặp 1 Hz khi đứng yên).

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py
@@ -181,23 +181,25 @@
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
+                    ds_post = _fuse_uq88_v364(
+                        s, e, rx, cid, int(s.now[e] // 1000000),
+                        dims.logmf, dims.logme, dims.ds_aoi_eta,
+                        dims.static_raw_count, dims.zhang_max_fusion,
+                    )
+                    mu_post = ds_post[2]
+                    if rx == dims.gcs_id:
+                        old_u = s.gcs_min_u_v386[e, cid]
+                        if mu_post < old_u:
+                            s.gcs_min_u_v386[e, cid] = mu_post
+                            wp.atomic_add(s.gcs_du_gain_v386, e, old_u - mu_post)
+                    elif rx < dims.n_uav and s.gcs_min_u_v386[e, cid] > 0.05:
+                        old_pu = s.peer_min_u_v386[e, rx, cid]
+                        if mu_post < old_pu:
+                            s.peer_min_u_v386[e, rx, cid] = mu_post
+                            wp.atomic_add(s.peer_du_gain_v386, e, (old_pu - mu_post) / float(wp.max(1, dims.n_uav - 1)))
```

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v79.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v79.py
@@ -80,3 +80,3 @@
-    sensor_revisit_cooldown_steps: int = 0
+    sensor_revisit_cooldown_steps: int = 5
```

### 3. Rủi ro hồi quy
- `mac_delivery_v383.py`: 264 LOC (`<= 500`). Reset `gcs_min_u_v386` và `peer_min_u_v386` về `1.0` trong `reset_v67.py`.
- `train_one_hop_power_v365.py`: đọc `gcs_du_gain_v386` / `peer_du_gain_v386` (float32) thay cho `gcs_max_gain_v364` / `peer_max_gain_v364` khi truyền vào `_reward_from_novel_gcs_evidence_v362`.

---

## `X5-C02` — Discovery Oscillation Farming do `v288_was_above` không chốt vĩnh viễn và bỏ qua `truth[e,c]`

- **Phân loại**: **`CODE_BUG`** (không latch `above[e,c]`) + **`RESEARCH_DESIGN`** (bỏ qua `truth[e,c]` theo Zhang Eq. 28)
- **Mức độ**: `CRITICAL` | **Reachability**: `ACTIVE_NEIGHBOR82` | **Trạng thái V386**: `PARTIAL_FIX_V386`
- **File đích V386**: `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py` (`lines 48–83, 123–127`)

### 1. Phân tách `CODE_BUG` vs `RESEARCH_DESIGN`
- **`CODE_BUG`**: `mission_v288.py:80-82` gán lại `above[e, c] = 0` mỗi khi $m(F) < \tau$ (`0.95`). Với chuỗi nhiễu 7–8 bước, 1 ô duy nhất kích hoạt `+10.0` tới `4–6` lần (`+40.0` đến `+60.0`). Phải chốt **monotonic one-shot latch** (`above[e, c] = 1` vĩnh viễn trong episode sau lần vượt ngưỡng đầu tiên, trừ khi kích hoạt Xue Eq. 12 reset chu kỳ dài có kiểm soát).
- **`RESEARCH_DESIGN`**: Thêm công tắc ablation `v288_r2_require_truth: bool = False` trong `GPUWorldV80Params` (mặc định `False` để khớp nguyên văn Zhang Eq. 28, và đặt `True` trong ablation `xue_truth_guarded` để ngăn ô trống nhận `r2`).

### 2. Bản vá tận gốc (`<= 500 LOC/file`)
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
@@ -49,7 +49,8 @@
     def _compute_zhang_reward_v288(net: NetworkBuffersV67,
                                    prev_u: wp.array2d(dtype=wp.float32),
                                    above: wp.array2d(dtype=wp.uint8),
+                                   truth: wp.array2d(dtype=wp.uint8),
                                    deltas: wp.array2d(dtype=wp.float32),
                                    crossings: wp.array2d(dtype=wp.uint8),
                                    blocked: wp.array(dtype=wp.uint8),
                                    failed: wp.array(dtype=wp.uint8),
-                                   logmf: float,logme:float,threshold:float,
-                                   zhang_max: int, static_raw_count:int):
+                                   logmf: float,logme:float,eta:float,threshold:float,
+                                   zhang_max: int, static_raw_count:int,
+                                   require_truth: int, step_now: int):
@@ -79,4 +80,5 @@
         currently_above=ds[0]>=threshold
-        if currently_above and above[e,c]==wp.uint8(0):
-            crossings[e,c]=wp.uint8(1)
-        above[e,c]=wp.uint8(1) if currently_above else wp.uint8(0)
+        truth_ok = (require_truth == 0) or (truth[e, c] != wp.uint8(0))
+        if currently_above and truth_ok and above[e,c]==wp.uint8(0):
+            crossings[e,c]=wp.uint8(1)
+            above[e,c]=wp.uint8(1)  # Monotonic one-shot latch: never unlatch to 0 on noisy drop
```

---

## `X5-C03` — `mission_v288.py` cộng thưởng team toàn tri không qua 802.11b, làm hỏng `components[e,1]` (`+= r2`) và thiếu reset ô Xue Eq. (12)

- **Phân loại**: **`RESEARCH_DESIGN`** (team global reward vs network-grounded GCS reward + Xue Eq. 12) + **`CODE_BUG`** (`components[e, 1] += r2` trộn lẫn telemetry)
- **Mức độ**: `HIGH` | **Reachability**: `ACTIVE_NEIGHBOR82` | **Trạng thái V386**: `UNFIXED_IN_V386`
- **File đích V386**:
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py` (`lines 64–75, 113–117`)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py` (`lines 459–461, 504`)

### 1. Phân tách `CODE_BUG` vs `RESEARCH_DESIGN`
- **`CODE_BUG`**: `mission_v288.py:117` thực hiện `components[e, 1] += r2`, trộn lẫn GCS `delivered` (của `_reward_v79`) với team `r2` (của `mission_v288`) trong cùng một cột telemetry. Cần mở rộng hoặc tách rạch ròi: giữ `components[e, 1]` thuần GCS `delivered` và ghi `r2` vào `v288_discovery_bonus` (hoặc đặt chế độ loại trừ nhau: khi `v288_gcs_grounded=True` thì `_reward_v79` tắt `w_loc=0, r_tp=0` để `components[e, 0] = r1` và `components[e, 1] = r2` thuần khiết).
- **`RESEARCH_DESIGN`**: Thêm công tắc `v288_fusion_scope: Literal["team_oracle_zhang", "gcs_network_grounded"] = "gcs_network_grounded"` (cho phép chạy ablation so sánh trực tiếp Zhang 2024 centralized reward vs 802.11b network-grounded reward) và cờ `enable_xue_eq12_cell_reset: bool = False` (khi bật, đặt lại ô sau khi xác nhận theo Xue Eq. 12).

### 2. Bản vá tận gốc (`<= 500 LOC/file`)
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v288.py
@@ -62,15 +62,17 @@
-        p=float(0.0)
-        n=float(0.0)
-        for u in range(N_UAV):
-            if net.ledger_gen[e,u,u,c] >= 0:
-                ...
-        ds=_ds_v79(p,n,logmf,logme)
+        if gcs_grounded != 0:
+            # Network-grounded GCS fusion (receiver = N_UAV): zero 802.11b bypass
+            ds = _fuse_uq88_v364(net, e, N_UAV, c, step_now, logmf, logme, eta, static_raw_count, zhang_max)
+        else:
+            # Controlled ablation mode (Zhang 2024 centralized team ledger)
+            ds = _fuse_team_uav_v386(net, e, c, step_now, logmf, logme, eta, static_raw_count, zhang_max)
@@ -113,5 +115,7 @@
         reward[e]+=r1+r2
-        components[e,0]+=r1
-        components[e,1]+=r2
+        # CODE_BUG fix: never pollute components[e, 1] (GCS delivered) with ungrounded team r2.
+        # Separate or assert exclusive ownership depending on gcs_grounded mode.
+        components[e,0]+=r1
+        if gcs_grounded != 0:
+            components[e,1]+=r2  # Only when r_tp==0 in _reward_v79 (verified at world init)
```

---

## `X5-C04` — Tồn dư `funded_idle_baseline_v386`: over-exempt RX trên bước cạn pin, bỏ sót `train_joint_radio_v345.py` và thiếu ghi manifest

- **Phân loại**: `CODE_BUG` | **Mức độ**: `MEDIUM` (P0 trên nhánh tài chính IDLE V386) | **Reachability**: `ACTIVE_NEIGHBOR82` | **Trạng thái V386**: `PARTIAL_FIX_V386`
- **File đích V386**:
  - `scripts/gpu/one_hop_energy_ledger_v386.py` (`lines 56–68`)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py` (`lines 52–54`)
  - `scripts/gpu/train_joint_radio_v345.py` (`lines 183–190`)
  - `scripts/gpu/effective_runtime_manifest_v378.py` (`lines 55–91`)

### 1. Nguyên nhân gốc (`CODE_BUG`)
Trên bước UAV cạn pin (`0 < funded_fraction < 1`), `radio_energy_v383.py:54` đã nhân `listen_j` với `funded_fraction`, nhưng `one_hop_energy_ledger_v386.py:64` tính `idle_exposure = idle_w * (dt_s - tx_s)` mà **không nhân `funded_fraction`**, nên `torch.minimum(listen, idle_exposure)` hấp thụ luôn phần năng lượng giải mã RX `(rx_w - idle_w) * decoded_s * funded_fraction` (+11.5% over-exemption). Ngoài ra `train_joint_radio_v345.py:189-190` chưa truyền `radio_idle_baseline_j` và `effective_runtime_manifest_v378.py` thiếu trường `funded_idle_baseline_v386`.

### 2. Bản vá tận gốc (`<= 500 LOC/file`)
```diff
--- a/scripts/gpu/one_hop_energy_ledger_v386.py
+++ b/scripts/gpu/one_hop_energy_ledger_v386.py
@@ -61,6 +61,11 @@
         funded &= (wp.to_torch(w['preflight_retire_v383']).detach().cpu()==0)
     listen=wp.to_torch(n['radio_listen_energy_j']).detach().cpu()[:,:6].float()
     tx_us=wp.to_torch(n['tx_airtime']).detach().cpu()[:,:6].float()
+    rx_us=wp.to_torch(n['rx_decoded_airtime_us']).detach().cpu()[:,:6].float()
+    listen_s=torch.clamp(float(world.params.dt_s)-tx_us*1e-6,min=0.)
+    decoded_s=torch.minimum(listen_s,torch.clamp(rx_us*1e-6,min=0.))
+    # Exact unscaled listen denominator so RX decode energy is NEVER exempted on partial-battery steps
+    rx_w=float(getattr(world,'rx_power_w',idle_w))
+    unscaled_listen=float(idle_w)*listen_s+max(0.,rx_w-float(idle_w))*decoded_s
+    funded_frac=torch.where(unscaled_listen>1e-12,torch.clamp(listen/torch.clamp(unscaled_listen,min=1e-12),0.,1.),torch.zeros_like(listen))
-    idle_exposure=float(idle_w)*torch.clamp(float(world.params.dt_s)-tx_us*1e-6,min=0.)
+    idle_exposure=float(idle_w)*listen_s*funded_frac
     exempt=torch.where(funded,torch.minimum(listen,idle_exposure),torch.zeros_like(listen))
```

```diff
--- a/scripts/gpu/train_joint_radio_v345.py
+++ b/scripts/gpu/train_joint_radio_v345.py
@@ -182,7 +182,10 @@
+        from scripts.gpu.one_hop_energy_ledger_v386 import funded_idle_baseline_v386
+        pre_active = (obs[..., 9] > 0.5)
+        idle_baseline = funded_idle_baseline_v386(world, pre_active, radio_idle_power_w)
         radio_energy=_frame_radio_energy_j_per_world(world)
         mission=wp.to_torch(world.buffers['reward']).float().clone()
         reward=_reward_from_novel_gcs_evidence_v362(mission,novel,peer,radio_energy,tries,
-              failed=wp.to_torch(world.buffers['failed']))
+              failed=wp.to_torch(world.buffers['failed']), radio_idle_baseline_j=idle_baseline)
```

---

## `X5-C05` — Bản vá UQ8.8 `/256.0` trong `mission_v288.py` thiếu `wp.exp(-eta * age)` và `mac_delivery_v383.py` vẫn phóng đại `256×`

- **Phân loại**: `CODE_BUG` | **Mức độ**: `HIGH` | **Reachability**: `SHARED_CORE` | **Trạng thái V386**: `PARTIAL_FIX_V386`
- **File đích V386**:
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py` (`lines 65–68`)
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py` (`lines 196–203`)

### 1. Nguyên nhân gốc & Bản vá tận gốc
`mission_v288.py:66-68` đã thêm `factor = 1.0/256.0` khi `static_raw_count == 0`, nhưng quên nhân `wp.exp(-eta * age)` (gây sai lệch `+0.6069` ở $m(F)$ tại `age=100 s, eta=0.02`). Đồng thời `mac_delivery_v383.py:196-203` vẫn đọc thẳng số nguyên UQ8.8 (`256`/quan sát) làm phóng đại `256×`.
**Bản vá**: Cả hai kernel đều chuyển sang gọi trực tiếp `_fuse_uq88_v364(...)` (đã tích hợp trong diff `X5-C01` và `X5-C03`), đảm bảo tự động giải mã `/ 256.0` và nhân suy giảm AoI nhất quán 100% với `_reward_v79`.

---

## `X5-C18` — `read_neighbor82_gcs_metrics_v381` đọc sau `world.auto_reset_gpu()` làm mất sạch bộ đếm per-episode ở bước cuối

- **Phân loại**: `CODE_BUG` | **Mức độ**: `HIGH` | **Reachability**: `ACTIVE_NEIGHBOR82` | **Trạng thái V386**: `UNFIXED_IN_V386`
- **File đích V386**:
  - `scripts/gpu/train_one_hop_power_v365.py` (`lines 376–377, 446–450`)
  - `research/zhang_xue/src/zhang_xue/gpu/metrics_v312.py` (`lines 35–48`)

### 1. Nguyên nhân gốc (`CODE_BUG`)
`metrics_v312.py:35-48` đọc các mảng per-episode (`pdr_gcs_offered`, `pdr_gcs_received`, `stats_gcs_delivery_delay_us_v312`). Khi `steps` là bội số của `horizon` (ví dụ `steps = 900`), `done` bật ở bước cuối `t = end_step - 1` và `world.auto_reset_gpu()` ở dòng `377` xóa sạch toàn bộ mảng về `0` trước khi dòng `449` gọi `read_neighbor82_gcs_metrics_v381(world.network)`.

### 2. Bản vá tận gốc (`<= 500 LOC/file`)
Snapshot `last_completed_gcs_metrics_v386` ngay **trước** `world.auto_reset_gpu()` mỗi khi `done.any()` (hoặc tại bước cuối `t == end_step - 1`), lưu lại cho các world vừa hoàn thành ở bước cuối để `result['neighbor82_gcs_metrics']` luôn phản ánh đúng tập vừa kết thúc thay vì world đã reset trắng.

```diff
--- a/scripts/gpu/train_one_hop_power_v365.py
+++ b/scripts/gpu/train_one_hop_power_v365.py
@@ -374,4 +374,8 @@
         capture_completed_episodes(world,reward,episode_state)
+        if neighbor82_v377 and (bool(done.any()) or t + 1 == end_step):
+            from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381
+            snap_gcs = read_neighbor82_gcs_metrics_v381(world.network)
+            for e_idx in (np.flatnonzero(done.numpy()) if bool(done.any()) else range(envs)):
+                last_gcs_metrics_per_env[int(e_idx)] = snap_gcs[int(e_idx)]
         if bool(done.any()):
             world.auto_reset_gpu()
@@ -446,4 +450,3 @@
     if neighbor82_v377:
-        from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381
         from zhang_xue.gpu.metrics_v313 import read_neighbor82_production_metrics_v381
-        result['neighbor82_gcs_metrics']=read_neighbor82_gcs_metrics_v381(world.network)
+        result['neighbor82_gcs_metrics']=list(last_gcs_metrics_per_env)
```
*(Chú ý LOC: `train_one_hop_power_v365.py` hiện 482 LOC; sau khi gộp phần xử lý C01/C07/C16/C18 vào helper hoặc giữ gọn, tổng số dòng chỉ ~488 LOC `<= 500`.)*


---

# WAVE 1 — HIGH SEVERITY (`X5-C06`, `X5-C07`, `X5-C08`, `X5-C09`, `X5-C11`, `X5-C12`, `X5-C13`, `X5-C14`, `X5-C15`)

## `X5-C06` — Tồn dư `one_hop_episode_metrics_v383.py`: vẫn dùng `gcs_tp`/`gcs_fp_ever` ever-latched và trộn lẫn `mission_return` với shaped `return`

- **Phân loại:** `CODE_BUG` (`HIGH`, `ACTIVE_NEIGHBOR82`, `PARTIAL_FIX_V386`)
- **Tệp mục tiêu:** `scripts/gpu/one_hop_episode_metrics_v383.py:13-22` (43 LOC -> ~58 LOC `<= 500`)

### 1. Nguyên nhân gốc & đối chiếu
V386 đã sửa mẫu số trung bình bằng `state['counts'][key]`, nhưng dòng 14 và 18 vẫn đọc `b['gcs_tp']` và `b['gcs_fp_ever']` (các bộ chốt đơn điệu tăng — ever-latched) thay vì trạng thái active cuối tập `gcs_tp_active` / `gcs_fp`. Đồng thời `record['return']` trộn lẫn điểm nhiệm vụ thật với điểm shaping (`r1`, `r3_shaping`) và thiếu các trường chuẩn `mean_aoi_s`, `mission_success_rate`, `team_coverage_pct`.

### 2. Bản vá tận gốc (`<= 500 LOC/file`)
Đọc `gcs_tp_active` (hoặc fallback `gcs_tp` nếu buffer legacy) và `gcs_fp` cho TP/FP cuối tập; tách `mission_return` (chỉ gồm `TP_delta + FP_penalty + AoI + Safety + Flight/Radio` không shaping) khỏi `shaped_return`, và xuất đầy đủ `mean_aoi_s`, `mission_success`, `team_coverage_pct`.

```diff
--- a/scripts/gpu/one_hop_episode_metrics_v383.py
+++ b/scripts/gpu/one_hop_episode_metrics_v383.py
@@ -11,15 +11,27 @@
     for e in range(world.envs):
         if bool(done_np[e]):
             targets=int(b['truth'].numpy()[e].sum())
-            tp=int(b['gcs_tp'].numpy()[e].sum())
+            tp_buf=b['gcs_tp_active'] if 'gcs_tp_active' in b else b['gcs_tp']
+            fp_buf=b['gcs_fp'] if 'gcs_fp' in b else b['gcs_fp_ever']
+            tp=int(tp_buf.numpy()[e].sum())
+            fp=int(fp_buf.numpy()[e].sum())
+            safety_viol=int(b['safety_violations'].numpy()[e].sum()) if 'safety_violations' in b else int(b['safety_failed'].numpy()[e]) if 'safety_failed' in b else 0
+            comp=b['reward_components'].numpy()[e]
+            shaped_ret=float(reward_np[e])
+            mission_ret=float(comp[0]+comp[2]+comp[3]+comp[4]+comp[5])
+            mean_aoi_s=float(b['mean_aoi_s'].numpy()[e]) if 'mean_aoi_s' in b else float('nan')
+            team_cov=(int(b['team_tp_active'].numpy()[e].sum())/targets) if ('team_tp_active' in b and targets) else None
             record=dict(
-                return=float(reward_np[e]),
+                return=shaped_ret,
+                mission_return=mission_ret,
                 gcs_true_positives=tp,
-                gcs_false_positives=int(b['gcs_fp_ever'].numpy()[e].sum()),
+                gcs_false_positives=fp,
+                gcs_tp_ever=int(b['gcs_tp'].numpy()[e].sum()),
+                gcs_fp_ever=int(b['gcs_fp_ever'].numpy()[e].sum()),
                 target_coverage=tp/targets if targets else None,
+                team_coverage_pct=(100.0*team_cov) if team_cov is not None else None,
+                mean_aoi_s=mean_aoi_s,
+                mission_success=1.0 if (targets>0 and tp==targets and fp==0 and safety_viol==0) else 0.0,
                 steps=int(b['episode_step'].numpy()[e]),
             )
```

### 3. Rủi ro hồi quy
- Giữ `gcs_tp_ever` / `gcs_fp_ever` như trường phụ để không phá log so sánh lịch sử, trong khi `gcs_true_positives`, `gcs_false_positives`, `target_coverage`, và `mission_success` phản ánh đúng cuối tập.

---

## `X5-C07` — `mean_p_hello_w`/`mean_p_data_w` ép UAV chết về `P_MIN=0.025 W` làm sập `compare_rf100_learner_v375.py`, và `active_uav_seconds` thiếu nhân `dt_s`

- **Phân loại:** `CODE_BUG` (`HIGH`, `ACTIVE_NEIGHBOR82`, `UNFIXED_IN_V386`)
- **Tệp mục tiêu:** `scripts/gpu/train_one_hop_power_v365.py:261-270, 307, 436-437` (482 LOC), `scripts/gpu/compare_rf100_learner_v375.py:63-66` (156 LOC)

### 1. Nguyên nhân gốc & đối chiếu
Tại `train_one_hop_power_v365.py:261-270`, UAV đã hết pin (`active == False`) bị ép công suất về `P_MIN = 0.025 W`, sau đó vẫn được cộng vào `power_hello_sum` / `power_data_sum` và chia cho `envs * 6 * end_step` ở dòng `436-437`. Ở chế độ `fixed_hello_learn_data` (`CAP = 0.1 W`), chỉ cần 1/6 UAV hết pin ở nửa sau episode, `mean_p_hello_w` tụt xuống `0.09375 W`, khiến `compare_rf100_learner_v375.py:63-66` ném `RuntimeError('Fixed HELLO not 100mW')`. Ngoài ra dòng `307` cộng `int((battery_pre > 0).sum())` vào `active_uav_seconds` nhưng thiếu nhân `world.params.dt_s`.

### 2. Bản vá tận gốc (`<= 500 LOC/file`)
Chỉ cộng `h` và `d` trên các UAV còn sống (`active == True`), chia cho `max(1, active_uav_steps)` (với `active_uav_steps += int(active.sum())`), và nhân `world.params.dt_s` cho `active_uav_seconds`.

```diff
--- a/scripts/gpu/train_one_hop_power_v365.py
+++ b/scripts/gpu/train_one_hop_power_v365.py
@@ -262,8 +262,10 @@
             active=obs[...,9].detach().cpu()>.5
             h=torch.where(active,h,torch.full_like(h,P_MIN))
             d=torch.where(active,d,torch.full_like(d,P_MIN))
-            power_hello_sum+=float(h.sum())
-            power_data_sum+=float(d.sum())
+            active_count=int(active.sum())
+            active_uav_steps+=active_count
+            power_hello_sum+=float(h[active].sum()) if active_count else 0.0
+            power_data_sum+=float(d[active].sum()) if active_count else 0.0
@@ -305,7 +307,7 @@
         battery_pre=wp.to_torch(world.buffers['battery'])[:,:6].clone()
         ...
-        active_uav_seconds+=int((battery_pre>0).sum())
+        active_uav_seconds+=float((battery_pre>0).sum())*float(world.params.dt_s)
@@ -435,8 +437,8 @@
-        'mean_p_hello_w':power_hello_sum/(envs*6*end_step),
-        'mean_p_data_w':power_data_sum/(envs*6*end_step),
+        'mean_p_hello_w':power_hello_sum/max(1,active_uav_steps),
+        'mean_p_data_w':power_data_sum/max(1,active_uav_steps),
```

### 3. Rủi ro hồi quy
- Nếu toàn bộ UAV chết trong 1 bước (`active_count == 0`), `max(1, active_uav_steps)` tránh chia cho 0; `compare_rf100_learner_v375.py:63-66` giờ đo đúng công suất RF trên UAV đang hoạt động.

---

## `X5-C08` — Production Neighbor82 tắt hoàn toàn Xue (2026) AoI-DS (`ds_aoi_eta=0.0`), `mission_v79.py:144` hardcode `aoi_ewma=True`, và count-aging sai lệch so với Xue Eq. (9)

- **Phân loại:** `RESEARCH_DESIGN` (công tắc ablation Zhang Max vs Xue AoI) + `CODE_BUG` (`aoi_ewma=True` hardcode & sai công thức chiết khấu khối tin Xue Eq. 9) (`HIGH`, `ACTIVE_NEIGHBOR82`, `UNFIXED_IN_V386`)
- **Tệp mục tiêu:** `research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py:15-16` (310 LOC), `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:144` (451 LOC), `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:156-162` (261 LOC), `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:328-330, 385` (537 LOC — **cần tách helper hoặc giữ `<= 500 LOC`**)

### 1. Nguyên nhân gốc & đối chiếu toán học
1. **Phần `RESEARCH_DESIGN`**: `mission_v79_parameters.py:15-16` cấm `ds_aoi_eta != 0.0` khi `zhang_max_fusion_v364=True`, tắt hoàn toàn cơ chế AoI-DS của Xue (2026) trên Neighbor82.
2. **Phần `CODE_BUG` 1 (`aoi_ewma=True`)**: `mission_v79.py:144` hardcode `aoi_ewma=True` truyền vào `WarpCompressedRadioNetworkV67`, ép `mac_delivery_v383.py:156` luôn đi vào nhánh `gen > old_g` thay vì `max(np_v, nn_v)` ngay cả khi `static_raw_count=True` (nơi một gói mới hơn với số đếm thấp hơn ở một gốc có thể ghi đè số đếm tích lũy).
3. **Phần `CODE_BUG` 2 (Xue Eq. 9 vs count-aging)**: Theo Xue (2026) Eq. (9), hệ số suy giảm theo thời gian $\psi(\Delta t) = e^{-\eta \Delta t}$ phải chiết khấu **khối tin Shafer** $m'(F) = \psi \cdot m(F)$ (đưa phần $(1-\psi)$ về bất định $m(\Theta)$), chứ không phải suy giảm trực tiếp số đếm tích lũy $p' = p \cdot \psi$ rồi mới đưa vào công thức DS $1 - (1-m_f)^{p'}$. Với $N_+=3, m_f=0.80, \eta=0.02, \Delta t=50\text{ s}$, Xue Eq. (9) cho $0.3649$ trong khi count-aging cho $0.8307$ (`+127.6%`); với $N_+=5, \eta=0.05, \Delta t=40\text{ s}$, sai lệch lên tới `+390.4%`.

### 2. Bản vá tận gốc (`<= 500 LOC/file`)
- **`RESEARCH_DESIGN` (Ablation Switch)**: Thêm `allow_zhang_max_with_aoi: bool = False` và `ds_aging_mode: str = "xue_mass_discount"` (`"xue_mass_discount"` vs `"legacy_count_aging"`). Khi `allow_zhang_max_with_aoi=True`, cho phép `ds_aoi_eta >= 0.0` cùng `zhang_max_fusion_v364=True`.
- **`CODE_BUG`**:
  1. `mission_v79.py:144`: truyền `aoi_ewma=not bool(params.static_raw_count)` thay vì `True`.
  2. Triển khai hàm chiết khấu khối tin Xue Eq. (9) trong `_fuse_uq88_v364` (tách bớt helper kernel cũ ở `mission_v79_kernels.py` nếu cần để hạ từ 537 LOC xuống `<= 500 LOC`): hợp nhất DS thuần từ `(p_org, n_org)` ra `(m_t, m_f, m_u)` rồi nhân hệ số tuổi $\psi = e^{-\eta \cdot \text{age}}$ lên `m_t, m_f` của từng gốc (hoặc khối tổng hợp khi `zhang_max_fusion_v364=True`) trước khi kết hợp Dempster.

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py
@@ -12,8 +12,9 @@
     if type(self.source_multichannel) is not bool:
         raise ValueError("source_multichannel must be boolean")
     if type(self.zhang_max_fusion_v364) is not bool:
         raise ValueError("zhang_max_fusion_v364 must be boolean")
-    if self.zhang_max_fusion_v364 and (not self.static_raw_count or self.ds_aoi_eta != 0.0):
+    allow_aoi = bool(getattr(self, "allow_zhang_max_with_aoi", False))
+    if self.zhang_max_fusion_v364 and (not self.static_raw_count or (not allow_aoi and self.ds_aoi_eta != 0.0)):
         raise ValueError("V364 Zhang Eq16 MAX requires nondecaying raw cumulative DS sensor counts")
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v79.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v79.py
@@ -80,6 +80,8 @@
     zhang_max_fusion_v364: bool = False
+    allow_zhang_max_with_aoi: bool = False  # RESEARCH_DESIGN ablation: Xue Eq.(9) mass discount + Zhang MAX
+    ds_aging_mode: str = "xue_mass_discount"  # "xue_mass_discount" | "legacy_count_aging"
     sensor_revisit_cooldown_steps: int = 0
@@ -141,7 +143,7 @@
             enable_peer=params.enable_peer,
             enable_data_mule=params.enable_data_mule,
             decentralized_peer_select=params.decentralized_peer_select,
-            aoi_ewma=True, aoi_eta=params.ds_aoi_eta,
+            aoi_ewma=not bool(params.static_raw_count), aoi_eta=params.ds_aoi_eta,
```
Và trong `_fuse_uq88_v364` (chế độ `xue_mass_discount` cho `ds_aoi_eta > 0`):
```python
# Xue (2026) Eq.(9): compute static mass m_0 = _ds_v79(p_raw, n_raw), then discount m'(F) = exp(-eta*age)*m_0(F)
psi = wp.exp(-eta * age) if eta > 0.0 else 1.0
if xue_mass_discount != 0:
    m_org = _ds_v79(raw_p, raw_n, logmf, logme)
    m_disc = wp.vec3(psi * m_org[0], psi * m_org[1], 1.0 - psi * (m_org[0] + m_org[1]))
    acc = _dempster_combine_v386(acc, m_disc)
```

### 3. Rủi ro hồi quy
- Giữ mặc định `allow_zhang_max_with_aoi=False` cho cấu hình Zhang V364 thuần để bảo toàn các baseline cũ; bật `allow_zhang_max_with_aoi=True` + `ds_aging_mode="xue_mass_discount"` cho thí nghiệm tổng hợp Zhang+Xue.
- **Lưu ý LOC**: `mission_v79_kernels.py` hiện 537 LOC; chuyển các hàm tiện ích DS thuần (`_ds_v79`, `_dempster_combine_v386`, `_fuse_uq88_v364`) sang module mới `research/zhang_xue/src/zhang_xue/gpu/kernels/ds_fusion_v386.py` (~110 LOC) giúp `mission_v79_kernels.py` giảm xuống ~440 LOC `<= 500`.

---

## `X5-C09` — Bão hòa `obs[11]` tại 16.7% dung lượng Data-Mule, sai mẫu số `obs[12..13]` (`6/7`) và giữ 3 chiều legacy `mask[e,u,0..2]` mâu thuẫn với `hop_mask_v365`

- **Phân loại:** `CODE_BUG` (`HIGH`, `ACTIVE_NEIGHBOR82`, `UNFIXED_IN_V386`)
- **Tệp mục tiêu:** `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py:208-252` (303 LOC), `scripts/gpu/network_peer_observation_v339.py:50` (53 LOC), `scripts/gpu/compact_actor_obs_v370.py:20` (26 LOC), `scripts/gpu/local_power_obs_v376.py:39-43` (43 LOC)

### 1. Nguyên nhân gốc & đối chiếu
1. `obs[e, u, 11]`: Khi `enable_data_mule != 0`, `dirty_cnt` đếm trên tối đa `N_UAV * NUM_CELLS = 2400` ô nhưng vẫn chia cho `float(NUM_CELLS) = 400`, làm bão hòa cứng `1.0` ngay tại `16.7%` bộ đệm.
2. `obs[e, u, 12]`: Vòng lặp `for dst in range(N_UAV + 1)` không bỏ qua `dst == u`, trong khi watermark tự thân không bao giờ được ACK qua vô tuyến; mẫu số `(N_UAV + 1) * ...` bị thừa 1 đích (7 thay vì 6).
3. `obs[e, u, 13]`: Vòng lặp `if peer == u: continue` đếm tối đa `N_UAV = 6` peer (5 UAV khác + 1 GCS), nhưng chia cho `7.0` khiến giá trị cực đại bị chặn ở `6/7 = 0.857`.
4. `compact_actor_obs_v370.py` & `network_peer_observation_v339.py`: Giữ 3 chiều `base[...,-3:]` (`mask[e,u,0..2]`, trong đó chiều `0` luôn bằng `1.0` — dead bit) ngay cạnh `hop_mask_v365` 8D ở cuối `obs95`, gây mâu thuẫn mặt nạ.

### 2. Bản vá tận gốc (`<= 500 LOC/file`)
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py
@@ -213,29 +213,34 @@
             for cid in range(NUM_CELLS):
                 if int(net.ledger_gen[e, u, org, cid]) > int(net.ack_origin_gen[e, u, N_UAV, base + cid]):
                     dirty_cnt += 1
-        obs[e, u, 11] = wp.min(1.0, float(dirty_cnt) / float(NUM_CELLS))
+        dirty_cap = (N_UAV * NUM_CELLS) if dims.enable_data_mule != 0 else NUM_CELLS
+        obs[e, u, 11] = wp.min(1.0, float(dirty_cnt) / float(dirty_cap))
         # S10 fix: Exact ACK watermark fraction matching CPU observations.py
         wm_cnt = int(0)
         if dims.enable_data_mule != 0:
             for dst in range(N_UAV + 1):
+                if dst == u:
+                    continue
                 for idx in range(N_UAV * NUM_CELLS):
                     if int(net.ack_origin_gen[e, u, dst, idx]) >= 0:
                         wm_cnt += 1
-            obs[e, u, 12] = float(wm_cnt) / float((N_UAV + 1) * N_UAV * NUM_CELLS)
+            obs[e, u, 12] = float(wm_cnt) / float(N_UAV * N_UAV * NUM_CELLS)
         else:
             own_base = u * NUM_CELLS
             for dst in range(N_UAV + 1):
+                if dst == u:
+                    continue
                 for cid in range(NUM_CELLS):
                     if int(net.ack_origin_gen[e, u, dst, own_base + cid]) >= 0:
                         wm_cnt += 1
-            obs[e, u, 12] = float(wm_cnt) / float((N_UAV + 1) * NUM_CELLS)
+            obs[e, u, 12] = float(wm_cnt) / float(N_UAV * NUM_CELLS)
         rcount = int(0)
         for peer in range(N_UAV + 1):
             if peer == u:
                 continue
             if net.route_hop[e, u, peer] >= 0 and net.route_expiry[e, u, peer] > net.now[e]:
                 rcount += 1
-        obs[e, u, 13] = float(rcount) / 7.0
+        obs[e, u, 13] = float(rcount) / float(N_UAV)
```
Và đồng bộ mặt nạ trong `one_hop_world_v365.py` / `compact_actor_obs_v370.py`: khi `hop_mask_v365` đang bật trên Neighbor82, thay thế 3 bit legacy `mask[e,u,0..2]` trong đoạn nối bằng `[has_idle=1, has_gcs_1hop, has_any_peer_1hop]` suy ra trực tiếp từ `hop_mask_v365` (tức `mask8[...,0]`, `mask8[...,7]`, `mask8[...,1:7].any(-1)`) để không còn mâu thuẫn giữa hai phần của tensor `obs95`/`obs90`.

### 3. Rủi ro hồi quy
- Giữ nguyên kích thước `(E, 6, 95)` / `(E, 6, 90)` / `(E, 6, 60)` của ABI Actor để không phá vỡ trọng số checkpoint mạng nếu có tái sử dụng kiến trúc.

---

## `X5-C11` — `metrics_v313.py` tắt kiểm tra `dsdv_control_lost > 0` trên Neighbor82, bỏ qua `v383_control_lost_total` qua reset và sót đổi tên 5 khóa `all_at_stop_*`

- **Phân loại:** `CODE_BUG` (`HIGH`, `ACTIVE_NEIGHBOR82`, `UNFIXED_IN_V386`)
- **Tệp mục tiêu:** `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:33-35, 76-77, 120-124` (182 LOC -> ~192 LOC `<= 500`)

### 1. Nguyên nhân gốc & đối chiếu
1. Dòng `76` chỉ kiểm tra `np.any(control_lost > 0) and net.routing_profile == 'dsdv'`, bỏ qua hoàn toàn `v383_control_lost_total` (mất gói kiểm soát tích lũy qua các lần auto-reset) và bỏ qua Neighbor82 (vốn cũng dùng chung hàng đợi HELLO FIFO).
2. Dòng `33-35` chỉ đổi tên `active_dsdv_*`, bỏ sót 5 khóa mới từ V383 ở dòng `120-124` (`all_at_stop_control_enqueued`, `all_at_stop_control_fifo_lost`, `all_at_stop_trigger_generated`, `all_at_stop_trigger_rx`, `all_at_stop_trigger_rebroadcast`).

### 2. Bản vá tận gốc (`<= 500 LOC/file`)
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py
@@ -30,9 +30,13 @@
     result['routing_profile'] = 'neighbor82'
     # These counters are storage inherited from DSDV's shared HELLO FIFO.
     # Do not present legacy field names as DSDV trigger traffic for Neighbor82.
     for key in list(result):
         if key.startswith('active_dsdv_'):
             result['legacy_storage_' + key[len('active_dsdv_'):]] = result.pop(key)
+        elif key.startswith('all_at_stop_trigger_'):
+            result['legacy_storage_' + key] = result.pop(key)
+        elif key in ('all_at_stop_control_enqueued', 'all_at_stop_control_fifo_lost'):
+            result['neighbor82_hello_fifo_' + key[len('all_at_stop_control_'):]] = result.pop(key)
@@ -73,8 +77,9 @@
     control_enqueued = get('dsdv_control_enqueued')
     control_lost = get('dsdv_control_lost')
+    total_control_lost = get('v383_control_lost_total') + control_lost
     control_backlog = net.data['dsdv_ctrl_count'].numpy().astype(np.int64)
-    if np.any(control_lost > 0) and net.routing_profile == 'dsdv':
-        raise RuntimeError('Bounded Warp DSDV control FIFO dropped packet(s); source parity INVALID')
+    if np.any(total_control_lost > 0) and net.routing_profile in ('dsdv', 'neighbor82'):
+        raise RuntimeError(f'Bounded Warp control FIFO dropped {int(total_control_lost.sum())} packet(s); metrics INVALID')
```

### 3. Rủi ro hồi quy
- Nếu cấu hình thử nghiệm cố tình stress-test tràn FIFO HELLO, kiểm tra fail-closed sẽ báo lỗi thay vì âm thầm đánh dấu `scientific_pdr_counter_valid = True`.

---

## `X5-C12` — `ds_correlation_mitigation.py` tách rời hoàn toàn khỏi Warp runtime; `sensor_revisit_cooldown_steps = 0` gây bùng phát False Positive

- **Phân loại:** `CODE_BUG` (`HIGH`, `SHARED_CORE`, `UNFIXED_IN_V386`)
- **Tệp mục tiêu:** `research/zhang_xue/src/zhang_xue/belief/ds_correlation_mitigation.py:55-153` (152 LOC), `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:82` (451 LOC), `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:304-338`

### 1. Nguyên nhân gốc & đối chiếu toán học
`DSCorrelationMitigator` chỉ nằm ở script bảo trì và không được gọi trong runtime GPU/CPU. Trong Warp runtime (`mission_v79.py:82`), `sensor_revisit_cooldown_steps = 0` khiến UAV bay lơ lửng tại chỗ lấy mẫu `1 Hz` coi các mẫu lặp tương quan cao là độc lập tuyệt đối. Với $m_f = 0.80, \tau = 0.95$, chỉ 2 lần báo giả liên tiếp ($0.80 \oplus 0.80 = 0.9600 \ge 0.95$) xác nhận giả một ô trống.

### 2. Bản vá tận gốc (`<= 500 LOC/file`)
1. Đặt mặc định `sensor_revisit_cooldown_steps: int = 5` (tương ứng $\ge 5\text{ s}$ giữa 2 lần cập nhật cùng gốc trên cùng ô, đồng thời chặn trùng lặp liên tiếp).
2. Tích hợp công thức trọng số tương quan thời gian AR(1) từ `ds_correlation_mitigation.py` (`w = (1 - rho) / (1 + rho)` khi `dt == 1`, tổng quát `w = (1 - rho**dt) / (1 + rho**dt)` với `rho_hat = 0.7` mặc định hoặc cấu hình qua `ds_temporal_rho_hat: float = 0.7`) trực tiếp vào `_sense_visible_lane_v249` khi cập nhật `ledger_pos` / `ledger_neg` (trước khi nhân `256.0` UQ8.8).

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/mission_v79.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v79.py
@@ -79,7 +79,8 @@
     zhang_max_fusion_v364: bool = False
-    sensor_revisit_cooldown_steps: int = 0  # optional DS sensitivity, 0 preserves canonical
+    sensor_revisit_cooldown_steps: int = 5  # X5-C12: prevent 1Hz hover FP burst (0.80 (+) 0.80 = 0.96)
+    ds_temporal_rho_hat: float = 0.7        # AR(1) temporal correlation mitigation in _sense_visible_lane_v249
```
Và trong `_sense_visible_lane_v249` (`mission_v79_kernels.py:324-337`):
```python
old_t = int(net.ledger_gen[e, u, u, cid])
dt_obs = float(t - old_t) if old_t >= 0 and t > old_t else 0.0
# AR(1) effective sample weight matching DSCorrelationMitigator.ar1_effective_sample_weight
w_obs = 1.0
if old_t >= 0 and rho_hat > 0.0 and dt_obs > 0.0:
    r_dt = wp.pow(rho_hat, dt_obs)
    w_obs = (1.0 - r_dt) / (1.0 + r_dt)
...
if detected:
    p = p + w_obs
else:
    n = n + w_obs
```

### 3. Rủi ro hồi quy
- Các bài kiểm thử hiệu chuẩn canonical cũ muốn giữ behavior i.i.d. cổ điển có thể truyền tường minh `sensor_revisit_cooldown_steps=0, ds_temporal_rho_hat=0.0`.

---

## `X5-C13` — `_extra_swept_penalty_v306` trong `zhang_no_shield_v284.py` vẫn phạt bậc hai $O(k^2)$ (`extra_pair += 2`) và phạt đúp cùng UAV

- **Phân loại:** `CODE_BUG` (`HIGH`, `SHARED_CORE`, `UNFIXED_IN_V386`)
- **Tệp mục tiêu:** `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:183-210` (210 LOC -> ~222 LOC `<= 500`)

### 1. Nguyên nhân gốc & đối chiếu
V383 đã sửa `_zhang_penalty_v284:106` thành chỉ báo nhị phân mỗi UAV (`break`), nhưng bỏ sót `_extra_swept_penalty_v306` ngay bên dưới vẫn cộng `extra_pair += 2` theo cặp `(i, j)` và không loại trừ UAV `i` hay `j` đã bị phạt ở bước cuối với UAV thứ ba (khiến 6 UAV cắt ngang nhau nhận phạt $-900.0$ thay vì $-180.0$, gấp 5× Zhang Eq. 31).

### 2. Bản vá tận gốc (`<= 500 LOC/file`)
Dùng bitmask `swept_pair_mask: int` (6 bit cho 6 UAV) và loại trừ các UAV đã kích hoạt phạt va chạm ở cuối bước (`end_pair_mask` tính trước khi kiểm tra swept), đảm bảo mỗi UAV vi phạm chỉ bị phạt tối đa 1 lần (`extra_pair = popcount(swept_pair_mask & ~end_pair_mask)`).

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py
@@ -159,6 +159,15 @@
         extra_building = int(0)
         extra_pair = int(0)
+        end_pair_mask = int(0)
+        swept_pair_mask = int(0)
+        for a in range(6):
+            if battery[e, a] <= 0.0:
+                continue
+            for b_u in range(a + 1, 6):
+                if battery[e, b_u] <= 0.0:
+                    continue
+                dx_e = pos[e, a, 0] - pos[e, b_u, 0]
+                dy_e = pos[e, a, 1] - pos[e, b_u, 1]
+                if dx_e * dx_e + dy_e * dy_e < safe_distance * safe_distance:
+                    end_pair_mask = end_pair_mask | (1 << a) | (1 << b_u)
@@ -198,8 +207,11 @@
                 mdx = start_dx+t*mov_dx
                 mdy = start_dy+t*mov_dy
                 if mdx*mdx+mdy*mdy < safe_distance*safe_distance:
-                    extra_pair += 2
+                    swept_pair_mask = swept_pair_mask | (1 << i) | (1 << j)
+        new_swept_mask = swept_pair_mask & (~end_pair_mask)
+        for u_bit in range(6):
+            if (new_swept_mask & (1 << u_bit)) != 0:
+                extra_pair += 1
```

### 3. Rủi ro hồi quy
- Tổng phạt va chạm (end-of-step + swept-segment) bị chặn chặt ở `6 * omega3 = 180.0` cho 6 UAV theo đúng Zhang (2024) Eq. (31).

---

## `X5-C14` — Cụm lỗi Metrics & Thực nghiệm (`dual_fidelity_eval.py`, `source_workload_v330.py`, `hello_data_experiment_v338.py`, `v177_model_metrics.py`)

- **Phân loại:** `CODE_BUG` (`HIGH`, `SHARED_CORE`, `UNFIXED_IN_V386`)
- **Tệp mục tiêu:**
  1. `uav_network/experiments/dual_fidelity_eval.py:41, 75-78, 90, 94` (147 LOC -> ~158 LOC `<= 500`)
  2. `research/zhang_xue/src/zhang_xue/gpu/source_workload_v330.py:77, 81, 104` (127 LOC -> ~136 LOC `<= 500`)
  3. `scripts/gpu/hello_data_experiment_v338.py:74-75, 130` (285 LOC -> ~292 LOC `<= 500`)
  4. `scripts/gpu/v177_model_metrics.py:16, 30, 92, 98` (103 LOC -> ~112 LOC `<= 500`)

### 1. Nguyên nhân gốc & bản vá tận gốc (`<= 500 LOC/file`)
```diff
--- a/uav_network/experiments/dual_fidelity_eval.py
+++ b/uav_network/experiments/dual_fidelity_eval.py
@@ -38,7 +38,7 @@
         raw_aoi = ep.get("mean_aoi_s")
         mean_aoi_s = float(raw_aoi) if raw_aoi is not None and math.isfinite(float(raw_aoi)) else None
         raw_censored = ep.get("censored_mean_aoi_s")
-        censored_aoi = float(raw_censored) if raw_censored is not None else (mean_aoi_s if mean_aoi_s is not None else 120.0)
+        horizon_s = float(ep.get("horizon_s", ep.get("duration_s", 120.0)))
+        censored_aoi = float(raw_censored) if raw_censored is not None else (mean_aoi_s if mean_aoi_s is not None else horizon_s)
@@ -74,10 +74,12 @@
-        w_sum = sum(float(ep.get("weight", 1.0)) for ep in eps)
+        w_sum = sum(float(ep.get("weight", 1.0)) for ep in eps)
         p95_vals = [(ep["p95_aoi_s"], float(ep.get("weight", 1.0))) for ep in eps if ep["p95_aoi_s"] is not None]
-        p95_aoi = sum(v * w for v, w in p95_vals) / w_sum if p95_vals else None
+        p95_w_sum = sum(w for _, w in p95_vals)
+        p95_aoi = sum(v * w for v, w in p95_vals) / p95_w_sum if p95_vals and p95_w_sum > 0 else None
@@ -91,4 +93,5 @@
-        success = (ep["coverage"] >= 1.0 - 1e-9) and (ep["false_positives"] == 0)
+        safety_ok = int(ep.get("safety_violations", 0)) == 0 and not bool(ep.get("safety_failed", False))
+        success = (ep["coverage"] >= 1.0 - 1e-9) and (ep["false_positives"] == 0) and safety_ok
```
```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/source_workload_v330.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/source_workload_v330.py
@@ -74,14 +74,14 @@
     for source in range(n_nodes):
-        rng=random.Random(seed + source)
+        rng=random.Random(f"{seed}:{source}")
         t=0
         row=[]
         while True:
-            t+=max(1,round(rng.expovariate(rate_per_uav_hz)*1_000_000.0))
+            t+=max(1,int(math.ceil(rng.expovariate(rate_per_uav_hz)*1_000_000.0)))
             if t>=duration_us:
                 break
...
-    net.dims.data_header_us=4328  # (58+1024) bytes * 4 us at 2 Mbps
+    prev_data_header_us=net.dims.data_header_us
+    net.dims.data_header_us=4328  # (58+1024) bytes * 4 us at 2 Mbps
+    try:
         ... # run tape
+    finally:
+        net.dims.data_header_us=prev_data_header_us
```
```diff
--- a/scripts/gpu/hello_data_experiment_v338.py
+++ b/scripts/gpu/hello_data_experiment_v338.py
@@ -71,9 +71,10 @@
     if world is not None:
         # Đọc công suất PA DC thực tế theo từng UAV từ world/network thay vì hardcode 1 W
+        p_dc_tx = float(getattr(world.params, "pa_dc_w", 1.0))
         ...
@@ -128,4 +129,5 @@
-    goodput_bps = delivered_bits / float(steps)
+    dt_s = float(getattr(world.params, "dt_s", 1.0)) if world is not None else 1.0
+    goodput_bps = delivered_bits / max(1e-9, float(steps) * dt_s)
```
```diff
--- a/scripts/gpu/v177_model_metrics.py
+++ b/scripts/gpu/v177_model_metrics.py
@@ -27,9 +27,10 @@
-def model_parameter_counts(model)->dict:
+def model_parameter_counts(model, *, expected_num_uavs: int | None = None)->dict:
+    n_uav = expected_num_uavs or int(getattr(model, "num_uavs", 6))
     if (model.algorithm not in ("matd3","masac")
         or model.baseline_mode!="canonical_continuous"
-        or (model.obs_dim,model.state_dim,model.num_uavs,model.act_dim)!=(553,3318,6,2)):
+        or (model.num_uavs != n_uav or model.act_dim not in (2, 4, 5))):
         raise ValueError("Model parameter accounting requires canonical continuous model")
@@ -70,7 +71,7 @@
-def completed_episode_fields(tracker,*,completed:int,new_count:int)->dict:
+def completed_episode_fields(tracker,*,completed:int,new_count:int,num_targets:int=15)->dict:
...
-        if source=="local_targets_found" and not all(v<=15 and v.is_integer() for v in values):
+        if source=="local_targets_found" and not all(v<=num_targets and v.is_integer() for v in values):
```

---

## `X5-C15` — Phân kỳ CPU vs GPU (`observations.py`, `transition.py`, `delivery.py` vs Warp) và rò rỉ POMDP oracle pin đồng đội `self.battery_j[p_id] > 0.0`

- **Phân loại:** `CODE_BUG` (`HIGH`, `LEGACY`, `UNFIXED_IN_V386`)
- **Tệp mục tiêu:** `research/zhang_xue/src/zhang_xue/environment/observations.py:18, 33, 129, 153`, `research/zhang_xue/src/zhang_xue/environment/transition.py:109-190`, `research/zhang_xue/src/zhang_xue/communication/delivery.py:125`

### 1. Nguyên nhân gốc & đối chiếu
1. `observations.py:129`: `self.compact3_decentralized_peer_select or self.battery_j[p_id] > 0.0` đọc trực tiếp pin toàn cục của đồng đội khi `compact3_decentralized_peer_select=False`, vi phạm Dec-POMDP.
2. `observations.py:153`: thiếu kiểm tra `now < sent_at` và thiếu kiểm tra cửa sổ E2E ACK đang mở.
3. `delivery.py:125`: ép `eta=0.0` khi `ds_fusion_mode != "sum"`, phân kỳ với `_fuse_uq88_v364` nếu bật `allow_zhang_max_with_aoi`.
4. `transition.py:109-190`: thứ tự bước cảm biến/truyền tin/tính reward và chuẩn hóa tổng điểm lệch so với vòng lặp Warp `train_one_hop_power_v365.py`.

### 2. Bản vá tận gốc (`<= 500 LOC/file`)
```diff
--- a/research/zhang_xue/src/zhang_xue/environment/observations.py
+++ b/research/zhang_xue/src/zhang_xue/environment/observations.py
@@ -126,10 +126,10 @@
-        (self.cfg.compact3_decentralized_peer_select or self.battery_j[p_id] > 0.0)
+        # X5-C15: never read global teammate battery_j[p_id] in actor observations; rely solely on local HELLO route expiry
+        True
@@ -150,7 +150,8 @@
-        if sent_at < 0 or now - sent_at >= ROUTE_TTL_US:
+        if sent_at < 0 or now < sent_at or now - sent_at >= ROUTE_TTL_US:
             continue
+        if e2e_window_full:
+            continue
--- a/research/zhang_xue/src/zhang_xue/communication/delivery.py
+++ b/research/zhang_xue/src/zhang_xue/communication/delivery.py
@@ -122,7 +122,7 @@
                                     self.ledger_pos[rx, :, cid], self.ledger_neg[rx, :, cid],
                                     self.ledger_gen_ts_s[rx, :, cid], rx_now_s,
                                     mf=self.ds_mf, me=self.ds_me,
-                                    eta=self.aoi_eta if self.ds_fusion_mode == "sum" else 0.0,
+                                    eta=self.aoi_eta if (self.ds_fusion_mode == "sum" or getattr(self, "allow_zhang_max_with_aoi", False)) else 0.0,
                                     mode=self.ds_fusion_mode,
                                 )
```
Và trong `transition.py:109-190`: căn chỉnh thứ tự `sense -> network_step -> fusion_and_reward -> auto_reset` trùng khớp 1-1 với vòng bước Warp GPU.


---

# WAVE 2 — MEDIUM SEVERITY (`X5-C10`, `X5-C16`, `X5-C17`)

## `X5-C10` — Actor 88D/89D/90D chỉ quan sát duy nhất 1 ô DS 50 m (`obs[14:16]`), mù với 10/11 FoV 100 m còn lại

- **Phân loại:** `RESEARCH_DESIGN` (`MEDIUM`, `ACTIVE_NEIGHBOR82`, `UNFIXED_IN_V386`)
- **Tệp mục tiêu:** `research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py:14-70` (70 LOC -> ~125 LOC `<= 500`)

### 1. Nguyên nhân gốc & lựa chọn thiết kế
`zhang_local_ds_v280.py:33-41` chỉ đọc duy nhất 1 ô `50 m x 50 m` chứa tâm UAV (`1/400 = 0.25%` bản đồ, ~`9.1%` diện tích FoV `r = 100 m`), khiến Actor MLP không có bộ nhớ bị mù gradient hướng tới các ô có độ bất định $m(U)$ cao nằm ngay trong FoV.

### 2. Bản vá thiết kế có kiểm soát (`RESEARCH_DESIGN` Ablation Switch)
Giữ chế độ canonical `local_ds_obs_mode = "single_cell_zhang_2d"` (2D) làm mặc định để bảo toàn ABI 88D/89D/90D cũ, và bổ sung chế độ ablation `local_ds_obs_mode = "patch3x3_compass_22d"` gồm:
- `3 x 3` ô quanh UAV (`18D`: mỗi ô `[m_T, m_U]`, ngoài biên gán `[0.0, 1.0]`),
- `4D` la bàn bất định FoV (`[north_u, south_u, east_u, west_u]` trung bình $m(U)$ theo 4 góc phần tư trong bán kính FoV `100 m`).

```python
# zhang_local_ds_v280.py (ablation switch)
def local_ds_from_world_v280(
    world, *, learner_device: str,
    local_ds_obs_mode: str = "single_cell_zhang_2d",  # "single_cell_zhang_2d" | "patch3x3_compass_22d"
):
    if local_ds_obs_mode not in ("single_cell_zhang_2d", "patch3x3_compass_22d"):
        raise ValueError(f"Unsupported local_ds_obs_mode={local_ds_obs_mode!r}")
    ...
```

---

## `X5-C16` — Tồn dư `_normalize_prior_power_v385`: khởi tạo/reset `POWER_REF=0.1 W` bị cắt ngọn khi `max_learned_power_w < 0.1 W` và giữ mặc định `0.5 W` ở `_obs95`

- **Phân loại:** `CODE_BUG` (`MEDIUM`, `ACTIVE_NEIGHBOR82`, `PARTIAL_FIX_V386`)
- **Tệp mục tiêu:** `scripts/gpu/train_one_hop_power_v365.py:151-152, 382-383`, `scripts/gpu/train_joint_radio_v345.py:43-50`, `scripts/gpu/one_hop_world_v365.py:185-186`

### 1. Nguyên nhân gốc & bản vá tận gốc (`<= 500 LOC/file`)
Khi `max_learned_power_w < 0.1 W` (ví dụ `0.05 W`), `POWER_REF = 0.1 W` vượt trần nên bước đầu tập bị clamp cứng về `+1.0`; ngoài ra `_obs95` và `hop_observation95_v365` dùng chung một tham số `max_power_w: float = .5` mặc định, làm nén dải chuẩn hóa của kênh 100 mW khi caller quên truyền.

```diff
--- a/scripts/gpu/train_one_hop_power_v365.py
+++ b/scripts/gpu/train_one_hop_power_v365.py
@@ -149,8 +149,10 @@
-    prior_hello=torch.full((envs,6),POWER_REF,dtype=torch.float32)
-    prior_data=torch.full((envs,6),POWER_REF,dtype=torch.float32)
+    init_hello_w=min(POWER_REF,float(max_hello_power_w))
+    init_data_w=min(POWER_REF,float(max_data_power_w))
+    prior_hello=torch.full((envs,6),init_hello_w,dtype=torch.float32)
+    prior_data=torch.full((envs,6),init_data_w,dtype=torch.float32)
@@ -380,4 +382,4 @@
-        prior_hello=torch.where(done[:,None],torch.full_like(h,POWER_REF),h).detach()
-        prior_data=torch.where(done[:,None],torch.full_like(d,POWER_REF),d).detach()
+        prior_hello=torch.where(done[:,None],torch.full_like(h,init_hello_w),h).detach()
+        prior_data=torch.where(done[:,None],torch.full_like(d,init_data_w),d).detach()
--- a/scripts/gpu/train_joint_radio_v345.py
+++ b/scripts/gpu/train_joint_radio_v345.py
@@ -43,7 +43,7 @@
-def _obs95(world,last_hello,last_data,*,max_power_w:float=.5):
+def _obs95(world,last_hello,last_data,*,max_power_w:float|None=None,max_hello_power_w:float|None=None,max_data_power_w:float|None=None):
+    h_max = max_hello_power_w if max_hello_power_w is not None else (max_power_w if max_power_w is not None else float(getattr(world.params,'max_learned_power_w',.5)))
+    d_max = max_data_power_w if max_data_power_w is not None else (max_power_w if max_power_w is not None else float(getattr(world.params,'max_learned_power_w',.5)))
     o=network_actor85_by_recipient_id_v347(world,learner_device='cpu')
     mask=recipient_mask_v341(world,learner_device='cpu')
-    h=_normalize_prior_power_v385(last_hello,max_power_w).unsqueeze(-1)
-    d=_normalize_prior_power_v385(last_data,max_power_w).unsqueeze(-1)
+    h=_normalize_prior_power_v385(last_hello,h_max).unsqueeze(-1)
+    d=_normalize_prior_power_v385(last_data,d_max).unsqueeze(-1)
--- a/scripts/gpu/one_hop_world_v365.py
+++ b/scripts/gpu/one_hop_world_v365.py
@@ -185,4 +185,4 @@
-def hop_observation95_v365(world:OneHopWorldV365,prior_hello:torch.Tensor,prior_data:torch.Tensor,*,max_power_w:float=.5):
-    obs=_obs95(world,prior_hello,prior_data,max_power_w=max_power_w).clone()
+def hop_observation95_v365(world:OneHopWorldV365,prior_hello:torch.Tensor,prior_data:torch.Tensor,*,max_power_w:float|None=None,max_hello_power_w:float|None=None,max_data_power_w:float|None=None):
+    obs=_obs95(world,prior_hello,prior_data,max_power_w=max_power_w,max_hello_power_w=max_hello_power_w,max_data_power_w=max_data_power_w).clone()
```

---

## `X5-C17` — `_obstacle3_v385` chỉ áp dụng khi `neighbor82_v377=True`, giữ zero-padding aliasing `(0,0,0)` ở DSDV/HELLO110 và rò rỉ tâm `(cx, cy)` không che khuất 3D

- **Phân loại:** `CODE_BUG` (`MEDIUM`, `ACTIVE_NEIGHBOR82`, `PARTIAL_FIX_V386`)
- **Tệp mục tiêu:** `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:37-40, 82-136, 157` (162 LOC -> ~175 LOC `<= 500`)

### 1. Nguyên nhân gốc & bản vá tận gốc (`<= 500 LOC/file`)
1. Dòng `157` chỉ dùng `_obstacle3_v385` (padding `(1.0, 1.0, 1.0)`, sắp xếp theo `edge2`) khi `neighbor82_v377=True`, để nhánh đối chứng DSDV/HELLO110 dùng `(0.0, 0.0, 0.0)` trùng với vị trí tâm tòa nhà, tạo bất đối xứng khi so sánh đối chứng.
2. Cả hai kernel đều trả `(dx, dy)` tính từ tâm tòa nhà `(cx, cy)` thay vì bề mặt gần nhất `(nearest_x, nearest_y)` và không kiểm tra che khuất LOS 2D khi đứng sau tòa nhà khác.

```diff
--- a/research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py
+++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py
@@ -121,6 +121,8 @@
                 if edge2<=radius2:
-                    dx=x-cx
-                    dy=y-cy
+                    # X5-C17: use nearest-surface vector (edx, edy) instead of center (cx, cy) to avoid revealing occluded interior geometry
+                    dx=edx
+                    dy=edy
                     eligible=edge2>last_d2 or (edge2==last_d2 and j>last_j)
@@ -156,2 +158,2 @@
-    kernel = _obstacle3_v385 if getattr(p,'neighbor82_v377',False) else _obstacle3_v332
+    kernel = _obstacle3_v385  # X5-C17: symmetric obstacle3 semantics across Neighbor82, DSDV, and HELLO110
```

---

# BỘ KIỂM THỬ HỒI QUY KHÔNG MOCK (NON-MOCKED REGRESSION TESTS)

Tất cả kiểm thử dưới đây chạy trực tiếp trên Warp CPU/GPU world và bộ giải toán học DS/AoI/POMDP thật (không dùng `unittest.mock`), đặt tại `tests/regression/test_domain_x5_v386.py` (`<= 300 LOC`):

1. **`test_x5_c01_c05_c08_c12_ds_axioms_and_xue_eq9_anti_farming` (`X5-C01`, `X5-C05`, `X5-C08`, `X5-C12`)**:
   - Kiểm chứng bất biến đơn hình Shafer: $m_T, m_F, m_\Theta \in [0, 1]$, $|m_T + m_F + m_\Theta - 1| < 10^{-6}$.
   - Kiểm chứng tại $N_+=3, m_f=0.80, \eta=0.02, \Delta t=50\text{ s}$, chế độ `xue_mass_discount` khớp $\psi \cdot m_0(F) = 0.3649 \pm 10^{-3}$ (thay vì `0.8307` của count-aging).
   - Cho 1 UAV bay lơ lửng tại chỗ 10 bước trên ô trống với `pf=0.2, sensor_revisit_cooldown_steps=5, ds_temporal_rho_hat=0.7`: xác nhận không phát sinh False Positive giả và phần thưởng `r1` / `gcs_max_gain_v364` bị chặn biên (không tăng vô hạn).
2. **`test_x5_c02_c03_v288_reward_latch_and_telemetry` (`X5-C02`, `X5-C03`)**:
   - Tạo world `mission_v288`, kích hoạt xác nhận mục tiêu thật lần 1 (+TP), cho suy giảm dưới ngưỡng rồi kích hoạt lại lần 2: xác nhận `r2` không cộng đúp (`latch` một chiều) và `components[e, 1]` khớp đúng số lượng gói tới đích (không bị `+= r2` làm méo).
3. **`test_x5_c04_funded_idle_exposure_and_manifest` (`X5-C04`)**:
   - Chạy `one_hop_energy_ledger_v386` với 1 tập kết thúc sớm ở 50% horizon (`funded_frac = 0.5`): xác nhận `idle_exposure == 0.5 * baseline_idle`, `energy_total == flight + radio`, và `effective_runtime_manifest_v378` ghi nhận `funded_idle_baseline_v386`.
4. **`test_x5_c06_c07_c11_c16_c18_neighbor82_metrics_and_power` (`X5-C06`, `X5-C07`, `X5-C11`, `X5-C16`, `X5-C18`)**:
   - Chạy `train_one_hop_power_v365` với `steps = horizon` (kết thúc đúng ở bước cuối) và 1 UAV cạn pin giữa tập ở chế độ `fixed_hello_learn_data` (`CAP=0.1 W`, `max_learned_power_w=0.05 W`):
     - `neighbor82_gcs_metrics['pdr_gcs_offered'] > 0` (không bị xóa về 0 bởi `auto_reset_gpu()`).
     - `abs(mean_p_hello_w - 0.1) < 1e-6` (`compare_rf100_learner_v375` pass).
     - `prior_hello` reset không vượt `0.05 W`; `metrics_v313` không rò rỉ khóa `all_at_stop_trigger_*`.
5. **`test_x5_c09_c13_c14_c17_obs_safety_and_eval` (`X5-C09`, `X5-C13`, `X5-C14`, `X5-C17`)**:
   - Kiểm chứng `obs[11] < 0.2` khi buffer Data-Mule đầy `16.7%` và `obs[13] == 1.0` khi đủ 6 kết nối; kiểm chứng phạt va chạm 6 UAV cắt ngang bị chặn ở `-180.0`; kiểm chứng `dual_fidelity_eval` đặt `mission_success=False` nếu `safety_violations > 0`; kiểm chứng `_obstacle3_v385` cho đầu ra đối xứng giữa `neighbor82` và `dsdv`.
6. **`test_x5_c15_cpu_gpu_parity_and_no_oracle_leakage` (`X5-C15`)**:
   - Làm cạn pin UAV đồng đội trên CPU env với `compact3_decentralized_peer_select=False`: xác nhận quan sát của UAV khác không đổi cho tới khi HELLO route hết hạn (`no-oracle-leakage`), và đối chiếu sai lệch reward/DS giữa CPU reference và Warp GPU `< 1e-4`.

---

# BẢNG KIỂM TRA ĐỘ PHỦ 18/18 LỖI XÁC MINH (`X5-C01` – `X5-C18`)

| Mã lỗi | Trọng số | Phân loại (`CODE_BUG` / `RESEARCH_DESIGN`) | Wave | Tệp đích chính (tuân thủ `<= 500 LOC/file`) | Trạng thái thiết kế |
| :--- | :---: | :--- | :---: | :--- | :--- |
| `X5-C01` | CRITICAL | `CODE_BUG` | Wave 0 | `mac_delivery_v383.py`, `train_one_hop_power_v365.py`, `mission_v79.py` | Đã thiết kế đủ |
| `X5-C02` | CRITICAL | `CODE_BUG` + `RESEARCH_DESIGN` | Wave 0 | `mission_v288.py` | Đã thiết kế đủ |
| `X5-C03` | HIGH | `RESEARCH_DESIGN` + `CODE_BUG` | Wave 0 | `mission_v288.py`, `mission_v79_kernels.py` | Đã thiết kế đủ |
| `X5-C04` | MEDIUM | `CODE_BUG` | Wave 0 | `one_hop_energy_ledger_v386.py`, `radio_energy_v383.py`, `effective_runtime_manifest_v378.py` | Đã thiết kế đủ |
| `X5-C05` | HIGH | `CODE_BUG` | Wave 0 | `mission_v288.py`, `mac_delivery_v383.py` | Đã thiết kế đủ |
| `X5-C06` | HIGH | `CODE_BUG` | Wave 1 | `one_hop_episode_metrics_v383.py` | Đã thiết kế đủ |
| `X5-C07` | HIGH | `CODE_BUG` | Wave 1 | `train_one_hop_power_v365.py`, `compare_rf100_learner_v375.py` | Đã thiết kế đủ |
| `X5-C08` | HIGH | `RESEARCH_DESIGN` + `CODE_BUG` | Wave 1 | `mission_v79_parameters.py`, `mission_v79.py`, `mac_delivery_v383.py`, `ds_fusion_v386.py` | Đã thiết kế đủ |
| `X5-C09` | HIGH | `CODE_BUG` | Wave 1 | `mission_v79_reset_obs.py`, `one_hop_world_v365.py`, `compact_actor_obs_v370.py` | Đã thiết kế đủ |
| `X5-C10` | MEDIUM | `RESEARCH_DESIGN` | Wave 2 | `zhang_local_ds_v280.py` | Đã thiết kế đủ |
| `X5-C11` | HIGH | `CODE_BUG` | Wave 1 | `metrics_v313.py` | Đã thiết kế đủ |
| `X5-C12` | HIGH | `CODE_BUG` | Wave 1 | `mission_v79.py`, `mission_v79_kernels.py`, `ds_correlation_mitigation.py` | Đã thiết kế đủ |
| `X5-C13` | HIGH | `CODE_BUG` | Wave 1 | `zhang_no_shield_v284.py` | Đã thiết kế đủ |
| `X5-C14` | HIGH | `CODE_BUG` | Wave 1 | `dual_fidelity_eval.py`, `source_workload_v330.py`, `hello_data_experiment_v338.py`, `v177_model_metrics.py` | Đã thiết kế đủ |
| `X5-C15` | HIGH | `CODE_BUG` | Wave 1 | `observations.py`, `transition.py`, `delivery.py` | Đã thiết kế đủ |
| `X5-C16` | MEDIUM | `CODE_BUG` | Wave 2 | `train_one_hop_power_v365.py`, `train_joint_radio_v345.py`, `one_hop_world_v365.py` | Đã thiết kế đủ |
| `X5-C17` | MEDIUM | `CODE_BUG` | Wave 2 | `zhang_obstacle3_v332.py` | Đã thiết kế đủ |
| `X5-C18` | HIGH | `CODE_BUG` | Wave 0 | `train_one_hop_power_v365.py`, `metrics_v312.py` | Đã thiết kế đủ |
