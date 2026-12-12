# BÁO CÁO KIỂM TOÁN ĐỘC LẬP — V387 DOMAIN Y5 (AGENT A)

**Phạm vi kiểm toán:** DS Evidence Theory, Age of Information (AoI), Reward Formulation & Reward Hacking (`gcs_information_gain_v387.py`, `mission_v288.py`, `mac_delivery_v383.py`), IDLE Baseline Exemption (`one_hop_energy_ledger_v386.py`), Telemetry & Metrics (`one_hop_metrics_v387.py`, `one_hop_episode_metrics_v383.py`, `metrics_v313.py`), POMDP Privacy & CPU/GPU Parity trên mã nguồn **V387** (`V387_FULL_SOURCE_97_ISSUE_CPU_EVIDENCE_20261210/SOURCE`), đối chiếu trực tiếp với:
- **Zhang et al. (2024):** *Enhancing Multi-UAV Reconnaissance and Search Through Double-Critic DDPG With Belief Probability Maps*, Drones 2024 (Eq. 16–18, Eq. 26–33).
- **Xue et al. (2026):** *Electronics* 2026, 15, 01875 (Eq. 9–15).

**Nguyên tắc độc lập:** Báo cáo thực hiện hoàn toàn độc lập trên mã nguồn V387 (chỉ đọc) và hai bài báo PDF gốc; không đọc bất kỳ tệp nào khác trong `v387_audit_reports/`.

---

## TÓM TẮT ĐIỀU HÀNH (EXECUTIVE SUMMARY)

### 1. Các lỗi V386 đã được V387 ĐÓNG THÀNH CÔNG (Verified Closures)
1. **Hover Count-Farming & 5× Peer Gossip-Farming trên nhánh `Neighbor82` (`X5-A-04` / `W5-C01`):** Đã đóng trên `neighbor82_v377=True` bằng `scripts/gpu/gcs_information_gain_v387.py` — thưởng theo độ giảm bất định đơn điệu `gcs_min_u_v387` tại sổ cái GCS (chặn trên `400.0` đơn vị = `+800.0` điểm/tập), tắt `peer_novel = 0.0`, có reset chọn lọc theo `done_wp` (`one_hop_world_v365.py:150-155`) và tự động lưu trong checkpoint (`one_hop_checkpoint_v383.py:38`). *(Tuy nhiên phát sinh lỗi mới `Y5-A-01` và chưa đóng trên nhánh non-Neighbor82 `Y5-A-02`.)*
2. **Discovery Oscillation Farming trên nhánh `Neighbor82` (`X5-A-05` / `W5-C02`):** Đã đóng trên `neighbor82_v377=True` bằng cờ `zhang_once_per_cell_v387=neighbor82_v377` (`mission_v288.py:84-88`, `train_one_hop_power_v365.py:142`). *(Vẫn mở trên DSDV/HELLO90/HELLO110 — xem `Y5-A-04`.)*
3. **Lẫn lộn `components[e,1]` giữa `r2` và GCS delivery (`X5-A-07` / `W5-C03`):** Đã đóng triệt để (`mission_v288.py:124` chuyển `r1+r2` vào `components[e,0]`, giữ `components[e,1]` thuần túy cho giao hàng GCS).
4. **Over-exempt phần dư RX trên bước cạn pin của `funded_idle_baseline_v386` (`X5-A-01`):** Đã đóng triệt để (`one_hop_energy_ledger_v386.py:74-85` tính `requested_listen` và nhân `idle_exposure * funded_fraction`).
5. **Sai lệch `mean_p_hello_w`/`mean_p_data_w` do UAV chết ép về `P_MIN=0.025 W` trên `train_one_hop_power_v365.py` (`X5-A-08` / `W5-C15`):** Đã đóng trên `train_one_hop_power_v365.py` qua `powered_sample_v387` và `mean_active_power_v387` (`one_hop_metrics_v387.py:6-17`, `train_one_hop_power_v365.py:270-274, 449-450`). *(Vẫn mở trên `train_joint_radio_v345.py` — xem `Y5-A-07`.)*
6. **Chụp metric GCS trước `auto_reset_gpu()`:** Đã bổ sung `accumulate_neighbor82_completed_v387` (`one_hop_metrics_v387.py:20-55`, `train_one_hop_power_v365.py:386-389`). *(Còn lỗi tổng hợp và khóa hậu-reset — xem `Y5-A-06`.)*

### 2. Tổng hợp 16 phát hiện còn mở / mới phát sinh trên V387 (`Y5-A-01` – `Y5-A-16`)
- **Theo Severity:** **1 CRITICAL (P0)** (`Y5-A-02`), **11 HIGH (P1)**, **4 MEDIUM (P2)**.
- **Theo `Bug_Class`:** **13 `CODE_BUG`**, **3 `RESEARCH_DESIGN`** (`Y5-A-03`, `Y5-A-09`, `Y5-A-11`).
- **Theo `V387_Status`:** **2 `NEW_IN_V387`** (`Y5-A-01`, `Y5-A-06`), **14 `OPEN`**.

| ID | Tiêu đề ngắn | Severity | Reachability | V387_Status | Bug_Class |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `Y5-A-01` | `gcs_information_gain_v387.py` thiếu chốt `blocked`/`failed` (làm bẩn `gcs_min_u_v387` & `gcs_information_bonus`), thiếu `exp(-eta*age)` ở nhánh UQ8.8, hardcode `400` | HIGH | `ACTIVE_NEIGHBOR82` | `NEW_IN_V387` | `CODE_BUG` |
| `Y5-A-02` | Lỗ hổng **Hover Count-Farming (`+22,000`) & 5× Peer Gossip-Farming (`+66,000`)** vẫn MỞ trên mọi đường chạy non-Neighbor82 (HELLO90/110, `compare_rf100_learner_v375`, `train_joint_radio_v345`) | **CRITICAL** | `SHARED_CORE` / `DSDV` | `OPEN` | `CODE_BUG` |
| `Y5-A-03` | Xung đột quy mô thưởng (`mission_v288` `+12,150` vs `gcs_information_gain_v387` tối đa `+800`) và triệt tiêu tín hiệu trung chuyển đa chặng (`peer_novel=0`) | HIGH | `ACTIVE_NEIGHBOR82` | `OPEN` | `RESEARCH_DESIGN` |
| `Y5-A-04` | `mission_v288.py`: nhánh UQ8.8 vẫn thiếu `wp.exp(-eta*age)`; `zhang_once_per_cell_v387=False` mặc định giữ nguyên Oscillation Farming trên DSDV/HELLO90/110; thiếu Xue Eq. (12) reset | HIGH | `SHARED_CORE` / `LEGACY` | `OPEN` | `CODE_BUG` |
| `Y5-A-05` | `mac_delivery_v383.py:196-203` chưa chia `/256.0` nhánh UQ8.8 khi cộng `gcs_max_gain_v364`/`peer_max_gain_v364` (phóng đại 256×) & giả định `gen` = giây ở dòng `162, 172` | HIGH | `LEGACY` / `SHARED_CORE` | `OPEN` | `CODE_BUG` |
| `Y5-A-06` | `one_hop_metrics_v387.py`: 1 tập `cohort_invalid` làm `None` toàn bộ PDR/delay nhưng vẫn cộng dồn counts; gộp tập `unmatured` vào `completed_pdr_percent`; `neighbor82_gcs_metrics` đọc sau `auto_reset_gpu()` | MEDIUM | `ACTIVE_NEIGHBOR82` | `NEW_IN_V387` | `CODE_BUG` |
| `Y5-A-07` | `train_joint_radio_v345.py` hoàn toàn tách biệt khỏi các bản vá V386–V387 (không `funded_idle_baseline`, không `mean_active_power`, không `gcs_information_gain`, không `once_per_cell`) | HIGH | `LEGACY` / `DSDV` | `OPEN` | `CODE_BUG` |
| `Y5-A-08` | `one_hop_episode_metrics_v383.py` vẫn dùng `gcs_tp`/`gcs_fp_ever` ever-latched và thiếu AoI/độ phủ; `effective_runtime_manifest_v378.py:resolved_semantics` thiếu cờ V386/V387 | MEDIUM | `ACTIVE_NEIGHBOR82` | `OPEN` | `CODE_BUG` |
| `Y5-A-09` | Tắt `ds_aoi_eta=0.0` khi `zhang_max_fusion_v364=True` và hardcode `aoi_ewma=True` (count-aging lệch +63.7%..+390.4% so với Xue Eq. 9) | HIGH | `ACTIVE_NEIGHBOR82` | `OPEN` | `RESEARCH_DESIGN` |
| `Y5-A-10` | Lỗi chuẩn hóa `obs[11..13]` (`mission_v79_reset_obs.py:208-238`) và giữ 3 chiều `mask[e,u,0..2]` dư thừa trong observation 88D/89D/90D | HIGH | `ACTIVE_NEIGHBOR82` | `OPEN` | `CODE_BUG` |
| `Y5-A-11` | `zhang_local_ds_v280.py:33-41` chỉ cấp 1 ô DS 50 m (1/11 FoV 100 m) cho Actor — đúng Zhang Eq. (26) nhưng lệch hình học FoV tròn 100 m | MEDIUM | `ACTIVE_NEIGHBOR82` | `OPEN` | `RESEARCH_DESIGN` |
| `Y5-A-12` | `metrics_v313.py` bỏ qua `v383_control_lost_total` trong chốt fail-closed và rò rỉ 5 khóa `all_at_stop_*` không đổi tên sang Neighbor82 | HIGH | `ACTIVE_NEIGHBOR82` | `OPEN` | `CODE_BUG` |
| `Y5-A-13` | `ds_correlation_mitigation.py` tách rời khỏi Warp runtime; `sensor_revisit_cooldown_steps=0` (`mission_v79.py:82`) | HIGH | `SHARED_CORE` | `OPEN` | `CODE_BUG` |
| `Y5-A-14` | `_extra_swept_penalty_v306` (`zhang_no_shield_v284.py:183-210`) cộng phạt va chạm cặp bậc $O(k^2)$ (`extra_pair += 2`), mâu thuẫn chỉ báo nhị phân mỗi UAV của `_zhang_penalty_v284` | HIGH | `SHARED_CORE` | `OPEN` | `CODE_BUG` |
| `Y5-A-15` | `dual_fidelity_eval.py:77-78, 90` tính trung bình có trọng số của P95, sai mẫu số `w_sum`, lệch `confirmation_precision_pct`; `v177_model_metrics.py:16, 30-31` hardcode 15 mục tiêu / 6 UAV | HIGH | `SHARED_CORE` / `LEGACY` | `OPEN` | `CODE_BUG` |
| `Y5-A-16` | Rò rỉ POMDP CPU `observations.py:129` (`self.battery_j[p_id] > 0.0`) + sai lệch CPU/GPU parity; reset `prior_hello`/`prior_data` về `0.1 W`; `(0,0,0)` zero-padding aliasing trên DSDV/HELLO110 | MEDIUM | `LEGACY` / `ACTIVE_NEIGHBOR82` | `OPEN` | `CODE_BUG` |

---

## CHI TIẾT CÁC PHÁT HIỆN V387 (`Y5-A-01` – `Y5-A-16`)

### [Y5-A-01] `gcs_information_gain_v387.py` thiếu chốt `blocked`/`failed` (làm bẩn `gcs_min_u_v387` & `gcs_information_bonus`), thiếu `wp.exp(-eta*age)` ở nhánh UQ8.8, và hardcode `400`
- **Severity:** HIGH (P1)
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `NEW_IN_V387`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `scripts/gpu/gcs_information_gain_v387.py:26-49, 56-61`
  - `scripts/gpu/train_one_hop_power_v365.py:345-352, 451`
  - `scripts/gpu/one_hop_world_v365.py:146-147, 153`
- **Trích mã nguồn V387:**
```python
# scripts/gpu/gcs_information_gain_v387.py:25-49
@wp.kernel
def update_gcs_info_v387(s:NetworkBuffersV67,d:SimDimsV67,
         minimum:wp.array2d(dtype=wp.float32),
         delta:wp.array2d(dtype=wp.float32),
         logmf:float,logme:float,raw_count:int,zhang_max:int):
    e,c=wp.tid()
    p=float(0.0)
    n=float(0.0)
    factor=1.0 if raw_count!=0 else 1.0/256.0
    for org in range(d.n_uav):
        if s.ledger_gen[e,d.gcs_id,org,c]>=0:
            pc=float(s.ledger_pos[e,d.gcs_id,org,c])*factor
            nc=float(s.ledger_neg[e,d.gcs_id,org,c])*factor
            if zhang_max!=0:
                p=wp.max(p,pc)
                n=wp.max(n,nc)
            else:
                p+=pc
                n+=nc
    u=_ds_v79(p,n,logmf,logme)[2]
    was=minimum[e,c]
    now=wp.min(was,u)
    delta[e,c]=wp.max(0.0,was-now)
    minimum[e,c]=now
```
```python
# scripts/gpu/train_one_hop_power_v365.py:345-352
novel=(gcs_information_gain_v387(world) if world.params.network_information_gain_reward_v387
       else torch.as_tensor(delta['gcs_max_gain_v364'],dtype=torch.float32))
...
if world.params.network_information_gain_reward_v387:
    sum_fields['gcs_info_gain_v387']+=float(novel.sum())
reward=_reward_from_novel_gcs_evidence_v362(mission,novel,peer_novel,joules,tries,
    failed=wp.to_torch(world.buffers['failed']),radio_idle_baseline_j=idle_baseline)
```
- **Nguyên nhân gốc:**
  1. Khác với `_compute_zhang_reward_v288` (`mission_v288.py:60` kiểm tra `if blocked[e]!=0 or failed[e]!=0: return`), kernel `update_gcs_info_v387` không nhận và không kiểm tra `post_step_blocked[e]` hay `failed[e]`. Khi một world bị `failed[e]=1` hoặc `blocked[e]=1`, `update_gcs_info_v387` vẫn cập nhật `minimum[e,c]` và tính `delta[e,c] > 0`. Sau đó `train_one_hop_power_v365.py:350` cộng thẳng `float(novel.sum())` vào `sum_fields['gcs_info_gain_v387']` **trước khi** `_reward_from_novel_gcs_evidence_v362` xóa `shaping` của các world `failed`. Kết quả là `sum_fields['gcs_info_gain_v387']` và `result['gcs_information_bonus']` (`train_one_hop_power_v365.py:451`) bị cộng cả phần thưởng ảo từ các bước `failed` (không khớp với thưởng thực sự đưa vào `reward_total`).
  2. Trên nhánh UQ8.8 (`raw_count == 0`), dòng `33-37` chỉ chia `/256.0` mà không nhân `wp.exp(-eta * age)` theo `ledger_gen`, không khớp với `_fuse_uq88_v364` và `_reward_v79`.
  3. Kích thước lưới `400` bị hardcode tại `gcs_information_gain_v387.py:56` và `one_hop_world_v365.py:146-147, 153` thay vì đọc `world.network.dims.num_cells`.
- **Tác động:** Sai lệch hạch toán giữa `gcs_information_bonus` báo cáo và phần thưởng thực tế khi có world `failed`; sai lệch toán học nếu bật UQ8.8 kèm `ds_aoi_eta > 0`; dễ sập nếu đổi kích thước lưới.

---

### [Y5-A-02] Lỗ hổng Hover Count-Farming (`+22,000`) & 5× Peer Gossip-Farming (`+66,000`) vẫn MỞ trên toàn bộ nhánh non-Neighbor82 (HELLO90/110, `compare_rf100_learner_v375`, `train_joint_radio_v345`)
- **Severity:** CRITICAL (P0)
- **Reachability:** `SHARED_CORE` / `DSDV` (`neighbor82_v377=False`)
- **V387_Status:** `OPEN`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `scripts/gpu/one_hop_world_v365.py:215-216`
  - `scripts/gpu/train_one_hop_power_v365.py:345-348`
  - `scripts/gpu/train_joint_radio_v345.py:180-190`
  - `scripts/gpu/compare_rf100_learner_v375.py:72-79`
- **Trích mã nguồn V387:**
```python
# scripts/gpu/one_hop_world_v365.py:215-216
if network_information_gain_reward_v387 is None:
    network_information_gain_reward_v387=neighbor82_v377
```
```python
# scripts/gpu/train_one_hop_power_v365.py:345-348
novel=(gcs_information_gain_v387(world) if world.params.network_information_gain_reward_v387
       else torch.as_tensor(delta['gcs_max_gain_v364'],dtype=torch.float32))
peer_novel=(torch.zeros_like(novel) if world.params.network_information_gain_reward_v387
            else torch.as_tensor(delta['peer_max_gain_v364'],dtype=torch.float32))
```
- **Nguyên nhân gốc:** `make_one_hop_world_v365` chỉ bật `network_information_gain_reward_v387=True` khi `neighbor82_v377=True`. Do đó, mọi thí nghiệm đối chứng dùng `hello_frame_bytes=90` hoặc `110` (bao gồm toàn bộ bộ so sánh 3 chế độ công suất `compare_rf100_learner_v375.py` và `train_joint_radio_v345.py`) vẫn chạy trên hàm thưởng tuyến tính không chặn trên `2.0 * delta['gcs_max_gain_v364'] + 0.2 * delta['peer_max_gain_v364']`.
- **Tác động:**
  - 1 UAV đứng yên tại `(75,75)` (11 ô trong FoV 100 m, `cooldown=0`) vẫn kiếm `+22,000` điểm/1000 bước từ GCS hoặc cụm 6 UAV gossip kiếm `+66,000` điểm với 0% giao hàng GCS, áp đảo hoàn toàn thưởng nhiệm vụ thực (`+12,615`).
  - Làm mất hoàn toàn tính công bằng khoa học khi so sánh trực tiếp đường chạy `Neighbor82` (thưởng thông tin bị chặn ở `+800.0`) với đường chạy đối chứng `HELLO90`/`HELLO110` (thưởng thông tin tăng vô hạn).

---

### [Y5-A-03] Xung đột quy mô thưởng (`mission_v288` `+12,150` vs `gcs_information_gain_v387` tối đa `+800`) và triệt tiêu tín hiệu trung chuyển đa chặng (`peer_novel=0`)
- **Severity:** HIGH (P1)
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `OPEN`
- **Bug_Class:** `RESEARCH_DESIGN`
- **File:Line:**
  - `scripts/gpu/train_one_hop_power_v365.py:337, 345-352`
  - `scripts/gpu/gcs_information_gain_v387.py:51-61`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:114-124`
- **Nguyên nhân gốc:** Trong `train_one_hop_power_v365.py`, `mission = world.buffers['reward']` vẫn bao gồm `r1 + r2` từ `mission_v288.py` (tính từ sổ cái tự quét của cả đội mà không cần truyền tin, tối đa `30*400 + 10*15 = +12,150`). Trong khi đó, sau khi V387 đóng lỗ hổng count-farming, thưởng truyền thông `2.0 * gcs_information_gain_v387` bị chặn trên ở **`+800.0`** (chỉ bằng **6.2%** phần thưởng `mission_v288`), và `peer_novel` bị đặt cứng về `0.0`.
- **Tác động:**
  1. Tín hiệu truyền thông vẫn bị lấn át mạnh bởi tín hiệu di chuyển khám phá tập trung (CTDE) vốn không đòi hỏi phát sóng 802.11b.
  2. Trên các địa hình cần chuyển tiếp đa chặng (Data-Mule qua peer `code 1..6`), UAV chuyển tiếp chịu phạt năng lượng tức thời `-10.0 * avoidable_energy - 0.02 * tries < 0` và nhận `0.0` thưởng trung gian, gây khó khăn nghiêm trọng cho bài toán phân bổ tín dụng trễ (delayed credit assignment). Cần công bố rõ như một lựa chọn thiết kế và có ablation với trọng số GCS hoặc bỏ `mission_v288` khỏi bài toán học radio.

---

### [Y5-A-04] `mission_v288.py`: Nhánh UQ8.8 vẫn thiếu `wp.exp(-eta*age)`; `zhang_once_per_cell_v387=False` giữ nguyên Oscillation Farming trên DSDV/HELLO90/110; thiếu Xue Eq. (12) reset
- **Severity:** HIGH (P1)
- **Reachability:** `SHARED_CORE` / `LEGACY`
- **V387_Status:** `OPEN`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:66-68, 84-88`
  - `scripts/gpu/one_hop_world_v365.py:209-212`
- **Trích mã nguồn V387:**
```python
# research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:66-68, 84-88
factor=1.0 if static_raw_count!=0 else 1.0/256.0
plus=float(net.ledger_pos[e,u,u,c])*factor
minus=float(net.ledger_neg[e,u,u,c])*factor
...
if once_per_cell != 0:
    if currently_above:
        above[e,c]=wp.uint8(1)
else:
    above[e,c]=wp.uint8(1) if currently_above else wp.uint8(0)
```
- **Nguyên nhân gốc:**
  1. Dù V386 đã thêm `factor = 1.0/256.0`, dòng `66-68` ở V387 vẫn chưa nhân `wp.exp(-eta * age)` khi `static_raw_count == 0`, lệch với `_reward_v79` và `_fuse_uq88_v364`.
  2. `zhang_once_per_cell_v387` chỉ bật khi `neighbor82_v377=True` (`train_one_hop_power_v365.py:142`), còn mặc định bằng `False` ở `one_hop_world_v365.py:212`, `train_fullflow_v336.py`, `train_joint_radio_v345.py`, và các pilot `HELLO90`/`HELLO110`. Với `confirm_th=0.95`, `pd=0.8`, `pf=0.2`, chuỗi mẫu `(2,0)->(2,1)->(3,1)->(3,2)->(4,2)->(4,3)->(5,3)` vẫn kích hoạt 4 lần cắt ngưỡng = `+40.0` điểm trên 1 ô duy nhất.
  3. Cơ chế reset ô mục tiêu sau khi xác nhận của Xue (2026) Eq. (12) (`f^h_t <- 0, π1 <- 0, π0 <- 1, πϕ <- 0`) vẫn chưa được cài đặt.

---

### [Y5-A-05] `mac_delivery_v383.py:196-203` chưa chia `/256.0` nhánh UQ8.8 (phóng đại 256× `gcs_max_gain_v364`/`peer_max_gain_v364`) & giả định `gen` = giây ở dòng `162, 172`
- **Severity:** HIGH (P1)
- **Reachability:** `LEGACY` / `SHARED_CORE` (khi `static_raw_count=False` hoặc `dt_s != 1.0`)
- **V387_Status:** `OPEN`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:132, 146-147, 162, 172, 196-203`
  - Đối chiếu: `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:322, 335-337`
- **Trích mã nguồn V387:**
```python
# research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:162, 196-203
s.ledger_rx_age_s[e, rx, org, cid] = wp.float16(wp.max(0.0, rx_now_s - float(gen)))
...
gain_pos = wp.max(0, int(np_v) - prev_pmax)
gain_neg = wp.max(0, int(nn_v) - prev_nmax)
gain_counts = gain_pos + gain_neg
if gain_counts > 0:
    if rx == dims.gcs_id:
        wp.atomic_add(s.gcs_max_gain_v364, e, gain_counts)
    else:
        wp.atomic_add(s.peer_max_gain_v364, e, gain_counts)
```
- **Nguyên nhân gốc:**
  1. `np_v` và `nn_v` giải mã từ gói tin ở dòng `146-147` mang định dạng UQ8.8 (`+256` cho mỗi mẫu cảm biến `+1.0`) khi `static_raw_count == 0` (`mission_v79_kernels.py:335-336`). Tuy nhiên `mac_delivery_v383.py:196-203` cộng thẳng hiệu nguyên `int(np_v) - prev_pmax` vào `gcs_max_gain_v364` và `peer_max_gain_v364` mà **không chia `/256`** (hay phân biệt `static_raw_count`), gây phóng đại 256× cho cả bộ đếm chẩn đoán lẫn hàm thưởng legacy khi tắt `static_raw_count`.
  2. Dòng `162` và `172` tính `rx_now_s - float(gen)`, trong khi `rx_now_s` có đơn vị **giây** còn `gen` (`mission_v79_kernels.py:322, 337`) là **chỉ số bước nguyên `t`**. Phép trừ chỉ đúng tình cờ khi `dt_s == 1.0 s`; nếu đổi bước thời gian (ví dụ `dt_s = 0.25 s`), `ledger_rx_age_s` bị sai đơn vị (và bị kẹp về `0.0` khi `t > rx_now_s`).

---

### [Y5-A-06] `one_hop_metrics_v387.py` + `train_one_hop_power_v365.py`: Lỗi đầu độc `invalid_episodes`, gộp `unmatured_episodes` vào `completed_pdr_percent`, và `neighbor82_gcs_metrics` đọc sau `auto_reset_gpu()`
- **Severity:** MEDIUM (P2)
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `NEW_IN_V387`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `scripts/gpu/one_hop_metrics_v387.py:35-55`
  - `scripts/gpu/train_one_hop_power_v365.py:386-390, 459-463`
- **Trích mã nguồn V387:**
```python
# scripts/gpu/one_hop_metrics_v387.py:47-55
r['invalid_episodes']+=int(x['cohort_invalid'])
r['unmatured_episodes']+=int(not x['pdr_matured_at_cutoff'] and x['generated_to_gcs']>0)
r['delivered_delay_ms_total']+=float(x['mean_e2e_delay_ms'] or 0.)*int(x['delivered_to_gcs'])
...
r['mean_e2e_delay_ms']=r['delivered_delay_ms_total']/good if good and not r['invalid_episodes'] else None
r['completed_pdr_percent']=100.*good/sent if sent and not r['invalid_episodes'] else None
```
- **Nguyên nhân gốc:**
  1. `accumulate_neighbor82_completed_v387` cộng dồn `generated_to_gcs` và `delivered_to_gcs` của cả các tập `cohort_invalid=True` vào tổng chung `r`, nhưng chỉ cần `invalid_episodes >= 1` thì đặt `mean_e2e_delay_ms` và `completed_pdr_percent` về `None` cho toàn bộ phiên huấn luyện.
  2. Dù dòng `48` đếm riêng `unmatured_episodes`, dòng `54` vẫn chia `100. * good / sent` trên tất cả các tập (gộp cả gói đang bay chưa kịp tới GCS lúc cắt tập) mà không tách PDR đã đáo hạn.
  3. Tại `train_one_hop_power_v365.py:462`, `result['neighbor82_gcs_metrics']` vẫn gọi `read_neighbor82_gcs_metrics_v381(world.network)` **sau khi vòng lặp kết thúc và `auto_reset_gpu()` đã xóa sạch bộ đếm của các world vừa hoàn thành**; ngược lại, nếu phiên chạy ngắn (`steps < horizon`) chưa có world nào `done`, `neighbor82_completed_gcs_v387` trả về dict rỗng `{}` thiếu toàn bộ khóa schema.

---

### [Y5-A-07] `train_joint_radio_v345.py` chưa được đồng bộ bất kỳ bản vá nào của V386–V387
- **Severity:** HIGH (P1)
- **Reachability:** `LEGACY` / `DSDV`
- **V387_Status:** `OPEN`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `scripts/gpu/train_joint_radio_v345.py:180-190, 212-213, 261-262`
- **Nguyên nhân gốc:** `train_joint_radio_v345.py` vẫn giữ nguyên toàn bộ 4 lỗi đã được vá trên `train_one_hop_power_v365.py`: (i) không truyền `radio_idle_baseline_j` vào `_reward_from_novel_gcs_evidence_v362` (dòng `189-190`), (ii) chia `mean_hello_power_w` và `mean_data_power_w` cho `envs * 6 * steps` bao gồm cả UAV chết (dòng `261-262`), (iii) giữ thưởng count-farming `2.0 * delta_gcs_max + 0.2 * delta_peer_max` (dòng `180-181`), và (iv) không bật `zhang_once_per_cell_v387`.
- **Tác động:** Mọi kết quả chạy bằng `train_joint_radio_v345.py` đều bị sai lệch về thưởng, năng lượng miễn trừ IDLE và công suất phát trung bình.

---

### [Y5-A-08] `one_hop_episode_metrics_v383.py` vẫn đọc `gcs_tp`/`gcs_fp_ever` ever-latched và thiếu AoI/độ phủ; `effective_runtime_manifest_v378.py:resolved_semantics` thiếu cờ V386/V387
- **Severity:** MEDIUM (P2)
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `OPEN`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `scripts/gpu/one_hop_episode_metrics_v383.py:26, 30`
  - `scripts/gpu/effective_runtime_manifest_v378.py:61-77`
- **Nguyên nhân gốc:**
  1. `one_hop_episode_metrics_v383.py:26, 30` vẫn lấy `b['gcs_tp']` và `b['gcs_fp_ever']` (ever-latched) thay vì `gcs_tp_active`/`gcs_fp` hiện thời cuối tập, và không ghi nhận AoI, độ phủ bản đồ, năng lượng tiêu thụ hay tỷ lệ thành công nhiệm vụ.
  2. `effective_runtime_manifest_v378.py:61-77` chưa đưa `funded_idle_baseline_v386`, `network_information_gain_reward_v387`, và `zhang_once_per_cell_v387` vào khối `resolved_semantics` (đặc biệt `funded_idle_baseline_v386` thậm chí không có trong `world.params` hay `run_settings`).

---

### [Y5-A-09] Tắt `ds_aoi_eta=0.0` khi `zhang_max_fusion_v364=True` và hardcode `aoi_ewma=True` (lệch +63.7%..+390.4% so với Xue Eq. 9)
- **Severity:** HIGH (P1)
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `OPEN`
- **Bug_Class:** `RESEARCH_DESIGN`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py:15-16`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:146`
- **Nguyên nhân gốc:** Dòng `15-16` trong `mission_v79_parameters.py` bắt buộc `static_raw_count=True` và `ds_aoi_eta == 0.0` khi bật `zhang_max_fusion_v364=True`, vô hiệu hóa hoàn toàn suy giảm niềm tin theo AoI của Xue (2026) Eq. (9). Ở nhánh legacy (`ds_aoi_eta > 0`), `mission_v79.py:146` vẫn hardcode `aoi_ewma=True` (suy giảm số đếm $N$ trước hàm phi tuyến DS thay vì suy giảm trực tiếp xác suất $\pi_1(t) = \pi_1(0) e^{-\eta \Delta t}$), tạo sai lệch **+63.7%** ($\Delta t=10\text{ s}$), **+157.8%** ($\Delta t=20\text{ s}$), và **+390.4%** ($\Delta t=40\text{ s}$) với $N=5, \eta=0.05$.

---

### [Y5-A-10] Lỗi chuẩn hóa `obs[11..13]` và giữ 3 chiều `mask[e,u,0..2]` dư thừa trong observation 88D/89D/90D
- **Severity:** HIGH (P1)
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `OPEN`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py:208-238`
  - `scripts/gpu/compact_actor_obs_v370.py:20`
  - `scripts/gpu/local_power_obs_v376.py:39-43`
- **Nguyên nhân gốc:** Trong `mission_v79_reset_obs.py:208-238`: `obs[11]` chia `dirty_cnt` (tối đa `6*400=2400` dưới Data-Mule) cho `400.0` rồi kẹp ở `1.0` (bão hòa sớm tại 16.7% công suất Data-Mule); `obs[12]` chia `wm_cnt` cho `(N_UAV + 1) * N_UAV * 400 = 7 * 6 * 400` (tính gộp cả self-slot `dst == u`); `obs[13]` chia `rcount` (tối đa `6`) cho `7.0`. Ngoài ra 3 chiều `mask[e,u,0..2]` của không gian hành động 3-nhánh cũ vẫn được nối giữ trong observation 88D/89D/90D.

---

### [Y5-A-11] `zhang_local_ds_v280.py` chỉ cấp 1 ô DS 50 m (1/11 FoV 100 m) cho Actor
- **Severity:** MEDIUM (P2)
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `OPEN`
- **Bug_Class:** `RESEARCH_DESIGN`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py:33-41`
- **Nguyên nhân gốc:** Chỉ đọc $(m_F, m_E, m_U)$ của đúng 1 ô lưới 50 m chứa tâm UAV (phù hợp chiếu đơn ô của Zhang 2024 Eq. 26), trong khi cảm biến V387 quét đồng thời 11 ô trong FoV tròn bán kính 100 m.

---

### [Y5-A-12] `metrics_v313.py` bỏ qua `v383_control_lost_total` trong chốt fail-closed và rò rỉ 5 khóa `all_at_stop_*` không đổi tên sang Neighbor82
- **Severity:** HIGH (P1)
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `OPEN`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:33-35, 76-77, 120-124`
- **Nguyên nhân gốc:** Dòng `76-77` chỉ kiểm tra `control_lost > 0` của tập đang chạy hiện tại (bỏ qua `v383_control_lost_total` đã tích lũy qua các lần `auto_reset_gpu()` và bỏ qua hoàn toàn khi `routing_profile == 'neighbor82'`). Đồng thời vòng lặp đổi tên ở dòng `33-35` chỉ bắt tiền tố `active_dsdv_*`, để lọt nguyên 5 khóa `all_at_stop_control_*` / `all_at_stop_trigger_*` sang báo cáo Neighbor82.

---

### [Y5-A-13] `ds_correlation_mitigation.py` tách rời khỏi Warp runtime; `sensor_revisit_cooldown_steps=0`
- **Severity:** HIGH (P1)
- **Reachability:** `SHARED_CORE`
- **V387_Status:** `OPEN`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:82`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:304-307`
- **Nguyên nhân gốc:** `sensor_revisit_cooldown_steps` vẫn mặc định bằng `0` và mô-đun `ds_correlation_mitigation.py` vẫn không được gọi trong đường chạy Warp, cho phép hợp nhất lặp các mẫu cảm biến tự tương quan tại chỗ và tiếp tay cho `Y5-A-02` / `Y5-A-04`.

---

### [Y5-A-14] `_extra_swept_penalty_v306` cộng phạt va chạm cặp theo bậc $O(k^2)$ (`extra_pair += 2`), mâu thuẫn chỉ báo nhị phân mỗi UAV của `_zhang_penalty_v284`
- **Severity:** HIGH (P1)
- **Reachability:** `SHARED_CORE`
- **V387_Status:** `OPEN`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:183-210`
- **Nguyên nhân gốc:** Vòng lặp cặp `for j in range(i+1, 6)` cộng `extra_pair += 2` cho mỗi cặp vi phạm quét đoạn thẳng giữa bước (bậc $k(k-1)$, tối đa `30 * omega3` cho 6 UAV), mâu thuẫn với `_zhang_penalty_v284` (chỉ báo nhị phân mỗi UAV, tối đa `6 * omega3`).

---

### [Y5-A-15] `dual_fidelity_eval.py` tính trung bình có trọng số của P95, sai mẫu số `w_sum`, lệch `confirmation_precision_pct`; `v177_model_metrics.py` hardcode 15 mục tiêu / 6 UAV
- **Severity:** HIGH (P1)
- **Reachability:** `SHARED_CORE` / `LEGACY`
- **V387_Status:** `OPEN`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `uav_network/experiments/dual_fidelity_eval.py:75-78, 90`
  - `scripts/gpu/v177_model_metrics.py:16, 30-31`
- **Nguyên nhân gốc:** Dòng `77-78` của `dual_fidelity_eval.py` lấy trung bình có trọng số của `e.p95_aoi_s` (phi tuyến tính) và chia cho `w_sum` của toàn bộ `valid_aoi_eps` ngay cả khi một số tập có `p95_aoi_s is None`; dòng `90` dùng `tot_disc / total_reported` lệch với `gcs_report_precision_pct`; `v177_model_metrics.py:16, 30-31` vẫn hardcode `full15_success` và `(553, 3318, 6, 2)`.

---

### [Y5-A-16] Rò rỉ POMDP CPU `observations.py:129` (`self.battery_j[p_id] > 0.0`), reset `prior_hello`/`prior_data` về `0.1 W`, và `(0,0,0)` zero-padding aliasing trên DSDV/HELLO110
- **Severity:** MEDIUM (P2)
- **Reachability:** `LEGACY` (`observations.py`, `zhang_obstacle3_v332.py`) & `ACTIVE_NEIGHBOR82` (`prior_hello`/`prior_data`)
- **V387_Status:** `OPEN`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/environment/observations.py:129`
  - `scripts/gpu/train_one_hop_power_v365.py:154-155, 395-396`
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:37-40`
- **Nguyên nhân gốc:**
  1. `observations.py:129` vẫn đọc trực tiếp `self.battery_j[p_id] > 0.0` từ trạng thái trung tâm khi `compact3_decentralized_peer_select=False` (vi phạm POMDP privacy & CPU/GPU parity).
  2. `train_one_hop_power_v365.py:154-155, 395-396` vẫn khởi tạo/reset `prior_hello`/`prior_data` về `POWER_REF = 0.1 W`, gây clamp về `+1.0` trong `_normalize_prior_power_v385` nếu `max_learned_power_w < 0.1 W`.
  3. `zhang_obstacle3_v332.py:37-40` vẫn đệm `(0.0, 0.0, 0.0)` cho khe chướng ngại vật trống khi `neighbor82_v377=False`, trùng với tọa độ va chạm `(0,0,0)`.
