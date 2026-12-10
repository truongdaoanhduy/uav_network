# BÁO CÁO TRỌNG TÀI ĐỘC LẬP & XÁC MINH ĐỒNG THUẬN — V385 DOMAIN W1 (ARBITER REPORT)

- **Phạm vi (Domain W1 — Delta V382 → V385):** 48 file sửa đổi, 18 module mới V383–V385, 58 bản vá `FIX_REPRODUCED_CPU`, phán quyết bác bỏ `V3-C24` & `V2-C12` (`ALLEGATION_REFUTED_BY_CPU`), và 61 file test mới (`test_v383/384/385_*.py`).
- **Giao thức thẩm định:** 2-Agent Consensus + 3rd-Agent Independent Verification trực tiếp trên mã nguồn V385 (`V385_FULL_SOURCE_ROOT_CAUSES_CPU_EVIDENCE_20261210/SOURCE`, READ-ONLY).
- **Báo cáo đầu vào:**
  - Agent A: `v385_audit_reports/domainW1_agentA.md` (11 vấn đề: `W1-A-01` .. `W1-A-11`)
  - Agent B: `v385_audit_reports/domainW1_agentB.md` (12 vấn đề: `W1-B-01` .. `W1-B-12`)

---

## BẢNG TỔNG HỢP KẾT QUẢ THẨM ĐỊNH

| Hạng mục | Số lượng | Chi tiết |
|---|---:|---|
| Tổng số vấn đề Agent A báo cáo | **11** | `W1-A-01` .. `W1-A-11` |
| Tổng số vấn đề Agent B báo cáo | **12** | `W1-B-01` .. `W1-B-12` |
| **CONSENSUS_ACCEPTED** (Cả A & B cùng phát hiện) | **6** | `V385-W1-C01` .. `V385-W1-C06` (đã xác minh lại toàn bộ `File:Line` và thực thi FP32 trên V385) |
| **ARBITER_CONFIRMED** (Chỉ 1 Agent, Trọng tài xác minh đúng) | **11** | `V385-W1-C07` .. `V385-W1-C17` (5 từ riêng A: `W1-A-01, 03, 06, 09, 10`; 6 từ riêng B: `W1-B-01, 05, 06, 07, 08, 11`) |
| **ARBITER_REJECTED** (False Positive / Nhánh con sai) | **1** | `V385-W1-R01` (nhánh con trong `W1-B-07` về `learning_starts_transitions` trong `v380_neighbor82_schema.py:58-60`) |
| **Tổng số vấn đề duy nhất đã xác nhận** | **17** | **1 CRITICAL**, **6 HIGH**, **9 MEDIUM**, **1 LOW** |

**Phân bố 17 vấn đề đã xác nhận theo `V385_Status`:**
- `NEW_REGRESSION`: **2** (`V385-W1-C08`, `V385-W1-C12`)
- `INCOMPLETE_V385_FIX`: **8** (`V385-W1-C03`, `V385-W1-C05`, `V385-W1-C09`, `V385-W1-C10`, `V385-W1-C11`, `V385-W1-C14`, `V385-W1-C16`, `V385-W1-C17`)
- `BRAND_NEW_BUG`: **6** (`V385-W1-C01`, `V385-W1-C04`, `V385-W1-C06`, `V385-W1-C07`, `V385-W1-C13`, `V385-W1-C15`)
- `OPEN_UNFIXED_FROM_V382`: **1** (`V385-W1-C02` — `V3-C24`)

---

## PHẦN 1: CÁC VẤN ĐỀ ĐẠT ĐỒNG THUẬN (`CONSENSUS_ACCEPTED`)

### [V385-W1-C01] Bản vá V385 `V2-C15` tính `idle_baseline` cả cho UAV đã bị preflight-retire (`0 J` radio), tạo thưởng ảo trợ cấp năng lượng TX/RX đồng đội và cộng sai telemetry trên world `failed`
- **Mức độ:** HIGH
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W1-A-02` & `W1-B-04`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** BRAND_NEW_BUG
- **Prior_V382_ID:** V382-V2-C15
- **Vị trí (File:Line trong V385):** `scripts/gpu/train_one_hop_power_v365.py:260, 356-361`; `scripts/gpu/train_joint_radio_v345.py:72-90, 189-190`; `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:271-278, 302-316`
- **Bằng chứng code (đã xác minh trên V385):**
```python
# scripts/gpu/train_one_hop_power_v365.py:260, 356-361
260:         active=obs[...,9].detach().cpu()>.5
...
356:         idle_baseline=active.to(torch.float32).sum(-1)*float(idle_power_w*world.params.dt_s)
357:         sum_fields['radio_idle_baseline_exempt_j']+=float(idle_baseline.sum())
358:         reward=_reward_from_novel_gcs_evidence_v362(mission,
359:             torch.as_tensor(delta['gcs_max_gain_v364'],dtype=torch.float32),
360:             torch.as_tensor(delta['peer_max_gain_v364'],dtype=torch.float32),joules,tries,
361:             failed=wp.to_torch(world.buffers['failed']),radio_idle_baseline_j=idle_baseline)
```
- **Nguyên nhân gốc:** `active = obs[..., 9] > .5` phản ánh `battery > 0` **trước** khi gọi `step_radio_power`. Khi `energy_full_step_preflight=True`, UAV có `0 < battery < full_step_reserve_j` bị `mute_unfunded_v252` tắt radio trước MAC nên `debit_actual_radio_v383` ghi `0.0 J` cho nó, nhưng `idle_baseline` vẫn cộng `idle_power_w * dt_s` (`0.2 J`) cho UAV retire này rồi trừ vào tổng `joules` của toàn đội. Ngoài ra, dòng 357 không lọc `failed == 0`, và `train_joint_radio_v345.py:189-190` không truyền `radio_idle_baseline_j`.
- **Tác động định lượng / Phản ví dụ:** Trong 1 world có 6 UAV (`idle_power_w=0.2`, `dt_s=1.0`), 1 UAV nghỉ hưu ở preflight (`0 J` radio), 5 UAV sống tiêu `1.0 J` IDLE + `0.2 J` TX/RX = `1.2 J`. `idle_baseline = 6 * 0.2 = 1.2 J` ⇒ `clamp(1.2 - 1.2, min=0) = 0.0 J` — xóa sạch phạt `-10 * 0.2 = -2.0` cho năng lượng TX/RX thực tế của đồng đội (tạo thưởng ảo `+2.0`/UAV nghỉ hưu) và ghi khống `+0.2 J` vào `radio_idle_baseline_exempt_j`.

---

### [V385-W1-C02] Phán quyết dứt khoát về `V3-C24`: `compute_channel_gain_v67` bản Warp thực sự vi phạm đối xứng điện từ (`gain[i,j] != gain[j,i]`) dưới FP32 và `FINAL_REPORT` mâu thuẫn với CSV
- **Mức độ:** HIGH
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W1-A-04` & `W1-B-02` — Trọng tài đã chạy kiểm chứng trực tiếp FP32)
- **Reachability:** SHARED_CORE
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V3-C24
- **Vị trí (File:Line trong V385):** `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:192-226`; `research/zhang_xue/src/zhang_xue/gpu/kernels/rect_geometry_v234.py:12-75`; `research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py:66-86`; `tests/test_v385_wave1_red.py:34-55`; `docs/v385_cpu_reverification/FINAL_REPORT_V385_CPU_20261210.md:33, 40`; `docs/v385_cpu_reverification/116_ISSUE_V385_INDEPENDENT_ADJUDICATION.csv` (dòng `V382-V3-C24`)
- **Bằng chứng code (đã xác minh trực tiếp trên V385):**
```python
# research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:206-221
206:                 fx, fy = xi - bx, yi - by
...
213:                 bb = 2.0 * (fx * dx + fy * dy)
214:                 cc = fx * fx + fy * fy - br * br
215:                 disc = bb * bb - 4.0 * a * cc
216:                 if disc < 0.0:
217:                     continue

# research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py:72-75
72:         if wp.abs(dx)<1.0e-6:
73:             if x<=bx-hx or x>=bx+hx:
74:                 return 0.0
```
- **Phán quyết dứt khoát của Trọng tài đối với việc bác bỏ `V3-C24`:**
  1. **Mâu thuẫn hồ sơ V385:** `116_ISSUE_V385_INDEPENDENT_ADJUDICATION.csv` thực tế xếp `V382-V3-C24` là `NOT_INDEPENDENTLY_VERIFIED` (với ghi chú *"additional tangency/Ulp boundary case needed"*), **không phải** `ALLEGATION_REFUTED_BY_CPU` (mục duy nhất mang nhãn `ALLEGATION_REFUTED_BY_CPU` trong CSV là `V382-V2-C12` ở hàng `V2` của `FINAL_REPORT:40`). Tuy nhiên `FINAL_REPORT_V385_CPU_20261210.md:33` lại dùng kết quả 128 mẫu ngẫu nhiên để khẳng định *"chưa tái hiện bug này"*.
  2. **Bác bỏ lập luận phủ nhận bằng thực thi trực tiếp FP32:** Khác với bản NumPy đối xứng (`phy_v67.py:123-124`), kernel Warp tính độc lập `i → j` và `j → i` mà không chuẩn hóa đầu mút `(min(i,j), max(i,j))`. Trọng tài đã chạy trực tiếp công thức FP32 của `phy_v67.py:206-226` trên phản ví dụ hình trụ `(bx=500.0, by=500.0, br=50.0, bh=75.0)` với `p_i = (277.38482666015625, 599.5075073242188, 50.0)` và `p_j = (680.5734252929688, 511.9527893066406, 50.0)` và thu được: **`i -> j = 0 (LoS)`, `j -> i = 1 (NLoS)` (`ASYMMETRIC=True`)**. Ngoài ra, nhánh hình hộp chữ nhật (`rect_geometry_v234.py`) cũng bất đối xứng 1-ULP tại góc (ví dụ `P0=(461.77703857421875, 454.14129638671875)`, `P1=(612.940673828125, 309.634521484375)`, `rect=(592.30810546875, 406.9420471191406, 39.916297912597656, 39.4250602722168)`) và nhánh `roof_diffraction_v250.py:72-75` chỉ kiểm tra đầu phát `x` khi `|dx| < 1e-6`.
  3. **Kết luận:** Lỗi `V3-C24` là **CÓ THẬT 100%** và vẫn mở (`OPEN_UNFIXED_FROM_V382`); mọi khẳng định bác bỏ `V3-C24` là **không hợp lệ**.
- **Tác động:** Tạo liên kết một chiều giả tạo (DATA đi LoS nhưng ACK chiều ngược bị suy hao NLoS hàng chục dB hoặc ngược lại) tại biên/góc vật cản, vi phạm định lý tương hỗ điện từ.

---

### [V385-W1-C03] Mục duy nhất `ALLEGATION_REFUTED_BY_CPU` (`V382-V2-C12`) bị gán sai nhãn sau khi đã âm thầm vá trong V383, để lại mã chết và vẫn sót sai lệch mục tiêu entropy khi `learn_power=True`
- **Mức độ:** HIGH
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W1-A-05` & `W1-B-03`)
- **Reachability:** SHARED_CORE
- **V385_Status:** INCOMPLETE_V385_FIX
- **Prior_V382_ID:** V382-V2-C12
- **Vị trí (File:Line trong V385):** `uav_network/algorithms/masac/learner.py:382-387`; `tests/test_v383_masac_entropy_target.py:6-18`; `docs/v385_cpu_reverification/116_ISSUE_V385_INDEPENDENT_ADJUDICATION.csv` (dòng `V382-V2-C12`)
- **Bằng chứng code (đã xác minh trên V385):**
```python
# uav_network/algorithms/masac/learner.py:382-387
382:                 active = (obs[:, 9] > .5).float()
383:                 controls = (self.continuous_dim - probs[:, 0].detach() if self.learn_power
384:                             else self.continuous_dim - int(self.continuous_dim > self.config.motion_dim))
385:                 target_c=(a.target_continuous_entropy / self.continuous_dim * controls * active
386:                           if self.learn_power else a.target_continuous_entropy * active)
387:                 targets_c.append(target_c.mean())
```
- **Nguyên nhân gốc:** Trong V382 gốc (`continuous_dim=3`, `motion_dim=2`, `learn_power=False`, `target_continuous_entropy=-2.0`), công thức cũ tính `(-2.0 / 3) * 2 = -1.3333` — cáo buộc `V382-V2-C12` là **đúng 100%**. Tác giả đã âm thầm vá lỗi này ở V383 bằng dòng 385-386 (để lại nhánh `else` ở dòng 384 thành mã chết), chạy test trên bản đã vá, rồi ghi nhãn `ALLEGATION_REFUTED_BY_CPU` trong CSV. Đồng thời khi `learn_power=True` với default `target_continuous_entropy=-2.0`, nếu `probs[:, 0] == 1.0`, `controls = 2.0` ⇒ `target_c = (-2.0 / 3.0) * 2.0 = -1.3333` thay vì `-2.0`.
- **Tác động:** Sai lệch bản chất phán quyết kiểm toán trong CSV/báo cáo V385 và tiếp tục lệch mục tiêu entropy `-33.3%` trên nhánh `learn_power=True` khi chọn `SILENT`.

---

### [V385-W1-C04] Module mới `one_hop_episode_metrics_v383.py` chia `mean_target_coverage` cho tổng số episode gồm cả episode `targets == 0` (`None`)
- **Mức độ:** MEDIUM
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W1-A-07` & `W1-B-09`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** BRAND_NEW_BUG
- **Prior_V382_ID:** NONE
- **Vị trí (File:Line trong V385):** `scripts/gpu/one_hop_episode_metrics_v383.py:13-39`
- **Bằng chứng code:** `capture_completed_episodes` đặt `target_coverage = tp/targets if targets else None`, bỏ qua cộng `totals['target_coverage']` khi `None`, nhưng `episode_summary` luôn chia cho `n = state['episodes']` thay vì đếm mẫu số riêng cho từng khóa có giá trị khác `None`.
- **Tác động định lượng / Phản ví dụ:** Episode 1 có `targets=4, tp=4` (`1.0`), Episode 2 có `targets=0` (`None`) ⇒ `mean_target_coverage` bị tính thành `1.0 / 2 = 0.5` thay vì `1.0`; nếu mọi episode đều có `targets=0`, khóa `'mean_target_coverage'` biến mất khỏi JSON kết quả.

---

### [V385-W1-C05] Bản vá `V5-C06` dùng chung trần `max_learned_power_w` cho cả `prior_hello` và `prior_data` (kẹp bão hòa khi `fixed_hello_w_override > max_learned_power_w`) và bỏ sót `run_joint_radio_cpu_v345`
- **Mức độ:** MEDIUM
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W1-A-08` & `W1-B-10`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** INCOMPLETE_V385_FIX
- **Prior_V382_ID:** V382-V5-C06
- **Vị trí (File:Line trong V385):** `scripts/gpu/train_joint_radio_v345.py:30-49, 130, 174`; `scripts/gpu/train_one_hop_power_v365.py:188, 203, 319`; `scripts/gpu/one_hop_cli_v383.py:103-104`
- **Bằng chứng code:** `_obs95` dùng cùng `max_power_w = max_learned_power_w` để chuẩn hóa và kẹp `torch.clamp(..., -1., 1.)` cho cả `last_hello` lẫn `last_data`, trong khi `run_joint_radio_cpu_v345` không truyền `max_power_w` (giữ mặc định `0.5`).
- **Tác động định lượng / Phản ví dụ:** Trong ablation `power_mode='fixed_hello_learn_data'`, `max_learned_power_w=0.1`, `--fixed-hello-w-override 0.5` (hoặc `0.25`): `_normalize_prior_power_v385(0.5, 0.1) == 1.0 == _normalize_prior_power_v385(0.1, 0.1)`, gây aliasing đầu vào quan sát.

---

### [V385-W1-C06] Điểm mù hệ thống trong bộ 61 file test mới (`test_v383/384/385_*.py`) và biên an toàn 0 dòng ở `train_one_hop_power_v365.py`
- **Mức độ:** MEDIUM
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W1-A-11` & `W1-B-12`)
- **Reachability:** SHARED_CORE
- **V385_Status:** BRAND_NEW_BUG
- **Prior_V382_ID:** NONE
- **Vị trí (File:Line trong V385):** `tests/test_v385_wave1_red.py:34-55`; `tests/test_v383_masac_entropy_target.py:6-18`; `tests/test_v383_actual_radio_debit.py:5-20`; `tests/test_v383_preflight_snapshot.py:19-32`; `tests/test_v384_data_mule_topk.py:8-33`; `tests/test_v384_rx_union_energy.py`; `tests/test_v383_episode_snapshot.py`; `tests/test_v383_owned_module_sizes.py`; `scripts/gpu/train_one_hop_power_v365.py` (đúng `500/500` dòng)
- **Nguyên nhân gốc & Tác động:** Các test mới bỏ sót toàn bộ tổ hợp biên quan trọng (128 mẫu ngẫu nhiên bỏ qua biên 1-ULP/trụ/mái của `V3-C24`; test hậu-vá `V2-C12`; không test `own=0, peer>62` ở Data Mule; không test tắt 1 trong 2 cờ power control ở `debit_actual_radio_v383`; không test hỗn hợp 1 UAV retire + 5 UAV sống cho `idle_baseline`; không test `radio_alive==0` ở `source_overlap_v383.py`; không test `targets==0` và `v383_control_lost_total > 0`). Đồng thời `train_one_hop_power_v365.py` chạm đúng `500/500` dòng (thêm 1 dòng vá lỗi sẽ làm vỡ `test_v383_owned_module_sizes.py`).

---

## PHẦN 2: CÁC VẤN ĐỀ ĐƠN LẺ ĐƯỢC TRỌNG TÀI XÁC NHẬN (`ARBITER_CONFIRMED`)

### [V385-W1-C07] `debit_actual_radio_v383` nuốt trọn HELLO/DATA airtime vào `ack_us` và tính sai năng lượng PA theo `ack_tx_power_w` khi tắt một trong hai cờ power control
- **Mức độ:** CRITICAL
- **Trạng thái xác minh:** ARBITER_CONFIRMED (Chỉ Agent A: `W1-A-01`)
- **Reachability:** SHARED_CORE
- **V385_Status:** BRAND_NEW_BUG
- **Prior_V382_ID:** NONE
- **Vị trí (File:Line trong V385):** `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:25-37`; `research/zhang_xue/src/zhang_xue/gpu/kernels/event_finish_v383.py:78-86`; `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:151, 302-308`
- **Bằng chứng code (đã xác minh độc lập trên V385):**
```python
# radio_energy_v383.py:25-37
25:     total_us=net.tx_airtime[e,u]
26:     hello_us=net.hello_tx_airtime_us[e,u]
27:     data_us=net.data_tx_airtime_us[e,u]
28:     ack_us=total_us-hello_us-data_us
...
37:     joules+=(ack_tx_w_v383(dims,net.tx_power_current[e])-net.tx_power_current[e])*5.e-6*float(ack_us)

# event_finish_v383.py:78-86
78:         s.tx_airtime[e, tx] = s.tx_airtime[e, tx] + finished_us
79:         if dims.data_power_control != 0 and st == ST_TX and s.next_hop[e,tx] >= 0:
82:                 s.data_tx_airtime_us[e,tx] += finished_us
84:         if dims.hello_power_control != 0 and st == ST_TX and s.next_hop[e,tx] < 0:
85:             s.hello_tx_airtime_us[e,tx] += finished_us
```
- **Nguyên nhân gốc:** `mission_v80.py:151` bật `_actual_radio_v383 = True` bất cứ khi nào `ack_power_w_v373 != 0.1` hoặc `radio_listen_energy_v345=True`, kể cả khi `hello_power_control == 0` hoặc `data_power_control == 0`. Khi đó `hello_us` hoặc `data_us` luôn bằng `0` trong khi `total_us` vẫn cộng mọi khung, khiến `ack_us = total_us - hello_us - data_us` nuốt trọn toàn bộ HELLO/DATA airtime và áp hệ số hiệu chỉnh PA của `ack_tx_power_w` lên các khung đó.
- **Tác động định lượng / Phản ví dụ:** Với `hello_power_control=0`, `data_power_control=0`, `tx_power_w=0.1`, `ack_power_w_v373=0.5`, UAV phát `880 us` HELLO + `1000 us` DATA (`0 us` ACK) ⇒ `ack_us = 1880 us` ⇒ cộng oan `+3.76 mJ` vào `joules` (hoặc trừ oan `-0.705 mJ` nếu `ack_power_w_v373=0.025`).

---

### [V385-W1-C08] Bản vá `V3-C03` (`inject_v67.py`) cắt 75.8% dung lượng gói Data Mule (chỉ gửi 15/62 ô) khi UAV chuyển tiếp có `own_eligible = 0, peer_eligible > 62`
- **Mức độ:** HIGH
- **Trạng thái xác minh:** ARBITER_CONFIRMED (Chỉ Agent B: `W1-B-01`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** NEW_REGRESSION
- **Prior_V382_ID:** V382-V3-C03
- **Vị trí (File:Line trong V385):** `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:482-489`
- **Bằng chứng code (đã xác minh độc lập trên V385):**
```python
482:                 if too_many!=0:
486:                     cnt=0
487:                     peer_quota=wp.max(1,dims.k_entries//4)
488:                     cnt=_pack_mule_tier_topk_v384(s,dims,e,u,dst,p_idx,cnt,1,peer_quota)
489:                     cnt=_pack_mule_tier_topk_v384(s,dims,e,u,dst,p_idx,cnt,0,dims.k_entries-cnt)
```
- **Nguyên nhân gốc:** Khi `too_many != 0`, vòng `tier=1` (peer) dừng cứng tại `peer_quota = max(1, 62 // 4) = 15`, sau đó vòng `tier=0` chỉ đóng dữ liệu tự cảm biến của chính UAV `u`, **không có bước backfill ngược** các khe còn trống (`k_entries - cnt`) bằng dữ liệu đồng đội khi `own_eligible < 47`.
- **Tác động định lượng / Phản ví dụ:** UAV chuyển tiếp có `own_eligible = 0`, `peer_eligible = 100`, `k_entries = 62` ⇒ gói DATA gửi về GCS chỉ chứa **15/62 mục**, bỏ phí **47/62 khe (75.8% payload)** và làm giảm **4.13×** thông lượng Data Mule.

---

### [V385-W1-C09] `train_one_hop_power_v365.py` tính `propulsion_j` bằng năng lượng radio chưa kẹp thay vì `step_radio_energy_j`, gây âm và crash `RuntimeError` khi cạn pin trong pha debit radio
- **Mức độ:** HIGH
- **Trạng thái xác minh:** ARBITER_CONFIRMED (Chỉ Agent A: `W1-A-03`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** INCOMPLETE_V385_FIX
- **Prior_V382_ID:** NONE
- **Vị trí (File:Line trong V385):** `scripts/gpu/train_one_hop_power_v365.py:287-307`; `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:44-53`
- **Bằng chứng code (đã xác minh độc lập trên V385):** `radio_energy_v383.py:49` ghi `actual[e,u] = wp.min(battery[e,u], joules)` vào `step_radio_energy_j` nhưng vẫn lưu `listen_j` chưa kẹp vào `net.radio_listen_energy_j[e,u]` (dòng 44). `train_one_hop_power_v365.py:305-307` tính `propulsion_j = drain - retired_j - (hello_j + data_j + other_j + listen_j)` mà không dùng `step_radio_energy_j`.
- **Tác động định lượng / Phản ví dụ:** Khi UAV có `battery_pre = 0.05 J` (`energy_full_step_preflight=False`), `idle_power_w=0.2 W`, `dt_s=1.0 s`: `drain = 0.05 J`, `listen_j = 0.20 J` ⇒ `propulsion_j = -0.15 J < -1e-3` ⇒ **crash `RuntimeError("V373 negative energy")`**.

---

### [V385-W1-C10] Bản vá `V1-C03`/`V5-C15` (`metrics_v313.py:76`) tắt hoàn toàn kiểm tra `dsdv_control_lost > 0` trên Neighbor82 mà không đánh dấu `valid = False`
- **Mức độ:** HIGH
- **Trạng thái xác minh:** ARBITER_CONFIRMED (Chỉ Agent B: `W1-B-05`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** INCOMPLETE_V385_FIX
- **Prior_V382_ID:** V382-V1-C03
- **Vị trí (File:Line trong V385):** `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:74-77, 121`
- **Bằng chứng code (đã xác minh độc lập trên V385):**
```python
74:     control_lost = get('dsdv_control_lost')
76:     if np.any(control_lost > 0) and net.routing_profile == 'dsdv':
77:         raise RuntimeError('Bounded Warp DSDV control FIFO dropped packet(s); source parity INVALID')
```
- **Nguyên nhân gốc & Tác động:** Thêm `and net.routing_profile == 'dsdv'` để tránh thông báo lỗi DSDV cũ nhưng không thay thế bằng cờ mất hợp lệ hay cảnh báo cho Neighbor82, khiến tình trạng tràn control FIFO rớt gói HELLO82 bị nuốt im lặng trong `all_at_stop_control_fifo_lost`.

---

### [V385-W1-C11] `metrics_v313.py:76` bỏ sót kiểm tra `v383_control_lost_total` từ các episode đã hoàn tất trước khi reset
- **Mức độ:** MEDIUM
- **Trạng thái xác minh:** ARBITER_CONFIRMED (Chỉ Agent A: `W1-A-06`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** INCOMPLETE_V385_FIX
- **Prior_V382_ID:** V382-V1-C03
- **Vị trí (File:Line trong V385):** `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:74-77, 121`; `research/zhang_xue/src/zhang_xue/gpu/kernels/reset_v67.py:37-38`
- **Bằng chứng code (đã xác minh độc lập trên V385):** Dòng 76 chỉ kiểm tra `control_lost` (`dsdv_control_lost` của episode hiện tại chưa reset), trong khi dòng 121 xuất `all_at_stop_control_fifo_lost = (get('v383_control_lost_total') + get('dsdv_control_lost')).sum()`.
- **Tác động định lượng / Phản ví dụ:** Trong chế độ `dsdv`, nếu Episode 1 rớt 2 gói điều khiển rồi reset (`v383_control_lost_total = 2`, `dsdv_control_lost = 0`), Episode 2 kết thúc sạch ⇒ dòng 76 không ném `RuntimeError` dù `all_at_stop_control_fifo_lost == 2`.

---

### [V385-W1-C12] Hồi quy guard trần công suất DATA trong `train_one_hop_power_v365.py:264-265` làm crash `fixed_100mw` khi `max_learned_power_w < 0.1`
- **Mức độ:** MEDIUM
- **Trạng thái xác minh:** ARBITER_CONFIRMED (Chỉ Agent A: `W1-A-09`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** NEW_REGRESSION
- **Prior_V382_ID:** NONE
- **Vị trí (File:Line trong V385):** `scripts/gpu/train_one_hop_power_v365.py:141-144, 241-244, 264-265`
- **Bằng chứng code (đã xác minh độc lập trên V385):**
```python
264:         if bool((h>max(float(fixed_h or P_MIN),max_learned_power_w)+1e-6).any()) or bool((d>max_learned_power_w+1e-6).any()):
265:             raise RuntimeError('RF cap violated by actual radio commands')
```
- **Nguyên nhân gốc & Phản ví dụ:** Với `power_mode='fixed_100mw'`, `fixed_h = fixed_d = None` và `h = d = 0.1 W`. Gọi `run_one_hop_cpu_v365(..., power_mode='fixed_100mw', updates_per_step=0, max_learned_power_w=0.05)` kích hoạt `RuntimeError('RF cap violated by actual radio commands')` dù `fixed_100mw` không học công suất.

---

### [V385-W1-C13] Module tách mới `source_overlap_v383.py` thiếu điều kiện bảo vệ `s.radio_alive[e, other] == 0` khi tính nhiễu RF và thời gian bận RX union
- **Mức độ:** MEDIUM
- **Trạng thái xác minh:** ARBITER_CONFIRMED (Chỉ Agent B: `W1-B-06`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** BRAND_NEW_BUG
- **Prior_V382_ID:** NONE
- **Vị trí (File:Line trong V385):** `research/zhang_xue/src/zhang_xue/gpu/kernels/source_overlap_v383.py:26-38, 71-95` (đối chiếu `mac_v67.py:51, 143`)
- **Bằng chứng code (đã xác minh độc lập trên V385):** Cả vòng `for other in range(n):` tại `_accumulate_rf_v383` (dòng 26–38) lẫn `_source_overlap_energy_v384` (dòng 71–95) đều không có chốt `if s.radio_alive[e, other] == wp.uint8(0): continue` (khác với `mac_v67.py:51, 143`).
- **Tác động:** Nếu nút phát `other` đã tắt nguồn (`radio_alive == 0`) nhưng còn sót trạng thái `ST_TX`/`direct_ack_end != NEVER_US` trong đường gọi cô lập hoặc trước khi xóa ma trận `gain`, nó vẫn cộng nhiễu ảo và tăng năng lượng RX của các UAV còn sống.

---

### [V385-W1-C14] Bản vá `V1-C09` không chặn `legacy_ls >= steps` (gây 0 cập nhật âm thầm) và `v380_neighbor82_schema.py` thiếu kiểm tra sớm `batch_size > envs * steps`
- **Mức độ:** MEDIUM
- **Trạng thái xác minh:** ARBITER_CONFIRMED (Chỉ Agent B: `W1-B-07`, phần hợp lệ; phần về `learning_starts_transitions` bị bác bỏ tại `V385-W1-R01`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** INCOMPLETE_V385_FIX
- **Prior_V382_ID:** V382-V1-C09
- **Vị trí (File:Line trong V385):** `scripts/gpu/train_one_hop_power_v365.py:112-130`; `scripts/gpu/train_joint_radio_v345.py:101-111`; `scripts/gpu/v380_neighbor82_schema.py:52-60`
- **Bằng chứng code (đã xác minh độc lập trên V385):** `train_one_hop_power_v365.py:114-117` chỉ kiểm tra `transition_ls > envs * steps`, bỏ qua `legacy_ls >= steps`; đồng thời `v380_neighbor82_schema.py:52-60` kiểm tra `learning_starts_transitions > envs * steps` nhưng không kiểm tra `batch_size > envs * steps`.
- **Tác động định lượng / Phản ví dụ:** Chạy `train_one_hop_power_v365.py --envs 8 --steps 10 --batch 16 --learning-starts 10` vượt qua mọi preflight rồi chạy toàn bộ 10 bước với `0` cập nhật gradient.

---

### [V385-W1-C15] `optimization.py` âm thầm vô hiệu hóa tham số `check_finite=False`, ép đồng bộ host-GPU vô điều kiện
- **Mức độ:** MEDIUM
- **Trạng thái xác minh:** ARBITER_CONFIRMED (Chỉ Agent A: `W1-A-10`)
- **Reachability:** SHARED_CORE
- **V385_Status:** BRAND_NEW_BUG
- **Prior_V382_ID:** NONE
- **Vị trí (File:Line trong V385):** `uav_network/algorithms/core/optimization.py:70-72, 100-108`
- **Bằng chứng code (đã xác minh độc lập trên V385):**
```python
70: def step_optimizer(loss, optimizer, parameters, grad_clip, check_finite=True, grad_clip_mode="global"):
71:     if not torch.isfinite(loss):
72:         raise FloatingPointError("Non-finite learner loss")
...
100: def step_actor_optimizers(losses, optimizers, parameter_groups, grad_clip, check_finite=True,
101:                           grad_clip_mode="global"):
107:     if not torch.isfinite(torch.stack(losses)).all():
108:         raise FloatingPointError("Non-finite actor loss")
```
- **Nguyên nhân gốc & Tác động:** Tham số `check_finite` trở thành mã chết gây hiểu lầm API, đồng thời ép đồng bộ CUDA-host trên mọi bước cập nhật ngay cả khi caller truyền `check_finite=False` (`collect_metrics=False`).

---

### [V385-W1-C16] Bản vá `V2-C10` trong `canonical_continuous.py` tắt `requires_grad_(False)` trên critics nhưng không bọc `try...finally`
- **Mức độ:** MEDIUM
- **Trạng thái xác minh:** ARBITER_CONFIRMED (Chỉ Agent B: `W1-B-08`)
- **Reachability:** LEGACY
- **V385_Status:** INCOMPLETE_V385_FIX
- **Prior_V382_ID:** V382-V2-C10
- **Vị trí (File:Line trong V385):** `uav_network/algorithms/baselines/canonical_continuous.py:251-261, 433-447`
- **Bằng chứng code (đã xác minh độc lập trên V385):** Cả `CanonicalContinuousMATD3.update_actor` (dòng 251–261) và `CanonicalContinuousMASAC.update_actor` (dòng 433–447) đều gọi `requires_grad_(False)` trước `loss_a.backward()` và `requires_grad_(True)` ở cuối mà không có `try...finally`.
- **Tác động:** Nếu `backward()` ném ngoại lệ và caller bắt để phục hồi, toàn bộ critic bị kẹt vĩnh viễn ở `requires_grad = False`.

---

### [V385-W1-C17] Bản vá `V3-C18` (`mac_storage_v383.py:78-100`) chỉ kích hoạt nhường chỗ `PKT_E2E_ACK` trên Neighbor82 và để nguyên `pdr_gcs_admitted` của gói DATA bị đẩy
- **Mức độ:** LOW
- **Trạng thái xác minh:** ARBITER_CONFIRMED (Chỉ Agent B: `W1-B-11`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** INCOMPLETE_V385_FIX
- **Prior_V382_ID:** V382-V3-C18
- **Vị trí (File:Line trong V385):** `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:78-100`
- **Bằng chứng code (đã xác minh độc lập trên V385):** Dòng 78 `if cnt >= dims.q_cap and ptype == PKT_E2E_ACK and dims.neighbor82_v377 != 0:` bỏ qua chế độ DSDV (vẫn rớt âm thầm `PKT_E2E_ACK` khi đầy hàng đợi), và gói DATA bị đẩy chỉ cộng `stats_drop` mà không có bộ đếm eviction riêng cho `pdr_gcs_admitted`.

---

## CÁC PHÁT HIỆN BỊ BÁC BỎ (`ARBITER_REJECTED`)

### [V385-W1-R01] Bác bỏ nhánh con trong `W1-B-07` (Agent B): cáo buộc `v380_neighbor82_schema.py` chấp nhận `learning_starts_transitions > envs * steps` cho tới lúc chạy trainer
- **Trạng thái thẩm định:** `ARBITER_REJECTED (False Positive)` *(chỉ bác bỏ nhánh con này; phần `legacy_ls >= steps` và thiếu kiểm tra `batch_size > envs * steps` của `W1-B-07` vẫn đúng và đã được xác nhận trong `V385-W1-C14`)*
- **ID nguồn:** Agent B (`W1-B-07`)
- **Bằng chứng bác bỏ trực tiếp từ mã nguồn V385 (`scripts/gpu/v380_neighbor82_schema.py:58-60`):**
```python
58:     if (raw['updates_per_step'] > 0 and
59:             raw['learning_starts_transitions'] > raw['envs']*raw['steps']):
60:         raise ValueError('V380 warmup exceeds available transitions')
```
- **Lý do bác bỏ:** `parse_v380_neighbor82_pilot_config` **đã chặn** `learning_starts_transitions > raw['envs'] * raw['steps']` ngay tại bước parse JSON ở dòng 58–60.
