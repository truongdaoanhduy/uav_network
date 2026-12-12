# BÁO CÁO TRỌNG TÀI ĐỘC LẬP (3RD-AGENT ARBITER) — V387 DOMAIN Y1 (DELTA AUDIT V386 → V387)

- **Phạm vi thẩm định:** Toàn bộ delta V386 → V387 gồm **11 file production sửa đổi**, **2 module production mới** (`scripts/gpu/gcs_information_gain_v387.py`, `scripts/gpu/one_hop_metrics_v387.py`), **1 file test sửa đổi** (`tests/test_v386_w3_c01_ack_pending.py`), **12 file test mới** (`tests/test_v387_*.py`), kiểm tra ngưỡng `<= 500 LOC/file`, và chấm điểm toàn bộ **13 tuyên bố `CPU_FIX_REPRODUCED`** + **14 tuyên bố `PARTIAL_CPU_OR_RESEARCH_ALTERNATIVE`** trong `docs/v387_cpu_audit/97_ISSUE_V387_EVIDENCE_ADJUDICATION.csv`.
- **Nguồn đối chiếu:**
  - Agent A: `domainY1_agentA.md` (8 ứng viên: `Y1-A-01` .. `Y1-A-08`)
  - Agent B: `domainY1_agentB.md` (7 ứng viên: `Y1-B-01` .. `Y1-B-07`)
  - Mã nguồn V387 (READ-ONLY): `V387_FULL_SOURCE_97_ISSUE_CPU_EVIDENCE_20261210/SOURCE`

---

## TỔNG HỢP KẾT QUẢ THẨM ĐỊNH

| Chỉ số | Số lượng | Ghi chú |
|---|---:|---|
| Tổng ứng viên Agent A | 8 | `Y1-A-01` .. `Y1-A-08` |
| Tổng ứng viên Agent B | 7 | `Y1-B-01` .. `Y1-B-07` |
| **CONSENSUS_ACCEPTED** (Cả A & B, đã xác minh code V387) | **7** | `Y1-C01`, `Y1-C02`, `Y1-C04`, `Y1-C05`, `Y1-C06`, `Y1-C07`, `Y1-C08` |
| **ARBITER_CONFIRMED** (Độc lập từ 1 Agent, đã xác minh code V387) | **1** | `Y1-C03` (`Y1-A-03` — GCS/DSDV/`frozen` trong `mac_storage_v383.py`) |
| **ARBITER_REJECTED** (Nhận định/trích dẫn sai lệch) | **2** | `Y1-R01` (`prod_*` reset claim), `Y1-R02` (số LOC lệch +1 của Agent B) |
| **Tổng vấn đề duy nhất được xác nhận (Confirmed Unique)** | **8** | `Y1-C01` .. `Y1-C08` (7 `CODE_BUG`, 1 mục kết hợp `CODE_BUG` + `RESEARCH_DESIGN`) |

### Kiểm tra ngưỡng `<= 500 LOC/file` trên 13 file production thuộc Delta V386 → V387
**12/13 file ĐẠT**, **1 file VI PHẠM NGƯỠNG (`+50 LOC`)**:
- `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py`: **`550 LOC`** (**VI PHẠM** `> 500 LOC`, tăng từ `536` lên `550`)
- `scripts/gpu/train_one_hop_power_v365.py`: `494 LOC` (đạt, sát trần)
- `uav_network/algorithms/masac/learner.py`: `494 LOC` (đạt, sát trần)
- `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py`: `453 LOC`
- `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py`: `409 LOC`
- `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py`: `290 LOC`
- `scripts/gpu/one_hop_world_v365.py`: `250 LOC`
- `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py`: `232 LOC`
- `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py`: `171 LOC`
- `scripts/gpu/one_hop_energy_ledger_v386.py`: `87 LOC`
- `scripts/gpu/one_hop_episode_metrics_v383.py`: `61 LOC`
- `scripts/gpu/gcs_information_gain_v387.py` *(mới)*: `61 LOC`
- `scripts/gpu/one_hop_metrics_v387.py` *(mới)*: `55 LOC`

---

## BẢNG CHẤM ĐIỂM 27 TUYÊN BỐ V387 (`13 CPU_FIX_REPRODUCED` + `14 PARTIAL_CPU_OR_RESEARCH_ALTERNATIVE`)

### 1. 13 mục V387 gắn nhãn `CPU_FIX_REPRODUCED`

| Mã V386 | Kết luận Trọng tài V387 | Bằng chứng xác minh trực tiếp trên mã nguồn V387 |
|---|---|---|
| `X1-C01` | **ĐÓNG SẠCH TRÊN WARP / CÒN LỆCH ORACLE** (`Y1-C07`) | `phy_v67.py:195-239` chuẩn hóa tọa độ `(x,y,z)` cho cả 5 mode `0..4` trên Warp; `compute_channel_gain_v67_np` (`77-118`) chưa chuẩn hóa. |
| `X1-C02` | **ĐÓNG SẠCH PHẦN LÕI / CÒN NHÁNH CHẾT** (`Y1-C07`) | `one_hop_energy_ledger_v386.py:28-30, 59` sửa `ack_power_w <= 0`, `world.pa_slope`, `flight_j = float(prop.sum())`; nhưng dòng `49-51` là dead code & dòng `23, 28` dùng `tx_power_w` tĩnh. |
| `X1-C03` | **ĐÓNG SẠCH 100%** | `one_hop_energy_ledger_v386.py:73-85` tính `requested_listen` và nhân `idle_exposure * funded_fraction`. |
| `X1-C05` | **CHƯA ĐÓNG SẠCH** (`Y1-C03`) | `mac_storage_v383.py:92-98` sửa được tail eviction cho UAV, nhưng vẫn khóa `dims.neighbor82_v377 != 0`, không xử lý hàng đợi toàn ACK trên GCS và thiếu check `s.frozen`. |
| `X1-C06` | **HỒI QUY MỚI** (`Y1-C01`) | Sửa được `KeyError: 'counts'` khi migrate (`14-21`), nhưng dòng `42` (`counts.get(key, int(state['episodes'])-1)+1`) làm sai mẫu số `mean_target_coverage` trên run mới khi các episode đầu có `targets == 0`. |
| `X2-C01` | **ĐÓNG SẠCH PHẦN LÕI / CÒN NHÁNH CHẾT** (`Y1-C07`) | `flight_j = float(prop.sum())` giữ nguyên dấu âm (`59`), còn dead branch `unattributed` ở dòng `49-51`. |
| `X2-C02` | **CHƯA ĐÓNG SẠCH** (`Y1-C05`) | Đã bỏ hằng số `5.0` ở `one_hop_energy_ledger_v386.py:29`, nhưng `train_one_hop_power_v365.py:24` vẫn giữ import chết `_frame_radio_energy_j_per_world`. |
| `X2-C03` | **HỒI QUY MỚI** (`Y1-C01`) | Khối `14-21` sửa `KeyError: 'counts'`, nhưng dòng `42` gây hồi quy đếm sai mẫu số `target_coverage` trên lượt chạy mới. |
| `X2-C04` | **ĐÓNG SẠCH PHẦN SCHEMA / BỊ ẢNH HƯỞNG HỒI QUY** (`Y1-C01`) | `episode_summary` (`53-57`) luôn xuất khóa `mean_target_coverage` (giá trị `None` khi `denom == 0`), nhưng giá trị bị sai khi có episode `targets == 0` đầu run do dòng `42`. |
| `X3-C01` | **CHƯA ĐÓNG SẠCH** (`Y1-C03`, `Y1-C08`) | `test_v387_x3_c01_ack_no_starve.py:11-12, 31` nhồi giả `PKT_DATA` vào `radio=2` (GCS); thực tế GCS không chứa `PKT_DATA`, `frozen` chưa kiểm tra. |
| `X3-C02` | **ĐÓNG SẠCH TRÊN WARP / CÒN LỆCH ORACLE** (`Y1-C07`) | Warp `phy_v67.py:195-239` chuẩn hóa cho cả 5 mode `0..4`; NumPy oracle (`77-118`) chưa chuẩn hóa. |
| `X4-C01` | **ĐÓNG SẠCH 100%** | `one_hop_energy_ledger_v386.py:73-85` triệt tiêu việc hoàn lại phần giải mã RX khi cạn pin cục bộ. |
| `X5-C07` | **CHƯA ĐÓNG SẠCH** (`Y1-C05`) | `one_hop_metrics_v387.py:6-17` loại UAV chết khỏi `mean_p_hello_w`/`mean_p_data_w`, nhưng `train_one_hop_power_v365.py:311` vẫn thiếu `* float(world.params.dt_s)` cho `active_uav_seconds`. |

### 2. 14 mục V387 gắn nhãn `PARTIAL_CPU_OR_RESEARCH_ALTERNATIVE`

| Mã V386 | Đánh giá Trọng tài V387 | Bằng chứng trên mã nguồn V387 |
|---|---|---|
| `X1-C07`, `X4-C10` | **Xác nhận trung thực** | `one_hop_energy_ledger_v386.py` đã sửa; `radio_energy_v383.py` (scale extra PA & Kahan `comp`) vẫn mở. |
| `X1-C08`, `X4-C07`, `X5-C02` | **Xác nhận trung thực (`RESEARCH_DESIGN`)** | Cờ opt-in `zhang_once_per_cell_v387` (`mission_v288.py:56, 84-88`) giữ mặc định Eq.(28); AoI `exp(-eta * age)` vẫn mở. |
| `X1-C09`, `X2-C07` | **Xác nhận trung thực** (`Y1-C05`) | `mean_p_*_w` đã sửa; `active_uav_seconds * dt_s` tại `train_one_hop_power_v365.py:311` vẫn chưa sửa. |
| `X2-C06`, `X5-C18` | **Trung thực nhưng còn lỗ hổng phụ** (`Y1-C05`) | Đã thêm `neighbor82_completed_gcs_v387`, nhưng `neighbor82_gcs_metrics` (`462`) vẫn đọc sau reset, schema `{}` khi chưa xong episode, và 1 episode `cohort_invalid` làm `None` toàn bộ run (`one_hop_metrics_v387.py:52-54`). |
| `X2-C15` | **Trung thực nhưng còn lỗi toán học quan trọng** (`Y1-C02`) | Đã mask all-dead, clamp `log_alpha` `[-10, 5]`, mask `next_alive`; nhưng `masac/learner.py:403` vẫn dùng `target_c.mean()` thay vì `/ count`. |
| `X3-C04` | **Trung thực nhưng vi phạm `<= 500 LOC`** (`Y1-C04`) | Work-conserving `peer_quota` hoạt động đúng (`inject_v67.py:488-503`), nhưng đẩy `inject_v67.py` lên `550 LOC > 500` và không thoát sớm vòng 400 ô. |
| `X5-C01` | **Trung thực (`RESEARCH_DESIGN`) nhưng có lỗi mới** (`Y1-C06`) | `gcs_information_gain_v387.py` chặn gossip/hover farming nhưng thiếu kiểm tra `failed`/`post_step_blocked`, hardcode `400` ô, thiếu AoI decay. |
| `X5-C03` | **Xác nhận trung thực** | `r2` chuyển về `components[e, 0] += r1 + r2` (`mission_v288.py:124`) là sạch và đúng bản chất. |
| `X5-C04` | **Xác nhận trung thực** (`Y1-C05`) | Neighbor82 đã sửa; nhánh legacy `train_joint_radio_v345.py` chưa port. |

---

## DANH SÁCH LỖI ĐƯỢC XÁC NHẬN (`CONSENSUS_ACCEPTED` & `ARBITER_CONFIRMED`)

### [Y1-C01] Hồi quy mới trong `one_hop_episode_metrics_v383.py:42`: mặc định `int(state['episodes']) - 1` làm sai mẫu số `mean_target_coverage` trên lượt chạy mới khi các episode đầu có `targets == 0`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** REGRESSION_V387
- **Mã V386 tương ứng:** X1-C06, X2-C03, X2-C04
- **Nguồn phát hiện:** Agent A (`Y1-A-01`) + Agent B (`Y1-B-01`)
- **Vị trí (File:Line trong V387):** `scripts/gpu/one_hop_episode_metrics_v383.py:35-42`
- **Bằng chứng mã nguồn V387:**
  ```python
  # scripts/gpu/one_hop_episode_metrics_v383.py:35-42
  state['episodes']+=1
  for key in ('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage'):
      if record[key] is not None:
          state['totals'][key]=state['totals'].get(key,0.0)+record[key]
          counts=state.setdefault('counts',{})
          counts[key]=counts.get(key,int(state['episodes'])-1)+1
  ```
- **Nguyên nhân gốc (Root Cause):** Khối migrate legacy checkpoint đã xử lý xong ở dòng 14–21, nhưng dòng 42 lại đổi giá trị mặc định của `counts.get(key, ...)` từ `0` thành `int(state['episodes']) - 1`. Trên lượt chạy mới (`counts = {}`), nếu $K \ge 1$ episode đầu có `targets == 0` (`target_coverage is None`), khóa `'target_coverage'` chưa có trong `counts`; đến episode thứ $K+1$ có `targets > 0`, `counts['target_coverage']` nhảy thẳng lên `(K + 1) - 1 + 1 = K + 1` thay vì `1`.
- **Tác động:** Tái diễn chính xác lỗi chia sai mẫu số `mean_target_coverage` (ví dụ 2 episode `targets=0` rồi 1 episode `targets=4, tp=4` ⇒ báo `0.333` thay vì `1.0`).

### [Y1-C02] `masac/learner.py:403` vẫn chia `targets_c` theo toàn batch (`target_c.mean()`) thay vì `/ count`, làm `alpha_continuous` tăng vọt khi UAV chết giữa tập
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V387:** INCOMPLETE_V387_FIX
- **Mã V386 tương ứng:** X2-C15
- **Nguồn phát hiện:** Agent A (`Y1-A-02`) + Agent B (`Y1-B-02`)
- **Vị trí (File:Line trong V387):** `uav_network/algorithms/masac/learner.py:397-416`
- **Bằng chứng mã nguồn V387:**
  ```python
  # uav_network/algorithms/masac/learner.py:397-406, 414-415
  entropies_c.append(-(logp.detach()*active).sum()/count)
  entropies_d.append(-((probs.detach()*log_probs.detach()).sum(-1)*active).sum()/count)
  ...
  target_c=(a.target_continuous_entropy / self.continuous_dim * controls * active
            if self.learn_power else a.target_continuous_entropy * active)
  targets_c.append(target_c.mean())
  if a.mask_aware_discrete_entropy_target:
      choices = valid_destinations(obs, self.destinations).sum(-1).float()
      target_d = (target_discrete_ratio * choices.log()*active).sum()/count
  ...
  if self.share_actor_parameters:
      step_losses = [torch.stack(actor_losses).mean()]
  ```
- **Nguyên nhân gốc (Root Cause):** V387 chuẩn hóa `entropies_c`, `entropies_d`, `target_d` theo `/ count` (`active.sum().clamp_min(1.0)`), nhưng bỏ sót dòng 403 (`target_c.mean()` chia cho toàn bộ batch `B` gồm cả mẫu `active == 0`). Đồng thời ở chế độ `share_actor_parameters=True` (dòng 415), `torch.stack(actor_losses).mean()` chia trung bình cả các agent đã chết (`loss = 0.0`).
- **Tác động:** Khi 25% mẫu còn sống (`target_continuous_entropy = -4.0`), `hc ≈ -4.0` nhưng `tc = -1.0`, tạo độ lệch `hc - tc = -3.0` đẩy `alpha_continuous` lên trần `exp(5) = 148.4`.

### [Y1-C03] `mac_storage_v383.py:78-101` vẫn vô tác dụng trên GCS thực tế (chỉ tìm `PKT_DATA`), bỏ sót DSDV (`route_mode == 2`) và cờ `frozen`
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** INCOMPLETE_V387_FIX
- **Mã V386 tương ứng:** X1-C05, X3-C01
- **Nguồn phát hiện:** Agent A (`Y1-A-03`)
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_storage_v383.py:78-101`; `tests/test_v387_x3_c01_ack_no_starve.py:11-12, 31`
- **Bằng chứng mã nguồn V387:**
  ```python
  # mac_storage_v383.py:78-79, 95-98
  if (cnt >= dims.q_cap and ptype == PKT_E2E_ACK
          and dims.neighbor82_v377 != 0):
      ...
      if (s.q_used[e, r, ph] != wp.uint8(0)
              and int(s.q_type[e, r, ph]) == PKT_DATA
              and ph != int(s.active_slot[e, r])
              and not (protects_head and p==0)):
  ```
- **Nguyên nhân gốc (Root Cause):** (1) Hàng đợi GCS thực tế chỉ chứa `PKT_E2E_ACK`/khung điều khiển, không bao giờ chứa `PKT_DATA`, nên nhánh `q_type == PKT_DATA` luôn thất bại trên GCS thật (test `test_v387_x3_c01_ack_no_starve.py:11-12` phải nhồi giả `PKT_DATA` vào `radio=2` để qua test); (2) Khóa `dims.neighbor82_v377 != 0` bỏ sót DSDV (`route_mode == 2`); (3) Không kiểm tra `s.frozen[e, r] != 0`.
- **Tác động:** Khi nhiều UAV gửi DATA tới GCS làm đầy hàng đợi ACK của GCS, `PKT_E2E_ACK` mới trên GCS vẫn bị drop, gây treo `pending_valid` 10 giây ở UAV nguồn.

### [Y1-C04] `inject_v67.py` vi phạm trần `<= 500 LOC` (`550 LOC`, +50 dòng) và quét thừa 400 ô không thoát sớm + giữ xoay vòng theo giây
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** INCOMPLETE_V387_FIX
- **Mã V386 tương ứng:** X3-C04
- **Nguồn phát hiện:** Agent A (`Y1-A-04`) + Agent B (`Y1-B-05`, `Y1-B-07`)
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:343, 492-503, 550`
- **Bằng chứng mã nguồn V387:**
  ```python
  # inject_v67.py:492-501 (file dài 550 LOC)
  own_eligible=int(0)
  for cid in range(dims.num_cells):
      g=int(s.ledger_gen[e,u,u,cid])
      if g<0 or g<=int(s.ack_origin_gen[e,u,dst,u*dims.num_cells+cid]):
          continue
      if _inflight_covers_v305(s,dims,e,u,dst,u,cid,g)!=0:
          continue
      own_eligible+=1
  if own_eligible<dims.k_entries-peer_quota:
      peer_quota=dims.k_entries-own_eligible
  ```
- **Nguyên nhân gốc (Root Cause):** Chèn trực tiếp 14 dòng vào `inject_v67.py` thay vì tách module, đẩy kích thước file lên `550 LOC > 500 LOC`. Vòng lặp `for cid in range(dims.num_cells)` không có `if own_eligible >= dims.k_entries - peer_quota: break` và dòng `343` vẫn giữ xoay vòng theo giây `int(s.now[e]) // 1000000`.
- **Tác động:** Vi phạm quy định kích thước module của dự án và tăng chi phí quét trong kernel nóng.

### [Y1-C05] `train_one_hop_power_v365.py`: thiếu `* dt_s` ở `active_uav_seconds`, còn import chết, `neighbor82_gcs_metrics` đọc sau reset, và `one_hop_metrics_v387.py` làm `None` toàn run khi 1 episode `cohort_invalid`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82 / LEGACY
- **Trạng thái V387:** INCOMPLETE_V387_FIX
- **Mã V386 tương ứng:** X5-C07, X2-C02, X2-C06, X5-C18, X5-C04
- **Nguồn phát hiện:** Agent A (`Y1-A-05`) + Agent B (`Y1-B-06`)
- **Vị trí (File:Line trong V387):** `scripts/gpu/train_one_hop_power_v365.py:24, 177, 311, 390, 462`; `scripts/gpu/one_hop_metrics_v387.py:52-54`
- **Bằng chứng mã nguồn V387:**
  ```python
  # train_one_hop_power_v365.py:24, 177, 311, 462
  from scripts.gpu.train_joint_radio_v345 import _frame_radio_energy_j_per_world,...
  ...
  'neighbor82_completed_gcs_v387':{}
  ...
  sum_fields['active_uav_seconds']+=int((battery_pre>0).sum())
  ...
  result['neighbor82_gcs_metrics']=read_neighbor82_gcs_metrics_v381(world.network) # sau auto_reset_gpu() ở dòng 390
  ```
  ```python
  # one_hop_metrics_v387.py:52-54
  r['mean_e2e_delay_ms']=r['delivered_delay_ms_total']/good if good and not r['invalid_episodes'] else None
  r['completed_pdr_percent']=100.*good/sent if sent and not r['invalid_episodes'] else None
  ```
- **Nguyên nhân gốc (Root Cause):** (1) Dòng 311 thiếu `* float(world.params.dt_s)` (và tính cả UAV `preflight_retire`); (2) Dòng 24 vẫn giữ import chết `_frame_radio_energy_j_per_world`; (3) Dòng 462 vẫn đọc `neighbor82_gcs_metrics` sau `auto_reset_gpu()` (dòng 390) và `neighbor82_completed_gcs_v387` trả `{}` rỗng nếu chưa có episode nào hoàn tất; (4) `one_hop_metrics_v387.py:52-54` xóa trắng `mean_e2e_delay_ms`/`completed_pdr_percent` toàn run chỉ vì 1 episode `invalid_episodes > 0`; (5) Nhánh legacy `train_joint_radio_v345.py` và `Vanilla` vẫn chưa được cập nhật.
- **Tác động:** Sai đơn vị `active_uav_seconds` khi `dt_s != 1.0`, mất số liệu `neighbor82_gcs_metrics` ở bước cuối và mất toàn bộ PDR/delay tích lũy khi có 1 episode invalid.

### [Y1-C06] Module mới `gcs_information_gain_v387.py:26-61` bỏ qua `failed`/`post_step_blocked`, hardcode `400` ô, thiếu AoI decay và thiếu trong `run_settings`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG (thiếu `failed`/`blocked`, hardcode `400`, thiếu `run_settings`) / RESEARCH_DESIGN (công thức DS không AoI decay trong opt-in V387)
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V387:** NEW_IN_V387
- **Mã V386 tương ứng:** X5-C01, X1-C08
- **Nguồn phát hiện:** Agent A (`Y1-A-06`) + Agent B (`Y1-B-03`)
- **Vị trí (File:Line trong V387):** `scripts/gpu/gcs_information_gain_v387.py:26-61`; `scripts/gpu/one_hop_world_v365.py:146-153`; `scripts/gpu/train_one_hop_power_v365.py:345-352, 466-486`
- **Bằng chứng mã nguồn V387:**
  ```python
  # scripts/gpu/gcs_information_gain_v387.py:26-30, 45-48, 56
  @wp.kernel
  def update_gcs_info_v387(s:NetworkBuffersV67,d:SimDimsV67,
           minimum:wp.array2d(dtype=wp.float32),
           delta:wp.array2d(dtype=wp.float32),
           logmf:float,logme:float,raw_count:int,zhang_max:int):
      ...
      delta[e,c]=wp.max(0.0,was-now)
      minimum[e,c]=now
  ...
      world._launch(update_gcs_info_v387,(world.envs,400),[...])
  ```
- **Nguyên nhân gốc (Root Cause):** `update_gcs_info_v387` không nhận `failed` và `post_step_blocked` như `mission_v288.py:60`, nên vẫn cập nhật `gcs_min_u_v387` và cộng `sum_fields['gcs_info_gain_v387']` (`train_one_hop_power_v365.py:350`) cho các world đã `failed`. Ngoài ra, `400` ô bị hardcode ở 4 chỗ và 2 cờ opt-in mới không được ghi vào `run_settings` (`466-486`).
- **Tác động:** Telemetry `gcs_information_bonus` bị thổi phồng trên world `failed`, không khớp với `reward_total`, và thiếu tái lập cấu hình trong manifest.

### [Y1-C07] NumPy oracle `compute_channel_gain_v67_np` chưa chuẩn hóa tọa độ như Warp, và `one_hop_energy_ledger_v386.py:49-51` có nhánh kiểm tra chết + đọc `tx_power_w` tĩnh
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE / ACTIVE_NEIGHBOR82
- **Trạng thái V387:** INCOMPLETE_V387_FIX
- **Mã V386 tương ứng:** X1-C01, X3-C02, X1-C02, X2-C01
- **Nguồn phát hiện:** Agent A (`Y1-A-07`) + Agent B (`Y1-B-04`, `Y1-B-07`)
- **Vị trí (File:Line trong V387):** `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:77-118`; `scripts/gpu/one_hop_energy_ledger_v386.py:23, 28, 44-51`
- **Bằng chứng mã nguồn V387:**
  ```python
  # phy_v67.py:77-84 (NumPy oracle)
  for j in range(i + 1, r_n):
      ...
      dx = float(p[e, j, 0]) - float(p[e, i, 0])
  ```
  ```python
  # one_hop_energy_ledger_v386.py:44-51
  if bool((tx_scale>1.+1e-3).any()) or bool(((tx_nom<1e-10)&(tx_funded>1e-4)).any()):
      raise RuntimeError('V386 radio TX ledger does not balance')
  ...
  unattributed=np.where(tx_nom<=1e-10,tx_funded,0.)
  if bool((unattributed>1e-4).any()):
      raise RuntimeError('V387 paid radio joules without accounted HELLO/DATA/ACK airtime')
  ```
- **Nguyên nhân gốc (Root Cause):** `compute_channel_gain_v67_np` không sắp xếp cặp đầu mút theo `(x, y, z)` như Warp (`195-200`), làm mất tính bất biến khi hoán vị chỉ số nút. Trong `one_hop_energy_ledger_v386.py`, dòng `49-51` hầu như không bao giờ chạy được vì dòng `44` đã chặn trước với `tx_nom < 1e-10`, và dòng `23, 28` đọc `world.params.tx_power_w` tĩnh thay vì `n['tx_power_current']`.
- **Tác động:** Lệch đối chứng NumPy vs Warp khi hoán vị UAV và dư thừa nhánh kiểm tra chết trong ledger năng lượng.

### [Y1-C08] Điểm mù trong `test_v383_owned_module_sizes.py` và bộ test mới `tests/test_v387_*.py` che lấp trực tiếp các lỗi `Y1-C01` .. `Y1-C07`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V387:** NEW_IN_V387
- **Mã V386 tương ứng:** X1-C10
- **Nguồn phát hiện:** Agent A (`Y1-A-08`) + Agent B (`Y1-B-05`, `Y1-B-01`..`Y1-B-04`)
- **Vị trí (File:Line trong V387):** `tests/test_v383_owned_module_sizes.py:5-8`; `tests/test_v387_x3_c01_ack_no_starve.py:11-31`; `tests/test_v387_x2_c03_checkpoint_counts.py:32-37`; `tests/test_v387_x2_c15_masac_inactive.py:8-50`; `tests/test_v387_x3_c02_phy_all_modes.py:8-21`; `tests/test_v387_x5_c01_information_credit.py:8-37`
- **Bằng chứng mã nguồn V387:** `test_v383_owned_module_sizes.py:5-8` vẫn chỉ kiểm tra 4 file V383, bỏ qua `inject_v67.py` (`550 LOC > 500`), `masac/learner.py` (`494 LOC`), `one_hop_energy_ledger_v386.py`, `gcs_information_gain_v387.py`, `one_hop_metrics_v387.py`. Đồng thời các test `test_v387_*.py` đều chỉ test happy-path hẹp (nhồi giả `PKT_DATA` vào GCS, không test `[targets=0, targets>0]`, không test batch MASAC hỗn hợp, không test vật cản hình trụ và world `failed`).
- **Nguyên nhân gốc (Root Cause):** Chưa cập nhật danh sách giám sát LOC và bộ test V387 thiếu ca biên đối nghịch thực tế.
- **Tác động:** Để lọt vi phạm 550 LOC và toàn bộ 7 lỗi kỹ thuật ở trên qua CI.

---

## DANH SÁCH BÁC BỎ (ARBITER_REJECTED / FALSE POSITIVES)

### [Y1-R01] Bác bỏ nhận định của Agent B (`Y1-B-06`) cho rằng `result['neighbor82_production_metrics']` bị xóa bởi `world.auto_reset_gpu()`
- **Trạng thái thẩm định:** ARBITER_REJECTED (Partial False Positive)
- **Nguồn phát hiện:** Agent B (`Y1-B-06`, dòng 269)
- **Bằng chứng bác bỏ trên mã nguồn V387:** Tại `train_one_hop_power_v365.py:462-463`, chỉ `read_neighbor82_gcs_metrics_v381(world.network)` (`metrics_v312.py`) đọc các bộ đếm bị xóa khi reset; ngược lại `read_neighbor82_production_metrics_v381(world.network)` (`metrics_v313.py`) đọc các mảng `prod_*` tích lũy không bị xóa bởi `auto_reset_gpu()`. (Phần `neighbor82_gcs_metrics` bị xóa sau reset là đúng và đã được ghi nhận vào `Y1-C05`).

### [Y1-R02] Bác bỏ số đếm LOC chênh +1 dòng trên 5 file trong báo cáo Agent B (`Y1-B-05`)
- **Trạng thái thẩm định:** ARBITER_REJECTED (Counting Error)
- **Nguồn phát hiện:** Agent B (`Y1-B-05`, dòng 210–234)
- **Bằng chứng bác bỏ trên mã nguồn V387:** Agent B ghi `train_one_hop_power_v365.py = 495`, `masac/learner.py = 495`, `one_hop_energy_ledger_v386.py = 88`, `gcs_information_gain_v387.py = 62`, `one_hop_metrics_v387.py = 56`. Kiểm đếm thực tế số dòng (`len(read_text().splitlines())`) trên mã nguồn V387 lần lượt là **`494`, `494`, `87`, `61`, `55`** (khớp chính xác với Agent A). Riêng vi phạm `inject_v67.py = 550 LOC > 500 LOC` là chính xác và đã được ghi nhận vào `Y1-C04` & `Y1-C08`.
