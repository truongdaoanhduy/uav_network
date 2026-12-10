# BÁO CÁO TRỌNG TÀI ĐỘC LẬP (3RD-AGENT ARBITER) — V385 DOMAIN W5
**Phạm vi:** Dempster–Shafer (DS) Evidence Theory, Age of Information (AoI), Reward Hacking & IDLE Exemption V385, Chuẩn hóa công suất `_normalize_prior_power_v385`, POMDP Privacy, CPU/GPU Parity, Metrics & Experiments  
**Mã nguồn V385 kiểm chứng (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v385/V385_FULL_SOURCE_ROOT_CAUSES_CPU_EVIDENCE_20261210/SOURCE`  
**Bài báo tham chiếu:** Zhang et al. (2024, IEEE T-IV) & Xue et al. (2026, *Electronics* 15:1875)  
**Báo cáo đầu vào:** `domainW5_agentA.md` (14 lỗi: `W5-A-01` – `W5-A-14`) & `domainW5_agentB.md` (17 lỗi: `W5-B-01` – `W5-B-17`)

---

## BẢNG TỔNG HỢP KẾT QUẢ TRỌNG TÀI

| Hạng mục | Số lượng | Ghi chú / Mã ánh xạ |
|---|---:|---|
| Tổng số lỗi từ Discovery Agent A | **14** | `W5-A-01` – `W5-A-14` (12 khớp đồng thuận, 2 đơn lẻ -> 2 xác nhận) |
| Tổng số lỗi từ Discovery Agent B | **17** | `W5-B-01` – `W5-B-17` (14 khớp vào 12 cụm đồng thuận, 3 đơn lẻ -> 3 xác nhận) |
| **`CONSENSUS_ACCEPTED`** (Cả A & B phát hiện, đã kiểm chứng V385) | **12** | `V385-W5-C01` – `V385-W5-C12` |
| **`ARBITER_CONFIRMED`** (Chỉ 1 Agent phát hiện, Arbiter xác minh đúng) | **5** | `V385-W5-C13` – `V385-W5-C17` (2 từ A, 3 từ B) |
| **`ARBITER_REJECTED (False Positive)`** | **0** | 0 lỗi bị bác bỏ toàn phần (xem Mục cuối để đối soát các bản vá đã đóng sạch) |
| **Tổng số lỗi duy nhất được xác nhận (Final Confirmed)** | **17** | `V385-W5-C01` – `V385-W5-C17` |

### Phân bố theo Mức độ (Severity)

| Mức độ | Số lượng | Danh sách ID |
|---|---:|---|
| **CRITICAL** | **3** | `V385-W5-C01`, `V385-W5-C02`, `V385-W5-C03` |
| **HIGH** | **12** | `V385-W5-C04` – `V385-W5-C08`, `V385-W5-C10` – `V385-W5-C12`, `V385-W5-C14` – `V385-W5-C17` |
| **MEDIUM** | **2** | `V385-W5-C09`, `V385-W5-C13` |
| **LOW** | **0** | *(Không có — lỗi `V382-V5-C21` đã được vá sạch trong V385)* |

### Phân bố theo Reachability

| Reachability | Số lượng | Danh sách ID |
|---|---:|---|
| **`ACTIVE_NEIGHBOR82`** | **12** | `C01`, `C02`, `C03`, `C04`, `C05`, `C06`, `C07`, `C08`, `C09`, `C13`, `C15`, `C16` |
| **`SHARED_CORE`** | **4** | `C10`, `C12`, `C14`, `C17` |
| **`LEGACY`** | **1** | `C11` |

### Phân bố theo Trạng thái V385 (`V385_Status`)

| Trạng thái V385 | Số lượng | Danh sách ID |
|---|---:|---|
| **`OPEN_UNFIXED_FROM_V382`** | **10** | `C01`, `C02`, `C03`, `C06`, `C07`, `C08`, `C10`, `C11`, `C12`, `C14` |
| **`NEW_REGRESSION`** | **4** | `C04`, `C05`, `C15`, `C16` |
| **`INCOMPLETE_V385_FIX`** | **3** | `C09`, `C13`, `C17` |
| **`BRAND_NEW_BUG`** | **0** | *(Không có)* |

> **Ghi chú đối soát các lỗi V382 đã vá sạch trong V385:** Qua kiểm chứng độc lập, **4 lỗi Domain V5 từ V382 đã được đóng hoàn toàn** và không còn tồn tại trong V385: `V382-V5-C05` (`failed` mask trên shaping tại `train_joint_radio_v345.py:87-89` và `train_one_hop_power_v365.py:361`), `V382-V5-C14` (`metrics_v312.py:61-71` trả `None` khi `offered == 0` hoặc `invalid`), `V382-V5-C16` (`pdr_v251.py:27, 33` kiểm tra `pdr_seq_v308 > 0`), và `V382-V5-C21` (`mission_v79_ds.py:32-40` thêm guard biên `certain_true`/`certain_false`). Các bản vá còn lại (`V382-V5-C06`, `C07`, `C15`, `C17`, `C18`, `C19` và `V382-V2-C15`) đều còn lỗ hổng tồn dư hoặc phát sinh hồi quy mới như chi tiết dưới đây.

---

## PHẦN 1: CÁC LỖI ĐỒNG THUẬN (`CONSENSUS_ACCEPTED` — 12 LỖI)

---

### [V385-W5-C01] Hover Count-Farming & 5× Peer Gossip-Farming vô hạn qua `gcs_max_gain_v364` và `peer_max_gain_v364` (trầm trọng hơn sau IDLE Exemption V385)

- **Mức độ:** CRITICAL
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W5-A-05`, `W5-B-01`, `W5-B-02`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V5-C01
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:181-203`
  - `scripts/gpu/train_joint_radio_v345.py:86`
  - `scripts/gpu/train_one_hop_power_v365.py:356-361`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:82` (`sensor_revisit_cooldown_steps: int = 0`)
- **Bằng chứng code & đối chiếu Paper/Toán học:**
  Trích từ `mac_delivery_v383.py:196-203`:
  ```python
  gain_pos = wp.max(0, int(np_v) - prev_pmax)
  gain_neg = wp.max(0, int(nn_v) - prev_nmax)
  gain_counts = gain_pos + gain_neg
  if gain_counts > 0:
      if rx == dims.gcs_id:
          wp.atomic_add(s.gcs_max_gain_v364, e, gain_counts)
      else:
          wp.atomic_add(s.peer_max_gain_v364, e, gain_counts)
  ```
  Và `train_joint_radio_v345.py:86`:
  ```python
  shaping = 2.*novel_entries + .2*peer_novel_entries - 10.*avoidable_energy - .02*tries
  ```
  Trong chế độ Neighbor82 (`static_raw_count=True`, `cooldown_steps=0`), mỗi tick UAV bay treo tiếp tục tăng tuyến tính `ledger_pos`/`ledger_neg` thêm `+1` cho mọi ô trong FoV ($R = 100\text{ m}$), trái ngược với hàm thưởng giảm bất định bị chặn $\Delta m(U) \to 0$ trong Zhang (2024) Eq. (27) và Xue (2026) Eq. (14).
- **Nguyên nhân gốc (Root Cause):** Thưởng phụ trợ tính tuyến tính trên mức tăng số đếm thô `gain_counts` không bão hòa cho cả GCS (`+2.0/count`) và 5 đồng đội (`+0.2/count × 5 = +1.0/count`), trong khi cơ chế miễn trừ IDLE mới của V385 giảm chi phí radio nền khi đứng yên từ `-2.0/tick/UAV` xuống gần `0`.
- **Tác động định lượng / phản ví dụ cụ thể:**
  - 1 UAV đứng yên gần GCS (phủ 11 ô trong FoV 100 m) sau 1000 bước kiếm: `+22,000` (GCS) + `+11,000` (5 peer gossip) `- 10` (avoidable TX) = **`+32,990.0`**, gấp **2.62×** trần thưởng toàn bộ nhiệm vụ chuẩn (**`+12,615.0`**: `+12,000` cho `r1`, `+150` cho `r2`, `+465` cho giao 15 mục tiêu về GCS).
  - Nếu 6 UAV cùng gossip lẫn nhau, tổng thưởng cày có thể đạt **`+66,000.0`** riêng từ peer gossip dù 0% giao hàng GCS.

---

### [V385-W5-C02] Phần thưởng `r2` (`OMEGA2_V288 = 10.0`) không chốt (unlatched) và bỏ qua ground-truth `truth[e, c]` trong `mission_v288.py`

- **Mức độ:** CRITICAL
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W5-A-06`, `W5-B-03`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V5-C02
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:78-81, 108-116`
- **Bằng chứng code & đối chiếu Paper/Toán học:**
  Trích trực tiếp từ `mission_v288.py:78-81, 108`:
  ```python
  currently_above=ds[0]>=threshold
  if currently_above and above[e,c]==wp.uint8(0):
      crossings[e,c]=wp.uint8(1)
  above[e,c]=wp.uint8(1) if currently_above else wp.uint8(0)
  ...
  r2=omega2*float(k)  # OMEGA2_V288 = 10.0
  ```
  Trái ngược với Zhang (2024) Eq. (28)–(30) và Xue (2026) Eq. (11)–(12) vốn yêu cầu chốt 1 lần (latch) trên mục tiêu thật và gỡ/reset ô sau khi xác nhận.
- **Nguyên nhân gốc (Root Cause):** Gán `above[e, c] = 0` mỗi khi $m(F)$ tụt dưới `threshold` (`0.95` trong production) và không kiểm tra `truth[e, c] != 0`.
- **Tác động định lượng / phản ví dụ cụ thể:**
  - Trên **1 ô duy nhất** (kể cả ô trống `truth == 0`) với $m_f = m_e = 0.80$, chuỗi 8 tick $(2,0)\to 0.9600\ (+10) \to (2,1)\to 0.8276\ (\text{unlatch}) \to (3,1)\to 0.9612\ (+10) \to (3,2)\to 0.8322\ (\text{unlatch}) \to (4,2)\to 0.9615\ (+10) \to (4,3)\to 0.8331\ (\text{unlatch}) \to (5,3)\to 0.9615\ (+10)$ thu về **`+40.0`** điểm (gấp 4× phần thưởng hợp lệ của 1 mục tiêu thật).

---

### [V385-W5-C03] Omniscient Global Fusion trong `mission_v288.py` bỏ qua hoàn toàn mạng 802.11b/Neighbor82, double-counting với `_reward_v79` và thiếu reset ô theo Xue Eq. (12)

- **Mức độ:** CRITICAL
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W5-A-07`, `W5-B-09`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V5-C03
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:64-77, 107-116`
  - `scripts/gpu/radio_listen_world_v345.py:72, 79`
- **Bằng chứng code & đối chiếu Paper/Toán học:**
  Trích trực tiếp từ `mission_v288.py:64-74, 112-116`:
  ```python
  for u in range(N_UAV):
      if net.ledger_gen[e,u,u,c] >= 0:
          plus=float(net.ledger_pos[e,u,u,c])
          minus=float(net.ledger_neg[e,u,u,c])
          ...
  reward[e]+=r1+r2
  components[e,0]+=r1
  components[e,1]+=r2
  ```
  Kernel đọc trực tiếp sổ cái tự thân `ledger_pos[e, u, u, c]` của cả 6 UAV mà không đi qua mạng 802.11b hay GCS, cộng đè `r2` vào `components[e, 1]` vốn đã chứa thưởng giao GCS của `_reward_v79`, và không gỡ mục tiêu đã xác nhận theo Xue (2026) Eq. (12).
- **Nguyên nhân gốc (Root Cause):** Giữ nguyên hàm thưởng tập trung toàn tri của Zhang (2024) trên nền môi trường mạng gián đoạn 802.11b/Neighbor82.
- **Tác động định lượng / phản ví dụ cụ thể:**
  - Ngay cả khi cả 6 UAV luôn im lặng (`chosen == 0`, **0 gói DATA** đến GCS), đội UAV vẫn nhận tối đa **`+12,000` (`r1`) + `+150` (`r2`) = `+12,150.0`**, lớn gấp **26.13×** tổng thưởng giao đủ 15 mục tiêu về GCS (`15 × 31 = +465.0`, chỉ chiếm 3.69% trần nhiệm vụ).

---

### [V385-W5-C04] Lỗi mới trong cơ chế miễn trừ IDLE V385 (`radio_idle_baseline_j`): chiết khấu TX 20–32%, bù chéo 250 ms TX miễn phí khi UAV retire giữa bước, bỏ sót `train_joint_radio_v345.py` và thiếu manifest

- **Mức độ:** HIGH
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W5-A-01`, `W5-B-04`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** NEW_REGRESSION
- **Prior_V382_ID:** NONE *(Hồi quy phát sinh từ bản vá V385 cho `V382-V2-C15`)*
- **Vị trí (File:Line trong V385):**
  - `scripts/gpu/train_one_hop_power_v365.py:354-361`
  - `scripts/gpu/train_joint_radio_v345.py:72-90, 189-190`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:19-45`
  - `scripts/gpu/effective_runtime_manifest_v378.py:55-91`
- **Bằng chứng code & đối chiếu Paper/Toán học:**
  Trong `radio_energy_v383.py:19-24, 39-44`:
  ```python
  if net.radio_alive[e,u]==wp.uint8(0) or battery[e,u]<=0.0:
      ...
      return
  ...
  listen_s=wp.max(0.0,dt_s-float(total_us)*1.e-6)
  decoded_s=wp.min(listen_s,wp.max(0.0,float(net.rx_decoded_airtime_us[e,u])*1.e-6))
  listen_j=idle_w*listen_s+(rx_w-idle_w)*decoded_s
  ```
  Nhưng `train_one_hop_power_v365.py:356-361` tính `idle_baseline` theo mặt nạ **trước bước (`active`)**, cộng gộp toàn world, và nhân với toàn bộ `dt_s` (không trừ `tx_s`):
  ```python
  idle_baseline=active.to(torch.float32).sum(-1)*float(idle_power_w*world.params.dt_s)
  sum_fields['radio_idle_baseline_exempt_j']+=float(idle_baseline.sum())
  ```
  Trong khi `train_joint_radio_v345.py:85` chỉ lấy `torch.clamp(radio_energy - idle, min=0.)`, còn dòng `189-190` gọi `_reward_from_novel_gcs_evidence_v362` mà **không truyền `radio_idle_baseline_j`**. `effective_runtime_manifest_v378.py:55-91` cũng không ghi các trọng số thưởng shaping và trạng thái miễn trừ IDLE.
- **Nguyên nhân gốc (Root Cause):** Trừ mức miễn trừ IDLE ở tầng world-sum bằng $P_{\text{idle}} \cdot dt$ thay vì tính riêng cho từng UAV đang chạy `debit_actual_radio_v383` trên đúng khoảng thời gian nghe `listen_s = dt_s - tx_s`.
- **Tác động định lượng / phản ví dụ cụ thể:**
  1. **Chiết khấu TX 20–32% (và chi phí biên âm khi `idle_w > P_TX_DC`):** Với `idle_w = 0.2 W`, `dt = 1.0 s`, `tx_s = 0.01 s`: tại $P_{\text{RF}} = 0.025\text{ W}$ ($P_{\text{DC}} = 0.625\text{ W}$), $E_{\text{avoidable}} = (0.625 - 0.200) \times 0.01 = 0.00425\text{ J}$ so với $E_{\text{tx}} = 0.00625\text{ J}$ (**chiết khấu 32.0%**); tại $P_{\text{RF}} = 0.100\text{ W}$ chiết khấu **20.0%**. Nếu `idle_w = 0.8 W > 0.625 W`, phát sóng làm giảm `radio_energy` xuống dưới `idle_baseline`.
  2. **Bù chéo 250 ms TX miễn phí khi UAV retire giữa bước:** 6 UAV sống đầu bước (`idle_baseline = 1.200 J`), UAV 0 retire trước `debit_actual_radio_v383` (`0.0 J`), 5 UAV còn lại mỗi chiếc phát `40 ms` ở 100 mW (`1.160 J` tổng) $\implies$ `clamp(1.160 - 1.200, 0) = 0.000 J` (**phạt `0.00` thay vì `-1.60`**; 1 UAV retire tặng `0.20 / 0.80 = 250 ms` airtime 100 mW miễn phí).
  3. **Log sai trên bước `failed` & bỏ sót V345:** `radio_idle_baseline_exempt_j` vẫn cộng trên bước `failed` dù `shaping` bị xóa về 0; runner `train_joint_radio_v345.py:189-190` vẫn chịu phạt chết sớm `-12.0/step`.

---

### [V385-W5-C05] Lỗi hồi quy trong `one_hop_episode_metrics_v383.py`: dùng `gcs_tp`/`gcs_fp_ever` thay vì trạng thái active, chia sai mẫu số khi `targets == 0`, và thiếu AoI/Coverage/Success

- **Mức độ:** HIGH
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W5-A-02`, `W5-B-06`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** NEW_REGRESSION
- **Prior_V382_ID:** V382-V5-C19
- **Vị trí (File:Line trong V385):**
  - `scripts/gpu/one_hop_episode_metrics_v383.py:8-39`
  - `scripts/gpu/train_one_hop_power_v365.py:394, 425`
- **Bằng chứng code & đối chiếu Paper/Toán học:**
  Trích trực tiếp từ `one_hop_episode_metrics_v383.py:13-26, 35-38`:
  ```python
  targets=int(b['truth'].numpy()[e].sum())
  tp=int(b['gcs_tp'].numpy()[e].sum())
  record=dict(..., gcs_true_positives=tp,
      gcs_false_positives=int(b['gcs_fp_ever'].numpy()[e].sum()),
      target_coverage=tp/targets if targets else None, ...)
  state['episodes']+=1
  for key in ('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage'):
      if record[key] is not None:
          state['totals'][key]=state['totals'].get(key,0.0)+record[key]
  ...
  **{'mean_'+key:(total/n if n else None) for key,total in state['totals'].items()}
  ```
- **Nguyên nhân gốc (Root Cause):** Bản vá V383 bổ sung chụp KPI trước `auto_reset_gpu()` nhưng (1) đọc bộ chốt vĩnh viễn `gcs_tp` / `gcs_fp_ever` thay vì trạng thái active tại cuối tập `gcs_tp_active` / `gcs_fp` như `episode_metrics_v87.py` và điều kiện `mission_success` của `_reward_v79`; (2) bỏ qua cộng `None` nhưng vẫn chia cho `n = state['episodes']`; (3) thiếu các KPI bắt buộc của bài báo (`mean_aoi_s`, `team_coverage_pct`, `gcs_delivered_coverage_pct`, `safety_failed`, `mission_success_rate`).
- **Tác động định lượng / phản ví dụ cụ thể:**
  - Nếu mục tiêu chạm `0.95` rồi rơi về `0.80` (`gcs_tp=1, gcs_tp_active=0`), kernel báo thất bại nhưng `one_hop_episode_metrics_v383.py` vẫn tính `tp = 1`.
  - Với 2 episode `ep1(targets=15, tp=15 -> 1.0)` và `ep2(targets=0 -> None)`: `mean_target_coverage = 1.0 / 2 = 0.50` thay vì `1.00` (**sai lệch -50%**).

---

### [V385-W5-C06] Production Neighbor82 vô hiệu hóa hoàn toàn Xue (2026) AoI-DS (`ds_aoi_eta=0.0`), `mission_v79.py:144` hardcode `aoi_ewma=True`, và count-aging sai lệch +80.8% đến +127.6% so với Xue Eq. (9)

- **Mức độ:** HIGH
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W5-A-08`, `W5-B-08`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V5-C04
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py:15-16`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:144`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:156-162`
  - `research/zhang_xue/src/zhang_xue/belief/dempster_shafer.py:69-91`
- **Bằng chứng code & đối chiếu Paper/Toán học:**
  Trích từ `mission_v79_parameters.py:15-16`:
  ```python
  if self.zhang_max_fusion_v364 and (not self.static_raw_count or self.ds_aoi_eta != 0.0):
      raise ValueError("V364 Zhang Eq16 MAX requires nondecaying raw cumulative DS sensor counts")
  ```
  Đồng thời `mission_v79.py:144` hardcode `aoi_ewma=True`, khiến `mac_delivery_v383.py:156-162` chạy nhánh `if dims.aoi_ewma != 0:` (chỉ ghi đè theo `gen > old_g`) ngay cả khi `static_raw_count=True`. Còn trên nhánh count-aging, mã nguồn chiết khấu số đếm $p' = p \cdot \psi \implies m'(F) = 1 - (1 - m_f)^{p\psi}$ thay vì chiết khấu khối tin Shafer $m'(F) = \psi \cdot m(F)$ theo **Xue (2026) Eq. (9)**.
- **Nguyên nhân gốc (Root Cause):** Chưa tích hợp phép chiết khấu độ tươi AoI của Xue Eq. (9) với phép gộp MAX; cờ `aoi_ewma=True` không đồng bộ với `not params.static_raw_count`.
- **Tác động định lượng / phản ví dụ cụ thể:**
  - Đường chạy chính `ACTIVE_NEIGHBOR82` không có suy giảm độ tươi AoI trong niềm tin DS (`ds_aoi_eta=0.0`, `continuous_aoi_penalty_w=0.0`, `ds_uncertainty_ceiling=1.0`).
  - Trên nhánh EWMA/count-aging: với $m_f = 0.80, \eta = 0.02$:
    - $N_+ = 1, \Delta t = 100\text{ s}$: Xue Eq. (9) cho `0.1083` vs Code EWMA `0.1957` (**+80.8%**).
    - $N_+ = 3, \Delta t = 50\text{ s}$: Xue Eq. (9) cho `0.3649` vs Code count-aging `0.8307` (**+127.6%**).

---

### [V385-W5-C07] Actor 88D/89D/90D chỉ quan sát duy nhất 1 ô DS cục bộ 50 m (`obs[14:16]`), mù hoàn toàn với phần còn lại của FoV và bằng chứng đồng đội

- **Mức độ:** HIGH
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W5-A-09`, `W5-B-12`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V5-C08
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py:33-41`
- **Bằng chứng code & đối chiếu Paper/Toán học:**
  Trích từ `zhang_local_ds_v280.py:33-41`:
  ```python
  cx = int(wp.clamp(wp.floor(pos[e, u, 0] / 50.0), 0.0, 19.0))
  cy = int(wp.clamp(wp.floor(pos[e, u, 1] / 50.0), 0.0, 19.0))
  cid = cy * 20 + cx
  mass = _fuse_uq88_v364(...)
  out[e, u, 0] = mass[0]  # F
  out[e, u, 1] = mass[2]  # U
  ```
  Trái ngược với bản đồ niềm tin không gian cục bộ trong Zhang (2024) Eq. (26).
- **Nguyên nhân gốc (Root Cause):** Rút gọn bản đồ niềm tin 400 ô xuống duy nhất 1 ô dưới bụng UAV trong khi Actor là mạng MLP không bộ nhớ (memoryless).
- **Tác động định lượng / phản ví dụ cụ thể:**
  - Chỉ cung cấp **`1 / 400 = 0.25%`** bản đồ (~**`1 / 11`** diện tích FoV bán kính 100 m). Hai trạng thái thế giới đối xứng (phía Đông đã quét sạch vs phía Tây đã quét sạch) sinh ra vector quan sát Actor giống hệt nhau từng bit.

---

### [V385-W5-C08] Bão hòa `obs[11]` tại 16.7% dung lượng Data-Mule, sai mẫu số `obs[12..13]` (`6/7`), và giữ lại 3 chiều legacy `mission_mask` (`[77:80]`) mâu thuẫn với `hop_mask_v365`

- **Mức độ:** HIGH
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W5-A-10`, `W5-B-11`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V5-C09
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py:208-252`
  - `scripts/gpu/compact_actor_obs_v370.py:16-35`
  - `scripts/gpu/one_hop_world_v365.py:33-60`
- **Bằng chứng code & đối chiếu Paper/Toán học:**
  Trích từ `mission_v79_reset_obs.py:216, 224, 238-252`:
  ```python
  obs[e, u, 11] = wp.min(1.0, float(dirty_cnt) / float(NUM_CELLS))  # dirty_cnt lên tới 6*400=2400 khi enable_data_mule!=0
  ...
  obs[e, u, 12] = float(wm_cnt) / float((N_UAV + 1) * N_UAV * NUM_CELLS)  # bỏ qua dst==u -> tối đa 6/7
  ...
  obs[e, u, 13] = float(rcount) / 7.0  # bỏ qua peer==u -> tối đa 6/7 = 0.857
  mask[e, u, 0] = wp.uint8(1)  # hằng số chết 1.0 tại chiều 77 của compact90
  ```
  Trong khi `mask[e, u, 2]` (dòng 248–252) cho phép đa chặng `hops <= dims.max_hops` và không kiểm tra `hello_rx_at_us`, mâu thuẫn với `hop_mask_v365` 1-hop ở 8 chiều cuối `[-8:]`.
- **Nguyên nhân gốc (Root Cause):** Mẫu số không được cập nhật cho chế độ `enable_data_mule=1` và điều kiện `peer != u`; phép nén `compact_peer_distance_v370` không loại bỏ 3 chiều legacy mask cũ.
- **Tác động định lượng / phản ví dụ cụ thể:**
  - `obs[11]` bão hòa cứng ở `1.0` ngay từ **`400 / 2400 = 16.7%`** tải bộ đệm Data-Mule (mất 83.3% miền phân giải).
  - Chiều `77` của Actor 88D/89D/90D luôn là hằng số `1.0` (phương sai `0.0`), còn `[78:80]` có thể báo `1` trong khi toàn bộ peer slots trong `hop_mask_v365` bằng `0`.

---

### [V385-W5-C09] Bản vá `_obstacle3_v385` chỉ áp dụng khi `neighbor82_v377=True`, giữ nguyên aliasing `(0,0,0)` ở nhánh DSDV/HELLO110 và vẫn rò rỉ tâm `(cx, cy)` không che khuất 3D

- **Mức độ:** MEDIUM
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W5-A-04`, `W5-B-13`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** INCOMPLETE_V385_FIX
- **Prior_V382_ID:** V382-V5-C07
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:24-77, 110-136, 157`
- **Bằng chứng code & đối chiếu Paper/Toán học:**
  Trích từ `zhang_obstacle3_v332.py:120-134, 157`:
  ```python
  if edge2<=radius2:
      dx=x-cx
      dy=y-cy
      ...
      output[e,u,3*k]=wp.sqrt(best_edge2)/map_size
      output[e,u,3*k+1]=best_x/map_size
      output[e,u,3*k+2]=best_y/map_size
  ...
  kernel = _obstacle3_v385 if getattr(p,'neighbor82_v377',False) else _obstacle3_v332
  ```
- **Nguyên nhân gốc (Root Cause):** V385 cô lập bản vá sentinel `(1,1,1)` và sắp xếp theo `edge2` cho riêng cờ `neighbor82_v377=True`, bỏ lại nhánh so sánh DSDV/HELLO110 với zero-padding `(0,0,0)` và sắp xếp theo khoảng cách tâm `d2`; đồng thời cả hai kernel đều xuất trực tiếp tâm tòa nhà `(cx, cy)` mà không kiểm tra che khuất 3D.
- **Tác động định lượng / phản ví dụ cụ thể:**
  - Gây bất công bằng thực nghiệm (apples-to-oranges) khi so sánh tránh vật cản giữa Neighbor82 (không aliasing) và baseline DSDV/HELLO110 (bị aliasing `(0,0,0)` khi UAV ở tâm tòa nhà).

---

### [V385-W5-C10] Module `ds_correlation_mitigation.py` hoàn toàn không được nối vào runtime GPU; `cooldown_steps = 0` gây bùng phát False Positive sau 2 bước

- **Mức độ:** HIGH
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W5-A-12`, `W5-B-14`)
- **Reachability:** SHARED_CORE
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V5-C10
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/belief/ds_correlation_mitigation.py:55-153`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:82`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:304-323`
- **Bằng chứng code & đối chiếu Paper/Toán học:**
  `DSCorrelationMitigator` không được import hay gọi trong bất kỳ kernel GPU hay môi trường mô phỏng nào (chỉ xuất hiện trong script hiệu chỉnh ngoại tuyến `v122_scientific_calibration_suite.py:21`). Trên GPU, `sensor_revisit_cooldown_steps = 0` mặc định, coi mọi quan sát liên tiếp 1 Hz trên cùng 1 ô là độc lập tuyệt đối.
- **Nguyên nhân gốc (Root Cause):** Chưa tích hợp cơ chế chống tương quan thời gian AR(1) / cooldown vào kernel cảm biến `_sense_visible_lane_v249`.
- **Tác động định lượng / phản ví dụ cụ thể:**
  - Với `mf = 0.80, confirm_th = 0.95`, chỉ 2 bước báo giả liên tiếp trên 1 ô trống đã cho $m_T = 1 - 0.2^2 = \mathbf{0.9600 \ge 0.95}$ (xác nhận giả), trong khi trọng số AR(1) với $\rho = 0.7$ giữ $m_T = \mathbf{0.8495 < 0.95}$.

---

### [V385-W5-C11] Phân kỳ CPU vs GPU (`observations.py`, `transition.py`, `delivery.py` vs Warp) và lỗ hổng POMDP oracle pin đồng đội `self.battery_j[p_id] > 0.0`

- **Mức độ:** HIGH
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W5-A-14`, `W5-B-15`)
- **Reachability:** LEGACY
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V5-C11, V382-V5-C20
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/environment/observations.py:18, 33, 129, 153`
  - `research/zhang_xue/src/zhang_xue/environment/transition.py:109-190`
  - `research/zhang_xue/src/zhang_xue/communication/delivery.py:125`
- **Bằng chứng code & đối chiếu Paper/Toán học:**
  Trích trực tiếp từ `observations.py:129, 153`:
  ```python
  (self.cfg.compact3_decentralized_peer_select or self.battery_j[p_id] > 0.0)
  ...
  if sent_at < 0 or now - sent_at >= ROUTE_TTL_US:  # thiếu guard now < sent_at như GPU
  ```
  Ngoài ra: (1) `observations.py:18, 33` và `delivery.py:125` ép `eta = 0.0` cho chế độ `zhang_max`; (2) thiếu kiểm tra cửa sổ E2E ACK trong action mask CPU so với `inject_v67.py:96-105`; (3) `transition.py:109-190` đảo thứ tự tính GCS TP/FP/AoI trước bước cảm biến và thiếu `apply_zhang_reward_v288` + `_zhang_penalty_v284`.
- **Nguyên nhân gốc (Root Cause):** Môi trường CPU legacy không được đồng bộ sau các thay đổi kiến trúc Warp GPU từ V284 đến V385.
- **Tác động định lượng / phản ví dụ cụ thể:**
  - Khi `compact3_decentralized_peer_select=False`, đặt `self.battery_j[peer] = 0.0` lập tức làm thay đổi `mask[u, 2]` của UAV `u` dù không có gói tin vô tuyến nào được gửi tới `u` (vi phạm Dec-POMDP).

---

### [V385-W5-C12] Cụm lỗi Metrics & Thực nghiệm chưa được vá trong V385 (`dual_fidelity_eval.py`, `source_workload_v330.py`, `hello_data_experiment_v338.py`, `episode_metrics_v87.py`, `v177_model_metrics.py`)

- **Mức độ:** HIGH
- **Trạng thái xác minh:** CONSENSUS_ACCEPTED (`W5-A-13`, `W5-B-16`, `W5-B-17`)
- **Reachability:** SHARED_CORE
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V5-C12
- **Vị trí (File:Line trong V385):**
  - `uav_network/experiments/dual_fidelity_eval.py:67-95`
  - `research/zhang_xue/src/zhang_xue/gpu/source_workload_v330.py:76-78, 104-127`
  - `scripts/gpu/hello_data_experiment_v338.py:130`
  - `scripts/gpu/episode_metrics_v87.py:213`
  - `scripts/gpu/v177_model_metrics.py:16, 30, 92, 98`
- **Bằng chứng code & đối chiếu Paper/Toán học:**
  Trích trực tiếp từ `dual_fidelity_eval.py:75-78, 90, 94`:
  ```python
  w_sum = sum(e.targets_delivered for e in valid_aoi_eps)
  p95_vals = [float(e.p95_aoi_s) * e.targets_delivered for e in valid_aoi_eps if e.p95_aoi_s is not None]
  p95_aoi = float(sum(p95_vals) / w_sum) if p95_vals else None
  ...
  "confirmation_precision_pct": _safe_ratio(tot_disc, total_reported, 100.0),
  ...
  "mission_success_rate_pct": 100.0 * sum(e.targets_delivered >= e.total_targets for e in eps) / n,
  ```
  Cộng thêm: `source_workload_v330.py:77, 104` (dùng `seed + source` gây trùng RNG và ghi đè `net.dims.data_header_us = 4328` không hoàn nguyên), `episode_metrics_v87.py:213` (hardcode `6` UAV), `v177_model_metrics.py:16, 30, 92, 98` (hardcode `full15_success` / `<= 15`).
- **Nguyên nhân gốc (Root Cause):** Các script tổng hợp KPI dùng mẫu số không khớp tập tử số, bỏ qua kiểm tra vi phạm an toàn, và giữ hằng số cứng `6` UAV / `15` mục tiêu.
- **Tác động định lượng / phản ví dụ cụ thể:**
  - Nếu 1/2 số episode có `p95_aoi_s = None`, `dual_fidelity_eval.py` báo cáo `p95_aoi_s` thấp hơn thực tế đúng **`-50%`** (`6.00 s` thay vì `12.00 s`).
  - Episode có `safety_violations = 5` vẫn đạt `mission_success_rate_pct = 100%`; chạy kịch bản `num_targets = 30` làm `v177_model_metrics.py` crash với `ValueError`.

---

## PHẦN 2: CÁC LỖI ĐƠN LẺ ĐƯỢC TRỌNG TÀI XÁC MINH (`ARBITER_CONFIRMED` — 5 LỖI)

---

### [V385-W5-C13] Lỗi tồn dư của `_normalize_prior_power_v385`: khởi tạo/reset `POWER_REF = 0.1 W` bị cắt ngọn khi `max_learned_power_w < 0.1 W` và giữ mặc định `0.5 W` ở các caller khác

- **Mức độ:** MEDIUM
- **Trạng thái xác minh:** ARBITER_CONFIRMED (Chỉ Agent A: `W5-A-03`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** INCOMPLETE_V385_FIX
- **Prior_V382_ID:** V382-V5-C06
- **Vị trí (File:Line trong V385):**
  - `scripts/gpu/train_one_hop_power_v365.py:71-72, 150-151, 401-402`
  - `scripts/gpu/train_joint_radio_v345.py:30-50`
  - `scripts/gpu/one_hop_world_v365.py:185-186`
  - `scripts/audit/compare_zhang_max_sum_v363.py:144`
- **Bằng chứng code & đối chiếu Paper/Toán học:**
  Arbiter xác minh trực tiếp trong `train_one_hop_power_v365.py:71, 150-151, 401-402`:
  ```python
  if ... not P_MIN<max_learned_power_w<=P_MAX:  # cho phép (0.025, 0.5], bao gồm 0.05 W
  ...
  prior_hello=torch.full((envs,6),POWER_REF)    # POWER_REF = 0.1 W
  ...
  prior_hello=torch.where(done[:,None],torch.full_like(h,POWER_REF),h).detach()
  ```
  Và trong `train_joint_radio_v345.py:40, 43`:
  ```python
  return torch.clamp(2.*(power-.025)/(max_power_w-.025)-1.,-1.,1.)
  def _obs95(world,last_hello,last_data,*,max_power_w:float=.5):
  ```
- **Nguyên nhân gốc (Root Cause):** Giá trị khởi tạo/reset `prior_hello`/`prior_data` vẫn chốt cứng ở `POWER_REF = 0.1 W` thay vì `min(POWER_REF, max_learned_power_w)`, và tham số mặc định `max_power_w = 0.5` khiến các caller không truyền tường minh âm thầm quay lại lỗi nén dải V382.
- **Tác động định lượng / phản ví dụ cụ thể:**
  - Với `max_learned_power_w = 0.05 W`, tại bước đầu mọi episode `t = 0`: `_normalize_prior_power_v385(0.1, 0.05) = clamp(+5.0, -1, 1) = +1.0` (bị cắt ngọn bão hòa ngay từ đầu tập).

---

### [V385-W5-C14] Thiếu chia chuẩn hóa UQ8.8 (`/ 256.0`) và suy giảm `exp(-eta * age)` trong `mission_v288.py` và `mac_delivery_v383.py` khi `static_raw_count == 0`

- **Mức độ:** HIGH
- **Trạng thái xác minh:** ARBITER_CONFIRMED (Chỉ Agent A: `W5-A-11`)
- **Reachability:** SHARED_CORE
- **V385_Status:** OPEN_UNFIXED_FROM_V382
- **Prior_V382_ID:** V382-V5-C13
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:64-74`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:196-203`
- **Bằng chứng code & đối chiếu Paper/Toán học:**
  Arbiter xác minh trực tiếp trong `mission_v288.py:65-74` và `mac_delivery_v383.py:196-203`: cả hai kernel đều ép kiểu trực tiếp `float(net.ledger_pos[...])` và `int(np_v) - prev_pmax` mà không kiểm tra `static_raw_count == 0` để chia cho `256.0` (định dạng UQ8.8) và không áp dụng `exp(-eta * age)`.
- **Nguyên nhân gốc (Root Cause):** Giả định ngầm bộ đếm `ledger_pos`/`ledger_neg` luôn lưu số nguyên đếm thô, bỏ qua định dạng fixed-point UQ8.8 của chế độ AoI động.
- **Tác động định lượng / phản ví dụ cụ thể:**
  - Khi `static_raw_count == 0`, 1 quan sát đơn lẻ (`ledger_pos = 256`) bị đọc thành `p = 256.0`, phóng đại thưởng `gcs_max_gain_v364` lên **`256×`** (`+512.0` thay vì `+2.0`) và ép $m_T \to 1.000000$ ($m_U \approx 1.16 \times 10^{-179}$) ngay từ lần quét đầu tiên.

---

### [V385-W5-C15] UAV chết bị ép `P_MIN = 0.025 W` nhưng vẫn tính vào `mean_p_hello_w`/`mean_p_data_w`, làm sập cổng kiểm định `compare_rf100_learner_v375.py`

- **Mức độ:** HIGH
- **Trạng thái xác minh:** ARBITER_CONFIRMED (Chỉ Agent B: `W5-B-05`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** NEW_REGRESSION
- **Prior_V382_ID:** V382-V5-C18 *(phần `propulsion_j` đã vá sạch, nhưng bản vá V383 ép `P_MIN` cho UAV chết làm phần trung bình công suất phá vỡ cổng kiểm định fixed-100mW)*
- **Vị trí (File:Line trong V385):**
  - `scripts/gpu/train_one_hop_power_v365.py:260-269, 455-456`
  - `scripts/gpu/compare_rf100_learner_v375.py:63-67`
- **Bằng chứng code & đối chiếu Paper/Toán học:**
  Arbiter xác minh trực tiếp trong `train_one_hop_power_v365.py:260-269, 455-456`:
  ```python
  active=obs[...,9].detach().cpu()>.5
  h=torch.where(active,h,torch.full_like(h,P_MIN))
  d=torch.where(active,d,torch.full_like(d,P_MIN))
  ...
  power_hello_sum+=float(h.sum())
  power_data_sum+=float(d.sum())
  ...
  'mean_p_hello_w':power_hello_sum/(envs*6*end_step),
  'mean_p_data_w':power_data_sum/(envs*6*end_step),
  ```
  Trong khi `compare_rf100_learner_v375.py:63-67` kiểm tra nghiêm ngặt:
  ```python
  if mode=='fixed_hello_learn_data' and abs(r['mean_p_hello_w']-CAP)>1e-6:
      raise RuntimeError('Fixed HELLO not 100mW')
  if mode=='fixed_both_learn_route' and (abs(r['mean_p_hello_w']-CAP)>1e-6
                                        or abs(r['mean_p_data_w']-CAP)>1e-6):
      raise RuntimeError('Fixed HELLO and DATA not both 100mW')
  ```
- **Nguyên nhân gốc (Root Cause):** V383 ép công suất UAV chết về `P_MIN = 0.025 W` nhưng không nhân mặt nạ `active` khi cộng `power_hello_sum`/`power_data_sum` và vẫn chia cho `envs * 6 * end_step` thay vì `active_uav_seconds`.
- **Tác động định lượng / phản ví dụ cụ thể:**
  - Trong 1 world 6 UAV chạy 100 bước ở chế độ `fixed_both_learn_route` (100 mW), chỉ cần 1 UAV hết pin ở bước 50: `mean_p_hello_w = (550*0.10 + 50*0.025) / 600 = 0.09375 W` (lệch `-6.25 mW > 1e-6`), lập tức gây `RuntimeError` trong `compare_rf100_learner_v375.py:65-67`.

---

### [V385-W5-C16] `metrics_v313.py` bỏ qua `v383_control_lost_total` qua reset khi kiểm tra tràn FIFO DSDV và bỏ sót 5 khóa DSDV trigger mới khi đổi tên cho Neighbor82

- **Mức độ:** HIGH
- **Trạng thái xác minh:** ARBITER_CONFIRMED (Chỉ Agent B: `W5-B-07`)
- **Reachability:** ACTIVE_NEIGHBOR82
- **V385_Status:** NEW_REGRESSION
- **Prior_V382_ID:** V382-V5-C15
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:33-35, 76-77, 120-124`
- **Bằng chứng code & đối chiếu Paper/Toán học:**
  Arbiter xác minh trực tiếp trong `metrics_v313.py:33-35, 76-77, 120-124`:
  ```python
  # Dòng 33-35: chỉ đổi tên các khóa bắt đầu bằng 'active_dsdv_'
  for key in list(result):
      if key.startswith('active_dsdv_'):
          result['legacy_storage_' + key[len('active_dsdv_'):]] = result.pop(key)
  ...
  # Dòng 76-77: chỉ kiểm tra control_lost của tập hiện tại, bỏ qua v383_control_lost_total
  if np.any(control_lost > 0) and net.routing_profile == 'dsdv':
      raise RuntimeError('Bounded Warp DSDV control FIFO dropped packet(s); source parity INVALID')
  ...
  # Dòng 120-124: 5 khóa mới V383 không bắt đầu bằng 'active_dsdv_' nên lọt nguyên vào Neighbor82
  'all_at_stop_control_enqueued': int((get('v383_control_enqueued_total')+get('dsdv_control_enqueued')).sum()),
  'all_at_stop_control_fifo_lost': int((get('v383_control_lost_total')+get('dsdv_control_lost')).sum()),
  'all_at_stop_trigger_generated': int((get('v383_trigger_generated_total')+get('dsdv_trigger_generated')).sum()),
  'all_at_stop_trigger_rx': int((get('v383_trigger_rx_total')+get('dsdv_trigger_rx')).sum()),
  'all_at_stop_trigger_rebroadcast': int((get('v383_trigger_rebroadcast_total')+get('dsdv_trigger_rebroadcast')).sum()),
  ```
- **Nguyên nhân gốc (Root Cause):** Bản vá V383 thêm 5 bộ tích lũy `v383_*_total` qua reset nhưng quên kiểm tra `v383_control_lost_total` tại dòng 76 và quên cập nhật bộ lọc đổi tên Neighbor82 tại dòng 33–35.
- **Tác động định lượng / phản ví dụ cụ thể:**
  - Sau khi reset 1 tập DSDV từng làm rơi 5 gói điều khiển (`v383_control_lost_total = [5]`, `dsdv_control_lost = [0]`), dòng 76 không phát hiện lỗi và báo cáo `all_at_stop_control_fifo_lost = 5` cùng `scientific_pdr_counter_valid = True`; còn báo cáo Neighbor82 tiếp tục rò rỉ 5 khóa `all_at_stop_trigger_*`/`control_*` của DSDV.

---

### [V385-W5-C17] Vá dở dang phạt va chạm trong `zhang_no_shield_v284.py`: `_extra_swept_penalty_v306` vẫn phạt bậc hai $O(k^2)$ (`extra_pair += 2`) và có thể phạt đúp cùng UAV

- **Mức độ:** HIGH
- **Trạng thái xác minh:** ARBITER_CONFIRMED (Chỉ Agent B: `W5-B-10`)
- **Reachability:** SHARED_CORE
- **V385_Status:** INCOMPLETE_V385_FIX
- **Prior_V382_ID:** V382-V5-C17
- **Vị trí (File:Line trong V385):**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:183-210`
- **Bằng chứng code & đối chiếu Paper/Toán học:**
  Arbiter xác minh trực tiếp trong `zhang_no_shield_v284.py`: mặc dù `_zhang_penalty_v284` (dòng 98–106) đã thêm `break` theo đúng chỉ báo nhị phân mỗi UAV của Zhang (2024) Eq. (31), nhưng kernel `_extra_swept_penalty_v306` ngay bên dưới (dòng 183–201) vẫn giữ nguyên vòng lặp cặp:
  ```python
  for j in range(i+1,6):
      ...
      if mdx*mdx+mdy*mdy < safe_distance*safe_distance:
          extra_pair += 2
  ```
  Đồng thời dòng 188–189 chỉ bỏ qua cặp `(i, j)` nếu *cặp đó* vi phạm ở cuối bước, mà không kiểm tra xem UAV `i` hoặc `j` đã bị phạt va chạm ở cuối bước với một UAV `m != j` khác hay chưa.
- **Nguyên nhân gốc (Root Cause):** Bản vá V383 chỉ sửa `_zhang_penalty_v284` mà bỏ sót `_extra_swept_penalty_v306` nằm trong cùng tệp.
- **Tác động định lượng / phản ví dụ cụ thể:**
  - Khi 6 UAV cắt ngang nhau giữa bước trong bán kính an toàn rồi tách ra ở cuối bước: có $\binom{6}{2} = 15$ cặp $\implies$ `extra_pair = 30` $\implies$ `dr = -30.0 * 30 = -900.0`, gấp **5.00×** mức phạt chuẩn Zhang (2024) Eq. (31) (`-180.0`).

---

## CÁC PHÁT HIỆN BỊ BÁC BỎ (ARBITER_REJECTED)

- **Tổng số phát hiện bị bác bỏ (`ARBITER_REJECTED (False Positive)`):** **0**  
  *(Toàn bộ 14 lỗi của Agent A và 17 lỗi của Agent B đều đã được Arbiter đối chiếu trực tiếp trên mã nguồn V385 và xác nhận là lỗi có thật; không có báo động giả.)*

### Lưu ý đối soát chéo giữa hai Agent (không làm sai lệch kết luận lỗi):
1. **Agent A đánh dấu nhầm 3 mục `FIX_REPRODUCED_CPU` là "đã sửa sạch"** trong bảng tổng hợp đầu báo cáo (`V382-V5-C15`, `V382-V5-C17`, `V382-V5-C18`) do chưa kiểm tra phần còn sót của bản vá V383 (`v383_control_lost_total` + 5 khóa `all_at_stop_*` trong `metrics_v313.py`, `_extra_swept_penalty_v306` trong `zhang_no_shield_v284.py`, và mẫu số `mean_p_hello_w`/`mean_p_data_w` trong `train_one_hop_power_v365.py`). Cả 3 điểm sót này đã được Agent B phát hiện và Arbiter xác minh độc lập thành `V385-W5-C15`, `V385-W5-C16`, `V385-W5-C17`.
2. **Agent B đánh dấu nhầm `V382-V5-C06` là đã đóng hoàn toàn** ở Mục 3, bỏ sót lỗi cắt ngọn `POWER_REF = 0.1 W` khi `max_learned_power_w < 0.1 W` và mặc định `0.5 W` ở các caller khác — đã được Agent A phát hiện và Arbiter xác minh thành `V385-W5-C13`.
