# Báo Cáo Kiểm Toán Độc Lập V385 — Domain W5 (Discovery Agent A)

**Phạm vi kiểm toán:** Dempster–Shafer (DS) Evidence Theory, Age of Information (AoI), Reward Shaping & V385 IDLE Exemption (`V2-C15`), Chuẩn hóa công suất `_normalize_prior_power_v385` (`V5-C06`), POMDP Privacy / Decentralization, CPU/GPU Parity, và Hệ thống Metrics & Thực nghiệm (đối chiếu Zhang et al. 2024 & Xue et al. 2026).  
**Mã nguồn kiểm toán (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v385/V385_FULL_SOURCE_ROOT_CAUSES_CPU_EVIDENCE_20261210/SOURCE`  
**Cơ sở đối chiếu:** `docs/v385_cpu_reverification/OPEN_ISSUES_V385_ROOT_CAUSE_AND_FIX_PROPOSALS.md`, `116_ISSUE_V385_INDEPENDENT_ADJUDICATION.csv`, cùng hai bài báo tham chiếu Zhang et al. (IEEE T-IV, 2024) và Xue et al. (*Electronics* 15(9):1875, 2026).

---

## Tóm Tắt Điều Hành

Kiểm toán độc lập toàn bộ nhánh mã nguồn V385 (bao gồm các module mới V383–V385 như `one_hop_episode_metrics_v383.py`, `radio_energy_v383.py`, `mac_delivery_v383.py`, `_normalize_prior_power_v385`, `_obstacle3_v385` và cơ chế miễn trừ IDLE `radio_idle_baseline_j`) xác nhận **14 lỗi còn tồn tại hoặc mới phát sinh (`W5-A-01` đến `W5-A-14`)**:

- **Theo mức độ nghiêm trọng (Severity):** **3 CRITICAL**, **9 HIGH**, **2 MEDIUM**.
- **Theo khả năng kích hoạt (Reachability):** **10 `ACTIVE_NEIGHBOR82`** (trực tiếp làm sai lệch huấn luyện/đánh giá Neighbor82), **3 `SHARED_CORE`**, **1 `LEGACY`**.
- **Phát hiện trọng yếu về bản vá V383–V385:**
  - **7/11 mục V385 gắn nhãn `FIX_REPRODUCED_CPU` thuộc Domain W5 đã được xác nhận sửa sạch** (`V5-C05`, `V5-C14`, `V5-C15`, `V5-C16`, `V5-C17`, `V5-C18`, `V5-C21`).
  - **4 bản vá mới của V383–V385 vẫn còn lỗ hổng hoặc sinh lỗi mới (`W5-A-01`..`W5-A-04`)**: cơ chế miễn trừ IDLE `V2-C15` tạo chiết khấu nhân tạo lên tới **32%** cho công suất phát TX và bỏ sót `train_joint_radio_v345.py`; `one_hop_episode_metrics_v383.py` (`V5-C19`) dùng `gcs_tp` đã chốt vĩnh viễn thay vì `gcs_tp_active` và chia sai mẫu số `mean_target_coverage` khi `targets == 0`; `_normalize_prior_power_v385` (`V5-C06`) bị bão hòa/cắt ngọn khi `max_learned_power_w < 0.1 W` và giữ mặc định `0.5 W` ở các caller khác; `_obstacle3_v385` (`V5-C07`) chỉ áp dụng khi `neighbor82_v377=True` và vẫn rò rỉ tọa độ tâm không che khuất 3D.
  - **Toàn bộ 3 lỗi CRITICAL cốt lõi (`V5-C01`, `V5-C02`, `V5-C03`) cùng các lỗi HIGH (`V5-C04`, `V5-C08`, `V5-C09`, `V5-C10`, `V5-C11`, `V5-C12`, `V5-C13`, `V5-C20`) vẫn chưa được vá trong V385** và tiếp tục phá hoại nghiêm trọng thí nghiệm Neighbor82.

---

## Bảng Đối Soát Các Mục `FIX_REPRODUCED_CPU` Thuộc Domain W5 Trong V385

| Mã V382 | Trạng thái V385 báo cáo | Kết quả kiểm toán độc lập Agent A | Tham chiếu lỗi tồn dư / mới |
| :--- | :--- | :--- | :--- |
| `V382-V5-C05` | `FIX_REPRODUCED_CPU` | **XÁC NHẬN ĐÃ SỬA SẠCH** — `failed` mask đưa `shaping` về `0` ở cả `train_one_hop_power_v365.py:361` và `train_joint_radio_v345.py:87-89, 190`. | — |
| `V382-V5-C06` | `FIX_REPRODUCED_CPU` | **SỬA MỘT PHẦN / CÒN LỖI** — Mặc định `0.5 W` còn sót ở `_obs95`/`hop_observation95_v365`/`compare_zhang_max_sum_v363.py`; khởi tạo/reset `POWER_REF=0.1` bị cắt ngọn nếu `max_learned_power_w < 0.1`. | `W5-A-03` |
| `V382-V5-C14` | `FIX_REPRODUCED_CPU` | **XÁC NHẬN ĐÃ SỬA SẠCH** — `metrics_v312.py:61-71` trả về `None` khi `offered == 0` hoặc `invalid[i] == True`. | — |
| `V382-V5-C15` | `FIX_REPRODUCED_CPU` | **XÁC NHẬN ĐÃ SỬA SẠCH** — `metrics_v313.py:76` chỉ raise khi `net.routing_profile == 'dsdv'`, không còn làm crash Neighbor82. | — |
| `V382-V5-C16` | `FIX_REPRODUCED_CPU` | **XÁC NHẬN ĐÃ SỬA SẠCH** — `pdr_v251.py:27, 33` kiểm tra `s.pdr_seq_v308[e, src, slot] > 0`, không còn gắn cờ `pdr_invalid` khi ghi đè slot đã giao (`seq < 0`). | — |
| `V382-V5-C17` | `FIX_REPRODUCED_CPU` | **XÁC NHẬN ĐÃ SỬA SẠCH** — `zhang_no_shield_v284.py:106` bổ sung `break` đúng chuẩn chỉ thị nhị phân trên mỗi UAV (Zhang Eq. 31), loại bỏ phạt $O(k^2)$. | — |
| `V382-V5-C18` | `FIX_REPRODUCED_CPU` | **XÁC NHẬN ĐÃ SỬA SẠCH** — `train_one_hop_power_v365.py:304-305` trừ `step_retired_writeoff_j` khỏi `drain`, loại bỏ năng lượng bay âm giả. | — |
| `V382-V5-C19` | `FIX_REPRODUCED_CPU` | **SỬA MỘT PHẦN / PHÁT SINH LỖI MỚI** — Đã gọi `capture_completed_episodes` trước `auto_reset_gpu()`, nhưng dùng sai `gcs_tp` thay vì `gcs_tp_active` và sai mẫu số `mean_target_coverage`. | `W5-A-02` |
| `V382-V5-C21` | `FIX_REPRODUCED_CPU` | **XÁC NHẬN ĐÃ SỬA SẠCH** — `mission_v79_ds.py:32-40` kiểm tra `certain_true`/`certain_false` trước phép nhân `0 * (-inf)`. | — |
| `V382-V2-C15` | `PARTIAL_OR_CONTESTED` | **PHÁT SINH LỖI CHIẾT KHẤU TX & BỎ SÓT RUNNER** — Trừ `idle_w * dt` tạo chiết khấu TX 20–32%, bỏ sót `train_joint_radio_v345.py`, thiếu ghi trọng số thưởng vào manifest. | `W5-A-01` |
| `V382-V5-C07` | `PARTIAL_OR_CONTESTED` | **SỬA MỘT PHẦN** — `_obstacle3_v385` đổi sentinel `(1,1,1)` chỉ khi `neighbor82_v377=True`; vẫn rò rỉ tâm `(cx, cy)` không che khuất 3D và giữ `(0,0,0)` ở nhánh `HELLO110` (`V376`). | `W5-A-04` |

---

## Chi Tiết Các Lỗi Phát Hiện (`W5-A-01` .. `W5-A-14`)

---

### [W5-A-01] Cơ chế miễn trừ IDLE trong V385 (`radio_idle_baseline_j`) gây chiết khấu nhân tạo lên tới 32% cho năng lượng TX, bỏ sót `train_joint_radio_v345.py` và thiếu ghi trọng số thưởng vào manifest

- **Severity:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `PARTIAL_OR_CONTESTED (V382-V2-C15 — V385 patch introduces TX-discount bug & leaves V345 unpatched)`
- **File:Line:**
  - `scripts/gpu/train_one_hop_power_v365.py:354-361`
  - `scripts/gpu/train_joint_radio_v345.py:72-90, 189-190`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:32-45`
  - `scripts/gpu/effective_runtime_manifest_v378.py:55-91`
- **Evidence:**
  Trong `radio_energy_v383.py:39-44`:
  ```python
  listen_s=wp.max(0.0,dt_s-float(total_us)*1.e-6)
  decoded_s=wp.min(listen_s,wp.max(0.0,float(net.rx_decoded_airtime_us[e,u])*1.e-6))
  listen_j=idle_w*listen_s+(rx_w-idle_w)*decoded_s
  ```
  Trong khi đó, `train_one_hop_power_v365.py:356` tính mức miễn trừ theo toàn bộ bước `dt_s` (không trừ `tx_s`):
  ```python
  idle_baseline=active.to(torch.float32).sum(-1)*float(idle_power_w*world.params.dt_s)
  ```
  Và `train_joint_radio_v345.py:85, 189-190`:
  ```python
  avoidable_energy=torch.clamp(radio_energy-idle,min=0.)
  ...
  reward=_reward_from_novel_gcs_evidence_v362(mission,novel,peer,radio_energy,tries,
        failed=wp.to_torch(world.buffers['failed']))
  ```
- **Root Cause:**
  1. **Sai lệch đại số giữa `listen_j` và `idle_baseline` (TX Discount):** Năng lượng vô tuyến thực tế của 1 UAV đang hoạt động là:
     $$E_{\text{radio}} = P_{\text{DC}}(P_{\text{RF}}) t_{\text{tx}} + P_{\text{idle}}(dt - t_{\text{tx}}) + (P_{\text{rx}} - P_{\text{idle}}) t_{\text{rx}}$$
     Khi trừ đi `idle_baseline` $= P_{\text{idle}} \cdot dt$, phần bị phạt thực tế trở thành:
     $$E_{\text{avoidable}} = \bigl(P_{\text{DC}}(P_{\text{RF}}) - P_{\text{idle}}\bigr) t_{\text{tx}} + (P_{\text{rx}} - P_{\text{idle}}) t_{\text{rx}}$$
     Tức là mỗi giây phát sóng TX được **giảm giá nhân tạo** đúng bằng $P_{\text{idle}} \cdot t_{\text{tx}}$, làm méo tỷ lệ phạt giữa công suất phát thấp và cao.
  2. **Bù trừ chéo giữa các UAV trong cùng world (`sum(-1)` trước khi `clamp`):** Nếu 1 UAV có `battery_pre > 0` (`active == True`) nhưng `radio_alive == 0` hoặc chết pin giữa bước trước khi tính `listen_j`, lượng `idle_baseline` thừa (`0.2 J`) sẽ triệt tiêu trực tiếp năng lượng TX/RX của các UAV khác trong cùng `world`.
  3. **Bỏ sót `train_joint_radio_v345.py`:** Dòng 189–190 vẫn gọi `_reward_from_novel_gcs_evidence_v362` với `radio_idle_baseline_j=None`, giữ nguyên mức phạt chết sớm `-10.0 * 6 * 0.2 = -12.0/step`.
  4. **Thiếu manifest trọng số thưởng:** `effective_runtime_manifest_v378.py:55-91` không ghi lại bộ trọng số thưởng phụ (`+2.0`, `+0.2`, `-10.0`, `-0.02`, cờ miễn trừ IDLE).
- **Impact:** Chính sách học công suất phát RF (`learned_both`, `fixed_hello_learn_data`) bị lệch gradient chi phí năng lượng TX tới 32% ở mức công suất nhỏ; các thử nghiệm V345 vẫn duy trì động cơ chết sớm; kết quả thực nghiệm không tự mô tả đủ hàm thưởng trong manifest.
- **Repro/Proof:**
  Với `idle_w = 0.2 W`, `rx_w = 0.25 W`, `dt = 1.0 s`, `tx_s = 0.01 s`, `decoded_s = 0`:
  - Tại $P_{\text{RF}} = 0.025\text{ W}$ ($P_{\text{DC}} = 0.5 + 0.025/0.2 = 0.625\text{ W}$): $E_{\text{tx}} = 0.00625\text{ J}$, $E_{\text{listen}} = 0.198\text{ J}$, $E_{\text{total}} = 0.20425\text{ J}$. Sau khi trừ `idle_base = 0.200 J` $\implies E_{\text{avoidable}} = 0.00425\text{ J}$ (**chiết khấu 32.0%** so với $E_{\text{tx}}$ thực!).
  - Tại $P_{\text{RF}} = 0.100\text{ W}$ ($P_{\text{DC}} = 1.000\text{ W}$): $E_{\text{tx}} = 0.010\text{ J} \implies E_{\text{avoidable}} = 0.008\text{ J}$ (**chiết khấu 20.0%**).

---

### [W5-A-02] Lỗi mới trong `one_hop_episode_metrics_v383.py`: dùng `gcs_tp` chốt vĩnh viễn thay vì `gcs_tp_active` và chia sai mẫu số `mean_target_coverage`

- **Severity:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `NEW_V383_V385_BUG (Regression inside V382-V5-C19 fix)`
- **File:Line:**
  - `scripts/gpu/one_hop_episode_metrics_v383.py:8-39`
  - `scripts/gpu/train_one_hop_power_v365.py:394, 425`
  - Đối chiếu: `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:470-491, 501`
- **Evidence:**
  ```python
  # scripts/gpu/one_hop_episode_metrics_v383.py:13-26, 36-38
  tp = int(b['gcs_tp'].numpy()[e].sum())
  ...
  record = {
      ...
      'target_coverage': (tp / targets) if targets > 0 else None,
  }
  ...
  if record['target_coverage'] is not None:
      state['totals']['target_coverage'] += record['target_coverage']
  ...
  'mean_target_coverage': (totals['target_coverage'] / n) if n else None,
  ```
- **Root Cause:**
  1. **Dùng `gcs_tp` (ever-confirmed) thay vì `gcs_tp_active` (currently confirmed):** Trong `_reward_v79` (`mission_v79_kernels.py:470-491, 501`), tiêu chí thành công nhiệm vụ (`mission_success = confirmed >= num_targets`) đếm trên `tp_active`, vì một mục tiêu có thể mất xác nhận (`tp_active[e, cid] = 0`, tăng `tp_drops`) khi bằng chứng suy giảm hoặc nhận bằng chứng âm mâu thuẫn. `one_hop_episode_metrics_v383.py:14` đọc `gcs_tp` (bộ chốt đơn điệu tăng, không bao giờ giảm) làm phồng `mean_target_coverage` và mâu thuẫn với `episode_metrics_v87.py` lẫn điều kiện kết thúc episode.
  2. **Sai mẫu số khi có episode `targets == 0`:** Dòng 25–26 bỏ qua không cộng vào `totals['target_coverage']` khi `target_coverage is None`, nhưng `state['episodes']` (`n`) vẫn tăng `+1`. Dòng 37 chia `totals['target_coverage'] / n` thay vì chia cho số episode có `targets > 0`.
  3. **Thiếu tách bạch chỉ số nhiệm vụ và chỉ số an toàn:** Không ghi nhận `gcs_fp`, `safety_failed`, `terminal_reason`, hay tách `mission_return` khỏi `shaped_return`.
- **Impact:** Chỉ số `completed_episode_metrics.mean_target_coverage` được xuất ra trong kết quả Neighbor82 không nhất quán với điều kiện `mission_success` của kernel vật lý và bị suy giảm giả khi xuất hiện episode `targets == 0`.
- **Repro/Proof:**
  - Nếu 1 mục tiêu đạt `m_T >= 0.95` ở bước 50 (`gcs_tp=1, gcs_tp_active=1`) rồi bị rớt xuống `m_T = 0.80` ở bước 100 (`gcs_tp=1, gcs_tp_active=0, tp_drops=1`), kernel báo `mission_success=False` (`confirmed=0`), nhưng `one_hop_episode_metrics_v383.py` vẫn tính mục tiêu đó vào `tp`.
  - Với 2 episode: `ep1(targets=15, tp=15 -> 1.0)` và `ep2(targets=0 -> None)`: `totals['target_coverage'] = 1.0`, `n = 2` $\implies$ báo cáo `mean_target_coverage = 0.50` thay vì `1.00`.

---

### [W5-A-03] Lỗi tồn dư của `_normalize_prior_power_v385` (`V5-C06`): cắt ngọn khi `max_learned_power_w < 0.1 W` và mặc định `0.5 W` còn sót ở các điểm gọi khác

- **Severity:** `MEDIUM`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `PARTIAL_FIX_RESIDUAL (V382-V5-C06)`
- **File:Line:**
  - `scripts/gpu/train_one_hop_power_v365.py:71-72, 150-151, 203, 401-402`
  - `scripts/gpu/train_joint_radio_v345.py:30-50, 132, 156`
  - `scripts/gpu/one_hop_world_v365.py:185-186`
  - `scripts/audit/compare_zhang_max_sum_v363.py:144`
- **Evidence:**
  ```python
  # scripts/gpu/train_one_hop_power_v365.py:71, 150-151, 401-402
  if ... not P_MIN<max_learned_power_w<=P_MAX:  # cho phép (0.025, 0.5], ví dụ 0.05 W
  prior_hello=torch.full((envs,6),POWER_REF)    # POWER_REF = 0.1 W
  ...
  prior_hello=torch.where(done[:,None],torch.full_like(h,POWER_REF),h).detach()
  ```
  ```python
  # scripts/gpu/one_hop_world_v365.py:185-186
  def hop_observation95_v365(world,prior_hello,prior_data,*,max_power_w:float=.5):
      obs=_obs95(world,prior_hello,prior_data,max_power_w=max_power_w).clone()
  ```
- **Root Cause:**
  1. Khi cấu hình `max_learned_power_w` nằm trong `(0.025, 0.1)` (hợp lệ theo dòng 71, ví dụ `0.05 W`), `prior_hello` và `prior_data` vẫn bị khởi tạo và reset sau `done` về `POWER_REF = 0.1 W > max_learned_power_w`. Hàm `_normalize_prior_power_v385` (`train_joint_radio_v345.py:40`) tính `2*(0.1 - 0.025)/(0.05 - 0.025) - 1 = +5.0` rồi `clamp` về `+1.0`, đánh lừa Actor ở bước đầu mọi episode.
  2. Chữ ký mặc định `max_power_w: float = 0.5` trong `_obs95` và `hop_observation95_v365` khiến mọi điểm gọi ngoài `train_one_hop_power_v365.py` (như `compare_zhang_max_sum_v363.py:144` và các script đánh giá) âm thầm quay lại lỗi nén biên độ 15.8% của V382 nếu quên truyền `max_power_w`.
- **Impact:** Sai lệch trạng thái quan sát công suất trước đó ở bước đầu mỗi episode khi `max_learned_power_w < 0.1 W` và nguy cơ âm thầm sai chuẩn hóa trong các script eval/ablation.
- **Repro/Proof:** Với `max_learned_power_w = 0.05`, ở `t = 0`: `prior_hello = 0.1` $\implies$ `_normalize_prior_power_v385(0.1, 0.05) = clamp(5.0, -1, 1) = 1.0`, giống hệt trạng thái vừa phát ở `0.05 W` dù thực tế chưa phát và giá trị khởi tạo là `0.1 W`.

---

### [W5-A-04] `_obstacle3_v385` (`V5-C07`) chỉ sửa sentinel `(1,1,1)` cho nhánh `neighbor82_v377=True`, vẫn giữ rò rỉ tâm `(cx, cy)` không che khuất 3D và giữ aliasing `(0,0,0)` ở nhánh `V376` (`HELLO110`)

- **Severity:** `MEDIUM`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `PARTIAL_OR_CONTESTED (V382-V5-C07)`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:37-40, 81-136, 157`
- **Evidence:**
  ```python
  # zhang_obstacle3_v332.py:120-134, 157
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
- **Root Cause:** V385 chỉ chuyển sang `_obstacle3_v385` (đổi padding trống từ `(0,0,0)` thành `(1,1,1)` và sắp xếp theo `edge2`) khi `neighbor82_v377 == True`. Hai vấn đề còn tồn tại: (1) Mọi tòa nhà chạm vòng tròn `fov_radius_m` đều trả về tọa độ tâm chính xác `(cx, cy)` xuyên qua các tòa nhà che khuất phía trước (không kiểm tra 3D LoS như cảm biến mục tiêu trong `_sense_visible_lane_v249`); (2) Các chạy thử nghiệm so sánh `V376_LOCAL_RADIO_MODE_100MW_V1` (`hello_frame_bytes=110`, `neighbor82_v377=False`) vẫn chạy `_obstacle3_v332` với padding `(0.0, 0.0, 0.0)` trùng khít với tâm tòa nhà khi va chạm (`edge2=0, dx=0, dy=0`).
- **Impact:** So sánh đối chứng giữa `Neighbor82` (`_obstacle3_v385`, sentinel `(1,1,1)`) và `HELLO110` (`_obstacle3_v332`, sentinel `(0,0,0)`) bị nhiễu hệ thống do khác biệt biểu diễn chướng ngại vật; đồng thời mô hình cảm biến tòa nhà không nhất quán với che khuất 3D của cảm biến DS.
- **Repro/Proof:** Khi UAV ở `(cx, cy)` của 1 tòa nhà trong nhánh `HELLO110`, slot 0 là `(0.0, 0.0, 0.0)` — bất khả phân biệt với slot trống `1..9` cũng bằng `(0.0, 0.0, 0.0)`.

---

### [W5-A-05] Hover-Farming & 5× Peer Gossip-Farming qua `gcs_max_gain_v364` (`+2.0/count`) và `peer_max_gain_v364` (`+0.2/count`) tuyến tính không giới hạn

- **Severity:** `CRITICAL`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `PARTIAL_OR_CONTESTED (V382-V5-C01 — Chưa vá trong V385)`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:181-206`
  - `scripts/gpu/train_joint_radio_v345.py:86`
  - `scripts/gpu/train_one_hop_power_v365.py:358-361`
- **Evidence:**
  ```python
  # mac_delivery_v383.py:196-206
  gain_pos = wp.max(0, int(np_v) - prev_pmax)
  gain_neg = wp.max(0, int(nn_v) - prev_nmax)
  gain_counts = gain_pos + gain_neg
  if gain_counts > 0:
      if rx == dims.gcs_id:
          wp.atomic_add(s.gcs_max_gain_v364, e, gain_counts)
      else:
          wp.atomic_add(s.peer_max_gain_v364, e, gain_counts)
  ```
  ```python
  # train_joint_radio_v345.py:86
  shaping = 2.*novel_entries + .2*peer_novel_entries - 10.*avoidable_energy - .02*tries
  ```
- **Root Cause:** Trong Neighbor82, `static_raw_count=True` và `cooldown_steps=0`. Mỗi bước UAV bay lơ lửng trên cùng một ô lưới sẽ cộng `+1` vào `ledger_pos` hoặc `ledger_neg` (không suy giảm, không bão hòa). Khi gửi về GCS hoặc phát tán sang cả 5 UAV đồng đội, mỗi đơn vị tăng của `max(N+)` hoặc `max(N-)` đều nhận thưởng tuyến tính `+2.0` (tại GCS) và `+0.2` (tại mỗi trong 5 peer = `+1.0`/bước), hoàn toàn tách rời với mức giảm bất định DS thực tế $\Delta m(U) \to 0$ (Zhang Eq. 27 / Xue Eq. 14).
- **Impact:** Phá hủy hoàn toàn động lực khám phá bản đồ trong Neighbor82: chính sách tối ưu theo hàm thưởng là đứng yên lơ lửng tại 1 ô gần GCS và liên tục gửi bản tin đếm số lượng quan sát lặp lại (và gossip tới 5 đồng đội) để cày điểm vô hạn thay vì tìm 15 mục tiêu.
- **Repro/Proof:**
  1 UAV đứng yên trên **1 ô duy nhất** trong $T = 100$ bước (`cooldown_steps = 0`):
  - Thưởng `gcs_max_gain_v364`: $100 \times 2.0 = \mathbf{+200.0}$.
  - Thưởng `peer_max_gain_v364` (gossip tới 5 peer): $5 \times 100 \times 0.2 = \mathbf{+100.0}$.
  - Tổng thưởng cày từ **1 ô**: **+300.0** — gấp **10 lần** mức thưởng nhận thức tối đa lý thuyết cho 1 ô ($\omega_1 \cdot \Delta m(U)_{\max} = 30.0 \times 1.0 = 30.0$), trong khi $\Delta m(U)$ sau bước thứ 4 đã giảm xuống $< 0.001$.

---

### [W5-A-06] Phần thưởng `r2` (`OMEGA2_V288 = 10.0`) không chốt (unlatched) và bỏ qua ground-truth `truth[e, c]`, cho phép farm vô hạn và thưởng trực tiếp False Positive

- **Severity:** `CRITICAL`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `PARTIAL_OR_CONTESTED (V382-V5-C02 — Chưa vá trong V385)`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:18, 78-81, 108-116`
- **Evidence:**
  ```python
  # mission_v288.py:78-81, 108
  currently_above=ds[0]>=threshold
  if currently_above and above[e,c]==wp.uint8(0):
      crossings[e,c]=wp.uint8(1)
  above[e,c]=wp.uint8(1) if currently_above else wp.uint8(0)
  ...
  r2=omega2*float(k)  # OMEGA2_V288 = 10.0
  ```
- **Root Cause:** Biến `above[e, c]` bị đặt lại về `0` mỗi khi $m(F)$ tụt xuống dưới `threshold` do 1 quan sát âm (false negative), rồi lập tức thưởng thêm `+10.0` khi $m(F)$ vượt ngưỡng trở lại. Ngoài ra, kernel hoàn toàn không kiểm tra `truth[e, c]` nên mọi ô trống (`truth == 0`) bị báo động giả (False Positive) cũng nhận ngay `+10.0` (mâu thuẫn với Xue 2026 Eq. 11–12 vốn yêu cầu xác minh và gỡ mục tiêu đã phát hiện).
- **Impact:** Cho phép 1 ô duy nhất tạo ra nhiều lần thưởng `+10.0` liên tiếp trong cùng episode khi nhiễu cảm biến dao động quanh ngưỡng, và thưởng dương cho các báo động giả trên ô trống.
- **Repro/Proof:**
  Xét 1 ô với `mf = me = 0.80`, `threshold = 0.85` và chuỗi tích lũy $(p, n) = (2,0) \to (2,1) \to (3,1) \to (3,2) \to (4,2)$:
  - $(2,0) \implies m_T = 0.9600 \ge 0.85 \implies$ `crossings = 1`, `r2_cum = +10.0`
  - $(2,1) \implies m_T = 0.8276 < 0.85 \implies$ `above` reset về `0`
  - $(3,1) \implies m_T = 0.9612 \ge 0.85 \implies$ `crossings = 2`, `r2_cum = +20.0`
  - $(3,2) \implies m_T = 0.8322 < 0.85 \implies$ `above` reset về `0`
  - $(4,2) \implies m_T = 0.9615 \ge 0.85 \implies$ `crossings = 3`, `r2_cum = +30.0`
  Ngay cả khi `truth[e, c] == 0` (ô trống), chuỗi này vẫn thưởng `+30.0` trên một ô duy nhất.

---

### [W5-A-07] Omniscient Global Fusion trong `mission_v288.py` bỏ qua hoàn toàn mạng 802.11b/Neighbor82 và gây double-counting với `_reward_v79`

- **Severity:** `CRITICAL`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `PARTIAL_OR_CONTESTED (V382-V5-C03 — Chưa vá trong V385)`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:64-77, 107-116`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:462-477, 503-504`
- **Evidence:**
  ```python
  # mission_v288.py:64-74
  for u in range(N_UAV):
      if net.ledger_gen[e,u,u,c] >= 0:
          plus=float(net.ledger_pos[e,u,u,c])
          minus=float(net.ledger_neg[e,u,u,c])
          ...
  # mission_v288.py:112-116
  reward[e]+=r1+r2
  components[e,0]+=r1
  components[e,1]+=r2
  ```
- **Root Cause:** `_compute_zhang_reward_v288` đọc trực tiếp sổ cái tự thân `ledger_pos[e, u, u, c]` của cả 6 UAV (oracle toàn cục tức thời) thay vì đọc sổ cái tại GCS `ledger_pos[e, gcs_id, u, c]`. Do đó: (1) toàn bộ phần thưởng nhận thức `r1` (`OMEGA1_V288=30.0`) và phát hiện `r2` (`OMEGA2_V288=10.0`) được trao ngay lập tức khi cảm biến cục bộ quét thấy, **bất kể mạng 802.11b có mất gói, tắc nghẽn, hay UAV hoàn toàn im lặng không truyền tin**; (2) `r2` cộng dồn vào `components[e, 1]` chồng chéo với phần thưởng giao GCS `delivered` (`r_tp + w_aoi * exp(-delay/ref_age)`) đã tính trong `_reward_v79` (`mission_v79_kernels.py:476, 504`).
- **Impact:** Tách rời phần thưởng nhiệm vụ lớn nhất (`r1 + r2`) khỏi hiệu năng truyền thông 802.11b/Neighbor82, làm giảm động lực học định tuyến và điều khiển công suất RF.
- **Repro/Proof:** Nếu cả 6 UAV luôn chọn hành động im lặng (`chosen == 0`, 0 gói DATA gửi tới GCS, `pdr_gcs_received == 0`), `mission_v288.py` vẫn hợp nhất đủ 6 sổ cái `ledger_pos[e, u, u, c]` và cộng toàn bộ `r1` (tối đa $30 \times 400 = +12{,}000$) và `r2` (`+10.0`/mục tiêu) vào `reward[e]`.

---

### [W5-A-08] Production Neighbor82 khóa cứng `ds_aoi_eta = 0.0` (`static_raw_count = True`), vô hiệu hóa hoàn toàn Xue (2026) AoI-DS; công thức count-aging sai lệch tới `+127.6%` so với Xue Eq. (9)

- **Severity:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `PARTIAL_OR_CONTESTED (V382-V5-C04 — Chưa vá trong V385)`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py:15-16`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:324-337, 384-394`
  - `research/zhang_xue/configs/production_uavnetsim_a2a_dsdv_v336_alt100_autofov.yaml`
- **Evidence:**
  ```python
  # mission_v79_parameters.py:15-16
  if self.zhang_max_fusion_v364 and (not self.static_raw_count or self.ds_aoi_eta != 0.0):
      raise ValueError("V364 Zhang Eq16 MAX requires nondecaying raw cumulative DS sensor counts")
  ```
  Trong `production_uavnetsim_a2a_dsdv_v336_alt100_autofov.yaml`: `ds_aoi_eta: 0.0`, `static_evidence_mode: raw_u16_count`.  
  Còn khi `static_raw_count == 0` (`mission_v79_kernels.py:328-330, 385`), mã nguồn chiết khấu **số đếm** $p' = p \cdot e^{-\eta \Delta t}$ thay vì chiết khấu **khối lượng tin cậy Shafer** theo Xue (2026) Eq. (9): $m'(F) = \psi m(F),\; m'(E) = \psi m(E),\; m'(U) = 1 - \psi + \psi m(U)$ với $\psi = e^{-\eta \Delta t}$.
- **Root Cause:** `OneHopWorldV365` bắt buộc `zhang_max_fusion_v364=True`, kéo theo `validate_v79_params` chặn cứng mọi cấu hình có `ds_aoi_eta > 0`. Ngay cả ở các chế độ cho phép `eta > 0`, phép chiết khấu tuyến tính trên số đếm $p$ trước khi đưa vào hàm mũ phi tuyến $1 - (1 - m_f)^p$ không tương đương với phép chiết khấu Shafer của Xue Eq. (9).
- **Impact:** Mọi thí nghiệm Neighbor82 hiện tại hoàn toàn không có suy giảm AoI trong niềm tin DS (bằng chứng cũ 500 giây có trọng số ngang bằng chứng mới 1 giây). Khi bật chế độ count-aging, xác suất tin cậy bị thổi phồng cực mạnh so với Xue Eq. (9).
- **Repro/Proof:**
  Với $N_+ = 3, N_- = 0, m_f = 0.80, \eta = 0.02, \Delta t = 50\text{ s}$ ($\psi = e^{-1} \approx 0.3679$):
  - Ban đầu: $m_0(F) = 1 - 0.2^3 = 0.9920$.
  - Theo **Xue (2026) Eq. (9)**: $m'_{\text{Xue}}(F) = \psi \cdot m_0(F) = 0.3679 \times 0.9920 = \mathbf{0.3649}$.
  - Theo **count-aging trong `mission_v79_kernels.py`**: $p' = 3 \times 0.3679 = 1.1036 \implies m'_{\text{code}}(F) = 1 - 0.2^{1.1036} = \mathbf{0.8307}$ (sai lệch tương đối **+127.6%**!).

---

### [W5-A-09] Actor 88D/89D/90D chỉ quan sát duy nhất 1 ô DS cục bộ 50m (`local_ds_from_world_v280`), mù hoàn toàn với phần còn lại của FoV và bằng chứng đồng đội

- **Severity:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `PARTIAL_OR_CONTESTED (V382-V5-C08 — Chưa vá trong V385)`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py:33-41`
  - `scripts/gpu/network_peer_observation_v339.py:34-37`
- **Evidence:**
  ```python
  # zhang_local_ds_v280.py:33-41
  cx = int(wp.clamp(wp.floor(pos[e, u, 0] / 50.0), 0.0, 19.0))
  cy = int(wp.clamp(wp.floor(pos[e, u, 1] / 50.0), 0.0, 19.0))
  cid = cy * 20 + cx
  mass = _fuse_uq88_v364(...)
  out[e, u, 0] = mass[0]  # F: target-present mass
  out[e, u, 1] = mass[2]  # U: unresolved mass
  ```
- **Root Cause:** Ở độ cao `uav_alt_m = 100 m`, bán kính cảm biến `fov_radius_m = 100 m` bao phủ diện tích $\pi \cdot 100^2 \approx 31{,}416\text{ m}^2$ (~12.6 ô lưới 50m), và UAV còn lưu cả sổ cái DS 400 ô (bao gồm bằng chứng nhận từ đồng đội qua Neighbor82). Tuy nhiên `local_ds_from_world_v280` chỉ trích đúng 2 số vô hướng `(m_F, m_U)` tại **1 ô duy nhất** ngay dưới bụng UAV.
- **Impact:** Actor không nhận được bất kỳ gradient không gian nào cho biết hướng nào còn ô chưa khám phá ($m_U \approx 1$) hay vùng nào đồng đội đã quét sạch, làm suy giảm nặng khả năng điều hướng phân tán và vô hiệu hóa giá trị điều hướng của dữ liệu DS truyền từ đồng đội.
- **Repro/Proof:** Hai trạng thái thế giới trong đó phía Đông đã quét sạch 100% còn phía Tây chưa quét (và ngược lại) tạo ra **vector quan sát Actor giống hệt nhau từng bit** miễn là ô đơn lẻ dưới bụng UAV có cùng $(m_F, m_U)$.

---

### [W5-A-10] Giữ lại 3 chiều `mission_mask` legacy (`obs[77:80]` trong `compact90`) mâu thuẫn với `hop_mask_v365` 1-hop và bão hòa sớm `obs[11]` ở chế độ Data-Mule

- **Severity:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V385_Status:** `NOT_INDEPENDENTLY_VERIFIED (V382-V5-C09 — Đã xác minh chính xác ranh giới lỗi)`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py:208-252`
  - `scripts/gpu/network_peer_observation_v339.py:50`
  - `scripts/gpu/compact_actor_obs_v370.py:16-20`
  - `scripts/gpu/one_hop_world_v365.py:33-60`
- **Evidence:**
  ```python
  # mission_v79_reset_obs.py:216, 248-252
  obs[e, u, 11] = wp.min(1.0, float(dirty_cnt) / float(NUM_CELLS))  # chia 400 dù data_mule cộng tới 6*400=2400
  ...
  if (net.route_hop[e, u, peer] >= 0 and net.route_expiry[e, u, peer] > net.now[e]
          and hops > 0 and hops <= dims.max_hops and net.dirty_dest[e, u, peer] != wp.uint8(0)):
      allowed = wp.uint8(1)
  mask[e, u, 2] = allowed
  ```
  ```python
  # network_peer_observation_v339.py:50 -> giữ nguyên base[...,-3:] (3D legacy mission_mask)
  out=torch.cat((base[...,:-3],decoded,base[...,-3:]),dim=-1)
  # compact_actor_obs_v370.py:20 -> giữ nguyên obs[...,82:] gồm 3D legacy mask + 2D prior power + 8D hop_mask
  ```
- **Root Cause:**
  1. **Xác minh lại phản biện V385 về `obs[11:14]`:** Kiểm tra mã nguồn xác nhận `obs[11]` đã có `wp.min(1.0, ...)`, `obs[12]` đã chia đúng `(N_UAV+1)*N_UAV*400` khi `enable_data_mule != 0` (dòng 224), và `obs[13] = rcount / 7.0 <= 6/7` (dòng 238) nên **không vượt quá 1.0**. Tuy nhiên, khi `enable_data_mule = 1` (đang bật trong Neighbor82), `dirty_cnt` cộng trên cả `6 × 400 = 2400` cặp `(org, cid)` nhưng vẫn chia cho `NUM_CELLS = 400`, dẫn đến **bão hòa cứng tại `1.0`** ngay khi chỉ mới có `400/2400 = 16.7%` lượng dữ liệu chuyển tiếp là dirty!
  2. **Mâu thuẫn 3 chiều `mission_mask` legacy (`obs[77:80]` trong `compact90`):** `mask[e, u, 2]` cho phép đa chặng (`hops <= max_hops`) và không kiểm tra độ tươi `hello_rx_at_us`, trong khi `hop_mask_v365` (`one_hop_world_v365.py:50-56`) yêu cầu cứng `route_dist == 1` và `now - hello_rx_at_us < ROUTE_TTL_US`. Actor nhận đồng thời hai mặt nạ hành động mâu thuẫn nhau trong cùng một vector quan sát.
- **Impact:** Mất độ phân giải trên `dirty_gcs` suốt 83.3% miền giá trị khi Data-Mule hoạt động và đưa 3 chiều mặt nạ legacy thừa/mâu thuẫn vào mạng Actor & Critic.
- **Repro/Proof:** Với `enable_data_mule = 1`, khi UAV giữ `dirty_cnt = 400` và `dirty_cnt = 2000`, cả hai trạng thái đều cho `obs[11] = min(1.0, 400/400) = 1.0`. Khi `route_dist == 2` tới peer (trong nhánh DSDV/V365) hoặc `hello_rx_at_us` hết hạn nhưng `route_expiry` còn hạn, `mission_mask[2] == 1` trong khi `hop_mask_v365[1:7]` bằng `0` toàn bộ.

---

### [W5-A-11] Thiếu chia chuẩn hóa UQ8.8 (`/ 256.0`) và suy giảm `exp(-eta * age)` trong `mission_v288.py` và `mac_delivery_v383.py` khi `static_raw_count == 0`

- **Severity:** `HIGH`
- **Reachability:** `SHARED_CORE`
- **V385_Status:** `PARTIAL_OR_CONTESTED (V382-V5-C13 — Chưa vá trong V385)`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:64-74`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:196-206`
  - Đối chiếu ghi UQ8.8: `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:335-336`
- **Evidence:**
  ```python
  # mission_v288.py:65-74 (không kiểm tra static_raw_count, không chia 256.0, không nhân exp(-eta*age))
  if net.ledger_gen[e,u,u,c] >= 0:
      plus=float(net.ledger_pos[e,u,u,c])
      minus=float(net.ledger_neg[e,u,u,c])
      ...
  ds=_ds_v79(p,n,logmf,logme)
  ```
  Và trong `mac_delivery_v383.py:196-198`: `gain_pos = wp.max(0, int(np_v) - prev_pmax)` cộng nguyên đơn vị UQ8.8 thô (`256` cho mỗi 1 quan sát) vào `gcs_max_gain_v364` / `peer_max_gain_v364`.
- **Root Cause:** Khi `static_raw_count == 0`, `_sense_visible_lane_v249` lưu số đếm dạng dấu phẩy tĩnh UQ8.8 (`round(p * 256.0)`), nghĩa là 1 quan sát đơn lẻ được lưu thành `256`. Cả `mission_v288.py` và `mac_delivery_v383.py` đều đọc trực tiếp giá trị uint16 thô mà không giải mã `/ 256.0` và không áp dụng suy giảm `exp(-eta * age)`.
- **Impact:** Mọi thí nghiệm bật chế độ UQ8.8/AoI (`static_raw_count = 0`) cùng `mission_v288` hoặc phần thưởng shaping V364 đều bị thổi phồng phần thưởng lên **256 lần** và ép $m_T \to 1.0$ ngay ở lần quan sát đầu tiên.
- **Repro/Proof:**
  Với 1 quan sát dương duy nhất (`ledger_pos = 256`, `mf = 0.80`):
  - Giá trị đúng (`p = 1.0`): $m_T = 0.800000,\; m_U = 0.200000 \implies r_1 = 30 \times 0.8 = 24.0,\; r_2 = 0$.
  - Kết quả lỗi của `mission_v288.py` (`p = 256.0`): $m_T = \mathbf{1.000000},\; m_U = \mathbf{1.158 \times 10^{-179}} \implies r_1 = \mathbf{30.0},\; r_2 = \mathbf{+10.0}$ ngay lần quét đầu tiên! Đồng thời `gcs_max_gain_v364` tăng `256` $\implies$ thưởng shaping `+512.0` thay vì `+2.0`.

---

### [W5-A-12] Module `ds_correlation_mitigation.py` hoàn toàn không được nối vào runtime GPU; `cooldown_steps = 0` cho phép bùng phát False Positive sau 2 bước

- **Severity:** `HIGH`
- **Reachability:** `SHARED_CORE`
- **V385_Status:** `NOT_INDEPENDENTLY_VERIFIED (V382-V5-C10 — Đã xác minh 0 điểm gọi trong runtime)`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/belief/ds_correlation_mitigation.py:55-153`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:304-323`
- **Evidence:**
  Kết quả tìm kiếm toàn mã nguồn V385 (`grep -rn "ds_correlation_mitigation" research/ scripts/ uav_network/`) xác nhận `DSCorrelationMitigator` **chỉ duy nhất** được import trong `scripts/maintenance/v122_scientific_calibration_suite.py:21`, tuyệt đối không được gọi trong bất kỳ kernel GPU hay môi trường CPU nào.
- **Root Cause:** Giả định độc lập có điều kiện của quy tắc Dempster bị vi phạm nghiêm trọng khi 1 UAV quét lặp lại cùng một ô mỗi giây (`cooldown_steps = 0`) dưới tương quan thời gian Markov ($\rho > 0$). Module giảm thiểu tương quan được viết ra nhưng chưa bao giờ được tích hợp vào `_sense_visible_lane_v249`.
- **Impact:** Chỉ cần 2 bước liên tiếp dính báo động giả (False Positive) tại cùng 1 ô trống ($p = 2, n = 0, m_f = 0.80$), niềm tin lập tức đạt $m_T = 1 - 0.2^2 = \mathbf{0.96 \ge 0.95}$ (`confirm_th`), gây xác nhận giả mục tiêu và phạt `r_fp`.
- **Repro/Proof:** Với `p = 2, n = 0, mf = 0.80`: $m_T = 0.9600 \ge 0.95$ (vượt ngưỡng xác nhận trong `production_uavnetsim_a2a_dsdv_v336_alt100_autofov.yaml`). Nếu áp dụng AR(1) weight với $\rho = 0.7, \Delta t = 1$: $w_{\text{eff}} = (1 - 0.7)/(1 + 0.7) = 3/17 \approx 0.1765 \implies p_{\text{eff}} = 1.1765 \implies m_T = 0.8495 < 0.95$, chặn đứng bùng phát False Positive.

---

### [W5-A-13] Cụm lỗi tính toán Metrics & Thực nghiệm chưa được vá trong V385 (`dual_fidelity_eval.py`, `source_workload_v330.py`, `hello_data_experiment_v338.py`)

- **Severity:** `HIGH`
- **Reachability:** `SHARED_CORE`
- **V385_Status:** `NOT_INDEPENDENTLY_VERIFIED (V382-V5-C12 — Đã xác minh nguyên trạng trong V385)`
- **File:Line:**
  - `uav_network/experiments/dual_fidelity_eval.py:67-95`
  - `research/zhang_xue/src/zhang_xue/gpu/source_workload_v330.py:76-78, 104-127`
  - `scripts/gpu/hello_data_experiment_v338.py:130`
- **Evidence:**
  1. `dual_fidelity_eval.py:77-78`:
     ```python
     p95_vals = [float(e.p95_aoi_s) * e.targets_delivered for e in valid_aoi_eps if e.p95_aoi_s is not None]
     p95_aoi = float(sum(p95_vals) / w_sum) if p95_vals else None
     ```
     (Tính trung bình có trọng số của các phân vị P95 từng episode — sai về thống kê, và chia cho `w_sum` ngay cả khi một số episode có `p95_aoi_s is None`!)
  2. `dual_fidelity_eval.py:94`:
     ```python
     "mission_success_rate_pct": 100.0 * sum(e.targets_delivered >= e.total_targets for e in eps) / n,
     ```
     (Không kiểm tra `e.safety_violations == 0` và `e.total_targets > 0`!)
  3. `source_workload_v330.py:77, 104`:
     ```python
     rng=random.Random(seed + source)
     ...
     net.dims.data_header_us=4328  # ghi đè trực tiếp không có try...finally khôi phục
     ```
  4. `hello_data_experiment_v338.py:130`:
     ```python
     'window_goodput_kbps':float(stats['stats_gcs_delivery_bits_v312'])/(envs*steps)/1000.,
     ```
- **Root Cause:** Thiếu chuẩn hóa fail-closed khi mẫu số/phân vị khuyết, thiếu ràng buộc an toàn khi tổng hợp `mission_success_rate_pct`, dùng hạt giống tuyến tính `seed + source` gây trùng luồng ngẫu nhiên giữa các cặp `(seed, source)`, và thay đổi trạng thái `net.dims` không hoàn tác.
- **Impact:** Làm sai lệch các bảng KPI đánh giá đa độ trung thực (dual-fidelity), gây tương quan ngẫu nhiên giữa các nguồn lưu lượng Poisson trong benchmark parity, và làm ô nhiễm `data_header_us` nếu đối tượng `net` được tái sử dụng.
- **Repro/Proof:**
  - Trong `source_workload_v330.py:77`: cặp `(seed=44, source=1)` và `(seed=45, source=0)` cùng khởi tạo `random.Random(45)`, sinh chuỗi thời điểm đến giống hệt nhau từng micro-giây.
  - Trong `dual_fidelity_eval.py:94`: một episode có `targets_delivered=15, total_targets=15, safety_violations=5` (đã va chạm tòa nhà) vẫn được tính là thành công (`mission_success_rate_pct = 100%`).

---

### [W5-A-14] Sai lệch CPU vs GPU trong DS fusion (`zhang_max` ép `eta = 0.0`), rò rỉ oracle pin đồng đội trong `observations.py` và lệch lớp Delivery (nhánh Legacy)

- **Severity:** `HIGH`
- **Reachability:** `LEGACY`
- **V385_Status:** `NOT_INDEPENDENTLY_VERIFIED (V382-V5-C11 & V382-V5-C20 — Đã xác minh nguyên trạng trong V385)`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/environment/observations.py:18, 33, 129, 153`
  - `research/zhang_xue/src/zhang_xue/communication/delivery.py:125`
- **Evidence:**
  ```python
  # environment/observations.py:18, 33 & communication/delivery.py:125
  eta=self.cfg.ds_aoi_eta if self.cfg.ds_fusion_mode == "sum" else 0.0,
  ```
  ```python
  # environment/observations.py:129, 153
  (self.cfg.compact3_decentralized_peer_select or self.battery_j[p_id] > 0.0)
  ...
  if sent_at < 0 or now - sent_at >= ROUTE_TTL_US:  # thiếu kiểm tra now < sent_at như GPU
  ```
- **Root Cause:** (1) Khi `compact3_decentralized_peer_select=False`, hàm xây dựng mặt nạ hành động cục bộ của UAV `u` đọc trực tiếp `self.battery_j[p_id]` của đồng đội từ trạng thái toàn cục (vi phạm Dec-POMDP); (2) Nhánh CPU ép cứng `eta = 0.0` cho chế độ `zhang_max`, trong khi GPU `_fuse_uq88_v364` (`mission_v79_kernels.py:385`) áp dụng `exp(-eta * age)` độc lập với `zhang_max`; (3) `_hello_peer_features` trên CPU thiếu rào chắn `now < sent_at` như GPU `_peer_slots_by_sender_id_v347`.
- **Impact:** Phá vỡ tính tương đương CPU/GPU ở các phép thử đối chứng legacy và rò rỉ thông tin pin toàn cục vào mặt nạ hành động của Actor trên môi trường CPU tham chiếu.
- **Repro/Proof:** Đặt `self.battery_j[peer] = 0.0` trong khi gói HELLO của `peer` vẫn còn hạn `< ROUTE_TTL_US`: ở chế độ `compact3_decentralized_peer_select=False`, `mask[u, 2]` trên CPU lập tức thay đổi dù UAV `u` không hề nhận được gói tin nào báo `peer` đã hết pin.
