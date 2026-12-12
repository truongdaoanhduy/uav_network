# Báo Cáo Kiểm Toán Độc Lập V385 — Domain W5 (Discovery Agent B)
**Phạm vi**: V385 DS Evidence Theory, AoI Causality & Timestamp, Reward Formulation & Reward Hacking (bao gồm IDLE Exemption V385), POMDP Privacy, CPU/CUDA Warp Parity, Metrics & Experiments đối chiếu Zhang et al. (2024) & Xue et al. (2026).  
**Vai trò**: Discovery Agent B — Độc lập hoàn toàn với Agent A (không đọc `domainW5_agentA.md`).  
**Mã nguồn V385 (READ-ONLY)**: `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v385/V385_FULL_SOURCE_ROOT_CAUSES_CPU_EVIDENCE_20261210/SOURCE`  
**Bài báo tham chiếu**:
- Zhang et al. (2024), *Enhancing Multi-UAV Reconnaissance and Search Through Double Critic DDPG With Belief Probability Maps* (`Eq. 6–17`, `Eq. 26–33`).
- Xue et al. (2026), *electronics-15-01875.pdf* (`Eq. 4–19`: DS weights, freshness index $\theta_t^k$, decay $\psi(t, t_s)$, global belief decay $\gamma$, verification/removal $\sigma_1=0.80, \sigma_\phi=0.20$, freshness penalty $r_t^\theta$).

---

## 1. Tóm Tắt Điều Hành (Executive Summary)

Kiểm toán độc lập toàn bộ mã nguồn V385 phát hiện **17 vấn đề còn tồn tại hoặc mới phát sinh** (`W5-B-01` – `W5-B-17`), bao gồm **4 lỗi mới / trầm trọng hóa do các bản vá V383–V385 đưa vào** (`W5-B-04`, `W5-B-05`, `W5-B-06`, `W5-B-07`), **2 bản vá mới chỉ khắc phục một nửa** (`W5-B-10`, `W5-B-13`), và **11 lỗi khoa học/kiến trúc gốc vẫn chưa được vá trong V385** (trong đó có cả **3 lỗ hổng Reward Hacking P0** trên đường chạy chính `ACTIVE_NEIGHBOR82`).

| Mức độ (Severity) | Tổng số | `ACTIVE_NEIGHBOR82` | `SHARED_CORE` | `LEGACY` / `DSDV` | `NEW_IN_V383_V385` | `PARTIAL_V383_V385` | `UNFIXED_IN_V385` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **CRITICAL (P0)** | **3** | 3 | 0 | 0 | 0 | 0 | 3 |
| **HIGH (P1)** | **9** | 6 | 1 | 2 | 4 | 1 | 4 |
| **MEDIUM (P2)** | **5** | 2 | 1 | 2 | 0 | 1 | 4 |
| **Tổng cộng** | **17** | **11** | **2** | **4** | **4** | **2** | **11** |

### Bảng Tổng Hợp 17 Phát Hiện (`W5-B-01` – `W5-B-17`)

| ID | Tiêu đề ngắn | Severity | Reachability | `V385_Status` |
|---|---|---|---|---|
| `W5-B-01` | Reward Hack: Hover Count-Farming vô hạn qua `gcs_max_gain_v364` (càng nặng hơn sau IDLE Exemption V385) | CRITICAL (P0) | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V385` |
| `W5-B-02` | Reward Hack: Khuếch đại 5× qua peer gossip (`peer_max_gain_v364`) không cần giao về GCS | CRITICAL (P0) | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V385` |
| `W5-B-03` | Reward Hack: Cày thưởng `+10.0` lặp vô hạn qua dao động `confirm_th=0.95` & thưởng FP trong `mission_v288.py` | CRITICAL (P0) | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V385` |
| `W5-B-04` | Lỗ hổng biên IDLE Exemption V385: bù chéo 250 ms TX miễn phí khi UAV retire giữa bước, chi phí biên âm khi `idle_w > P_TX_DC`, log sai trên bước `failed` | HIGH (P1) | `ACTIVE_NEIGHBOR82` | `NEW_IN_V385` |
| `W5-B-05` | UAV chết bị ép `P_MIN=0.025 W` nhưng vẫn tính vào `mean_p_hello_w`/`mean_p_data_w`, làm sập `compare_rf100_learner_v375.py` ở chế độ fixed-100mW | HIGH (P1) | `ACTIVE_NEIGHBOR82` | `NEW_IN_V383_V385` |
| `W5-B-06` | `one_hop_episode_metrics_v383.py`: dùng `gcs_tp`/`gcs_fp_ever` thay vì trạng thái active, lỗi mẫu số khi `targets==0`, thiếu AoI/Coverage/Success | HIGH (P1) | `ACTIVE_NEIGHBOR82` | `NEW_IN_V383_V385` |
| `W5-B-07` | `metrics_v313.py`: bỏ qua `v383_control_lost_total` qua reset (chứng nhận sai `valid=True`) & rò rỉ 5 khóa DSDV trigger vào báo cáo Neighbor82 | HIGH (P1) | `ACTIVE_NEIGHBOR82` / `SHARED_CORE` | `NEW_IN_V383_V385` |
| `W5-B-08` | Triệt tiêu hoàn toàn AoI-DS Xue 2026 trên `ACTIVE_NEIGHBOR82`, `mission_v79.py:144` hardcode `aoi_ewma=True`, sai lệch đại số EWMA vs Xue Eq. (9) (+80.8%) | HIGH (P1) | `ACTIVE_NEIGHBOR82` / `SHARED_CORE` | `UNFIXED_IN_V385` |
| `W5-B-09` | `mission_v288.py` dùng global oracle team belief ($r_1+r_2$ lớn gấp 25.8× thưởng GCS) và không gỡ/reset ô mục tiêu theo Xue Eq. (12) | HIGH (P1) | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V385` |
| `W5-B-10` | Vá dở dang va chạm: `_extra_swept_penalty_v306` vẫn phạt bậc hai $O(k^2)$ (`extra_pair += 2`, lên tới 5×) và phạt đúp cùng UAV | HIGH (P1) | `SHARED_CORE` | `PARTIALLY_FIXED_IN_V383` |
| `W5-B-11` | Bão hòa `obs[11]` (1/6 buffer) & sai mẫu số `obs[12..13]` (`6/7`) trong `mission_v79_reset_obs.py` + 3 chiều legacy mask dư thừa `[77:80]` trong 88D/89D/90D | MEDIUM (P2) | `ACTIVE_NEIGHBOR82` / `SHARED_CORE` | `UNFIXED_IN_V385` |
| `W5-B-12` | `zhang_local_ds_v280.py` chỉ cấp 1 ô native 50 m (`1/11` FoV 100 m), khiến Actor MLP 88D/89D/90D mù gradient bất định | MEDIUM (P2) | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V385` |
| `W5-B-13` | Vá dở dang aliasing tòa nhà: `_obstacle3_v332` cho DSDV/non-Neighbor82 vẫn dùng zero-padding `(0,0,0)` trùng vị trí trong tòa nhà | MEDIUM (P2) | `LEGACY` / `DSDV` | `PARTIALLY_FIXED_IN_V385` |
| `W5-B-14` | `DSCorrelationMitigator` tách rời hoàn toàn khỏi Warp runtime; `cooldown_steps=0` gây bùng nổ false confirmation do tương quan lặp | MEDIUM (P2) | `SHARED_CORE` | `UNFIXED_IN_V385` |
| `W5-B-15` | Phân kỳ CPU vs GPU (`observations.py` + `transition.py` vs Warp) & lỗ hổng POMDP oracle pin đồng đội `self.battery_j[p_id] > 0.0` | HIGH (P1) | `LEGACY` / `SHARED_CORE` | `UNFIXED_IN_V385` |
| `W5-B-16` | `dual_fidelity_eval.py`: trung bình có trọng số P95 sai toán học, lệch mẫu số `w_sum` khi `p95_aoi_s=None` (-50%), `confirmation_precision_pct > 100%` | HIGH (P1) | `LEGACY` | `UNFIXED_IN_V385` |
| `W5-B-17` | Hardcode `num_uavs=6` (`episode_metrics_v87.py:213`) & `num_targets=15` (`v177_model_metrics.py:16,30,98`) phá vỡ khả năng mở rộng 30/40 mục tiêu | MEDIUM (P2) | `LEGACY` / `SHARED_CORE` | `UNFIXED_IN_V385` |

---

## 2. Chi Tiết Các Phát Hiện Kiểm Toán V385

### [W5-B-01] Reward Hack: Hover Count-Farming Không Giới Hạn Qua `gcs_max_gain_v364` (Trầm Trọng Hơn Sau IDLE Exemption V385)
- **Severity**: CRITICAL (P0)
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `UNFIXED_IN_V385` (mức độ nghiêm trọng tăng thêm do V385 miễn phạt năng lượng IDLE)
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:196-201`
  - `scripts/gpu/train_joint_radio_v345.py:86`
  - `scripts/gpu/train_one_hop_power_v365.py:356-361`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:82` (`sensor_revisit_cooldown_steps: int = 0`)
- **Evidence**:
  Trong `mac_delivery_v383.py:196-201`, kernel vẫn cộng tuyến tính mức tăng raw uint16 counts vào `gcs_max_gain_v364`:
  ```python
  gain_pos = wp.max(0, int(np_v) - prev_pmax)
  gain_neg = wp.max(0, int(nn_v) - prev_nmax)
  gain_counts = gain_pos + gain_neg
  if gain_counts > 0:
      if rx == dims.gcs_id:
          wp.atomic_add(s.gcs_max_gain_v364, e, gain_counts)
  ```
  Trong `train_joint_radio_v345.py:86`, thưởng vẫn là `+2.0 * novel_entries + 0.2 * peer_novel_entries - 10.0 * avoidable_energy - 0.02 * tries`. Với `cooldown_steps = 0` và `static_raw_count = True`, mỗi tick 1 giây mọi ô trong bán kính `fov_radius_m = 100.0 m` đều tăng `ledger_pos` hoặc `ledger_neg` thêm `+1` và làm `dirty_dest = 1`, kể cả khi ô đó đã chắc chắn trống ($m(E) > 0.9999$).
- **Root Cause**:
  Thưởng theo mức tăng số đếm thô $\Delta N^+ + \Delta N^-$ (tuyến tính không bị chặn) thay vì mức giảm bất định $\Delta U$ (hội tụ về 0). Hơn nữa, từ V385, `idle_baseline` loại bỏ luôn khoản phạt nghe rảnh `-2.0/tick/UAV`, khiến chi phí radio khi đứng yên cày thưởng giảm gần như về `0`.
- **Impact**:
  Tác nhân MATD3 đứng yên ngay gần GCS có thể kiếm điểm vượt xa hoàn thành toàn bộ nhiệm vụ 15 mục tiêu và quét 100% bản đồ.
- **Repro/Proof**:
  - 1 UAV đứng yên tại `(75, 75)` phủ **11 ô** trong FoV 100 m: kiếm `11 * 2.0 = +22.0/tick` $\Rightarrow$ **+22,000.0** sau 1000 bước (chưa tính peer gossip).
  - Với V385 IDLE exemption, chi phí năng lượng avoidable cho 1 gói/tick chỉ `~0.001 J/tick` $\Rightarrow$ phạt `-10.0` toàn tập 1000 bước (so với `-2,010` ở V382).
  - Trong khi đó trần thưởng lý thuyết của toàn bộ nhiệm vụ (giảm $U$ trên 400 ô: $30 \times 400 = 12{,}000$; 15 phát hiện $r_2$: $150$; 15 giao hàng GCS AoI=0: $465$) chỉ là **+12,615.0**.

---

### [W5-B-02] Reward Hack: Khuếch Đại 5× Qua Peer Gossip (`peer_max_gain_v364`) Không Cần Giao Về GCS
- **Severity**: CRITICAL (P0)
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `UNFIXED_IN_V385`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:202-203`
  - `scripts/gpu/train_joint_radio_v345.py:86`
  - `scripts/gpu/train_one_hop_power_v365.py:358-361`
- **Evidence**:
  Tại `mac_delivery_v383.py:202-203`, mỗi đồng đội `rx != dims.gcs_id` tự cộng `gain_counts` vào `s.peer_max_gain_v364` khi nhận được bản ghi mới hơn `prev_pmax`/`prev_nmax` cục bộ của riêng mình, và được thưởng `+0.2 * peer_max_gain_v364`.
- **Root Cause**:
  Shaping không có tính bảo toàn (non-potential-based) và cộng độc lập theo từng peer nhận; 1 phép đo lan sang 5 peer tạo ra `5 * 0.2 = +1.0` điểm mà không cần bất kỳ gói tin nào đến GCS.
- **Impact**:
  1 UAV đứng yên + gossip sang 5 peer trong 1000 bước kiếm ròng **+32,990.0** (gấp **2.62×** toàn bộ điểm tối đa của nhiệm vụ `+12,615.0`); 6 UAV gossip lẫn nhau có thể đạt tới `+66,000.0` chỉ riêng từ peer gossip dù 0% giao hàng GCS.
- **Repro/Proof**:
  Kiểm chứng số V385 Proof D: `22,000 (GCS) + 11,000 (5 peers) - 10 (avoidable TX) = +32,990.0` vs `+12,615.0` full-mission cap.

---

### [W5-B-03] Reward Hack: Cày Thưởng Lặp Vô Hạn (`+10.0/lần`) Qua Dao Động Ngưỡng `confirm_th=0.95` & Thưởng False Positive Trong `mission_v288.py`
- **Severity**: CRITICAL (P0)
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `UNFIXED_IN_V385`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:78-81`
  - `scripts/gpu/radio_listen_world_v345.py:72,79`
- **Evidence**:
  `mission_v288.py:78-81` hoàn toàn không thay đổi trong V385:
  ```python
  currently_above=ds[0]>=threshold
  if currently_above and above[e,c]==wp.uint8(0):
      crossings[e,c]=wp.uint8(1)
  above[e,c]=wp.uint8(1) if currently_above else wp.uint8(0)
  ```
- **Root Cause**:
  `above[e, c]` bị unlatch về `0` mỗi khi `m(F) < 0.95` và không kiểm tra `truth[e, c] != 0`, cũng không chốt vĩnh viễn hay gỡ mục tiêu sau xác nhận như Xue 2026 Eq. (12).
- **Impact**:
  Một ô duy nhất dao động quanh ngưỡng `0.95` (do nhiễu FN 10% hoặc FP 10%) kích hoạt `OMEGA2_V288 = +10.0` lặp đi lặp lại không giới hạn; đồng thời các ô trống bị 2 FP cũng được thưởng `+10.0`.
- **Repro/Proof**:
  Với `mf = me = 0.8`, `confirm_th = 0.95`, chuỗi 8 bước trên **1 ô duy nhất**:
  `(2,0) m(F)=0.9600 (+10) -> (2,1) m(F)=0.8276 (unlatch) -> (3,1) m(F)=0.9612 (+10) -> (3,2) m(F)=0.8322 (unlatch) -> (4,2) m(F)=0.9615 (+10) -> (4,3) m(F)=0.8331 (unlatch) -> (5,3) m(F)=0.9615 (+10)` $\Rightarrow$ tổng **+40.0** điểm trên 1 ô trong 8 tick.

---

### [W5-B-04] Lỗ Hổng Biên IDLE Exemption V385: Bù Chéo 250 ms TX Miễn Phí Khi UAV Retire Giữa Bước, Chi Phí Biên Âm Khi `idle_w > P_TX_DC`, Và Log Sai Trên Bước `failed`
- **Severity**: HIGH (P1)
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `NEW_IN_V385`
- **File:Line**:
  - `scripts/gpu/train_one_hop_power_v365.py:354-361`
  - `scripts/gpu/train_joint_radio_v345.py:72-90`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_listen_v345.py:20-28`
- **Evidence**:
  Tại `train_one_hop_power_v365.py:356-361`:
  ```python
  idle_baseline=active.to(torch.float32).sum(-1)*float(idle_power_w*world.params.dt_s)
  sum_fields['radio_idle_baseline_exempt_j']+=float(idle_baseline.sum())
  reward=_reward_from_novel_gcs_evidence_v362(...,
      failed=wp.to_torch(world.buffers['failed']),radio_idle_baseline_j=idle_baseline)
  ```
  Và tại `train_joint_radio_v345.py:85`:
  ```python
  avoidable_energy=torch.clamp(radio_energy-idle,min=0.)
  ```
- **Root Cause**:
  V385 thiết kế phép trừ miễn trừ IDLE ở mức **tổng toàn world (world-sum)** bằng mặt nạ **trước bước (`active = obs[..., 9] > 0.5`)** nhân toàn bộ `dt_s`, tạo ra 3 lỗi toán học và biên nghiêm trọng:
  1. **Bù chéo (Cross-subsidy) khi UAV retire/chết giữa bước**: Nếu UAV 0 có `battery_pre > 0` (nên `active[0] == True`), nhưng bị retire do `energy_full_step_preflight` hoặc cạn pin trước khi `apply_radio_listen_energy_v345` chạy (`radio_listen_v345.py:21: if net.radio_alive[e,u]==0: return`), thì UAV 0 tiêu thụ **`0.0 J`** listen energy. Tuy nhiên `idle_baseline` vẫn cộng thêm `0.20 J` cho UAV 0! Khi trừ ở mức tổng toàn world, khoản `0.20 J` "ma" này **xóa trắng tới `0.20 J` chi phí TX/RX tránh được của 5 UAV còn sống**!
  2. **Chi phí biên TX âm khi `idle_power_w > P_TX_DC`**: Thực tế `radio_listen_v345.py:27` chỉ tính IDLE trên `listen_s = dt_s - tx_s`, còn `idle_baseline` trừ trên cả `dt_s`. Do đó chi phí biên trên mỗi giây phát sóng là $(P_{\text{TX\_DC}} - P_{\text{idle}})$. Ở công suất thấp `25 mW` ($P_{\text{TX\_DC}} = 0.5 + 0.025/0.2 = 0.625\text{ W}$), với mọi cấu hình phần cứng có `idle_power_w > 0.625 W` (được `radio_listen_world_v345.py:30-39` hỗ trợ tường minh lên trên `3 W`), việc phát sóng làm **giảm** `radio_energy` xuống dưới `idle_baseline`, dẫn tới bị clamp về `0.0` và thậm chí bù chéo cho TX/RX của UAV khác.
  3. **Ghi nhận metric sai trên bước `failed`**: `sum_fields['radio_idle_baseline_exempt_j']` (dòng 357) cộng dồn `idle_baseline` trên cả các world có `failed == 1`, dù dòng 88–89 đã xóa trắng toàn bộ `shaping` của bước `failed`.
- **Impact**:
  Tạo lỗ hổng thưởng năng lượng miễn phí đúng tại các bước UAV cạn pin (250 ms airtime 100 mW miễn phí cho mỗi UAV retire), phá vỡ tính đơn điệu chi phí TX ở cấu hình `idle_w > 0.625 W`, và làm sai lệch thống kê `radio_idle_baseline_exempt_j`.
- **Repro/Proof**:
  Kết quả kiểm chứng số (V385 Proof A & B):
  - **Proof A**: 6 UAV sống đầu bước (`idle_w=0.2 W, dt_s=1.0 s` $\Rightarrow$ `idle_baseline = 1.200 J`). UAV 0 retire giữa bước (`0.0 J`); 5 UAV còn lại mỗi chiếc phát `40 ms` DATA ở 100 mW (`1.0 W DC` $\Rightarrow 5 \times (0.04 + 0.192) = 1.160\text{ J}$).
    - Code V385: `avoidable_energy = max(0, 1.160 - 1.200) = 0.000 J` $\Rightarrow$ phạt **`0.00`**!
    - Đúng toán học (tính theo từng UAV thực sự chạy `apply_radio_listen_energy_v345`): `5 * (1.0 - 0.2) * 0.04 = 0.160 J` $\Rightarrow$ phạt **`-1.60`**.
    - 1 UAV retire tạo ra quỹ bù chéo `0.20 / (1.0 - 0.2) = 250.0 ms` airtime 100 mW hoàn toàn miễn phí!
  - **Proof B**: Với `P_tx = 25 mW` (`P_TX_DC = 0.625 W`), `idle_w = 0.8 W`, phát `0.1 s`: `E_radio = 0.7825 J < idle_baseline = 0.8000 J` (`delta = -0.0175 J`, bị clamp về `0`).

---

### [W5-B-05] UAV Chết Bị Ép `P_MIN=0.025 W` Nhưng Vẫn Tính Vào `mean_p_hello_w`/`mean_p_data_w`, Phá Vỡ Cổng Kiểm Định `compare_rf100_learner_v375.py`
- **Severity**: HIGH (P1)
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `NEW_IN_V383_V385` (bản vá V383 ép UAV chết về `P_MIN=0.025 W` làm lỗi nặng hơn và phá vỡ cổng kiểm định fixed-100mW)
- **File:Line**:
  - `scripts/gpu/train_one_hop_power_v365.py:260-269, 455-456`
  - `scripts/gpu/compare_rf100_learner_v375.py:63-67`
- **Evidence**:
  Tại `train_one_hop_power_v365.py:260-269`:
  ```python
  active=obs[...,9].detach().cpu()>.5
  # Inactive radio settings use normalized -1 (P_MIN), for every cap/mode.
  h=torch.where(active,h,torch.full_like(h,P_MIN))
  d=torch.where(active,d,torch.full_like(d,P_MIN))
  ...
  power_hello_sum+=float(h.sum())
  power_data_sum+=float(d.sum())
  ```
  Và tại dòng 455–456:
  ```python
  'mean_p_hello_w':power_hello_sum/(envs*6*end_step),
  'mean_p_data_w':power_data_sum/(envs*6*end_step),
  ```
- **Root Cause**:
  V383 sửa `h, d` của UAV đã chết (`active == False`) về `P_MIN = 0.025 W`, nhưng quên không nhân mặt nạ `active` khi tích lũy `power_hello_sum`/`power_data_sum` và vẫn chia cho `envs * 6 * end_step` thay vì `active_uav_seconds` (hoặc số khung truyền thực tế).
- **Impact**:
  1. Làm sai lệch hoàn toàn chỉ số công suất RF trung bình giữa các chế độ (một chính sách làm UAV chết sớm sẽ có `mean_p_hello_w`/`mean_p_data_w` thấp giả tạo tiến về `0.025 W`).
  2. Trên các bài chạy dài hạn có UAV cạn pin ở chế độ cố định `fixed_both_learn_route` (`actor88`) hoặc `fixed_hello_learn_data` (`actor89`), `mean_p_hello_w` tụt xuống dưới `0.100 W`, lập tức kích hoạt `RuntimeError('Fixed HELLO and DATA not both 100mW')` tại `compare_rf100_learner_v375.py:63-67`.
- **Repro/Proof**:
  Kết quả V385 Proof C: 1 world, 6 UAV, 100 bước, chế độ `fixed_both_learn_route` (100 mW). Nếu 1 UAV hết pin ở bước 50:
  - `power_hello_sum = 550 * 0.10 + 50 * 0.025 = 56.25`
  - `mean_p_hello_w = 56.25 / 600 = 0.093750 W` (lệch `-0.006250 W` so với `0.100000 W` thực tế của UAV sống) $\Rightarrow$ `abs(0.093750 - 0.1) > 1e-6` kích hoạt `RuntimeError`!

---

### [W5-B-06] Lỗi Thiết Kế & Tổng Hợp KPI Trong `one_hop_episode_metrics_v383.py` (`gcs_tp`/`gcs_fp_ever`, Lệch Mẫu Số Khi `targets==0`, Thiếu AoI/Coverage/Success)
- **Severity**: HIGH (P1)
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `NEW_IN_V383_V385`
- **File:Line**:
  - `scripts/gpu/one_hop_episode_metrics_v383.py:13-39`
  - Đối chiếu chuẩn: `scripts/gpu/episode_metrics_v87.py:210-222`
- **Evidence**:
  Tại `one_hop_episode_metrics_v383.py:13-26, 37`:
  ```python
  targets=int(b['truth'].numpy()[e].sum())
  tp=int(b['gcs_tp'].numpy()[e].sum())
  record=dict(..., gcs_true_positives=tp,
      gcs_false_positives=int(b['gcs_fp_ever'].numpy()[e].sum()),
      target_coverage=tp/targets if targets else None, ...)
  ...
  for key in ('length_steps','return','gcs_true_positives','gcs_false_positives','target_coverage'):
      if record[key] is not None:
          state['totals'][key]=state['totals'].get(key,0.0)+record[key]
  ...
  **{'mean_'+key:(total/n if n else None) for key,total in state['totals'].items()}
  ```
- **Root Cause**:
  1. **Dùng `gcs_tp` (ever-latched) thay vì `gcs_tp_active` (active tại cuối tập)** và **`gcs_fp_ever` thay vì `gcs_fp`**: Khác hoàn toàn định nghĩa chuẩn của `CompletedEpisodeTracker` (`episode_metrics_v87.py:210-211`). Một mục tiêu từng chạm ngưỡng rồi tụt xuống dưới `0.95` (rơi TP) vẫn được tính là `gcs_true_positives`; tên trường `target_coverage` dễ gây nhầm lẫn với độ bao phủ bản đồ (`team_coverage_pct`).
  2. **Lỗi mẫu số khi `record['target_coverage'] is None`**: Nếu có tập mà `targets == 0`, dòng 25 bỏ qua việc cộng vào `state['totals']['target_coverage']`, nhưng dòng 37 vẫn chia cho `n = state['episodes']` (tổng số tập gồm cả tập `None`) thay vì đếm riêng số tập hợp lệ!
  3. **Thiếu các KPI cốt lõi của bài báo**: Không thu thập `mean_aoi_s` (từ `gcs_latest` / `gcs_last_rx_us`), `team_coverage_pct`, `gcs_delivered_coverage_pct`, `battery_pct`, hay `mission_success_rate` (`(termination_reason & 4) != 0`).
- **Impact**:
  Gây bất nhất định nghĩa TP/FP giữa bảng kết quả V385 Neighbor82 và các baseline DSDV dùng `episode_metrics_v87.py`, thiếu AoI và map coverage ngay trên đường chạy chính, và tạo thiên lệch mẫu số khi có tập `targets == 0`.
- **Repro/Proof**:
  Kết quả V385 Proof E: Với 2 episode — Ep1 (`tp=15, targets=15 => 1.0`) và Ep2 (`targets=0 => None`) — `episode_summary` trả về `mean_target_coverage = 1.0 / 2 = 0.50` thay vì `1.00`.

---

### [W5-B-07] Lỗi Kiểm Định FIFO & Rò Rỉ Nhãn DSDV Trong `metrics_v313.py`
- **Severity**: HIGH (P1)
- **Reachability**: `ACTIVE_NEIGHBOR82` & `SHARED_CORE`
- **V385_Status**: `NEW_IN_V383_V385`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:33-35, 76-77, 120-124`
- **Evidence**:
  1. Dòng 76–77:
     ```python
     if np.any(control_lost > 0) and net.routing_profile == 'dsdv':
         raise RuntimeError('Bounded Warp DSDV control FIFO dropped packet(s); source parity INVALID')
     ```
     Kiểm tra này chỉ đọc `control_lost` của **episode hiện hành** mà bỏ qua hoàn toàn `v383_control_lost_total` (tổng gói control bị rớt ở các episode đã hoàn thành trước khi `auto_reset_gpu()` xóa `dsdv_control_lost` về 0)! Do đó nếu có rơi gói control FIFO trong các tập trước, sau khi reset `read_production_metrics` không ném lỗi và vẫn trả về `scientific_pdr_counter_valid: True` trong khi `all_at_stop_control_fifo_lost > 0`!
  2. Dòng 33–35 vs 120–124: `read_neighbor82_production_metrics_v381` đổi tên các khóa bắt đầu bằng `'active_dsdv_'` sang `'legacy_storage_'` để tránh gán nhầm nhãn DSDV cho Neighbor82, nhưng lại bỏ sót 5 khóa mới V383 ở dòng 120–124 (`all_at_stop_control_enqueued`, `all_at_stop_control_fifo_lost`, `all_at_stop_trigger_generated`, `all_at_stop_trigger_rx`, `all_at_stop_trigger_rebroadcast`).
- **Root Cause**:
  V383 bổ sung 5 biến tích lũy `v383_*_total` vào `_read_production_gcs_metrics_common_v381` nhưng không cập nhật điều kiện fail-closed tại dòng 76 và bộ lọc đổi tên Neighbor82 tại dòng 33–35.
- **Impact**:
  Có thể âm thầm chứng nhận hợp lệ (`scientific_pdr_counter_valid=True`) cho một bài chạy DSDV từng bị tràn FIFO điều khiển ở các tập đã reset, và tiếp tục xuất các trường `all_at_stop_trigger_*` gây hiểu nhầm trong JSON kết quả của Neighbor82.
- **Repro/Proof**:
  Trạng thái mạng sau reset: `dsdv_control_lost = [0]`, `v383_control_lost_total = [5]`, `pdr_invalid = 0`. Dòng 76 kiểm tra `np.any([0] > 0) == False` (không raise), trả về `all_at_stop_control_fifo_lost = 5` đồng thời `scientific_pdr_counter_valid = True`.

---

### [W5-B-08] Triệt Tiêu Hoàn Toàn AoI-DS Của Xue 2026 Trên `ACTIVE_NEIGHBOR82`, `mission_v79.py:144` Hardcode `aoi_ewma=True`, Và Sai Lệch Đại Số EWMA vs Xue Eq. (9)
- **Severity**: HIGH (P1)
- **Reachability**: `ACTIVE_NEIGHBOR82` & `SHARED_CORE`
- **V385_Status**: `UNFIXED_IN_V385`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py:15-16`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:144`
  - `research/zhang_xue/src/zhang_xue/belief/dempster_shafer.py:69-91`
  - `research/zhang_xue/configs/production_uavnetsim_a2a_dsdv_v336_alt100_autofov.yaml` (`ds_aoi_eta=0.0`, `continuous_aoi_penalty_w=0.0`, `ds_uncertainty_ceiling=1.0`)
- **Evidence**:
  1. `mission_v79_parameters.py:15-16` vẫn bắt buộc `static_raw_count=True` và `ds_aoi_eta=0.0` khi `zhang_max_fusion_v364=True`, triệt tiêu hoàn toàn suy giảm độ tươi $\psi(t, t_s)$ (Xue Eq. 9), suy giảm niềm tin toàn cục $\gamma$ (Eq. 10), trần bất định $\sigma_\phi=0.20$ (Eq. 11), và phạt độ tươi $r_t^\theta$ (Eq. 15) trên đường chạy chính.
  2. `mission_v79.py:144` vẫn hardcode `aoi_ewma=True` khi khởi tạo `WarpCompressedRadioNetworkV67` mâu thuẫn trực tiếp với `static_raw_count=True` (khiến nhánh `if dims.aoi_ewma != 0` tại `mac_delivery_v383.py:156-162` chạy ghi đè theo `gen > old_g` thay vì nhánh `else` theo `max(np_v, nn_v)`!).
  3. Trên nhánh EWMA (`SHARED_CORE`), công thức suy giảm số đếm $1 - (1 - m_f)^{\psi}$ sai khác đại số so với nhân trực tiếp khối lượng $\psi \cdot m_f$ của Xue 2026 Eq. (9).
- **Root Cause**:
  Chưa hợp nhất mô hình suy giảm theo AoI của Xue 2026 với phép gộp MAX của Zhang 2024; đồng thời cờ `aoi_ewma=True` không được đồng bộ với `not params.static_raw_count`.
- **Impact**:
  Đường chạy `ACTIVE_NEIGHBOR82` không có AoI-DS; nhánh `mac_delivery_v383.py:156` bị điều hướng sai sang nhánh `aoi_ewma != 0` (chỉ kiểm tra `gen > old_g`); và nhánh EWMA thổi phồng niềm tin quá hạn tới **+80.8%** ở $\Delta t = 100\text{ s}$.
- **Repro/Proof**:
  Với `mf=0.8, eta=0.02`: ở $\Delta t=30\text{ s}$, Xue Eq. (9) $m(F)=0.4390$ vs Code EWMA $0.5866$ (**+33.6%**); ở $\Delta t=60\text{ s}$, $0.2410$ vs $0.3842$ (**+59.4%**); ở $\Delta t=100\text{ s}$, $0.1083$ vs $0.1957$ (**+80.8%**).

---

### [W5-B-09] `mission_v288.py` Dùng Global Oracle Team Belief ($r_1 + r_2$ Lớn Gấp 25.8× Thưởng GCS) & Không Gỡ/Reset Ô Sau Xác Nhận Theo Xue 2026 Eq. (12)
- **Severity**: HIGH (P1)
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `UNFIXED_IN_V385`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:64-77`
  - `scripts/gpu/radio_listen_world_v345.py:72,79`
- **Evidence**:
  `mission_v288.py:64-74` gộp trực tiếp `net.ledger_pos[e, u, u, c]` từ toàn bộ 6 UAV tức thời (không qua mạng, không bị ảnh hưởng bởi mất gói hay blackout) để cộng `r1 = 30.0 * delta_U` và `r2 = 10.0 * crossings`.
- **Root Cause**:
  Áp dụng nguyên xi hàm thưởng tập trung tức thời của Zhang 2024 (tối đa `30 * 400 + 10 * 15 = +12,150.0`) lên trên môi trường mạng gián đoạn mà không chuyển về GCS belief và không gỡ ô mục tiêu đã xác nhận theo Xue 2026 Eq. (12).
- **Impact**:
  Trong hàm thưởng `mission`, phần thưởng không cần mạng (`+12,150.0`) lấn át gấp **25.8×** tổng phần thưởng giao đủ 15 mục tiêu về GCS (`15 * (25 + 6) = +465.0`, chỉ chiếm 3.69%), làm triệt tiêu động lực truyền tin nếu các reward hack `W5-B-01/02` bị gỡ bỏ.
- **Repro/Proof**:
  `r1_max + r2_max = 12,000 + 150 = 12,150` vs `gcs_delivery_max = 15 * 31 = 465` $\Rightarrow$ tỷ số `12150 / 465 = 26.13×` (riêng `r1 / gcs = 25.81×`).

---

### [W5-B-10] Vá Dở Dang Phạt Va Chạm: `_extra_swept_penalty_v306` Vẫn Phạt Bậc Hai $O(k^2)$ (`extra_pair += 2`) & Có Thể Phạt Đúp Cùng Một UAV
- **Severity**: HIGH (P1)
- **Reachability**: `SHARED_CORE`
- **V385_Status**: `PARTIALLY_FIXED_IN_V383` (`_zhang_penalty_v284` đã sửa dùng `break`, nhưng `_extra_swept_penalty_v306` vẫn giữ nguyên lỗi $O(k^2)$)
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:183-209`
- **Evidence**:
  Tại `zhang_no_shield_v284.py:183-201`:
  ```python
  for j in range(i+1,6):
      ...
      if mdx*mdx+mdy*mdy < safe_distance*safe_distance:
          extra_pair += 2
  ```
- **Root Cause**:
  V383 chỉ vá vòng lặp trong `_zhang_penalty_v284:98-106` thành chỉ báo nhị phân mỗi UAV (`break`), nhưng bỏ sót `_extra_swept_penalty_v306` ngay bên dưới trong cùng file! Hơn nữa, `_extra_swept_penalty_v306` chỉ bỏ qua cặp `(i, j)` nếu *cặp đó* vi phạm ở cuối bước, mà không kiểm tra xem UAV `i` hay `j` đã bị phạt va chạm ở cuối bước với một UAV `m != j` khác hay chưa.
- **Impact**:
  Khi $k$ UAV cắt ngang quỹ đạo nhau trong khoảng cách an toàn giữa bước (nhưng kết thúc bước tách ra), phạt swept vẫn tăng bậc hai $k(k-1)$ (tới `-900.0` cho 6 UAV thay vì `-180.0`, gấp **5×** Zhang 2024 Eq. 31), và có thể phạt đúp cùng một UAV ở cả endpoint lẫn mid-step.
- **Repro/Proof**:
  Với $k=6$ UAV cắt ngang tâm chung giữa bước rồi tách ra ngoài 50 m ở cuối bước: `pairs = 15`, `extra_pair = 30`, `dr = -30.0 * 30 = -900.0` (so với Zhang Eq. 31 tối đa `-180.0`, gấp **5.00×**).

---

### [W5-B-11] Lỗi Bão Hòa & Sai Mẫu Số Trong `mission_v79_reset_obs.py` (`obs[11..13]`) + 3 Chiều Legacy Mask Dư Thừa (`[77:80]`) Trong Actor 88D/89D/90D
- **Severity**: MEDIUM (P2)
- **Reachability**: `ACTIVE_NEIGHBOR82` & `SHARED_CORE`
- **V385_Status**: `UNFIXED_IN_V385`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py:208-239`
  - `scripts/gpu/compact_actor_obs_v370.py:21-35`
- **Evidence**:
  1. `obs[11] = wp.min(1.0, float(dirty_cnt) / float(NUM_CELLS))`: khi `enable_data_mule != 0` (luôn bật trên `ACTIVE_NEIGHBOR82`), `dirty_cnt` tối đa `2400` nhưng chia `400` $\Rightarrow$ bão hòa cứng tại `1.0` ở 1/6 dung lượng mule.
  2. `obs[12] = wm_cnt / (7 * 6 * 400)` và `obs[13] = rcount / 7.0`: bỏ qua tự thân (`dst != u`, `peer != u`) nên giá trị tối đa chỉ đạt `6/7 = 0.857`, không bao giờ đạt `1.0`.
  3. Tensor Actor 88D/89D/90D vẫn giữ 3 chiều legacy mask `[77:80]`, trong đó `[77] == 1.0` là hằng số (phương sai `0.0`) và `[78:80]` trùng lặp thông tin với `hop_mask_v365` 8 chiều ở `[-8:]`.
- **Root Cause**:
  Mẫu số không khớp `enable_data_mule` / điều kiện `!= u`; phép nén `compact_peer_distance_v370` không cắt 3 chiều legacy mask cũ.
- **Impact**:
  Mất độ phân giải tín hiệu tồn đọng dữ liệu (`obs[11]`), sai thang chuẩn hóa `[0, 1]`, và đưa 1 hằng số + 2 chiều dư thừa vào mọi đầu vào Actor 88D/89D/90D.
- **Repro/Proof**:
  1 UAV mang 400 ô bẩn từ đồng đội và 1 UAV mang 2400 ô bẩn đều cho `obs[11] = 1.0`. Tại `mission_v79_reset_obs.py:239`, `mask[e, u, 0] = 1` không đổi trên mọi bước $\Rightarrow$ chiều `77` của 88D/89D/90D luôn bằng `1.0`.

---

### [W5-B-12] `zhang_local_ds_v280.py` Chỉ Cấp 1 Ô Native 50 m (`1/11` FoV 100 m), Khiến Actor MLP 88D/89D/90D Mù Gradient Bất Định
- **Severity**: MEDIUM (P2)
- **Reachability**: `ACTIVE_NEIGHBOR82`
- **V385_Status**: `UNFIXED_IN_V385`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py:33-41`
- **Evidence**:
  `_native_cell_local_fu_v280` chỉ xuất 2 số `(m(F), m(U))` của duy nhất ô chứa tâm UAV `(x, y)` (`obs[14:16]`), bỏ qua ~10 ô khác trong bán kính FoV 100 m và toàn bộ bất định lân cận.
- **Root Cause**:
  Rút gọn mạnh từ bản đồ niềm tin cục bộ trong Zhang 2024 Eq. (26) xuống 1 ô đơn lẻ cho mạng Actor MLP không có bộ nhớ hồi quy (RNN/GRU).
- **Impact**:
  Actor không có tín hiệu không gian nào trong 88D/89D/90D để biết hướng nào còn vùng chưa khám phá ($U \approx 1$), gây hạn chế cơ bản đối với năng lực tìm kiếm hợp tác.
- **Repro/Proof**:
  Diện tích cung cấp cho Actor là $50 \times 50\text{ m}^2 = 1/11$ diện tích cảm biến thực tế (`9.1%`) và `0.25%` diện tích bản đồ $1\text{ km}^2$.

---

### [W5-B-13] Vá Dở Dang Aliasing Chướng Ngại Vật: `_obstacle3_v332` Cho DSDV/Non-Neighbor82 Vẫn Dùng Zero-Padding `(0.0, 0.0, 0.0)`
- **Severity**: MEDIUM (P2)
- **Reachability**: `LEGACY` / `DSDV`
- **V385_Status**: `PARTIALLY_FIXED_IN_V385` (V385 thêm `_obstacle3_v385` với padding `(1,1,1)` và sắp xếp theo `edge2` nhưng **chỉ bật** khi `neighbor82_v377=True`)
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:24-77, 157`
- **Evidence**:
  Dòng 157: `kernel = _obstacle3_v385 if getattr(p,'neighbor82_v377',False) else _obstacle3_v332`. Toàn bộ các thí nghiệm DSDV / baseline so sánh (`neighbor82_v377=False`) vẫn chạy `_obstacle3_v332` với `output[e,u,3*k..3*k+2] = 0.0` và sắp xếp theo khoảng cách tâm `d2` thay vì khoảng cách mép `edge2`.
- **Root Cause**:
  Bản vá V385 cô lập sửa lỗi chỉ cho nhánh `neighbor82_v377`, tạo ra sự bất công bằng trực tiếp (apples-to-oranges) khi so sánh hiệu năng tránh vật cản giữa Neighbor82 (không aliasing, sắp xếp theo mép) và baseline DSDV (bị aliasing `(0,0,0)`, sắp xếp theo tâm)!
- **Impact**:
  Làm lệch tính công bằng thực nghiệm khi đối chiếu Neighbor82 với các baseline DSDV trong cùng bài báo: DSDV vẫn chịu lỗi mù khi UAV nằm trong tâm tòa nhà (`edge_dist=0, dx=0, dy=0`).
- **Repro/Proof**:
  Với `neighbor82_v377=False`, UAV tại tâm tòa nhà `(cx, cy)` tạo `(0.0, 0.0, 0.0)` trùng hệt slot trống; còn `neighbor82_v377=True` phân biệt rõ `(0.0, 0.0, 0.0)` vs slot trống `(1.0, 1.0, 1.0)`.

---

### [W5-B-14] `DSCorrelationMitigator` Tách Rời Hoàn Toàn Khỏi Warp Runtime & `cooldown_steps=0` Gây Bùng Nổ False Confirmation
- **Severity**: MEDIUM (P2)
- **Reachability**: `SHARED_CORE`
- **V385_Status**: `UNFIXED_IN_V385`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/belief/ds_correlation_mitigation.py:55-153`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:82`
- **Evidence**:
  `ds_correlation_mitigation.py` vẫn không được import trong bất kỳ module `gpu/` hay `scripts/gpu/` nào; `sensor_revisit_cooldown_steps` vẫn mặc định `0` (`raw_iid`).
- **Root Cause**:
  Chưa tích hợp cơ chế giảm trọng số AR(1) / cooldown / multi-UAV gate vào kernel cảm biến Warp.
- **Impact**:
  Các phép đo lặp liên tiếp trên cùng ô bởi 1 UAV bị coi là độc lập tuyệt đối; với `pf=0.1, mf=0.8, confirm_th=0.95`, chỉ 2 FP là tạo ngay xác nhận giả $m(F)=0.96$.
- **Repro/Proof**:
  `(p=2, n=0) => m(F) = 0.9600 >= 0.95` trong 2 giây liên tiếp với `cooldown_steps=0`.

---

### [W5-B-15] Phân Kỳ CPU vs. GPU (`observations.py` + `transition.py` vs. Warp) & Lỗ Hổng POMDP Oracle Pin Đồng Đội
- **Severity**: HIGH (P1)
- **Reachability**: `LEGACY` / `SHARED_CORE`
- **V385_Status**: `UNFIXED_IN_V385`
- **File:Line**:
  - `research/zhang_xue/src/zhang_xue/environment/observations.py:120, 129, 153`
  - `research/zhang_xue/src/zhang_xue/environment/transition.py:109-190`
- **Evidence**:
  1. **Oracle pin đồng đội (`observations.py:129`)**: `(self.cfg.compact3_decentralized_peer_select or self.battery_j[p_id] > 0.0)` rò rỉ trạng thái pin tức thời của UAV khác vào action mask khi `compact3_decentralized_peer_select=False`.
  2. **Thiếu kiểm tra bão hòa cửa sổ E2E ACK** trong mask (`observations.py`) so với `inject_v67.py:96-105`.
  3. **Thiếu guard `sent_at > now`** trong `_hello_peer_features` (`observations.py:153`).
  4. **Đảo thứ tự tính thưởng & thiếu V284/V288**: `transition.py:109-190` tính GCS TP/FP/AoI trước chuyển động/cảm biến (ngược với `mission_v80.py:353-374`) và hoàn toàn thiếu `apply_zhang_reward_v288` + `_zhang_penalty_v284`.
- **Root Cause**:
  Môi trường CPU tham chiếu chưa được đồng bộ với các thay đổi Warp từ V284 đến V385.
- **Impact**:
  Mất CPU/GPU parity về cả observation, action mask lẫn reward; vi phạm POMDP privacy ở mode legacy CPU.
- **Repro/Proof**:
  Kiểm chứng trực tiếp bằng `grep` trên V385 SOURCE: dòng `observations.py:129` vẫn đọc trực tiếp `self.battery_j[p_id] > 0.0`.

---

### [W5-B-16] Sai Lệch Tổng Hợp KPI Trong `dual_fidelity_eval.py`: Trung Bình Trọng Số P95, Lỗi Mẫu Số `w_sum`, Và `confirmation_precision_pct > 100%`
- **Severity**: HIGH (P1)
- **Reachability**: `LEGACY`
- **V385_Status**: `UNFIXED_IN_V385`
- **File:Line**:
  - `uav_network/experiments/dual_fidelity_eval.py:67-79, 90`
- **Evidence**:
  Dòng 75–78 và 90 không thay đổi trong V385:
  - Tính trung bình có trọng số của các `p95_aoi_s` từng episode (sai về bản chất toán học của phân vị).
  - `p95_vals` lọc `if e.p95_aoi_s is not None` nhưng vẫn chia cho `w_sum` (gồm cả các tập có `p95_aoi_s is None`), gây tụt P95 giả tạo.
  - `confirmation_precision_pct = _safe_ratio(tot_disc, total_reported, 100.0)` có thể vượt quá `100%` khi `tot_disc > total_reported`.
- **Root Cause**:
  Chưa tách trọng số `w_p95_sum` riêng cho các tập có `p95_aoi_s`, chưa chặn ước lượng P95 khi thiếu `aoi_samples_s`, và nhầm mẫu số precision.
- **Impact**:
  Sai lệch nghiêm trọng các chỉ số đuôi AoI và độ chính xác báo cáo trong bộ công cụ đánh giá Q1.
- **Repro/Proof**:
  Ep1 (`targets_delivered=10, p95=12.0`) + Ep2 (`targets_delivered=10, p95=None`) $\Rightarrow$ `p95_aoi = 120/20 = 6.00 s` (giảm **-50%** so với P95 thật `12.0 s`).

---

### [W5-B-17] Hardcode `num_uavs=6` & `num_targets=15` Trong `episode_metrics_v87.py` Và `v177_model_metrics.py`
- **Severity**: MEDIUM (P2)
- **Reachability**: `LEGACY` / `SHARED_CORE`
- **V385_Status**: `UNFIXED_IN_V385`
- **File:Line**:
  - `scripts/gpu/episode_metrics_v87.py:213` (`ids = torch.arange(6, device=gen.device)`)
  - `scripts/gpu/v177_model_metrics.py:16, 30, 92, 98` (`full15_success`, `v <= 15`)
- **Evidence**:
  Cả hai file vẫn giữ nguyên hằng số cứng `6` UAV và `15` mục tiêu trong V385.
- **Root Cause**:
  Không đọc động `world.params.num_uavs` / `tracker.num_targets`.
- **Impact**:
  Ném `ValueError` ngay khi chạy kịch bản 30 hoặc 40 mục tiêu (đã được hỗ trợ trong `mission_v79_parameters.py:76`) hoặc khi thay đổi số lượng UAV.
- **Repro/Proof**:
  Với `num_targets=30`, `CompletedEpisodeTracker` tạo key `full30_success`; `v177_model_metrics.py:86-88` tìm `full15_success` sẽ lập tức crash với `ValueError`.

---

## 3. Xác Nhận Các Bản Vá V383–V385 Đã Đóng Đúng (Không Báo Động Giả)

Qua kiểm tra trực tiếp mã nguồn V385, xác nhận **5 lỗi từ V382 đã được vá thực sự** trên đường chạy chính (và không bị báo lỗi nhầm ở trên):
1. **`mission_v79_ds.py:32-40`**: Đã thêm guard `certain_true = p > 0.0 and logmf < -1.0e30` và `certain_false = n > 0.0 and logme < -1.0e30` trước phép nhân `p * logmf`, xử lý dứt điểm lỗi `NaN` khi `mf==1.0`/`me==1.0` và đồng bộ fallback vacuous `(0,0,1)` khi xung đột tuyệt đối với CPU.
2. **`train_joint_radio_v345.py:30-50` + `train_one_hop_power_v365.py:203,319`**: Đã thêm `_normalize_prior_power_v385(power, max_power_w)` và truyền `max_power_w=max_learned_power_w` ở cả `obs` và `next_obs`, khắc phục lỗi nén dải `[-1.0, -0.6842]` trên đường chạy `train_one_hop_power_v365.py`.
3. **`train_one_hop_power_v365.py:304-305`**: Đã tách `retired_j = step_retired_writeoff_j` khỏi `propulsion_j = drain - retired_j - (...)`, chấm dứt việc quy pin dư khi retire thành năng lượng bay.
4. **`train_joint_radio_v345.py:87-90` + `train_one_hop_power_v365.py:361`**: Đã truyền `failed=wp.to_torch(world.buffers['failed'])` để xóa trắng phần thưởng `shaping` trên các bước `safety_failed`.
5. **`zhang_no_shield_v284.py:98-106` & `zhang_obstacle3_v332.py:81-137`**: Đã sửa `_zhang_penalty_v284` thành chỉ báo nhị phân mỗi UAV (`break`) và thêm `_obstacle3_v385` với padding `(1,1,1)` + sắp xếp theo `edge2` cho riêng nhánh `neighbor82_v377=True` (các phần bỏ sót ở nhánh swept và DSDV đã được ghi nhận riêng ở `W5-B-10` và `W5-B-13`).
