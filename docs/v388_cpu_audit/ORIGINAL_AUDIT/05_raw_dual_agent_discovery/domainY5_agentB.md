# BÁO CÁO KIỂM TOÁN ĐỘC LẬP V387 — DOMAIN Y5 (AGENT B)
## DS Evidence Theory, AoI, UQ8.8, Reward Formulation, Telemetry & CPU/GPU Parity

- **Phiên bản kiểm toán:** V387 (`V387_FULL_SOURCE_97_ISSUE_CPU_EVIDENCE_20261210/SOURCE`, READ-ONLY)
- **Vai trò:** Discovery Agent B (Độc lập — không đọc báo cáo của Agent A)
- **Tài liệu chuẩn đối chiếu:**
  - **Xue et al. (2026)**, *Electronics* 15(9):1875 (`electronics-15-01875.pdf`): Eq. (6)–(7) hợp nhất DS, Eq. (8) chỉ số tươi mới $\theta^k_t$, Eq. (9) suy giảm hàm mũ theo AoI trên khối lượng xác suất $\psi(t, t_s) = \exp(-\eta(t - t_s))$, Eq. (10) suy giảm toàn cục $\gamma$, Eq. (11)–(12) xác nhận mục tiêu & gỡ bỏ mục tiêu ($\pi_1 \leftarrow 0, \pi_0 \leftarrow 1, \pi_\phi \leftarrow 0$), Eq. (14)–(15) thưởng tăng thông tin chứng cứ $r^e_t$ và điều chuẩn độ tươi $r^\theta_t$.
  - **Zhang et al. (2024)**, *IEEE T-IV* 9(2):3827–3842 (`Enhancing_Multi-UAV_Reconnaissance_and_Search_Through_Double_Critic_DDPG_With_Belief_Probability_Maps.pdf`): Eq. (16) hợp nhất cực đại theo thành phần $N^t_{x,y}(+) = \max_i N^{i,t}_{x,y}(+), N^t_{x,y}(-) = \max_i N^{i,t}_{x,y}(-)$, Eq. (17) bản đồ xác suất niềm tin DS, Eq. (26) không gian quan sát cục bộ, Eq. (27)–(32) hàm thưởng nhận thức $r_{1,t}$, phát hiện $r_{2,t}$, và phạt va chạm/biên ($\omega_1=30, \omega_2=10, \omega_3=30, \omega_4=20, m_f=m_e=0.8, \tau=0.95$).

---

## TÓM TẮT ĐIỀU HÀNH & ĐỐI CHIẾU CÁC BẢN VÁ V387

### 1. Các hạng mục V386 đã được V387 vá đạt yêu cầu (xác minh độc lập)
| Mã V386 | Hạng mục đã vá trên V387 | Bằng chứng mã nguồn V387 | Lưu ý tồn dư |
| :--- | :--- | :--- | :--- |
| `X5-C07` (lõi) | Loại bỏ pha loãng `P_MIN=0.025 W` của UAV đã chết khỏi `mean_p_hello_w`/`mean_p_data_w` | `scripts/gpu/one_hop_metrics_v387.py:6-17` (`powered_sample_v387`, `mean_active_power_v387`); `train_one_hop_power_v365.py:270-274, 449-450` | Phát sinh rủi ro `TypeError` khi `power_active_samples == 0` (`Y5-B-03`); `active_uav_seconds` vẫn thiếu `* dt_s` |
| `X5-C04` (Neighbor82) | Phân bổ pro-rata `funded_fraction` trong `funded_idle_baseline_v386`, không hoàn lại phần phụ trội giải mã `(rx_w - idle_w)` khi cạn pin | `scripts/gpu/one_hop_energy_ledger_v386.py:73-85` | Đường chạy đối chứng `train_joint_radio_v345.py:189-190` vẫn không truyền `radio_idle_baseline_j` (`Y5-B-14`) |
| `X5-C03` (telemetry) | Sửa ghi nhầm `r2` vào `components[e, 1]` (ô thưởng giao nhận GCS) | `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:124` (`components[e, 0] += r1 + r2`) | Lệch quy mô `15.19×` giữa thưởng đội toàn tri và thưởng thông tin GCS mới vẫn còn (`Y5-B-06`) |

### 2. Tổng hợp 19 phát hiện trên V387 (Domain Y5 — Agent B)
- **Tổng số phát hiện:** **19** (`Y5-B-01` – `Y5-B-19`)
  - **Phân loại nguyên nhân:** `16 CODE_BUG`, `2 RESEARCH_DESIGN`, `1 RESEARCH_DESIGN + CODE_BUG`
  - **Phân loại mức độ:** `2 CRITICAL`, `11 HIGH`, `6 MEDIUM`
  - **Phân loại trạng thái V387:** `3 NEW_IN_V387` (lỗi mới phát sinh hoặc mới lộ ra trong mã V387), `4 PARTIAL_FIX_V387`, `12 UNFIXED_IN_V387`

| Mã | Mức độ | Phân loại | Khả năng chạm tới | Trạng thái V387 | Mã V386 cũ | Tóm tắt ngắn |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Y5-B-01` | **HIGH** | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `NEW_IN_V387` | `X5-C01` | `gcs_information_gain_v387.py` thiếu guard `failed[e]`, cộng thưởng cả world thất bại vào `gcs_info_gain_v387` và cứng `400` ô |
| `Y5-B-02` | **HIGH** | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `NEW_IN_V387` / `PARTIAL_FIX_V387` | `X5-C18` | `train_one_hop_power_v365.py:462` vẫn đọc `neighbor82_gcs_metrics` sau `auto_reset_gpu()`; `one_hop_metrics_v387.py:49` làm sai `delivered_delay_ms_total` khi có `cohort_invalid` |
| `Y5-B-03` | **MEDIUM** | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `NEW_IN_V387` | `X5-C07` | `mean_active_power_v387` trả `None` khi `active_samples==0` gây `TypeError` ở các script so sánh; `active_uav_seconds` (`:311`) thiếu `* dt_s` |
| `Y5-B-04` | **CRITICAL** | `CODE_BUG` | `SHARED_CORE` | `PARTIAL_FIX_V387` | `X5-C01` | Hover/Gossip count-farming vô hạn (`gcs_max_gain_v364`/`peer_max_gain_v364`) chỉ tắt trên Neighbor82, vẫn mở trên DSDV/HELLO90/HELLO110 & V345 |
| `Y5-B-05` | **CRITICAL** | `CODE_BUG` | `SHARED_CORE` | `PARTIAL_FIX_V387` | `X5-C02` | `zhang_once_per_cell_v387` mặc định `False` trên DSDV/HELLO90/HELLO110/V345, để hở dao động $r_2$ vô hạn |
| `Y5-B-06` | **HIGH** | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | `PARTIAL_FIX_V387` | `X5-C03` | Thưởng đội toàn tri $r_1+r_2$ (`+12,150`) áp đảo `15.19×` trần thưởng GCS mới (`+800`), trong khi `peer_novel=0` triệt tiêu tín hiệu relay |
| `Y5-B-07` | **HIGH** | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V387` | `X5-C05` | `mission_v288.py:66-68` và `gcs_information_gain_v387.py:33-37` thiếu `wp.exp(-eta*age)` khi `static_raw_count==0`; `mac_delivery_v383.py:196-203` cộng thẳng UQ8.8 phóng đại `256×` |
| `Y5-B-08` | **HIGH** | `RESEARCH_DESIGN + CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | `X5-C08` | Neighbor82 khóa cứng `ds_aoi_eta=0.0` (tắt Xue Eq. 8–10); `_fuse_uq88_v364` suy giảm trên count thay vì mass (lệch `2.28×`); `mission_v79.py:146` cứng `aoi_ewma=True` |
| `Y5-B-09` | **HIGH** | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | `X5-C06` | `one_hop_episode_metrics_v383.py:26, 30` vẫn đọc `gcs_tp`/`gcs_fp_ever` latched thay vì `gcs_tp_active`/`gcs_fp` và không tách `mission_return`/AoI |
| `Y5-B-10` | **HIGH** | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | `X5-C11` | `metrics_v313.py:76-77` bỏ qua fail-closed `control_lost > 0` trên Neighbor82 và bỏ sót `v383_control_lost_total` qua reset |
| `Y5-B-11` | **HIGH** | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | `X5-C09` | `mission_v79_reset_obs.py:216, 238`: bão hòa `obs[11]` tại `16.7%` bộ đệm Data-Mule và chia sai mẫu số `obs[13]` (`rcount / 7.0`) |
| `Y5-B-12` | **HIGH** | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V387` | `X5-C12` | `ds_correlation_mitigation.py` tách rời hoàn toàn khỏi Warp runtime; 2 báo giả liên tiếp đẩy $m(F)=0.9600 \ge 0.95$ |
| `Y5-B-13` | **HIGH** | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V387` | `X5-C13` | `_extra_swept_penalty_v306` (`zhang_no_shield_v284.py:183-210`) vẫn phạt bậc hai $O(N^2)$ (`-900.0` thay vì `-180.0`) trái Zhang Eq. (30) |
| `Y5-B-14` | **MEDIUM** | `CODE_BUG` | `SHARED_CORE` | `PARTIAL_FIX_V387` | `X5-C04` | `train_joint_radio_v345.py:189-190` vẫn không truyền `radio_idle_baseline_j`, giữ nguyên phạt năng lượng IDLE khuyến khích chết sớm |
| `Y5-B-15` | **HIGH** | `CODE_BUG` | `SHARED_CORE` | `UNFIXED_IN_V387` | `X5-C14` | Cụm lỗi thực nghiệm trong `dual_fidelity_eval.py:41, 75-78, 90, 94` và `source_workload_v330.py:125` |
| `Y5-B-16` | **HIGH** | `CODE_BUG` | `LEGACY` | `UNFIXED_IN_V387` | `X5-C15` | Phân kỳ CPU vs GPU và rò rỉ Dec-POMDP (`observations.py:18, 33, 125-129`; `delivery.py:86-92`) |
| `Y5-B-17` | **MEDIUM** | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | `X5-C16` | `prior_hello`/`prior_data` reset cứng tại `POWER_REF=0.1 W` bị cắt ngọn `+1.0` khi `max_learned_power_w < 0.1 W` |
| `Y5-B-18` | **MEDIUM** | `CODE_BUG` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | `X5-C17` | `_obstacle3_v385` chỉ bật cho Neighbor82, giữ zero-padding aliasing `(0,0,0)` và sắp xếp theo `d2` ở nhánh DSDV/HELLO90/110 |
| `Y5-B-19` | **MEDIUM** | `RESEARCH_DESIGN` | `ACTIVE_NEIGHBOR82` | `UNFIXED_IN_V387` | `X5-C10` | Actor 88D/89D/90D chỉ thấy 1 ô DS `50 m × 50 m` (`0.25%` bản đồ), thiếu gradient không gian so với Zhang Eq. (26) |

---

## CHI TIẾT CÁC PHÁT HIỆN (DOMAIN Y5 — AGENT B)

### [Y5-B-01] `gcs_information_gain_v387.py` thiếu guard `failed[e]`, cộng thưởng cả world thất bại vào `gcs_info_gain_v387` và hardcode `400` ô
- **Severity:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `NEW_IN_V387`
- **Prior_V386_ID:** `X5-C01` (lỗi mới phát sinh trong bản vá V387)
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `scripts/gpu/gcs_information_gain_v387.py:26-48, 56-59`
  - `scripts/gpu/train_one_hop_power_v365.py:345-356, 451`
  - `scripts/gpu/one_hop_world_v365.py:146-147, 153`
- **Evidence (Trích dẫn mã V387):**
```python
# scripts/gpu/gcs_information_gain_v387.py:26-48
@wp.kernel
def update_gcs_info_v387(
    s: NetworkBuffersV67, d: SimDimsV67,
    min_u: wp.array2d(dtype=wp.float32), delta: wp.array2d(dtype=wp.float32),
    logmf: float, logme: float, raw_count: int, zhang_max: int,
):
    e, c = wp.tid()
    p = float(0.0); n = float(0.0)
    ...
    u = _ds_v79(p, n, logmf, logme)[2]
    was = min_u[e, c]
    now = wp.min(was, u)
    min_u[e, c] = now
    delta[e, c] = wp.max(0.0, was - now)
```
```python
# scripts/gpu/train_one_hop_power_v365.py:345-356, 451
novel=(gcs_information_gain_v387(world) if world.params.network_information_gain_reward_v387
       else torch.as_tensor(delta_gcs_max,dtype=torch.float32))
peer_novel=(torch.zeros_like(novel) if world.params.network_information_gain_reward_v387
            else torch.as_tensor(delta_peer_max,dtype=torch.float32))
if world.params.network_information_gain_reward_v387:
    sum_fields['gcs_info_gain_v387']+=float(novel.sum())
reward=_reward_from_novel_gcs_evidence_v362(
    mission,novel,peer_novel,radio_energy,tries,failed=failed,
    radio_idle_baseline_j=idle_baseline)
...
'gcs_information_bonus':2.0*(sum_fields['gcs_info_gain_v387'] if world.params.network_information_gain_reward_v387 else sum_fields['gcs_max_count_gain']),
```
- **Root Cause:**
  1. Khác với `_reward_v79` (`mission_v79_kernels.py:516-520`) và `_reward_from_novel_gcs_evidence_v362` (`train_joint_radio_v345.py:87-89`, nơi đặt `shaping = 0` khi `failed != 0`), kernel `update_gcs_info_v387` không nhận mảng `failed` hay `done` nên vẫn tính `delta[e, c] > 0` và đột biến `min_u[e, c]` trên các world đã thất bại an toàn trong bước đó.
  2. Ngay sau đó, `train_one_hop_power_v365.py:350` cộng vô điều kiện `float(novel.sum())` vào `sum_fields['gcs_info_gain_v387']` **trước khi** `_reward_from_novel_gcs_evidence_v362` triệt tiêu shaping cho `failed != 0`. Do đó, báo cáo `gcs_information_bonus` (`:451`) bị lệch dương so với phần thưởng thực sự đưa vào replay buffer.
  3. Ngoài ra, cả `gcs_information_gain_v387.py:56` và `one_hop_world_v365.py:146-147, 153` đều hardcode hằng số `400` thay vì dùng `NUM_CELLS` / `world.network.dims.num_cells`.
- **Impact:** Sai lệch sổ sách kế toán phần thưởng (`gcs_information_bonus` báo lớn hơn thưởng thực tế trả cho agent khi có world bị va chạm/hỏng an toàn cùng bước có gói tin đến GCS); nếu mở rộng kích thước lưới khỏi `20×20` sẽ sai lệch/tràn chỉ số âm thầm.
- **Repro / Proof:** Giả sử world `e=0` va chạm tòa nhà (`failed[0]=1`) tại bước `t`, nhưng một gói DATA gửi trước đó đến GCS trong cùng bước và giảm $m(U)$ ở 1 ô từ $1.0 \to 0.2$ ($\Delta = 0.8$). Khi đó `novel[0] = 0.8`: replay nhận `shaping = 0.0`, nhưng `sum_fields['gcs_info_gain_v387']` cộng `+0.8` và `gcs_information_bonus` báo sai `+1.6`.

---

### [Y5-B-02] `train_one_hop_power_v365.py:462` vẫn đọc `neighbor82_gcs_metrics` sau `world.auto_reset_gpu()` và `one_hop_metrics_v387.py:49` làm sai `delivered_delay_ms_total` khi có `cohort_invalid`
- **Severity:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `NEW_IN_V387` / `PARTIAL_FIX_V387`
- **Prior_V386_ID:** `X5-C18`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `scripts/gpu/train_one_hop_power_v365.py:388-391, 460-462`
  - `scripts/gpu/one_hop_metrics_v387.py:29-56`
  - `research/zhang_xue/src/zhang_xue/gpu/metrics_v312.py:35-69`
- **Evidence (Trích dẫn mã V387):**
```python
# scripts/gpu/train_one_hop_power_v365.py:388-391, 460-462
        if bool(done.any()):
            if neighbor82_v377:
                sum_fields['neighbor82_completed_gcs_v387']=accumulate_neighbor82_completed_v387(
                    world.network,done,sum_fields['neighbor82_completed_gcs_v387'])
            world.auto_reset_gpu()
...
    if neighbor82_v377:
        from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381
        ...
        result['neighbor82_gcs_metrics']=read_neighbor82_gcs_metrics_v381(world.network)
```
```python
# scripts/gpu/one_hop_metrics_v387.py:42-56
        out['delivered_to_gcs']+=d
        out['gcs_delivered_wire_bits']+=int(x['gcs_delivered_wire_bits'])
        out['hello_generated']+=int(x['hello_generated'])
        out['active_unmatured_cohorts_at_done']+=int(x['active_unmatured_cohorts_in_ring'])
        out['invalid_episodes']+=int(bool(x['cohort_invalid']))
        if x['mean_e2e_delay_ms'] is not None:
            out['delivered_delay_ms_total']+=float(x['mean_e2e_delay_ms'])*d
    off,d,inv=out['generated_to_gcs'],out['delivered_to_gcs'],out['invalid_episodes']
    out['pdr_percent_completed']=(None if inv or off<=0 else float(100.*d/off))
    out['mean_e2e_delay_ms']=(None if inv or d<=0 else float(out['delivered_delay_ms_total']/d))
```
- **Root Cause:**
  1. V387 bổ sung trường mới `neighbor82_completed_gcs_v387` lưu trước khi reset (`:388-389`), nhưng **giữ nguyên** dòng `:462` gọi `read_neighbor82_gcs_metrics_v381(world.network)` ở cuối vòng lặp **sau khi** `world.auto_reset_gpu()` (`:390`) đã xóa sạch các bộ đếm `pdr_gcs_offered`/`pdr_gcs_received` của mọi world vừa kết thúc. Bất kỳ kịch bản phân tích nào đọc khóa gốc `result['neighbor82_gcs_metrics']` vẫn nhận toàn `0` và `pdr_percent_at_cutoff = None` cho các terminal worlds.
  2. Trong hàm mới `accumulate_neighbor82_completed_v387` (`one_hop_metrics_v387.py:42-50`), khi một tập có `cohort_invalid=True`, `metrics_v312.py:62` trả `x['mean_e2e_delay_ms'] = None`. Dòng 49 bỏ qua cộng `delivered_delay_ms_total`, nhưng dòng 42 vẫn cộng `d` vào `delivered_to_gcs`. Mặc dù `mean_e2e_delay_ms` được che thành `None` khi `inv > 0`, trường xuất thô `delivered_delay_ms_total` đã bị sai lệch so với `delivered_to_gcs` (không có cờ tách hoặc không đặt `None`).
- **Impact:** Khóa `neighbor82_gcs_metrics` trên V387 vẫn bị mất dữ liệu hoàn toàn ở các bước cuối episode; còn trường tổng hợp `delivered_delay_ms_total` trong `neighbor82_completed_gcs_v387` không nhất quán với `delivered_to_gcs` khi có tập bị tràn cohort ring.
- **Repro / Proof:** Nếu tập 1 hợp lệ giao `d=10` gói với độ trễ `20 ms` (`total=200 ms`) và tập 2 bị `cohort_invalid=True` giao `d=10` gói (`mean_e2e_delay_ms=None`), đầu ra báo `delivered_to_gcs=20` nhưng `delivered_delay_ms_total=200.0` (chỉ đại diện 10 gói hợp lệ).

---

### [Y5-B-03] `mean_active_power_v387` trả về `None` gây `TypeError` ở các script so sánh, và `active_uav_seconds` (`train_one_hop_power_v365.py:311`) vẫn thiếu nhân `dt_s`
- **Severity:** `MEDIUM`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `NEW_IN_V387`
- **Prior_V386_ID:** `X5-C07`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `scripts/gpu/one_hop_metrics_v387.py:15-17`
  - `scripts/gpu/train_one_hop_power_v365.py:311, 449-450`
  - `scripts/gpu/compare_rf100_learner_v375.py:55-66`
  - `scripts/gpu/compare_neighbor82_power_v377.py:98-99, 140-141`
  - `scripts/gpu/train_localobs_v376.py:96`
- **Evidence (Trích dẫn mã V387):**
```python
# scripts/gpu/one_hop_metrics_v387.py:15-17
def mean_active_power_v387(power_sum:float,active_samples:int)->float|None:
    if active_samples<=0:return None
    return float(power_sum/active_samples)
```
```python
# scripts/gpu/train_one_hop_power_v365.py:311
sum_fields['active_uav_seconds']+=int((battery_pre>0).sum())
```
```python
# scripts/gpu/compare_rf100_learner_v375.py:55-63
    for k in NUMERICAL_FIELDS:
        if not math.isfinite(float(r[k])):
            raise RuntimeError(f'Non-finite {k}')
    ...
    if mode=='fixed_hello_learn_data' and abs(r['mean_p_hello_w']-CAP)>1e-6:
```
- **Root Cause:**
  1. `mean_active_power_v387` đổi kiểu trả về của `mean_p_hello_w`/`mean_p_data_w` sang `float | None`, nhưng không một script tiêu thụ nào (`compare_rf100_learner_v375.py:56,63`, `compare_neighbor82_power_v377.py:98,140`, `train_localobs_v376.py:96`) xử lý trường hợp `None` — sẽ văng `TypeError: float() argument must be a string or a real number, not 'NoneType'` ngay khi `power_active_samples == 0`.
  2. Dòng `311` trong `train_one_hop_power_v365.py` vẫn cộng số UAV sống `int((battery_pre>0).sum())` mà không nhân `* float(world.params.dt_s)`, khiến đại lượng mang tên `active_uav_seconds` thực chất là `active_uav_steps` (sai đơn vị vật lý khi `dt_s != 1.0`).
- **Impact:** Gãy hợp đồng kiểu dữ liệu trên biên cạn pin toàn đội và sai lệch thứ nguyên thời gian nếu thay đổi bước thời gian mô phỏng `dt_s`.

---

### [Y5-B-04] Hover Count-Farming & 5× Peer Gossip-Farming vô hạn chỉ tắt trên Neighbor82, vẫn mở toang trên DSDV / HELLO90 / HELLO110 và `train_joint_radio_v345.py`
- **Severity:** `CRITICAL`
- **Reachability:** `SHARED_CORE`
- **V387_Status:** `PARTIAL_FIX_V387`
- **Prior_V386_ID:** `X5-C01`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:181-203`
  - `scripts/gpu/train_one_hop_power_v365.py:141, 345-351`
  - `scripts/gpu/train_joint_radio_v345.py:172-190`
- **Evidence (Trích dẫn mã V387):**
```python
# research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:196-203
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
# scripts/gpu/train_one_hop_power_v365.py:141, 345-348
network_information_gain_reward_v387=neighbor82_v377,
...
novel=(gcs_information_gain_v387(world) if world.params.network_information_gain_reward_v387
       else torch.as_tensor(delta_gcs_max,dtype=torch.float32))
peer_novel=(torch.zeros_like(novel) if world.params.network_information_gain_reward_v387
            else torch.as_tensor(delta_peer_max,dtype=torch.float32))
```
- **Root Cause:** Bản vá `gcs_information_gain_v387` chỉ được bật khi `neighbor82_v377=True`. Mọi cấu hình đối chứng (`HELLO90`, `HELLO110`, `DSDV`) trong `train_one_hop_power_v365.py` và toàn bộ `train_joint_radio_v345.py` vẫn thưởng tuyến tính `+2.0 * delta_gcs_max + 0.2 * delta_peer_max` trên số đếm thô `np_v`/`nn_v` không giới hạn trên. Do `static_raw_count=True` và không có `sensor_revisit_cooldown`, một UAV đứng yên (hover) tại một vị trí quét ~11 ô mỗi bước làm tăng `gain_counts` thêm `+11/step` vô hạn.
- **Impact:** Trên mọi baseline không phải Neighbor82, chính sách tối ưu hóa toán học vẫn là đứng yên gần GCS và phát liên tục cho GCS + 5 peer, thu lợi bất chính:
  - 1 UAV gửi GCS: $11 \times 2.0 = +22.0/\text{step}$ ($\approx +22{,}000$/episode 1000 bước), cộng thêm 5 peer: $5 \times 11 \times 0.2 = +11.0/\text{step}$ $\Rightarrow +33.0/\text{step}$ (thậm chí `+36.0/step` khi FoV bao 12 ô), hoàn toàn phá vỡ tính công bằng khi so sánh ablation Neighbor82 (bị chặn trần `+800`) với HELLO90/HELLO110/DSDV (không bị chặn trần!).
- **Repro / Proof:** Trong `train_one_hop_power_v365.py`, so sánh 2 nhánh `neighbor82_v377=True` vs `False`: nhánh `True` có trần thưởng thông tin GCS $\le 2.0 \times 400 = 800.0$, trong khi nhánh `False` tăng tuyến tính $O(T)$ không biên.

---

### [Y5-B-05] `zhang_once_per_cell_v387` mặc định `False` trên DSDV / HELLO90 / HELLO110 / V345, để hở Discovery Oscillation Farming $r_2$
- **Severity:** `CRITICAL`
- **Reachability:** `SHARED_CORE`
- **V387_Status:** `PARTIAL_FIX_V387`
- **Prior_V386_ID:** `X5-C02`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:56, 84-88, 135`
  - `scripts/gpu/one_hop_world_v365.py:209-212`
  - `scripts/gpu/train_one_hop_power_v365.py:142`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:26`
- **Evidence (Trích dẫn mã V387):**
```python
# research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:81-88
currently_above = m[0] >= confirm
if currently_above and was_above[e, c] == wp.uint8(0):
    crossed[e, c] = wp.uint8(1)
if once_per_cell != 0:
    if currently_above:
        was_above[e, c] = wp.uint8(1)
else:
    was_above[e, c] = wp.uint8(1) if currently_above else wp.uint8(0)
```
```python
# scripts/gpu/one_hop_world_v365.py:209-212
if zhang_once_per_cell_v387 is None:
    zhang_once_per_cell_v387=False
```
- **Root Cause:** V387 đã sửa đúng lỗi dao động `was_above` bằng latch vĩnh viễn khi `once_per_cell != 0`, nhưng chỉ bật cờ này khi `neighbor82_v377=True` (`train_one_hop_power_v365.py:142`). Mọi đường chạy DSDV/HELLO90/HELLO110/V345 (`RadioListenWorldV345`) đều giữ `zhang_once_per_cell_v387=False`. Khi `was_above` bị reset về `0` mỗi khi $m(F)$ tụt dưới $\tau=0.95$, cùng một ô có thể kích hoạt thưởng $r_2 = +\omega_2 = +10.0$ lặp lại vô hạn lần!
  - *Đối chiếu bài báo:* Zhang (2024) Eq. (28) viết $r_{2,t} = \omega_2 \sum \mathbb{1}[m^t(F) \ge \tau \land m^{t-1}(F) < \tau]$ (không có `truth[e,c]`), nhưng trong bài báo Zhang không cố tình khai thác dao động giả; còn Xue (2026) Eq. (11)–(12) giải quyết triệt để bằng cách xác nhận mục tiêu khi $\Phi(r^k_t)=0$ và **gỡ bỏ mục tiêu khỏi bản đồ** ($\pi_1 \leftarrow 0, \pi_0 \leftarrow 1, \pi_\phi \leftarrow 0$) nên không thể nhận thưởng lặp.
- **Impact & Proof:** Với $m_f = m_e = 0.80, \tau = 0.95$, chuỗi quan sát $(N_+, N_-)$ có nhiễu:
  - $(2,0) \Rightarrow m(F) = 0.960000 \ge 0.95$ (**+10**)
  - $(2,1) \Rightarrow m(F) = 0.827586 < 0.95$ (reset `was_above=0`)
  - $(3,1) \Rightarrow m(F) = 0.961240 \ge 0.95$ (**+10 lần 2**)
  - $(3,2) \Rightarrow m(F) = 0.832215 < 0.95$ (reset `was_above=0`)
  - $(4,2) \Rightarrow m(F) = 0.961479 \ge 0.95$ (**+10 lần 3**)
  $\Rightarrow$ Phá hủy hoàn toàn tính so sánh công bằng giữa Neighbor82 (đã latch) và các baseline DSDV/HELLO90/110 (chưa latch).

---

### [Y5-B-06] Thưởng đội toàn tri $r_1+r_2$ trong `mission_v288.py` áp đảo gấp `15.19×` trần thưởng thông tin GCS mới, trong khi `peer_novel=0` triệt tiêu tín hiệu relay 2-hop
- **Severity:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `PARTIAL_FIX_V387`
- **Prior_V386_ID:** `X5-C03`
- **Bug_Class:** `RESEARCH_DESIGN`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:64-75, 119, 124`
  - `scripts/gpu/radio_listen_world_v345.py:72, 79`
  - `scripts/gpu/train_one_hop_power_v365.py:345-356`
  - `scripts/gpu/gcs_information_gain_v387.py:26-48`
- **Evidence (Trích dẫn mã V387):**
```python
# research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:119, 124
reward[e] += r1 + r2
components[e, 0] += r1 + r2
```
```python
# scripts/gpu/train_one_hop_power_v365.py:345-348
novel=(gcs_information_gain_v387(world) if world.params.network_information_gain_reward_v387
       else torch.as_tensor(delta_gcs_max,dtype=torch.float32))
peer_novel=(torch.zeros_like(novel) if world.params.network_information_gain_reward_v387
            else torch.as_tensor(delta_peer_max,dtype=torch.float32))
```
- **Root Cause:** Dù V387 đã sửa lỗi ghi nhầm telemetry `components[e, 1]` và thay thế count-farming bằng `gcs_information_gain_v387`, cấu trúc mục tiêu thưởng Neighbor82 vẫn tồn tại mất cân đối nghiêm trọng:
  1. `mission_v288.py` tính $r_1$ ($\omega_1=30.0$) và $r_2$ ($\omega_2=10.0$) trực tiếp trên sổ cái cục bộ của 6 UAV (`s.ledger_pos[e, u, u, c]`) mà **không cần bất kỳ gói 802.11b nào tới GCS**. Tổng trần thưởng không cần phát radio là:
     $$R_{\text{team,no-radio}}^{\max} = 400 \times 30.0 + 15 \times 10.0 = 12{,}150.0$$
  2. Trong khi đó, toàn bộ trần thưởng giao nhận thông tin tới GCS theo V387 là:
     $$R_{\text{GCS,V387}}^{\max} = 2.0 \times 400 = 800.0$$
     Tỷ lệ áp đảo là $12{,}150 / 800 = \mathbf{15.19\times}$!
  3. Đồng thời, `peer_novel` bị gán cứng bằng `0` (`:347-348`), xóa sạch mọi phần thưởng định hình trung gian cho việc truyền tiếp (peer relay) ở khoảng cách 2-hop; agent phải chịu ngay chi phí năng lượng TX (`-10.0 * avoidable_energy`) và phạt thử lại (`-0.02 * tries`) ở bước chuyển tiếp đầu tiên mà không nhận tín hiệu thưởng trực tiếp.
- **Impact:** Critic bị thống trị bởi tín hiệu bay quét không cần mạng (93.8% tổng thưởng tối đa), tạo nguy cơ mạnh cho chính sách "im lặng vô tuyến" (radio silence) nhằm tiết kiệm năng lượng TX và kéo dài thời gian bay quét cục bộ.

---

### [Y5-B-07] `mission_v288.py` và `gcs_information_gain_v387.py` đều thiếu `wp.exp(-eta * age)` khi `static_raw_count == 0`, còn `mac_delivery_v383.py` cộng thẳng UQ8.8 phóng đại `256×`
- **Severity:** `HIGH`
- **Reachability:** `SHARED_CORE`
- **V387_Status:** `UNFIXED_IN_V387`
- **Prior_V386_ID:** `X5-C05`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:65-68`
  - `scripts/gpu/gcs_information_gain_v387.py:33-37`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:156-203`
  - Đối chiếu chuẩn: `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:384-387`
- **Evidence (Trích dẫn mã V387):**
```python
# scripts/gpu/gcs_information_gain_v387.py:33-37 (Tương tự mission_v288.py:65-68)
factor = 1.0 if raw_count != 0 else (1.0 / 256.0)
for org in range(N_UAV):
    if s.ledger_gen[e, d.gcs_id, org, c] < 0:
        continue
    plus = float(s.ledger_pos[e, d.gcs_id, org, c]) * factor
    minus = float(s.ledger_neg[e, d.gcs_id, org, c]) * factor
```
```python
# research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:384-387
age = wp.max(0.0, float(t - int(net.ledger_gen[e, receiver, org, cid])))
weight = 1.0 if static_raw_count != 0 else wp.exp(-eta * age) * (1.0 / 256.0)
```
- **Root Cause:**
  1. Cả `mission_v288.py` (kế thừa từ V386) lẫn file mới viết ở V387 là `gcs_information_gain_v387.py` đều chỉ nhân `1.0 / 256.0` khi `raw_count == 0`, bỏ sót hoàn toàn hệ số suy giảm `wp.exp(-eta * age)` đang dùng trong `_fuse_uq88_v364` và `_reward_v79` (`mission_v79_kernels.py:385, 442`).
  2. Trong `mac_delivery_v383.py:196-203`, `gain_pos = wp.max(0, int(np_v) - prev_pmax)` cộng thẳng giá trị nguyên `uint16` của sổ cái vào `gcs_max_gain_v364`/`peer_max_gain_v364`. Khi chế độ UQ8.8 hoạt động (`static_raw_count=False`), 1 lần cảm biến được mã hóa bằng `256` đơn vị UQ8.8, làm `gain_counts` bị phóng đại gấp **256×**.
- **Impact & Proof:** Tại `static_raw_count=False, eta=0.02, age=100 s, N_+=3` (`m_f=0.80`):
  - `_fuse_uq88_v364` (có suy giảm AoI): $p = 3 e^{-2} = 0.4060 \Rightarrow m(F) = 0.479748, m(U) = 0.520252$.
  - `mission_v288.py` & `gcs_information_gain_v387.py` (thiếu `exp(-eta*age)`): $p = 3.0 \Rightarrow m(F) = 0.992000, m(U) = 0.008000$ — lệch niềm tin tới `+0.512` và lệch bất định tới `-0.512`!

---

### [Y5-B-08] Production Neighbor82 khóa cứng `ds_aoi_eta=0.0` (tắt Xue Eq. 8–10); công thức suy giảm của Warp lệch Xue Eq. (9) gấp `2.28×`; `mission_v79.py:146` cứng `aoi_ewma=True`
- **Severity:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `UNFIXED_IN_V387`
- **Prior_V386_ID:** `X5-C08`
- **Bug_Class:** `RESEARCH_DESIGN + CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py:15-16`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:146`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:384-394`
- **Evidence (Trích dẫn mã V387):**
```python
# research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py:15-16
if self.zhang_max_fusion_v364 and (not self.static_raw_count or self.ds_aoi_eta != 0.0):
    raise ValueError("V364 Zhang Eq16 MAX requires nondecaying raw cumulative DS sensor counts")
```
```python
# research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:146
aoi_ewma=True, aoi_eta=params.ds_aoi_eta,
```
- **Root Cause:**
  1. (`RESEARCH_DESIGN`) Ràng buộc `mission_v79_parameters.py:15-16` cấm hoàn toàn việc bật `ds_aoi_eta > 0` khi dùng `zhang_max_fusion_v364=True`, khiến toàn bộ đóng góp AoI-DS của Xue (2026) Eq. (8)–(10) bị vô hiệu hóa hoàn toàn trên production Neighbor82.
  2. (`CODE_BUG`) Ngay cả khi chạy chế độ `SUM` với `ds_aoi_eta > 0`, `_fuse_uq88_v364` áp dụng $\exp(-\eta \Delta t)$ vào **số đếm cảm biến** $(N_+, N_-)$ trước khi truyền vào hàm lũy thừa `_ds_v79`, trong khi **Xue (2026) Eq. (9)** áp dụng trực tiếp vào **khối lượng xác suất** $(\psi \hat{\pi}_1, \psi \hat{\pi}_0, 1 - \psi(\hat{\pi}_1 + \hat{\pi}_0))$.
  3. (`CODE_BUG`) `mission_v79.py:146` truyền cứng `aoi_ewma=True` vào `WarpCompressedRadioNetworkV67` ngay cả khi `static_raw_count=True`, khiến `mac_delivery_v383.py:156-162` đi vào nhánh ghi đè `if gen > old_g` thay vì nhánh lấy max theo từng chiều `pos`/`neg` (`:164-172`).
- **Impact & Proof:** Với $N_+=3, m_f=0.80, \eta=0.02, \Delta t=50\text{ s}$ ($\psi = e^{-1} = 0.367879$):
  - **Xue (2026) Eq. (9):** $\pi_1 = \psi \cdot 0.992 = \mathbf{0.364936}$.
  - **Warp `_fuse_uq88_v364`:** $p' = 3\psi = 1.1036 \Rightarrow m(F) = 1 - (0.2)^{1.1036} = \mathbf{0.830726}$ (phóng đại gấp **2.28×** so với Xue Eq. 9!).

---

### [Y5-B-09] `one_hop_episode_metrics_v383.py` vẫn dùng `gcs_tp` và `gcs_fp_ever` (latched) thay vì `gcs_tp_active`/`gcs_fp` và trộn tổng `return` đã shaping
- **Severity:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `UNFIXED_IN_V387`
- **Prior_V386_ID:** `X5-C06`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `scripts/gpu/one_hop_episode_metrics_v383.py:26-34`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:468-491`
- **Evidence (Trích dẫn mã V387):**
```python
# scripts/gpu/one_hop_episode_metrics_v383.py:26-34
tp = world.buffers['gcs_tp'].numpy().sum(axis=1)
...
fp = world.buffers['gcs_fp_ever'].numpy().sum(axis=1)
```
- **Root Cause:** Dù V386/V387 đã sửa mẫu số bằng `counts` và thêm migration cho checkpoint V385 (`:14-21`), hàm ghi nhận cuối episode vẫn đọc bộ đệm chốt vĩnh viễn `gcs_tp` (không giảm khi niềm tin tụt xuống dưới $\tau$ do nhiễu âm) và `gcs_fp_ever` (không giảm khi `enable_fp_unlatch` gỡ báo giả), thay vì đọc `gcs_tp_active` và `gcs_fp` phản ánh trạng thái cuối tập thực sự dùng trong `mission_success` (`mission_v79_kernels.py:490-501`). Ngoài ra, `episode_return` chỉ ghi tổng thưởng đã cộng shaping mạng, không tách riêng `mission_return` hay AoI trung bình.
- **Impact:** Phóng đại giả tạo `target_coverage` và `gcs_false_positives` cuối tập; một tập có thể đạt `gcs_tp.sum() == num_targets` (báo 100% coverage) nhưng thực tế `mission_success == False` vì `gcs_tp_active.sum() < num_targets`.

---

### [Y5-B-10] `metrics_v313.py` tắt fail-closed `control_lost > 0` trên Neighbor82 và bỏ sót `v383_control_lost_total` qua các tập đã reset
- **Severity:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `UNFIXED_IN_V387`
- **Prior_V386_ID:** `X5-C11`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:33-35, 74-77, 120-124, 171`
- **Evidence (Trích dẫn mã V387):**
```python
# research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:74-77, 121, 171
control_lost = get('dsdv_control_lost')
control_backlog = net.data['dsdv_ctrl_count'].numpy().astype(np.int64)
if np.any(control_lost > 0) and net.routing_profile == 'dsdv':
    raise RuntimeError('Bounded Warp DSDV control FIFO dropped packet(s); source parity INVALID')
...
'all_at_stop_control_fifo_lost':int((get('v383_control_lost_total')+get('dsdv_control_lost')).sum()),
...
'scientific_pdr_counter_valid': all_invalid == 0,
```
- **Root Cause:**
  1. Điều kiện `and net.routing_profile == 'dsdv'` vô hiệu hóa kiểm tra tràn hàng đợi điều khiển FIFO trên Neighbor82, dù Neighbor82 dùng chung hàng đợi `dsdv_ctrl` để phát HELLO.
  2. Ngay cả trên DSDV, dòng 76 chỉ kiểm tra `control_lost` của tập đang chạy (`dsdv_control_lost`), bỏ qua hoàn toàn `v383_control_lost_total` đã tích lũy trước `auto_reset_gpu()`.
  3. Cờ `scientific_pdr_counter_valid` (`:171`) chỉ kiểm tra `all_invalid == 0` mà không kiểm tra mất gói điều khiển.
- **Impact:** Các tập bị tràn hàng đợi điều khiển HELLO/DSDV trước thời điểm reset âm thầm lọt qua cổng kiểm định và vẫn được gắn nhãn `scientific_pdr_counter_valid: True`.

---

### [Y5-B-11] Bão hòa `obs[11]` tại `16.7%` dung lượng Data-Mule và sai mẫu số `obs[13]` (`rcount / 7.0`)
- **Severity:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `UNFIXED_IN_V387`
- **Prior_V386_ID:** `X5-C09`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py:208-238`
- **Evidence (Trích dẫn mã V387):**
```python
# research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py:208-216, 232-238
dirty_cnt = int(0)
for org in range(N_UAV):
    if org != u and dims.enable_data_mule == 0:
        continue
    base = org * NUM_CELLS
    for cid in range(NUM_CELLS):
        if int(net.ledger_gen[e, u, org, cid]) > int(net.ack_origin_gen[e, u, N_UAV, base + cid]):
            dirty_cnt += 1
obs[e, u, 11] = wp.min(1.0, float(dirty_cnt) / float(NUM_CELLS))
...
rcount = int(0)
for peer in range(N_UAV + 1):
    if peer == u:
        continue
    if net.route_hop[e, u, peer] >= 0 and net.route_expiry[e, u, peer] > net.now[e]:
        rcount += 1
obs[e, u, 13] = float(rcount) / 7.0
```
- **Root Cause:**
  1. Khi `enable_data_mule=1` (bật mặc định trên Neighbor82), vòng lặp đếm `dirty_cnt` trên tối đa $6 \times 400 = 2400$ mục nhưng lại chia cho `NUM_CELLS = 400` rồi cắt ngọn tại `1.0`. Do đó `obs[11]` bão hòa cứng ở `1.0` ngay khi bộ đệm mới đầy $400 / 2400 = \mathbf{16.67\%}$.
  2. Vòng lặp `rcount` bỏ qua `peer == u`, nên số láng giềng tối đa chỉ có thể là `N_UAV = 6` (5 peer + 1 GCS), nhưng lại chia cho `7.0`, chặn trần đặc trưng `obs[13]` ở `6/7 = 0.8571`.
- **Impact:** Mất hoàn toàn độ phân giải của đặc trưng tồn đọng Data-Mule trong 83.3% dải hoạt động và lệch thang chuẩn hóa `[0, 1]` của số tuyến khả dụng.

---

### [Y5-B-12] `ds_correlation_mitigation.py` tách rời hoàn toàn khỏi Warp runtime; 2 báo giả liên tiếp đẩy $m(F) \ge 0.95$
- **Severity:** `HIGH`
- **Reachability:** `SHARED_CORE`
- **V387_Status:** `UNFIXED_IN_V387`
- **Prior_V386_ID:** `X5-C12`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/belief/ds_correlation_mitigation.py:22-145`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:238-339`
- **Root Cause:** Module `ds_correlation_mitigation.py` (AR(1) effective sample weight và revisit cooldown horizon) chỉ tồn tại ở mức thư viện Python độc lập, hoàn toàn không được nối vào kernel cảm biến `_sense_visible_lane_v249` của Warp. Mỗi lần cảm biến liên tiếp trên cùng 1 ô khi UAV bay chậm hoặc hover vẫn được cộng như các mẫu độc lập hoàn toàn (`+1` mỗi bước).
- **Impact & Proof:** Với $m_f = 0.80, \tau = 0.95$, chỉ cần **2 lần báo giả liên tiếp** trên một ô trống ($N_+=2, N_-=0$):
  $$m(F) = 1 - (1 - 0.80)^2 = 1 - 0.04 = \mathbf{0.9600} \ge 0.95$$
  lập tức kích hoạt xác nhận sai (FP) và thưởng `r2` sai nếu chưa chốt.

---

### [Y5-B-13] `_extra_swept_penalty_v306` trong `zhang_no_shield_v284.py` vẫn phạt bậc hai $O(N^2)$ trái Zhang (2024) Eq. (30)
- **Severity:** `HIGH`
- **Reachability:** `SHARED_CORE`
- **V387_Status:** `UNFIXED_IN_V387`
- **Prior_V386_ID:** `X5-C13`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:183-210`
- **Evidence (Trích dẫn mã V387):**
```python
# research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:183-208
for j in range(i+1,6):
    ...
    if mdx*mdx+mdy*mdy < safe_distance*safe_distance:
        extra_pair += 2
...
dr = -omega3*float(extra_building+extra_pair)
```
- **Root Cause:** Trong khi `_zhang_penalty_v284` đã dùng chỉ báo nhị phân cho từng UAV (đúng Zhang Eq. 30: mỗi UAV vi phạm tối đa 1 lần phạt $-\omega_3 = -30.0$), hàm bổ sung va chạm quét giữa bước `_extra_swept_penalty_v306` vẫn cộng dồn `extra_pair += 2` trên từng cặp $(i, j)$ mà không dùng bitmask/mảng đánh dấu từng UAV.
- **Impact & Proof:** Khi 6 UAV cắt ngang nhau trong cùng 1 bước ($\binom{6}{2} = 15$ cặp), `extra_pair = 30`, phạt nhảy lên $-30 \times 30 = \mathbf{-900.0}$ thay vì mức trần $-30 \times 6 = \mathbf{-180.0}$ theo Zhang Eq. (30) (phóng đại **5×**).

---

### [Y5-B-14] `train_joint_radio_v345.py:189-190` vẫn không truyền `radio_idle_baseline_j`, giữ nguyên phạt năng lượng IDLE khuyến khích chết sớm
- **Severity:** `MEDIUM`
- **Reachability:** `SHARED_CORE`
- **V387_Status:** `PARTIAL_FIX_V387`
- **Prior_V386_ID:** `X5-C04`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `scripts/gpu/train_joint_radio_v345.py:72-90, 189-190`
- **Evidence (Trích dẫn mã V387):**
```python
# scripts/gpu/train_joint_radio_v345.py:189-190
reward=_reward_from_novel_gcs_evidence_v362(mission,novel,peer,radio_energy,tries,
      failed=wp.to_torch(world.buffers['failed']))
```
- **Root Cause:** Bản vá V386/V387 `funded_idle_baseline_v386` chỉ được nối vào `train_one_hop_power_v365.py`, bỏ quên `train_joint_radio_v345.py` dù chính file này định nghĩa `_reward_from_novel_gcs_evidence_v362(..., radio_idle_baseline_j=None)`. Khi `radio_idle_baseline_j=None`, `avoidable_energy = radio_energy` phạt luôn phần tiêu thụ IDLE không thể tránh miễn là UAV còn sống.
- **Impact:** Tạo bất đối xứng hàm thưởng giữa V345 và V365/Neighbor82 và duy trì thiên lệch phạt sống sót trên V345.

---

### [Y5-B-15] Cụm lỗi Metrics & Thực nghiệm trong `dual_fidelity_eval.py` và `source_workload_v330.py`
- **Severity:** `HIGH`
- **Reachability:** `SHARED_CORE`
- **V387_Status:** `UNFIXED_IN_V387`
- **Prior_V386_ID:** `X5-C14`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `uav_network/experiments/dual_fidelity_eval.py:41, 75-78, 90, 94`
  - `research/zhang_xue/src/zhang_xue/gpu/source_workload_v330.py:125`
- **Evidence (Trích dẫn mã V387):**
```python
# uav_network/experiments/dual_fidelity_eval.py:41, 75-78, 90, 94
censored_mean_aoi_s: float = 120.0
...
w_sum = sum(e.targets_delivered for e in valid_aoi_eps)
mean_aoi = float(sum(float(e.mean_aoi_s) * e.targets_delivered for e in valid_aoi_eps) / w_sum)
p95_vals = [float(e.p95_aoi_s) * e.targets_delivered for e in valid_aoi_eps if e.p95_aoi_s is not None]
p95_aoi = float(sum(p95_vals) / w_sum) if p95_vals else None
...
"confirmation_precision_pct": _safe_ratio(tot_disc, total_reported, 100.0),
...
"mission_success_rate_pct": 100.0 * sum(e.targets_delivered >= e.total_targets for e in eps) / n,
```
```python
# research/zhang_xue/src/zhang_xue/gpu/source_workload_v330.py:125
pdr_percent=100*delivered/generated if generated else 0.,
```
- **Root Cause:**
  1. `dual_fidelity_eval.py:77-78`: Tử số `p95_vals` lọc `e.p95_aoi_s is not None`, nhưng mẫu số vẫn chia cho toàn bộ `w_sum` (gồm cả các tập có `p95_aoi_s is None`) $\Rightarrow$ kéo tụt `p95_aoi_s` tới `-50%` khi thiếu mẫu.
  2. `dual_fidelity_eval.py:90`: `confirmation_precision_pct` chia `tot_disc` (phát hiện cục bộ) cho `total_reported` (báo cáo) thay vì `tot_disc / (tot_disc + total_false_confirm)`.
  3. `dual_fidelity_eval.py:94`: `mission_success_rate_pct` bỏ qua hoàn toàn điều kiện an toàn (`not safety_failed`), tính cả episode va chạm là thành công `100%`.
  4. `dual_fidelity_eval.py:41`: Giá trị mặc định `censored_mean_aoi_s = 120.0` hardcode sai horizon (`horizon = 1000 s`).
  5. `source_workload_v330.py:125`: Khi `generated == 0` trả về `0.0` thay vì `None`, làm sai lệch trung bình PDR khi tổng hợp nhiều tập.

---

### [Y5-B-16] Phân kỳ CPU vs GPU và rò rỉ Dec-POMDP trên môi trường CPU tham chiếu
- **Severity:** `HIGH`
- **Reachability:** `LEGACY`
- **V387_Status:** `UNFIXED_IN_V387`
- **Prior_V386_ID:** `X5-C15`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/environment/observations.py:18, 33, 125-129`
  - `research/zhang_xue/src/zhang_xue/communication/delivery.py:86-92`
- **Evidence (Trích dẫn mã V387):**
```python
# research/zhang_xue/src/zhang_xue/environment/observations.py:18, 129
eta=self.cfg.ds_aoi_eta if self.cfg.ds_fusion_mode == "sum" else 0.0,
...
(self.cfg.compact3_decentralized_peer_select or self.battery_j[p_id] > 0.0)
```
```python
# research/zhang_xue/src/zhang_xue/communication/delivery.py:86-92
already_delivered = app_key in self.delivered_app_expires_us
if not already_delivered:
    self.delivered_app_expires_us[app_key] = min(INF_TIME_US, self.sim_time_us + PACKET_TTL_US)
```
- **Root Cause:**
  1. Khi `compact3_decentralized_peer_select=False`, CPU `observations.py:129` đọc trực tiếp mảng trạng thái toàn cục `self.battery_j[p_id]` của đồng đội (vi phạm Dec-POMDP).
  2. `delivery.py:86-92` dùng bảng băm khử trùng lặp có thời hạn TTL (`PACKET_TTL_US`), trong khi Warp `mac_delivery_v383.py:107-108` dùng ring-buffer/bitmap theo `route_mode`, tạo phân kỳ CPU vs GPU trên các gói gửi lại gần biên TTL.

---

### [Y5-B-17] Tồn dư `_normalize_prior_power_v385`: khởi tạo/reset cứng tại `POWER_REF=0.1 W` bị cắt ngọn `+1.0` khi `max_learned_power_w < 0.1 W`
- **Severity:** `MEDIUM`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `UNFIXED_IN_V387`
- **Prior_V386_ID:** `X5-C16`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `scripts/gpu/train_joint_radio_v345.py:30-40, 118-119, 226-227`
  - `scripts/gpu/train_one_hop_power_v365.py:40, 154-155, 395-396`
- **Evidence (Trích dẫn mã V387):**
```python
# scripts/gpu/train_one_hop_power_v365.py:154-155, 395-396
prior_hello=torch.full((envs,6),POWER_REF)
prior_data=torch.full((envs,6),POWER_REF)
...
prior_hello=torch.where(done[:,None],torch.full_like(h,POWER_REF),h).detach()
prior_data=torch.where(done[:,None],torch.full_like(d,POWER_REF),d).detach()
```
- **Root Cause:** Khi chạy ablation trần công suất thấp hơn `0.1 W` (ví dụ `max_learned_power_w = 0.05 W`), `prior_hello`/`prior_data` vẫn khởi tạo và reset về `POWER_REF = 0.1 W` vượt trần, khiến `_normalize_prior_power_v385` (`train_joint_radio_v345.py:40`) tính `2*(0.1-0.025)/(0.05-0.025)-1 = +5.0` và cắt ngọn về `+1.0` (đồng nhất với công suất cực đại dù chưa hề phát ở bước 0).
- **Impact:** Sai lệch trạng thái quan sát đầu episode khi kiểm thử trần công suất `< 0.1 W`.

---

### [Y5-B-18] `_obstacle3_v385` chỉ kích hoạt trên Neighbor82, giữ nguyên zero-padding aliasing `(0,0,0)` và sắp xếp theo tâm `d2` ở nhánh DSDV / HELLO90 / HELLO110
- **Severity:** `MEDIUM`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `UNFIXED_IN_V387`
- **Prior_V386_ID:** `X5-C17`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:37-77, 82-136, 157`
- **Evidence (Trích dẫn mã V387):**
```python
# research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:157
kernel = _obstacle3_v385 if getattr(p,'neighbor82_v377',False) else _obstacle3_v332
```
- **Root Cause:** Nhánh `_obstacle3_v332` (dùng cho mọi baseline DSDV/HELLO90/HELLO110) vẫn đệm `(0.0, 0.0, 0.0)` cho các khe vật cản trống (trùng hoàn toàn với trạng thái UAV đâm vào tâm tòa nhà!) và sắp xếp theo khoảng cách tâm `d2` thay vì khoảng cách mép `edge2` như `_obstacle3_v385`.
- **Impact:** Tạo biến nhiễu biểu diễn quan sát giữa Neighbor82 và các đường cơ sở đối chứng trong cùng một bảng thực nghiệm.

---

### [Y5-B-19] Actor 88D/89D/90D chỉ quan sát duy nhất 1 ô DS `50 m × 50 m` (`0.25%` bản đồ), mù với `10/11` ô còn lại trong FoV
- **Severity:** `MEDIUM`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V387_Status:** `UNFIXED_IN_V387`
- **Prior_V386_ID:** `X5-C10`
- **Bug_Class:** `RESEARCH_DESIGN`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py:33-41`
- **Evidence (Trích dẫn mã V387):**
```python
# research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py:33-41
cx = int(wp.clamp(wp.floor(pos[e, u, 0] / 50.0), 0.0, 19.0))
cy = int(wp.clamp(wp.floor(pos[e, u, 1] / 50.0), 0.0, 19.0))
cid = cy * 20 + cx
mass = _fuse_uq88_v364(net, e, u, cid, int(ep_step[e]), logmf, logme, eta, static_raw_count, zhang_max)
out[e, u, 0] = mass[0]  # F: target-present mass
out[e, u, 1] = mass[2]  # U: unresolved mass
```
- **Root Cause:** So với Zhang (2024) Eq. (26) (truyền bản đồ niềm tin không gian cục bộ xung quanh UAV), V387 vẫn chỉ xuất 2 vô hướng `(F, U)` của duy nhất 1 ô `50 m × 50 m` dưới chân UAV (`1/400 = 0.25%` toàn bản đồ, tương đương ~`9.1%` diện tích FoV `R=100 m`).
- **Impact:** Actor hoàn toàn không có gradient không gian để biết hướng nào còn ô chưa khám phá ($U \approx 1$) hay hướng nào đang có nghi ngờ mục tiêu cần bay lại xác minh.
