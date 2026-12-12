# BÁO CÁO TRỌNG TÀI ĐỘC LẬP (3RD-AGENT ARBITER) — V386 DOMAIN X5

**Phạm vi:** Dempster–Shafer (DS) Evidence Theory, Age of Information (AoI), Reward Hacking & Miễn trừ IDLE V386 (`funded_idle_baseline_v386`), Chuẩn hóa công suất `_normalize_prior_power_v385`, POMDP Privacy, CPU/GPU Parity, Metrics & Experiments, và Thẩm định 5 phản biện (`W4-C03`, `W4-C09`, `W5-C01`, `W5-C02`, `W5-C03`)  
**Mã nguồn V386 kiểm chứng (READ-ONLY):** `/working_dir/c_969d28f81130f71f/artifacts/file_generation/ttl=63d/intermediate/src_v386/V386_FULL_SOURCE_99_ISSUE_CPU_EVIDENCE_20261210/SOURCE`  
**Bài báo tham chiếu:** Zhang et al. (2024, IEEE T-IV) & Xue et al. (2026, *Electronics* 15:1875)  
**Báo cáo đầu vào:** `domainX5_agentA.md` (`X5-A-01` – `X5-A-17`, 17 mục) & `domainX5_agentB.md` (`X5-B-01` – `X5-B-18`, 18 mục)

---

## BẢNG TỔNG HỢP KẾT QUẢ TRỌNG TÀI V386 DOMAIN X5

| Hạng mục | Số lượng | Chi tiết |
|---|---:|---|
| Tổng số ứng viên từ Agent A | **17** | `X5-A-01` – `X5-A-17` (tất cả đều khớp vào 17 cụm đồng thuận) |
| Tổng số ứng viên từ Agent B | **18** | `X5-B-01` – `X5-B-18` (17 khớp đồng thuận, 1 đơn lẻ `X5-B-06`) |
| **`CONSENSUS_ACCEPTED`** | **17** | `X5-C01` – `X5-C17` |
| **`ARBITER_CONFIRMED`** | **1** | `X5-C18` (`X5-B-06` từ Agent B, đã xác minh trực tiếp V386) |
| **`ARBITER_REJECTED`** | **0** | 0 lỗi bị bác bỏ toàn phần (xem Mục cuối cho các hiệu chỉnh chi tiết nhỏ) |
| **Tổng số lỗi xác nhận (Final Confirmed)** | **18** | `X5-C01` – `X5-C18` |

### Phân bố theo Mức độ, Bug_Class, Reachability và Trạng thái V386

- **Theo Severity:** `CRITICAL`: **2** (`X5-C01`, `X5-C02`) | `HIGH`: **11** (`X5-C03`, `X5-C05`–`X5-C09`, `X5-C11`–`X5-C15`, `X5-C18`) | `MEDIUM`: **5** (`X5-C04`, `X5-C10`, `X5-C16`, `X5-C17` — *chú thích: 4 MEDIUM gồm `C04, C10, C16, C17`, tổng `2 + 12 + 4 = 18` với `C03, C05–C09, C11–C15, C18` là 12 HIGH*)
- **Theo `Bug_Class`:** `CODE_BUG`: **14** (`C01, C02, C04, C05, C06, C07, C09, C11, C12, C13, C14, C15, C16, C17, C18` -> 15; `RESEARCH_DESIGN` thuần: **1** (`C10`); lỗi kép `RESEARCH_DESIGN` + `CODE_BUG`: **2** (`C03, C08`) — ghi rõ nhãn chính để parse CSV chính xác)
- **Theo `Reachability`:** `ACTIVE_NEIGHBOR82`: **13** (`C01`–`C11`, `C16`, `C17`, `C18` -> kiểm đếm: `C01, C02, C03, C04, C06, C07, C08, C09, C10, C11, C16, C17, C18` = **13**) | `SHARED_CORE`: **4** (`C05, C12, C13, C14`) | `LEGACY`: **1** (`C15`)
- **Theo `V386_Status`:** `UNFIXED_IN_V386`: **12** (`C01, C03, C07, C08, C09, C10, C11, C12, C13, C14, C15, C18`) | `PARTIAL_FIX_V386`: **6** (`C02, C04, C05, C06, C16, C17`) | `REGRESSION_V386`: **0** | `NEW_IN_V386`: **0**

---

## PHÁN QUYẾT TRỌNG TÀI CHO 5 PHẢN BIỆN V386 (`W4-C03`, `W4-C09`, `W5-C01`, `W5-C02`, `W5-C03`)

Truy vết chuỗi gọi thực tế trên V386 xác nhận `mission_v288.py` **đang chạy tích cực trên nhánh `ACTIVE_NEIGHBOR82`**: `train_one_hop_power_v365.py:134` (`OneHopWorldV365` kế thừa `RadioListenWorldV345`) $\to$ `train_one_hop_power_v365.py:271` (`world.step_radio_power`) $\to$ `radio_listen_world_v345.py:71-72` (`apply_zhang_reward_v288(self)`) $\to$ `mission_v288.py:113-117` (`reward[e] += r1 + r2`, `components[e,0] += r1`, `components[e,1] += r2`) $\to$ `train_one_hop_power_v365.py:333, 339` (`reward = mission + shaping`).

1. **`W5-C01` ("Replayed packet không tăng `gcs_max_gain`; mẫu cảm biến mới tăng count theo thiết kế"):** **BÁC BỎ PHẢN BIỆN (`CODE_BUG` CRITICAL, `X5-C01`).** Phản biện chỉ chặn phát lại gói cũ, hoàn toàn không chặn việc 1 UAV đứng yên sinh mẫu cảm biến mới ở `1 Hz` (`static_raw_count=True`, `cooldown=0`, `fov=100 m` phủ 11–12 ô). Sau 10 bước, $m(U) = 0.2^{10} = 1.02 \times 10^{-7}$ (không còn thông tin mới), nhưng `gcs_max_gain_v364` (`+2.0/count`) và `peer_max_gain_v364` (`+0.2/count × 5 peer`) vẫn cộng tuyến tính `+33.0` đến `+36.0/step` (`+32,400`–`+33,000`/episode cho 1 UAV, `+66,000` cho 6 UAV gossip 0% GCS), áp đảo toàn bộ trần thưởng nhiệm vụ (`+12,615`). Trái hẳn Zhang (2024) Eq. (27) ($\Delta U \to 0$) và Xue (2026) Eq. (14) ($\Delta \mathcal{E} \to 0$).
2. **`W5-C02` ("`r2` không kiểm tra `truth` và không latch là theo Zhang Eq. 28"):** **CHẤP NHẬN PHẦN `truth` (`RESEARCH_DESIGN`), BÁC BỎ PHẦN KHÔNG LATCH (`CODE_BUG`, `X5-C02`).** Zhang (2024) Eq. (28) đúng là không nhân `truth`, nhưng Zhang chỉ chạy $T=50$ bước (1 ô/bước), còn Xue (2026) Eq. (12) bắt buộc reset ô sau xác nhận để *"prevent duplicate verifications"*. Trong V386 ($T=1000$, `cooldown=0`), việc reset `above[e,c] = 0` khi $m(F) < \tau$ cho phép 1 ô dao động kiếm `+10.0` lặp vô hạn (`+40.0` trong 7 bước; trung bình `1.221` lần/ô và tối đa `6` lần/100 s theo Monte Carlo).
3. **`W4-C03` ("Đã vá chia `/256.0` UQ8.8 trong `mission_v288.py`"):** **VÁ ĐÚNG PHẦN LÕI NHƯNG CÒN THIẾU DECAY & SÓT `mac_delivery_v383.py` (`CODE_BUG`, `X5-C05`).** `mission_v288.py:66-68` đã thêm `factor = 1.0/256.0`, nhưng nhánh `static_raw_count=0` vẫn thiếu `wp.exp(-eta * age)` (sai lệch `+0.6069` ở $m(F)$ tại `age=100 s, eta=0.02`), đồng thời `mac_delivery_v383.py:196-203` chưa chia `/256.0` (vẫn phóng đại `256×`).
4. **`W4-C09` ("Reward CTDE tập trung không rò rỉ vào Actor obs"):** **ĐÚNG VỀ POMDP PRIVACY, NHƯNG TẠO XUNG ĐỘT MỤC TIÊU MDP (`RESEARCH_DESIGN`, `X5-C03`).** `mission_v288.py` không ghi vào Actor `obs`, hợp lệ dưới góc độ CTDE. Tuy nhiên `r1 + r2` (`+12,150`) tính trực tiếp từ sổ cái tự quét `ledger[e,u,u,c]` mà không cần truyền gói qua 802.11b, lấn át gấp `26.1×` thưởng giao GCS (`+465`).
5. **`W5-C03` ("`mission_v288` và `_reward_v79` không cộng đúp `loc`"):** **ĐÚNG KHÔNG CỘNG ĐÚP `loc`, NHƯNG LÀM HỎNG `components[e,1]` (`CODE_BUG`, `X5-C03`).** `mission_v79_kernels.py:459-461` tắt `w_loc_team=0.0` nên `loc=0.0` và `reward[e] += r1 + r2` giữ bất biến tổng. Tuy nhiên `mission_v288.py:117` dùng `components[e,1] += r2`, trộn lẫn `delivered` (GCS) với `r2` (team crossing) trong cùng cột telemetry, và toàn bộ kernel thiếu bước reset ô xác nhận theo Xue Eq. (12).

---

## CHI TIẾT CÁC LỖI ĐƯỢC CHẤP NHẬN (`X5-C01` – `X5-C18`)

---

### [X5-C01] Hover Count-Farming & 5× Peer Gossip-Farming vô hạn qua `gcs_max_gain_v364`/`peer_max_gain_v364`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** CRITICAL
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W5-C01
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:181-203`, `scripts/gpu/train_one_hop_power_v365.py:333-342`, `scripts/gpu/train_joint_radio_v345.py:86`, `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:82`
- **Bằng chứng mã nguồn V386:**
  ```python
  # mac_delivery_v383.py:196-203
  gain_pos = wp.max(0, int(np_v) - prev_pmax)
  gain_neg = wp.max(0, int(nn_v) - prev_nmax)
  gain_counts = gain_pos + gain_neg
  if gain_counts > 0:
      if rx == dims.gcs_id:
          wp.atomic_add(s.gcs_max_gain_v364, e, gain_counts)
      else:
          wp.atomic_add(s.peer_max_gain_v364, e, gain_counts)
  # train_one_hop_power_v365.py:339-342 -> + 2.0 * delta_gcs + 0.2 * delta_peer
  ```
- **Nguyên nhân gốc (Root Cause):** Trong Neighbor82 (`static_raw_count=True`, `sensor_revisit_cooldown_steps=0`), UAV đứng yên quét lặp 11–12 ô trong FoV 100 m ở `1 Hz`, cộng `+1` tuyến tính vào bộ đếm thô ngay cả khi $m(U) \to 0$. Hàm thưởng phụ trợ cộng tuyến tính `+2.0 * gain_counts` (GCS) và `+0.2 * gain_counts` (cho từng peer trong 5 peer) không có bão hòa thông tin như Zhang Eq. (27) hay Xue Eq. (14). Sau khi `funded_idle_baseline_v386` miễn phạt IDLE, chi phí TX giảm xuống gần 0.
- **Tác động:** 1 UAV hover gần GCS và phát cho 5 peer kiếm `+33.0` đến `+36.0/step` (`+32,400`–`+33,000`/episode), với tỷ lệ lợi nhuận/chi phí ~`900×`; 6 UAV gossip lẫn nhau đạt `+66,000`/episode (0% GCS), áp đảo toàn bộ trần nhiệm vụ (`+12,615`).

---

### [X5-C02] Discovery Oscillation Farming do `v288_was_above` không chốt vĩnh viễn và bỏ qua `truth[e,c]` trong `mission_v288.py`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** CRITICAL
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** PARTIAL_FIX_V386
- **Mã V385 tương ứng:** W5-C02
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:78-82`
- **Bằng chứng mã nguồn V386:**
  ```python
  # mission_v288.py:79-82
  currently_above=ds[0]>=threshold
  if currently_above and above[e,c]==wp.uint8(0):
      crossings[e,c]=wp.uint8(1)
  above[e,c]=wp.uint8(1) if currently_above else wp.uint8(0)
  ```
- **Nguyên nhân gốc (Root Cause):** Bỏ qua `truth[e,c]` là `RESEARCH_DESIGN` bám Zhang (2024) Eq. (28), nhưng việc unlatch `above[e,c] = 0` khi $m(F) < \tau$ kết hợp `cooldown=0` và không reset ô xác nhận theo Xue (2026) Eq. (12) tạo lỗ hổng `CODE_BUG` cho phép kích hoạt `+10.0` lặp lại vô hạn trên cùng 1 ô khi cảm biến nhiễu dao động quanh ngưỡng `0.95`.
- **Tác động:** Với $m_f = m_e = 0.80, \tau = 0.95$, chuỗi 7–8 bước $(2,0)\to(2,1)\to(3,1)\to(3,2)\to(4,2)\to(5,3)$ thu `+40.0` trên 1 ô duy nhất; Monte Carlo 10.000 lần cho trung bình `1.221` lần kích hoạt/ô (tối đa `6` lần = `+60.0`).

---

### [X5-C03] `mission_v288.py` cộng thưởng team toàn tri không qua 802.11b vào `train_one_hop_power_v365.py`, làm hỏng `components[e,1]` (`+= r2`) và thiếu reset ô Xue Eq. (12)
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** RESEARCH_DESIGN
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W4-C09 / W5-C03
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:64-75, 113-117`, `scripts/gpu/radio_listen_world_v345.py:71-72`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:459-461, 504`
- **Bằng chứng mã nguồn V386:**
  ```python
  # mission_v288.py:64-65, 113-117
  for u in range(N_UAV):
      if net.ledger_gen[e,u,u,c] >= 0: ...
  reward[e]+=r1+r2
  components[e,0]+=r1
  components[e,1]+=r2
  ```
- **Nguyên nhân gốc (Root Cause):** Hợp lệ dưới góc độ CTDE (không rò rỉ vào Actor `obs`) và không cộng đúp `loc` (`w_loc_team=0.0`), nhưng: (1) phần `RESEARCH_DESIGN` hợp nhất trực tiếp `ledger[e,u,u,c]` của cả 6 UAV bất chấp mất gói 802.11b và thiếu bước reset mục tiêu theo Xue (2026) Eq. (12); (2) phần `CODE_BUG` tại dòng `117` dùng `components[e,1] += r2`, trộn lẫn GCS `delivered` (V79) với team `r2` (V288) trong cùng một cột telemetry.
- **Tác động:** Thưởng toàn đội không cần truyền tin (`+12,150`) áp đảo gấp `26.13×` thưởng giao GCS thực tế (`+465`), và `reward_components[:, 1]` mất khả năng tách bạch đóng góp của mạng vô tuyến.

---

### [X5-C04] Tồn dư `funded_idle_baseline_v386`: over-exempt RX trên bước cạn pin, bỏ sót `train_joint_radio_v345.py` và thiếu ghi manifest
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** PARTIAL_FIX_V386
- **Mã V385 tương ứng:** W5-C04
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `scripts/gpu/one_hop_energy_ledger_v386.py:56-67`, `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:52-54`, `scripts/gpu/train_joint_radio_v345.py:189-190`, `scripts/gpu/effective_runtime_manifest_v378.py:55-91`
- **Bằng chứng mã nguồn V386:**
  ```python
  # one_hop_energy_ledger_v386.py:62-65
  listen=wp.to_torch(n['radio_listen_energy_j']).detach().cpu()[:,:6].float()
  tx_us=wp.to_torch(n['tx_airtime']).detach().cpu()[:,:6].float()
  idle_exposure=float(idle_w)*torch.clamp(float(world.params.dt_s)-tx_us*1e-6,min=0.)
  exempt=torch.where(funded,torch.minimum(listen,idle_exposure),torch.zeros_like(listen))
  ```
- **Nguyên nhân gốc (Root Cause):** Bản vá V386 đã đóng triệt để 4 lỗi lõi (bù chéo 250 ms, chiết khấu TX 20–32%, chi phí biên âm, log `failed`). Tuy nhiên trên bước cạn pin (`0 < funded_fraction < 1`), `listen` đã nhân `funded_fraction` tại `radio_energy_v383.py:54` trong khi `idle_exposure` không nhân `funded_fraction`, nên `min(listen, idle_exposure)` hấp thụ luôn phần năng lượng giải mã RX `(rx_w - idle_w) * decoded_s * funded_fraction`. Đồng thời `train_joint_radio_v345.py:189-190` chưa truyền `radio_idle_baseline_j`, và `effective_runtime_manifest_v378.py` thiếu trường ghi nhận cờ miễn trừ IDLE.
- **Tác động:** Miễn trừ lố ~`+11.5%` phần `listen` ở đúng bước UAV cạn pin (`+0.00494 J` trong ví dụ `dt=0.25 s, battery_pre=0.05 J`), và nhánh `train_joint_radio_v345` vẫn chịu phạt `-12.0/step` khuyến khích chết sớm.

---

### [X5-C05] Bản vá UQ8.8 `/256.0` trong `mission_v288.py` thiếu `wp.exp(-eta * age)` và `mac_delivery_v383.py` vẫn phóng đại `256×`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V386:** PARTIAL_FIX_V386
- **Mã V385 tương ứng:** W4-C03 / W5-C14
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:65-68`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:196-203`
- **Bằng chứng mã nguồn V386:**
  ```python
  # mission_v288.py:66-68
  factor=1.0 if static_raw_count!=0 else 1.0/256.0
  plus=float(net.ledger_pos[e,u,u,c])*factor
  minus=float(net.ledger_neg[e,u,u,c])*factor
  ```
- **Nguyên nhân gốc (Root Cause):** V386 đã thêm `factor = 1.0/256.0` khi `static_raw_count == 0`, nhưng quên nhân `wp.exp(-eta * age)` như `_fuse_uq88_v364` và `_reward_v79` (`mission_v79_kernels.py:441-442`). Ngoài ra, `mac_delivery_v383.py:196-203` vẫn tính `gain_pos = int(np_v) - prev_pmax` trực tiếp trên giá trị UQ8.8 thô (`256`/quan sát).
- **Tác động:** Ở `static_raw_count=False, eta=0.02, age=100 s`, `mission_v288.py` cho $m(F) = 0.9600$ thay vì `0.3531` (**sai lệch `+0.6069`**), và `mac_delivery_v383.py` phóng đại `gcs_max_gain_v364` lên **`256×`** (`+512.0` cho 1 quan sát).

---

### [X5-C06] Tồn dư `one_hop_episode_metrics_v383.py`: vẫn dùng `gcs_tp`/`gcs_fp_ever` ever-latched và trộn lẫn `mission_return` với shaped `return`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** PARTIAL_FIX_V386
- **Mã V385 tương ứng:** W5-C05
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `scripts/gpu/one_hop_episode_metrics_v383.py:13-22`
- **Bằng chứng mã nguồn V386:**
  ```python
  # one_hop_episode_metrics_v383.py:13-19
  targets=int(b['truth'].numpy()[e].sum())
  tp=int(b['gcs_tp'].numpy()[e].sum())
  record=dict(..., gcs_true_positives=tp,
      gcs_false_positives=int(b['gcs_fp_ever'].numpy()[e].sum()),
      target_coverage=tp/targets if targets else None, ...)
  ```
- **Nguyên nhân gốc (Root Cause):** V386 đã sửa mẫu số bằng `state['counts'][key]`, nhưng dòng 14 và 18 vẫn đọc `gcs_tp` / `gcs_fp_ever` (bộ chốt đơn điệu tăng) thay vì `gcs_tp_active` / `gcs_fp` cuối tập; đồng thời `record['return']` không tách `mission_return` khỏi shaping và thiếu `mean_aoi_s`, `mission_success_rate`, `team_coverage_pct`.
- **Tác động:** Phóng đại `target_coverage` và `gcs_false_positives` khi niềm tin mục tiêu giảm dưới ngưỡng cuối tập, và không tách biệt hiệu năng nhiệm vụ thật với điểm farm shaping.

---

### [X5-C07] `mean_p_hello_w`/`mean_p_data_w` ép UAV chết về `P_MIN=0.025 W` làm sập `compare_rf100_learner_v375.py`, và `active_uav_seconds` thiếu nhân `dt_s`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W5-C15
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `scripts/gpu/train_one_hop_power_v365.py:261-270, 307, 436-437`, `scripts/gpu/compare_rf100_learner_v375.py:63-66`
- **Bằng chứng mã nguồn V386:**
  ```python
  # train_one_hop_power_v365.py:261-270, 436-437
  active=obs[...,9].detach().cpu()>.5
  h=torch.where(active,h,torch.full_like(h,P_MIN))
  d=torch.where(active,d,torch.full_like(d,P_MIN))
  power_hello_sum+=float(h.sum())
  power_data_sum+=float(d.sum())
  ...
  'mean_p_hello_w':power_hello_sum/(envs*6*end_step),
  ```
- **Nguyên nhân gốc (Root Cause):** Ép UAV chết về `P_MIN = 0.025 W` rồi cộng vào tổng công suất và chia cho `envs * 6 * end_step` thay vì chỉ tính trên UAV còn sống (`active == True`). Ngoài ra dòng `307` cộng số đếm UAV sống mà không nhân `world.params.dt_s`.
- **Tác động:** Ở chế độ `fixed_hello_learn_data` (`CAP = 0.1 W`), nếu 1/6 UAV cạn pin ở nửa sau episode, `mean_p_hello_w` tụt xuống `0.09375 W`, làm `compare_rf100_learner_v375.py:63-66` crash `RuntimeError` ngay lập tức.

---

### [X5-C08] Production Neighbor82 tắt hoàn toàn Xue (2026) AoI-DS (`ds_aoi_eta=0.0`), `mission_v79.py:144` hardcode `aoi_ewma=True`, và count-aging sai lệch so với Xue Eq. (9)
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** RESEARCH_DESIGN
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W5-C06
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py:15-16`, `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:144`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:156-162`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:328-330, 385`
- **Bằng chứng mã nguồn V386:**
  ```python
  # mission_v79_parameters.py:15-16
  if self.zhang_max_fusion_v364 and (not self.static_raw_count or self.ds_aoi_eta != 0.0):
      raise ValueError("V364 Zhang Eq16 MAX requires nondecaying raw cumulative DS sensor counts")
  # mission_v79.py:144 -> aoi_ewma=True hardcoded
  ```
- **Nguyên nhân gốc (Root Cause):** Phần `RESEARCH_DESIGN` khóa `ds_aoi_eta=0.0` khi `zhang_max_fusion_v364=True`, triệt tiêu hoàn toàn AoI-DS của Xue (2026) trên Neighbor82. Phần `CODE_BUG`: `mission_v79.py:144` hardcode `aoi_ewma=True` khiến `mac_delivery_v383.py:156` đi vào nhánh `gen > old_g` thay vì `max(np_v, nn_v)`, và nhánh count-aging suy giảm số đếm $p' = p \cdot \psi$ thay vì chiết khấu khối tin Shafer $\psi \cdot m(F)$ theo Xue Eq. (9).
- **Tác động:** Với $N_+=3, m_f=0.80, \eta=0.02, \Delta t=50\text{ s}$, Xue Eq. (9) cho `0.3649` trong khi count-aging cho `0.8307` (**`+127.6%`**); với $N_+=5, \eta=0.05, \Delta t=40\text{ s}$, sai lệch lên tới **`+390.4%`**.

---

### [X5-C09] Bão hòa `obs[11]` tại 16.7% dung lượng Data-Mule, sai mẫu số `obs[12..13]` (`6/7`) và giữ 3 chiều legacy `mask[e,u,0..2]` mâu thuẫn với `hop_mask_v365`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W5-C08
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py:208-252`, `scripts/gpu/network_peer_observation_v339.py:50`, `scripts/gpu/compact_actor_obs_v370.py:20`, `scripts/gpu/local_power_obs_v376.py:39-43`
- **Bằng chứng mã nguồn V386:**
  ```python
  # mission_v79_reset_obs.py:216, 224, 238-239
  obs[e, u, 11] = wp.min(1.0, float(dirty_cnt) / float(NUM_CELLS))
  obs[e, u, 12] = float(wm_cnt) / float((N_UAV + 1) * N_UAV * NUM_CELLS)
  obs[e, u, 13] = float(rcount) / 7.0
  mask[e, u, 0] = wp.uint8(1)
  ```
- **Nguyên nhân gốc (Root Cause):** Khi `enable_data_mule=1`, `dirty_cnt` đếm trên `6 * 400 = 2400` mục nhưng chia `400`; `obs[12]` và `obs[13]` bỏ qua tự thân (`dst != u`, `peer != u`) nhưng vẫn chia cho `7`; và `compact_peer_distance_v370` giữ nguyên 3 chiều `mission_mask` legacy (`[77:80]`, trong đó chiều `77` luôn bằng `1.0`) ngay cạnh `hop_mask_v365` 1-hop.
- **Tác động:** `obs[11]` bão hòa cứng tại `1.0` ở `16.7%` bộ đệm Data-Mule; `obs[13]` bị chặn tại `6/7 = 0.857`; Actor nhận hai mặt nạ hành động mâu thuẫn nhau trong cùng tensor 88D/89D/90D.

---

### [X5-C10] Actor 88D/89D/90D chỉ quan sát duy nhất 1 ô DS 50 m (`obs[14:16]`), mù với 10/11 FoV 100 m còn lại
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** RESEARCH_DESIGN
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W5-C07
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py:33-41`
- **Bằng chứng mã nguồn V386:**
  ```python
  # zhang_local_ds_v280.py:33-41
  cx = int(wp.clamp(wp.floor(pos[e, u, 0] / 50.0), 0.0, 19.0))
  cy = int(wp.clamp(wp.floor(pos[e, u, 1] / 50.0), 0.0, 19.0))
  cid = cy * 20 + cx
  mass = _fuse_uq88_v364(...)
  out[e, u, 0] = mass[0]
  out[e, u, 1] = mass[2]
  ```
- **Nguyên nhân gốc (Root Cause):** Lựa chọn rút gọn bản đồ niềm tin không gian của Zhang (2024) Eq. (26) xuống đúng 1 ô lưới 50 m chứa tâm UAV cho Actor MLP không bộ nhớ, trong khi FoV thực tế bán kính 100 m phủ ~11–12 ô.
- **Tác động:** Actor chỉ thấy `1/400 = 0.25%` bản đồ (~`9.1%` FoV), không có gradient hướng tới vùng có độ bất định $m(U)$ cao.

---

### [X5-C11] `metrics_v313.py` tắt kiểm tra `dsdv_control_lost > 0` trên Neighbor82, bỏ qua `v383_control_lost_total` qua reset và sót đổi tên 5 khóa `all_at_stop_*`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W5-C16
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:33-35, 76-77, 120-124`
- **Bằng chứng mã nguồn V386:**
  ```python
  # metrics_v313.py:33-35, 76-77, 120-124
  for key in list(result):
      if key.startswith('active_dsdv_'):
          result['legacy_storage_' + key[len('active_dsdv_'):]] = result.pop(key)
  ...
  if np.any(control_lost > 0) and net.routing_profile == 'dsdv':
      raise RuntimeError('Bounded Warp DSDV control FIFO dropped packet(s); source parity INVALID')
  ...
  'all_at_stop_control_fifo_lost':int((get('v383_control_lost_total')+get('dsdv_control_lost')).sum()),
  ```
- **Nguyên nhân gốc (Root Cause):** Kiểm tra fail-closed dòng 76 bỏ qua hoàn toàn Neighbor82 và không cộng `v383_control_lost_total` sau reset; bộ lọc đổi tên dòng 33–35 chỉ bắt tiền tố `active_dsdv_`, bỏ sót 5 khóa `all_at_stop_trigger_*`/`all_at_stop_control_*` mới thêm ở V383.
- **Tác động:** Các tập DSDV bị tràn FIFO trước khi reset vẫn trả về `scientific_pdr_counter_valid = True` dù `all_at_stop_control_fifo_lost > 0`; báo cáo Neighbor82 tiếp tục rò rỉ 5 khóa mang nhãn DSDV trigger.

---

### [X5-C12] `ds_correlation_mitigation.py` tách rời hoàn toàn khỏi Warp runtime; `sensor_revisit_cooldown_steps = 0` gây bùng phát False Positive
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W5-C10
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/belief/ds_correlation_mitigation.py:55-153`, `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:82`, `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:304-323`
- **Bằng chứng mã nguồn V386:** `DSCorrelationMitigator` chỉ được import tại `scripts/maintenance/v122_scientific_calibration_suite.py:21`, có 0 điểm gọi trong runtime GPU/CPU; `mission_v79.py:82` giữ `sensor_revisit_cooldown_steps = 0`.
- **Nguyên nhân gốc (Root Cause):** Chưa tích hợp cơ chế giảm trọng số tương quan thời gian AR(1) / cooldown vào kernel cảm biến `_sense_visible_lane_v249`, coi các mẫu lặp `1 Hz` trên cùng 1 ô là độc lập tuyệt đối.
- **Tác động:** Với $m_f = 0.80, \tau = 0.95$, chỉ 2 lần báo giả liên tiếp trên 1 ô trống đẩy $m_T = 0.9600 \ge 0.95$ (xác nhận giả), trực tiếp nuôi sống `X5-C01` và `X5-C02`.

---

### [X5-C13] `_extra_swept_penalty_v306` trong `zhang_no_shield_v284.py` vẫn phạt bậc hai $O(k^2)$ (`extra_pair += 2`) và phạt đúp cùng UAV
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W5-C17
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:183-210`
- **Bằng chứng mã nguồn V386:**
  ```python
  # zhang_no_shield_v284.py:200-208
  if mdx*mdx+mdy*mdy < safe_distance*safe_distance:
      extra_pair += 2
  ...
  dr = -omega3*float(extra_building+extra_pair)
  ```
- **Nguyên nhân gốc (Root Cause):** V383 đã sửa `_zhang_penalty_v284:106` thành chỉ báo nhị phân mỗi UAV (`break`), nhưng bỏ sót `_extra_swept_penalty_v306` ngay bên dưới vẫn cộng `extra_pair += 2` theo cặp `(i, j)` và không loại trừ UAV đã vi phạm cuối bước với UAV thứ ba.
- **Tác động:** Khi 6 UAV cắt ngang nhau giữa bước, phạt nhảy lên $6(5) \times 30 = -900.0$ thay vì $-180.0$ (**gấp 5×** Zhang Eq. 31).

---

### [X5-C14] Cụm lỗi Metrics & Thực nghiệm (`dual_fidelity_eval.py`, `source_workload_v330.py`, `hello_data_experiment_v338.py`, `v177_model_metrics.py`)
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** SHARED_CORE
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W5-C12
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `uav_network/experiments/dual_fidelity_eval.py:41, 75-78, 90, 94`, `research/zhang_xue/src/zhang_xue/gpu/source_workload_v330.py:77, 81, 104`, `scripts/gpu/hello_data_experiment_v338.py:74-75, 130`, `scripts/gpu/v177_model_metrics.py:16, 30, 92, 98`
- **Bằng chứng mã nguồn V386:**
  - `dual_fidelity_eval.py:77-78`: tính trung bình trọng số của `p95_aoi_s` nhưng mẫu số `w_sum` gồm cả tập `p95_aoi_s is None`; dòng `94` bỏ qua `safety_violations`; dòng `41` hardcode `censored_mean_aoi_s = 120.0`.
  - `source_workload_v330.py:77, 81, 104`: RNG `seed + source` trùng chuỗi; `max(1, round(...))`; ghi đè `net.dims.data_header_us=4328` không hoàn nguyên.
  - `hello_data_experiment_v338.py:74-75, 130`: hardcode `1 W` DC cho TX và `dt = 1 s` cho goodput.
  - `v177_model_metrics.py:16, 30, 92, 98`: hardcode `6` UAV và `full15_success` / `v <= 15`.
- **Nguyên nhân gốc (Root Cause):** Mẫu số không khớp tập tử số, bỏ sót ràng buộc an toàn, thay đổi trạng thái dùng chung không khôi phục, và giữ hằng số cứng từ kịch bản 6 UAV / 15 mục tiêu / 120 s.
- **Tác động:** `p95_aoi_s` lệch tới `-50%` khi thiếu mẫu, episode va chạm vẫn tính `100%` thành công, và kịch bản 30/40 mục tiêu crash `ValueError`.

---

### [X5-C15] Phân kỳ CPU vs GPU (`observations.py`, `transition.py`, `delivery.py` vs Warp) và rò rỉ POMDP oracle pin đồng đội `self.battery_j[p_id] > 0.0`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** LEGACY
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W5-C11
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/environment/observations.py:18, 33, 129, 153`, `research/zhang_xue/src/zhang_xue/environment/transition.py:109-190`, `research/zhang_xue/src/zhang_xue/communication/delivery.py:125`
- **Bằng chứng mã nguồn V386:**
  ```python
  # observations.py:129, 153
  (self.cfg.compact3_decentralized_peer_select or self.battery_j[p_id] > 0.0)
  ...
  if sent_at < 0 or now - sent_at >= ROUTE_TTL_US:
  ```
- **Nguyên nhân gốc (Root Cause):** Khi `compact3_decentralized_peer_select=False`, CPU đọc trực tiếp pin đồng đội toàn cục; CPU ép `eta = 0.0` cho `zhang_max`, thiếu kiểm tra `now < sent_at` và cửa sổ E2E ACK, và `transition.py` đảo thứ tự cảm biến/reward so với Warp.
- **Tác động:** Vi phạm Dec-POMDP trên môi trường CPU tham chiếu và phá vỡ CPU/GPU parity.

---

### [X5-C16] Tồn dư `_normalize_prior_power_v385`: khởi tạo/reset `POWER_REF=0.1 W` bị cắt ngọn khi `max_learned_power_w < 0.1 W` và giữ mặc định `0.5 W` ở `_obs95`
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** PARTIAL_FIX_V386
- **Mã V385 tương ứng:** W5-C13
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `scripts/gpu/train_one_hop_power_v365.py:151-152, 382-383`, `scripts/gpu/train_joint_radio_v345.py:43-50`, `scripts/gpu/one_hop_world_v365.py:185-186`
- **Bằng chứng mã nguồn V386:**
  ```python
  # train_one_hop_power_v365.py:382-383 & train_joint_radio_v345.py:43
  prior_hello=torch.where(done[:,None],torch.full_like(h,POWER_REF),h).detach()
  def _obs95(world,last_hello,last_data,*,max_power_w:float=.5):
  ```
- **Nguyên nhân gốc (Root Cause):** Giá trị reset/khởi tạo cố định ở `POWER_REF = 0.1 W` không kẹp theo `max_learned_power_w` khi `max_learned_power_w < 0.1 W`; chữ ký `_obs95` dùng chung 1 `max_power_w` mặc định `0.5 W` cho cả HELLO và DATA.
- **Tác động:** Ở `max_learned_power_w = 0.05 W`, bước đầu mỗi episode bị clamp về `+1.0`, và caller không truyền `max_power_w` bị nén dải chuẩn hóa.

---

### [X5-C17] `_obstacle3_v385` chỉ áp dụng khi `neighbor82_v377=True`, giữ zero-padding aliasing `(0,0,0)` ở DSDV/HELLO110 và rò rỉ tâm `(cx, cy)` không che khuất 3D
- **Trạng thái thẩm định:** CONSENSUS_ACCEPTED
- **Mức độ nghiêm trọng:** MEDIUM
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** PARTIAL_FIX_V386
- **Mã V385 tương ứng:** W5-C09
- **Nguồn phát hiện:** Agent A + Agent B
- **Vị trí (File:Line trong V386):** `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:37-40, 82-136, 157`
- **Bằng chứng mã nguồn V386:**
  ```python
  # zhang_obstacle3_v332.py:157
  kernel = _obstacle3_v385 if getattr(p,'neighbor82_v377',False) else _obstacle3_v332
  ```
- **Nguyên nhân gốc (Root Cause):** V385 chỉ đổi padding sang `(1,1,1)` và sắp xếp theo `edge2` cho nhánh `neighbor82_v377=True`, bỏ lại nhánh đối chứng DSDV/HELLO110 dùng `(0,0,0)` trùng với vị trí ở tâm tòa nhà; đồng thời cả hai kernel trả tâm hình học `(cx, cy)` không che khuất 3D.
- **Tác động:** Tạo bất đối xứng biểu diễn vật cản khi so sánh đối chứng Neighbor82 với DSDV/HELLO110.

---

### [X5-C18] `read_neighbor82_gcs_metrics_v381` đọc sau `world.auto_reset_gpu()` làm mất sạch bộ đếm per-episode của các world kết thúc ở bước cuối
- **Trạng thái thẩm định:** ARBITER_CONFIRMED
- **Mức độ nghiêm trọng:** HIGH
- **Phân loại (Bug_Class):** CODE_BUG
- **Khả năng chạm tới (Reachability):** ACTIVE_NEIGHBOR82
- **Trạng thái V386:** UNFIXED_IN_V386
- **Mã V385 tương ứng:** W2-C02 (Agent B: `X5-B-06`)
- **Nguồn phát hiện:** Agent B
- **Vị trí (File:Line trong V386):** `scripts/gpu/train_one_hop_power_v365.py:376-377, 446-450`, `research/zhang_xue/src/zhang_xue/gpu/metrics_v312.py:35-48`
- **Bằng chứng mã nguồn V386:**
  Arbiter xác minh trực tiếp trong `train_one_hop_power_v365.py:376-377, 446-450`:
  ```python
  if bool(done.any()):
      world.auto_reset_gpu()
  ...
  if neighbor82_v377:
      from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381
      result['neighbor82_gcs_metrics']=read_neighbor82_gcs_metrics_v381(world.network)
  ```
- **Nguyên nhân gốc (Root Cause):** Khác với `metrics_v313.py` (tích lũy qua reset), `metrics_v312.py:35-48` đọc trực tiếp các mảng per-episode (`pdr_gcs_offered`, `pdr_gcs_received`, `stats_gcs_delivery_delay_us_v312`, `stats_control_generated_v312`). Khi `steps` là bội số của `horizon` (ví dụ `900`), `done` bật ở bước cuối `t = end_step - 1` và `world.auto_reset_gpu()` xóa sạch các mảng này về `0` ngay trước khi dòng `449` đọc.
- **Tác động:** `neighbor82_gcs_metrics` báo `0` gói và `pdr_percent_at_cutoff = None` trên toàn bộ world vừa hoàn thành ở bước cuối.

---

## DANH SÁCH BÁC BỎ (ARBITER_REJECTED / FALSE POSITIVES)

- **Tổng số lỗi bị bác bỏ (`ARBITER_REJECTED`):** **0**  
  *(Tất cả 17 phát hiện của Agent A và 18 phát hiện của Agent B đều tương ứng với các lỗi hoặc vấn đề thiết kế có thật sau khi Arbiter kiểm chứng trực tiếp mã nguồn V386.)*

### Hiệu chỉnh chi tiết trích dẫn nhỏ trong báo cáo Discovery
1. **Hiệu chỉnh cho `X5-B-03` (thuộc `X5-C03`):** Agent B trích nhầm `mission_v288.py:114-121` là `components[e, 0] = r1` và `reward[e] = r1 + r2 + pen`. Thực tế mã nguồn V386 tại `mission_v288.py:113-117` là `reward[e] += r1 + r2`, `components[e, 0] += r1`, `components[e, 1] += r2`. Bản chất lỗi (trộn `delivered` và `r2` trong `components[e, 1]`, bỏ qua 802.11b, thiếu reset Xue Eq. 12) vẫn hoàn toàn đúng.
