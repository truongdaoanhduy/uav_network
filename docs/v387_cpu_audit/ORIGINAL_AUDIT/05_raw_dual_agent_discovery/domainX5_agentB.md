# Báo cáo Kiểm toán Độc lập Phase 1 (Agent B) — V386 Domain X5
**Phạm vi:** Dempster-Shafer (DS) Evidence Theory, Age of Information (AoI), Reward Hacking & Miễn trừ IDLE V386, POMDP Privacy/Decentralization, CPU/GPU Parity, Metrics & Experiments (đối chiếu Zhang et al., IEEE T-IV 2024 & Xue et al., Electronics 2026).  
**Mã nguồn kiểm toán (READ-ONLY):** `V386_FULL_SOURCE_99_ISSUE_CPU_EVIDENCE_20261210/SOURCE`  
**Vai trò:** Discovery Agent B (Độc lập hoàn toàn, không đọc báo cáo Agent A).

---

## 1. Tóm tắt Điều hành & Thẩm định Trực tiếp các Sửa đổi V386

### 1.1. Kiểm chứng 3 Sửa đổi Trọng tâm của V386 trong Domain X5
1. **`funded_idle_baseline_v386` (`scripts/gpu/one_hop_energy_ledger_v386.py:56-67`) & `debit_actual_radio_v383` (`research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py:49-54`):**
   - **Đánh giá:** **ĐÃ VÁ ĐÚNG TRÊN NHÁNH ACTIVE NEIGHBOR82** (`train_one_hop_power_v365.py:337`). Bằng cách tính `idle_exposure = idle_w * clamp(dt_s - tx_us * 1e-6, min=0.)` và kẹp `exempt = min(listen, idle_exposure)` **theo từng UAV** với mặt nạ `funded = pre_active & (preflight_retire_v383 == 0)` và xóa về `0` khi `failed == 1`, V386 đã triệt tiêu hoàn toàn: (i) chiết khấu 20–32% cho TX airtime, (ii) trợ cấp chéo từ UAV preflight-retire/chết sang đồng đội, và (iii) ô nhiễm `radio_idle_baseline_exempt_j` trên world `failed`.
   - **Tồn dư:** Nhánh `train_joint_radio_v345.py:189-190` vẫn chưa nối `funded_idle_baseline_v386` (`X5-B-16`), và chính việc loại bỏ thuế `-12.0/step` IDLE trên Neighbor82 khiến lỗ hổng Hover/Gossip Count-Farming (`X5-B-01`) trở nên siêu lợi nhuận hơn (tỷ lệ lợi nhuận/chi phí đạt **900×**).
2. **`mission_v288.py` UQ8.8 `/ 256.0` (`research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:56, 66-68, 127`):**
   - **Đánh giá:** **VÁ DỞ DANG (`PARTIAL_CPU_FIX`)**. V386 đã thêm `factor = 1.0 if static_raw_count != 0 else 1.0/256.0`, nhưng: (i) **vẫn bỏ sót suy giảm AoI `wp.exp(-eta * age)`** trong `mission_v288.py:66-68` (gây sai lệch `+0.6069` ở $m(F)$ tại `age=100 s, eta=0.02` so với `_fuse_uq88_v364`/`_reward_v79`), và (ii) **`mac_delivery_v383.py:196-203` chưa chia `/ 256.0`**, vẫn phóng đại `gcs_max_gain_v364`/`peer_max_gain_v364` lên **256×** ở chế độ `static_raw_count=False` (`X5-B-04`).
3. **`one_hop_episode_metrics_v383.py` `counts` (`scripts/gpu/one_hop_episode_metrics_v383.py:6, 24-29, 40`):**
   - **Đánh giá:** **VÁ DỞ DANG (`PARTIAL_CPU_FIX`)**. Lỗi chia sai mẫu số khi `targets == 0` đã được vá sạch bằng `state['counts'][key]`, nhưng module vẫn đọc `gcs_tp`/`gcs_fp_ever` (chốt vĩnh viễn) thay vì trạng thái active `gcs_tp_active`/`gcs_fp`, và không tách `mission_return` khỏi shaped `return` (`X5-B-08`).

### 1.2. Thẩm định Khoa học 5 Phản biện Chính của Tác giả V386 (`W4-C03`, `W4-C09`, `W5-C01`, `W5-C02`, `W5-C03`)
Truy vết trực tiếp luồng dữ liệu thực thi trên Neighbor82 V386 xác nhận `mission_v288.py` **100% ĐANG CHẠY TÍCH CỰC (`ACTIVE_NEIGHBOR82`)**:
`train_one_hop_power_v365.py:134` (`make_one_hop_world_v365` → `OneHopWorldV365` kế thừa `RadioListenWorldV345`) → `train_one_hop_power_v365.py:271` (`world.step_radio_power`) → `radio_listen_world_v345.py:72` (`apply_zhang_reward_v288(self)`) → `mission_v288.py:114-121` (ghi đè `world.buffers['reward'] = r1 + r2 + pen`) → `train_one_hop_power_v365.py:333, 339` (`reward = mission + shaping`).

| ID V385 | Phản biện của tác giả V386 (`FINAL_REPORT` & CSV) | Phán quyết Độc lập của Agent B | Phân loại (`Bug_Class`) |
|---|---|---|---|
| **W5-C01** | "Replayed identical packet không tăng `gcs_max_gain`; mẫu cảm biến mới tăng count theo thiết kế." | **BÁC BỎ PHẢN BIỆN.** Không cần replay gói cũ: 1 UAV đứng yên 1 chỗ trên 12 ô trống (`R=100 m`) sinh mẫu mới mỗi giây (`static_raw_count=True, cooldown=0`) → thu `+36.0/step` (`+32,400`/episode) với chi phí TX `-0.04/step` (**900×**), đè bẹp toàn bộ phần thưởng tìm 15 mục tiêu (`+150`). | `CODE_BUG` (`X5-B-01`) |
| **W4-C03 / W5-C02** | "UQ8.8 đã sửa; `r2` không latch và bỏ qua `truth` là bám sát Zhang Eq.(28) (`RESEARCH_DESIGN`)." | **CHẤP NHẬN MỘT PHẦN, BÁC BỎ PHẦN LATCH.** Bỏ qua `truth[e,c]` đúng là lựa chọn thiết kế bám Zhang Eq.(28) (`RESEARCH_DESIGN`). Nhưng việc `above[e,c]` bị **unlatch** khi 1 lượt miss (`1-p_d=0.15`) kéo $m(F)$ tụt từ `0.9600` xuống `0.8276` rồi hit tiếp kéo lên `0.9612` tạo farm `+10.0` lặp lại nhiều lần trên **cùng 1 ô** (trung bình `1.221` lần, tối đa `6` lần/100 s) là lỗi khai thác phần thưởng thực thụ. | `CODE_BUG` (unlatch) + `RESEARCH_DESIGN` (truth-gate) (`X5-B-02`) |
| **W4-C09 / W5-C03** | "Reward đội tập trung (CTDE) không phải rò rỉ Actor observation; không có double-credit." | **CHẤP NHẬN PHẦN CTDE/PRIVACY, PHÁT HIỆN BUG TELEMETRY.** Tác giả đúng ở hai điểm: (1) reward tập trung không rò rỉ vào tensor quan sát của Actor, và (2) `reward[e]` bị ghi đè (`= r1 + r2 + pen`) nên không cộng đúp `r_tp` của `_reward_v79` vào scalar `reward[e]`. Tuy nhiên: (a) `components[e, 1] += r2` (`mission_v288.py:117`) **làm hỏng** bộ đếm thành phần `reward_components[:, 1]` (`CODE_BUG`), và (b) chọn team belief bỏ qua mạng 802.11b hay GCS-only belief là `RESEARCH_DESIGN` cần tuyên bố rõ vì nó tách rời mục tiêu khám phá khỏi kênh truyền thông. | `CODE_BUG` (`components[e,1]`) + `RESEARCH_DESIGN` (CTDE team vs GCS) (`X5-B-03`) |

---

## 2. Thống kê Tổng hợp Phát hiện (18 Lỗi/Vấn đề)

- **Tổng số phát hiện:** **18** (`X5-B-01` → `X5-B-18`)
- **Theo Severity:** `CRITICAL`: **2** | `HIGH`: **12** | `MEDIUM`: **4**
- **Theo Reachability:** `ACTIVE_NEIGHBOR82`: **12** | `SHARED_CORE`: **4** | `LEGACY`: **2**
- **Theo Bug_Class:** `CODE_BUG`: **14** | `CODE_BUG` + `RESEARCH_DESIGN`: **3** | `RESEARCH_DESIGN`: **1**

---

## 3. Chi tiết các Phát hiện Kiểm toán (Domain X5)

### [X5-B-01] Hover Count-Farming & 5× Peer Gossip-Farming vô hạn qua `gcs_max_gain_v364`/`peer_max_gain_v364` (trầm trọng hơn sau `funded_idle_baseline_v386`)
- **Severity:** `CRITICAL`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `OPEN_UNFIXED` (tác giả V386 xếp `NOT_INDEPENDENTLY_VERIFIED` và phản biện tại `FINAL_REPORT:47`)
- **Prior_V385_ID:** `V385-W5-C01`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:196-203`
  - `scripts/gpu/train_joint_radio_v345.py:86`
  - `scripts/gpu/train_one_hop_power_v365.py:337-342`
- **Trích dẫn mã nguồn V386:**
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

# train_joint_radio_v345.py:86
shaping = 2.*novel_entries + .2*peer_novel_entries - 10.*avoidable_energy - .02*tries
```
- **Nguyên nhân gốc & Bác bỏ phản biện V386:**
  Tác giả V386 lập luận rằng *"replayed identical packet không tăng `gcs_max_gain`; mẫu cảm biến mới tăng count theo thiết kế"*. Lập luận này bỏ qua cơ chế cộng tuyến tính không chặn trên (`2.0 * gain_counts` cho GCS và `0.2 * gain_counts` cho mỗi peer) kết hợp với `static_raw_count=True`, `ds_aoi_eta=0.0`, `sensor_revisit_cooldown_steps=0` trên Neighbor82: một UAV chỉ cần **treo lơ lửng bất động** tại 1 vị trí trong tầm phủ sóng GCS và đồng đội. Mỗi giây, cảm biến quét lại đúng các ô cũ đã bão hòa niềm tin ($m(E) > 0.999999, m(U) < 10^{-10}$, hoàn toàn **không có thêm thông tin Shannon hay giảm bất định DS**), nhưng `np_v` hoặc `nn_v` vẫn tăng thêm `+1` mỗi ô mỗi giây.
- **Bằng chứng toán học / Phản ví dụ:**
  - Tại độ cao `100 m` (`fov_radius_m = 100 m`, ô lưới `50 m`), 1 UAV treo tại `(500, 500)` bao phủ đúng **12 ô** (`(cx-500)^2 + (cy-500)^2 <= 100^2`).
  - Mỗi giây đứng yên: gửi trực tiếp về GCS tạo `gcs_max_gain = 12` → thưởng **`+24.0/step`**. Nếu phát lần lượt sang 5 đồng đội (mỗi peer giữ một `ledger` riêng nên `prev_pmax/prev_nmax` tăng độc lập ở cả 5 peer!) → thưởng thêm `0.2 * 5 * 12 = +12.0/step`. Tổng cộng **`+36.0/step`**.
  - Chi phí năng lượng TX (sau khi V386 hoàn thiện `funded_idle_baseline_v386` miễn trừ 100% IDLE): ~4 ms DATA ở 1 W DC = `0.004 J` → phạt chỉ `-10 * 0.004 = -0.04/step` (**tỷ lệ lợi nhuận/chi phí = 900×**).
  - Sau 900 giây, 1 UAV đứng yên trên đất trống thu **`+32,400` điểm** — gấp **216 lần** tổng phần thưởng Zhang `r2` của việc tìm thấy cả 15 mục tiêu trong toàn bản đồ (`15 * 10 = +150`). Chỉ cần hover 16 giây là vượt toàn bộ nhiệm vụ tìm kiếm.

---

### [X5-B-02] Phần thưởng `r2` (`OMEGA2_V288 = 10.0`) bị unlatch gây farm lặp lại trên cùng 1 ô & bỏ qua `truth[e,c]` trong `mission_v288.py`
- **Severity:** `CRITICAL`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `PARTIAL_CPU_FIX` (V386 chỉ sửa `/256.0` UQ8.8, giữ nguyên unlatched `above[e,c]`)
- **Prior_V385_ID:** `V385-W4-C03`, `V385-W5-C02`
- **Bug_Class:** `CODE_BUG` (phần unlatched oscillation farming) + `RESEARCH_DESIGN` (phần không điều kiện hóa theo `truth[e,c]`)
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:76-82`
  - `scripts/gpu/radio_listen_world_v345.py:72, 79`
- **Trích dẫn mã nguồn V386:**
```python
# mission_v288.py:76-82
mf = mass[0]
mu = mass[2]
r1 += OMEGA1_V288 * (prev_u[e, c] - mu)
prev_u[e, c] = mu
now_above = wp.uint8(1) if mf >= confirm else wp.uint8(0)
if now_above != wp.uint8(0) and above[e, c] == wp.uint8(0):
    r2 += OMEGA2_V288
above[e, c] = now_above
```
- **Nguyên nhân gốc & Thẩm định phản biện V386:**
  - **Phần `RESEARCH_DESIGN`:** Zhang et al. (2024) Eq. (28) định nghĩa $r_{2,t} = \omega_2 \sum \mathbb{1}[m^t(F) \ge \tau \land m^{t-1}(F) < \tau]$ không dùng `truth[e, c]`. Do đó việc không kiểm tra `truth[e, c]` đúng là bám sát công thức gốc Zhang (tuy nhiên cần lưu ý rằng vì `mission_v288.py` ghi đè `_reward_v79`, mọi hình phạt False Positive `r_fp` đều bị xóa bỏ, khiến báo động giả cũng nhận `+10.0` miễn phí).
  - **Phần `CODE_BUG`:** Khi `above[e, c] = now_above` không được chốt (unlatched) và cũng không có cơ chế gỡ mục tiêu theo Xue (2026) Eq. (12), một lượt cảm biến trượt ($1 - p_d = 0.15$) làm tụt $m(F)$ xuống dưới $\tau = 0.90$, reset `above[e, c] = 0`, rồi lượt trúng tiếp theo ($p_d = 0.85$) lại trả thêm `+10.0` trên **chính ô đã xác nhận đó**.
- **Bằng chứng toán học / Phản ví dụ (`m_f = m_e = 0.80, tau = 0.90, p_d = 0.85`):**
  - $(N_+=2, N_-=0) \implies m(F) = 0.9600 \ge 0.90$ → **`r2 += 10.0`** (`above=1`).
  - Lượt sau miss: $(N_+=2, N_-=1) \implies m(F) = 0.827586 < 0.90$ → `above` bị reset về `0`.
  - Lượt sau hit: $(N_+=3, N_-=1) \implies m(F) = 0.961240 \ge 0.90$ → **`r2 += 10.0` lần 2**.
  - Tiếp tục $(3,2) \to 0.832215 < 0.90 \to (4,2) \to 0.961479 \ge 0.90$ → **`r2 += 10.0` lần 3**.
  - Mô phỏng Monte Carlo 10.000 lần (hover 100 bước trên 1 mục tiêu thật với $p_d=0.85$): số lần kích hoạt `r2` trung bình = **`1.221`** (tối đa **`6` lần = `+60.0`** trên cùng 1 ô), xác suất farm $\ge 2$ lần là **`18.4%`**.

---

### [X5-B-03] Thẩm định `mission_v288.py`: Hỏng mảng `reward_components[:, 1]` (`+= r2`), bỏ qua mạng 802.11b và thiếu reset ô theo Xue Eq. (12)
- **Severity:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `OPEN_UNFIXED` (tác giả V386 phản biện tại `FINAL_REPORT:46, 49`)
- **Prior_V385_ID:** `V385-W4-C09`, `V385-W5-C03`
- **Bug_Class:** `CODE_BUG` (`components[e, 1] += r2`) + `RESEARCH_DESIGN` (CTDE team reward vs GCS-only & Xue Eq.12)
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:64-73, 114-121`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:512-525`
- **Trích dẫn mã nguồn V386:**
```python
# mission_v288.py:64-72 & 115-121
for u in range(N_UAV):
    if net.ledger_gen[e, u, u, c] < 0:
        continue
    plus = float(net.ledger_pos[e, u, u, c]) * factor
    minus = float(net.ledger_neg[e, u, u, c]) * factor
...
components[e, 0] = r1
components[e, 1] += r2
components[e, 3] = pen
components[e, 6] = r1 + r2 + pen
reward[e] = r1 + r2 + pen
```
- **Nguyên nhân gốc & Thẩm định khoa học:**
  1. **Phần `CODE_BUG` (đã xác nhận chắc chắn):** Trước khi `apply_zhang_reward_v288` chạy, `_reward_v79` đã ghi `components[e, 1] = delivered` (GCS TP reward). Dòng `mission_v288.py:117` dùng `+= r2` thay vì `= r2`, trộn lẫn GCS `delivered` của V79 với team `r2` của V288 trong cùng một cột telemetry `reward_components[:, 1]`, làm gãy bất biến kế toán `components[e, 0] + components[e, 1] + components[e, 3] == components[e, 6]`.
  2. **Phần bác bỏ cáo buộc cũ về Actor Oracle (`W4-C09`) & Double-Credit scalar (`W5-C03`):** Tác giả V386 đúng khi chỉ ra rằng: (i) `reward[e] = r1 + r2 + pen` ghi đè hoàn toàn `reward[e]` của `_reward_v79` nên không cộng đúp `r_tp` vào scalar `reward[e]`; và (ii) reward tập trung (CTDE) chỉ đưa vào Critic khi huấn luyện, không rò rỉ vào quan sát phi tập trung của Actor.
  3. **Phần `RESEARCH_DESIGN` cần minh bạch:** Vì `mission_v288.py` đọc trực tiếp `net.ledger_pos[e, u, u, c]` (bỏ qua hoàn toàn mất gói 802.11b và việc gói có tới GCS hay không) và không thực hiện reset ô xác nhận $\pi_1 \leftarrow 0, \pi_0 \leftarrow 1, \pi_\phi \leftarrow 0$ theo Xue (2026) Eq. (12), phần thưởng khám phá (`r1, r2`) hoàn toàn tách rời khỏi mạng truyền thông; động lực duy nhất để UAV phát gói về GCS nằm ở hạng tử shaping `2.0 * gcs_max_gain_v364` (vốn đang bị `X5-B-01`).

---

### [X5-B-04] Bản vá V386 UQ8.8 `/256.0` trong `mission_v288.py` bỏ sót suy giảm AoI `wp.exp(-eta * age)` và `mac_delivery_v383.py` vẫn phóng đại 256×
- **Severity:** `HIGH`
- **Reachability:** `SHARED_CORE`
- **V386_Status:** `PARTIAL_CPU_FIX`
- **Prior_V385_ID:** `V385-W5-C14`, `V385-W4-C03`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:56, 64-73, 127`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:196-203`
  - Đối chiếu chuẩn: `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:384-385, 441-442`
- **Trích dẫn mã nguồn V386:**
```python
# mission_v288.py:64-70 (V386 chỉ thêm factor = 1.0/256.0, THIẾU wp.exp(-eta * age)!)
factor = 1.0 if static_raw_count != 0 else (1.0 / 256.0)
for u in range(N_UAV):
    if net.ledger_gen[e, u, u, c] < 0:
        continue
    plus = float(net.ledger_pos[e, u, u, c]) * factor
    minus = float(net.ledger_neg[e, u, u, c]) * factor

# Đối chiếu mission_v79_kernels.py:441-442:
age = wp.max(0.0, float(t - int(net.ledger_gen[e, u, u, cid])))
discount = 1.0 if static_raw_count != 0 else wp.exp(-eta * age) * (1.0 / 256.0)
```
- **Nguyên nhân gốc & Phản ví dụ số:**
  1. Trong chế độ UQ8.8 (`static_raw_count=False, eta=0.02`), giá trị lưu trong `ledger_pos/neg` chỉ bị suy giảm tại thời điểm cảm biến ghi mới (`_sense_visible_lane_v249:328`), còn khi đọc ra ở bước sau `t > ledger_gen`, cả `_fuse_uq88_v364` và `_reward_v79` đều phải nhân `wp.exp(-eta * age) * (1.0 / 256.0)`. Bản vá V386 trong `mission_v288.py:64-68` quên nhân `wp.exp(-eta * age)`!
     - **Phản ví dụ:** Ô có `p=2, n=0` lưu lúc `t=1` (`ledger_pos=512`). Tại `t=101` (`age=100 s, eta=0.02`): `_fuse_uq88_v364` tính $p = 2 e^{-2} = 0.2707 \implies m(F) = 0.3531, m(U) = 0.6469$; trong khi `mission_v288.py` tính $p = 2.0 \implies m(F) = 0.9600, m(U) = 0.0400$ (**sai số `+0.6069` ở $m(F)$**, giữ ô ở trạng thái xác nhận vĩnh viễn không suy giảm!).
  2. Trong `mac_delivery_v383.py:196-203`, khi `static_raw_count=False`, mỗi 1 mẫu cảm biến mới tăng `ledger_pos` lên `256` đơn vị UQ8.8, làm `gain_counts = 256` và `gcs_max_gain_v364` cộng **`+256`** thay vì `+1` (thưởng GCS phóng đại **256×** thành `+512.0` cho 1 mẫu đơn lẻ!).

---

### [X5-B-05] Pha loãng `mean_p_hello_w`/`mean_p_data_w` bởi UAV chết ép về `P_MIN = 0.025 W` làm sập `compare_rf100_learner_v375.py` & sai đơn vị `active_uav_seconds`
- **Severity:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `OPEN_UNFIXED` (CSV ghi `PARTIAL_CPU_FIX`: *"UAV dead in power mean still untested"*)
- **Prior_V385_ID:** `V385-W5-C15`, `V385-W2-C04`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `scripts/gpu/train_one_hop_power_v365.py:261-270, 307, 436-437`
  - `scripts/gpu/compare_rf100_learner_v375.py:63-66`
- **Trích dẫn mã nguồn V386:**
```python
# train_one_hop_power_v365.py:261-270, 307, 436-437
active=obs[...,9].detach().cpu()>.5
h=torch.where(active,h,torch.full_like(h,P_MIN))
d=torch.where(active,d,torch.full_like(d,P_MIN))
...
power_hello_sum+=float(h.sum())
power_data_sum+=float(d.sum())
...
sum_fields['active_uav_seconds']+=int((battery_pre>0).sum())
...
'mean_p_hello_w':power_hello_sum/(envs*6*end_step),
'mean_p_data_w':power_data_sum/(envs*6*end_step),
```
- **Nguyên nhân gốc & Phản ví dụ số:**
  1. UAV đã hết pin (`active == False`) bị ép gán `h = d = P_MIN = 0.025 W` rồi cộng thẳng vào `power_hello_sum`/`power_data_sum` và chia cho `envs * 6 * end_step`.
  2. **Phản ví dụ đánh sập cổng kiểm định:** Ở chế độ `fixed_hello_learn_data` (`CAP = 0.1 W`), nếu chỉ 1/6 UAV cạn pin ở nửa sau episode (450/900 bước), `mean_p_hello_w = (5*900*0.1 + 450*0.1 + 450*0.025) / (6*900) = 0.093750 W`. Độ lệch `|0.093750 - 0.1| = 0.006250 > 1e-6`, làm `compare_rf100_learner_v375.py:63-66` **crash `AssertionError`/`RuntimeError`** ngay lập tức!
  3. Dòng `307` cộng số đếm UAV sống `int((battery_pre>0).sum())` mà không nhân `float(world.params.dt_s)`, sai đơn vị giây nếu `dt_s != 1.0`.

---

### [X5-B-06] `read_neighbor82_gcs_metrics_v381` đọc sau `world.auto_reset_gpu()` làm mất sạch bộ đếm per-episode của các world kết thúc ở bước cuối
- **Severity:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `OPEN_UNFIXED` (CSV ghi `PARTIAL_CPU_FIX`: *"post-reset neighbor metrics still not independently audited"*)
- **Prior_V385_ID:** `V385-W2-C02`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `scripts/gpu/train_one_hop_power_v365.py:376-378, 446-450`
  - `research/zhang_xue/src/zhang_xue/gpu/metrics_v312.py:35-48`
- **Trích dẫn mã nguồn V386:**
```python
# train_one_hop_power_v365.py:376-378 & 446-450
if bool(done.any()):
    world.auto_reset_gpu()
...
if neighbor82_v377:
    from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381
    result['neighbor82_gcs_metrics']=read_neighbor82_gcs_metrics_v381(world.network)
```
- **Nguyên nhân gốc & Tác động:**
  Khác với `metrics_v313.py` (tích lũy vào các mảng `v313_*_total` qua reset), `read_neighbor82_gcs_metrics_v381` (`metrics_v312.py:35-48`) đọc trực tiếp các bộ đếm per-episode (`pdr_gcs_offered`, `pdr_gcs_received`, `stats_gcs_delivery_delay_us_v312`, `stats_control_generated_v312`). Khi `steps` là bội số của `horizon` (ví dụ 900 bước), `done` bật ở bước cuối `t = end_step - 1`, `world.auto_reset_gpu()` xóa sạch các mảng này về `0` ngay trước khi dòng `449` đọc kết quả — khiến `neighbor82_gcs_metrics` báo `0` gói và `pdr_percent_at_cutoff = None` trên toàn bộ world vừa hoàn thành.

---

### [X5-B-07] `metrics_v313.py` tắt hoàn toàn kiểm tra `dsdv_control_lost > 0` trên Neighbor82, bỏ sót `v383_control_lost_total` qua reset và sót đổi tên 5 khóa DSDV
- **Severity:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `OPEN_UNFIXED` (`NOT_INDEPENDENTLY_VERIFIED`)
- **Prior_V385_ID:** `V385-W5-C16`, `V385-W1-C10`, `V385-W1-C11`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:33-35, 74-77, 120-124, 171`
- **Trích dẫn mã nguồn V386:**
```python
# metrics_v313.py:33-35 & 76-77 & 120-124
for key in list(result):
    if key.startswith('active_dsdv_'):
        result['legacy_storage_' + key[len('active_dsdv_'):]] = result.pop(key)
...
if np.any(control_lost > 0) and net.routing_profile == 'dsdv':
    raise RuntimeError('Bounded Warp DSDV control FIFO dropped packet(s); source parity INVALID')
...
'all_at_stop_control_enqueued':int((get('v383_control_enqueued_total')+get('dsdv_control_enqueued')).sum()),
'all_at_stop_control_fifo_lost':int((get('v383_control_lost_total')+get('dsdv_control_lost')).sum()),
'all_at_stop_trigger_generated':int((get('v383_trigger_generated_total')+get('dsdv_trigger_generated')).sum()),
```
- **Nguyên nhân gốc & Tác động:**
  1. **Tắt hoàn toàn kiểm tra tràn FIFO trên Neighbor82 (dòng 76):** Nếu Neighbor82 bị tràn hàng đợi HELLO (`dsdv_control_lost > 0`), `metrics_v313.py` không ném ngoại lệ và cũng **không cộng vào `completed_invalid`/`all_invalid`**, vẫn trả `scientific_pdr_counter_valid = True`!
  2. **Bỏ sót tràn FIFO lịch sử sau reset:** Dòng 76 chỉ kiểm tra `control_lost` (episode hiện tại) mà bỏ qua `get('v383_control_lost_total')` từ các episode đã reset trước đó.
  3. **Rò rỉ tên khóa DSDV trên Neighbor82:** Dòng 33–35 chỉ đổi tên các khóa bắt đầu bằng `active_dsdv_`, bỏ sót 5 khóa `all_at_stop_trigger_*` và `all_at_stop_control_*` mới ở dòng 120–124, khiến báo cáo Neighbor82 vẫn hiển thị các khóa mang ngữ nghĩa DSDV trigger.

---

### [X5-B-08] Tồn dư `one_hop_episode_metrics_v383.py`: vẫn dùng `gcs_tp`/`gcs_fp_ever` (latched) thay vì trạng thái active và trộn lẫn `mission_return` với shaped `return`
- **Severity:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `PARTIAL_CPU_FIX` (V386 đã sửa mẫu số `counts` cho `targets == 0`, chưa sửa `gcs_tp`/`gcs_fp_ever`)
- **Prior_V385_ID:** `V385-W5-C05`
- **Bug_Class:** `CODE_BUG`
- **File:Line:** `scripts/gpu/one_hop_episode_metrics_v383.py:13-22`
- **Trích dẫn mã nguồn V386:**
```python
# one_hop_episode_metrics_v383.py:13-22
tp=int(b['gcs_tp'].numpy()[e].sum())
targets=int(b['truth'].numpy()[e].sum())
record={
    'length_steps':int(b['episode_step'].numpy()[e]),
    'return':float(state['running_return'][e]),
    'gcs_true_positives':tp,
    'gcs_false_positives':int(b['gcs_fp_ever'].numpy()[e].sum()),
    'target_coverage':(float(tp)/float(targets)) if targets>0 else None,
}
```
- **Nguyên nhân gốc & Tác động:**
  1. `gcs_tp` là cờ chốt vĩnh viễn (*ever-confirmed*), không giảm khi mục tiêu mất xác nhận (khác với `gcs_tp_active` dùng để đánh giá `mission_success` trong `_reward_v79`), và `gcs_fp_ever` cũng là *ever-false-positive* thay vì trạng thái cuối episode `gcs_fp`.
  2. `record['return']` chỉ tích lũy `reward` đã cộng shaping (`+2*gcs_max_gain + 0.2*peer_max_gain - ...`), không ghi tách `mission_return`, `mean_aoi`, hay `mission_success_rate`, khiến người dùng không thể tách biệt hiệu năng nhiệm vụ thật với điểm farm shaping.

---

### [X5-B-09] Production Neighbor82 vô hiệu hóa hoàn toàn Xue (2026) AoI-DS (`ds_aoi_eta=0.0`), `mission_v79.py:144` hardcode `aoi_ewma=True`, và count-aging sai lệch `+127.6%` so với Xue Eq. (9)
- **Severity:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `OPEN_UNFIXED` (`NOT_INDEPENDENTLY_VERIFIED`)
- **Prior_V385_ID:** `V385-W5-C06`
- **Bug_Class:** `CODE_BUG` (`aoi_ewma=True` hardcode & sai lệch công thức Eq. 9) + `RESEARCH_DESIGN` (ép `ds_aoi_eta=0.0` cho Zhang MAX)
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py:15-16`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:144`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:328-330, 385`
- **Trích dẫn mã nguồn V386:**
```python
# mission_v79_parameters.py:15-16
if self.zhang_max_fusion_v364 and (not self.static_raw_count or self.ds_aoi_eta != 0.0):
    raise ValueError("V364 Zhang Eq16 MAX requires nondecaying raw cumulative DS sensor counts")

# mission_v79.py:144
aoi_ewma=True, aoi_eta=params.ds_aoi_eta,
```
- **Nguyên nhân gốc & Bằng chứng toán học:**
  1. `mission_v79_parameters.py:15` cấm tuyệt đối `ds_aoi_eta > 0` khi `zhang_max_fusion_v364=True` (bắt buộc trên `OneHopWorldV365`), do đó toàn bộ cơ chế suy giảm theo độ tươi (AoI-DS) của Xue (2026) bị tắt hoàn toàn trên cấu hình production Neighbor82.
  2. `mission_v79.py:144` hardcode `aoi_ewma=True` kể cả khi `static_raw_count=True`, khiến `mac_delivery_v383.py:156-162` đi vào nhánh ghi đè theo `gen > old_g` thay vì hợp nhất đơn điệu `max(pos), max(neg)`.
  3. Ngay cả khi bật `static_raw_count=False, eta=0.02`, Warp suy giảm **số đếm** $(p \cdot e^{-\eta \Delta t}, n \cdot e^{-\eta \Delta t})$ rồi mới tính DS, khác hoàn toàn Xue (2026) Eq. (9) suy giảm **khối xác suất** $(\psi \hat{\pi}_1, \psi \hat{\pi}_0)$: từ `(p=3, n=0)` ($m(F)_0 = 0.9920$), sau `50 s` ($\psi = e^{-1} = 0.3679$), Xue Eq. (9) cho $m(F) = 0.3649$ trong khi Warp count-aging cho $m(F) = 0.8307$ (**sai lệch tương đối `+127.6%`**).

---

### [X5-B-10] Bão hòa `obs[11]` tại 16.7% dung lượng Data-Mule, sai mẫu số `obs[13]` (`/7.0`) và giữ 3 chiều legacy `mission_mask` mâu thuẫn với `hop_mask_v365`
- **Severity:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `OPEN_UNFIXED` (`NOT_INDEPENDENTLY_VERIFIED`)
- **Prior_V385_ID:** `V385-W5-C08`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py:208-216, 232-238`
  - `scripts/gpu/local_power_obs_v376.py:39-43`
- **Trích dẫn mã nguồn V386:**
```python
# mission_v79_reset_obs.py:216 & 238
obs[e, u, 11] = wp.min(1.0, float(dirty_cnt) / float(NUM_CELLS))
...
obs[e, u, 13] = float(rcount) / 7.0
```
- **Nguyên nhân gốc & Tác động:**
  1. Khi `enable_data_mule=True`, `dirty_cnt` đếm trên toàn bộ `N_UAV * NUM_CELLS = 6 * 400 = 2400` mục `(org, cid)`, nhưng dòng `216` chia cho `NUM_CELLS = 400` rồi kẹp `min(1.0, ...)`, làm `obs[11]` bão hòa cứng tại `1.0` ngay khi bộ đệm mới đầy `400 / 2400 = 16.7%`.
  2. Vòng lặp `rcount` (dòng 233–237) bỏ qua `peer == u` nên số nút lân cận tối đa là `6` (5 UAV + 1 GCS), nhưng dòng `238` lại chia cho `7.0` (giá trị cực đại thực tế chỉ đạt `6/7 = 0.857`).
  3. `prune_fixed_radio_obs_v376` (`local_power_obs_v376.py:39-43`) giữ nguyên 3 chiều `mission_mask` legacy (đích `SILENT/GCS/PEER` kiểu cũ cho phép multi-hop DSDV) ngay cạnh 8 chiều `hop_mask_v365` (chỉ 1-hop trực tiếp), gây mâu thuẫn tín hiệu đầu vào Actor.

---

### [X5-B-11] Actor 88D/89D/90D chỉ quan sát duy nhất 1 ô DS cục bộ (`obs[14:16]`), mù hoàn toàn với phần còn lại của FoV và bằng chứng đồng đội
- **Severity:** `HIGH`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `OPEN_UNFIXED` (`NOT_INDEPENDENTLY_VERIFIED`)
- **Prior_V385_ID:** `V385-W5-C07`
- **Bug_Class:** `RESEARCH_DESIGN`
- **File:Line:** `research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py:33-41`
- **Trích dẫn mã nguồn V386:**
```python
# zhang_local_ds_v280.py:33-41
cx = int(wp.clamp(wp.floor(pos[e, u, 0] / 50.0), 0.0, 19.0))
cy = int(wp.clamp(wp.floor(pos[e, u, 1] / 50.0), 0.0, 19.0))
cid = cy * 20 + cx
mass = _fuse_uq88_v364(net, e, u, cid, int(ep_step[e]), logmf, logme, eta, static_raw_count, zhang_max)
out[e, u, 0] = mass[0]  # F
out[e, u, 1] = mass[2]  # U
```
- **Nguyên nhân gốc & Tác động:**
  Trong khi FoV hình tròn bán kính `100 m` quét **12 ô** mỗi bước, Actor chỉ nhận đúng 2 số vô hướng `(m(F), m(U))` của **1 ô tâm duy nhất** dưới bụng UAV và không có bất kỳ tóm tắt không gian nào về các ô chưa khám phá xung quanh hay hướng có bất định cao. Đây là giới hạn kiến trúc biểu diễn (`RESEARCH_DESIGN` kế thừa từ Zhang Eq. 26) làm suy yếu nghiêm trọng khả năng điều hướng tìm kiếm chủ động.

---

### [X5-B-12] Lỗi tồn dư của `_normalize_prior_power_v385`: dùng chung trần cho HELLO/DATA, cắt bão hòa `POWER_REF` khi `max_learned_power_w < 0.1` và bỏ sót `run_joint_radio_cpu_v345`
- **Severity:** `MEDIUM`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `OPEN_UNFIXED` (`NOT_INDEPENDENTLY_VERIFIED`)
- **Prior_V385_ID:** `V385-W5-C13`, `V385-W1-C05`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `scripts/gpu/train_joint_radio_v345.py:30-50, 130, 174`
  - `scripts/gpu/train_one_hop_power_v365.py:151-152, 204, 308, 382-383`
- **Trích dẫn mã nguồn V386:**
```python
# train_joint_radio_v345.py:43-50
def _obs95(world,last_hello,last_data,*,max_power_w:float=.5):
    ...
    h=_normalize_prior_power_v385(last_hello,max_power_w).unsqueeze(-1)
    d=_normalize_prior_power_v385(last_data,max_power_w).unsqueeze(-1)
```
- **Nguyên nhân gốc & Tác động:**
  1. `_obs95` dùng 1 tham số `max_power_w` chung cho cả `last_hello` và `last_data` và giữ giá trị mặc định `0.5 W` (khi `run_joint_radio_cpu_v345` gọi `_obs95` mà không truyền `max_power_w`).
  2. Trong `train_one_hop_power_v365.py:151-152, 382-383`, `prior_hello` và `prior_data` luôn khởi tạo/reset bằng `POWER_REF = 0.1 W`. Khi thử nghiệm trần thấp `max_learned_power_w < 0.1 W` (ví dụ `0.05 W`), giá trị `0.1 W` bị `torch.clamp(..., -1., 1.)` cắt cụt về `+1.0`, đồng thời guard dòng `265` cũng làm crash mode `fixed_100mw` khi `max_learned_power_w < 0.1 W`.

---

### [X5-B-13] `_obstacle3_v385` chỉ áp dụng trên Neighbor82, giữ aliasing `(0,0,0)` ở DSDV/HELLO110 và rò rỉ tâm `(cx, cy)` không che khuất 3D
- **Severity:** `MEDIUM`
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `OPEN_UNFIXED` (`NOT_INDEPENDENTLY_VERIFIED`)
- **Prior_V385_ID:** `V385-W5-C09`
- **Bug_Class:** `CODE_BUG`
- **File:Line:** `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:37-40, 82-100`
- **Trích dẫn mã nguồn V386:**
```python
# zhang_obstacle3_v332.py:37-40 (_obstacle3_v332 dùng cho DSDV/HELLO110)
output[e,u,3*k]=0.0; output[e,u,3*k+1]=0.0; output[e,u,3*k+2]=0.0
# zhang_obstacle3_v332.py:98-100 (_obstacle3_v385 chỉ bật khi Neighbor82)
output[e,u,3*k]=1.0; output[e,u,3*k+1]=1.0; output[e,u,3*k+2]=1.0
```
- **Nguyên nhân gốc & Tác động:**
  Các slot trống trên nhánh DSDV/HELLO110 vẫn điền `(0, 0, 0)`, trùng khít với một tòa nhà nằm đúng tâm vị trí UAV (`edge2=0, dx=0, dy=0`). Ngay cả trong `_obstacle3_v385`, khi bất kỳ cạnh nào của tòa nhà chạm biên FoV 2D (`edge2 <= radius2`), kernel lập tức cung cấp chính xác tâm hình học `(cx, cy)` mà không xét che khuất tầm nhìn 3D (như đã thừa nhận là giả định lý tưởng ở docstring dòng 11–12).

---

### [X5-B-14] `ds_correlation_mitigation.py` không được nối vào runtime GPU; `sensor_revisit_cooldown_steps = 0` gây bùng phát False Positive khi hover
- **Severity:** `HIGH`
- **Reachability:** `SHARED_CORE`
- **V386_Status:** `OPEN_UNFIXED` (`NOT_INDEPENDENTLY_VERIFIED`)
- **Prior_V385_ID:** `V385-W5-C10`
- **Bug_Class:** `CODE_BUG` + `RESEARCH_DESIGN`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/belief/ds_correlation_mitigation.py` (chỉ import duy nhất tại `scripts/maintenance/v122_scientific_calibration_suite.py:21`)
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:82` (`sensor_revisit_cooldown_steps: int = 0`)
- **Nguyên nhân gốc & Tác động:**
  Module giảm tương quan DS (`DSCorrelationMitigator`) hoàn toàn là mã chết đối với mọi pipeline huấn luyện/đánh giá GPU. Với `sensor_revisit_cooldown_steps = 0` và $m_f = m_e = 0.80$, chỉ cần 2 lần báo động giả liên tiếp trên 1 ô trống (xác suất $p_f^2 = 0.0009$ mỗi cặp bước, nhưng tích lũy rất nhanh khi 6 UAV quét 12 ô/s trong 900 bước) là đủ vượt ngưỡng xác nhận $m(F) = 0.96 \ge 0.90$, tạo báo động giả không bị phạt trong `mission_v288.py`.

---

### [X5-B-15] `_extra_swept_penalty_v306` trong `zhang_no_shield_v284.py` vẫn phạt bậc hai $O(k^2)$ (`extra_pair += 2`) và phạt đúp cùng UAV
- **Severity:** `HIGH`
- **Reachability:** `SHARED_CORE`
- **V386_Status:** `OPEN_UNFIXED` (`NOT_INDEPENDENTLY_VERIFIED`)
- **Prior_V385_ID:** `V385-W5-C17`
- **Bug_Class:** `CODE_BUG`
- **File:Line:** `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:120, 144, 201-208`
- **Trích dẫn mã nguồn V386:**
```python
# zhang_no_shield_v284.py:201-208
extra_pair += 2
...
dr = -omega3*float(extra_building+extra_pair)
```
- **Nguyên nhân gốc & Tác động:**
  Trong vòng lặp duyệt từng cặp `(u, peer)`, mỗi cặp vi phạm khoảng cách quét đoạn đều cộng `extra_pair += 2` không loại trừ các UAV đã bị đánh dấu va chạm trước đó (từ bước kiểm tra đầu hoặc từ cặp khác). Khi $k$ UAV va chạm cụm cùng lúc, số lần phạt phình theo $k(k-1) = O(k^2)$ (với $k=6$: `extra_pair = 30`, phạt `-900.0` cho 1 bước!) thay vì tối đa `k` UAV vi phạm (`-180.0`).

---

### [X5-B-16] Nhánh `train_joint_radio_v345.py` chưa tích hợp `funded_idle_baseline_v386`, vẫn chịu phạt `-12.0/step` năng lượng IDLE
- **Severity:** `MEDIUM`
- **Reachability:** `LEGACY`
- **V386_Status:** `OPEN_UNFIXED` (`NOT_INDEPENDENTLY_VERIFIED`)
- **Prior_V385_ID:** `V385-W5-C04` (phần tồn dư), `V385-W2-C09`
- **Bug_Class:** `CODE_BUG`
- **File:Line:** `scripts/gpu/train_joint_radio_v345.py:72-90, 189-190`
- **Nguyên nhân gốc & Tác động:**
  Trong khi `train_one_hop_power_v365.py:337-342` đã dùng `funded_idle_baseline_v386`, hàm `run_joint_radio_cpu_v345` (`train_joint_radio_v345.py:189-190`) vẫn gọi `_reward_from_novel_gcs_evidence_v362` **không truyền `radio_idle_baseline_j`**. Với 6 UAV × `0.2 W` IDLE × `1.0 s` × hệ số phạt `-10.0`, mọi bước sống đều chịu phạt cố định `-12.0/step` (`-10,800`/episode), khuyến khích tự sát sớm để chấm dứt episode.

---

### [X5-B-17] Phân kỳ CPU vs GPU (`observations.py` vs Warp) và rò rỉ POMDP oracle pin đồng đội `self.battery_j[p_id] > 0.0`
- **Severity:** `HIGH`
- **Reachability:** `LEGACY`
- **V386_Status:** `OPEN_UNFIXED` (`NOT_INDEPENDENTLY_VERIFIED`)
- **Prior_V385_ID:** `V385-W5-C11`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/environment/observations.py:87-137` (đặc biệt dòng `129`)
  - Đối chiếu Warp: `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py:194, 240-250`
- **Trích dẫn mã nguồn V386:**
```python
# observations.py:129
(self.cfg.compact3_decentralized_peer_select or self.battery_j[p_id] > 0.0)
and self.net.count_all_dirty_entries_non_oracle(u, p_id) > 0
```
- **Nguyên nhân gốc & Tác động:**
  Khi `compact3_decentralized_peer_select=False`, bộ tạo mặt nạ hành động trên môi trường tham chiếu CPU đọc trực tiếp `self.battery_j[p_id] > 0.0` — trạng thái pin tức thời của UAV đồng đội vốn không thể biết nếu không có gói HELLO mới nhất, vi phạm tính phi tập trung POMDP và tạo phân kỳ mặt nạ hành động so với kernel Warp `_observe_core_v79`.

---

### [X5-B-18] Cụm lỗi tồn đọng ở các script Metrics & Thực nghiệm (`hello_data_experiment_v338.py`, `source_workload_v330.py`, `dual_fidelity_eval.py`)
- **Severity:** `MEDIUM`
- **Reachability:** `SHARED_CORE`
- **V386_Status:** `OPEN_UNFIXED` (`NOT_INDEPENDENTLY_VERIFIED`)
- **Prior_V385_ID:** `V385-W5-C12`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `scripts/gpu/hello_data_experiment_v338.py:74-75`
  - `research/zhang_xue/src/zhang_xue/gpu/source_workload_v330.py:81`
  - `uav_network/experiments/dual_fidelity_eval.py:41`
- **Trích dẫn mã nguồn V386:**
```python
# hello_data_experiment_v338.py:74-75
hello=float(hello_us.sum())*1e-6 + float(delta.sum())
data_ack=float((all_us-hello_us).sum())*1e-6  # DATA/ACK fixed 100mW => 1W DC

# source_workload_v330.py:81
t+=max(1,round(rng.expovariate(rate_per_uav_hz)*1_000_000.0))

# dual_fidelity_eval.py:41
censored_mean_aoi_s: float = 120.0
```
- **Nguyên nhân gốc & Tác động:**
  1. `hello_data_experiment_v338.py:74-75` hardcode hệ số `1.0 W` DC (`1e-6`) cho cả HELLO cơ sở và DATA/ACK, bỏ qua `world.pa_dc_w` thực tế và mọi thay đổi `ack_power_w`/`tx_power_w`.
  2. `source_workload_v330.py:81` làm tròn thời gian đến Poisson về tối thiểu `1 us` bằng `max(1, round(...))`, không đảm bảo tương đương phân phối thời gian liên tục với SimPy khi mật độ cao.
  3. `dual_fidelity_eval.py:41` gán giá trị mặc định cứng `censored_mean_aoi_s = 120.0` (chỉ đúng khi `horizon=120 s`), gây sai lệch im lặng trên các bài toán `horizon=900 s` nếu caller quên truyền trường này.
