# BÁO CÁO KIỂM TOÁN ĐỘC LẬP — V386 DOMAIN X5 (AGENT A)

**Phạm vi kiểm toán:** DS Evidence Theory, Age of Information (AoI), Reward Formulation & Reward Hacking, IDLE Baseline Exemption (`funded_idle_baseline_v386`), POMDP Privacy / Actor Observations, CPU/GPU Parity, Metrics & Experiments trên mã nguồn **V386** (`V386_FULL_SOURCE_99_ISSUE_CPU_EVIDENCE_20261210/SOURCE`), đối chiếu trực tiếp với hai bài báo gốc:
- **Zhang et al. (2024):** *Enhancing Multi-UAV Reconnaissance and Search Through Double-Critic DDPG With Belief Probability Maps*, Drones 2024 (Eq. 16–18, Eq. 26–33).
- **Xue et al. (2026):** *Electronics* 2026, 15, 01875 (Eq. 9–15).

**Nguyên tắc độc lập:** Báo cáo này được thực hiện hoàn toàn độc lập từ mã nguồn V386 (chỉ đọc) và hai bài báo PDF gốc; không đọc bất kỳ báo cáo nào của Agent B.

---

## TÓM TẮT ĐIỀU HÀNH (EXECUTIVE SUMMARY)

Tổng số phát hiện được ghi nhận và phân loại trong Domain X5 (V386): **17 mục (`X5-A-01` đến `X5-A-17`)**, trong đó:
- **Theo trạng thái V386 (`V386_Status`):**
  - `FIXED_WITH_RESIDUAL` (đã vá lỗi lõi V385 nhưng còn biên phụ/nhánh kế thừa): **3 mục** (`X5-A-01`, `X5-A-02`, `X5-A-03` — tương ứng 3 bản vá V386).
  - `OPEN` (chưa vá hoặc phản biện của tác giả bị bác bỏ bằng chứng minh toán học/mã nguồn): **14 mục** (`X5-A-04` đến `X5-A-17`).
- **Theo bản chất (`Bug_Class`):**
  - `CODE_BUG` (lỗi lập trình, lỗ hổng reward hacking không chặn trên, sai mẫu số/công thức metric, lỗi parity/rò rỉ): **13 mục**.
  - `RESEARCH_DESIGN` (lựa chọn mô hình hóa khoa học có cơ sở từ Zhang/Xue nhưng tạo xung đột mục tiêu/thiếu ablation cần công bố rõ): **4 mục** (`X5-A-06`, `X5-A-07`, `X5-A-09`, `X5-A-11`).
- **Theo mức độ (`Severity`):**
  - **CRITICAL (P0):** 1 (`X5-A-04` — `W5-C01` Hover Count-Farming & 5× Peer Gossip-Farming vô hạn).
  - **HIGH (P1):** 10 (`X5-A-05`, `X5-A-06`, `X5-A-08`, `X5-A-09`, `X5-A-10`, `X5-A-12`, `X5-A-13`, `X5-A-14`, `X5-A-15`, `X5-A-16`).
  - **MEDIUM (P2):** 6 (`X5-A-01`, `X5-A-02`, `X5-A-03`, `X5-A-07`, `X5-A-11`, `X5-A-17`).

| ID | Tiêu đề ngắn | Severity | Reachability | V386_Status | Prior_V385_ID | Bug_Class |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `X5-A-01` | `funded_idle_baseline_v386`: vá thành công lỗi lõi nhưng còn over-exempt RX trên bước cạn pin & lệch `train_joint_radio_v345` | MEDIUM | `ACTIVE_NEIGHBOR82` | `FIXED_WITH_RESIDUAL` | `W5-C04` / `W1-C01` | `CODE_BUG` |
| `X5-A-02` | `mission_v288.py`: đã vá `/256.0` UQ8.8 nhưng nhánh `static_raw_count=0` vẫn thiếu suy giảm thời gian `exp(-eta*age)` | MEDIUM | `LEGACY` | `FIXED_WITH_RESIDUAL` | `W4-C03` / `W5-C02` | `CODE_BUG` |
| `X5-A-03` | `one_hop_episode_metrics_v383.py`: đã vá mẫu số `counts` nhưng vẫn đọc `gcs_tp`/`gcs_fp_ever` ever-latched và thiếu AoI/coverage | MEDIUM | `ACTIVE_NEIGHBOR82` | `FIXED_WITH_RESIDUAL` | `W5-C14` | `CODE_BUG` |
| `X5-A-04` | **Hover Count-Farming & 5× Peer Gossip-Farming vô hạn** trong `gcs_max_gain_v364`/`peer_max_gain_v364` (Bác bỏ phản biện `W5-C01`) | **CRITICAL** | `ACTIVE_NEIGHBOR82` | `OPEN` | `W5-C01` | `CODE_BUG` |
| `X5-A-05` | **Discovery Oscillation Farming** do `v288_was_above` không chốt vĩnh viễn trong môi trường 1000 bước, `cooldown=0` | HIGH | `ACTIVE_NEIGHBOR82` | `OPEN` | `W5-C02` | `CODE_BUG` |
| `X5-A-06` | **MDP Objective Conflict**: `mission_v288.py` cộng thưởng toàn đội không cần truyền mạng vào `train_one_hop_power_v365.py` (CTDE hợp lệ nhưng át 96% thưởng GCS) | HIGH | `ACTIVE_NEIGHBOR82` | `OPEN` | `W4-C09` | `RESEARCH_DESIGN` |
| `X5-A-07` | Đồng thời cộng `r2` (team crossing) và `delivered` (GCS `r_tp + w_aoi`) vào `components[e,1]` + thiếu cơ chế reset ô đã xác nhận (Xue Eq. 12) | MEDIUM | `ACTIVE_NEIGHBOR82` | `OPEN` | `W5-C03` | `RESEARCH_DESIGN` |
| `X5-A-08` | `mean_p_hello_w` / `mean_p_data_w` ép UAV đã chết về `P_MIN=0.025 W` và chia cho `envs*6*end_step` làm sai lệch công suất thực | HIGH | `ACTIVE_NEIGHBOR82` | `OPEN` | `W5-C15` | `CODE_BUG` |
| `X5-A-09` | Tắt `ds_aoi_eta=0.0` trên `zhang_max_fusion_v364=True` và EWMA count-aging lệch +63.7%..+390.4% so với Xue Eq. (9) | HIGH | `ACTIVE_NEIGHBOR82` | `OPEN` | `W5-C06` | `RESEARCH_DESIGN` |
| `X5-A-10` | Lỗi chuẩn hóa `obs[11..13]` (bão hòa 16.7%, chia self-slot `7*6*400`, chia `7.0` khi max `6`) và giữ 3 chiều `mask[e,u,0..2]` dư thừa | HIGH | `ACTIVE_NEIGHBOR82` | `OPEN` | `W5-C08` | `CODE_BUG` |
| `X5-A-11` | `zhang_local_ds_v280.py` chỉ cấp 1 ô DS 50 m (1/11 FoV 100 m) cho Actor — đúng Zhang Eq. (26) nhưng lệch FoV tròn 100 m | MEDIUM | `ACTIVE_NEIGHBOR82` | `OPEN` | `W5-C07` | `RESEARCH_DESIGN` |
| `X5-A-12` | `metrics_v313.py` bỏ qua `v383_control_lost_total` trong kiểm tra fail-closed và rò rỉ 5 khóa `all_at_stop_*` vào Neighbor82 | HIGH | `ACTIVE_NEIGHBOR82` | `OPEN` | `W5-C16` | `CODE_BUG` |
| `X5-A-13` | `ds_correlation_mitigation.py` tách rời hoàn toàn khỏi Warp runtime; `sensor_revisit_cooldown_steps=0` cho phép lặp cảm biến tự tương quan | HIGH | `SHARED_CORE` | `OPEN` | `W5-C10` | `CODE_BUG` |
| `X5-A-14` | `_extra_swept_penalty_v306` cộng phạt va chạm cặp theo bậc $O(k^2)$ (`extra_pair += 2`), mâu thuẫn chỉ báo nhị phân mỗi UAV của `_zhang_penalty_v284` | HIGH | `SHARED_CORE` | `OPEN` | `W5-C17` | `CODE_BUG` |
| `X5-A-15` | `dual_fidelity_eval.py` tính trung bình có trọng số của P95, sai mẫu số `w_sum`, lệch `confirmation_precision_pct`; `v177_model_metrics.py` hardcode `15` mục tiêu / `6` UAV | HIGH | `SHARED_CORE` | `OPEN` | `W5-C12` | `CODE_BUG` |
| `X5-A-16` | CPU `observations.py:129` rò rỉ `self.battery_j[p_id] > 0.0` khi `compact3_decentralized_peer_select=False` & sai khác CPU/GPU parity | HIGH | `LEGACY` | `OPEN` | `W5-C11` | `CODE_BUG` |
| `X5-A-17` | Khởi tạo/reset `prior_hello`/`prior_data` về `POWER_REF=0.1 W` gây clamp `+1.0` nếu `max_learned_power_w < 0.1 W`, và `(0,0,0)` zero-padding aliasing trên DSDV/HELLO110 | MEDIUM | `ACTIVE_NEIGHBOR82` | `OPEN` | `W5-C13` / `W5-C09` | `CODE_BUG` |

---

## PHẦN 1: THẨM ĐỊNH TRỰC TIẾP 3 BẢN VÁ V386 THUỘC MIỀN X5

1. **`funded_idle_baseline_v386` (`scripts/gpu/one_hop_energy_ledger_v386.py:56-67` + `scripts/gpu/train_one_hop_power_v365.py:335-342`):**
   - **Đánh giá:** **VÁ THÀNH CÔNG LỖI LÕI (`FIXED_WITH_RESIDUAL`)**. Bản vá loại trừ UAV đã nghỉ trước bước (`preflight_retire_v383 == 0`), trả `0.0` cho world đã `failed`, và tính `idle_exposure = idle_w * clamp(dt_s - tx_us * 1e-6, min=0.0)` rồi giới hạn `exempt = min(listen, idle_exposure)` trên từng UAV. Với mọi UAV hoạt động bình thường (`funded_fraction = 1.0`), `avoidable_energy = tx_j + (rx_w - idle_w) * decoded_s`, đóng triệt để 4 lỗ hổng V385 (`W5-C04`/`W1-C01`): (i) trợ cấp chéo 250 ms khi nghỉ giữa bước, (ii) giảm giá TX 20–32%, (iii) chi phí biên TX âm khi `idle_w > P_tx_dc`, và (iv) ghi nhận miễn trừ giả trên bước `failed`.
   - **Phần tồn dư (`X5-A-01`):** Trên đúng bước cạn pin (`0 < funded_fraction < 1`), `listen` đã nhân `funded_fraction` còn `idle_exposure` không nhân `funded_fraction`, nên `min(listen, idle_exposure)` có thể miễn trừ nhầm phần dư RX decoding `(rx_w - idle_w) * decoded_s * funded_fraction`; ngoài ra `train_joint_radio_v345.py:189-190` chưa áp dụng `radio_idle_baseline_j`, và `effective_runtime_manifest_v378.py` chưa ghi metadata cờ miễn trừ IDLE.

2. **`mission_v288.py` chia `/256.0` nhánh UQ8.8 (`research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:66-68`):**
   - **Đánh giá:** **VÁ ĐÚNG LỖI TỈ LỆ 256× NHƯNG CÒN THIẾU DECAY (`FIXED_WITH_RESIDUAL`)**. Dòng 66–68 đã thêm `factor = 1.0 if static_raw_count != 0 else 1.0/256.0`, khắc phục lỗi phóng đại 256× trên nhánh legacy `static_raw_count=0` (đã có unit test `tests/test_v386_w5_uq88_count_reward.py`). Lưu ý rằng trên nhánh active Neighbor82 (`zhang_max_fusion_v364=True`), `mission_v79_parameters.py:15-16` bắt buộc `static_raw_count=True`.
   - **Phần tồn dư (`X5-A-02`):** Khi `static_raw_count == 0`, `mission_v288.py:66-68` vẫn không nhân hệ số suy giảm theo thời gian `wp.exp(-eta * age)` như `_reward_v79` (`mission_v79_kernels.py:441-442`) và `_fuse_uq88_v364` (`mission_v79_kernels.py:384-385`).

3. **`one_hop_episode_metrics_v383.py` mẫu số `counts` (`scripts/gpu/one_hop_episode_metrics_v383.py:6, 24-29, 37-40`):**
   - **Đánh giá:** **VÁ ĐÚNG MẪU SỐ NHƯNG CÒN LỖI ĐỊNH NGHĨA METRIC (`FIXED_WITH_RESIDUAL`)**. `state['counts'][key]` đã tách mẫu số đếm riêng các tập có giá trị khác `None`, nên `mean_target_coverage` chỉ chia cho các tập có `targets > 0` (đã kiểm chứng bằng `tests/test_v386_w5_coverage_mean.py`).
   - **Phần tồn dư (`X5-A-03`):** Dòng 14 và 18 vẫn đọc `gcs_tp` (ever-latched) và `gcs_fp_ever` thay vì `gcs_tp_active` / `gcs_fp` hiện thời, đồng thời vẫn thiếu các chỉ số bắt buộc của bài toán (AoI, độ phủ bản đồ, năng lượng/pin, tỷ lệ hoàn thành nhiệm vụ).

---

## PHẦN 2: THẨM ĐỊNH CÔNG BẰNG 5 PHẢN BIỆN CỦA TÁC GIẢ V386 (`W4-C03`, `W4-C09`, `W5-C01`, `W5-C02`, `W5-C03`)

### Truy vết chuỗi gọi thực tế của `mission_v288.py` trên nhánh Active Neighbor82
Xác minh trực tiếp trong mã nguồn V386 khẳng định **`mission_v288.py` CÓ ĐƯỢC GỌI VÀ CỘNG TRỰC TIẾP VÀO REWARD CỦA `train_one_hop_power_v365.py`**, nhưng **KHÔNG RÒ RỈ VÀO ACTOR OBSERVATION**:
1. `scripts/gpu/train_one_hop_power_v365.py:134` khởi tạo `world = make_one_hop_world_v365(...)` -> trả về thực thể `OneHopWorldV365` (`scripts/gpu/one_hop_world_v365.py:138`), kế thừa `RadioListenWorldV345` (`scripts/gpu/radio_listen_world_v345.py:17`), kế thừa `DataPowerWorldV343` (`scripts/gpu/data_power_world_v343.py:19`).
2. Ở mỗi bước huấn luyện, `scripts/gpu/train_one_hop_power_v365.py:271` gọi `world.step_radio_power(...)` -> `data_power_world_v343.py:99` gọi `self.step_hello_power(...)` -> `radio_listen_world_v345.py:67-73` gọi `super().step_hello_power(...)` **VÀ NGAY SAU ĐÓ GỌI `apply_zhang_reward_v288(self)`**.
3. `mission_v288.py:113` thực thi `reward[e] += r1 + r2` trực tiếp vào `world.buffers['reward']`. Sau đó `train_one_hop_power_v365.py:333, 339-342` đọc `mission = world.buffers['reward']` và cộng thêm phần định hình truyền thông `2.0*gcs_max_gain + 0.2*peer_max_gain - 10.0*avoidable_energy - 0.02*tries`.
4. **Về Actor observation:** `network_peer_observation_v339.py:34-37` và `zhang_local_ds_v280.py:36-41` chỉ đọc `net.ledger_*[e, u, org, cid]` (sổ cái cục bộ của chính UAV `u`), chướng ngại vật `obstacle3_from_world_v332`, và tư thế đồng đội giải mã từ gói HELLO `hello_rx_pose`. `mission_v288.py` **không ghi bất kỳ dữ liệu nào vào `obs`**.

### Bảng phán quyết công bằng cho từng phản biện

| Mã phản biện | Lập luận của tác giả V386 | Kết quả thẩm định độc lập & Đối chiếu Zhang (2024) / Xue (2026) | Phân loại |
| :--- | :--- | :--- | :--- |
| **`W4-C09`** | `mission_v288.py` dùng cho centralized training reward (CTDE), không rò rỉ vào Actor obs. | **ĐÚNG MỘT PHẦN.** Về quyền riêng tư POMDP của Actor: tác giả **đúng**, `mission_v288.py` chỉ chạy ở phía reward tập trung, phù hợp mô hình CTDE của Zhang (2024) Eq. (27)–(28) và Xue (2026) Eq. (13)–(14). **Tuy nhiên**, vì `r1 + r2` (tối đa `~12,150`) gấp ~26× thưởng giao hàng GCS (`~465`), việc tính `r1+r2` trực tiếp từ sổ cái tự quét `ledger[e,u,u,c]` làm tác nhân nhận >96% thưởng nhiệm vụ mà không cần truyền một gói tin nào qua 802.11b. Đây là xung đột mục tiêu MDP cần ablation công khai, không phải lỗi rò rỉ POMDP. | `RESEARCH_DESIGN` (`X5-A-06`) |
| **`W4-C03`** | Đã vá lỗi chia `/256.0` UQ8.8 trong `mission_v288.py`. | **ĐÚNG PHẦN LÕI, CÒN TỒN DƯ.** Hệ số `1.0/256.0` đã được thêm ở `mission_v288.py:66-68`, nhưng nhánh `static_raw_count=0` vẫn thiếu suy giảm thời gian `wp.exp(-eta * age)` so với `_reward_v79` và `_fuse_uq88_v364`. | `CODE_BUG` (`X5-A-02`, `FIXED_WITH_RESIDUAL`) |
| **`W5-C02`** | `r2` không kiểm tra `truth` và không latch vĩnh viễn là đúng theo Zhang (2024) Eq. (28). | **ĐÚNG VỀ KHÔNG KIỂM TRA `truth`, SAI VỀ KHÔNG CHỐT CHỐNG DAO ĐỘNG.** Đối chiếu trực tiếp Zhang (2024) Eq. (28) (tr. 3833): $r_{2,t} = \omega_2 \sum_{x,y} \mathbb{1}[m^t_{x,y}(F) \ge \tau \land m^{t-1}_{x,y}(F) < \tau]$ thực sự không nhân `truth` (nên bỏ `truth` là `RESEARCH_DESIGN`). **Nhưng** Zhang chạy chỉ $T=50$ bước (1 ô/bước), còn Xue (2026) Eq. (12) bắt buộc reset ô sau khi xác nhận để *"prevent duplicate verifications"*. Trong V386 ($T=1000$, FoV=100 m, `cooldown=0`), việc không chốt `above[e,c]` tạo lỗ hổng dao động vô hạn (`+40.0` trên 1 ô chỉ sau 7 mẫu đối nghịch ở `confirm_th=0.95`). | `CODE_BUG` (`X5-A-05`) |
| **`W5-C03`** | `mission_v288` (`r1+r2`) và `_reward_v79` (`delivered`) là các thành phần tách biệt, không cộng đúp `loc`. | **CƠ BẢN ĐÚNG.** Kiểm tra `_reward_v79` (`mission_v79_kernels.py:459-461`) xác nhận `w_loc_team = 0.0` đã tắt `loc`, nên không có cộng đúp `loc`/`r1`. Việc cộng cả `r2` (ngưỡng toàn đội) và `delivered` (GCS `r_tp + w_aoi`) vào `components[e,1]` phản ánh hai giai đoạn khác nhau (phát hiện cục bộ vs. chuyển về GCS), thuộc lựa chọn thiết kế, nhưng thiếu cơ chế reset ô của Xue Eq. (12). | `RESEARCH_DESIGN` (`X5-A-07`) |
| **`W5-C01`** | Gói tin phát lại y hệt không tăng `gcs_max_gain`; mẫu cảm biến mới tăng count là đúng thiết kế. | **BÁC BỎ HOÀN TOÀN BẰNG CHỨNG MINH SỐ HỌC.** Phản biện chỉ chặn được *replay gói cũ*, hoàn toàn không chặn *hover sinh mẫu cảm biến mới* trên ô đã biết chắc 100%. Với `static_raw_count=True`, `cooldown=0`, `fov=100m`, 1 UAV đứng yên tại `(75,75)` quét 11 ô/bước, cộng tuyến tính `+2.0*11 = +22.0/bước` (`+22,000` sau 1000 bước) từ GCS và `+11,000` từ 5 peer — kể cả khi $m(U) = 0.2^{50} = 1.13 \times 10^{-35}$. Khác hẳn Zhang Eq. (27) ($\Delta U \to 0$) và Xue Eq. (14) ($\Delta \mathcal{E} \to 0$), hàm thưởng tuyến tính theo count phân kỳ về $+\infty$ và áp đảo toàn bộ thưởng nhiệm vụ thực (`+12,615`). | **`CODE_BUG` (P0)** (`X5-A-04`) |

---

## PHẦN 3: DANH MỤC CHI TIẾT CÁC PHÁT HIỆN (`X5-A-01` – `X5-A-17`)

### [X5-A-01] `funded_idle_baseline_v386`: Vá đúng lỗi lõi nhưng còn over-exempt phần dư RX trên bước cạn pin & chưa đồng bộ `train_joint_radio_v345`
- **Severity:** MEDIUM
- **Reachability:** `ACTIVE_NEIGHBOR82` (và `LEGACY` đối với `train_joint_radio_v345.py`)
- **V386_Status:** `FIXED_WITH_RESIDUAL`
- **Prior_V385_ID:** `W5-C04` / `W1-C01` / `W2-C03` / `W4-C10`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `scripts/gpu/one_hop_energy_ledger_v386.py:56-67`
  - `scripts/gpu/train_one_hop_power_v365.py:335-342`
  - `scripts/gpu/train_joint_radio_v345.py:189-190`
  - `scripts/gpu/effective_runtime_manifest_v378.py` (thiếu trường ghi nhận cờ IDLE)
- **Trích mã nguồn:**
```python
# scripts/gpu/one_hop_energy_ledger_v386.py:56-67
active = (preflight_retire == 0) & (~failed_env[:, None])
tx_s = torch.clamp(tx_us.to(torch.float32) * 1.0e-6, min=0.0, max=dt_s)
idle_exposure = float(idle_w) * torch.clamp(float(dt_s) - tx_s, min=0.0)
exempt = torch.minimum(listen, idle_exposure)
exempt = torch.where(active, exempt, torch.zeros_like(exempt))
```
- **Nguyên nhân gốc:** Trong `radio_energy_v383.py`, khi UAV cạn pin giữa bước (`0 < battery_pre < total_j`), cả `tx_j` và `listen_j` đều được tỉ lệ hóa theo `funded_fraction = battery_pre / total_j`. Tuy nhiên ở `one_hop_energy_ledger_v386.py:59`, `idle_exposure` không được nhân với `funded_fraction`. Do đó `min(listen, idle_exposure)` có thể hấp thụ toàn bộ `listen = (idle_exposure + rx_excess) * funded_fraction`, vô tình miễn trừ luôn phần năng lượng giải mã RX phát sinh `(rx_w - idle_w) * decoded_s * funded_fraction`. Đồng thời `train_joint_radio_v345.py:189-190` vẫn chưa truyền `radio_idle_baseline_j`, và `effective_runtime_manifest_v378.py` không lưu thông số kích hoạt `funded_idle_baseline_v386`.
- **Tác động:** Không còn trợ cấp chéo sang đồng đội và bị chặn bởi `listen <= actual`, nhưng làm sai lệch nhẹ hạch toán năng lượng tránh được ở đúng bước UAV cạn pin và gây mất nhất quán giữa hai kịch bản huấn luyện radio.
- **Bằng chứng số học:** Với `dt_s=0.25 s`, `idle_w=0.40 W`, `rx_w=0.65 W`, `tx_w=1.80 W`, `tx_s=0.010 s`, `decoded_s=0.050 s`: `idle_exposure = 0.09600 J`, `rx_excess = 0.01250 J`, `total_j = 0.12650 J`. Nếu `battery_pre = 0.05000 J` (`funded_fraction = 0.3953`), `funded_listen = 0.04289 J`, `true_funded_idle = 0.03794 J`, nhưng V386 trả `exempt = min(0.04289, 0.09600) = 0.04289 J`, miễn trừ lố `+0.00494 J` (11.52% phần listen đã cấp pin).

---

### [X5-A-02] `mission_v288.py`: Đã vá hệ số `/256.0` UQ8.8 nhưng nhánh `static_raw_count=0` vẫn thiếu suy giảm thời gian `exp(-eta * age)`
- **Severity:** MEDIUM
- **Reachability:** `LEGACY` (`static_raw_count=False`; bị cấm trên active Neighbor82 bởi `mission_v79_parameters.py:15-16`)
- **V386_Status:** `FIXED_WITH_RESIDUAL`
- **Prior_V385_ID:** `W4-C03` / `W5-C02`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:66-68`
  - Đối chiếu: `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:384-385, 441-442`
- **Trích mã nguồn:**
```python
# research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:65-68
if net.ledger_gen[e,u,u,c] >= 0:
    factor=1.0 if static_raw_count!=0 else 1.0/256.0
    plus=float(net.ledger_pos[e,u,u,c])*factor
    minus=float(net.ledger_neg[e,u,u,c])*factor
```
- **Nguyên nhân gốc:** V386 đã khắc phục lỗi phóng đại 256× bằng `factor = 1.0/256.0` khi `static_raw_count == 0`, nhưng không nhân hệ số suy giảm theo độ tuổi `wp.exp(-eta * age)` (với `age = step - ledger_gen`) như cách `_fuse_uq88_v364` và `_reward_v79` giải mã cùng cấu trúc sổ cái UQ8.8.
- **Tác động:** Bất kỳ thí nghiệm ablation nào bật `static_raw_count=False` cùng `ds_aoi_eta > 0` sẽ tính `r1`/`r2` từ bằng chứng không bao giờ cũ đi, mâu thuẫn với niềm tin thực tế ở GCS.

---

### [X5-A-03] `one_hop_episode_metrics_v383.py`: Đã vá mẫu số `counts` nhưng vẫn dùng `gcs_tp`/`gcs_fp_ever` ever-latched và thiếu các chỉ số nhiệm vụ cốt lõi
- **Severity:** MEDIUM
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `FIXED_WITH_RESIDUAL`
- **Prior_V385_ID:** `W5-C14`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `scripts/gpu/one_hop_episode_metrics_v383.py:6, 14, 18, 24-29, 37-40`
- **Trích mã nguồn:**
```python
# scripts/gpu/one_hop_episode_metrics_v383.py:14-18
gcs_tp = float(row.get('gcs_tp', 0.0))
...
gcs_fp_ever = float(row.get('gcs_fp_ever', row.get('gcs_fp', 0.0)))
```
- **Nguyên nhân gốc:** V386 đã sửa đúng lỗi chia mẫu số bằng `state['counts'][key]`, giúp `mean_target_coverage` chỉ tính trung bình trên các tập có mục tiêu. Tuy nhiên dòng 14 và 18 vẫn đọc `gcs_tp` (từng chạm ngưỡng trong quá khứ) và `gcs_fp_ever` thay vì trạng thái hiện thời cuối tập (`gcs_tp_active`, `gcs_fp`). Đồng thời bộ tổng hợp tập one-hop không ghi nhận AoI trung bình/P95, độ phủ toàn bản đồ, năng lượng tiêu thụ thực, hay tỷ lệ hoàn thành nhiệm vụ.
- **Tác động:** Độ phủ mục tiêu và tỷ lệ dương tính giả bị thổi phồng khi niềm tin mục tiêu giảm xuống dưới ngưỡng ở cuối tập (do bằng chứng mâu thuẫn hoặc suy giảm AoI), làm báo cáo không phản ánh trạng thái cuối cùng của GCS.

---

### [X5-A-04] Hover Count-Farming & 5× Peer Gossip-Farming vô hạn trong `gcs_max_gain_v364`/`peer_max_gain_v364` (Bác bỏ phản biện `W5-C01`)
- **Severity:** CRITICAL (P0)
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `OPEN`
- **Prior_V385_ID:** `W5-C01`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `scripts/gpu/train_one_hop_power_v365.py:333-342`
  - `scripts/gpu/train_joint_radio_v345.py:86`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_delivery_v383.py:181-203`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:304-323`
- **Trích mã nguồn:**
```python
# scripts/gpu/train_one_hop_power_v365.py:339-342
reward = (
    mission
    + 2.0 * gcs_max_gain
    + 0.2 * peer_max_gain
    - 10.0 * avoidable_energy
    - 0.02 * tries
)
```
- **Nguyên nhân gốc:** Khi `static_raw_count=True`, `sensor_revisit_cooldown_steps=0` (`mission_v79.py:82`), và `fov_radius_m=100 m` trên lưới ô 50 m, kernel quét cảm biến (`mission_v79_kernels.py:304-323`) cộng `+1` vào `ledger_pos` hoặc `ledger_neg` cho **tất cả 11 ô nằm trong bán kính 100 m ở mọi bước**, kể cả khi UAV đứng yên một chỗ và các ô đó đã đạt độ chắc chắn ~100%. Khi UAV gửi gói DATA chứa giá trị count mới (vốn luôn lớn hơn count cũ +1), `mac_delivery_v383.py:181-203` tính `gain = max(new, old) - old = +1` cho mỗi ô và mỗi nút nhận (GCS hoặc từng peer). Hàm thưởng tuyến tính `2.0 * Δmax(N)` và `0.2 * Δmax(N)` **không có độ bão hòa thông tin**, trái ngược hoàn toàn với Zhang (2024) Eq. (27) ($\Delta U \to 0$ theo cấp số mũ) và Xue (2026) Eq. (14) ($\Delta \mathcal{E} \to 0$).
- **Tác động:** Chính sách tối ưu theo hàm thưởng không phải là khám phá bản đồ hay tìm mục tiêu, mà là **treo lơ lửng (hover) tại chỗ gần GCS hoặc tụ thành cụm 6 UAV trao đổi count vô nghĩa với nhau** suốt 1000 bước. Đặc biệt sau khi V386 miễn trừ IDLE (`funded_idle_baseline_v386`), chi phí năng lượng tránh được cho TX giảm xuống chỉ còn `~10` điểm/tập, khiến việc farm count sinh lợi nhuận ròng cực lớn.
- **Chứng minh số học (đã kiểm chứng bằng Python trên hình học lưới V386):**
  - 1 UAV đứng yên tại `(75, 75)` (tâm ô `(1,1)`) với `fov=100 m`, `cell=50 m` phủ đúng **11 ô**: `[(0,0), (0,1), (0,2), (1,0), (1,1), (1,2), (1,3), (2,0), (2,1), (2,2), (3,1)]`.
  - Chỉ sau $N=10$ bước trên ô trống ($p_d=0.8, p_f=0.2$), độ bất định $m(U) = 0.2^{10} = 1.024 \times 10^{-7}$; sau $N=50$ bước, $m(U) = 0.2^{50} = 1.126 \times 10^{-35}$ (không còn chút thông tin mới nào).
  - Tuy nhiên `gcs_max_gain` vẫn tăng đều `+11 count/bước`:
    - **1 UAV hover gần GCS (1000 bước):** `+2.0 * 11 * 1000 = +22,000.0` điểm (chi phí TX tránh được chỉ `~ -10.0`).
    - **1 UAV hover + phát cho 5 peer (1000 bước):** `+22,000.0 + 5 * 0.2 * 11 * 1000 = +33,000.0` điểm.
    - **Cụm 6 UAV chỉ gossip qua lại với nhau (0% giao hàng GCS):** `6 * 5 * 0.2 * 11 * 1000 = +66,000.0` điểm.
  - **So sánh với thưởng nhiệm vụ thực tối đa của toàn bản đồ** (400 ô khám phá sạch + 15 mục tiêu xác nhận & chuyển về GCS): `r1_max (30*400 = 12,000) + r2_max (10*15 = 150) + gcs_tp_max ((20+11)*15 = 465) = +12,615.0` điểm. Thưởng farm vô nghĩa lớn gấp **2.6× đến 5.2×** toàn bộ phần thưởng hoàn thành hoàn hảo nhiệm vụ!

---

### [X5-A-05] Discovery Oscillation Farming do `v288_was_above` không chốt vĩnh viễn trong môi trường 1000 bước, `cooldown=0`
- **Severity:** HIGH (P1)
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `OPEN`
- **Prior_V385_ID:** `W5-C02`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:79-82`
- **Trích mã nguồn:**
```python
# research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:79-82
currently_above=ds[0]>=threshold
if currently_above and above[e,c]==wp.uint8(0):
    crossings[e,c]=wp.uint8(1)
above[e,c]=wp.uint8(1) if currently_above else wp.uint8(0)
```
- **Nguyên nhân gốc:** Tuy Zhang (2024) Eq. (28) viết điều kiện cắt ngưỡng giữa hai bước liên tiếp mà không kiểm tra `truth`, môi trường của Zhang chỉ có $T=50$ bước và mỗi bước quét 1 ô. Trong khi đó, bài báo kết hợp Xue (2026) Eq. (12) quy định rõ sau khi mục tiêu được xác nhận phải đặt lại trạng thái (`f^h_t <- 0`, `π1 <- 0, π0 <- 1, πϕ <- 0`) *"To prevent duplicate verifications"*. V386 đặt lại `above[e,c] = 0` mỗi khi $m(F)$ tụt xuống dưới `threshold` (`0.95` theo `--zhang-confirm95-v291`), nên trên một ô có cảm biến nhiễu ($p_d=0.8, p_f=0.2$) và `cooldown=0`, việc đứng yên quét lặp tạo ra chuỗi dao động cắt ngưỡng liên tục, mỗi lần cộng `+10.0`.
- **Tác động:** Thưởng `r2` không bị chặn bởi `10.0 * num_targets = 150.0` mà có thể thu hoạch lặp lại vô hạn trên cùng một ô duy nhất.
- **Phản ví dụ số học (đã kiểm chứng với `confirm_th=0.95`, `pd=0.8`, `pf=0.2`):**
  - `(pos=2, neg=0)` $\to m_F = 0.9600 \ge 0.95$ (`+10.0`, `above=1`)
  - `(pos=2, neg=1)` $\to m_F = 0.8276 < 0.95$ (`above` bị reset về `0`)
  - `(pos=3, neg=1)` $\to m_F = 0.9612 \ge 0.95$ (`+10.0` lần 2)
  - `(pos=3, neg=2)` $\to m_F = 0.8322 < 0.95$ (`above` reset về `0`)
  - `(pos=4, neg=2)` $\to m_F = 0.9615 \ge 0.95$ (`+10.0` lần 3)
  - `(pos=4, neg=3)` $\to m_F = 0.8331 < 0.95$ (`above` reset về `0`)
  - `(pos=5, neg=3)` $\to m_F = 0.9615 \ge 0.95$ (`+10.0` lần 4)
  - Tổng cộng **+40.0 điểm trên đúng 1 ô duy nhất** chỉ sau 7 bước quét.

---

### [X5-A-06] Xung đột mục tiêu MDP: `mission_v288.py` cộng thưởng toàn đội không qua mạng vào `train_one_hop_power_v365.py` (át >96% thưởng GCS)
- **Severity:** HIGH (P1)
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `OPEN`
- **Prior_V385_ID:** `W4-C09`
- **Bug_Class:** `RESEARCH_DESIGN`
- **File:Line:**
  - `scripts/gpu/radio_listen_world_v345.py:67-73`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:64-75, 113`
  - `scripts/gpu/train_one_hop_power_v365.py:271, 333, 339-342`
- **Nguyên nhân gốc:** Như đã chứng minh ở Phần 2, `mission_v288.py` không rò rỉ vào Actor obs (nên hợp lệ dưới góc độ CTDE). Tuy nhiên, `mission_v288.py:64-74` hợp nhất trực tiếp sổ cái tự quét `net.ledger_*[e,u,u,c]` của cả 6 UAV mà **không yêu cầu bất kỳ gói tin nào đến được GCS**, và cộng `r1 + r2` (tối đa `~12,150`) trực tiếp vào `world.buffers['reward']` của bài toán tối ưu truyền thông one-hop (`train_one_hop_power_v365.py`).
- **Tác động:** Phần thưởng thực sự phụ thuộc vào mạng 802.11b (`delivered` ở GCS tối đa `~465`) chỉ chiếm chưa tới 4% tổng thưởng nhiệm vụ, làm tín hiệu học điều khiển công suất/chuyển tiếp bị lấn át bởi tín hiệu khám phá di chuyển vốn không cần truyền tin. Cần tách ablation giữa (a) thưởng CTDE toàn đội và (b) thưởng đặt hoàn toàn tại GCS.

---

### [X5-A-07] Cộng đồng thời `r2` (team crossing) và `delivered` (GCS `r_tp + w_aoi`) vào `components[e,1]` và thiếu cơ chế reset ô đã xác nhận (Xue Eq. 12)
- **Severity:** MEDIUM (P2)
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `OPEN`
- **Prior_V385_ID:** `W5-C03`
- **Bug_Class:** `RESEARCH_DESIGN`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:113-117`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:459-461`
- **Nguyên nhân gốc:** Trong `_reward_v79`, `w_loc_team = 0.0` đã vô hiệu hóa `loc`, nên không xảy ra cộng đúp `loc`/`r1`. Tuy nhiên `components[e,1]` nhận cả `delivered` (từ `_reward_v79` khi GCS xác nhận) lẫn `r2` (từ `mission_v288` khi sổ cái toàn đội cắt ngưỡng), làm khó tách bạch đóng góp mạng trên telemetry. Ngoài ra, toàn bộ mã nguồn Warp không triển khai bước reset mục tiêu sau xác nhận của Xue (2026) Eq. (12).
- **Tác động:** Sai lệch về ngữ nghĩa thành phần `components[e,1]` khi phân tích log và thiếu tính trung thực với cơ chế chống kiểm tra lặp của Xue Eq. (12).

---

### [X5-A-08] `mean_p_hello_w` và `mean_p_data_w` ép UAV đã chết về `P_MIN=0.025 W` và chia cho `envs * 6 * end_step`
- **Severity:** HIGH (P1)
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `OPEN`
- **Prior_V385_ID:** `W5-C15`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `scripts/gpu/train_one_hop_power_v365.py:263-270, 436-437`
  - `scripts/gpu/compare_rf100_learner_v375.py:63-67`
- **Nguyên nhân gốc:** Khi UAV đã hết pin (`radio_alive == 0`), vòng lặp vẫn điền công suất mặc định `P_MIN = 0.025 W` vào tensor tích lũy công suất HELLO/DATA rồi cuối đợt đánh giá chia đều cho tổng số khe `envs * 6 * end_step` thay vì chỉ tính trung bình trên các UAV còn sống (hoặc thực sự phát).
- **Tác động:** Làm sai lệch trực tiếp chỉ số tiêu thụ/điều khiển công suất trong bảng so sánh `compare_rf100_learner_v375.py`: một chính sách làm chết nhiều UAV có thể trông như đang dùng công suất thấp giả tạo nếu chính sách sống dùng công suất cao, hoặc bị thổi phồng công suất nếu chính sách sống dùng công suất thấp hơn `0.025 W`.
- **Phản ví dụ số học:** Giả sử 3/6 UAV chết ở bước 200/1000 (`dead_steps = 2400`, `alive_steps = 3600`):
  - Nếu UAV sống chọn `P = 0.010 W`, giá trị báo cáo bị thổi phồng lên `0.0160 W` (**+60.0%**).
  - Nếu UAV sống chọn `P = 0.250 W`, giá trị báo cáo bị giảm giả xuống `0.1600 W` (**-36.0%**).

---

### [X5-A-09] Tắt `ds_aoi_eta=0.0` trên `zhang_max_fusion_v364=True` và EWMA count-aging lệch mạnh so với suy giảm niềm tin Xue Eq. (9)
- **Severity:** HIGH (P1)
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `OPEN`
- **Prior_V385_ID:** `W5-C06`
- **Bug_Class:** `RESEARCH_DESIGN`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py:15-16, 183-184`
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:144`
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:384-385, 441-442`
- **Nguyên nhân gốc:** Khi chạy cấu hình chuẩn `zhang_max_fusion_v364=True`, tham số `mission_v79_parameters.py:15-16, 183-184` bắt buộc `static_raw_count=True` và `ds_aoi_eta=0.0`, vô hiệu hóa hoàn toàn cơ chế suy giảm niềm tin theo độ tuổi thông tin (AoI decay) của Xue (2026) Eq. (9). Ngay cả ở nhánh legacy khi bật `ds_aoi_eta > 0`, `mission_v79.py:144` hardcode `aoi_ewma=True`, áp dụng hệ số `exp(-eta * dt)` lên **số đếm bằng chứng $N$** rồi mới đưa qua hàm phi tuyến DS $m_F(N_{eff}) = 1 - 0.2^{N_{eff}}$, thay vì suy giảm trực tiếp xác suất niềm tin $\pi_1(t) = \pi_1(0) e^{-\eta \Delta t}$ như Xue Eq. (9).
- **Bằng chứng số học (với $N_{pos}=5, N_{neg}=0, \eta=0.05\text{ s}^{-1}$):**
  - Tại $\Delta t = 10\text{ s}$: Xue Eq. (9) $= 0.6063$ vs. Count-aging $= 0.9924$ (**+63.7%**).
  - Tại $\Delta t = 20\text{ s}$: Xue Eq. (9) $= 0.3678$ vs. Count-aging $= 0.9482$ (**+157.8%**).
  - Tại $\Delta t = 40\text{ s}$: Xue Eq. (9) $= 0.1353$ vs. Count-aging $= 0.6635$ (**+390.4%**).

---

### [X5-A-10] Lỗi chuẩn hóa `obs[11..13]` và giữ 3 chiều `mask[e,u,0..2]` dư thừa trong observation 88D/89D/90D
- **Severity:** HIGH (P1)
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `OPEN`
- **Prior_V385_ID:** `W5-C08`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py:208-238`
  - `scripts/gpu/network_peer_observation_v339.py:50`
  - `scripts/gpu/compact_actor_obs_v370.py:20`
  - `research/zhang_xue/src/zhang_xue/learners/actor_adapter.py:357`
- **Nguyên nhân gốc:** Trong `mission_v79_reset_obs.py:208-238`:
  1. `obs[11]` chia số ô bẩn gửi GCS cho `400 * 6 = 2400` thay vì tối đa 400 ô khi chạy chế độ không Data-Mule, hoặc bão hòa tại `400/2400 = 16.7%` trên mỗi nguồn.
  2. `obs[12]` chia tổng ô bẩn gửi peer cho `7 * 6 * 400` — tính gộp cả self-slot (`dst == u`) và GCS (`dst == 6`), vốn không bao giờ là peer nhận.
  3. `obs[13]` chia số peer đang có route cho `7.0` trong khi tối đa chỉ có `6` nút khác (5 peer + 1 GCS, thậm chí chỉ 5 peer nếu loại GCS).
  4. Đồng thời 3 chiều `mask[e,u,0..2]` của thiết kế hành động cũ vẫn được nối vào vector quan sát 88D/89D/90D qua `network_peer_observation_v339.py:50` và `compact_actor_obs_v370.py:20`.
- **Tác động:** Làm méo thang đo đầu vào mạng neural của Actor và đưa vào 3 đặc trưng không khớp với không gian hành động 8-nhánh one-hop (`mask_one_hop_v365`).

---

### [X5-A-11] `zhang_local_ds_v280.py` chỉ cấp 1 ô DS 50 m (1/11 diện tích FoV 100 m) cho Actor
- **Severity:** MEDIUM (P2)
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `OPEN`
- **Prior_V385_ID:** `W5-C07`
- **Bug_Class:** `RESEARCH_DESIGN`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py:33-41`
- **Nguyên nhân gốc:** `zhang_local_ds_v280.py` chỉ trích xuất bộ ba $(m_F, m_E, m_U)$ tại đúng 1 ô lưới 50 m chứa tâm UAV. Điều này bám sát công thức chiếu đơn ô trong Zhang (2024) Eq. (26), nhưng lại lệch với vật lý cảm biến của V386 nơi mỗi UAV có FoV hình tròn bán kính 100 m phủ đồng thời 11 ô.
- **Tác động:** Actor bị "mù" đối với 10/11 ô xung quanh ngay trong vùng quét hiện tại của chính mình, làm giảm khả năng tránh quét lại các ô đã biết chắc xung quanh.

---

### [X5-A-12] `metrics_v313.py` bỏ qua `v383_control_lost_total` trong kiểm tra fail-closed và rò rỉ 5 khóa `all_at_stop_*` vào Neighbor82
- **Severity:** HIGH (P1)
- **Reachability:** `ACTIVE_NEIGHBOR82`
- **V386_Status:** `OPEN`
- **Prior_V385_ID:** `W5-C16`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py:33-35, 76-77, 120-124`
- **Nguyên nhân gốc:** `metrics_v313.py` chỉ kiểm tra bộ đếm gói mất cũ mà không cộng `v383_control_lost_total` vào điều kiện kiểm toán bảo toàn gói tin (fail-closed conservation check). Ngoài ra, 5 khóa ngữ nghĩa cũ `all_at_stop_*` (từ chế độ dừng toàn đội cũ) vẫn được xuất nguyên tên sang cấu hình Neighbor82 dù ngữ nghĩa không còn tương ứng.
- **Tác động:** Mất gói điều khiển không bị phát hiện bởi chốt fail-closed, và các bảng tổng hợp kết quả tự động đọc nhầm ngữ nghĩa của 5 khóa `all_at_stop_*`.

---

### [X5-A-13] `ds_correlation_mitigation.py` bị ngắt kết nối khỏi Warp runtime; `sensor_revisit_cooldown_steps=0` gây lặp bằng chứng tự tương quan
- **Severity:** HIGH (P1)
- **Reachability:** `SHARED_CORE`
- **V386_Status:** `OPEN`
- **Prior_V385_ID:** `W5-C10`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:82` (`sensor_revisit_cooldown_steps=0`)
  - `ds_correlation_mitigation.py` (không được gọi trong đường chạy Warp huấn luyện/đánh giá)
- **Nguyên nhân gốc:** Mô-đun `ds_correlation_mitigation.py` được viết để giảm thiểu lỗi quá tự tin do hợp nhất lặp nhiều mẫu cảm biến phụ thuộc nhau tại cùng vị trí, nhưng hoàn toàn không được tích hợp vào vòng lặp Warp thực tế; đồng thời `sensor_revisit_cooldown_steps` mặc định bằng `0`.
- **Tác động:** Cho phép cảm biến sinh bằng chứng giả-độc lập ở tần số 4 Hz trên cùng một ô đứng yên, trực tiếp nuôi sống cả hai lỗ hổng `X5-A-04` (count-farming) và `X5-A-05` (oscillation farming), đồng thời đẩy $m(U) \to 0$ quá nhanh.

---

### [X5-A-14] `_extra_swept_penalty_v306` cộng phạt va chạm cặp theo bậc $O(k^2)$ (`extra_pair += 2`), mâu thuẫn chỉ báo nhị phân mỗi UAV của `_zhang_penalty_v284`
- **Severity:** HIGH (P1)
- **Reachability:** `SHARED_CORE`
- **V386_Status:** `OPEN`
- **Prior_V385_ID:** `W5-C17`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:106, 183-210`
- **Trích mã nguồn:**
```python
# research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:183-201, 208
for j in range(i+1,6):
    ...
    if mdx*mdx+mdy*mdy < safe_distance*safe_distance:
        extra_pair += 2
...
dr = -omega3*float(extra_building+extra_pair)
```
- **Nguyên nhân gốc:** Trong `_zhang_penalty_v284:106` (kiểm tra vị trí cuối bước), mỗi UAV chỉ bị phạt tối đa 1 lần (`1` chỉ báo nhị phân mỗi UAV vi phạm, tổng tối đa `k` cho cụm $k$ UAV). Ngược lại, trong `_extra_swept_penalty_v306:183-201` (kiểm tra quét đoạn thẳng giữa bước), vòng lặp lồng đôi `for i` / `for j in range(i+1, 6)` cộng `extra_pair += 2` cho **mỗi cặp $(i,j)$** vi phạm.
- **Tác động:** Khi $k$ UAV cắt ngang nhau trong cùng một bước, phạt nhảy lên $2 \binom{k}{2} = k(k-1)$ (ví dụ với $k=6$: phạt `30 * omega3` thay vì `6 * omega3` — gấp 5×), tạo bất đối xứng mạnh giữa va chạm cuối bước và va chạm giữa bước.

---

### [X5-A-15] `dual_fidelity_eval.py` tính trung bình có trọng số của P95, sai mẫu số `w_sum`, lệch `confirmation_precision_pct`; `v177_model_metrics.py` hardcode `15` mục tiêu / `6` UAV
- **Severity:** HIGH (P1)
- **Reachability:** `SHARED_CORE` / `LEGACY`
- **V386_Status:** `OPEN`
- **Prior_V385_ID:** `W5-C12`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `uav_network/experiments/dual_fidelity_eval.py:77-78, 90`
  - `scripts/gpu/v177_model_metrics.py:16, 31, 92, 98`
- **Nguyên nhân gốc:**
  1. `dual_fidelity_eval.py:77-78` tổng hợp phân vị P95 qua nhiều đợt đánh giá bằng trung bình có trọng số tuyến tính (sai về mặt thống kê vì P95 không tuyến tính), đồng thời dùng sai mẫu số `w_sum` khi có phần tử bị bỏ qua.
  2. `dual_fidelity_eval.py:90` lệch định nghĩa `confirmation_precision_pct` giữa hai bộ đánh giá.
  3. `scripts/gpu/v177_model_metrics.py:16, 31, 92, 98` hardcode hằng số `15` mục tiêu và `6` UAV thay vì đọc từ cấu hình kịch bản.
- **Tác động:** Số liệu so sánh đa độ trung thực (dual-fidelity) và báo cáo tự động bị sai lệch khi đổi số lượng UAV/mục tiêu hoặc gộp nhiều seed.

---

### [X5-A-16] CPU `observations.py:129` rò rỉ `self.battery_j[p_id] > 0.0` khi `compact3_decentralized_peer_select=False` & sai khác CPU/GPU parity
- **Severity:** HIGH (P1)
- **Reachability:** `LEGACY` (nhánh CPU simulator)
- **V386_Status:** `OPEN`
- **Prior_V385_ID:** `W5-C11`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `research/zhang_xue/src/zhang_xue/environment/observations.py:129`
- **Nguyên nhân gốc:** Khi cờ `compact3_decentralized_peer_select=False`, bộ tạo quan sát CPU đọc trực tiếp trạng thái pin thực `self.battery_j[p_id] > 0.0` của UAV đồng đội từ bộ nhớ trung tâm của simulator mà không thông qua gói HELLO đã giải mã.
- **Tác động:** Vi phạm tính phi tập trung POMDP trên mô phỏng CPU và gây sai khác CPU/GPU parity so với Warp GPU (vốn chỉ dùng `hello_rx_pose` / route table cục bộ).

---

### [X5-A-17] Khởi tạo/reset `prior_hello`/`prior_data` về `POWER_REF=0.1 W` gây clamp `+1.0` khi `max_learned_power_w < 0.1 W` & `(0,0,0)` zero-padding aliasing trên DSDV/HELLO110
- **Severity:** MEDIUM (P2)
- **Reachability:** `ACTIVE_NEIGHBOR82` (`prior_hello`/`prior_data`) & `LEGACY` (`DSDV`/`HELLO110` cho `zhang_obstacle3_v332.py`)
- **V386_Status:** `OPEN`
- **Prior_V385_ID:** `W5-C13` / `W5-C09`
- **Bug_Class:** `CODE_BUG`
- **File:Line:**
  - `scripts/gpu/train_one_hop_power_v365.py:151, 382-383`
  - `scripts/gpu/train_joint_radio_v345.py:43` (`_obs95` mặc định `max_power_w=0.5`)
  - `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:38-40, 157`
- **Nguyên nhân gốc:**
  1. `train_one_hop_power_v365.py:151, 382-383` khởi tạo và reset `prior_hello`/`prior_data` về hằng `POWER_REF = 0.1 W`. Khi thử nghiệm giới hạn `max_learned_power_w < 0.1 W` (ví dụ `0.05 W`), `_normalize_prior_power_v385` kẹp giá trị ban đầu về `+1.0` (trần công suất) thay vì mức giữa hợp lệ; ngoài ra `_obs95` (`train_joint_radio_v345.py:43`) vẫn giữ mặc định cứng `max_power_w=0.5`.
  2. `zhang_obstacle3_v332.py:38-40, 157` vẫn dùng `(0, 0, 0)` để đệm khe chướng ngại vật trống khi `neighbor82_v377=False` (DSDV/HELLO110), trùng với vector chướng ngại vật nằm đúng tại vị trí UAV `(dx=0, dy=0, dz=0)`.
- **Tác động:** Sai lệch đầu vào chuẩn hóa ở bước `t=0` trong các thí nghiệm công suất thấp và nhầm lẫn giữa "không có vật cản" với "đang va chạm vật cản" ở các đường chạy DSDV/HELLO110.
