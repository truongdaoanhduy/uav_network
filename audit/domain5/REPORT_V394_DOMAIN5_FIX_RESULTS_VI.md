# V394 — MIỀN 5 — KẾT QUẢ KIỂM TOÁN / SỬA CPU (2026-12-11)

## Phạm vi, nhánh mã nguồn và giới hạn

- Worktree: `/home/aduy/Downloads/UAV_NETWORK_V394_D5_CPU_FIXES_20261211`
- Branch: `fix/v394-domain5-cpu-20261211`, dựa trên **D4 HEAD `389ba5d7305921c38c8d7549facfd35426d7bce9`**.
- Production: **Neighbor82**, ứng dụng Actor chọn trực tiếp UAV nhận/GCS. **DSDV là đường legacy, không dùng cho production**. Không đụng vào D1-D4 worktree độc lập.
- 27 mục theo `D5_ORIGINAL_FIX_PLAN.md` (đính kèm nguyên gốc), nguyên tắc kiểm tra RED trước rồi GREEN, CPU trước GPU; có một lỗi GCS được phát hiện **ngoài** 27 mục.
- **CUDA driver unavailable.** Torch CUDA false, Warp CUDA false; **không chạy GPU**, không chứng minh CUDA/CPU parity, deterministic GPU, throughput, FP32 bit-parity, không 1000-step × multi-seed full training. Một số guard CPU được bỏ nhưng đó **không phải xác nhận GPU đúng**.

## Tổng hợp phân loại trung thực

- **18 `CPU_PASS`**, **5 `PARTIAL_CPU_PASS`**, **2 `DEFERRED`**, **1 `REJECTED_CONFLICT`**, **1 `NOT_REPRODUCED`**. Tổng 27. `CPU_PASS` chỉ áp dụng cho bất biến CPU và test được nêu, không ngụ ý CUDA-parity.
- Bộ hồi quy tích hợp D1–D5 có chọn lọc: **412 passed, 143 subtests passed**, `FINAL_D1_D2_D3_D4_D5_CPU_REGRESSIONS.log` (31.78s), không FAIL.
- Neighbor82 CPU real traffic **18 steps**: 102 DATA→GCS, 102 E2E ACK, 0 MAC overflow; GCS thấy 51 ô DS. `D5_REAL_NEIGHBOR82_18_STEP.log`.
- Hồi quy **bổ sung** (`test_v392`, `v390`, `v388`, `v387`, `v386`, `v378`) dùng `pytest -x`: đã qua **130 tests** trước khi dừng ở một bài test V386 UQ8.8 dùng `ds_aoi_eta=0` bị `validate()` bác vì baseline raw-count/eta=0; **không gọi đây là PASS toàn bộ**. Log `D5_SECONDARY_CPU_REGRESSIONS.log`.
- Không chạy toàn bộ `pytest` repository đến cuối; đã biết các historical failures ngoài vùng chọn từ D4, gồm historical Git SHA thiếu, legacy AST test, V386 mode và test reward old ABI. Không che giấu những kiểm tra chưa đạt/không chạy.

## Bảng đánh giá đủ 27 mục

| Mã | Ưu tiên | Trạng thái | Kiểm chứng / lý do |
|---|---|---|---|
| D5-01 | P0 | `PARTIAL_CPU_PASS` | Bỏ một số CPU-only guard và thêm device ở factory; trainer vẫn tạo CPU World; V330 cố ý chỉ CPU; CUDA chưa chạy. |
| D5-02 | P0 | `PARTIAL_CPU_PASS` | Energy ledger, idle baseline và GCS delta giữ tensor trên thiết bị; trainer vẫn sync và snapshot host ở một số bước. |
| D5-03 | P0 | `CPU_PASS` | Bốn helper Zhang FOV trả tensor copy=True, không alias scratch của Warp; kiểm chứng sentinel/đột biến scratch. |
| D5-04 | P1 | `CPU_PASS` | Age ledger FP32 xuyên suốt layout, state, reset, sensing, MAC delivery; kiểm chứng 700.125s. |
| D5-05 | P1 | `CPU_PASS` | Peer không thấy dead UAV, điểm trùng 0m khác sentinel vô hình; building X/Y sign và giới hạn bán kính; CPU test. |
| D5-06 | P1 | `CPU_PASS` | Learned ACK có prior_ack trong Actor 96D/91D, cập nhật prior sau step/auto-reset và checkpoint, replay shape/Mask; training 6-step. |
| D5-07 | P1 | `PARTIAL_CPU_PASS` | Xue upload decay một lần theo rx_age và GCS fusion đã có từ D2; default eta=0 đúng baseline Zhang; chưa chứng minh trọn parity reward mọi mode. |
| D5-08 | P1 | `CPU_PASS` | Reset chọn lọc giữ world sibling, xóa payload queue/pending và scratch theo mask; GCS HELLO power chạy trước warmup ở V80. |
| D5-09 | P2 | `CPU_PASS` | Distance/active UAV-second chỉ cộng UAV sống và world không blocked; bỏ double-count other-TX trong ledger mới. |
| D5-10 | P2 | `DEFERRED` | Một số file vẫn dùng @wp.kernel/@wp.func không HAS_WARP guard; phụ thuộc Warp hợp lệ ở môi trường hiện hành, chưa xây dựng fallback import-only. |
| D5-11 | P2 | `PARTIAL_CPU_PASS` | Manifest ghi cờ radio, ACK và env ablation; schema tùy chọn được đồng bộ một phần; chưa cache os.environ trong step để tránh đổi nghiệm runtime. |
| D5-12 | P2 | `NOT_REPRODUCED` | Đoạn code công suất đẩy thừa được nêu trong kế hoạch không còn tồn tại trong HEAD D4; đã dùng _zeng_accel_power_w_v393, không cần patch tương ứng. |
| D5-13 | P2 | `DEFERRED` | World hiện cố định 6 UAV, 7 radio, 20×20 và map 1000m; generalized layout/ABI đổi lớn cần benchmark và CUDA độc lập. |
| D5-14 | P0 | `CPU_PASS` | Hook super pre-reset đảm bảo mọi cờ radio, GCS info cache và mask đã khởi tạo trước warmup Episode 0. |
| D5-15 | P0 | `CPU_PASS` | Validate tất cả UAV theo environment trước khi commit pin; barrier Warp giữa hai kernel, giữ compatibility ABI serial safe. |
| D5-16 | P1 | `CPU_PASS` | Reset sử dụng dims.tx_power_w, ack_tx_power_w, gcs_hello_tx_power_w, không hardcode 0.1W. |
| D5-17 | P1 | `PARTIAL_CPU_PASS` | V80 dự trù ACK sidecar SOURCE_PHY_ACK_CAP và radio bound; chưa có chứng minh upper-bound mọi lịch ACK/chunk và CUDA. |
| D5-18 | P2 | `CPU_PASS` | World blocked không xóa violations cuối episode; chỉ selective reset xóa evidence, test cũ cập nhật minh bạch. |
| D5-19 | P2 | `CPU_PASS` | Bù Kahan trong writeoff và giới hạn actual fund, CPU epsilon/retirement regression. |
| D5-20 | P2 | `CPU_PASS` | Thống kê radio ưu tiên step_radio_energy_j đã funded thay vì tái dựng PA/ACK sai. |
| D5-21 | P2 | `CPU_PASS` | Các cờ safety_reason từ swept/overflow dùng phép OR, không mất cờ đã có. |
| D5-22 | P2 | `CPU_PASS` | Bác mọi airtime ACK âm, kiểm tra công suất ACK caller khớp dims (trừ learned mode). |
| D5-23 | P2 | `REJECTED_CONFLICT` | Giữ Neighbor82 không có DSDV source-parity exception; loss vẫn được ghi metrics. Nếu đổi theo plan sẽ phá contract D4. |
| D5-24 | P2 | `CPU_PASS` | Không có sample hoạt động thì min/max power None, không phát số giả. |
| D5-25 | P2 | `CPU_PASS` | Mọi Neighbor82 production cần routing_profile=neighbor82; legacy DSDV không được đưa trở lại. |
| D5-26 | P2 | `CPU_PASS` | actor_continuous_learned_dim đọc model.actor_policy_cont_dim thay vì hardcode 0/2/3. |
| D5-27 | P2 | `CPU_PASS` | PA slope trong debit dùng dims.pa_slope; test độ dốc 4.0 và preflight kiểm tra. |

## Nhóm kỹ thuật quan trọng đã sửa

### 1. Constructor, Episode 0 và masked reset

`mission_v79.py` gọi hook `_configure_before_initial_reset()` trước `reset()`, các lớp `mission_v80`, `mission_v288`, `RadioListenWorldV345`, `OneHopWorldV365` phối hợp super. Test P0 ban đầu chứng minh radio flags `(0,0,0,0)`, sau sửa phải `(1,1,1,1)` ở lần reset đầu. Reset chỉ thay đổi các hàng world được chọn, xóa queue/pending payload trước reuse và scratch `candidates/v_safe/pos_prev_xy`; world khác giữ nguyên. `gcs_hello_power_w_v373` chạy cả V80 base, không phụ thuộc subclass OneHop.

### 2. Năng lượng radio là giao dịch per world

`validate_radio_energy_v383` tính năng lượng và kiểm tra từng UAV vào scratch, ghi `net.overflow[e]` nếu lỗi. Barriers sau kernel validate và reject MAC đảm bảo cả world có cờ block rồi mới `commit_actual_radio_v383` được phép trừ pin. Một UAV hỏng không làm 5 UAV còn lại mất pin. ABI cũ `debit_actual_radio_v383` phục vụ các test cũ được đổi thành xử lý serial theo world để không sinh race; **không** mặc nhiên nói CUDA atomic parity đã đo. Kahan effective funds, TX union, ACK power tại PHY và PA slope đều có CPU check.

### 3. Observation & learned ACK

Bốn nguồn Zhang FOV trả bản sao, không trỏ trực tiếp Warp scratch; peer vô hình/hết pin padding `(1,1,1)`, va chạm trùng vị trí hợp lệ `(0,0,0)`; Building và NFZ masking. Learned ACK được thêm **prior ACK normalized**, Actor raw `95D→96D`; compact peer-distance `90D→91D` trong chế độ ACK learned. Replay, next-observation, checkpoint và reset priors phải đồng nhất; saved checkpoint cũ không được tự động giả định load vào model đã đổi input ABI. Khi ACK không học, duy trì 95D/90D. MATD3 5 head thực và mask 8 route được test bằng 6 bước học trên CPU.

### 4. FP32 & metrics

`ledger_rx_age_s` trước đó là FP16; đổi float32 ở state/layout và mọi đường ghi. Energy ledger vẫn dùng float64 trên **CPU chỉ cho chẩn đoán sai số Kahan**, dữ liệu World và Learner vẫn FP32; trên GPU nếu có chỉ dùng FP32 chẩn đoán. Metrics power `None` khi không có mẫu, distance loại world bị blocked, radio energy ưu tiên funded measured energy, ACK airtime âm bị chặn. Một phần `.numpy()` / `.cpu()` trong trainer vẫn còn, vì vậy D5-02 là PARTIAL.

### 5. Reward mới phát hiện ngoài 27 mục: `D5-EXTRA-01`

`gcs_information_gain_v387` cũ đánh dấu `last_ep/last_step` kể cả world đang `failed/blocked/post_blocked`, khiến trường hợp trạng thái world được khôi phục trong cùng tick bị **mất credit**. Ngoài ra getter gọi lặp có thể trả lại `delta` cũ, dẫn đến khả năng thưởng lặp nếu composer gọi hai lần. Đã sửa `_mark_gcs_info_step_v395` chỉ đánh dấu world thực sự cập nhật, và dọn delta trước nhánh idempotence; test `test_v388_gcs_information_guards.py` và `test_v387_x5_c01_information_credit.py` xác nhận mỗi credit xuất hiện **một lần mỗi tick**. Chọn ngữ nghĩa chống farm reward. Không coi GCS packet count tương đương Zhang discovery.

## Những test lịch sử phải cập nhật, minh bạch (không sửa assertion chỉ để che lỗi)

- `tests/test_v383_violation_reset.py`: chuyển expectation khi blocked từ reset về 0 sang **giữ diagnostic cuối episode**, reset chọn lọc mới xóa.
- `tests/test_v388_gcs_information_guards.py`: thêm đầy đủ episode/tick mock ABI cho lưới 2×2; vẫn kiểm tra grid 4 ô.
- `tests/test_v387_x5_c01_information_credit.py`: thay `second == first` thành `second == 0.0` theo reward-once; ghi rõ thay đổi ngữ nghĩa.
- `tests/test_v387_x5_c02_discovery_latch.py`, `tests/test_v387_x5_c03_reward_component.py`: fixture cần truth và DS đã tới GCS theo Xue-C3, thay vì local-only evidence.
- `tests/test_v388_swept_binary_collision.py`: fixture truyền 13 tham số và **tọa độ trước chuyển động**, không còn truyền velocity/14 tham số; giữ assertion va chạm 3 UAV.
- `tests/test_v386_w1_c01_idle_baseline.py`: Mode-2 dùng `tx_union_airtime_us_v388` làm độ dài TX vật lý, không thể set mỗi tổng `tx_airtime` rồi đòi RX idle=0.

## Tái hiện và đánh giá

Chạy ở worktree D5, ví dụ:

```bash
export PYTHONPATH=.:src:research/zhang_xue/src
/home/aduy/miniconda3/bin/python -m pytest -q -x   tests/test_v394_domain5*.py tests/test_v394_domain4*.py   tests/test_v394_domain3*.py tests/test_v394_domain2*.py   tests/test_v394_domain1_fixes.py   tests/test_v308_upstream_simpy_timeline_parity.py   tests/test_v377_neighbor82_mac_power.py   tests/test_v383_*.py tests/test_v384_*.py research/zhang_xue/tests
/home/aduy/miniconda3/bin/python audit/domain4/REPRODUCE_NEIGHBOR82_18_STEP.py
```

### Tiếp tục phải làm (chưa xác nhận)

1. CUDA driver/real GPU, warp kernel compilation, CPU↔GPU parity cho reset/queue/ACK/fusion/reward & atomic radio energy; kiểm tra xung đột hàng nghìn world.
2. Hoàn tất D5-01/02: tạo/đọc world-device từ config và trainer, loại các host snapshot đồng bộ trong rollout bằng buffer state/GPU collect; không làm vội vì thay đổi replay ABI.
3. D5-07/17: adversarial credit AoI và multi-sidecar ACK energy bound, phân biệt test bất biến CPU với parity UavNetSim, chạy multi-seed 1,000 steps.
4. D5-10/11: import-safe khi vắng Warp và động thái thay đổi os.environ; quyết định snapshot cấu hình từ đầu run và đảm bảo resume/manifest đồng nhất.
5. D5-13: chỉ mở rộng 6 UAV/400 cells/1000m bằng versioned ABI, không làm sai kịch bản V394 cố định.

## Bảo toàn lịch sử và Git

D1–D4 worktrees không thay đổi, production vẫn Neighbor82. `STATUS_27.csv/json`, RED/GREEN logs, original plans và diff của D5 được đóng gói kèm toàn bộ source D1–D5. Không push GitHub, không tạo hay xóa checkpoint GPU.
