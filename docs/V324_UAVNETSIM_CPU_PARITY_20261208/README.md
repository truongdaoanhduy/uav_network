# V324 — Hoàn thiện kiểm toán UavNetSim trên Sandbox CPU, chuẩn bị kiểm thử CUDA

**Ngày xác nhận:** 2026-12-08 (Asia/Ho_Chi_Minh). **Nhánh riêng:** `experiment/v324-uavnetsim-cpu-parity-20261208`. **Nguồn làm gốc:** [Zihao-Felix-Zhou/UavNetSim](https://github.com/Zihao-Felix-Zhou/UavNetSim), commit `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`, submodule giữ nguyên và được khởi tạo bằng `git submodule update --init`. V324 kế thừa V323, không cập nhật `main`.

## 1. Lỗi thực tế đã sửa

Trong `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py::_arm_idle_v67`, phần port trước đây cộng lại chu kỳ `Drone.feed_packet()` 10 µs khi **resuming a frozen MAC backoff**; UavNetSim `mac/csma_ca.py::mac_send()` sau ngắt `CsmaCa.listen()` vẫn giữ cùng coroutine và chờ DIFS trước khi tiếp tục backoff, không gọi lại `feed_packet()`. Vì vậy seed1234 trong kịch bản hai nguồn/hidden terminal gửi DATA thứ hai tại **638 µs** (Warp V323) so với **630 µs** (UavNetSim chính thức).

Sửa chính xác: chỉ cộng `feed_packet` delay khi packet bắt đầu admission mới, tức `dims.route_mode==2`, `retries==0` **và** `s.frozen[e,r]==0`. Khi đã frozen thì khởi động DIFS rồi dùng lại `backoff_rem`, không thêm poll delay. Các ca V316 11/11 PASS và `tests/test_v324_source_frozen_backoff_50seeds.py` đối chiếu **50 seed 130–179** với UavNetSim chính thức: thời điểm DATA/ACK, số gói GCS và overflow khớp toàn bộ.

Trong `events_v67.py` cũng tách scheduling ACK mạng gọi PHY trực tiếp thành `_v324_enqueue_source_phy_ack`, không thay hành vi source, để kiểm thử độc lập **8 ACK/radio** (V323 GPU bounded cap). `tests/test_v324_source_phy_ack_capacity.py` xác nhận 8 gói đầu không mất metadata/kênh, gói thứ9 báo lỗi `overflow=4` fail-closed; chế độ legacy one-channel vẫn cap1. UavNetSim Python gốc không có giới hạn 8, nên **không gọi capacity là tương đương không giới hạn**.

## 2. Bằng chứng chạy thực tế trên Sandbox CPU

| Phép kiểm | Kết quả |
|---|---|
| Source pin theo 18 file SHA và commit gốc | PASS |
| Audit số học/config UavNetSim (V314) | 30/30 PASS, 12 mục khác biệt được nêu minh bạch |
| 64 lịch nhiễu SINR ngẫu nhiên: UavNetSim `Channel._evaluate()` vs Warp | PASS CPU |
| 128 phép CCA ngẫu nhiên: UavNetSim `Channel.is_busy_for()` vs Warp | PASS CPU |
| 50 seed hidden-terminal source MAC vs Warp (có seed1234 regression) | PASS CPU |
| Cap8 ACK PHY, cap+1 fail-closed | PASS CPU |
| MATD3 full-flow CPU, 64 env × 5 vector steps, 320 replay rows, 4 updates | `V84_ROLLOUT_COMPLETED`, `integration_pass=true`, 5/5 overflow checks PASS |
| MATD3 full-flow CPU, 256 env × 2 vector steps, 512 replay rows, 2 updates | `V84_ROLLOUT_COMPLETED`, `integration_pass=true`, 2/2 overflow checks PASS |
| Full test suite `tests/test_v3*.py` (hai historical obsolete assertions deselect) | **261 passed, 54 skipped, 2 deselected, 0 failed** |

Câu lệnh hồi quy chính xác:

```bash
PYTHONPATH="$PWD:$PWD/research/zhang_xue/src" python -m pytest -q tests/test_v3*.py \
 --deselect=tests/test_v300_a2a_network_full_audit.py::test_no_production_kernel_diff_from_frozen_v299_git \
 --deselect=tests/test_v307_network_optins.py::test_flags_are_strictly_opt_in_and_memory_accounted \
 --disable-warnings --tb=short

PYTHONPATH="$PWD:$PWD/research/zhang_xue/src" python scripts/gpu/audit_v324_cpu_source_fullflow.py \
 --envs 64 --steps 5 --output /tmp/v324_cpu_smoke.json

PYTHONPATH="$PWD:$PWD/research/zhang_xue/src" python scripts/gpu/audit_v324_cpu_source_fullflow.py \
 --envs 256 --steps 2 --output /tmp/v324_cpu256.json
```

Những **54 ca SKIP** gồm các bài CUDA không chạy được vì Sandbox Ubuntu không có driver GPU; SKIP **không tương đương PASS**. Không chạy huấn luyện đủ 20K episode trên CPU. Đã thử điều kiện khởi chạy 1024env2 bước CPU, lúc đầu bị gate `uniform-warmup` không đủ một vector, runner kiểm toán đã sửa điều kiện cấu hình cho env >128; chưa thực thi 1024env CPU sau đó vì Sandbox RAM có hạn, **không được báo PASS**.

Hai test lịch sử **không bị xóa và không được sửa**:
- `tests/test_v300_a2a_network_full_audit.py::test_no_production_kernel_diff_from_frozen_v299_git`: đòi *không được sửa kernel kể từ V299*, mâu thuẫn với bản mới V323 có các thay đổi mã được yêu cầu và đã kiểm toán.
- `tests/test_v307_network_optins.py::test_flags_are_strictly_opt_in_and_memory_accounted`: đòi `rx_interf_energy.shape==(1,3)`, trong V323 có thêm năng lượng theo mỗi main/PHY ACK frame và sử dụng shape `(1,84)` khi 3 radio.

Đã so trên **bản V323 chính xác commit `669c7d8` không sửa**: cả hai assert lịch sử trên **đã FAIL trước V324**, và hai ca hidden-terminal seed1234 cũng đã FAIL từ trước. Chỉ hai assert lịch sử được bỏ chọn trong lượt tích hợp; lỗi hidden-terminal thực tế **đã sửa** và test hiện PASS.

## 3. Những phần vẫn chưa hoàn tất và không được tuyên bố tương đương source

- **Chưa có kết quả CUDA cho V324**; V323 trước đây chạy RTX3060 1024env×1000 steps, 1,024,000 replay rows, 3988 MATD3 updates, overflow 1000/1000 kiểm tra không lỗi nhưng chỉ đạt 5120/20000 episodes. Lượt trước có status `FAIL` do thiếu mục tiêu episodes, không phải GPU crash. V323 runner hiện phân biệt `--steps 1000` (kiểm thử tích hợp, `target_episodes=0`) với `--full-training` (20000 episode); không gán kết quả chạy cũ thành PASS/full convergence.
- Chưa test Kaggle T4×2; RTX3060 SM86 stack cũ tối ưu khoảng 1280 bytes/thread, V324 CUDA stack cần đo lại.
- Python `random.Random` MT19937 và GPU SplitMix64 **không bitwise-identical**, dù lựa chọn source channels [1,6,11] như nhau. SimPy sự kiện trùng timestamp và Warp vẫn chưa được chứng minh tương đương mọi lịch.
- UavNetSim source Python cho phép ACK mạng PHY độc lập **không giới hạn**; Warp giới hạn8/radio, DSDV FIFO32, seen1024, attempt512, source waiting list/Python queue khác. Overflow fail-closed nhưng chưa phải Python-unbounded.
- Source original có `CHANNEL_MODE=online` và `ROUTING_PROTOCOL=Greedy` theo mặc định; dự án **chủ động chọn module A2A+DSDV có sẵn** làm baseline nguồn. Payload và app DS/AoI/GCS (logical z0, RF antenna1.5m) là extension. Nguồn UavNetSim không có class GCS riêng. A2A ở GCS chưa được xác nhận là mô hình chuyên biệt air-to-ground.
- Terrain mesh và polygon tùy ý: mission phẳng chỉ dùng rectangular buildings; trước đây 1024 bài thử LoS rectangle khớp UavNetSim. Không có bằng chứng cần thay 10 rectangles hoặc ép refresh link 100ms khi endpoint đứng yên trong MAC tick1s.
- **Chưa huấn luyện/hội tụ 20.000 episode**, chưa kiểm chứng nhiệm vụ đạt toàn bộ target. Không push checkpoints/logs hoặc huấn luyện GPU thiếu tiền.

## 4. Kiểm thử GPU cuối cùng khi có thiết bị

Lệnh đã chuẩn bị và có kiểm tra CUDA fail-closed:

```bash
# Cần có GPU được cấp sẵn; không tự thuê/bật Vast.
git submodule update --init
export PYTHONPATH="$PWD:$PWD/research/zhang_xue/src"
python scripts/gpu/audit_v324_gpu_final.py \
  --output-dir /tmp/v324_gpu_source_test \
  --world-device cuda:0 --learner-device cuda:0 --steps 1000
```

Script `scripts/gpu/audit_v324_gpu_final.py` lần lượt xác minh pinned18 source → config30 → bộ test CPU+CUDA source-vs-Warp (CCA/SINR, channel1/6/11, multi PHY ACK, DSDV backoff50 seeds, GCS anten z1.5) → 1024env×1000step MATD3 replay/overflow/finite guard → JSON manifest. Chạy trên GPU có sẵn, không thuê cloud. Có thể dùng `--learner-device cuda:1` nếu Kaggle T4×2 tương thích. **Đã kiểm thử trên CPU rằng khi không có CUDA, script báo `NO_GPU` trước khi tạo output**.

Đã đặt lịch kiểm tra GPU vào **9 giờ sáng ngày 9/12/2026 (Asia/Ho_Chi_Minh)**. Nếu không có GPU hay Vast chưa có tiền, phải báo bị chặn và KHÔNG báo kết quả CUDA PASS.

## 5. Bản V324 so với V323

Code thay đổi: `events_v67.py` (sửa ngắt DIFS/backoff và tách ACK enqueue), 2 script audit, 5 test source parity/an toàn. Submodule UavNetSim giữ nguyên. Branch `experiment/v324-uavnetsim-cpu-parity-20261208`, không thay `main`.
