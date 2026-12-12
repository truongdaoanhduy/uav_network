# V394 — TRACK 1: thẩm định độc lập 21 mục 2+1, nguyên nhân → vá → CPU thử → quyết định

> Scope CHỈ Track1 trong ZIP người dùng gửi `V394_GPU_2xT4_FP32_MATD3_MASAC_AND_REMAINING21_FIXES_20261211.zip` (SHA256 `c835de998fe5e92a0244c48ffc1d4e5aee2311bc2bac625a6ce95ceb307672a9`), phần `adjudication/track1_adjudicated.md` và `patches/V394_REMAINING_21_SURGICAL_PATCH_GUIDE_VI.md`. Đây là hồ sơ **đối chiếu riêng** với mã V394/D5 trực tiếp, không nhận các phán quyết “2+1 CONSENSUS” là bằng chứng thay cho test. Không thay thế MATD3/MASAC sạch của Track2, không đổi 2×T4 replay pipeline Track3.

## Kết luận điều kiện nghiệm thu

- **RED**: 4/4 test mục tiêu được tái hiện thất bại trên D5 cũ: ACK preflight flag, UQ8.8 MAX, World/Replay devices, per-world episode metrics repeated readbacks. `audit/track1/RED_ACTUAL_CPU_FAIL.log`.
- **GREEN tích hợp cuối**: `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`: **424 test passed, 144 subtests passed, 0 fail** trên CPU (tập hồi quy chọn lọc; không phải toàn repository).
- **Hồ sơ đời cũ**: `audit/track1/LEGACY_FLAG_COMPAT_CPU.log` — 42 pass, 12 skip (thiếu GPU). `audit/track1/SECONDARY_WIDE_CPU_AFTER_EPISODE_FIX.log` — 164 pass, 12 skip rồi 1 fail baseline V386 UQ8.8 eta=0 ở test lịch sử, chưa xem là full green; đã tồn tại trước Track1.
- **CPU Smoke Neighbor82**: `audit/track1/FINAL_NEIGHBOR82_18STEP_CPU.log` — 18 bước, 102 GCS DATA, 102 E2E ACK, overflow 0, GCS DS 51 cells.
- **Missing Warp**: `D5_10_NO_WARP_IMPORT_NEGATIVE.log` — 5/5 module fail import; `D5_10_NO_WARP_IMPORT_AFTER_GUARDS.log` — 5/5 module import PASS sau bảo vệ HAS_WARP; `D5_10_GUARDS_CPU_REGRESSION.log` — 41 CPU PASS.
- **CUDA gate**: `CUDA_GATE_CPU_SMOKE.json` trả CPU_SMOKE_PASS; `CUDA_GATE_DEFERRED_NO_DRIVER.json` trả DEFERRED_NO_CUDA + exit=3; GPU real *chưa chạy*.
- **Sync evidence**: `NUMPY_READBACKS_NEW.log` đo thực tế 131 WarpArray.numpy calls qua 2 vector steps CPU (~65.5/step, bao gồm phần khởi tạo/tổng kết). Theo NVIDIA Warp 1.18 FAQ <https://nvidia.github.io/warp/v1.18/user_guide/faq.html>, `.numpy()` trên CUDA là synchronous host readback. Đây KHÔNG là profile GPU stall; không tuyên bố D5-02 đã xong.
- Production giữ **Neighbor82 only**, DSDV chỉ legacy test/source. Không GPU training, Kaggle/Clore setup/VRAM benchmark hay 2×T4 DDP được thực hiện trên Sandbox CPU này.

## Danh sách đầy đủ 21 mục / 3 tier và trạng thái thực tế

| Tier | ID | Trạng thái sau vá | Bằng chứng gần nhất |
|---:|---|---|---|
| 1 | `D5-01` | `PARTIAL_CPU_PASS` | `audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.json` |
| 1 | `D5-02` | `PARTIAL_CPU_PASS` | `audit/track1/SECONDARY_WIDE_CPU_AFTER_EPISODE_FIX.log` |
| 1 | `D5-11` | `CPU_PASS_PRODUCTION` | `audit/track1/GREEN_DSDV_LEGACY_AND_V377_CONTRACT.log` |
| 1 | `D1-03` | `CPU_CONFIG_PASS_GPU_DEFERRED` | `audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.json` |
| 2 | `D5-17` | `CPU_PASS_BOUND_GPU_DEFERRED` | `audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.json` |
| 2 | `D5-07` | `CPU_PASS_LATENT_MODE` | `audit/track1/GREEN_EXTENDED_CPU_CASES.log` |
| 2 | `D4-02` | `CPU_BASELINE_PASS_GPU_GATE_DEFERRED` | `audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.json` |
| 2 | `D4-08` | `CPU_BASELINE_PASS_GPU_GATE_DEFERRED` | `audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.json` |
| 2 | `D2-21` | `CPU_PASS_GPU_DEFERRED` | `audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.json` |
| 2 | `D5-10` | `CPU_PASS_FIVE_IMPORTS` | `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log` |
| 3 | `D1-07` | `DEFERRED_FIXED_DT` | `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log` |
| 3 | `D1-19` | `DEFERRED_ZENG_CALIBRATION` | `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log` |
| 3 | `D2-18` | `DEFERRED_RNG_ABI` | `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log` |
| 3 | `D3-11` | `DEFERRED_UPSTREAM_REFERENCE` | `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log` |
| 3 | `D3-13` | `DEFERRED_LEGACY_ENERGY` | `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log` |
| 3 | `D3-14` | `DEFERRED_FIXED_SWARM` | `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log` |
| 3 | `D4-06` | `DEFERRED_DSDV_LEGACY` | `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log` |
| 3 | `D4-10` | `DEFERRED_FIXED_SWARM` | `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log` |
| 3 | `D5-13` | `DEFERRED_FIXED_GEOMETRY_ABI` | `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log` |
| 3 | `D5-12` | `NOT_REPRODUCED_CLOSED` | `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log` |
| 3 | `D5-23` | `REJECTED_CONFLICT_CLOSED` | `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log` |

## Tier 1 — từng mục nguyên nhân, thay đổi, giới hạn và đường dẫn log

### D5-01 — Khóa cứng CPU-only và hardcode thiết bị CPU xuyên suốt Runtime, Factory, Trainer, Checkpoint và Metrics

- **Tình trạng D5 gốc:** `PARTIAL_CPU_PASS`; **kết luận mới:** `PARTIAL_CPU_PASS`.
- **Nguyên nhân gốc trong audit cũ:** 6 điều kiện trong `GPUWorldV80Params.validate()` ném `ValueError` khi `self.device != 'cpu'`; `make_world_params` chặn `device != 'cpu'`; `make_one_hop_world_v365` thiếu tham số `device`; `hop_mask_v365` và `_obs95` hardcode `learner_device='cpu'`; `one_hop_final_metrics_v392.py` hardcode `'world_device': 'cpu'` và `'cuda_parity_tested': False`; `one_hop_checkpoint_v383.py:48` khóa cứng `world.device != 'cpu'`.
- **Đã làm hoặc quyết định giữ nguyên:** Thêm world_device/learner_device/replay_device cpu,cuda:0,cuda:1 cho trainer, schema, CLI, World, replay và checkpoint; enforce đúng CUDA index; hỗ trợ torch prior trên World device, không còn np.asarray done_mask trên CUDA.
- **Chưa làm, vì sao/chứng cứ cần thêm:** Chưa có GPU driver để chạy thật các mode CUDA mixed-device, lưu/tải checkpoint trên GPU và đo VRAM/race. Các đường thu thập metric vẫn có copy về CPU; không tuyên bố pipeline zero-sync hay đã chạy CUDA.
- **Code đang liên quan:** `scripts/gpu/train_one_hop_power_v365.py`, `scripts/gpu/one_hop_action_units_v383.py`, `scripts/gpu/one_hop_checkpoint_v383.py`, `scripts/gpu/v380_neighbor82_schema.py`, `scripts/gpu/one_hop_cli_v383.py`, `uav_network/algorithms/core/one_hop_replay_v383.py`, `scripts/gpu/one_hop_metrics_v387.py`, `scripts/gpu/one_hop_final_metrics_v392.py`.
- **Log/đầu ra thực tế hiện diện:** `audit/track1/RED_ACTUAL_CPU_FAIL.log`, `audit/track1/GREEN_STAGE3_TRAIN_AND_RESUME.log`, `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`, `audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.json`.
- **Hồ sơ gốc không sửa:** `audit/domain5/STATUS_27.json` và `audit/master_domains_1_to_5/MASTER_REPORT_111_FROM_DOMAIN1_TO_DOMAIN5_VI.md`.

### D5-02 — Bão đồng bộ Host-Device (`.numpy()` / `.cpu()` / `bool(...all())`) mỗi bước và trả về tensor CPU bắt buộc

- **Tình trạng D5 gốc:** `PARTIAL_CPU_PASS`; **kết luận mới:** `PARTIAL_CPU_PASS`.
- **Nguyên nhân gốc trong audit cũ:** Các hàm trong vòng lặp nóng liên tục chép mảng Warp sang NumPy/CPU (`gcs_information_gain_v387`, `funded_idle_baseline_v386`, `decompose_step_energy_v386`, `post_preflight_active_v388`, `capture_completed_episodes` gọi 8 lần `.numpy()` *bên trong* vòng `for e in np.flatnonzero(done):`, cùng hàng loạt `bool(...all())` trong các hàm kiểm tra đầu vào).
- **Đã làm hoặc quyết định giữ nguyên:** Giảm nhiều lần đọc lặp O(N_done) của metrics episode xuống 1 snapshot/tensor cho mỗi trường, chuyển tích lũy return trên World device khi CUDA, bỏ ép CPU của một số action/replay/energy path; bộ nhớ CPU JSON legacy vẫn tương thích.
- **Chưa làm, vì sao/chứng cứ cần thêm:** Chưa triệt tiêu host-sync: phép đo instrument 2 vector steps thực tế vẫn có 131 gọi WarpArray.numpy(), 65.5 calls/step (bao gồm khởi tạo/kết quả cuối); còn `_counters`, `metrics_v313`, kiểm tra strict và số liệu per-step. NVIDIA Warp xác nhận .numpy() GPU đồng bộ D2H. Chưa đo CUDA stream stalls, >95-110 con số đầu chỉ là giả thuyết dự đoán, không phải phép đo.
- **Code đang liên quan:** `scripts/gpu/one_hop_episode_metrics_v383.py`, `scripts/gpu/train_one_hop_power_v365.py`, `scripts/gpu/one_hop_action_units_v383.py`, `scripts/gpu/one_hop_energy_ledger_v386.py`, `scripts/gpu/one_hop_energy_stats_v388.py`, `scripts/gpu/hello_data_experiment_v338.py`.
- **Log/đầu ra thực tế hiện diện:** `audit/track1/RED_ACTUAL_CPU_FAIL.log`, `audit/track1/NUMPY_READBACKS_NEW.log`, `audit/track1/GREEN_EPISODE_JSON_BACKWARD_COMPAT.log`, `audit/track1/SECONDARY_WIDE_CPU_AFTER_EPISODE_FIX.log`.
- **Hồ sơ gốc không sửa:** `audit/domain5/STATUS_27.json` và `audit/master_domains_1_to_5/MASTER_REPORT_111_FROM_DOMAIN1_TO_DOMAIN5_VI.md`.

### D5-11 — Trôi lệch Schema/Manifest V378–V394 và đọc `os.environ` mỗi bước trong `mission_v80.py`

- **Tình trạng D5 gốc:** `PARTIAL_CPU_PASS`; **kết luận mới:** `CPU_PASS_PRODUCTION`.
- **Nguyên nhân gốc trong audit cũ:** (1) `v380_neighbor82_schema.py:45` báo nhầm khóa tùy chọn hợp lệ vào `extra` và thiếu các khóa V392–V394; (2) `effective_runtime_manifest_v378.py` thiếu cờ công suất/lắng nghe/ưu tiên và 4 cờ `os.environ` chuyển động; (3) `mission_v80.py:260-284` đọc 4 biến `os.environ` ở mỗi bước `step()`.
- **Đã làm hoặc quyết định giữ nguyên:** World Neighbor82 ghi snapshot 4 cờ môi trường trước reset và chỉ dùng snapshot trong step, checkpoint contract và manifest. MATD3 learner cache UAV_FAST_TRAINING tại __init__. Giữ động học env cũ cho những scenario legacy không phải Neighbor82 để không phá contract của tests V248/V283/V348.
- **Chưa làm, vì sao/chứng cứ cần thêm:** Chưa đo throughput GPU; snapshot immutability và backward compatibility đã qua test CPU. Cờ env của legacy có chủ đích vẫn đọc lại vì hợp đồng lịch sử.
- **Code đang liên quan:** `research/zhang_xue/src/zhang_xue/gpu/mission_v80_runtime_env_v395.py`, `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py`, `scripts/gpu/data_power_world_v343.py`, `scripts/gpu/effective_runtime_manifest_v378.py`, `uav_network/algorithms/matd3/learner.py`.
- **Log/đầu ra thực tế hiện diện:** `audit/track1/GREEN_EXTENDED_CPU_CASES.log`, `audit/track1/LEGACY_FLAG_COMPAT_CPU.log`, `audit/track1/GREEN_DSDV_LEGACY_AND_V377_CONTRACT.log`.
- **Hồ sơ gốc không sửa:** `audit/domain5/STATUS_27.json` và `audit/master_domains_1_to_5/MASTER_REPORT_111_FROM_DOMAIN1_TO_DOMAIN5_VI.md`.

### D1-03 — Hard `device != 'cpu'` Guards Block CUDA Execution for Active V394 Features

- **Tình trạng D5 gốc:** `DEFERRED_GPU`; **kết luận mới:** `CPU_CONFIG_PASS_GPU_DEFERRED`.
- **Nguyên nhân gốc trong audit cũ:** Nhiều validation cấm device CUDA ở mission_v80 và script; phụ thuộc D5 race/host-readback.
- **Đã làm hoặc quyết định giữ nguyên:** Thêm cờ opt-in `allow_unverified_cuda_v330` mặc định False; chỉ cho phép kết hợp V330 moving PHY+CUDA khi người chạy bật cờ, không làm thay đổi production Neighbor82 vì V330 là nhánh DSDV experiment riêng.
- **Chưa làm, vì sao/chứng cứ cần thêm:** Chưa chứng minh Warp event-time 100-slice đúng/race-free trên CUDA. Test chỉ kiểm tra validate contract trên CPU, không thực thi CUDA. Nếu chưa chạy GPU parity phải giữ cờ False.
- **Code đang liên quan:** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py`.
- **Log/đầu ra thực tế hiện diện:** `audit/track1/GREEN_EXTENDED_CPU_CASES.log`, `audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.json`.
- **Hồ sơ gốc không sửa:** `audit/domain1/RESULTS_22.json` và `audit/master_domains_1_to_5/MASTER_REPORT_111_FROM_DOMAIN1_TO_DOMAIN5_VI.md`.


## Tier 2 — từng mục nguyên nhân, thay đổi, giới hạn và đường dẫn log

### D5-17 — `full_step_reserve_j` không đủ chặn trên khi ACK sidecar chồng lấn trong Mode-2

- **Tình trạng D5 gốc:** `PARTIAL_CPU_PASS`; **kết luận mới:** `CPU_PASS_BOUND_GPU_DEFERRED`.
- **Nguyên nhân gốc trong audit cũ:** `full_step_reserve_j` giả định airtime TX bị chặn bởi `dt_s` và bù trừ với RX/IDLE, nhưng ở Mode-2 (`dsdv`/`neighbor82`), `radio_energy_v383.py:3-4, 32-53` tính cộng dồn `total_us = main_tx_us + ack_us` đồng thời vẫn tính `listen_s = dt_s - busy_us * 1e-6`. UAV vừa qua preflight vẫn có thể bị âm/cắt pin khi ACK chồng lấn.
- **Đã làm hoặc quyết định giữ nguyên:** Sửa thứ tự ACK flag trước super preflight; dự phòng SOURCE_PHY_ACK_CAP thay vì n_radio-1 và chặn `ack_us > cap*dt` trong hai kernel debit/validate. Test đối kháng 9x1s ACK yêu cầu overflow trước khi trừ pin của bất kỳ UAV nào.
- **Chưa làm, vì sao/chứng cứ cần thêm:** Thiếu stress CUDA worst-case nhiều sidecar ACK, và proof analytic complete của mọi timeline; cap là cận thiết kế, không phải bằng chứng packet-trace UavNetSim. Bỏ giới hạn này sẽ gây nguy cơ âm pin.
- **Code đang liên quan:** `scripts/gpu/one_hop_world_v365.py`, `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py`, `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py`.
- **Log/đầu ra thực tế hiện diện:** `audit/track1/RED_ACTUAL_CPU_FAIL.log`, `audit/track1/GREEN_EXTENDED_CPU_CASES.log`, `audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.json`.
- **Hồ sơ gốc không sửa:** `audit/domain5/STATUS_27.json` và `audit/master_domains_1_to_5/MASTER_REPORT_111_FROM_DOMAIN1_TO_DOMAIN5_VI.md`.

### D5-07 — Thiếu hệ số suy giảm theo thời gian `exp(-eta * age)` trong `_compute_zhang_reward_v288` và `update_gcs_info_v387`

- **Tình trạng D5 gốc:** `PARTIAL_CPU_PASS`; **kết luận mới:** `CPU_PASS_LATENT_MODE`.
- **Nguyên nhân gốc trong audit cũ:** Cả 2 kernel chỉ tính `factor = 1.0 if static_raw_count != 0 else 1.0/256.0` và bỏ hoàn toàn `wp.exp(-eta * age)`, khiến chế độ EWMA (`static_raw_count=False, ds_aoi_eta > 0`) lệch khỏi bản đồ niềm tin suy giảm trong `_reward_v79`.
- **Đã làm hoặc quyết định giữ nguyên:** Thêm MAX/SUM branch cho cả UQ8.8 trong _fuse_uq88_v364; RED test hai origin trước đây MAX==SUM; GREEN test phân biệt MAX=.80 vs SUM=.96 theo test synthetic.
- **Chưa làm, vì sao/chứng cứ cần thêm:** V394 schema chủ động từ chối static_raw_count=False cùng zhang_max_fusion_v364=True ở production. Đây là lỗi latent helper được vá để parity logic, không thể coi là bug đang kích hoạt trong cấu hình V394 hiện tại; không tự mở kết hợp schema.
- **Code đang liên quan:** `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_fusion_v395.py`, `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py`.
- **Log/đầu ra thực tế hiện diện:** `audit/track1/RED_ACTUAL_CPU_FAIL.log`, `audit/track1/GREEN_EXTENDED_CPU_CASES.log`.
- **Hồ sơ gốc không sửa:** `audit/domain5/STATUS_27.json` và `audit/master_domains_1_to_5/MASTER_REPORT_111_FROM_DOMAIN1_TO_DOMAIN5_VI.md`.

### D4-02 — Simultaneous-Event Radio-Index Tie-Breaking Bias & Single-Loop Phase Interleaving in `_step_v67_lane`

- **Tình trạng D5 gốc:** `PARTIAL_CPU_PASS`; **kết luận mới:** `CPU_BASELINE_PASS_GPU_GATE_DEFERRED`.
- **Nguyên nhân gốc trong audit cũ:** `_step_v67_lane` chạy 6 pha phụ thuộc nhân quả trong cùng một vòng lặp `for r in range(dims.n_radio):` (`233-308`), và chạy `_arm_idle_v67` (`415`) bên trong vòng lặp phát (`310-415`). Radio chỉ số nhỏ (`r0 < r1`) bị cảm biến kênh trước khi `r1` kết thúc TX, phát direct ACK trước khi `r1` kết thúc TX hoặc tham gia `ready_mask`, và vào `ST_DIFS` trước khi `r1` gọi `_start_v67`.
- **Đã làm hoặc quyết định giữ nguyên:** Giữ 6-barrier MAC D4 đã kiểm CPU; tạo gate độc lập chạy cùng scenario/seed trên CPU vs một CUDA GPU, so sánh event_count, retries, ACK, source poll timing, airtime, battery.
- **Chưa làm, vì sao/chứng cứ cần thêm:** Không có CUDA driver nên gate trả exit=3 DEFERRED_NO_CUDA; chưa chứng minh radio-ID permutation invariance, mọi event tại cùng microsecond và không có race. Gate đã viết là smoke/parity cơ bản, chưa exhaustive.
- **Code đang liên quan:** `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py`, `research/zhang_xue/src/zhang_xue/gpu/kernels/event_phases_v395.py`, `audit/track1/kaggle_2xt4_parity_gate_v395.py`.
- **Log/đầu ra thực tế hiện diện:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`, `audit/track1/CUDA_GATE_CPU_SMOKE.json`, `audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.json`.
- **Hồ sơ gốc không sửa:** `audit/domain4/STATUS_20.json` và `audit/master_domains_1_to_5/MASTER_REPORT_111_FROM_DOMAIN1_TO_DOMAIN5_VI.md`.

### D4-08 — Direct PHY ACK Interrupts Bypass `source_listen_poll_due` (1 µs) & `wait_idle_channel` (20 µs)

- **Tình trạng D5 gốc:** `PARTIAL_CPU_PASS`; **kết luận mới:** `CPU_BASELINE_PASS_GPU_GATE_DEFERRED`.
- **Nguyên nhân gốc trong audit cũ:** Với DATA/HELLO ở `route_mode == 2`, `mac_v67.py:255-262` đặt `source_listen_poll_due[e, rx] = s.now[e] + 1`, để tại `t + 1` đóng băng backoff và vào chu kỳ `wait_idle_channel` 20 µs. Ngược lại, `_v316_start_source_direct_ack` cưỡng ép về `ST_IDLE` ngay tại `t_min` mà không đặt `source_listen_poll_due`, giúp listener bỏ qua hoàn toàn cơ chế thăm dò 20 µs của UavNetSim (`csma_ca.py:188-209`).
- **Đã làm hoặc quyết định giữ nguyên:** Giữ direct ACK poll due=now+1us có từ D4; gate so sánh source_listen_poll_due, source_direct_ack_phy_ok với CPU và phân biệt chính xác status khi thiếu GPU.
- **Chưa làm, vì sao/chứng cứ cần thêm:** Chưa xây dựng exhaustive adversarial matrix nhiều ACK sidecar cùng 1us và channel busy trên T4; không tuyên bố tương đương upstream full timeline.
- **Code đang liên quan:** `research/zhang_xue/src/zhang_xue/gpu/kernels/event_queue_v383.py`, `audit/track1/kaggle_2xt4_parity_gate_v395.py`.
- **Log/đầu ra thực tế hiện diện:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`, `audit/track1/CUDA_GATE_CPU_SMOKE.json`, `audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.json`.
- **Hồ sơ gốc không sửa:** `audit/domain4/STATUS_20.json` và `audit/master_domains_1_to_5/MASTER_REPORT_111_FROM_DOMAIN1_TO_DOMAIN5_VI.md`.

### D2-21 — Harness & Utility Validation / Hardcoding Bugs (`peer_ds_evidence_v340.py`, `aoi_metrics.py`, `coverage_metrics.py`, `keyed_rng.py`, `gimbal_cone.py`)

- **Tình trạng D5 gốc:** `PARTIAL_CPU_PASS`; **kết luận mới:** `CPU_PASS_GPU_DEFERRED`.
- **Nguyên nhân gốc trong audit cũ:** Peer harness hardcode 24 steps, coverage index không validate, keyed RNG overflow, AoI dt=1, gimbal bool.
- **Đã làm hoặc quyết định giữ nguyên:** Peer-then-mule evaluation harness nhận tham số/CLI device; cấp phát Torch/Warp xy, dest, HELLO power cùng device; CPU smoke đã chạy thực tế, không chỉ inspect signature.
- **Chưa làm, vì sao/chứng cứ cần thêm:** Chưa chạy peer evidence harness trên CUDA; không đạt GPU parity/throughput cho peer+data mule nên giữ deferred phần GPU.
- **Code đang liên quan:** `scripts/gpu/peer_ds_evidence_v340.py`.
- **Log/đầu ra thực tế hiện diện:** `audit/track1/GREEN_EXTENDED_CPU_CASES.log`, `audit/track1/CUDA_GATE_DEFERRED_NO_DRIVER.json`.
- **Hồ sơ gốc không sửa:** `audit/domain2/STATUS_21.json` và `audit/master_domains_1_to_5/MASTER_REPORT_111_FROM_DOMAIN1_TO_DOMAIN5_VI.md`.

### D5-10 — Decorator `@wp.kernel` / `@wp.func` không có guard `if HAS_WARP:`

- **Tình trạng D5 gốc:** `DEFERRED`; **kết luận mới:** `CPU_PASS_FIVE_IMPORTS`.
- **Nguyên nhân gốc trong audit cũ:** Các decorator `@wp.kernel`/`@wp.func` (và `import warp as wp` trực tiếp tại `one_hop_world_v365.py:24`) chạy vô điều kiện khi import, gây lỗi trên môi trường không cài `warp-lang`.
- **Đã làm hoặc quyết định giữ nguyên:** Bọc guard HAS_WARP cho đúng 5 module nêu trong thẩm định: one_hop_world, gcs_information_gain, events.py, injection.py, reset.py. RED simulated no-Warp 5 FAIL, GREEN simulated no-Warp 5 PASS. Fallback khi gọi World không có Warp từ chối bằng RuntimeError dễ hiểu.
- **Chưa làm, vì sao/chứng cứ cần thêm:** Không khẳng định toàn repo hỗ trợ import/runtime không Warp; còn nhiều module khác hard-depend Warp. CUDA execution kernels bên trong vẫn chưa kiểm GPU.
- **Code đang liên quan:** `scripts/gpu/one_hop_world_v365.py`, `scripts/gpu/gcs_information_gain_v387.py`, `research/zhang_xue/src/zhang_xue/gpu/kernels/events.py`, `research/zhang_xue/src/zhang_xue/gpu/kernels/injection.py`, `research/zhang_xue/src/zhang_xue/gpu/kernels/reset.py`.
- **Log/đầu ra thực tế hiện diện:** `audit/track1/D5_10_NO_WARP_IMPORT_NEGATIVE.log`, `audit/track1/D5_10_NO_WARP_IMPORT_AFTER_GUARDS.log`, `audit/track1/D5_10_GUARDS_CPU_REGRESSION.log`, `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.
- **Hồ sơ gốc không sửa:** `audit/domain5/STATUS_27.json` và `audit/master_domains_1_to_5/MASTER_REPORT_111_FROM_DOMAIN1_TO_DOMAIN5_VI.md`.


## Tier 3 — từng mục nguyên nhân, thay đổi, giới hạn và đường dẫn log

### D1-07 — Hardcoded `dt_s = 1.0` in `_safe_xy_v79`, `_pair_safe_v79`, `_move_v79` & Seconds-vs-Ticks Mismatch in `_reward_v79` / `transition.py`

- **Tình trạng D5 gốc:** `DEFERRED_FIXED_DT`; **kết luận mới:** `DEFERRED_FIXED_DT`.
- **Nguyên nhân gốc trong audit cũ:** Các hàm legacy dùng đơn vị dt=1s trực tiếp; chuyển sang dt khác sẽ sai vận tốc/phạt/thời gian.
- **Đã làm hoặc quyết định giữ nguyên:** Giữ nguyên dt_s=1s đúng V394 baseline, không sửa từng module timebase đơn lẻ.
- **Chưa làm, vì sao/chứng cứ cần thêm:** Thay dt yêu cầu điều chỉnh đồng bộ MAC/sensing/kinematics/energy và test lại full timebase, ngoài phạm vi Track1 GPU enable.
- **Code đang liên quan:** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py`.
- **Log/đầu ra thực tế hiện diện:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.
- **Hồ sơ gốc không sửa:** `audit/domain1/RESULTS_22.json` và `audit/master_domains_1_to_5/MASTER_REPORT_111_FROM_DOMAIN1_TO_DOMAIN5_VI.md`.

### D1-19 — Hardcoded Zeng Propulsion Constants and Zhang Penalty Weights (`30.0`, `20.0`) Ignore Config Overrides

- **Tình trạng D5 gốc:** `PARTIAL_CPU_PASS`; **kết luận mới:** `DEFERRED_ZENG_CALIBRATION`.
- **Nguyên nhân gốc trong audit cũ:** Trọng số reward 30/20 và các hằng số Zeng hardcode thay vì params.
- **Đã làm hoặc quyết định giữ nguyên:** Giữ giá trị vật lý Zeng của baseline, Zhang omega3/4 đã tham số hóa từ D1.
- **Chưa làm, vì sao/chứng cứ cần thêm:** Mở biến mọi hằng Zeng sẽ thay mô hình năng lượng khoa học cần ablation/calibration; không phải CUDA blocker.
- **Code đang liên quan:** `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py`.
- **Log/đầu ra thực tế hiện diện:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.
- **Hồ sơ gốc không sửa:** `audit/domain1/RESULTS_22.json` và `audit/master_domains_1_to_5/MASTER_REPORT_111_FROM_DOMAIN1_TO_DOMAIN5_VI.md`.

### D2-18 — Sensing RNG Hazards: Legacy `_sense_visible_v79` Overflow & FoV Coupling, Silent RNG Stream Switch in `sensing_v267.py` & Unchecked Bitfield Packing

- **Tình trạng D5 gốc:** `PARTIAL_CPU_PASS`; **kết luận mới:** `DEFERRED_RNG_ABI`.
- **Nguyên nhân gốc trong audit cũ:** RNG legacy dùng int32 XOR có rủi ro overflow/coupling FoV; bitfield không mask, alias khi episode>524287.
- **Đã làm hoặc quyết định giữ nguyên:** Giữ giới hạn RNG episode 19-bit kèm guard của D2, không đổi seed/key packing khi chuẩn bị GPU.
- **Chưa làm, vì sao/chứng cứ cần thêm:** Thay key RNG phá reproducibility, chưa có GPU common-random parity; scope V394 dưới 524288 episode.
- **Code đang liên quan:** `research/zhang_xue/src/zhang_xue/gpu/kernels/sensing_v267.py`.
- **Log/đầu ra thực tế hiện diện:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.
- **Hồ sơ gốc không sửa:** `audit/domain2/STATUS_21.json` và `audit/master_domains_1_to_5/MASTER_REPORT_111_FROM_DOMAIN1_TO_DOMAIN5_VI.md`.

### D3-11 — CPU Reference `communication/channel.py` Deviates From UavNetSim-v1 PHY (Peak vs. Overlap SINR, Single-Lock RX, Single-Channel, Missing `radio_alive`, Unlatched TX Power)

- **Tình trạng D5 gốc:** `PARTIAL_CPU_PASS`; **kết luận mới:** `DEFERRED_UPSTREAM_REFERENCE`.
- **Nguyên nhân gốc trong audit cũ:** CPU reference `communication/channel.py` không loại dead TX, power không chốt, chỉ một kênh và SINR nhiễu đỉnh.
- **Đã làm hoặc quyết định giữ nguyên:** Không thay kênh Python NumPy CPU tham chiếu; Warp dùng PHY kernel khác.
- **Chưa làm, vì sao/chứng cứ cần thêm:** Tương đương packet event interference/overlap với UavNetSim cần trace oracle riêng, không thể kết luận từ test Warp đơn lẻ.
- **Code đang liên quan:** `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py`.
- **Log/đầu ra thực tế hiện diện:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.
- **Hồ sơ gốc không sửa:** `audit/domain3/STATUS_21.json` và `audit/master_domains_1_to_5/MASTER_REPORT_111_FROM_DOMAIN1_TO_DOMAIN5_VI.md`.

### D3-13 — Uncalled Legacy Energy Kernels (`radio_listen_v345.py`, `ack_power_v373.py`, `hello_power_v337.py`, `data_power_v343.py`) Remain Importable With Active Defects

- **Tình trạng D5 gốc:** `PARTIAL_CPU_PASS`; **kết luận mới:** `DEFERRED_LEGACY_ENERGY`.
- **Nguyên nhân gốc trong audit cũ:** 4 kernel energy legacy không gọi ở đường active, nhưng dead battery, RX union và API thiếu giới hạn pin tối đa / PA scalar.
- **Đã làm hoặc quyết định giữ nguyên:** Giữ 4 kernel năng lượng legacy chưa còn active trong production thay vì sửa API lén.
- **Chưa làm, vì sao/chứng cứ cần thêm:** Cần version API/trace compatibility khi mở lại legacy, không ảnh hưởng main radio_energy_v383 theo contract V394.
- **Code đang liên quan:** `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_energy_v383.py`.
- **Log/đầu ra thực tế hiện diện:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.
- **Hồ sơ gốc không sửa:** `audit/domain3/STATUS_21.json` và `audit/master_domains_1_to_5/MASTER_REPORT_111_FROM_DOMAIN1_TO_DOMAIN5_VI.md`.

### D3-14 — Hardcoded 6-UAV / `gcs_id == 6` Topology in `gcs_rf_v323.py`, `phy_motion_v330.py`, and `mission_v80.py`

- **Tình trạng D5 gốc:** `PARTIAL_CPU_PASS`; **kết luận mới:** `DEFERRED_FIXED_SWARM`.
- **Nguyên nhân gốc trong audit cũ:** Các kernel RF và launcher ghi cứng 6/7 radio dù MAC network có n_uav biến đổi.
- **Đã làm hoặc quyết định giữ nguyên:** Giữ n_uav=6 và n_radio=7 theo 95D/90D Actor contract.
- **Chưa làm, vì sao/chứng cứ cần thêm:** Mở biến shape thay Actor/Critic/checkpoint/Warps layout; không sửa được đúng bằng một thay đổi số nguyên.
- **Code đang liên quan:** `scripts/gpu/one_hop_world_v365.py`.
- **Log/đầu ra thực tế hiện diện:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.
- **Hồ sơ gốc không sửa:** `audit/domain3/STATUS_21.json` và `audit/master_domains_1_to_5/MASTER_REPORT_111_FROM_DOMAIN1_TO_DOMAIN5_VI.md`.

### D4-06 — DSDV Relay `visited`-Bitmask Loop Rejection & `max_hops` Cap Diverge from UavNetSim DSDV in `route_mode == 2`

- **Tình trạng D5 gốc:** `PARTIAL_CPU_PASS`; **kết luận mới:** `DEFERRED_DSDV_LEGACY`.
- **Nguyên nhân gốc trong audit cũ:** UavNetSim DSDV (`drone.py:439`, `dsdv_routing_table.py:39-51`) không dùng bitmask `visited` và không có trần `max_hops`, chỉ kết thúc vòng lặp bằng `current_ttl >= n_drones + 1` (đã có tại `event_finish_v383.py:210`). Warp kiểm tra thêm `hops <= dims.max_hops` và bit `visited` ngay cả trong `route_mode == 2`, làm tắt hop ACK và ép nút phát đốt MAC retry.
- **Đã làm hoặc quyết định giữ nguyên:** Không phục hồi DSDV production; Neighbor82 tiếp tục chọn trực tiếp next-hop/GCS theo policy.
- **Chưa làm, vì sao/chứng cứ cần thêm:** DSDV visited/max_hops chỉ legacy; phải có packet trace oracle nguồn nếu muốn chứng minh tương đương DSDV chứ không được đổi Neighbor82.
- **Code đang liên quan:** `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py`.
- **Log/đầu ra thực tế hiện diện:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.
- **Hồ sơ gốc không sửa:** `audit/domain4/STATUS_20.json` và `audit/master_domains_1_to_5/MASTER_REPORT_111_FROM_DOMAIN1_TO_DOMAIN5_VI.md`.

### D4-10 — Hardcoded 6-UAV / 7-Radio Constants Break Parameterized Swarm Sizes (`n_uav != 6`)

- **Tình trạng D5 gốc:** `PARTIAL_CPU_PASS`; **kết luận mới:** `DEFERRED_FIXED_SWARM`.
- **Nguyên nhân gốc trong audit cũ:** `mission_v89_hello_peer.py` viết cứng `if tx < 6:`, `for peer in range(6):`; `mission_v79.py` launch cứng `(self.envs, 7)` và `(self.envs, 6)`; `dest_v341.py` viết cứng `range(6)` và `code == 7`; `neighbor_hello_v377.py` từ chối `sender_id > 6` dù định dạng wire `!BBH` chứa được `0..255`.
- **Đã làm hoặc quyết định giữ nguyên:** Giữ full mission 6-UAV/7-radio ABI, có các helper standalone 8-UAV nhưng không bật full launcher.
- **Chưa làm, vì sao/chứng cứ cần thêm:** Nâng 8-UAV cần thiết kế actor masks, memory, critic và checkpoint phiên bản mới.
- **Code đang liên quan:** `scripts/gpu/one_hop_world_v365.py`.
- **Log/đầu ra thực tế hiện diện:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.
- **Hồ sơ gốc không sửa:** `audit/domain4/STATUS_20.json` và `audit/master_domains_1_to_5/MASTER_REPORT_111_FROM_DOMAIN1_TO_DOMAIN5_VI.md`.

### D5-13 — Hardcode biên bản đồ `1000.0` trong `_zhang_penalty_v284` & hằng số cứng `6` UAV / `7` Radio / `20×20` lưới

- **Tình trạng D5 gốc:** `DEFERRED`; **kết luận mới:** `DEFERRED_FIXED_GEOMETRY_ABI`.
- **Nguyên nhân gốc trong audit cũ:** Biên sân bay `1000.0`, số UAV `6`, số radio `7`, số ô `400` và offset lát quan sát bị ghi cứng thay vì lấy từ `SimDimsV67` / `GPUWorldV79Params`.
- **Đã làm hoặc quyết định giữ nguyên:** Giữ map 1000×1000m, DS 20×20, 6 UAV cố định V394.
- **Chưa làm, vì sao/chứng cứ cần thêm:** Grid/world size dynamic là thay phiên bản nghiên cứu, không thuộc nhiệm vụ bật CUDA hoặc sửa lỗi nguồn Track1.
- **Code đang liên quan:** `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py`.
- **Log/đầu ra thực tế hiện diện:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.
- **Hồ sơ gốc không sửa:** `audit/domain5/STATUS_27.json` và `audit/master_domains_1_to_5/MASTER_REPORT_111_FROM_DOMAIN1_TO_DOMAIN5_VI.md`.

### D5-12 — Tính toán công suất đẩy FP32 thừa (dead code) trong `_move_nominal_force_accel_v393`

- **Tình trạng D5 gốc:** `NOT_REPRODUCED`; **kết luận mới:** `NOT_REPRODUCED_CLOSED`.
- **Nguyên nhân gốc trong audit cũ:** Dòng 88–92 tính `v`, `x`, `p_blade`, `p_ind`, `p_par` (gồm 3 phép `wp.sqrt`) rồi bỏ hoàn toàn, dùng `_zeng_accel_power_w_v393(...)` ở dòng 94.
- **Đã làm hoặc quyết định giữ nguyên:** Đối chiếu D4 HEAD và current: zhang_no_shield trực tiếp dùng _zeng_accel_power_w_v393, không còn đoạn FP32 propulsion trùng lặp nêu trong audit gốc.
- **Chưa làm, vì sao/chứng cứ cần thêm:** Không có RED testcase/bug tái hiện để vá; thay source khi không có lỗi sẽ gây diff vô nghĩa. Giữ kết luận không tái hiện theo revision.
- **Code đang liên quan:** `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py`.
- **Log/đầu ra thực tế hiện diện:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.
- **Hồ sơ gốc không sửa:** `audit/domain5/STATUS_27.json` và `audit/master_domains_1_to_5/MASTER_REPORT_111_FROM_DOMAIN1_TO_DOMAIN5_VI.md`.

### D5-23 — `metrics_v313.py` bỏ qua `control_lost > 0` với `neighbor82`

- **Tình trạng D5 gốc:** `REJECTED_CONFLICT`; **kết luận mới:** `REJECTED_CONFLICT_CLOSED`.
- **Nguyên nhân gốc trong audit cũ:** Dòng 76 chỉ kiểm tra `net.routing_profile == 'dsdv'`, bỏ sót `neighbor82` dù dùng chung FIFO điều khiển hữu hạn.
- **Đã làm hoặc quyết định giữ nguyên:** Giữ nguyên metric control HELLO FIFO for Neighbor82, không ép exception theo DSDV.
- **Chưa làm, vì sao/chứng cứ cần thêm:** Bản đề xuất trái production contract: Neighbor82 mất control được đếm metric; DSDV parity only legacy. D4 có test conflict/bác patch đã lưu.
- **Code đang liên quan:** `research/zhang_xue/src/zhang_xue/gpu/metrics_v313.py`.
- **Log/đầu ra thực tế hiện diện:** `audit/track1/FINAL_D1_TO_D5_PLUS_TRACK1_CPU.log`.
- **Hồ sơ gốc không sửa:** `audit/domain5/STATUS_27.json` và `audit/master_domains_1_to_5/MASTER_REPORT_111_FROM_DOMAIN1_TO_DOMAIN5_VI.md`.

## Các bài kiểm tra thiếu để nói “GPU hoàn tất”

1. Dùng máy có driver NVIDIA: `python -c "import torch,warp as wp;print(torch.cuda.is_available(),wp.is_cuda_available())"` phải cả hai True. Sandbox CPU hiện là False/False.
2. Lệnh gate trong source: `PYTHONPATH=.:src:research/zhang_xue/src python audit/track1/kaggle_2xt4_parity_gate_v395.py --device cuda:0 --expected-gpus 2 --json-out parity_gate.json`. Nếu không đủ 2 T4 nó phải fail/defer, không tự fallback CPU.
3. Test CUDA stream sync/readback profiling thật ở E=1024, verify all source stats/packet energies, sidecar ACK order, 1us collisions; không lấy ~95–110 sync/step giả thuyết từ tài liệu làm số đo thực.
4. CPU ↔ CUDA bytewise/integer event parity và FP32 numerical tolerance có ghi reason; 1.000 bước nhiều seed, reset/replay resume, OOM 1M, GPU0/GPU1 độc lập.
5. Muốn import toàn repository không Warp phải audit transitive deps ngoài 5 module Track1; không cần để train production vì Warp là dependency bắt buộc.

## Reproduce môi trường CPU, checksum và phạm vi

```bash
export PYTHONPATH=.:src:research/zhang_xue/src
/home/aduy/miniconda3/bin/python -m pytest -q -x tests/test_v395_track1_red_green.py
/home/aduy/miniconda3/bin/python audit/track1/kaggle_2xt4_parity_gate_v395.py --device cpu --expected-gpus 0 --steps 2 --envs 1
```
`TRACK1_21_STATUS_AFTER_CPU.csv/json` chứa từng ID cho máy kiểm tra; file diff toàn bộ Track1 và SHA256 manifest nằm trong gói phát hành. Dòng `CPU_PASS` không bao hàm GPU proof hay full-repo green.
