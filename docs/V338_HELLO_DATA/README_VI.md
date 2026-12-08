# V338 — Learned HELLO power với DATA ứng dụng DS thực qua UavNetSim Warp A2A DSDV

**Nhánh:** `experiment/v338-hello-data-joint-traffic-20261208`
**Baseline giữ nguyên:** V336 (`9724cd3`), V337 (`f18bcce`).
**Phạm vi:** chỉ auxiliary TD3 chọn `P_HELLO`, UAV di chuyển theo waypoint hoặc đứng yên; DATA và ACK vẫn 100mW. Không phải joint MATD3 navigation, không học recipient hay P_DATA.

## Code, đường đi dữ liệu và các giả thiết

- `scripts/gpu/hello_data_experiment_v338.py`: tính `P_HELLO` cho từng UAV tại mỗi tick; truyền action ứng dụng `1` (GCS) thay vì `SILENT` V337; so bốn mức controller trên cùng seed held-out.
- `mission_v80.py::step`: `compute_dirty_dest_v67_unfailed` lấy DS ledger thực từ sensing; `resolve_compact3_v67_unfailed` xét dirty+route+mask; `inject_v67_unfailed` đóng gói DATA nguồn với generation và ACK pending; `network.step` chạy DSDV HELLO, CSMA/CA, SINR, DATA, MAC ACK/network ACK/retry; GCS nhận và cập nhật DS.
- **Không giả lập** PDR từ khoảng cách/threshold bên ngoài mạng, không đọc ground-truth target vào controller. Power actor giữ 16D từ DSDV, battery, queue, thời gian và previous power.
- Reward pilot cộng các **GCS deliveries thực** qua `pdr_gcs_received` và năng lượng RF theo airtime, kèm liên kết mới/ổn định và retry: `new_links + 0.05*links + 2*delivered - 50*E_radio_TX - 0.02*retries`. Đây là reward thí nghiệm mới, không phải Zhang Eq.(27) hay cấu hình reward MATD3 V336.
- Chênh điện năng HELLO `sum((P_HELLO - 0.1)/0.2 * airtime_HELLO)` lấy từ Warp kernel; `E_HELLO=airtime_HELLO*(1W)+delta`; DATA+ACK `E=(airtime_TX_total-airtime_HELLO)*1W`. Chỉ tổng UAV, **không** cộng GCS vào pin UAV. Không tính RX, IDLE, CCA, PA hiệu suất phi tuyến.
- `pdr_percent_at_cutoff=unique GCS DATA delivered / offered`, không coi packet chưa hết TTL 10s là đã mature; `gcs_known_cell_mean_age_s_at_end` chỉ trên các ô đã biết. Mean GCS E2E delay từ event timestamp, không phải tổng AoI toàn bản đồ.

## Reproduce

```bash
export PYTHONPATH=research/zhang_xue/src:.
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v338_hello_data_traffic.py \
  tests/test_v337_tx_packet_power_audit.py tests/test_v337_learned_hello_power_cpu.py \
  tests/test_v336_alt100_dynamic_fov_cpu.py tests/test_v327_hello_telemetry_actor_ablation.py \
  tests/test_v327_dsdv_fifo_source_capacity.py tests/test_v316_source_multi_hop_packet_traces.py \
  tests/test_v308_upstream_simpy_timeline_parity.py tests/test_v102_warp_energy_runtime.py
/home/aduy/miniconda3/bin/python scripts/gpu/hello_data_experiment_v338.py \
  --envs 32 --steps 24 --seed 44 --motion-mode patrol \
  --batch-size 64 --learning-starts 4 --updates-per-step 2 \
  --output /tmp/v338_hello_data_pilot_cpu32x24.json
```

**Kiểm thử trên CPU:** 94 PASS, 6 CUDA SKIP (không có CUDA driver); 100x-solo audit profile train: targeted unit/smoke/diff gates PASS (SELF-REVIEW). Không chạy CUDA parity hoặc 20K training. Smoke `1024 envs × 5 steps`, fixed100mW, stationary với DATA thật: **24.576 offered / 24.576 delivered**, 71.680 HELLO generated, 4.776 MAC retries, 0 MAC overflow; năng lượng HELLO TX **22,1184 J**, DATA+ACK TX **19,5461 J**. PDR 100% là kết quả ngắn với nhiều tuyến tốt, không có nghĩa network luôn 100% PDR.

### Held-out seed 1043, 32 env × 24 steps (40 TD3 updates training)

| Chính sách HELLO | DATA offered | DATA delivered | PDR cutoff | HELLO TX (J) |
|---|---:|---:|---:|---:|
| Fixed 25 mW | 2795 | 2719 | 97,281% | 3,12075 |
| Fixed 100 mW | 2844 | 2770 | 97,398% | 5,00292 |
| Fixed 500 mW | 2809 | 2731 | 97,223% | 14,76576 |
| Learned TD3 | 2824 | 2746 | 97,238% | 7,31852 |

Ở topology này fixed100mW có PDR cutoff cao nhất, fixed25mW thấp năng lượng HELLO nhất. Learned **chưa thắng** baseline. Số lượng DATA offered khác nhau vì route, MAC và điều kiện truyền bị ảnh hưởng bởi chính sách HELLO.

### Đối chứng thêm 3 training seeds 43, 44, 45 (mỗi seed 16 env × 24 steps)

Các seed đánh giá tương ứng 1042, 1043, 1044. Learned HELLO có PDR cutoff lần lượt **96,134%, 96,681%, 96,569%**, năng lượng HELLO **4,934 / 3,661 / 3,085 J**. Fixed25mW có PDR cutoff **96,625 / 96,624 / 96,815%**, năng lượng **1,495 / 1,532 / 1,588 J**. Đây chỉ là 3 pilot seed ngắn, không cung cấp độ tin cậy thống kê hoặc chứng minh thuật toán mới ưu việt.

## Chưa hoàn thành

1. Navigation Actor V336 còn dùng 5 peer oracle FoV, cần HELLO110B/TTL decoded peer obs không rò rỉ ground truth. V327 đã có prototype telemetry nhưng chưa tích hợp vào V338.
2. Peer DS sharing, data-mule forwarding, recipient choice, P_DATA learned chưa bật; HELLO90B hiện không mang x/y/vx/vy/timestamp.
3. Energy RX/IDLE chưa có, chưa xác nhận thiết bị RF thực. Long-run, nhiều topology khó, robust multi-seed và packet-trace parity với SimPy UavNetSim chưa hoàn chỉnh.
4. CUDA parity chưa chạy vì host này không có driver. Không tự thuê GPU.

**Kết luận giới hạn:** TASK A (HELLO + DATA GCS thật và reward/metric end-to-end trên CPU) đã có triển khai và thử nghiệm; không đồng nghĩa mọi task B–H đã xong. Gốc UavNetSim không có learned HELLO power, nên chỉ so behavior source ở 100 mW/opt-out; mở rộng V338 không thể là packet-for-packet parity của upstream.
