# V339: MATD3 observation UAV từ HELLO 110B nhận được qua mạng (không FoV peer oracle)

**Nhánh:** `experiment/v339-hello-decoded-peer-observation-20261208` (tách từ V338). Không sửa V336/V337/V338 baseline.

## Thiết kế đã thực hiện

- `scripts/gpu/hello_telemetry_world_v339.py` kế thừa `WarpParallelMissionV80`, bật `obs_schema_v2=True` (HELLO 90+20 = **110 bytes**) đồng thời `hello_power_control_v337=True`. `P_HELLO` độc lập 25–500 mW cho 6 UAV; `P_DATA/P_ACK=100 mW`. V337 world cố ý chỉ cho HELLO90B, không sửa flag của nó.
- Source `mission_v89_hello_peer.py` có sẵn đường TX snapshot `x,y,vx,vy` tại frame start và RX cache theo người gửi. Chỉ MAC/PHY giải mã HELLO thành công mới cập nhật `hello_rx_pose[e,receiver,sender]`, `hello_rx_at_us` và TTL. `observe_hello_peers_v89` so pose riêng của receiver với cache nhận, không đọc pose thật của peer khác.
- `scripts/gpu/network_peer_observation_v339.py` ghép observation mới **85D**: 50D Zhang local DS + building semantic + route mask (từ V332), cộng 5×7 = 35D peer decoded (delta XY, delta velocity, presence, information age/TTL, distance), thay 15D peer FoV oracle V336. Nếu không nhận được HELLO hoặc TTL hết hạn 2 giây, `presence=0, age=1, distance=1`; **không coi missing peer là bằng chứng không có nguy cơ va chạm**. GCS vẫn ở vị trí (0,0).
- `uav_network/algorithms/baselines/benchmarl_matd3_network85_v339.py`: 2D navigation MATD3 dựa trên V295 (6 Actor cục bộ, 6 cặp centralized twin-critics, target smoothing, delayed updates, distinct checkpoint identity) với 85D Actor và 510D centralized joint state. Không sửa thuật toán gốc hay giả nhận BenchMARL tương đương nguyên repo.
- `scripts/gpu/train_network_nav_v339.py`: pilot CPU nhận observation 85D thật, MATD3 học XY2 trong world HELLO110, truyền DATA GCS bằng rule cố định khi route/dirty mask hợp lệ, P_HELLO cố định 100 mW. Đây là ablation **navigation+HELLO telemetry**, không phải joint learned navigation+P_HELLO. `reward` dùng nguồn mission Zhang no-shield; bootstrap dùng `terminated` (không nhầm `done`/`truncated`).

## Kiểm thử và bằng chứng

```bash
export PYTHONPATH=research/zhang_xue/src:.
/home/aduy/miniconda3/bin/python -m pytest -q \
  tests/test_v339_network_peer_obs.py tests/test_v339_matd3_network_nav_cpu.py
/home/aduy/miniconda3/bin/python scripts/gpu/train_network_nav_v339.py \
  --envs 16 --steps 12 --seed 44 --batch-size 32 --learning-starts 2 \
  --updates-per-step 1 --output /tmp/v339_network_nav_cpu16x12.json
```

- **8/8 V339 tests PASS**: real receiver cache, initial DSDV HELLO warmup, no truth leakage when sửa vị trí thật của UAV khác, expiry/TTL, gần nhau không tự tạo peer nếu chưa nhận HELLO, 110B airtime **440µs/HELLO** và năng lượng, HELLO+DATA GCS, twin Q + short nav train. Case 110B + 500mW 2 HELLO/step có tổng airtime 880µs/UAV.
- V339 + V338 + V337 + V336 + historical networking tests: **102 PASS, 6 CUDA SKIP**. 100x self-review audit (train profile, diff + targeted unit + smoke) **PASS**.
- Pilot CPU **16 env × 12 steps, 10 MATD3 updates**, **1039 GCS packets delivered / 1039 offered**, **480 receiver-local decoded neighbor records cuối**, **0 network overflow**, finite training losses, motion tanh saturation reported **0.0** ở lần cập nhật cuối. Số liệu là smoke pilot, không chứng minh hội tụ hoặc an toàn tránh va chạm. Pilot không lưu checkpoint.
- Máy này không có NVIDIA CUDA driver; **không chạy CUDA** và chưa có 20.000 episode.

## Phần chưa hoàn thành

Peer DS dissemination và data-mule forwarding; học recipient rời rạc và `P_DATA`; mô hình RX/IDLE và CCA radio; joint MATD3 network-navigation-power; GPU CUDA parity và số liệu nhiều topology khó; peer semantic 110B là **mở rộng UavNetSim**, không tương đương gói HELLO 90B chuẩn. V339 pilot hiện chưa được lắp vào V336 production CUDA runner; thay đổi đó cần một entrypoint/kiểm thử riêng. Không lấy `PDR` ở cutoff làm PDR trưởng thành khi còn packet đang bay.
