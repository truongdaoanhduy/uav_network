# Hướng dẫn tái chạy kịch bản V157 / mã V158 (không huấn luyện)

Tất cả lệnh dưới đây chạy từ `source/` sau giải nén ZIP, với Python có NumPy, pytest, PyTorch, NVIDIA Warp. Chạy CPU và logic độc lập trên Ubuntu; GPU CUDA chỉ chạy ở Vast/GPU tương thích khi rảnh. Các lệnh này KHÔNG chứa `--execute` training.

```bash
export PYTHONPATH="$PWD:$PWD/research/zhang_xue/src:$PWD/scripts/gpu"
python scripts/maintenance/verify_source_manifests.py --check
python -m pytest -q
python scripts/gpu/v157_launch.py --algorithm both --steps 1000 --episodes 20000 --offline-ok
python scripts/gpu/v158_scenario_cpu_e2e.py --seed 44 --mode patrol --output /tmp/v158_cpu_seed44.json
python scripts/gpu/v158_scenario_cpu_e2e.py --seed 45 --mode stationary --output /tmp/v158_cpu_seed45.json
python scripts/gpu/v98_warp_4096x900_endurance_gate.py \
  --scenario research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml \
  --envs 8 --steps 1000 --seed 44 --device cuda:0 --motion gentle_patrol \
  --output /tmp/v158_warp_seed44.json
python scripts/gpu/v98_simpy_vs_warp_mac_parity.py \
  --nodes 2,4,6 --envs 32 --chunks 40 --device cuda:0 \
  --output /tmp/v158_mac_cleanroom.json
```

Lưu ý: `v98_warp_4096x900_endurance_gate.py` giữ tên file lịch sử nhưng V158 ghi `gate=WARP_ENDURANCE_E<N>_STEP<S>` đúng cấu hình chạy. JSON cũ của Vast vẫn mang nhãn gate V98 4096×900 dù các trường `envs,steps,scenario_sha256` xác nhận thực thi V157 1000 step; không được sửa log lịch sử.
Cold-extract chạy khi không có `.git`: `verify_source_manifests.py --check` phải PASS và test V136/V127 phải tìm được JSON trong source.
Không so sánh trực tiếp CPU reward / GPU reward nếu hành động, sensor RNG và MAC RNG không ghép đôi; không coi cleanroom DES là UavNetSim gốc.
