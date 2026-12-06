# V279 — Chế độ huấn luyện DS 3×10×10 + tọa độ XY (353-D)

**Ngày:** 2026-12-06. **Dự án:** được thêm trên nền V278 (commit da95af4). Đây là đường chạy mới, không sửa kịch bản V275, thuật toán, bằng chứng DS, sensor, MAC/PHY, GCS confirmation, reward hay safety shield.

## Input Actor/Critic mới (mỗi UAV)

- 14 telemetry: đã bao gồm tọa độ X/Y, vận tốc, pin, thông tin GCS và trạng thái mạng.
- 100 DS target features, max-pooling 20×20 -> 10×10.
- 100 DS empty features, min-pooling.
- 100 DS unknown features, mean-pooling.
- 35 HELLO features: 5 peer × 7 (chỉ từ thông tin HELLO đã nhận).
- 1 GCS distance, được bảo toàn từ raw obs.
- 3 communication route-mask bits.

Tổng **14 + 300 + 35 + 1 + 3 = 353 chiều**, action XY 2D, joint critic obs 6×353=2118, kết hợp 12 actions =2130.

**Bỏ khỏi Actor/Critic/replay:** Age map 100D và UAV Location one-hot 100D. X/Y đã nằm trong 14D telemetry, không tạo mới 2D. **Vẫn giữ DS gốc 20×20** trên môi trường và ledger evidence để tổng hợp DS/truyền về GCS. Vì backward compatibility, GPU world vẫn tạo raw obs 549D gồm Age/Location; adapter loại 200D trước model và replay; chưa tối ưu kernel để ngừng tính chúng.

Đây là Actor nhận 3 bản đồ DS 10×10 được pooling, KHÔNG phải local DS 2 scalars theo Zhang Eq.(26), và KHÔNG phải CNN. Max/Min/Mean pooling không bảo toàn tổng ba DS masses.

## Lệnh chạy

Chạy từ root repository. Entry point mới là scripts/gpu/run_v279_ds_lean353.py; runner V81 lịch sử không bị thay đổi.

~~~bash
# Kiểm tra lệnh mà không huấn luyện
python scripts/gpu/run_v279_ds_lean353.py --dry-run --algorithm matd3 --output /tmp/v279_check.json

# CPU smoke (không phải kiểm chứng hiệu quả huấn luyện)
PYTHONPATH=.:src:research/zhang_xue/src python scripts/gpu/run_v279_ds_lean353.py \
  --algorithm matd3 --allow-experimental-physics \
  --world-device cpu --learner-device cpu --envs 2 --steps 3 --horizon 5 \
  --batch-size 2 --learning-starts 2 --replay-capacity 16 \
  --eval-episodes 1 --eval-seed 55 --output /tmp/v279_cpu.json
~~~

Gợi ý cấu hình 2×Kaggle T4 chạy FP32, CHƯA test trên GPU tại V279:

~~~bash
PYTHONPATH=.:src:research/zhang_xue/src python scripts/gpu/run_v279_ds_lean353.py \
  --algorithm matd3 --allow-experimental-physics \
  --world-device cuda:0 --learner-device cuda:1 \
  --envs 1024 --batch-size 2048 --learning-starts 4096 \
  --replay-backend cuda_compact_fp32 --replay-capacity 524288 \
  --updates-per-step 4 --target-episodes 20000 --steps 100000 \
  --output /tmp/v279_matd3_train.json
~~~

Đổi --algorithm thành masac với output riêng để so sánh. --steps 100000 chỉ là *giới hạn trên vector steps*, dừng theo --target-episodes 20000. Replay FP32 không dùng FP16. JSON output phải ghi actor_observation_mode=ds_lean353, actor_observation_dim=353, learning_updates_executed và integration_pass. GPU actual peak chưa đo.

Launcher khóa: scenario H1000 40 target, canonical_continuous MATD3/MASAC, replay_action_mode raw, actor_observation_mode ds_lean353 và learner YAML chính thức. Từ chối các flag sửa cấu hình này hoặc --resume từ checkpoint 553D. --allow-experimental-physics phải được người dùng đưa vào rõ ràng.

## Dự toán bộ nhớ, không phải kết quả GPU training

Theo source scripts/gpu/v196_cuda_compact_replay.py, E=1024, N=6, R=524288, F=65536, FP32:
- Full553 compact replay: 7.3603 GiB.
- Lean353 compact replay: 4.7190 GiB.
- Tiết kiệm 2.6413 GiB (35.9%) cho replay.

Các số trên chưa cộng model, optimizer, CUDA, Warp, batch activations. 2×T4 16 GB mỗi GPU không tự động thành 32 GB VRAM chung.

Zhang IEEE TIV 2024 công bố GPU GeForce RTX 4080 **16 GB VRAM** (theo NVIDIA), **32 GB RAM hệ thống** (theo paper), TensorFlow-GPU 2.8, Python 3.10, batch 1024, mỗi UAV tối đa 50 steps/episode. Paper không cung cấp peak VRAM hoặc replay capacity. Khác V279, Actor Zhang chỉ đưa 2 giá trị DS tại vị trí UAV vào policy theo Eq.26.

## Xác minh và giới hạn

- Red/Green TDD: tests/test_v279_ds353_entrypoint.py fail trước khi có file mới và pass sau.
- Kiểm tra CPU train+heldout MATD3/MASAC qua wrapper, E=2, steps=3, actual updates=3, dim=353: integration pass.
- Chưa chạy 1024-environment CUDA GPU, full 20K episodes, đánh giá convergence.
- Kết quả pilot V278 trước đây có khác biệt seed; không coi 353 tốt hơn 553 một cách khoa học cho tới khi so sánh nhiều seed.

## Quyết định vị trí lưu replay trên Kaggle T4 ×2 (xác minh source, 2026-12-06)

Trong YAML: **6 UAV** và **40 target**. Không có relay UAV chuyên dụng. `enable_peer_dissemination=false` và `enable_data_mule_forwarding=false` nên chuyển tiếp evidence qua UAV khác hiện tắt. Không nhầm *relay* (chuyển tiếp mạng) với *replay* (lưu transition phục vụ RL).

- Capacity được chọn: **524.288 transitions** (để chia hết cho 1.024 environments). Các run cũ có thể dùng 500.000; phải báo cáo đúng capacity của run thực tế.
- Thiết kế chọn: **GPU0 (`cuda:0`) chạy Warp environment; GPU1 (`cuda:1`) chứa learner và FP32 compact replay**. Mã `scripts/gpu/v265_replay_backend.py::make_replay` lấy `args.learner_device` làm device lưu replay và `torch.cuda.mem_get_info` trước khi cấp phát.
- Replay compact FP32 353D/R524288/E1024/terminal65536 là **4,7190 GiB** trên GPU1. Validator yêu cầu thêm **4 GiB VRAM trống** sau khi tính replay: cần ít nhất khoảng **8,719 GiB free** tại thời điểm cấp phát (đây là kiểm tra tối thiểu, không đảm bảo đủ cho cả quá trình train).
- Replay `tensor` truyền thống với cùng R,D phải chứa observation, next_observation, state và next_state tách biệt, cần **16,5977 GiB** ngay cả trước model: vượt một T4. **KHÔNG được bỏ `--replay-backend cuda_compact_fp32`**, nếu không thì có thể OOM.
- Đưa replay này vào **RAM CPU chưa phải cách tối ưu mặc định**: plain tensor replay cần ~16,60 GiB system RAM, có nguy cơ tăng độ trễ CPU→GPU mỗi minibatch. Runner V279 hiện **chưa hỗ trợ flag tách replay CPU khỏi learner GPU**: backend tensor lấy `args.learner_device`; nếu chỉ chọn `--learner-device cpu`, chính model và optimizer cũng chuyển sang CPU. Không được tuyên bố đã triển khai CPU-offload.
- Nếu GPU1 thiếu bộ nhớ trong thử nghiệm thực tế, hãy đo peak trước; giảm R hoặc xây dựng thêm backend CPU-pinned/compact replay có truyền minibatch sang learner CUDA, kèm regression/parity và benchmark. Không tự động chuyển sang FP16 vì yêu cầu nghiên cứu là FP32 full.

**Kiểm tra trực tiếp trên Kaggle trước full training:**

~~~bash
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
python - <<'PY'
import torch
for idx in range(torch.cuda.device_count()):
    free, total = torch.cuda.mem_get_info(idx)
    print(f'cuda:{idx}: free={free/2**30:.3f} GiB; total={total/2**30:.3f} GiB')
PY
~~~

Thử GPU smoke ngắn và kiểm tra `cuda_peak_memory_bytes` ở kết quả run MATD3 và MASAC. Không dùng kết quả E32/R16384 pilot V278 làm bằng chứng GPU E1024/R524288 đã fit. Bộ nhớ của hai T4 **không gộp thành một 32 GB VRAM**.
